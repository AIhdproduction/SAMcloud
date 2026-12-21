# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""GPU memory of this process and of the whole GPU, and releasing what this process no longer needs.

The DXF/IFC jobs run the orthophoto, the opening refinement (SAM3 score maps, photo voting) and other torch steps in
the same process as the AI review afterwards. PyTorch's caching allocator keeps the peak memory of those steps
reserved (``torch.cuda.memory_reserved``) after the tensors are gone, so ``nvidia-smi`` shows the GPU as nearly full
although the process could hand most of it back. :func:`release_cuda_memory` collects unreachable objects (predictors
with reference cycles) and empties the cache; :func:`releasable_gb` says how much the process could hand back.

Nothing here imports torch or creates a CUDA context: a process that never used CUDA is measured as holding nothing.
Every function never raises.
"""

from __future__ import annotations

import gc
import subprocess
import sys
from typing import Any

GB = 1024.0 ** 3
NVIDIA_SMI_TIMEOUT_S = 8.0


def _torch_cuda() -> Any | None:
    """The ``torch.cuda`` module when torch is already imported and CUDA was initialised in this process, else None."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        cuda = torch.cuda
        if not cuda.is_available() or not cuda.is_initialized():
            return None
        return cuda
    except Exception:  # noqa: BLE001 - a broken torch install counts as "no CUDA"
        return None


def torch_memory() -> dict[str, float] | None:
    """``{"reserved_gb", "allocated_gb", "releasable_gb"}`` of this process (all devices), None without CUDA."""
    cuda = _torch_cuda()
    if cuda is None:
        return None
    try:
        reserved = allocated = 0.0
        for device in range(int(cuda.device_count())):
            reserved += float(cuda.memory_reserved(device))
            allocated += float(cuda.memory_allocated(device))
    except Exception:  # noqa: BLE001
        return None
    return {"reserved_gb": round(reserved / GB, 3), "allocated_gb": round(allocated / GB, 3),
            "releasable_gb": round(max(0.0, reserved - allocated) / GB, 3)}


def releasable_gb() -> float:
    """GPU memory this process holds in torch's cache without using it (handed back by :func:`release_cuda_memory`)."""
    memory = torch_memory()
    return float(memory["releasable_gb"]) if memory else 0.0


def nvidia_smi(fields: str = "memory.free") -> list[list[float]] | None:
    """Rows of ``nvidia-smi --query-gpu=<fields>`` in MiB per GPU, None when nvidia-smi is missing or fails."""
    try:
        output = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=NVIDIA_SMI_TIMEOUT_S, check=False).stdout or ""
        rows = [[float(value.strip()) for value in line.split(",")] for line in output.splitlines() if line.strip()]
        return rows or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def gpu_free_gb() -> float | None:
    """Free memory of the GPU with the most free memory (GB) as nvidia-smi reports it; None when unknown."""
    rows = nvidia_smi("memory.free")
    return max(row[0] for row in rows) / 1024.0 if rows else None


def gpu_usable(min_free_gb: float = 0.0) -> tuple[bool, str]:
    """``(usable, reason)`` before loading a GPU model (SAM3): ``SAMCLOUD_NO_GPU=1``, no CUDA device or less than
    ``min_free_gb`` free memory -> ``False`` with the reason, so the caller switches to its CPU fallback (or skips)
    instead of running the model on the CPU.  Imports torch only to ask for CUDA; never raises."""
    import os

    if str(os.environ.get("SAMCLOUD_NO_GPU", "")).strip().lower() in ("1", "true", "yes", "on"):
        return False, "GPU disabled (SAMCLOUD_NO_GPU)"
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "no CUDA device"
    except Exception as exc:  # noqa: BLE001 - no torch: no GPU
        return False, f"torch unavailable ({type(exc).__name__})"
    free = gpu_free_gb()
    if free is not None and free < float(min_free_gb):
        return False, f"only {free:.1f} GB GPU memory free"
    return True, ""


def gpu_used_total_gb() -> tuple[float, float] | None:
    """(used, total) GB of the first GPU; None when unknown."""
    rows = nvidia_smi("memory.used,memory.total")
    if not rows or len(rows[0]) < 2:
        return None
    return rows[0][0] / 1024.0, rows[0][1] / 1024.0


_COUNTER_SCRIPT = ("(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage' "
                   "-ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 104857600 } | "
                   "ForEach-Object { $_.Path + '|' + [string][long]$_.CookedValue }")


def gpu_process_usage(limit: int = 6, timeout: float = 20.0) -> list[dict[str, Any]] | None:
    """The processes holding the most GPU memory (Windows performance counters "GPU Process Memory"; nvidia-smi cannot
    tell per process under WDDM): ``[{"pid", "name", "dedicated_gb", "shared_gb"}]`` sorted by dedicated memory, at most
    ``limit``; None on other systems or when the counters are unavailable. ``shared_gb`` > 0 means the driver moved
    part of that process's GPU memory to system RAM (very slow). Never raises."""
    if sys.platform != "win32":
        return None
    try:
        output = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _COUNTER_SCRIPT],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                                check=False).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return None
    usage: dict[int, dict[str, Any]] = {}
    for line in output.splitlines():
        path, _, value = line.strip().rpartition("|")
        lowered = path.lower()
        if "pid_" not in lowered or not value.strip().isdigit():
            continue
        try:
            pid = int(lowered.split("pid_", 1)[1].split("_", 1)[0])
        except ValueError:
            continue
        entry = usage.setdefault(pid, {"pid": pid, "name": "", "dedicated_gb": 0.0, "shared_gb": 0.0})
        key = "shared_gb" if lowered.rstrip().endswith("shared usage") else "dedicated_gb"
        entry[key] = round(entry[key] + int(value) / GB, 2)
    if not usage:
        return None
    try:
        import psutil

        for entry in usage.values():
            try:
                entry["name"] = psutil.Process(entry["pid"]).name()
            except Exception:  # noqa: BLE001 - process ended / no access
                entry["name"] = "?"
    except ImportError:
        pass
    ranked = sorted(usage.values(), key=lambda item: -(item["dedicated_gb"] + item["shared_gb"]))
    return ranked[: max(1, int(limit))]


def describe_processes(processes: list[dict[str, Any]] | None) -> str:
    """"llama-server 20.3 GB (+1.0 GB in system RAM), python 4.7 GB, dwm 4.6 GB"; "" without data."""
    parts = []
    for item in processes or []:
        text = f"{item.get('name') or '?'}({item.get('pid')}) {float(item.get('dedicated_gb') or 0):.1f} GB"
        if float(item.get("shared_gb") or 0) >= 0.1:
            text += f" (+{float(item['shared_gb']):.1f} GB in system RAM)"
        parts.append(text)
    return ", ".join(parts)


def release_cuda_memory() -> dict[str, Any]:
    """Hand the GPU memory this process no longer uses back to the driver; returns before / after measurements.

    ``gc.collect()`` first (SAM predictors and ultralytics objects keep themselves alive through reference cycles),
    then ``torch.cuda.empty_cache()`` + ``ipc_collect()``. Without torch / CUDA in this process only the garbage
    collection runs. Keys: ``before`` / ``after`` (:func:`torch_memory` or None), ``released_gb``, ``free_before_gb`` /
    ``free_after_gb`` (nvidia-smi, None when unknown)."""
    result: dict[str, Any] = {"before": torch_memory(), "free_before_gb": gpu_free_gb()}
    try:
        gc.collect()
    except Exception:  # noqa: BLE001
        pass
    cuda = _torch_cuda()
    if cuda is not None:
        try:
            cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        for name in ("empty_cache", "ipc_collect"):
            try:
                getattr(cuda, name)()
            except Exception:  # noqa: BLE001
                pass
    result["after"] = torch_memory()
    result["free_after_gb"] = gpu_free_gb()
    before = (result["before"] or {}).get("reserved_gb", 0.0)
    after = (result["after"] or {}).get("reserved_gb", 0.0)
    result["released_gb"] = round(max(0.0, float(before) - float(after)), 3)
    return result


def describe_release(result: dict[str, Any]) -> str:
    """One log line of :func:`release_cuda_memory`, e.g. "GPU before the AI review: 1.3 GB free, this process held
    19.4 GB (torch reserved 19.4 / allocated 0.2) -> released 19.2 GB, now 20.6 GB free"."""
    def gb(value: Any) -> str:
        return "?" if value is None else f"{float(value):.1f} GB"

    before = result.get("before") or {}
    text = f"{gb(result.get('free_before_gb'))} free"
    if before:
        text += (f", this process held {gb(before.get('reserved_gb'))} (torch reserved {float(before.get('reserved_gb', 0)):.1f}"
                 f" / allocated {float(before.get('allocated_gb', 0)):.1f})")
        text += f" -> released {gb(result.get('released_gb'))}"
    else:
        text += ", this process holds no CUDA memory"
    return text + f", now {gb(result.get('free_after_gb'))} free"


__all__ = ["describe_processes", "describe_release", "gpu_free_gb", "gpu_process_usage", "gpu_usable", "gpu_used_total_gb", "nvidia_smi",
           "release_cuda_memory", "releasable_gb",
           "torch_memory"]
