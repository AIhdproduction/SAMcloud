# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Run TRELLIS.2 (shape only, licence-clean path) in the dedicated WSL distro; optional, never required.

``available()`` says whether the distro and its venv exist; ``run_shapes(crops, out_dir)`` runs
``tools/trellis/trellis_shape.py`` inside the distro (model loaded per call, so the GPU is free again afterwards) and
returns the produced meshes plus the licence proof.  Any problem gives ``{"ok": False, "reason": ...}``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

DISTRO = "SAMcloud-TRELLIS"
VENV_PYTHON = "/opt/trellis/venv/bin/python"
HF_HOME = "/opt/trellis/cache/hf"
SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "trellis" / "trellis_shape.py"
TIMEOUT_S = 900
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def wsl_path(path: Path | str) -> str:
    text = str(Path(path).resolve()).replace("\\", "/")
    if len(text) > 1 and text[1] == ":":
        return f"/mnt/{text[0].lower()}{text[2:]}"
    return text


def _run(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, timeout=timeout, creationflags=_NO_WINDOW)


def _decode(raw: bytes) -> str:
    # wsl.exe -l prints UTF-16 LE; the distro's own programs print UTF-8
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or (len(raw) > 1 and raw[1:2] == b"\x00"):
        return raw.decode("utf-16-le", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def available() -> tuple[bool, str]:
    """(available, reason)."""
    if os.name != "nt":
        return False, "TRELLIS helper needs Windows + WSL"
    if not SCRIPT.is_file():
        return False, f"helper script missing ({SCRIPT.name})"
    try:
        listed = _run(["wsl.exe", "-l", "-q"], 30)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"WSL not available ({type(error).__name__})"
    names = [line.strip().strip("\x00") for line in _decode(listed.stdout).splitlines()]
    if DISTRO not in names:
        return False, f"WSL distro {DISTRO} not installed (setup.bat: optional component TRELLIS)"
    try:
        probe = _run(["wsl.exe", "-d", DISTRO, "-u", "root", "--", "test", "-x", VENV_PYTHON], 60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"WSL distro not reachable ({type(error).__name__})"
    if probe.returncode != 0:
        return False, "TRELLIS venv missing in the distro (rerun the installer)"
    return True, "ok"


def run_shapes(crops: list[Path], out_dir: Path, *, resolution: int = 512, timeout: float = TIMEOUT_S) -> dict[str, Any]:
    """Meshes for ``crops`` (RGBA PNGs) into ``out_dir``: {"ok", "meshes": [path], "jobs": [...], "licence": {...}}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = out_dir / "jobs.txt"
    jobs.write_text("\n".join(wsl_path(crop) for crop in crops) + "\n", encoding="utf-8", newline="\n")
    command = ["wsl.exe", "-d", DISTRO, "-u", "root", "--", "env", f"HF_HOME={HF_HOME}", "HF_HUB_OFFLINE=1",
               "ATTN_BACKEND=xformers", "PYTHONDONTWRITEBYTECODE=1", VENV_PYTHON, wsl_path(SCRIPT),
               "--jobs", wsl_path(jobs), "--out-dir", wsl_path(out_dir), "--res", str(int(resolution))]
    try:
        done = _run(command, timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "reason": f"TRELLIS run failed ({type(error).__name__})"}
    stdout = _decode(done.stdout)
    (out_dir / "trellis.log").write_text(stdout + "\n--- stderr ---\n" + _decode(done.stderr)[-20000:], encoding="utf-8")
    results, licence = [], None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("LICENCE-CHECK"):
            try:
                licence = json.loads(line.split(" ", 1)[1])
            except (IndexError, ValueError):
                licence = None
        elif line.startswith("{"):
            try:
                results.append(json.loads(line))
            except ValueError:
                continue
    meshes = []
    for result in results:
        if result.get("ok"):
            name = Path(str(result.get("out", "")).replace("\\", "/")).name
            if (out_dir / name).is_file():
                meshes.append(out_dir / name)
    # licence-clean = nothing of nvdiffrast / nvdiffrec / cubvh loaded and the RMBG-2.0 model never built (TRELLIS' own MIT
    # wrapper module may be imported; only the non-commercial weights matter)
    clean = bool(licence) and not licence.get("forbidden_modules_loaded") and str(licence.get("rembg_model")) == "None" \
        and not any("rmbg" in str(name).lower() or "birefnet" in str(name).lower() for name in licence.get("loaded_models") or [])
    if licence is not None and not clean:
        return {"ok": False, "reason": "licence check failed: forbidden modules were loaded", "licence": licence, "jobs": results}
    if not meshes:
        return {"ok": False, "reason": "TRELLIS produced no mesh", "licence": licence, "jobs": results,
                "returncode": done.returncode}
    return {"ok": True, "meshes": meshes, "jobs": results, "licence": licence}
