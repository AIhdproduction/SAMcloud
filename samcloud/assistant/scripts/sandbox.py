# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Run one statically checked agent script in a separate, restricted Python process.

Layers (see also :mod:`samcloud.assistant.scripts.checker` and ``_runner.py``):

1. static AST whitelist check in this process (:func:`samcloud.assistant.scripts.checker.check_code`);
2. a separate process ``python -I -X utf8 _runner.py`` of the same interpreter (venv): isolated mode ignores
   ``PYTHON*`` variables, the user site and the current directory;
3. the environment is rebuilt from scratch (:func:`child_env`): no API keys, tokens, proxies or user paths, only what
   Windows / Python need to start, single-threaded BLAS, ``TEMP`` / ``TMP`` = the run's empty working directory;
4. the working directory is a fresh empty temporary directory;
5. Windows: a Job Object with a memory limit per process, *one* active process (the script cannot start another
   process) and kill-on-close; POSIX: ``RLIMIT_AS`` / ``RLIMIT_FSIZE`` / ``RLIMIT_NPROC`` and its own session;
6. a wall-clock timeout (the process tree is killed) and a cap on the bytes read from stdout / stderr;
7. inside the child: restricted builtins and an audit hook that refuses file access outside the Python installation,
   sockets, subprocesses, ctypes, frame inspection and new imports.

Residual risk (documented in ``docs/ai_review.md``): this is defence in depth inside one user account, not an OS
security boundary such as a VM or an AppContainer.  A bug in CPython, numpy or shapely that allows memory corruption
could escape the in-process layers; the process limits still apply.  Network access is not blocked at OS level (no
firewall rule): it is unreachable because the code cannot import ``socket`` / ``ctypes`` and the audit hook refuses
socket events.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

RUNNER_PATH = Path(__file__).with_name("_runner.py")
# environment variables copied into the child (everything else, e.g. API keys, tokens, proxies, is dropped)
_ENV_KEEP_WINDOWS = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "COMSPEC")
_ENV_KEEP_POSIX = ("LANG", "LC_ALL")
_THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS")
_CREATE_NO_WINDOW = 0x08000000
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


@dataclass
class SandboxLimits:
    timeout_s: float = 20.0
    memory_mb: int = 1024
    max_output_bytes: int = 512 * 1024
    max_input_bytes: int = 16 * 1024 * 1024


@dataclass
class SandboxResult:
    """Outcome of one sandbox run.  ``error_kind``: "" | timeout | output_too_large | memory | blocked | error |
    crash | input_too_large | spawn."""

    ok: bool
    result: Any = None
    edits: list[Any] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    error: str = ""
    error_kind: str = ""
    seconds: float = 0.0
    returncode: int | None = None
    job_object: bool = False

    @property
    def crashed(self) -> bool:
        """True for a crash or timeout (counts against the script in the adoption / retire rules)."""
        return not self.ok


def interpreter() -> tuple[str, dict[str, str]]:
    """The interpreter of the child and the extra environment it needs.

    On Windows ``venv/Scripts/python.exe`` is a small launcher that starts the base interpreter as a second process;
    that second process would escape the Job Object's one-process limit.  The base interpreter is therefore started
    directly with ``__PYVENV_LAUNCHER__`` (what the launcher itself does), so it still uses the venv's packages.
    """
    executable = sys.executable
    base = getattr(sys, "_base_executable", "") or ""
    if os.name == "nt" and base and Path(base).is_file() and os.path.normcase(base) != os.path.normcase(executable):
        return base, {"__PYVENV_LAUNCHER__": executable}
    return executable, {}


def child_env(work_dir: Path | str) -> dict[str, str]:
    """The child's environment, built from scratch (no tokens, keys, proxies or user paths)."""
    env: dict[str, str] = {}
    keep = _ENV_KEEP_WINDOWS if os.name == "nt" else _ENV_KEEP_POSIX
    upper = {key.upper(): value for key, value in os.environ.items()}
    for key in keep:
        if upper.get(key):
            env[key] = upper[key]
    python_dir = str(Path(interpreter()[0]).resolve().parent)
    if os.name == "nt":
        system_root = env.get("SYSTEMROOT", r"C:\Windows")
        env["PATH"] = os.pathsep.join([python_dir, str(Path(system_root) / "System32")])
    else:
        env["PATH"] = os.pathsep.join([python_dir, "/usr/bin", "/bin"])
    for key in _THREAD_LIMITS:
        env[key] = "1"
    env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(work_dir)
    env["HOME"] = env["USERPROFILE"] = str(work_dir)
    env["PYTHONNOUSERSITE"] = "1"
    env.update(interpreter()[1])
    return env


# ------------------------------------------------------------------------------------------------ Windows job object
def _create_job(memory_mb: int) -> Any:
    """A Job Object handle with memory limit, one active process and kill-on-close; None when not available."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount",
                "WriteTransferCount", "OtherTransferCount")]

        class BasicLimits(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", IoCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            return None
        info = ExtendedLimits()
        flags = 0x2000 | 0x0008 | 0x0400  # KILL_ON_JOB_CLOSE | ACTIVE_PROCESS | DIE_ON_UNHANDLED_EXCEPTION
        if memory_mb > 0:
            flags |= 0x0100  # PROCESS_MEMORY
            info.ProcessMemoryLimit = int(memory_mb) * 1024 * 1024
        info.BasicLimitInformation.LimitFlags = flags
        info.BasicLimitInformation.ActiveProcessLimit = 1
        if not kernel32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(wintypes.HANDLE(handle))
            return None
        return handle
    except Exception as error:  # noqa: BLE001 - the job object is one layer of several
        LOGGER.debug("script sandbox: no job object: %s", error)
        return None


def _assign_job(handle: Any, process: subprocess.Popen) -> bool:
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        return bool(kernel32.AssignProcessToJobObject(wintypes.HANDLE(handle), wintypes.HANDLE(int(process._handle))))
    except Exception as error:  # noqa: BLE001
        LOGGER.debug("script sandbox: job assignment failed: %s", error)
        return False


def _close_job(handle: Any) -> None:
    if not handle:
        return
    try:
        import ctypes
        from ctypes import wintypes

        ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(handle))
    except Exception:  # noqa: BLE001
        pass


def _posix_limits(memory_mb: int):  # pragma: no cover - POSIX only
    def apply() -> None:
        import resource

        if memory_mb > 0:
            limit = int(memory_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
        except (ValueError, OSError):
            pass
    return apply


# ------------------------------------------------------------------------------------------------------ the spawn
@dataclass
class _Spawned:
    stdout: bytes
    stderr: bytes
    returncode: int | None
    timed_out: bool
    output_capped: bool
    seconds: float
    job_object: bool


def _reader(stream: Any, sink: list[bytes], cap: int, flags: dict[str, bool], process: subprocess.Popen) -> None:
    total = 0
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > cap:
                flags["capped"] = True
                try:
                    process.kill()
                except OSError:
                    pass
                break
            sink.append(chunk)
    except (OSError, ValueError):
        pass


def _spawn(argv: list[str], stdin_bytes: bytes, limits: SandboxLimits, work_dir: Path) -> _Spawned:
    """Start ``argv`` in the restricted environment, feed stdin, collect capped stdout / stderr with a timeout."""
    started = time.monotonic()
    kwargs: dict[str, Any] = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                              "cwd": str(work_dir), "env": child_env(work_dir), "close_fds": True}
    job = None
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW | _BELOW_NORMAL_PRIORITY_CLASS
        job = _create_job(limits.memory_mb)
    else:  # pragma: no cover - POSIX only
        kwargs["preexec_fn"] = _posix_limits(limits.memory_mb)
        kwargs["start_new_session"] = True
    process = subprocess.Popen(argv, **kwargs)  # noqa: S603 - fixed argv, no shell
    assigned = _assign_job(job, process) if job else False
    out: list[bytes] = []
    err: list[bytes] = []
    flags = {"capped": False}
    threads = [threading.Thread(target=_reader, args=(process.stdout, out, limits.max_output_bytes, flags, process),
                                daemon=True),
               threading.Thread(target=_reader, args=(process.stderr, err, 64 * 1024, {"capped": False}, process),
                                daemon=True)]
    for thread in threads:
        thread.start()

    def feed() -> None:
        try:
            process.stdin.write(stdin_bytes)  # the child reads stdin completely before it does anything else
        except (OSError, ValueError):
            pass
        finally:
            try:
                process.stdin.close()
            except (OSError, ValueError):
                pass

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    timed_out = False
    try:
        process.wait(timeout=max(0.5, float(limits.timeout_s)))
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    finally:
        _close_job(job)  # kill-on-close: nothing of the script survives
    for thread in threads:
        thread.join(timeout=5)
    feeder.join(timeout=1)
    for stream in (process.stdout, process.stderr):
        try:
            stream.close()
        except (OSError, ValueError, AttributeError):
            pass
    return _Spawned(b"".join(out), b"".join(err), process.returncode, timed_out, flags["capped"],
                    time.monotonic() - started, assigned)


def run_sandboxed(code: str, data: dict[str, Any], params: dict[str, Any] | None = None, *,
                  limits: SandboxLimits | None = None) -> SandboxResult:
    """Run ``code`` (already statically checked) with ``run(data, params)`` in the sandbox; never raises."""
    limits = limits or SandboxLimits()
    try:
        request = json.dumps({"code": code, "data": data, "params": params or {},
                              "max_output": int(limits.max_output_bytes)}, ensure_ascii=False, allow_nan=True,
                             default=_json_default).encode("utf-8")
    except (TypeError, ValueError) as error:
        return SandboxResult(False, error=f"input data is not JSON: {error}", error_kind="error")
    if len(request) > limits.max_input_bytes:
        return SandboxResult(False, error=f"input data has {len(request)} bytes; the limit is {limits.max_input_bytes}",
                             error_kind="input_too_large")
    try:
        with tempfile.TemporaryDirectory(prefix="samcloud_script_", ignore_cleanup_errors=True) as work_dir:
            spawned = _spawn([interpreter()[0], "-I", "-X", "utf8", "-B", str(RUNNER_PATH)], request, limits,
                             Path(work_dir))
    except Exception as error:  # noqa: BLE001 - spawn failures are results too
        return SandboxResult(False, error=f"the sandbox could not start: {type(error).__name__}: {error}",
                             error_kind="spawn")
    base = {"seconds": round(spawned.seconds, 3), "returncode": spawned.returncode, "job_object": spawned.job_object}
    if spawned.timed_out:
        return SandboxResult(False, error=f"the script did not finish within {limits.timeout_s:g} s and was stopped; "
                                          "make it faster (vectorise with numpy, fewer elements, no endless loops)",
                             error_kind="timeout", **base)
    if spawned.output_capped:
        return SandboxResult(False, error=f"the script wrote more than {limits.max_output_bytes} bytes and was "
                                          "stopped; return a compact result", error_kind="output_too_large", **base)
    try:
        payload = json.loads(spawned.stdout.decode("utf-8")) if spawned.stdout else None
    except (UnicodeDecodeError, ValueError):
        payload = None
    if not isinstance(payload, dict):
        tail = spawned.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] if spawned.stderr else []
        hint = "the process ran out of memory or was killed" if spawned.returncode not in (0, None) else "no result"
        return SandboxResult(False, error=f"the script crashed ({hint}; exit code {spawned.returncode})"
                                          + (f": {tail[0][:300]}" if tail else ""), error_kind="crash", **base)
    if not payload.get("ok"):
        return SandboxResult(False, error=str(payload.get("error") or "script error")[:1000],
                             error_kind=str(payload.get("error_kind") or "error"),
                             log=[str(line) for line in payload.get("log") or []][:50], **base)
    edits = payload.get("edits") or []
    return SandboxResult(True, result=payload.get("result"), edits=edits if isinstance(edits, list) else [],
                         log=[str(line) for line in payload.get("log") or []][:50], **base)


def _json_default(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"{type(value).__name__} is not JSON")
