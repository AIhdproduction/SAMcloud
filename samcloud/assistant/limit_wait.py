# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wait for the reset of a used-up Claude subscription limit and go on, instead of ending the AI review half done.

:func:`reset_of` says when an error is worth waiting for: a subscription limit with a known reset that is not the weekly
one.  :func:`wait` waits until shortly after it when it is at most :data:`MAX_WAIT_S` away, at most :data:`MAX_WAITS`
times per run.  One run = everything inside :func:`one_run` (several storeys and the surroundings, each in its own
process; the export queue of the app), else this process.  Nothing here ever uses paid extra usage.

``reports/limit_wait.json`` of the project (the capture itself for its outdoor zone) holds the waits of the last run and,
while a process waits, what it waits for: the app shows it (:func:`current`) and :func:`request_stop` ends the wait, after
which the run goes on without the AI and exports what is there.  Waiting is no working time: :func:`waited` is what clocks
and time limits leave out.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator
import uuid

from samcloud.core import awake

LOGGER = logging.getLogger(__name__)

MAX_WAIT_S = 5 * 3600 + 15 * 60.0  # a reset further away is not waited for
MAX_WAITS = 3  # per run
MARGIN_S = 120.0  # go on this long after the reset
POLL_S = 2.0
TICK_S = 300.0  # sign of life for the hang guards of the caller
RUN_ENV = "SAMCLOUD_LIMIT_RUN"
STATE = "limit_wait.json"
STOP = "limit_wait.stop"

_sleep = time.sleep
_LOCK = threading.Lock()  # one wait at a time in this process
_PROCESS_RUN = uuid.uuid4().hex
_ABORT = threading.Event()
_done_s = 0.0  # finished waits, by time.monotonic()
_since: float | None = None
_done_awake_s = 0.0  # the same by awake.clock(), for working_clock
_since_awake: float | None = None


@dataclass
class Wait:
    """What came of :func:`wait`: ``outcome`` is "resumed" | "stopped" (by the user) | "cancelled" (the whole job)."""

    outcome: str
    seconds: float
    resets_at: float

    @property
    def resumed(self) -> bool:
        return self.outcome == "resumed"


# ------------------------------------------------------------------------------------------------- time


def waited() -> float:
    """Seconds this process has waited so far, with the wait that is going on."""
    since = _since
    return _done_s + (time.monotonic() - since if since is not None else 0.0)


def working_clock(reading: float | None = None) -> float:
    """``time.monotonic()`` (or ``reading`` of it) that stands still while this process waits or the computer sleeps."""
    now, since = awake.clock(reading), _since_awake
    return (now if since is None else since) - _done_awake_s


def reset_of(error: Any) -> float | None:
    """Epoch time of the reset ``error`` may be waited for, else None (no subscription limit, no known reset, weekly)."""
    retry_after = getattr(error, "retry_after", None)
    if not getattr(error, "quota", False) or retry_after is None:
        return None
    window = str(getattr(error, "window", "") or "")
    if window.startswith("seven_day") or window == "overage" or "weekly" in str(error).lower():
        return None
    return time.time() + float(retry_after)


def near(resets_at: float | None) -> bool:
    return resets_at is not None and resets_at - time.time() <= MAX_WAIT_S


def clock_text(moment: float) -> str:
    return datetime.fromtimestamp(moment).strftime("%H:%M")


# ------------------------------------------------------------------------------------------------- run and files


def new_run() -> str:
    return uuid.uuid4().hex


@contextmanager
def one_run(run_id: str | None = None) -> Iterator[None]:
    """Everything inside, also in child processes, is one run (also usable as a decorator).  ``run_id`` (:func:`new_run`)
    ties together what is started one after another."""
    if os.environ.get(RUN_ENV):
        yield
        return
    os.environ[RUN_ENV] = run_id or new_run()
    try:
        yield
    finally:
        os.environ.pop(RUN_ENV, None)


def _run_id() -> str:
    return os.environ.get(RUN_ENV) or _PROCESS_RUN


def _reports(project: Path | str) -> Path:
    root = Path(project).resolve()
    if root.parts[-3:] == ("products", "scan_cad", "outdoor"):  # the outdoor zone belongs to its capture
        root = root.parents[2]
    return root / "reports"


def _read(project: Path | str) -> dict[str, Any]:
    try:
        data = json.loads((_reports(project) / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, text: str) -> None:
    from samcloud.dxf.jobs import replace_with_retry

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(text, encoding="utf-8")
        replace_with_retry(temporary, path)
    except OSError as error:  # only the display and the stop button need it
        LOGGER.warning("limit wait: %s not written (%s)", path.name, type(error).__name__)


def _waits(project: Path | str) -> list[dict[str, Any]]:
    data = _read(project)
    return list(data.get("waits") or []) if data.get("run") == _run_id() else []


def run_waited(project: Path | str) -> float:
    """Seconds all processes of the present run have waited for this project (finished waits)."""
    return sum(float(item.get("seconds") or 0) for item in _waits(project))


def _process_started(pid: int) -> float | None:
    """Creation time of a living process; None when it does not live (0.0 without psutil)."""
    try:
        import psutil
    except ImportError:
        return 0.0
    try:
        return float(psutil.Process(pid).create_time())
    except (psutil.Error, ValueError):
        return None


def current(project: Path | str | None) -> dict[str, Any] | None:
    """The wait that goes on now (``id, scope, since, resets_at, resume_at, stopping``), None when nobody waits."""
    if project is None:
        return None
    entry = _read(project).get("waiting")
    try:
        started = _process_started(int(entry["pid"]))
        if started is None or abs(started - float(entry["pid_started_at"])) > 1.0:
            return None  # its process died
        return {**entry, "stopping": _stop_requested(project, str(entry["id"]))}
    except (TypeError, KeyError, ValueError):
        return None


def seconds_since(project: Path | str, moment: float) -> float:
    """Waiting time after ``moment`` (epoch) with the whole of the present wait: how much later the run ends."""
    data, now = _read(project), current(project)
    total = sum(float(item.get("seconds") or 0) for item in data.get("waits") or [] if float(item.get("since") or 0) >= moment)
    return total + (float(now["resume_at"]) - float(now["since"]) if now and float(now["since"]) >= moment else 0.0)


def _stop_requested(project: Path | str, wait_id: str) -> bool:
    try:
        return (_reports(project) / STOP).read_text(encoding="utf-8").strip() == wait_id
    except OSError:
        return False


def request_stop(project: Path | str) -> bool:
    """The user does not want to wait: the run goes on without the AI. False when nobody waits any more."""
    entry = current(project)
    if entry is None:
        return False
    _write(_reports(project) / STOP, str(entry["id"]))
    return _stop_requested(project, str(entry["id"]))


def abort() -> None:
    """The job of this process is cancelled: end a wait that is going on."""
    _ABORT.set()


# ------------------------------------------------------------------------------------------------- waiting


def _free_gpu(log: Callable[[str], None]) -> None:
    from samcloud.core.gpu_memory import describe_release, release_cuda_memory, torch_memory

    try:
        if torch_memory() is not None:
            log(f"GPU while waiting: {describe_release(release_cuda_memory())}")
    except Exception as error:  # noqa: BLE001
        LOGGER.info("limit wait: GPU memory not released (%s)", type(error).__name__)


def wait(project: Path | str, resets_at: float | None, *, scope: str = "", log: Callable[[str], None] = LOGGER.info,
         tick: Callable[[str], None] | None = None, cancelled: Callable[[], bool] | None = None) -> Wait | None:
    """Wait until shortly after ``resets_at``.  None: not waited (no reset, too far away, :data:`MAX_WAITS` used up, or the
    user ended a wait of this run before).  ``tick(text)`` gets the progress text at the start and every :data:`TICK_S`."""
    global _done_s, _since, _done_awake_s, _since_awake
    if not near(resets_at):
        return None
    assert resets_at is not None
    with _LOCK:
        waits = _waits(project)
        if any(item.get("outcome") == "stopped" for item in waits):
            log("Claude usage limit: waiting was ended by the user for this run, going on without the AI")
            return None
        if len(waits) >= MAX_WAITS:
            log(f"Claude usage limit: already waited {MAX_WAITS} times in this run, not waiting again")
            return None
        _ABORT.clear()
        path, wait_id = _reports(project) / STATE, uuid.uuid4().hex
        since, begin = time.time(), time.monotonic()
        resume_at = max(resets_at, since) + MARGIN_S
        _write(path, json.dumps({"run": _run_id(), "waits": waits, "waiting": {
            "id": wait_id, "scope": str(scope), "pid": os.getpid(), "pid_started_at": _process_started(os.getpid()),
            "since": since, "resets_at": resets_at, "resume_at": resume_at}}))
        text = f"waiting for the Claude usage limit until {clock_text(resume_at)}"
        log(f"Claude usage limit reached: {text} (reset {clock_text(resets_at)}, wait {len(waits) + 1} of at most "
            f"{MAX_WAITS}); then it goes on with what is open")
        _free_gpu(log)
        outcome, next_tick = "resumed", begin
        _since, _since_awake = begin, awake.clock()
        try:
            while time.time() < resume_at:
                if _ABORT.is_set() or (cancelled is not None and cancelled()):
                    outcome = "cancelled"
                    break
                if _stop_requested(project, wait_id):
                    outcome = "stopped"
                    break
                if tick is not None and time.monotonic() >= next_tick:
                    next_tick = time.monotonic() + TICK_S
                    tick(text)
                _sleep(min(POLL_S, max(0.05, resume_at - time.time())))
        except BaseException:
            outcome = "cancelled"
            raise
        finally:
            seconds = time.monotonic() - begin
            _done_s, _since = _done_s + seconds, None
            _done_awake_s, _since_awake = _done_awake_s + awake.clock() - _since_awake, None
            waits.append({"scope": str(scope), "since": since, "resets_at": resets_at, "seconds": round(seconds, 1),
                          "outcome": outcome})
            _write(path, json.dumps({"run": _run_id(), "waits": waits, "waiting": None}))
        log({"resumed": f"Claude usage limit: going on after {seconds / 60:.0f} min of waiting",
             "stopped": "Claude usage limit: waiting ended by the user, what is there is exported",
             "cancelled": "Claude usage limit: waiting ended, the job is cancelled"}[outcome])
        return Wait(outcome, seconds, resets_at)


__all__ = ["MAX_WAITS", "MAX_WAIT_S", "Wait", "abort", "clock_text", "current", "near", "new_run", "one_run", "request_stop", "reset_of",
           "run_waited", "seconds_since", "wait", "waited", "working_clock"]
