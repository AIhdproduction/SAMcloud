# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Background job for the outdoor environment chain, controlled purely through files.

The UI never talks to the worker process directly: ``start_environment_job`` launches
``python -m samcloud.drone.run_environment`` and records the run in
``products/environment/job_status.json``; ``environment_job_status`` merges that file with the
chain's own ``state.json`` (and the QA report) so a page only has to poll files.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from samcloud.core.paths import PROJECT_ROOT
from samcloud.core.processes import pid_reused, process_started

logger = logging.getLogger(__name__)

#: Display order of the chain (mirrors ``run_environment.STEPS``; kept local so the UI need not import the heavy chain).
ENVIRONMENT_STEPS: tuple[str, ...] = (
    "load", "semantics", "terrain", "vegetation", "pavement", "tin",
    "buildings", "site", "scene", "ai_review", "export", "qa", "report",
)
_TERMINAL = {"done", "failed", "skipped"}
_WINDOWS_NO_CONSOLE = 0x08000000
_ERROR_MAX_CHARS = 140
FOLLOW_S = 2.0  # how often :func:`follow_ai` looks

_handles: dict[str, subprocess.Popen] = {}
_lock = threading.Lock()


def environment_dir(project_dir: Path | str) -> Path:
    """Folder holding the chain's state, QA report and the job status."""
    return Path(project_dir) / "products" / "environment"


def job_status_path(project_dir: Path | str) -> Path:
    """Location of ``job_status.json``."""
    return environment_dir(project_dir) / "job_status.json"


def _read_json(path: Path, default: Any = None) -> Any:
    from samcloud.assistant.history import _read_text  # waits while a writer replaces the file (Windows); lazy: heavy imports

    try:
        return json.loads(_read_text(path))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    from samcloud.dxf.jobs import replace_with_retry  # lazy: heavy imports

    replace_with_retry(tmp, path)  # Windows refuses it while a poller has the file open


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _pid_alive(pid: int) -> bool:
    """Prefer the native process query. Windows may deny access to tasklist."""
    from samcloud.dxf.job_runner import is_process_alive

    return process_started(pid) is not None or is_process_alive(pid)


def _short(text: Any) -> str:
    one_line = " ".join(str(text or "").split())
    return one_line if len(one_line) <= _ERROR_MAX_CHARS else one_line[: _ERROR_MAX_CHARS - 1] + "…"


def build_command(project_dir: Path | str, rerun_all: bool, *, steps: str | list[str] | tuple[str, ...] | None = None,
                  cad_only: bool = False, ai_review_fresh: bool | str = False) -> list[str]:
    """Command line of the chain subprocess; ``--no-resume`` only for a full recompute.

    ``steps`` (e.g. ``"scene,export,qa"``) runs only those steps and their descendants; ``cad_only`` makes the export step
    write only IFC + DXF + publish (the fast run after an AI-assistant edit); ``ai_review_fresh`` adds
    ``--ai-review-fresh 1`` (earlier automatic-review edits undone through the history, review stamp ignored), "open"
    continues the last review with the elements it left open.
    """
    command = [sys.executable, "-m", "samcloud.drone.run_environment", "--project", str(project_dir)]
    if rerun_all:
        command.append("--no-resume")
    if steps:
        names = [str(name).strip() for name in (steps.split(",") if isinstance(steps, str) else steps) if str(name).strip()]
        unknown = [name for name in names if name not in ENVIRONMENT_STEPS]
        if unknown:
            raise ValueError(f"unknown environment step(s): {', '.join(unknown)}")
        if names:
            command += ["--steps", ",".join(names)]
    if cad_only:
        command.append("--cad-only")
    if ai_review_fresh:
        command += ["--ai-review-fresh", "open" if ai_review_fresh == "open" else "1"]
    return command


def _is_running(record: dict[str, Any]) -> bool:
    pid = int(record.get("pid") or 0)
    return record.get("state") == "running" and _pid_alive(pid) and not pid_reused(pid, record.get("started_at"), record.get("pid_started_at"))


def _current_job(project: Path) -> tuple[dict[str, Any], bool]:
    """The job record and whether the job still runs."""
    record = _read_json(job_status_path(project), {}) or {}
    running = _is_running(record)
    if record.get("state") == "running" and not running:
        with _lock:  # _watch drops the handle and records the exit under this lock: a handle means "not recorded yet"
            record = _read_json(job_status_path(project), {}) or {}
            running = record.get("state") == "running" and str(project) in _handles
    return record, running


def _watch(project_dir: Path, process: subprocess.Popen, started_at: str) -> None:
    """Record the exit of ``process`` in job_status.json (daemon thread)."""
    code = process.wait()
    with _lock:
        if _handles.get(str(project_dir)) is process:  # a newer job of the project may have taken the place
            del _handles[str(project_dir)]
        record = _read_json(job_status_path(project_dir), {}) or {}
        if record.get("started_at") != started_at or record.get("state") == "cancelled":
            return
        record.update(state="finished" if code == 0 else "failed", returncode=code, finished_at=_now(),
                      error=None if code == 0 else f"exit code {code}")
        _write_json(job_status_path(project_dir), record)


def mark_cancelled(project: Path, pid: int) -> None:
    """The launcher was stopped by the user. Its watcher may have recorded its exit already."""
    with _lock:
        record = _read_json(job_status_path(project), {}) or {}
        if record.get("pid") == pid and record.get("state") in {"running", "failed"}:
            record.update(state="cancelled", finished_at=_now(), error=None, returncode=None)
            _write_json(job_status_path(project), record)


def start_environment_job(project_dir: Path | str, rerun_all: bool = False, *, steps: str | list[str] | tuple[str, ...] | None = None,
                          cad_only: bool = False, ai_review_fresh: bool | str = False) -> dict[str, Any]:
    """Start the environment chain in a background subprocess and return the new job record.

    Only one job per project may run: raises ``RuntimeError`` while ``job_status.json`` says running and its pid is alive.
    ``steps`` / ``cad_only`` see :func:`build_command` (the record carries them as ``steps`` / ``cad_only`` when given).
    """
    project = Path(project_dir)
    with _lock:
        current = _read_json(job_status_path(project), {}) or {}
        if _is_running(current):
            raise RuntimeError("environment job already running")
        out = environment_dir(project)
        out.mkdir(parents=True, exist_ok=True)
        command = build_command(project, rerun_all, steps=steps, cad_only=cad_only) if (steps or cad_only) else build_command(project, rerun_all)
        if ai_review_fresh:
            command += ["--ai-review-fresh", "open" if ai_review_fresh == "open" else "1"]
        started_at = _now()
        with (out / "job.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, text=True,
                creationflags=_WINDOWS_NO_CONSOLE if sys.platform == "win32" else 0,
            )
        record = {"state": "running", "pid": process.pid, "started_at": started_at, "finished_at": None,
                  "rerun_all": bool(rerun_all), "returncode": None, "error": None, "command": command}
        record["pid_started_at"] = process_started(process.pid)
        if steps or cad_only:
            record["steps"] = command[command.index("--steps") + 1] if "--steps" in command else None
            record["cad_only"] = bool(cad_only)
        _write_json(job_status_path(project), record)
        _handles[str(project)] = process
    threading.Thread(target=_watch, args=(project, process, started_at), daemon=True).start()
    return record


def _ai_progress(project_dir: Path | str, since: float) -> tuple[float, str] | None:
    """(time, text) of the last ``ai_progress.json`` of a chain that started at ``since`` (epoch), None without one."""
    said = _read_json(environment_dir(project_dir) / "ai_progress.json", None)
    try:
        moment = float(said["updated_at"])
        return (moment, str(said.get("text") or "")) if moment >= since else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


@contextmanager
def follow_ai(project_dir: Path | str, heard: Callable[[str], None]) -> Iterator[None]:
    """While a chain of ``project_dir`` runs in a process of its own inside the block: ``heard(text)`` for everything its AI
    reports, "" = it does nothing now.  The caller stays the only one that writes its own progress file."""
    since, stop = time.time(), threading.Event()

    def watch() -> None:
        last = None
        while True:
            ended = stop.wait(FOLLOW_S)
            said = _ai_progress(project_dir, since)
            if said is not None and said != last:
                last = said
                try:
                    heard(said[1])
                except Exception as error:  # noqa: BLE001 - progress display only
                    logger.info("AI progress of the chain not shown (%s)", type(error).__name__)
            if ended:
                return

    thread = threading.Thread(target=watch, name="follow-ai", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def is_environment_job_running(project_dir: Path | str) -> bool:
    """True while this project's environment job is running."""
    return _current_job(Path(project_dir))[1]


def qa_summary(project_dir: Path | str) -> dict[str, Any] | None:
    """``{passed, total, failed}`` from products/environment/qa_cad_report.json, or None when absent."""
    results = _read_json(environment_dir(project_dir) / "qa_cad_report.json")
    if not isinstance(results, list):
        return None
    rows = [item for item in results if isinstance(item, dict)]
    failed = [str(item.get("rule", "?")) for item in rows if not item.get("ok")]
    return {"passed": len(rows) - len(failed), "total": len(rows), "failed": failed}


def environment_job_status(project_dir: Path | str) -> dict[str, Any]:
    """Merged job + chain status.

    Keys: ``state`` (idle / running / finished / failed), ``running``, ``pid``, ``started_at``, ``finished_at``,
    ``rerun_all``, ``error``, ``steps`` (one ``{name, status, seconds, error}`` per chain step; status is done / failed /
    skipped / running / pending), ``progress`` (0..1), ``activity`` (what the AI of the running job does now, "" = nothing) and
    ``qa``.
    """
    project = Path(project_dir)
    record, running = _current_job(project)
    state_path = environment_dir(project) / "state.json"
    raw = _read_json(state_path, {}) or {}
    raw_steps = raw.get("steps", {}) if isinstance(raw, dict) else {}
    state = str(record.get("state") or "idle")
    if state == "running" and not running:
        # The worker vanished without the watcher recording its exit (e.g. the app restarted).
        finished = raw_steps.get("report", {}).get("status") in ("done", "skipped")
        state = "finished" if finished else "failed"
        record = {**record, "error": None if finished else "interrupted"}
    if running and record.get("rerun_all"):
        # A full recompute starts from an empty state; ignore the previous run's leftovers until it rewrites the file.
        try:
            stale = state_path.stat().st_mtime < datetime.fromisoformat(str(record["started_at"])).timestamp()
        except (OSError, KeyError, ValueError):
            stale = False
        if stale:
            raw_steps = {}
    steps: list[dict[str, Any]] = []
    active_marked = False
    for name in ENVIRONMENT_STEPS:
        item = raw_steps.get(name) if isinstance(raw_steps.get(name), dict) else {}
        status = str(item.get("status") or "pending")
        if status not in _TERMINAL:
            status = "pending"
            if running and not active_marked:
                status, active_marked = "running", True
        error = _short(item["error"]) if status == "failed" and item.get("error") else (
            _short(item["reason"]) if status == "skipped" and item.get("reason") and "dependency" in str(item["reason"]) else "")
        seconds = item.get("seconds")
        steps.append({"name": name, "status": status, "seconds": float(seconds) if isinstance(seconds, (int, float)) else None,
                      "error": error})
    activity = ""
    if running:
        try:
            said = _ai_progress(project, datetime.fromisoformat(str(record["started_at"])).timestamp())
            activity = said[1] if said else ""
        except (KeyError, ValueError):
            pass
    finished_count = sum(1 for item in steps if item["status"] in _TERMINAL)
    return {
        "state": state, "running": running, "pid": record.get("pid"), "started_at": record.get("started_at"),
        "finished_at": record.get("finished_at"), "rerun_all": bool(record.get("rerun_all")),
        "error": record.get("error"), "steps": steps, "progress": finished_count / len(ENVIRONMENT_STEPS),
        "activity": activity, "qa": qa_summary(project),
    }
