# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Gaussian splat runs started from the app: one at a time and never next to another heavy graphics card job.

A run is an own process (``python -m samcloud.splat.run``) that writes ``products/splat/splat_status.json``. The page only
reads that file, so progress survives a page reload and an app restart. A requested run waits here while a pipeline or a
DXF/IFC job works; ``create_application`` calls ``tick`` every second. A new project gets its splat from the pipeline itself,
after the point cloud is classified and filtered (same process, same status file); a run asked for here starts from the same cloud.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock, Thread
from typing import Any

from samcloud.acquisition.scan import is_scan
from samcloud.app import export_queue
from samcloud.app.i18n import t, translate_or
from samcloud.core.paths import PROJECT_ROOT
from samcloud.app.workflow_results import run_alive, shown_workflow
from samcloud.assistant import limit_wait
from samcloud.splat import trainer
from samcloud.splat.meta import cancel_run, ended, load_splat_meta, load_splat_status, splat_directory, write_json
from samcloud.splat.settings import read_splat_settings, splat_settings, write_splat_settings

LOGGER = logging.getLogger(__name__)
_WINDOWS_NO_CONSOLE = 0x08000000

_lock = RLock()
_processes: dict[Path, subprocess.Popen] = {}
_waiting: list[Path] = []  # shortcut: kept in memory only, a restart of the app forgets a run that has not started yet
_start_errors: dict[Path, str] = {}
CHECK_AGAIN_S = 600.0  # a failed test drawing is repeated by itself when a page is opened, at most this often
_checked: dict[str, float] = {}  # environments of gsplat this app has tested, and when
_check_wanted = False
_check_thread: Thread | None = None
_checks_done = 0


def _manager() -> Any:
    from samcloud.app.state import state  # state imports the processing manager, which imports this module

    return state


def load_project(project_dir: Path | str) -> dict[str, Any]:
    return _manager().projects.load(Path(project_dir))


def splat_visible(project_dir: Path | str | None) -> bool:
    """Whether the project shows its Gaussian splat section (switched on, and not a laser scan)."""
    try:
        return project_dir is not None and read_splat_settings(project_dir)["enabled"]
    except Exception:  # noqa: BLE001 - an unreadable project file must not break the navigation
        return False


def cloud_ready(project: dict[str, Any], project_dir: Path | str) -> bool:
    """The splat uses the final cameras of the dense cloud."""
    return not is_scan(project) and shown_workflow(project, project_dir).get("dense_cloud") == "completed"


def status(project_dir: Path | str) -> dict[str, Any]:
    """``splat_status.json`` plus the states only the app knows: ``waiting`` and ``idle``."""
    project_dir = Path(project_dir).resolve()
    with _lock:
        if project_dir in _waiting:
            return {"state": "waiting"}
        process = _processes.get(project_dir)
        alive = process is not None and process.poll() is None
        error = _start_errors.get(project_dir)
    stored = load_splat_status(project_dir) or {"state": "idle"}
    if alive and stored["state"] != "running":  # just started, the file is still the one of the run before
        return {"state": "running", "step": "", "progress": 0.0}
    if error:
        return ended(project_dir, {}, "failed", "", error)
    return stored


def computing_seconds(project_dir: Path | str) -> float | None:
    """Computing time of the finished splat, None when the project shows none."""
    meta = load_splat_meta(project_dir) if splat_visible(project_dir) else None
    total = (meta or {}).get("total_s")
    return float(total) if isinstance(total, (int, float)) else None


def step(project_dir: Path | str) -> dict[str, Any]:
    """The optional workflow step: ``{"status", "percent"}`` with the status names of the other steps."""
    current = status(project_dir)
    state, percent = current["state"], round(100 * min(1.0, max(0.0, float(current.get("progress") or 0))))
    if state == "idle":
        workflow = shown_workflow(load_project(project_dir), project_dir)
        if (meta := load_splat_meta(project_dir)) is not None:
            state = "stale" if meta.get("outdated") else "done"
        elif any(workflow.get(phase) in {"running", "queued"} for phase in ("alignment", "dense_cloud", "classification", "refinement")):
            state = "waiting"  # its turn comes after the filters
        else:
            state = "ready" if workflow.get("dense_cloud") == "completed" else "not_started"
    elif state == "done" and current.get("outdated"):
        state = "stale"
    names = {"waiting": "queued", "done": "completed"}
    return {"status": names.get(state, state), "percent": percent}


def _projects() -> set[Path]:
    """Every project of the app, and the open one wherever it lies."""
    manager = _manager()
    projects = {path.parent.resolve() for path in Path(manager.projects.projects_directory).glob("*/project.samcloud.yml")}
    return projects | ({Path(manager.active_project_directory).resolve()} if manager.active_project_directory else set())


def command_line_run(project_dir: Path | str) -> bool:
    """Whether a run works on this project that this app did not start (command line, or before a restart of the app)."""
    project_dir = Path(project_dir)
    return run_alive(project_dir) is not None and not _manager().processing.is_running(project_dir)


def require_no_run(project_dir: Path | str) -> None:
    """Called before every job that writes into the project: raises ValueError next to a run of the command line."""
    if command_line_run(project_dir):
        raise ValueError(t("processing.error.job_running"))


def running_project() -> Path | None:
    """The project whose splat is being computed, also by the command line or an earlier start of the app."""
    with _lock:
        for project_dir, process in _processes.items():
            if process.poll() is None:
                return project_dir
    for project_dir in _projects():
        if (load_splat_status(project_dir) or {}).get("state") == "running":
            return project_dir
    return None


def require_idle() -> None:
    """Called before every other heavy job: raises ValueError while a splat is being computed."""
    project_dir = running_project()
    if project_dir is not None:
        raise ValueError(t("splat.error.blocks_other_jobs", project=project_dir.name))


def waiting_hint() -> str:
    """Why a requested splat has not started: another job computes, or keeps the card while its AI waits for its limit."""
    waits = [entry for project_dir in _projects() if (entry := limit_wait.current(project_dir))]
    if waits:
        return t("splat.waiting_hint_limit", time=limit_wait.clock_text(max(float(entry["resume_at"]) for entry in waits)))
    return t("splat.waiting_hint")


def busy() -> bool:
    return (_manager().processing.any_running() or export_queue.any_running() or export_queue.gpu_step_waiting()
            or running_project() is not None or any(run_alive(project_dir) is not None for project_dir in _projects()))


def request(project_dir: Path | str, quality: str | None = None) -> None:
    """Compute the splat now, or as soon as the graphics card is free."""
    project_dir = Path(project_dir).resolve()
    require_no_run(project_dir)
    project = load_project(project_dir)
    if not cloud_ready(project, project_dir):
        raise ValueError(t("splat.error.no_dense"))
    available = trainer.usable(splat_settings(project)["trainer"])
    if not available["ok"]:
        raise ValueError(reason_text(available.get("reason_key")))
    if status(project_dir)["state"] in ("waiting", "running"):
        raise ValueError(t("splat.error.already_running"))
    if quality is not None:
        write_splat_settings(project_dir, quality=quality)
    with _lock:
        _start_errors.pop(project_dir, None)
        _waiting.append(project_dir)
    tick()


def want_check(kind: str, *, now: bool = False) -> None:
    """A page shows whether gsplat is there: test that it can also draw, see :func:`tick`.

    Once per state of the environment, a failed one again after a while or at once with ``now``."""
    global _check_wanted
    if kind != "gsplat" or os.environ.get("SAMCLOUD_SPLAT_CHECK") == "0":
        return
    environment = trainer.environment()
    known, tested = trainer.last_check(environment), _checked.get(str(environment))
    if now or ((known is None or known["error"]) and (tested is None or time.monotonic() - tested > CHECK_AGAIN_S)):
        _checked[str(environment)] = time.monotonic()
        _check_wanted = True


def checks_done() -> int:
    """Rises with every finished test drawing, so that an open page can show its result."""
    return _checks_done


def _check_trainer() -> None:
    global _checks_done
    try:
        trainer.check_drawing(trainer.CHECK_FILE.with_suffix(".log"), cwd=PROJECT_ROOT)
    except Exception as error:  # noqa: BLE001 - the page shows it, a run tests again itself
        LOGGER.warning("splat trainer check: %s", error)
    finally:
        _checks_done += 1


def tick() -> None:
    """Every second for the whole app: start the next waiting run when nothing else uses the graphics card."""
    global _check_wanted, _check_thread
    if not _waiting and not _check_wanted:
        return
    if busy():
        return
    if not _waiting:
        if _check_thread is None or not _check_thread.is_alive():
            _check_wanted = False
            _check_thread = Thread(target=_check_trainer, name="splat-trainer-check", daemon=True)
            _check_thread.start()
        return
    with _lock:
        if not _waiting:
            return
        project_dir = _waiting.pop(0)
        try:
            _processes[project_dir] = _launch(project_dir)
        except Exception as error:  # noqa: BLE001 - shown in the section; the next waiting project still starts
            LOGGER.exception("splat run could not start")
            _start_errors[project_dir] = str(error)


def _launch(project_dir: Path) -> subprocess.Popen:
    command = [sys.executable, "-m", "samcloud.splat.run", "--project", str(project_dir),
               "--quality", read_splat_settings(project_dir)["quality"]]
    log = project_dir / "reports" / "splat.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        return subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=output, stderr=subprocess.STDOUT,
                                creationflags=_WINDOWS_NO_CONSOLE if sys.platform == "win32" else 0)


def drop_waiting(project_dir: Path) -> None:
    """Forget only this project's pending splat when its source run is stopped."""
    with _lock:
        if project_dir in _waiting:
            _waiting.remove(project_dir)


def cancel(project_dir: Path | str) -> None:
    """Take a waiting run out of the queue, or end the running one with its trainer."""
    project_dir = Path(project_dir).resolve()
    with _lock:
        if project_dir in _waiting:
            _waiting.remove(project_dir)
            return
        process = _processes.get(project_dir)
    if cancel_run(project_dir) or process is None or process.poll() is not None:
        return
    import psutil  # here, so that the app opens without it

    # Started a moment ago: no status of its own yet
    family = [*psutil.Process(process.pid).children(recursive=True), process]
    for member in family:
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait(timeout=20)
    now = datetime.now(timezone.utc).isoformat()
    write_json(splat_directory(project_dir) / "splat_status.json",
               ended(project_dir, {"step": "", "progress": 0.0, "started_at": now, "updated_at": now}, "cancelled", "splat.status.cancelled"))


def reason_text(key: str | None) -> str:
    """Text of a ``reason_key`` / ``message_key`` of samcloud.splat ("" without a key)."""
    if not key:
        return ""
    return translate_or(key, translate_or(f"splat.{key}", str(key)))


def step_text(name: str | None) -> str:
    """Text of a run step; ``train_3`` is the training of the third area."""
    if not name:
        return t("splat.step.starting")
    if area := re.fullmatch(r"train_(\d+)", name):
        return t("splat.step.train_area", number=area[1])
    return translate_or(f"splat.step.{name}", name.replace("_", " "))
