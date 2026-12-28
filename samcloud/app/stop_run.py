# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stop only the run the user confirmed, including workers from an earlier app session."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path

from samcloud.app import export_queue, splat_jobs
from samcloud.app.continue_run import ADJUSTMENT, CLASSIFICATION, stopped_at, waits_for_control_points
from samcloud.app.workflow_results import _found, locked_run, steps_of_finished_cloud, stopped_after_cloud
from samcloud.assistant import limit_wait
from samcloud.core.outdated import is_outdated
from samcloud.core.processes import kill_tree, pid_reused, recorded_run
from samcloud.core.sparse_model import sparse_points_path
from samcloud.drone import env_job
from samcloud.dxf.job_runner import DxfJobRunner
from samcloud.engine import step_times
from samcloud.scan.status import read_json
from samcloud.splat import meta as splat_meta

_WORKERS = {"samcloud.engine.pipeline", "samcloud.engine.export_las", "samcloud.engine.auto_dxf",
            "samcloud.scan.run", "samcloud.scan.classify", "samcloud.app.processing",
            "samcloud.dxf.jobs", "samcloud.drone.run_environment"}


def _belongs_to(process, directory: Path) -> bool:
    """A copied project can still contain the live PID and start time of the original."""
    args = process.cmdline()
    if not process.name().lower().startswith("python") or len(args) < 3:
        return False
    if "-m" in args and "-c" not in args:
        if args[args.index("-m") + 1] not in _WORKERS:
            return False
    elif Path(args[1]).name not in {module.rsplit(".", 1)[-1] + ".py" for module in _WORKERS}:
        return False
    paths = {"--project": directory, "--outdir": directory / "products",
             "--output": directory / "products" / "classified" / "classified.las"}
    for index, arg in enumerate(args):
        key, _, value = arg.partition("=")
        if key in paths:
            path = Path(value or args[index + 1])
            if not path.is_absolute():
                path = Path(process.cwd()) / path
            return path.resolve() == paths[key]
    return False


def _launcher(process):
    """Windows venv python.exe starts another Python with the same arguments and waits for it."""
    import psutil

    if os.name == "nt":
        try:
            parent = process.parent()
            if (parent and parent.pid != os.getpid() and parent.name().lower() in {"python.exe", "pythonw.exe"}
                    and parent.cmdline() == process.cmdline()):
                return parent
        except psutil.Error:
            pass
    return process


def targets(manager, directory: Path) -> tuple:
    """Take a snapshot for the confirmation dialog. psutil process equality includes creation time."""
    try:
        import psutil
    except ImportError:
        return ()

    directory = directory.resolve()
    products = directory / "products"
    roots = []

    def add(pid, *, birth=None, started=None, managed=False):
        try:
            pid = int(pid)
            if pid <= 0 or pid == os.getpid():
                return
            process = psutil.Process(pid)
            if not managed:
                if birth is not None:
                    if process.create_time() != float(birth):
                        return
                elif pid_reused(pid, started) or process.create_time() > datetime.fromisoformat(started).timestamp() + 1:
                    return
                if not _belongs_to(process, directory):
                    return
            root = _launcher(process)
            if root not in roots and root not in psutil.Process().parents():
                roots.append(root)
        except (IndexError, OSError, TypeError, ValueError, psutil.Error):
            return

    if process := manager.current_process(directory):
        add(process.pid, managed=True)
    if locked := locked_run(directory):
        add(locked[0], started=locked[1])
    if record := recorded_run(products):
        add(record["pid"], birth=record["pid_started_at"])
    for folder, key in (("dxf", "started"), ("environment", "started_at")):
        job = read_json(products / folder / "job_status.json")
        if job.get("state") != "running":
            continue
        if folder == "dxf" and job.get("pid") is None:
            controller = export_queue.page_state_for(directory).controller
            starting = getattr(getattr(controller, "runner", None), "_process", None)
            if starting is not None and starting.poll() is None:
                add(starting.pid, managed=True)
        else:
            add(job.get("pid"), birth=job.get("pid_started_at"), started=job.get(key))
    if wait := limit_wait.current(directory):
        add(wait["pid"], birth=wait["pid_started_at"])
    return tuple(roots)


def _restore_workflow(directory: Path, project: dict, started: float) -> None:
    """Keep the previous completed steps only up to the first result replaced by this run."""
    processing = project.setdefault("processing", {})
    workflow = project.setdefault("workflow", {})
    previous = processing.pop("previous_workflow", {}) if workflow.get("alignment") == "running" or (
        workflow.get("alignment") == "skipped" and workflow.get("classification") == "running") else {}
    if not previous:
        previous = dict.fromkeys(_found(project, directory, before=started), "completed")
    products = directory / "products"
    cloud = products / "classified" / "classified.ply"
    points = sparse_points_path(products / "sparse")
    changed = False
    for phase, path in (("alignment", points), ("control_points", directory / "reports" / "control_points_report.json"),
                        ("dense_cloud", products / "dense" / "fused.ply"), ("classification", cloud),
                        ("refinement", cloud), ("export", cloud.with_suffix(".las"))):
        if path and path.is_file() and path.stat().st_mtime >= started:
            changed = True
        if phase in {"dense_cloud", "classification"} and is_outdated(products, "dense" if phase == "dense_cloud" else "classified"):
            changed = True
        if not changed and previous.get(phase) in {"completed", "waiting", "skipped"} and workflow.get(phase) != "waiting":
            workflow[phase] = previous[phase]
        elif changed and workflow.get(phase) == "completed":
            workflow[phase] = "not_started"
    if processing.get("progress", {}).get("stage") == "Optimizing control points":
        workflow["control_points"] = "waiting"
    for key, value in workflow.items():
        if value in ("running", "queued"):
            workflow[key] = "not_started"
    note = stopped_after_cloud(directory)
    if note and not note.get("superseded"):
        workflow.update(steps_of_finished_cloud(workflow, directory))


def stop_run(manager, projects, directory: Path, expected: tuple) -> bool:
    """Called off the UI thread, with the manager's completion watcher held back."""
    roots = [root for root in targets(manager, directory) if root in expected]
    if not roots:
        return False
    products = directory / "products"
    started = min(root.create_time() for root in roots)
    full_run = locked_run(directory) is not None
    record = recorded_run(products)
    environment = read_json(products / "environment" / "job_status.json")
    shared = export_queue.page_state_for(directory)
    shared.stopping = True
    stopped = set()
    try:
        for root in roots:
            if root.pid not in stopped:
                stopped.update(kill_tree(root))
        if not stopped:
            return False
        manager.forget_stopped(directory, stopped)
        shared.queue.clear()
        shared.forced = shared.job = shared.manual = shared.step = None
        shared.running, shared.limit_run = False, ""
        shared.outcome = export_queue.no_outcome()
        splat_jobs.drop_waiting(directory)
    finally:
        shared.stopping = False
    if environment.get("pid") in stopped:
        env_job.mark_cancelled(directory, environment["pid"])
    runner = DxfJobRunner(directory)
    job = runner.status()
    if job.get("pid") in stopped or (job.get("pid") is None and job.get("stage") == "Starting"):
        runner.mark_cancelled(job.get("pid"))
    splat_file = splat_meta.splat_directory(directory) / "splat_status.json"
    splat = read_json(splat_file)
    if splat.get("state") == "running" and splat.get("pid") in stopped:
        splat_meta.write_json(splat_file, splat_meta.ended(directory, splat, "cancelled", "splat.status.cancelled"))

    project = projects.load(directory)
    processing = project.setdefault("processing", {})
    workflow = project.get("workflow") or {}
    full_run = full_run or workflow.get("alignment") == "running"
    scan_run = workflow.get("alignment") == "skipped" and (
        workflow.get("classification") == "running" or (record or {}).get("phase") == "acquisition")
    paused = (full_run or (record or {}).get("phase") == "dense_cloud") and waits_for_control_points(directory, started)
    continued = not full_run and not scan_run and (record or {}).get("phase") == "dense_cloud"
    if paused:  # the alignment is finished and in place: only the search for the control points was stopped
        full_run = False
    if full_run:
        # The existing extractor check rebuilds the database, including SQLite sidecars, on the next full start.
        marker = products / "database_features.json"
        if marker.is_file():
            marker.write_text("{}", encoding="utf-8")
    _restore_workflow(directory, project, started)
    processing.pop("continue_at", None)
    if (paused or continued) and stopped_after_cloud(directory) is None:
        processing["continue_at"] = note = stopped_at(project, directory, started)
        step = ADJUSTMENT if paused else note["step"]
        note["step"] = step
        project["workflow"].update(
            alignment="completed", control_points="waiting" if step == ADJUSTMENT else "completed",
            dense_cloud="completed" if step == CLASSIFICATION else "not_started",
            classification="not_started", refinement="not_started", export="not_started")
    progress = {"percent": 0, "stage": "Stopped by you", "detail": "", "restart": full_run or scan_run}
    if not progress["restart"]:
        if environment.get("pid") in stopped:
            progress["job"] = "environment"
        elif job.get("pid") in stopped:
            progress["job"] = "dxf"
    processing.update(last_error="", completed_at=datetime.now(timezone.utc).isoformat(), progress=progress)
    projects.save(directory, project)
    progress_file = directory / "reports" / "progress.json"
    if progress_file.is_file() and progress_file.stat().st_mtime >= started:
        step_times._write(progress_file, progress)
    times = directory / "reports" / step_times.FILE
    timing = read_json(times)
    if timing.get("running"):
        step_times.StepTimes(directory, data=timing)._store()
    return True
