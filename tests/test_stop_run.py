# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stop a synthetic project with real workers. No reconstruction or AI service is involved."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from datetime import datetime, timezone
import subprocess
import sys
import time

import psutil
import pytest

from samcloud.app import export_queue, processing, splat_jobs
from samcloud.app.pages import home, projects
from samcloud.app.state import state
from samcloud.app.stop_run import targets
from samcloud.app.workflow_results import run_alive, shown_workflow
from samcloud.assistant import limit_wait
from samcloud.core.processes import record_run
from samcloud.engine import pipeline
from test_apriltag_gui import _element, _page_user
from test_scan_pages import _home, _open
from test_workflow_results import _finished, _write_json


@pytest.fixture
def project(tmp_path, monkeypatch):
    directory = _open(tmp_path, scan=False).resolve()
    (directory / "products").mkdir()
    (directory / "reports").mkdir()
    monkeypatch.setattr(state.projects, "projects_directory", tmp_path)
    monkeypatch.setattr(state, "active_project_directory", directory)
    monkeypatch.setattr(state, "processing", processing.ProcessingManager(state))
    monkeypatch.setattr(export_queue, "_PAGE_STATES", {})
    monkeypatch.setattr(splat_jobs, "_waiting", [])
    monkeypatch.setattr(splat_jobs, "_processes", {})
    monkeypatch.setattr(home, "_render_recent_projects", lambda: None)
    return directory


@pytest.fixture
def worker():
    processes = []

    def launch(directory, *args):
        code = ("import subprocess, sys, time, os; from pathlib import Path; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)']); "
                "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(90)")
        ready = directory / f"worker_{len(processes)}"
        script = directory / "pipeline.py"
        script.write_text(code, encoding="utf-8")
        proc = subprocess.Popen([sys.executable, str(script), str(ready), *args, "--project", str(directory)])
        processes.append(proc)
        end = time.time() + 10
        while not ready.exists() or not ready.stat().st_size:
            assert time.time() < end
            time.sleep(0.02)
        proc.worker = psutil.Process(int(ready.read_text()))
        proc.family = [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)]
        assert len(proc.family) >= 2
        return proc

    yield launch
    for proc in processes:
        if proc.poll() is None:
            for member in [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)]:
                try:
                    member.kill()
                except psutil.NoSuchProcess:
                    pass
        proc.wait(timeout=10)


def _check_stopped(directory, proc):
    assert not psutil.wait_procs(proc.family, timeout=5)[1]
    assert not targets(state.processing, directory)
    assert run_alive(directory) is None
    document = state.projects.load(directory)
    for steps in (document["workflow"], shown_workflow(document, directory)):
        assert not {"running", "queued"}.intersection(steps.values())
    assert not projects._project_is_processing(directory)
    assert not document["processing"]["last_error"]
    assert document["processing"]["progress"]["stage"] == "Stopped by you"


def _lock(directory, proc):
    started = datetime.now().isoformat(timespec="seconds")
    (directory / "products" / pipeline.RUN_LOCK).write_text(f" {proc.worker.pid} {started}\n", encoding="utf-8")


def test_cli_tree_other_project_and_stale_confirmation(project, worker):
    other = _open(project.parent / "other", scan=False)
    foreign = worker(other)
    proc = worker(project)
    _lock(project, proc)
    assert run_alive(project)
    expected = targets(state.processing, project)
    assert state.processing.stop(project, expected)
    _check_stopped(project, proc)
    new = worker(project)
    _lock(project, new)
    assert not state.processing.stop(project, expected)
    assert new.poll() is None and foreign.poll() is None
    assert not state.processing.stop(other, expected)


@pytest.mark.parametrize("mode", ["none", "automatic", "after_alignment", "auto", "scan", "control_points", "export"])
def test_app_run_can_stop_and_start_again(project, worker, monkeypatch, mode):
    launched = []
    def launch(command, log, **options):
        launched.append(worker(project))
        return launched[-1]

    monkeypatch.setattr(state.processing, "_launch", launch)
    monkeypatch.setattr(processing, "pye57_missing", lambda: False)
    document = state.projects.load(project)
    if mode == "scan":
        document["acquisition"] = {"type": "scan", "scan": {"files": ["scan.e57"]}}
    elif mode == "control_points":
        _write_json(project / "control_points" / "detections.json", {})
    elif mode != "export":
        document["workflow"]["control_points_mode"] = mode
    state.projects.save(project, document)
    if mode == "control_points":
        state.processing.optimize_control_points(project)
    elif mode == "export":
        state.processing._start_export(project, document, ["export"])
    else:
        state.processing.start_pipeline(project)
    marker = project / "products" / "database_features.json"
    _write_json(marker, {"extractor": "test", "commercial": True})
    (project / "products" / "database.db").write_bytes(b"incomplete")
    _write_json(project / "reports" / "progress.json", {"stage": "Matching", "stages": [{"status": "running"}]})
    shared = export_queue.page_state_for(project)
    shared.queue = [("run_all", "next")]
    shared.job, shared.running = "run_all", True
    splat_jobs._waiting.append(project)
    assert state.processing.stop(project, targets(state.processing, project))
    _check_stopped(project, launched[0])
    assert not shared.running and not shared.queue and not shared.job and not splat_jobs._waiting
    assert "running" not in (project / "reports" / "progress.json").read_text()
    if mode in {"none", "automatic", "auto", "after_alignment"}:
        assert json.loads(marker.read_text()) == {}
    document = state.projects.load(project)
    document["settings"]["control_points"] = {"min_points": 4}
    state.projects.save(project, document)
    state.processing.start_pipeline(project)
    assert len(launched) == 2 and state.processing.is_running(project)
    assert state.processing.stop(project, targets(state.processing, project))
    _check_stopped(project, launched[1])


@pytest.mark.parametrize("kind", ["scan", "dxf", "environment", "limit"])
def test_after_app_restart_and_during_limit_wait(project, worker, kind):
    proc = worker(project)
    birth = proc.worker.create_time()
    record = {"state": "running", "pid": proc.worker.pid, "pid_started_at": birth,
              "started": datetime.now(timezone.utc).isoformat(), "action": "run_all"}
    if kind == "scan":
        record_run(project / "products", "acquisition", proc.worker.pid)
    elif kind != "limit":
        path = project / "products" / kind / "job_status.json"
        _write_json(path, {**record, "started_at": record["started"]})
    if kind in {"dxf", "limit"}:
        _write_json(project / "reports" / limit_wait.STATE, {"waiting": {
            **record, "id": "waiting", "since": time.time(), "resume_at": time.time() + 3600}})
        assert limit_wait.current(project)
    assert state.processing.stop(project, targets(state.processing, project))
    _check_stopped(project, proc)
    assert not limit_wait.current(project)
    if kind in {"dxf", "environment"}:
        assert json.loads(path.read_text())["state"] == "cancelled"


def test_stale_pid_copied_project_and_own_app_are_safe(project, worker):
    proc = worker(project)
    other = worker(project.parent)
    for pid, birth in [(proc.pid, psutil.Process(proc.pid).create_time() - 2),
                       (other.pid, psutil.Process(other.pid).create_time()), (os.getpid(), psutil.Process().create_time())]:
        _write_json(project / "products" / "dxf" / "job_status.json", {
            "state": "running", "pid": pid, "pid_started_at": birth})
        assert not targets(state.processing, project)
    assert proc.poll() is None and other.poll() is None


def test_already_finished_does_nothing(project):
    script = project / "pipeline.py"
    script.write_text("import time; time.sleep(0.5)", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script), "--project", str(project)])
    record_run(project / "products", "acquisition", proc.pid)
    expected = targets(state.processing, project)
    assert expected
    proc.wait(timeout=10)
    before = (project / "project.samcloud.yml").read_bytes()
    assert not state.processing.stop(project, expected)
    assert (project / "project.samcloud.yml").read_bytes() == before


@pytest.mark.parametrize("cli", [False, True])
def test_previous_cloud_is_unchanged(project, worker, monkeypatch, cli):
    directory, _ = _finished(project.parent / "previous")
    cloud = directory / "products" / "classified" / "classified.ply"
    before = cloud.read_bytes()
    monkeypatch.setattr(state.processing, "_launch", lambda *args: worker(directory))
    if cli:
        _lock(directory, worker(directory, "--outdir", str(directory / "products")))
    else:
        state.processing.start_pipeline(directory)
    (directory / "products" / "image_list.txt").write_text("new.jpg", encoding="utf-8")
    _write_json(directory / "reports" / "progress.json", {"percent": 10, "stage_key": "matching"})
    assert state.processing.stop(directory, targets(state.processing, directory))
    assert cloud.read_bytes() == before
    assert state.projects.load(directory)["workflow"]["classification"] == "completed"


@pytest.mark.anyio
async def test_home_stop_dialog_and_restart(project, worker, monkeypatch):
    proc = worker(project)
    _lock(project, proc)
    async with _page_user("/", _home, project, monkeypatch) as user:
        assert _element(user, "stop-run").text == "Stop"
        user.find(marker="stop-run").click()
        await user.should_see(marker="confirm-stop-run")
        assert proc.poll() is None
        user.find(marker="confirm-stop-run").click()
        for _ in range(100):
            if proc.poll() is not None and state.active_project().get("processing", {}).get("completed_at"):
                break
            await asyncio.sleep(0.1)
        _check_stopped(project, proc)
        await user.open("/")
        await user.should_not_see(marker="stop-run")
        await user.should_see(marker="run-stopped")
        await user.should_see(home.t("home.workspace.start_automatic"))


def test_app_restart_and_simultaneous_stops(project, worker, monkeypatch):
    proc = worker(project)
    monkeypatch.setattr(state.processing, "_launch", lambda *args: proc)
    monkeypatch.setattr(state.processing, "_watch_pipeline", lambda *args: None)
    state.processing.start_pipeline(project)
    monkeypatch.setattr(state, "processing", processing.ProcessingManager(state))
    expected = targets(state.processing, project)
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(lambda _: state.processing.stop(project, expected), range(2))) == [False, True]
    _check_stopped(project, proc)


def test_real_wait_ends_without_requesting_an_export(project):
    script = project / "jobs.py"
    script.write_text(
        "import sys, time\nfrom samcloud.assistant import limit_wait\n"
        "limit_wait._free_gpu = lambda log: None\n"
        "limit_wait.wait(sys.argv[2], time.time() + 600)\n"
        "raise SystemExit(0)\n", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script), "--project", str(project)],
                            env={**os.environ, "PYTHONPATH": str(processing.PROJECT_ROOT)})
    try:
        end = time.time() + 30
        while not limit_wait.current(project):
            assert proc.poll() is None and time.time() < end
            time.sleep(0.05)
        assert state.processing.stop(project, targets(state.processing, project))
        assert proc.wait(timeout=10) != 0 and not limit_wait.current(project)
        assert not (project / "reports" / limit_wait.STOP).exists()
    finally:
        if proc.poll() is None:
            for member in [*psutil.Process(proc.pid).children(recursive=True), psutil.Process(proc.pid)]:
                try:
                    member.kill()
                except psutil.NoSuchProcess:
                    pass
        proc.wait(timeout=10)


def test_standalone_splat_and_unrelated_worker_have_no_second_stop(project, worker):
    proc = worker(project)
    record = {"state": "running", "pid": proc.pid, "pid_started_at": psutil.Process(proc.pid).create_time()}
    _write_json(project / "products" / "splat" / "splat_status.json", record)
    assert not targets(state.processing, project)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--project", str(project)])
    try:
        _write_json(project / "products" / "dxf" / "job_status.json", {
            "state": "running", "pid": foreign.pid, "pid_started_at": psutil.Process(foreign.pid).create_time()})
        assert not targets(state.processing, project)
        assert not state.processing.stop(project, (psutil.Process(foreign.pid),))
        assert foreign.poll() is None and proc.poll() is None
    finally:
        for member in [*psutil.Process(foreign.pid).children(recursive=True), psutil.Process(foreign.pid)]:
            try:
                member.kill()
            except psutil.NoSuchProcess:
                pass
        foreign.wait(timeout=10)


def test_interrupted_environment_export_rebuilds_dependent_steps(project, monkeypatch):
    from samcloud.drone import run_environment as chain

    calls = []
    status = project / "products" / "environment" / "state.json"
    _write_json(status, {"steps": {name: {"status": "pending" if name == "export" else "done"} for name in chain.STEPS}})

    cache = status.parent / "cache"
    cache.mkdir()
    for name in ("scene", "ai_review"):
        (cache / f"{name}.pkl").write_bytes(b"ready")

    def handler(name):
        def run(*args):
            assert json.loads(status.read_text())["steps"][name]["status"] == "pending"
            calls.append(name)
            return {}
        return run

    monkeypatch.setattr(chain, "HANDLERS", {name: handler(name) for name in chain.STEPS})
    monkeypatch.setattr(chain, "_step_report", handler("report"))
    chain._run_environment(project, config={})
    assert calls == ["export", "qa", "report"]
