# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Nothing starts in the app next to a run of the command line, and nobody is locked out after a crash. Also the import
of surveyed points in the settings of a scan. All projects are synthetic."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app import export_queue, splat_jobs
from samcloud.app.dxf_controller import DxfPageController
from samcloud.app.pages import projects as projects_page, settings as settings_page, splat as splat_page
from samcloud.app.state import state as app_state
from samcloud.app.workflow_results import run_alive
from samcloud.control_points.repository import read_control_points
from samcloud.engine import pipeline
from samcloud.scan import run as scan_run
from samcloud.splat import plan, trainer
from test_splat_app import _running
from test_workflow_results import ALL, RUN_END, _completed, _finished, _ply, _write_json

SLEEP = [sys.executable, "-c", "import time; time.sleep(120)"]
RECORD = "running_process.json"


def _hold(directory: Path, process: psutil.Process | None = None) -> None:
    """The lock file of a complete run."""
    process = process or psutil.Process()
    started = datetime.fromtimestamp(max(process.create_time(), time.time() - 1)).isoformat(timespec="seconds")
    (directory / "products" / pipeline.RUN_LOCK).write_text(f" {process.pid} {started}\n", encoding="utf-8")


def _release(directory: Path) -> None:
    (directory / "products" / pipeline.RUN_LOCK).write_text(" 999999999 2026-01-01T00:00:00\n", encoding="utf-8")


@pytest.fixture
def finished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    use_language(monkeypatch, "en")
    monkeypatch.setattr(app_state.projects, "projects_directory", tmp_path)
    monkeypatch.setattr(app_state, "active_project_directory", None)
    monkeypatch.setattr(trainer, "availability", lambda kind="gsplat": {"ok": True, "reason_key": "", "path": ""})
    monkeypatch.setattr(plan, "estimate", lambda project, quality: {
        "splats": 1, "steps": 1, "minutes": 1.0, "vram_gb": 1.0, "file_mb": 1.0, "pieces": 1, "recommended": "fine", "reason_key": ""})
    monkeypatch.setattr(splat_jobs, "_processes", {})
    monkeypatch.setattr(splat_jobs, "_waiting", [])
    monkeypatch.setattr(splat_jobs, "_start_errors", {})
    monkeypatch.setattr(export_queue, "_PAGE_STATES", {})
    return _finished(tmp_path, settings={"splat": {"enabled": True}})[0].resolve()


# --------------------------------------------------------------------------- nothing starts next to such a run


@pytest.mark.parametrize("name", ["start_pipeline", "export_las", "refine_from_cache", "reclassify",
                                  "continue_after_control_points", "optimize_control_points"])
def test_no_job_of_the_app_starts(finished: Path, monkeypatch, name: str) -> None:
    monkeypatch.setattr(app_state.processing, "_launch", lambda *_a, **_k: pytest.fail("started"))
    before = (finished / "project.samcloud.yml").read_bytes()
    _hold(finished)
    with pytest.raises(ValueError, match="already running"):
        getattr(app_state.processing, name)(finished)
    assert (finished / "project.samcloud.yml").read_bytes() == before


def test_no_drawing_and_no_ai_review_starts(finished: Path, monkeypatch) -> None:
    from samcloud.drone import env_job

    controller = DxfPageController(finished, runner=SimpleNamespace(is_running=lambda: False, start=lambda *_a, **_k: pytest.fail("started")))
    monkeypatch.setattr(env_job, "start_environment_job", lambda *_a, **_k: pytest.fail("started"))
    _hold(finished)
    for start in (lambda: controller.start_job("run_all"), lambda: controller.start_job("run_all", review_open=True),
                  lambda: controller.start_job("export_ifc"), controller.start_environment_job):
        with pytest.raises(ValueError, match="already running"):
            start()
    shared = export_queue.PageState(controller=controller, queue=[("env:export:cad_only", None)])
    assert not export_queue.start_next(shared) and "already running" in shared.outcome["error"]


def test_the_project_cannot_be_deleted(finished: Path) -> None:
    assert not projects_page._project_is_processing(finished)
    _hold(finished)
    assert projects_page._project_is_processing(finished)


def test_a_splat_does_not_start_and_a_waiting_one_waits_for_every_project(finished: Path, monkeypatch) -> None:
    other = _finished(finished.parent / "more")[0]
    other = other.rename(finished.parent / "Other").resolve()
    started: list[Path] = []
    monkeypatch.setattr(splat_jobs, "_launch", lambda project: started.append(project) or subprocess.Popen(SLEEP))
    _hold(finished)
    with pytest.raises(ValueError, match="already running"):
        splat_jobs.request(finished)
    _release(finished)
    _hold(other)
    splat_jobs.request(finished)
    splat_jobs.tick()
    assert started == [] and splat_jobs.status(finished)["state"] == "waiting"
    _release(other)
    splat_jobs.tick()
    try:
        assert started == [finished]
    finally:
        splat_jobs._processes[finished].kill()


def test_a_run_of_this_app_is_no_foreign_run(finished: Path, monkeypatch) -> None:
    monkeypatch.setattr(app_state.processing, "is_running", lambda _directory: True)
    _hold(finished)
    assert run_alive(finished) and not splat_jobs.command_line_run(finished)


def test_a_splat_of_the_command_line_counts_also_after_one_of_the_app(finished: Path) -> None:
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    splat_jobs._processes[finished] = ended
    _running(finished, psutil.Process())
    assert splat_jobs.running_project() == finished and splat_jobs.status(finished)["state"] == "running"
    with pytest.raises(ValueError):
        app_state.processing.start_pipeline(finished)


def _splat_route() -> None:
    splat_page.render()


def _settings_route() -> None:
    settings_page.render()


_splat_route.__module__ = _settings_route.__module__ = "tests.command_line_runs_route"


@pytest.mark.anyio
async def test_the_splat_button_is_locked_until_the_run_ends(finished: Path, monkeypatch) -> None:
    monkeypatch.setattr(app_state, "active_project_directory", finished)
    _hold(finished)

    def button():
        return next(e for e in user.client.elements.values() if "splat-start" in e._markers)

    async with user_simulation(root=lambda: None) as user:
        ui.page("/splat")(_splat_route)
        await user.open("/splat")
        await user.should_see("A processing job is already running for this project")
        assert not button().enabled
        _release(finished)
        await asyncio.sleep(2.6)
        await user.should_not_see(marker="splat-run-active")
        assert button().enabled


# --------------------------------------------------------------------------- continued runs and scans have no lock

_CLI = """import sys
from samcloud.engine import pipeline
pipeline.main = lambda: (print("ready", flush=True), sys.stdin.readline())
pipeline.run_auto_dxf_stage = lambda: None
sys.argv = ["pipeline", "--capture-type", "camera", *sys.argv[1:]]
pipeline.run_cli()
"""


def test_a_continued_run_is_seen_and_a_killed_one_locks_nobody_out(finished: Path) -> None:
    process = subprocess.Popen([sys.executable, "-c", _CLI, "--outdir", str(finished / "products"), "--resume-classification"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=Path(pipeline.__file__).parents[2])
    try:
        assert process.stdout.readline().strip() == "ready"
        assert run_alive(finished) == pytest.approx(time.time(), abs=60) and splat_jobs.command_line_run(finished)
    finally:
        family = [*psutil.Process(process.pid).children(recursive=True), psutil.Process(process.pid)]
        for member in family:
            member.kill()
        psutil.wait_procs(family, timeout=20)
        process.wait()
    assert (finished / "products" / RECORD).is_file()
    assert run_alive(finished) is None and not splat_jobs.command_line_run(finished)


@pytest.mark.parametrize("wrong", [{"pid_started_at": 1.0}, {"pid": 999999999}, {"pid": None}, {}])
def test_a_record_of_another_or_no_process_counts_as_nothing(finished: Path, wrong: dict) -> None:
    valid = {"pid": os.getpid(), "pid_started_at": psutil.Process().create_time(), "started_at": time.time(), "phase": "refinement"}
    _write_json(finished / "products" / RECORD, valid)
    assert run_alive(finished)
    _write_json(finished / "products" / RECORD, {**valid, **wrong} if wrong else {})
    assert run_alive(finished) is None


@pytest.mark.parametrize("option, open_steps", [("--resume-dense-stereo", 3), ("--reclassify", 2), ("--refine-from-cache", 2)])
def test_steps_a_continued_run_repeats_are_open_and_those_before_stay(tmp_path: Path, monkeypatch, option, open_steps) -> None:
    directory, document = _finished(tmp_path)
    seen: list = []
    monkeypatch.setattr(pipeline, "main", lambda: seen.append(_completed(document, directory)))
    monkeypatch.setattr(pipeline, "run_auto_dxf_stage", lambda: None)
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "camera", "--outdir", str(directory / "products"), option])
    pipeline.run_cli()
    assert seen == [ALL[:-open_steps]]


def test_a_scan_of_the_command_line_is_seen(tmp_path: Path, monkeypatch) -> None:
    seen: list = []
    fake = SimpleNamespace(products=tmp_path / "products", run=lambda: seen.append(run_alive(tmp_path)))
    monkeypatch.setattr(scan_run, "ScanRun", lambda *_a: fake)
    scan_run.main(["--project", str(tmp_path)])
    assert seen[0]


def test_a_cloud_written_after_the_report_is_not_finished_without_the_raw_cloud(tmp_path: Path) -> None:
    directory, document = _finished(tmp_path)
    classified = directory / "products" / "classified"
    (classified / "classified_raw.ply").rename(tmp_path / "removed.ply")
    assert _completed(document, directory) == ALL
    _ply(classified / "classified.ply", RUN_END + 3600)
    assert "refinement" not in _completed(document, directory)


# --------------------------------------------------------------------------- surveyed points of a scan


@pytest.mark.anyio
@pytest.mark.parametrize("language, none, present", [
    ("en", "No control-point CSV imported yet", "Existing file control_points.csv · points: 2 (P1, CP2)"),
    ("de", "Noch keine Passpunkt-CSV importiert", "Vorhandene Datei control_points.csv · Punkte: 2 (P1, CP2)")])
async def test_surveyed_points_are_imported_in_the_settings_of_a_scan(tmp_path: Path, monkeypatch, language, none, present) -> None:
    from test_apriltag_gui import _element, _page_user
    from test_scan_project import _create
    from scan_fixtures import write_tls

    use_language(monkeypatch, language)
    _, project = _create(tmp_path, [write_tls(tmp_path / "site.e57")])
    target = project / "control_points" / "control_points.csv"

    async def upload(text: str) -> None:
        async def save(path: Path) -> None:
            Path(path).write_text(text, encoding="utf-8")

        with user:
            handler = _element(user, "scan-points-upload")._upload_handlers[0]
            await handler(SimpleNamespace(file=SimpleNamespace(name="survey.csv", save=save)))
        await asyncio.sleep(.2)

    async with _page_user("/settings", _settings_route, project, monkeypatch) as user:
        await user.should_see(none)
        await upload("name;foo\nP1;1\n")
        await upload("")
        await user.should_not_see(marker="scan-points-save")
        await upload("name,x,y,z\nP1,2600000,1200000,400\nCP2,2600010,1200010,401\n")
        await user.should_see(marker="scan-points-read")
        assert not target.exists()  # only the button takes them over
        user.find(marker="scan-points-save").click()
        await user.should_see(present)
        await user.should_not_see(marker="scan-points-save")
    assert list(read_control_points(target)["name"]) == ["P1", "CP2"]


@pytest.mark.anyio
async def test_a_photo_project_keeps_its_page_and_has_no_second_import(tmp_path: Path, monkeypatch) -> None:
    from samcloud.core.project_manager import ProjectManager

    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"x")
    project = ProjectManager(tmp_path / "projects").create_project("photo", str(images), capture_type="camera")
    monkeypatch.setattr(app_state, "active_project_directory", project)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/settings")(_settings_route)
        await user.open("/settings")
        await user.should_see("Save settings")
        await user.should_not_see(marker="scan-points-upload")
