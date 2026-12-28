# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Gaussian splat in the app: switch, section states, creation option and the runs next to other heavy jobs."""

from __future__ import annotations

import asyncio
import re
import json
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import psutil
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from samcloud.app import export_queue, layout, splat_jobs
from samcloud.app.pages import dense_cloud, home as home_page, projects as projects_page, splat as splat_page
from samcloud.app.state import state as app_state
from samcloud.drone import env_job
from samcloud.dxf.job_runner import DxfJobRunner
from samcloud.splat import plan, trainer
from samcloud.splat.meta import now, write_json
from samcloud.splat.settings import read_splat_settings, write_splat_settings

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ANY_JOB_RUNNING = export_queue.any_running  # ``_clean`` replaces it
ESTIMATE = {"splats": 2_400_000, "steps": 30_000, "minutes": 65.0, "vram_gb": 8.0, "file_mb": 40.0, "pieces": 1,
            "recommended": "rooms", "reason_key": "splat.reason.large"}


def _project(root: Path, name: str = "Flat", *, enabled: bool = True, scan: bool = False, dense: str = "completed") -> Path:
    project = (root / name).resolve()
    project.mkdir(parents=True)
    document: dict[str, Any] = {"project": {"name": name, "updated_at": "2026-01-01T00:00:00+00:00"},
                                "settings": {"classification": {"class_set": "indoor"}, "splat": {"enabled": enabled, "quality": "fine"}},
                                "workflow": {"dense_cloud": dense}}
    if scan:
        document["acquisition"] = {"type": "scan"}
    (project / "project.samcloud.yml").write_text(yaml.safe_dump(document), encoding="utf-8")
    return project


def _status(project: Path, state: str, **values: Any) -> None:
    write_json(project / "products/splat/splat_status.json",
               {"state": state, "step": "train", "progress": 0.0, "message_key": "", "error": "", "started_at": now(), "updated_at": now(), **values})


def _running(project: Path, process: psutil.Process, progress: float = 0.42) -> None:
    _status(project, "running", progress=progress, pid=process.pid, pid_started_at=process.create_time())


def _result(project: Path) -> None:
    folder = project / "products/splat"
    (folder / "web").mkdir(parents=True, exist_ok=True)
    (folder / "web/fine.spz").write_bytes(b"splats")
    (folder / "secret.txt").write_text("no", encoding="utf-8")
    write_json(folder / "splat_meta.json", {
        "schema": 1, "quality": "fine", "created_at": "2026-12-25T10:00:00+00:00", "environment": "indoor",
        "files": {"fine": {"path": "web/fine.spz", "bytes": 137_000_000, "splats": 8_600_000, "sh_degree": 1}},
        "default_file": "fine", "bounds": {"min": [0, 0, 0], "max": [5, 5, 3]}, "eye_height_m": 1.6,
        "start_views": [{"position": [1, 1, 1.6], "look_at": [3, 3, 1.6], "label_de": "", "label_en": ""}], "floors": [],
        "timings_s": {"train": 3600}, "total_s": 4500, "metrics": {"photos_total": 2231}, "trainer": {"name": "Trainer", "version": "1"}})


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(app_state.projects, "projects_directory", tmp_path)
    monkeypatch.setattr(trainer, "availability", lambda kind="gsplat": {"ok": True, "reason_key": "", "path": ""})
    monkeypatch.setattr(plan, "estimate", lambda project, quality: {**ESTIMATE})
    monkeypatch.setattr(app_state.processing, "any_running", lambda: False)
    monkeypatch.setattr(export_queue, "any_running", lambda: False)
    for store in (splat_jobs._processes, splat_jobs._waiting, splat_jobs._start_errors):
        store.clear()
    yield
    for process in splat_jobs._processes.values():
        if process.poll() is None:
            process.kill()
            process.wait()
    for store in (splat_jobs._processes, splat_jobs._waiting, splat_jobs._start_errors):
        store.clear()


@pytest.fixture
def sleeper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs are a process that only waits."""
    monkeypatch.setattr(splat_jobs, "_launch", lambda _project: subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]))


def _splat_route() -> None:
    splat_page.render()


def _dense_route() -> None:
    dense_cloud.render()


def _workflow_route() -> None:
    home_page._render_workflow(app_state.active_project())


def _projects_route() -> None:
    projects_page.render()


# NiceGUI's test reset drops sys.modules entries of page modules outside "tests."; keep samcloud loaded.
for _route in (_splat_route, _dense_route, _projects_route, _workflow_route):
    _route.__module__ = "tests.splat_app_route"


@asynccontextmanager
async def _page(path: str, route: Any, project: Path | None, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[User]:
    monkeypatch.setattr(app_state, "active_project_directory", project)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/dense")(_dense_route)
        ui.page("/splat")(_splat_route)
        if path in ("/projects", "/workflow"):
            ui.page(path)(route)
        await user.open(path)
        yield user


def _element(user: User, marker: str) -> Any:
    return next(iter(user.find(marker=marker).elements))


# --------------------------------------------------------------------------- navigation and switch


def test_navigation_shows_the_section_below_the_dense_cloud_only_when_switched_on(tmp_path: Path) -> None:
    def paths(project: Path) -> list[str]:
        return [path for _, path, _ in layout._visible_navigation(True, project)]

    on = paths(_project(tmp_path, "On"))
    assert on.index("/splat") == on.index("/dense") + 1
    assert "/splat" not in paths(_project(tmp_path, "Off", enabled=False))
    assert "/splat" not in paths(_project(tmp_path, "Scan", scan=True))


@pytest.mark.anyio
async def test_switch_turns_the_section_on_and_off_and_keeps_the_result(tmp_path, monkeypatch) -> None:
    project = _project(tmp_path, enabled=False)
    _result(project)
    async with _page("/dense", _dense_route, project, monkeypatch) as user:
        user.find(marker="splat-switch").click()
        await user.should_see(marker="splat-facts")
        assert read_splat_settings(project)["enabled"]
        await user.open("/dense")
        user.find(marker="splat-switch").click()
        await user.should_not_see(marker="splat-open")
        assert not read_splat_settings(project)["enabled"]
    assert (project / "products/splat/web/fine.spz").is_file()


@pytest.mark.anyio
async def test_scan_project_offers_no_switch(tmp_path, monkeypatch) -> None:
    async with _page("/dense", _dense_route, _project(tmp_path, scan=True), monkeypatch) as user:
        await user.should_not_see(marker="splat-switch")


# --------------------------------------------------------------------------- section states


@pytest.mark.anyio
async def test_empty_section_shows_the_estimate_and_the_better_quality(tmp_path, monkeypatch) -> None:
    async with _page("/splat", _splat_route, _project(tmp_path), monkeypatch) as user:
        await user.should_see(marker="splat-empty")
        await user.should_see("About 2,400,000 splats, 40 MB, takes around 1 h 05 min")
        await user.should_see("By rooms or areas")
        await user.should_see("it keeps more detail")
        await user.should_see("Visualisation, not survey data")
        assert _element(user, "splat-start").enabled


@pytest.mark.anyio
async def test_missing_trainer_and_unfinished_cloud_disable_the_button(tmp_path, monkeypatch) -> None:
    async with _page("/splat", _splat_route, _project(tmp_path, dense="running"), monkeypatch) as user:
        await user.should_see(marker="splat-not-ready")
        assert not _element(user, "splat-start").enabled
    monkeypatch.setattr(trainer, "availability", lambda kind="gsplat": {"ok": False, "reason_key": "splat.trainer.gsplat_missing", "path": ""})
    async with _page("/splat", _splat_route, _project(tmp_path, "Other"), monkeypatch) as user:
        await user.should_see(marker="splat-no-trainer")
        assert not _element(user, "splat-start").enabled


@pytest.mark.anyio
async def test_progress_of_a_run_from_before_an_app_restart_is_shown(tmp_path, monkeypatch) -> None:
    project = _project(tmp_path)
    _running(project, psutil.Process())
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        await user.should_see("42 %")
        await user.should_see(marker="splat-cancel")
        await user.should_not_see(marker="splat-start")


@pytest.mark.anyio
async def test_failed_section_shows_the_reason_and_can_start_again(tmp_path, monkeypatch) -> None:
    project = _project(tmp_path)
    _status(project, "failed", message_key="splat.error.gpu_memory", error="CUDA out of memory")
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        await user.should_see("does not have enough free memory")
        assert _element(user, "splat-start").enabled


@pytest.mark.anyio
async def test_finished_section_embeds_the_viewer_and_asks_before_it_replaces(tmp_path, monkeypatch, sleeper) -> None:
    project = _project(tmp_path)
    _result(project)
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        assert "/splat-viewer/index.html" in _element(user, "splat-frame").props["src"]
        await user.should_see(marker="splat-share-button")
        await user.should_see("8,600,000")
        await user.should_see("137 MB")
        user.find(marker="splat-start").click()
        await user.should_see(marker="splat-replace")
        assert splat_jobs.status(project)["state"] == "done"
        user.find(marker="splat-replace").click()
        await user.should_see(marker="splat-progress")
        assert splat_jobs.status(project)["state"] == "running"


# --------------------------------------------------------------------------- workflow step


@pytest.mark.anyio
@pytest.mark.parametrize(("state", "text", "css"), [
    ("ready", "Optional · Ready", ""), ("not_started", "Optional · Not Started", ""), ("waiting", "Optional · Queued", ""),
    ("running", "Running · 42 %", "is-active"), ("done", "Completed · 1 h 15 min", "is-complete"),
    ("failed", "Optional · Failed", ""), ("cancelled", "Optional · Cancelled", "")])
async def test_workflow_step_follows_the_dense_cloud_in_every_state(tmp_path, monkeypatch, state, text, css) -> None:
    project = _project(tmp_path, dense="not_started" if state == "not_started" else "completed")
    if state == "done":
        _result(project)
    if state == "running":
        _running(project, psutil.Process())
    elif state == "waiting":
        splat_jobs._waiting.append(project)
    elif state in ("done", "failed", "cancelled"):
        _status(project, state)
    async with _page("/workflow", _workflow_route, project, monkeypatch) as user:
        assert _element(user, "splat-step-status").text == text
        classes = _element(user, "splat-step-item").classes
        assert [name for name in classes if name.startswith("is-")] == ([css] if css else [])
        await (user.should_see if state == "running" else user.should_not_see)(marker="splat-step-bar")
        await user.should_see(marker="splat-step-open")


@pytest.mark.anyio
async def test_workflow_is_unchanged_without_the_splat_and_numbered_with_it(tmp_path, monkeypatch) -> None:
    on, off = _project(tmp_path, "On"), _project(tmp_path, "Off", enabled=False)
    keys = {p.name: [key for _, key in home_page._workflow_steps(app_state.projects.load(p))] for p in (on, off)}
    assert "splat" not in keys["Off"] and [key for key in keys["On"] if key != "splat"] == keys["Off"]
    assert keys["On"].index("splat") == keys["On"].index("refinement") + 1 < keys["On"].index("dxf")
    assert "splat" not in [key for _, key in home_page._workflow_steps(None)]
    async with _page("/workflow", _workflow_route, off, monkeypatch) as user:
        await user.should_not_see(marker="splat-step-item")
        reloads: list[bool] = []
        monkeypatch.setattr(ui.navigate, "reload", lambda: reloads.append(True))
        write_splat_settings(off, enabled=True)
        for _ in range(60):
            if reloads:
                break
            await asyncio.sleep(0.1)
        assert reloads


def test_computing_time_and_protocol_count_the_splat_once(tmp_path) -> None:
    from samcloud.report.collect import _Builder, _runtimes

    project = _project(tmp_path)
    _result(project)
    (project / "reports").mkdir()
    metrics: dict[str, Any] = {
        "status": "Completed", "started_at": "2026-01-01", "total_seconds": 100.0,
        "stage_seconds": {"Sparse reconstruction": 40.0, "Dense fusion": 50.0, "SAM3 classification": 10.0}}

    def save() -> None:
        for name in ("run_metrics.json", "run_metrics_1.json"):
            write_json(project / "reports" / name, metrics)

    save()
    summary = home_page._processing_time_summary(project)
    assert summary["groups"]["Gaussian Splat"] == 4500 and summary["total_seconds"] == 4600
    names = [step["name"] for step in _runtimes(_Builder(project, "runtimes", {})).data["steps"]]
    assert names == ["Sparse reconstruction", "Dense fusion", "SAM3 classification", "Gaussian splat"]
    write_splat_settings(project, enabled=False)
    assert home_page._processing_time_summary(project)["total_seconds"] == 100
    write_splat_settings(project, enabled=True)
    metrics["stage_seconds"]["Splat"], metrics["total_seconds"] = 30.0, 130.0  # made by the pipeline itself
    save()
    assert home_page._processing_time_summary(project)["total_seconds"] == 4600  # the run took over finished steps
    assert [step["name"] for step in _runtimes(_Builder(project, "runtimes", {})).data["steps"]].count("Gaussian splat") == 1


# --------------------------------------------------------------------------- creation


@pytest.mark.anyio
async def test_creation_option_is_on_for_photos_opt_in_for_flurseg_and_hidden_for_scans(monkeypatch) -> None:
    async with _page("/projects", _projects_route, None, monkeypatch) as user:
        switch = _element(user, "create-splat")
        box = switch.parent_slot.parent
        select = next(e for e in user.find(ui.select).elements if "scan" in (e.options or {}))
        with user:
            for capture in ("drone_gps", "camera", "panorama_360", "drone_gps"):
                select.value = capture
                assert box.visible and switch.value is True
            next(e for e in user.find(ui.select).elements if "both" in (e.options or {})).value = "outdoor"
            engine = next(e for e in user.find(ui.select).elements if "flurseg" in (e.options or {}))
            engine.value = "flurseg"
            assert box.visible and switch.value is False
            engine.value = "sam3"
            assert switch.value is True
            select.value = "scan"
        assert not box.visible


@pytest.mark.anyio
@pytest.mark.parametrize("enabled, available", [(True, True), (False, True), (True, False)])
async def test_form_estimates_only_usable_splats_and_saves_the_choice(tmp_path, monkeypatch, enabled, available):
    monkeypatch.setattr(trainer, "availability", lambda kind: {
        "ok": available, "reason_key": "" if available else "splat.trainer.no_gpu", "path": ""})
    snapshots = []
    monkeypatch.setattr(projects_page.PreflightPanel, "schedule", lambda panel: snapshots.append(panel.snapshot()))
    async with _page("/projects", _projects_route, None, monkeypatch) as user:
        with user:
            next(e for e in user.find(ui.input).elements if e.props.get("label") == "Project name").value = "House"
            _element(user, "image-directory-input").value = str(tmp_path)
            if not enabled:
                _element(user, "create-splat").value = False
        assert snapshots[-1].splat is (enabled and available)
        user.find(marker="create-project").click()
        assert read_splat_settings(tmp_path / "house")["enabled"] is enabled


@pytest.mark.anyio
async def test_skipped_splat_explains_the_missing_gpu_without_an_error(tmp_path, monkeypatch):
    project = _project(tmp_path)
    _status(project, "skipped", message_key="splat.trainer.no_gpu")
    assert splat_jobs.step(project)["status"] == "skipped"
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        await user.should_see("SAMcloud skipped the splat and continued processing. No compatible NVIDIA graphics card was found.")
        await user.should_not_see(marker="splat-failed")


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/projects", "/dense", "/splat"])
async def test_every_splat_option_says_what_the_licences_allow(tmp_path, monkeypatch, path) -> None:
    project = _project(tmp_path, enabled=path == "/splat")
    (project / "products/dense/sparse").mkdir(parents=True, exist_ok=True)
    async with _page(path, _projects_route, project, monkeypatch) as user:
        if path == "/projects":  # the default is clean as far as anybody can know before the photos are aligned
            await user.should_see(marker="splat-licence")
            await user.should_not_see(marker="splat-licence-warning")
            with user:
                _element(user, "create-splat-trainer").value = "perf_gs"
            await user.should_see(marker="splat-licence-warning")
        else:  # aligned before the alignment noted its parts
            await user.should_see("Cameras aligned with COLMAP + SiftGPU, non-commercial only.")
    write_json(project / "products/dense/features.json", {"extractor": "SIFT", "matcher": "own", "commercial": True})
    if path != "/projects":
        async with _page(path, _projects_route, project, monkeypatch) as user:
            await user.should_see("The licences of all parts used allow commercial use.")
            await user.should_not_see(marker="splat-licence-warning")


@pytest.mark.anyio
async def test_another_trainer_marks_the_result_as_outdated_but_computes_nothing(tmp_path, monkeypatch) -> None:
    project = _project(tmp_path)
    _result(project)
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        await user.should_not_see(marker="splat-outdated")
        with user:
            _element(user, "splat-trainer").value = "gsplat"
            _element(user, "splat-trainer").value = "perf_gs"
            _element(user, "splat-trainer").value = "gsplat"
    assert read_splat_settings(project)["trainer"] == "gsplat" and splat_jobs.status(project)["state"] not in ("waiting", "running")
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        await user.should_see("another splat trainer is now chosen")
        await user.should_see(marker="splat-frame")


# --------------------------------------------------------------------------- runs


def test_run_waits_for_other_jobs_and_only_one_runs(tmp_path, monkeypatch, sleeper) -> None:
    busy = [True]
    monkeypatch.setattr(app_state.processing, "any_running", lambda: busy[0])
    first, second = _project(tmp_path, "A"), _project(tmp_path, "B")
    splat_jobs.request(first, "compact")
    splat_jobs.request(second)
    assert read_splat_settings(first)["quality"] == "compact"
    assert [splat_jobs.status(p)["state"] for p in (first, second)] == ["waiting", "waiting"]
    with pytest.raises(ValueError):
        splat_jobs.request(first)
    busy[0] = False
    splat_jobs.tick()
    splat_jobs.tick()
    assert [splat_jobs.status(p)["state"] for p in (first, second)] == ["running", "waiting"]
    with pytest.raises(ValueError, match="A"):
        splat_jobs.require_idle()
    splat_jobs.cancel(first)
    assert splat_jobs.status(first)["state"] == "cancelled"
    splat_jobs.tick()
    assert splat_jobs.status(second)["state"] == "running"
    splat_jobs.cancel(second)
    splat_jobs.require_idle()


def test_run_from_before_a_restart_blocks_others_and_can_be_cancelled(tmp_path) -> None:
    project = _project(tmp_path)
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _running(project, psutil.Process(process.pid))
        assert splat_jobs.running_project() == project
        splat_jobs.cancel(project)
        process.wait(timeout=10)
        assert splat_jobs.status(project)["state"] == "cancelled"
        assert splat_jobs.running_project() is None
    finally:
        process.kill()


def test_other_heavy_jobs_are_refused_while_a_splat_runs(tmp_path) -> None:
    project, other = _project(tmp_path, "A"), _project(tmp_path, "B")
    _running(project, psutil.Process())
    with pytest.raises(ValueError, match="A"):
        app_state.processing.start_pipeline(other)


def test_run_that_cannot_start_is_reported_in_the_section(tmp_path, monkeypatch) -> None:
    def broken(_project: Path) -> None:
        raise OSError("no disk space")

    monkeypatch.setattr(splat_jobs, "_launch", broken)
    project = _project(tmp_path)
    splat_jobs.request(project)
    assert splat_jobs.status(project) == {"state": "failed", "message_key": "", "error": "no disk space"}


def test_every_message_and_step_of_a_run_has_a_text() -> None:
    from samcloud.app.i18n import catalogue

    source = "\n".join(path.read_text(encoding="utf-8") for path in Path(plan.__file__).parent.glob("*.py"))
    keys = set(re.findall(r'"(splat\.(?:error|reason|trainer)\.\w+)"', source))
    steps = {f"splat.step.{name}" for name in re.findall(r'run\.step\("(\w+)"', source)}
    assert keys and steps and not (keys | steps) - set(catalogue("de"))


# --------------------------------------------------------------------------- files


def test_only_the_files_of_the_splat_are_served(tmp_path, monkeypatch) -> None:
    from samcloud.app.application import splat_file

    project = _project(tmp_path)
    _result(project)
    monkeypatch.setattr(app_state, "active_project_directory", project)
    bare = FastAPI()  # NiceGUI's own app loses its routes when another test resets it
    bare.get("/api/splat/files/{file_path:path}")(splat_file)
    client = TestClient(bare)
    assert client.get("/api/splat/files/splat_meta.json").json()["schema"] == 1
    assert client.get("/api/splat/files/web/fine.spz").content == b"splats"
    for path in ("secret.txt", "splat_status.json", "web/..%2Fsecret.txt", "..%2F..%2Fproject.samcloud.yml"):
        assert client.get(f"/api/splat/files/{path}").status_code == 404


@pytest.mark.anyio
@pytest.mark.parametrize(("attempt", "words"), [
    ({"state": "failed", "message_key": "splat.error.gpu_memory", "error": "out of memory"}, "Last attempt failed: "),
    ({"state": "cancelled", "message_key": "splat.status.cancelled", "error": ""}, "Last attempt cancelled. "),
])
async def test_failed_repeat_is_a_note_next_to_the_result_that_stays(tmp_path, monkeypatch, attempt, words) -> None:
    project = _project(tmp_path)
    _result(project)
    _status(project, "done", last_attempt={**attempt, "step": "train", "ended_at": now()})
    assert splat_jobs.step(project)["status"] == "completed"
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        text = _element(user, "splat-last-attempt").text
        assert text.startswith(words) and text.endswith("The previous result is kept.") and ".." not in text
        await user.should_see(marker="splat-frame")
        await user.should_not_see(marker="splat-failed")
        frame = _element(user, "splat-frame")
        _status(project, "done", last_attempt={"state": "failed", "message_key": "", "error": "disk full", "step": "train", "ended_at": now()})
        await user.should_see("Last attempt failed: disk full. The previous result is kept.", retries=40)
        assert _element(user, "splat-frame") is frame  # the viewer is not loaded again
        _status(project, "done")
        await user.should_not_see(marker="splat-last-attempt", retries=40)


def test_repeat_that_never_got_going_keeps_the_result(tmp_path, monkeypatch, sleeper) -> None:
    project = _project(tmp_path)
    _result(project)
    splat_jobs._start_errors[project] = "no disk space"
    current = splat_jobs.status(project)
    assert current["state"] == "done" and current["last_attempt"]["error"] == "no disk space"
    splat_jobs.request(project)
    splat_jobs.cancel(project)  # before the run wrote a status of its own
    current = splat_jobs.status(project)
    assert current["state"] == "done" and current["last_attempt"]["state"] == "cancelled"


def test_finished_pipeline_does_not_start_the_splat_again(tmp_path, monkeypatch) -> None:
    """The pipeline makes the splat itself; the app starts only what somebody asked for on the page."""
    launched: list[Path] = []
    monkeypatch.setattr(splat_jobs, "_launch", launched.append)
    project = _project(tmp_path, dense="running")
    monkeypatch.setattr(app_state.processing, "any_running", lambda: True)
    splat_jobs.tick()
    assert splat_jobs.step(project)["status"] == "queued"  # shown as the next step, but not in the app's own queue
    _project_file = project / "project.samcloud.yml"
    _project_file.write_text(_project_file.read_text(encoding="utf-8").replace("dense_cloud: running", "dense_cloud: completed"), encoding="utf-8")
    _result(project)
    _status(project, "done")
    monkeypatch.setattr(app_state.processing, "any_running", lambda: False)
    for _second in range(3):
        splat_jobs.tick()
    assert launched == [] and splat_jobs._waiting == [] and splat_jobs.step(project)["status"] == "completed"
    assert not hasattr(splat_jobs, "after_pipeline")


# --------------------------------------------------------------------------- outdated result


@pytest.mark.anyio
async def test_outdated_splat_is_marked_everywhere_and_can_still_be_viewed(tmp_path, monkeypatch) -> None:
    project = _project(tmp_path)
    _result(project)
    assert splat_jobs.step(project)["status"] == "completed"
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        await user.should_not_see(marker="splat-outdated")
    path = project / "products/splat/splat_meta.json"
    write_json(path, {**json.loads(path.read_text(encoding="utf-8")), "outdated": True})
    assert splat_jobs.step(project)["status"] == "stale"
    write_json(path.with_name("splat_status.json"), {"state": "done", "step": "publish", "progress": 1.0})
    assert splat_jobs.step(project)["status"] == "stale"
    async with _page("/splat", _splat_route, project, monkeypatch) as user:
        await user.should_see("Outdated: the point cloud or photos have changed.")
        await user.should_see(marker="splat-frame")
        await user.open("/dense")
        await user.should_see(marker="splat-outdated")
    async with _page("/workflow", _workflow_route, project, monkeypatch) as user:
        await user.should_see("Optional · Stale")
        assert "is-complete" not in _element(user, "splat-step-item").classes


@pytest.mark.parametrize("kind", ["dxf", "environment"])
def test_dead_job_whose_pid_was_given_away_does_not_block_the_splat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The computer went down during a job; its pid now belongs to another program, which nobody may stop either."""
    monkeypatch.setattr(export_queue, "any_running", ANY_JOB_RUNNING)
    launched: list[Path] = []
    monkeypatch.setattr(splat_jobs, "_launch", lambda project: launched.append(project) or subprocess.Popen([sys.executable, "-c", ""]))
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        project = _project(tmp_path)
        runner = DxfJobRunner(project)
        file = runner.status_file if kind == "dxf" else env_job.job_status_path(project)

        def record(started: str) -> None:
            write_json(file, {"state": "running", "action": "run_all", "pid": other.pid, "started": started, "started_at": started})

        export_queue.page_state_for(project).controller = SimpleNamespace(
            uses_environment_chain=kind == "environment", is_running=runner.is_running,
            environment_running=lambda: env_job.is_environment_job_running(project))
        record(now())
        splat_jobs.request(project)
        assert launched == [] and splat_jobs.status(project)["state"] == "waiting"  # a job that really runs
        record("2026-01-01T00:00:00+00:00")
        splat_jobs.tick()
        assert launched == [project]
        if kind == "dxf":
            runner.cancel()
            assert other.poll() is None and runner.status()["state"] == "cancelled"
    finally:
        other.kill()
        other.wait()


@pytest.mark.anyio
async def test_broken_trainer_can_be_checked_again_on_the_page(tmp_path, monkeypatch) -> None:
    wanted, state = [], {"ok": False, "done": 0}
    monkeypatch.setattr(trainer, "usable", lambda kind="gsplat": {"ok": state["ok"], "reason_key": "" if state["ok"] else trainer.CANNOT_DRAW, "path": ""})
    monkeypatch.setattr(splat_jobs, "want_check", lambda kind, now=False: wanted.append(now))
    monkeypatch.setattr(splat_jobs, "checks_done", lambda: state["done"], raising=False)
    async with _page("/splat", _splat_route, _project(tmp_path), monkeypatch) as user:
        await user.should_see("setup_gsplat.bat")
        assert not _element(user, "splat-start").enabled
        user.find(marker="splat-check-again").click()
        await user.should_see("as soon as the graphics card is free")
        assert wanted[-1] is True
        state.update(ok=True, done=1)
        await user.should_not_see(marker="splat-no-trainer", retries=30)
        assert _element(user, "splat-start").enabled
