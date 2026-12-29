# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A run that stops after its cloud was classified and filtered continues with the splat and the exports.

A real pipeline process works on a synthetic project (its programs only note their name), is killed at each point, and the
functions and pages of the app continue it, also after a restart of the app.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app import processing, splat_jobs
from samcloud.app.pages import home, projects as projects_page
from samcloud.app.state import state as app_state
from samcloud.app.workflow_results import run_alive, shown_workflow, stopped_after_cloud
from samcloud.classification.custom import project_classes_path
from samcloud.core.processes import FINISHED_CLOUD, finished_cloud, note_finished_cloud
from samcloud.engine import step_times
from samcloud.splat.settings import read_splat_settings, write_splat_settings
from test_workflow_results import _finished, _ply

DRIVER = '''import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
from samcloud.engine import auto_dxf, pipeline
project, stop = Path(sys.argv[1]), sys.argv[2]
sys.argv = ["pipeline", *sys.argv[3:]]
if "--resume-classification" not in sys.argv:
    sys.argv.append("--resume-classification")  # the steps before it are not what is tested
def note(name):
    with (project / "steps.txt").open("a", encoding="utf-8") as file:
        file.write(name + "\\n")
    if name == stop:
        time.sleep(300)
def command(cmd, *, summary=None, stage=None, **options):
    if stage == "SAM3 classification":
        (project / "products/classified/classified_raw.ply").write_bytes((project / "cloud.ply").read_bytes())
    note(stage)
    if summary is not None:
        summary.record_stage(stage, {"SAM3 classification": 12000.0}.get(stage, 1.0))
    return SimpleNamespace(returncode=0)
pipeline.run = command
pipeline._use_scene = lambda args, *a, **k: (note("scene"), setattr(args, "class_set", "indoor"), pipeline._AUTO_DXF_REQUEST.update(class_set="indoor"))
pipeline._refine_after_classification = lambda *a, **k: note("refine")
for name in ("_attach_fine_terms", "_attach_instances", "_snapshot_instances_safely", "_privacy_masks_stage",
             "_indoor_cleanup_stage", "_window_filter_stage", "_class_refine_stage", "_lines3d_stage"):
    setattr(pipeline, name, lambda *a, **k: None)
pipeline._level_fill_stage = lambda args, scores, cloud, summary, *a: summary.settings.update(level_fill={"added": 7})
pipeline._compact_completed_project = lambda outdir, summary: (note("compact"), summary.settings.update(storage={}))
auto_dxf.run_auto_dxf = lambda *a, **k: note("DXF/IFC") or {"status": "completed", "total_seconds": 1.0, "reason": ""}
pipeline.run_cli()
'''
WHOLE = ["scene", "SAM3 classification", "refine", "Splat", "compact", "DXF/IFC"]


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    directory, document = _finished(tmp_path, settings={"splat": {"enabled": True}})
    document.setdefault("acquisition", {})["type"] = "camera"
    app_state.projects.save(directory, document)
    directory = directory.resolve()
    products = directory / "products"
    for name in ("dense/images", "dense/sparse", "dense/sparse_txt"):
        (products / name).mkdir(parents=True, exist_ok=True)
    (products / "dense/fused.ply.vis").write_bytes(b"vis")
    _ply(directory / "cloud.ply", time.time())
    (products / "image_list.txt").write_text("a.jpg\nb.jpg\n", encoding="utf-8")
    monkeypatch.setattr(app_state.projects, "projects_directory", tmp_path)
    monkeypatch.setattr(app_state, "active_project_directory", directory)
    monkeypatch.setattr(app_state, "processing", processing.ProcessingManager(app_state))
    for name, value in (("_processes", {}), ("_waiting", []), ("_start_errors", {})):
        monkeypatch.setattr(splat_jobs, name, value)
    return directory


@pytest.fixture
def pipeline_process(project: Path, monkeypatch):
    """What the app launches: the real pipeline with programs that only note their name. ``stop`` hangs at a step."""
    (project / "driver.py").write_text(DRIVER, encoding="utf-8")
    launched: list[subprocess.Popen] = []
    settings = {"stop": ""}

    def launch(command, log_path, *, append=False):
        with log_path.open("a" if append else "w", encoding="utf-8") as log:
            launched.append(subprocess.Popen([sys.executable, str(project / "driver.py"), str(project), settings["stop"] or "-", *command[3:]],
                                             cwd=processing.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, env=_environment()))
        return launched[-1]

    monkeypatch.setattr(processing.ProcessingManager, "_launch", staticmethod(launch))
    yield settings, launched
    for process in launched:
        _kill(process)


def _environment() -> dict:
    return {**os.environ, "PYTHONPATH": str(processing.PROJECT_ROOT)}


def _kill(process: subprocess.Popen) -> None:
    if process.poll() is None:
        family = [*psutil.Process(process.pid).children(recursive=True), psutil.Process(process.pid)]
        for member in family:
            member.kill()
        psutil.wait_procs(family, timeout=20)
    process.wait(timeout=20)


def _steps(project: Path) -> list[str]:
    path = project / "steps.txt"
    return path.read_text(encoding="utf-8").split("\n")[:-1] if path.is_file() else []


def _wait(condition, project: Path, seconds: float = 60) -> None:
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, (project / "reports/pipeline.log").read_text(encoding="utf-8")[-3000:]
        time.sleep(0.1)


def _restart_app(monkeypatch) -> None:
    """Nothing of the memory of the app is left, neither its jobs nor the thread that watches them."""
    monkeypatch.setattr(app_state, "processing", processing.ProcessingManager(app_state))


def _crash(project: Path, pipeline_process, monkeypatch, stop: str, *, restart: bool) -> None:
    settings, launched = pipeline_process
    settings["stop"] = stop
    watch = processing.ProcessingManager._watch_pipeline
    if restart:  # the computer goes off: app and pipeline end together
        monkeypatch.setattr(processing.ProcessingManager, "_watch_pipeline", lambda *a: None)
    app_state.processing.start_pipeline(project)
    _wait(lambda: _steps(project)[-1:] == [stop] or launched[-1].poll() is not None, project)
    assert _steps(project)[-1] == stop, (project / "reports/pipeline.log").read_text(encoding="utf-8")[-3000:]
    assert not stopped_after_cloud(project)  # it is still at work
    with pytest.raises(ValueError):
        app_state.processing.continue_after_cloud(project)
    _kill(launched[-1])
    if restart:
        monkeypatch.setattr(processing.ProcessingManager, "_watch_pipeline", watch)
        _restart_app(monkeypatch)
    else:
        _wait(lambda: not app_state.processing.is_running(project) and _stored(project)["processing"].get("last_error"), project)
    settings["stop"] = ""


def _stored(project: Path) -> dict:
    return app_state.projects.load(project)


@pytest.mark.parametrize("restart", [True, False])
@pytest.mark.parametrize("stop", ["Splat", "compact", "DXF/IFC"])
def test_the_run_continues_where_it_stopped(project, pipeline_process, monkeypatch, stop, restart) -> None:
    _crash(project, pipeline_process, monkeypatch, stop, restart=restart)
    before = _steps(project)
    stored = _stored(project)["workflow"]
    assert before == WHOLE[:WHOLE.index(stop) + 1] and {"running", "failed"} & set(stored.values())
    shown = shown_workflow(_stored(project), project)
    assert [shown[key] for key in ("alignment", "dense_cloud", "classification", "refinement")] == ["completed"] * 4
    assert not home._workflow_is_active(home._live_workflow(_stored(project))) and not projects_page._project_is_processing(project)
    assert splat_jobs.cloud_ready(_stored(project), project) and not home._pipeline_processing_active(_stored(project), project)
    assert stopped_after_cloud(project) and run_alive(project) is None

    log = (project / "reports/pipeline.log").read_text(encoding="utf-8")
    app_state.processing.continue_after_cloud(project)
    assert run_alive(project) is not None and not stopped_after_cloud(project)  # at once, not when the process has loaded
    _wait(lambda: _stored(project)["workflow"]["refinement"] == "completed", project)
    again = ["Splat", "DXF/IFC"] if stop == "DXF/IFC" else ["Splat", "compact", "DXF/IFC"]
    assert _steps(project)[len(before):] == again  # no scene, no classification, no filter
    assert (project / "reports/pipeline.log").read_text(encoding="utf-8").startswith(log)
    assert not (project / "products" / FINISHED_CLOUD).exists() and not stopped_after_cloud(project)
    metrics = json.loads((project / "reports/run_metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "Completed" and metrics["settings"]["level_fill"] == {"added": 7}  # the report still knows the steps before
    assert step_times.summary(project)["groups"]["Klassifizierung"] == 12000


def test_without_the_splat_it_goes_on_with_the_export(project, pipeline_process, monkeypatch) -> None:
    _crash(project, pipeline_process, monkeypatch, "Splat", restart=True)
    before = len(_steps(project))
    app_state.processing.continue_after_cloud(project, without_splat=True)
    _wait(lambda: _stored(project)["workflow"]["refinement"] == "completed", project)
    assert _steps(project)[before:] == ["compact", "DXF/IFC"] and not read_splat_settings(project)["enabled"]


def test_a_second_crash_continues_again(project, pipeline_process, monkeypatch) -> None:
    _crash(project, pipeline_process, monkeypatch, "Splat", restart=True)
    settings, launched = pipeline_process
    settings["stop"] = "compact"
    app_state.processing.continue_after_cloud(project)
    _wait(lambda: _steps(project)[-1] == "compact", project)
    _kill(launched[-1])
    _wait(lambda: _stored(project)["workflow"]["refinement"] == "failed", project)
    assert stopped_after_cloud(project) and shown_workflow(_stored(project), project)["refinement"] == "completed"
    assert _steps(project).count("SAM3 classification") == 1


def test_the_app_restarts_while_the_run_goes_on_to_its_end(project, pipeline_process, monkeypatch) -> None:
    settings, launched = pipeline_process
    monkeypatch.setattr(processing.ProcessingManager, "_watch_pipeline", lambda *a: None)
    app_state.processing.start_pipeline(project)
    _wait(lambda: _steps(project)[-1:] == ["DXF/IFC"], project)
    launched[-1].wait(timeout=30)
    _restart_app(monkeypatch)
    assert _stored(project)["workflow"]["alignment"] == "running"  # nobody wrote the end
    assert set(shown_workflow(_stored(project), project).values()) <= {"completed", "skipped", "not_started", "none"}
    assert not stopped_after_cloud(project)


def test_an_earlier_crash_offers_nothing(project, pipeline_process, monkeypatch) -> None:
    """The cloud on the disk is the one of the run before: the new one did not finish its own."""
    (project / "products" / FINISHED_CLOUD).write_text(json.dumps({"cloud": "classified/classified.ply"}), encoding="utf-8")
    monkeypatch.setattr(processing.ProcessingManager, "_watch_pipeline", lambda *a: None)
    settings, launched = pipeline_process
    (project / "driver.py").write_text(DRIVER.replace('sys.argv.append("--resume-classification")', 'sys.argv.append("--reclassify")'), encoding="utf-8")
    settings["stop"] = "SAM3 classification"
    app_state.processing.start_pipeline(project)  # it cannot start: the photos are missing
    launched[-1].wait(timeout=60)
    assert _steps(project) == ["scene"]
    _wait(lambda: _stored(project)["workflow"]["alignment"] in ("failed", "running"), project)
    assert set(shown_workflow(_stored(project), project).values()) & {"failed", "running"}  # not finished: the new run did nothing
    assert stopped_after_cloud(project)["superseded"]
    (project / "products/dense/images/a.jpg").write_bytes(b"image")
    app_state.processing._jobs.clear()
    app_state.processing.start_pipeline(project)
    _wait(lambda: _steps(project)[-1:] == ["SAM3 classification"], project)
    _kill(launched[-1])
    assert not stopped_after_cloud(project)
    with pytest.raises(ValueError):
        app_state.processing.continue_after_cloud(project)


@pytest.mark.parametrize("damage", ["cloud gone", "cloud cut", "new cameras"])
def test_a_cloud_that_does_not_fit_is_not_continued(project, damage) -> None:
    cloud = project / "products/classified/classified.ply"
    (project / "products" / FINISHED_CLOUD).write_text(json.dumps({"cloud": "classified/classified.ply"}), encoding="utf-8")
    assert stopped_after_cloud(project)
    if damage == "cloud gone":
        cloud.rename(project / "moved.ply")
    elif damage == "cloud cut":
        _ply(cloud, time.time(), written=2)
    else:
        (project / "products/dense/cloud_outdated.txt").write_text("x", encoding="utf-8")
    assert not stopped_after_cloud(project)


def test_a_dead_las_export_leaves_no_locked_project(project, monkeypatch) -> None:
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    monkeypatch.setattr(processing.ProcessingManager, "_launch", staticmethod(lambda *a, **k: sleeper))
    monkeypatch.setattr(processing.ProcessingManager, "_watch_export", lambda *a: None)
    app_state.processing.export_las(project)
    assert shown_workflow(_stored(project), project)["export"] == "running"
    _kill(sleeper)
    _restart_app(monkeypatch)
    assert shown_workflow(_stored(project), project)["export"] == "not_started" and not projects_page._project_is_processing(project)


def _job(project: Path, kind: str, pid: int) -> None:
    folder, name, started = {"dxf": ("dxf", "job_status.json", "started"), "environment": ("environment", "job_status.json", "started_at"),
                             "splat": ("splat", "splat_status.json", "started_at")}[kind]
    path = project / "products" / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    record = {"state": "running", "pid": pid, "pid_started_at": psutil.Process(pid).create_time(), started: now, "updated_at": now}
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("kind", ["dxf", "environment", "splat"])
def test_a_job_that_outlives_its_run_keeps_the_project_locked(project, kind) -> None:
    (project / "products" / FINISHED_CLOUD).write_text(json.dumps({"cloud": "classified/classified.ply"}), encoding="utf-8")
    job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        _job(project, kind, job.pid)
        assert projects_page._project_is_processing(project)
        for start in (app_state.processing.continue_after_cloud, app_state.processing.start_pipeline, app_state.processing.reclassify):
            with pytest.raises(ValueError, match="still running"):
                start(project)
    finally:
        _kill(job)
    assert not projects_page._project_is_processing(project) and stopped_after_cloud(project)  # free again by itself


def test_the_note_of_a_copied_project_names_the_copy(tmp_path) -> None:
    original, copy = tmp_path / "original", tmp_path / "copy"
    for root in (original, copy):
        (root / "products/dense").mkdir(parents=True)
        (root / "products/scan_cad").mkdir()
        (root / "products/scan_cad/classes.json").write_text("{}", encoding="utf-8")
        _ply(root / "products/classified/classified.ply", time.time())
    products = original / "products"
    note = {"cloud": "classified/classified.ply", "dense_dir": str(products / "dense"), "export_classes": str(products / "scan_cad/classes.json"),
            "settings": {"classified_output": str(products / "classified/classified.ply"), "list": [str(products / "dense")]}}
    note_finished_cloud(products, note)
    text = (products / FINISHED_CLOUD).read_text(encoding="utf-8")
    assert "original" not in text
    (copy / "products" / FINISHED_CLOUD).write_text(text, encoding="utf-8")
    found = finished_cloud(copy / "products")
    target = copy.resolve() / "products"
    assert Path(found["dense_dir"]) == target / "dense" and Path(found["export_classes"]) == target / "scan_cad/classes.json"
    assert Path(found["settings"]["classified_output"]) == target / "classified/classified.ply"
    # paths of another project are not used
    (copy / "products" / FINISHED_CLOUD).write_text(json.dumps(note), encoding="utf-8")
    found = finished_cloud(copy / "products")
    assert found["dense_dir"] is None and found["export_classes"] is None
    (copy / "products" / FINISHED_CLOUD).write_text(json.dumps({"cloud": "../../original/products/classified/classified.ply"}), encoding="utf-8")
    assert finished_cloud(copy / "products") is None


def _change(project: Path, section: str, **values) -> None:
    document = _stored(project)
    document["settings"].setdefault(section, {}).update(values)
    app_state.projects.save(project, document)


def test_changed_settings_are_told_and_the_old_ones_stay(project, pipeline_process, monkeypatch) -> None:
    _crash(project, pipeline_process, monkeypatch, "Splat", restart=True)
    changed = lambda: app_state.processing.settings_changed_since_cloud(project, stopped_after_cloud(project))  # noqa: E731
    assert not changed()
    before = _stored(project)
    for section, values in (("classification", {"background_threshold": 0.7}), ("classification", {"min_votes": 5}),
                            ("classification", {"class_set": "indoor", "scene": "indoor"}), ("refinement", {"surface_fusion": False}),
                            ("refinement", {"depth_fill": False})):
        _change(project, section, **values)
        assert changed(), (section, values)
        app_state.projects.save(project, before)
    write_splat_settings(project, enabled=False)
    assert not changed()  # the splat is not part of the cloud
    classes = json.loads(project_classes_path(project).read_text(encoding="utf-8"))
    (project / "config").mkdir(exist_ok=True)
    (project / "config/classes.json").write_text(json.dumps({**classes, "note": "x"}), encoding="utf-8")
    assert changed()
    _change(project, "classification", background_threshold=0.7)
    app_state.processing.continue_after_cloud(project)
    _wait(lambda: _stored(project)["workflow"]["refinement"] == "completed", project)
    log = (project / "reports/pipeline.log").read_text(encoding="utf-8")
    assert "These settings changed since the cloud was made" in log and "background_threshold" in log
    assert _steps(project).count("SAM3 classification") == 1


def test_a_cut_cloud_is_classified_again_on_the_command_line(project, pipeline_process, monkeypatch) -> None:
    _crash(project, pipeline_process, monkeypatch, "Splat", restart=True)
    before = len(_steps(project))
    _ply(project / "products/classified/classified.ply", time.time(), written=2)
    (project / "products/dense/images/a.jpg").write_bytes(b"image")
    run = subprocess.run([sys.executable, str(project / "driver.py"), str(project), "-", "--outdir", str(project / "products"), "--resume-classification",
                          "--skip-export"], cwd=processing.PROJECT_ROOT, env=_environment(), capture_output=True, text=True, timeout=60)
    assert _steps(project)[before:][:3] == ["scene", "SAM3 classification", "refine"], run.stdout[-2000:] + run.stderr[-2000:]


# ---- the page ----


def _route() -> None:
    home._render_project_workspace(app_state.active_project())


_route.__module__ = "tests.continue_after_cloud_route"


@pytest.mark.anyio
@pytest.mark.parametrize("language, button, skip, hint", [
    ("en", "Continue processing", "Continue without splat", "Still to do: Gaussian splat, DXF/IFC."),
    ("de", "Verarbeitung fortsetzen", "Ohne Splat fortsetzen", "Es fehlt noch: Gaussian Splat, DXF/IFC.")])
async def test_the_overview_offers_to_continue(project, monkeypatch, language, button, skip, hint) -> None:
    use_language(monkeypatch, language)
    document = _stored(project)
    document["workflow"].update(alignment="running", dense_cloud="queued", classification="queued", refinement="queued")
    app_state.projects.save(project, document)
    (project / "products" / FINISHED_CLOUD).write_text(json.dumps({"cloud": "classified/classified.ply"}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(app_state.processing, "continue_after_cloud", lambda directory, **options: calls.append((directory, options)))
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_route)
        await user.open("/")
        for text in (button, skip, hint):
            await user.should_see(text)
        user.find(marker="continue-run").click()
        await asyncio.sleep(0.2)
        user.find(marker="continue-without-splat").click()
        await asyncio.sleep(0.2)
        assert calls == [(project, {"without_splat": False}), (project, {"without_splat": True})]
        write_splat_settings(project, enabled=False)
        await user.open("/")
        await user.should_see(marker="continue-run")
        await user.should_not_see(marker="continue-without-splat")
        (project / "products" / FINISHED_CLOUD).rename(project / "gone.json")
        await user.open("/")
        await user.should_not_see(marker="continue-run")


@pytest.mark.anyio
@pytest.mark.parametrize("language, wait, old, told, earlier", [
    ("en", "is still running", "Continue with the present point cloud", "only apply after a new classification", "of an earlier run"),
    ("de", "läuft noch", "Mit der bisherigen Punktwolke fortsetzen", "erst nach einer neuen Klassifizierung", "eines früheren Laufs")])
async def test_the_overview_tells_why_it_waits_and_what_changed(project, monkeypatch, language, wait, old, told, earlier) -> None:
    use_language(monkeypatch, language)
    document = _stored(project)
    document["workflow"].update(alignment="failed", dense_cloud="queued", classification="queued", refinement="queued")
    app_state.projects.save(project, document)
    note = {"cloud": "classified/classified.ply", "options": {"min_votes": 77}, "superseded": True}
    (project / "products" / FINISHED_CLOUD).write_text(json.dumps(note), encoding="utf-8")
    job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        _job(project, "dxf", job.pid)
        async with user_simulation(root=lambda: None) as user:
            ui.page("/")(_route)
            await user.open("/")
            await user.should_see(wait)
            await user.should_not_see(marker="continue-run")
            _kill(job)
            await user.open("/")
            for text in (old, told, earlier):
                await user.should_see(text)
    finally:
        _kill(job)
