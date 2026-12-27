# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Steps with a valid result are shown as completed although a run of the command line did not write the project file.

All projects are synthetic; the times of their files follow the order in which the pipeline writes them.
"""

from __future__ import annotations

import os
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app import splat_jobs
from samcloud.app.pages import home
from samcloud.app.state import state as app_state
from samcloud.app.workflow_results import shown_workflow
from samcloud.core.outdated import mark_outdated
from samcloud.engine.pipeline import RUN_LOCK
from test_workflow_live_steps import _project, _save, _show, _steps, _write_json, panel  # noqa: F401 - panel is a fixture

STEPS = ("alignment", "control_points", "dense_cloud", "classification", "refinement", "export")
STORED = {**dict.fromkeys(STEPS, "not_started"), "control_points": "skipped"}
BASE = time.time() - 10_000
RUN_END = BASE + 600


def _ply(path: Path, at: float, *, points: int = 4, written: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {points}\nproperty float x\nproperty float y\n"
              "property float z\nproperty uchar scalar_class\nend_header\n").encode()
    path.write_bytes(header + bytes(13 * (points if written is None else written)))
    os.utime(path, (at, at))


def _las(path: Path, at: float, *, written: int = 4) -> None:
    header = bytearray(375)
    header[:4], header[25] = b"LASF", 4
    header[96:100], header[105:107] = struct.pack("<I", 375), struct.pack("<H", 36)
    header[247:255] = struct.pack("<Q", 4)
    path.write_bytes(bytes(header) + bytes(36 * written))
    os.utime(path, (at, at))


def _file(path: Path, at: float, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (at, at))


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, tz=timezone.utc).isoformat()


def _progress(directory: Path, percent: float, stage: str = "Complete", key: str | None = None, at: float = RUN_END + 1) -> None:
    _write_json(directory / "reports" / "progress.json", {
        "percent": percent, "stage": stage, "stage_key": key, "started_at": BASE, "updated_at": at, "stages": []})


def _finished(root: Path, workflow: dict | None = None, **extra) -> tuple[Path, dict]:
    """A project a run of the command line completed: every result, but ``not_started`` in the project file."""
    directory, document = _project(root, {**STORED, "control_points_mode": "none", **(workflow or {})}, **extra)
    products = directory / "products"
    _file(products / "image_list.txt", BASE + 10)
    _file(products / "sparse" / "0" / "points3D.bin", BASE + 100)
    _ply(products / "dense" / "fused.ply", BASE + 200)
    _ply(products / "classified" / "classified_raw.ply", BASE + 300)
    _ply(products / "classified" / "classified.ply", BASE + 400)
    _write_json(directory / "reports" / "run_metrics.json", {"status": "Completed", "finished_at": _iso(RUN_END)})
    _progress(directory, 100)
    return directory, document


def _completed(document: dict, directory: Path) -> list[str]:
    return [step for step, status in shown_workflow(document, directory).items() if status == "completed"]


ALL = ["alignment", "dense_cloud", "classification", "refinement"]


@pytest.mark.anyio
@pytest.mark.parametrize("language, done, open_", [("en", "completed", "not started"), ("de", "Abgeschlossen", "Nicht gestartet")])
async def test_the_panel_shows_the_results_of_a_command_line_run(panel, monkeypatch, language, done, open_) -> None:
    use_language(monkeypatch, language)
    directory, document = _finished(panel)
    before = (directory / "project.samcloud.yml").read_bytes()
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        steps = _steps()
        assert [step["complete"] for step in steps[1:7]] == [True, False, True, True, True, False]
        assert [step["status"] for step in steps[3:7]] == [done, done, done, open_]
    assert (directory / "project.samcloud.yml").read_bytes() == before  # nothing is written


def test_only_missing_statuses_are_derived(tmp_path: Path) -> None:
    directory, document = _finished(tmp_path)
    assert _completed(document, directory) == ALL
    assert shown_workflow(document, directory)["control_points"] == "skipped"
    assert shown_workflow(document, None) == document["workflow"] and shown_workflow(None, directory) == {}


def test_a_drone_run_with_a_compressed_cloud_and_later_reclassified_files(tmp_path: Path) -> None:
    directory, document = _finished(tmp_path, {"control_points": "not_started"})
    products, report = directory / "products", directory / "reports" / "control_points_report.json"
    (products / "dense" / "fused.ply").replace(products / "dense" / "fused.ply.gz")
    _ply(products / "classified" / "classified.ply", RUN_END + 3000)  # classes improved by a later tool
    _write_json(report, {"gate": {"passed": True}})
    assert _completed(document, directory) == ["alignment", "control_points", *ALL[1:]]
    _write_json(report, {"gate": {"passed": False}})
    assert _completed(document, directory) == ALL


@pytest.mark.parametrize("stage_key, expected", [
    (None, []), ("prepare_images", []), ("matching", []), ("dense_stereo", ["alignment"]), ("splat", ALL[:2]),
    ("classification", ALL[:2]), ("geometry_refinement", ALL[:2]), ("unknown", [])])
def test_a_running_or_interrupted_run_keeps_its_open_steps(tmp_path: Path, stage_key, expected) -> None:
    directory, document = _finished(tmp_path)
    _progress(directory, 40, "x", stage_key, RUN_END + 100)
    assert _completed(document, directory) == expected


def test_a_run_waiting_for_control_points_has_only_the_alignment(tmp_path: Path) -> None:
    directory, document = _finished(tmp_path, {"control_points": "not_started"})
    _progress(directory, 100, "Waiting for control points")
    assert _completed(document, directory) == ["alignment"]


def _half_dense(products: Path) -> None:
    _ply(products / "dense" / "fused.ply", BASE + 200, written=2)


def _half_classified(products: Path) -> None:
    _ply(products / "classified" / "classified.ply", BASE + 400, written=2)


def _raw_only(products: Path) -> None:
    (products / "classified" / "classified.ply").replace(products / "classified" / "classified_other.ply")


def _reclassified_without_report(products: Path) -> None:
    _ply(products / "classified" / "classified_raw.ply", RUN_END + 500)


def _new_alignment(products: Path) -> None:
    _file(products / "sparse" / "0" / "points3D.bin", RUN_END + 500)


def _new_alignment_running(products: Path) -> None:
    (products / "alignment_new").mkdir()


def _new_images(products: Path) -> None:
    _file(products / "image_list.txt", RUN_END + 500)


def _no_model(products: Path) -> None:
    _file(products / "sparse" / "0" / "points3D.bin", BASE + 100, "")


@pytest.mark.parametrize("change, expected", [
    (mark_outdated, ["alignment"]), (_half_dense, ["alignment"]), (_half_classified, ALL[:2]), (_raw_only, ALL[:2]),
    (_reclassified_without_report, ALL[:2]), (_new_alignment, ["alignment"]), (_new_alignment_running, []),
    (_new_images, []), (_no_model, [])])
def test_incomplete_or_old_results_do_not_count(tmp_path: Path, change, expected) -> None:
    directory, document = _finished(tmp_path)
    assert _completed(document, directory) == ALL
    change(directory / "products")
    assert _completed(document, directory) == expected


def test_a_cloud_without_any_report_of_a_run_does_not_count(tmp_path: Path) -> None:
    directory, document = _finished(tmp_path)
    for name in ("run_metrics.json", "progress.json"):
        (directory / "reports" / name).replace(directory / "reports" / f"other_{name}")
    assert _completed(document, directory) == []


@pytest.mark.parametrize("stored, expected", [
    ({"alignment": "failed", "dense_cloud": "queued"}, []), ({"alignment": "running"}, []),
    ({"control_points": "waiting"}, ["alignment"]), ({"dense_cloud": "failed"}, ["alignment"]),
    ({"classification": "running"}, ALL[:2]), ({"classification": "failed"}, ALL[:2]),
    ({"refinement": "queued"}, ALL[:3]), ({"export": "failed"}, ALL), ({"export": "running"}, ALL)])
def test_running_failed_and_queued_steps_have_priority(tmp_path: Path, stored, expected) -> None:
    directory, document = _finished(tmp_path, stored)
    _las(directory / "products" / "classified" / "classified.las", RUN_END)
    shown = shown_workflow(document, directory)
    assert {step: shown[step] for step in stored} == stored
    assert _completed(document, directory) == expected


def test_a_live_run_without_a_progress_file_of_its_own(tmp_path: Path) -> None:
    directory, document = _finished(tmp_path)
    lock = directory / "products" / RUN_LOCK

    def held(at: float) -> None:
        lock.write_text(f" {os.getpid()} {datetime.fromtimestamp(at).isoformat(timespec='seconds')}\n", encoding="utf-8")

    held(time.time())
    assert _completed(document, directory) == []
    _write_json(directory / "reports" / "run_metrics.json", {"status": "Completed", "finished_at": _iso(time.time() + 5)})
    assert _completed(document, directory) == ALL  # the point cloud is done, the drawings are being made
    lock.write_text(" 999999999 2026-01-01T00:00:00\n", encoding="utf-8")
    assert _completed(document, directory) == ALL


def test_the_export_needs_a_whole_file_of_the_present_cloud(tmp_path: Path) -> None:
    directory, document = _finished(tmp_path)
    las = directory / "products" / "classified" / "classified.las"
    _las(las, BASE + 500)
    assert _completed(document, directory) == [*ALL, "export"]
    _las(las, BASE + 501, written=1)
    assert _completed(document, directory) == ALL
    _las(las, BASE + 300)
    assert _completed(document, directory) == ALL


def test_a_scan_of_the_command_line(tmp_path: Path) -> None:
    skipped = dict.fromkeys(("alignment", "control_points", "dense_cloud"), "skipped")
    directory, document = _finished(tmp_path, skipped)
    document["acquisition"] = {"type": "scan"}
    _las(directory / "products" / "classified" / "classified.las", BASE + 400)
    record = directory / "products" / "scan_run.json"
    stages = {name: {"done": True} for name in ("Scan classification", "Classified cloud")}
    _write_json(record, {"stages": stages})
    assert _completed(document, directory) == ["classification", "refinement", "export"]
    _progress(directory, 80, "x", "scan_images")
    assert _completed(document, directory) == ["classification"]
    _progress(directory, 100)
    _write_json(record, {"stages": {**stages, "Classified cloud": {"done": False}}})
    assert _completed(document, directory) == []


def _drawings(directory: Path, at: float) -> None:
    _file(directory / "products" / "dxf" / "export" / "p_1_clean.dxf", at)
    _file(directory / "products" / "bim" / "p" / "p.ifc", at)


def test_drawings_of_an_older_cloud_are_not_completed(tmp_path: Path) -> None:
    directory, _ = _finished(tmp_path)
    _drawings(directory, BASE + 700)
    assert home._dxf_ifc_step(directory)["status"] == "completed"
    _drawings(directory, BASE + 350)
    assert home._dxf_ifc_step(directory)["status"] == "ready"
    _drawings(directory, BASE + 700)
    mark_outdated(directory / "products")
    assert home._dxf_ifc_step(directory)["status"] == "ready"


def test_the_splat_uses_the_same_answer(tmp_path: Path, monkeypatch) -> None:
    directory, document = _finished(tmp_path, settings={"splat": {"enabled": True}})
    monkeypatch.setattr(splat_jobs, "load_project", lambda _directory: document)
    assert splat_jobs.cloud_ready(document, directory) and splat_jobs.step(directory)["status"] == "ready"
    mark_outdated(directory / "products")
    assert not splat_jobs.cloud_ready(document, directory) and splat_jobs.step(directory)["status"] == "not_started"


def _workspace() -> None:
    home._render_project_workspace(app_state.active_project())


_workspace.__module__ = "tests.workflow_results_route"


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["finished", "interrupted", "running"])
async def test_the_buttons_fit_the_shown_status(panel, monkeypatch, case) -> None:
    use_language(monkeypatch, "en")
    directory, document = _finished(panel)
    dense = directory / "products" / "dense"
    (dense / "sparse").mkdir()
    _file(dense / "fused.ply.vis", BASE + 200)
    if case == "interrupted":
        _progress(directory, 90, "x", "classification")
    if case == "running":  # the drawings of a command line run are being made
        monkeypatch.setattr(home, "run_alive", lambda _directory: BASE)
    monkeypatch.setattr(app_state, "active_project_directory", directory)
    from samcloud.app.i18n import t

    texts = {name: t(f"home.workspace.{key}", **values) for name, key, values in (
        ("start", "start_automatic", {}), ("export", "export_las", {}), ("reclassify", "reclassify", {"engine": "SAM3"}))}
    async with user_simulation(root=lambda: None) as user:
        ui.page("/workspace")(_workspace)
        await user.open("/workspace")
        shown = {"finished": {"export", "reclassify"}, "interrupted": {"start"}, "running": set()}[case]
        for name, text in texts.items():
            await (user.should_see if name in shown else user.should_not_see)(text)
