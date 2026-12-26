# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF export GUI tests: no automatic runs, staleness, compositing, jobs, culling, profiles, page smoke, end to end."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, AsyncIterator

import ezdxf
import laspy
import numpy as np
import pytest
import yaml
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from dxf_synthetic import (
    write_classified_ply_from_las,
    write_indoor_building,
    write_outdoor_scene,
)
from samcloud.app import dxf_controller as controller_module
from samcloud.app.dxf_controller import DxfPageController
from samcloud.app.pages import dxf as dxf_page
from samcloud.app.state import state as app_state
from samcloud.dxf import jobs, pipeline, preview, writer
from samcloud.dxf.pipeline import save_cached_result
from samcloud.dxf.cancel import CancelToken
from samcloud.dxf.job_runner import DxfJobRunner
from samcloud.dxf.las_source import (
    Frame,
    classified_ply_source,
    iter_source_chunks,
    read_las_header_origin,
    read_las_info,
)
from samcloud.classification.custom import project_classes_path
from samcloud.engine.export_las import export_las as export_classified_las
from samcloud.engine.ply_io import write_classified_ply
from samcloud.dxf.overlay import composite
from samcloud.dxf.result import (
    BackgroundImage,
    DxfPlanResult,
    LayerStatus,
    vector_payload,
    visible_cells,
    visible_entity_indices,
)
from samcloud.ortho import (
    build as ortho_build,
    colorize as ortho_colorize,
    dsm as ortho_dsm,
)
from samcloud.ortho.plan import clean_plan_cache_dir

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

_LOGGER = logging.getLogger("samcloud.tests.dxf_gui")


def _no_progress(_fraction: float, _stage: str) -> None:
    return None


def _make_project(root: Path, name: str, kind: str) -> tuple[Path, Path]:
    """Create a minimal SAMcloud project folder with a classified LAS at the default location."""
    project = (root / name).resolve()
    las = project / "products" / "classified" / "classified.las"
    if kind == "indoor":
        write_indoor_building(las)
    elif kind == "outdoor":
        write_outdoor_scene(las)
    elif kind == "flurseg":
        write_outdoor_scene(las, profile="flurseg")
    elif kind == "no_profile":
        _write_las_without_provenance(las)
    else:
        raise ValueError(kind)
    class_set = "indoor" if kind == "indoor" else "outdoor"
    document = {
        "project": {"name": name},
        "settings": {"classification": {"class_set": class_set}},
        "workflow": {},
    }
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    return project, las


def _write_las_without_provenance(path: Path) -> None:
    rng = np.random.default_rng(7)
    xyz = np.column_stack(
        (
            rng.uniform(0.0, 20.0, 3000),
            rng.uniform(0.0, 12.0, 3000),
            rng.normal(0.0, 0.01, 3000),
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.floor(np.min(xyz, axis=0))
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cloud.classification = np.full(len(xyz), 2, dtype=np.uint8)
    cloud.write(path)


def _prepare_indoor(project: Path, las: Path) -> list[str]:
    """Run preview, alignment and level detection in-process; return level ids."""
    token = CancelToken()
    jobs.run_preview(project, las, _no_progress, token, _LOGGER)
    jobs.run_align(project, las, _no_progress, token, _LOGGER)
    jobs.run_levels(project, las, _no_progress, token, _LOGGER)
    return [str(level["id"]) for level in DxfPageController(project).available_levels()]


def _generate(project: Path, las: Path, level_ids: list[str | None], mode: str) -> None:
    for level_id in level_ids:
        jobs.run_generate(
            project, las, level_id, _no_progress, CancelToken(), _LOGGER, mode=mode
        )


@pytest.fixture
def heavy_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace every heavy entry point by a recorder; any call is a failure of 'nothing runs automatically'."""
    calls: list[str] = []

    def recorder(name: str) -> Any:
        def record(*_args: Any, **_kwargs: Any) -> None:
            calls.append(name)
            raise AssertionError(f"{name} must not run automatically")

        return record

    for module, name in (
        (jobs, "create_preview"),
        (jobs, "estimate_alignment"),
        (jobs, "detect_levels"),
        (jobs, "generate_plan"),
        (jobs, "export_plan_localized"),
        (jobs, "build_orthophoto"),
        (preview, "create_preview"),
        (pipeline, "generate_plan"),
        (writer, "export_plan"),
        (jobs, "segment_ortho"),
        (jobs, "generate_clean_plan"),
        (ortho_build, "build_orthophoto"),
        (ortho_colorize, "colorize"),
        (ortho_dsm, "read_cloud"),
    ):
        monkeypatch.setattr(module, name, recorder(f"{module.__name__}.{name}"))
    monkeypatch.setattr(DxfJobRunner, "start", recorder("DxfJobRunner.start"))
    return calls


def _dxf_route() -> None:
    dxf_page.render()


# NiceGUI's test reset drops sys.modules entries of page modules outside "tests."; keep samcloud loaded.
_dxf_route.__module__ = "tests.dxf_gui_route"


def _ifc_route() -> None:
    dxf_page.render("ifc")


_ifc_route.__module__ = "tests.dxf_gui_route"


@asynccontextmanager
async def _dxf_user(
    project: Path, monkeypatch: pytest.MonkeyPatch, path: str = "/dxf"
) -> AsyncIterator[User]:
    """The DXF view at ``/dxf`` or the IFC view at ``/dxf/ifc``."""
    monkeypatch.setattr(app_state, "active_project_directory", project)
    monkeypatch.setattr(dxf_page, "_RUNNERS", {})
    async with user_simulation(root=lambda: None) as user:
        ui.page("/dxf")(_dxf_route)
        ui.page("/dxf/ifc")(_ifc_route)
        await user.open(path)
        yield user


def _element(user: User, marker: str) -> Any:
    elements = user.find(marker=marker).elements
    assert len(elements) == 1, (
        f"expected one element marked {marker!r}, found {len(elements)}"
    )
    return next(iter(elements))


def _set(user: User, marker: str, value: Any) -> None:
    with user:
        _element(user, marker).value = value


def _no_error_logs(caplog: pytest.LogCaptureFixture) -> None:
    errors = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ]
    assert not errors, errors


# --------------------------------------------------------------------------- 1. nothing runs automatically


def test_controller_settings_never_start_heavy_work(
    tmp_path: Path, heavy_calls: list[str]
) -> None:
    project, las = _make_project(tmp_path, "Calls", "indoor")
    controller = DxfPageController(project)
    controller.refresh_state()
    controller.set_mode_override("indoor")
    controller.set_mode_override(None)
    controller.set_profile("sam3_indoor")
    controller.set_scale_factor(1.25)
    controller.measure_scale([0.0, 0.0], [2.0, 0.0], 2.0)
    level = controller.add_level_at(0.0)
    controller.add_level(3.0, 5.6)
    controller.rename_level(level["id"], "Ground")
    controller.move_level(level["id"], floor_z=0.1, ceiling_z=2.7)
    controller.set_level_checked(level["id"], False)
    controller.set_cell_size(0.03)
    controller.set_layer_mode("A-WALL", "footprint")
    controller.set_layer_z_band("A-COLS", 0.5, 1.5)
    controller.reset_layer_override("A-COLS")
    for key, value in (
        ("image_opacity", 0.3),
        ("dxf_opacity", 0.6),
        ("image_source", "classes"),
        ("coordinates", "original"),
        ("wall_centerlines", False),
        ("door_swing_arc", True),
        ("side_axis", "y"),
        ("slab_center", 2.0),
        ("slab_thickness", 1.0),
    ):
        controller.set_view_option(key, value)
    controller.delete_level(level["id"])
    controller.set_las_path(las)
    for level_id in controller.review_targets():
        controller.is_stale(level_id)
        controller.export_enabled(level_id)
        controller.cached_result(level_id)
    controller.stale_levels()
    assert heavy_calls == []
    assert not controller.is_running()


@pytest.mark.anyio
@pytest.mark.parametrize("with_cache", [True, False])
async def test_page_open_and_every_setting_start_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    with_cache: bool,
) -> None:
    project, las = _make_project(tmp_path, "Haus", "indoor")
    level_ids = _prepare_indoor(project, las)
    if with_cache:
        _generate(project, las, level_ids, "indoor")
    calls: list[str] = []
    for module, name in (
        (jobs, "create_preview"),
        (jobs, "estimate_alignment"),
        (jobs, "detect_levels"),
        (jobs, "generate_plan"),
        (jobs, "export_plan_localized"),
        (pipeline, "generate_plan"),
        (writer, "export_plan"),
    ):
        monkeypatch.setattr(
            module,
            name,
            lambda *_a, _n=f"{module.__name__}.{name}", **_k: calls.append(_n),
        )
    monkeypatch.setattr(
        DxfJobRunner, "start", lambda *_a, **_k: calls.append("DxfJobRunner.start")
    )
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("Side view and levels")
        await user.should_see("DXF review")
        if with_cache:
            await user.should_see(marker="review-canvas")
        else:
            await user.should_see(marker="no-cache")
        first = level_ids[0]
        _set(user, "cell-size", 0.04)
        _set(user, f"layer-mode-A-WALL", "footprint")
        _set(user, f"layer-zmin-A-COLS", 0.4)
        _set(user, "wall-output", "polygons")
        _set(user, "door-swing", True)
        _set(user, "coordinates", "original")
        _set(user, "slab-center", 3.0)
        _set(user, "slab-thickness", 2.0)
        _set(user, "side-axis", "y")
        _set(user, f"level-name-{first}", "EG")
        user.find(marker=f"level-name-{first}").trigger("blur")
        _set(user, f"level-floor-{first}", 0.05)
        user.find(marker="side-canvas").trigger(
            "level_move", {"id": first, "edge": "ceiling", "z": 2.55}
        )
        user.find(marker="side-canvas").trigger("add_level", {"z": 7.0})
        _set(user, "scale-factor", 1.0)
        user.find(marker="scale-apply").click()
        await user.should_see("DXF review")
        if with_cache:
            _set(user, "image-opacity", 40)
            _set(user, "dxf-opacity", 70)
            _set(user, "image-source", "classes")
        _set(user, "mode-select", "indoor")
        await user.should_see("DXF review")
    assert calls == []
    _no_error_logs(caplog)
    stored = json.loads(
        (project / "products" / "dxf" / "state.json").read_text(encoding="utf-8")
    )
    assert stored["overrides"]["cell_size"] == pytest.approx(0.04)
    assert stored["overrides"]["layers"]["A-WALL"]["mode"] == "footprint"
    assert (
        stored["view"]["wall_centerlines"] is False
        and stored["view"]["door_swing_arc"] is True
    )
    assert (
        stored["view"]["side_axis"] == "y"
        and stored["view"]["coordinates"] == "original"
    )
    assert any(
        level["name"] == "EG" and level["ceiling_z"] == pytest.approx(2.55)
        for level in stored["levels"]
    )
    assert len(stored["levels"]) == 3
    if with_cache:
        assert stored["view"]["image_opacity"] == pytest.approx(0.4)
        assert stored["view"]["dxf_opacity"] == pytest.approx(0.7)
        assert stored["view"]["image_source"] == "classes"


# --------------------------------------------------------------------------- 2. stale after settings change


@pytest.mark.anyio
async def test_setting_change_marks_cache_stale_and_disables_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project, las = _make_project(tmp_path, "Stale", "indoor")
    level_ids = _prepare_indoor(project, las)
    _generate(project, las, level_ids, "indoor")
    controller = DxfPageController(project)
    assert all(
        not controller.is_stale(level) and controller.export_enabled(level)
        for level in level_ids
    )
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="review-canvas")
        await user.should_not_see(marker="review-stale")
        assert _element(user, "export").enabled
        _set(user, "cell-size", 0.05)
        await user.should_see(marker="review-stale")
        await user.should_see(marker="stale-banner")
        assert not _element(user, "export").enabled
        assert not _element(user, "export-all").enabled
    _no_error_logs(caplog)
    controller = DxfPageController(project)
    assert controller.is_stale(level_ids[0]) and not controller.export_enabled(
        level_ids[0]
    )
    controller.set_cell_size(None)
    assert not controller.is_stale(level_ids[0])
    controller.rename_level(level_ids[1], "Attic")
    assert controller.is_stale(level_ids[1]) and not controller.export_enabled(
        level_ids[1]
    )
    controller.set_scale_factor(1.1)
    assert controller.is_stale(level_ids[0]) and not controller.all_exports_enabled()


# --------------------------------------------------------------------------- 3. compositing


@pytest.mark.parametrize("image_opacity", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("dxf_opacity", [0.0, 0.5, 1.0])
def test_composite_matches_reference_values(
    image_opacity: float, dxf_opacity: float
) -> None:
    image = np.array([[[200, 100, 50], [200, 100, 50]]], dtype=np.uint8)
    overlay = np.array([[[0, 0, 255, 255], [0, 0, 255, 0]]], dtype=np.uint8)
    expected_base = {
        0.0: (255.0, 255.0, 255.0),
        0.5: (227.5, 177.5, 152.5),
        1.0: (200.0, 100.0, 50.0),
    }[image_opacity]
    covered = tuple(
        0.0 * dxf_opacity + value * (1.0 - dxf_opacity) for value in expected_base
    )
    covered = (
        covered[0],
        covered[1],
        255.0 * dxf_opacity + expected_base[2] * (1.0 - dxf_opacity),
    )
    reference = {
        (0.0, 0.0): (255, 255, 255),
        (0.0, 0.5): (128, 128, 255),
        (0.0, 1.0): (0, 0, 255),
        (0.5, 0.0): (228, 178, 153),
        (0.5, 0.5): (114, 89, 204),
        (0.5, 1.0): (0, 0, 255),
        (1.0, 0.0): (200, 100, 50),
        (1.0, 0.5): (100, 50, 153),
        (1.0, 1.0): (0, 0, 255),
    }[(image_opacity, dxf_opacity)]
    result = composite(image, overlay, image_opacity, dxf_opacity)
    assert np.allclose(result[0, 0], reference, atol=1)
    assert np.allclose(result[0, 0], covered, atol=1)
    assert np.allclose(result[0, 1], expected_base, atol=1)
    dark = composite(
        image,
        overlay,
        image_opacity,
        dxf_opacity,
        background=controller_module.REVIEW_BACKGROUND,
    )
    dark_base = np.array([200, 100, 50]) * image_opacity + np.array(
        controller_module.REVIEW_BACKGROUND
    ) * (1 - image_opacity)
    assert np.allclose(dark[0, 1], dark_base, atol=1)


def test_snapshot_uses_compositing(tmp_path: Path) -> None:
    project, las = _make_project(tmp_path, "Snap", "outdoor")
    _generate(project, las, [None], "outdoor")
    controller = DxfPageController(project)
    path = controller.save_snapshot(None, "rgb", image_opacity=0.0, dxf_opacity=0.0)
    assert (
        path.parent == project / "products" / "dxf" / "snapshots"
        and path.suffix == ".png"
    )
    import cv2

    pixels = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    assert np.all(
        np.abs(pixels.astype(int) - np.array(controller_module.REVIEW_BACKGROUND)) <= 1
    )
    full = cv2.imread(
        str(
            controller.save_snapshot(
                None, "classes", image_opacity=1.0, dxf_opacity=1.0
            )
        )
    )
    assert full.shape == pixels.shape and not np.array_equal(
        cv2.cvtColor(full, cv2.COLOR_BGR2RGB), pixels
    )


# --------------------------------------------------------------------------- 4. job runner (real subprocess)


def _wait_for_job(runner: DxfJobRunner, timeout: float = 180.0) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while runner.is_running():
        seen.append(runner.status())
        assert time.monotonic() < deadline, "DXF job did not finish in time"
        time.sleep(0.05)
    seen.append(runner.status())
    return seen


def test_job_runner_progress_completion_and_cancel_keeps_cache(tmp_path: Path) -> None:
    project, las = _make_project(tmp_path, "Jobs", "outdoor")
    runner = DxfJobRunner(project)
    controller = DxfPageController(project, runner=runner)
    controller.start_job("preview")
    with pytest.raises(RuntimeError):
        runner.start("preview", las)
    seen = _wait_for_job(runner)
    assert seen[0]["state"] == "running" and seen[0]["action"] == "preview"
    assert seen[-1]["state"] == "done" and seen[-1]["fraction"] == pytest.approx(1.0)
    assert (project / "products" / "dxf" / "preview.npz").is_file()
    assert any("%]" in line for line in runner.log_tail(200)), (
        "progress callback lines missing from job.log"
    )

    controller.start_job("generate")
    assert _wait_for_job(runner)[-1]["state"] == "done"
    cache = project / "products" / "dxf" / "site"
    before = {
        path.name: path.read_bytes() for path in cache.iterdir() if path.is_file()
    }
    assert "result.json" in before

    controller.start_job("generate")
    runner.cancel()
    final = _wait_for_job(runner)[-1]
    assert final["state"] == "cancelled"
    after = {path.name: path.read_bytes() for path in cache.iterdir() if path.is_file()}
    assert after == before
    assert DxfPageController(project).export_enabled(None)


# --------------------------------------------------------------------------- 5. culling


def test_vector_payload_culling_returns_only_intersecting_cells() -> None:
    entities = [
        {"type": "line", "start": [float(x), 1.0], "end": [float(x) + 0.5, 1.0]}
        for x in range(10)
    ]
    entities.append({"type": "line", "start": [9.6, 10.0], "end": [10.0, 10.0]})
    result = DxfPlanResult(
        "Cull",
        "site",
        "outdoor",
        "sam3_outdoor",
        1.0,
        Frame(np.zeros(3)),
        "fp",
        {"S-CURB": entities},
        {"S-CURB": LayerStatus("S-CURB", "ok", None, len(entities))},
        {"S-CURB": 140},
        BackgroundImage(None, None, (0.0, 0.0, 10.0, 10.0)),
    )
    payload = vector_payload(result, grid_size=10)
    layer = payload["layers"]["S-CURB"]
    left, bottom = layer["bounds"][0], layer["bounds"][1]
    assert layer["cell_size"] == pytest.approx(1.0) and (left, bottom) == pytest.approx(
        (0.0, 1.0)
    )
    viewport = (2.1, 1.1, 4.9, 1.9)
    cells = visible_cells(layer, viewport)
    assert cells == ["2:0", "3:0", "4:0"]
    for key in cells:
        x, y = (int(part) for part in key.split(":"))
        cell_left, cell_bottom = left + x * 1.0, bottom + y * 1.0
        assert cell_left <= viewport[2] and cell_left + 1.0 >= viewport[0]
        assert cell_bottom <= viewport[3] and cell_bottom + 1.0 >= viewport[1]
    assert visible_entity_indices(layer, viewport) == [2, 3, 4]
    assert visible_cells(layer, (9.0, 10.0, 9.8, 10.5)) == ["9:9"]
    assert visible_entity_indices(layer, (9.0, 10.0, 9.8, 10.5)) == [10]
    assert visible_cells(layer, (20.0, 20.0, 30.0, 30.0)) == []
    assert set(visible_cells(layer, (-1.0, -1.0, 11.0, 11.0))) == set(layer["grid"])


# --------------------------------------------------------------------------- 6. profile required / blocked


@pytest.mark.anyio
async def test_missing_profile_requires_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project, _las = _make_project(tmp_path, "Scanner", "no_profile")
    controller = DxfPageController(project)
    assert controller.profile_required
    with pytest.raises(ValueError, match="profile"):
        controller.start_job("preview")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="profile-required")
        await user.should_not_see("Preparation")
        _set(user, "profile-required", "sam3_outdoor")
        await user.should_see("Preparation")
    _no_error_logs(caplog)
    assert not DxfPageController(project).profile_required
    assert DxfPageController(project).profile == "sam3_outdoor"


@pytest.mark.anyio
async def test_flurseg_indoor_is_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project, _las = _make_project(tmp_path, "Strasse", "flurseg")
    controller = DxfPageController(project)
    assert controller.profile == "flurseg_v1" and controller.blocked_message is None
    controller.set_mode_override("indoor")
    assert (
        controller.blocked_message is not None
        and "outdoor" in controller.blocked_message
    )
    assert not controller.export_enabled(None)
    with pytest.raises(ValueError, match="FlurSeg"):
        controller.start_job("preview")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(
            "The FlurSeg v1 profile supports outdoor projects only", marker="blocked"
        )
        await user.should_not_see("Preparation")
        _set(user, "mode-select", "outdoor")
        await user.should_see("Preparation")
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_dxf_page_without_classified_cloud_explains_and_starts_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    heavy_calls: list[str],
) -> None:
    project = (tmp_path / "NoLas").resolve()
    project.mkdir()
    document = {"project": {"name": "NoLas"}, "workflow": {}}
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    assert (
        controller_module.dxf_unavailable_reason(project)
        == controller_module.DXF_NOT_CLASSIFIED_HINT
    )
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("Classify the point cloud first", marker="dxf-not-ready")
        await user.should_not_see("Preparation")
        await user.should_not_see(marker="las-path")
        await user.should_not_see(marker="dxf-export-las")
    assert heavy_calls == []
    assert not (project / "products" / "dxf").exists(), (
        "the not-ready page must not create DXF state or caches"
    )
    _no_error_logs(caplog)


def _make_ply_project(root: Path, name: str, kind: str) -> tuple[Path, Path]:
    """Create a project holding only products/classified/classified.ply (classification done, LAS never exported).

    The PLY carries exactly the points of the matching LAS fixture, which is written outside the project.
    """
    reference = (root / f"{name}_reference" / "classified.las").resolve()
    mode = "indoor" if kind == "indoor" else "outdoor"
    if kind == "indoor":
        write_indoor_building(reference)
    elif kind == "outdoor":
        write_outdoor_scene(reference)
    else:
        raise ValueError(kind)
    project = (root / name).resolve()
    ply = write_classified_ply_from_las(
        reference,
        project / "products" / "classified" / "classified.ply",
        mode=mode,
        strict=False,
    )
    document = {
        "project": {"name": name},
        "settings": {"classification": {"class_set": mode, "engine": "sam3"}},
        "workflow": {},
    }
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    return project, ply


def _export_las_project(
    root: Path, name: str, ply: Path, kind: str
) -> tuple[Path, Path]:
    """Create a second project whose classified LAS is written from the PLY by the real LAS export (no PLY kept)."""
    mode = "indoor" if kind == "indoor" else "outdoor"
    project = (root / name).resolve()
    las = project / "products" / "classified" / "classified.las"
    export_classified_las(
        ply,
        las,
        project_classes_path(project),
        100_000,
        "LOCAL",
        "LOCAL",
        mode,
        None,
        "sam3",
    )
    document = {
        "project": {"name": name},
        "settings": {"classification": {"class_set": mode, "engine": "sam3"}},
        "workflow": {},
    }
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    return project, las


def _layer_summary(project: Path, level_id: str | None) -> dict[str, tuple[str, int]]:
    result = DxfPageController(project).cached_result(level_id)
    assert result is not None
    return {
        name: (status.state, status.entity_count)
        for name, status in result.statuses.items()
    }


@pytest.mark.parametrize("kind", ["outdoor", "indoor"])
def test_classified_ply_source_matches_las(tmp_path: Path, kind: str) -> None:
    ply_project, ply = _make_ply_project(tmp_path, f"Ply_{kind}", kind)
    las_project, las = _export_las_project(tmp_path, f"Las_{kind}", ply, kind)
    assert not (ply_project / "products" / "classified" / "classified.las").exists()

    las_info = read_las_info(las)
    ply_info = read_las_info(ply)
    assert ply_info.point_count == las_info.point_count
    assert ply_info.class_histogram == las_info.class_histogram
    assert ply_info.mode == las_info.mode == kind
    assert ply_info.profile is not None and las_info.profile is not None
    assert (
        ply_info.profile.profile_name == las_info.profile.profile_name == f"sam3_{kind}"
    )
    assert ply_info.has_rgb
    np.testing.assert_allclose(ply_info.bounds_min, las_info.bounds_min, atol=2e-3)
    np.testing.assert_allclose(ply_info.bounds_max, las_info.bounds_max, atol=2e-3)
    np.testing.assert_allclose(ply_info.frame.origin, las_info.frame.origin)
    np.testing.assert_allclose(read_las_header_origin(ply), read_las_header_origin(las))

    las_chunk = next(iter_source_chunks(las, 10_000_000))
    ply_chunk = next(iter_source_chunks(ply, 10_000_000))
    np.testing.assert_allclose(
        np.column_stack((ply_chunk.x, ply_chunk.y, ply_chunk.z)),
        np.column_stack((las_chunk.x, las_chunk.y, las_chunk.z)),
        atol=2e-3,
    )
    np.testing.assert_array_equal(
        np.asarray(ply_chunk.classification), np.asarray(las_chunk.classification)
    )
    np.testing.assert_array_equal(
        np.asarray(ply_chunk.red), np.asarray(las_chunk.red) // 257 * 257
    )

    controller = DxfPageController(ply_project)
    assert controller.las_path == ply.resolve()
    assert controller.source_is_ply and "PLY" in controller.source_label
    assert (
        not controller.profile_required
        and controller.profile == f"sam3_{kind}"
        and controller.mode == kind
    )

    if kind == "indoor":
        las_levels = _prepare_indoor(las_project, las)
        ply_levels = _prepare_indoor(ply_project, ply)
        assert len(ply_levels) == len(las_levels) == 2
        _generate(las_project, las, las_levels, kind)
        _generate(ply_project, ply, ply_levels, kind)
        pairs = list(zip(las_levels, ply_levels))
    else:
        _generate(las_project, las, [None], kind)
        _generate(ply_project, ply, [None], kind)
        pairs = [(None, None)]
    for las_level, ply_level in pairs:
        las_layers = _layer_summary(las_project, las_level)
        ply_layers = _layer_summary(ply_project, ply_level)
        assert ply_layers == las_layers
        assert any(count > 0 for _state, count in ply_layers.values())
    assert not DxfPageController(ply_project).is_stale(pairs[0][1])

    target = pairs[0][1]
    jobs.run_export(
        ply_project, ply, target, _no_progress, CancelToken(), _LOGGER, mode=kind
    )
    manifest = DxfPageController(ply_project).last_export()
    assert manifest is not None and manifest["audit"] == "passed" and manifest["files"]
    assert not (ply_project / "products" / "classified" / "classified.las").exists(), (
        "no LAS export may be needed"
    )


def test_project_point_source_prefers_newer_las(tmp_path: Path) -> None:
    project, ply = _make_ply_project(tmp_path, "Choice", "outdoor")
    assert controller_module.project_point_source(project) == ply
    las = write_outdoor_scene(project / "products" / "classified" / "classified.las")
    ply_time = ply.stat().st_mtime_ns
    os.utime(las, ns=(ply_time + 5_000_000_000, ply_time + 5_000_000_000))
    assert controller_module.project_point_source(project) == las
    assert DxfPageController(project).source_label.startswith("classified LAS")
    os.utime(las, ns=(ply_time - 5_000_000_000, ply_time - 5_000_000_000))
    assert controller_module.project_point_source(project) == ply
    assert DxfPageController(project).source_is_ply


def test_classified_ply_maps_sentinel_and_unknown_like_las_export(
    tmp_path: Path,
) -> None:
    project = (tmp_path / "Codes").resolve()
    ply = project / "products" / "classified" / "classified.ply"
    ply.parent.mkdir(parents=True)
    xyz = np.column_stack(
        (
            np.linspace(0.13, 4.71, 4),
            np.linspace(0.27, 2.93, 4),
            np.linspace(0.011, 0.093, 4),
        )
    )
    write_classified_ply(
        ply,
        xyz,
        np.full((4, 3), 120, dtype=np.uint8),
        np.array([255, 0, 1, 2], dtype=np.uint8),
    )
    document = {
        "project": {"name": "Codes"},
        "settings": {"classification": {"class_set": "outdoor", "engine": "sam3"}},
        "workflow": {},
    }
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump(document), encoding="utf-8"
    )
    source = classified_ply_source(ply)
    codes = source.profile.codes_for_scalar_classes()
    chunk = next(iter_source_chunks(ply, 100))
    assert np.asarray(chunk.classification).tolist() == [
        0,
        1,
        int(codes[1]),
        int(codes[2]),
    ]
    np.testing.assert_allclose(
        np.column_stack((chunk.x, chunk.y, chunk.z)), xyz, atol=1e-6
    )


@pytest.mark.anyio
async def test_dxf_page_with_only_classified_ply_uses_it_directly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    heavy_calls: list[str],
) -> None:
    project, _ply = _make_ply_project(tmp_path, "PlyOnly", "outdoor")
    assert controller_module.dxf_unavailable_reason(project) is None
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("Preparation")
        await user.should_see(
            "classified point cloud (PLY, read directly)", marker="point-source"
        )
        await user.should_not_see(marker="profile-required")
        await user.should_not_see("Export LAS")
        await user.should_not_see("No classified point cloud found")
    assert heavy_calls == []
    assert not (project / "products" / "classified" / "classified.las").exists()
    _no_error_logs(caplog)


# --------------------------------------------------------------------------- 7. GUI smoke


@pytest.mark.anyio
async def test_simple_outdoor_compute_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    heavy_calls: list[str],
) -> None:
    project, _las = _make_project(tmp_path, "SimpleOutdoor", "outdoor")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("Compute everything", marker="run-all")
        await user.should_see("Advanced", marker="advanced")
        assert not bool(_element(user, "advanced").value)
        for marker in ("ortho-build", "segment-build", "clean-plan-build", "export"):
            await user.should_see(marker=marker)
    assert heavy_calls == []
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_simple_indoor_requires_storey_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project, _las = _make_project(tmp_path, "SimpleIndoor", "indoor")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("Detect storeys", marker="prepare-levels")
        await user.should_not_see(marker="run-all")
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_simple_indoor_storey_picker_starts_selected_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project, las = _make_project(tmp_path, "Picker", "indoor")
    level_ids = _prepare_indoor(project, las)
    calls: list[tuple[str, str | None]] = []

    def start_job(
        self: DxfPageController,
        action: str,
        level_id: str | None = None,
        **_kwargs: object,
    ) -> None:
        calls.append((action, level_id))

    monkeypatch.setattr(DxfPageController, "start_job", start_job)
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="storey-picker")
        assert not _element(user, "run-all").enabled
        _set(user, "storey-picker", level_ids[0])
        assert _element(user, "run-all").enabled
        user.find(marker="run-all").click()
    assert calls == [("run_all", level_ids[0])]
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_simple_indoor_single_storey_is_preselected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project, las = _make_project(tmp_path, "SingleStorey", "indoor")
    level_ids = _prepare_indoor(project, las)
    DxfPageController(project).delete_level(level_ids[1])
    async with _dxf_user(project, monkeypatch) as user:
        assert _element(user, "storey-picker").value == level_ids[0]
        assert _element(user, "run-all").enabled
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_indoor_result_defaults_to_cached_storey_and_follows_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project, _las = _make_project(tmp_path, "Storeys", "indoor")
    controller = DxfPageController(project)
    missing = controller.add_level(-3.0, -0.5, "Basement")["id"]
    first = controller.add_level(0.0, 2.5, "Lower")["id"]
    second = controller.add_level(3.0, 5.5, "Upper")["id"]
    for level in (first, second):
        result = DxfPlanResult(
            project.name,
            controller.level_label(level),
            "indoor",
            "sam3_indoor",
            1.0,
            Frame(np.zeros(3)),
            "fp",
            {},
            {},
            {},
            BackgroundImage(None, None, (0.0, 0.0, 10.0, 10.0)),
            variant="ortho",
        )
        save_cached_result(result, controller.plan_cache_dir(level, "ortho"))

    async with _dxf_user(project, monkeypatch) as user:
        assert _element(user, "storey-picker").value is None
        assert not _element(user, "run-all").enabled
        canvas = _element(user, "result-canvas")
        assert canvas.props["payload-url"] == dxf_page.payload_url(
            controller, first, "ortho"
        )
        _set(user, "storey-picker", second)
        await user.should_see(marker="result-level", content="Upper")
        canvas = _element(user, "result-canvas")
        assert canvas.props["payload-url"] == dxf_page.payload_url(
            controller, second, "ortho"
        )
        _set(user, "storey-picker", missing)
        await user.should_see(marker="result-placeholder")
        await user.should_not_see(marker="result-canvas")
    _no_error_logs(caplog)


def test_indoor_download_matches_exact_storey(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, _las = _make_project(tmp_path, "Building1", "indoor")
    controller = DxfPageController(project)
    first = controller.add_level(0.0, 2.5, "1")["id"]
    controller.add_level(3.0, 5.5, "2")
    folder = project / "products" / "dxf" / "export"
    folder.mkdir(parents=True)
    for name in ("1", "2"):
        (folder / f"Building1_{name}_clean.dxf").write_bytes(name.encode())
    downloads: list[bytes] = []
    monkeypatch.setattr(ui, "download", lambda data, **kwargs: downloads.append(data))
    dxf_page.DxfPage(controller).download_dxf(first)
    assert downloads == [b"1"]


@pytest.mark.anyio
@pytest.mark.parametrize("with_clean_plan", [True, False])
async def test_result_card_uses_cached_clean_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    with_clean_plan: bool,
) -> None:
    project, las = _make_project(tmp_path, "Result", "outdoor")
    if with_clean_plan:
        _generate(project, las, [None], "outdoor")
        pointcloud = DxfPageController(project).cached_result(None)
        assert pointcloud is not None
        save_cached_result(
            replace(pointcloud, variant="ortho"), clean_plan_cache_dir(project, None)
        )
    async with _dxf_user(project, monkeypatch) as user:
        if with_clean_plan:
            await user.should_see(marker="review-canvas")
        else:
            await user.should_see(
                "Press Compute everything to create the plan.",
                marker="result-placeholder",
            )
    _no_error_logs(caplog)


def _result_project(tmp_path: Path, name: str) -> Path:
    project, las = _make_project(tmp_path, name, "outdoor")
    _generate(project, las, [None], "outdoor")
    pointcloud = DxfPageController(project).cached_result(None)
    assert pointcloud is not None
    save_cached_result(
        replace(pointcloud, variant="ortho"), clean_plan_cache_dir(project, None)
    )
    return project


@pytest.mark.anyio
async def test_result_fullscreen_toggle_switches_wrapper_class(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "ResultFullscreen")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="result-canvas")
        button = _element(user, "result-fullscreen")
        row = button.parent_slot.parent.parent_slot.parent
        assert row is not None and "sam-result-fullscreen" not in row.classes
        assert button.props["icon"] == "fullscreen"
        user.find(marker="result-fullscreen").click()
        assert "sam-result-fullscreen" in row.classes
        assert button.props["icon"] == "fullscreen_exit"
        user.find(marker="result-fullscreen").click()
        assert "sam-result-fullscreen" not in row.classes
        assert button.props["icon"] == "fullscreen"
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_result_slider_controls_orthophoto_opacity_not_dxf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "ResultOpacity")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="result-canvas")
        canvas = _element(user, "result-canvas")
        assert canvas.props["image-opacity"] == pytest.approx(1.0)
        _set(user, "result-image-opacity", 40)
        assert canvas.props["image-opacity"] == pytest.approx(0.4)
        assert canvas.props["dxf-opacity"] == pytest.approx(1.0)
        _set(user, "result-background", "classes")
        assert canvas.props["image-opacity"] == pytest.approx(0.4)
        assert canvas.props["dxf-opacity"] == pytest.approx(1.0)
        assert _element(user, "result-image-opacity").enabled
        _set(user, "result-background", "none")
        assert not _element(user, "result-image-opacity").enabled
        assert canvas.props["dxf-opacity"] == pytest.approx(1.0)
    stored = json.loads(
        (project / "products" / "dxf" / "state.json").read_text(encoding="utf-8")
    )
    assert stored["view"]["result_image_opacity"] == pytest.approx(0.4)
    assert stored["view"].get("dxf_opacity", 1.0) == pytest.approx(1.0)
    _no_error_logs(caplog)


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["indoor", "outdoor"])
async def test_dxf_page_renders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
) -> None:
    project, las = _make_project(tmp_path, f"Smoke_{kind}", kind)
    if kind == "indoor":
        _generate(project, las, _prepare_indoor(project, las)[:1], "indoor")
    else:
        _generate(project, las, [None], "outdoor")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("DXF plan")
        await user.should_see("Preparation")
        await user.should_see(marker="review-canvas")
        if kind == "indoor":
            await user.should_see("Side view and levels")
            await user.should_see("Align to gravity")
        else:
            await user.should_not_see("Side view and levels")
            await user.should_see("Site plan")
        canvas = _element(user, "review-canvas")
        assert canvas.props["payload-url"].startswith("/api/dxf/payload/")
        assert canvas.props["image-opacity"] == pytest.approx(1.0) and canvas.props[
            "dxf-opacity"
        ] == pytest.approx(1.0)
    _no_error_logs(caplog)


def test_review_http_routes_serve_cache_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.app import application

    project, las = _make_project(tmp_path, "Routes", "outdoor")
    monkeypatch.setattr(app_state, "active_project_directory", project)
    assert application.dxf_review_payload("site").status_code == 404
    assert application.dxf_review_payload("..").status_code == 400
    assert application.dxf_review_background("site", "rgb").status_code == 404
    _generate(project, las, [None], "outdoor")
    payload = json.loads(application.dxf_review_payload("site").body)
    assert (
        "S-GRND" in payload["layers"] and payload["layers"]["S-GRND"]["cell_size"] > 0
    )
    image = application.dxf_review_background("site", "rgb")
    assert (
        Path(image.path) == project / "products" / "dxf" / "site" / "background_rgb.png"
    )
    assert application.dxf_review_background("site", "depth").status_code == 400


# --------------------------------------------------------------------------- 8. end to end without GUI


def test_end_to_end_indoor_and_outdoor_exports(tmp_path: Path) -> None:
    project, las = _make_project(tmp_path, "Musterhaus", "indoor")
    level_ids = _prepare_indoor(project, las)
    controller = DxfPageController(project)
    assert controller.mode == "indoor" and controller.alignment is not None
    assert [level["name"] for level in controller.available_levels()] == ["1", "2"]
    _generate(project, las, level_ids, "indoor")
    controller = DxfPageController(project)
    assert controller.all_exports_enabled()
    jobs.run_export(
        project, las, None, _no_progress, CancelToken(), _LOGGER, mode="indoor"
    )
    export = project / "products" / "dxf" / "export"
    for name in ("Musterhaus_1.dxf", "Musterhaus_2.dxf"):
        document = ezdxf.readfile(export / name)
        assert not document.audit().has_errors
        assert len(document.modelspace()) > 1
    manifest = controller.last_export()
    assert (
        manifest is not None
        and manifest["audit"] == "passed"
        and len(manifest["files"]) == 2
    )

    site, site_las = _make_project(tmp_path, "Platz", "outdoor")
    _generate(site, site_las, [None], "outdoor")
    jobs.run_export(
        site, site_las, None, _no_progress, CancelToken(), _LOGGER, mode="outdoor"
    )
    document = ezdxf.readfile(site / "products" / "dxf" / "export" / "Platz_site.dxf")
    assert not document.audit().has_errors


def test_two_point_scale_uses_unscaled_distance_and_rescales_levels(
    tmp_path: Path,
) -> None:
    project, _las = _make_project(tmp_path, "Scale", "indoor")
    controller = DxfPageController(project)
    controller.add_level(2.0, 4.0)
    controller.set_scale_factor(2.0)
    assert controller.available_levels()[0]["floor_z"] == pytest.approx(4.0)
    factor = controller.measure_scale([0.0, 0.0], [4.0, 0.0], 3.0)
    assert factor == pytest.approx(1.5)
    assert controller.available_levels()[0]["floor_z"] == pytest.approx(3.0)
    assert controller.available_levels()[0]["ceiling_z"] == pytest.approx(6.0)


# --------------------------------------------------------------------------- IFC viewer card (WP4)


def _tiny_glb(guid: str = "guid-1", ifc_class: str = "IfcWall") -> bytes:
    """A valid glTF 2.0 binary with one triangle mesh node named after its GlobalId, with ifc_class extras."""
    import struct

    positions = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {
                "name": guid,
                "mesh": 0,
                "extras": {"ifc_class": ifc_class, "name": "Wall A"},
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            }
        ],
        "bufferViews": [{"buffer": 0, "byteLength": len(positions)}],
        "buffers": [{"byteLength": len(positions)}],
    }
    raw = json.dumps(document).encode("utf-8")
    raw += b" " * (-len(raw) % 4)
    total = 12 + 8 + len(raw) + 8 + len(positions)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(raw), b"JSON")
        + raw
        + struct.pack("<I4s", len(positions), b"BIN\x00")
        + positions
    )


def _write_bim(project: Path, key: str = "site") -> Path:
    folder = project / "products" / "bim" / key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.glb").write_bytes(_tiny_glb())
    (folder / f"{project.name}_{key}.ifc").write_text(
        "ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8"
    )
    (folder / "props.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ifc_file": f"{project.name}_{key}.ifc",
                "classes": {"IfcWall": 2, "IfcSpace": 1},
                "elements": {
                    "guid-1": {
                        "ifc_class": "IfcWall",
                        "name": "Wall A",
                        "predefined_type": "SOLIDWALL",
                        "storey": "1",
                        "psets": {"Pset_WallCommon": {"IsExternal": True}},
                    },
                    "guid-2": {
                        "ifc_class": "IfcWall",
                        "name": "Wall B",
                        "predefined_type": "SOLIDWALL",
                        "storey": "1",
                        "psets": {},
                    },
                    "guid-3": {
                        "ifc_class": "IfcSpace",
                        "name": "Room",
                        "predefined_type": "INTERNAL",
                        "storey": "1",
                        "psets": {},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (folder / "qa.json").write_text(
        json.dumps({"ids_failures": 2, "elements": 3, "summary": {}}), encoding="utf-8"
    )
    import hashlib

    plan_model = project / "products" / "dxf" / key / "ortho" / "plan_model.json"
    plan_model.parent.mkdir(parents=True, exist_ok=True)
    plan_model.write_text("{}", encoding="utf-8")
    (folder / "export.json").write_text(
        json.dumps(
            {
                "ifc": f"{project.name}_{key}.ifc",
                "glb": "model.glb",
                "props": "props.json",
                "plan_model_sha256": hashlib.sha256(b"{}").hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    return folder


def _emit(element: Any, event_type: str, args: Any) -> None:
    """Deliver a browser event (as the Vue component would) to the Python listeners of an element."""
    listeners = [
        listener
        for listener in element._event_listeners.values()
        if listener.type == event_type
    ]
    assert listeners, f"no {event_type} listener registered"
    for listener in listeners:
        element._handle_event({"listener_id": listener.id, "args": args})


def test_tiny_glb_fixture_is_valid_glb() -> None:
    import struct

    data = _tiny_glb()
    magic, version, length = struct.unpack_from("<4sII", data)
    assert (magic, version, length) == (b"glTF", 2, len(data))
    json_length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + json_length])
    assert (
        document["nodes"][0]["name"] == "guid-1"
        and document["nodes"][0]["extras"]["ifc_class"] == "IfcWall"
    )


@pytest.mark.anyio
async def test_nav_label_is_dxf_ifc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project = _result_project(tmp_path, "IfcNav")
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("DXF/IFC", marker="nav-dxf")
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_ifc_card_shows_empty_state_and_disabled_download_without_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "IfcEmpty")
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see("IFC model")
        await user.should_see("No IFC yet", marker="ifc-empty")
        await user.should_not_see(marker="ifc-viewer")
        assert not _element(user, "download-ifc").enabled
        await user.should_see("IFC export: missing")
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_ifc_card_with_files_lists_classes_and_toggles_hidden_classes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "IfcFiles")
    _write_bim(project)
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see(
            marker="ifc-viewer"
        )  # the IFC model loads in a worker thread
        viewer = _element(user, "ifc-viewer")
        assert viewer.props["src"].startswith("/api/bim/site/model.glb?v=")
        assert viewer.props["class-by-node"] == {
            "guid-1": "walls",
            "guid-2": "walls",
            "guid-3": "spaces",
        }
        assert viewer.props["hidden-classes"] == [
            "spaces"
        ]  # spaces are hidden by default
        assert _element(user, "ifc-class-walls").value is True
        assert _element(user, "ifc-class-spaces").value is False
        await user.should_not_see(
            marker="ifc-class-doors"
        )  # only categories present in props.json
        await user.should_see("IDS: 2 failures", marker="ifc-qa")
        assert _element(user, "download-ifc").enabled
        await user.should_see("IFC export: up to date")
        _set(user, "ifc-class-walls", False)
        assert viewer.props["hidden-classes"] == ["spaces", "walls"]
        _set(user, "ifc-class-spaces", True)
        assert viewer.props["hidden-classes"] == ["walls"]
        user.find(marker="ifc-all").click()
        assert viewer.props["hidden-classes"] == []
        assert _element(user, "ifc-class-walls").value is True
        user.find(marker="ifc-none").click()
        assert viewer.props["hidden-classes"] == ["spaces", "walls"]
        assert _element(user, "ifc-class-walls").value is False
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_ifc_section_slider_and_pick_shows_properties(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "IfcSection")
    _write_bim(project)
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see(
            marker="ifc-viewer"
        )  # the IFC model loads in a worker thread
        viewer = _element(user, "ifc-viewer")
        assert viewer.props["clip-height"] is None
        _set(user, "ifc-section", 2.0)
        assert viewer.props["clip-height"] is None  # section switch is off
        _set(user, "ifc-section-on", True)
        assert viewer.props["clip-height"] == pytest.approx(2.0)
        _set(user, "ifc-section", 1.5)
        assert viewer.props["clip-height"] == pytest.approx(1.5)
        _set(user, "ifc-section-on", False)
        assert viewer.props["clip-height"] is None
        await user.should_see("Click an element in the model.")
        with user:
            _emit(viewer, "pick", {"global_id": "guid-1", "ifc_class": "IfcWall"})
        await user.should_see("Wall A")
        await user.should_see("Pset_WallCommon")
        await user.should_see("IsExternal")
        await user.should_see("SOLIDWALL")
        with user:
            _emit(viewer, "pick", {"global_id": None, "ifc_class": ""})
        await user.should_see("Click an element in the model.")
        with user:
            _emit(
                viewer,
                "ready",
                {
                    "elements": 3,
                    "min_height": 0.0,
                    "max_height": 2.6,
                    "up_converted": False,
                },
            )
        slider = _element(user, "ifc-section")
        assert float(slider.props["max"]) == pytest.approx(2.6) and float(
            slider.props["min"]
        ) == pytest.approx(0.0)
    _no_error_logs(caplog)


def _bim_route_response(
    project: Path, monkeypatch: pytest.MonkeyPatch, route: Any, key: str
) -> Any:
    monkeypatch.setattr(app_state, "active_project_directory", project)
    return route(key)


def test_bim_api_routes_404_when_missing_and_200_with_media_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.app import application

    project = (tmp_path / "BimApi").resolve()
    project.mkdir()
    for route in (application.bim_model, application.bim_props, application.bim_ifc):
        assert (
            _bim_route_response(project, monkeypatch, route, "site").status_code == 404
        )
    _write_bim(project)
    model = _bim_route_response(project, monkeypatch, application.bim_model, "site")
    assert model.status_code == 200 and model.media_type == "model/gltf-binary"
    assert model.headers["cache-control"] == "no-cache"
    assert Path(model.path).read_bytes() == _tiny_glb()
    props_response = _bim_route_response(
        project, monkeypatch, application.bim_props, "site"
    )
    assert (
        props_response.status_code == 200
        and props_response.media_type == "application/json"
    )
    ifc_response = _bim_route_response(
        project, monkeypatch, application.bim_ifc, "site"
    )
    assert (
        ifc_response.status_code == 200
        and Path(ifc_response.path).name == "BimApi_site.ifc"
    )
    assert (
        "attachment" in ifc_response.headers["content-disposition"]
        and "BimApi_site.ifc" in ifc_response.headers["content-disposition"]
    )
    assert (
        _bim_route_response(
            project, monkeypatch, application.bim_model, "7"
        ).status_code
        == 404
    )
    assert (
        _bim_route_response(
            project, monkeypatch, application.bim_model, ".."
        ).status_code
        == 400
    )
    monkeypatch.setattr(app_state, "active_project_directory", None)
    assert application.bim_model("site").status_code == 404


def _write_opening_props(folder: Path) -> None:
    """props.json with a window (sill/head via bbox, mullions, glazed), a ceiling and internal Raumlot psets."""
    elements = {
        "guid-w": {
            "ifc_class": "IfcWindow",
            "name": "Window O002",
            "predefined_type": "WINDOW",
            "storey": "1",
            "psets": {
                "Lining": {"LiningDepth": 0.06},
                "Panel 1": {"PanelPosition": "LEFT"},
                "Panel 2": {"PanelPosition": "RIGHT"},
                "Pset_WindowCommon": {"Reference": "O002", "IsExternal": True},
                "Qto_WindowBaseQuantities": {"Width": 1.9, "Height": 1.52},
                "Raumlot_User": {
                    "PlanOpeningId": "O002",
                    "MullionCount": 1.0,
                    "Glazed": True,
                },
                "Raumlot_Location": {
                    "StoreyElevation": 2.0,
                    "BBoxMinZ": 2.9,
                    "BBoxMaxZ": 4.42,
                },
            },
        },
        "guid-c": {
            "ifc_class": "IfcCovering",
            "name": "Ceiling Living",
            "predefined_type": "CEILING",
            "storey": "1",
            "psets": {},
        },
        "guid-1": {
            "ifc_class": "IfcWall",
            "name": "Wall A",
            "predefined_type": "SOLIDWALL",
            "storey": "1",
            "psets": {},
        },
    }
    (folder / "props.json").write_text(
        json.dumps({"schema_version": 1, "ifc_file": "x.ifc", "elements": elements}),
        encoding="utf-8",
    )


@pytest.mark.anyio
async def test_ifc_panel_ceilings_hidden_slider_greyed_window_details_and_show_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "IfcPolish")
    _write_opening_props(_write_bim(project))
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see(
            marker="ifc-viewer"
        )  # the IFC model loads in a worker thread
        viewer = _element(user, "ifc-viewer")
        assert viewer.props["hidden-classes"] == [
            "ceilings"
        ]  # ceilings hidden by default
        assert _element(user, "ifc-class-ceilings").value is False
        # section slider is greyed out until the switch is on
        slider = _element(user, "ifc-section")
        assert slider.props.get("disable") is True
        _set(user, "ifc-section-on", True)
        assert not slider.props.get("disable")
        _set(user, "ifc-section", 1.2000000000000002)
        assert slider.props.get("label-value") == "1.20 m"
        _set(user, "ifc-section-on", False)
        assert slider.props.get("disable") is True
        assert (
            "max-height" in _element(user, "ifc-props")._style
        )  # the property panel scrolls
        with user:
            _emit(viewer, "pick", {"global_id": "guid-w", "ifc_class": "IfcWindow"})
        await user.should_see("Sill height (BRH)")
        await user.should_see("0.90 m")  # 2.9 - 2.0
        await user.should_see("Head height (STH)")
        await user.should_see("2.42 m")  # 4.42 - 2.0
        await user.should_see("Mullions")
        await user.should_see("Glazed")
        await user.should_see("Pset_WindowCommon")
        await user.should_see("Qto_WindowBaseQuantities")
        await user.should_not_see("Raumlot_Location")
        await user.should_not_see("Lining")
        _set(user, "ifc-props-all", True)
        await user.should_see("Raumlot_Location")
        await user.should_see("Lining")
    _no_error_logs(caplog)


def test_stage_text_english_matches_job_wording() -> None:
    from samcloud.app.pages import dxf as dxf_page

    stage = "Step 4/7: Refine openings – starting"
    assert dxf_page._stage_label(stage) == stage
    assert dxf_page._action_label("refine_openings") == "Refine openings"


def test_stage_text_is_translated_for_workflow_steps(german_ui: None) -> None:
    from samcloud.app.pages import dxf as dxf_page

    stage = "Step 4/7: Refine openings – starting"
    assert dxf_page._stage_label(stage) == "Schritt 4/7: Öffnungen verfeinern – startet"
    assert (
        dxf_page._stage_label("Step 7/7: Export IFC – skipped (up to date)")
        == "Schritt 7/7: IFC exportieren – übersprungen (aktuell)"
    )
    assert (
        dxf_page._stage_label("Segmenting tiles 3/9") == "Segmenting tiles 3/9"
    )  # unknown stages unchanged
    assert dxf_page._action_label("refine_openings") == "Öffnungen verfeinern"


def test_refine_openings_inner_stages_are_translated(german_ui: None) -> None:
    from samcloud.app.pages import dxf as dxf_page

    assert (
        dxf_page._stage_label("Scoring photographs 3/10")
        == "Fotos werden bewertet 3/10"
    )
    assert (
        dxf_page._stage_label("Step 4/7: Refine openings – Voting photographs 2/8")
        == "Schritt 4/7: Öffnungen verfeinern – Fotos stimmen ab 2/8"
    )
    assert (
        dxf_page._stage_label("Refined 9 openings (photo)")
        == "9 Öffnungen verfeinert (photo)"
    )
    assert (
        dxf_page._stage_label("Detecting windows and doors")
        == "Fenster und Türen werden erkannt"
    )
    assert (
        dxf_page._stage_label("Reading points 12.5 M")
        == "Punkte werden gelesen: 12.5 Mio."
    )


def test_refine_openings_inner_stages_stay_english_in_english_ui() -> None:
    from samcloud.app.pages import dxf as dxf_page

    for stage in (
        "Selecting photographs",
        "Scoring photographs 3/10",
        "Refined 9 openings (photo)",
        "Plan already contains the refined openings",
    ):
        assert dxf_page._stage_label(stage) == stage


@pytest.mark.anyio
async def test_checklist_has_refine_openings_row_for_indoor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project, las = _make_project(tmp_path, "IfcChecklist", "indoor")
    level_ids = _prepare_indoor(project, las)
    DxfPageController(project).delete_level(level_ids[1])
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see("Refine openings: missing")
        await user.should_see("IFC export: missing")
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_ifc_card_storey_panel_hides_whole_storeys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "IfcStoreys")
    folder = _write_bim(project)
    props = json.loads((folder / "props.json").read_text(encoding="utf-8"))
    props["elements"]["guid-1"]["psets"]["Raumlot_Location"] = {"StoreyElevation": 0.0}
    props["elements"]["guid-2"].update(
        storey="2", psets={"Raumlot_Location": {"StoreyElevation": 2.8}}
    )
    (folder / "props.json").write_text(json.dumps(props), encoding="utf-8")
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see(
            marker="ifc-viewer"
        )  # the IFC model loads in a worker thread
        viewer = _element(user, "ifc-viewer")
        assert viewer.props["storey-by-node"] == {
            "guid-1": "1",
            "guid-2": "2",
            "guid-3": "1",
        }
        assert viewer.props["hidden-storeys"] == []
        assert (
            _element(user, "ifc-storey-1").value is True
            and _element(user, "ifc-storey-2").value is True
        )
        _set(user, "ifc-storey-2", False)
        assert viewer.props["hidden-storeys"] == ["2"]
        assert viewer.props["hidden-classes"] == ["spaces"]  # category filter untouched
        user.find(marker="ifc-storeys-none").click()
        assert viewer.props["hidden-storeys"] == ["1", "2"]
        assert _element(user, "ifc-storey-1").value is False
        user.find(marker="ifc-storeys-all").click()
        assert viewer.props["hidden-storeys"] == []
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_ifc_card_single_storey_has_no_storey_panel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = _result_project(tmp_path, "IfcOneStorey")
    _write_bim(project)
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see(marker="ifc-viewer")
        await user.should_not_see(marker="ifc-storeys-all")
    _no_error_logs(caplog)
