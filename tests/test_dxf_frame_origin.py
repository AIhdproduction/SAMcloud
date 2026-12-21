# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The DXF local frame keeps the origin its stored alignment and storey heights were measured in.

A re-processed cloud with one stray point a metre below the floor rounds its bounding-box minimum to the next metre;
the stored floor / ceiling heights must still match the cloud afterwards.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import laspy
import numpy as np

from dxf_synthetic import _write_las, write_indoor_building
from samcloud.dxf import jobs
from samcloud.dxf.cancel import CancelToken
from samcloud.dxf.las_source import Frame, read_las_info
from samcloud.dxf.state import FRAME_ORIGIN_MAX_SHIFT_M, DxfProjectState, load_state, plan_settings_for, resolve_frame_origin, save_state


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / "products" / "dxf").mkdir(parents=True)
    return project


def _write_preview(project: Path, origin: tuple[float, float, float]) -> None:
    np.savez_compressed(project / "products" / "dxf" / "preview.npz", xyz=np.zeros((1, 3)), cls=np.zeros(1, np.uint8), voxel_size=np.array(0.05), origin=np.asarray(origin, float), scale_factor=np.float64(1.0))


def test_state_round_trip_keeps_frame_origin_and_reads_legacy_states() -> None:
    state = DxfProjectState(frame_origin=[-7.0, -9.0, 0.0])
    data = state.to_dict()
    assert data["frame_origin"] == [-7.0, -9.0, 0.0]
    assert DxfProjectState.from_dict(json.loads(json.dumps(data))).frame_origin == [-7.0, -9.0, 0.0]
    assert "frame_origin" not in DxfProjectState().to_dict()
    assert DxfProjectState.from_dict({}).frame_origin is None
    assert DxfProjectState.from_dict({"frame_origin": [1.0, "x", 2.0]}).frame_origin is None
    assert DxfProjectState.from_dict({"frame_origin": [1.0, 2.0]}).frame_origin is None


def test_resolve_prefers_pinned_then_preview_then_fresh(tmp_path: Path) -> None:
    project = _project(tmp_path)
    fresh = np.array([-7.0, -9.0, -1.0])
    # No stored analysis and no pin: the fresh origin (old behaviour).
    assert np.allclose(resolve_frame_origin(DxfProjectState(), project, fresh), fresh)
    # Levels measured on a preview: the preview frame wins.
    _write_preview(project, (-7.0, -9.0, 0.0))
    with_levels = DxfProjectState(levels=[{"id": "level_1", "name": "1", "floor_z": -0.02, "ceiling_z": 2.47, "checked": True}])
    assert np.allclose(resolve_frame_origin(with_levels, project, fresh), [-7.0, -9.0, 0.0])
    # A preview alone (nothing measured in it yet) does not pin anything.
    assert np.allclose(resolve_frame_origin(DxfProjectState(), project, fresh), fresh)
    # The pinned origin wins over the preview.
    pinned = DxfProjectState(levels=with_levels.levels, frame_origin=[-6.0, -9.0, 0.0])
    assert np.allclose(resolve_frame_origin(pinned, project, fresh), [-6.0, -9.0, 0.0])
    # A cloud moved far away (georeferenced afterwards) gets its fresh origin back.
    moved = fresh + np.array([2 * FRAME_ORIGIN_MAX_SHIFT_M, 0.0, 0.0])
    assert np.allclose(resolve_frame_origin(pinned, project, moved), moved)


def test_plan_settings_keep_pinned_origin_for_a_moved_minimum(tmp_path: Path) -> None:
    project = _project(tmp_path)
    state = DxfProjectState(frame_origin=[-7.0, -9.0, 0.0], alignment={"rotation": np.eye(3).tolist()})
    settings = plan_settings_for(state, None, base_frame=Frame(np.array([-7.0, -9.0, -1.0])), project_directory=project)
    assert np.allclose(settings.frame.origin, [-7.0, -9.0, 0.0])
    # Without a pin, preview or levels nothing changes.
    plain = plan_settings_for(DxfProjectState(), None, base_frame=Frame(np.array([-7.0, -9.0, -1.0])), project_directory=project)
    assert np.allclose(plain.frame.origin, [-7.0, -9.0, -1.0])


def _with_stray_points(source: Path, destination: Path, depth_below_floor: float, count: int, seed: int) -> Path:
    cloud = laspy.read(source)
    xyz = np.column_stack((cloud.x, cloud.y, cloud.z)).astype(np.float64)
    classes = np.asarray(cloud.classification, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    floor = float(np.min(xyz[classes == 102, 2]))  # lowest storey of the two-storey fixture
    stray = np.column_stack((rng.uniform(2.0, 2.4, count) + xyz[:, 0].min(), rng.uniform(2.0, 2.3, count) + xyz[:, 1].min(), floor - depth_below_floor + rng.normal(0.0, 0.03, count)))
    return _write_las(destination, np.vstack((xyz, stray)), np.concatenate((classes, np.full(count, 119, np.uint8))), "indoor")


def _lowest_floor(xyz: np.ndarray, classes: np.ndarray) -> np.ndarray:
    floor = xyz[classes == 102]
    return floor[floor[:, 2] < floor[:, 2].min() + 0.3]


def test_stored_levels_still_fit_after_a_stray_point_moves_the_bounds(tmp_path: Path) -> None:
    project = _project(tmp_path)
    # Floor at z ~ 0.31 (noise 5 mm): the rounded minimum is 0.
    first = write_indoor_building(tmp_path / "first.las", origin_offset=(3.37, -2.71, 0.31), seed=7)
    logger = logging.getLogger("test-frame-origin")
    cancel = CancelToken()
    jobs.run_preview(project, first, lambda *_: None, cancel, logger)
    jobs.run_align(project, first, lambda *_: None, cancel, logger)
    jobs.run_levels(project, first, lambda *_: None, cancel, logger)
    state = load_state(project)
    assert state.frame_origin is not None and state.frame_origin[2] == 0.0
    level_dict = min(state.levels, key=lambda item: item["floor_z"])
    level = jobs._level_from_dict(level_dict)
    assert abs(level.floor_z - 0.31) < 0.05

    # Re-processed cloud: a few phantom points ~0.95 m below the floor round the minimum to -1.
    second = _with_stray_points(first, tmp_path / "second.las", 0.95, 40, seed=11)
    info = read_las_info(second)
    assert info.frame.origin[2] == -1.0
    cloud = laspy.read(second)
    xyz = np.column_stack((cloud.x, cloud.y, cloud.z)).astype(np.float64)
    floor_points = _lowest_floor(xyz, np.asarray(cloud.classification))

    frame = plan_settings_for(state, level, base_frame=info.frame, project_directory=project).frame
    assert abs(float(np.median(frame.to_local(floor_points)[:, 2])) - level.floor_z) < 0.03
    # The old behaviour (origin re-derived from the moved minimum) is off by about a metre.
    legacy = Frame(info.frame.origin, frame.scale_factor, frame.rotation)
    assert abs(float(np.median(legacy.to_local(floor_points)[:, 2])) - level.floor_z) > 0.9

    # Running the preview again keeps the pin, so a later level detection measures in the same frame.
    jobs.run_preview(project, second, lambda *_: None, cancel, logger)
    assert load_state(project).frame_origin == state.frame_origin


def test_legacy_state_without_pin_uses_its_preview_frame(tmp_path: Path) -> None:
    project = _project(tmp_path)
    first = write_indoor_building(tmp_path / "first.las", origin_offset=(1.21, 0.43, 0.27), seed=3)
    logger = logging.getLogger("test-frame-origin")
    cancel = CancelToken()
    jobs.run_preview(project, first, lambda *_: None, cancel, logger)
    jobs.run_levels(project, first, lambda *_: None, cancel, logger)
    # A state written before the pin existed.
    legacy = load_state(project)
    legacy.frame_origin = None
    save_state(project, legacy)
    level = jobs._level_from_dict(min(legacy.levels, key=lambda item: item["floor_z"]))
    second = _with_stray_points(first, tmp_path / "second.las", 0.9, 25, seed=5)
    info = read_las_info(second)
    assert info.frame.origin[2] == -1.0
    frame = plan_settings_for(load_state(project), level, base_frame=info.frame, project_directory=project).frame
    cloud = laspy.read(second)
    floor_points = _lowest_floor(np.column_stack((cloud.x, cloud.y, cloud.z)), np.asarray(cloud.classification))
    assert abs(float(np.median(frame.to_local(floor_points)[:, 2])) - level.floor_z) < 0.03
