# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic tests for the P1b-0 visual groundwork: model geometry, view selection, projection, caches.

No real project, no GPU.  Cameras are pinhole cameras with known intrinsics/pose and the model boxes are placed at
non-boundary coordinates so the tests do not depend on pixel/voxel rounding.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from samcloud.assistant.visual import model_geometry, views, visual_cache
from samcloud.assistant.visual.views import (
    STATE_MODEL,
    STATE_SCENE,
    STATE_VISIBLE,
    PhotoView,
    project_geometry,
    select_views,
    visibility_index,
)
from samcloud.assistant.visual.debug_overlay import draw_projection
from samcloud.tools.class_audit.cameras import View


# --------------------------------------------------------------------------------------------------------------- helpers
def _camera(
    name: str,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    width: int = 200,
    height: int = 200,
    fx: float = 100.0,
    fy: float = 100.0,
) -> View:
    """Identity-rotation pinhole camera at ``center`` looking along +z (COLMAP convention, y down)."""
    rotation = np.eye(3, dtype=float)
    translation = -rotation @ np.asarray(center, dtype=float)
    return View(
        0,
        name,
        rotation,
        translation,
        fx,
        fy,
        width / 2.0,
        height / 2.0,
        width,
        height,
    )


def _photo(
    name: str,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    face: str | None = None,
    image: Path | None = None,
    depth: Path | None = None,
    label: Path | None = None,
    width: int = 200,
    height: int = 200,
) -> PhotoView:
    return PhotoView(
        camera=_camera(name, center=center, width=width, height=height),
        image_path=image,
        depth_path=depth,
        label_path=label,
        face=(
            face if face is not None else (name.split("/", 1)[0] if "/" in name else "")
        ),
    )


def _box_edges(
    half: float = 0.5, z: float = 2.0, element_id: str = "box"
) -> model_geometry.ModelGeometry:
    """The four edges of one square at ``z`` (u/v = 75/125 with the 200 px test camera)."""
    h = float(half)
    corners = [
        (-h, -h, z),
        (h, -h, z),
        (h, h, z),
        (-h, h, z),
    ]
    edges = np.asarray(
        [[corners[i], corners[(i + 1) % 4]] for i in range(4)], dtype=float
    )
    return model_geometry.ModelGeometry(
        faces=np.zeros((0, 3, 3)),
        edges=edges,
        edge_element_id=[element_id] * 4,
        edge_element_type=["box"] * 4,
        edge_kind=["box_edge"] * 4,
    )


# ----------------------------------------------------------------------------------------------------- projection tests
def test_synthetic_box_projects_to_expected_pixel_corners() -> None:
    geometry = _box_edges()
    projected = project_geometry(geometry, _camera("test"), scale=1.0)

    assert len(projected.segments) == 4
    expected = {(75.0, 75.0), (125.0, 75.0), (125.0, 125.0), (75.0, 125.0)}
    seen = set()
    for edge in projected.segments:
        seen.add((round(edge.u0, 1), round(edge.v0, 1)))
        seen.add((round(edge.u1, 1), round(edge.v1, 1)))
        # every endpoint must be within half a pixel of one expected corner
        for u, v in ((edge.u0, edge.v0), (edge.u1, edge.v1)):
            distance = min(float(np.hypot(u - eu, v - ev)) for eu, ev in expected)
            assert distance < 0.5
    assert seen == {(75.0, 75.0), (125.0, 75.0), (125.0, 125.0), (75.0, 125.0)}


def test_projection_applies_the_camera_pose_to_edges() -> None:
    """Regression: edges must be brought into camera space before near clipping (translated camera)."""
    geometry = _box_edges(half=0.5, z=0.0)
    camera = _camera("moved", center=(0.0, 0.0, -5.0))
    projected = project_geometry(geometry, camera, scale=1.0)

    assert len(projected.edges) == 4
    expected = {(90.0, 90.0), (110.0, 90.0), (110.0, 110.0), (90.0, 110.0)}
    for edge in projected.edges:
        for u, v in ((edge.u0, edge.v0), (edge.u1, edge.v1)):
            assert min(float(np.hypot(u - eu, v - ev)) for eu, ev in expected) < 0.5


def test_segment_crossing_behind_the_camera_is_clipped() -> None:
    edges = np.asarray([[[1.0, 0.0, 1.0], [-1.0, 0.0, -1.0]]], dtype=float)
    geometry = model_geometry.ModelGeometry(
        faces=np.zeros((0, 3, 3)),
        edges=edges,
        edge_element_id=["cross"],
        edge_element_type=["box"],
        edge_kind=["box_edge"],
    )
    projected = project_geometry(geometry, _camera("test"), scale=1.0)

    assert len(projected.edges) == 1
    edge = projected.edges[0]
    for value in (edge.u0, edge.v0, edge.u1, edge.v1):
        assert np.isfinite(value)
    assert 0.0 - 1e-6 <= edge.u0 <= 200.0 + 1e-6
    assert 0.0 - 1e-6 <= edge.u1 <= 200.0 + 1e-6
    assert all(sample.z >= views.NEAR - 1e-9 for sample in edge.samples)


def test_zbuffer_self_occlusion_marks_the_back_edge() -> None:
    front = np.asarray(
        [
            [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0]],
            [[-1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]],
        ],
        dtype=float,
    )
    back_edge = np.asarray([[[-0.1, 0.0, 2.0], [0.1, 0.0, 2.0]]], dtype=float)
    geometry = model_geometry.ModelGeometry(
        faces=front,
        face_element_id=["front", "front"],
        face_element_type=["box", "box"],
        face_kind=["face", "face"],
        edges=back_edge,
        edge_element_id=["back"],
        edge_element_type=["box"],
        edge_kind=["box_edge"],
    )
    projected = project_geometry(geometry, _camera("test"), scale=0.4)

    assert projected.element_buffer.max() >= 0
    assert len(projected.edges) == 1
    assert projected.edges[0].samples
    assert all(sample.state == STATE_MODEL for sample in projected.edges[0].samples)


def test_scene_occluded_edge_is_flagged_but_kept() -> None:
    edges = np.asarray([[[-0.5, 0.0, 3.0], [0.5, 0.0, 3.0]]], dtype=float)
    geometry = model_geometry.ModelGeometry(
        faces=np.zeros((0, 3, 3)),
        edges=edges,
        edge_element_id=["hidden"],
        edge_element_type=["wall"],
        edge_kind=["wall_top"],
    )
    depth = np.ones(
        (200, 200), dtype=float
    )  # the scene surface is 1 m in front of the 3 m edge
    projected = project_geometry(geometry, _camera("test"), depth=depth, scale=1.0)

    assert len(projected.edges) == 1
    assert projected.edges[0].samples
    assert all(sample.state == STATE_SCENE for sample in projected.edges[0].samples)
    # not removed from the returned geometry
    assert projected.element_visible_share()["hidden"] == 0.0


def test_visible_edge_without_depth_is_visible() -> None:
    projected = project_geometry(_box_edges(), _camera("test"), scale=1.0)
    assert all(
        sample.state == STATE_VISIBLE
        for edge in projected.edges
        for sample in edge.samples
    )


def test_draw_projection_privacy_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    projected = project_geometry(_box_edges(), _camera("test"), scale=1.0)
    monkeypatch.setattr(
        "samcloud.assistant.visual.privacy_masks.privacy_image",
        lambda *_args, **_kwargs: None,
    )
    assert (
        draw_projection(
            image,
            projected,
            privacy=True,
            project=tmp_path,
            image_path=tmp_path / "missing.png",
        )
        is None
    )
    # no project/image: also fail closed instead of touching the choke point with None
    assert draw_projection(image, projected, privacy=True) is None


# ------------------------------------------------------------------------------------------------------ selection tests
def _many_views() -> list[PhotoView]:
    faces = ("front", "back", "left", "right", "up", "down")
    out: list[PhotoView] = []
    for position in range(6):
        for face in faces:
            out.append(
                _photo(
                    f"{face}/pano_{position:02d}",
                    center=(float(position) * 3.0, 0.0, 1.0),
                    face=face,
                )
            )
    return out


def test_select_views_spreads_excludes_down_and_is_deterministic() -> None:
    candidates = _many_views()
    first = select_views(candidates, "indoor", target=5, min_distance=0.5)
    second = select_views(candidates, "indoor", target=5, min_distance=0.5)

    assert [view.name for view in first] == [view.name for view in second]
    assert len(first) == 5
    assert all(view.face != "down" for view in first)
    assert all(view.face != "up" for view in first)  # no ceiling geometry given
    centres = np.asarray([view.center for view in first], dtype=float)
    distances = [
        float(np.linalg.norm(centres[i] - centres[j]))
        for i in range(len(centres))
        for j in range(i + 1, len(centres))
    ]
    assert distances
    assert min(distances) >= 0.5 - 1e-9


def test_select_views_indoor_up_only_with_ceiling_geometry() -> None:
    candidates = _many_views()
    ceiling_geometry = model_geometry.ModelGeometry(
        faces=np.asarray(
            [[[0.0, 0.0, 2.8], [1.0, 0.0, 2.8], [0.0, 1.0, 2.8]]], dtype=float
        ),
        face_kind=["ceiling"],
        face_element_id=["room"],
        face_element_type=["room"],
    )
    with_ceiling = select_views(
        candidates, "indoor", target=len(candidates), geometry=ceiling_geometry
    )
    assert any(view.face == "up" for view in with_ceiling)
    assert all(view.face != "down" for view in with_ceiling)


def test_select_views_outdoor_all_registered() -> None:
    candidates = _many_views()
    selected = select_views(candidates, "outdoor", target=len(candidates))
    assert [view.name for view in selected] == [view.name for view in candidates]


# ------------------------------------------------------------------------------------------------------- cache tests
def test_visibility_index_is_cached_and_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geometry = _box_edges(element_id="visible-box")
    chosen_views = [_photo("front/a"), _photo("front/b")]

    depth_maps = {
        "front/a": np.ones((200, 200), dtype=float),
        "front/b": np.ones((200, 200), dtype=float),
    }
    first = visibility_index(
        geometry, chosen_views, project=tmp_path, depth_maps=depth_maps
    )
    assert list(first) == ["visible-box"]
    assert [name for name, _share in first["visible-box"]] == ["front/a", "front/b"]
    cache_files = list(
        (tmp_path / "processing_cache" / "visual_cache").glob("visibility_*.json")
    )
    assert len(cache_files) == 1

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("project_geometry must not be called on a cache hit")

    monkeypatch.setattr(views, "project_geometry", boom)
    second = visibility_index(
        geometry, chosen_views, project=tmp_path, depth_maps=depth_maps
    )
    assert second == first


def test_working_raster_cache_key_tracks_the_image_mtime(tmp_path: Path) -> None:
    import cv2

    image_path = (
        tmp_path / "processing_cache" / "dense" / "images" / "front" / "pano_00.png"
    )
    image_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image[..., ::-1])
    view = _photo(
        "front/pano_00.png", face="front", image=image_path, width=96, height=64
    )

    first = visual_cache.load_working_raster(tmp_path, view)
    assert first is not None
    assert first.cached is False
    assert first.cache_path is not None and first.cache_path.is_file()
    assert first.gray.shape == (64, 96)

    second = visual_cache.load_working_raster(tmp_path, view)
    assert second is not None
    assert second.cached is True
    assert second.key == first.key

    changed = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    assert cv2.imwrite(str(image_path), changed[..., ::-1])
    stat = image_path.stat()
    os.utime(image_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    third = visual_cache.load_working_raster(tmp_path, view)
    assert third is not None
    assert third.cached is False
    assert third.key != first.key
    assert third.cache_path is not None and third.cache_path.is_file()
    assert third.cache_path != first.cache_path


# ---------------------------------------------------------------------------------------------------- model geometry tests
def test_geometry_from_plan_has_walls_openings_rooms_and_furniture() -> None:
    from assistant_synthetic import make_plan

    geometry = model_geometry.geometry_from_plan(make_plan())
    assert geometry.face_count > 0 and geometry.edge_count > 0
    for element_id in ("W001", "O001", "R001", "F001"):
        assert element_id in geometry.element_index

    wall = geometry.element_index["W001"]
    kinds = set(geometry.face_kind[wall.face_start : wall.face_stop])
    assert {"wall_face_a", "wall_face_b"} <= kinds
    wall_edges = set(geometry.edge_kind[wall.edge_start : wall.edge_stop])
    assert {"wall_top", "wall_bottom", "wall_vertical"} <= wall_edges

    opening = geometry.element_index["O001"]
    assert set(geometry.face_kind[opening.face_start : opening.face_stop]) == {
        "opening"
    }
    assert set(geometry.edge_kind[opening.edge_start : opening.edge_stop]) == {
        "opening"
    }

    room = geometry.element_index["R001"]
    assert {"floor", "ceiling"} <= set(
        geometry.face_kind[room.face_start : room.face_stop]
    )

    furniture = geometry.element_index["F001"]
    assert "furniture" in set(
        geometry.face_kind[furniture.face_start : furniture.face_stop]
    )


def test_geometry_from_scene_has_building_roof_fence_and_road_edges(
    tmp_path: Path,
) -> None:
    from assistant_outdoor_synthetic import make_outdoor_project

    project = make_outdoor_project(tmp_path / "outdoor")
    scene = model_geometry.load_scene(project, "site")
    assert scene is not None
    geometry = model_geometry.geometry_from_scene(scene)

    assert geometry.face_count > 0 and geometry.edge_count > 0
    face_kinds = set(geometry.face_kind)
    assert {"wall", "roof"} <= face_kinds
    edge_kinds = set(geometry.edge_kind)
    assert {"footprint", "fence_top", "road_edge"} <= edge_kinds
    assert {"roof_eave", "roof_ridge"} & edge_kinds
    assert any(
        identifier.startswith("building-") for identifier in geometry.element_index
    )
