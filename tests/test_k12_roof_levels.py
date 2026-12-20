# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roof-level regression tests (synthetic geometry only).

These tests protect the fixes that keep ring-shaped roof cells / parapet frames from being roofed over
their holes and that compare roof slabs and quality scores like with like:

* ``hole_free_parts`` cuts a ring polygon into parts without interiors,
* ``extrude_overhang`` / ``extrude_lod22`` no longer roof the inner cells of a frame cell (before the fix a 20x10
  frame produced ~2-3x the outline roof area),
* ``parapet_frame_labels`` folds a narrow parapet frame into the inner roof level,
* ``mesh_fit_metrics`` / ``parapet_zone`` measure roof-above-points and leave parapet cells out,
* ``roof_slab_ratios`` / ``check_roof_slab_overlap`` flag overlapping roof slabs,
* ``paired_summary`` / ``paired_text`` compare only checks judged in both cards,
* ``build_model`` (flat_multi) / ``roof_levels_from_points`` rebuild and rediscover flat roof levels.

Everything is built from shapely boxes and numpy arrays; no project files are read.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from samcloud.assistant.domains.outdoor_rebuild import (
    build_model,
    roof_levels_from_points,
)
from samcloud.assistant.quality.outdoor_geometry import (
    check_roof_slab_overlap,
    roof_slab_ratios,
)
from samcloud.assistant.quality.realism_checks import mesh_fit_metrics, parapet_zone
from samcloud.assistant.score_guard import paired_summary, paired_text
from samcloud.buildings.eaves import eaves_settings
from samcloud.buildings.extrude import extrude_lod22
from samcloud.buildings.overhang import extrude_overhang, hole_free_parts
from samcloud.buildings.partition import Partition, _adjacency
from samcloud.buildings.reconstruct import parapet_frame_labels
from samcloud.drone.contracts import RoofPlane


# ----------------------------------------------------------------------------------------------------------- helpers
def _flat_plane(z: float) -> RoofPlane:
    """Horizontal roof plane at height ``z`` (n.z + d = 0 with n = +Z)."""
    return RoofPlane(
        np.array((0.0, 0.0, 1.0)), -float(z), np.arange(0), 0.0, slope_deg=0.0
    )


def _upward_roof(vertices, faces, roles):
    """(area per upward role-2 triangle, triangles, upward mask) of a triangle mesh."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    roles = np.asarray(roles)
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    nz = normals[:, 2] / np.where(lengths > 1e-12, lengths, 1.0)
    upward = (roles == 2) & (nz > 0.0)
    return 0.5 * lengths[upward], tri, upward


def _frame_and_inner(inset: float) -> tuple[Polygon, Polygon, Polygon]:
    """Outer 20x10 rectangle, its inset inner rectangle and the surrounding frame cell."""
    outer = box(0.0, 0.0, 20.0, 10.0)
    inner = box(inset, inset, 20.0 - inset, 10.0 - inset)
    return outer, inner, outer.difference(inner)


def _partition(cells: list[Polygon], footprint: Polygon) -> Partition:
    return Partition(cells, _adjacency(cells), footprint)


# --------------------------------------------------------------------------------------------------------- package 1
def test_hole_free_parts_keeps_ring_hole_open():
    outer = box(0.0, 0.0, 10.0, 10.0)
    polygon = outer.difference(box(2.0, 2.0, 8.0, 8.0))  # 10x10 square with a 6x6 hole
    assert polygon.area == pytest.approx(64.0)

    parts = hole_free_parts(polygon)

    assert parts, "the ring must be cut into at least one part"
    for part in parts:
        assert len(part.interiors) == 0, "every part must be free of holes"
    assert sum(part.area for part in parts) == pytest.approx(polygon.area, abs=1e-6)
    assert unary_union(parts).symmetric_difference(polygon).area == pytest.approx(
        0.0, abs=1e-6
    )

    plain = box(0.0, 0.0, 10.0, 10.0)
    result = hole_free_parts(plain)
    assert len(result) == 1
    assert result[0].equals(plain)


# --------------------------------------------------------------------------------------------------------- package 2
def test_extrude_overhang_does_not_roof_the_frame_hole():
    outer, inner, frame = _frame_and_inner(0.8)
    cells = [frame, inner]
    facade = outer.buffer(-0.3, join_style=2)
    strips = [outer.difference(facade)]

    def top(cell: int, _x: float, _y: float) -> float:
        return 12.5 if cell == 0 else 11.9

    vertices, faces, roles = extrude_overhang(
        cells, top, facade, strips, 0.0, thickness=0.2
    )

    areas, tri, upward = _upward_roof(vertices, faces, roles)
    upward_area = float(areas.sum())
    assert upward_area == pytest.approx(outer.area, rel=0.01), (
        f"upward roof {upward_area:.2f} m2 must match the 20x10 outline; the frame hole must not be roofed"
    )

    at_inner_z = upward & np.all(np.abs(tri[:, :, 2] - 11.9) < 0.01, axis=1)
    inner_area = float(
        0.5
        * np.linalg.norm(
            np.cross(
                tri[at_inner_z, 1] - tri[at_inner_z, 0],
                tri[at_inner_z, 2] - tri[at_inner_z, 0],
            ),
            axis=1,
        ).sum()
    )
    assert inner_area == pytest.approx(inner.area, rel=0.01), (
        f"upward faces at z=11.9 ({inner_area:.2f} m2) must cover the inner rectangle"
    )


# --------------------------------------------------------------------------------------------------------- package 3
def test_extrude_lod22_frame_cell_keeps_its_hole():
    outer, inner, frame = _frame_and_inner(0.8)
    partition = _partition([frame, inner], outer)
    labels = np.array([1, 2])
    planes = [_flat_plane(12.5), _flat_plane(11.9)]

    vertices, faces, roles = extrude_lod22(partition, labels, planes, outer, 0.0)

    areas, _tri, _upward = _upward_roof(vertices, faces, roles)
    upward_area = float(areas.sum())
    assert upward_area == pytest.approx(outer.area, rel=0.01), (
        f"upward roof {upward_area:.2f} m2 must match the 20x10 outline; before the fix the frame exterior was roofed too"
    )


# --------------------------------------------------------------------------------------------------------- package 4
def _parapet_case(width: float, frame_z: float, inner_z: float = 11.9):
    outer, inner, frame = _frame_and_inner(width)
    partition = _partition([frame, inner], outer)
    labels = np.array([1, 2])
    planes = [_flat_plane(frame_z), _flat_plane(inner_z)]
    return parapet_frame_labels(partition, labels, planes, outer, eaves_settings(None))


def test_parapet_frame_label_folds_into_inner_level():
    labels, report = _parapet_case(0.7, 12.5)

    assert labels.tolist() == [2, 2], "the frame must take the inner cell's roof plane"
    assert len(report) == 1
    assert report[0]["from_plane"] == 1 and report[0]["to_plane"] == 2
    assert report[0]["raise_m"] == pytest.approx(0.6, abs=1e-6)


def test_parapet_frame_label_ignores_wide_frame():
    labels, report = _parapet_case(3.0, 12.5)
    assert labels.tolist() == [1, 2]
    assert report == []


def test_parapet_frame_label_ignores_frame_below_inner():
    labels, report = _parapet_case(0.7, 11.3)
    assert labels.tolist() == [1, 2]
    assert report == []


def test_parapet_frame_label_ignores_frame_above_max_raise():
    # PARAPET_FRAME_MAX_RAISE_M is 1.5 m: a 2.0 m step is a roof level, not a parapet top.
    labels, report = _parapet_case(0.7, 13.9)
    assert labels.tolist() == [1, 2]
    assert report == []


# --------------------------------------------------------------------------------------------------------- package 5
def _flat_box_roof(z: float):
    vertices = np.array(
        [[0.0, 0.0, z], [10.0, 0.0, z], [10.0, 10.0, z], [0.0, 10.0, z]]
    )
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    roles = np.array([2, 2])
    return vertices, triangles, roles


def _roof_points(z: float):
    xs = np.arange(0.1, 10.0, 0.2)
    ys = np.arange(0.1, 10.0, 0.2)
    grid_x, grid_y = np.meshgrid(xs, ys)
    xyz = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, z)])
    classes = np.full(grid_x.size, 6)  # building / roof
    return xyz, classes


def test_mesh_fit_metrics_roof_above_share():
    vertices, triangles, roles = _flat_box_roof(10.0)
    xyz, classes = _roof_points(10.0)

    flat = mesh_fit_metrics(vertices, triangles, roles, xyz, classes)
    assert flat["roof_above_share"] == pytest.approx(0.0)
    assert flat["roof_rmse_m"] is not None
    assert flat["roof_rmse_m"] < 0.01

    raised_vertices = vertices.copy()
    raised_vertices[:, 2] = 10.5  # model roof 0.5 m above the measured points
    raised = mesh_fit_metrics(raised_vertices, triangles, roles, xyz, classes)
    assert raised["roof_above_share"] == pytest.approx(1.0)

    excluded = mesh_fit_metrics(
        vertices, triangles, roles, xyz, classes, exclude=box(-1.0, -1.0, 11.0, 11.0)
    )
    assert excluded["roof_above_share"] is None


def test_parapet_zone_covers_the_parapet_band():
    zone = parapet_zone([((0.0, 0.0), (10.0, 0.0), 0.25)])
    assert zone is not None
    assert zone.contains(Point(5.0, 0.2))


# --------------------------------------------------------------------------------------------------------- package 6
def _fake_building(slabs: list[dict]):
    vertices, triangles, roles = _flat_box_roof(10.0)
    building = SimpleNamespace(
        id="building-1",
        params=SimpleNamespace(
            vertices=vertices.tolist(),
            triangles=triangles.tolist(),
            face_roles=roles.tolist(),
            roof_slabs=slabs,
        ),
        evidence={},
    )
    ctx = SimpleNamespace(of=lambda kind: [building] if kind == "building" else [])
    return ctx


def test_roof_slab_ratios_and_overlap_pass_when_slabs_tile_the_roof():
    ctx = _fake_building([{"area_m2": 60.0}, {"area_m2": 40.0}])

    rows = roof_slab_ratios(ctx)
    assert rows["building-1"]["ratio"] == pytest.approx(1.0)

    check = check_roof_slab_overlap(ctx)
    assert check.passed is True
    assert check.score == pytest.approx(1.0)


def test_roof_slab_ratios_and_overlap_flag_overlapping_slabs():
    ctx = _fake_building([{"area_m2": 290.0}])  # 2.9 x the 100 m2 roof

    rows = roof_slab_ratios(ctx)
    assert rows["building-1"]["ratio"] == pytest.approx(2.9)

    check = check_roof_slab_overlap(ctx)
    assert check.passed is False
    assert "building-1" in check.element_ids


# --------------------------------------------------------------------------------------------------------- package 7
def _check(check_id: str, weight: float, score: float, skipped: bool = False):
    return SimpleNamespace(id=check_id, weight=weight, score=score, skipped=skipped)


def _card(checks: list):
    return SimpleNamespace(score=0.0, checks=checks)


def test_paired_summary_compares_only_shared_checks():
    before = _card(
        [
            _check(
                "indoor.a", 10.0, 0.0
            ),  # only before -> dropped, must not shift the start mean
            _check("indoor.b", 1.0, 0.5),
            _check("indoor.c", 3.0, 0.2),
            _check("outdoor.labels", 5.0, 0.0),  # a file check: ignored entirely
            _check(
                "indoor.skipped", 9.0, 0.0, skipped=True
            ),  # skipped: ignored entirely
        ]
    )
    after = _card(
        [
            _check("indoor.b", 1.0, 0.9),
            _check("indoor.c", 3.0, 0.4),
            _check(
                "indoor.d", 10.0, 1.0
            ),  # only after -> added, must not shift the end mean
        ]
    )

    summary = paired_summary(before, after)

    assert summary["dropped"] == ["indoor.a"]
    assert summary["added"] == ["indoor.d"]
    assert summary["shared"] == 2
    # weighted means over indoor.b and indoor.c only (weights 1 and 3)
    assert summary["start"] == pytest.approx(27.5)
    assert summary["end"] == pytest.approx(52.5)

    text = paired_text(before, after)
    assert "shared checks: 2" in text


# --------------------------------------------------------------------------------------------------------- package 8
def test_build_model_flat_multi_roof_levels():
    footprint = box(0.0, 0.0, 20.0, 10.0)
    whole_ring = [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]]
    level_square = [[7.5, 2.5], [12.5, 2.5], [12.5, 7.5], [7.5, 7.5]]
    roof = {
        "type": "flat_multi",
        "eave": 11.9,
        "levels": [
            {"polygon": whole_ring, "z": 11.9},
            {"polygon": level_square, "z": 14.4},
        ],
    }

    model = build_model(1, footprint, 0.0, roof)

    assert model.status == "ok"
    areas, tri, upward = _upward_roof(model.vertices, model.faces, model.face_roles)
    assert float(areas.sum()) == pytest.approx(footprint.area, rel=0.01)

    upward_z = np.unique(np.round(tri[upward][:, :, 2], 3))
    assert upward_z.tolist() == [11.9, 14.4], (
        f"upward roof faces only at the two levels, got {upward_z.tolist()}"
    )


def test_roof_levels_from_points_finds_levels_and_ignores_parapet_band():
    footprint = box(0.0, 0.0, 20.0, 10.0)
    xs = np.arange(0.0, 20.0, 0.1)
    ys = np.arange(0.0, 10.0, 0.1)
    grid_x, grid_y = np.meshgrid(xs, ys)

    z = np.full(grid_x.shape, 11.9)
    band = (grid_x <= 0.5) | (grid_x >= 19.5) | (grid_y <= 0.5) | (grid_y >= 9.5)
    z[band] = 12.5  # 0.5 m parapet top along the outline
    square = (grid_x >= 7.5) & (grid_x < 12.5) & (grid_y >= 2.5) & (grid_y < 7.5)
    z[square] = 14.4
    points = np.column_stack([grid_x.ravel(), grid_y.ravel(), z.ravel()])

    levels = roof_levels_from_points(footprint, points)

    assert len(levels) == 2, (
        f"expected the two roof levels, got {[lvl['z'] for lvl in levels]}"
    )
    heights = sorted(float(lvl["z"]) for lvl in levels)
    assert heights[0] == pytest.approx(11.9, abs=0.05)
    assert heights[1] == pytest.approx(14.4, abs=0.05)
    assert all(abs(height - 12.5) > 0.2 for height in heights), (
        "the parapet band must not become a level"
    )


def test_roof_levels_from_points_merges_steps_within_level_step():
    footprint = box(0.0, 0.0, 20.0, 10.0)
    xs = np.arange(0.0, 20.0, 0.1)
    ys = np.arange(0.0, 10.0, 0.1)
    grid_x, grid_y = np.meshgrid(xs, ys)
    z = np.where(
        grid_x < 10.0, 11.9, 12.0
    )  # two 0.1 m steps: not split (LEVEL_STEP_M = 0.2 m)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel(), z.ravel()])

    levels = roof_levels_from_points(footprint, points)

    assert len(levels) == 1, (
        f"a 0.1 m step is one level, got {[lvl['z'] for lvl in levels]}"
    )
