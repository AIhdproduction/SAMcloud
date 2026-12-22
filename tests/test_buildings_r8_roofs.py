# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Round 8 roofs: a ridge is one line despite raster outliers, floating DSM spikes are no chimneys, gable dormers get
two roof faces, round buildings stay round."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.buildings import straighten
from samcloud.buildings.chimneys import drop_floating_chimneys
from samcloud.buildings.partition import Partition, _adjacency
from samcloud.buildings.reconstruct import _rises_locally, reconstruct_building, snap_shed_dormers, split_gable_dormers, straightness_tiebreak
from samcloud.buildings.straighten import straighten_partition
from samcloud.drone.contracts import BUILDING, ROOF_FLAT, TREE, PointSet, RoofPlane, load_drone_config


def _plane(gradient, height_at_origin) -> RoofPlane:
    """``z = height + gx x + gy y`` as ``n . p + d = 0``."""
    gx, gy = gradient
    normal = np.array([-gx, -gy, 1.0]) / math.sqrt(gx * gx + gy * gy + 1.0)
    return RoofPlane(normal, float(-height_at_origin * normal[2]), np.zeros(0, dtype=int), 0.0)


def _height(plane: RoofPlane, x, y):
    n = np.asarray(plane.normal, float)
    return -(n[0] * np.asarray(x) + n[1] * np.asarray(y) + plane.d) / n[2]


def test_noisy_ridge_with_raster_outliers_becomes_the_plane_intersection():
    # gable 12 x 8 m, ridge at y = 4; the raster label boundary zig-zags around it with one outlier 1 m off
    south, north = _plane((0.0, 0.5), 5.0), _plane((0.0, -0.5), 9.0)
    zigzag = [(12.0, 4.0), (10.5, 4.2), (9.0, 3.8), (7.5, 4.25), (6.0, 5.0), (4.5, 3.85), (3.0, 4.2), (1.5, 3.8), (0.0, 4.0)]
    cells = [Polygon([(0.0, 0.0), (12.0, 0.0), *zigzag]), Polygon([*zigzag[::-1], (12.0, 8.0), (0.0, 8.0)][::-1])]
    x, y = np.meshgrid(np.arange(0.05, 12.0, 0.1), np.arange(0.05, 8.0, 0.1))
    dsm = np.c_[x.ravel(), y.ravel(), np.minimum(_height(south, x, y), _height(north, x, y)).ravel()]
    result, report = straighten_partition(cells, [1, 2], [south, north], Polygon([(0, 0), (12, 0), (12, 8), (0, 8)]), dsm_xyz=dsm, resolution=0.1)
    assert report.get("applied"), report
    assert report["ridge_chains"] == 1 and report["step_chains"] == 0
    shared = result[0].boundary.intersection(result[1].boundary)
    coords = np.asarray([c for part in getattr(shared, "geoms", [shared]) for c in part.coords])
    assert np.allclose(coords[:, 1], 4.0, atol=1e-6)  # every ridge vertex on the plane intersection: one straight ridge
    assert shared.length > 11.9


def test_floating_dsm_spike_is_no_chimney_but_a_real_chimney_stays():
    rng = np.random.default_rng(4)
    roof = np.c_[rng.uniform(-3, 3, (4000, 2)), np.full(4000, 6.0)]
    body = np.c_[rng.uniform(-0.3, 0.3, (400, 2)), rng.uniform(6.0, 7.5, 400)]  # chimney: points along its whole body
    spike = np.c_[[3.0, 3.05, 2.95], [0.0, 0.05, -0.05], [9.0, 9.05, 9.1]]  # three stray points 3 m above the roof
    xyz = np.vstack([roof, body, spike])
    classes = np.r_[np.full(len(roof), ROOF_FLAT), np.full(len(body), BUILDING), np.full(len(spike), BUILDING)]
    real = {"center": [0.0, 0.0], "profile": "rect", "width": 0.6, "depth": 0.6, "rotation": 0.0, "top_z": 7.5, "rise_m": 1.5}
    floating = {"center": [3.0, 0.0], "profile": "circle", "width": 0.3, "depth": 0.3, "rotation": 0.0, "top_z": 9.1, "rise_m": 3.1}
    pipe = {"center": [9.0, 9.0], "profile": "circle", "width": 0.2, "top_z": 4.0, "rise_m": 1.0, "source": "facade_pipe"}
    kept, dropped = drop_floating_chimneys([real, floating, pipe], xyz, classes)
    assert dropped == 1
    assert [item["center"] for item in kept] == [[0.0, 0.0], [9.0, 9.0]]  # the facade pipe has its own gate
    assert drop_floating_chimneys([floating], xyz, None) == ([floating], 0)  # nothing to test: kept


def _dormer_scene(dormer_surface):
    """A 20 x 12 m pitched host roof falling to -y (eave at y = 0) with a 3 x 3 m dormer cell in it."""
    host = _plane((0.0, 0.6), 4.0)
    dormer = Polygon([(8.5, 3.0), (11.5, 3.0), (11.5, 6.0), (8.5, 6.0)])
    outer = Polygon([(0, 0), (20, 0), (20, 12), (0, 12)]).difference(dormer)
    left = outer.intersection(Polygon([(0, 0), (10, 0), (10, 12), (0, 12)]))
    right = outer.intersection(Polygon([(10, 0), (20, 0), (20, 12), (10, 12)]))
    cells = [left, right, dormer]
    rng = np.random.default_rng(2)
    x, y = np.meshgrid(np.arange(0.05, 20.0, 0.1), np.arange(0.05, 12.0, 0.1))
    x, y = x.ravel(), y.ravel()
    z = _height(host, x, y)
    inside = (x > 8.5) & (x < 11.5) & (y > 3.0) & (y < 6.0)
    z[inside] = dormer_surface(x[inside], y[inside])
    xyz = np.c_[x, y, z + rng.normal(0.0, 0.02, len(x))]
    flat_top = _plane((0.0, 0.0), float(np.median(z[inside])))
    return Partition(cells, _adjacency(cells)), np.array([1, 1, 2]), [host, flat_top], xyz


def test_gable_dormer_gets_two_roof_faces_meeting_in_its_ridge():
    partition, labels, planes, xyz = _dormer_scene(lambda x, y: 7.6 - 0.7 * np.abs(x - 10.0))  # ridge along the host's fall line
    result, new_labels, new_planes, count = split_gable_dormers(partition, labels, planes, xyz)
    assert count == 1 and len(result.cells) == 4 and len(new_planes) == 4
    halves = [index for index, label in enumerate(new_labels) if label > 2]
    assert len(halves) == 2
    first, second = (new_planes[new_labels[index] - 1] for index in halves)
    for y in (3.2, 4.5, 5.8):  # both faces give the same height on the ridge x = 10: one shared ridge edge
        assert abs(float(_height(first, 10.0, y)) - float(_height(second, 10.0, y))) < 1e-6
        assert abs(float(_height(first, 10.0, y)) - 7.6) < 0.05
    for index in halves:  # each face falls away from the ridge with the measured pitch (35 degrees)
        plane = new_planes[new_labels[index] - 1]
        side = math.copysign(1.0, result.cells[index].centroid.x - 10.0)
        slope = float(_height(plane, 10.0 + side, 4.5) - _height(plane, 10.0, 4.5))
        assert abs(slope + 0.7) < 0.05
    assert sum(cell.area for cell in result.cells) == sum(cell.area for cell in partition.cells)


def test_shed_dormer_stays_one_flatter_roof_face():
    partition, labels, planes, xyz = _dormer_scene(lambda x, y: 7.0 - 0.15 * (y - 3.0))  # one plane, flatter than the host
    result, _labels, new_planes, count = split_gable_dormers(partition, labels, planes, xyz)
    assert count == 0 and result is partition and len(new_planes) == 2


def test_round_building_keeps_a_round_outline():
    rng = np.random.default_rng(0)
    radius, height = 7.0, 8.0
    t = rng.uniform(0, 2 * np.pi, 20000)
    wall = np.c_[radius * np.cos(t), radius * np.sin(t), rng.uniform(0.3, height, 20000)] + rng.normal(0, 0.02, (20000, 3))
    grid = np.mgrid[-radius:radius:0.1, -radius:radius:0.1].reshape(2, -1).T
    grid = grid[np.hypot(grid[:, 0], grid[:, 1]) < radius - 0.05]
    roof = np.c_[grid, np.full(len(grid), height) + rng.normal(0, 0.02, len(grid))]
    points = PointSet(np.vstack([wall, roof]), np.r_[np.full(len(wall), BUILDING), np.full(len(roof), ROOF_FLAT)].astype(np.uint16),
                      normals=np.vstack([np.c_[np.cos(t), np.sin(t), np.zeros_like(t)], np.tile([0.0, 0.0, 1.0], (len(roof), 1))]))
    model = reconstruct_building(points, 1, dtm_sampler=lambda xy: np.zeros(len(np.atleast_2d(xy))), config=load_drone_config(),
                                 dsm_roof_points=roof, dsm_cell_area_m2=0.01)
    assert model.status == "ok", model.reason
    faces, roles = np.asarray(model.faces), np.asarray(model.face_roles)
    ground = np.asarray(model.vertices)[np.unique(faces[roles == 0])]
    radial = np.hypot(ground[:, 0], ground[:, 1])
    assert len(ground) >= 24  # follows the curve, no box of a few blocks
    assert float(np.max(np.abs(radial - radius))) < 0.45


def test_shed_dormer_back_edge_moves_onto_the_intersection_with_the_host_roof():
    host = _plane((0.0, 0.6), 4.0)  # z = 4 + 0.6 y: falls to -y
    shed = _plane((0.0, 0.15), 7.6 - 0.15 * 6.0)  # flatter, same fall: meets the host at y = 6
    dormer = Polygon([(8.5, 3.0), (11.5, 3.0), (11.5, 5.2), (8.5, 5.2)])  # raster back edge 0.8 m short of the line
    rest = Polygon([(0, 0), (20, 0), (20, 12), (0, 12)]).difference(dormer)
    below, behind = (rest.intersection(Polygon(box)) for box in ([(0, 0), (20, 0), (20, 4.1), (0, 4.1)], [(0, 4.1), (20, 4.1), (20, 12), (0, 12)]))
    cells = [below, behind, dormer]  # the host roof sliced through the island, as the partition does
    result, count = snap_shed_dormers(Partition(cells, _adjacency(cells)), np.array([1, 1, 2]), [host, shed])
    assert count == 1
    back = np.asarray(result.cells[2].exterior.coords)
    assert abs(float(back[:, 1].max()) - 6.0) < 1e-6 and abs(float(back[:, 1].min()) - 3.0) < 1e-6
    for x, y in back:
        if abs(y - 6.0) < 1e-6:  # the back edge: dormer roof and host roof at the same height, no step wall
            assert abs(float(_height(shed, x, y)) - float(_height(host, x, y))) < 1e-6
    assert abs(sum(cell.area for cell in result.cells) - 240.0) < 1e-6 and all(cell.is_valid for cell in result.cells)
    # a flat annex cell beside the roof (no fall direction) is no shed dormer
    flat = _plane((0.0, 0.0), 5.0)
    assert snap_shed_dormers(Partition(cells, _adjacency(cells)), np.array([1, 1, 2]), [host, flat])[1] == 0


def test_notches_are_closed_but_a_measured_jog_and_a_round_outline_stay():
    from samcloud.buildings.outline_clean import remove_notches

    box = Polygon([(0, 0), (20, 0), (20, 10), (0, 10)])
    notched = box.difference(Polygon([(8, 9.6), (8.4, 9.6), (8.4, 10.1), (8, 10.1)])).union(Polygon([(12, 9.9), (12.3, 9.9), (12.3, 10.5), (12, 10.5)]))
    cleaned, report = remove_notches(notched)
    assert report["notches"] == 2 and len(cleaned.exterior.coords) - 1 == 4 and cleaned.symmetric_difference(box).area < 1e-6
    wall = np.c_[np.full(60, 8.2), np.linspace(9.65, 9.95, 60)]  # facade points measured in the notch: a real jog
    kept, report = remove_notches(notched, wall)
    assert report["kept_by_points"] == 1 and kept.area < box.area - 0.1
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    circle = Polygon(np.c_[7.0 * np.cos(t), 7.0 * np.sin(t)])
    round_, _report = remove_notches(circle)
    assert len(round_.exterior.coords) - 1 >= 36 and abs(round_.area - circle.area) < 0.01 * circle.area


def test_straightness_tiebreak_prefers_the_straighter_outline_only_on_a_fit_tie():
    from types import SimpleNamespace

    def model(ring, rmse):
        ring = np.asarray(ring, float)
        tris = [(0, k, k + 1) for k in range(1, len(ring) - 1)]  # fan of the convex-ish ground ring
        return SimpleNamespace(vertices=np.c_[ring, np.zeros(len(ring))], faces=np.asarray(tris), face_roles=np.zeros(len(tris), dtype=np.uint8), rmse=rmse)

    rectangle = model([(0, 0), (20, 0), (20, 10), (0, 10)], 0.050)
    jagged = model([(0, 0), (10, 0), (10, -0.4), (10.5, -0.4), (10.5, 0), (20, 0), (20, 10), (0, 10)], 0.052)
    fit = {"roof_p90_m": 0.1, "roof_missing": 0.01}
    assert straightness_tiebreak(jagged, rectangle, fit, fit) == "second"
    assert straightness_tiebreak(rectangle, jagged, fit, fit) == "first"
    jagged.rmse = 0.09  # clearly different fits: no tie, the fit decides
    assert straightness_tiebreak(jagged, rectangle, fit, fit) is None
    jagged.rmse = 0.052
    assert straightness_tiebreak(jagged, rectangle, fit, {"roof_p90_m": 0.1, "roof_missing": 0.2}) is None  # roof guard first


def test_curved_ridge_keeps_its_straight_part_on_the_plane_intersection():
    # the ridge runs on y = 4 for 14 m, then the building bends and the boundary leaves the line by up to 3 m
    south, north = _plane((0.0, 0.5), 5.0), _plane((0.0, -0.5), 9.0)
    straight = [(x, 4.0 + (0.15 if k % 2 else -0.15)) for k, x in enumerate(np.arange(0.0, 14.01, 1.0))]
    boundary = [(0.0, 4.0), *straight[1:], (16.0, 5.0), (18.0, 6.2), (20.0, 7.0)]
    cells = [Polygon([(0.0, 0.0), (20.0, 0.0), *boundary[::-1]]), Polygon([*boundary, (20.0, 12.0), (0.0, 12.0)])]
    result, report = straighten_partition(cells, [1, 2], [south, north], None)
    assert report.get("applied"), report
    assert report["ridge_chains"] == 1 and report["step_chains"] == 0
    shared = result[0].boundary.intersection(result[1].boundary)
    coords = np.asarray([c for part in getattr(shared, "geoms", [shared]) for c in part.coords])
    on_line = coords[coords[:, 0] < 14.5]
    assert len(on_line) >= 2 and np.allclose(on_line[:, 1], 4.0, atol=1e-6)  # the straight part: exactly the intersection
    assert coords[:, 1].max() > 6.0  # the bent end follows the building


def test_notch_removal_leaves_fine_circles_and_long_narrow_annexes_alone():
    from samcloud.buildings.outline_clean import remove_notches

    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    circle = Polygon(np.c_[7.0 * np.cos(t), 7.0 * np.sin(t)])
    same, report = remove_notches(circle)
    assert report["notches"] == 0 and same.equals_exact(circle, 0.0) and len(same.exterior.coords) - 1 == 200
    box = Polygon([(0, 0), (20, 0), (20, 10), (0, 10)])
    oriel = box.union(Polygon([(8, 10), (8.5, 10), (8.5, 13), (8, 13)]))  # 0.5 m wide, 3 m out (1.5 m2), no facade points
    kept, report = remove_notches(oriel)
    assert report["notches"] == 0 and report.get("kept_long_spikes") == 1 and abs(kept.area - oriel.area) < 1e-9
    stub = box.union(Polygon([(8, 10), (8.4, 10), (8.4, 10.5), (8, 10.5)]))  # 0.4 x 0.5 m spike: cut
    cut, report = remove_notches(stub)
    assert report["notches"] == 1 and cut.symmetric_difference(box).area < 1e-6


def test_straightness_tiebreak_never_overrides_a_clear_facade_fit():
    from types import SimpleNamespace

    from samcloud.buildings.reconstruct import CHOICE_FACADE_GAIN

    def model(ring):
        ring = np.asarray(ring, float)
        tris = [(0, k, k + 1) for k in range(1, len(ring) - 1)]
        return SimpleNamespace(vertices=np.c_[ring, np.zeros(len(ring))], faces=np.asarray(tris), face_roles=np.zeros(len(tris), dtype=np.uint8), rmse=0.05)

    rectangle = model([(0, 0), (20, 0), (20, 10), (0, 10)])
    jagged = model([(0, 0), (10, 0), (10, -0.4), (10.5, -0.4), (10.5, 0), (20, 0), (20, 10), (0, 10)])
    fit = {"roof_p90_m": 0.1, "roof_missing": 0.01}
    assert straightness_tiebreak(jagged, rectangle, {**fit, "facade": 0.31 + CHOICE_FACADE_GAIN}, {**fit, "facade": 0.30}) is None
    assert straightness_tiebreak(jagged, rectangle, {**fit, "facade": 0.31}, {**fit, "facade": 0.30}) == "second"
    assert straightness_tiebreak(jagged, rectangle, {**fit, "facade": None}, {**fit, "facade": 0.30}) == "second"


def _shared_xy(first, second):
    shared = first.boundary.intersection(second.boundary)
    return np.asarray([c for part in getattr(shared, "geoms", [shared]) for c in part.coords])


@pytest.mark.parametrize(("base", "tooth"), [(4.3, 4.6), (4.45, 5.35)])  # deep teeth: the line is > max_mean_shift_m off on average
def test_height_step_near_the_plane_intersection_is_straight_not_raster_teeth(base, tooth):
    """The boundary runs 0.3-0.5 m beside the plane intersection: near enough to be tried as a ridge, too far (on average) to
    be moved there.  It is a height step then and gets a straight line, never the raster teeth."""
    south, north = _plane((0.0, 0.5), 5.0), _plane((0.0, -0.5), 9.0)  # intersection y = 4
    x = np.arange(0.0, 24.01, 1.0)
    y = np.where(np.arange(len(x)) % 5 == 3, tooth, base)  # a tooth every 5 m
    teeth = list(zip(x.tolist(), y.tolist(), strict=True))
    cells = [Polygon([(0.0, 0.0), (24.0, 0.0), *teeth[::-1]]), Polygon([*teeth, (24.0, 9.0), (0.0, 9.0)])]
    result, report = straighten_partition(cells, [1, 2], [south, north], None)
    edge = _shared_xy(*result)
    assert len(np.unique(edge.round(6), axis=0)) == 2  # one straight line between the two outline nodes
    assert edge[:, 1].min() > base - 0.1 and edge[:, 1].max() < tooth
    assert report["applied"] and report["reverted"] == 0, report
    assert report["ridge_chains"] == 1 and report["ridges_as_steps"] == 1


def _roof_with_measured_teeth():
    """A 24 m x 129 m roof whose step edge has teeth that the measured points confirm (real small bays, 0.8 m deep)."""
    planes = [_plane((0.0, 0.5), 5.0), _plane((0.0, -1.0), 11.0)]  # intersection y = 4
    x = np.arange(0.0, 24.01, 1.0)
    edge = list(zip(x.tolist(), np.where(np.arange(len(x)) % 5 == 3, 5.25, 4.45).tolist(), strict=True))
    cells = [Polygon([(0.0, -60.0), (24.0, -60.0), *edge[::-1]]), Polygon([*edge, (24.0, 69.0), (0.0, 69.0)])]
    xy = np.stack(np.meshgrid(np.arange(0.1, 24.0, 0.2), np.arange(-59.9, 69.0, 0.2)), -1).reshape(-1, 2)
    south = straighten._cell_membership(cells, xy) == 0
    return cells, planes, np.column_stack((xy, np.where(south, 5.0 + 0.5 * xy[:, 1], 11.0 - xy[:, 1])))


def _raised_patches(before, after, planes, xyz):
    first, second = (straighten._residuals(cells, np.array([1, 2]), planes, xyz, 0.2)[1] for cells in (before, after))
    return straighten.local_rises(first, second, xyz, 0.2, np.ones(len(xyz), dtype=bool))


def test_local_guard_takes_back_a_line_that_raises_a_part_of_the_roof(monkeypatch):
    """One line through real bays puts patches of the roof at a wrong height.  The mean error of the large roof does not
    show it; the local guard takes the edge back to a safer level."""
    cells, planes, xyz = _roof_with_measured_teeth()
    result, report = straighten_partition(cells, [1, 2], planes, None, dsm_xyz=xyz, resolution=0.2)
    assert report["applied"] and report["local_patches"] > 0 and report["local_patches_left"] == 0
    assert not _raised_patches(cells, result, planes, xyz)
    monkeypatch.setattr(straighten, "local_rises", lambda *_args: [])
    unguarded, _report = straighten_partition(cells, [1, 2], planes, None, dsm_xyz=xyz, resolution=0.2)
    monkeypatch.undo()
    assert _raised_patches(cells, unguarded, planes, xyz)  # the mean guard alone lets it through


def test_roof_variant_with_a_locally_wrong_height_does_not_replace_the_other():
    cells, planes, xyz = _roof_with_measured_teeth()
    line = [Polygon([(0.0, -60.0), (24.0, -60.0), (24.0, 4.5), (0.0, 4.5)]), Polygon([(0.0, 4.5), (24.0, 4.5), (24.0, 69.0), (0.0, 69.0)])]

    def candidate(shapes):
        labels = SimpleNamespace(labels=np.array([1, 2]))
        return SimpleNamespace(cells=shapes), labels, planes, xyz, None, None, None, {"status": "ok"}

    assert _rises_locally(candidate(cells), candidate(line), 0.2)
    assert not _rises_locally(candidate(line), candidate(cells), 0.2)


def test_noding_overlap_does_not_leave_the_whole_building_in_raster_teeth():
    """A corner of the inner cell lies 4 cm beside the edge of the two outer ones: snapping it onto that edge makes the
    cells overlap, which no reverted chain repairs.  The next attempt nodes finer and straightens the building."""
    from shapely.ops import unary_union

    x = np.arange(0.0, 10.01, 1.0)
    teeth = [(float(a), 4.0 + (0.1 if k % 2 else -0.1)) for k, a in enumerate(x)]
    top = Polygon([*teeth, (10.0, 8.0), (0.0, 8.0)])
    middle = Polygon([(0.0, 0.0), (10.0, 0.0), *teeth[::-1]])
    inner = Polygon([(3.0, -4.0), (7.0, -4.0), (7.0, -1.0), (5.0, -0.04), (3.0, -1.0)])
    lower = Polygon([(0.0, -4.0), (10.0, -4.0), (10.0, 0.0), (0.0, 0.0)]).difference(inner)
    cells = [top, middle, lower, inner]
    planes = [_plane((0.0, -0.5), 9.0), _plane((0.0, 0.1), 5.0), _plane((0.0, 0.0), 3.0), _plane((0.0, 0.0), 1.5)]
    coarse = dict(report={"applied": False, "chains": 0, "reverted": 0, "reason": ""}, node_tolerances=(0.05, 1e-6))
    straighten._straighten(cells, np.array([1, 2, 3, 4]), planes, None, straighten.straighten_settings(None), False, None, 0.1, **coarse)
    assert coarse["report"]["reason"] == straighten.UNREPAIRABLE  # the case under test
    result, report = straighten_partition(cells, [1, 2, 3, 4], planes, None, settings={"fine_noding": True})
    assert report["applied"], report
    assert len(np.unique(_shared_xy(result[0], result[1]).round(6), axis=0)) == 2
    assert abs(sum(cell.area for cell in result) - unary_union(result).area) < 1e-6


def test_chimney_body_of_tree_points_is_a_crown():
    rng = np.random.default_rng(5)
    crown = np.c_[rng.uniform(-0.12, 0.12, (100, 2)), rng.uniform(6.0, 7.0, 100)]
    item = {"center": [0.0, 0.0], "profile": "circle", "width": 0.26, "depth": 0.2, "rotation": 0.0, "top_z": 7.0, "rise_m": 1.0}
    assert drop_floating_chimneys([item], crown, np.r_[np.full(70, TREE), np.full(30, BUILDING)]) == ([], 1)
    kept, dropped = drop_floating_chimneys([item], crown, np.r_[np.full(30, TREE), np.full(70, BUILDING)])
    assert dropped == 0 and len(kept) == 1  # a branch beside a real chimney does not remove it
