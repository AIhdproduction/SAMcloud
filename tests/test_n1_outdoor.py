# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""N1 outdoor: facade window hosts, wall settling, roof choice."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import Delaunay

from shapely.geometry import LineString, Point, box

from samcloud.buildings import roof_choice
from samcloud.bim.core.model import CurbElement, CurbParams
from samcloud.drone import contracts as c
from samcloud.drone.run_environment import _clip_elements
from samcloud.buildings.facades import facade_surfaces
from samcloud.environment.curbs import measured_curb_levels
from samcloud.outdoor_model.civil import build_civil_elements
from samcloud.outdoor_model.terrain import settle_terrain_at_site_walls
from samcloud.terrain.steps import detect_steps
from samcloud.terrain.tin import build_labeled_tin, tin_sampler


def _walls(*segments, z=6.0):
    vertices, faces = [], []
    for a, b in segments:
        n = len(vertices)
        vertices += [(*a, 0.0), (*b, 0.0), (*b, z), (*a, z)]
        faces += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return SimpleNamespace(building_id=1, vertices=np.array(vertices), faces=np.array(faces), face_roles=np.ones(len(faces), int))


def test_walls_far_from_the_origin_are_hosts_only_on_their_own_plane():
    # 2 degrees apart, plane offsets equal at the frame origin, 2.4 m apart 70 m away
    a = np.array([70.0, 0.0])
    t = np.radians(2.0)
    far = np.array([70.0 * np.cos(t), 70.0 * np.sin(t)])
    step = np.array([np.cos(t), np.sin(t)]) * 10
    model = _walls((tuple(a), tuple(a + [10, 0])), (tuple(far), tuple(far + step)))
    surfaces = facade_surfaces(model, [])
    assert len(surfaces) == 2
    for s in surfaces:
        normal = np.array([-s.direction_xy[1], s.direction_xy[0]])
        assert np.abs((model.vertices[model.faces[list(s.face_indices)].ravel(), :2] - s.origin_xy) @ normal).max() < 0.1


def test_coplanar_wall_pieces_stay_one_host():
    model = _walls(((70.0, 5.0), (76.0, 5.0)), ((76.0, 5.02), (82.0, 5.02)))
    assert len(facade_surfaces(model, [])) == 1


def _roof(*polygons):
    """A flat model whose roof faces are fans of the given plan polygons at their heights."""
    vertices, faces = [], []
    for ring, z in polygons:
        n = len(vertices)
        vertices += [(x, y, z) for x, y in ring]
        faces += [(n, n + i, n + i + 1) for i in range(1, len(ring) - 1)]
    return SimpleNamespace(vertices=np.array(vertices, float), faces=np.array(faces), face_roles=np.full(len(faces), 2))


def _dsm(z=6.0):
    x, y = np.meshgrid(np.arange(0.05, 10, 0.1), np.arange(0.05, 6, 0.1))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])


def test_difficult_roof_takes_the_calmer_model_only_when_it_is_not_worse():
    settings = roof_choice.settings_of(None)
    teeth = [(0, 0), (10, 0), (10, 6)] + [(10 - 0.4 * i, 6.0 - 0.3 * (i % 2)) for i in range(1, 25)] + [(0, 6)]
    jagged, straight = _roof((teeth, 6.0)), _roof(([(0, 0), (10, 0), (10, 6), (0, 6)], 6.0))
    region = box(0, 0, 10, 6)
    a, b = roof_choice.measure(jagged, _dsm(), region), roof_choice.measure(straight, _dsm(), region)
    assert roof_choice.difficult(a, settings) and not roof_choice.difficult(b, settings)
    assert roof_choice.second_is_better(a, b, settings) and not roof_choice.second_is_better(b, a, settings)
    # calm but half a metre high, or half as large: rejected
    high = roof_choice.measure(_roof(([(0, 0), (10, 0), (10, 6), (0, 6)], 6.5)), _dsm(), region)
    half = roof_choice.measure(_roof(([(0, 0), (5, 0), (5, 6), (0, 6)], 6.0)), _dsm(), region)
    assert not roof_choice.second_is_better(a, high, settings) and not roof_choice.second_is_better(a, half, settings)
    # calm but reaching 3 m over nothing: rejected
    wide = roof_choice.measure(_roof(([(0, 0), (13, 0), (13, 6), (0, 6)], 6.0)), _dsm(), box(0, 0, 13, 6))
    assert not roof_choice.second_is_better(a, wide, settings)


def _settling(surface, *, evidence=None):
    """Main settling, settling with the measured ground, and the input mesh; a 2 m wall at x = 0, foot 1.0, top 3.0."""
    x, y = np.meshgrid(np.r_[-2.0:-0.01:0.25, -0.02, 0.02, 0.25:2.01:0.25], np.arange(-1.0, 1.01, 0.25))
    v = np.column_stack((x.ravel(), y.ravel(), surface(x.ravel(), y.ravel())))
    t = Delaunay(v[:, :2]).simplices
    wall = SimpleNamespace(evidence=evidence, params=SimpleNamespace(
        axis=[(0.0, -1.0), (0.0, 1.0)], footprint=[(-0.02, -1.0), (0.02, -1.0), (0.02, 1.0), (-0.02, 1.0)],
        base_z=1.0, top_z=3.0, base_z_axis=None, top_z_axis=None))
    free, _ = settle_terrain_at_site_walls(v, t, [wall])
    held, _ = settle_terrain_at_site_walls(v, t, [wall], ground=lambda xy: surface(xy[:, 0], xy[:, 1]))
    return v, free, held


def test_wall_settling_continues_the_ground_up_to_a_real_retaining_wall():
    # 1.0 m in front, 3.0 m behind; the raster cells at the wall edge blend both levels
    v, free, held = _settling(lambda x, y: np.interp(x, [-0.3, 0.3], [1.0, 3.0]))
    behind = (v[:, 0] > 0) & (np.abs(v[:, 1]) < 0.9)
    front = (v[:, 0] < 0) & (np.abs(v[:, 1]) < 0.9)
    assert v[behind, 2].min() < 2.1  # the blended edge
    assert held[behind, 2].min() > 2.9 and held[front, 2].max() < 1.05
    assert np.allclose(held, free, atol=0.1)


def test_wall_settling_keeps_an_outside_stair_beside_its_flank_wall():
    # a 35 degree stair climbing along and away from the wall; the site step measured the top of the flank wall beside it
    v, free, held = _settling(lambda x, y: 1.4 + 0.5 * y + 0.7 * np.maximum(x, 0.0), evidence={"ground_right_z": [2.9, 2.9]})
    inside = np.abs(v[:, 1]) < 0.9
    assert (free - v)[inside, 2].max() > 1.0
    assert (held - v)[inside, 2].max() <= 0.1 + 1e-9


def _lone(z, triangles):
    """Largest height by which one vertex stands above or below all its neighbours."""
    out = 0.0
    for i in range(len(z)):
        near = np.setdiff1d(triangles[(triangles == i).any(axis=1)], i)
        out = max(out, z[i] - z[near].max(), z[near].min() - z[i])
    return out


def test_wall_settling_leaves_no_lone_vertex_between_measured_and_unmeasured_ground():
    surface = lambda x, y: 1.4 + 0.5 * y + 0.7 * np.maximum(x, 0.0)
    x, y = np.meshgrid(np.r_[-2.0:-0.01:0.25, -0.02, 0.02, 0.25:2.01:0.25], np.arange(-1.0, 1.01, 0.25))
    v = np.column_stack((x.ravel(), y.ravel(), surface(x.ravel(), y.ravel())))
    t = Delaunay(v[:, :2]).simplices
    wall = SimpleNamespace(evidence={"ground_right_z": [2.9, 2.9]}, params=SimpleNamespace(
        axis=[(0.0, -1.0), (0.0, 1.0)], footprint=[(-0.02, -1.0), (0.02, -1.0), (0.02, 1.0), (-0.02, 1.0)],
        base_z=1.0, top_z=3.0, base_z_axis=None, top_z_axis=None))

    def ground(xy):  # one raster hole on the stair at (0.25, 0)
        hole = np.hypot(xy[:, 0] - 0.25, xy[:, 1]) < 0.05
        return np.where(hole, np.nan, surface(xy[:, 0], xy[:, 1]))

    out, _ = settle_terrain_at_site_walls(v, t, [wall], ground=ground)
    hole = np.flatnonzero(np.hypot(v[:, 0] - 0.25, v[:, 1]) < 0.05)
    assert len(hole) == 1 and settle_terrain_at_site_walls(v, t, [wall])[0][hole, 2] - v[hole, 2] > 0.5  # the wall alone lifts it
    near = np.setdiff1d(t[(t == hole[0]).any(axis=1)], hole)
    assert out[hole[0], 2] - out[near, 2].max() <= 0.1 + 1e-3
    assert _lone(out[:, 2], t) < 0.3


def _street(rise_at, length=12.0, sides=(c.ROAD, c.SIDEWALK), gap=None, seed=3):
    """Cloud: road at z = 0 (y < 0), kerb stone y 0..0.12, sidewalk behind it at ``rise_at(x)``; no points for x in ``gap``."""
    rng = np.random.default_rng(seed)
    parts = []
    for n, y0, y1, level, cls in ((9000, -1.5, 0.0, lambda x: 0 * x, sides[0]), (2000, 0.0, 0.12, rise_at, c.CURB), (9000, 0.12, 1.5, rise_at, sides[1])):
        x, y = rng.uniform(0, length, n), rng.uniform(y0, y1, n)
        parts.append((np.column_stack([x, y, level(x) + rng.normal(0, 0.004, n)]), np.full(n, cls, np.uint16)))
    xyz, classes = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    keep = np.ones(len(xyz), bool) if gap is None else ~((xyz[:, 0] > gap[0]) & (xyz[:, 0] < gap[1]))
    return c.PointSet(xyz=xyz[keep], classes=classes[keep])


def _curb(top=0.22, foot=0.05):
    """A detected axis whose own heights are wrong (class points on moss and in the gutter)."""
    x = np.linspace(0.0, 12.0, 25)
    return c.CurbAxis(4, np.column_stack([x, 0 * x, 0 * x + top]), foot_z=0 * x + foot, road_side=-1)


_REGIONS = {"road": [box(0, -1.5, 12, 0)], "sidewalk": [box(0, 0, 12, 1.5)]}


def _at(run, x):
    order = np.argsort(run.xy[:, 0])
    return np.interp(x, run.xy[order, 0], run.z_top[order]), np.interp(x, run.xy[order, 0], run.z_bottom[order])


def test_curb_step_takes_top_and_gutter_from_one_profile_and_main_heights_without_one():
    ps, curb = _street(lambda x: 0 * x + 0.10, gap=(7.0, 12.0)), _curb()
    levels = measured_curb_levels(ps, [curb])
    runs = detect_steps(_REGIONS, lambda xy: 0.1 * (np.asarray(xy)[:, 1] > 0), curbs=[curb], curb_levels=levels)
    (run,) = [r for r in runs if r.source == "curb"]
    top, foot = _at(run, [1.0, 3.0, 6.0])
    assert np.abs(top - 0.10).max() < 0.01 and np.abs(foot).max() < 0.01
    top, foot = _at(run, [9.0, 11.0])  # not measured there: the axis heights as before
    assert np.allclose(top, 0.22) and np.allclose(foot, 0.05)


def test_no_curb_profile_beside_a_wall_or_with_one_side_only():
    curb = _curb()
    _, left, right = measured_curb_levels(_street(lambda x: 0 * x + 0.8), [curb])[4]
    assert not np.isfinite(left).any() and not np.isfinite(right).any()
    ps = _street(lambda x: 0 * x + 0.1, sides=(c.ROAD, c.SIDEWALK))
    one_sided = c.PointSet(xyz=ps.xyz[ps.classes == c.ROAD], classes=ps.classes[ps.classes == c.ROAD])
    assert not np.isfinite(measured_curb_levels(one_sided, [curb])[4][1]).any()


def test_a_bank_behind_the_stone_is_not_the_curb_top():
    _, left, _ = measured_curb_levels(_street(lambda x: 0 * x + 0.30), [_curb(top=0.08, foot=0.0)])[4]
    assert not np.isfinite(left).any()


def test_a_lowered_crossing_reaches_the_curb_element_and_its_gutter_lies_on_the_road():
    ramp = lambda x: np.interp(x, [0, 4, 5, 7, 8, 12], [0.14, 0.14, 0.0, 0.0, 0.14, 0.14])  # noqa: E731
    ps, curb = _street(ramp), _curb(top=0.12)
    sampler = lambda xy: np.where(np.asarray(xy)[:, 1] > 0, ramp(np.asarray(xy)[:, 0]), 0.0)  # noqa: E731
    runs = detect_steps(_REGIONS, sampler, curbs=[curb], curb_levels=measured_curb_levels(ps, [curb]))
    assert len([r for r in runs if r.source == "curb"]) == 2  # no step on the flush crossing
    x, y = np.meshgrid(np.arange(0.1, 12, 0.5), np.r_[-1.4:0:0.35, 0.2:1.5:0.35])
    xy = np.column_stack([x.ravel(), y.ravel()])
    tin = build_labeled_tin(np.column_stack([xy, sampler(xy)]), regions=_REGIONS, dtm_sampler=sampler, steps=runs)
    surface = tin_sampler(tin)
    outline = LineString([(0, 0), (12, 0)])
    elements, _ = build_civil_elements([curb], [], [], config=c.load_drone_config(), surface=surface, pavement=box(0, -1.5, 12, 1.5), outline=outline)
    (element,) = elements
    axis, foot = np.asarray(element.params.axis), np.asarray(element.params.foot_z)
    reveal = np.interp([2.0, 6.0, 10.0], axis[:, 0], axis[:, 2] - foot)
    assert np.abs(reveal - [0.14, 0.0, 0.14]).max() < 0.02
    gutter = np.asarray(element.params.gutter_axis)
    assert np.abs(gutter[:, 2] - surface(gutter[:, :2] + [0.0, -0.1])).max() < 0.01


def test_a_curb_on_the_processing_boundary_is_not_cut_into_pieces():
    x = np.linspace(0.0, 12.0, 49)
    axis = [(float(a), float(0.004 * (-1) ** i), 0.1) for i, a in enumerate(x)]  # on the boundary y = 0 up to rounding
    curb = CurbElement(id="curb-1", params=CurbParams(axis=axis, foot_z=[0.0] * len(axis), road_side=-1, width=0.12, height=0.25,
                                                      gutter_width=0.3, gutter_axis=[(a, 0.0, 0.0) for a, _, _ in axis]))
    counts = Counter()
    (kept,) = _clip_elements([curb], box(-1, -5, 13, 0), counts)
    assert kept.params.gutter_axis is not None and not counts
    (cut,) = _clip_elements([curb], box(-1, -5, 6, 1), counts)
    assert max(p[0] for p in cut.params.axis) <= 6.0 + 1e-9 and counts["curbs_clipped"] == 1
