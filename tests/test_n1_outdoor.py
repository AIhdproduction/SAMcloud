# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""N1 outdoor: facade window hosts, measured curb heights."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import Delaunay

from shapely.geometry import LineString, Point, box

from samcloud.buildings import roof_choice
from samcloud.drone import contracts as c
from samcloud.environment.topology import pull_to_curb_steps
from samcloud.buildings.facades import facade_surfaces
from samcloud.outdoor_model.terrain import settle_terrain_at_site_walls
from samcloud.environment import curbs as cb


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


def _street(rise_at, verge=True, noise=0.004, length=12.0, seed=3):
    """Road at z=0 (y<0), kerb stone class points at y 0..0.12, sidewalk behind at z=rise_at(x)."""
    rng = np.random.default_rng(seed)

    def block(n, y0, y1, level, cls):
        x, y = rng.uniform(0, length, n), rng.uniform(y0, y1, n)
        return np.column_stack([x, y, level(x) + rng.normal(0, noise, n)]), np.full(n, cls, np.uint16)

    parts = [block(6000, -1.5, 0.0, lambda x: 0 * x, c.ROAD), block(1500, 0.0, 0.12, rise_at, c.CURB)]
    if verge:
        parts.append(block(6000, 0.12, 1.5, rise_at, c.SIDEWALK))
    xyz = np.vstack([p[0] for p in parts])
    return c.PointSet(xyz=xyz, classes=np.concatenate([p[1] for p in parts]))


def _reveal(axis, x):
    order = np.argsort(axis.points[:, 0])
    return np.interp(x, axis.points[order, 0], (axis.points[:, 2] - axis.foot_z)[order])


def test_lowered_crossing_keeps_its_height_profile():
    ramp = lambda x: np.interp(x, [0, 4, 5, 7, 8, 12], [0.14, 0.14, 0.02, 0.02, 0.14, 0.14])  # noqa: E731
    (axis,) = cb.curb_axes(_street(ramp))
    assert np.abs(_reveal(axis, [2.0, 10.0]) - 0.14).max() < 0.02
    assert _reveal(axis, 6.0) < 0.04
    assert abs(_reveal(axis, 4.5) - 0.08) < 0.035  # sloped transition


def test_sidewalk_level_beats_outliers_on_the_stone():
    ps = _street(lambda x: 0 * x + 0.10)
    stone = np.flatnonzero(ps.classes == c.CURB)
    ps.xyz[stone[::5], 2] += 0.06  # moss / noise on top of the stone
    (axis,) = cb.curb_axes(ps)
    assert np.abs(_reveal(axis, [3.0, 6.0, 9.0]) - 0.10).max() < 0.02


def test_no_curb_without_evidence():
    flat = _street(lambda x: 0 * x, verge=False)
    keep = flat.classes == c.CURB  # class points alone, flat, nothing beside them
    assert cb.curb_axes(c.PointSet(xyz=flat.xyz[keep], classes=flat.classes[keep])) == []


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


def _strip(y0, y1, kind="road", x0=0.0, x1=20.0):
    return c.PavementPolygon(pavement_id=1, kind=kind, polygon=box(x0, y0, x1, y1), evidence=c.Evidence(points=1), status="ok")


def _axis(reveal, radius=None):
    x = np.linspace(2.0, 18.0, 17)
    y = np.zeros_like(x) if radius is None else np.sqrt(radius ** 2 - (x - 10.0) ** 2) - radius
    return SimpleNamespace(points=np.column_stack([x, y, np.full(17, 1.0)]), foot_z=np.full(17, 1.0 - reveal))


def test_outline_beside_a_measured_step_moves_onto_the_curb():
    moved = pull_to_curb_steps([_strip(-4.0, -0.35)], [_axis(0.1)])[0].polygon
    assert moved.is_valid and abs(moved.intersection(box(5, -1, 15, 1)).bounds[3]) < 1e-6
    assert moved.bounds[0] == 0.0 and moved.bounds[1] == -4.0  # ends and far edge stay
    curve = _axis(0.1, radius=30.0)
    bent = pull_to_curb_steps([_strip(-8.0, -1.0, x0=8, x1=12)], [curve], reach_m=1.2)[0].polygon
    assert LineString(curve.points[:, :2]).distance(Point(10, bent.intersection(LineString([(10, -3), (10, 1)])).bounds[3])) < 0.01


def test_no_pull_without_a_step_or_across_it():
    for curb, strip in ((_axis(0.0), _strip(-4.0, -0.35)),      # flush: no step measured
                        (_axis(0.6), _strip(-4.0, -0.35)),      # a wall, not a curb
                        (_axis(0.1), _strip(-4.0, -1.0)),       # too far
                        (_axis(0.1), _strip(-4.0, 4.0, x0=20.3, x1=30.0))):
        assert pull_to_curb_steps([strip], [curb])[0].polygon.equals(strip.polygon)


def test_wall_settling_leaves_measured_ground_and_fills_unmeasured_behind_the_wall():
    x, y = np.meshgrid(np.arange(-2.0, 2.01, 0.25), np.arange(-1.0, 1.01, 0.25))
    v = np.column_stack((x.ravel(), y.ravel(), 1.0 + 0.3 * x.ravel()))  # a slope (stair) crossed by a tall wall at x = 0
    t = Delaunay(v[:, :2]).simplices
    wall = SimpleNamespace(evidence=None, params=SimpleNamespace(
        axis=[(0.0, -1.0), (0.0, 1.0)], footprint=[(-0.02, -1.0), (0.02, -1.0), (0.02, 1.0), (-0.02, 1.0)],
        base_z=0.8, top_z=2.0, base_z_axis=None, top_z_axis=None))
    measured, _ = settle_terrain_at_site_walls(v, t, [wall], protect=np.ones(len(v), bool))
    assert np.abs(measured[:, 2] - v[:, 2]).max() <= 0.05 + 1e-9
    free, report = settle_terrain_at_site_walls(v, t, [wall])
    assert np.abs(free[:, 2] - v[:, 2]).max() > 0.2 and report["raised"] + report["lowered"] > 0
