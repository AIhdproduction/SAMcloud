# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""N1 outdoor: facade window hosts, wall settling, roof choice."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import Delaunay

from shapely.geometry import LineString, Point, box

from samcloud.buildings import roof_choice
from samcloud.drone import contracts as c
from samcloud.buildings.facades import facade_surfaces
from samcloud.outdoor_model.terrain import settle_terrain_at_site_walls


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
