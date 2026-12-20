# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ground surface holes, hidden pavement islands and continuous fences (outdoor, synthetic data, no project files)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import Delaunay
from shapely.geometry import Polygon, box

from samcloud.drone import contracts as c
from samcloud.environment.pavement import absorb_hidden_islands
from samcloud.outdoor_model.site_walls import build_site_elements, fence_features
from samcloud.outdoor_model.terrain import STRUCTURE_LAYER, build_terrain_elements, terrain_dxf_entities
from samcloud.terrain.holes import close_surface_holes, hole_settings, surface_holes

RNG = np.random.default_rng(7)


def _tin_with_hole(hole: Polygon, size: float = 30.0, step: float = 0.5) -> c.LabeledTin:
    """Flat jittered grid TIN (z = 0.01 x) without the triangles inside ``hole``."""
    g = np.arange(0.0, size + 1e-9, step)
    xx, yy = np.meshgrid(g, g)
    xy = np.column_stack([xx.ravel(), yy.ravel()]) + RNG.normal(0, 0.02, (xx.size, 2))
    tri = Delaunay(xy).simplices
    centres = xy[tri].mean(axis=1)
    from shapely import contains_xy

    keep = ~contains_xy(hole.buffer(0.3), centres[:, 0], centres[:, 1])
    tri = tri[keep]
    vertices = np.column_stack([xy, 0.01 * xy[:, 0]])
    return c.LabeledTin(vertices=vertices, triangles=tri.astype(np.int64), labels=np.zeros(len(tri), dtype=np.uint8))


def _points_in(poly: Polygon, n: int, z: tuple[float, float], cls: int) -> tuple[np.ndarray, np.ndarray]:
    xmin, ymin, xmax, ymax = poly.bounds
    xy = np.column_stack([RNG.uniform(xmin + 0.37, xmax - 0.37, n), RNG.uniform(ymin + 0.37, ymax - 0.37, n)])
    zz = RNG.uniform(z[0], z[1], n) + 0.01 * xy[:, 0]
    return np.column_stack([xy, zz]), np.full(n, cls, dtype=np.uint16)


@pytest.mark.parametrize("cls, z, area_side, verdict", [
    (180, (2.5, 4.5), 5.13, "structure"),     # 26 m2 stack several metres high: marked, stays open
    (c.BUILDING, (3.0, 9.0), 5.13, "building"),  # building: stays open, the building model covers it
    (91, (0.3, 1.9), 5.13, "close"),           # parked vehicle: the ground continues under it
    (180, (2.5, 4.5), 1.63, "close"),          # small hole: always closed
])
def test_surface_hole_verdicts(cls, z, area_side, verdict):
    hole = box(10.11, 10.07, 10.11 + area_side, 10.07 + area_side)
    tin = _tin_with_hole(hole)
    before = surface_holes(tin)
    assert len(before) == 1
    xyz, classes = _points_in(hole, 4000, z, cls)
    report = close_surface_holes(tin, c.PointSet(xyz=xyz, classes=classes), config={})
    after = surface_holes(tin)
    if verdict == "close":
        assert report["closed"] == 1 and not after
        assert report["triangles_added"] > 0
        assert len(tin.labels) == len(tin.triangles)
    else:
        assert len(after) == 1 and abs(after[0].area - before[0].area) < 1e-6
        assert report[{"structure": "structures", "building": "buildings"}[verdict]] == 1
    candidates = getattr(tin, "structure_candidates", [])
    assert (len(candidates) == 1) == (verdict == "structure")
    if candidates:
        item = candidates[0]
        assert item["area_m2"] > 10 and 2.0 < item["height_m"] < 5.0 and len(item["outline"]) >= 4


def test_structure_candidates_reach_the_terrain_element_and_the_dxf():
    hole = box(10.11, 10.07, 15.24, 15.2)
    tin = _tin_with_hole(hole)
    xyz, classes = _points_in(hole, 4000, (2.5, 4.5), 180)
    close_surface_holes(tin, c.PointSet(xyz=xyz, classes=classes), config={})
    elements, qa = build_terrain_elements(tin, config={})
    assert elements[0].params.structure_candidates and elements[0].evidence["structure_candidates"] == 1
    assert any("structure" in entry.reason for entry in qa)
    frame = c.LocalFrame((2600000.0, 1200000.0, 400.0))
    entities, _info = terrain_dxf_entities(elements, frame, config={})
    marks = entities[STRUCTURE_LAYER]
    assert {e["type"] for e in marks} == {"lwpolyline", "text"}
    assert marks[0]["points"][0][0] > 2600000.0


def test_hole_step_switch_and_defaults():
    assert hole_settings({"terrain": {"holes": False}})["enabled"] is False
    tin = _tin_with_hole(box(10.11, 10.07, 15.24, 15.2))
    n = len(tin.triangles)
    report = close_surface_holes(tin, None, config={"terrain": {"holes": {"enabled": False}}})
    assert report["closed"] == 0 and len(tin.triangles) == n


def _pp(kind: str, poly: Polygon, pid: int) -> c.PavementPolygon:
    return c.PavementPolygon(pavement_id=pid, kind=kind, polygon=poly, evidence=c.Evidence(points=10), status="ok")


def test_hidden_island_takes_the_surrounding_pavement_visible_island_stays():
    road = box(0, 0, 40, 10).difference(box(10.05, 3.05, 12.95, 5.95)).difference(box(25.05, 3.05, 27.95, 5.95))
    hidden_island = _pp("sidewalk", box(10.1, 3.1, 12.9, 5.9), 2)     # under a parked group of vehicles
    visible_island = _pp("sidewalk", box(25.1, 3.1, 27.9, 5.9), 3)    # a real traffic island
    hidden = box(9.8, 2.8, 13.2, 6.2)
    report: dict = {}
    out = absorb_hidden_islands([_pp("road", road, 1), hidden_island, visible_island], hidden, report=report)
    kinds = sorted((p.kind, round(p.polygon.area)) for p in out)
    assert report["islands_absorbed"] == 1
    assert ("sidewalk", 8) in kinds and len(out) == 2
    road_out = next(p for p in out if p.kind == "road").polygon
    assert road_out.contains(box(10.5, 3.5, 12.5, 5.5))   # the road continues under the vehicles


def test_car_shaped_hole_of_a_road_is_filled_but_not_a_visible_hole():
    road = Polygon(box(0, 0, 40, 10).exterior, [box(5, 3, 9.5, 5).exterior.coords, box(20, 3, 24, 7).exterior.coords])
    report: dict = {}
    out = absorb_hidden_islands([_pp("road", road, 1)], box(4.8, 2.8, 9.7, 5.2), report=report)
    assert report["holes_filled"] == 1 and len(out[0].polygon.interiors) == 1


# ---------------------------------------------------------------------------------------------------------- fences

def _fence_points(x0: float, x1: float, *, top: float = 1.2, low_from: float = 0.0, y: float = 5.0, n_per_m: int = 120):
    n = int((x1 - x0) * n_per_m)
    x = RNG.uniform(x0, x1, n)
    z = RNG.uniform(low_from, top, n)
    return np.column_stack([x, y + RNG.normal(0, 0.01, n), z])


def _flat(xy):
    return np.zeros(len(np.asarray(xy).reshape(-1, 2)))


def _config(**fence):
    cfg = c.load_drone_config()
    cfg["site"]["fence"].update({"terrain_radius_m": 0.0, **fence})
    return cfg


def _run(parts, extra=(), extra_classes=(), **fence):
    xyz = np.vstack([*parts, *extra]) if extra else np.vstack(parts)
    classes = np.concatenate([np.full(sum(len(p) for p in parts), c.FENCE), *extra_classes]).astype(np.uint16)
    report: dict = {}
    feats = fence_features(c.PointSet(xyz=xyz, classes=classes), _flat, config=_config(**fence), report=report)
    elements, _qa = build_site_elements([], feats, config=_config(**fence))
    return elements, report


def test_fence_hidden_at_the_bottom_stands_on_the_terrain_with_one_height():
    # lower part hidden (parked vans) between x 6 and 14, a 1.5 m hole in the point cover at x 18
    parts = [_fence_points(0, 6), _fence_points(6, 14, low_from=0.7), _fence_points(14, 18), _fence_points(19.5, 25)]
    elements, report = _run(parts)
    assert len(elements) == 1, report
    fence = elements[0]
    bottom = np.asarray(fence.params.bottom_z)
    top = np.asarray(fence.params.axis)[:, 2]
    assert np.all(np.abs(bottom) < 0.05)                 # no gap under the fence
    assert np.ptp(top - bottom) < 0.05 and 1.0 < np.median(top - bottom) < 1.3   # one height per run
    assert report["joined"] >= 1


def test_old_behaviour_keeps_the_floating_bottom_when_switched_off():
    parts = [_fence_points(0, 6), _fence_points(6, 14, low_from=0.7), _fence_points(14, 20)]
    elements, _ = _run(parts, bottom_to_terrain=False, uniform_height=False)
    bottom = np.concatenate([np.asarray(e.params.bottom_z) for e in elements])
    assert bottom.max() > 0.4


def test_gate_on_pavement_stays_open():
    parts = [_fence_points(0, 8), _fence_points(9.6, 18)]
    road = np.column_stack([RNG.uniform(8.0, 9.6, 3000), RNG.uniform(3.5, 6.5, 3000), RNG.normal(0, 0.01, 3000)])
    ground = np.column_stack([RNG.uniform(0, 18, 6000), RNG.uniform(3.5, 6.5, 6000), RNG.normal(0, 0.01, 6000)])
    ground = ground[(ground[:, 0] < 7.9) | (ground[:, 0] > 9.7)]
    elements, report = _run(parts, extra=(road, ground), extra_classes=(np.full(len(road), c.ROAD), np.full(len(ground), c.GROUND)))
    assert len(elements) == 2 and report["passages"] >= 1


def test_fence_on_a_wall_keeps_its_bottom():
    parts = [_fence_points(0, 10, top=2.0, low_from=1.0)]
    wall = np.column_stack([RNG.uniform(0, 10, 5000), 5.0 + RNG.normal(0, 0.02, 5000), RNG.uniform(0.05, 0.95, 5000)])
    elements, _ = _run(parts, extra=(wall,), extra_classes=(np.full(len(wall), c.SITE_WALL),))
    assert len(elements) == 1
    assert np.median(elements[0].params.bottom_z) > 0.8


def test_long_gap_is_bridged_only_behind_an_occluder():
    parts = [_fence_points(0, 8), _fence_points(12, 20)]
    elements, _ = _run(parts, bridge_collinear_m=0.0)
    assert len(elements) == 2                               # 4 m without reason: stays open (collinear bridging off)
    van = np.column_stack([RNG.uniform(8.0, 12.0, 4000), RNG.uniform(5.6, 7.4, 4000), RNG.uniform(0.3, 2.0, 4000)])
    elements, report = _run(parts, extra=(van,), extra_classes=(np.full(len(van), 91),), bridge_collinear_m=0.0)
    assert len(elements) == 1 and report["bridged"] == 1


def test_duplicate_parallel_trace_is_dropped():
    parts = [_fence_points(0, 20), _fence_points(5, 9, y=5.35)]
    elements, report = _run(parts)
    assert len(elements) == 1 and report["duplicates"] == 1
