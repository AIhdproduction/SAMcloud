# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Fence bottoms follow the terrain where nothing carries them; the pavement continues under parked vehicles."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from samcloud.drone import contracts as c
from samcloud.environment import pavement as pv
from samcloud.outdoor_model.site_walls import build_site_elements, fence_features

RNG = np.random.default_rng(11)


# ---------------------------------------------------------------------------------------------------------- fences

def _slope(xy):
    return 0.1 * np.asarray(xy, float).reshape(-1, 2)[:, 0]


def _spiky(xy):
    """Slope with a 0.4 m wide, 0.8 m high ridge along the axis (a TIN spike next to the true ground) on x 8..14."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    ridge = (np.abs(xy[:, 1] - 5.0) < 0.2) & (xy[:, 0] > 8.0) & (xy[:, 0] < 14.0)
    return 0.1 * xy[:, 0] + np.where(ridge, 0.8, 0.0)


def _fence(ground, *, low_from: float = 0.6, extra=(), extra_classes=(), x1: float = 20.0):
    n = int(x1 * 120)
    x = RNG.uniform(0.0, x1, n)
    xyz = np.column_stack([x, 5.0 + RNG.normal(0, 0.01, n), 0.1 * x + RNG.uniform(low_from, low_from + 0.8, n)])  # bottom hidden: lowest points low_from up
    allxyz = np.vstack([xyz, *extra]) if extra else xyz
    classes = np.concatenate([np.full(n, c.FENCE), *extra_classes]).astype(np.uint16)
    feats = fence_features(c.PointSet(xyz=allxyz, classes=classes), ground)
    elements, _qa = build_site_elements([], feats)
    return elements


def _gaps(fence, true_ground):
    axis, bottom = np.asarray(fence.params.axis, float), np.asarray(fence.params.bottom_z, float)
    dist = np.r_[0.0, np.cumsum(np.hypot(*np.diff(axis[:, :2], axis=0).T))]
    st = np.linspace(0.0, dist[-1], 80)
    xy = np.column_stack([np.interp(st, dist, axis[:, 0]), np.interp(st, dist, axis[:, 1])])
    return np.interp(st, dist, bottom) - true_ground(xy)


def test_fence_over_sloped_terrain_stands_on_it():
    elements = _fence(_slope)
    assert len(elements) == 1
    assert np.all(_gaps(elements[0], _slope) <= 0.1)


def test_fence_does_not_float_on_a_narrow_terrain_spike():
    elements = _fence(_spiky)
    assert len(elements) == 1
    assert np.all(_gaps(elements[0], _slope) <= 0.1)       # the true ground is the slope, not the ridge


def test_fence_on_a_wall_keeps_its_bottom():
    n = 6000
    wall = np.column_stack([RNG.uniform(0, 20, n), 5.0 + RNG.normal(0, 0.02, n), RNG.uniform(0.05, 1.45, n)])
    wall[:, 2] += 0.1 * wall[:, 0]
    elements = _fence(_slope, low_from=1.5, extra=(wall,), extra_classes=(np.full(n, c.SITE_WALL),))
    assert len(elements) == 1
    assert np.median(_gaps(elements[0], _slope)) > 1.0


# ------------------------------------------------------------------------------------------------------- pavement

def _pp(kind: str, poly, pid: int = 0) -> c.PavementPolygon:
    return c.PavementPolygon(pavement_id=pid, kind=kind, polygon=poly, evidence=c.Evidence(points=100), status="ok")


def test_gap_at_the_road_edge_is_closed_with_the_road():
    road = box(0, 0, 30, 8).difference(box(10, 5, 14.5, 8.0001))       # car bite on the edge: road on three sides
    out = pv.close_object_gaps([_pp("road", road)], [box(9.9, 4.9, 14.6, 8.1)])
    assert len(out) == 1 and out[0].polygon.is_valid and not out[0].polygon.interiors
    assert out[0].polygon.contains(box(10.2, 5.2, 14.3, 7.8))


def test_hole_inside_the_road_is_closed():
    road = Polygon(box(0, 0, 30, 8).exterior, [box(10, 3, 14.5, 5).exterior.coords])
    out = pv.close_object_gaps([_pp("road", road)], [box(9.9, 2.9, 14.6, 5.1)])
    assert not out[0].polygon.interiors and out[0].polygon.contains(box(10, 3, 14.5, 5))


def test_gap_takes_the_kind_of_its_neighbour_and_a_car_on_grass_stays_open():
    sidewalk = box(0, 8.1, 30, 10)
    out = pv.close_object_gaps([_pp("sidewalk", sidewalk)], [box(10, 7.6, 14, 8.7), box(10, 20, 14, 22)])
    assert [p.kind for p in out] == ["sidewalk"]
    assert out[0].polygon.contains(box(10.1, 7.7, 13.9, 8.1))        # the vehicle in front of the sidewalk: no gap
    assert not out[0].polygon.intersects(box(10, 20, 14, 22))        # a vehicle far from any pavement is no pavement


def _rect(x0, y0, x1, y1, code, holes=(), dz=0.0, density=250):
    n = int((x1 - x0) * (y1 - y0) * density)
    xy = np.column_stack([RNG.uniform(x0, x1, n), RNG.uniform(y0, y1, n)])
    for hx0, hy0, hx1, hy1 in holes:
        xy = xy[~((xy[:, 0] > hx0) & (xy[:, 0] < hx1) & (xy[:, 1] > hy0) & (xy[:, 1] < hy1))]
    return np.column_stack([xy, np.full(len(xy), dz)]), np.full(len(xy), code, dtype=np.uint16)


def test_road_is_continuous_under_a_vehicle_at_its_edge():
    car = (8.0, 6.2, 12.5, 8.0)                                         # 4.5 x 1.8 m, on the road edge (road y 0..8)
    parts = [_rect(0, 0, 30, 8, c.ROAD, holes=[car]), _rect(*car, 91, dz=1.5), _rect(0, 8.5, 30, 14, c.GROUND)]
    polys = pv.pavement_polygons(c.PointSet(xyz=np.vstack([p[0] for p in parts]), classes=np.concatenate([p[1] for p in parts])))
    road = unary_union([p.polygon for p in polys if p.kind == "road"])
    assert road.contains(box(8.2, 6.4, 12.3, 7.8))
    assert not any(Polygon(h).intersects(box(*car)) for p in polys if p.kind == "road" for g in getattr(p.polygon, "geoms", [p.polygon]) for h in g.interiors)
