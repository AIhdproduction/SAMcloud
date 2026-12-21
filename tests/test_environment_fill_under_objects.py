# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The ground under parked cars and other movable objects continues (road under a car on a road, etc.)."""
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from samcloud.drone import contracts as c
from samcloud.environment import curbs as cb
from samcloud.environment import pavement as pv

DENSITY = 300.0  # points per m2
VEHICLE = 91


def _rect(rng, x0, y0, x1, y1, code, z=lambda x, y: 0.02 * x + 0.01 * y, holes=(), dz=0.0):
    n = int((x1 - x0) * (y1 - y0) * DENSITY)
    xy = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    keep = np.ones(n, dtype=bool)
    for hx0, hy0, hx1, hy1 in holes:  # nothing seen there from above (hidden under an object)
        keep &= ~((xy[:, 0] > hx0) & (xy[:, 0] < hx1) & (xy[:, 1] > hy0) & (xy[:, 1] < hy1))
    xy = xy[keep]
    xyz = np.column_stack([xy, z(xy[:, 0], xy[:, 1]) + dz + rng.normal(0, 0.003, len(xy))])
    return xyz, np.full(len(xy), code, dtype=np.uint16)


def _car(rng, x0, y0, x1, y1, ground=lambda x, y: 0.02 * x + 0.01 * y):
    roof = _rect(rng, x0 + 0.03, y0 + 0.03, x1 - 0.03, y1 - 0.03, VEHICLE, z=ground, dz=1.5)
    return roof


def _ps(parts):
    return c.PointSet(xyz=np.vstack([p[0] for p in parts]), classes=np.concatenate([p[1] for p in parts]))


CAR = (8.03, 3.07, 12.53, 4.87)   # 4.5 m x 1.8 m parked car (8.1 m2)


def _road_scene(rng, car=CAR, base=c.ROAD):
    """30 m x 8 m road (or other surface) with a car; terrain (ground class) above y = 8.5."""
    return [_rect(rng, 0.03, 0.07, 30.03, 8.07, base, holes=[car]), _car(rng, *car),
            _rect(rng, 0.03, 8.57, 30.03, 14.07, c.GROUND)]


def _config(enabled=True):
    return {"pavement": {"fill_under_objects": {"enabled": enabled}}, "curb": {"bridge_under_objects": {"enabled": enabled}}}


def _holes(polys, kind):
    return [Polygon(h) for p in polys if p.kind == kind for h in p.polygon.interiors]


def test_car_hole_is_filled_with_road():
    rng = np.random.default_rng(3)
    ps = _ps(_road_scene(rng))
    off = pv.pavement_polygons(ps, config=_config(False))
    report = {}
    on = pv.pavement_polygons(ps, config=_config(True), report=report)
    # without the fill the car leaves a car-shaped hole in the road
    assert any(abs(h.area - 8.1) < 2.0 for h in _holes(off, "road"))
    roads = [p.polygon for p in on if p.kind == "road"]
    assert len(roads) == 1 and not list(roads[0].interiors)
    assert roads[0].contains(box(*CAR))
    assert abs(roads[0].area - 240.0) / 240.0 < 0.03
    fill = report["fill_under_objects"]
    assert fill["objects_filled"] == 1 and fill["area_m2"]["road"] > 7.0 and fill["area_m2"]["sidewalk"] == 0.0


def test_fill_follows_the_surrounding_surface():
    rng = np.random.default_rng(5)
    # a car on a sidewalk becomes sidewalk, a car on gravel (ground) stays terrain
    side = _ps(_road_scene(rng, base=c.SIDEWALK))
    polys = pv.pavement_polygons(side, config=_config(True))
    walks = [p.polygon for p in polys if p.kind == "sidewalk"]
    assert len(walks) == 1 and walks[0].contains(box(*CAR)) and not any(p.kind == "road" for p in polys)
    gravel = _ps(_road_scene(rng, base=c.GROUND))
    assert pv.pavement_polygons(gravel, config=_config(True)) == []


def test_car_across_the_road_edge_is_split_along_it():
    rng = np.random.default_rng(7)
    car = (6.03, 7.07, 10.53, 9.47)   # half on the road (y < 8.07), half on the terrain beyond (y > 8.57)
    ps = _ps(_road_scene(rng, car=car))
    road = [p.polygon for p in pv.pavement_polygons(ps, config=_config(True)) if p.kind == "road"]
    assert len(road) == 1 and not list(road[0].interiors)
    # the road edge runs straight through the car footprint: road up to ~y 8.3, not beyond
    inside_car = road[0].intersection(box(*car))
    assert inside_car.bounds[3] < 8.6 and inside_car.area > 0.9 * 4.5 * (8.07 - 7.07)


def test_van_at_the_road_edge_is_filled_with_road_as_a_whole():
    """A van parked along the road edge: its surroundings are mostly road, so the whole footprint becomes road (the
    nearest-surface rule alone would give its far side to the terrain beyond the edge: a notch in the road)."""
    rng = np.random.default_rng(17)
    van = (8.03, 6.17, 14.53, 7.97)   # long side 0.1 m from the road edge (y = 8.07)
    # beyond the edge a 0.4 m green strip, then a fence line (no surface): like a van parked along a verge
    ps = _ps([_rect(rng, 0.03, 0.07, 30.03, 8.07, c.ROAD, holes=[van]), _car(rng, *van),
              _rect(rng, 0.03, 8.07, 30.03, 8.47, c.GROUND), _rect(rng, 0.03, 8.47, 30.03, 9.07, c.FENCE, dz=1.0)])
    report = {}
    road = [p.polygon for p in pv.pavement_polygons(ps, config=_config(True), report=report) if p.kind == "road"]
    assert len(road) == 1 and not list(road[0].interiors)
    assert road[0].intersection(box(*van)).area > 0.97 * box(*van).area
    assert report["fill_under_objects"]["objects_uniform"] == 1
    split = {"pavement": {"fill_under_objects": {"uniform_share": 1.1, "gap_share": 0.0}}}
    nearest = [p.polygon for p in pv.pavement_polygons(ps, config=split) if p.kind == "road"]
    assert nearest[0].intersection(box(*van)).area < 0.9 * box(*van).area   # the old rule leaves a notch


def test_unseen_ground_beside_a_car_is_filled_with_it():
    """Cells without any point right beside a car (hidden in the oblique views) belong to its footprint (occlusion_m)."""
    rng = np.random.default_rng(19)
    car = CAR
    shadow = (car[0], car[3], car[2], car[3] + 0.9)    # 0.9 m strip without points along the long side
    parts = [_rect(rng, 0.03, 0.07, 30.03, 8.07, c.ROAD, holes=[car, shadow]), _car(rng, *car),
             _rect(rng, 0.03, 8.57, 30.03, 14.07, c.GROUND)]
    ps = _ps(parts)
    report = {}
    road = [p.polygon for p in pv.pavement_polygons(ps, config=_config(True), report=report) if p.kind == "road"]
    assert len(road) == 1 and not list(road[0].interiors) and road[0].contains(box(*shadow).buffer(-0.1))
    assert report["fill_under_objects"]["occluded_area_m2"] > 1.0
    blind = {"pavement": {"fill_under_objects": {"occlusion_m": 0.0}}}
    road = [p.polygon for p in pv.pavement_polygons(ps, config=blind) if p.kind == "road"]
    assert any(Polygon(h).area > 1.0 for p in road for h in p.interiors)   # without it the strip stays a hole


def test_fill_switch_and_large_objects():
    rng = np.random.default_rng(9)
    ps = _ps(_road_scene(rng))
    report = {}
    cfg = {"pavement": {"fill_under_objects": {"max_area_m2": 5.0}}}
    pv.pavement_polygons(ps, config=cfg, report=report)
    assert report["fill_under_objects"]["skipped_large"] == 1 and report["fill_under_objects"]["objects_filled"] == 0
    assert pv.fill_under_objects_settings({"pavement": {"fill_under_objects": False}})["enabled"] is False
    assert pv.fill_under_objects_settings(None)["enabled"] is True
    feet = pv.movable_footprints(ps, {})
    assert len(feet) == 1 and feet[0].contains(Point(10.3, 4.0)) and 7.0 < feet[0].area < 14.0


def test_filled_road_is_flush_in_the_tin():
    """Heights under the car come from the surrounding road (DTM interpolation) and the TIN labels it road."""
    from samcloud.terrain.rasters import build_dtm_raster
    from samcloud.terrain.tin import build_labeled_tin

    rng = np.random.default_rng(13)
    plane = lambda x, y: 0.02 * x + 0.01 * y  # noqa: E731
    parts = _road_scene(rng)
    ps = _ps(parts)
    road = [p.polygon for p in pv.pavement_polygons(ps, config=_config(True)) if p.kind == "road"]
    ground = np.vstack([parts[0][0], parts[2][0]])
    bounds = (0.0, 0.0, 30.1, 14.1)
    res = 0.25
    dtm, validity, _dist = build_dtm_raster(ground, resolution=res, bounds=bounds)
    rows, cols = np.nonzero((validity > 0) & np.isfinite(dtm))
    support = np.column_stack([bounds[0] + (cols + 0.5) * res, bounds[3] - (rows + 0.5) * res, dtm[rows, cols]])
    under = (support[:, 0] > CAR[0] + 0.3) & (support[:, 0] < CAR[2] - 0.3) & (support[:, 1] > CAR[1] + 0.3) & (support[:, 1] < CAR[3] - 0.3)
    assert under.sum() > 20 and np.all(validity[rows[under], cols[under]] == 2)   # interpolated, not measured
    assert np.max(np.abs(support[under, 2] - plane(support[under, 0], support[under, 1]))) < 0.01

    def sampler(xy):
        xy = np.atleast_2d(xy)
        return plane(xy[:, 0], xy[:, 1])

    tin = build_labeled_tin(support, regions={"road": road}, dtm_sampler=sampler, tolerance=0.02)
    v, t, labels = np.asarray(tin.vertices), np.asarray(tin.triangles), np.asarray(tin.labels)
    centres = v[t].mean(axis=1)
    in_car = (centres[:, 0] > CAR[0]) & (centres[:, 0] < CAR[2]) & (centres[:, 1] > CAR[1]) & (centres[:, 1] < CAR[3])
    assert in_car.any() and np.all(labels[in_car] == c.TIN_LABELS["road"])
    corner = np.unique(t[in_car].ravel())
    assert np.max(np.abs(v[corner, 2] - plane(v[corner, 0], v[corner, 1]))) < 0.01


def _axis(points, cid):
    return c.CurbAxis(curb_id=cid, points=np.asarray(points, dtype=float), evidence=c.Evidence(points=100))


def test_curb_hidden_by_a_car_is_bridged():
    a = _axis([(0.0, 0.0, 0.12), (5.0, 0.0, 0.12), (10.0, 0.02, 0.12)], 0)
    b = _axis([(14.5, 0.0, 0.13), (20.0, 0.01, 0.13)], 1)
    other = _axis([(0.0, 5.0, 0.1), (6.0, 5.0, 0.1)], 2)   # parallel, not in line: never joined
    car = box(9.8, -1.2, 14.7, 0.6)
    joined, bridges = cb.bridge_occluded_gaps([a, b, other], car)
    assert len(joined) == 2 and len(bridges) == 1 and abs(bridges[0]["gap_m"] - 4.5) < 0.01
    line = LineString(joined[0].points[:, :2])
    assert abs(line.length - 20.0) < 0.05 and joined[0].evidence.points == 200
    # without a car on the gap (or with the switch off) nothing is joined
    assert len(cb.bridge_occluded_gaps([a, b], box(30, 30, 31, 31))[0]) == 2
    assert len(cb.bridge_occluded_gaps([a, b], None)[0]) == 2
    # a bend is not bridged
    bent = _axis([(14.0, 3.0, 0.12), (18.0, 8.0, 0.12)], 3)
    assert len(cb.bridge_occluded_gaps([a, bent], box(9.8, -1.0, 15.0, 4.0))[0]) == 2
    assert cb.bridge_settings({"bridge_under_objects": False})["enabled"] is False


def test_a_triangle_between_two_pinch_vertices_keeps_valid_indices():
    """Regression (filled road on a real site): a fan that already got a copy of one pinch vertex is split again at a second
    one; the copy's position must be read from the grown vertex list (it used to raise IndexError in the scene step)."""
    from samcloud.outdoor_model.pavement import _split_pinch_vertices

    verts = np.array([(0, 0, 0), (2, 0, 0), (-1, 1, 0), (-1, -1, 0), (1, 1, 0), (3, 1, 0), (3, -1, 0)], dtype=float)
    tris = np.array([(0, 2, 3), (1, 5, 6), (0, 4, 1)])   # 0 pinched by (0,2,3)/(0,4,1), 1 by (1,5,6)/(0,4,1)
    new_verts, out = _split_pinch_vertices(verts, tris)
    assert len(new_verts) == 9 and out.max() == 8
    assert sorted(set(out[2]) & {0, 1}) == []                     # the middle triangle uses its own copies of both
    assert np.allclose(new_verts[out[2]][:, :2], verts[tris[2]][:, :2], atol=1e-3)


def test_a_curb_under_a_car_keeps_road_and_sidewalk_apart():
    """A car parked across the curb: the curb axis cuts its footprint, the road side becomes road and the sidewalk side
    sidewalk, both ending at the curb line."""
    rng = np.random.default_rng(23)
    car = (8.03, 3.07, 12.53, 5.37)          # 0.93 m on the road (y < 4.0), 1.17 m on the sidewalk (y > 4.2)
    parts = [_rect(rng, 0.03, 0.07, 30.03, 4.0, c.ROAD, holes=[car]), _rect(rng, 0.03, 4.0, 30.03, 4.2, c.CURB, holes=[car], dz=0.12),
             _rect(rng, 0.03, 4.2, 30.03, 8.07, c.SIDEWALK, holes=[car], dz=0.12), _car(rng, *car)]
    ps = _ps(parts)
    curb = [np.array([(0.0, 4.1, 0.1), (30.0, 4.1, 0.4)])]
    report = {}
    polys = pv.pavement_polygons(ps, config=_config(True), report=report, barriers=curb)
    road = unary_union_kind(polys, "road")
    walk = unary_union_kind(polys, "sidewalk")
    assert road.contains(box(car[0] + 0.3, 3.15, car[2] - 0.3, 3.85))     # filled up to the curb ...
    assert walk.contains(box(car[0] + 0.3, 4.35, car[2] - 0.3, 5.3))
    assert road.intersection(box(car[0], 4.15, car[2], car[3])).area < 0.05   # ... and not beyond it
    assert walk.intersection(box(car[0], car[1], car[2], 4.05)).area < 0.05
    assert report["fill_under_objects"]["curb_cut_area_m2"] > 0.3


def unary_union_kind(polys, kind):
    from shapely.ops import unary_union

    return unary_union([p.polygon for p in polys if p.kind == kind])
