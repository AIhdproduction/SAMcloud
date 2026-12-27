# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""R8 O1b: road polygons split along a height break; path edges moved onto the geometric edge and smoothed."""
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from samcloud.drone import contracts as c
from samcloud.environment.path_edges import edge_offset, path_edge_settings, snap_path_edges
from samcloud.environment.pavement import pavement_polygons


def _grid(x0, x1, y0, y1, spacing=0.05):
    gx, gy = np.meshgrid(np.arange(x0, x1, spacing), np.arange(y0, y1, spacing))
    return gx.ravel(), gy.ravel()


def _roads(ps, **road_break):
    cfg = {"pavement": {"road_break": road_break, "path_edges": {"enabled": False}, "fill_under_objects": {"enabled": False}}}
    return [p for p in pavement_polygons(ps, config=cfg) if p.kind == "road"]


def _two_level_road():
    """Upper road (z = 1.5) for y > 7, lower road (z = 0) for y < 5, joined by a 2 m embankment (75 %) classified road."""
    x, y = _grid(0.0, 30.0, 0.0, 12.0)
    z = np.interp(y, [5.0, 7.0], [0.0, 1.5])
    return c.PointSet(xyz=np.column_stack([x, y, z]), classes=np.full(len(x), c.ROAD, np.uint16))


def test_road_spanning_an_embankment_is_split_along_the_height_break():
    ps = _two_level_road()
    assert len(_roads(ps, enabled=False)) == 1
    split = _roads(ps)
    assert len(split) == 2
    for poly in split:
        z = ps.xyz[shapely.contains_xy(poly.polygon, ps.xyz[:, 0], ps.xyz[:, 1]), 2]
        assert np.ptp(z) < 0.5          # each part lies on one level


def test_steep_street_and_a_blob_inside_the_road_are_not_cut():
    x, y = _grid(0.0, 30.0, 0.0, 8.0)
    z = 0.20 * x                        # a 20 % street: steep, but drivable
    blob = (np.abs(x - 15.0) < 0.6) & (np.abs(y - 4.0) < 0.6)
    z = np.where(blob, z + 0.6, z)      # an object classified road in the middle: no level change
    ps = c.PointSet(xyz=np.column_stack([x, y, z]), classes=np.full(len(x), c.ROAD, np.uint16))
    roads = _roads(ps)
    assert len(roads) == 1 and len(roads[0].polygon.interiors) == 0


def _path_scene(lawn_noise, seed=5):
    """A 2 m wide gravel path (y 0..2, smooth) in a lawn (rough by ``lawn_noise``); the class edge wobbles by 0.3 m."""
    rng = np.random.default_rng(seed)
    x, y = _grid(0.0, 20.0, -2.0, 4.0)
    on_path = (y >= 0.0) & (y <= 2.0)
    z = np.where(on_path, rng.normal(0.0, 0.002, len(x)), rng.normal(0.0, lawn_noise, len(x)))
    edge_shift = 0.3 * np.sign(np.sin(x * 2.0))
    labelled = (y >= 0.0 + edge_shift) & (y <= 2.0 + edge_shift)
    classes = np.where(labelled, c.PATH, c.LOW_VEGETATION).astype(np.uint16)
    return c.PointSet(xyz=np.column_stack([x, y, z]), classes=classes)


def _wobbly_path():
    xs = np.arange(0.5, 19.6, 0.5)
    top = [(x, 2.0 + 0.3 * np.sign(np.sin(x * 2.0))) for x in xs]
    return c.PavementPolygon(pavement_id=0, kind="path", polygon=shapely.Polygon([(0.5, 0.0), (19.5, 0.0), *top[::-1]]),
                             evidence=c.Evidence(points=0), status="ok")


def _cut(poly, pick):
    xs = np.arange(3.0, 17.0, 0.25)
    return np.asarray([pick(shapely.get_coordinates(poly.intersection(shapely.LineString([(x, -1), (x, 5)])))[:, 1]) for x in xs])


def _top_error(poly):
    return np.abs(_cut(poly, np.max) - 2.0)


def test_cross_profile_finds_the_rough_lawn_beside_the_smooth_path():
    rng = np.random.default_rng(1)
    off = rng.uniform(-0.6, 0.6, 4000)
    z = np.where(off < 0.2, rng.normal(0, 0.002, len(off)), rng.normal(0, 0.03, len(off)))
    assert abs(edge_offset(off, z, path_edge_settings(None)) - 0.2) <= 0.1
    flat = rng.normal(0, 0.002, len(off))
    assert np.isnan(edge_offset(off, flat, path_edge_settings(None)))   # no evidence: no edge


def test_wobbly_path_edge_moves_onto_the_geometric_edge():
    ps = _path_scene(lawn_noise=0.03)
    path = _wobbly_path()
    before = _top_error(path.polygon)
    report: dict = {}
    out = snap_path_edges([path], ps, config=None, report=report)
    after = _top_error(out[0].polygon)
    assert report["evidence"] > 0 and report["changed"] == 1
    assert after.mean() < 0.5 * before.mean() and after.max() < 0.2, (before.mean(), after.mean(), after.max())
    assert len(out[0].polygon.exterior.coords) < len(path.polygon.exterior.coords)


def test_without_evidence_the_edge_is_only_smoothed_and_shared_edges_stay():
    ps = _path_scene(lawn_noise=0.002)          # lawn as smooth as the path: no geometric evidence
    path = _wobbly_path()
    road = c.PavementPolygon(pavement_id=1, kind="road", polygon=box(0.5, -3.0, 19.5, 0.0), evidence=c.Evidence(points=0), status="ok")
    report: dict = {}
    out = snap_path_edges([path, road], ps, config=None, report=report)
    assert report["evidence"] == 0
    new = out[0].polygon
    assert out[1].polygon.equals(road.polygon)
    assert new.intersection(road.polygon).area < 1e-6                  # never onto the neighbour
    assert np.abs(_cut(new, np.min)).max() < 0.02                       # the edge shared with the road is kept
    assert abs(new.area - path.polygon.area) < 0.2 * path.polygon.area
    assert _top_error(new).max() <= 0.31                                # smoothing stays within the wobble


def test_switch_off():
    path = _wobbly_path()
    out = snap_path_edges([path], _path_scene(0.03), config={"pavement": {"path_edges": {"enabled": False}}})
    assert out[0].polygon.equals(path.polygon)


def test_curb_prune_keeps_tolerance_but_still_drops_collinear_vertices():
    from samcloud.terrain.edges import BulgeLine, _dense_distance, _resample, prune_for_cad, prune_within

    pts = np.array([(0.0, 0.0), (1.0, 0.004), (2.0, 0.0), (2.0, 0.05), (3.0, 0.05)])  # collinear vertex + a real 5 cm jog
    line = BulgeLine(pts, np.zeros(len(pts) - 1))
    samples = _resample(pts, 0.1)
    assert _dense_distance(prune_for_cad(line), samples) > 0.01   # pruning everything leaves the tolerance
    kept = prune_within(line, samples, 0.01)
    assert _dense_distance(kept, samples) <= 0.01
    assert [tuple(p) for p in kept.pts] == [(0.0, 0.0), (2.0, 0.0), (2.0, 0.05), (3.0, 0.05)]


def test_curb_axis_piece_between_ok_uk_runs_has_no_vertex_collinear_in_plan():
    """qa_cad rule 5: on a straight plan course the S-CURB piece has vertices only where the height bends."""
    from samcloud.bim.core.model import CurbElement, CurbParams
    from samcloud.drone.qa_cad import _collinear_triples, _without_height_knees
    from samcloud.environment.curb_edges import replace_curb_axes
    from samcloud.outdoor_model import civil

    frame = c.LocalFrame(origin_lv95=(2600000.0, 1200000.0, 400.0))
    cfg = c.load_drone_config()
    axis = [(x, 0.0, 0.15 + (0.15 if x == 5.0 else 0.0)) for x in np.linspace(0, 10, 11)]   # a 15 cm z knee in the gap
    element = CurbElement(id="curb-1", params=CurbParams(axis=axis, foot_z=[0.0] * len(axis), road_side=1, width=0.12, height=0.15))
    layers = civil.to_dxf_entities([element], frame, config=cfg)
    edge = lambda x0, x1, y, z: [[(x0, y, z), (x1, y, z)]]                                   # noqa: E731
    segments = [s for x in (0, 1, 2, 3, 7, 8, 9) for s in (edge(x, x + 1, 0.0, 0.15) + edge(x, x + 1, 0.08, 0.0))]
    replace_curb_axes(layers, [element], frame, np.asarray(segments), None, cfg)
    (gap,) = layers["S-CURB"]
    pts, tol = np.asarray(gap["points"]), float(cfg["curb"]["dp_tolerance_m"])
    xy, knees = _without_height_knees(pts[:, :2], pts[:, 2], tol)
    assert len(xy) >= 2 and not _collinear_triples(xy, tol)
    assert len(knees) == 2 and pts[:, 2].max() - pts[:, 2].min() == pytest.approx(0.15)  # top and down: the line follows the body


def test_outline_next_to_a_neighbour_keeps_its_exact_vertices():
    """R8 O1d regression: resampling, simplify and the area buffer moved every vertex, also on the stretch shared with a
    road; the near-coincident outlines split roads into slivers and left 177 TIN constraint edges unrecovered (v7)."""
    ps = _path_scene(lawn_noise=0.03)
    path = _wobbly_path()
    road = c.PavementPolygon(pavement_id=1, kind="road", polygon=box(0.5, -3.0, 19.5, 0.0), evidence=c.Evidence(points=0), status="ok")
    out = snap_path_edges([path, road], ps, config=None, report={})
    near_road = road.polygon.buffer(0.3)
    assert out[0].polygon.symmetric_difference(path.polygon).intersection(near_road).area < 1e-9


def test_road_break_keeps_the_road_beside_a_curb():
    """R8 O1d regression: the break cut the road away beside a curb on an embankment edge; the outline moved onto the
    embankment and QA 19 (curb top vs surface) went 0.09 -> 0.26 m. Within ``curb_clear_m`` of a curb nothing is cut."""
    from samcloud.environment.pavement import road_break_mask

    ps = _two_level_road()
    args = (ps, (120, 300), 0.1, (0.0, 0.0, 30.0, 12.0), {"pavement": {"road_break": {}}})
    free = road_break_mask(*args)
    assert free is not None and free.any()
    curb = np.array([[0.0, 6.0, 0.75], [30.0, 6.0, 0.75]])          # a curb along the whole break
    assert road_break_mask(*args, curbs=[curb]) is None
