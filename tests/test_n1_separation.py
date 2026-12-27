# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Close-standing houses: every roof belongs to one of them, touching houses share one border, one house stays one."""
import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
import shapely.affinity
import trimesh
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from samcloud.buildings.canopies import roof_footprint
from samcloud.buildings.separation import Seam, beside, build_order, far_below, ground_footprint, in_order, inner_corners, keeps_together, out_to_roof_edge, own_chimneys, settle_roof_strips, up_to_walls, without_spikes
from samcloud.drone.contracts import BuildingInstance, LocalFrame, PointSet, load_drone_config
from samcloud.drone.semantics import segment_buildings

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k7_synthetic as K  # noqa: E402


def _wall_points(footprint, height, rng, density=250):
    """Facade points over the whole height of every wall, normals outward."""
    points, normals = [], []
    ring = np.asarray(footprint.exterior.coords)[::1 if footprint.exterior.is_ccw else -1]
    for a, b in zip(ring[:-1], ring[1:]):
        length = float(np.linalg.norm(b - a))
        out = np.array((b - a)[::-1]) * (1, -1) / length
        xy = a + np.outer(rng.uniform(0, 1, int(length * density)), b - a) + out * rng.normal(0, 0.01, int(length * density))[:, None]
        points.append(np.column_stack((xy, 0.3 + rng.uniform(0, 1, len(xy)) * (height(xy) - 0.55))))
        normals.append(np.tile((*out, 0.0), (len(xy), 1)))
    return np.vstack(points), np.vstack(normals)


def _scene(parts, margin=2.0):
    """Cloud and DSM (terrain z = 0) of ``(walls, roof outline, roof height function)``; a later roof covers an earlier one."""
    rng = np.random.default_rng(4)
    x0, y0, x1, y1 = unary_union([roof for _walls, roof, _z in parts]).buffer(margin).bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, 0.1) + 0.05, np.arange(y1, y0, -0.1) - 0.05)
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    z, roofed = np.zeros(len(xy)), np.zeros(len(xy), bool)
    for _walls, roof, height in parts:
        inside = shapely.contains_xy(roof, xy[:, 0], xy[:, 1])
        z[inside], roofed[inside] = height(xy[inside]), True
    dsm = np.column_stack((xy, z + rng.normal(0, 0.008, len(xy))))
    xyz, normals, classes = [dsm[roofed]], [np.tile((0.0, 0.0, 1.0), (int(roofed.sum()), 1))], [np.full(int(roofed.sum()), 144)]
    for number, (walls, _roof, height) in enumerate(parts):
        points, normal = _wall_points(walls, height, rng)
        free = np.ones(len(points), bool)
        for other, (hidden, _r, top) in enumerate(parts):  # no camera sees a wall inside or against another building below its roof
            if other != number:
                free &= ~(shapely.contains_xy(hidden.buffer(0.05), points[:, 0], points[:, 1]) & (points[:, 2] < top(points[:, :2])))
        xyz.append(points[free]); normals.append(normal[free]); classes.append(np.full(int(free.sum()), 6))
    ground = dsm[~roofed][::3]
    xyz.append(ground); normals.append(np.tile((0.0, 0.0, 1.0), (len(ground), 1))); classes.append(np.full(len(ground), 2))
    return PointSet(np.vstack(xyz), np.concatenate(classes).astype(np.uint16), normals=np.vstack(normals)), dsm


def _instances(cloud):
    found = segment_buildings(cloud, lambda x, y: 0.0 * np.asarray(x, float), min_points=100, min_height=1.5, min_footprint_m2=3)
    for number, item in enumerate(found, start=1):
        item.building_id = number
    return found


def _owners(instances, cloud, area):
    inside = shapely.contains_xy(area, cloud.xyz[:, 0], cloud.xyz[:, 1])
    return {item.building_id for item in instances if inside[item.point_indices].sum() > 50}


HOUSE = box(0, 0, 14, 10)
GABLE = (HOUSE, HOUSE.buffer(0.7, join_style=2), K.gable(0, 14, 6.0, 9.0))


def test_the_roof_overhang_outside_the_wall_is_the_house():
    cloud, dsm = _scene([GABLE])
    split = _instances(cloud)
    assert len(split) > 1  # the wall below the eaves cuts the roof edge off
    settled, report = settle_roof_strips(split, cloud.xyz, dsm)
    assert len(settled) == 1 and any(row.get("joined") for row in report)
    assert len(settled[0].point_indices) == sum(len(item.point_indices) for item in split)
    assert settled[0].footprint.area == pytest.approx(GABLE[1].area, rel=0.05)


def _step(tmp_path, parts, cloud=None):
    """The buildings step of the pipeline on a synthetic scene."""
    import rasterio
    from rasterio.transform import Affine

    from samcloud.drone.run_environment import _step_buildings

    made, dsm = _scene(parts)
    cloud = cloud or made
    frame = LocalFrame((2_600_000.0, 1_200_000.0, 500.0))
    cols, rows = len(np.unique(dsm[:, 0].round(3))), len(np.unique(dsm[:, 1].round(3)))
    corner = frame.to_lv95(np.array([[dsm[0, 0] - 0.05, dsm[0, 1] + 0.05, 0.0]]))[0]
    with rasterio.open(tmp_path / "dsm.tif", "w", driver="GTiff", width=cols, height=rows, count=1, dtype="float64",
                       transform=Affine(0.1, 0, corner[0], 0, -0.1, corner[1])) as target:
        target.write(dsm[:, 2].reshape(rows, cols) + 500.0, 1)
    cache = tmp_path / "cache"
    cache.mkdir()
    x0, y0, x1, y1 = dsm[:, 0].min(), dsm[:, 1].min(), dsm[:, 0].max(), dsm[:, 1].max()
    content = {"load": (cloud, frame), "semantics": {"instances": _instances(cloud)},
               "terrain": {"dtm": np.zeros((2, 2)), "bounds": (x0, y0, x1, y1), "resolution": max(x1 - x0, y1 - y0)}}
    for name, value in content.items():
        (cache / f"{name}.pkl").write_bytes(pickle.dumps(value))
    cfg = copy.deepcopy(load_drone_config())
    cfg["openings"]["photo"] = {"enabled": False}
    cfg["facade_ortho"] = {"enabled": False}
    result = _step_buildings(tmp_path, tmp_path, cfg, cache)
    elements = pickle.loads((cache / "buildings.pkl").read_bytes())["elements"]
    models = [item.params for item in elements if type(item).__name__ == "BuildingElement"]
    for model in models:
        model_mesh = trimesh.Trimesh(np.asarray(model.vertices, float), np.asarray(model.triangles), process=False)
        assert model_mesh.is_volume
    return result, [_Body(model) for model in models]


class _Body:
    def __init__(self, params):
        self.vertices, self.faces, self.face_roles = np.asarray(params.vertices, float), np.asarray(params.triangles), np.asarray(params.face_roles)
        self.ground, self.roof = ground_footprint(self), roof_footprint(self.vertices, self.faces, self.face_roles)
        self.top = float(self.vertices[:, 2].max())


def test_low_annex_ends_at_the_wall_of_the_high_house(tmp_path):
    annex = (box(14, 1, 20, 9), box(14, 1, 20, 9), K.flat(3.0))
    _result, bodies = _step(tmp_path, [annex, GABLE])
    assert len(bodies) == 2  # without the separation the roof overhang is a third body inside the house
    low, high = sorted(bodies, key=lambda body: body.top)
    assert high.roof.area == pytest.approx(GABLE[1].area, rel=0.04) and high.ground.area == pytest.approx(HOUSE.area, rel=0.05)
    assert low.top == pytest.approx(3.0, abs=0.1) and low.ground.area == pytest.approx(48.0, rel=0.06)
    assert low.ground.intersection(high.ground).area < 0.01 * low.ground.area
    border = high.ground.boundary.buffer(0.02).intersection(low.ground.boundary)
    assert border.length > 7.0  # one border along the annex, below the overhang, no gap
    assert unary_union([low.roof, high.roof]).area > 0.98 * unary_union([annex[1], GABLE[1]]).area


def test_two_houses_beside_a_narrow_alley_stay_two(tmp_path):
    left, right = box(0, 0, 10, 9), box(10.8, 0, 20, 9)
    result, bodies = _step(tmp_path, [(left, left, K.flat(6.0)), (right, right, K.flat(6.0))])
    assert len(bodies) == 2 and not any(row.get("moved") for row in result["separation"]["strips"])
    a, b = bodies
    assert a.ground.intersection(b.ground).area < 0.01
    assert a.ground.distance(b.ground) == pytest.approx(0.8, abs=0.15)


COURT = Polygon(box(0, 0, 24, 20).exterior.coords, [box(8, 7, 16, 13).exterior.coords])


def _with_dormer(xy):
    xy = np.asarray(xy).reshape(-1, 2)
    roof = K.gable(0, 14, 6.0, 9.0)(xy)
    return np.where(shapely.contains_xy(box(2.5, 4, 5.0, 6), xy[:, 0], xy[:, 1]), 8.4, roof)


@pytest.mark.parametrize("name, roof, height", [
    ("dormer", GABLE[1], _with_dormer),
    ("courtyard", COURT, K.flat(7.0)),
    ("roof steps", box(0, 0, 18, 10), lambda xy: np.where(np.asarray(xy).reshape(-1, 2)[:, 0] < 9, 6.0, 6.9)),
])
def test_one_house_is_never_divided(name, roof, height):
    walls = HOUSE if name == "dormer" else roof
    cloud, dsm = _scene([(walls, roof, height)])
    one = BuildingInstance(1, np.flatnonzero(cloud.classes != 2), roof)
    settled, _report = settle_roof_strips([one], cloud.xyz, dsm)
    assert settled == [one] and build_order(settled, cloud.xyz, dsm) == {}
    found = _instances(cloud)
    settled, _report = settle_roof_strips(found, cloud.xyz, dsm)
    assert len(settled) <= len(found) and len(_owners(settled, cloud, roof)) == 1


def test_a_canopy_and_a_lower_flush_strip_are_not_taken_into_the_roof():
    house, canopy = box(0, 0, 14, 10), box(3, -1.6, 11, 0)
    cloud, dsm = _scene([(house, house, K.flat(6.0)), (canopy, canopy, K.flat(2.8))])
    parts = [np.flatnonzero((cloud.classes != 2) & shapely.contains_xy(area, cloud.xyz[:, 0], cloud.xyz[:, 1])) for area in (house.buffer(0.04), canopy)]
    instances = [BuildingInstance(1, parts[0], house), BuildingInstance(2, np.setdiff1d(parts[1], parts[0]), canopy)]
    settled, report = settle_roof_strips(instances, cloud.xyz, dsm)
    assert [id(item) for item in settled] == [id(item) for item in instances]  # untouched objects
    assert [row["moved"] for row in report] == [False] and report[0]["continuous_share"] < 0.2


def test_a_strip_that_only_touches_the_roof_with_its_end_stays():
    house, walkway = box(0, 0, 14, 10), box(14, 4, 24, 5.8)
    cloud, dsm = _scene([(house, house, K.flat(4.0)), (walkway, walkway, K.flat(4.0))])
    inside = [np.flatnonzero((cloud.classes == 144) & shapely.contains_xy(area, cloud.xyz[:, 0], cloud.xyz[:, 1])) for area in (house, walkway)]
    instances = [BuildingInstance(1, inside[0], house), BuildingInstance(2, inside[1], walkway)]
    settled, report = settle_roof_strips(instances, cloud.xyz, dsm)
    assert len(settled) == 2 and report[0]["border_share"] < 0.2


def _seam(roof, walls, z=6.0):
    a, b, c, d = np.asarray(roof.exterior.coords)[:4]
    return Seam(roof, walls, np.array([[(*p, z) for p in t] for t in ((a, b, c), (a, c, d))]), 2.0)


def test_the_lower_roof_runs_below_the_overhang_only_where_it_fits():
    seam = _seam(HOUSE.buffer(0.8, join_style=2), HOUSE)
    annex = beside(box(13, 2, 20, 8), seam)
    assert annex.bounds[0] == pytest.approx(14.8)
    joined = up_to_walls(annex, seam, lambda xy: np.full(len(xy), 3.0))
    assert joined.symmetric_difference(box(14, 2, 20, 8)).area < 0.05
    assert up_to_walls(annex, seam, lambda xy: np.full(len(xy), 6.2)) is annex  # its roof meets the overhang: ends at the roof edge


def test_an_open_alley_is_not_built_over():
    seam = _seam(HOUSE, HOUSE)
    annex = box(14.7, 2, 20, 8)
    xs, ys = np.meshgrid(np.arange(14.02, 20, 0.1), np.arange(2, 8, 0.1))
    alley = np.column_stack((xs.ravel(), ys.ravel(), np.where(xs.ravel() < 14.7, 0.0, 3.0)))
    height = lambda xy: np.full(len(xy), 3.0)  # noqa: E731
    assert up_to_walls(annex, seam, height, alley) is annex
    assert up_to_walls(annex, seam, height) is annex  # nothing measured there: nothing claimed
    roofed = np.column_stack((alley[:, :2], np.full(len(alley), 3.0)))
    assert up_to_walls(annex, seam, height, roofed).bounds[0] == pytest.approx(14.0, abs=0.01)


def test_the_higher_of_two_touching_houses_is_built_first():
    low, high = box(0, 0, 8, 8), box(8, 0, 16, 8)
    cloud, dsm = _scene([(low, low, K.flat(3.0)), (high, high, K.flat(8.0))])
    items = [BuildingInstance(n, np.flatnonzero((cloud.classes == 144) & shapely.contains_xy(area, cloud.xyz[:, 0], cloud.xyz[:, 1])), area)
             for n, area in ((1, low), (2, high))]
    higher = build_order(items, cloud.xyz, dsm)
    assert higher == {0: {1: pytest.approx(5.0, abs=0.1)}} and in_order(2, higher) == [1, 0]
    assert far_below(1, higher) == {0} and far_below(0, higher) == set()
    assert in_order(3, {0: {2: 1.0}, 2: {0: 1.0}}) == [2, 0, 1]  # a circle ends


def test_switched_off_nothing_changes():
    cloud, dsm = _scene([GABLE])
    items = _instances(cloud)
    assert settle_roof_strips(items, cloud.xyz, dsm, {"enabled": False}) == (items, [])
    assert build_order(items, cloud.xyz, dsm, {"enabled": False}) == {}


def test_outline_runs_out_to_the_measured_roof_edge_and_no_further():
    xs, ys = np.meshgrid(np.arange(-4, 24, 0.1) + 0.05, np.arange(-4, 14, 0.1) + 0.05)
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    roof = shapely.contains_xy(HOUSE.buffer(0.7, join_style=2), xy[:, 0], xy[:, 1])
    dsm = np.column_stack((xy, np.where(roof, K.gable(0, 14, 6.0, 9.0)(xy), 0.0)))
    assert out_to_roof_edge(HOUSE, dsm).symmetric_difference(HOUSE.buffer(0.7, join_style=2)).area < 3.0
    assert out_to_roof_edge(HOUSE.buffer(0.7, join_style=2), dsm).area == pytest.approx(175.56, rel=0.01)
    beyond = np.where(shapely.contains_xy(box(14, -1, 23, 11), xy[:, 0], xy[:, 1]), 6.0, dsm[:, 2])
    grown = out_to_roof_edge(HOUSE, np.column_stack((xy, beyond)))
    assert grown.bounds[2] == pytest.approx(14.0, abs=0.01) and grown.bounds[0] == pytest.approx(-0.7, abs=0.1)  # a roof that goes on is no overhang


def test_a_cut_corner_between_two_long_walls_does_not_hold_them_back():
    from samcloud.buildings.overhang import DEFAULT_FACADE_INSET, ccw_ring, facade_polygon

    outline = Polygon([(0, 0), (14, 0), (14, 9.6), (13.7, 10), (0, 10)])  # one corner cut off by the raster
    offsets = np.where(np.arange(5)[:, None] == 2, 0.0, 1.0) * np.ones((5, 2))  # every wall 1 m inside, the cut not measured
    settings = {**DEFAULT_FACADE_INSET, "max_inset_m": 1.5}
    assert np.allclose(ccw_ring(outline)[0], (0, 0))
    before, _strips, reason, _used = facade_polygon(outline, offsets, settings)
    assert "partial" in reason and before.area > 100
    facade, strips, reason, _used = facade_polygon(outline, offsets, {**settings, "every_edge": True})
    assert reason == "" and facade.symmetric_difference(box(1, 1, 13, 9)).area < 1e-6
    assert unary_union([facade, *(strip for strip in strips if strip is not None)]).area == pytest.approx(outline.area, abs=0.01)


def test_a_facade_beside_the_common_border_ends_at_the_neighbour():
    from samcloud.buildings.reconstruct import _off_walls

    footprint, neighbour = box(0, 0, 8, 6), box(8, -3, 14, 9)
    free = box(0.5, 0.5, 8, 5.5)
    assert _off_walls(free, [], neighbour, footprint)[0] is free
    facade, _strips = _off_walls(box(0.5, 0.5, 8.3, 5.5), [], neighbour, footprint)
    assert facade.intersection(neighbour).area < 1e-3 and facade.symmetric_difference(free).area < 0.01


def test_the_outline_keeps_inner_corners_and_loses_raster_steps():
    cross = shapely.affinity.rotate(unary_union([box(0, 0, 20, 6), box(7, -7, 13, 13)]), 27)
    xs, ys = np.meshgrid(np.arange(-15, 35, 0.25), np.arange(-15, 35, 0.25))
    inside = shapely.contains_xy(cross, xs + 0.125, ys + 0.125)
    cells = unary_union([box(x, y, x + 0.25, y + 0.25) for x, y in zip(xs[inside], ys[inside])])
    outline = inner_corners(cells)
    assert outline.symmetric_difference(cross).area < 0.06 * cross.area and len(outline.exterior.coords) - 1 <= 16  # 12 corners
    assert inner_corners(box(0, 0, 14, 10)) is None  # nearly convex: the hull of the points as before
    frayed = unary_union([box(0, 0, 40, 6), *(box(x, -2 - x % 3, x + 1.5, 7 + x % 2) for x in range(0, 40, 3))])
    assert inner_corners(frayed) is None  # gaps in the measured roof are no corners


def test_no_wedge_along_a_wall_that_runs_away():
    walls = Polygon([(0, 0), (6, 0), (6.5, 2.5), (0, 2.5)])
    low = box(0, -4, 8, 0)
    grown = up_to_walls(low, _seam(box(-1, -0.5, 7, 3), walls), lambda xy: np.full(len(xy), 3.0))
    assert grown.symmetric_difference(low).area < 0.02  # not the 0.3 m wedge beside the wall


@pytest.mark.parametrize("width, length", [(1.8, 8.0), (2.5, 8.0), (1.8, 5.0)])
def test_a_narrow_annex_beside_the_overhang_stays(tmp_path, width, length):
    """The rest beside the neighbour's overhang is narrower than a building may be and (1.8 x 5) has less than ``min_rest_m2``."""
    annex = box(14, 1, 14 + width, 1 + length)
    _result, bodies = _step(tmp_path, [GABLE, (annex, annex, K.flat(2.8))])
    low = [body for body in bodies if body.top < 4.0]
    assert len(bodies) == 2 and len(low) == 1
    high = next(body for body in bodies if body is not low[0])
    assert low[0].ground.intersection(annex).area > 0.95 * annex.area and low[0].ground.area < 1.1 * annex.area
    assert low[0].ground.intersection(high.ground).area < 0.01 * annex.area
    assert low[0].top == pytest.approx(2.8, abs=0.1)


def test_only_a_rest_that_continues_the_roof_is_joined():
    annex = box(14, 1, 15.8, 6)  # 9 m2 of flat roof 3 m below the eaves: another roof, its own building
    cloud, dsm = _scene([GABLE, (annex, annex, K.flat(2.8))])
    settled, report = settle_roof_strips(_instances(cloud), cloud.xyz, dsm)
    assert len(settled) == 2 and not any(row.get("joined") for row in report)
    assert any(row.get("moved") and row["slope_change"] < 0.1 for row in report)


def test_a_strip_at_the_eaves_height_with_another_slope_is_not_the_roof():
    canopy = box(0, -2.0, 14, 0)  # a flat canopy that meets the 31 degree roof at its eaves
    roof = lambda xy: np.where(xy[:, 1] < 0, 6.0, 6.0 + 0.6 * xy[:, 1])  # noqa: E731
    cloud, dsm = _scene([(HOUSE, unary_union([HOUSE, canopy]), roof)])
    ids = np.where((cloud.classes == 144) & (cloud.xyz[:, 1] < 0), 2, 1)
    items = [BuildingInstance(number, np.flatnonzero(ids == number), shape) for number, shape in ((1, HOUSE), (2, canopy))]
    _settled, report = settle_roof_strips(items, cloud.xyz, dsm)
    assert report and report[0]["slope_change"] == pytest.approx(0.6, abs=0.1) and not report[0]["moved"]


def test_a_roof_that_meets_the_overhang_at_its_height_ends_there():
    """The upper roof has a sloping soffit: 0.6 m of room at one end, the same height at the other."""
    lower, walls, roof = box(0, 0, 5, 4), box(5.7, 0, 12, 4), box(5, 0, 12, 4)
    corners = np.array([(5, 0, 6.0), (12, 0, 6.0), (12, 4, 6.0), (5, 4, 6.0)], float)
    seam = Seam(roof, walls, corners[[[0, 1, 2], [0, 2, 3]]], 2.0)
    dsm = np.array([(x, y, 6.0) for x in np.arange(0.05, 12, 0.1) for y in np.arange(0.05, 4, 0.1)])
    clear = up_to_walls(lower, seam, lambda xy: np.full(len(xy), 5.4), dsm)
    assert clear.area == pytest.approx(5.7 * 4, abs=0.1)
    tilted = up_to_walls(lower, seam, lambda xy: 5.4 + 0.15 * xy[:, 1], dsm)  # runs into the overhang at its far end
    assert tilted.intersection(roof).area < 0.05


def _box_model(shape, status="ok", top=6.0):
    from samcloud.buildings.extrude import extrude_lod1
    from samcloud.drone.contracts import BuildingModel

    return BuildingModel(1, "2.2", *extrude_lod1(shape, top, 0.0), status, "", heights={})


def test_walls_beside_the_measured_facade_fall_back_to_the_ones_before(monkeypatch):
    from samcloud.buildings import reconstruct, wall_choice

    points, normals = _wall_points(HOUSE, K.flat(6.0), np.random.default_rng(1))
    cloud = PointSet(points, np.full(len(points), 6, np.uint16), normals=normals)
    item = BuildingInstance(1, np.arange(len(points)), HOUSE)
    strips = [{"strip_of": 2, "roof_of": 1, "moved": True}]
    monkeypatch.setattr(reconstruct, "_openings_of_first", lambda first, second, *_rest: ([], []))

    def choose(separated):
        def build(_item, config, _seam, before=False):
            kept = (config["buildings"].get("separation") or {}).get("walls")
            return _box_model(HOUSE if before else separated if kept is None else kept)

        return wall_choice.build_settled(build, item, item, {"buildings": {}}, [*strips], None if separated is None else _seam(box(30, 0, 31, 1), box(30, 0, 31, 1)),
                                         points=cloud, context=cloud, sampler=None, dsm=np.empty((0, 3)))

    off = choose(box(0, -1.0, 15.0, 10))  # south and east wall 1 m in front of the facade
    assert off.heights["wall_choice"]["chosen"] == "walls_before"
    assert ground_footprint(off).symmetric_difference(HOUSE).area < 0.05
    assert choose(box(0, 0, 14.05, 10)).heights["wall_choice"]["chosen"] == "separated"
    monkeypatch.setattr(reconstruct, "_openings_of_first", lambda first, second, *_rest: (
        [{"middle": [14.0, 5.0, 2.0]}], [{"middle": [14.0, 5.0, 2.0]}] if ground_footprint(second).area > 140.3 else []))
    lost = choose(box(0, 0, 14.05, 10))  # as good on the facade, but a measured window has no wall any more
    assert lost.heights["wall_choice"]["chosen"] == "walls_before"


def test_a_wall_has_no_spike_beyond_the_facade():
    spiky = Polygon([(77.31, 127.44), (76.45, 125.05), (77.52, 124.85), (81.84, 113.78), (78.3, 114.6), (73.07, 116.93)])
    blunt = without_spikes(spiky)
    assert blunt.bounds[3] < 125.3 and blunt.area > 0.99 * spiky.area
    for shape in (HOUSE, Polygon([(0, 0), (10, 0), (0, 6)])):
        assert without_spikes(shape) is shape


def test_a_roof_step_beside_the_border_is_no_chimney():
    xs, ys = np.meshgrid(np.arange(0.05, 12, 0.1), np.arange(0.05, 4, 0.1))
    dsm = np.column_stack((xs.ravel(), ys.ravel(), np.where(xs.ravel() < 6, 3.0, 6.0)))
    seam = _seam(box(6, 0, 12, 4), box(6.5, 0, 12, 4))
    real = {"center": [2.0, 2.0], "top_z": 4.2, "support": 0.9}
    high = {"center": [5.5, 2.0], "top_z": 7.0, "support": 0.9}
    pipe = {"center": [0.0, 2.0], "top_z": 4.5, "source": "facade_pipe"}
    step = {"center": [5.6, 2.0], "top_z": 5.9, "support": 0.6}
    empty = {"center": [2.0, 1.0], "top_z": 4.2}
    wall = {"center": [5.0, 1.0], "top_z": 6.2, "source": "facade_pipe"}
    assert own_chimneys([real, step, high, empty, pipe, wall], dsm, seam) == [real, high, pipe]


def test_a_passage_between_two_wings_is_not_cut_out():
    building = unary_union([HOUSE, box(14, 4, 18, 6), box(18, 0, 26, 8)])
    passage, porch = ({"outline": list(shape.exterior.coords)[:-1]} for shape in (box(14, 4, 18, 6), box(3, 0, 7, 2)))
    assert keeps_together(building, [passage, porch]) == [porch]  # without the passage only the larger wing would be built
    assert keeps_together(HOUSE, [porch]) == [porch]


def test_a_roof_mostly_below_the_overhang_keeps_its_plane(tmp_path):
    """Only 3 m2 of a flat canopy roof are seen beside the overhang; clutter on it does not tilt the roof."""
    def canopy(xy):
        return np.where((np.abs(xy[:, 1] - 4.0) > 1.0) & (xy[:, 0] < 15.6), 2.8 + 0.6 * np.clip(15.6 - xy[:, 0], 0, 1.6), 2.8)

    annex = box(14, 2.4, 16.4, 5.6)
    _result, bodies = _step(tmp_path, [GABLE, (annex, annex, canopy)])
    low = min(bodies, key=lambda body: body.top)
    assert len(bodies) == 2
    faces = low.vertices[low.faces[low.face_roles == 2]]
    assert faces[:, :, 2].max() - faces[:, :, 2].min() < 0.25
