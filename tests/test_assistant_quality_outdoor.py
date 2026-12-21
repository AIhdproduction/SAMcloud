# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Unit tests of the outdoor quality checks (samcloud.assistant.quality.outdoor) on synthetic scenes.

Every check has a good and a bad case.  The site is 60 x 40 m (local metres, fake LV95 origin): a road strip along the
south edge, terrain everywhere else, two buildings (holes in the terrain), a tree, a manhole, a fence, a curb and a
garden wall.  All coordinates carry odd millimetre offsets so nothing lies on a grid line; meshes are constrained
Delaunay triangulations of the polygons.  Nothing here comes from a real project.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from samcloud.assistant.quality import compute_scorecard
from samcloud.assistant.quality import outdoor as O
from samcloud.assistant.quality.common import Skip
from samcloud.assistant.quality.specs import OUTDOOR_SPECS
from samcloud.bim.core.model.elements import (
    BuildingElement, BuildingParams, CurbElement, CurbParams, FenceElement, FenceParams, ManholeElement, ManholeParams,
    PavementElement, PavementParams, SiteWallElement, SiteWallParams, TerrainElement, TerrainParams, TreeElement, TreeParams,
)
from samcloud.bim.core.model.scene import ProjectSettings, Scene

FAKE_ORIGIN = (2_600_000.0, 1_200_000.0, 500.0)
SITE = box(0.0, 0.0, 60.31, 40.17)
ROAD = box(0.0, 0.0, 60.31, 6.07)
HOUSE = box(22.13, 14.21, 32.47, 22.39)  # straight flat-roof box
SHED_X0, SHED_Y0 = 40.37, 26.13  # the second building: straight triangle, or a raster staircase in the bad case
TREE_XY = (12.13, 18.27)
MANHOLE_XY = (20.17, 3.08)
FENCE_AXIS = [(57.93, 9.07), (58.11, 18.42), (57.87, 27.61)]
WALL_AXIS = [(4.07, 10.13), (4.11, 20.07), (10.03, 26.11)]
CURB_AXIS = [(1.03, 6.07), (29.91, 6.04), (58.97, 6.09)]
CARS = [("vehicle-1", box(10.31, 1.13, 14.77, 3.02)), ("vehicle-2", box(36.42, 2.11, 40.93, 4.03))]


def terrain_z(x: float, y: float) -> float:
    return 0.02 * x + 0.01 * y + 0.03 * np.sin(x * 0.37)


def mesh(polygon, z) -> tuple[list[list[float]], list[tuple[int, int, int]]]:
    """Constrained Delaunay mesh of a (multi)polygon; z is a number or a function of (x, y)."""
    vertices: list[list[float]] = []
    index: dict[tuple[float, float], int] = {}
    faces: list[tuple[int, int, int]] = []
    parts = [polygon] if polygon.geom_type == "Polygon" else list(polygon.geoms)
    for part in parts:
        for triangle in shapely.constrained_delaunay_triangles(part).geoms:
            ids = []
            for x, y in list(triangle.exterior.coords)[:3]:
                key = (round(x, 6), round(y, 6))
                if key not in index:
                    index[key] = len(vertices)
                    vertices.append([float(x), float(y), float(z(x, y) if callable(z) else z)])
                ids.append(index[key])
            if len(set(ids)) == 3:
                faces.append(tuple(ids))
    return vertices, faces


def building(element_id: str, footprint, height: float = 7.83) -> BuildingElement:
    roof_v, roof_f = mesh(footprint, height + 0.47)
    ground_v, ground_f = mesh(footprint, 0.31)
    offset = len(roof_v)
    triangles = roof_f + [(a + offset, b + offset, c + offset) for a, b, c in ground_f]
    return BuildingElement(id=element_id, params=BuildingParams(vertices=roof_v + ground_v, triangles=triangles,
                                                                face_roles=[2] * len(roof_f) + [0] * len(ground_f)))


def staircase_footprint(steps: int = 16, cell: float = 0.5):
    """A raster footprint: the cells under the diagonal, a staircase of 0.5 m steps (like a rasterised roof)."""
    cells = [box(SHED_X0 + i * cell, SHED_Y0 + j * cell, SHED_X0 + (i + 1) * cell, SHED_Y0 + (j + 1) * cell)
             for i in range(steps) for j in range(i + 1)]
    return shapely.union_all(cells).simplify(0.0)


def straight_footprint(steps: int = 16, cell: float = 0.5):
    side = steps * cell
    return Polygon([(SHED_X0, SHED_Y0), (SHED_X0 + side, SHED_Y0), (SHED_X0 + side, SHED_Y0 + side)])


def make_scene(*, road=None, terrain=None, buildings=None, extra=()) -> Scene:
    road = ROAD if road is None else road
    buildings = {"building-1": HOUSE, "building-2": straight_footprint()} if buildings is None else buildings
    if terrain is None:
        terrain = SITE.difference(ROAD)
        for footprint in buildings.values():
            terrain = terrain.difference(footprint)
    scene = Scene(settings=ProjectSettings(origin_offset=FAKE_ORIGIN))
    road_v, road_f = mesh(road, terrain_z)
    scene.add(PavementElement(id="pavement-road-1", params=PavementParams(vertices=road_v, triangles=road_f, kind="road")))
    terrain_v, terrain_f = mesh(terrain, terrain_z)
    scene.add(TerrainElement(id="terrain-0", params=TerrainParams(vertices=terrain_v, triangles=terrain_f)))
    for element_id, footprint in buildings.items():
        scene.add(building(element_id, footprint))
    scene.add(TreeElement(id="tree-1", params=TreeParams(trunk_xy=TREE_XY, height=8.07, trunk_diameter=0.31, crown_diameter=5.1),
                          evidence={"points": 1400}))
    scene.add(ManholeElement(id="manhole-1", params=ManholeParams(center=(*MANHOLE_XY, terrain_z(*MANHOLE_XY)), diameter=0.62),
                             evidence={"points": 90}))
    scene.add(FenceElement(id="fence-1", params=FenceParams(axis=[(x, y, terrain_z(x, y) + 1.2) for x, y in FENCE_AXIS], height=1.2),
                           evidence={"points": 240}))
    scene.add(SiteWallElement(id="site-wall-1", params=SiteWallParams(axis=list(WALL_AXIS), thickness=0.3, base_z=0.1, top_z=1.13),
                              evidence={"points": 310}))
    scene.add(CurbElement(id="curb-1", params=CurbParams(axis=[(x, y, terrain_z(x, y) + 0.12) for x, y in CURB_AXIS]),
                          param_origin={"height": "measured"}, evidence={"points": 400}))
    for element in extra:
        scene.add(element)
    return scene


def ctx_of(scene: Scene, project: Path | None = None) -> O.OutdoorContext:
    return O.OutdoorContext(scene=scene, project=project, scope="site")


@pytest.fixture()
def cars(monkeypatch):
    monkeypatch.setattr(O, "vehicle_footprints", lambda _ctx: list(CARS))
    return CARS


# ------------------------------------------------------------------------------------------------- whole scorecard

def test_every_outdoor_check_has_a_function_and_a_spec():
    assert [s.id for s in OUTDOOR_SPECS] == list(O.FUNCTIONS)


def test_the_clean_synthetic_site_scores_full_marks(cars):
    card = compute_scorecard(None, "site", kind="outdoor", plan=make_scene())
    failing = {c.id: c.details for c in card.checks if not c.skipped and not c.passed}
    assert failing == {}
    assert card.score == pytest.approx(100.0)
    assert {c.id for c in card.checks if c.skipped} == {"outdoor.labels", "outdoor.qa_cad",  # no project directory
                                                        "outdoor.roof_fit", "outdoor.facade_windows", "outdoor.fence_continuity",
                                                        "outdoor.pavement_boundary_fit",  # no point cloud
                                                        # P1c realism checks: no photos, no point cloud
                                                        "outdoor.photo_depth", "outdoor.photo_edges",
                                                        "outdoor.photo_silhouette", "outdoor.seen_empty",
                                                        "outdoor.facade_fit", "outdoor.roof_fit_strict",
                                                        "outdoor.roof_form_fit",  # no building mesh record
                                                        "outdoor.object_point_fit",
                                                        # nothing to judge on this site (gable roof, no windows / shrubs,
                                                        # no horizontal face pair)
                                                        "outdoor.parapet_consistent", "outdoor.windows_in_wall",
                                                        "outdoor.vegetation_in_tin", "outdoor.coplanar_duplicates",
                                                        # no facade with two windows
                                                        "outdoor.facade_window_regularity",
                                                        # no roof slabs / point cloud / windows / vegetation here
                                                        "outdoor.roof_slab_overlap", "outdoor.roof_above_points",
                                                        "outdoor.parapet_present", "outdoor.vegetation_shape_fit",
                                                        "outdoor.window_size_plausible", "outdoor.window_row_alignment",
                                                        "outdoor.window_overlap",
                                                        # no outdoor.ifc / outdoor.dxf without a project directory
                                                        "outdoor.export_attributes_complete"}
    assert card.hygiene == pytest.approx(100.0)
    assert card.seconds < 30.0


def test_scorecard_accepts_a_scene_dict(cars):
    data = make_scene().model_dump(mode="json")
    card = compute_scorecard(None, "site", kind="outdoor", plan=data)
    assert card.kind == "outdoor" and card.score == pytest.approx(100.0)


def test_scorecard_without_scene_never_raises(tmp_path):
    card = compute_scorecard(tmp_path, "site", kind="outdoor")
    assert card.score == 0.0 and all(c.details.startswith("error:") for c in card.checks)


# ---------------------------------------------------------------------------------------------------------- vehicles

def test_surface_under_vehicles_good(cars):
    check = O.check_surface_under_vehicles(ctx_of(make_scene()))
    assert check.passed and check.metrics["vehicles"] == 2


def test_surface_under_vehicles_flags_gap_under_a_car(cars):
    scene = make_scene(road=ROAD.difference(CARS[0][1].buffer(0.07)))
    check = O.check_surface_under_vehicles(ctx_of(scene))
    assert not check.passed and check.score == pytest.approx(0.5)
    assert check.metrics["gap"] == 1 and "vehicle-1" in check.details
    assert check.element_ids == ["pavement-road-1"]


def test_surface_under_vehicles_flags_terrain_island_in_the_road(cars):
    hole = CARS[0][1].buffer(0.07)
    terrain = SITE.difference(ROAD).difference(HOUSE).difference(straight_footprint()).union(hole)
    scene = make_scene(road=ROAD.difference(hole), terrain=terrain)
    check = O.check_surface_under_vehicles(ctx_of(scene))
    assert not check.passed and check.metrics["pavement_hole"] == 1
    assert "must continue under it" in check.details


def test_vehicle_footprints_reads_instances_and_skips_small_or_other_classes(tmp_path, monkeypatch):
    import samcloud.pointcloud.georeference as georeference

    classified = tmp_path / "products" / "classified"
    classified.mkdir(parents=True)
    (classified / "instances.json").write_text(json.dumps({"instances": [
        {"id": 3, "class_name": "vehicle", "bbox_min": [10.31, 1.13, 0.2], "bbox_max": [14.77, 3.02, 1.6]},
        {"id": 4, "class_name": "tree", "bbox_min": [1.0, 1.0, 0.0], "bbox_max": [3.0, 3.0, 5.0]},
        {"id": 5, "class_name": "vehicle", "bbox_min": [20.11, 1.13, 0.2], "bbox_max": [20.43, 1.41, 1.0]},
    ]}), encoding="utf-8")
    (tmp_path / "products" / "georeference.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(georeference, "load_georeference", lambda _path: {})
    monkeypatch.setattr(georeference, "enu_to_target", lambda points, _geo, _crs: np.asarray(points) + np.asarray(FAKE_ORIGIN))
    footprints = O.vehicle_footprints(ctx_of(make_scene(), tmp_path))
    assert [name for name, _polygon in footprints] == ["vehicle-3"]
    assert footprints[0][1].within(box(10.31, 1.13, 14.77, 3.02).buffer(0.01))


def test_vehicle_footprints_skips_without_instance_list(tmp_path):
    with pytest.raises(Skip):
        O.vehicle_footprints(ctx_of(make_scene(), tmp_path))


# ----------------------------------------------------------------------------------------------------------- surface

def test_surface_no_holes_good():
    check = O.check_surface_no_holes(ctx_of(make_scene()))
    assert check.passed, check.details


def test_surface_no_holes_flags_hole_in_terrain():
    terrain = SITE.difference(ROAD).difference(HOUSE).difference(straight_footprint()).difference(box(45.13, 9.31, 48.27, 12.43))
    check = O.check_surface_no_holes(ctx_of(make_scene(terrain=terrain)))
    assert not check.passed and check.metrics["holes"] == 1
    assert 9.0 < check.metrics["hole_area_m2"] < 10.5
    assert check.element_ids == ["terrain-0"] and "e=2600046" in check.details


# ------------------------------------------------------------------------------------------------------------ labels

def _labels_dxf(tmp_path: Path, *, skip: tuple[str, ...] = ()) -> Path:
    import ezdxf

    environment = tmp_path / "products" / "environment"
    environment.mkdir(parents=True)
    document = ezdxf.new("R2010")
    space = document.modelspace()

    def text(layer: str, value: str, x: float, y: float) -> None:
        if layer not in skip:
            space.add_text(value, dxfattribs={"layer": layer, "insert": (x + FAKE_ORIGIN[0], y + FAKE_ORIGIN[1])})

    house, shed = HOUSE.centroid, straight_footprint().centroid
    text("S-BLDG-TEXT", "Gebäude 1  H 8.3 m", house.x + 0.13, house.y - 0.21)
    text("S-BLDG-TEXT", "Gebäude 2  H 8.3 m", shed.x + 0.11, shed.y + 0.07)
    text("S-TREE-TEXT", "Baum H 8.1 m", TREE_XY[0] + 0.41, TREE_XY[1] + 0.33)
    text("S-MANH-TEXT", "Schacht", MANHOLE_XY[0] + 0.31, MANHOLE_XY[1] + 0.27)
    text("S-FENC-TEXT", "Zaun 1.2 m", FENCE_AXIS[1][0] - 0.61, FENCE_AXIS[1][1] + 0.13)
    text("S-WALL-TEXT", "Mauer 1.0 m", WALL_AXIS[1][0] + 0.53, WALL_AXIS[1][1] - 0.17)
    text("S-PAVE-TEXT", "Strasse", 30.17, 3.71)
    text("S-CURB-TEXT", "Randstein 12 cm", 29.93, 6.47)
    text("S-TOPO-HEIGHT", "512.31", 45.17, 30.21)  # an ignored layer never counts as a label
    document.saveas(environment / "outdoor.dxf")
    return tmp_path


def test_labels_good(tmp_path):
    check = O.check_labels(ctx_of(make_scene(), _labels_dxf(tmp_path)))
    assert check.passed, check.details
    assert check.metrics["building"] == {"total": 2, "labelled": 2}


def test_labels_flags_unlabelled_buildings_and_fences(tmp_path):
    check = O.check_labels(ctx_of(make_scene(), _labels_dxf(tmp_path, skip=("S-BLDG-TEXT", "S-FENC-TEXT"))))
    assert not check.passed
    assert set(check.element_ids) == {"building-1", "building-2", "fence-1"}
    assert check.score == pytest.approx(5 / 8)


def test_labels_skips_without_dxf(tmp_path):
    with pytest.raises(Skip):
        O.check_labels(ctx_of(make_scene(), tmp_path))


# ------------------------------------------------------------------------------------------------------------- roofs

def _roof(footprint) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    element = building("b", footprint)
    return (np.asarray(element.params.vertices, float), np.asarray(element.params.triangles, int),
            np.asarray(element.params.face_roles))


def test_roof_staircase_measures_a_raster_roof_but_not_a_straight_one():
    steps: list = []
    raster = O.roof_staircase(*_roof(staircase_footprint()), steps_out=steps)
    straight = O.roof_staircase(*_roof(straight_footprint()))
    assert raster["fraction"] > 0.3 and raster["stair_m"] > 8.0 and len(steps) > 10
    assert straight["fraction"] == 0.0 and straight["feature_m"] == pytest.approx(16.0 + 8.0 * 2 ** 0.5, abs=0.05)


def test_roof_staircase_ignores_a_single_facade_jog():
    x0, y0 = 40.37, 26.13
    jog = Polygon([(x0, y0), (x0 + 10.07, y0), (x0 + 10.07, y0 + 6.03), (x0 + 5.21, y0 + 6.03), (x0 + 5.21, y0 + 5.61), (x0, y0 + 5.61)])
    assert O.roof_staircase(*_roof(jog))["fraction"] == 0.0


def test_stair_score_calibration():
    assert O.stair_score(0.0) == 1.0
    assert O.stair_score(O.STAIR_GRACE - 0.004) == 1.0  # the straightened roofs reach up to ~2.6 %
    assert 0.55 < O.stair_score(0.10) < 0.65  # an old boxy roof
    assert O.stair_score(0.27) == 0.0


def test_roof_edges_straight_good():
    check = O.check_roof_edges_straight(ctx_of(make_scene()))
    assert check.passed and check.score == pytest.approx(1.0)


def test_roof_edges_straight_flags_raster_roof():
    scene = make_scene(buildings={"building-1": HOUSE, "building-2": staircase_footprint()})
    check = O.check_roof_edges_straight(ctx_of(scene))
    assert not check.passed and check.element_ids == ["building-2"]
    assert "raster steps" in check.details and "e=2600" in check.details
    assert check.score < 0.75


# --------------------------------------------------------------------------------------------- phantoms, duplicates

def test_no_phantoms_good():
    assert O.check_no_phantoms(ctx_of(make_scene())).passed


def test_no_phantoms_flags_fence_on_roof_and_unsupported_fence():
    on_roof = FenceElement(id="fence-2", params=FenceParams(axis=[(23.11, 18.07, 9.2), (31.53, 18.13, 9.2)], height=1.0))
    railing = FenceElement(id="fence-3", params=FenceParams(axis=[(23.11, 15.07, 9.2), (31.53, 15.13, 9.2)], height=1.0),
                           evidence={"railing": True})
    thin = FenceElement(id="fence-4", params=FenceParams(axis=[(45.17, 33.07, 1.2), (51.33, 33.11, 1.2)], height=1.2),
                        evidence={"points": 3})
    check = O.check_no_phantoms(ctx_of(make_scene(extra=(on_roof, railing, thin))))
    assert not check.passed and set(check.element_ids) == {"fence-2", "fence-4"}
    assert "fence on a roof" in check.details and "only 3 supporting points" in check.details


def test_no_duplicates_good():
    assert O.check_no_duplicates(ctx_of(make_scene())).passed


def test_no_duplicates_flags_curb_on_top_of_curb():
    twin = CurbElement(id="curb-2", params=CurbParams(axis=[(5.13, 6.13, 0.3), (27.87, 6.11, 0.6)]))
    check = O.check_no_duplicates(ctx_of(make_scene(extra=(twin,))))
    assert not check.passed and set(check.element_ids) == {"curb-1", "curb-2"}


def test_no_degenerate_good():
    assert O.check_no_degenerate(ctx_of(make_scene())).passed


def test_no_degenerate_flags_zero_area_pavement_and_implausible_tree():
    sliver_v, sliver_f = mesh(Polygon([(45.11, 30.13), (45.93, 30.17), (45.52, 30.41)]), 0.2)
    sliver = PavementElement(id="pavement-sliver", params=PavementParams(vertices=sliver_v, triangles=sliver_f, kind="path"))
    giant = TreeElement(id="tree-2", params=TreeParams(trunk_xy=(15.37, 30.21), height=87.3))
    check = O.check_no_degenerate(ctx_of(make_scene(extra=(sliver, giant))))
    assert not check.passed and set(check.element_ids) == {"pavement-sliver", "tree-2"}
    assert "zero-area pavement" in check.details and "tree height 87.3" in check.details


# ---------------------------------------------------------------------------------------------------------------- QA

def _qa(tmp_path: Path, rows: list[dict]) -> Path:
    environment = tmp_path / "products" / "environment"
    environment.mkdir(parents=True)
    (environment / "qa_cad_report.json").write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path


def test_qa_cad_good(tmp_path):
    check = O.check_qa_cad(ctx_of(make_scene(), _qa(tmp_path, [{"rule": "01_layers", "ok": True}, {"rule": "02_count", "ok": True}])))
    assert check.passed and check.metrics["rules"] == 2


def test_qa_cad_flags_failed_rule(tmp_path):
    rows = [{"rule": "01_layers", "ok": True}, {"rule": "15_count_curb", "ok": False, "value": [47, 45], "offenders": ["curb-9"]},
            {"rule": "03_extent", "ok": True}, {"rule": "04_tin", "ok": True}]
    check = O.check_qa_cad(ctx_of(make_scene(), _qa(tmp_path, rows)))
    assert not check.passed and check.score == pytest.approx(0.75)
    assert check.element_ids == ["curb-9"] and "15_count_curb" in check.details


def test_qa_cad_skips_without_report(tmp_path):
    with pytest.raises(Skip):
        O.check_qa_cad(ctx_of(make_scene(), tmp_path))


def test_surface_under_vehicles_accepts_a_hole_filled_by_a_neighbouring_pavement(cars):
    hole = CARS[0][1].buffer(0.07)
    patch_v, patch_f = mesh(hole.buffer(0.2), terrain_z)
    patch = PavementElement(id="pavement-road-2", params=PavementParams(vertices=patch_v, triangles=patch_f, kind="road"))
    terrain = SITE.difference(ROAD).difference(HOUSE).difference(straight_footprint()).union(hole)
    scene = make_scene(road=ROAD.difference(hole), terrain=terrain, extra=[patch])
    assert O.check_surface_under_vehicles(ctx_of(scene)).passed
    unfilled = make_scene(road=ROAD.difference(hole), terrain=terrain)
    assert O.check_surface_under_vehicles(ctx_of(unfilled)).metrics["pavement_hole"] == 1
