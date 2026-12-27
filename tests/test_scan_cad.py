# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scan projects: storeys by area, names from stations or terrain, storey clouds, two zones, measured walls, scan profile."""

import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pytest
from conftest import use_language
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import unary_union

from samcloud.core.configuration import CONFIG_OVERLAY_ENV
from samcloud.dxf.las_source import Frame
from samcloud.dxf.state import DxfProjectState, load_state, resolve_frame_origin, save_state
from samcloud.scan_cad.levels import complete_levels, detect_scan_levels, storey_area, storey_token, wall_yaw
from samcloud.ortho.vector.raster_grid import RasterGrid
from samcloud.scan_cad.project import activate_scan_profile, set_map_reference, storey_cloud
from samcloud.scan_cad.split import split_storeys
from samcloud.scan_cad.walls import ScanWalls, ScanWallSettings, extract_faces, pair_faces, scan_openings, wall_band

VOXEL = 0.10


@pytest.fixture()
def scan_profile(tmp_path, monkeypatch):
    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)
    monkeypatch.setenv(CONFIG_OVERLAY_ENV, "")
    (tmp_path / "products").mkdir(exist_ok=True)
    (tmp_path / "products" / "scan_views.json").write_text(json.dumps({"stations": []}), encoding="utf-8")
    assert activate_scan_profile(tmp_path)
    return tmp_path


def _plate(x0, y0, x1, y1, z, code, step=VOXEL):
    x, y = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, float(z)))), np.full(x.size, code, dtype=np.uint8)


def _join(parts):
    return np.vstack([xyz for xyz, _ in parts]), np.concatenate([codes for _, codes in parts])


def _building():
    """Three 100 m2 storeys, a landing (3 m2) between them and a fourth storey of 9 m2 above."""
    parts = []
    for floor in (0.0, 4.6, 9.2):
        parts += [_plate(0, 0, 10, 10, floor, 102), _plate(0, 0, 10, 10, floor + 3.6, 101)]
    parts += [_plate(0, 0, 1.5, 2, 6.9, 102), _plate(0, 0, 3, 3, 13.8, 102), _plate(0, 0, 3, 3, 16.2, 101)]
    return _join(parts)


def _project(root: Path, xyz, scans):
    folder = root / "products" / "dxf"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "preview.npz", xyz=xyz, voxel_size=np.array(VOXEL), origin=np.zeros(3), scale_factor=1.0)
    (root / "products" / "scan_views.json").write_text(json.dumps({"stations": scans}), encoding="utf-8")


def _scan(name, z, scene="indoor"):
    return {"name": name, "scene": scene, "scanner_position": [5.0, 5.0, z]}


@pytest.mark.parametrize("name,token", [("05_1OG 096", "1OG"), ("02_UG2 029", "UG2"), ("04_EG 083", "EG"), ("1. OG Raum 3", "1OG"),
                                        ("Scan_017", None), ("01_Aussen 001", None), ("REGAL 3", None), ("02_EG 2", "EG"), ("OG2_7", "OG2")])
def test_storey_token(name, token):
    assert storey_token(name) == token


def test_levels_by_area_with_station_names_and_a_small_top_storey(scan_profile):
    xyz, classes = _building()
    # the second station of the top storey stands on the landing below it
    scans = [_scan("01_UG1 1", 1.4), _scan("02_EG 2", 6.0), _scan("03_1OG 3", 10.6), _scan("04_2OG 4", 15.2), _scan("04_2OG 5", 12.9),
             _scan("00_Aussen 9", 6.0, "outdoor")]
    _project(scan_profile, xyz, scans)
    levels = detect_scan_levels(scan_profile, DxfProjectState(), xyz, classes)
    assert [level["name"] for level in levels] == ["UG1", "EG", "1OG", "2OG"]
    assert [level["floor_z"] for level in levels] == pytest.approx([0.0, 4.6, 9.2, 13.8], abs=0.03)
    assert [level["id"] for level in levels] == ["level_1", "level_2", "level_3", "level_4"]
    assert levels[-1]["ceiling_z"] == pytest.approx(16.2, abs=0.05)


def test_small_scan_has_storeys_and_a_large_one_keeps_the_limit(scan_profile):
    parts = [_plate(0, 0, 4, 3, 0.0, 102), _plate(0, 0, 4, 3, 2.5, 101), _plate(0, 0, 4, 3, 2.9, 102), _plate(0, 0, 4, 3, 5.4, 101)]
    xyz, classes = _join(parts)
    _project(scan_profile, xyz, [{**_scan("Scan_001", 1.5), "label": "02_EG 1"}, {**_scan("Scan_002", 4.4), "label": "03_1OG 2"}])
    assert [level["name"] for level in detect_scan_levels(scan_profile, DxfProjectState(), xyz, classes)] == ["EG", "1OG"]
    floor = np.concatenate([np.zeros(100_000), np.full(100, 3.0)])
    assert storey_area(floor, 0.1, 0.05, 25.0) == 25.0 and storey_area(floor[:1200], 0.1, 0.05, 25.0) == pytest.approx(3.0)
    assert storey_area(np.zeros(0), 0.1, 0.05, 25.0) == 25.0


def test_stations_of_a_reduced_local_scan_lose_the_same_origin(tmp_path, monkeypatch):
    from samcloud.pointcloud import georeference
    from samcloud.scan_cad.project import stations

    _project(tmp_path, np.zeros((1, 3)), [_scan("1", 1.5), {"name": "2"}])
    monkeypatch.setattr(georeference, "local_scan_origin", lambda project: np.array([4.0, 3.0, 1.0]), raising=False)
    assert [item.get("scanner_position") for item in stations(tmp_path)] == [[1.0, 2.0, 0.5], None]


def test_one_storey_with_an_outdoor_zone_gets_the_combined_building(tmp_path, monkeypatch):
    from samcloud.bim import building_export
    from samcloud.scan_cad.outdoor import site_project

    seen = []
    monkeypatch.setattr(building_export, "level_plan_models", lambda _: [SimpleNamespace(level_id="level_1")])
    monkeypatch.setattr(building_export, "export_single_level_building", lambda _: seen.append("single"))
    monkeypatch.setattr(building_export, "_compatible", lambda _: seen.append("combined") or "stop here")
    building_export.export_building_ifc(tmp_path)
    scene = site_project(tmp_path) / "products" / "environment" / "cache" / "scene.pkl"
    scene.parent.mkdir(parents=True)
    scene.write_bytes(b"")
    building_export.export_building_ifc(tmp_path)  # left over from a capture that no longer shows both sides
    (tmp_path / "products" / "scan_views.json").write_text('{"stations": []}')
    building_export.export_building_ifc(tmp_path)
    assert seen == ["single", "single", "combined"]


@pytest.mark.parametrize("language", ["de", "en", None])
def test_storey_job_writes_the_dxf_texts_in_the_app_language(tmp_path, monkeypatch, language):
    from samcloud.dxf import job_runner
    from samcloud.scan_cad import run as scan_run

    if language:
        use_language(monkeypatch, language)
    else:
        monkeypatch.setattr(job_runner, "dxf_text_language", lambda: None)
    commands = []
    monkeypatch.setattr(scan_run.subprocess, "run", lambda command, **_: commands.append(command))
    scan_run._job(tmp_path, tmp_path / "cloud.las", "prepare_levels")
    scan_run._job(tmp_path, tmp_path / "cloud.las", "run_all", "--level", "level_1")
    assert "--lang" not in commands[0]  # writes no DXF
    assert commands[1][-2:] == (["--lang", language] if language else ["--level", "level_1"])


def test_names_from_terrain_and_neutral_numbers():
    levels = [{"id": f"level_{i}", "name": str(i), "floor_z": z, "ceiling_z": None} for i, z in enumerate((0.0, 4.6, 9.2), 1)]
    none = np.zeros((0, 3))
    names = lambda **kw: [level["name"] for level in complete_levels(levels, [], none, np.zeros(0, np.uint8), **kw)]  # noqa: E731
    assert names(terrain_z=4.3) == ["UG1", "EG", "1OG"]
    assert names() == ["1", "2", "3"]


def test_wall_yaw_is_accurate_enough_for_a_long_building():
    rng = np.random.default_rng(1)
    walls = np.vstack([np.column_stack((rng.uniform(0, 60, 4000), np.full(4000, y))) for y in (0.0, 5.0, 12.0)]
                      + [np.column_stack((np.full(4000, x), rng.uniform(0, 12, 4000))) for x in (0.0, 20.0, 60.0)])
    angle = np.radians(7.31)
    turned = walls @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    assert np.degrees(wall_yaw(turned)) == pytest.approx(-7.31, abs=0.01)


def _write_scan(path: Path, xyz, classes, zones):
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales, header.offsets = np.full(3, 0.001), np.zeros(3)
    header.add_extra_dim(laspy.ExtraBytesParams("zone", "uint8"))
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = xyz.T
    cloud.classification, cloud.zone = classes, zones
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud.write(path)


def _split_project(root: Path):
    """Two storeys; the hall (x > 6) runs through both; an outdoor strip beside the house."""
    indoor = _join([_plate(0, 0, 12, 8, 0.0, 102), _plate(0, 0, 6, 8, 3.6, 101), _plate(0, 0, 6, 8, 4.0, 102), _plate(0, 0, 12, 8, 7.6, 101),
                    _plate(0, 0, 12, 8, 1.0, 117), _plate(30, 0, 32, 1, 1.0, 100), _plate(0, 0, 6, 8, 1.5, 6)])
    facade = np.column_stack((np.full(200, -0.4), np.linspace(1, 6, 200), np.linspace(0.5, 3.0, 200))), np.full(200, 6, dtype=np.uint8)
    outdoor = _join([_plate(-5, -5, 0, 8, 0.1, 2), facade])
    xyz, classes = np.vstack((indoor[0], outdoor[0])), np.concatenate((indoor[1], outdoor[1]))
    source = root / "products" / "classified" / "classified.las"
    _write_scan(source, xyz, classes, np.r_[np.full(len(indoor[0]), 1), np.full(len(outdoor[0]), 2)].astype(np.uint8))
    levels = [{"id": "level_1", "name": "EG", "floor_z": 0.0, "ceiling_z": 3.6}, {"id": "level_2", "name": "1OG", "floor_z": 4.0, "ceiling_z": 7.6}]
    save_state(root, DxfProjectState(levels=levels))
    return source, split_storeys(root, source, Frame(np.zeros(3)), levels, (xyz.min(axis=0), xyz.max(axis=0)))


def test_storey_clouds_hold_one_storey_and_the_outdoor_zone_apart(tmp_path):
    _, manifest = _split_project(tmp_path)
    ground = laspy.read(storey_cloud(tmp_path, "level_1"))
    xyz = np.column_stack((ground.x, ground.y, ground.z))
    codes = np.asarray(ground.classification)
    assert not np.isin(codes, (2, 6)).any()  # outdoor ground, facade seen through a window
    assert xyz[:, 0].max() < 20  # the reflection at x = 30 has no floor or ceiling
    ceiling = xyz[(codes == 101) & (xyz[:, 2] > 7)]
    assert len(ceiling) and ceiling[:, 0].min() > 5.0  # the hall keeps its ceiling two storeys up, the rooms beside it do not
    assert manifest["levels"]["level_1"]["double_height_m2"] == pytest.approx(48, abs=8)
    outside = laspy.read(tmp_path / "products" / "scan_cad" / manifest["outdoor"]["file"])
    assert ((codes == 100) & (np.abs(xyz[:, 0] + 0.4) < 0.01)).sum() == 200  # the facade is the outer face of the storey wall
    assert set(np.unique(outside.classification)) == {2, 6} and manifest["outdoor"]["points"] == len(outside)


def test_a_wall_seen_from_inside_stays_whole_however_often_it_was_seen_from_outside(tmp_path):
    side, up = np.meshgrid(np.linspace(0, 8, 161), np.linspace(0.05, 2.5, 50))
    inner = np.column_stack((np.full(side.size, 0.05), side.ravel(), up.ravel()))  # the outer wall from the room
    room = _join([_plate(0, 0, 6, 8, 0.0, 102), _plate(3, 0, 6, 8, 2.6, 101)])  # no ceiling was seen along the wall
    outer = np.repeat(inner - [0.35, 0, 0], 4, axis=0)
    garden = _plate(-8, -5, 0, 12, -0.1, 2)
    xyz = np.vstack((room[0], inner, outer, garden[0]))
    classes = np.concatenate((room[1], np.full(len(inner), 100), np.full(len(outer), 6), garden[1])).astype(np.uint8)
    source = tmp_path / "products" / "classified" / "classified.las"
    _write_scan(source, xyz, classes, np.r_[np.full(len(room[0]) + len(inner), 1), np.full(len(outer) + len(garden[0]), 2)].astype(np.uint8))
    levels = [{"id": "level_1", "name": "EG", "floor_z": 0.0, "ceiling_z": 2.6}]
    save_state(tmp_path, DxfProjectState(levels=levels))
    split_storeys(tmp_path, source, Frame(np.zeros(3)), levels, (xyz.min(axis=0), xyz.max(axis=0)))
    storey = laspy.read(storey_cloud(tmp_path, "level_1"))
    kept = (np.asarray(storey.classification) == 100) & (np.abs(np.asarray(storey.x) - 0.05) < 0.01)
    assert kept.sum() == len(inner)


def test_outdated_storey_cloud_is_refused(tmp_path):
    source, _ = _split_project(tmp_path)
    assert storey_cloud(tmp_path, "level_1").is_file()
    assert storey_cloud(tmp_path, None) is None
    with source.open("ab") as file:
        file.write(b"x")
    with pytest.raises(RuntimeError, match="outdated"):
        storey_cloud(tmp_path, "level_1")


def _older_split(project: Path) -> Path:
    """The storey clouds as an older version left them."""
    path = project / "products" / "scan_cad" / "clouds.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**manifest, "split_key": "older"}), encoding="utf-8")
    return path


def test_a_storey_drawn_again_never_uses_clouds_an_older_version_split(tmp_path, monkeypatch):
    from samcloud.bim import building_export
    from samcloud.dxf import jobs
    from samcloud.scan_cad import run as scan_run
    from samcloud.scan_cad.split import clouds_state

    monkeypatch.setenv(CONFIG_OVERLAY_ENV, str(Path(__file__).resolve().parents[1] / "config" / "scan_profile.yaml"))
    monkeypatch.delenv(scan_run.PART_OF_RUN_ENV, raising=False)
    source, _ = _split_project(tmp_path)
    (tmp_path / "products" / "scan_views.json").write_text('{"stations": []}', encoding="utf-8")
    splits, real = [], scan_run.split_project
    monkeypatch.setattr(scan_run, "plan_frame", lambda *_: Frame(np.zeros(3)))
    monkeypatch.setattr(scan_run, "split_project", lambda *given: (splits.append(1), real(*given))[1])
    monkeypatch.setattr(scan_run, "_job", lambda *_: None)
    monkeypatch.setattr(building_export, "export_building_ifc", lambda *_: {"written": True})
    assert clouds_state(tmp_path, source) == "current"
    scan_run.run(tmp_path, source, ["level_1"])
    assert jobs._storey_source(tmp_path, source, "level_2").name == "level_2.las" and not splits  # the same clouds are kept
    _older_split(tmp_path)
    assert clouds_state(tmp_path, source) == "old"
    scan_run.run(tmp_path, source, ["level_1"])  # --levels
    assert len(splits) == 1 and clouds_state(tmp_path, source) == "current"
    _older_split(tmp_path)
    jobs._storey_source(tmp_path, source, "level_1")  # one storey on the DXF page
    assert len(splits) == 2 and clouds_state(tmp_path, source) == "current"
    state = load_state(tmp_path)
    state.levels[1]["floor_z"] = 4.3
    save_state(tmp_path, state)
    assert clouds_state(tmp_path, source) == "other"  # refused as before, the storeys are to be detected again
    with pytest.raises(RuntimeError, match="outdated"):
        jobs._storey_source(tmp_path, source, "level_2")


def test_a_full_run_splits_only_when_the_clouds_would_change(tmp_path, monkeypatch):
    from samcloud.bim import building_export
    from samcloud.scan_cad import outdoor
    from samcloud.scan_cad import run as scan_run

    monkeypatch.setenv(CONFIG_OVERLAY_ENV, str(Path(__file__).resolve().parents[1] / "config" / "scan_profile.yaml"))
    source, _ = _split_project(tmp_path)
    (tmp_path / "products" / "scan_views.json").write_text('{"stations": []}', encoding="utf-8")
    splits, real = [], scan_run.split_project
    monkeypatch.setattr(scan_run, "plan_frame", lambda *_: Frame(np.zeros(3)))
    monkeypatch.setattr(scan_run, "split_project", lambda *given: (splits.append(1), real(*given))[1])
    monkeypatch.setattr(scan_run, "_job", lambda *_: None)
    monkeypatch.setattr(outdoor, "write_site_project", lambda *_: None)
    monkeypatch.setattr(building_export, "export_building_ifc", lambda *_: {"written": True})
    scan_run.run(tmp_path, source)
    assert not splits
    (tmp_path / "reports" / "scan_cad.json").write_text("{}", encoding="utf-8")
    _older_split(tmp_path)
    scan_run.run(tmp_path, source)
    assert len(splits) == 1


def test_photo_projects_never_see_the_scan_profile(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv(CONFIG_OVERLAY_ENV, "")
    assert not activate_scan_profile(tmp_path) and os.environ[CONFIG_OVERLAY_ENV] == ""
    assert storey_cloud(tmp_path, "level_1") is None


def test_scan_profile_reaches_the_structure_detectors(scan_profile):
    from samcloud.ortho.vector.structure.common import load_structure_settings

    assert load_structure_settings().column_max_section_m == 1.2


def test_scan_profile_loads_and_allows_thick_walls(scan_profile):
    from samcloud.cad_snap.config import load_cad_snap_settings
    from samcloud.dxf.config import load_dxf_config
    from samcloud.ortho.config import load_ortho_config
    from samcloud.ortho.plan import load_clean_plan_settings

    assert load_dxf_config().levels.min_floor_area_m2 > 0
    assert load_clean_plan_settings().walls.max_thickness_m == pytest.approx(0.9)
    assert load_clean_plan_settings().indoor_vertical.lowest_ceiling_m == pytest.approx(2.0)
    assert not load_cad_snap_settings().enabled
    assert load_ortho_config().point_colours


def _wall_surface(x0, y0, x1, y1, station, low=0.2, high=2.5, seed=0):
    """Points of a wall face with 1 cm noise, and the vector to the station that saw them."""
    length = np.hypot(x1 - x0, y1 - y0)
    along, height = np.meshgrid(np.arange(0, length, 0.02), np.arange(low, high, 0.05))
    direction = np.array([x1 - x0, y1 - y0]) / length
    noise = np.random.default_rng(seed).normal(0, 0.005, along.size)
    xy = np.array([x0, y0]) + np.outer(along.ravel(), direction) + np.outer(noise, [-direction[1], direction[0]])
    return np.column_stack((xy, height.ravel())), np.asarray(station, dtype=float) - xy


def _walls_of(*surfaces, **settings):
    points, seen = np.vstack([p for p, _ in surfaces]), np.vstack([s for _, s in surfaces])
    configured = ScanWallSettings(**settings)
    faces = extract_faces(points, seen, np.zeros(len(points), dtype=bool), configured)
    return ScanWalls(faces, pair_faces(faces, configured))


@pytest.mark.parametrize("thickness", [0.05, 0.12, 0.35, 0.80])
def test_wall_thickness_is_measured_between_faces_seen_from_two_rooms(thickness):
    scan = _walls_of(_wall_surface(0, 0, 5, 0, (2, -3)), _wall_surface(0, thickness, 5, thickness, (2, 4), seed=1))
    assert [wall.evidence for wall in scan.walls] == ["two-sided"]
    assert scan.walls[0].thickness == pytest.approx(thickness, abs=0.01)
    assert wall_band(scan.faces[scan.walls[0].face], scan.walls[0]).centroid.y == pytest.approx(thickness / 2, abs=0.01)


def test_two_walls_of_a_narrow_shaft_are_no_thick_wall():
    scan = _walls_of(_wall_surface(0, 0, 5, 0, (2, 0.4)), _wall_surface(0, 0.8, 5, 0.8, (2, 0.4), seed=1))
    assert [(wall.evidence, wall.thickness) for wall in scan.walls] == [("one-sided", 0.20)] * 2
    assert sorted(wall_band(scan.faces[wall.face], wall).centroid.y > 0.4 for wall in scan.walls) == [False, True]  # solid away from the shaft


def test_slanted_wall_is_found_and_a_parapet_is_not():
    scan = _walls_of(_wall_surface(0, 0, 3, 1.2, (2, -3)), _wall_surface(0, 5, 5, 5, (2, 3), high=1.1))
    assert len(scan.walls) == 1
    assert np.degrees(np.arctan2(*scan.faces[scan.walls[0].face].direction[::-1])) % 180 == pytest.approx(21.8, abs=0.5)


@pytest.mark.parametrize("floor_free,kinds", [(True, ["passage"]), (False, [])])
def test_lintel_keeps_the_wall_and_opens_only_over_free_floor(floor_free, kinds):
    surfaces = []
    for y, station in ((0.0, (2, -3)), (0.2, (2, 4))):
        surfaces += [_wall_surface(0, y, 2, y, station), _wall_surface(2, y, 3, y, station, low=2.0, high=2.7), _wall_surface(3, y, 5, y, station)]
    scan = _walls_of(*surfaces)
    assert len(scan.walls) == 1 and scan.walls[0].end - scan.walls[0].start == pytest.approx(5.0, abs=0.1)
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty = np.zeros((80, 140), dtype=bool)
    openings = scan_openings(scan, [], empty | floor_free, empty, empty, grid, 1.0)
    assert [opening.kind for opening in openings] == kinds
    if kinds:
        assert openings[0].center == pytest.approx((2.5, 0.1), abs=0.05) and openings[0].width == pytest.approx(1.0, abs=0.12)


def test_gap_between_walls_with_an_open_leaf_beside_it_is_a_door():
    surfaces = [_wall_surface(x0, y, x1, y, station) for y, station in ((0.0, (2, -3)), (0.2, (2, 4))) for x0, x1 in ((0, 2), (3, 5))]
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty, leaf = np.zeros((80, 140), dtype=bool), np.zeros((80, 140), dtype=bool)
    leaf[18:36, 60:63] = True  # x 2.0-2.15, y 0.2-1.1
    scan = _walls_of(*surfaces)
    assert [opening.kind for opening in scan_openings(scan, [], empty, leaf, empty, grid, 1.0)] == ["DOOR"]
    assert scan_openings(scan, [], empty, empty, empty, grid, 1.0) == []


def test_wall_surface_another_scan_looked_through_is_a_closed_door():
    from dataclasses import replace

    from samcloud.ortho.vector.indoor import Opening

    scan = _walls_of(_wall_surface(0, 0, 5, 0, (2, -3)))  # solid from y 0 to 0.2
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty = np.zeros((80, 140), dtype=bool)

    def looked_through(low, walls=scan, known=(), beside=0.0):
        x, z = (values.ravel() for values in np.meshgrid(np.concatenate((np.arange(2.0, 3.0, 0.01), 3.0 + np.arange(0.1, beside, 0.01))), np.arange(low, 2.0, 0.04)))
        through = np.column_stack((x, np.full(x.size, 0.1), z))
        scanner = np.tile((2.5, 1.5, 1.6), (x.size, 1))
        rays = np.hstack((scanner, scanner + 2.5 * (through - scanner)))
        return scan_openings(replace(walls, rays=rays), list(known), empty, empty if not known else ~empty, empty, grid, 1.0)

    (door,) = looked_through(0.0)
    assert door.kind == "DOOR" and door.width == pytest.approx(1.0, abs=0.11) and door.center == pytest.approx((2.5, 0.1), abs=0.06)
    assert door.evidence == "scan-ray"
    for centre, width, right in (((2.3, 0.1), 0.8, door), ((2.0, 0.1), 2.0, None)):  # off by 0.2 m; a double door with one leaf open
        known = Opening("DOOR", centre, width, 0.0, 0.2)
        (item,) = looked_through(0.0, known=[known])
        assert (item.center, item.width, item.evidence) == ((right or known).center, (right or known).width, "scan-ray")
    x, z = (values.ravel() for values in np.meshgrid(np.arange(0, 5, 0.02), np.arange(0.1, 2.4, 0.04)))
    for code, doors in ((100, 0), (103, 1)):  # an image in a pane also lies behind a plain wall
        frames = np.column_stack((x, np.zeros(x.size), z, np.where((x > 2) & (x < 3), code, 100)))
        assert len(looked_through(0.0, replace(scan, frames=frames))) == doors
    assert looked_through(1.0) == []  # a mirror or a hatch
    assert looked_through(0.0, beside=0.5) == []  # no jamb stops the rays: a moved partition
    assert looked_through(0.0, replace(scan, walls=[replace(scan.walls[0], exterior=True)])) == []  # the glass of a front


def _rays_through(x, at_y):
    """Rays that pass the plane y = ``at_y`` at ``x`` from floor to head height."""
    x, z = (values.ravel() for values in np.meshgrid(x, np.arange(0.0, 2.0, 0.04)))
    through, scanner = np.column_stack((x, np.full(x.size, at_y), z)), np.tile((2.5, at_y + 1.4, 1.6), (x.size, 1))
    return np.hstack((scanner, scanner + 1.2 * (through - scanner)))  # ends before the front beside


def test_entrance_closed_in_every_scan_is_a_door():
    from dataclasses import replace

    scan = _walls_of(_wall_surface(0, 0, 5, 0, (2, -3)))  # solid from y 0 to 0.2
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty = np.zeros((80, 140), dtype=bool)

    def closed(door_to=2.1, exterior=True, walls=scan, floor=empty, width=0.9, glass=True, share=1.0):
        x, z = (values.ravel() for values in np.meshgrid(np.arange(0.005, 5, 0.01), np.arange(0.005, 2.4, 0.02)))
        code = np.where((x > 2) & (x < 2 + width) & (z < door_to) & (np.random.default_rng(0).random(x.size) < share), 103, 100)
        if glass:
            code[(x > 2.1) & (x < 1.9 + width) & (z > 1.05) & (z < 1.9)] = 104
        frames = np.column_stack((x, np.full(x.size, 0.02), z, code))
        return scan_openings(replace(walls, frames=frames, walls=[replace(wall, exterior=exterior) for wall in walls.walls]), [], floor, empty, empty, grid, 1.0)

    (door,) = closed()
    assert (door.kind, door.evidence) == ("DOOR", "scan-ray") and door.center == pytest.approx((2.45, 0.1), abs=0.04) and door.width == pytest.approx(0.9, abs=0.06)
    pane = SimpleNamespace(center=np.array((3.05, 0.1)), axis=np.array((1.0, 0.0)), width=0.5, thickness=0.2, sill=1.0, head=1.9, window_frame=0.9, leaf=False)
    (door,) = closed(walls=replace(scan, windows=[pane]))  # a fixed panel, its pane begins at x 2.8
    assert door.center[0] + door.width / 2 == pytest.approx(2.8, abs=0.01) and door.width == pytest.approx(0.8, abs=0.04)
    assert closed(exterior=False) == [] and closed(door_to=0.7) == []  # a cupboard called door; a chest in front of the wall
    assert closed(door_to=1.0) == []  # a window whose parapet is called door and whose pane was not read
    assert closed(door_to=1.1, glass=False) == []  # a fitted cupboard
    assert closed(glass=False) == [] and closed(door_to=2.4, width=2.8, glass=False) == []  # a cladding up to the ceiling, narrow and wide
    assert closed(width=2.5) == [] and closed(width=2.5, glass=False) == []  # a garage gate, with and without glass
    assert closed(glass=False, share=0.5) == []  # half of a wall called door
    inner = [_wall_surface(x0, -0.6, x1, -0.6, (2, -3), low=low) for x0, x1, low in ((0, 2, 0.0), (2, 3, 2.0), (3, 5, 0.0))]  # with a passage
    both = closed(walls=_walls_of(_wall_surface(0, 0, 5, 0, (2, -3)), *inner), floor=~empty)
    assert sorted(item.kind for item in both) == ["DOOR", "passage"]


def test_closed_door_without_glass_needs_a_step_and_a_handle_or_a_frame():
    from dataclasses import replace

    scan = _walls_of(_wall_surface(0, 0, 5, 0, (2, -3)))  # surface at y 0, wall behind it to y 0.2, seen from y -3
    grid, empty = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80), np.zeros((80, 140), dtype=bool)
    side = np.sign(scan.faces[scan.walls[0].face].facing[1])  # into the room

    def closed(step=-0.02, handle=True, width=0.9, frame=False, wall_behind=False, tilt=0.0, notice=False, neighbour=False, known=()):
        x, z = (values.ravel() for values in np.meshgrid(np.arange(0.005, 5, 0.01), np.arange(0.105, 2.4, 0.02)))
        leaf = (x > 2) & (x < 2 + width) & (z < 2.1)
        parts = [np.column_stack((x, side * np.where(leaf, step + tilt * (x - 2), 0.0), z, np.where(leaf & ~(notice & (x > 2.35) & (x < 2.65) & (z > 0.4)) | notice & leaf & (z > 1.9) | neighbour & (x > 1.3) & (x <= 2) & (z > 0.8) & (z < 2.1), 103, 100)))]
        if handle:
            u, v = (values.ravel() for values in np.meshgrid(np.arange(2.05, 2.17, 0.01), np.arange(1.0, 1.04, 0.01)))
            parts.append(np.column_stack((u, np.full(u.size, side * (step + 0.05)), v, np.full(u.size, 103))))
        if frame:
            v = np.arange(0.105, 2.1, 0.02)
            parts += [np.column_stack((np.full(v.size, at), np.full(v.size, side * (step + 0.06)), v, np.full(v.size, 100))) for at in (1.99, 2.01 + width)]
            u = np.arange(2.0, 2 + width, 0.01)
            parts.append(np.column_stack((u, np.full(u.size, side * (step + 0.06)), np.full(u.size, 2.1), np.full(u.size, 100))))
        if wall_behind:
            parts.append(np.column_stack((x[leaf], np.full(leaf.sum(), side * (step - 0.3)), z[leaf], np.full(leaf.sum(), 100))))
        return scan_openings(replace(scan, frames=np.vstack(parts)), list(known), empty, ~empty if known else empty, empty, grid, 1.0)

    from samcloud.ortho.vector.indoor import Opening

    (door,) = closed(known=[Opening("DOOR", (2.55, 0.1), 0.8, 0.0, 0.2, evidence="scan-wall")])
    assert door.evidence == "scan-leaf" and door.width == pytest.approx(0.9, abs=0.08)  # found before by less, measured now
    for case in (dict(), dict(step=0.02), dict(width=1.8), dict(handle=False, frame=True), dict(step=0.0, handle=False, frame=True, notice=True)):  # set back, proud, double, a lift, notices on a flush leaf
        (door,) = closed(**case)
        width = case.get("width", 0.9)
        assert door.kind == "DOOR" and door.center[0] == pytest.approx(2 + width / 2, abs=0.04) and door.width == pytest.approx(width, abs=0.08)
    assert closed(step=0.0) == []  # a stretch of wall called door, with a switch
    assert closed(handle=False) == [] == closed(step=0.0, handle=False, notice=True)  # panelling, a wall with a notice
    assert closed(width=3.0) == []  # a gate
    assert any(door.width == pytest.approx(2.0, abs=0.08) for door in closed(width=2.0, neighbour=True))  # a leaf called wall further down beside it
    assert closed(step=0.02, wall_behind=True) == []  # a fitted cupboard
    assert closed(tilt=0.1) == []  # a leaf that stands ajar


def test_leaf_of_a_glass_door_needs_stiles_and_a_handle():
    from samcloud.scan_cad.walls import _glass_leaves

    def leaves(handle=True, sill=0.13, grip=1.0, stile=103):
        x, z = (values.ravel() for values in np.meshgrid(np.arange(0.005, 1.1, 0.01), np.arange(0.105, 2.4, 0.02)))
        frames = np.column_stack((x, np.zeros(x.size), z, np.where((x < 0.1) | (x > 1.0), stile, 104)))
        if handle:
            frames = np.vstack((frames, [(0.05, 0.05, grip + step, 103) for step in np.arange(-0.05, 0.05, 0.004)]))
        pane = SimpleNamespace(center=np.array((0.55, 0.0)), axis=np.array((1.0, 0.0)), width=1.0, thickness=0.1, sill=sill, head=2.4, window_frame=0.9, leaf=True)
        scan = ScanWalls([], [], [pane], frames=frames)
        gap = [(np.array((0.55, 0.0)), np.array((1.0, 0.0)), 1.0, 0.1)]
        assert len(_glass_leaves(ScanWalls([], [], frames=frames), gap)) == len(_glass_leaves(scan, [])) or sill > 0.25
        both = np.vstack((frames, frames[frames[:, 1] == 0] + (1.1, 0, 0, 0)))  # and a second leaf without a handle
        assert len(_glass_leaves(ScanWalls([], [], frames=both), [gap[0], (gap[0][0] + (1.1, 0), *gap[0][1:])])) == 2 * len(_glass_leaves(scan, [])) or sill > 0.25
        return len(_glass_leaves(scan, []))

    assert leaves() == 1
    assert leaves(handle=False) == 0  # a fixed pane beside the door
    assert leaves(sill=0.9) == 0  # a window
    assert leaves(grip=1.6) == 0  # a sign on the glass
    assert leaves(stile=104) == 0  # a shop window


def test_front_goes_on_behind_what_hides_a_pane_but_not_across_a_way_out():
    from samcloud.scan_cad.glazing import _rows_to_next_wall
    from samcloud.scan_cad.walls import ScanFace, ScanWall

    def reach(parapet=True, gap=1.5, second="glazing", exterior=True, glass=False, already=None):
        """End of a glazed wall of 3 m; ``gap`` metres on the next one begins, or a wall crosses."""
        line = lambda a, b, facing: ScanFace(np.array(a, float), np.array(b, float), np.array(facing, float), False, np.ones(60, dtype=bool))
        beside = line((3 + gap, 0), (6 + gap, 0), (0, 1)) if second == "glazing" else line((3 + gap, -2), (3 + gap, 1), (-1, 0))
        scan = ScanWalls([line((0, 0), (3, 0), (0, 1)), beside], [ScanWall(0, 0.0, 3.0, 0.1, exterior, "glazing"), ScanWall(1, 0.0, 3.0, 0.1, True, "two-sided")])
        if already is not None:  # the front itself goes on beside its end, a few centimetres off its line
            scan.faces.append(line((already, -0.17), (already + 3, -0.17), (0, 1)))
            scan.walls.append(ScanWall(2, 0.0, 3.0, 0.1, True, "glazing"))
        x, z = (values.ravel() for values in np.meshgrid(np.arange(3, 3 + gap, 0.02), np.arange(0.72, 0.88, 0.02)))
        points = np.column_stack((x, np.full(x.size, -0.05), z, np.full(x.size, 104)))
        if glass:
            points = np.vstack([points + (0, 0, step, 0) for step in np.arange(-0.6, 0.6, 0.05)])
        scan = _rows_to_next_wall(scan, points if parapet else points[points[:, 0] < 3.6])
        assert all(len(scan.faces[wall.face].solid) == pytest.approx((wall.end - wall.start) / 0.05, abs=1) for wall in scan.walls)
        return scan.walls[0].end - scan.walls[0].start

    assert reach() == pytest.approx(4.5) and reach(second="crossing") == pytest.approx(4.5, abs=0.06)
    assert reach(second="crossing", already=2.9) == 3.0
    assert reach(parapet=False) == 3.0  # a passage in the front
    assert reach(glass=True) == 3.0  # the leaf of a glass door
    assert reach(gap=3.0) == 3.0 and reach(exterior=False) == 3.0


def test_facing_and_structure_of_a_front_are_one_wall():
    from samcloud.scan_cad.walls import ScanFace, ScanWall, leaves_as_one_wall

    def merged(*layers, exterior=True, **limit):
        """Layers (x of the front face, thickness, y0, y1), solid towards -x."""
        faces = [ScanFace(np.array((x, y0)), np.array((x, y1)), np.array((1.0, 0.0))) for x, _, y0, y1 in layers]
        scan = leaves_as_one_wall(ScanWalls(faces, [ScanWall(i, 0.0, y1 - y0, t, exterior, "two-sided") for i, (_, t, y0, y1) in enumerate(layers)]), **limit)
        return sorted(tuple(round(value, 3) for value in wall_band(scan.faces[wall.face], wall).bounds) for wall in scan.walls)

    assert merged((0.0, 0.10, 0, 3), (-0.15, 0.15, 0.1, 3)) == [(-0.3, 0.0, 0.0, 3.0)]  # the shorter layer behind
    assert merged((-0.15, 0.15, 0, 3), (0.0, 0.10, 0.1, 3)) == [(-0.3, 0.0, 0.0, 3.0)]  # and before it
    assert len(merged((0.0, 0.10, 0, 3), (-0.4, 0.15, 0, 3))) == 2  # a corridor or a balcony between them
    assert len(merged((0.0, 0.10, 0, 3), (-0.15, 0.15, 0.1, 3), widest_m=0.25)) == 2
    assert len(merged((0.0, 0.10, 0, 3), (-0.15, 0.15, 0, 1))) == 2  # a pier on a longer wall
    assert len(merged((0.0, 0.10, 0, 3), (-0.15, 0.15, 0, 3), exterior=False)) == 2


def test_leaf_that_stands_open_in_the_room_is_no_door_and_no_wall():
    from dataclasses import replace

    from samcloud.ortho.vector.indoor import Opening
    from samcloud.scan_cad.walls import without_open_leaves

    grid, empty = RasterGrid(min_x=-1, max_y=4, pixel_size=0.05, width=140, height=120), np.zeros((120, 140), dtype=bool)
    openings = lambda scan, known=(): scan_openings(scan, list(known), empty, empty if not known else ~empty, empty, grid, 1.0)
    leaf = _wall_surface(2.0, 0, 3.05, 0, (2, -3), high=2.3)
    front = _wall_surface(3.1, -1.5, 3.1, -0.05, (2, -1)), _wall_surface(3.1, 0.95, 3.1, 3.0, (2, 2))  # a wall with a gap of 1 m, the leaf hangs at its end
    scan = replace(_walls_of(leaf, *front), rays=_rays_through(np.arange(2.05, 3.0, 0.01), 0.1))
    points = np.vstack([part[0] for part in (leaf, *front)])
    assert len(scan.walls) == 3 and openings(scan) == []  # closed in another scan: rays pass where it stands now
    assert len(without_open_leaves(scan, points).walls) == 2
    short = _wall_surface(2.0, 0, 3.05, 0, (2, -3))  # the same piece up to the ceiling is wall
    assert len(without_open_leaves(scan, np.vstack((points, short[0]))).walls) == 3
    beside = _wall_surface(3.1, -1.5, 3.1, 3.0, (2, 2))  # no gap as wide as the leaf: read as a door for the most part it is one all the same
    whole, over = _walls_of(leaf, beside), np.array([(x, y, 3.0) for x in np.arange(2, 3, 0.05) for y in np.arange(-0.4, 0.4, 0.05)])
    places = np.vstack((leaf[0], beside[0]))
    for code, height, left in ((103.0, 3.0, 1), (100.0, 3.0, 2), (103.0, 2.2, 2)):  # under a low ceiling a wall is no taller either
        read = replace(whole, frames=np.column_stack((leaf[0][:, :3], np.full(len(leaf[0]), code))), ceiling=over * (1, 1, height / 3))
        assert len(without_open_leaves(read, places).walls) == left

    rays = _rays_through(np.arange(-0.05, 0.95, 0.01), 3.2)[:, (1, 0, 2, 4, 3, 5)]  # through the gap itself
    (door,) = openings(replace(without_open_leaves(scan, points), rays=rays), [Opening("DOOR", (3.2, 0.7), 0.7, np.pi / 2, 0.2)])
    assert door.evidence == "scan-ray" and door.center == pytest.approx((3.2, 0.45), abs=0.06) and door.width == pytest.approx(1.0, abs=0.11)


def test_door_on_a_closed_wall_is_dropped_unless_its_leaf_was_seen():
    scan = _walls_of(_wall_surface(0, 0, 5, 0, (2, -3)))
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty, leaf = np.zeros((80, 140), dtype=bool), np.zeros((80, 140), dtype=bool)
    leaf[39:41, 60:80] = True  # x 2-3 on the wall
    known = [SimpleNamespace(kind="DOOR", center=(2.5, 0.1), width=1.0, axis_angle=0.0)]
    assert scan_openings(scan, known, empty, empty, empty, grid, 1.0) == []
    assert scan_openings(scan, known, empty, leaf, empty, grid, 1.0) == known


def test_door_guessed_between_the_cupboards_of_a_kitchen_is_wall():
    scan = _walls_of(_wall_surface(0, 0, 2, 0, (2, -3)), _wall_surface(2, 0, 2.9, 0, (2, -3), low=2.0, seed=1), _wall_surface(2, -0.05, 2.9, -0.05, (2, -3), low=0.8, high=1.4, seed=3),
                     _wall_surface(2.9, 0, 5, 0, (2, -3), seed=2))  # tiles before the plaster that shows above the cupboards
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty = np.zeros((80, 140), dtype=bool)
    known = [SimpleNamespace(kind="DOOR", center=(2.45, 0.1), width=0.8, axis_angle=0.0)]
    assert scan_openings(scan, known, empty, empty, empty, grid, 1.0) == []


def test_door_guessed_in_a_window_pane_needs_door_points():
    from dataclasses import replace

    from samcloud.scan_cad.glazing import Pane

    surfaces = [_wall_surface(x0, 0, x1, 0, (2, -3)) for x0, x1 in ((0, 2), (3.3, 5))]
    scan = _walls_of(*surfaces)
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty, leaf = np.zeros((80, 140), dtype=bool), np.zeros((80, 140), dtype=bool)
    leaf[36:41, 62:86] = True  # x 2.1-3.3 in the wall
    known = [SimpleNamespace(kind="DOOR", center=(2.5, 0.1), width=0.7, axis_angle=0.0)]
    assert scan_openings(scan, known, empty, empty, empty, grid, 1.0) == known
    scan.windows = [Pane(**{**{name: 0.0 for name in Pane.__dataclass_fields__}, "center": np.array([2.65, 0.1]), "axis": np.array([1.0, 0.0]), "width": 1.25, "thickness": 0.2})]
    assert scan_openings(scan, known, empty, empty, empty, grid, 1.0) == []
    assert scan_openings(scan, known, empty, leaf, empty, grid, 1.0) == known
    scan.windows = [replace(scan.windows[0], sill=0.9, window_frame=0.8)]  # door points on the parapet under a window
    assert scan_openings(scan, known, empty, leaf, empty, grid, 1.0) == []
    scan.windows = [replace(scan.windows[0], sill=2.0, leaf=False)]  # the glass above a door
    assert scan_openings(scan, known, empty, leaf, empty, grid, 1.0) == known


def test_small_storey_far_from_the_scan_origin_keeps_the_frame(tmp_path):
    state = DxfProjectState()
    state.frame_origin = [100.0, 200.0, 400.0]
    storey_origin = np.array([163.0, 253.0, 424.0])
    assert resolve_frame_origin(state, tmp_path, storey_origin).tolist() == storey_origin.tolist()  # photo project: another cloud
    (tmp_path / "products").mkdir()
    (tmp_path / "products" / "scan_views.json").write_text('{"stations": []}', encoding="utf-8")
    assert resolve_frame_origin(state, tmp_path, storey_origin).tolist() == [100.0, 200.0, 400.0]


def test_map_reference_needs_a_known_coordinate_system(tmp_path):
    def scene():
        return SimpleNamespace(settings=SimpleNamespace(crs=None, origin_offset=None), derived={})

    (tmp_path / "products").mkdir()
    frame = {"origin": [10.0, 20.0, 0.0], "rotation": [[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]]}
    unknown = scene()
    set_map_reference(unknown, tmp_path, frame)
    assert unknown.settings.crs.name == "LOCAL" and not unknown.derived
    (tmp_path / "products" / "scan_origin.json").write_text(json.dumps({"origin": [2665000, 1207000, 400], "crs": "EPSG:2056"}), encoding="utf-8")
    known = scene()
    set_map_reference(known, tmp_path, {**frame, "origin": [2665010.0, 1207020.0, 400.0]})
    assert known.settings.crs.epsg == 2056 and known.settings.origin_offset == (2665010.0, 1207020.0, 400.0)
    assert known.derived["samcloud_map_axis"] == [0.8, 0.6]


def _panel(axis, across, lo, hi, z0, z1, code, step=0.02):
    """Class points of an upright strip at ``across`` along ``axis`` (0 = x, 1 = y): x, y, height, class."""
    along, height = np.meshgrid(np.arange(lo, hi, step), np.arange(z0, z1, 0.03))
    flat = np.column_stack((along.ravel(), np.full(along.size, across)))
    return np.column_stack((flat if axis == 0 else flat[:, ::-1], height.ravel(), np.full(along.size, code)))


def _glazed_front(length=7.5, field=1.5):
    """Parapet (wall), a window-class post every ``field`` metres with its side faces, frames at sill and head."""
    parts = [_panel(0, 0.0, 0, length, 0.0, 0.8, 100), _panel(0, 0.1, 0, length, 0.8, 0.86, 104), _panel(0, 0.1, 0, length, 2.94, 3.0, 104)]
    for x in np.arange(0, length + 0.1, field):
        parts += [_panel(0, 0.1, x - 0.04, x + 0.04, 0.8, 3.0, 104), _panel(1, x - 0.04, 0.1, 0.35, 0.8, 3.0, 104), _panel(1, x + 0.04, 0.1, 0.35, 0.8, 3.0, 104)]
    return np.vstack(parts)


def test_glazed_front_becomes_one_window_per_field_in_the_wall_axis():
    from samcloud.scan_cad.glazing import glaze, window_openings

    walls = _walls_of(_wall_surface(-3, 0, 0, 0, (2, 5)), _wall_surface(7.5, 0, 10, 0, (2, 5), seed=1))
    result = glaze(walls, _glazed_front(), 3.5)
    windows = window_openings(result, [], 1.0)
    assert len(windows) == 5
    assert sorted(w.center[0] for w in windows) == pytest.approx([0.75, 2.25, 3.75, 5.25, 6.75], abs=0.08)
    assert all(abs(np.sin(w.axis_angle)) < 0.02 for w in windows)  # none across the front at the side faces of a post
    assert [w.sill_m for w in windows] == pytest.approx([0.85] * 5, abs=0.12)
    bands = [wall_band(result.faces[wall.face], wall) for wall in result.walls]
    from shapely.geometry import Point

    for window in windows:  # hosted: the opening lies on the middle line of a wall
        host = min(bands, key=lambda band: band.distance(Point(window.center)))
        assert host.contains(Point(window.center)) and abs(host.centroid.y - window.center[1]) < 0.02
    door = SimpleNamespace(kind="DOOR", center=(2.25, windows[0].center[1]), width=1.0, axis_angle=0.0)
    assert len(window_openings(result, [door], 1.0)) == 4  # the fanlight belongs to the door


@pytest.mark.parametrize("near, far, count", [(0.35, 0.65, 5), (0.60, 0.72, 6)])
def test_frame_that_its_wall_brings_in_front_of_a_row_is_the_same_window(near, far, count):
    from samcloud.scan_cad.glazing import glaze

    inner = [_panel(0, 0.64, 1.6, 2.9, z, z + 0.06, 104) for z in (0.8, 2.94)] + [_panel(0, 0.64, x, x + 0.06, 0.8, 3.0, 104) for x in (1.6, 2.84)]
    pier = _wall_surface(3.1, near, 4.0, near, (3.5, -3)), _wall_surface(3.1, far, 4.0, far, (3.5, 4), seed=1)  # the frame moves to its axis
    result = glaze(_walls_of(*pier), np.vstack((_glazed_front(), *inner)), 3.5)
    assert len(result.windows) == count
    beside = [wall for wall in result.walls if wall_band(result.faces[wall.face], wall).centroid.y > 0.3]
    assert len(beside) == (1 if count == 5 else 2)  # the pier stays as it was measured, a window further away has its wall


def test_room_with_a_kitchen_unit_is_no_bathroom():
    from shapely.geometry import box

    from samcloud.ortho.vector.room_names import kitchens_are_no_bathrooms, name_rooms

    rooms = [box(0, 0, 3, 2), box(4, 0, 7, 2)]
    points = [((1, 1), "shower"), ((1.5, 1), "kitchen"), ((2, 1), "kitchen"), ((5, 1), "shower"), ((5.5, 1), "toilet"), ((6, 1), "kitchen"), ((6, 1.5), "kitchen")]
    assert [room.name for room in name_rooms(rooms, points, 1.0)] == ["Bad", "Bad"]  # photo projects
    assert [room.name for room in name_rooms(rooms, kitchens_are_no_bathrooms(rooms, points, 1.0), 1.0)] == ["Küche", "Bad"]


def _window(*posts, sill=0.8, head=2.2, width=6.0):
    """A wall along x with a window: window-class posts (start, end) with sill and head frames between the outer two."""
    a, b = posts[0][0], posts[-1][1]
    frame = [_panel(0, 0.0, x0, x1, sill, head, 104) for x0, x1 in posts] + [_panel(0, 0.0, a, b, z, z + 0.08, 104) for z in (sill, head - 0.08)]
    return np.vstack([_panel(0, 0.0, 0, a, 0.0, 2.4, 100), _panel(0, 0.0, b, width, 0.0, 2.4, 100), _panel(0, 0.0, a, b, 0.0, sill, 100), _panel(0, 0.0, a, b, head, 2.4, 100), *frame])


def _windows(points):
    from samcloud.scan_cad.glazing import glaze

    return glaze(_walls_of(_wall_surface(0, 0, 6, 0, (2, -3))), points, 2.4).windows


def _front_classed_as_wall(closed=(), hidden=(), half_post=False):
    """Parapet, posts every 1.5 m and rails over 15 m; only the first three fields have their frame in the window class.  A field of
    ``closed`` is a metal sheet, one of ``hidden`` was never seen (a tree in front of it)."""
    parts = [_panel(0, 0.0, 0, 15, 0.0, 0.8, 100)]
    for x in np.arange(0, 15.1, 1.5):
        code, low = 104 if x < 4.6 else 100, 1.6 if half_post and x == 3.0 else 0.8
        parts.append(_panel(0, 0.0, x - 0.08, x + 0.08, low, low + 0.9 if half_post and x == 3.0 else 3.0, code))
    for z in (0.8, 1.9, 2.94):
        parts += [_panel(0, 0.0, 0, 4.5, z, z + 0.06, 104), _panel(0, 0.0, 4.5, 15, z, z + 0.06, 100)]
    parts += [_panel(0, 0.0, 1.5 * field, 1.5 * field + 1.5, 0.8, 3.0, 100) for field in closed]
    points = np.vstack(parts)
    for field in hidden:
        points = points[(points[:, 0] < 1.5 * field - 0.3) | (points[:, 0] > 1.5 * field + 1.8)]
    return points


def _fields_of(points):
    from samcloud.scan_cad.glazing import find_panes

    return sorted(int(pane.center[0] // 1.5) for _, panes in find_panes(points, 3.2, [0.0, np.pi / 2]) for pane in panes)


def test_row_of_panes_goes_on_through_frames_classed_as_wall():
    assert _fields_of(_front_classed_as_wall()) == list(range(10))
    assert _fields_of(_front_classed_as_wall(closed=(5, 6, 9))) == [0, 1, 2, 3, 4, 7, 8]  # the same rhythm, but filled
    assert _fields_of(_front_classed_as_wall(hidden=(6,))) == [0, 1, 2, 3, 4, 8, 9][:5]  # nothing measured: no window, and the front beyond is not sure to be the same


def test_row_goes_on_before_a_room_nobody_scanned_only_between_glazing_of_the_storey():
    from samcloud.scan_cad.glazing import find_panes

    points = _front_classed_as_wall()
    points[(points[:, 0] > 10.4) & (points[:, 2] > 0.79), 3] = 104  # fields 7 to 9 have their frame in the window class again
    def fields(points, *rooms):
        ceiling = cKDTree(np.vstack([_plate(x0, 0.3, x1, 4, 2.5, 101, 0.1)[0][:, :2] for x0, x1 in rooms]))
        return sorted(int(pane.center[0] // 1.5) for _, panes in find_panes(points, 3.2, [0.0, np.pi / 2], ceiling) for pane in panes)
    assert fields(points, (0, 6), (10.5, 15)) == list(range(10))
    assert fields(_front_classed_as_wall(), (0, 6)) == [0, 1, 2, 3]  # the neighbour's front is not of this storey


def test_pane_of_a_row_starts_at_its_rail_where_nothing_is_seen_below():
    points = _front_classed_as_wall()
    dark = (points[:, 0] > 7.6) & (points[:, 0] < 8.9)  # field 5: the panel below the rail gives no echo
    assert _fields_of(points[~dark | (points[:, 2] >= 0.8)]) == list(range(10))
    assert 5 not in _fields_of(points[~dark | (points[:, 2] >= 0.95)])  # nor does the rail: no frame, no window


def test_row_reads_the_cut_field_at_its_end_again_and_meets_the_next_glazing():
    points = _front_classed_as_wall()
    points[(points[:, 0] > 10.4) & (points[:, 2] > 0.79), 3] = 104
    curtain = _panel(0, 0.0, 10.55, 11.3, 0.85, 3.0, 104)  # over the first half of field 7
    curtain[:, 1] += 0.03
    front = np.vstack((points, curtain[::3]))
    front[front[:, 0] > 9.0, 1] += 0.055  # the two bands miss one line by a little more than the tolerance of one of them
    found = _fields_of(front)
    assert set(range(7)) <= set(found) and len(found) == len(set(found))


def test_wall_without_any_proven_row_gets_no_window():
    points = _front_classed_as_wall()
    points[:, 3] = 100
    assert _fields_of(points) == []
    one = _front_classed_as_wall()
    one[one[:, 0] > 1.6, 3] = 100
    assert _fields_of(one) in ([], [0])  # a single window tells no row


def test_half_hidden_post_divides_two_panes_of_a_row():
    points = np.vstack((_front_classed_as_wall(half_post=True),))
    points[:, 3] = np.where(points[:, 2] >= 0.8, 104, 100)
    assert _fields_of(points) == list(range(10))
    points = points[(np.abs(points[:, 0] - 3.0) > 0.09) | (points[:, 2] < 0.87) | (np.abs(points[:, 2] - 1.93) < 0.05) | (points[:, 2] > 2.9)]
    assert len(_fields_of(points)) == 9  # no trace of a post: one wide pane


def _outer(x0, y0, x1, y1, facing):
    from samcloud.scan_cad.walls import ScanFace

    return ScanFace(np.array([x0, y0], dtype=float), np.array([x1, y1], dtype=float), np.array(facing, dtype=float), True, np.ones(1, dtype=bool))


def test_front_of_an_unscanned_corner_room_belongs_to_the_storey():
    from samcloud.scan_cad.walls import behind_closed_corners

    ceiling = np.array([[x, y] for x in np.arange(5, 12, 0.2) for y in np.arange(0.2, 8, 0.2)] + [[x, y] for x in np.arange(0.2, 5, 0.2) for y in np.arange(4, 8, 0.2)])
    front, side = [_outer(2.6, 0, 12, 0, (0, -1)), _outer(0.1, 0, 2.1, 0, (0, -1))], _outer(0, 0.1, 0, 8, (-1, 0))
    points = behind_closed_corners([*front, side], ceiling)
    assert len(points) and points[:, 0].min() < 0.3 and 4.3 < points[:, 0].max() < 5.2 and np.allclose(points[:, 1], 1.0)
    assert not len(behind_closed_corners(front, ceiling))  # it runs on along the neighbours
    gable = _outer(0, 0.1, 0, 3, (-1, 0))
    assert not len(behind_closed_corners([*front, gable], ceiling))  # the gable of a neighbour: no room of this storey behind it
    assert not len(behind_closed_corners([*front, _outer(0, -8, 0, -0.1, (-1, 0))], ceiling))  # a wall that comes towards the street


def test_two_sashes_are_one_window():
    window, = _windows(_window((2.0, 2.1), (2.5, 2.65), (3.05, 3.15)))
    assert (window.center[0], window.width) == (pytest.approx(2.58, abs=0.06), pytest.approx(0.95, abs=0.12))


def test_a_small_window_counts_on_its_own_with_a_complete_frame():
    window, = _windows(_window((2.0, 2.18), (2.48, 2.66), sill=1.3))
    assert window.width == pytest.approx(0.3, abs=0.06) and window.sill == pytest.approx(1.35, abs=0.1)


def test_sill_is_the_foot_of_the_frame_and_not_a_stray_point_near_the_floor():
    points = _window((2.0, 2.1), (2.95, 3.05), sill=0.6)
    points = points[(points[:, 0] < 2.15) | (points[:, 0] > 2.9) | (points[:, 2] > 0.6)]  # the parapet is hidden behind a radiator
    window, = _windows(np.vstack((points, _panel(0, 0.0, 2.0, 2.1, 0.05, 0.2, 104))))
    assert window.sill == pytest.approx(0.65, abs=0.1)


def test_sill_stays_below_a_transom_that_interrupts_the_frame():
    points = _window((2.0, 2.1), (2.95, 3.05), sill=0.4)
    points[(points[:, 2] > 1.05) & (points[:, 2] < 1.3), 3] = 107
    window, = _windows(points)
    assert window.sill == pytest.approx(0.45, abs=0.1)


def test_pane_with_an_incomplete_frame_has_the_sill_of_its_row():
    from samcloud.scan_cad.glazing import glaze

    front = _glazed_front()
    front[(front[:, 0] > 2.8) & (front[:, 0] < 4.7) & (front[:, 2] > 0.95) & (front[:, 2] < 1.75), 3] = 107
    windows = glaze(_walls_of(_wall_surface(-3, 0, 0, 0, (2, 5)), _wall_surface(7.5, 0, 10, 0, (2, 5), seed=1)), front, 3.0).windows
    assert len(windows) == 5 and [window.sill for window in windows] == pytest.approx([0.85] * 5, abs=0.12)


def test_front_goes_on_in_its_line_and_not_in_a_slanting_one():
    from samcloud.scan_cad.glazing import _bands

    def line(first, last, step):
        along = np.arange(0.0, 1.0, step / (last[0] - first[0]))
        rows = [np.column_stack((first[0] + along * (last[0] - first[0]), first[1] + along * (last[1] - first[1]), np.full(len(along), height))) for height in np.arange(0.5, 2.5, 0.05)]
        return np.concatenate(rows)

    sheets = line((11.0, 0.02), (21.0, 0.16), 0.05)  # longer than the row of frames, but with fewer points
    points = np.concatenate((line((0, 0), (10, 0), 0.02), line((12, 0), (20, 0), 0.02), sheets))
    bands = _bands(points, [0.0, 0.014, np.pi / 2])
    assert not [band for band in bands if abs(band.direction[1]) > 0.01 and band.length > 2]
    assert any(band.length > 7 and min(band.start[0], band.end[0]) > 11 and abs(band.start[1]) < 0.05 for band in bands) or any(band.length > 19 for band in bands)

    alone = _bands(sheets, [0.0, 0.014])
    assert any(band.length > 9 and abs(band.direction[1]) > 0.01 for band in alone)  # nothing tells another line: it stays


def test_screen_in_front_of_the_glass_is_no_post():
    from samcloud.scan_cad.glazing import glaze

    walls = _walls_of(_wall_surface(-3, 0, 0, 0, (2, 5)), _wall_surface(7.5, 0, 10, 0, (2, 5), seed=1))
    screen = np.vstack((_panel(0, 0.1, 1.8, 2.7, 0.9, 2.05, 104), _panel(0, 0.1, 2.24, 2.25, 2.05, 2.4, 104)))
    windows = glaze(walls, np.vstack((_glazed_front(), screen)), 3.5).windows
    assert sorted(window.center[0] for window in windows) == pytest.approx([0.75, 2.25, 3.75, 5.25, 6.75], abs=0.08)


def test_door_points_on_the_parapet_make_no_door_of_a_window():
    def leaf(top):
        return _windows(np.vstack((_window((2.0, 2.1), (3.2, 3.3)), _panel(0, 0.0, 2.2, 3.1, 0.0, 0.8, 103), _panel(0, 0.0, 2.1, 2.15, 0.0, top, 103))))[0].leaf

    assert not leaf(0.8) and leaf(2.1)  # a glazed door has a stile beside its glass


def test_picture_on_a_wall_called_window_is_no_window():
    from samcloud.scan_cad.glazing import glaze

    wall = np.vstack([_panel(0, 0.0, 0, 6, 0.0, 3.4, 100), _panel(0, -0.01, 2, 3.5, 1.0, 2.0, 104)])
    assert glaze(_walls_of(_wall_surface(0, 0, 6, 0, (2, -3))), wall, 3.5).windows == []


def _treads(count, riser, tread, x0, y0, y1, z0, hidden=(), sign=1):
    parts = []
    for step in range(count):
        if step not in hidden:
            a = x0 + sign * step * tread
            parts.append(_plate(min(a, a + sign * tread), y0, max(a, a + sign * tread), y1, z0 + (step + 1) * riser, 105, 0.03)[0])
    return np.vstack(parts)


def test_scanned_stair_is_completed_to_the_next_floor_over_hidden_treads():
    from dataclasses import replace

    from samcloud.ortho.vector.structure.common import LevelPoints, StructureSettings
    from samcloud.scan_cad.stairs import detect_scan_stairs

    settings = replace(StructureSettings(), stair_top_m=4.5, stair_max_width_m=6.0)
    riser = 4.5 / 26
    # the last three treads were not seen, one in the middle is hidden; the upper floor starts where the stair ends
    flight = _treads(26, riser, 0.29, 1.0, 0.0, 1.6, 0.0, hidden=(9, 23, 24, 25))
    floor = _plate(1.0 + 26 * 0.29, 0, 12, 1.6, 4.5, 102, 0.03)[0]
    xyz = np.vstack((flight, floor))
    codes = np.r_[np.full(len(flight), 105), np.full(len(floor), 102)].astype(np.uint8)
    stairs, _, _ = detect_scan_stairs(LevelPoints(xyz, codes, 3.6), settings)
    assert len(stairs) == 1
    assert (stairs[0].from_z_m, stairs[0].to_z_m) == pytest.approx((0.0, 4.5), abs=0.05)
    assert stairs[0].riser_count == 26 and stairs[0].width_m == pytest.approx(1.6, abs=0.15)
    level = _plate(0, 0, 8, 1.6, 0.75, 105, 0.03)[0]
    assert detect_scan_stairs(LevelPoints(level, np.full(len(level), 105, np.uint8), 3.6), settings)[0] == []


def test_stair_points_reach_the_next_floor_undiluted(tmp_path):
    from dataclasses import replace

    from samcloud.ortho.vector.structure.common import StructureSettings, load_level_points

    xyz, classes = _join([_plate(0, 0, 5, 5, 0.0, 100), _plate(0, 0, 1, 1, 4.6, 105)])
    _write_scan(tmp_path / "storey.las", xyz, classes, np.ones(len(xyz), np.uint8))
    settings = replace(StructureSettings(), max_points=500)
    frame = Frame(np.zeros(3))
    photo = load_level_points(tmp_path / "storey.las", frame, 0.0, 1.0, 2.6, settings)
    assert len(photo.xyz) == 500 and not (photo.codes == 105).any()
    scan = load_level_points(tmp_path / "storey.las", frame, 0.0, 1.0, 2.6, replace(settings, stair_top_m=4.6))
    assert (scan.codes == 105).sum() == 100 and (scan.codes == 100).sum() < 2500


def test_curved_wall_becomes_short_pieces_on_the_arc():
    from samcloud.scan_cad.walls import LowCeilings, round_walls

    angle, height = np.meshgrid(np.linspace(0, np.pi / 2, 400), np.arange(0.2, 2.6, 0.05))
    xy = 3.0 * np.column_stack((np.cos(angle.ravel()), np.sin(angle.ravel())))
    points, seen = np.column_stack((xy, height.ravel())), 2.0 * xy / 3.0  # seen from outside the circle
    faces, walls = round_walls(points, seen, np.zeros(len(points), dtype=bool), [], ScanWallSettings(), LowCeilings.of(np.zeros((0, 3))))
    assert len(walls) >= 4
    radii = [np.hypot(*wall_band(faces[wall.face - 0], wall).centroid.coords[0]) for wall in walls]
    assert max(radii) < 3.0 and min(radii) > 2.75  # solid on the inner side


def test_a_wall_only_has_to_reach_a_low_ceiling():
    from samcloud.scan_cad.walls import LowCeilings

    points, seen = _wall_surface(0, 0, 4, 0, (2, -3), high=2.05)
    settings = ScanWallSettings(tall_m=2.4)
    outdoor = np.zeros(len(points), dtype=bool)
    ceiling = _plate(-1, -3, 5, 0.3, 2.1, 101)[0]
    assert extract_faces(points, seen, outdoor, settings) == []
    assert len(extract_faces(points, seen, outdoor, settings, LowCeilings.of(ceiling))) == 1


def test_front_with_a_frame_between_a_wall_end_and_the_crossing_wall_is_a_door():
    scan = _walls_of(_wall_surface(0, 0, 3, 0, (2, -3)), _wall_surface(5, -4, 5, 2, (2, -1), seed=1))
    grid = RasterGrid(min_x=-1, max_y=3, pixel_size=0.05, width=160, height=160)
    empty, door = np.zeros((160, 160), dtype=bool), np.zeros((160, 160), dtype=bool)
    door[56:60, 80:120] = True  # x 3-5, y 0-0.2
    assert scan_openings(scan, [], empty, door, empty, grid, 1.0) == []
    scan.frame_heads = np.column_stack((np.arange(3, 5, 0.02), np.full(100, 0.1)))
    found = scan_openings(scan, [], empty, door, empty, grid, 1.0)
    assert [(item.kind, item.width) for item in found] == [("DOOR", pytest.approx(2.0, abs=0.1))]
    # one half of the glass above it is no door of its own
    scan.fanlights = [SimpleNamespace(center=np.array([3.5, 0.1]), axis=np.array([1.0, 0.0]), width=1.0, thickness=0.2)]
    assert [item.width for item in scan_openings(scan, [], empty, door, empty, grid, 1.0)] == [pytest.approx(2.0, abs=0.1)]
    # a door in the crossing wall right beside the corner is another opening
    door[24:56, 120:122] = True  # its leaf
    across = SimpleNamespace(kind="DOOR", center=(5.1, 1.0), width=1.6, axis_angle=np.pi / 2)
    assert len(scan_openings(scan, [across], empty, door, empty, grid, 1.0)) == 2


def test_ceiling_in_steps_covers_the_room_without_overlap():
    from shapely.geometry import Polygon

    from samcloud.bim.plan_model import PlanRoom
    from samcloud.bim.structure_scene import room_ceiling_pieces
    from samcloud.scan_cad.ceilings import apply_ceilings, ceiling_steps

    room = Polygon([(0, 0), (12, 0), (12, 6), (0, 6)])
    points = np.vstack([_plate(0, 0, 4, 6, 3.6, 101)[0], _plate(4, 0, 8, 6, 5.6, 101)[0], _plate(8, 0, 12, 6, 7.0, 101)[0], _plate(5, 1, 5.5, 1.5, 3.0, 101)[0]])
    steps = ceiling_steps(room, points)
    assert sorted(z for _, z in steps) == pytest.approx([3.6, 5.6, 7.0], abs=0.02)
    assert sum(part.area for part, _ in steps) == pytest.approx(72, abs=0.01)
    assert ceiling_steps(room, points[points[:, 0] < 4]) == []  # a third of the ceiling is not enough
    plan = SimpleNamespace(units_per_metre=1.0, floor_z=10.0, rooms=[PlanRoom("R1", "Saal", {"exterior": list(room.exterior.coords)}, 72.0, (6.0, 3.0))])
    apply_ceilings(plan, points, 4.5)
    pieces = room_ceiling_pieces(plan.rooms[0], 1.0, 13.0, room.buffer(0.2, join_style=2))
    assert sorted({round(item[1], 1) for item in pieces}) == [13.6, 15.6, 17.0]
    assert sum(item[0].area for item in pieces) == pytest.approx(12.4 * 6.4, abs=0.1)
    # a stairwell shows the ceiling of the storey above in a small part of the room
    plan.rooms[0].ceiling_steps, plan.rooms[0].ceiling_z = None, None
    apply_ceilings(plan, np.vstack([_plate(0, 0, 9, 6, 3.6, 101)[0], _plate(9, 0, 12, 6, 8.2, 101)[0]]), 4.5)
    assert plan.rooms[0].ceiling_steps is None
    assert "ceiling_steps" not in plan.rooms[0].to_dict()  # photo plans keep their form


def test_landing_underside_is_no_ceiling_and_a_ceiling_of_any_height_counts():
    from samcloud.bim.plan_model import PlanRoom
    from samcloud.scan_cad.ceilings import apply_ceilings, ceiling_mask

    points = np.vstack([_plate(0, 0, 6, 6, 2.6, 101)[0], _plate(6, 0, 10, 6, 1.97, 101)[0]])
    plan = SimpleNamespace(units_per_metre=1.0, floor_z=0.0, rooms=[PlanRoom("R1", "Raum", {"exterior": [(0, 0), (10, 0), (10, 6), (0, 6)]}, 60.0, (5.0, 3.0))])
    apply_ceilings(plan, points, 4.6)
    assert plan.rooms[0].ceiling_z == pytest.approx(2.6, abs=0.02) and plan.rooms[0].ceiling_steps is None
    grid = RasterGrid(min_x=-1, max_y=7, pixel_size=0.05, width=240, height=160)
    covered = ceiling_mask(_plate(0, 0, 6, 6, 7.5, 101)[0], grid, 1.0)
    assert covered.shape == (160, 240) and covered[80, 80] and not covered[80, 200] and covered.sum() * 0.05**2 == pytest.approx(36, abs=3)


def test_column_pieces_in_a_wall_line_become_one_column():
    from samcloud.bim.plan_model import PlanWall
    from samcloud.scan_cad.walls import columns_in_walls

    walls = [PlanWall("W1", [(0, 0), (3, 0)], 0.15), PlanWall("W2", [(3, 0), (3.6, 0)], 0.85), PlanWall("W3", [(3.6, 0), (7, 0)], 0.15), PlanWall("W4", [(9, 0), (9.5, 0)], 0.2)]
    plan = SimpleNamespace(units_per_metre=1.0, floor_z=0.0, ceiling_z=3.0, walls=walls, openings=[], columns=[])
    assert columns_in_walls(plan) == 1
    assert [wall.id for wall in plan.walls] == ["W1", "W3", "W4"]
    assert sorted((plan.columns[0]["width_m"], plan.columns[0]["depth_m"])) == pytest.approx([0.6, 0.85], abs=0.01)


def test_scanner_shadow_is_floor_and_the_ground_outside_is_not(tmp_path):
    from samcloud.scan_cad.levels import scanner_shadows, seen_from_outside

    _split_project(tmp_path)
    grid = RasterGrid(min_x=-6, max_y=9, pixel_size=0.05, width=400, height=300)
    outside = seen_from_outside(tmp_path, Frame(np.zeros(3)), 0.0, grid)
    assert outside[180, 60] and not outside[100, 200]  # (-3, 0) outdoor strip, (4, 4) room
    y, x = np.mgrid[0:300, 0:400]
    floor = np.hypot(x - 200, y - 100) * 0.05 > 1.5
    (tmp_path / "products" / "scan_views.json").write_text(json.dumps({"stations": [{"name": "1", "scanner_position": [4.0, 4.0, 1.6]},
                                                                                    {"name": "2", "scanner_position": [9.0, 4.0, 6.0]}]}), encoding="utf-8")
    shadow = scanner_shadows(tmp_path, Frame(np.zeros(3)), 0.0, floor, grid)
    assert (floor | shadow).all() and shadow.sum() * 0.05**2 == pytest.approx(np.pi * 1.6**2, rel=0.15)


def _ground_grid():
    return RasterGrid(min_x=0, max_y=10, pixel_size=0.05, width=400, height=200)


def _area(*box_m):
    mask = np.zeros((200, 400), dtype=bool)
    x0, y0, x1, y1 = box_m
    mask[round((10 - y1) / 0.05):round((10 - y0) / 0.05), round(x0 / 0.05):round(x1 / 0.05)] = True
    return mask


def _seen_outside(root: Path, indoor, outdoor):
    """``seen_from_outside`` of a storey at height 0 with these floor plates (x0, y0, x1, y1, point spacing)."""
    from samcloud.scan_cad.levels import seen_from_outside
    from samcloud.scan_cad.project import OUTDOOR

    folder = root / "products" / "scan_cad"
    for name, zone, code, plates in (("eg", 1, 102, indoor), (OUTDOOR, 2, 2, outdoor)):
        xyz, codes = _join([_plate(*plate[:4], 0.0, code, plate[4]) for plate in plates])
        _write_scan(folder / f"{name}.las", xyz, codes, np.full(len(xyz), zone, dtype=np.uint8))
    (folder / "clouds.json").write_text(json.dumps({"levels": {"level_1": {"file": "eg.las", "floor_z": 0.0}}}), encoding="utf-8")
    return seen_from_outside(root, Frame(np.zeros(3)), 0.0, _ground_grid())


@pytest.mark.parametrize(("base", "kept"), [(0.2, True), (-1.0, True), (3.2, False)])
def test_a_neighbour_seen_only_from_its_upper_floor_does_not_float_in_the_model(base, kept):
    from samcloud.scan_cad.outdoor import _on_ground

    grid = np.stack(np.meshgrid(np.arange(-20, 20, 2.0), np.arange(-20, 20, 2.0)), axis=-1).reshape(-1, 2)
    terrain = np.column_stack([grid, 0.05 * grid[:, 0]])  # a slope
    hull = [(x, y, z) for x in (-4, 4) for y in (-3, 3) for z in (base, 9.0)]
    assert _on_ground(SimpleNamespace(params=SimpleNamespace(vertices=hull)), terrain) is kept


def test_covered_terrace_with_its_own_station_is_outside(tmp_path):
    from shapely.geometry import box

    from samcloud.scan_cad.levels import without_outdoor_ground

    # the station counted as indoor shows the terrace (x 12-18) better in strips of 1 m, chairs and tables hide the 0.6 m between
    # them; a view through a door reaches 0.4 m wide into the room
    strips = [(12 + 1.6 * k, 0, 13 + 1.6 * k, 8, 0.05) for k in range(4)]
    outside = _seen_outside(tmp_path, [(0, 0, 11.8, 8, 0.05), *strips], [(12, 0, 18, 8, 0.1), (8, 4, 12, 4.4, 0.1)])
    assert outside[120, 250] and outside[120, 300] and not outside[100, 100] and not outside[116, 200]
    room, terrace = box(0, 0, 11.8, 8), box(12, 0, 18, 8)
    assert [kept.area for kept in without_outdoor_ground([room, terrace], outside, _ground_grid(), 1.0)] == pytest.approx([room.area])


@pytest.mark.parametrize("opening, reach", [((1.0, 5.0), 2.0), ((2.0, 4.5), 4.0), ((2.5, 3.6), 1.5), ((0.0, 6.0), 5.0)],
                         ids=["glass front", "open garage gate", "exterior door", "winter garden"])
def test_room_the_outdoor_scans_look_into_stays(tmp_path, opening, reach):
    from shapely.geometry import box

    from samcloud.scan_cad.levels import without_outdoor_doors, without_outdoor_ground

    # room 6 x 5 m, its front at y 5; the outdoor scans see the floor behind the opening, right behind it even better than the indoor ones
    a, b = opening
    indoor, outdoor = [(0, 0, 6, 4.6, 0.02), (0, 4.6, 6, 5, 0.1)], [(0, 5.2, 6, 10, 0.05), (a, 5 - reach, b, 5, 0.05)]
    outside, grid, room = _seen_outside(tmp_path, indoor, outdoor), _ground_grid(), box(0, 0, 6, 5)
    assert outside[60, 60] and [kept.area for kept in without_outdoor_ground([room], outside, grid, 1.0)] == pytest.approx([30.0])
    door = SimpleNamespace(kind="DOOR", center=((a + b) / 2, 5.1), axis_angle=0.0, width=1.0, wall_thickness=0.2)
    inner = SimpleNamespace(kind="DOOR", center=((a + b) / 2, 3.9), axis_angle=0.0, width=1.0, wall_thickness=0.1)
    faces = [SimpleNamespace(line=LineString(box(0, 0, 6, 5).exterior))]
    assert all(without_outdoor_doors([item], faces, outside, _area(0, 0, 6, 5), grid, 1.0) == [item] for item in (door, inner))


@pytest.mark.parametrize("beam", [(2.5, 1, 3.5, 5), (2, 1, 4, 5), (1.5, 0, 4.5, 5)])
def test_entrance_to_a_room_whose_floor_only_the_outdoor_scans_show_stays(beam):
    from shapely.geometry import box

    from samcloud.scan_cad.levels import without_outdoor_doors, without_outdoor_ground

    # nothing of the floor behind the open door is seen from indoors, the ceiling is
    room, grid, outside = box(0, 0, 6, 5), _ground_grid(), _area(*beam) | _area(0, 5.2, 6, 10)
    faces = [SimpleNamespace(line=LineString(room.exterior))]
    door = SimpleNamespace(kind="DOOR", center=(3, 5.1), axis_angle=0.0, width=1.0, wall_thickness=0.2)
    assert without_outdoor_ground([room], outside, grid, 1.0) and without_outdoor_doors([door], faces, outside, _area(0, 0, 6, 5), grid, 1.0) == [door]


def test_covered_ground_outside_is_neither_room_nor_passage():
    from shapely.geometry import box

    from samcloud.scan_cad.levels import without_outdoor_doors, without_outdoor_ground

    grid, outside = _ground_grid(), _area(0, 0, 20, 4)
    hall = unary_union([box(2, 4.3, 6, 8), box(3, 3.9, 3.4, 4.4), box(1, 1, 7, 4)])  # hangs on the canopy by the gap beside the entrance door
    rooms = without_outdoor_ground([hall, box(8, 4.3, 12, 8), box(8, 1, 12, 4)], outside, grid, 1.0)
    assert [room.area for room in rooms] == pytest.approx([14.8, 14.8], abs=0.3)
    door = dict(kind="DOOR", axis_angle=0.0, width=1.0, wall_thickness=0.2)
    front, screen = SimpleNamespace(center=(10, 4.15), **door), SimpleNamespace(center=(10, 2), **door)
    window = SimpleNamespace(center=(12, 2), **{**door, "kind": "WINDOW"})
    inside = _area(0, 4.3, 20, 10)
    house = [SimpleNamespace(line=LineString(ends)) for ends in ([(0, 4.15), (9.5, 4.15)], [(10.5, 4.15), (20, 4.15)])]
    assert without_outdoor_doors([front, screen, window], house, outside, inside, grid, 1.0) == [front, window]
    at_the_edge = SimpleNamespace(center=(10, 1), **door)
    assert without_outdoor_doors([at_the_edge, front], house, outside, inside, grid, 1.0) == [front]
    niche = _area(0, 0, 20, 4) | _area(8, 4, 12, 4.5)  # 0.4 m deep, the house wall behind it
    wall = SimpleNamespace(line=LineString([(8, 4), (8, 4.55), (12, 4.55), (12, 4)]))
    recess = SimpleNamespace(center=(10, 4.0), **door)
    assert without_outdoor_doors([recess], [wall], niche, inside, grid, 1.0) == [] and without_outdoor_doors([recess], [], niche, inside, grid, 1.0) == [recess]


def test_interrupted_scan_run_goes_on_where_it_stopped(tmp_path, monkeypatch):
    import subprocess

    from samcloud.bim import building_export
    from samcloud.scan_cad import outdoor
    from samcloud.scan_cad import run as scan_run

    source = tmp_path / "products" / "classified" / "classified.las"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"cloud")
    (tmp_path / "products" / "scan_views.json").write_text('{"stations": []}', encoding="utf-8")
    clouds = tmp_path / "products" / "scan_cad"
    clouds.mkdir()
    jobs, broken = [], {"level_2"}

    def job(project, las, action, *arguments):
        jobs.append((action, *(item for item in arguments if item.startswith("level_") or item == "--force")))
        if broken & set(arguments):
            raise subprocess.CalledProcessError(1, "job")

    def split(project, las):
        (clouds / "clouds.json").write_text(json.dumps({"levels": {"level_1": {"points": 5, "floor_z": 0.0}, "level_2": {"points": 9, "floor_z": 3.0}}}), encoding="utf-8")

    monkeypatch.setenv(CONFIG_OVERLAY_ENV, "x")
    for name, value in (("_job", job), ("split_project", split), ("plan_frame", lambda *_: None)):
        monkeypatch.setattr(scan_run, name, value)
    monkeypatch.setattr(outdoor, "write_site_project", lambda *_: None)
    monkeypatch.setattr(building_export, "export_building_ifc", lambda *_: {"written": True})
    first = scan_run.run(tmp_path, source)
    assert first["levels"] == {"level_1": "done", "level_2": "failed (exit 1)"} and first["outdoor"] == "no outdoor zone"
    assert ("prepare_levels",) in jobs and ("run_all", "level_1", "--force") in jobs
    jobs.clear(), broken.clear()
    assert scan_run.run(tmp_path, source)["levels"] == {"level_1": "done", "level_2": "done"}
    assert jobs == [("run_all", "level_2", "--force")]
    jobs.clear()
    assert scan_run.run(tmp_path, source)["levels"]["level_1"] == "done" and jobs == []
    source.write_bytes(b"another cloud")
    scan_run.run(tmp_path, source)
    assert jobs[0] == ("prepare_levels",) and len(jobs) == 3


def _storeys(project, floors):
    """The storeys ``floors`` (id: name, floor) as the last split left them."""
    clouds = project / "products" / "scan_cad"
    clouds.mkdir(parents=True, exist_ok=True)
    (clouds / "clouds.json").write_text(json.dumps({"levels": {level: {"name": name, "floor_z": floor} for level, (name, floor) in floors.items()}}), encoding="utf-8")


def test_edits_and_drawings_of_a_storey_whose_id_changed_are_set_aside(tmp_path):
    from samcloud.dxf.state import DxfProjectState, save_state
    from samcloud.scan_cad.run import set_aside_changed_storeys

    project, products = tmp_path / "house", tmp_path / "house" / "products"
    old = {"level_1": ("EG", 6.4), "level_2": ("1OG", 7.8), "level_3": ("2OG", 9.0), "level_4": ("3OG", 11.5)}
    _storeys(project, old)
    exports = products / "dxf" / "export"
    exports.mkdir(parents=True)
    for level, (name, _) in old.items():
        for kind in ("assistant", "dxf", "bim"):
            (products / kind / level).mkdir(parents=True)
        (products / "assistant" / level / "edits.json").write_text(level, encoding="utf-8")
        (products / "assistant" / level / "queue.json").write_text(level, encoding="utf-8")
        (exports / f"house_{name}_clean.dxf").write_text(level, encoding="utf-8")
    (exports / "house_Site_clean.dxf").write_text("site", encoding="utf-8")
    (exports / "last_export.json").write_text(json.dumps({"files": [str(exports / "house_3OG_clean.dxf")]}), encoding="utf-8")
    before = sorted(path.read_bytes() for path in products.rglob("*") if path.is_file())
    save_state(project, DxfProjectState(levels=[{"id": "level_1", "name": "EG", "floor_z": 6.42}, {"id": "level_2", "name": "1OG", "floor_z": 9.0}, {"id": "level_3", "name": "2OG", "floor_z": 11.5}]))
    aside = set_aside_changed_storeys(project)
    assert sorted(aside["levels"]) == sorted(aside["edits_not_applied"]) == ["level_2", "level_3", "level_4"]
    assert sorted(path.name for path in (products / "assistant").iterdir()) == ["deleted", "level_1"]
    assert [path.name for path in (products / "bim").iterdir()] == ["level_1"] and (Path(aside["drawings"]) / "bim" / "level_3").is_dir()
    assert sorted(path.name for path in exports.iterdir()) == ["house_EG_clean.dxf", "house_Site_clean.dxf"]
    kept = Path(aside["edits_not_applied"]["level_3"])
    assert kept.parent == products / "assistant" / "deleted" and kept.name.startswith("level_3_")  # as for a deleted storey
    assert (kept / "edits.json").read_text() == (kept / "queue.json").read_text() == "level_3"
    assert set(before) <= {path.read_bytes() for path in products.rglob("*") if path.is_file()}  # nothing is lost
    assert set_aside_changed_storeys(project)["edits_not_applied"] == aside["edits_not_applied"]  # an interrupted run asks again


def test_storeys_that_stay_keep_their_edits_and_a_new_name_drops_the_old_export(tmp_path):
    from samcloud.dxf.state import DxfProjectState, save_state
    from samcloud.scan_cad.run import set_aside_changed_storeys

    _storeys(tmp_path, {"level_1": ("EG", 0.0), "level_2": ("1OG", 3.0)})
    (tmp_path / "products" / "assistant" / "level_2").mkdir(parents=True)
    exports = tmp_path / "products" / "dxf" / "export"
    exports.mkdir(parents=True)
    for name in ("EG", "1OG"):
        (exports / f"{tmp_path.name}_{name}_3d.dxf").write_text(name, encoding="utf-8")
    save_state(tmp_path, DxfProjectState(levels=[{"id": "level_1", "name": "EG", "floor_z": 0.1}, {"id": "level_2", "name": "DG", "floor_z": 2.9}]))
    aside = set_aside_changed_storeys(tmp_path)
    assert aside["levels"] == {} and (tmp_path / "products" / "assistant" / "level_2").is_dir()
    assert [path.name for path in exports.iterdir()] == [f"{tmp_path.name}_EG_3d.dxf"]


def test_notice_about_edits_survives_the_detection_and_an_abort_between_the_moves(tmp_path, monkeypatch):
    from samcloud.assistant.storeys import save_storeys
    from samcloud.dxf import jobs
    from samcloud.scan_cad.run import set_aside_changed_storeys

    assistant, floors = tmp_path / "products" / "assistant", {"level_1": ("EG", 0.0), "level_2": ("1OG", 3.0), "level_3": ("2OG", 6.0)}
    before = [{"id": level, "name": name, "floor_z": floor} for level, (name, floor) in floors.items()]
    _storeys(tmp_path, floors)
    for level in ("level_2", "level_3"):
        (assistant / level).mkdir(parents=True)
        (assistant / level / "edits.json").write_text("{}", encoding="utf-8")
        (tmp_path / "products" / "dxf" / level).mkdir(parents=True)
    state = DxfProjectState(levels=before[:1])
    save_storeys(tmp_path, state, before)  # the storey detection puts the edits aside itself
    assert not (assistant / "level_2").is_dir()
    move, moved = jobs.replace_with_retry, []

    def interrupted(source, target):
        if moved:
            raise KeyboardInterrupt
        moved.append(source)
        move(source, target)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(jobs, "replace_with_retry", interrupted)
        set_aside_changed_storeys(tmp_path)
    for _ in range(2):  # the next run, also when everything was moved before it
        aside = set_aside_changed_storeys(tmp_path)
        assert sorted(aside["edits_not_applied"]) == ["level_2", "level_3"]
        assert all((Path(folder) / "edits.json").is_file() for folder in aside["edits_not_applied"].values())
    time.sleep(0.05)
    _storeys(tmp_path, {"level_1": ("EG", 0.0)})  # the next split knows the new storeys
    assert set_aside_changed_storeys(tmp_path) is None


def test_edits_in_use_stop_the_run_instead_of_acting_on_another_storey(tmp_path, monkeypatch):
    from samcloud.dxf import jobs
    from samcloud.dxf.state import DxfProjectState, save_state
    from samcloud.scan_cad.run import set_aside_changed_storeys

    def locked(*_):
        raise PermissionError("in use")

    _storeys(tmp_path, {"level_1": ("EG", 0.0)})
    (tmp_path / "products" / "assistant" / "level_1").mkdir(parents=True)
    save_state(tmp_path, DxfProjectState(levels=[{"id": "level_1", "name": "EG", "floor_z": 3.0}]))
    monkeypatch.setattr(jobs, "replace_with_retry", locked)
    with pytest.raises(RuntimeError, match="belongs to another storey now and is in use"):
        set_aside_changed_storeys(tmp_path)


def test_unknown_storey_names_get_a_clear_message(tmp_path, capsys):
    from samcloud.scan_cad import run as scan_run

    source = tmp_path / "products" / "classified" / "classified.las"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"cloud")
    (tmp_path / "products" / "scan_views.json").write_text('{"stations": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="without --levels"):
        scan_run.run(tmp_path, source, ["level_1"])
    clouds = tmp_path / "products" / "scan_cad"
    clouds.mkdir()
    (clouds / "clouds.json").write_text(json.dumps({"levels": {"level_1": {"name": "EG"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"unknown storey level_9; this project has level_1 \(EG\)"):
        scan_run.run(tmp_path, source, ["level_1", "level_9"])


def test_walls_from_the_photo_detection_are_reported(tmp_path):
    from samcloud.scan_cad.run import photo_walls_warning

    result = tmp_path / "products" / "dxf" / "level_1" / "ortho" / "result.json"
    result.parent.mkdir(parents=True)
    result.write_text('{"fingerprint_inputs": {"scan_walls_missing": true}}', encoding="utf-8")
    assert "photo detection" in photo_walls_warning(tmp_path, "level_1")
    result.write_text('{"fingerprint_inputs": {}}', encoding="utf-8")
    assert photo_walls_warning(tmp_path, "level_1") is None


@pytest.mark.parametrize("named", [True, False])
def test_mobile_scan_gets_measured_walls_from_its_cameras(tmp_path, named):
    """Two rooms with a 12 cm wall between them; the camera next to the wall stands behind it."""
    from samcloud.scan_cad.walls import scan_walls

    rooms = [_wall_surface(0, 0.0, 5, 0.0, (0, 0))[0], _wall_surface(0, 0.12, 5, 0.12, (0, 0), seed=1)[0]]
    points = np.vstack(rooms)
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = [0.001] * 3
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = points.T
    cloud.classification = np.full(len(points), 100, dtype=np.uint8)
    cloud.point_source_id = np.full(len(points), 3 if named else 0, dtype=np.uint16)
    cloud.write(tmp_path / "level_1.las")
    (tmp_path / "products").mkdir()
    cameras = [{"index": 3 + i, "scene": "indoor", "scanner_position": None, "camera_position": [2.5, y, 1.5]} for i, y in enumerate((-3.0, 0.5))]
    (tmp_path / "products" / "scan_views.json").write_text(json.dumps({"stations": cameras}), encoding="utf-8")
    scan = scan_walls(tmp_path / "level_1.las", Frame(np.zeros(3)), 0.0, 3.0, tmp_path, ScanWallSettings(enabled=True))
    assert [wall.evidence for wall in scan.walls] == ["two-sided"]
    assert scan.walls[0].thickness == pytest.approx(0.12, abs=0.015)


def test_door_without_a_wall_beside_it_is_no_door():
    grid = RasterGrid(min_x=-1, max_y=2, pixel_size=0.05, width=140, height=80)
    empty = np.zeros((80, 140), dtype=bool)
    scan = _walls_of(_wall_surface(0, 0, 1.5, 0, (1, -3)))
    beside, alone = (SimpleNamespace(kind="DOOR", center=(x, 0.1), width=0.9, axis_angle=0.0) for x in (2.0, 4.0))
    assert scan_openings(scan, [beside, alone], empty, empty, empty, grid, 1.0) == [beside]
    along = SimpleNamespace(kind="DOOR", center=(0.75, -0.25), width=0.9, axis_angle=0.0)
    assert scan_openings(scan, [along], empty, empty, empty, grid, 1.0) == []


def test_wall_no_longer_than_its_door_goes_into_the_wall_beside_it():
    from samcloud.ortho.vector.double_walls import WallRun, _doors_into_neighbour_walls, _Face

    face = lambda index, a, b: _Face(index, np.array([a, 0.0]), np.array([b, 0.0]), {}, 1)  # noqa: E731
    faces = [face(0, 0, 3), face(1, 3, 4.1), face(2, 4.1, 5)]
    runs = [WallRun(i, 0.0, f.length, t, "interior", "two-sided") for i, (f, t) in enumerate(zip(faces, (0.2, 0.05, 0.14)))]
    door = SimpleNamespace(kind="DOOR", center=(3.55, 0.02), width=1.15, axis_angle=0.0)
    assert _doors_into_neighbour_walls(runs, faces, [door], 1.0) == 1
    assert [(run.face, run.start, run.end) for run in runs] == [(0, 0.0, pytest.approx(4.1)), (2, 0.0, pytest.approx(0.9))]
    long = [WallRun(0, 0.0, 3.0, 0.2, "interior", "two-sided"), WallRun(1, 0.0, 1.1, 0.05, "interior", "two-sided")]
    narrow = SimpleNamespace(kind="DOOR", center=(3.55, 0.02), width=0.8, axis_angle=0.0)
    assert _doors_into_neighbour_walls(long, faces, [narrow], 1.0) == 0 and len(long) == 2


def test_wall_of_a_hall_ends_under_the_floor_above_and_goes_on_beside_it():
    from samcloud.bim.plan_model import BuildingPlan, PlanOpening, PlanRoom, PlanWall
    from samcloud.bim.scene_builder import build_scene
    from samcloud.scan_cad.walls import end_at_next_floor

    def plan(name, floor, ceiling, x1, walls, openings=()):
        ring = [[0, 0], [x1, 0], [x1, 5], [0, 5]]
        room = PlanRoom(id=f"{name}R", name="Raum", polygon={"exterior": ring, "holes": []}, area_m2=5.0 * x1, label_point=(1, 1), floor_z=floor, ceiling_z=ceiling)
        return BuildingPlan("p", name, name, 1.0, {"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()}, floor, floor + 3.6,
                            walls=walls, rooms=[room], openings=list(openings))

    door = PlanOpening(id="O1", kind="DOOR", center=(2.0, -0.1), width_m=0.9, wall_thickness_m=0.2, axis_angle=0.0, host_wall_id="W1")
    hall = plan("level_1", 0.0, 7.6, 10, [PlanWall("W1", [(0, -0.1), (10, -0.1)], 0.2, height_m=7.0, height_source="points"),
                                          PlanWall("W2", [(10.1, 0), (10.1, 5)], 0.2, height_m=3.6, height_source="room_ceiling")], [door])
    above = plan("level_2", 4.6, 8.2, 6, [PlanWall("W1", [(0, -0.1), (6, -0.1)], 0.2)])
    cut = end_at_next_floor(hall, above)
    assert [(w.id, w.height_m) for w in cut.walls] == [("W1", None), ("W1_2", 7.0), ("W2", 3.6)]
    assert cut.walls[0].centreline[1][0] == pytest.approx(6.1, abs=0.05) and cut.openings[0].host_wall_id == "W1"
    assert end_at_next_floor(hall, None) is hall and hall.walls[0].height_m == 7.0
    tops = sorted((round(float(e.params.start[0]), 1), round(float(e.params.height), 2)) for e in build_scene(cut).elements.values() if type(e).__name__ == "WallElement")
    assert tops[0][1] == pytest.approx(3.6, abs=0.02) and max(top for _, top in tops) >= 7.0


def test_terrace_is_no_storey_but_a_split_level_is(scan_profile):
    """A roofless floor of 32 m2 half a storey up; at the back of the house a split level with its own ceiling."""
    parts = [_plate(0, 0, 8, 6, 0.0, 102), _plate(0, 0, 8, 6, 2.4, 101), _plate(0, -5, 8, -1, 1.4, 102),
             _plate(9, 0, 14, 6, 1.4, 102), _plate(9, 0, 14, 6, 3.8, 101), _plate(0, 0, 8, 6, 2.7, 102), _plate(0, 0, 8, 6, 5.1, 101)]
    xyz, classes = _join(parts)
    _project(scan_profile, xyz, [])
    floors = lambda xyz, classes: [level["floor_z"] for level in detect_scan_levels(scan_profile, DxfProjectState(), xyz, classes)]  # noqa: E731
    assert floors(xyz, classes) == pytest.approx([0.0, 1.4, 2.7], abs=0.03)
    without = ~((xyz[:, 0] > 8.5))
    assert floors(xyz[without], classes[without]) == pytest.approx([0.0, 2.7], abs=0.03)


def test_station_under_the_open_sky_goes_to_the_outdoor_zone(tmp_path):
    from samcloud.scan_cad.levels import open_air_stations
    from samcloud.scan_cad.project import stations
    from samcloud.scan_cad.split import _open_air

    xyz, classes = _join([_plate(0, 0, 5, 5, 0.0, 102), _plate(0, 0, 5, 5, 2.4, 101), _plate(0, -6, 5, -1, 0.0, 102)])
    room, yard, named = ({"index": i, "name": name, "scene": "indoor", "scanner_position": [2.5, y, 1.5]} for i, name, y in ((1, "a", 2.5), (2, "b", -3.5), (3, "05_1OG 7", -3.5)))
    _project(tmp_path, xyz, [room, yard, named])
    with np.load(tmp_path / "products" / "dxf" / "preview.npz") as data:
        np.savez(tmp_path / "products" / "dxf" / "preview.npz", **data, cls=classes)
    assert open_air_stations(tmp_path) == [2]
    folder = tmp_path / "products" / "scan_cad"
    folder.mkdir()
    (folder / "clouds.json").write_text('{"open_air_stations": [2]}', encoding="utf-8")
    assert [item["scene"] for item in stations(tmp_path)] == ["indoor", "outdoor", "indoor"]
    chunk = laspy.ScaleAwarePointRecord.zeros(4, point_format=laspy.PointFormat(7), scales=[1] * 3, offsets=[0] * 3)
    chunk.classification, chunk.point_source_id = [102, 102, 107, 100], [1, 2, 2, 2]
    zone, codes = _open_air(chunk, [2])
    assert zone.tolist() == [0, 2, 2, 2] and codes.tolist() == [102, 73, 77, 100]


@pytest.mark.parametrize("stored", [None, "without", "with"])
def test_splitting_again_and_again_gives_the_same_storeys(tmp_path, stored):
    """The stations moved outdoors come from the scan, not from what the last split wrote about them."""
    from samcloud.scan_cad.split import clouds_state

    source, _ = _split_project(tmp_path)
    with laspy.open(source) as reader:
        las = reader.read()
    xyz, codes = np.column_stack((las.x, las.y, las.z)), np.asarray(las.classification)
    las.point_source_id = np.where(xyz[:, 1] > 2.0, 2, 1).astype(np.uint16)
    las.write(source)
    inside = np.isin(codes, (101, 102)) & (xyz[:, 1] < 2.0)
    stations = [{"index": i, "name": name, "scene": "indoor", "scanner_position": [2.0, y, 1.5]} for i, name, y in ((1, "a", 1.0), (2, "b", 40.0))]
    _project(tmp_path, xyz[inside], stations)
    with np.load(tmp_path / "products" / "dxf" / "preview.npz") as data:
        np.savez(tmp_path / "products" / "dxf" / "preview.npz", **data, cls=codes[inside])
    levels, folder, runs = load_state(tmp_path).levels, tmp_path / "products" / "scan_cad", []
    if stored:  # an older version left its own list behind
        manifest = json.loads((folder / "clouds.json").read_text(encoding="utf-8"))
        (folder / "clouds.json").write_text(json.dumps({**manifest, "open_air_stations": [2] if stored == "with" else []}), encoding="utf-8")
    for _ in range(3):
        manifest = split_storeys(tmp_path, source, Frame(np.zeros(3)), levels, (xyz.min(axis=0), xyz.max(axis=0)))
        assert manifest["open_air_stations"] == [2] and clouds_state(tmp_path, source) == "current"
        runs.append({path.name: path.read_bytes() for path in folder.iterdir()})
    assert runs[0] == runs[1] == runs[2]


def test_a_washbasin_on_a_thin_partition_belongs_to_the_bath():
    from shapely.geometry import box

    from samcloud.ortho.vector.room_names import fixtures_in_one_room, name_rooms

    rooms = [box(0, 0, 1.95, 3), box(2.05, 0, 5, 3)]
    toilet, basin = ((0.5, 2.5), "toilet"), ((2.2, 1.5), "washbasin")  # measured together with the pipes behind the partition
    names = lambda points, outline: [item.name for item in name_rooms(rooms, fixtures_in_one_room(rooms, points, {len(points) - 1: outline}, 1.0), 1.0)]  # noqa: E731
    assert names([toilet, basin], box(1.9, 1.2, 2.5, 1.8)) == ["Bad", None]
    assert names([basin], box(1.9, 1.2, 2.5, 1.8)) == [None, "Bad"]  # nothing says it is the other room's
    assert names([toilet, basin], box(2.15, 1.2, 2.5, 1.8)) == ["Bad", "Bad"]  # stands in the next room only


def test_storey_area_ends_at_the_side_walls_of_a_terraced_house():
    from samcloud.scan_cad.split import _interior, _with_walls

    floor = np.zeros((60, 60), dtype=bool)  # 0.25 m cells: a house of 5 x 6 m, a wing, 0.5 m of eaves
    floor[20:40, 20:44] = floor[40:52, 30:44] = True
    ceiling = floor.copy()
    ceiling[18:20, 5:55] = True
    interior = _interior(floor, ceiling)
    assert interior[21:39, 21:43].all() and interior[41:51, 31:43].all() and not interior[18:20, :17].any()
    storey = _with_walls(interior)
    assert storey[16:20, 24:40].all()  # the walls and reveals outside the room
    assert not storey[16:20, :16].any() and not storey[16:20, 48:].any()  # the neighbours' front
    wings = np.zeros((60, 60), dtype=bool)  # windows seen along rooms nobody scanned, between two wings and beside them
    wings[10:40, 10:20] = wings[10:40, 40:50] = True
    ceiling = wings.copy()
    ceiling[10, 25:36] = ceiling[10, 52:60] = True
    storey = _with_walls(_interior(wings, ceiling))
    assert storey[8:12, 25:36].all() and not storey[8:12, 55:].any() and not storey[20:35, 25:35].any()


def test_wall_of_a_room_goes_on_where_the_ceiling_has_a_gap_but_not_past_the_room():
    from samcloud.scan_cad.walls import ScanFace, _fronts_in_storey

    def face(x, y0, y1, side, outdoor):
        return ScanFace(np.array([x, y0]), np.array([x, y1]), np.array([side, 0.0]), outdoor)

    faces = [face(0.2, 0.0, 6.0, 1.0, False), face(0.0, 2.6, 2.95, -1.0, True), face(-0.4, 3.3, 4.0, -1.0, True), face(0.0, 4.0, 6.0, -1.0, True),  # pieces of its outer side
             face(9.0, 2.6, 2.95, 1.0, True), face(8.8, 2.6, 2.95, -1.0, True)]  # the end of a neighbour's front, seen from outdoors only
    walls = _fronts_in_storey(faces, pair_faces(faces), cKDTree([[x, y] for x in (1.2, 1.7) for y in (0.1, 1.0, 2.0, 4.0)]))  # the room ends at 4 m, the neighbour's front goes on
    bands = [wall_band(faces[wall.face], wall) for wall in walls]
    assert max(band.bounds[2] for band in bands) < 1.0 and max(band.bounds[3] for band in bands) < 4.4
    assert unary_union(bands).buffer(0.03).contains(LineString([(0.1, 0.05), (0.1, 3.95)]))


def test_front_behind_a_cavity_stays_when_it_goes_on_on_both_sides():
    from samcloud.scan_cad.split import _interior, _with_walls

    floor = np.zeros((60, 60), dtype=bool)
    floor[20:40, 10:50] = True
    floor[35:40, 20:36] = False  # 0.25 m cells: a cavity 1.25 m deep in front of the glazing, 4 m long
    storey = _with_walls(_interior(floor, floor))
    assert storey[36:42, 10:50].all()
    end = floor.copy()
    end[35:40, 36:] = False  # the same place at the corner of the house: what lies there is not its front
    assert not _with_walls(_interior(end, end))[41:, 44:].any()


def test_landing_beside_the_rooms_stays_in_the_storey_but_not_a_terrace(tmp_path):
    parts = [_plate(0, 0, 6, 8, 0.0, 102), _plate(0, 0, 6, 8, 3.6, 101), _plate(0, 0, 6, 8, 4.0, 102), _plate(0, 0, 6, 8, 7.6, 101),
             _plate(6, 2, 10, 5, 2.0, 102), _plate(6, 2, 10, 5, 7.6, 101), _plate(-4, 2, 0, 5, 2.0, 102)]  # landing below the upper storey, terrace beside it
    xyz, classes = _join(parts)
    source = tmp_path / "products" / "classified" / "classified.las"
    _write_scan(source, xyz, classes, np.ones(len(xyz), dtype=np.uint8))
    levels = [{"id": "level_1", "name": "EG", "floor_z": 0.0, "ceiling_z": 3.6}, {"id": "level_2", "name": "1OG", "floor_z": 4.0, "ceiling_z": 7.6}]
    save_state(tmp_path, DxfProjectState(levels=levels))
    split_storeys(tmp_path, source, Frame(np.zeros(3)), levels, (xyz.min(axis=0), xyz.max(axis=0)))
    x = np.asarray(laspy.read(storey_cloud(tmp_path, "level_1")).x)
    assert x.max() > 9.8 and x.min() > -1.5


def test_front_of_rooms_nobody_scanned_belongs_to_the_storey_between_scanned_ones(tmp_path):
    parts, zones = [], []

    def add(zone, *part):
        parts.append(part)
        zones.append(np.full(len(part[1]), zone, dtype=np.uint8))

    for floor, depth in ((0.0, 10), (4.0, 4), (8.0, 10), (12.0, 4)):  # nobody entered the rooms behind y = 4 of the second and the fourth storey
        add(1, *_plate(0, 0, 12, depth, floor, 102))
        add(1, *_plate(0, 0, 12, depth, floor + 3.6, 101))
    add(1, *_plate(5, 6, 6, 7, 5.0, 117))  # a table seen through the window
    x, z = np.meshgrid(np.arange(-10, 22, 0.1) + 0.05, np.arange(0.3, 15.5, 0.1))
    front = np.column_stack((x.ravel(), np.full(x.size, 10.3), z.ravel()))  # of a terrace of houses
    add(2, front, np.where(x.ravel() % 2 < 1, 6, 104).astype(np.uint8))
    add(2, *_plate(0, 10, 12, 11, 5.0, 5))  # a hedge in front of it
    xyz, classes = _join(parts)
    source = tmp_path / "products" / "classified" / "classified.las"
    _write_scan(source, xyz, classes, np.concatenate(zones))
    levels = [{"id": f"level_{i}", "name": str(i), "floor_z": z, "ceiling_z": z + 3.6} for i, z in enumerate((0.0, 4.0, 8.0, 12.0), 1)]
    save_state(tmp_path, DxfProjectState(levels=levels))
    split_storeys(tmp_path, source, Frame(np.zeros(3)), levels, (xyz.min(axis=0), xyz.max(axis=0)))

    def far(level):
        cloud = laspy.read(storey_cloud(tmp_path, level))
        behind = np.asarray(cloud.y) > 5.5
        return np.asarray(cloud.x)[behind], np.asarray(cloud.z)[behind], np.asarray(cloud.classification)[behind]

    x, z, codes = far("level_2")
    assert set(np.unique(codes)) == {100, 104}  # wall and glass, no hedge and nothing of the furniture
    assert x.min() < 0.2 and x.max() > 11.8 and x.min() > -1.1 and x.max() < 13.1  # not the neighbours' front
    assert z.min() > 3.6 and z.max() < 8.4
    assert not len(far("level_4")[0])  # nothing above says that the house goes on there


def test_yard_and_light_shaft_are_no_room_nobody_scanned():
    from samcloud.scan_cad.split import CELL_M, _interior, _unscanned_fronts, _with_walls

    def cells(*boxes):
        area = np.zeros((120, 80), dtype=bool)
        for x0, y0, x1, y1 in boxes:
            area[tuple(slice(int(a / CELL_M), int(b / CELL_M)) for a, b in ((x0, x1), (y0, y1)))] = True
        return area

    house = cells((2, 2, 28, 17))

    def front(hole=None, open_yard=None, clutter=None):
        """Of the middle storey: scanned below and above, itself only in its first four metres."""
        whole = house & ~cells(*[part for part in (hole, open_yard) if part])
        ceiling = whole & ~cells(*[clutter] if clutter else [])
        scanned = [(whole, ceiling), (whole & cells((2, 2, 28, 6)),) * 2, (whole, ceiling)]
        interiors = [_interior(floor, ceiling) for floor, ceiling in scanned]
        return _unscanned_fronts(interiors, [_with_walls(area) for area in interiors], [ceiling for _, ceiling in scanned])[1]

    full = front()
    assert full[cells((3, 16.5, 27, 17.75), (1.25, 8, 2.5, 16), (27.5, 8, 28.75, 16))].all()
    assert not full[cells((4, 8, 26, 15.5))].any()  # what is seen in there through the windows
    yard, court, shaft = (12, 11, 16.5, 17), (12, 9, 16.5, 14), (18, 9, 21, 12)  # all narrower than RECESS_M
    assert not front(open_yard=yard)[cells((13.5, 12.5, 15, 17.75))].any()
    assert front(open_yard=yard)[cells((11, 12, 12, 17), (16.5, 12, 17.5, 17), (12, 10, 16.5, 11))].all()  # the walls around it stay
    assert not front(hole=court)[cells((13.5, 10.5, 15, 12.5))].any()
    assert not front(hole=shaft)[cells((19.25, 10.25, 19.75, 10.75))].any()
    assert (front(clutter=(20, 9, 21, 10)) == full).all()  # a lamp or a duct hides a piece of the ceiling


def test_shifted_raster_wins_only_with_a_clearly_larger_flight():
    from shapely.geometry import Polygon

    from samcloud.scan_cad.stairs import _without_doubles

    def flight(length, **evidence):
        return SimpleNamespace(footprint=Polygon([(0, 0), (length, 0), (length, 1), (0, 1)]), evidence=evidence)

    plain, one_more, longer = flight(3.6), flight(3.9, shifted=True), flight(6.0, shifted=True)
    assert _without_doubles([one_more, plain]) == [plain]
    assert _without_doubles([plain, longer]) == [longer]


def test_one_surface_seen_as_both_sides_does_not_beat_the_measured_wall():
    """The rear face of a 0.2 m wall was given a viewer on the wrong side, too."""
    ghost = _wall_surface(0, 0.2, 5, 0.2, (2, -3), seed=2)
    scan = _walls_of(_wall_surface(0, 0, 5, 0, (2, -3)), _wall_surface(0, 0.2, 5, 0.2, (2, 4), seed=1), ghost)
    assert [(wall.evidence, round(wall.thickness, 1)) for wall in scan.walls] == [("two-sided", 0.2)]
    panel = _walls_of(_wall_surface(0, 0, 5, 0, (2, -3)), _wall_surface(0, 0, 5, 0, (2, 3), seed=1))
    assert [(wall.evidence, wall.thickness) for wall in panel.walls] == [("sheet", ScanWallSettings().min_thickness_m)]


def test_cut_through_sills_and_clutter_is_no_wall_face():
    rng = np.random.default_rng(3)
    points = np.column_stack((rng.uniform(0, 4, 60_000), rng.uniform(-0.3, 0.3, 60_000), rng.uniform(0.2, 2.5, 60_000)))
    seen = np.tile((0.0, -3.0), (len(points), 1))
    faces = extract_faces(points, seen, np.zeros(len(points), dtype=bool), ScanWallSettings())
    assert not [face for face in faces if abs(face.start[1]) < 0.2]  # only where the points end is a surface


def test_sloped_ceiling_keeps_the_knee_wall():
    from samcloud.scan_cad.walls import LowCeilings

    points, seen = _wall_surface(0, 0, 4, 0, (2, -3), low=0.1, high=0.93)
    slope = np.vstack([_plate(-1, y, 5, y + 0.05, 0.95 - y, 101, 0.05)[0] for y in np.arange(-2.5, 0.3, 0.05)])
    slope = slope[slope[:, 2] >= 0.6]
    settings, outdoor = ScanWallSettings(), np.zeros(len(points), dtype=bool)
    assert extract_faces(points, seen, outdoor, settings) == []
    assert len(extract_faces(points, seen, outdoor, settings, LowCeilings.of(slope))) == 1
    table = np.vstack((_plate(-1, -2, 5, 0.3, 0.95, 101)[0], _plate(-1, -2, 5, 0.3, 2.4, 101)[0]))  # something under the real ceiling
    assert extract_faces(points, seen, outdoor, settings, LowCeilings.of(table)) == []


def test_front_ends_with_the_rooms_behind_it():
    from scipy.spatial import cKDTree

    from samcloud.scan_cad.walls import part_in_storey

    rooms = cKDTree(_plate(3, 0.2, 8, 5, 2.4, 101)[0][:, :2])
    assert part_in_storey(np.zeros(2), np.array([12.0, 0.0]), rooms) == pytest.approx((3.0, 8.0), abs=0.3)
    assert part_in_storey(np.zeros(2), np.array([12.0, 0.0]), None) == (0.0, 12.0)
    assert part_in_storey(np.array([10.0, 0.0]), np.array([11.0, 0.0]), rooms) == (0.0, 0.0)


def test_front_piece_whose_end_only_meets_the_ceiling_leaves_no_wall_without_length():
    from samcloud.scan_cad.walls import ScanFace, ScanWall, _fronts_in_storey

    face = ScanFace(np.array([0.0, 0.0]), np.array([1.2, 0.0]), np.array([0.0, 1.0]), True)
    long_face = ScanFace(np.array([1.2, -0.3]), np.array([9.0, -0.3]), np.array([0.0, 1.0]), True)
    ceiling = cKDTree(np.array([[1.4, y] for y in (-1.5, -1.0, 1.0, 1.5)] + [[x, 1.2] for x in np.arange(1.4, 9.0, 0.1)]))
    # the piece ends where the rooms begin: 0.6000000000000001 .. 0.6000000000000014 before the fix
    walls = [ScanWall(0, 0.6000000000000001, 1.2, 0.16, True, "two-sided"), ScanWall(1, 0.0, 7.8, 0.3, True, "two-sided")]
    kept = _fronts_in_storey([face, long_face], walls, ceiling)
    assert [wall.face for wall in kept] == [1] and kept[0].end - kept[0].start > 7.0  # the real wall stays


def test_side_of_a_window_is_no_wall_but_a_partition_is():
    from dataclasses import replace

    from samcloud.scan_cad.walls import ScanFace, ScanWall, without_reveals

    def wall(index, start, end, facing, exterior=False, evidence="two-sided"):
        start, end = np.array(start, dtype=float), np.array(end, dtype=float)
        return ScanFace(start, end, np.array(facing, dtype=float)), ScanWall(index, 0.0, float(np.linalg.norm(end - start)), 0.2, exterior, evidence)

    items = [wall(0, (0, 0), (6, 0), (0, 1), True), wall(1, (2, 0), (2, 0.5), (1, 0), evidence="one-sided"), wall(2, (4, 0), (4, 3), (1, 0)), wall(3, (4, 3), (4.5, 3), (0, 1))]
    kept = without_reveals(ScanWalls([face for face, _ in items], [item for _, item in items]))
    assert [item.face for item in kept.walls] == [0, 2, 3]
    glass = replace(items[0][1], evidence="glazing")
    both_sides, before_door = wall(1, (2, 0), (2, 0.6), (1, 0)), wall(1, (2, 0), (2, 0.5), (1, 0), evidence="one-sided")
    for face, stub in (both_sides, before_door):
        others = [wall(2, (2, 1.4), (2, 4), (1, 0))] if stub is before_door[1] else []
        faces = [items[0][0], face, *(other for other, _ in others)]
        assert without_reveals(ScanWalls(faces, [glass, stub, *(other for _, other in others)])).walls[1:2] == [stub]
    fin = wall(1, (2, 0), (2, 0.4), (1, 0))  # of a post of the glazing
    assert without_reveals(ScanWalls([items[0][0], fin[0]], [glass, fin[1]])).walls == [glass]
    apart = wall(1, (2, 3), (2, 3.6), (1, 0))
    assert len(without_reveals(ScanWalls([items[0][0], apart[0]], [glass, apart[1]])).walls) == 2


def test_short_face_between_a_front_and_a_door_is_wall():
    stub = _wall_surface(0.2, 0.05, 0.95, 0.05, (0.5, -3), seed=1)  # it starts 0.2 m before the pier of the front
    front = _wall_surface(0, 0, 0, -3, (3, -1))
    assert len(_walls_of(front, stub).walls) == 2
    assert len(_walls_of(front, _wall_surface(0.2, 0.25, 0.95, 0.25, (0.5, -3), seed=1)).walls) == 1  # beside it: equipment


def test_planes_of_one_window_give_one_window_and_a_pier_none():
    from samcloud.scan_cad.glazing import find_panes

    front = _glazed_front()
    outer = _panel(0, -0.25, 0.1, 2.9, 0.9, 0.96, 104), _panel(0, -0.25, 0.1, 2.9, 2.6, 2.66, 104), *(_panel(0, -0.25, x, x + 0.08, 0.9, 2.66, 104) for x in (0.1, 2.8))
    bands = find_panes(np.vstack((front, *outer)), 3.5, [0.0, np.pi / 2])
    assert sum(len(panes) for _, panes in bands) == 5
    pier = _panel(0, 0.3, 3.05, 4.45, 0.0, 3.4, 100)  # wall behind the third field
    centres = [pane.center[0] for _, panes in find_panes(np.vstack((front, pier)), 3.5, [0.0, np.pi / 2]) for pane in panes]
    assert sorted(centres) == pytest.approx([0.75, 2.25, 5.25, 6.75], abs=0.1)
    column = _panel(0, 0.3, 2.9, 3.4, 0.0, 3.4, 100)  # the end of a partition reaches past a post
    assert sum(len(panes) for _, panes in find_panes(np.vstack((front, column)), 3.5, [0.0, np.pi / 2])) == 5
    rooms = cKDTree(_plate(0, 0.5, 8, 4, 3.4, 101)[0][:, :2])
    blind, lining = _panel(0, -0.3, 0, 7.5, 0.0, 3.4, 100), _panel(0, 0.4, 0, 7.5, 0.0, 3.4, 100)  # in front of and behind clear panes
    for wall in (blind, lining):
        assert sum(len(panes) for _, panes in find_panes(np.vstack((front, wall)), 3.5, [0.0, np.pi / 2], rooms)) == 5


def test_open_sash_and_dirt_leave_the_panes_of_a_row_whole():
    from samcloud.scan_cad.glazing import panes_of_band
    from samcloud.scan_cad.walls import ScanFace

    band, front = ScanFace(np.array([0, 0.1]), np.array([7.5, 0.1]), np.array([0, 1.0])), _glazed_front()
    sash = _panel(0, 0.3, 2.9, 3.35, 0.0, 3.4, 100), _panel(1, 3.35, 0.12, 0.3, 0.85, 1.6, 100)
    dirt = [_panel(0, 0.1, lo, hi, 0.87 + 0.05 * row, 0.89 + 0.05 * row, 104) for lo, hi, rows in ((3.04, 4.46, 29), (3.6, 3.7, 32)) for row in range(rows)]
    for extra in (sash, dirt):  # in the third field; two columns of the dirt are a little fuller than the others
        assert [pane.width for pane in panes_of_band(np.vstack((front, *extra)), band, 3.5)] == pytest.approx([1.4] * 5, abs=0.06)


def _post(x, depth, code=104, low=0.8, high=2.2, across=0.0, width=0.2):
    """An upright post in the plane of a window or behind it: its face and its two sides."""
    return np.vstack((_panel(0, across, x - width / 2, x + width / 2, low, high, code), *(_panel(1, x + side * width / 2, across, across + depth, low, high, code) for side in (-1, 1))))


def _places(points):
    return [(round(float(pane.center[0]), 2), round(float(pane.width), 2)) for pane in sorted(_windows(points), key=lambda pane: pane.center[0])]


def test_stile_or_joint_does_not_cut_a_pane():
    from samcloud.scan_cad.glazing import glaze

    walls = _walls_of(_wall_surface(-3, 0, 0, 0, (2, 5)), _wall_surface(7.5, 0, 10, 0, (2, 5), seed=1))
    centres = [0.75, 2.25, 3.75, 5.25, 6.75]
    stile = _panel(0, 0.1, 3.72, 3.76, 0.8, 3.0, 104)  # the edge of an open sash in the third field of a row
    windows = sorted(glaze(walls, np.vstack((_glazed_front(), stile)), 3.5).windows, key=lambda pane: pane.center[0])
    assert [pane.center[0] for pane in windows] == pytest.approx(centres, abs=0.08) and [pane.width for pane in windows] == pytest.approx([1.4] * 5, abs=0.12)
    pane, = _places(_window((1.0, 1.1), (2.51, 2.54), (3.9, 4.0)))  # two sheets of an indoor window
    assert pane == pytest.approx((2.5, 2.8), abs=0.12)


def test_a_strip_cut_off_a_pane_of_a_row_is_no_window_of_its_own():
    from samcloud.scan_cad.glazing import panes_of_band
    from samcloud.scan_cad.walls import ScanFace

    band = ScanFace(np.array([0, 0.1]), np.array([7.5, 0.1]), np.array([0, 1.0]))
    edge = _post(3.47, 0.3, low=0.8, high=3.4, across=0.1, width=0.05)  # deep like a post, but the posts of the row stand elsewhere
    assert [pane.width for pane in panes_of_band(np.vstack((_glazed_front(), edge)), band, 3.5)] == pytest.approx([1.4] * 5, abs=0.12)
    middle = _post(3.75, 0.3, low=0.8, high=3.4, across=0.1, width=0.05)  # two equal halves are two windows
    assert len(panes_of_band(np.vstack((_glazed_front(), middle)), band, 3.5)) == 6


def test_the_field_between_two_rows_keeps_the_window_a_curtain_half_hides():
    from samcloud.scan_cad.glazing import panes_of_band
    from samcloud.scan_cad.walls import ScanFace

    band, front = ScanFace(np.array([0, 0.1]), np.array([7.5, 0.1]), np.array([0, 1.0])), _glazed_front()
    row = panes_of_band(front, band, 3.5)[2]
    field = ScanFace(np.array([2.95, 0.1]), np.array([4.55, 0.1]), np.array([0, 1.0]))
    curtain = _panel(0, 0.1, 3.85, 4.5, 0.0, 3.4, 100)
    for hidden, between, widths in ((curtain, True, [0.8]), (curtain, False, []), (_panel(0, 0.1, 3.5, 4.5, 0.0, 3.4, 100), True, [])):
        assert [pane.width for pane in panes_of_band(np.vstack((front, hidden)), field, 3.5, None, row, between)] == pytest.approx(widths, abs=0.1)


def test_post_separates_two_windows():
    wide = _window((1.0, 1.1), (3.9, 4.0))
    two = [pytest.approx((1.75, 1.3), abs=0.12), pytest.approx((3.25, 1.3), abs=0.12)]
    assert _places(np.vstack((wide, _post(2.5, 0.3)))) == two
    blind = _panel(0, 0.0, 1.0, 4.0, 0.8, 2.2, 104)  # both windows closed by a blind: only the depth shows the post
    left, right = _places(np.vstack((wide, blind, _post(2.5, 0.35, across=-0.2))))
    assert (left[0] + left[1] / 2, right[0] - right[1] / 2) == pytest.approx((2.4, 2.6), abs=0.12)
    assert len(_places(np.vstack((wide, blind)))) == 1


def test_what_stands_apart_from_the_glass_separates_nothing():
    wide = _window((1.0, 1.1), (3.9, 4.0))
    whole = _places(wide)
    column = _post(2.5, 0.3, 100, 0.0, 2.4, across=0.3)
    plant = np.vstack([_panel(0, 0.25 + 0.05 * step, 2.0 + 0.1 * step, 2.5 + 0.1 * step, 0.0, 1.3, 104) for step in range(4)])
    curtain = _panel(0, 0.2, 1.6, 2.3, 0.0, 2.3, 104)
    for thing in (column, plant, curtain):
        assert _places(np.vstack((wide, thing))) == [pytest.approx(whole[0], abs=0.06)]
    for shutter in (_panel(0, 0.0, 1.1, 3.9, 1.5, 2.2, 104), _panel(0, -0.1, 1.1, 3.9, 1.5, 2.2, 104)):  # half closed
        assert _places(np.vstack((wide, shutter))) == [pytest.approx(whole[0], abs=0.06)]


@pytest.mark.parametrize("across", [0.075, 0.125, 0.15, 0.175, 0.2, 0.3])
@pytest.mark.parametrize("side", [-1, 1])
def test_thing_near_a_blind_does_not_split_the_window(across, side):
    closed = np.vstack((_window((1.0, 1.1), (3.9, 4.0)), _panel(0, 0.0, 1.0, 4.0, 0.8, 2.2, 104)))
    whole, = _places(closed)
    strip = _panel(0, side * across, 2.45, 2.55, 0.8, 2.2, 104)
    folds = np.vstack([_panel(0, side * (0.05 + 0.05 * abs(np.sin(np.pi * step / 5))), 2.3 + 0.02 * step, 2.32 + 0.02 * step, 0.8, 2.2, 104, step=0.01) for step in range(20)])
    deep = np.vstack([_panel(0, side * (0.05 + 0.15 * abs(np.sin(np.pi * step / 7))), 2.3 + 0.02 * step, 2.32 + 0.02 * step, 0.8, 2.2, 104, step=0.01) for step in range(20)])
    for thing in (strip, folds, deep):
        assert _places(np.vstack((closed, thing))) == [pytest.approx(whole, abs=0.06)]


def test_glass_down_to_the_floor_is_not_joined():
    front = _window((1.0, 1.06), (1.97, 2.0), (2.94, 3.0), sill=0.1)  # fixed glass and a glass door, nothing called door
    assert [width for _, width in _places(front)] == pytest.approx([0.9, 0.9], abs=0.12)


def test_fixed_glass_beside_a_door_stays_a_window_of_its_own():
    from samcloud.scan_cad.glazing import glaze, window_openings

    front = _window((1.0, 1.1), (2.1, 2.16), (3.1, 3.2), sill=0.1)
    leaf = np.vstack((_panel(0, 0.0, 2.17, 2.2, 0.1, 2.2, 103), _panel(0, 0.0, 3.05, 3.1, 0.1, 2.2, 103)))
    result = glaze(_walls_of(_wall_surface(0, 0, 6, 0, (2, -3))), np.vstack((front, leaf)), 2.4)
    door = SimpleNamespace(kind="DOOR", center=(2.65, 0.0), width=0.9, axis_angle=0.0)
    window, = window_openings(result, [door], 1.0)
    assert (window.center[0], window.width) == (pytest.approx(1.6, abs=0.08), pytest.approx(1.0, abs=0.12))


def test_strips_beside_a_curtain_are_one_window():
    from samcloud.scan_cad.glazing import find_panes

    outer = _window((2.0, 2.1), (2.5, 2.8), (3.2, 3.3), (4.0, 4.1), (4.6, 4.7), (5.2, 5.3), width=7.0)  # only a strip on either side of the curtain is clear
    inner = [_panel(0, 0.25, lo, hi, low, high, 104) for lo, hi, low, high in ((2.05, 2.15, 0.8, 2.2), (3.15, 3.25, 0.8, 2.2), (2.05, 3.25, 0.8, 0.88), (2.05, 3.25, 2.12, 2.2))]
    panes = [pane for _, found in find_panes(np.vstack((outer, *inner, _panel(0, 0.25, 2.05, 3.25, 0.0, 0.8, 100))), 2.4, [0.0, np.pi / 2]) for pane in found]
    assert (panes[-1].center[0], panes[-1].width) == pytest.approx((2.65, 1.1), abs=0.12)
    assert not [pane for pane in panes[:-1] if pane.center[0] < 3.2]


def test_window_behind_a_drawn_curtain_is_one_window():
    from samcloud.scan_cad.glazing import find_panes

    parapet = _panel(0, 0, 0, 5, 0.0, 0.75, 100)  # a dormer: nothing was measured above the curtain
    curtain = _panel(0, 0, 2, 3.3, 0.75, 2.2, 104)
    thin = (curtain[:, 2] > 1.4) & (curtain[:, 2] < 1.75) & ((curtain[:, 0] > 2.25) & (curtain[:, 0] < 2.55) | (curtain[:, 0] > 2.75) & (curtain[:, 0] < 3.0))
    ((_, panes),) = find_panes(np.vstack((parapet, curtain[~thin])), 2.5, [0.0, np.pi / 2])
    assert [(pane.center[0], pane.width) for pane in panes] == [pytest.approx((2.65, 1.3), abs=0.11)]
    assert (panes[0].sill, panes[0].head) == pytest.approx((0.75, 2.2), abs=0.10)


@pytest.mark.parametrize("case,count", [("recessed", 1), ("poster", 0), ("inner wall", 0), ("terrace", 0), ("taken", 0), ("end of a front", 0), ("beside a front", 1), ("inner glazing", 1), ("corner", 1), ("outside a corner", 0), ("thick front", 0),
                                        ("in front of the wall", 0), ("no wall", 0)])
def test_refined_window_counts_in_an_outer_wall_behind_its_face(case, count):
    from samcloud.scan_cad.glazing import refined_windows

    scan = _walls_of(_wall_surface(0, 5, 2, 5, (2, 8)), _wall_surface(3.2, 5, 6, 5, (2, 8), seed=1))
    frame = _panel(0, 4.9, 2.0, 3.2, 1.0, 2.0, 104)
    if case == "poster":
        frame[:, 1] = 5.03
    scan.frames = frame
    scan.ceiling = _plate(0, 0 if case == "inner wall" else 5, 6, 9, 2.5, 101)[0]
    if case in ("corner", "outside a corner", "thick front"):  # the glazed side front stands at the end of the window; the room lies on one side of it
        from samcloud.scan_cad.walls import ScanFace, ScanWall

        scan.ceiling = _plate(*((3.4, 5, 6, 9) if case == "outside a corner" else (0, 5, 3.0, 9)), 2.5, 101)[0]
        face, thickness = (3.10, 0.5) if case == "thick front" else (3.25, 0.2)  # its middle at 2.85 or 3.15; the opening ends at 3.2
        scan.walls.append(ScanWall(len(scan.faces), 0.0, 4.0, thickness, True, "glazing"))
        scan.faces.append(ScanFace(np.array([face, 5.0]), np.array([face, 9.0]), np.array([1.0, 0.0])))
    if case == "no wall":
        scan.walls.clear()
    if case in ("end of a front", "beside a front", "inner glazing"):  # a glazed front at a right angle: the frame at its end is no window
        from samcloud.scan_cad.walls import ScanFace, ScanWall

        at = 1.8 if case == "beside a front" else 2.6
        scan.walls.append(ScanWall(len(scan.faces), 0.0, 4.0, 0.1, case != "inner glazing", "glazing"))
        scan.faces.append(ScanFace(np.array([at, 0.6]), np.array([at, 4.6]), np.array([1.0, 0.0])))
    opening = SimpleNamespace(kind="WINDOW", center=(2.6, 4.9 if case != "in front of the wall" else 4.55), axis_angle=0.0, width=1.2, wall_thickness=0.2, sill_m=1.0, head_m=2.0)
    others = [SimpleNamespace(kind="DOOR", center=(2.8, 4.9), axis_angle=0.0, width=0.9)] if case == "taken" else []
    outside = _area(0, 0, 20, 10) if case == "terrace" else _area(0, 0, 20, 4)
    assert len(refined_windows(scan, [opening], others, outside, _ground_grid(), 1.0)) == count


def test_refined_window_and_its_echo_in_front_of_the_wall_are_one():
    from samcloud.scan_cad.glazing import refined_windows

    scan = _walls_of(_wall_surface(0, 5, 2, 5, (2, 8)), _wall_surface(3.2, 5, 6, 5, (2, 8), seed=1))
    scan.frames, scan.ceiling = _panel(0, 4.9, 2.0, 3.2, 1.0, 2.0, 104), _plate(0, 5, 6, 9, 2.5, 101)[0]
    echo, real, far = (SimpleNamespace(kind="WINDOW", center=centre, axis_angle=0.0, width=1.0, wall_thickness=0.2, sill_m=1.0, head_m=2.0) for centre in ((2.55, 4.78), (2.6, 4.9), (2.6, 14.9)))
    assert refined_windows(scan, [echo, real, far], [], _area(0, 0, 20, 4), _ground_grid(), 1.0) == [real]


def test_door_comes_back_when_the_window_read_in_its_place_is_none():
    from samcloud.ortho.vector.indoor import Opening
    from samcloud.scan_cad.glazing import doors_behind

    door = Opening("DOOR", (2.4, 5.0), 1.5, 0.0, 0.12, evidence="scan-wall")
    window = Opening("WINDOW", (1.65, 5.0), 0.9, 0.0, 0.12)
    assert doors_behind([window], [door], [], 1.0) == [door]
    assert doors_behind([], [door], [], 1.0) == []  # the refinement had another reason
    assert doors_behind([window], [door], [Opening("PASSAGE", (2.5, 5.0), 1.4, 0.0, 0.12)], 1.0) == []
    assert doors_behind([window], [Opening("DOOR", (2.4, 5.0), 1.5, 0.0, 0.12), Opening("DOOR", (1.65, 5.0), 0.9, np.pi / 2, 0.12, evidence="scan-wall")], [], 1.0) == []


def test_strip_cut_off_along_a_wall_end_stays_with_its_room():
    from shapely.geometry import box

    from samcloud.scan_cad.levels import with_narrow_strips

    office, strip, closet, bath = box(0, 0, 4, 5), box(4, 0.2, 4.36, 4.7), box(7, 0, 7.5, 2), box(4.5, 0, 6.5, 3)
    rooms = with_narrow_strips([office, strip, closet, bath], 1.0)
    assert [room.area for room in rooms] == pytest.approx([20 + 0.36 * 4.5, 1.0, 6.0], abs=0.01)  # the closet touches no room


def test_stair_with_treads_on_part_of_its_width_is_found_and_drawn_once():
    from dataclasses import replace

    from samcloud.ortho.vector.indoor import flight_entities
    from samcloud.ortho.vector.structure.common import LevelPoints, StructureSettings
    from samcloud.scan_cad.stairs import detect_scan_stairs

    flight = _treads(13, 2.55 / 13, 0.22, 1.13, 0.07, 0.55, 0.0)
    stairs, _, _ = detect_scan_stairs(LevelPoints(flight, np.full(len(flight), 105, np.uint8), 2.4), replace(StructureSettings(), stair_top_m=2.55))
    assert len(stairs) == 1 and stairs[0].width_m >= StructureSettings().stair_min_width_m
    symbol = flight_entities(stairs, 1.0)
    assert sum(item["type"] == "text" for item in symbol) == 1
    assert sum(item["type"] == "line" for item in symbol) == stairs[0].riser_count


def test_half_seen_flight_through_walls_is_no_stair():
    from dataclasses import replace

    from shapely.geometry import box

    from samcloud.ortho.vector.structure.common import LevelPoints, StructureSettings
    from samcloud.scan_cad.stairs import detect_scan_stairs, runs_through_walls

    flight = _treads(13, 2.55 / 13, 0.22, 0.0, 0.0, 1.0, 0.0)
    points, settings = LevelPoints(flight, np.full(len(flight), 105, np.uint8), 2.4), replace(StructureSettings(), stair_top_m=2.55)
    crossing, beside = box(0.6, -1, 0.75, 2), box(-1, 1.0, 4, 1.2)
    (stair,), _, _ = detect_scan_stairs(points, settings, crossing)  # all steps seen: the wall is wrong, not the stair
    half = replace(stair, evidence={**stair.evidence, "steps_seen": 5})
    assert [runs_through_walls(item, walls) for item in (stair, half) for walls in (crossing, beside)] == [False, False, True, False]


def test_corner_door_is_known_by_its_leaf_and_frame():
    scan = _walls_of(_wall_surface(0, 0, 3, 0, (2, -3)), _wall_surface(4, -4, 4, 2, (2, -1), seed=1))
    grid = RasterGrid(min_x=-1, max_y=3, pixel_size=0.05, width=160, height=160)
    empty, floor, leaf = (np.zeros((160, 160), dtype=bool) for _ in range(3))
    floor[50:66, 80:100] = True  # x 3-4
    leaf[44:46, 82:98] = True  # beside the opening
    scan.frame_heads = np.column_stack((np.arange(3, 4, 0.02), np.full(50, 0.1)))
    assert scan_openings(scan, [], floor, empty, empty, grid, 1.0) == []
    assert [item.kind for item in scan_openings(scan, [], floor, leaf, empty, grid, 1.0)] == ["DOOR"]


def _door(x, y, width, evidence="gap", thickness=0.2):
    from samcloud.ortho.vector.indoor import Opening

    return Opening("DOOR", (x, y), width, 0.0, thickness, evidence=evidence, hinge_side="left")


def _frame_points(x, width, heights, code):
    along, height = (part.ravel() for part in np.meshgrid(np.arange(x - width / 2 + 0.06, x + width / 2 - 0.05, 0.02), heights))
    return np.column_stack((along, np.zeros(len(along)), height, np.full(len(along), code)))


def test_a_window_above_its_parapet_is_no_door():
    from samcloud.scan_cad.walls import without_doors_above_parapets

    chest, low, floor = np.arange(0.9, 2.0, 0.05), np.arange(0.05, 0.6, 0.05), np.column_stack((np.arange(0, 9, 0.02), np.zeros(450)))
    window = np.vstack((_frame_points(1, 0.8, chest, 104), _frame_points(1, 0.8, low, 100)))  # the wall goes on below it
    closed, glazed = _frame_points(4, 0.8, np.concatenate((low, chest)), 103), np.vstack((_frame_points(7, 0.8, chest, 104), _frame_points(7, 0.8, low[:2], 103)))
    scan = ScanWalls([], [], frames=np.vstack((window, closed, glazed)), floor=floor)
    doors = [_door(1, 0, 0.8), _door(4, 0, 0.8), _door(7, 0, 0.8), _door(8.4, 0, 0.8)]  # the last one stands open: nothing in it
    assert without_doors_above_parapets(scan, doors, 1.0) == doors[1:]


def test_an_open_stretch_without_a_frame_is_a_passage():
    from samcloud.scan_cad.walls import room_edges, settle_doors

    height, along = (part.ravel() for part in np.meshgrid(np.arange(0.25, 2.0, 0.05), np.arange(-1.1, 1.1, 0.02)))
    rays = np.column_stack((along, np.full(len(along), -2.0), height, along, np.full(len(along), 2.0), height))
    frame = np.column_stack((np.arange(-1.2, 1.2, 0.02), np.zeros(120)))
    door = _door(0, 0, 2.3)
    (passage,) = settle_doors(ScanWalls([], [], rays=rays), [door], 1.0)
    assert (passage.kind, passage.width, passage.hinge_side) == ("passage", 2.3, None)
    assert [item.kind for item in room_edges([passage])] == ["passage"]
    narrow = settle_doors(ScanWalls([], [], rays=rays), [_door(0, 0, 0.9)], 1.0)  # no leaf, but the washroom stays a room of its own
    assert [item.kind for item in narrow] == ["passage"] and [item.kind for item in room_edges(narrow)] == ["DOOR"]
    assert settle_doors(ScanWalls([], [], rays=rays, frame_heads=frame), [door], 1.0) == [door]  # a frame runs across it
    assert settle_doors(ScanWalls([], [], rays=rays[along < 0.5]), [door], 1.0) == [door]  # something stands in it


def test_where_a_corridor_opens_into_a_room_is_no_passage():
    from samcloud.scan_cad.walls import settle_doors

    height, along = (part.ravel() for part in np.meshgrid(np.arange(0.25, 2.0, 0.05), np.arange(-1.1, 1.1, 0.02)))
    rays = np.column_stack((along, np.full(len(along), -2.0), height, along, np.full(len(along), 2.0), height))
    flat = _plate(-2, -1, 2, 1, 3.4, 101)[0]
    lintel = flat[np.abs(flat[:, 1]) > 0.1]
    assert settle_doors(ScanWalls([], [], rays=rays, ceiling=flat), [_door(0, 0, 2.3)], 1.0) == []
    assert [item.kind for item in settle_doors(ScanWalls([], [], rays=rays, ceiling=lintel), [_door(0, 0, 2.3)], 1.0)] == ["passage"]
    assert [item.kind for item in settle_doors(ScanWalls([], [], rays=rays, ceiling=flat), [_door(0, 0, 0.9)], 1.0)] == ["passage"]  # a doorway


def test_a_low_ceiling_is_no_door_frame():
    from samcloud.scan_cad.walls import _under_flat_ceiling

    gap = np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1.6, 0.2
    low = _plate(-2, -1, 2, 1, 2.25, 101)[0]
    beam = low.copy()
    beam[np.abs(beam[:, 1]) <= 0.15, 2] = 2.05
    assert _under_flat_ceiling(ScanWalls([], [], ceiling=low), *gap, 2.35)
    assert not _under_flat_ceiling(ScanWalls([], [], ceiling=beam), *gap, 2.35)
    assert not _under_flat_ceiling(ScanWalls([], [], ceiling=low + (0, 0, 0.4)), *gap, 2.35)  # that one is no frame height


def test_a_passage_of_the_first_pass_parts_the_rooms_of_the_second_too():
    from samcloud.scan_cad.walls import room_edges, settle_doors

    height, along = (part.ravel() for part in np.meshgrid(np.arange(0.25, 2.0, 0.05), np.arange(-1.1, 1.1, 0.02)))
    scan = ScanWalls([], [], rays=np.column_stack((along, np.full(len(along), -2.0), height, along, np.full(len(along), 2.0), height)))
    door, refined = _door(0, 0, 0.9), replace(_door(0.02, 0, 0.92, "3d:default"), kind="passage")
    assert [item.kind for item in room_edges(settle_doors(scan, [refined], 1.0, [door]))] == ["DOOR"]
    assert [item.kind for item in room_edges(settle_doors(scan, [refined], 1.0, [_door(3, 0, 0.9)]))] == ["passage"]  # the walls never took it for a door


def test_the_open_leaf_of_a_door_is_no_door():
    from samcloud.scan_cad.walls import without_doors_on_leaves

    double = replace(_door(0, 0, 2.0), leaf_hinge=(-1.0, 0.0), leaf_free=(-1.05, 1.05))
    leaf, stile = replace(_door(-1.03, 0.6, 0.7), axis_angle=np.pi / 2), _door(-1.28, 0.1, 0.6)
    assert without_doors_on_leaves([double, leaf, stile], 1.0) == [double]
    corner, beside = replace(_door(-1.3, 0.6, 0.8), axis_angle=np.pi / 2), _door(-1.5, 0, 0.8)  # a door in the next wall, one behind a post
    longer = replace(_door(-1.03, 0.8, 1.2), axis_angle=np.pi / 2)  # reaches beyond the leaf
    assert without_doors_on_leaves([double, corner, beside, longer], 1.0) == [double, corner, beside, longer]


def test_one_way_has_one_door_and_openings_never_overlap():
    from samcloud.scan_cad.walls import room_edges, settle_doors

    scan = ScanWalls([], [])
    door, niche, far = _door(0, 0, 0.8), _door(0.2, 0.5, 1.5), _door(0, 1.4, 1.5)
    settled = settle_doors(scan, [niche, door, far], 1.0)
    assert [(item.kind, item.width) for item in settled] == [("passage", 1.5), ("DOOR", 0.8), ("DOOR", 1.5)]
    assert [item.kind for item in room_edges(settled)] == ["DOOR"] * 3  # the rooms stay apart there
    measured, shown = _door(0, 0, 1.05), _door(0, 0.6, 0.98, "scan-photo-door")
    assert [item.kind for item in settle_doors(scan, [measured, shown], 1.0)] == ["DOOR", "passage"]
    left, right = settle_doors(scan, [_door(0, 0, 0.65), _door(0.9, 0.08, 1.45)], 1.0)  # measured twice in one wall
    assert left.width == 0.65 and right.center[0] - right.width / 2 == pytest.approx(0.325) and right.center[0] + right.width / 2 == pytest.approx(1.625)
    assert len(settle_doors(scan, [_door(0, 0, 0.8), _door(0.1, 0, 1.2)], 1.0)) == 1  # what is left beside it is no opening


@pytest.mark.parametrize("evidence,origin", [("two-sided", "MEASURED"), ("one-sided", "ASSUMED"), ("sheet", "ASSUMED"), ("glazing-assumed", "ASSUMED")])
def test_thickness_nobody_measured_is_marked_as_assumed(evidence, origin):
    from samcloud.bim.plan_model import BuildingPlan, PlanWall
    from samcloud.bim.scene_builder import build_scene

    plan = BuildingPlan("p", "level_1", "EG", 1.0, {"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()}, 0.0, 2.6,
                        walls=[PlanWall("W1", [(0, 0), (4, 0)], 0.2, evidence=evidence)])
    wall = next(e for e in build_scene(plan).elements.values() if type(e).__name__ == "WallElement")
    assert wall.param_origin["thickness"].name == origin


@pytest.mark.parametrize("beside,origin", [("two-sided", "ASSUMED"), ("face", "MEASURED")])
def test_wall_added_at_a_door_is_marked_as_assumed_in_scans_only(beside, origin):
    from samcloud.bim.plan_model import BuildingPlan, PlanWall
    from samcloud.bim.scene_builder import build_scene

    plan = BuildingPlan("p", "level_1", "EG", 1.0, {"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()}, 0.0, 2.6,
                        walls=[PlanWall("W1", [(0, 0), (4, 0)], 0.2, evidence="door-fill"), PlanWall("W2", [(0, 5), (7, 5)], 0.2, evidence=beside)])
    wall = min((e for e in build_scene(plan).elements.values() if type(e).__name__ == "WallElement"), key=lambda e: abs(e.params.start[1]))
    assert wall.param_origin["thickness"].name == origin


def test_files_of_the_import_are_read_in_the_plan_frame(tmp_path):
    from samcloud.scan_cad.project import reduced_frame

    plan = Frame(np.array([2688006.0, 1282425.0, 454.0]))
    assert reduced_frame(tmp_path, plan) is plan  # photo project
    _project(tmp_path, np.zeros((1, 3)), [])
    assert reduced_frame(tmp_path, plan) is plan
    path = tmp_path / "products" / "georeference.json"
    path.write_text(json.dumps({"method": "scan_translation", "crs": "EPSG:2056", "translation": [2688100, 1282510, 460]}), encoding="utf-8")
    assert reduced_frame(tmp_path, plan).origin.tolist() == [-94.0, -85.0, -6.0]
    local = Frame(np.array([-94.0, -85.0, -6.0]))
    assert reduced_frame(tmp_path, local) is local  # unknown system: the plan is measured in the reduced coordinates
def _attic():
    """Roof over y 0-8, ridge at 4, slope 0.6; stored things hide its foot at x 2-4."""
    x, y = np.meshgrid(np.arange(0.05, 10, 0.05), np.arange(0.05, 8, 0.05))
    height = 2.4 - 0.6 * np.abs(y - 4)
    ceiling = np.column_stack((x.ravel(), y.ravel(), height.ravel()))
    return ceiling[(ceiling[:, 2] >= 0.6) & ~((ceiling[:, 0] > 2) & (ceiling[:, 0] < 4) & (ceiling[:, 1] > 5.0))]


def test_attic_ends_on_a_straight_line_where_the_roof_meets_the_floor():
    from shapely.geometry import box

    from samcloud.scan_cad.eaves import find_eaves, rooms_to_eaves

    scan = _walls_of(_wall_surface(0, 0, 0, 8, (5, 4)), _wall_surface(10, 0, 10, 8, (5, 4), seed=1))
    scan.ceiling = _attic()
    eaves = find_eaves(scan, 0.0)
    assert len(eaves) == 2 and [eave.gables for eave in eaves] == [(True, True)] * 2
    jagged = box(0, 1, 10, 7.8).difference(unary_union([box(2, 5, 4, 8), box(8, 7, 11, 8)]))
    (room,) = rooms_to_eaves([jagged], eaves, [], 1.0)
    assert len(room.simplify(0.01).exterior.coords) == 5
    assert room.bounds == pytest.approx((0, 1, 10, 7.8), abs=0.1)
    scan = _walls_of(_wall_surface(0, 6.5, 10, 6.5, (5, 4)), _wall_surface(0, 1.5, 10, 1.5, (5, 4), seed=1))
    scan.ceiling = _attic()[np.abs(_attic()[:, 1] - 4) < 2.4]
    assert find_eaves(scan, 0.0) == []  # knee walls close the room


def test_narrow_slope_beside_a_dormer_is_an_eave_in_a_roof_storey_only():
    from samcloud.scan_cad.eaves import find_eaves

    roof = _attic()
    strip = roof[(roof[:, 0] < 1.9) & (roof[:, 1] > 4)]
    walls = _wall_surface(0, 0, 0, 7, (1, 4)), _wall_surface(2, 0, 2, 7, (1, 4), seed=1)
    scan = _walls_of(*walls)
    scan.ceiling = strip
    (eave,) = find_eaves(scan, 0.0)
    assert eave.gables == (True, True)
    alone = _walls_of(walls[0])
    alone.ceiling = strip
    assert find_eaves(alone, 0.0) == []  # closed on one side only
    flat = np.column_stack((np.random.default_rng(0).random((len(strip) * 4, 2)) * (8, 6) - (10, 0), np.full(len(strip) * 4, 2.4)))
    scan.ceiling = np.vstack((strip, flat))
    assert find_eaves(scan, 0.0) == []  # the underside of a stair between two walls


def test_board_outside_a_gable_is_no_wall():
    from samcloud.scan_cad.eaves import Eave, without_verge_boards
    from samcloud.scan_cad.walls import ScanFace, ScanWall

    def wall(index, x, evidence):
        return ScanFace(np.array([x, 0.0]), np.array([x, 8.0]), np.array([1.0, 0.0])), ScanWall(index, 0.0, 8.0, 0.2, True, evidence)

    items = [wall(0, 0.0, "two-sided"), wall(1, -0.5, "one-sided")]
    eave = Eave(np.pi / 2, 8.0, 5.5, 7.0, -10.0, 0.0, (True, True))
    scan = ScanWalls([face for face, _ in items], [item for _, item in items], ceiling=_attic())
    assert [item.evidence for item in without_verge_boards(scan, [eave]).walls] == ["two-sided"]
    scan.ceiling = np.vstack((scan.ceiling, scan.ceiling - (10, 0, 0)))
    assert len(without_verge_boards(scan, [eave]).walls) == 2  # a room follows: a partition


def test_what_stands_at_the_edge_of_the_floor_up_to_the_ceiling_bounds_the_room():
    from dataclasses import replace

    from samcloud.scan_cad.screens import with_screens

    xy = lambda x0, x1, y0, y1, step=0.05: np.stack(np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step)), axis=-1).reshape(-1, 2)
    room = _walls_of(_wall_surface(0, 0, 8, 0, (2, 3)), _wall_surface(0, 0, 0, 4, (2, 3)), _wall_surface(8, 0, 8, 4, (2, 3)))  # open towards y 4

    def added(y=4.0, top=2.6, code=117, ceiling=2.6, floor_to=4.0, x=(0.1, 7.9), scan=room):
        """Posts every metre and rails every 0.4 m: a glass front."""
        posts = [np.column_stack((np.full(130, at), np.full(130, y), np.linspace(0.05, top, 130))) for at in np.arange(*x, 1.0)]
        rails = [np.column_stack((np.arange(*x, 0.02), np.full(len(np.arange(*x, 0.02)), y), np.full(len(np.arange(*x, 0.02)), at))) for at in np.arange(0.15, top + 0.01, 0.4)]
        points = np.vstack(posts + rails)
        floor, over = xy(0, 8, 0, floor_to), xy(0, 8, 0, 4)
        scan = replace(scan, floor=floor, ceiling=np.column_stack((over, np.full(len(over), ceiling))), frames=np.array([(4.0, 0.0, ceiling, 100.0)]))
        return with_screens(scan, np.column_stack((points, np.full(len(points), code)))).walls[len(scan.walls):]

    (front,) = added()
    assert front.exterior and front.end - front.start == pytest.approx(7.8, abs=0.3)
    assert added(top=1.8) == []  # a row of cupboards
    assert added(floor_to=6.0) == [] and added(y=2.0) == []  # the room goes on behind it: a shelf in the middle, an open gate
    assert added(code=105) == []  # the side of a stair
    assert added(ceiling=1.5, top=1.5) == []  # boxes under a slope
    assert added(x=(3.0, 4.2)) == []  # a pillar, one cupboard
    behind = _walls_of(_wall_surface(0, 0, 8, 0, (2, 3)), _wall_surface(0, 4.6, 8, 4.6, (2, 3)))
    assert added(scan=behind) == []  # fitted cupboards before a wall
    assert with_screens(room, np.zeros((0, 4))) is room


def test_balusters_with_a_few_points_called_wall_are_no_wall():
    from dataclasses import replace

    from samcloud.scan_cad.evidence import refuted_walls

    scan = _walls_of(_wall_surface(0, 0, 3, 0, (0, 3)), _wall_surface(1, 2, 1.6, 2, (1, 2)))
    scan = replace(scan, walls=[scan.walls[0], replace(scan.walls[1], evidence="sheet")])
    face = scan.faces[scan.walls[1].face]
    places = np.array([(*(face.start + face.direction * along), z, 107.0) for along in np.arange(0, 0.6, 0.02) for z in np.arange(0.2, 1.4, 0.02)])
    few = np.column_stack((places[::31, :3], np.full(len(places[::31]), 100.0)))
    assert refuted_walls(replace(scan, frames=few, others=places)).get(1) == "railing"
    assert refuted_walls(replace(scan, frames=np.column_stack((places[:, :3], np.full(len(places), 100.0))), others=few)).get(1) != "railing"


def test_a_wall_goes_on_behind_the_shelves_that_hide_it():
    from dataclasses import replace

    from samcloud.scan_cad.screens import with_hidden_walls

    xy = lambda x0, x1, y0, y1, step=0.05: np.stack(np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step)), axis=-1).reshape(-1, 2)
    room = _walls_of(_wall_surface(0, 0, 3, 0, (2, 3)), _wall_surface(8, 0, 11, 0, (2, 3)), _wall_surface(0, 0, 0, 4, (2, 3)), _wall_surface(11, 0, 11, 4, (2, 3)))
    side = 1 if room.faces[0].facing[1] > 0 else -1  # the side of the room

    def added(shelf=(3.0, 8.0), depth=0.4, floor_from=0.0, code=117, scan=room):
        boards = [np.column_stack((np.arange(*shelf, 0.03), np.full(len(np.arange(*shelf, 0.03)), side * depth), np.full(len(np.arange(*shelf, 0.03)), at))) for at in np.arange(0.2, 2.0, 0.3)]
        points, over = np.vstack(boards), xy(0, 11, 0.45, 4) * (1, side)
        floor = xy(0, 11, floor_from, 4) * (1, side)
        found = with_hidden_walls(replace(scan, floor=floor, ceiling=np.column_stack((over, np.full(len(over), 2.6))), frames=np.zeros((0, 4))), np.column_stack((points, np.full(len(points), code))))
        return found.walls[len(scan.walls):]

    (hidden,) = added()
    assert hidden.end - hidden.start == pytest.approx(5.0, abs=0.3) and hidden.evidence == "one-sided"
    assert added(shelf=(3.0, 5.0)) == []  # nothing stands in the rest of the opening: nothing hides a wall there
    assert added(floor_from=-3.0) == []  # the floor goes on behind the shelf: a wide opening
    assert added(depth=1.5) == []  # a shelf in the room
    assert added(code=105) == []  # a flight
    beside = _walls_of(_wall_surface(0, 0, 3, 0, (2, 3)), _wall_surface(4.2, 0, 4.2, 4, (2, 3)))
    door = np.array([(x, -side * 0.3, z, 103.0) for x in np.arange(3.02, 4.2, 0.03) for z in np.linspace(0.12, 2.05, 40)])
    over = xy(0, 4.2, 0.1, 4) * (1, side)
    found = with_hidden_walls(replace(beside, floor=over, ceiling=np.column_stack((over, np.full(len(over), 2.6))), frames=door), door)
    (leaf,) = found.walls[len(beside.walls):]
    assert found.faces[leaf.face].start[1] == pytest.approx(-side * 0.3, abs=0.05)  # a closed door at the bottom of its niche
    door[:, 1] = -side * 0.02
    assert len(with_hidden_walls(replace(beside, floor=over, ceiling=np.column_stack((over, np.full(len(over), 2.6))), frames=door), door).walls) == len(beside.walls)  # in the line of the wall: the gap stays open for the door
