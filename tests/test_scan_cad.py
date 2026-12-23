# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scan projects: storeys by area, names from stations or terrain, storey clouds, two zones, measured walls, scan profile."""

import json
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pytest

from samcloud.core.configuration import CONFIG_OVERLAY_ENV
from samcloud.dxf.las_source import Frame
from samcloud.dxf.state import DxfProjectState, resolve_frame_origin, save_state
from samcloud.scan_cad.levels import complete_levels, detect_scan_levels, storey_token, wall_yaw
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


def test_outdated_storey_cloud_is_refused(tmp_path):
    source, _ = _split_project(tmp_path)
    assert storey_cloud(tmp_path, "level_1").is_file()
    assert storey_cloud(tmp_path, None) is None
    with source.open("ab") as file:
        file.write(b"x")
    with pytest.raises(RuntimeError, match="outdated"):
        storey_cloud(tmp_path, "level_1")


def test_photo_projects_never_see_the_scan_profile(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv(CONFIG_OVERLAY_ENV, "")
    assert not activate_scan_profile(tmp_path) and os.environ[CONFIG_OVERLAY_ENV] == ""
    assert storey_cloud(tmp_path, "level_1") is None


def test_scan_profile_reaches_the_structure_detectors(scan_profile):
    from samcloud.ortho.vector.structure.common import load_structure_settings

    assert load_structure_settings().column_max_section_m == 1.2


def test_scan_profile_loads_and_allows_thick_walls(scan_profile):
    from samcloud.dxf.config import load_dxf_config
    from samcloud.ortho.config import load_ortho_config
    from samcloud.ortho.plan import load_clean_plan_settings

    assert load_dxf_config().levels.min_floor_area_m2 > 0
    assert load_clean_plan_settings().walls.max_thickness_m == pytest.approx(0.9)
    assert load_clean_plan_settings().indoor_vertical.lowest_ceiling_m == pytest.approx(2.0)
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
    set_map_reference(known, tmp_path, frame)
    assert known.settings.crs.epsg == 2056 and known.settings.origin_offset == (2665010.0, 1207020.0, 400.0)
    assert known.derived["samcloud_map_axis"] == [0.8, 0.6]
