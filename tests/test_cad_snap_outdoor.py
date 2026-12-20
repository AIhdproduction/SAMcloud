# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""samcloud.cad_snap.outdoor: straight runs, curb / pavement snap, and the scene step of the synthetic drone project."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.cad_snap.config import settings_from_mapping
from samcloud.cad_snap.lines import lines_from_arrays
from samcloud.cad_snap.outdoor import snap_outdoor_checkpoints, straight_runs
from samcloud.drone.contracts import CurbAxis, LocalFrame, PavementPolygon

ENABLED = settings_from_mapping({"enabled": True, "types": {"curb": {"enabled": True}, "paving": {"enabled": True, "min_lines": 1}}})
FRAME = LocalFrame((2_600_000.0, 1_200_000.0, 500.0))


def _lines(segments, classes, frame_kind="lv95"):
    ends = np.asarray(segments, dtype=float)
    count = len(ends)
    return lines_from_arrays(ends, n_views=[6] * count, reproj_px=[0.3] * count, cloud_dist_m=[0.015] * count,
                             class_a=[c[0] for c in classes], class_b=[c[1] for c in classes], frame_kind=frame_kind)


def test_straight_runs_split_at_corners_and_skip_short_pieces():
    polyline = [(0.0, 0.0, 1.0), (5.03, 0.01, 1.1), (10.07, 0.0, 1.2), (10.09, 6.11, 1.3), (10.1, 6.4, 1.3)]
    runs = straight_runs(polyline, closed=False, max_angle_deg=5.0, min_length=0.8, tolerance=0.03)
    assert len(runs) == 2
    assert np.allclose(runs[0][0], (0.0, 0.0)) and np.allclose(runs[0][1], (10.07, 0.0))
    assert runs[0][2:] == (1.0, 1.2)
    ring = [(0, 0), (4.1, 0), (4.1, 3.2), (0, 3.2)]
    assert len(straight_runs(ring, closed=True, max_angle_deg=5.0, min_length=0.8, tolerance=0.03)) == 4


def _pave():
    road = Polygon([(0.0, 0.0), (40.0, 0.0), (40.0, 6.01), (0.0, 6.01)])
    walk = Polygon([(0.0, 6.13), (40.0, 6.13), (40.0, 8.53), (0.0, 8.53)])
    # road below the axis = on the right of the +x direction (road_side -1); the asphalt edge is the road-side face
    curb = CurbAxis(curb_id=7, points=np.asarray([[0.0, 6.07, 0.12], [19.91, 6.07, 0.12], [40.0, 6.07, 0.13]]), road_side=-1)
    return {"polygons": [PavementPolygon(0, "road", road), PavementPolygon(1, "sidewalk", walk)], "curbs": [curb], "lawns": []}


def test_curb_snap_moves_curb_and_both_pavement_edges(tmp_path):
    asphalt = [[[4.13, 6.01 + 0.062, 0.01], [17.71, 6.01 + 0.060, 0.01]], [[21.3, 6.01 + 0.063, 0.01], [36.9, 6.01 + 0.061, 0.01]]]
    back = [[[3.9, 6.13 + 0.061, 0.12], [36.4, 6.13 + 0.063, 0.12]]]  # the other stone edge, towards the sidewalk
    lines = _lines([np.asarray(s) + np.asarray(FRAME.origin_lv95) for s in asphalt + back], [(74, 11)] * 2 + [(74, 73)])  # LV95
    pave = _pave()
    snapped, _, _ = snap_outdoor_checkpoints(tmp_path, FRAME, pave, None, None, settings=ENABLED, lines=lines, report_dir=tmp_path)
    curb = snapped["curbs"][0].points
    assert np.allclose(curb[:, 1], 6.07 + 0.0615, atol=0.004)
    assert np.allclose(curb[:, 2], pave["curbs"][0].points[:, 2])  # heights untouched
    road, walk = (item.polygon for item in snapped["polygons"])
    assert road.is_valid and walk.is_valid
    assert road.bounds[3] == pytest.approx(6.01 + 0.0615, abs=0.004)  # road edge inside the curb band follows the curb
    assert walk.bounds[1] == pytest.approx(6.13 + 0.0615, abs=0.004)
    assert road.bounds[1] == pytest.approx(0.0) and walk.bounds[3] == pytest.approx(8.53)
    assert pave["polygons"][0].polygon.bounds[3] == pytest.approx(6.01)  # inputs untouched
    report = json.loads((tmp_path / "snap_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["curb"]["snapped"] >= 1 and report["lines"]["transform"] == "lv95 -> local"


def test_curb_wrong_class_or_disabled_or_missing_lines(tmp_path):
    asphalt = [[[4.13, 6.01 + 0.063, 0.01], [36.9, 6.01 + 0.062, 0.01]]]
    pave = _pave()
    vehicle = _lines(asphalt, [(91, 91)])
    unchanged, _, _ = snap_outdoor_checkpoints(tmp_path, FRAME, pave, None, None, settings=ENABLED, lines=vehicle)
    assert np.array_equal(unchanged["curbs"][0].points, pave["curbs"][0].points)
    assert snap_outdoor_checkpoints(tmp_path, FRAME, pave, None, None, settings=settings_from_mapping({}), lines=vehicle) is None
    same = snap_outdoor_checkpoints(tmp_path, FRAME, pave, None, None, settings=ENABLED, report_dir=tmp_path)
    assert same[0] is pave
    assert json.loads((tmp_path / "snap_report.json").read_text(encoding="utf-8"))["status"] == "no_lines"


# ------------------------------------------------------------------------------------------- scene step integration


def _scene_dxf(project):
    from assistant_outdoor_synthetic import run_scene_step

    run_scene_step(project)
    with (project / "products" / "environment" / "cache" / "scene.pkl").open("rb") as handle:
        data = pickle.load(handle)
    return data["scene"], data["dxf"]


def test_frame_kind_missing_or_cloud_file_skips_outdoor_snap(tmp_path):
    asphalt = [[[4.13, 6.01 + 0.063, 0.01], [36.9, 6.01 + 0.062, 0.01]], [[3.9, 6.13 + 0.061, 0.12], [36.4, 6.13 + 0.063, 0.12]]]
    pave = _pave()
    for kind, expected in (("", "frame_kind missing"), ("cloud_file", "not usable"), ("EPSG:4326", "not usable")):
        lines = _lines([np.asarray(item) + np.asarray(FRAME.origin_lv95) for item in asphalt], [(74, 11), (74, 73)], frame_kind=kind)
        result = snap_outdoor_checkpoints(tmp_path, FRAME, pave, None, None, settings=ENABLED, lines=lines, report_dir=tmp_path)
        assert result[0] is pave
        status = json.loads((tmp_path / "snap_report.json").read_text(encoding="utf-8"))["status"]
        assert status.startswith("frame_unknown") and expected in status
    lines = _lines([np.asarray(item) + np.asarray(FRAME.origin_lv95) for item in asphalt], [(74, 11), (74, 73)], frame_kind="EPSG:2056")
    snapped, _, _ = snap_outdoor_checkpoints(tmp_path, FRAME, pave, None, None, settings=ENABLED, lines=lines)
    assert snapped is not pave


def test_broken_building_and_fence_are_rolled_back_alone():
    from assistant_outdoor_synthetic import make_building
    from samcloud.bim.core.model import FenceElement, FenceParams
    from samcloud.cad_snap.outdoor import _rollback_broken_elements

    building = make_building()
    collapsed = np.asarray(building.params.vertices, dtype=float)
    collapsed[:, 1] = np.where(collapsed[:, 1] > 13.0, collapsed[:, 1] - 5.85, collapsed[:, 1])  # footprint folds to a sliver
    broken_building = building.model_copy(update={"params": building.params.model_copy(update={"vertices": [tuple(p) for p in collapsed]})})
    fence = FenceElement(id="fence-1", name="Zaun", params=FenceParams(axis=[(0.0, 0.0, 1.2), (5.1, 0.0, 1.2), (5.1, 3.3, 1.2)], height=1.2))
    crossing = fence.model_copy(update={"params": fence.params.model_copy(update={"axis": [(0.0, 0.0, 1.2), (5.1, 0.0, 1.2), (-0.3, -0.2, 1.2)]})})
    other = FenceElement(id="fence-2", name="Zaun", params=FenceParams(axis=[(10.0, 0.0, 1.2), (15.0, 0.0, 1.2)], height=1.2))
    other_moved = other.model_copy(update={"params": other.params.model_copy(update={"axis": [(10.0, 0.05, 1.2), (15.0, 0.05, 1.2)]})})
    buildings, site = {"elements": [building]}, {"elements": [fence, other]}
    (_, new_buildings, new_site), rolled = _rollback_broken_elements(buildings, site, (None, {"elements": [broken_building]}, {"elements": [crossing, other_moved]}))
    assert new_buildings["elements"][0] is building
    assert new_site["elements"][0] is fence and new_site["elements"][1] is other_moved  # the healthy fence keeps its snap
    assert rolled == {"building_outline:building-1:", "fence:fence-1:"}


# ------------------------------------------------------------------------------------------- scene step integration


def _scene_dxf(project):
    from assistant_outdoor_synthetic import run_scene_step

    run_scene_step(project)
    with (project / "products" / "environment" / "cache" / "scene.pkl").open("rb") as handle:
        data = pickle.load(handle)
    return data["scene"], data["dxf"]


def test_scene_step_building_follows_facade_not_eave(tmp_path, monkeypatch):
    from assistant_outdoor_synthetic import BUILDING, BUILDING_EAVE, FAKE_ORIGIN, make_outdoor_project, terrain_z

    overlay = tmp_path / "overlay.yml"
    overlay.write_text("cad_snap:\n  enabled: false\n", encoding="utf-8")  # on by default: the baseline switches it off
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    project = make_outdoor_project(tmp_path)
    base_scene, base_dxf = _scene_dxf(project)
    assert not (project / "products" / "environment" / "snap_report.json").exists()  # disabled: nothing written

    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY")
    _, missing_dxf = _scene_dxf(project)  # shipped default (enabled), but no lines file (older project): identical output
    assert missing_dxf.layers == base_dxf.layers
    report = json.loads((project / "products" / "environment" / "snap_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "no_lines"
    overlay.write_text("cad_snap:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))

    x0, y0, x1, y1 = BUILDING
    g = float(terrain_z(x0, y0)) - 0.05
    eave = [[x0 + 0.71, y0 - 0.113, g + BUILDING_EAVE - 0.02], [x1 - 0.63, y0 - 0.109, g + BUILDING_EAVE - 0.01]]  # gutter edge
    base = [[x0 + 0.93, y0 - 0.072, g + 0.41], [x1 - 0.87, y0 - 0.070, g + 0.43]]  # facade foot
    corner = [[x0 - 0.002, y0 - 0.071, g + 0.6], [x0 - 0.003, y0 - 0.072, g + 4.1]]  # facade corner
    ends = np.asarray([eave, base, corner]) + np.asarray(FAKE_ORIGIN)
    (project / "lines3d").mkdir()
    np.savez(project / "lines3d" / "lines3d.npz", endpoints=ends, n_views=np.asarray([5, 5, 4]), reproj_px=np.asarray([0.4, 0.5, 0.6]),
             cloud_dist_m=np.asarray([0.02, 0.01, 0.01]), class_a=np.asarray([6, 6, 6]), class_b=np.asarray([-1, 2, 2]),
             class_share_b=np.asarray([0.0, 0.3, 0.2]))
    (project / "lines3d" / "lines3d.json").write_text(json.dumps({"frame_kind": "lv95", "class_id_space": "las_code"}), encoding="utf-8")
    _, default_dxf = _scene_dxf(project)  # building type is off by default
    assert default_dxf.layers["S-BLDG"] == base_dxf.layers["S-BLDG"]
    report = json.loads((project / "products" / "environment" / "snap_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["building_outline"]["reasons"] == {"type_disabled": report["summary"]["building_outline"]["elements"]}

    overlay.write_text("cad_snap:\n  enabled: true\n  types:\n    building_outline:\n      enabled: true\n", encoding="utf-8")
    scene, dxf = _scene_dxf(project)
    building = next(item for item in scene.elements.values() if type(item).__name__ == "BuildingElement")
    vertices = np.asarray(building.params.vertices)
    assert vertices[:, 1].min() == pytest.approx(y0 - 0.071, abs=0.004)  # the facade lines, not the eave line (-0.11)
    assert vertices[:, 1].max() == pytest.approx(y1)  # the north side has no line
    base_vertices = np.asarray(next(i for i in base_scene.elements.values() if type(i).__name__ == "BuildingElement").params.vertices)
    assert np.allclose(np.sort(vertices[:, 2]), np.sort(base_vertices[:, 2]))
    outline = next(entity for entity in dxf.layers["S-BLDG"] if entity.get("closed"))
    assert min(point[1] for point in outline["points"]) - FAKE_ORIGIN[1] == pytest.approx(y0 - 0.071, abs=0.004)
    report = json.loads((project / "products" / "environment" / "snap_report.json").read_text(encoding="utf-8"))
    snapped = [item for item in report["elements"] if item["snapped"]]
    assert len(snapped) == 1 and snapped[0]["type"] == "building_outline" and len(snapped[0]["matched_lines"]) == 2



def test_one_broken_polygon_does_not_cancel_the_other_snaps(tmp_path):
    """A pavement sliver that a snap would invert only drops the bands at that sliver; the curb elsewhere stays snapped."""
    pave = _pave()
    sliver = Polygon([(30.0, 8.53), (39.0, 8.53), (39.0, 8.56), (30.0, 8.56)])  # 3 cm wide strip on the sidewalk edge
    pave["polygons"].append(PavementPolygon(2, "sidewalk", sliver))
    lines = _lines([np.asarray(item) + np.asarray(FRAME.origin_lv95) for item in (
        [[4.13, 6.01 + 0.062, 0.01], [17.71, 6.01 + 0.060, 0.01]], [[21.3, 6.01 + 0.063, 0.01], [36.9, 6.01 + 0.061, 0.01]],
        [[3.9, 6.13 + 0.061, 0.12], [36.4, 6.13 + 0.063, 0.12]],
        [[30.4, 8.56 - 0.071, 0.0], [38.6, 8.56 - 0.069, 0.0]], [[30.6, 8.56 - 0.070, 0.0], [38.4, 8.56 - 0.072, 0.0]],  # pulls the strip's top edge below its bottom
    )], [(74, 11), (74, 11), (74, 73), (73, 3), (73, 3)])
    snapped, _, _ = snap_outdoor_checkpoints(tmp_path, FRAME, pave, None, None, settings=ENABLED, lines=lines, report_dir=tmp_path)
    assert all(item.polygon.is_valid for item in snapped["polygons"])
    assert snapped["polygons"][2].polygon.equals(sliver)
    assert np.allclose(snapped["curbs"][0].points[:, 1], 6.07 + 0.0615, atol=0.004)  # the curb keeps its snap
    report = json.loads((tmp_path / "snap_report.json").read_text(encoding="utf-8"))
    assert "topology_fallback" not in report["status"]
    assert any(item["reason"] == "topology_rejected" for item in report["elements"])
