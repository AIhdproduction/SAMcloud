# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The origin an import subtracted comes back in every exported file, also for scans in an unknown local system."""

import json
import logging
import pickle
from pathlib import Path
from types import SimpleNamespace

import ezdxf
import laspy
import numpy as np
import pytest

from samcloud.pointcloud.georeference import enu_to_target, local_scan_origin, scan_georeference

ORIGIN = np.array([1200., 340., 20.])
LOCAL = np.array([[0., 0., 0.], [4., 1., .5], [2., 3., 1.25]])
LV95 = np.array([2_665_910., 1_207_310., 450.])


def _project(folder: Path, crs="LOCAL", origin=ORIGIN) -> Path:
    products = folder / "products"
    products.mkdir(parents=True)
    (products / "georeference.json").write_text(json.dumps(scan_georeference(origin, crs, 3)), encoding="utf-8")
    return folder


def test_unknown_coordinates_are_added_back_but_never_transformed(tmp_path):
    georeference = scan_georeference(ORIGIN, "LOCAL", 3)
    assert georeference["coordinate_system"] == "local, unknown coordinate system"
    np.testing.assert_array_equal(enu_to_target(LOCAL, georeference, "LOCAL"), LOCAL + ORIGIN)
    with pytest.raises(ValueError, match="unknown coordinate system"):
        enu_to_target(LOCAL, georeference, "EPSG:2056")
    np.testing.assert_array_equal(local_scan_origin(_project(tmp_path / "local")), ORIGIN)
    assert local_scan_origin(_project(tmp_path / "lv95", "EPSG:2056", LV95)) is None
    assert local_scan_origin(tmp_path / "none") is None


def test_las_holds_the_scan_coordinates_and_is_read_back_on_the_cloud_axes(tmp_path):
    from samcloud.classification.custom import project_classes_path
    from samcloud.dxf.las_source import iter_source_chunks, read_las_header_origin, read_las_info
    from samcloud.engine.export_las import export_las
    from test_run_environment import _write_ply

    for crs, shift in (("LOCAL", ORIGIN), ("EPSG:2056", 0)):
        project = _project(tmp_path / crs.replace(":", ""), crs)
        cloud = project / "products" / "classified" / "classified.ply"
        cloud.parent.mkdir()
        _write_ply(cloud, LOCAL, np.ones(3), np.tile([0, 0, 1], (3, 1)))
        las = cloud.with_suffix(".las")
        export_las(cloud, las, project_classes_path(project), 2, "LOCAL", "LOCAL", "outdoor",
                   project / "products" / "georeference.json")
        written = laspy.read(las)
        np.testing.assert_allclose(written.xyz, LOCAL + shift, atol=1e-3)
        assert written.header.parse_crs() is None
        chunks = list(iter_source_chunks(las, 2))
        np.testing.assert_allclose(np.concatenate([np.column_stack((c.x, c.y, c.z)) for c in chunks]), LOCAL, atol=1e-3)
        np.testing.assert_allclose(read_las_info(las).bounds_max, LOCAL.max(axis=0), atol=1e-3)
        np.testing.assert_array_equal(read_las_header_origin(las), [0, 0, 0])
    with pytest.raises(ValueError, match="unknown coordinate system"):
        export_las(tmp_path / "LOCAL/products/classified/classified.ply", tmp_path / "wrong.las",
                   project_classes_path(tmp_path / "LOCAL"), 2, "LOCAL", "EPSG:2056", "outdoor",
                   tmp_path / "LOCAL/products/georeference.json")
    # without a georeference (photo project) nothing changes
    export_las(tmp_path / "LOCAL/products/classified/classified.ply", tmp_path / "photo.las",
               project_classes_path(tmp_path / "LOCAL"), 2, "LOCAL", "LOCAL", "outdoor", tmp_path / "missing.json")
    np.testing.assert_allclose(laspy.read(tmp_path / "photo.las").xyz, LOCAL, atol=1e-3)


@pytest.mark.parametrize("coordinates", ["local", "original"])
def test_indoor_dxf_in_original_coordinates(tmp_path, monkeypatch, coordinates):
    from samcloud.dxf import jobs
    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.writer import export_plan
    from test_dxf_language import _indoor_result, _patch_export_inputs

    def positions(path):
        return np.array([tuple(text.dxf.insert) for text in ezdxf.readfile(path).modelspace().query("TEXT")])

    project, result = _project(tmp_path / "Scan"), _indoor_result()
    _patch_export_inputs(monkeypatch, result, project)
    jobs.load_state(project).view["coordinates"] = coordinates
    jobs.run_export(project, project / "cloud.las", "lvl_eg", lambda *_: None, CancelToken(), logging.getLogger("test"),
                    mode="indoor")
    plain = positions(export_plan(result, tmp_path / "plain", coordinates=coordinates))
    exported, = (project / "products" / "dxf" / "export").glob("*.dxf")
    np.testing.assert_allclose(positions(exported), plain + (ORIGIN if coordinates == "original" else 0), atol=1e-6)


def test_indoor_ifc_frame_and_viewer_overlay(tmp_path):
    import ifcopenshell

    from samcloud.app.ifc_overlay import ifc_to_cloud_matrix, read_ifc_frame
    from samcloud.bim.export import export_level
    from samcloud.bim.plan_model import save_plan_model
    from test_bim_scene_builder import make_plan

    paths = {}
    for project in (_project(tmp_path / "scan"), tmp_path / "photo"):
        save_plan_model(make_plan(), project / "products" / "dxf" / "level_1" / "ortho")
        paths[project.name] = export_level(project, "level_1").ifc_path
    scan, photo = (np.array(read_ifc_frame(paths[name])["samcloud_frame"]["origin"]) for name in ("scan", "photo"))
    np.testing.assert_allclose(scan, photo + ORIGIN)
    model = ifcopenshell.open(str(paths["scan"]))
    assert not model.by_type("IfcMapConversion") and not model.by_type("IfcProjectedCRS")
    # the viewer shows the reduced cloud
    np.testing.assert_allclose(ifc_to_cloud_matrix(tmp_path / "scan", paths["scan"])[0],
                               ifc_to_cloud_matrix(tmp_path / "photo", paths["photo"])[0], atol=1e-9)


def test_outdoor_chain_in_local_coordinates(tmp_path):
    import ifcopenshell
    import rasterio

    from samcloud.app.ifc_overlay import ifc_to_cloud_matrix
    from samcloud.assistant.domains.outdoor_qa import frame_of
    from samcloud.assistant.dossier.adapters import OutdoorAdapter
    from samcloud.drone.qa_cad import _ifc_to_lv95
    from samcloud.drone.run_environment import run_environment
    from test_run_environment import _fast_config, _write_ply

    project = _project(tmp_path / "scan")
    x, y = np.meshgrid(np.arange(0, 8, .1), np.arange(0, 6, .1))
    xyz = np.column_stack((x.ravel(), y.ravel(), .05 * x.ravel()))
    cloud = project / "products" / "classified" / "classified.ply"
    cloud.parent.mkdir()
    _write_ply(cloud, xyz, np.ones(len(xyz)), np.tile([0, 0, 1], (len(xyz), 1)))
    result = run_environment(project, config=_fast_config())
    assert all(step["status"] == "done" for step in result["steps"].values()), result["steps"]
    info, out = result["steps"]["load"]["outputs"], Path(result["out_dir"])
    assert info["coordinates"] == "LOCAL" and info["origin"] == ORIGIN.tolist() and info["units_per_metre"] == 1
    with (out / "cache" / "load.pkl").open("rb") as handle:
        points, frame = pickle.load(handle)
    np.testing.assert_allclose(points.xyz, xyz, atol=1e-6)
    las = laspy.read(out / "classified.laz")
    assert las.header.parse_crs() is None
    np.testing.assert_allclose(las.header.mins, ORIGIN, atol=.01)
    with rasterio.open(out / "dtm.tif") as raster:
        assert raster.crs is None and abs(raster.bounds.left - ORIGIN[0]) < 1 and abs(raster.bounds.bottom - ORIGIN[1]) < 1
    drawing = ezdxf.readfile(next((project / "products" / "dxf" / "export").glob("*_clean.dxf")))
    corners = np.array([p for face in drawing.modelspace().query("3DFACE") for p in face.wcs_vertices()])
    assert np.abs(corners.min(axis=0) - ORIGIN).max() < 1
    ifc = project / "products" / "bim" / "site" / "scan_site.ifc"
    model = ifcopenshell.open(str(ifc))
    assert not model.by_type("IfcMapConversion")
    np.testing.assert_allclose(_ifc_to_lv95(model, LOCAL), LOCAL + ORIGIN)  # as drawn in the DXF
    np.testing.assert_allclose(ifc_to_cloud_matrix(project, ifc)[0], np.eye(4), atol=1e-9)
    with (out / "cache" / "scene.pkl").open("rb") as handle:
        scene = pickle.load(handle)["scene"]
    np.testing.assert_allclose(frame_of(scene).to_lv95(LOCAL), LOCAL + ORIGIN)
    adapter = SimpleNamespace(project=project, model=scene, offset=np.array(scene.settings.origin_offset))
    np.testing.assert_allclose(OutdoorAdapter.dxf_to_domain(adapter, (LOCAL + ORIGIN)[:, :2]), LOCAL[:, :2])
    adapter.project = tmp_path / "photos"  # a photo project with a local system (AprilTag) is drawn in that system
    np.testing.assert_array_equal(OutdoorAdapter.dxf_to_domain(adapter, LOCAL[:, :2]), LOCAL[:, :2])
    rules = {row["rule"]: row for row in json.loads((out / "qa_cad_report.json").read_text(encoding="utf-8"))}
    assert rules["exports"]["ok"] and rules["11_georeferencing"]["ok"]


def test_boundary_and_photos_stay_on_the_cloud_axes(tmp_path, monkeypatch):
    from shapely.geometry import box

    from samcloud.assistant import photos
    from samcloud.drone.frames import project_georeference, enu_to_lv95, unreferenced_frame
    from samcloud.drone.perimeter import BOUNDARY_GEOJSON, load_boundary_local, write_perimeter_geojson

    project = _project(tmp_path / "scan")
    path = project / BOUNDARY_GEOJSON
    path.parent.mkdir(parents=True, exist_ok=True)
    write_perimeter_geojson(box(0, 0, 4, 3), unreferenced_frame(project), path)
    assert load_boundary_local(project).bounds == (0, 0, 4, 3)
    seen = []
    monkeypatch.setattr(photos, "_model", lambda _: object())
    monkeypatch.setattr(photos, "_photos", lambda model, points, **_: seen.append(points) or {})
    photos.site_element_photos(project, (LOCAL + ORIGIN)[:, :2].tolist(), (20., 21.))
    assert np.abs(seen[0]).max() <= 4
    with pytest.raises(ValueError, match="unknown coordinate system"):
        enu_to_lv95(LOCAL, project_georeference(project))


def test_scan_translation_is_not_an_ecef_transform(tmp_path, monkeypatch):
    from samcloud.drone import checkpoints
    from samcloud.tools.class_audit.cameras import frame_transform

    views = [SimpleNamespace(center=np.array(c, float)) for c in ((0, 0, 1), (3, 2, 1))]
    project = _project(tmp_path / "lv95", "EPSG:2056", LV95)
    path = project / "products" / "georeference.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "height_offset_m": .5}), encoding="utf-8")
    survey = enu_to_target(LOCAL, json.loads(path.read_text(encoding="utf-8")), "EPSG:2056")
    transform, description = frame_transform(survey, views, project)
    np.testing.assert_allclose(transform(survey), LOCAL, atol=1e-6)
    assert description == "scan origin subtracted"

    (project / "points.csv").write_text("name,x,y,z\n", encoding="utf-8")
    seen = {}

    def measure(reconstruction, survey_points, images, *, to_model, from_model, **_):
        seen.update(model=to_model(survey), back=from_model(LOCAL))
        return {}

    monkeypatch.setattr("samcloud.core.sparse_model.resolve_sparse_model", lambda _: tmp_path)
    monkeypatch.setattr("pycolmap.Reconstruction", lambda _: SimpleNamespace(reg_image_ids=lambda: []))
    monkeypatch.setattr("samcloud.control_points.repository.read_control_points",
                        lambda _: __import__("pandas").DataFrame(columns=["name", "x", "y", "z"]))
    monkeypatch.setattr(checkpoints, "_project_settings", lambda _: (None, tmp_path))
    monkeypatch.setattr(checkpoints, "_image_map", lambda *_: {})
    monkeypatch.setattr(checkpoints, "evaluate_checkpoints_model", measure)
    monkeypatch.setattr(checkpoints, "render_markdown", lambda *_: "")
    checkpoints.evaluate_checkpoints(project, project / "points.csv")
    np.testing.assert_allclose(seen["model"], LOCAL, atol=1e-6)
    np.testing.assert_allclose(seen["back"], survey, atol=1e-6)
    with pytest.raises(ValueError, match="need a scan in LV95"):
        checkpoints.evaluate_checkpoints(_project(tmp_path / "local"), project / "points.csv")
