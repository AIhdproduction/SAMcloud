# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Processing boundary of unreferenced (LOCAL) models: 10 m camera hull from the sparse model (360 outdoor)."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, box

from samcloud.drone import perimeter
from samcloud.drone.contracts import LocalFrame, PointSet, load_drone_config
from samcloud.drone.perimeter import camera_hull_boundary, processing_boundary, write_perimeter_geojson

pycolmap = pytest.importorskip("pycolmap")

LOCAL = LocalFrame((0.0, 0.0, 0.0), epsg=None, vertical_datum="LOCAL")


def _sparse_model(project: Path, centres: np.ndarray, name: str = "0_gravity") -> None:
    """Binary COLMAP model whose cameras (identity rotation) sit at ``centres``; ``final_model.txt`` points to it."""
    text = project / "txt_model"
    text.mkdir(parents=True)
    (text / "cameras.txt").write_text("1 SIMPLE_PINHOLE 100 100 100 50 50\n")
    rows = [f"{i + 1} 1 0 0 0 {-c[0]} {-c[1]} {-c[2]} 1 i{i}.jpg\n\n" for i, c in enumerate(centres)]
    (text / "images.txt").write_text("".join(rows))
    (text / "points3D.txt").write_text("1 1 1 1 1 2 3 0.5\n")
    model = project / "products" / "sparse" / name
    model.mkdir(parents=True)
    pycolmap.Reconstruction(str(text)).write_binary(str(model))
    (project / "products" / "sparse" / "final_model.txt").write_text(name + "\n", encoding="utf-8")


def _scale(project: Path, setting: str = "cloud_units: metric") -> None:
    """Project setting that makes the cloud scale known (``settings.scale``)."""
    (project / "project.samcloud.yml").write_text(f"settings:\n  scale:\n    {setting}\n  classification:\n    class_set: outdoor\n",
                                                   encoding="utf-8")


def _track(n: int = 20) -> np.ndarray:
    """A 20 m long walk along x, 1 m camera height."""
    return np.column_stack([np.linspace(0, 20, n), np.zeros(n), np.full(n, 1.0)])


def test_local_camera_hull_is_the_track_buffered_by_ten_metres(tmp_path: Path) -> None:
    _sparse_model(tmp_path, _track())
    _scale(tmp_path)
    poly, info = processing_boundary(tmp_path, LOCAL, load_drone_config())
    assert info["mode"] == "camera_hull" and info["cameras"] == 20 and "status" not in info
    assert abs(poly.area - (20 * 20 + np.pi * 100)) < 1.0                   # 20 m stadium of radius 10 m
    assert poly.contains(Point(-9.5, 0)) and poly.contains(Point(29.5, 0)) and poly.contains(Point(10, 9.5))
    assert not poly.contains(Point(-10.5, 0)) and not poly.contains(Point(10, 10.5))
    assert poly.hausdorff_distance(camera_hull_boundary(tmp_path, LOCAL, 10.0)) < 1e-9


def test_local_hull_follows_the_unit_scale(tmp_path: Path) -> None:
    _sparse_model(tmp_path, _track() * 2.0)                                  # the cloud unit is half a metre
    _scale(tmp_path, "units_per_metre: 2")
    frame = LocalFrame((0.0, 0.0, 0.0), epsg=None, vertical_datum="LOCAL", units_per_metre=2.0)
    poly, _ = processing_boundary(tmp_path, frame, load_drone_config())
    assert poly.bounds[2] == pytest.approx(30.0, abs=1e-6)                   # 40 units / 2 = 20 m, + 10 m buffer


def test_unknown_scale_switches_the_cut_off(tmp_path: Path) -> None:
    _sparse_model(tmp_path, _track())                                        # cameras, but no scale evidence or setting
    poly, info = processing_boundary(tmp_path, LOCAL, load_drone_config())
    assert poly is None and info["status"] == "skipped" and info["scale"] == "unknown" and "arbitrary" in info["reason"]
    _scale(tmp_path, "cloud_units: unscaled")                                # an explicit "unscaled" stays unknown
    assert processing_boundary(tmp_path, LOCAL, load_drone_config())[0] is None
    _scale(tmp_path)
    poly, info = processing_boundary(tmp_path, LOCAL, load_drone_config())
    assert poly is not None and info["scale_source"] == "project_setting"


def test_local_without_cameras_or_with_map_perimeter_stays_unclipped(tmp_path: Path) -> None:
    _scale(tmp_path)
    poly, info = processing_boundary(tmp_path, LOCAL, load_drone_config())
    assert poly is None and info["status"] == "skipped" and "georeference" in info["reason"]
    cfg = load_drone_config()
    cfg["boundary"]["mode"] = "perimeter"
    assert processing_boundary(tmp_path, LOCAL, cfg)[0] is None
    cfg["boundary"]["mode"] = "none"
    assert processing_boundary(tmp_path, LOCAL, cfg)[0] is None


def test_local_boundary_geojson_is_marked_local_and_never_an_lv95_clip(tmp_path: Path) -> None:
    project = tmp_path / "p"
    (project / "products" / "environment").mkdir(parents=True)
    (project / "project.samcloud.yml").write_text("settings:\n  classification:\n    class_set: outdoor\n", encoding="utf-8")
    target = project / perimeter.BOUNDARY_GEOJSON
    write_perimeter_geojson(box(0, 0, 10, 10), LOCAL, target)
    assert json.loads(target.read_text())["crs"]["properties"]["name"] == "LOCAL"
    assert perimeter.load_boundary_lv95(project) is None and perimeter.clip_polygon_lv95(project, {}) is None
    write_perimeter_geojson(box(0, 0, 10, 10), LocalFrame((2_680_000.0, 1_215_000.0, 450.0)), target)
    assert json.loads(target.read_text())["crs"]["properties"]["name"] == "EPSG:2056"
    assert perimeter.load_boundary_lv95(project).bounds[0] == pytest.approx(2_680_000.0)


def test_environment_load_step_clips_a_local_cloud_to_the_camera_hull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.drone import io, run_environment as env

    project = tmp_path / "local"
    _sparse_model(project, _track())
    _scale(project)
    rng = np.random.default_rng(1)
    xyz = np.column_stack([rng.uniform(-40, 60, 20_000), rng.uniform(-30, 30, 20_000), rng.uniform(0, 1, 20_000)])
    ps = PointSet(xyz.copy(), np.full(len(xyz), 2, np.uint16))
    monkeypatch.setattr(io, "load_environment_pointset", lambda *_a, **_k: (ps, LOCAL))
    out, cache = project / "out", project / "out" / "cache"
    cache.mkdir(parents=True)
    info = env._step_load(project, out, load_drone_config(), cache)
    boundary = info["boundary"]
    assert boundary["points_before"] == 20_000 and boundary["points_after"] == info["points"] < 20_000
    with (cache / "load.pkl").open("rb") as handle:
        kept, frame = pickle.load(handle)
    assert frame.epsg is None and len(kept) == info["points"]
    hull = camera_hull_boundary(project, LOCAL, 10.0)
    assert hull.buffer(1e-6).contains(Point(*kept.xyz[0, :2])) and not (np.abs(kept.xyz[:, 1]) > 10 + 1e-6).any()
    assert json.loads((out / "boundary.geojson").read_text())["crs"]["properties"]["name"] == "LOCAL"


# ---------------------------------------------------------------------------------------------
# the products the user sees: viewer copy, LAS export, share export
# ---------------------------------------------------------------------------------------------

def _local_project(tmp_path: Path, units: float = 1.0):
    """Unreferenced outdoor project: classified PLY in cloud units, boundary.geojson of the 10 m camera hull."""
    from samcloud.engine.ply_io import write_classified_ply

    project = tmp_path / "proj"
    products = project / "products"
    (products / "classified").mkdir(parents=True)
    (project / "project.samcloud.yml").write_text(
        f"settings:\n  scale:\n    units_per_metre: {units}\n  classification:\n    class_set: outdoor\n", encoding="utf-8")
    rng = np.random.default_rng(2)
    xyz = (np.column_stack([rng.uniform(-40, 60, 3000), rng.uniform(-30, 30, 3000), rng.uniform(0, 2, 3000)]) * units).astype(np.float32)
    write_classified_ply(products / "classified" / "classified.ply", xyz, np.full((3000, 3), 100, np.uint8),
                         np.full(3000, 2, np.uint8))
    frame = LocalFrame((0.0, 0.0, 0.0), epsg=None, vertical_datum="LOCAL", units_per_metre=units)
    poly = camera_hull_boundary_from(_track(), 10.0)
    (project / perimeter.BOUNDARY_GEOJSON).parent.mkdir(parents=True)
    write_perimeter_geojson(poly, frame, project / perimeter.BOUNDARY_GEOJSON)
    return project, xyz.astype(np.float64) / units, poly


def camera_hull_boundary_from(centres: np.ndarray, buffer_m: float):
    from shapely.geometry import MultiPoint

    return MultiPoint(centres[:, :2]).convex_hull.buffer(buffer_m)


@pytest.mark.parametrize("units", [1.0, 2.0])
def test_viewer_copy_of_a_local_project_is_clipped_to_the_hull(tmp_path: Path, units: float) -> None:
    from samcloud.drone.export import CLIPPED_PLY_NAME, ensure_clipped_classified_ply
    from samcloud.engine.ply_io import read_vertex_array

    project, metres, poly = _local_project(tmp_path, units)
    source = project / "products" / "classified" / "classified.ply"
    before = source.read_bytes()
    target = ensure_clipped_classified_ply(project)
    assert target is not None and target.name == CLIPPED_PLY_NAME
    kept = read_vertex_array(target)
    truth = np.array([poly.contains(Point(x, y)) for x, y in metres[:, :2]])
    assert len(kept) == int(truth.sum()) and 0 < len(kept) < 3000
    assert source.read_bytes() == before                                     # the raw cloud stays untouched
    assert ensure_clipped_classified_ply(project) == target                  # second call: cached copy


def test_local_clip_follows_the_switch_and_indoor(tmp_path: Path) -> None:
    from samcloud.drone.export import ensure_clipped_classified_ply

    project, _, _ = _local_project(tmp_path)
    assert perimeter.cloud_clip_filter(project, {"environment": {"clip_point_cloud": False}}) is None
    assert ensure_clipped_classified_ply(project, {"environment": {"clip_point_cloud": False}}) is None
    (project / "project.samcloud.yml").write_text("settings:\n  classification:\n    class_set: indoor\n", encoding="utf-8")
    assert perimeter.cloud_clip_filter(project) is None and perimeter.clip_polygon_local(project) is None


def test_las_export_of_a_local_project_is_clipped_in_cloud_units(tmp_path: Path) -> None:
    import laspy

    from samcloud.engine.export_las import _load_clip_geojson, export_las

    classes = Path(__file__).resolve().parents[1] / "config" / "classes.json"
    project, metres, poly = _local_project(tmp_path, 2.0)
    clip = _load_clip_geojson(project / perimeter.BOUNDARY_GEOJSON)
    out = tmp_path / "local.las"
    written = export_las(project / "products" / "classified" / "classified.ply", out, classes, 700, "LOCAL", "LOCAL",
                         "outdoor", clip_polygon_lv95=clip)
    truth = np.array([poly.contains(Point(x, y)) for x, y in metres[:, :2]])
    assert written == int(truth.sum()) == len(laspy.read(out).points) and 0 < written < 3000


def test_share_export_clips_a_local_project(tmp_path: Path) -> None:
    from samcloud.share.export import _clip_to_boundary

    project, metres, poly = _local_project(tmp_path)
    cloud = PointSet(metres.copy(), np.full(len(metres), 2, np.uint16))
    clipped = _clip_to_boundary(project, cloud)
    truth = np.array([poly.contains(Point(x, y)) for x, y in metres[:, :2]])
    assert len(clipped) == int(truth.sum()) < len(cloud)


def test_app_export_command_gets_the_local_clip(tmp_path: Path) -> None:
    project, _, _ = _local_project(tmp_path)
    assert perimeter.clip_polygon_local(project) is not None
    assert perimeter.clip_polygon_lv95(project) is None                      # never an LV95 clip
