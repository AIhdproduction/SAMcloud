# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Facade-following building footprints (line arrangement + graph cut)."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.buildings.facade_footprint import facade_arrangement_footprint, facade_lines, footprint_settings
from samcloud.buildings.partition import partition_from_raster
from samcloud.buildings.reconstruct import reconstruct_building
from samcloud.drone.contracts import BUILDING, ROOF_FLAT, PointSet, RoofPlane, load_drone_config

L_SHAPE = Polygon([(0.03, 0.02), (14.04, 0.02), (14.04, 6.03), (6.02, 6.03), (6.02, 12.01), (0.03, 12.01)])


def _ground(x, y=None):
    if y is None:
        return np.zeros(len(np.atleast_2d(np.asarray(x, dtype=float))))
    return 0.0


def _wall_points(footprint: Polygon, top: float, rng, *, z_low: float = 0.6, skip: set[int] | None = None):
    coordinates = list(footprint.exterior.coords)
    if not footprint.exterior.is_ccw:
        coordinates = coordinates[::-1]
    points, normals = [], []
    for index, (start, end) in enumerate(zip(coordinates[:-1], coordinates[1:], strict=False)):
        if skip and index in skip:
            continue
        start, end = np.asarray(start), np.asarray(end)
        length = float(np.linalg.norm(end - start))
        t = rng.uniform(0.02, 0.98, max(40, int(length * 60)))
        z = rng.uniform(z_low, top - 0.1, len(t))
        xy = start + t[:, None] * (end - start)
        edge = (end - start) / length
        normal = np.array((edge[1], -edge[0], 0.0))
        xy = xy + rng.normal(0.0, 0.015, xy.shape)
        points.append(np.c_[xy, z])
        normals.append(np.tile(normal, (len(t), 1)) + rng.normal(0.0, 0.03, (len(t), 3)))
    return np.vstack(points), np.vstack(normals)


def _roof_points(footprint: Polygon, height: float, overhang: float, rng, spacing: float = 0.1):
    roof = footprint.buffer(overhang, join_style=2)
    minx, miny, maxx, maxy = roof.bounds
    x, y = np.meshgrid(np.arange(minx, maxx, spacing), np.arange(miny, maxy, spacing))
    xy = np.c_[x.ravel(), y.ravel()]
    from shapely import points as shapely_points

    xy = xy[np.asarray(roof.covers(shapely_points(xy)), dtype=bool)]
    z = np.full(len(xy), height) + rng.normal(0.0, 0.01, len(xy))
    normals = np.tile((0.0, 0.0, 1.0), (len(xy), 1))
    return np.c_[xy, z], normals


def _building(footprint: Polygon, *, overhang: float = 0.6, skip: set[int] | None = None, seed: int = 3):
    rng = np.random.default_rng(seed)
    wall_xyz, wall_n = _wall_points(footprint, 6.0, rng, skip=skip)
    roof_xyz, roof_n = _roof_points(footprint, 6.0, overhang, rng)
    xyz = np.vstack((wall_xyz, roof_xyz))
    normals = np.vstack((wall_n, roof_n))
    classes = np.r_[np.full(len(wall_xyz), BUILDING), np.full(len(roof_xyz), ROOF_FLAT)].astype(np.uint16)
    return xyz, normals, classes


def _outline_error(footprint: Polygon, truth: Polygon) -> float:
    """Largest distance of a true corner to the reconstructed outline (and back)."""
    a = max(footprint.exterior.distance(Polygon([c, c, c]).centroid) for c in truth.exterior.coords)
    b = max(truth.exterior.distance(Polygon([c, c, c]).centroid) for c in footprint.exterior.coords)
    return max(a, b)


def test_walls_follow_the_facade_and_not_the_roof_overhang():
    xyz, normals, classes = _building(L_SHAPE, overhang=0.6)
    footprint, report = facade_arrangement_footprint(xyz, normals, classes, ground_sampler=_ground)
    assert report["reason"] == "", report
    # an L has six corners; the 0.6 m eave around it is not part of the footprint
    assert len(footprint.exterior.coords) - 1 == 6
    assert _outline_error(footprint, L_SHAPE) < 0.05
    assert abs(footprint.area - L_SHAPE.area) / L_SHAPE.area < 0.01


def test_side_without_facade_points_follows_the_straight_roof_edge():
    rectangle = Polygon([(0, 0), (12, 0), (12, 8), (0, 8)])
    xyz, normals, classes = _building(rectangle, overhang=0.0, skip={2})  # the north wall is occluded
    footprint, report = facade_arrangement_footprint(xyz, normals, classes, ground_sampler=_ground)
    assert report["reason"] == "", report
    assert len(footprint.exterior.coords) - 1 == 4
    assert _outline_error(footprint, rectangle) < 0.15


def test_low_fascia_strips_are_not_walls():
    rng = np.random.default_rng(5)
    t = rng.uniform(0.0, 10.0, 800)
    fascia = np.c_[t, np.full_like(t, 2.0) + rng.normal(0, 0.01, len(t)), rng.uniform(5.8, 6.1, len(t))]
    wall = np.c_[t, np.zeros_like(t) + rng.normal(0, 0.01, len(t)), rng.uniform(0.5, 5.5, len(t))]
    xyz = np.vstack((fascia, wall))
    normals = np.tile((0.0, 1.0, 0.0), (len(xyz), 1))
    lines = facade_lines(xyz, normals, footprint_settings(None))
    offsets = sorted(round(abs(line["offset"]), 1) for line in lines)
    assert offsets == [0.0]


def test_without_facade_points_the_caller_falls_back():
    rng = np.random.default_rng(1)
    roof_xyz, roof_n = _roof_points(Polygon([(0, 0), (8, 0), (8, 6), (0, 6)]), 5.0, 0.0, rng)
    footprint, report = facade_arrangement_footprint(roof_xyz, roof_n, np.full(len(roof_xyz), ROOF_FLAT), ground_sampler=_ground)
    assert footprint.is_empty
    assert "facade lines" in report["reason"]


def test_settings_keep_method_and_parse_numbers():
    settings = footprint_settings({"method": "facades", "smoothness_m": "0.9", "unknown": 1})
    assert settings["method"] == "facades"
    assert settings["smoothness_m"] == 0.9
    assert "unknown" not in settings


def _dsm(footprint: Polygon, height: float, overhang: float, resolution: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(11)
    xyz, _normals = _roof_points(footprint, height, overhang, rng, spacing=resolution)
    return xyz


def test_reconstructed_walls_stand_on_the_facade_with_an_eave_overhang():
    xyz, normals, classes = _building(L_SHAPE, overhang=0.6)
    cloud = PointSet(xyz, classes, normals=normals)
    config = load_drone_config()
    config["buildings"]["footprint"]["method"] = "facade_arrangement"
    model = reconstruct_building(cloud, 1, dtm_sampler=_ground, config=config, dsm_roof_points=_dsm(L_SHAPE, 6.0, 0.6), dsm_cell_area_m2=0.01)
    assert model.status == "ok", model.reason
    # both outline methods build it; on a tie (here both walls on the facade) the previous method's model is kept
    choice = model.heights["footprint_choice"]
    assert choice["facade_arrangement"]["facade"] == pytest.approx(1.0) and choice["chosen"] in ("facade_arrangement", "facades")
    vertices, faces, roles = np.asarray(model.vertices), np.asarray(model.faces), np.asarray(model.face_roles)
    wall_xy = vertices[np.unique(faces[roles == 1])][:, :2]
    distances = [L_SHAPE.exterior.distance(Polygon([p, p, p]).centroid) for p in wall_xy]
    assert max(distances) < 0.05
    assert model.heights["rmse_lod2"] < 0.05


def test_legacy_footprint_method_is_still_available():
    xyz, normals, classes = _building(L_SHAPE, overhang=0.0)
    cloud = PointSet(xyz, classes, normals=normals)
    config = load_drone_config()
    config["buildings"]["footprint"] = {**config["buildings"].get("footprint", {}), "method": "facades"}
    model = reconstruct_building(cloud, 1, dtm_sampler=_ground, config=config, dsm_roof_points=_dsm(L_SHAPE, 6.0, 0.0), dsm_cell_area_m2=0.01)
    assert model.status == "ok", model.reason
    assert model.heights["footprint"]["method"] == "facades"


def test_small_roofless_regions_stay_and_large_ones_are_cut_straight():
    footprint = Polygon([(0, 0), (12, 0), (12, 8), (0, 8)])
    resolution = 0.1
    x, y = np.meshgrid(np.arange(0.05, 12, resolution), np.arange(0.05, 8, resolution))
    x, y = x.ravel(), y.ravel()
    roof = ~((x > 8.0) & (y < 4.0))  # a 4 x 4 m terrace corner without roof
    raster = np.c_[x[roof], y[roof], np.full(roof.sum(), 6.0)]
    low = np.c_[x[~roof], y[~roof], np.full((~roof).sum(), 0.2)]
    plane = RoofPlane(np.array((0.0, 0.0, 1.0)), -6.0, np.arange(len(raster)), 0.01)
    kept, _labels = partition_from_raster(footprint, raster, [plane], resolution=resolution, low_xyz=low, reduce_min_area_m2=20.0, keep_outline=True)
    assert abs(kept.footprint.area - footprint.area) < 0.5
    cut, _labels = partition_from_raster(footprint, raster, [plane], resolution=resolution, low_xyz=low, reduce_min_area_m2=1.0, keep_outline=True)
    assert abs(cut.footprint.area - (footprint.area - 16.0)) < 1.0
    # the cut is straight: an L with six corners, no raster staircase
    assert len(cut.footprint.exterior.coords) - 1 == 6
