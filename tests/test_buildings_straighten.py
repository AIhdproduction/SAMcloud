# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Straight roof steps, ridges and outlines instead of the DSM raster staircase (samcloud/buildings/straighten.py)."""

from __future__ import annotations

import math

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import LineString, Polygon

from samcloud.buildings.partition import partition_from_raster
from samcloud.buildings.reconstruct import reconstruct_building
from samcloud.buildings.straighten import (
    DEFAULT_STRAIGHTEN, dominant_directions, fit_straight_pieces, straighten_partition, straighten_settings,
)
from samcloud.drone.contracts import BUILDING, PointSet, RoofPlane, load_drone_config
from samcloud.outdoor_model.buildings import roof_line_sets

RESOLUTION = 0.1


def _plane(normal, d) -> RoofPlane:
    normal = np.asarray(normal, dtype=float)
    norm = float(np.linalg.norm(normal))
    return RoofPlane(normal / norm, d / norm, np.array([], dtype=int), 0.0)


def _flat(height: float) -> RoofPlane:
    return _plane([0.0, 0.0, 1.0], -height)


def _raster_polygon(polygon: Polygon, resolution: float = RESOLUTION, seed: int | None = None, flips: float = 0.0) -> Polygon:
    """The polygon as a raster staircase (cell centres inside), optionally with noisy boundary cells."""
    from rasterio import features
    from rasterio.transform import Affine
    import shapely

    minx, miny, maxx, maxy = polygon.bounds
    x0, y0 = math.floor(minx) - 1.0, math.floor(miny) - 1.0
    columns, rows = int((maxx - x0) / resolution) + 20, int((maxy - y0) / resolution) + 20
    cx = x0 + (np.arange(columns) + 0.5) * resolution
    cy = y0 + (np.arange(rows) + 0.5) * resolution
    gx, gy = np.meshgrid(cx, cy)
    mask = shapely.contains_xy(polygon, gx, gy)
    if seed is not None and flips > 0:
        rng = np.random.default_rng(seed)
        edge = shapely.distance(polygon.boundary, shapely.points(gx, gy)) < resolution
        mask = np.where(edge & (rng.random(mask.shape) < flips), ~mask, mask)
    transform = Affine(resolution, 0.0, x0, 0.0, resolution, y0)
    shapes = [shapely.geometry.shape(geometry) for geometry, value in features.shapes(mask.astype(np.uint8), mask=mask, transform=transform) if int(value) == 1]
    return max(shapes, key=lambda item: item.area)


def _corner_distance(polygon: Polygon, corners) -> float:
    vertices = np.asarray(polygon.exterior.coords[:-1], dtype=float)
    return max(float(np.min(np.linalg.norm(vertices - np.asarray(corner), axis=1))) for corner in corners)


def _dsm(polygon: Polygon, surface, seed: int, noise: float = 0.02) -> np.ndarray:
    import shapely

    minx, miny, maxx, maxy = polygon.bounds
    x, y = np.meshgrid(np.arange(minx + RESOLUTION / 2, maxx, RESOLUTION), np.arange(miny + RESOLUTION / 2, maxy, RESOLUTION))
    x, y = x.ravel(), y.ravel()
    inside = shapely.contains_xy(polygon, x, y)
    x, y = x[inside], y[inside]
    rng = np.random.default_rng(seed)
    return np.c_[x, y, surface(x, y) + rng.normal(0.0, noise, len(x))]


# ----------------------------------------------------------------------------- line fitting


def test_staircase_polyline_becomes_one_line():
    angle = math.radians(23.0)
    t = np.linspace(0.0, 8.0, 81)
    ideal = np.c_[t * math.cos(angle), t * math.sin(angle)]
    stairs = np.round(ideal / RESOLUTION) * RESOLUTION
    lines, corners = fit_straight_pieces(stairs, tolerance=0.35, min_segment=0.8, directions=[angle, angle + math.pi / 2], snap_deg=15,
                                         merge_offset=0.2, max_shift=0.6)
    assert len(lines) == 1 and corners == []
    assert abs(float(lines[0].direction @ np.array((math.cos(angle), math.sin(angle))))) > 0.9999


def test_real_jog_stays_a_perpendicular_connector():
    first = np.c_[np.linspace(0.0, 5.0, 26), np.zeros(26)]
    second = np.c_[np.linspace(5.0, 10.0, 26), np.full(26, 0.6)]
    points = np.vstack((first, [[5.0, 0.3]], second))
    lines, corners = fit_straight_pieces(points, tolerance=0.2, min_segment=0.8, directions=[0.0, math.pi / 2], snap_deg=15,
                                         merge_offset=0.2, max_shift=0.6)
    assert len(lines) == 3
    assert abs(lines[1].direction[0]) < 1e-9  # the jog is exactly perpendicular
    assert len(corners) == 2
    assert np.allclose(corners[0], (5.0, 0.0), atol=0.05) and np.allclose(corners[1], (5.0, 0.6), atol=0.05)


def test_thin_spike_is_removed():
    points = np.array([(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (4.2, 2.0), (4.2, 0.0), (9.0, 0.0)])
    lines, corners = fit_straight_pieces(points, tolerance=0.1, min_segment=0.8, directions=[0.0, math.pi / 2], snap_deg=15,
                                         merge_offset=0.2, max_shift=0.6)
    assert len(lines) == 1 and not corners


def test_long_edge_off_axis_keeps_its_direction():
    """Snapping happens only when the snapped line still fits: a 30 m edge 4 degrees off the axis is not forced onto it."""
    angle = math.radians(4.0)
    t = np.linspace(0.0, 30.0, 61)
    points = np.c_[t * math.cos(angle), t * math.sin(angle)]
    lines, _corners = fit_straight_pieces(points, tolerance=0.3, min_segment=0.8, directions=[0.0, math.pi / 2], snap_deg=15,
                                          merge_offset=0.2, max_shift=0.6)
    assert len(lines) == 1
    assert abs(math.degrees(math.atan2(lines[0].direction[1], lines[0].direction[0])) - 4.0) < 0.2


def test_dominant_directions_include_long_bevel():
    polygon = Polygon([(0, 0), (20, 0), (20, 6), (14, 12), (0, 12)])
    directions = [round(math.degrees(value)) % 180 for value in dominant_directions(polygon)]
    assert 0 in directions and 90 in directions and 135 in directions


# ----------------------------------------------------------------------------- whole partitions


def test_noisy_staircase_l_footprint_becomes_six_straight_edges():
    true = affinity.rotate(Polygon([(0, 0), (14, 0), (14, 6), (6, 6), (6, 12), (0, 12)]), 17.0, origin=(0, 0))
    raster = _raster_polygon(true, seed=3, flips=0.3)
    assert len(raster.exterior.coords) > 150  # a real staircase
    cells, report = straighten_partition([raster], [1], [_flat(6.0)], raster)
    assert report["applied"], report
    result = cells[0]
    assert result.is_valid
    assert len(result.exterior.coords) - 1 == 6
    assert _corner_distance(result, list(true.exterior.coords)[:-1]) < 0.2
    coordinates = np.asarray(result.exterior.coords)
    for start, middle, end in zip(coordinates[:-2], coordinates[1:-1], coordinates[2:], strict=True):
        u, v = start - middle, end - middle
        cosine = float(u @ v) / float(np.linalg.norm(u) * np.linalg.norm(v))
        assert abs(cosine) < 0.02  # right angles (snapped to the building axes)


def test_gable_ridge_is_one_straight_line_on_the_plane_intersection():
    footprint = affinity.rotate(Polygon([(0, 0), (12, 0), (12, 8), (0, 8)]), 21.0, origin=(0, 0))
    angle = math.radians(21.0)
    axis = np.array((-math.sin(angle), math.cos(angle)))  # across the ridge
    origin = np.array((0.0, 0.0))

    def across(x, y):
        return (np.c_[x, y] - origin) @ axis

    def gable(x, y):
        return 5.0 + 0.5 * np.minimum(across(x, y), 8.0 - across(x, y))

    # z = 5 + 0.5 * s  and  z = 9 - 0.5 * (s - 4) ... written as planes n.p + d = 0
    left = _plane([-0.5 * axis[0], -0.5 * axis[1], 1.0], -5.0)
    right = _plane([0.5 * axis[0], 0.5 * axis[1], 1.0], -9.0)
    dsm = _dsm(footprint, gable, seed=8)
    partition, labels = partition_from_raster(footprint, dsm, [left, right], resolution=RESOLUTION)
    assert partition.straighten.get("applied"), partition.straighten
    assert sorted(set(int(v) for v in labels)) == [1, 2]
    first, second = (partition.cells[int(np.flatnonzero(labels == label)[0])] for label in (1, 2))
    shared = first.boundary.intersection(second.boundary)
    pieces = [shared] if isinstance(shared, LineString) else [item for item in getattr(shared, "geoms", []) if isinstance(item, LineString)]
    assert pieces and sum(len(item.coords) for item in pieces) - (len(pieces) - 1) <= 2 + len(pieces)
    for piece in pieces:
        for x, y in piece.coords:
            assert abs(float(across(np.array([x]), np.array([y]))[0]) - 4.0) < 1e-6  # exactly on the plane intersection
    assert sum(item.length for item in pieces) > 11.0


def test_stepped_flat_roof_has_straight_step_edges():
    footprint = affinity.rotate(Polygon([(0, 0), (16, 0), (16, 10), (0, 10)]), 13.0, origin=(0, 0))
    high_area = affinity.rotate(Polygon([(0, 0), (9, 0), (9, 6), (0, 6)]), 13.0, origin=(0, 0))
    import shapely

    def surface(x, y):
        return np.where(shapely.contains_xy(high_area, x, y), 9.0, 6.0)

    dsm = _dsm(footprint, surface, seed=2)
    partition, labels = partition_from_raster(footprint, dsm, [_flat(6.0), _flat(9.0)], resolution=RESOLUTION)
    assert partition.straighten.get("applied"), partition.straighten
    high = partition.cells[int(np.flatnonzero(labels == 2)[0])]
    low = partition.cells[int(np.flatnonzero(labels == 1)[0])]
    shared = high.boundary.intersection(low.boundary)
    lines = [shared] if isinstance(shared, LineString) else [item for item in shared.geoms if isinstance(item, LineString)]
    from shapely.ops import linemerge

    merged = linemerge(lines)
    merged = [merged] if isinstance(merged, LineString) else list(merged.geoms)
    vertex_count = sum(len(item.coords) for item in merged)
    assert vertex_count <= 4  # the step is an L: two straight lines (3 vertices), no staircase
    true_corner = np.asarray(high_area.exterior.coords[2])
    assert float(np.min(np.linalg.norm(np.asarray(high.exterior.coords) - true_corner, axis=1))) < 0.2
    assert abs(high.area - high_area.area) < 1.5


def test_disabled_keeps_the_raster_boundaries():
    footprint = affinity.rotate(Polygon([(0, 0), (16, 0), (16, 10), (0, 10)]), 13.0, origin=(0, 0))
    high_area = affinity.rotate(Polygon([(0, 0), (9, 0), (9, 6), (0, 6)]), 13.0, origin=(0, 0))
    import shapely

    def surface(x, y):
        return np.where(shapely.contains_xy(high_area, x, y), 9.0, 6.0)

    dsm = _dsm(footprint, surface, seed=2)
    on, _labels = partition_from_raster(footprint, dsm, [_flat(6.0), _flat(9.0)], resolution=RESOLUTION)
    off, _labels = partition_from_raster(footprint, dsm, [_flat(6.0), _flat(9.0)], resolution=RESOLUTION, straighten={"enabled": False})
    assert off.straighten == {"applied": False, "reason": "disabled"}
    count = lambda partition: sum(len(cell.exterior.coords) for cell in partition.cells)  # noqa: E731
    assert count(off) > count(on)


def test_overlapping_cells_are_returned_unchanged():
    first = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
    second = Polygon([(2, 0), (6, 0), (6, 4), (2, 4)])
    third = Polygon([(2, 0), (4, 0), (4, -3), (2, -3)])
    cells = [first, second, third]
    result, report = straighten_partition(cells, [1, 1, 1], [_flat(5.0)], None)
    assert result is cells or all(a.equals(b) for a, b in zip(result, cells, strict=True))
    assert not report["applied"]


def test_settings_defaults_and_config_mirror():
    cfg = load_drone_config()["buildings"]["straighten"]
    assert cfg["enabled"] is True
    assert set(DEFAULT_STRAIGHTEN) == set(cfg)
    assert straighten_settings(cfg) == straighten_settings(None)
    assert straighten_settings({"enabled": False, "step_tolerance_m": "0.5"})["step_tolerance_m"] == 0.5


def test_reconstructed_stepped_house_has_straight_dxf_lines():
    """End to end: a rotated stepped industrial roof gives a watertight LoD2 whose DXF roof lines have few vertices."""
    footprint = affinity.rotate(Polygon([(0, 0), (18, 0), (18, 11), (0, 11)]), 27.0, origin=(0, 0))
    high_area = affinity.rotate(Polygon([(0, 0), (10, 0), (10, 6.5), (0, 6.5)]), 27.0, origin=(0, 0))
    import shapely

    def surface(x, y):
        return np.where(shapely.contains_xy(high_area, x, y), 10.0, 7.0)

    dsm = _dsm(footprint, surface, seed=5)
    rng = np.random.default_rng(5)
    walls = []
    coordinates = np.asarray(footprint.exterior.coords)
    for start, end in zip(coordinates[:-1], coordinates[1:], strict=True):
        t, z = np.meshgrid(np.linspace(0.02, 0.98, 60), np.linspace(0.2, 6.5, 20))
        xy = start + t.ravel()[:, None] * (end - start)
        walls.append(np.c_[xy, z.ravel()] + rng.normal(0, 0.01, (len(xy), 3)))
    xyz = np.vstack(walls)
    cloud = PointSet(xyz, np.full(len(xyz), BUILDING, dtype=np.uint16))

    def ground(x, y=None):
        if y is None:
            return np.zeros(len(np.atleast_2d(np.asarray(x, dtype=float))))
        return 0.0

    model = reconstruct_building(cloud, 1, dtm_sampler=ground, config=load_drone_config(), dsm_roof_points=dsm, dsm_cell_area_m2=RESOLUTION**2)
    assert model.status == "ok", model.reason
    assert model.heights["straighten"].get("applied"), model.heights["straighten"]
    mesh = trimesh.Trimesh(model.vertices, model.faces, process=False)
    assert mesh.is_watertight
    vertices, faces, roles = np.asarray(model.vertices), np.asarray(model.faces), np.asarray(model.face_roles)
    outline, inner = roof_line_sets(vertices, faces[roles == 2])
    line_vertices = sum(len(chain) for chain in outline + inner)
    assert line_vertices <= 24  # outline (4 corners + step nodes) and one L-shaped step, no staircase
    assert abs(model.heights["ridge"] - 10.0) < 0.1


def test_thin_long_building_keeps_a_straight_whole_outline():
    """A 4 m x 30 m building (the shape that lost its outline in the stricter second pass) stays whole and straight."""
    true = affinity.rotate(Polygon([(0, 0), (4, 0), (4, 30), (0, 30)]), 7.0, origin=(0, 0))
    raster = _raster_polygon(true, seed=5, flips=0.2)
    cells, report = straighten_partition([raster], [1], [_flat(6.0)], raster)
    assert report["applied"], report
    result = cells[0]
    assert result.is_valid
    assert abs(result.area - true.area) <= 0.05 * true.area
    assert len(result.exterior.coords) - 1 <= 6
    assert _corner_distance(result, list(true.exterior.coords)[:-1]) < 0.3
