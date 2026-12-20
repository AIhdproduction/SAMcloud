# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Terrain at buildings and under shrubs.

* :func:`ground_under_objects` (terrain step): DTM cells inside building footprints (plus a band around the walls)
  and inside shrub footprints that stand clearly above the ground interpolated from the surroundings are re-interpolated
  from that surrounding ground.  Wall-foot points, green-roof points (low vegetation on a roof) and shrub points that the
  ground filter kept therefore never pull the terrain up the wall or over a shrub.  Lower cells (a real pit, measured
  ground under a shrub) stay as measured.  Unmeasured cells in the wall band are filled, so the terrain reaches every
  wall.  The returned ``no_wall`` mask tells :func:`samcloud.terrain.clean.clean_dtm` that steep features there are wall
  feet, not retaining walls.
* :func:`cut_footprints` (scene step): terrain triangles inside the final building footprints are removed and the
  triangles crossing a footprint edge are clipped exactly to it (heights on the original triangle plane), so the terrain
  ends at the wall foot at ground height and continues outside unchanged.

Generic: footprints come from the semantic building instances / the built building elements, shrubs from the
classified points.  No project-specific values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon

DEFAULT_GROUND_UNDER: dict[str, object] = {
    "enabled": True,
    "cut_buildings": True,        # scene step: terrain triangles inside the wall-foot footprints are cut away
    "cut_site_walls": True,       # scene step: ... and inside the site-wall footprints (terrain meets the wall foot / top)
    "site_wall_band_m": 1.5,      # terrain within this of a site wall is re-levelled to its foot / the ground behind it
    "building_band_m": 0.6,       # band around the building footprints where wall-foot spikes are removed
    "building_inner_m": 1.2,      # the terrain is filled this far inside the footprint (walls may move inward: facade inset)
    "building_raise_tol_m": 0.25, # a footprint cell more than this above the surrounding ground is no ground
    "shrub_dilate_m": 0.3,        # shrub cells grown by this
    "shrub_min_points": 2,        # shrub / medium-vegetation points per cell that mark a shrub cell
    "shrub_min_area_m2": 0.3,     # smaller shrub patches are ignored
    "shrub_raise_tol_m": 0.08,    # a shrub cell more than this above the surrounding ground is shrub, not ground
}


def ground_under_settings(value: Mapping[str, object] | None) -> dict[str, object]:
    result = dict(DEFAULT_GROUND_UNDER)
    for key, item in (value or {}).items():
        if key in result:
            result[key] = bool(item) if key in ("enabled", "cut_buildings", "cut_site_walls") else (int(item) if key == "shrub_min_points" else float(item))
    return result


def _transform(bounds, resolution: float):
    from rasterio.transform import Affine

    xmin, _ymin, _xmax, ymax = map(float, bounds)
    return Affine(float(resolution), 0.0, xmin, 0.0, -float(resolution), ymax)


def polygon_mask(polygons: Iterable, bounds, resolution: float, shape: tuple[int, int]) -> np.ndarray:
    """North-up raster mask of the cells whose centre lies in one of ``polygons``."""
    from rasterio import features

    shapes = [(p, 1) for p in polygons if p is not None and not p.is_empty]
    if not shapes:
        return np.zeros(shape, dtype=bool)
    return features.rasterize(shapes, out_shape=shape, transform=_transform(bounds, resolution), fill=0).astype(bool)


def shrub_cells(xyz: np.ndarray, bounds, resolution: float, shape: tuple[int, int], settings: Mapping | None = None) -> np.ndarray:
    """Cells holding at least ``shrub_min_points`` shrub points, grown by ``shrub_dilate_m``, small patches dropped."""
    cfg = ground_under_settings(settings)
    mask = np.zeros(shape, dtype=bool)
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if not len(pts):
        return mask
    xmin, _ymin, _xmax, ymax = map(float, bounds)
    col = np.floor((pts[:, 0] - xmin) / resolution).astype(np.int64)
    row = np.floor((ymax - pts[:, 1]) / resolution).astype(np.int64)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    counts = np.zeros(shape, dtype=np.int32)
    np.add.at(counts, (row[ok], col[ok]), 1)
    mask = counts >= int(cfg["shrub_min_points"])
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    cells = int(round(float(cfg["shrub_dilate_m"]) / resolution))
    if cells > 0 and mask.any():
        mask = ndimage.binary_dilation(mask, iterations=cells)
    labels, count = ndimage.label(mask)
    if count:
        sizes = np.bincount(labels.ravel()) * resolution * resolution
        small = np.flatnonzero(sizes < float(cfg["shrub_min_area_m2"]))
        mask &= ~np.isin(labels, small[small > 0])
    return mask


def _surrounding_ground(z: np.ndarray, region: np.ndarray, sources: np.ndarray) -> np.ndarray:
    from samcloud.terrain.clean import _interpolate_removed

    base = np.where(np.isfinite(z), z, 0.0)
    return _interpolate_removed(base, region, sources & np.isfinite(z))


def ground_under_objects(dtm: np.ndarray, validity: np.ndarray, bounds, resolution: float, *, footprints: Iterable = (),
                         shrub_xyz: np.ndarray | None = None, settings: Mapping | None = None
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """``(dtm, validity, no_wall mask, report)`` with building / shrub cells set to the surrounding ground (see module)."""
    cfg = ground_under_settings(settings)
    z = np.asarray(dtm, dtype=float).copy()
    valid = np.asarray(validity).copy()
    shape = z.shape
    report: dict = {"enabled": bool(cfg["enabled"]), "building_cells": 0, "building_filled": 0, "shrub_cells": 0,
                    "shrub_lowered": 0, "max_lowering_m": 0.0}
    no_wall = np.zeros(shape, dtype=bool)
    changed_all = np.zeros(shape, dtype=bool)
    report["changed_mask"] = changed_all  # popped by the caller (cells that are no ground any more)
    if not cfg["enabled"] or not np.isfinite(z).any():
        return z, valid, no_wall, report
    res = float(resolution)
    polygons = [p for p in footprints if isinstance(p, Polygon) and not p.is_empty and p.area > 1.0]
    if polygons:
        outer = polygon_mask([p.buffer(float(cfg["building_band_m"]), join_style=2) for p in polygons], bounds, res, shape)
        region = outer  # the whole footprint plus the wall band
        sources = ~region & np.isfinite(z)
        if sources.sum() >= 3 and region.any():
            ground = _surrounding_ground(z, region, sources)
            raised = region & np.isfinite(z) & (z > ground + float(cfg["building_raise_tol_m"]))
            inner = [p.buffer(-float(cfg["building_inner_m"]), join_style=2) for p in polygons]
            band = region & ~polygon_mask([p for p in inner if not p.is_empty], bounds, res, shape)
            fill = band & ~np.isfinite(z)
            changed = raised | fill
            if changed.any():
                lowering = (z - ground)[raised]
                report["max_lowering_m"] = round(float(lowering.max()), 3) if len(lowering) else 0.0
                z[changed] = ground[changed]
                valid = np.where(fill & (valid == 0), 2, valid)
                changed_all |= raised
            report.update(building_cells=int(raised.sum()), building_filled=int(fill.sum()))
            no_wall |= ndimage.binary_dilation(region, iterations=2)
    if shrub_xyz is not None and len(shrub_xyz):
        shrubs = shrub_cells(shrub_xyz, bounds, res, shape, cfg)
        shrubs &= ~no_wall  # building cells are handled above
        sources = ~shrubs & np.isfinite(z)
        if shrubs.any() and sources.sum() >= 3:
            ground = _surrounding_ground(z, shrubs, sources)
            raised = shrubs & np.isfinite(z) & (z > ground + float(cfg["shrub_raise_tol_m"]))
            if raised.any():
                report["max_lowering_m"] = round(max(report["max_lowering_m"], float((z - ground)[raised].max())), 3)
                z[raised] = ground[raised]
                changed_all |= raised
            report.update(shrub_cells=int(shrubs.sum()), shrub_lowered=int(raised.sum()))
    return z, valid, no_wall, report


# ------------------------------------------------------------------------------------------------ scene step

def _triangle_plane(tri: np.ndarray) -> tuple[np.ndarray, float] | None:
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    if abs(float(normal[2])) < 1e-12:
        return None
    return normal, float(normal @ tri[0])


def cut_footprints(vertices: np.ndarray, triangles: np.ndarray, footprints: Iterable, *, labels: np.ndarray | None = None,
                   grid: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """Remove the parts of a terrain mesh inside ``footprints``: ``(vertices, triangles, labels, report)``.

    Triangles fully inside are dropped, triangles crossing a footprint edge are clipped to the outside part and
    re-triangulated (constrained Delaunay of the remaining polygon, heights on the original plane); shared cut vertices
    of neighbouring triangles are merged on a ``grid`` so the cut edge stays watertight."""
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    polygons = [p for p in footprints if p is not None and not p.is_empty]
    report = {"removed": 0, "clipped": 0, "added": 0}
    if not polygons or not len(triangles):
        return vertices, triangles, labels, report
    union = shapely.union_all(polygons)
    corners = vertices[triangles]
    tri_polys = shapely.polygons(np.concatenate([corners[:, :, :2], corners[:, :1, :2]], axis=1))
    tree = shapely.STRtree(tri_polys)
    hits = np.unique(tree.query(union, predicate="intersects")) if not union.is_empty else np.empty(0, dtype=int)
    if not len(hits):
        return vertices, triangles, labels, report
    keep = np.ones(len(triangles), dtype=bool)
    new_vertices: list[np.ndarray] = []
    new_triangles: list[tuple[int, int, int]] = []
    new_labels: list[int] = []
    index: dict[tuple[int, int], int] = {}
    base = len(vertices)

    def vertex(x: float, y: float, plane) -> int:
        key = (int(round(x / grid)), int(round(y / grid)))
        found = index.get(key)
        if found is not None:
            return found
        normal, d = plane
        z = (d - normal[0] * x - normal[1] * y) / normal[2]
        index[key] = base + len(new_vertices)
        new_vertices.append(np.array((x, y, z)))
        return index[key]

    # existing vertices on the cut keep their index (exact corner reuse)
    for idx in np.unique(triangles[hits].ravel()):
        x, y = vertices[idx, 0], vertices[idx, 1]
        index.setdefault((int(round(x / grid)), int(round(y / grid))), int(idx))
    for t in hits:
        polygon = tri_polys[t]
        if polygon.area <= 1e-12:
            continue
        inside = polygon.intersection(union).area
        if inside <= 1e-9 * max(polygon.area, 1e-12):
            continue
        keep[t] = False
        if inside >= polygon.area * (1.0 - 1e-9):
            report["removed"] += 1
            continue
        rest = polygon.difference(union)
        plane = _triangle_plane(corners[t])
        if plane is None or rest.is_empty:
            report["removed"] += 1
            continue
        report["clipped"] += 1
        pieces = shapely.constrained_delaunay_triangles(shapely.set_precision(rest, grid * 10))
        for piece in getattr(pieces, "geoms", [pieces]):
            if piece.is_empty or piece.area <= 1e-10:
                continue
            ring = np.asarray(piece.exterior.coords)[:3]
            ids = [vertex(float(x), float(y), plane) for x, y in ring]
            if len(set(ids)) < 3:
                continue
            a, b, c = (vertices[i] if i < base else new_vertices[i - base] for i in ids)
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
                ids = [ids[0], ids[2], ids[1]]
            new_triangles.append(tuple(ids))
            if labels is not None:
                new_labels.append(int(np.asarray(labels)[t]))
    out_vertices = np.vstack([vertices, np.asarray(new_vertices)]) if new_vertices else vertices
    out_triangles = np.vstack([triangles[keep], np.asarray(new_triangles, dtype=np.int64).reshape(-1, 3)]) if new_triangles else triangles[keep]
    out_labels = None
    if labels is not None:
        out_labels = np.concatenate([np.asarray(labels)[keep], np.asarray(new_labels, dtype=np.asarray(labels).dtype)])
    report["added"] = len(new_triangles)
    return out_vertices, out_triangles, out_labels, report


__all__ = ["DEFAULT_GROUND_UNDER", "cut_footprints", "ground_under_objects", "ground_under_settings", "polygon_mask", "shrub_cells"]
