# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Green roofs count as roof.

Low vegetation (LAS 3), medium vegetation (4) and shrub (94) points that lie *on* a building roof - inside the outline or
at most ``buffer_m`` beside it, at least ``min_above_ground_m`` above the terrain, flat, and at the height of the roof
next to them - are the planted surface of a green roof, not vegetation on the ground.  Trees (5) are never taken.

* :func:`find_green_roof` selects those points (cells of ``cell_m``; a cell must be flat, high above the terrain and either
  anchored to measured roof points of the building within ``roof_band_m`` or part of a large flat patch inside the outline).
* :mod:`samcloud.buildings.reconstruct` uses the points like roof points (outline extension, roof planes of the point-cloud
  path; the DSM path already sees the planted surface) and keeps the result in ``BuildingModel.heights["green_roof"]``.
* :func:`apply_green_roof` (called after the building element is built) writes the contract of the IFC / DXF writers:
  ``element.evidence["green_roof"] = {"area_m2", "share", "points", "polygons", "holes"}`` and, for every roof face of
  ``params.roof_slabs`` that is mostly green, ``slab["green"] = True`` and ``slab["green_share"]``.
* :func:`green_roof_points` is the same selection for the quality checks (``outdoor.roof_holes``) and the terrain step
  (green-roof cells are no lawn / ground).

Generic: any roof type, flat or inclined (the band is measured against the roof next to the cell, not a fixed height).
No project-specific values.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

GREEN_CODES = (3, 4, 94)                 # low vegetation, medium vegetation, shrub (trees, 5, are never a green roof)
ROOF_REFERENCE_CODES = (6, 109, 110, 144, 145)  # building, beam, steel structure, inclined / flat roof

DEFAULT_GREEN_ROOF: dict[str, Any] = {
    "enabled": True,
    # Also feed the green-roof points into the reconstruction (outline extension, roof planes). Measured on
    # a drone test project: facade_straight 1.0 -> 0.57, windows 368 -> 215, roof_holes 0.545 -> 0.478, so it is opt-in; the
    # green roof is still found, marked (IFC GreenRoof / DXF label), counted as roof in roof_holes and kept out of TIN / lawn
    "reconstruct": False,
    "terrain_lower": False,       # re-interpolate the terrain cells of a green roof outside the footprint (opt-in, measured)
    "buffer_m": 0.5,              # vegetation this far outside the outline still belongs to the roof (parapet, overhang)
    "min_above_ground_m": 2.0,    # a green roof is at least this high above the terrain (lawn beside the building is not)
    "cell_m": 0.5,                # evaluation cell
    "min_points_per_cell": 3,
    "max_cell_spread_m": 0.6,     # p5..p95 of the heights in a cell: planted surface is flat, a shrub / tree crown is not
    "roof_band_m": 1.0,           # a cell sits within this of the measured roof points next to it (also on inclined roofs)
    "reference_radius_m": 3.0,    # ... measured roof points within this radius
    "grow_step_m": 0.5,           # a flat cell next to an accepted cell is accepted when the heights differ at most this
    "min_patch_m2": 12.0,         # flat patch without any measured roof point nearby: must be this large ...
    "min_patch_inside": 0.7,      # ... and this share inside the outline
    "min_area_m2": 1.0,           # smaller green roof areas are not reported
    "slab_share": 0.5,            # a roof face is green when at least this share of it is green roof
}


def green_roof_settings(value: Mapping[str, object] | None) -> dict[str, Any]:
    """``buildings.green_roof`` completed with the defaults."""
    result = dict(DEFAULT_GREEN_ROOF)
    for key, item in (value or {}).items():
        if key not in result:
            continue
        result[key] = bool(item) if isinstance(DEFAULT_GREEN_ROOF[key], bool) else float(item)
    return result


def _empty(points: int = 0) -> dict[str, Any]:
    return {"mask": np.zeros(points, dtype=bool), "polygon": None, "area_m2": 0.0, "points": 0, "cells": 0}


def _cell_stats(cells: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(unique cell keys, counts, p5, median, p95)`` of the heights per cell (cells: (N, 2) int)."""
    keys, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    order = np.lexsort((z, inverse))
    z_sorted = z[order]
    counts = np.bincount(inverse, minlength=len(keys))
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    p5 = z_sorted[starts + ((counts - 1) * 0.05).astype(int)]
    median = z_sorted[starts + (counts - 1) // 2]
    p95 = z_sorted[starts + np.ceil((counts - 1) * 0.95).astype(int)]
    return keys, counts, p5, median, p95


def find_green_roof(xyz: np.ndarray, classes: np.ndarray, footprint: Any, ground: Callable[[np.ndarray], np.ndarray],
                    settings: Mapping[str, object] | None = None, *, roof_xyz: np.ndarray | None = None) -> dict[str, Any]:
    """Green-roof points of one building.

    ``xyz`` / ``classes``: candidate points (the cloud around the building; any class), ``footprint``: shapely outline in the
    same frame, ``ground``: ``xy (N, 2) -> terrain z (N,)``, ``roof_xyz``: measured roof points of the building (anchor).
    Returns ``{"mask": bool over xyz, "polygon": shapely geometry | None, "area_m2", "points", "cells"}``."""
    import shapely
    from scipy import ndimage
    from scipy.spatial import cKDTree

    cfg = green_roof_settings(settings)
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    out = _empty(len(xyz))
    if not cfg["enabled"] or footprint is None or footprint.is_empty or not len(xyz):
        return out
    region = footprint.buffer(float(cfg["buffer_m"]), join_style=2)
    x0, y0, x1, y1 = region.bounds
    cand = np.isin(np.asarray(classes), GREEN_CODES) & (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
    index = np.flatnonzero(cand)
    if not len(index):
        return out
    index = index[shapely.contains_xy(region, xyz[index, 0], xyz[index, 1])]
    if not len(index):
        return out
    terrain = np.asarray(ground(xyz[index, :2]), dtype=float)
    high = np.isfinite(terrain) & (xyz[index, 2] - terrain >= float(cfg["min_above_ground_m"]))
    index = index[high]
    if not len(index):
        return out
    cell = float(cfg["cell_m"])
    ij = np.floor((xyz[index, :2] - (x0, y0)) / cell).astype(np.int64)
    keys, counts, p5, median, p95 = _cell_stats(ij, xyz[index, 2])
    flat = (counts >= int(cfg["min_points_per_cell"])) & (p95 - p5 <= float(cfg["max_cell_spread_m"]))
    if not flat.any():
        return out
    keys, median = keys[flat], median[flat]
    shape = (int(keys[:, 0].max()) + 3, int(keys[:, 1].max()) + 3)
    zgrid = np.full(shape, np.nan)
    zgrid[keys[:, 0] + 1, keys[:, 1] + 1] = median
    known = np.isfinite(zgrid)
    centres = (keys + 0.5) * cell + (x0, y0)
    accepted = np.zeros(shape, dtype=bool)
    roof_xyz = np.asarray(roof_xyz, dtype=float).reshape(-1, 3) if roof_xyz is not None and len(roof_xyz) else np.empty((0, 3))
    if len(roof_xyz):  # anchor: the roof points of the building next to the cell are at the cell's height
        roof_terrain = np.asarray(ground(roof_xyz[:, :2]), dtype=float)
        roof_xyz = roof_xyz[np.isfinite(roof_terrain) & (roof_xyz[:, 2] - roof_terrain >= float(cfg["min_above_ground_m"]))]
    if len(roof_xyz):
        tree = cKDTree(roof_xyz[:, :2])
        near = tree.query_ball_point(centres, float(cfg["reference_radius_m"]))
        for number, neighbours in enumerate(near):
            if neighbours and float(np.min(np.abs(roof_xyz[neighbours, 2] - median[number]))) <= float(cfg["roof_band_m"]):
                accepted[keys[number, 0] + 1, keys[number, 1] + 1] = True
    step = float(cfg["grow_step_m"])
    structure = ndimage.generate_binary_structure(2, 2)
    for _round in range(400):  # flat cells next to accepted cells continue the roof (a fully planted roof has no anchor inside)
        reach = np.zeros(shape, dtype=bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                shifted = np.full(shape, np.nan)
                src = np.where(accepted, zgrid, np.nan)
                shifted[max(di, 0):shape[0] + min(di, 0), max(dj, 0):shape[1] + min(dj, 0)] = \
                    src[max(-di, 0):shape[0] + min(-di, 0), max(-dj, 0):shape[1] + min(-dj, 0)]
                reach |= np.isfinite(shifted) & known & (np.abs(zgrid - shifted) <= step)
        new = reach & ~accepted
        if not new.any():
            break
        accepted |= new
    rest = known & ~accepted  # flat patches without any measured roof point nearby: only large ones inside the outline
    labels, count = ndimage.label(rest, structure=structure)
    inside = shapely.contains_xy(footprint, (np.nonzero(known)[0] - 1 + 0.5) * cell + x0, (np.nonzero(known)[1] - 1 + 0.5) * cell + y0)
    inside_grid = np.zeros(shape, dtype=bool)
    inside_grid[known] = inside
    for label in range(1, count + 1):
        members = labels == label
        if members.sum() * cell * cell >= float(cfg["min_patch_m2"]) and inside_grid[members].mean() >= float(cfg["min_patch_inside"]):
            accepted |= members
    if not accepted.any():
        return out
    cell_ij = np.argwhere(accepted) - 1
    boxes = shapely.box(x0 + cell_ij[:, 0] * cell, y0 + cell_ij[:, 1] * cell, x0 + (cell_ij[:, 0] + 1) * cell, y0 + (cell_ij[:, 1] + 1) * cell)
    polygon = shapely.union_all(boxes).intersection(region)
    polygon = _drop_small_holes(polygon, 1.0)
    keep_cells = set(map(tuple, cell_ij.tolist()))
    point_cells = np.floor((xyz[index, :2] - (x0, y0)) / cell).astype(np.int64)
    chosen = np.fromiter((tuple(c) in keep_cells for c in point_cells.tolist()), dtype=bool, count=len(index))
    mask = np.zeros(len(xyz), dtype=bool)
    mask[index[chosen]] = True
    return {"mask": mask, "polygon": polygon if not polygon.is_empty else None, "area_m2": float(polygon.area), "points": int(mask.sum()),
            "cells": int(len(cell_ij))}


def _drop_small_holes(geometry: Any, min_area: float) -> Any:
    from shapely.geometry import MultiPolygon, Polygon

    parts = []
    for part in getattr(geometry, "geoms", [geometry]):
        if isinstance(part, Polygon) and not part.is_empty:
            parts.append(Polygon(part.exterior, [ring for ring in part.interiors if Polygon(ring).area >= min_area]))
    if not parts:
        return Polygon()
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def green_roof_points(xyz: np.ndarray, classes: np.ndarray, footprint: Any, ground: float | Callable, settings: Mapping | None = None,
                      *, roof_xyz: np.ndarray | None = None) -> np.ndarray:
    """Bool mask of the green-roof points of ``xyz`` (scalar or callable terrain height; see :func:`find_green_roof`)."""
    if not callable(ground):
        level = float(ground)
        ground = lambda xy: np.full(len(xy), level)  # noqa: E731 - constant terrain of a quality check
    return find_green_roof(xyz, classes, footprint, ground, settings, roof_xyz=roof_xyz)["mask"]


# ---------------------------------------------------------------------------------------------------- records

def _rings(geometry: Any) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    exteriors, holes = [], []
    for part in getattr(geometry, "geoms", [geometry]):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        exteriors.append([[round(float(x), 3), round(float(y), 3)] for x, y in list(part.exterior.coords)[:-1]])
        holes.extend([[round(float(x), 3), round(float(y), 3)] for x, y in list(ring.coords)[:-1]] for ring in part.interiors)
    return exteriors, holes


def green_roof_record(found: Mapping[str, Any]) -> dict[str, Any] | None:
    """Record kept in ``BuildingModel.heights["green_roof"]`` (plain lists / numbers; None without a green roof)."""
    polygon = found.get("polygon")
    if polygon is None or polygon.is_empty or not int(found.get("points", 0)):
        return None
    polygons, holes = _rings(polygon)
    return {"polygons": polygons, "holes": holes, "points": int(found["points"]), "area_m2": round(float(found["area_m2"]), 3)}


def geometry_of(record: Mapping[str, Any]) -> Any:
    """Shapely geometry of a record's polygons / holes (holes are assigned to the polygon that contains them)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    shells = [Polygon(ring) for ring in record.get("polygons") or [] if len(ring) >= 3]
    holes = [Polygon(ring) for ring in record.get("holes") or [] if len(ring) >= 3]
    parts = []
    for shell in shells:
        shell = shell if shell.is_valid else shell.buffer(0)
        own = [hole for hole in holes if shell.contains(hole.representative_point())]
        parts.append(shell.difference(unary_union(own)) if own else shell)
    return unary_union(parts) if parts else Polygon()


def _upward_projection(vertices: np.ndarray, triangles: np.ndarray) -> Any:
    import shapely
    from shapely.geometry import Polygon

    tri = np.asarray(triangles, dtype=int).reshape(-1, 3)
    if not len(tri):
        return Polygon()
    v = np.asarray(vertices, dtype=float)
    normal_z = (v[tri[:, 1], 0] - v[tri[:, 0], 0]) * (v[tri[:, 2], 1] - v[tri[:, 0], 1]) - (v[tri[:, 1], 1] - v[tri[:, 0], 1]) * (v[tri[:, 2], 0] - v[tri[:, 0], 0])
    tri = tri[normal_z > 1e-9]
    if not len(tri):
        return Polygon()
    polygons = shapely.polygons(np.concatenate([v[tri][:, :, :2], v[tri][:, :1, :2]], axis=1))
    return shapely.union_all(polygons, grid_size=1e-4)


def apply_green_roof(element: Any, model: Any, settings: Mapping[str, object] | None = None) -> dict[str, Any] | None:
    """Write the green-roof contract into a built ``BuildingElement`` (see module); returns the evidence or None.

    The measured green cells are clipped to the roof of the built mesh (upward role-2 faces); ``share`` is the green part of
    that roof area.  Roof faces of ``params.roof_slabs`` that are mostly green get ``green`` / ``green_share``."""
    cfg = green_roof_settings(settings)
    record = (getattr(model, "heights", None) or {}).get("green_roof")
    if not cfg["enabled"] or not record:
        return None
    params = element.params
    vertices = np.asarray(params.vertices, dtype=float)
    triangles = np.asarray(params.triangles, dtype=int).reshape(-1, 3)
    roles = np.asarray(params.face_roles if params.face_roles else [1] * len(triangles))
    roof = _upward_projection(vertices, triangles[roles == 2]) if np.any(roles == 2) else _upward_projection(vertices, triangles)
    if roof.is_empty:
        return None
    green = geometry_of(record).intersection(roof.buffer(0.05, join_style=2))
    area = float(green.area)
    if area < float(cfg["min_area_m2"]):
        return None
    share = min(1.0, area / max(float(roof.area), 1e-9))
    polygons, holes = _rings(green)
    evidence = {"area_m2": round(area, 2), "share": round(share, 3), "points": int(record["points"]), "polygons": polygons, "holes": holes}
    element.evidence = {**(element.evidence or {}), "green_roof": evidence}
    slabs = getattr(params, "roof_slabs", None)
    if slabs is None:
        slabs = (getattr(params, "model_extra", None) or {}).get("roof_slabs")
    for slab in slabs or []:
        if not isinstance(slab, dict):
            continue
        slab_tri = triangles[[int(i) for i in slab.get("faces") or [] if 0 <= int(i) < len(triangles)]]
        projection = _upward_projection(vertices, slab_tri)
        if projection.is_empty or projection.area <= 1e-9:
            continue
        slab_share = float(green.intersection(projection).area) / float(projection.area)
        if slab_share >= float(cfg["slab_share"]):
            slab["green"] = True
            slab["green_share"] = round(min(1.0, slab_share), 3)
    return evidence


__all__ = ["DEFAULT_GREEN_ROOF", "GREEN_CODES", "ROOF_REFERENCE_CODES", "apply_green_roof", "find_green_roof", "geometry_of",
           "green_roof_points", "green_roof_record", "green_roof_settings"]
