# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Canopies (Vordächer): thin roof slabs that project from a facade with free space below.

Found outside the building's roof footprint on the DSM (the facade footprint ends at the wall, a canopy does not):

* DSM cells within ``max_projection_m`` of the roof footprint (not on another building), ``min_clearance_m`` ..
  ``max_height_m`` above the terrain, joined into regions that touch the building over at least ``min_touch_m``;
* the top of the region is building / roof / steel (classes of the cloud points at the top, ``min_roof_share``), not a
  tree, a vehicle, a pile of material or a stair;
* the top is one plane (rmse ``max_plane_rmse_m``, slope at most ``max_slope_deg``): thin, horizontal or slightly
  inclined;
* below it there is free space: no wall along its free edges (wall-class points between terrain and underside on at most
  ``max_wall_share`` of the free outline; more = an annex whose walls were missed, not a canopy), and the ground below
  is seen (``min_ground_share`` of the area) or supports stand there (columns: compact upright point clusters).

A region that passes the shape and class tests but has no proof of the free space (nothing seen below, partly walled)
is returned as a *candidate* only: it is not modelled, the AI review checks it with the photos.  Values: ``buildings.canopies``.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

DEFAULT_CANOPIES: dict[str, Any] = {
    "enabled": True,
    "max_projection_m": 6.0,
    "min_clearance_m": 2.0,
    "max_height_m": 6.5,
    "min_area_m2": 2.0,
    "min_touch_m": 1.0,
    "min_depth_m": 0.6,
    "min_roof_share": 0.5,
    "max_plane_rmse_m": 0.15,
    "max_slope_deg": 25.0,
    "max_wall_share": 0.3,
    "min_ground_share": 0.25,
    "thickness_m": 0.2,
    "column_max_size_m": 0.8,
    "column_min_height_share": 0.5,
    "min_column_points": 15,
}
ROOF_CLASSES = (1, 6, 144, 145, 109, 110)     # unclassified, building, inclined / flat roof, beam, steel structure
VETO_CLASSES = (3, 4, 5, 91, 94, 95, 105, 151, 180)  # vegetation, vehicles, stairs, machinery, material piles
WALL_CLASSES = (6, 72, 103, 104)              # building facade, site wall, door, window
COLUMN_CLASSES = (1, 6, 84, 108, 109, 110)    # unclassified, building, pole, column, beam, steel structure


def canopy_settings(cfg: dict | None) -> dict[str, Any]:
    """``buildings.canopies`` with defaults (:data:`DEFAULT_CANOPIES`)."""
    cfg = dict(cfg or {})
    return {key: (bool(cfg.get(key, value)) if isinstance(value, bool) else type(value)(cfg.get(key, value)))
            for key, value in DEFAULT_CANOPIES.items()}


def roof_footprint(vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray) -> Any:
    """Plan outline of a building mesh: union of its roof triangles (ground triangles when it has no roof)."""
    import shapely

    vertices, faces, roles = np.asarray(vertices, float), np.asarray(faces, int), np.asarray(roles)
    pick = faces[roles == 2] if np.any(roles == 2) else faces[roles == 0]
    if not len(pick):
        return shapely.Polygon()
    polygons = shapely.polygons(vertices[pick][:, :, :2])
    polygons = polygons[shapely.area(polygons) > 1e-9]
    return shapely.union_all(polygons).buffer(0.01, join_style=2).buffer(-0.01, join_style=2) if len(polygons) else shapely.Polygon()


def _ground(sampler: Callable | None, xy: np.ndarray) -> np.ndarray:
    if not len(xy):
        return np.zeros(0)
    try:
        return np.asarray(sampler(xy), dtype=float).reshape(-1)
    except Exception:  # noqa: BLE001 - samplers taking (x, y)
        return np.asarray([float(sampler(float(x), float(y))) for x, y in xy], dtype=float)


def _regions(mask: np.ndarray, x0: float, y0: float, res: float) -> list[Any]:
    """Polygons of the connected cells of a raster mask (row = y, column = x)."""
    import rasterio.features
    from affine import Affine
    from shapely.geometry import shape

    transform = Affine(res, 0.0, x0 - res / 2.0, 0.0, res, y0 - res / 2.0)
    return [shape(geometry).buffer(0) for geometry, value in rasterio.features.shapes(mask.astype(np.uint8), mask=mask, transform=transform) if value]


def _outline(region: Any, res: float) -> Any:
    """Straight canopy outline: the minimum rotated rectangle when the region is that rectangular, else simplified."""
    rectangle = region.minimum_rotated_rectangle
    if rectangle.area > 0 and region.area / rectangle.area >= 0.85:
        return rectangle
    simple = region.simplify(max(res, 0.15), preserve_topology=True)
    return simple if simple.is_valid and not simple.is_empty else region


def _columns(points: np.ndarray, under_top: float, ground: np.ndarray, cfg: dict) -> list[dict]:
    """Upright compact clusters of column-class points below a canopy (local x, y, base, height)."""
    import scipy.ndimage as ndi

    if len(points) < cfg["min_column_points"]:
        return []
    cell = 0.2
    ij = np.floor(points[:, :2] / cell).astype(int)
    lo = ij.min(axis=0)
    shape = tuple(int(v) for v in ij.max(axis=0) - lo + 1)
    if shape[0] * shape[1] > 4_000_000:
        return []
    grid = np.zeros(shape, dtype=int)
    np.add.at(grid, tuple((ij - lo).T), 1)
    labels, count = ndi.label(grid >= 2)
    point_label = labels[tuple((ij - lo).T)]
    out = []
    for label in range(1, count + 1):
        member = point_label == label
        if member.sum() < cfg["min_column_points"]:
            continue
        xy = points[member, :2]
        size = float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))) + cell
        if size > cfg["column_max_size_m"]:
            continue
        base = float(np.median(ground[member]))
        clearance = under_top - base
        z = points[member, 2]
        if clearance <= 0 or (float(z.max()) - float(z.min())) < cfg["column_min_height_share"] * clearance:
            continue
        out.append({"center": [float(xy[:, 0].mean()), float(xy[:, 1].mean())], "width": round(max(0.15, min(size, 0.6)), 3),
                    "base_z": round(base, 3), "height": round(clearance, 3), "points": int(member.sum())})
    return out


def _robust_plane(points: np.ndarray, tolerance: float, iterations: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Plane z = a x + b y + c of the dominant surface: least squares, then refits on the points within ``tolerance``."""
    design = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
    keep = np.ones(len(points), dtype=bool)
    plane = np.array([0.0, 0.0, float(np.median(points[:, 2]))])
    for _ in range(max(1, iterations)):
        if keep.sum() < 3:
            break
        plane, *_ = np.linalg.lstsq(design[keep], points[keep, 2], rcond=None)
        residual = np.abs(points[:, 2] - design @ plane)
        limit = max(tolerance, float(np.percentile(residual, 50)) * 1.5) if _ == 0 else tolerance
        keep = residual <= limit
    return plane, keep


def detect_canopies(
    vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray, dsm_xyz: np.ndarray, cloud_xyz: np.ndarray, cloud_classes: np.ndarray,
    ground_sampler: Callable, settings: dict | None = None, *, resolution: float = 0.1, blocked: Any = None,
) -> tuple[list[dict], list[dict]]:
    """Canopies of one building: ``(modelled, candidates)`` (see module doc).  ``blocked``: footprints of all buildings.

    Each canopy: ``outline`` (local x, y), ``top_z``, ``plane`` (z = a x + b y + c), ``slope_deg``, ``thickness``,
    ``underside_z``, ``clearance_m``, ``area_m2``, ``status`` ("ok" | "candidate"), ``reason``, ``evidence``, ``columns``.
    """
    import shapely

    cfg = canopy_settings(settings)
    if not cfg["enabled"] or dsm_xyz is None or not len(dsm_xyz):
        return [], []
    footprint = roof_footprint(vertices, faces, roles)
    if footprint.is_empty:
        return [], []
    res = float(resolution) if resolution and resolution > 0 else 0.1
    others = blocked if blocked is not None and not blocked.is_empty else footprint
    zone = footprint.buffer(cfg["max_projection_m"], join_style=2).difference(others.buffer(0.15, join_style=2)).difference(footprint.buffer(0.15, join_style=2))
    if zone.is_empty:
        return [], []
    x0, y0, x1, y1 = zone.bounds
    dsm = np.asarray(dsm_xyz, dtype=float)
    near = (dsm[:, 0] >= x0) & (dsm[:, 0] <= x1) & (dsm[:, 1] >= y0) & (dsm[:, 1] <= y1)
    dsm = dsm[near]
    dsm = dsm[np.asarray(shapely.contains_xy(zone, dsm[:, 0], dsm[:, 1]), dtype=bool)] if len(dsm) else dsm
    if len(dsm) < 20:
        return [], []
    above = dsm[:, 2] - _ground(ground_sampler, dsm[:, :2])
    dsm = dsm[(above >= cfg["min_clearance_m"]) & (above <= cfg["max_height_m"])]
    if len(dsm) < 20:
        return [], []
    import scipy.ndimage as ndi

    col = np.round((dsm[:, 0] - x0) / res).astype(int)
    row = np.round((dsm[:, 1] - y0) / res).astype(int)
    mask = np.zeros((int(row.max()) + 1, int(col.max()) + 1), dtype=bool)
    mask[row, col] = True
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)), border_value=0) | mask
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    cloud_xyz = np.asarray(cloud_xyz, dtype=float)
    cloud_classes = np.asarray(cloud_classes)
    modelled: list[dict] = []
    candidates: list[dict] = []
    for region in _regions(mask, x0, y0, res):
        if region.area < cfg["min_area_m2"]:
            continue
        touch = float(region.buffer(0.4).intersection(footprint.boundary).length)
        if touch < cfg["min_touch_m"]:
            continue
        outline = _outline(region, res)
        rect = outline.minimum_rotated_rectangle
        edges = np.linalg.norm(np.diff(np.asarray(rect.exterior.coords)[:, :2], axis=0), axis=1)
        if len(edges) and float(edges.min()) < cfg["min_depth_m"]:
            continue
        inside = np.asarray(shapely.contains_xy(region, dsm[:, 0], dsm[:, 1]), dtype=bool)
        top_points = dsm[inside]
        if len(top_points) < 20:
            continue
        plane, keep = _robust_plane(top_points, cfg["max_plane_rmse_m"])
        if keep.mean() < 0.999:
            # the region without the DSM ramps at its rim (interpolated drop to the ground, a wall face): its main plane only
            sub = np.zeros_like(mask)
            sub[np.round((top_points[keep, 1] - y0) / res).astype(int), np.round((top_points[keep, 0] - x0) / res).astype(int)] = True
            sub = ndi.binary_opening(ndi.binary_closing(sub, structure=np.ones((3, 3))) | sub, structure=np.ones((3, 3)))
            parts = [p for p in _regions(sub, x0, y0, res) if p.area >= cfg["min_area_m2"]]
            if not parts:
                continue
            region = max(parts, key=lambda p: p.area)
            touch = float(region.buffer(0.4).intersection(footprint.boundary).length)
            if touch < cfg["min_touch_m"]:
                continue
            outline = _outline(region, res)
            top_points = top_points[keep & np.asarray(shapely.contains_xy(region.buffer(res), top_points[:, 0], top_points[:, 1]), dtype=bool)]
            if len(top_points) < 20:
                continue
            plane, _keep = _robust_plane(top_points, cfg["max_plane_rmse_m"], iterations=1)
        residual = top_points[:, 2] - np.column_stack((top_points[:, 0], top_points[:, 1], np.ones(len(top_points)))) @ plane
        plane_rmse = float(np.sqrt(np.mean(residual ** 2)))
        inlier_share = float(keep.mean())
        slope = float(math.degrees(math.atan(math.hypot(plane[0], plane[1]))))
        top_z = float(np.median(top_points[:, 2]))
        bx0, by0, bx1, by1 = region.bounds
        pick = (cloud_xyz[:, 0] >= bx0 - 0.5) & (cloud_xyz[:, 0] <= bx1 + 0.5) & (cloud_xyz[:, 1] >= by0 - 0.5) & (cloud_xyz[:, 1] <= by1 + 0.5)
        points, classes = cloud_xyz[pick], cloud_classes[pick]
        within = np.asarray(shapely.contains_xy(region, points[:, 0], points[:, 1]), dtype=bool)
        p_in, c_in = points[within], classes[within]
        ground_in = _ground(ground_sampler, p_in[:, :2])
        surface = np.column_stack((p_in[:, 0], p_in[:, 1], np.ones(len(p_in)))) @ plane if len(p_in) else np.zeros(0)
        top_band = p_in[:, 2] >= surface - 0.4
        roof_share = float(np.isin(c_in[top_band], ROOF_CLASSES).mean()) if top_band.any() else 0.0
        veto_share = float(np.isin(c_in[top_band], VETO_CLASSES).mean()) if top_band.any() else 1.0
        clearance = float(np.median(top_points[:, 2] - _ground(ground_sampler, top_points[:, :2])))
        underside = top_z - cfg["thickness_m"]
        under_band = (p_in[:, 2] > ground_in + 0.5) & (p_in[:, 2] < surface - cfg["thickness_m"] - 0.3)
        # free edges: the outline away from the building; wall-class points below the canopy along them = walls of an annex
        free = outline.exterior.difference(footprint.buffer(0.5, join_style=2))
        free_length = float(free.length)
        wall_share = 0.0
        if free_length > 0.5:
            samples = [free.interpolate(d) for d in np.arange(0.25, free_length, 0.5)]
            strip_pick = np.asarray(shapely.contains_xy(outline.exterior.buffer(0.4), points[:, 0], points[:, 1]), dtype=bool)
            sp, sc = points[strip_pick], classes[strip_pick]
            sg = _ground(ground_sampler, sp[:, :2])
            s_surface = np.column_stack((sp[:, 0], sp[:, 1], np.ones(len(sp)))) @ plane if len(sp) else np.zeros(0)
            wall_points = sp[(sp[:, 2] > sg + 0.5) & (sp[:, 2] < s_surface - cfg["thickness_m"] - 0.3) & np.isin(sc, WALL_CLASSES)]
            if len(samples) and len(wall_points):
                distances = np.asarray([np.hypot(wall_points[:, 0] - s.x, wall_points[:, 1] - s.y) for s in samples])
                wall_share = float(np.mean((distances <= 0.4).sum(axis=1) >= 3))
        low = p_in[(p_in[:, 2] <= ground_in + 0.3) & ~np.isin(c_in, (3, 4, 5, 94, 95))]
        ground_share = 0.0
        if len(low):
            cells = {(int(a), int(b)) for a, b in np.floor(low[:, :2] / 0.5)}
            ground_share = min(1.0, len(cells) * 0.25 / max(region.area, 1e-6))
        column_points = p_in[under_band & np.isin(c_in, COLUMN_CLASSES)]
        columns = _columns(column_points, underside, _ground(ground_sampler, column_points[:, :2]) if len(column_points) else np.zeros(0), cfg) if len(column_points) else []
        evidence = {"roof_share": round(roof_share, 3), "plane_inliers": round(inlier_share, 3), "veto_share": round(veto_share, 3), "plane_rmse_m": round(plane_rmse, 3),
                    "wall_share": round(wall_share, 3), "ground_share": round(ground_share, 3), "touch_m": round(touch, 2),
                    "under_points": int(under_band.sum()), "top_points": int(top_band.sum()), "columns": len(columns)}
        record = {"outline": [[float(x), float(y)] for x, y in np.asarray(outline.exterior.coords)[:-1]], "top_z": round(top_z, 3),
                  "plane": [float(v) for v in plane], "slope_deg": round(slope, 2), "thickness": float(cfg["thickness_m"]),
                  "underside_z": round(underside, 3), "clearance_m": round(clearance, 3), "area_m2": round(float(outline.area), 2),
                  "evidence": evidence, "columns": columns}
        if roof_share < cfg["min_roof_share"] or veto_share > 0.5:
            continue  # a tree, a vehicle, a material pile or a stair: not a building part at all
        if plane_rmse > cfg["max_plane_rmse_m"] or slope > cfg["max_slope_deg"]:
            candidates.append({**record, "status": "candidate", "reason": "top is not one thin plane"})
            continue
        if wall_share > cfg["max_wall_share"]:
            candidates.append({**record, "status": "candidate", "reason": "walls below the free edges (annex outside the footprint?)"})
            continue
        if ground_share < cfg["min_ground_share"] and not columns:
            candidates.append({**record, "status": "candidate", "reason": "free space below not seen (no ground, no supports)"})
            continue
        modelled.append({**record, "status": "ok", "reason": ""})
    return modelled, candidates


def canopy_mesh(outline: list, plane: list, thickness: float) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Closed triangle mesh of a canopy slab: top on its plane (z = a x + b y + c), bottom ``thickness`` lower, side faces."""
    import shapely
    from shapely.geometry import Polygon

    ring = np.asarray(outline, dtype=float)[:, :2]
    polygon = Polygon(ring)
    if not polygon.exterior.is_ccw:
        ring = ring[::-1]
        polygon = Polygon(ring)
    a, b, c = (float(v) for v in plane)
    n = len(ring)
    top = [(float(x), float(y), a * float(x) + b * float(y) + c) for x, y in ring]
    bottom = [(x, y, z - float(thickness)) for x, y, z in top]
    index = {(round(float(x), 6), round(float(y), 6)): i for i, (x, y) in enumerate(ring)}
    triangles: list[tuple[int, int, int]] = []
    for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)):
        corners = [index.get((round(x, 6), round(y, 6))) for x, y in list(triangle.exterior.coords)[:3]]
        if None in corners or len(set(corners)) < 3:
            continue
        p0, p1, p2 = (ring[i] for i in corners)
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) < 0:
            corners = [corners[0], corners[2], corners[1]]
        triangles.append((corners[0], corners[1], corners[2]))  # top, facing up
        triangles.append((corners[0] + n, corners[2] + n, corners[1] + n))  # underside, facing down
    for i in range(n):
        j = (i + 1) % n
        triangles.extend(((i, j + n, j), (i, i + n, j + n)))  # sides facing out (counter-clockwise ring)
    return top + bottom, triangles


def attach_canopies(models: list, dsm_xyz: np.ndarray, cloud: Any, ground_sampler: Callable, config: dict | None, *, resolution: float = 0.1) -> dict:
    """Detect the canopies of every reconstructed building and store them in ``model.heights`` (``canopies`` and
    ``canopy_candidates``, ids ``building-<id>-canopy-<n>`` / ``-canopy-candidate-<n>``).  Never raises; returns counts."""
    import shapely

    cfg = canopy_settings(((config or {}).get("buildings") or {}).get("canopies"))
    counts = {"canopies": 0, "candidates": 0, "columns": 0}
    if not cfg["enabled"] or cloud is None:
        return counts
    usable = [m for m in models if getattr(m, "status", "") != "failed" and len(getattr(m, "faces", ()))]
    footprints = [roof_footprint(m.vertices, m.faces, m.face_roles) for m in usable]
    blocked = shapely.union_all([f for f in footprints if not f.is_empty]) if footprints else None
    xyz, classes = np.asarray(cloud.xyz, dtype=float), np.asarray(cloud.classes) if cloud.classes is not None else np.zeros(len(cloud.xyz), dtype=int)
    for model in usable:
        try:
            found, maybe = detect_canopies(model.vertices, model.faces, model.face_roles, dsm_xyz, xyz, classes, ground_sampler, cfg,
                                           resolution=resolution, blocked=blocked)
        except Exception as exc:  # noqa: BLE001 - a canopy never breaks the building
            model.heights["canopy_error"] = f"{type(exc).__name__}: {exc}"
            continue
        bid = int(model.building_id)
        for index, item in enumerate(found, start=1):
            item["id"] = f"building-{bid}-canopy-{index}"
            for number, column in enumerate(item["columns"], start=1):
                column["id"] = f"{item['id']}-column-{number}"
        for index, item in enumerate(maybe, start=1):
            item["id"] = f"building-{bid}-canopy-candidate-{index}"
        model.heights["canopies"] = found
        model.heights["canopy_candidates"] = maybe
        counts["canopies"] += len(found)
        counts["candidates"] += len(maybe)
        counts["columns"] += sum(len(item["columns"]) for item in found)
    return counts


OPEN_BELOW_MIN_CLEARANCE_M = 2.0   # A building whose wall points end this far above the terrain ...
OPEN_BELOW_MAX_WALL_SHARE = 0.2    # ... on all but this share of its outline is open underneath (walkway roof / canopy)
OPEN_BELOW_TALL_MIN_WIDTH_M = 4.0  # The tall-wall rule below needs a footprint at least this wide (no walkway roof)
OPEN_BELOW_MAX_TALL_SHARE = 0.5   # More of the outline than this carries wall points reaching OPEN_BELOW_MIN_CLEARANCE_M: a house
OPEN_BELOW_TOUCH_M = 1.0           # it becomes a canopy of the building it touches within this distance
OPEN_SLAB_MIN_M = 0.2              # a free-standing open building keeps its roof; its walls end at least this far below it


def open_below(model: Any, xyz: np.ndarray, classes: np.ndarray, ground_sampler: Callable, settings: dict | None = None,
               others: Any = None) -> dict | None:
    """Covered walkway between two buildings: a reconstructed building whose facade points do not reach down to the
    terrain is no closed box to the ground but a roof slab that ends where it is seen.  Along the outline (every 0.5 m)
    wall-class points 0.3 m above the terrain up to 0.5 m below the roof reaching the lower half of that height count as
    a wall; with at most ``OPEN_BELOW_MAX_WALL_SHARE`` of the outline walled, no points standing inside below the roof
    and a clearance of at least ``OPEN_BELOW_MIN_CLEARANCE_M``, the canopy record (see :func:`detect_canopies`) with the
    measured underside (5th percentile of the element points above the terrain) and the columns measured below.
    Outline parts within 0.6 m of ``others`` (the other buildings' footprints: the host's own facade) are not judged.
    None for a normal building (walls down to the ground)."""
    import shapely

    cfg = canopy_settings(settings)
    vertices, faces, roles = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
    footprint = getattr(model, "outline", None) or roof_footprint(vertices, faces, roles)
    if footprint.is_empty or footprint.area < cfg["min_area_m2"]:
        return None
    footprint = max(getattr(footprint, "geoms", [footprint]), key=lambda part: part.area)
    roof = faces[roles == 2]
    if not len(roof):
        return None
    top_z = roof_height_in(vertices, faces, roles, footprint)
    if top_z is None:
        return None
    x0, y0, x1, y1 = footprint.bounds
    pick = (xyz[:, 0] >= x0 - 0.5) & (xyz[:, 0] <= x1 + 0.5) & (xyz[:, 1] >= y0 - 0.5) & (xyz[:, 1] <= y1 + 0.5)
    points, cls = np.asarray(xyz, float)[pick], np.asarray(classes)[pick]
    if len(points) < 20:
        return None
    ground = _ground(ground_sampler, points[:, :2])
    ring_ground = float(np.median(_ground(ground_sampler, np.asarray(footprint.exterior.coords)[:, :2])))
    clearance = top_z - ring_ground
    if clearance < OPEN_BELOW_MIN_CLEARANCE_M + cfg["thickness_m"]:
        return None
    half = ground + 0.5 * (top_z - ground)
    wall_rows = np.isin(cls, WALL_CLASSES) & (points[:, 2] > ground + 0.3) & (points[:, 2] < top_z - 0.5)
    walls, wall_ground = points[wall_rows], ground[wall_rows]
    boundary = footprint.exterior
    samples = [boundary.interpolate(d) for d in np.arange(0.25, boundary.length, 0.5)]
    if others is not None and not others.is_empty:
        near_other = others.buffer(0.6)
        samples = [s for s in samples if not near_other.contains(s)]
    if not samples:
        return None
    walled = tall = 0
    if len(walls):
        from scipy.spatial import cKDTree

        tree = cKDTree(walls[:, :2])
        for sample in samples:
            near = tree.query_ball_point((sample.x, sample.y), 0.4)
            if len(near) < 3:
                continue
            z, base = walls[near, 2], float(np.median(wall_ground[near]))
            span = max(top_z - 0.5 - (base + 0.3), 0.5)
            bins = len(np.unique(np.floor((z - base) / 0.5)))
            # a wall carries the roof: its points reach the upper half below the roof and cover half of the height
            # (a low retaining wall or a parapet below an open walkway roof does not)
            walled += int(float(z.max()) > base + 0.5 * (top_z - base) and bins * 0.5 >= 0.5 * span)
            # Facade points of oblique images are sparse (a gable house on a slope reached 0.18 walled): wall points
            # reaching 2 m above their foot along most of the outline make a facade all the same
            tall += int(len(near) >= 10 and float(z.max()) >= base + OPEN_BELOW_MIN_CLEARANCE_M)
    wall_share = walled / len(samples)
    inside = np.asarray(shapely.contains_xy(footprint.buffer(-0.3), points[:, 0], points[:, 1]), dtype=bool)
    standing = points[inside & (points[:, 2] > ground + 0.5) & (points[:, 2] < half) & ~np.isin(cls, (3, 4, 5))]
    standing_share = len({(int(a), int(b)) for a, b in np.floor(standing[:, :2] / 0.5)}) * 0.25 / max(footprint.area, 1e-6)
    ring = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords[:-1], dtype=float)
    width = float(np.min(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1))) if len(ring) else 0.0
    # A narrow walkway roof between a site wall and a building (2.6 m wide) has tall wall
    # points along its length too - the tall-wall rule only decides for a footprint a house fits in
    tall_house = width >= OPEN_BELOW_TALL_MIN_WIDTH_M and tall / len(samples) > OPEN_BELOW_MAX_TALL_SHARE
    if wall_share > OPEN_BELOW_MAX_WALL_SHARE or tall_house or standing_share > 0.2:
        return None
    within = np.asarray(shapely.contains_xy(footprint, points[:, 0], points[:, 1]), dtype=bool)
    element = points[within & (points[:, 2] > ground + OPEN_BELOW_MIN_CLEARANCE_M) & np.isin(cls, ROOF_CLASSES + WALL_CLASSES)]
    underside = float(np.percentile(element[:, 2], 5)) if len(element) >= 20 else top_z - cfg["thickness_m"]
    thickness = float(min(max(top_z - underside, cfg["thickness_m"]), 1.5))
    under = points[within & (points[:, 2] > ground + 0.5) & (points[:, 2] < top_z - thickness - 0.3) & np.isin(cls, COLUMN_CLASSES)]
    columns = _columns(under, top_z - thickness, _ground(ground_sampler, under[:, :2]), cfg) if len(under) else []
    outline = footprint.simplify(0.05)
    return {"outline": [[float(x), float(y)] for x, y in np.asarray(outline.exterior.coords)[:-1]], "top_z": round(top_z, 3),
            "plane": [0.0, 0.0, round(top_z, 3)], "slope_deg": 0.0, "thickness": round(thickness, 3),
            "underside_z": round(top_z - thickness, 3), "clearance_m": round(clearance - thickness, 3), "area_m2": round(float(outline.area), 2),
            "evidence": {"wall_share": round(wall_share, 3), "standing_share": round(standing_share, 3), "open_below": True,
                         "source_building": int(model.building_id), "columns": len(columns)},
            "columns": columns, "status": "ok", "reason": "open underneath: the facade points end at the roof (walkway roof / canopy)"}


SEEN_GROUND_CLASSES = (2, 11, 73, 83)  # ground, road, sidewalk, path: seen under a roof = no closed building there
SEEN_GROUND_M = 0.3                    # ... within this of the terrain
SEEN_GROUND_SHARE = 0.25               # an open part shows the ground on at least this share of its area


def open_parts(model: Any, xyz: np.ndarray, classes: np.ndarray, ground_sampler: Callable, settings: dict | None = None) -> list[dict]:
    """Covered walkway as part of a building: the parts of a building where the ground is seen under its roof
    inside the facade polygon (0.5 m cells with >= 3 ground / road / sidewalk / path points within ``SEEN_GROUND_M`` of
    the terrain, the roof at least ``OPEN_BELOW_MIN_CLEARANCE_M`` above), closed by 1 m and run to the outline, that
    reach the outline and whose outline there carries no wall down to the ground (the rule of :func:`open_below`).
    Canopy records (outline, top_z, thickness, columns); [] for a closed building."""
    import shapely
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    from samcloud.assistant.quality.outdoor_fit import _raster_roof

    cfg = canopy_settings(settings)
    v, f, r = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
    floor = [Polygon(v[t][:, :2]) for t in f[r == 0]]
    floor = unary_union([p for p in floor if p.is_valid and p.area > 1e-6])
    if floor.is_empty or not (r == 2).any():
        return []
    floor = max(getattr(floor, "geoms", [floor]), key=lambda part: part.area)
    core = floor.buffer(-0.3)
    if core.is_empty:
        return []
    x0, y0, x1, y1 = floor.bounds
    # One bounding-box scan of the cloud per building; the 0.5 m margin is the one open_below picks around a part
    # (a part lies inside the floor), so open_below below runs on this subset with the same points
    pick = (xyz[:, 0] >= x0 - 0.5) & (xyz[:, 0] <= x1 + 0.5) & (xyz[:, 1] >= y0 - 0.5) & (xyz[:, 1] <= y1 + 0.5)
    points, cls = np.asarray(xyz, float)[pick], np.asarray(classes)[pick]
    inside = np.asarray(shapely.contains_xy(core, points[:, 0], points[:, 1]), dtype=bool)
    if not inside.any():
        return []
    ground = _ground(ground_sampler, points[:, :2])
    low = points[inside & (np.abs(points[:, 2] - ground) <= SEEN_GROUND_M) & np.isin(cls, SEEN_GROUND_CLASSES)]
    if len(low) < 3:
        return []
    origin, cell = np.array([x0, y0]), 0.5
    shape = (max(1, int(np.ceil((x1 - x0) / cell))), max(1, int(np.ceil((y1 - y0) / cell))))
    roof = _raster_roof(v, f[r == 2], origin, cell, shape)
    keys, counts = np.unique(np.floor((low[:, :2] - origin) / cell).astype(int), axis=0, return_counts=True)
    boxes = []
    for (i, j), count in zip(keys, counts):
        if count < 3 or not (0 <= i < shape[0] and 0 <= j < shape[1]) or not np.isfinite(roof[i, j]):
            continue
        centre = origin + (np.array((i, j)) + 0.5) * cell
        if roof[i, j] - float(_ground(ground_sampler, centre[None])[0]) >= OPEN_BELOW_MIN_CLEARANCE_M:
            boxes.append(box(*centre - cell / 2, *centre + cell / 2))
    if not boxes:
        return []
    region = unary_union(boxes).buffer(1.0, join_style=2).buffer(-1.0, join_style=2)
    region = region.buffer(1.0, join_style=2).intersection(floor)  # to the outline (the walkway's free edges)
    records = []
    for part in getattr(region, "geoms", [region]):
        if not isinstance(part, Polygon) or part.area < max(cfg["min_area_m2"], 4.0):
            continue
        edge = part.boundary.intersection(floor.boundary.buffer(0.3))
        if edge.length < 1.0:
            continue  # inside a closed building (atrium / skylight): not open to the outside
        seen = sum(1 for b in boxes if part.contains(b.centroid))
        if seen * cell * cell < SEEN_GROUND_SHARE * part.area:
            continue
        single = Model(model, part)
        record = open_below(single, points, cls, ground_sampler, cfg, floor.difference(part.buffer(0.05)))
        if record is None:
            continue
        record["evidence"]["seen_ground_cells"] = int(seen)
        record["reason"] = "open underneath: ground seen below the roof, no walls down to it (walkway roof)"
        records.append(record)
    return records


def roof_height_in(vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray, area: Any) -> float | None:
    """Median height of the upward roof surface over ``area`` (sampled on a 0.5 m grid, at most ~400 points)."""
    import shapely

    from samcloud.assistant.quality.outdoor_geometry import _roof_sampler

    x0, y0, x1, y1 = area.bounds
    step = max(0.5, float(np.sqrt(max(area.area, 1e-6) / 400.0)))
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    xy = xy[np.asarray(shapely.contains_xy(area, xy[:, 0], xy[:, 1]), dtype=bool)]
    if not len(xy):
        xy = np.asarray([area.representative_point().coords[0]])
    z = np.asarray(_roof_sampler(np.asarray(vertices, float), np.asarray(faces, int), np.asarray(roles))(xy), dtype=float)
    z = z[np.isfinite(z)]
    return float(np.median(z)) if len(z) else None


class Model:
    """The roof of ``model`` over ``part`` only, as a model for :func:`open_below` (its outline is ``part``)."""

    def __init__(self, model: Any, part: Any) -> None:
        self.vertices, self.faces, self.face_roles = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
        self.outline = part
        self.building_id = model.building_id
        self.heights = {}


def convert_open_buildings(models: list, cloud: Any, ground_sampler: Callable, config: dict | None) -> tuple[list, dict]:
    """Every building that is open underneath (:func:`open_below`) becomes a canopy of the building it touches
    (``model.heights["canopies"]``: IfcSlab ROOF "Vordach", DXF ``S-BLDG-CANP``, IfcColumn only where columns are
    measured).  Without a touching building it stays its own element, re-extruded from its measured underside instead of
    the terrain (a slab, never a box to the ground).  Returns ``(models, report)``; never raises."""
    import shapely

    report: dict = {"converted": [], "slabs": []}
    cfg = canopy_settings(((config or {}).get("buildings") or {}).get("canopies"))
    if not cfg["enabled"] or cloud is None:
        return models, report
    xyz = np.asarray(cloud.xyz, dtype=float)
    classes = np.asarray(cloud.classes) if cloud.classes is not None else np.zeros(len(xyz), dtype=int)
    usable = [m for m in models if getattr(m, "status", "") != "failed" and len(getattr(m, "faces", ()))]
    outlines = {id(m): roof_footprint(m.vertices, m.faces, m.face_roles) for m in usable}
    kept = list(models)
    for model in usable:  # parts of a building open underneath (samcloud.buildings.reconstruct: heights["open_parts"])
        canopies = list(model.heights.get("canopies") or [])
        for record in model.heights.pop("open_parts", None) or []:
            record["id"] = f"building-{int(model.building_id)}-canopy-{len(canopies) + 1}"
            for number, column in enumerate(record["columns"], start=1):
                column["id"] = f"{record['id']}-column-{number}"
            canopies.append(record)
            report["converted"].append({"building": int(model.building_id), "canopy": record["id"], "area_m2": record["area_m2"],
                                        "top_z": record["top_z"], "thickness": record["thickness"], "columns": len(record["columns"]),
                                        "part": True})
        model.heights["canopies"] = canopies
    for model in usable:
        try:
            others = shapely.union_all([outlines[id(o)] for o in usable if o is not model and not outlines[id(o)].is_empty])
            record = open_below(model, xyz, classes, ground_sampler, cfg, others)
        except Exception as exc:  # noqa: BLE001 - the building stays as built
            report.setdefault("errors", []).append(f"building {model.building_id}: {type(exc).__name__}: {exc}")
            continue
        if record is None:
            continue
        own = outlines[id(model)]
        hosts = [(own.distance(outlines[id(other)]), other) for other in usable if other is not model and other in kept
                 and not outlines[id(other)].is_empty]
        hosts = [item for item in hosts if item[0] <= OPEN_BELOW_TOUCH_M]
        if hosts:
            host = min(hosts, key=lambda item: item[0])[1]
            canopies = list(host.heights.get("canopies") or [])
            # A chain A-B-C (A became B's canopy, now B becomes C's): B's own canopies (A, and its open parts,
            # merged into heights["canopies"] above) move with it, renumbered under the host
            inherited = list(model.heights.pop("canopies", None) or [])
            renamed = {}
            for moved in [record] + inherited:
                old = moved.get("id")
                moved["id"] = f"building-{int(host.building_id)}-canopy-{len(canopies) + 1}"
                renamed[old] = moved["id"]
                for number, column in enumerate(moved.get("columns") or [], start=1):
                    column["id"] = f"{moved['id']}-column-{number}"
                canopies.append(moved)
            host.heights["canopies"] = canopies
            kept.remove(model)
            if inherited:
                for entry in report["converted"]:
                    entry["canopy"] = renamed.get(entry["canopy"], entry["canopy"])
                report.setdefault("moved", []).append({"from": int(model.building_id), "to": int(host.building_id),
                                                       "canopies": len(inherited)})
            report["converted"].append({"building": int(model.building_id), "canopy": record["id"], "area_m2": record["area_m2"],
                                        "top_z": record["top_z"], "thickness": record["thickness"], "columns": len(record["columns"])})
        else:
            # shortcut: a free-standing open roof keeps its own (IfcBuilding) element as a slab from the measured underside;
            # upgrade to an own IfcRoof element when a project shows such a roof without a host building
            from samcloud.buildings.extrude import extrude_lod1
            from shapely.geometry import Polygon

            underside = float(record["underside_z"])
            vertices = np.asarray(model.vertices, dtype=float).copy()
            faces, roles = np.asarray(model.faces, dtype=int), np.asarray(model.face_roles)
            roof_ids = np.unique(faces[roles == 2]) if (roles == 2).any() else np.empty(0, dtype=int)
            if len(roof_ids):
                # the measured roof stays (levels, gables, superstructures): only the walls end at the underside, and
                # never closer than OPEN_SLAB_MIN_M below the roof above them (an eave at the underside height)
                lowest_roof: dict = {}
                for key, z in zip(map(tuple, np.round(vertices[roof_ids, :2], 3)), vertices[roof_ids, 2]):
                    lowest_roof[key] = min(lowest_roof.get(key, np.inf), float(z))
                below = np.flatnonzero(vertices[:, 2] < underside)
                below = below[~np.isin(below, roof_ids)]
                for index in below:
                    cap = lowest_roof.get(tuple(np.round(vertices[index, :2], 3)), np.inf) - OPEN_SLAB_MIN_M
                    vertices[index, 2] = max(float(vertices[index, 2]), min(underside, cap))
                model.vertices = vertices
            else:  # no roof faces: the flat slab of the measured top
                model.vertices, model.faces, model.face_roles = extrude_lod1(Polygon(record["outline"]), record["top_z"], underside)
            model.heights["open_below"] = record
            report["slabs"].append({"building": int(model.building_id), "area_m2": record["area_m2"], "underside_z": record["underside_z"]})
    return kept, report


__all__ = ["DEFAULT_CANOPIES", "attach_canopies", "canopy_mesh", "canopy_settings", "convert_open_buildings", "detect_canopies",
           "open_below", "roof_footprint"]
