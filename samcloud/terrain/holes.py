# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Holes of the final ground surface (labelled TIN): close the small and the explained ones, mark possible structures.

The terrain TIN drops its long triangles across areas without ground points, so the ground surface gets holes
where the drone saw no ground: under buildings (correct, the building model stands there), under parked vehicles,
trees or low objects (wrong: the ground continues under them) and under large unclassified objects several metres
high (a shed, a covered store, a stack: possibly a structure that is not modelled yet).

:func:`close_surface_holes` looks at every enclosed hole of the TIN and at the points of the classified cloud
inside it (height above the hole rim, classes):

* small holes (``small_area_m2``) are always closed;
* holes whose tall points are mostly building classes stay open (the building covers them);
* holes with a large share of tall points that are neither vehicles nor vegetation nor building
  (``structure_*``) stay open and are returned as **structure candidates** (outline, area, height, classes):
  the scene marks them (terrain element parameter ``structure_candidates``, DXF annotation) instead of
  covering a possible building with terrain;
* every other hole up to ``max_close_area_m2`` (vehicles, vegetation, low objects, no data) is closed with
  terrain triangles that use the TIN vertices of the rim, so the mesh stays conforming.

Settings: ``terrain.holes`` of config/drone_outdoor.yaml (defaults :data:`HOLE_DEFAULTS`).
"""
from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely import contains_xy
from shapely.geometry import Polygon

from samcloud.drone import contracts as c

LOGGER = logging.getLogger(__name__)

#: Defaults of ``terrain.holes`` (config/drone_outdoor.yaml); read defensively, the file may lack them.
HOLE_DEFAULTS: dict = {
    "enabled": True,
    "min_hole_m2": 0.05,              # smaller rings are numerical noise of the triangle union
    "small_area_m2": 4.0,             # holes up to this area are always closed
    "max_close_area_m2": 400.0,       # larger holes without a clear reason stay open
    "tall_m": 2.0,                    # points this high above the hole rim are "tall"
    "building_share": 0.4,            # building-class share of the tall points: building, the hole stays open
    "structure_min_area_m2": 10.0,    # structure candidates: at least this area ...
    "structure_min_tall_share": 0.5,  # ... at least this share of the hole's points tall and neither vehicle nor vegetation
    "structure_min_density": 20.0,    # ... and at least this many such tall points per m2 of hole
    "building_classes": [c.BUILDING, c.DOOR, c.WINDOW, c.ROOF_INCLINED, c.ROOF_FLAT],
    # the ground continues under these, however high they are: vehicles, machinery, vegetation, water
    "pass_classes": [91, 151, c.GROUND, c.LOW_VEGETATION, c.MEDIUM_VEGETATION, c.TREE, c.SHRUB, c.TREE_TRUNK, 9],
    "steiner_spacing_m": 1.0,         # interior vertices of a closing patch (larger holes are not one flat fan)
    "simplify_outline_m": 0.05,       # tolerance of the structure-candidate outline
}


def hole_settings(config: Mapping | None) -> dict:
    """``terrain.holes`` merged over :data:`HOLE_DEFAULTS` (a bool switches the whole step)."""
    raw = ((config or {}).get("terrain") or {}).get("holes") if isinstance(config, Mapping) else None
    out = dict(HOLE_DEFAULTS)
    if isinstance(raw, Mapping):
        out.update({k: v for k, v in raw.items() if v is not None})
    elif isinstance(raw, bool):
        out["enabled"] = raw
    return out


def _parts(geometry) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon"]


def surface_union(tin):
    """XY union of all TIN triangles (1e-4 m grid, like the quality check)."""
    vertices = np.asarray(tin.vertices, dtype=float)
    triangles = np.asarray(tin.triangles, dtype=np.int64)
    if len(triangles) == 0:
        return None
    rings = vertices[triangles][:, :, :2]
    polygons = shapely.polygons(np.concatenate([rings, rings[:, :1]], axis=1))
    polygons = polygons[shapely.area(polygons) > 1e-12]
    return shapely.union_all(polygons, grid_size=1e-4)


def surface_holes(tin, min_area_m2: float = 0.05) -> list[Polygon]:
    """Enclosed holes (interior rings) of the TIN surface, largest first."""
    holes = [Polygon(ring) for part in _parts(surface_union(tin)) for ring in part.interiors]
    holes = [h for h in holes if h.is_valid and h.area >= float(min_area_m2)]
    return sorted(holes, key=lambda h: -h.area)


def _points_in(polygon: Polygon, xyz: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xmin, ymin, xmax, ymax = polygon.bounds
    box = (xyz[:, 0] >= xmin) & (xyz[:, 0] <= xmax) & (xyz[:, 1] >= ymin) & (xyz[:, 1] <= ymax)
    index = np.flatnonzero(box)
    if len(index):
        index = index[contains_xy(polygon, xyz[index, 0], xyz[index, 1])]
    return xyz[index], classes[index]


def _rim_vertices(polygon: Polygon, vertices: np.ndarray, tree: cKDTree, tolerance: float = 2e-3) -> tuple[np.ndarray, np.ndarray]:
    """TIN vertex index per rim coordinate (-1 where no vertex lies within ``tolerance``) and the rim XY."""
    rim = np.asarray(polygon.exterior.coords, dtype=float)[:-1, :2]
    distance, index = tree.query(rim)
    index = np.where(distance <= tolerance, index, -1)
    return index.astype(np.int64), rim


def _clean_outline(hole: Polygon, tolerance: float) -> Polygon:
    """Outline of a structure candidate without the pinches and spikes of the triangle rim, simplified."""
    opened = hole.buffer(-0.25, join_style=2).buffer(0.25, join_style=2)
    parts = _parts(opened)
    shape = max(parts, key=lambda p: p.area) if parts else hole
    if shape.area < 0.5 * hole.area:
        shape = hole
    return Polygon(shape.exterior).simplify(tolerance, preserve_topology=True)


def classify_hole(polygon: Polygon, xyz: np.ndarray, classes: np.ndarray, rim_z: float, cfg: dict) -> dict:
    """Verdict of one hole: ``close``, ``building``, ``structure`` or ``open`` plus the evidence used."""
    area = float(polygon.area)
    pts, cls = _points_in(polygon, xyz, classes)
    height = pts[:, 2] - rim_z if len(pts) else np.zeros(0)
    tall = height > float(cfg["tall_m"])
    building = tall & np.isin(cls, np.asarray(cfg["building_classes"], dtype=cls.dtype if len(cls) else np.int64))
    passing = np.isin(cls, np.asarray(cfg["pass_classes"], dtype=cls.dtype if len(cls) else np.int64))
    other_tall = tall & ~building & ~passing
    top = np.unique(cls, return_counts=True) if len(cls) else (np.zeros(0, int), np.zeros(0, int))
    order = np.argsort(-top[1])[:4]
    info = {
        "area_m2": round(area, 2), "points": int(len(pts)), "rim_z": round(float(rim_z), 3),
        "tall_points": int(tall.sum()), "building_points": int(building.sum()), "structure_points": int(other_tall.sum()),
        "classes": {str(int(top[0][i])): int(top[1][i]) for i in order},
    }
    if other_tall.any():
        info["height_m"] = round(float(np.percentile(height[other_tall], 90)), 2)
    if area <= float(cfg["small_area_m2"]):
        info["verdict"], info["reason"] = "close", "small hole"
    elif tall.sum() >= 10 and building.sum() >= float(cfg["building_share"]) * tall.sum():
        info["verdict"], info["reason"] = "building", "tall building points: the building model covers it"
    elif (area >= float(cfg["structure_min_area_m2"]) and len(pts)
          and other_tall.sum() >= float(cfg["structure_min_tall_share"]) * len(pts)
          and other_tall.sum() >= float(cfg["structure_min_density"]) * area):
        info["verdict"], info["reason"] = "structure", "large object several metres high that is no vehicle, tree or building"
    elif area <= float(cfg["max_close_area_m2"]):
        info["verdict"], info["reason"] = "close", "the ground continues under low objects, vehicles or vegetation"
    else:
        info["verdict"], info["reason"] = "open", "large hole without a clear reason"
    return info


def _patch_triangles(polygon: Polygon, rim_index: np.ndarray, rim_xy: np.ndarray, rim_z: np.ndarray, spacing: float,
                     first_new: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangles (global indices) closing ``polygon`` and the new vertices (rim gaps, interior Steiner points).

    The rim vertices are the TIN vertices, so the patch is conforming. Interior points on a grid make larger patches
    follow the rim instead of one flat fan; when Delaunay misses a rim edge the patch falls back to the constrained
    Delaunay triangulation of the rim alone.
    """
    n = len(rim_xy)
    new_xyz: list[np.ndarray] = []
    index = rim_index.copy()
    for k in np.flatnonzero(index < 0):          # rim coordinates without a TIN vertex (noding of the union)
        index[k] = first_new + len(new_xyz)
        new_xyz.append(np.array([rim_xy[k, 0], rim_xy[k, 1], rim_z[k]]))
    rim_xyz = np.column_stack([rim_xy, rim_z])
    rim_edges = {tuple(sorted((k, (k + 1) % n))) for k in range(n)}

    def inside_triangles(points_xy: np.ndarray) -> np.ndarray | None:
        try:
            tri = Delaunay(points_xy).simplices
        except Exception:  # noqa: BLE001 - degenerate input: no Delaunay patch
            return None
        centres = points_xy[tri].mean(axis=1)
        tri = tri[contains_xy(polygon, centres[:, 0], centres[:, 1])]
        edges = {tuple(sorted((int(a), int(b)))) for t in tri for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        return tri if rim_edges <= edges else None

    options: list[np.ndarray] = []
    if spacing > 0 and polygon.area > 4.0 * spacing * spacing:
        xmin, ymin, xmax, ymax = polygon.bounds
        gx, gy = np.meshgrid(np.arange(xmin + spacing / 2, xmax, spacing), np.arange(ymin + spacing / 2, ymax, spacing))
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        if len(grid):
            grid = grid[contains_xy(polygon, grid[:, 0], grid[:, 1])]
            if len(grid):
                clearance = shapely.distance(shapely.points(grid), polygon.exterior)
                grid = grid[clearance >= 0.6 * spacing]
        if len(grid):
            options.append(grid)
    try:  # one interior vertex (pole of inaccessibility): a star instead of slivers between collinear rim vertices
        pole = shapely.polylabel(polygon, tolerance=0.01)
        if polygon.exterior.distance(pole) > 0.05:
            options.append(np.array([[pole.x, pole.y]]))
    except Exception:  # noqa: BLE001
        pass
    options.append(np.zeros((0, 2)))
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for interior in options:
        points = np.vstack([rim_xy, interior])
        tri = inside_triangles(points)
        if tri is None or not len(tri):
            continue
        quality = _min_angle(points, tri)
        if best is None or quality > best[0]:
            best = (quality, tri, interior)
        if quality >= 1.0:
            break
    if best is not None:
        _q, tri, interior = best
        if len(interior):
            from scipy.interpolate import LinearNDInterpolator

            z = LinearNDInterpolator(rim_xy, rim_z)(interior)
            fill = ~np.isfinite(z)
            if fill.any():
                z[fill] = float(np.median(rim_z))
            local = np.vstack([rim_xyz, np.column_stack([interior, z])])
        else:
            local = rim_xyz
    else:   # concave rim that Delaunay cannot follow: constrained Delaunay of the rim polygon
        local = rim_xyz
        pieces = _parts(shapely.constrained_delaunay_triangles(polygon))
        tree = cKDTree(rim_xy)
        rows = []
        for piece in pieces:
            corners = np.asarray(piece.exterior.coords, dtype=float)[:3, :2]
            distance, nearest = tree.query(corners)
            if np.all(distance <= 2e-3) and len(set(nearest.tolist())) == 3:
                rows.append(nearest)
        tri = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
    # local index -> global: rim k -> index[k], interior j -> new vertices after the rim gaps
    mapping = np.concatenate([index, first_new + len(new_xyz) + np.arange(len(local) - n)]).astype(np.int64)
    for row in local[n:]:
        new_xyz.append(row)
    triangles = mapping[np.asarray(tri, dtype=np.int64)]
    return triangles, np.asarray(new_xyz, dtype=float).reshape(-1, 3)


def _min_angle(points: np.ndarray, triangles: np.ndarray) -> float:
    """Smallest interior angle (degrees) of the triangles."""
    p = np.asarray(points, dtype=float)[:, :2][np.asarray(triangles, dtype=np.int64)]
    worst = 180.0
    for k in range(3):
        u = p[:, (k + 1) % 3] - p[:, k]
        v = p[:, (k + 2) % 3] - p[:, k]
        cos = (u * v).sum(axis=1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
        worst = min(worst, float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).min()))
    return worst


def _ccw(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    if not len(triangles):
        return triangles
    a, b, cc = (vertices[triangles[:, k], :2] for k in range(3))
    cross = (b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])
    out = triangles.copy()
    flip = cross < 0
    out[flip] = out[flip][:, [0, 2, 1]]
    return out[np.abs(cross) > 2e-6]


def close_surface_holes(tin, pointset: c.PointSet | None, *, config: Mapping | None = None) -> dict:
    """Close the small / explained holes of ``tin`` in place (terrain triangles) and mark structure candidates.

    The candidates (list of dicts with ``outline`` (local XY), ``area_m2``, ``height_m``, ``rim_z``, ``classes``)
    are stored on the TIN as ``tin.structure_candidates`` and returned in the report.  Never raises: on an error the
    TIN is unchanged and the report carries ``error``.
    """
    cfg = hole_settings(config)
    report: dict = {"enabled": bool(cfg.get("enabled", True)), "holes": 0, "closed": 0, "closed_area_m2": 0.0,
                    "buildings": 0, "structures": 0, "open": 0, "triangles_added": 0}
    tin.structure_candidates = []
    if not report["enabled"] or tin is None or len(getattr(tin, "triangles", ())) == 0:
        return report
    try:
        vertices = np.asarray(tin.vertices, dtype=float)
        holes = surface_holes(tin, float(cfg["min_hole_m2"]))
        report["holes"] = len(holes)
        if not holes:
            return report
        tree = cKDTree(vertices[:, :2])
        xyz = np.asarray(pointset.xyz, dtype=float) if pointset is not None else np.zeros((0, 3))
        classes = np.asarray(pointset.classes) if pointset is not None else np.zeros(0, dtype=np.uint8)
        new_vertices: list[np.ndarray] = []
        new_triangles: list[np.ndarray] = []
        details: list[dict] = []
        candidates: list[dict] = []
        for number, hole in enumerate(holes):
            rim_index, rim_xy = _rim_vertices(hole, vertices, tree)
            _d, nearest = tree.query(rim_xy)
            rim_z = vertices[nearest, 2]
            info = classify_hole(hole, xyz, classes, float(np.median(rim_z)), cfg)
            centre = hole.representative_point()
            info["centre"] = [round(centre.x, 2), round(centre.y, 2)]
            details.append(info)
            verdict = info["verdict"]
            if verdict == "close":
                first_new = len(vertices) + sum(len(v) for v in new_vertices)
                try:
                    tris, extra = _patch_triangles(hole, rim_index, rim_xy, rim_z, float(cfg["steiner_spacing_m"]), first_new)
                except Exception as exc:  # noqa: BLE001 - one hole that cannot be patched stays open
                    info["verdict"], info["reason"] = "open", f"patch failed: {type(exc).__name__}"
                    report["open"] += 1
                    continue
                if not len(tris):
                    info["verdict"], info["reason"] = "open", "no patch triangles"
                    report["open"] += 1
                    continue
                new_vertices.append(extra)
                new_triangles.append(tris)
                report["closed"] += 1
                report["closed_area_m2"] += float(hole.area)
            elif verdict == "building":
                report["buildings"] += 1
            elif verdict == "structure":
                outline = _clean_outline(hole, float(cfg["simplify_outline_m"]))
                candidates.append({
                    "id": f"structure-candidate-{len(candidates) + 1}",
                    "outline": [[round(float(x), 3), round(float(y), 3)] for x, y in np.asarray(outline.exterior.coords)[:-1, :2]],
                    "area_m2": info["area_m2"], "height_m": info.get("height_m"), "rim_z": info["rim_z"],
                    "points": info["structure_points"], "classes": info["classes"], "centre": info["centre"],
                    "reason": info["reason"],
                })
                report["structures"] += 1
            else:
                report["open"] += 1
        if new_triangles:
            all_vertices = np.vstack([vertices, *[v for v in new_vertices if len(v)]]) if any(len(v) for v in new_vertices) else vertices
            patch = _ccw(all_vertices, np.vstack(new_triangles).astype(np.asarray(tin.triangles).dtype))
            tin.vertices = all_vertices
            tin.triangles = np.vstack([np.asarray(tin.triangles), patch])
            tin.labels = np.concatenate([np.asarray(tin.labels), np.full(len(patch), c.TIN_LABELS["terrain"], dtype=np.asarray(tin.labels).dtype)])
            report["triangles_added"] = int(len(patch))
        report["closed_area_m2"] = round(report["closed_area_m2"], 2)
        report["details"] = details[:30]
        report["structure_candidates"] = candidates
        tin.structure_candidates = candidates
    except Exception as exc:  # noqa: BLE001 - the surface is complete without this step (only with holes)
        LOGGER.warning("surface hole check skipped: %s", exc)
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report
