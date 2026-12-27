# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Facade walls on the measured facade, the roof overhang as its own slab.

The LoD2 roof outline comes from the DSM and therefore includes the roof overhang (eaves, verges).  Walls
standing on that outline lie 10-50 cm in front of the real facade.  This module

1. measures, for every outline edge, the offset of the facade behind it: vertical building points below
   the eaves (roof edge minus a clearance), above the terrain, whose normal faces the edge; the dominant
   offset layer is the facade plane (window reveals and attachments are secondary layers);
2. shifts the edges with a measured overhang inward (same directions, straight edges, corners at the
   intersections of the shifted lines) to the facade polygon;
3. extrudes the building with walls on the facade polygon and the roof unchanged over the full outline:
   the band between facade and roof outline becomes a roof slab of ``soffit_thickness_m`` (fascia at the
   roof edge, soffit underneath).  Fascia and soffit faces carry the roof role (2); roof top faces are
   the upward ones.

Everything is behind ``buildings.facade_inset.enabled``; edges without measurable facade keep their wall on
the roof outline.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Polygon

DEFAULT_FACADE_INSET: dict[str, object] = {
    "enabled": False,
    "min_inset_m": 0.05,          # smaller measured overhangs keep the wall on the roof outline
    "max_inset_m": 0.8,           # facade searched at most this far behind the roof outline (larger: canopy)
    "max_outset_m": 0.5,          # ... and at most this far in front of it (the roof plane is then extended to the wall)
    "eave_clearance_m": 0.3,      # facade points end this far below the roof edge (fascia, gutter, eaves)
    "min_height_above_ground_m": 0.5,  # facade points start this far above the terrain (plinth, vegetation)
    "max_normal_z": 0.3,          # facade points: |normal z| below this
    "normal_tolerance_deg": 25.0,  # facade point normals within this of the edge normal
    "corner_margin_m": 0.3,       # points this close to the edge ends are ignored (other facade)
    "min_edge_m": 1.0,            # shorter outline edges keep their position
    "bin_m": 0.02,                # offset histogram bin
    "layer_tolerance_m": 0.08,    # facade points within this of the dominant offset form the facade layer
    "min_points_per_m": 15.0,     # facade layer points per metre of covered edge length
    "min_coverage": 0.3,          # share of the edge length (0.5 m bins) the layer must cover
    "min_wall_height_m": 1.0,     # vertical extent of the layer (p5..p95)
    "rotation_gain": 1.25,        # ... and only when the turned line holds this many times the points of the unturned one
    "max_rotation_deg": 10.0,     # the facade line may turn this much against the roof outline edge (a steeper fit keeps the direction)
    "soffit_thickness_m": 0.2,    # thickness of the roof overhang slab (assumed)
    "min_area_ratio": 0.6,        # facade polygon / roof outline area below this: rejected
    "fold_short_edges": False,    # short unmeasured outline jogs (< min_edge_m) may fold over when a long neighbour moves onto its facade
}
_BOOL_KEYS = ("enabled", "fold_short_edges")

BUILDING_FACADE_CODES = (6, 103, 104)  # building, door, window
_PIECE_NODE_M = 0.002  # cell pieces share exact intersection vertices: a tight node tolerance keeps thin wedges apart


def facade_inset_settings(value: Mapping[str, object] | None) -> dict[str, object]:
    """``buildings.facade_inset`` completed with defaults."""
    result = dict(DEFAULT_FACADE_INSET)
    for key, item in (value or {}).items():
        if key in result:
            result[key] = bool(item) if key in _BOOL_KEYS else float(item)
    return result


def ccw_ring(polygon: Polygon) -> np.ndarray:
    """Open exterior ring (N, 2) in counter-clockwise order."""
    ring = np.asarray(polygon.exterior.coords, dtype=float)[:-1, :2]
    if not polygon.exterior.is_ccw:
        ring = ring[::-1]
    return ring


def _sample_ground(ground_fn: Callable | None, xy: np.ndarray) -> np.ndarray:
    if ground_fn is None or not len(xy):
        return np.full(len(xy), -np.inf)
    try:
        values = np.asarray(ground_fn(xy), dtype=float).reshape(-1)
        if len(values) == len(xy):
            return values
    except Exception:  # noqa: BLE001 - scalar samplers
        pass
    return np.array([float(ground_fn(float(x), float(y))) for x, y in xy], dtype=float)


def plane_roof_function(cells: list[Polygon], heights: Callable[[int, np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Roof height at plan positions: the containing (else nearest) cell's plane, ``heights(cell, xy)``."""
    tree = STRtree(cells)

    def roof(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        result = np.full(len(xy), np.nan)
        if not len(xy) or not cells:
            return result
        points = shapely.points(xy)
        owner = np.full(len(xy), -1, dtype=int)
        pairs = tree.query(points, predicate="intersects")
        owner[pairs[0]] = pairs[1]
        missing = np.flatnonzero(owner < 0)
        if len(missing):
            owner[missing] = np.asarray(tree.query_nearest(points[missing], all_matches=False)[1], dtype=int)
        for cell in np.unique(owner):
            chosen = owner == cell
            result[chosen] = heights(int(cell), xy[chosen])
        return result

    return roof


def measure_facade_offsets(
    ring: np.ndarray,
    xyz: np.ndarray,
    normals: np.ndarray | None,
    classes: np.ndarray | None,
    *,
    ground_fn: Callable | None,
    roof_fn: Callable[[np.ndarray], np.ndarray],
    settings: Mapping[str, object],
    codes: tuple[int, ...] = BUILDING_FACADE_CODES,
) -> tuple[np.ndarray, list[dict]]:
    """Inward facade offsets (m) at the start and end of every edge of the CCW ``ring`` ((N, 2), 0 = keep) and a report."""
    cfg = facade_inset_settings(settings)
    ring = np.asarray(ring, dtype=float)
    count = len(ring)
    offsets = np.zeros((count, 2))
    reports: list[dict] = [{"edge": index, "status": "no points"} for index in range(count)]
    xyz = np.asarray(xyz, dtype=float)
    if normals is None or len(normals) != len(xyz) or count < 3:
        for report in reports:
            report["status"] = "no normals"
        return offsets, reports
    normals = np.asarray(normals, dtype=float)
    keep = np.abs(normals[:, 2]) < float(cfg["max_normal_z"])
    if classes is not None and len(classes) == len(xyz):
        keep &= np.isin(np.asarray(classes), codes)
    outline = Polygon(ring)
    reach = float(cfg["max_inset_m"]) + float(cfg["max_outset_m"]) + 0.05
    keep &= shapely.contains_xy(outline.buffer(float(cfg["max_outset_m"]) + 0.05, join_style=2), xyz[:, 0], xyz[:, 1])
    core = outline.buffer(-reach, join_style=2)
    if not core.is_empty:  # only a band along the outline can hold the facade
        keep[keep] = ~shapely.contains_xy(core, xyz[keep, 0], xyz[keep, 1])
    points, point_normals = xyz[keep], normals[keep]
    if len(points):
        above = points[:, 2] >= _sample_ground(ground_fn, points[:, :2]) + float(cfg["min_height_above_ground_m"])
        points, point_normals = points[above], point_normals[above]
    nxy = point_normals[:, :2]
    nlen = np.linalg.norm(nxy, axis=1)
    nxy = nxy / np.where(nlen > 1e-9, nlen, 1.0)[:, None]
    cos_tol = math.cos(math.radians(float(cfg["normal_tolerance_deg"])))
    margin = float(cfg["corner_margin_m"])
    bin_m = float(cfg["bin_m"])
    tol = float(cfg["layer_tolerance_m"])
    for index in range(count):
        start, end = ring[index], ring[(index + 1) % count]
        vector = end - start
        length = float(np.linalg.norm(vector))
        report = reports[index]
        report["length_m"] = round(length, 3)
        if length < float(cfg["min_edge_m"]) or len(points) == 0:
            report["status"] = "short edge" if length < float(cfg["min_edge_m"]) else "no points"
            continue
        direction = vector / length
        outward = np.array((direction[1], -direction[0]))
        relative = points[:, :2] - start
        along = relative @ direction
        inward = -(relative @ outward)
        chosen = (along >= margin) & (along <= length - margin) & (inward >= -float(cfg["max_outset_m"])) & (inward <= float(cfg["max_inset_m"]))
        chosen &= np.abs(nxy @ outward) >= cos_tol
        if chosen.sum() < 10:
            report["status"] = "no points"
            continue
        candidates = np.flatnonzero(chosen)
        probe = start + np.outer(along[candidates], direction) - 0.05 * outward
        roof_z = roof_fn(probe)
        below = points[candidates, 2] <= roof_z - float(cfg["eave_clearance_m"])
        candidates = candidates[below]
        if len(candidates) < 10:
            report["status"] = "no points below the eaves"
            continue
        values = inward[candidates]
        edges = np.arange(-float(cfg["max_outset_m"]) - 2 * bin_m, float(cfg["max_inset_m"]) + 2 * bin_m, bin_m)
        histogram, _ = np.histogram(values, bins=edges)
        smooth = np.convolve(histogram.astype(float), np.array((0.25, 0.5, 1.0, 0.5, 0.25)), mode="same")
        peak = int(np.argmax(smooth))
        centre = 0.5 * (edges[peak] + edges[peak + 1])
        layer = np.abs(values - centre) <= tol
        if layer.sum() < 10:
            report["status"] = "no facade layer"
            continue
        offset = float(np.median(values[layer]))
        layer = np.abs(values - offset) <= tol
        t_layer = along[candidates]
        slope = 0.0
        max_slope = math.tan(math.radians(float(cfg["max_rotation_deg"])))
        middle = 0.5 * length
        for _round in range(3):  # robust line s = offset + slope * (t - middle): the facade may be slightly rotated
            if layer.sum() < 10:
                break
            design = np.column_stack((np.ones(int(layer.sum())), t_layer[layer] - middle))
            solution, *_ = np.linalg.lstsq(design, values[layer], rcond=None)
            # a fit at the rotation limit mixes two facades (or a corner): the edge keeps its direction
            fitted_slope = float(solution[1]) if abs(float(solution[1])) < max_slope else 0.0
            fitted_offset = float(np.median(values[layer] - fitted_slope * (t_layer[layer] - middle)))
            offset, slope = fitted_offset, fitted_slope
            layer = np.abs(values - (offset + slope * (t_layer - middle))) <= tol
        if slope != 0.0:
            # a turned facade line must explain clearly more points than the edge direction (else it mixes layers)
            flat_offset = float(np.median(values[np.abs(values - centre) <= tol]))
            for _round in range(2):
                flat_layer = np.abs(values - flat_offset) <= tol
                if flat_layer.sum() < 10:
                    break
                flat_offset = float(np.median(values[flat_layer]))
            flat_layer = np.abs(values - flat_offset) <= tol
            if layer.sum() < float(cfg["rotation_gain"]) * flat_layer.sum():
                offset, slope, layer = flat_offset, 0.0, flat_layer
        if layer.sum() < 10:
            report["status"] = "no facade layer"
            continue
        layer_points = points[candidates[layer]]
        layer_along = along[candidates[layer]]
        bins = np.arange(margin, max(length - margin, margin + 1e-6) + 0.5, 0.5)
        hit = np.unique(np.clip(((layer_along - margin) / 0.5).astype(int), 0, max(len(bins) - 2, 0)))
        span_bins = max(1, len(bins) - 1)
        coverage = float(len(hit)) / span_bins
        covered_m = max(0.5, 0.5 * len(hit))
        density = float(layer.sum()) / covered_m
        height = float(np.percentile(layer_points[:, 2], 95) - np.percentile(layer_points[:, 2], 5))
        start_offset, end_offset = offset - slope * middle, offset + slope * middle
        report.update({"offset_m": round(offset, 3), "start_m": round(start_offset, 3), "end_m": round(end_offset, 3),
                       "rotation_deg": round(math.degrees(math.atan(slope)), 2), "points": int(layer.sum()), "coverage": round(coverage, 3),
                       "points_per_m": round(density, 1), "wall_height_m": round(height, 2)})
        minimum = float(cfg["min_inset_m"])
        if coverage < float(cfg["min_coverage"]):
            report["status"] = "low coverage"
        elif density < float(cfg["min_points_per_m"]):
            report["status"] = "sparse"
        elif height < float(cfg["min_wall_height_m"]):
            report["status"] = "low wall"
        elif max(abs(start_offset), abs(end_offset)) < minimum:
            report["status"] = "on outline"
        else:
            # in front of the roof outline (outline too small there) the wall moves out and the roof plane is extended
            limit = float(cfg["max_outset_m"])
            report["status"] = "inset" if min(start_offset, end_offset) >= 0 else "outset"
            offsets[index] = (max(-limit, start_offset), max(-limit, end_offset))
    return offsets, reports


def offset_ring(ring: np.ndarray, offsets: np.ndarray, parallel_deg: float = 15.0) -> np.ndarray:
    """Move every edge of the CCW ``ring`` inward (offsets (N,) or start/end offsets (N, 2)); vertices at the new lines' intersections.

    An edge with nan offsets is closed: its neighbours meet in one corner."""
    ring = np.asarray(ring, dtype=float)
    count = len(ring)
    offsets = np.asarray(offsets, dtype=float)
    if offsets.ndim == 1:
        offsets = np.column_stack((offsets, offsets))
    closed = np.flatnonzero(np.isnan(offsets).any(axis=1))
    corners = {int(index): _corner_beyond(ring, offsets, int(index)) for index in closed}
    offsets = np.nan_to_num(offsets)
    starts, ends = [], []
    for index in range(count):
        first, second = ring[index], ring[(index + 1) % count]
        vector = second - first
        vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        inward = np.array((-vector[1], vector[0]))  # left of a CCW edge
        starts.append(first + inward * offsets[index, 0])
        ends.append(second + inward * offsets[index, 1])
    result = np.empty_like(ring)
    sin_limit = math.sin(math.radians(parallel_deg))
    for index in range(count):
        a0, a1 = starts[index - 1], ends[index - 1]
        b0, b1 = starts[index], ends[index]
        da, db = a1 - a0, b1 - b0
        na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
        cross = float(da[0] * db[1] - da[1] * db[0])
        if na < 1e-9 or nb < 1e-9 or abs(cross) < sin_limit * na * nb:
            result[index] = 0.5 * (a1 + b0)
        else:
            factor = float((b0 - a0)[0] * db[1] - (b0 - a0)[1] * db[0]) / cross
            result[index] = a0 + factor * da
    for index, corner in corners.items():
        if corner is not None:
            result[index] = result[(index + 1) % count] = corner
    return result


def edge_strips(ring: np.ndarray, inner: np.ndarray) -> list[Polygon | None]:
    """Quadrilateral band between every outline edge and its shifted edge (None where it is degenerate)."""
    strips: list[Polygon | None] = []
    count = len(ring)
    for index in range(count):
        following = (index + 1) % count
        quad = Polygon([ring[index], ring[following], inner[following], inner[index]])
        if quad.is_valid and quad.area > 1e-6:
            strips.append(quad)
        else:
            fixed = shapely.make_valid(quad)  # bow tie: the edge crosses the outline (one end in, one end out)
            parts = [part for part in getattr(fixed, "geoms", [fixed]) if isinstance(part, Polygon) and part.area > 1e-6]
            strips.append(shapely.union_all(parts) if parts else None)
    return strips


def _try_polygon(outline: Polygon, ring: np.ndarray, offsets: np.ndarray, settings: Mapping[str, object]) -> tuple[Polygon | None, list[Polygon | None], str]:
    inner = offset_ring(ring, offsets)
    polygon = Polygon(inner)
    if not polygon.is_valid or polygon.is_empty:
        return None, [], "shifted outline is not simple"
    short = float(settings.get("min_edge_m", 1.0))
    for index in range(len(ring)):
        a = ring[(index + 1) % len(ring)] - ring[index]
        b = inner[(index + 1) % len(ring)] - inner[index]
        if float(a @ b) < -1e-9 and float(np.linalg.norm(b)) > 1e-3:
            # a short unmeasured jog of the roof outline (raster staircase at a corner) may fold over when its long neighbour
            # moves onto the facade: allowed as long as the facade polygon stays simple and the band stays covered (below)
            if bool(settings.get("fold_short_edges", False)) and float(np.linalg.norm(a)) < short and not np.any(np.abs(offsets[index]) > 0):
                continue
            return None, [], f"edge {index} flips"
    outside = polygon.difference(outline)
    limit = float(settings.get("max_outset_m", 0.5)) + 0.05
    if not outside.is_empty and not outline.buffer(limit, join_style=2).covers(polygon):
        return None, [], "facade polygon leaves the roof outline too far"
    ratio = polygon.area / max(outline.area, 1e-9)
    if ratio < float(settings.get("min_area_ratio", 0.6)):
        return None, [], f"area ratio {ratio:.2f}"
    strips = edge_strips(ring, inner)
    band = outline.symmetric_difference(polygon)
    union = shapely.union_all([strip for strip in strips if strip is not None]) if any(strip is not None for strip in strips) else Polygon()
    if band.difference(union).area > max(0.01, 0.01 * band.area):
        return None, [], "facade band is not covered by the edge strips"
    return polygon, strips, ""


def _closed_corners(ring: np.ndarray, offsets: np.ndarray, measured: np.ndarray, short_m: float) -> np.ndarray:
    """``offsets`` with every short unmeasured edge that cuts a corner marked closed (nan) where its neighbours meet.

    Two walls moved inward meet in front of the cut corner left between them, and the ring crosses itself there."""
    result = np.array(offsets, dtype=float)
    count = len(ring)
    for index in range(count):
        edge = ring[(index + 1) % count] - ring[index]
        length = float(np.linalg.norm(edge))
        if measured[index] or not 1e-9 < length < short_m or np.isnan(result[[index - 1, (index + 1) % count]]).any():
            continue
        meet = _corner_beyond(ring, result, index)
        if meet is not None and float((meet - ring[index]) @ np.array((-edge[1], edge[0]))) > 0:
            result[index] = np.nan
    return result


def _corner_beyond(ring: np.ndarray, offsets: np.ndarray, index: int) -> np.ndarray | None:
    """Where the moved neighbours of edge ``index`` meet; None unless they form an outer corner of 30 deg or more."""
    count = len(ring)
    lines = []
    for edge in ((index - 1) % count, (index + 1) % count):
        start, end = ring[edge], ring[(edge + 1) % count]
        along = (end - start) / max(float(np.linalg.norm(end - start)), 1e-12)
        inward = np.array((-along[1], along[0]))
        lines.append((start + inward * offsets[edge, 0], end + inward * offsets[edge, 1]))
    (a0, a1), (b0, b1) = lines
    da, db = a1 - a0, b1 - b0
    cross = float(da[0] * db[1] - da[1] * db[0])
    if not cross > 0.5 * float(np.linalg.norm(da)) * float(np.linalg.norm(db)):
        return None
    return a0 + da * float((b0 - a0)[0] * db[1] - (b0 - a0)[1] * db[0]) / cross


def facade_polygon(outline: Polygon, offsets: np.ndarray, settings: Mapping[str, object], priority: np.ndarray | None = None,
                   ) -> tuple[Polygon | None, list[Polygon | None], str, np.ndarray]:
    """Facade polygon of ``outline`` (CCW ring order of ``offsets``), its edge strips, a reason and the offsets used.

    All measured edges are tried first; when they do not give a simple facade polygon the edges are added one by one
    (highest ``priority`` first, e.g. measured points) and an edge is kept only while the polygon stays valid.
    With ``every_edge`` in the settings short cut corners close with the walls beside them and an edge that did not fit is
    tried again after the others.
    """
    ring = ccw_ring(outline)
    offsets = np.asarray(offsets, dtype=float)
    if offsets.ndim == 1:
        offsets = np.column_stack((offsets, offsets))
    measured = np.flatnonzero(np.abs(offsets).max(axis=1) > 0)
    if not len(measured):
        return None, [], "no measured facade offset", np.zeros_like(offsets)
    polygon, strips, reason = _try_polygon(outline, ring, offsets, settings)
    if polygon is not None:
        return polygon, strips, "", offsets
    order = measured[np.argsort(-(np.asarray(priority, dtype=float)[measured] if priority is not None else np.abs(offsets[measured]).max(axis=1)), kind="stable")]
    used = np.zeros_like(offsets)
    best: tuple[Polygon, list[Polygon | None]] | None = None
    every_edge = bool(settings.get("every_edge", False))
    is_measured = np.isin(np.arange(len(ring)), measured)
    chosen, waiting, added = np.zeros_like(offsets), list(order), True
    while waiting and added:
        added = False
        for index in list(waiting):
            trial = chosen.copy()
            trial[index] = offsets[index]
            moved = _closed_corners(ring, trial, is_measured, float(settings.get("min_edge_m", 1.0))) if every_edge else trial
            candidate, candidate_strips, _reason = _try_polygon(outline, ring, moved, settings)
            if candidate is not None:
                chosen, used, best = trial, moved, (candidate, candidate_strips)
                waiting.remove(index)
                added = every_edge
    if best is None:
        return None, [], reason, np.zeros_like(offsets)
    if every_edge and not waiting:
        return best[0], best[1], "", used
    return best[0], best[1], f"partial: {int((np.abs(chosen).max(axis=1) > 0).sum())} of {len(measured)} edges ({reason})", used


def _without_spikes(ring: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    """Remove zero-width spikes (a vertex where the ring turns back on itself) and repeated vertices of an open ring."""
    points = [np.asarray(point, dtype=float) for point in ring]
    changed = True
    while changed and len(points) >= 3:
        changed = False
        for index in range(len(points)):
            previous, current, following = points[index - 1], points[index], points[(index + 1) % len(points)]
            a, b = current - previous, following - current
            if float(np.linalg.norm(a)) <= tolerance:
                points.pop(index)
                changed = True
                break
            cross = float(a[0] * b[1] - a[1] * b[0])
            if abs(cross) <= tolerance * max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-12) and float(a @ b) < 0:
                points.pop(index)
                changed = True
                break
    return np.asarray(points, dtype=float)


def _raise_pieces(pieces: list[tuple[np.ndarray, int, bool]], raised: list[tuple] | None,
                  ) -> list[tuple[np.ndarray, int, bool, tuple[float | None, float | None]]]:
    """Split the pieces by the eave bands (``buildings.eaves``): (ring, parent, slab, (top override, soffit override)).

    ``raised`` holds ``(polygon, top_z, soffit_z)`` (or ``(polygon, top_z)``); ``top_z`` lifts the roof inside the band
    (parapet / raised edge), ``soffit_z`` lowers the underside of overhang pieces (deep fascia at the measured wall top).
    Where bands overlap the highest top and the lowest soffit win.
    """
    state: list[tuple[np.ndarray, int, bool, tuple[float | None, float | None]]] = [(ring, parent, slab, (None, None)) for ring, parent, slab in pieces]
    for entry in raised or ():
        band, top = entry[0], (None if entry[1] is None else float(entry[1]))
        soffit = None if len(entry) < 3 or entry[2] is None else float(entry[2])
        if band is None or band.is_empty or (top is None and soffit is None):
            continue
        following: list[tuple[np.ndarray, int, bool, tuple[float | None, float | None]]] = []

        def add(geometry, parent: int, slab: bool, value: tuple[float | None, float | None]) -> None:
            for part in getattr(geometry, "geoms", [geometry]):
                if isinstance(part, Polygon) and part.area > 1e-3:
                    ring = _without_spikes(ccw_ring(Polygon(part.exterior)))
                    if len(ring) >= 3:
                        following.append((ring, parent, slab, value))

        for ring, parent, slab, (old_top, old_soffit) in state:
            polygon = Polygon(ring)
            if not polygon.intersects(band) or polygon.intersection(band).area <= 1e-3:
                following.append((ring, parent, slab, (old_top, old_soffit)))
                continue
            new_top = top if old_top is None else (old_top if top is None else max(old_top, top))
            new_soffit = soffit if old_soffit is None else (old_soffit if soffit is None else min(old_soffit, soffit))
            add(polygon.intersection(band), parent, slab, (new_top, new_soffit))
            add(polygon.difference(band), parent, slab, (old_top, old_soffit))
        state = following
    return state


def hole_free_parts(polygon: Polygon, depth: int = 0) -> list[Polygon]:
    """``polygon`` cut into parts without holes (a ring-shaped roof cell or overhang band around the inner cells):
    one straight cut through the first hole along the polygon's shorter bounding-box side, recursively.  The ring
    triangulation of the shell sees only exteriors; taking the exterior of a ring would roof over its hole (the
    12.4 m frame cell and the overhang band were triangulated over the whole 1316 m2 outline, 3780 m2 of roof slabs)."""
    from shapely.geometry import LineString
    from shapely.ops import split

    if not polygon.interiors and not polygon.exterior.is_simple:  # a ring whose exterior touches itself: hole made explicit
        fixed = polygon.buffer(0)
        parts = [part for part in getattr(fixed, "geoms", [fixed]) if isinstance(part, Polygon) and part.area > 1e-6]
        if parts and (len(parts) > 1 or parts[0].interiors):
            return [piece for part in parts for piece in hole_free_parts(part, depth + 1)]
    if not polygon.interiors or depth > 32:
        return [polygon]
    hole = Polygon(polygon.interiors[0])
    x, y = hole.representative_point().coords[0]
    x0, y0, x1, y1 = polygon.bounds
    cut = LineString([(x, y0 - 1.0), (x, y1 + 1.0)]) if (x1 - x0) >= (y1 - y0) else LineString([(x0 - 1.0, y), (x1 + 1.0, y)])
    parts = [part for part in split(polygon, cut).geoms if isinstance(part, Polygon) and part.area > 1e-6]
    if len(parts) < 2:
        return [polygon]
    return [piece for part in parts for piece in hole_free_parts(part, depth + 1)]


def _pieces(cells: list[Polygon], facade: Polygon, strips: list[Polygon | None]) -> list[tuple[np.ndarray, int, bool]]:
    """(CCW ring, parent cell, overhang?) of the cells split into facade part and overhang strips."""
    result: list[tuple[np.ndarray, int, bool]] = []

    def add(geometry, parent: int, slab: bool) -> None:
        for part in getattr(geometry, "geoms", [geometry]):
            if isinstance(part, Polygon) and part.area > 1e-3:
                for piece in hole_free_parts(part):  # A frame cell / ring band keeps its hole (no roof over the inner cells)
                    ring = _without_spikes(ccw_ring(Polygon(piece.exterior)))
                    if len(ring) >= 3:
                        result.append((ring, parent, slab))

    band_strips = []
    covered = facade
    for strip in strips:  # disjoint pieces: neighbouring strips may overlap near bow ties
        if strip is None:
            band_strips.append(None)
            continue
        band_strips.append(strip.difference(covered))
        covered = covered.union(strip)
    for index, cell in enumerate(cells):
        add(cell.intersection(facade), index, False)
        for strip in band_strips:
            if strip is not None and not strip.is_empty and strip.intersects(cell):
                add(cell.intersection(strip), index, True)
    outline = shapely.union_all(cells)
    extension = facade.difference(outline)
    if not extension.is_empty:  # walls in front of the roof outline: the nearest cell's roof plane continues to them
        tree = STRtree(cells)
        for part in getattr(extension, "geoms", [extension]):
            if isinstance(part, Polygon) and part.area > 1e-5:
                parent = int(tree.query_nearest(part.representative_point(), all_matches=False)[0]) if len(cells) else 0
                add(part, parent, False)
    return result


SOFFIT_SNAP_M = 0.05  # Soffit heights this close to a wall piece's roof top at the same corner snap onto it


def extrude_overhang(
    cells: list[Polygon],
    top: Callable[[int, float, float], float],
    facade: Polygon,
    strips: list[Polygon | None],
    ground_z: float | Callable,
    *,
    thickness: float,
    max_edge_m: float | None = None,
    raised: list[tuple[Polygon, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed LoD2 shell: walls on ``facade``, the roof over all ``cells`` with the outside band as a slab.

    ``top(cell, x, y)`` is the roof height of partition cell ``cell``.  Every column (cell piece) spans
    [bottom, top]: terrain for pieces inside the facade, ``top - thickness`` for overhang pieces.  Vertical
    faces close the exposed parts between neighbouring columns (walls, steps, fascia, soffit steps).
    ``raised`` bands ``[(polygon, top_z, soffit_z)]`` (``buildings.eaves``) lift the top of the pieces inside them to
    ``top_z`` (parapet / raised roof edge at the measured wall top; raised overhang pieces keep their slab thickness
    below it) or lower the underside of overhang pieces to ``soffit_z`` (deep fascia), see :func:`_raise_pieces`.
    """
    from samcloud.buildings.base import densify_footprint
    from samcloud.buildings.extrude import (
        _ground, _node_points, _orient_outward, _seal_open_edges, _split_ring, _triangulate_ring, _vertex_key, _weld, _xy_key,
    )

    floor_polygon = facade
    if max_edge_m and callable(ground_z):
        floor_polygon = densify_footprint(facade, max_edge_m, ground_z, float(getattr(ground_z, "follow_tol_m", 0.03)))
    pieces = _raise_pieces(_pieces(cells, facade, strips), raised)
    if not pieces:
        raise ValueError("no roof pieces")
    floor_ring = ccw_ring(floor_polygon)
    all_points = list(floor_ring) + [point for ring, _parent, _slab, _top in pieces for point in ring]
    nodes = _node_points(all_points, _PIECE_NODE_M)
    rings = [_split_ring(ring, nodes, _PIECE_NODE_M) for ring, _parent, _slab, _top in pieces]
    floor = _split_ring(floor_ring, nodes, _PIECE_NODE_M)
    vertices: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []
    roles: list[int] = []
    lookup: dict[tuple[int, int, int], int] = {}

    def add(x: float, y: float, z: float) -> int:
        vertex = np.array((x, y, z), dtype=float)
        key = _vertex_key(vertex)
        index = lookup.get(key)
        if index is None:
            index = len(vertices)
            vertices.append(vertex)
            lookup[key] = index
        return index

    def face(a: int, b: int, c: int, role: int) -> None:
        if len({a, b, c}) == 3:
            faces.append((a, b, c))
            roles.append(role)

    def column(piece: int, x: float, y: float) -> tuple[float, float]:
        _ring, parent, slab, (override, soffit) = pieces[piece]
        plane = float(top(parent, x, y))
        high = max(plane, override) if override is not None else plane
        if not slab:
            return _ground(ground_z, x, y), high
        low = high - thickness  # a raised overhang hangs at the raised edge (fascia height follows)
        if soffit is not None:
            low = min(low, soffit)  # deep fascia: the soffit at the measured wall top
        # A soffit a few centimetres off the roof top of a wall piece at the same corner would leave a sliver gap /
        # overlap the vertical faces cannot close (non-manifold shell): it snaps onto that roof top
        near = [z for z in wall_tops.get(_xy_key((x, y)), ()) if abs(z - low) <= SOFFIT_SNAP_M and z < high - 0.05]
        if near:
            low = min(near, key=lambda z: abs(z - low))
        return low, high

    wall_tops: dict[tuple[int, int], list[float]] = defaultdict(list)
    for piece, ring in enumerate(rings):
        if pieces[piece][2]:
            continue
        _r, parent, _slab, (override, _soffit) = pieces[piece]
        for point in ring:
            plane = float(top(parent, float(point[0]), float(point[1])))
            wall_tops[_xy_key(point)].append(max(plane, override) if override is not None else plane)

    node_z: dict[tuple[int, int], set[float]] = defaultdict(set)
    edge_owners: dict[tuple, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    for piece, ring in enumerate(rings):
        ring = [np.asarray(point, dtype=float) for point in ring]
        if len(ring) < 3:
            continue
        intervals = [column(piece, *point) for point in ring]
        for point, (low, high) in zip(ring, intervals, strict=True):
            node_z[_xy_key(point)].update((round(low, 6), round(high, 6)))
        try:
            triangles = _triangulate_ring(ring)
        except ValueError:
            # The noded ring of a thin piece (a parapet frame along the facade) can touch itself; its own ring (the
            # split only inserted nodes) is triangulated instead and mapped onto the noded ring (no roof hole)
            triangles = []
            index_of = {_xy_key(point): position for position, point in enumerate(ring)}
            try:
                original = [np.asarray(point, dtype=float) for point in pieces[piece][0]]
                mapped = [index_of.get(_xy_key(point)) for point in original]
                if None not in mapped:
                    triangles = [(mapped[a], mapped[b], mapped[c]) for a, b, c in _triangulate_ring(original)]
            except ValueError:
                triangles = []
        upper = [add(point[0], point[1], high) for point, (_low, high) in zip(ring, intervals, strict=True)]
        for a, b, c in triangles:
            face(upper[a], upper[b], upper[c], 2)
        if pieces[piece][2]:
            lower = [add(point[0], point[1], low) for point, (low, _high) in zip(ring, intervals, strict=True)]
            for a, b, c in triangles:
                face(lower[a], lower[c], lower[b], 2)
        for position in range(len(ring)):
            first, second = ring[position], ring[(position + 1) % len(ring)]
            key = tuple(sorted((_xy_key(first), _xy_key(second))))
            edge_owners[key].append((piece, first, second))
    floor = [np.asarray(point, dtype=float) for point in floor]
    floor_z = [_ground(ground_z, point[0], point[1]) for point in floor]
    for point, z in zip(floor, floor_z, strict=True):
        node_z[_xy_key(point)].add(round(z, 6))
    floor_indices = [add(point[0], point[1], z) for point, z in zip(floor, floor_z, strict=True)]
    for a, b, c in _triangulate_ring(floor):
        face(floor_indices[a], floor_indices[c], floor_indices[b], 0)

    eps = 1e-4

    def minus(own: tuple[float, float], other: tuple[float, float] | None) -> dict[str, tuple[float, float]]:
        if other is None:
            return {"all": own}
        parts = {}
        if own[0] < other[0] - eps:
            parts["below"] = (own[0], min(own[1], other[0]))
        if own[1] > other[1] + eps:
            parts["above"] = (max(own[0], other[1]), own[1])
        return parts

    def vertical(first: np.ndarray, second: np.ndarray, low_a: float, high_a: float, low_b: float, high_b: float, role: int) -> None:
        length = float(np.linalg.norm(second - first))
        if length < 1e-9:
            return
        extra_b = sorted(z for z in node_z[_xy_key(second)] if low_b + eps < z < high_b - eps)
        extra_a = sorted((z for z in node_z[_xy_key(first)] if low_a + eps < z < high_a - eps), reverse=True)
        profile = [(0.0, low_a), (length, low_b), *((length, z) for z in extra_b), (length, high_b), (0.0, high_a), *((0.0, z) for z in extra_a)]
        cleaned: list[tuple[float, float]] = []
        for item in profile:
            if not cleaned or abs(item[0] - cleaned[-1][0]) > 1e-9 or abs(item[1] - cleaned[-1][1]) > eps:
                cleaned.append(item)
        if len(cleaned) > 1 and abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-9 and abs(cleaned[0][1] - cleaned[-1][1]) <= eps:
            cleaned.pop()
        if len(cleaned) < 3:
            return
        local = [np.asarray(item, dtype=float) for item in cleaned]
        direction = (second - first) / length
        try:
            triangles = _triangulate_ring(local)
        except ValueError:
            return
        indices = [add(*(first + direction * item[0]), item[1]) for item in local]
        for a, b, c in triangles:
            face(indices[a], indices[b], indices[c], role)

    for owners in edge_owners.values():
        if len(owners) > 2:
            owners = owners[:2]
        piece, first, second = owners[0]
        columns_a = [column(item[0], *first) for item in owners]
        columns_b = [column(item[0], *second) for item in owners]
        for slot, (owner, _f, _s) in enumerate(owners):
            other = 1 - slot if len(owners) == 2 else None
            parts_a = minus(columns_a[slot], columns_a[other] if other is not None else None)
            parts_b = minus(columns_b[slot], columns_b[other] if other is not None else None)
            role = 2 if pieces[owner][2] else 1
            for name in set(parts_a) | set(parts_b):
                if name in parts_a and name in parts_b:
                    low_a, high_a = parts_a[name]
                    low_b, high_b = parts_b[name]
                elif name in parts_a:  # the part closes before the second end
                    low_a, high_a = parts_a[name]
                    low_b = high_b = columns_b[slot][1] if name == "above" else columns_b[slot][0]
                else:
                    low_b, high_b = parts_b[name]
                    low_a = high_a = columns_a[slot][1] if name == "above" else columns_a[slot][0]
                if max(high_a - low_a, high_b - low_b) <= eps:
                    continue
                vertical(first, second, low_a, high_a, low_b, high_b, role)
    vertices_array, faces_array, roles_array = _weld(vertices, faces, roles)
    faces_array = _orient_outward(vertices_array, faces_array)
    vertices_array, faces_array, roles_array = _seal_open_edges(vertices_array, faces_array, roles_array)
    return vertices_array, _orient_outward(vertices_array, faces_array), roles_array


def roof_top_mask(vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray, min_normal_z: float = 0.05) -> np.ndarray:
    """Roof faces (role 2) that face upward: the roof surface without fascia and soffit."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    roles = np.asarray(roles)
    if not len(faces):
        return np.zeros(0, dtype=bool)
    normal = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    length = np.linalg.norm(normal, axis=1)
    nz = normal[:, 2] / np.where(length > 1e-12, length, 1.0)
    return (roles == 2) & (nz > min_normal_z)


__all__ = [
    "BUILDING_FACADE_CODES", "DEFAULT_FACADE_INSET", "ccw_ring", "edge_strips", "extrude_overhang", "facade_inset_settings",
    "facade_polygon", "measure_facade_offsets", "offset_ring", "plane_roof_function", "roof_top_mask",
]
