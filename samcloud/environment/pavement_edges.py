# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Conservative clean-up for classified road, sidewalk and path outlines.

The classifier remains the source of truth.  This module only removes geometry smaller
than configured artefact thresholds and never displaces a boundary farther than the
configured limit.  Curb axes protect real traffic islands and are preferred snap lines.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.validation import make_valid

from samcloud.drone import contracts as c


EDGE_CLEAN_DEFAULTS: dict = {
    "enabled": True,
    "sliver_area_m2": 0.25,
    "sliver_width_m": 0.15,
    "island_max_area_m2": 1.0,
    "curb_snap_m": 0.12,
    "curb_bound_m": 0.10,
    "line_tolerance_m": 0.05,
    "max_boundary_shift_m": 0.25,
    "min_width_m": {"sidewalk": 1.0, "path": 0.8},
    "narrow_action": "widen",  # widen | merge
    "gap_tolerance_m": 0.10,
}

_PRIORITY = ("sidewalk", "road", "path")
_EPS = 1e-9


def edge_clean_settings(config: Mapping | None) -> dict:
    """Return ``pavement.edge_clean`` merged over conservative defaults."""
    settings = dict(EDGE_CLEAN_DEFAULTS)
    settings["min_width_m"] = dict(EDGE_CLEAN_DEFAULTS["min_width_m"])
    node = (config or {}).get("pavement", {}) if isinstance(config, Mapping) else {}
    raw = node.get("edge_clean", {}) if isinstance(node, Mapping) else {}
    if isinstance(raw, Mapping):
        settings.update({key: value for key, value in raw.items() if value is not None})
        if isinstance(raw.get("min_width_m"), Mapping):
            settings["min_width_m"].update(raw["min_width_m"])
    return settings


def _explode(geometry) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if hasattr(geometry, "geoms"):
        return [part for geom in geometry.geoms for part in _explode(geom)]
    return []


def _copy(item: c.PavementPolygon, polygon: Polygon) -> c.PavementPolygon:
    return c.PavementPolygon(pavement_id=item.pavement_id, kind=item.kind, polygon=polygon,
                             evidence=item.evidence, status=item.status, reason=item.reason)


def _curb_geometry(curbs: Iterable) -> object | None:
    lines: list[LineString] = []
    for curb in curbs or ():
        if isinstance(curb, LineString):
            line = curb
        else:
            points = getattr(curb, "points", curb)
            try:
                xy = np.asarray(points, dtype=float)
            except (TypeError, ValueError):
                continue
            line = LineString(xy[:, :2]) if xy.ndim == 2 and len(xy) >= 2 else LineString()
        if not line.is_empty and line.length > _EPS:
            lines.append(line)
    return unary_union(lines) if lines else None


def _curb_bounded(polygon: Polygon, curbs, tolerance: float) -> bool:
    """Whether a curb follows enough of an island boundary to make it intentional."""
    if curbs is None or curbs.is_empty or polygon.boundary.length <= _EPS:
        return False
    followed = polygon.boundary.buffer(max(tolerance, 1e-4)).intersection(curbs).length
    return followed >= 0.45 * polygon.boundary.length


def _within_shift(source: Polygon, candidate: Polygon, maximum: float) -> bool:
    if candidate.is_empty or not candidate.is_valid:
        return False
    return source.boundary.hausdorff_distance(candidate.boundary) <= maximum + 1e-9


def _regularise(poly: Polygon, cfg: Mapping, curbs) -> Polygon:
    """Remove sub-threshold spikes, simplify raster stair-steps, then snap to curbs."""
    original = poly
    maximum = max(0.0, float(cfg["max_boundary_shift_m"]))
    width = max(0.0, float(cfg["sliver_width_m"]))
    # Opening removes an attached needle without changing a normal narrow path itself.
    if width > 0.0 and _minimum_width(poly) >= 2.0 * width:
        radius = min(width / 2.0, maximum)
        opened = poly.buffer(-radius, join_style="mitre", mitre_limit=2.0).buffer(radius, join_style="mitre", mitre_limit=2.0)
        parts = _explode(make_valid(opened))
        if len(parts) == 1 and _within_shift(original, parts[0], maximum):
            poly = parts[0]
    tolerance = min(max(0.0, float(cfg["line_tolerance_m"])), maximum)
    if tolerance > 0.0:
        simple = poly.simplify(tolerance, preserve_topology=True)
        parts = _explode(make_valid(simple))
        if len(parts) == 1 and _within_shift(original, parts[0], maximum):
            poly = parts[0]
    snap = min(max(0.0, float(cfg["curb_snap_m"])), maximum)
    if curbs is not None and not curbs.is_empty and snap > 0.0:
        shell = _snap_ring(np.asarray(poly.exterior.coords), curbs, snap)
        holes = [_snap_ring(np.asarray(ring.coords), curbs, snap) for ring in poly.interiors]
        candidate = Polygon(shell, holes)
        parts = _explode(make_valid(candidate))
        if len(parts) == 1 and _within_shift(original, parts[0], maximum):
            poly = parts[0]
    return poly


def _snap_ring(coords: np.ndarray, target, tolerance: float) -> np.ndarray:
    snapped = coords.copy()
    for index, point in enumerate(coords):
        # A Point is portable across supported Shapely versions.
        p = Point(point)
        near = nearest_points(p, target)[1]
        if p.distance(near) <= tolerance:
            snapped[index] = near.coords[0]
    return snapped


def _minimum_width(poly: Polygon) -> float:
    rect = poly.minimum_rotated_rectangle
    coords = np.asarray(rect.exterior.coords, dtype=float)
    if len(coords) < 5:
        return 0.0
    lengths = np.hypot(*(np.diff(coords, axis=0).T))
    positive = lengths[lengths > _EPS]
    return float(positive.min()) if len(positive) else 0.0


def _fill_small_holes(item: c.PavementPolygon, cfg: Mapping, curbs) -> tuple[c.PavementPolygon, int]:
    maximum = float(cfg["island_max_area_m2"])
    bound = float(cfg["curb_bound_m"])
    holes = []
    filled = 0
    for ring in item.polygon.interiors:
        hole = Polygon(ring)
        if hole.area <= maximum and not _curb_bounded(hole, curbs, bound):
            filled += 1
        else:
            holes.append(ring.coords)
    return _copy(item, Polygon(item.polygon.exterior.coords, holes)), filled


def _host_for_island(island: c.PavementPolygon, items: Sequence[c.PavementPolygon], cfg: Mapping):
    distance = float(cfg["gap_tolerance_m"])
    candidates = []
    for index, host in enumerate(items):
        if host is island or host.kind == island.kind:
            continue
        outer = Polygon(host.polygon.exterior.coords)
        contains = outer.contains(island.polygon.representative_point())
        if contains or host.polygon.distance(island.polygon) <= distance:
            score = (-int(contains), _PRIORITY.index(host.kind) if host.kind in _PRIORITY else len(_PRIORITY), -host.polygon.distance(island.polygon))
            candidates.append((score, index))
    return min(candidates, default=(None, None))[1]


def _merge_island(host: c.PavementPolygon, island: c.PavementPolygon) -> c.PavementPolygon:
    holes = []
    point = island.polygon.representative_point()
    removed_hole = False
    for ring in host.polygon.interiors:
        hole = Polygon(ring)
        if hole.contains(point):
            removed_hole = True
        else:
            holes.append(ring.coords)
    if removed_hole:
        return _copy(host, Polygon(host.polygon.exterior.coords, holes))
    parts = _explode(make_valid(unary_union([host.polygon, island.polygon])))
    return _copy(host, parts[0]) if len(parts) == 1 else host


def _give_overlaps_to_priority(items: list[c.PavementPolygon]) -> list[c.PavementPolygon]:
    """Resolve overlaps without creating gaps: one exact boundary belongs to both surfaces."""
    result: list[c.PavementPolygon] = []
    covered = None
    order = {kind: index for index, kind in enumerate(_PRIORITY)}
    for item in sorted(items, key=lambda x: order.get(x.kind, len(order))):
        geometry = item.polygon if covered is None else item.polygon.difference(covered)
        for part in _explode(make_valid(geometry)):
            result.append(_copy(item, part))
        covered = unary_union([covered, geometry]) if covered is not None else geometry
    return result


def _close_neighbour_gaps(items: list[c.PavementPolygon], tolerance: float) -> list[c.PavementPolygon]:
    """Give a sub-threshold gap to the higher-priority touching surface."""
    if tolerance <= 0.0:
        return items
    order = {kind: index for index, kind in enumerate(_PRIORITY)}
    result = list(items)
    for left in range(len(result)):
        for right in range(left + 1, len(result)):
            a, b = result[left], result[right]
            if a.kind == b.kind or a.polygon.distance(b.polygon) > tolerance:
                continue
            combined = unary_union([a.polygon, b.polygon])
            radius = tolerance / 2.0 + 1e-9
            closed = combined.buffer(radius, join_style="mitre", mitre_limit=2.0).buffer(-radius, join_style="mitre", mitre_limit=2.0)
            pieces = _explode(make_valid(closed.difference(combined)))
            for piece in pieces:
                rim = piece.buffer(1e-6)
                if not rim.intersects(a.polygon) or not rim.intersects(b.polygon):
                    continue
                target = left if order.get(a.kind, len(order)) <= order.get(b.kind, len(order)) else right
                chosen = result[target]
                merged = unary_union([chosen.polygon, piece])
                parts = _explode(make_valid(merged))
                if len(parts) == 1:
                    result[target] = _copy(chosen, parts[0])
    return result


def clean_pavement_edges(
    polygons: Sequence[c.PavementPolygon],
    *,
    config: Mapping | None = None,
    curbs: Iterable = (),
    report: dict | None = None,
) -> list[c.PavementPolygon]:
    """Clean classified pavement boundaries while preserving their measured location.

    Small holes and islands are absorbed unless a curb follows the island.  Straight
    raster edges are simplified and snapped to nearby curbs.  Narrow sidewalks and
    paths are widened within ``max_boundary_shift_m`` or merged into their neighbour.
    Finally, overlaps are assigned by surface priority so neighbouring surfaces have a
    single shared boundary.
    """
    cfg = edge_clean_settings(config)
    stats = {"enabled": bool(cfg["enabled"]), "slivers_removed": 0, "islands_merged": 0,
             "holes_filled": 0, "narrow_widened": 0, "narrow_merged": 0, "curb_snapped": 0}
    if not cfg["enabled"]:
        if report is not None:
            report.update(stats)
        return list(polygons)
    curb_geom = _curb_geometry(curbs)
    items = [_copy(item, part) for item in polygons for part in _explode(make_valid(item.polygon)) if part.area > _EPS]
    # Tiny polygons inside another surface are classification islands, not separate paving.
    removed: set[int] = set()
    for index, item in enumerate(items):
        if item.polygon.area > float(cfg["island_max_area_m2"]) or _curb_bounded(item.polygon, curb_geom, float(cfg["curb_bound_m"])):
            continue
        host_index = _host_for_island(item, items, cfg)
        if host_index is not None:
            items[host_index] = _merge_island(items[host_index], item)
            removed.add(index)
            stats["islands_merged"] += 1
        elif item.polygon.area <= float(cfg["sliver_area_m2"]):
            removed.add(index)
            stats["slivers_removed"] += 1
    items = [item for index, item in enumerate(items) if index not in removed]
    cleaned: list[c.PavementPolygon] = []
    for item in items:
        before = item.polygon
        item, filled = _fill_small_holes(item, cfg, curb_geom)
        stats["holes_filled"] += filled
        after = _regularise(item.polygon, cfg, curb_geom)
        if curb_geom is not None and after.boundary.distance(curb_geom) < before.boundary.distance(curb_geom):
            stats["curb_snapped"] += 1
        if before.area - after.area >= float(cfg["sliver_area_m2"]):
            stats["slivers_removed"] += 1
        cleaned.append(_copy(item, after))
    items = cleaned
    # Keep useful paths and sidewalks readable.  The buffer is capped by the classified-boundary limit.
    action = str(cfg["narrow_action"]).lower()
    widths = cfg.get("min_width_m", {})
    removed = set()
    for index, item in enumerate(items):
        minimum = float(widths.get(item.kind, 0.0)) if isinstance(widths, Mapping) else 0.0
        width = _minimum_width(item.polygon)
        if minimum <= 0.0 or width + 1e-8 >= minimum:
            continue
        host_index = _host_for_island(item, items, cfg)
        if action == "merge" and host_index is not None:
            items[host_index] = _copy(items[host_index], unary_union([items[host_index].polygon, item.polygon]))
            removed.add(index)
            stats["narrow_merged"] += 1
            continue
        grow = min((minimum - width) / 2.0, float(cfg["max_boundary_shift_m"]))
        if grow > 0.0:
            # Round buffer corners keep every point within ``grow`` of the classified outline.
            candidate = item.polygon.buffer(grow)
            parts = _explode(make_valid(candidate))
            if len(parts) == 1 and _within_shift(item.polygon, parts[0], float(cfg["max_boundary_shift_m"])):
                items[index] = _copy(item, parts[0])
                stats["narrow_widened"] += 1
    items = [item for index, item in enumerate(items) if index not in removed]
    items = _close_neighbour_gaps(items, float(cfg["gap_tolerance_m"]))
    items = _give_overlaps_to_priority(items)
    if report is not None:
        report.update(stats)
    return items
