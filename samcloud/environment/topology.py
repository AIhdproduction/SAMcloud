# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Topological clean-up of neighbouring surfaces: the curb is the master breakline.

Functions accept shapely polygons or ``PavementPolygon`` objects (snapping keeps the type).
"""
from __future__ import annotations

from dataclasses import replace
import logging
from collections.abc import Iterable, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.validation import make_valid

from samcloud.drone import contracts as c

LOGGER = logging.getLogger(__name__)

#: Priority of surfaces when they overlap (highest first).
PRIORITY_ORDER = ("curb", "sidewalk", "road", "path", "lawn")
_MIN_AREA = 1e-9
_EPS = 1e-12


def _explode(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_explode(g))
        return out
    return []


def _as_polygon(item) -> Polygon:
    value = item.polygon if isinstance(item, c.PavementPolygon) else item
    return value if value is not None else Polygon()


def _as_line(item) -> LineString:
    if item is None:
        return LineString()
    if isinstance(item, c.CurbAxis):
        points = np.asarray(item.points, dtype=float) if item.points is not None else np.empty((0, 2))
        return LineString(points[:, :2]) if points.ndim == 2 and len(points) >= 2 else LineString()
    if isinstance(item, (LineString, MultiLineString)):
        return shapely.force_2d(item)
    return LineString(np.asarray(item)[:, :2])


def _clean(geom) -> list[Polygon]:
    if geom is None:
        return []
    return [p for p in _explode(make_valid(geom)) if p.area > _MIN_AREA]


def _polygonal_union(items: Iterable) -> Polygon:
    """Return only valid polygonal area, never a GeometryCollection."""
    parts = [part for item in items for part in _clean(_as_polygon(item))]
    return unary_union(parts) if parts else Polygon()


def _snap_ring(coords: np.ndarray, target, tolerance: float) -> np.ndarray:
    pts = shapely.points(coords)
    dist = shapely.distance(pts, target)
    move = dist <= tolerance
    out = coords.copy()
    if move.any():
        near = shapely.shortest_line(pts[move], target)
        out[move] = shapely.get_coordinates(shapely.get_point(near, 1)).reshape(-1, 2)
    return out


def _snap_polygon(poly: Polygon, target, tolerance: float, max_segment: float) -> Polygon:
    if poly is None or poly.is_empty or target is None or target.is_empty:
        return Polygon()
    dense = shapely.segmentize(poly, max_segment)
    shell = _snap_ring(np.asarray(dense.exterior.coords), target, tolerance)
    holes = [_snap_ring(np.asarray(r.coords), target, tolerance) for r in dense.interiors]
    return Polygon(shell, holes)


def snap_to_breakline(polygons: Iterable, breaklines: Iterable, *, tolerance: float = 0.01,
                      max_segment: float = 0.25) -> list:
    """Snap polygon boundaries onto the curb breaklines.

    Both are densified (``max_segment``); every polygon vertex closer than ``tolerance`` to a
    breakline (XY of curb axes, LineStrings or (M,>=2) arrays) is moved to its nearest point on
    that line, so neighbouring road/sidewalk polygons end up sharing the curb line. The result is
    repaired with make_valid. Same element type in and out; a polygon that splits yields several.
    """
    lines = [line for b in breaklines if (line := _as_line(b)) is not None and not line.is_empty and line.length > _EPS]
    items = list(polygons)
    if not lines:
        return items
    target = unary_union([shapely.segmentize(ln, max_segment) for ln in lines])
    out: list = []
    for item in items:
        poly = _as_polygon(item)
        if poly.is_empty:
            continue
        snapped = _snap_polygon(poly, target, tolerance, max_segment)
        parts = _clean(snapped)
        if isinstance(item, c.PavementPolygon):
            for k, part in enumerate(parts):
                out.append(c.PavementPolygon(
                    pavement_id=item.pavement_id, kind=item.kind, polygon=part,
                    evidence=item.evidence, status=item.status,
                    reason=item.reason if k == 0 else (item.reason or "split by snapping"),
                ))
        else:
            out.extend(parts)
    return out


def _gap_pieces(union_geom, tolerance: float) -> list[Polygon]:
    """Pieces of ``closing(union, tolerance) - union``: gaps narrower than ``tolerance``."""
    r = tolerance / 2.0 + 1e-9
    closed = union_geom.buffer(r, join_style="mitre", mitre_limit=2.0).buffer(-r, join_style="mitre", mitre_limit=2.0)
    return [p for p in _explode(closed.difference(union_geom)) if p.area > _MIN_AREA]


def resolve_overlaps(
    polygons_by_priority: Sequence[Iterable],
    *,
    gap_tolerance: float = 0.05,
) -> list[list[Polygon]]:
    """Resolve overlaps and close narrow gaps between groups of polygons.

    ``polygons_by_priority`` is a sequence of polygon groups, highest priority first (see
    ``PRIORITY_ORDER``: curb buffer > sidewalk > road > path > lawn). Every group loses the area
    covered by higher-priority groups. Gaps narrower than ``gap_tolerance`` that touch at least
    two groups are given to the neighbour with the longest shared edge. Returns one polygon list
    per input group, in the same order.
    """
    materialised = [list(g) for g in polygons_by_priority]
    groups = [_polygonal_union(group) for group in materialised]
    resolved: list = []
    covered = Polygon()
    for geom in groups:
        geom = _polygonal_union([geom])
        cut = geom.difference(covered) if not covered.is_empty else geom
        cut = _polygonal_union([cut])
        resolved.append(cut)
        covered = _polygonal_union([covered, cut]) if not cut.is_empty else covered
    if gap_tolerance > 0 and not covered.is_empty:
        for piece in _gap_pieces(covered, gap_tolerance):
            ring = piece.buffer(1e-6)
            lengths = [0.0 if g.is_empty or g.boundary is None else float(ring.intersection(g.boundary).length)
                       for g in resolved]
            if sum(1 for ln in lengths if ln > 1e-4) < 2:
                continue
            best = int(np.argmax(lengths))
            resolved[best] = _polygonal_union([resolved[best], piece])
    return [_clean(g) for g in resolved]


def absorb_slivers(
    groups: Sequence[Iterable],
    min_width: float,
    *,
    names: Sequence[str] | None = None,
    min_piece_area: float = 0.05,
) -> tuple[list[list[Polygon]], dict[str, int]]:
    """Merge or drop parts narrower than ``min_width`` (measured with a negative buffer).

    For every group the pieces removed by an opening of radius ``min_width / 2`` are slivers when they
    are larger than ``min_piece_area`` (smaller ones are only rounded corners).  A sliver is given to
    the other group with the longest shared edge (at least 0.1 m); without such a neighbour it is dropped
    and the area falls back to terrain.  Returns the new groups and the sliver count per group name.
    """
    unions = [_polygonal_union(g) for g in groups]
    label = list(names) if names is not None else [str(i) for i in range(len(unions))]
    counts: dict[str, int] = {}
    radius = float(min_width) / 2.0
    for index, geom in enumerate(unions):
        if geom.is_empty or radius <= 0:
            continue
        opened = geom.buffer(-radius).buffer(radius)
        pieces = [p for p in _explode(make_valid(geom.difference(opened))) if p.area >= min_piece_area]
        for piece in pieces:
            if piece.area >= min_piece_area and piece.minimum_rotated_rectangle.area > 0:
                ring = piece.buffer(1e-3)
                best, length = -1, 0.1
                for other, ogeom in enumerate(unions):
                    if other == index or ogeom.is_empty:
                        continue
                    shared = float(ring.intersection(ogeom.boundary).length) / 2.0
                    if shared >= length:
                        best, length = other, shared
                unions[index] = _polygonal_union([unions[index].difference(piece)])
                if best >= 0:
                    unions[best] = _polygonal_union([unions[best], piece])
                counts[label[index]] = counts.get(label[index], 0) + 1
    return [_clean(g) for g in unions], counts


def _union(polys: Iterable) -> Polygon:
    return _polygonal_union(polys)


def gap_overlap_report(polys_a: Iterable, polys_b: Iterable, *, region=None, tolerance: float = 0.05,
                       max_cm2: float = 1.0) -> dict:
    """Overlap and gap between two polygon groups.

    ``overlap_m2`` = area of A intersect B. ``gap_m2`` = area of slivers narrower than
    ``tolerance`` that lie between A and B (closing of A+B minus A+B, touching both). ``region``
    optionally clips everything. ``ok`` is True when gap + overlap < ``max_cm2`` cm2 and all
    geometry is valid.
    """
    pa, pb = list(polys_a), list(polys_b)
    valid_a = all(_as_polygon(p).is_valid for p in pa)
    valid_b = all(_as_polygon(p).is_valid for p in pb)
    a, b = _union(pa), _union(pb)
    if region is not None:
        a, b = a.intersection(region), b.intersection(region)
    overlap = float(a.intersection(b).area)
    gap = 0.0
    if not a.is_empty and not b.is_empty:
        both = unary_union([a, b])
        for piece in _gap_pieces(both, tolerance):
            ring = piece.buffer(1e-6)
            if ring.intersects(a) and ring.intersects(b) and (
                ring.intersection(a.boundary).length > 1e-4 and ring.intersection(b.boundary).length > 1e-4
            ):
                gap += piece.area if region is None else piece.intersection(region).area
    return {
        "overlap_m2": overlap,
        "gap_m2": float(gap),
        "overlap_cm2": overlap * 1e4,
        "gap_cm2": float(gap) * 1e4,
        "is_valid_a": bool(valid_a),
        "is_valid_b": bool(valid_b),
        "is_valid": bool(valid_a and valid_b),
        "ok": bool(valid_a and valid_b and (overlap + gap) * 1e4 < max_cm2),
    }


def pairwise_report(named: dict[str, Iterable], *, tolerance: float = 0.05) -> dict[tuple[str, str], dict]:
    """:func:`gap_overlap_report` for every neighbouring pair of named polygon groups."""
    names = list(named)
    groups = {k: list(v) for k, v in named.items()}
    out: dict[tuple[str, str], dict] = {}
    for i, na in enumerate(names):
        for nb in names[i + 1 :]:
            ua, ub = _union(groups[na]), _union(groups[nb])
            if ua.is_empty or ub.is_empty or ua.distance(ub) > tolerance:
                continue
            out[(na, nb)] = gap_overlap_report(groups[na], groups[nb], tolerance=tolerance)
    return out


def _step_lines(curbs: Iterable, min_reveal: float, max_reveal: float, min_length: float) -> list[LineString]:
    """Stretches of the curb axes where the measured reveal (top - foot) proves a step a TIN can carry."""
    out: list[LineString] = []
    for curb in curbs:
        points, foot = getattr(curb, "points", None), getattr(curb, "foot_z", None)
        if points is None or foot is None:
            continue
        points, foot = np.asarray(points, float), np.asarray(foot, float).reshape(-1)
        if len(points) < 2 or len(foot) != len(points):
            continue
        reveal = points[:, 2] - foot
        step = np.isfinite(reveal) & (reveal >= min_reveal) & (reveal <= max_reveal)
        edges = np.flatnonzero(np.diff(np.r_[False, step, False].astype(int)))
        for start, stop in zip(edges[::2], edges[1::2]):
            if stop - start >= 2:
                line = LineString(points[start:stop, :2])
                if line.length >= min_length:
                    out.append(line)
    return out


def pull_to_curb_steps(polygons: Sequence, curbs: Iterable, *, reach_m: float = 0.6, min_reveal_m: float = 0.03,
                       max_reveal_m: float = 0.25, spacing_m: float = 0.25, report: dict | None = None) -> list:
    """Move pavement outlines that run beside a measured curb step onto the curb axis.

    The TIN puts a step only on an outline within a few centimetres of the curb axis: an outline 0.2 .. 0.6 m off left the
    modelled curb flat.  Only outline vertices running along the axis (not polygon ends crossing it) and beside a stretch
    with a measured reveal move; a polygon that would become invalid or lose much of its area stays as it is.
    """
    lines = _step_lines(curbs, min_reveal_m, max_reveal_m, 0.5)
    stats = {"step_length_m": round(float(sum(line.length for line in lines)), 1), "moved_vertices": 0, "rejected_polygons": 0}
    out = list(polygons)
    if lines:
        tree = shapely.STRtree(lines)
        for index, item in enumerate(out):
            poly = item.polygon
            if poly is None or poly.is_empty:
                continue
            rings, moved = [], 0
            for ring in (poly.exterior, *poly.interiors):
                if not tree.query(ring, predicate="dwithin", distance=reach_m).size:
                    rings.append(np.asarray(ring.coords)[:, :2])
                    continue
                xy = np.asarray(shapely.segmentize(ring, spacing_m).coords)[:-1, :2]
                new = xy.copy()
                tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
                for i, point in enumerate(shapely.points(xy)):
                    near = tree.query(point, predicate="dwithin", distance=reach_m)
                    if not near.size:
                        continue
                    line = min((lines[k] for k in near), key=point.distance)
                    at = line.project(point)
                    if at <= 0.02 or at >= line.length - 0.02 or point.distance(line) < 0.02:
                        continue
                    a, b = line.interpolate(max(at - 0.2, 0.0)), line.interpolate(min(at + 0.2, line.length))
                    along = np.array([b.x - a.x, b.y - a.y])
                    size = np.linalg.norm(along) * np.linalg.norm(tangent[i])
                    if size < 1e-9 or abs(float(along @ tangent[i])) / size < 0.85:
                        continue
                    target = line.interpolate(at)
                    new[i] = (target.x, target.y)
                    moved += 1
                keep = np.r_[True, np.linalg.norm(np.diff(new, axis=0), axis=1) > 0.02]
                rings.append(new[keep])
            if not moved:
                continue
            candidate = Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3]) if len(rings[0]) >= 3 else None
            if candidate is None or not candidate.is_valid or not 0.7 * poly.area <= candidate.area <= 1.3 * poly.area:
                stats["rejected_polygons"] += 1
                continue
            out[index] = replace(item, polygon=candidate)
            stats["moved_vertices"] += moved
    if report is not None:
        report.update(stats)
    return out
