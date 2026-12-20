# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Sanity guards for plan outlines (rooms, slabs, ceilings) and for line intersections of corner computations.

A corner that intersects two nearly parallel lines lands kilometres away; one such vertex in a room outline turns the floor
slab and the IfcSpace into a needle hundreds of kilometres long and the IFC viewer frames that needle instead of the house.
The helpers here are pure (numpy + shapely, no IFC imports) and work in any unit: lengths given in metres are scaled with
``units_per_metre``.

* :func:`safe_line_intersection` -- intersection of two lines with a parallel guard and a miter cap (falls back to a given point).
* :func:`plan_bounds` -- the storey's plan bounding box from its walls (+ the rooms' vertices without outliers).
* :func:`clean_ring` / :func:`clean_outline` -- remove vertices far outside the plan bounds and needle spikes, then repair.
* :func:`outline_problems` / :func:`outline_sane` -- the check an edit gate or an exporter uses to reject a bad outline.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

Bounds = tuple[float, float, float, float]
"""(min x, min y, max x, max y)."""

NEAR_PARALLEL_DEG = 2.0
"""Two lines closer than this angle are treated as parallel by :func:`safe_line_intersection`."""
SPIKE_MIN_ANGLE_DEG = 2.0
"""A ring vertex whose two edges enclose less than this angle is a needle spike."""
SPIKE_MIN_EDGE_M = 0.25
""":func:`outline_problems` reports a spike only when one of its edges is at least this long (tiny zig-zags are harmless)."""
OUTLINE_MARGIN_M = 2.0
"""Room outline cleaning: vertices further than this outside the plan bounds are removed."""
EXPORT_MARGIN_M = 5.0
"""Export safety net: no element may reach further than this outside the storey's plan bounds."""
MAX_PERIMETER_GROWTH = 3.0
"""An edited outline whose perimeter grew by more than this factor is rejected by :func:`outline_problems`."""
IQR_FENCE = 3.0
"""Room vertices beyond ``quartile +- IQR_FENCE * IQR`` (per axis) do not widen :func:`plan_bounds`."""


# ----------------------------------------------------------------------------------------------------- intersections

def safe_line_intersection(
    origin_a: Sequence[float],
    direction_a: Sequence[float],
    origin_b: Sequence[float],
    direction_b: Sequence[float],
    *,
    fallback: Sequence[float],
    max_distance: float,
    min_angle_deg: float = NEAR_PARALLEL_DEG,
) -> np.ndarray:
    """Intersection of the lines ``origin_a + s * direction_a`` and ``origin_b + t * direction_b``.

    Returns ``fallback`` (e.g. the shared end point of the two edges, shifted) when the lines are closer than
    ``min_angle_deg`` to parallel, when a direction has no length, or when the intersection lies further than
    ``max_distance`` from ``fallback`` (the miter cap).  Directions need not be unit vectors.
    """
    a = np.asarray(origin_a, dtype=float)
    da = np.asarray(direction_a, dtype=float)
    b = np.asarray(origin_b, dtype=float)
    db = np.asarray(direction_b, dtype=float)
    point = np.asarray(fallback, dtype=float)
    norms = float(np.linalg.norm(da) * np.linalg.norm(db))
    if not math.isfinite(norms) or norms <= 1e-300:
        return point.copy()
    cross = float(da[0] * db[1] - da[1] * db[0])
    if abs(cross) / norms < math.sin(math.radians(max(min_angle_deg, 0.0))) or cross == 0.0:
        return point.copy()
    delta = b - a
    t = float(delta[0] * db[1] - delta[1] * db[0]) / cross
    hit = a + da * t
    if not np.all(np.isfinite(hit)) or float(np.linalg.norm(hit - point)) > max_distance:
        return point.copy()
    return hit


# ---------------------------------------------------------------------------------------------------------- bounds

def _expand(bounds: Bounds, margin: float) -> Bounds:
    return (bounds[0] - margin, bounds[1] - margin, bounds[2] + margin, bounds[3] + margin)


def _union_bounds(first: Bounds | None, second: Bounds | None) -> Bounds | None:
    if first is None:
        return second
    if second is None:
        return first
    return (min(first[0], second[0]), min(first[1], second[1]), max(first[2], second[2]), max(first[3], second[3]))


def _finite_points(points: Iterable[Sequence[float]]) -> np.ndarray:
    rows = []
    for point in points:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            rows.append((x, y))
    return np.asarray(rows, dtype=float).reshape(-1, 2)


def bounds_of(points: Iterable[Sequence[float]]) -> Bounds | None:
    """Plain bounding box of the finite points; None without any."""
    array = _finite_points(points)
    if not len(array):
        return None
    return (float(array[:, 0].min()), float(array[:, 1].min()), float(array[:, 0].max()), float(array[:, 1].max()))


def robust_bounds(points: Iterable[Sequence[float]], fence: float = IQR_FENCE) -> Bounds | None:
    """Bounding box of the points without outliers: per axis only values within ``Q1 - fence*IQR .. Q3 + fence*IQR``."""
    array = _finite_points(points)
    if not len(array):
        return None
    keep = np.ones(len(array), dtype=bool)
    if len(array) >= 4:
        for axis in range(2):
            q1, q3 = np.percentile(array[:, axis], [25.0, 75.0])
            spread = max(float(q3 - q1), 1e-9)
            keep &= (array[:, axis] >= q1 - fence * spread) & (array[:, axis] <= q3 + fence * spread)
    kept = array[keep] if keep.any() else array
    return (float(kept[:, 0].min()), float(kept[:, 1].min()), float(kept[:, 0].max()), float(kept[:, 1].max()))


def _get(item: Any, name: str, default: Any = None) -> Any:
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def plan_bounds(plan: Any, *, metres: bool = False) -> Bounds | None:
    """Plan bounding box of a storey (``BuildingPlan`` or its dict), in local plan units or, with ``metres``, in metres.

    Built from the wall centrelines and faces and the opening centres (what the room outlines are derived from), widened by
    the room vertices without outliers (:func:`robust_bounds`, so a room without a measured wall on one side still counts but
    a spike vertex kilometres away does not).  The wall body rings are used only when the plan has no walls.  None for an
    empty plan.
    """
    upm = float(_get(plan, "units_per_metre", 1.0) or 1.0)
    points: list[Sequence[float]] = []
    for wall in _get(plan, "walls", []) or []:
        for key in ("centreline", "face_a", "face_b"):
            points.extend(_get(wall, key) or [])
    for opening in _get(plan, "openings", []) or []:
        centre = _get(opening, "center")
        if centre is not None:
            points.append(centre)
    if not points:
        for body in _get(plan, "wall_bodies", []) or []:
            points.extend(_get(body, "exterior") or [])
    room_points: list[Sequence[float]] = []
    for room in _get(plan, "rooms", []) or []:
        polygon = _get(room, "polygon") or {}
        if isinstance(polygon, dict):
            room_points.extend(polygon.get("exterior") or [])
    result = _union_bounds(bounds_of(points), robust_bounds(room_points))
    if result is None:
        return None
    if metres:
        return (result[0] / upm, result[1] / upm, result[2] / upm, result[3] / upm)
    return result


# ------------------------------------------------------------------------------------------------------- cleaning

def _vertex_angle_deg(previous: np.ndarray, point: np.ndarray, following: np.ndarray) -> float:
    """Angle (degrees, 0..180) between the two edges meeting at ``point``; 180 for a straight run."""
    a, b = previous - point, following - point
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 180.0
    return math.degrees(math.atan2(abs(float(a[0] * b[1] - a[1] * b[0])), float(a @ b)))


def _inside(point: np.ndarray, bounds: Bounds) -> bool:
    return bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]


def clean_ring(
    ring: Sequence[Sequence[float]],
    bounds: Bounds | None = None,
    *,
    margin: float = OUTLINE_MARGIN_M,
    units_per_metre: float = 1.0,
    min_angle_deg: float = SPIKE_MIN_ANGLE_DEG,
) -> tuple[list[tuple[float, float]], dict[str, int]]:
    """``ring`` (open, without the repeated first point) without far vertices and needle spikes.

    Removed, until nothing changes: non-finite vertices, duplicates, vertices outside ``bounds`` expanded by ``margin``
    metres, and vertices whose two edges enclose less than ``min_angle_deg`` (a needle, inward or outward).  Returns the
    ring and the counts ``{"outside": n, "spikes": n, "invalid": n}``; the ring may have fewer than 3 vertices then.
    """
    counts = {"outside": 0, "spikes": 0, "invalid": 0}
    points: list[np.ndarray] = []
    for item in ring:
        try:
            point = np.asarray((float(item[0]), float(item[1])), dtype=float)
        except (TypeError, ValueError, IndexError):
            counts["invalid"] += 1
            continue
        if not np.all(np.isfinite(point)):
            counts["invalid"] += 1
            continue
        points.append(point)
    limit = None if bounds is None else _expand(bounds, float(margin) * float(units_per_metre or 1.0))
    if limit is not None:
        kept = [p for p in points if _inside(p, limit)]
        counts["outside"] += len(points) - len(kept)
        points = kept
    duplicate = 1e-9 * max(float(units_per_metre or 1.0), 1.0)
    changed = True
    while changed and len(points) >= 3:
        changed = False
        deduped: list[np.ndarray] = []
        for point in points:
            if deduped and float(np.linalg.norm(point - deduped[-1])) <= duplicate:
                continue
            deduped.append(point)
        while len(deduped) > 1 and float(np.linalg.norm(deduped[0] - deduped[-1])) <= duplicate:
            deduped.pop()
        points = deduped
        if len(points) < 3:
            break
        # remove the sharpest spike first (one at a time: removing a vertex changes its neighbours' angles)
        angles = [_vertex_angle_deg(points[i - 1], points[i], points[(i + 1) % len(points)]) for i in range(len(points))]
        worst = int(np.argmin(angles))
        if angles[worst] < min_angle_deg:
            points.pop(worst)
            counts["spikes"] += 1
            changed = True
    return [(float(p[0]), float(p[1])) for p in points], counts


def _polygons(geometry: BaseGeometry) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [] if geometry.is_empty else [geometry]
    if isinstance(geometry, MultiPolygon) or hasattr(geometry, "geoms"):
        return [piece for part in geometry.geoms for piece in _polygons(part)]
    return []


def clean_outline(
    polygon: Polygon,
    bounds: Bounds | None = None,
    *,
    margin: float = OUTLINE_MARGIN_M,
    units_per_metre: float = 1.0,
    min_angle_deg: float = SPIKE_MIN_ANGLE_DEG,
) -> tuple[Polygon | None, list[str]]:
    """``polygon`` with spikes and far vertices removed (exterior and holes, see :func:`clean_ring`), repaired and validated.

    The result is the largest valid polygon piece (``make_valid`` / ``buffer(0)``); holes that degenerate are dropped.
    Returns ``(polygon or None when nothing is left, list of what was fixed)``; an unchanged valid input comes back as is
    with an empty list.
    """
    if polygon is None or polygon.is_empty:
        return None, ["empty outline"]
    fixes: list[str] = []
    exterior, counts = clean_ring(list(polygon.exterior.coords)[:-1], bounds, margin=margin, units_per_metre=units_per_metre,
                                  min_angle_deg=min_angle_deg)
    holes: list[list[tuple[float, float]]] = []
    for interior in polygon.interiors:
        ring, hole_counts = clean_ring(list(interior.coords)[:-1], bounds, margin=margin, units_per_metre=units_per_metre,
                                       min_angle_deg=min_angle_deg)
        for key, value in hole_counts.items():
            counts[key] += value
        if len(ring) >= 3 and Polygon(ring).area > 0.0:
            holes.append(ring)
        else:
            fixes.append("degenerate hole dropped")
    if counts["outside"]:
        fixes.append(f"{counts['outside']} vertices outside the plan bounds removed")
    if counts["spikes"]:
        fixes.append(f"{counts['spikes']} spike vertices removed")
    if counts["invalid"]:
        fixes.append(f"{counts['invalid']} non-finite vertices removed")
    if len(exterior) < 3:
        return None, fixes + ["nothing left of the outline"]
    if not fixes and polygon.is_valid:
        return polygon, []
    candidate = Polygon(exterior, holes)
    if not candidate.is_valid:
        pieces = sorted(_polygons(make_valid(candidate)), key=lambda p: -p.area) or sorted(_polygons(candidate.buffer(0)), key=lambda p: -p.area)
        if not pieces:
            return None, fixes + ["nothing left after the repair"]
        if len(pieces) > 1:
            fixes.append(f"split into {len(pieces)} pieces, largest kept")
        candidate = pieces[0]
        fixes.append("repaired (make_valid)")
    if candidate.is_empty or candidate.area <= 0.0:
        return None, fixes + ["nothing left after the repair"]
    return candidate, fixes


# ---------------------------------------------------------------------------------------------------------- checks

def _as_polygon(outline: Any) -> Polygon | None:
    """A shapely polygon from a Polygon, a ``{"exterior", "holes"}`` dict or a point list; None when unusable."""
    if isinstance(outline, Polygon):
        return outline
    try:
        if isinstance(outline, dict):
            return Polygon(outline.get("exterior") or [], outline.get("holes") or [])
        return Polygon(outline)
    except (TypeError, ValueError):
        return None


as_polygon = _as_polygon
"""Public name of the converter (Polygon / plan_model room polygon dict / point list -> Polygon or None)."""


def outline_problems(
    outline: Any,
    bounds: Bounds | None,
    *,
    margin_m: float = EXPORT_MARGIN_M,
    units_per_metre: float = 1.0,
    reference: Any = None,
    max_perimeter_growth: float = MAX_PERIMETER_GROWTH,
    min_angle_deg: float = SPIKE_MIN_ANGLE_DEG,
    min_spike_edge_m: float = SPIKE_MIN_EDGE_M,
) -> list[str]:
    """Why an outline is not acceptable (empty list = sane).

    ``outline`` / ``reference``: shapely Polygon, ``{"exterior": [...], "holes": [...]}`` (plan_model room polygon) or a point
    list, in the same units as ``bounds`` (``units_per_metre`` scales the metre lengths).  Checks: finite coordinates, a valid
    non-empty polygon, every vertex inside ``bounds`` + ``margin_m``, no needle spike (vertex angle < ``min_angle_deg`` with an
    edge >= ``min_spike_edge_m``) and, with a ``reference`` (the outline before an edit), a perimeter at most
    ``max_perimeter_growth`` times the reference perimeter.
    """
    upm = float(units_per_metre or 1.0)
    polygon = _as_polygon(outline)
    if polygon is None or polygon.is_empty:
        return ["empty or unreadable outline"]
    problems: list[str] = []
    rings = [np.asarray(polygon.exterior.coords, dtype=float)[:-1]] + [np.asarray(r.coords, dtype=float)[:-1] for r in polygon.interiors]
    if any(not np.all(np.isfinite(ring)) for ring in rings):
        return ["non-finite coordinates"]
    if not polygon.is_valid:
        problems.append("invalid polygon (self-intersection)")
    if bounds is not None:
        limit = _expand(bounds, float(margin_m) * upm)
        outside = [ring[i] for ring in rings for i in range(len(ring)) if not _inside(ring[i], limit)]
        if outside:
            far = max(max(limit[0] - p[0], p[0] - limit[2], limit[1] - p[1], p[1] - limit[3], 0.0) for p in outside) / upm
            problems.append(f"{len(outside)} vertices outside the plan bounds + {margin_m:g} m (up to {far:.1f} m beyond)")
    long_edge = float(min_spike_edge_m) * upm
    for ring in rings:
        count = len(ring)
        for i in range(count):
            previous, point, following = ring[i - 1], ring[i], ring[(i + 1) % count]
            if _vertex_angle_deg(previous, point, following) < min_angle_deg and max(
                float(np.linalg.norm(previous - point)), float(np.linalg.norm(following - point))
            ) >= long_edge:
                problems.append(f"needle spike at ({point[0]:.2f}, {point[1]:.2f})")
                break
    if reference is not None:
        before = _as_polygon(reference)
        if before is not None and not before.is_empty and before.length > 0.0:
            growth = float(polygon.length) / float(before.length)
            if growth > max_perimeter_growth:
                problems.append(f"perimeter grew {growth:.1f}x (limit {max_perimeter_growth:g}x)")
    return problems


def outline_sane(polygon: Any, plan_bounds: Bounds | None, **kwargs: Any) -> bool:
    """True when :func:`outline_problems` finds nothing (same keyword arguments)."""
    return not outline_problems(polygon, plan_bounds, **kwargs)


def _problem_kind(text: str) -> str:
    return "spike" if text.startswith("needle spike") else "outside" if "outside the plan bounds" in text else text.split(" ")[0]


def outline_regressions(before: Any, after: Any, bounds: Bounds | None, **kwargs: Any) -> list[str]:
    """Problems of the edited outline ``after`` that the outline ``before`` did not have (the edit-gate check).

    Like :func:`outline_problems` with ``reference=before`` (perimeter growth included), but a kind of problem the outline
    already had before the edit (e.g. a hairline spike the pipeline left) does not count against the edit.
    """
    kwargs.pop("reference", None)
    old_kinds = {_problem_kind(text) for text in outline_problems(before, bounds, **kwargs)} if before is not None else set()
    return [text for text in outline_problems(after, bounds, reference=before, **kwargs) if _problem_kind(text) not in old_kinds or text.startswith("perimeter")]


__all__ = [
    "Bounds", "EXPORT_MARGIN_M", "MAX_PERIMETER_GROWTH", "NEAR_PARALLEL_DEG", "OUTLINE_MARGIN_M", "SPIKE_MIN_ANGLE_DEG",
    "as_polygon", "bounds_of", "clean_outline", "clean_ring", "outline_problems", "outline_regressions", "outline_sane", "plan_bounds", "robust_bounds",
    "safe_line_intersection",
]
