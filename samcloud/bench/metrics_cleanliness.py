# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor cleanliness (CAD hygiene) metrics of the benchmark harness.

The plan model is inspected for the defects that make a reconstructed floor plan look "dirty" even when the point fit is
good: duplicated wall lines, many collinear wall pieces with tiny offsets (jitter), wall fragments, furniture standing
in walls or in each other, and elements outside every room.  A configurable *zone* (a box / polygon / room from
``config/bench.yml``) restricts the same checks to one area, e.g. the room where the table stands.

The functions are pure (plan dict / point arrays in, numbers out) so tiny synthetic scenes can drive the tests.  The
group is registered with :mod:`samcloud.bench.registry`; disabled or missing data yields ``{}`` and never fails a run.

Geometry conventions
--------------------
* Wall ``centreline`` is a metre-coordinate polyline; its length is the Euclidean length and its midpoint is the
  length-midpoint.  Two walls count as "near parallel" when the undirected angle between their directions is within
  ``angle_tol_deg`` of 0 or 180 degrees.  Their perpendicular offset is the distance of the shorter wall's midpoint from
  the longer wall's infinite line; their overlap share is the longitudinal overlap projected onto the shorter wall,
  divided by the shorter wall's length (0..1).
* Furniture uses its ``footprint`` ring as a polygon; its representative point is the polygon's representative point.
* Openings use their ``center`` as representative point.
* ``ctx.points`` is N x 2/3 in the plan frame with the alignment rotation applied but *without* the translation; the
  caller passes ``ctx.offset=(dx, dy)`` which is added to x / y.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from samcloud.bench.registry import MetricSpec, register_group

WALL_CLASS = 2
FURNITURE_CLASSES = (17, 18, 19)
TABLE_LABELS = {"table", "dining table"}

#: The seven level metrics (also used, one per zone, in the zone block).
LEVEL_KEYS = (
    "tiny_wall_fragments",
    "duplicate_wall_pairs",
    "jitter_wall_lines",
    "jitter_wall_pieces",
    "overlapping_furniture_pairs",
    "furniture_wall_intersections",
    "elements_outside_rooms",
)

SPECS = (
    MetricSpec(
        "cleanliness.tiny_wall_fragments",
        "lower",
        0.0,
        True,
        False,
        "wall fragments shorter than the tiny threshold",
    ),
    MetricSpec(
        "cleanliness.duplicate_wall_pairs",
        "lower",
        0.0,
        True,
        False,
        "near-parallel wall pairs closer than the duplicate threshold",
    ),
    MetricSpec(
        "cleanliness.jitter_wall_lines",
        "lower",
        0.0,
        True,
        False,
        "groups of collinear wall pieces with 1-10 cm offsets",
    ),
    MetricSpec(
        "cleanliness.jitter_wall_pieces",
        "lower",
        0.0,
        True,
        False,
        "surplus wall pieces in jitter groups",
    ),
    MetricSpec(
        "cleanliness.overlapping_furniture_pairs",
        "lower",
        0.0,
        True,
        False,
        "furniture footprint pairs overlapping by more than the area threshold",
    ),
    MetricSpec(
        "cleanliness.furniture_wall_intersections",
        "lower",
        0.0,
        True,
        False,
        "furniture footprints intersecting a wall face or body",
    ),
    MetricSpec(
        "cleanliness.elements_outside_rooms",
        "lower",
        0.0,
        True,
        False,
        "walls / openings / furniture outside every room",
    ),
    MetricSpec(
        "cleanliness.zone.tiny_wall_fragments",
        "lower",
        0.0,
        True,
        False,
        "zone: wall fragments shorter than the tiny threshold",
    ),
    MetricSpec(
        "cleanliness.zone.duplicate_wall_pairs",
        "lower",
        0.0,
        True,
        False,
        "zone: near-parallel wall pairs closer than the duplicate threshold",
    ),
    MetricSpec(
        "cleanliness.zone.jitter_wall_lines",
        "lower",
        0.0,
        True,
        False,
        "zone: groups of collinear wall pieces with 1-10 cm offsets",
    ),
    MetricSpec(
        "cleanliness.zone.jitter_wall_pieces",
        "lower",
        0.0,
        True,
        False,
        "zone: surplus wall pieces in jitter groups",
    ),
    MetricSpec(
        "cleanliness.zone.overlapping_furniture_pairs",
        "lower",
        0.0,
        True,
        False,
        "zone: overlapping furniture footprint pairs",
    ),
    MetricSpec(
        "cleanliness.zone.furniture_wall_intersections",
        "lower",
        0.0,
        True,
        False,
        "zone: furniture intersecting a wall face or body",
    ),
    MetricSpec(
        "cleanliness.zone.elements_outside_rooms",
        "lower",
        0.0,
        True,
        False,
        "zone: reserved (always 0 for a zone-restricted run)",
    ),
    MetricSpec(
        "cleanliness.zone.table_points",
        "higher",
        0.0,
        False,
        False,
        "zone: classified table points inside the zone room",
    ),
)


# ----------------------------------------------------------------------------------------------------- small helpers


def _item_id(item: Any, index: int) -> str:
    if isinstance(item, dict):
        value = item.get("id")
        if value is not None and str(value) != "":
            return str(value)
    return str(index)


def _wall_line(wall: Any) -> LineString | None:
    if not isinstance(wall, dict):
        return None
    centreline = wall.get("centreline") or []
    try:
        points = [(float(point[0]), float(point[1])) for point in centreline]
    except (TypeError, ValueError, IndexError):
        return None
    if len(points) < 2:
        return None
    try:
        line = LineString(points)
    except Exception:  # noqa: BLE001 - malformed geometry is simply skipped
        return None
    if line.is_empty or line.length <= 1e-12:
        return None
    return line


def _polyline(points: Any) -> LineString | None:
    try:
        coords = [(float(point[0]), float(point[1])) for point in (points or [])]
    except (TypeError, ValueError, IndexError):
        return None
    if len(coords) < 2:
        return None
    try:
        line = LineString(coords)
    except Exception:  # noqa: BLE001
        return None
    return None if line.is_empty else line


def _polygon(ring: Any) -> Polygon | None:
    """A valid polygon from ``{"exterior", "holes"}`` or a ring; ``buffer(0)`` fallback."""
    if ring is None:
        return None
    try:
        if isinstance(ring, dict):
            exterior = ring.get("exterior") or []
            holes = ring.get("holes") or []
            try:
                polygon = Polygon(exterior, holes)
            except Exception:  # noqa: BLE001 - bad holes: use the exterior only
                polygon = Polygon(exterior)
        else:
            polygon = Polygon(ring or [])
    except Exception:  # noqa: BLE001
        return None
    if polygon.is_empty:
        return None
    if not polygon.is_valid:
        try:
            polygon = polygon.buffer(0)
        except Exception:  # noqa: BLE001
            return None
    return None if polygon.is_empty else polygon


def _wall_rep(wall: Any) -> Point | None:
    line = _wall_line(wall)
    if line is None:
        return None
    try:
        midpoint = line.interpolate(0.5, normalized=True)
    except Exception:  # noqa: BLE001
        return None
    return midpoint


def _furniture_polygon(item: Any) -> Polygon | None:
    return _polygon(item.get("footprint") if isinstance(item, dict) else None)


def _furniture_rep(item: Any) -> Point | None:
    polygon = _furniture_polygon(item)
    if polygon is None:
        return None
    try:
        return polygon.representative_point()
    except Exception:  # noqa: BLE001
        return None


def _opening_rep(opening: Any) -> Point | None:
    if not isinstance(opening, dict):
        return None
    centre = opening.get("center")
    if centre is None:
        return None
    try:
        return Point(float(centre[0]), float(centre[1]))
    except (TypeError, ValueError, IndexError):
        return None


def _wall_geometries(walls: Iterable[Any]) -> list[dict[str, Any]]:
    geometries: list[dict[str, Any]] = []
    for index, wall in enumerate(walls or []):
        line = _wall_line(wall)
        if line is None:
            continue
        coords = list(line.coords)
        start = np.asarray(coords[0][:2], dtype=float)
        end = np.asarray(coords[-1][:2], dtype=float)
        length = float(line.length)
        if length <= 1e-12:
            continue
        unit = (end - start) / length
        geometries.append(
            {
                "id": _item_id(wall, index),
                "line": line,
                "start": start,
                "end": end,
                "length": length,
                "unit": unit,
                "midpoint": (start + end) / 2.0,
            }
        )
    return geometries


def _parallel_angle_deg(a: dict[str, Any], b: dict[str, Any]) -> float:
    angle_a = math.atan2(float(a["unit"][1]), float(a["unit"][0]))
    angle_b = math.atan2(float(b["unit"][1]), float(b["unit"][0]))
    difference = math.degrees(abs(angle_a - angle_b)) % 180.0
    return min(difference, 180.0 - difference)


def _near_parallel(a: dict[str, Any], b: dict[str, Any], tol_deg: float) -> bool:
    return _parallel_angle_deg(a, b) <= tol_deg


def _perp_offset(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Perpendicular distance from the shorter wall's midpoint to the longer wall's infinite line."""
    reference, other = (a, b) if a["length"] >= b["length"] else (b, a)
    delta = other["midpoint"] - reference["start"]
    unit = reference["unit"]
    return float(abs(unit[0] * delta[1] - unit[1] * delta[0]))


def _overlap_share(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Longitudinal overlap on the shorter wall's direction divided by the shorter wall's length."""
    shorter, longer = (a, b) if a["length"] <= b["length"] else (b, a)
    unit = shorter["unit"]
    start = shorter["start"]

    def project(point: np.ndarray) -> float:
        delta = point - start
        return float(unit[0] * delta[0] + unit[1] * delta[1])

    s0, s1 = 0.0, float(shorter["length"])
    o0, o1 = project(longer["start"]), project(longer["end"])
    if o0 > o1:
        o0, o1 = o1, o0
    overlap = max(0.0, min(s1, o1) - max(s0, o0))
    return float(min(1.0, max(0.0, overlap / max(shorter["length"], 1e-12))))


def _restrict_by_point(items: Iterable[Any], representative, region: Any) -> list[Any]:
    if region is None or getattr(region, "is_empty", True):
        return []
    selected: list[Any] = []
    for item in items or []:
        point = representative(item)
        if point is None:
            continue
        try:
            inside = bool(region.covers(point))
        except Exception:  # noqa: BLE001 - a broken geometry must not abort the metric
            inside = False
        if inside:
            selected.append(item)
    return selected


def _room_polygon(room: Any) -> Polygon | None:
    if not isinstance(room, dict):
        return None
    return _polygon(room.get("polygon"))


# Plan geometry is stored in plan-local units (``units_per_metre`` per metre); thresholds and metric names are in
# metres.  The normalisation helpers below convert a plan's geometry to metres, a no-op for the verified plans
# (``units_per_metre`` 1.0).  ``thickness_m`` / ``width_m`` / ``area_m2`` are already metres / square metres.


def _plan_upm(plan: Any) -> float:
    try:
        upm = float((plan or {}).get("units_per_metre") or 1.0)
    except (TypeError, ValueError, AttributeError):
        return 1.0
    return upm if math.isfinite(upm) and upm > 0.0 else 1.0


def _divide_ring(ring: Any, upm: float) -> Any:
    if upm == 1.0 or not ring:
        return ring
    try:
        return [[float(point[0]) / upm, float(point[1]) / upm] for point in ring]
    except (TypeError, ValueError, IndexError):
        return ring


def _scale_wall(wall: Any, upm: float) -> Any:
    if upm == 1.0 or not isinstance(wall, dict):
        return wall
    scaled = dict(wall)
    for key in ("centreline", "face_a", "face_b"):
        if wall.get(key):
            scaled[key] = _divide_ring(wall.get(key), upm)
    return scaled


def _scale_room(room: Any, upm: float) -> Any:
    if upm == 1.0 or not isinstance(room, dict):
        return room
    polygon = room.get("polygon")
    if not isinstance(polygon, dict):
        return room
    scaled = dict(room)
    scaled_polygon = dict(polygon)
    if polygon.get("exterior"):
        scaled_polygon["exterior"] = _divide_ring(polygon.get("exterior"), upm)
    if polygon.get("holes"):
        scaled_polygon["holes"] = [
            _divide_ring(hole, upm) for hole in polygon.get("holes") or []
        ]
    scaled["polygon"] = scaled_polygon
    return scaled


def _scale_furniture(item: Any, upm: float) -> Any:
    if upm == 1.0 or not isinstance(item, dict) or not item.get("footprint"):
        return item
    scaled = dict(item)
    scaled["footprint"] = _divide_ring(item.get("footprint"), upm)
    return scaled


def _scale_opening(opening: Any, upm: float) -> Any:
    if upm == 1.0 or not isinstance(opening, dict) or not opening.get("center"):
        return opening
    scaled = dict(opening)
    try:
        scaled["center"] = [
            float(opening["center"][0]) / upm,
            float(opening["center"][1]) / upm,
        ]
    except (TypeError, ValueError, IndexError):
        return opening
    return scaled


def _scale_zone(zone: Any, upm: float) -> Any:
    if upm == 1.0 or not isinstance(zone, dict):
        return zone
    scaled = dict(zone)
    if zone.get("polygon"):
        scaled["polygon"] = _divide_ring(zone.get("polygon"), upm)
    if zone.get("box"):
        try:
            scaled["box"] = [float(value) / upm for value in zone["box"]]
        except (TypeError, ValueError):
            scaled["box"] = zone.get("box")
    return scaled


# -------------------------------------------------------------------------------------------------------- geometry


def duplicate_wall_pairs(
    walls: Iterable[Any],
    *,
    max_distance_m: float = 0.15,
    min_overlap: float = 0.50,
    angle_tol_deg: float = 5.0,
) -> list[tuple[str, str, float, float]]:
    """Near-parallel wall pairs with a perpendicular offset below ``max_distance_m`` and enough overlap."""
    geometries = _wall_geometries(walls)
    pairs: list[tuple[str, str, float, float]] = []
    for i in range(len(geometries)):
        for j in range(i + 1, len(geometries)):
            a, b = geometries[i], geometries[j]
            if a["id"] == b["id"]:
                continue
            if not _near_parallel(a, b, angle_tol_deg):
                continue
            distance = _perp_offset(a, b)
            share = _overlap_share(a, b)
            if distance < max_distance_m and share > min_overlap:
                pairs.append((a["id"], b["id"], distance, share))
    return pairs


def jitter_groups(
    walls: Iterable[Any],
    *,
    min_offset_m: float = 0.01,
    max_offset_m: float = 0.10,
    min_overlap: float = 0.50,
    angle_tol_deg: float = 5.0,
) -> list[list[str]]:
    """Connected groups of near-parallel walls whose perpendicular offset is in ``[min, max]``."""
    geometries = _wall_geometries(walls)
    count = len(geometries)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i in range(count):
        for j in range(i + 1, count):
            a, b = geometries[i], geometries[j]
            if a["id"] == b["id"]:
                continue
            if not _near_parallel(a, b, angle_tol_deg):
                continue
            distance = _perp_offset(a, b)
            if not (min_offset_m <= distance <= max_offset_m):
                continue
            if _overlap_share(a, b) <= min_overlap:
                continue
            union(i, j)

    grouped: dict[int, list[str]] = {}
    for index, geometry in enumerate(geometries):
        grouped.setdefault(find(index), []).append(geometry["id"])
    return [sorted(ids) for ids in grouped.values() if len(ids) >= 2]


def tiny_wall_fragments(
    walls: Iterable[Any], *, tiny_wall_m: float = 0.30
) -> list[str]:
    """Ids of walls whose centreline is shorter than ``tiny_wall_m``."""
    fragments: list[str] = []
    for index, wall in enumerate(walls or []):
        line = _wall_line(wall)
        if line is None:
            continue
        if line.length < tiny_wall_m:
            fragments.append(_item_id(wall, index))
    return fragments


def overlapping_furniture_pairs(
    furniture: Iterable[Any], *, min_overlap_area_m2: float = 0.01
) -> list[tuple[str, str, float]]:
    """Furniture footprint pairs whose intersection area exceeds ``min_overlap_area_m2``."""
    items: list[tuple[str, Polygon]] = []
    for index, item in enumerate(furniture or []):
        polygon = _furniture_polygon(item)
        if polygon is None or polygon.area <= 0.0:
            continue
        items.append((_item_id(item, index), polygon))
    pairs: list[tuple[str, str, float]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            id_a, polygon_a = items[i]
            id_b, polygon_b = items[j]
            try:
                area = float(polygon_a.intersection(polygon_b).area)
            except Exception:  # noqa: BLE001
                continue
            if area > min_overlap_area_m2:
                pairs.append((id_a, id_b, area))
    return pairs


def furniture_wall_intersections(
    furniture: Iterable[Any],
    walls: Iterable[Any],
    *,
    clearance_m: float = 0.01,
    min_overlap_area_m2: float = 0.01,
) -> list[str]:
    """Furniture ids whose footprint actually penetrates a wall body (overlap area above the threshold).

    Merely touching a wall face is normal (wardrobes, counters) and is not reported; only an overlap that is deeper
    than the face is.  Walls without a thickness are buffered by ``clearance_m``.
    """
    bodies: list[Any] = []
    for wall in walls or []:
        line = _wall_line(wall)
        if line is None:
            continue
        try:
            thickness = float((wall or {}).get("thickness_m") or 0.0)
        except (TypeError, ValueError):
            thickness = 0.0
        thickness = max(0.0, thickness)
        half = thickness / 2.0 if thickness > 0.0 else max(clearance_m, 1e-6)
        bodies.append(line.buffer(half))
    if not bodies:
        return []
    hits: list[str] = []
    for index, item in enumerate(furniture or []):
        polygon = _furniture_polygon(item)
        if polygon is None:
            continue
        hit = False
        for body in bodies:
            try:
                if float(polygon.intersection(body).area) > min_overlap_area_m2:
                    hit = True
                    break
            except Exception:  # noqa: BLE001
                continue
        if hit:
            hits.append(_item_id(item, index))
    # unique, preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for item_id in hits:
        if item_id not in seen:
            seen.add(item_id)
            unique.append(item_id)
    return unique


def elements_outside_rooms(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Walls/openings/furniture neither inside nor on the boundary of any room (+5 cm tolerance).

    Walls and openings normally lie in the wall band between the room polygons, so they count as inside when their
    centreline/centre is close to a room boundary (half the wall thickness + 5 cm).  Furniture counts as inside when
    it reaches into a room; only elements completely outside every room are reported.
    """
    if not isinstance(plan, dict):
        return []
    upm = _plan_upm(plan)
    rooms = [_scale_room(room, upm) for room in plan.get("rooms") or []]
    walls = [_scale_wall(wall, upm) for wall in plan.get("walls") or []]
    openings = [_scale_opening(opening, upm) for opening in plan.get("openings") or []]
    furniture = [_scale_furniture(item, upm) for item in plan.get("furniture") or []]
    room_polygons: list[Polygon] = []
    regions: list[Polygon] = []
    for room in rooms:
        polygon = _room_polygon(room)
        if polygon is not None:
            room_polygons.append(polygon)
            regions.append(polygon.buffer(0.05))
    if not regions:
        return []

    def _near_room(geometry: Any, tolerance: float) -> bool:
        for polygon in room_polygons:
            try:
                if polygon.distance(geometry) <= tolerance:
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False

    rows: list[dict[str, Any]] = []
    groups = (
        ("wall", walls, _wall_rep),
        ("opening", openings, _opening_rep),
        ("furniture", furniture, _furniture_rep),
    )
    for kind, items, representative in groups:
        for index, item in enumerate(items):
            point = representative(item)
            if point is None:
                continue
            inside = any(region.covers(point) for region in regions)
            if not inside and kind == "wall":
                line = _wall_line(item)
                try:
                    thickness = float((item or {}).get("thickness_m") or 0.0)
                except (TypeError, ValueError):
                    thickness = 0.0
                tolerance = max(0.05, max(0.0, thickness) / 2.0 + 0.05)
                inside = line is not None and _near_room(line, tolerance)
            elif not inside and kind == "opening":
                try:
                    thickness = float((item or {}).get("wall_thickness_m") or 0.0)
                except (TypeError, ValueError):
                    thickness = 0.0
                tolerance = max(0.05, max(0.0, thickness) / 2.0 + 0.05)
                inside = _near_room(point, tolerance)
            elif not inside and kind == "furniture":
                polygon = _furniture_polygon(item)
                if polygon is not None:
                    for room_polygon in room_polygons:
                        try:
                            if float(polygon.intersection(room_polygon).area) > 1e-6:
                                inside = True
                                break
                        except Exception:  # noqa: BLE001
                            continue
            if not inside:
                rows.append({"kind": kind, "id": _item_id(item, index)})
    return rows


def find_table_zone(
    plan: dict[str, Any],
    points: Any,
    classes: Any,
    instance_ids: Any,
    instance_labels: dict[Any, Any],
    *,
    offset: tuple[float, float] = (0.0, 0.0),
    room_buffer_m: float = 0.05,
) -> dict[str, Any] | None:
    """The room holding the most classified *table* points (see :data:`TABLE_LABELS`), or ``None``."""
    if not isinstance(plan, dict):
        return None
    upm = _plan_upm(plan)
    rooms = [_scale_room(room, upm) for room in plan.get("rooms") or []]
    if not rooms:
        return None
    xyz = np.asarray(points, dtype=float)
    if xyz.size == 0 or xyz.ndim != 2 or xyz.shape[1] < 2:
        return None
    xy = np.asarray(xyz[:, :2], dtype=float).copy()
    try:
        xy[:, 0] = (xy[:, 0] + float(offset[0])) / upm
        xy[:, 1] = (xy[:, 1] + float(offset[1])) / upm
    except (TypeError, ValueError, IndexError):
        if upm != 1.0:
            xy = xy / upm
    cls = np.asarray(classes).reshape(-1)
    ids = np.asarray(instance_ids).reshape(-1)
    if len(cls) != len(xy) or len(ids) != len(xy):
        return None

    labels: dict[Any, str] = {}
    for key, value in (instance_labels or {}).items():
        normalised = str(value).strip().lower()
        try:
            labels[int(key)] = normalised
        except (TypeError, ValueError):
            labels[str(key)] = normalised

    furniture_mask = np.isin(cls, FURNITURE_CLASSES)
    table_mask = np.zeros(len(xy), dtype=bool)
    for index in range(len(xy)):
        if not furniture_mask[index]:
            continue
        raw_id = ids[index]
        if raw_id in (0, None) or (isinstance(raw_id, float) and raw_id == 0.0):
            continue
        try:
            key: Any = int(raw_id)
        except (TypeError, ValueError):
            key = str(raw_id)
        if labels.get(key) in TABLE_LABELS:
            table_mask[index] = True
    table_count = int(np.count_nonzero(table_mask))
    if table_count == 0:
        return None

    table_xy = xy[table_mask]
    import shapely

    best: tuple[int, dict[str, Any], Polygon] | None = None
    for room in rooms:
        polygon = _room_polygon(room)
        if polygon is None:
            continue
        region = polygon.buffer(room_buffer_m) if room_buffer_m > 0 else polygon
        try:
            inside = shapely.contains_xy(region, table_xy[:, 0], table_xy[:, 1])
            count = int(np.count_nonzero(inside))
        except Exception:  # noqa: BLE001 - fall back to a scalar check
            count = 0
            for x, y in table_xy:
                try:
                    if region.covers(Point(float(x), float(y))):
                        count += 1
                except Exception:  # noqa: BLE001
                    continue
        if count > 0 and (best is None or count > best[0]):
            best = (count, room, polygon)
    if best is None:
        return None
    count, room, polygon = best
    exterior = [[float(x), float(y)] for x, y in polygon.exterior.coords]
    return {
        "room_id": str(room.get("id") if room.get("id") is not None else ""),
        "room_name": str(room.get("name") or ""),
        "table_points": int(count),
        "polygon": exterior,
    }


def zone_polygon_from_settings(
    plan: dict[str, Any], zone: Any
) -> tuple[str, Polygon] | None:
    """Resolve a config zone (``polygon`` / ``box`` / ``room``) to ``(name, polygon)``."""
    if not isinstance(zone, dict):
        return None
    name = str(zone.get("name") or "zone")
    polygon: Polygon | None = None
    if zone.get("polygon"):
        polygon = _polygon(zone.get("polygon"))
    elif zone.get("box"):
        try:
            x0, y0, x1, y1 = (float(value) for value in zone["box"])
            polygon = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        except (TypeError, ValueError, IndexError):
            polygon = None
    elif zone.get("room") is not None:
        target = str(zone.get("room")).strip().lower()
        plan_rooms = (plan.get("rooms") or []) if isinstance(plan, dict) else []
        for room in plan_rooms:
            room_id = str(room.get("id") if room.get("id") is not None else "").lower()
            room_name = str(room.get("name") or "").lower()
            if target and (target in room_id or target in room_name):
                polygon = _room_polygon(room)
                if polygon is not None:
                    break
    if polygon is None or polygon.is_empty:
        return None
    return name, polygon


# --------------------------------------------------------------------------------------------- level / zone counts


def _cleanliness_counts(
    walls: Iterable[Any],
    furniture: Iterable[Any],
    rooms: Iterable[Any],
    zone_polygon: Polygon | None = None,
    *,
    openings: Iterable[Any] | None = None,
    tiny_wall_m: float = 0.30,
    duplicate_distance_m: float = 0.15,
    duplicate_overlap: float = 0.50,
    jitter_min_m: float = 0.01,
    jitter_max_m: float = 0.10,
    zone_buffer_m: float = 0.05,
) -> dict[str, int]:
    """The seven cleanliness counts for one (optionally zone-restricted) element set.

    When ``zone_polygon`` is given the walls / furniture / openings are first restricted to the zone (buffered by
    ``zone_buffer_m``) and ``elements_outside_rooms`` is reported as 0: it is a level-wide check, not a zone check, so a
    zone-restricted run must not re-count the same outside elements for every zone.  The level run (``zone_polygon is
    None``) counts every wall / opening / furniture outside all rooms.
    """
    wall_items = list(walls or [])
    furniture_items = list(furniture or [])
    room_items = list(rooms or [])
    opening_items = list(openings or [])
    if zone_polygon is not None:
        region = (
            zone_polygon.buffer(zone_buffer_m) if zone_buffer_m > 0 else zone_polygon
        )
        wall_items = _restrict_by_point(wall_items, _wall_rep, region)
        furniture_items = _restrict_by_point(furniture_items, _furniture_rep, region)
        opening_items = _restrict_by_point(opening_items, _opening_rep, region)
        outside = 0
    else:
        outside = len(
            elements_outside_rooms(
                {
                    "walls": wall_items,
                    "openings": opening_items,
                    "furniture": furniture_items,
                    "rooms": room_items,
                }
            )
        )
    groups = jitter_groups(
        wall_items,
        min_offset_m=jitter_min_m,
        max_offset_m=jitter_max_m,
        min_overlap=duplicate_overlap,
    )
    return {
        "tiny_wall_fragments": len(
            tiny_wall_fragments(wall_items, tiny_wall_m=tiny_wall_m)
        ),
        "duplicate_wall_pairs": len(
            duplicate_wall_pairs(
                wall_items,
                max_distance_m=duplicate_distance_m,
                min_overlap=duplicate_overlap,
            )
        ),
        "jitter_wall_lines": len(groups),
        "jitter_wall_pieces": int(sum(len(group) - 1 for group in groups)),
        "overlapping_furniture_pairs": len(
            overlapping_furniture_pairs(furniture_items)
        ),
        "furniture_wall_intersections": len(
            furniture_wall_intersections(furniture_items, wall_items)
        ),
        "elements_outside_rooms": int(outside),
    }


def _per_room_counts(
    walls: Iterable[Any],
    furniture: Iterable[Any],
    openings: Iterable[Any],
    rooms: Iterable[Any],
    *,
    room_buffer_m: float,
    zone_polygon: Polygon | None = None,
    tiny_wall_m: float = 0.30,
    duplicate_distance_m: float = 0.15,
    duplicate_overlap: float = 0.50,
    jitter_min_m: float = 0.01,
    jitter_max_m: float = 0.10,
) -> dict[str, dict[str, Any]]:
    """The same seven counts restricted to each room (optionally further restricted to ``zone_polygon``)."""
    wall_items = list(walls or [])
    furniture_items = list(furniture or [])
    opening_items = list(openings or [])
    result: dict[str, dict[str, Any]] = {}
    for index, room in enumerate(rooms or []):
        polygon = _room_polygon(room)
        if polygon is None:
            continue
        region = polygon.buffer(room_buffer_m) if room_buffer_m > 0 else polygon
        if zone_polygon is not None:
            try:
                region = region.intersection(zone_polygon.buffer(0.05))
            except Exception:  # noqa: BLE001
                continue
            if region.is_empty:
                continue
        room_walls = _restrict_by_point(wall_items, _wall_rep, region)
        room_furniture = _restrict_by_point(furniture_items, _furniture_rep, region)
        room_openings = _restrict_by_point(opening_items, _opening_rep, region)
        counts = _cleanliness_counts(
            room_walls,
            room_furniture,
            rooms,
            zone_polygon=polygon,
            openings=room_openings,
            tiny_wall_m=tiny_wall_m,
            duplicate_distance_m=duplicate_distance_m,
            duplicate_overlap=duplicate_overlap,
            jitter_min_m=jitter_min_m,
            jitter_max_m=jitter_max_m,
            zone_buffer_m=room_buffer_m,
        )
        room_id = str(room.get("id") if room.get("id") is not None else index)
        result[room_id] = {"name": str(room.get("name") or ""), **counts}
    return result


def cleanliness_metrics(
    plan: dict[str, Any],
    *,
    points: Any = None,
    classes: Any = None,
    instance_ids: Any = None,
    instance_labels: dict[Any, Any] | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
    zone: dict[str, Any] | None = None,
    auto_zone: bool = False,
    tiny_wall_m: float = 0.30,
    duplicate_distance_m: float = 0.15,
    duplicate_overlap: float = 0.50,
    jitter_min_m: float = 0.01,
    jitter_max_m: float = 0.10,
    room_buffer_m: float = 0.05,
) -> dict[str, Any]:
    """All cleanliness metrics: level counts, per-room counts and (optionally) one zone block."""
    plan = plan if isinstance(plan, dict) else {}
    upm = _plan_upm(plan)
    walls = [_scale_wall(wall, upm) for wall in plan.get("walls") or []]
    furniture = [_scale_furniture(item, upm) for item in plan.get("furniture") or []]
    openings = [_scale_opening(opening, upm) for opening in plan.get("openings") or []]
    rooms = [_scale_room(room, upm) for room in plan.get("rooms") or []]
    # ``zone_polygon_from_settings`` resolves a ``room`` reference on this (metre-normalised) plan.
    zone_plan = {"rooms": rooms, "units_per_metre": 1.0} if upm != 1.0 else plan
    if zone:
        zone = _scale_zone(zone, upm)
    level = _cleanliness_counts(
        walls,
        furniture,
        rooms,
        None,
        openings=openings,
        tiny_wall_m=tiny_wall_m,
        duplicate_distance_m=duplicate_distance_m,
        duplicate_overlap=duplicate_overlap,
        jitter_min_m=jitter_min_m,
        jitter_max_m=jitter_max_m,
    )
    per_room = _per_room_counts(
        walls,
        furniture,
        openings,
        rooms,
        room_buffer_m=room_buffer_m,
        tiny_wall_m=tiny_wall_m,
        duplicate_distance_m=duplicate_distance_m,
        duplicate_overlap=duplicate_overlap,
        jitter_min_m=jitter_min_m,
        jitter_max_m=jitter_max_m,
    )

    auto: dict[str, Any] | None = None
    if (
        auto_zone
        and points is not None
        and classes is not None
        and instance_ids is not None
        and instance_labels is not None
    ):
        try:
            auto = find_table_zone(
                plan,
                points,
                classes,
                instance_ids,
                instance_labels,
                offset=offset,
                room_buffer_m=room_buffer_m,
            )
        except Exception:  # noqa: BLE001 - an auto zone is a convenience, not a requirement
            auto = None

    zone_polygon: Polygon | None = None
    zone_name: str | None = None
    zone_room_id: Any = None
    zone_table_points = 0
    if zone:
        parsed = zone_polygon_from_settings(zone_plan, zone)
        if parsed is not None:
            zone_name, zone_polygon = parsed
            zone_room_id = zone.get("room")
    elif auto is not None:
        try:
            candidate = Polygon(auto["polygon"])
            if not candidate.is_valid:
                candidate = candidate.buffer(0)
            if not candidate.is_empty:
                zone_polygon = candidate
                zone_name = f"auto:{auto['room_id']}"
                zone_room_id = auto["room_id"]
                zone_table_points = int(auto["table_points"])
        except Exception:  # noqa: BLE001
            zone_polygon = None

    zone_result: dict[str, Any] | None = None
    if zone_polygon is not None and not zone_polygon.is_empty:
        region = zone_polygon.buffer(0.05)
        zone_walls = _restrict_by_point(walls, _wall_rep, region)
        zone_furniture = _restrict_by_point(furniture, _furniture_rep, region)
        zone_openings = _restrict_by_point(openings, _opening_rep, region)
        zone_metrics = _cleanliness_counts(
            zone_walls,
            zone_furniture,
            rooms,
            zone_polygon=zone_polygon,
            openings=zone_openings,
            tiny_wall_m=tiny_wall_m,
            duplicate_distance_m=duplicate_distance_m,
            duplicate_overlap=duplicate_overlap,
            jitter_min_m=jitter_min_m,
            jitter_max_m=jitter_max_m,
        )
        zone_per_room = _per_room_counts(
            zone_walls,
            zone_furniture,
            zone_openings,
            rooms,
            room_buffer_m=room_buffer_m,
            zone_polygon=zone_polygon,
            tiny_wall_m=tiny_wall_m,
            duplicate_distance_m=duplicate_distance_m,
            duplicate_overlap=duplicate_overlap,
            jitter_min_m=jitter_min_m,
            jitter_max_m=jitter_max_m,
        )
        zone_result = {
            "name": zone_name or "zone",
            "room_id": zone_room_id,
            "table_points": int(zone_table_points),
            "metrics": zone_metrics,
            "per_room": zone_per_room,
        }

    return {
        "level": level,
        "per_room": per_room,
        "zone": zone_result,
        "auto_zone": auto,
    }


# ---------------------------------------------------------------------------------------------------- registration


def _settings(ctx: Any) -> dict[str, Any]:
    """Bench settings from ``ctx.bench_settings`` or ``samcloud.bench.settings`` (disabled when neither exists)."""
    settings = getattr(ctx, "bench_settings", None)
    if isinstance(settings, dict):
        return settings
    try:
        from samcloud.bench.settings import load_bench_settings
    except Exception:  # noqa: BLE001 - settings module may land in parallel
        return {"cleanliness": {"enabled": False}}
    try:
        loaded = load_bench_settings()
    except Exception:  # noqa: BLE001
        return {"cleanliness": {"enabled": False}}
    if isinstance(loaded, dict):
        return loaded
    return {"cleanliness": {"enabled": False}}


def _cfg_float(cfg: dict[str, Any], name: str, default: float) -> float:
    try:
        value = float(cfg.get(name, default))
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


@register_group(SPECS, kind="indoor")
def cleanliness_metrics_group(ctx: Any) -> dict[str, float]:
    """Registered group: level + optional zone cleanliness metrics, prefixed ``cleanliness.``."""
    settings = _settings(ctx)
    cfg = settings.get("cleanliness") or {}
    if not isinstance(cfg, dict) or not cfg.get("enabled"):
        return {}
    if getattr(ctx, "kind", None) != "indoor":
        return {}
    plan = getattr(ctx, "plan", None)
    if not isinstance(plan, dict):
        return {}

    raw_offset = getattr(ctx, "offset", (0.0, 0.0))
    try:
        offset = (float(raw_offset[0]), float(raw_offset[1]))
    except (TypeError, ValueError, IndexError):
        offset = (0.0, 0.0)

    result = cleanliness_metrics(
        plan,
        points=getattr(ctx, "points", None),
        classes=getattr(ctx, "classes", None),
        instance_ids=getattr(ctx, "instance_ids", None),
        instance_labels=getattr(ctx, "instance_labels", None),
        offset=offset,
        zone=cfg.get("zone"),
        auto_zone=bool(cfg.get("auto_zone", False)),
        tiny_wall_m=_cfg_float(cfg, "tiny_wall_m", 0.30),
        duplicate_distance_m=_cfg_float(cfg, "duplicate_distance_m", 0.15),
        duplicate_overlap=_cfg_float(cfg, "duplicate_overlap", 0.50),
        jitter_min_m=_cfg_float(cfg, "jitter_min_m", 0.01),
        jitter_max_m=_cfg_float(cfg, "jitter_max_m", 0.10),
        room_buffer_m=_cfg_float(cfg, "room_buffer_m", 0.05),
    )
    ctx.cleanliness_result = result

    values: dict[str, float] = {}
    level = result.get("level") or {}
    for key in LEVEL_KEYS:
        values[f"cleanliness.{key}"] = _finite(level.get(key, 0.0))
    zone_result = result.get("zone")
    if isinstance(zone_result, dict):
        metrics = zone_result.get("metrics") or {}
        for key in LEVEL_KEYS:
            values[f"cleanliness.zone.{key}"] = _finite(metrics.get(key, 0.0))
        try:
            table_points = int(zone_result.get("table_points") or 0)
        except (TypeError, ValueError):
            table_points = 0
        values["cleanliness.zone.table_points"] = table_points
    return values


__all__ = [
    "FURNITURE_CLASSES",
    "LEVEL_KEYS",
    "SPECS",
    "TABLE_LABELS",
    "WALL_CLASS",
    "cleanliness_metrics",
    "cleanliness_metrics_group",
    "duplicate_wall_pairs",
    "elements_outside_rooms",
    "find_table_zone",
    "furniture_wall_intersections",
    "jitter_groups",
    "overlapping_furniture_pairs",
    "tiny_wall_fragments",
    "zone_polygon_from_settings",
]
