# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Completeness metrics of the benchmark harness.

Answers "how much of the room is modelled": the share of classified wall / door / window / furniture / overall
points that lies within ``tolerance_m`` of the matching plan geometry, the SAM3 instance match share and the same
coverage per room.  Everything here is pure (plan dict + point arrays in, numbers out) so tests can feed tiny
synthetic scenes; :func:`completeness_metrics_group` is the registered benchmark group and is gated by the
``completeness.enabled`` switch in ``config/bench.yml``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.bench.registry import MetricSpec, register_group
from samcloud.bench.settings import settings_for

WALL_CLASS = 2
DOOR_CLASS = 5
WINDOW_CLASS = 6
FURNITURE_CLASSES = (17, 18, 19)

ROOM_BUFFER_M = 0.05
MAX_POINTS = 400_000

SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("completeness.coverage_all", "higher", 0.02, True),
    MetricSpec("completeness.coverage_wall", "higher", 0.02, True),
    MetricSpec("completeness.coverage_door", "higher", 0.02, False),
    MetricSpec("completeness.coverage_window", "higher", 0.02, False),
    MetricSpec("completeness.coverage_furniture", "higher", 0.02, True),
    MetricSpec("completeness.sam3_instances_total", "higher", 0.0, False),
    MetricSpec("completeness.sam3_instances_matched", "higher", 0.0, False),
    MetricSpec("completeness.sam3_instance_match_share", "higher", 0.02, True),
    MetricSpec("completeness.walls_total", "higher", 0.0, False),
    MetricSpec("completeness.rooms_total", "higher", 0.0, False),
    MetricSpec("completeness.openings_total", "higher", 0.0, False),
    MetricSpec("completeness.furniture_total", "higher", 0.0, False),
)

_ALL_CLASSES = (WALL_CLASS, DOOR_CLASS, WINDOW_CLASS) + FURNITURE_CLASSES


# ------------------------------------------------------------------------------------------------- geometry helpers


def _metres_factor(plan: dict[str, Any]) -> float:
    """Local plan units -> metres (``units_per_metre`` defaults to 1.0)."""
    try:
        units = float(plan.get("units_per_metre") or 1.0)
    except (TypeError, ValueError):
        units = 1.0
    if not math.isfinite(units) or units <= 0.0:
        units = 1.0
    return 1.0 / units


def _scaled(points: Any, factor: float) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.zeros((0, 2), dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 2)
    return np.ascontiguousarray(array[:, :2] * factor)


def _polygon(ring: Any, factor: float) -> Any:
    from shapely.geometry import Polygon

    if isinstance(ring, dict):
        exterior = _scaled(ring.get("exterior") or [], factor)
        holes = [
            _scaled(hole, factor)
            for hole in (ring.get("holes") or [])
            if len(hole or []) >= 3
        ]
        polygon = Polygon(exterior, holes)
    else:
        polygon = Polygon(_scaled(ring or [], factor))
    if polygon.is_empty:
        return polygon
    return polygon if polygon.is_valid else polygon.buffer(0)


def _union(parts: Any) -> Any:
    from shapely.ops import unary_union

    kept = [part for part in parts if part is not None and not part.is_empty]
    return unary_union(kept) if kept else None


def _wall_geometry(walls: list[dict[str, Any]], factor: float) -> Any:
    from shapely.geometry import LineString

    lines: list[Any] = []
    seen: set[tuple[tuple[float, float], ...]] = set()
    for wall in walls:
        for name in ("face_a", "face_b", "centreline"):
            coords = _scaled(wall.get(name) or [], factor)
            if len(coords) < 2:
                continue
            key = tuple((round(float(x), 6), round(float(y), 6)) for x, y in coords)
            if key in seen:
                continue
            seen.add(key)
            lines.append(LineString(coords))
    if not lines:
        return None
    return lines[0] if len(lines) == 1 else _union(lines)


def _opening_polygon(opening: dict[str, Any], factor: float) -> Any:
    from shapely.geometry import Polygon

    centre = np.asarray(opening.get("center") or [0.0, 0.0], dtype=float).reshape(-1)
    if centre.shape[0] < 2:
        return None
    centre = centre[:2] * factor
    # ``*_m`` fields are already metres; only the local-unit centre needs the conversion.
    width = float(opening.get("width_m") or 0.0)
    depth = float(opening.get("wall_thickness_m") or 0.0)
    angle = float(opening.get("axis_angle") or 0.0)
    if width <= 0.0 or depth <= 0.0:
        return None
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-math.sin(angle), math.cos(angle)])
    half_length = width / 2.0
    half_depth = depth / 2.0
    corners = [
        centre - along * half_length - across * half_depth,
        centre + along * half_length - across * half_depth,
        centre + along * half_length + across * half_depth,
        centre - along * half_length + across * half_depth,
    ]
    polygon = Polygon(corners)
    return polygon if polygon.is_valid else polygon.buffer(0)


def _furniture_geometry(furniture: list[dict[str, Any]], factor: float) -> Any:
    polygons = []
    for item in furniture:
        polygon = _polygon(item.get("footprint") or [], factor)
        if polygon is not None and not polygon.is_empty:
            polygons.append(polygon)
    return _union(polygons)


# ----------------------------------------------------------------------------------------------------- coverage


def coverage_share(points_xy: Any, geometry: Any, tolerance_m: float) -> float:
    """Share of ``points_xy`` whose distance to ``geometry`` is at most ``tolerance_m`` (0 when empty)."""
    import shapely

    points = np.asarray(points_xy, dtype=float)
    if points.size == 0:
        return 0.0
    if points.ndim == 1:
        points = points.reshape(-1, 2)
    if geometry is None or getattr(geometry, "is_empty", True):
        return 0.0
    distances = np.asarray(
        shapely.distance(geometry, shapely.points(points[:, :2])), dtype=float
    )
    if distances.size == 0:
        return 0.0
    return float(round(float(np.mean(distances <= float(tolerance_m))), 4))


# ----------------------------------------------------------------------------------------------------- pure metric


def _matching_points(xy: np.ndarray, classes: np.ndarray, selected: Any) -> np.ndarray:
    return xy[np.isin(classes, selected)]


def _instance_groups(
    xy: np.ndarray,
    classes: np.ndarray,
    instance_ids: np.ndarray,
    furniture_geometry: Any,
    tolerance_m: float,
    min_instance_share: float,
) -> list[dict[str, Any]]:
    mask = np.isin(classes, FURNITURE_CLASSES) & (instance_ids > 0)
    rows: list[dict[str, Any]] = []
    for instance_id in sorted({int(value) for value in instance_ids[mask]}):
        points = xy[(instance_ids == instance_id) & np.isin(classes, FURNITURE_CLASSES)]
        share = coverage_share(points, furniture_geometry, tolerance_m)
        rows.append(
            {
                "instance_id": int(instance_id),
                "points": int(len(points)),
                "covered_share": float(share),
                "matched": bool(share >= float(min_instance_share)),
            }
        )
    return rows


def _centroid(points: np.ndarray) -> tuple[float, float] | None:
    if len(points) == 0:
        return None
    mean = np.mean(np.asarray(points, dtype=float)[:, :2], axis=0)
    return float(mean[0]), float(mean[1])


def completeness_metrics(
    plan: dict[str, Any],
    points: Any,
    classes: Any,
    instance_ids: Any = None,
    instance_labels: Any = None,
    *,
    tolerance_m: float = 0.10,
    min_instance_share: float = 0.5,
    offset: tuple[float, float] = (0.0, 0.0),
    point_stride: int = 4,
    level_id: str | None = None,
) -> dict[str, Any]:
    """Coverage, SAM3 instance matching and per-room completeness of one indoor plan against one cloud."""
    import shapely
    from shapely.geometry import Point

    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] < 2:
        raise ValueError("points must be an N x 2/3 array")
    cls = np.asarray(classes).reshape(-1)
    if len(cls) != len(xyz):
        raise ValueError("classes and points differ in length")

    xy = np.ascontiguousarray(xyz[:, :2].astype(float))
    xy[:, 0] += float(offset[0])
    xy[:, 1] += float(offset[1])

    if instance_ids is None:
        ids = np.zeros(len(xy), dtype=np.int64)
    else:
        ids = np.asarray(instance_ids).reshape(-1).astype(np.int64)
        if len(ids) != len(xy):
            ids = np.zeros(len(xy), dtype=np.int64)

    stride = max(1, int(point_stride or 1))
    # Never subsample a tiny cloud so aggressively that whole classes (or instances) disappear from the sample.
    if len(xy) < stride * 10:
        stride = 1
    if len(xy) > MAX_POINTS:
        stride = max(stride, int(math.ceil(len(xy) / float(MAX_POINTS))))
    if stride > 1:
        xy = xy[::stride]
        cls = cls[::stride]
        ids = ids[::stride]

    labels = instance_labels if isinstance(instance_labels, dict) else {}
    factor = _metres_factor(plan)
    walls = list(plan.get("walls") or [])
    openings = list(plan.get("openings") or [])
    rooms = list(plan.get("rooms") or [])
    furniture = list(plan.get("furniture") or [])

    wall_geometry = _wall_geometry(walls, factor)
    opening_polygons = [
        (str(opening.get("kind") or ""), _opening_polygon(opening, factor))
        for opening in openings
    ]
    opening_polygons = [
        (kind, polygon)
        for kind, polygon in opening_polygons
        if polygon is not None and not polygon.is_empty
    ]
    openings_geometry = _union([polygon for _kind, polygon in opening_polygons])
    door_geometry = _union(
        [polygon for kind, polygon in opening_polygons if kind != "window"]
    )
    window_geometry = _union(
        [polygon for kind, polygon in opening_polygons if kind == "window"]
    )
    furniture_geometry = _furniture_geometry(furniture, factor)
    all_geometry = _union([wall_geometry, openings_geometry, furniture_geometry])

    tolerance = float(tolerance_m)
    level: dict[str, Any] = {
        "coverage_all": coverage_share(
            _matching_points(xy, cls, _ALL_CLASSES), all_geometry, tolerance
        ),
        "coverage_wall": coverage_share(
            xy[cls == WALL_CLASS], wall_geometry, tolerance
        ),
        "coverage_door": coverage_share(
            xy[cls == DOOR_CLASS], door_geometry, tolerance
        ),
        "coverage_window": coverage_share(
            xy[cls == WINDOW_CLASS], window_geometry, tolerance
        ),
        "coverage_furniture": coverage_share(
            xy[np.isin(cls, FURNITURE_CLASSES)], furniture_geometry, tolerance
        ),
        "walls_total": int(len(walls)),
        "rooms_total": int(len(rooms)),
        "openings_total": int(len(openings)),
        "furniture_total": int(len(furniture)),
    }

    instance_rows = _instance_groups(
        xy, cls, ids, furniture_geometry, tolerance, float(min_instance_share)
    )
    for row in instance_rows:
        row["label"] = str(labels.get(row["instance_id"], ""))
        row["room"] = None
    instance_points = {
        int(row["instance_id"]): xy[
            (ids == int(row["instance_id"])) & np.isin(cls, FURNITURE_CLASSES)
        ]
        for row in instance_rows
    }
    instance_centroids = {
        instance_id: _centroid(group) for instance_id, group in instance_points.items()
    }
    total_instances = len(instance_rows)
    matched_instances = sum(1 for row in instance_rows if row["matched"])
    level["sam3_instances_total"] = int(total_instances)
    level["sam3_instances_matched"] = int(matched_instances)
    level["sam3_instance_match_share"] = float(
        round(matched_instances / total_instances, 4) if total_instances else 0.0
    )

    wall_midpoints = []
    for wall in walls:
        coords = _scaled(wall.get("centreline") or [], factor)
        if len(coords) < 1:
            continue
        if len(coords) == 1:
            midpoint = coords[0]
        else:
            from shapely.geometry import LineString

            point = LineString(coords).interpolate(0.5, normalized=True)
            midpoint = np.asarray(point.coords[0], dtype=float)
        wall_midpoints.append(Point(float(midpoint[0]), float(midpoint[1])))

    per_room: dict[str, Any] = {}
    for index, room in enumerate(rooms, start=1):
        room_id = str(room.get("id") or f"room_{index:03d}")
        room_geometry = _polygon(room.get("polygon") or [], factor)
        buffered = room_geometry.buffer(ROOM_BUFFER_M)
        if len(xy) and not buffered.is_empty:
            room_mask = np.asarray(
                shapely.contains_xy(buffered, xy[:, 0], xy[:, 1]), dtype=bool
            )
        else:
            room_mask = np.zeros(len(xy), dtype=bool)
        room_xy = xy[room_mask]
        room_cls = cls[room_mask]

        room_values: dict[str, Any] = {
            "name": str(room.get("name") or room_id),
            "coverage_all": coverage_share(
                _matching_points(room_xy, room_cls, _ALL_CLASSES),
                all_geometry,
                tolerance,
            ),
            "coverage_wall": coverage_share(
                room_xy[room_cls == WALL_CLASS], wall_geometry, tolerance
            ),
            "coverage_door": coverage_share(
                room_xy[room_cls == DOOR_CLASS], door_geometry, tolerance
            ),
            "coverage_window": coverage_share(
                room_xy[room_cls == WINDOW_CLASS], window_geometry, tolerance
            ),
            "coverage_furniture": coverage_share(
                room_xy[np.isin(room_cls, FURNITURE_CLASSES)],
                furniture_geometry,
                tolerance,
            ),
            "walls_total": int(
                sum(1 for point in wall_midpoints if buffered.contains(point))
            ),
            "openings_total": int(
                sum(
                    1
                    for opening in openings
                    if _opening_center_point(opening, factor) is not None
                    and buffered.contains(_opening_center_point(opening, factor))
                )
            ),
            "furniture_total": int(
                sum(
                    1
                    for item in furniture
                    if not _polygon(item.get("footprint") or [], factor).is_empty
                    and buffered.contains(
                        _polygon(
                            item.get("footprint") or [], factor
                        ).representative_point()
                    )
                )
            ),
        }

        room_instances = 0
        room_matched = 0
        for row in instance_rows:
            centroid = instance_centroids.get(int(row["instance_id"]))
            if centroid is None:
                continue
            if buffered.contains(Point(centroid[0], centroid[1])):
                room_instances += 1
                if row["matched"]:
                    room_matched += 1
                if row["room"] is None:
                    row["room"] = room_id
        room_values["sam3_instances_total"] = int(room_instances)
        room_values["sam3_instances_matched"] = int(room_matched)
        room_values["sam3_instance_match_share"] = float(
            round(room_matched / room_instances, 4) if room_instances else 0.0
        )
        per_room[room_id] = room_values

    return {
        "level": level,
        "per_room": per_room,
        "instance_rows": instance_rows,
        "level_id": level_id,
    }


def _opening_center_point(opening: dict[str, Any], factor: float) -> Any:
    from shapely.geometry import Point

    centre = np.asarray(opening.get("center") or [], dtype=float).reshape(-1)
    if centre.shape[0] < 2:
        return None
    return Point(float(centre[0] * factor), float(centre[1] * factor))


# -------------------------------------------------------------------------------------------------------- group


@register_group(SPECS, kind="indoor")
def completeness_metrics_group(ctx: Any) -> dict[str, float]:
    """Registered indoor group: only numeric level values, prefixed ``completeness.``."""
    settings = settings_for(ctx)
    cfg = settings.get("completeness") or {}
    if not cfg.get("enabled"):
        return {}
    if getattr(ctx, "kind", None) != "indoor":
        return {}
    plan = getattr(ctx, "plan", None)
    points = getattr(ctx, "points", None)
    classes = getattr(ctx, "classes", None)
    if not isinstance(plan, dict) or points is None or classes is None:
        return {}

    offset = getattr(ctx, "offset", (0.0, 0.0)) or (0.0, 0.0)
    result = completeness_metrics(
        plan,
        points,
        classes,
        getattr(ctx, "instance_ids", None),
        getattr(ctx, "instance_labels", None),
        tolerance_m=float(cfg.get("tolerance_m", 0.10)),
        min_instance_share=float(cfg.get("min_instance_share", 0.50)),
        offset=offset,
        point_stride=int(cfg.get("point_stride", 4)),
        level_id=getattr(ctx, "level", None),
    )
    ctx.completeness_result = result
    return {
        f"completeness.{key}": value
        for key, value in (result.get("level") or {}).items()
    }


__all__ = [
    "DOOR_CLASS",
    "FURNITURE_CLASSES",
    "SPECS",
    "WALL_CLASS",
    "WINDOW_CLASS",
    "completeness_metrics",
    "completeness_metrics_group",
    "coverage_share",
]
