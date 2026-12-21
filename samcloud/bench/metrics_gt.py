# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ground-truth measurement metrics of the benchmark harness.

The benchmark compares the plan model with values measured in reality.  The reality values live in the project's
``reports/gt_measures.csv`` (one row per measured value) and, optionally, an outline in ``reports/gt_outline.json``.
This module reads both, maps every row to the matching element of the plan model and reports the absolute error
statistics.  It never raises: a missing / malformed file simply contributes no metric.

The group is registered for ``kind="indoor"`` and is gated by the ``ground_truth`` section of the bench settings
(``enabled`` plus the two optional file names).  The settings loader is imported lazily so this module does not depend
on the parallel settings work package; a context carrying ``bench_settings`` as a dict is used directly.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.bench.registry import MetricSpec, register_group

MEASURES_FILE = "reports/gt_measures.csv"
OUTLINE_FILE = "reports/gt_outline.json"

WALL_KINDS = ("exterior", "interior", "partition")
MEASURE_KINDS = (
    "wall_thickness",
    "opening_width",
    "opening_height",
    "opening_sill",
    "opening_head",
    "room_area",
    "ceiling_height",
    "room_width",
    "room_length",
    "wall_length",
)
ELEMENT_ALIASES = (
    "element",
    "hint",
    "room",
    "target",
    "element_room",
    "element_room_hint",
    "element_or_room",
    "room_hint",
)
VALUE_ALIASES = ("value_m", "value", "metres", "metres_m")
OUTLINE_POINT_KEYS = ("polygon", "outline", "points")

SAMPLE_STEP_M = 0.10

SPECS = (
    MetricSpec(
        "gt.measure_error_mean_m",
        "lower",
        0.005,
        True,
        False,
        "mean ground-truth measure error (m)",
    ),
    MetricSpec(
        "gt.measure_error_p90_m",
        "lower",
        0.005,
        True,
        False,
        "p90 ground-truth measure error (m)",
    ),
    MetricSpec(
        "gt.measure_error_max_m",
        "lower",
        0.0,
        False,
        False,
        "max ground-truth measure error (m)",
    ),
    MetricSpec(
        "gt.measure_matched_count",
        "higher",
        0.0,
        False,
        False,
        "ground-truth measures matched to the model",
    ),
    MetricSpec(
        "gt.measure_rows", "higher", 0.0, False, False, "ground-truth measure rows"
    ),
    MetricSpec(
        "gt.outline_mean_m",
        "lower",
        0.005,
        True,
        False,
        "mean model-wall to ground-truth outline distance (m)",
    ),
    MetricSpec(
        "gt.outline_p90_m",
        "lower",
        0.005,
        True,
        False,
        "p90 model-wall to ground-truth outline distance (m)",
    ),
    MetricSpec(
        "gt.outline_points",
        "higher",
        0.0,
        False,
        False,
        "sampled model-wall points against the outline",
    ),
)


# ------------------------------------------------------------------------------------------------------ helpers


def _settings(ctx: Any) -> dict[str, Any]:
    """Bench settings of the run: the context dict when present, else the lazily imported loader, else disabled."""
    settings = getattr(ctx, "bench_settings", None)
    if isinstance(settings, dict):
        return settings
    try:
        from samcloud.bench.settings import load_bench_settings

        loaded = load_bench_settings()
        if isinstance(loaded, dict):
            return loaded
    except Exception:  # noqa: BLE001 - the settings work package may not be present yet
        pass
    return {"ground_truth": {"enabled": False}}


def _normalise_header(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s\-/&]+", "_", text)
    return text.strip("_")


def _normalise_kind(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    for suffix in ("_m2", "_m"):
        if text.endswith(suffix) and text[: -len(suffix)] in MEASURE_KINDS:
            return text[: -len(suffix)]
    return text


def _upm(plan: dict[str, Any]) -> float:
    try:
        value = float(plan.get("units_per_metre") or 1.0)
    except (TypeError, ValueError):
        return 1.0
    return value if math.isfinite(value) and value > 0 else 1.0


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_point(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x, y = _finite(value[0]), _finite(value[1])
    if x is None or y is None:
        return None
    return [x, y]


def _as_points(value: Any) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        return []
    points: list[list[float]] = []
    for item in value:
        point = _as_point(item)
        if point is not None:
            points.append(point)
    return points


def _polygon_points(polygon: Any) -> list[list[float]]:
    if isinstance(polygon, dict):
        return _as_points(polygon.get("exterior") or polygon.get("points") or [])
    return _as_points(polygon)


def _resolve(project: Path, path: Any, default: str) -> Path:
    if path is None or str(path).strip() == "":
        return project / default
    candidate = Path(str(path))
    return candidate if candidate.is_absolute() else project / candidate


# ------------------------------------------------------------------------------------------------------ measures


def load_gt_measures(
    project: Path | str, *, path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Rows of ``reports/gt_measures.csv`` (or ``path``); malformed rows are skipped, never raises."""
    project = Path(project)
    source = _resolve(project, path, MEASURES_FILE)
    try:
        handle = source.open("r", encoding="utf-8-sig", newline="")
    except (OSError, ValueError):
        return []
    rows: list[dict[str, Any]] = []
    with handle:
        try:
            reader = csv.DictReader(handle)
            mapping = {
                _normalise_header(name): name for name in (reader.fieldnames or [])
            }
        except (csv.Error, UnicodeDecodeError):
            return []
        kind_key = mapping.get("kind")
        value_key = next(
            (mapping[alias] for alias in VALUE_ALIASES if alias in mapping), None
        )
        hint_key = next(
            (mapping[alias] for alias in ELEMENT_ALIASES if alias in mapping), None
        )
        if kind_key is None or value_key is None:
            return []
        try:
            for raw in reader:
                kind = str(raw.get(kind_key) or "").strip().lower()
                value = _finite(raw.get(value_key))
                if not kind or value is None:
                    continue
                hint = str(raw.get(hint_key) or "").strip() if hint_key else ""
                rows.append({"kind": kind, "hint": hint, "value_m": value})
        except (csv.Error, UnicodeDecodeError, TypeError, ValueError):
            pass
    return rows


# ------------------------------------------------------------------------------------------------------ model lookup


def _walls(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [wall for wall in (plan.get("walls") or []) if isinstance(wall, dict)]


def _openings(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        opening for opening in (plan.get("openings") or []) if isinstance(opening, dict)
    ]


def _rooms(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [room for room in (plan.get("rooms") or []) if isinstance(room, dict)]


def _find_by_id(items: list[dict[str, Any]], hint: str) -> dict[str, Any] | None:
    if not hint:
        return items[0] if len(items) == 1 else None
    for item in items:
        if str(item.get("id") or "") == hint:
            return item
    lowered = hint.lower()
    matches = [item for item in items if lowered in str(item.get("id") or "").lower()]
    return matches[0] if len(matches) == 1 else None


def _find_wall(plan: dict[str, Any], hint: str) -> dict[str, Any] | None:
    return _find_by_id(_walls(plan), hint)


def _find_opening(plan: dict[str, Any], hint: str) -> dict[str, Any] | None:
    return _find_by_id(_openings(plan), hint)


def _find_room(plan: dict[str, Any], hint: str) -> dict[str, Any] | None:
    rooms = _rooms(plan)
    if not hint:
        return None
    lowered = hint.lower()
    for room in rooms:
        if str(room.get("id") or "").lower() == lowered:
            return room
    for room in rooms:
        if str(room.get("name") or "").lower() == lowered:
            return room
    for room in rooms:
        if (
            lowered in str(room.get("id") or "").lower()
            or lowered in str(room.get("name") or "").lower()
        ):
            return room
    return None


def _line_length(points: list[list[float]]) -> float:
    total = 0.0
    for first, second in zip(points, points[1:]):
        total += math.hypot(second[0] - first[0], second[1] - first[1])
    return total


def _rectangle_dimensions(points: list[list[float]]) -> tuple[float, float] | None:
    if len(points) < 3:
        return None
    try:
        from shapely.geometry import MultiPoint, Polygon

        polygon = Polygon(points)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty:
            polygon = MultiPoint(points).convex_hull
        rectangle = polygon.minimum_rotated_rectangle
        coords = list(rectangle.exterior.coords)
    except Exception:  # noqa: BLE001 - a degenerate footprint simply has no size
        return None
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    if len(coords) < 4:
        return None
    edges = [
        math.hypot(
            coords[(index + 1) % len(coords)][0] - coords[index][0],
            coords[(index + 1) % len(coords)][1] - coords[index][1],
        )
        for index in range(len(coords))
    ]
    return max(edges), min(edges)


def model_value_for(
    kind: str, hint: str, plan: dict[str, Any]
) -> tuple[float | None, str | None]:
    """The plan-model value for one ground-truth row, or ``(None, reason)`` when it cannot be matched."""
    name = _normalise_kind(kind)
    hint = str(hint or "").strip()
    plan = plan if isinstance(plan, dict) else {}
    upm = _upm(plan)

    if name == "wall_thickness":
        wall = _find_wall(plan, hint)
        if wall is None:
            return None, f"wall not found for hint {hint!r}"
        value = _finite(wall.get("thickness_m"))
        return (
            (value, None)
            if value is not None
            else (None, f"wall {hint!r} has no thickness_m")
        )

    if name in ("opening_width", "opening_height", "opening_sill", "opening_head"):
        opening = _find_opening(plan, hint)
        if opening is None:
            return None, f"opening not found for hint {hint!r}"
        if name == "opening_width":
            value = _finite(opening.get("width_m"))
        elif name == "opening_sill":
            value = _finite(opening.get("sill_m"))
        elif name == "opening_head":
            value = _finite(opening.get("head_m"))
        else:
            sill, head = _finite(opening.get("sill_m")), _finite(opening.get("head_m"))
            value = None if sill is None or head is None else head - sill
        if value is None:
            return None, f"opening {hint!r} has no {name} value"
        return value, None

    if name == "room_area":
        room = _find_room(plan, hint)
        if room is None:
            return None, f"room not found for hint {hint!r}"
        value = _finite(room.get("area_m2"))
        return (
            (value, None)
            if value is not None
            else (None, f"room {hint!r} has no area_m2")
        )

    if name == "ceiling_height":
        room = _find_room(plan, hint) if hint else None
        top = _finite(room.get("ceiling_z")) if room is not None else None
        bottom = _finite(room.get("floor_z")) if room is not None else None
        if top is None:
            top = _finite(plan.get("ceiling_z"))
        if bottom is None:
            bottom = _finite(plan.get("floor_z"))
        if top is None or bottom is None:
            return None, "no ceiling_z / floor_z in the plan"
        return (top - bottom) / upm, None

    if name in ("room_width", "room_length"):
        room = _find_room(plan, hint)
        if room is None:
            return None, f"room not found for hint {hint!r}"
        dimensions = _rectangle_dimensions(_polygon_points(room.get("polygon")))
        if dimensions is None:
            return None, f"room {hint!r} has no usable polygon"
        long_side, short_side = dimensions
        value = (long_side if name == "room_length" else short_side) / upm
        return value, None

    if name == "wall_length":
        wall = _find_wall(plan, hint)
        if wall is None:
            return None, f"wall not found for hint {hint!r}"
        centreline = _as_points(wall.get("centreline"))
        if len(centreline) < 2:
            return None, f"wall {hint!r} has no centreline"
        return _line_length(centreline) / upm, None

    return None, f"unsupported kind {kind!r}"


# ------------------------------------------------------------------------------------------------------ measures metrics


def gt_measure_metrics(
    plan: dict[str, Any],
    project: Path | str,
    *,
    measures_file: Path | str | None = None,
) -> dict[str, Any]:
    """Measure error statistics against the ground-truth CSV; ``{}`` when there are no rows."""
    rows = load_gt_measures(project, path=measures_file)
    if not rows:
        return {}

    per_measure: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    errors: list[float] = []
    for row in rows:
        model, note = model_value_for(row["kind"], row["hint"], plan)
        if model is None:
            reason = note or "not matched"
            status = "skipped" if reason.startswith("unsupported") else "unmatched"
            per_measure.append(
                {
                    "kind": row["kind"],
                    "hint": row["hint"],
                    "gt_m": row["value_m"],
                    "model_m": None,
                    "error_m": None,
                    "status": status,
                }
            )
            skipped.append({"kind": row["kind"], "hint": row["hint"], "reason": reason})
            continue
        error = abs(model - row["value_m"])
        errors.append(error)
        per_measure.append(
            {
                "kind": row["kind"],
                "hint": row["hint"],
                "gt_m": row["value_m"],
                "model_m": model,
                "error_m": round(error, 4),
                "status": "matched",
            }
        )

    level: dict[str, Any] = {
        "measure_matched_count": len(errors),
        "measure_rows": len(rows),
    }
    if errors:
        array = np.asarray(errors, dtype=float)
        level.update(
            {
                "measure_error_mean_m": round(float(np.mean(array)), 4),
                "measure_error_p90_m": round(float(np.percentile(array, 90)), 4),
                "measure_error_max_m": round(float(np.max(array)), 4),
            }
        )
    return {"level": level, "per_measure": per_measure, "skipped": skipped}


# ------------------------------------------------------------------------------------------------------ outline


def load_gt_outline(
    project: Path | str, *, path: Path | str | None = None
) -> list[list[float]] | None:
    """The ground-truth outline as ``[[x, y], ...]`` or ``None`` when absent / unusable."""
    project = Path(project)
    source = _resolve(project, path, OUTLINE_FILE)
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None

    if isinstance(data, dict):
        collected: list[list[float]] = []
        for key in OUTLINE_POINT_KEYS:
            if key in data:
                collected = _as_points(data[key])
                if collected:
                    break
        if not collected and "exterior" in data:
            exterior = data["exterior"]
            collected = _as_points(
                exterior.get("exterior") if isinstance(exterior, dict) else exterior
            )
        return collected or None

    points = _as_points(data)
    return points or None


def _sample_wall(
    wall: dict[str, Any], upm: float, step_m: float
) -> list[tuple[float, float]]:
    centreline = _as_points(wall.get("centreline"))
    samples: list[tuple[float, float]] = []
    for first, second in zip(centreline, centreline[1:]):
        length_local = math.hypot(second[0] - first[0], second[1] - first[1])
        if length_local <= 0:
            samples.append((first[0] / upm, first[1] / upm))
            continue
        steps = max(1, int(math.ceil((length_local / upm) / step_m)))
        for index in range(steps + 1):
            fraction = index / steps
            x = (first[0] + (second[0] - first[0]) * fraction) / upm
            y = (first[1] + (second[1] - first[1]) * fraction) / upm
            samples.append((x, y))
    return samples


def outline_metrics(
    plan: dict[str, Any], outline: list[list[float]] | None
) -> dict[str, Any]:
    """Distance of sampled exterior-wall centrelines to the ground-truth outline boundary."""
    points = _as_points(outline or [])
    if len(points) < 3:
        return {}
    plan = plan if isinstance(plan, dict) else {}
    upm = _upm(plan)
    walls = [
        wall
        for wall in _walls(plan)
        if str(wall.get("kind") or "").lower() == "exterior"
    ]
    if not walls:
        walls = _walls(plan)
    if not walls:
        return {}

    coords = [(x, y) for x, y in points]
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    try:
        from shapely.geometry import LineString, Point

        boundary = LineString(coords)
    except Exception:  # noqa: BLE001 - a degenerate outline contributes no metric
        return {}

    samples: list[tuple[float, float]] = []
    for wall in walls:
        samples.extend(_sample_wall(wall, upm, SAMPLE_STEP_M))
    if not samples:
        return {}

    distances = [boundary.distance(Point(x, y)) for x, y in samples]
    array = np.asarray(distances, dtype=float)
    return {
        "outline_mean_m": round(float(np.mean(array)), 4),
        "outline_p90_m": round(float(np.percentile(array, 90)), 4),
        "outline_points": int(len(samples)),
    }


# ------------------------------------------------------------------------------------------------------ merged metrics


def gt_metrics(
    plan: dict[str, Any],
    project: Path | str,
    *,
    measures_file: Path | str | None = None,
    outline_file: Path | str | None = None,
) -> dict[str, Any]:
    """Ground-truth measure + outline metrics; either part may be absent."""
    project = Path(project)
    measures = gt_measure_metrics(plan, project, measures_file=measures_file)
    outline = load_gt_outline(project, path=outline_file)
    outline_level = outline_metrics(plan, outline) if outline is not None else {}

    level: dict[str, Any] = {}
    level.update(measures.get("level") or {})
    level.update(outline_level)
    result: dict[str, Any] = {
        "level": level,
        "per_measure": measures.get("per_measure") or [],
    }
    if measures.get("skipped"):
        result["skipped"] = measures["skipped"]
    return result


# ------------------------------------------------------------------------------------------------------ registration


@register_group(SPECS, kind="indoor")
def gt_metrics_group(ctx: Any) -> dict[str, float]:
    """Registered ground-truth group (indoor only); returns ``gt.*`` values for the numeric level metrics."""
    cfg = _settings(ctx).get("ground_truth") or {}
    if not isinstance(cfg, dict) or not cfg.get("enabled"):
        return {}
    if getattr(ctx, "kind", None) != "indoor":
        return {}
    plan = getattr(ctx, "plan", None)
    project = getattr(ctx, "project", None)
    if not isinstance(plan, dict) or project is None:
        return {}
    project = Path(project)

    measures_file = cfg.get("measures_file")
    outline_file = cfg.get("outline_file")
    result = gt_metrics(
        plan,
        project,
        measures_file=measures_file,
        outline_file=outline_file,
    )
    ctx.gt_result = result

    values: dict[str, float] = {}
    for key, value in (result.get("level") or {}).items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            values[f"gt.{key}"] = number
    return values


__all__ = [
    "MEASURES_FILE",
    "OUTLINE_FILE",
    "SPECS",
    "gt_measure_metrics",
    "gt_metrics",
    "gt_metrics_group",
    "load_gt_measures",
    "load_gt_outline",
    "model_value_for",
    "outline_metrics",
]
