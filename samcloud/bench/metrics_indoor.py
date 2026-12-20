# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor point-fit metrics of the benchmark harness.

Ported from the round-5 reference analysis (scratchpad ``p08``; the logic is re-implemented here, nothing is imported
from the scratchpad):

* per wall: share of the sampled wall faces within 10 cm / 20 cm of classified wall points, plus the median distance
* furniture: footprint IoU against classified furniture points, items without points
* kitchen: footprint area and coverage by classified kitchen points

The functions are pure (plan dict / point arrays in, numbers out) so the tests can feed tiny synthetic scenes.  The
file loaders at the bottom read the shadow project's own outputs.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from samcloud.bench.registry import MetricSpec

WALL_CLASS = 2
FURNITURE_CLASSES = (17, 18, 19)
KITCHEN_CLASS = 18
KITCHEN_FAMILIES = ("kitchen", "worktop", "bar_top")
KITCHEN_LABELS = (
    "Herd",
    "Backofen",
    "Kühlschrank",
    "Spüle",
    "Theke",
    "Oberschrank",
    "Unterschrank",
    "Arbeitsplatte",
)
WALL_Z = (0.3, 2.0)
FURNITURE_Z = (0.05, 2.2)
KITCHEN_Z = (0.05, 2.4)
CELL_M = 0.05
MIN_CELL_POINTS = 3
MIN_ITEM_CELLS = 10
WEAK_SHARE = 0.40

SPECS: dict[str, MetricSpec] = {
    "wall_face_within10cm": MetricSpec(
        "wall_face_within10cm",
        "higher",
        0.0,
        False,
        False,
        "wall face share within 10 cm",
    ),
    "wall_face_within20cm": MetricSpec(
        "wall_face_within20cm",
        "higher",
        0.02,
        True,
        False,
        "wall face share within 20 cm",
    ),
    "wall_face_median_m": MetricSpec(
        "wall_face_median_m",
        "lower",
        0.01,
        False,
        False,
        "wall face median distance (m)",
    ),
    "walls_weak_count": MetricSpec(
        "walls_weak_count", "lower", 0.0, False, False, "walls with < 40 % within 10 cm"
    ),
    "wall_face_samples": MetricSpec(
        "wall_face_samples", "higher", 0.0, False, False, "wall face samples"
    ),
    "furniture_iou": MetricSpec(
        "furniture_iou", "higher", 0.02, True, False, "furniture footprint IoU"
    ),
    "furniture_items_without_points_count": MetricSpec(
        "furniture_items_without_points_count",
        "lower",
        0.0,
        True,
        False,
        "furniture items without points",
    ),
    "furniture_cells_covered": MetricSpec(
        "furniture_cells_covered",
        "higher",
        0.02,
        False,
        False,
        "furniture point cells inside a footprint",
    ),
    "furniture_footprint_area_m2": MetricSpec(
        "furniture_footprint_area_m2",
        "higher",
        0.05,
        False,
        False,
        "furniture footprint area (m2)",
    ),
    "furniture_point_cells_area_m2": MetricSpec(
        "furniture_point_cells_area_m2",
        "higher",
        0.05,
        False,
        False,
        "furniture point cell area (m2)",
    ),
    "kitchen_footprint_area_m2": MetricSpec(
        "kitchen_footprint_area_m2",
        "higher",
        0.05,
        False,
        False,
        "kitchen footprint area (m2)",
    ),
    "kitchen_coverage": MetricSpec(
        "kitchen_coverage", "higher", 0.02, True, False, "kitchen point coverage"
    ),
}


# ------------------------------------------------------------------------------------------------- geometry helpers


def _xy(points: Any) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.zeros((0, 2), dtype=float)
    array = (
        array.reshape(-1, array.shape[-1]) if array.ndim > 1 else array.reshape(-1, 1)
    )
    if array.shape[1] < 2:
        raise ValueError("points need at least x and y")
    return np.ascontiguousarray(array[:, :2])


def _polygon(ring: Any) -> Any:
    from shapely.geometry import Polygon

    if isinstance(ring, dict):
        exterior = ring.get("exterior") or []
        holes = ring.get("holes") or []
        polygon = Polygon(exterior, holes)
    else:
        polygon = Polygon(ring or [])
    if polygon.is_empty:
        return polygon
    return polygon if polygon.is_valid else polygon.buffer(0)


def _union(polygons: Iterable[Any]) -> Any:
    from shapely.ops import unary_union

    parts = [
        polygon for polygon in polygons if polygon is not None and not polygon.is_empty
    ]
    return unary_union(parts) if parts else None


def _sample_segment(start: Any, end: Any, step_m: float) -> np.ndarray:
    a = np.asarray(start, dtype=float)[:2]
    b = np.asarray(end, dtype=float)[:2]
    length = float(np.linalg.norm(b - a))
    count = max(2, int(length / max(step_m, 1e-6)) + 1)
    t = np.linspace(0.0, 1.0, count)
    return np.column_stack((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))


def wall_face_samples(
    wall: dict[str, Any],
    *,
    step_m: float = 0.05,
    faces: tuple[str, ...] = ("face_a", "face_b"),
) -> np.ndarray:
    """Sample points along the wall faces (first -> last vertex, like the reference analysis)."""
    rows: list[np.ndarray] = []
    for name in faces:
        face = wall.get(name) or []
        if len(face) >= 2:
            rows.append(_sample_segment(face[0], face[-1], step_m))
    return np.vstack(rows) if rows else np.zeros((0, 2), dtype=float)


def _line_length(line: Any) -> float:
    points = np.asarray(line or [], dtype=float)
    if points.ndim != 2 or len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum())


# --------------------------------------------------------------------------------------------------- wall face fit


def wall_face_fit(
    walls: list[dict[str, Any]],
    wall_points: Any,
    *,
    step_m: float = 0.05,
    point_stride: int = 2,
    faces: tuple[str, ...] = ("face_a", "face_b"),
    weak_share: float = WEAK_SHARE,
) -> dict[str, Any]:
    """Per-wall distance of the wall faces to the nearest classified wall point.

    Returns the aggregate shares within 10 cm / 20 cm, the median distance, the weak walls and the per-wall table.
    With no classified wall points every share is 0 (the plan is unsupported, not perfect).
    """
    from scipy.spatial import cKDTree

    points = _xy(wall_points)
    stride = max(1, int(point_stride))
    distances: list[np.ndarray] = []
    per_wall: list[dict[str, Any]] = []
    tree = cKDTree(points[::stride]) if len(points) else None
    for wall in walls:
        wall_id = str(wall.get("id") or "")
        samples = wall_face_samples(wall, step_m=step_m, faces=faces)
        length = _line_length(wall.get("centreline"))
        if tree is None or len(samples) == 0:
            per_wall.append(
                {
                    "id": wall_id,
                    "kind": str(wall.get("kind") or ""),
                    "median_m": None,
                    "within10cm": 0.0,
                    "within20cm": 0.0,
                    "length_m": round(length, 2),
                }
            )
            continue
        values, _index = tree.query(samples)
        values = np.asarray(values, dtype=float)
        distances.append(values)
        per_wall.append(
            {
                "id": wall_id,
                "kind": str(wall.get("kind") or ""),
                "median_m": round(float(np.median(values)), 3),
                "within10cm": round(float(np.mean(values < 0.10)), 3),
                "within20cm": round(float(np.mean(values < 0.20)), 3),
                "length_m": round(length, 2),
            }
        )
    if distances:
        all_values = np.concatenate(distances)
        median = float(np.median(all_values))
        within10 = float(np.mean(all_values < 0.10))
        within20 = float(np.mean(all_values < 0.20))
    else:
        median, within10, within20 = 0.0, 0.0, 0.0
    weak = [row["id"] for row in per_wall if row["within10cm"] < weak_share]
    return {
        "wall_face_median_m": round(median, 4),
        "wall_face_within10cm": round(within10, 4),
        "wall_face_within20cm": round(within20, 4),
        "walls_weak_count": len(weak),
        "walls_weak": weak,
        "wall_face_samples": int(sum(len(item) for item in distances)),
        "per_wall": per_wall,
    }


def estimate_offset(
    walls: list[dict[str, Any]],
    wall_points: Any,
    *,
    coarse_m: float = 3.0,
    coarse_step_m: float = 0.1,
    refine_steps: tuple[float, ...] = (0.05, 0.02),
    point_stride: int = 3,
    sample_step_m: float = 0.1,
    max_points: int = 600_000,
) -> tuple[float, float]:
    """The (dx, dy) that moves the cloud onto the plan (reference analysis ``fit.py``).

    A coarse grid around ``mean(plan face samples) - median(cloud points)`` followed by two refinements.  Returns
    ``(0.0, 0.0)`` when there is nothing to fit.
    """
    from scipy.spatial import cKDTree

    points = _xy(wall_points)
    samples = (
        np.vstack([wall_face_samples(wall, step_m=sample_step_m) for wall in walls])
        if walls
        else np.zeros((0, 2))
    )
    if len(points) == 0 or len(samples) == 0:
        return 0.0, 0.0
    stride = max(1, int(point_stride), int(math.ceil(len(points) / max(1, max_points))))
    sparse = points[::stride]
    tree = cKDTree(sparse)
    guess = samples.mean(axis=0) - np.median(sparse, axis=0)

    best_offset = np.asarray(guess, dtype=float)
    best_score = float(np.median(tree.query(samples - best_offset)[0]))
    for dx in np.arange(-coarse_m, coarse_m + 1e-9, coarse_step_m):
        for dy in np.arange(-coarse_m, coarse_m + 1e-9, coarse_step_m):
            offset = guess + np.array([dx, dy])
            score = float(np.median(tree.query(samples - offset)[0]))
            if score < best_score:
                best_score, best_offset = score, offset
    for step in refine_steps:
        base = best_offset.copy()
        for dx in np.arange(-0.2, 0.2 + 1e-9, step):
            for dy in np.arange(-0.2, 0.2 + 1e-9, step):
                offset = base + np.array([dx, dy])
                score = float(np.median(tree.query(samples - offset)[0]))
                if score < best_score:
                    best_score, best_offset = score, offset
    return float(best_offset[0]), float(best_offset[1])


def offset_from_plan_frame(
    plan: dict[str, Any],
    *,
    applied_rotation: Any = None,
    tolerance: float = 1e-6,
) -> tuple[float, float] | None:
    """The exact cloud-to-plan translation recorded in the plan frame, or ``None``.

    The DXF/plan pipeline writes plan coordinates as ``((raw - origin) * scale) @ rotation.T`` (see
    :class:`samcloud.dxf.las_source.Frame`), while :func:`load_classified_points` only applies the alignment
    rotation.  When the loader's rotation matches the plan frame rotation this is exactly
    ``-origin * scale @ rotation.T``.  A scale other than 1 (or a different loader rotation) cannot be expressed
    as a pure translation, so the caller falls back to :func:`estimate_offset`.
    """
    frame = plan.get("frame") if isinstance(plan, dict) else None
    if not isinstance(frame, dict):
        return None
    raw_origin = frame.get("origin")
    raw_rotation = frame.get("rotation")
    if raw_origin is None or raw_rotation is None:
        return None
    try:
        origin = np.asarray(raw_origin, dtype=float).reshape(-1)
        rotation = np.asarray(raw_rotation, dtype=float)
        scale = float(frame.get("scale_factor", frame.get("scale", 1.0)))
    except (TypeError, ValueError, IndexError):
        return None
    if origin.shape != (3,) or rotation.shape != (3, 3):
        return None
    if not np.isfinite(origin).all() or not np.isfinite(rotation).all():
        return None
    if not math.isfinite(scale) or scale <= 0.0:
        return None
    if not math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return None
    if applied_rotation is None:
        # ``load_classified_points`` applies no rotation when state.json has none; only an identity plan
        # frame can then be matched by a pure translation.
        if not np.allclose(rotation, np.eye(3), atol=tolerance):
            return None
    else:
        applied = np.asarray(applied_rotation, dtype=float)
        if applied.shape != (3, 3) or not np.allclose(
            applied, rotation, atol=tolerance
        ):
            return None
    offset = (-origin * scale) @ rotation.T
    if not np.isfinite(offset).all():
        return None
    return float(offset[0]), float(offset[1])


# ------------------------------------------------------------------------------------------------------ furniture


def _occupied_cells(
    points: Any, *, cell_m: float = CELL_M, min_points: int = MIN_CELL_POINTS
) -> np.ndarray:
    xy = _xy(points)
    if len(xy) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    cells = np.floor(xy / cell_m).astype(np.int64)
    unique, counts = np.unique(cells, axis=0, return_counts=True)
    return unique[counts >= max(1, int(min_points))]


def _cells_in(
    geometry: Any, cells: np.ndarray, *, cell_m: float = CELL_M
) -> np.ndarray:
    if geometry is None or geometry.is_empty or len(cells) == 0:
        return np.zeros(0, dtype=bool)
    import shapely

    centres = (np.asarray(cells, dtype=float) + 0.5) * cell_m
    return np.asarray(
        shapely.contains_xy(geometry, centres[:, 0], centres[:, 1]), dtype=bool
    )


def _footprint_cells(geometry: Any, *, cell_m: float = CELL_M) -> np.ndarray:
    if geometry is None or geometry.is_empty:
        return np.zeros((0, 2), dtype=np.int64)
    minx, miny, maxx, maxy = geometry.bounds
    i0, i1 = int(math.floor(minx / cell_m)), int(math.ceil(maxx / cell_m))
    j0, j1 = int(math.floor(miny / cell_m)), int(math.ceil(maxy / cell_m))
    if (i1 - i0 + 1) * (j1 - j0 + 1) > 4_000_000:
        return np.zeros((0, 2), dtype=np.int64)
    ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
    cells = np.column_stack((ii.ravel(), jj.ravel()))
    return cells[_cells_in(geometry, cells, cell_m=cell_m)]


def _item_label(item: dict[str, Any]) -> str:
    return str(item.get("label") or item.get("semantic_label") or "")


def _is_kitchen(item: dict[str, Any]) -> bool:
    fit = item.get("fit") or {}
    family = str(fit.get("family") or "")
    return family.startswith(KITCHEN_FAMILIES) or _item_label(item) in KITCHEN_LABELS


def furniture_metrics(
    furniture: list[dict[str, Any]],
    furniture_points: Any,
    *,
    cell_m: float = CELL_M,
    min_points: int = MIN_CELL_POINTS,
    min_item_cells: int = MIN_ITEM_CELLS,
) -> dict[str, Any]:
    """Footprint IoU against the classified furniture points and the items without any / enough points."""
    items: list[tuple[str, str, Any]] = []
    for item in furniture:
        polygon = _polygon(item.get("footprint"))
        if polygon.is_empty or polygon.area < 1e-4:
            continue
        items.append((str(item.get("id") or ""), _item_label(item), polygon))
    if not items:
        return {}
    union = _union([polygon for _id, _label, polygon in items])
    if union is None or union.is_empty:
        return {}
    cells = _occupied_cells(furniture_points, cell_m=cell_m, min_points=min_points)
    cell_set = set(map(tuple, cells.tolist()))
    footprint_cells = _footprint_cells(union, cell_m=cell_m)
    footprint_set = set(map(tuple, footprint_cells.tolist()))
    iou = len(cell_set & footprint_set) / max(1, len(cell_set | footprint_set))
    inside = _cells_in(union.buffer(0.05), cells, cell_m=cell_m)

    rows: list[dict[str, Any]] = []
    empty: list[str] = []
    for item_id, label, polygon in items:
        count = int(_cells_in(polygon.buffer(0.03), cells, cell_m=cell_m).sum())
        rows.append(
            {
                "id": item_id,
                "label": label,
                "cells": count,
                "area_m2": round(float(polygon.area), 2),
            }
        )
        if count < min_item_cells:
            empty.append(item_id)
    return {
        "furniture_iou": round(float(iou), 4),
        "furniture_cells_covered": round(
            float(np.mean(inside)) if len(inside) else 0.0, 4
        ),
        "furniture_footprint_area_m2": round(float(union.area), 2),
        "furniture_point_cells_area_m2": round(
            float(len(cell_set) * cell_m * cell_m), 2
        ),
        "furniture_items_without_points_count": len(empty),
        "furniture_items_without_points": empty,
        "furniture_items": rows,
    }


def kitchen_metrics(
    furniture: list[dict[str, Any]],
    kitchen_points: Any,
    *,
    cell_m: float = CELL_M,
    min_points: int = MIN_CELL_POINTS,
) -> dict[str, Any]:
    """Kitchen footprint area and the share of classified kitchen point cells inside it."""
    items = [item for item in furniture if _is_kitchen(item)]
    polygons = [
        (str(item.get("id") or ""), _polygon(item.get("footprint"))) for item in items
    ]
    polygons = [
        (item_id, polygon)
        for item_id, polygon in polygons
        if not polygon.is_empty and polygon.area > 1e-4
    ]
    if not polygons:
        return {}
    union = _union([polygon for _id, polygon in polygons])
    if union is None or union.is_empty:
        return {}
    cells = _occupied_cells(kitchen_points, cell_m=cell_m, min_points=min_points)
    inside = _cells_in(union.buffer(0.05), cells, cell_m=cell_m)
    coverage = float(np.mean(inside)) if len(inside) else 0.0
    return {
        "kitchen_footprint_area_m2": round(float(union.area), 2),
        "kitchen_coverage": round(coverage, 4),
        "kitchen_items": [
            {"id": item_id, "area_m2": round(float(polygon.area), 2)}
            for item_id, polygon in polygons
        ],
    }


# ---------------------------------------------------------------------------------------------------- element counts


def element_counts(plan: dict[str, Any]) -> dict[str, Any]:
    """Element counts of an indoor plan (walls, openings, rooms, furniture, ceiling objects)."""
    walls = list(plan.get("walls") or [])
    openings = list(plan.get("openings") or [])
    rooms = list(plan.get("rooms") or [])
    wall_kinds = Counter(str(wall.get("kind") or "") for wall in walls)
    opening_kinds = Counter(str(opening.get("kind") or "") for opening in openings)
    wall_length = sum(_line_length(wall.get("centreline")) for wall in walls)
    exterior_length = sum(
        _line_length(wall.get("centreline"))
        for wall in walls
        if str(wall.get("kind") or "") == "exterior"
    )
    rooms_area = sum(float(room.get("area_m2") or 0.0) for room in rooms)
    return {
        "walls_total": len(walls),
        "walls_interior": int(wall_kinds.get("interior", 0)),
        "walls_exterior": int(wall_kinds.get("exterior", 0)),
        "walls_partition": int(wall_kinds.get("partition", 0)),
        "wall_length_m": round(float(wall_length), 2),
        "exterior_wall_length_m": round(float(exterior_length), 2),
        "openings_total": len(openings),
        "openings_door": int(opening_kinds.get("door", 0)),
        "openings_window": int(opening_kinds.get("window", 0)),
        "openings_passage": int(opening_kinds.get("passage", 0)),
        "rooms_total": len(rooms),
        "rooms_area_m2": round(float(rooms_area), 2),
        "furniture_count": len(list(plan.get("furniture") or [])),
        "ceiling_objects_count": len(list(plan.get("ceiling_objects") or [])),
    }


# -------------------------------------------------------------------------------------------------------- top level


def compute_indoor_metrics(
    plan: dict[str, Any],
    points: Any,
    classes: Any,
    *,
    offset: tuple[float, float] = (0.0, 0.0),
    point_stride: int = 2,
    step_m: float = 0.05,
) -> dict[str, Any]:
    """All indoor point-fit metrics for one plan and cloud (``points`` = N x 3, ``classes`` = N)."""
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] < 2:
        raise ValueError("points must be an N x 2/3 array")
    cls = np.asarray(classes).reshape(-1)
    if len(cls) != len(xyz):
        raise ValueError("classes and points differ in length")
    xy = xyz[:, :2].astype(float).copy()
    xy[:, 0] += float(offset[0])
    xy[:, 1] += float(offset[1])
    z = xyz[:, 2] if xyz.shape[1] >= 3 else None

    wall_mask = cls == WALL_CLASS
    if z is not None:
        wall_mask &= (z > WALL_Z[0]) & (z < WALL_Z[1])
    furniture_mask = np.isin(cls, FURNITURE_CLASSES)
    if z is not None:
        furniture_mask &= (z > FURNITURE_Z[0]) & (z < FURNITURE_Z[1])
    kitchen_mask = cls == KITCHEN_CLASS
    if z is not None:
        kitchen_mask &= (z > KITCHEN_Z[0]) & (z < KITCHEN_Z[1])

    values: dict[str, Any] = {}
    values.update(
        wall_face_fit(
            list(plan.get("walls") or []),
            xy[wall_mask],
            step_m=step_m,
            point_stride=point_stride,
        )
    )
    values.update(
        furniture_metrics(list(plan.get("furniture") or []), xy[furniture_mask])
    )
    values.update(kitchen_metrics(list(plan.get("furniture") or []), xy[kitchen_mask]))
    return values


# ------------------------------------------------------------------------------------------------------ file loaders


def indoor_levels(project: Path | str) -> list[str]:
    """Checked storey ids of the project (state.json), else every ``level_*/ortho/plan_model.json``."""
    project = Path(project)
    state_path = project / "products" / "dxf" / "state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        levels = [
            str(level["id"])
            for level in state.get("levels") or []
            if level.get("checked", True)
        ]
        if levels:
            return levels
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return sorted(
        path.parent.parent.name
        for path in (project / "products" / "dxf").glob("level_*/ortho/plan_model.json")
    )


def load_indoor_plan(
    project: Path | str, level_id: str | None = None
) -> tuple[dict[str, Any], str]:
    """The current ``plan_model.json`` of the first checked storey (or ``level_id``)."""
    project = Path(project)
    levels = [level_id] if level_id else indoor_levels(project)
    if not levels:
        raise FileNotFoundError(f"no indoor level with a plan_model.json in {project}")
    level = str(levels[0])
    from samcloud.assistant.paths import plan_model_path

    path = plan_model_path(project, level)
    return json.loads(Path(path).read_text(encoding="utf-8")), level


def load_alignment_rotation(project: Path | str) -> np.ndarray | None:
    """The alignment rotation ``load_classified_points`` applies (state.json), or ``None``."""
    project = Path(project)
    try:
        state = json.loads(
            (project / "products" / "dxf" / "state.json").read_text(encoding="utf-8")
        )
        rotation = (state.get("alignment") or {}).get("rotation")
        if not rotation:
            return None
        matrix = np.asarray(rotation, dtype=float)
        if matrix.shape == (3, 3) and np.all(np.isfinite(matrix)):
            return matrix
    except (OSError, ValueError, TypeError):
        pass
    return None


def load_classified_points(project: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Classified cloud in the plan frame (``state.json`` alignment rotation applied; no translation)."""
    project = Path(project)
    from samcloud.tools.class_audit.common import read_cloud

    path = project / "products" / "classified" / "classified.ply"
    cloud = read_cloud(path, need_rgb=False)
    xyz = np.asarray(cloud.xyz, dtype=float)
    rotation = load_alignment_rotation(project)
    if rotation is not None:
        xyz = xyz @ rotation.T
    return xyz, np.asarray(cloud.cls)


def load_classified_points_and_instances(
    project: Path | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Like :func:`load_classified_points`, plus the SAM3 ``instance_id`` of every point (or ``None``).

    One PLY read for the evaluation metrics that need both the class and the instance id; the existing
    :func:`load_classified_points` signature stays unchanged for every other caller.
    """
    project = Path(project)
    from samcloud.tools.class_audit.common import read_cloud

    path = project / "products" / "classified" / "classified.ply"
    cloud = read_cloud(path, need_rgb=False)
    xyz = np.asarray(cloud.xyz, dtype=float)
    rotation = load_alignment_rotation(project)
    if rotation is not None:
        xyz = xyz @ rotation.T
    instance_ids = (
        None
        if cloud.instance_id is None
        else np.asarray(cloud.instance_id, dtype=np.int64)
    )
    return xyz, np.asarray(cloud.cls), instance_ids


def load_instance_labels(project: Path | str) -> dict[int, str]:
    """Lower-case SAM3 instance labels from ``products/classified/instances.json`` (empty when absent)."""
    project = Path(project)
    path = project / "products" / "classified" / "instances.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    labels: dict[int, str] = {}
    for item in payload.get("instances") or []:
        if not isinstance(item, dict):
            continue
        try:
            instance_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        label = str(item.get("label") or "").strip().lower()
        if label:
            labels[instance_id] = label
    return labels


def numeric(values: dict[str, Any]) -> dict[str, float]:
    """Only finite numbers of a metric result (drops lists, ids and details)."""
    result: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                result[str(key)] = number
    return result


__all__ = [
    "CELL_M",
    "FURNITURE_CLASSES",
    "KITCHEN_CLASS",
    "SPECS",
    "WALL_CLASS",
    "compute_indoor_metrics",
    "element_counts",
    "estimate_offset",
    "furniture_metrics",
    "indoor_levels",
    "kitchen_metrics",
    "load_alignment_rotation",
    "load_classified_points",
    "load_classified_points_and_instances",
    "load_indoor_plan",
    "load_instance_labels",
    "numeric",
    "offset_from_plan_frame",
    "wall_face_fit",
    "wall_face_samples",
]
