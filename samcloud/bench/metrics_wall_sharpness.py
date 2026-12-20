# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wall sharpness metrics of the benchmark harness (hard gate for depth providers and photo stages).

A good point cloud shows one sharp point layer per wall.  When a depth fill (Depth Anything, DA3, MoGe-2, ...) is
misaligned, several point layers lie behind each other at the wall ("mush" instead of one wall line) even though the
plan still fits.  This group measures that directly: for every modelled wall face the classified wall points within
``window_m`` of the face plane are collected and their signed distance to the plane is analysed.

Per face
--------
* ``spread_m``: p90 - p10 of the signed distances; ``iqr_m``: p75 - p25.
* ``layers``: number of peaks of the lightly smoothed 1 cm histogram with a prominence of at least ``peak_prominence``
  (15 %) of the highest peak and at least ``peak_distance_m`` (3 cm) apart.
* ``offlayer_share``: share of the points farther than ``offlayer_m`` (3 cm) from the main (highest) peak.
* ``offlayer_prior_share`` (only with provenance): share of depth-prior-only points among the off-layer points.

Face selection
--------------
Faces are the segments of the ``face_a`` / ``face_b`` polylines of the plan walls.  A point belongs to a face when it is
a wall-class point, lies within ``window_m`` of the face plane, inside the face extent (``end_margin_m`` kept away from
both ends and from the floor / ceiling, openings buffered by ``opening_margin_m`` excluded) and the face is the nearest
of all candidate faces for that point (so the second face of a wall and perpendicular walls do not count as a layer).
Faces with fewer than ``min_points`` points are skipped and counted.

Provenance
----------
The classified PLY itself stores no per-point source.  ``depth_fill.fill_classified_from_prior`` writes the bool array
``prior_only`` into ``classified_scores.npz`` (True = added from the depth prior); every later step 6 stage filters or
extends the score arrays row-wise, so it stays aligned (surface fusion "extract" mode drops the file: absent).
Provenance is taken from, in this order, ``ctx.point_source`` (array aligned with ``ctx.points``) or the first
per-point array of ``classified_scores.npz(.gz)`` named ``prior_only`` / ``fill_source`` / ``point_source`` /
``source``.  Values: bool or integer, ``True`` / ``2`` means
"depth prior only" (``SOURCE_DEPTH_ANYTHING`` of ``bim/depth_evidence``).  Without it ``wall_offlayer_prior_share`` is
absent (the run does not fail).

Geometry follows :mod:`samcloud.bench.metrics_completeness`: plan coordinates * ``1 / units_per_metre`` are metres,
``ctx.points`` plus ``ctx.offset`` are plan coordinates.  Everything is pure (plan dict + arrays in, numbers out).
"""

from __future__ import annotations

import gzip
import io
import math
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.bench.metrics_completeness import (
    WALL_CLASS,
    _metres_factor,
    _opening_polygon,
)
from samcloud.bench.registry import MetricSpec, register_group
from samcloud.bench.settings import settings_for

BIN_M = 0.01
SOURCE_PRIOR = 2  # SOURCE_DEPTH_ANYTHING of samcloud.bim.depth_evidence.core
MAX_POINTS = 1_500_000
PROVENANCE_KEYS = ("prior_only", "fill_source", "point_source", "source")
_SMOOTH = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0

DEFAULT_PARAMS: dict[str, Any] = {
    "window_m": 0.30,
    "end_margin_m": 0.15,
    "vertical_margin_m": 0.15,
    "opening_margin_m": 0.05,
    "min_points": 200,
    "peak_prominence": 0.15,
    "peak_distance_m": 0.03,
    "offlayer_m": 0.03,
    "report_faces": 40,
}

SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("wall_spread_p50_m", "lower", 0.002, False),
    MetricSpec("wall_spread_p90_m", "lower", 0.003, True),
    MetricSpec("wall_layers_mean", "lower", 0.10, False),
    MetricSpec("faces_multilayer_share", "lower", 0.05, True),
    MetricSpec("wall_offlayer_share", "lower", 0.02, True),
    MetricSpec("wall_offlayer_prior_share", "lower", 0.05, False),
    MetricSpec("wall_faces_measured", "higher", 0.0, False),
    MetricSpec("wall_faces_skipped", "lower", 0.0, False),
)


# ------------------------------------------------------------------------------------------------ face geometry


def _segments(plan: dict[str, Any], factor: float) -> list[dict[str, Any]]:
    """Face segments in metres: ``id``, start ``a``, end ``b``, wall id."""
    result: list[dict[str, Any]] = []
    for wall in plan.get("walls") or []:
        wall_id = str(wall.get("id") or f"W{len(result)}")
        for side in ("face_a", "face_b"):
            coords = np.asarray(wall.get(side) or [], dtype=float)
            if coords.ndim != 2 or len(coords) < 2:
                continue
            coords = coords[:, :2] * factor
            pieces = [
                (coords[i], coords[i + 1])
                for i in range(len(coords) - 1)
                if float(np.linalg.norm(coords[i + 1] - coords[i])) > 1e-6
            ]
            for index, (a, b) in enumerate(pieces):
                suffix = f"#{index}" if len(pieces) > 1 else ""
                result.append(
                    {
                        "id": f"{wall_id}:{side[-1]}{suffix}",
                        "wall": wall_id,
                        "a": a,
                        "b": b,
                    }
                )
    return result


def _opening_union(plan: dict[str, Any], factor: float, margin_m: float) -> Any:
    from shapely.ops import unary_union

    parts = []
    for opening in plan.get("openings") or []:
        polygon = _opening_polygon(opening, factor)
        if polygon is None or polygon.is_empty:
            continue
        parts.append(polygon.buffer(max(0.0, margin_m)) if margin_m > 0 else polygon)
    return unary_union(parts) if parts else None


# --------------------------------------------------------------------------------------------- histogram analysis


def analyse_distances(distances: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    """Spread, IQR, layer count and off-layer mask of the signed distances of one face (metres)."""
    from scipy.signal import find_peaks

    d = np.asarray(distances, dtype=float).reshape(-1)
    window = float(params["window_m"])
    p10, p25, p75, p90 = np.percentile(d, [10, 25, 75, 90])
    edges = np.arange(-window, window + BIN_M * 0.5, BIN_M)
    counts, _ = np.histogram(d, bins=edges)
    pad = len(_SMOOTH)
    padded = np.concatenate([np.zeros(pad), counts.astype(float), np.zeros(pad)])
    smooth = np.convolve(padded, _SMOOTH, mode="same")
    top = float(smooth.max())
    peaks, _props = find_peaks(
        smooth,
        prominence=float(params["peak_prominence"]) * top,
        distance=max(1, int(round(float(params["peak_distance_m"]) / BIN_M))),
    )
    main = int(np.argmax(smooth)) - pad
    main_m = -window + (main + 0.5) * BIN_M
    off = np.abs(d - main_m) > float(params["offlayer_m"])
    return {
        "spread_m": float(p90 - p10),
        "iqr_m": float(p75 - p25),
        "layers": max(1, int(len(peaks))),
        "main_peak_m": float(main_m),
        "off_mask": off,
    }


# ------------------------------------------------------------------------------------------------------- compute


def wall_sharpness_metrics(
    plan: dict[str, Any],
    points: Any,
    classes: Any,
    *,
    offset: tuple[float, float] = (0.0, 0.0),
    prior_flags: Any = None,
    level_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wall sharpness of one indoor plan against one classified cloud.

    Returns ``{"level": {...numbers...}, "faces": [...], "skipped_faces": n, "provenance": "present"|"absent"}``.
    ``prior_flags``: optional bool / integer array aligned with ``points`` (``True`` / 2 = depth-prior-only point).
    """
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] < 2:
        raise ValueError("points must be an N x 2/3 array")
    cls = np.asarray(classes).reshape(-1)
    if len(cls) != len(xyz):
        raise ValueError("classes and points differ in length")

    flags = None
    if prior_flags is not None:
        raw = np.asarray(prior_flags).reshape(-1)
        if len(raw) == len(xyz):
            flags = (raw == SOURCE_PRIOR) if raw.dtype != bool else raw.copy()
    provenance = "present" if flags is not None else "absent"

    keep = cls == WALL_CLASS
    xyz = xyz[keep]
    flags = flags[keep] if flags is not None else None
    stride = max(1, int(math.ceil(len(xyz) / float(MAX_POINTS))))
    if stride > 1:
        xyz = xyz[::stride]
        flags = flags[::stride] if flags is not None else None

    xy = np.ascontiguousarray(xyz[:, :2])
    xy[:, 0] += float(offset[0])
    xy[:, 1] += float(offset[1])
    z = xyz[:, 2] if xyz.shape[1] >= 3 else None
    z_lo = z_hi = None
    if z is not None and len(z) >= 50:
        z_lo, z_hi = (float(v) for v in np.percentile(z, [1.0, 99.0]))

    factor = _metres_factor(plan)
    segments = _segments(plan, factor)
    window = float(cfg["window_m"])
    end_margin = float(cfg["end_margin_m"])

    in_opening = np.zeros(len(xy), dtype=bool)
    openings = _opening_union(plan, factor, float(cfg["opening_margin_m"]))
    if openings is not None and len(xy):
        import shapely

        in_opening = shapely.contains_xy(openings, xy[:, 0], xy[:, 1])
    usable = ~in_opening
    if z_lo is not None:
        margin = float(cfg["vertical_margin_m"])
        usable &= (z >= z_lo + margin) & (z <= z_hi - margin)

    best_abs = np.full(len(xy), np.inf)
    best_face = np.full(len(xy), -1, dtype=np.int64)
    best_signed = np.zeros(len(xy))
    for index, segment in enumerate(segments):
        a, b = segment["a"], segment["b"]
        direction = b - a
        length = float(np.linalg.norm(direction))
        if length <= 2 * end_margin:
            continue
        direction = direction / length
        normal = np.array([-direction[1], direction[0]])
        low = np.minimum(a, b) - window
        high = np.maximum(a, b) + window
        near = np.flatnonzero(
            usable
            & (xy[:, 0] >= low[0])
            & (xy[:, 0] <= high[0])
            & (xy[:, 1] >= low[1])
            & (xy[:, 1] <= high[1])
        )
        if not len(near):
            continue
        rel = xy[near] - a
        along = rel @ direction
        signed = rel @ normal
        ok = (
            (along >= end_margin)
            & (along <= length - end_margin)
            & (np.abs(signed) <= window)
        )
        near, signed = near[ok], signed[ok]
        better = np.abs(signed) < best_abs[near]
        near, signed = near[better], signed[better]
        best_abs[near] = np.abs(signed)
        best_face[near] = index
        best_signed[near] = signed

    faces: list[dict[str, Any]] = []
    skipped = 0
    pooled_points = pooled_off = pooled_off_prior = 0
    for index, segment in enumerate(segments):
        members = np.flatnonzero(best_face == index)
        if len(members) < int(cfg["min_points"]):
            skipped += 1
            continue
        result = analyse_distances(best_signed[members], cfg)
        off = result.pop("off_mask")
        row: dict[str, Any] = {
            "id": segment["id"],
            "wall": segment["wall"],
            "points": int(len(members)),
            "spread_m": round(result["spread_m"], 4),
            "iqr_m": round(result["iqr_m"], 4),
            "layers": int(result["layers"]),
            "main_peak_m": round(result["main_peak_m"], 4),
            "offlayer_share": round(float(off.mean()), 4),
        }
        pooled_points += len(members)
        pooled_off += int(off.sum())
        if flags is not None:
            off_prior = int(np.count_nonzero(flags[members][off]))
            pooled_off_prior += off_prior
            row["offlayer_prior_share"] = (
                round(off_prior / int(off.sum()), 4) if off.any() else None
            )
        faces.append(row)

    level: dict[str, float] = {
        "wall_faces_measured": float(len(faces)),
        "wall_faces_skipped": float(skipped),
    }
    if faces:
        spreads = np.array([row["spread_m"] for row in faces])
        layers = np.array([row["layers"] for row in faces], dtype=float)
        level["wall_spread_p50_m"] = float(np.percentile(spreads, 50))
        level["wall_spread_p90_m"] = float(np.percentile(spreads, 90))
        level["wall_layers_mean"] = float(layers.mean())
        level["faces_multilayer_share"] = float(np.mean(layers >= 2))
        level["wall_offlayer_share"] = float(pooled_off / max(1, pooled_points))
        if flags is not None and pooled_off > 0:
            level["wall_offlayer_prior_share"] = float(pooled_off_prior / pooled_off)

    worst = sorted(faces, key=lambda row: (-row["layers"], -row["spread_m"]))
    return {
        "level_id": level_id,
        "level": level,
        "faces": worst[: int(cfg["report_faces"])],
        "faces_total_measured": len(faces),
        "skipped_faces": skipped,
        "provenance": provenance,
        "provenance_note": (
            ""
            if flags is not None
            else "no per-point prior_only (older run, depth fill off, or surface fusion extract mode)"
        ),
    }


# --------------------------------------------------------------------------------------------------- provenance


def load_prior_flags(project: Any, count: int) -> np.ndarray | None:
    """Per-point depth-prior flag from ``classified_scores.npz(.gz)`` (None when not stored / length mismatch)."""
    folder = Path(project) / "products" / "classified"
    for name, opener in (
        ("classified_scores.npz", None),
        ("classified_scores.npz.gz", gzip.open),
    ):
        path = folder / name
        if not path.is_file():
            continue
        try:
            raw = opener(path).read() if opener else path.read_bytes()
            with np.load(io.BytesIO(raw)) as archive:
                for key in PROVENANCE_KEYS:
                    if key in archive.files and len(archive[key]) == count:
                        return np.asarray(archive[key])
        except (OSError, ValueError, EOFError):
            continue
    return None


# -------------------------------------------------------------------------------------------------------- group


@register_group(SPECS, kind="indoor")
def wall_sharpness_metrics_group(ctx: Any) -> dict[str, float]:
    """Registered indoor group (default ON; switch ``wall_sharpness.enabled`` in ``config/bench.yml``)."""
    cfg = settings_for(ctx).get("wall_sharpness") or {}
    if not cfg.get("enabled", True):
        return {}
    if getattr(ctx, "kind", None) != "indoor":
        return {}
    plan = getattr(ctx, "plan", None)
    points = getattr(ctx, "points", None)
    classes = getattr(ctx, "classes", None)
    if not isinstance(plan, dict) or points is None or classes is None:
        return {}
    flags = getattr(ctx, "point_source", None)
    if flags is None and getattr(ctx, "project", None) is not None:
        flags = load_prior_flags(ctx.project, len(classes))
    params = {key: cfg[key] for key in DEFAULT_PARAMS if key in cfg}
    result = wall_sharpness_metrics(
        plan,
        points,
        classes,
        offset=getattr(ctx, "offset", (0.0, 0.0)) or (0.0, 0.0),
        prior_flags=flags,
        level_id=getattr(ctx, "level", None),
        params=params,
    )
    ctx.wall_sharpness_result = result
    return dict(result["level"])


__all__ = [
    "DEFAULT_PARAMS",
    "SPECS",
    "analyse_distances",
    "load_prior_flags",
    "wall_sharpness_metrics",
    "wall_sharpness_metrics_group",
]
