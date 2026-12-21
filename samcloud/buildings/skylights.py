# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roof windows (skylights) of one building: compact rectangles of window-class points lying in the roof.

The classification labels glass in a roof as window (the same class as facade windows); facade windows stand upright,
roof windows face up.  :func:`detect_roof_windows` takes the window points facing up (``min_normal_z``) inside the
building outline (``edge_m`` in from it) and well above the terrain, rasterises them (``cell_m``), closes small gaps and
keeps every blob that is a plausible window rectangle: ``min_points`` points, sides ``min_side_m`` .. ``max_side_m``,
at most ``max_aspect`` long, filling ``min_fill`` of its minimum rotated rectangle (no scattered glints).  Each roof
window gets its plan rectangle (centre, ``width`` along the roof's level direction, plan ``depth`` across, rotation),
the measured centre height and the unit normal of the plane fitted to its points.

Glass often returns no points at all: :func:`detect_roof_window_holes` finds the same rectangles as enclosed gaps of the
building's DSM (cells without a measurement, ringed by measured roof on ``min_ring_share`` of their border); height and
normal come from the plane of the ring.  At most ``max_count`` per building, the largest; all values in
``buildings.skylights``.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

DEFAULT_SKYLIGHTS: dict[str, Any] = {
    "enabled": True,
    "cell_m": 0.1,
    "min_normal_z": 0.6,      # window points facing up (a roof up to ~53 deg); facade glass is upright
    "edge_m": 0.2,            # points this close to the outline belong to the facade / gutter
    "min_height_m": 2.0,      # above the terrain (no glass on the ground, no car roofs)
    "min_points": 30,
    "min_side_m": 0.4,
    "max_side_m": 3.0,
    "max_aspect": 4.0,
    "min_fill": 0.6,
    "max_count": 12,
    "min_ring_share": 0.9,    # a DSM gap is enclosed when measured roof rings this share of its border
    "max_ring_range_m": 0.6,  # ... and that ring lies in one roof plane (residual p95 - p5), no step / roof edge
}


def skylight_settings(cfg: dict | None) -> dict[str, Any]:
    """``buildings.skylights`` with defaults (:data:`DEFAULT_SKYLIGHTS`)."""
    cfg = dict(cfg or {})
    return {key: (bool(cfg.get(key, value)) if isinstance(value, bool) else float(cfg.get(key, value))) for key, value in DEFAULT_SKYLIGHTS.items()}


def detect_roof_windows(xyz: np.ndarray, normals: np.ndarray | None, classes: np.ndarray | None, footprint,
                        ground_sampler: Callable | None, settings: dict | None = None, *, window_code: int = 104) -> tuple[list[dict], dict]:
    """Roof windows of one building from classified points (local metres); see the module docstring.
    Returns ``(roof windows, report)``."""
    import scipy.ndimage as ndi
    import shapely

    from samcloud.buildings.roof_beams import _ground

    cfg = skylight_settings(settings)
    report: dict[str, Any] = {"roof_windows": 0, "candidates": 0, "dropped": {}}
    if not cfg["enabled"] or footprint is None or footprint.is_empty or normals is None or classes is None:
        return [], report
    xyz, normals, classes = np.asarray(xyz, float), np.asarray(normals, float), np.asarray(classes)
    if len(normals) != len(xyz) or len(classes) != len(xyz):
        return [], report
    inner = footprint.buffer(-cfg["edge_m"])
    if inner.is_empty:
        return [], report
    x0, y0, x1, y1 = inner.bounds
    pick = np.flatnonzero((classes == window_code) & (np.abs(normals[:, 2]) >= cfg["min_normal_z"])
                          & (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1))
    if len(pick) < cfg["min_points"]:
        return [], report
    pick = pick[np.asarray(shapely.contains_xy(inner, xyz[pick, 0], xyz[pick, 1]))]
    if len(pick):
        pick = pick[xyz[pick, 2] >= _ground(ground_sampler, xyz[pick, :2]) + cfg["min_height_m"]]
    if len(pick) < cfg["min_points"]:
        return [], report
    pts = xyz[pick]
    cell = cfg["cell_m"]
    col = np.floor((pts[:, 0] - x0) / cell).astype(int)
    row = np.floor((pts[:, 1] - y0) / cell).astype(int)
    grid = np.zeros((int(row.max()) + 1, int(col.max()) + 1), dtype=bool)
    grid[row, col] = True
    closed = ndi.binary_closing(grid, structure=np.ones((3, 3), bool))
    labels, count = ndi.label(closed, structure=np.ones((3, 3), bool))
    point_label = labels[row, col]
    found: list[dict] = []
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for label in range(1, count + 1):
        mine = pts[point_label == label]
        report["candidates"] += 1
        if len(mine) < cfg["min_points"]:
            drop("few_points")
            continue
        rr, cc = np.nonzero(labels == label)
        cells_xy = np.column_stack((x0 + (cc + 0.5) * cell, y0 + (rr + 0.5) * cell))
        record = _rectangle_record(cells_xy, cell, mine, cfg, dropped)
        if record is not None:
            found.append({**record, "points": int(len(mine)), "source": "window_points"})
    found.sort(key=lambda item: -item["area_m2"])
    if len(found) > int(cfg["max_count"]):
        dropped["over_count"] = len(found) - int(cfg["max_count"])
        found = found[:int(cfg["max_count"])]
    report["dropped"] = dropped
    report["roof_windows"] = len(found)
    return found, report


def _rectangle_record(cells_xy: np.ndarray, cell: float, ring_xyz: np.ndarray, cfg: dict, dropped: dict) -> dict | None:
    """Plan rectangle + plane of one blob (shared by both detectors); None (with a drop reason) when implausible."""
    from shapely.geometry import MultiPoint

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    rect = MultiPoint(cells_xy).buffer(cell / 2.0, cap_style="square").minimum_rotated_rectangle
    corners = np.asarray(rect.exterior.coords, float)[:4]
    e0, e1 = corners[1] - corners[0], corners[2] - corners[1]
    sides = sorted((float(np.linalg.norm(e0)), float(np.linalg.norm(e1))))
    if sides[0] < cfg["min_side_m"] or sides[1] > cfg["max_side_m"]:
        drop("size")
        return None
    if sides[1] > cfg["max_aspect"] * sides[0]:
        drop("elongated")
        return None
    if len(cells_xy) * cell * cell < cfg["min_fill"] * sides[0] * sides[1]:
        drop("sparse")
        return None
    centre = ring_xyz.mean(axis=0)
    _u, _s, vt = np.linalg.svd(ring_xyz - centre, full_matrices=False)
    normal = vt[2] if vt[2][2] >= 0 else -vt[2]
    horizontal = math.hypot(normal[0], normal[1])
    level = np.array((-normal[1], normal[0])) / horizontal if horizontal > 0.05 else (e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1)
    level = level / np.linalg.norm(level)
    across = np.array((-level[1], level[0]))
    plan_centre = corners.mean(axis=0)
    rel = corners - plan_centre
    z = float(centre[2] - (normal[0] * (plan_centre[0] - centre[0]) + normal[1] * (plan_centre[1] - centre[1])) / max(normal[2], 1e-6))
    return {"center": [float(plan_centre[0]), float(plan_centre[1])], "width": round(float(np.ptp(rel @ level)), 3),
            "depth": round(float(np.ptp(rel @ across)), 3), "rotation": round(math.degrees(math.atan2(level[1], level[0])), 2),
            "z": round(z, 3), "normal": [round(float(v), 4) for v in normal], "area_m2": round(len(cells_xy) * cell * cell, 3)}


def detect_roof_window_holes(dsm_xyz: np.ndarray, footprint, settings: dict | None = None, *, resolution: float = 0.1) -> tuple[list[dict], dict]:
    """Roof windows as enclosed gaps of a building's DSM (``dsm_xyz``: the measured cells, local metres); see the module
    docstring.  Returns ``(roof windows, report)``."""
    import scipy.ndimage as ndi
    import shapely

    cfg = skylight_settings(settings)
    report: dict[str, Any] = {"roof_windows": 0, "candidates": 0, "dropped": {}}
    dsm = np.asarray(dsm_xyz, float).reshape(-1, 3) if dsm_xyz is not None else np.zeros((0, 3))
    if not cfg["enabled"] or footprint is None or footprint.is_empty or len(dsm) < 50:
        return [], report
    inner = footprint.buffer(-cfg["edge_m"])
    if inner.is_empty:
        return [], report
    res = float(resolution) if resolution and resolution > 0 else 0.1
    x0, y0, x1, y1 = footprint.bounds
    col = np.floor((dsm[:, 0] - x0) / res).astype(int)
    row = np.floor((dsm[:, 1] - y0) / res).astype(int)
    shape = (int(math.ceil((y1 - y0) / res)) + 1, int(math.ceil((x1 - x0) / res)) + 1)
    if shape[0] * shape[1] > 6_000_000:
        return [], report
    ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    height = np.full(shape, np.nan)
    height[row[ok], col[ok]] = dsm[ok, 2]
    gx, gy = np.meshgrid(x0 + (np.arange(shape[1]) + 0.5) * res, y0 + (np.arange(shape[0]) + 0.5) * res)
    inside = np.asarray(shapely.contains_xy(inner, gx.ravel(), gy.ravel())).reshape(shape)
    measured = np.isfinite(height)
    gaps = inside & ~measured
    labels, count = ndi.label(gaps)
    found: list[dict] = []
    dropped: dict[str, int] = {}
    for label in range(1, count + 1):
        blob = labels == label
        report["candidates"] += 1
        area = float(blob.sum()) * res * res
        if area < cfg["min_side_m"] ** 2:
            dropped["small"] = dropped.get("small", 0) + 1
            continue
        if area > cfg["max_side_m"] ** 2:
            dropped["large"] = dropped.get("large", 0) + 1
            continue
        ring = ndi.binary_dilation(blob, structure=np.ones((3, 3), bool)) & ~blob
        if (ring & measured).sum() < cfg["min_ring_share"] * ring.sum() or (ring & ~inside).any():
            dropped["open"] = dropped.get("open", 0) + 1  # touches the roof outline or another gap: no enclosed glass
            continue
        ring_xyz = np.column_stack([gx[ring & measured], gy[ring & measured], height[ring & measured]])
        centre = ring_xyz.mean(axis=0)
        _u, _s, vt = np.linalg.svd(ring_xyz - centre, full_matrices=False)
        residual = (ring_xyz - centre) @ vt[2]
        if np.percentile(residual, 95) - np.percentile(residual, 5) > cfg["max_ring_range_m"]:
            dropped["not_in_one_plane"] = dropped.get("not_in_one_plane", 0) + 1
            continue
        record = _rectangle_record(np.column_stack([gx[blob], gy[blob]]), res, ring_xyz, cfg, dropped)
        if record is not None:
            found.append({**record, "points": 0, "source": "dsm_gap"})
    found.sort(key=lambda item: -item["area_m2"])
    if len(found) > int(cfg["max_count"]):
        dropped["over_count"] = len(found) - int(cfg["max_count"])
        found = found[:int(cfg["max_count"])]
    report.update({"dropped": dropped, "roof_windows": len(found)})
    return found, report


__all__ = ["DEFAULT_SKYLIGHTS", "detect_roof_window_holes", "detect_roof_windows", "skylight_settings"]
