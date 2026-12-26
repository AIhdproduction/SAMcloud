# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Difficult roofs are built twice; the measurably better model is kept (``buildings.roof_choice``).

A roof is difficult when its edges zigzag or it misses the measured roof. The second build simplifies level steps and
roof regions harder (fewer raster teeth). It replaces the first one only when it stays at least as
close to the measured roof (deviation, coverage, no added overhang) and its edges are clearly calmer, or it is clearly
closer with edges no rougher.
"""

from __future__ import annotations

import numpy as np
import shapely

DEFAULTS: dict = {
    "enabled": True,
    "difficult_zigzag": 1.0,     # zigzags per 10 m of roof edge ...
    "difficult_p90_m": 0.3,      # ... or this vertical deviation (90th percentile) make a roof difficult
    "max_p90_loss_m": 0.03,      # the second model may miss the measured roof by this much more (90th percentile) ...
    "max_median_loss_m": 0.01,   # ... and this much more (median)
    "max_coverage_loss": 0.025,  # ... cover this share less of it, and have this share more roof over nothing
    "min_zigzag_gain": 0.2,      # it wins with this much calmer edges ...
    "min_p90_gain_m": 0.05,      # ... or this much closer with edges no rougher
    # the second build (buildings.roof / buildings.straighten overrides): level steps and roof regions simplified harder
    "variant": {"roof": {"region_simplify_m": 0.7, "step_simplify_m": 0.5}, "straighten": {}},
}


def settings_of(value) -> dict:
    value = dict(value or {})
    variant = {key: {**node, **(value.get("variant") or {}).get(key, {})} for key, node in DEFAULTS["variant"].items()}
    return {**DEFAULTS, **value, "variant": variant}


def variant_config(cfg: dict, settings: dict, method: str | None) -> dict:
    """``cfg`` with the overrides of the second build (and the outline method the first build chose)."""
    buildings = dict(cfg.get("buildings") or {})
    for key, node in settings["variant"].items():
        buildings[key] = {**(buildings.get(key) or {}), **node}
    if method:
        buildings["footprint"] = {**(buildings.get("footprint") or {}), "method": method}
    return {**cfg, "buildings": buildings}


def _roof_faces(model) -> np.ndarray:
    v, f = np.asarray(model.vertices, float), np.asarray(model.faces, int)
    triangles = v[f[np.asarray(model.face_roles) == 2]]
    if not len(triangles):
        return triangles.reshape(0, 3, 3)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return triangles[np.abs(normal[:, 2]) > 0.05 * np.maximum(np.linalg.norm(normal, axis=1), 1e-12)]


def roof_heights(triangles: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Top roof height over every plan point (NaN without roof)."""
    out = np.full(len(xy), -np.inf)
    order = np.argsort(xy[:, 0])
    x = xy[order, 0]
    for a, b, c in triangles:
        lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        near = order[np.searchsorted(x, lo[0]):np.searchsorted(x, hi[0], "right")]
        near = near[(xy[near, 1] >= lo[1]) & (xy[near, 1] <= hi[1])]
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if not len(near) or abs(det) < 1e-12:
            continue
        dx, dy = xy[near, 0] - c[0], xy[near, 1] - c[1]
        u = ((b[1] - c[1]) * dx + (c[0] - b[0]) * dy) / det
        w = ((c[1] - a[1]) * dx + (a[0] - c[0]) * dy) / det
        inside = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        z = u * a[2] + w * b[2] + (1 - u - w) * c[2]
        np.maximum.at(out, near[inside], z[inside])
    out[np.isneginf(out)] = np.nan
    return out


def zigzag(model) -> float:
    """Zigzags per 10 m of roof edge (outline, ridges, steps): edge pieces under 0.6 m plus turns beside a piece under
    1.5 m (the corners of long straight eaves are no zigzag)."""
    triangles = _roof_faces(model)
    if not len(triangles):
        return 0.0
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    normal *= np.where(normal[:, 2] < 0, -1.0, 1.0)[:, None]
    edges: dict = {}
    for index, triangle in enumerate(triangles):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((tuple(np.round(triangle[a] * 200).astype(int)), tuple(np.round(triangle[b] * 200).astype(int)))))
            edges.setdefault(key, []).append((index, triangle[a, :2], triangle[b, :2]))
    nodes: dict = {}
    total, short = 0.0, 0
    for items in edges.values():
        if len(items) > 1 and float(normal[items[0][0]] @ normal[items[1][0]]) >= np.cos(np.radians(3.0)):
            continue  # a diagonal inside one roof face
        _i, a, b = items[0]
        length = float(np.linalg.norm(b - a))
        if length < 0.02:
            continue
        total += length
        short += length < 0.6
        nodes.setdefault(tuple(np.round(a * 50).astype(int)), []).append(((b - a) / length, length))
        nodes.setdefault(tuple(np.round(b * 50).astype(int)), []).append(((a - b) / length, length))
    turns = sum(1 for d in nodes.values() if len(d) == 2 and min(d[0][1], d[1][1]) < 1.5
                and float(-d[0][0] @ d[1][0]) < np.cos(np.radians(10.0)))
    return 10.0 * (turns + short) / total if total else 0.0


def measure(model, reference: np.ndarray, region) -> dict:
    """``reference``: measured roof points (N, 3); ``region``: the plan area both models are judged on."""
    triangles = _roof_faces(model)
    points = reference[shapely.contains_xy(region, reference[:, 0], reference[:, 1])]
    height = roof_heights(triangles, points[:, :2])
    covered = np.isfinite(height)
    deviation = np.abs(points[covered, 2] - height[covered])
    # overhang: roof area (0.25 m cells) without a measured roof point within 0.35 m
    x0, y0, x1, y1 = region.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, 0.25), np.arange(y0, y1, 0.25))
    cells = np.column_stack((gx.ravel(), gy.ravel()))
    cells = cells[np.isfinite(roof_heights(triangles, cells))]
    empty = 0.0
    if len(cells) and len(points):
        from scipy.spatial import cKDTree

        empty = float((cKDTree(points[:, :2]).query(cells)[0] > 0.35).mean())
    return {"median_m": round(float(np.median(deviation)), 3) if len(deviation) else None,
            "p90_m": round(float(np.percentile(deviation, 90)), 3) if len(deviation) else None,
            "coverage": round(float(covered.mean()), 3) if len(points) else 0.0, "unsupported": round(empty, 3),
            "zigzag": round(zigzag(model), 3)}


def difficult(metrics: dict, settings: dict) -> bool:
    return metrics["zigzag"] > settings["difficult_zigzag"] or (metrics["p90_m"] or 0.0) > settings["difficult_p90_m"]


def second_is_better(first: dict, second: dict, settings: dict) -> bool:
    if first["p90_m"] is None or second["p90_m"] is None:
        return False
    not_worse = (second["p90_m"] <= first["p90_m"] + settings["max_p90_loss_m"]
                 and second["median_m"] <= first["median_m"] + settings["max_median_loss_m"]
                 and second["coverage"] >= first["coverage"] - settings["max_coverage_loss"]
                 and second["unsupported"] <= first["unsupported"] + settings["max_coverage_loss"])
    calmer = second["zigzag"] <= (1.0 - settings["min_zigzag_gain"]) * first["zigzag"]
    closer = second["p90_m"] <= first["p90_m"] - settings["min_p90_gain_m"] and second["zigzag"] <= first["zigzag"]
    return bool(not_worse and (calmer or closer))
