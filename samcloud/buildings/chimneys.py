# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Chimneys and flue pipes on a roof: compact, tall bodies that stand out of the DSM of one building.

The roof partition otherwise generalises them away (``superstructures``: protrusions without a model) and the roof
planes see them as clutter.  :func:`detect_roof_chimneys` finds them on the DSM raster of one building (after the
beams, :mod:`samcloud.buildings.roof_beams`) and returns

* the chimneys (centre, profile ``rect`` / ``circle``, width / depth / rotation, base and top height), local metres;
* the DSM unchanged (the roof reconstruction generalises the chimney as a superstructure, as before);
* a small report (counts and why candidates were dropped).

Method (generic, all values in ``buildings.chimneys``):

1. raster in the building's main direction, one cell = the DSM resolution;
2. the roof surface = the largest grey opening with a line of ``opening_m`` in four directions (ridges, hips and valleys
   survive the line along them) of the DSM inside the footprint; top-hat = DSM - roof;
3. 8-connected top-hat blobs between ``min_height_m`` and ``max_height_m`` above a roof at least ``min_roof_height_m``
   above the terrain, at least ``edge_m`` inside the roof outline (an edge blob is a gutter, a parapet end or a facade
   attachment; a flue pipe running up beside a facade is not detected);
4. a blob is a chimney when its area lies in ``min_area_m2`` .. ``max_area_m2``, its longer side is at most
   ``max_side_m`` and at most ``max_aspect`` times its shorter side, it rises ``min_body_height_m`` (a round pipe
   ``pipe_min_height_m``) and ``height_ratio`` x its longer side above the roof, and its cells fill ``min_fill`` of its
   rectangle (no scattered noise), and its foot (everything ``foot_m`` above the roof touching it) is at most
   ``max_foot_ratio`` x its area (a chimney has vertical sides, the top of a dormer widens out); at most ``max_count``
   per building, the highest;
5. a blob at most ``pipe_max_m`` wide is a round pipe (circle profile), else the minimum rotated rectangle; the base is
   the lowest roof under the blob, at most its longer side (0.5 m at least) below the median roof (it enters the roof).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from samcloud.buildings.roof_beams import _ground, main_direction
from samcloud.drone.contracts import TREE, TREE_TRUNK

DEFAULT_CHIMNEYS: dict[str, Any] = {
    "enabled": True,
    "min_height_m": 0.5,
    "min_body_height_m": 0.6,  # a body this high above the roof at least (vents, railings and clutter are lower)
    "pipe_min_height_m": 1.0,  # a thin round pipe this high at least
    "max_height_m": 5.0,
    "min_area_m2": 0.04,
    "min_fill": 0.55,
    "max_area_m2": 2.5,
    "max_side_m": 1.8,
    "max_aspect": 2.2,
    "height_ratio": 0.55,
    "pipe_max_m": 0.45,
    "opening_m": 2.5,
    "edge_m": 0.3,         # bodies at the roof edge (gutters, parapet ends, facade attachments) are not searched
    "max_count": 4,        # per building at most this many (the highest): more raised bodies are roof clutter
    "foot_m": 0.2,         # the body's foot: everything this high above the roof that touches the blob ...
    "max_foot_ratio": 2.0, # ... is at most this many times its area (vertical sides; a dormer / roof step widens out)
    "min_roof_height_m": 1.5,
    "facade_pipes": True,       # flue pipes running up outside a facade (detect_facade_pipes)
    "pipe_band_m": 0.8,         # searched up to this far outside the roof outline (and 0.1 m inside it)
    "pipe_cell_m": 0.1,
    "pipe_bin_m": 0.25,         # vertical bins: the pipe must fill pipe_cover of them ...
    "pipe_cover": 0.8,          # ... from pipe_start_m above the terrain up to its top
    "pipe_start_m": 2.0,
    "pipe_above_roof_m": 1.0,   # its top this far above the roof next to it (a parapet / pier stays lower)
    "support_bin_m": 0.25,      # a roof chimney is carried by points along its body: 0.25 m height bins from the roof up ...
    "min_support": 0.5,         # ... at least half of them hold a building / roof point (a DSM spike of a few stray points
                                # floating metres above the roof leaves the bins in between empty: probe 1-2 of 4-12 vs >= 0.7)
}


TREE_BODY_SHARE = 0.5  # more than half of the points in the body are tree points: a tree crown, no chimney


def chimney_settings(cfg: dict | None) -> dict[str, Any]:
    """``buildings.chimneys`` with defaults (:data:`DEFAULT_CHIMNEYS`)."""
    cfg = dict(cfg or {})
    return {key: (bool(cfg.get(key, value)) if isinstance(value, bool) else float(cfg.get(key, value))) for key, value in DEFAULT_CHIMNEYS.items()}


def detect_roof_chimneys(xyz: np.ndarray, footprint, ground_sampler: Callable | None, settings: dict | None = None, *,
                         resolution: float = 0.1) -> tuple[list[dict], np.ndarray, dict]:
    """Chimneys / flue pipes on the DSM ``xyz`` (local, (N, 3)) of one building; see the module docstring.
    Returns ``(chimneys, xyz unchanged, report)``."""
    import scipy.ndimage as ndi
    import shapely
    from shapely import affinity
    from shapely.geometry import MultiPoint

    cfg = chimney_settings(settings)
    xyz = np.asarray(xyz, dtype=float)
    report: dict[str, Any] = {"chimneys": 0, "candidates": 0, "dropped": {}}
    if not cfg["enabled"] or len(xyz) < 50 or footprint is None or footprint.is_empty:
        return [], xyz, report
    res = float(resolution) if resolution and resolution > 0 else 0.1
    theta = main_direction(footprint)
    c, s = math.cos(theta), math.sin(theta)
    u = xyz[:, 0] * c + xyz[:, 1] * s
    v = -xyz[:, 0] * s + xyz[:, 1] * c
    u0, v0 = float(u.min()), float(v.min())
    col = np.round((u - u0) / res).astype(int)
    row = np.round((v - v0) / res).astype(int)
    shape = (int(row.max()) + 1, int(col.max()) + 1)
    if shape[0] * shape[1] > 6_000_000:
        report["dropped"]["raster_too_large"] = 1
        return [], xyz, report
    grid = np.full(shape, -np.inf)
    np.maximum.at(grid, (row, col), xyz[:, 2])
    grid[~np.isfinite(grid)] = np.nan
    rotated = affinity.rotate(footprint, -theta, origin=(0.0, 0.0), use_radians=True)
    gu, gv = np.meshgrid(u0 + np.arange(shape[1]) * res, v0 + np.arange(shape[0]) * res)
    flat_u, flat_v = gu.ravel(), gv.ravel()
    inside = np.asarray(shapely.contains_xy(rotated.buffer(-res), flat_u, flat_v)).reshape(shape)
    near = np.asarray(shapely.contains_xy(rotated.buffer(-cfg["edge_m"]), flat_u, flat_v)).reshape(shape)
    measured = np.isfinite(grid)
    roof_cells = inside & measured
    if roof_cells.sum() < 50:
        return [], xyz, report
    nearest = ndi.distance_transform_edt(~roof_cells, return_distances=False, return_indices=True)
    filled = grid[tuple(nearest)]
    size = max(3, int(math.ceil(cfg["opening_m"] / res)) | 1)
    # the roof under a compact body: the largest grey opening with a LINE of opening_m in 4 directions -- a ridge, hip or
    # valley survives the line along it (a square opening would cut every ridge and call it a chimney), a chimney none
    lines = [np.ones((1, size), bool), np.ones((size, 1), bool), np.eye(size, dtype=bool), np.fliplr(np.eye(size, dtype=bool))]
    roof = np.max([ndi.grey_opening(filled, footprint=line) for line in lines], axis=0)
    tophat = np.where(measured, grid - roof, 0.0)
    gx, gy = gu * c - gv * s, gu * s + gv * c
    ground = np.full(shape, -np.inf)
    ground[near] = _ground(ground_sampler, np.column_stack((gx[near], gy[near])))
    ground[~np.isfinite(ground)] = -np.inf
    candidate = near & measured & (tophat >= cfg["min_height_m"]) & (tophat <= cfg["max_height_m"]) & (roof - ground >= cfg["min_roof_height_m"])
    if not candidate.any():
        return [], xyz, report
    # the turned raster leaves single empty cells inside a body: closed, so one chimney is one blob
    candidate = ndi.binary_closing(candidate, structure=np.ones((3, 3), dtype=bool)) & near
    labels, count = ndi.label(candidate, structure=np.ones((3, 3), dtype=bool))
    foot = ndi.binary_closing(near & measured & (tophat >= cfg["foot_m"]), structure=np.ones((3, 3), dtype=bool))
    foot_labels, _ = ndi.label(foot, structure=np.ones((3, 3), dtype=bool))
    foot_sizes = np.bincount(foot_labels.ravel())
    blob_in_foot = np.bincount(foot_labels[labels > 0], minlength=len(foot_sizes))  # stacks side by side share one foot
    cell_area = res * res
    chimneys: list[dict] = []
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for label in range(1, count + 1):
        rr, cc = np.nonzero(labels == label)
        report["candidates"] += 1
        area = len(rr) * cell_area
        if area < cfg["min_area_m2"]:
            drop("small")
            continue
        if area > cfg["max_area_m2"]:
            drop("large")
            continue
        touching = np.unique(foot_labels[rr, cc]); touching = touching[touching > 0]
        if foot_sizes[touching].sum() > cfg["max_foot_ratio"] * max(int(blob_in_foot[touching].sum()), len(rr)):
            drop("part_of_larger")  # the top of a dormer / roof step: its foot widens out
            continue
        xy = np.column_stack((gx[rr, cc], gy[rr, cc]))
        hull = MultiPoint(xy).buffer(res / 2.0, cap_style="square").minimum_rotated_rectangle
        corners = np.asarray(hull.exterior.coords, dtype=float)[:4]
        e0, e1 = corners[1] - corners[0], corners[2] - corners[1]
        if np.linalg.norm(e0) < np.linalg.norm(e1):
            e0, e1 = e1, e0
        long_side, short_side = float(np.linalg.norm(e0)), max(float(np.linalg.norm(e1)), res)
        if long_side > cfg["max_side_m"]:
            drop("long")
            continue
        if long_side > cfg["max_aspect"] * short_side:
            drop("elongated")
            continue
        if len(rr) * cell_area < cfg["min_fill"] * long_side * short_side:
            drop("sparse")  # scattered cells (noise, a branch): no solid body
            continue
        top = float(np.nanpercentile(grid[rr, cc], 90))
        roof_under = roof[rr, cc]
        roof_mid = float(np.median(roof_under))
        base = max(float(np.min(roof_under)), roof_mid - max(long_side, 0.5))  # enters a sloped roof, never far below it
        pipe = long_side <= cfg["pipe_max_m"]
        if top - roof_mid < max(cfg["height_ratio"] * long_side, cfg["pipe_min_height_m"] if pipe else cfg["min_body_height_m"]):
            drop("low_for_size")
            continue
        centre = corners.mean(axis=0)
        rotation = math.degrees(math.atan2(e0[1], e0[0]))
        chimneys.append({
            "center": [float(centre[0]), float(centre[1])], "profile": "circle" if pipe else "rect",
            "width": round(max(long_side if not pipe else 0.5 * (long_side + short_side), 2 * res), 3),
            "depth": round(max(short_side, 2 * res), 3), "rotation": round(rotation, 2),
            "base_z": round(base, 3), "top_z": round(top, 3), "height": round(max(top - base, 0.1), 3),
            "area_m2": round(area, 3), "cells": int(len(rr)), "rise_m": round(top - roof_mid, 3),
        })
    chimneys.sort(key=lambda item: -item["rise_m"])
    if len(chimneys) > int(cfg["max_count"]):
        dropped["over_count"] = len(chimneys) - int(cfg["max_count"])
        chimneys = chimneys[:int(cfg["max_count"])]
    report["dropped"] = dropped
    report["chimneys"] = len(chimneys)
    # the DSM stays as measured: lowering the chimney cells reshaped the roof partition (and with it the facade tops and
    # their windows) in a probe; the roof generalises the chimney as before, the chimney is an added element
    return chimneys, xyz, report


def detect_facade_pipes(xyz: np.ndarray, classes: np.ndarray | None, footprint, ground_sampler: Callable | None, dsm_xyz: np.ndarray,
                        settings: dict | None = None, *, codes: tuple[int, ...] = (6, 144, 145)) -> tuple[list[dict], dict]:
    """Flue pipes running up outside a facade (strict gate): building-class points in a band around the roof outline
    (``pipe_band_m`` outside, 0.1 m inside) form a thin vertical column -- a blob of 0.1 m cells at most ``pipe_max_m``
    across, filling ``pipe_cover`` of the 0.25 m height bins from ``pipe_start_m`` above the terrain to its top, the top
    ``pipe_above_roof_m`` above the DSM roof next to it.  Facade walls are long strips (no blob), piers and parapets end
    at or just above the roof.  Returns ``(pipes as chimney records, report)``."""
    import scipy.ndimage as ndi
    import shapely
    from shapely.geometry import MultiPoint

    cfg = chimney_settings(settings)
    report: dict[str, Any] = {"pipes": 0, "candidates": 0, "dropped": {}}
    if not cfg["enabled"] or not cfg["facade_pipes"] or footprint is None or footprint.is_empty or classes is None:
        return [], report
    xyz, classes = np.asarray(xyz, float), np.asarray(classes)
    dsm = np.asarray(dsm_xyz, float).reshape(-1, 3) if dsm_xyz is not None else np.zeros((0, 3))
    if len(classes) != len(xyz) or len(dsm) < 20:
        return [], report
    outer, inner = footprint.buffer(cfg["pipe_band_m"], join_style=2), footprint.buffer(-0.1, join_style=2)
    x0, y0, x1, y1 = outer.bounds
    pick = np.flatnonzero(np.isin(classes, codes) & (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1))
    if len(pick):
        pick = pick[np.asarray(shapely.contains_xy(outer, xyz[pick, 0], xyz[pick, 1]))
                    & ~np.asarray(shapely.contains_xy(inner, xyz[pick, 0], xyz[pick, 1]))]
    if len(pick) < 50:
        return [], report
    pts = xyz[pick]
    ground = _ground(ground_sampler, pts[:, :2])
    ground = np.where(np.isfinite(ground), ground, float(np.nanmin(pts[:, 2])))
    rel = pts[:, 2] - ground
    cell, bin_m = cfg["pipe_cell_m"], cfg["pipe_bin_m"]
    col = np.floor((pts[:, 0] - x0) / cell).astype(int)
    row = np.floor((pts[:, 1] - y0) / cell).astype(int)
    level = np.floor(rel / bin_m).astype(int)
    keep = (level >= 0) & (level < 400)
    shape = (int(math.ceil((y1 - y0) / cell)) + 1, int(math.ceil((x1 - x0) / cell)) + 1, int(level[keep].max()) + 1 if keep.any() else 1)
    if shape[0] * shape[1] * shape[2] > 60_000_000:
        report["dropped"]["raster_too_large"] = 1
        return [], report
    occupied = np.zeros(shape, dtype=bool)
    occupied[row[keep], col[keep], level[keep]] = True
    occupied = ndi.maximum_filter(occupied, size=(3, 3, 1))  # a round pipe scatters over neighbouring cells
    start = int(math.ceil(cfg["pipe_start_m"] / bin_m))
    filled = np.cumsum(occupied[:, :, ::-1], axis=2)[:, :, ::-1]  # occupied bins from each level up
    top_level = np.where(occupied.any(axis=2), shape[2] - 1 - np.argmax(occupied[:, :, ::-1], axis=2), -1)
    span = top_level - start + 1
    cover = np.where(span > 0, filled[:, :, min(start, shape[2] - 1)] / np.maximum(span, 1), 0.0)
    column = (span * bin_m >= 2.0) & (cover >= cfg["pipe_cover"])
    # the column must rise pipe_above_roof_m above the highest roof within 2 m (walls, piers and parapets do not); tested
    # per cell before the blobs, so a pipe standing close to its wall is not merged into the wall strip
    rows, cols = np.nonzero(column)
    if len(rows):
        roof = np.full(shape[:2], -np.inf)
        on_roof = np.asarray(shapely.contains_xy(inner, dsm[:, 0], dsm[:, 1]))
        dr = np.floor((dsm[on_roof, 1] - y0) / cell).astype(int)
        dc = np.floor((dsm[on_roof, 0] - x0) / cell).astype(int)
        ok = (dr >= 0) & (dr < shape[0]) & (dc >= 0) & (dc < shape[1])
        np.maximum.at(roof, (dr[ok], dc[ok]), dsm[on_roof, 2][ok])
        reach = int(math.ceil(2.0 / cell)) * 2 + 1
        roof_near = ndi.maximum_filter(roof, size=reach)
        centres = np.column_stack((x0 + (cols + 0.5) * cell, y0 + (rows + 0.5) * cell))
        cell_ground = _ground(ground_sampler, centres)
        cell_ground = np.where(np.isfinite(cell_ground), cell_ground, float(np.min(ground)))
        top_abs = cell_ground + (top_level[rows, cols] + 1) * bin_m
        high = np.isfinite(roof_near[rows, cols]) & (top_abs - roof_near[rows, cols] >= cfg["pipe_above_roof_m"])
        column[rows[~high], cols[~high]] = False
    labels, count = ndi.label(column, structure=np.ones((3, 3), dtype=bool))
    pipes: list[dict] = []
    dropped: dict[str, int] = {}
    for label in range(1, count + 1):
        rr, cc = np.nonzero(labels == label)
        report["candidates"] += 1
        xy = np.column_stack((x0 + (cc + 0.5) * cell, y0 + (rr + 0.5) * cell))
        rect = MultiPoint(xy).buffer(cell / 2.0, cap_style="square").minimum_rotated_rectangle
        corners = np.asarray(rect.exterior.coords, float)[:4]
        long_side = max(float(np.linalg.norm(corners[1] - corners[0])), float(np.linalg.norm(corners[2] - corners[1])))
        if long_side > cfg["pipe_max_m"] + 2 * cell:  # the dilation adds a cell on each side
            dropped["not_thin"] = dropped.get("not_thin", 0) + 1
            continue
        centre = xy.mean(axis=0)
        near = (np.abs(dsm[:, 0] - centre[0]) <= 2.0) & (np.abs(dsm[:, 1] - centre[1]) <= 2.0)
        near &= np.asarray(shapely.contains_xy(inner, dsm[:, 0], dsm[:, 1])) if near.any() else near
        if near.sum() < 10:
            dropped["no_roof_beside"] = dropped.get("no_roof_beside", 0) + 1
            continue
        roof_z = float(np.median(dsm[near, 2]))
        base = float(_ground(ground_sampler, centre[None, :])[0]) if ground_sampler is not None else float(np.min(pts[:, 2]))
        top = base + (int(top_level[rr, cc].max()) + 1) * bin_m
        if top - roof_z < cfg["pipe_above_roof_m"] or top - roof_z > cfg["max_height_m"]:
            dropped["not_above_roof"] = dropped.get("not_above_roof", 0) + 1
            continue
        diameter = max(min(long_side - 2 * cell, cfg["pipe_max_m"]), 2 * cell)
        pipes.append({"center": [float(centre[0]), float(centre[1])], "profile": "circle", "width": round(diameter, 3),
                      "depth": round(diameter, 3), "rotation": 0.0, "base_z": round(base + cfg["pipe_start_m"], 3), "top_z": round(top, 3),
                      "height": round(top - base - cfg["pipe_start_m"], 3), "rise_m": round(top - roof_z, 3), "source": "facade_pipe"})
    report.update({"dropped": dropped, "pipes": len(pipes)})
    return pipes, report


def drop_floating_chimneys(chimneys: list[dict], xyz: np.ndarray, classes: np.ndarray | None, settings: dict | None = None, *,
                           codes: tuple[int, ...] = (6, 144, 145)) -> tuple[list[dict], int]:
    """Roof chimneys whose body is carried by points: the building / roof points (``codes``) inside the chimney outline
    (+ 0.1 m) fill at least ``min_support`` of the ``support_bin_m`` height bins between the roof (``top_z - rise_m``)
    and the top.  A DSM blob of a few stray points (noise, a bird, a cable) floating above the roof has empty bins
    between roof and top and is dropped, and so is a body whose points are mostly (``TREE_BODY_SHARE``) tree points (a
    crown over the roof).  Facade pipes (own vertical-cover gate) and chimneys without points to test
    (no classes, or no cloud point above the roof in the outline) stay.  Returns ``(kept, dropped count)``."""
    cfg = chimney_settings(settings)
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if classes is None or len(classes) != len(xyz) or not chimneys:
        return list(chimneys), 0
    centres = np.asarray([item["center"][:2] for item in chimneys], dtype=float)
    lo, hi = centres.min(axis=0) - 3.0, centres.max(axis=0) + 3.0  # one crop of the (whole-scene) cloud for all chimneys
    crop = np.flatnonzero((xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0]) & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1]))
    xyz, classes = xyz[crop], np.asarray(classes)[crop]
    bin_m = max(float(cfg["support_bin_m"]), 0.05)
    kept: list[dict] = []
    for item in chimneys:
        if item.get("source") == "facade_pipe" or "rise_m" not in item or "top_z" not in item:
            kept.append(item)
            continue
        cx, cy = map(float, item["center"][:2])
        angle = math.radians(float(item.get("rotation", 0.0)))
        half_w = 0.5 * float(item["width"]) + 0.1
        half_d = 0.5 * float(item.get("depth") or item["width"]) + 0.1
        top = float(item["top_z"])
        roof = top - float(item["rise_m"])
        reach = math.hypot(half_w, half_d)
        near = np.flatnonzero((np.abs(xyz[:, 0] - cx) <= reach) & (np.abs(xyz[:, 1] - cy) <= reach)
                              & (xyz[:, 2] > roof) & (xyz[:, 2] <= top + bin_m))
        du = (xyz[near, 0] - cx) * math.cos(angle) + (xyz[near, 1] - cy) * math.sin(angle)
        dv = -(xyz[near, 0] - cx) * math.sin(angle) + (xyz[near, 1] - cy) * math.cos(angle)
        inside = near[(np.abs(du) <= half_w) & (np.abs(dv) <= half_d)] if item.get("profile") != "circle" else near[np.hypot(du, dv) <= half_w]
        if len(inside) and np.isin(classes[inside], (TREE, TREE_TRUNK)).mean() > TREE_BODY_SHARE:
            continue
        inside = inside[np.isin(classes[inside], codes)]
        if not len(inside):  # the cloud does not cover it (the DSM alone saw it): nothing to test, kept
            kept.append(item)
            continue
        bins = max(1, int(math.ceil((top - roof) / bin_m)))
        hit = np.unique(np.clip(np.floor((xyz[inside, 2] - roof) / bin_m).astype(int), 0, bins - 1))
        if len(hit) / bins >= float(cfg["min_support"]):
            kept.append({**item, "support": round(len(hit) / bins, 2)})
    return kept, len(chimneys) - len(kept)


__all__ = ["DEFAULT_CHIMNEYS", "chimney_settings", "detect_facade_pipes", "detect_roof_chimneys", "drop_floating_chimneys"]
