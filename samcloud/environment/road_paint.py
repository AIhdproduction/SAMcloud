# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Colour and local surface evidence for road paint, independent of the classifier."""

from __future__ import annotations

import cv2
import numpy as np


def paint_tones(rgb: np.ndarray) -> np.ndarray:
    """HSV candidates in RGB byte data. Codes 1..4 denote white, yellow, blue and red."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    tone = np.zeros(h.shape, np.uint8)
    tone[(s <= 50) & (v >= 155)] = 1
    vivid = (s >= 85) & (v >= 100)
    tone[vivid & (h >= 16) & (h <= 36) & (v >= 145)] = 2
    tone[vivid & (h >= 95) & (h <= 132)] = 3
    tone[vivid & ((h <= 9) | (h >= 172))] = 4
    return tone


def _tiles(xyz, indices, span, margin):
    """Bound raster memory even for widely separated survey strips. Neighbours supply the halo."""
    keys = np.floor(xyz[indices, :2] / span).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    starts = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)), len(order)]
    groups = {tuple(keys[order[i]]): indices[order[i:j]] for i, j in zip(starts[:-1], starts[1:])}
    for (x, y), core in groups.items():
        origin = np.array([x, y]) * span - margin
        parts = [core]
        for i in range(x - 1, x + 2):
            for j in range(y - 1, y + 2):
                other = groups.get((i, j))
                if other is None or other is core:
                    continue
                relative = xyz[other, :2] - origin
                parts.append(other[((relative >= 0) & (relative < span + 2 * margin)).all(axis=1)])
        yield origin, np.concatenate(parts), len(core)


def _local_median_mad(values, seen, cell, reach=5):
    """Median and 1.4826 * MAD of the observed cells within about ``(2 * reach + 1) * block * cell`` m (coarse blocks)."""
    size = values.shape[0]
    block = max(4, int(round(0.32 / cell)))
    pad = -size % block
    padded = np.pad(np.where(seen, values, np.nan), ((0, pad), (0, pad)), constant_values=np.nan)
    n = padded.shape[0] // block
    blocks = padded.reshape(n, block, n, block).transpose(0, 2, 1, 3).reshape(n, n, -1)

    def smooth(grid):
        # Vectorised NaN-aware median over the (2 * reach + 1)^2 block neighbourhood (edge cells repeat); no Python callback.
        edge = np.pad(grid, reach, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(edge, (2 * reach + 1, 2 * reach + 1))
        return np.nanmedian(windows.reshape(*grid.shape, -1), axis=-1)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = smooth(np.nanmedian(blocks, axis=-1))
        up = cv2.resize(np.nan_to_num(median, nan=float(np.nanmedian(values[seen])) if seen.any() else 0.0).astype(np.float32),
                        (n * block, n * block), interpolation=cv2.INTER_LINEAR)
        deviation = np.abs(padded - up)
        mad = smooth(np.nanmedian(deviation.reshape(n, block, n, block).transpose(0, 2, 1, 3).reshape(n, n, -1), axis=-1))
    spread = cv2.resize(np.nan_to_num(1.4826 * mad, nan=0.0).astype(np.float32), (n * block, n * block), interpolation=cv2.INTER_LINEAR)
    return up[:size, :size], spread[:size, :size]


def paint_indices(xyz, rgb, eligible, settings=None, report=None):
    """Return only individual paint-coloured points supported by a contrasting, flat patch."""
    cfg = settings or {}
    cell = float(cfg.get("cell_m", 0.04))
    area = float(cfg.get("min_area_m2", 0.05))
    height = float(cfg.get("max_height_m", 0.08))
    white_k, white_floor = float(cfg.get("white_k", 2.5)), float(cfg.get("white_floor", 18))  # gain = max(floor, k * local MAD)
    if not (0.01 <= cell <= 0.1 and area > 0 and height > 0):
        raise ValueError("Invalid road paint cell size, minimum area or height tolerance")
    indices = np.flatnonzero(eligible & np.isfinite(xyz).all(axis=1))
    if not len(indices):
        return indices
    # A sparse cloud needs coarser cells (about ``cell_points`` per occupied cell), or the paint breaks into specks.
    cells = np.floor(xyz[indices, :2] / 0.5).astype(np.int64)
    occupied = 0.25 * len(np.unique((cells[:, 0] << 32) + cells[:, 1]))  # 1-D keys: a 2-D unique on 20 M points takes minutes
    wanted = np.sqrt(float(cfg.get("cell_points", 4.0)) * occupied / len(indices))
    cell = float(np.clip(np.ceil(100 * wanted) / 100, cell, max(cell, float(cfg.get("cell_max_m", 0.10)))))
    halo = int(np.ceil(1.25 / cell))
    size = 512 + 2 * halo
    window = 2 * int(round(0.8 / cell)) + 1
    result = []
    for origin, ids, count in _tiles(xyz, indices, 512 * cell, halo * cell):
        colors = rgb[ids]
        tone = paint_tones(colors[:, None, :]).ravel()
        if not tone[:count].any():
            continue
        col, row = np.floor((xyz[ids, :2] - origin) / cell).astype(int).clip(0, size - 1).T
        key = row * size + col

        def raster(values=None):
            return np.bincount(key, weights=values, minlength=size * size).reshape(size, size).astype(np.float32)

        def neighbourhood(values):
            return cv2.boxFilter(values, -1, (window, window), normalize=False, borderType=cv2.BORDER_CONSTANT)

        # Equal weight per occupied cell prevents a dense scan of one kerb from biasing the background.
        density = raster()
        seen = (density > 0).astype(np.float32)
        support = np.maximum(neighbourhood(seen), 1)
        density = np.maximum(density, 1)
        value = colors.max(axis=1).astype(np.float32)
        chroma = value - colors.min(axis=1)
        z = xyz[ids, 2] - np.median(xyz[ids, 2])
        level = neighbourhood(raster(z) / density) / support
        flat = np.abs(z - level[row, col]) <= height
        mean_value = raster(value) / density
        mean_chroma = raster(chroma) / density
        light = neighbourhood(mean_value) / support
        saturation = neighbourhood(mean_chroma) / support
        # Neutral support on both sides excludes grass, gravel edges and the bright side of a shadow.
        neutral = seen * (mean_chroma <= float(cfg.get("neutral_chroma", 24)))
        pavement = (neighbourhood(neutral) >= 0.55 * support) & (support >= 25)
        # White paint must stand out from the local pavement brightness by several robust spreads (median + k * MAD of
        # the pavement within a few metres): a worn light road needs little, a dark mottled one more.
        reference, spread = _local_median_mad(mean_value, seen > 0, cell)
        gain = np.maximum(white_floor, white_k * spread)
        white = (tone == 1) & (value - reference[row, col] >= gain[row, col])
        coloured = (tone >= 2) & (chroma - saturation[row, col] >= 44)
        candidate = flat & (white | coloured)
        votes = raster(candidate) / density
        mask = (pavement & (votes >= 0.45)).astype(np.uint8)
        # A shadow boundary has bright unpainted neighbours. Compare with their upper light level.
        background = seen * (mask == 0)
        weight = np.maximum(neighbourhood(background), 1)
        mean = neighbourhood(background * mean_value) / weight
        std = np.sqrt(np.maximum(neighbourhood(background * mean_value**2) / weight - mean**2, 0))
        clear = (mean_value - mean >= np.maximum(gain + 2, 1.8 * std)) | (mean_chroma - saturation >= 40)
        # Paving, gravel and cobbles vary from cell to cell: their pale joints and borders are no paint. Asphalt hardly varies.
        small = 2 * int(round(0.3 / cell)) + 1
        apart = seen * (cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0)  # not the paint's own blurred edge
        bg = np.maximum(cv2.boxFilter(apart, -1, (small, small), normalize=False), 1)
        bg_mean = cv2.boxFilter(apart * mean_value, -1, (small, small), normalize=False) / bg
        texture = np.sqrt(np.maximum(cv2.boxFilter(apart * mean_value**2, -1, (small, small), normalize=False) / bg - bg_mean**2, 0))
        mask &= (clear & (texture <= float(cfg.get("max_texture", 18)))).astype(np.uint8)
        # The paint's blurred edge cells hold paint-coloured points too: grow the mask by one cell for the point selection.
        grown = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        candidate &= grown[row, col] > 0
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        observed = np.bincount(labels[mask > 0], minlength=n)
        # Real paint is embedded in scanned pavement. A pale strip beside a void or a wall is no marking.
        near = cv2.dilate(labels.astype(np.float32), np.ones((2 * int(round(0.28 / cell)) + 1,) * 2, np.uint8))
        ring = (labels == 0) & (near > 0)
        halo_id = near[ring].astype(int)
        scanned = cv2.dilate(seen.astype(np.uint8), np.ones((3, 3), np.uint8))[ring] > 0
        embedded = np.bincount(halo_id[scanned], minlength=n) >= 0.65 * np.maximum(np.bincount(halo_id, minlength=n), 1)
        keep = (observed * cell**2 >= area * 0.6) & (stats[:, 4] * cell**2 >= area) & embedded
        keep[0] = False
        # Texture of the surroundings: paving and gravel vary a lot from cell to cell, asphalt hardly does.
        seen_halo = seen[ring] > 0
        halo_count = np.maximum(np.bincount(halo_id[seen_halo], minlength=n), 1)
        weight = mean_value[ring][seen_halo]
        first = np.bincount(halo_id[seen_halo], weights=weight, minlength=n) / halo_count
        halo_texture = np.sqrt(np.maximum(np.bincount(halo_id[seen_halo], weights=weight**2, minlength=n) / halo_count - first**2, 0))
        for k in np.flatnonzero(keep):
            x, y, w, h, cells = stats[k]
            pixels = cv2.findNonZero((labels[y:y+h, x:x+w] == k).astype(np.uint8))
            short, long = sorted((v + 1) * cell for v in cv2.minAreaRect(pixels)[1])
            fill = cells * cell**2 / (short * long)
            hull = cv2.convexHull(pixels)
            solidity = cells / (cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True) + 1)
            stripe = long >= 1.5 * short and fill >= 0.48
            # A compact blob must have a clean, straight-edged outline: pale paving patches are ragged. Long thin runs
            # (a worn, broken line) are judged by their stripe-like extent instead.
            compact = solidity >= float(cfg.get("min_blob_solidity", 0.85)) or long >= 3 * short
            blob = long >= 1.0 and fill >= 0.2 and observed[k] >= 0.65 * cells and compact
            shape = long >= 0.45 and 0.045 <= cells * cell**2 / long <= 0.65 and (stripe or blob)
            keep[k] = shape and halo_texture[k] <= float(cfg.get("max_halo_texture", 22))
            if report is not None:
                report.append({"x": float(origin[0] + (x + w / 2) * cell), "y": float(origin[1] + (y + h / 2) * cell), "area": cells * cell**2,
                               "long": long, "short": short, "fill": fill, "solidity": solidity, "texture": float(halo_texture[k]),
                               "shape": bool(shape), "kept": bool(keep[k]), "tile_scale": float(np.median(spread[seen > 0]))})
        if report is not None:
            report.append({"tile": (origin, cell, mask, labels, keep, votes)})
        owner = cv2.dilate(labels.astype(np.float32), np.ones((3, 3), np.uint8)).astype(int)
        result.append(ids[:count][(candidate & keep[owner[row, col]])[:count]])
    return np.concatenate(result) if result else indices[:0]
