# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Glazed partitions: interior walls of glass between floor and a head rail / bulkhead.

A glass partition returns hardly any points at mid height (the glass is transparent), so no wall face is measured and the
plan has no wall there: the rooms behind it flood into each other and its doors are never searched (the 3D opening
refinement scans wall lines only).  What a scan does measure is the frame: a head rail or bulkhead below the ceiling that
runs straight along the whole partition, and posts (mullions, door frames) that stand from the floor up to it.

``detect_glazed_partitions`` finds those lines on the vertical-occupancy bitmask of the plan (height bins of all points per
pixel):

* head band: a thin straight line of points in the top bins (``head_from_fraction`` of the storey height and up), at least
  ``min_length_m`` long, with no head points ``side_clear_m`` to either side (a lower ceiling or a soffit is an area, not a
  line);
* glass: at mid height (``mid_band_m``) at most ``max_mid_share`` of the line holds points;
* posts: at least ``min_posts`` posts (points over ``post_fill`` of the bins from the floor up to the head band) inside the
  line and no stretch between posts / line ends longer than ``max_pane_m`` (a beam over an open passage has no posts);
* floor on both sides (within ``side_floor_m`` of the line): an interior partition, never the facade.

The double-wall stage adds a wall of ``thickness_m`` where such a line is not already a wall body.  Doors in it are then
found like in any other wall (floor gap with door or see-through evidence); the glazing stays wall, so the rooms close.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from samcloud.ortho.vector.raster_grid import RasterGrid


@dataclass(frozen=True, slots=True)
class GlazedPartitionSettings:
    head_from_fraction: float = 0.82
    mid_band_m: tuple[float, float] = (0.5, 1.8)
    min_length_m: float = 2.0
    max_gap_m: float = 0.30
    lateral_m: float = 0.06
    side_clear_m: float = 0.35
    max_side_head_share: float = 0.30
    min_head_share: float = 0.70
    max_mid_share: float = 0.60
    post_fill: float = 0.70
    min_posts: int = 2
    max_pane_m: float = 3.2
    side_floor_m: tuple[float, float] = (0.3, 1.5)
    min_side_floor_share: float = 0.30
    min_piece_m: float = 0.30
    cell_m: float = 0.05


def _bit_mask(indices: range) -> int:
    value = 0
    for index in indices:
        value |= 1 << index
    return value


def _popcount(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.uint32)
    count = np.zeros(values.shape, dtype=np.int32)
    while values.any():
        count += (values & 1).astype(np.int32)
        values = values >> 1
    return count


def _sample(raster: np.ndarray, grid: RasterGrid, points: np.ndarray) -> np.ndarray:
    rows = np.round((grid.max_y - points[:, 1]) / grid.pixel_size - 0.5).astype(np.int64)
    cols = np.round((points[:, 0] - grid.min_x) / grid.pixel_size - 0.5).astype(np.int64)
    inside = (rows >= 0) & (rows < raster.shape[0]) & (cols >= 0) & (cols < raster.shape[1])
    values = np.zeros(len(points), dtype=raster.dtype)
    values[inside] = raster[rows[inside], cols[inside]]
    return values


def _band_or(raster: np.ndarray, grid: RasterGrid, positions: np.ndarray, normal: np.ndarray, half: float, step: float) -> np.ndarray:
    """Bitwise OR (or logical OR for bool rasters) of ``raster`` across the line at each position, +-``half``."""
    offsets = np.arange(-half, half + 1e-9, step) if half > 0 else np.zeros(1)
    out = np.zeros(len(positions), dtype=raster.dtype)
    for offset in offsets:
        out = out | _sample(raster, grid, positions + normal[None, :] * offset)
    return out


def _side_floor(floor: np.ndarray, grid: RasterGrid, positions: np.ndarray, normal: np.ndarray, settings: GlazedPartitionSettings, upm: float) -> np.ndarray:
    """Per position: floor somewhere between side_floor_m[0] and side_floor_m[1] on the ``normal`` side."""
    found = np.zeros(len(positions), dtype=bool)
    for offset in np.arange(settings.side_floor_m[0], settings.side_floor_m[1] + 1e-9, 0.1):
        found |= _sample(floor, grid, positions + normal[None, :] * offset * upm).astype(bool)
    return found


def _segments(head: np.ndarray, grid: RasterGrid, upm: float, settings: GlazedPartitionSettings) -> list[tuple[np.ndarray, np.ndarray]]:
    """Straight head-band segments (plan units), longest first, near-duplicates removed."""
    import cv2

    factor = max(1, int(round(settings.cell_m * upm / grid.pixel_size)))
    rows, cols = head.shape
    pad_r, pad_c = (-rows) % factor, (-cols) % factor
    padded = np.pad(head, ((0, pad_r), (0, pad_c)))
    coarse = padded.reshape(padded.shape[0] // factor, factor, padded.shape[1] // factor, factor).any(axis=(1, 3)).astype(np.uint8) * 255
    cell = grid.pixel_size * factor
    found = cv2.HoughLinesP(coarse, 1, np.pi / 360, threshold=max(10, int(0.5 * settings.min_length_m * upm / cell)),
                            minLineLength=max(2, int(settings.min_length_m * upm / cell)), maxLineGap=max(1, int(settings.max_gap_m * upm / cell)))
    if found is None:
        return []
    segments = []
    for c0, r0, c1, r1 in found[:, 0]:
        a = np.array([grid.min_x + (c0 + 0.5) * cell, grid.max_y - (r0 + 0.5) * cell])
        b = np.array([grid.min_x + (c1 + 0.5) * cell, grid.max_y - (r1 + 0.5) * cell])
        segments.append((a, b))
    segments.sort(key=lambda item: -float(np.linalg.norm(item[1] - item[0])))
    kept: list[tuple[np.ndarray, np.ndarray]] = []
    tolerance = 0.15 * upm
    for a, b in segments:
        length = float(np.linalg.norm(b - a))
        direction = (b - a) / max(length, 1e-9)
        duplicate = False
        for ka, kb in kept:
            kd = (kb - ka) / max(float(np.linalg.norm(kb - ka)), 1e-9)
            if abs(float(direction[0] * kd[1] - direction[1] * kd[0])) > math.sin(math.radians(5.0)):
                continue
            kn = np.array([-kd[1], kd[0]])
            if max(abs(float((a - ka) @ kn)), abs(float((b - ka) @ kn))) > tolerance:
                continue
            s0, s1 = sorted((float((a - ka) @ kd), float((b - ka) @ kd)))
            overlap = max(0.0, min(s1, float(np.linalg.norm(kb - ka))) - max(s0, 0.0))
            if overlap >= 0.5 * length:
                duplicate = True
                break
        if not duplicate:
            kept.append((a, b))
    return kept


def detect_glazed_partitions(
    bits: np.ndarray | None,
    bins: int,
    storey_height: float,
    floor: np.ndarray | None,
    grid: RasterGrid,
    units_per_metre: float,
    settings: GlazedPartitionSettings = GlazedPartitionSettings(),
    walls: Any = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Glazed partition stretches ``(start, end)`` in plan units, and a record per examined head-band segment.

    ``bits``: per pixel, bit ``i`` set when points lie in height bin ``i`` of ``bins`` equal bins from the floor to
    ``storey_height`` (plan units).  ``floor``: free / measured floor raster.  ``walls`` (optional shapely geometry): existing
    wall bodies; the stretches they already cover are left out.
    """
    if bits is None or storey_height <= 0.0 or floor is None:
        return [], []
    upm = max(float(units_per_metre), 1e-9)
    bits = np.asarray(bits, dtype=np.uint32)
    head_from = min(bins - 1, int(math.floor(settings.head_from_fraction * bins)))
    head_mask = np.uint32(_bit_mask(range(head_from, bins)))
    bin_height = storey_height / bins
    mid_from = max(0, int(math.floor(settings.mid_band_m[0] * upm / bin_height)))
    mid_to = min(bins, int(math.ceil(settings.mid_band_m[1] * upm / bin_height)))
    mid_mask = np.uint32(_bit_mask(range(mid_from, mid_to)))
    post_bins = list(range(1, head_from))
    post_mask = np.uint32(_bit_mask(post_bins))
    head = (bits & head_mask) > 0
    if not head.any():
        return [], []
    step = 0.05 * upm
    lateral = settings.lateral_m * upm
    records: list[dict[str, Any]] = []
    result: list[tuple[np.ndarray, np.ndarray]] = []
    floor = np.asarray(floor, dtype=bool)
    if walls is None:
        from shapely.geometry import GeometryCollection

        walls = GeometryCollection()
    for a, b in _segments(head, grid, upm, settings):
        length = float(np.linalg.norm(b - a))
        direction = (b - a) / max(length, 1e-9)
        normal = np.array([-direction[1], direction[0]])
        along = np.arange(0.0, length + 1e-9, step)
        positions = a[None, :] + along[:, None] * direction[None, :]
        line_bits = _band_or(bits, grid, positions, normal, lateral, grid.pixel_size)
        head_here = (line_bits & head_mask) > 0
        side_head = np.maximum(
            ((_band_or(bits, grid, positions + normal * settings.side_clear_m * upm, normal, lateral, grid.pixel_size) & head_mask) > 0).astype(float),
            ((_band_or(bits, grid, positions - normal * settings.side_clear_m * upm, normal, lateral, grid.pixel_size) & head_mask) > 0).astype(float),
        )
        uncovered = np.ones(len(along), dtype=bool)
        if not walls.is_empty:
            from shapely.geometry import Point

            uncovered = np.array([walls.distance(Point(float(p[0]), float(p[1]))) > 0.12 * upm for p in positions])
        record: dict[str, Any] = {"start": np.round(a / upm, 2).tolist(), "end": np.round(b / upm, 2).tolist(), "length_m": round(length / upm, 2),
                                  "head_share": round(float(head_here.mean()), 2), "side_head_share": round(float(side_head.mean()), 2),
                                  "uncovered_share": round(float(uncovered.mean()), 2), "pieces": []}
        records.append(record)
        if head_here.mean() < settings.min_head_share or side_head.mean() > settings.max_side_head_share:
            record["reason"] = "not a thin head line"
            continue
        # uncovered pieces (a covered blip of up to 0.3 m does not split a piece)
        flags = uncovered.copy()
        index = 0
        while index < len(flags):
            if flags[index]:
                index += 1
                continue
            end = index
            while end < len(flags) and not flags[end]:
                end += 1
            if 0 < index and end < len(flags) and (end - index) * step <= 0.3 * upm:
                flags[index:end] = True
            index = end
        pieces: list[slice] = []
        index = 0
        while index < len(flags):
            if not flags[index]:
                index += 1
                continue
            end = index
            while end < len(flags) and flags[end]:
                end += 1
            if (end - 1 - index) * step >= settings.min_piece_m * upm:
                pieces.append(slice(index, end))
            index = end
        if not pieces:
            record["reason"] = "covered by walls"
            continue
        # The partition is judged as a whole over its uncovered pieces: walls that butt into it (room dividers) split it into
        # pieces but each junction is a frame anchor like a post.
        keep = np.zeros(len(along), dtype=bool)
        for piece in pieces:
            keep[piece] = True
        total = float(keep.sum() * step)
        mid_share = float(((line_bits[keep] & mid_mask) > 0).mean())
        fill = _popcount(line_bits & post_mask) / max(len(post_bins), 1)
        post_flags = (fill >= settings.post_fill) & keep
        post_centres: list[float] = []
        run_start = None
        for k, flag in enumerate(list(post_flags) + [False]):
            if flag and run_start is None:
                run_start = k
            elif not flag and run_start is not None:
                post_centres.append(float(along[(run_start + k - 1) // 2]))
                run_start = None
        ends = [(float(along[piece.start]), float(along[piece.stop - 1])) for piece in pieces]
        interior = [c for c in post_centres if any(t0 + 0.3 * upm <= c <= t1 - 0.3 * upm for t0, t1 in ends)]
        junctions = len(pieces) - 1
        marks = sorted({*interior, *(t for pair in ends for t in pair)})
        panes = [b_ - a_ for a_, b_ in zip(marks[:-1], marks[1:]) if keep[min(int(round((a_ + b_) / 2.0 / step)), len(keep) - 1)]]
        pane = max(panes) if panes else total
        left = _side_floor(floor, grid, positions, normal, settings, upm)
        right = _side_floor(floor, grid, positions, -normal, settings, upm)
        record.update(uncovered_m=round(total / upm, 2), mid_share=round(mid_share, 2), posts=len(interior), junctions=junctions,
                      max_pane_m=round(float(pane) / upm, 2), floor_left=round(float(left[keep].mean()), 2), floor_right=round(float(right[keep].mean()), 2))
        if total < settings.min_length_m * upm:
            record["reason"] = "short"
        elif mid_share > settings.max_mid_share:
            record["reason"] = "mid height not glass"
        elif len(interior) + junctions < settings.min_posts or pane > settings.max_pane_m * upm:
            record["reason"] = "no frame posts"
        elif min(float(left[keep].mean()), float(right[keep].mean())) < settings.min_side_floor_share:
            record["reason"] = "no floor on both sides"
        else:
            record["accepted"] = True
            for piece in pieces:
                t0, t1 = float(along[piece.start]), float(along[piece.stop - 1])
                info = {"from_m": round(t0 / upm, 2), "to_m": round(t1 / upm, 2)}
                record["pieces"].append(info)
                # a piece beyond the building (no floor on either side: the head line runs on outside) is not added
                if max(float(left[piece].mean()), float(right[piece].mean())) < settings.min_side_floor_share:
                    info["reason"] = "outside"
                    continue
                stretch = (a + direction * t0, a + direction * t1)
                result.append(stretch)
                from shapely.geometry import LineString

                # later (parallel, overlapping) head segments see this partition as a wall
                walls = walls.union(LineString([tuple(stretch[0]), tuple(stretch[1])]).buffer(0.15 * upm))
    return result, records
