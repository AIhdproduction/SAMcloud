# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Beams on a roof (steel girders, purlins on a flat roof): narrow, long, raised strips of the DSM.

The roof planes and the roof partition must not see them: a 0.5 m wide girder 0.8 m above a flat roof otherwise becomes a
row of narrow raised roof cells (a "roof" that is no roof).  :func:`detect_roof_beams` finds them on the DSM raster of
one building and returns

* the beams (axis start / end, width, depth = height above the roof, underside = the roof below), in local metres;
* the DSM with the beam cells lowered onto the roof below (what the roof reconstruction then uses);
* a small report (counts and why candidates were dropped).

Method (generic, no project constants; all values in ``buildings.beams``):

1. raster in the building's main direction (edge-length weighted angle of the footprint, modulo 90 deg), one cell = the
   DSM resolution;
2. grey opening with a square wider than any beam (``opening_m``): the roof without everything narrower than that;
   top-hat = DSM - opening = what stands on the roof;
3. top-hat cells between ``min_height_m`` and ``max_height_m`` above a roof that is at least ``min_roof_height_m`` above
   the terrain; a binary opening with a line of ``min_length_m`` along each raster axis keeps only long straight runs
   (crossing beams of a grid fall apart into their straight members);
4. a run is a beam when the roof on both sides is measured and level (not a parapet on a roof step), at most ``max_width_m`` wide, at least ``min_aspect`` times longer than wide, its top is
   flat along the axis (``max_top_spread_m``) and it does not follow the roof outline (a parapet / Attika stays roof:
   ``edge_clearance_m``, ``parapet_share``);
5. collinear runs of the same height are one beam when the gap between them is at most ``merge_gap_m`` and has no
   measured roof in it (DSM holes or raised cells only: a beam is never extended over a measured roof); a beam must be
   ``min_beam_length_m`` long in the end.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

DEFAULT_BEAMS: dict[str, Any] = {
    "enabled": True,
    "min_height_m": 0.25,
    "max_height_m": 1.5,
    "max_width_m": 0.8,
    "min_width_m": 0.1,
    "min_length_m": 2.0,
    "min_beam_length_m": 3.0,
    "merge_gap_m": 4.0,
    "min_aspect": 3.0,
    "opening_m": 1.5,
    "edge_clearance_m": 0.5,
    "parapet_share": 0.7,
    "max_top_spread_m": 0.25,
    "min_roof_height_m": 1.5,
}


def beam_settings(cfg: dict | None) -> dict[str, Any]:
    """``buildings.beams`` with defaults (:data:`DEFAULT_BEAMS`)."""
    cfg = dict(cfg or {})
    out: dict[str, Any] = {}
    for key, value in DEFAULT_BEAMS.items():
        raw = cfg.get(key, value)
        out[key] = bool(raw) if isinstance(value, bool) else float(raw)
    return out


def main_direction(footprint: Any) -> float:
    """Main direction (radians, 0..pi/2) of a footprint: edge-length weighted histogram of the edge angles modulo 90 deg."""
    polygons = [footprint] if footprint.geom_type == "Polygon" else list(getattr(footprint, "geoms", []))
    angles, weights = [], []
    for polygon in polygons:
        ring = np.asarray(polygon.exterior.coords, dtype=float)
        delta = np.diff(ring[:, :2], axis=0)
        length = np.hypot(delta[:, 0], delta[:, 1])
        angles.extend(np.mod(np.arctan2(delta[:, 1], delta[:, 0]), math.pi / 2.0))
        weights.extend(length)
    if not angles:
        return 0.0
    degrees, weights = np.degrees(np.asarray(angles)), np.asarray(weights)
    bins = np.zeros(90)
    np.add.at(bins, np.clip(degrees.astype(int), 0, 89), weights)
    smooth = bins + np.roll(bins, 1) + np.roll(bins, -1)
    peak = int(np.argmax(smooth)) + 0.5
    offset = ((degrees - peak + 45.0) % 90.0) - 45.0
    near = np.abs(offset) <= 1.5
    if near.any() and weights[near].sum() > 0:
        peak += float(np.average(offset[near], weights=weights[near]))
    return float(math.radians(peak % 90.0))


def _ground(sampler: Callable | None, xy: np.ndarray) -> np.ndarray:
    if sampler is None or not len(xy):
        return np.full(len(xy), -np.inf)
    try:
        return np.asarray(sampler(xy), dtype=float).reshape(-1)
    except Exception:  # noqa: BLE001 - samplers taking (x, y)
        return np.asarray([float(sampler(float(x), float(y))) for x, y in xy], dtype=float)


def _side_heights(filled: np.ndarray, valid: np.ndarray, axis: int, across: float, a0: int, a1: int, width: float, res: float) -> float | None:
    """Median roof height beside a run (0.3-0.5 m off each side); None when a side is unmeasured, when the two sides differ
    by more than 0.3 m (a strip on a roof step / at the edge of a lower roof is a parapet or wall top) or when the roof
    falls away from the run on both sides (a ridge)."""
    along = np.arange(a0, a1 + 1)
    medians, falls = [], []
    for sign in (-1.0, 1.0):
        band = []
        for start, stop in ((0.3, 0.5), (0.5, 0.9)):  # near and far strip beside the run
            offsets = np.arange(width / 2.0 + start, width / 2.0 + stop + 1e-9, res) / res
            lines = np.round(across + sign * offsets).astype(int)
            if axis == 1:
                rows, cols = np.meshgrid(lines, along, indexing="ij")
            else:
                cols, rows = np.meshgrid(lines, along, indexing="ij")
            inside = (rows >= 0) & (rows < filled.shape[0]) & (cols >= 0) & (cols < filled.shape[1])
            rows, cols = rows[inside], cols[inside]
            measured = valid[rows, cols]
            if not len(measured) or measured.mean() < 0.3:
                return None
            band.append(float(np.median(filled[rows[measured], cols[measured]])))
        medians.append(band[0])
        falls.append(band[0] - band[1])
    if abs(medians[0] - medians[1]) > 0.3:
        return None
    if min(falls) > 0.06:  # the roof falls away on both sides: a ridge (gable / hip), not a beam standing on a roof
        return None
    return float(np.mean(medians))


def _merge_pieces(pieces: list[dict], valid: np.ndarray, candidate: np.ndarray, res: float, cfg: dict) -> list[dict]:
    """Join collinear runs of one axis (same line within one beam width, same underside within 0.3 m) across gaps of at
    most ``merge_gap_m`` whose centre-line cells are DSM holes or raised cells (never across a measured roof)."""
    out: list[dict] = []
    for axis in (1, 0):
        items = sorted((dict(p, parts=[(p["rr"], p["cc"])], pieces=1) for p in pieces if p["axis"] == axis), key=lambda p: p["a0"])
        used = [False] * len(items)
        for index, item in enumerate(items):
            if used[index]:
                continue
            used[index] = True
            current = item
            for other_index in range(index + 1, len(items)):
                other = items[other_index]
                if used[other_index]:
                    continue
                tolerance = max(current["width"], other["width"], 2 * res) / res
                if abs(other["across"] - current["across"]) > tolerance or abs(other["under"] - current["under"]) > 0.3:
                    continue
                gap = other["a0"] - current["a1"] - 1
                if gap * res > cfg["merge_gap_m"]:
                    continue
                if gap > 0:
                    line = int(round((current["across"] + other["across"]) / 2.0))
                    span = np.arange(current["a1"] + 1, other["a0"])
                    if axis == 1:
                        cells_valid, cells_raised = valid[line, span], candidate[line, span]
                    else:
                        cells_valid, cells_raised = valid[span, line], candidate[span, line]
                    if float(np.mean(~cells_valid | cells_raised)) < 0.8:
                        continue  # measured roof in between: two beams, not one
                total = current["cells"] + other["cells"]
                current = {
                    "axis": axis, "a0": min(current["a0"], other["a0"]), "a1": max(current["a1"], other["a1"]),
                    "across": (current["across"] * current["cells"] + other["across"] * other["cells"]) / total,
                    "width": max(current["width"], other["width"]), "cells": total,
                    "under": (current["under"] * current["cells"] + other["under"] * other["cells"]) / total,
                    "depth": (current["depth"] * current["cells"] + other["depth"] * other["cells"]) / total,
                    "spread": max(current["spread"], other["spread"]), "parts": current["parts"] + other["parts"],
                    "pieces": current["pieces"] + other["pieces"],
                }
                used[other_index] = True
            out.append(current)
    return out


def detect_roof_beams(
    xyz: np.ndarray, footprint: Any, ground_sampler: Callable | None, settings: dict | None = None, *, resolution: float = 0.1,
) -> tuple[list[dict], np.ndarray, dict]:
    """Beams on the roof of one building (see module doc); returns ``(beams, xyz with the beams lowered, report)``.

    ``xyz``: DSM cell centres (local metres) around the building; ``footprint``: the building outline (shapely);
    ``ground_sampler``: terrain height at (N, 2) positions.  Without beams the input array is returned unchanged.
    """
    import scipy.ndimage as ndi
    import shapely
    from shapely import affinity

    cfg = beam_settings(settings)
    xyz = np.asarray(xyz, dtype=float)
    report: dict[str, Any] = {"beams": 0, "candidates": 0, "dropped": {}}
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
    cu = u0 + np.arange(shape[1]) * res
    cv = v0 + np.arange(shape[0]) * res
    gu, gv = np.meshgrid(cu, cv)
    inside = np.asarray(shapely.contains_xy(rotated.buffer(-res), gu.ravel(), gv.ravel())).reshape(shape)
    measured = np.isfinite(grid)
    # the turned raster leaves single empty cells between measured ones: those count as measured (filled from a neighbour);
    # real DSM holes (wider gaps) stay unmeasured
    valid = inside & (measured | (ndi.binary_closing(measured, structure=np.ones((3, 3), dtype=bool)) & ~ndi.binary_erosion(~measured, structure=np.ones((3, 3), dtype=bool))))
    if valid.sum() < 50:
        return [], xyz, report
    nearest = ndi.distance_transform_edt(~(valid & measured), return_distances=False, return_indices=True)
    filled = grid[tuple(nearest)]
    size = max(3, int(math.ceil(cfg["opening_m"] / res)) | 1)
    roof = ndi.grey_opening(filled, size=(size, size))
    tophat = filled - roof
    gx = gu * c - gv * s
    gy = gu * s + gv * c
    ground = np.full(shape, -np.inf)
    ground[valid] = _ground(ground_sampler, np.column_stack((gx[valid], gy[valid])))
    ground[~np.isfinite(ground)] = -np.inf
    candidate = valid & (tophat >= cfg["min_height_m"]) & (tophat <= cfg["max_height_m"]) & (roof - ground >= cfg["min_roof_height_m"])
    if not candidate.any():
        return [], xyz, report
    length_cells = max(3, int(round(cfg["min_length_m"] / res)))
    outline = rotated.exterior if rotated.geom_type == "Polygon" else rotated.boundary
    beams: list[dict] = []
    pieces: list[dict] = []
    beam_mask = np.zeros(shape, dtype=bool)
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for axis in (1, 0):  # 1: beams along u (raster rows), 0: beams along v (raster columns)
        structure = np.ones((1, length_cells), dtype=bool) if axis == 1 else np.ones((length_cells, 1), dtype=bool)
        runs = ndi.binary_opening(candidate, structure=structure)
        labels, count = ndi.label(runs)
        for label in range(1, count + 1):
            rr, cc = np.nonzero(labels == label)
            report["candidates"] += 1
            along, across = (cc, rr) if axis == 1 else (rr, cc)
            a0, a1 = int(along.min()), int(along.max())
            length = (a1 - a0 + 1) * res
            per_slice = np.bincount(along - a0, minlength=a1 - a0 + 1)
            width = float(np.median(per_slice[per_slice > 0])) * res
            spread = (int(across.max()) - int(across.min()) + 1) * res
            if length < cfg["min_length_m"]:
                drop("short")
                continue
            if width > cfg["max_width_m"] or spread > cfg["max_width_m"] + 2 * res + 0.2:
                drop("wide")
                continue
            if width < cfg["min_width_m"]:
                drop("thin")
                continue
            if length < cfg["min_aspect"] * width:
                drop("compact")
                continue
            top = filled[rr, cc]
            position = along * res
            fit = np.polyfit(position, top, 1) if np.ptp(position) > 0 else np.array([0.0, float(np.median(top))])
            residual = top - np.polyval(fit, position)
            spread_top = float(np.percentile(residual, 90) - np.percentile(residual, 10))
            if spread_top > cfg["max_top_spread_m"]:
                drop("uneven_top")
                continue
            centre_across = float(np.mean(across))
            ticks = np.linspace(a0, a1, 12)
            if axis == 1:
                samples_u, samples_v = u0 + ticks * res, np.full(12, v0 + centre_across * res)
            else:
                samples_u, samples_v = np.full(12, u0 + centre_across * res), v0 + ticks * res
            near_edge = shapely.distance(outline, shapely.points(samples_u, samples_v)) <= cfg["edge_clearance_m"]
            if float(np.mean(near_edge)) >= cfg["parapet_share"]:
                drop("parapet")
                continue
            side = _side_heights(filled, valid, axis, centre_across, a0, a1, max(width, res), res)
            if side is None:
                drop("one_sided")
                continue
            pieces.append({"axis": axis, "across": centre_across, "a0": a0, "a1": a1, "width": width, "cells": int(len(rr)),
                           "under": float(np.median(roof[rr, cc])), "depth": float(np.median(tophat[rr, cc])), "spread": spread_top,
                           "rr": rr, "cc": cc})
    merged = _merge_pieces(pieces, valid, candidate, res, cfg)
    for piece in merged:
        length = (piece["a1"] - piece["a0"] + 1) * res
        if length < cfg["min_beam_length_m"]:
            drop("short_beam")
            continue
        across = v0 + piece["across"] * res if piece["axis"] == 1 else u0 + piece["across"] * res
        if piece["axis"] == 1:
            ends_uv = np.array([[u0 + (piece["a0"] - 0.5) * res, across], [u0 + (piece["a1"] + 0.5) * res, across]])
        else:
            ends_uv = np.array([[across, v0 + (piece["a0"] - 0.5) * res], [across, v0 + (piece["a1"] + 0.5) * res]])
        ends = np.column_stack((ends_uv[:, 0] * c - ends_uv[:, 1] * s, ends_uv[:, 0] * s + ends_uv[:, 1] * c))
        beams.append({
            "start": [float(ends[0, 0]), float(ends[0, 1])], "end": [float(ends[1, 0]), float(ends[1, 1])],
            "width": round(max(piece["width"], 2 * res, 0.15), 3), "depth": round(max(piece["depth"], 0.05), 3),
            "bottom_z": round(piece["under"], 3), "top_z": round(piece["under"] + piece["depth"], 3), "length": round(length, 3),
            "cells": int(piece["cells"]), "pieces": int(piece["pieces"]), "top_spread_m": round(piece["spread"], 3),
        })
        for rr, cc in piece["parts"]:
            beam_mask[rr, cc] = True
    report["dropped"] = dropped
    report["beams"] = len(beams)
    if not beams:
        return [], xyz, report
    lowered = (ndi.binary_dilation(beam_mask, iterations=1) & candidate) | beam_mask
    hit = lowered[row, col]
    flat = xyz.copy()
    flat[hit, 2] = np.minimum(flat[hit, 2], roof[row[hit], col[hit]])
    report["lowered_cells"] = int(hit.sum())
    report["direction_deg"] = round(math.degrees(theta), 2)
    return beams, flat, report


__all__ = ["DEFAULT_BEAMS", "beam_settings", "detect_roof_beams", "main_direction"]
