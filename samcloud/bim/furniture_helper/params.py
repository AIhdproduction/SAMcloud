# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Structure parameters of a fitted shape (TRELLIS mesh or scan points), in the item frame (u = width axis, v = depth).

From a dense surface sample, sliced every :data:`SLICE_M` in height and rasterised every :data:`CELL_M`:

* ``size_m`` (width, depth, height) and ``bottom_m`` / ``top_m`` above the floor;
* ``top_thickness_m``: the contiguous full-area band at the top (tables, desks, worktops);
* ``legs``: separate supports in the low band (count, centres u/v, thickness) and ``free_below_share`` (how empty the
  space under the top is -- a block or legs);
* ``seat_height_m`` / ``back_height_m`` (chairs, sofas): the widest band at sitting height and the top of the part above
  it that covers only one side;
* ``bands``: height bands of similar footprint with their part boxes (u/v/z ranges) -- e.g. shelf boards.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SLICE_M = 0.02
CELL_M = 0.02


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def to_item_frame(points: np.ndarray, centre_xy: np.ndarray, width_axis: np.ndarray) -> np.ndarray:
    axis_w = np.asarray(width_axis, float) / max(float(np.linalg.norm(width_axis)), 1e-12)
    axis_d = np.array([-axis_w[1], axis_w[0]])
    rel = np.asarray(points[:, :2], float) - np.asarray(centre_xy, float)
    return np.column_stack((rel @ axis_w, rel @ axis_d, points[:, 2]))


def _raster(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hole-filled occupancy grid, its origin cell): a closed outline (the sides of a block) counts as solid."""
    from scipy import ndimage

    low = cells.min(axis=0)
    grid = np.zeros(cells.max(axis=0) - low + 1, dtype=bool)
    grid[tuple((cells - low).T)] = True
    grid = ndimage.binary_closing(np.pad(grid, 1), structure=np.ones((3, 3), dtype=bool))[1:-1, 1:-1] | grid
    return ndimage.binary_fill_holes(grid), low


def _components(grid: np.ndarray, low: np.ndarray) -> list[np.ndarray]:
    from scipy import ndimage

    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    return [np.argwhere(labels == index) + low for index in range(1, count + 1)]


def structure_parameters(points: np.ndarray, *, kind: str = "") -> dict[str, Any]:
    """Parameters of a dense surface sample ``points`` (item frame, metres, z above the floor)."""
    pts = np.asarray(points, float)
    if len(pts) < 50:
        return {"error": "too few points"}
    z0, z1 = float(np.percentile(pts[:, 2], 0.5)), float(np.percentile(pts[:, 2], 99.5))
    lo_uv, hi_uv = np.percentile(pts[:, :2], 1, axis=0), np.percentile(pts[:, :2], 99, axis=0)
    out: dict[str, Any] = {"size_m": [_r(hi_uv[0] - lo_uv[0]), _r(hi_uv[1] - lo_uv[1]), _r(z1 - z0)],
                           "bottom_m": _r(z0), "top_m": _r(z1)}
    footprint_cells = {tuple(c) for c in np.floor(pts[:, :2] / CELL_M).astype(int)}
    full = max(len(footprint_cells), 1)
    edges = np.arange(z0, z1 + SLICE_M, SLICE_M)
    areas, slices = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        band = pts[(pts[:, 2] >= a) & (pts[:, 2] < b)]
        cells = np.unique(np.floor(band[:, :2] / CELL_M).astype(int), axis=0) if len(band) else np.empty((0, 2), int)
        slices.append(cells)
        areas.append(len(cells) / full)
    areas_arr = np.asarray(areas)
    # top slab: from the top down while the band covers most of the footprint
    k = len(areas_arr) - 1
    while k >= 0 and areas_arr[k] < 0.4:
        k -= 1
    top_end = k
    while k >= 0 and areas_arr[k] >= 0.4:
        k -= 1
    slab = (top_end - k) * SLICE_M if top_end >= 0 else 0.0
    out["top_thickness_m"] = _r(slab)
    # low band: 10 .. 35 % of the height above the bottom (legs, pedestal or a closed block)
    height = max(z1 - z0, 1e-6)
    low_band = [i for i, a in enumerate(edges[:-1]) if z0 + 0.10 * height <= a <= z0 + 0.35 * height]
    footprint_area = float(np.prod(np.maximum(hi_uv - lo_uv, CELL_M))) / (CELL_M * CELL_M)
    if low_band:
        cells = np.unique(np.concatenate([slices[i] for i in low_band if len(slices[i])] or [np.empty((0, 2), int)]), axis=0)
        grid, origin = _raster(cells) if len(cells) else (np.zeros((0, 0), bool), np.zeros(2, int))
        out["free_below_share"] = _r(max(0.0, 1.0 - float(grid.sum()) / max(footprint_area, 1.0)), 2)
        legs = []
        for component in _components(grid, origin) if grid.size else []:
            if len(component) > 0.3 * footprint_area:
                continue  # a closed body / panel, not a leg
            if len(component) < 2:
                continue
            centre = (component.mean(axis=0) + 0.5) * CELL_M
            extent = (component.max(axis=0) - component.min(axis=0) + 1) * CELL_M
            legs.append({"u_m": _r(centre[0]), "v_m": _r(centre[1]), "thickness_m": _r(float(min(extent))),
                         "length_m": _r(float(max(extent)))})
        legs.sort(key=lambda leg: (leg["u_m"], leg["v_m"]))
        if 1 <= len(legs) <= 8 and out["free_below_share"] >= 0.4:
            out["legs"] = legs
            out["leg_count"] = len(legs)
            out["leg_thickness_m"] = _r(float(np.median([leg["thickness_m"] for leg in legs])))
        else:
            out["leg_count"] = 0
    # seat: widest band at sitting height (chairs / sofas); back: what rises above it on one side
    sit = [i for i, a in enumerate(edges[:-1]) if 0.25 <= a <= 0.65]
    if sit and kind in ("chair", "armchair", "sofa", "stool", "seating", ""):
        best = max(sit, key=lambda i: areas_arr[i])
        if areas_arr[best] >= 0.4:
            out["seat_height_m"] = _r(edges[best + 1])
            above = pts[pts[:, 2] > edges[best + 1] + 0.05]
            if len(above) >= 20:
                out["back_height_m"] = _r(float(np.percentile(above[:, 2], 99)))
                du, dv = np.ptp(above[:, 0]), np.ptp(above[:, 1])
                axis = 1 if du > dv else 0
                side = float(np.median(above[:, axis]))
                out["back_side"] = ("back" if side > 0 else "front") if axis == 1 else ("right" if side > 0 else "left")
                out["back_thickness_m"] = _r(float(min(du, dv)))
    # bands of similar footprint area -> part boxes (shelf boards, plinth, top)
    bands: list[dict[str, Any]] = []
    start = 0
    for i in range(1, len(areas_arr) + 1):
        if i == len(areas_arr) or abs(areas_arr[i] - areas_arr[start]) > 0.25:
            sel = pts[(pts[:, 2] >= edges[start]) & (pts[:, 2] < edges[i])]
            if len(sel) >= 10:
                lo, hi = np.percentile(sel[:, :2], 2, axis=0), np.percentile(sel[:, :2], 98, axis=0)
                bands.append({"z_m": [_r(edges[start]), _r(edges[i])], "area_share": _r(float(areas_arr[start:i].mean()), 2),
                              "u_m": [_r(lo[0]), _r(hi[0])], "v_m": [_r(lo[1]), _r(hi[1])]})
            start = i
    out["bands"] = bands[:24]
    boards = [band["z_m"][0] for band in bands if band["area_share"] >= 0.6 and band["z_m"][1] - band["z_m"][0] <= 0.06]
    if boards:
        out["board_heights_m"] = boards[:20]
    return out
