# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Windows and doors from the facade orthophotos (``facade_ortho.windows``).

Input: the rectified facade images of :mod:`samcloud.buildings.facade_ortho` (2 cm/px, privacy-blurred, one blended
image per facade).  Two detectors give opening rectangles in the facade frame (u along the wall, z height):

* **SAM3** (GPU): the existing :class:`samcloud.engine.sam_labeler.SemanticLabeler` with the prompts "window", "door",
  "garage door" on the facade ortho; the label raster becomes rectangles with
  :func:`samcloud.buildings.facade_photos.label_regions`.  It switches itself off without a usable GPU
  (:func:`samcloud.core.gpu_memory.gpu_usable`) and the CPU detector takes over.
* **classic** (CPU): glass is darker than the wall around it in daylight photos.  The lightness is compared with its
  local background (normalised Gaussian over ``background_m``), the dark regions are cleaned morphologically and every
  compact, rectangular region of plausible size becomes a candidate.  Each edge is moved to the strongest image edge
  nearby (``edge_snap_m``), and candidates that are weak and have no repeated partner (same size in a row or column)
  are dropped: windows repeat.

Both outputs are **regularised** (:func:`regularize_openings`): sizes that differ less than ``size_tolerance_m`` snap
to one size, sills / lintels of a row and the edges of a column are aligned, and a door stands on the ground of the
facade.  :func:`regularity` measures how regular a set is (rows and columns consistent); the same measure is the quality
check ``outdoor.facade_window_regularity``.

:func:`combine_with_photo` hands the rectangles to the existing opening build
(:func:`samcloud.buildings.openings.detect_building_openings`, parameter ``photo``): where the SAM photo detector already
labelled a facade, its result stays and the ortho only adds openings it did not see (or replaces it when the ortho
came from SAM too and is more regular); facades without photo labels take the ortho openings.  The existing merge then
still demands point evidence for an opening without a point-grid candidate, so no window lands on a blank wall.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

DEFAULT_WINDOWS: dict[str, Any] = {
    "enabled": True,
    "sam": True,                 # SAM3 on the facade ortho when a GPU is usable
    "prompts": {"window": ["window"], "door": ["door"], "garage door": ["garage door"]},
    "conf": 0.4,
    "min_gpu_gb": 6.0,
    "cpu_fallback": True,        # classic detector without GPU
    "background_m": 2.0,         # local wall lightness: a percentile of the lightness in this square ...
    "background_percentile": 50.0,  # ... (the local median: wall, glass and panels mixed)
    "min_contrast": 12.0,        # glass: (wall L* - L*) + chroma_weight * (wall chroma - chroma) above this
    "chroma_weight": 0.7,        # weight of the "greyer than the wall" cue
    "open_m": 0.04,              # morphological clean-up of the glass mask
    "close_m": 0.04,             # horizontal gaps up to this wide are closed; mullions / piers between window units stay
    "close_vertical_m": 0.14,    # vertical gaps (transoms between upper and lower sash) up to this high are closed
    "max_hole_m2": 0.05,         # holes in a glass region up to this area are filled (bar crossings, reflections)
    "min_width_m": 0.35,
    "min_height_m": 0.45,
    "max_width_m": 6.0,
    "max_height_m": 4.0,
    "min_fill": 0.6,             # glass share of the candidate's rectangle
    "band_min_m": 2.5,           # a wider glass region is a window band: split at its repeated mullions / piers ...
    "min_period_m": 0.5,         # ... whose spacing (autocorrelation of the vertical edges) lies in this range ...
    "max_period_m": 3.0,
    "min_periodicity": 0.25,     # ... with at least this normalised autocorrelation
    "max_invalid_border": 0.25,  # share of the rectangle border outside the seen facade (sky, holes) -> no candidate
    "edge_snap_m": 0.06,         # each edge moves to the strongest image edge this close
    "strong_contrast": 1.6,      # a candidate this many thresholds dark is kept alone; weaker ones need a repeated partner
    "row_tolerance_m": 0.15,     # sills / lintels closer than this are one row
    "column_tolerance_m": 0.15,  # left / right edges closer than this (over several rows) are one column
    "size_tolerance_m": 0.12,    # widths / heights closer than this are one size
    "door_min_height_m": 1.8,    # a candidate this high ...
    "door_ground_m": 0.35,       # ... starting this close to the ground is a door
    "consistent_m": 0.03,        # regularity: a row / column is consistent when its edges agree to this
    "replace": "more_regular",   # SAM ortho result replaces the photo result when more regular; "never" = only add
    # Architectural window rules (window_rules), for every facade and source
    "rule_min_m": 0.2,           # smaller than 0.2 m x 0.2 m is no window (dropped)
    "rule_max_width_m": 6.0,     # wider is no single window unless a curtain wall with evidence ("curtain": true)
    "storey_margin_m": 0.3,      # a window may be at most storey height minus this high (else it spans storeys: split)
    "stack_gap_m": 0.15,         # sashes of one bay stacked with at most this gap (and >= 80 % overlap) are one window
    "min_spacing_m": 0.05,       # neighbouring windows keep at least this gap (band mullions of a drone test project are 7-9 cm)
    "single_size_share": 0.4,    # a window alone in its row and column, its size this far off the facade's typical size,
    "single_min_views": 3,       # ... and seen in fewer photos than this (no strong evidence) is dropped
    "trust_regularity": 0.9,     # SAM3 ortho rectangles of a facade at least this regular are evidence enough
}


def window_settings(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """``facade_ortho.windows`` completed with defaults."""
    result = {key: (dict(item) if isinstance(item, dict) else item) for key, item in DEFAULT_WINDOWS.items()}
    for key, item in (value or {}).items():
        if key not in result:
            continue
        default = DEFAULT_WINDOWS[key]
        if isinstance(default, bool):
            result[key] = bool(item)
        elif isinstance(default, int):
            result[key] = int(item)
        elif isinstance(default, float):
            result[key] = float(item)
        elif isinstance(default, dict):
            result[key] = {str(k): list(v) if isinstance(v, (list, tuple)) else [str(v)] for k, v in dict(item).items()}
        else:
            result[key] = item
    return result


# ----------------------------------------------------------------------------------------------- classic detector
def _odd(value: float) -> int:
    return max(1, int(round(value)) | 1)


def _wall_lightness(lightness: np.ndarray, valid: np.ndarray, cell: float, window_m: float, percentile: float) -> np.ndarray:
    """Local wall lightness: the ``percentile`` of the lightness in a ``window_m`` square around every pixel (computed on a
    coarse raster; unseen pixels take their nearest seen neighbour first, so the sky / holes do not count)."""
    import cv2
    import scipy.ndimage as ndi

    step = max(1, int(round(0.08 / cell)))  # ~8 cm working raster
    small = lightness[::step, ::step]
    seen = valid[::step, ::step]
    if not seen.any():
        return np.full(lightness.shape, float(np.median(lightness)), dtype=np.float32)
    if not seen.all():
        nearest = ndi.distance_transform_edt(~seen, return_distances=False, return_indices=True)
        small = small[tuple(nearest)]
    size = max(3, int(round(window_m / (cell * step))) | 1)
    filtered = ndi.percentile_filter(small, percentile, size=size, mode="nearest")
    return cv2.resize(filtered.astype(np.float32), (lightness.shape[1], lightness.shape[0]), interpolation=cv2.INTER_LINEAR)


def split_band(gx: np.ndarray, cell: float, settings: Mapping[str, Any] | None = None, *, offset: int = 0) -> list[tuple[int, int]]:
    """Column ranges (``offset`` added) of the window units of a window band: the band is cut at its mullions / piers,
    found as the repeated vertical edges (the period of the autocorrelation of the column edge profile, cuts on the
    comb of that period with the strongest edges); without a clear period at the outstanding edges only."""
    import scipy.ndimage as ndi
    from scipy.signal import find_peaks

    cfg = window_settings(settings)
    profile = ndi.gaussian_filter1d(np.asarray(gx, dtype=float).mean(axis=0), max(0.03 / cell, 0.5))
    n = len(profile)
    min_piece = max(int(round(float(cfg["min_width_m"]) / cell)), 2)
    if n < 2 * min_piece:
        return [(offset, offset + n)]
    centred = profile - profile.mean()
    energy = float(centred @ centred)
    cuts: list[int] = []
    lo, hi = int(round(float(cfg["min_period_m"]) / cell)), int(min(round(float(cfg["max_period_m"]) / cell), n // 2))
    period = None
    if energy > 1e-9 and hi > lo:
        auto = np.correlate(centred, centred, mode="full")[n - 1:] / energy
        k = lo + int(np.argmax(auto[lo:hi]))
        if float(auto[k]) >= float(cfg["min_periodicity"]):
            period = k
    if period is not None:
        phase = max(range(period), key=lambda p: float(profile[p::period].mean()))
        radius = max(period // 6, 1)
        for centre in range(phase, n, period):
            a, b = max(0, centre - radius), min(n, centre + radius + 1)
            cuts.append(a + int(np.argmax(profile[a:b])))
    else:
        peaks, _ = find_peaks(profile, height=float(profile.mean() + 2.0 * profile.std()), distance=min_piece)
        cuts = [int(p) for p in peaks]
    bounds = [0] + sorted(c for c in cuts if min_piece <= c <= n - min_piece) + [n]
    pieces = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= min_piece]
    return [(offset + a, offset + b) for a, b in pieces] or [(offset, offset + n)]


def _snap_edge(profile: np.ndarray, position: int, radius: int) -> int:
    """Index of the strongest value of ``profile`` within ``radius`` of ``position`` (the position when flat)."""
    lo, hi = max(0, position - radius), min(len(profile), position + radius + 1)
    if hi <= lo:
        return position
    window = profile[lo:hi]
    if float(window.max()) <= 1e-6:
        return position
    return lo + int(np.argmax(window))


def classic_openings(rgb: np.ndarray, valid: np.ndarray, cell: float, z_max: float, settings: Mapping[str, Any] | None = None, *,
                     ground: Callable[[float], float] | None = None, debug: bool = False):
    """Window / door rectangles ``{"kind", "u0", "u1", "z0", "z1", "fill", "contrast", "source"}`` of one facade ortho
    (rows top-down, ``cell`` m per pixel, row 0 at ``z_max``); ``ground(u)`` gives the ground height for doors."""
    import cv2
    import scipy.ndimage as ndi

    cfg = window_settings(settings)
    rgb = np.asarray(rgb)
    valid = np.asarray(valid, dtype=bool)
    height, width = valid.shape
    empty: list[dict] = []
    if valid.sum() < 100:
        return (empty, {"mask": np.zeros_like(valid)}) if debug else empty
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[..., 0] * (100.0 / 255.0)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    weight = valid.astype(np.float32)
    window_m, percentile = float(cfg["background_m"]), float(cfg["background_percentile"])
    # glass is darker than the wall and (on a coloured wall) greyer: both differences to the local wall add up;
    # a white panel (brighter, grey) cancels out, a grey glass on a white wall counts by its darkness alone
    contrast = (_wall_lightness(lightness, valid, cell, window_m, percentile) - lightness) \
        + float(cfg["chroma_weight"]) * (_wall_lightness(chroma, valid, cell, window_m, percentile) - chroma)
    contrast = np.where(valid, contrast, 0.0)
    threshold = float(cfg["min_contrast"])
    mask = (contrast > threshold) & valid
    open_px = _odd(float(cfg["open_m"]) / cell)
    close_h, close_v = _odd(float(cfg["close_m"]) / cell), _odd(float(cfg["close_vertical_m"]) / cell)
    if open_px > 1:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8)).astype(bool)
    if close_h > 1 or close_v > 1:  # transoms (horizontal bars) are bridged, mullions / piers between window units stay
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close_v, close_h), np.uint8)).astype(bool)
    holes = ndi.binary_fill_holes(mask) & ~mask  # only small holes (glazing-bar crossings, reflections) are filled
    hole_labels, _n = ndi.label(holes)
    if _n:
        sizes = np.bincount(hole_labels.ravel())
        small = sizes <= float(cfg["max_hole_m2"]) / (cell * cell)
        small[0] = False
        mask = mask | small[hole_labels]
    gx = np.abs(cv2.Sobel(lightness, cv2.CV_32F, 1, 0, ksize=3)) * weight
    gz = np.abs(cv2.Sobel(lightness, cv2.CV_32F, 0, 1, ksize=3)) * weight
    labels, _count = ndi.label(mask)
    snap = max(int(round(float(cfg["edge_snap_m"]) / cell)), 0)
    boxes: list[tuple[int, int, int, int, float]] = []
    for index, region in enumerate(ndi.find_objects(labels), start=1):
        if region is None:
            continue
        rows, cols = region
        r0, r1, c0, c1 = rows.start, rows.stop, cols.start, cols.stop
        h_m = (r1 - r0) * cell
        if not float(cfg["min_height_m"]) <= h_m <= float(cfg["max_height_m"]):
            continue
        sub = labels[region] == index
        fill = float(sub.mean())
        if fill < float(cfg["min_fill"]):
            continue
        if (c1 - c0) * cell > float(cfg["band_min_m"]):  # a window band: split at its repeated mullions / piers
            boxes.extend((r0, r1, a, b, fill) for a, b in split_band(gx[r0:r1, c0:c1], cell, cfg, offset=c0))
        else:
            boxes.append((r0, r1, c0, c1, fill))
    result: list[dict] = []
    for r0, r1, c0, c1, fill in boxes:
        w_m = (c1 - c0) * cell
        if not float(cfg["min_width_m"]) <= w_m <= float(cfg["max_width_m"]):
            continue
        border = np.concatenate((valid[r0, c0:c1], valid[r1 - 1, c0:c1], valid[r0:r1, c0], valid[r0:r1, c1 - 1]))
        if float((~border).mean()) > float(cfg["max_invalid_border"]):
            continue
        if snap:
            band = slice(r0 + (r1 - r0) // 4, r1 - (r1 - r0) // 4 or r1)
            col_profile = gx[band].sum(axis=0)
            columns = slice(c0 + (c1 - c0) // 4, c1 - (c1 - c0) // 4 or c1)
            row_profile = gz[:, columns].sum(axis=1)
            c0, c1 = _snap_edge(col_profile, c0, snap), _snap_edge(col_profile, c1 - 1, snap) + 1
            r0, r1 = _snap_edge(row_profile, r0, snap), _snap_edge(row_profile, r1 - 1, snap) + 1
            if c1 - c0 < 2 or r1 - r0 < 2:
                continue
        strength = float(np.mean(contrast[r0:r1, c0:c1])) / threshold
        item = {"kind": "window", "u0": c0 * cell, "u1": c1 * cell, "z0": z_max - r1 * cell, "z1": z_max - r0 * cell,
                "fill": round(fill, 3), "contrast": round(strength, 3), "source": "ortho_classic"}
        if ground is not None:
            base = float(ground(0.5 * (item["u0"] + item["u1"])))
            if item["z0"] - base <= float(cfg["door_ground_m"]) and item["z1"] - base >= float(cfg["door_min_height_m"]):
                item["kind"] = "door"
        result.append(item)
    result = _keep_repeated(result, cfg)
    if debug:
        return result, {"mask": mask, "contrast": contrast, "threshold": threshold}
    return result


def _similar(a: Mapping[str, float], b: Mapping[str, float], tolerance: float) -> bool:
    return abs((a["u1"] - a["u0"]) - (b["u1"] - b["u0"])) <= tolerance and abs((a["z1"] - a["z0"]) - (b["z1"] - b["z0"])) <= tolerance


def _keep_repeated(items: list[dict], cfg: Mapping[str, Any]) -> list[dict]:
    """Strong candidates stay; weak ones need a partner of the same size in the same row or column (windows repeat)."""
    size_tol, row_tol, col_tol = float(cfg["size_tolerance_m"]), float(cfg["row_tolerance_m"]), float(cfg["column_tolerance_m"])
    kept = []
    for index, item in enumerate(items):
        if item.get("contrast", 0.0) >= float(cfg["strong_contrast"]) or item["kind"] == "door":
            kept.append(item)
            continue
        for other_index, other in enumerate(items):
            if other_index == index or not _similar(item, other, size_tol):
                continue
            same_row = abs(item["z0"] - other["z0"]) <= row_tol
            same_column = abs(item["u0"] - other["u0"]) <= col_tol
            if same_row or same_column:
                kept.append(item)
                break
    return kept


# ------------------------------------------------------------------------------------------------- regularisation
def _clusters(values: list[float], tolerance: float) -> list[list[int]]:
    """Index groups of ``values`` whose sorted neighbours are closer than ``tolerance`` (chain clustering)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    groups: list[list[int]] = []
    for index in order:
        if groups and values[index] - values[groups[-1][-1]] <= tolerance and values[index] - values[groups[-1][0]] <= 2.0 * tolerance:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def _rows(items: list[dict], tolerance: float) -> list[list[int]]:
    """Rows: openings whose sills AND lintels are within ``tolerance`` (one storey of windows)."""
    groups = _clusters([0.5 * (item["z0"] + item["z1"]) for item in items], tolerance)
    result = []
    for group in groups:  # split a centre cluster whose members differ in sill or lintel by more than the tolerance
        for sub in _clusters([items[i]["z0"] for i in group], tolerance):
            members = [group[i] for i in sub]
            for sub2 in _clusters([items[i]["z1"] for i in members], tolerance):
                result.append([members[i] for i in sub2])
    return result


def _columns(items: list[dict], tolerance: float) -> list[list[int]]:
    """Columns: openings in different rows whose left AND right edges are within ``tolerance``."""
    result = []
    for group in _clusters([0.5 * (item["u0"] + item["u1"]) for item in items], tolerance):
        for sub in _clusters([items[i]["u0"] for i in group], tolerance):
            members = [group[i] for i in sub]
            for sub2 in _clusters([items[i]["u1"] for i in members], tolerance):
                result.append([members[i] for i in sub2])
    return result


def regularize_openings(items: list[dict], settings: Mapping[str, Any] | None = None, *,
                        ground: Callable[[float], float] | None = None) -> list[dict]:
    """Rectangles snapped to repeated sizes, rows (same sill and lintel) and columns (same left / right edges); doors stand
    on ``ground(u)``.  Returns new dicts (the input is not changed); overlapping results keep the larger opening."""
    cfg = window_settings(settings)
    out = [dict(item) for item in items]
    windows = [item for item in out if item.get("kind") != "door"]
    size_tol = float(cfg["size_tolerance_m"])
    # 1. repeated sizes: widths and heights of windows within the tolerance take their median (centre kept)
    for key0, key1 in (("u0", "u1"), ("z0", "z1")):
        sizes = [item[key1] - item[key0] for item in windows]
        for group in _clusters(sizes, size_tol):
            if len(group) < 2:
                continue
            size = float(np.median([sizes[i] for i in group]))
            for i in group:
                centre = 0.5 * (windows[i][key0] + windows[i][key1])
                windows[i][key0], windows[i][key1] = centre - size / 2.0, centre + size / 2.0
    # 2. rows: sills and lintels of one storey take their medians
    for group in _rows(windows, float(cfg["row_tolerance_m"])):
        if len(group) < 2:
            continue
        z0 = float(np.median([windows[i]["z0"] for i in group]))
        z1 = float(np.median([windows[i]["z1"] for i in group]))
        for i in group:
            windows[i]["z0"], windows[i]["z1"] = z0, z1
    # 3. columns: left / right edges of stacked openings (different rows) take their medians
    for group in _columns(windows, float(cfg["column_tolerance_m"])):
        if len(group) < 2 or len({round(windows[i]["z0"], 2) for i in group}) < 2:
            continue
        u0 = float(np.median([windows[i]["u0"] for i in group]))
        u1 = float(np.median([windows[i]["u1"] for i in group]))
        for i in group:
            windows[i]["u0"], windows[i]["u1"] = u0, u1
    # 4. doors stand on the ground; their heads join a window row lintel when close
    heads = sorted({round(item["z1"], 4) for item in windows})
    for item in out:
        if item.get("kind") != "door":
            continue
        if ground is not None:
            item["z0"] = float(ground(0.5 * (item["u0"] + item["u1"])))
        near = [h for h in heads if abs(h - item["z1"]) <= float(cfg["row_tolerance_m"])]
        if near:
            item["z1"] = min(near, key=lambda h: abs(h - item["z1"]))
    # 5. no overlaps: the larger opening wins
    kept: list[dict] = []
    for item in sorted(out, key=lambda r: (r["u1"] - r["u0"]) * (r["z1"] - r["z0"]), reverse=True):
        if item["u1"] - item["u0"] <= 0 or item["z1"] - item["z0"] <= 0:
            continue
        if any(min(item["u1"], k["u1"]) - max(item["u0"], k["u0"]) > 1e-6 and min(item["z1"], k["z1"]) - max(item["z0"], k["z0"]) > 1e-6 for k in kept):
            continue
        kept.append(item)
    return sorted(kept, key=lambda r: (r["u0"], r["z0"]))


def regularity(items: list[dict], settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """How regular the windows of one facade are: rows (``row_tolerance_m`` groups) whose sills and lintels agree to
    ``consistent_m`` and columns (over several rows) whose edges agree.  ``score`` = consistent groups / groups (1.0
    without any group of two)."""
    cfg = window_settings(settings)
    windows = [item for item in items if item.get("kind") != "door"]
    tol, ok_m = float(cfg["row_tolerance_m"]), float(cfg["consistent_m"])
    # the groups of the regulariser (:func:`_rows` / :func:`_columns`): one storey = sills AND lintels within the tolerance
    # (a window band and a high strip window beside it are two rows), one column = left AND right edges within it
    rows = [g for g in _rows(windows, tol) if len(g) >= 2]
    rows_ok = sum(1 for g in rows if np.ptp([windows[i]["z0"] for i in g]) <= ok_m and np.ptp([windows[i]["z1"] for i in g]) <= ok_m)
    columns = [g for g in _columns(windows, float(cfg["column_tolerance_m"]))
               if len(g) >= 2 and len({round(windows[i]["z0"], 1) for i in g}) >= 2]
    columns_ok = sum(1 for g in columns if np.ptp([windows[i]["u0"] for i in g]) <= ok_m and np.ptp([windows[i]["u1"] for i in g]) <= ok_m)
    groups = len(rows) + len(columns)
    return {"windows": len(windows), "rows": len(rows), "rows_ok": int(rows_ok), "columns": len(columns), "columns_ok": int(columns_ok),
            "score": round((rows_ok + columns_ok) / groups, 4) if groups else 1.0}


def storey_levels(items: list[dict], settings: Mapping[str, Any] | None = None) -> tuple[list[float], float | None]:
    """The storey levels of a facade from its windows: the sill heights of the rows (>= 2 windows each, sill AND
    lintel within the row tolerance) and the storey height (median step between them, 2.4-6 m), else ``([], None)``."""
    cfg = window_settings(settings)
    windows = [item for item in items if item.get("kind") != "door"]
    rows = [g for g in _rows(windows, float(cfg["row_tolerance_m"])) if len(g) >= 2]
    sills = sorted(float(np.median([windows[i]["z0"] for i in g])) for g in rows)
    levels: list[float] = []
    for sill in sills:  # rows of one storey (a band beside a strip window) are one level
        if not levels or sill - levels[-1] > 1.5:
            levels.append(sill)
    steps = [b - a for a, b in zip(levels, levels[1:]) if 2.4 <= b - a <= 6.0]
    return levels, (float(np.median(steps)) if steps else None)


def space_windows(items: list[dict], spacing: float) -> int:
    """Last step (rule 6) on all openings of a facade plane: every window keeps at least ``spacing`` to its nearest
    right-hand neighbour of the same row (z ranges overlap; rows interleaved with other rows in u included), both shrink
    by half the missing gap; an overlap is first cut at its middle.  Doors are left alone.  Changes ``items`` in place;
    returns the number of pairs moved."""
    windows = sorted((w for w in items if w.get("kind") != "door"), key=lambda r: r["u0"])
    moved = 0
    for i, a in enumerate(windows):
        right = [b for b in windows[i + 1:] if min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]) > 0 and b["u1"] > a["u1"]]
        if not right:
            continue
        b = min(right, key=lambda w: w["u0"])
        gap = b["u0"] - a["u1"]
        if gap >= spacing - 1e-9:
            continue
        middle = (a["u1"] + b["u0"]) / 2.0
        a["u1"], b["u0"] = middle - spacing / 2.0, middle + spacing / 2.0
        moved += 1
    return moved


def window_rules(items: list[dict], settings: Mapping[str, Any] | None = None, *, ground: Callable[[float], float] | None = None
                 ) -> tuple[list[dict], dict[str, int]]:
    """Architectural window rules of one facade (any source; doors only take part in the overlap rule):

    1. size: below ``rule_min_m`` x ``rule_min_m`` dropped; wider than ``rule_max_width_m`` dropped unless ``curtain``;
    2. storeys (:func:`storey_levels`): a window higher than the storey height minus ``storey_margin_m`` (without
       ``curtain``) is split at the storey levels inside it -- one window per storey, never one over several storeys;
    3. sashes of one bay stacked with a gap <= ``stack_gap_m`` (>= 80 % overlap in u) inside one storey are one window;
    4. bands wider than ``band_min_m`` are split into n windows when their width is n x the typical window width;
    5. rows / columns / sizes snapped (:func:`regularize_openings`), no overlap (the larger wins);
    6. at least ``min_spacing_m`` between neighbours of one row (both shrink);
    7. a window alone in its row and column whose size is ``single_size_share`` off the typical size and seen in fewer
       than ``single_min_views`` photos is dropped (a pattern gap is filled only where an image shows a window).
    Returns ``(rectangles, counts)``."""
    cfg = window_settings(settings)
    counts = {"too_small": 0, "too_wide": 0, "split_storeys": 0, "merged_sashes": 0, "split_bands": 0, "single": 0, "spaced": 0}
    smallest, margin = float(cfg["rule_min_m"]), float(cfg["storey_margin_m"])
    out = []
    for item in (dict(x) for x in items):
        width, height = item["u1"] - item["u0"], item["z1"] - item["z0"]
        if width < smallest or height < smallest:
            counts["too_small"] += 1
            continue
        if item.get("kind") != "door" and width > float(cfg["rule_max_width_m"]) and not item.get("curtain"):
            counts["too_wide"] += 1
            continue
        out.append(item)
    levels, storey = storey_levels(out, cfg)
    if storey is not None:
        typical = float(np.median([w["z1"] - w["z0"] for w in out if w.get("kind") != "door" and w["z1"] - w["z0"] <= storey - margin] or [storey - margin]))
        pieces = []
        for item in out:
            inner = [level for level in levels if item["z0"] + margin < level < item["z1"] - margin]
            if item.get("kind") == "door" or item.get("curtain") or item["z1"] - item["z0"] <= storey - margin or not inner:
                pieces.append(item)
                continue
            counts["split_storeys"] += 1
            bottoms = [item["z0"]] + inner
            tops = [min(level - margin, bottom + typical) for bottom, level in zip(bottoms, inner)] + [min(item["z1"], bottoms[-1] + typical)]
            pieces.extend({**item, "z0": float(b), "z1": float(t), "split": "storey"} for b, t in zip(bottoms, tops) if t - b >= smallest)
        out = pieces
    merged = True
    while merged:  # stacked sashes of one bay inside one storey
        merged = False
        out.sort(key=lambda r: (r["u0"], r["z0"]))
        for a in out:
            for b in out:
                if a is b or a.get("kind") == "door" or b.get("kind") == "door" or not 0.0 <= b["z0"] - a["z1"] <= float(cfg["stack_gap_m"]):
                    continue
                overlap = min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])
                if overlap < 0.8 * min(a["u1"] - a["u0"], b["u1"] - b["u0"]):
                    continue
                if (storey is not None and b["z1"] - a["z0"] > storey - margin) or any(a["z1"] - 0.05 <= level <= b["z0"] + 0.05 for level in levels):
                    continue  # the gap is a floor slab / the stack would span a storey
                a.update(u0=min(a["u0"], b["u0"]), u1=max(a["u1"], b["u1"]), z1=b["z1"])
                out.remove(b)
                counts["merged_sashes"] += 1
                merged = True
                break
            if merged:
                break
    normal = [w["u1"] - w["u0"] for w in out if w.get("kind") != "door" and w["u1"] - w["u0"] <= float(cfg["band_min_m"])]
    if len(normal) >= 3:
        unit = float(np.median(normal))
        pieces = []
        for item in out:
            width = item["u1"] - item["u0"]
            n = int(round(width / unit)) if unit > 0 else 1
            if item.get("kind") != "door" and width > float(cfg["band_min_m"]) and n >= 2 and abs(width / unit - n) <= 0.25:
                counts["split_bands"] += 1
                step = width / n
                pieces.extend({**item, "u0": item["u0"] + k * step, "u1": item["u0"] + (k + 1) * step, "split": "band"} for k in range(n))
            else:
                pieces.append(item)
        out = pieces
    out = regularize_openings(out, cfg, ground=ground)
    counts["spaced"] = space_windows(out, float(cfg["min_spacing_m"]))
    windows = [w for w in out if w.get("kind") != "door"]
    if len(windows) >= 4:
        width0 = float(np.median([w["u1"] - w["u0"] for w in windows]))
        height0 = float(np.median([w["z1"] - w["z0"] for w in windows]))
        rows = {i for g in _rows(windows, float(cfg["row_tolerance_m"])) if len(g) >= 2 for i in g}
        columns = {i for g in _columns(windows, float(cfg["column_tolerance_m"])) if len(g) >= 2 for i in g}
        share = float(cfg["single_size_share"])
        drop = set()
        for i, w in enumerate(windows):
            off = max(abs((w["u1"] - w["u0"]) / width0 - 1.0), abs((w["z1"] - w["z0"]) / height0 - 1.0))
            if i not in rows and i not in columns and off > share and int(w.get("photo_views", 0)) < int(cfg["single_min_views"]):
                drop.add(id(w))
        counts["single"] = len(drop)
        out = [w for w in out if id(w) not in drop]
    return sorted(out, key=lambda r: (r["u0"], r["z0"])), counts


# ---------------------------------------------------------------------------------------------------- the detector
def facade_ground(surface) -> Callable[[float], float]:
    """Ground height of a facade surface at u: the lowest point of the facade polygon on the vertical through u."""
    from shapely.geometry import LineString

    polygon = surface.polygon
    z_lo, z_hi = float(surface.z_min) - 1.0, float(surface.z_max) + 1.0

    def ground(u: float) -> float:
        cut = polygon.intersection(LineString([(float(u), z_lo), (float(u), z_hi)]))
        if cut.is_empty:
            return float(surface.z_min)
        return float(cut.bounds[1])

    return ground


class FacadeOrthoWindows:
    """Windows / doors on the facade orthos of a run; SAM3 loaded once (GPU), classic CPU detector otherwise."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, labeler_factory: Callable[[], Any] | None = None):
        self.settings = window_settings(config)
        self._labeler_factory = labeler_factory
        self._labeler = None
        self.report: dict[str, Any] = {"facades": 0, "sam": 0, "classic": 0, "openings": 0, "regularity": [], "gpu": None}

    def _labeler_or_none(self):
        if self._labeler is not None or not self.settings["sam"]:
            return self._labeler
        if self.report.get("gpu") is not None:  # tried before
            return None
        try:
            if self._labeler_factory is not None:
                self._labeler = self._labeler_factory()
                self.report["gpu"] = "shared / injected labeler" if self._labeler is not None \
                    else "SAM3 off: shared labeler unavailable (classic CPU detector)"
                return self._labeler
            from samcloud.core.gpu_memory import gpu_usable

            usable, reason = gpu_usable(float(self.settings["min_gpu_gb"]))
            if not usable:
                self.report["gpu"] = f"SAM3 off: {reason} (classic CPU detector)"
                return None
            from samcloud.buildings.facade_photos import CLASS_NAMES
            from samcloud.engine.sam_labeler import SemanticLabeler

            prompts = self.settings["prompts"]
            self._labeler = SemanticLabeler(list(CLASS_NAMES), prompts=[prompts.get(name, [name]) for name in CLASS_NAMES],
                                            conf=float(self.settings["conf"]))
            self.report["gpu"] = "SAM3 loaded"
        except Exception as exc:  # noqa: BLE001 - no SAM: the classic detector works alone
            self.report["gpu"] = f"SAM3 unavailable: {type(exc).__name__}: {exc}"
            self._labeler = None
        return self._labeler

    def detect_one(self, ortho) -> tuple[list[dict], str]:
        """Regularised rectangles of one :class:`~samcloud.buildings.facade_ortho.FacadeOrtho` and their source."""
        cfg = self.settings
        surface = getattr(ortho, "surface", None)
        ground = facade_ground(surface) if surface is not None else (lambda _u, _z=float(ortho.z_min): _z)
        rects: list[dict] = []
        source = "none"
        labeler = self._labeler_or_none()
        if labeler is not None:
            try:
                from samcloud.buildings.facade_photos import label_regions, photo_settings

                labels, _scores = labeler.label_image_scores(np.ascontiguousarray(ortho.rgb))
                labels = np.where(ortho.valid, np.asarray(labels), 0).astype(np.uint8)
                grid = {"cell": ortho.cell, "z_max": ortho.z_max}
                region_cfg = photo_settings({"min_width_m": cfg["min_width_m"], "min_height_m": cfg["min_height_m"], "min_fill": cfg["min_fill"]})
                rects = [{**r, "source": "ortho_sam"} for r in label_regions(labels, grid, region_cfg, np.asarray(ortho.views, dtype=np.int32))]
                source = "sam"
                self.report["sam"] += 1
            except Exception as exc:  # noqa: BLE001 - one failing facade falls back to the classic detector
                LOGGER.info("facade ortho windows: SAM3 failed on %s: %s", getattr(ortho, "name", "?"), exc)
                rects = []
        if source == "none" and cfg["cpu_fallback"]:
            rects = classic_openings(ortho.rgb, ortho.valid, ortho.cell, ortho.z_max, cfg, ground=ground)
            source = "classic"
            self.report["classic"] += 1
        if not rects:
            return [], source
        rects, rule_counts = window_rules(rects, cfg, ground=ground)  # Architectural rules (includes the regulariser)
        for key, value in rule_counts.items():
            self.report.setdefault("rules", {})[key] = self.report.setdefault("rules", {}).get(key, 0) + value
        for rect in rects:  # how many photos saw the opening (the evidence rule of the photo merge)
            c0, r1 = ortho.facade_to_pixel(rect["u0"], rect["z0"])
            c1, r0 = ortho.facade_to_pixel(rect["u1"], rect["z1"])
            block = np.asarray(ortho.views)[max(int(r0), 0):max(int(math.ceil(r1)), 1), max(int(c0), 0):max(int(math.ceil(c1)), 1)]
            rect["photo_views"] = int(np.median(block)) if block.size else 0
        return rects, source

    def detect(self, orthos: Mapping[int, Any]) -> dict[int, dict[str, Any]]:
        """Per facade index ``{"rects", "source", "regularity"}`` (the ``photo`` structure of the opening build)."""
        result: dict[int, dict[str, Any]] = {}
        for index, ortho in orthos.items():
            self.report["facades"] += 1
            try:
                rects, source = self.detect_one(ortho)
            except Exception as exc:  # noqa: BLE001 - one facade must not stop the building
                LOGGER.warning("facade ortho windows failed on %s: %s", getattr(ortho, "name", index), exc)
                continue
            if not rects:
                continue
            reg = regularity(rects, self.settings)
            if source == "sam" and reg["score"] >= float(self.settings["trust_regularity"]) and len(rects) >= 2:
                # SAM3 on a regular facade ortho is evidence enough (glass gives no points; one ortho = all photos)
                for rect in rects:
                    rect["trusted"] = True
            self.report["openings"] += len(rects)
            self.report["regularity"].append(reg["score"])
            result[int(index)] = {"rects": rects, "source": source, "regularity": reg}
        return result

    def close(self) -> None:
        had = self._labeler is not None
        self._labeler = None
        if had and self._labeler_factory is None:
            try:
                from samcloud.core.gpu_memory import release_cuda_memory

                release_cuda_memory()
            except Exception:  # noqa: BLE001
                pass


def ortho_windows_for(config: Mapping[str, Any] | None, photo_detector=None) -> FacadeOrthoWindows:
    """The ortho window detector of a run. With a :class:`~samcloud.buildings.facade_photos.FacadePhotoDetector`
    using the same prompts and confidence, both share its one SAM3 model (one GPU memory check, one copy on the GPU);
    the photo detector owns it and releases the GPU in its ``close``."""
    windows = window_settings(config)
    if photo_detector is not None and all(windows[key] == photo_detector.settings.get(key) for key in ("prompts", "conf")):
        return FacadeOrthoWindows(config, labeler_factory=photo_detector._labeler_or_none)
    return FacadeOrthoWindows(config)


def _overlap_area(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return max(0.0, min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])) * max(0.0, min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]))


def combine_with_photo(photo: Mapping[int, dict] | None, ortho: Mapping[int, dict] | None, settings: Mapping[str, Any] | None = None) -> tuple[dict[int, dict], dict[str, int]]:
    """Per facade: the photo-detector result (SAM votes over several photos) and the ortho openings in one ``photo``
    structure for :func:`~samcloud.buildings.openings.detect_building_openings`.

    * facade without photo labels -> the ortho rectangles;
    * photo labels and an ortho result from SAM that is at least as regular (``replace: more_regular``) -> the ortho
      rectangles, with the photo's ``seen`` raster kept for the veto of blank wall parts;
    * otherwise the photo rectangles stay and ortho rectangles that touch none of them are added.
    """
    cfg = window_settings(settings)
    combined: dict[int, dict] = {int(k): dict(v) for k, v in (photo or {}).items()}
    counts = {"ortho_only": 0, "replaced": 0, "added": 0, "kept_photo": 0}
    for index, entry in (ortho or {}).items():
        rects = list(entry.get("rects", []))
        current = combined.get(int(index))
        if current is None or not current.get("rects"):
            combined[int(index)] = {**(current or {}), "rects": rects, "source": f"ortho_{entry.get('source', '')}"}
            counts["ortho_only"] += 1
            continue
        photo_rects = list(current.get("rects", []))
        if cfg["replace"] == "more_regular" and entry.get("source") == "sam" and \
                regularity(rects, cfg)["score"] >= regularity(photo_rects, cfg)["score"] and len(rects) >= 0.5 * len(photo_rects):
            combined[int(index)] = {**current, "rects": rects, "source": "ortho_sam"}
            counts["replaced"] += 1
            continue
        added = [r for r in rects if all(_overlap_area(r, p) <= 0.0 for p in photo_rects)]
        combined[int(index)] = {**current, "rects": photo_rects + added}
        counts["added"] += len(added)
        counts["kept_photo"] += 1
    return combined, counts


__all__ = ["DEFAULT_WINDOWS", "FacadeOrthoWindows", "classic_openings", "combine_with_photo", "facade_ground", "ortho_windows_for", "regularity",
           "regularize_openings", "storey_levels", "window_rules", "window_settings"]
