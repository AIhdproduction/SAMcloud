# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor stairs: measured flights of steps as ``StairElement`` records for the outdoor IFC / DXF chain.

A stair is only reported with evidence.  Two candidate sources feed one analysis:

* ``points``  - clusters of the point class ``stairs`` (LAS 105); the ground / pavement points around them give the
  level at the foot and on top,
* ``terrain`` - ground points whose height raster has sharp edges of stair-riser height (a stepped slope without a
  stairs class); curb stones, ramps and noise never pass the evidence gates below.  A terrain flight also needs riser
  evidence: its stepped profile must explain the points clearly better than one straight ramp (``max_step_fit_ratio``),
  so a noisy, terraced-looking grass slope gives no stair.

The analysis of one candidate: the climbing direction is the gradient of the candidate surface (refined so the
height profile has the least scatter per 2.5 cm bin), the median height profile along it is cut into plateaus
(treads) and jumps (risers).  A flight is accepted only when it has at least ``min_risers`` consecutive risers of the
same sign, every riser measures ``riser_m``, every tread between two risers ``tread_m``, the risers agree within
``riser_std_m``, the treads are flat, the stair is at least ``min_width_m`` wide and enough points support it.  A
uniform slope (ramp), one curb edge or random noise has no such sequence and gives no stair.

Public entry points: :func:`detect_stairs` (points -> :class:`StairsResult`), :func:`to_dxf_entities`,
:func:`category_counts`.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from samcloud.bim.core.model import ParamOrigin, StairElement, StairFlight, StairParams, Status
from samcloud.drone.contracts import LocalFrame, QAEntry, load_drone_config
from samcloud.outdoor_model.element_ids import tag_element

logger = logging.getLogger(__name__)

LAYER_STAIR = "S-STAIR"

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "min_risers": 3,                 # at least this many risers (an evidence gate; 2 is the lowest sensible value)
    "riser_m": [0.12, 0.20],         # allowed riser height
    "tread_m": [0.25, 0.40],         # allowed tread length (nosing to nosing)
    "riser_std_m": 0.025,            # the risers of one flight agree within this standard deviation
    "tread_std_m": 0.04,             # ... and the treads within this
    "plateau_flat_m": 0.06,          # robust height scatter on a tread (drone clouds of real stairs scatter 3-6 cm)
    "min_width_m": 0.6,
    "max_width_m": 6.0,
    "min_points": 60,                # points supporting the flight
    "stair_class": 105,              # LAS class "stairs" (config/classes.json; 108 is column)
    "context_classes": [2, 11, 71, 73, 83, 82, 105],   # ground-like classes that give the levels at the foot and on top
    "cluster_cell_m": 0.1,           # raster cell of the candidate clustering
    "cluster_close_cells": 2,        # gaps up to this many cells are bridged
    "bin_m": 0.025,                  # height profile bin along the climbing direction
    "min_bin_points": 3,
    "jump_window_bins": 4,
    "jump_detect_m": 0.06,           # median step between two windows that counts as a riser candidate
    "context_margin_m": 0.8,         # ground searched beyond the candidate (foot / top level)
    "max_length_m": 30.0,
    "max_landing_m": 4.0,            # Two flights of one stair are joined across a flat landing up to this long
    "min_slope": 0.08,               # candidates flatter than this (mean gradient) are no stairs
    "terrain": {
        "enabled": True,
        "cell_m": 0.05,
        "edge_dz_m": [0.08, 0.30],   # height difference of neighbouring cells that marks a riser edge
        "grow_m": 0.3,
        "min_edge_cells": 6,
        # riser evidence: scatter about the stepped profile / scatter about a straight ramp over the flight. Built stairs
        # stay below (synthetic 16 / 14 cm risers with 3 cm noise: 0.49 / 0.55, 16 cm with 4 cm: 0.62); the
        # terraced-looking grass slopes of a drone test site measured 0.67-1.9 (a stepped model no better than a ramp)
        "max_step_fit_ratio": 0.65,
        "max_extent_m": 25.0,
        "max_candidates": 400,
        "max_cells": 40_000_000,
    },
}

_ID_NAMESPACE = uuid.UUID("5d0e8a3c-6f1b-4f7e-9a51-2b8c1e7d4a90")
_ID_GRID_M = 0.25

DEFAULT_LABEL = {
    "de": "Treppe {count} Stg. {riser}/{tread} cm",
    "en": "Stairs {count} risers {riser}/{tread} cm",
}


@dataclass
class StairsResult:
    """Detected stairs: scene elements, rejected candidates (QA) and a small report."""

    elements: list[StairElement] = field(default_factory=list)
    qa: list[QAEntry] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- configuration


def _cfg(config: dict | None) -> dict[str, Any]:
    raw = load_drone_config() if config is None else config
    section = raw.get("stairs") if isinstance(raw, dict) and isinstance(raw.get("stairs"), dict) else (
        raw if isinstance(raw, dict) and "min_risers" in raw else {})
    out = {key: (dict(value) if isinstance(value, dict) else value) for key, value in DEFAULTS.items()}
    for key, value in (section or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        elif value is not None:
            out[key] = value
    return out


# ----------------------------------------------------------------------------- geometry helpers


def _frame_axes(angle_rad: float) -> tuple[np.ndarray, np.ndarray]:
    d = np.array([math.cos(angle_rad), math.sin(angle_rad)])
    return d, np.array([-d[1], d[0]])


def _gradient_angle(xyz: np.ndarray) -> tuple[float, float]:
    """Direction (rad) and size of the least-squares plane gradient of ``xyz``."""
    centred = xyz - xyz.mean(axis=0)
    solution, *_ = np.linalg.lstsq(centred[:, :2], centred[:, 2], rcond=None)
    return math.atan2(solution[1], solution[0]), float(np.hypot(*solution))


def _bin_scatter(s: np.ndarray, z: np.ndarray, bin_m: float) -> float:
    """Sum of squared deviations of ``z`` from the mean of its ``s`` bin (small = sharp stepped profile)."""
    idx = np.floor((s - s.min()) / bin_m).astype(np.int64)
    count = np.bincount(idx).astype(float)
    total = np.bincount(idx, weights=z)
    square = np.bincount(idx, weights=z * z)
    ok = count > 0
    return float((square[ok] - total[ok] ** 2 / count[ok]).sum())


def _refine_angle(xyz: np.ndarray, angle: float, bin_m: float) -> float:
    """The angle near ``angle`` with the least height scatter per profile bin (coarse, then fine search)."""
    best, best_score = angle, math.inf
    for sweep, step in ((20.0, 2.0), (2.0, 0.5)):
        centre = best
        for k in np.arange(-sweep, sweep + 1e-9, step):
            candidate = centre + math.radians(k)
            d, _ = _frame_axes(candidate)
            score = _bin_scatter(xyz[:, :2] @ d, xyz[:, 2], bin_m)
            if score < best_score - 1e-12:
                best, best_score = candidate, score
    return best


def _profile(s: np.ndarray, z: np.ndarray, bin_m: float, min_points: int) -> tuple[float, np.ndarray]:
    """``(s of bin 0, median height per bin)``; bins with fewer than ``min_points`` points are NaN."""
    lo = float(s.min())
    count = int((s.max() - lo) / bin_m) + 1
    idx = np.minimum(((s - lo) / bin_m).astype(np.int64), count - 1)
    order = np.argsort(idx, kind="stable")
    edges = np.searchsorted(idx[order], np.arange(count + 1))
    z_sorted = z[order]
    out = np.full(count, np.nan)
    for b in range(count):
        a, e = edges[b], edges[b + 1]
        if e - a >= min_points:
            out[b] = np.median(z_sorted[a:e])
    return lo, out


def _finite_median(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) >= 2 else math.nan


def _jump_positions(zb: np.ndarray, cfg: dict) -> list[tuple[float, int]]:
    """Riser candidates of a height profile: ``(bin position, sign)`` of every sharp step."""
    w = int(cfg["jump_window_bins"])
    detect = float(cfg["jump_detect_m"])
    d = np.zeros(len(zb))
    for i in range(1, len(zb)):
        left, right = _finite_median(zb[max(0, i - w):i]), _finite_median(zb[i:i + w])
        if math.isfinite(left) and math.isfinite(right):
            d[i] = right - left
    marked = np.flatnonzero(np.abs(d) >= detect)
    jumps: list[tuple[float, int]] = []
    start = 0
    while start < len(marked):
        stop = start
        while stop + 1 < len(marked) and marked[stop + 1] - marked[stop] <= 2 and np.sign(d[marked[stop + 1]]) == np.sign(d[marked[start]]):
            stop += 1
        block = marked[start:stop + 1]
        peak = np.abs(d[block]).max()
        top = block[np.abs(d[block]) >= 0.9 * peak]
        jumps.append((float(top.mean()), 1 if d[block[0]] > 0 else -1))
        start = stop + 1
    return jumps


def _refine_jump(s: np.ndarray, z: np.ndarray, centre: float, low: float, high: float, reach: float = 0.12) -> float:
    """Position of the riser: the step between the levels ``low`` -> ``high`` that fits the raw points best."""
    near = np.abs(s - centre) <= reach
    if near.sum() < 3:
        return centre
    sn, zn = s[near], z[near]
    candidates = centre + np.arange(-0.06, 0.06 + 1e-9, 0.005)
    model = np.where(sn[None, :] < candidates[:, None], low, high)
    cost = np.abs(zn[None, :] - model).sum(axis=1)
    best = np.flatnonzero(cost <= cost.min() + 1e-12)
    return float(candidates[best].mean())


@dataclass
class _Flight:
    """One accepted run of risers in the profile."""

    positions: list[float]            # s of every riser (ascending orientation)
    levels: list[float]               # n + 1 plateau heights (foot level first)
    risers: list[float]
    treads: list[float]
    descending: bool
    flights: list[int] | None = None      # risers per flight (several flights joined across landings)
    landings: list[float] | None = None   # landing length after each flight but the last


def _find_flight(s: np.ndarray, z: np.ndarray, cfg: dict) -> tuple[_Flight | None, str]:
    """The best flight in the height profile along ``s`` or ``(None, reason)``."""
    bin_m = float(cfg["bin_m"])
    lo, zb = _profile(s, z, bin_m, int(cfg["min_bin_points"]))
    jumps = _jump_positions(zb, cfg)
    if not jumps:
        return None, "no riser found (slope without steps)"
    centres = [lo + pos * bin_m for pos, _ in jumps]
    signs = [sign for _, sign in jumps]
    bins = [int(round(pos)) for pos, _ in jumps]
    level_bins = 12
    levels: list[float] = []
    for j in range(len(jumps) + 1):
        if j == 0:
            seg = zb[max(0, bins[0] - level_bins):max(0, bins[0] - 1)]
        elif j == len(jumps):
            seg = zb[bins[-1] + 2:bins[-1] + 2 + level_bins]
        else:
            seg = zb[bins[j - 1] + 2:max(bins[j - 1] + 2, bins[j] - 1)]
        levels.append(_finite_median(seg))
    positions = []
    for j, centre in enumerate(centres):
        if math.isfinite(levels[j]) and math.isfinite(levels[j + 1]):
            positions.append(_refine_jump(s, z, centre, levels[j], levels[j + 1]))
        else:
            positions.append(centre)
    rmin, rmax = (float(v) for v in cfg["riser_m"])
    tmin, tmax = (float(v) for v in cfg["tread_m"])
    risers = [levels[j + 1] - levels[j] for j in range(len(jumps))]
    valid = [math.isfinite(r) and rmin <= abs(r) <= rmax and (r > 0) == (signs[j] > 0) for j, r in enumerate(risers)]
    flat = float(cfg["plateau_flat_m"])

    def plateau_flat(j: int) -> bool:  # tread between riser j and j + 1
        inside = (s >= positions[j] + 0.04) & (s <= positions[j + 1] - 0.04)
        if inside.sum() < 5:
            return False
        sample = z[inside] - levels[j + 1]
        return 1.4826 * float(np.median(np.abs(sample - np.median(sample)))) <= flat

    runs: list[list[int]] = []
    current: list[int] = []
    for j in range(len(jumps)):
        if not valid[j]:
            current = []
            continue
        if current and signs[j] == signs[current[-1]] and tmin <= positions[j] - positions[current[-1]] <= tmax and plateau_flat(current[-1]):
            current.append(j)
        else:
            current = [j]
            runs.append(current)
    min_risers = max(2, int(cfg["min_risers"]))
    # Flights of one stair separated by a flat landing (same direction, same riser height, the landing at the level
    # the lower flight arrives at) are joined into one stair with several flights and the landings between them
    max_landing = float(cfg.get("max_landing_m", 4.0))
    joined_meta: dict[tuple[int, ...], tuple[list[int], list[float]]] = {}
    groups: list[list[list[int]]] = []
    for run in runs:
        if len(run) < min_risers:
            continue
        if groups:
            last = groups[-1][-1]
            gap = positions[run[0]] - positions[last[-1]]
            same = signs[run[0]] == signs[last[-1]]
            mean_a = float(np.mean(np.abs([risers[j] for j in last])))
            mean_b = float(np.mean(np.abs([risers[j] for j in run])))
            a_top, b_foot = levels[last[-1] + 1], levels[run[0]]
            flat = math.isfinite(a_top) and math.isfinite(b_foot) and abs(a_top - b_foot) <= 0.05
            if same and abs(mean_a - mean_b) <= float(cfg["riser_std_m"]) and flat:
                if abs(gap) <= 1.3 * tmax:  # one stretched tread, not a landing: the same flight goes on
                    groups[-1][-1] = last + run
                    continue
                if abs(gap) <= max_landing:
                    groups[-1].append(run)
                    continue
        groups.append([run])
    for group in groups:
        if len(group) < 2:
            if len(group[0]) > max((len(r) for r in runs), default=0):
                runs.append(group[0])  # a flight continued across a stretched tread
            continue
        joined = [j for run in group for j in run]
        joined_meta[tuple(joined)] = ([len(run) for run in group],
                                      [abs(positions[b[0]] - positions[a[-1]]) for a, b in zip(group, group[1:])])
        runs.append(joined)
    reasons: list[str] = []
    best: _Flight | None = None
    for run in runs:
        if len(run) < min_risers:
            reasons.append(f"only {len(run)} riser(s) in sequence (< {min_risers})")
            continue
        heights = np.abs([risers[j] for j in run])
        treads = [positions[run[i + 1]] - positions[run[i]] for i in range(len(run) - 1)]
        meta = joined_meta.get(tuple(run))
        # landings (joined flights) and single stretched treads (<= 1.3 x the longest tread) are no regular treads
        treads = [t for t in treads if abs(t) <= tmax]
        if float(np.std(heights)) > float(cfg["riser_std_m"]):
            reasons.append(f"risers not consistent (std {np.std(heights):.3f} m)")
            continue
        if treads and float(np.std(treads)) > float(cfg["tread_std_m"]):
            reasons.append(f"treads not consistent (std {np.std(treads):.3f} m)")
            continue
        if best is None or len(run) > len(best.risers):
            best = _Flight([positions[j] for j in run], [levels[run[0]], *(levels[j + 1] for j in run)],
                           [float(h) for h in heights], [float(t) for t in treads], descending=signs[run[0]] < 0,
                           flights=meta[0] if meta else None, landings=meta[1] if meta else None)
    if best is None:
        return None, reasons[0] if reasons else "no sequence of equal risers and treads"
    return best, ""


def _robust_sigma(values: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(values - np.median(values)))) if len(values) else math.nan


def _riser_evidence(s: np.ndarray, z: np.ndarray, flight: _Flight) -> float:
    """Height scatter about the measured stepped profile / scatter about one straight slope over the flight.

    A built stair is a step function (sharp risers between flat treads): the stepped model explains the points far
    better than a ramp. A terraced-looking slope (noise, grass tufts, a smooth embankment) fits both about equally."""
    positions, levels = np.asarray(flight.positions, float), np.asarray(flight.levels, float)
    if len(s) < 10 or len(positions) < 2 or not np.isfinite(levels).all():
        return math.nan
    step = levels[np.searchsorted(positions, s)]  # positions ascend along s, levels[0] lies before the first riser
    ramp = np.polyval(np.polyfit(s, z, 1), s)
    lin = _robust_sigma(z - ramp)
    return float(_robust_sigma(z - step) / lin) if lin > 1e-6 else math.nan


# ----------------------------------------------------------------------------- one candidate


def _analyse(cand: np.ndarray, context: np.ndarray | None, cfg: dict) -> tuple[dict | None, str]:
    """Stair parameters of one candidate point set (+ surrounding ground points) or ``(None, reason)``."""
    if len(cand) < int(cfg["min_points"]):
        return None, f"{len(cand)} points (< {cfg['min_points']})"
    angle, slope = _gradient_angle(cand)
    if slope < float(cfg["min_slope"]):
        return None, f"too flat (gradient {slope:.2f})"
    angle = _refine_angle(cand, angle, float(cfg["bin_m"]))
    d, n = _frame_axes(angle)
    s_c, t_c = cand[:, :2] @ d, cand[:, :2] @ n
    margin = float(cfg["context_margin_m"])
    s_lo, s_hi = np.percentile(s_c, [0.5, 99.5])
    t_lo, t_hi = np.percentile(t_c, [0.5, 99.5])
    if s_hi - s_lo > float(cfg["max_length_m"]):
        return None, "candidate too long"
    source = cand if context is None else context
    s_all, t_all = source[:, :2] @ d, source[:, :2] @ n
    z_lo, z_hi = float(cand[:, 2].min()) - 0.5, float(cand[:, 2].max()) + 0.5
    box = ((s_all >= s_lo - margin) & (s_all <= s_hi + margin) & (t_all >= t_lo - 0.2) & (t_all <= t_hi + 0.2)
           & (source[:, 2] >= z_lo) & (source[:, 2] <= z_hi))
    pts = source[box]
    if len(pts) < int(cfg["min_points"]):
        return None, f"{len(pts)} points in the stair corridor"
    s, t, z = s_all[box], t_all[box], pts[:, 2]
    flight, reason = _find_flight(s, z, cfg)
    if flight is None:
        return None, reason
    s_first, s_last = flight.positions[0], flight.positions[-1]
    mean_tread = float(np.mean(flight.treads)) if flight.treads else float(np.mean(cfg["tread_m"]))
    rise_total = abs(flight.levels[-1] - flight.levels[0])
    # width: contiguous t columns (10 cm) that really climb the whole flight
    zone = (s >= s_first - 0.3) & (s <= s_last + 0.3)
    columns = np.floor((t[zone] - t[zone].min()) / 0.1).astype(np.int64) if zone.any() else np.zeros(0, dtype=np.int64)
    if len(columns) == 0:
        return None, "no points on the flight"
    zone_z, zone_t = z[zone], t[zone]
    stairs_cols = np.zeros(columns.max() + 1, dtype=bool)
    for c in range(len(stairs_cols)):
        sel = columns == c
        stairs_cols[c] = sel.sum() >= 5 and (zone_z[sel].max() - zone_z[sel].min()) >= 0.7 * rise_total
    best_run, best_len, i = (0, 0), 0, 0
    while i < len(stairs_cols):
        if stairs_cols[i]:
            j = i
            while j + 1 < len(stairs_cols) and stairs_cols[j + 1]:
                j += 1
            if j - i + 1 > best_len:
                best_run, best_len = (i, j), j - i + 1
            i = j + 1
        else:
            i += 1
    if best_len == 0:
        return None, "no column climbs the whole flight"
    in_run = (columns >= best_run[0]) & (columns <= best_run[1])
    t_min, t_max = float(zone_t[in_run].min()), float(zone_t[in_run].max())
    width = t_max - t_min
    if width < float(cfg["min_width_m"]):
        return None, f"width {width:.2f} m (< {cfg['min_width_m']})"
    if width > float(cfg["max_width_m"]):
        return None, f"width {width:.2f} m (> {cfg['max_width_m']})"
    footprint = zone & (t >= t_min - 1e-9) & (t <= t_max + 1e-9) & (s >= s_first - 0.05) & (s <= s_last + mean_tread)
    support = int(footprint.sum())
    if support < int(cfg["min_points"]):
        return None, f"{support} points support the flight (< {cfg['min_points']})"
    half = 0.5 * mean_tread
    flight_zone = zone & (t >= t_min - 1e-9) & (t <= t_max + 1e-9) & (s >= s_first - half) & (s <= s_last + half)
    step_ratio = _riser_evidence(s[flight_zone], z[flight_zone], flight)
    direction = angle + (math.pi if flight.descending else 0.0)
    if flight.descending:  # climb the other way: the foot is the last riser of the descending profile
        d_use, n_use = _frame_axes(direction)
        foot_s = s_last
        positions = [-(p - foot_s) for p in reversed(flight.positions)]
        levels = list(reversed(flight.levels))
        risers = list(reversed(flight.risers))
        treads = list(reversed(flight.treads))
        flights = list(reversed(flight.flights)) if flight.flights else None
        landings = list(reversed(flight.landings)) if flight.landings else None
        base_s = foot_s
    else:
        d_use, n_use = d, n
        positions, levels, risers, treads = flight.positions, flight.levels, flight.risers, flight.treads
        flights, landings = flight.flights, flight.landings
        base_s = positions[0]
    t_mid = 0.5 * (t_min + t_max)
    start = base_s * d + t_mid * n
    riser_height = float(np.mean(risers))
    tread_length = float(np.mean(treads)) if treads else float(np.mean(cfg["tread_m"]))
    return {
        "start": (float(start[0]), float(start[1])),
        "direction_deg": float(math.degrees(direction) % 360.0),
        "foot_z": float(min(levels[0], levels[-1])),
        "risers": len(risers),
        "riser_height": riser_height,
        "tread_length": tread_length,
        "width": float(width),
        "riser_std_m": float(np.std(risers)),
        "tread_std_m": float(np.std(treads)) if len(treads) > 1 else 0.0,
        "points": support,
        "flights": flights or [len(risers)], "landings": landings or [],
        "run_length": float(abs(flight.positions[-1] - flight.positions[0])),
        "step_fit_ratio": step_ratio,
        "d": d_use, "n": n_use,
    }, ""


# ----------------------------------------------------------------------------- candidates


def _label_raster(xy: np.ndarray, cell: float, close_cells: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Connected clusters of points on a raster: ``(label per point, cell labels array, count)``."""
    from scipy import ndimage

    origin = xy.min(axis=0)
    ij = np.floor((xy - origin) / cell).astype(np.int64)
    shape = tuple(int(v) + 1 for v in ij.max(axis=0))
    grid = np.zeros(shape, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    if close_cells > 0:
        grid = ndimage.binary_dilation(grid, iterations=close_cells)
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    return labels[ij[:, 0], ij[:, 1]], labels, count


def _point_candidates(xyz: np.ndarray, classes: np.ndarray, cfg: dict) -> list[np.ndarray]:
    mask = classes == int(cfg["stair_class"])
    if int(mask.sum()) < int(cfg["min_points"]):
        return []
    pts = xyz[mask]
    per_point, _labels, count = _label_raster(pts[:, :2], float(cfg["cluster_cell_m"]), int(cfg["cluster_close_cells"]))
    return [pts[per_point == k] for k in range(1, count + 1) if int((per_point == k).sum()) >= int(cfg["min_points"])]


def _raster_candidates(ground: np.ndarray, ij: np.ndarray, cfg: dict) -> list[tuple[int, np.ndarray]]:
    """``(edge cell count, point indices)`` of the height-raster regions with riser-sized edges of one raster window.

    ``ij`` are the (integer) cells of ``ground``; ``max_cells`` guards the size of this one window."""
    from scipy import ndimage

    tcfg = cfg["terrain"]
    cell = float(tcfg["cell_m"])
    ij = ij - ij.min(axis=0)
    shape = tuple(int(v) + 1 for v in ij.max(axis=0))
    if shape[0] * shape[1] > int(tcfg["max_cells"]):
        logger.warning("stairs: terrain raster window too large (%s cells), window skipped", shape[0] * shape[1])
        return []
    flat = ij[:, 0] * shape[1] + ij[:, 1]
    order = np.lexsort((ground[:, 2], flat))
    flat_sorted = flat[order]
    unique, start, count = np.unique(flat_sorted, return_index=True, return_counts=True)
    median_z = ground[order, 2][start + count // 2]
    raster = np.full(shape[0] * shape[1], np.nan)
    raster[unique] = median_z
    raster = raster.reshape(shape)
    lo, hi = (float(v) for v in tcfg["edge_dz_m"])
    edge = np.zeros(shape, dtype=bool)
    for axis in (0, 1):
        diff = np.abs(np.diff(raster, axis=axis))
        hit = np.isfinite(diff) & (diff >= lo) & (diff <= hi)
        if axis == 0:
            edge[:-1][hit] = True
            edge[1:][hit] = True
        else:
            edge[:, :-1][hit] = True
            edge[:, 1:][hit] = True
    if int(edge.sum()) < int(tcfg["min_edge_cells"]):
        return []
    grown = ndimage.binary_dilation(edge, iterations=max(1, int(round(float(tcfg["grow_m"]) / cell))))
    labels, found = ndimage.label(grown, structure=np.ones((3, 3), dtype=bool))
    edge_count = ndimage.sum(edge, labels, index=np.arange(1, found + 1))
    order_components = [int(k) + 1 for k in np.argsort(-np.asarray(edge_count)) if edge_count[k] >= int(tcfg["min_edge_cells"])]
    per_point = labels[ij[:, 0], ij[:, 1]]
    out: list[tuple[int, np.ndarray]] = []
    for label in order_components[: int(tcfg["max_candidates"])]:
        idx = np.flatnonzero(per_point == label)
        if len(idx) < int(cfg["min_points"]):
            continue
        pts = ground[idx]
        extent = pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0)
        if float(np.hypot(*extent)) > float(tcfg["max_extent_m"]):
            continue
        out.append((int(edge_count[label - 1]), idx))
    return out


def _terrain_candidates(ground: np.ndarray, cfg: dict) -> list[np.ndarray]:
    """Ground points of height-raster regions with riser-sized edges (stepped slopes without a stairs class).

    A site whose raster exceeds ``max_cells`` is processed in tiles (only tiles that hold points): every tile window
    is its core plus a halo of ``max_extent_m`` (+ the grow margin), so a candidate (<= ``max_extent_m``) lies
    completely in the window of the tile that holds its centre; a candidate belongs to that one tile only."""
    tcfg = cfg["terrain"]
    cell = float(tcfg["cell_m"])
    from samcloud.engine.geometry.terrain import bulk_mask

    if len(ground) < int(cfg["min_points"]):
        return []
    # far photogrammetry outliers would blow up the raster (one test project: 260,748,640 cells); they cannot be stairs
    ground = ground[bulk_mask(ground[:, :2])]
    ij = np.floor((ground[:, :2] - ground[:, :2].min(axis=0)) / cell).astype(np.int64)
    shape = tuple(int(v) + 1 for v in ij.max(axis=0))
    max_cells = int(tcfg["max_cells"])
    if shape[0] * shape[1] <= max_cells:
        return [ground[idx] for _, idx in _raster_candidates(ground, ij, cfg)]
    halo = int(math.ceil((float(tcfg["max_extent_m"]) + float(tcfg["grow_m"])) / cell)) + 2
    # shortcut: if max_cells is smaller than a tile with halo the core shrinks to 10 cells and the window guard skips it
    core = max(int(math.sqrt(max_cells)) - 2 * halo, 10)
    tile = ij // core
    key = tile[:, 0] * (int(tile[:, 1].max()) + 1) + tile[:, 1]
    found: list[tuple[int, np.ndarray]] = []
    for k in np.unique(key):
        t = tile[np.flatnonzero(key == k)[0]]
        lo_c, hi_c = t * core - halo, (t + 1) * core + halo
        window = np.flatnonzero((ij >= lo_c).all(axis=1) & (ij < hi_c).all(axis=1))
        for edges, idx in _raster_candidates(ground[window], ij[window], cfg):
            if (np.floor(ij[window][idx].mean(axis=0)).astype(np.int64) // core == t).all():
                found.append((edges, window[idx]))
    found.sort(key=lambda pair: -pair[0])
    return [ground[idx] for _, idx in found[: int(tcfg["max_candidates"])]]


def _stable_ids(elements: Sequence[StairElement]) -> None:
    """Ids (= IFC GlobalIds) from the foot position on a 25 cm grid: the same stair keeps its GlobalId on every run."""
    used: set[str] = set()
    for element in elements:
        x, y = element.params.start
        key = f"stair/{round(float(x) / _ID_GRID_M)}/{round(float(y) / _ID_GRID_M)}"
        candidate, number = key, 1
        while str(uuid.uuid5(_ID_NAMESPACE, candidate)) in used:
            number += 1
            candidate = f"{key}/{number}"
        element.id = str(uuid.uuid5(_ID_NAMESPACE, candidate))
        used.add(element.id)


def _footprint(found: dict):
    from shapely.geometry import Polygon

    d, n = found["d"], found["n"]
    start = np.array(found["start"])
    run = max(float(found.get("run_length") or 0.0), max(found["risers"] - 1, 1) * found["tread_length"])
    half = found["width"] / 2.0
    corners = [start - n * half, start + d * run - n * half, start + d * run + n * half, start + n * half]
    return Polygon([(float(x), float(y)) for x, y in corners]).buffer(0.2)


def _element(found: dict, source: str) -> StairElement:
    counts, landings = list(found.get("flights") or [int(found["risers"])]), list(found.get("landings") or [])
    flights = [StairFlight(riser_count=int(count), landing_length=float(landings[i]) if i < len(landings) else 0.0)
               for i, count in enumerate(counts)]
    params = StairParams(start=found["start"], direction=found["direction_deg"], base_offset=found["foot_z"],
                         width=found["width"], step_count=int(found["risers"]), riser_height=found["riser_height"],
                         tread_length=found["tread_length"], flights=flights)
    origin = {key: ParamOrigin.MEASURED for key in ("start", "direction", "base_offset", "width", "step_count",
                                                    "riser_height", "tread_length")}
    return StairElement(
        name="Treppe", params=params, param_origin=origin, status=Status.OK,
        evidence={"outdoor": True, "points": int(found["points"]), "riser_std_m": round(found["riser_std_m"], 4),
                  "flights": len(counts),
                  "tread_std_m": round(found["tread_std_m"], 4), "source": source},
    )


def detect_stairs(xyz: np.ndarray, classes: np.ndarray | None = None, *, config: dict | None = None) -> StairsResult:
    """Detect outdoor stairs in a (local-frame) point cloud.

    ``xyz`` (N, 3) in metres, ``classes`` (N,) LAS codes (None: every point is ground-like, only the terrain source
    runs).  ``config`` is the drone config (``stairs`` section) or the section itself.  Returns the
    :class:`StairsResult`; no candidates / no evidence give an empty element list, never an error.
    """
    cfg = _cfg(config)
    result = StairsResult(report={"count": 0, "from_points": 0, "from_terrain": 0, "candidates": 0, "rejected": 0})
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    xyz = xyz[np.isfinite(xyz).all(axis=1)] if len(xyz) else xyz
    if not cfg["enabled"] or len(xyz) < int(cfg["min_points"]):
        return result
    cls = None if classes is None else np.asarray(classes).reshape(-1)[: len(xyz)]
    context_codes = [int(c) for c in cfg["context_classes"]]
    found: list[tuple[dict, str]] = []
    rejected: list[str] = []
    if cls is not None:
        context = xyz[np.isin(cls, context_codes)]
        for cluster in _point_candidates(xyz, cls, cfg):
            result.report["candidates"] += 1
            item, reason = _analyse(cluster, context if len(context) else None, cfg)
            if item is None:
                rejected.append(reason)
                centre = cluster[:, :2].mean(axis=0)
                result.qa.append(QAEntry("stair", f"stair-{round(float(centre[0]), 1)}-{round(float(centre[1]), 1)}",
                                         reason, {"points": int(len(cluster)), "source": "points"}))
            else:
                found.append((item, "points"))
    else:
        context = xyz
    if cfg["terrain"].get("enabled", True):
        ground = context if cls is not None else xyz
        taken = [_footprint(item) for item, _ in found]
        for cluster in _terrain_candidates(ground, cfg):
            result.report["candidates"] += 1
            item, reason = _analyse(cluster, ground, cfg)
            limit = float(cfg["terrain"]["max_step_fit_ratio"])
            if item is not None and not item["step_fit_ratio"] <= limit:  # NaN (no measurable profile) is no evidence either
                item, reason = None, f"no riser evidence (step fit ratio {item['step_fit_ratio']:.2f} > {limit})"
            if item is None:
                rejected.append(reason)
                continue
            footprint = _footprint(item)
            if any(footprint.intersects(other) for other in taken):
                continue
            taken.append(footprint)
            found.append((item, "terrain"))
    found.sort(key=lambda pair: (round(pair[0]["start"][0], 1), round(pair[0]["start"][1], 1)))
    result.elements = [_element(item, source) for item, source in found]
    for index, element in enumerate(result.elements, start=1):
        element.name = f"Treppe {index}"
    _stable_ids(result.elements)
    result.report.update(count=len(result.elements), from_points=sum(1 for _, s in found if s == "points"),
                         from_terrain=sum(1 for _, s in found if s == "terrain"), rejected=len(rejected))
    return result


def build_stairs(pointset: Any, *, config: dict | None = None) -> StairsResult:
    """:func:`detect_stairs` for a ``PointSet`` (``xyz`` + ``classes``)."""
    return detect_stairs(pointset.xyz, getattr(pointset, "classes", None), config=config)


# ----------------------------------------------------------------------------- DXF


def _language(language: str | None) -> str:
    if language in DEFAULT_LABEL:
        return str(language)
    try:
        from samcloud.dxf.text_language import current_dxf_language

        return current_dxf_language() or "de"
    except Exception:  # noqa: BLE001
        return "de"


def label_text(element: StairElement, language: str | None = None) -> str:
    """"Treppe 5 Stg. 17/30 cm" (de) / "Stairs 5 risers 17/30 cm" (en); the template is ``stair_label`` of dxf_labels.json."""
    lang = _language(language)
    template = DEFAULT_LABEL[lang]
    try:
        from samcloud.dxf.text_language import LABELS_FILE, LOCALES_DIRECTORY

        data = json.loads((LOCALES_DIRECTORY / lang / LABELS_FILE).read_text(encoding="utf-8"))
        template = str(data.get("patterns", {}).get("stair_label") or template)
    except Exception:  # noqa: BLE001 - the built-in template stands
        pass
    p = element.params
    return template.format(count=int(p.step_count), riser=int(round(p.riser_height * 100)), tread=int(round(p.tread_length * 100)))


def riser_stations(params: Any) -> list[float]:
    """Distance of every riser from the foot along the walking direction: a flight of n risers has n - 1 treads, its
    last riser arrives at the landing, the next flight starts after the landing."""
    tread = float(params.tread_length)
    flights = list(getattr(params, "flights", None) or [])
    if not flights:
        return [k * tread for k in range(int(params.step_count))]
    out: list[float] = []
    s = 0.0
    for flight in flights:
        for k in range(int(flight.riser_count)):
            out.append(s + k * tread)
        s = out[-1] + float(flight.landing_length)
    return out


def _stair_dxf(element: StairElement, frame: LocalFrame, language: str | None) -> list[dict]:
    p = element.params
    angle = math.radians(float(p.direction))
    d, n = _frame_axes(angle)
    start = np.array(p.start, dtype=float)
    half = float(p.width) / 2.0
    foot = float(p.base_offset)
    count = int(p.step_count)
    stations = riser_stations(p)
    run = stations[-1]

    def world(s: float, t: float, z: float) -> list[float]:
        xy = start + d * s + n * t
        return [float(v) for v in frame.to_lv95(np.array([xy[0], xy[1], z]))]

    top = foot + count * float(p.riser_height)
    out: list[dict] = []
    outline = [world(0.0, -half, foot), world(run, -half, top), world(run, half, top), world(0.0, half, foot)]
    out.append(tag_element({"type": "lwpolyline", "closed": True, "elevation": outline[1][2],
                            "points": [pt[:2] for pt in outline]}, element))
    for k in range(count - 1):  # the front edge of every tread (the landings between the flights stay free)
        z = foot + (k + 1) * float(p.riser_height)
        out.append(tag_element({"type": "line", "start": world(stations[k], -half, z),
                                "end": world(stations[k], half, z)}, element))
    z_walk = foot + 0.5 * count * float(p.riser_height)
    head = min(0.4, 0.3 * run) if run > 0 else 0.0
    tip = world(run, 0.0, top)
    out.append(tag_element({"type": "line", "start": world(0.0, 0.0, foot), "end": tip}, element))   # walking line, uphill
    for side in (-1.0, 1.0):  # arrow head
        out.append(tag_element({"type": "line", "start": tip, "end": world(run - head, side * 0.5 * min(half, 0.3), top)}, element))
    label_at = world(0.5 * run, half + 0.35, z_walk)
    rotation = math.degrees(angle) % 360.0
    if 90.0 < rotation <= 270.0:
        rotation -= 180.0
    out.append(tag_element({"type": "text", "text": label_text(element, language), "point": label_at, "height": 0.25,
                            "rotation": float(rotation), "align": "MIDDLE_CENTER"}, element))
    return out


def to_dxf_entities(elements: Sequence[object], frame: LocalFrame, config: dict | None = None,
                    language: str | None = None) -> dict[str, list[dict]]:
    """DXF entities on ``S-STAIR`` (LV95): closed outline, a tread front line per tread, uphill walking line with arrow
    head and the text label; every entity is tagged with the stair's element id (DXF = IFC link)."""
    entities: list[dict] = []
    for element in elements:
        if isinstance(element, StairElement) and element.evidence.get("outdoor"):
            entities.extend(_stair_dxf(element, frame, language))
    return {LAYER_STAIR: entities} if entities else {}


def category_counts(elements: Sequence[object]) -> dict[str, int]:
    """Counts per scene category (key for qa_cad.count_consistency)."""
    return {"stair": sum(isinstance(e, StairElement) and bool(e.evidence.get("outdoor")) for e in elements)}


__all__ = ["DEFAULTS", "LAYER_STAIR", "StairsResult", "build_stairs", "category_counts", "detect_stairs", "label_text",
           "to_dxf_entities"]
