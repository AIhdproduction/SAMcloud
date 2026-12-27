# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Straight stairs from stair-class points: footprint, travel direction, risers, riser height, tread depth, from / to height.

A cluster of stair points is a stair only when its points rise steadily along its long axis (linear fit, slope 20..50 deg,
R^2 >= ``min_r2``), the heights show a regular riser period inside the plausible riser range, the tread levels follow each
other along the travel direction and the result obeys the stair rules (riser, tread, 2 r + g, width, at least
``min_risers`` risers).  Furniture with steps or scattered mislabelled points fail these tests.

Stairwells: only the stair points of this storey's transition count (from just below the floor up to the next floor, see
``STAIR_BAND_*``).  A cluster that fails as one straight stair (dog-leg / quarter-turn stairs: flights joined by landings)
is split at its landings (flat parts of the tread surface) into flights, and every flight is measured on its own; the
landings between them are returned as plan outlines with their height.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

from .common import STAIRS, LevelPoints, StructureSettings, contains


STAIR_BAND_BELOW_M = 0.15  # the flight arriving from the storey below ends at this floor; its lower treads are no part of ours
STAIR_BAND_ABOVE_CEILING_M = 0.6  # our flights end at the next floor (ceiling + slab); the next storey's flights start above it
STAIR_GRID_M = 0.1  # plan cells of the tread surface (finer than a tread)
LANDING_MIN_AREA_M2 = 0.5  # a flat part this large between flights is a landing ...
LANDING_MIN_DEPTH_M = 0.6  # ... and at least this deep both ways (a tread is about 0.3 m deep, however wide)
SOFFIT_MIN_GAP_M = 0.04  # stair points this far below the lowest tread surface (nosing line - riser) belong to the soffit
DEFAULT_WAIST_M = 0.18  # assumed flight slab thickness (perpendicular to the pitch) when no soffit is seen
RAILING_CODE = 107  # LAS code of the railing class (config/classes.json)
WALL_CODE = 100
DEFAULT_RAILING_HEIGHT_M = 1.0  # assumed railing height above the nosing line when no railing points are seen


@dataclass(slots=True)
class Landing:
    outline: Polygon
    z_m: float  # top above the level floor
    area_m2: float


@dataclass(slots=True)
class Stair:
    start: tuple[float, float]  # foot of the first riser, centred across the width (metric plan)
    direction_deg: float  # travel direction, counter-clockwise from +x
    width_m: float
    riser_count: int
    riser_height_m: float
    tread_depth_m: float
    from_z_m: float
    to_z_m: float
    footprint: Polygon
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)
    waist_m: float = DEFAULT_WAIST_M
    waist_measured: bool = False
    railings: list[dict[str, Any]] = field(default_factory=list)  # open sides: side (left / right), height_m, measured
    landing: Landing | None = None  # the landing this flight arrives at (between it and the next flight)
    # a stair that is not straight (samcloud.scan_cad.winding); the keys of samcloud.assistant.edits_stairs in metres
    shape: str | None = None  # curved | free
    treads: list[list[list[float]]] = field(default_factory=list)
    arc: dict[str, Any] | None = None
    predefined_type: str | None = None
    sides: dict[str, Any] = field(default_factory=dict)  # left / right (going up): x, y and height of the nosings along the side


def _riser_period(z: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """Riser height from the autocorrelation of the height histogram (1 cm bins) and its normalised strength."""
    step = 0.005
    span = float(np.ptp(z))
    if span < 2 * low:
        return float("nan"), 0.0
    counts, _ = np.histogram(z, bins=int(math.ceil(span / step)) + 1, range=(float(z.min()), float(z.min()) + (int(math.ceil(span / step)) + 1) * step))
    signal = counts - counts.mean()
    energy = float(signal @ signal)
    if energy <= 0:
        return float("nan"), 0.0
    best_lag, best_value = 0, -np.inf
    for lag in range(int(round(low / step)), int(round(high / step)) + 1):
        if lag >= len(signal):
            break
        value = float(signal[:-lag] @ signal[lag:]) / energy
        if value > best_value:
            best_lag, best_value = lag, value
    return best_lag * step, max(best_value, 0.0)


def detect_stairs(
    points: LevelPoints, furniture: list[Polygon], settings: StructureSettings = StructureSettings(),
) -> tuple[list[Stair], list[dict[str, Any]]]:
    stairs, _, rejected = detect_stair_parts(points, furniture, settings)
    return stairs, rejected


def detect_stair_parts(
    points: LevelPoints, furniture: list[Polygon], settings: StructureSettings = StructureSettings(),
) -> tuple[list[Stair], list[Landing], list[dict[str, Any]]]:
    """Flights (straight stairs) and the landings between them of this storey's stair transition."""
    from sklearn.cluster import DBSCAN

    rejected: list[dict[str, Any]] = []
    storey = float(points.storey_height_m)
    stair_points = points.of((STAIRS,))
    stair_points = stair_points[(stair_points[:, 2] >= -STAIR_BAND_BELOW_M) & (stair_points[:, 2] <= storey + STAIR_BAND_ABOVE_CEILING_M)]
    if len(stair_points) < settings.stair_min_points:
        return [], [], rejected
    keys = np.floor(stair_points / 0.02).astype(np.int64)
    _, unique = np.unique(keys, axis=0, return_index=True)
    stair_points = stair_points[np.sort(unique)]
    labels = DBSCAN(eps=settings.stair_cluster_m, min_samples=10).fit_predict(stair_points[:, :2])
    furniture_union = unary_union(furniture) if furniture else None
    stairs: list[Stair] = []
    landings: list[Landing] = []
    for label in sorted(set(labels.tolist()) - {-1}):
        cluster = stair_points[labels == label]
        if len(cluster) < settings.stair_min_points:
            continue
        stair, info = _fit_flight(cluster, furniture_union, storey, settings)
        if stair is not None:
            stairs.append(stair)
            continue
        flights, flats, flat_levels = _split_flights(cluster, storey, settings)
        found = [flight for flight in (_fit_flight(part, furniture_union, storey, settings, flat_levels)[0] for part in flights) if flight is not None]
        if not found:
            rejected.append(info)
            continue
        for flight in found:
            flight.evidence["split_from_cluster"] = int(len(cluster))
        stairs.extend(found)
        reach = unary_union([flight.footprint for flight in found]).buffer(2 * STAIR_GRID_M)
        landings.extend(landing for landing in flats if landing.outline.intersects(reach))  # landings join the flights found
    for stair in stairs:
        _measure_soffit_and_railings(stair, points)
    for landing in landings:  # the flight arriving at it: top within a riser and a footprint touching it
        arriving = [stair for stair in stairs if stair.landing is None and abs(stair.to_z_m - landing.z_m) <= 1.5 * stair.riser_height_m
                    and stair.footprint.distance(landing.outline) <= 2 * STAIR_GRID_M]
        if arriving:
            min(arriving, key=lambda stair: abs(stair.to_z_m - landing.z_m)).landing = landing
    return stairs, landings, rejected


def _fit_flight(
    cluster: np.ndarray, furniture_union: Any, storey: float, settings: StructureSettings, flat_levels: tuple[float, ...] = (),
) -> tuple[Stair | None, dict[str, Any]]:
    """One straight flight from its points, or None with the reason.  ``flat_levels``: heights of landings / floors next to
    it (besides the level floor and the storey height): a tread level there is the landing, not a step."""
    info: dict[str, Any] = {"points": int(len(cluster)), "center": [round(float(v), 3) for v in cluster[:, :2].mean(axis=0)]}
    if len(cluster) < settings.stair_min_points:
        return None, {**info, "reason": "too_few_points"}
    low_r, high_r = settings.stair_riser_m
    rectangle = MultiPoint([tuple(p) for p in cluster[:, :2]]).convex_hull.minimum_rotated_rectangle
    if rectangle.geom_type != "Polygon":
        return None, {**info, "reason": "degenerate"}
    corners = np.asarray(rectangle.exterior.coords)[:4]
    first, second = corners[1] - corners[0], corners[2] - corners[1]
    long_edge = first if np.hypot(*first) >= np.hypot(*second) else second
    width = float(min(np.hypot(*first), np.hypot(*second)))
    direction = long_edge / max(float(np.hypot(*long_edge)), 1e-12)
    centre = corners.mean(axis=0)
    s_all = (cluster[:, :2] - centre) @ direction
    z_all = cluster[:, 2]
    # Upper envelope along the long axis (2 cm stations, 90th height percentile): the tread surfaces.  A solid stair
    # also carries side and under faces at every height below its treads; they must not enter the step analysis.
    station = np.floor((s_all - s_all.min()) / 0.02).astype(int)
    tops = np.full(int(station.max()) + 1, np.nan)
    order = np.argsort(station, kind="stable")
    bounds = np.flatnonzero(np.diff(station[order])) + 1
    for group in np.split(order, bounds):
        if len(group) >= 3:
            tops[station[group[0]]] = float(np.percentile(z_all[group], 90))
    valid = np.isfinite(tops)
    if valid.sum() < 10:
        return None, {**info, "reason": "no_steady_rise"}
    envelope_s = s_all.min() + (np.flatnonzero(valid) + 0.5) * 0.02
    envelope_z = tops[valid]
    slope, intercept = np.polyfit(envelope_s, envelope_z, 1)
    top_mask = np.zeros(len(z_all), dtype=bool)
    top_mask[np.isfinite(tops[station])] = z_all[np.isfinite(tops[station])] >= tops[station][np.isfinite(tops[station])] - 0.03
    if slope < 0:
        direction, s_all, envelope_s, slope = -direction, -s_all, -envelope_s, -slope
        intercept = float(np.polyfit(envelope_s, envelope_z, 1)[1])
    predicted = slope * envelope_s + intercept
    r2 = 1.0 - float(((envelope_z - predicted) ** 2).sum()) / max(float(((envelope_z - envelope_z.mean()) ** 2).sum()), 1e-12)
    s, z = s_all[top_mask], z_all[top_mask]
    angle = math.degrees(math.atan(slope))
    info.update(width_m=round(width, 3), slope_deg=round(angle, 1), r2=round(r2, 3))
    if not (20.0 <= angle <= 50.0) or r2 < settings.stair_min_r2:
        return None, {**info, "reason": "no_steady_rise"}
    if not (settings.stair_min_width_m <= width <= settings.stair_max_width_m):
        return None, {**info, "reason": "width"}
    riser, strength = _riser_period(z, low_r, high_r)
    info.update(riser_m=round(riser, 3) if math.isfinite(riser) else None, period_strength=round(strength, 3))
    if not math.isfinite(riser) or strength < 0.2:
        return None, {**info, "reason": "no_riser_period"}
    phase = np.angle(np.exp(2j * np.pi * z / riser).mean()) / (2 * np.pi) * riser  # circular mean of the tread heights
    level_index = np.round((z - phase) / riser).astype(int)
    levels = sorted(set(level_index.tolist()))
    level_z = {k: phase + k * riser for k in levels}
    counts = {k: int((level_index == k).sum()) for k in levels}
    supported = [k for k in levels if counts[k] >= max(5, 0.02 * len(z))]
    if len(supported) < 2:
        return None, {**info, "reason": "too_few_treads"}
    lowest, highest = min(supported), max(supported)
    # a level at the floor, a landing or the upper floor is the floor next to the flight, not a tread
    flats = (0.0, storey, *flat_levels)
    if any(abs(level_z[lowest] - flat) < 0.5 * riser for flat in flats):
        lowest += 1
    if any(abs(level_z[highest] - flat) < 0.5 * riser for flat in flats):
        highest -= 1
    # the top edge of the arrival riser (or the foot of the first) forms a level without depth: no tread
    depth = {k: float(np.subtract(*np.percentile(s[level_index == k], [90, 10]))) for k in supported}
    typical = float(np.median(list(depth.values())))
    while highest > lowest and depth.get(highest, typical) < 0.4 * typical:
        highest -= 1
    while lowest < highest and depth.get(lowest, typical) < 0.4 * typical:
        lowest += 1
    treads = list(range(lowest, highest + 1))
    occupied = [k for k in treads if k in supported]
    share = len(occupied) / max(len(treads), 1)
    info["level_share"] = round(share, 3)
    if len(treads) < settings.stair_min_risers - 1 or share < settings.stair_min_level_share:
        return None, {**info, "reason": "too_few_treads"}
    means = np.asarray([float(np.median(s[level_index == k])) for k in occupied])
    if len(means) >= 3:
        ranks = np.argsort(np.argsort(means))
        monotonic = float(np.corrcoef(ranks, np.arange(len(means)))[0, 1])
    else:
        monotonic = 1.0 if np.all(np.diff(means) > 0) else -1.0
    info["monotonic"] = round(monotonic, 3)
    if monotonic < 0.9:
        return None, {**info, "reason": "treads_not_in_sequence"}
    tread_mask = np.isin(level_index, treads)
    s_lo, s_hi = (float(v) for v in np.percentile(s[tread_mask], [1, 99]))
    n_treads = len(treads)
    tread = (s_hi - s_lo) / n_treads
    if len(occupied) >= 3:  # tread centres along the flight: robust where an end tread is cut short (landing edge, occlusion)
        tread, offset = (float(v) for v in np.polyfit(np.asarray(occupied, dtype=float), means, 1))
        s_lo = offset + tread * (lowest - 0.5)
    risers = n_treads + 1
    from_z = level_z[lowest] - riser
    to_z = from_z + risers * riser
    info.update(tread_m=round(tread, 3), risers=risers, from_z_m=round(from_z, 3), to_z_m=round(to_z, 3))
    low_g, high_g = settings.stair_tread_m
    low_c, high_c = settings.stair_comfort_m
    if not (low_r <= riser <= high_r) or not (low_g <= tread <= high_g) or not (low_c <= 2 * riser + tread <= high_c) or risers < settings.stair_min_risers:
        return None, {**info, "reason": "implausible_dimensions"}
    normal = np.asarray((-direction[1], direction[0]))
    t = (cluster[:, :2] - centre) @ normal
    width = float(np.percentile(t, 99.5) - np.percentile(t, 0.5))  # the hull rectangle is widened by the side-face noise
    t_mid = 0.5 * (float(np.percentile(t, 1)) + float(np.percentile(t, 99)))
    start = centre + direction * s_lo + normal * t_mid
    run = n_treads * tread
    half = width / 2.0
    footprint = Polygon([tuple(start + direction * a + normal * b) for a, b in ((0.0, -half), (run, -half), (run, half), (0.0, half))])
    if furniture_union is not None and not furniture_union.is_empty:
        overlap = footprint.intersection(furniture_union).area / max(footprint.area, 1e-9)
        info["furniture_overlap"] = round(float(overlap), 3)
        if overlap > 0.5:
            return None, {**info, "reason": "in_furniture"}
    confidence = float(np.clip(r2, 0, 1) * np.clip(strength * 2.0, 0, 1) * share)
    return Stair(
        start=(float(start[0]), float(start[1])), direction_deg=float(math.degrees(math.atan2(direction[1], direction[0]))), width_m=width,
        riser_count=int(risers), riser_height_m=float(riser), tread_depth_m=float(tread), from_z_m=float(from_z), to_z_m=float(to_z),
        footprint=footprint, confidence=round(confidence, 3), evidence=info,
    ), info


STAIR_LAYER_GAP_M = 0.8  # points of one plan cell this far apart in height belong to stacked parts (flight / landing above)
FLIGHT_STEP_JUMP_M = 0.25  # neighbouring tread cells of one flight differ by at most a riser; flights side by side by two


def _split_flights(cluster: np.ndarray, storey: float, settings: StructureSettings) -> tuple[list[np.ndarray], list[Landing], tuple[float, ...]]:
    """Split a stair cluster at its flat parts: the points of every sloped, height-continuous part of the tread surface
    (a flight), the landings (flat parts of ``LANDING_MIN_AREA_M2`` between the floor and the storey height) and the
    heights of all flat parts (landings and the floors the flights arrive at)."""
    from collections import deque

    cell = STAIR_GRID_M
    ij = np.floor(cluster[:, :2] / cell).astype(np.int64)
    lo = ij.min(axis=0)
    ij -= lo
    shape = tuple(int(v) for v in ij.max(axis=0) + 1)
    flat_index = ij[:, 0] * shape[1] + ij[:, 1]
    order = np.argsort(flat_index, kind="stable")
    bounds = np.flatnonzero(np.diff(flat_index[order])) + 1
    top = np.full(shape, np.nan)
    for group in np.split(order, bounds):
        if len(group) >= 2:
            i, j = ij[group[0]]
            z = np.sort(cluster[group, 2])
            gaps = np.flatnonzero(np.diff(z) > STAIR_LAYER_GAP_M)
            lowest = z[: gaps[0] + 1] if len(gaps) else z  # the next storey's landing may lie over a flight start
            top[i, j] = float(np.percentile(lowest, 90))  # the tread surface; soffit / side faces lie below
    valid = np.isfinite(top)
    # flat parts: cells at one height whose connected patch is deeper than two treads (a tread is one riser apart from the next)
    flat = np.zeros(shape, dtype=bool)
    values = top[valid]
    bins = np.arange(values.min() - 0.02, values.max() + 0.04, 0.02)
    counts, edges = np.histogram(values, bins=bins)
    for index in np.flatnonzero(counts >= LANDING_MIN_AREA_M2 / (cell * cell) / 4):
        centre = 0.5 * (edges[index] + edges[index + 1])
        flat |= valid & (np.abs(top - centre) <= 0.04)
    def components(mask: np.ndarray, jump: float) -> list[list[tuple[int, int]]]:
        seen = np.zeros(shape, dtype=bool)
        found = []
        for start in zip(*np.nonzero(mask)):
            if seen[start]:
                continue
            seen[start] = True
            queue, members = deque([start]), []
            while queue:
                ci, cj = queue.popleft()
                members.append((ci, cj))
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < shape[0] and 0 <= nj < shape[1] and mask[ni, nj] and not seen[ni, nj] and abs(top[ni, nj] - top[ci, cj]) <= jump:
                            seen[ni, nj] = True
                            queue.append((ni, nj))
            found.append(members)
        return found

    landings, levels = [], []
    flat_parts = np.zeros(shape, dtype=bool)
    for members in components(flat, 0.06):
        rows = np.asarray(members)
        centres = (rows + lo + 0.5) * cell
        outline = MultiPoint([tuple(c) for c in centres]).convex_hull.buffer(cell / 2, join_style=2).minimum_rotated_rectangle
        if outline.geom_type != "Polygon" or len(members) * cell * cell < LANDING_MIN_AREA_M2:
            continue
        corners = np.asarray(outline.exterior.coords)[:4]
        if min(np.hypot(*(corners[1] - corners[0])), np.hypot(*(corners[2] - corners[1]))) < LANDING_MIN_DEPTH_M:
            continue
        flat_parts[rows[:, 0], rows[:, 1]] = True
        z = float(np.median(top[rows[:, 0], rows[:, 1]]))
        levels.append(z)
        if settings.stair_riser_m[0] / 2 < z < storey:
            landings.append(Landing(outline=outline, z_m=z, area_m2=float(len(members) * cell * cell)))
    from scipy.ndimage import binary_dilation

    rest = valid & ~binary_dilation(flat_parts)
    flights = []
    for members in components(rest, FLIGHT_STEP_JUMP_M):
        rows = np.asarray(members)
        in_part = np.zeros(shape, dtype=bool)
        in_part[rows[:, 0], rows[:, 1]] = True
        cell_top = top[ij[:, 0], ij[:, 1]]
        keep = in_part[ij[:, 0], ij[:, 1]] & (cluster[:, 2] >= cell_top - FLIGHT_STEP_JUMP_M) & (cluster[:, 2] <= cell_top + 0.05)
        if keep.sum() >= settings.stair_min_points:
            flights.append(cluster[keep])
    return flights, landings, tuple(levels)


def _measure_soffit_and_railings(stair: Stair, points: LevelPoints) -> None:
    """Waist of the flight from its soffit (stair / ceiling points under the tread line) and the railings on its open sides
    (a side without wall points along it): height from railing points above the nosing line, else assumed."""
    angle = math.radians(stair.direction_deg)
    d = np.asarray((math.cos(angle), math.sin(angle)))
    n = np.asarray((-d[1], d[0]))
    start = np.asarray(stair.start)
    run = (stair.riser_count - 1) * stair.tread_depth_m
    pitch = stair.riser_height_m / stair.tread_depth_m
    xyz = points.xyz
    s = (xyz[:, :2] - start) @ d
    t = (xyz[:, :2] - start) @ n
    nosing = stair.from_z_m + stair.riser_height_m + s * pitch  # the line over the step edges
    along = (s >= 0.1 * run) & (s <= 0.9 * run)
    half = stair.width_m / 2.0
    under = along & (np.abs(t) <= 0.8 * half) & np.isin(points.codes, (STAIRS, 101)) & (xyz[:, 2] > stair.from_z_m + 0.05)
    under &= xyz[:, 2] < nosing - stair.riser_height_m - SOFFIT_MIN_GAP_M
    if under.sum() >= 30:
        gap = float(np.median(nosing[under] - xyz[under, 2]))
        waist = gap / math.sqrt(1.0 + pitch * pitch)
        fit = np.polyfit(s[under], xyz[under, 2], 1)[0] if np.ptp(s[under]) > 0.3 * run else float("nan")
        if 0.08 <= waist <= 0.5 and abs(fit - pitch) <= 0.3 * pitch:
            stair.waist_m, stair.waist_measured = round(waist, 3), True
    stair.evidence["soffit_points"] = int(under.sum())
    stations = np.arange(0.0, run, 0.25)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        near = along & (np.abs(t - sign * half) <= 0.2) & (xyz[:, 2] > nosing - stair.riser_height_m) & (xyz[:, 2] < nosing + 1.5)
        walls = near & (points.codes == WALL_CODE)
        hit = np.unique(np.searchsorted(stations, s[walls], side="right") - 1) if walls.any() else np.array([], dtype=int)
        if len(stations) and len(hit) / len(stations) >= 0.5:
            continue  # a wall along this side
        rail = along & (np.abs(t - sign * half) <= 0.3) & (points.codes == RAILING_CODE) & (xyz[:, 2] > nosing) & (xyz[:, 2] < nosing + 1.5)
        if rail.sum() >= 20:
            height = float(np.clip(np.percentile(xyz[rail, 2] - nosing[rail], 95), 0.6, 1.3))
            stair.railings.append({"side": side, "height_m": round(height, 3), "measured": True})
        else:
            stair.railings.append({"side": side, "height_m": DEFAULT_RAILING_HEIGHT_M, "measured": False})


def points_in_stairs(stairs: list[Stair], xy: np.ndarray) -> np.ndarray:
    if not stairs or len(xy) == 0:
        return np.zeros(len(xy), dtype=bool)
    return contains(unary_union([stair.footprint for stair in stairs]), xy)
