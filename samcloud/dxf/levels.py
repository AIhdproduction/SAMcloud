# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor floor and ceiling peak detection with deterministic level naming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN

from samcloud.dxf.cancel import CancelToken, ProgressCallback, check_cancel, report_progress
from samcloud.dxf.config import DxfExportConfig, LevelsConfig, load_dxf_config


@dataclass(frozen=True, slots=True)
class Level:
    """Detected indoor storey represented by its floor and optional ceiling elevation."""

    id: str
    name: str
    floor_z: float
    ceiling_z: float | None
    point_count: int
    confidence: float
    low_confidence: bool
    reason: str | None = None


def detect_levels(
    xyz: np.ndarray,
    classification: np.ndarray,
    *,
    config: DxfExportConfig | LevelsConfig | None = None,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> list[Level]:
    """Detect floors and ceilings; levels are named "1", "2", "3"... upward from the lowest floor.

    Users can rename levels in the GUI.
    """
    points, classes = _validate_cloud(xyz, classification)
    settings = _levels_settings(config)
    floor_z = points[classes == 102, 2]
    ceiling_z = points[classes == 101, 2]
    fallback = len(floor_z) == 0
    check_cancel(cancel)
    report_progress(progress, 0.05, "Detecting floor and ceiling surfaces")
    if fallback:
        floor_peaks = _surface_peaks(points[:, 2], settings, progress=progress, cancel=cancel)
        if len(ceiling_z):
            ceiling_peaks = _surface_peaks(ceiling_z, settings, progress=progress, cancel=cancel)
            floor_peaks = [peak for peak in floor_peaks if all(abs(peak[0] - ceiling[0]) > settings.bin_size for ceiling in ceiling_peaks)]
        else:
            ceiling_peaks = []
        reason = "No floor-class points were available; levels were inferred from all horizontal surface peaks."
    else:
        floor_peaks = _surface_peaks(floor_z, settings, progress=progress, cancel=cancel)
        ceiling_peaks = _surface_peaks(ceiling_z, settings, progress=progress, cancel=cancel)
        reason = None
    slab_floors = _slab_floor_peaks(points, classes, floor_peaks, ceiling_peaks, settings, cancel) if not fallback else []
    floor_peaks = floor_peaks + slab_floors
    report_progress(progress, 0.65, "Matching floors and ceilings")
    floor_peaks.sort()
    ceilings = {
        floor: min((z for z, _, _ in ceiling_peaks if settings.min_floor_to_ceiling <= z - floor <= settings.max_floor_to_ceiling),
                   default=None)
        for floor, _, _ in floor_peaks
    }
    floor_peaks = _drop_floors_at_ceilings(floor_peaks, ceilings, settings)
    levels: list[Level] = []
    for index, (floor, _peak_count, prominence) in enumerate(floor_peaks):
        check_cancel(cancel)
        ceiling = ceilings[floor]
        confidence = min(1.0, prominence / max(settings.min_prominence * 4.0, 1.0))
        if ceiling is not None:
            confidence = min(1.0, confidence + 0.2)
        point_count = int(np.count_nonzero(np.abs(floor_z - floor) <= settings.floor_point_tolerance))
        level_reason = reason
        if fallback:
            point_count = int(np.count_nonzero(np.abs(points[:, 2] - floor) <= settings.floor_point_tolerance))
        elif any(floor == slab[0] for slab in slab_floors):
            point_count = int(np.count_nonzero(np.isin(classes, settings.slab_floor_classes)
                                               & (np.abs(points[:, 2] - floor) <= settings.floor_point_tolerance)))
            level_reason = "Floor inferred from a slab: no floor-class points, horizontal unclassified / stairs points above a ceiling."
        levels.append(Level(f"level_{index + 1}", "", floor, ceiling, point_count, confidence, fallback, level_reason))
    result = _name_levels(levels)
    report_progress(progress, 1.0, "Level detection complete")
    return result


def _slab_floor_peaks(
    points: np.ndarray, classes: np.ndarray, floor_peaks: list[tuple[float, int, float]],
    ceiling_peaks: list[tuple[float, int, float]], settings: LevelsConfig, cancel: CancelToken | None,
) -> list[tuple[float, int, float]]:
    """Floors of storeys whose floor points carry another class (stairwell landings, upper floors): horizontal peaks of
    ``slab_floor_classes`` on a slab above a ceiling peak, with a ceiling a storey height above, at least
    ``min_floor_to_ceiling`` from every other floor (strongest first, so half landings next to a storey drop out).

    The storey ceiling above (the nearest ceiling peak a storey height up) must lie over the slab: at least
    ``slab_ceiling_overlap`` of its plan cells over the candidate or the ceiling below it. A gallery or loft bed in a
    high room fails: the room ceiling spans the open part of the room too. So does the top storey of a stairwell (a
    small landing under the roof of the open shaft); it is kept when it continues a regular storey sequence (two
    confirmed floors below, its height above the upper one within ``storey_sequence_tolerance_m`` of their storey
    height) and stairs lead up to it (:func:`_stairs_reach`). A gallery in a single high room has no such sequence."""
    if not settings.slab_floor_classes or not ceiling_peaks:
        return []
    candidates = np.isin(classes, settings.slab_floor_classes)
    values = points[candidates, 2]
    ceilings = [z for z, _, _ in ceiling_peaks]
    known = [z for z, _, _ in floor_peaks]
    found: list[tuple[float, int, float]] = []
    deferred: list[tuple[float, int, float]] = []
    for peak in sorted(_surface_peaks(values, settings, cancel=cancel), key=lambda item: -item[1]):
        z = peak[0]
        on_slab = any(settings.fake_floor_above_ceiling_m < z - ceiling <= settings.max_slab_thickness_m for ceiling in ceilings)
        above = [ceiling for ceiling in ceilings if settings.min_floor_to_ceiling <= ceiling - z <= settings.max_floor_to_ceiling]
        if not (on_slab and above and all(abs(z - other) >= settings.min_floor_to_ceiling for other in known)):
            continue
        below = [ceiling for ceiling in ceilings if settings.fake_floor_above_ceiling_m < z - ceiling <= settings.max_slab_thickness_m]
        if _ceiling_over_slab(points, classes, candidates, z, below, min(above), settings) >= settings.slab_ceiling_overlap:
            found.append(peak)
            known.append(z)
        else:
            deferred.append(peak)
    stairs = np.sort(points[classes == STAIRS_CLASS, 2])
    for peak in sorted(deferred):  # bottom up: an accepted storey confirms the sequence for the next one
        z = peak[0]
        lower = sorted(other for other in known if other < z)
        if not all(abs(z - other) >= settings.min_floor_to_ceiling for other in known) or len(lower) < 2:
            continue
        regular = abs((z - lower[-1]) - (lower[-1] - lower[-2])) <= settings.storey_sequence_tolerance_m
        if regular and _stairs_reach(stairs, lower[-1], z, settings.bin_size):
            found.append(peak)
            known.append(z)
    return found


def _stairs_reach(stairs_z: np.ndarray, floor_z: float, target_z: float, bin_size: float, reach: float = 0.3) -> bool:
    """Stairs lead from the floor at ``floor_z`` to ``target_z``: stair points start within 0.5 m above the floor, end
    within ``reach`` of the target and fill at least half of the 0.25 m height bands between (flights between landings
    are often thinly reconstructed or labelled otherwise)."""
    inside = stairs_z[(stairs_z >= floor_z - reach) & (stairs_z <= target_z + reach)]
    if len(inside) == 0 or inside[0] > floor_z + 0.5 or inside[-1] < target_z - reach:
        return False
    edges = np.arange(floor_z, target_z, max(0.25, bin_size))
    if len(edges) < 2:
        return True
    counts, _ = np.histogram(inside, bins=edges)
    return float((counts > 0).mean()) >= 0.5


STAIRS_CLASS = 105  # LAS code of the stairs class (config/classes.json)


def _ceiling_over_slab(
    points: np.ndarray, classes: np.ndarray, candidates: np.ndarray, slab_z: float, below: list[float], upper: float,
    settings: LevelsConfig, cell: float = 0.25, reach_cells: int = 2,
) -> float:
    """Share of the plan cells of the ceiling at ``upper`` that lie within ``reach_cells`` of the slab candidate or of the
    ceilings ``below`` it (1.0 without upper ceiling points)."""
    from scipy.ndimage import binary_dilation

    tolerance = settings.bin_size
    ceiling = classes == 101
    slab = candidates & (np.abs(points[:, 2] - slab_z) <= tolerance)
    for z in below:
        slab |= ceiling & (np.abs(points[:, 2] - z) <= tolerance)
    top = ceiling & (np.abs(points[:, 2] - upper) <= tolerance)
    if not top.any() or not slab.any():
        return 1.0 if not top.any() else 0.0
    origin = points[:, :2].min(axis=0)
    cells = np.floor((points[:, :2] - origin) / cell).astype(np.int64)
    shape = tuple(cells.max(axis=0) + 1)
    under = np.zeros(shape, dtype=bool)
    under[cells[slab, 0], cells[slab, 1]] = True
    under = binary_dilation(under, iterations=reach_cells)
    top_cells = np.unique(cells[top], axis=0)
    return float(under[top_cells[:, 0], top_cells[:, 1]].mean())


def _drop_floors_at_ceilings(
    floor_peaks: list[tuple[float, int, float]], ceilings: dict[float, float | None], settings: LevelsConfig,
) -> list[tuple[float, int, float]]:
    """Discard ceiling reflections while keeping thin slabs with a separate upper ceiling."""
    below = settings.fake_floor_below_ceiling_m
    above = settings.fake_floor_above_ceiling_m
    if below <= 0.0 and above <= 0.0:
        return floor_peaks

    # The floors are ordered from bottom to top. A reflection and an actual floor can match the same upper ceiling.
    highest_floor = {ceilings[floor]: floor for floor, _, _ in floor_peaks}
    kept: list[tuple[float, int, float]] = []
    kept_ceilings: list[float] = []
    for peak in floor_peaks:
        floor = peak[0]
        ceiling = ceilings[floor]
        nearby = [z for z in kept_ceilings if z - below <= floor <= z + above]
        if nearby and (floor < max(nearby) or ceiling is None or highest_floor[ceiling] != floor):
            continue
        kept.append(peak)
        if ceiling is not None:
            kept_ceilings.append(ceiling)
    return kept


def assign_stairs(
    levels: Iterable[Level],
    stair_points: np.ndarray,
    *,
    config: DxfExportConfig | LevelsConfig | None = None,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> dict[int, str]:
    """Assign each DBSCAN stair cluster to the level at or below its lowest point.

    The points are clustered per storey band (floor of a level up to the next floor): in a stairwell all flights touch
    at the landings and would form one cluster of the lowest level; per band each flight goes to the storey it leaves."""
    selected = sorted(levels, key=lambda level: level.floor_z)
    points = np.asarray(stair_points, dtype=np.float64)
    check_cancel(cancel)
    if points.size == 0:
        return {}
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Stair points must have shape (N, 3)")
    if not selected:
        return {}
    settings = _levels_settings(config)
    report_progress(progress, 0.1, "Clustering stairs")
    floors = np.array([level.floor_z for level in selected])
    band = np.clip(np.searchsorted(floors, points[:, 2] + settings.bin_size, side="right") - 1, 0, len(floors) - 1)
    labels = np.full(len(points), -1, dtype=np.int64)
    for value in np.unique(band):
        check_cancel(cancel)
        members = np.flatnonzero(band == value)
        local = DBSCAN(eps=settings.stair_cluster_eps, min_samples=settings.stair_cluster_min_samples).fit_predict(points[members])
        found = local >= 0
        labels[members[found]] = local[found] + labels.max() + 1
    check_cancel(cancel)
    result: dict[int, str] = {}
    for label in sorted(set(int(value) for value in labels if value >= 0)):
        check_cancel(cancel)
        lowest = float(points[labels == label, 2].min())
        below = [level for level in selected if level.floor_z <= lowest + settings.bin_size]
        target = below[-1] if below else selected[0]
        result[label] = target.id
    report_progress(progress, 1.0, "Stair assignment complete")
    return result


def _surface_peaks(
    values: np.ndarray,
    settings: LevelsConfig,
    *,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> list[tuple[float, int, float]]:
    """Find horizontal-surface peaks while observing cancellation requests."""
    check_cancel(cancel)
    if len(values) == 0:
        return []
    lower = float(np.min(values)) - settings.bin_size / 2.0
    upper = float(np.max(values)) + settings.bin_size / 2.0
    edges = np.arange(lower, upper + settings.bin_size, settings.bin_size)
    if len(edges) < 3:
        edges = np.array([lower, lower + settings.bin_size, lower + 2 * settings.bin_size])
    counts, edges = np.histogram(values, bins=edges)
    check_cancel(cancel)
    report_progress(progress, 0.3, "Smoothing surface-height histogram")
    smooth = gaussian_filter1d(counts.astype(np.float64), settings.gaussian_sigma)
    check_cancel(cancel)
    padded = np.pad(smooth, 1, mode="constant")
    padded_indices, details = find_peaks(padded, height=settings.min_point_count, prominence=settings.min_prominence)
    valid = (padded_indices > 0) & (padded_indices <= len(smooth))
    indices = padded_indices[valid] - 1
    centres = (edges[:-1] + edges[1:]) / 2.0
    prominences = np.asarray(details["prominences"])[valid]
    check_cancel(cancel)
    return [(float(centres[index]), int(counts[index]), float(prominences[position])) for position, index in enumerate(indices)]


def _name_levels(levels: list[Level]) -> list[Level]:
    if not levels:
        return []
    ordered = sorted(levels, key=lambda level: level.floor_z)
    named: list[Level] = []
    for index, level in enumerate(ordered):
        name = str(index + 1)
        named.append(Level(level.id, name, level.floor_z, level.ceiling_z, level.point_count, level.confidence, level.low_confidence, level.reason))
    return named


def _validate_cloud(xyz: np.ndarray, classification: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(xyz, dtype=np.float64)
    classes = np.asarray(classification, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(classes):
        raise ValueError("XYZ points must have shape (N, 3) and match classification length")
    return points, classes


def _levels_settings(config: DxfExportConfig | LevelsConfig | None) -> LevelsConfig:
    if config is None:
        return load_dxf_config().levels
    return config.levels if isinstance(config, DxfExportConfig) else config
