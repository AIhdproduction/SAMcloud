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


# Raise when detect_levels can find other storeys in the same cloud: automatically detected storeys of an older version are
# detected again at the next export (samcloud.dxf.jobs.levels_redetect_reason). 2: storeys on slabs without floor-class points.
# 3: a gallery or a landing does not end a high room; stairs, landings and yards of a combined capture are no storeys.
# 4: ground outdoors that is only seen through a window or from a balcony is no storey (_indoor_floor_peaks).
LEVELS_DETECTOR_VERSION = 4
HIGH_ROOM_CELL_M = 0.25
HIGH_ROOM_SHARE = 0.5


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
    cameras: np.ndarray | None = None,
    progress: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> list[Level]:
    """Detect floors and ceilings; levels are named "1", "2", "3"... upward from the lowest floor.

    ``cameras``: camera centres (N, 3) in the frame of ``xyz``; with them ground outdoors is told from a storey
    (:func:`_indoor_floor_peaks`). Users can rename levels in the GUI.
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
    slab_floors: list[tuple[float, int, float]] = []
    if not fallback:
        detected = floor_peaks
        floor_peaks = _indoor_floor_peaks(points, classes, detected, cameras, settings)
        slab_floors = _slab_floor_peaks(points, classes, floor_peaks, ceiling_peaks, settings, cancel)
        if not floor_peaks and not slab_floors:  # nothing else is a storey: keep what was found
            floor_peaks = detected
            slab_floors = _slab_floor_peaks(points, classes, floor_peaks, ceiling_peaks, settings, cancel)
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
        if ceiling is not None:  # own ceiling not seen: this is the one of the storey above
            ceiling = min((z for z, _, _ in floor_peaks if settings.min_floor_to_ceiling <= z - floor and z < ceiling
                           and not _high_room(points, classes, floor, z, ceiling, settings)), default=ceiling)
        confidence = min(1.0, prominence / max(settings.min_prominence * 4.0, 1.0))
        if ceiling is not None:
            confidence = min(1.0, confidence + 0.2)
        point_count = int(np.count_nonzero(np.abs(floor_z - floor) <= settings.floor_point_tolerance))
        level_reason = reason
        if fallback:
            point_count = int(np.count_nonzero(np.abs(points[:, 2] - floor) <= settings.floor_point_tolerance))
        elif any(floor == slab[0] for slab in slab_floors):
            point_count = int(np.count_nonzero(~np.isin(classes, NO_GEOMETRIC_FLOOR_CLASSES)
                                               & (np.abs(points[:, 2] - floor) <= settings.floor_point_tolerance)))
            level_reason = ("Floor inferred from a slab: no floor-class points, a horizontal surface of other classes (unclassified, "
                            "stairs, mislabelled wall) above a ceiling.")
        levels.append(Level(f"level_{index + 1}", "", floor, ceiling, point_count, confidence, fallback, level_reason))
    result = _name_levels(levels)
    report_progress(progress, 1.0, "Level detection complete")
    return result


GROUND_CELL_M = 0.25
GROUND_COVERED_SHARE = 0.25  # of a floor; storeys measure 0.38 (few pictures look up) to 1, ground seen from a balcony 0
GROUND_ENCLOSED_SHARE = 0.5  # of the edge of a floor along walls: a room, not a garden along a house or a fence
GROUND_FACADE_M = (3.5, 6.0)  # a wall that goes on up here above the ground is a facade, not the wall of a room
CAMERA_HEIGHT_M = (0.3, 2.6)  # above the floor it stands on: held low, on a pole
CAMERA_REACH_M = 1.0  # the floor right under a 360 degree camera is often not reconstructed
CAMERAS_ON_STOREY = 3
CAMERAS_IN_CLOUD_SHARE = 0.5


def _indoor_floor_peaks(
    points: np.ndarray, classes: np.ndarray, floor_peaks: list[tuple[float, int, float]], cameras: np.ndarray | None,
    settings: LevelsConfig,
) -> list[tuple[float, int, float]]:
    """``floor_peaks`` without the ground outdoors that was only seen from a storey (through a window, from a balcony).

    One sign of an interior keeps a floor: somebody stood on it with the camera, something lies over it (a ceiling or the
    floor of another storey), or walls of room height run along most of its edge. Without cameras in the frame of the cloud
    it is unknown where somebody stood, and every floor is kept."""
    if cameras is None or not floor_peaks:
        return floor_peaks
    centres = np.asarray(cameras, dtype=np.float64).reshape(-1, 3)
    centres = np.unique(np.round(centres[np.isfinite(centres).all(axis=1)], 2), axis=0)  # the views of one panorama are one place
    low, high = points.min(axis=0), points.max(axis=0)
    if not len(centres) or float(((centres >= low) & (centres <= high)).all(axis=1).mean()) < CAMERAS_IN_CLOUD_SHARE:
        return floor_peaks

    from scipy.ndimage import binary_dilation, binary_fill_holes
    from scipy.spatial import cKDTree

    z = points[:, 2]
    cells = np.floor((points[:, :2] - low[:2]) / GROUND_CELL_M).astype(np.int64) + 1
    shape = tuple(cells.max(axis=0) + 2)

    def raster(mask: np.ndarray) -> np.ndarray:
        grid = np.zeros(shape, dtype=bool)
        grid[cells[mask, 0], cells[mask, 1]] = True
        return grid

    band = max(settings.floor_point_tolerance, settings.bin_size) * 2.0
    floors = [raster((classes == 102) & (np.abs(z - peak[0]) <= band)) for peak in floor_peaks]

    # every camera stands on the highest floor under it
    standing = np.full(len(centres), -1)
    for index in np.argsort([peak[0] for peak in floor_peaks]):
        places = (np.argwhere(floors[index]) - 0.5) * GROUND_CELL_M + low[:2]
        height = centres[:, 2] - floor_peaks[index][0]
        near = (height >= CAMERA_HEIGHT_M[0]) & (height <= CAMERA_HEIGHT_M[1])
        if len(places) and near.any():
            near[near] = cKDTree(places).query(centres[near, :2])[0] <= CAMERA_REACH_M
            standing[near] = index

    def interior(index: int) -> bool:
        if int((standing == index).sum()) >= CAMERAS_ON_STOREY:
            return True
        floor, height = floors[index], z - floor_peaks[index][0]
        covered = raster(np.isin(classes, NO_GEOMETRIC_FLOOR_CLASSES) & (height > settings.min_floor_to_ceiling))
        if float(covered[floor].mean()) >= GROUND_COVERED_SHARE:
            return True
        body = binary_fill_holes(binary_dilation(floor, np.ones((3, 3))))
        edge = body & binary_dilation(~body, np.ones((3, 3)))
        walls = classes == WALL_CLASS
        room = raster(walls & (height > 0.3) & (height < settings.min_floor_to_ceiling))
        room &= ~binary_dilation(raster(walls & (height > GROUND_FACADE_M[0]) & (height < GROUND_FACADE_M[1])))
        return float(binary_dilation(room, np.ones((3, 3)))[edge].mean()) >= GROUND_ENCLOSED_SHARE

    return [peak for index, peak in enumerate(floor_peaks) if not floors[index].any() or interior(index)]


def _high_room(points: np.ndarray, classes: np.ndarray, floor: float, above: float, ceiling: float, settings: LevelsConfig) -> bool:
    """Is the floor at ``above`` only a gallery or a landing under ``ceiling``?  Then the ceiling spans most of the floor
    where nothing lies between; over a storey floor, also one with a void, it does not."""
    def cells(height: float, code: int) -> set[tuple[int, int]]:
        near = np.abs(points[:, 2] - height) <= settings.floor_point_tolerance
        own = near & (classes == code)
        chosen = own if own.any() else near & ~np.isin(classes, NO_GEOMETRIC_FLOOR_CLASSES)
        return set(map(tuple, np.unique(np.floor(points[chosen, :2] / HIGH_ROOM_CELL_M).astype(np.int64), axis=0).tolist()))

    below = cells(floor, 102)
    return len((below & cells(ceiling, 101)) - cells(above, 102)) >= HIGH_ROOM_SHARE * max(len(below), 1)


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
    small landing under the roof of the open shaft); it is kept when stairs lead up to it from the storey below
    (:func:`_stairs_reach`) and it continues the storey stack: it sits on the slab over that storey's ceiling (the
    nearest ceiling peak a storey height above its floor, ``fake_floor_above_ceiling_m`` .. ``max_slab_thickness_m``
    below the candidate) or keeps a regular storey sequence (storey height of the two floors below
    +- ``storey_sequence_tolerance_m``). A gallery in a single high room has no stairs up to it."""
    if not settings.slab_floor_classes or not ceiling_peaks:
        return []
    candidates = np.isin(classes, settings.slab_floor_classes)
    values = points[candidates, 2]
    ceilings = [z for z, _, _ in ceiling_peaks]
    known = [z for z, _, _ in floor_peaks]
    found: list[tuple[float, int, float]] = []
    surfaces = ~np.isin(classes, NO_GEOMETRIC_FLOOR_CLASSES)
    pool = [(peak, candidates) for peak in _surface_peaks(values, settings, cancel=cancel)]
    pool += [(peak, surfaces) for peak in _surface_peaks(points[surfaces, 2], settings, cancel=cancel)
             if _large_floor_surface(points, classes, surfaces, peak[0], ceilings, known, settings)]
    pending: list[tuple[tuple[float, int, float], bool]] = []  # (peak, storey ceiling lies over the slab), strongest first
    for peak, mask in sorted(pool, key=lambda item: -item[0][1]):
        z = peak[0]
        on_slab = any(settings.fake_floor_above_ceiling_m < z - ceiling <= settings.max_slab_thickness_m for ceiling in ceilings)
        above = [ceiling for ceiling in ceilings if settings.min_floor_to_ceiling <= ceiling - z <= settings.max_floor_to_ceiling]
        if not (on_slab and above and all(abs(z - other) >= settings.min_floor_to_ceiling for other in known)):
            continue
        below = [ceiling for ceiling in ceilings if settings.fake_floor_above_ceiling_m < z - ceiling <= settings.max_slab_thickness_m]
        pending.append((peak, _ceiling_over_slab(points, classes, mask, z, below, min(above), settings) >= settings.slab_ceiling_overlap))
    stairs = np.sort(points[classes == STAIRS_CLASS, 2])

    def continues_stack(z: float) -> bool:
        lower = sorted(other for other in known if other < z)
        if not lower:
            return False
        storey_ceiling = min((ceiling for ceiling in ceilings
                              if settings.min_floor_to_ceiling <= ceiling - lower[-1] <= settings.max_floor_to_ceiling), default=None)
        on_storey = storey_ceiling is not None and (
            settings.fake_floor_above_ceiling_m < z - storey_ceiling <= settings.max_slab_thickness_m)
        regular = len(lower) >= 2 and abs((z - lower[-1]) - (lower[-1] - lower[-2])) <= settings.storey_sequence_tolerance_m
        return (on_storey or regular) and _stairs_reach(stairs, lower[-1], z, settings.bin_size)

    def acceptable(peak: tuple[float, int, float], covered: bool) -> bool:
        return all(abs(peak[0] - other) >= settings.min_floor_to_ceiling for other in known) and (covered or continues_stack(peak[0]))

    # Strongest first (a stair step just below the top landing loses to the landing), retried after every accepted storey:
    # an accepted storey confirms the stack for the next one up.
    while (accepted := next((item for item in pending if acceptable(*item)), None)) is not None:
        found.append(accepted[0])
        known.append(accepted[0][0])
        pending.remove(accepted)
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


WALL_CLASS = 100  # LAS code of the wall class (config/classes.json)
STAIRS_CLASS = 105  # LAS code of the stairs class (config/classes.json)
NO_GEOMETRIC_FLOOR_CLASSES = (101, 102)  # ceilings are no floors; floor-class peaks are storeys already
SURFACE_CELL_M = 0.5  # plan cells of the large-surface test; a storey floor spans many, a shelf or table top few
FLOOR_SURFACE_FOOTPRINT_SHARE = 0.4  # a storey floor covers a large part of the storey below; landings, table / shelf tops do not
FLOOR_SURFACE_CEILING_SUPPORT = 0.5  # ... and lies over that storey's ceiling in most of its cells (a slab, not a gallery edge)


def _large_floor_surface(
    points: np.ndarray, classes: np.ndarray, surfaces: np.ndarray, z: float, ceilings: list[float], floors: list[float],
    settings: LevelsConfig,
) -> bool:
    """A floor seen with another class (a storey floor labelled wall / unclassified): the points of ``surfaces`` at ``z``
    form a horizontal surface (a plan cell is horizontal when it holds more points within ``floor_point_tolerance`` of z
    than in the bands just above and below: a wall crossing z holds twice as many there) on the slab over a lower
    storey's ceiling peak, covering ``FLOOR_SURFACE_FOOTPRINT_SHARE`` of that storey (cells of its ceiling and floor)
    with that ceiling under ``FLOOR_SURFACE_CEILING_SUPPORT`` of its cells (one cell of reach)."""
    from scipy.ndimage import binary_dilation

    band = settings.floor_point_tolerance
    below = [ceiling for ceiling in ceilings if settings.fake_floor_above_ceiling_m < z - ceiling <= settings.max_slab_thickness_m]
    if not below:
        return False
    dz = np.abs(points[:, 2] - z)
    inside, beside = _cell_counts(points[surfaces & (dz <= band), :2]), _cell_counts(points[surfaces & (dz > band) & (dz <= 3 * band), :2])
    flat = {cell for cell, count in inside.items() if count > beside.get(cell, 0)}
    if not flat:
        return False
    ceiling = max(below)
    under = set(_cell_counts(points[(classes == 101) & (np.abs(points[:, 2] - ceiling) <= band), :2]))
    storey_floor = max((floor for floor in floors if settings.min_floor_to_ceiling <= ceiling - floor <= settings.max_floor_to_ceiling), default=None)
    footprint = under | (set() if storey_floor is None else set(_cell_counts(points[
        np.isin(classes, (102, *settings.slab_floor_classes)) & (np.abs(points[:, 2] - storey_floor) <= band), :2])))
    if not under or len(flat) < FLOOR_SURFACE_FOOTPRINT_SHARE * len(footprint):
        return False
    lo = np.min(np.array(list(flat | under)), axis=0) - 1
    grid = np.zeros(tuple(np.max(np.array(list(flat | under)), axis=0) - lo + 2), dtype=bool)
    for x, y in under:
        grid[x - lo[0], y - lo[1]] = True
    grid = binary_dilation(grid)
    return float(np.mean([grid[x - lo[0], y - lo[1]] for x, y in flat])) >= FLOOR_SURFACE_CEILING_SUPPORT


def _cell_counts(xy: np.ndarray) -> dict[tuple[int, int], int]:
    if len(xy) == 0:
        return {}
    cells, counts = np.unique(np.floor(xy / SURFACE_CELL_M).astype(np.int64), axis=0, return_counts=True)
    return {(int(x), int(y)): int(count) for (x, y), count in zip(cells, counts)}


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
