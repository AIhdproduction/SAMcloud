# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Winding, round and spiral stairs of a scan, from the level surfaces themselves.

The straight flights are read strip by strip (:mod:`samcloud.scan_cad.stairs`); a stair that turns shows its treads as level
patches, each one riser above the last and beside it.  The front edge of every tread (nosing) gives the shape:

* all nosings point at one centre and the outside keeps its distance from it: a round stair (``arc``), even steps;
* else winders: the nosings of a turn meet in a newel, straight parts run on beside it, the outside is the rectangular well
  (or, where that does not fit, the measured outline).

A stair whose nosings stay parallel is none of this module's.  Treads nobody saw follow the pattern of the others and are listed
in ``evidence["treads_assumed"]``.  Metres, heights above the storey floor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from samcloud.ortho.vector.structure.common import FLOOR, STAIRS, LevelPoints, StructureSettings
from samcloud.ortho.vector.structure.stairs import Stair

CELL_M = 0.025
SAME_LEVEL_M = 0.015  # neighbouring cells of one tread
FLAT_M = 0.06  # height range of one tread ...
LEVEL_SHARE = 0.6  # ... for this much of its cells
HEAD_M = 0.60  # a surface this close below another one is its underside
LAYERS = 3
WALL_BINS = 5  # of 0.10 m above a tread: points in all but one of them are a wall (a riser fills two)
CONTACT_M = 0.18  # nosing shadow between two treads
MIN_PATCH_M2 = 0.012
LANDING_RADIUS_M = 0.40  # a disc this large fits on no tread
MIN_TREADS = 4  # seen, for a stair that turns
MIN_TURN_DEG = 40.0
NOSING_LENGTH_M = 0.22
NOSING_RMS_M = 0.025
MEET_M = 0.08  # the nosings of a round stair pass its centre this close
PARALLEL_DEG = 8.0
SQUARE_DEG = 20.0  # the first and last edge of a turn this close to an axis are square to it
ROUND_M = 0.045  # spread of the outer radius of a round stair
UNSEEN_AT_END = 3
HIDDEN, HIDDEN_M = 3, 0.50  # steps in a row that nobody saw inside a stair, and the way over them
SPINDLE_M = 0.30
ALONG_SIDE = 0.35  # sine of 20 degrees: an edge almost along a side ends in the corner, not somewhere on that side
LEVEL_BAND_M = 0.03  # points this close to the known height of a tread are on it
WIDEST = 3.0  # a level surface with this many times the area of a usual tread is a shelf or a floor
SEEN_SHARE = 0.10  # of a tread with points at its height; below, the tread is assumed
BETTER_BY = 0.10  # share of the tread surface a turning stair must explain beyond the straight one


@dataclass(slots=True)
class _Surface:
    """Level patches around one cluster of stair points."""

    xy: np.ndarray  # cell centres
    z: np.ndarray
    patch: np.ndarray  # number of the patch, -1: none
    big: set[int]  # floors and landings
    height: dict[int, float]
    solid: _Solid


@dataclass(slots=True)
class _Nosing:
    point: np.ndarray
    along: np.ndarray  # unit vector of the edge
    up: np.ndarray  # unit vector of travel
    points: np.ndarray


@dataclass(slots=True)
class _Run:
    riser: float
    treads: dict[int, np.ndarray]  # tread number -> cells
    nosings: dict[int, _Nosing]
    count: int  # risers
    from_z: float
    to_z: float
    landing_z: float | None = None
    open: dict[int, np.ndarray] = field(default_factory=dict)  # cells of the treads without what is level behind a wall


def detect_winding_stairs(points: LevelPoints, settings: StructureSettings, straight: list[Stair], top_m: float) -> tuple[list[Stair], list[Stair]]:
    """(stairs that turn, straight flights they replace)."""
    used = points.mask((FLOOR, STAIRS)) & (points.xyz[:, 2] >= -0.10) & (points.xyz[:, 2] <= top_m + 0.06)
    found: list[Stair] = []
    for surface in _surfaces(points.xyz[used], points.codes[used] == STAIRS, points.xyz, settings):
        for run in _runs(surface, settings, top_m):
            stair, cells, z = _shape(run)
            whole = _completed(run, points.xyz, surface.solid)
            if whole is not None:  # with what lies under a board or carries another class
                other, more, high = _shape(whole)
                if other is not None and (stair is None or explained(other, more, high) >= explained(stair, more, high) + BETTER_BY):
                    stair, cells, z = other, more, high
            if stair is None:
                continue
            stair.evidence["treads_fit"] = round(explained(stair, cells, z), 3)
            best = max((explained(other, cells, z) for other in straight if _same_place(other, stair)), default=0.0)
            if stair.evidence["treads_fit"] < max(0.5, best + BETTER_BY):
                continue
            stair.confidence = stair.evidence["treads_fit"]
            found.append(stair)
    found.sort(key=lambda stair: -stair.footprint.area)
    kept: list[Stair] = []
    for stair in found:
        if all(stair.footprint.intersection(other.footprint).area < 0.3 * stair.footprint.area for other in kept):
            kept.append(stair)
    return kept, [other for other in straight if any(_same_place(other, stair) for stair in kept)]


def _shape(run: _Run) -> tuple[Stair | None, np.ndarray, np.ndarray]:
    """The stair of a run with the cells and heights of its treads."""
    z = np.concatenate([np.full(len(part), run.from_z + number * run.riser) for number, part in run.open.items()])
    return _round(run) or _winding(run), np.vstack(list(run.open.values())), z


def _same_place(flight: Stair, stair: Stair) -> bool:
    """The straight reading of the steps of ``stair``, also where it runs straight on after a few of them."""
    if min(flight.to_z_m, stair.to_z_m) - max(flight.from_z_m, stair.from_z_m) <= stair.riser_height_m:
        return False
    shared = flight.footprint.intersection(stair.footprint).area
    return shared > 0.3 * min(flight.footprint.area, stair.footprint.area) or shared > 0.1 and flight.evidence.get("steps_seen", 0) < 0.5 * flight.riser_count


def tread_rings(stair: Stair) -> list[Polygon]:
    if stair.treads:
        return [Polygon(ring) for ring in stair.treads]
    turn = math.radians(stair.direction_deg)
    ahead, left = np.asarray((math.cos(turn), math.sin(turn))), np.asarray((-math.sin(turn), math.cos(turn)))
    foot, depth, half = np.asarray(stair.start), stair.tread_depth_m, stair.width_m / 2
    return [Polygon([tuple(foot + ahead * s + left * t) for s, t in ((k * depth, -half), ((k + 1) * depth, -half), ((k + 1) * depth, half), (k * depth, half))])
            for k in range(stair.riser_count - 1)]


def explained(stair: Stair, xy: np.ndarray, z: np.ndarray, tolerance: float = 0.05) -> float:
    """Share of measured tread cells that lie on a tread of ``stair`` at their height."""
    hit = np.zeros(len(xy), dtype=bool)
    for number, ring in enumerate(tread_rings(stair), start=1):
        near = ~hit & (np.abs(z - stair.from_z_m - number * stair.riser_height_m) <= tolerance)
        hit[near] = shapely.contains_xy(ring, xy[near, 0], xy[near, 1])
    return float(hit.mean()) if len(hit) else 0.0


# ------------------------------------------------------------------------------------------------------------ level patches

def _surfaces(xyz: np.ndarray, stair: np.ndarray, everything: np.ndarray, settings: StructureSettings) -> list[_Surface]:
    if int(stair.sum()) < settings.stair_min_points:
        return []
    low = xyz[:, :2].min(axis=0) - 1.0
    coarse = np.floor((xyz[:, :2] - low) / 0.10).astype(np.int64)
    shape = tuple(coarse.max(axis=0) + 12)
    count = np.zeros(shape, dtype=np.int64)
    np.add.at(count, (coarse[stair, 0], coarse[stair, 1]), 1)
    labels, number = ndimage.label(ndimage.binary_dilation(count >= 3, iterations=2))
    result = []
    for label in range(1, number + 1):
        core = labels == label
        if (core & (count >= 3)).sum() * 0.01 < 0.5:  # square metres of steps
            continue
        near = ndimage.binary_dilation(core, iterations=9)
        part = near[coarse[:, 0], coarse[:, 1]]
        surface = _surface(xyz[part], everything)
        if surface is not None:
            result.append(surface)
    return result


def _surface(xyz: np.ndarray, everything: np.ndarray) -> _Surface | None:
    low = xyz[:, :2].min(axis=0)
    ij = np.floor((xyz[:, :2] - low) / CELL_M).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 1)
    top = np.full((LAYERS, *shape), np.nan)
    flat, z = np.ravel_multi_index(ij.T, shape), xyz[:, 2]
    for layer in range(LAYERS):  # from above: the walkable surfaces, their undersides left out
        if not len(z):
            break
        highest = np.full(shape[0] * shape[1], -np.inf)
        np.maximum.at(highest, flat, z)
        band = z >= highest[flat] - 0.03
        total, number = np.bincount(flat[band], z[band], len(highest)), np.bincount(flat[band], minlength=len(highest))
        with np.errstate(invalid="ignore"):
            top[layer] = np.where(number > 0, total / np.maximum(number, 1), np.nan).reshape(shape)
        rest = z < highest[flat] - HEAD_M
        flat, z = flat[rest], z[rest]
    valid = np.isfinite(top)
    if not valid.any():
        return None
    node = np.full(top.shape, -1, dtype=np.int64)
    node[valid] = np.arange(int(valid.sum()))
    rows, columns = [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(None), slice(0, shape[0] - di), slice(max(0, -dj), shape[1] - max(0, dj)))
        b = (slice(None), slice(di, shape[0]), slice(max(0, dj), shape[1] - max(0, -dj)))
        for first in range(LAYERS):
            for second in range(LAYERS):
                with np.errstate(invalid="ignore"):
                    same = np.abs(top[a][first] - top[b][second]) <= SAME_LEVEL_M
                rows.append(node[a][first][same])
                columns.append(node[b][second][same])
    row, column = np.concatenate(rows), np.concatenate(columns)
    size = int(valid.sum())
    _, patch = connected_components(coo_matrix((np.ones(len(row), dtype=np.int8), (row, column)), shape=(size, size)), directed=False)
    heights = top[valid]
    _, i, j = np.nonzero(valid)
    order = np.argsort(patch, kind="stable")
    big: set[int] = set()
    height: dict[int, float] = {}
    for group in np.split(order, np.flatnonzero(np.diff(patch[order])) + 1):
        name = int(patch[group[0]])
        if len(group) * CELL_M**2 < MIN_PATCH_M2:
            patch[group] = -1
            continue
        height[name] = float(np.median(heights[group]))
        if len(group) * CELL_M**2 > math.pi * LANDING_RADIUS_M**2 * 0.8:
            mask = np.zeros((int(np.ptp(i[group])) + 9, int(np.ptp(j[group])) + 9), dtype=bool)
            mask[i[group] - i[group].min() + 4, j[group] - j[group].min() + 4] = True
            if ndimage.distance_transform_edt(ndimage.binary_closing(mask, iterations=3)).max() * CELL_M >= LANDING_RADIUS_M:
                big.add(name)
                continue
        level = np.abs(heights[group] - height[name]) <= FLAT_M / 2
        patch[group[~level]] = -1  # a stringer or a riser face that hangs on to the tread
        if level.mean() < LEVEL_SHARE:  # a ramp, clutter
            patch[group] = -1
            del height[name]
    return _Surface(low + (np.column_stack((i, j)) + 0.5) * CELL_M, heights, patch, big, height, _Solid(everything, low, shape))


class _Solid:
    """Where the points stand on top of each other: a wall above a tread."""

    def __init__(self, xyz: np.ndarray, low: np.ndarray, shape: tuple[int, ...]) -> None:
        self.low, self.base = low, float(xyz[:, 2].min()) if len(xyz) else 0.0
        ij = np.floor((xyz[:, :2] - low) / CELL_M).astype(np.int64)
        here = (ij >= 0).all(axis=1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        level = np.floor((xyz[here, 2] - self.base) / 0.10).astype(np.int64)
        self.filled = np.zeros((*shape, int(level.max(initial=0)) + 1), dtype=bool)
        self.filled[ij[here, 0], ij[here, 1], level] = True

    def above(self, i: np.ndarray, j: np.ndarray, z: np.ndarray) -> np.ndarray:
        first = np.ceil((z + 0.05 - self.base) / 0.10).astype(np.int64)
        count = np.zeros(first.shape, dtype=np.int64)
        for level in (first + step for step in range(WALL_BINS)):
            known = (level >= 0) & (level < self.filled.shape[2]) & (i >= 0) & (i < self.filled.shape[0]) & (j >= 0) & (j < self.filled.shape[1])
            count += known & self.filled[np.where(known, i, 0), np.where(known, j, 0), np.where(known, level, 0)]
        return count >= WALL_BINS - 1

    def between(self, a: np.ndarray, b: np.ndarray, z: float) -> np.ndarray:
        """Whether a wall stands between the points ``a`` and ``b`` (row by row)."""
        result = np.zeros(len(a), dtype=bool)
        for share in np.linspace(0.0, 1.0, 2 + int(np.hypot(*(b - a).T).max(initial=0.0) / CELL_M)):
            i, j = np.floor((a + share * (b - a) - self.low) / CELL_M).astype(np.int64).T
            result |= self.above(i, j, np.full(len(a), z))
        return result


# ------------------------------------------------------------------------------------------------------------ runs of treads

def _runs(surface: _Surface, settings: StructureSettings, top_m: float) -> list[_Run]:
    """Patches one riser apart and beside each other, joined to runs of treads with the nosing between them."""
    steps = [name for name in surface.height if name not in surface.big]
    if len(steps) < MIN_TREADS:
        return []
    cells = {name: surface.xy[surface.patch == name] for name in surface.height}
    trees = {name: cKDTree(part) for name, part in cells.items()}
    boxes = {name: (part.min(axis=0) - CONTACT_M, part.max(axis=0) + CONTACT_M) for name, part in cells.items()}
    low_r, high_r = settings.stair_riser_m
    edges: list[tuple[int, int, int]] = []
    names = sorted(surface.height, key=surface.height.get)  # type: ignore[arg-type]
    for index, low in enumerate(names):
        for high in names[index + 1:]:
            rise = surface.height[high] - surface.height[low]
            if rise > high_r + 0.02:
                break
            if rise < low_r - 0.02 or low in surface.big and high in surface.big or (boxes[low][0] > boxes[high][1]).any() or (boxes[high][0] > boxes[low][1]).any():
                continue
            a, b = (low, high) if len(cells[low]) <= len(cells[high]) else (high, low)
            near = np.isfinite(trees[b].query(cells[a], distance_upper_bound=CONTACT_M)[0])
            if near.sum() * CELL_M >= 0.10:
                edges.append((low, high, int(near.sum())))
    links = [(steps.index(low), steps.index(high)) for low, high, _ in edges if low not in surface.big and high not in surface.big]
    if not links:
        return []

    def joined() -> np.ndarray:
        rows, columns = np.asarray(links).T
        return connected_components(coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(steps),) * 2), directed=False)[1]

    label = joined()
    height = np.asarray([surface.height[name] for name in steps])
    parts = [np.flatnonzero(label == number) for number in np.unique(label) if (label == number).sum() >= 2]
    for lower in parts:  # a few steps nobody saw part a stair in two; a landing between them does so for good
        for upper in parts:
            last, first = lower[height[lower].argmax()], upper[height[upper].argmin()]
            if not 1.5 * low_r <= height[first] - height[last] <= (HIDDEN + 1) * high_r:
                continue
            a, b = steps[last], steps[first]
            if np.min(trees[a].query(cells[b])[0]) > HIDDEN_M:
                continue
            if not any(height[last] < surface.height[name] < height[first] and np.min(trees[name].query(cells[a])[0]) <= HIDDEN_M for name in surface.big):
                links.append((last, first))
    label = joined()
    runs = []
    for number in np.unique(label):
        members = [steps[index] for index in np.flatnonzero(label == number)]
        if len(members) >= MIN_TREADS:
            run = _run(surface, cells, members, edges, settings, top_m)
            if run is not None:
                runs.append(run)
    return runs


def _run(surface: _Surface, cells: dict[int, np.ndarray], members: list[int], edges: list[tuple[int, int, int]], settings: StructureSettings, top_m: float) -> _Run | None:
    inside = set(members)
    rises = [(surface.height[high] - surface.height[low], weight) for low, high, weight in edges if low in inside and high in inside]
    values, weights = np.asarray(rises).T
    order = np.argsort(values)
    riser = float(values[order][np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)])
    z, size = np.asarray([surface.height[name] for name in members]), np.asarray([len(cells[name]) for name in members], dtype=float)
    phase = float(np.angle((size * np.exp(2j * np.pi * z / riser)).sum()) / (2 * np.pi) * riser)
    for _ in range(3):
        level = np.round((z - phase) / riser)
        good = np.abs(z - phase - level * riser) <= 0.2 * riser
        if good.sum() < MIN_TREADS or np.ptp(level[good]) < 2:
            return None
        riser, phase = (float(value) for value in np.polyfit(level[good], z[good], 1, w=np.sqrt(size[good])))
    if not settings.stair_riser_m[0] <= riser <= settings.stair_riser_m[1]:
        return None
    level = np.round((z - phase) / riser).astype(int)
    good = np.abs(z - phase - level * riser) <= 0.2 * riser
    treads: dict[int, np.ndarray] = {}
    for number in np.unique(level[good]):
        treads[int(number)] = np.vstack([cells[name] for name, at, ok in zip(members, level, good) if ok and at == number])
    numbers = sorted(treads)
    if len(numbers) < max(MIN_TREADS, settings.stair_min_level_share * (numbers[-1] - numbers[0] + 1)):
        return None

    # floors and landings at both ends
    below, above = _terminal(surface, edges, inside, treads, phase, riser, lower=True), _terminal(surface, edges, inside, treads, phase, riser, lower=False)
    first = numbers[0] - 1 if below is None else below[0]
    last = numbers[-1] + 1 if above is None else above[0]
    from_z, to_z = (phase + first * riser if below is None else below[1]), (phase + last * riser if above is None else above[1])
    # what lies on the floor before the first riser is no tread; a stair whose foot nobody saw starts from the floor
    if from_z <= 0.5 * riser or below is None and round(from_z / riser) <= UNSEEN_AT_END:
        first = int(round(-phase / riser))
        from_z = phase + first * riser  # as measured, like a straight flight; it meets the floors with even steps in the building
    if to_z >= top_m - 0.5 * riser or above is None and round((top_m - to_z) / riser) <= UNSEEN_AT_END:
        last = int(round((top_m - phase) / riser))
        to_z = phase + last * riser
    treads = {number - first: part for number, part in treads.items() if first < number < last}
    count = last - first
    if count < 3 or len(treads) < MIN_TREADS:
        return None
    nosings: dict[int, _Nosing] = {}
    sources = {**treads}
    if below is not None:
        sources[0] = below[2]
    if above is not None:
        sources[count] = above[2]
    for number in range(1, count + 1):
        if number - 1 in sources and number in sources:
            nosing = _nosing(sources[number - 1], sources[number])
            if nosing is not None:
                nosings[number] = nosing
    if len(nosings) < MIN_TREADS - 1:
        return None
    return _Run((to_z - from_z) / count, treads, nosings, count, from_z, to_z, to_z if above is not None and to_z < top_m - 0.5 * riser else None,
                _before_walls(surface.solid, treads, from_z, riser))


def _completed(run: _Run, xyz: np.ndarray, solid: _Solid) -> _Run | None:
    """The run with its poorly seen treads taken from all points at their heights: a board over the steps, stored things or
    another class hide them from the search from above."""
    usual = float(np.median([len(part) for part in run.treads.values()]))
    seen = np.asarray(sorted(number for number, part in run.open.items() if len(part) >= 0.5 * usual))
    if not len(seen):
        return None
    good = set(max(np.split(seen, np.flatnonzero(np.diff(seen) > 1) + 1), key=len).tolist())  # what follows a gap may be cut off too
    poor = [number for number in range(1, run.count) if number not in good]
    if not poor or len(good) < 3:
        return None
    around = np.vstack(list(run.treads.values()))
    low, high = around.min(axis=0) - 1.5, around.max(axis=0) + 1.5
    near = ((xyz[:, :2] > low) & (xyz[:, :2] < high)).all(axis=1) & (xyz[:, 2] > run.from_z) & (xyz[:, 2] < run.to_z + 0.2)
    ij, z = np.floor((xyz[near, :2] - low) / CELL_M).astype(np.int64), xyz[near, 2]
    shape = tuple(np.ceil((high - low) / CELL_M).astype(int) + 1)

    def filled(bottom: float, top: float) -> np.ndarray:
        mask, part = np.zeros(shape, dtype=bool), ij[(z >= bottom) & (z <= top)]
        mask[part[:, 0], part[:, 1]] = True
        return mask

    level: dict[int, np.ndarray] = {}
    wide: dict[int, np.ndarray] = {}
    for number in range(run.count, 0, -1):
        height = run.from_z + number * run.riser
        band, upright = filled(height - LEVEL_BAND_M, height + LEVEL_BAND_M), filled(height + 0.06, height + 0.10) & filled(height + 0.10, height + 0.14)
        plane = np.abs(z - height) <= 2 * LEVEL_BAND_M
        wide[number] = _wide(filled(height - 2 * LEVEL_BAND_M, height + 2 * LEVEL_BAND_M) & ~upright)
        if (on := plane & wide[number][ij[:, 0], ij[:, 1]]).any():  # only what stands out of that surface shows the tread
            plane = on & (np.abs(z - np.median(z[on])) <= FLAT_M / 3)
            clear = np.zeros(shape, dtype=bool)
            rest = (np.abs(z - height) <= LEVEL_BAND_M) & ~plane
            clear[ij[rest, 0], ij[rest, 1]] = True
            band &= clear
        level[number] = band & ndimage.binary_opening(ndimage.binary_closing(band & ~upright, np.ones((3, 3))), np.ones((4, 4)))  # no edges of boards
    treads = {number: run.treads[number] for number in good}
    for number in sorted(poor, key=lambda number: min(abs(number - other) for other in good)):  # from the seen steps outwards
        beside = [cKDTree(treads[other]) for other in (number - 1, number + 1) if other in treads]
        if not beside:
            continue
        parts, amount = ndimage.label(level[number] & ~level[number + 1], np.ones((3, 3)))  # below the next step: its underside
        found = []
        for name in range(1, amount + 1):
            cells = low + (np.argwhere(parts == name) + 0.5) * CELL_M
            if MIN_PATCH_M2 / CELL_M**2 <= len(cells) <= WIDEST * usual and any(
                    np.isfinite(tree.query(cells, distance_upper_bound=CONTACT_M)[0]).sum() * CELL_M >= 0.10 for tree in beside):
                found.append(cells)
        if found:
            treads[number] = np.vstack(found)
        elif number in run.treads:
            i, j = np.floor((run.treads[number] - low) / CELL_M).astype(np.int64).T
            if (own := run.treads[number][~wide[number][i, j]]).size:
                treads[number] = own
    nosings = dict(run.nosings)
    for number in {step for tread in poor for step in (tread, tread + 1)}:
        if number - 1 in treads and number in treads:
            nosing = _nosing(treads[number - 1], treads[number])
            nosings.pop(number, None)
            if nosing is not None:
                nosings[number] = nosing
    return replace(run, treads=treads, nosings=nosings, open=_before_walls(solid, treads, run.from_z, run.riser))


def _wide(mask: np.ndarray) -> np.ndarray:
    """The level surfaces in ``mask`` that a disc of ``LANDING_RADIUS_M`` fits on: a ceiling or a floor, no tread."""
    parts, _ = ndimage.label(ndimage.binary_opening(ndimage.binary_closing(mask, np.ones((3, 3))), np.ones((4, 4))))
    inside = ndimage.distance_transform_edt(np.pad(parts > 0, 1))[1:-1, 1:-1] * CELL_M >= LANDING_RADIUS_M
    return ndimage.binary_dilation(np.isin(parts, np.unique(parts[inside])), iterations=2)


def _before_walls(solid: _Solid, treads: dict[int, np.ndarray], from_z: float, riser: float) -> dict[int, np.ndarray]:
    """The treads, each as far as no wall stands between it and the tread before."""
    def seen(number: int, before: np.ndarray) -> np.ndarray:
        part = treads[number]
        return part[~solid.between(np.broadcast_to(np.median(before, axis=0), part.shape), part, from_z + number * riser)]

    result, numbers, least = dict(treads), sorted(treads), MIN_PATCH_M2 / CELL_M**2
    last, ended = numbers[0], False
    for index, number in enumerate(numbers[1:], start=1):
        part = seen(number, result[last])
        if len(part) < least:
            if ended:  # only what lies behind the wall the stair ends at
                del result[number]
                continue
        elif len(numbers) < index + 3 or any(len(seen(after, part)) >= least for after in numbers[index + 1:index + 3]):
            ended = len(part) < len(treads[number]) - least
            result[number] = part
        # else a panel across the flight, which ends no tread: the steps go on behind it
        last = number
    return result


def _terminal(surface: _Surface, edges: list[tuple[int, int, int]], inside: set[int], treads: dict[int, np.ndarray], phase: float, riser: float, lower: bool) -> tuple[int, float, np.ndarray] | None:
    """Floor or landing the run starts from / arrives at: level number, height, cells."""
    ends = [(low if lower else high) for low, high, _ in edges if (low in surface.big and high in inside if lower else high in surface.big and low in inside)]
    found = []
    for name in set(ends):
        level = int(round((surface.height[name] - phase) / riser))
        beyond = level < min(treads) + 2 if lower else level > max(treads) - 2
        if beyond and abs(surface.height[name] - phase - level * riser) <= 0.3 * riser:
            found.append((level, name))
    if not found:
        return None
    level, name = max(found) if lower else min(found)
    return level, surface.height[name], surface.xy[surface.patch == name]


def _nosing(low: np.ndarray, high: np.ndarray) -> _Nosing | None:
    """Front edge of ``high`` where it stands before ``low``."""
    distance, index = cKDTree(high).query(low, distance_upper_bound=CONTACT_M)
    near = np.isfinite(distance)
    if near.sum() < 4:
        return None
    edge = high[np.unique(index[near])]
    behind = low[near]
    for _ in range(4):
        if len(edge) < 4:
            return None
        centre = edge.mean(axis=0)
        along = np.linalg.svd(edge - centre, full_matrices=False)[2][0]
        across = (edge - centre) @ np.asarray((-along[1], along[0]))
        keep = np.abs(across) <= max(2.0 * float(np.median(np.abs(across))) + 0.01, 0.02)
        if keep.all():
            break
        edge = edge[keep]
    normal = np.asarray((-along[1], along[0]))
    if (centre - behind.mean(axis=0)) @ normal < 0:
        normal = -normal
    if np.sqrt((((edge - centre) @ normal) ** 2).mean()) > NOSING_RMS_M or np.ptp((edge - centre) @ along) < NOSING_LENGTH_M:
        return None
    return _Nosing(centre, along, normal, edge)


# ------------------------------------------------------------------------------------------------------------ shapes

def _headings(run: _Run) -> tuple[np.ndarray, np.ndarray]:
    """Numbers and travel directions (degrees, unwrapped) of the nosings, those out of line with their neighbours left out."""
    numbers = np.asarray(sorted(run.nosings))
    angle = np.degrees(np.unwrap([math.atan2(run.nosings[k].up[1], run.nosings[k].up[0]) for k in numbers]))
    keep = np.ones(len(numbers), dtype=bool)
    for index in range(len(numbers)):
        near = np.argsort(np.abs(numbers - numbers[index]), kind="stable")[1:3]
        if len(near) == 2:  # no nosing turns more than this against a neighbour, a hidden one between them counts
            keep[index] = (np.abs(angle[index] - angle[near]) / np.abs(numbers[index] - numbers[near])).min() <= 40.0
    return numbers[keep], angle[keep]


def _meeting(nosings: list[_Nosing]) -> tuple[np.ndarray, np.ndarray]:
    """The point nearest to all nosing lines and its distance from each of them."""
    normals = np.asarray([item.up for item in nosings])
    offsets = np.asarray([item.up @ item.point for item in nosings])
    weight = np.ones(len(nosings))
    for _ in range(6):
        point = np.linalg.lstsq(normals * weight[:, None], offsets * weight, rcond=None)[0]
        distance = np.abs(normals @ point - offsets)
        weight = 1.0 / np.maximum(distance, 0.02) ** 0.5
    return point, distance


def _round(run: _Run) -> Stair | None:
    """A stair about one centre with an even outside."""
    from samcloud.assistant.edits_stairs import sector

    numbers, angles = _headings(run)
    if len(numbers) < MIN_TREADS - 1 or abs(angles[-1] - angles[0]) < 0.5 * MIN_TURN_DEG:
        return None
    centre, distance = _meeting([run.nosings[k] for k in numbers])
    if np.median(distance) > 0.5 * MEET_M or np.percentile(distance, 80) > MEET_M:
        return None
    rays = np.degrees(np.unwrap([math.atan2(*(run.nosings[k].point - centre)[::-1]) for k in numbers]))
    step, start = np.polyfit(numbers, rays, 1)
    for _ in range(3):
        good = np.abs(rays - start - step * numbers) <= max(4.0, 0.25 * abs(step))
        if good.sum() < MIN_TREADS - 1:
            return None
        step, start = np.polyfit(numbers[good], rays[good], 1)
    if abs(step) < 3.0 or abs(step) * (run.count - 1) < 0.5 * MIN_TURN_DEG:
        return None
    outer, inner = [], []
    for cells in run.treads.values():
        radius, ray = np.hypot(*(cells - centre).T), np.degrees(np.arctan2(*(cells - centre).T[::-1]))
        for part in np.unique(np.floor(ray / 5.0)):
            here = radius[np.floor(ray / 5.0) == part]
            if len(here) >= 0.3 / CELL_M:
                outer.append(np.percentile(here, 98))
                inner.append(np.percentile(here, 2))
    if len(outer) < 6:
        return None
    radius = float(np.median(np.sort(outer)[len(outer) // 3:]))
    if np.mean(np.abs(np.asarray(outer) - radius) <= ROUND_M) < 0.6 or np.percentile(outer, 95) > radius + 2 * ROUND_M:
        return None
    well = float(np.percentile(inner, 25))
    if radius - well < 0.5:
        return None
    treads = [sector(centre, max(well, 0.02), radius, start + step * number, step) for number in range(1, run.count)]
    walk = well + min((radius - well) / 2, 0.6) if well >= SPINDLE_M else well + 0.6 * (radius - well)
    first = math.radians(start + step)
    arc = {"center": [float(value) for value in centre], "inner_radius_m": well, "outer_radius_m": radius, "start_deg": float(start + step), "sweep_deg": float(step * (run.count - 1))}
    rays = np.radians(start + step * np.linspace(1, run.count, 4 * run.count))
    circle = np.column_stack((np.cos(rays), np.sin(rays)))
    paths = [LineString(centre + max(size, 0.02) * circle) for size in (well, radius)]
    sides = _sides(run, math.copysign(1.0, step), [(path, np.linspace(0.0, path.length, run.count)) for path in paths])
    return _stair(run, treads, tuple(centre + walk * np.asarray((math.cos(first), math.sin(first)))), start + step + math.copysign(90.0, step), radius - well,
                  math.radians(abs(step)) * walk, "curved", "SPIRAL_STAIR" if well < SPINDLE_M else "CURVED_RUN_STAIR", arc, sides)


def _winding(run: _Run) -> Stair | None:
    """Winders between straight parts: every part runs along an axis of the storey between an inner and an outer side, the nosings
    lie across them as measured, evenly spaced where they are parallel."""
    # shortcut: sides along the plan axes and one sense of turning; a well with slanted or free-form sides stays with the straight flights
    numbers, angles = _headings(run)
    if len(numbers) < MIN_TREADS - 1 or np.ptp(angles) < MIN_TURN_DEG:
        return None
    sign = math.copysign(1.0, float(np.polyfit(numbers, angles, 1)[0]))
    every = np.arange(1, run.count + 1)
    heading = np.interp(every, numbers, sign * np.maximum.accumulate(sign * angles))
    turning = np.diff(heading)[(np.abs(np.diff(heading)) > 5.0)] * sign
    fan = float(np.median(turning)) if len(turning) else 25.0
    for end, inner, step in ((0, numbers[0] - 1, -1), (run.count - 1, numbers[-1] - 1, 1)):  # an unseen end turns on up to the next axis
        axis = 90.0 * round(heading[inner] / 90.0)
        if abs(heading[inner] - axis) <= SQUARE_DEG:
            beyond = inner if inner == end or abs(heading[inner] - axis) <= PARALLEL_DEG else inner + step  # a slanted edge stays as measured
            heading[min(beyond, end):max(beyond, end) + 1] = axis
        else:
            beyond = 90.0 * (math.floor if sign * step < 0 else math.ceil)(heading[inner] / 90.0)
            for index in range(inner + step, end + step, step):
                turned = heading[index - step] + sign * step * fan
                heading[index] = beyond if (turned - beyond) * sign * step > -0.4 * fan else turned
    for end in (0, run.count - 1):  # the edge of a floor or landing is square to the walls
        if abs(heading[end] - (axis := 90.0 * round(heading[end] / 90.0))) <= SQUARE_DEG:
            heading[end] = axis
    heading = np.clip(heading, *sorted((heading[0], heading[-1])))
    axes = 90.0 * np.arange(round(heading[0] / 90.0), round(heading[-1] / 90.0) + sign, sign)
    if not 2 <= len(axes) <= 3:
        return None
    of_tread = {number: (heading[number - 1] + heading[number]) / 2 for number in run.treads}

    def side(axis: float, way: float) -> float | None:
        """How far the treads of the part along ``axis`` reach to its inner (``way`` = 1) or outer (-1) side."""
        for limit in (30.0, 50.0) if way > 0 else (60.0,):
            parts = [run.open[number] for number, angle in of_tread.items() if abs(angle - axis) <= limit and number in run.open]
            if parts:
                reach = np.sort([np.percentile(part @ (way * _unit(axis + sign * 90.0)), 99.5) for part in parts])[::-1]
                most = reach[0 if len(reach) <= 3 else 1]
                return float(np.median(reach[np.abs(reach - most) <= 0.08])) + CELL_M / 2
        return None

    insides, outsides = [side(axis, 1.0) for axis in axes], [side(axis, -1.0) for axis in axes]
    if any(value is None for value in insides + outsides):
        return None
    widths = [a + b for a, b in zip(insides, outsides)]
    for index, width in enumerate(widths):  # half hidden: as wide as the rest of the stair
        rest = float(np.median(widths[:index] + widths[index + 1:]))
        straight = sum(abs(angle - axes[index]) <= PARALLEL_DEG for number, angle in of_tread.items() if number in run.open)
        if width < 0.8 * rest and straight < 3:
            insides[index] += rest - width
    if len(axes) == 3 and insides[0] + insides[2] > -0.02:  # the two parts meet in one newel
        shift = (insides[0] + insides[2] + 0.02) / 2
        insides[0], insides[2] = insides[0] - shift, insides[2] - shift
    inner_path = _path(axes, [_unit(axis + sign * 90.0) for axis in axes], insides)
    outer_path = _path(axes, [_unit(axis - sign * 90.0) for axis in axes], outsides)

    # a point on every nosing: even going along the straight parts, measured in the turns, between the neighbours where hidden
    seen = dict(zip(numbers.tolist(), angles.tolist()))
    points = {k: run.nosings[k].point for k in seen}
    goings = []
    for axis in axes:
        members = [k for k in seen if abs(seen[k] - axis) <= PARALLEL_DEG]
        if len(members) < 3:
            continue
        ahead = _unit(axis)
        where = np.asarray([points[k] @ ahead for k in members])
        going, foot = np.polyfit(members, where, 1)
        good = np.abs(where - foot - going * np.asarray(members)) <= 0.06
        if good.sum() < 3 or not 0.12 <= going <= 0.45:
            continue
        going, foot = np.polyfit(np.asarray(members)[good], where[good], 1)
        goings.append(float(going))
        middle = np.median([points[k] for k in members], axis=0)
        fitting = np.asarray(members)[good]
        last = int(fitting.max()) if abs(heading[-1] - axis) > 1.0 else run.count
        first = int(fitting.min()) if abs(heading[0] - axis) > 1.0 else 1
        for k in range(first, last + 1):
            points[k], heading[k - 1] = middle + ahead * (foot + going * k - middle @ ahead), axis
    going = float(np.median(goings)) if goings else 0.25
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for k in every:
        outward = _unit(heading[k - 1] - sign * 90.0)
        point = points.get(int(k))
        if point is None:
            before, after = max((n for n in points if n < k), default=None), min((n for n in points if n > k), default=None)
            if before is not None and after is not None:
                point = points[before] + (points[after] - points[before]) * (k - before) / (after - before)
                if k - 1 in run.treads and k in run.treads and abs(heading[k - 1] - 90.0 * round(heading[k - 1] / 90.0)) > PARALLEL_DEG:
                    corner = _hit(inner_path, point, -outward)
                    turned = _between(run.treads[k - 1], run.treads[k], corner, heading[k - 1] - sign * 90.0, sign)
                    heading[k - 1] = float(np.clip(turned + sign * 90.0, *sorted((heading[k - 2], heading[k]))))
                    outward = _unit(heading[k - 1] - sign * 90.0)
                    point = corner + 0.3 * outward
            else:  # beyond the treads seen: about the same inner corner, or straight on
                end = before if before is not None else after
                corner = _hit(inner_path, points[end], -_unit(heading[end - 1] - sign * 90.0))
                straight = sum(abs(heading[n - 1] - heading[k - 1]) < 1.0 for n in range(min(end, k), max(end, k) + 1)) - 1
                ahead, last = _unit(heading[k - 1]), run.treads.get(int(k) - 1 if k > end else int(k))
                point = corner + outward * 0.3 + ahead * going * straight * math.copysign(1.0, k - end)
                if last is not None:  # where the last tread ends
                    point = point + ahead * (np.percentile(last @ ahead, 99.0 if k > end else 1.0) - point @ ahead)
        lines.append((point, outward))
    at_inner = np.maximum.accumulate([inner_path.project(shapely.Point(_hit(inner_path, point, -outward))) for point, outward in lines])
    at_outer = np.maximum.accumulate([outer_path.project(shapely.Point(_hit(outer_path, point, outward))) for point, outward in lines])
    treads = []
    for index in range(run.count - 1):
        ring = _clean_ring([*_part(inner_path, at_inner[index], at_inner[index + 1]), *_part(outer_path, at_outer[index], at_outer[index + 1])[::-1]])
        if ring is None:
            return None
        treads.append(ring)
    shapes = [Polygon(ring) for ring in treads]
    if unary_union(shapes).area < 0.97 * sum(shape.area for shape in shapes):
        return None  # treads over each other
    inner, outer = (np.asarray([path.interpolate(where).coords[0] for where in at]) for path, at in ((inner_path, at_inner), (outer_path, at_outer)))
    widths = np.hypot(*(outer - inner).T)
    walk = inner + (outer - inner) * np.minimum(0.5, 0.6 / np.maximum(widths, 1e-6))[:, None]
    going, width = float(np.median(np.hypot(*np.diff(walk, axis=0).T))), float(np.median(widths))
    if not 0.10 <= going <= 0.45 or not 0.5 <= width <= 3.0:
        return None
    return _stair(run, treads, tuple(walk[0]), heading[0], width, going, "free", "HALF_WINDING_STAIR" if len(axes) == 3 else "QUARTER_WINDING_STAIR", None,
                  _sides(run, sign, [(path, at) for path, at in ((inner_path, at_inner), (outer_path, at_outer))]))


def _between(low: np.ndarray, high: np.ndarray, corner: np.ndarray, about: float, sign: float) -> float:
    """Direction (degrees) of the ray from ``corner`` that parts the cells of two treads best, near ``about``."""
    angles = about + np.arange(-40.0, 40.5, 1.0)
    normals = sign * np.column_stack((-np.sin(np.radians(angles)), np.cos(np.radians(angles))))  # the way up
    wrong = ((low - corner) @ normals.T > 0).mean(axis=0) + ((high - corner) @ normals.T < 0).mean(axis=0)
    return float(np.median(angles[wrong <= wrong.min() + 0.02]))


def _unit(degrees: float) -> np.ndarray:
    return np.asarray((math.cos(math.radians(degrees)), math.sin(math.radians(degrees))))


def _path(axes: np.ndarray, normals: list[np.ndarray], offsets: list[float]) -> LineString:
    """One side of the stair in the sense of travel: lines at ``offsets`` along their normals, far beyond both ends."""
    corners = [np.linalg.solve(np.vstack((a, b)), (p, q)) for a, b, p, q in zip(normals[:-1], normals[1:], offsets[:-1], offsets[1:])]
    return LineString([corners[0] - _unit(axes[0]) * 20.0, *corners, corners[-1] + _unit(axes[-1]) * 20.0])


def _hit(path: LineString, point: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Where the line through ``point`` along ``direction`` meets the path; the nearest corner when it passes it."""
    corners = np.asarray(path.coords)[1:-1]
    beside = np.abs((corners - point) @ np.asarray((-direction[1], direction[0])))
    corner = corners[beside.argmin()]
    crossing = LineString([point - direction * 0.5, point + direction * 5.0]).intersection(path)
    if crossing.is_empty:
        return corner
    hits = shapely.get_coordinates(crossing)
    hit = hits[np.abs((hits - point) @ direction).argmin()]
    return corner if beside.min() < ALONG_SIDE * np.hypot(*(hit - corner)) else hit


def _part(path: LineString, start: float, end: float) -> list[np.ndarray]:
    from shapely.ops import substring

    return [np.asarray(point) for point in substring(path, start, max(end, start)).coords]


def _clean_ring(points: list[np.ndarray]) -> list[list[float]] | None:
    ring: list[np.ndarray] = []
    for point in points:
        if not ring or np.hypot(*(point - ring[-1])) > 1e-4:
            ring.append(point)
    if len(ring) > 1 and np.hypot(*(ring[0] - ring[-1])) <= 1e-4:
        ring.pop()
    if len(ring) < 3:
        return None
    polygon = Polygon(ring)
    return [[float(x), float(y)] for x, y in ring] if polygon.is_valid and polygon.area > 0.01 else None


def _sides(run: _Run, sign: float, paths: list[tuple[LineString, np.ndarray]]) -> dict[str, np.ndarray]:
    """Inner and outer path (with the place of every nosing on it) as left and right side with the height of the nosings."""
    result = {}
    for name, (path, at) in zip(("left", "right") if sign > 0 else ("right", "left"), paths):
        points = np.asarray(_part(path, float(at[0]), float(at[-1])))
        where = shapely.line_locate_point(path, shapely.points(points))
        first = np.r_[True, np.diff(at) > 1e-6]  # several nosings in one corner
        result[name] = np.column_stack((points, np.interp(where, at[first], (run.from_z + run.riser * np.arange(1, run.count + 1))[first])))
    return result


def _stair(run: _Run, treads: list[list[list[float]]], start: tuple[float, float], direction: float, width: float, going: float, shape: str, kind: str, arc: dict[str, Any] | None,
           sides: dict[str, np.ndarray]) -> Stair:
    whole = unary_union([Polygon(ring).buffer(0.005, join_style=2) for ring in treads]).buffer(-0.005, join_style=2)
    footprint = max(getattr(whole, "geoms", [whole]), key=lambda part: part.area)
    assumed = [number for number, ring in enumerate(treads, start=1)
               if number not in run.treads or shapely.contains_xy(Polygon(ring), *run.treads[number].T).sum() * CELL_M**2 < SEEN_SHARE * Polygon(ring).area]
    evidence = {"steps_seen": len(run.treads), "treads_assumed": assumed, "nosings_seen": len(run.nosings), "winding": shape,
                **({"split_from_cluster": len(run.treads)} if run.from_z > run.riser or run.landing_z is not None else {})}
    return Stair(start=(float(start[0]), float(start[1])), direction_deg=float((direction + 180.0) % 360.0 - 180.0), width_m=float(width), riser_count=run.count,
                 riser_height_m=run.riser, tread_depth_m=float(going), from_z_m=run.from_z, to_z_m=run.to_z, footprint=footprint, confidence=1.0, evidence=evidence,
                 shape=shape, treads=treads, arc=arc, predefined_type=kind, sides=sides)
