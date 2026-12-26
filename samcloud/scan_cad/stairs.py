# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stair flights of a laser scan, tread by tread.

A scan shows every tread as a level surface.  Narrow strips along the travel direction are read as sequences of level pieces
one riser apart; neighbouring strips with the same sequence are one flight, so a step hidden in one strip is measured in the
next one and seating tiers beside an aisle stair (twice the riser) do not blur it.  Flights start and end on a floor or on a
landing.  Lengths are metres, heights above the storey floor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from scipy import ndimage
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

from samcloud.ortho.vector.structure.common import CEILING, FLOOR, STAIRS, LevelPoints, StructureSettings
from samcloud.ortho.vector.structure.stairs import RAILING_CODE, Landing, Stair, _measure_soffit_and_railings
from samcloud.scan_cad.stair_parts import rounded_landing, stair_railings, straight_side
from samcloud.scan_cad.winding import detect_winding_stairs

CELL_M = 0.05  # along the flight and, for the landings, both ways
STRIP_M = 0.10
LEVEL_M = 0.03  # one tread: neighbouring cells differ less
TYPICAL_RISER_M = 0.17
MAX_HIDDEN = 2  # treads in a row hidden in one strip
GAP_M = 0.16  # nosing shadow or edge noise between two treads
LANDING_DEPTH_M = 0.80  # deeper than any tread
SAME_RISER_M = 0.02
LANDING_REACH_M = 0.30
SLIVER_M = 0.10
ARRIVES_M = 0.30  # its last riser ends at the floor above
LANDING_WINDOW_M = 4.0  # looked at around the end of a flight
UNSEEN_AT_FLOOR = 3
LONG_FLIGHT = 6  # treads in a row that nothing but a stair has ...
PART_WIDTH_M = 0.40  # ... even where they show over no more than this
CROSSED_WALL_M = 0.50  # of wall inside a flight; a railing or a post measures less
MAX_UNSEEN = 10  # steps added up to a floor or landing that lies on the line of the flight
LAYER_M = 0.80  # points of one cell this far apart belong to stacked parts


@dataclass(slots=True)
class _Chain:
    """Treads of one strip going up: height, start and end along the flight."""

    strip: int
    treads: list[tuple[float, float, float]]

    @property
    def riser(self) -> float:
        return float(np.median(_risers(self.treads)))

    @property
    def pitch(self) -> float:
        (low, *first), (high, *last) = self.treads[0], self.treads[-1]
        return (high - low) / max((sum(last) - sum(first)) / 2, 1e-6)


def _steps(rise: float) -> int:
    return max(1, int(round(rise / TYPICAL_RISER_M)))


def _risers(treads: list[tuple[float, float, float]]) -> list[float]:
    """Riser between neighbouring treads; a hidden tread between them counts."""
    rises = np.diff([tread[0] for tread in treads])
    return [float(rise) / _steps(float(rise)) for rise in rises]


def _surface(points: np.ndarray, codes: np.ndarray, along: np.ndarray, across: np.ndarray, cells: tuple[float, float], shift: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Top of the lowest walkable layer per cell (nan: none) and the lower corner; stair points win over floor points."""
    low = np.asarray((along.min(), across.min())) - np.asarray(shift) * cells
    ij = np.floor((np.column_stack((along, across)) - low) / cells).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 1)
    top = np.full(shape, np.nan)
    for code in (FLOOR, STAIRS):
        chosen = np.flatnonzero(codes == code)
        if not len(chosen):
            continue
        order = chosen[np.lexsort((points[chosen, 2], ij[chosen, 0] * shape[1] + ij[chosen, 1]))]
        key = ij[order, 0] * shape[1] + ij[order, 1]
        z = points[order, 2]
        for group in np.split(np.arange(len(order)), np.flatnonzero(np.diff(key)) + 1):
            if len(group) >= 2:
                breaks = np.flatnonzero(np.diff(z[group]) > LAYER_M)
                layer = z[group[: breaks[0] + 1]] if len(breaks) else z[group]
                top[np.unravel_index(key[group[0]], shape)] = np.percentile(layer, 80)
    return top, low


def _chains(profile: np.ndarray, strip: int, origin: float, settings: StructureSettings) -> list[_Chain]:
    """Sequences of level pieces one riser apart in one strip, upwards along +axis."""
    pieces: list[tuple[float, float, float]] = []
    index = 0
    while index < len(profile):
        if not np.isfinite(profile[index]):
            index += 1
            continue
        end = index + 1
        while end < len(profile) and np.isfinite(profile[end]) and abs(profile[end] - np.median(profile[index:end])) <= LEVEL_M:
            end += 1
        if end - index >= 2:
            pieces.append((float(np.median(profile[index:end])), origin + index * CELL_M, origin + end * CELL_M))
        index = end
    low, high = settings.stair_riser_m
    chains: list[list[tuple[float, float, float]]] = []
    for piece in pieces:
        previous = chains[-1][-1] if chains else (piece[0], 0.0, 0.0)  # no rise: starts a chain
        rise, gap = piece[0] - previous[0], piece[1] - previous[2]
        steps = _steps(rise)
        if steps <= MAX_HIDDEN + 1 and low <= rise / steps <= high and gap <= GAP_M + (steps - 1) * settings.stair_tread_m[1] and (
            len(chains[-1]) == 1 or previous[2] - previous[1] < LANDING_DEPTH_M):
            chains[-1].append(piece)
        else:
            chains.append([piece])
    found = []
    for chain in chains:
        # the floor or landing before the first riser and after the last one is no tread
        treads = [tread for tread in chain if tread[2] - tread[1] < LANDING_DEPTH_M]
        if len(treads) >= 3:
            found.append(_Chain(strip, treads))
    return found


def _flights(chains: list[_Chain]) -> list[list[_Chain]]:
    """Chains of neighbouring strips with the same riser and steps on one slope."""
    parent = list(range(len(chains)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    for i, chain in enumerate(chains):
        for j in range(i):
            if abs(chain.strip - chains[j].strip) <= 3 and abs(chain.riser - chains[j].riser) <= SAME_RISER_M and _same_slope(chain, chains[j]):
                parent[root(i)] = root(j)
    groups: dict[int, list[_Chain]] = {}
    for index, chain in enumerate(chains):
        groups.setdefault(root(index), []).append(chain)
    return list(groups.values())


def _same_slope(a: _Chain, b: _Chain) -> bool:
    """The nearest treads of both chains lie on one slope, at most ``MAX_HIDDEN`` treads apart."""
    pairs = [(abs(low[0] - high[0]), low, high) for low in a.treads for high in b.treads]
    rise, first, second = min(pairs, key=lambda item: item[0])
    run = (first[1] + first[2] - second[1] - second[2]) / 2
    pitch = (a.pitch + b.pitch) / 2
    return rise <= (MAX_HIDDEN + 1.5) * a.riser and abs((first[0] - second[0]) - pitch * run) <= 0.6 * a.riser and abs(a.pitch - b.pitch) <= 0.25 * pitch


def _merged(groups: list[list[_Chain]], settings: StructureSettings, rejected: list[dict[str, Any]]) -> list[tuple[set[int], dict[str, float]]]:
    """Measured flights; parts of one flight cut by something standing on it are measured again as one."""
    flights: list[tuple[list[_Chain], dict[str, float]]] = []
    for group in groups:
        found = _measure(group, settings)
        if found is None:
            rejected.append({"strips": len(group), "center": [round(group[0].treads[0][1], 2)], "reason": "no_flight"})
        else:
            flights.append((group, found))
    merged = True
    while merged:
        merged = False
        for i, (group, found) in enumerate(flights):
            for j in range(i):
                other, measured = flights[j]
                shared = {chain.strip for chain in group} & {chain.strip for chain in other}
                if not shared or abs(found["riser"] - measured["riser"]) > SAME_RISER_M:
                    continue
                step = (found["start"] - measured["start"]) / measured["tread"]
                together = _measure(group + other, settings)
                if together is not None and abs(found["from_z"] - measured["from_z"] - step * measured["riser"]) <= 0.8 * measured["riser"]:
                    flights[j] = (group + other, together)
                    del flights[i]
                    merged = True
                    break
            if merged:
                break
    return [({chain.strip for chain in group}, found) for group, found in flights]


def _measure(group: list[_Chain], settings: StructureSettings) -> dict[str, float] | None:
    """Riser, tread and the end levels of a flight from the treads of all its strips."""
    treads = np.asarray([tread for chain in group for tread in chain.treads])
    riser = float(np.median(np.concatenate([_risers(chain.treads) for chain in group])))
    phase = float(np.angle(np.exp(2j * np.pi * treads[:, 0] / riser).mean()) / (2 * np.pi) * riser)
    for _ in range(3):  # the riser over the whole flight is far better than the difference of two treads
        number = np.round((treads[:, 0] - phase) / riser)
        if np.ptp(number) < 2:
            return None
        riser, phase = (float(value) for value in np.polyfit(number, treads[:, 0], 1))
    number = np.round((treads[:, 0] - phase) / riser).astype(int)
    levels, counts = np.unique(number, return_counts=True)
    levels = levels[counts >= max(2, 0.10 * counts.max())]
    if len(levels) < max(2, settings.stair_min_risers - 1) or len(levels) < settings.stair_min_level_share * (levels[-1] - levels[0] + 1):
        return None
    middles = np.asarray([np.median(treads[number == level, 1:].mean(axis=1)) for level in levels])
    depth, foot = (float(value) for value in np.polyfit(levels, middles, 1))
    if not settings.stair_tread_m[0] <= depth <= settings.stair_tread_m[1] or not settings.stair_comfort_m[0] <= 2 * riser + depth <= settings.stair_comfort_m[1]:
        return None
    return {"riser": riser, "tread": depth, "start": foot + depth * (levels[0] - 0.5), "from_z": phase + (levels[0] - 1) * riser, "treads": int(levels[-1] - levels[0] + 1)}


def _level_cells(xyz: np.ndarray, end: np.ndarray, z: float) -> np.ndarray | None:
    """Cells (centres) of the level area at height ``z`` a flight ends on; ``xyz``: floor and stair points."""
    near = xyz[(np.abs(xyz[:, 2] - z - 0.05) <= 0.10) & (np.abs(xyz[:, :2] - end) <= LANDING_WINDOW_M).all(axis=1)]
    if not len(near):
        return None
    low = end - LANDING_WINDOW_M
    level = np.zeros((int(2 * LANDING_WINDOW_M / CELL_M) + 1,) * 2, dtype=bool)
    ij = np.floor((near[:, :2] - low) / CELL_M).astype(int)
    above = near[:, 2] > z + 0.05
    level[ij[~above, 0], ij[~above, 1]] = True
    level[ij[above, 0], ij[above, 1]] = False  # the riser of the next step
    labels, count = ndimage.label(ndimage.binary_closing(np.pad(level, 6), iterations=3)[6:-6, 6:-6])
    if not count:
        return None
    rows, columns = np.nonzero(labels)
    centres = low + (np.column_stack((rows, columns)) + 0.5) * CELL_M
    distance = np.hypot(*(centres - end).T)
    if distance.min() > LANDING_REACH_M:
        return None
    label = labels[rows[distance.argmin()], columns[distance.argmin()]]
    return low + (np.column_stack(np.nonzero(labels == label)) + 0.5) * CELL_M


def _landing(xyz: np.ndarray, end: np.ndarray, z: float) -> Landing | None:
    """The level area as rectangle."""
    cells = _level_cells(xyz, end, z)
    if cells is None:
        return None
    outline = MultiPoint(cells).minimum_rotated_rectangle
    if outline.geom_type != "Polygon" or outline.area < 0.5 or len(cells) * CELL_M**2 < 0.3 * outline.area:
        return None
    return Landing(outline=outline.buffer(CELL_M / 2, join_style=2), z_m=round(z, 4), area_m2=float(len(cells) * CELL_M**2))


def _is_landing(xyz: np.ndarray, at: np.ndarray, z: float, direction: np.ndarray, tread: float) -> bool:
    """Level ground at ``at`` that goes on along ``direction`` for more than a tread, in most lanes 0.4 m left and right."""
    cells = _level_cells(xyz, at, z)
    if cells is None:
        return False
    relative = cells - at
    across = relative @ np.asarray((-direction[1], direction[0]))
    lanes = np.floor(across / CELL_M).astype(int)
    depths = [np.ptp(relative[lanes == lane] @ direction) if (lanes == lane).any() else 0.0 for lane in range(-8, 8)]
    return float(np.median(depths)) > max(2.5 * tread, LANDING_DEPTH_M)


def runs_through_walls(stair: Stair, walls: Any) -> bool:
    """Most steps are completed, not seen, and walls (metres) stand on them."""
    return stair.evidence["steps_seen"] < 0.5 * stair.riser_count and walls.intersection(stair.footprint.buffer(-0.15)).length / 2 > CROSSED_WALL_M


def detect_scan_stairs(points: LevelPoints, settings: StructureSettings, walls: Any = None, railings: LevelPoints | None = None) -> tuple[list[Stair], list[Landing], list[dict[str, Any]]]:
    """Flights and landings of the storey: from this floor up to ``settings.stair_top_m``, the floor of the next storey.

    ``walls``: wall bodies in metres; a flight mostly completed, not seen, that runs through them is none (winding steps)."""
    top_m = float(settings.stair_top_m if settings.stair_top_m is not None else points.storey_height_m)
    used = points.mask((FLOOR, STAIRS)) & (points.xyz[:, 2] >= -0.10) & (points.xyz[:, 2] <= top_m + LEVEL_M)
    # the upper floor seen through the stairwell is often called ceiling
    level = points.xyz[used | points.mask((CEILING,)) & (np.abs(points.xyz[:, 2] - top_m) <= 0.15)]
    xyz, codes = points.xyz[used], points.codes[used]
    if int((codes == STAIRS).sum()) < settings.stair_min_points:
        return [], [], []
    near = ndimage.binary_dilation(_occupied(xyz[codes == STAIRS], xyz), iterations=8)  # only the surroundings of stairs
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(axis=0)) / 0.25).astype(np.int64)
    xyz, codes = xyz[near[ij[:, 0], ij[:, 1]]], codes[near[ij[:, 0], ij[:, 1]]]
    stairs: list[Stair] = []
    rejected: list[dict[str, Any]] = []
    # shortcut: flights along the plan axes only (the storey frame lies on the main walls); add slanted wall directions when a building needs them
    # a worn or winding stair may show its steps with one position of the raster and not with another: a clearly larger flight counts
    for angle, *shift in product((0.0, 90.0, 180.0, 270.0), (0.0, 0.5), (0.0, 0.5)):
        direction = np.asarray((math.cos(math.radians(angle)), math.sin(math.radians(angle))))
        normal = np.asarray((-direction[1], direction[0]))
        along, across = xyz[:, :2] @ direction, xyz[:, :2] @ normal
        surface, low = _surface(xyz, codes, along, across, (CELL_M, STRIP_M), shift)
        chains = [chain for strip in range(surface.shape[1]) for chain in _chains(surface[:, strip], strip, low[0], settings)]
        for strips, found in _merged(_flights(chains), settings, rejected):
            width = (max(strips) - min(strips) + 1) * STRIP_M
            riser, tread, treads, start, from_z = found["riser"], found["tread"], int(found["treads"]), found["start"], found["from_z"]
            middle = low[1] + (min(strips) + max(strips) + 1) / 2 * STRIP_M
            info = {"direction_deg": angle, "strips": len(strips), "steps_seen": treads, **({"shifted": True} if any(shift) else {})}
            if treads >= LONG_FLIGHT and PART_WIDTH_M <= width:  # winding or cluttered: only a part of the width shows its steps
                width = max(width, settings.stair_min_width_m)
            if not settings.stair_min_width_m <= width <= settings.stair_max_width_m or len(strips) < 0.5 * width / STRIP_M:
                rejected.append({**info, "width_m": round(width, 2), "reason": "width"})
                continue

            def level_at(step: int) -> bool:
                """A floor or landing at the place and height of tread ``step`` (0: first tread seen)."""
                z = from_z + (step + 1) * riser
                return _is_landing(level, direction * (start + (step + 0.5) * tread) + normal * middle, z, direction, tread)

            # from the middle of the flight outwards to the level it starts from and the level it arrives at
            first = next((step for step in range(treads // 2, -MAX_UNSEEN - 1, -1) if from_z + (step + 1) * riser > -0.5 * riser and level_at(step)), None)
            last = next((step for step in range(treads // 2 + 1, treads + MAX_UNSEEN + 1) if from_z + (step + 1) * riser < top_m + 0.5 * riser and level_at(step)), None)
            if first is None:  # not seen, but no stair ends within three steps of a floor
                below = int(round(from_z / riser))
                first = -1 - (below if 0 < below <= UNSEEN_AT_FLOOR else 0)
            if last is None:
                above = int(round((top_m - from_z) / riser)) - treads - 1
                last = treads + (above if 0 < above <= UNSEEN_AT_FLOOR else 0)
            start, from_z, treads = start + (first + 1) * tread, from_z + (first + 1) * riser, last - first - 1
            if treads + 1 < settings.stair_min_risers:
                rejected.append({**info, "reason": "too_few_treads"})
                continue
            foot, run = direction * start + normal * middle, treads * tread
            corners = [tuple(foot + direction * a + normal * b * width / 2) for a, b in ((0.0, -1), (run, -1), (run, 1), (0.0, 1))]
            stairs.append(Stair(
                start=(float(foot[0]), float(foot[1])), direction_deg=angle if angle <= 180 else angle - 360.0, width_m=width, riser_count=treads + 1, riser_height_m=riser,
                tread_depth_m=tread, from_z_m=from_z, to_z_m=from_z + (treads + 1) * riser, footprint=Polygon(corners),
                confidence=round(min(1.0, len(strips) * STRIP_M / width), 3), evidence=info))
    if walls is not None:
        rejected += [{**stair.evidence, "reason": "through_walls"} for stair in stairs if runs_through_walls(stair, walls)]
        stairs = [stair for stair in stairs if not runs_through_walls(stair, walls)]
    stairs = _without_doubles(stairs)
    turning, replaced = detect_winding_stairs(points, settings, stairs, top_m)
    rejected += [{**stair.evidence, "reason": "winding"} for stair in replaced]
    stairs = [stair for stair in stairs if not any(stair is other for other in replaced)] + turning
    landings: list[Landing] = []
    for stair in stairs:
        for z, at in ((stair.to_z_m, stair.riser_count - 1), (stair.from_z_m, 0)):
            if z <= 0.5 * stair.riser_height_m or z >= top_m - 0.5 * stair.riser_height_m:
                continue
            axis = np.asarray((math.cos(math.radians(stair.direction_deg)), math.sin(math.radians(stair.direction_deg))))
            end = np.asarray(stair.start) + axis * (at * stair.tread_depth_m + (0.2 if at else -0.2))
            if stair.treads:
                end, axis = _beyond(stair, bool(at))
            landing = next((item for item in landings if abs(item.z_m - z) <= 0.5 * stair.riser_height_m and item.outline.distance(Point(end)) <= LANDING_REACH_M), None)
            if landing is None:
                landing = _landing(level, end, z)
                if landing is None or not _is_landing(level, end, z, axis, stair.tread_depth_m):
                    continue
                landings.append(landing)
            if at and stair.landing is None:
                stair.landing = landing
    for stair in stairs:
        if stair.landing is None and not stair.treads and stair.to_z_m < top_m - 0.5 * stair.riser_height_m:
            _reach_landing(stair, landings)
    for landing in landings:  # its level cells run on into the first tread
        arriving = next((stair for stair in stairs if stair.landing is landing and not stair.treads), None)
        if arriving is not None:  # shortcut: a landing between flights that turn keeps its rectangle; add when a scan shows a round one
            rounded_landing(landing, points, arriving.direction_deg, tuple(straight_side(arriving, "left")[1, :2]))
        rest = landing.outline.difference(unary_union([stair.footprint for stair in stairs]))
        whole = max(getattr(rest, "geoms", [rest]), key=lambda part: part.area)
        clean = whole.buffer(-SLIVER_M, join_style=2).buffer(SLIVER_M, join_style=2)  # no slivers beside or between the flights
        landing.outline = clean if clean.geom_type == "Polygon" and clean.area > 0.8 * whole.area else whole
    for stair in stairs:
        if not stair.treads:
            _measure_soffit_and_railings(stair, points)
        stair.evidence["arrives"] = bool(abs(stair.to_z_m - top_m) <= ARRIVES_M)
        stair.railings = stair_railings(stair, railings or points, [other for other in stairs if other is not stair])  # a scan shows every railing there is
        stair.evidence["shaft"] = True
        if stair.from_z_m > stair.riser_height_m or stair.to_z_m < top_m - stair.riser_height_m:
            stair.evidence["split_from_cluster"] = stair.evidence["steps_seen"]  # one flight of a stair with landings
    return stairs, landings, rejected


def with_neighbour_railings(points: LevelPoints, source: Any, frame: Any, floor_z: float, units_per_metre: float) -> LevelPoints:
    """``points`` plus the railing points of the storeys above and below: a storey cloud ends just above the next floor, the
    railing of the last steps does not."""
    import json
    from pathlib import Path

    from samcloud.dxf.las_source import iter_source_chunks
    from samcloud.scan_cad.project import MANIFEST

    folder = Path(source).parent
    try:
        levels = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))["levels"]
        floors = sorted((float(item["floor_z"]), folder / item["file"]) for item in levels.values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return points  # not split into storeys
    own = next((index for index, (_, path) in enumerate(floors) if path.name == Path(source).name), None)
    if own is None:
        return points
    xyz, codes = [points.xyz], [points.codes]
    for index in (own - 1, own + 1):
        if not 0 <= index < len(floors) or not floors[index][1].is_file():
            continue
        for chunk in iter_source_chunks(floors[index][1], 5_000_000):
            local = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[np.asarray(chunk.classification) == RAILING_CODE])
            xyz.append(np.column_stack((local[:, :2], local[:, 2] - floor_z)) / units_per_metre)
            codes.append(np.full(len(local), RAILING_CODE, dtype=points.codes.dtype))
    return LevelPoints(np.vstack(xyz), np.concatenate(codes), points.storey_height_m)


def _beyond(stair: Stair, top: bool) -> tuple[np.ndarray, np.ndarray]:
    """A point 0.2 m beyond the last (or before the first) nosing of a stair that turns, and the way out of the stair."""
    ends = [np.asarray(side)[-1 if top else 0, :2] for side in stair.sides.values()]
    across = ends[1] - ends[0]
    away = np.asarray((-across[1], across[0])) / max(float(np.hypot(*across)), 1e-9)
    middle = (ends[0] + ends[1]) / 2
    tread = np.asarray(stair.treads[-1 if top else 0]).mean(axis=0)
    away = away if (middle - tread) @ away > 0 else -away
    return middle + 0.2 * away, away


def _reach_landing(stair: Stair, landings: list[Landing]) -> None:
    """Extend a flight whose last steps are hidden to the landing of the next flight when it lies on its line."""
    axis = np.asarray((math.cos(math.radians(stair.direction_deg)), math.sin(math.radians(stair.direction_deg))))
    for landing in landings:
        steps = int(round((landing.z_m - stair.to_z_m) / stair.riser_height_m))
        run = (stair.riser_count - 1 + steps) * stair.tread_depth_m
        end = np.asarray(stair.start) + axis * run
        if not 0 < steps <= MAX_UNSEEN or landing.outline.distance(Point(end)) > 2 * LANDING_REACH_M:
            continue
        normal = np.asarray((-axis[1], axis[0])) * stair.width_m / 2
        start = np.asarray(stair.start)
        stair.footprint = Polygon([tuple(point) for point in (start - normal, end - normal, end + normal, start + normal)])
        stair.riser_count += steps
        stair.to_z_m += steps * stair.riser_height_m
        stair.landing = landing
        return


def _occupied(stair_xyz: np.ndarray, all_xyz: np.ndarray) -> np.ndarray:
    low = all_xyz[:, :2].min(axis=0)
    cells = np.zeros(tuple(np.floor((all_xyz[:, :2].max(axis=0) - low) / 0.25).astype(int) + 1), dtype=bool)
    ij = np.floor((stair_xyz[:, :2] - low) / 0.25).astype(int)
    cells[ij[:, 0], ij[:, 1]] = True
    return cells


def _without_doubles(stairs: list[Stair]) -> list[Stair]:
    """The larger of two flights in one place (a tier of seats next to an aisle, the same steps read twice)."""
    kept: list[Stair] = []
    # with a shifted raster the edge of a landing easily reads as one more step
    for stair in sorted(stairs, key=lambda item: -item.footprint.area * (0.75 if item.evidence.get("shifted") else 1.0)):
        if all(stair.footprint.intersection(other.footprint).area < 0.3 * stair.footprint.area for other in kept):
            kept.append(stair)
    return kept
