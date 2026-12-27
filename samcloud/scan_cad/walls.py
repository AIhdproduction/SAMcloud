# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Walls of a laser scan: measured planes, the side the scanner saw them from, and wall bodies between two such planes.

A station sees a wall face from its room, so the solid side of every face is known exactly and no thickness has to be
learned: two parallel faces that look away from each other are the two faces of one wall.  The photogrammetry wall stage
(``samcloud.ortho.vector.double_walls``) has to guess both from free space.

Lengths are metres; ``height`` is metres above the storey floor."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree, contains_xy
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

WALL_CODE = 100
FLOOR_CODE = 102
NO_SCREEN_CODES = (2, 3, 4, 5, 11, 73, WALL_CODE, 101, FLOOR_CODE, 103, 104)  # ground, plants and what is looked at on its own
OFFSET_M, ALONG_M, HEIGHT_M = 0.01, 0.05, 0.20  # raster of one direction: across the wall, along it, height bins
HALF_BAND = 2  # +-2 cm: scanner noise 1-1.5 cm plus registration
MIN_CONTRAST = 2.0  # points on a face against the fewer of the points beside it; a surface measures 5 and more
SHEET_M = 2 * HALF_BAND * OFFSET_M  # two faces of one plane
HIDDEN_M = 0.30  # nobody stands in so narrow a space: a face looking into it was given the wrong viewer
CEILING_CELL_M = 0.25
LOWEST_CEILING_M = 1.9
KNEE_M = 0.6  # a lower ceiling counts where nothing is above it: a sloped roof that comes down to a knee wall
ASSUMED_THICKNESS = frozenset({"one-sided", "sheet", "glazing-assumed"})
BESIDE_DOORS = frozenset({"door-fill", "door-host"})  # pieces of wall the plan adds at a door, no more measured than the above
FRONT_DEPTH_M = 0.45  # as deep as a front with its reveal, or the fins of its posts
REVEAL_M = 0.65  # a shorter stub that stands on a front and ends free is the side of a window or of a radiator niche
FRAME_HEAD_M = (1.95, 2.35)  # the head of a door frame or its transom
HEAD_CODES = (1, WALL_CODE, 103, 104, 108, 109)
CORNER_M = 0.30  # a door front may miss the end of the crossing wall by this much
RAY_STEP = 4  # every fourth ray of a cloud thinned to 1 cm is enough
MAX_GAP_M = 4.0  # double door with glazed side panels
LINING = 6  # rows of OFFSET_M
FRONT_GAP_M = 1.6  # a front goes on behind a gap in the scan this long
CLEAR = 2 * HALF_BAND + 2  # rows a face takes with it: its own noise tail must not make a second face


@dataclass(frozen=True, slots=True)
class ScanWallSettings:
    """``scan_walls`` in ortho_plan.yaml; enabled by the scan profile only."""

    enabled: bool = False
    min_height_bins: int = 3  # 0.6 m of wall surface in a 5 cm column: a lintel or a parapet is enough
    max_gap_m: float = 0.30
    min_length_m: float = 0.25
    min_tall_share: float = 0.30  # columns that reach tall_m; below it is a parapet-high object, no wall
    tall_m: float = 2.20  # pin boards, lockers and shelves end below; a storey lower than that is tested below its ceiling
    max_thickness_m: float = 0.90
    min_thickness_m: float = 0.05
    min_pair_m: float = 0.25  # shorter pairs are mullions and panel ribs
    min_single_m: float = 0.40  # shorter faces without a second face are reveals and pilaster sides
    min_alone_m: float = 1.0  # a shorter single face that touches no wall is furniture or equipment
    default_thickness_m: float = 0.20  # one face seen and no measured thickness on the same face (evidence "one-sided")
    max_directions: int = 8  # slanted wall directions besides the two main ones


@dataclass(slots=True)
class ScanFace:
    start: np.ndarray
    end: np.ndarray
    facing: np.ndarray  # unit normal towards the scanner
    outdoor: bool = False
    # stretches (metres from the start) with surface between 0.5 m and 1.9 m; the rest is a lintel: a door or a passage
    solid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def direction(self) -> np.ndarray:
        return (self.end - self.start) / max(self.length, 1e-12)


@dataclass(frozen=True, slots=True)
class ScanWall:
    """One wall stretch on ``face``: solid from the face away from the scanner over ``thickness``."""

    face: int
    start: float
    end: float
    thickness: float
    exterior: bool
    evidence: str  # two-sided | one-sided | glazing | arc; thickness not measured: ASSUMED_THICKNESS
    room_face: int = -1  # of the two faces of an exterior wall the one that was seen from indoors


@dataclass(slots=True)
class ScanWalls:
    faces: list[ScanFace]
    walls: list[ScanWall]
    windows: list[Any] = field(default_factory=list)  # samcloud.scan_cad.glazing.Pane
    fanlights: list[Any] = field(default_factory=list)  # panes over a door
    frame_heads: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # plan points at the height of door frame heads
    ceiling: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # x, y, height above the floor
    rays: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))  # scanner and measured point, each x, y, height
    frames: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # wall, door and window points: x, y, height, class
    floor: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # plan points where the floor was seen
    unscanned: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # plan points in rooms nobody scanned: :func:`behind_closed_corners`
    others: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # points of no wall, floor, ceiling or plant class: x, y, height, class


def _runs(flags: np.ndarray, gap: int) -> list[tuple[int, int]]:
    hits = np.flatnonzero(flags)
    if not len(hits):
        return []
    cuts = np.flatnonzero(np.diff(hits) > gap + 1)
    return list(zip(hits[np.r_[0, cuts + 1]].tolist(), (hits[np.r_[cuts, len(hits) - 1]] + 1).tolist()))


@dataclass(frozen=True, slots=True)
class LowCeilings:
    """Lowest ceiling per plan cell: under a suspended ceiling a wall is seen up to that ceiling only."""

    corner: np.ndarray
    height: np.ndarray  # nan: no ceiling seen

    @classmethod
    def of(cls, points: np.ndarray) -> LowCeilings:
        if not len(points):
            return cls(np.zeros(2), np.full((1, 1), np.nan))
        corner = points[:, :2].min(axis=0)
        ij = np.floor((points[:, :2] - corner) / CEILING_CELL_M).astype(np.int64)
        height = np.full(tuple(ij.max(axis=0) + 1), np.inf)
        high = np.zeros(height.shape, dtype=bool)
        high[ij[points[:, 2] >= LOWEST_CEILING_M, 0], ij[points[:, 2] >= LOWEST_CEILING_M, 1]] = True
        use = (points[:, 2] >= LOWEST_CEILING_M) | ~high[ij[:, 0], ij[:, 1]]
        np.minimum.at(height, (ij[use, 0], ij[use, 1]), points[use, 2])
        height[np.isinf(height)] = np.nan
        return cls(corner, height)

    def tall(self, xy: np.ndarray, limit: float) -> np.ndarray:
        """Height a wall must reach at ``xy``: ``limit``, less under a low ceiling."""
        ij = np.clip(np.floor((xy - self.corner) / CEILING_CELL_M).astype(np.int64), 0, np.asarray(self.height.shape) - 1)
        return np.fmin(limit, self.height[ij[:, 0], ij[:, 1]] - 0.25)


def _faces_along(points: np.ndarray, seen: np.ndarray, outdoor: np.ndarray, theta: float, settings: ScanWallSettings, min_length: float, ceilings: LowCeilings | None = None) -> list[ScanFace]:
    """Faces parallel to ``theta``, strongest first; a face takes its points away from the weaker ones beside it."""
    direction = np.asarray((math.cos(theta), math.sin(theta)))
    normal = np.asarray((-direction[1], direction[0]))
    across, along, side = points[:, :2] @ normal, points[:, :2] @ direction, seen @ normal
    low = np.asarray((across.min(), along.min())) - 0.1
    rows = np.floor((across - low[0]) / OFFSET_M).astype(np.int64)
    columns = np.floor((along - low[1]) / ALONG_M).astype(np.int64)
    bins = np.clip(points[:, 2] / HEIGHT_M, 0, 31).astype(np.int64)
    shape = (int(rows.max()) + 2 * HALF_BAND + 2, int(columns.max()) + 3)
    gap, shortest = int(round(settings.max_gap_m / ALONG_M)), int(round(min_length / ALONG_M))
    found: list[ScanFace] = []
    for sign in (1.0, -1.0):
        chosen = np.flatnonzero(side * sign > 0.0)
        if not len(chosen):
            continue
        key = np.unique((rows[chosen] * shape[1] + columns[chosen]) * 32 + bins[chosen])
        bits = np.zeros(shape, dtype=np.uint32)
        np.bitwise_or.at(bits.reshape(-1), key >> 5, np.left_shift(np.uint32(1), (key & 31).astype(np.uint32)))
        band = bits.copy()
        for step in range(1, HALF_BAND + 1):
            band[step:] |= bits[:-step]
            band[:-step] |= bits[step:]
        count = np.bitwise_count(band)
        flags = count >= settings.min_height_bins
        weight = np.where(flags, count, 0).astype(np.int32)
        heap: list[tuple[int, int, int, int]] = []

        def push(row: int, first: int, last: int) -> None:
            for a, b in _runs(flags[row, first:last], gap):
                if int(flags[row, first + a:first + b].sum()) >= max(shortest, 0.5 * (b - a)):
                    heapq.heappush(heap, (-int(weight[row, first + a:first + b].sum()), row, first + a, first + b))

        for row in np.flatnonzero(flags.sum(axis=1) >= shortest):
            push(int(row), 0, shape[1])
        order = chosen[np.argsort(rows[chosen], kind="stable")]
        sorted_rows = rows[order]

        def amount(row: int, first: int, last: int) -> int:
            cells = columns[order[slice(*np.searchsorted(sorted_rows, (row - HALF_BAND, row + HALF_BAND + 1)))]]
            return int(((cells >= first) & (cells < last)).sum())

        while heap:
            score, row, first, last = heapq.heappop(heap)
            if -score != int(weight[row, first:last].sum()):  # a stronger face took a part of it
                push(row, first, last)
                continue
            own = order[slice(*np.searchsorted(sorted_rows, (row - HALF_BAND, row + HALF_BAND + 1)))]
            own = own[(columns[own] >= first) & (columns[own] < last)]
            top = np.zeros(last - first, dtype=bool)
            mask = band[row, first:last]
            tall = np.full(len(mask), settings.tall_m)
            if ceilings is not None:
                before = low[0] + row * OFFSET_M + sign * 0.15  # on the side the face is seen from
                tall = ceilings.tall(normal * before + np.outer(low[1] + (np.arange(first, last) + 0.5) * ALONG_M, direction), settings.tall_m)
            top |= (mask >> (tall / HEIGHT_M).astype(np.uint32)) > 0
            lined = np.bitwise_or.reduce(bits[max(row - LINING, 0):row + LINING + 1, first:last], axis=0)  # with tiles or panels on it
            solid = np.bitwise_count(lined & np.uint32(0b1111111100)) >= 3  # 0.4-2.0 m
            weight[max(row - CLEAR, 0):row + CLEAR + 1, first:last] = 0
            flags[max(row - CLEAR, 0):row + CLEAR + 1, first:last] = False
            if top.mean() < settings.min_tall_share:
                continue
            if len(own) < MIN_CONTRAST * min(amount(row + shift, first, last) for shift in (-CLEAR, CLEAR)):
                continue  # as many points on both sides of the line: a cut across sills, lintels and frames, no surface
            offset, slope = float(np.median(across[own])), 0.0
            ends = np.quantile(along[own], (0.002, 0.998))
            if ends[1] - ends[0] < 0.8 * min_length:
                continue
            slope, middle = np.polyfit(along[own] - ends.mean(), across[own], 1)
            if ends[1] - ends[0] < 1.0:
                if abs(slope) > math.tan(math.radians(8.0)):
                    continue  # a slice of a slanted or round wall
                slope = 0.0
            elif abs(slope) > math.tan(math.radians(1.5)):
                slope = 0.0
            else:
                offset = middle
            a, b = (direction * value + normal * (offset + slope * (value - ends.mean())) for value in ends)
            line = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
            found.append(ScanFace(a, b, np.asarray((-line[1], line[0])) * sign, bool(outdoor[own].mean() > 0.5), solid))
    return found


def _near_faces(points: np.ndarray, faces: list[ScanFace], reach: float) -> np.ndarray:
    near = np.zeros(len(points), dtype=bool)
    order = np.argsort(points[:, 0])
    xs = points[order, 0]
    for face in faces:
        low, high = sorted((face.start[0], face.end[0]))
        index = order[slice(*np.searchsorted(xs, (low - reach, high + reach)))]
        relative = points[index, :2] - face.start
        along = relative @ face.direction
        near[index[(np.abs(relative @ face.facing) <= reach) & (along >= -reach) & (along <= face.length + reach)]] = True
    return near


def _other_directions(points: np.ndarray, known: list[float], limit: int) -> list[float]:
    """Directions of wall surface no main direction explains, from the local direction of thinned points."""
    cells = np.unique(np.floor(points[:, :2] / 0.05).astype(np.int64), axis=0) * 0.05
    if len(cells) < 20:
        return []
    neighbours = cKDTree(cells).query_ball_point(cells, 0.25)
    angles = []
    for index in neighbours:
        if len(index) < 5:
            continue
        values, vectors = np.linalg.eigh(np.cov(cells[index].T))
        if values[0] <= 0.03 * values[1]:
            angles.append(math.degrees(math.atan2(vectors[1, 1], vectors[0, 1])) % 180.0)
    histogram = np.bincount(np.round(angles).astype(int) % 180, minlength=180).astype(float) if angles else np.zeros(180)
    smooth = histogram + np.roll(histogram, 1) + np.roll(histogram, -1)
    found: list[float] = []
    while len(found) < limit and smooth.max() >= 12:
        angle = float(np.argmax(smooth))
        away = np.abs((np.arange(180) - angle + 90) % 180 - 90)
        smooth[away <= 3] = 0
        if all(abs((angle - math.degrees(value) + 90) % 180 - 90) > 3 for value in known):
            found.append(math.radians(angle))
    return found


def extract_faces(points: np.ndarray, seen: np.ndarray, outdoor: np.ndarray, settings: ScanWallSettings = ScanWallSettings(), ceilings: LowCeilings | None = None) -> list[ScanFace]:
    """Wall faces of ``points`` (x, y, height); ``seen``: vector from each point to its station."""
    if not len(points):
        return []
    faces: list[ScanFace] = []
    for theta in (0.0, math.pi / 2):  # the storey frame is turned onto the main walls
        faces += _faces_along(points, seen, outdoor, theta, settings, settings.min_length_m, ceilings)
    rest = ~_near_faces(points, faces, 0.05)
    points, seen, outdoor = points[rest], seen[rest], outdoor[rest]
    for theta in _other_directions(points, [0.0, math.pi / 2], settings.max_directions):
        added = _faces_along(points, seen, outdoor, theta, settings, 2 * settings.min_length_m, ceilings) if len(points) else []
        faces += added
        rest = ~_near_faces(points, added, 0.05)
        points, seen, outdoor = points[rest], seen[rest], outdoor[rest]
    return faces


def _circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares circle: centre and radius."""
    middle = xy.mean(axis=0)
    local = xy - middle
    solution, *_ = np.linalg.lstsq(np.column_stack((2 * local, np.ones(len(local)))), (local**2).sum(axis=1), rcond=None)
    return middle + solution[:2], math.sqrt(max(float(solution[2] + solution[:2] @ solution[:2]), 0.0))


def round_walls(points: np.ndarray, seen: np.ndarray, outdoor: np.ndarray, faces: list[ScanFace], settings: ScanWallSettings, ceilings: LowCeilings) -> tuple[list[ScanFace], list[ScanWall]]:
    """Walls on an arc, as short straight pieces, from the wall surface no straight face explains."""
    from scipy import ndimage

    rest = ~_near_faces(points, faces, 0.05)
    points, seen, outdoor = points[rest], seen[rest], outdoor[rest]
    if len(points) < 100:
        return [], []
    low = points[:, :2].min(axis=0)
    ij = np.floor((points[:, :2] - low) / ALONG_M).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 1)
    bits = np.zeros(shape, dtype=np.uint32)
    np.bitwise_or.at(bits, (ij[:, 0], ij[:, 1]), np.left_shift(np.uint32(1), np.clip(points[:, 2] / HEIGHT_M, 0, 31).astype(np.uint32)))
    cells = np.column_stack(np.nonzero(bits))
    tall = np.zeros(shape, dtype=bool)
    reach = (ceilings.tall(low + (cells + 0.5) * ALONG_M, settings.tall_m) / HEIGHT_M).astype(np.uint32)
    column = bits[cells[:, 0], cells[:, 1]]
    tall[cells[:, 0], cells[:, 1]] = (np.bitwise_count(column) >= 2 * settings.min_height_bins) & ((column >> reach) > 0)
    labels, count = ndimage.label(ndimage.binary_dilation(tall), structure=np.ones((3, 3)))
    member = np.where(tall[ij[:, 0], ij[:, 1]], labels[ij[:, 0], ij[:, 1]], 0)
    arcs = []
    for index in range(1, count + 1):
        xy = points[member == index, :2]
        if len(xy) < 100 or np.ptp(xy, axis=0).max() < settings.min_alone_m:
            continue
        middle = xy.mean(axis=0)
        centre, radius = _circle(xy)
        inner = np.abs(np.hypot(*(xy - centre).T) - radius) <= 0.06  # without what leans on the wall
        if inner.mean() >= 0.7:
            centre, radius = _circle(xy[inner])
        away = xy - centre
        off = np.abs(np.hypot(*away.T) - radius)
        if not 0.4 <= radius <= 30.0 or np.quantile(off, 0.8) > 0.03:
            continue
        reference = math.atan2(*(middle - centre)[::-1])
        turn = (np.arctan2(away[:, 1], away[:, 0]) - reference + math.pi) % (2 * math.pi) - math.pi
        first, last = np.quantile(turn, (0.005, 0.995))
        # flat enough to be a straight wall that is only rough, or too short to be a wall
        if (last - first) * radius < settings.min_alone_m or radius * (1 - math.cos((last - first) / 2)) < 0.05:
            continue
        way = points[:, :2] - centre
        from_ring = np.hypot(*way.T)[np.abs((np.arctan2(way[:, 1], way[:, 0]) - reference - (first + last) / 2 + math.pi) % (2 * math.pi) - math.pi) <= (last - first) / 2] - radius
        band, clear = (HALF_BAND + 0.5) * OFFSET_M, CLEAR * OFFSET_M
        if (np.abs(from_ring) <= band).sum() < MIN_CONTRAST * min((np.abs(from_ring - shift) <= band).sum() for shift in (-clear, clear)):
            continue  # clutter, as with the straight faces
        outwards = float(np.mean((seen[member == index] * away).sum(axis=1))) > 0
        arcs.append((centre, radius, reference + first, reference + last, outwards, bool(outdoor[member == index].mean() > 0.5)))
    new_faces: list[ScanFace] = []
    walls: list[ScanWall] = []
    for centre, radius, first, last, outwards, outside in arcs:
        thickness = settings.default_thickness_m
        other = [abs(radius - item[1]) for item in arcs if item[4] != outwards and np.hypot(*(item[0] - centre)) <= 0.10 and (radius > item[1]) == outwards]
        if other and settings.min_thickness_m <= min(other) <= settings.max_thickness_m:
            thickness = min(other)
            if not outwards:
                continue  # built from its outer face
        pieces = max(2, int(math.ceil((last - first) * radius / min(0.5, max(settings.min_length_m, math.sqrt(0.08 * radius))))))  # 1 cm off the arc
        angles = np.linspace(first, last, pieces + 1)
        ring = centre + radius * np.column_stack((np.cos(angles), np.sin(angles)))
        for a, b in zip(ring[:-1], ring[1:]):
            facing = ((a + b) / 2 - centre) * (1 if outwards else -1)
            line = b - a
            normal = np.asarray((-line[1], line[0])) / np.hypot(*line)
            new_faces.append(ScanFace(a, b, normal if normal @ facing > 0 else -normal, outside, np.ones(int(np.hypot(*line) / ALONG_M) + 1, dtype=bool)))
            walls.append(ScanWall(len(faces) + len(new_faces) - 1, 0.0, new_faces[-1].length, thickness, outside, "arc"))
    return new_faces, walls


def pair_faces(faces: list[ScanFace], settings: ScanWallSettings = ScanWallSettings()) -> list[ScanWall]:
    """Wall stretches: between two faces that look away from each other, else behind one face."""
    step = ALONG_M
    counts = [max(1, int(round(face.length / step))) for face in faces]
    partner = [np.full(count, -1, dtype=np.int64) for count in counts]
    distance = [np.full(count, np.inf) for count in counts]
    sheet = [np.full(count, -1, dtype=np.int64) for count in counts]
    for index, face in enumerate(faces):
        along = (np.arange(counts[index]) + 0.5) * step
        samples = face.start + np.outer(along, face.direction)
        for other_index, other in enumerate(faces):
            if other_index == index or float(face.facing @ other.facing) > -0.9995:  # 1.8 degrees
                continue
            relative = samples - other.start
            thickness, position = relative @ -other.facing, relative @ other.direction
            # a sheet, a panel or a glazing frame seen from both sides: both faces within the noise of one plane
            beside = (position >= 0) & (position <= other.length)
            sheet[index][beside & (np.abs(thickness) <= SHEET_M)] = other_index
            hit = beside & (thickness > SHEET_M) & (thickness <= settings.max_thickness_m) & (thickness < distance[index])
            distance[index][hit], partner[index][hit] = np.maximum(thickness[hit], settings.min_thickness_m), other_index
        plane = (sheet[index] >= 0) & (distance[index] > HIDDEN_M)
        distance[index][plane], partner[index][plane] = settings.min_thickness_m, sheet[index][plane]
    walls: list[tuple[float, ScanWall]] = []
    singles: list[ScanWall] = []
    for index, face in enumerate(faces):
        mutual = np.zeros(counts[index], dtype=bool)
        for other_index in np.unique(partner[index][partner[index] >= 0]).tolist():
            other = faces[other_index]
            mine = np.flatnonzero(partner[index] == other_index)
            points = face.start + np.outer((mine + 0.5) * step, face.direction)
            theirs = np.clip(((points - other.start) @ other.direction / step).astype(int), 0, counts[other_index] - 1)
            mine = mine[partner[other_index][theirs] == index]
            mutual[mine] = True
            if other_index < index:
                continue  # built from the other face
            flags = np.zeros(counts[index], dtype=bool)
            flags[mine] = True
            for a, b in _runs(flags, 4):
                if (b - a) * step >= settings.min_pair_m:
                    thickness = float(np.median(distance[index][a:b][flags[a:b]]))
                    walls.append(((b - a) * step, ScanWall(index, a * step, min(b * step, face.length), thickness, face.outdoor or other.outdoor,
                                                              "sheet" if np.median(sheet[index][a:b][flags[a:b]] == other_index) else "two-sided",
                                                              -1 if face.outdoor == other.outdoor else other_index if face.outdoor else index)))
        hidden = np.zeros(counts[index], dtype=bool)
        for other_index in np.unique(sheet[index][(sheet[index] >= 0) & ~mutual]).tolist():
            cells = np.flatnonzero((sheet[index] == other_index) & ~mutual)
            theirs = np.clip(((face.start + np.outer((cells + 0.5) * step, face.direction) - faces[other_index].start) @ faces[other_index].direction / step).astype(int), 0, counts[other_index] - 1)
            hidden[cells] = (partner[other_index][theirs] >= 0) & (partner[other_index][theirs] != index)
        measured = distance[index][mutual] if mutual.mean() >= 0.5 else np.zeros(0)
        for a, b in _runs(~mutual & ~hidden, 0):
            between = a > 0 and b < counts[index] and mutual[a - 1] and mutual[b]  # the wall goes on, only its back is not seen here
            if min(b * step, face.length) - a * step >= (settings.min_length_m if between else settings.min_single_m):
                singles.append(ScanWall(index, a * step, min(b * step, face.length), float(np.median(measured)) if len(measured) else settings.default_thickness_m, face.outdoor,
                                        "one-sided-measured" if len(measured) else "one-sided"))
    result: list[ScanWall] = []
    bands: list[Polygon] = []
    ordered = [wall for _, wall in sorted(walls, key=lambda item: -item[0])] + sorted(singles, key=lambda wall: wall.start - wall.end)
    for wall in ordered:
        band = wall_band(faces[wall.face], wall)
        beside = [bands[i] for i in STRtree(bands).query(band)] if bands else []
        covered = unary_union(beside).intersection(band).area / max(band.area, 1e-12) if beside else 0.0
        if wall.evidence.startswith("one-sided"):
            length = wall.end - wall.start
            alone = length < settings.min_alone_m and not (bands and len(STRtree(bands).query(_reach(faces[wall.face], wall), predicate="intersects")))
            if covered >= 0.5 or alone:
                continue
        elif covered >= 0.7:
            continue
        result.append(wall)
        bands.append(band)
    return result


def _reach(face: ScanFace, wall: ScanWall) -> Polygon:
    """The band of ``wall`` with what it may stand on: 0.10 m beside it, ``CORNER_M`` ahead of its ends."""
    return wall_band(face, replace(wall, start=wall.start - CORNER_M + 0.10, end=wall.end + CORNER_M - 0.10)).buffer(0.10)


def wall_band(face: ScanFace, wall: ScanWall) -> Polygon:
    a, b = face.start + face.direction * wall.start, face.start + face.direction * wall.end
    back = -face.facing * wall.thickness
    return Polygon([a, b, b + back, a + back])


def load_wall_points(source: Path, frame: Any, floor_z: float, top_m: float, project: Path | str) -> tuple[np.ndarray, ...]:
    """Thinned wall points of a storey cloud (x, y, height), the vector to where they were seen from and whether that was outdoors;
    last the wall, door and window points (x, y, height, class) for the glazing, the ceiling points (x, y, height), the
    plan points at the height of door frame heads, a sample of the laser rays (scanner, point) of the known stations and the plan
    points of the floor, and what the classes know as neither wall, floor nor ceiling (x, y, height, class; not plants and ground).

    A tripod scan names the station of every point (``point_source_id``); points without one are left out, their solid side is
    unknown.  A mobile scan has no stations, only the cameras along its way, and a cloud may name no station at all: then every
    point is seen from the nearest position with a free line to it (:func:`seen_from`)."""
    from samcloud.dxf.las_source import iter_source_chunks
    from samcloud.scan_cad.project import stations

    items = stations(project)
    known = {int(item["index"]): item for item in items if item.get("scanner_position") and item.get("index") is not None}
    mobile = [int(item["index"]) for item in items if not item.get("scanner_position") and item.get("camera_position") and item.get("index") is not None]
    views = [(item.get("scanner_position") or item.get("camera_position"), item.get("scene") == "outdoor") for item in items
             if item.get("scanner_position") or item.get("camera_position")]
    empty = np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, dtype=bool), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 6)), np.zeros((0, 2)), np.zeros((0, 4))
    if not views:
        return empty
    position, outside = np.full((65536, 3), np.nan), np.zeros(65536, dtype=bool)
    for index, item in known.items():
        position[index] = frame.to_local(np.asarray([item["scanner_position"]], dtype=float))[0] - (0, 0, floor_z)
        outside[index] = item.get("scene") == "outdoor"
    parts, ids, frames, low, heads, rays, floors, others = [], [], [], [], [], [], [], []
    free, free_parts = np.ones(65536, dtype=bool), []  # points of no station
    free[list(known)] = False
    grid = np.asarray((0.01, 0.01, 0.10))
    for chunk in iter_source_chunks(source, 5_000_000):
        names = {str(name).lower() for name in chunk.point_format.dimension_names}
        codes = np.asarray(chunk.classification)
        head = np.column_stack((chunk.x, chunk.y, chunk.z))[np.isin(codes, HEAD_CODES)]
        head = frame.to_local(head)
        head = head[(head[:, 2] - floor_z >= FRAME_HEAD_M[0]) & (head[:, 2] - floor_z <= FRAME_HEAD_M[1]), :2]
        heads.append(np.unique(np.floor(head / 0.02).astype(np.int64), axis=0) * 0.02 + 0.01)
        floor = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[codes == FLOOR_CODE])
        floors.append(np.unique(np.floor(floor[np.abs(floor[:, 2] - floor_z) <= 0.06, :2] / 0.03).astype(np.int64), axis=0) * 0.03 + 0.015)
        rest = ~np.isin(codes, NO_SCREEN_CODES)
        other = np.column_stack((frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[rest]) - (0, 0, floor_z), codes[rest]))
        other = other[(other[:, 2] >= 0.0) & (other[:, 2] <= top_m)]
        others.append(other[np.unique(np.floor(other / (0.03, 0.03, 0.10, 1.0)).astype(np.int64), axis=0, return_index=True)[1]])
        near = np.isin(codes, (WALL_CODE, 103, 104))
        framed = np.column_stack((frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[near]), codes[near]))
        framed[:, 2] -= floor_z
        framed = framed[(framed[:, 2] >= 0.0) & (framed[:, 2] <= top_m)]
        frames.append(framed[np.unique(np.floor(framed / (0.015, 0.015, 0.025, 1.0)).astype(np.int64), axis=0, return_index=True)[1]])
        ceiling = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[codes == 101])
        ceiling[:, 2] -= floor_z
        ceiling = ceiling[ceiling[:, 2] >= KNEE_M]
        low.append(ceiling[np.unique(np.floor(ceiling / 0.05).astype(np.int64), axis=0, return_index=True)[1]])
        if "point_source_id" in names:
            some = slice(None, None, RAY_STEP)
            ray = np.column_stack((position[np.asarray(chunk["point_source_id"])[some]], frame.to_local(np.column_stack((chunk.x[some], chunk.y[some], chunk.z[some]))) - (0, 0, floor_z)))
            ray = ray[np.isfinite(ray[:, 0])]
            rays.append(ray[np.unique(np.floor(ray / (1, 1, 1, 0.05, 0.05, 0.10)).astype(np.int64), axis=0, return_index=True)[1]])
        chosen = codes == WALL_CODE
        station = np.asarray(chunk["point_source_id"])[chosen] if "point_source_id" in names else np.zeros(int(chosen.sum()), dtype=np.uint16)
        local = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[chosen])
        local[:, 2] -= floor_z
        high = (local[:, 2] >= 0.20) & (local[:, 2] <= top_m)
        loose = local[high & (free[station] if "point_source_id" in names else True)]
        named = station[high & (free[station] if "point_source_id" in names else True)]
        first = np.unique(np.floor(loose / grid).astype(np.int64), axis=0, return_index=True)[1]
        free_parts.append(np.column_stack((loose[first], named[first])))
        keep = high & np.isfinite(position[station, 0]) & ("point_source_id" in names)
        local, station = local[keep], station[keep]
        if len(local):
            _, first = np.unique(np.column_stack((np.floor(local / grid).astype(np.int64), station)), axis=0, return_index=True)
            parts.append(local[first])
            ids.append(station[first])
    if not frames:
        return empty
    loose, frames = np.vstack(free_parts), np.vstack(frames)
    if parts:
        loose = loose[np.isin(loose[:, 3], mobile)]
        points, station = np.vstack(parts), np.concatenate(ids)
        seen, outdoor = position[station, :2] - points[:, :2], outside[station]
    else:
        points, seen, outdoor = np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, dtype=bool)
    if len(loose):
        places = frame.to_local(np.asarray([place for place, _ in views], dtype=float))
        outdoors = np.asarray([flag for _, flag in views])
        here = (places[:, 2] - floor_z >= 0.0) & (places[:, 2] - floor_z <= top_m) | outdoors  # a front is seen from the street too
        if here.any():
            view = seen_from(loose[:, :3], frames, places[here, :2], outdoors[here])
            points, seen = np.vstack((points, loose[:, :3])), np.vstack((seen, places[here][view, :2] - loose[:, :2]))
            outdoor = np.concatenate((outdoor, outdoors[here][view]))
    return points, seen, outdoor, frames, np.vstack(low), np.vstack(heads), np.vstack(rays or [empty[6]]), np.vstack(floors), np.vstack(others)


VIEWS_TRIED = 10  # indoors and as many outdoors
SIGHT_CELL_M = 0.05


def seen_from(points: np.ndarray, blocking: np.ndarray, views: np.ndarray, outdoors: np.ndarray) -> np.ndarray:
    """Index of the position (``views``, plan x, y) every point (x, y, height) was seen from: among the nearest ones the one with
    the fewest cells of wall, door or window surface (``blocking``: x, y, height) on the plan line to it."""
    low = np.minimum(blocking[:, :2].min(axis=0), views.min(axis=0)) - 1.0 if len(blocking) else views.min(axis=0) - 1.0
    span = np.maximum(points[:, :2].max(axis=0), views.max(axis=0)) - low
    solid = np.zeros(tuple(np.ceil(np.maximum(span, np.ptp(blocking[:, :2], axis=0) + 2.0 if len(blocking) else 0) / SIGHT_CELL_M).astype(int) + 2), dtype=bool)
    if len(blocking):
        bins = np.unique(np.column_stack((np.floor((blocking[:, :2] - low) / SIGHT_CELL_M), np.floor(blocking[:, 2] / HEIGHT_M))).astype(np.int64), axis=0)
        cells, count = np.unique(bins[:, :2], axis=0, return_counts=True)
        cells = cells[count >= 5]  # a surface, not a cable or a switch
        solid[cells[:, 0], cells[:, 1]] = True
    places, back = np.unique(np.floor(points[:, :2] / 0.02).astype(np.int64), axis=0, return_inverse=True)
    places = (places + 0.5) * 0.02
    near = np.column_stack([group[cKDTree(views[group]).query(places, k=min(VIEWS_TRIED, len(group)))[1].reshape(len(places), -1)]
                            for group in (np.flatnonzero(~outdoors), np.flatnonzero(outdoors)) if len(group)])
    around = places[cKDTree(places).query(places, k=min(16, len(places)))[1].reshape(len(places), -1)]
    around -= around.mean(axis=1, keepdims=True)
    xx, yy, xy = (around[..., 0] ** 2).sum(axis=1), (around[..., 1] ** 2).sum(axis=1), (around[..., 0] * around[..., 1]).sum(axis=1)
    along = 0.5 * np.arctan2(2.0 * xy, xx - yy)
    normal = np.column_stack((-np.sin(along), np.cos(along)))
    best, chosen = np.full(len(places), np.inf), np.zeros(len(places), dtype=np.int64)
    for column in range(near.shape[1]):
        line = views[near[:, column]] - places
        reach = np.maximum(np.hypot(*line.T), 1e-6)
        hits = np.zeros(len(places))
        leaves = 0.075 / np.maximum(np.abs((line * normal).sum(axis=1)) / reach, 0.1)  # where a slanting line has left the own surface, up to 5 cm thick
        for step in np.arange(0.075, min(float(reach.max()), 15.0), SIGHT_CELL_M / 2):
            on = np.flatnonzero((reach > step) & (leaves <= step))
            ij = np.floor((places[on] + line[on] * (step / reach[on])[:, None] - low) / SIGHT_CELL_M).astype(np.int64)
            hits[on] += solid[np.clip(ij[:, 0], 0, solid.shape[0] - 1), np.clip(ij[:, 1], 0, solid.shape[1] - 1)]
        better = hits < best
        best[better], chosen[better] = hits[better], near[better, column]
    return chosen[back.reshape(-1)]


def scan_walls(source: Path, frame: Any, floor_z: float, top_m: float, project: Path | str, settings: ScanWallSettings) -> ScanWalls | None:
    """Faces and walls of a storey cloud, None when nothing tells which side of a wall was seen."""
    settings = replace(settings, tall_m=min(settings.tall_m, top_m - 0.25))
    points, seen, outdoor, framed, ceiling, heads, rays, floor, others = load_wall_points(source, frame, floor_z, top_m, project)
    if not len(points):
        return None
    ceilings = LowCeilings.of(ceiling)
    faces = extract_faces(points, seen, outdoor, settings, ceilings)
    from samcloud.scan_cad.evidence import without_refuted_walls
    from samcloud.scan_cad.glazing import MAX_POST_M, glaze
    from samcloud.scan_cad.roof import sloped_wall_points
    from samcloud.scan_cad.screens import with_hidden_walls, with_screens

    arcs, arc_walls = round_walls(points, seen, outdoor, faces, settings, ceilings)
    unscanned = behind_closed_corners(faces, ceiling[:, :2])
    rooms = cKDTree(np.vstack((ceiling[:, :2], unscanned))) if len(ceiling) else None
    slopes = sloped_wall_points(points[~outdoor], ceiling)  # from outdoors the tiles are seen
    ceiling = np.vstack((ceiling, slopes[slopes[:, 2] >= KNEE_M]))
    walls = _fronts_in_storey(faces, pair_faces(faces, settings), rooms)
    scan = without_refuted_walls(ScanWalls(faces + arcs, walls + arc_walls, frame_heads=heads, ceiling=ceiling, rays=rays, frames=framed, floor=floor, others=others, unscanned=unscanned))
    scan = glaze(leaves_as_one_wall(scan, MAX_POST_M), framed, top_m)  # the panes stand in the whole wall, but in no wider one
    scan = without_reveals(with_screens(with_hidden_walls(leaves_as_one_wall(scan), others), others))
    scan = without_moved_leaves(scan)
    return without_open_leaves(scan, points) if top_m - 0.25 > FRAME_HEAD_M[1] else scan  # in a lower storey a wall is no taller than a door


def part_in_storey(start: np.ndarray, end: np.ndarray, ceiling: cKDTree | None) -> tuple[float, float]:
    """The part (metres from ``start``) of a front with rooms behind it: from the first to the last ceiling seen beside it.

    The front of a terraced house runs on along the neighbours, whose rooms no station has seen."""
    length = float(np.linalg.norm(end - start))
    if ceiling is None or length < ALONG_M:
        return 0.0, length
    axis = (end - start) / length
    at = np.arange(0.0, length + ALONG_M, ALONG_M)
    near = np.zeros(len(at), dtype=bool)
    for off in (-1.5, -1.0, 1.0, 1.5):  # beyond eaves and reveals
        near |= np.isfinite(ceiling.query(start + at[:, None] * axis + off * np.asarray((-axis[1], axis[0])), distance_upper_bound=0.25)[0])
    if not near.any():
        return (0.0, 0.0) if length <= 1.5 else (0.0, length)  # the end of a front; a long one belongs to rooms without ceiling points
    return float(at[near][0]), min(float(at[near][-1]), length)  # the reach of the query covers the side wall


def behind_closed_corners(faces: list[ScanFace], ceiling: np.ndarray) -> np.ndarray:
    """Plan points (0.25 m apart) behind the end of a front without any ceiling seen beside it, when the front ends at the corner
    with another front that has rooms of the storey behind it: a room nobody scanned, inside the house.  The front of a terraced
    house runs on along the neighbours and turns at no corner of its own."""
    points = [np.zeros((0, 2))]
    if not len(ceiling):
        return points[0]
    rooms = cKDTree(ceiling)
    outer = [face for face in faces if face.outdoor]

    def seen(face: ScanFace, along: np.ndarray) -> np.ndarray:
        behind = face.start + along[:, None] * face.direction
        return np.any([np.isfinite(rooms.query(behind - off * face.facing, distance_upper_bound=0.25)[0]) for off in (1.0, 1.5)], axis=0)

    sides = [face for face in outer if face.length >= 1.5 and seen(face, np.arange(0.0, face.length, 0.25)).any()]
    for front in sides:
        for sign in (-1, 1):
            axis = front.direction * sign
            tip, joined = (front.end if sign > 0 else front.start), True
            while joined:  # the same front behind a gap of the scan
                joined = False
                for other in outer:
                    ends = np.asarray((other.start, other.end)) - tip
                    along = ends @ axis
                    if (float(other.facing @ front.facing) > 0.99 and np.abs(ends @ front.facing).max() <= 2 * SHEET_M
                            and along.min() <= FRONT_GAP_M and along.max() > ALONG_M):
                        tip, joined = tip + axis * float(along.max()), True
            for side in sides:
                if abs(float(side.direction @ axis)) > 0.1 or float(side.facing @ axis) < 0.9:
                    continue
                ends = np.asarray((side.start, side.end)) - tip
                if np.abs(ends @ axis).max() <= FRONT_DEPTH_M and (ends @ front.facing).max() >= -FRONT_DEPTH_M and (ends @ front.facing).min() <= -1.5:
                    along = np.arange(0.0, abs(float((tip - (front.start if sign > 0 else front.end)) @ axis)), 0.25)
                    line = replace(front, start=tip, end=tip - axis * max(float(along[-1]), 0.25))
                    dark = ~seen(replace(line, facing=front.facing), along)
                    dark[int(np.argmin(dark)) if not dark.all() else len(dark):] = False  # from the corner to the first ceiling
                    points.append(tip - along[dark][:, None] * axis - 1.0 * front.facing)
    return np.vstack(points)


def _fronts_in_storey(faces: list[ScanFace], walls: list[ScanWall], ceiling: cKDTree | None) -> list[ScanWall]:
    result = []
    for wall in walls:
        if wall.exterior:
            face = faces[wall.face]
            if wall.room_face < 0:
                first, last = part_in_storey(face.start + face.direction * wall.start, face.start + face.direction * wall.end, ceiling)
                wall = replace(wall, start=wall.start + first, end=wall.start + last)
            else:  # a short piece of a longer room side: the ceiling may have a gap just there
                room = faces[wall.room_face]
                first, last = sorted(float((room.start + room.direction * at - face.start) @ face.direction) for at in part_in_storey(room.start, room.end, ceiling))
                wall = replace(wall, start=max(wall.start, first), end=min(wall.end, last))
        if wall.end - wall.start >= ALONG_M:  # the ceiling reaches only the end of the piece: nothing of it stands in the storey
            result.append(wall)
    return result


LEAF_GAP_M = 0.15
LEAVES_M = 0.60


def leaves_as_one_wall(scan: ScanWalls, widest_m: float = LEAVES_M) -> ScanWalls:
    """Two layers of an outer wall (facing and structure) with at most a cavity between them are one wall over both, up to ``widest_m``."""
    walls, faces = list(scan.walls), list(scan.faces)
    order = sorted((index for index, wall in enumerate(walls) if wall.exterior and wall.evidence == "two-sided"), key=lambda index: walls[index].start - walls[index].end)
    gone: set[int] = set()
    for index in order:
        for other in order:
            wall, layer = walls[index], walls[other]
            if index in gone or other in gone or index == other or layer.end - layer.start > wall.end - wall.start + 1e-9:
                continue
            face, second = faces[wall.face], faces[layer.face]
            if abs(float(face.direction @ second.direction)) < 0.9995:
                continue
            ends = [second.start + second.direction * at for at in (layer.start, layer.end)]
            low, high = sorted(float((end - face.start) @ face.direction) for end in ends)
            front = float(((ends[0] + ends[1]) / 2 - face.start) @ face.facing)
            back = front - layer.thickness * float(np.sign(second.facing @ face.facing))
            front, back = max(front, back), min(front, back)
            top, bottom = max(front, 0.0), min(back, -wall.thickness)
            if (min(high, wall.end) - max(low, wall.start) < 0.7 * (high - low) or max(back, -wall.thickness - front) > LEAF_GAP_M
                    or max(low - wall.start, 0.0) + max(wall.end - high, 0.0) > 0.3 * (wall.end - wall.start) or top - bottom > widest_m):
                continue
            if top > 0.0:
                faces.append(replace(face, start=face.start + face.facing * top, end=face.end + face.facing * top))
                wall = replace(wall, face=len(faces) - 1)
            walls[index] = replace(wall, thickness=top - bottom)
            gone.add(other)
    return replace(scan, faces=faces, walls=[wall for index, wall in enumerate(walls) if index not in gone]) if gone else scan


def without_reveals(scan: ScanWalls) -> ScanWalls:
    """Without the short stubs that stand square on a front and end free in the room, and those a cut front left alone.

    A stub with a door or passage at its end is wall, and so is one with two measured sides that is longer than the front is deep."""
    jambs = [middle + sign * axis * width / 2 for middle, axis, width, _ in _gaps(scan) for sign in (-1, 1)]
    jambs = cKDTree(jambs) if jambs else None
    bands = [wall_band(scan.faces[wall.face], wall) for wall in scan.walls]
    tree = STRtree(bands) if bands else None

    def reveal(index: int) -> bool:
        wall, face = scan.walls[index], scan.faces[scan.walls[index].face]
        if wall.end - wall.start > REVEAL_M or wall.thickness > 0.25 or wall.evidence.startswith("glazing"):
            return False
        if wall.evidence.startswith("one-sided") and len(tree.query(_reach(face, wall), predicate="intersects")) == 1:
            return True
        ends, tips = [], [face.start + face.direction * at - face.facing * wall.thickness / 2 for at in (wall.start, wall.end)]
        if jambs is not None and np.isfinite(jambs.query(tips, distance_upper_bound=0.10)[0]).any():
            return False
        for tip in tips:
            ends.append([scan.walls[j] for j in tree.query(Point(tip).buffer(0.10), predicate="intersects") if j != index])
        fronts = [any((other.exterior or other.evidence.startswith("glazing")) and abs(float(scan.faces[other.face].direction @ face.direction)) < 0.1 for other in end) for end in ends]
        if wall.evidence == "two-sided" and wall.end - wall.start > max([FRONT_DEPTH_M, *(other.thickness for end in ends for other in end)]):
            return False
        return any(fronts) and not all(ends)

    return replace(scan, walls=[wall for index, wall in enumerate(scan.walls) if not reveal(index)])


def without_open_leaves(scan: ScanWalls, points: np.ndarray) -> ScanWalls:
    """Without the door leaves that stand open in the room: hung beside a gap as wide as they are, square or slanted to it, or read as
    door for the most part, free at the other end and, unlike the short end of a wall, not measured above the head of a door."""
    from samcloud.scan_cad.glazing import DOOR_CODE

    bands = [wall_band(scan.faces[wall.face], wall) for wall in scan.walls]
    tree = STRtree(bands) if bands else None
    gaps = [gap for gap in _gaps(scan) if gap[2] <= LEAF_M[1]]
    high = points[points[:, 2] > FRAME_HEAD_M[1], :2]

    def leaf(index: int) -> bool:
        wall, face = scan.walls[index], scan.faces[scan.walls[index].face]
        length = wall.end - wall.start
        if not 0.45 <= length <= LEAF_M[1] or wall.evidence not in ("one-sided", "sheet"):
            return False
        tips = [face.start + face.direction * at - face.facing * wall.thickness / 2 for at in (wall.start, wall.end)]
        on_it = np.abs((scan.frames[:, :2] - face.start) @ face.facing) <= 0.06
        along_it = (scan.frames[:, :2] - face.start) @ face.direction
        codes = scan.frames[on_it & (along_it > wall.start) & (along_it < wall.end) & (scan.frames[:, 2] > 0.1) & (scan.frames[:, 2] < 1.9), 3]
        over = scan.ceiling[np.linalg.norm(scan.ceiling[:, :2] - (tips[0] + tips[1]) / 2, axis=1) < 0.5, 2] if len(scan.ceiling) else np.zeros(0)
        # read as a door: glass in its frame shows few points; under a low ceiling a wall is no taller than a door
        of_a_door = len(codes) >= 50 and float((codes == DOOR_CODE).mean()) >= 0.5 and len(over) > 0 and float(np.percentile(over, 10)) > FRAME_HEAD_M[1] + 0.3
        if length < LEAF_M[0] and not of_a_door:
            return False
        across = face.facing * wall.thickness / 2
        hung = [tip for tip in tips if any(other != index for other in tree.query(LineString([tip - across, tip + across]).buffer(0.15), predicate="intersects"))]
        if len(hung) != 1 or not of_a_door and not any(abs(width - length) <= 0.30 and abs(float(axis @ face.direction)) < 0.9 and min(
                float(np.linalg.norm(middle + side * axis * width / 2 - hung[0])) for side in (-1, 1)) <= 0.30 for middle, axis, width, _ in gaps):
            return False
        relative = high - face.start
        along = (relative @ face.direction)[np.abs(relative @ face.facing) <= 0.06]
        along = along[(along > wall.start + 0.10) & (along < wall.end - 0.10)]
        return len(np.unique(np.floor(along / ALONG_M))) * ALONG_M <= 0.25 * length

    return replace(scan, walls=[wall for index, wall in enumerate(scan.walls) if not leaf(index)])


def scan_plan_faces(scan: ScanWalls) -> list[Any]:
    """The faces as :class:`samcloud.ortho.vector.wall_lines.WallFace` for the 2D opening detection and the room outlines."""
    from samcloud.ortho.vector.wall_lines import WallFace

    return [WallFace("line", np.vstack((face.start, face.end)), line=LineString([tuple(face.start), tuple(face.end)]),
                     axis_snapped=bool(np.abs(face.direction).max() > 0.9998), facing=(float(face.facing[0]), float(face.facing[1]))) for face in scan.faces]


def _gaps(scan: ScanWalls) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Free stretches (middle, axis, width, thickness) of 0.6-4 m between two walls of one line, no other wall in them."""
    bands = [wall_band(scan.faces[wall.face], wall) for wall in scan.walls]
    tree = STRtree(bands) if bands else None
    lines = []
    for wall in scan.walls:
        face = scan.faces[wall.face]
        ends = [face.start + face.direction * at - face.facing * wall.thickness / 2 for at in (wall.start, wall.end)]
        lines.append((ends[0], ends[1], face.direction))
    found = []
    for i, (start, end, axis) in enumerate(lines):
        normal = np.asarray((-axis[1], axis[0]))
        for j, (other_start, other_end, other_axis) in enumerate(lines):
            if i == j or abs(float(axis @ other_axis)) < 0.9995:
                continue
            thickness = min(scan.walls[i].thickness, scan.walls[j].thickness)
            if max(abs(float((other_start - end) @ normal)), abs(float((other_end - end) @ normal))) > 0.05 + abs(scan.walls[i].thickness - scan.walls[j].thickness) / 2:
                continue
            width = min(float((other_start - end) @ axis), float((other_end - end) @ axis))  # only forward: every gap once per direction
            if not 0.60 <= width <= MAX_GAP_M:
                continue
            if scan.walls[j].thickness < scan.walls[i].thickness:  # beside a column the opening lies in the line of the wall
                middle = other_start if float((other_start - other_end) @ axis) < 0 else other_end
                middle = middle - axis * width / 2
            else:
                middle = end + axis * width / 2
            inside = Polygon([middle + axis * a * (width / 2 - 0.10) + normal * b * thickness / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            if not len(tree.query(inside, predicate="intersects")):
                found.append((middle, axis, width, thickness))
    return found


def _under_flat_ceiling(scan: ScanWalls, middle: np.ndarray, axis: np.ndarray, width: float, thickness: float, below: float = math.inf) -> bool:
    """The ceiling (one lower than ``below``) passes over the gap without a step: no lintel is there."""
    low = scan.ceiling[(scan.ceiling[:, 2] >= FRAME_HEAD_M[0]) & (scan.ceiling[:, 2] <= below)]
    if len(low) == 0:
        return False
    tree, along = cKDTree(low[:, :2]), np.arange(-width / 2 + 0.05, width / 2 - 0.04, 0.05)[:, None] * axis
    heights = []
    for off in (-1, 0, 1):
        far, at = tree.query(middle + along + off * (thickness / 2 + 0.30) * np.asarray((-axis[1], axis[0])), distance_upper_bound=0.08)
        if float(np.mean(far < np.inf)) < 0.8:
            return False
        heights.append(float(np.median(low[at[far < np.inf], 2])))
    return max(heights) - min(heights) <= 0.05


def _corner_gaps(scan: ScanWalls) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Free stretches (as :func:`_gaps`) between the end of a wall and the crossing wall ahead of it: a door front in a corner."""
    bands = [wall_band(scan.faces[wall.face], wall) for wall in scan.walls]
    tree = STRtree(bands) if bands else None
    found = []
    for i, wall in enumerate(scan.walls):
        face = scan.faces[wall.face]
        for at, sign in ((wall.start, -1), (wall.end, 1)):
            axis, end = sign * face.direction, face.start + face.direction * at - face.facing * wall.thickness / 2
            normal = np.asarray((-axis[1], axis[0]))
            corridor = Polygon([end + axis * a + normal * b * (wall.thickness / 2 + CORNER_M) for a, b in ((0.05, -1), (MAX_GAP_M, -1), (MAX_GAP_M, 1), (0.05, 1))])
            ahead = [(float(((np.asarray(bands[j].intersection(corridor).envelope.exterior.coords) - end) @ axis).min()), j)
                     for j in tree.query(corridor, predicate="intersects") if j != i and bands[j].intersection(corridor).area > 1e-6]
            if not ahead:
                continue
            width, j = min(ahead)
            if width >= 0.60 and abs(float(scan.faces[scan.walls[j].face].direction @ axis)) < 0.35:
                found.append((end + axis * width / 2, axis, width, wall.thickness))
    return found


RAY_DOOR = "scan-ray"  # evidence of a door laser rays passed, or whose closed leaf was seen: a hole measured in it is its glass, no window
LEAF_DOOR = "scan-leaf"  # its closed leaf was measured from edge to edge: a wider hole beside it is something hidden
JAMB_CELLS = 7  # looked at beside a door leaf, 0.35 m
LEAF_M = (0.55, 1.40)  # width of a door leaf
MOVED_LEAF = 0.05  # share of door points on a leaf seen closed in one scan and open in another


def _ray_hits(scan: ScanWalls, start: np.ndarray, axis: np.ndarray, normal: np.ndarray, thickness: float, columns: int) -> np.ndarray:
    """Rays through the plane at ``start``, per 5 cm along ``axis`` and per height bin from 0.2 to 2.0 m."""
    off = np.column_stack([(scan.rays[:, at:at + 2] - start) @ normal for at in (0, 3)])
    beyond = thickness / 2 + 0.15  # past the leaf and its handle
    crossing = np.flatnonzero((off[:, 0] * off[:, 1] < 0) & (np.abs(off[:, 0]) > thickness / 2) & (np.abs(off[:, 1]) > beyond))
    share = off[crossing, 0] / (off[crossing, 0] - off[crossing, 1])
    at = scan.rays[crossing, :3] + share[:, None] * (scan.rays[crossing, 3:] - scan.rays[crossing, :3])
    cells = np.floor(np.column_stack(((at[:, :2] - start) @ axis / ALONG_M, (at[:, 2] - 0.2) / HEIGHT_M))).astype(int)
    cells = cells[(cells >= 0).all(axis=1) & (cells[:, 0] < columns) & (cells[:, 1] < 9)]
    hits = np.zeros((columns, 9), dtype=int)
    np.add.at(hits, (cells[:, 0], cells[:, 1]), 1)
    return hits


def _doorways(hits: np.ndarray) -> list[tuple[int, int]]:
    """Runs of columns that rays pass from floor to head height."""
    return [(a, b) for a, b in _runs((hits >= 2).sum(axis=1) >= 6, 1)
            if (b - a) * ALONG_M >= 0.60 and hits[a:b, :3].any(axis=1).mean() >= 0.5]  # below 0.8 m a mirror or a hatch has not begun


JAMB_REACH_M = 0.25  # the open leaf and the depth of the frame hide this much of the opening from the rays


def _to_jambs(scan: ScanWalls, origin: np.ndarray, axis: np.ndarray, a: float, b: float, thickness: float) -> tuple[float, float]:
    """Ends (in columns from ``origin``) of the closed leaf in a stretch passed by rays: its plane goes on to the edges of the frame or of a crossing
    wall, which leave it over the height of a door.  An end without such an edge stays where the rays end.  The leaf that stands
    open in the other scan leaves the plane like a jamb, on the side it opens to: both sides are read, the wider one counts."""
    width = (b - a) * ALONG_M
    relative = scan.frames[:, :2] - origin - axis * (a + b) / 2 * ALONG_M
    along, across, height = relative @ axis, relative @ np.asarray((-axis[1], axis[0])), scan.frames[:, 2]
    near = (np.abs(along) <= width / 2 + JAMB_REACH_M + 0.05) & (np.abs(across) <= thickness / 2 + 0.12) & (height > 0.2) & (height < 1.9)
    along, across, bins = along[near], across[near], (height[near] / 0.1).astype(int)
    leaf = np.abs(along) < width / 2 - 0.05
    if leaf.sum() < 50:
        return a, b
    counts, edges = np.histogram(across[leaf], bins=np.arange(-thickness / 2 - 0.12, thickness / 2 + 0.13, 0.01))
    off = across - edges[counts.argmax()] - 0.005

    def end(side: int, front: int) -> float:
        for place in np.arange(width / 2, width / 2 + JAMB_REACH_M, 0.01):
            beside, edge = np.abs(side * along - place) <= 0.01, (front * off > HANDLE_M[0]) & (front * off < 0.12)
            if len(np.unique(bins[beside & edge])) >= 0.7 * 17:
                return float(np.median(side * along[edge & (np.abs(side * along - place - 0.01) <= 0.02)]))
            if len(np.unique(bins[beside & (np.abs(off) <= 0.015)])) < 0.5 * 17:
                break  # the leaf does not go on
        return width / 2

    low, high = max(((end(-1, front), end(1, front)) for front in (-1, 1)), key=sum)
    return (a + b) / 2 - low / ALONG_M, (a + b) / 2 + high / ALONG_M


def _moved_leaves(scan: ScanWalls) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Stretches (as :func:`_gaps`) of an inner wall surface that rays of another scan pass from floor to head height: a door
    that was closed in one scan and open in the other.  Glass lets rays through as well, but it is no surface, and the wall goes
    on at both jambs: a leaf that stands open in the room ends free."""
    found = []
    bands = [wall_band(scan.faces[wall.face], wall) for wall in scan.walls]
    tree = STRtree(bands) if bands else None

    def in_corner(jamb: np.ndarray, axis: np.ndarray) -> bool:
        ahead = LineString([jamb, jamb + axis * JAMB_CELLS * ALONG_M])
        return any(abs(float(scan.faces[scan.walls[j].face].direction @ axis)) < 0.35 and bands[j].distance(Point(jamb)) <= 0.15 for j in tree.query(ahead, predicate="intersects"))

    def goes_on(jamb: np.ndarray, axis: np.ndarray) -> bool:
        ahead = LineString([jamb, jamb + axis * JAMB_CELLS * ALONG_M])
        beside = tree.query(ahead, predicate="intersects")
        return ahead.difference(unary_union([bands[j].buffer(0.03) for j in beside])).length <= 0.10

    for wall in scan.walls:
        face = scan.faces[wall.face]
        if wall.exterior or wall.evidence.startswith("glazing") or wall.end - wall.start < 0.60 or not len(scan.rays):
            continue
        origin = face.start - face.facing * wall.thickness / 2
        hits = _ray_hits(scan, origin, face.direction, face.facing, wall.thickness, len(face.solid))
        within = hits.copy()
        within[:int(wall.start / ALONG_M)] = within[int(math.ceil(wall.end / ALONG_M)):] = 0
        for a, b in _doorways(within):
            framed = True
            for at, axis, side in ((a, -face.direction, slice(max(a - JAMB_CELLS, 0), max(a - 1, 0))), (b, face.direction, slice(b + 1, b + JAMB_CELLS))):
                jamb, beside = origin + face.direction * at * ALONG_M, (hits[side] >= 2).sum(axis=1)
                if in_corner(jamb, axis):
                    continue  # beyond the crossing wall lies the next room
                framed &= goes_on(jamb, axis) and (not len(beside) or bool(np.median(beside) <= 3))  # else the whole surface was moved or lets rays through
            if framed and (b - a) * ALONG_M <= 2.60 and face.solid[a:b].mean() >= 0.8:
                a, b = _to_jambs(scan, origin, face.direction, a, b, wall.thickness)
                found.append((origin + face.direction * ((a + b) / 2 * ALONG_M), face.direction, (b - a) * ALONG_M, wall.thickness))

    def leaf_seen(middle: np.ndarray, axis: np.ndarray, width: float, thickness: float) -> bool:
        """Door points on the closed surface.  Rays also pass a plain wall: what a scanner saw in a pane lies behind it."""
        relative = scan.frames[:, :2] - middle
        on = (np.abs(relative @ axis) < width / 2) & (np.abs(relative @ np.asarray((-axis[1], axis[0]))) <= thickness / 2 + 0.05) & (scan.frames[:, 2] < FRAME_HEAD_M[0])
        return on.sum() < 100 or float(np.mean(scan.frames[on, 3] == 103)) >= MOVED_LEAF

    return [door for door in found if leaf_seen(*door)]


def without_moved_leaves(scan: ScanWalls) -> ScanWalls:
    """Without the leaf of a door that was closed in one scan (:func:`_moved_leaves`) where another scan saw it standing open: hung
    at a jamb of that door, square or slanted to it, and passed by the rays of the scan that saw it closed."""
    doors = _moved_leaves(scan)

    def leaf(wall: ScanWall) -> bool:
        face = scan.faces[wall.face]
        if not LEAF_M[0] <= wall.end - wall.start <= LEAF_M[1] or wall.evidence not in ("one-sided", "sheet"):
            return False
        start = face.start + face.direction * wall.start - face.facing * wall.thickness / 2
        tips = (start, start + face.direction * (wall.end - wall.start))
        if not any(abs(float(axis @ face.direction)) < 0.9 and min(float(np.linalg.norm(middle + side * axis * width / 2 - tip)) for side in (-1, 1) for tip in tips) <= 0.30
                   for middle, axis, width, _ in doors):
            return False
        hits = _ray_hits(scan, start, face.direction, face.facing, wall.thickness, int(math.ceil((wall.end - wall.start) / ALONG_M)))
        return bool(((hits >= 2).sum(axis=1) >= 6).mean() >= 0.8)

    return replace(scan, walls=[wall for wall in scan.walls if not leaf(wall)]) if doors else scan


CLOSED_LEAF_M = (0.75, 1.40)  # an entrance leaf; wider stretches are gates and claddings
SOLID_BEYOND_M = 1.0  # a wall read from its surface may end inside the leaf
LEAF_BEYOND_M = 0.60  # the leaf may reach past the wall read from its surface
LEAF_RAIL = 0.45  # share of its width that is door above the glass; measured 0.68 at an entrance, at most 0.11 at a window
LEAF_GLASS = 0.25  # share that is glass between 1.1 and 1.8 m; measured 0.38


def _closed_leaves(scan: ScanWalls) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Stretches (as :func:`_gaps`) of an outer wall that are a glazed door leaf from the floor to its head: an entrance that
    stayed closed in every scan, also one with a fixed panel beside it.

    Door below 1 m, glass above, door again over the glass.  A leaf without glass looks like a cladding up to the ceiling, a gate
    or a part of the wall called door by mistake: it is not drawn."""
    from samcloud.scan_cad.glazing import DOOR_CODE, WINDOW_CODE

    points, found = scan.frames[(scan.frames[:, 2] > 0.2) & (scan.frames[:, 2] < 2.2)], []
    for wall in scan.walls:
        if not wall.exterior or wall.end - wall.start < CLOSED_LEAF_M[0]:
            continue
        face = scan.faces[wall.face]
        length = wall.end - wall.start + 2 * LEAF_BEYOND_M
        origin = face.start + face.direction * (wall.start - LEAF_BEYOND_M) - face.facing * wall.thickness / 2
        along, across = (points[:, :2] - origin) @ face.direction, np.abs((points[:, :2] - origin) @ face.facing)
        near = (along >= 0) & (along < length) & (across < wall.thickness / 2 + 0.12)
        cells = (along[near] / ALONG_M).astype(int), ((points[near, 2] - 0.2) / 0.1).astype(int).clip(0, 19)

        def share(*code: int) -> np.ndarray:
            counts = np.zeros((int(math.ceil(length / ALONG_M)) + 1, 20))
            np.add.at(counts, cells, np.isin(points[near, 3], code) if code else 1)
            return counts

        every = share()
        door, glass = (every >= 2) & (share(DOOR_CODE) > 0.4 * every), (every >= 2) & (share(WINDOW_CODE) > 0.4 * every)
        beside = [((pane.center - origin) @ face.direction, pane.width / 2) for pane in scan.windows
                  if abs(float(pane.axis @ face.direction)) > 0.98 and abs(float((pane.center - origin) @ face.facing)) <= 0.40]
        for a, b in _runs(door[:, :8].sum(axis=1) >= 6, 2):
            low, high = a * ALONG_M, b * ALONG_M
            for middle, half in beside:  # the panel beside the leaf is door below its pane too
                low, high = middle + half if middle - half < low < middle + half else low, middle - half if middle - half < high < middle + half else high
            leaf = slice(int(round(low / ALONG_M)), int(round(high / ALONG_M)))
            if (min(high, length - LEAF_BEYOND_M) - max(low, LEAF_BEYOND_M) >= 0.60 and CLOSED_LEAF_M[0] <= high - low <= CLOSED_LEAF_M[1]
                    and glass[leaf, 9:16].mean() >= LEAF_GLASS and door[leaf, 16:].mean(axis=0).max() >= LEAF_RAIL):
                found.append((origin + face.direction * (low + high) / 2, face.direction, high - low, wall.thickness))
    return found


LEAF_TILT = 0.02
SOLID_LEAF_M = (0.70, 2.40)  # one leaf or two
STEP_M = 0.005  # a leaf lies this far before or behind the wall beside it; a stretch of wall called door is flush with it
HANDLE_M = (0.025, 0.09)  # reach of a handle from the leaf
HANDLE_HEIGHT_M = (0.85, 1.20)
WALL_BEHIND_M = (0.05, 0.50)


def _solid_leaves(scan: ScanWalls) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Stretches (as :func:`_gaps`) of a wall that are a closed door leaf without glass (a front door, a lift): one plane of door points
    from the floor to the height of a door, set back from or before the wall beside it, with a handle.  Not where the wall goes on
    behind it: that is the front of a built-in."""
    from samcloud.scan_cad.glazing import DOOR_CODE

    points, found = scan.frames[scan.frames[:, 2] > 0.1], []
    for wall in scan.walls:
        if wall.evidence == "arc" or wall.end - wall.start < 0.30:
            continue
        face = scan.faces[wall.face]
        length = wall.end - wall.start + 2 * SOLID_BEYOND_M
        origin = face.start + face.direction * (wall.start - SOLID_BEYOND_M)
        relative = points[:, :2] - origin
        along, across = relative @ face.direction, relative @ face.facing
        near = (along >= 0) & (along < length) & (across < 0.12) & (across > -WALL_BEHIND_M[1])
        along, across, height, code = along[near], across[near], points[near, 2], points[near, 3]
        door, front = code == DOOR_CODE, across > -0.12
        columns = int(math.ceil(length / ALONG_M)) + 1
        column = (along / ALONG_M).astype(int)

        def raster(chosen: np.ndarray) -> np.ndarray:
            counts = np.zeros((columns, 18))
            low = chosen & (height < 1.9)
            np.add.at(counts, (column[low], ((height[low] - 0.1) / 0.1).astype(int)), 1)
            return counts

        def framed(low: float, high: float, leaf: float) -> bool:
            """Edges out of the plane of the leaf on both sides and over it: the frame of a lift, which has no handle."""
            edge = (np.abs(across - leaf) > HANDLE_M[0]) & (np.abs(across - leaf) < 0.12)
            sides = [edge & (np.abs(along - place) <= 0.08) & (height < 1.9) for place in (low, high)]
            head = edge & (height > 1.95) & (height < 2.35) & (along > low) & (along < high)
            return (all(len(np.unique((height[side] / 0.1).astype(int))) >= 0.7 * 18 for side in sides)
                    and len(np.unique(column[head])) >= 0.7 * (high - low) / ALONG_M)

        def between_jambs(a: int, b: int) -> tuple[int, int]:
            """The door points go on over the wall beside the leaf: the leaf is what lies between the two jambs."""
            inside = door & front & (column >= a) & (column < b) & (height < 1.9)
            if not inside.any():
                return a, b
            off = np.abs(across - np.median(across[inside]))
            jambs = np.flatnonzero(((raster((off > HANDLE_M[0]) & (off < 0.12)) >= 1).mean(axis=1) >= 0.9)[a:b + 1]) + a
            return (int(jambs[0]), int(jambs[-1]) + 1) if len(jambs) and LEAF_M[0] <= (jambs[-1] - jambs[0]) * ALONG_M <= LEAF_M[1] else (a, b)

        every, doors = raster(front), raster(front & door)
        filled = ((every >= 2) & (doors > 0.5 * every)).mean(axis=1)
        heads = np.zeros(columns, dtype=bool)
        heads[column[front & door & (height > 1.95) & (height < 2.35)]] = True
        runs = []
        for a, b in _runs(filled >= 0.45, 2):  # two doors side by side: the whole leaf is parted from the one with notices
            runs += [(a, b)] if (b - a) * ALONG_M <= SOLID_LEAF_M[1] else [(a + first, a + last) for first, last in _runs(filled[a:b] >= 0.9, 2)]
        # notices on the leaf or a table before it: the head of the frame over it, door on both sides or as wide as the head, the surface goes on
        noticed = [(a, b) for (a, end), (start, b) in zip(runs, runs[1:]) if (b - a) * ALONG_M <= LEAF_M[1] and heads[a:b].mean() >= 0.8
                   and (every[end:start] >= 2).mean() >= 0.7 and filled[a:b].mean() >= 0.45]
        noticed += [(a, b) for a, b in (between_jambs(*run) for run in _runs(heads, 1)) if (b - a) * ALONG_M <= LEAF_M[1] and (every[a:b] >= 2).mean() >= 0.6 and filled[a:b].mean() >= 0.35]
        taken: list[tuple[int, int]] = []
        for a, b in [*runs, *noticed]:
            low, high = a * ALONG_M, b * ALONG_M
            if any(a < end and start < b for start, end in taken) or not SOLID_LEAF_M[0] <= high - low <= SOLID_LEAF_M[1]:
                continue
            if min(high, length - SOLID_BEYOND_M) - max(low, SOLID_BEYOND_M) < (0.10 if (a, b) in noticed else 0.30) or (a, b) not in noticed and filled[a:b].mean() < 0.65:
                continue
            inside = (along > low + 0.05) & (along < high - 0.05) & front
            leaf = float(np.median(across[inside & door]))
            low_door = inside & door & (height < 1.9) & (np.abs(across - leaf) <= 0.04)
            tilt = float(np.polyfit(along[low_door], across[low_door], 1)[0]) if (a, b) in noticed and low_door.sum() >= 50 else 0.0
            plane = leaf + float(np.clip(tilt, -LEAF_TILT, LEAF_TILT)) * (along - (low + high) / 2)  # never quite parallel to the wall
            if np.mean(np.abs(across - plane)[inside & door & (height < 1.9)] <= (0.015 if (a, b) in noticed else 0.01)) < 0.7:
                continue  # no plane: a leaf that stands open, or door points of several things
            steps = []
            for first, last in ((low - 0.35, low - 0.05), (high + 0.05, high + 0.35)):
                beside = (along > first) & (along < last) & ~door & front & (height < 1.9)
                if beside.sum() >= 40:
                    steps.append(abs(float(np.median(across[beside])) - leaf))
            if (not steps or max(steps) < STEP_M) and not ((a, b) in noticed and framed(low, high, leaf)):
                continue
            off = across - leaf
            handle = inside & (height > HANDLE_HEIGHT_M[0]) & (height < HANDLE_HEIGHT_M[1]) & (off > HANDLE_M[0]) & (off < HANDLE_M[1])
            if (handle.sum() < 10 or np.ptp(np.percentile(along[handle], [10, 90])) > 0.25) and not framed(low, high, leaf):
                continue
            behind = raster((off < -WALL_BEHIND_M[0]) & ~door)[a:b]
            if (behind >= 2).mean() >= 0.5:
                continue
            taken.append((a, b))
            found.append((origin + face.direction * (low + high) / 2 - face.facing * wall.thickness / 2, face.direction, high - low, wall.thickness))
    return found


GLASS_LEAF_SILL_M, GLASS_LEAF_HEAD_M = 0.25, 2.70


def _glass_leaves(scan: ScanWalls, stretches: list[tuple[np.ndarray, np.ndarray, float, float]]) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Those of ``stretches`` (gaps) and of the panes down to the floor that are the closed leaf of a glass door: glass between two
    stiles of door points and a handle on one of them, and the second leaf beside it.  A window has a parapet."""
    from samcloud.scan_cad.glazing import DOOR_CODE, WINDOW_CODE

    panes = [(pane.center, pane.axis, pane.width, pane.thickness) for pane in scan.windows if pane.leaf and pane.sill <= GLASS_LEAF_SILL_M and FRAME_HEAD_M[0] <= pane.head <= GLASS_LEAF_HEAD_M]
    found, second = [], []
    for middle, axis, width, thickness in panes + stretches:
        if not SOLID_LEAF_M[0] <= round(width, 3) <= CLOSED_LEAF_M[1]:
            continue
        relative = scan.frames[:, :2] - middle
        along, across = relative @ axis, relative @ np.asarray((-axis[1], axis[0]))
        near = (np.abs(along) <= width / 2 + 0.25) & (np.abs(across) <= 0.30) & (scan.frames[:, 2] > 0.3) & (scan.frames[:, 2] < 1.9)
        along, across, height, code = along[near], across[near], scan.frames[near, 2], scan.frames[near, 3]
        if not (code == DOOR_CODE).any():
            continue
        off = across - float(np.median(across[code == DOOR_CODE]))
        plane = np.abs(off) <= 0.06
        stiles = [(side * along >= width / 2 - 0.15) & (side * along <= width / 2 + 0.25) for side in (-1, 1)]
        if any(len(np.unique((height[stile & plane & (code == DOOR_CODE)] / 0.1).astype(int))) < 0.7 * 16 for stile in stiles):
            continue
        glass = plane & (code == WINDOW_CODE) & (np.abs(along) < width / 2 - 0.15)
        cells = np.unique(np.floor(np.column_stack((along[glass], height[glass])) / 0.10).astype(int), axis=0)
        if len(cells) < 0.5 * (width - 0.30) * 1.6 / 0.01:
            continue

        def handle(chosen: np.ndarray) -> bool:
            """More at the height of a handle than the profile of the stile, which goes on above it."""
            place = np.floor(np.column_stack((along[chosen] / 0.02, off[chosen] / 0.01))).astype(int) @ (1000, 1)
            low, high = ((height[chosen] > a) & (height[chosen] < b) for a, b in (HANDLE_HEIGHT_M, (1.30, 1.65)))
            grip = low & ~np.isin(place, place[high])
            return bool(grip.sum() >= max(20, 3 * (high & ~np.isin(place, place[low])).sum()) and np.ptp(np.percentile(along[chosen][grip], [10, 90])) <= 0.20)

        out = (np.abs(off) > HANDLE_M[0]) & (np.abs(off) < HANDLE_M[1] + 0.03)
        (found if any(handle(out & stile & side) for stile in stiles for side in (off > 0, off < 0)) else second).append((middle, axis, width, thickness))
    return found + [leaf for leaf in second if any(
        abs(float(leaf[1] @ axis)) > 0.99 and abs(float((leaf[0] - middle) @ (-axis[1], axis[0]))) <= 0.10
        and abs(abs(float((leaf[0] - middle) @ axis)) - (leaf[2] + width) / 2) <= 0.20 for middle, axis, width, _ in found)]


JAMB_REACH_M = 0.20


def without_free_standing_doors(scan: ScanWalls, openings: list[Any], upm: float) -> list[Any]:
    """Without the doors no wall goes on from at either jamb (one alongside does not count): a frame, a cupboard or a shelf."""
    bands = STRtree([wall_band(scan.faces[wall.face], wall) for wall in scan.walls])

    def stands_free(opening: Any) -> bool:
        middle, reach = np.asarray(opening.center, dtype=float) / upm, float(opening.width) / upm / 2
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        return not any(len(bands.query(LineString([middle + axis * side * reach, middle + axis * side * (reach + JAMB_REACH_M)]), predicate="dwithin", distance=0.10))
                       for side in (-1, 1))

    return [opening for opening in openings if opening.kind != "DOOR" or not stands_free(opening)]


def scan_openings(scan: ScanWalls, known: list[Any], floor: np.ndarray, door: np.ndarray, window: np.ndarray, grid: Any, upm: float) -> list[Any]:
    """``known`` (2D openings) with the doors and passages the walls themselves show: a stretch with surface only above it
    (lintel), or a gap in the line of a wall.

    A door frame has a head at 2.0-2.3 m across the gap, a passage is open up to its lintel or the ceiling.
    A stretch hidden behind furniture has no floor and no door points in it and stays wall.  Passages come from the walls
    only, and a glazed door called window becomes a door when its open leaf stands beside it."""
    from samcloud.ortho.vector.indoor import Opening

    def share(mask: np.ndarray, middle: np.ndarray, axis: np.ndarray, width: float, depth: float) -> float:
        normal = np.asarray((-axis[1], axis[0]))
        points = (middle + np.linspace(-0.45, 0.45, 61)[:, None, None] * width * axis + np.linspace(-0.5, 0.5, 61)[None, :, None] * depth * normal).reshape(-1, 2) * upm
        columns = np.floor((points[:, 0] - grid.min_x) / grid.pixel_size).astype(int)
        rows = np.floor((grid.max_y - points[:, 1]) / grid.pixel_size).astype(int)
        inside = (rows >= 0) & (rows < grid.height) & (columns >= 0) & (columns < grid.width)
        return float((mask[rows[inside], columns[inside]] > 0).sum() / len(points))

    heads = cKDTree(scan.frame_heads) if len(scan.frame_heads) else None

    def framed(middle: np.ndarray, axis: np.ndarray, width: float, thickness: float) -> bool:
        """The head of a frame runs across the gap.  A low ceiling that goes on at one height in front, across and behind is none."""
        if heads is None or _under_flat_ceiling(scan, middle, axis, width, thickness, FRAME_HEAD_M[1]):
            return False
        stations = middle + np.arange(-width / 2 + 0.05, width / 2 - 0.04, 0.05)[:, None] * axis
        return float(np.mean(heads.query(stations, distance_upper_bound=thickness / 2 + 0.05)[0] < np.inf)) >= 0.8

    def rays_pass(middle: np.ndarray, axis: np.ndarray, width: float, thickness: float) -> bool:
        """Rays pass the gap over its whole width from floor to head height."""
        hits = _ray_hits(scan, middle - axis * width / 2, axis, np.asarray((-axis[1], axis[0])), thickness, int(round(width / ALONG_M)))
        return any((b - a) * ALONG_M >= 0.8 * width for a, b in _doorways(hits))

    candidates = _gaps(scan)
    gaps = len(candidates)
    for wall in scan.walls:
        face = scan.faces[wall.face]
        first, last = int(round(wall.start / ALONG_M)), min(int(round(wall.end / ALONG_M)), len(face.solid))
        for a, b in _runs(~face.solid[first:last], 1):
            if 0.60 <= (b - a) * ALONG_M <= 6.0:
                middle = face.start + face.direction * ((first + (a + b) / 2) * ALONG_M) - face.facing * wall.thickness / 2
                candidates.append((middle, face.direction, (b - a) * ALONG_M, wall.thickness))
    measured = len(candidates)
    candidates += _corner_gaps(scan)  # before the fanlights: the glass above one door may have several panes
    corners = len(candidates)
    candidates += [(pane.center, pane.axis, pane.width, pane.thickness) for pane in scan.fanlights]
    closed = len(candidates)
    candidates += _closed_leaves(scan)
    solid = len(candidates)
    candidates += _solid_leaves(scan)
    glass = len(candidates)
    candidates += _glass_leaves(scan, candidates[:gaps])
    leaves = len(candidates)
    candidates += _moved_leaves(scan)

    def overlaps(opening: Any, middle: np.ndarray, axis: np.ndarray, width: float) -> bool:
        centre, reach = np.asarray(opening.center, dtype=float) / upm, float(opening.width) / upm / 2
        other = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        if abs(float(other @ axis)) < 0.35:  # two fronts that meet in a corner are two openings
            return LineString([centre - other * reach, centre + other * reach]).intersects(LineString([middle - axis * width / 2, middle + axis * width / 2]))
        return float(np.linalg.norm(centre - middle)) < width / 2 + reach

    def on_closed_wall(opening: Any) -> bool:
        """The wall surface runs through the opening and no door leaf is in it."""
        middle, width = np.asarray(opening.center, dtype=float) / upm, float(opening.width) / upm
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        if share(door, middle, axis, width, 0.40) >= 0.03:
            return False
        for wall in scan.walls:
            face = scan.faces[wall.face]
            if abs(float(face.direction @ axis)) < 0.98 or abs(float((middle - face.start) @ face.facing)) > wall.thickness + 0.15:
                continue
            at = float((middle - face.start) @ face.direction)
            first, last = int(round((at - width / 2) / ALONG_M)), int(round((at + width / 2) / ALONG_M))
            if first >= 0 and last > first and face.solid[first:last].sum() >= 0.8 * (last - first):
                return True
        return False

    def in_pane(middle: np.ndarray, axis: np.ndarray, width: float) -> bool:
        """A window pane fills the place: its frame is window or without door points above a parapet, or next to no door point is in it."""
        from samcloud.scan_cad.glazing import FANLIGHT_SILL_M, MIN_WINDOW_FRAME

        for pane in scan.windows:
            relative = middle - pane.center
            if abs(float(pane.axis @ axis)) > 0.98 and abs(float(relative @ (-pane.axis[1], pane.axis[0]))) <= 0.40 and abs(float(relative @ pane.axis)) < pane.width / 2:
                return 0.5 < pane.sill < FANLIGHT_SILL_M and (pane.window_frame >= MIN_WINDOW_FRAME or not pane.leaf) or share(door, middle, axis, width, pane.thickness + 0.10) < 0.15
        return False

    result = [opening for opening in known if opening.kind != "passage" and not (opening.kind == "DOOR" and (on_closed_wall(opening) or in_pane(
        np.asarray(opening.center, dtype=float) / upm, np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)]), float(opening.width) / upm)))]
    result = without_free_standing_doors(scan, result, upm)
    for index, (middle, axis, width, thickness) in enumerate(candidates):
        beside = [opening for opening in result if overlaps(opening, middle, axis, width)]
        if closed <= index < leaves:  # an opening in the next wall behind the entrance is another one
            beside = [opening for opening in beside if abs(float((np.asarray(opening.center, dtype=float) / upm - middle) @ (-axis[1], axis[0]))) <= 0.40]
        proved = index >= leaves or index < gaps and width <= LEAF_M[1] and rays_pass(middle, axis, width, thickness)
        if proved:  # measured exactly by jambs or laser rays, but a double door may have opened one leaf only
            exact = {"center": (float(middle[0] * upm), float(middle[1] * upm)), "width": width * upm}
            result = [replace(opening, evidence=RAY_DOOR, **(exact if opening.width <= 1.3 * width * upm else {}))
                      if opening.kind == "DOOR" and any(opening is other for other in beside) else opening for opening in result]
        if solid <= index < leaves:
            result = [replace(opening, evidence=LEAF_DOOR, center=(float(middle[0] * upm), float(middle[1] * upm)), width=width * upm)
                      if opening.kind == "DOOR" and opening.width <= 1.3 * width * upm and any(opening is other for other in beside) else opening for opening in result]
        if any(opening.kind != "WINDOW" for opening in beside) or not glass <= index < leaves and in_pane(middle, axis, width):
            continue
        doors, free = share(door, middle, axis, width, thickness + 0.10), share(floor, middle, axis, width, thickness)
        leaf = share(door, middle, axis, width + 0.20, 2 * width)  # an open leaf stands beside its opening
        is_door = width <= 2.60 and (doors >= 0.15 or free >= 0.2 and leaf >= 0.01 or index < gaps and leaf >= 0.05)
        is_door = is_door or index < gaps and max(free, doors) >= 0.1 and framed(middle, axis, width, thickness) or index >= corners
        if measured <= index < corners:  # only a frame closes a corner
            is_door = (doors + share(window, middle, axis, width, thickness + 0.10) >= 0.1 or free >= 0.2 and leaf >= 0.02) and framed(middle, axis, width, thickness)
            if not is_door:
                continue
        if not is_door and (beside or free < 0.5 or share(window, middle, axis, width, thickness + 0.10) >= 0.2):
            continue
        result = [opening for opening in result if not any(opening is other for other in beside)]
        result.append(Opening("DOOR" if is_door else "passage", (float(middle[0] * upm), float(middle[1] * upm)), width * upm,
                              math.atan2(axis[1], axis[0]) % math.pi, thickness * upm, evidence=LEAF_DOOR if solid <= index < leaves else RAY_DOOR if is_door and (proved or closed <= index < leaves) else "scan-wall", class_evidence=doors))
    return result


PARAPET_M = 0.60  # below it a window has its wall, a door its leaf or nothing
ONE_WAY_M = 0.60  # between two door leaves there is room to stand
REVEAL = "; in front of the door of this way"  # evidence of the wider of two such openings
OPEN_DOOR_M = 1.20  # an open stretch no wider than a door parts two rooms like one: the way from a washroom to its toilets
LEAF_NOISE_M = 0.10  # a leaf is found this close to its points
SAME_DOOR_M = 0.10  # the refinement moves a door it keeps by no more
OPEN_DOOR = "; as wide as a door, without a leaf"
NO_LEAF = dict.fromkeys(("leaf_angle_deg", "leaf_direction_deg", "leaf_mode", "hinge_side", "swing_side", "leaf_detected", "leaf_hinge", "leaf_free"))


def _in_opening(points: np.ndarray, opening: Any, upm: float) -> np.ndarray:
    """The points (x, y, height, class) in the wall within the width of an opening."""
    axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
    relative = points[:, :2] - np.asarray(opening.center, dtype=float) / upm
    inside = (np.abs(relative @ axis) < float(opening.width) / upm / 2 - 0.05) & (np.abs(relative @ (-axis[1], axis[0])) < float(opening.wall_thickness) / upm / 2 + 0.10)
    return points[inside]


def without_doors_above_parapets(scan: ScanWalls, openings: list[Any], upm: float) -> list[Any]:
    """``openings`` without the doors that are the window or the hatch above a parapet: frame and leaf points at chest height and none
    below, where the wall goes on or no floor runs through."""
    from samcloud.scan_cad.glazing import DOOR_CODE, WINDOW_CODE

    floor = cKDTree(scan.floor) if len(scan.floor) else None

    def above_parapet(opening: Any) -> bool:
        points = _in_opening(scan.frames, opening, upm)
        leaf, low, chest = np.isin(points[:, 3], (DOOR_CODE, WINDOW_CODE)), points[:, 2] < PARAPET_M, (points[:, 2] >= 0.9) & (points[:, 2] < 1.8)
        if (leaf & chest).sum() < 100 or (leaf & low).sum() > 0.01 * (leaf & chest).sum():
            return False
        if ((points[:, 3] == WALL_CODE) & low).sum() >= 100 or floor is None:
            return True
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        line = np.asarray(opening.center, dtype=float) / upm + np.linspace(-0.4, 0.4, 9)[:, None] * float(opening.width) / upm * axis
        return float(np.mean(floor.query(line, distance_upper_bound=0.06)[0] < np.inf)) < 0.2

    return [opening for opening in openings if opening.kind != "DOOR" or not above_parapet(opening)]


def room_edges(openings: list[Any]) -> list[Any]:
    """``openings`` as they part rooms: the reveal in front of a door and an open door parts them like a door, or a room would run into the next one."""
    return [replace(opening, kind="DOOR") if opening.evidence.endswith((REVEAL, OPEN_DOOR)) else opening for opening in openings]


def without_doors_on_leaves(openings: list[Any], upm: float) -> list[Any]:
    """``openings`` without the doors that are the measured open leaf of another one: the leaf covers the whole door, or the other door
    of the same wall hangs in it."""
    leaves = [(opening, np.asarray(opening.leaf_hinge, dtype=float) / upm, np.asarray(opening.leaf_free, dtype=float) / upm)
              for opening in openings if opening.kind == "DOOR" and opening.leaf_hinge is not None and opening.leaf_free is not None]

    def is_leaf(door: Any) -> bool:
        centre, half = np.asarray(door.center, dtype=float) / upm, float(door.width) / upm / 2
        axis = np.array([math.cos(door.axis_angle), math.sin(door.axis_angle)])
        for other, hinge, free in leaves:
            if other is door or other.width <= door.width:
                continue
            length = float(np.linalg.norm(free - hinge))
            leaf = (free - hinge) / max(length, 1e-6)
            along, across = float((centre - hinge) @ leaf), abs(float((centre - hinge) @ (-leaf[1], leaf[0])))
            if abs(float(axis @ leaf)) > 0.95 and across <= LEAF_NOISE_M and half - LEAF_NOISE_M <= along <= length - half + LEAF_NOISE_M:
                return True
            apart = abs(float((np.asarray(other.center, dtype=float) / upm - centre) @ (-axis[1], axis[0])))
            if abs(math.cos(other.axis_angle - door.axis_angle)) > 0.95 and apart <= float(door.wall_thickness) / upm and abs(float((hinge - centre) @ axis)) < half:
                return True
        return False

    return [opening for opening in openings if opening.kind != "DOOR" or not is_leaf(opening)]


def settle_doors(scan: ScanWalls, openings: list[Any], upm: float, measured: Sequence[Any] = ()) -> list[Any]:
    """The final doors and passages: an open stretch without a frame is a passage (a wide one
    needs a lintel), one way has one door, no two openings overlap.
    ``measured``: the openings of the walls before their 3D refinement, which hands on the passages of the first pass; they are judged
    like the doors they were there, or a room of the first pass would be lost.

    Of two doors closer behind each other than a person stands, the wider one is the reveal or the mouth of the niche in front of the
    other.  Where two of them share a stretch of one wall, the wider one ends at the narrower one."""
    heads = cKDTree(scan.frame_heads) if len(scan.frame_heads) else None

    def open_way(opening: Any) -> bool:
        """Laser rays pass over the whole width and no frame head runs across."""
        middle, width, thickness = np.asarray(opening.center, dtype=float) / upm, float(opening.width) / upm, float(opening.wall_thickness) / upm
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        hits = _ray_hits(scan, middle - axis * width / 2, axis, np.array([-axis[1], axis[0]]), thickness, int(round(width / ALONG_M)))
        if not any((b - a) * ALONG_M >= 0.8 * width for a, b in _doorways(hits)):
            return False
        line = middle + np.arange(-width / 2 + 0.05, width / 2 - 0.04, 0.05)[:, None] * axis
        return heads is None or float(np.mean(heads.query(line, distance_upper_bound=thickness / 2 + 0.05)[0] < np.inf)) < 0.5

    from samcloud.scan_cad.photo_openings import PHOTO_DOOR

    doors = [opening for opening in measured if opening.kind == "DOOR"]
    openings = without_doors_on_leaves([replace(opening, kind="DOOR") if opening.kind == "passage" and any(
        math.dist(opening.center, door.center) <= SAME_DOOR_M * upm and abs(opening.width - door.width) <= SAME_DOOR_M * upm for door in doors) else opening
        for opening in openings], upm)
    result: dict[int, Any] = {index: opening for index, opening in enumerate(openings) if opening.kind == "WINDOW"}
    settled: list[Any] = []
    ways = [index for index in range(len(openings)) if index not in result]
    for index in sorted(ways, key=lambda index: (openings[index].evidence == PHOTO_DOOR, openings[index].width)):  # a photo tells no depth
        opening = openings[index]
        if opening.kind == "DOOR" and len(scan.rays) and open_way(opening):
            if float(opening.width) / upm > OPEN_DOOR_M and _under_flat_ceiling(scan, np.asarray(opening.center, dtype=float) / upm, np.array(
                    [math.cos(opening.axis_angle), math.sin(opening.axis_angle)]), float(opening.width) / upm, float(opening.wall_thickness) / upm):
                continue  # floor and ceiling run on: a corridor opens into a room there, nothing stands in it
            opening = replace(opening, kind="passage", evidence=opening.evidence + (OPEN_DOOR if float(opening.width) / upm <= OPEN_DOOR_M else ""), **NO_LEAF)
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        centre, first, last = np.asarray(opening.center, dtype=float) / upm, -float(opening.width) / upm / 2, float(opening.width) / upm / 2
        for other in settled:  # better known or narrower than this one
            relative = np.asarray(other.center, dtype=float) / upm - centre
            along, across, half = float(relative @ axis), abs(float(relative @ (-axis[1], axis[0]))), float(other.width) / upm / 2
            if abs(math.cos(other.axis_angle - opening.axis_angle)) < 0.98 or min(last, along + half) - max(first, along - half) <= 0.02:
                continue
            between = across - (float(opening.wall_thickness) + float(other.wall_thickness)) / upm / 2
            if between <= 0:
                first, last = max(((first, along - half), (along + half, last)), key=lambda part: part[1] - part[0])
            elif between < ONE_WAY_M and opening.kind == other.kind == "DOOR" and min(last, along + half) - max(first, along - half) >= min(half, float(opening.width) / upm / 2):
                opening = replace(opening, kind="passage", evidence=opening.evidence + REVEAL, **NO_LEAF)
        if last - first < 0.60 - 1e-6:
            continue
        if last - first < float(opening.width) / upm - 1e-6:
            middle = centre + axis * (first + last) / 2
            opening = replace(opening, center=(float(middle[0] * upm), float(middle[1] * upm)), width=(last - first) * upm)
        settled.append(opening)
        result[index] = opening
    return [result[index] for index in sorted(result)]


def end_at_next_floor(plan: Any, above: Any) -> Any:
    """``plan`` (:class:`samcloud.bim.plan_model.BuildingPlan`) with no wall reaching into the rooms and walls of the storey
    ``above``.  Where a hall goes on beside that floor the wall keeps its height: it is split at the edge of the floor."""
    from samcloud.bim.scene_builder import NEXT_STOREY

    if above is None:
        return plan
    upm, storey = float(plan.units_per_metre), (float(above.floor_z) - float(plan.floor_z)) / float(plan.units_per_metre)
    solids = [Polygon(room.polygon["exterior"], room.polygon.get("holes") or []).buffer(0) for room in above.rooms]
    solids += [LineString(wall.centreline).buffer(wall.thickness_m * upm / 2, cap_style=2) for wall in above.walls]
    floor = unary_union(solids).buffer(0.10 * upm)
    # the IFC raises the walls of a room to its ceiling, so the measured height alone does not tell
    halls = unary_union([Polygon(room.polygon["exterior"]).buffer(0.60 * upm) for room in plan.rooms
                         if room.ceiling_z is not None and float(room.ceiling_z) > float(above.floor_z) + 0.05 * upm])
    walls, openings = [], list(plan.openings)
    for wall in plan.walls:
        line = LineString(wall.centreline)
        length = line.length / upm
        high = bool(wall.height_m) and wall.height_m > storey + 0.05
        if not (high or line.intersects(halls)) or length < 0.05:
            walls.append(wall)
            continue
        count = max(1, int(round(length / ALONG_M)))
        under = contains_xy(floor, np.asarray([line.interpolate((index + 0.5) / count, normalized=True).coords[0] for index in range(count)]))
        own = [index for index, opening in enumerate(openings) if opening.host_wall_id == wall.id]
        spans = {}
        for index in own:  # no cut through an opening
            at, reach = line.project(Point(openings[index].center)) / upm, openings[index].width_m / 2 + 0.05
            first, last = max(int((at - reach) / ALONG_M), 0), min(int((at + reach) / ALONG_M) + 1, count)
            spans[index] = min(max(int(at / ALONG_M), 0), count - 1)
            under[first:last] = under[first:last].mean() >= 0.5 if last > first else False
        pieces = [[0, count, bool(under[0])]]
        for cut in (np.flatnonzero(np.diff(under)) + 1).tolist():
            pieces[-1][1] = cut
            pieces.append([cut, count, not pieces[-1][2]])
        while len(pieces) > 1:  # a short piece joins its longer neighbour
            short = min(range(len(pieces)), key=lambda index: pieces[index][1] - pieces[index][0])
            if (pieces[short][1] - pieces[short][0]) * ALONG_M >= 0.5:
                break
            near = max((index for index in (short - 1, short + 1) if 0 <= index < len(pieces)), key=lambda index: pieces[index][1] - pieces[index][0])
            pieces[short][2] = pieces[near][2]
            joined = [pieces[0]]
            for piece in pieces[1:]:
                if piece[2] == joined[-1][2]:
                    joined[-1][1] = piece[1]
                else:
                    joined.append(piece)
            pieces = joined
        for number, (first, last, low) in enumerate(pieces):
            name = wall.id if number == 0 else f"{wall.id}_{number + 1}"
            changes: dict[str, Any] = {"height_m": None if high else wall.height_m, "height_source": NEXT_STOREY} if low else {}
            if len(pieces) > 1:
                changes["id"] = name
                for key in ("centreline", "face_a", "face_b"):
                    if (ends := getattr(wall, key)) is not None:
                        a, b = np.asarray(ends[0], dtype=float), np.asarray(ends[-1], dtype=float)
                        changes[key] = [tuple((a + (b - a) * share).tolist()) for share in (first / count, last / count)]
            walls.append(replace(wall, **changes))
            for index in own:
                if first <= spans[index] < last:
                    openings[index] = replace(openings[index], host_wall_id=name)
    return replace(plan, walls=walls, openings=openings)


COLUMN_M = (0.25, 1.30)  # side of a column that stands in a wall
COLUMN_ASPECT = 2.5
COLUMN_PROUD_M = 0.10  # thicker than the walls that meet it


def columns_in_walls(plan: Any) -> int:
    """Turn the short thick wall pieces of ``plan`` (:class:`samcloud.bim.plan_model.BuildingPlan`) into columns; returns how many.

    The faces of a column in a wall line pair up like a wall as long as it is thick.  Pieces that touch are one column; a pier
    as thin as the walls beside it stays wall."""
    upm = float(plan.units_per_metre)
    hosts = {opening.host_wall_id for opening in plan.openings}
    bodies, short = [], []
    for index, wall in enumerate(plan.walls):
        a, b = np.asarray(wall.centreline[0], dtype=float) / upm, np.asarray(wall.centreline[-1], dtype=float) / upm
        length = float(np.linalg.norm(b - a))
        axis = (b - a) / max(length, 1e-9)
        side = np.asarray((-axis[1], axis[0])) * wall.thickness_m / 2
        bodies.append(Polygon([a + side, b + side, b - side, a - side]) if length > 1e-6 else Polygon())
        sides = sorted((length, wall.thickness_m))
        if wall.id not in hosts and COLUMN_M[0] <= sides[0] and sides[1] <= min(COLUMN_M[1], COLUMN_ASPECT * sides[0]):
            short.append(index)
    groups: list[list[int]] = []
    for index in short:
        touching = [group for group in groups if any(bodies[index].distance(bodies[other]) <= 0.02 for other in group)]
        groups = [group for group in groups if group not in touching] + [[index, *(item for group in touching for item in group)]]
    removed: set[int] = set()
    for group in groups:
        outline = unary_union([bodies[index] for index in group]).minimum_rotated_rectangle
        corners = np.asarray(outline.exterior.coords)[:4]
        sides = [float(np.linalg.norm(corners[1] - corners[0])), float(np.linalg.norm(corners[2] - corners[1]))]
        beside = [plan.walls[index].thickness_m for index in range(len(bodies)) if index not in group and bodies[index].distance(outline) <= 0.05]
        if min(sides) < COLUMN_M[0] or max(sides) > COLUMN_M[1] or beside and min(sides) < max(beside) + COLUMN_PROUD_M:
            continue
        axis = corners[1] - corners[0]
        plan.columns.append({
            "id": f"C{len(plan.columns) + 1:03d}", "shape": "rect", "center": [float(v) * upm for v in corners.mean(axis=0)], "footprint": (corners * upm).tolist(),
            "width_m": round(sides[0], 4), "depth_m": round(sides[1], 4), "diameter_m": None, "angle": round(math.atan2(axis[1], axis[0]), 6),
            "z_min": plan.floor_z, "z_max": plan.ceiling_z, "residual_m": 0.0, "confidence": 1.0, "evidence": {"source": "wall_faces"},
        })
        removed |= set(group)
    plan.walls = [wall for index, wall in enumerate(plan.walls) if index not in removed]
    return len(removed)
