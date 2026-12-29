# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tables, table rows and chairs of offices and class rooms, measured on the classified points (no AI).

The height map of the orthophoto loses them: a chair pushed under a table disappears in it, and the per-point labels
``table`` / ``dining table`` cut a long table row into pieces that no class prior accepts.

* **Table tops** are horizontal surfaces at table height (geometry, so a top with a wrong class is found too).  Refused
  when narrow (sill, shelf, radiator, parapet, step), when labelled as storage / kitchen / bed, or when two of its sides
  are closed down to the floor (cabinet, counter, stacked boxes).  A row without a joint stays one row.
* **Chairs** need chair-labelled points; they are separated in plan, so chairs of one instance or under one table stay
  single chairs.  Only the part of the size the scan hides (seat depth under a table) is a prior.

All lengths are metres here; nothing is project specific.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from .furniture_shapes import fit_furniture_shape

_LOGGER = logging.getLogger(__name__)

# classified.ply ``scalar_class``
_WALL, _APPLIANCES, _SANITARY = 2, 18, 19
_NO_TOP_CLASSES = (2, 3, 4, 5, 6, 7, 8)  # wall, ceiling, floor, door, window, stairs, railing are never a table top

_CELL = 0.03
_TOP_LOW, _TOP_HIGH, _TOP_STEP, _TOP_HALF = 0.60, 1.20, 0.02, 0.025
_READ_HEIGHT = 2.2  # what stands above a top tells a shelving unit from a desk
_MIN_TOP = 0.62  # lower surfaces are benches, seats and beds
_DESK_HEIGHT = (0.68, 0.82)  # a top without any table label must be at desk height
_STANDING_FROM = 0.98  # higher tops are counters / cabinets unless they are labelled table
_MIN_AREA, _MIN_SHORT, _MIN_SHORT_UNLABELLED = 0.30, 0.45, 0.55
_MIN_FILL = 0.40  # share of the outline with measured surface (photo clouds have holes on plain tops)
# share of the outline with material well above the top: a desk has screens and clutter, a shelving unit is full of it
_COVERED, _COVERED_UNLABELLED = 0.35, 0.15
_CLOSED_SIDE = 0.60
# share of chair-labelled points among all that stands in a chair's outline (table tops aside): a few stray labels on a
# flip chart, a screen or a shelf are no chair
_MIN_CHAIR_SHARE = 0.10
# a chair further than this from every table needs a measured seat with something under it
_ALONE, _SEAT_MIN_AREA, _SEAT_MIN_UNDER = 0.8, 0.035, 10  # thin metal legs give few points
_SEAT_LOW, _SEAT_HIGH = 0.40, 0.86  # office seats 0.40-0.55, bar stools up to 0.85
_SEAT_ALONE_HIGH = 0.65  # without a table near, a higher level patch is a sill or a shelf, not a seat
_LEG_MIN_POINTS = 50
# a wider or larger level surface is a platform, not a table (long rows are 2 m deep at most)
_MAX_TABLE_SHORT, _MAX_TABLE_AREA = 2.6, 20.0
_STAIRS, _RAILING = 7, 8
# a plan item called table / desk must be one: tables from other sources are held to these
_ITEM_HEIGHT, _ITEM_MIN_AREA, _ITEM_MIN_SHORT, _SLIVER_AREA = (0.55, 1.60), 0.15, 0.30, 0.05  # monitors reach to 1.4 on a desk

_PLATE_REACH = 3.0  # the edges of a plate lie within this of the middle of any piece of it
_PLATE_EDGE = 0.45  # share of each of its four sides that shows as an edge
_PLATE_GAP = 0.25  # two tables stand at least this far apart
_PLATE_CORNER = 0.30  # at most this share of an edge goes on for 0.25 m beyond a corner

_TABLE_NAMES = ("table", "desk", "dining table", "coffee table")
_OTHER_NAMES = ("kitchen counter", "kitchen cabinet", "kitchen sink", "stove", "washbasin", "bed", "mattress", "blanket", "cushion", "sofa",
                "armchair", "chest of drawers", "shelf", "bookcase", "sideboard", "tv stand", "wardrobe", "radiator")
_CHAIR_NAMES = ("chair", "stool")
_SEAT_WORDS = ("chair", "stool", "seat", "bench", "sofa", "couch", "stuhl", "hocker")  # a fine label of something to sit on
_REPLACEABLE = frozenset({"table", "desk", "dining table", "coffee table", "a-furn", "möbel", "objekt", "furniture", "tisch",
                          "schreibtisch", "esstisch", "couchtisch"})
# cabinet outlines a measured table may narrow (kitchen units are left as they are)
_STORAGE = frozenset({"shelf", "bookcase", "sideboard", "cabinet", "wardrobe", "chest of drawers", "regal", "bücherregal", "schrank",
                      "kleiderschrank", "kommode"})
_CHAIR_LABELS = frozenset({"chair", "stuhl", "stool", "hocker"})
_GENERIC_LABELS = frozenset({"a-furn", "möbel", "objekt", "furniture"})


@dataclass(slots=True)
class Found:
    kind: str  # table | desk | chair
    polygon: Polygon  # metres
    top_m: float
    points: int
    shape: str = "rect"
    seat_m: float | None = None  # chairs only
    back: tuple[float, float] | None = None  # unit vector from a chair's centre to its back


@dataclass(slots=True)
class _Seat:
    level: float
    area: float
    centre: np.ndarray
    under: int


@dataclass(slots=True)
class _Raster:
    x0: float
    y0: float
    width: int
    height: int

    def index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        col = ((xy[:, 0] - self.x0) / _CELL).astype(np.int64)
        row = ((xy[:, 1] - self.y0) / _CELL).astype(np.int64)
        return np.clip(row, 0, self.height - 1), np.clip(col, 0, self.width - 1)

    def mask(self, xy: np.ndarray) -> np.ndarray:
        out = np.zeros((self.height, self.width), np.uint8)
        out[self.index(xy)] = 1
        return out


def _kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))


def _rect(xy: np.ndarray, angle: float, low: float = 0.5, high: float = 99.5) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    u = np.array((math.cos(angle), math.sin(angle)))
    v = np.array((-u[1], u[0]))
    a0, a1 = np.percentile(xy @ u, (low, high))
    b0, b1 = np.percentile(xy @ v, (low, high))
    return u, v, float(a0), float(a1), float(b0), float(b1)


def _corners(u: np.ndarray, v: np.ndarray, a0: float, a1: float, b0: float, b1: float) -> list[np.ndarray]:
    return [a0 * u + b0 * v, a1 * u + b0 * v, a1 * u + b1 * v, a0 * u + b1 * v]


def _main_angle(xy: np.ndarray) -> float:
    corners = cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32)))
    edges = [corners[1] - corners[0], corners[2] - corners[1]]
    longest = max(edges, key=lambda e: float(np.hypot(*e)))
    return math.atan2(float(longest[1]), float(longest[0]))


def _edge_angle(contour: np.ndarray, fallback: float) -> float:
    """Direction of the straight edges of a contour (modulo 90 deg): the minimum rectangle of an L is turned."""
    ring = cv2.approxPolyDP(contour, 0.08 / _CELL, True)[:, 0, :].astype(float)
    edges = np.roll(ring, -1, axis=0) - ring
    length = np.hypot(edges[:, 0], edges[:, 1])
    if len(ring) < 3 or length.sum() <= 0:
        return fallback
    total = np.sum(length**2 * np.exp(4j * np.arctan2(edges[:, 1], edges[:, 0])))
    if abs(total) < 0.5 * np.sum(length**2):
        return fallback  # round or ragged: no common direction
    angle = float(np.angle(total)) / 4.0
    return angle + round((fallback - angle) / (math.pi / 2)) * (math.pi / 2)


# ------------------------------------------------------------------------------------------------------------- tables
def _surfaces(xy: np.ndarray, h: np.ndarray, raster: _Raster, *, min_area: float = _MIN_AREA) -> list[tuple[float, np.ndarray]]:
    """(height, cell mask) of the horizontal surfaces wider than about 0.2 m, one per place and height."""
    order = np.argsort(h, kind="stable")
    sorted_h = h[order]
    found: list[tuple[int, float, np.ndarray, tuple[slice, slice]]] = []
    for z in np.arange(_TOP_LOW, _TOP_HIGH + 1e-9, _TOP_STEP):
        band = order[np.searchsorted(sorted_h, z - _TOP_HALF):np.searchsorted(sorted_h, z + _TOP_HALF)]
        if len(band) < min_area / _CELL**2 * _MIN_FILL:
            continue
        mask = cv2.morphologyEx(raster.mask(xy[band]), cv2.MORPH_CLOSE, _kernel(5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(7))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for index in range(1, count):
            left, top, width, height, area = stats[index]
            if area * _CELL**2 >= min_area:
                window = (slice(top, top + height), slice(left, left + width))
                found.append((int(area), float(z), labels[window] == index, window))
    claimed = np.zeros((raster.height, raster.width), np.uint8)
    result: list[tuple[float, np.ndarray]] = []
    for area, z, piece, window in sorted(found, key=lambda item: -item[0]):
        if np.count_nonzero(claimed[window] & piece) > 0.3 * area:
            continue
        full = np.zeros_like(claimed)
        full[window] = piece
        full &= 1 - claimed
        claimed |= cv2.dilate(full, _kernel(5))
        result.append((z, full))
    return result


def _closed_sides(corners: list[np.ndarray], xy: np.ndarray, h: np.ndarray, wall: np.ndarray, raster: _Raster, top: float,
                  bins: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]:
    """(share closed over all height ``bins`` (default floor to top), side length) of each side; samples at a wall are not judged."""
    ring = np.asarray(corners)
    low, high = ring.min(0) - 0.1, ring.max(0) + 0.1
    near = np.flatnonzero((xy[:, 0] >= low[0]) & (xy[:, 0] <= high[0]) & (xy[:, 1] >= low[1]) & (xy[:, 1] <= high[1]) & (h >= 0.08) & (h <= top - 0.08))
    bins = bins or [(0.08, 0.28), (0.28, 0.48), (0.48, max(top - 0.08, 0.52))]
    masks = [cv2.dilate(raster.mask(xy[near[(h[near] >= a) & (h[near] < b)]]), _kernel(3)) for a, b in bins]
    sides = []
    for start, end in zip(corners, corners[1:] + corners[:1]):
        length = float(np.hypot(*(end - start)))
        samples = start + (end - start) * np.linspace(0.05, 0.95, max(4, int(length / 0.05)))[:, None]
        rows, cols = raster.index(samples)
        judged = wall[rows, cols] == 0
        if judged.sum() < 0.3 * len(samples):
            continue
        closed = np.logical_and.reduce([mask[rows, cols] > 0 for mask in masks])
        sides.append((float(closed[judged].mean()), length))
    return sides


def _beside_stairs(polygon: Polygon, xy: np.ndarray, h: np.ndarray, cls: np.ndarray, top: float) -> bool:
    """Stair or railing points along 0.5 m or more of the outline: a landing or podium, not a table."""
    near = np.flatnonzero(np.isin(cls, (_STAIRS, _RAILING)) & (h < top + 1.2))
    band = polygon.buffer(0.15).difference(polygon.buffer(-0.10))
    near = near[shapely.contains_xy(band, xy[near, 0], xy[near, 1])]
    return len(np.unique(np.floor(xy[near] / 0.10).astype(np.int64), axis=0)) >= 5


def find_tables(xy: np.ndarray, h: np.ndarray, cls: np.ndarray, names: np.ndarray, refused: list[str] | None = None) -> list[Found]:
    """Table tops among points in metres (``h`` above the floor); ``names`` is the fine label of every point ("" = none)."""
    if not len(xy):
        return []
    low = xy.min(0) - 0.3
    size = np.ceil((xy.max(0) + 0.3 - low) / _CELL).astype(int) + 1
    raster = _Raster(float(low[0]), float(low[1]), int(size[0]), int(size[1]))
    is_table = np.isin(names, _TABLE_NAMES)
    usable = np.flatnonzero((h >= _TOP_LOW - _TOP_HALF) & (h <= _TOP_HIGH + _TOP_HALF) & (~np.isin(cls, _NO_TOP_CLASSES) | is_table))
    if not len(usable):
        return []
    wall = cv2.dilate(raster.mask(xy[(cls == _WALL) & (h > 0.2) & (h < 1.2)]), _kernel(9))
    rows, cols = raster.index(xy[usable])
    tables: list[Found] = []
    for z, mask in _surfaces(xy[usable], h[usable], raster):

        def refuse(reason: str) -> None:
            if refused is not None:
                r, c = np.nonzero(mask)
                refused.append(f"{raster.x0 + c.mean() * _CELL:.1f}/{raster.y0 + r.mean() * _CELL:.1f} z={z:.2f}: {reason}")

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [contour], -1, 1, -1)
        r, c = np.nonzero(filled)
        cells = np.column_stack((raster.x0 + (c + 0.5) * _CELL, raster.y0 + (r + 0.5) * _CELL))
        angle = _edge_angle(contour, _main_angle(cells))
        u, v, a0, a1, b0, b1 = _rect(cells, angle)
        length, width = a1 - a0 + _CELL, b1 - b0 + _CELL
        short = min(length, width)
        if short < _MIN_SHORT:
            refuse(f"narrow ({short:.2f} m)")
            continue
        members = usable[(filled[rows, cols] > 0) & (np.abs(h[usable] - z) <= 0.04)]
        if len(members) == 0:
            continue
        top = float(np.median(h[members]))
        if top < _MIN_TOP:
            refuse(f"lower than a table ({top:.2f} m)")
            continue
        covered = float(np.mean(raster.mask(xy[members])[r, c] > 0))
        if covered < _MIN_FILL and float(np.mean(cv2.dilate(raster.mask(xy[members]), _kernel(3))[r, c] > 0)) < 2 * _MIN_FILL:
            refuse(f"too little surface ({covered:.2f})")
            continue
        labels = names[members]
        table_share = float(np.mean(np.isin(labels, _TABLE_NAMES)))
        other_share = float(np.mean(np.isin(labels, _OTHER_NAMES)))
        if other_share >= 0.4 and table_share < 0.3:
            refuse(f"labelled storage / kitchen / bed ({other_share:.2f})")
            continue
        if float(np.mean(np.isin(cls[members], (_APPLIANCES, _SANITARY)))) >= 0.4 and table_share < 0.3:
            refuse("appliance / sanitary class")
            continue
        over = (h > top + 0.25) & (xy[:, 0] >= cells[:, 0].min()) & (xy[:, 0] <= cells[:, 0].max()) & (xy[:, 1] >= cells[:, 1].min()) & (xy[:, 1] <= cells[:, 1].max())
        material = float(np.mean(raster.mask(xy[over])[r, c] > 0)) if over.any() else 0.0
        material_dense = float(np.mean(cv2.dilate(raster.mask(xy[over]), _kernel(3))[r, c] > 0)) if over.any() else 0.0
        if material_dense > _COVERED and table_share < 0.8 or material > _COVERED_UNLABELLED and table_share < 0.4:
            refuse(f"full of material above ({material_dense:.2f})")
            continue
        if (table_share < 0.4 and short < _MIN_SHORT_UNLABELLED) or (table_share < 0.2 and not _DESK_HEIGHT[0] <= top <= _DESK_HEIGHT[1]):
            refuse("unlabelled and not of desk size / height")
            continue
        corners = _corners(u, v, a0 - _CELL / 2, a1 + _CELL / 2, b0 - _CELL / 2, b1 + _CELL / 2)
        sides = _closed_sides(corners, xy, h, wall, raster, top)
        closed = [side for side in sides if side[0] >= _CLOSED_SIDE]
        long_closed = any(side[1] > 0.8 * max(length, width) for side in closed)
        stools = False  # a high table with end panels: stools at it and no long side closed like a counter front
        if top > _STANDING_FROM and table_share >= 0.15 and all(share < 0.8 for share, side in sides if side > 0.8 * max(length, width)):
            seats = xy[np.isin(names, _CHAIR_NAMES) & (h > 0.55) & (h < top - 0.15)]
            stools = np.count_nonzero(shapely.contains_xy(Polygon(corners).buffer(0.3), seats[:, 0], seats[:, 1])) >= 200
        if not stools and ((len(closed) >= 2 and table_share < 0.7) or (long_closed and table_share < 0.3)):
            refuse(f"closed to the floor ({', '.join(f'{s:.2f}' for s, _ in sides)})")
            continue
        if not stools and len(sides) >= 2 and min(share for share, _ in sides) >= _CLOSED_SIDE:
            refuse("a body closed to the floor on every side")
            continue
        if table_share < 0.2:  # unlabelled: a bed, a mattress stack or a box has no room under its plate
            under = _closed_sides(corners, xy, h, wall, raster, top, [(top - 0.30, top - 0.10)])
            long_under = [share for share, side in under if side > 0.8 * max(length, width)]
            if long_under and min(long_under) >= _CLOSED_SIDE:
                refuse("no room under the plate")
                continue
        polygon, shape = Polygon(corners), "rect"
        if top > _STANDING_FROM and table_share < 0.5 and not stools:  # a high top is a counter or cabinet, unless open below with seats at it
            seats = xy[np.isin(names, _CHAIR_NAMES) & (h < top)]
            if closed or np.count_nonzero(shapely.contains_xy(polygon.buffer(0.3), seats[:, 0], seats[:, 1])) < 200:
                refuse("too high for an unlabelled table")
                continue
        if filled.sum() * _CELL**2 < 0.82 * polygon.area:
            polygon, shape = _outline(contour, raster, angle, polygon)
            box_ring = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
            if min(np.hypot(*(box_ring[1] - box_ring[0])), np.hypot(*(box_ring[2] - box_ring[1]))) < _MIN_SHORT:
                refuse("narrow outline")
                continue
        box_ring = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
        if min(np.hypot(*(box_ring[1] - box_ring[0])), np.hypot(*(box_ring[2] - box_ring[1]))) > _MAX_TABLE_SHORT or polygon.area > _MAX_TABLE_AREA:
            refuse(f"larger than a table ({polygon.area:.1f} m2)")
            continue
        if table_share < 0.5 and _beside_stairs(polygon, xy, h, cls, top):
            refuse("platform beside stairs or a railing")
            continue
        label_names, counts = np.unique(labels[np.isin(labels, _TABLE_NAMES)], return_counts=True)
        kind = "desk" if len(counts) and label_names[counts.argmax()] == "desk" else "table"
        tables.append(Found(kind, polygon, top, int(len(members)), shape))
    flat = usable[~np.isin(cls[usable], _NO_TOP_CLASSES)]
    walls = xy[(cls == _WALL) & (h > 0.2) & (h < _MIN_TOP - 0.02)]  # below a top: screens on it are often taken for a wall
    plates = [_whole_plate(table, xy[flat], h[flat], walls) for table in tables]
    for index, plate in enumerate(plates):  # a plate that ends within another piece is none: it goes over to the next table
        if any(0.1 < plate.polygon.intersection(other.polygon).area / other.polygon.area < 0.8 for other in tables if other is not tables[index]):
            plates[index] = tables[index]
    return _join_rows(plates)


def _whole_plate(table: Found, xy: np.ndarray, h: np.ndarray, walls: np.ndarray) -> Found:
    """The plate a measured piece belongs to.  A smooth dark or white plate returns the laser only here and there, but its four
    edges show as lines at the height of the top with nothing beyond them."""
    if table.shape != "rect":
        return table
    centre = np.asarray(table.polygon.centroid.coords[0])
    around = (h > table.top_m - 0.03) & (h < table.top_m + 0.14) & (np.abs(xy - centre) < _PLATE_REACH).all(axis=1)
    near, above = xy[around] - centre, h[around] - table.top_m
    if len(near) < 100:
        return table
    ring = np.asarray(table.polygon.exterior.coords)[:4] - centre
    first = ring[1] - ring[0]

    def turned(angle: float) -> np.ndarray:
        return np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))

    def sharpness(angle: float) -> float:  # edges lie in few columns and rows
        return sum(float(np.sum(np.bincount(((line + 2 * _PLATE_REACH) / 0.02).astype(int)).astype(float) ** 2)) for line in (near[above < 0.02] @ turned(angle)).T)

    start = math.atan2(first[1], first[0])
    turn = turned(max((start + math.radians(step) for step in np.arange(-10, 10.1, 0.5)), key=sharpness))
    size = int(2 * _PLATE_REACH * 1.5 / _CELL)
    cells = np.floor((near @ turn) / _CELL).astype(int) + size // 2
    filled = np.zeros((size, size), np.uint8)
    filled[tuple(cells[above < 0.02].T)] = 1
    filled[tuple(cells[above > 0.04].T)] = 0  # the side of a cabinet or a panel goes on upwards
    corners = np.round(ring @ turn / _CELL).astype(int) + size // 2
    low, high = corners.min(0), corners.max(0) - 1

    def running(values: np.ndarray) -> np.ndarray:
        return np.concatenate((np.zeros((size, 1)), np.cumsum(values, axis=1)), axis=1)

    edges, lines, places = [], [], []  # per side, as running sums: the line less what lies 6 to 15 cm beyond it, and the line
    for axis, outward in ((0, -1), (0, 1), (1, -1), (1, 1)):
        grid = filled if axis == 0 else filled.T
        line = cv2.dilate(grid, np.ones((3, 5), np.uint8)).astype(float)
        edges.append(running(line - np.mean([np.roll(grid, -outward * step, axis=0) for step in (2, 3, 4, 5)], axis=0)))
        lines.append(running(line))
        edge = int(low[axis] if outward < 0 else high[axis])
        margin = (high[1 - axis] - low[1 - axis]) // 10
        a, b = low[1 - axis] + margin, high[1 - axis] + 1 - margin
        reach = np.arange(edge - 3 * outward, edge + outward * int(_PLATE_REACH / _CELL), outward)
        reach = reach[(reach > 12) & (reach < size - 13)]
        share = (edges[-1][reach, b] - edges[-1][reach, a]) / max(b - a, 1)
        places.append(sorted({edge, *(int(reach[k]) for k in np.argsort(-share)[:10] if share[k] >= 0.4)}))
    u0, u1, v0, v1 = (grid.ravel() for grid in np.meshgrid(*places, indexing="ij"))
    long, wide = (u1 - u0 + 1) * _CELL, (v1 - v0 + 1) * _CELL
    fits = (np.minimum(long, wide) >= _MIN_SHORT) & (np.minimum(long, wide) <= _MAX_TABLE_SHORT) & (long * wide <= _MAX_TABLE_AREA)
    u0, u1, v0, v1 = u0[fits], u1[fits], v0[fits], v1[fits]
    score = np.ones(len(u0))
    for side, (at, begin, end) in enumerate(((u0, v0, v1), (u1, v0, v1), (v0, u0, u1), (v1, u0, u1))):
        score = np.minimum(score, (edges[side][at, end + 1] - edges[side][at, begin]) / (end - begin + 1))
        for before, last in ((begin - 11, begin - 3), (end + 4, end + 12)):  # at a corner the edge ends
            score = np.minimum(score, _PLATE_EDGE + _PLATE_CORNER - (lines[side][at, last] - lines[side][at, before]) / 8)
    good = np.flatnonzero(score >= _PLATE_EDGE)

    def parted(k: int) -> bool:  # both opposite edges miss the same stretch: the way between two tables
        for (one, at), (two, across), begin, end in (((0, u0), (1, u1), v0, v1), ((2, v0), (3, v1), u0, u1)):
            here = slice(begin[k], end[k] + 2)
            seen = np.flatnonzero(np.diff(lines[one][at[k], here]) + np.diff(lines[two][across[k], here]) > 0)
            if np.diff(np.concatenate(([-1], seen, [end[k] - begin[k] + 1]))).max() * _CELL > _PLATE_GAP:
                return True
        return False

    area = (u1 - u0 + 1) * (v1 - v0 + 1)
    good = good[np.argsort(-area[good], kind="stable")]
    largest = next((area[k] for k in good if not parted(k)), None)
    if largest is None:
        return table
    best = max((k for k in good if 0.9 * largest <= area[k] <= largest), key=lambda k: score[k] - area[k] / largest)  # of equal ones the tighter
    corner = (np.array([(u0[best], v0[best]), (u1[best] + 1, v0[best]), (u1[best] + 1, v1[best] + 1), (u0[best], v1[best] + 1)]) - size // 2) * _CELL
    plate = Polygon(corner @ turn.T + centre)
    if plate.area < 1.15 * table.polygon.area or plate.intersection(table.polygon).area < 0.8 * table.polygon.area or np.count_nonzero(shapely.contains_xy(plate.buffer(-0.10), walls[:, 0], walls[:, 1])) >= 100:
        return table  # (no plate goes through a wall)
    return Found(table.kind, plate, table.top_m, table.points)


def _join_rows(tables: list[Found]) -> list[Found]:
    """Two pieces of one row (same height, same width and line, no gap) are one table row."""
    done = False
    while not done:
        done = True
        for i, first in enumerate(tables):
            for j in range(i + 1, len(tables)):
                second = tables[j]
                if first.shape != "rect" or second.shape != "rect" or abs(first.top_m - second.top_m) > 0.03 or first.polygon.distance(second.polygon) > 0.08:
                    continue
                union = unary_union([first.polygon, second.polygon])
                frame = union.minimum_rotated_rectangle
                if union.area < 0.85 * frame.area:
                    continue  # not in one line: an L, a block with a step, two different widths
                tables[i] = Found(first.kind if first.points >= second.points else second.kind, frame,
                                  first.top_m if first.points >= second.points else second.top_m, first.points + second.points)
                del tables[j]
                done = False
                break
            if not done:
                break
    kept: list[Found] = []  # no table inside another (a raised desk within a block is seen at its own height)
    for table in sorted(tables, key=lambda item: -item.polygon.area):
        if all(table.polygon.intersection(other.polygon).area <= 0.5 * table.polygon.area for other in kept):
            kept.append(table)
    return kept


def _outline(contour: np.ndarray, raster: _Raster, angle: float, rectangle: Polygon) -> tuple[Polygon, str]:
    """Round, L or U outline of a top its bounding rectangle does not explain (else the rectangle)."""
    ring = contour[:, 0, :].astype(float) * _CELL + (raster.x0 + _CELL / 2, raster.y0 + _CELL / 2)
    measured = Polygon(ring)
    if not measured.is_valid:
        measured = measured.buffer(0)
    if measured.geom_type != "Polygon" or measured.area <= 0:
        return rectangle, "rect"
    measured = measured.buffer(_CELL / 2, join_style="mitre")
    choice = fit_furniture_shape(measured, angle, 1.0, "table")
    if choice is None or choice.kind not in ("L", "U", "circle", "ellipse"):
        return rectangle, "rect"
    return choice.polygon, {"circle": "round", "ellipse": "round"}.get(choice.kind, choice.kind)


def find_outline_tables(xy: np.ndarray, h: np.ndarray, names: np.ndarray, tables: list[Found], chairs: list[Found]) -> list[Found]:
    """Large tables of which a photo cloud only holds the edges (a white or glass top has no texture): table-labelled
    points along all four sides of a rectangle, with chairs around it."""
    pick = np.flatnonzero(np.isin(names, _TABLE_NAMES) & (h >= 0.66) & (h <= 0.85))
    large = [t for t in tables if t.polygon.area >= 2.0]
    if large:
        covered = unary_union([t.polygon for t in large]).buffer(0.25)
        pick = pick[~shapely.contains_xy(covered, xy[pick, 0], xy[pick, 1])]
    if len(pick) < 200:
        return []
    points = xy[pick]
    low = points.min(0) - 0.5
    size = np.ceil((points.max(0) + 0.5 - low) / _CELL).astype(int) + 1
    raster = _Raster(float(low[0]), float(low[1]), int(size[0]), int(size[1]))
    _, labels = cv2.connectedComponents(cv2.dilate(raster.mask(points), _kernel(17)), connectivity=8)
    component = labels[raster.index(points)]
    found = []
    for index in np.unique(component):
        member = pick[component == index]
        own = xy[member]
        if len(own) < 200:
            continue
        u, v, a0, a1, b0, b1 = _rect(own, _main_angle(own), 1, 99)
        if min(a1 - a0, b1 - b0) < 0.8 or max(a1 - a0, b1 - b0) > 10.0:
            continue
        a, b = own @ u, own @ v
        sides = []
        for across, edge, along, start, end in ((a, a0, b, b0, b1), (a, a1, b, b0, b1), (b, b0, a, a0, a1), (b, b1, a, a0, a1)):
            near = along[np.abs(across - edge) < 0.12]
            bins = np.arange(start, end + 0.1, 0.1)
            sides.append(float(np.mean(np.histogram(near, bins=bins)[0] > 0)))
        polygon = Polygon(_corners(u, v, a0, a1, b0, b1))
        around = sum(polygon.exterior.distance(chair.polygon) < 0.3 for chair in chairs)
        # a table already measured may lie on it (things on the top), but not reach beyond it
        inner = [t for t in tables if polygon.intersection(t.polygon).area >= 0.2 * t.polygon.area]
        if min(sides) >= 0.45 and around >= 3 and all(polygon.buffer(0.1).covers(t.polygon) and t.polygon.area < 0.3 * polygon.area for t in inner):
            found.append(Found("table", polygon, float(np.median(h[member])), int(len(member))))
    return found


# ------------------------------------------------------------------------------------------------------------- chairs
def _split(points: np.ndarray) -> list[np.ndarray]:
    """Index groups of a chair-point cluster: one per chair (chairs standing back to back or side by side touch)."""
    u, v, a0, a1, b0, b1 = _rect(points, _main_angle(points), 1, 99)
    count = max(1, round((a1 - a0) / 0.62)) * max(1, round((b1 - b0) / 0.70))
    if (a1 - a0 <= 0.90 and b1 - b0 <= 0.90) or count < 2:
        return [np.arange(len(points))]
    order = np.argsort(points @ u)
    centres = points[order[((np.arange(count) + 0.5) * len(points) / count).astype(int)]]
    for _ in range(20):
        nearest = np.argmin(((points[:, None, :] - centres[None]) ** 2).sum(2), axis=1)
        centres = np.array([points[nearest == k].mean(0) if np.any(nearest == k) else centres[k] for k in range(count)])
    return [np.flatnonzero(nearest == k) for k in range(count) if np.any(nearest == k)]


def _level_pieces(xy: np.ndarray, h: np.ndarray, low: np.ndarray, high: np.ndarray):
    """(level, cell centres, area, short side, long side) of every level patch at seat height within the window."""
    size = np.ceil((high - low) / _CELL).astype(int) + 1
    raster = _Raster(float(low[0]), float(low[1]), int(size[0]), int(size[1]))

    def measure(piece: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        rows, cols = np.nonzero(piece)
        cells = np.column_stack((cols, rows)).astype(np.float32) * _CELL
        short, long = sorted(side + _CELL for side in cv2.minAreaRect(cells)[1])
        return cells + low + _CELL / 2, len(cells) * _CELL**2, short, long

    order = np.argsort(h, kind="stable")
    sorted_h = h[order]
    for level in np.arange(_SEAT_LOW, _SEAT_HIGH + 1e-9, 0.02):
        band = order[np.searchsorted(sorted_h, level - 0.025):np.searchsorted(sorted_h, level + 0.025)]
        if len(band) < 15:
            continue
        mask = cv2.morphologyEx(cv2.morphologyEx(raster.mask(xy[band]), cv2.MORPH_CLOSE, _kernel(3)), cv2.MORPH_OPEN, _kernel(3))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for index in range(1, count):
            left, top, width, height, area = stats[index]
            if area * _CELL**2 < 0.03:
                continue
            piece = np.zeros_like(mask)
            piece[top:top + height, left:left + width] = labels[top:top + height, left:left + width] == index
            cells, size_m2, short, long = measure(piece)
            yield float(level), cells, size_m2, short, long
            if 0.6 < long <= 2.2 and size_m2 <= 1.5:  # seats that touch: one disc around each inner peak
                depth = cv2.distanceTransform(np.pad(piece, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                while depth.max() * _CELL >= 0.12:
                    row, col = np.unravel_index(int(depth.argmax()), depth.shape)
                    disc = cv2.circle(np.zeros_like(piece), (int(col), int(row)), int(0.21 / _CELL), 1, -1)
                    yield (float(level), *measure(piece & disc))
                    cv2.circle(depth, (int(col), int(row)), int(0.32 / _CELL), 0, -1)


def seat_of(xy: np.ndarray, h: np.ndarray, outline: Polygon) -> _Seat | None:
    """The level seat surface of a chair or stool standing in ``outline`` (metres): compact, at seat height, not part of a
    larger surface (a sill, a shelf or a bench goes on beyond a seat's size)."""
    low = np.asarray(outline.bounds[:2]) - 0.45
    high = np.asarray(outline.bounds[2:]) + 0.45
    pick = np.flatnonzero((xy[:, 0] >= low[0]) & (xy[:, 0] <= high[0]) & (xy[:, 1] >= low[1]) & (xy[:, 1] <= high[1]) & (h > 0.03) & (h < 0.90))
    if len(pick) < 15:
        return None
    xy, h = xy[pick], h[pick]
    inner = outline.buffer(0.03)
    best: tuple[float, float, np.ndarray] | None = None
    for level, cells, area, short, long in _level_pieces(xy, h, low, high):
        if short < 0.2 or long > 0.75 or np.mean(shapely.contains_xy(inner, cells[:, 0], cells[:, 1])) < 0.5:
            continue
        if best is None or min(area, 0.3) > best[0]:
            best = (min(area, 0.3), level, cells.mean(0))
    if best is None:
        return None
    under = h < best[1] - 0.08
    return _Seat(best[1], best[0], best[2], int(np.count_nonzero(shapely.contains_xy(inner, xy[under, 0], xy[under, 1]))))


def find_seats(xy: np.ndarray, h: np.ndarray, names: np.ndarray) -> list[_Seat]:
    """Seats seen whole (a full disc or shell with legs below, chair labels on it), one per chair: chairs standing close
    together and stools under a high table are told apart by their seats."""
    labelled = np.isin(names, _CHAIR_NAMES)
    if np.count_nonzero(labelled) < 50:
        return []
    low = xy[labelled].min(0) - 0.6
    high = xy[labelled].max(0) + 0.6
    near = (xy[:, 0] >= low[0]) & (xy[:, 0] <= high[0]) & (xy[:, 1] >= low[1]) & (xy[:, 1] <= high[1]) & (h > 0.03) & (h < 1.3)
    xy, h, labelled = xy[near], h[near], labelled[near]
    order = np.argsort(xy[:, 0], kind="stable")
    xy, h, labelled = xy[order], h[order], labelled[order]
    pieces = [(level, cells, area) for level, cells, area, short, long in _level_pieces(xy, h, low, high)
              if short >= 0.28 and long <= 0.6 and area >= 0.08 and area >= 0.6 * short * long]
    seats: list[_Seat] = []
    for level, cells, area in sorted(pieces, key=lambda item: -item[2]):
        centre = cells.mean(0)
        if any(np.hypot(*(centre - seat.centre)) < 0.35 for seat in seats):
            continue
        radius = math.sqrt(area / math.pi)
        first, last = np.searchsorted(xy[:, 0], (centre[0] - radius, centre[0] + radius))
        column = first + np.flatnonzero(np.hypot(xy[first:last, 0] - centre[0], xy[first:last, 1] - centre[1]) <= radius)
        under = int(np.count_nonzero(h[column] < level - 0.08))
        own = column[h[column] < level + 0.2]  # a table top above a stool says nothing about the stool
        if under < _SEAT_MIN_UNDER or np.mean(labelled[own]) < _MIN_CHAIR_SHARE:
            continue
        seats.append(_Seat(level, min(area, 0.3), centre, under))
    return seats


def _proven_alone(seat: _Seat | None, xy: np.ndarray, h: np.ndarray, names: np.ndarray, outline: Polygon) -> bool:
    """A chair away from every table needs its label AND its form: a measured seat with something under it, or (photo clouds
    have no surface on many seats) chair-labelled legs under a body that is wide both ways."""
    first = np.flatnonzero((xy[:, 0] >= outline.bounds[0]) & (xy[:, 0] <= outline.bounds[2]) & (xy[:, 1] >= outline.bounds[1])
                           & (xy[:, 1] <= outline.bounds[3]) & (h > 0.02) & (h < 1.4))
    inside = first[shapely.contains_xy(outline, xy[first, 0], xy[first, 1])]
    labelled = inside[np.isin(names[inside], _CHAIR_NAMES)]
    if not len(labelled) or len(labelled) < _MIN_CHAIR_SHARE * len(inside):
        return False
    share = len(labelled) / len(inside)
    if seat is not None:
        if share >= 0.5 or (seat.area >= _SEAT_MIN_AREA and seat.under >= _SEAT_MIN_UNDER and seat.level <= _SEAT_ALONE_HIGH):
            return True
    if share < 0.15 or np.count_nonzero(h[labelled] < 0.36) < _LEG_MIN_POINTS:
        return False
    return min(cv2.minAreaRect(xy[labelled].astype(np.float32))[1]) >= 0.2


def _table_distance(tables: list[Found], shape: Any) -> float:
    return min((table.polygon.distance(shape) for table in tables), default=math.inf)


def _clean_chair(outline: Polygon, seat: _Seat | None, back: np.ndarray | None, table: Found | None, top: float, points: int) -> Found:
    """A standard shape at the measured place: a round stool without a back, else a rectangle square to its back."""
    centre = np.asarray(outline.centroid.coords[0])
    if seat is not None and np.hypot(*(seat.centre - centre)) <= 0.2:  # a neighbour's seat does not move the chair
        centre = seat.centre
    if back is None and seat is not None:
        radius = min(max(math.sqrt(seat.area / math.pi), 0.17), 0.23)
        return Found("chair", Point(centre).buffer(radius, quad_segs=4), top, points, "round", seat.level)
    measured_back = back is not None
    if back is None:  # at a table without a seen seat: the chair faces the nearest table edge
        away = np.array((0.0, 1.0))
        if table is not None:
            edge = table.polygon.exterior
            foot = np.asarray(edge.interpolate(edge.project(Point(centre))).coords[0])
            away = foot - centre if table.polygon.contains(Point(centre)) else centre - foot
        back = away / max(float(np.hypot(*away)), 1e-9)
    angle = math.atan2(back[1], back[0])
    if not measured_back and table is not None:  # only a missing back takes the table direction
        ring = np.asarray(table.polygon.minimum_rotated_rectangle.exterior.coords)
        edge = math.atan2(ring[1][1] - ring[0][1], ring[1][0] - ring[0][0])
        snapped = edge + round((angle - edge) / (math.pi / 2)) * (math.pi / 2)
        if abs(math.remainder(angle - snapped, math.tau)) <= math.radians(30):
            angle = snapped
    v = np.array((math.cos(angle), math.sin(angle)))  # towards the back
    u = np.array((v[1], -v[0]))
    ring = np.asarray(outline.exterior.coords)
    width = min(max(float(np.ptp(ring @ u)), 0.42), 0.52)
    depth = min(max(float(np.ptp(ring @ v)), 0.45), 0.56)
    cu, cv = float(centre @ u), float(centre @ v)
    shape = Polygon(_corners(u, v, cu - width / 2, cu + width / 2, cv - depth / 2, cv + depth / 2))
    return Found("chair", shape, top, points, "rect", None if seat is None else seat.level, (float(v[0]), float(v[1])))


def _back_of(xy: np.ndarray, h: np.ndarray, pick: np.ndarray, seat: _Seat) -> np.ndarray | None:
    """Direction from the seat to the chair-labelled points standing well above it."""
    above = pick[h[pick] > seat.level + 0.14]
    if len(above) < 40:
        return None
    offset = xy[above].mean(0) - seat.centre
    return offset / np.hypot(*offset) if np.hypot(*offset) >= 0.08 else None


def find_chairs(xy: np.ndarray, h: np.ndarray, cls: np.ndarray, names: np.ndarray, tables: list[Found], min_points: int = 50) -> list[Found]:
    """Single chairs from the chair-labelled points (metres).  A scan sees of a chair under a table often only the rim of
    its back: that counts at a table edge above the top, or when legs / a seat stand below it."""
    labelled = np.isin(names, _CHAIR_NAMES)
    wanted = labelled & (h > 0.02) & (h < 1.4)
    for table in tables:  # table surface labelled as chair (the rim of a back at the table edge stays)
        near = np.flatnonzero(wanted & (np.abs(h - table.top_m) < 0.035))
        wanted[near[shapely.contains_xy(table.polygon.buffer(-0.10), xy[near, 0], xy[near, 1])]] = False
    chair = np.flatnonzero(wanted)
    under = xy[(h > 0.05) & (h < 0.50) & (cls != _WALL) & (cls != 4)]
    under = under[np.argsort(under[:, 0], kind="stable")]
    if len(chair) < min_points:
        return []
    body = (h > 0.05) & (h < 1.3)
    for table in tables:
        near = np.flatnonzero(body & ~labelled & (np.abs(h - table.top_m) < 0.04))
        body[near[shapely.contains_xy(table.polygon, xy[near, 0], xy[near, 1])]] = False
    body = np.flatnonzero(body)
    body = body[np.argsort(xy[body, 0], kind="stable")]
    body_x = xy[body, 0]
    solid = body[(cls[body] != _WALL) & (cls[body] != 4)]
    points = xy[chair]
    low = points.min(0) - 0.2
    size = np.ceil((points.max(0) + 0.2 - low) / _CELL).astype(int) + 1
    raster = _Raster(float(low[0]), float(low[1]), int(size[0]), int(size[1]))
    _, labels = cv2.connectedComponents(cv2.dilate(raster.mask(points), _kernel(3)), connectivity=8)
    component = labels[raster.index(points)]
    order = np.argsort(component, kind="stable")
    groups = [group for group in np.split(order, np.flatnonzero(np.diff(component[order])) + 1) if len(group) >= 20]
    groups = [group[part] for group in groups for part in _split(points[group])]
    # fragments of one chair (back and seat seen apart) belong together while the union still has a chair's size
    centres = [points[group].mean(0) for group in groups]
    merged = True
    while merged:
        merged = False
        pairs = sorted((float(np.hypot(*(centres[i] - centres[j]))), i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))
                       if np.abs(centres[i] - centres[j]).max() < 0.45)
        for distance, i, j in pairs:
            union = np.concatenate((groups[i], groups[j]))
            corners = cv2.boxPoints(cv2.minAreaRect(points[union].astype(np.float32)))
            if distance < 0.45 and max(np.hypot(*(corners[1] - corners[0])), np.hypot(*(corners[2] - corners[1]))) <= 0.75:
                groups[i], centres[i] = union, points[union].mean(0)
                del groups[j], centres[j]
                merged = True
                break
    raw: list[tuple[Polygon, _Seat | None, np.ndarray | None, Found | None, float, int, np.ndarray]] = []
    for group in groups:
        if len(group) < min_points:
            continue
        z = h[chair[group]]
        top, bottom = float(np.percentile(z, 98)), float(np.percentile(z, 2))
        if not 0.50 <= top <= 1.40 or (top - bottom < 0.15 and top < 0.68):
            continue
        own = points[group]
        centre = own.mean(0)
        nearest = min(tables, key=lambda t: t.polygon.distance(Point(centre)), default=None)
        if nearest is not None and nearest.polygon.distance(Point(centre)) > 0.6:
            nearest = None
        if nearest is None:
            angle = _main_angle(own)
        else:
            corners = np.asarray(nearest.polygon.minimum_rotated_rectangle.exterior.coords)[:4]
            edge = corners[1] - corners[0]
            angle = math.atan2(float(edge[1]), float(edge[0]))
        u, v, a0, a1, b0, b1 = _rect(own, angle, 2, 98)
        if max(a1 - a0, b1 - b0) < 0.18:
            continue
        sizes = []
        for axis, lo, hi in ((u, a0, a1), (v, b0, b1)):
            if hi - lo < 0.45:  # the hidden part of the chair: towards the table it is pushed under, else both ways
                extra = 0.45 - (hi - lo)
                toward = 0.0
                if nearest is not None:
                    toward = float((np.asarray(nearest.polygon.centroid.coords[0]) - centre) @ axis)
                    foot = nearest.polygon.exterior.interpolate(nearest.polygon.exterior.project(Point(centre)))
                    near = float((np.asarray(foot.coords[0]) - centre) @ axis)
                    toward = near if abs(near) > 0.05 else (toward if abs(near) > 1e-3 else 0.0)
                if toward > 0.05:
                    hi += extra
                elif toward < -0.05:
                    lo -= extra
                else:
                    lo, hi = lo - extra / 2, hi + extra / 2
            elif hi - lo > 0.75:
                mid = (lo + hi) / 2
                lo, hi = mid - 0.375, mid + 0.375
            sizes.append((lo, hi))
        outline = Polygon(_corners(u, v, *sizes[0], *sizes[1]))
        if nearest is not None and nearest.polygon.exterior.distance(Point(centre)) <= 0.30 and top < nearest.top_m + 0.04:
            if np.count_nonzero((z >= 0.38) & (z <= 0.60)) < 60:
                continue  # at a table a chair shows its back above the top, or its seat: else it is a table leg or edge
        at_table = nearest is not None and nearest.polygon.exterior.distance(Point(centre)) <= 0.20 and top >= nearest.top_m + 0.04
        if top - bottom < 0.15 and not at_table:
            first, last = np.searchsorted(under[:, 0], (outline.bounds[0], outline.bounds[2]))
            if np.count_nonzero(shapely.contains_xy(outline, under[first:last, 0], under[first:last, 1])) < 30:
                continue  # a flat strip with nothing under it is no chair
        first, last = np.searchsorted(body_x, (outline.bounds[0], outline.bounds[2]))
        inside = body[first:last]
        inside = inside[shapely.contains_xy(outline, xy[inside, 0], xy[inside, 1])]
        if len(inside) and np.mean(labelled[inside]) < _MIN_CHAIR_SHARE:
            continue
        first, last = np.searchsorted(xy[solid, 0], (outline.bounds[0] - 0.5, outline.bounds[2] + 0.5))
        around = solid[first:last]
        seat = seat_of(xy[around], h[around], outline)
        if seat is not None and nearest is not None and nearest.polygon.distance(Point(seat.centre)) <= 0.3 and seat.level > nearest.top_m - 0.10:
            seat = None  # the edge of the table itself
        if _table_distance(tables, outline) > _ALONE and not _proven_alone(seat, xy[around], h[around], names[around], outline):
            continue
        back = None if seat is None else _back_of(xy, h, inside[labelled[inside]], seat)
        raw.append((outline, seat, back, nearest, top, int(len(group)), own))
    # whole seats: one chair each where the grouping around the labels missed or joined them
    seats = find_seats(xy[solid], h[solid], names[solid])
    if seats:
        chair = chair[np.argsort(xy[chair, 0], kind="stable")]
        whole = []
        for seat in seats:
            first, last = np.searchsorted(xy[chair, 0], (seat.centre[0] - 0.35, seat.centre[0] + 0.35))
            around = chair[first:last]
            around = around[np.hypot(*(xy[around] - seat.centre).T) <= 0.35]
            nearest = min(tables, key=lambda t: t.polygon.distance(Point(seat.centre)), default=None)
            if nearest is not None and nearest.polygon.distance(Point(seat.centre)) > 0.6:
                nearest = None
            if nearest is not None and nearest.polygon.distance(Point(seat.centre)) <= 0.3 and seat.level > nearest.top_m - 0.10:
                continue  # the edge of the table itself
            outline = Point(seat.centre).buffer(0.23, quad_segs=4)
            top = max(seat.level, float(np.percentile(h[around], 98))) if len(around) else seat.level
            whole.append((outline, seat, _back_of(xy, h, around, seat), nearest, top, int(seat.area / _CELL**2) + len(around), xy[around]))
        # a group that covers two seats is two chairs; a group with one seat of its own stays as it is
        raw = [entry for entry in raw if sum(entry[0].buffer(0.1).contains(Point(seat.centre)) for seat in seats) < 2]
        centres = [np.asarray(entry[0].centroid.coords[0]) for entry in raw]
        raw += [entry for entry in whole if all(np.hypot(*(entry[1].centre - c)) > 0.38 for c in centres)]
    # two halves of one back (no seat seen): together still no longer than one chair
    raw.sort(key=lambda entry: -entry[5])
    halves = set()
    for i, first in enumerate(raw):
        for j in range(i + 1, len(raw)):
            second = raw[j]
            if i in halves or j in halves or first[1] is not None or second[1] is not None or first[0].centroid.distance(second[0].centroid) >= 0.65:
                continue
            both = np.concatenate((first[6], second[6]))
            u, v, a0, a1, b0, b1 = _rect(both, _main_angle(both), 2, 98)
            (short, _, _, _), (long, axis, lo, hi) = sorted(((a1 - a0, u, a0, a1), (b1 - b0, v, b0, b1)), key=lambda side: side[0])
            along = np.sort(both @ axis)
            along = along[(along >= lo) & (along <= hi)]
            if len(along) > 1 and np.diff(along).max() <= 0.12 and (long <= 0.75 or (long <= 0.80 and short <= 0.25)):  # no gap between them
                halves.add(j)
    raw = [entry for i, entry in enumerate(raw) if i not in halves]
    # a back seen apart from its seat is one chair with it
    lost = set()
    for i, (outline, seat, back, nearest, top, count, _) in enumerate(raw):
        if seat is not None:
            continue
        for j, other in enumerate(raw):
            if j != i and j not in lost and other[1] is not None and other[2] is None:
                offset = np.asarray(outline.centroid.coords[0]) - other[1].centre
                if 0.1 <= np.hypot(*offset) <= 0.6:
                    raw[j] = (other[0], other[1], offset / np.hypot(*offset), other[3], max(other[4], top), other[5] + count, other[6])
                    lost.add(i)
                    break
    found = [_clean_chair(*entry[:6]) for i, entry in enumerate(raw) if i not in lost]
    # no chair inside another one
    found.sort(key=lambda item: (item.seat_m is None, -item.points))
    kept: list[Found] = []
    for item in found:
        if all(item.polygon.centroid.distance(other.polygon.centroid) >= 0.30
               and item.polygon.intersection(other.polygon).area <= 0.35 * min(item.polygon.area, other.polygon.area) for other in kept):
            kept.append(item)
    return kept


def find_office_furniture(xy: np.ndarray, h: np.ndarray, cls: np.ndarray, names: np.ndarray, refused: list[str] | None = None) -> tuple[list[Found], list[Found]]:
    """(tables, chairs) of one storey; points in metres, ``h`` above the floor."""
    tables = find_tables(xy, h, cls, names, refused)
    chairs = find_chairs(xy, h, cls, names, tables)
    outlined = find_outline_tables(xy, h, names, tables, chairs)
    if outlined:
        tables = [t for t in tables if not any(ring.polygon.buffer(0.1).covers(t.polygon) for ring in outlined)] + outlined
        chairs = find_chairs(xy, h, cls, names, tables)
    return tables, chairs


# ------------------------------------------------------------------------------------------------------- plan hook
def load_points(ply: Path, frame: Any, floor_z: float, units_per_metre: float, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(xy [m], height above the floor [m], class, fine label) of one storey of ``classified.ply``, thinned to 1.5 cm."""
    import json

    from samcloud.engine.ply_io import read_vertex_array

    empty = (np.zeros((0, 2)), np.zeros(0), np.zeros(0, np.uint8), np.zeros(0, "<U1"))
    vertices = read_vertex_array(ply)
    if "scalar_class" not in (vertices.dtype.names or ()):
        return empty
    kept_xyz, kept_index = [], []
    for start in range(0, len(vertices), 5_000_000):
        chunk = vertices[start:start + 5_000_000]
        local = np.asarray(frame.to_local(np.column_stack((chunk["x"], chunk["y"], chunk["z"])).astype(np.float64))) / units_per_metre
        local[:, 2] -= floor_z / units_per_metre
        keep = np.flatnonzero((local[:, 2] > 0.02) & (local[:, 2] < _READ_HEIGHT) & (local[:, 0] >= bounds[0]) & (local[:, 0] <= bounds[2])
                              & (local[:, 1] >= bounds[1]) & (local[:, 1] <= bounds[3]))
        kept_xyz.append(local[keep])
        kept_index.append(keep + start)
    xyz = np.concatenate(kept_xyz) if kept_xyz else np.zeros((0, 3))
    if not len(xyz):
        return empty
    index = np.concatenate(kept_index)
    voxel = np.floor(xyz / 0.015).astype(np.int64)
    voxel -= voxel.min(0)
    extent = voxel.max(0) + 1
    _, first = np.unique((voxel[:, 0] * extent[1] + voxel[:, 1]) * extent[2] + voxel[:, 2], return_index=True)
    xyz, data = xyz[first], vertices[index[first]]
    try:
        words = json.loads(ply.with_name("fine_labels.json").read_text(encoding="utf-8")).get("labels", [])
    except (OSError, ValueError):
        words = []
    lookup = np.array([""] + [str(word).strip().lower() for word in words])
    fine = np.asarray(data["fine_term"], np.int64) if "fine_term" in data.dtype.names else np.zeros(len(data), np.int64)
    fine[(fine < 0) | (fine >= len(lookup))] = 0
    return xyz[:, :2], xyz[:, 2], np.asarray(data["scalar_class"]), lookup[fine]


def _shape_of(entity: dict[str, Any], scale: float) -> Polygon | None:
    points = entity.get("points") or []
    if entity.get("type") != "polyline" or not entity.get("closed") or len(points) < 3:
        return None
    polygon = Polygon(np.asarray(points, float)[:, :2] / scale)
    polygon = polygon if polygon.is_valid else polygon.buffer(0)
    return polygon if polygon.geom_type == "Polygon" and not polygon.is_empty else None


def _short_side(polygon: Polygon) -> float:
    ring = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
    return float(min(np.hypot(*(ring[1] - ring[0])), np.hypot(*(ring[2] - ring[1]))))


def measured_item(item: Any, info: dict[str, Any], floor_z: float, units_per_metre: float) -> None:
    """Plan item of a measured table / chair: its measured height and a clean standard shape, which the 3D reconstruction
    leaves as it is (``fit["measured_by"]``)."""
    from samcloud.bim.furniture_recon.geometry import ItemFrame, box, cylinder, extrusion, frame_for_footprint, solid_to_plan

    polygon = Polygon(item.footprint)
    frame = frame_for_footprint(polygon, units_per_metre, floor_z)
    if info.get("back"):  # +y of the item frame points to the back
        item.facing_deg = math.degrees(math.atan2(-info["back"][1], -info["back"][0])) % 360
        centre = polygon.centroid
        frame = ItemFrame((float(centre.x), float(centre.y)), math.atan2(info["back"][1], info["back"][0]) - math.pi / 2,
                          units_per_metre, floor_z)
    shape = frame.polygon_to_item(polygon)
    x0, y0, x1, y1 = shape.bounds
    cx, cy, radius = shape.centroid.x, shape.centroid.y, math.sqrt(shape.area / math.pi)
    top = float(info["top"])

    def pedestal(under: float, foot: float) -> list[Any]:
        return [cylinder("pedestal", cx, cy, 0.04, 0.03, under, source="prior"), cylinder("foot", cx, cy, foot, 0.0, 0.03, source="prior")]

    def legs(corners: Any, size: float, under: float) -> list[Any]:
        return [box("leg", x - size / 2, x + size / 2, y - size / 2, y + size / 2, 0.0, under, source="prior") for x, y in corners]

    if info["kind"] != "chair":
        under = top - 0.03
        if info["shape"] == "round":
            solids = [cylinder("top", cx, cy, radius, under, top), *pedestal(under, 0.6 * radius)]
        else:
            inner = shape.buffer(-0.08, join_style="mitre").simplify(0.02)
            solids = [extrusion("top", shape, under, top)]
            if inner.geom_type == "Polygon" and not inner.is_empty:
                solids += legs(list(inner.exterior.coords)[:-1], 0.05, under)
    else:
        seat = float(info.get("seat") or min(0.46, max(top - 0.25, 0.40)))
        if info["shape"] == "round":  # a stool ends at its seat
            top = seat
            solids = [cylinder("seat", cx, cy, radius, seat - 0.05, seat), *pedestal(seat - 0.05, 0.8 * radius)]
        else:
            top = min(max(top, seat + 0.30), 1.20)
            corners = [(x, y) for x in (x0 + 0.04, x1 - 0.04) for y in (y0 + 0.04, y1 - 0.04)]
            solids = [box("seat", x0, x1, y0, y1, seat - 0.05, seat), box("back", x0, x1, y1 - 0.04, y1, seat, top),
                      *legs(corners, 0.035, seat - 0.05)]
    item.solids = [solid_to_plan(solid, frame) for solid in solids]
    item.mesh, item.shape_source = None, "parametric"
    item.z_min, item.z_max, item.z_source = floor_z, floor_z + top * units_per_metre, "points"
    item.fit = {"measured_by": "office_furniture", "points": int(info["points"])}


def _labelled_otherwise(xy: np.ndarray, h: np.ndarray, names: np.ndarray, outline: Polygon) -> bool:
    """Positive evidence against a chair: most points there carry the label of something else (no label proves nothing)."""
    pick = names[(h > 0.05) & (h < 1.4) & shapely.contains_xy(outline, xy[:, 0], xy[:, 1])]
    if not len(pick):
        return False
    seats = [name for name in np.unique(pick) if any(word in name for word in _SEAT_WORDS)]
    sits = np.isin(pick, seats)
    return float(np.mean((pick != "") & ~sits)) >= 0.5 and float(np.mean(sits)) < _MIN_CHAIR_SHARE


def disproven_chair(points: np.ndarray, names: np.ndarray, footprint: Polygon, tables: list[Polygon], floor_z: float,
                    units_per_metre: float) -> bool:
    """A chair away from every table whose points say it is something else (plan units, ``names`` = fine label of every point)."""
    upm = float(units_per_metre)

    def metres(shape: Polygon) -> Polygon:
        return shapely.affinity.scale(shape, 1.0 / upm, 1.0 / upm, origin=(0.0, 0.0))

    outline = metres(footprint)
    if any(metres(table).distance(outline) <= _ALONE for table in tables):
        return False
    xy, h = points[:, :2] / upm, (points[:, 2] - floor_z) / upm
    return _labelled_otherwise(xy, h, names, outline)


def _on_legs(xy: np.ndarray, h: np.ndarray) -> bool:
    """Legs near the floor: three or more separate thin spots, spread both ways (a crate or a rack base is one long piece)."""
    low = xy[(h > 0.05) & (h < 0.30)]
    if len(low) < _LEG_MIN_POINTS:
        return False
    origin = low.min(0) - 0.1
    size = np.ceil((low.max(0) + 0.1 - origin) / _CELL).astype(int) + 1
    raster = _Raster(float(origin[0]), float(origin[1]), int(size[0]), int(size[1]))
    _, _, stats, centres = cv2.connectedComponentsWithStats(cv2.dilate(raster.mask(low), _kernel(3)), connectivity=8)
    spots = stats[1:]
    if len(spots) < 3 or spots[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max() * _CELL > 0.18:
        return False
    return float(np.ptp(centres[1:], axis=0).min()) * _CELL >= 0.2


def proven_new_chair(points: np.ndarray, names: np.ndarray, footprint: Polygon, floor_z: float, units_per_metre: float) -> bool:
    """A chair to be ADDED needs a proof (plan units, the instance's points): a seat label, or legs, or a seat with room
    under it (a box has a level top too, but its sides are closed down to the floor)."""
    upm = float(units_per_metre)
    outline = shapely.affinity.scale(footprint, 1.0 / upm, 1.0 / upm, origin=(0.0, 0.0))
    xy, h = points[:, :2] / upm, (points[:, 2] - floor_z) / upm
    pick = names[(h > 0.05) & (h < 1.4)]
    if len(pick) and np.mean([any(word in name for word in _SEAT_WORDS) for name in pick]) >= _MIN_CHAIR_SHARE:
        return True
    if _on_legs(xy, h):
        return True
    seat = seat_of(xy, h, outline)
    if seat is None or seat.under < _SEAT_MIN_UNDER:
        return False
    corners = [np.asarray(point) for point in outline.minimum_rotated_rectangle.exterior.coords[:4]]
    low, high = np.min(corners, axis=0) - 0.3, np.max(corners, axis=0) + 0.3
    size = np.ceil((high - low) / _CELL).astype(int) + 1
    raster = _Raster(float(low[0]), float(low[1]), int(size[0]), int(size[1]))
    below = [(0.08, max(seat.level - 0.08, 0.2))]
    sides = _closed_sides(corners, xy, h, raster.mask(xy[:0]), raster, seat.level, below)
    return sum(share >= _CLOSED_SIDE for share, _ in sides) < 2


def free_top(table: Found, xy: np.ndarray, h: np.ndarray, cls: np.ndarray, chairs: list[Found]) -> bool:
    """A desk-high plate that is no corpus: no long side closed from floor to top, and two or more chairs along a long side."""
    if not _MIN_TOP <= table.top_m <= _STANDING_FROM:
        return False
    corners = [np.asarray(point) for point in table.polygon.minimum_rotated_rectangle.exterior.coords[:4]]
    low, high = np.min(corners, axis=0) - 0.3, np.max(corners, axis=0) + 0.3
    near = np.all((xy >= low) & (xy <= high), axis=1)
    size = np.ceil((high - low) / _CELL).astype(int) + 1
    raster = _Raster(float(low[0]), float(low[1]), int(size[0]), int(size[1]))
    wall = cv2.dilate(raster.mask(xy[near & (cls == _WALL) & (h > 0.2) & (h < 1.2)]), _kernel(9))
    edges = list(zip(corners, corners[1:] + corners[:1]))
    longest = max(float(np.hypot(*(b - a))) for a, b in edges)
    sides = [share for share, length in _closed_sides(corners, xy[near], h[near], wall, raster, table.top_m) if length > 0.8 * longest]
    if not sides or max(sides) >= _CLOSED_SIDE:
        return False
    return any(sum(shapely.LineString([a, b]).distance(chair.polygon.centroid) <= 0.6 for chair in chairs) >= 2
               for a, b in edges if np.hypot(*(b - a)) > 0.8 * longest)


def _plate_shows(points: np.ndarray, outline: Polygon, top: float, units_per_metre: float) -> bool:
    """Half of the outline (5 cm cells) has points at its top height (plan units, height above the floor)."""
    x0, y0, x1, y1 = outline.bounds
    level = points[(np.abs(points[:, 2] - top) <= 0.03 * units_per_metre) & (points[:, 0] >= x0) & (points[:, 0] <= x1)
                   & (points[:, 1] >= y0) & (points[:, 1] <= y1)]
    level = level[shapely.contains_xy(outline, level[:, 0], level[:, 1])]
    cell = 0.05 * units_per_metre
    return len(np.unique(np.floor(level[:, :2] / cell).astype(np.int64), axis=0)) * cell**2 >= 0.5 * outline.area


def _remaining_top(points: np.ndarray) -> tuple[Polygon, float, int] | None:
    """Largest connected, level patch at least 40 cm across in both directions."""
    if not len(points):
        return None
    xy, h = points[:, :2], points[:, 2]
    low = xy.min(0) - 0.15
    size = np.ceil((xy.max(0) + 0.15 - low) / _CELL).astype(int) + 1
    raster = _Raster(float(low[0]), float(low[1]), int(size[0]), int(size[1]))
    rows, cols = raster.index(xy)
    for z, mask in _surfaces(xy, h, raster, min_area=(0.40 - _CELL)**2):
        members = (mask[rows, cols] > 0) & (np.abs(h - z) <= _TOP_HALF)
        if not members.any():
            continue
        rect = shapely.MultiPoint(xy[members]).minimum_rotated_rectangle
        if (isinstance(rect, Polygon) and _short_side(rect) >= 0.40 - 1e-9
                and raster.mask(xy[members]).sum() * _CELL**2 >= _MIN_FILL * rect.area):
            return rect, float(np.median(h[members])), int(members.sum())
    return None


def resolve_table_overlaps(items: list[Any], floor_z: float, upm: float) -> list[Any]:
    """Resolve failed automatic table fits against the final, possibly edited furniture."""
    from samcloud.bim.plan_model import furniture_was_edited

    kept = []
    for item in items:
        cells = (item.fit or {}).get("table_cells")
        if (not cells or item.shape_source != "footprint" or furniture_was_edited(item.fit, item.z_source)
                or item.semantic_label not in _TABLE_NAMES or item.mounting in ("wall", "resting")):
            kept.append(item)
            continue
        outline = Polygon(item.footprint)
        if not outline.is_valid or outline.is_empty:
            kept.append(item)
            continue
        points = np.asarray(cells) / [50, 50, 100]
        claimed = np.zeros(len(points), bool)
        for peer in items:
            if (peer.shape_source != "parametric" or furniture_was_edited(peer.fit, peer.z_source)
                    or peer.mounting in ("wall", "resting")
                    or (peer.semantic_label not in _TABLE_NAMES and peer.semantic_label not in _STORAGE)
                    or peer.z_min is None or peer.z_max is None or peer.z_min > floor_z + 0.15 * upm
                    or (peer.z_source == "default" and not (peer.fit or {}).get("points"))):
                continue
            # Only points at the peer's top compete. A shelf above or a chair
            # underneath the table cannot claim the horizontal surface.
            level = np.abs(points[:, 2] - (peer.z_max - floor_z) / upm) <= 0.06
            if not level.any():
                continue
            shape = Polygon(peer.footprint)
            if not shape.is_valid or shape.intersection(outline).area <= 0.25 * min(outline.area, shape.area):
                continue
            claimed |= level & shapely.intersects_xy(shape, points[:, 0] * upm, points[:, 1] * upm)
        if claimed.sum() < 10:  # isolated returns are not evidence of a shared top
            kept.append(item)
            continue
        surface = _remaining_top(points[~claimed])
        if surface is not None:
            rect, top, count = surface
            reduced = replace(item, footprint=(np.asarray(rect.exterior.coords[:-1]) * upm).tolist(), parts=[])
            measured_item(reduced, {"kind": "table", "shape": "rect", "top": top, "points": count}, floor_z, upm)
            kept.append(reduced)
    return kept


def check_table_items(items: list[Any], points: np.ndarray | None, floor_z: float, units_per_metre: float) -> tuple[list[Any], list[dict[str, Any]]]:
    """Plan "tables" that cannot be one (not measured by this module, not set by a person or the assistant): a sliver is removed; one
    too low, high or small becomes plain furniture unless the points (plan units, z above the floor, as ``load_class_points`` gives
    them) show a low coffee / high table top there."""
    upm = float(units_per_metre)
    kept: list[Any] = []
    report: list[dict[str, Any]] = []
    for item in items:
        outline = Polygon(item.footprint) if len(item.footprint) >= 3 else Polygon()
        if (str(item.semantic_label or "").strip().lower() not in ("table", "desk") or (item.fit or {}).get("measured_by")
                or item.z_source in ("assistant", "user") or item.z_max is None or not outline.is_valid):
            kept.append(item)
            continue
        area, height = outline.area / upm**2, (float(item.z_max) - floor_z) / upm
        if area < _SLIVER_AREA:
            report.append({"id": item.id, "removed": True, "area_m2": round(area, 3)})
            continue
        short = _short_side(outline) / upm
        high = height > _ITEM_HEIGHT[1] and item.z_source != "instance_bbox"  # a box also holds what stands on the table
        plausible = _ITEM_HEIGHT[0] <= height and not high and area >= _ITEM_MIN_AREA and short >= _ITEM_MIN_SHORT
        if not plausible and not (area >= 0.25 and short >= 0.35 and height >= 0.25 and points is not None and len(points)
                                  and _plate_shows(points, outline, float(item.z_max) - floor_z, upm)):
            report.append({"id": item.id, "from": item.label, "to": "Möbel", "top_m": round(height, 2), "area_m2": round(area, 2)})
            item.label, item.semantic_label = "Möbel", "furniture"
        elif height < _ITEM_HEIGHT[0]:  # a proven top that low is a coffee table, whatever the label said
            item.label, item.semantic_label = "Couchtisch", "coffee table"
        kept.append(item)
    return kept, report


def merge_into_layers(layers: dict[str, list[dict[str, Any]]], tables: list[Found], chairs: list[Found], units_per_metre: float,
                      blocks: tuple[Polygon, ...] | list[Polygon] = (), disproven: Callable[[Polygon], bool] | None = None,
                      free: Callable[[Found], bool] | None = None) -> dict[str, int]:
    """Measured tables and chairs take the place of the plan's fragments of them; nothing else is touched or doubled.
    A chair the plan has that ``disproven`` (outline in metres) refutes on the points is removed. A cabinet outline over a
    table that ``free`` shows to be no corpus is cut back to what lies beside the table (nothing left: removed)."""
    scale = float(units_per_metre)
    furniture = layers.setdefault("A-FURN", [])
    old = [(entity, shape, str(entity.get("_semantic_label") or entity.get("_label") or "a-furn").strip().lower())
           for name in ("A-FURN", "A-EINB") for entity in layers.get(name, []) if (shape := _shape_of(entity, scale)) is not None]
    gone: list[dict[str, Any]] = []
    new: list[Found] = []
    cut_off: list[Polygon] = []
    open_tops = unary_union([table.polygon for table in tables if free is not None and free(table)] or [Polygon()]).buffer(0.05)
    for index, (entity, shape, label) in enumerate(old):
        if label not in _STORAGE or shape.intersection(open_tops).area <= 0.2:
            continue
        rest = shape.difference(open_tops)
        pieces = [piece for piece in getattr(rest, "geoms", [rest]) if piece.area >= 0.15 and _short_side(piece) >= 0.25]
        if not pieces:
            gone.append(entity)
            continue
        piece = max(pieces, key=lambda item: item.area)
        cut_off.append(shape.difference(piece))
        entity["points"] = [[float(x) * scale, float(y) * scale] for x, y in list(piece.exterior.coords)[:-1]]
        entity["holes"] = []
        point = piece.representative_point()
        for note in layers.get("A-ANNO", []):
            if entity.get("_furn_id") is not None and note.get("_furn_id") == entity["_furn_id"]:
                note["point"] = [point.x * scale, point.y * scale]
        old[index] = (entity, piece, label)
    removed = {id(entity) for entity in gone}
    for found in tables:
        replaced = [entry for entry in old if entry[2] in _REPLACEABLE and entry[1].intersection(found.polygon).area >= 0.5 * entry[1].area]
        replaced_ids = {id(entry[0]) for entry in replaced} | removed
        covered = unary_union([*blocks, *(shape for entity, shape, label in old if id(entity) not in replaced_ids and label not in _CHAIR_LABELS)])
        if covered.intersection(found.polygon).area > 0.4 * found.polygon.area:
            continue  # the plan already has something there (a cabinet, a kitchen, a larger desk)
        gone.extend(entry[0] for entry in replaced)
        new.append(found)
    for found in chairs:
        gone.extend(entity for entity, shape, label in old if (label in _CHAIR_LABELS and (
            shape.centroid.distance(found.polygon.centroid) < 0.35 or shape.intersection(found.polygon).area > 0.3 * min(shape.area, found.polygon.area)))
            or (label in _GENERIC_LABELS and shape.intersection(found.polygon).area >= 0.6 * shape.area))  # a nameless scrap of it
        new.append(found)
    replaced_ids = {id(entity) for entity in gone}
    unproven = [entity for entity, shape, label in old
                if disproven is not None and label in _CHAIR_LABELS and id(entity) not in replaced_ids and disproven(shape)]
    gone.extend(unproven)
    dead = {id(entity) for entity in gone}
    dead_ids = {entity["_furn_id"] for entity in gone if entity.get("_furn_id") is not None}
    dead_area = unary_union([*(shape for entity, shape, _ in old if id(entity) in dead), *cut_off, Polygon()]).buffer(0.02)
    for name in ("A-FURN", "A-EINB", "A-ANNO", "A-FURN-DETL"):
        if name not in layers:
            continue
        kept = []
        for entity in layers[name]:
            if id(entity) in dead or (name == "A-ANNO" and entity.get("_furn_id") in dead_ids):
                continue
            if name == "A-FURN-DETL" and len(entity.get("points") or []) >= 2:
                if dead_area.covers(shapely.LineString(np.asarray(entity["points"], float)[:, :2] / scale)):
                    continue
            kept.append(entity)
        layers[name] = kept
    furniture = layers["A-FURN"]
    number = max((int(e.get("_furn_id") or 0) for entries in layers.values() for e in entries), default=0)
    names = {"table": "Tisch", "desk": "Schreibtisch", "chair": "Stuhl"}
    for found in new:
        number += 1
        ring = [[float(x) * scale, float(y) * scale] for x, y in list(found.polygon.exterior.coords)[:-1]]
        furniture.append({
            "type": "polyline", "points": ring, "closed": True, "holes": [], "_furn_id": number, "_label": names[found.kind],
            "_semantic_label": found.kind, "_footprint_kind": found.shape, "_footprint_dev90": 0.0, "_hausdorff": 0.0,
            "_wall_aligned": False,
            "_office": {"kind": found.kind, "shape": found.shape, "top": round(found.top_m, 3), "points": found.points,
                        "seat": found.seat_m, "back": found.back},
        })
        point = found.polygon.representative_point()
        text = names[found.kind] if found.kind == "chair" else f"{names[found.kind]} h={found.top_m:.2f}"  # as plan._furniture_label_text
        layers.setdefault("A-ANNO", []).append({
            "type": "text", "text": text, "point": [point.x * scale, point.y * scale],
            "height": (0.08 if found.polygon.area < 1.0 else 0.12) * scale, "rotation": 0.0, "_furn_id": number,
        })
    return {"tables": sum(f.kind != "chair" for f in new), "chairs": sum(f.kind == "chair" for f in new),
            "replaced": len(dead) - len(unproven), "unproven_chairs_removed": len(unproven), "cabinets_cut_back": len(cut_off)}


def add_office_furniture(
    layers: dict[str, list[dict[str, Any]]], project: Path, frame: Any, floor_z: float, units_per_metre: float, rooms: list[Polygon],
) -> dict[str, Any]:
    """Plan hook: detect on ``products/classified/classified.ply`` inside ``rooms`` (local units) and update ``layers``.
    Returns the counts, or ``{"skipped": reason}`` when nothing could be looked at."""
    from samcloud.ortho.plan import _insert_footprint  # (plan imports this module)
    from samcloud.scan_cad.project import reduced_frame

    def skipped(reason: str) -> dict[str, Any]:
        _LOGGER.warning("office furniture skipped: %s", reason)
        return {"skipped": reason}

    ply = Path(project) / "products" / "classified" / "classified.ply"
    if not ply.is_file():
        return skipped("no classified point cloud (products/classified/classified.ply)")
    if not rooms:
        return skipped("no rooms in the plan")
    upm = max(float(units_per_metre), 1e-9)
    area = shapely.affinity.scale(unary_union(list(rooms)), 1.0 / upm, 1.0 / upm, origin=(0.0, 0.0)).buffer(0.3)
    xy, h, cls, names = load_points(ply, reduced_frame(project, frame), floor_z, upm, area.bounds)
    if not len(xy):
        return skipped("no classified points inside the plan (cloud without scalar_class, or another frame)")
    inside = shapely.contains_xy(area, xy[:, 0], xy[:, 1])
    xy, h, cls, names = xy[inside], h[inside], cls[inside], names[inside]
    refused: list[str] = []
    tables, chairs = find_office_furniture(xy, h, cls, names, refused)
    blocks = [shapely.affinity.scale(shape, 1.0 / upm, 1.0 / upm, origin=(0.0, 0.0))
              for name, entities in layers.items() for entity in entities
              if entity.get("type") == "insert" and (shape := _insert_footprint(entity)) is not None]
    solid = (cls != _WALL) & (cls != 4)
    sxy, sh, snames = xy[solid], h[solid], names[solid]
    labelled = bool(np.any(names != ""))
    report = merge_into_layers(
        layers, tables, chairs, upm, blocks,
        (lambda shape: _table_distance(tables, shape) > _ALONE and _labelled_otherwise(sxy, sh, snames, shape)) if labelled else None,
        lambda table: free_top(table, xy, h, cls, chairs))
    if not labelled:
        report["note"] = "no fine labels: no chairs can be measured, the plan's chairs are kept"
        _LOGGER.warning("office furniture: %s", report["note"])
    _LOGGER.info("office furniture: %s (%d table(s), %d chair(s) measured); surfaces refused: %s", report, len(tables), len(chairs), refused)
    return report
