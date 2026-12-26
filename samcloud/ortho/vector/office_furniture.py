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
from dataclasses import dataclass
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

_TABLE_NAMES = ("table", "desk", "dining table", "coffee table")
_OTHER_NAMES = ("kitchen counter", "kitchen cabinet", "kitchen sink", "stove", "washbasin", "bed", "mattress", "blanket", "cushion", "sofa",
                "armchair", "chest of drawers", "shelf", "bookcase", "sideboard", "tv stand", "wardrobe", "radiator")
_CHAIR_NAMES = ("chair", "stool")
_REPLACEABLE = frozenset({"table", "desk", "dining table", "coffee table", "a-furn", "möbel", "objekt", "furniture", "tisch",
                          "schreibtisch", "esstisch", "couchtisch"})
_CHAIR_LABELS = frozenset({"chair", "stuhl", "stool", "hocker"})
_GENERIC_LABELS = frozenset({"a-furn", "möbel", "objekt", "furniture"})


@dataclass(slots=True)
class Found:
    kind: str  # table | desk | chair
    polygon: Polygon  # metres
    top_m: float
    points: int
    shape: str = "rect"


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
def _surfaces(xy: np.ndarray, h: np.ndarray, raster: _Raster) -> list[tuple[float, np.ndarray]]:
    """(height, cell mask) of the horizontal surfaces wider than about 0.2 m, one per place and height."""
    order = np.argsort(h, kind="stable")
    sorted_h = h[order]
    found: list[tuple[int, float, np.ndarray, tuple[slice, slice]]] = []
    for z in np.arange(_TOP_LOW, _TOP_HIGH + 1e-9, _TOP_STEP):
        band = order[np.searchsorted(sorted_h, z - _TOP_HALF):np.searchsorted(sorted_h, z + _TOP_HALF)]
        if len(band) < _MIN_AREA / _CELL**2 * _MIN_FILL:
            continue
        mask = cv2.morphologyEx(raster.mask(xy[band]), cv2.MORPH_CLOSE, _kernel(5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(7))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for index in range(1, count):
            left, top, width, height, area = stats[index]
            if area * _CELL**2 >= _MIN_AREA:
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


def _closed_sides(corners: list[np.ndarray], xy: np.ndarray, h: np.ndarray, wall: np.ndarray, raster: _Raster, top: float) -> list[tuple[float, float]]:
    """(share closed from floor to top, side length) of each outline side; samples at a wall are not judged."""
    ring = np.asarray(corners)
    low, high = ring.min(0) - 0.1, ring.max(0) + 0.1
    near = np.flatnonzero((xy[:, 0] >= low[0]) & (xy[:, 0] <= high[0]) & (xy[:, 1] >= low[1]) & (xy[:, 1] <= high[1]) & (h >= 0.08) & (h <= top - 0.08))
    bins = [(0.08, 0.28), (0.28, 0.48), (0.48, max(top - 0.08, 0.52))]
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
        if (len(closed) >= 2 and table_share < 0.7) or (long_closed and table_share < 0.3):
            refuse(f"closed to the floor ({', '.join(f'{s:.2f}' for s, _ in sides)})")
            continue
        polygon, shape = Polygon(corners), "rect"
        if top > _STANDING_FROM and table_share < 0.5:  # a high top is a counter or cabinet, unless open below with seats at it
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
        label_names, counts = np.unique(labels[np.isin(labels, _TABLE_NAMES)], return_counts=True)
        kind = "desk" if len(counts) and label_names[counts.argmax()] == "desk" else "table"
        tables.append(Found(kind, polygon, top, int(len(members)), shape))
    return _join_rows(tables)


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
    found: list[Found] = []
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
        found.append(Found("chair", outline, top, int(len(group))))
    # no chair inside another one
    found.sort(key=lambda item: -item.points)
    kept: list[Found] = []
    for item in found:
        if all(item.polygon.intersection(other.polygon).area <= 0.35 * min(item.polygon.area, other.polygon.area) for other in kept):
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


def merge_into_layers(layers: dict[str, list[dict[str, Any]]], tables: list[Found], chairs: list[Found], units_per_metre: float,
                      blocks: tuple[Polygon, ...] | list[Polygon] = ()) -> dict[str, int]:
    """Measured tables and chairs take the place of the plan's fragments of them; nothing else is touched or doubled."""
    scale = float(units_per_metre)
    furniture = layers.setdefault("A-FURN", [])
    old = [(entity, shape, str(entity.get("_semantic_label") or entity.get("_label") or "a-furn").strip().lower())
           for name in ("A-FURN", "A-EINB") for entity in layers.get(name, []) if (shape := _shape_of(entity, scale)) is not None]
    gone: list[dict[str, Any]] = []
    new: list[Found] = []
    for found in tables:
        replaced = [entry for entry in old if entry[2] in _REPLACEABLE and entry[1].intersection(found.polygon).area >= 0.5 * entry[1].area]
        replaced_ids = {id(entry[0]) for entry in replaced}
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
    dead = {id(entity) for entity in gone}
    dead_ids = {entity["_furn_id"] for entity in gone if entity.get("_furn_id") is not None}
    dead_area = unary_union([shape for entity, shape, _ in old if id(entity) in dead] or [Polygon()]).buffer(0.02)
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
        })
        point = found.polygon.representative_point()
        text = names[found.kind] if found.kind == "chair" else f"{names[found.kind]} h={found.top_m:.2f}"  # as plan._furniture_label_text
        layers.setdefault("A-ANNO", []).append({
            "type": "text", "text": text, "point": [point.x * scale, point.y * scale],
            "height": (0.08 if found.polygon.area < 1.0 else 0.12) * scale, "rotation": 0.0, "_furn_id": number,
        })
    return {"tables": sum(f.kind != "chair" for f in new), "chairs": sum(f.kind == "chair" for f in new), "replaced": len(dead)}


def add_office_furniture(
    layers: dict[str, list[dict[str, Any]]], project: Path, frame: Any, floor_z: float, units_per_metre: float, rooms: list[Polygon],
) -> dict[str, Any]:
    """Plan hook: detect on ``products/classified/classified.ply`` inside ``rooms`` (local units) and update ``layers``."""
    from samcloud.ortho.plan import _insert_footprint  # (plan imports this module)
    from samcloud.scan_cad.project import reduced_frame

    ply = Path(project) / "products" / "classified" / "classified.ply"
    if not ply.is_file() or not rooms:
        return {}
    upm = max(float(units_per_metre), 1e-9)
    area = shapely.affinity.scale(unary_union(list(rooms)), 1.0 / upm, 1.0 / upm, origin=(0.0, 0.0)).buffer(0.3)
    xy, h, cls, names = load_points(ply, reduced_frame(project, frame), floor_z, upm, area.bounds)
    if not len(xy):
        return {}
    inside = shapely.contains_xy(area, xy[:, 0], xy[:, 1])
    xy, h, cls, names = xy[inside], h[inside], cls[inside], names[inside]
    refused: list[str] = []
    tables, chairs = find_office_furniture(xy, h, cls, names, refused)
    blocks = [shapely.affinity.scale(shape, 1.0 / upm, 1.0 / upm, origin=(0.0, 0.0))
              for name, entities in layers.items() for entity in entities
              if entity.get("type") == "insert" and (shape := _insert_footprint(entity)) is not None]
    report = merge_into_layers(layers, tables, chairs, upm, blocks)
    _LOGGER.info("office furniture: %s (%d table(s), %d chair(s) measured); surfaces refused: %s", report, len(tables), len(chairs), refused)
    return report
