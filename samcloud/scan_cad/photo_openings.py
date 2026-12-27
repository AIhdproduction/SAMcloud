# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Doors and windows the station panoramas show and the points do not: glass without returns, a doorway no laser ray passed.

The classification of a scan keeps what SAM3 saw in every panorama (``products/scan_classes/sam``).  Its door and window masks
are projected on the plane of a measured wall, with the depths of the panorama telling what stands in front of that wall.  A
window has to appear at the same place of the wall from two directions, or from one with the points of its frame around it: what
is seen *through* the wall plane (another opening, a reflection) moves along the wall with the viewpoint.  A door needs a hole
with measured jambs and lintel, a picture that shows a door there, and a way through the wall: the frame of a leaf that stands
open in front of a wall is a hole with jambs and a lintel too, and its glass even sends the rays somewhere behind the wall.

No model runs here, nothing is written, and a project without panoramas or with unreadable ones keeps its openings."""

from __future__ import annotations

import hashlib
import logging
import math
import zipfile
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from samcloud.scan_cad.walls import ScanWalls

_LOGGER = logging.getLogger(__name__)
PHOTO_WINDOW, PHOTO_DOOR = "scan-photo-window", "scan-photo-door"
UNSEEN, OTHER, WINDOW, DOOR, MIRROR, OBJECT = range(6)  # labels of a wall picture; OBJECT: furniture, a screen, a picture
CELL_M = 0.02  # of a wall picture
SCORE = 0.4  # threshold of the classification
IN_WALL_M = 0.30  # frame, blind and reveal lie this close to the wall plane; anything nearer to the camera hides the wall
RANGE_M, STEEPEST = 30.0, 0.26  # farthest camera; sine of the flattest view on the wall
WINDOW_M = (0.45, 3.2, 0.45)  # narrowest, widest, lowest window
DOOR_WIDTH_M, DOOR_HEAD_M = (0.60, 1.40), (1.85, 2.50)
SEEN, FILLED = 0.55, 0.70  # share of a rectangle a station must see; share of what it sees that must be window
EDGE_M = 0.12  # the left and the right edge of a window are at the same place in every picture
POST = 0.80  # the window score of a post, against that of the fields beside it
PLANES_M = (0.0, -0.05, 0.05, -0.10, 0.10, -0.15, 0.15, -0.20, 0.20, -0.25, 0.25)  # where the glass stands beside the middle of the wall
APART_DEG = 8.0  # two views from nearly one direction prove no depth
FRAMED = 0.50  # share of the outline with points, for a window only one station shows
OTHER_STOREY_M = 0.50  # an indoor camera this far below the floor or above the ceiling stands in another storey
GLAZING_M = 1.0  # a wall this close to a measured glazing: the pictures show the windows of the glazing
SETBACK_M = 0.05  # a window frame stands back from the wall face of the room, a picture or a mirror hangs in front of it
FOREIGN = 0.15  # share of mirror or furniture in the rectangle that forbids an opening
APPLIANCE, SANITARY = 120, 121
CARRIER_CODES = (6, 72, 100)  # building, outdoor wall, wall
HOLE_CELL_M = 0.05
DOOR_SHOWN = 0.20  # share of door in the frame and the hole of a measured doorway
CLOSED = 0.25  # share of a doorway with points in the depth of the wall: a wall goes on there (measured: 0.06 open, 0.5 behind a leaf)

UNREADABLE = (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile, zlib.error)


@dataclass(slots=True)
class WallPicture:
    """What one station shows of a wall plane: rows from the floor upwards, columns along the wall."""

    label: np.ndarray
    window: np.ndarray  # score 0..1
    passed: np.ndarray  # the view goes on behind the wall
    eye: np.ndarray  # camera: along the wall, distance from it (signed), height
    outdoor: bool = False
    name: str = ""

    def weight(self, u: float) -> float:
        """Pixels per area on the wall at ``u``."""
        away = math.hypot(self.eye[0] - u, self.eye[1])
        return abs(self.eye[1]) / max(away, 2.0) ** 3


@dataclass(frozen=True, slots=True)
class Rectangle:
    left: float
    right: float
    sill: float
    head: float
    stations: tuple[str, ...] = ()
    outdoor: bool = False  # one of the stations stands outdoors
    framed: float = 0.0

    @property
    def width(self) -> float:
        return self.right - self.left


# ---------------------------------------------------------------------------------------------- rectangles in wall pictures

def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(flags, dtype=np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _share(mask: np.ndarray, seen: np.ndarray) -> float:
    count = int(seen.sum())
    return float((mask & seen).sum()) / count if count else 0.0


def _box(rectangle: Rectangle) -> tuple[slice, slice]:
    return (slice(round(rectangle.sill / CELL_M), round(rectangle.head / CELL_M)),
            slice(max(round(rectangle.left / CELL_M), 0), round(rectangle.right / CELL_M)))


def _posts(level: np.ndarray) -> np.ndarray:
    """Columns whose window score drops against the fields within 0.6 m on both sides."""
    reach = round(0.6 / CELL_M)
    padded = np.concatenate((np.zeros(reach), level, np.zeros(reach)))
    beside = np.lib.stride_tricks.sliding_window_view(padded, reach).max(axis=1)
    before, after = beside[:len(level)], beside[reach + 1:reach + 1 + len(level)]
    return level <= POST * np.minimum(before, after)


def window_rectangles(picture: WallPicture) -> list[Rectangle]:
    """The windows one station shows on the wall plane, split at the posts between them."""
    known = picture.label != UNSEEN
    score = np.where(picture.label == WINDOW, picture.window, 0.0)
    found = (score >= SCORE).astype(np.uint8)
    # transoms are bridged up and down, posts between two windows are not
    tall = cv2.morphologyEx(found, cv2.MORPH_CLOSE, np.ones((round(0.24 / CELL_M) + 1, 1), np.uint8)) > 0
    near = cv2.morphologyEx(found, cv2.MORPH_CLOSE, np.ones((round(0.5 / CELL_M) + 1,) * 2, np.uint8)) > 0
    mask = cv2.morphologyEx((tall | near & ~known).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 9), np.uint8))
    count, parts, boxes, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    result = []
    for number in range(1, count):
        x, y, wide, high, _ = boxes[number]
        part = parts[y:y + high, x:x + wide] == number
        shown = part & known[y:y + high, x:x + wide]
        columns = part.sum(axis=0)
        level = (score[y:y + high, x:x + wide] * shown).sum(axis=0) / np.maximum(shown.sum(axis=0), 1)
        for a, b in _runs((columns >= 0.5 * np.percentile(columns, 80)) & ~(_posts(level) & (shown.sum(axis=0) > 0))):
            rows = _runs(part[:, a:b].mean(axis=1) >= 0.5)
            if not rows:
                continue
            low, top = max(rows, key=lambda run: run[1] - run[0])
            rectangle = Rectangle((x + a) * CELL_M, (x + b) * CELL_M, (y + low) * CELL_M, (y + top) * CELL_M, (picture.name,), picture.outdoor)
            label = picture.label[_box(rectangle)]
            if (WINDOW_M[0] <= rectangle.width <= WINDOW_M[1] and rectangle.head - rectangle.sill >= WINDOW_M[2]
                    and (label != UNSEEN).mean() >= SEEN and _share(label == WINDOW, label != UNSEEN) >= FILLED and _ends(picture, rectangle)):
                result.append(rectangle)
    return _stacked(picture, result)


def _stacked(picture: WallPicture, rectangles: list[Rectangle]) -> list[Rectangle]:
    """Fields one above the other are one window when the picture shows nothing but window between them: a board of a scaffold or
    a lamp hides the rest."""
    result: list[Rectangle] = []
    for rectangle in sorted(rectangles, key=lambda item: item.sill):
        for number, below in enumerate(result):
            if abs(below.left - rectangle.left) <= 0.25 and abs(below.right - rectangle.right) <= 0.25 and rectangle.sill >= below.head - 0.05:
                between = replace(below, left=max(below.left, rectangle.left), right=min(below.right, rectangle.right), sill=min(below.head, rectangle.sill - CELL_M), head=rectangle.sill)
                label = picture.label[_box(between)]
                if _hidden(label):
                    result[number] = replace(below, left=min(below.left, rectangle.left), right=max(below.right, rectangle.right), head=rectangle.head)
                    break
        else:
            result.append(rectangle)
    return result


def _hidden(label: np.ndarray) -> bool:
    """Nothing but window, or what stands in front of it."""
    return not label.size or float(((label != UNSEEN) & (label != WINDOW)).mean()) <= 0.35


def _full_height(picture: WallPicture, place: Rectangle, others: list[Rectangle], shift: float) -> Rectangle:
    """The height other stations show where this one is hidden."""
    def label(sill: float, head: float) -> np.ndarray:
        back = on_plane(replace(place, sill=sill, head=head), picture.eye - (0.0, shift, 0.0), -shift)  # as this picture has it
        return picture.label[_box(back)]

    sill, head = min([place.sill, *(item.sill for item in others)]), max([place.head, *(item.head for item in others)])
    if sill < place.sill and _hidden(label(sill, place.sill)):
        place = replace(place, sill=sill)
    return replace(place, head=head) if head > place.head and _hidden(label(place.head, head)) else place


def _ends(picture: WallPicture, rectangle: Rectangle) -> bool:
    """The picture goes on beside the rectangle: where it ends, or something stands in front, the window has no edge."""
    rows, columns = _box(rectangle)
    count = (picture.label[rows] != UNSEEN).mean(axis=0)
    reach = round(EDGE_M / CELL_M)
    return all(count[max(a, 0):max(b, 0)].max(initial=0.0) >= 0.4 for a, b in ((columns.start - reach, columns.start), (columns.stop, columns.stop + reach)))


def _foreign(picture: WallPicture, rectangle: Rectangle) -> bool:
    label = picture.label[_box(rectangle)]
    return (label != UNSEEN).mean() >= 0.3 and _share((label == MIRROR) | (label == OBJECT), label != UNSEEN) >= FOREIGN


def outline_share(points: np.ndarray, rectangle: Rectangle) -> float:
    """Share of the outline (cells of 5 cm) with ``points`` (along, height) within 6 cm."""
    if not len(points):
        return 0.0
    across = np.arange(rectangle.left, rectangle.right, 0.05)
    up = np.arange(rectangle.sill, rectangle.head, 0.05)
    line = np.vstack([np.column_stack((across, np.full(len(across), height))) for height in (rectangle.sill, rectangle.head)]
                     + [np.column_stack((np.full(len(up), side), up)) for side in (rectangle.left, rectangle.right)])
    return float(np.mean(cKDTree(points).query(line, distance_upper_bound=0.06)[0] < np.inf))


def on_plane(rectangle: Rectangle, eye: np.ndarray, shift: float) -> Rectangle:
    """The rectangle a station shows on the wall plane, on the parallel plane ``shift`` metres further along the wall normal."""
    scale = (eye[1] - shift) / eye[1]
    left, right = (eye[0] + (value - eye[0]) * scale for value in (rectangle.left, rectangle.right))
    sill, head = (eye[2] + (value - eye[2]) * scale for value in (rectangle.sill, rectangle.head))
    return replace(rectangle, left=left, right=right, sill=max(sill, 0.0), head=head)


def _agreeing(shown: list[tuple[WallPicture, Rectangle]], picture: WallPicture, rectangle: Rectangle, shift: float) -> tuple[list[tuple[WallPicture, Rectangle]], float]:
    """The rectangles of all stations that lie at the place of this one when the window stands ``shift`` beside the wall plane, and
    how far their edges are apart."""
    place, same, error = on_plane(rectangle, picture.eye, shift), [], 0.0
    for other, item in shown:
        moved = on_plane(item, other.eye, shift)
        apart = max(abs(moved.left - place.left), abs(moved.right - place.right))
        if other is not picture and apart <= EDGE_M and min(moved.head, place.head) - max(moved.sill, place.sill) >= 0.5 * (place.head - place.sill):
            same.append((other, moved))
            error += apart
    return [(picture, place), *same], error / max(len(same), 1)


def find_windows(pictures: list[WallPicture], frame_points: np.ndarray) -> list[Rectangle]:
    """Windows in one wall that two stations show from different directions at the same place, or one station and the points of the
    frame (``frame_points``: along, height).  The glass may stand anywhere in the depth of the wall, in one plane for all stations."""
    shown = [(picture, rectangle) for picture in pictures for rectangle in window_rectangles(picture)]
    shown.sort(key=lambda item: -item[0].weight((item[1].left + item[1].right) / 2))  # the sharpest picture first
    result: list[Rectangle] = []
    for picture, rectangle in shown:
        best = None
        for shift in PLANES_M:
            same, error = _agreeing(shown, picture, rectangle, shift)
            place = same[0][1]
            angles = [math.degrees(math.atan((other.eye[0] - (place.left + place.right) / 2) / (other.eye[1] - shift))) for other, _ in same]
            proved = max(angles) - min(angles) >= APART_DEG or len({other.eye[1] > 0 for other, _ in same}) == 2
            framed = outline_share(frame_points, place)
            rank = (proved, len(same) if proved else 0, -error if proved else framed, -abs(shift))
            if best is None or rank > best[0]:
                best = rank, place, same, framed, shift
        (proved, *_), place, same, framed, shift = best
        if not proved and framed < FRAMED or any(place.left < other.right - 0.10 and place.right > other.left + 0.10 for other in result):
            continue
        parts = [on_plane(item, other.eye, shift) for other, item in shown]
        if any(max(part.left - place.left, place.right - part.right) >= 0.45 * place.width and part.left > place.left - EDGE_M and part.right < place.right + EDGE_M for part in parts):
            continue  # another picture shows a post in it: two windows that melted together far away
        if any(_foreign(other, place) for other in pictures) or _denied(pictures, place) >= len(same):
            continue
        views = [item for _, item in same]
        place = replace(place, **{name: float(np.median([getattr(item, name) for item in views])) for name in ("left", "right", "sill", "head")})
        place = _full_height(picture, place, views, shift)
        top = picture.label.shape[0] * CELL_M
        if place.head >= top - 0.06 and place.sill > top / 2:
            continue  # the lower end of a window of the next storey
        result.append(replace(place, head=min(place.head, top), stations=tuple(other.name for other, _ in same), outdoor=any(other.outdoor for other, _ in same), framed=framed))
    return result


def _denied(pictures: list[WallPicture], rectangle: Rectangle) -> int:
    """Stations that see the place and show no window there."""
    labels = [picture.label[_box(rectangle)] for picture in pictures]
    return sum((label != UNSEEN).mean() >= SEEN and _share(label == WINDOW, label != UNSEEN) < 0.2 for label in labels)


def framed_holes(points: np.ndarray, length: float) -> list[Rectangle]:
    """Doorways in one layer of points (along, height): empty from the floor to the head, jambs on both sides, a lintel above."""
    top = round((DOOR_HEAD_M[1] + 0.30) / HOLE_CELL_M)
    wide = round((length + 1.0) / HOLE_CELL_M)
    cells = np.floor(np.column_stack((points[:, 1], points[:, 0] + 0.5)) / HOLE_CELL_M).astype(np.int64)
    cells = cells[((cells >= 0) & (cells < (top, wide))).all(axis=1)]
    solid = np.zeros((top, wide), dtype=bool)
    solid[cells[:, 0], cells[:, 1]] = True
    first, door = round(0.10 / HOLE_CELL_M), round(DOOR_HEAD_M[0] / HOLE_CELL_M)
    body = solid[first:door]
    result = []
    for a, b in _runs(body.mean(axis=0) <= 0.10):
        width = (b - a) * HOLE_CELL_M
        if a < 2 or b > wide - 2 or not DOOR_WIDTH_M[0] <= width <= DOOR_WIDTH_M[1]:
            continue
        if min(body[:, a - 2:a].any(axis=1).mean(), body[:, b:b + 2].any(axis=1).mean()) < 0.70:
            continue  # no jamb
        across = solid[door:, a:b].mean(axis=1)
        thick = np.minimum(across[:-1], across[1:])  # a strip glued on a glass door is one row of points, a lintel is higher
        lintel = np.flatnonzero(thick >= 0.70)
        if not len(lintel) or thick[:lintel[0]].max(initial=0.0) > 0.35:
            continue
        head = (door + int(lintel[0])) * HOLE_CELL_M
        if head > DOOR_HEAD_M[1] or solid[first:door + lintel[0], a:b].mean() > 0.10:
            continue
        # exact edges: the points next to the hole
        middle = (points[:, 1] > 0.3) & (points[:, 1] < head - 0.1)
        low, high = a * HOLE_CELL_M - 0.5, b * HOLE_CELL_M - 0.5
        left = points[middle & (points[:, 0] > low - 0.10) & (points[:, 0] <= low + 0.03), 0]
        right = points[middle & (points[:, 0] < high + 0.10) & (points[:, 0] >= high - 0.03), 0]
        over = points[(points[:, 0] > low + 0.1) & (points[:, 0] < high - 0.1) & (points[:, 1] >= head - 0.02) & (points[:, 1] < head + 0.10), 1]
        if len(left) and len(right) and len(over):
            result.append(Rectangle(float(np.percentile(left, 95)), float(np.percentile(right, 5)), 0.0, float(np.percentile(over, 5)), framed=1.0))
    return result


def door_shown(pictures: list[WallPicture], hole: Rectangle, shift: float = 0.0, *, open_wall: bool = True) -> tuple[str, ...]:
    """The stations that show a door in or around the measured ``hole``, () when one shows a mirror or a cupboard there or nothing
    proves a way through the wall: a niche, a cupboard and an open leaf have jambs and a lintel too.

    A view that goes on behind the wall is proof when the frame stands in an ``open_wall`` (:func:`_open_wall`).  Otherwise both
    sides have to show a door in the hole itself.  ``shift``: of the pictures from the middle of the wall."""
    around = Rectangle(hole.left - 0.12, hole.right + 0.12, 0.10, hole.head + 0.10)
    if any(_foreign(picture, hole) for picture in pictures):
        return ()
    showing, passed = [], False
    for picture in pictures:
        label = picture.label[_box(around)]
        seen = label != UNSEEN
        if seen.mean() >= 0.3 and _share(label == DOOR, seen) >= DOOR_SHOWN:
            showing.append(picture)
        inside = picture.label[_box(hole)] != UNSEEN
        passed |= inside.mean() >= 0.3 and _share(picture.passed[_box(hole)], inside) >= 0.5
    if open_wall and passed:
        return tuple(picture.name for picture in showing)
    for side in (True, False):
        views = [picture for picture in pictures if (picture.eye[1] + shift > 0) == side]
        if not views:
            return ()
        labels = np.stack([picture.label[_box(hole)] for picture in views])  # what one station cannot see another one may
        seen = (labels != UNSEEN).any(axis=0)
        if seen.mean() < 0.3 or _share((labels == DOOR).any(axis=0), seen) < DOOR_SHOWN:  # the edge of the next door is less
            return ()
        showing += [picture for picture, label in zip(views, labels) if (label == DOOR).any()]
    return tuple(dict.fromkeys(picture.name for picture in showing))


def _open_wall(layer: np.ndarray, hole: Rectangle, shift: float, thickness: float) -> bool:
    """The frame of ``hole`` stands within the wall, and in the depth of the wall there are no points in the hole."""
    if abs(shift) > thickness / 2 + 0.05:
        return False
    along, across, height = layer.T
    left, right, low, high = hole.left + 0.08, hole.right - 0.08, 0.15, hole.head - 0.10
    points = layer[(np.abs(across) <= thickness / 2 + 0.05) & (along > left) & (along < right) & (height > low) & (height < high)]
    cells = np.floor((points[:, [0, 2]] - (left, low)) / HOLE_CELL_M).astype(np.int64)
    return len(np.unique(cells, axis=0)) < CLOSED * (right - left) * (high - low) / HOLE_CELL_M ** 2


# ---------------------------------------------------------------------------------------------- panoramas

@dataclass(slots=True)
class _View:
    view: Any
    label: np.ndarray
    window: np.ndarray


@dataclass(slots=True)
class Station:
    """One panorama with its stored masks; every part is read when a wall first needs it."""

    panorama: Any
    evidence: Any
    movers: Any
    codes: np.ndarray  # label per class row of the evidence
    carrier: np.ndarray  # class rows of walls and buildings
    centre: np.ndarray  # plan metres above the floor
    outdoor: bool
    views: dict[str, _View | None] = field(default_factory=dict)
    front: np.ndarray | None = None
    cube: Any = None

    def read(self, view: Any) -> _View | None:
        if view.id not in self.views:
            try:
                self.views[view.id] = self._read(view)
            except UNREADABLE as error:
                _LOGGER.warning("photo openings: masks of panorama %d (%s) not used: %s", self.panorama.number, view.id, error)
                self.views[view.id] = None
        return self.views[view.id]

    def _read(self, view: Any) -> _View:
        from samcloud.scan.classify import _person, panorama_views

        scores, _ = self.evidence.load(self.panorama, "native", view)
        if scores.ndim != 3 or len(scores) != len(self.codes):
            raise ValueError("made with other classes")
        best, highest = np.zeros(scores.shape[1:], np.uint8), scores[0].copy()
        for number in range(1, len(scores)):  # argmax, ten times as fast on rows that lie one after the other
            best[scores[number] > highest] = number
            np.maximum(highest, scores[number], out=highest)
        label = np.where(highest >= SCORE * 255, self.codes[best], OTHER).astype(np.uint8)
        window = scores[self.codes == WINDOW].max(axis=0)
        label[(window >= SCORE * 255) & self.carrier[best]] = WINDOW  # a window is part of the building or wall that wins over it
        small = next(item for item in panorama_views(self.panorama, "movers") if item.id == view.id)
        person = _person(self.movers.load(self.panorama, "movers", small)[0]).astype(np.uint8)
        person = cv2.dilate(cv2.resize(person, label.shape[::-1], interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))
        label[person > 0] = UNSEEN
        return _View(view, label, window)

    def depths(self) -> np.ndarray:
        if self.front is None:
            from samcloud.scan.visibility import DepthCube

            front = np.load(self.panorama.depth_path, mmap_mode="r")
            if front.ndim != 3 or front.shape[0] != 6 or front.shape[1] != front.shape[2]:
                raise ValueError("no depth cube")
            self.cube, self.front = DepthCube(front.shape[1]), front.reshape(-1)
            self.cube.levels = []
        return self.front


def wall_picture(station: Station, start: np.ndarray, axis: np.ndarray, length: float, top: float, to_reduced: Any,
                 behind: tuple[float, float] = (IN_WALL_M, IN_WALL_M)) -> WallPicture | None:
    """The part ``length`` x ``top`` of the wall plane from ``start`` (plan metres) as ``station`` shows it; None when it does not.

    ``to_reduced`` maps plan points (metres, height above the floor) to the coordinates of the panoramas.  ``behind``: how far
    behind the plane the wall ends, seen from the side of its normal and from the other side."""
    normal = np.asarray((-axis[1], axis[0]))
    relative = station.centre[:2] - start
    eye = np.asarray((float(relative @ axis), float(relative @ normal), float(station.centre[2])))
    nearest = math.hypot(eye[0] - min(max(eye[0], 0.0), length), eye[1])
    if not station.outdoor and not -OTHER_STOREY_M <= eye[2] <= top + OTHER_STOREY_M:
        return None  # it looks through a floor nobody measured
    if abs(eye[1]) < 0.25 or nearest > min(RANGE_M, station.panorama.max_range or RANGE_M):
        return None
    rows, columns = round(top / CELL_M), round(length / CELL_M)
    u, h = np.meshgrid((np.arange(columns) + 0.5) * CELL_M, (np.arange(rows) + 0.5) * CELL_M)
    flat = np.hypot(np.hypot(u - eye[0], h - eye[2]), eye[1])
    usable = (abs(eye[1]) >= STEEPEST * flat) & (flat <= RANGE_M)  # flat along the wall or steep from below
    label, window, passed = np.zeros((rows, columns), np.uint8), np.zeros((rows, columns), np.float32), np.zeros((rows, columns), bool)
    pick = np.flatnonzero(usable)
    if not len(pick):
        return None
    place = np.column_stack((start + u.ravel()[pick, None] * axis, h.ravel()[pick]))
    xyz = station.panorama.to_image(to_reduced(place)).astype(np.float64)
    front = station.depths()
    index, depth = station.cube.locate(xyz)
    # distance of the measured surface from the wall plane, positive in front of it
    with np.errstate(divide="ignore", invalid="ignore"):
        before = (1.0 - front[index] / depth) * abs(eye[1])
    measured = front[index] > 0
    free = ~measured | (before <= IN_WALL_M)
    passed.ravel()[pick] = measured & (before < -behind[0 if eye[1] > 0 else 1])
    for view in station.panorama.views:
        uv, _, inside = view.project(xyz)
        inside &= free
        if not inside.any():
            continue
        shown = station.read(view)
        if shown is None:
            continue
        size = len(shown.label)
        column, row = np.clip((uv[inside] * size / view.size).astype(np.int64), 0, size - 1).T
        label.ravel()[pick[inside]] = shown.label[row, column]
        window.ravel()[pick[inside]] = shown.window[row, column] / np.float32(255)
    if (label != UNSEEN).mean() < 0.02:
        return None
    return WallPicture(label, window, passed, eye, station.outdoor, f"{station.panorama.number}")


def evidence_folder(project: Path | str) -> Path:
    return Path(project) / "products" / "scan_classes" / "sam"


def photo_fingerprint(project: Path | str) -> str | None:
    """Identity of the stored masks, depths and poses; None for a project without them, whose plans keep their fingerprint."""
    from samcloud.scan_cad.project import SCAN_VIEWS

    folder, views = evidence_folder(project), Path(project).joinpath(*SCAN_VIEWS)
    if not views.is_file() or not (folder / "native").is_dir():
        return None
    digest = hashlib.sha256()
    try:
        digest.update(views.read_bytes())
        for part in (folder / "native", folder / "movers", Path(project) / "products" / "dense" / "scan" / "depth"):
            for path in sorted(part.iterdir()) if part.is_dir() else ():
                stat = path.stat()
                digest.update(f"{part.name}/{path.name}:{stat.st_size}:{stat.st_mtime_ns // 2_000_000_000}\n".encode())
    except OSError:
        return None
    return digest.hexdigest()


def load_stations(project: Path | str, frame: Any, floor_z: float, upm: float) -> tuple[list[Station], Any]:
    """The panoramas with stored masks and the map from plan metres to their coordinates; [] when there are none."""
    from samcloud.classification.custom import load_project_classes
    from samcloud.engine.classify import suppression_queries
    from samcloud.scan.classify import MOVERS, SamEvidence, Vocabulary
    from samcloud.scan.panoramas import ScanWorkspace
    from samcloud.scan_cad.project import reduced_frame, stations as station_entries

    root = Path(project)
    if photo_fingerprint(root) is None:
        return [], None
    workspace = ScanWorkspace(root)
    scenes = sorted({workspace.stations[panorama.station]["scene"] for panorama in workspace.panoramas})
    config = load_project_classes(root)
    vocabularies = {scene: Vocabulary.load(config, scene) for scene in scenes}
    evidence = SamEvidence(root, workspace, vocabularies)
    movers = SamEvidence(root, workspace, dict.fromkeys(scenes, MOVERS))
    codes, carriers = {}, {}
    for scene, vocabulary in vocabularies.items():
        labels = np.full(len(vocabulary.names), OTHER, np.uint8)
        labels[:vocabulary.class_count] = [_label_of(int(code)) for code in vocabulary.codes[1:vocabulary.class_count + 1]]
        labels[np.asarray(vocabulary.mirror, dtype=np.int64) - 1] = MIRROR
        codes[scene] = labels
        carriers[scene] = np.isin(np.arange(len(labels)), np.flatnonzero(np.isin(vocabulary.codes[1:vocabulary.class_count + 1], CARRIER_CODES)))
    local = reduced_frame(root, frame)
    open_air = {item.get("index") for item in station_entries(root) if item.get("scene") == "outdoor"}
    result = []
    for panorama in workspace.panoramas:
        entry = workspace.stations[panorama.station]
        centre = local.to_local(np.asarray([panorama.centre], dtype=float))[0] / upm - (0.0, 0.0, floor_z / upm)
        result.append(Station(panorama, evidence, movers, codes[entry["scene"]], carriers[entry["scene"]], centre, entry["scene"] == "outdoor" or entry.get("index") in open_air))
    return result, lambda place: local.to_original((np.asarray(place) + (0.0, 0.0, floor_z / upm)) * upm)


def _label_of(code: int) -> int:
    from samcloud.scan.rules import DOOR as DOOR_CODE, ELECTRICAL, FURNITURE, WINDOW as WINDOW_CODE

    if code in (DOOR_CODE, WINDOW_CODE):
        return DOOR if code == DOOR_CODE else WINDOW
    return OBJECT if code in (ELECTRICAL, FURNITURE, APPLIANCE, SANITARY) else OTHER


# ---------------------------------------------------------------------------------------------- openings of a storey

class _PointsNear:
    """Points by plan cells of 1 m: a storey has millions of them and a hundred walls."""

    def __init__(self, points: np.ndarray):
        self.low = np.floor(points[:, :2].min(axis=0)) if len(points) else np.zeros(2)
        cell = np.floor(points[:, :2] - self.low).astype(np.int64)
        self.columns = int(cell[:, 1].max(initial=0)) + 1
        key = cell[:, 0] * self.columns + cell[:, 1]
        order = np.argsort(key, kind="stable")
        self.points, self.key = points[order], key[order]

    def around(self, start: np.ndarray, end: np.ndarray, reach: float) -> np.ndarray:
        first = np.maximum(np.floor(np.minimum(start, end) - reach - self.low), 0).astype(np.int64)
        last = np.floor(np.maximum(start, end) + reach - self.low).astype(np.int64)
        rows = np.arange(first[0], last[0] + 1) * self.columns
        low = np.searchsorted(self.key, rows + min(first[1], self.columns - 1), side="left")
        high = np.searchsorted(self.key, rows + min(max(last[1], 0), self.columns - 1), side="right")
        return np.vstack([self.points[a:b] for a, b in zip(low, high)] or [self.points[:0]])


def _free_parts(length: float, taken: list[tuple[float, float]], least: float) -> list[tuple[float, float]]:
    parts, at = [], 0.0
    for a, b in sorted((min(a, length), b) for a, b in taken) + [(length, length)]:
        if a - at >= least:
            parts.append((at, a))
        at = max(at, b)
    return parts


def photo_openings(project: Path | str, frame: Any, floor_z: float, top_m: float, scan: ScanWalls, openings: list[Any], upm: float) -> list[Any]:
    """Doors and windows of the measured walls of a storey that ``openings`` lacks and the panoramas show; never fatal."""
    try:
        stations, to_reduced = load_stations(project, frame, floor_z, upm)
        if not stations:
            return []
        known = _found_before(repr((str(project), photo_fingerprint(project), frame, floor_z, top_m, upm)), scan)
        return _photo_openings(stations, to_reduced, top_m, scan, openings, upm, known)
    except UNREADABLE as error:
        _LOGGER.warning("photo openings: the panoramas could not be read, openings come from the points alone: %s", error)
        return []


_FOUND: dict[str, dict[Any, Any]] = {}  # of the last storey: a plan is made twice, before and after its openings are refined


def _found_before(storey: str, scan: ScanWalls) -> dict[Any, Any]:
    """What was found per wall when this process looked at the same storey, the same points and the same glazing."""
    digest = hashlib.sha256(storey.encode())
    for part in (scan.frames, scan.others, scan.ceiling, scan.floor, scan.unscanned, *(end for wall in scan.walls if wall.evidence.startswith("glazing") for end in _middle_line(scan, wall))):
        digest.update(repr(part.shape).encode())
        digest.update(np.ascontiguousarray(part).tobytes())
    key = digest.hexdigest()
    if key not in _FOUND:
        _FOUND.clear()
        _FOUND[key] = {}
    return _FOUND[key]


def _photo_openings(stations: list[Station], to_reduced: Any, top_m: float, scan: ScanWalls, openings: list[Any], upm: float,
                    known: dict[Any, Any] | None = None) -> list[Any]:
    from samcloud.ortho.vector.indoor import Opening

    result: list[Any] = []
    known = {} if known is None else known
    rooms = cKDTree(np.vstack((scan.ceiling[:, :2], scan.unscanned))) if len(scan.ceiling) else None
    floor = cKDTree(scan.floor) if len(scan.floor) else None
    points = _PointsNear(np.vstack((scan.frames, scan.others)) if len(scan.others) else scan.frames)
    order = sorted(scan.walls, key=lambda wall: wall.start - wall.end)
    panes = [_middle_line(scan, wall) for wall in scan.walls if wall.evidence.startswith("glazing")]
    for wall in order:
        face = scan.faces[wall.face]
        start, length = face.start + face.direction * wall.start - face.facing * wall.thickness / 2, wall.end - wall.start
        axis = face.direction
        normal = np.asarray((-axis[1], axis[0]))
        if length < WINDOW_M[0]:
            continue
        taken = []
        for other in [*openings, *result]:
            turn = abs(math.cos(other.axis_angle) * axis[0] + math.sin(other.axis_angle) * axis[1])
            relative = np.asarray(other.center, dtype=float) / upm - start
            half = float(other.width) / upm / 2
            if turn > 0.9 and abs(float(relative @ normal)) <= 0.60:
                taken.append((float(relative @ axis) - half, float(relative @ axis) + half))
        key = (*start.tolist(), *axis.tolist(), length, wall.thickness, wall.exterior, wall.evidence, tuple(sorted(taken)))
        if key not in known:
            solid = points.around(start, start + axis * length, 0.6)
            relative = solid[:, :2] - start
            along, across = relative @ axis, relative @ normal
            near = (np.abs(across) <= max(0.40, wall.thickness / 2 + 0.05)) & (along > -0.5) & (along < length + 0.5)
            layer = np.column_stack((along[near], across[near], solid[near, 2]))
            known[key] = _openings_of_wall(stations, to_reduced, top_m, start, axis, length, taken, layer, wall, rooms, floor, panes)
        for kind, rectangle in known[key]:
            centre = start + axis * (rectangle.left + rectangle.right) / 2
            _LOGGER.info("photo openings: %s at (%.2f, %.2f), %.2f m wide, %.2f-%.2f m, panoramas %s, frame %.0f %%", kind, *centre,
                         rectangle.width, rectangle.sill, rectangle.head, ", ".join(rectangle.stations), 100 * rectangle.framed)
            result.append(Opening(kind, (float(centre[0] * upm), float(centre[1] * upm)), rectangle.width * upm, math.atan2(axis[1], axis[0]) % math.pi,
                                  wall.thickness * upm, evidence=PHOTO_DOOR if kind == "DOOR" else PHOTO_WINDOW, class_evidence=rectangle.framed,
                                  sill_m=rectangle.sill, head_m=rectangle.head, height_source="points" if kind == "DOOR" else "photo"))
    return result


def _openings_of_wall(stations, to_reduced, top_m, start, axis, length, taken, layer, wall, rooms, floor, panes) -> list[tuple[str, Rectangle]]:
    normal = np.asarray((-axis[1], axis[0]))

    def pictures(a: float, b: float, shift: float) -> list[WallPicture]:
        behind = tuple(max(wall.thickness / 2 + 0.10 + side * shift, IN_WALL_M) for side in (1, -1))
        found = []
        for station in stations:
            try:
                picture = wall_picture(station, start + axis * a + normal * shift, axis, b - a, top_m, to_reduced, behind)
            except UNREADABLE as error:
                _LOGGER.warning("photo openings: panorama %s not used: %s", station.panorama.number, error)
                picture = None
            if picture is not None:
                found.append(picture)
        return found

    def moved(rectangle: Rectangle, by: float) -> Rectangle:
        return replace(rectangle, left=rectangle.left + by, right=rectangle.right + by)

    def free(rectangle: Rectangle) -> bool:
        return not any(rectangle.left < b - 0.10 and rectangle.right > a + 0.10 for a, b in [*taken, *((r.left, r.right) for _, r in found)])

    def in_room(u: float, side: float) -> bool:
        return rooms is not None and rooms.query(start + axis * u + normal * side)[0] <= 0.40

    found: list[tuple[str, Rectangle]] = []
    holes = {}
    for shift in np.arange(-0.30, 0.301, 0.05):  # the plane of the frame may stand beside the face the wall was read from
        for hole in framed_holes(layer[np.abs(layer[:, 1] - shift) <= 0.06][:, [0, 2]], length):
            holes.setdefault(round((hole.left + hole.right) / 0.4), []).append((abs(shift), shift, hole))
    for group in holes.values():
        for _, shift, hole in sorted(group, key=lambda item: item[:2]):
            middle = (hole.left + hole.right) / 2
            if not (0.0 <= middle <= length and free(hole)):
                continue
            sides = [floor is not None and floor.query(start + axis * middle + normal * side)[0] <= 0.15 for side in (-0.60, 0.60)]
            if not any(sides):
                continue
            a = hole.left - 0.30
            if shown := door_shown(pictures(a, hole.right + 0.30, shift), moved(hole, -a), shift, open_wall=_open_wall(layer, hole, shift, wall.thickness)):
                found.append(("DOOR", Rectangle(hole.left, hole.right, 0.0, hole.head, shown, framed=1.0)))
                break
    if not (wall.exterior or wall.evidence.startswith("glazing")):
        return found
    glazed = wall.evidence.startswith("glazing")
    for a, b in _free_parts(length, taken, WINDOW_M[0]):
        a, b = a - 0.30, b + 0.30  # the posts at both ends
        parts = max(1, math.ceil((b - a) / 12.0))
        for part in range(parts):
            low = a + (b - a) * part / parts
            high = min(low + (b - a) / parts + (3.0 if parts > 1 else 0.0), b)
            points = layer[(np.abs(layer[:, 1]) <= IN_WALL_M)]
            for rectangle in find_windows(pictures(low, high, 0.0), points[:, [0, 2]] - (low, 0.0)):
                rectangle = moved(rectangle, low)
                middle = (rectangle.left + rectangle.right) / 2
                inside = [in_room(middle, side) for side in (-0.90, 0.90)]
                if rectangle.left < -0.15 or rectangle.right > length + 0.15 or not free(rectangle) or all(inside) or not (any(inside) or rectangle.outdoor):
                    continue
                if not glazed and _beside_glazing(start + axis * middle, normal, panes):
                    continue
                if not (glazed or rectangle.outdoor) and not _set_back(layer, rectangle, 1.0 if inside[1] else -1.0, wall.thickness):
                    continue
                found.append(("WINDOW", rectangle))
    return found


def _middle_line(scan: ScanWalls, wall: Any) -> tuple[np.ndarray, np.ndarray]:
    face = scan.faces[wall.face]
    start = face.start + face.direction * wall.start - face.facing * wall.thickness / 2
    return start, start + face.direction * (wall.end - wall.start)


def _beside_glazing(place: np.ndarray, normal: np.ndarray, panes: list[tuple[np.ndarray, np.ndarray]]) -> bool:
    """A measured glazing runs in front of or behind the wall at ``place``: a window seen there is one of its fields."""
    for a, b in panes:
        side_a, side_b = (float((end - place) @ (-normal[1], normal[0])) for end in (a, b))
        if side_a * side_b < 0 and abs(float((a + (b - a) * side_a / (side_a - side_b) - place) @ normal)) <= GLAZING_M:
            return True
    return False


def _set_back(layer: np.ndarray, rectangle: Rectangle, room: float, thickness: float) -> bool:
    """The rim of the rectangle lies behind the wall face of the room (on side ``room`` of the wall)."""
    along, across, height = layer.T
    inside = (along > rectangle.left + 0.02) & (along < rectangle.right - 0.02) & (height > rectangle.sill + 0.02) & (height < rectangle.head - 0.02)
    core = (along > rectangle.left + 0.12) & (along < rectangle.right - 0.12) & (height > rectangle.sill + 0.12) & (height < rectangle.head - 0.12)
    rim = across[inside & ~core]
    return len(rim) >= 10 and thickness / 2 - float(np.median(rim)) * room >= SETBACK_M


def photo_report(openings: list[Any], upm: float) -> list[dict[str, Any]]:
    """The openings only the pictures gave, for the source record of the plan."""
    return [{"kind": opening.kind, "center": [round(float(value) / upm, 3) for value in opening.center], "width_m": round(float(opening.width) / upm, 3),
             "sill_m": round(float(opening.sill_m), 3), "head_m": round(float(opening.head_m), 3)}
            for opening in openings if opening.evidence in (PHOTO_DOOR, PHOTO_WINDOW)]


def fingerprint_key(project: Path | str) -> str | None:
    """:func:`photo_fingerprint` for the plan of a scan project, None for every other project."""
    from samcloud.scan_cad.project import is_scan_project

    return photo_fingerprint(project) if is_scan_project(project) else None


__all__ = ["PHOTO_DOOR", "PHOTO_WINDOW", "find_windows", "fingerprint_key", "photo_openings", "photo_report"]
