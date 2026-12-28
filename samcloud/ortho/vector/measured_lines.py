# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wall lines read off the foot and the lintel of the walls.

The wall faces are fitted to the wall points between about 0.75 m and the ceiling.  Where a washbasin, a cupboard or a glazed
front hides that part, no face is found, and the outline of the ceiling, traced on the raster along the main directions of the
building, used to stand in for it: a slanted wall became a box.  The same wall is often plain to see at its foot (skirting) or, over
a row of doors, as a lintel.  This pass fits lines of any direction to these two bands.

* A line at the foot is a wall when nothing was scanned behind it, over most of its length: the front of a bed or a sofa has
  points behind it.
* A line under the ceiling is a wall when its other side runs parallel (the two sides of a lintel).
* A line an existing face explains is left alone.  Short faces across a longer line (its stair steps on the raster) give way.
* The direction comes from the points.  It is set to a direction the building already has only when that moves the line by less
  than its own noise, so a noisy wall of a rectangular room stays rectangular."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
from typing import Any

import cv2
import numpy as np
from shapely.geometry import LineString
from shapely.ops import nearest_points

from .raster_grid import RasterGrid
from .wall_lines import WallFace, _close_corners

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MeasuredLineSettings:
    enabled: bool = True
    cell_m: float = 0.02
    foot_band_m: tuple[float, float] = (0.10, 0.60)
    lintel_band: tuple[float, float] = (0.80, 0.97)  # shares of the storey height
    min_length_m: float = 0.80
    min_lintel_m: float = 1.20
    half_width_m: float = 0.045  # points this close to a line belong to it
    max_rms_m: float = 0.030
    min_support: float = 0.65  # share of the 10 cm steps with points
    min_foot_support: float = 0.85  # ... of a line at the foot, where furniture stands too
    min_axis_offset_deg: float = 5.0  # at the foot: walls along the main directions are found by their faces
    max_gap_m: float = 0.35
    behind_m: tuple[float, float] = (0.25, 0.50)
    max_seen_behind: float = 0.20
    min_seen_before: float = 0.50
    explained_deg: float = 4.0
    explained_m: float = 0.35
    diagonal_deg: float = 15.0
    diagonal_reach_m: float = 0.50  # a sill or a reveal lies this deep behind the wall it belongs to
    snap_deg: float = 3.0
    snap_shift_m: float = 0.025
    hanging_band_m: tuple[float, float] = (0.90, 1.90)
    max_below_lintel: float = 0.50  # share of the length with a wall below it: then it is no lintel, the faces show that wall
    lintel_thickness_m: tuple[float, float] = (0.08, 0.50)
    join_reach_m: float = 0.45
    end_reach_m: float = 0.25
    max_edge_on_m: float = 0.60
    edge_m: tuple[float, float] = (0.05, 0.12)  # beside the side of a lintel: nothing outside, its underside inside
    max_outside: float = 0.35
    min_inside: float = 0.45


@dataclass
class _Line:
    start: np.ndarray
    end: np.ndarray
    points: np.ndarray
    rms: float
    facing: np.ndarray | None = None

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def axis(self) -> np.ndarray:
        return (self.end - self.start) / max(self.length, 1e-12)


def _band(bits: np.ndarray, bins: int, height: float, low: float, high: float) -> np.ndarray:
    """Cells with a point between the two heights."""
    first, last = int(math.floor(low / height * bins)), int(math.ceil(high / height * bins)) - 1
    mask = sum(1 << index for index in range(max(first, 0), min(last, bins - 1) + 1))
    return (bits & np.asarray(mask, dtype=bits.dtype)) != 0


def _centres(mask: np.ndarray, grid: RasterGrid) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    return np.column_stack((grid.min_x + (cols + 0.5) * grid.pixel_size, grid.max_y - (rows + 0.5) * grid.pixel_size))


def _at(mask: np.ndarray, grid: RasterGrid, points: np.ndarray) -> np.ndarray:
    cols = np.floor((points[:, 0] - grid.min_x) / grid.pixel_size).astype(np.int64)
    rows = np.floor((grid.max_y - points[:, 1]) / grid.pixel_size).astype(np.int64)
    inside = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])
    result = np.zeros(len(points), dtype=bool)
    result[inside] = mask[rows[inside], cols[inside]]
    return result


def _tls(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    centre = points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((points - centre).T))
    return centre, vectors[:, 1], math.sqrt(max(float(values[0]), 0.0))


def _runs(along: np.ndarray, step: float, gap: float) -> list[tuple[float, float, float]]:
    """(start, end, supported share) of the stretches without a gap longer than ``gap``."""
    if not len(along):
        return []
    filled = np.unique(np.floor(along / step).astype(np.int64))
    breaks = np.flatnonzero(np.diff(filled) * step > gap + step)
    found = []
    for part in np.split(filled, breaks + 1):
        inside = along[(along >= part[0] * step) & (along < (part[-1] + 1) * step)]
        found.append((float(inside.min()), float(inside.max()), len(part) / float(part[-1] - part[0] + 1)))
    return found


def _fit(points: np.ndarray, start: np.ndarray, end: np.ndarray, upm: float, settings: MeasuredLineSettings) -> _Line | None:
    """The line of the points around a first guess, over its longest supported stretch."""
    half = settings.half_width_m * upm
    centre, axis = (start + end) / 2.0, (end - start) / max(float(np.linalg.norm(end - start)), 1e-12)
    low, high = -float(np.linalg.norm(end - start)) / 2.0, float(np.linalg.norm(end - start)) / 2.0
    support, rms = np.empty((0, 2)), 0.0
    for turn in range(4):
        relative = points - centre
        along, across = relative @ axis, relative @ np.asarray((-axis[1], axis[0]))
        near = np.abs(across) <= half * (1.5 if turn == 0 else 1.0)
        runs = [run for run in _runs(along[near], 0.10 * upm, settings.max_gap_m * upm) if run[1] > low and run[0] < high]
        if not runs:
            return None
        low, high, share = max(runs, key=lambda run: min(run[1], high) - max(run[0], low))
        near &= (along >= low) & (along <= high)
        if near.sum() < 20 or share < settings.min_support:
            return None
        support = points[near]
        middle, direction, rms = _tls(support)
        direction = direction if direction @ axis >= 0 else -direction
        centre, axis = middle, direction
        low, high = float(((support - centre) @ axis).min()), float(((support - centre) @ axis).max())
    return _Line(centre + axis * low, centre + axis * high, support, rms)


def _lines(points: np.ndarray, upm: float, minimum: float, settings: MeasuredLineSettings) -> list[_Line]:
    """Greedy: the longest line first, its points are used up."""
    found: list[_Line] = []
    cell = settings.cell_m * upm
    if len(points) < 20:
        return found
    origin = points.min(axis=0) - cell
    rest = np.unique(np.floor((points - origin) / cell).astype(np.int64), axis=0)
    shape = rest.max(axis=0) + 2
    if int(shape[0]) * int(shape[1]) > 40_000_000:
        return found
    pixels = lambda metres: max(1, int(round(metres * upm / cell)))  # noqa: E731
    points = origin + (rest + 0.5) * cell
    tried: set[tuple[int, ...]] = set()
    for _round in range(60):
        image = np.zeros((int(shape[1]), int(shape[0])), dtype=np.uint8)
        cells = np.floor((points - origin) / cell).astype(np.int64)
        image[cells[:, 1], cells[:, 0]] = 255
        segments = cv2.HoughLinesP(image, 1, math.radians(1.0), pixels(0.30), minLineLength=pixels(0.6 * minimum / upm), maxLineGap=pixels(settings.max_gap_m))
        best = None
        for segment in sorted((tuple(int(value) for value in row) for row in (segments[:, 0] if segments is not None else ())),
                              key=lambda row: -math.dist(row[:2], row[2:]))[:12]:
            if segment in tried:
                continue
            tried.add(segment)
            line = _fit(points, origin + (np.asarray(segment[:2]) + 0.5) * cell, origin + (np.asarray(segment[2:]) + 0.5) * cell, upm, settings)
            if line is not None and line.length >= minimum and line.rms <= settings.max_rms_m * upm and (best is None or line.length > best.length):
                best = line
        if best is None:
            break
        found.append(best)
        relative = points - best.start
        across = relative @ np.asarray((-best.axis[1], best.axis[0]))
        along = relative @ best.axis
        points = points[(np.abs(across) > 1.4 * settings.half_width_m * upm) | (along < 0) | (along > best.length)]
        if len(points) < 20:
            break
    return found


def _samples(line: _Line, low: float, high: float, step: float) -> np.ndarray:
    """Points beside the line, offsets along its left normal."""
    normal = np.asarray((-line.axis[1], line.axis[0]))
    along = np.arange(step / 2.0, line.length, step)
    across = np.linspace(low, high, max(2, int(round(abs(high - low) / step)) + 1))
    return (line.start + along[:, None, None] * line.axis + across[None, :, None] * normal).reshape(-1, 2)


def _outer_side(line: _Line, seen: np.ndarray, grid: RasterGrid, upm: float, settings: MeasuredLineSettings) -> int:
    """+1 / -1: the side (left / right) nothing was scanned on while the other one was; 0 when there is none."""
    low, high = (value * upm for value in settings.behind_m)
    left, right = (float(_at(seen, grid, _samples(line, sign * low, sign * high, 0.05 * upm)).mean()) for sign in (1, -1))
    for sign, behind, before in ((1, left, right), (-1, right, left)):
        if behind <= settings.max_seen_behind and before >= settings.min_seen_before:
            return sign
    return 0


def _angle(first: np.ndarray, second: np.ndarray) -> float:
    return math.degrees(math.asin(min(1.0, abs(float(first[0] * second[1] - first[1] * second[0])))))


def _ends(face: WallFace) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(face.line.coords[0], dtype=float), np.asarray(face.line.coords[-1], dtype=float)


def _relation(line: _Line, face: WallFace) -> tuple[float, float, float]:
    """(angle in degrees, largest distance of the shared stretch to the line, shared length) of a face beside a line."""
    a, b = _ends(face)
    axis = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
    normal = np.asarray((-line.axis[1], line.axis[0]))
    s0, s1 = sorted((float((a - line.start) @ line.axis), float((b - line.start) @ line.axis)))
    shared = min(s1, line.length) - max(s0, 0.0)
    distance = max(abs(float((point - line.start) @ normal)) for point in (a, b, (a + b) / 2.0))
    return _angle(line.axis, axis), distance, shared


def _set_direction(line: _Line, directions: list[np.ndarray], upm: float, settings: MeasuredLineSettings) -> tuple[_Line, bool]:
    """The line turned to a direction the building has when its points cannot tell the difference."""
    for axis in directions:
        angle = _angle(line.axis, axis)
        if angle <= settings.snap_deg and 0.5 * line.length * math.sin(math.radians(angle)) <= settings.snap_shift_m * upm:
            axis = axis if axis @ line.axis >= 0 else -axis
            centre = line.points.mean(axis=0) if len(line.points) else (line.start + line.end) / 2.0
            along = [float((point - centre) @ axis) for point in (line.start, line.end)]
            return replace(line, start=centre + axis * along[0], end=centre + axis * along[1]), True
    return line, False


def _continue(line: _Line, points: np.ndarray, seen: np.ndarray, grid: RasterGrid, side: int, upm: float, settings: MeasuredLineSettings) -> _Line:
    """The wall goes on behind furniture: the same line over points of any class, as long as nothing was scanned behind it."""
    relative = points - line.start
    along, across = relative @ line.axis, relative @ np.asarray((-line.axis[1], line.axis[0]))
    near = np.abs(across) <= 1.5 * settings.half_width_m * upm
    for low, high, share in _runs(along[near], 0.10 * upm, 0.20 * upm):
        if share < settings.min_support or high <= line.length + 0.1 * upm and low >= -0.1 * upm or low > 0.5 * line.length or high < 0.5 * line.length:
            continue
        for first, last in ((low, 0.0), (line.length, high)):
            if last - first < 0.1 * upm:
                continue
            piece = _Line(line.start + line.axis * first, line.start + line.axis * last, np.empty((0, 2)), 0.0)
            if _outer_side(piece, seen, grid, upm, settings) == side:
                line = replace(line, start=piece.start) if first < 0 else replace(line, end=piece.end)
                if first < 0:
                    along = along - first
                    high -= first
    return line


def add_measured_lines(faces: list[WallFace], wall_bits: np.ndarray | None, all_bits: np.ndarray | None, bins: int, storey_height: float,
                       grid: RasterGrid, upm: float, settings: MeasuredLineSettings = MeasuredLineSettings(), theta: float = 0.0, floor: np.ndarray | None = None) -> tuple[list[WallFace], list[dict[str, Any]]]:
    """``faces`` with the walls that only show at their foot or as a lintel; and what was changed.

    The list is returned as it is when nothing is found."""
    if not settings.enabled or wall_bits is None or all_bits is None:
        return faces, []
    low, high = (value * upm for value in settings.foot_band_m)
    foot = _lines(_centres(_band(wall_bits, bins, storey_height, low, high), grid), upm, settings.min_length_m * upm, settings)
    seen = _band(all_bits, bins, storey_height, low, 0.8 * storey_height)
    seen = cv2.dilate(seen.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if floor is not None:  # an empty room shows its floor alone
        seen |= np.asarray(floor, dtype=bool)
    straight = [face for face in faces if face.kind == "line" and face.line is not None and face.line.length > 1e-9]
    chosen: list[tuple[_Line, str]] = []
    any_foot = _centres(_band(all_bits, bins, storey_height, low, high), grid)
    for line in sorted(foot, key=lambda item: -item.length):
        side = _outer_side(line, seen, grid, upm, settings)
        if _off_axes(line, theta) < settings.min_axis_offset_deg or _support(line, upm) < settings.min_foot_support or _crosses_noise(line, straight, upm, settings):
            continue
        if side and not _is_known(line, [*straight, *(_as_face(other) for other, _band_name in chosen)], upm, settings):
            line = _continue(line, any_foot, seen, grid, side, upm, settings)
            if not _between_walls(line, straight, upm, settings):
                continue  # a door leaf or a front has a free end
            normal = np.asarray((-line.axis[1], line.axis[0]))
            chosen.append((replace(line, facing=-side * normal), "foot"))
    top = _lines(_centres(_band(wall_bits, bins, storey_height, settings.lintel_band[0] * storey_height, settings.lintel_band[1] * storey_height), grid),
                 upm, settings.min_lintel_m * upm, settings)
    lintel = _band(wall_bits, bins, storey_height, settings.lintel_band[0] * storey_height, settings.lintel_band[1] * storey_height)
    lintel = cv2.dilate(lintel.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    below = _centres(_band(wall_bits, bins, storey_height, *(value * upm for value in settings.hanging_band_m)), grid)
    top = [line for line in top if _is_edge(line, lintel, grid, upm, settings) and _share_below(line, below, upm) <= settings.max_below_lintel]
    for index, line in enumerate(top):
        partner = next((other for at, other in enumerate(top) if at != index and _sides_of_one_wall(line, other, upm, settings)), None)
        if (partner is not None and not _is_known(line, straight, upm, settings) and not _is_known(partner, straight, upm, settings)
                and _between_walls(line, straight, upm, settings)):
            normal = np.asarray((-line.axis[1], line.axis[0]))
            away = 1.0 if (line.start - partner.start) @ normal > 0 else -1.0
            chosen.append((replace(line, facing=away * normal), "lintel"))
            apart = float(((partner.start + partner.end) / 2.0 - line.start) @ normal)
            chosen.append((replace(line, start=line.start + apart * normal, end=line.end + apart * normal, points=partner.points,
                                   rms=partner.rms, facing=-away * normal), "lintel"))
            straight = [*straight, *(_as_face(side) for side, _seen_at in chosen[-2:])]
    if not chosen:
        return faces, []
    straight = [face for face in straight if any(face is item for item in faces)]
    return _put_in(faces, straight, chosen, grid, upm, settings)


def _is_edge(line: _Line, lintel: np.ndarray, grid: RasterGrid, upm: float, settings: MeasuredLineSettings) -> bool:
    """The line runs along the border of the lintel, not across its underside."""
    low, high = (value * upm for value in settings.edge_m)
    left, right = (float(_at(lintel, grid, _samples(line, sign * low, sign * high, 0.02 * upm)).mean()) for sign in (1, -1))
    return min(left, right) <= settings.max_outside and max(left, right) >= settings.min_inside


def _share_below(line: _Line, points: np.ndarray, upm: float) -> float:
    relative = points - line.start
    along, across = relative @ line.axis, np.abs(relative @ np.asarray((-line.axis[1], line.axis[0])))
    step = 0.10 * upm
    stations, counts = np.unique(np.floor(along[(across <= 0.15 * upm) & (along > 0.0) & (along < line.length)] / step), return_counts=True)
    return float((counts >= 3).sum()) / max(1.0, math.ceil(line.length / step))


def _stop_at_faces(line: WallFace, faces: list[WallFace], reach: float) -> None:
    """The line ends at the first wall it meets near its end, not at the next one behind it."""
    for _end in range(2):
        a, b = _ends(line)
        axis = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
        stops = [0.0]
        first = float(((np.asarray(line.points, dtype=float).reshape(-1, 2) - a) @ axis).min()) if len(line.points) else 0.0
        limit = max(first, 0.0) + reach  # its own points may run on through the thickness of that wall
        for face in faces:
            if _angle(axis, (_ends(face)[1] - _ends(face)[0]) / face.length) < 15.0 or face.line.distance(line.line) > 0.02:
                continue
            along = float((np.asarray(nearest_points(line.line, face.line)[0].coords[0]) - a) @ axis)
            if 0.0 < along <= limit:
                stops.append(along)
        line.line = LineString([b, a + axis * max(stops)])


def _between_walls(line: _Line, faces: list[WallFace], upm: float, settings: MeasuredLineSettings) -> bool:
    """Both ends reach a measured face: the line closes a gap between walls or goes on where one ends."""
    ends = [LineString([line.start - line.axis * 1e-6, line.start]), LineString([line.end, line.end + line.axis * 1e-6])]
    return all(any(face.line.distance(end) <= settings.join_reach_m * upm for face in faces) for end in ends)


def _off_axes(line: _Line, theta: float) -> float:
    angle = (math.degrees(math.atan2(float(line.axis[1]), float(line.axis[0])) - theta)) % 90.0
    return min(angle, 90.0 - angle)


def _support(line: _Line, upm: float) -> float:
    step = 0.10 * upm
    return len(np.unique(np.floor((line.points - line.start) @ line.axis / step))) / max(1.0, math.ceil(line.length / step))


def _crosses_noise(line: _Line, faces: list[WallFace], upm: float, settings: MeasuredLineSettings) -> bool:
    """A wall measured above it runs at a small angle to the line: the line is drawn through clutter at the foot of that wall."""
    shared = 0.0
    for face in faces:
        angle, distance, common = _relation(line, face)
        distance = min(distance, max(face.line.distance(LineString([point, point + 1e-9])) for point in (line.start, line.end)))
        if settings.explained_deg < angle <= settings.diagonal_deg and face.length >= 0.8 * upm and distance <= settings.diagonal_reach_m * upm:
            shared += max(common, 0.0)
    return shared >= 0.3 * line.length


def _as_face(line: _Line) -> WallFace:
    return WallFace("line", line.points, LineString([line.start, line.end]), rms=line.rms, facing=None if line.facing is None else tuple(float(value) for value in line.facing))


def _sides_of_one_wall(line: _Line, other: _Line, upm: float, settings: MeasuredLineSettings) -> bool:
    if _angle(line.axis, other.axis) > 3.0:
        return False
    along = sorted(float((point - line.start) @ line.axis) for point in (other.start, other.end))
    apart = abs(float(((other.start + other.end) / 2.0 - line.start) @ np.asarray((-line.axis[1], line.axis[0]))))
    low, high = (value * upm for value in settings.lintel_thickness_m)
    return low <= apart <= high and min(along[1], line.length) - max(along[0], 0.0) >= 0.6 * max(line.length, other.length)


def _is_known(line: _Line, faces: list[WallFace], upm: float, settings: MeasuredLineSettings) -> bool:
    """Faces of the same direction beside the line cover it already, or it is a short diagonal through the noise of a longer one."""
    covered = 0.0
    for face in faces:
        angle, distance, shared = _relation(line, face)
        if angle <= settings.diagonal_deg and face.line.length > line.length and shared >= 0.7 * line.length:
            a, b = _ends(face)
            normal = np.asarray((a[1] - b[1], b[0] - a[0])) / float(np.linalg.norm(b - a))
            if max(abs(float((point - a) @ normal)) for point in (line.start, line.end)) <= settings.explained_m * upm:
                return True
        if angle <= settings.explained_deg and distance <= settings.explained_m * upm and shared > 0.0:
            covered += shared
    return covered >= 0.5 * line.length


def _put_in(faces: list[WallFace], straight: list[WallFace], chosen: list[tuple[_Line, str]], grid: RasterGrid, upm: float,
            settings: MeasuredLineSettings) -> tuple[list[WallFace], list[dict[str, Any]]]:
    gone: set[int] = set()
    fresh: list[WallFace] = []
    report: list[dict[str, Any]] = []
    known = sorted(straight, key=lambda face: -face.length)
    for line, band in sorted(chosen, key=lambda item: -item[0].length):
        steps = []
        for face in straight:
            if id(face) in gone:
                continue
            angle, distance, shared = _relation(line, face)
            close = face.line.buffer(1e-9).distance(LineString([line.start, line.end])) <= 0.3 * upm
            reach = (0.35 if face.length < 0.6 * upm else 0.25 if band == "lintel" else 0.15) * upm
            if angle > settings.explained_deg and angle < 45.0 and face.length < 0.8 * line.length and shared >= 0.6 * face.length and distance <= reach:
                steps.append(face)  # a stair step across the line
            elif angle <= 1.5 * settings.explained_deg and close and distance <= 0.12 * upm and len(face.points) >= 10 and band == "foot":
                joined = _joined(line, face, upm, settings)
                if joined is not None:
                    line = joined
                    gone.add(id(face))
        gone.update(id(face) for face in steps)
        directions = [(_ends(face)[1] - _ends(face)[0]) / face.length for face in known if id(face) not in gone and face.length >= 1.0 * upm]
        directions += [np.asarray((-axis[1], axis[0])) for axis in directions]
        line, snapped = _set_direction(line, directions, upm, settings)
        fresh.append(_as_face(line))
        report.append({"line": [[round(float(value) / upm, 2) for value in point] for point in (line.start, line.end)], "seen_at": band, "facing": [round(float(value), 4) for value in line.facing],
                       "direction_of_building": snapped, "stair_steps": len(steps)})
    combined = [replace(face) for face in faces if id(face) not in gone] + fresh
    _close_corners(combined, settings.join_reach_m * upm, minimum_angle_deg=15.0, involving={id(face) for face in fresh})
    ids = {id(face) for face in fresh}
    others = [face for face in combined if face.kind == "line" and face.line is not None and face.length > 1e-9 and id(face) not in ids]
    for face in fresh:
        _stop_at_faces(face, others, settings.end_reach_m * upm)
    return [face for face in combined if face.line is None or face.length > 0.05 * upm], report


def mark_foot_entities(entities: list[dict[str, Any]], report: list[dict[str, Any]], upm: float) -> None:
    """``_seen_at_foot`` on the wall lines that lie on a line read off the foot: what stands in front of them is furniture.
    ``_lintel_body`` (thickness, direction into the wall) on the sides of a lintel: both were measured."""
    lines = [LineString(np.asarray(item["line"], dtype=float) * upm) for item in report if item["seen_at"] == "foot"]
    lintels = [(np.asarray(item["line"], dtype=float) * upm, np.asarray(item["facing"], dtype=float)) for item in report if item["seen_at"] == "lintel"]
    for entity in entities:
        points = entity.get("points") or []
        if entity.get("type") == "polyline" and not entity.get("closed") and len(points) == 2:
            wall = LineString([point[:2] for point in points])
            if wall.length > 1e-9 and any(wall.intersection(line.buffer(0.05 * upm)).length >= 0.6 * wall.length for line in lines):
                entity["_seen_at_foot"] = True
            for line, facing in lintels:
                if wall.length <= 1e-9 or wall.intersection(LineString(line).buffer(0.05 * upm)).length < 0.6 * wall.length:
                    continue
                depths = [float((line.mean(axis=0) - other.mean(axis=0)) @ facing) for other, back in lintels if float(back @ facing) < -0.9]
                depths = [depth for depth in depths if 0.05 * upm < depth <= 0.5 * upm]
                if depths:
                    entity["_lintel_body"] = [min(depths), -float(facing[0]), -float(facing[1])]


def windows_across_lines(openings: list[Any], report: list[dict[str, Any]], upm: float, max_width_m: float = 0.60) -> list[int]:
    """Indices of the narrow windows that stand across one of the lines: glass seen edge-on at a post, no opening of that wall."""
    found = []
    for index, opening in enumerate(openings):
        if str(opening.kind).upper() != "WINDOW" or float(opening.width) > max_width_m * upm:
            continue
        axis = np.asarray((math.cos(float(opening.axis_angle)), math.sin(float(opening.axis_angle))))
        centre = np.asarray(opening.center, dtype=float)[:2]
        span = LineString([centre - axis * float(opening.width) / 2.0, centre + axis * float(opening.width) / 2.0])
        for item in report:
            start, end = (np.asarray(point, dtype=float) * upm for point in item["line"])
            if _angle(axis, (end - start) / max(float(np.linalg.norm(end - start)), 1e-12)) > 45.0 and span.distance(LineString([start, end])) <= 0.15 * upm:
                found.append(index)
                break
    return found


def drop_pieces_behind(pieces: list[WallFace], report: list[dict[str, Any]], upm: float, settings: MeasuredLineSettings = MeasuredLineSettings()) -> tuple[list[WallFace], int]:
    """Assumed pieces (edges of the ceiling on the raster) that cross a line of ``add_measured_lines`` or stand in the wall behind it go."""
    kept = []
    for piece in pieces:
        wrong = False
        if piece.kind == "line" and piece.line is not None and piece.length > 1e-9:
            samples = np.asarray([piece.line.interpolate(share, normalized=True).coords[0] for share in np.linspace(0.05, 0.95, 10)])
            for item in report:
                start, end = (np.asarray(point, dtype=float) * upm for point in item["line"])
                length = float(np.linalg.norm(end - start))
                axis = (end - start) / max(length, 1e-12)
                along, before = (samples - start) @ axis, (samples - start) @ np.asarray(item["facing"], dtype=float)
                behind = (along > 0.0) & (along < length) & (before < -0.05 * upm) & (before > -settings.explained_m * upm)
                wrong |= float(behind.mean()) >= 0.3
        if not wrong:
            kept.append(piece)
    return kept, len(pieces) - len(kept)


def _joined(line: _Line, face: WallFace, upm: float, settings: MeasuredLineSettings) -> _Line | None:
    """One line through the points of both when they are parts of one straight wall."""
    support = np.asarray(face.points, dtype=float).reshape(-1, 2)
    many = max(1, len(support) // max(len(line.points), 1))
    points = np.vstack((line.points, support[::many]))
    centre, axis, rms = _tls(points)
    axis = axis if axis @ line.axis >= 0 else -axis
    if rms > 1.2 * settings.max_rms_m * upm:
        return None
    along = [float((point - centre) @ axis) for point in (line.start, line.end, *_ends(face))]
    return replace(line, start=centre + axis * min(along), end=centre + axis * max(along), points=points, rms=rms)


__all__ = ["MeasuredLineSettings", "add_measured_lines", "drop_pieces_behind", "mark_foot_entities", "windows_across_lines"]
