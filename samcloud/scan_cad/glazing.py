# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Glazing of a laser scan: planes of window frames, the posts in them and the panes between the posts.

Glass gives the scanner nearly nothing back; its frame does.  A horizontal rail or sill in one plane makes the band, posts
repeat along it, and between two posts the plane is empty (or holds window points: blinds, dirty glass) from the parapet to
the lintel.  Every such pane is one window of this storey.  A plane whose fields are filled with wall is no glazing.

Lengths are metres; heights are above the storey floor."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import ndimage

from samcloud.scan_cad.walls import ALONG_M, WALL_CODE, ScanFace, ScanWall, ScanWalls, ScanWallSettings, _faces_along

WINDOW_CODE = 104
CELL_M = 0.05  # raster of a band: along it and in height
DEPTH_M = 0.12  # posts and rails lie this close to the plane of their band
MIN_BAND_M = 0.60
MIN_PANE_M = 0.35
MIN_PANE_HEIGHT_M = 0.40
MAX_PANE_M = 4.0  # wider empty fields without a post are gaps in the scan
POST_SHARE = 0.60  # a post is filled over this share of the glazed height ...
MAX_POST_M = 0.45  # ... and no wider than this; a wider one is a pier
MAX_FILLED = 0.35  # wall points in a larger share of a pane: the field is wall
MIN_FRAME = 0.50  # share of the frame around a pane (posts, sill, lintel) that must be seen
MIN_WINDOW_FRAME = 0.60  # a pane outside a row of panes needs this share of its frame as window points ...
CLEAR_WINDOW_FRAME = 0.80  # ... and this share proves the pane even with something standing right behind the glass
ROW_OF_PANES = 3
FANLIGHT_SILL_M = 1.8
MAX_GAP_M = 1.6  # bands of one line this close are one band: a pane whose frame has another class
SAME_HEIGHT_M = 0.35  # sills and lintels of one row this close are one height (its median)
SOLID_ROW = 0.60  # a row of the raster with points over this share of a field is parapet, rail or lintel
RAIL_M = 0.30  # solid rows no thicker than this between empty ones are a rail of the frame


@dataclass(frozen=True, slots=True)
class Pane:
    center: np.ndarray
    axis: np.ndarray
    width: float
    sill: float
    head: float
    window_frame: float = 1.0  # share of the frame seen as window points
    thickness: float = 0.0  # of the wall the pane stands in


def _bands(points: np.ndarray, directions: list[float]) -> list[ScanFace]:
    """Straight lines of window points, longest evidence first; a line beside a longer one is its blind or its other side."""
    settings = replace(ScanWallSettings(), min_height_bins=1, min_tall_share=0.0, max_gap_m=0.35, min_length_m=MIN_BAND_M)
    nowhere = np.zeros(len(points), dtype=bool)
    found: list[ScanFace] = []
    for theta in directions:
        towards = np.tile((-math.sin(theta), math.cos(theta)), (len(points), 1))
        found += _faces_along(points, towards, nowhere, theta, settings, MIN_BAND_M)
    kept: list[ScanFace] = []
    for face in sorted(found, key=lambda item: -item.length):
        middle = (face.start + face.end) / 2
        if not any(abs(float(face.direction @ other.direction)) > 0.99 and abs(float((middle - other.start) @ other.facing)) <= 0.35
                   and -0.2 <= float((middle - other.start) @ other.direction) <= other.length + 0.2 for other in kept):
            kept.append(face)
    return _joined(kept)


def _joined(bands: list[ScanFace]) -> list[ScanFace]:
    """Bands in one line with less than a pane between them are one band."""
    result: list[ScanFace] = []
    for band in bands:
        for index, other in enumerate(result):
            ends = [(point - other.start) @ np.column_stack((other.direction, other.facing)) for point in (band.start, band.end)]
            along = sorted(float(end[0]) for end in ends)
            if max(abs(float(end[1])) for end in ends) <= 0.05 and along[0] - other.length <= MAX_GAP_M and -along[1] <= MAX_GAP_M:
                first, last = min(0.0, along[0]), max(other.length, along[1])
                result[index] = replace(other, start=other.start + other.direction * first, end=other.start + other.direction * last)
                break
        else:
            result.append(band)
    return result


def _field_heights(filled: np.ndarray) -> tuple[float, float] | None:
    """Sill and lintel of a field from its rows (bottom up): the tallest open stretch, rails inside it included."""
    solid = filled.mean(axis=0) >= SOLID_ROW
    labels, count = ndimage.label(solid)
    for index, (rows,) in enumerate(ndimage.find_objects(labels), start=1):
        if rows.start > 0 and rows.stop < len(solid) and (rows.stop - rows.start) * CELL_M <= RAIL_M:
            solid[labels == index] = False
    labels, count = ndimage.label(~solid)
    if not count:
        return None
    rows = max(ndimage.find_objects(labels), key=lambda item: item[0].stop - item[0].start)[0]
    return rows.start * CELL_M, rows.stop * CELL_M


def panes_of_band(points: np.ndarray, band: ScanFace, top_m: float) -> list[Pane]:
    """Panes between the posts of ``band``; ``points``: x, y, height, class of everything near the plane."""
    relative = points[:, :2] - band.start
    along = relative @ band.direction
    near = (np.abs(relative @ band.facing) <= DEPTH_M) & (along >= -0.3) & (along <= band.length + 0.3) & (points[:, 2] >= 0) & (points[:, 2] < top_m)
    if not near.any():
        return []
    columns, rows = int(math.ceil((band.length + 0.6) / CELL_M)), int(math.ceil(top_m / CELL_M))
    column = np.clip(((along[near] + 0.3) / CELL_M).astype(int), 0, columns - 1)
    row = np.clip((points[near, 2] / CELL_M).astype(int), 0, rows - 1)
    glass = points[near, 3] == WINDOW_CODE
    seen, window = np.zeros((columns, rows), dtype=bool), np.zeros((columns, rows), dtype=bool)
    seen[column, row] = True
    window[column[glass], row[glass]] = True
    whole = _field_heights(seen)
    # the height every post must fill: above the parapet, below the lintel of the band
    low, high = (whole if whole is not None and whole[1] - whole[0] >= MIN_PANE_HEIGHT_M else (0.9, min(2.1, top_m)))
    middle = seen[:, int(low / CELL_M):int(high / CELL_M)]
    posts = ndimage.binary_closing(middle.mean(axis=1) >= POST_SHARE)
    labels, _ = ndimage.label(posts)
    edges = []
    for (part,) in ndimage.find_objects(labels):
        wide = (part.stop - part.start) * CELL_M > MAX_POST_M
        if not wide or window[part].sum() <= 0.5 * seen[part].sum():
            edges.append((part.start, part.stop))
            continue
        inner, _ = ndimage.label(middle[part].mean(axis=1) >= 0.9)  # a blind or dirty glass: only its posts are full height
        inner_posts = [(part.start + item.start, part.start + item.stop) for (item,) in ndimage.find_objects(inner) if (item.stop - item.start) * CELL_M <= MAX_POST_M]
        edges += inner_posts or [(part.start, part.start), (part.stop, part.stop)]
    fields = [(a[1], b[0]) for a, b in zip([(0, 0), *edges], [*edges, (columns, columns)])]
    panes: list[Pane] = []
    for first, last in fields:
        width = (last - first) * CELL_M
        if not MIN_PANE_M <= width <= MAX_PANE_M:
            continue
        field, blind = seen[first:last], window[first:last]
        heights = _field_heights(field & ~blind)
        if heights is None or heights[1] - heights[0] < MIN_PANE_HEIGHT_M:
            continue
        sill, head = heights
        # objects in front of the parapet leave holes in it: the pane starts where the window frame of its posts starts
        starts = [np.flatnonzero(window[part].any(axis=0)) for part in (slice(max(first - 3, 0), first + 1), slice(last - 1, last + 3))]
        starts = [float(np.quantile(rows_seen, 0.05)) * CELL_M for rows_seen in starts if len(rows_seen) >= 4]
        if starts and head - min(starts) >= MIN_PANE_HEIGHT_M:
            sill = max(sill, min(starts))
        a, b = int(round(sill / CELL_M)), int(round(head / CELL_M))

        def frame(cells: np.ndarray) -> float:
            sides = (cells[max(first - 2, 0):first + 1, a:b].any(axis=0), cells[last - 1:last + 2, a:b].any(axis=0),
                     cells[first:last, max(a - 2, 0):a + 2].any(axis=1), cells[first:last, b - 2:b + 2].any(axis=1))
            return float(np.concatenate(sides).mean())

        window_frame = frame(window)
        if frame(seen) < MIN_FRAME or window_frame < CLEAR_WINDOW_FRAME and (field & ~blind)[:, a:b].mean() > MAX_FILLED:
            continue
        panes.append(Pane(band.start + band.direction * (((first + last) / 2) * CELL_M - 0.3), band.direction, width, sill, head, window_frame))
    if len(panes) < ROW_OF_PANES:
        return [pane for pane in panes if pane.window_frame >= MIN_WINDOW_FRAME]
    sill, head = (float(np.median([getattr(pane, name) for pane in panes])) for name in ("sill", "head"))
    return [replace(pane, sill=sill if abs(pane.sill - sill) <= SAME_HEIGHT_M else pane.sill, head=head if abs(pane.head - head) <= SAME_HEIGHT_M else pane.head)
            for pane in panes]


def find_panes(points: np.ndarray, top_m: float, directions: list[float]) -> list[tuple[ScanFace, list[Pane]]]:
    """Glazed bands of a storey with their panes; ``points``: x, y, height, class (wall, door and window);
    ``directions``: angles of the walls of the storey."""
    glass = points[(points[:, 3] == WINDOW_CODE) & (points[:, 2] >= 0.2) & (points[:, 2] <= top_m)]
    found: list[tuple[ScanFace, list[Pane]]] = []
    for band in _bands(glass[:, :3], directions) if len(glass) else []:
        # the side faces of posts and reveals run across a band that is already glazed
        panes = [pane for pane in panes_of_band(points, band, top_m) if not any(_crosses(pane, other) for other, _ in found)]
        if panes:
            found.append((band, panes))
    return found


def _crosses(pane: Pane, band: ScanFace) -> bool:
    relative = pane.center - band.start
    along = float(relative @ band.direction)
    return abs(float(pane.axis @ band.direction)) < 0.9 and -0.5 <= along <= band.length + 0.5 and abs(float(relative @ band.facing)) <= pane.width / 2 + 0.3


def glaze(scan: ScanWalls, points: np.ndarray, top_m: float) -> ScanWalls:
    """``scan`` with its panes, every one in the axis of a wall: a row of panes stands in one continuous wall.

    The wall takes line and thickness from the parapet and pier walls found in the same line; a curtain wall without them
    stands on the plane of its frames.  ``points``: x, y, height, class."""
    directions = sorted({round(math.atan2(face.direction[1], face.direction[0]) % math.pi, 2) % round(math.pi, 2) for face in scan.faces if face.length >= 1.0} | {0.0, math.pi / 2})
    faces, walls, windows, fanlights = list(scan.faces), list(scan.walls), [], []
    for band, panes in find_panes(points, top_m, directions):
        positions = [float((pane.center - band.start) @ band.direction) for pane in panes]
        first = min(at - pane.width / 2 for at, pane in zip(positions, panes)) - 0.10
        last = max(at + pane.width / 2 for at, pane in zip(positions, panes)) + 0.10
        beside = []  # index, start and end along the band, offset of the axis from the band
        for index, wall in enumerate(walls):
            face = faces[wall.face]
            if abs(float(face.direction @ band.direction)) < 0.998 or wall.thickness > MAX_POST_M:
                continue
            ends = [face.start + face.direction * at - face.facing * wall.thickness / 2 - band.start for at in (wall.start, wall.end)]
            along = sorted(float(end @ band.direction) for end in ends)
            offset = float((ends[0] + ends[1]) @ band.facing) / 2
            if abs(offset) <= 0.30 and along[1] > first - 1.0 and along[0] < last + 1.0:
                beside.append((index, along[0], along[1], offset))
        if panes[0].sill >= FANLIGHT_SILL_M and len(panes) < ROW_OF_PANES and all(_open_below(points, pane) for pane in panes):
            axis_offset, thickness = ((_weighted_median([item[3] for item in beside], [1.0] * len(beside)), float(np.median([walls[item[0]].thickness for item in beside])))
                                      if beside else (0.0, ScanWallSettings().default_thickness_m))
            fanlights += [replace(pane, center=pane.center + band.facing * axis_offset, thickness=thickness) for pane in panes]
            continue
        if not beside and len(panes) < ROW_OF_PANES:
            continue  # a frame that stands in no wall
        weights = [end - start for _, start, end, _ in beside]
        if sum(weights) >= 0.3 * (last - first) or beside and len(panes) < ROW_OF_PANES:
            offset = _weighted_median([item[3] for item in beside], weights)
            thickness = _weighted_median([walls[item[0]].thickness for item in beside], weights)
        else:
            offset, thickness = 0.0, ScanWallSettings().default_thickness_m
        solid = np.ones(int(math.ceil((last - first) / ALONG_M)), dtype=bool)
        exterior = len(panes) >= ROW_OF_PANES or any(walls[item[0]].exterior for item in beside)
        for index, start, end, _ in beside:  # the new wall replaces the pieces in its stretch, their doors stay
            wall, face = walls[index], faces[walls[index].face]
            forward = float(face.direction @ band.direction) > 0
            for cell in range(max(int((start - first) / ALONG_M), 0), min(int((end - first) / ALONG_M), len(solid))):
                at = first + (cell + 0.5) * ALONG_M
                position = int((wall.start + (at - start if forward else end - at)) / ALONG_M)
                if 0 <= position < len(face.solid):
                    solid[cell] = face.solid[position]
            rest = [(a, b) for a, b in ((start, min(end, first)), (max(start, last), end)) if b - a >= ScanWallSettings().min_length_m]
            pieces = [replace(wall, start=wall.start + (a - start if forward else end - b), end=wall.start + (b - start if forward else end - a)) for a, b in rest]
            walls[index] = pieces[0] if pieces else replace(wall, end=wall.start)
            walls += pieces[1:]
        front = band.start + band.facing * (offset + thickness / 2)
        faces.append(ScanFace(front + band.direction * first, front + band.direction * last, band.facing, False, solid))
        walls.append(ScanWall(len(faces) - 1, 0.0, last - first, thickness, exterior, "glazing"))
        windows += [replace(pane, center=band.start + band.direction * at + band.facing * offset, thickness=thickness) for at, pane in zip(positions, panes)]
    return ScanWalls(faces, [wall for wall in walls if wall.end > wall.start], windows, fanlights, scan.frame_heads, scan.ceiling)


def _open_below(points: np.ndarray, pane: Pane) -> bool:
    """No wall under the pane: it is the fanlight of a door."""
    relative = points[:, :2] - pane.center
    along, across = relative @ pane.axis, relative @ (-pane.axis[1], pane.axis[0])
    wall = (points[:, 3] == WALL_CODE) & (np.abs(along) <= pane.width / 2 - CELL_M) & (np.abs(across) <= DEPTH_M) & (points[:, 2] >= 0.3) & (points[:, 2] <= 1.8)
    cells = np.unique(np.floor(np.column_stack((along[wall], points[wall, 2])) / CELL_M).astype(int), axis=0)
    return len(cells) * CELL_M**2 <= MAX_FILLED * (pane.width - 2 * CELL_M) * 1.5


def _weighted_median(values: list[float], weights: list[float]) -> float:
    order = np.argsort(values)
    total = np.cumsum(np.asarray(weights)[order])
    return float(np.asarray(values)[order][np.searchsorted(total, total[-1] / 2)])


def window_openings(scan: ScanWalls, others: list[Any], upm: float) -> list[Any]:
    """The panes as WINDOW openings; a pane in the stretch of a door or passage is its glazing or fanlight."""
    from samcloud.ortho.vector.indoor import Opening

    def taken(pane: Pane) -> bool:
        for other in others:
            relative = np.asarray(other.center, dtype=float) / upm - pane.center
            across = abs(float(relative @ (-pane.axis[1], pane.axis[0])))
            if across <= 0.40 and abs(float(relative @ pane.axis)) < (pane.width + float(other.width) / upm) / 2 - 0.10:
                return True
        return False

    return [Opening("WINDOW", (float(pane.center[0] * upm), float(pane.center[1] * upm)), pane.width * upm, math.atan2(pane.axis[1], pane.axis[0]) % math.pi,
                    pane.thickness * upm, evidence="scan-glazing", class_evidence=pane.window_frame, sill_m=pane.sill, head_m=pane.head, height_source="points")
            for pane in scan.windows if not taken(pane)]
