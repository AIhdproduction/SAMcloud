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
from scipy.spatial import cKDTree

from samcloud.scan_cad.walls import ALONG_M, ASSUMED_THICKNESS, HALF_BAND, OFFSET_M, WALL_CODE, ScanFace, ScanWall, ScanWalls, ScanWallSettings, _faces_along, _runs, part_in_storey

DOOR_CODE, WINDOW_CODE = 103, 104
CELL_M = 0.05  # raster of a band: along it and in height
DEPTH_M = 0.12  # posts and rails lie this close to the plane of their band
MIN_BAND_M = 0.60
MIN_PANE_M = 0.35
SMALL_PANE_M = 0.25  # the glass of a toilet window, with a complete frame and on its own only
MIN_PANE_HEIGHT_M = 0.40
MAX_PANE_M = 4.0  # wider empty fields without a post are gaps in the scan
POST_SHARE = 0.60  # a post is filled over this share of the glazed height ...
MAX_POST_M = 0.45  # ... and no wider than this; a wider one is a pier
MIN_PIER_M = 0.35  # a narrower one behind the glass is the end of a partition
WIDE_PIER_M = 1.50  # a wider one is also filled in front; else a cupboard or a lining stands behind clear panes
MIN_FREE_SHARE = 0.67  # of a pane beside the end of a partition or a column behind it
MAX_FILLED = 0.35  # wall points in a larger share of a pane: the field is wall
MIN_FRAME = 0.50  # share of the frame around a pane (posts, sill, lintel) that must be seen
MIN_WINDOW_FRAME = 0.60  # a pane outside a row of panes needs this share of its frame as window points ...
CLEAR_WINDOW_FRAME = 0.80  # ... and this share proves the pane even with something standing right behind the glass
ROW_OF_PANES = 3
FANLIGHT_SILL_M = 1.8
WALL_DEPTH_M = 0.5  # window points this close in front of each other are frame, blind and outer frame in one wall
SAME_LINE_M = 0.05
MAX_GAP_M = 1.6  # bands of one line this close are one band: a pane whose frame has another class
MAX_SASH_M, MEETING_STILE_M = 0.60, 0.25  # of a window with two sashes
STILE_M = 0.10  # what is no wider and no deeper than this between two panes is a stile, a joint or the edge of a sash, not a post
DOOR_RAIL_M = 0.50  # the glass of a door starts below this height
POST_DEPTH_M = 0.15  # a post stands out by this much from the blind, the curtain or the dirty glass it is seen through
SAME_HEIGHT_M = 0.35  # sills and lintels of one row this close are one height (its median)
FRAME_RUN_M = 0.60  # window points of a post over less than this height may be anything in front of the parapet
SOLID_ROW = 0.60  # a row of the raster with points over this share of a field is parapet, rail or lintel
SMALLEST_REFINED_M = (0.60, 0.40)  # width and height; narrower ones are the edges of doors and of other windows
REFINED_SHARE = 0.30  # window points among the wall, door and window points in a refined window
MIN_SETBACK_M = 0.05  # the frame stands back from the wall face of the room; a poster or a showcase is in front of it
WHOLE_FRAME = 0.75  # of the frame around a pane that goes on a row, seen in whatever class: posts, parapet and no lintel
HOST_M = 0.15  # a refined window may miss the measured wall by this much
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
    leaf: bool = True  # door points above its sill: it may be the glass of a door
    frame: float = 1.0  # share of the frame seen at all
    open_from: float = math.inf  # nothing fills it from here on, although the frame of its posts may start higher


def _bands(points: np.ndarray, directions: list[float]) -> list[ScanFace]:
    """Straight lines of window points, longest evidence first."""
    settings = replace(ScanWallSettings(), min_height_bins=1, min_tall_share=0.0, max_gap_m=0.35, min_length_m=MIN_BAND_M)
    nowhere = np.zeros(len(points), dtype=bool)
    found: list[ScanFace] = []
    for theta in directions:
        towards = np.tile((-math.sin(theta), math.cos(theta)), (len(points), 1))
        found += _faces_along(points, towards, nowhere, theta, settings, MIN_BAND_M)

    def on(face: ScanFace) -> int:
        relative = points[:, :2] - face.start
        along = relative @ face.direction
        return int(((np.abs(relative @ face.facing) <= HALF_BAND * OFFSET_M) & (along >= 0) & (along <= face.length)).sum())

    kept: list[ScanFace] = []
    for face in sorted(found, key=lambda item: -item.length):
        middle = (face.start + face.end) / 2
        rivals = [index for index, other in enumerate(kept) if abs(float(face.direction @ other.direction)) > 0.99 and abs(float((middle - other.start) @ other.facing)) <= DEPTH_M
                  and -0.2 <= float((middle - other.start) @ other.direction) <= other.length + 0.2]
        if not rivals:
            kept.append(face)
        elif len(rivals) == 1 and face.length >= ROW_OF_PANES * (MIN_PANE_M + MAX_POST_M):  # a single window tells no line of a front
            rival = kept[rivals[0]]
            # a slanting line runs from the plane of the frames into the one of the sheets: the front goes on in the line of its other glazing
            slants = abs(float(rival.direction @ face.facing)) * face.length > SAME_LINE_M
            if slants and any(other is not rival and _in_line(face, other) and not _in_line(rival, other) for other in kept) and on(face) > on(rival):
                kept[rivals[0]] = face
    return _joined(kept)


def _in_line(face: ScanFace, other: ScanFace) -> bool:
    return max(abs(float((point - other.start) @ other.facing)) for point in (face.start, face.end)) <= SAME_LINE_M


def _joined(bands: list[ScanFace]) -> list[ScanFace]:
    """Bands in one line with less than a pane between them are one band."""
    result: list[ScanFace] = []
    for band in bands:
        for index, other in enumerate(result):
            ends = [(point - other.start) @ np.column_stack((other.direction, other.facing)) for point in (band.start, band.end)]
            along = sorted(float(end[0]) for end in ends)
            if max(abs(float(end[1])) for end in ends) <= SAME_LINE_M and along[0] - other.length <= MAX_GAP_M and -along[1] <= MAX_GAP_M:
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


def _depths(along: np.ndarray, across: np.ndarray, heights: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """Depth of what stands in the plane of the frames and whether it reaches through that plane, per column; ``along`` and ``heights`` from 0, ``across`` from the plane."""
    plane, rows = int(WALL_DEPTH_M / CELL_M), int(heights.max(initial=0.0) / CELL_M) + 1
    cells = np.zeros((columns, 2 * plane, rows), dtype=bool)
    cells[np.clip((along / CELL_M).astype(int), 0, columns - 1), np.clip(((across + WALL_DEPTH_M) / CELL_M).astype(int), 0, 2 * plane - 1), (heights / CELL_M).astype(int)] = True
    upright = np.pad(cells.mean(axis=2) >= POST_SHARE, ((0, 0), (3, 3)))
    upright = ndimage.binary_closing(upright, np.ones((1, 4)))[:, 3:-3]
    runs, _ = ndimage.label(upright, [[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    size = np.bincount(runs.ravel())
    size[0] = 0
    return size[runs[:, plane - 2:plane + 2]].max(axis=1) * CELL_M, upright[:, plane - 3:plane + 3].all(axis=1)


def _narrow(mask: np.ndarray) -> np.ndarray:
    """The runs of ``mask`` that are no wider than a post."""
    labels, count = ndimage.label(mask)
    return np.isin(labels, [index for index in range(1, count + 1) if (labels == index).sum() * CELL_M <= MAX_POST_M])


def panes_of_band(points: np.ndarray, band: ScanFace, top_m: float, rooms: cKDTree | None = None, like: Pane | None = None,
                  last_field: bool = False) -> list[Pane]:
    """Panes between the posts of ``band``; ``points``: x, y, height, class of everything near the plane.  ``like``: the median pane of
    the row ``band`` goes on; then a pane is one like it with a whole frame, whatever class the frame was given.  ``last_field``: other
    glazing stands at both ends of ``band``, which holds one field of the row; a curtain may hide up to half of its pane."""
    relative = points[:, :2] - band.start
    along = relative @ band.direction
    near = (np.abs(relative @ band.facing) <= DEPTH_M) & (along >= -0.3) & (along <= band.length + 0.3) & (points[:, 2] >= 0) & (points[:, 2] < top_m)
    if not near.any():
        return []
    columns, rows = int(math.ceil((band.length + 0.6) / CELL_M)), int(math.ceil(top_m / CELL_M))
    column = np.clip(((along[near] + 0.3) / CELL_M).astype(int), 0, columns - 1)
    row = np.clip((points[near, 2] / CELL_M).astype(int), 0, rows - 1)
    glass = points[near, 3] == WINDOW_CODE
    seen, window, door = (np.zeros((columns, rows), dtype=bool) for _ in range(3))
    seen[column, row] = True
    leafs = points[near, 3] == DOOR_CODE
    door[column[leafs], row[leafs]] = True
    window[column[glass], row[glass]] = True
    whole = _field_heights(seen)
    # the height every post must fill: above the parapet, below the lintel of the band
    low, high = (like.sill, like.head) if like is not None else (whole if whole is not None and whole[1] - whole[0] >= MIN_PANE_HEIGHT_M else (0.9, min(2.1, top_m)))
    middle = seen[:, int(low / CELL_M):int(high / CELL_M)]
    fill = middle.mean(axis=1)
    posts = ndimage.binary_closing(fill >= POST_SHARE)
    # a thin post stands out from what is beside it; a screen or a plant in front of the glass does not
    posts &= ndimage.binary_opening(posts, np.ones(2)) | (fill - ndimage.minimum_filter(fill, footprint=[1, 0, 0, 0, 1]) > 0.2)
    for (part,) in ndimage.find_objects(ndimage.label(posts)[0]):
        sides = [fill[max(part.start - 3, 0):part.start], fill[part.stop:part.stop + 3]]
        if part.stop - part.start <= 3 and fill[part].mean() - min(float(side.mean()) if len(side) else 0.0 for side in sides) < 0.1:
            posts[part] = False  # one of many columns of a dirty pane that just reached the share of a post
    zone = (np.abs(relative @ band.facing) < WALL_DEPTH_M) & (along >= -0.3) & (along <= band.length + 0.3) & (points[:, 2] >= low) & (points[:, 2] < high)
    depth, through = _depths(along[zone] + 0.3, relative[zone] @ band.facing, points[zone, 2] - low, columns)
    # outside, a pier is often taken for window; its inner face shows wall over the whole height (a wall in front of the glass is a blind)
    beside = [0 if rooms is None else np.isfinite(rooms.query(band.start + np.outer(np.arange(0.0, band.length, 0.25), band.direction) + side * band.facing, distance_upper_bound=0.25)[0]).sum() for side in (-1, 1)]
    inwards = float(np.sign(beside[1] - beside[0]))
    behind = np.zeros((columns, rows), dtype=bool)
    wall = (points[:, 3] == WALL_CODE) & (np.abs(relative @ band.facing) <= WALL_DEPTH_M) & (relative @ band.facing * inwards >= -DEPTH_M) & (along >= -0.3) & (along <= band.length + 0.3) & (points[:, 2] >= 0) & (points[:, 2] < top_m)
    behind[np.clip(((along[wall] + 0.3) / CELL_M).astype(int), 0, columns - 1), np.clip((points[wall, 2] / CELL_M).astype(int), 0, rows - 1)] = True
    piers = ndimage.binary_opening(ndimage.binary_closing(behind[:, int(low / CELL_M):int(high / CELL_M)].mean(axis=1) >= POST_SHARE), np.ones(int(MIN_PIER_M / CELL_M)))
    solid, count = ndimage.label(piers)
    piers = np.isin(solid, [index for index in range(1, count + 1) if (solid == index).sum() * CELL_M <= WIDE_PIER_M or posts[solid == index].mean() > 0.5])

    def fields(piers: np.ndarray) -> list[tuple[int, int]]:
        edges = [(part.start, part.stop) for (part,) in ndimage.find_objects(ndimage.label(piers)[0])]
        labels, _ = ndimage.label(posts & ~piers)
        for (part,) in ndimage.find_objects(labels):
            wide = (part.stop - part.start) * CELL_M > MAX_POST_M
            if not wide or window[part].sum() <= 0.5 * seen[part].sum():
                edges.append((part.start, part.stop))
                continue
            full = middle[part].mean(axis=1) >= 0.9  # a blind or dirty glass: only its posts are full height, or they stand out from it
            out = depth[part] - np.median(depth[part])
            raised = ndimage.binary_opening(_narrow(ndimage.binary_closing(full & (out > CELL_M / 2), np.ones(4))), np.ones(2))  # its two sides
            margin = int(round(MIN_PANE_M / CELL_M))  # with a pane on either side; at the ends it is the reveal of the window
            raised[:margin] = raised[len(raised) - margin:] = False
            post = raised & through[part] & (out > POST_DEPTH_M - CELL_M / 2)  # on one side only it is a curtain or a thing near the glass
            inner, _ = ndimage.label(_narrow(full) | ndimage.binary_propagation(post, mask=raised))
            inner_posts = [(part.start + item.start, part.start + item.stop) for (item,) in ndimage.find_objects(inner)]
            stops = [part.start, *(at for post in inner_posts for at in post), next((at.start for (at,) in ndimage.find_objects(labels) if at.start > part.stop), columns)]
            if max(b - a for a, b in zip(stops[::2], stops[1::2])) * CELL_M < MIN_PANE_M:
                inner_posts = []  # no pane fits between them: folds of a curtain
            edges += inner_posts or [(part.start, part.start), (part.stop, part.stop)]
        edges.sort()
        return [(a[1], b[0]) for a, b in zip([(0, 0), *edges], [*edges, (columns, columns)])]

    def pane_of(first: int, last: int) -> Pane | None:
        width = (last - first) * CELL_M
        if not SMALL_PANE_M <= width <= MAX_PANE_M:
            return None
        field, blind = seen[first:last], window[first:last]
        heights = _field_heights(field & ~blind)
        if heights is None or heights[1] - heights[0] < MIN_PANE_HEIGHT_M:
            return None
        sill, head = heights
        if like is not None and sill < like.sill - SAME_HEIGHT_M:  # nothing seen below its lowest rail: the pane starts there like the others
            rails = [at for at in range(int((like.sill - SAME_HEIGHT_M) / CELL_M), int((like.sill + SAME_HEIGHT_M) / CELL_M)) if field[:, at].mean() >= SOLID_ROW]
            sill = (rails[-1] + 1) * CELL_M if rails else sill
        # objects in front of the parapet leave holes in it: the pane starts where the window frame of its posts starts
        frames = [_runs(window[part].any(axis=0), 2) for part in (slice(max(first - 3, 0), first + 1), slice(last - 1, last + 3))]
        starts = [(a + 0.05 * (b - a)) * CELL_M for a, b in (next((run for run in runs if (run[1] - run[0]) * CELL_M >= FRAME_RUN_M), (0, 0)) for runs in frames) if b > a]
        if like is None and starts and head - min(starts) >= MIN_PANE_HEIGHT_M:
            sill = max(sill, min(starts))
        covered = np.flatnonzero(blind.mean(axis=0) >= SOLID_ROW)
        if sill >= 0.5 and head >= rows * CELL_M and len(covered) * CELL_M >= MIN_PANE_HEIGHT_M:
            above = slice(covered[-1] + 2, rows)
            if not any(seen[part][:, above].any(axis=0).mean() >= 0.5 for part in (slice(max(first - 3, 0), first + 1), slice(last - 1, last + 3)) if covered[-1] + 2 < rows):
                head = float(covered[-1] + 1) * CELL_M  # neither lintel nor posts above the curtain: it hangs from the lintel
        a, b = int(round(sill / CELL_M)), int(round(head / CELL_M))

        def frame(cells: np.ndarray) -> float:
            sides = (cells[max(first - 2, 0):first + 1, a:b].any(axis=0), cells[last - 1:last + 2, a:b].any(axis=0),
                     cells[first:last, max(a - 2, 0):a + 2].any(axis=1), cells[first:last, b - 2:b + 2].any(axis=1))
            return float(np.concatenate(sides).mean())

        window_frame, any_frame = frame(window), frame(seen)
        if any_frame < MIN_FRAME or window_frame < CLEAR_WINDOW_FRAME and (width < MIN_PANE_M or (field & ~blind)[:, a:b].mean() > MAX_FILLED):
            return None
        leaf = door[max(first - 3, 0):last + 3, a + 2:b].any(axis=0).mean() >= 0.2
        return Pane(band.start + band.direction * (((first + last) / 2) * CELL_M - 0.3), band.direction, width, sill, head, window_frame, leaf=bool(leaf), frame=any_frame, open_from=heights[0])

    whole_fields = fields(np.zeros_like(piers))

    def whole(first: int, last: int) -> Pane | None:
        """The end of a partition, a column or an open sash stands behind the edge of a pane: the pane keeps its own frame."""
        return next((pane_of(a, b) for a, b in whole_fields if a <= first and last <= b and last - first >= MIN_FREE_SHARE * (b - a)), None)

    free = fields(piers)
    panes = [pane for part in free if (pane := pane_of(*part) or whole(*part)) is not None]
    if len(panes) >= ROW_OF_PANES:  # only in a row the posts are sure to be the frame, not the edge of a pier
        panes = [pane for part in free if (pane := whole(*part) or pane_of(*part)) is not None]
    depth[door[:, int(low / CELL_M):int(high / CELL_M)].mean(axis=1) >= 0.2] = math.inf  # the leaf of a door is no stile
    panes = _sashes(panes, band, depth)
    panes = [pane for pane in panes if pane.width >= MIN_PANE_M or not any(
        other is not pane and abs(float((other.center - pane.center) @ pane.axis)) < (other.width + pane.width) / 2 + MAX_POST_M for other in panes)]
    if like is not None:
        narrowest = 0.5 if last_field else 0.75
        return [replace(pane, sill=like.sill, head=like.head) for pane in panes if pane.frame >= WHOLE_FRAME and narrowest * like.width <= pane.width <= 1.25 * like.width
                and abs(pane.sill - like.sill) <= SAME_HEIGHT_M and abs(pane.head - like.head) <= SAME_HEIGHT_M]
    if len(panes) < ROW_OF_PANES:
        return [pane for pane in panes if pane.window_frame >= MIN_WINDOW_FRAME]
    panes = _at_hidden_posts(panes, band, middle)
    sill, head = (float(np.median([getattr(pane, name) for pane in panes])) for name in ("sill", "head"))
    return [replace(pane, sill=sill if abs(pane.sill - sill) <= SAME_HEIGHT_M or pane.open_from <= sill < pane.sill else pane.sill, head=head if abs(pane.head - head) <= SAME_HEIGHT_M else pane.head)
            for pane in panes]


def _at_hidden_posts(panes: list[Pane], band: ScanFace, seen: np.ndarray) -> list[Pane]:
    """A pane as wide as two of its row and their post is two when a part of that post, FRAME_RUN_M long, shows in its
    middle and nothing like it beside; ``seen``: raster (columns, rows) of the glazed height."""
    at = [float((pane.center - band.start) @ band.direction) for pane in panes]
    width = float(np.median([pane.width for pane in panes]))
    gaps = [b - a - (first.width + second.width) / 2 for a, b, first, second in zip(at, at[1:], panes, panes[1:])]
    post = float(np.median(gaps))
    upright = np.asarray([max((b - a for a, b in _runs(column, 0)), default=0) * CELL_M >= FRAME_RUN_M for column in seen])
    beside, reach = int(round(MAX_POST_M / CELL_M)), int(round(STILE_M / CELL_M)) + 1
    result: list[Pane] = []
    for middle, pane in zip(at, panes):
        centre = int(round((middle + 0.3) / CELL_M))
        if (post <= MAX_POST_M and abs(pane.width - 2 * width - post) <= 0.25 * width
                and upright[centre - reach:centre + reach + 1].any() and not upright[[centre - beside, centre + beside]].any()):
            half = (pane.width - post) / 2
            result += [replace(pane, center=pane.center + pane.axis * side * float(pane.axis @ band.direction) * (half + post) / 2, width=half) for side in (-1, 1)]
        else:
            result.append(pane)
    return result


def _sashes(panes: list[Pane], band: ScanFace, depth: np.ndarray) -> list[Pane]:
    """Two panes of one height with only a frame between them are one window: two narrow sashes, or a pane that a joint, a stile
    or the edge of an open sash cuts in two.  ``depth`` of what stands in the columns of ``band``."""
    # the posts of a row stand at one distance: a pane wider than the others took a post for a stile
    usual = float(np.median([pane.width for pane in panes]))
    widest = 1.25 * usual if len(panes) >= ROW_OF_PANES else MAX_PANE_M
    result: list[Pane] = []
    for pane in panes:  # in the order along the band
        last = result[-1] if result else None
        if last is None or abs(pane.sill - last.sill) > SAME_HEIGHT_M or abs(pane.head - last.head) > SAME_HEIGHT_M:
            result.append(pane)
            continue
        first, end = (int(round((float((item.center - band.start) @ band.direction) + side * item.width / 2 + 0.3) / CELL_M)) for item, side in ((last, 1), (pane, -1)))
        apart = (end - first) * CELL_M
        width = last.width + apart + pane.width
        sashes = max(last.width, pane.width) <= MAX_SASH_M and apart <= MEETING_STILE_M
        # glass down to the floor may be a door beside fixed glass
        between = depth[max(first - 1, 0):end + 1].max(initial=0.0)
        # a strip that makes a pane of the row only with the next one: what cuts it off stands near the glass and is no post, however deep
        strip = len(panes) >= ROW_OF_PANES and min(last.width, pane.width) < 0.4 * usual and width >= 0.8 * usual and math.isfinite(between)
        cut = (min(last.width, pane.width) >= MIN_PANE_M - CELL_M / 2 and min(last.sill, pane.sill) > DOOR_RAIL_M and width <= widest
               and apart <= STILE_M + CELL_M / 2 and (between <= STILE_M + CELL_M / 2 or strip))
        if not (sashes or cut):
            result.append(pane)
            continue
        result[-1] = replace(last, center=last.center + pane.axis * (width - last.width) / 2, width=width, sill=min(last.sill, pane.sill), head=max(last.head, pane.head),
                             window_frame=min(last.window_frame, pane.window_frame), leaf=last.leaf or pane.leaf, open_from=max(last.open_from, pane.open_from))
    return result


def find_panes(points: np.ndarray, top_m: float, directions: list[float], rooms: cKDTree | None = None) -> list[tuple[ScanFace, list[Pane]]]:
    """Glazed bands of a storey with their panes; ``points``: x, y, height, class (wall, door and window);
    ``directions``: angles of the walls of the storey, ``rooms``: its ceiling, for :func:`part_in_storey`."""
    glass = points[(points[:, 3] == WINDOW_CODE) & (points[:, 2] >= 0.2) & (points[:, 2] <= top_m)]
    glazed: list[tuple[ScanFace, list[Pane]]] = []
    for band in _bands(glass[:, :3], directions) if len(glass) else []:
        first, last = part_in_storey(band.start, band.end, rooms)
        band = replace(band, start=band.start + band.direction * first, end=band.start + band.direction * last)
        if band.length < MIN_BAND_M:
            continue
        glazed.append((band, panes_of_band(points, band, top_m, rooms)))
    found: list[tuple[ScanFace, list[Pane]]] = []
    # frame, blind and outer frame of a window are several planes in one wall: the one that shows most of the panes counts
    for band, panes in sorted(glazed, key=lambda item: -sum(pane.width for pane in item[1])):
        # the side faces of posts and reveals run across a band that is already glazed
        panes = [pane for pane in panes if not any(_crosses(pane, other) or _same_window(pane, others) for other, others in found)]
        if panes:
            found.append((band, panes))
    # a curtain or a sash leaves strips of a window in one plane; the plane that shows the window over them joins them
    for band, panes in glazed:
        for pane in (pane for pane in panes if pane.width > MAX_SASH_M):
            strips = [other for _, others in found for other in others if _same_window(pane, [other])]
            if not strips or max(strip.width for strip in strips) > MAX_SASH_M or any(_crosses(pane, other) for other, others in found if others):
                continue
            ends = [float((item.center - pane.center) @ pane.axis) + side * item.width / 2 for item in (pane, *strips) for side in (-1, 1)]
            for _, others in found:
                others[:] = [other for other in others if not any(other is strip for strip in strips)]
            found.append((band, [replace(pane, center=pane.center + pane.axis * (min(ends) + max(ends)) / 2, width=max(ends) - min(ends))]))
    found = _rows_going_on([(band, panes) for band, panes in found if panes], points, top_m, rooms)
    # what is left of a row beside other glazing must stand for itself
    return [(band, panes) for band, panes in found if len(panes) >= ROW_OF_PANES or any(pane.window_frame >= MIN_WINDOW_FRAME for pane in panes)]


def _rows_going_on(found: list[tuple[ScanFace, list[Pane]]], points: np.ndarray, top_m: float, rooms: cKDTree | None) -> list[tuple[ScanFace, list[Pane]]]:
    """A row of panes goes on in its line where the same posts and rails stand around the same empty fields, although their points were
    classed as wall.  A closed panel between such posts is filled with points; a hole in the scan has no frame."""
    solid = points[np.isin(points[:, 3], (WALL_CODE, DOOR_CODE, WINDOW_CODE))]
    found = [(band, list(panes)) for band, panes in found]
    for index, (band, panes) in enumerate(found):
        if len(panes) < ROW_OF_PANES:
            continue
        inner = panes[1:-1] if len(panes) > ROW_OF_PANES else panes  # the fields at its ends may be cut
        row = replace(panes[0], **{name: float(np.median([getattr(pane, name) for pane in inner])) for name in ("width", "sill", "head")})
        for side in (-1, 1):
            line, axis = band, band.direction * side
            while line is not None:
                line = _next_panes(found, index, line, axis, row, solid, points, top_m, rooms)
        panes.sort(key=lambda pane: float((pane.center - band.start) @ band.direction))
    return [(band, panes) for band, panes in found if panes]


def _next_panes(found: list[tuple[ScanFace, list[Pane]]], index: int, line: ScanFace, axis: np.ndarray, row: Pane, solid: np.ndarray, points: np.ndarray,
                top_m: float, rooms: cKDTree | None) -> ScanFace | None:
    """Add the panes that follow row ``index`` of ``found`` along ``axis`` in the line of ``line``.  When they reach the next glazing
    of the front, its panes join the row and its band is returned: the front goes on in that line."""
    panes = found[index][1]
    forward = line.direction * float(np.sign(line.direction @ axis))

    def far(pane: Pane, side: int = 1) -> float:
        return float((pane.center - line.start) @ forward) + side * pane.width / 2

    last_pane = max(panes, key=far)
    cut = [last_pane] if last_pane.width < 0.75 * row.width and len(panes) > 1 else []  # what a curtain or a sash leaves of a field: read again
    edge = max(far(pane) for pane in panes if not any(pane is part for part in cut))
    relative = solid[:, :2] - line.start
    near = (np.abs(relative @ line.facing) <= SAME_LINE_M) & (solid[:, 2] > row.sill) & (solid[:, 2] < row.head)
    beyond = np.unique(np.floor(relative[near] @ forward / CELL_M)) * CELL_M
    beyond = np.concatenate(([edge], beyond[beyond > edge]))
    gaps = np.flatnonzero(np.diff(beyond) > MAX_GAP_M)
    reach, joined = float(beyond[gaps[0] if len(gaps) else -1]), None
    for other, (band, others) in enumerate(found):
        if other != index and others and (_in_line(band, line) or min(abs(float((point - line.start) @ line.facing)) for point in (band.start, band.end)) <= 2 * SAME_LINE_M
                                          and abs(float(band.direction @ line.facing)) * band.length <= 2 * SAME_LINE_M):  # either band is that sure of its line
            start = min(far(pane, -1) for pane in others)
            if edge < start < reach:
                reach, joined = start, other
    if reach - edge < row.width:
        return None
    piece = replace(line, start=line.start + forward * edge, end=line.start + forward * reach)
    if joined is None:  # between two glazings of the storey the front is of the storey too, also before a room nobody scanned
        first, last = part_in_storey(piece.start, piece.end, rooms)
        piece = replace(piece, start=piece.start + forward * first, end=piece.start + forward * last)
    if piece.length < row.width:
        return None
    added = [pane for pane in panes_of_band(points, piece, top_m, rooms, row, joined is not None and piece.length <= row.width + 2 * MAX_POST_M)
             if not any(_crosses(pane, band) or _same_window(pane, [other for other in others if not any(other is part for part in cut)]) for band, others in found if others)]
    panes[:] = [pane for pane in panes if not (any(pane is part for part in cut) and _same_window(pane, added))]
    panes += added
    if joined is None or not added or reach - max(far(pane) for pane in added) > MAX_POST_M:
        return None
    band, others = found[joined]
    panes += others
    others.clear()
    return band


def _same_window(pane: Pane, others: list[Pane]) -> bool:
    """In front of or behind one of ``others`` in the same wall."""
    for other in others:
        relative = pane.center - other.center
        if abs(float(pane.axis @ other.axis)) > 0.99 and abs(float(relative @ (-other.axis[1], other.axis[0]))) <= WALL_DEPTH_M and abs(float(relative @ other.axis)) < (pane.width + other.width) / 2:
            return True
    return False


def _crosses(pane: Pane, band: ScanFace) -> bool:
    relative = pane.center - band.start
    along = float(relative @ band.direction)
    return abs(float(pane.axis @ band.direction)) < 0.9 and -0.5 <= along <= band.length + 0.5 and abs(float(relative @ band.facing)) <= pane.width / 2 + 0.3


def glaze(scan: ScanWalls, points: np.ndarray, top_m: float) -> ScanWalls:
    """``scan`` with its panes, every one in the axis of a wall: a row of panes stands in one continuous wall.

    The wall takes line and thickness from the parapet and pier walls found in the same line; a curtain wall without them
    stands on the plane of its frames.  ``points``: x, y, height, class."""
    rooms = cKDTree(np.vstack((scan.ceiling[:, :2], scan.unscanned))) if len(scan.ceiling) else None
    directions = sorted({round(math.atan2(face.direction[1], face.direction[0]) % math.pi, 2) % round(math.pi, 2) for face in scan.faces if face.length >= 1.0} | {0.0, math.pi / 2})
    faces, walls, windows, fanlights = list(scan.faces), list(scan.walls), [], []
    glazing = find_panes(points, top_m, directions, rooms)
    for band, panes in glazing:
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
            beginning = float(min(ends, key=lambda end: abs(float(end @ band.direction) - (first + last) / 2)) @ band.facing)
            if (along[1] < first or along[0] > last) and abs(offset - beginning) > SAME_LINE_M:
                offset = beginning  # a long wall beside a slanting band: its middle is far off the line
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
            measured = [(walls[item[0]].thickness, weight) for item, weight in zip(beside, weights) if walls[item[0]].evidence not in ASSUMED_THICKNESS]
            evidence = "glazing" if measured else "glazing-assumed"
            thickness = _weighted_median(*map(list, zip(*(measured or [(walls[item[0]].thickness, weight) for item, weight in zip(beside, weights)]))))
        else:
            offset, thickness, evidence = 0.0, ScanWallSettings().default_thickness_m, "glazing-assumed"
        if len(panes) < ROW_OF_PANES:  # in the axis of its wall a frame may stand in front of a row of the same wall: the row shows the window
            rows = [pane for line, others in glazing if line is not band and len(others) >= ROW_OF_PANES for pane in others]
            kept = [(at, pane) for at, pane in zip(positions, panes) if not _same_window(replace(pane, center=band.start + band.direction * at + band.facing * offset), rows)]
            if not kept:
                continue
            positions, panes = [at for at, _ in kept], [pane for _, pane in kept]
            first = min(at - pane.width / 2 for at, pane in kept) - 0.10
            last = max(at + pane.width / 2 for at, pane in kept) + 0.10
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
        walls.append(ScanWall(len(faces) - 1, 0.0, last - first, thickness, exterior, evidence))
        windows += [replace(pane, center=band.start + band.direction * at + band.facing * offset, thickness=thickness) for at, pane in zip(positions, panes)]
    return _rows_to_next_wall(ScanWalls(faces, [wall for wall in walls if wall.end > wall.start], windows, fanlights, scan.frame_heads, scan.ceiling, scan.rays, scan.frames, scan.floor), points)


HIDDEN_PANE_M = 1.80  # one pane with its posts
PARAPET_M = (0.35, 1.25)
WAY_OUT_M = 0.60  # a narrower gap in the sill is hidden, nobody walks through


def _rows_to_next_wall(scan: ScanWalls, points: np.ndarray) -> ScanWalls:
    """A glazed outer wall goes on to the next wall in its line or across it when a pane between them was not read (something hides
    it) but its sill or parapet runs through.  A way out has none, and a glass door is glass below it as well."""
    faces, walls = list(scan.faces), list(scan.walls)
    for index, wall in enumerate(walls):
        if not wall.exterior or not wall.evidence.startswith("glazing"):
            continue
        for side in (-1, 1):
            wall = walls[index]
            face = faces[wall.face]
            axis, normal = face.direction * side, face.facing
            tip = face.start + face.direction * (wall.end if side > 0 else wall.start) - normal * wall.thickness / 2
            gap = math.inf
            for other, beside in enumerate(walls):
                if other == index:
                    continue
                line = faces[beside.face]
                ends = np.asarray([line.start + line.direction * at - line.facing * beside.thickness / 2 for at in (beside.start, beside.end)]) - tip
                along, across = ends @ axis, ends @ normal
                if beside.evidence.startswith("glazing") and np.abs(across).max() <= WALL_DEPTH_M and along.min() <= 0.05 < along.max():
                    reach = 0.0  # the front already goes on beside the tip
                elif np.abs(across).max() <= 0.15:
                    reach = float(along.min())
                elif across.min() <= wall.thickness / 2 + 0.20 and across.max() >= -wall.thickness / 2 - 0.20 and np.ptp(along) <= 0.2 * np.ptp(across):
                    reach = float(along.mean()) - beside.thickness / 2
                else:
                    continue
                if reach > -0.05:
                    gap = min(gap, reach)
            count = int(math.ceil(gap / ALONG_M)) if ALONG_M < gap <= HIDDEN_PANE_M else 0
            if not count:
                continue
            relative = points[:, :2] - tip
            along = relative @ axis
            near = (along >= 0) & (along < gap) & (np.abs(relative @ normal) <= DEPTH_M) & (points[:, 2] >= 0.10) & (points[:, 2] < PARAPET_M[1])
            seen = np.zeros((count, 13), dtype=bool)
            seen[(along[near] / ALONG_M).astype(int), (points[near, 2] / 0.10).astype(int)] = True
            glass = near & (points[:, 3] == WINDOW_CODE) & (points[:, 2] < PARAPET_M[0])
            sills = [seen[:, row] | seen[:, row + 1] for row in range(int(PARAPET_M[0] / 0.10), 12)]
            if (len(np.unique((along[glass] / ALONG_M).astype(int))) >= 0.5 * count
                    or min(max((b - a for a, b in _runs(~sill, 0)), default=0) for sill in sills) * ALONG_M > WAY_OUT_M):
                continue
            first, last = int(round(wall.start / ALONG_M)), int(round(wall.end / ALONG_M))
            hidden, solid = np.ones(count, dtype=bool), face.solid[first:last]
            begin, end = face.start + face.direction * (wall.start - (gap if side < 0 else 0.0)), face.start + face.direction * (wall.end + (gap if side > 0 else 0.0))
            faces.append(replace(face, start=begin, end=end, solid=np.concatenate((hidden, solid) if side < 0 else (solid, hidden))))
            walls[index] = replace(wall, face=len(faces) - 1, start=0.0, end=wall.end - wall.start + gap)
    return replace(scan, faces=faces, walls=walls)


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


def doors_behind(rejected: list[Any], measured: list[Any], openings: list[Any], upm: float) -> list[Any]:
    """The doors and passages of ``measured`` (found in the walls before the 3D refinement) that gave way to a refined window which
    is none (``rejected``): without them their place would stay open.  Not where one of ``openings`` stands now."""
    def meet(door: Any, other: Any) -> bool:
        axis = np.array([math.cos(door.axis_angle), math.sin(door.axis_angle)])
        relative = (np.asarray(other.center, dtype=float) - np.asarray(door.center, dtype=float)) / upm
        return (abs(math.cos(door.axis_angle - other.axis_angle)) > 0.9 and abs(float(relative @ (-axis[1], axis[0]))) <= WALL_DEPTH_M
                and abs(float(relative @ axis)) < (float(door.width) + float(other.width)) / upm / 2 - 0.10)

    return [door for door in measured if door.kind != "WINDOW" and door.evidence.startswith("scan-") and door.width >= SMALLEST_REFINED_M[0] * upm
            and any(meet(door, window) for window in rejected) and not any(meet(door, other) for other in openings)]


def refined_windows(scan: ScanWalls, refined: list[Any], others: list[Any], outside: np.ndarray, grid: Any, upm: float) -> list[Any]:
    """The windows of the 3D refinement in outer walls where no pane was read: plants or a curtain fill the glass, or half of
    the frame is called wall.  ``others`` are the openings already drawn, ``outside`` the ground of the outdoor scans."""
    from samcloud.scan_cad.levels import on_mask

    if not len(scan.ceiling):
        return []
    rooms = cKDTree(scan.ceiling[:, :2])

    def in_room(place: np.ndarray) -> bool:
        return bool(rooms.query(place)[0] <= 0.40) and not on_mask(outside, grid, place, upm)

    def taken(centre: np.ndarray, axis: np.ndarray, width: float, others: list[Any]) -> bool:
        for other in others:
            relative = np.asarray(other.center, dtype=float) / upm - centre
            if abs(float(relative @ (-axis[1], axis[0]))) <= WALL_DEPTH_M and abs(float(relative @ axis)) < (width + float(other.width) / upm) / 2 - 0.10:
                return True
        return False

    def across_a_front(centre: np.ndarray, axis: np.ndarray, width: float) -> bool:
        """The frame at the end of a glazed front, or one of its posts, seen from the side: the front runs through the opening.  A
        window of the room that reaches into the front with less than a quarter of its width is a corner window."""
        normal = np.asarray((-axis[1], axis[0]))
        corner = min(rooms.query(centre + side * 0.80 * normal)[0] for side in (-1, 1)) <= 0.25
        for wall in scan.walls:
            face = scan.faces[wall.face]
            if wall.exterior and wall.evidence.startswith("glazing") and abs(float(face.direction @ axis)) < 0.1:
                relative = centre - face.start
                inside = width / 2 - abs(float(relative @ face.facing) + wall.thickness / 2)
                if inside > (min(wall.thickness / 2 + HOST_M, width / 4) if corner else 0.0) and wall.start - MAX_POST_M <= float(relative @ face.direction) <= wall.end + MAX_POST_M:
                    return True
        return False

    def off_wall(opening: Any) -> float:
        """Distance of the window from the middle of the measured wall it stands in, inf without one: the points of a free-standing
        frame, a shelf or the far side of a shaft belong to no wall."""
        centre, width = np.asarray(opening.center, dtype=float) / upm, float(opening.width) / upm
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        found = math.inf
        for wall in scan.walls:
            face = scan.faces[wall.face]
            if abs(float(face.direction @ axis)) < 0.995:
                continue
            relative = centre - face.start + face.facing * wall.thickness / 2
            along, across = float(relative @ face.direction), abs(float(relative @ face.facing))
            if wall.start - FRAME_RUN_M <= along + width / 2 and along - width / 2 <= wall.end + FRAME_RUN_M and across <= wall.thickness / 2 + HOST_M:
                found = min(found, across)
        return found

    def is_window(opening: Any) -> bool:
        centre, width = np.asarray(opening.center, dtype=float) / upm, float(opening.width) / upm
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        if width < SMALLEST_REFINED_M[0] or opening.head_m - opening.sill_m < SMALLEST_REFINED_M[1] or taken(centre, axis, width, others) or across_a_front(centre, axis, width):
            return False
        relative = scan.frames[:, :2] - centre
        inside = ((np.abs(relative @ axis) < width / 2) & (np.abs(relative @ (-axis[1], axis[0])) < WALL_DEPTH_M)
                  & (scan.frames[:, 2] > opening.sill_m) & (scan.frames[:, 2] < opening.head_m))
        frame = scan.frames[inside & (scan.frames[:, 3] == WINDOW_CODE), :2]
        if not len(frame) or len(frame) < REFINED_SHARE * inside.sum():
            return False
        for face in scan.faces:  # the wall face of the room beside the window
            depth = float((face.start - centre) @ face.facing)
            if face.outdoor or abs(float(face.direction @ axis)) < 0.995 or abs(depth) > WALL_DEPTH_M:
                continue
            ends = sorted(float((end - centre) @ axis) for end in (face.start, face.end))
            if ends[1] < -width / 2 - FRAME_RUN_M or ends[0] > width / 2 + FRAME_RUN_M:
                continue
            on_face = centre + face.facing * depth
            behind = [on_face - face.facing * (float(opening.wall_thickness) / upm + step) for step in (0.45, 0.80)]  # near: a curtain hangs in the room
            if (in_room(on_face + face.facing * 0.80) and not any(map(in_room, behind))
                    and float(np.median((face.start - frame) @ face.facing)) >= MIN_SETBACK_M):
                return True
        return False

    accepted: list[Any] = []
    for opening in sorted((item for item in refined if item.kind == "WINDOW" and item.sill_m is not None and item.head_m is not None), key=off_wall):
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        if (math.isfinite(off_wall(opening)) and is_window(opening)
                and not taken(np.asarray(opening.center, dtype=float) / upm, axis, float(opening.width) / upm, accepted)):
            accepted.append(opening)  # the one in the wall counts, not its echo in front of it
    return [opening for opening in refined if any(opening is item for item in accepted)]
