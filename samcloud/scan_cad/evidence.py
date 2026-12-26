# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Which walls of a laser scan are proven by the points: over their length and height, down to the floor, and only once.

A face needs little surface to be found (a lintel or a parapet is enough), so boards on a roof slope, the edge of a canopy, the
underside of a stair or the front of a built-in end up as walls too.  Heights are metres above the storey floor."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union

from samcloud.scan_cad.walls import ALONG_M, ASSUMED_THICKNESS, HEIGHT_M, KNEE_M, ScanWall, ScanWalls, wall_band

BAND_M = 0.07  # noise of a surface beside the wall body
HIGH_M = 2.0  # looked at up to here: above it lintels, ducts and cable trays
LOW_M = 1.0
PROVEN = 0.45  # share of the height and length of a wall seen from one side only that has to show surface
HANGING = 0.25  # less than this share below LOW_M ...
FLOOR_SEEN = 0.5  # ... while the floor goes on under the wall: it hangs, nothing stands there
GOES_ON_M = 0.80  # the wall goes on in line beyond its end: a gate or a wide passage below a lintel, or a part that was hidden
DOUBLED = 0.8  # share of an object inside a column that makes it the same thing
SOLID_M = 1.0  # a closed surface this high below the ceiling is a wall, whatever stands before its lower part; fascias and beams are lower
CLOSED = 0.9
FRAMED = 0.08  # share of door and window surface: three posts and a rail
PASSAGE_M = 4.0
BEHIND_M = 0.30  # a front this close before a wall is its cladding or its second reading
RAILING_M = 1.3  # above the treads: higher than any railing
ABOVE_STAIR = 0.35


def _near(points: np.ndarray, start: np.ndarray, axis: np.ndarray, length: float, half: float) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``points`` (sorted by x) beside the line and their place along it."""
    end = start + axis * length
    first, last = np.searchsorted(points[:, 0], (min(start[0], end[0]) - half, max(start[0], end[0]) + half))
    relative = points[first:last, :2] - start
    along = relative @ axis
    inside = (along >= 0) & (along < length) & (np.abs(relative @ np.asarray((-axis[1], axis[0]))) <= half)
    return np.flatnonzero(inside) + first, along[inside]


def _share(along: np.ndarray, height: np.ndarray, length: float, low: float, high: float) -> float:
    rows, columns = int(round((high - low) / HEIGHT_M)), max(1, int(length / ALONG_M))
    if rows < 1:
        return 1.0
    row = np.floor((height - low) / HEIGHT_M).astype(int)
    keep = (row >= 0) & (row < rows)
    return len(np.unique(np.minimum(along[keep] / ALONG_M, columns - 1).astype(int) * rows + row[keep])) / (rows * columns)


def _middle(scan: ScanWalls, wall: ScanWall) -> tuple[np.ndarray, np.ndarray, float]:
    face = scan.faces[wall.face]
    return face.start + face.direction * wall.start - face.facing * wall.thickness / 2, face.direction, wall.end - wall.start


def unproven_walls(scan: ScanWalls) -> dict[int, str]:
    """Index in ``scan.walls`` -> why no wall stands there: ``hanging`` | ``unseen`` | ``doubled``.  Glass is judged by its panes, not here."""
    frames, floor, ceiling = (points[np.argsort(points[:, 0])] for points in (scan.frames, scan.floor, scan.ceiling))
    found: dict[int, str] = {}
    framed: set[int] = set()
    if not len(frames):
        return found
    lines = [_middle(scan, wall) for wall in scan.walls]
    for index, wall in enumerate(scan.walls):
        if wall.evidence.startswith("glazing") or scan.faces[wall.face].length <= 0 or wall.evidence == "arc":
            continue
        start, axis, length = lines[index]
        rows, along = _near(frames, start, axis, length, wall.thickness / 2 + BAND_M)
        over, _ = _near(ceiling, start, axis, length, wall.thickness / 2 + 0.5)
        whole = min(float(np.median(ceiling[over, 2])) - 0.1, float(frames[:, 2].max())) if len(over) else HIGH_M
        top = min(HIGH_M, whole)
        height = frames[rows, 2]
        if top >= KNEE_M:
            on_floor, at = _near(floor, start, axis, length, max(wall.thickness / 2 - 0.03, 0.02))
            seen = len(np.unique((at / ALONG_M).astype(int))) / max(1, int(length / ALONG_M))
            if top > LOW_M + HEIGHT_M and seen >= FLOOR_SEEN and _share(along, height, length, 0.2, LOW_M) < HANGING:
                found[index] = "hanging"
            elif wall.evidence in ("one-sided", "sheet") and max(_share(along, height, length, 0.2, upto) for upto in (top, whole)) < PROVEN \
                    and (whole < 2 * SOLID_M or _share(along, height, length, whole - SOLID_M, whole) < CLOSED):
                found[index] = "unseen"  # nor above lockers, boards or the landing of a stair that stand before it
            leaf = np.isin(frames[rows, 3], (103, 104))
            if all(_share(along[leaf & half] % (length / 2), height[leaf & half], length / 2, 0.2, top) >= FRAMED for half in (along < length / 2, along >= length / 2)):
                framed.add(index)  # in both halves: not a window that ends there
        if index not in found and wall.evidence == "one-sided" and _stands_before_another(scan, index, lines):
            found[index] = "doubled"
    return {index: why for index, why in found.items() if why == "doubled" or not _held(scan, lines, index, found, index in framed)}


def _held(scan: ScanWalls, lines: list[tuple[np.ndarray, np.ndarray, float]], index: int, found: dict[int, str], framed: bool) -> bool:
    """A proven wall holds it at both ends: the wall over a gate or a passage, or a part hidden behind furniture.  It goes on in line
    or crosses; an outer wall goes on in line at one end at least (the front beam of a canopy hangs between two crossing walls) or
    is ``framed``: posts and leaves of doors stand in it."""
    start, axis, length = lines[index]
    normal, sides, crossed = np.asarray((-axis[1], axis[0])), set(), set()
    for other, (first, direction, size) in enumerate(lines):
        if other in found:
            continue
        if abs(float(direction @ axis)) < 0.996:
            if length <= PASSAGE_M or found[index] == "unseen":
                line = LineString([first, first + direction * size])
                reach = scan.walls[other].thickness / 2 + 0.10
                crossed |= {side for side, tip in (("start", start), ("end", start + axis * length)) if line.distance(Point(tip)) <= reach}
            continue
        ends = np.asarray([first, first + direction * size]) - start
        if np.abs(ends @ normal).max() <= 0.15:
            low, high = sorted((ends @ axis).tolist())
            sides |= {side for side, gap in (("start", -high), ("end", low - length)) if -GOES_ON_M <= gap <= GOES_ON_M and high - low >= GOES_ON_M}
    return len(sides | crossed) == 2 and (bool(sides) or framed or not scan.walls[index].exterior)


def _stands_before_another(scan: ScanWalls, index: int, lines: list[tuple[np.ndarray, np.ndarray, float]]) -> bool:
    """Seen from the same side a wall stands right behind this front over most of its length."""
    wall = scan.walls[index]
    face = scan.faces[wall.face]
    start, axis, length = lines[index]
    covered = np.zeros(max(1, int(length / ALONG_M)), dtype=bool)
    for other, (first, direction, size) in enumerate(lines):
        behind = scan.walls[other]
        if other == index or behind.face == wall.face or abs(float(direction @ axis)) < 0.996 or size < length or behind.evidence in ASSUMED_THICKNESS - {"sheet"} and size < 1.5 * length:
            continue
        facing = scan.faces[behind.face]
        surface = float((facing.start - face.start) @ face.facing)  # of the wall behind, on the side this front is seen from
        if float(facing.facing @ face.facing) < 0:
            surface += behind.thickness
        if not -BEHIND_M - 1e-6 <= surface <= -0.02:
            continue
        low, high = sorted(float((point - start) @ axis) for point in (first, first + direction * size))
        covered[max(0, int(low / ALONG_M)):max(0, int(math.ceil(high / ALONG_M)))] = True
    return bool(covered.mean() >= 0.7)


def without_unproven_walls(scan: ScanWalls) -> ScanWalls:
    from dataclasses import replace

    unproven = unproven_walls(scan)
    return replace(scan, walls=[wall for index, wall in enumerate(scan.walls) if index not in unproven]) if unproven else scan


def columns_once(plan: Any) -> int:
    """Remove from ``plan`` the columns that stand in a larger column and the furniture (a pier or a chimney recognised as an object)
    that is one of the columns; returns how many."""
    def outline(ring: Any) -> Polygon:
        return Polygon(np.asarray(ring, dtype=float)).buffer(0) if ring is not None and len(ring) >= 3 else Polygon()

    kept: list[tuple[Any, Polygon]] = []
    for column in sorted(plan.columns, key=lambda item: -outline(item.get("footprint")).area):
        body = outline(column.get("footprint"))
        if body.is_empty or all(body.intersection(other).area < DOUBLED * body.area for _, other in kept):
            kept.append((column, body))
    bodies = [body for _, body in kept if not body.is_empty]
    chosen = {id(column) for column, _ in kept}
    before = len(plan.columns) + len(plan.furniture)
    plan.columns = [column for column in plan.columns if id(column) in chosen]
    plan.furniture = [item for item in plan.furniture if (shape := outline(item.footprint)).is_empty or all(shape.intersection(body).area < DOUBLED * shape.area for body in bodies)]
    return before - len(plan.columns) - len(plan.furniture)


def _hangs(along: np.ndarray, height: np.ndarray, length: float) -> bool:
    """Whether a surface over the treads has no foot over half of its length: clothes, a board, a blind, and no wall."""
    columns = max(1, int(round(length / 0.10)))
    column = np.minimum((along * columns / length).astype(int), columns - 1)
    shown = np.zeros((columns, 20), dtype=int)
    keep = (height > HEIGHT_M) & (height < 19 * HEIGHT_M)  # the lowest step is the tread itself
    np.add.at(shown, (column[keep], (height[keep] / HEIGHT_M).astype(int)), 1)
    seen = shown >= 3
    return bool(((np.where(seen.any(axis=1), seen.argmax(axis=1), 0) * HEIGHT_M) > STANDS_M).mean() >= 0.5)


def walls_end_below_stairs(plan: Any, frames: np.ndarray) -> int:
    """Mark on every flight of ``plan`` (:class:`samcloud.bim.plan_model.BuildingPlan`) where walls end at its underside
    (``stair["walls_end_below"]``: outlines and plane in plan units); returns the number of flights with such walls.

    Not where the points show the wall above the flight as well, higher than a railing: there a wall stands beside or on the stair."""
    from samcloud.bim.scene_builder import _without_holes

    upm = float(plan.units_per_metre)
    frames, marked = frames[np.argsort(frames[:, 0])], 0
    for stair in plan.stairs or []:
        footprint = Polygon(np.asarray(stair["footprint"], dtype=float) / upm).buffer(0)
        if footprint.is_empty or not stair.get("tread_depth_m"):
            continue
        turn = math.radians(float(stair["direction_deg"]))
        axis, foot = np.asarray((math.cos(turn), math.sin(turn))), np.asarray(stair["start"], dtype=float) / upm
        slope, base = float(stair["riser_height_m"]) / float(stair["tread_depth_m"]), (float(stair["from_z"]) - plan.floor_z) / upm
        steps = [Polygon(np.asarray(ring, dtype=float) / upm).buffer(0) for ring in stair.get("treads") or []]  # a stair that turns: step by step
        riser = float(stair["riser_height_m"])

        def tread_at(xy: np.ndarray) -> np.ndarray:
            if not steps:
                return base + ((xy - foot) @ axis) * slope
            return base + riser * (1 + np.argmin([shapely.distance(step, shapely.points(xy)) for step in steps], axis=0))

        ceiling = (plan.ceiling_z - plan.floor_z) / upm if plan.ceiling_z else HIGH_M
        highest = min(float(frames[:, 2].max()), max(ceiling, HIGH_M)) - 0.1 if len(frames) else 0.0
        real, crossing = [], False
        for wall in plan.walls:
            line = LineString(np.asarray(wall.centreline, dtype=float) / upm)
            band = line.buffer(wall.thickness_m / 2, cap_style=2)
            inside = band.intersection(footprint.buffer(-0.05, join_style=2))
            if inside.area < 1e-3:
                continue
            crossing = True
            part = line.intersection(footprint)
            if part.geom_type != "LineString" or part.length < 0.15:
                continue
            a, b = (np.asarray(point) for point in (part.coords[0], part.coords[-1]))
            rows, along = _near(frames, a, (b - a) / part.length, part.length, wall.thickness_m / 2 + BAND_M)
            tread = tread_at(frames[rows, :2])
            columns = max(1, int(part.length / ALONG_M))
            middles = a + np.outer((np.arange(columns) + 0.5) * ALONG_M, (b - a) / part.length)
            space = np.maximum(highest - (tread_at(middles) + RAILING_M), 0.0)
            if (space >= 2 * HEIGHT_M).mean() < 0.3:
                continue  # nothing to look at above the flight
            above = (frames[rows, 2] > tread + RAILING_M) & (frames[rows, 2] < highest)
            cells = len(np.unique(np.minimum(along[above] / ALONG_M, columns - 1).astype(int) * 1000 + (frames[rows, 2][above] / HEIGHT_M).astype(int)))
            if cells >= ABOVE_STAIR * float(space.sum()) / HEIGHT_M and not _hangs(along, frames[rows, 2] - tread, part.length):
                # only as deep as it was seen: the assumed thickness of a wall seen from one side does not reach into the flight
                way = (b - a) / part.length
                across = np.asarray((-way[1], way[0]))
                near, far = np.percentile((frames[rows, :2][above] - a) @ across, (2, 98)) + (-0.03, 0.03)
                skin = Polygon([a - way + across * near, b + way + across * near, b + way + across * far, a - way + across * far])
                real.append(skin.intersection(band.buffer(0.02, join_style=2)))
        if not crossing:
            continue
        clear = footprint.difference(unary_union(real)) if real else footprint

        def under(region: Any, plane: list[float]) -> dict[str, Any]:
            whole = [piece for part in getattr(region, "geoms", [region]) if isinstance(part, Polygon) for piece in _without_holes(part) if piece.area > 0.01]
            return {"outlines": [[[float(x) * upm, float(y) * upm] for x, y in piece.exterior.coords[:-1]] for piece in whole], "plane": plane}

        marked += 1
        if steps:
            waist = float(stair.get("waist_m") or 0.18)
            stair["walls_end_below"] = [under(clear.intersection(step), [0.0, 0.0, float(plan.floor_z) + max(base, base + k * riser - waist) * upm]) for k, step in enumerate(steps)]
            continue
        drop = float(stair.get("waist_m") or 0.18) * math.hypot(1.0, slope)
        a, b = float(slope * axis[0]), float(slope * axis[1])
        stair["walls_end_below"] = under(clear, [a, b, float(plan.floor_z) + (base - drop - slope * float(foot @ axis)) * upm])
    return marked


FIRST_STEP_M = (-0.30, -0.10)  # height of the tread below the storey floor where a stair arrives
WELL_M = 1.2  # walls this far down such a stair stand in its opening, with nothing below them to stand on
STANDS_M = 0.35  # surface from here on down to the floor: the wall stands; higher up things hide its foot
STUB_M = 0.30  # what is left of a wall beside the opening, if it is no shorter
STUB_LONG_M = 1.0
CARRIED = 0.6
LINTEL_M = 1.8  # surface from this height up only: the wall above a door at the head of the stair


def stair_heads(source: Any, frame: Any, floor_z: float, floor: np.ndarray) -> list[Polygon]:
    """Openings where a stair arrives from the storey below: its width, ``WELL_M`` down from the floor's edge (plan metres)."""
    from scipy import ndimage

    from samcloud.dxf.las_source import iter_source_chunks

    parts = [np.zeros((0, 2))]
    for chunk in iter_source_chunks(source, 5_000_000):
        local = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[np.isin(np.asarray(chunk.classification), (102, 105))])
        height = local[:, 2] - floor_z
        parts.append(np.unique(np.floor(local[(height >= FIRST_STEP_M[0]) & (height <= FIRST_STEP_M[1]), :2] / 0.03).astype(np.int64), axis=0) * 0.03 + 0.015)
    cells = np.vstack(parts)
    if not len(cells) or not len(floor):
        return []
    low = cells.min(axis=0) - 0.3
    grid = np.zeros(tuple(((cells.max(axis=0) - low) / 0.03).astype(int) + 11), dtype=bool)
    grid[tuple(np.floor((cells - low) / 0.03).astype(int).T)] = True
    labels, number = ndimage.label(ndimage.binary_opening(ndimage.binary_closing(grid, np.ones((3, 3))), np.ones((5, 5))))
    heads = []
    for label in range(1, number + 1):
        step = MultiPoint(low + (np.argwhere(labels == label) + 0.5) * 0.03).minimum_rotated_rectangle.buffer(0.015, join_style=2)
        corners = np.asarray(step.exterior.coords)[:4] if isinstance(step, Polygon) else np.zeros((0, 2))
        if len(corners) < 4:
            continue
        sides = np.roll(corners, -1, axis=0) - corners
        sizes = np.hypot(*sides.T)
        wide = int(sizes.argmax())
        going, width = sizes[(wide + 1) % 4], sizes[wide]
        if not (0.15 <= going <= 0.45 and 0.6 <= width <= 3.0 and (labels == label).sum() * 0.03**2 >= 0.6 * going * width):
            continue  # no tread: a sunken floor, a sill
        across = sides[wide] / width
        down, middle = np.asarray((-across[1], across[0])), corners.mean(axis=0)
        relative = floor - middle
        beside = np.abs(relative @ across) <= width / 2 - 0.1
        near = [int((beside & (relative @ way > going / 2 - 0.03) & (relative @ way < going / 2 + 0.4)).sum()) for way in (down, -down)]
        if max(near) < 20 or max(near) < 3 * min(near):
            continue  # floor on one side of it, the opening on the other
        down = down if near[0] < near[1] else -down
        edge = middle - down * going / 2
        heads.append(Polygon([edge - across * width / 2, edge + across * width / 2, edge + across * width / 2 + down * WELL_M, edge - across * width / 2 + down * WELL_M]))
    return heads


def carried_share(frames: np.ndarray, start: np.ndarray, axis: np.ndarray, length: float, thickness: float) -> float:
    """Share of the length of a wall with surface on it; ``frames`` sorted by x."""
    columns = max(1, int(round(length / 0.05)))
    _, along = _near(frames, start, axis, length, thickness / 2 + BAND_M)
    return len(np.unique(np.minimum((along * columns / length).astype(int), columns - 1))) / columns


def without_stubs(scan: ScanWalls) -> ScanWalls:
    """``scan`` without the short walls seen from one side that points do not carry over their length: the tooth of a panelling
    makes a stub three times as long as itself."""
    from dataclasses import replace

    frames, kept = scan.frames[np.argsort(scan.frames[:, 0])], []
    for wall in scan.walls:
        line = _middle(scan, wall)
        if wall.evidence != "one-sided" or not 0 < line[2] < STUB_LONG_M or carried_share(frames, *line, wall.thickness) >= CARRIED:
            kept.append(wall)
    return replace(scan, walls=kept)


def walls_at_stair_heads(scan: ScanWalls, heads: list[Polygon]) -> ScanWalls:
    """Walls across the opening of a stair, reduced to the width over which points show them standing on the floor's edge.

    Nobody walks through a wall: a leaf that stands open, a board or a blind over the flight gives a face, but no wall."""
    from dataclasses import replace

    if not heads:
        return scan
    column = 0.10
    frames, kept = scan.frames[np.argsort(scan.frames[:, 0])], []
    for wall in scan.walls:
        start, axis, length = _middle(scan, wall)
        line = LineString([start, start + axis * length])
        free = np.zeros(max(1, int(round(length / column))), dtype=bool)
        for head in heads:
            across = np.asarray(head.exterior.coords[1]) - np.asarray(head.exterior.coords[0])
            part = line.intersection(head.buffer(-0.05, join_style=2))
            if part.is_empty or part.geom_type != "LineString" or abs(float(axis @ across)) < 0.9 * np.hypot(*across) or part.length < 0.3:
                continue  # beside the stair
            rows, along = _near(frames, start, axis, length, wall.thickness / 2 + BAND_M)
            tall = np.zeros((len(free), int(frames[:, 2].max(initial=0.0) / HEIGHT_M) + 1), dtype=int)
            np.add.at(tall, (np.minimum((along / column).astype(int), len(free) - 1), (frames[rows, 2] / HEIGHT_M).astype(int)), 1)
            shown = tall[:, 1:] >= 3  # the lowest step is the floor itself
            lowest = np.where(shown.any(axis=1), (shown.argmax(axis=1) + 1) * HEIGHT_M, 0.5 * (STANDS_M + LINTEL_M))
            middles = (np.arange(len(free)) + 0.5) * length / len(free)
            inside = np.abs(middles - (Point(part.coords[0]).distance(Point(start)) + Point(part.coords[-1]).distance(Point(start))) / 2) <= part.length / 2
            loose = inside & (lowest > STANDS_M) & (lowest < LINTEL_M)
            if loose.sum() >= 0.5 * inside.sum():
                free |= loose
        if not free.any():
            kept.append(wall)
            continue
        edges = np.flatnonzero(np.diff(np.r_[1, free.astype(int), 1]))
        step = length / len(free)
        kept += [replace(wall, start=wall.start + first * step, end=wall.start + last * step) for first, last in zip(edges[::2], edges[1::2]) if (last - first) * step >= STUB_M]
    return replace(scan, walls=kept)
