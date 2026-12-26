# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Which walls of a laser scan do the points refute: free view through them, the floor seen where they would stand, or the same wall twice.

A face needs little surface to be found (a lintel or a parapet is enough), so boards on a roof slope, the edge of a canopy, the
underside of a stair or the front of a built-in end up as walls too.  Points that are missing refute nothing: a wall may be hidden,
not scanned or made of glass, and it may close a room.  Heights are metres above the storey floor."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union

from samcloud.scan_cad.walls import ALONG_M, ASSUMED_THICKNESS, HEIGHT_M, ScanWall, ScanWalls, wall_band

BAND_M = 0.07  # noise of a surface beside the wall body
HIGH_M = 2.0  # height of a storey whose ceiling is not known
LOW_M = 1.0
SURFACE = 0.45  # a wall with surface on more than this share of its height and length is not refuted by the view through its gaps
SEEN_THROUGH = 0.40  # share of its height and length that laser rays cross without meeting anything
STATIONS = 2  # one scanner alone may be registered badly
UPRIGHT = 4  # steps of HEIGHT_M that ceiling points cover in one column: steeper than any roof
RAYS = 2  # that cross a cell of the raster
COLUMN_M = 0.10  # raster of the view through a wall, HEIGHT_M high
CLEAR_M = 0.15  # a ray crosses only when it starts and ends this far from the wall body
OPEN_ABOVE = 0.8  # share of the length over which the room goes on above a low wall ...
CLOSED_BELOW = 0.7  # ... that then has to be closed itself, like a parapet
HANGING = 0.25  # less than this share below LOW_M ...
FLOOR_SEEN = 0.5  # ... while the floor goes on under the wall: it hangs, nothing stands there
SILL_M = 1.3
SLOPE_M = 1.5  # ceiling lower than this: under a slope, nobody walks from the room to a terrace there
PASSABLE_M = 0.60  # a narrower gap below a lintel is no passage
STRIP_M = 0.45  # a fascia or a lintel is lower; a wall whose lower part is hidden shows more
GOES_ON_M = 0.80  # the wall goes on in line beyond its end: a gate or a wide passage below a lintel, or a part that was hidden
DOUBLED = 0.8  # share of an object inside a column that makes it the same thing
FRAMED = 0.08  # share of door and window surface: three posts and a rail
PASSAGE_M = 4.0
BEHIND_M = 0.30  # a front this close before a wall is its cladding or its second reading
SAME_PLANE_M = 0.04
SAME_SHEET = 0.6
SHEET_LENGTH_M = 1.0  # a person before a wall is narrower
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


def _seen_through(rays: np.ndarray, start: np.ndarray, axis: np.ndarray, columns: int, rows: int, clear: float) -> tuple[np.ndarray, int]:
    """Cells of the wall raster (columns along it, rows up from the floor) that rays cross, and from how many scanners."""
    cells = np.zeros((columns, rows), dtype=int)
    if not len(rays):
        return cells > 0, 0
    normal = np.asarray((-axis[1], axis[0]))
    here, there = (rays[:, :2] - start) @ normal, (rays[:, 3:5] - start) @ normal
    crossing = np.flatnonzero((here * there < 0) & (np.abs(here) > clear) & (np.abs(there) > clear))
    part = here[crossing] / (here[crossing] - there[crossing])
    at = rays[crossing, :3] + part[:, None] * (rays[crossing, 3:] - rays[crossing, :3])
    cell = np.floor(np.column_stack(((at[:, :2] - start) @ axis / COLUMN_M, at[:, 2] / HEIGHT_M))).astype(int)
    inside = (cell >= 0).all(axis=1) & (cell[:, 0] < columns) & (cell[:, 1] < rows)
    np.add.at(cells, tuple(cell[inside].T), 1)
    return cells >= RAYS, len(np.unique(np.round(rays[crossing[inside], :3], 1), axis=0))


def _why_refuted(
    surface: np.ndarray, through: np.ndarray, stations: int, floor: np.ndarray, bottom: np.ndarray, slope: np.ndarray, weak: bool, exterior: bool,
) -> str | None:
    """``surface`` / ``through``: raster (columns, rows of HEIGHT_M up to the ceiling) of what was measured on the wall and where rays
    cross it; ``floor``: columns with floor inside the wall body; ``bottom``: lowest surface per column; ``slope``: ceiling at that height;
    ``weak``: seen from one side only."""
    rows = surface.shape[1]
    if rows < 4:
        return None
    low = min(int(LOW_M / HEIGHT_M), rows - 2)
    posts = np.flatnonzero(surface[:, 1:].mean(axis=1) >= 0.7)
    if len(posts) and posts[-1] - posts[0] >= 0.7 * len(surface) and surface[:, 0].mean() >= 0.7:
        return None  # posts at both ends and a sill: the view goes through glass
    rails = np.flatnonzero(surface.mean(axis=0) >= 0.7)
    if exterior and len(rails) and rails[0] * HEIGHT_M <= SILL_M and np.diff(rails).max(initial=0) >= 3:
        return None  # sill and head of a window in the front
    if np.nanmax(bottom, initial=0.0) - np.nanmin(bottom, initial=9.0) >= 0.3 and slope.mean() >= 0.5:
        return None  # it stands on the roof below it, like the cheek of a dormer: the view goes on under the slope
    if floor.mean() >= FLOOR_SEEN and surface[:, 1:low].mean() < HANGING:
        open_below = stations >= STATIONS and (through & ~surface)[:, 1:low + 1].any(axis=1).mean() >= 0.5
        shown = surface[surface.any(axis=1)]
        ends = rows - 1 - shown[:, ::-1].argmax(axis=1)
        thin = len(shown) and (np.median(shown.sum(axis=1)) * HEIGHT_M < STRIP_M or np.median(ends) < rows - 3)  # a fascia, or a board that ends below the ceiling as well
        if open_below or floor.mean() >= 0.9 and thin:
            return "hanging"
    if not weak or stations < STATIONS:
        return None
    closed = np.flatnonzero(surface.mean(axis=0) >= 0.5)
    top = int(closed[-1]) + 1 if len(closed) else 0
    if top and top + 1 < rows and through[:, top:top + 2].mean(axis=0).min() >= OPEN_ABOVE:  # the room goes on above it: a parapet, or stored things
        return "open" if surface[:, 1:top].mean() < CLOSED_BELOW else None
    return "open" if surface[:, 1:].mean() < SURFACE and (through & ~surface)[:, 1:].mean() >= SEEN_THROUGH else None


def refuted_walls(scan: ScanWalls) -> dict[int, str]:
    """Index in ``scan.walls`` -> why no wall stands there: ``hanging`` | ``open`` | ``indoors`` | ``doubled`` | ``railing``.  Glass is judged by its panes, not here."""
    frames, floor, ceiling, others = (points[np.argsort(points[:, 0])] for points in (scan.frames, scan.floor, scan.ceiling, scan.others))
    found: dict[int, str] = {}
    framed: set[int] = set()
    if not len(frames):
        return found
    lines = [_middle(scan, wall) for wall in scan.walls]
    for index, wall in enumerate(scan.walls):
        if wall.evidence.startswith("glazing") or scan.faces[wall.face].length <= 0 or wall.evidence == "arc":
            continue
        start, axis, length = lines[index]

        points, along = _near(frames, start, axis, length, wall.thickness / 2 + BAND_M)
        over, _ = _near(ceiling, start, axis, length, wall.thickness / 2 + 0.5)
        beside, above = _near(ceiling, start, axis, length, wall.thickness / 2 + 0.1)  # under a slope half a metre changes the height
        height = frames[points, 2]
        highest = beside if len(beside) >= 20 else over
        top = min(float(np.median(ceiling[highest, 2])), float(frames[:, 2].max())) if len(highest) else float(frames[:, 2].max())
        columns, rows = max(1, int(round(length / COLUMN_M))), int(round(top / HEIGHT_M))

        def raster(place: np.ndarray) -> np.ndarray:
            return np.minimum((place / COLUMN_M).astype(int), columns - 1)

        inside, there = _near(ceiling, start, axis, length, wall.thickness / 2 + BAND_M)
        face = np.zeros((columns, 40), dtype=bool)
        face[raster(there), np.clip((ceiling[inside, 2] / HEIGHT_M).astype(int), 0, 39)] = True
        lowest = face.argmax(axis=1)
        runs = np.logical_and.accumulate(face | (np.arange(40) < lowest[:, None]), axis=1).sum(axis=1)  # top of the unbroken part
        upright = face.any(axis=1) & (runs - lowest >= UPRIGHT)
        if upright.mean() >= 0.5:  # labelled as ceiling, but it stands: the boarding between two roofs of different height
            standing = upright[raster(there)]
            along, height = np.concatenate((along, there[standing])), np.concatenate((height, ceiling[inside[standing], 2]))
            rows = max(rows, int(np.median(runs[upright])))
            top = max(top, rows * HEIGHT_M)

        if rows > 0:
            same, place = _near(others, scan.faces[wall.face].start + axis * wall.start, axis, length, SAME_PLANE_M)
            spots = [len(np.unique((at / 0.03).astype(int) * 100 + (up / HEIGHT_M).astype(int))) for at, up in (
                (place[others[same, 3] == 107], others[same, 2][others[same, 3] == 107]), (along, height))]
            if wall.evidence == "sheet" and spots[0] > spots[1]:  # balusters with a few points called wall between them
                found[index] = "railing"
                continue
            same, place = (values[~np.isin(others[same, 3], (105, 107))] for values in (same, place))
            lower = np.zeros((columns, 40), dtype=bool)
            lower[raster(place), np.clip((others[same, 2] / HEIGHT_M).astype(int), 0, 39)] = True
            under = int(np.percentile(height, 5) / HEIGHT_M) if len(height) else 0
            if under and length >= SHEET_LENGTH_M and lower[:, :under].mean() >= SAME_SHEET:  # the lower part of the same sheet is called furniture; clothes or a chest below a sash are not one plane
                along, height = np.concatenate((along, place)), np.concatenate((height, others[same, 2]))
            tall = np.zeros((columns, rows + 3), dtype=int)  # under a slope the wall is higher at one end
            row = (height / HEIGHT_M).astype(int)
            np.add.at(tall, (raster(along[row < rows + 3]), row[row < rows + 3]), 1)
            tall = tall >= 3
            surface, bottom = tall[:, :rows], np.where(tall.any(axis=1), tall.argmax(axis=1) * HEIGHT_M, np.nan)
            on_floor, slope = np.zeros(columns, dtype=bool), np.zeros(columns, dtype=bool)
            on_floor[raster(_near(floor, start, axis, length, max(wall.thickness / 2 - 0.03, 0.02))[1])] = True
            place = raster(above)
            slope[place[np.abs(ceiling[beside, 2] - bottom[place]) <= 0.25]] = True
            weak = wall.evidence in ("one-sided", "sheet")
            if weak or on_floor.mean() >= FLOOR_SEEN:
                through, stations = _seen_through(scan.rays, start, axis, columns, rows, wall.thickness / 2 + CLEAR_M)
                why = _why_refuted(surface, through, stations, on_floor, bottom, slope, weak, wall.exterior)
                beyond = start + scan.faces[wall.face].facing * (wall.thickness / 2 + 0.25)
                if why is None and weak and wall.exterior and top < SLOPE_M and len(np.unique(raster(_near(floor, beyond, axis, length, 0.15)[1]))) >= OPEN_ABOVE * columns:
                    foot = surface[:, 1].mean()
                    if foot < 0.5:  # boards that stand on the floor below the slope part the room from the eaves
                        why = "indoors"  # the floor of the room goes on beyond it: what was seen from outdoors is the roof
                if why:
                    found[index] = why
        if index in found:
            leaf = np.concatenate((np.isin(frames[points, 3], (103, 104)), np.zeros(len(along) - len(points), dtype=bool)))
            if all(_share(along[leaf & half] % (length / 2), height[leaf & half], length / 2, 0.2, min(2.0, top)) >= FRAMED for half in (along < length / 2, along >= length / 2)):
                framed.add(index)  # in both halves: not a window that ends there
        elif wall.evidence == "one-sided" and _stands_before_another(scan, index, lines):
            found[index] = "doubled"
    return {index: why for index, why in found.items() if why in ("doubled", "railing") or not _held(scan, lines, index, found, index in framed)}


def _held(scan: ScanWalls, lines: list[tuple[np.ndarray, np.ndarray, float]], index: int, found: dict[int, str], framed: bool) -> bool:
    """A proven wall holds it at both ends: the wall over a gate or a passage, or a part hidden behind furniture.  It goes on in line
    or crosses; an outer wall goes on in line at one end at least (the front beam of a canopy hangs between two crossing walls) or
    is ``framed``: posts and leaves of doors stand in it."""
    start, axis, length = lines[index]
    if found[index] == "indoors" or found[index] == "hanging" and length < PASSABLE_M:
        return False
    normal, sides, crossed = np.asarray((-axis[1], axis[0])), set(), set()
    for other, (first, direction, size) in enumerate(lines):
        if other in found:
            continue
        if abs(float(direction @ axis)) < 0.996:
            if length <= PASSAGE_M or found[index] == "open":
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


def without_refuted_walls(scan: ScanWalls) -> ScanWalls:
    from dataclasses import replace

    refuted = refuted_walls(scan)
    return replace(scan, walls=[wall for index, wall in enumerate(scan.walls) if index not in refuted]) if refuted else scan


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


IN_FLIGHT = 0.7  # share of a piece of furniture over the outline of a flight that puts it in the flight
UNDER_FLIGHT = 0.4  # of its height that must fit below the flight at its middle: a wedge-shaped cupboard under a stair fills about half


def furniture_off_the_flights(plan: Any) -> int:
    """Remove from ``plan`` the furniture that stands in a flight (its steps were taken for an object); returns how many.

    What has room below the flight, a cupboard under the stair, stays."""
    upm, kept = float(plan.units_per_metre), []
    for item in plan.furniture:
        shape = Polygon(np.asarray(item.footprint, dtype=float)).buffer(0) if item.footprint is not None and len(item.footprint) >= 3 else Polygon()
        in_flight = False
        for stair in plan.stairs or []:
            if shape.is_empty or not stair.get("tread_depth_m") or shape.intersection(Polygon(np.asarray(stair["footprint"], dtype=float)).buffer(0)).area < IN_FLIGHT * shape.area:
                continue
            turn, slope = math.radians(float(stair["direction_deg"])), float(stair["riser_height_m"]) / float(stair["tread_depth_m"])
            run = float((np.asarray((shape.centroid.x, shape.centroid.y)) - np.asarray(stair["start"], dtype=float)) @ (math.cos(turn), math.sin(turn))) / upm
            bottom = float(item.z_min) if item.z_min is not None else float(plan.floor_z)
            height = (float(item.z_max) - bottom) / upm if item.z_max is not None else float(item.default_height_m or 0.8)
            underside = (float(stair["from_z"]) - bottom) / upm + run * slope - float(stair.get("waist_m") or 0.18) * math.hypot(1.0, slope)
            in_flight |= underside < UNDER_FLIGHT * height
        if not in_flight:
            kept.append(item)
    removed = len(plan.furniture) - len(kept)
    plan.furniture = kept
    return removed


def walls_end_below_stairs(plan: Any, frames: np.ndarray, storey: Any = None) -> int:
    """Mark on every flight of ``plan`` (:class:`samcloud.bim.plan_model.BuildingPlan`) where walls end at its underside
    (``stair["walls_end_below"]``: outlines and plane in plan units); returns the number of flights with such walls.

    Not where the points show the wall above the flight as well, higher than a railing: there a wall stands beside or on the stair.
    The walls below its landing end there too: ``frames`` stop at the ceiling of the storey, often right above a landing; what stands
    on it is looked up in ``storey`` (:class:`LevelPoints`), whose points reach the next floor."""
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
    if storey is not None and len(frames):
        higher = np.isin(storey.codes, (100, 103, 104)) & (storey.xyz[:, 2] > frames[:, 2].max())
        frames = np.vstack((frames[:, :3], storey.xyz[higher]))
        frames = frames[np.argsort(frames[:, 0])]
    for stair in plan.stairs or []:
        if (below := _under_landing(plan, stair, frames)) is not None:
            known = stair.get("walls_end_below") or []
            marked += not known
            stair["walls_end_below"] = [*(known if isinstance(known, list) else [known]), below]
    return marked


DOOR_GAP_M = 1.2  # widest door between two walls below a landing


def _under_landing(plan: Any, stair: dict[str, Any], frames: np.ndarray) -> dict[str, Any] | None:
    """The walls that carry the landing of ``stair``: seen below it, but not above it.  Where no point reaches higher than the landing, those
    whose own top is no higher than a railing on it; ``frames`` sorted by x."""
    landing = stair.get("landing") or {}
    if len(landing.get("outline") or ()) < 3 or not len(frames):
        return None
    upm = float(plan.units_per_metre)
    outline, top = Polygon(np.asarray(landing["outline"], dtype=float) / upm).buffer(0), (float(landing["z"]) - plan.floor_z) / upm
    highest = min(top + RAILING_M, float(frames[:, 2].max()))
    blind = highest < top + 2 * HEIGHT_M
    under, corners, others = [], [], []
    for wall in plan.walls:
        line = LineString(np.asarray(wall.centreline, dtype=float) / upm)
        band = line.buffer(wall.thickness_m / 2, cap_style=2)
        others.append(band)
        part = line.intersection(outline)
        if part.geom_type != "LineString" or part.length < 0.15:
            continue
        a, b = (np.asarray(point) for point in (part.coords[0], part.coords[-1]))
        rows, along = _near(frames, a, (b - a) / part.length, part.length, wall.thickness_m / 2 + BAND_M)
        height, columns = frames[rows, 2], max(1, int(part.length / ALONG_M))
        cell = np.minimum(along / ALONG_M, columns - 1).astype(int)

        def shown(low: float, high: float) -> float:
            return len(np.unique(cell[(height > low) & (height < high)])) / columns

        if shown(0.0, top) >= 0.5 and ((wall.height_m or math.inf) < top + RAILING_M if blind else shown(top + 0.05, highest) < 0.3):
            under.append(others.pop())
            corners.append(line.buffer(wall.thickness_m / 2, cap_style=3))  # as far as a wall reaches where it meets another one
    if not under:
        return None

    def joined(bands: list[Polygon]) -> Any:
        """With the corners where they meet and what closes the wall over a door between them."""
        return unary_union(bands).buffer(DOOR_GAP_M / 2, join_style=2).buffer(-DOOR_GAP_M / 2, join_style=2)

    ending = unary_union([joined(corners).buffer(0.03, join_style=2).difference(joined(others)), *under]).intersection(outline)
    outlines = [[[float(x) * upm, float(y) * upm] for x, y in piece.exterior.coords[:-1]]
                for piece in getattr(ending, "geoms", [ending]) if isinstance(piece, Polygon) and piece.area > 1e-3]
    return {"outlines": outlines, "plane": [0.0, 0.0, float(landing["z"]) - float(stair.get("waist_m") or 0.18) * upm]} if outlines else None


FIRST_STEP_M = (-0.30, -0.10)  # height of the tread below the storey floor where a stair arrives
WELL_M = 1.2  # walls this far down such a stair stand in its opening, with nothing below them to stand on
STANDS_M = 0.35  # surface from here on down to the floor: the wall stands; higher up things hide its foot
STUB_M = 0.30  # what is left of a wall beside the opening, if it is no shorter
STUB_LONG_M = 1.0
CARRIED = 0.6
PITCH = (0.4, 1.5)  # rise over run of a railing beside a flight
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


def without_railings(scan: ScanWalls) -> ScanWalls:
    """``scan`` without the parts of its walls that are the railing of a flight: a band clear of the floor and of the ceiling whose
    lower and upper edge both climb like the stair.  Nor is a surface a wall that hangs over the seen floor along its whole length
    on a lower edge climbing like a stair: what hides the foot of a real wall hides the floor before it as well."""
    from dataclasses import replace

    cell = 0.10
    frames, ground, kept = scan.frames[np.argsort(scan.frames[:, 0])], scan.floor[np.argsort(scan.floor[:, 0])], []
    for wall in scan.walls:
        start, axis, length = _middle(scan, wall)
        columns = max(1, int(round(length / cell)))
        rows, along = _near(frames, start, axis, length, wall.thickness / 2 + BAND_M)
        shown = np.zeros((columns, max(30, int(frames[:, 2].max(initial=0.0) / cell) + 1)), dtype=int)
        np.add.at(shown, (np.minimum((along * columns / max(length, 1e-9)).astype(int), columns - 1), np.maximum((frames[rows, 2] / cell).astype(int), 0)), 1)
        seen = shown >= 3
        seen[:, 0] = False  # the floor itself
        low, top = seen.argmax(axis=1) * cell, (seen.shape[1] - 1 - seen[:, ::-1].argmax(axis=1)) * cell
        hangs = np.flatnonzero(seen.any(axis=1) & (low > STANDS_M))
        if len(hangs) * cell >= 0.5 and len(hangs) >= 0.8 * columns:
            slope, base = np.polyfit(hangs * cell, low[hangs], 1)
            floor = np.zeros(columns, dtype=bool)
            floor[np.minimum((_near(ground, start, axis, length, wall.thickness / 2)[1] * columns / length).astype(int), columns - 1)] = True
            if PITCH[0] <= abs(slope) <= PITCH[1] and np.std(low[hangs] - slope * hangs * cell - base) <= 0.05 and floor[hangs].mean() >= 0.6:
                continue
        band = np.flatnonzero(seen.any(axis=1) & (low > STANDS_M) & (top < LINTEL_M))
        if len(band) * cell < 0.5 or len(band) < 0.7 * (band[-1] + 1 - band[0]):
            kept.append(wall)
            continue
        slopes = []
        for edge in (low, top):
            slope, base = np.polyfit(band * cell, edge[band], 1)
            slopes.append(slope if np.std(edge[band] - slope * band * cell - base) <= 0.12 else 0.0)
        if not (PITCH[0] <= abs(slopes[0]) <= PITCH[1] and abs(slopes[0] - slopes[1]) <= 0.3):
            kept.append(wall)
            continue
        step = length / columns
        kept += [replace(wall, start=wall.start + first * step, end=wall.start + last * step)
                 for first, last in ((0, band[0]), (band[-1] + 1, columns)) if (last - first) * step >= STUB_M]
    return replace(scan, walls=kept)


def without_open_floor(scan: ScanWalls, spans: Iterable[dict[str, Any]], upm: float) -> list[dict[str, Any]]:
    """``spans`` a wall is to be continued over, less the parts where the floor was seen to go through and no surface stands on it.

    What hides a wall hides the floor below it too; an opening up to the ceiling has no lintel and is no door, but no wall either."""
    column = 0.10
    frames, floor = scan.frames[np.argsort(scan.frames[:, 0])], scan.floor[np.argsort(scan.floor[:, 0])]
    result: list[dict[str, Any]] = []
    for span in spans:
        axis, length = np.asarray((math.cos(float(span["axis_angle"])), math.sin(float(span["axis_angle"])))), float(span["width"]) / upm
        start, half = np.asarray(span["center"], dtype=float)[:2] / upm - axis * length / 2, float(span.get("thickness") or 0.2 * upm) / upm / 2
        columns = max(1, int(round(length / column)))
        rows, along = _near(frames, start, axis, length, half + BAND_M)
        _, below = _near(floor, start, axis, length, max(half - 0.03, 0.03))
        surface, ground = (np.bincount(np.minimum((at * columns / length).astype(int), columns - 1), minlength=columns) for at in (along[frames[rows, 2] > STANDS_M], below))
        free = np.zeros(columns, dtype=bool)
        hits = np.flatnonzero((ground >= 2) & (surface < 3))
        for run in np.split(hits, np.flatnonzero(np.diff(hits) > 2) + 1):
            if len(run) and (run[-1] + 1 - run[0]) * column >= PASSABLE_M - 1e-6 and (surface[run[0]:run[-1] + 1] < 3).all():
                free[run[0]:run[-1] + 1] = True
        if not free.any():
            result.append(span)
            continue
        edges, step = np.flatnonzero(np.diff(np.r_[1, free.astype(int), 1])), length / columns
        result += [{**span, "center": tuple((start + axis * (first + last) / 2 * step) * upm), "width": (last - first) * step * upm}
                   for first, last in zip(edges[::2], edges[1::2]) if (last - first) * step >= STUB_M]
    return result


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
