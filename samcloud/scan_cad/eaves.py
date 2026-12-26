# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Attics whose roof comes down to the floor: the room ends on the straight line where the slope meets the floor, not where
stored things let the scanner see it, and the verge boards of the roof overhang are no walls.

Lengths are metres; ``height`` is metres above the storey floor."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.affinity import rotate
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from samcloud.scan_cad.walls import ScanWalls, wall_band

COLUMN_M = 0.25
SLOPE_HEIGHT_M = 1.5  # the part of the slope that is fitted; above it a dormer or a collar beam may start
RUN_M = 2.0  # how far up the slope, in plan
LOWEST_SEEN_M = 1.0  # a slope that ends higher ends on a knee wall or was not seen
SLOPE = (0.3, 3.0)  # rise per metre: 17 to 72 degrees
OFF_SLOPE_M, ON_SLOPE_SHARE = 0.12, 0.7
BIN_M = 0.10  # along a column: the roof is its highest surface, foil and boxes hang or stand below
SAME_EDGE_M, MAX_HOLE_M = 0.30, 3.0  # of the outermost roof points; between the columns may be a chimney, foil or stored boxes
GABLE_REACH_M = 1.0  # from the last column to the gable
MIN_EAVE_M = 2.5  # the underside of a stair is narrower ...
MIN_CLOSED_EAVE_M, ROOF_STOREY_M = 1.2, 1.4  # ... but beside a dormer a strip between two walls is roof, where a quarter of the ceiling is this low
KNEE_REACH_M = 0.75  # a room reaches this close to where the slope is SLOPE_HEIGHT_M high
OVERHANG_M = 0.80  # a verge board stands no further outside the gable


@dataclass(frozen=True, slots=True)
class Eave:
    """The roof meets the floor on the line ``at`` along the axis ``angle``, from ``low`` to ``high`` across it."""

    angle: float
    at: float
    knee: float  # where the slope is SLOPE_HEIGHT_M high
    seen: float  # the outermost roof point
    low: float
    high: float
    gables: tuple[bool, bool]  # a wall closes the slope at ``low`` and at ``high``


def _turned(points: np.ndarray, angle: float) -> np.ndarray:
    along = np.array([math.cos(angle), math.sin(angle)])
    return np.column_stack((points[:, :2] @ along, points[:, :2] @ (-along[1], along[0])))


def find_eaves(scan: ScanWalls, theta: float) -> list[Eave]:
    """Every stretch where a roof slope comes down to the floor along a plan axis with no wall in front of it."""
    ceiling, eaves = scan.ceiling, []
    if not len(ceiling):
        return eaves
    bands = [wall_band(scan.faces[wall.face], wall) for wall in scan.walls]
    tree = STRtree(bands) if bands else None
    roof_storey = float(np.percentile(ceiling[:, 2], 25)) < ROOF_STOREY_M
    for angle in (theta + quarter * math.pi / 2 for quarter in range(4)):
        along = np.array([math.cos(angle), math.sin(angle)])
        normal = np.array([-along[1], along[0]])
        low = ceiling[ceiling[:, 2] <= SLOPE_HEIGHT_M]
        place = _turned(low, angle)
        column = np.floor(place[:, 1] / COLUMN_M).astype(int)
        order = np.argsort(column, kind="stable")
        found = []  # column, eave, knee, seen
        for part in np.split(order, np.flatnonzero(np.diff(column[order])) + 1):
            if len(part) < 10:
                continue
            seen = float(place[part, 0].max())
            part = part[place[part, 0] >= seen - RUN_M]
            step = np.floor((seen - place[part, 0]) / BIN_M).astype(int)
            highest = part[np.lexsort((-low[part, 2], step))][np.unique(np.sort(step), return_index=True)[1]]
            t, height = place[highest, 0], low[highest, 2]
            if len(t) < 5 or height.min() > LOWEST_SEEN_M or np.ptp(height) < 0.4:
                continue
            fall, top = np.polyfit(t, height, 1)
            near = np.abs(top + fall * t - height) <= OFF_SLOPE_M
            if near.sum() >= 5:  # once more without a beam
                fall, top = np.polyfit(t[near], height[near], 1)
                near = np.abs(top + fall * t - height) <= OFF_SLOPE_M
            if near.mean() < ON_SLOPE_SHARE or not SLOPE[0] <= -fall <= SLOPE[1]:
                continue
            at, knee, across = -top / fall, (SLOPE_HEIGHT_M - top) / fall, (column[part[0]] + 0.5) * COLUMN_M
            way = LineString([along * (seen - BIN_M) + normal * across, along * max(at, seen) + normal * across])  # a partition further in is none
            if tree is not None and any(abs(float(scan.faces[scan.walls[j].face].direction @ along)) < 0.35 for j in tree.query(way, predicate="intersects")):
                continue  # a knee wall closes the room there
            found.append((across, at, knee, seen))
        groups: list[list[tuple[float, float, float, float]]] = []
        for item in found:
            fitting = [group for group in groups if item[0] - group[-1][0] <= MAX_HOLE_M + COLUMN_M and abs(item[3] - float(np.median([other[3] for other in group]))) <= SAME_EDGE_M]
            if fitting:
                max(fitting, key=len).append(item)
            else:
                groups.append([item])
        for group in groups:
            if len(group) * COLUMN_M < (MIN_CLOSED_EAVE_M if roof_storey else MIN_EAVE_M):
                continue
            _, at, knee, seen = (float(value) for value in np.median(np.asarray(group), axis=0))
            ends, gables = [group[0][0] - COLUMN_M / 2, group[-1][0] + COLUMN_M / 2], [False, False]
            for side, outward in enumerate((-1.0, 1.0)):
                gaps = []  # to the faces of the walls that close the slope
                for band, wall in zip(bands, scan.walls):
                    if abs(float(scan.faces[wall.face].direction @ along)) > 0.95:
                        corners = _turned(np.asarray(band.exterior.coords), angle)
                        gap = float(((corners[:, 1] - ends[side]) * outward).min())
                        if abs(gap) <= GABLE_REACH_M and corners[:, 0].max() > knee - RUN_M / 2 and corners[:, 0].min() < max(at, seen):
                            gaps.append(gap)
                if gaps:
                    ends[side], gables[side] = ends[side] + outward * min(gaps), True
            if len(group) * COLUMN_M < MIN_EAVE_M and not all(gables):
                continue
            eaves.append(Eave(angle, at, knee, seen, ends[0], ends[1], (gables[0], gables[1])))
    return eaves


def without_verge_boards(scan: ScanWalls, eaves: list[Eave]) -> ScanWalls:
    """Without the boards of the roof overhang: parallel to a gable, outside it and measured from one side only."""
    roof = cKDTree(scan.ceiling[:, :2]) if len(scan.ceiling) else None

    def is_board(index: int) -> bool:
        wall, face = scan.walls[index], scan.faces[scan.walls[index].face]
        if wall.evidence not in ("one-sided", "sheet"):
            return False
        middle = face.start + face.direction * (wall.start + wall.end) / 2 - face.facing * wall.thickness / 2
        for eave in eaves:
            along = np.array([math.cos(eave.angle), math.sin(eave.angle)])
            normal = np.array([-along[1], along[0]])
            across = float(middle @ normal)
            outward = next((side for side, edge in ((-1.0, eave.low), (1.0, eave.high)) if 0.0 < (across - edge) * side <= OVERHANG_M + 0.5), None)  # and the gable
            if outward is None or abs(float(face.direction @ along)) < 0.95:
                continue
            beyond = middle + face.direction * np.linspace(-0.4, 0.4, 5)[:, None] * (wall.end - wall.start)
            if any(other.low < across + outward * 0.8 < other.high for other in eaves if other.angle == eave.angle) or any((roof.query(beyond + normal * outward * (wall.thickness / 2 + step))[0] <= 0.25).mean() >= 0.5 for step in (0.4, 0.8)):
                continue  # a room follows: a partition
            ends = sorted(float((face.start + face.direction * at) @ along) for at in (wall.start, wall.end))
            covered = []
            for other in scan.walls:
                line = scan.faces[other.face]
                gap = (across - float((line.start - line.facing * other.thickness / 2) @ normal)) * outward - (wall.thickness + other.thickness) / 2
                if other is not wall and abs(float(line.direction @ along)) > 0.95 and 0.0 < gap <= OVERHANG_M and other.evidence == "two-sided":
                    reach = sorted(float((line.start + line.direction * at) @ along) for at in (other.start, other.end))
                    covered.append(LineString([(max(reach[0], ends[0]), 0), (max(min(reach[1], ends[1]), max(reach[0], ends[0])), 0)]))
            if covered and unary_union(covered).length >= 0.5 * (ends[1] - ends[0]):
                return True
        return False

    return replace(scan, walls=[wall for index, wall in enumerate(scan.walls) if not is_board(index)]) if eaves else scan


def gables_to_eaves(scan: ScanWalls, eaves: list[Eave]) -> ScanWalls:
    """The gables reach as far down as the roof that lies on them: where it is low they were measured no further (stored things,
    too little height).  Only the outermost end of a wall that already carries the slope is moved, never past the line where the
    roof meets the floor."""
    walls, faces = list(scan.walls), list(scan.faces)
    for eave in eaves:
        along = np.array([math.cos(eave.angle), math.sin(eave.angle)])
        normal = np.array([-along[1], along[0]])
        # no further than the room: to the last floor or roof seen (rooms_to_eaves)
        floor = _turned(scan.floor, eave.angle) if len(scan.floor) else np.zeros((0, 2))
        under = floor[(floor[:, 1] > eave.low) & (floor[:, 1] < eave.high) & (floor[:, 0] > eave.knee) & (floor[:, 0] < eave.at), 0]
        last = min(eave.at, max(eave.seen, float(np.percentile(under, 99)) if len(under) else eave.seen))
        for closed, edge, outward in zip(eave.gables, (eave.low, eave.high), (-1.0, 1.0)):
            ends = []  # how far down the slope, wall, which end
            for index, wall in enumerate(walls if closed else ()):
                face = faces[wall.face]
                if abs(float(face.direction @ along)) < 0.95:
                    continue
                corners = _turned(np.asarray(wall_band(face, wall).exterior.coords), eave.angle)
                if abs(float(((corners[:, 1] - edge) * outward).min())) > 0.05:
                    continue
                reach = [float((face.start + face.direction * at) @ along) for at in (wall.start, wall.end)]
                ends.append((max(reach), index, int(np.argmax(reach))))
            if not ends:
                continue
            down, index, end = max(ends)
            if not eave.knee - RUN_M / 2 < down < last - 0.02:
                continue
            wall, face = walls[index], faces[walls[index].face]
            tip = face.start + face.direction * (wall.end if end else wall.start)
            band = LineString([tip + along * 0.05, tip + along * (last - down)]).buffer(0.02)
            if any(wall_band(faces[other.face], other).intersects(band) for at, other in enumerate(walls) if at != index):
                continue  # another wall stands there
            more = last - down
            reached, ahead = (wall.end, face.length) if end else (wall.start, 0.0)
            if abs(ahead - reached) < 0.05:  # the wall ends with its face: the face grows with it
                step = face.direction * more
                faces[walls[index].face] = replace(face, end=face.end + step) if end else replace(face, start=face.start - step)
                if not end:  # everything on this face is measured from its start
                    walls = [replace(other, start=other.start + more, end=other.end + more) if other.face == wall.face else other for other in walls]
                    wall = walls[index]
                solid = faces[wall.face].solid
                if len(solid):
                    extra = np.ones(int(round(more / max(face.length / len(solid), 1e-9))), dtype=bool)
                    faces[wall.face] = replace(faces[wall.face], solid=np.concatenate((solid, extra) if end else (extra, solid)))
            walls[index] = replace(wall, end=wall.end + more) if end else replace(wall, start=wall.start - more)
    return replace(scan, walls=walls, faces=faces) if eaves else scan


def rooms_to_eaves(rooms: list[Polygon], eaves: list[Eave], walls: list[Polygon], upm: float) -> list[Polygon]:
    """``rooms`` (plan units) with a straight edge at every eave they reach."""
    result, solid = list(rooms), unary_union(walls)
    for eave in eaves:
        for index, room in enumerate(result):
            turned = rotate(room, -eave.angle, origin=(0, 0), use_radians=True)
            low, high, last = eave.low * upm, eave.high * upm, turned.bounds[2]
            foot = box((eave.knee - KNEE_REACH_M) * upm, low, eave.knee * upm, high)
            if turned.intersection(foot).area < 0.4 * foot.area:
                continue  # another room
            # as far as the floor or the roof was seen, and never under the roof
            line = min(eave.at * upm, max(eave.seen * upm, turned.intersection(box((eave.knee - KNEE_REACH_M) * upm, low, max(last, eave.at * upm), high)).bounds[2]))
            turned = turned.union(box((eave.knee - KNEE_REACH_M) * upm, low, line, high)).difference(box(line, low, max(last, line) + upm, high))
            for closed, edge, outward in zip(eave.gables, (low, high), (-1.0, 1.0)):
                if closed:  # the room ends at the gable where stored things hide it
                    beyond = box(eave.knee * upm, min(edge, edge + outward * GABLE_REACH_M * upm), max(last, line) + upm, max(edge, edge + outward * GABLE_REACH_M * upm))
                    turned = turned.difference(beyond.difference(unary_union([box(beyond.bounds[0], other.low * upm, beyond.bounds[2], other.high * upm) for other in eaves if other is not eave and other.angle == eave.angle])))
            others = [other for at, other in enumerate(result) if at != index]
            changed = rotate(turned, eave.angle, origin=(0, 0), use_radians=True).difference(unary_union([solid, *others]))
            result[index] = max(getattr(changed, "geoms", [changed]), key=lambda part: part.area, default=room)
    return result
