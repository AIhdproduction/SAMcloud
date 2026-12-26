# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What bounds a room without being called wall: a glass front whose posts and rails are called furniture, a slatted partition,
a rough cellar wall the classes know nothing about.  Heights are metres above the storey floor."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from samcloud.scan_cad.walls import HEIGHT_M, ScanFace, ScanWall, ScanWalls, _runs, _solid_leaves

ACROSS_M = 0.05
COLUMN_M = 0.10
ROWS = 4  # steps of HEIGHT_M with surface in one column: a post, or the rails between two posts
FOOT_M = 0.6
HEAD = 0.8  # it reaches this share of the ceiling height; furniture ends below
LOW_CEILING_M = 1.8  # under a roof slope every chest reaches a beam: not there, and not in a storey that is mostly
ROOF_STOREY_M = 1.9  # ... lower than this
MIN_LENGTH_M = 2.0
GOES_ON_M = 0.8  # length of the hidden rest of a wall that ends in the same line ...
IN_LINE_M = 0.3  # ... this close
STAIR_CODES = (105, 107)
STAIR_SHARE = 0.3  # the side of a flight, not of a room
FILLED = 0.8
WALL_NEAR_M = 0.9  # a wall this close bounds the room already, the things before it are furniture
FLOOR_HERE, FLOOR_THERE = 0.5, 0.1  # share of the strip beside it with floor: it stands at the edge of the storey, not in a room
THICK_M = 0.10
HIDDEN_M = 12.0  # longest stretch of a wall behind shelves
NICHE_M = 0.45
DOORWAY_M = 2.6  # widest gap of a door
BEHIND_SHELF_M = 0.8  # what hides it stands this close before it
UNSEEN = 0.1  # share of the stretch with anything seen on the other side: an opening, not a hidden wall
DOOR_COLUMNS = 25  # a wall goes on over its doors and passages


def _beside_walls(scan: ScanWalls, start: np.ndarray, axis: np.ndarray, columns: int, near: float = WALL_NEAR_M) -> np.ndarray:
    covered, normal = np.zeros(columns, dtype=bool), np.asarray((-axis[1], axis[0]))
    for wall in scan.walls:
        face = scan.faces[wall.face]
        if abs(float(face.direction @ axis)) < 0.98:
            continue
        ends = np.asarray([face.start + face.direction * at - face.facing * wall.thickness / 2 for at in (wall.start, wall.end)]) - start
        if np.abs(ends @ normal).min() <= near + wall.thickness / 2:
            low, high = sorted((ends @ axis).tolist())
            covered[max(0, int(low / COLUMN_M)):max(0, int(math.ceil(high / COLUMN_M)))] = True
    for a, b in _runs(covered, DOOR_COLUMNS):
        covered[a:b] = True
    return covered


def with_hidden_walls(scan: ScanWalls, others: np.ndarray) -> ScanWalls:
    """``scan`` with a wall ("one-sided") that goes on behind shelves: from the end of a wall in its line to the next wall, with
    something standing before it along the whole stretch, the room on that side and nothing at all seen on the other."""
    if not len(others) or not len(scan.ceiling):
        return scan
    low = [points[points[:, 2] < 2.1] for points in (others, scan.frames)]  # over a low ceiling the storey above may begin
    seen = np.vstack((low[0][:, :2], low[1][:, :2], scan.floor[:, :2], scan.ceiling[:, :2]))
    standing = np.vstack((low[0][~np.isin(low[0][:, 3], STAIR_CODES)], low[1]))
    standing, room = standing[standing[:, 2] > 0.1], np.vstack((scan.floor[:, :2], scan.ceiling[:, :2]))
    leaves = standing[standing[:, 3] == 103]

    def strip(points: np.ndarray, start: np.ndarray, axis: np.ndarray, out: np.ndarray, length: float, near: float, far: float) -> np.ndarray:
        relative = points[:, :2] - start
        along, across = relative @ axis, relative @ out
        return np.flatnonzero((along >= 0) & (along < length) & (across > near) & (across < far))

    bodies = [(face.start + face.direction * wall.start, face.start + face.direction * wall.end, face, wall) for wall in scan.walls for face in (scan.faces[wall.face],)]
    faces, walls = list(scan.faces), list(scan.walls)
    for first, last, face, wall in bodies:
        if wall.evidence in ("arc", "sheet") or wall.end - wall.start < GOES_ON_M:
            continue
        for start, axis in ((last, face.direction), (first, -face.direction)):
            gaps = []
            for a, b, other_face, other in bodies:
                if other is wall:
                    continue
                turn = abs(float(axis[0] * other_face.direction[1] - axis[1] * other_face.direction[0]))
                normal = np.asarray((-axis[1], axis[0]))
                sides = float((a - start) @ normal), float((b - start) @ normal)
                low, high = sorted(sides)
                if turn < 0.1:
                    if max(abs(low), abs(high)) <= IN_LINE_M:
                        gaps.append(min(float((a - start) @ axis), float((b - start) @ axis)))
                elif turn > 0.7 and low - IN_LINE_M <= 0 <= high + IN_LINE_M:
                    face_at = float((a - start) @ axis + min(max(sides[0] / (sides[0] - sides[1]), 0.0), 1.0) * (b - a) @ axis)
                    gaps.append(face_at - max(0.0, float(other_face.facing @ axis)) * other.thickness)  # up to the near side of the crossing wall
            gap = min((value for value in gaps if value > 0.05), default=0.0)
            if not gap:  # no wall at the other end: as far as something stands before it
                near = strip(standing, start, axis, -face.facing, HIDDEN_M, -BEHIND_SHELF_M, BEHIND_SHELF_M)
                runs = _runs(np.bincount(((standing[near, :2] - start) @ axis / COLUMN_M).astype(int), minlength=1) >= ROWS, 3)
                gap = runs[0][1] * COLUMN_M if runs and runs[0][0] <= 3 and runs[0][1] * COLUMN_M >= MIN_LENGTH_M else 0.0
            if not GOES_ON_M <= gap <= HIDDEN_M:
                continue
            columns = int(gap / COLUMN_M)
            closed = strip(leaves, start, axis, -face.facing, gap, -0.10, 0.10)
            doorway = gap <= DOORWAY_M and len(np.unique(((leaves[closed, :2] - start) @ axis / COLUMN_M).astype(int))) >= FILLED * columns
            for out in (-face.facing, face.facing):  # the side nothing was seen on
                niche = strip(leaves, start, axis, -face.facing, gap, 0.10, NICHE_M) if out @ face.facing < 0 else np.zeros(0, dtype=int)
                deep = len(np.unique(((leaves[niche, :2] - start) @ axis / COLUMN_M).astype(int))) >= FILLED * columns  # a closed door at the bottom of its niche
                origin = start - face.facing * float(np.median((start - leaves[niche, :2]) @ face.facing)) if deep else start
                edge = origin - face.facing * (wall.thickness if out @ face.facing < 0 else 0.0)
                beyond = strip(seen, edge, axis, out, gap, 0.10, 1.2)
                if len(np.unique(((seen[beyond] - start) @ axis / COLUMN_M).astype(int))) > UNSEEN * columns:
                    continue
                before = strip(standing, origin, axis, -out, gap, -0.10, BEHIND_SHELF_M)
                cells = np.zeros((columns + 1, int(2.2 / HEIGHT_M) + 1), dtype=bool)
                cells[((standing[before, :2] - start) @ axis / COLUMN_M).astype(int), (standing[before, 2] / HEIGHT_M).astype(int)] = True
                inside = np.unique(((room[strip(room, start, axis, -out, gap, 0.10, 1.2)] - start) @ axis / COLUMN_M).astype(int))
                if (cells.sum(axis=1)[:columns] >= ROWS).mean() < FILLED or len(inside) < FILLED * columns:
                    continue
                if _beside_walls(replace(scan, faces=faces, walls=walls), start, axis, columns, IN_LINE_M).mean() > 0.3:
                    continue
                hidden = ScanFace(origin, origin + axis * gap, face.facing) if axis @ face.direction > 0 else ScanFace(origin + axis * gap, origin, face.facing)
                hidden.solid = np.ones(max(1, int(round(hidden.length / 0.05))), dtype=bool)
                added = ScanWall(len(faces), 0.0, hidden.length, wall.thickness, wall.exterior, "one-sided")
                if doorway and not _solid_leaves(replace(scan, faces=[*faces, hidden], walls=[added])):
                    break  # the leaf in the line of the wall is not measured well enough to open it again: the gap stays for the door
                faces.append(hidden)
                walls.append(added)
                break
    if len(walls) == len(scan.walls):
        return scan
    return replace(scan, faces=faces, walls=walls)


def with_screens(scan: ScanWalls, others: np.ndarray) -> ScanWalls:
    """``scan`` with a wall ("one-sided") where ``others`` (x, y, height, class; points of no wall class) and the wall points stand in one
    line up to the ceiling, with floor on one side only and no wall near it."""
    if not len(others) or not len(scan.floor) or not len(scan.ceiling) or not scan.walls:
        return scan
    longest = max((wall for wall in scan.walls if wall.evidence != "arc"), key=lambda wall: wall.end - wall.start, default=None)
    if longest is None:
        return scan
    flight = np.isin(others[:, 3], STAIR_CODES)
    points, floor = np.vstack((others[~flight, :3], scan.frames[:, :3])), cKDTree(scan.floor)
    flights = cKDTree(others[flight, :2]) if flight.any() else None
    points = points[points[:, 2] > 0.1]
    if not len(points) or float(np.median(scan.ceiling[:, 2])) < ROOF_STOREY_M:
        return scan
    highest = float(points[:, 2].max())
    head = HEAD * min(float(np.median(scan.ceiling[:, 2])), highest)
    above = cKDTree(scan.ceiling[:, :2])
    leaves = cKDTree(scan.frames[scan.frames[:, 3] == 103, :2]) if (scan.frames[:, 3] == 103).any() else None
    main = scan.faces[longest.face].direction
    found: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    for axis in (main, np.asarray((-main[1], main[0]))):
        normal = np.asarray((-axis[1], axis[0]))
        across, along, height = points[:, :2] @ normal, points[:, :2] @ axis, points[:, 2]
        offset, first = float(across.min()), float(along.min())
        cells = np.unique(np.column_stack(((across - offset) / ACROSS_M, (along - first) / COLUMN_M, height / HEIGHT_M)).astype(np.int64), axis=0)
        lines, columns, rows = (cells.max(axis=0) + 1).tolist()
        full = np.zeros((lines + 1, columns, rows), dtype=bool)
        full[tuple(cells.T)] = True
        full = full[:-1] | full[1:]  # a line may fall between two cells
        tops = (rows - full[:, :, ::-1].argmax(axis=2)) * HEIGHT_M
        good = (full.sum(axis=2) >= ROWS) & (full.argmax(axis=2) * HEIGHT_M <= FOOT_M) & (tops >= head)
        for line in np.flatnonzero(good.sum(axis=1) * COLUMN_M >= GOES_ON_M * FILLED).tolist():
            start = normal * (offset + (line + 1) * ACROSS_M) + axis * first
            covered, near = _beside_walls(scan, start, axis, columns), int(IN_LINE_M / COLUMN_M)
            in_line = _beside_walls(scan, start, axis, columns, IN_LINE_M)
            flags = good[line] & ~covered
            for a, b in _runs(flags, 3):
                goes_on = in_line[max(0, a - near):a].any() or in_line[b:b + near].any()
                if (b - a) * COLUMN_M < (GOES_ON_M if goes_on else MIN_LENGTH_M) or flags[a:b].mean() < FILLED:
                    continue
                stations = start + (np.arange(a, b)[:, None] + 0.5) * COLUMN_M * axis
                if (b - a) * COLUMN_M < MIN_LENGTH_M and leaves is not None and np.mean(leaves.query(stations, distance_upper_bound=0.05)[0] < np.inf) >= 0.5:
                    continue  # a closed door, no hidden rest of the wall
                over = [index for near_points in above.query_ball_point(stations, 0.5) for index in near_points]
                if not over:
                    continue
                ceiling = float(np.median(scan.ceiling[over, 2]))
                if ceiling < LOW_CEILING_M or float(np.median(tops[line, a:b][flags[a:b]])) < HEAD * min(ceiling, highest):
                    continue
                if flights is not None and np.mean(flights.query(stations, distance_upper_bound=0.15)[0] < np.inf) >= STAIR_SHARE:
                    continue
                shares = [float(np.mean(floor.query((stations[:, None] + side * np.arange(0.2, 0.85, 0.1)[:, None] * normal).reshape(-1, 2), distance_upper_bound=0.08)[0] < np.inf))
                          for side in (1, -1)]
                if max(shares) >= FLOOR_HERE and min(shares) <= FLOOR_THERE:
                    found.append((float(flags[a:b].sum()), start + axis * a * COLUMN_M, start + axis * b * COLUMN_M, normal * (1 if shares[0] > shares[1] else -1)))
    faces, walls = list(scan.faces), list(scan.walls)
    for _, start, end, facing in sorted(found, key=lambda item: -item[0]):
        axis = (end - start) / np.linalg.norm(end - start)
        columns = int(round(float(np.linalg.norm(end - start)) / COLUMN_M))
        if _beside_walls(replace(scan, faces=faces, walls=walls), start, axis, columns).mean() > 0.3:
            continue
        face = ScanFace(start + facing * THICK_M / 2, end + facing * THICK_M / 2, facing)
        face.solid = np.ones(max(1, int(round(face.length / 0.05))), dtype=bool)
        faces.append(face)
        walls.append(ScanWall(len(faces) - 1, 0.0, face.length, THICK_M, True, "one-sided"))
    return replace(scan, faces=faces, walls=walls) if len(walls) > len(scan.walls) else scan
