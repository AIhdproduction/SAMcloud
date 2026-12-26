# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What bounds a room without being called wall: a glass front whose posts and rails are called furniture, a slatted partition,
a rough cellar wall the classes know nothing about.  Heights are metres above the storey floor."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from samcloud.scan_cad.walls import HEIGHT_M, ScanFace, ScanWall, ScanWalls, _runs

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


def with_screens(scan: ScanWalls, others: np.ndarray) -> ScanWalls:
    """``scan`` with a wall ("one-sided") where ``others`` (x, y, height, class; points of no wall class) and the wall points stand in one
    line up to the ceiling, with floor on one side only and no wall near it."""
    from dataclasses import replace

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
