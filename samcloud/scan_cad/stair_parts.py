# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Landings with round corners and the railings and handrails of a scanned stair.  Metres, heights above the storey floor."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, substring

from samcloud.ortho.vector.structure.common import LevelPoints
from samcloud.ortho.vector.structure.stairs import RAILING_CODE, Landing, Stair

CELL_M = 0.025
LEVEL_M = 0.06  # slab edge and kick plate count as the landing's edge whatever class they have
BIN_DEG = 6.0
MIN_RADIUS_M = 0.50  # a smaller rounding cannot be told from a worn or cluttered corner
ARC_M = 0.035  # edge of the landing to the circle, on small circles 6 % of the radius
ARC_SHARE = 0.55  # of the quarter circle seen
EDGE_REACH_M = 0.12
CUT_M = 0.60  # a storey cloud may end this far before the landing does
STATION_M = 0.10
BAND_M = 0.04
RAIL_M = (0.45, 1.25)  # top of a railing above nosing or floor
FILL_M = (0.10, 0.45)  # bars, panes or a parapet under the top of a railing
RAIL_REACH_M = 0.20
EDGE_M, EDGE_SHARE = 0.40, 0.35  # of a side: more than stray points, less than a half round leaves
MIN_RAIL_M = 0.60
PIECE_M = 0.40  # of a rail that goes on beyond a gap
LONE_M, LONE_SHARE = 1.5, 0.6  # a piece that is shorter and covers less than this share of its side is no railing
SAME_LINE_M, SAME_HEIGHT_M = 0.08, 0.10
BRIDGE_M = 2.0  # longest gap between two pieces of one railing
WALL_CODE = 100
SEAM_M = 0.15  # half the width of a gap or step that is not a void


def rounded_landing(landing: Landing, points: LevelPoints, direction_deg: float, begins: tuple[float, float]) -> bool:
    """Give the outline the measured quarter circles where the landing has no corner; False: it stays as it is.  ``begins``: end of the
    flight that arrives along ``direction_deg``."""
    turn = math.radians(direction_deg)
    ahead, left = np.asarray((math.cos(turn), math.sin(turn))), np.asarray((-math.sin(turn), math.cos(turn)))
    frame = np.column_stack((ahead, left))
    ring = np.asarray(landing.outline.exterior.coords) @ frame
    low = ring.min(axis=0) - 0.4
    near = np.abs(points.xyz[:, 2] - landing.z_m) <= LEVEL_M
    local = points.xyz[near, :2] @ frame
    local = local[(local > low).all(axis=1) & (local < ring.max(axis=0) + 0.4).all(axis=1)]
    if len(local) < 100:
        return False
    ij = np.floor((local - low) / CELL_M).astype(int)
    mask = np.zeros(tuple(ij.max(axis=0) + 7), dtype=bool)
    mask[ij[:, 0] + 3, ij[:, 1] + 3] = True
    labels, count = ndimage.label(ndimage.binary_closing(mask, iterations=2))
    if not count:
        return False
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    kept = np.argwhere(mask & (labels == sizes.argmax()))
    cells = low + (kept - 3 + 0.5) * CELL_M
    # sides where a good part of the edge ends, not where a single wall point sticks out
    bounds = []
    for axis, sign in ((0, -1.0), (1, -1.0), (0, 1.0), (1, 1.0)):
        rows = np.bincount(np.round((cells[:, axis] - cells[:, axis].min()) / CELL_M).astype(int))[:: -int(sign)]
        inside = np.asarray([np.median(rows[k:k + 12]) for k in range(len(rows))])
        at = int(np.argmax(rows >= np.maximum(EDGE_M / CELL_M, EDGE_SHARE * inside)))
        first = (sign * cells[:, axis]).max() - at * CELL_M
        bounds.append(sign * (float(first) + CELL_M / 2))
    x0, y0, x1, y1 = bounds
    cells = cells[((cells > (x0 - ARC_M, y0 - ARC_M)) & (cells < (x1 + ARC_M, y1 + ARC_M))).all(axis=1)]
    x0 = max(x0, float(np.asarray(begins) @ ahead))
    if x1 - x0 < MIN_RADIUS_M or y1 - y0 < MIN_RADIUS_M:
        return False
    whole = shape = shapely.box(x0, y0, x1, y1)
    radii = []
    for corner, inwards in (((x0, y0), (1, 1)), ((x1, y0), (-1, 1)), ((x1, y1), (-1, -1)), ((x0, y1), (1, -1))):
        found = _corner(cells, np.asarray(corner), np.asarray(inwards, dtype=float), min(x1 - x0, y1 - y0))
        if found is not None:
            centre, radius = found
            if not _edge_stands(points, landing.z_m, frame, centre, radius, np.asarray(corner)):
                continue
            radii.append(round(radius, 3))
            # the corner between the two tangents outside the circle
            far = np.asarray(corner) - np.asarray(inwards) * 1.0
            square = shapely.box(*np.minimum(centre, far), *np.maximum(centre, far))
            steps = np.radians(np.linspace(0.0, 360.0, 121))  # 3 degrees, the same points on every side of the tangents
            disc = Polygon(centre + radius * np.column_stack((np.cos(steps), np.sin(steps)))[:-1])
            shape = shape.difference(square.difference(disc))
    if not radii or shape.geom_type != "Polygon" or shape.area < 0.5 * whole.area:
        return False
    landing.outline = Polygon(np.asarray(shape.exterior.coords) @ frame.T)
    return True


def _edge_stands(points: LevelPoints, z: float, frame: np.ndarray, centre: np.ndarray, radius: float, corner: np.ndarray) -> bool:
    """Is there a railing, a pane, a wall or the front of the slab along the quarter circle?  Else the scan just ends there."""
    local = points.xyz[:, :2] @ frame - centre
    aside, height = np.hypot(*local.T) - radius, points.xyz[:, 2] - z
    towards = np.sign(corner - centre)
    here = (np.abs(aside) <= EDGE_REACH_M) & (np.abs(height) > 0.08) & (height < 1.3) & (height > -0.5) & (local * towards > 0).all(axis=1)
    bins = np.minimum(np.degrees(np.arctan2(np.abs(local[here, 1]), np.abs(local[here, 0]))) / BIN_DEG, 90 / BIN_DEG - 1).astype(int)
    stands = [np.median(aside[here][bins == number]) for number in np.unique(bins) if (bins == number).sum() >= 3]
    on_arc = np.abs(np.asarray(stands) - (np.median(stands) if stands else 0.0)) <= ARC_M
    return bool(on_arc.sum() >= 0.5 * 90 / BIN_DEG)


def _corner(cells: np.ndarray, corner: np.ndarray, inwards: np.ndarray, width: float) -> tuple[np.ndarray, float] | None:
    """Centre and radius of the quarter circle that rounds a corner of the landing."""
    local = (cells - corner) * inwards  # distances from both sides
    best: tuple[float, np.ndarray, float] | None = None
    for beyond in [(0.0, 0.0), *((0.0, cut) for cut in np.arange(0.05, CUT_M + 0.01, 0.05)), *((cut, 0.0) for cut in np.arange(0.05, CUT_M + 0.01, 0.05))]:
        for radius in np.arange(MIN_RADIUS_M, width + 0.01, 0.025):
            centre, allowed = radius - np.asarray(beyond), min(ARC_M, 0.06 * radius)
            if (centre <= 0.1).any():
                continue
            away = centre - local
            inside = (away >= 0).all(axis=1)
            distance = np.hypot(*away[inside].T)
            bins = np.minimum(np.degrees(np.arctan2(away[inside, 1], away[inside, 0])) / BIN_DEG, 90.0 / BIN_DEG - 1).astype(int)
            reach = np.zeros(int(90.0 / BIN_DEG))
            np.maximum.at(reach, bins, distance)
            middle = np.radians((np.arange(len(reach)) + 0.5) * BIN_DEG)
            on = centre - radius * np.column_stack((np.cos(middle), np.sin(middle)))
            asked = (on >= 0.02).all(axis=1) if any(beyond) else np.ones(len(reach), dtype=bool)
            if asked.sum() * BIN_DEG < 45.0 or (reach[asked] > radius + 2 * ARC_M).any():
                continue
            edge = reach + CELL_M / 2
            fits = asked & (np.abs(edge - radius) <= allowed)
            off = float(np.minimum(np.abs(edge - radius)[asked], 0.10).mean())  # a hidden stretch does not weigh more than 10 cm
            score = float(fits.sum() / asked.sum()) - 5.0 * off - (0.05 if any(beyond) else 0.0)
            if fits.mean() < ARC_SHARE or best is not None and score <= best[0]:
                continue
            seen = centre - edge[fits, None] * np.column_stack((np.cos(middle), np.sin(middle)))[fits]
            bevel = np.linalg.svd(seen - seen.mean(axis=0), compute_uv=False)[1] / math.sqrt(len(seen))
            if math.sqrt(float(((edge[fits] - radius) ** 2).mean())) <= 0.6 * bevel:  # a straight cut fits a short arc nearly as well
                best = (score, centre, float(radius))
    if best is None:
        return None
    _, centre, radius = best
    return corner + centre * inwards, radius


def stair_railings(stair: Stair, points: LevelPoints, others: list[Stair]) -> list[dict[str, Any]]:
    """Railings and handrails along both sides of the flight and the edge of its landing (the ``railings`` of
    ``samcloud.assistant.edits_stairs`` and ``kind``), only where railing points stand."""
    paths = [(side, np.asarray(stair.sides[side]) if stair.treads else straight_side(stair, side)) for side in ("left", "right")]
    if stair.landing is not None:
        flights = shapely.union_all([other.footprint.buffer(0.06) for other in [stair, *others] if other.footprint.distance(stair.landing.outline) <= 0.1])
        edge = LineString(stair.landing.outline.exterior.coords).difference(flights)
        edge = linemerge(edge) if edge.geom_type == "MultiLineString" else edge
        for part in getattr(edge, "geoms", [edge]):
            if part.length >= MIN_RAIL_M:
                path = np.asarray(part.segmentize(0.25).coords)
                paths.append(("landing", np.column_stack((path, np.full(len(path), stair.landing.z_m)))))
    found, count = [], {}
    for side, path in paths:
        for rail in rails_along(path, points):
            count[side] = count.get(side, 0) + 1
            found.append({"side": side if count[side] == 1 else f"{side} {count[side]}", **rail})
    return found


def straight_side(stair: Stair, side: str) -> np.ndarray:
    turn = math.radians(stair.direction_deg)
    ahead, left = np.asarray((math.cos(turn), math.sin(turn))), np.asarray((-math.sin(turn), math.cos(turn)))
    foot = np.asarray(stair.start) + left * (stair.width_m / 2 if side == "left" else -stair.width_m / 2)
    run = (stair.riser_count - 1) * stair.tread_depth_m
    return np.asarray([[*foot, stair.from_z_m + stair.riser_height_m], [*(foot + ahead * run), stair.to_z_m]])


def stair_shaft(parts: list[Polygon]) -> Polygon:
    """Edge of the opening over the flights and landings of a stair: their outline without gaps and steps, a rounded one stays round."""
    whole = shapely.union_all([part.buffer(SEAM_M, join_style=2) for part in parts]).buffer(-SEAM_M, join_style=2)
    whole = shapely.union_all([Polygon(part.exterior) for part in getattr(whole, "geoms", [whole])])
    if whole.is_empty:
        return Polygon()
    frame = whole.minimum_rotated_rectangle
    if frame.geom_type != "Polygon" or whole.area < 0.85 * frame.area:
        return max(getattr(whole, "geoms", [whole]), key=lambda part: part.area)
    rest = frame.difference(whole)
    narrow = [part for part in getattr(rest, "geoms", [rest]) if part.area > 0 and part.buffer(-SEAM_M).is_empty]
    shaft = shapely.union_all([whole, *(part.buffer(0.005, join_style=2) for part in narrow)]).intersection(frame)
    return max(getattr(shaft, "geoms", [shaft]), key=lambda part: part.area)


def rails_along(path: np.ndarray, points: LevelPoints) -> list[dict[str, Any]]:
    """Parts of a path (x, y, height of nosing or floor) with a rail beside it: its top edge as measured, smooth.
    ``kind``: a railing is filled down to the steps, a handrail is only its bar.  A rail seen on both sides of a gap on one line at
    one height goes on through it, unless a wall stands there; ``bridged``: those stretches (ends in plan)."""
    line = LineString(path[:, :2])
    if line.length < MIN_RAIL_M:
        return []
    low, high = path.min(axis=0), path.max(axis=0)
    xyz = points.xyz[points.codes == RAILING_CODE]
    xyz = xyz[(xyz[:, :2] > low[:2] - RAIL_REACH_M).all(axis=1) & (xyz[:, :2] < high[:2] + RAIL_REACH_M).all(axis=1)
              & (xyz[:, 2] > low[2] + FILL_M[0]) & (xyz[:, 2] < high[2] + RAIL_M[1])]
    if len(xyz) < 20:
        return []
    spots = shapely.points(xyz[:, :2])
    near = shapely.distance(line, spots) <= RAIL_REACH_M
    xyz, spots = xyz[near], spots[near]
    at = shapely.line_locate_point(line, spots)
    corners = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))]
    above = xyz[:, 2] - np.interp(at, corners, path[:, 2])
    count = max(1, int(math.ceil(line.length / STATION_M)))
    station = np.minimum((at / STATION_M).astype(int), count - 1)
    low_ones = (above > FILL_M[0]) & (above < FILL_M[1])
    filled = np.bincount(station[low_ones], minlength=count) >= 3
    pitch = float(np.ptp(path[:, 2])) / line.length  # a hand rail rises a little steeper or flatter than the nosings, most of all in a turn
    leans = pitch * np.linspace(-0.5, 0.5, 11) if pitch > 0.1 else np.zeros(1)
    free, pieces = np.ones(count, dtype=bool), []
    while free.any():
        # the straight band with the longest run of points, the upper one of equal ones: bars and panes fill the bands under it
        found: list[tuple[int, float, float, int, int]] = []
        for lean in leans:
            over = above - lean * (at - line.length / 2)
            for height in np.arange(RAIL_M[0], RAIL_M[1], BAND_M / 2):
                hit = (np.bincount(station[np.abs(over - height) <= BAND_M], minlength=count) >= 2) & free
                run = _longest(hit)
                if run is None:
                    continue
                ends = height + lean * ((np.asarray(run) + (0, 1)) * STATION_M - line.length / 2)
                if ends.min() >= RAIL_M[0] and ends.max() <= RAIL_M[1]:
                    found.append((int(hit[run[0]:run[1] + 1].sum()), height, lean, *run))
        if not found:
            break
        most = max(item[0] for item in found)
        _, height, lean, first, last = max((item for item in found if item[0] >= 0.9 * most), key=lambda item: (round(item[1] / BAND_M), item[0], -abs(item[2])))
        free[max(first - 2, 0):last + 3] = False
        start, end = first * STATION_M, min((last + 1) * STATION_M, line.length)
        here = (at >= start) & (at <= end) & (np.abs(above - lean * (at - line.length / 2) - height) <= BAND_M)
        height += float(np.percentile((above - lean * (at - line.length / 2) - height)[here], 90))  # its top
        # beside the path as measured
        foot = shapely.get_coordinates(shapely.line_interpolate_point(line, at[here]))
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(at[here] + 0.05, line.length))) - shapely.get_coordinates(
            shapely.line_interpolate_point(line, np.maximum(at[here] - 0.05, 0.0)))
        off = float(np.median(((xyz[here, :2] - foot) * np.column_stack((-ahead[:, 1], ahead[:, 0]))).sum(axis=1) / np.maximum(np.hypot(*ahead.T), 1e-9)))
        pieces.append({"first": first, "last": last, "start": start, "end": end, "height": height, "lean": lean, "off": off, "filled": int(filled[first:last + 1].sum()), "gaps": []})
    walls = points.xyz[points.codes == WALL_CODE]
    walls = walls[(walls[:, :2] > low[:2] - RAIL_REACH_M).all(axis=1) & (walls[:, :2] < high[:2] + RAIL_REACH_M).all(axis=1)]
    rails = []
    for piece in _joined(sorted(pieces, key=lambda item: item["start"]), line, corners, path, walls):
        start, end, off = piece["start"], piece["end"], piece["off"]
        if end - start < min(LONE_M, LONE_SHARE * line.length):
            continue
        where = np.asarray(substring(line, start, end).coords)
        if abs(off) > 0.02:
            moved = LineString(where).offset_curve(off)
            if moved.geom_type == "LineString" and moved.length > 0.5 * (end - start):
                where = np.asarray(moved.coords)
        where = shapely.get_coordinates(LineString(where).segmentize(0.25)) if len(leans) > 1 else where
        if LineString(where).length < 0.8 * MIN_RAIL_M:
            continue
        along = shapely.line_locate_point(line, shapely.points(where))
        rise = np.interp(along, piece["at"], piece["rise"])
        rail = {"kind": "railing" if piece["filled"] >= 0.5 * piece["seen"] else "handrail", "height_m": round(float(np.median(rise)), 3), "measured": True,
                "axis": np.column_stack((where, np.interp(along, corners, path[:, 2]) + rise)).tolist()}
        if piece["gaps"]:
            rail["bridged"] = [shapely.get_coordinates(shapely.line_interpolate_point(line, list(gap))).round(3).tolist() for gap in piece["gaps"]]
        rails.append(rail)
    return rails


def _joined(pieces: list[dict[str, Any]], line: LineString, corners: np.ndarray, path: np.ndarray, walls: np.ndarray) -> list[dict[str, Any]]:
    """Pieces (in order) of one rail put together; ``at`` / ``rise``: its height above the path from place to place."""
    def rise(piece: dict[str, Any], at: float) -> float:
        return piece["height"] + piece["lean"] * (at - line.length / 2)

    result: list[dict[str, Any]] = []
    for piece in pieces:
        piece = {**piece, "seen": piece["last"] - piece["first"] + 1, "at": [piece["start"], piece["end"]], "rise": [rise(piece, piece["start"]), rise(piece, piece["end"])]}
        before = next((item for item in reversed(result) if item["end"] <= piece["start"] + STATION_M and abs(item["off"] - piece["off"]) <= SAME_LINE_M
                       and abs(item["rise"][-1] - piece["rise"][0]) <= SAME_HEIGHT_M), None)
        gap = None if before is None else (before["end"], piece["start"])
        if before is None or gap[1] - gap[0] > min(BRIDGE_M, before["seen"] * STATION_M + piece["seen"] * STATION_M) or _wall_between(gap, before, line, corners, path, walls):
            result.append(piece)
            continue
        share = before["seen"] / (before["seen"] + piece["seen"])
        before.update({"end": piece["end"], "off": share * before["off"] + (1 - share) * piece["off"], "filled": before["filled"] + piece["filled"], "seen": before["seen"] + piece["seen"],
                       "gaps": before["gaps"] + ([gap] if gap[1] - gap[0] > 2.5 * STATION_M else []), "at": before["at"] + piece["at"], "rise": before["rise"] + piece["rise"]})
    return result


def _wall_between(gap: tuple[float, float], before: dict[str, Any], line: LineString, corners: np.ndarray, path: np.ndarray, walls: np.ndarray) -> bool:
    """Whether a wall higher than the rail stands on its line in the gap."""
    if gap[1] - gap[0] <= STATION_M or not len(walls):
        return False
    way, spots = substring(line, *gap), shapely.points(walls[:, :2])
    near = shapely.distance(way, spots) <= RAIL_REACH_M / 2 + abs(before["off"])
    at = shapely.line_locate_point(line, spots[near])
    over = walls[near, 2] - np.interp(at, corners, path[:, 2]) - before["rise"][-1]
    high = at[(over > 0.1) & (over < 0.6)]
    return len(np.unique((high / STATION_M).astype(int))) >= 0.5 * (gap[1] - gap[0]) / STATION_M


def _longest(hit: np.ndarray) -> tuple[int, int] | None:
    """First and last station of the longest run of hits, over gaps of up to two stations; at least ``PIECE_M`` and 70 % hits."""
    joined = ndimage.binary_closing(np.pad(hit, 3), iterations=1)[3:-3] | hit
    labels, number = ndimage.label(joined)
    best = None
    for part in ndimage.find_objects(labels):
        first, last = part[0].start, part[0].stop - 1
        if (last - first + 1) * STATION_M >= PIECE_M - 1e-9 and hit[first:last + 1].mean() >= 0.7 and (best is None or last - first > best[1] - best[0]):
            best = (first, last)
    return best
