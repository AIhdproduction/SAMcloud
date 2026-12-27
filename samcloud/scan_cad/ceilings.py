# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ceilings in pieces: the flat plateaus of a room ceiling (raked halls, lowered parts) and the slopes of a roof above a room."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from samcloud.scan_cad.roof import CELL_M, Plane, height_cells, main_axis, plane_turned_back, roof_planes, split_into_faces, turned, turned_back

SAME_M = 0.08  # half height of a plateau
STEP_M = 0.15  # suspended panels and the bare slab between them
BEYOND_M = 0.50  # a slope is not continued further below the lowest point seen of it than this
MIN_PLATEAU_M2 = 6.0  # beams, ducts and single tiles are smaller
MIN_PIECE_M2 = 1.0
MIN_COVERAGE = 0.5
MIN_HEIGHT_M = 2.1  # lower is the underside of a stair landing or a duct
OVER_WALLS_M = 1.0  # the ceiling pieces reach this far past the room: the ceiling over a wall belongs to the piece beside it
SLOPED_SHARE = 0.25  # of the ceiling seen in a room: it lies under the roof
ON_ROOF_M = 0.20
MIN_FACE_M2 = 1.0  # of a roof slope in one room
MIN_STRIP_M2 = 0.75
WAIST_M = (-0.10, 0.70)  # below the treads: the underside of a flight with its slab
MIN_OWN_M2 = 0.5  # a smaller piece above a room is a remnant between beams: it joins the one beside it
MIN_LEVEL_M2 = 1.0  # a flat part under a roof: collar beams boarded up, the flat roof of a dormer


def _plateaus(height: np.ndarray, least_m2: float = MIN_PLATEAU_M2) -> list[float]:
    """Heights (highest share first) that own a coherent part of the known cells."""
    left, found = height.copy(), []
    while np.isfinite(left).any():
        values = left[np.isfinite(left)]
        counts, edges = np.histogram(values, bins=np.arange(values.min() - 0.02, values.max() + 0.06, 0.04))
        peak = float(edges[int(np.argmax(np.convolve(counts, np.ones(3), mode="same")))] + 0.02)
        level = float(np.median(values[np.abs(values - peak) <= SAME_M])) if (np.abs(values - peak) <= SAME_M).any() else peak
        member = np.isfinite(left) & (np.abs(left - level) <= SAME_M)
        if member.sum() * CELL_M**2 < least_m2:
            break
        solid = ndimage.binary_opening(np.pad(member, 1), np.ones((3, 3)))
        if solid.sum() * CELL_M**2 >= least_m2 and all(abs(level - other) >= STEP_M for other in found):
            found.append(level)
        left[member] = np.nan
    return found


def _cells(room: Polygon, points: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Origin, cell centres, cells of the room and the ceiling height seen in them."""
    x0, y0, x1, y1 = room.bounds
    shape = (int(np.ceil((x1 - x0) / CELL_M)), int(np.ceil((y1 - y0) / CELL_M)))
    centres = np.stack(np.meshgrid(x0 + (np.arange(shape[0]) + 0.5) * CELL_M, y0 + (np.arange(shape[1]) + 0.5) * CELL_M, indexing="ij"), axis=-1)
    inside = contains_xy(room, centres[..., 0], centres[..., 1])
    height = height_cells(points, x0, y0, shape)
    height[~inside] = np.nan
    return x0, y0, centres, inside, height


def roof_pieces(room: Polygon, points: np.ndarray, planes: list[Plane], reach: float = 0.0) -> list[tuple[Polygon, Plane]]:
    """``(outline, plane)`` of the roof slopes and flat parts above ``room`` (building axes), up to ``reach`` past it; [] where the room
    does not lie under the slopes ``planes``."""
    x0, y0, centres, inside, height = _cells(room, points)
    known = np.isfinite(height)
    if not planes or known.sum() < 0.3 * inside.sum() or not known.any():
        return []
    x, y = centres[..., 0], centres[..., 1]
    off = np.stack([np.abs(a * x + b * y + c - height) for a, b, c in planes])
    on_slope = known & (np.where(known, off, np.inf).min(axis=0) <= ON_ROOF_M)
    if on_slope.sum() < SLOPED_SHARE * known.sum():
        return []
    faces = [plane for plane, own in zip(planes, np.where(known, off, np.inf).argmin(axis=0) == np.arange(len(planes))[:, None, None])
             if (own & on_slope).sum() * CELL_M**2 >= MIN_FACE_M2]
    if not faces:
        return []
    levels = _plateaus(np.where(on_slope, np.nan, height), MIN_LEVEL_M2)
    if not levels:  # a strip so narrow that the slope passes close to a part of it: without it the slope would rise over the strip
        near = np.where(known, off, np.inf).min(axis=0) <= SAME_M
        levels = _plateaus(np.where(near, np.nan, height), MIN_STRIP_M2)
    faces += [(0.0, 0.0, level) for level in levels]
    off = np.where(known, np.stack([np.abs(a * x + b * y + c - height) for a, b, c in faces]), np.inf)
    owner = np.where(off.min(axis=0) <= ON_ROOF_M, off.argmin(axis=0), -1)
    for index in range(len(faces)):  # a plane also passes a few cells of another face
        parts, count = ndimage.label(owner == index, np.ones((3, 3)))
        sizes = ndimage.sum(owner == index, parts, np.arange(1, count + 1))
        owner[np.isin(parts, np.flatnonzero(sizes * CELL_M**2 < MIN_FACE_M2) + 1)] = -1
    if (owner < 0).all():
        return []
    seen_at = [height[owner == index].min(initial=np.inf) for index in range(len(faces))]
    owner = owner[tuple(ndimage.distance_transform_edt(owner < 0, return_distances=False, return_indices=True))]
    flat = [index for index, face in enumerate(faces) if face[0] == face[1] == 0.0 and np.isfinite(seen_at[index])]
    beyond = np.stack([a * x + b * y + c < seen - BEYOND_M for (a, b, c), seen in zip(faces, seen_at)])
    beyond = np.take_along_axis(beyond, owner[None], axis=0)[0] & ~known
    if flat and beyond.any():  # nothing was seen there: the level ceiling goes on, not the slope down to the floor
        level = np.isin(owner, flat)
        if level.any():
            owner = np.where(beyond, owner[tuple(ndimage.distance_transform_edt(~level, return_distances=False, return_indices=True))], owner)
    votes = np.stack([ndimage.uniform_filter((owner == index).astype(float), 5, mode="nearest") for index in range(len(faces))])
    pieces = split_into_faces(room.buffer(reach, join_style=2), votes.argmax(axis=0), inside, faces, x0, y0)
    if not pieces:  # no straight borders: the slope most of the room lies under
        main = int(np.bincount(owner[inside], minlength=len(faces)).argmax())
        return [(room.buffer(reach, join_style=2), faces[main])]
    return [(outline, faces[index]) for outline, index in pieces]


def ceiling_steps(room: Polygon, points: np.ndarray, reach: float = 0.0) -> list[tuple[Polygon, float]]:
    """``(outline, height)`` of every plateau, together the whole room and ``reach`` past it; [] where too little ceiling was seen."""
    axis = main_axis([room])
    room, points = turned_back(room, -axis), turned(points, axis)
    x0, y0, centres, inside, height = _cells(room, points)
    shape = height.shape
    if not inside.any() or np.isfinite(height).sum() < MIN_COVERAGE * inside.sum():
        return []
    levels = _plateaus(height)
    if not levels:
        return []
    owner = np.full(shape, -1)
    distance = np.stack([np.abs(height - level) for level in levels])
    near = np.isfinite(height) & (np.nanmin(np.where(np.isfinite(distance), distance, np.inf), axis=0) <= STEP_M)  # a part too close to another level to be one of its own joins that
    owner[near] = distance[:, near].argmin(axis=0)
    owner = owner[tuple(ndimage.distance_transform_edt(owner < 0, return_distances=False, return_indices=True))]
    votes = np.stack([ndimage.uniform_filter((owner == index).astype(float), 5, mode="nearest") for index in range(len(levels))])
    owner = votes.argmax(axis=0)  # no single cells
    region = room.buffer(reach, join_style=2)
    straight = [(region, 0)] if len(levels) == 1 else split_into_faces(region, owner, inside, [(0.0, 0.0, level) for level in levels], x0, y0)
    if straight:
        return [(turned_back(part, axis), levels[index]) for part, index in straight]
    pieces, rest = [], room
    for index, level in enumerate(levels):
        cells = [Polygon([(x - CELL_M / 2, y - CELL_M / 2), (x + CELL_M / 2, y - CELL_M / 2), (x + CELL_M / 2, y + CELL_M / 2), (x - CELL_M / 2, y + CELL_M / 2)])
                 for x, y in centres[owner == index]]
        area = make_valid(unary_union(cells).simplify(CELL_M * 0.9)).intersection(rest)
        parts = [part for part in getattr(area, "geoms", [area]) if part.geom_type == "Polygon" and part.area >= MIN_PIECE_M2 and not part.buffer(-CELL_M).is_empty]
        pieces += [[part, level] for part in parts]
        rest = make_valid(rest.difference(unary_union(parts)))
    if not pieces:
        return []
    for part in getattr(rest, "geoms", [rest]):  # strips and corners join the plateau they share the longest border with
        if part.geom_type == "Polygon" and not part.is_empty:
            nearest = min(pieces, key=lambda piece: (-piece[0].buffer(0.02).intersection(part).area, piece[0].distance(part)))
            nearest[0] = nearest[0].union(part)
    return [(turned_back(part, axis), level) for geometry, level in pieces for part in getattr(geometry.buffer(0), "geoms", [geometry.buffer(0)]) if part.area >= 0.05]


def ceiling_mask(points: np.ndarray, grid: Any, upm: float) -> np.ndarray:
    """Pixels of ``grid`` under a ceiling of any height (0.2 m cells)."""
    step = max(1, int(round(0.2 * upm / grid.pixel_size)))
    seen = np.zeros((grid.height // step + 1, grid.width // step + 1), dtype=bool)
    rows, columns = np.floor((grid.max_y - points[:, 1] * upm) / grid.pixel_size / step).astype(int), np.floor((points[:, 0] * upm - grid.min_x) / grid.pixel_size / step).astype(int)
    inside = (rows >= 0) & (rows < seen.shape[0]) & (columns >= 0) & (columns < seen.shape[1])
    seen[rows[inside], columns[inside]] = True
    return seen.repeat(step, axis=0).repeat(step, axis=1)[: grid.height, : grid.width]


def _without_flights(points: np.ndarray, plan: Any, upm: float) -> np.ndarray:
    """Without the undersides of the flights of the storey: they slope like a roof but cover no room."""
    for stair in getattr(plan, "stairs", None) or []:
        if not stair.get("tread_depth_m") or len(stair.get("footprint") or []) < 3:
            continue
        turn = math.radians(float(stair["direction_deg"]))
        slope = float(stair["riser_height_m"]) / float(stair["tread_depth_m"])
        along = (points[:, 0] - float(stair["start"][0]) / upm) * math.cos(turn) + (points[:, 1] - float(stair["start"][1]) / upm) * math.sin(turn)
        below = (float(stair["from_z"]) - plan.floor_z) / upm + slope * along - points[:, 2]
        over = contains_xy(Polygon(np.asarray(stair["footprint"], dtype=float) / upm).buffer(0.30, join_style=2), points[:, 0], points[:, 1])
        points = points[~(over & (below >= WAIST_M[0]) & (below <= WAIST_M[1] * math.hypot(1.0, slope)))]
    return points


def apply_ceilings(plan: Any, points: np.ndarray, storey_m: float) -> None:
    """Write the measured ceiling plateaus (``points``: x, y in metres, height above the floor) into the rooms of ``plan``.

    ``storey_m``: height of the floor above; what is seen higher through a stairwell is the ceiling of another storey, unless
    most of the room is that high."""
    upm = float(plan.units_per_metre)
    outlines = [Polygon(np.asarray(room.polygon["exterior"], dtype=float) / upm).buffer(0) for room in plan.rooms]
    axis = main_axis([outline for outline in outlines if outline.geom_type == "Polygon"])
    points = _without_flights(points, plan, upm)
    planes = roof_planes(turned(points[points[:, 2] <= storey_m], axis))
    for room, outline in zip(plan.rooms, outlines):
        if outline.geom_type != "Polygon":
            continue
        x0, y0, x1, y1 = outline.bounds
        own = points[(points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)]
        own = own[contains_xy(outline, own[:, 0], own[:, 1])]
        if len(own) and np.mean(own[:, 2] > storey_m) < 0.5:
            own = own[own[:, 2] <= storey_m]
        roof = roof_pieces(turned_back(outline, -axis), turned(own, axis), planes, OVER_WALLS_M)
        if roof:  # measured slope by slope: replaces the one or two planes of the structure analysis
            room.ceiling_steps = []
            weighted = area = 0.0
            for part, plane in sorted(roof, key=lambda item: Polygon(item[0].exterior).area):
                part, (a, b, c) = turned_back(part, axis), plane_turned_back(plane, axis)
                own_part = part.intersection(outline)
                if own_part.area < MIN_OWN_M2 and own_part.area < 0.5 * outline.area:
                    continue
                z = a * part.centroid.x + b * part.centroid.y + c
                if own_part.area > 0:
                    weighted, area = weighted + own_part.area * max(a * own_part.centroid.x + b * own_part.centroid.y + c, 0.0), area + own_part.area
                room.ceiling_steps.append({"outline": (np.asarray(part.exterior.coords)[:-1] * upm).tolist(), "z": round(plan.floor_z + z * upm, 4),
                                           **({"plane": [a, b, round(plan.floor_z + c * upm, 5)]} if math.hypot(a, b) > 0 else {})})
            room.ceiling_z, room.ceiling_source = plan.floor_z + weighted / max(area, 1e-9) * upm, "planes"
            room.ceiling_plane, room.ceiling_planes = None, None
            continue
        if room.ceiling_plane is not None or room.ceiling_planes:
            continue
        steps = ceiling_steps(outline, own[own[:, 2] >= MIN_HEIGHT_M], OVER_WALLS_M)
        if not steps:
            continue
        if room.ceiling_source == "level":  # a hall through several storeys is higher than its storey
            room.ceiling_z, room.ceiling_source = plan.floor_z + max(steps, key=lambda item: item[0].area)[1] * upm, "points"
        if len({height for _, height in steps}) > 1:
            room.ceiling_steps = [{"outline": (np.asarray(part.exterior.coords)[:-1] * upm).tolist(), "z": round(plan.floor_z + height * upm, 4)}
                                  for part, height in sorted(steps, key=lambda item: Polygon(item[0].exterior).area)]  # islands before the plateau around them
