# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roofed places outdoors that belong to a storey (a covered terrace, a loggia): their floor, the soffit over it and the band at its
free edges.  They are no rooms: only what was measured above and below is modelled, and no wall is made around them."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from samcloud.scan_cad.roof import main_axis, turned, turned_back

CELL_M = 0.10
LEAST_M2 = 3.0
WIDTH_M = 1.2  # narrower is an eaves soffit or a deep reveal
CLEAR_M = 1.9
FLOOR_REACH_M = 0.35  # of the floor of the storey: a threshold, not the ground a storey below
FLOOR_SEEN = 0.3  # furniture hides much of a terrace
LEVEL_M = 0.05
TOUCH_M = 0.6
BAND_REACH_M = 0.45  # outside the soffit edge
BAND_M = (0.08, 1.0)
WALL_CODES = (100, 103, 104)


def _horizontal(points: np.ndarray, x0: float, y0: float, shape: tuple[int, int], least: int) -> np.ndarray:
    """Height per cell of the lowest surface in it where that is level, else NaN: the tiles over a soffit do not count, a wall goes on upwards."""
    result = np.full(shape, np.nan)
    if not len(points):
        return result
    column = np.floor((points[:, :2] - (x0, y0)) / CELL_M).astype(int)
    inside = ((column >= 0) & (column < shape)).all(axis=1)
    index, height = column[inside, 0] * shape[1] + column[inside, 1], points[inside, 2]
    order = np.lexsort((height, index))
    index, height = index[order], height[order]
    cells, first, count = np.unique(index, return_index=True, return_counts=True)
    if len(cells):
        above = height - np.repeat(height[first + count // 10], count)
        layer = np.add.reduceat((np.abs(above) <= LEVEL_M).astype(int), first)
        next_up = np.add.reduceat(((above > LEVEL_M) & (above <= 4 * LEVEL_M)).astype(int), first)
        level = np.add.reduceat(np.where(np.abs(above) <= LEVEL_M, height, 0.0), first) / np.maximum(layer, 1)
        good = (layer >= least) & (next_up <= 0.25 * layer)
        result.ravel()[cells[good]] = level[good]
    return result


def _box(outline_cells: np.ndarray, x0: float, y0: float) -> Polygon | None:
    """Straight outline (building axes) of a coherent set of cells."""
    cells = unary_union([box(x0 + i * CELL_M, y0 + j * CELL_M, x0 + (i + 1) * CELL_M, y0 + (j + 1) * CELL_M) for i, j in np.argwhere(outline_cells)])
    whole = cells.minimum_rotated_rectangle if cells.area >= 0.85 * cells.envelope.area else None
    if whole is not None:
        return cells.envelope
    # steps shorter than half a metre are noise of the border
    smooth = cells.buffer(0.25, join_style=2).buffer(-0.5, join_style=2).buffer(0.25, join_style=2)
    parts = [part for part in getattr(smooth, "geoms", [smooth]) if part.geom_type == "Polygon"]
    return Polygon(max(parts, key=lambda part: part.area).exterior).simplify(CELL_M) if parts else None


def soffits(points: np.ndarray, taken: Any, x0: float, y0: float, shape: tuple[int, int]) -> list[tuple[np.ndarray, float]]:
    """``(cells, height)`` of the level surfaces overhead outside ``taken`` (rooms, walls, stairs) that are as wide as a place to stay."""
    centres = np.stack(np.meshgrid(x0 + (np.arange(shape[0]) + 0.5) * CELL_M, y0 + (np.arange(shape[1]) + 0.5) * CELL_M, indexing="ij"), axis=-1)
    height = _horizontal(points[points[:, 2] >= CLEAR_M], x0, y0, shape, 3)
    height[contains_xy(taken, centres[..., 0], centres[..., 1])] = np.nan
    found = []
    while np.isfinite(height).sum() * CELL_M**2 >= LEAST_M2:
        values = height[np.isfinite(height)]
        counts, edges = np.histogram(values, bins=np.arange(values.min() - 0.02, values.max() + 0.06, 0.04))
        level = float(np.median(values[np.abs(values - edges[int(np.argmax(counts))] - 0.02) <= LEVEL_M]))
        member = np.abs(height - level) <= 2 * LEVEL_M
        if member.sum() * CELL_M**2 < LEAST_M2:
            break
        size = int(round(WIDTH_M / CELL_M))
        closed = ndimage.binary_closing(np.pad(member, size), np.ones((5, 5)))  # lamps and awning boxes
        wide = ndimage.binary_opening(closed, np.ones((size, size)))[size:-size, size:-size]
        parts, count = ndimage.label(wide)
        found += [(parts == index, level) for index in range(1, count + 1) if (parts == index).sum() * CELL_M**2 >= LEAST_M2]
        height[member] = np.nan
    return found


def _band(outline: Polygon, height: float, points: np.ndarray, solid: Any) -> list[dict[str, Any]]:
    """Fascia at the free edges of a soffit: an upright surface that hangs below it or stands above it."""
    corners, found = np.asarray(outline.exterior.coords), []
    for start, end in zip(corners[:-1], corners[1:]):
        length = float(np.linalg.norm(end - start))
        if length < 1.0:
            continue
        axis = (end - start) / length
        out = np.asarray((axis[1], -axis[0]))
        if outline.contains(Point((start + end) / 2 + out * 0.05)):
            out = -out
        if LineString([start + out * 0.1, end + out * 0.1]).intersection(solid.buffer(0.15)).length >= 0.5 * length:
            continue  # it ends at a wall
        relative = points[:, :2] - start
        along, off = relative @ axis, relative @ out
        near = (along > 0.1) & (along < length - 0.1) & (off > -0.15) & (off < BAND_REACH_M) & (np.abs(points[:, 2] - height) <= BAND_M[1])
        if not near.any():
            continue
        along, off, level = along[near], off[near], points[near, 2]
        best = None
        for at in np.unique(np.round(off / 0.05)) * 0.05:  # upright: one narrow layer over several heights along the whole edge
            layer = np.abs(off - at) <= 0.04
            rows = [int(row) for row in np.unique(np.floor((level[layer] - height) / 0.05))
                    if len(np.unique(np.floor(along[layer & (np.floor((level - height) / 0.05) == row)] / 0.2))) >= 0.6 * (length - 0.2) / 0.2]
            if len(rows) >= 2 and (best is None or len(rows) > len(best[1]) or len(rows) == len(best[1]) and at > best[0]):
                best = (float(at), rows)
        if best is None:
            continue
        bottom, top = height + min(best[1]) * 0.05, height + (max(best[1]) + 1) * 0.05
        if BAND_M[0] <= top - bottom <= BAND_M[1]:
            found.append({"start": start, "end": end, "out": out, "at": best[0], "z": (bottom, top)})
    return found


def covered_places(points: np.ndarray, floors: np.ndarray, rooms: Any, walls: Any, stairs: Any = Polygon()) -> list[dict[str, Any]]:
    """``points`` (x, y, height) of everything but floors overhead and ``floors`` near the level of the storey, metres.

    Returns ``outline``, ``floor``, ``ceiling`` and the ``bands``; no place without a floor seen under it: what hangs over the ground
    a storey below is a balcony or a roof."""
    if rooms.is_empty or not len(points) or not len(floors):
        return []
    axis = main_axis([part for part in getattr(rooms, "geoms", [rooms]) if part.geom_type == "Polygon"])
    points, floors = np.column_stack((turned(points, axis)[:, :2], points[:, 2])), np.column_stack((turned(floors, axis)[:, :2], floors[:, 2]))
    rooms, walls, stairs = (turned_back(area, -axis) for area in (rooms, walls, stairs))
    # between the walls, not beyond them: a wall misses the room by its plaster
    house = unary_union([rooms, walls]).buffer(0.15, join_style=2).buffer(-0.10, join_style=2)
    x0, y0, x1, y1 = house.buffer(8.0).bounds
    shape = (int(math.ceil((x1 - x0) / CELL_M)), int(math.ceil((y1 - y0) / CELL_M)))
    ground = _horizontal(floors, x0, y0, shape, 2)
    result = []
    for cells, height in soffits(points, unary_union([house, stairs.buffer(0.3)]), x0, y0, shape):
        below = ground[cells]
        seen = np.isfinite(below)
        if seen.mean() < FLOOR_SEEN:
            continue
        level = float(np.median(below[seen]))
        if abs(level) > FLOOR_REACH_M or height - level < CLEAR_M or np.mean(np.abs(below[seen] - level) <= 2 * LEVEL_M) < 0.7:
            continue
        outline = _box(cells, x0, y0)
        if outline is None or outline.distance(house) > TOUCH_M:
            continue
        grown = outline.buffer(0.50, join_style=2)  # up to the walls beside it
        bands = _band(outline, height, points, house)
        free = [LineString([band["start"], band["end"]]).buffer(0.50, cap_style=3, join_style=2) for band in bands]
        filled = unary_union([outline, grown.difference(house).intersection(house.buffer(0.51, join_style=2)).difference(unary_union(free))]).difference(house).buffer(0.01, join_style=2).buffer(-0.01, join_style=2)
        filled = filled.buffer(-0.25, join_style=2).buffer(0.25, join_style=2)  # no slits between it and a pier
        filled = max((part for part in getattr(filled, "geoms", [filled]) if part.geom_type == "Polygon"), key=lambda part: part.area, default=None)
        if filled is None or filled.area < LEAST_M2:
            continue
        filled = unary_union([filled, filled.buffer(0.07, join_style=2).intersection(house)]).buffer(0.005, join_style=2).buffer(-0.005, join_style=2).difference(unary_union([rooms, walls])).buffer(-0.06, join_style=2).buffer(0.06, join_style=2)  # flush with the wall
        filled = max((part for part in getattr(filled, "geoms", [filled]) if part.geom_type == "Polygon"), key=lambda part: part.area)
        shape_of = Polygon(filled.exterior).simplify(0.01)
        pieces = []
        for band in bands:
            width = max(0.10, min(0.40, band["at"] + 0.04))
            middle = band["out"] * (band["at"] - width / 2)
            pieces.append({"axis": [(turned(np.append(band[end] + middle, 0.0)[None], -axis)[0, :2]).tolist() for end in ("start", "end")], "width": width, "z": band["z"]})
        result.append({"outline": np.asarray(turned_back(shape_of, axis).exterior.coords)[:-1].tolist(), "floor": level, "ceiling": height, "bands": pieces})
    return result


def add_terraces(plan: Any, source: Path, frame: Any) -> int:
    """Write the covered places of the storey into ``plan.terraces`` (local units, absolute heights)."""
    from samcloud.dxf.las_source import iter_source_chunks

    upm = float(plan.units_per_metre)
    rooms = unary_union([Polygon(np.asarray(room.polygon["exterior"], dtype=float) / upm).buffer(0) for room in plan.rooms])
    walls = unary_union([LineString(np.asarray(wall.centreline, dtype=float) / upm).buffer(wall.thickness_m / 2, cap_style=2) for wall in plan.walls])
    stairs = unary_union([Polygon(np.asarray(stair["footprint"], dtype=float) / upm).buffer(0) for stair in plan.stairs if len(stair.get("footprint") or []) >= 3])
    if rooms.is_empty:
        return 0
    x0, y0, x1, y1 = rooms.buffer(8.0).bounds
    top = (plan.ceiling_z - plan.floor_z if plan.ceiling_z else 2.5 * upm) / upm + 1.2
    over, under = [], []
    for chunk in iter_source_chunks(Path(source), 5_000_000):
        xyz = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))) - (0, 0, plan.floor_z)
        xyz /= upm
        code = np.asarray(chunk.classification)
        near = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1)
        high = near & (xyz[:, 2] >= CLEAR_M - 0.4) & (xyz[:, 2] <= top) & ~np.isin(code, (3, 4, 5))
        low = near & (np.abs(xyz[:, 2]) <= FLOOR_REACH_M) & ~np.isin(code, (3, 4, 5, *WALL_CODES))
        for chosen, parts in ((high, over), (low, under)):
            some = xyz[chosen]
            parts.append(some[np.unique(np.floor(some / 0.03).astype(np.int64), axis=0, return_index=True)[1]])
    places = covered_places(np.vstack(over), np.vstack(under), rooms, walls, stairs) if over else []
    plan.terraces = [{"id": f"T{number:02d}", "outline": (np.asarray(place["outline"]) * upm).tolist(), "floor_z": plan.floor_z + place["floor"] * upm,
                      "ceiling_z": plan.floor_z + place["ceiling"] * upm,
                      "bands": [{"axis": (np.asarray(band["axis"]) * upm).tolist(), "width_m": band["width"], "z_min": plan.floor_z + band["z"][0] * upm, "z_max": plan.floor_z + band["z"][1] * upm}
                                for band in place["bands"]]} for number, place in enumerate(places, 1)]
    return len(places)
