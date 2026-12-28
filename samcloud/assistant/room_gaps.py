# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Room outlines that end short of the wall.

An outline stored by an edit was drawn around the walls and openings of its time.  When one of them is gone (deleted, or no longer
found by a new computation), the place it took belongs to no room and to no wall.  :func:`close_room_gaps` gives such a place back to
the room beside it.  What the automatic plan never saw as floor, wall or opening stays free: a shaft, a column, an unscanned corner."""

from __future__ import annotations

from itertools import combinations
import logging
import math
from typing import Any

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

LOGGER = logging.getLogger(__name__)
CLOSE_M = 0.05  # slits this narrow do not make a place open to the outside
MIN_WIDTH_M = 0.10  # narrower strips are the tolerance between a floor edge and a wall face
MIN_AREA_M2 = 0.02
KNOWN_SHARE = 0.6  # share of the place the automatic plan shows as floor, wall or opening
OPEN_SHARE = 0.25  # share of its outline without a wall towards the room it goes to
TOUCH_M = 0.01
MIN_OVERLAP_M2, MAX_OVERLAP_M2 = 0.001, 0.1


def _parts(geometry: Any) -> list[Polygon]:
    return [part for part in getattr(geometry, "geoms", [geometry]) if isinstance(part, Polygon) and not part.is_empty]


def _walls_and_openings(plan: Any) -> tuple[list[Any], list[Any]]:
    """Footprints of the walls and those of the openings (local units)."""
    from samcloud.assistant.edits import wall_band
    from samcloud.assistant.visible_guard import _indoor_volume, _safe

    upm = float(plan.units_per_metre or 1.0)
    bands = [band for wall in plan.walls if (band := _safe(wall_band, wall, upm)) is not None]
    volumes = [volume for opening in plan.openings if (volume := _safe(_indoor_volume, plan, "opening", opening)) is not None]
    return bands, [affinity.scale(volume[0], upm, upm, origin=(0, 0)) for volume in volumes]


def _solid(plan: Any) -> list[Polygon]:
    bands, volumes = _walls_and_openings(plan)
    return bands + volumes


def _rooms(plan: Any) -> dict[str, Polygon]:
    from samcloud.assistant.edits import _room_polygon

    return {room.id: polygon for room in plan.rooms if (polygon := _room_polygon(room)) is not None}


def room_gaps(plan: Any) -> list[Polygon]:
    """The enclosed places (local units) that belong to no room, wall or opening."""
    upm = float(plan.units_per_metre or 1.0)
    taken = unary_union([*_rooms(plan).values(), *_solid(plan)])
    found = []
    for part in _parts(taken.buffer(CLOSE_M * upm, join_style=2)):
        for ring in part.interiors:
            free = Polygon(ring).buffer(CLOSE_M * upm * 1.01, join_style=2).difference(taken)
            found += [gap for gap in _parts(free) if gap.area >= MIN_AREA_M2 * upm * upm and not gap.buffer(-MIN_WIDTH_M / 2.0 * upm).is_empty]
    return found


def _part_rooms(plan: Any, rooms: dict[str, Polygon], fixed: set[str]) -> None:
    """Outlines stored by different edits may overlap by a few centimetres: the larger room gives the strip up."""
    from samcloud.assistant.edits_full import _set_room_geometry

    unit = float(plan.units_per_metre or 1.0) ** 2
    for first, second in combinations(list(rooms), 2):
        if not MIN_OVERLAP_M2 * unit < rooms[first].intersection(rooms[second]).area <= MAX_OVERLAP_M2 * unit:
            continue
        for key, other in sorted(((first, second), (second, first)), key=lambda pair: -rooms[pair[0]].area):
            parts = _parts(rooms[key].difference(rooms[other]))
            if key in fixed or not parts:
                continue
            rest = max(parts, key=lambda part: part.area)
            if sum(part.area for part in parts) - rest.area <= MIN_OVERLAP_M2 * unit:
                rooms[key] = rest
                _set_room_geometry(plan, next(room for room in plan.rooms if room.id == key), rest)
                break


def _rooms_end_at_walls(plan: Any, base: Any, rooms: dict[str, Polygon], fixed: set[str]) -> None:
    """An outline stored around a wall that a new computation placed elsewhere runs through that wall: it ends at the wall again.

    Outlines the user drew (``fixed``) and those the automatic plan has itself stay."""
    from samcloud.assistant.edits_full import _set_room_geometry

    upm = float(plan.units_per_metre or 1.0)
    scale = upm / float(base.units_per_metre or 1.0)
    automatic = [affinity.scale(polygon, scale, scale, origin=(0, 0)) for polygon in _rooms(base).values()]
    bands, volumes = _walls_and_openings(plan)
    walls = unary_union(bands).difference(unary_union(volumes)) if volumes else unary_union(bands)
    for key, polygon in list(rooms.items()):
        if key in fixed or any(polygon.symmetric_difference(other).area <= 0.01 * polygon.area for other in automatic):
            continue
        inside = max(_parts(polygon.difference(walls)), key=lambda part: part.area, default=None)
        if inside is None or inside.area < 0.5 * polygon.area:
            continue
        deep = polygon.difference(inside).buffer(-CLOSE_M / 2.0 * upm, join_style=2)
        if deep.area < MIN_AREA_M2 * upm * upm:
            continue
        cut = max(_parts(polygon.difference(deep.buffer(CLOSE_M / 2.0 * upm * 1.02, join_style=2))), key=lambda part: part.area)
        rooms[key] = cut
        _set_room_geometry(plan, next(room for room in plan.rooms if room.id == key), cut)
        LOGGER.info("room %s ends at the wall again: %.2f m2 lay in or behind a wall", key, (polygon.area - cut.area) / (upm * upm))


def drop_covered_walls(plan: Any, base: Any, share: float = 0.8, angle_deg: float = 5.0) -> list[str]:
    """Take away the automatic wall pieces an edit drew a longer wall over: one wall is there, not two.

    Only a piece that still stands as computed, holds no opening and lies inside one wall that an edit made or changed."""
    from samcloud.assistant.edits import wall_band

    upm = float(plan.units_per_metre or 1.0)
    first = {wall.id: (wall.centreline, wall.thickness_m) for wall in base.walls}
    hosts = {opening.host_wall_id for opening in plan.openings}

    def direction(wall: Any) -> np.ndarray:
        line = np.asarray(wall.centreline, dtype=float)
        return (line[-1] - line[0]) / max(float(np.linalg.norm(line[-1] - line[0])), 1e-12)

    changed = [wall for wall in plan.walls if first.get(wall.id) != (wall.centreline, wall.thickness_m)]
    gone = []
    for wall in list(plan.walls):
        if wall in changed or wall.id in hosts:
            continue
        band = wall_band(wall, upm)
        for other in changed:
            if (abs(float(direction(wall) @ direction(other))) >= math.cos(math.radians(angle_deg))
                    and band.intersection(wall_band(other, upm)).area >= share * band.area):
                plan.walls.remove(wall)
                gone.append(str(wall.id))
                break
    return gone


def close_room_gaps(plan: Any, base: Any, keep: list[Polygon] | None = None) -> list[tuple[str, float]]:
    """Extend the rooms of ``plan`` (in place) over the places an edit or a new computation left free; [(room id, m2)].

    ``base``: the automatic plan.  ``keep``: outlines (metres) the user drew; a room that still has one is not changed."""
    from samcloud.assistant.edits_full import _set_room_geometry

    upm = float(plan.units_per_metre or 1.0)
    scale = upm / float(base.units_per_metre or 1.0)
    rooms = _rooms(plan)
    drawn = [affinity.scale(outline, upm, upm, origin=(0, 0)) for outline in keep or []]
    fixed = {key for key, polygon in rooms.items()
             if any(polygon.intersection(outline).area >= 0.95 * polygon.union(outline).area for outline in drawn)}
    _rooms_end_at_walls(plan, base, rooms, fixed)
    _part_rooms(plan, rooms, fixed)
    gaps = room_gaps(plan)
    if not gaps:
        return []
    known = affinity.scale(unary_union([*_rooms(base).values(), *_solid(base)]), scale, scale, origin=(0, 0))
    done: list[tuple[str, float]] = []
    for gap in gaps:
        if gap.intersection(known).area < KNOWN_SHARE * gap.area:
            continue
        beside = [(gap.boundary.intersection(polygon.buffer(TOUCH_M * upm)).length, key) for key, polygon in rooms.items()]
        shared, room_id = max(beside, default=(0.0, ""))
        if shared < OPEN_SHARE * gap.length or room_id in fixed:
            continue
        others = [polygon for key, polygon in rooms.items() if key != room_id]
        joint = gap.buffer(1e-4 * upm, join_style=2).difference(unary_union(others)) if others else gap.buffer(1e-4 * upm, join_style=2)
        whole = rooms[room_id].union(joint).buffer(0)
        if not isinstance(whole, Polygon) or len(whole.interiors) > len(rooms[room_id].interiors):
            continue
        _set_room_geometry(plan, next(room for room in plan.rooms if room.id == room_id), whole)
        rooms[room_id] = whole
        done.append((room_id, round(gap.area / (upm * upm), 2)))
        LOGGER.info("room %s reaches the wall again: %.2f m2 were in no room", room_id, gap.area / (upm * upm))
    return done


__all__ = ["close_room_gaps", "room_gaps"]
