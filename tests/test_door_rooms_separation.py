# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Rooms separated by a wall with a door stay separate in the door-bounded room stage (synthetic, noisy, scale-parametrised).

Pass 2 of the indoor plan (refined openings) used to fold a hall into the living room and an office into the bedroom:
* a floor piece in front of a door (beside the end of the door line, where the wall next to the door was not measured) joined
  the room BEHIND the door, so that room lay on both sides of the door and the door no longer kept the two rooms apart;
* a floor strip of a few cm along the facade reached the next room through the unmeasured end of a partition and made the
  two rooms look open to each other along the whole facade.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from samcloud.ortho.vector.door_rooms import DoorRoomSettings, door_bounded_rooms
from samcloud.ortho.vector.plan_polish import polygon_mask
from samcloud.ortho.vector.raster_grid import RasterGrid

UPMS = (1.0, 0.8124)
SEEDS = (3, 17)
OLD = dict(door_split_reach_m=0.0, merge_wall_clear_m=0.01, sliver_m=0.0, door_side_pieces=False)


def _jitter(rng: np.random.Generator, geometry: Polygon, amount: float = 0.012) -> Polygon:
    """Measurement noise: every rectangle edge shifted by up to ``amount`` (never exactly on a grid line)."""
    minx, miny, maxx, maxy = geometry.bounds
    dx0, dy0, dx1, dy1 = rng.uniform(-amount, amount, 4)
    return box(minx + dx0, miny + dy0, maxx + dx1, maxy + dy1)


def _s(geometry, upm: float):
    return affinity.scale(geometry, xfact=upm, yfact=upm, origin=(0.0, 0.0))


def _door(centre: tuple[float, float], angle: float, width: float, thickness: float, upm: float):
    return SimpleNamespace(kind="DOOR", center=(centre[0] * upm, centre[1] * upm), axis_angle=angle, width=width * upm, wall_thickness=thickness * upm)


def _grid(upm: float) -> RasterGrid:
    pixel = 0.0413
    size = int(round(12.0 / pixel))
    return RasterGrid(min_x=-1.0 * upm, max_y=7.0 * upm, pixel_size=pixel * upm, width=size, height=size)


def _floor(upm: float, grid: RasterGrid, margin: float = 0.15) -> np.ndarray:
    return polygon_mask(_s(box(0.0, 0.0, 9.0, 6.0).buffer(-margin), upm), grid)


def _ring(rng: np.random.Generator) -> list[Polygon]:
    return [_jitter(rng, box(-0.25, -0.25, 9.25, 0.0)), _jitter(rng, box(-0.25, 6.0, 9.25, 6.25)), _jitter(rng, box(-0.25, -0.25, 0.0, 6.25)), _jitter(rng, box(9.0, -0.25, 9.25, 6.25))]


def _containing(rooms: list[Polygon], point: tuple[float, float], upm: float) -> int:
    hits = [index for index, room in enumerate(rooms) if room.buffer(0.02 * upm).contains(_s(box(point[0] - 0.01, point[1] - 0.01, point[0] + 0.01, point[1] + 0.01), upm))]
    assert len(hits) == 1, f"{point} lies in {len(hits)} rooms"
    return hits[0]


def _hall_beside_living_room(rng: np.random.Generator, upm: float):
    """Living room (left) and hall (right) split by a 0.3 m partition at x = 4.5 with a 1.0 m door at y 2.0-3.0.

    The partition is measured above the door (y 3.0-6.0) and below 1.5; the hall cell reaches under the unmeasured stretch
    (y 0-1.5, x 3.6-4.65, the wall there hidden behind furniture), and a column / tall unit (x 3.5-3.6) stands in front of the
    door on the living-room side.  The floor in front of the door (x 3.6-4.35, y 1.5-3.0) is a leftover piece that touches the
    hall more than the living room.
    """
    walls = _ring(rng) + [_jitter(rng, box(4.35, 3.0, 4.65, 6.0)), _jitter(rng, box(3.5, 1.5, 3.6, 2.9))]
    # the measured rooms reach the wall faces (their outlines end a little inside the wall bodies)
    living = unary_union([_jitter(rng, box(-0.03, -0.03, 3.54, 6.03), 0.008), _jitter(rng, box(3.45, 2.92, 4.38, 6.03), 0.008)])
    hall = unary_union([_jitter(rng, box(4.62, -0.03, 9.03, 6.03), 0.008), _jitter(rng, box(3.5, -0.03, 4.72, 1.47), 0.008), _jitter(rng, box(4.33, 1.4, 4.72, 1.97), 0.008)]).difference(living)
    door = _door((4.5, 2.5), math.pi / 2 + rng.uniform(-0.01, 0.01), 1.0, 0.3, upm)
    return [_s(item, upm) for item in walls], [_s(living, upm), _s(hall, upm)], [door]


def _office_beside_bedroom(rng: np.random.Generator, upm: float, gap: float = 0.9):
    """Office (left) and bedroom (right) split by a partition at x 4.4-4.6 without any door; its last ``gap`` m at the facade
    (y = 0) were not measured (desk / wardrobe in front).  Both measured rooms end 5 cm before the walls (floor strips)."""
    walls = _ring(rng) + [_jitter(rng, box(4.4, gap, 4.6, 6.0))]
    office = _jitter(rng, box(0.05, 0.06, 4.35, 5.95))
    bedroom = _jitter(rng, box(4.65, 0.06, 8.95, 5.95))
    return [_s(item, upm) for item in walls], [_s(office, upm), _s(bedroom, upm)]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("upm", UPMS)
def test_floor_in_front_of_a_door_never_joins_the_room_behind_it(upm: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    walls, cores, doors = _hall_beside_living_room(rng, upm)
    grid = _grid(upm)
    rooms, stats = door_bounded_rooms(cores, walls, doors, _floor(upm, grid), grid, upm)
    assert len(rooms) == 2, stats
    living, hall = _containing(rooms, (2.0, 3.0), upm), _containing(rooms, (7.0, 3.0), upm)
    assert living != hall
    assert _containing(rooms, (4.0, 2.5), upm) == living  # in front of the door, living-room side
    assert stats["door_room_pieces_kept_behind_door"] >= 1
    # every m2 of the interior belongs to one room
    assert sum(room.area for room in rooms) / (upm * upm) == pytest.approx(unary_union(rooms).area / (upm * upm), rel=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("upm", UPMS)
def test_old_behaviour_merged_the_hall_into_the_living_room(upm: float, seed: int) -> None:
    """The scenario reproduces the pass-2 merge with the earlier rules (guards the test against becoming trivial)."""
    rng = np.random.default_rng(seed)
    walls, cores, doors = _hall_beside_living_room(rng, upm)
    grid = _grid(upm)
    rooms, _ = door_bounded_rooms(cores, walls, doors, _floor(upm, grid), grid, upm, dataclasses.replace(DoorRoomSettings(), **OLD))
    assert len(rooms) == 1


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("upm", UPMS)
def test_a_facade_strip_through_an_unmeasured_partition_end_does_not_merge_two_rooms(upm: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    walls, cores = _office_beside_bedroom(rng, upm)
    grid = _grid(upm)
    rooms, stats = door_bounded_rooms(cores, walls, [], _floor(upm, grid), grid, upm)
    assert len(rooms) == 2, stats
    office, bedroom = _containing(rooms, (2.0, 3.0), upm), _containing(rooms, (7.0, 3.0), upm)
    assert office != bedroom
    # the strip along the facade belongs to the room it runs along: no room has a tail under the other one
    assert _containing(rooms, (2.0, 0.03), upm) == office and _containing(rooms, (7.0, 0.03), upm) == bedroom
    assert rooms[office].bounds[2] / upm < 4.7 and rooms[bedroom].bounds[0] / upm > 4.3
    old, _ = door_bounded_rooms(cores, walls, [], _floor(upm, grid), grid, upm, dataclasses.replace(DoorRoomSettings(), **OLD))
    assert len(old) == 1  # the earlier rules merged them


@pytest.mark.parametrize("upm", UPMS)
def test_rooms_open_along_a_wide_gap_are_still_one_room(upm: float) -> None:
    """No phantom split: an opening of 1.4 m and more without a door still joins the rooms."""
    rng = np.random.default_rng(5)
    for gap in (1.4, 2.5):
        walls, cores = _office_beside_bedroom(rng, upm, gap=gap)
        grid = _grid(upm)
        rooms, stats = door_bounded_rooms(cores, walls, [], _floor(upm, grid), grid, upm)
        assert len(rooms) == 1, (gap, stats)
        assert rooms[0].area / (upm * upm) == pytest.approx(54.0 - 0.2 * (6.0 - gap), rel=0.03)


@pytest.mark.parametrize("upm", UPMS)
def test_a_room_reaching_round_the_end_of_a_door_line_is_cut_there(upm: float) -> None:
    """One measured room across a doorway whose wall below the door is missing for 0.65 m (beyond the 0.3 m overshoot)."""
    rng = np.random.default_rng(11)
    walls = _ring(rng) + [_jitter(rng, box(4.4, 3.0, 4.6, 6.0)), _jitter(rng, box(4.4, 0.0, 4.6, 1.35))]
    door = _door((4.5, 2.5), math.pi / 2, 1.0, 0.2, upm)
    interior = box(0.05, 0.05, 8.95, 5.95).difference(unary_union([box(4.4, 3.0, 4.6, 6.0), box(4.4, 0.0, 4.6, 1.35)]))
    grid = _grid(upm)
    rooms, stats = door_bounded_rooms([_s(interior, upm)], [_s(item, upm) for item in walls], [door], _floor(upm, grid), grid, upm)
    assert len(rooms) == 2, stats
    assert stats["door_room_cores_cut_reach"] >= 1
    assert _containing(rooms, (2.0, 3.0), upm) != _containing(rooms, (7.0, 3.0), upm)
    old, _ = door_bounded_rooms([_s(interior, upm)], [_s(item, upm) for item in walls], [door], _floor(upm, grid), grid, upm, dataclasses.replace(DoorRoomSettings(), **OLD))
    assert len(old) == 1
