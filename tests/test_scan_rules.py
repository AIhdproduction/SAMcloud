# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Geometric rules on the scan classes, each with the case it must leave alone."""

from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.classification.custom import load_project_classes
from samcloud.engine.export_las import classification_codes
from samcloud.scan import rules, terrain, windows
from samcloud.scan.patches import Scene
from samcloud.scan.persons import MOVED, find_persons
from samcloud.scan.reflections import find_reflections, points_near
from samcloud.scan.rules import (BUILDING, CEILING, DOOR, FENCE, FLOOR, FURNITURE, GROUND, SIDEWALK, STAIRS, STEEL,
                                 WALL, WINDOW)
from samcloud.scan.transfer import NONE, REFLECTION, SUPPRESSED, VOTED
from samcloud.scan.votes import INDOOR, OUTDOOR, Cells, cell_keys

ROAD, LOOSE = 11, 180
STEP = .02


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    config = load_project_classes(tmp_path_factory.mktemp("project"))
    return {INDOOR: classification_codes(config, "indoor"), OUTDOOR: classification_codes(config, "outdoor")}


def box(x, y, z):
    """Grid of cell centres; a single number is a plane."""
    axes = [np.arange(a[0], a[1] - 1e-6, STEP) + STEP / 2 if isinstance(a, tuple) else np.array([a + STEP / 2])
            for a in (x, y, z)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def build(tables, *parts, zone=INDOOR):
    """Scene from (xyz, code, votes, station); votes = {code: share}, default all for the code. Also the parts' rows."""
    xyz = np.concatenate([part[0] for part in parts]).astype(np.float32)
    key, first = np.unique(cell_keys(xyz), return_index=True)
    of = np.concatenate([np.full(len(part[0]), i) for i, part in enumerate(parts)])[first]
    station = np.array([part[3] if len(part) > 3 else 0 for part in parts], np.uint16)[of]
    cells = Cells(key, xyz[first], np.full(len(key), .01, np.float32), station)
    width = max(len(table) for table in tables.values()) - 1
    result = {name: np.zeros(len(key), np.uint8) for name in ("class", "confidence", "fine_term", "flags", "mirror")}
    result |= {"zone": np.full(len(key), zone, np.uint8), "code": np.array([part[1] for part in parts], np.uint8)[of],
               "class_votes": np.zeros((len(key), width), np.uint8)}
    scene = Scene(cells, result, tables)
    for i, part in enumerate(parts):
        for code, share in (part[2] if len(part) > 2 and part[2] else {part[1]: 1.}).items():
            if scene.number[zone, code]:
                result["class_votes"][of == i, scene.number[zone, code] - 1] = round(share * 255)
    result["class"][:] = scene.number[zone, result["code"]]
    result["evidence"] = np.where(result["class"] > 0, VOTED, NONE).astype(np.uint8)
    result["stations"] = (result["class_votes"].max(axis=1) > 0).astype(np.uint8)
    return scene, [np.flatnonzero(of == i) for i in range(len(parts))]


def share(scene, rows, code):
    return (scene.code[rows] == code).mean()


# --------------------------------------------------------------------------- stairs

def flight(steps, rise=.18, going=.28):
    return np.concatenate([np.concatenate((box((i * going, (i + 1) * going), (0, 1), i * rise),
                                           box(i * going, (0, 1), (max(i - 1, 0) * rise, i * rise))))
                           for i in range(steps)])


def test_floor_votes_inside_a_flight_become_stairs(tables):
    steps = flight(6)
    middle = (steps[:, 2] > .5) & (steps[:, 2] < .56)
    scene, (_, tread) = build(tables, (steps[~middle], STAIRS), (steps[middle], FLOOR))
    rules.stairs(scene)
    assert share(scene, tread, STAIRS) > .8  # the rest belongs to the risers


def test_floor_in_front_of_a_flight_stays_floor(tables):
    steps = flight(5)
    scene, (_, floor) = build(tables, (steps + [0, 0, .18], STAIRS), (box((-3, 0), (-2, 3), 0), FLOOR))
    rules.stairs(scene)
    assert share(scene, floor, FLOOR) == 1


def test_level_floor_voted_as_stairs_returns_to_floor(tables):
    scene, (floor, ramp_free) = build(tables, (box((0, 2), (0, 2), 0), STAIRS), (box((5, 7), (0, 2), 0), FLOOR))
    rules.stairs(scene)
    assert share(scene, floor, FLOOR) == 1 and share(scene, ramp_free, FLOOR) == 1


def test_a_ramp_and_two_steps_are_no_flight():
    ramp = box((0, 4), (0, 1.5), 0)
    ramp[:, 2] += ramp[:, 0] * .12
    for xyz in (ramp, flight(2)):
        _, _, verified = rules._treads(xyz)
        assert not verified.any()
    assert rules._treads(flight(4))[2].sum() >= 3
    assert rules._treads(flight(6, rise=.15, going=.5))[2].sum() >= 3  # deep steps of a lecture hall


def test_a_shelf_with_wide_spacing_is_no_flight():
    boards = np.concatenate([box((0, .4), (0, 1), height * .35) for height in range(5)])
    assert not rules._treads(boards)[2].any()


# --------------------------------------------------------------------------- doors

def test_long_locker_front_becomes_furniture_and_a_double_door_stays(tables):
    lockers = box((0, 6), 0, (0, 2))
    doors = box((10, 11.8), 0, (0, 2.1))
    scene, (front, door) = build(tables, (lockers, DOOR, {DOOR: .6, FURNITURE: .3}), (doors, DOOR))
    rules.doors(scene)
    assert share(scene, front, FURNITURE) == 1 and share(scene, door, DOOR) == 1


def test_long_door_run_in_a_larger_wall_becomes_wall(tables):
    plane = box((0, 8), 0, (0, 2.6))
    run = (plane[:, 0] > 2) & (plane[:, 0] < 6) & (plane[:, 2] < 2)
    scene, (_, front) = build(tables, (plane[~run], WALL), (plane[run], DOOR, {DOOR: .5, WALL: .4, FURNITURE: .1}))
    rules.doors(scene)
    assert share(scene, front, WALL) == 1


def test_leaf_inside_a_door_frame_becomes_door_and_the_wall_between_two_doors_stays(tables):
    plane = box((0, 6), 0, (0, 2.6))
    x, low = plane[:, 0], plane[:, 2] < 2.1
    opening = low & (((x > .9) & (x < 2.1)) | ((x > 2.9) & (x < 4.1)))
    post = opening & ((np.abs(x[:, None] - [1, 2, 3, 4]) < .1).any(axis=1) | (plane[:, 2] > 1.9))
    leaf = opening & ~post
    scene, (wall, _, inner) = build(tables, (plane[~post & ~leaf], WALL), (plane[post], DOOR),
                                    (plane[leaf], WINDOW, {WINDOW: .6, FLOOR: .4}))
    windows.door_leaves(scene)
    assert share(scene, inner, DOOR) > .95 and share(scene, wall, WALL) > .95


def test_two_doors_with_a_wall_between_stay(tables):
    scene, (left, _, right) = build(tables, (box((0, 1), 0, (0, 2)), DOOR), (box((1, 3), 0, (0, 2)), WALL),
                                    (box((3, 4), 0, (0, 2)), DOOR))
    rules.doors(scene)
    assert share(scene, left, DOOR) == share(scene, right, DOOR) == 1


# --------------------------------------------------------------------------- windows

def facade():
    """Wall with a window of 1.5 m x 1.2 m whose glass returns nothing: (wall, frame, room behind)."""
    wall = box((0, 4), 0, (0, 2.6))
    hole = (wall[:, 0] > 1.2) & (wall[:, 0] < 2.7) & (wall[:, 2] > .9) & (wall[:, 2] < 2.1)
    inner = (wall[:, 0] > 1.4) & (wall[:, 0] < 2.5) & (wall[:, 2] > 1.1) & (wall[:, 2] < 1.9)
    room = box((1.2, 2.7), 3., (.9, 2.1))
    return wall[~hole], wall[hole & ~inner], room


def test_open_and_undecided_cells_in_the_window_outline_become_window(tables):
    wall, frame, room = facade()
    top = (frame[:, 2] > 1.9) & (np.abs(frame[:, 0] - 1.9) < .2)
    scene, (w, f, t, r) = build(tables, (wall, WALL), (frame[~top], WINDOW), (frame[top], STEEL, {STEEL: .6, WINDOW: .4}),
                                (room, 1, {FLOOR: 0.}))
    windows.windows(scene)
    assert share(scene, t, WINDOW) > .9 and share(scene, w, WALL) == 1
    assert share(scene, r, 1) == 1  # the room behind the glass


def test_a_door_between_windows_keeps_its_class(tables):
    wall, frame, _ = facade()
    door = box((1.6, 2.2), 0, (1.1, 1.9))
    scene, (_, _, d) = build(tables, (wall, WALL), (frame, WINDOW), (door, WALL))
    windows.windows(scene)
    assert share(scene, d, WALL) == 1


def test_window_votes_behind_the_glass_go_to_the_room(tables):
    wall, frame, room = facade()
    scene, (_, f, r) = build(tables, (wall, WALL), (frame, WINDOW), (room, WINDOW, {WINDOW: .7, FURNITURE: .3}))
    windows.find_behind_glass(scene, np.array([[2., -3., 1.5]]))
    assert share(scene, f, WINDOW) == 1 and share(scene, r, FURNITURE) > .7


# --------------------------------------------------------------------------- segments

def test_weak_cells_follow_their_plane_but_a_sure_table_stays(tables):
    floor = box((0, 3), (0, 3), 0)
    weak = (floor[:, 0] > 1) & (floor[:, 0] < 1.4) & (floor[:, 1] > 1) & (floor[:, 1] < 1.4)
    table = box((2, 3), (0, 1), .74)
    scene, (_, w, t) = build(tables, (floor[~weak], FLOOR), (floor[weak], FURNITURE, {FURNITURE: .5, FLOOR: .45}),
                             (table, FURNITURE))
    rules.segments(scene)
    assert share(scene, w, FLOOR) == 1 and share(scene, t, FURNITURE) == 1


def test_segments_protect_a_door_in_the_wall(tables):
    wall = box((0, 5), 0, (0, 2.5))
    door = (wall[:, 0] > 2) & (wall[:, 0] < 2.9) & (wall[:, 2] < 2)
    scene, (_, d) = build(tables, (wall[~door], WALL), (wall[door], DOOR, {DOOR: .5, WALL: .4}))
    rules.segments(scene)
    assert share(scene, d, DOOR) == 1


# --------------------------------------------------------------------------- ground

def test_building_votes_on_the_terrain_become_ground_and_a_table_does_not(tables):
    ground = box((0, 5), (0, 5), 0)
    hole = (np.abs(ground[:, :2] - 4) < .4).all(axis=1)
    scene, (_, h, t) = build(tables, (ground[~hole], SIDEWALK), (ground[hole], BUILDING),
                             (box((1, 2), (1, 2), .6), BUILDING), zone=OUTDOOR)
    terrain.ground(scene)
    assert share(scene, h, SIDEWALK) > .95 and share(scene, t, BUILDING) == 1


def test_a_sure_road_beside_a_sidewalk_stays_and_indoor_floor_is_untouched(tables):
    scene, (road, walk) = build(tables, (box((0, 3), (0, 3), 0), ROAD), (box((3, 6), (0, 3), 0), SIDEWALK), zone=OUTDOOR)
    terrain.ground(scene)
    assert share(scene, road, ROAD) == 1 and share(scene, walk, SIDEWALK) == 1
    scene, (floor,) = build(tables, (box((0, 3), (0, 3), 0), FLOOR))
    terrain.ground(scene)
    assert share(scene, floor, FLOOR) == 1


def test_facade_voted_as_ground_goes_to_its_second_class(tables):
    scene, (_, wall) = build(tables, (box((0, 4), (0, 3), 0), GROUND),
                             (box((0, 4), 3., (0, 3)), GROUND, {GROUND: .6, BUILDING: .4}), zone=OUTDOOR)
    terrain.ground(scene)
    high = wall[scene.xyz[wall, 2] > .5]
    assert share(scene, high, BUILDING) == 1


def garage(tables, ceiling):
    """Floor and forecourt in one plane, the open door at x = 0; each station saw a strip of the other side."""
    floor, strip = box((0, 4), (0, 3), 0), box((0, 1), (0, 3), 0)
    yard, seen = box((-4, 0), (0, 3), 0), box((-1, 0), (0, 3), 0)
    parts = [(floor[floor[:, 0] > 1], FLOOR), (strip, SIDEWALK), (yard[yard[:, 0] < -1], SIDEWALK), (seen, FLOOR)]
    if ceiling:
        parts.append((box((0, 4), (0, 3), 2.4), CEILING))
    scene, rows = build(tables, *parts)
    for part in rows[1:3]:
        scene.zone[part] = OUTDOOR
        scene.result["class"][part] = scene.number[OUTDOOR, SIDEWALK]
    return scene, rows


def test_floor_and_ground_meet_below_the_edge_of_the_ceiling(tables):
    scene, (_, strip, _, seen, _) = garage(tables, ceiling=True)
    curtain = strip[:50]
    scene.result["evidence"][curtain] = SUPPRESSED
    terrain.zones(scene)
    assert (scene.zone[curtain] == OUTDOOR).all()
    assert share(scene, strip, FLOOR) > .85 and share(scene, seen, SIDEWALK) > .85
    assert (scene.result["class"] == scene.number[scene.zone, scene.code]).all()


def test_floor_without_any_ceiling_in_the_scan_stays(tables):
    scene, (floor, *_) = garage(tables, ceiling=False)
    terrain.zones(scene)
    assert share(scene, floor, FLOOR) == 1


def test_steel_with_fence_votes_is_a_fence_and_a_steel_beam_stays(tables):
    mesh, beam = box((0, 3), 0, (0, 1.5)), box((10, 13), 0, (3, 3.3))
    hidden, ground = box((3, 3.15), 0, (.3, 1.5)), box((0, 3), (.02, 2), 0)
    scene, (f, b, h, g) = build(tables, (mesh, STEEL, {STEEL: .6, FENCE: .4}), (beam, STEEL, {STEEL: .9, FENCE: .1}),
                                (hidden, 1, {FLOOR: 0.}), (ground, SIDEWALK), zone=OUTDOOR)
    rules.fences(scene)
    assert share(scene, f, FENCE) == 1 and share(scene, h, FENCE) > .9
    assert share(scene, b, STEEL) == 1 and share(scene, g, SIDEWALK) == 1


def test_a_hedge_beside_a_fence_keeps_its_unseen_cells(tables):
    hedge = 5
    scene, (_, _, unseen) = build(tables, (box((0, 3), 0, (0, 1.5)), FENCE), (box((0, 3), .16, (0, 1.5)), hedge),
                                  (box((0, 3), .12, (0, 1.5)), 1, {FLOOR: 0.}), zone=OUTDOOR)
    rules.fences(scene)
    assert share(scene, unseen, 1) == 1


# --------------------------------------------------------------------------- reflections

SCANNERS = np.array([[2., -2., 1.4], [2.4, 4., 1.4]])


def mirror_scene(tables, behind, station=0):
    """A wall with an opening, a cupboard in front of it and ``behind`` on the other side."""
    wall, frame, _ = facade()
    cupboard = box((1.4, 2.2), (-1., -.6), (1., 1.8))
    shell = np.abs(cupboard - cupboard.mean(axis=0)).max(axis=1) > .17
    return build(tables, (wall, WALL), (frame, WINDOW), (cupboard[shell], FURNITURE), (behind(cupboard[shell]), LOOSE,
                                                                                    None, station))


def mirrored(xyz):
    return xyz * [1, -1, 1] + [0, STEP, 0]


class Points:
    """The points of all stations as ``samcloud.scan.points.PointCloud``."""

    def __init__(self, xyz, station):
        self.xyz, self.station = xyz.astype(np.float32), station
        self.low, self.high = self.xyz.min(axis=0)[None], self.xyz.max(axis=0)[None]

    def chunks(self, blocks):
        return [slice(0, len(self.xyz))] if blocks.any() else []


def test_mirrored_cupboard_is_a_reflection_and_keeps_its_class(tables):
    scene, (*_, ghost) = mirror_scene(tables, mirrored)
    found = find_reflections(scene, SCANNERS, points_near(scene.cells, Points(scene.xyz, scene.cells.station)))
    assert np.isin(found, ghost).all() and len(found) > .7 * len(ghost)


def test_a_real_room_behind_the_glass_is_no_reflection(tables):
    scene, _ = mirror_scene(tables, lambda c: box((1.5, 2.3), (1.7, 2.), (.9, 1.6)))
    assert not len(find_reflections(scene, SCANNERS, points_near(scene.cells, Points(scene.xyz, scene.cells.station))))


@pytest.mark.parametrize("part", [1., .3])
def test_a_surface_another_station_measured_directly_is_real_as_a_whole(tables, part):
    scene, (*_, ghost) = mirror_scene(tables, mirrored)
    ghost = ghost[scene.xyz[ghost, 2] <= np.quantile(scene.xyz[ghost, 2], part)]
    points = Points(np.concatenate((scene.xyz, scene.xyz[ghost])),
                    np.concatenate((scene.cells.station, np.ones(len(ghost), np.uint16))))
    assert not len(find_reflections(scene, SCANNERS, points_near(scene.cells, points)))


# --------------------------------------------------------------------------- persons

def person_scene(tables, thing, station_behind=(1, 2)):
    """``thing`` measured by station 0 alone, two walls behind it by ``station_behind``."""
    walls = [(box((-3, 3), 3., (-2, 2.6)), WALL, None, station_behind[0]),
             (box(-3., (-3, 3), (-2, 2.6)), WALL, None, station_behind[1])]
    return build(tables, (thing, LOOSE), *walls)


def body():
    angle, z = np.meshgrid(np.arange(0, 2 * np.pi, .1), np.arange(.05, 1.75, STEP))
    return np.column_stack((.2 * np.cos(angle).ravel(), .2 * np.sin(angle).ravel(), z.ravel()))


ROOM = np.array([[2., -2., 1.5], [0., -2.5, 1.5], [2.5, 0., 1.5]])


def test_person_that_another_station_looked_through(tables):
    scene, (person, *_) = person_scene(tables, body())
    found = find_persons(scene, ROOM, person)
    assert np.isin(found, person).all() and len(found) > .9 * len(person)


def test_background_of_a_person_who_is_only_in_the_image_stays(tables):
    scene, (_, wall, _) = person_scene(tables, body(), station_behind=(0, 2))
    assert not len(find_persons(scene, ROOM, wall))


def test_what_another_station_measured_too_is_no_person(tables):
    column = body()
    scene, (own, *_) = build(tables, (column[::2], LOOSE, None, 0), (column[1::2], LOOSE, None, 1),
                             (box((-3, 3), 3., (-2, 2.6)), WALL, None, 1))
    assert len(find_persons(scene, ROOM, own)) < .1 * len(own)


# --------------------------------------------------------------------------- the hook

def test_hook_changes_nothing_else_and_reports(tables, tmp_path):
    lockers = box((0, 6), 0, (0, 2))
    curtain = box((8, 13), 0, (0, 2))
    scene, (front, hidden) = build(tables, (lockers, DOOR, {DOOR: .6, FURNITURE: .3}), (curtain, DOOR))
    result = scene.result
    result["evidence"][hidden] = SUPPRESSED
    xyz, votes = scene.xyz.copy(), result["class_votes"].copy()
    workspace = SimpleNamespace(mode="slam", dense=tmp_path / "products" / "dense", origin=np.zeros(3), stations=[])
    report = rules.apply_rules(scene.cells, result, workspace, only=rules.RULES)
    assert list(report) == list(rules.RULES)
    assert report["doors"]["changed"] == len(front) and report["doors"]["changes"] == {f"{DOOR}->{FURNITURE}": len(front)}
    assert share(scene, hidden, DOOR) == 1  # curtains keep their marker
    assert (result["class"] == scene.number[INDOOR, result["code"]]).all()
    assert np.array_equal(xyz, scene.cells.xyz) and np.array_equal(votes, result["class_votes"])
    assert not result["flags"].any()  # reflections and persons need fixed stations


def test_hook_refuses_unknown_rules(tmp_path):
    with pytest.raises(ValueError, match="Unknown scan rules"):
        rules.apply_rules(None, {}, SimpleNamespace(dense=tmp_path / "products" / "dense"), only=("walls",))


def test_flags_do_not_overlap():
    assert MOVED & REFLECTION == 0 and CEILING not in rules._PROTECTED


@pytest.mark.parametrize(("shape", "ends"), [("hedge", 5), ("bench", 117), ("fence", 77), ("front door", 103), ("shed door", 103), ("plant indoors", 117)])
def test_hedge_and_fence_in_the_open_air_are_no_furniture_and_no_door(tables, shape, ends):
    from samcloud.scan.open_air import open_air

    random = np.random.default_rng(0)
    room = (box((0, 4), (0, 4), 2.5), CEILING)
    yard = (box((8, 20), (0, 12), 0.0), 2)
    leaves = lambda x: (random.uniform((x, 1, 0), (x + 1.5, 4, 2.2), (6000, 3)).astype(np.float32), FURNITURE)
    thing = {"hedge": leaves(9.0), "plant indoors": leaves(1.0), "bench": (box((9, 11), (2, 2.6), 0.45), FURNITURE),
             "fence": (box((9, 15), 5.0, (0, 1.2)), DOOR), "front door": (box(4.2, (1, 2), (0, 1.6)), DOOR), "shed door": (box((9, 9.9), 5.0, (0, 2.0)), DOOR)}[shape]
    scene, (_, rows, outside) = build(tables, room, thing, yard)
    scene.zone[outside] = OUTDOOR
    open_air(scene)
    codes, sizes = np.unique(scene.code[rows], return_counts=True)
    assert codes[sizes.argmax()] == ends and sizes.max() > 0.95 * len(rows)
