# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Openings read from the station panoramas: projection, rectangles, agreement, and everything that only looks like an opening."""

import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from samcloud.dxf.las_source import Frame
from samcloud.scan.cameras import Camera
from samcloud.scan.panoramas import Panorama
from samcloud.scan.views import plan_views
from samcloud.scan_cad import photo_openings as po
from samcloud.scan_cad.walls import ScanFace, ScanWall, ScanWalls

LENGTH, TOP = 6.0, 2.6


# ------------------------------------------------------------------------------------------------ wall pictures by ray casting

def picture(eye, items, *, name="1", outdoor=False, passed=(), wall=po.OTHER):
    """What a camera at ``eye`` (along, distance, height) shows of the wall plane.  ``items``: (label, plane, left, right, low, high),
    upright rectangles in the plane at distance ``plane`` from the wall (positive on the side of +normal); the nearest one wins."""
    rows, columns = round(TOP / po.CELL_M), round(LENGTH / po.CELL_M)
    u, h = np.meshgrid((np.arange(columns) + 0.5) * po.CELL_M, (np.arange(rows) + 0.5) * po.CELL_M)
    label = np.full(u.shape, wall, np.uint8)
    away = np.full(u.shape, np.inf)
    beyond = np.zeros(u.shape, bool)
    for kind, plane, left, right, low, high in items:
        t = (eye[1] - plane) / eye[1]
        at, up = eye[0] + (u - eye[0]) * t, eye[2] + (h - eye[2]) * t
        hit = (at >= left) & (at < right) & (up >= low) & (up < high) & (t > 0) & (t < away)
        label[hit], away[hit] = kind, t
        if t < 1 and abs(plane) > po.IN_WALL_M:
            label[hit] = po.UNSEEN
    for left, right, low, high in passed:
        beyond |= (u >= left) & (u < right) & (h >= low) & (h < high)
    return po.WallPicture(label, np.where(label == po.WINDOW, 0.9, 0.0).astype(np.float32), beyond, np.asarray(eye, float), outdoor, name)


NOTHING = np.zeros((0, 2))


def outline(left, right, low, high, step=0.03):
    across, up = np.arange(left, right, step), np.arange(low, high, step)
    return np.vstack([np.column_stack((across, np.full(len(across), v))) for v in (low, high)] + [np.column_stack((np.full(len(up), v), up)) for v in (left, right)])


def test_two_stations_show_a_window_at_one_place():
    glass = [(po.WINDOW, 0.0, 2.0, 3.2, 0.9, 2.1)]
    found = po.find_windows([picture((1.0, 3.0, 1.5), glass, name="1"), picture((5.0, 4.0, 1.5), glass, name="2")], NOTHING)
    assert len(found) == 1 and set(found[0].stations) == {"1", "2"}
    assert (found[0].left, found[0].right, found[0].sill, found[0].head) == pytest.approx((2.0, 3.2, 0.9, 2.1), abs=0.03)


def test_the_glass_may_stand_behind_the_middle_of_the_wall():
    glass = [(po.WINDOW, -0.20, 2.0, 3.2, 0.9, 2.1)]
    found = po.find_windows([picture((0.2, 3.0, 1.5), glass, name="1"), picture((5.5, 3.0, 1.5), glass, name="2")], NOTHING)
    assert len(found) == 1 and (found[0].left, found[0].right) == pytest.approx((2.0, 3.2), abs=0.06)


def test_one_station_needs_the_points_of_the_frame():
    alone = [picture((2.0, 3.0, 1.5), [(po.WINDOW, 0.0, 2.0, 3.2, 0.9, 2.1)])]
    assert po.find_windows(alone, NOTHING) == []
    assert len(po.find_windows(alone, outline(2.0, 3.2, 0.9, 2.1))) == 1


def test_two_views_from_one_direction_are_one_view():
    glass = [(po.WINDOW, 0.0, 2.0, 3.2, 0.9, 2.1)]
    assert po.find_windows([picture((2.0, 3.0, 1.5), glass, name="1"), picture((2.05, 3.1, 1.5), glass, name="2")], NOTHING) == []


def test_fields_between_posts_are_single_windows():
    glass = [(po.WINDOW, 0.0, 0.6 + 1.5 * i, 1.9 + 1.5 * i, 0.9, 2.1) for i in range(3)]
    views = [picture((x, 3.0, 1.5), glass, name=str(x)) for x in (1.0, 5.0)]
    for view in views:  # the mask runs on over the posts, only its score drops there
        gap = (view.label != po.WINDOW) & (np.arange(view.label.shape[0])[:, None] >= 46) & (np.arange(view.label.shape[0])[:, None] < 104)
        gap[:, :32], gap[:, 240:] = False, False
        view.label[gap], view.window[gap] = po.WINDOW, 0.5
    found = sorted(po.find_windows(views, NOTHING), key=lambda item: item.left)
    assert [round(item.width, 1) for item in found] == [1.3, 1.3, 1.3]


def test_windows_far_away_that_melt_together_are_not_one_window():
    slab = [(po.WINDOW, 0.0, 1.0, 3.9, 0.9, 2.1)]
    clear = [(po.WINDOW, 0.0, 1.0, 2.35, 0.9, 2.1)]
    views = [picture((0.5, 5.0, 1.5), slab, name="1"), picture((5.5, 5.0, 1.5), slab, name="2"), picture((1.0, 9.0, 1.5), clear, name="3")]
    assert not [item for item in po.find_windows(views, NOTHING) if item.width > 2.0]


# ---- what only looks like a window

def test_a_window_seen_through_another_opening_moves_along_the_wall():
    beyond = [(po.WINDOW, -4.0, 2.0, 3.4, 0.5, 2.2)]
    views = [picture((1.5, 3.0, 1.5), beyond, name="1"), picture((4.0, 3.0, 1.5), beyond, name="2")]
    assert all(po.window_rectangles(view) for view in views)  # each one alone would pass
    assert po.find_windows(views, NOTHING) == []


def test_a_reflection_in_glass_moves_along_the_wall():
    mirrored = [(po.WINDOW, -2.5, 2.0, 3.0, 0.8, 2.0)]  # the window of the opposite wall, as far behind the glass as it is before it
    assert po.find_windows([picture((1.0, 2.5, 1.5), mirrored, name="1"), picture((4.0, 2.5, 1.5), mirrored, name="2")], NOTHING) == []


@pytest.mark.parametrize("kind", [po.MIRROR, po.OBJECT], ids=["mirror", "cupboard, screen or picture"])
def test_a_station_that_shows_something_else_there_forbids_the_window(kind):
    glass = (po.WINDOW, 0.0, 2.0, 3.2, 0.9, 2.1)
    views = [picture((x, 3.0, 1.5), [glass], name=str(x)) for x in (1.0, 5.0)]
    assert po.find_windows(views, NOTHING)
    assert po.find_windows([*views, picture((3.0, 2.0, 1.5), [(kind, 0.0, 2.0, 3.2, 0.9, 2.1)], name="3")], NOTHING) == []


def test_as_many_stations_that_show_a_wall_there_forbid_the_window():
    glass = [(po.WINDOW, 0.0, 2.0, 3.2, 0.9, 2.1)]
    views = [picture((x, 3.0, 1.5), glass, name=str(x)) for x in (1.0, 5.0)]
    assert po.find_windows([*views, picture((3.0, 2.0, 1.5), []), picture((2.0, 2.0, 1.5), [])], NOTHING) == []


# ------------------------------------------------------------------------------------------------ doors

def doorway(left=2.0, right=2.9, head=2.05, *, jambs=True, lintel=True, back=False):
    """Points of a wall (along, height) with a doorway."""
    u, h = np.meshgrid(np.arange(0.0, LENGTH, 0.02), np.arange(0.0, TOP, 0.02))
    points = np.column_stack((u.ravel(), h.ravel()))
    hole = (points[:, 0] > left) & (points[:, 0] < right) & (points[:, 1] < head)
    if not jambs:
        hole |= (points[:, 0] > left) & (points[:, 1] < head)
    if not lintel:
        hole |= (points[:, 0] > left) & (points[:, 0] < right)
    return points if back else points[~hole]


def test_a_doorway_is_measured_from_its_jambs_and_lintel():
    hole, = po.framed_holes(doorway(), LENGTH)
    assert (hole.left, hole.right, hole.sill, hole.head) == pytest.approx((2.0, 2.9, 0.0, 2.05), abs=0.03)


def test_a_hole_with_a_low_jamb_is_no_doorway():
    """A parapet beside a passage: something on both sides and a beam above, but no jamb as high as a door."""
    points = doorway()
    low = points[(points[:, 0] <= 1.0) | (points[:, 0] > 2.0) | (points[:, 1] < 0.8) | (points[:, 1] > 2.05)]
    assert po.framed_holes(low, LENGTH) == []


@pytest.mark.parametrize("points", [doorway(back=True), doorway(jambs=False), doorway(lintel=False), doorway(right=2.4), doorway(right=4.0), doorway(head=1.5), doorway(head=2.56)],
                         ids=["wall", "no jamb", "no lintel", "slot", "gate", "hatch", "up to the ceiling"])
def test_no_doorway(points):
    assert po.framed_holes(points, LENGTH) == []


def test_a_strip_on_the_glass_of_a_door_is_no_lintel():
    strip = np.column_stack((np.arange(2.0, 2.9, 0.02), np.full(45, 1.92)))
    hole, = po.framed_holes(np.vstack((doorway(head=2.17), strip)), LENGTH)
    assert hole.head == pytest.approx(2.17, abs=0.03)
    assert po.framed_holes(np.vstack((doorway(lintel=False), strip)), LENGTH) == []


def test_the_lower_end_of_a_window_of_the_next_storey_is_no_window():
    def shown(low):
        items = [(po.WINDOW, 0.0, 2.0, 3.2, low, 5.0)]
        return po.find_windows([picture((0.5, 3.0, 1.5), items, name="1"), picture((5.0, 3.0, 1.5), items, name="2")], NOTHING)

    assert shown(2.0) == [] and len(shown(0.9)) == 1


def test_a_door_needs_its_picture_and_a_view_through_it():
    hole, = po.framed_holes(doorway(), LENGTH)
    frame = [(po.DOOR, 0.0, 1.88, 2.0, 0.0, 2.17), (po.DOOR, 0.0, 2.9, 3.02, 0.0, 2.17), (po.DOOR, 0.0, 1.88, 3.02, 2.05, 2.17)]
    through = [(2.0, 2.9, 0.0, 2.05)]
    assert po.door_shown([picture((2.4, 2.0, 1.5), frame, passed=through)], hole) == ("1",)
    assert po.door_shown([picture((2.4, 2.0, 1.5), [], passed=through)], hole) == ()  # a passage: the walls tell it, not the picture
    assert po.door_shown([picture((2.4, 2.0, 1.5), frame)], hole) == ()  # a niche or a cupboard: nobody looks through it


@pytest.mark.parametrize("kind", [po.MIRROR, po.OBJECT], ids=["mirror", "cupboard"])
def test_the_door_of_a_cupboard_or_a_mirror_is_no_door(kind):
    hole, = po.framed_holes(doorway(), LENGTH)
    front = [(po.DOOR, 0.0, 1.88, 2.4, 0.0, 2.17), (kind, 0.0, 2.4, 3.02, 0.0, 2.17)]
    assert po.door_shown([picture((2.4, 2.0, 1.5), front, passed=[(2.0, 2.9, 0.0, 2.05)])], hole) == ()


# ------------------------------------------------------------------------------------------------ a whole scan

FLOOR_Z = 10.0
ORIGIN = np.array([100.0, 200.0, 0.0])  # the panoramas have reduced coordinates


class _Evidence:
    """Stored masks of one panorama: windows and doors as boxes in space, seen from the camera."""

    def __init__(self, boxes, persons=()):
        self.boxes, self.persons = boxes, persons

    def load(self, panorama, plan, view):
        size = 448
        rays = view.rays(size).reshape(-1, 3) @ panorama.rotation.T
        if plan == "movers":
            return self._scores(panorama, rays, size, [(0, *box) for box in self.persons], 2), None
        return self._scores(panorama, rays, size, self.boxes, 5), None

    @staticmethod
    def _scores(panorama, rays, size, boxes, count):
        scores = np.zeros((count, size * size), np.uint8)
        for row, wall_y, x0, x1, z0, z1 in boxes:
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (wall_y - panorama.centre[1]) / rays[:, 1]
                hit = panorama.centre + rays * t[:, None]
            scores[row, (t > 0) & (hit[:, 0] > x0) & (hit[:, 0] < x1) & (hit[:, 2] > z0) & (hit[:, 2] < z1)] = 230
        return scores.reshape(count, size, size)


CODES = np.array([po.OTHER, po.DOOR, po.WINDOW, po.MIRROR, po.OBJECT], np.uint8)  # wall, door, window, mirror, furniture


def station(tmp_path, number, place, boxes, *, outdoor=False, wall_y=0.0, persons=()):
    """A camera at ``place`` (plan) in front of the wall plane y = ``wall_y``; the depths are those of that plane."""
    camera = Camera("sphericalRepresentation", {"imageWidth": 720, "imageHeight": 360, "pixelWidth": math.pi / 360, "pixelHeight": math.pi / 360})
    centre = np.asarray(place, float) + (0.0, 0.0, FLOOR_Z) + ORIGIN
    size, path = 200, tmp_path / f"panorama_{number}.npy"
    from samcloud.scan.views import cube_rotations

    front = np.zeros((6, size, size), np.float32)
    axis = ((np.arange(size) + 0.5) * 2 / size - 1)
    x, y = np.meshgrid(axis, axis)
    for face, rotation in enumerate(cube_rotations().values()):
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ rotation.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (wall_y + ORIGIN[1] - centre[1]) / rays[..., 1]
        front[face] = np.where((t > 0) & (t < 60), t, 0)
    np.save(path, front)
    panorama = Panorama(number, 0, camera, np.eye(3), centre, plan_views(camera), [], None, path, None)
    moved = [(row, y + ORIGIN[1], x0 + ORIGIN[0], x1 + ORIGIN[0], z0 + FLOOR_Z, z1 + FLOOR_Z) for row, y, x0, x1, z0, z1 in boxes]
    people = [(y + ORIGIN[1], x0 + ORIGIN[0], x1 + ORIGIN[0], z0 + FLOOR_Z, z1 + FLOOR_Z) for y, x0, x1, z0, z1 in persons]
    evidence = _Evidence(moved, people)
    return po.Station(panorama, evidence, evidence, CODES, np.array([True, False, False, False, False]), np.asarray(place, float), outdoor)


def to_reduced(place):
    return np.asarray(place) + (0.0, 0.0, FLOOR_Z) + ORIGIN


def storey(*, exterior=True, points=None, room_behind=False, thickness=0.30):
    """An outer wall along x (y = -0.15 .. 0.15) with a room on the side of +y."""
    face = ScanFace(np.array([0.0, thickness / 2]), np.array([6.0, thickness / 2]), np.array([0.0, 1.0]), solid=np.ones(120, bool))
    x, y = np.meshgrid(np.arange(0.0, 6.0, 0.1), np.arange(-4.0 if room_behind else 0.2, 4.0, 0.1))
    room = np.column_stack((x.ravel(), y.ravel()))
    return ScanWalls([face], [ScanWall(0, 0.0, 6.0, thickness, exterior, "two-sided")], ceiling=np.column_stack((room, np.full(len(room), 2.5))),
                     floor=room, frames=np.zeros((0, 4)) if points is None else points)


WINDOW_BOX = (2, 0.0, 2.0, 3.2, 0.9, 2.1)


def rim(left, right, low, high, across):
    """Points of a window frame 6 cm wide at the depth ``across``."""
    return np.vstack([np.column_stack((line[:, 0], np.full(len(line), across), line[:, 1], np.full(len(line), 104.0)))
                      for by in (0.03, 0.05, 0.07) for line in [outline(left + by, right - by, low + by, high - by)]])


def run(stations, scan, openings=()):
    return po._photo_openings(stations, to_reduced, 2.5, scan, list(openings), 1.0)


def test_the_masks_of_the_panoramas_become_a_window_of_the_plan(tmp_path):
    views = [station(tmp_path, 1, (1.0, 3.0, 1.5), [WINDOW_BOX]), station(tmp_path, 2, (5.0, 2.5, 1.5), [WINDOW_BOX])]
    window, = run(views, storey(points=rim(2.0, 3.2, 0.9, 2.1, 0.0)))
    assert window.kind == "WINDOW" and window.evidence == po.PHOTO_WINDOW and window.wall_thickness == 0.30
    assert (*window.center, window.width, window.sill_m, window.head_m) == pytest.approx((2.6, 0.0, 1.2, 0.9, 2.1), abs=0.05)


def test_a_poster_in_front_of_the_wall_and_glass_between_two_rooms_are_no_windows(tmp_path):
    views = [station(tmp_path, 1, (1.0, 3.0, 1.5), [WINDOW_BOX]), station(tmp_path, 2, (5.0, 2.5, 1.5), [WINDOW_BOX])]
    assert run(views, storey(points=rim(2.0, 3.2, 0.9, 2.1, 0.17))) == []  # it hangs on the wall
    assert run(views, storey()) == []  # nothing was measured there and nobody saw it from outdoors
    assert run(views, storey(points=rim(2.0, 3.2, 0.9, 2.1, 0.0), room_behind=True)) == []
    assert run(views, storey(points=rim(2.0, 3.2, 0.9, 2.1, 0.0), exterior=False)) == []


def test_a_known_opening_is_not_drawn_twice_and_a_camera_of_the_next_storey_does_not_count(tmp_path):
    views = [station(tmp_path, 1, (1.0, 3.0, 1.5), [WINDOW_BOX]), station(tmp_path, 2, (5.0, 2.5, 1.5), [WINDOW_BOX])]
    scan = storey(points=rim(2.0, 3.2, 0.9, 2.1, 0.0))
    assert run(views, scan, [SimpleNamespace(center=(2.5, 0.0), width=1.0, axis_angle=0.0)]) == []
    above = [station(tmp_path, 3, (1.0, 3.0, 4.5), [WINDOW_BOX]), station(tmp_path, 4, (5.0, 2.5, 4.5), [WINDOW_BOX])]
    assert po.wall_picture(above[0], np.zeros(2), np.array([1.0, 0.0]), 6.0, 2.5, to_reduced) is None
    assert run(above, scan) == []


def test_a_person_in_front_of_the_wall_hides_it(tmp_path):
    view = station(tmp_path, 1, (1.0, 3.0, 1.5), [WINDOW_BOX], persons=[(0.0, 2.0, 3.0, 0.0, 1.8)])
    label = po.wall_picture(view, np.zeros(2), np.array([1.0, 0.0]), 6.0, 2.5, to_reduced).label
    assert label[60, 125] == po.UNSEEN and label[100, 125] == po.WINDOW


def test_a_window_of_the_glazing_behind_a_wall_is_no_window_of_that_wall(tmp_path):
    """Blinds in front of a glass facade were measured as a wall: the pictures show the fields of the glazing through it."""
    views = [station(tmp_path, 1, (1.0, -3.0, 1.5), [WINDOW_BOX], outdoor=True), station(tmp_path, 2, (5.0, -2.5, 1.5), [WINDOW_BOX], outdoor=True)]
    scan = storey()
    assert [opening.kind for opening in run(views, scan)] == ["WINDOW"]
    scan.faces.append(ScanFace(np.array([0.0, 0.50]), np.array([6.0, 0.60]), np.array([0.0, 1.0]), solid=np.ones(120, bool)))
    scan.walls.append(ScanWall(1, 0.0, 6.0, 0.05, True, "glazing"))
    assert run(views, scan) == []


def test_a_view_steep_from_below_does_not_count(tmp_path):
    def shown(height):
        view = station(tmp_path, 1, (2.6, -3.0, height), [WINDOW_BOX], outdoor=True)
        return po.wall_picture(view, np.zeros(2), np.array([1.0, 0.0]), 6.0, 2.5, to_reduced)

    assert (shown(-5.0).label == po.WINDOW).any() and shown(-13.0) is None


def frame_at(y, left=1.8, right=2.65, head=2.08):
    """The mask of a door frame around a hole, as boxes in the plane ``y``."""
    return [(1, y, left - 0.12, left, 0.0, head + 0.12), (1, y, right, right + 0.12, 0.0, head + 0.12), (1, y, left - 0.12, right + 0.12, head, head + 0.12)]


def measured(layer, y):
    return np.column_stack((layer[:, 0], np.full(len(layer), y), layer[:, 1], np.full(len(layer), 1.0)))


HOLE = doorway(1.8, 2.65, 2.08)
WALL = doorway(back=True)
LEAF = [(1, -0.30, 1.68, 2.77, 0.0, 2.2)]  # glass and frame, both in the mask


def test_a_doorway_with_a_way_through_the_wall_is_a_door(tmp_path):
    points = measured(HOLE, -0.10)
    door, = run([station(tmp_path, 1, (2.2, 2.0, 1.5), frame_at(-0.10), wall_y=-1.5)], storey(points=points))
    assert door.kind == "DOOR" and door.evidence == po.PHOTO_DOOR and door.sill_m == 0.0 and door.height_source == "points"
    assert (*door.center, door.width, door.head_m) == pytest.approx((2.225, 0.0, 0.85, 2.08), abs=0.04)
    assert run([station(tmp_path, 2, (2.2, 2.0, 1.5), [], wall_y=-1.5)], storey(points=points)) == []  # no picture of a door
    # the view ends 25 cm behind the frame, still within a thick wall: a niche
    assert run([station(tmp_path, 3, (2.2, 2.0, 1.5), frame_at(0.20), wall_y=-0.15)], storey(points=measured(HOLE, 0.20), thickness=0.60)) == []


def test_a_doorway_with_a_ghost_surface_in_it_needs_the_door_from_both_sides(tmp_path):
    """The wall was read from a surface 30 cm beside the doorway that fills the hole: only the other side tells it from a leaf."""
    points = np.vstack((measured(HOLE, -0.30), measured(WALL, 0.0)))
    front = station(tmp_path, 1, (2.2, -2.5, 1.5), LEAF, wall_y=0.0)
    back = station(tmp_path, 2, (2.2, 1.0, 1.5), [(1, -0.30, 2.2, 2.77, 0.0, 2.2)], wall_y=-0.30)  # the leaf stands half open
    door, = run([front, back], storey(points=points))
    assert door.kind == "DOOR" and (*door.center, door.width) == pytest.approx((2.225, 0.0, 0.85), abs=0.04)
    beside = station(tmp_path, 3, (2.2, 1.0, 1.5), [(1, -0.30, 2.55, 3.5, 0.0, 2.2)], wall_y=-0.30)  # the edge of the next door
    assert run([front, beside], storey(points=points)) == []
    assert run([front], storey(points=points)) == []


@pytest.mark.parametrize("behind", [0.0, 4.0], ids=["the glass shows the wall", "a reflection in the glass"])
def test_a_glass_leaf_open_in_front_of_a_wall_is_no_door(tmp_path, behind):
    """Its frame has jambs and a lintel, and its glass returns nothing or a point far behind the wall."""
    front = [station(tmp_path, 1, (2.2, -2.5, 1.5), LEAF, wall_y=behind), station(tmp_path, 2, (3.2, -2.0, 1.5), LEAF, wall_y=behind)]
    back = station(tmp_path, 3, (2.2, 2.0, 1.5), [], wall_y=0.15)
    wall = measured(WALL[::3], 0.15)  # seen from the other room
    points = np.vstack((measured(HOLE, -0.30), wall))
    assert run([*front, back], storey(points=points)) == [] and run(front, storey(points=points)) == []
    assert run(front, storey(points=measured(HOLE, -0.30))) == []  # nobody measured the wall behind it
    assert run(front, storey(points=np.vstack((measured(HOLE, -0.15), wall)))) == []  # it lies against the wall


def test_a_wooden_leaf_open_in_front_of_a_wall_is_no_door(tmp_path):
    leaf = doorway(back=True)
    leaf = leaf[(leaf[:, 0] > 1.68) & (leaf[:, 0] < 2.77) & (leaf[:, 1] < 2.2)]
    front = [station(tmp_path, 1, (2.2, -2.5, 1.5), LEAF, wall_y=-0.30), station(tmp_path, 2, (3.2, -2.0, 1.5), LEAF, wall_y=-0.30)]
    points = np.vstack((measured(leaf, -0.30), measured(HOLE, 0.0)))  # the wall has the shadow of the leaf
    assert run([*front, station(tmp_path, 3, (2.2, 2.0, 1.5), [], wall_y=0.15)], storey(points=points)) == []


def test_only_the_doorway_beside_an_open_leaf_is_a_door(tmp_path):
    """The leaf stands open against the wall beside its own doorway."""
    wall = doorway(3.2, 4.1, 2.08)
    points = np.vstack((measured(wall, 0.0), measured(HOLE[HOLE[:, 0] < 2.8], -0.30)))
    boxes = [*LEAF, *frame_at(0.0, 3.2, 4.1)]
    front = [station(tmp_path, 1, (2.2, -2.5, 1.5), boxes, wall_y=3.0), station(tmp_path, 2, (3.6, -2.0, 1.5), boxes, wall_y=3.0)]
    door, = run(front, storey(points=points))
    assert door.kind == "DOOR" and door.center[0] == pytest.approx(3.65, abs=0.04)


def test_what_stands_in_front_of_the_wall_hides_it(tmp_path):
    """The depths of the panorama end 1 m in front of the wall: the window mask belongs to that surface."""
    def shown(surface):
        view = station(tmp_path, 1, (2.6, 3.0, 1.5), [WINDOW_BOX], wall_y=surface)
        return po.wall_picture(view, np.zeros(2), np.array([1.0, 0.0]), 6.0, 2.5, to_reduced)

    assert (shown(0.0).label == po.WINDOW).any() and shown(1.0) is None


def test_the_second_pass_of_a_plan_reads_only_changed_walls_again(tmp_path, monkeypatch):
    views = [station(tmp_path, 1, (1.0, 3.0, 1.5), [WINDOW_BOX]), station(tmp_path, 2, (5.0, 2.5, 1.5), [WINDOW_BOX])]
    calls, original = [], po._openings_of_wall
    monkeypatch.setattr(po, "load_stations", lambda *_: (views, to_reduced))
    monkeypatch.setattr(po, "_openings_of_wall", lambda *a: calls.append(1) or original(*a))
    frame, points = Frame(np.zeros(3)), rim(2.0, 3.2, 0.9, 2.1, 0.0)

    def found(scan, openings=()):
        return [(item.kind, item.center) for item in po.photo_openings(tmp_path, frame, 0.0, 2.5, scan, list(openings), 1.0)]

    first = found(storey(points=points))
    assert len(first) == 1 and found(storey(points=points)) == first and len(calls) == 1
    assert found(storey(points=points), [SimpleNamespace(center=(2.5, 0.0), width=1.0, axis_angle=0.0)]) == [] and len(calls) == 2
    assert found(storey(points=points[:0])) == [] and len(calls) == 3  # other points


# ------------------------------------------------------------------------------------------------ missing and broken files

def test_projects_without_panorama_masks_keep_openings_and_fingerprint(tmp_path):
    frame = Frame(np.zeros(3))
    assert po.photo_openings(tmp_path, frame, 0.0, 2.5, storey(), [], 1.0) == []
    assert po.fingerprint_key(tmp_path) is None  # photo, phone and drone projects
    (tmp_path / "products").mkdir()
    (tmp_path / "products" / "scan_views.json").write_text(json.dumps({"stations": [], "panoramas": []}), encoding="utf-8")
    assert po.fingerprint_key(tmp_path) is None and po.photo_openings(tmp_path, frame, 0.0, 2.5, storey(), [], 1.0) == []


def test_new_masks_make_the_plan_outdated_and_broken_ones_do_not_stop_it(tmp_path):
    folder = tmp_path / "products" / "scan_classes" / "sam" / "native"
    folder.mkdir(parents=True)
    (tmp_path / "products" / "scan_views.json").write_text("{", encoding="utf-8")
    before = po.fingerprint_key(tmp_path)
    (folder / "panorama_000000_front.npz").write_bytes(b"broken")
    assert before and po.fingerprint_key(tmp_path) != before
    assert po.photo_openings(tmp_path, Frame(np.zeros(3)), 0.0, 2.5, storey(), [], 1.0) == []


def test_a_broken_panorama_leaves_the_others(tmp_path):
    good = [station(tmp_path, 1, (1.0, 3.0, 1.5), [WINDOW_BOX]), station(tmp_path, 2, (5.0, 2.5, 1.5), [WINDOW_BOX])]
    bad = station(tmp_path, 3, (3.0, 3.0, 1.5), [WINDOW_BOX])
    bad.panorama.depth_path.write_bytes(b"broken")
    torn = station(tmp_path, 4, (3.5, 3.0, 1.5), [WINDOW_BOX])
    torn.evidence.load = lambda *_: (_ for _ in ()).throw(EOFError("cut off"))
    assert len(run([*good, bad, torn], storey(points=rim(2.0, 3.2, 0.9, 2.1, 0.0)))) == 1


def test_new_masks_repeat_the_drawings_of_a_finished_run(tmp_path):
    from samcloud.scan_cad.run import _run_key

    folder = tmp_path / "products" / "scan_classes" / "sam" / "native"
    folder.mkdir(parents=True)
    (tmp_path / "products" / "scan_views.json").write_text(json.dumps({"stations": []}), encoding="utf-8")
    cloud = tmp_path / "classified.las"
    cloud.write_bytes(b"x")
    before = _run_key(tmp_path, cloud)
    assert _run_key(tmp_path, cloud) == before
    (folder / "panorama_000000_front.npz").write_bytes(b"new")
    assert _run_key(tmp_path, cloud) != before


def test_the_clean_plan_asks_the_panoramas():
    """The hook in the plan and in its fingerprint: without it nothing of this reaches DXF and IFC."""
    import inspect

    from samcloud.ortho import plan

    assert "photo_openings(project, frame" in inspect.getsource(plan)
    assert "photo_openings_key(project)" in inspect.getsource(plan.clean_plan_fingerprint)


def test_a_picture_that_is_cut_by_a_board_is_one_window():
    glass = [(po.WINDOW, 0.0, 2.0, 3.2, 0.4, 2.4), (po.OTHER, 1.0, 0.0, 6.0, 1.45, 1.75)]
    found = po.window_rectangles(picture((2.6, 3.0, 1.5), glass))
    assert len(found) == 1 and found[0].sill == pytest.approx(0.4, abs=0.05) and found[0].head == pytest.approx(2.4, abs=0.05)
    assert cv2.countNonZero((picture((2.6, 3.0, 1.5), glass).label == po.UNSEEN).astype(np.uint8)) > 0
