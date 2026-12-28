# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""One physical opening stays once; real neighbours stay apart."""

import math

import numpy as np
import pytest

from samcloud.assistant.edits import EditError, EditOp, Proposal, apply_ops
from samcloud.ortho.vector.indoor import Opening
from samcloud.ortho.vector.opening_conflicts import plan_conflicts, settle_openings
from test_bim_scene_builder import make_plan


def win(x, y, width, angle=0.0, *, sill=0.95, head=2.2, source="photo+points", confidence=0.8, thickness=0.37, bars=(), kind="WINDOW"):
    return Opening(kind, (x, y), width, math.radians(angle), thickness, sill_m=sill, head_m=head, height_source=source, confidence=confidence, mullion_u=bars)


def settled(*openings, upm=1.0):
    return settle_openings(list(openings), upm)


def test_window_seen_on_a_skewed_second_line_stays_once_as_the_whole_window():
    whole, sash = win(0, 0, 1.70, 0.0, confidence=0.75), win(0.45, 0.02, 0.80, 10.4, confidence=0.86)
    for order in ((whole, sash), (sash, whole)):
        kept, report = settled(*order)
        assert kept == [whole]
        assert [item["action"] for item in report] == ["dropped"]


def test_photo_window_in_front_of_a_measured_one_goes():
    real, ghost = win(0, 0, 0.90, confidence=0.48), win(0.1, 0.45, 0.95, 10.4, source="photo", confidence=0.5)
    assert settled(ghost, real)[0] == [real]


@pytest.mark.parametrize("piece", [
    win(0.89, 0.05, 0.40, 90, source="photo"),  # the reveal, seen edge-on on a short line across the wall
    win(1.03, 0.02, 0.40, 90, source="photo", thickness=0.2),  # behind the post between the window and the door beside it
    win(-0.80, 0.0, 0.40, 53, source="points"),
    win(0.45, 0.20, 0.66, 38, source="points"),  # an open casement
])
def test_reveal_and_open_casement_are_no_windows(piece):
    whole = win(0, 0, 1.72)
    assert settled(piece, whole)[0] == [whole]


def test_two_halves_of_one_window_are_joined_and_the_mullions_keep_their_place():
    left, right = win(0, 0, 1.2, bars=(0.6,)), win(0.6, 0.03, 1.0, 2.0)
    (joined,), report = settled(left, right)
    assert joined.width == pytest.approx(1.7, abs=0.01)
    assert joined.center[0] == pytest.approx(0.25, abs=0.01)
    assert joined.center[0] - joined.width / 2 + joined.mullion_u[0] == pytest.approx(0.0, abs=0.01)
    assert report[0]["action"] == "joined"


@pytest.mark.parametrize("real", [
    [win(0, 0, 1.2), win(1.25, 0, 1.2), win(2.5, 0, 1.2)],  # a band of windows
    [win(0, 0, 2.0, head=2.0, sill=0.0, kind="DOOR"), win(0, 0, 2.0, sill=2.05, head=2.6)],  # a window over a door
    [win(0, 0, 1.2, sill=0.3, head=1.2), win(0, 0, 1.2, sill=1.4, head=2.4)],  # two rows
    [win(0, 0, 2.0), win(1.15, 0.8, 1.4, 90)],  # a corner window
    [win(0, 0, 1.25), win(1.22, 0.32, 1.25, 28), win(2.1, 1.2, 1.25, 56)],  # a bay
    [win(0, 0, 1.5), win(0, 1.2, 1.5)],  # the glass front of a loggia behind its parapet window
    [win(0, 0, 3.0, sill=0.0, head=2.4), win(1.9, 0, 0.75, sill=0.0, head=2.1, kind="DOOR")],  # a glass front beside its door
    [win(0, 0, 0.9, sill=0.0, kind="DOOR"), win(0.5, 0.5, 0.9, 90, sill=0.0, kind="DOOR")],  # two doors in a corner
])
def test_real_neighbours_stay(real):
    for upm in (1.0, 2.5):
        scaled = [Opening(**{**{f: getattr(o, f) for f in o.__dataclass_fields__}, "center": (o.center[0] * upm, o.center[1] * upm),
                             "width": o.width * upm, "wall_thickness": o.wall_thickness * upm}) for o in real]
        assert settled(*scaled, upm=upm) == (scaled, [])


def test_a_small_overlap_of_neighbours_is_cut_at_the_jamb():
    large, small = win(0, 0, 1.3), win(0.80, 0, 0.6)
    kept, report = settled(large, small)
    assert kept[0] == large and report[0]["action"] == "cut"
    assert kept[1].center[0] - kept[1].width / 2 == pytest.approx(0.65)
    assert kept[1].center[0] + kept[1].width / 2 == pytest.approx(1.10)


def _add(plan, **params):
    return Proposal(plan).apply(EditOp("add_opening", None, params))


def _plan_with_twin_wall():
    plan = make_plan()
    wall = next(item for item in plan.walls if item.id == "W003")
    (a, b) = wall.centreline
    twin = type(wall).from_dict({**wall.to_dict(), "id": "W900", "centreline": [[a[0] + 0.05, a[1] + 0.05], [b[0] + 0.05, b[1] + 0.05]], "face_a": None, "face_b": None})
    plan.walls.append(twin)
    return plan


def test_an_edit_cannot_lay_a_window_on_one_of_a_coincident_wall():
    first = apply_ops(_plan_with_twin_wall(), [EditOp("add_opening", None, {"wall": "W003", "kind": "window", "position_m": 2.0, "width_m": 1.0})])
    assert not plan_conflicts(first.plan.openings, first.plan.units_per_metre)
    with pytest.raises(EditError) as error:
        first.apply(EditOp("add_opening", None, {"wall": "W900", "kind": "window", "position_m": 2.1, "width_m": 1.0}))
    assert error.value.key == "assistant.edit.overlap" and error.value.params["other"] == first.changes[0].element_id
    # beside it there is room, and a stored edit is replayed as it was accepted
    first.apply(EditOp("add_opening", None, {"wall": "W900", "kind": "window", "position_m": 0.8, "width_m": 0.8}))
    second = Proposal(first.plan)
    second.apply(EditOp("add_opening", None, {"wall": "W900", "kind": "window", "position_m": 2.1, "width_m": 1.0}), replay=True)
    # an existing collision does not block the edit that works on it
    second.apply(EditOp("set_opening", second.changes[-1].element_id, {"head_m": 2.0}))


def _runs(*lines):
    """(evidence, start, end) in metres -> runs with their faces; the solid side is on the left."""
    from samcloud.ortho.vector.double_walls import WallRun, _Face

    faces, runs = [], []
    for index, (evidence, a, b) in enumerate(lines):
        face = _Face(index, np.asarray(a, float), np.asarray(b, float), {"type": "polyline", "points": [], "closed": False}, side=1)
        faces.append(face)
        runs.append(WallRun(index, 0.0, face.length, 0.37, "exterior", evidence))
    return runs, faces


def test_window_takes_the_direction_of_the_wall_that_goes_on_beside_it():
    from samcloud.ortho.vector.double_walls import _windows_along_their_wall

    skewed = win(3.0, 0.0, 1.7, 10.4)
    (turned,), count = _windows_along_their_wall(*_runs(("exterior", (0, 0), (6, 0))), [skewed], 1.0)
    assert count == 1 and math.sin(turned.axis_angle) == pytest.approx(0.0, abs=1e-6) and turned.width == skewed.width
    # the wall ends at the window, the window has a wall of its own direction, a bay segment, a door: nothing turns
    own = (math.cos(math.radians(10.4)), math.sin(math.radians(10.4)))
    for lines, opening in (
        ([("exterior", (0, 0), (3.8, 0))], skewed),
        ([("exterior", (0, 0), (6, 0)), ("exterior", (3 - own[0], -own[1]), (3 + own[0], own[1]))], skewed),
        ([("exterior", (0, 0), (6, 0))], win(3.0, 0.0, 1.25, 28)),
        ([("exterior", (0, 0), (6, 0))], win(3.0, 0.0, 0.9, 10.4, kind="DOOR")),
    ):
        assert _windows_along_their_wall(*_runs(*lines), [opening], 1.0) == ([opening], 0)


def test_assumed_pieces_of_a_turned_line_do_not_stand_in_front_of_the_glass():
    from samcloud.ortho.vector.double_walls import _cut_window_shadows

    turn = (math.cos(math.radians(10.4)), math.sin(math.radians(10.4)))
    piece = ((2.5, -0.1), (2.5 + 3 * turn[0], -0.1 + 3 * turn[1]))
    window = win(3.0, 0.1, 1.7)
    runs, faces = _runs(("door-fill", (2.1, 0), (3.9, 0)), ("room-edge", *piece))
    assert _cut_window_shadows(runs, faces, [window], 1.0) == 1
    assert [run.evidence for run in runs] == ["door-fill", "room-edge"] and faces[1].point(runs[1].start)[0] > 3.8
    for evidence, line in (("face", piece), ("room-edge", ((3.0, -1.0), (3.0, 1.0)))):  # measured, or a wall that really crosses
        runs, faces = _runs(("door-fill", (2.1, 0), (3.9, 0)), (evidence, *line))
        assert _cut_window_shadows(runs, faces, [window], 1.0) == 0 and len(runs) == 2


def test_host_is_the_wall_with_the_direction_of_the_opening():
    from samcloud.ortho.vector.opening_bands import host_index

    lines = [((0.1, 0.0), (1.7, 0.29)), ((0.0, 0.1), (2.0, 0.1))]
    assert host_index(np.array([0.9, 0.15]), np.array([1.0, 0.0]), 1.0, 0.3, lines, [0.37, 0.37], 1.0) == 1
    assert host_index(np.array([0.9, 0.15]), np.array([1.0, 0.0]), 1.0, 0.3, lines[:1], [0.37], 1.0) == 0


def test_measured_window_without_a_wall_in_its_line_gets_one_on_the_outside():
    from samcloud.ortho.vector.double_walls import _own_walls_of_windows
    from samcloud.ortho.vector.raster_grid import RasterGrid

    grid = RasterGrid(0, 4, 0.05, 160, 80)
    room = np.zeros((80, 160), bool)
    room[40:] = True  # y < 2
    runs, faces = _runs(("exterior", (0, 2), (0, 4)))
    window = win(4.0, 2.0, 1.8, 10.4)
    assert _own_walls_of_windows(runs, faces, [window, win(6.5, 2.0, 0.8, source="photo")], 0.37, room, grid, 1.0) == 1
    assert runs[1].thickness == 0.37 and faces[1].point(0.9, 0.37)[1] > faces[1].point(0.9)[1]
    assert _own_walls_of_windows(runs, faces, [window], 0.37, room, grid, 1.0) == 0
