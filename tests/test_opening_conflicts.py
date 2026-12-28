# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""One physical opening stays once; real neighbours stay apart."""

import math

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
