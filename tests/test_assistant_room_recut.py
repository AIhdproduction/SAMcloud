# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic room re-cutting after AI wall edits."""

from __future__ import annotations

import copy

import pytest
from shapely.geometry import LineString, Point, Polygon

from assistant_synthetic import make_plan
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.edits import EditError, EditOp, Proposal, opening_overhang_m


def _set_recut(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setattr(ai_settings, "load_settings", lambda: ai_settings.AssistantSettings(recut_rooms_after_wall_edit=enabled))


def _room(plan, room_id: str):
    return next(room for room in plan.rooms if room.id == room_id)


def _wall(plan, wall_id: str):
    return next(wall for wall in plan.walls if wall.id == wall_id)


def _face_span(room, face: list[list[float]]) -> float:
    line = LineString(face)
    points = [Point(point) for point in room.polygon["exterior"] if line.distance(Point(point)) < 1e-7]
    return max((first.distance(second) for first in points for second in points), default=0.0)


def test_move_wall_recuts_both_adjacent_rooms_and_changes_their_areas(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_recut(monkeypatch, True)
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("move_wall", "W005", {"offset_m": 0.2}))
    plan = proposal.plan
    west, east = _room(plan, "R001"), _room(plan, "R002")
    wall = _wall(plan, "W005")

    assert west.area_m2 == pytest.approx(3.95 * 4.7)
    assert east.area_m2 == pytest.approx(3.55 * 4.7)
    assert _face_span(west, wall.face_b) == pytest.approx(4.7)
    assert _face_span(east, wall.face_a) == pytest.approx(4.7)
    assert Polygon(west.polygon["exterior"]).intersection(Polygon(wall.face_a + list(reversed(wall.face_b)))).area == pytest.approx(0.0)


def test_align_rotation_recuts_room_outlines_and_keeps_the_door_in_its_wall(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_recut(monkeypatch, True)
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("align_walls_to_line", "W005", {
        "line": [[4.3, 0.0], [4.8, 5.0]], "face": "a", "max_shift_m": 0.8,
    }))
    plan = proposal.plan
    wall = _wall(plan, "W005")
    west, east = _room(plan, "R001"), _room(plan, "R002")
    door = next(opening for opening in plan.openings if opening.id == "O001")

    assert _face_span(west, wall.face_b) > 4.5
    assert _face_span(east, wall.face_a) > 4.5
    assert Polygon(west.polygon["exterior"]).intersection(Polygon(wall.face_a + list(reversed(wall.face_b)))).area == pytest.approx(0.0)
    assert Polygon(east.polygon["exterior"]).intersection(Polygon(wall.face_a + list(reversed(wall.face_b)))).area == pytest.approx(0.0)
    assert opening_overhang_m(plan, door) == pytest.approx(0.0)
    assert LineString(wall.centreline).distance(Point(door.center)) == pytest.approx(0.0)


def test_room_recut_switch_off_preserves_previous_wall_turn_behaviour(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_recut(monkeypatch, False)
    base = make_plan()
    before = copy.deepcopy([room.polygon for room in base.rooms])
    proposal = Proposal(base)
    proposal.apply(EditOp("align_walls_to_line", "W005", {
        "line": [[4.3, 0.0], [4.8, 5.0]], "face": "a", "max_shift_m": 0.8,
    }))

    assert [room.polygon for room in proposal.plan.rooms] == before
    assert ai_settings.AssistantSettings().recut_rooms_after_wall_edit is True
    assert ai_settings.load_settings().recut_rooms_after_wall_edit is False


def test_recut_replay_uses_the_stored_decision_even_when_the_default_changes(monkeypatch):
    plan = make_plan()
    op = EditOp("move_wall", "W005", {"offset_m": 0.2})
    _set_recut(monkeypatch, True)
    current = Proposal(plan)
    current.apply(op)
    assert current.ops[0].params["_recut_rooms"]
    legacy = Proposal(plan)
    legacy.apply(op, replay=True)
    _set_recut(monkeypatch, False)
    replay = Proposal(plan)
    replay.apply(current.ops[0], replay=True)
    assert replay.plan.rooms == current.plan.rooms
    disabled = Proposal(plan)
    disabled.apply(op)
    assert legacy.plan.rooms == disabled.plan.rooms


def test_split_recut_rejects_the_whole_move_instead_of_losing_room_area(monkeypatch):
    _set_recut(monkeypatch, True)
    plan = make_plan()
    proposal = Proposal(plan)
    # Two squares touching at one vertex become two separate polygons during repair.
    ring = [[0, 0], [2, 0], [2, 2], [4, 2], [4, 4], [2, 4], [2, 2], [0, 2]]
    monkeypatch.setattr("samcloud.assistant.edits._recut_ring_to_wall", lambda *args: (ring, True))
    with pytest.raises(EditError, match="split room"):
        proposal.apply(EditOp("move_wall", "W005", {"offset_m": 0.2}))
    assert proposal.plan == plan and not proposal.ops
