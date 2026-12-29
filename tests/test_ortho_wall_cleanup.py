# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.bim.plan_model import BuildingPlan, PlanFurniture, PlanOpening, PlanRoom, PlanWall
from samcloud.ortho.vector import wall_cleanup as cleanup


def _plan(*walls):
    return BuildingPlan("flat", "level", "Floor", 1.0, {}, 0, 2.6, walls=list(walls))


def _facade():
    plan = _plan(PlanWall("left", [[-2, 0], [0, 0]], 0.2, "exterior"),
                 PlanWall("middle", [[0, 0], [1, 0.2]], 0.2, "exterior"),
                 PlanWall("right", [[3, 0], [1, 0]], 0.2, "exterior"))
    plan.openings = [PlanOpening("window", "window", [0.5, 0.1], 0.5, 0.197, 0.2, "middle")]
    return plan


def _finish(monkeypatch, plan, raw=(), lines=()):
    monkeypatch.setattr(cleanup, "_measurements", lambda *args: (np.asarray(raw), np.asarray(lines)))
    monkeypatch.setattr(cleanup, "_wall_points", lambda *args: np.empty((0, 2)))
    return cleanup.finish_walls(Path("."), plan)


def test_straight_facade_takes_room_and_opening_with_it(monkeypatch):
    plan = _facade()
    ring = [[0, 0.102], [1, 0.302], [1, 2], [0, 2]]
    plan.rooms = [PlanRoom("room", "Room", {"exterior": ring}, 1.798, [0.5, 1], 0, 2.5)]
    plan.furniture = [PlanFurniture("item", 1, "table", "table", None, "A-FURN", ring, fit={"plan_edited": True})]
    result = _finish(monkeypatch, plan)
    assert len(result.walls) == 1
    assert result.walls[0].centreline == [[-2, 0], [3, 0]]
    assert result.openings[0].host_wall_id == result.walls[0].id
    assert result.openings[0].center[1] == pytest.approx(0)
    room = result.rooms[0]
    assert room.area_m2 == pytest.approx(1.9)
    assert Polygon(room.polygon["exterior"]).is_valid
    assert (room.floor_z, room.ceiling_z) == (0, 2.5)
    assert result.furniture == plan.furniture
    assert len(plan.walls) == 3


@pytest.mark.parametrize("proof", ["photo", "line", "corners", "one_corner"])
def test_kink_requires_independent_evidence(monkeypatch, proof):
    plan = _facade()
    raw, lines = [], []
    if proof == "photo":
        plan.openings[0].evidence = "3d:photo+points"
    if proof == "line":
        lines = [[[0, 0, 1], [1, 0.2, 1]]]
    if proof in ("corners", "one_corner"):
        xs = [0.1, 0.9] if proof == "corners" else [0.1]
        raw = [[x, 0.2 * x + 0.102, z] for x in xs for z in np.linspace(0.4, 2, 10)]
    assert len(_finish(monkeypatch, plan, raw, lines).walls) == (1 if proof == "one_corner" else 3)


def test_bay_has_no_single_piece_bridging_the_gap(monkeypatch):
    plan = _facade()
    plan.walls[-1].centreline[-1] = [2, 0]
    plan.walls.append(PlanWall("return", [[1, 0.2], [2, 0]], 0.2, "exterior"))
    assert _finish(monkeypatch, plan) == plan


@pytest.mark.parametrize("angle, count", [(2.9, 3), (3, 1), (25, 1), (25.1, 3)])
def test_longest_piece_at_angle_limits(monkeypatch, angle, count):
    dx, dy = 2.5 * np.cos(np.radians(angle)), 2.5 * np.sin(np.radians(angle))
    plan = _facade()
    plan.openings = []
    plan.walls[1].centreline = [[0, -dy / 2], [dx, dy / 2]]
    plan.walls[2].centreline = [[dx + 2, 0], [dx, 0]]
    assert len(_finish(monkeypatch, plan).walls) == count


@pytest.mark.parametrize("offset, absorbed", [(0.06, True), (0.061, False)])
def test_covered_strip_takes_opening_and_join_with_it(monkeypatch, offset, absorbed):
    plan = _plan(PlanWall("host", [[0, 0], [4, 0]], 0.2),
                 PlanWall("strip", [[1, offset], [2, offset]], 0.2),
                 PlanWall("join", [[2, 2], [2, offset + 0.1]], 0.2))
    plan.openings = [PlanOpening("door", "door", [1.5, offset], 0.6, 0, 0.2, "strip")]
    result = _finish(monkeypatch, plan)
    if not absorbed:
        assert result == plan
        return
    assert [w.id for w in result.walls] == ["host", "join"]
    assert result.walls[-1].centreline[-1] == pytest.approx([2, 0.1])
    assert result.openings[0].host_wall_id == "host"
    assert result.openings[0].center == pytest.approx([1.5, 0])


def _crossing():
    return _plan(PlanWall("tip", [[0, -0.4], [0, 2]], 0.2),
                 PlanWall("door", [[-2, 0], [-0.1, 0]], 0.2))


@pytest.mark.parametrize("keep", ["", "points", "opening", "user", "unobserved", "joined"])
def test_free_tip_requires_a_measured_wall_and_empty_overshoot(keep):
    plan = _crossing()
    points = [[0.1, y] for y in np.linspace(0.16, 0.45, 10)]
    if keep == "points":
        points.append([0.1, -0.25])
    if keep == "opening":
        plan.openings.append(PlanOpening("window", "window", [0, 0.1], 0.7, np.pi / 2, 0.2, "tip"))
    if keep == "unobserved":
        points = []
    if keep == "joined":
        plan.walls.append(PlanWall("end", [[0, -0.4], [1, -0.4]], 0.2))
    proposal = cleanup.trim_ends(plan, np.asarray(points), {"tip"} if keep == "user" else set())
    assert proposal.plan.walls[0].centreline[0] == pytest.approx([0, -0.4 if keep else 0])
    assert bool(proposal.ops) == (not keep)


@pytest.mark.parametrize("case, trimmed", [
    ("room_and_outside", False),
    ("two_rooms", False),
    ("one_room", True),
    ("open", True),
    ("crossing_touch", True),
])
def test_tip_room_sides(case, trimmed):
    plan = _crossing()
    points = np.array([[0.1, y] for y in np.linspace(0.16, 0.45, 10)])
    if case in ("room_and_outside", "two_rooms"):
        plan.rooms.append(PlanRoom("r1", "Room 1", {"exterior": [[-2, -0.4], [-0.1, -0.4], [-0.1, 2], [-2, 2]]}, 4.56, [-1, 1]))
    if case == "two_rooms":
        plan.rooms.append(PlanRoom("r2", "Room 2", {"exterior": [[0.1, -0.4], [2, -0.4], [2, 2], [0.1, 2]]}, 4.56, [1, 1]))
    if case == "one_room":
        plan.rooms.append(PlanRoom("r1", "Room 1", {"exterior": [[-2, -1], [2, -1], [2, -0.1], [-2, -0.1]]}, 3.6, [0, -0.5]))
    if case == "open":
        plan.rooms.append(PlanRoom("r1", "Room 1", {"exterior": [[-2, 0.1], [2, 0.1], [2, 2], [-2, 2]]}, 7.6, [0, 1]))
    if case == "crossing_touch":
        plan.rooms.append(PlanRoom("r1", "Room 1", {"exterior": [[0.1, -0.05], [2, -0.05], [2, 2], [0.1, 2]]}, 3.895, [1, 1]))
    proposal = cleanup.trim_ends(plan, points)
    assert proposal.plan.walls[0].centreline[0] == pytest.approx([0, 0 if trimmed else -0.4])
    assert bool(proposal.ops) == trimmed


def test_tip_room_sides_respects_units_per_metre():
    plan = BuildingPlan("flat", "level", "Floor", 100.0, {}, 0, 260.0,
                        walls=[PlanWall("tip", [[0, -40], [0, 200]], 0.2),
                               PlanWall("door", [[-200, 0], [-10, 0]], 0.2)],
                        rooms=[PlanRoom("r1", "Room 1", {"exterior": [[-200, -40], [-10, -40], [-10, 200], [-200, 200]]},
                                        4.56, [-100, 100])])
    points = np.array([[0.1, y] for y in np.linspace(0.16, 0.45, 10)])
    proposal = cleanup.trim_ends(plan, points)
    assert proposal.plan.walls[0].centreline[0] == pytest.approx([0, -40])
    assert not proposal.ops


@pytest.mark.parametrize("user_edit", [True, False])
def test_after_review_only_automatic_changes_are_trimmed(monkeypatch, user_edit):
    from samcloud.assistant.history import History

    accepted = []

    def accept(proposal, **kwargs):
        assert kwargs["source"] == "ai_review"
        accepted.append(proposal.plan.walls[0].centreline[0])
        return SimpleNamespace(edit_id="trim")

    record = {"source": "" if user_edit else "ai_review", "changes": [{"element_id": "tip"}]}
    history = SimpleNamespace(plan_path=Path(__file__), active_edits=lambda: [record], current_plan=_crossing,
                              accept_with_report=accept)
    monkeypatch.setattr(History, "load", lambda *args: history)
    monkeypatch.setattr(cleanup, "_wall_points", lambda *args: np.array([[0.1, y] for y in np.linspace(0.2, 0.4, 10)]))
    report = {"status": "no_changes"}
    cleanup.trim_after_review(Path("."), "level", report)
    assert accepted == ([] if user_edit else [[0.0, 0.0]])
    assert report.get("edit_ids", []) == ([] if user_edit else ["trim"])
