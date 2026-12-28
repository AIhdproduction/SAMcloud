# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Room outlines reach the wall again when an opening or a wall is gone, and stored edits find the wall they were made for."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from shapely.geometry import Polygon, box

from assistant_synthetic import LEVEL_ID, make_plan, make_project
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditError, EditOp, Proposal, signature_of, still_fits
from samcloud.assistant.history import History, ensure_applied, reapply_edit
from samcloud.assistant.room_gaps import close_room_gaps, room_gaps
from samcloud.bim.plan_model import PlanWall, save_plan_model


def _shape(plan, room_id: str) -> Polygon:
    room = next(item for item in plan.rooms if item.id == room_id)
    return Polygon(room.polygon["exterior"], room.polygon["holes"])


def _outline(plan, room_id: str, shape: Polygon) -> None:
    room = next(item for item in plan.rooms if item.id == room_id)
    room.polygon = {"exterior": [list(point) for point in shape.exterior.coords[:-1]],
                    "holes": [[list(point) for point in ring.coords[:-1]] for ring in shape.interiors]}


def _notched(plan):
    """The west room drawn around something in its south-west corner that is not there any more."""
    edited = copy.deepcopy(plan)
    _outline(edited, "R001", _shape(plan, "R001").difference(box(0.0, 0.0, 0.7, 1.4)))
    return edited


def test_an_outline_around_something_that_is_gone_reaches_the_wall_again() -> None:
    base = make_plan()
    edited = _notched(base)
    assert len(room_gaps(edited)) == 1
    assert [room for room, _area in close_room_gaps(edited, base)] == ["R001"]
    assert _shape(edited, "R001").symmetric_difference(_shape(base, "R001")).area < 1e-3
    assert not room_gaps(edited) and _shape(edited, "R001").intersection(_shape(edited, "R002")).area < 1e-6
    assert close_room_gaps(edited, base) == []


def test_the_place_of_a_deleted_wall_goes_to_the_room_beside_it() -> None:
    base = make_plan()
    base.walls.append(PlanWall("W009", [[0.15, 1.5], [1.0, 1.5]], 0.2, "interior", "points"))
    _outline(base, "R001", _shape(base, "R001").difference(box(0.0, 1.4, 1.0, 1.6)))
    edited = copy.deepcopy(base)
    edited.walls.pop()
    assert close_room_gaps(edited, base) and not room_gaps(edited)


def test_a_column_or_shaft_no_plan_ever_showed_as_floor_stays_free() -> None:
    base = make_plan()
    _outline(base, "R001", _shape(base, "R001").difference(box(1.0, 1.0, 1.5, 1.5)))
    edited = copy.deepcopy(base)
    assert room_gaps(edited) and close_room_gaps(edited, base) == []


def test_an_outline_the_user_drew_is_kept() -> None:
    base = make_plan()
    edited = _notched(base)
    drawn = _shape(edited, "R001")
    assert close_room_gaps(edited, base, [drawn]) == [] and _shape(edited, "R001").equals(drawn)


def test_two_outlines_share_no_strip_and_the_drawn_one_stays() -> None:
    base = make_plan()
    for fixed in (False, True):
        edited = copy.deepcopy(base)
        wide = _shape(base, "R002").union(box(3.89, 1.0, 4.2, 4.0))
        _outline(edited, "R002", wide)
        close_room_gaps(edited, base, [wide] if fixed else None)
        assert _shape(edited, "R001").intersection(_shape(edited, "R002")).area < 1e-6
        assert _shape(edited, "R002").equals(wide) == fixed


@pytest.mark.parametrize("source, closed", [("ai_review", True), (None, False)])
def test_a_stored_outline_is_closed_unless_the_user_drew_it(tmp_path: Path, source: str | None, closed: bool) -> None:
    domain = IndoorDomain(make_project(tmp_path, with_cloud=True), LEVEL_ID)
    plan = domain.load_base()
    ring = [list(point) for point in _shape(_notched(plan), "R001").exterior.coords[:-1]]
    proposal = domain.new_proposal(plan)
    proposal.apply(EditOp("set_room_polygon", "R001", {"outline": ring}))
    history = History.load(domain.project, LEVEL_ID, domain.history_backend())
    history.accept_with_report(proposal, prompt="t", provider="p", model="m", source=source)
    assert bool(room_gaps(domain.load_base())) != closed
    before = history.base_path.read_text(encoding="utf-8")
    history.state_path.write_text("", encoding="utf-8")  # the edited plan is still recognised, not taken for a new computation
    ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert history.base_path.read_text(encoding="utf-8") == before
    save_plan_model(plan, domain.plan_path.parent)  # computed again
    ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert bool(room_gaps(domain.load_base())) != closed


def _open_facade(evidence: str | None, width: float = 1.2):
    """The south wall is missing; ``evidence``: a new computation put a piece around the window alone."""
    plan = make_plan()
    plan.walls = [wall for wall in plan.walls if wall.id != "W001"]
    window = next(item for item in plan.openings if item.kind == "window")
    window.host_wall_id = None
    if evidence:
        half = width / 2.0
        plan.walls.append(PlanWall("W050", [[2.0 - half, 0.08], [2.0 + half, 0.08]], 0.3, "exterior", evidence))
        window.host_wall_id, window.center = "W050", [2.0, 0.08]
    return plan, window.id


@pytest.mark.parametrize("evidence, applies", [("door-fill", True), ("exterior", False)])
def test_a_wall_an_edit_added_takes_the_assumed_piece_around_the_window_in(evidence: str, applies: bool) -> None:
    before, window = _open_facade(None)
    proposal = Proposal(before)
    proposal.apply(EditOp("add_wall", None, {"start": [0.0, 0.0], "end": [8.0, 0.0], "thickness_m": 0.3, "wall_kind": "exterior"}))
    record = {"ops": [op.to_dict() for op in proposal.ops], "signatures": proposal.signatures}
    now, _window = _open_facade(evidence)
    if not applies:  # measured: the edit does not take it away
        with pytest.raises(EditError):
            reapply_edit(now, record)
        return
    after = reapply_edit(now, record)
    opening = next(item for item in after.openings if item.id == window)
    host = next(wall for wall in after.walls if wall.id == opening.host_wall_id)
    assert host.evidence == "assistant" and "W050" not in {wall.id for wall in after.walls}
    assert opening.center == pytest.approx([2.0, 0.0], abs=1e-6)
    with pytest.raises(EditError):  # a new edit extends the wall that is there instead
        Proposal(now).apply(EditOp("add_wall", None, {"start": [0.0, 0.0], "end": [8.0, 0.0], "thickness_m": 0.3, "wall_kind": "exterior"}))


def test_one_end_of_a_wall_is_still_the_same_when_the_other_end_moved() -> None:
    plan = make_plan()
    signature = signature_of(plan, "W005")
    wall = next(item for item in plan.walls if item.id == "W005")
    first, last = wall.centreline[0], wall.centreline[-1]
    wall.centreline = [[first[0], first[1] + 0.6 * (last[1] - first[1])], last]
    assert still_fits(plan, "W005", signature, {"op": "extend_wall", "params": {"end_m": -0.2}})
    assert not still_fits(plan, "W005", signature, {"op": "extend_wall", "params": {"start_m": -0.2}})
    assert not still_fits(plan, "W005", signature, {"op": "move_wall", "params": {"offset_m": 0.1}})


def test_the_other_walls_of_an_alignment_are_stored_to_be_found_again() -> None:
    plan = make_plan()
    plan.walls.append(PlanWall("W008", [[2.0, 3.03], [3.5, 3.03]], 0.1, "interior", "points"))
    plan.walls.append(PlanWall("W009", [[0.5, 3.0], [1.8, 3.0]], 0.1, "interior", "points"))
    proposal = Proposal(plan)
    proposal.apply(EditOp("align_walls_to_line", "W008", {"others": ["W009"], "line": [[0.5, 3.1], [3.5, 3.1]], "face": "a"}))
    assert set(proposal.signatures) == {"W008", "W009"}


def test_an_outline_stored_around_a_wall_that_moved_ends_at_that_wall() -> None:
    base = make_plan()
    base.walls.append(PlanWall("W009", [[0.15, 1.5], [3.9, 2.5]], 0.2, "interior", "points"))
    south = Polygon([(0.15, 0.15), (3.9, 0.15), (3.9, 2.4), (0.15, 1.4)])
    _outline(base, "R001", south)
    edited = copy.deepcopy(base)
    stored = south.union(box(0.15, 1.0, 1.2, 2.6))
    _outline(edited, "R001", stored)
    close_room_gaps(edited, base, [stored])
    assert _shape(edited, "R001").equals(stored)  # drawn by the user
    close_room_gaps(edited, base)
    assert _shape(edited, "R001").symmetric_difference(south).area < 0.03


def test_a_piece_an_edit_drew_a_longer_wall_over_is_there_once() -> None:
    import copy

    from assistant_synthetic import _wall, make_plan
    from samcloud.assistant.room_gaps import drop_covered_walls

    base = make_plan()
    base.walls += [_wall("W020", (1.0, 2.0), (1.5, 2.0), 0.2, "interior"), _wall("W021", (1.5, 2.0), (2.0, 2.0), 0.2, "interior"),
                   _wall("W022", (1.2, 1.9), (1.2, 2.1), 0.1, "interior")]
    plan = copy.deepcopy(base)
    assert drop_covered_walls(plan, base) == []
    longer = next(wall for wall in plan.walls if wall.id == "W021")
    longer.centreline = [[0.9, 2.0], [2.0, 2.0]]
    held = copy.deepcopy(plan)
    held.openings[0].host_wall_id = "W020"
    assert drop_covered_walls(held, base) == []  # it holds an opening
    assert drop_covered_walls(plan, base) == ["W020"]  # the crossing piece stays
    assert {"W021", "W022"} <= {wall.id for wall in plan.walls}
