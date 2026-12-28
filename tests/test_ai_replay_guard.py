# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stored automatic edits are measured again whenever they are applied again: after a new computation, after an undo, on a
plan that changed meanwhile.  What the user decided stays.  Also: flat ground elements, stairs, the wall guard, no cloud."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from assistant_synthetic import LEVEL_ID, make_plan, make_project, renumbered_recompute
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditError, EditOp, Proposal
from samcloud.assistant.history import History, HistoryError, ensure_applied
from samcloud.assistant.visible_guard import KEY, KEY_NO_CLOUD
from samcloud.bim.plan_model import save_plan_model
from test_ai_free_geometry import CURVED, _cloud, _treads

TABLE = {"name_de": "Tisch", "name_en": "Table", "category": "building_part", "placement": {"x": 1.6, "y": 1.4},
         "parts": [{"type": "box", "size": [1.25, 0.85, 0.76], "at": [0, 0, 0]}]}
KEY_GROUND = "assistant.edit.visible_ground"
DELETE = EditOp("delete_furniture", "F001", {})


def _store(domain: IndoorDomain, *ops: EditOp, source: str | None = "ai_review", guarded: bool = True) -> str:
    proposal = domain.new_proposal(domain.load_base()) if guarded else Proposal(domain.load_base())
    for op in ops:
        proposal.apply(copy.deepcopy(op))
    history = History.load(domain.project, LEVEL_ID, domain.history_backend())
    return history.accept_with_report(proposal, prompt="t", provider="p", model="m", source=source).edit_id


def _history(domain: IndoorDomain) -> History:
    return History.load(domain.project, LEVEL_ID, domain.history_backend())


def _with_ghost(tmp_path: Path) -> tuple[IndoorDomain, Any]:
    """A second table where the scan shows nothing."""
    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    plan = domain.load_base()
    ghost = copy.deepcopy(plan.furniture[0])
    ghost.id, ghost.footprint = "F002", [[6.0, 3.2], [7.2, 3.2], [7.2, 4.0], [6.0, 4.0]]
    plan.furniture.append(ghost)
    save_plan_model(plan, domain.plan_path.parent)
    return domain, plan


def _now_scanned(project: Path) -> None:
    """The next scan shows a table at the place of the ghost."""
    path = project / "products" / "classified" / "classified.ply"
    points = np.array(PlyData.read(str(path))["vertex"].data)
    table = points[points["instance_id"] == 5].copy()
    table["x"] += 5.0
    table["y"] += 2.2
    table["instance_id"] = 11
    PlyData([PlyElement.describe(np.concatenate([points, table]), "vertex")]).write(str(path))


@pytest.mark.parametrize("source, feedback, kept", [("ai_review", None, True), ("auto_tool", "not_better", True), (None, None, False), ("ai_review", "better", False)])
def test_a_new_computation_does_not_repeat_a_deletion_of_something_visible_now(tmp_path: Path, source: str | None, feedback: str | None, kept: bool) -> None:
    domain, plan = _with_ghost(tmp_path)
    edit_id = _store(domain, EditOp("delete_furniture", "F002", {}), source=source)
    if feedback:
        _history(domain).annotate(edit_id, feedback={"value": feedback})
    _now_scanned(domain.project)
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    report = ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert len(domain.load_base().furniture) == (2 if kept else 1)
    if kept:
        assert [(item["id"], item["key"]) for item in report.stale] == [(edit_id, KEY)]
        record = _history(domain).edit(edit_id)
        assert record["status"] == "stale" and "visible in the scan" in record["stale_reason"] and record["stale_code"] == KEY
    else:
        assert report.applied == [edit_id]


def test_an_automatic_deletion_of_a_phantom_still_applies_after_a_new_computation(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    edit_id = _store(domain, EditOp("delete_furniture", "F002", {}))
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    assert ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend()).applied == [edit_id]
    assert len(domain.load_base().furniture) == 1


def test_a_measured_step_stands_when_hardly_more_is_lost_and_falls_when_much_more_is() -> None:
    from shapely.geometry import box

    from samcloud.assistant.visible_guard import _place_of, _settled

    volume = (box(0.0, 0.0, 1.0, 0.5), 0.0, 2.0)
    entry = {"kind": "furniture", **_place_of(volume), "left": 0.52, "cover": 0.24}
    assert _settled([entry], "furniture", volume, {"left": 0.53, "cover": 0.28}) is entry
    assert _settled([entry], "furniture", volume, {"left": 0.75, "cover": 0.28}) is None  # what explained the points is gone
    assert _settled([entry], "wall", volume, {"left": 0.5, "cover": 0.24}) is None
    aside = (box(0.2, 0.0, 1.2, 0.5), 0.0, 2.0)
    assert _settled([entry], "furniture", aside, {"left": 0.5, "cover": 0.24}) is None  # another object


def test_an_automatic_edit_keeps_what_was_measured_and_an_older_one_gets_it_from_its_own_plan(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    edit_id = _store(domain, EditOp("delete_furniture", "F002", {}))
    history = _history(domain)
    stored = history.edit(edit_id)["measured"]
    assert set(stored) <= {"0"}
    del history.edit(edit_id)["measured"]
    history._write()
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    assert ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend()).applied == [edit_id]
    assert _history(domain).edit(edit_id)["measured"] == stored


@pytest.mark.parametrize("left, stale", [(False, False), (True, True)])
def test_a_deletion_is_fulfilled_when_the_new_computation_no_longer_makes_the_element(tmp_path: Path, left: bool, stale: bool) -> None:
    domain, plan = _with_ghost(tmp_path)
    edit_id = _store(domain, EditOp("delete_furniture", "F002", {}))
    fresh = renumbered_recompute(plan)
    ghost = next(item for item in fresh.furniture if min(point[0] for point in item.footprint) > 5.0)
    if left:  # something of another size stands there
        ghost.footprint = [[6.4, 3.4], [6.8, 3.4], [6.8, 3.8], [6.4, 3.8]]
    else:
        fresh.furniture.remove(ghost)
    save_plan_model(fresh, domain.plan_path.parent)
    report = ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert [item["id"] for item in report.stale] == ([edit_id] if stale else []) and report.applied == ([] if stale else [edit_id])
    assert len(domain.load_base().furniture) == (2 if left else 1)


def test_a_moved_piece_ends_at_the_same_place_when_the_new_computation_put_it_elsewhere(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    edit_id = _store(domain, EditOp("move_furniture", "F002", {"dx_m": 0.3, "dy_m": 0.0}), source=None)
    fresh = copy.deepcopy(plan)
    fresh.furniture[1].footprint = [[x - 0.1, y + 0.1] for x, y in fresh.furniture[1].footprint]
    save_plan_model(fresh, domain.plan_path.parent)
    assert ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend()).applied == [edit_id]
    assert np.allclose(np.mean(domain.load_base().furniture[1].footprint, axis=0), (6.9, 3.6), atol=1e-3)


def test_steps_on_one_piece_are_judged_by_their_end_not_by_the_way_there(tmp_path: Path) -> None:
    domain = IndoorDomain(make_project(tmp_path, with_cloud=True), LEVEL_ID)
    plan = domain.load_base()
    ops = [EditOp("move_furniture", "F001", {"dx_m": 1.5, "dy_m": 0.0}), EditOp("move_furniture", "F001", {"dx_m": -1.45, "dy_m": 0.0})]
    history = _history(domain)
    for steps, good in ((ops, True), (ops[:1], False)):
        record = {"id": "E1", "source": "ai_review", "ops": [op.to_dict() for op in steps], "changes": [], "status": "active",
                  "signatures": {"F001": Proposal(plan).apply(steps[0]) and _signature(plan, "F001")}}
        if good:
            after = history._reapply_parts(plan, record, cloud=None, start=plan)
            assert np.allclose(np.mean(after.furniture[0].footprint, axis=0), np.mean(plan.furniture[0].footprint, axis=0) + (0.05, 0.0))
        else:
            with pytest.raises(EditError, match="visible in the scan"):
                history._reapply_parts(plan, record, cloud=None, start=plan)


def _signature(plan: Any, element_id: str) -> dict[str, Any]:
    from samcloud.assistant.edits import signature_of

    return signature_of(plan, element_id)


def test_a_wall_stored_by_its_id_alone_is_found_by_the_change_the_edit_stored() -> None:
    from samcloud.assistant.history import _signature_before

    record = {"changes": [{"element_id": "W009", "kind": "wall", "before": {"centreline": [[0.0, 0.0], [3.0, 4.0]], "thickness_m": 0.2}},
                          {"element_id": "W009", "kind": "wall", "before": {"centreline": [[1.0, 0.0], [3.0, 4.0]], "thickness_m": 0.2}}]}
    assert _signature_before(record, "W009") == {"kind": "wall", "p0": [0.0, 0.0], "p1": [3.0, 4.0], "thickness_m": 0.2, "length_m": 5.0}
    assert _signature_before(record, "W010") is None


@pytest.mark.parametrize("loose", [True, False])
def test_a_deletion_from_before_the_exception_for_loose_things_gets_it_only_when_the_points_confirm_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loose: bool) -> None:
    from samcloud.assistant import visible_guard

    domain = IndoorDomain(make_project(tmp_path, with_cloud=True), LEVEL_ID)
    plan = domain.load_base()
    edit_id = _store(domain, DELETE, source=None, guarded=False)  # stored before anything was measured
    history = _history(domain)
    history.edit(edit_id)["source"] = "ai_review"
    history._write()
    monkeypatch.setattr(visible_guard, "_movable", lambda _counts: loose)
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    report = ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert (report.applied == [edit_id]) is loose and (domain.load_base().furniture == []) is loose
    assert _history(domain).edit(edit_id)["ops"][0]["params"].get("because") == ("person_or_movable" if loose else None)


def test_only_the_refused_part_of_a_larger_edit_is_left_out_and_reported(tmp_path: Path) -> None:
    from samcloud.dxf.assistant_hooks import stale_edits

    domain, plan = _with_ghost(tmp_path)
    edit_id = _store(domain, EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False}), EditOp("delete_furniture", "F002", {}))
    _now_scanned(domain.project)
    fresh = renumbered_recompute(plan)
    save_plan_model(fresh, domain.plan_path.parent)
    assert ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend()).applied == [edit_id]
    after = domain.load_base()
    assert len(after.furniture) == 2 and any(wall.thickness_m == pytest.approx(0.25) for wall in after.walls)
    [left_out] = stale_edits(domain.project, LEVEL_ID)
    assert left_out["id"] == edit_id and left_out["op"] == "delete_furniture" and "visible in the scan" in left_out["reason"]
    # a lost state file: the edited plan is recognised, it does not become the new automatic plan
    _history(domain).state_path.write_text("", encoding="utf-8")
    before = _history(domain).base_path.read_text(encoding="utf-8")
    ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert _history(domain).base_path.read_text(encoding="utf-8") == before


def test_a_window_whose_place_another_one_of_the_same_edit_takes_goes_although_it_is_named_first(tmp_path: Path) -> None:
    from samcloud.ortho.vector.opening_conflicts import plan_conflicts

    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    plan = domain.load_base()
    window = next(item for item in plan.openings if item.kind == "window")
    narrow = copy.deepcopy(window)  # a second reading of the left part of the same window
    narrow.id, narrow.width_m = "O009", 0.4
    narrow.center = [window.center[0] - 0.4 * plan.units_per_metre, window.center[1]]
    plan.openings.append(narrow)
    double = copy.deepcopy(window)  # covers it when the edit is made; the next computation no longer finds it twice
    double.id = "O010"
    save_plan_model(dataclasses.replace(plan, openings=[*plan.openings, double]), domain.plan_path.parent)
    shift = {"width_m": window.width_m, "shift_m": 0.4 if np.cos(window.axis_angle) > 0 else -0.4}
    edit_id = _store(domain, EditOp("delete_opening", window.id, {}), EditOp("set_opening", "O009", shift))
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    assert ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend()).applied == [edit_id]
    after = domain.load_base()
    assert [round(item.width_m, 2) for item in after.openings if item.kind == "window"] == [round(window.width_m, 2)]
    assert not plan_conflicts(after.openings, after.units_per_metre) and not _history(domain).edit(edit_id).get("refused_ops")


def test_the_changes_of_an_edit_name_no_deletion_that_did_not_happen(tmp_path: Path) -> None:
    from samcloud.assistant.service import AssistantService

    def told() -> set[tuple[str, str]]:
        [row] = AssistantService(domain.project, LEVEL_ID).edits()
        [record] = _history(domain).edits()
        assert [(item["element_id"], item["change"]) for item in row["summary"]] == [(item["element_id"], item["change"]) for item in record["changes"]]
        return {(item["element_id"], item["change"]) for item in record["changes"]}

    domain, plan = _with_ghost(tmp_path)
    _store(domain, EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False}), EditOp("delete_furniture", "F002", {}))
    everything = told()
    assert ("F002", "removed") in everything
    cloud_file = domain.project / "products" / "classified" / "classified.ply"
    empty_there = cloud_file.read_bytes()
    _now_scanned(domain.project)
    save_plan_model(plan, domain.plan_path.parent)
    ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert told() == everything - {("F002", "removed")}
    cloud_file.write_bytes(empty_there)  # the next scan shows nothing there again: the deletion happens and is named
    save_plan_model(plan, domain.plan_path.parent)
    ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert told() == everything and "all_changes" not in _history(domain).edits()[0]


def test_a_refused_deletion_does_not_cost_the_new_element_beside_it(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    wall = copy.deepcopy(next(item for item in plan.walls if item.id == "W005"))
    edit_id = _store(domain, EditOp("convert_wall_to_furniture", wall.id, {"kind": "builtin_wardrobe"}), EditOp("delete_furniture", "F002", {}))
    [record] = _history(domain).edits()
    assert record["ops"][0]["params"]["_created_ids"]  # a later op could mean this element
    _now_scanned(domain.project)
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    report = ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    assert report.applied == [edit_id] and report.stale == []
    after = domain.load_base()
    assert len(after.furniture) == 3 and len(after.walls) == len(plan.walls) - 1
    [left_out] = _history(domain).edits()[0]["refused_ops"]
    assert left_out["op"] == "delete_furniture" and left_out["code"] == KEY


def test_the_replacement_of_something_that_stays_is_left_out_with_its_deletion(tmp_path: Path) -> None:
    """Else two tables stand in one place."""
    domain, plan = _with_ghost(tmp_path)
    new = {**TABLE, "placement": {"x": 6.6, "y": 3.6}}
    edit_id = _store(domain, EditOp("delete_furniture", "F002", {}), EditOp("add_custom_element", None, new), EditOp("rename_room", "R001", {"name": "Stube", "name_en": "Parlour"}))
    _now_scanned(domain.project)
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    assert ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend()).applied == [edit_id]
    after = domain.load_base()
    assert len(after.furniture) == 2 and "Stube" in {room.name for room in after.rooms}
    assert [item["op"] for item in _history(domain).edits()[0]["refused_ops"]] == ["delete_furniture", "add_custom_element"]


@pytest.mark.parametrize("second, kept", [(0.0, 2), (1.3, 3)])
def test_an_added_piece_the_new_computation_found_itself_is_not_added_again(tmp_path: Path, second: float, kept: int) -> None:
    """The scan shows it now: one table.  Another table right beside it stays."""
    domain, plan = _with_ghost(tmp_path)
    ghost = plan.furniture.pop()
    save_plan_model(plan, domain.plan_path.parent)
    _store(domain, EditOp("add_custom_element", None, {**TABLE, "placement": {"x": 6.6, "y": 3.6}}), EditOp("rename_room", "R001", {"name": "Stube", "name_en": "Parlour"}), source=None)
    fresh = renumbered_recompute(plan)
    ghost.id, ghost.footprint = "F002", [[x, y - second] for x, y in ghost.footprint]
    fresh.furniture.append(ghost)
    after, record = _recomputed(domain, fresh)
    assert len(after.furniture) == kept and "Stube" in {room.name for room in after.rooms}
    assert [item["code"] for item in record.get("refused_ops", [])] == ["assistant.edit.furniture_found"] * (3 - kept)


@pytest.mark.parametrize("aside, kept", [(0.05, 2), (1.3, 3)])
def test_a_piece_an_edit_names_is_not_there_twice(tmp_path: Path, aside: float, kept: int) -> None:
    """The next computation calls a part of it so itself.  The same piece right beside it stays."""
    domain, plan = _with_ghost(tmp_path)
    ghost = next(item for item in plan.furniture if item.id == "F002")
    ghost.label = ghost.semantic_label = "Möbel"
    save_plan_model(plan, domain.plan_path.parent)
    _store(domain, EditOp("set_furniture_class", "F002", {"kind": "chair"}), source=None)
    fresh = renumbered_recompute(plan)
    part = copy.deepcopy(next(item for item in fresh.furniture if item.label == "Möbel"))
    x0, y0 = (min(point[axis] for point in part.footprint) for axis in (0, 1))
    part.id, part.label, part.semantic_label = "F090", "Stuhl", "chair"
    part.footprint = [[x0 + 0.6 * (x - x0), y0 + aside + 0.6 * (y - y0)] for x, y in part.footprint]
    fresh.furniture.append(part)
    after, record = _recomputed(domain, fresh)
    assert len(after.furniture) == kept and sum(item.label == "Stuhl" for item in after.furniture) == kept - 1
    assert "refused_ops" not in record


def test_a_piece_the_same_edit_puts_in_the_place_of_another_is_added(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    _store(domain, EditOp("add_custom_element", None, {**TABLE, "placement": {"x": 6.6, "y": 3.6}}), EditOp("delete_furniture", "F002", {}), source=None)
    history = _history(domain)
    history.data["edits"][0]["ops"][0]["params"].pop("_beside")  # stored before that was noted
    history._write()
    after, record = _recomputed(domain, renumbered_recompute(plan))
    assert len(after.furniture) == 2 and "refused_ops" not in record


@pytest.mark.parametrize("x, kept", [(6.6, True), (2.0, False)])
def test_what_was_to_be_replaced_stays_when_the_replacement_is_refused(tmp_path: Path, x: float, kept: bool) -> None:
    """Only in its place: a deletion elsewhere in the same edit goes on."""
    domain, plan = _with_ghost(tmp_path)
    _store(domain, EditOp("add_custom_element", None, {**TABLE, "placement": {"x": x, "y": 3.6}}), EditOp("delete_furniture", "F002", {}),
           EditOp("rename_room", "R001", {"name": "Stube", "name_en": "Parlour"}))
    history = _history(domain)
    params = history.data["edits"][0]["ops"][0]["params"]
    params["_refs"], params["note_wall"] = {}, "W999"  # names a wall nothing finds again
    history._write()
    after, record = _recomputed(domain, renumbered_recompute(plan))
    assert len(after.furniture) == 1 + kept and "Stube" in {room.name for room in after.rooms}
    assert [item["index"] for item in record["refused_ops"]] == ([0, 1] if kept else [0])


def _recomputed(domain: IndoorDomain, plan: Any) -> tuple[Any, dict[str, Any]]:
    save_plan_model(plan, domain.plan_path.parent)
    ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    return domain.load_base(), _history(domain).edits()[0]


@pytest.mark.parametrize("source", ["ai_review", None])
def test_one_missing_element_does_not_cost_the_other_parts_of_an_edit(tmp_path: Path, source: str | None) -> None:
    from samcloud.dxf.assistant_hooks import stale_edits

    domain, plan = _with_ghost(tmp_path)
    _store(domain, EditOp("rename_room", "R002", {"name": "Hörsaal", "name_en": "Lecture hall"}), EditOp("set_furniture_class", "F002", {"kind": "desk"}),
           EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False}), source=source)
    fresh = renumbered_recompute(plan)
    fresh.furniture = fresh.furniture[:1]
    after, record = _recomputed(domain, fresh)
    assert record["status"] == "active" and "Hörsaal" in {room.name for room in after.rooms}
    [left_out] = record["refused_ops"]
    assert (left_out["op"], left_out["code"]) == ("set_furniture_class", "assistant.history.element_gone")
    assert [item["op"] for item in stale_edits(domain.project, LEVEL_ID)] == ["set_furniture_class"]
    # the element is back with the next computation: all of it applies
    after, record = _recomputed(domain, renumbered_recompute(plan, (0.02, 0.0)))
    assert "refused_ops" not in record and {"R002", "F002", "W001"} <= {item["element_id"] for item in record["changes"]}


def test_parts_of_one_element_apply_together_or_not_at_all(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    _store(domain, EditOp("move_furniture", "F002", {"dx_m": 0.2, "dy_m": 0.0}), EditOp("resize_furniture", "F002", {"width_m": 1.0, "depth_m": 0.6}),
           EditOp("rename_room", "R001", {"name": "Stube", "name_en": "Parlour"}), source=None)
    history = _history(domain)
    history.data["edits"][0]["ops"][1]["params"]["width_m"] = -1.0  # no longer possible
    history._write()
    save_plan_model(renumbered_recompute(plan), domain.plan_path.parent)
    ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend())
    after, record = domain.load_base(), _history(domain).edits()[0]
    assert [item["index"] for item in record["refused_ops"]] == [0, 1] and "Stube" in {room.name for room in after.rooms}
    assert min(x for x, _y in after.furniture[1].footprint) == pytest.approx(6.012)


def _wider_room(plan: Any, share: float) -> Any:
    """The next computation gives a part of the second room to the first one."""
    fresh = renumbered_recompute(plan)
    for room in fresh.rooms:
        points = room.polygon["exterior"]
        if min(x for x, _y in points) > 4.0:
            room.polygon["exterior"] = [[max(x, 4.1 + 3.75 * (1.0 - share)), y] for x, y in points]
            room.area_m2 = 3.75 * share * 4.7
    return fresh


@pytest.mark.parametrize("share, named", [(0.95, True), (0.7, True), (0.5, False)])
def test_a_room_is_found_again_by_its_floor_and_only_as_the_same_room(tmp_path: Path, share: float, named: bool) -> None:
    domain, plan = _with_ghost(tmp_path)
    _store(domain, EditOp("rename_room", "R002", {"name": "Hörsaal", "name_en": "Lecture hall"}), EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False}))
    history = _history(domain)
    del history.data["edits"][0]["signatures"]["R002"]["outline"]  # stored by an older version
    history._write()
    after, _record = _recomputed(domain, _wider_room(plan, share))
    assert [room.name for room in after.rooms if room.name != "Wohnen"] == (["Hörsaal"] if named else ["Schlafen"])


def test_a_room_with_another_outline_gets_the_name_but_not_the_old_outline(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    outline = [[4.1, 0.15], [7.85, 0.15], [7.85, 4.5], [4.1, 4.5]]
    _store(domain, EditOp("rename_room", "R002", {"name": "Hörsaal", "name_en": "Lecture hall"}), EditOp("set_room_polygon", "R002", {"outline": outline}))
    after, record = _recomputed(domain, _wider_room(plan, 0.7))
    [room] = [room for room in after.rooms if room.name == "Hörsaal"]
    assert min(x for x, _y in room.polygon["exterior"]) > 5.0
    assert [(item["op"], item["code"]) for item in record["refused_ops"]] == [("set_room_polygon", "assistant.history.element_changed")]


def test_a_list_of_room_names_goes_on_without_the_missing_room_and_never_to_another_one(tmp_path: Path) -> None:
    domain, plan = _with_ghost(tmp_path)
    _store(domain, EditOp("rename_room", "R001", {"name": "Stube", "name_en": "Parlour"}), EditOp("rename_rooms_bulk", None, {"names": [
        {"id": "R001", "name": "Werkstatt", "name_en": "Workshop"}, {"id": "R002", "name": "Hörsaal", "name_en": "Lecture hall"}]}))
    after, _record = _recomputed(domain, renumbered_recompute(plan))  # the two rooms swap their ids
    assert {room.name for room in after.rooms if room.label_point[0] < 4.0} == {"Werkstatt"}
    fresh = renumbered_recompute(plan)
    fresh.rooms = [room for room in fresh.rooms if room.label_point[0] > 4.0]
    after, record = _recomputed(domain, fresh)
    assert [room.name for room in after.rooms] == ["Hörsaal"]
    assert {item.get("entry") for item in record["refused_ops"]} == {None, "R001"}


@pytest.mark.parametrize("source", ["ai_review", None])
def test_taking_the_replacement_back_brings_the_replaced_table_back(tmp_path: Path, source: str | None) -> None:
    domain = IndoorDomain(make_project(tmp_path, with_cloud=True), LEVEL_ID)
    added = _store(domain, EditOp("add_custom_element", None, TABLE))
    deleted = _store(domain, DELETE, source=source)
    assert "F001" not in {item.id for item in domain.load_base().furniture}
    report = _history(domain).undo(added)
    left = [item.id for item in domain.load_base().furniture]
    if source:
        assert left == ["F001"] and [item["id"] for item in report.stale] == [deleted]
        again = _store(domain, EditOp("add_custom_element", None, TABLE))  # with a replacement the deletion is valid again
        assert ensure_applied(domain.project, LEVEL_ID, backend=domain.history_backend()).stale == [] and again
    else:
        assert left == [] and report.stale == []  # the user deleted it


def test_an_automatic_edit_is_measured_when_the_plan_changed_and_when_nobody_measured_it(tmp_path: Path) -> None:
    domain = IndoorDomain(make_project(tmp_path, with_cloud=True), LEVEL_ID)
    with pytest.raises(HistoryError) as error:
        _store(domain, DELETE, guarded=False)
    assert error.value.key == KEY
    added = _store(domain, EditOp("add_custom_element", None, TABLE))
    late = domain.new_proposal(domain.load_base())
    late.apply(copy.deepcopy(DELETE))
    _history(domain).undo(added)  # meanwhile the replacement is gone
    with pytest.raises(HistoryError, match="visible in the scan"):
        _history(domain).accept_with_report(late, prompt="t", provider="p", model="m", source="ai_review")
    assert [item.id for item in domain.load_base().furniture] == ["F001"]


# ------------------------------------------------------------------------------------------------------- without a cloud

def test_without_a_cloud_an_added_element_justifies_no_deletion(tmp_path: Path) -> None:
    domain = IndoorDomain(make_project(tmp_path, with_cloud=False), LEVEL_ID)
    for size in ([1.25, 0.85, 0.76], [3.0, 3.0, 2.4]):
        proposal = domain.new_proposal(domain.load_base())
        proposal.apply(EditOp("add_custom_element", None, {**copy.deepcopy(TABLE), "parts": [{"type": "box", "size": size, "at": [0, 0, 0]}]}))
        with pytest.raises(EditError) as error:
            proposal.apply(copy.deepcopy(DELETE))
        assert error.value.key == KEY_NO_CLOUD
    plan = domain.load_base()
    twin = copy.deepcopy(plan.furniture[0])
    twin.id = "F002"
    plan.furniture.append(twin)
    proposal = IndoorDomain(domain.project, LEVEL_ID).new_proposal(plan)
    proposal.apply(EditOp("delete_furniture", "F002", {}))  # a real duplicate
    assert [item.id for item in proposal.plan.furniture] == ["F001"]


def test_an_unreadable_cloud_is_said_in_the_result_and_the_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf.ai_review import format_summary_line

    assert IndoorDomain(make_project(tmp_path / "a", with_cloud=False), LEVEL_ID).cloud_unreadable()
    assert not IndoorDomain(make_project(tmp_path / "b", with_cloud=True), LEVEL_ID).cloud_unreadable()
    for status in ("ok", "incomplete", "failed", "skipped", "no_changes"):
        for report in ({"cloud_unreadable": True}, {"auto_stage": {"cloud_unreadable": True}}):
            line = format_summary_line({"status": status, **report}, "en")
            assert "not readable" in line or "nicht lesbar" in line, status
        line = format_summary_line({"status": status, "cloud_unreadable": False}, "en")
        assert "not readable" not in line and "nicht lesbar" not in line


def test_the_warnings_of_the_ai_review_are_in_the_language_of_the_report(tmp_path: Path) -> None:
    from samcloud.report.collect import collect_protocol_data

    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "ai_review_EG.json").write_text(
        '[{"status": "incomplete", "scope": "EG", "reason": "timeout", "cloud_unreadable": true}]', encoding="utf-8")
    said = {language: collect_protocol_data(tmp_path, language).sections["appendix"].data["warnings"] for language in ("de", "en")}
    assert said["de"] == ["KI-Prüfung (EG): Punktwolke nicht lesbar, Löschungen wurden abgelehnt", "KI-Prüfung unvollständig (EG): timeout"]
    assert said["en"] == ["AI review (EG): point cloud not readable, removals were refused", "AI review incomplete (EG): timeout"]


# -------------------------------------------------------------------------------------------------- flat on the ground

@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Any:
    from assistant_outdoor_synthetic import make_outdoor_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_selection import kind_of

    domain = OutdoorDomain(make_outdoor_project(tmp_path_factory.mktemp("site")), "site", mode="outdoor")
    scene = domain.load_base()
    ids = {kind: next(item.id for item in scene.elements.values() if kind_of(item) == kind) for kind in ("curb", "manhole", "pavement")}

    def apply(model: Any, *ops: EditOp, chat: bool = False) -> Any:
        fresh = OutdoorDomain(domain.project, "site", mode="outdoor")
        fresh.protect_visible = not chat
        proposal = fresh.new_proposal(model)
        for op in ops:
            proposal.apply(op)
        return proposal.plan

    return SimpleNamespace(scene=scene, ids=ids, apply=apply)


@pytest.mark.parametrize("name, kind, params", [
    ("delete_curb", "curb", {}), ("delete_manhole", "manhole", {}), ("delete_pavement", "pavement", {}),
    ("offset_curb", "curb", {"distance_m": 2.0}), ("move_manhole", "manhole", {"dx_m": 3.0, "dy_m": 0.0}),
    ("set_manhole", "manhole", {"diameter": 0.3})])
def test_flat_ground_elements_go_only_on_the_users_wish(site: Any, name: str, kind: str, params: dict[str, Any]) -> None:
    op = EditOp(name, site.ids[kind], params)
    with pytest.raises(EditError) as error:
        site.apply(site.scene, copy.deepcopy(op))
    assert error.value.key == KEY_GROUND
    site.apply(site.scene, copy.deepcopy(op), chat=True)


def test_duplicates_and_corrections_of_flat_ground_elements_pass(site: Any) -> None:
    twins = {f"{item_id}-twin": site.scene.elements[item_id].model_copy(update={"id": f"{item_id}-twin"}) for item_id in site.ids.values()}
    double = site.scene.model_copy(update={"elements": {**site.scene.elements, **twins}})
    for kind, item_id in site.ids.items():
        op = EditOp(f"delete_{kind}", f"{item_id}-twin", {})
        assert f"{item_id}-twin" not in site.apply(double, copy.deepcopy(op)).elements
        with pytest.raises(EditError):  # the last one stays
            site.apply(double, copy.deepcopy(op), EditOp(f"delete_{kind}", item_id, {}))
    site.apply(site.scene, EditOp("offset_curb", site.ids["curb"], {"distance_m": 0.1}))
    site.apply(site.scene, EditOp("move_manhole", site.ids["manhole"], {"dx_m": 0.1, "dy_m": 0.05}))
    with pytest.raises(EditError):  # small steps do not add up to a removal
        site.apply(site.scene, *[EditOp("move_manhole", site.ids["manhole"], {"dx_m": 0.2, "dy_m": 0.0}) for _ in range(8)])


# ---------------------------------------------------------------------------------------------------------------- stairs

def _found_and_edit(change: Any) -> tuple[Any, list[Any]]:
    """(plan with the stair the computation found, the stored ops of an edit that added it before)."""
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_stair", None, copy.deepcopy(CURVED)), cloud=_cloud(_treads(CURVED)))
    plan = make_plan()
    found = {**copy.deepcopy(proposal.plan.stairs[0]), "id": "ST001", "evidence": {}, "width_m": 0.77}
    change(found, proposal.ops[0].params["_stair"])
    plan.stairs = [found]
    return plan, proposal.ops


def _replay(plan: Any, ops: list[Any], cloud: Any) -> Proposal:
    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    for op in ops:
        proposal.apply(op.to_dict(), replay=True)
    return proposal


def test_an_edited_stair_takes_the_place_of_a_found_one_only_with_at_least_the_same_evidence() -> None:
    cloud = _cloud(_treads(CURVED))
    plan, ops = _found_and_edit(lambda found, edited: None)
    proposal = _replay(plan, ops, cloud)
    assert len(proposal.plan.stairs) == 1 and proposal.plan.stairs[0]["evidence"] == {"assistant": True}
    assert [(change.change, change.element_id) for change in proposal.changes][0] == ("removed", "ST001")  # said, not silent

    def off(found: dict[str, Any], edited: dict[str, Any]) -> None:  # the old edit was 10 cm too low
        edited["from_z"], edited["to_z"] = edited["from_z"] - 0.1, edited["to_z"] - 0.1

    def half(found: dict[str, Any], edited: dict[str, Any]) -> None:  # ... or only the lower half of the flight
        edited["to_z"] = (edited["from_z"] + edited["to_z"]) / 2.0

    for change, scan, key in ((off, cloud, "better"), (half, cloud, "higher"), (lambda *_a: None, None, "no_cloud")):
        plan, ops = _found_and_edit(change)
        with pytest.raises(EditError) as error:
            _replay(plan, ops, scan)
        assert error.value.key == f"assistant.edit.stair_{key}"  # the reason says what was compared
        by_user = Proposal(copy.deepcopy(plan))  # the same stair from the chat: the user decides
        by_user.apply(ops[0].to_dict(), replay=True)
        assert [stair["evidence"] for stair in by_user.plan.stairs] == [{"assistant": True}]


# ------------------------------------------------------------------------------------------------------------ wall guard

@pytest.mark.parametrize("scan, moved", [("fits", True), ("beyond", False), (None, False)])
def test_the_wall_guard_moves_only_what_keeps_its_points(tmp_path: Path, scan: str | None, moved: bool) -> None:
    from samcloud.assistant.review_wall_guard import _still_backed

    plan = make_plan()
    plan.walls = [plan.walls[0]]  # along y = 0, 0.30 m thick
    item = plan.furniture[0]
    item.footprint = [[1.0, 0.05], [2.0, 0.05], [2.0, 0.85], [1.0, 0.85]]
    rng = np.random.default_rng(3)
    x, y = (1.0, 2.0), ((0.2, 0.84) if scan == "fits" else (0.06, 0.45))
    points = np.column_stack((rng.uniform(*x, 900), rng.uniform(*y, 900), rng.uniform(plan.floor_z + 0.1, plan.floor_z + 0.6, 900)))
    ops = [{"op": "move_furniture", "target": item.id, "params": {"dx_m": 0.0, "dy_m": 0.1 if scan == "fits" else 0.4}}]
    good, left = _still_backed(plan, ops, None if scan is None else _cloud(points))
    assert bool(good) is moved and [row["id"] for row in left] == ([] if moved else [item.id])


def test_of_two_pieces_that_fit_alike_the_one_of_the_same_scanned_object_is_meant() -> None:
    from samcloud.assistant.edits import EditError, resolve_signature, signature_of

    plan = make_plan()
    first = plan.furniture[0]
    first.instance_id = 7
    signature = signature_of(plan, first.id)
    assert signature["instance_id"] == 7

    def beside(shift: float, name: str, instance: int):
        piece = copy.deepcopy(first)
        piece.id, piece.instance_id, piece.footprint = name, instance, [[x + shift, y] for x, y in first.footprint]
        return piece

    plan.furniture = [beside(0.05, "F101", 3), beside(-0.05, "F102", 7)]
    assert resolve_signature(plan, signature, first.id, strict=True) == "F102"
    plan.furniture[1].instance_id = 9
    with pytest.raises(EditError):
        resolve_signature(plan, signature, first.id, strict=True)
    plan.furniture = [beside(4.0, "F103", 7)]  # the number alone finds nothing
    assert resolve_signature(plan, signature, first.id, strict=True) is None
