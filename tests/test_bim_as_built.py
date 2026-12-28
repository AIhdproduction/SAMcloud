# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF, IFC and plan model show the same elements with the same sizes: measured sizes count, and what the exporter has to
adapt is taken over by the plan (:mod:`samcloud.bim.as_built`).  Synthetic plans, no GPU, no LLM."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from shapely.geometry import Polygon

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, Proposal, find_element
from samcloud.assistant.export_consistency import mismatch_keys, model_consistency
from samcloud.assistant.history import History, ensure_applied
from samcloud.assistant.paths import assistant_dir, plan_model_path
from samcloud.assistant.quality.model import Scorecard, weighted_score
from samcloud.assistant.score_guard import ScoreGuard
from samcloud.bim.as_built import as_built, as_built_level, as_built_plan, not_built
from samcloud.bim.plan_model import SLIT_FILL, BuildingPlan, PlanFurniture, PlanOpening, PlanRoom, PlanWall, load_plan_model, save_plan_model
from samcloud.bim.scene_builder import build_scene


def _wall(name: str, a: tuple[float, float], b: tuple[float, float], thickness: float, kind: str = "interior", evidence: str = "face") -> PlanWall:
    return PlanWall(name, [list(a), list(b)], thickness, kind, evidence)


def _room(name: str, x0: float, y0: float, x1: float, y1: float) -> PlanRoom:
    ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return PlanRoom(name, name, {"exterior": ring, "holes": []}, (x1 - x0) * (y1 - y0), [(x0 + x1) / 2, (y0 + y1) / 2])


def _flat(walls: list[PlanWall] = (), openings: list[PlanOpening] = (), rooms: list[PlanRoom] | None = None, furniture: list[PlanFurniture] = (), scale: float = 1.0) -> BuildingPlan:
    """8 x 5 m, outer walls 0.33 m (no standard thickness near the measured one is hit exactly)."""
    outer = [_wall("W001", (0, 0), (8, 0), 0.33, "exterior"), _wall("W002", (8, 0), (8, 5), 0.33, "exterior"),
             _wall("W003", (8, 5), (0, 5), 0.33, "exterior"), _wall("W004", (0, 5), (0, 0), 0.33, "exterior")]
    plan = BuildingPlan("synthetic", "level_1", "1", scale, {"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()}, 0.0, 2.5 * scale,
                        walls=[*outer, *walls], rooms=[_room("R001", 0.165, 0.165, 7.835, 4.835)] if rooms is None else rooms, openings=list(openings), furniture=list(furniture))
    if scale != 1.0:
        for wall in plan.walls:
            wall.centreline = (np.asarray(wall.centreline) * scale).tolist()
        for room in plan.rooms:
            room.polygon["exterior"] = (np.asarray(room.polygon["exterior"]) * scale).tolist()
            room.label_point = [v * scale for v in room.label_point]
        for opening in plan.openings:
            opening.center = [v * scale for v in opening.center]
    return plan


def _keys(plan: BuildingPlan) -> set[tuple[str, str]]:
    return mismatch_keys(model_consistency(plan))


def _built_walls(plan: BuildingPlan) -> dict[str, Any]:
    return {e.tag: e.params for e in build_scene(plan).elements.values() if e.kind.value == "wall"}


# ------------------------------------------------------------------------------------------------- measured sizes count
def test_a_measured_thickness_and_door_are_built_as_measured() -> None:
    door = PlanOpening("O001", "door", [4.0, 2.5], 0.783, math.pi / 2, 0.172, host_wall_id="W005", head_m=2.06, height_source="points")
    plan = _flat([_wall("W005", (4, 0), (4, 5), 0.172)], [door])
    scene = build_scene(plan)
    by_tag = {(e.tag, e.kind.value): e for e in scene.elements.values()}
    assert by_tag["W005", "wall"].params.thickness == pytest.approx(0.172)
    opening = by_tag["O001", "opening"].params
    assert opening.width == pytest.approx(0.783) and opening.height == pytest.approx(2.06)
    assert by_tag["O001", "door"].properties["NominalWidth"].value == pytest.approx(0.70)  # the standard stays as the name of the door
    assert not {key for key in _keys(plan) if key[0] != "R001"}  # the room is drawn over the wall


def test_the_pieces_of_one_line_take_their_common_measured_thickness() -> None:
    door = PlanOpening("O001", "door", [4.0, 2.5], 0.9, math.pi / 2, 0.16, host_wall_id="W005")
    plan = _flat([_wall("W005", (4, 0), (4, 2.05), 0.160), _wall("W006", (4, 2.95), (4, 5), 0.180)], [door])
    thickness = {round(params.thickness, 4) for name, params in _built_walls(plan).items() if name in ("W005", "W006")}
    assert thickness == {0.17}  # flush at the door, and no standard (0.175)


def test_a_thin_screen_keeps_its_outline() -> None:
    ring = [[2.0, 1.0], [2.0, 1.011], [4.2, 1.011], [4.2, 1.0]]  # as thin as the 1 cm the outline is simplified by
    plan = _flat(furniture=[PlanFurniture("F001", None, "TV", "tv", None, "A-FURN", ring, default_height_m=1.0)])
    (item,) = [e for e in build_scene(plan).elements.values() if e.tag == "F001"]
    assert Polygon(item.params.footprint).area == pytest.approx(Polygon(ring).area, rel=0.01)
    assert _keys(plan) == set()


# --------------------------------------------------------------------------------------- the plan takes over what is built
def _cases() -> dict[str, BuildingPlan]:
    def door(x: float, y: float, width: float, axis: float, host: str | None, thickness: float, kind: str = "door") -> PlanOpening:
        return PlanOpening("O001", kind, [x, y], width, axis, thickness, host_wall_id=host)

    up = math.pi / 2
    return {
        "one wall measured twice": _flat([_wall("W005", (4, 0), (4, 5), 0.30), _wall("W006", (4.05, 1), (4.05, 2.2), 0.20)]),
        "a slit between two layers": _flat([_wall("W005", (4, 0), (4, 5), 0.20), _wall("W006", (4.19, 1), (4.19, 3.5), 0.12)]),
        "an end short of the next wall": _flat([_wall("W005", (4, 0), (4, 4.3), 0.15)]),
        "a wall longer than the room": _flat([_wall("W005", (4, 0.4), (4, 5), 0.15), _wall("W006", (4, 2.5), (7.6, 2.5), 0.12)]),
        "a door in a wall join": _flat([_wall("W005", (4, 0), (4, 5), 0.20)], [door(4.0, 0.56, 0.9, up, "W005", 0.20)]),
        "a wall ends in the passage": _flat([_wall("W005", (4, 0), (4, 5), 0.20), _wall("W006", (4, 3.0), (8, 3.0), 0.10)], [door(4.0, 2.7, 1.6, up, "W005", 0.20, "passage")]),
        "a wall through the room": _flat([_wall("W005", (3, 0), (3, 5), 0.20)]),
        "an opening beside its wall": _flat([_wall("W005", (4, 0), (4, 5), 0.20)], [door(4.13, 2.5, 1.2, up, None, 0.10, "window")]),
        "a sheet inside a wall": _flat([_wall("W005", (4, 0), (4, 5), 0.30), _wall("W006", (4.1, 1), (4.1, 4), 0.05, evidence="sheet")]),
    }


@pytest.mark.parametrize("name", list(_cases()))
def test_plan_and_export_agree_once_the_plan_is_as_built(name: str) -> None:
    raw = _cases()[name]
    plan, changes = as_built(raw)
    assert changes and as_built_plan(plan) and not as_built_plan(raw)
    assert _keys(plan) == set()
    assert as_built(plan)[1] == []  # building it again changes nothing
    again = BuildingPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert as_built(again)[1] == []


@pytest.mark.parametrize("name", ["a slit between two layers", "a door in a wall join", "a wall ends in the passage", "a wall through the room", "an opening beside its wall"])
def test_these_plans_deviated_before(name: str) -> None:
    assert _keys(_cases()[name])


def test_plan_units_do_not_matter() -> None:
    walls = [_wall("W005", (3, 0), (3, 4.3), 0.17)]
    metres, _ = as_built(_flat(walls, [PlanOpening("O001", "door", [3.0, 0.56], 0.9, math.pi / 2, 0.17, host_wall_id="W005")]))
    scaled, _ = as_built(_flat([_wall("W005", (3, 0), (3, 4.3), 0.17)], [PlanOpening("O001", "door", [3.0, 0.56], 0.9, math.pi / 2, 0.17, host_wall_id="W005")], scale=2.5))
    assert np.allclose(np.asarray(metres.openings[0].center) * 2.5, scaled.openings[0].center, atol=1e-6)
    assert _keys(scaled) == set() and [r.id for r in scaled.rooms] == [r.id for r in metres.rooms]


def test_nothing_changes_where_nothing_has_to_be_adapted() -> None:
    raw = _flat()
    plan, changes = as_built(raw)
    assert changes == []
    assert [w.to_dict() for w in plan.walls] == [w.to_dict() for w in raw.walls]
    assert [r.to_dict() for r in plan.rooms] == [r.to_dict() for r in raw.rooms]


def test_real_openings_and_distances_stay() -> None:
    """Counter-examples: a wide opening without a wall end, a free-standing wall, a glass front and a gate stay as measured."""
    gate = PlanOpening("O001", "passage", [2.5, 0.0], 3.2, 0.0, 0.33, host_wall_id="W001")
    glass = PlanOpening("O002", "window", [5.0, 5.0], 4.6, 0.0, 0.33, host_wall_id="W003", sill_m=0.0, head_m=2.4, glazed=True)
    plan, _ = as_built(_flat([_wall("W005", (3.0, 1.5), (3.0, 3.5), 0.13)], [gate, glass]))
    found = {o.id: o for o in plan.openings}
    assert found["O001"].width_m == pytest.approx(3.2) and found["O001"].center == pytest.approx([2.5, 0.0])
    assert found["O002"].width_m == pytest.approx(4.6) and found["O002"].center == pytest.approx([5.0, 5.0])
    free = next(w for w in plan.walls if w.id == "W005")
    assert free.centreline == [[3.0, 1.5], [3.0, 3.5]] and free.thickness_m == pytest.approx(0.13)


def test_the_room_a_wall_divides_becomes_two_rooms() -> None:
    plan, _ = as_built(_cases()["a wall through the room"])
    assert [room.id for room in plan.rooms] == ["R001", "R002"]
    assert sum(room.area_m2 for room in plan.rooms) == pytest.approx((7.67 - 0.20) * 4.67, abs=0.01)
    for room in plan.rooms:
        assert Polygon(room.polygon["exterior"]).area == pytest.approx(room.area_m2, abs=1e-6)


def test_the_measured_values_stay_in_the_plan() -> None:
    raw = _cases()["a door in a wall join"]
    plan, _ = as_built(raw)
    assert plan.openings[0].detected_center == raw.openings[0].center
    assert plan.openings[0].center != raw.openings[0].center


def test_the_opening_is_hosted_by_the_piece_it_lies_in() -> None:
    """The door between two pieces of one wall names the short piece beside it; as built one of the pieces spans the door."""
    from samcloud.bim.invariants import plan_violations

    door = PlanOpening("O001", "door", [4.0, 1.0], 0.9, math.pi / 2, 0.20, host_wall_id="W006")
    plan, _ = as_built(_flat([_wall("W005", (4, 1.46), (4, 1.7), 0.20), _wall("W006", (4, 1.7), (4, 2.0), 0.20, evidence="door-fill"), _wall("W007", (4, 2.0), (4, 5), 0.20)], [door]))
    host = next(wall for wall in plan.walls if wall.id == plan.openings[0].host_wall_id)
    low, high = sorted(point[1] for point in host.centreline)
    assert low - 0.01 <= 1.0 <= high + 0.01
    assert not [row for row in plan_violations(plan) if row["rule"] == "wall_in_door"]


def _corner(thickness: float) -> BuildingPlan:
    """An outer corner of W001 and the short W002 (0.6 m), whose other end meets W003; W004 ends beside W002 near the corner."""
    walls = [_wall("W001", (0, 0), (3.2, 0), thickness, "exterior"), _wall("W002", (3.384, 0.184), (3.384, 0.80), thickness, "exterior"),
             _wall("W003", (3.0, 0.62), (3.6, 0.62), thickness, "exterior"), _wall("W004", (5.4, 0.293), (3.63, 0.293), thickness, "exterior")]
    plan = _flat()
    plan.walls, plan.rooms = walls, []
    return plan


@pytest.mark.parametrize("thickness", [0.36, 0.368, 0.376])
def test_the_outer_corner_stays_closed_whatever_the_measured_thickness(thickness: float) -> None:
    scene = build_scene(_corner(thickness))
    names = {e.id: e.tag for e in scene.elements.values() if e.kind.value == "wall"}
    corners = {frozenset((names[e.params.wall_a], names[e.params.wall_b])) for e in scene.elements.values() if e.kind.value == "wall_join" and e.params.join_type.value == "L"}
    assert frozenset(("W001", "W002")) in corners


def test_an_invalid_overlay_is_repeated_on_the_grid() -> None:
    """GEOS can return a polygon with nested holes without an error; its area was negative and the inside counted as outdoors."""
    from shapely import box, difference

    from samcloud.bim.scene_builder import _safe_overlay

    calls = []

    def fails_once(one: Any, other: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return difference(one, other, **kwargs) if kwargs else Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])

    result = _safe_overlay(fails_once, box(0, 0, 4, 4), box(1, 1, 2, 2))
    assert result.is_valid and result.area == pytest.approx(15.0) and len(calls) == 2


def test_the_drawing_shows_a_thin_screen_as_deep_as_the_ifc() -> None:
    from samcloud.dxf import plan_sync

    drawer = next(value for value in vars(plan_sync).values() if isinstance(value, type) and hasattr(value, "_oriented_rectangle"))
    ring = [(0.0, 0.0), (1.6, 0.0), (1.6, 0.0135), (0.0, 0.0135)]
    assert drawer._oriented_rectangle(SimpleNamespace(upm=1.0), Polygon(ring)).area == pytest.approx(1.6 * 0.0135, rel=1e-3)
    flat = drawer._oriented_rectangle(SimpleNamespace(upm=1.0), Polygon([(0.0, 0.0), (1.6, 0.0), (1.6, 0.0001), (0.0, 0.0001)]))
    assert flat.is_valid and flat.area > 0.0


# ------------------------------------------------------------------------------------------------------- levels and edits
def _project(tmp_path: Path, name: str = "a wall through the room") -> Path:
    project = make_project(tmp_path, with_cloud=False)
    plan = _cases()[name]
    plan.level_id = LEVEL_ID
    save_plan_model(plan, plan_model_path(project, LEVEL_ID).parent)
    return project


def _plan(project: Path) -> BuildingPlan:
    return load_plan_model(plan_model_path(project, LEVEL_ID))


def _accept(project: Path, *ops: EditOp, source: str | None = None) -> Any:
    proposal = Proposal(_plan(project))
    for op in ops:
        proposal.apply(op)
    return History.load(project, LEVEL_ID).accept_with_report(proposal, prompt="t", provider="fake", model="m", source=source)


def test_a_level_without_edits_is_written_once(tmp_path: Path) -> None:
    project = _project(tmp_path)
    assert as_built_level(project, LEVEL_ID) is True
    assert _keys(_plan(project)) == set() and not assistant_dir(project, LEVEL_ID).exists()
    before = plan_model_path(project, LEVEL_ID).read_bytes()
    assert as_built_level(project, LEVEL_ID) is False
    assert plan_model_path(project, LEVEL_ID).read_bytes() == before


def test_an_edited_level_keeps_its_edits_and_can_be_undone(tmp_path: Path) -> None:
    project = _project(tmp_path)
    edit = _accept(project, EditOp("rename_room", "R001", {"name": "Wohnen", "name_en": "Living"})).edit_id
    assert _keys(_plan(project))  # an edit of a plan as measured does not touch the rest
    assert as_built_level(project, LEVEL_ID) is True
    plan = _plan(project)
    assert _keys(plan) == set() and {room.name for room in plan.rooms} == {"Wohnen"}
    assert ensure_applied(project, LEVEL_ID).changed is False and as_built_level(project, LEVEL_ID) is False
    History.load(project, LEVEL_ID).undo(edit)
    plan = _plan(project)
    assert _keys(plan) == set() and {room.name for room in plan.rooms} == {"R001"}


def test_every_edit_keeps_plan_and_export_together(tmp_path: Path) -> None:
    project = _project(tmp_path)
    as_built_level(project, LEVEL_ID)
    _accept(project, EditOp("move_wall", "W005", {"offset_m": 0.4, "chain": False}))
    _accept(project, EditOp("set_wall_thickness", "W005", {"thickness_m": 0.28, "chain": False}))
    plan = _plan(project)
    assert _keys(plan) == set() and find_element(plan, "W005")[1].thickness_m == pytest.approx(0.28)


def test_a_lost_state_file_does_not_apply_the_edits_twice(tmp_path: Path) -> None:
    project = _project(tmp_path)
    as_built_level(project, LEVEL_ID)
    _accept(project, EditOp("move_wall", "W005", {"offset_m": 0.4, "chain": False}))
    before = find_element(_plan(project), "W005")[1].centreline
    (assistant_dir(project, LEVEL_ID) / "state.json").write_text("{}", encoding="utf-8")
    ensure_applied(project, LEVEL_ID)
    assert find_element(_plan(project), "W005")[1].centreline == before


def test_a_recomputed_plan_is_brought_to_the_built_state_with_its_edits(tmp_path: Path) -> None:
    project = _project(tmp_path)
    as_built_level(project, LEVEL_ID)
    _accept(project, EditOp("move_wall", "W005", {"offset_m": 0.4, "chain": False}))
    moved = find_element(_plan(project), "W005")[1].centreline
    _accept(project, EditOp("rename_room", "R002", {"name": "Bad", "name_en": "Bathroom"}))  # a room that exists as built only
    raw = _cases()["a wall through the room"]
    raw.level_id = LEVEL_ID
    raw.source = {"result_fingerprint": "new"}
    save_plan_model(raw, plan_model_path(project, LEVEL_ID).parent)
    report = ensure_applied(project, LEVEL_ID)
    plan = _plan(project)
    assert len(report.applied) == 2 and report.stale == []
    assert np.allclose(find_element(plan, "W005")[1].centreline, moved, atol=2e-3)
    assert "Bad" in {room.name for room in plan.rooms} and _keys(plan) == set()


# ------------------------------------------------------------------------------------------------------------ score guard
def _guard(project: Path, logs: list[str]) -> tuple[ScoreGuard, IndoorDomain]:
    domain = IndoorDomain(project, LEVEL_ID)
    from test_ai_review_k4_attempts import _check, _settings

    card = lambda _plan: Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score([_check("indoor.extent", 1.0)]), checks=[_check("indoor.extent", 1.0)], seconds=0.0)  # noqa: E731
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=card, log=logs.append)
    guard.configure(_settings())
    base = domain.load_base()
    guard.start(card(base), base)
    return guard, domain


def _turn(project: Path, guard: ScoreGuard, domain: IndoorDomain, *ops: EditOp) -> None:
    proposal = domain.new_proposal(domain.load_base())
    for op in ops:
        proposal.apply(op)
    History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)


@pytest.mark.parametrize("built", [False, True])
def test_the_guard_keeps_a_thickness_that_is_no_standard(tmp_path: Path, built: bool) -> None:
    project, logs = _project(tmp_path), []
    if built:
        as_built_level(project, LEVEL_ID)
    guard, domain = _guard(project, logs)
    _turn(project, guard, domain, EditOp("set_wall_thickness", "W005", {"thickness_m": 0.27, "chain": False}))
    assert find_element(_plan(project), "W005")[1].thickness_m == pytest.approx(0.27)
    assert not any("would deviate" in line for line in logs)


def test_the_guard_keeps_an_opening_the_export_moves_out_of_a_join(tmp_path: Path) -> None:
    project, logs = _project(tmp_path, "a door in a wall join"), []
    as_built_level(project, LEVEL_ID)
    guard, domain = _guard(project, logs)
    _turn(project, guard, domain, EditOp("set_opening", "O001", {"width_m": 1.0}))
    opening = find_element(_plan(project), "O001")[1]
    assert opening.width_m == pytest.approx(1.0) and _keys(_plan(project)) == set()
    assert not any("would deviate" in line for line in logs)


def test_the_guard_takes_back_an_edit_the_export_undoes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim import scene_builder

    project, logs = _project(tmp_path), []
    as_built_level(project, LEVEL_ID)
    original = scene_builder.build_scene

    def stubborn(plan: Any, *args: Any, **kwargs: Any) -> Any:  # an exporter that builds W005 0.20 m thick whatever is asked
        scene = original(plan, *args, **kwargs)
        for element in scene.elements.values():
            if element.tag == "W005":
                element.params = element.params.model_copy(update={"thickness": 0.20})
        return scene

    monkeypatch.setattr(scene_builder, "build_scene", stubborn)
    guard, domain = _guard(project, logs)
    _turn(project, guard, domain, EditOp("set_wall_thickness", "W005", {"thickness_m": 0.30, "chain": False}))
    assert any("would deviate from the plan (DXF = IFC check)" in line and "W005: thickness" in line for line in logs)
    assert History.load(project, LEVEL_ID).active_edits() == []


def test_not_built_names_a_lost_wall_and_allows_a_closed_end() -> None:
    before = _flat()
    wanted = _flat([_wall("W005", (4, 0), (4, 4.3), 0.15)])
    assert not_built(before, wanted, as_built(wanted)[0], {"W005"}) == []  # its end reaches the outer wall
    assert [row["what"] for row in not_built(before, wanted, before, {"W005"})] == ["missing in ifc"]


def test_slit_pieces_of_a_scan_do_not_pile_up() -> None:
    fill = _wall("W001-1s", (3, 0), (3.1, 0), 0.33, "exterior", SLIT_FILL)
    plan, changes = as_built(_flat([fill]))
    assert "W001-1s" not in {wall.id for wall in plan.walls} and "W001-1s" not in _built_walls(_flat([fill]))
    assert [row["what"] for row in changes] == ["removed"]
