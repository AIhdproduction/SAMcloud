# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Review edit ops (wall height / length, wall -> furniture, furniture size), the new furniture kinds, the review read
tools (element_fit, element_photos) and the REVIEW line parser.  Synthetic plans, no network."""

from __future__ import annotations

from pathlib import Path

import pytest

from assistant_synthetic import LEVEL_ID, make_plan, make_project
from samcloud.assistant import prompts
from samcloud.assistant.edits import EditError, EditOp, Proposal, find_element
from samcloud.assistant.edits_full import FULL_OPS, full_edit_tools
from samcloud.assistant.evidence import FURNITURE_KINDS, resolve_kind
from samcloud.assistant.history import History, reapply_edit


def _apply(plan, op: str, target: str | None, **params):
    proposal = Proposal(plan)
    proposal.apply(EditOp(op, target, params))
    return proposal


def test_review_ops_are_full_tier_tools() -> None:
    names = {tool.name for tool in full_edit_tools()}
    assert {"set_wall_height", "extend_wall", "convert_wall_to_furniture", "resize_furniture"} <= names <= set(FULL_OPS) | names


def test_set_wall_height_and_back_to_ceiling() -> None:
    proposal = _apply(make_plan(), "set_wall_height", "W005", height_m=1.2)
    wall = find_element(proposal.plan, "W005")[1]
    assert wall.height_m == pytest.approx(1.2) and wall.height_source == "assistant"
    again = Proposal(proposal.plan)
    again.apply(EditOp("set_wall_height", "W005", {"to_ceiling": True}))
    assert find_element(again.plan, "W005")[1].height_m is None
    with pytest.raises(EditError):
        _apply(make_plan(), "set_wall_height", "W005", height_m=9.5)


def test_extend_wall_moves_its_ends_along_the_axis() -> None:
    plan = make_plan()
    before = find_element(plan, "W001")[1].centreline
    proposal = _apply(plan, "extend_wall", "W001", start_m=-0.2, end_m=0.1)
    wall = find_element(proposal.plan, "W001")[1]
    assert wall.centreline[0][0] == pytest.approx(before[0][0] + 0.2)
    assert wall.centreline[-1][0] == pytest.approx(before[-1][0] + 0.1)
    assert wall.face_a[0][0] == pytest.approx(before[0][0] + 0.2)
    with pytest.raises(EditError):
        _apply(make_plan(), "extend_wall", "W001")


def test_convert_wall_to_furniture_and_replay_after_recompute() -> None:
    plan = make_plan()
    proposal = _apply(plan, "convert_wall_to_furniture", "W005", kind="builtin_wardrobe")
    assert find_element(proposal.plan, "W005") is None
    assert not [o for o in proposal.plan.openings if o.host_wall_id == "W005"]  # its door went with it
    item = proposal.plan.furniture[-1]
    assert item.label == "Einbauschrank" and item.catalogue_kind == "builtin_front" and item.layer == "A-EINB"
    assert item.fit["evidence"] == "converted_from_wall" and len(item.footprint) == 4
    assert {c.element_id for c in proposal.changes} >= {"W005", "O001", item.id}
    record = {"ops": [op.to_dict() for op in proposal.ops], "signatures": proposal.signatures}
    replayed = reapply_edit(make_plan(), record)
    assert find_element(replayed, "W005") is None and replayed.furniture[-1].label == "Einbauschrank"


def test_resize_furniture_width_depth_height() -> None:
    plan = make_plan()
    item = plan.furniture[0]
    proposal = _apply(plan, "resize_furniture", item.id, width_m=1.0, depth_m=0.5, height_m=0.9)
    resized = find_element(proposal.plan, item.id)[1]
    from shapely.geometry import Polygon

    rectangle = Polygon(resized.footprint).minimum_rotated_rectangle
    import numpy as np

    coords = np.asarray(rectangle.exterior.coords)[:3]
    sides = sorted(float(np.linalg.norm(b - a)) for a, b in zip(coords[:-1], coords[1:]))
    assert sides == pytest.approx([0.5, 1.0], abs=1e-6)
    assert (resized.z_max - resized.z_min) == pytest.approx(0.9) and resized.default_height_m == pytest.approx(0.9 + resized.z_min - plan.floor_z)
    assert Polygon(resized.footprint).centroid.distance(Polygon(item.footprint).centroid) < 1e-6
    with pytest.raises(EditError):
        _apply(make_plan(), "resize_furniture", item.id)


def test_new_furniture_kinds_resolve_to_pipeline_labels() -> None:
    assert resolve_kind("Unterschrank").catalogue_kind == "kitchen_base"
    assert resolve_kind("Oberschrank").layer == "A-OBEN" and resolve_kind("upper cabinet").default_z_m is not None
    assert resolve_kind("TV").key == "television" and resolve_kind("Monitor").key == "monitor"
    assert resolve_kind("tv stand").key == "sideboard"  # older alias unchanged
    assert {"builtin_wardrobe", "kitchen_base", "kitchen_upper", "tall_unit", "monitor", "television"} <= set(FURNITURE_KINDS)


def test_set_furniture_class_changes_the_type() -> None:
    proposal = _apply(make_plan(), "set_furniture_class", "F001", kind="shelf")
    item = find_element(proposal.plan, "F001")[1]
    assert item.label == "Regal" and item.semantic_label == "shelf"


def test_review_ops_go_through_the_history(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    from samcloud.assistant.domains.indoor import IndoorDomain

    domain = IndoorDomain(project, LEVEL_ID)
    proposal = _apply(domain.load_base(), "set_wall_height", "W005", height_m=1.1)
    report = History.load(project, LEVEL_ID).accept_with_report(proposal, prompt="review", provider="ollama", model="m",
                                                              source="ai_review")
    history = History.load(project, LEVEL_ID)
    assert history.edit(report.edit_id)["source"] == "ai_review"
    assert find_element(domain.current_model(), "W005")[1].height_m == pytest.approx(1.1)
    history.undo(report.edit_id)
    assert find_element(domain.current_model(), "W005")[1].height_m is None


# ------------------------------------------------------------------------------------------------------ read tools

def test_element_fit_metrics_on_the_synthetic_cloud(tmp_path: Path) -> None:
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.review_tools import element_fit

    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    ctx = domain.tool_context(domain.load_base(), tier="full")
    wall = element_fit(ctx, "W001")
    assert wall["kind"] == "wall" and wall["points"] > 0 and "rms_m" in wall and "coverage" in wall
    assert isinstance(wall["doubtful"], bool) and isinstance(wall["reasons"], list)
    table = element_fit(ctx, "F001")
    assert table["kind"] == "furniture" and "inside_share" in table and "classes" in table
    door = element_fit(ctx, "O001")
    assert door["kind"] == "door" and "core_points" in door
    assert element_fit(ctx, "NOPE")["found"] is False
    names = [tool.name for tool in domain.tools("full")]
    assert "element_fit" in names and "element_photos" in names
    assert "element_fit" not in [tool.name for tool in domain.tools("elements")]


def test_element_photos_without_vision_or_dense_model(tmp_path: Path) -> None:
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.providers.base import ToolCall
    from samcloud.assistant.tools import dispatch

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    ctx = domain.tool_context(domain.load_base(), tier="full", images_allowed=False)
    result = dispatch(ctx, ToolCall("p1", "element_photos", {"element_id": "F001"}))
    assert not result.error and not result.images and "cannot see images" in result.content
    ctx = domain.tool_context(domain.load_base(), tier="full", images_allowed=True)
    result = dispatch(ctx, ToolCall("p2", "element_photos", {"element_id": "F001"}))
    assert not result.error and not result.images and "no dense photo model" in result.content


def test_review_line_parser() -> None:
    text = 'Fertig.\nREVIEW {"elements": [{"id": "W1", "verdict": "fixed", "reason": "x"}, {"id": "F2", "verdict": "??"}], ' \
           '"suggestions": ["W3 teilen"]}'
    assert prompts.parse_review_line(text) == [{"id": "W1", "verdict": "fixed", "reason": "x"},
                                               {"id": "F2", "verdict": "ok", "reason": ""}]
    assert prompts.parse_review_suggestions(text) == ["W3 teilen"]
    assert prompts.parse_review_line("no line") == [] and prompts.parse_review_line("REVIEW {broken") == []
    extra = prompts.review_system_extra("indoor", "de", photos=False)
    assert "NIE perfekt" in extra and "BEISPIELE" in extra and "German" in extra and "sieht keine Bilder" in extra
    english = prompts.review_system_extra("indoor", "en", photos=False)
    assert "NEVER perfect" in english and "EXAMPLES" in english and "cannot see images" in english
    assert len(extra) < 14000  # the whole indoor context: about 3.5k tokens, fits a 16k-context model with the lean tools
    assert "storey" in prompts.review_final_prompt({"checked": 3}, kind="indoor")


# ----------------------------------------------------------------------------------------- follow-up ops (round 2)

def test_split_wall_and_merge_it_back() -> None:
    plan = make_plan()
    proposal = _apply(plan, "split_wall", "W001", at=[5.0, 0.03])
    first = find_element(proposal.plan, "W001")[1]
    second = proposal.plan.walls[proposal.plan.walls.index(first) + 1]
    assert second.id == "W006" and first.centreline[-1] == pytest.approx([5.0, 0.0]) and second.centreline[0] == pytest.approx([5.0, 0.0])
    assert find_element(proposal.plan, "O002")[1].host_wall_id == "W001"  # the window at x=2 stays on the first piece
    with pytest.raises(EditError):  # through the window
        _apply(make_plan(), "split_wall", "W001", at=[2.0, 0.0])
    with pytest.raises(EditError):  # too close to an end
        _apply(make_plan(), "split_wall", "W001", station_m=0.1)
    merged = Proposal(proposal.plan)
    merged.apply(EditOp("merge_walls", "W001", {"other": "W006"}))
    wall = find_element(merged.plan, "W001")[1]
    assert find_element(merged.plan, "W006") is None
    assert wall.centreline[0] == pytest.approx([0.0, 0.0]) and wall.centreline[-1] == pytest.approx([8.0, 0.0])
    with pytest.raises(EditError):  # not collinear
        _apply(make_plan(), "merge_walls", "W001", other="W002")


def test_resize_ceiling_object() -> None:
    plan = make_plan()
    square = [[2.0, 2.0], [2.8, 2.0], [2.8, 2.3], [2.0, 2.3]]
    plan.ceiling_objects.append({"id": "C001", "label": "Leuchte", "semantic_label": "lamp", "footprint": square,
                                 "z_min": plan.floor_z + 2.3, "z_max": plan.floor_z + 2.4,
                                 "mesh": {"vertices": [[x, y, plan.floor_z + 2.3] for x, y in square], "faces": [[0, 1, 2], [0, 2, 3]]}})
    proposal = _apply(plan, "resize_ceiling_object", "C001", width_m=0.5)
    from shapely.geometry import Polygon

    item = proposal.plan.ceiling_objects[0]
    rectangle = Polygon(item["footprint"]).minimum_rotated_rectangle
    import numpy as np

    coords = np.asarray(rectangle.exterior.coords)[:3]
    sides = sorted(float(np.linalg.norm(b - a)) for a, b in zip(coords[:-1], coords[1:]))
    assert sides == pytest.approx([0.3, 0.5], abs=1e-6)
    assert np.asarray(item["mesh"]["vertices"])[:, 0].max() == pytest.approx(2.65)
    with pytest.raises(EditError):
        _apply(make_plan(), "resize_ceiling_object", "C001", width_m=0.5)  # no such object


def test_outdoor_fence_and_site_wall_conversions() -> None:
    from assistant_outdoor_synthetic import shared_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_edits import kind_of

    domain = OutdoorDomain(shared_project(), "site", mode="outdoor")
    base = domain.load_base()
    fence_id = next(e.id for e in base.elements.values() if kind_of(e) == "fence")
    proposal = domain.new_proposal(base)
    proposal.apply(EditOp("convert_fence_to_site_wall", fence_id, {"thickness": 0.3}))
    scene = proposal.plan
    assert fence_id not in scene.elements
    wall = next(e for e in scene.elements.values() if (e.evidence or {}).get("converted_from") == fence_id)
    assert kind_of(wall) == "site_wall" and wall.params.thickness == pytest.approx(0.3) and wall.params.footprint
    assert wall.params.top_z > wall.params.base_z
    back = domain.new_proposal(scene)
    back.apply(EditOp("convert_site_wall_to_fence", wall.id, {}))
    fence = next(e for e in back.plan.elements.values() if (e.evidence or {}).get("converted_from") == wall.id)
    assert kind_of(fence) == "fence" and fence.params.height > 0.3 and len(fence.params.axis) >= 2
    from samcloud.assistant import review

    actions = review._actions(proposal)
    assert actions[fence_id][0] == "type_changed" and actions[fence_id][1].startswith("site_wall (")
