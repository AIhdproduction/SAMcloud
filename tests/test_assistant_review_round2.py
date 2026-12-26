# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Round 2 of the automatic AI review: the two separate agent contexts (indoor / outdoor), the reason every edit needs,
the storey-level read tools (room_check, wall_continuation, wall_behind), the room / floor / ceiling / furniture-height
ops, German + English room names through to the DXF label and the IFC space, the outdoor review ops (merge curbs /
fences, fence height reference, tree -> shrub), the photo fallbacks and the context budget.  Synthetic data, no network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import LEVEL_ID, make_plan, make_project, make_result
from samcloud.assistant import prompts, prompts_indoor, prompts_outdoor, prompts_review, review
from samcloud.assistant.edits import EditError, EditOp, Proposal, find_element, room_names
from samcloud.assistant.history import reapply_edit
from samcloud.assistant.providers.base import ModelInfo, ToolCall
from samcloud.assistant.tools import REASON_REQUIRED_KEY, REVIEW_LEAN_DROP, dispatch, tool_specs


def _apply(plan: Any, op: str, target: str | None, cloud: Any = None, **params: Any) -> Proposal:
    proposal = Proposal(plan)
    proposal.apply(EditOp(op, target, params), cloud=cloud)
    return proposal


def _indoor_ctx(tmp_path: Path, **kwargs: Any) -> Any:
    from samcloud.assistant.domains.indoor import IndoorDomain

    domain = IndoorDomain(make_project(tmp_path, with_cloud=True), LEVEL_ID)
    domain.protect_visible = False  # these tests edit freely, like the user in the chat
    return domain.tool_context(domain.load_base(), tier="full", **kwargs)


# ------------------------------------------------------------------------------------------ two separate contexts

INDOOR_ONLY = ("room_check", "wall_continuation", "convert_wall_to_furniture", "rename_room", "set_furniture_z", "wardrobe")
OUTDOOR_ONLY = ("set_building", "merge_curbs", "set_fence_base", "convert_tree_to_shrub", "swissBUILDINGS3D", "LV95")
HEADINGS = {"de": ("INNENMODELL", "AUSSENMODELL"), "en": ("INDOOR MODEL", "OUTDOOR SITE MODEL")}


@pytest.mark.parametrize("lang", ["de", "en"])
def test_each_kind_gets_only_its_own_domain_context(lang: str) -> None:
    indoor = prompts.review_system_extra("indoor", lang, project_type="indoor scan", storey={"floor": 0.0, "ceiling": 2.5})
    outdoor = prompts.review_system_extra("outdoor", lang, project_type="outdoor drone survey")
    for word in INDOOR_ONLY:
        assert word in indoor, word
    for word in OUTDOOR_ONLY:
        assert word in outdoor, word
    assert HEADINGS[lang][0] in indoor and HEADINGS[lang][1] not in indoor
    assert HEADINGS[lang][1] in outdoor and HEADINGS[lang][0] not in outdoor
    upper_in, upper_out = indoor.upper(), outdoor.upper()
    for word in ("set_building", "merge_curbs", "set_fence_base", "LV95", "curb", "Randstein", "swissBUILDINGS3D"):
        assert word.upper() not in upper_in, f"outdoor term {word!r} in the indoor context"
    for word in ("room_check", "wall_continuation", "rename_room", "wardrobe", "Schrank", "set_furniture_z", "IfcSpace"):
        assert word.upper() not in upper_out, f"indoor term {word!r} in the outdoor context"
    # the small shared core is in both
    core = prompts_review.core_rules(lang)
    assert core in indoor and core in outdoor
    assert "REVIEW {" in indoor and "REVIEW {" in outdoor


def test_core_and_principles_exist_in_german_and_english() -> None:
    core_de, core_en = prompts_review.core_rules("de"), prompts_review.core_rules("en")
    assert "NIE perfekt" in core_de and "NEVER perfect" in core_en
    assert "Begründung" in core_de and "reason" in core_en and "reason" in core_de
    assert "rückgängig" in core_de and "undo" in core_en
    assert "QA" in core_de and "QA" in core_en
    assert "BEISPIELE" in core_de and "EXAMPLES" in core_en
    assert "WENDE" in core_de and "APPLY" in core_en  # decide and act
    for module, de_words, en_words in (
            (prompts_indoor, ("Überall ein Boden und überall eine Decke", "hinter dem Schrank weiter", "vom Boden bis zur Decke",
                              "Deutsch UND Englisch", "Aussenwänden"),
             ("A floor everywhere and a ceiling everywhere", "continues behind the wardrobe", "floor to the ceiling",
              "German AND English", "exterior walls")),
            (prompts_outdoor, ("gerade Firste", "Geländer", "Strauch", "kein Vorschlag", "Phantome"),
             ("straight ridges", "railing", "shrub", "not a suggestion", "Phantoms"))):
        for word in de_words:
            assert word in module.PRINCIPLES["de"], word
        for word in en_words:
            assert word in module.PRINCIPLES["en"], word


def test_batch_and_final_prompts_are_per_kind() -> None:
    row = [{"id": "W001", "type": "wall", "fit": {"rms_m": 0.02}}]
    indoor = prompts.review_batch_prompt(row, index=1, total=2, kind="indoor", context={"rooms": [{"id": "R001", "name": "Bad"}]})
    outdoor = prompts.review_batch_prompt(row, index=1, total=2, kind="outdoor")
    assert "Review batch 1/2" in indoor and "Rooms these objects lie in" in indoor and '"Bad"' in indoor
    assert "site objects" in outdoor and "Rooms" not in outdoor and "phantoms" in outdoor
    final_in = prompts.review_final_prompt({"checked": 3}, kind="indoor", context={"room_check": {"storey": {"rooms": 2}},
                                                                                  "doubtful": [{"id": "W9", "reason": "x"}]})
    final_out = prompts.review_final_prompt({"checked": 3}, kind="outdoor", context={"counts": {"fence": 4}})
    assert "Floor and ceiling everywhere" in final_in and "room_check" in final_in and "W9" in final_in
    assert "Room names" in final_in and "example, not a limit" in final_in
    assert "Buildings" in final_out and "merge_curbs" in final_out and "room" not in final_out.lower()
    assert "example, not a limit" in final_out
    assert prompts_review.domain_module("outdoor") is prompts_outdoor and prompts_review.domain_module("indoor") is prompts_indoor
    assert prompts_review.domain_module("anything") is prompts_indoor


def test_review_system_mentions_photo_budget_and_blind_models() -> None:
    text = prompts.review_system_extra("indoor", "en", photos=True, photos_per_batch=12)
    assert "about 12 photos per batch" in text
    blind = prompts.review_system_extra("outdoor", "de", photos=False)
    assert "sieht keine Bilder" in blind


# ------------------------------------------------------------------------------------------------ reason required

def test_review_edit_tools_need_a_reason(tmp_path: Path) -> None:
    ctx = _indoor_ctx(tmp_path)
    ctx.require_reason = True
    refused = dispatch(ctx, ToolCall("1", "set_wall_height", {"target": "W005", "height_m": 1.2}))
    assert refused.error and refused.error_key == REASON_REQUIRED_KEY and not ctx.proposal.summary()
    blank = dispatch(ctx, ToolCall("2", "delete_opening", {"target": "O001", "reason": "   "}))
    assert blank.error and blank.error_key == REASON_REQUIRED_KEY and find_element(ctx.proposal.plan, "O001") is not None
    done = dispatch(ctx, ToolCall("3", "set_wall_height", {"target": "W005", "height_m": 1.2,
                                                           "reason": "points end at 1.2 m, photo shows a low wall"}))
    assert not done.error and ctx.edit_reasons["W005"].startswith("points end at 1.2 m")
    assert find_element(ctx.proposal.plan, "W005")[1].height_m == pytest.approx(1.2)
    assert "reason" not in ctx.proposal.ops[-1].params  # the reason never reaches the stored operation
    read = dispatch(ctx, ToolCall("4", "element_details", {"id": "W005"}))  # read tools need none
    assert not read.error
    assert ctx.stats["calls"] == 4 and ctx.stats["errors"] == 2


def test_chat_edits_still_work_without_a_reason(tmp_path: Path) -> None:
    ctx = _indoor_ctx(tmp_path)
    assert ctx.require_reason is False
    assert not dispatch(ctx, ToolCall("1", "set_wall_height", {"target": "W005", "height_m": 1.2})).error


def test_review_tool_specs_have_reason_and_no_confirmation_notes(tmp_path: Path) -> None:
    from samcloud.assistant.domains.indoor import IndoorDomain

    domain = IndoorDomain(make_project(tmp_path, with_cloud=False), LEVEL_ID)
    domain.protect_visible = False  # these tests edit freely, like the user in the chat
    chat = {spec.name: spec for spec in tool_specs(domain, "full")}
    specs = {spec.name: spec for spec in tool_specs(domain, "full", review=True)}
    assert "reason" not in chat["delete_opening"].parameters["properties"]
    assert "confirmation" in chat["delete_opening"].description
    for name in ("delete_opening", "delete_wall", "move_wall", "add_room", "rename_room", "set_furniture_z"):
        assert "reason" in specs[name].parameters["properties"] and "reason" in specs[name].parameters["required"], name
        assert "confirmation" not in specs[name].description
    assert "reason" not in specs["element_fit"].parameters["properties"]
    lean = {spec.name for spec in tool_specs(domain, "full", review=True, lean=True)}
    assert lean < set(specs) and not lean & REVIEW_LEAN_DROP
    assert {"element_fit", "element_photos", "room_check", "wall_continuation", "move_wall", "set_wall_thickness",
            "delete_opening", "rename_room", "add_room", "set_room_heights", "set_furniture_z"} <= lean


def test_prefixed_tool_names_are_dispatched(tmp_path: Path) -> None:
    ctx = _indoor_ctx(tmp_path)
    result = dispatch(ctx, ToolCall("1", "mcp__samcloud__element_details", {"id": "W001"}))
    assert not result.error and '"W001"' in result.content
    assert dispatch(ctx, ToolCall("2", "mcp__samcloud__no_such_tool", {})).error


def test_agentic_provider_is_told_the_tool_prefix() -> None:
    from samcloud.assistant import agent

    class Agentic:
        name = "claude_code"
        agentic = True

    class Plain:
        name = "openai"

    assert agent.tool_prefix(Agentic()) == "mcp__samcloud__"
    assert agent.tool_prefix(Plain()) == ""
    note = agent._PREFIX_NOTE.format(prefix="mcp__samcloud__")
    assert "mcp__samcloud__element_fit" in note and "does not exist" in note


# ---------------------------------------------------------------------------------------------- room / floor ops

def test_rename_room_stores_german_and_english_names() -> None:
    proposal = _apply(make_plan(), "rename_room", "R001", name_de="Ankleide", name_en="Dressing room")
    room = find_element(proposal.plan, "R001")[1]
    assert room.name == "Ankleide" and room.name_en == "Dressing room"
    assert room_names(room) == {"de": "Ankleide", "en": "Dressing room"}
    known = find_element(_apply(make_plan(), "rename_room", "R001", name="Küche").plan, "R001")[1]
    assert known.name == "Küche" and known.name_en is None and room_names(known) == {"de": "Küche", "en": "Kitchen"}
    with pytest.raises(EditError):
        _apply(make_plan(), "rename_room", "R001", name_en="Kitchen")  # a German name is needed
    # round trip through the plan file format and a replay on a recomputed plan
    from samcloud.bim.plan_model import BuildingPlan

    again = BuildingPlan.from_dict(json.loads(json.dumps(proposal.plan.to_dict())))
    assert find_element(again, "R001")[1].name_en == "Dressing room"
    record = {"ops": [op.to_dict() for op in proposal.ops], "signatures": proposal.signatures}
    assert find_element(reapply_edit(make_plan(), record), "R001")[1].name_en == "Dressing room"
    bulk = _apply(make_plan(), "rename_rooms_bulk", None, names=[{"id": "R001", "name_de": "Bad", "name_en": "Bathroom"}])
    assert find_element(bulk.plan, "R001")[1].name_en == "Bathroom"


def test_room_names_reach_the_dxf_label_in_both_languages() -> None:
    from samcloud.assistant.dxf_patch import apply_dxf_patch
    from samcloud.dxf.text_language import translate_result

    plan = make_plan()
    proposal = _apply(plan, "rename_room", "R001", name_de="Ankleide", name_en="Dressing room")
    patched = apply_dxf_patch(make_result(plan), plan, proposal.plan, proposal.changes)
    labels = [entity for entity in patched.layers["A-ANNO"] if entity.get("_room_name") == "Ankleide"]
    assert len(labels) == 1 and labels[0]["text"].startswith("Ankleide  ")
    assert labels[0]["_room_names"] == {"de": "Ankleide", "en": "Dressing room"}

    def texts(lang: str) -> list[str]:
        return [entity["text"] for entity in translate_result(patched, lang)[0].layers["A-ANNO"] if entity.get("type") == "text"]

    english, german = texts("en"), texts("de")
    assert any(text.startswith("Dressing room  ") and text.endswith("m²") for text in english)
    assert not any(text.startswith("Ankleide") for text in english)
    assert any(text.startswith("Ankleide  ") for text in german)
    # a name the label tables know needs no stored English name
    known = _apply(plan, "rename_room", "R001", name="Küche")
    patched = apply_dxf_patch(make_result(plan), plan, known.plan, known.changes)
    assert any(text.startswith("Kitchen  ") for text in
               [e["text"] for e in translate_result(patched, "en")[0].layers["A-ANNO"] if e.get("type") == "text"])


def test_room_names_reach_the_ifc_space() -> None:
    from samcloud.bim.scene_builder import build_scene

    proposal = _apply(make_plan(), "rename_room", "R001", name_de="Ankleide", name_en="Dressing room")
    built = build_scene(proposal.plan)
    scene = built[0] if isinstance(built, tuple) else built
    spaces = [element for element in scene.elements.values() if type(element).__name__ == "SpaceElement"]
    space = next(item for item in spaces if item.name == "Ankleide")
    assert space.properties["NameEN"].value == "Dressing room"
    # every space carries NameDE / NameEN since round 4 (samcloud.bim.ifc_names, viewer language switch): the other rooms get the
    # table translation of their own name, never the renamed room's English name
    from samcloud.bim.ifc_names import name_in

    others = [item for item in spaces if item.name != "Ankleide"]
    assert others and all(item.properties["NameEN"].value == name_in(item.name, "en") != "Dressing room" for item in others)
    assert space.properties["NameDE"].value == "Ankleide"


def test_set_furniture_z_lifts_a_shelf_off_the_floor() -> None:
    plan = make_plan()
    proposal = _apply(plan, "set_furniture_z", "F001", bottom_m=1.9, top_m=2.05)
    item = find_element(proposal.plan, "F001")[1]
    upm = plan.units_per_metre
    assert (item.z_min - plan.floor_z) / upm == pytest.approx(1.9) and (item.z_max - plan.floor_z) / upm == pytest.approx(2.05)
    assert item.mounting == "wall" and item.floor_contact is False and item.z_source == "assistant"
    change = proposal.changes[-1]
    assert change.before != change.after
    back = _apply(proposal.plan, "set_furniture_z", "F001", bottom_m=0.0)
    assert find_element(back.plan, "F001")[1].floor_contact is True
    for bad in ({}, {"bottom_m": 2.0, "top_m": 1.0}, {"top_m": 9.0}):
        with pytest.raises(EditError):
            _apply(make_plan(), "set_furniture_z", "F001", **bad)


def test_set_room_heights_and_add_room() -> None:
    plan = make_plan()
    upm = plan.units_per_metre
    proposal = _apply(plan, "set_room_heights", "R001", ceiling_m=2.35)
    room = find_element(proposal.plan, "R001")[1]
    assert (room.ceiling_z - plan.floor_z) / upm == pytest.approx(2.35) and room.ceiling_source == "assistant"
    with pytest.raises(EditError):
        _apply(proposal.plan, "set_room_heights", "R001", ceiling_m=2.35)  # nothing to change
    with pytest.raises(EditError):
        _apply(plan, "set_room_heights", "R001", ceiling_m=0.5)  # below the minimum clear height
    with pytest.raises(EditError):
        _apply(plan, "set_room_heights", "R001")
    # a new room next to the plan (no cloud loaded: no evidence check), clipped to nothing and named in two languages
    xs = [p[0] for room in plan.rooms for p in room.polygon["exterior"]]
    ys = [p[1] for room in plan.rooms for p in room.polygon["exterior"]]
    x0, y0 = (max(xs) / upm) + 3.0, min(ys) / upm
    outline = [[x0, y0], [x0 + 2.0, y0], [x0 + 2.0, y0 + 1.5], [x0, y0 + 1.5]]
    added = _apply(plan, "add_room", None, outline=outline, name_de="Abstellraum", name_en="Storage")
    new = added.plan.rooms[-1]
    assert new.name == "Abstellraum" and new.name_en == "Storage" and new.area_m2 == pytest.approx(3.0, abs=0.05)
    assert new.id not in {room.id for room in plan.rooms} and added.changes[-1].change == "added"
    with pytest.raises(EditError):  # overlapping an existing room
        _apply(plan, "add_room", None, outline=[[p[0] / upm, p[1] / upm] for p in plan.rooms[0].polygon["exterior"]],
               name_de="Doppelt", name_en="Twice")
    with pytest.raises(EditError):
        _apply(plan, "add_room", None, outline=outline, name_en="Storage")


def test_add_room_needs_floor_points_when_the_cloud_is_loaded(tmp_path: Path) -> None:
    ctx = _indoor_ctx(tmp_path)
    plan = ctx.proposal.plan
    upm = plan.units_per_metre
    xs = [p[0] for room in plan.rooms for p in room.polygon["exterior"]]
    x0 = max(xs) / upm + 5.0
    result = dispatch(ctx, ToolCall("1", "add_room", {"outline": [[x0, 0.0], [x0 + 2.0, 0.0], [x0 + 2.0, 2.0], [x0, 2.0]],
                                                      "name_de": "Phantom", "name_en": "Phantom"}))
    assert result.error and result.error_key == "assistant.edit.no_evidence"


def test_merge_walls_bridges_a_hidden_span_only_with_max_gap() -> None:
    plan = make_plan()
    split = _apply(plan, "split_wall", "W001", station_m=5.0)
    second = split.changes[1].element_id
    shortened = Proposal(split.plan)
    shortened.apply(EditOp("extend_wall", second, {"start_m": -0.8}))  # a 0.8 m gap, as behind a wardrobe
    with pytest.raises(EditError):
        _apply(shortened.plan, "merge_walls", "W001", other=second)
    merged = _apply(shortened.plan, "merge_walls", "W001", other=second, max_gap_m=1.0)
    assert find_element(merged.plan, second) is None
    original = find_element(plan, "W001")[1]
    wall = find_element(merged.plan, "W001")[1]
    assert np.allclose(np.asarray(wall.centreline), np.asarray(original.centreline), atol=1e-6)


# ------------------------------------------------------------------------------------------------ storey tools

def test_room_check_reports_coverage_contents_and_open_edges(tmp_path: Path) -> None:
    from samcloud.assistant.review_tools_rooms import room_check

    ctx = _indoor_ctx(tmp_path)
    result = room_check(ctx)
    assert result["storey"]["rooms"] == len(ctx.proposal.plan.rooms) and len(result["rooms"]) == result["storey"]["rooms"]
    row = result["rooms"][0]
    for key in ("id", "name", "area_m2", "floor_m", "ceiling_m", "walls", "contents", "doors", "windows"):
        assert key in row, key
    assert 0.0 <= row["floor_coverage"] <= 1.0 and 0.0 <= row["ceiling_coverage"] <= 1.0
    single = room_check(ctx, row["id"])
    assert single["id"] == row["id"] and room_check(ctx, "R999")["found"] is False
    # a wall taken away opens the outline of the rooms it closed
    wall_id = row["walls"][0]
    ctx.proposal.apply(EditOp("delete_wall", wall_id, {}))
    opened = room_check(ctx, row["id"])
    assert opened.get("open_edge_total_m", 0.0) > 0.3 and any("no wall or opening" in text for text in opened["problems"])
    # the tool itself, through the dispatcher
    answer = dispatch(ctx, ToolCall("1", "room_check", {}))
    assert not answer.error and '"storey"' in answer.content


def test_room_check_flags_a_wall_below_the_ceiling_and_a_wrong_ceiling(tmp_path: Path) -> None:
    from samcloud.assistant.review_tools_rooms import room_check

    ctx = _indoor_ctx(tmp_path)
    first = room_check(ctx)["rooms"][0]
    ctx.proposal.apply(EditOp("set_wall_height", first["walls"][0], {"height_m": 1.2}))
    ctx.proposal.apply(EditOp("set_room_heights", first["id"], {"ceiling_m": first["ceiling_m"] - 0.4}), cloud=ctx.get_cloud())
    row = room_check(ctx, first["id"])
    problems = " ".join(row.get("problems", []))
    assert "set_room_heights" in problems or row.get("walls_below_ceiling") is not None
    if "measured_ceiling_m" in row:
        assert abs(row["measured_ceiling_m"] - first["ceiling_m"]) < 0.15


def test_wall_continuation_and_wall_behind(tmp_path: Path) -> None:
    from samcloud.assistant.review_tools_rooms import wall_behind, wall_continuation

    ctx = _indoor_ctx(tmp_path)
    full = wall_continuation(ctx, "W001")
    assert full["id"] == "W001" and {"start", "end"} <= set(full)
    # a wall cut short still has its points beyond the new end: the tool measures how far they go on
    ctx.proposal.apply(EditOp("extend_wall", "W001", {"end_m": -1.0}))
    cut = wall_continuation(ctx, "W001", reach_m=2.0)
    assert cut["end"]["wall_points"] > 50 and cut["end"]["continues_m"] >= 0.6
    assert "extend_wall" in cut["end"].get("hint", "") or "merge_walls" in cut["end"].get("hint", "")
    assert wall_continuation(ctx, "W999")["found"] is False
    behind = wall_behind(ctx, "F001")
    assert behind["id"] == "F001" and len(behind["sides"]) == 4 and all("wall_points" in side for side in behind["sides"])
    assert wall_behind(ctx, "W001")["found"] is False
    for name, args in (("wall_continuation", {"wall_id": "W001"}), ("wall_behind", {"element_id": "F001"})):
        assert not dispatch(ctx, ToolCall("1", name, args)).error


def test_wall_fit_suggests_the_edit_and_uses_the_face_a_side(tmp_path: Path) -> None:
    from samcloud.assistant.review_tools import _wall_fixes, element_fit

    ctx = _indoor_ctx(tmp_path)
    wall = find_element(ctx.proposal.plan, "W001")[1]
    assert _wall_fixes(wall, [0.13, 0.0], 2.5, 2.6, 2.6) == [
        {"tool": "set_wall_thickness", "target": "W001", "thickness_m": pytest.approx(wall.thickness_m + 0.13), "anchor": "face_b"}]
    moved = _wall_fixes(wall, [0.10, -0.10], 2.5, 2.6, 2.6)
    assert moved == [{"tool": "move_wall", "target": "W001", "offset_m": pytest.approx(0.10), "chain": False}]
    assert _wall_fixes(wall, [None, 0.2], 2.5, 2.6, 2.6)[0]["offset_m"] == pytest.approx(-0.2)
    assert _wall_fixes(wall, [0.01, -0.01], 2.5, 2.6, 2.6) == []
    # moving the plan wall 0.10 m towards face_a puts the points 0.10 m towards b: the fit proposes the way back
    ctx.proposal.apply(EditOp("move_wall", "W001", {"offset_m": 0.10, "chain": False}))
    fit = element_fit(ctx, "W001")
    fixes = [fix for fix in fit.get("suggested_fix", []) if fix["tool"] == "move_wall"]
    assert fixes and fixes[0]["offset_m"] == pytest.approx(-0.10, abs=0.03)
    room = element_fit(ctx, ctx.proposal.plan.rooms[0].id)
    assert room["kind"] == "room" and "floor_coverage" in room and isinstance(room["doubtful"], bool)


# ------------------------------------------------------------------------------------------------------- photos

def test_photo_fallback_and_nearest_views(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from samcloud.assistant import photos

    views = [SimpleNamespace(name=f"v{i}.jpg", center=np.asarray([float(i), 0.0, 0.0]), width=100, height=100) for i in range(5)]
    model = photos._Model(SimpleNamespace(depth_path=lambda name: None, image_path=lambda name: None), views,
                          np.asarray([view.center for view in views]))
    monkeypatch.setattr(photos, "_rank_views", lambda *args, **kwargs: [])
    result = photos._photos(model, np.zeros((7, 3)) + [2.2, 0.0, 0.0], max_images=3, max_distance=12.0)
    assert result["images"] == [] and "no camera sees" in result["reason"]
    assert [row["view"] for row in result["nearest_views"]][:2] == ["v2.jpg", "v3.jpg"]
    points = photos.area_points([[0, 0], [4, 0], [4, 3], [0, 3]], 0.0, 2.4, 0.6)
    assert points.shape[1] == 3 and len(points) > 30 and set(np.round(points[:, 2], 2)) == {0.0, 1.2, 2.4}


def test_room_photos_tool_without_dense_model(tmp_path: Path) -> None:
    ctx = _indoor_ctx(tmp_path, images_allowed=True)
    room_id = ctx.proposal.plan.rooms[0].id
    result = dispatch(ctx, ToolCall("1", "element_photos", {"element_id": room_id, "max_images": 6}))
    assert not result.error and "no dense photo model" in result.content and ctx.stats["no_view"] == 1
    box = dispatch(ctx, ToolCall("2", "photos_at", {"box": {"x": [0, 1], "y": [0, 1], "z": [0, 2]}}))
    assert not box.error and "no dense photo model" in box.content
    blind = _indoor_ctx(tmp_path / "blind", images_allowed=False)
    assert "cannot see images" in dispatch(blind, ToolCall("3", "photos_at", {"box": {"x": [0, 1], "y": [0, 1]}})).content


# ------------------------------------------------------------------------------------------------------- budget

class _Window:
    def __init__(self, window: int) -> None:
        self.window = window

    def context_window_for(self, info: Any) -> int:
        return self.window


def test_review_budget_scales_batches_and_photos_with_the_context() -> None:
    from samcloud.assistant.settings import AssistantSettings

    settings = AssistantSettings(review_batch_size=6, review_batch_size_max=10)
    info = ModelInfo(id="m")
    small = review.review_budget(_Window(16384), info, settings)
    middle = review.review_budget(_Window(65536), info, settings)
    large = review.review_budget(_Window(1_000_000), info, settings)
    assert small["batch_size"] == 2 and small["photos_per_batch"] == review.MIN_PHOTOS_PER_BATCH  # small local window
    assert middle["batch_size"] > 6 and middle["photos_per_batch"] > small["photos_per_batch"]
    assert large["batch_size"] == 10 and large["photos_per_batch"] == review.MAX_PHOTOS_PER_BATCH
    assert large["context_tokens"] == 1_000_000

    class Broken:
        def context_window_for(self, info: Any) -> int:
            raise RuntimeError("no window")

    fallback = review.review_budget(Broken(), ModelInfo(id="m", context_length=None), settings)
    assert fallback["batch_size"] == 6 and fallback["photos_per_batch"] >= review.MIN_PHOTOS_PER_BATCH
    assert review.tool_call_limit(1) < review.tool_call_limit(6) < review.tool_call_limit(10) <= review.MAX_TOOL_CALLS
    assert review.tool_call_limit(6) >= 48  # several photos and measurements per object


# ------------------------------------------------------------------------------------------------- outdoor ops

@pytest.fixture(scope="module")
def outdoor() -> Any:
    from assistant_outdoor_synthetic import shared_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain

    domain = OutdoorDomain(shared_project(), "site", mode="outdoor")
    domain.protect_visible = False  # these tests edit freely, like the user in the chat
    return domain, domain.load_base()


def _first(scene: Any, kind: str) -> Any:
    from samcloud.assistant.domains.outdoor_edits import kind_of

    return next(element for element in scene.elements.values() if kind_of(element) == kind)


def test_outdoor_review_ops_are_full_tier_tools_with_reason(outdoor: Any) -> None:
    domain, _base = outdoor
    names = {tool.name for tool in domain.tools("full")}
    assert {"merge_curbs", "merge_fences", "set_fence_base", "convert_tree_to_shrub", "delete_fence", "delete_curb",
            "delete_site_wall", "delete_tree", "delete_manhole", "delete_pavement", "delete_building", "set_building"} <= names
    assert "merge_curbs" not in {tool.name for tool in domain.tools("elements")}
    specs = {spec.name: spec for spec in tool_specs(domain, "full", review=True)}
    assert "reason" in specs["delete_fence"].parameters["required"] and "confirmation" not in specs["delete_fence"].description
    assert "reason" in specs["set_building"].parameters["properties"]


def test_merge_two_pieces_of_one_fence_and_one_curb(outdoor: Any) -> None:
    from samcloud.assistant.domains.outdoor_edits import kind_of, polyline_length

    domain, base = outdoor
    for kind, op in (("fence", "merge_fences"), ("curb", "merge_curbs")):
        element = _first(base, kind)
        axis = np.asarray(element.params.axis, dtype=float)
        direction = (axis[-1, :2] - axis[-2, :2]) / np.linalg.norm(axis[-1, :2] - axis[-2, :2])
        start = axis[-1, :2] + direction * 0.5  # a second piece, 0.5 m beyond the end, 3 m long
        piece = np.asarray([[*start, axis[-1, 2]], [*(start + direction * 3.0), axis[-1, 2]]])
        update: dict[str, Any] = {"axis": [tuple(map(float, row)) for row in piece]}
        if kind == "curb":
            update.update({"foot_z": None if element.params.foot_z is None else [float(element.params.foot_z[-1])] * 2,
                           "gutter_axis": None, "gutter_z_outer": None})
        else:
            update["bottom_z"] = None
        other = element.model_copy(update={"id": f"{element.id}-part", "params": element.params.model_copy(update=update)})
        scene = base.model_copy(update={"elements": {**base.elements, other.id: other}})
        proposal = domain.new_proposal(scene)
        with pytest.raises(EditError):
            proposal.apply(EditOp(op, element.id, {"other": other.id, "max_gap_m": 0.2}))
        proposal = domain.new_proposal(scene)
        proposal.apply(EditOp(op, element.id, {"other": other.id}))
        merged = proposal.plan.elements[element.id]
        assert other.id not in proposal.plan.elements and kind_of(merged) == kind
        assert len(merged.params.axis) == len(axis) + 2
        assert polyline_length(np.asarray(merged.params.axis)[:, :2]) == pytest.approx(
            polyline_length(axis[:, :2]) + 3.5, abs=0.01)
        assert {change.change for change in proposal.changes} >= {"modified", "removed"}
        with pytest.raises(EditError):
            domain.new_proposal(scene).apply(EditOp(op, element.id, {"other": element.id}))


def test_fence_base_on_a_roof_and_railing_flag(outdoor: Any) -> None:
    from samcloud.assistant.domains.outdoor_scene import origin_offset

    domain, base = outdoor
    fence = _first(base, "fence")
    offset_z = float(origin_offset(base)[2])
    ground = float(np.median(np.asarray(fence.params.axis)[:, 2])) - float(fence.params.height)
    proposal = domain.new_proposal(base)
    proposal.apply(EditOp("set_fence_base", fence.id, {"base_z": ground + offset_z + 9.0, "railing": True}))
    changed = proposal.plan.elements[fence.id]
    assert np.allclose(changed.params.bottom_z, ground + 9.0, atol=0.6)
    assert np.allclose(np.asarray(changed.params.axis)[:, 2] - np.asarray(changed.params.bottom_z), fence.params.height)
    assert changed.evidence["railing"] is True and changed.evidence["base_reference"] == "roof"
    assert "Geländer" in changed.name
    with pytest.raises(EditError):
        domain.new_proposal(base).apply(EditOp("set_fence_base", fence.id, {}))
    with pytest.raises(EditError):
        domain.new_proposal(base).apply(EditOp("set_fence_base", fence.id, {"base_z": ground + offset_z + 900.0}))


def test_tree_becomes_a_shrub_and_is_reported_as_a_type_change(outdoor: Any) -> None:
    from samcloud.assistant.domains.outdoor_edits import kind_of

    domain, base = outdoor
    tree = min((e for e in base.elements.values() if kind_of(e) == "tree"), key=lambda e: float(e.params.height))
    low = tree.model_copy(update={"params": tree.params.model_copy(update={"height": 1.6, "crown_diameter": 2.0})})
    scene = base.model_copy(update={"elements": {**base.elements, tree.id: low}})
    proposal = domain.new_proposal(scene)
    proposal.apply(EditOp("convert_tree_to_shrub", tree.id, {}))
    assert tree.id not in proposal.plan.elements
    shrub = next(e for e in proposal.plan.elements.values() if (e.evidence or {}).get("converted_from") == tree.id)
    assert kind_of(shrub) == "shrub" and shrub.params.height == pytest.approx(1.6) and len(shrub.params.outline) >= 8
    actions = review._actions(proposal)
    assert actions[tree.id][0] == "type_changed" and actions[tree.id][1].startswith("shrub (")
    high = tree.model_copy(update={"params": tree.params.model_copy(update={"height": 12.0})})
    with pytest.raises(EditError):
        domain.new_proposal(base.model_copy(update={"elements": {**base.elements, tree.id: high}})).apply(
            EditOp("convert_tree_to_shrub", tree.id, {}))


def test_building_and_tree_fits_suggest_the_height_fix() -> None:
    from assistant_outdoor_synthetic import make_building
    from samcloud.assistant.review_tools_outdoor import BUILDING_CODES, _building_fit

    building = make_building()
    vertices = np.asarray(building.params.vertices, dtype=float)
    x0, y0, z0 = vertices.min(axis=0)
    x1, y1, z1 = vertices.max(axis=0)
    rng = np.random.default_rng(3)
    count = 4000
    roof = np.column_stack([rng.uniform(x0 + 0.3, x1 - 0.3, count), rng.uniform(y0 + 0.3, y1 - 0.3, count),
                            np.full(count, z1 + 2.5) + rng.normal(0.0, 0.02, count)])  # the real roof lies 2.5 m higher

    class Cloud:
        def select(self, region: Any) -> tuple[np.ndarray, np.ndarray]:
            return roof, np.full(len(roof), BUILDING_CODES[0])

    fit = _building_fit(Cloud(), building)
    assert fit["doubtful"] and fit["measured_top_m"] == pytest.approx(z1 - z0 + 2.5, abs=0.15)
    fix = fit["suggested_fix"][0]
    assert fix["tool"] == "set_building" and fix["target"] == building.id
    assert fix["ridge_height"] == pytest.approx(z1 - z0 + 2.5, abs=0.15)


# ------------------------------------------------------------------------------------------- QA salvage / the run

def test_one_bad_edit_no_longer_drops_the_whole_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import agent as agent_module
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.paths import assistant_dir
    from samcloud.assistant.qa import QaResult
    from samcloud.assistant.settings import AssistantSettings
    from test_assistant_agent import FakeProvider, call, say

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    project = make_project(tmp_path, with_cloud=False)
    finding = [{"check": "wall_overlap", "subject": "W001", "detail": None}]

    def fake_qa(plan: Any, *, baseline: Any, work_dir: Path) -> QaResult:
        bad = find_element(plan, "W001")[1].height_m is not None  # the edit of W001 is the one the QA does not accept
        return QaResult(not bad, finding if bad else [], finding if bad else [], None, 0, "x")

    monkeypatch.setattr(agent_module, "run_qa", fake_qa)
    monkeypatch.setattr(IndoorDomain, "protect_visible", False)  # this test is about the QA, not the scan points

    def verdict(*ids: str) -> Any:
        return say("REVIEW " + json.dumps({"elements": [{"id": i, "verdict": "fixed", "reason": ""} for i in ids], "suggestions": []}))

    script = [call("set_wall_thickness", target="W005", thickness_m=0.15, reason="fit_surface measures 0.15 m"),
              call("set_wall_height", target="W001", height_m=1.0, reason="points end at 1.0 m"),
              call("set_wall_height", target="W002", height_m=1.4, reason="points end at 1.4 m, photo shows a low wall"),
              verdict("W005", "W001", "W002"), say("cannot fix it"),  # the answer, then the QA correction round
              verdict(), verdict(), verdict(), verdict()]
    provider = FakeProvider(script)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    settings = AssistantSettings(enabled=True, auto_review=True, provider="openai", model="fake-model",
                                 cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0, review_batch_size=6)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings,
                               creds={"openai_api_key": "sk-test-DUMMY-0000"}, logger=lambda _line: None)
    assert report.status == "ok", report.reason
    assert report.applied_edits >= 2 and report.rejected_edits == 1  # W005 also moves its door and room edges
    by_id = {entry["id"]: entry for entry in report.elements}
    assert by_id["W005"]["action"] == "geometry_fixed" and by_id["W002"]["action"] == "geometry_fixed"
    assert by_id["W001"]["action"] == "checked"
    assert by_id["W002"]["reason"].startswith("points end at 1.4 m")  # the reason given with the edit call
    assert report.tool_calls == 3 and report.tool_errors == 0 and report.batch_size == 6
    edits = json.loads((assistant_dir(project, LEVEL_ID) / "edits.json").read_text(encoding="utf-8"))["edits"]
    assert len(edits) == 1 and [op["op"] for op in edits[0]["ops"]] == ["set_wall_thickness", "set_wall_height"]
    assert all("reason" not in op["params"] for op in edits[0]["ops"])
    # the review system prompt is the indoor context alone (no chat rules, no outdoor context, no element-list message)
    system = provider.requests[0][0].content
    assert "automatic AI review of SAMcloud" in system and "INDOOR MODEL" in system and "OUTDOOR SITE MODEL" not in system
    assert "ask" not in system.split("Core rules")[0].lower() or "never ask" in system.lower()
    assert len(provider.requests[0]) == 2 and "Review batch 1/" in provider.requests[0][1].content
    assert "Work budget of this batch" in provider.requests[0][1].content
    assert "reason" in json.dumps(provider.tool_specs_seen[0]) if hasattr(provider, "tool_specs_seen") else True


def test_an_edit_without_reason_is_refused_in_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.paths import assistant_dir
    from samcloud.assistant.settings import AssistantSettings
    from test_assistant_agent import FakeProvider, call, say

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    project = make_project(tmp_path, with_cloud=False)
    empty = say('REVIEW {"elements": [], "suggestions": []}')
    script = [call("delete_opening", target="O001", reason=""), call("delete_opening", target="O002"), empty,
              empty, empty, empty, empty]
    provider = FakeProvider(script)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    settings = AssistantSettings(enabled=True, auto_review=True, provider="openai", model="fake-model",
                                 cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0, review_batch_size=20)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings,
                               creds={"openai_api_key": "sk-test-DUMMY-0000"}, logger=lambda _line: None)
    assert report.applied_edits == 0 and report.deleted == 0 and report.tool_errors == 2
    assert not (assistant_dir(project, LEVEL_ID) / "edits.json").exists()


def test_outdoor_review_run_uses_the_outdoor_context_and_deletes_a_phantom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from assistant_outdoor_synthetic import copy_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_edits import kind_of
    from samcloud.assistant.settings import AssistantSettings
    from test_assistant_agent import FakeProvider, call, say

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr("samcloud.assistant.visible_guard.check_outdoor", lambda *_a: set())  # the synthetic scan shows this fence (test_ai_visible_guard)
    project = copy_project(tmp_path / "site")
    domain = OutdoorDomain(project, "site", mode="outdoor")
    base = domain.load_base()
    fence = next(e.id for e in base.elements.values() if kind_of(e) == "fence")
    empty = say('REVIEW {"elements": [], "suggestions": []}')

    class Scripted(FakeProvider):
        """Deletes the fence in the batch that holds it (with a reason) and answers every other turn with an empty line."""

        def __init__(self) -> None:
            super().__init__([])
            self.done = False

        def chat(self, messages: Any, tools: Any, **kwargs: Any) -> Any:
            prompt = next(m.content for m in reversed(messages) if m.role == "user")
            if not self.done and f'"{fence}"' in prompt and "Review batch" in prompt:
                self.done = True
                self.script = [call("delete_fence", target=fence, reason="no fence points, photos show bare roof"),
                               say('REVIEW {"elements": [{"id": "%s", "verdict": "deleted", "reason": ""}], "suggestions": []}' % fence)]
            elif not self.script:
                self.script = [empty]
            return super().chat(messages, tools, **kwargs)

    provider = Scripted()
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    settings = AssistantSettings(enabled=True, auto_review=True, provider="openai", model="fake-model",
                                 cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0, review_batch_size=6)
    report = review.run_review(project, "site", kind="outdoor", settings=settings,
                               creds={"openai_api_key": "sk-test-DUMMY-0000"}, logger=lambda _line: None)
    assert report.status == "ok", report.reason
    assert report.deleted == 1 and report.applied_edits >= 1 and report.kind == "outdoor"
    entry = next(item for item in report.elements if item["id"] == fence)
    assert entry["action"] == "deleted" and entry["reason"].startswith("no fence points")
    assert fence not in domain.load_base().elements
    system = provider.requests[0][0].content
    assert "OUTDOOR SITE MODEL" in system and "INDOOR MODEL" not in system and "room_check" not in system
    assert "set_building" in system and "merge_curbs" in system
    finals = [m.content for request in provider.requests for m in request if m.role == "user" and "FINAL OPEN TURN" in m.content]
    assert finals, [request[-1].content[:80] for request in provider.requests]
    final = finals[-1]
    assert "whole site" in final and "Objects on the site" in final


# ------------------------------------------------------------------------------------------------------ openings

def test_add_opening_and_change_its_kind(tmp_path: Path) -> None:
    plan = make_plan()
    upm = plan.units_per_metre
    added = _apply(plan, "add_opening", None, wall="W003", kind="window", position_m=2.0, width_m=1.0)
    opening = added.plan.openings[-1]
    assert opening.kind == "window" and opening.host_wall_id == "W003" and opening.width_m == pytest.approx(1.0)
    assert opening.sill_m == pytest.approx(0.9) and opening.head_m == pytest.approx(2.1) and opening.id not in {o.id for o in plan.openings}
    assert np.allclose(np.asarray(opening.center) / upm, [6.0, 5.0], atol=1e-6)  # W003 runs from (8, 5) to (0, 5)
    assert added.changes[-1].change == "added"
    door = _apply(added.plan, "set_opening_kind", opening.id, kind="door", glazed=True)
    changed = find_element(door.plan, opening.id)[1]
    assert changed.kind == "door" and changed.sill_m == 0.0 and changed.glazed is True
    passage = _apply(door.plan, "set_opening_kind", opening.id, kind="passage")
    assert find_element(passage.plan, opening.id)[1].glazed is False
    window = _apply(plan, "set_opening_kind", "O001", kind="window")
    assert find_element(window.plan, "O001")[1].sill_m == pytest.approx(0.9)
    for bad in ({"wall": "W003", "kind": "gate", "position_m": 2.0, "width_m": 1.0},
                {"wall": "W003", "kind": "door", "position_m": 0.2, "width_m": 1.0},   # reaches beyond the wall's end
                {"wall": "W001", "kind": "door", "center": [2.3, 0.0], "width_m": 0.9},  # overlaps the window O002
                {"wall": "W003", "kind": "door", "width_m": 0.9}):                       # no position
        with pytest.raises(EditError):
            _apply(make_plan(), "add_opening", None, **bad)
    with pytest.raises(EditError):
        _apply(plan, "set_opening_kind", "O001", kind="door")  # already a door
    # the DXF gets the new window drawn and a replay on a recomputed plan adds it again
    from samcloud.assistant.dxf_patch import apply_dxf_patch

    patched = apply_dxf_patch(make_result(plan), plan, added.plan, added.changes)
    centres = [entity.get("_opening_center") for entity in patched.layers.get("A-WIND", []) if entity.get("_opening_center")]
    assert any(np.allclose(np.asarray(centre[:2]), np.asarray(opening.center), atol=1e-6) for centre in centres)
    record = {"ops": [op.to_dict() for op in added.ops], "signatures": added.signatures}
    assert len(reapply_edit(make_plan(), record).openings) == len(plan.openings) + 1
    # with the point cloud loaded, a closed wall refuses a new opening (the synthetic walls are full of wall points)
    ctx = _indoor_ctx(tmp_path)
    refused = dispatch(ctx, ToolCall("1", "add_opening", {"wall": "W003", "kind": "door", "position_m": 2.0, "width_m": 0.9}))
    assert refused.error and refused.error_key == "assistant.edit.no_evidence"


# ------------------------------------------------------------------------------------------- QA: broken outlines

def test_qa_rejects_a_room_outline_that_leaves_the_plan_or_explodes(tmp_path: Path) -> None:
    import copy

    from samcloud.assistant.qa import _scene_outline_findings, room_outline_findings, run_qa
    from samcloud.bim.scene_builder import build_scene

    base = make_plan()
    assert room_outline_findings(base, base) == [] and room_outline_findings(base) == []
    # a near-zero-area spike 487 km out, as a corner of two nearly parallel walls produces: the area stays plausible
    spiked = copy.deepcopy(base)
    ring = spiked.rooms[0].polygon["exterior"]
    ring.insert(1, [487_000.0, ring[0][1] + 0.001])
    found = room_outline_findings(spiked, base)
    assert len(found) == 1 and found[0]["check"] == "room_outline" and found[0]["subject"] == "R001"
    assert "room R001 (Wohnen)" in found[0]["detail"] and "beyond the plan" in found[0]["detail"]
    assert room_outline_findings(spiked)[0]["subject"] == "R001"  # also without a baseline
    # inside the plan box, but the perimeter is more than three times the old one (a folded outline)
    folded = copy.deepcopy(base)
    outline = folded.rooms[1].polygon["exterior"]
    x0, y0 = outline[0]
    zigzag = [[x0 + 0.05 * (index % 2), y0 + 0.1 + 4.0 * (index % 2)] for index in range(1, 14)]
    folded.rooms[1].polygon["exterior"] = [outline[0], *zigzag, *outline[1:]]
    found = room_outline_findings(folded, base)
    assert [item["subject"] for item in found] == ["R002"] and "perimeter grew" in found[0]["detail"]
    assert "room R002 (Schlafen)" in found[0]["detail"]
    # a legitimate edit (a room renamed, a wall moved a little) raises nothing
    moved = _apply(base, "move_wall", "W005", offset_m=0.05, chain=False).plan
    assert room_outline_findings(moved, base) == []
    # the gate itself: the proposal with the spike is not ok and the finding names the room
    result = run_qa(spiked, baseline=base, work_dir=tmp_path / "qa")
    assert result.ok is False
    assert any(item["check"] in ("room_outline", "scene_outline") and "R001" in str(item["detail"]) + str(item["subject"])
               for item in result.new_findings)
    clean = run_qa(moved, baseline=base, work_dir=tmp_path / "qa2")
    assert not [item for item in clean.new_findings if item["check"] in ("room_outline", "scene_outline", "wall_body_outline")]
    # the built scene (what the IFC gets) is checked too: a space outline far larger than the plan
    built = build_scene(base)
    scene = built[0] if isinstance(built, tuple) else built
    assert _scene_outline_findings(base, scene) == []
    space = next(element for element in scene.elements.values() if type(element).__name__ == "SpaceElement")
    points = [tuple(point) for point in space.params.outline]
    space.params.outline = [points[0], (points[0][0] + 300_000.0, points[0][1] + 0.001), *points[1:]]
    broken = _scene_outline_findings(base, scene)
    assert len(broken) == 1 and broken[0]["check"] == "scene_outline" and "space of room" in broken[0]["detail"]
