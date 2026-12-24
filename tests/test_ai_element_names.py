# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Names the AI gives to elements: German + English in the edit, the plan, the DXF, the IFC and the app; never a mix."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ezdxf
import pytest

from assistant_outdoor_synthetic import copy_project, lv95
from assistant_synthetic import LEVEL_ID, make_plan, make_project, make_result
from samcloud.app.components.assistant_panel import change_title
from samcloud.assistant.domains.indoor import IndoorDomain, selection_for
from samcloud.assistant.domains.outdoor import OutdoorDomain
from samcloud.assistant.dxf_patch import apply_dxf_patch
from samcloud.assistant.edits import EditError, EditOp, Proposal, element_name_pair, find_element
from samcloud.assistant.history import History
from samcloud.assistant.learned_tools import DEFINE_TOOL, PLACE_TOOL, LearnedTools, normalise_type, type_hash
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.selection import chip_label
from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.ifc_names import display_name
from samcloud.bim.plan_model import PlanFurniture
from samcloud.dxf.plan_sync import build_level_scene, sync_result_with_plan
from samcloud.dxf.text_language import export_plan_localized, relabel_dxf_file, table_names, translate_result, translate_text

PARTS = [{"type": "box", "size": [0.6, 0.4, 1.07], "at": [0, 0, 0]}]
BOTH = {"name_de": "Kletterwand", "name_en": "Climbing wall"}  # not in the label tables


def _op(**names: Any) -> EditOp:
    return EditOp("add_custom_element", None, {**names, "category": "furniture", "placement": {"x": 3.0, "y": 3.5},
                                               "parts": copy.deepcopy(PARTS)})


def _texts(path: Path) -> list[str]:
    return [str(entity.dxf.text) for entity in ezdxf.readfile(str(path)).modelspace().query("TEXT")]


@pytest.mark.parametrize("names", [
    {}, {"name": "Kletterwand"}, {"name_de": "Kletterwand"}, {"name_en": "Climbing wall"},
    {"name_de": "Kletterwand 2", "name_en": "Climbing wall 2"}, {"name": "Boiler 1"},
    {"name_de": "climbing_wall", "name_en": "climbing_wall"},
    {"name_de": "Kletterwand mit Matten und Seil", "name_en": "Climbing wall"},
])
def test_a_name_without_a_short_german_and_english_form_is_refused(names: dict[str, str]) -> None:
    proposal = Proposal(make_plan())
    with pytest.raises(EditError, match="both languages"):
        proposal.apply(_op(**names))
    assert not proposal.ops


@pytest.mark.parametrize("names", [{"name": "Metallregal"}, {"name_de": "Metallregal"}, {"name": "Metal shelf"},
                                   {"name_en": "metal shelf"}, {"name_de": "Metal shelf", "name_en": "Metal shelf"}])
def test_one_name_is_enough_when_the_label_tables_know_it(names: dict[str, str]) -> None:
    proposal = Proposal(make_plan())
    proposal.apply(_op(**names))
    assert {key: proposal.ops[0].params[key] for key in ("name_de", "name_en")} == {
        "name_de": "Metallregal", "name_en": "Metal shelf"}
    item = proposal.plan.furniture[-1]
    assert (item.label, item.label_en) == ("Metallregal", "Metal shelf")


def test_own_names_beat_the_tables() -> None:
    assert element_name_pair("Kamin", "Open fireplace") == {"de": "Kamin", "en": "Open fireplace"}


def test_tables_know_the_names_of_finished_plans() -> None:
    for german, english in (("Stützpfosten", "Support post"), ("Heizgerät", "Heating unit"), ("Metallregal", "Metal shelf"),
                            ("Veloanhänger", "Bike trailer"), ("Hocker", "Stool"), ("Pouf", "Pouf"), ("Sitzbank", "Bench")):
        assert table_names(german) == table_names(english) == {"de": german, "en": english}
    assert translate_text("Support post h=1.07", "de") == "Stützpfosten h=1.07"
    assert translate_text("Boiler 1 h=1.75", "en") == "Water heater 1 h=1.75"
    assert translate_text("Water heater 1 h=1.75", "de") == "Boiler 1 h=1.75"


@pytest.mark.parametrize("source", ["patch", "sync"])
def test_dxf_shows_the_chosen_language_and_a_finished_file_is_relabelled_both_ways(source: str, tmp_path: Path) -> None:
    base = make_plan()
    proposal = Proposal(base)
    proposal.apply(_op(**BOTH))
    if source == "patch":
        result = apply_dxf_patch(make_result(base), base, proposal.plan, proposal.changes)
    else:
        result = sync_result_with_plan(make_result(base), proposal.plan)[0]
    assert "Climbing wall h=1.07" in [e.get("text") for e in translate_result(result, "en")[0].layers["A-ANNO"]]
    path, missing = export_plan_localized(result, tmp_path, "de")
    german = _texts(path)
    assert "Kletterwand h=1.07" in german and "Kletterwand h=1.07" not in missing
    assert "Climbing wall h=1.07" not in relabel_dxf_file(path, "en")
    assert "Climbing wall h=1.07" in _texts(path) and not any("Kletterwand" in text for text in _texts(path))
    relabel_dxf_file(path, "de")
    assert _texts(path) == german


def test_a_renamed_room_is_relabelled_in_a_finished_dxf(tmp_path: Path) -> None:
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("rename_room", "R001", {"name_de": "Ankleide", "name_en": "Dressing room"}))
    path, _missing = export_plan_localized(sync_result_with_plan(make_result(make_plan()), proposal.plan)[0], tmp_path, "de")
    relabel_dxf_file(path, "en")
    assert any(text.startswith("Dressing room  ") for text in _texts(path))
    relabel_dxf_file(path, "de")
    assert any(text.startswith("Ankleide  ") for text in _texts(path))


def test_ifc_and_viewer_carry_both_names(tmp_path: Path) -> None:
    import ifcopenshell
    import ifcopenshell.util.element

    proposal = Proposal(make_plan())
    proposal.apply(_op(**BOTH))
    scene = build_level_scene(proposal.plan)
    element = next(e for e in scene.elements.values() if e.tag == proposal.plan.furniture[-1].id)
    path = tmp_path / "level.ifc"
    write_ifc(scene, path)
    model = ifcopenshell.open(str(path))  # keep the file open while its entities are read
    product = next(p for p in model.by_type("IfcProduct") if getattr(p, "Tag", None) == element.id)
    psets = ifcopenshell.util.element.get_psets(product)
    info = {"name": product.Name, "ifc_class": product.is_a(), "psets": psets}
    assert display_name(info, "de") == "Kletterwand 01" and display_name(info, "en") == "Climbing wall 01"


def test_names_survive_accept_undo_and_replay_and_the_app_shows_one_language(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)

    def accept(op: EditOp) -> str:
        proposal = domain.new_proposal(domain.load_base())
        proposal.apply(op)
        return History.load(project, LEVEL_ID, domain.history_backend()).accept(proposal, prompt="x", provider="fake", model="m")

    first = accept(_op(name="Metallregal"))
    accept(EditOp("add_custom_element", None, {**_op(**BOTH).params, "placement": {"x": 1.6, "y": 1.4}}))
    History.load(project, LEVEL_ID, domain.history_backend()).undo(first)  # rebuilds: the second edit is replayed
    plan = domain.load_base()
    item = next(f for f in plan.furniture if f.label == "Kletterwand")
    assert item.label_en == "Climbing wall" and not any(f.label == "Metallregal" for f in plan.furniture)
    selection = selection_for(plan, "furniture", item.id)
    assert chip_label(selection, "en").startswith("Climbing wall") and chip_label(selection, "de").startswith("Kletterwand")
    entry = {"kind": "furniture", "element_id": item.id, "after": {"label": item.label, "label_en": item.label_en}}
    monkeypatch.setattr("samcloud.app.components.assistant_panel.current_language", lambda: "en")
    assert "(Climbing wall)" in change_title(entry)
    # another kind takes its name from the tables, never the old English one
    proposal = Proposal(plan)
    proposal.apply(EditOp("set_furniture_class", item.id, {"kind": "chair"}))
    assert find_element(proposal.plan, item.id)[1].label_en is None


def test_old_edits_and_plans_without_a_second_name_stay_as_they_are() -> None:
    proposal = Proposal(make_plan())
    proposal.apply(_op(**BOTH))
    stored = proposal.ops[0].to_dict()
    for key in ("name_de", "name_en"):
        stored["params"].pop(key)
    stored["params"].update(name="Drahtregal 1")
    stored["params"]["_item"].pop("label_en")
    stored["params"]["_item"]["label"] = "Drahtregal 1"
    old = Proposal(make_plan())
    old.apply(stored, replay=True)
    item = old.plan.furniture[-1]
    assert item.label == "Drahtregal 1" and item.label_en is None
    assert "label_en" not in item.to_dict() and PlanFurniture.from_dict(item.to_dict()) == item
    result = sync_result_with_plan(make_result(make_plan()), old.plan)[0]
    assert "Drahtregal 1 h=1.07" in [e.get("text") for e in translate_result(result, "en")[0].layers["A-ANNO"]]


def _learned(tmp_path: Path) -> LearnedTools:
    settings = SimpleNamespace(review_learned_dir=str(tmp_path / "library"))
    return LearnedTools(tmp_path, LEVEL_ID, "indoor", settings, project_hash="p", model="m")


def test_learned_object_types_carry_both_names(tmp_path: Path) -> None:
    tools = _learned(tmp_path)
    recipe = {"name": "climbing_wall", "category": "furniture", "recipe": copy.deepcopy(PARTS)}
    refused = tools.handler(None, ToolCall("1", DEFINE_TOOL, recipe))
    assert refused.error and "name" in json.loads(refused.content)["error"]
    assert not tools.handler(None, ToolCall("2", DEFINE_TOOL, {**recipe, **BOTH})).error
    call = {"type": "climbing_wall", "placement": {"x": 3.0, "y": 3.5}}
    params, _why = tools.op_params(call)
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_custom_element", None, params))
    assert (proposal.plan.furniture[-1].label, proposal.plan.furniture[-1].label_en) == ("Kletterwand", "Climbing wall")
    # a type stored before (no names): valid with the same hash; the placement names it, or its id when the tables know it
    old = normalise_type(recipe, domain="indoor")
    assert "name_de" not in old and type_hash(old) == type_hash(tools.uses["climbing_wall"].definition)
    tools.uses["climbing_wall"].definition = old
    with pytest.raises(EditError, match="both languages"):
        Proposal(make_plan()).apply(EditOp("add_custom_element", None, tools.op_params(call)[0]))
    Proposal(make_plan()).apply(EditOp("add_custom_element", None, tools.op_params({**call, **BOTH})[0]))
    tools.uses["metal_shelf"] = copy.copy(tools.uses["climbing_wall"])
    tools.uses["metal_shelf"].definition = {**old, "name": "metal_shelf"}
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_custom_element", None, tools.op_params({**call, "type": "metal_shelf"})[0]))
    assert proposal.plan.furniture[-1].label == "Metallregal"
    assert PLACE_TOOL in [spec["name"] for spec in tools.tool_specs()]


@pytest.mark.parametrize("names", [{"name": "climbing WALL"}, {"name": "Kletterwand"}, {"name_de": "kletterwand"},
                                   {"name_en": "Climbing wall"}, {"name": "Kletterwand", "name_en": "climbing wall"}])
def test_placing_a_type_with_one_of_its_own_names_uses_its_pair(tmp_path: Path, names: dict[str, str]) -> None:
    tools = _learned(tmp_path)
    tools.define({"name": "climbing_wall", "category": "furniture", "recipe": copy.deepcopy(PARTS), **BOTH})
    call = {"type": "climbing_wall", "placement": {"x": 3.0, "y": 3.5}}
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_custom_element", None, tools.op_params({**call, **names})[0]))
    assert (proposal.plan.furniture[-1].label, proposal.plan.furniture[-1].label_en) == ("Kletterwand", "Climbing wall")
    with pytest.raises(EditError, match="both languages"):  # another single name still needs its second language
        Proposal(make_plan()).apply(EditOp("add_custom_element", None, tools.op_params({**call, "name": "Turnwand"})[0]))


@pytest.mark.parametrize("german", ["Cheminée", "Chemine\u0301e"])  # one letter / letter + combining accent
def test_accented_letters_stay_in_the_plan_the_type_the_dxf_and_the_ifc_name(german: str, tmp_path: Path) -> None:
    from samcloud.assistant.edits_custom import custom_spec

    names = {"name_de": german, "name_en": "Café fireplace"}
    tools = _learned(tmp_path)
    tools.define({"name": "fire", "category": "furniture", "recipe": copy.deepcopy(PARTS), **names})
    params = tools.op_params({"type": "fire", "placement": {"x": 3.0, "y": 3.5}})[0]
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_custom_element", None, params))
    item = proposal.plan.furniture[-1]
    assert (item.label, item.label_en) == ("Cheminée", "Café fireplace")
    element = next(e for e in build_level_scene(proposal.plan).elements.values() if e.tag == item.id)
    assert element.properties["NameDE"].value == "Cheminée 01" and element.properties["NameEN"].value == "Café fireplace 01"
    path, _missing = export_plan_localized(sync_result_with_plan(make_result(make_plan()), proposal.plan)[0], tmp_path, "de")
    assert "Cheminée h=1.07" in _texts(path)
    outdoor = custom_spec(proposal.ops[0].params, domain="outdoor")
    assert (outdoor["name"], outdoor["name_en"]) == ("Cheminée", "Café fireplace")
    # a stored edit replays with the label it was accepted with
    stored = proposal.ops[0].to_dict()
    stored["params"]["_item"]["label"] = "Chemine"
    old = Proposal(make_plan())
    old.apply(stored, replay=True)
    assert old.plan.furniture[-1].label == "Chemine"


def test_outdoor_elements_carry_both_names_in_scene_dxf_and_ifc_properties(tmp_path: Path) -> None:
    from samcloud.assistant.domains.outdoor_edits import _work_copy
    from samcloud.assistant.domains.outdoor_qa import frame_of
    from samcloud.outdoor_model.custom import to_dxf_entities

    domain = OutdoorDomain(copy_project(tmp_path), "site", mode="outdoor")
    e, n = lv95(15.2, 12.4)
    params = {"category": "site", "placement": {"e": e, "n": n}, "parts": copy.deepcopy(PARTS)}
    with pytest.raises(EditError, match="both languages"):
        domain.new_proposal(domain.load_base()).apply(EditOp("add_custom_element", None, {**params, "name": "Kletterwand"}))
    proposal = domain.new_proposal(domain.load_base())
    change = proposal.apply(EditOp("add_custom_element", None, {**params, **BOTH}))[0]
    replayed = domain.new_proposal(domain.load_base())
    replayed.apply(proposal.ops[0].to_dict(), replay=True)
    element = _work_copy(replayed.scene).elements[change.element_id]
    assert element.properties["NameDE"].value == "Kletterwand" and element.properties["NameEN"].value == "Climbing wall"
    texts = [t for rows in to_dxf_entities([element], frame_of(replayed.scene)).values() for t in rows if t["type"] == "text"]
    assert texts[0]["text"] == "Kletterwand" and texts[0]["_names"] == {"de": "Kletterwand", "en": "Climbing wall"}
