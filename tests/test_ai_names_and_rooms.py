# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The AI renames / reclassifies objects and splits large rooms: DXF, IFC, viewer names and areas say the same."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from shapely.geometry import Polygon

from assistant_synthetic import make_cloud_points, make_plan, make_result
from samcloud.assistant.dxf_patch import apply_dxf_patch
from samcloud.assistant.edits import EditError, EditOp, Proposal, find_element
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.assistant.review_tools_rooms import room_report
from samcloud.bim.ifc_names import display_name
from samcloud.dxf.plan_sync import build_level_scene, sync_result_with_plan
from samcloud.dxf.text_language import export_plan_localized, translate_result

LAMP = {"id": "C001", "label": "Lampe", "semantic_label": "ceiling lamp", "footprint": [[1, 3], [1.5, 3], [1.5, 3.5], [1, 3.5]],
        "mesh": {"vertices": [[1, 3, 2.5], [1.5, 3, 2.5], [1.5, 3.5, 2.5], [1, 3.5, 2.5], [1, 3, 2.75], [1.5, 3, 2.75], [1.5, 3.5, 2.75], [1, 3.5, 2.75]],
                 "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]}}


def _ifc_names(plan: Any, tag: str, folder: Path) -> tuple[str, str, str]:
    import ifcopenshell
    import ifcopenshell.util.element
    from samcloud.bim.core.ifc import write_ifc

    scene = build_level_scene(plan)
    element = next(e for e in scene.elements.values() if e.tag == tag)
    path = folder / "level.ifc"
    write_ifc(scene, path)
    model = ifcopenshell.open(str(path))
    product = next(p for p in model.by_type("IfcProduct") if getattr(p, "Tag", None) == element.id)
    info = {"name": product.Name, "ifc_class": product.is_a(), "psets": ifcopenshell.util.element.get_psets(product)}
    return display_name(info, "de"), display_name(info, "en"), product.is_a()


@pytest.mark.parametrize("op", [EditOp("rename_element", "F001", {"name_de": "Werkbank", "name_en": "Workbench"}),
                                EditOp("set_furniture_class", "F001", {"kind": "desk", "name_de": "Werkbank", "name_en": "Workbench"})])
@pytest.mark.parametrize("source", ["patch", "sync"])
def test_a_new_name_reaches_dxf_ifc_and_viewer(op: EditOp, source: str, tmp_path: Path) -> None:
    base = make_plan()
    proposal = Proposal(base)
    proposal.apply(op)
    result = (apply_dxf_patch(make_result(base), base, proposal.plan, proposal.changes) if source == "patch"
              else sync_result_with_plan(make_result(base), proposal.plan)[0])
    for language, name, old in (("de", "Werkbank", "Tisch"), ("en", "Workbench", "Table")):
        texts = [str(entity.get("text")) for entity in translate_result(result, language)[0].layers["A-ANNO"]]
        assert any(text.startswith(name) for text in texts) and not any(text.startswith(old) for text in texts)
    assert _ifc_names(proposal.plan, "F001", tmp_path)[:2] == ("Werkbank 01", "Workbench 01")


def test_a_named_sanitary_symbol_gets_a_text_and_an_unnamed_one_does_not() -> None:
    plan = make_plan()
    item = find_element(plan, "F001")[1]
    item.label, item.semantic_label, item.catalogue_kind, item.layer = "Lavabo", "Lavabo", "WASHBASIN", "P-SANI"
    result = make_result(plan)
    x, y = Polygon(item.footprint).centroid.coords[0]
    result.layers["P-SANI"] = [{"type": "insert", "name": "WASHBASIN_600X480", "point": [x, y], "rotation": 0.0}]
    proposal = Proposal(plan)
    proposal.apply(EditOp("rename_element", "F001", {"name_de": "Waschtrog", "name_en": "Laundry sink"}))
    for model, named in ((plan, False), (proposal.plan, True)):
        layers = sync_result_with_plan(result, model)[0].layers
        assert any(e.get("type") == "insert" for e in layers["P-SANI"])
        texts = [str(e.get("text")) for entities in layers.values() for e in entities if e.get("type") == "text"]
        assert any(t.startswith("Waschtrog") for t in texts) == named and not any(t.startswith("Lavabo") for t in texts)


def test_a_ceiling_object_is_renamed_in_both_languages(tmp_path: Path) -> None:
    plan = make_plan()
    plan.ceiling_objects.append(copy.deepcopy(LAMP))
    proposal = Proposal(plan)
    proposal.apply(EditOp("rename_element", "C001", {"name_de": "Projektor", "name_en": "Projector"}))
    assert _ifc_names(proposal.plan, "C001", tmp_path)[:2] == ("Projektor 01", "Projector 01")


@pytest.mark.parametrize("op", [EditOp("rename_element", "F001", {"name_de": "Xylotisch"}),  # one language only
                                EditOp("rename_element", "F001", {"name_de": "Tisch 3", "name_en": "Table 3"}),
                                EditOp("rename_element", "W001", {"name_de": "Werkbank", "name_en": "Workbench"}),  # no object
                                EditOp("set_furniture_class", "F001", {"kind": "desk", "name_en": "Xylodesk"})])
def test_bad_names_are_refused(op: EditOp) -> None:
    proposal = Proposal(make_plan())
    with pytest.raises(EditError):
        proposal.apply(op)
    assert not proposal.ops


def test_a_kind_without_a_name_keeps_the_table_names() -> None:
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("rename_element", "F001", {"name_de": "Werkbank", "name_en": "Workbench"}))
    proposal.apply(EditOp("set_furniture_class", "F001", {"kind": "desk"}))
    item = find_element(proposal.plan, "F001")[1]
    assert (item.label, item.label_en) == ("Schreibtisch", None)


def _split() -> tuple[Any, Proposal]:
    base = make_plan()
    proposal = Proposal(base)
    proposal.apply(EditOp("split_room", "R001", {"line": [[0.0, 2.5], [4.0, 2.5]], "name_de": "Essen", "name_en": "Dining"}))
    proposal.apply(EditOp("rename_room", "R001", {"name_de": "Küche", "name_en": "Kitchen"}))
    return base, proposal


@pytest.mark.parametrize("source", ["patch", "sync"])
def test_a_split_room_agrees_in_plan_stamp_dxf_and_ifc(source: str, tmp_path: Path) -> None:
    from samcloud.bim.core.model import SpaceElement

    base, proposal = _split()
    plan = proposal.plan
    rooms = {room.name: room for room in plan.rooms}
    assert set(rooms) == {"Küche", "Essen", "Schlafen"}
    before = next(room.area_m2 for room in base.rooms if room.id == "R001")
    assert rooms["Küche"].area_m2 + rooms["Essen"].area_m2 == pytest.approx(before, abs=0.01)
    result = (apply_dxf_patch(make_result(base), base, plan, proposal.changes) if source == "patch"
              else sync_result_with_plan(make_result(base), plan)[0])
    path, _missing = export_plan_localized(result, tmp_path, "en")
    import ezdxf

    drawing = ezdxf.readfile(str(path)).modelspace()
    texts = [str(entity.dxf.text) for entity in drawing.query("TEXT")]
    outlines = [entity["points"] for entity in result.layers["A-AREA"] if entity.get("type") == "polyline"]
    spaces = {element.name: element for element in build_level_scene(plan).elements.values() if isinstance(element, SpaceElement)}
    for german, english in (("Küche", "Kitchen"), ("Essen", "Dining")):
        room = rooms[german]
        assert any(text.startswith(f"{english}  {room.area_m2:.2f}") or text.startswith(f"{english}  {room.area_m2:.1f}") for text in texts), texts
        assert any(Polygon(points).area == pytest.approx(room.area_m2, abs=0.05) for points in outlines)
        assert german in spaces
    assert not any(text.startswith(("Living", "Wohnen")) for text in texts)


def test_the_border_of_a_split_room_is_no_missing_wall_but_a_real_gap_is() -> None:
    base, proposal = _split()
    points = make_cloud_points(base)
    cloud = ProjectCloud(points["xyz"], points["cls"], units_per_metre=1.0, floor_z=0.2, ceiling_z=2.8)
    for room in proposal.plan.rooms:
        assert not room_report(cloud, proposal.plan, room).get("open_edges"), room.name
    broken = copy.deepcopy(base)
    broken.walls = [wall for wall in broken.walls if wall.id != "W004"]
    assert room_report(cloud, broken, broken.rooms[0]).get("open_edges")


def test_splitting_does_not_lower_the_score() -> None:
    from samcloud.assistant.quality import compute_scorecard

    base, proposal = _split()
    before, after = (compute_scorecard(None, "level_1", kind="indoor", plan=plan) for plan in (base, proposal.plan))
    scores = [{check.id: check.score for check in card.checks} for card in (before, after)]
    worse = {name for name, score in scores[0].items() if scores[1][name] < score}
    assert worse <= {"indoor.room_name_fits"}, worse  # the synthetic kitchen has no stove
