# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor DXF drawn from the plan model (DXF = IFC from one source), element ids as XDATA, bilingual IFC names, share DXF blocks."""

from __future__ import annotations

import dataclasses

import ezdxf
import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from assistant_synthetic import FLOOR_Z, make_plan, make_result
from samcloud.bim.ifc_names import add_bilingual_names, display_name, name_in
from samcloud.dxf import plan_sync
from samcloud.dxf.plan_sync import build_level_scene, dxf_ifc_differences, sync_result_with_plan

MODELLED = ("A-WALL", "A-WALL-PATT", "A-DOOR", "A-WIND", "A-AREA", "A-FURN")


def _monitor(plan):
    """A mesh display (a flat screen 0.6 m wide, 2 cm deep) standing on the table of the synthetic plan."""
    x0, y0, z0, z1 = 1.0, 3.0, FLOOR_Z + 0.75, FLOOR_Z + 1.15
    vertices = [[x0 + dx, y0 + dy, z] for z in (z0, z1) for dx, dy in ((0, 0), (0.6, 0), (0.6, 0.02), (0, 0.02))]
    faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    template = plan.furniture[0]
    item = dataclasses.replace(template, id="F009", instance_id=None, label="Monitor", semantic_label="monitor", layer="A-FURN",
                               footprint=[[x0, y0], [x0 + 0.6, y0], [x0 + 0.6, y0 + 0.02], [x0, y0 + 0.02]], z_min=z0, z_max=z1,
                               z_source="points", shape_source="mesh", mesh={"vertices": vertices, "faces": faces}, facing_deg=270.0,
                               mounting="resting")
    return dataclasses.replace(plan, furniture=[*plan.furniture, item])


@pytest.fixture()
def synced():
    plan = _monitor(make_plan())
    scene = build_level_scene(plan)
    result = make_result(plan)
    out, report = sync_result_with_plan(result, plan, scene)
    return plan, scene, result, out, report


def test_every_modelled_entity_carries_its_ifc_element(synced) -> None:
    plan, scene, _result, out, report = synced
    tags = {str(e.tag) for e in scene.elements.values() if getattr(e, "tag", "")}
    for layer in MODELLED:
        for entity in out.layers.get(layer, []):
            assert entity.get("_element_id") in tags, (layer, entity)
            assert entity.get("_ifc_class") and entity.get("_ifc_guid")
    assert report["counts"]["ifc_walls"] == report["counts"]["dxf_wall_elements"]
    assert {e["_element_id"] for e in out.layers["A-AREA"]} == {r.id for r in plan.rooms}


def test_dxf_matches_ifc_after_sync_but_not_before(synced) -> None:
    plan, scene, result, out, _report = synced
    before = dxf_ifc_differences(result, scene, plan.units_per_metre)
    after = dxf_ifc_differences(out, scene, plan.units_per_metre)
    assert before["missing_in_dxf"]
    assert after["missing_in_dxf"] == [] and after["missing_in_ifc"] == [] and after["geometry"] == [] and after["height"] == []
    assert after["checked"] >= len(plan.rooms) + len(plan.furniture)


def test_furniture_label_height_is_the_ifc_body_top(synced) -> None:
    _plan, scene, _result, out, _report = synced
    elevation = next(iter(scene.storeys.values())).elevation
    tops = {str(e.tag): float(e.params.z_top) - elevation for e in scene.elements.values() if e.ifc_class and str(e.tag).startswith("F")}
    labels = {e["_element_id"]: e["text"] for e in out.layers["A-ANNO"] if e.get("_furn_label")}
    assert labels["F001"] == f"Tisch h={tops['F001']:.2f}"
    assert labels["F009"] == f"Monitor h={tops['F009']:.2f}"


def test_mesh_display_is_a_rectangle_with_symbol_and_label(synced) -> None:
    _plan, _scene, _result, out, report = synced
    own = [e for e in out.layers["A-FURN"] if e.get("_element_id") == "F009"]
    outline = next(e for e in own if e.get("closed"))
    shape = Polygon(outline["points"])
    assert len(outline["points"]) == 4 and shape.minimum_rotated_rectangle.area == pytest.approx(shape.area, rel=1e-6)
    assert min(Polygon(outline["points"]).bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1]) >= plan_sync.MESH_MIN_DEPTH_M - 1e-9
    assert any(e.get("_display_screen") for e in own)
    assert report["furniture"]["F009"]["mesh"] is True


def test_deleted_item_leaves_no_trace_in_the_dxf() -> None:
    plan = make_plan()
    result = make_result(plan)  # drawn with the table
    without = dataclasses.replace(plan, furniture=[])
    out, _report = sync_result_with_plan(result, without)
    table = Polygon(plan.furniture[0].footprint)
    for layer in ("A-FURN", "A-FURN-DETL", "A-ANNO"):
        for entity in out.layers.get(layer, []):
            if entity.get("type") == "text":
                assert "_room_name" in entity or not table.buffer(0.01).covers(Point(entity["point"][:2])), entity
            elif entity.get("points"):
                assert not table.buffer(0.01).covers(Polygon(entity["points"]) if entity.get("closed") else Point(entity["points"][0])), entity


def test_wall_lines_have_no_seams_between_bodies(synced) -> None:
    _plan, _scene, _result, out, _report = synced
    mass = unary_union([Polygon(e["points"], e.get("holes") or []) for e in out.layers["A-WALL-PATT"]])
    inner = mass.buffer(-0.01)
    for entity in out.layers["A-WALL"]:
        for x, y in entity["points"]:
            assert not inner.contains(Point(x, y)), entity["_element_id"]


def test_writer_puts_element_ids_into_xdata(synced, tmp_path) -> None:
    from samcloud.dxf.writer import export_plan

    _plan, _scene, _result, out, _report = synced
    path = export_plan(out, tmp_path)
    tagged = {}
    for entity in ezdxf.readfile(path).modelspace():
        if entity.has_xdata("SAMCLOUD"):
            values = [value for _code, value in entity.get_xdata("SAMCLOUD")]
            tagged.setdefault(values[0], set()).add(values[1])
    assert "F009" in tagged and "R001" in tagged and "O001" in tagged
    assert any(key.startswith("W") for key in tagged)


def test_translation_keeps_the_element_ids(synced) -> None:
    from samcloud.dxf.text_language import translate_result

    _plan, _scene, _result, out, _report = synced
    english, _missing = translate_result(out, "en")
    texts = {e["_element_id"]: e["text"] for e in english.layers["A-ANNO"] if e.get("_furn_label")}
    assert texts["F001"].startswith("Table h=")


def test_disabled_sync_returns_the_cached_drawing(monkeypatch, tmp_path) -> None:
    result = make_result(make_plan())
    monkeypatch.setattr(plan_sync, "sync_enabled", lambda: False)
    assert plan_sync.plan_synced_result(result, tmp_path) == (result, None)
    monkeypatch.setattr(plan_sync, "sync_enabled", lambda: True)
    assert plan_sync.plan_synced_result(result, tmp_path) == (result, None)  # no plan_model.json beside it


@pytest.mark.parametrize(("name", "kind", "de", "en"), [
    ("Regal 01", "", "Regal 01", "Shelf 01"),
    ("Window O001", "", "Fenster O001", "Window O001"),
    ("Door opening O003", "", "Türöffnung O003", "Door opening O003"),
    ("Floor slab 1", "", "Bodenplatte 1", "Floor slab 1"),
    ("W032", "wall", "Wand W032", "Wall W032"),
    ("upper_cabinet 01", "", "Oberschrank 01", "Wall cabinet 01"),
])
def test_ifc_names_in_both_languages(name, kind, de, en) -> None:
    assert name_in(name, "de", kind=kind) == de
    assert name_in(name, "en", kind=kind) == en


def test_every_scene_element_has_german_and_english_names() -> None:
    plan = make_plan()
    scene = build_level_scene(plan)
    named = [e for e in scene.elements.values() if e.name]
    assert named and all("NameDE" in e.properties and "NameEN" in e.properties for e in named)
    space = next(e for e in named if e.ifc_class == "IfcSpace" and e.name == "Wohnen")
    assert space.properties["NameEN"].value == "Living"
    add_bilingual_names(scene, plan)  # idempotent
    info = {"name": "Ceiling Bad", "ifc_class": "IfcCovering", "psets": {}}
    assert display_name(info, "en") == "Ceiling Bathroom" and display_name(info, "de") == "Decke Bad"
    assert display_name({"name": "x", "psets": {"Raumlot_User": {"NameEN": "Desk 01", "NameDE": "Schreibtisch 01"}}}, "en") == "Desk 01"


def test_share_dxf_blocks_inherit_the_insert_layer_and_hide_invisible_attributes(tmp_path) -> None:
    from samcloud.share.project import dxf_to_json

    document = ezdxf.new("R2018")
    document.layers.add("A-DOOR", color=1)
    block = document.blocks.new("DOOR_T044")
    block.add_line((0, 0), (1, 0), dxfattribs={"layer": "0"})
    block.add_arc((0, 0), 1, 0, 90, dxfattribs={"layer": "0"})
    block.add_attdef("LABEL", (0, -0.2), dxfattribs={"layer": "0", "height": 0.1})
    block.add_attdef("H", (0, -0.4), dxfattribs={"layer": "0", "height": 0.1, "flags": 1})
    reference = document.modelspace().add_blockref("DOOR_T044", (2, 2), dxfattribs={"layer": "A-DOOR"})
    reference.add_auto_attribs({"LABEL": "Tür 0.90 m", "H": "2.05"})
    path = tmp_path / "door.dxf"
    document.saveas(path)
    layers = {layer["name"]: layer for layer in dxf_to_json(path)["layers"]}
    assert "0" not in layers
    assert len(layers["A-DOOR"]["polylines"]) == 2
    assert [text["s"] for text in layers["A-DOOR"]["texts"]] == ["Tür 0.90 m"]


def _detail_rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _with_detail_line(plan, points: list[list[float]]):
    result = make_result(plan)
    result.layers["A-FURN-DETL"] = [{"type": "polyline", "points": points, "closed": False, "color": 8}]
    return result


def _furniture_with_footprint(plan, x1: float):
    item = dataclasses.replace(plan.furniture[0], footprint=_detail_rect(1.0, 1.0, x1, 1.8))
    return dataclasses.replace(plan, furniture=[item])


def test_changed_footprint_extends_detail_line_to_the_new_edge() -> None:
    plan = make_plan()
    result = _with_detail_line(plan, [[1.2, 1.4], [2.2, 1.4]])  # ends on the old max-x of F001
    extended = _furniture_with_footprint(plan, 2.36)  # +0.16 m in +x
    out, _report = sync_result_with_plan(result, extended, build_level_scene(extended))
    detail = next(e for e in out.layers["A-FURN-DETL"] if e.get("_element_id") == "F001")
    assert detail["type"] == "polyline" and detail["closed"] is False and detail["color"] == 8
    assert detail["points"][0] == pytest.approx([1.2, 1.4])  # the inner end is preserved
    assert detail["points"][-1][0] == pytest.approx(2.36, abs=0.01)  # reaches the new edge
    assert detail["points"][-1][1] == pytest.approx(1.4)


def test_unchanged_footprint_keeps_detail_lines_byte_identical() -> None:
    plan = make_plan()
    before = {"type": "polyline", "points": [[1.2, 1.4], [2.2, 1.4]], "closed": False, "color": 8}
    result = _with_detail_line(plan, before["points"])
    out, _report = sync_result_with_plan(result, plan, build_level_scene(plan))
    detail = next(e for e in out.layers["A-FURN-DETL"] if e.get("_element_id") == "F001")
    assert {k: v for k, v in detail.items() if k not in plan_sync.ELEMENT_KEYS} == before


def test_shrunk_footprint_clips_the_detail_line() -> None:
    plan = make_plan()
    result = _with_detail_line(plan, [[1.2, 1.4], [2.2, 1.4]])
    shrunk = _furniture_with_footprint(plan, 2.18)  # 2 cm smaller: still owned, then clipped
    out, _report = sync_result_with_plan(result, shrunk, build_level_scene(shrunk))
    detail = next(e for e in out.layers["A-FURN-DETL"] if e.get("_element_id") == "F001")
    assert detail["points"][0] == pytest.approx([1.2, 1.4])
    assert detail["points"][-1][0] <= 2.18 + 0.001  # 0.1 mm clip pad



def test_detail_line_on_the_footprint_edge_extends_along_it() -> None:
    plan = make_plan()
    result = _with_detail_line(plan, [[1.0, 1.8], [2.2, 1.8]])  # exactly on the old top edge
    extended = _furniture_with_footprint(plan, 2.36)
    out, _report = sync_result_with_plan(result, extended, build_level_scene(extended))
    detail = next(e for e in out.layers["A-FURN-DETL"] if e.get("_element_id") == "F001")
    assert detail["points"][0] == pytest.approx([1.0, 1.8])  # corner end is preserved
    assert detail["points"][-1][0] == pytest.approx(2.36, abs=0.01)  # boundary-coincident line survives
    assert detail["points"][-1][1] == pytest.approx(1.8)


def test_deleted_item_detail_line_is_dropped() -> None:
    plan = make_plan()
    result = _with_detail_line(plan, [[1.2, 1.4], [2.2, 1.4]])
    without = dataclasses.replace(plan, furniture=[])
    out, _report = sync_result_with_plan(result, without, build_level_scene(without))
    assert not [e for e in out.layers.get("A-FURN-DETL", []) if e.get("_element_id") == "F001"]
