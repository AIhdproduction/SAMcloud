# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Survey-plan labels of the outdoor DXF (samcloud.outdoor_model.labels): every object type, de/en, no overlaps, IFC."""
from __future__ import annotations

import itertools

import ezdxf
import ifcopenshell
import ifcopenshell.util.element as element_util
import pytest

from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.model import (
    BuildingElement, BuildingParams, CurbElement, CurbParams, FenceElement, FenceParams, ParamOrigin, PavementElement,
    PavementParams, Scene, SiteWallElement, SiteWallParams,
)
from samcloud.drone.contracts import LocalFrame
from samcloud.dxf.text_language import translate_result
from samcloud.dxf.writer import build_dxf_document, ensure_outdoor_layers, outdoor_symbol_insert
from samcloud.outdoor_model import labels as lb
from samcloud.outdoor_model.scene import assemble_dxf

OFFSET = (2_600_000.0, 1_200_000.0, 430.0)
FRAME = LocalFrame(origin_lv95=OFFSET)


def _rect(x0, y0, x1, y1, z=1.0):
    return ([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2), (0, 2, 3)])


def _box_building(x0=30.0, y0=0.0):
    """Closed 10 x 6 m house, eaves 3 m, ridge 4.5 m (gable)."""
    v = [(0, 0, 0.0), (10, 0, 0.0), (10, 6, 0.0), (0, 6, 0.0), (0, 0, 3.0), (10, 0, 3.0), (10, 6, 3.0), (0, 6, 3.0), (0, 3, 4.5), (10, 3, 4.5)]
    v = [(x + x0, y + y0, z) for x, y, z in v]
    t = [(0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
         (4, 5, 9), (4, 9, 8), (7, 8, 9), (7, 9, 6), (4, 8, 7), (5, 6, 9)]
    roles = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1]
    return v, t, roles


def _elements():
    tv, tt = _rect(0, 0, 20, 6, 1.0)
    road = PavementElement(id="pavement-road-0", params=PavementParams(vertices=tv, triangles=tt, kind="road", thickness=0.1))
    sv, st = _rect(0, 6.5, 20, 9.0, 1.12)
    walk = PavementElement(id="pavement-sidewalk-1", params=PavementParams(vertices=sv, triangles=st, kind="sidewalk", thickness=0.1))
    wall = SiteWallElement(id="site-wall-0", name="Mauer", params=SiteWallParams(axis=[(0, 14), (8, 14)], thickness=0.3, base_z=1.0, top_z=2.5))
    fence = FenceElement(id="fence-0", name="Zaun", params=FenceParams(axis=[(0, 18, 2.2), (5, 18, 2.4), (10, 18, 2.2)], height=1.0,
                                                                       bottom_z=[1.2, 1.3, 1.2]))
    curb = CurbElement(id="curb-0", params=CurbParams(axis=[(0, 6.25, 1.12), (10, 6.25, 1.12), (20, 6.25, 1.13)], foot_z=[1.0, 1.0, 1.01],
                                                      road_side=-1), param_origin={"foot_z": ParamOrigin.MEASURED},
                       evidence={"flush": False, "flush_stations": 0})
    flush = CurbElement(id="curb-1", params=CurbParams(axis=[(0, 30, 1.0), (10, 30, 1.0)], foot_z=[1.0, 1.0], road_side=1),
                        param_origin={"foot_z": ParamOrigin.MEASURED}, evidence={"flush": True})
    v, t, roles = _box_building()
    house = BuildingElement(id="building-7", name="Building 7", params=BuildingParams(vertices=v, triangles=t, face_roles=roles))
    return [road, walk, wall, fence, curb, flush, house]


def _texts(entities):
    return {layer: [e["text"] for e in items] for layer, items in entities.items()}


def test_every_object_type_gets_its_label_with_the_ifc_values():
    report = {}
    entities = lb.label_entities(_elements(), FRAME, config={}, report=report)
    texts = _texts(entities)
    assert texts["S-BLDG-TEXT"] == ["Gebäude 7", "First 434.50  Traufe 433.00"]
    assert texts["S-PAVE-TEXT"] == ["Strasse", "Trottoir"]
    assert texts["S-WALL-TEXT"] == ["Mauer h=1.50"]
    assert texts["S-FENC-TEXT"] == ["Zaun h=1.03"]
    assert texts["S-CURB-TEXT"] == ["Randstein h=0.12"]    # the flush curb gets no reveal label
    assert report["placed"] == {"building": 1, "site_wall": 1, "fence": 1, "curb": 1, "pavement": 2}
    # all entities are LV95 MIDDLE_CENTER texts, readable (not upside down)
    for e in (x for items in entities.values() for x in items):
        assert e["type"] == "text" and e["point"][0] > 2_599_000 and -90.0 < e["rotation"] <= 90.0 and e["height"] >= 0.2


def test_labels_do_not_overlap_and_keep_symbols_free():
    manhole = outdoor_symbol_insert("manhole", (2_600_005.0, 1_200_014.5, 431.0), {"Z_DECKEL": 431.0, "TYP": "Schacht"}, crown_radius=0.3)
    entities = lb.label_entities(_elements(), FRAME, config={}, entities={"civil": {"S-MANH": [manhole]}})
    boxes = []
    for e in (x for items in entities.values() for x in items):
        boxes.append(lb.text_box((e["point"][0] - OFFSET[0], e["point"][1] - OFFSET[1]), e["text"], e["height"], e["rotation"]))
    for a, b in itertools.combinations(boxes, 2):
        assert not a.intersects(b)
    obstacles = lb._obstacles_from_entities({"civil": {"S-MANH": [manhole]}}, FRAME)
    assert all(not box.intersects(obstacle) for box in boxes for obstacle in obstacles)
    # the line labels lie beside their line, turned along it
    wall = next(e for e in entities["S-WALL-TEXT"])
    assert abs(wall["rotation"]) < 1e-6 and abs(wall["point"][1] - OFFSET[1] - 14.0) > 0.2


def test_curb_label_on_the_side_away_from_the_road():
    entities = lb.label_entities(_elements(), FRAME, config={})
    curb = entities["S-CURB-TEXT"][0]
    # road_side -1: the road lies right of the axis direction (+x), i.e. at smaller y -> label above the curb
    assert curb["point"][1] - OFFSET[1] > 6.25


def test_labels_translate_to_english_and_switch_off():
    entities = lb.label_entities(_elements(), FRAME, config={})
    result = assemble_dxf({"labels": entities}, FRAME)
    english, missing = translate_result(result, "en")
    texts = {e["text"] for items in english.layers.values() for e in items}
    assert {"Building 7", "Ridge 434.50  Eaves 433.00", "Road", "Sidewalk", "Wall h=1.50", "Fence h=1.03", "Curb h=0.12"} <= texts
    assert missing == []
    assert lb.label_entities(_elements(), FRAME, config={"dxf": {"labels": {"enabled": False}}}) == {}
    assert lb.label_settings({"dxf": {"labels": False}})["enabled"] is False


def test_readable_angle():
    assert lb.readable_angle(180.0) == 0.0 and lb.readable_angle(-120.0) == pytest.approx(60.0)
    assert lb.readable_angle(90.0) == 90.0 and lb.readable_angle(-90.0) == 90.0


def test_flat_roof_and_dxf_layers(tmp_path):
    v = [(0, 0, 0.0), (8, 0, 0.0), (8, 5, 0.0), (0, 5, 0.0), (0, 0, 3.0), (8, 0, 3.0), (8, 5, 3.05), (0, 5, 3.0)]
    t = [(0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (4, 5, 6), (4, 6, 7)]
    roles = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2]
    flat = BuildingElement(id="building-2", name="Building 2", params=BuildingParams(vertices=v, triangles=t, face_roles=roles))
    entities = lb.label_entities([flat], FRAME, config={})
    assert _texts(entities)["S-BLDG-TEXT"] == ["Gebäude 2", "Dach 433.05"]
    doc = build_dxf_document(assemble_dxf({"labels": lb.label_entities(_elements(), FRAME, config={})}, FRAME))
    ensure_outdoor_layers(doc)
    path = tmp_path / "labels.dxf"
    doc.saveas(path)
    msp = ezdxf.readfile(path).modelspace()
    layers = {e.dxf.layer for e in msp.query("TEXT")}
    assert {"S-BLDG-TEXT", "S-PAVE-TEXT", "S-WALL-TEXT", "S-FENC-TEXT", "S-CURB-TEXT"} <= layers
    assert not list(msp.query('TEXT[layer=="S-PAVE"]'))   # area layers keep closed outlines only


def test_ifc_gets_the_same_label_text(tmp_path):
    scene = Scene()
    scene.settings.origin_offset = OFFSET
    for element in _elements():
        scene.add(element)
    lb.label_entities(list(scene.elements.values()), FRAME, config={}, scene_elements=scene.elements)
    path = tmp_path / "o.ifc"
    write_ifc(scene, path)
    ifc = ifcopenshell.open(str(path))
    found = {}
    for product in ifc.by_type("IfcProduct"):
        for props in element_util.get_psets(product).values():
            if "Beschriftung" in props:
                found[product.is_a()] = props["Beschriftung"]
    assert "Zaun h=1.03" in found.values() and "Mauer h=1.50" in found.values()
    assert any(str(v).startswith("Gebäude 7; First 434.50") for v in found.values())


def test_short_fence_pieces_are_labelled_and_a_run_shares_one_label():
    """A 1.3 m fence piece still gets its label (shrunk, overhanging a little); the next piece of the same run with the same
    height right beside it shares that label instead of crowding the plan; a 0.6 m stub gets the short label (every
    element labelled)."""
    def fence(fid, x0, x1, y=18.0):
        return FenceElement(id=fid, name="Zaun", params=FenceParams(axis=[(x0, y, 2.2), (x1, y, 2.2)], height=1.0, bottom_z=[1.2, 1.2]))

    short, neighbour, stub = fence("fence-1", 0.0, 1.3), fence("fence-2", 1.6, 2.6), fence("fence-3", 10.0, 10.6, y=25.0)
    report = {}
    entities = lb.label_entities([short, neighbour, stub], FRAME, config={}, report=report)
    assert _texts(entities)["S-FENC-TEXT"] == ["Zaun h=1.00", "h=1.00"]
    assert report["placed"] == {"fence": 3} and not report["skipped"]
    assert short.properties["Beschriftung"].value == neighbour.properties["Beschriftung"].value == "Zaun h=1.00"
    assert stub.properties["Beschriftung"].value == "Zaun h=1.00"
