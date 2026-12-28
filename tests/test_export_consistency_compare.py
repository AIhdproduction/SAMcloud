# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF = IFC = plan consistency without false findings: walls the exporter merges or splits, ceiling objects, openings
re-hosted on a merged wall, furniture added through the assistant edit path; real deviations are still found, each
deviation counts once.  Synthetic plan, no GPU, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import CEILING_Z, FLOOR_Z, LEVEL_ID, _wall, make_plan
from samcloud.assistant import export_consistency as ec
from samcloud.assistant.edits import Proposal
from samcloud.bim.plan_model import PlanOpening

# a measured chair outline (irregular, near-square): the exporter's 1 cm simplification turns its minimum rectangle
CHAIR = [[6.2297, 2.8897], [6.2217, 2.901], [6.1945, 2.8964], [6.1672, 2.9399], [6.1617, 3.0495], [6.177, 3.222],
         [6.1967, 3.2796], [6.2056, 3.3597], [6.2335, 3.4134], [6.2505, 3.4231], [6.3072, 3.4329], [6.3142, 3.4231],
         [6.3435, 3.4218], [6.3537, 3.247], [6.4032, 3.2171], [6.4269, 3.1915], [6.4245, 3.1524], [6.3792, 2.9999],
         [6.3812, 2.9495], [6.3212, 2.9049], [6.2961, 2.9041], [6.2907, 2.8885]]


def _ceiling_object(object_id: str, x: float, y: float) -> dict[str, Any]:
    vertices = [[x + dx, y + dy, CEILING_Z - dz] for dz in (0.1, 0.0) for dx, dy in ((0, 0), (0.3, 0), (0.3, 0.3), (0, 0.3))]
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
             [3, 0, 4], [3, 4, 7]]
    return {"id": object_id, "label": "Lampe", "semantic_label": "lamp", "footprint": [v[:2] for v in vertices[:4]],
            "mesh": {"vertices": vertices, "faces": faces}}


def _plan() -> Any:
    plan = make_plan()
    next(o for o in plan.openings if o.id == "O001").width_m = 0.85  # a standard door width: the exporter keeps it
    # the top wall in two collinear pieces (merged by the exporter), a window on the piece that disappears
    plan.walls = [w for w in plan.walls if w.id != "W003"] + [_wall("W003", (8.0, 5.0), (3.0, 5.0), 0.30, "exterior"),
                                                               _wall("W006", (3.0, 5.0), (0.0, 5.0), 0.30, "exterior")]
    plan.openings.append(PlanOpening("O003", "window", [1.5, 5.0], 1.0, 0.0, 0.30, host_wall_id="W006", sill_m=0.9,
                                     head_m=2.1, mullion_count=0, evidence="synthetic"))
    # a thin wall crossing W005: split into W007a / W007b by the exporter
    plan.walls.append(_wall("W007", (3.0, 1.0), (5.0, 1.0), 0.10, "interior"))
    plan.ceiling_objects = [_ceiling_object("C001", 6.0, 3.5)]
    return plan


def _keys(result: dict[str, Any]) -> set[tuple[str, str]]:
    return ec.mismatch_keys(result)


def test_merged_split_walls_ceiling_objects_and_rehosted_openings_give_no_false_mismatch(tmp_path: Path) -> None:
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.scene_builder import build_scene

    plan = _plan()
    scene = build_scene(plan)
    tags = {str(element.tag) for element in scene.elements.values()}
    # the exporter really merged, split and re-hosted (else this test would not test anything)
    assert "W006" not in tags and {"W007a", "W007b", "C001", "O003"} <= tags
    opening = next(e for e in scene.elements.values() if e.tag == "O003")
    host = scene.elements[opening.params.host_wall_id]
    assert host.tag != "W006"

    model = ec.model_consistency(plan, scene=scene)
    assert model["ok"], model["mismatches"]
    assert model["counts"]["plan"]["ceiling"] == 1

    path = tmp_path / "level.ifc"
    write_ifc(scene, path)
    files = ec.files_consistency(tmp_path, LEVEL_ID, plan, ifc_path=path)
    assert files["ok"], files["mismatches"]


def test_a_real_moved_opening_furniture_or_missing_ceiling_object_is_still_found() -> None:
    from samcloud.bim.scene_builder import build_scene

    plan = _plan()
    scene = build_scene(plan)
    opening = next(e for e in scene.elements.values() if e.tag == "O003")
    opening.params = opening.params.model_copy(update={"position_along_axis": opening.params.position_along_axis + 0.1})
    table = next(e for e in scene.elements.values() if e.tag == "F001")
    moved = [[x + 0.05, y] for x, y in table.params.footprint]
    table.params = table.params.model_copy(update={"footprint": moved})
    lamp = next(key for key, e in scene.elements.items() if e.tag == "C001")
    del scene.elements[lamp]
    wall = next(e for e in scene.elements.values() if e.tag == "W005")  # a kept wall shifted by 3 cm
    wall.params = wall.params.model_copy(update={"start": (wall.params.start[0] + 0.03, wall.params.start[1]),
                                                 "end": (wall.params.end[0] + 0.03, wall.params.end[1])})
    found = _keys(ec.model_consistency(plan, scene=scene))
    assert {("O003", "position"), ("F001", "position"), ("C001", "missing in ifc"), ("W005", "axis end a")} <= found
    assert not any(element == "W006" or element.startswith("W007") for element, _what in found)


def _added(params: dict[str, Any]) -> dict[str, Any]:
    item = {"instance_id": None, "catalogue_kind": None, "layer": "A-FURN", "z_source": "points", "confidence": None,
            "default_z_m": None, "parts": [], "floor_contact": None, "facing_deg": None, "back_wall_id": None,
            "solids": [], "mesh": None, "shape_source": "footprint", "fit": {"added": "assistant", "evidence": "measured"},
            "mounting": None, **params}
    return item


def test_furniture_added_through_the_edit_path_keeps_dxf_and_ifc_consistent() -> None:
    from samcloud.bim.scene_builder import build_scene

    plan = _plan()
    chair = _added({"label": "Stuhl", "semantic_label": "chair", "footprint": CHAIR, "z_min": FLOOR_Z,
                    "z_max": FLOOR_Z + 1.0, "default_height_m": 0.9})
    tray = _added({"label": "Duschwanne", "semantic_label": "shower tray", "z_min": FLOOR_Z + 0.025,
                   "z_max": FLOOR_Z + 0.075, "default_height_m": 0.05,
                   "footprint": [[5.0, 3.6], [5.8, 3.6], [5.8, 4.4], [5.0, 4.4]]})
    proposal = Proposal(plan)
    for kind, item, box in (("chair", chair, {"x": [6.1, 6.5], "y": [2.85, 3.45], "z": [0.0, 1.0]}),
                            ("shower", tray, {"x": [5.0, 5.8], "y": [3.6, 4.4], "z": [0.0, 0.1]})):
        proposal.apply({"op": "add_furniture", "target": None, "params": {"box": box, "kind": kind, "_item": item}},
                       replay=True)
    added = [change.element_id for change in proposal.changes if change.change == "added"]
    assert len(added) == 2
    edited = proposal.plan
    scene = build_scene(edited)
    left, right = ec.plan_rows(edited), ec.scene_rows(scene, edited)
    # the cases are real: the exporter's outline turns the chair's rectangle and stands the tray on the floor
    assert ec._angle_delta(left[added[0]]["angle"], right[added[0]]["angle"]) > ec.TOL_DEG
    assert right[added[1]]["grounded"] and abs(left[added[1]]["bottom"] - right[added[1]]["bottom"]) > ec.TOL_M
    result = ec.model_consistency(edited, scene=scene)
    assert not [row for row in result["mismatches"] if row["element"] in added], result["mismatches"]
    # a real rotation of the added chair is still an angle deviation
    from shapely import affinity
    from shapely.geometry import Polygon

    chair_element = next(e for e in scene.elements.values() if e.tag == added[0])
    turned = affinity.rotate(Polygon(chair_element.params.footprint), 20.0)
    chair_element.params = chair_element.params.model_copy(update={"footprint": [list(p) for p in turned.exterior.coords[:-1]]})
    assert (added[0], "angle") in _keys(ec.model_consistency(edited, scene=scene))


def test_each_deviation_counts_once_and_the_count_is_not_capped() -> None:
    rows = [{"element": f"F{i:03d}", "kind": "furniture", "what": "position", "a": 0, "b": 1, "delta": 1.0,
             "source": "plan/ifc"} for i in range(70)]
    model = ec._result(rows, 70, {})
    assert len(model["mismatches"]) == ec.MAX_MISMATCHES and model["mismatch_count"] == 70
    assert len(ec.mismatch_keys(model)) == 70
    files = ec._result(rows[:10] + [{**rows[0], "element": "W001", "what": "missing in ifc"}], 11, {})
    merged = ec.merge_results(model, files)
    assert merged["mismatch_count"] == 71 and len(merged["mismatches"]) == ec.MAX_MISMATCHES


def test_the_review_check_counts_model_and_file_deviations_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import ai_review

    row = {"element": "O006", "kind": "opening", "what": "position", "a": 0, "b": 1, "delta": 0.27, "source": "plan/ifc"}
    model = ec._result([row], 10, {})
    review = {"dxf_ifc_consistency": {"ok": False, "model": model, "mismatches": [row]}}
    monkeypatch.setattr(ec, "files_consistency", lambda *_a, **_k: ec._result([dict(row)], 10, {}))
    monkeypatch.setattr("samcloud.assistant.visual.model_geometry.load_plan", lambda *_a: _plan())
    ai_review.check_exports_consistent(tmp_path, LEVEL_ID, review, logger=lambda _t: None,
                                       settings=type("S", (), {"review_dxf_ifc_check": True})())
    block = review["dxf_ifc_consistency"]
    assert block["mismatch_count"] == 1 and len(block["mismatches"]) == 1 and not block["ok"]


# ------------------------------------------------------------------------------------- DXF labels of stacked objects

def test_labels_of_stacked_objects_go_to_their_element_by_id(tmp_path: Path) -> None:
    import ezdxf

    from samcloud.assistant.quality import indoor_layout as L
    from test_assistant_quality_indoor import FLOOR_Z as Q_FLOOR, LEVEL, ctx_of, make_furniture
    from test_assistant_quality_indoor import make_plan as quality_plan

    plan = quality_plan()
    hob = make_furniture("F010", "Kochfeld", "cooktop", (1.0, 1.0, 1.6, 1.6), 0.05, bottom=0.9)
    hob.catalogue_kind = "cooktop"
    cabinet = make_furniture("F011", "Oberschrank", "wall cabinet", (0.9, 0.9, 1.7, 1.7), 0.7, bottom=1.5)
    cabinet.mounting = "wall"
    plan.furniture = [hob, cabinet]
    ctx = ctx_of(plan, tmp_path)
    rows = {row["id"]: row for row in L._ifc_furniture(ctx)}
    assert rows["F010"]["top_m"] == pytest.approx(0.95, abs=0.01) and rows["F011"]["top_m"] == pytest.approx(2.2, abs=0.01)
    assert Q_FLOOR is not None

    (tmp_path / "products" / "bim" / LEVEL).mkdir(parents=True)
    (tmp_path / "products" / "bim" / LEVEL / "export.json").write_text("{}", encoding="utf-8")
    export_dir = tmp_path / "products" / "dxf" / "export"
    export_dir.mkdir(parents=True)
    document = ezdxf.new()
    document.appids.add("SAMCLOUD")
    space = document.modelspace()
    for row in rows.values():
        space.add_lwpolyline(list(row["polygon"].exterior.coords)[:-1], close=True,
                             dxfattribs={"layer": "A-EINB"}).set_xdata("SAMCLOUD", [(1000, row["id"])])
    hob_centre, cabinet_rim = rows["F010"]["polygon"].centroid, rows["F011"]["polygon"].exterior.coords[0]
    # the cabinet label sits over the hob, the hob label on the cabinet's rim: by position they would swap
    space.add_text(f"Oberschrank h={rows['F011']['top_m']:.2f}",
                   dxfattribs={"layer": "A-ANNO", "insert": (hob_centre.x, hob_centre.y)}).set_xdata("SAMCLOUD", [(1000, "F011")])
    space.add_text(f"Kochfeld h={rows['F010']['top_m']:.2f}",
                   dxfattribs={"layer": "A-ANNO", "insert": (cabinet_rim[0] + 0.02, cabinet_rim[1] + 0.02)}
                   ).set_xdata("SAMCLOUD", [(1000, "F010")])
    path = export_dir / "flat_1_clean.dxf"
    document.saveas(path)
    (export_dir / "last_export.json").write_text(json.dumps({"level": LEVEL, "coordinates": "local", "files": [str(path)]}),
                                                 encoding="utf-8")
    check = L.check_dxf_ifc_match(ctx)
    assert not [f for f in check.metrics["findings"] if f["kind"] == "furniture"], check.details


# ------------------------------------------------------------------------------------- square objects, blocks, walls

def _square_row(angle_deg: float, centre: tuple[float, float] = (3.0, 2.0), side: float = 0.4) -> dict[str, Any]:
    from shapely import affinity
    from shapely.geometry import box

    x, y = centre
    square = affinity.rotate(box(x - side / 2, y - side / 2, x + side / 2, y + side / 2), angle_deg)
    rect = ec._rect(list(square.exterior.coords)[:-1])
    assert rect is not None
    return {"kind": "furniture", **rect, "bottom": 0.0, "top": 0.45}


def test_a_square_stool_turned_by_45_degrees_is_found() -> None:
    plan = {"S1": _square_row(0.0)}
    assert ec.compare_rows(plan, {"S1": _square_row(0.0)}) == []
    assert ec.compare_rows(plan, {"S1": _square_row(90.0)}) == []  # the same square
    found = ec.compare_rows(plan, {"S1": _square_row(45.0)})
    assert [row["what"] for row in found] == ["angle"] and found[0]["delta"] == pytest.approx(45.0, abs=0.5)


def _block_dxf(path: Path, element: str, insert: tuple[float, float]) -> Path:
    import ezdxf

    document = ezdxf.new()
    document.appids.add("SAMCLOUD")
    block = document.blocks.new("WC_TEST")
    block.add_lwpolyline([(-0.2, 0.0), (0.2, 0.0), (0.2, -0.55), (-0.2, -0.55)], close=True)
    document.modelspace().add_blockref("WC_TEST", insert, dxfattribs={"layer": "P-SANI"}).set_xdata(
        "SAMCLOUD", [(1000, element)])
    document.saveas(path)
    return path


def test_a_block_symbol_moved_off_its_object_is_found(tmp_path: Path) -> None:
    from assistant_synthetic import TABLE_BOX

    plan = _plan()
    x0, x1, y0, y1 = TABLE_BOX
    back = ((x0 + x1) / 2.0, y1)  # a block inserted at the back edge of the object (as the catalogue blocks are)
    keys = lambda dxf: {key for key in _keys(ec.files_consistency(tmp_path, LEVEL_ID, plan, dxf_path=dxf))  # noqa: E731
                        if key[0] == "F001"}
    assert ("F001", "position") not in keys(_block_dxf(tmp_path / "ok.dxf", "F001", back))
    assert ("F001", "position") in keys(_block_dxf(tmp_path / "moved.dxf", "F001", (back[0], back[1] + 0.5)))


def test_a_wall_with_its_own_id_moved_10_cm_sideways_is_found() -> None:
    from samcloud.bim.scene_builder import build_scene

    plan = _plan()
    scene = build_scene(plan)
    wall = next(e for e in scene.elements.values() if e.tag == "W002")
    wall.params = wall.params.model_copy(update={"start": (wall.params.start[0] + 0.10, wall.params.start[1]),
                                                 "end": (wall.params.end[0] + 0.10, wall.params.end[1])})
    found = _keys(ec.model_consistency(plan, scene=scene))
    assert any(element == "W002" for element, _what in found), found


def _export_check(tmp_path: Path, plan: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.scene_builder import build_scene

    scene = build_scene(plan)
    path = tmp_path / "level.ifc"
    write_ifc(scene, path)
    return ec.model_consistency(plan, scene=scene), ec.files_consistency(tmp_path, LEVEL_ID, plan, ifc_path=path)


def test_a_passage_is_found_as_an_opening_without_door(tmp_path: Path) -> None:
    plan = _plan()
    door = next(o for o in plan.openings if o.id == "O001")
    door.kind = "passage"
    _model, files = _export_check(tmp_path, plan)
    assert files["ok"], files["mismatches"]
    door.kind = "door"  # the plan wants a door, the file only has the hole
    changed = ec.files_consistency(tmp_path, LEVEL_ID, plan, ifc_path=tmp_path / "level.ifc")
    assert ("O001", "missing in ifc") in _keys(changed)


def test_the_exporters_own_lintel_wall_is_not_missing_in_the_plan(tmp_path: Path) -> None:
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.scene_builder import build_scene

    plan = _plan()
    for tag, reported in (("L_O003", False), ("L_O009", True)):  # O009 is no opening of the plan
        scene = build_scene(plan)
        wall = next(e for e in scene.elements.values() if e.tag == "W005")
        params = wall.params.model_copy(update={"start": (2.0, 9.0), "end": (3.0, 9.0)})
        scene.add(wall.model_copy(update={"id": tag, "tag": tag, "params": params}))
        path = tmp_path / f"{tag}.ifc"
        write_ifc(scene, path)
        model, files = ec.model_consistency(plan, scene=scene), ec.files_consistency(tmp_path, LEVEL_ID, plan, ifc_path=path)
        for result in (model, files):
            assert ((tag, "missing in plan") in _keys(result)) is reported, result["mismatches"]


def test_a_mesh_drawn_as_its_rectangle_has_no_false_position(tmp_path: Path) -> None:
    import ezdxf

    from samcloud.assistant.quality import indoor_layout
    from shapely.geometry import Polygon

    plan = _plan()
    item = plan.furniture[0]
    item.footprint = [[5.0, 2.0], [6.6, 2.0], [6.6, 2.4], [5.4, 2.4], [5.4, 2.8], [5.0, 2.8]]  # an L: centroid beside the rectangle's
    rectangle = Polygon(item.footprint).minimum_rotated_rectangle
    path = tmp_path / "level.dxf"
    ezdxf.new().saveas(path)

    def check(shape: Any) -> set[tuple[str, str]]:
        drawn = {"shapes": [{"type": "LWPOLYLINE", "geometry": shape, "id": item.id}]}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(indoor_layout, "read_dxf_objects", lambda *_a, **_k: drawn)
            patch.setattr(ec, "_insert_points", lambda *_a: {})
            return _keys(ec.files_consistency(tmp_path, LEVEL_ID, plan, dxf_path=path))

    assert (item.id, "position") in check(rectangle)  # not a mesh: the outline itself is drawn
    item.shape_source = "mesh"
    assert not {key for key in check(rectangle) if key[0] == item.id}
    from shapely.affinity import translate

    assert (item.id, "position") in check(translate(rectangle, 0.1))  # a really displaced one is still found


@pytest.mark.parametrize("field", ["solids", "parts"])
def test_height_of_a_measured_body_is_compared_with_the_body(tmp_path: Path, field: str) -> None:
    """A shelf that starts above the floor (solids), a cabinet whose highest point lies above its body (parts)."""
    plan = _plan()
    item = plan.furniture[0]
    ring = item.footprint
    low, high = (item.z_max - 0.3, item.z_max) if field == "solids" else (FLOOR_Z, item.z_max - 0.2)
    if field == "solids":
        item.shape_source = "parametric"
        item.solids = [{"type": "box", "outline": ring, "footprint": ring, "z_min": low, "z_max": high}]
    else:
        item.parts = [{"footprint": ring, "z_min": low, "z_max": high}]
    _model, files = _export_check(tmp_path, plan)
    height = ec.ifc_rows(tmp_path / "level.ifc")[0]
    assert any(row.get("height") == pytest.approx(high - low, abs=1e-3) for row in height.values())
    assert files["ok"], files["mismatches"]
    for body in getattr(item, field):  # a body that differs from the file is still found
        body["z_max"] -= 0.1
    changed = ec.files_consistency(tmp_path, LEVEL_ID, plan, ifc_path=tmp_path / "level.ifc")
    assert (item.id, "height") in _keys(changed)


def test_a_height_set_by_an_edit_that_the_exporter_changes_is_found() -> None:
    from samcloud.bim.scene_builder import build_scene

    plan = _plan()
    door = next(o for o in plan.openings if o.id == "O001")
    door.head_m, door.edited_sizes = 2.1, ["head_m"]
    scene = build_scene(plan)
    assert ec.model_consistency(plan, scene=scene)["ok"]
    door.head_m = 2.05  # the scene still has 2.10 m
    assert ("O001", "head") in _keys(ec.model_consistency(plan, scene=scene))
    door.edited_sizes = []  # detected: standard sizes are the exporter's rule, no deviation
    assert ec.model_consistency(plan, scene=scene)["ok"]


def test_a_ceiling_object_built_of_solids_is_known_to_the_plan_side() -> None:
    from types import SimpleNamespace

    from samcloud.assistant.export_consistency import plan_rows

    square = [[1.0, 1.0], [1.2, 1.0], [1.2, 1.2], [1.0, 1.2]]
    solids = {"id": "C001", "footprint": square, "mesh": None, "solids": [{"type": "extrusion", "z_min": 3.42, "z_max": 3.5}], "z_min": 3.42, "z_max": 3.5}
    unknown = {"id": "C002", "footprint": square, "mesh": None, "z_min": None, "z_max": None}
    rows = plan_rows(SimpleNamespace(units_per_metre=1.0, floor_z=1.0, ceiling_objects=[solids, unknown]))
    assert set(rows) == {"C001"} and rows["C001"]["kind"] == "ceiling"
    assert abs(rows["C001"]["bottom"] - 2.42) < 1e-9 and abs(rows["C001"]["top"] - 2.5) < 1e-9
