# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF and IFC show the same elements with the same sizes: measured and edited sizes count, what the exporter has to adapt
is derived at the export from one scene and never written into the plan (:mod:`samcloud.bim.as_built`), and where that
scene departs from the plan the export says so.  Synthetic plans, no GPU, no LLM."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from shapely.geometry import Polygon
from shapely.ops import unary_union

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, Proposal, find_element
from samcloud.assistant.export_consistency import deviation_texts, drawn_against_built, files_consistency, mismatch_keys, model_consistency
from samcloud.assistant.history import History, ensure_applied
from samcloud.assistant.paths import assistant_dir, plan_model_path
from samcloud.assistant.quality.model import Scorecard, weighted_score
from samcloud.assistant.score_guard import ScoreGuard
from samcloud.bim.as_built import edited_elements
from samcloud.bim.plan_model import BuildingPlan, PlanFurniture, PlanOpening, PlanRoom, PlanWall, load_plan_model, save_plan_model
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


def test_real_openings_and_distances_stay() -> None:
    """Counter-examples: a wide opening without a wall end, a free-standing wall, a glass front and a gate stay as measured."""
    gate = PlanOpening("O001", "passage", [2.5, 0.0], 3.2, 0.0, 0.33, host_wall_id="W001")
    glass = PlanOpening("O002", "window", [5.0, 5.0], 4.6, 0.0, 0.33, host_wall_id="W003", sill_m=0.0, head_m=2.4, glazed=True)
    result = model_consistency(_flat([_wall("W005", (3.0, 1.5), (3.0, 3.5), 0.13)], [gate, glass]))
    assert {(row["element"], row["what"]) for row in [*result["mismatches"], *result["adapted"]] if row["element"] in ("O001", "O002", "W005")} == set()


def _tagged(plan: BuildingPlan, name: str) -> Any:
    return next(e.params for e in build_scene(plan).elements.values() if e.tag == name and e.kind.value in ("wall", "opening"))


# ------------------------------------------------------------------------------------------- no piece takes a foreign thickness
def _bodies(plan: BuildingPlan) -> Any:
    from samcloud.dxf.plan_sync import _wall_geometries

    return unary_union([Polygon(g.footprint).buffer(0) for g in _wall_geometries(build_scene(plan)).values()])


def _area(plan: BuildingPlan) -> float:
    return _bodies(plan).area


def test_a_thin_piece_on_a_thick_one_keeps_its_own_thickness_where_it_goes_on() -> None:
    """A 5 cm screen starts inside a 0.30 m wall and goes on for a metre; it was built 0.30 m thick all the way."""
    walls = _built_walls(_flat([_wall("W005", (4, 1), (4, 2.4), 0.30), _wall("W006", (4, 1.6), (4, 3.0), 0.05, evidence="sheet")]))
    assert walls["W005"].thickness == pytest.approx(0.30) and walls["W006"].thickness == pytest.approx(0.05)
    assert max(point[1] for point in (walls["W005"].start, walls["W005"].end)) == pytest.approx(2.4, abs=0.02)
    assert max(point[1] for point in (walls["W006"].start, walls["W006"].end)) == pytest.approx(3.0, abs=0.02)


def test_a_pillar_in_a_thin_wall_keeps_its_depth() -> None:
    thin = [_wall("W005", (4, 0), (4, 5), 0.12)]
    pillar = _wall("W006", (4.14, 2), (4.14, 2.5), 0.40)  # from x = 3.94 (the face of the wall) to 4.34
    with_pillar = _flat([*thin, pillar])
    assert _area(with_pillar) - _area(_flat(thin)) == pytest.approx(0.5 * 0.28, abs=0.005)
    assert _built_walls(with_pillar)["W005"].thickness == pytest.approx(0.12)


def test_pieces_beside_a_door_with_other_thickness_are_two_walls() -> None:
    door = PlanOpening("O001", "door", [4.0, 1.75], 0.9, math.pi / 2, 0.05, host_wall_id="W005")
    walls = _built_walls(_flat([_wall("W005", (4, 1), (4, 1.3), 0.05, evidence="sheet"), _wall("W006", (4, 2.2), (4, 4), 0.20)], [door]))
    assert walls["W006"].thickness == pytest.approx(0.20)


def _stub_corner() -> BuildingPlan:
    """A 0.40 m stub (W005, 0.37 m thick) on the end of the pier W006, which meets it in the middle.  Beside them the line of
    W008 and W007: with the thickness of W007 set by an edit the two are no longer one wall, and the corner of stub and pier
    was mitred through the whole body of the stub."""
    pieces = [_wall("W005", (3.80, 2.60), (4.195, 2.60), 0.368), _wall("W006", (3.985, 1.777), (3.985, 2.421), 0.368),
              _wall("W008", (4.279, 1.065), (4.279, 3.0), 0.172), _wall("W007", (4.278, 5.0), (4.278, 2.92), 0.163)]
    pieces[3].edited_sizes = ["thickness_m"]
    return _flat(pieces)


def test_a_corner_beside_a_wall_with_a_set_thickness_does_not_cut_a_stub_in_half() -> None:
    from samcloud.dxf.plan_sync import _standing, _wall_geometries

    plan = _stub_corner()
    for marks in (["thickness_m"], []):
        plan.walls[-1].edited_sizes = marks
        scene = build_scene(plan)
        geometries = _wall_geometries(scene)
        stub = next(key for key, element in scene.elements.items() if element.tag == "W005" and element.kind.value == "wall")
        assert _standing(geometries[stub]).area == pytest.approx(0.395 * 0.368, rel=0.05)
        assert not [key for key in mismatch_keys(model_consistency(plan, scene=scene)) if key[1] == "body"]


def test_a_body_cut_down_to_a_triangle_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim import scene_builder

    project = _project(tmp_path)
    plan = _stub_corner()
    plan.level_id = LEVEL_ID
    save_plan_model(plan, plan_model_path(project, LEVEL_ID).parent)
    monkeypatch.setattr(scene_builder, "MIN_BODY_SHARE", 0.0)  # the old corner
    assert ("W005", "body") in mismatch_keys(model_consistency(plan))
    dxf, ifc, drawn, built = _export(project, monkeypatch)
    assert any(line.startswith("wall W005: body, measured") for line in [*drawn["plan_sync"][0]["deviations"]])
    assert any(line.startswith("wall W005: body, measured") for line in built["warnings"])
    rows = files_consistency(project, LEVEL_ID, _plan(project), dxf_path=dxf, ifc_path=ifc)["mismatches"]
    assert {row["source"] for row in rows if (row["element"], row["what"]) == ("W005", "body")} == {"plan/ifc", "plan/dxf"}


def test_a_corner_of_two_walls_stays_closed() -> None:
    """Counter-example: long walls keep their mitre, and of two short pieces only one is cut at the other's face."""
    short = _flat([_wall("W005", (4.0, 2.0), (4.5, 2.0), 0.30), _wall("W006", (4.2, 1.8), (4.2, 2.4), 0.30)])
    bands = unary_union([Polygon([(4.0, 1.85), (4.5, 1.85), (4.5, 2.15), (4.0, 2.15)]), Polygon([(4.05, 1.8), (4.35, 1.8), (4.35, 2.4), (4.05, 2.4)])])
    assert bands.difference(_bodies(short).buffer(0.005)).area < 0.02
    kinds = [e.params.join_type.value for e in build_scene(_flat()).elements.values() if e.kind.value == "wall_join"]
    assert kinds == ["L"] * 4


def test_a_thick_wall_does_not_grow_over_a_thin_piece() -> None:
    """The stretch between two thick walls is closed by a thin one: it stays as thin as measured.  Without it the crack closes."""
    thick = [_wall("W005", (4, 0), (4, 2), 0.36), _wall("W007", (3.0, 2.45), (7.6, 2.45), 0.12)]
    thin = _wall("W006", (4.11, 2), (4.11, 2.39), 0.13)
    end = lambda walls: max(point[1] for point in (walls["W005"].start, walls["W005"].end))  # noqa: E731
    assert end(_built_walls(_flat([*thick, thin]))) == pytest.approx(2.0, abs=0.02)
    assert end(_built_walls(_flat(thick))) == pytest.approx(2.39, abs=0.07)


def test_a_sheet_beside_a_door_is_not_built_as_thick_as_the_wall_beyond() -> None:
    door = PlanOpening("O001", "door", [4.0, 2.9], 1.0, math.pi / 2, 0.20, host_wall_id="W005")
    pieces = [_wall("W005", (4, 3.4), (4, 5), 0.20), _wall("W006", (4, 0), (4, 2.05), 0.20)]
    sheet = _wall("W007", (4.07, 2.05), (4.07, 2.4), 0.05, evidence="sheet")
    walls = _built_walls(_flat([*pieces, sheet], [door]))
    assert walls["W007"].thickness == pytest.approx(0.05)
    assert min(point[1] for point in (walls["W005"].start, walls["W005"].end)) == pytest.approx(2.4, abs=0.02)
    assert not {"W005", "W006"} <= set(_built_walls(_flat(pieces, [door])))  # counter-example: a gap without a piece is bridged


def test_a_stub_measured_twice_is_one_wall_and_a_corner_is_not() -> None:
    twice = _flat([_wall("W005", (4, 2), (4.25, 2.4), 0.40), _wall("W006", (4.0, 2.0), (4.29, 2.37), 0.385)])
    assert len({"W005", "W006"} & set(_built_walls(twice))) == 1
    corner = _flat([_wall("W005", (4, 2), (4, 2.6), 0.40), _wall("W006", (4.0, 2.0), (4.6, 2.0), 0.40)])
    assert {"W005", "W006"} <= set(_built_walls(corner))


def test_a_sliver_a_wall_cuts_off_is_no_room() -> None:
    def rooms(x: float) -> list[str]:
        return sorted(e.tag for e in build_scene(_flat([_wall("W005", (x, 0), (x, 5), 0.10)])).elements.values() if e.kind.value == "space")

    assert rooms(0.31) == ["R001"]  # 0.095 m x 4.67 m = 0.44 m2
    assert rooms(0.60) == ["R001", "R001.1"]  # 1.8 m2 stay a room


# ------------------------------------------------------------------------------------------------------ sizes set on purpose
def _passage(*, edited: list[str]) -> BuildingPlan:
    plan = _cases()["a wall ends in the passage"]
    plan.openings[0].edited_sizes = edited
    return plan


def test_a_width_set_by_an_edit_is_built_and_the_conflict_reported() -> None:
    assert _tagged(_passage(edited=[]), "O001").width < 1.2  # measured: narrowed to its larger side
    plan = _passage(edited=["width_m"])
    scene = build_scene(plan)
    opening = next(e.params for e in scene.elements.values() if e.tag == "O001" and e.kind.value == "opening")
    assert opening.width == pytest.approx(1.6) and opening.position_along_axis == pytest.approx(2.7, abs=0.11)
    assert any("O001" in text and "W006" in text and "kept" in text for text in scene.derived["samcloud_build"]["warnings"])


def test_an_edited_size_that_is_not_built_is_named() -> None:
    plan = _passage(edited=["width_m"])
    scene = build_scene(plan)
    opening = next(e for e in scene.elements.values() if e.tag == "O001" and e.kind.value == "opening")
    opening.params = opening.params.model_copy(update={"width": 1.57})
    result = model_consistency(plan, scene=scene)
    assert ("O001", "width") in mismatch_keys(result) and any("set by an edit 1.600, built 1.570" in text for text in deviation_texts(result))
    plan.openings[0].edited_sizes = []  # the same 3 cm on a measured width: an adaptation, listed
    result = model_consistency(plan, scene=scene)
    assert ("O001", "width") not in mismatch_keys(result) and ("O001", "width") in {(row["element"], row["what"]) for row in result["adapted"]}


def test_an_opening_placed_by_an_edit_stays_there() -> None:
    door = _cases()["a door in a wall join"]
    moved = abs(_tagged(door, "O001").position_along_axis - 0.56)
    door.openings[0].edited_sizes = ["center"]
    assert moved > 0.01 and _tagged(door, "O001").position_along_axis == pytest.approx(0.56)


def test_a_thickness_set_by_an_edit_is_not_averaged_with_its_line() -> None:
    pieces = [_wall("W005", (4, 0), (4, 2.05), 0.160), _wall("W006", (4, 2.95), (4, 5), 0.180)]
    pieces[1].edited_sizes = ["thickness_m"]
    built = _built_walls(_flat(pieces, [PlanOpening("O001", "door", [4.0, 2.5], 0.9, math.pi / 2, 0.16, host_wall_id="W005")]))
    assert built["W006"].thickness == pytest.approx(0.180) and built["W005"].thickness == pytest.approx(0.160)
    assert BuildingPlan.from_dict(json.loads(json.dumps(_flat(pieces).to_dict()))).walls[-1].edited_sizes == ["thickness_m"]
    assert "edited_sizes" not in _flat().to_dict()["walls"][0]  # plans without edits keep their bytes


# ------------------------------------------------------------------------------------------- built against measured and edited
def test_a_gross_falsification_is_a_deviation() -> None:
    plan = _flat([_wall("W005", (4, 1), (4, 3), 0.05, evidence="sheet")])
    scene = build_scene(plan)
    assert "W005" not in {element for element, _what in mismatch_keys(model_consistency(plan, scene=scene))}
    wall = next(e for e in scene.elements.values() if e.tag == "W005")
    wall.params = wall.params.model_copy(update={"thickness": 0.30})
    result = model_consistency(plan, scene=scene)
    assert ("W005", "thickness") in mismatch_keys(result) and any("measured 0.050, built 0.300" in text for text in deviation_texts(result))


def test_the_thickness_is_that_of_the_own_body_not_of_a_neighbour() -> None:
    plan = _flat([_wall("W005", (4, 1), (4, 4), 0.30), _wall("W006", (4.12, 1.2), (4.12, 1.9), 0.05, evidence="sheet")])
    scene = build_scene(plan)
    for element in scene.elements.values():  # the thin one is built as measured, the thick one beside it covers more of it
        assert element.tag != "W006" or element.params.thickness <= 0.06
    assert ("W006", "thickness") not in mismatch_keys(model_consistency(plan, scene=scene))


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


def _export(project: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    """The normal export of the level: (DXF file, IFC file, DXF manifest, IFC manifest)."""
    from samcloud.bim.jobs import run_ifc_export
    from samcloud.bim.viewer_export import ViewerAssets  # noqa: F401 - the module the job uses
    from test_assistant_live_update import _patch_job_inputs, _run_export

    _patch_job_inputs(monkeypatch, project)
    dxf = _run_export(project)
    ifc = run_ifc_export(project, LEVEL_ID)
    folder = project / "products"
    return next((folder / "dxf" / "export").glob("*_clean.dxf")), folder / "bim" / LEVEL_ID / str(ifc["ifc"]), dxf, ifc


def test_an_export_writes_nothing_into_the_plan_and_keeps_the_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import ai_review

    project = _project(tmp_path)
    path = plan_model_path(project, LEVEL_ID)
    ai_review.stamp_review(project, LEVEL_ID, {"status": "ok", "provider": "fake", "model": "m"})
    before = path.read_bytes()
    assert ai_review.review_is_current(project, LEVEL_ID)
    _export(project, monkeypatch)
    assert path.read_bytes() == before and not (assistant_dir(project, LEVEL_ID) / "plan_model.base.json").exists()
    assert ai_review.review_is_current(project, LEVEL_ID)


@pytest.mark.parametrize("name", ["a wall through the room", "a door in a wall join", "a wall ends in the passage", "a slit between two layers", "an end short of the next wall"])
def test_the_finished_files_show_the_same(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    project = _project(tmp_path, name)
    dxf, ifc, _dxf_info, _ifc_info = _export(project, monkeypatch)
    found, compared = drawn_against_built(dxf, ifc, _plan(project))
    assert found == [] and compared >= 5
    assert not [row for row in files_consistency(project, LEVEL_ID, _plan(project), dxf_path=dxf, ifc_path=ifc)["mismatches"] if row["source"] == "dxf/ifc"]


def test_a_difference_between_the_finished_files_is_found_without_the_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim.core.ifc import write_ifc

    project = _project(tmp_path, "a door in a wall join")
    dxf, _ifc, _dxf_info, _ifc_info = _export(project, monkeypatch)
    scene = build_scene(_plan(project))
    for element in scene.elements.values():
        if element.tag == "W005" and element.kind.value == "wall":
            element.params = element.params.model_copy(update={"thickness": 0.30})
        if element.kind.value == "opening":
            element.params = element.params.model_copy(update={"position_along_axis": element.params.position_along_axis + 0.4})
    write_ifc(scene, tmp_path / "other.ifc")
    found, _compared = drawn_against_built(dxf, tmp_path / "other.ifc", _plan(project))
    assert {"W005", "O001"} <= {row["element"] for row in found}


def test_both_exports_name_a_size_they_could_not_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, "a wall ends in the passage")
    _dxf, _ifc, drawn, built = _export(project, monkeypatch)
    text = "opening O001: width, measured 1.600"
    assert any(line.startswith(text) for line in drawn["plan_sync"][0]["deviations"]) and any(line.startswith(text) for line in built["warnings"])
    _accept(project, EditOp("set_opening", "O001", {"width_m": 1.5}))
    _dxf, _ifc, drawn, built = _export(project, monkeypatch)
    assert _tagged(_plan(project), "O001").width == pytest.approx(1.5) and not any("O001: width" in line for line in drawn["plan_sync"][0]["deviations"])
    assert any("O001" in line and "W006 ends inside it" in line for line in built["warnings"])
    assert edited_elements(project, LEVEL_ID) == {"O001"}


def _flow(project: Path, export: Any, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Edits, export, undo, eye off and on, recalculation, continued review: what the history says after each step."""
    from samcloud.assistant.request_queue import RequestQueue
    from samcloud.assistant.review import _earlier_review, _plan_basis, report_path

    seen: list[Any] = []

    def note() -> None:
        history = History.load(project, LEVEL_ID)
        backend = history.backend
        seen.append(([(edit["status"], len(edit["ops"])) for edit in history.edits()], backend.semantic_hash(history.base_plan()),
                     backend.semantic_hash(history.current_plan()), basis()))
        export()

    def basis() -> str:
        return _plan_basis(project, LEVEL_ID, IndoorDomain(project, LEVEL_ID))

    def eye(hidden: str | None) -> Any:  # what the panel shows with this change hidden
        history = History.load(project, LEVEL_ID)
        monkeypatch.setattr(History, "active_edits", lambda self: [{**edit, "request_id": edit["id"]} for edit in active(self)])
        queue = SimpleNamespace(service=SimpleNamespace(_backend=lambda: history.backend), _history=lambda: history)
        items = [{"uid": edit["id"], "number": number, "status": "applied", "change": {"seq": number, "depends": []}} for number, edit in enumerate(active(history))]
        view = RequestQueue._compose(queue, items, frozenset([hidden] if hidden else []))
        monkeypatch.setattr(History, "active_edits", active)
        return history.backend.semantic_hash(view.stored), sorted(items_.index(uid) for uid in view.hidden) if (items_ := [item["uid"] for item in items]) else []

    active = History.active_edits
    export()
    edits = [_accept(project, op).edit_id for op in (
        EditOp("move_wall", "W005", {"offset_m": 0.4, "chain": False}), EditOp("delete_opening", "O002", {}),
        EditOp("set_opening", "O001", {"width_m": 1.0}), EditOp("rename_room", "R001", {"name": "Wohnen", "name_en": "Living"}))]
    note()
    History.load(project, LEVEL_ID).undo(edits[2])
    note()
    seen += [eye(edits[0]), eye(None)]
    assert seen[-1][0] == seen[-3][2] != seen[-2][0]
    report_path(project, LEVEL_ID).parent.mkdir(parents=True, exist_ok=True)
    report_path(project, LEVEL_ID).write_text(json.dumps([{"open_elements": ["W005"], "plan_basis": basis()}]), encoding="utf-8")
    export()
    assert (_earlier_review(project, LEVEL_ID, basis()) or {}).get("open_elements") == ["W005"]  # "continue (open)" finds its rest
    history = History.load(project, LEVEL_ID)  # taken back and asked for once more
    record = history.edit(edits[0])
    history.undo(edits[0])
    note()
    proposal = Proposal(_plan(project))
    for op in record["ops"]:
        proposal.apply(EditOp(op["op"], op["target"], {key: value for key, value in op["params"].items() if not key.startswith("_")}))
    History.load(project, LEVEL_ID).accept_with_report(proposal, prompt="on", provider="fake", model="m")
    note()
    raw = _mixed()
    raw.source = {"result_fingerprint": "new"}
    save_plan_model(raw, plan_model_path(project, LEVEL_ID).parent)
    report = ensure_applied(project, LEVEL_ID)
    seen.append((len(report.applied), report.stale))
    note()
    return seen


def _mixed() -> BuildingPlan:
    plan = _flat([_wall("W005", (3, 0), (3, 4.4), 0.20), _wall("W006", (3.02, 1.0), (3.02, 2.0), 0.28), _wall("W007", (3, 2.2), (7.6, 2.2), 0.12)],
                 [PlanOpening("O001", "door", [3.0, 0.56], 0.9, math.pi / 2, 0.20, host_wall_id="W005"),
                  PlanOpening("O002", "window", [5.0, 5.0], 1.2, 0.0, 0.33, host_wall_id="W003", sill_m=0.9, head_m=2.0)])
    plan.level_id = LEVEL_ID
    return plan


def test_exports_between_the_steps_change_nothing_for_the_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = []
    for name in ("with", "without"):
        project = make_project(tmp_path / name, with_cloud=False)
        save_plan_model(_mixed(), plan_model_path(project, LEVEL_ID).parent)
        results.append(_flow(project, (lambda: _export(project, monkeypatch)) if name == "with" else (lambda: None), monkeypatch))
    assert results[0] == results[1]
    applied, stale = results[0][-2]
    assert applied == 3 and stale == []


@pytest.mark.parametrize("version", [True, 1, None])
def test_an_older_thickness_edit_is_built_the_same_before_and_after_an_undo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: Any) -> None:
    """state.json said "marked" from the time when only sizes of openings had marks: a set thickness was averaged with its line
    until some undo rebuilt the plan."""
    import hashlib

    project = make_project(tmp_path, with_cloud=False)
    pieces = [_wall("W005", (4, 0), (4, 2.05), 0.160), _wall("W006", (4, 2.95), (4, 5), 0.165)]
    plan = _flat(pieces, [PlanOpening("O001", "door", [4.0, 2.5], 0.9, math.pi / 2, 0.16, host_wall_id="W005")])
    plan.level_id = LEVEL_ID
    save_plan_model(plan, plan_model_path(project, LEVEL_ID).parent)
    _accept(project, EditOp("set_wall_thickness", "W006", {"thickness_m": 0.18, "chain": False}))
    other = _accept(project, EditOp("rename_room", "R001", {"name": "Wohnen", "name_en": "Living"})).edit_id
    path = plan_model_path(project, LEVEL_ID)
    data = json.loads(path.read_text(encoding="utf-8"))
    for wall in data["walls"]:
        wall.pop("edited_sizes", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    state = {"plan_model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()} | ({} if version is None else {"sizes_marked": version})
    (assistant_dir(project, LEVEL_ID) / "state.json").write_text(json.dumps(state), encoding="utf-8")
    _export(project, monkeypatch)
    before = {name: wall.thickness for name, wall in _built_walls(_plan(project)).items()}
    assert before["W006"] == pytest.approx(0.18) and find_element(_plan(project), "W006")[1].edited_sizes == ["thickness_m"]
    assert ensure_applied(project, LEVEL_ID).changed is False  # marked once
    History.load(project, LEVEL_ID).undo(other)
    assert {name: wall.thickness for name, wall in _built_walls(_plan(project)).items()} == before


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


def test_the_guard_keeps_a_thickness_that_is_no_standard(tmp_path: Path) -> None:
    project, logs = _project(tmp_path), []
    guard, domain = _guard(project, logs)
    _turn(project, guard, domain, EditOp("set_wall_thickness", "W005", {"thickness_m": 0.27, "chain": False}))
    assert find_element(_plan(project), "W005")[1].thickness_m == pytest.approx(0.27)
    assert not any("would deviate" in line for line in logs)


def test_the_guard_keeps_an_opening_the_export_moves_out_of_a_join(tmp_path: Path) -> None:
    project, logs = _project(tmp_path, "a door in a wall join"), []
    guard, domain = _guard(project, logs)
    _turn(project, guard, domain, EditOp("set_opening", "O001", {"width_m": 1.0}))
    opening = find_element(_plan(project), "O001")[1]
    assert opening.width_m == pytest.approx(1.0)
    assert not any("would deviate" in line for line in logs)


def test_the_guard_takes_back_an_edit_the_export_undoes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim import scene_builder

    project, logs = _project(tmp_path), []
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
