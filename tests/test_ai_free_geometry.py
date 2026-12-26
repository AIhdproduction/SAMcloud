# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The AI models round / winding stairs, round landings, curved railings and leaning bodies: checked, closed, in IFC and DXF."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from shapely.geometry import Polygon

from assistant_synthetic import FLOOR_Z, LEVEL_ID, make_cloud_points, make_plan, make_project, make_result
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.dxf_patch import apply_dxf_patch
from samcloud.assistant.edits import EditError, EditOp, Proposal, find_element
from samcloud.assistant.edits_custom import body_mesh, compose, custom_triangles_of
from samcloud.assistant.edits_stairs import sector
from samcloud.assistant.history import History
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.dxf.plan_sync import build_level_scene, sync_result_with_plan

SPIRAL = {"shape": "curved", "center": [6.0, 3.4], "inner_radius_m": 0.05, "outer_radius_m": 0.9, "start_deg": 180.0, "sweep_deg": 300.0,
          "to_m": 2.8, "riser_count": 16, "railings": [{"side": "right", "height_m": 0.9}]}
CURVED = {"shape": "curved", "center": [5.0, 0.3], "inner_radius_m": 1.0, "outer_radius_m": 2.0, "start_deg": 0.0, "sweep_deg": 90.0,
          "to_m": 2.8, "riser_count": 16, "railings": [{"side": "left", "height_m": 0.9}, {"side": "right", "height_m": 0.9}]}


def _treads(spec: dict[str, Any], n: int = 60) -> np.ndarray:
    rng = np.random.default_rng(2)
    step, rise = spec["sweep_deg"] / (spec["riser_count"] - 1), spec["to_m"] / spec["riser_count"]
    points = []
    for index in range(spec["riser_count"] - 1):
        angle = np.radians(spec["start_deg"] + step * (index + rng.uniform(0.1, 0.9, n)))
        radius = rng.uniform(spec["inner_radius_m"] + 0.1, spec["outer_radius_m"] - 0.05, n)
        points.append(np.column_stack((spec["center"][0] + radius * np.cos(angle), spec["center"][1] + radius * np.sin(angle),
                                       np.full(n, FLOOR_Z + (index + 1) * rise))))
    return np.vstack(points)


def _cloud(extra: np.ndarray | None = None) -> ProjectCloud:
    points = make_cloud_points(make_plan())
    xyz, cls = points["xyz"], points["cls"]
    if extra is not None:
        xyz, cls = np.vstack((xyz, extra)), np.concatenate((cls, np.full(len(extra), 7, np.uint8)))
    return ProjectCloud(xyz, cls, units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=2.8)


def _ifc(plan: Any, folder: Path) -> Any:
    import ifcopenshell
    from samcloud.bim.core.ifc import write_ifc

    result = write_ifc(build_level_scene(plan), folder / "level.ifc")
    assert not result.incomplete
    return ifcopenshell.open(str(folder / "level.ifc"))


def _mesh_volume(model: Any, product: Any) -> float:
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    shape = ifcopenshell.geom.create_shape(settings, product)
    v = np.asarray(shape.geometry.verts).reshape(-1, 3)
    f = np.asarray(shape.geometry.faces).reshape(-1, 3)
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0)


@pytest.mark.parametrize("spec, kind", [(SPIRAL, "SPIRAL_STAIR"), (CURVED, "CURVED_RUN_STAIR")])
def test_a_round_stair_stands_in_ifc_and_dxf(spec: dict[str, Any], kind: str, tmp_path: Path) -> None:
    base = make_plan()
    proposal = Proposal(base)
    proposal.apply(EditOp("add_stair", None, copy.deepcopy(spec)), cloud=_cloud(_treads(spec)))
    stair = proposal.plan.stairs[0]
    assert len(stair["treads"]) == 15 and stair["confidence"] == 1.0
    model = _ifc(proposal.plan, tmp_path)
    [product] = model.by_type("IfcStair")
    [flight] = model.by_type("IfcStairFlight")
    assert product.PredefinedType == kind and flight.NumberOfRisers == 16
    assert len(flight.Representation.Representations[0].Items) == 15
    plan_area = sum(Polygon(ring).area for ring in stair["treads"])
    assert _mesh_volume(model, flight) == pytest.approx(plan_area * (2.8 / 16 + 0.15), rel=0.08)
    assert len(model.by_type("IfcRailing")) == len(spec["railings"])
    result = make_result(base)
    for drawing in (apply_dxf_patch(result, base, proposal.plan, proposal.changes), sync_result_with_plan(result, proposal.plan)[0]):
        entities = drawing.layers["A-STAI"]
        closed = [entity for entity in entities if entity.get("closed")]
        assert len(closed) == 15 and sum(bool(entity.get("_railing")) for entity in entities) == len(spec["railings"])
        assert sum(Polygon(entity["points"]).area for entity in closed) == pytest.approx(plan_area, abs=0.01)


def test_a_straight_stair_becomes_round_and_survives_a_recompute(tmp_path: Path) -> None:
    from samcloud.assistant.paths import result_cache_dir
    from samcloud.bim.plan_model import save_plan_model

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    straight = Proposal(domain.load_base())
    straight.apply(EditOp("add_stair", None, {"shape": "straight", "start": [6.0, 0.3], "direction_deg": 90.0, "width_m": 1.0, "tread_depth_m": 0.17,
                                              "riser_count": 16, "to_m": 2.8}))
    detected = copy.deepcopy(straight.plan)  # as the detection writes it
    detected.source.pop("stairs_edited")
    detected.stairs[0].pop("evidence")
    detected.stairs[0]["waist_m"] = 0.2
    save_plan_model(detected, result_cache_dir(project, LEVEL_ID))
    proposal = Proposal(copy.deepcopy(detected))
    proposal.apply(EditOp("set_stair", "S001", copy.deepcopy(CURVED)))
    proposal.apply(EditOp("add_stair", None, {**copy.deepcopy(SPIRAL), "center": [2.0, 2.5]}))
    History.load(project, LEVEL_ID, domain.history_backend()).accept(proposal, prompt="x", provider="fake", model="m")

    again = copy.deepcopy(detected)  # a new run: other id, a few centimetres away
    again.stairs[0]["id"] = "S007"
    again.stairs[0]["footprint"] = [[x + 0.03, y] for x, y in again.stairs[0]["footprint"]]
    save_plan_model(again, result_cache_dir(project, LEVEL_ID))
    report = History.load(project, LEVEL_ID, domain.history_backend()).ensure_applied()
    assert not report.stale
    plan = domain.load_base()
    shapes = {stair["id"]: stair for stair in plan.stairs}
    assert set(shapes) == {"S007", "S008"} and all(stair["shape"] == "curved" for stair in shapes.values())
    assert shapes["S007"]["waist_m"] == 0.2 and plan.source["stairs_edited"]


def test_a_winding_stair_with_a_round_landing(tmp_path: Path) -> None:
    lower = [[[5.0 + k * 0.25, 1.0], [5.25 + k * 0.25, 1.0], [5.25 + k * 0.25, 2.0], [5.0 + k * 0.25, 2.0]] for k in range(6)]
    corner = [sector((6.5, 2.0), 0.02, 1.0, -90.0 + k * 30.0, 30.0) for k in range(3)]
    upper = [[[6.5, 2.0 + k * 0.25], [7.5, 2.0 + k * 0.25], [7.5, 2.25 + k * 0.25], [6.5, 2.25 + k * 0.25]] for k in range(6)]
    treads = [*lower, *corner, *upper]
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_stair", None, {"shape": "free", "treads": treads, "to_m": 2.8,
                                              "landing": {"z_m": 2.8, "center": [7.0, 3.6], "radius_m": 0.5},
                                              "railings": [{"side": "well", "height_m": 1.0, "path": [[5.1, 1.95], [6.4, 1.95], [6.55, 3.4]]}]}))
    model = _ifc(proposal.plan, tmp_path)
    assert model.by_type("IfcStairFlight")[0].NumberOfRisers == 16
    [landing] = [slab for slab in model.by_type("IfcSlab") if slab.PredefinedType == "LANDING"]
    assert _mesh_volume(model, landing) == pytest.approx(math.pi * 0.25 * 0.15, rel=0.05)
    assert len(model.by_type("IfcRailing")) == 1


@pytest.mark.parametrize("change, word", [
    ({"to_m": 1.5, "riser_count": 9}, "in the air"), ({"from_m": 0.9, "riser_count": 11}, "in the air"), ({"riser_count": 40}, "per riser"), ({"center": [20.0, 3.0]}, "outside the building"),
    ({"outer_radius_m": 0.2}, "outer_radius_m"), ({"sweep_deg": 1000.0, "riser_count": 16}, "head room"),
    ({"landing": {"z_m": 2.8, "center": [1.0, 1.0], "radius_m": 0.5}}, "does not touch"),
    ({"shape": "free", "treads": [[[5, 1], [6, 1], [6, 2], [5, 2]], [[7, 1], [7.5, 1], [7.5, 2], [7, 2]]] * 7 + [[[5, 1], [6, 1], [6, 2], [5, 2]]]}, "touch"),
    ({"shape": "free", "treads": [[[5, 1], [6, 2], [6, 1], [5, 2]]] * 15}, "simple outline"),
])
def test_impossible_stairs_are_refused(change: dict[str, Any], word: str) -> None:
    proposal = Proposal(make_plan())
    with pytest.raises(EditError, match=word):
        proposal.apply(EditOp("add_stair", None, {**copy.deepcopy(SPIRAL), **change}))
    assert not proposal.plan.stairs


def test_a_stair_the_scan_does_not_show_is_refused_and_a_scanned_one_is_not_deleted() -> None:
    proposal = Proposal(make_plan())
    with pytest.raises(EditError, match="of 15 treads"):
        proposal.apply(EditOp("add_stair", None, copy.deepcopy(SPIRAL)), cloud=_cloud())
    cloud = _cloud(_treads(SPIRAL, 200))
    proposal.apply(EditOp("add_stair", None, copy.deepcopy(SPIRAL)), cloud=cloud)
    guarded = Proposal(proposal.plan)
    guarded.visible_cloud = lambda: cloud
    with pytest.raises(EditError, match="visible in the scan"):
        guarded.apply(EditOp("delete_stair", "S001", {}))
    guarded.visible_cloud = _cloud
    guarded.apply(EditOp("delete_stair", "S001", {}))
    drawing = sync_result_with_plan(make_result(make_plan()), guarded.plan)[0]
    assert not drawing.layers["A-STAI"]


def _closed(mesh: dict[str, Any]) -> bool:
    vertices = [tuple(np.round(vertex, 6)) for vertex in mesh["vertices"]]
    edges: dict[tuple[Any, Any], int] = {}
    for face in mesh["faces"]:
        for a, b in zip(face, face[1:] + face[:1]):
            edges[vertices[a], vertices[b]] = edges.get((vertices[a], vertices[b]), 0) + 1
    return all(edges.get((b, a), 0) == count for (a, b), count in edges.items())


def _volume(mesh: dict[str, Any]) -> float:
    v, f = np.asarray(mesh["vertices"]), np.asarray(mesh["faces"])
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0)


def test_leaning_and_bent_bodies_are_closed() -> None:
    wall = {"type": "loft", "outline": [[0, 0], [3, 0], [3, 0.2], [0, 0.2]], "top": [[0, 0.6], [3, 0.6], [3, 0.8], [0, 0.8]], "z": 0, "height": 2.4}
    mesh = body_mesh(compose({"parts": [wall]}))
    assert _closed(mesh) and _volume(mesh) == pytest.approx(3 * 0.2 * 2.4)
    rail = {"type": "sweep", "path": [[0, 0, 0.9], [2, 0, 2.0]], "section": [0.05, 0.05]}
    mesh = body_mesh(compose({"parts": [rail]}))
    assert _closed(mesh) and _volume(mesh) == pytest.approx(2 * 0.05 * 0.05)
    bent = {"type": "arc", "inner_radius": 1.9, "outer_radius": 2.0, "from_deg": 0, "to_deg": 90, "height": 1.0}
    mesh = body_mesh(compose({"parts": [bent, wall]}))  # not convex
    assert _closed(mesh) and _volume(mesh) == pytest.approx(math.pi / 4 * (4 - 3.61) + 1.44, rel=0.01)
    assert body_mesh(compose({"parts": [bent]})) is None  # upright bodies stay solids


def test_a_leaning_wall_reaches_ifc_and_dxf(tmp_path: Path) -> None:
    base = make_plan()
    proposal = Proposal(base)
    proposal.apply(EditOp("add_custom_element", None, {
        "name_de": "Schrägwand", "name_en": "Leaning wall", "category": "building_part", "placement": {"x": 5.0, "y": 3.0, "rotation_deg": 90.0},
        "parts": [{"type": "loft", "outline": [[0, 0], [1.5, 0], [1.5, 0.2], [0, 0.2]], "top": [[0, 0.6], [1.5, 0.6], [1.5, 0.8], [0, 0.8]], "z": 0, "height": 2.4}]}))
    item = proposal.plan.furniture[-1]
    model = _ifc(proposal.plan, tmp_path)
    scene_id = next(e.id for e in build_level_scene(proposal.plan).elements.values() if e.tag == item.id)
    product = next(p for p in model.by_type("IfcProduct") if getattr(p, "Tag", None) == scene_id)
    assert _mesh_volume(model, product) == pytest.approx(1.5 * 0.2 * 2.4, rel=0.01)
    drawing = sync_result_with_plan(make_result(base), proposal.plan)[0]
    assert any(str(entity.get("text", "")).startswith("Schrägwand") for entity in drawing.layers["A-ANNO"])
    before = custom_triangles_of(proposal.plan, item.id)
    proposal.apply(EditOp("move_furniture", item.id, {"dx_m": -0.5, "dy_m": 0.0}))
    after = custom_triangles_of(proposal.plan, item.id)
    assert after == pytest.approx(before - (0.5, 0.0, 0.0))  # the body follows, not only its outline
    with pytest.raises(EditError, match="outside the building"):
        proposal.apply(EditOp("add_custom_element", None, {"name_de": "Kamin", "name_en": "Fireplace", "category": "fixture",
                                                           "placement": {"x": 12.0, "y": 3.0}, "parts": [{"type": "box", "size": [1, 1, 1], "at": [0, 0, 0]}]}))


@pytest.mark.parametrize("part", [{"type": "loft", "outline": [[0, 0], [1, 1], [1, 0], [0, 1]], "top": [[0, 0], [1, 0], [1, 1], [0, 1]], "height": 1},
                                  {"type": "loft", "outline": [[0, 0], [1, 0], [1, 1]], "top": [[0, 0], [1, 0], [1, 1], [0, 1]], "height": 1},
                                  {"type": "arc", "inner_radius": 2.0, "outer_radius": 1.0, "from_deg": 0, "to_deg": 90, "height": 1},
                                  {"type": "arc", "inner_radius": 0.5, "outer_radius": 1.0, "from_deg": 0, "to_deg": 400, "height": 1}])
def test_open_or_crossed_bodies_are_refused(part: dict[str, Any]) -> None:
    with pytest.raises(EditError):
        compose({"parts": [part]})


def test_two_storeys_meet_at_the_round_stair() -> None:
    """The building export stretches the risers to the next floor; the number of treads stays."""
    from samcloud.bim.building_export import _stair_footprint, connect_stairs_to_storeys
    from samcloud.bim.core.model import StairElement

    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_stair", None, copy.deepcopy(CURVED)))
    scene = build_level_scene(proposal.plan)
    [storey] = scene.storeys.values()
    scene.storeys["next"] = storey.model_copy(update={"id": "next", "elevation": storey.elevation + 2.95})
    assert connect_stairs_to_storeys(scene) == 1
    [stair] = [element for element in scene.elements.values() if isinstance(element, StairElement)]
    assert stair.params.step_count == 16 and stair.params.riser_height == pytest.approx(2.95 / 16)
    assert _stair_footprint(stair).area == pytest.approx(math.pi / 4 * 3.0, rel=0.05)
    rails = [element for element in scene.elements.values() if element.evidence.get("stair_id") == stair.id]
    assert all(max(z for *_xy, z in rail.params.axis) == pytest.approx(storey.elevation + 2.95 + 0.9, abs=0.01) for rail in rails)


def _replayed(plan, ops):
    proposal = Proposal(plan)
    for op in ops:
        proposal.apply(op.to_dict(), replay=True)
    return proposal.plan.stairs


def test_a_stair_the_new_computation_finds_itself_is_not_doubled() -> None:
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("add_stair", None, copy.deepcopy(CURVED)), cloud=_cloud(_treads(CURVED)))
    added = proposal.plan.stairs[0]

    def found(change=None):
        plan = make_plan()
        stair = {**copy.deepcopy(added), "id": "S001", "evidence": {}, "width_m": 0.77}
        if change:
            change(stair, plan.units_per_metre)
        plan.stairs = [stair]
        return plan

    stairs = _replayed(found(), proposal.ops)
    assert [stair["id"] for stair in stairs] == ["S001"] and stairs[0]["width_m"] == added["width_m"]  # the edited one stays

    # counter-examples: a stair beside it and the flight of the storey above stay
    def beside(stair, upm):
        stair["footprint"] = [[x + 3 * upm, y] for x, y in stair["footprint"]]

    def above(stair, upm):
        stair["from_z"], stair["to_z"] = stair["to_z"], 2 * stair["to_z"] - stair["from_z"]

    for change in (beside, above):
        assert len(_replayed(found(change), proposal.ops)) == 2

    # the computation found more than the edit added: the whole stair stays, the edit is reported
    def larger(stair, upm):
        x = [p[0] for p in stair["footprint"]]
        y = [p[1] for p in stair["footprint"]]
        stair["footprint"] = [[min(x) - 3 * upm, min(y)], [max(x), min(y)], [max(x), max(y)], [min(x) - 3 * upm, max(y)]]

    with pytest.raises(EditError, match="whole stair S001"):
        _replayed(found(larger), proposal.ops)


def test_a_replacement_beside_the_old_stair_replays_with_its_deletion() -> None:
    old = Proposal(make_plan())
    old.apply(EditOp("add_stair", None, copy.deepcopy(CURVED)))
    base = old.plan
    base.stairs[0]["evidence"] = {}
    proposal = Proposal(copy.deepcopy(base))
    proposal.apply(EditOp("add_stair", None, {**copy.deepcopy(CURVED), "riser_count": CURVED["riser_count"] + 1}))
    proposal.apply(EditOp("delete_stair", "S001", {}))
    stairs = _replayed(copy.deepcopy(base), proposal.ops)
    assert [stair["riser_count"] for stair in stairs] == [CURVED["riser_count"] + 1]
