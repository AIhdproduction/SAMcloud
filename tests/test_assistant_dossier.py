# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Object dossiers of the automatic AI review (G9 / G14 / G15): dossier build + cache, unmodelled clusters,
shape / overlap / DXF measurements, occluded_edge, align_walls_to_line, the outdoor ops (pavement under vehicles, fence
gaps, facade windows, roof parts), the read tools and the review integration.  Synthetic data, fake provider, no network."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import CHAIR_BOX, LEVEL_ID, _wall, make_plan, make_project
from samcloud.assistant.dossier import DossierBuilder, IndoorAdapter, Item, text_form, unmodelled_clusters
from samcloud.assistant.dossier import analysis
from samcloud.assistant.dossier.adapters import Adapter
from samcloud.assistant.dossier.dxfsrc import DxfLinework
from samcloud.assistant.edits import EditError, EditOp, Proposal, find_element


def _indoor(tmp_path: Path) -> tuple[Path, Any, IndoorAdapter]:
    from samcloud.assistant.domains.indoor import IndoorDomain

    project = make_project(tmp_path, with_cloud=True)
    plan = IndoorDomain(project, LEVEL_ID).load_base()
    return project, plan, IndoorAdapter(project, LEVEL_ID, plan)


# ------------------------------------------------------------------------------------------------ build / cache

def test_dossiers_are_built_small_and_cached(tmp_path: Path) -> None:
    project, plan, adapter = _indoor(tmp_path)
    builder = DossierBuilder(adapter, photos=False)
    result = builder.build_all()
    ids = {item.id for item in adapter.items()}
    assert {"W001", "W005", "O001", "F001", "R001"} <= ids and ids <= set(result["dossiers"])
    folder = project / "reports" / "ai_dossiers" / LEVEL_ID / "W001"
    data = json.loads((folder / "dossier.json").read_text(encoding="utf-8"))
    assert (folder / "top.png").read_bytes()[:4] == b"\x89PNG" and (folder / "side.png").is_file()
    for key in ("ifc", "dxf", "fit", "shape", "overlaps", "lines", "photos", "problems", "text", "model"):
        assert key in data
    assert data["fit"]["kind"] == "wall" and data["shape"]["shape"] in ("straight", "oblique", "round")
    assert len(data["text"]) <= 320 and data["text"].startswith("W001 wall")
    size = sum(p.stat().st_size for p in folder.iterdir())
    assert size < 400_000
    assert (project / "reports" / "ai_dossiers" / LEVEL_ID / "index.json").is_file()
    again = DossierBuilder(adapter, photos=False).build_all()
    assert again["stats"]["built"] == 0 and again["stats"]["cached"] >= len(ids)
    # a changed element gets a new dossier, the others stay cached
    proposal = Proposal(plan)
    proposal.apply(EditOp("move_furniture", "F001", {"dx_m": 0.2}))
    moved = DossierBuilder(IndoorAdapter(project, LEVEL_ID, proposal.plan), photos=False).build_all()
    assert 1 <= moved["stats"]["built"] <= 6


def test_time_budget_leaves_dossiers_for_later(tmp_path: Path) -> None:
    import time

    _project, _plan, adapter = _indoor(tmp_path)
    result = DossierBuilder(adapter, photos=True).build_all(deadline=time.monotonic() - 1.0)
    assert result["stats"]["missing"] > 0 and not result["dossiers"]


def test_the_unmodelled_chair_is_a_cluster_with_an_add_call(tmp_path: Path) -> None:
    _project, _plan, adapter = _indoor(tmp_path)
    rows = unmodelled_clusters(adapter)
    x0, x1, y0, y1 = CHAIR_BOX
    hits = [row for row in rows if row["group"] == "object" and row["box"]["x"][0] < x1 and row["box"]["x"][1] > x0
            and row["box"]["y"][0] < y1 and row["box"]["y"][1] > y0]
    assert hits, rows
    chair = hits[0]
    assert chair["id"].startswith("U") and chair["room"] == "R002"
    assert chair["suggested_fix"][0]["tool"] == "add_furniture"
    assert not any(row["box"]["x"][1] < 2.3 and row["box"]["x"][0] > 0.9 and row["box"]["y"][0] > 0.9
                   and row["box"]["y"][1] < 1.9 for row in rows if row["group"] == "object")  # the modelled table is explained


# -------------------------------------------------------------------------------------------- measurements

class _FakeAdapter(Adapter):
    kind = "indoor"

    def __init__(self, xyz: np.ndarray, codes: np.ndarray) -> None:
        super().__init__(Path("."), "level_1", SimpleNamespace(), cloud=object())
        self.xyz, self.codes = xyz, codes

    def points(self, x0, x1, y0, y1, z0=None, z1=None):  # noqa: ANN001, ANN201 - test double
        mask = (self.xyz[:, 0] >= x0) & (self.xyz[:, 0] <= x1) & (self.xyz[:, 1] >= y0) & (self.xyz[:, 1] <= y1)
        if z0 is not None:
            mask &= (self.xyz[:, 2] >= z0) & (self.xyz[:, 2] <= z1)
        return self.xyz[mask], self.codes[mask]

    def class_name(self, code: int) -> str:
        return f"c{code}"

    def object_codes(self, item: Item):  # noqa: ANN201
        return (17,) if item.kind == "furniture" else (2,)

    def lines(self):  # noqa: ANN201
        return None


def test_shape_finds_a_round_table_modelled_as_a_box_and_a_curved_wall() -> None:
    rng = np.random.default_rng(3)
    r = 0.6 * np.sqrt(rng.uniform(0, 1, 4000)) * 0.98
    a = rng.uniform(0, 2 * math.pi, 4000)
    table = np.column_stack([2.03 + r * np.cos(a), 3.07 + r * np.sin(a), rng.uniform(0.70, 0.76, 4000)])
    adapter = _FakeAdapter(table, np.full(len(table), 17))
    box = Item("F009", "furniture", "table", "Tisch", np.asarray([[1.43, 2.47], [2.63, 2.47], [2.63, 3.67], [1.43, 3.67]]), (0.0, 0.76))
    shape = analysis.footprint_shape(adapter, box, 0.0)
    assert shape["shape"] == "round" and abs(shape["points_radius_m"] - 0.6) < 0.08 and "round" in shape["note"]
    s = rng.uniform(0.0, 4.0, 3000)
    curved = np.column_stack([s + 0.013, 0.12 + 0.05 * (1 - ((s - 2.0) / 2.0) ** 2) + rng.normal(0, 0.003, 3000),
                              rng.uniform(0.4, 2.0, 3000)])
    adapter = _FakeAdapter(curved, np.full(len(curved), 2))
    wall = Item("W009", "wall", "wall", "W009", np.asarray([[0, -0.1], [4, -0.1], [4, 0.1], [0, 0.1]], float), (0.0, 2.5),
                axis=np.asarray([[0.0, 0.0], [4.0, 0.0]]), thickness=0.2)
    shape = analysis.axis_shape(adapter, wall, 0.0)
    assert shape["shape"] == "round" and shape["sagitta_m"] >= 0.03
    straight = np.column_stack([s + 0.013, 0.104 + rng.normal(0, 0.003, 3000), rng.uniform(0.4, 2.0, 3000)])
    assert analysis.axis_shape(_FakeAdapter(straight, np.full(3000, 2)), wall, 0.0)["shape"] == "straight"


def test_overlaps_skip_stacked_items_and_dxf_outline_match() -> None:
    def rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)

    base = Item("F1", "furniture", "kitchen_base", "", rect(0.03, 0.02, 2.01, 0.61), (0.0, 0.9))
    top = Item("F2", "furniture", "worktop", "", rect(0.03, 0.02, 2.01, 0.63), (0.9, 0.94))
    bar = Item("F3", "furniture", "bar_top", "", rect(1.02, 0.01, 2.51, 0.58), (0.0, 1.1))
    rows = analysis.overlaps(base, [top, bar])
    assert [row["id"] for row in rows] == ["F3"] and rows[0]["share"] > 0.5
    adapter = _FakeAdapter(np.zeros((0, 3)), np.zeros(0, int))
    ring = np.vstack([base.ring, base.ring[:1]])
    lines = DxfLinework(np.stack([ring[:-1], ring[1:]], axis=1), np.zeros(4, np.int64), ["A-FURN"], [(1.0, 0.3, "Unterschrank", "A-ANNO")])
    summary = analysis.dxf_summary(adapter, base, lines)
    assert summary["outline_match"] == 1.0 and summary["texts"] == ["Unterschrank"] and summary["layers"] == {"A-FURN": 4}
    half = DxfLinework(np.stack([ring[:2], ring[1:3]], axis=1), np.zeros(2, np.int64), ["A-FURN"], [])
    assert analysis.dxf_summary(adapter, base, half)["outline_match"] < 0.75
    dossier = {"id": "F1", "kind": "furniture", "type": "kitchen_base", "fit": {}, "overlaps": rows,
               "dxf": {"available": True, "outline_match": 0.4}, "ifc": {"in_ifc": True}, "shape": {}}
    from samcloud.assistant.dossier import problems_of

    dossier["problems"] = problems_of(dossier)
    assert any("overlaps F3" in p for p in dossier["problems"]) and any("DXF" in p for p in dossier["problems"])
    assert "! " in text_form(dossier)


# ------------------------------------------------------------------------------------- occluded edge + align

def _facade_case() -> tuple[Any, Any]:
    """South facade of three exterior pieces: W1 / W3 inner face at y 0.15, W2 behind a curtain 0.2 m too far inside."""
    from samcloud.assistant.pointcloud import ProjectCloud
    from samcloud.bim.plan_model import BuildingPlan, PlanRoom

    walls = [_wall("W1", (0.0, 0.0), (3.0, 0.0), 0.30, "exterior"), _wall("W2", (3.0, 0.2), (5.0, 0.2), 0.30, "exterior"),
             _wall("W3", (5.0, 0.0), (8.0, 0.0), 0.30, "exterior")]
    room = PlanRoom("R001", "Wohnen", {"exterior": [[0.15, 0.35], [7.85, 0.35], [7.85, 4.85], [0.15, 4.85]], "holes": []}, 34.0, [4.0, 2.5])
    plan = BuildingPlan(project_name="synthetic", level_id="level_1", level_name="EG", units_per_metre=1.0,
                        frame={"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()}, floor_z=0.0,
                        ceiling_z=2.5, walls=walls, rooms=[room], openings=[], furniture=[], wall_bodies=[], source={})
    rng = np.random.default_rng(5)
    parts, codes = [], []
    gx, gy = np.meshgrid(np.arange(0.07, 8.0, 0.04), np.arange(0.153, 2.0, 0.04))
    floor = np.column_stack([gx.ravel(), gy.ravel(), rng.uniform(0.0, 0.02, gx.size)])
    behind = (floor[:, 0] > 3.0) & (floor[:, 0] < 5.0) & (floor[:, 1] < 0.42)  # the curtain hides the floor there
    parts.append(floor[~behind])
    codes.append(np.full(int((~behind).sum()), 4))
    n = 3000
    curtain = np.column_stack([rng.uniform(3.0, 5.0, n), 0.42 + rng.normal(0, 0.01, n), rng.uniform(0.05, 2.3, n)])
    parts.append(curtain)
    codes.append(np.zeros(n, int))
    glass = np.column_stack([rng.uniform(3.2, 4.8, 800), 0.13 + rng.normal(0, 0.004, 800), rng.uniform(0.9, 1.9, 800)])
    parts.append(glass)
    codes.append(np.full(800, 6))
    xyz = np.vstack(parts)
    cloud = ProjectCloud(xyz, np.concatenate(codes).astype(np.uint8), units_per_metre=1.0, floor_z=0.0, ceiling_z=2.5)
    return plan, cloud


def test_occluded_edge_puts_a_hidden_face_on_the_facade_and_align_moves_it() -> None:
    from samcloud.assistant.dossier.occluded import occluded_edge_indoor

    plan, cloud = _facade_case()
    adapter = IndoorAdapter(Path("."), "level_1", plan, cloud=cloud)
    adapter._lines = {}  # no 3D lines in this case
    result = occluded_edge_indoor(adapter, "W2")
    fix = result["suggested_fix"][0]
    assert fix["tool"] == "align_walls_to_line" and fix["target"] == "W2"
    assert all(abs(point[1] - 0.15) <= 0.03 for point in fix["line"]), fix
    # the visible neighbours are confirmed (no fix)
    assert "suggested_fix" not in occluded_edge_indoor(adapter, "W1")
    proposal = Proposal(plan)
    proposal.apply(EditOp("align_walls_to_line", fix["target"], {"line": fix["line"], "face": fix["face"]}))
    wall = find_element(proposal.plan, "W2")[1]
    faces = sorted(np.mean(np.asarray(face), axis=0)[1] for face in (wall.face_a, wall.face_b))
    assert abs(faces[1] - 0.15) < 0.03 and abs(wall.thickness_m - 0.30) < 1e-9


def test_align_walls_to_line_refuses_to_swallow_a_joining_wall() -> None:
    from assistant_synthetic import _wall

    plan = make_plan()
    plan.walls.append(_wall("W006", (4.0, 1.0), (4.4, 1.0), 0.10, "interior"))  # a short stub on the moved wall
    line = [[4.75, 0.0], [4.75 + 5.0 * math.sin(math.radians(3.0)), 5.0]]
    with pytest.raises(EditError, match="W006"):
        Proposal(plan).apply(EditOp("align_walls_to_line", "W005", {"line": line, "face": "a", "max_angle_deg": 5.0}))


def test_walls_joining_a_turned_wall_end_at_their_own_side_of_it() -> None:
    from assistant_synthetic import _wall

    line = [[4.25, 0.0], [4.25 + 5.0 * math.sin(math.radians(3.0)), 5.0]]
    for face in ("a", "b"):
        plan = make_plan()
        plan.walls.append(_wall("W006", (1.0, 1.0), (3.9, 1.0), 0.10, "interior"))
        plan.walls.append(_wall("W007", (4.1, 1.0), (7.0, 1.0), 0.10, "interior"))
        proposal = Proposal(plan)
        proposal.apply(EditOp("align_walls_to_line", "W005", {"line": line, "face": face, "max_angle_deg": 5.0}))
        wall = find_element(proposal.plan, "W005")[1]
        sides = []
        for wall_face in (wall.face_a, wall.face_b):
            (x0, y0), (x1, y1) = wall_face[0][:2], wall_face[-1][:2]
            sides.append(x0 + (1.0 - y0) * (x1 - x0) / (y1 - y0))
        left, right = find_element(proposal.plan, "W006")[1].centreline, find_element(proposal.plan, "W007")[1].centreline
        assert abs(max(point[0] for point in left) - min(sides)) < 0.01
        assert abs(min(point[0] for point in right) - max(sides)) < 0.01


def test_align_walls_to_line_turns_a_wall_and_its_door(tmp_path: Path) -> None:
    plan = make_plan()
    line = [[4.25, 0.0], [4.25 + 5.0 * math.sin(math.radians(3.0)), 5.0]]
    proposal = Proposal(plan)
    proposal.apply(EditOp("align_walls_to_line", "W005", {"line": line, "face": "a", "max_angle_deg": 5.0}))
    wall = find_element(proposal.plan, "W005")[1]
    p0, p1 = np.asarray(wall.centreline[0]), np.asarray(wall.centreline[1])
    angle = math.degrees(math.atan2(p1[0] - p0[0], p1[1] - p0[1]))
    assert abs(abs(angle) - 3.0) < 0.2 and abs(wall.thickness_m - 0.2) < 1e-9
    door = find_element(proposal.plan, "O001")[1]
    assert abs(math.cos(door.axis_angle - math.atan2(p1[1] - p0[1], p1[0] - p0[0]))) > 0.9999  # the door turned with it
    with pytest.raises(EditError):
        Proposal(plan).apply(EditOp("align_walls_to_line", "W005", {"line": [[4.0, 0.0], [6.0, 5.0]]}))  # 21 deg
    with pytest.raises(EditError):
        Proposal(plan).apply(EditOp("align_walls_to_line", "W005", {"line": [[6.5, 0.0], [6.5, 5.0]]}))  # 2.4 m away
    shifted = Proposal(plan)
    shifted.apply(EditOp("align_walls_to_line", "W001", {"line": [[0.0, 0.25], [8.0, 0.25]], "face": "room"}))
    w1 = find_element(shifted.plan, "W001")[1]
    assert abs(max(np.mean(np.asarray(f), axis=0)[1] for f in (w1.face_a, w1.face_b)) - 0.25) < 1e-6
    assert abs(find_element(shifted.plan, "O002")[1].center[1] - 0.10) < 1e-6  # the window follows (+0.10 m)


# -------------------------------------------------------------------------------------------- outdoor ops

@pytest.fixture()
def outdoor(tmp_path: Path) -> Any:
    from assistant_outdoor_synthetic import copy_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain

    domain = OutdoorDomain(copy_project(tmp_path), "site", mode="outdoor")
    domain.protect_visible = False  # these tests edit freely, like the user in the chat
    return domain, domain.load_base()


def _first(scene: Any, kind: str) -> Any:
    from samcloud.assistant.domains.outdoor_edits import kind_of

    return next(element for element in scene.elements.values() if kind_of(element) == kind)


def test_outdoor_dossier_ops_are_full_tier_tools(outdoor: Any) -> None:
    domain, _scene = outdoor
    names = {tool.name for tool in domain.tools("full")}
    assert {"fill_pavement_under", "close_fence_gap", "add_window", "set_roof_part", "object_dossier",
            "unmodelled_clusters", "lines_near", "occluded_edge", "best_photos"} <= names
    assert "fill_pavement_under" not in {tool.name for tool in domain.tools("elements")}


def test_fill_pavement_under_extends_the_road(outdoor: Any) -> None:
    from assistant_outdoor_synthetic import lv95
    from samcloud.assistant.domains.outdoor_edits import mesh_footprint

    domain, scene = outdoor
    road = _first(scene, "pavement")
    before = mesh_footprint(road).area
    ring = [list(lv95(x, y)) for x, y in ((10.13, 4.07), (14.41, 4.07), (14.41, 7.93), (10.13, 7.93))]
    proposal = domain.new_proposal(scene)
    changes = proposal.apply({"op": "fill_pavement_under", "target": None, "params": {"polygon": ring}})
    assert changes and changes[0].element_id == road.id
    after = mesh_footprint(proposal.plan.elements[road.id]).area
    assert after > before + 4.0
    stored = proposal.ops[-1].params
    assert stored["_polygon"].startswith("POLYGON") and stored["pavement"] == road.id
    with pytest.raises(EditError):  # inside the road: nothing to fill
        domain.new_proposal(scene).apply({"op": "fill_pavement_under", "target": None,
                                           "params": {"point": dict(zip(("e", "n"), lv95(20.31, 2.07))), "radius_m": 1.0}})


def test_close_fence_gap_brings_the_bottom_to_the_terrain(outdoor: Any) -> None:
    from samcloud.assistant.domains.outdoor_scene import origin_offset

    domain, scene = outdoor
    fence = _first(scene, "fence")
    proposal = domain.new_proposal(scene)
    with pytest.raises(EditError):
        proposal.apply({"op": "close_fence_gap", "target": fence.id, "params": {}})  # already on the terrain, no gap
    base = float(np.median(np.asarray(fence.params.axis)[:, 2]) - fence.params.height + origin_offset(scene)[2] + 0.4)
    proposal.apply({"op": "set_fence_base", "target": fence.id, "params": {"base_z": base}})
    proposal.apply({"op": "close_fence_gap", "target": fence.id, "params": {"step_m": 1.0}})
    closed = proposal.plan.elements[fence.id]
    from assistant_outdoor_synthetic import terrain_z

    axis = np.asarray(closed.params.axis)
    assert len(axis) > len(fence.params.axis)
    assert np.allclose(np.asarray(closed.params.bottom_z), terrain_z(axis[:, 0], axis[:, 1]), atol=0.08)


def test_add_window_and_roof_part_on_a_building(outdoor: Any) -> None:
    from assistant_outdoor_synthetic import BUILDING, lv95
    from samcloud.assistant.domains.outdoor_edits import building_heights

    domain, scene = outdoor
    building = _first(scene, "building")
    x0, y0, x1, y1 = BUILDING
    proposal = domain.new_proposal(scene)
    start, end = lv95(x0 + 1.03, y0 + 0.02), lv95(x0 + 2.27, y0 - 0.03)
    proposal.apply({"op": "add_window", "target": building.id,
                    "params": {"start": {"e": start[0], "n": start[1]}, "end": {"e": end[0], "n": end[1]}, "sill_m": 1.0, "height_m": 1.2}})
    from samcloud.outdoor_model.buildings import facade_window_records  # one structure: host wall + opening + IfcWindow

    windows = [w for w in facade_window_records(proposal.plan.elements.values()) if w["building_id"] == building.id]
    assert len(windows) == 1 and abs(math.dist(windows[0]["p0"], windows[0]["p1"]) - 1.24) < 0.05
    with pytest.raises(EditError):  # the same place again overlaps
        proposal.apply({"op": "add_window", "target": building.id,
                        "params": {"start": {"e": start[0], "n": start[1]}, "end": {"e": end[0], "n": end[1]}, "sill_m": 1.0}})
    with pytest.raises(EditError):  # in the middle of the building: not on a facade
        middle = lv95((x0 + x1) / 2, (y0 + y1) / 2)
        proposal.apply({"op": "add_window", "target": building.id, "params": {"start": {"e": middle[0], "n": middle[1]},
                                                                              "end": {"e": middle[0] + 1.0, "n": middle[1]}}})
    top_before = building_heights(proposal.plan.elements[building.id])["ridge"]
    proposal.apply({"op": "set_roof_part", "target": building.id,
                    "params": {"polygon": [list(lv95(x0 - 1, y0 - 1)), list(lv95(x1 + 1, y0 - 1)), list(lv95(x1 + 1, y1 + 1)), list(lv95(x0 - 1, y1 + 1))],
                               "dz_m": 0.5}})
    assert abs(building_heights(proposal.plan.elements[building.id])["ridge"] - top_before - 0.5) < 1e-6


# --------------------------------------------------------------------------------------------- tools + review

def test_object_dossier_tool_returns_text_and_pictures(tmp_path: Path) -> None:
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.review_tools_dossier import dossier_read_tools

    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    names = {tool.name for tool in domain.tools("full")}
    assert {"object_dossier", "unmodelled_clusters", "lines_near", "occluded_edge", "best_photos", "align_walls_to_line"} <= names
    ctx = domain.tool_context(domain.load_base(), tier="full", images_allowed=True)
    tools = {tool.name: tool for tool in dossier_read_tools("indoor")}
    result = tools["object_dossier"].handler(ctx, None, {"element_id": "F001", "max_images": 2})
    data = json.loads(result.content)
    assert data["id"] == "F001" and data["text"].startswith("F001") and len(result.images) == 2
    assert result.images[0][:4] == b"\x89PNG"
    clusters = json.loads(tools["unmodelled_clusters"].handler(ctx, None, {}).content)
    assert clusters["count"] >= 1
    cluster = json.loads(tools["object_dossier"].handler(ctx, None, {"element_id": clusters["clusters"][0]["id"], "max_images": 0}).content)
    assert cluster["kind"] == "cluster" and cluster["problems"]
    occluded = json.loads(tools["occluded_edge"].handler(ctx, None, {"wall_id": "W001"}).content)
    assert occluded["id"] == "W001" and "faces" in occluded
    blind = domain.tool_context(domain.load_base(), tier="full", images_allowed=False)
    assert not tools["object_dossier"].handler(blind, None, {"element_id": "F001"}).images


def test_prompts_carry_the_dossier_workflow_and_the_cluster_turn() -> None:
    from samcloud.assistant import prompts, prompts_review

    system = prompts_review.review_system("indoor", "en", goal="")
    assert "OBJECT DOSSIER" in system and "object_dossier" in system and "align_walls_to_line" in system
    outdoor = prompts_review.review_system("outdoor", "de", goal="")
    assert "OBJEKT-DOSSIER" in outdoor and "fill_pavement_under" in outdoor and "null Änderungen" in outdoor
    rows = [{"id": f"U{i:03d}", "group": "object", "points": 900 - i, "box": {"x": [0, 1], "y": [0, 1], "z": [0, 1]},
             "note": "x" * 50, "nearest": {"id": "F001", "distance_m": 0.1}} for i in range(1, 31)]
    lean = prompts.review_cluster_prompt(rows, kind="indoor", lean=True)
    full = prompts.review_cluster_prompt(rows, kind="indoor", lean=False)
    assert "UNMODELLED CLUSTERS" in lean and "(10 of 30)" in lean and "(25 of 30)" in full and len(lean) < len(full)


def test_review_run_builds_dossiers_and_asks_about_clusters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import review
    from samcloud.assistant.settings import AssistantSettings
    from test_assistant_agent import FakeProvider, say

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    project = make_project(tmp_path, with_cloud=True)
    empty = say('REVIEW {"elements": [], "suggestions": []}')

    class Always(FakeProvider):
        def chat(self, messages: Any, tools: Any, **kwargs: Any) -> Any:
            if not self.script:
                self.script = [empty]
            return super().chat(messages, tools, **kwargs)

    provider = Always([])
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    settings = AssistantSettings(enabled=True, auto_review=True, provider="openai", model="fake-model",
                                 cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0, review_batch_size=20)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings,
                               creds={"openai_api_key": "sk-test-DUMMY-0000"}, logger=lambda _line: None)
    assert report.status in ("ok", "no_changes"), report.reason
    assert any(note.startswith("dossiers:") for note in report.notes), report.notes
    assert (project / "reports" / "ai_dossiers" / LEVEL_ID / "W001" / "dossier.json").is_file()
    prompts_seen = [m.content for request in provider.requests for m in request if m.role == "user"]
    assert any('"dossier":"W001 wall' in text or '"dossier": "W001 wall' in text for text in prompts_seen)
    assert any("UNMODELLED CLUSTERS" in text for text in prompts_seen)


def test_quality_findings_reach_the_dossier(tmp_path: Path) -> None:
    from samcloud.assistant.dossier.build import quality_findings

    check = SimpleNamespace(id="indoor.facade_alignment", details="2 pieces off the facade", element_ids=["W001", "W005"],
                            metrics={"findings": [{"ids": ["W001"], "kind": "offset", "text": "W001 0.21 m inside the facade"}]})
    card = SimpleNamespace(failing=lambda: [check])
    found = quality_findings(card)
    assert found["W001"] == ["indoor.facade_alignment: W001 0.21 m inside the facade"]
    assert found["W005"][0].startswith("indoor.facade_alignment: 2 pieces")
    _project, _plan, adapter = _indoor(tmp_path)
    dossier = DossierBuilder(adapter, photos=False, quality=found).build(adapter.item("W001"))
    assert dossier["quality"] and dossier["problems"][0].startswith("quality check indoor.facade_alignment")


def test_measured_fence_bridge_replays_only_with_matching_endpoints(outdoor):
    from assistant_outdoor_synthetic import terrain_z
    from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

    domain, scene = outdoor
    original = _first(scene, "fence")
    for name, ends in ((original.id, (9, 13)), ("fence-extra", (23, 27))):
        bottom = [float(terrain_z(38, y)) for y in ends]
        axis = [(38.0, float(y), z + 1.2) for y, z in zip(ends, bottom)]
        params = original.params.model_copy(update={"bottom_z": bottom, "axis": axis})
        scene.elements[name] = original.model_copy(update={"id": name, "params": params})
    y = np.arange(13.01, 23.0, 0.04)
    xyz = np.column_stack((y * 0 + 38, y, terrain_z(38, y) + 1.2))
    proposal = domain.new_proposal(scene)
    op = {"op": "close_fence_gap", "target": original.id, "params": {"other": "fence-extra"}}
    with pytest.raises(EditError):
        proposal.apply(op)
    proposal.apply(op, cloud=OutdoorCloud(xyz, np.full(len(xyz), 77)))
    assert "fence-extra" not in proposal.plan.elements
    stored = proposal.ops[0]
    with pytest.raises(EditError):
        domain.new_proposal(scene).apply(stored)
    domain.new_proposal(scene).apply(stored, replay=True)
    stored.params["_measured_span"][0][1] += 1
    with pytest.raises(EditError):
        domain.new_proposal(scene).apply(stored, replay=True)


def test_site_wall_height_delta_is_relative_to_the_median_height_of_the_details(outdoor: Any) -> None:
    from samcloud.assistant.domains.outdoor_edits import element_height

    domain, scene = outdoor
    wall = _first(scene, "site_wall")
    top = [float(base) + height for base, height in zip(wall.params.base_z_axis, (1.0, 1.0, 2.0))]
    wall = wall.model_copy(update={"params": wall.params.model_copy(update={"top_z_axis": top})})
    scene.elements[wall.id] = wall
    assert element_height(wall) == pytest.approx(1.0)  # the median, not top_z - base_z
    proposal = domain.new_proposal(scene)
    proposal.apply({"op": "set_site_wall", "target": wall.id, "params": {"height_delta": 0.5}})
    assert element_height(proposal.plan.elements[wall.id]) == pytest.approx(1.5)


def test_close_fence_gap_raises_a_buried_bottom_and_fill_pavement_explains_a_refusal(outdoor: Any) -> None:
    from samcloud.assistant.domains.outdoor_scene import origin_offset
    from assistant_outdoor_synthetic import lv95, terrain_z

    domain, scene = outdoor
    fence = _first(scene, "fence")
    proposal = domain.new_proposal(scene)
    base = float(np.median(np.asarray(fence.params.axis)[:, 2]) - fence.params.height + origin_offset(scene)[2] - 0.3)
    proposal.apply({"op": "set_fence_base", "target": fence.id, "params": {"base_z": base}})
    buried = proposal.plan.elements[fence.id]
    assert np.all(np.asarray(buried.params.bottom_z) < terrain_z(*np.asarray(buried.params.axis)[:, :2].T) - 0.2)
    proposal.apply({"op": "close_fence_gap", "target": fence.id, "params": {"step_m": 1.0}})
    axis = np.asarray(proposal.plan.elements[fence.id].params.axis)
    assert np.allclose(np.asarray(proposal.plan.elements[fence.id].params.bottom_z), terrain_z(axis[:, 0], axis[:, 1]), atol=0.08)
    with pytest.raises(EditError, match="Do not add a second surface"):
        domain.new_proposal(scene).apply({"op": "fill_pavement_under", "target": None,
                                          "params": {"point": dict(zip(("e", "n"), lv95(20.31, 2.07))), "radius_m": 1.0}})


# --------------------------------------------------------------------------------------------- splats & cleanup

def _tiny_jpg(color: int = 120) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", np.full((32, 32, 3), color, dtype=np.uint8))
    assert ok
    return bytes(buf)


def test_splats_draw_returns_none_when_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import splat_view
    from samcloud.assistant.dossier import splats

    _project, _plan, adapter = _indoor(tmp_path)
    items = [adapter.item("F001")]

    assert splat_view.RENDER_LOCK.acquire(blocking=False)
    try:
        assert splats.draw(adapter, items, None, lambda img: b"x") is None
    finally:
        splat_view.RENDER_LOCK.release()

    monkeypatch.setattr(splat_view, "_gpu_busy", lambda: True)
    assert splats.draw(adapter, items, None, lambda img: b"x") is None
    assert splat_view.RENDER_LOCK.acquire(blocking=False)
    splat_view.RENDER_LOCK.release()


def test_splat_busy_batches_keep_pending_and_do_not_abort_later_batches(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.dossier import build as build_mod, splats

    project, _plan, adapter = _indoor(tmp_path)
    jpg = _tiny_jpg()
    monkeypatch.setattr(splats, "stamp", lambda _p: "stub-stamp")
    monkeypatch.setattr(build_mod, "SPLAT_BATCH_SIZE", 1)

    batch_calls: list[list[str]] = []

    def fake_draw(_adapter: Any, items: list[Item], _deadline: float | None, _encode: Any) -> dict[str, dict[str, bytes]] | None:
        batch_calls.append([item.id for item in items])
        if len(batch_calls) == 1:
            return None
        return {item.id: {"front": jpg} for item in items}

    monkeypatch.setattr(splats, "draw", fake_draw)
    result = DossierBuilder(adapter, photos=True).build_all(clusters=False)

    assert len(batch_calls) == 3
    first_id, *rest_ids = [batch[0] for batch in batch_calls]
    assert result["dossiers"][first_id].get("splat_pending") is True
    assert "splat_tries" not in result["dossiers"][first_id]
    for item_id in rest_ids:
        folder = project / "reports" / "ai_dossiers" / LEVEL_ID / item_id
        assert (folder / "splat_front.jpg").is_file()
        saved = json.loads((folder / "dossier.json").read_text(encoding="utf-8"))
        assert "splat_pending" not in saved and "splat_tries" not in saved


def test_splat_busy_runs_succeed_on_third_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.dossier import splats

    project, _plan, adapter = _indoor(tmp_path)
    jpg = _tiny_jpg()
    monkeypatch.setattr(splats, "stamp", lambda _p: "stub-stamp")

    run_count = 0

    def fake_draw(_adapter: Any, items: list[Item], _deadline: float | None, _encode: Any) -> dict[str, dict[str, bytes]] | None:
        nonlocal run_count
        run_count += 1
        if run_count <= 2:
            return None
        return {item.id: {"front": jpg} for item in items}

    monkeypatch.setattr(splats, "draw", fake_draw)
    DossierBuilder(adapter, photos=True).build_all(ids=["F001"], clusters=False)
    DossierBuilder(adapter, photos=True).build_all(ids=["F001"], clusters=False)

    folder = project / "reports" / "ai_dossiers" / LEVEL_ID / "F001"
    mid = json.loads((folder / "dossier.json").read_text(encoding="utf-8"))
    assert mid.get("splat_pending") is True and "splat_tries" not in mid
    assert not (folder / "splat_front.jpg").is_file()

    DossierBuilder(adapter, photos=True).build_all(ids=["F001"], clusters=False)
    done = json.loads((folder / "dossier.json").read_text(encoding="utf-8"))
    assert (folder / "splat_front.jpg").is_file()
    assert done.get("splats") and "splat_pending" not in done and "splat_tries" not in done


def test_splat_failure_caps_object_dossier_at_two_and_retries_once_per_build_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.dossier import build as build_mod, splats
    from samcloud.assistant.review_tools_dossier import object_dossier

    project, _plan, adapter = _indoor(tmp_path)
    jpg = _tiny_jpg()
    monkeypatch.setattr(splats, "stamp", lambda _p: "stub-stamp")

    draw_calls = 0
    should_succeed = False

    def fake_draw(_adapter: Any, items: list[Item], _deadline: float | None, _encode: Any) -> dict[str, dict[str, bytes]]:
        nonlocal draw_calls
        draw_calls += 1
        if should_succeed:
            return {item.id: {"front": jpg} for item in items}
        return {}

    monkeypatch.setattr(splats, "draw", fake_draw)
    domain = IndoorDomain(project, LEVEL_ID)
    ctx = domain.tool_context(domain.load_base(), tier="full", images_allowed=True)

    for _ in range(4):
        payload, _imgs = object_dossier(ctx, "F001")
        assert "splat_pending" not in payload and "splat_tries" not in payload

    assert draw_calls == 2
    folder = project / "reports" / "ai_dossiers" / LEVEL_ID / "F001"
    saved = json.loads((folder / "dossier.json").read_text(encoding="utf-8"))
    assert saved.get("splat_pending") is True and saved.get("splat_tries") == 2

    DossierBuilder(adapter, photos=True).build_all(ids=["F001"], clusters=False)
    assert draw_calls == 3

    should_succeed = True
    DossierBuilder(adapter, photos=True).build_all(ids=["F001"], clusters=False)
    assert draw_calls == 4
    done = json.loads((folder / "dossier.json").read_text(encoding="utf-8"))
    assert (folder / "splat_front.jpg").is_file()
    assert "splat_pending" not in done and "splat_tries" not in done

    # two consecutive empty non-busy batches abort only this build_all run and warn once
    monkeypatch.setattr(build_mod, "SPLAT_BATCH_SIZE", 1)
    project2 = make_project(tmp_path / "p2", with_cloud=True)
    plan2 = IndoorDomain(project2, LEVEL_ID).load_base()
    adapter2 = IndoorAdapter(project2, LEVEL_ID, plan2)
    empty_batches = 0

    def always_empty(_adapter: Any, items: list[Item], _deadline: float | None, _encode: Any) -> dict[str, dict[str, bytes]]:
        nonlocal empty_batches
        empty_batches += 1
        return {}

    monkeypatch.setattr(splats, "draw", always_empty)
    caplog.clear()
    with caplog.at_level("WARNING", logger=build_mod.__name__):
        DossierBuilder(adapter2, photos=True).build_all(clusters=False)
    assert empty_batches == 2
    assert len([r for r in caplog.records if "skipping remaining batches" in r.message]) == 1


def test_object_dossier_furniture_default_max_images_includes_splat(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.dossier import splats
    from samcloud.assistant.review_tools_dossier import dossier_read_tools, object_dossier

    project = make_project(tmp_path, with_cloud=True)
    jpg1, jpg2, jpg_splat = _tiny_jpg(40), _tiny_jpg(80), _tiny_jpg(160)
    monkeypatch.setattr(IndoorAdapter, "photos", lambda self, item, max_n=2: {
        "images": [jpg1, jpg2][:max_n],
        "views": [{"view": "cam1"}, {"view": "cam2"}][:max_n],
        "coverage": 1.0,
    })
    monkeypatch.setattr(splats, "stamp", lambda _p: "stub-stamp")
    monkeypatch.setattr(splats, "draw", lambda _a, items, _d, _e: {item.id: {"front": jpg_splat} for item in items})

    domain = IndoorDomain(project, LEVEL_ID)
    ctx = domain.tool_context(domain.load_base(), tier="full", images_allowed=True)
    tools = {tool.name: tool for tool in dossier_read_tools("indoor")}

    res_default = tools["object_dossier"].handler(ctx, None, {"element_id": "F001"})
    data_default = json.loads(res_default.content)
    assert len(res_default.images) == 4
    assert data_default["images_sent"] == ["top.png", "side.png", "photo_1.jpg", "splat_front.jpg"]

    payload_3, imgs_3 = object_dossier(ctx, "F001", max_images=3)
    assert len(imgs_3) == 3
    assert payload_3["images_sent"] == ["top.png", "side.png", "photo_1.jpg"]

    payload_5, imgs_5 = object_dossier(ctx, "F001", max_images=5)
    assert len(imgs_5) == 5
    assert payload_5["images_sent"] == ["top.png", "side.png", "photo_1.jpg", "splat_front.jpg", "photo_2.jpg"]

    # without splat, default remains 3
    project_no_splat = make_project(tmp_path / "nosplat", with_cloud=True)
    monkeypatch.setattr(splats, "stamp", lambda _p: None)
    domain_ns = IndoorDomain(project_no_splat, LEVEL_ID)
    ctx_ns = domain_ns.tool_context(domain_ns.load_base(), tier="full", images_allowed=True)
    res_ns = tools["object_dossier"].handler(ctx_ns, None, {"element_id": "F001"})
    assert len(res_ns.images) == 3


def test_remove_left_drawings_cleans_dead_pid_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import tempfile
    from samcloud.assistant import splat_view

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    dead_dir = tmp_path / f"{splat_view.TEMP_PREFIX}99999999_dead"
    alive_dir = tmp_path / f"{splat_view.TEMP_PREFIX}{os.getpid()}_alive"
    legacy_dir = tmp_path / f"{splat_view.TEMP_PREFIX}legacy_old"
    for folder in (dead_dir, alive_dir, legacy_dir):
        folder.mkdir()

    import psutil
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: pid == os.getpid())

    splat_view.remove_left_drawings()
    assert not dead_dir.exists()
    assert alive_dir.exists()
    assert legacy_dir.exists()

    monkeypatch.setattr(tempfile, "gettempdir", lambda: (_ for _ in ()).throw(OSError("boom")))
    splat_view.remove_left_drawings()  # never raises
