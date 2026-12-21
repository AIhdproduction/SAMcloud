# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor: instance repair, furniture out of walls, deviation QA, furniture structure edit, TRELLIS shape probe helper."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.engine.indoor_cleanup.common import Context
from samcloud.engine.indoor_cleanup.config import parse_cleanup
from samcloud.engine.indoor_cleanup.instance_repair import run_instance_repair

NAMES = ['unknown', 'construction material', 'wall', 'ceiling', 'floor', 'door', 'window', 'stairs', 'railing', 'column',
         'beam', 'steel structure', 'pipe', 'cable', 'electrical', 'hvac', 'ceiling equipment', 'furniture', 'appliances',
         'sanitary fixtures']
FURN, FLOOR = NAMES.index("furniture"), NAMES.index("floor")
FINE = ["chair", "table", "coffee table", "nightstand", "shelf", "wardrobe", "desk"]


def _box(lo, hi, step=0.02):
    axes = [np.arange(a, b + 1e-9, step) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    surface = np.zeros(len(grid), bool)
    for k in range(3):
        surface |= np.isclose(grid[:, k], axes[k][0]) | np.isclose(grid[:, k], axes[k][-1])
    return grid[surface]


class Scene:
    def __init__(self):
        self.parts, self.instances = [], []
        floor = np.stack(np.meshgrid(np.arange(-1, 6, 0.05), np.arange(-1, 6, 0.05), indexing="ij"), -1).reshape(-1, 2)
        self.add(np.column_stack((floor, np.zeros(len(floor)))), FLOOR, 0, 0)

    def add(self, xyz, cls, iid, fine):
        self.parts.append((np.asarray(xyz, float), cls, iid, fine))

    def instance(self, iid, label):
        self.instances.append({"id": iid, "class_name": "furniture", "label": label, "bbox_min": [0, 0, 0], "bbox_max": [0, 0, 0]})

    def context(self, shares=None):
        xyz = np.concatenate([p[0] for p in self.parts])
        labels = np.concatenate([np.full(len(p[0]), p[1]) for p in self.parts])
        iid = np.concatenate([np.full(len(p[0]), p[2]) for p in self.parts])
        fine = np.concatenate([np.full(len(p[0]), p[3]) for p in self.parts])
        for inst in self.instances:
            pts = xyz[iid == inst["id"]]
            if len(pts):
                inst["bbox_min"], inst["bbox_max"] = pts.min(0).tolist(), pts.max(0).tolist()
        ctx = Context(xyz, labels, NAMES, instance_id=iid, instances=self.instances, levels=None)
        ctx.shared["fine_terms"] = fine
        ctx.shared["fine_labels"] = FINE
        if shares is not None:
            ctx.shared["person_share"] = shares
        return ctx


def _params(**extra):
    return {**parse_cleanup(None).steps["instance_repair"].params, **extra}


def _chair(x, y):
    return np.concatenate([_box((x, y, 0.42), (x + 0.45, y + 0.45, 0.47)), _box((x, y + 0.40, 0.47), (x + 0.45, y + 0.45, 0.9)),
                           *[_box((x + dx, y + dy, 0.0), (x + dx + 0.03, y + dy + 0.03, 0.42)) for dx in (0, 0.42) for dy in (0, 0.42)]])


def test_two_chairs_in_one_instance_are_split():
    s = Scene()
    s.add(np.concatenate([_chair(0.0, 0.0), _chair(1.0, 0.0)]), FURN, 5, 1)
    s.instance(5, "chair")
    ctx = s.context()
    result = run_instance_repair(ctx, _params())
    assert result.stats["counts"]["split"] == 1
    ids = {inst["id"] for inst in result.instances}
    assert len(ids) == 2 and all(inst["label"] == "chair" for inst in result.instances)
    left = result.instance_id[(ctx.xyz[:, 0] < 0.6) & (ctx.labels == FURN)]
    right = result.instance_id[(ctx.xyz[:, 0] > 0.9) & (ctx.labels == FURN)]
    assert len(set(left)) == 1 and len(set(right)) == 1 and set(left) != set(right)


def test_one_normal_chair_is_not_split():
    s = Scene()
    s.add(_chair(0.0, 0.0), FURN, 5, 1)
    s.instance(5, "chair")
    result = run_instance_repair(s.context(), _params())
    assert not result.stats.get("split")


def test_pieces_of_one_table_merge_but_not_a_lower_table():
    s = Scene()
    s.add(_box((0.0, 0.0, 0.72), (0.8, 0.8, 0.75)), FURN, 1, 2)
    s.add(_box((0.84, 0.0, 0.72), (1.6, 0.8, 0.75)), FURN, 2, 2)
    s.add(_box((1.65, 0.0, 0.40), (2.2, 0.8, 0.43)), FURN, 3, 3)  # coffee table next to it: other height
    for iid, label in ((1, "table"), (2, "desk"), (3, "coffee table")):
        s.instance(iid, label)
    result = run_instance_repair(s.context(), _params())
    merged = result.stats["merged"]
    assert len(merged) == 1 and set([merged[0]["id"], *merged[0]["merged"]]) == {1, 2}
    assert {inst["id"] for inst in result.instances} == {merged[0]["id"], 3}


def test_shelf_top_half_is_completed_to_the_floor():
    s = Scene()
    s.add(_box((0.0, 0.0, 0.9), (0.8, 0.35, 1.8)), FURN, 7, 5)
    s.add(_box((0.0, 0.0, 0.02), (0.8, 0.35, 0.88)), FURN, 0, 5)  # same object, no instance id
    s.instance(7, "shelf")
    ctx = s.context()
    result = run_instance_repair(ctx, _params())
    assert result.stats["completed"][0]["id"] == 7
    lower = (ctx.xyz[:, 2] > 0.05) & (ctx.xyz[:, 2] < 0.85) & (ctx.labels == FURN)
    assert (result.instance_id[lower] == 7).all()


def test_person_instance_is_dropped_and_becomes_unknown():
    s = Scene()
    s.add(_box((2.0, 2.0, 0.0), (2.4, 2.3, 1.0)), FURN, 9, 7)
    s.instance(9, "desk")
    ctx = s.context({9: {"share": 0.8, "views": 3}})
    result = run_instance_repair(ctx, _params())
    assert result.stats["transient"][0]["id"] == 9
    member = ctx.instance_id == 9
    assert (result.instance_id[member] == 0).all() and (result.labels[member] == 0).all()
    assert all(inst["id"] != 9 for inst in result.instances)


def test_weak_person_evidence_keeps_the_instance():
    s = Scene()
    s.add(_box((2.0, 2.0, 0.0), (2.4, 2.3, 1.0)), FURN, 9, 7)
    s.instance(9, "desk")
    result = run_instance_repair(s.context({9: {"share": 0.2, "views": 3}}), _params())
    assert not result.stats.get("transient")


def test_relabel_follows_votes_only_within_the_role_or_broken_size_rule():
    s = Scene()
    s.add(_box((0.0, 0.0, 0.0), (1.0, 0.45, 0.45)), FURN, 1, 3)  # 'nightstand' 1 m long, votes coffee table
    s.add(_box((2.0, 0.0, 0.0), (2.5, 0.4, 0.8)), FURN, 2, 2)  # 'shelf' voted table: other role, size fine -> kept
    s.add(_box((3.5, 0.0, 0.0), (4.3, 0.5, 1.9)), FURN, 3, 6)  # 'shelf' voted wardrobe: same role -> wardrobe
    for iid, label in ((1, "nightstand"), (2, "shelf"), (3, "shelf")):
        s.instance(iid, label)
    result = run_instance_repair(s.context(), _params())
    labels = {inst["id"]: inst["label"] for inst in result.instances}
    assert labels == {1: "coffee table", 2: "shelf", 3: "wardrobe"}


def test_television_on_a_desk_becomes_monitor():
    s = Scene()
    s.add(_box((0.0, 0.0, 0.70), (1.4, 0.7, 0.74)), FURN, 1, 7)
    s.add(_box((0.4, 0.3, 0.76), (0.95, 0.35, 1.10)), FURN, 2, 0)
    s.instance(1, "desk")
    s.instance(2, "television")
    result = run_instance_repair(s.context(), _params())
    assert {inst["id"]: inst["label"] for inst in result.instances}[2] == "monitor"


def test_step_is_registered_after_compactness():
    from samcloud.engine.indoor_cleanup.chain import STEP_ORDER

    assert STEP_ORDER.index("instance_repair") == STEP_ORDER.index("instance_compactness") + 1


# ------------------------------------------------------------------------------------------- furniture out of walls

def _item(ident, ring, **extra):
    base = dict(id=ident, label="Schrank", semantic_label="cabinet", catalogue_kind="", layer="A-FURN", footprint=ring,
                parts=[], solids=[], mesh=None, instance_id=None, z_min=None, z_max=None, default_z_m=None,
                default_height_m=0.8, shape_source="footprint", fit=None, mounting=None)
    base.update(extra)
    return SimpleNamespace(**base)


def test_furniture_reaching_into_a_wall_moves_out_with_its_size():
    from shapely.geometry import box

    from samcloud.ortho.vector.plan_furniture_tidy import FurnitureTidySettings, move_furniture_out_of_walls

    wall = box(-0.2, -1.0, 0.0, 3.0)
    item = _item("F1", [[-0.05, 0.0], [0.55, 0.0], [0.55, 0.4], [-0.05, 0.4]],
                 solids=[{"type": "box", "outline": [[-0.05, 0.0], [0.55, 0.0], [0.55, 0.4], [-0.05, 0.4]], "center": [0.25, 0.2],
                          "z_min": 0.0, "z_max": 0.8}])
    deep = _item("F2", [[-0.19, 1.0], [0.0, 1.0], [0.0, 1.4], [-0.19, 1.4]])
    report: dict = {}
    move_furniture_out_of_walls([item, deep], wall, 1.0, FurnitureTidySettings(), report)
    xs = [p[0] for p in item.footprint]
    assert min(xs) == pytest.approx(0.0, abs=0.01) and max(xs) - min(xs) == pytest.approx(0.6, abs=1e-6)
    assert item.solids[0]["center"][0] == pytest.approx(0.30, abs=0.01)
    assert report["furniture_moved_out_of_walls"][0]["id"] == "F1"
    assert report["furniture_in_walls_left"][0]["id"] == "F2"  # deeper than max_wall_share: left alone, reported


# ------------------------------------------------------------------------------------------------- deviation QA

class _Cloud:
    def __init__(self, xyz, instance):
        self._xyz, self.instance = np.asarray(xyz, float), np.asarray(instance)

    def select(self, box, classes=None):
        x, y = self._xyz[:, 0], self._xyz[:, 1]
        return np.flatnonzero((x >= box["x"][0]) & (x <= box["x"][1]) & (y >= box["y"][0]) & (y <= box["y"][1]))

    def xy_m(self, idx):
        return self._xyz[idx, :2]

    def xyz_m(self, idx):
        return self._xyz[idx]

    def instance_label(self, identifier):
        return ""


def _plan(furniture, walls=()):
    return SimpleNamespace(units_per_metre=1.0, floor_z=0.0, ceiling_z=2.5, furniture=list(furniture), walls=list(walls), wall_bodies=[])


def test_deviation_of_an_exact_box_is_small_and_penetration_is_measured():
    from samcloud.bim.deviation_qa import furniture_deviation

    ring = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]
    item = _item("F1", ring, instance_id=3, z_min=0.0, z_max=0.8)
    cloud = _Cloud(_box((0.0, 0.0, 0.0), (1.0, 0.5, 0.8)), np.full(len(_box((0.0, 0.0, 0.0), (1.0, 0.5, 0.8))), 3))
    wall = SimpleNamespace(id="W1", centreline=[[-0.05, -1.0], [-0.05, 2.0]], thickness_m=0.2, body_id=None)
    rows = furniture_deviation(cloud, _plan([item], [wall]))
    row = rows[0]
    assert row["rmse_m"] < 0.02 and row["p90_m"] < 0.03
    assert row["wall_penetration_m2"] == pytest.approx(0.05 * 0.5, rel=0.05)
    assert row["wall_depth_m"] == pytest.approx(0.05, abs=0.01)
    assert row["floor_gap_m"] == pytest.approx(0.0)


def test_deviation_reports_furniture_overlaps():
    from samcloud.bim.deviation_qa import furniture_deviation

    a = _item("F1", [[0, 0], [1, 0], [1, 1], [0, 1]], z_min=0.0, z_max=0.8)
    b = _item("F2", [[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]], z_min=0.0, z_max=0.8)
    rows = furniture_deviation(_Cloud(np.zeros((0, 3)), np.zeros(0)), _plan([a, b]))
    assert rows[0]["overlaps"][0]["with"] == "F2" and rows[0]["overlaps"][0]["m3"] == pytest.approx(0.2, rel=0.01)


# ----------------------------------------------------------------------------------------- set_furniture_structure

def test_table_structure_has_top_and_four_thin_legs_inside_the_footprint():
    from shapely.geometry import Polygon

    from samcloud.assistant.edits_review_structure import build_structure

    polygon = Polygon([[0, 0], [1.6, 0], [1.6, 0.8], [0, 0.8]])
    solids = build_structure("table", {"top_thickness_m": 0.03, "leg_size_m": 0.04, "leg_count": 4}, polygon, 0.0, 0.75, 1.0)
    roles = [s["role"] for s in solids]
    assert roles.count("top") == 1 and roles.count("leg") == 4
    top = solids[roles.index("top")]
    assert top["z_min"] == pytest.approx(0.72) and top["z_max"] == pytest.approx(0.75)
    for leg in [s for s in solids if s["role"] == "leg"]:
        assert max(leg["dims_m"][:2]) == pytest.approx(0.04, abs=1e-6)
        assert Polygon(leg["outline"]).within(polygon.buffer(1e-6))


def test_chair_and_shelf_structures_and_bad_input():
    from shapely.geometry import Polygon

    from samcloud.assistant.edits import EditError
    from samcloud.assistant.edits_review_structure import build_structure

    polygon = Polygon([[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]])
    chair = build_structure("chair", {"seat_height_m": 0.46, "back_side": "back"}, polygon, 0.0, 0.9, 1.0)
    assert [s["role"] for s in chair].count("leg") == 4 and any(s["role"] == "back" and s["z_max"] == 0.9 for s in chair)
    shelf = build_structure("shelf", {"board_heights_m": [0.4, 0.8, 1.2]}, Polygon([[0, 0], [0.8, 0], [0.8, 0.3], [0, 0.3]]), 0.0, 1.8, 1.0)
    assert [s["role"] for s in shelf].count("board") == 5 and [s["role"] for s in shelf].count("side") == 2
    with pytest.raises(EditError):
        build_structure("sofa", {}, polygon, 0.0, 0.9, 1.0)
    with pytest.raises(EditError):
        build_structure("chair", {"seat_height_m": 0.95}, polygon, 0.0, 0.9, 1.0)


def test_structure_op_is_a_review_op():
    from samcloud.assistant.edits_review import REVIEW_OPS

    assert "set_furniture_structure" in REVIEW_OPS


# ------------------------------------------------------------------------------------------------ shape probe helper

def test_structure_parameters_find_four_legs_and_the_top():
    from samcloud.bim.furniture_helper.params import structure_parameters

    top = _box((-0.8, -0.4, 0.72), (0.8, 0.4, 0.75), 0.01)
    legs = [_box((x, y, 0.0), (x + 0.04, y + 0.04, 0.72), 0.01) for x in (-0.78, 0.74) for y in (-0.38, 0.34)]
    params = structure_parameters(np.concatenate([top, *legs]), kind="table")
    assert params["leg_count"] == 4 and params["leg_thickness_m"] <= 0.06
    assert 0.02 <= params["top_thickness_m"] <= 0.06
    assert params["size_m"][2] == pytest.approx(0.75, abs=0.02) and params["free_below_share"] > 0.8


def test_block_has_no_legs():
    from samcloud.bim.furniture_helper.params import structure_parameters

    params = structure_parameters(_box((0, 0, 0), (1.0, 0.5, 0.75), 0.01), kind="cabinet")
    assert params["leg_count"] == 0


def test_cube_faces_render_one_seamless_view():
    from samcloud.bim.furniture_helper.views import Frame, render
    from samcloud.tools.class_audit.cameras import look_at

    faces, images = [], {}
    for name, target in (("front", (0, 1, 0)), ("right", (1, 0, 0)), ("back", (0, -1, 0)), ("left", (-1, 0, 0)),
                         ("up", (0, 0, 1)), ("down", (0, 0, -1))):
        up = (0, 1, 0) if name in ("up", "down") else (0, 0, 1)
        view = look_at((0, 0, 0), target, up, 90.0, 64, 64, f"{name}/f.jpg")
        faces.append(view)
        images[view.name] = np.full((64, 64, 3), 40 * (len(images) + 1), np.uint8)
    frame = Frame("f.jpg", np.zeros(3), faces)
    camera = look_at((0, 0, 0), (1, 1, -0.3), (0, 0, 1), 70.0, 48, 48)
    image, valid = render(frame, camera, lambda view: images[view.name])
    assert valid.all()
    assert {40, 80} <= set(np.unique(image[..., 0]).tolist())  # straddles front and right faces


def test_trellis_unavailable_without_distro(monkeypatch):
    from samcloud.bim.furniture_helper import trellis

    monkeypatch.setattr(trellis.os, "name", "nt")
    monkeypatch.setattr(trellis, "_run", lambda args, timeout: subprocess.CompletedProcess(args, 0, "Ubuntu\r\n".encode("utf-16-le"), b""))
    ok, reason = trellis.available()
    assert not ok and "SAMcloud-TRELLIS" in reason


def test_trellis_run_parses_meshes_and_rejects_licence_violations(monkeypatch, tmp_path):
    from samcloud.bim.furniture_helper import trellis

    crop = tmp_path / "crop0.png"
    crop.write_bytes(b"x")
    out = tmp_path / "meshes"

    def fake(proof):
        def run(args, timeout):
            out.mkdir(exist_ok=True)
            (out / "crop0_512.ply").write_text("ply")
            lines = [json.dumps({"ok": True, "out": "/mnt/x/meshes/crop0_512.ply"}), "LICENCE-CHECK " + json.dumps(proof)]
            return subprocess.CompletedProcess(args, 0, "\n".join(lines).encode(), b"")
        return run

    clean = {"forbidden_modules_loaded": [], "rembg_code_modules_imported": [], "rembg_model": "None"}
    monkeypatch.setattr(trellis, "_run", fake(clean))
    result = trellis.run_shapes([crop], out)
    assert result["ok"] and [p.name for p in result["meshes"]] == ["crop0_512.ply"] and result["licence"] == clean
    monkeypatch.setattr(trellis, "_run", fake({**clean, "forbidden_modules_loaded": ["nvdiffrast"]}))
    bad = trellis.run_shapes([crop], out)
    assert not bad["ok"] and "licence" in bad["reason"]
    monkeypatch.setattr(trellis, "_run", fake({**clean, "rembg_model": "BiRefNet()"}))
    assert not trellis.run_shapes([crop], out)["ok"]
    wrapper_only = {**clean, "rembg_code_modules_imported": ["trellis2.pipelines.rembg"], "loaded_models": ["shape_slat_decoder"]}
    monkeypatch.setattr(trellis, "_run", fake(wrapper_only))
    assert trellis.run_shapes([crop], out)["ok"]


def test_probe_reports_unavailable_instead_of_raising(tmp_path):
    from samcloud.bim.furniture_helper import probe_object

    result = probe_object(tmp_path, _plan([]), "F404", level_id="level_1")
    assert result["available"] is False and result["reason"]


def test_probe_tool_is_registered_and_capped():
    from samcloud.assistant import review_tools
    from samcloud.assistant.tool_budget import PHOTO_TOOLS

    assert "furniture_shape_probe" in [tool.name for tool in review_tools.review_read_tools()]
    assert "furniture_shape_probe" in PHOTO_TOOLS
    ctx = SimpleNamespace(project=Path("."), level_id="level_1", stats={"shape_probes": review_tools.MAX_SHAPE_PROBES},
                          images_allowed=False, proposal=SimpleNamespace(plan=_plan([])))
    answer = json.loads(review_tools._probe_handler(ctx, None, {"element_id": "F1"}).content)
    assert answer["available"] is False and "at most" in answer["reason"]


# ------------------------------------------------------------------------------------------------ setup component

def _setup_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "tools" / "trellis" / "setup_trellis.py"
    spec = importlib.util.spec_from_file_location("setup_trellis", path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["setup_trellis"] = module  # dataclasses resolve their module while the file runs
    spec.loader.exec_module(module)
    return module


def test_setup_plan_without_wsl_is_a_manual_admin_step():
    setup = _setup_module()
    steps = setup.plan_steps(setup.State(False, False, False), Path("D:/wsl/x"))
    assert len(steps) == 1 and steps[0][1] is None and "wsl --install --no-distribution" in steps[0][0]


def test_setup_plan_imports_distro_then_runs_installer():
    setup = _setup_module()
    steps = setup.plan_steps(setup.State(True, False, False), Path("D:/wsl/x"))
    commands = [command for _, command in steps]
    assert commands[0][0] == "download"
    assert commands[1][:3] == ["wsl.exe", "--import", setup.DISTRO] and commands[1][-2:] == ["--version", "2"]
    assert commands[2][-1].endswith("tools/trellis/install_wsl_trellis.sh")
    assert setup.plan_steps(setup.State(True, True, True), Path("D:/wsl/x")) == []


def test_setup_probe_and_checksum_parsing():
    setup = _setup_module()

    def runner(args, timeout=None):
        if args[1] == "--status":
            return subprocess.CompletedProcess(args, 0, b"", b"")
        if args[1] == "-l":
            return subprocess.CompletedProcess(args, 0, f"Ubuntu\r\n{setup.DISTRO}\r\n".encode("utf-16-le"), b"")
        return subprocess.CompletedProcess(args, 1, b"", b"")

    assert setup.probe(runner) == setup.State(True, True, False)
    sums = f"abc123  other.tar.gz\nDEADBEEF *{setup.ROOTFS_NAME}\n"
    assert setup.expected_sha(sums) == "deadbeef" and setup.expected_sha("x y") is None
    assert "nvdiffrast" not in [line.split()[2] for line in Path(setup.INSTALLER).read_text(encoding="utf-8").splitlines()
                                if line.startswith("pip install") and len(line.split()) > 2]


def test_floating_desk_top_gets_prior_legs_to_the_floor():
    from samcloud.ortho.vector.plan_furniture_tidy import FurnitureTidySettings, add_table_legs

    ring = [[0.0, 0.0], [1.6, 0.0], [1.6, 0.8], [0.0, 0.8]]
    desk = _item("F9", ring, semantic_label="desk", mounting="standing", shape_source="parametric",
                 solids=[{"type": "extrusion", "role": "top", "outline": ring, "z_min": 0.70, "z_max": 0.73}])
    sofa = _item("F8", ring, semantic_label="sofa", solids=[{"type": "box", "role": "base", "outline": ring, "z_min": 0.4, "z_max": 0.5}])
    report: dict = {}
    add_table_legs([desk, sofa], 0.0, 1.0, FurnitureTidySettings(), report)
    legs = [s for s in desk.solids if s["role"] == "leg"]
    assert len(legs) == 4 and all(s["z_min"] == 0.0 and s["part_source"] == "prior" for s in legs)
    assert len(sofa.solids) == 1 and report["table_prior_legs"][0]["id"] == "F9"
    add_table_legs([desk], 0.0, 1.0, FurnitureTidySettings(), report)
    assert len([s for s in desk.solids if s["role"] == "leg"]) == 4  # idempotent


def test_supported_monitor_is_not_floating():
    from samcloud.bim.deviation_qa import _summary, furniture_deviation

    desk = _item("F1", [[0, 0], [1.4, 0], [1.4, 0.7], [0, 0.7]], z_min=0.0, z_max=0.74, semantic_label="desk")
    monitor = _item("F2", [[0.4, 0.3], [0.9, 0.3], [0.9, 0.4], [0.4, 0.4]], z_min=0.74, z_max=1.1, semantic_label="monitor")
    lamp = _item("F3", [[3, 3], [3.2, 3], [3.2, 3.2], [3, 3.2]], z_min=0.5, z_max=0.9, semantic_label="lamp")
    rows = furniture_deviation(_Cloud(np.zeros((0, 3)), np.zeros(0)), _plan([desk, monitor, lamp]))
    by_id = {row["id"]: row for row in rows}
    assert by_id["F2"]["supported_by"] == "F1" and "supported_by" not in by_id["F3"]
    assert _summary(rows, [])["furniture_floating"] == 1


def test_review_overview_carries_the_furniture_deviation_once(monkeypatch):
    from samcloud.assistant import review_tools_visual
    import samcloud.bim.deviation_qa as deviation_qa

    calls = []

    def fake_report(project, level, plan):
        calls.append(level)
        return {"summary": {"furniture_items": 1, "worst_furniture": ["F1"]},
                "furniture": [{"id": "F1", "label": "desk", "rmse_m": 0.2, "p90_m": 0.3, "points": 99}]}

    monkeypatch.setattr(deviation_qa, "deviation_report", fake_report)
    ctx = SimpleNamespace(project=Path("."), level_id="level_1", stats={},
                          proposal=SimpleNamespace(plan=SimpleNamespace(furniture=[object()])))
    first = review_tools_visual._furniture_deviation(ctx)
    assert first["summary"] == {"furniture_items": 1} and first["worst"] == [{"id": "F1", "label": "desk", "rmse_m": 0.2, "p90_m": 0.3}]
    assert review_tools_visual._furniture_deviation(ctx) is first and calls == ["level_1"]
    empty = SimpleNamespace(project=Path("."), level_id="level_1", stats={}, proposal=SimpleNamespace(plan=SimpleNamespace(furniture=[])))
    assert review_tools_visual._furniture_deviation(empty) is None


# ------------------------------------------------------------------------------------------------ Round 2 (indoor)

def test_small_split_remnant_stays_with_the_chair():
    s = Scene()
    remnant = _box((1.0, 0.0, 0.0), (1.12, 0.12, 0.45))  # a loose leg / rim next to the chair, far smaller than a chair
    s.add(np.concatenate([_chair(0.0, 0.0), remnant]), FURN, 5, 1)
    s.instance(5, "chair")
    result = run_instance_repair(s.context(), _params(split_min_points=50))
    assert not result.stats.get("split")


def test_auto_probe_picks_only_unclean_furniture_of_probed_kinds():
    from samcloud.bim.furniture_helper.auto import auto_probe, pick_candidates

    rows = [
        {"id": "F1", "label": "table", "points": 900, "p90_m": 0.30},
        {"id": "F2", "label": "chair", "points": 900, "p90_m": 0.05},  # clean
        {"id": "F3", "label": "plant", "points": 900, "p90_m": 0.50},  # not a probed kind
        {"id": "F4", "label": "kitchen cabinet", "points": 900, "p90_m": 0.05, "wall_penetration_m2": 0.05},
        {"id": "F5", "label": "desk", "points": 900, "p90_m": 0.05, "floor_gap_m": 0.7},
        {"id": "F6", "label": "desk", "points": 900, "p90_m": 0.05, "floor_gap_m": 0.7, "supported_by": "F9"},
        {"id": "F7", "label": "shelf", "points": 20, "p90_m": 0.9},  # too few points
    ]
    assert [c["id"] for c in pick_candidates(rows)] == ["F5", "F4", "F1"]
    assert len(pick_candidates(rows, max_items=1)) == 1
    calls = []

    def probe(project, plan, element_id, *, level_id):
        calls.append(element_id)
        if element_id == "F5":
            return {"available": False, "reason": "WSL distro missing"}
        return {"available": True, "fit": {"trimmed_rmse_m": 0.02, "observed_share": 0.6}, "params_trellis": {"leg_count": 4},
                "suggestion": {"op": "set_furniture_structure", "params": {"structure": "table"}}}

    out = auto_probe(Path("."), None, "level_1", report_fn=lambda *a: {"furniture": rows}, probe_fn=probe)
    assert calls == ["F5", "F1"]  # the kitchen cabinet gets no TRELLIS probe
    assert "unavailable (WSL distro missing)" in out["texts"]["F5"] and "floats" in out["texts"]["F5"]
    assert "set_furniture_structure" in out["texts"]["F1"]
    assert "points only, no shape probe" in out["texts"]["F4"] and "in a wall" in out["texts"]["F4"]
    broken = auto_probe(Path("."), None, "level_1", report_fn=lambda *a: {"error": "no cloud"}, probe_fn=probe)
    assert broken["results"] == {} and broken["error"] == "no cloud"


def test_wall_guard_moves_review_edits_out_of_walls_and_reports_deep_ones():
    from samcloud.assistant.review_wall_guard import wall_guard_ops

    wall = SimpleNamespace(id="W1", centreline=[[-0.1, -1.0], [-0.1, 4.0]], thickness_m=0.2, body_id=None)
    shallow = _item("F1", [[-0.05, 0.0], [0.55, 0.0], [0.55, 0.6], [-0.05, 0.6]], catalogue_kind="base_cabinet")
    deep = _item("F2", [[-0.19, 2.0], [0.0, 2.0], [0.0, 2.4], [-0.19, 2.4]])
    free = _item("F3", [[1.0, 0.0], [1.5, 0.0], [1.5, 0.5], [1.0, 0.5]])
    ops, left = wall_guard_ops(_plan([shallow, deep, free], [wall]))
    assert [op["target"] for op in ops] == ["F1"] and ops[0]["op"] == "move_furniture"
    assert ops[0]["params"]["dx_m"] == pytest.approx(0.05, abs=0.01) and abs(ops[0]["params"]["dy_m"]) < 0.01
    assert [row["id"] for row in left] == ["F2"]


def test_deviation_flags_an_item_linked_to_another_scan_instance():
    from samcloud.bim.deviation_qa import furniture_deviation

    plant = _item("F1", [[0.0, 0.0], [0.4, 0.0], [0.4, 0.4], [0.0, 0.4]], instance_id=8, z_min=0.0, z_max=1.2)
    xyz = np.concatenate([_box((0.0, 0.0, 0.0), (0.4, 0.4, 1.2)), _box((0.6, 0.0, 0.0), (2.6, 0.5, 0.8))])
    row = furniture_deviation(_Cloud(xyz, np.full(len(xyz), 8)), _plan([plant]))[0]
    assert row["instance_mismatch"] < 0.5 and row["points_source"] == "instance_in_body" and row["rmse_m"] < 0.03


def test_deviation_reports_a_far_off_item_on_an_instance_of_another_kind():
    from samcloud.bim.deviation_qa import furniture_deviation

    plant = _item("F1", [[0.0, 0.0], [0.3, 0.0], [0.3, 0.3], [0.0, 0.3]], instance_id=8, z_min=0.9, z_max=1.6)
    xyz = _box((0.02, 0.02, 0.0), (0.28, 0.28, 0.4))  # the sideboard's points below, not the plant on top
    cloud = _Cloud(xyz, np.full(len(xyz), 8))
    cloud.instance_label = lambda identifier: "sideboard"
    row = furniture_deviation(cloud, _plan([plant]))[0]
    assert row["instance_mismatch"] == "sideboard"


def test_structure_proposal_needs_photo_coverage_of_the_trellis_mesh():
    from samcloud.bim.furniture_helper.auto import evidence_text, has_structure

    result = {"available": True, "fit": {"trimmed_rmse_m": 0.05, "observed_share": 0.07}, "params_trellis": {"leg_count": 4},
              "suggestion": {"op": "set_furniture_structure", "params": {"structure": "table"}}}
    weak = evidence_text(result, ["P90 0.30 m"], 0.30)
    assert "not reliable" in weak and "suggested" not in weak and "leg_count" in weak
    result["fit"]["observed_share"] = 0.45
    assert "suggested" in evidence_text(result, ["P90 0.30 m"], 0.30)
    assert has_structure("dining table") and has_structure("office chair") and has_structure("bookcase")
    assert not has_structure("kitchen cabinet") and not has_structure("wardrobe") and not has_structure("builtin_front")


def test_shape_probe_settings_come_from_the_config():
    import yaml

    from samcloud.assistant.settings import DEFAULTS_PATH, AssistantSettings, _apply

    settings = AssistantSettings()
    _apply(settings, yaml.safe_load(DEFAULTS_PATH.read_text(encoding="utf-8")))  # the committed defaults only
    assert settings.review_shape_probes == 6 and settings.review_shape_probe_min_coverage == pytest.approx(0.30)
