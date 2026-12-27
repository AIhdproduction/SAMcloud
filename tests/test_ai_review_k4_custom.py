# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Custom elements: compositions of primitives where no family / op fits (fireplace, stair block, counter ...).

Synthetic project, synthetic depth maps, fake scorecards / realism: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import FLOOR_Z, LEVEL_ID, TABLE_BOX, make_project
from k4_depth_synthetic import box_scene, ring_views, scene_source
from samcloud.assistant import edit_evidence, review_depth
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.base import TIER_FULL
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditError, EditOp, Proposal, find_element
from samcloud.assistant.edits_custom import MAX_PARTS, compose
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.review_depth import DepthJudge
from samcloud.assistant.score_guard import ScoreGuard
from samcloud.assistant.tools import ToolContext, dispatch


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    review_depth.clear()
    yield tmp_path
    review_depth.clear()


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    return ai_settings.AssistantSettings(**{"enabled": True, "auto_review": True, "provider": "openai",
                                            "model": "fake-model", **overrides})


KAMIN = {"name": "Kamin", "category": "building_part", "placement": {"x": 3.0, "y": 3.5, "rotation_deg": 0.0},
         "parts": [{"type": "box", "size": [1.2, 0.5, 1.0], "at": [0.0, 0.0, 0.0]},
                   {"type": "box", "size": [0.5, 0.4, 1.5], "at": [0.0, 0.0, 1.0]}]}


def kamin_source(x: float = 3.0, y: float = 3.5) -> review_depth.DepthSource:
    """Depth maps of the floor with the TRUE fireplace (base 1.2 x 0.5 x 1.0 m, chimney 0.5 x 0.4 x 1.5 m)."""
    boxes = [(x - 0.6, x + 0.6, y - 0.25, y + 0.25, FLOOR_Z, FLOOR_Z + 1.0),
             (x - 0.25, x + 0.25, y - 0.2, y + 0.2, FLOOR_Z + 1.0, FLOOR_Z + 2.5)]
    return scene_source(box_scene(boxes, (1.0, 5.0, 1.5, 5.0), FLOOR_Z), ring_views((x, y, 1.0), radius=2.4,
                                                                                    height=1.8))


def _check(check_id: str, score: float, ids: list[str] | None = None) -> Check:
    return Check(id=check_id, title_de=check_id, title_en=check_id.split(".")[1], weight=1.0, score=score,
                 passed=score >= 0.999, details=check_id, element_ids=list(ids or []))


def _card(checks: list[Check]) -> Scorecard:
    return Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score(checks), checks=checks, seconds=0.0)


def _new(plan: Any) -> list[str]:
    return sorted(item.id for item in plan.furniture if item.id != "F001")


class Realism:
    def __init__(self, value: float) -> None:
        self.value = value

    def scores(self, plan: Any) -> dict[str, float]:
        return {"F001": 0.7, **{item: self.value for item in _new(plan)}}


def _report() -> SimpleNamespace:
    return SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[],
                           photo_not_checked=[], photo_review=[], notes=[], edit_ids=[], applied_edits=0, elements=[],
                           status="ok", reason="", depth_evidence={}, dxf_ifc_consistency={})


def test_custom_element_is_composed_stored_in_the_plan_model_and_exported_with_real_ifc_bodies(tmp_path: Path) -> None:
    import ifcopenshell

    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.scene_builder import build_scene

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    proposal = domain.new_proposal(domain.load_base())
    sweep = {"type": "sweep", "path": [[-0.6, 0.3, 0.9], [0.6, 0.3, 0.9]], "section": [0.05, 0.05]}
    changes = proposal.apply(EditOp("add_custom_element", None, {**KAMIN, "parts": [*KAMIN["parts"], sweep]}))
    assert [change.change for change in changes] == ["added"]
    History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="custom", provider="fake", model="m", source="ai_review")

    plan = domain.load_base()  # plan_model.json after the accepted edit
    item = find_element(plan, "F002")[1]
    assert item.label == "Kamin" and item.shape_source == "parametric" and len(item.solids) == 3
    assert item.fit["custom"]["category"] == "building_part" and item.fit["custom"]["ifc_class"] == "IfcBuildingElementProxy"
    assert item.layer == "A-FURN" and item.z_min == pytest.approx(FLOOR_Z) and item.z_max == pytest.approx(FLOOR_Z + 2.5)
    xs = [point[0] for point in item.footprint]
    assert min(xs) == pytest.approx(2.4) and max(xs) == pytest.approx(3.6)  # the DXF outline = union of the parts
    saved = json.loads((project / "products" / "bim" / LEVEL_ID / "plan_model.json").read_text(encoding="utf-8")) if (
        project / "products" / "bim" / LEVEL_ID / "plan_model.json").is_file() else None
    if saved is not None:
        assert any(row.get("id") == "F002" and row.get("solids") for row in saved.get("furniture") or [])

    scene = build_scene(plan)
    element = next(row for row in scene.elements.values() if row.tag == "F002")
    assert element.ifc_class == "IfcBuildingElementProxy"
    assert len(element.params.model_extra["solids"]) == 3
    path = tmp_path / "level.ifc"
    write_ifc(scene, path)
    model = ifcopenshell.open(str(path))
    product = next(row for row in model.by_type("IfcProduct") if getattr(row, "Tag", None) == element.id)
    assert product.is_a("IfcBuildingElementProxy") and product.ObjectType == "Kamin"
    body = next(rep for rep in product.Representation.Representations if rep.RepresentationIdentifier == "Body")
    assert len(body.Items) >= 3  # one real solid per primitive


def test_custom_element_with_good_depth_and_photo_evidence_is_accepted(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    review_depth.register_source(project, LEVEL_ID, kamin_source())
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    ctx = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain,
                      settings=_settings(), project=project, level_id=LEVEL_ID)
    result = dispatch(ctx, ToolCall("c1", "add_custom_element", {**KAMIN, "evidence": "photo",
                                                                  "reason": "fireplace in the photos"}))
    assert not result.error, result.content
    op = ctx.proposal.ops[0].to_dict()
    # no photo hull for a custom kind: the depth maps measured the composed body (system call, no tool budget)
    assert op["evidence_source"] == "tool" and op["photo_views"] >= 2 and ctx.stats["depth_autoverified"] == 1
    assert ctx.stats["depth_checks"][0]["verdict"] == "better"

    card = lambda plan: _card([_check("indoor.extent", 1.0)])  # noqa: E731
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=card, log=lambda _m: None)
    guard.thin_judge = lambda element_id, model, cloud: True
    guard.start(card(base), base)
    guard.attach_realism(Realism(0.72), base, 0.03)
    guard.attach_depth(DepthJudge(kamin_source()))
    History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(
        ctx.proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=ctx.proposal, summary=ctx.proposal.summary(), cloud=None), True)
    assert _new(domain.load_base()) == ["F002"]
    report = _report()
    guard.apply_to_report(report)
    row = report.photo_accepted[0]
    assert row["element"] == "F002" and row["ops"] == ["add_custom_element"] and row["depth"]["verdict"] == "better"


def test_custom_element_overlapping_the_table_is_vetoed(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()

    def card(plan: Any) -> Scorecard:
        hit = [item for item in _new(plan) if min(p[0] for p in find_element(plan, item)[1].footprint) < TABLE_BOX[1]]
        return _card([_check("indoor.furniture_overlap", 0.5 if hit else 1.0, ["F001", *hit] if hit else []),
                      _check("indoor.extent", 1.0)])

    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=card, log=lambda _m: None)
    guard.thin_judge = lambda element_id, model, cloud: True
    guard.start(card(base), base)
    guard.attach_realism(Realism(0.9), base, 0.03)
    proposal = domain.new_proposal(base)
    proposal.apply(EditOp("add_custom_element", None, {**KAMIN, "placement": {"x": 1.6, "y": 1.4}}))
    edit_evidence.stamp(proposal.ops, "photo", {proposal.ops[0].params["_created_ids"][0]: 4})
    History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    assert _new(domain.load_base()) == []  # the photos agree, the hard limit takes it back
    report = _report()
    guard.apply_to_report(report)
    assert report.photo_vetoed[0]["check"] == "indoor.furniture_overlap" and report.photo_vetoed[0]["taken_back"]


def test_custom_element_limits_hold(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    many = [{"type": "box", "size": [0.1, 0.1, 0.1], "at": [0.1 * index, 0.0, 0.0]} for index in range(MAX_PARTS + 1)]
    with pytest.raises(EditError, match="At most 24 primitives"):
        domain.new_proposal(domain.load_base()).apply(EditOp("add_custom_element", None, {**KAMIN, "parts": many}))
    with pytest.raises(EditError, match="above the storey height"):
        domain.new_proposal(domain.load_base()).apply(EditOp("add_custom_element", None, {
            **KAMIN, "parts": [{"type": "box", "size": [0.5, 0.5, 3.5], "at": [0, 0, 0]}]}))
    with pytest.raises(EditError, match="must start on the floor"):
        domain.new_proposal(domain.load_base()).apply(EditOp("add_custom_element", None, {
            **KAMIN, "placement": {"x": 3.0, "y": 3.5, "z": 0.8},
            "parts": [{"type": "box", "size": [0.5, 0.3, 0.4], "at": [0, 0, 0]}]}))
    with pytest.raises(EditError, match="outside"):
        compose({"parts": [{"type": "box", "size": [20.0, 0.5, 1.0]}]})
    with pytest.raises(EditError, match="ifc_class"):
        domain.new_proposal(domain.load_base()).apply(EditOp("add_custom_element", None, {**KAMIN, "ifc_class": "IfcWall"}))
    hung = domain.new_proposal(domain.load_base())  # a wall-mounted element may start above the floor
    hung.apply(EditOp("add_custom_element", None, {**KAMIN, "category": "fixture", "mounting": "wall",
                                                   "placement": {"x": 3.0, "y": 4.6, "z": 1.2},
                                                   "parts": [{"type": "cylinder", "radius": 0.2, "height": 0.3}]}))
    assert hung.plan.furniture[-1].mounting == "wall" and hung.plan.furniture[-1].solids[0]["type"] == "cylinder"


def test_undo_of_a_custom_element_restores_the_start(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    before = domain.load_base().to_dict()
    proposal = domain.new_proposal(domain.load_base())
    proposal.apply(EditOp("add_custom_element", None, KAMIN))
    history = History.load(project, LEVEL_ID, domain.history_backend())
    accepted = history.accept_with_report(proposal, prompt="custom", provider="fake", model="m", source="ai_review")
    assert _new(domain.load_base()) == ["F002"]
    history.undo(accepted.edit_id)
    assert domain.load_base().to_dict()["furniture"] == before["furniture"]


def test_a_sandbox_script_produces_a_valid_add_custom_element_op() -> None:
    from samcloud.assistant.scripts.api import validate_edits
    from samcloud.assistant.scripts.checker import check_code
    from samcloud.assistant.scripts.sandbox import run_sandboxed

    code = ("def run(data, params):\n"
            "    grid = data['depth']['views'][0]['depth_m']\n"
            "    near = min(v for row in grid for v in row if v > 0)\n"
            "    h = round(min(2.4, max(0.5, near / 2.0)), 2)\n"
            "    part = {'type': 'box', 'size': [1.2, 0.5, h], 'at': [0, 0, 0]}\n"
            "    edit = {'op': 'add_custom_element', 'params': {'name': 'Theke', 'category': 'fixture',\n"
            "            'placement': {'x': 3.0, 'y': 3.5}, 'parts': [part]}, 'reason': 'counter from depth'}\n"
            "    return {'result': {'near_m': near}, 'edits': [edit]}\n")
    checked = check_code(code)
    assert checked.ok, checked.message()
    data = {"depth": {"read_only": True, "views": [{"name": "v", "step_px": 4.0, "depth_m": [[0.0, 2.2], [2.0, 0.0]]}]}}
    outcome = run_sandboxed(checked.normalized, data, {})
    assert outcome.ok, outcome.error
    edits, warnings = validate_edits(outcome.edits, "indoor", max_edits=5, default_reason="script")
    assert not warnings and edits[0]["op"] == "add_custom_element"
    from assistant_synthetic import make_plan

    applied = Proposal(make_plan())  # the script's op applies on a plan

    applied.apply(EditOp("add_custom_element", None, edits[0]["params"]))
    assert applied.plan.furniture[-1].label == "Theke" and applied.plan.furniture[-1].z_max == pytest.approx(FLOOR_Z + 1.0)


def test_outdoor_custom_element_is_added_as_a_scene_element_with_its_ifc_class_and_depth_surface() -> None:
    """A canopy on the site: a scene FurnitureElement with the requested IFC class, its bodies as parts (written as
    solids by the IFC writer) and a surface the depth evidence can measure."""
    from assistant_outdoor_synthetic import lv95, shared_project

    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.edits_custom import custom_triangles_of

    domain = OutdoorDomain(shared_project(), "site", mode="outdoor")
    proposal = domain.new_proposal(domain.load_base())
    e, n = lv95(12.0, 14.0)
    changes = proposal.apply(EditOp("add_custom_element", None, {
        "name_de": "Vordach", "name_en": "Canopy", "category": "building_part", "ifc_class": "IfcBuildingElementProxy",
        "placement": {"e": e, "n": n},
        "parts": [{"type": "cylinder", "radius": 0.08, "height": 2.4, "at": [-1.0, 0.0, 0.0]},
                  {"type": "cylinder", "radius": 0.08, "height": 2.4, "at": [1.0, 0.0, 0.0]},
                  {"type": "box", "size": [2.6, 1.4, 0.12], "at": [0.0, 0.0, 2.4]}]}))
    element_id = changes[0].element_id
    element = proposal.plan.elements[element_id]
    assert element.ifc_class == "IfcBuildingElementProxy" and element.name == "Vordach"
    extra = element.params.model_extra
    assert len(extra["parts"]) == 3 and extra["custom"]["parts"] == 3
    assert extra["z_top"] - extra["z_bottom"] == pytest.approx(2.52)
    triangles = custom_triangles_of(proposal.plan, element_id)
    assert triangles is not None and len(triangles) >= 3 * 12
    with pytest.raises(EditError, match="LV95"):
        domain.new_proposal(domain.load_base()).apply(EditOp("add_custom_element", None, {
            "name": "Kamin", "placement": {"x": 1.0, "y": 2.0}, "parts": [{"type": "box", "size": [1, 1, 1]}]}))


def _bench(**placement) -> EditOp:
    from assistant_outdoor_synthetic import lv95

    e, n = lv95(12.0, 14.0)
    return EditOp("add_custom_element", None, {
        "name_de": "Sitzbank", "name_en": "Bench", "category": "furniture", "placement": {"e": e, "n": n, **placement},
        "parts": [{"type": "box", "size": [1.8, 0.5, 0.45], "at": [0.0, 0.0, 0.0]}]})


def _bottom(proposal, changes) -> float:
    return float(proposal.plan.elements[changes[0].element_id].params.model_extra["z_bottom"])


def test_a_standing_outdoor_object_never_hangs_in_the_air() -> None:
    from assistant_outdoor_synthetic import shared_project

    from samcloud.assistant.domains.outdoor import OutdoorDomain

    domain = OutdoorDomain(shared_project(), "site", mode="outdoor")
    proposal = domain.new_proposal(domain.load_base())
    ground = _bottom(proposal, proposal.apply(_bench()))
    proposal = domain.new_proposal(domain.load_base())
    assert _bottom(proposal, proposal.apply(_bench(z=6.0))) == pytest.approx(ground)


@pytest.mark.parametrize("lift, base", [(0.0, 5.9), (2.0, 5.9), (3.1, 8.9), (8.0, 8.9)])
def test_standing_base_is_the_highest_surface_below_the_requested_height(monkeypatch, lift, base) -> None:
    """Terrain at 5.9 m, a flat roof 3 m above it, and a scan that shows nothing but the ground around the place."""
    from samcloud.assistant import edits_custom

    monkeypatch.setattr(edits_custom, "_supports", lambda *_args: [8.9])
    monkeypatch.setattr(edits_custom, "_seen_surfaces", lambda *_args, **_kwargs: [5.9])
    assert edits_custom.standing_base(None, 0.0, 0.0, 5.9, lift) == pytest.approx(base)


def _balcony_scan(*heights: float):
    from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

    x, y = (axis.ravel() for axis in np.meshgrid(np.arange(-2, 4, 0.1), np.arange(-2, 3, 0.1)))
    xyz = np.concatenate([np.column_stack((x, y, np.full(len(x), z))) for z in heights] or [np.empty((0, 3))])
    return OutdoorCloud(xyz, np.full(len(xyz), 6))


@pytest.mark.parametrize("scan, z, reference, offset, base", [
    ((3.0, 6.0), 3.0, None, 0.0, 6.0),  # the height equals the one of the terrain and still counts from the ground
    ((3.0,), 3.0, None, 0.0, 3.0),  # nothing up there: the ground carries it
    ((), 3.0, None, 0.0, 6.0),  # the scan does not show the place: in doubt the wish stays
    ((3.0, 6.0), 6.0, "absolute", 0.0, 6.0),
    ((3.0, 6.0, 8.0), 6.0, None, 0.0, 6.0),  # nothing at 9 m, a surface at exactly 6 m: the height was meant absolute
    ((3.0, 12.3), 452.3, None, 440.0, 12.3),  # no object stands 452 m above the ground
    ((3.0, 12.3), 452.3, "absolute", 440.0, 12.3),
    ((3.0, 12.3), 12.3, "absolute", 440.0, 12.3),  # the local height the tools show
    ((3.0, 12.3), 443.0, "absolute", 440.0, 3.0),
])
def test_height_of_a_standing_object_is_read_from_its_reference(scan, z, reference, offset, base) -> None:
    from types import SimpleNamespace as Fake

    from samcloud.assistant import edits_custom

    ctx = Fake(cloud=_balcony_scan(*scan), offset=(0.0, 0.0, offset), scene=Fake(elements={}), project=None)
    lift = edits_custom._lift(ctx, {"z": z, **({"z_reference": reference} if reference else {})}, 3.0)
    footprint = [(0, 0), (2, 0), (2, 1), (0, 1)]
    assert edits_custom.standing_base(ctx, 1.0, 0.5, 3.0, lift, footprint=footprint) == pytest.approx(base)


@pytest.mark.parametrize("placement", [{"z": 452.3, "z_reference": "ground"}, {"z": 900.0}, {"z": 900.0, "z_reference": "absolute"},
                                       {"z": 1.0, "z_reference": "sea"}, {"z_reference": "absolute"}])
def test_an_impossible_height_is_refused(placement) -> None:
    from types import SimpleNamespace as Fake

    from samcloud.assistant import edits_custom
    from samcloud.assistant.edits import EditError

    with pytest.raises(EditError):
        edits_custom._lift(Fake(offset=(0.0, 0.0, 440.0)), placement, 3.0)


def test_supports_are_the_roof_of_a_building_and_the_top_of_an_object_at_the_position() -> None:
    from types import SimpleNamespace as Fake

    from samcloud.assistant import edits_custom

    roof = Fake(id="b", kind="building", params=Fake(vertices=[(0, 0, 3), (4, 0, 3), (4, 4, 5), (0, 4, 5), (0, 0, 0), (4, 0, 0)],
                                                     triangles=[(0, 1, 2), (0, 2, 3), (0, 1, 5), (0, 5, 4)]))
    deck = Fake(id="d", kind="furniture", params=Fake(model_extra={"parts": [
        {"footprint": [(1, 1), (3, 1), (3, 3), (1, 3)], "z_bottom": 0.0, "z_top": 0.4}]}))
    ctx = Fake(scene=Fake(elements={"b": roof, "d": deck}))
    assert sorted(edits_custom._supports(ctx, 2.5, 2.0)) == pytest.approx([0.4, 4.0])
    assert edits_custom._supports(ctx, 9.0, 2.0) == []
    assert edits_custom._supports(ctx, 2.5, 2.0, ignore="d") == pytest.approx([4.0])


def test_a_stored_edit_with_the_ground_height_added_twice_settles_on_the_ground(monkeypatch) -> None:
    from types import SimpleNamespace as Fake

    from samcloud.assistant import edits_custom
    from samcloud.bim.core.model import FurnitureElement, OpaqueParams

    def element(bottom: float, mounting: str = "standing", category: str = "furniture") -> FurnitureElement:
        return FurnitureElement(name="Sitzbank", params=OpaqueParams(
            footprint=[(0, 0), (2, 0), (2, 1), (0, 1)], z_bottom=bottom, z_top=bottom + 0.4, mounting="grounded",
            parts=[{"footprint": [(0, 0), (2, 0), (2, 1), (0, 1)], "z_bottom": bottom, "z_top": bottom + 0.4}],
            custom={"mounting": mounting, "category": category, "local": [{"z_min": 0.0, "z_max": 0.4}]}))

    monkeypatch.setattr(edits_custom, "outdoor_base", lambda *_args, **_kwargs: (5.918, "terrain"))
    monkeypatch.setattr(edits_custom, "_supports", lambda *_args: [])
    monkeypatch.setattr(edits_custom, "_seen_surfaces", lambda *_args, **_kwargs: None)
    assert edits_custom._settle(Fake(), element(11.838)) == 0.0  # no scan of the place: an accepted element stays
    monkeypatch.setattr(edits_custom, "_seen_surfaces", lambda *_args, **_kwargs: [5.92])
    present = element(11.838)
    present.params.model_extra["custom"]["placed"] = True
    assert edits_custom._settle(Fake(), present) == 0.0
    bench = element(11.838)
    assert edits_custom._settle(Fake(), bench) == pytest.approx(-5.92, abs=0.01)
    extra = bench.params.model_extra
    assert extra["z_bottom"] == pytest.approx(5.918) and extra["parts"][0]["z_top"] == pytest.approx(6.318)
    assert edits_custom._settle(Fake(), element(5.80)) == 0.0  # a terrain that moved by centimetres is no reason
    assert edits_custom._settle(Fake(), element(11.838, mounting="wall")) == 0.0
    assert edits_custom._settle(Fake(), element(11.838, category="building_part")) == 0.0
