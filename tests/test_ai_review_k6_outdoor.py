# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor fixes from the drone live run: custom elements in the DXF, the outdoor DXF = IFC check, the op parameters
evidence / reason, custom elements on roofs, the outdoor photo phase / depth check of claimed photo edits and the
learned-tools library for scripts.

Synthetic drone project, synthetic depth verdicts, fake realism: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ezdxf
import numpy as np
import pytest

from assistant_outdoor_synthetic import BUILDING, copy_project, lv95
from samcloud.assistant import review_depth
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.base import TIER_FULL
from samcloud.assistant.domains.outdoor import OutdoorDomain
from samcloud.assistant.edits import EditError, EditOp
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.drone import run_environment as env
from samcloud.drone.contracts import load_drone_config

BOLLARD = {"name_de": "Poller", "name_en": "Bollard", "category": "site", "object_type": "Bollard", "mounting": "standing",
           "parts": [{"type": "cylinder", "radius": 0.08, "height": 1.0, "at": [0.0, 0.0, 0.0]}]}
ROOF_PART = {"name_de": "Dachaufbau", "name_en": "Roof structure", "category": "building_part", "mounting": "resting",
             "parts": [{"type": "box", "size": [2.0, 1.5, 1.2], "at": [0.0, 0.0, 0.0]}]}
BOLLARD_XY = (15.2, 12.4)
ROOF_XY = ((BUILDING[0] + BUILDING[2]) / 2.0, (BUILDING[1] + BUILDING[3]) / 2.0)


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


def _placed(spec: dict[str, Any], xy: tuple[float, float], z: float | None = None, **extra: Any) -> dict[str, Any]:
    e, n = lv95(*xy)
    placement: dict[str, Any] = {"e": e, "n": n}
    if z is not None:
        placement["z"] = z
    return {**spec, "placement": placement, **extra}


def _accept(domain: OutdoorDomain, *ops: EditOp) -> list[str]:
    proposal = domain.new_proposal(domain.load_base())
    created: list[str] = []
    for op in ops:
        created += [change.element_id for change in proposal.apply(op) if change.change == "added"]
    History.load(domain.project, "site", domain.history_backend()).accept(proposal, prompt="synthetic", provider="fake",
                                                                          model="fake")
    return created


def _export(project: Path, folder: Path) -> tuple[Path, Path, Any]:
    from samcloud.assistant.domains.outdoor_qa import frame_of

    cfg = load_drone_config()
    scene, dxf_result, _qa = env.build_scene_outputs(project, cfg, project / "products" / "environment" / "cache")
    folder.mkdir(parents=True, exist_ok=True)
    ifc_path, dxf_path = folder / "outdoor.ifc", folder / "outdoor.dxf"
    env.write_cad_exports(scene, dxf_result, frame_of(scene), cfg, ifc_path, dxf_path)
    return dxf_path, ifc_path, scene


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One synthetic drone project with a bollard (site) and a roof part (building_part) accepted, exported once."""
    root = tmp_path_factory.mktemp("k6_export")
    project = copy_project(root)
    domain = OutdoorDomain(project, "site", mode="outdoor")
    bollard, roof = _accept(domain, EditOp("add_custom_element", None, _placed(BOLLARD, BOLLARD_XY)),
                            EditOp("add_custom_element", None, _placed(ROOF_PART, ROOF_XY, z=8.0)))
    dxf_path, ifc_path, scene = _export(project, root / "export")
    return {"project": project, "dxf": dxf_path, "ifc": ifc_path, "scene": scene, "bollard": bollard, "roof": roof,
            "root": root}


def _tagged(doc: Any, element_id: str) -> list[Any]:
    rows = []
    for entity in doc.modelspace():
        if entity.has_xdata("SAMCLOUD") and entity.get_xdata("SAMCLOUD")[0].value == element_id:
            rows.append(entity)
    return rows


# ------------------------------------------------------------------------------------------- 1. custom elements in DXF
def test_custom_site_and_building_part_elements_are_in_the_outdoor_dxf_and_ifc_and_the_check_is_green(
        exported: dict[str, Any]) -> None:
    import ifcopenshell

    from samcloud.assistant.export_consistency import outdoor_files_consistency

    doc = ezdxf.readfile(exported["dxf"])
    for element_id, layer, height in ((exported["bollard"], "S-SITE-FURN", 1.0), (exported["roof"], "S-BLDG-PART", 1.2)):
        entities = _tagged(doc, element_id)
        outlines = [e for e in entities if e.dxftype() == "LWPOLYLINE"]
        texts = [e.dxf.text for e in entities if e.dxftype() == "TEXT"]
        assert outlines and all(e.dxf.layer == layer and e.closed for e in outlines)
        assert outlines[0].dxf.thickness == pytest.approx(height, abs=1e-3)  # elevation = bottom, thickness = height
        assert {e.dxf.layer for e in entities if e.dxftype() == "TEXT"} == {f"{layer}-TEXT"}
        assert any(f"h={height:.2f}" in text for text in texts)  # height text in the DXF language (de / en)
        assert any(text in ("Poller", "Dachaufbau") for text in texts)
        assert entities[0].get_xdata("SAMCLOUD")[1].value == "IfcBuildingElementProxy"
    model = ifcopenshell.open(str(exported["ifc"]))
    tags = {p.Tag: p.is_a() for p in model.by_type("IfcBuildingElementProxy")}
    assert tags.get(exported["bollard"]) == "IfcBuildingElementProxy" and exported["roof"] in tags
    result = outdoor_files_consistency(exported["dxf"], exported["ifc"])
    assert result["ok"], result["mismatches"]
    assert result["counts"]["geometry_compared"] == 2


def test_the_in_memory_outdoor_check_of_the_score_guard_sees_the_custom_elements(exported: dict[str, Any]) -> None:
    from samcloud.assistant.export_consistency import outdoor_model_consistency

    result = outdoor_model_consistency(exported["scene"])
    assert result["ok"], result["mismatches"]
    assert result["counts"].get("furniture") == 2


# ------------------------------------------------------------------------------------------- 2. DXF = IFC check outdoor
def test_the_outdoor_check_finds_a_missing_element_and_an_offset_beyond_2_cm_as_a_hard_finding(
        exported: dict[str, Any], tmp_path: Path) -> None:
    from samcloud.assistant.export_consistency import outdoor_files_consistency
    from samcloud.dxf.ai_review import OUTDOOR_QA_RULE, record_outdoor_consistency

    doc = ezdxf.readfile(exported["dxf"])
    for entity in _tagged(doc, exported["bollard"]):
        doc.modelspace().delete_entity(entity)
    for entity in _tagged(doc, exported["roof"]):
        if entity.dxftype() == "LWPOLYLINE":
            entity.set_points([(x + 0.05, y) for x, y in entity.get_points("xy")], format="xy")
    broken = tmp_path / "broken.dxf"
    doc.saveas(broken)
    result = outdoor_files_consistency(broken, exported["ifc"])
    found = {(row["element"], row["what"]) for row in result["mismatches"]}
    assert not result["ok"]
    assert (exported["bollard"], "missing in dxf") in found
    assert (exported["roof"], "position") in found
    offset = next(row for row in result["mismatches"] if row["element"] == exported["roof"] and row["what"] == "position")
    assert offset["delta"] == pytest.approx(0.05, abs=0.01)

    project = tmp_path / "proj"
    (project / "reports").mkdir(parents=True)
    (project / "reports" / "ai_review_site.json").write_text(json.dumps([{"status": "ok", "scope": "site"}]),
                                                              encoding="utf-8")
    stored, qa_row = record_outdoor_consistency(project, "site", broken, exported["ifc"])
    assert not stored["ok"] and qa_row["rule"] == OUTDOOR_QA_RULE and not qa_row["ok"]
    assert qa_row["hard_check"] == "export.dxf_ifc" and any(exported["bollard"] in text for text in qa_row["offenders"])
    report = json.loads((project / "reports" / "ai_review_site.json").read_text(encoding="utf-8"))[-1]
    block = report["dxf_ifc_consistency"]
    assert block["ok"] is False and block["files"]["mismatch_count"] >= 2 and block["hard_check"] == "export.dxf_ifc"


def test_the_drone_chain_qa_step_runs_the_check_and_reports_it(exported: dict[str, Any], tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    project = exported["project"]
    out = tmp_path / "env_out"
    out.mkdir()
    shutil.copyfile(exported["dxf"], out / "outdoor.dxf")
    shutil.copyfile(exported["ifc"], out / "outdoor.ifc")
    cache = tmp_path / "cache"
    cache.mkdir()
    shutil.copyfile(project / "products" / "environment" / "cache" / "scene.pkl", cache / "scene.pkl")
    monkeypatch.setattr("samcloud.drone.export.validate_exports", lambda paths: {})
    env._step_qa(project, out, load_drone_config(), cache)
    rows = json.loads((out / "qa_cad_report.json").read_text(encoding="utf-8"))
    row = next(item for item in rows if item["rule"] == "22_dxf_ifc_consistency")
    assert row["ok"] is True and row["value"]["geometry_compared"] == 2


# --------------------------------------------------------------------------------- 3. add_custom_element parameters
def test_add_custom_element_accepts_evidence_and_reason_and_stores_them_in_the_edit_record(tmp_path: Path) -> None:
    from samcloud.assistant.attempts import Attempts, Variant

    project = copy_project(tmp_path)
    domain = OutdoorDomain(project, "site", mode="outdoor")
    base = domain.load_base()
    params = _placed(BOLLARD, BOLLARD_XY, evidence="mixed", reason="bollard visible in three photos")
    proposal = domain.new_proposal(base)
    proposal.apply(EditOp("add_custom_element", None, dict(params)))
    stored = proposal.ops[0].to_dict()
    assert "evidence" not in stored["params"] and "reason" not in stored["params"]
    assert stored["evidence"] == "mixed" and stored["evidence_source"] == "declared"
    assert stored["reason"] == "bollard visible in three photos"
    proposal.apply(EditOp("set_fence", "fence-0", {"height": 1.3, "reason": "fence top measured"}))  # every op
    assert proposal.ops[-1].reason == "fence top measured"
    # the attempt loop measured the same variant and refused it before (live run: 'Unknown parameter(s) evidence,
    # reason for add_custom_element')
    attempts = Attempts(SimpleNamespace(new_proposal=domain.new_proposal), _settings())
    variant = Variant(1, [{"op": "add_custom_element", "params": dict(params)}])
    attempts.measure(SimpleNamespace(proposal=SimpleNamespace(plan=base), cloud_or_none=lambda: None), variant)
    assert "Unknown parameter" not in variant.veto and not variant.veto.startswith("op refused")


def test_a_building_part_on_a_roof_without_terrain_is_placed_on_the_building_and_a_site_object_still_needs_terrain(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.domains import outdoor_edits as oe

    real = oe._terrain_z

    def no_terrain_on_the_roof(ctx: Any, x: float, y: float) -> float:
        if BUILDING[0] - 0.5 <= x <= BUILDING[2] + 0.5 and BUILDING[1] - 0.5 <= y <= BUILDING[3] + 0.5:
            return math.nan  # the terrain mesh has a hole under the building (live run: roof at z 18.4)
        return real(ctx, x, y)

    monkeypatch.setattr(oe, "_terrain_z", no_terrain_on_the_roof)
    project = copy_project(tmp_path)
    domain = OutdoorDomain(project, "site", mode="outdoor")
    base = domain.load_base()
    building = next(element for element in oe.elements_of(base, "building"))
    ground = oe.building_heights(building)["ground"]
    proposal = domain.new_proposal(base)
    changes = proposal.apply(EditOp("add_custom_element", None, _placed(ROOF_PART, ROOF_XY, z=8.0, evidence="mixed",
                                                                        reason="roof structure in the cloud")))
    extra = proposal.plan.elements[changes[0].element_id].params.model_extra
    assert extra["z_bottom"] == pytest.approx(ground + 8.0, abs=1e-6)
    assert extra["custom"]["reference"] == f"building {building.id}"
    with pytest.raises(EditError, match="no terrain"):  # a site object without z still needs terrain at its position
        domain.new_proposal(base).apply(EditOp("add_custom_element", None, _placed(BOLLARD, ROOF_XY)))
    far = (BUILDING[2] + 0.2, BUILDING[3] + 0.2)
    with pytest.raises(EditError, match="no terrain"):
        domain.new_proposal(base).apply(EditOp("add_custom_element", None, _placed(BOLLARD, far)))


# --------------------------------------------------------------------------------- 4. photo phase / depth outdoor
class _OffsetRealism:
    """Photo realism of the site wall: 1 at its true position (the model sits ``shift`` off it), less elsewhere."""

    def __init__(self, base: Any, element_id: str, shift: np.ndarray) -> None:
        self.element_id = element_id
        self.target = self._centre(base) + shift

    def _centre(self, model: Any) -> np.ndarray:
        return np.asarray(model.elements[self.element_id].params.axis, float)[:, :2].mean(axis=0)

    def scores(self, model: Any) -> dict[str, float]:
        if self.element_id not in model.elements:
            return {}
        return {self.element_id: float(max(0.0, 1.0 - np.linalg.norm(self._centre(model) - self.target)))}


def test_the_outdoor_photo_phase_proposes_the_measured_offset_with_before_after(tmp_path: Path) -> None:
    from samcloud.assistant.photo_phase import OutdoorPhotoPhase, photo_phase_enabled

    project = copy_project(tmp_path)
    domain = OutdoorDomain(project, "site", mode="outdoor")
    base = domain.load_base()
    wall = "site-wall-0"
    axis = np.asarray(base.elements[wall].params.axis, float)[:, :2]
    direction = axis[-1] - axis[0]
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    shift = normal * 0.22  # the photos see the face 22 cm off
    realism = _OffsetRealism(base, wall, shift)

    def apply_trial(model: Any, op: dict[str, Any]) -> tuple[Any, list[str]]:
        proposal = domain.new_proposal(model)
        proposal.apply(EditOp.from_dict(op))
        return proposal.plan, []

    offsets = {wall: {"depth_offset": {"vector_m": [-shift[0], -shift[1], 0.0], "magnitude_m": 0.22, "consensus": True,
                                       "agree_views": 3}},
               "fence-0": {"edge_offset": {"vector_m": [0.01, 0.0, 0.0], "magnitude_m": 0.01, "consensus": True,
                                           "agree_views": 2}}}
    phase = OutdoorPhotoPhase(base, offsets=lambda model: offsets, realism=realism, apply_trial=apply_trial,
                              settings=_settings())
    proposed = phase.build()
    assert photo_phase_enabled(_settings(), "outdoor", True)
    assert len(proposed) == 1  # the 1 cm fence offset is below the minimum
    candidate = proposed[0]
    assert candidate.kind == "outdoor" and candidate.op["op"] == "offset_site_wall" and candidate.views == 3
    assert candidate.op["params"]["distance_m"] == pytest.approx(0.22, abs=1e-3)  # the improving direction was chosen
    assert candidate.before is not None and candidate.after is not None and candidate.after > candidate.before + 0.15
    assert "offset_site_wall site-wall-0" in phase.prompt_block()
    assert phase.report()["candidates"] == 1


class _FakeJudge:
    """A depth judge with fixed verdicts per element (>= 2 views)."""

    available = True
    status = {"available": True, "source": "synthetic", "views": 4}

    def __init__(self, verdicts: dict[str, str]) -> None:
        self.verdicts = verdicts
        self.calls = 0

    def compare(self, before_model: Any, after_model: Any, element_id: str) -> dict[str, Any]:
        self.calls += 1
        verdict = self.verdicts.get(str(element_id), "same")
        return {"verdict": verdict, "why": f"synthetic {verdict}", "before": 0.4, "after": 0.8 if verdict == "better"
                else 0.1, "views": 3}

    def summary(self) -> dict[str, Any]:
        return {"available": True, "views_used": 4, "measurements": self.calls, "source": "synthetic"}


def test_claimed_photo_edits_outdoors_are_measured_and_judged_instead_of_not_checked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.providers.base import ToolCall
    from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
    from samcloud.assistant.score_guard import ScoreGuard
    from samcloud.assistant.tools import ToolContext, dispatch

    judge = _FakeJudge({"fence-0": "better", "site-wall-0": "worse"})
    monkeypatch.setattr(review_depth, "judge_for", lambda *args, **kwargs: judge)
    project = copy_project(tmp_path)
    domain = OutdoorDomain(project, "site", mode="outdoor")
    monkeypatch.setattr("samcloud.assistant.visible_guard.check_outdoor", lambda *_a: set())  # this test is about the photo evidence, not the scan points
    base = domain.load_base()
    ctx = ToolContext(plan=base, proposal=domain.new_proposal(base), tier=TIER_FULL, require_reason=True, domain=domain,
                      settings=_settings(), project=project, level_id="site")
    for name, target, extra in (("delete_fence", "fence-0", {}), ("set_site_wall", "site-wall-0", {"height": 1.6})):
        result = dispatch(ctx, ToolCall(f"c-{name}", name, {"target": target, **extra, "evidence": "mixed",
                                                            "reason": "photos and depth maps show it"}))
        assert not result.error, result.content
    ops = [op.to_dict() for op in ctx.proposal.ops]
    assert [op["evidence_source"] for op in ops] == ["tool", "tool"] and all(op["photo_views"] == 3 for op in ops)
    assert ctx.stats["depth_autoverified"] == 1 and ctx.stats["depth_contradicted"] == 1

    def card(_model: Any) -> Scorecard:
        checks = [Check(id="outdoor.extent", title_de="x", title_en="x", weight=1.0, score=1.0, passed=True,
                        details="x", element_ids=[])]
        return Scorecard(kind="outdoor", scope="site", score=weighted_score(checks), checks=checks, seconds=0.0)

    guard = ScoreGuard(project=project, scope="site", kind="outdoor", domain=domain, score=card, log=lambda _m: None)
    guard.start(card(base), base)
    guard.attach_depth(judge)
    History.load(project, "site", domain.history_backend()).accept_with_report(
        ctx.proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=ctx.proposal, summary=ctx.proposal.summary(), cloud=None), True)
    report = SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[],
                             photo_not_checked=[], photo_review=[], notes=[], edit_ids=[], applied_edits=0, elements=[],
                             status="ok", reason="", depth_evidence={}, dxf_ifc_consistency={})
    guard.apply_to_report(report)
    assert [row["element"] for row in report.photo_accepted] == ["fence-0"]
    assert [row["element"] for row in report.photo_vetoed] == ["site-wall-0"]
    assert not report.photo_not_checked
    assert report.depth_evidence["edits_supported"] == 1 and report.depth_evidence["edits_contradicted"] == 1


def test_a_deleted_element_is_judged_by_the_depth_maps_before_the_deletion() -> None:
    from samcloud.assistant.review_depth import compare_deleted

    contradicted = {"ok": True, "score": 0.1, "views_used": 3,
                    "per_view": {"a": {"score": 0.1}, "b": {"score": 0.2}, "c": {"score": 0.05}}}
    confirmed = {"ok": True, "score": 0.9, "views_used": 3, "per_view": {"a": {"score": 0.9}, "b": {"score": 0.85}}}
    assert compare_deleted(contradicted)["verdict"] == "better"
    assert compare_deleted(confirmed)["verdict"] == "worse"
    assert compare_deleted(None)["verdict"] == "unmeasured"


# --------------------------------------------------------------------------------------------- 5. learned scripts
SCRIPT = "def run(data, params):\n    return {'result': {'n': 1}, 'edits': []}\n"


def test_a_script_that_led_to_an_accepted_edit_is_stored_as_candidate_and_trusted_after_two_projects(
        tmp_path: Path) -> None:
    from samcloud.assistant.learned_tools import LearnedTools
    from samcloud.assistant.scripts import store

    library = tmp_path / "library"
    meta, _state = store.register_candidate("outdoor", "fence_gap", "close small fence gaps", SCRIPT)
    assert meta is not None
    usage = {meta["id"]: {"calls": 2, "ok_calls": 2, "accepted": 1, "rejected": 0, "errors": 0, "timeouts": 0}}
    settings = _settings(review_learned_dir=str(library))
    first = LearnedTools(None, "site", "outdoor", settings, project_hash="project-a", model="fake")
    block = first.finish(None, script_usage=usage, script_names={meta["id"]: "fence_gap"})
    assert block["stored"] >= 1
    folders = list((library / "scripts").iterdir())
    assert len(folders) == 1
    manifest = json.loads((folders[0] / "manifest.json").read_text(encoding="utf-8"))
    entry = json.loads((folders[0] / "entry.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "candidate" and entry["kind"] == "script" and "def run" in entry["code"]
    second = LearnedTools(None, "site", "outdoor", settings, project_hash="project-b", model="fake")
    block = second.finish(None, script_usage=usage, script_names={meta["id"]: "fence_gap"})
    assert block["promoted"] >= 1
    assert json.loads((folders[0] / "manifest.json").read_text(encoding="utf-8"))["status"] == "trusted"


def test_a_script_without_accepted_edits_is_not_stored(tmp_path: Path) -> None:
    from samcloud.assistant.learned_tools import LearnedTools
    from samcloud.assistant.scripts import store

    library = tmp_path / "library"
    meta, _state = store.register_candidate("outdoor", "probe", "measure only", SCRIPT)
    usage = {meta["id"]: {"calls": 1, "ok_calls": 1, "accepted": 0, "rejected": 1}}
    block = LearnedTools(None, "site", "outdoor", _settings(review_learned_dir=str(library)),
                         project_hash="p").finish(None, script_usage=usage)
    assert block["stored"] == 0 and not (library / "scripts").exists()


# ------------------------------------------------------------------------------------------------ 6. indoor DXF
def test_an_indoor_custom_element_is_drawn_in_the_indoor_dxf_with_its_ifc_element() -> None:
    from assistant_synthetic import make_plan, make_result

    from samcloud.assistant.edits import Proposal
    from samcloud.dxf.plan_sync import build_level_scene, dxf_ifc_differences, sync_result_with_plan

    plan = make_plan()
    proposal = Proposal(plan)
    changes = proposal.apply(EditOp("add_custom_element", None, {
        "name": "Kamin", "category": "building_part", "placement": {"x": 3.0, "y": 3.5},
        "parts": [{"type": "box", "size": [1.2, 0.5, 1.0], "at": [0.0, 0.0, 0.0]},
                  {"type": "box", "size": [0.5, 0.4, 1.5], "at": [0.0, 0.0, 1.0]}]}))
    item_id = changes[0].element_id
    edited = proposal.plan
    scene = build_level_scene(edited)
    out, report = sync_result_with_plan(make_result(edited), edited, scene)
    tag = next(element.id for element in scene.elements.values() if str(element.tag) == item_id)
    drawn = [entity for entities in out.layers.values() for entity in entities
             if entity.get("_element_id") in (item_id, tag)]
    assert drawn and item_id in report["furniture"]
    after = dxf_ifc_differences(out, scene, edited.units_per_metre)
    assert after["missing_in_dxf"] == [] and after["missing_in_ifc"] == [] and after["height"] == []
