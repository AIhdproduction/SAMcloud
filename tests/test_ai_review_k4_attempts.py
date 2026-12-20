# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Attempts per target (the model tries variants, SAMcloud measures, the best one is applied) and the DXF = IFC =
plan consistency of the export (a hard check of the score guard).

Synthetic project, synthetic depth maps, fake scorecards: no GPU, no LLM, no real project, no pipeline export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, TABLE_BOX, make_plan, make_project
from samcloud.assistant import export_consistency, review_depth
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.attempts import TOOL, Attempts
from samcloud.assistant.domains.base import TIER_FULL
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, Proposal, find_element
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.review_depth import DepthJudge
from samcloud.assistant.score_guard import ScoreGuard
from samcloud.assistant.tool_budget import ToolBudget
from samcloud.assistant.tools import ToolContext
from test_ai_review_k4_depth import table_source


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    review_depth.clear()
    return tmp_path


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    return ai_settings.AssistantSettings(**{"enabled": True, "auto_review": True, "provider": "openai",
                                            "model": "fake-model", **overrides})


def _setup(tmp_path: Path, **settings: Any) -> tuple[Attempts, ToolContext, IndoorDomain]:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    ctx = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain,
                      settings=_settings(**settings), project=project, level_id=LEVEL_ID)
    attempts = Attempts(domain, _settings(**settings), depth=DepthJudge(table_source(shift_x=0.3)))
    return attempts, ctx, domain


def _move(dx: float) -> list[dict[str, Any]]:
    return [{"op": "move_furniture", "target": "F001", "params": {"dx_m": dx, "dy_m": 0.0}}]


def _x0(plan: Any) -> float:
    return round(min(point[0] for point in find_element(plan, "F001")[1].footprint), 3)


def _call(attempts: Attempts, ctx: ToolContext, **arguments: Any) -> dict[str, Any]:
    return json.loads(attempts.handler(ctx, ToolCall("a", TOOL, {"target": "F001", **arguments})).content)


def test_the_attempt_loop_applies_the_best_of_three_variants_and_feeds_back_the_dropped_one(tmp_path: Path) -> None:
    attempts, ctx, _domain = _setup(tmp_path)
    first = _call(attempts, ctx, ops=_move(-0.2))
    assert first["ok"] and first["attempts_left"] == 2 and first["local_score"] < 0
    assert first["feedback"].startswith("vetoed: depth evidence of F001 got worse")
    assert _x0(ctx.proposal.plan) == pytest.approx(TABLE_BOX[0])  # measured on a copy, nothing applied
    second = _call(attempts, ctx, ops=_move(0.1))
    # the feedback of the dropped variant is part of the next prompt
    assert "Last attempt: variant 2" in second["prompt"] and "You have 1 of 3 attempts left" in second["prompt"]
    assert "Find the best solution for F001" in second["prompt"]
    third = _call(attempts, ctx, ops=_move(0.3), self_check={"verdict": "better", "reason": "edges line up"})
    assert third["decided"] == "applied" and third["applied_variant"] == 3
    assert _x0(ctx.proposal.plan) == pytest.approx(TABLE_BOX[0] + 0.3)  # applied through the edit dispatch
    assert ctx.proposal.ops[-1].op == "move_furniture" and "best of 3 variants" in ctx.proposal.ops[-1].params.get(
        "reason", "best of 3 variants")
    row = attempts.report()[0]
    assert row["attempts"] == 3 and row["best"]["variant"] == 3 and row["status"] == "applied"
    assert {item["variant"] for item in row["dropped"]} == {1, 2}
    assert "depth evidence of F001 got worse" in row["dropped"][0]["why"]
    assert row["self_checks"] == [{"variant": 3, "verdict": "better", "reason": "edges line up", "numbers": {},
                                   "disagreement": False}]


def test_the_attempt_limit_stops_and_the_self_check_disagreement_is_reported(tmp_path: Path) -> None:
    attempts, ctx, _domain = _setup(tmp_path, review_attempts_total=2)
    one = _call(attempts, ctx, ops=_move(-0.2), self_check={"verdict": "better", "reason": "looks right"})
    assert one["self_check_note"].startswith("your own verdict disagrees")
    two = _call(attempts, ctx, ops=_move(-0.1))
    assert two["decided"] == "kept_start"  # the pool is used up: no variant was better, the start stays
    three = _call(attempts, ctx, ops=_move(0.3))
    assert not three["ok"] and "decided" in three["error"]
    assert _x0(ctx.proposal.plan) == pytest.approx(TABLE_BOX[0]) and attempts.used == 2
    row = attempts.report()[0]
    assert row["status"] == "kept_start" and row["disagreements"] == 1
    # the tool uses its own pool, never the exploration budget
    budget = ToolBudget.for_turn(_settings(review_attempts_total=2), 1)
    assert budget.take("element_fit") and not budget.take("element_fit")
    assert budget.take(TOOL) and budget.take(TOOL) and not budget.take(TOOL)
    assert budget.to_dict()["attempt"] == {"limit": 2, "used": 2} and budget.used["explore"] == 1


# ------------------------------------------------------------------------------------------- DXF = IFC

def _check(check_id: str, score: float) -> Check:
    return Check(id=check_id, title_de=check_id, title_en=check_id, weight=1.0, score=score, passed=score >= 0.999,
                 details=check_id, element_ids=[])


def _consistent_plan() -> Any:
    plan = make_plan()
    for opening in plan.openings:
        if opening.id == "O001":
            opening.width_m = 0.85  # a standard door width: the exporter keeps it
    return plan


def test_a_consistent_export_is_ok_and_a_shifted_wall_or_missing_element_is_found(tmp_path: Path,
                                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.scene_builder import build_scene

    plan = _consistent_plan()
    assert export_consistency.model_consistency(plan)["ok"]
    path = tmp_path / "level.ifc"
    write_ifc(build_scene(plan), path)
    files = export_consistency.files_consistency(tmp_path, LEVEL_ID, plan, ifc_path=path)
    assert files["ok"], files["mismatches"] and files["counts"]["storeys"] == 1
    # a wall shifted by 3 cm in the IFC scene and a furniture item missing in it
    scene = build_scene(plan)
    wall = next(row for row in scene.elements.values() if row.tag == "W005")
    wall.params = wall.params.model_copy(update={"start": (4.03, 0.0), "end": (4.03, 5.0)})
    table = next(key for key, row in scene.elements.items() if row.tag == "F001")
    del scene.elements[table]
    result = export_consistency.model_consistency(plan, scene=scene)
    found = {(row["element"], row["what"]) for row in result["mismatches"]}
    assert ("W005", "axis end a") in found and ("F001", "missing in ifc") in found and not result["ok"]
    # 1 cm stays within the 2 cm tolerance
    wall.params = wall.params.model_copy(update={"start": (4.01, 0.0), "end": (4.01, 5.0)})
    assert ("W005", "axis end a") not in export_consistency.mismatch_keys(
        export_consistency.model_consistency(plan, scene=scene))
    # the DXF: a furniture outline 5 cm off its plan position
    import ezdxf

    document = ezdxf.new()
    document.appids.add("SAMCLOUD")
    x0, x1, y0, y1 = TABLE_BOX
    outline = document.modelspace().add_lwpolyline([(x0 + 0.05, y0), (x1 + 0.05, y0), (x1 + 0.05, y1), (x0 + 0.05, y1)],
                                                   close=True, dxfattribs={"layer": "A-FURN"})
    outline.set_xdata("SAMCLOUD", [(1000, "F001")])
    dxf_path = tmp_path / "plan_clean.dxf"
    document.saveas(dxf_path)
    with_dxf = export_consistency.files_consistency(tmp_path, LEVEL_ID, plan, ifc_path=path, dxf_path=dxf_path)
    assert ("F001", "position") in export_consistency.mismatch_keys(with_dxf)


def test_the_guard_takes_back_an_edit_that_makes_the_export_deviate(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim import scene_builder

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    original = scene_builder.build_scene

    def faulty(plan: Any, *args: Any, **kwargs: Any) -> Any:  # an exporter that shifts a thick W005 by 4 cm
        scene = original(plan, *args, **kwargs)
        for element in scene.elements.values():
            if element.tag == "W005" and float(element.params.thickness) > 0.25:
                start, end = element.params.start, element.params.end
                element.params = element.params.model_copy(update={"start": (start[0] + 0.04, start[1]),
                                                                   "end": (end[0] + 0.04, end[1])})
        return scene

    monkeypatch.setattr(scene_builder, "build_scene", faulty)
    card = lambda plan: Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score([_check("indoor.extent", 1.0)]),  # noqa: E731
                                  checks=[_check("indoor.extent", 1.0)], seconds=0.0)
    logs: list[str] = []
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=card, log=logs.append)
    guard.configure(_settings())
    guard.start(card(base), base)
    for thickness in (0.22, 0.30):
        proposal = domain.new_proposal(domain.load_base())
        proposal.apply(EditOp("set_wall_thickness", "W005", {"thickness_m": thickness, "chain": False}))
        History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(
            proposal, prompt="turn", provider="fake", model="m", source="ai_review")
        guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    wall = find_element(domain.load_base(), "W005")[1]
    assert float(wall.thickness_m) == pytest.approx(0.22)  # the second edit made the export deviate: taken back
    assert any("would deviate from the plan (DXF = IFC check)" in line and "W005: axis end" in line for line in logs)
    report = SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[],
                             photo_not_checked=[], photo_review=[], notes=[], edit_ids=[], applied_edits=0,
                             elements=[], status="ok", reason="", depth_evidence={}, dxf_ifc_consistency={})
    guard.apply_to_report(report)
    block = report.dxf_ifc_consistency
    assert block["model"]["taken_back"][0]["element"] == "W005"
    assert block["model"]["taken_back"][0]["what"].startswith("axis end")


def test_variant_ops_decode_json_text_and_move_a_nested_target_alongside_the_op() -> None:
    from samcloud.assistant.attempts import MAX_OPS, variant_ops

    text = json.dumps([{"op": "move_furniture", "params": {"target": "F001", "dx_m": "0.1"}}])
    assert variant_ops(text) == [{"op": "move_furniture", "params": {"dx_m": "0.1"}, "target": "F001"}]
    nested = json.dumps([{"op": "move_furniture", "target": "F001", "params": json.dumps({"dx_m": 0.1})}])
    assert variant_ops(nested)[0]["params"] == {"dx_m": 0.1}
    for bad in ("{broken", [{"op": ""}], ["move"], [{"op": "move_furniture", "target": "F001", "params": {"target": "F002"}}],
                [{"op": "x", "params": {}}] * (MAX_OPS + 1), [{"op": "x", "params": "1 + 1"}]):
        with pytest.raises(ValueError):
            variant_ops(bad)


def test_a_malformed_variant_costs_no_attempt_and_a_decided_target_gets_a_hint(tmp_path: Path) -> None:
    attempts, ctx, _domain = _setup(tmp_path)
    broken = _call(attempts, ctx, ops=[{"params": {"dx_m": 0.1}}])
    assert broken["ok"] is False and "No attempt was used" in broken["hint"] and attempts.used == 0
    _call(attempts, ctx, ops=_move(0.3))
    assert _call(attempts, ctx, finish=True)["ok"]
    again = _call(attempts, ctx, ops=_move(0.1))
    assert again["ok"] is False and "decided" in again["error"] and "check_edit" in again["hint"]
