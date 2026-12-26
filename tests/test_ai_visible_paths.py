# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Every automatic way keeps what the scan shows: the auto stage, the salvage of a rejected turn, the take-backs and the
end rules of the score guard.  A deletion and its replacement stay or go together.  Synthetic project, fake scorecards."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import agent, auto_stage
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.score_guard import ScoreGuard

TABLE = {"name_de": "Tisch", "name_en": "Table", "category": "building_part", "placement": {"x": 1.6, "y": 1.4},
         "parts": [{"type": "box", "size": [1.25, 0.85, 0.76], "at": [0, 0, 0]}]}


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))


def _domain(tmp_path: Path) -> IndoorDomain:
    return IndoorDomain(make_project(tmp_path, with_cloud=True), LEVEL_ID)


def _replace() -> list[EditOp]:
    return [EditOp("add_custom_element", None, copy.deepcopy(TABLE)), EditOp("delete_furniture", "F001", {})]


def _names(plan: Any) -> list[str]:
    return sorted("new" if item.id != "F001" else "F001" for item in plan.furniture)


def _card(plan: Any, bad: Any, *, check_id: str = "indoor.furniture_fit", cut: bool = False) -> Scorecard:
    blamed = bad(plan)
    checks = [Check(id="indoor.wall_face_fit", title_de="x", title_en="walls", weight=1.0, score=1.0, passed=True, details="", element_ids=[])]
    checks.append(Check(id=check_id, title_de="x", title_en="fit", weight=1.0, score=0.5 if blamed else 1.0, passed=not blamed,
                        details="", element_ids=list(blamed), skipped=cut, metrics={"unfinished": True} if cut else {}))
    return Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score(checks), checks=checks, seconds=0.0)


# ------------------------------------------------------------------------------------------------------------ auto stage
def _auto(project: Path, monkeypatch: pytest.MonkeyPatch, edits: list[dict[str, Any]], **more: Any) -> tuple[dict[str, Any], list[str]]:
    from samcloud.assistant.settings import AssistantSettings

    entry = SimpleNamespace(id="x", status="auto", definition={"code": "", "name": "x"}, manifest={"trigger": {}})
    calls: list[str] = []
    library = SimpleNamespace(repo_root=None, script_entries=lambda _kind: [entry], retire=lambda *_a: calls.append("retired"),
                              record_auto_run=lambda _id, _run: calls.append("run") or "")
    monkeypatch.setattr("samcloud.assistant.learned_tools.trigger_matches", lambda *_a: (True, "test"))
    monkeypatch.setattr(auto_stage, "_qa", lambda *_a: SimpleNamespace(ok=True, new_findings=[]))
    settings = AssistantSettings()
    settings.review_depth = settings.review_visual_flow = False
    report = auto_stage.run_auto_stage(project, LEVEL_ID, "indoor", settings, library=library,
                                       runner=lambda *_a: {"ok": True, "edits": edits}, **more)
    return report["runs"][0], calls


def test_a_proven_script_does_not_delete_a_scanned_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    row, _calls = _auto(project, monkeypatch, [{"op": "delete_furniture", "target": "F001", "reason": "moved to its scanned points"}], scorer=lambda _model: None)
    assert row["status"] == "skipped" and row["refused"] == 1 and "visible in the scan" in row["reason"]
    assert _names(IndoorDomain(project, LEVEL_ID).load_base()) == ["F001"]


def test_a_proven_script_applies_nothing_that_needs_a_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=False)
    monkeypatch.setattr(IndoorDomain, "protect_visible", False)  # even where the deletion itself would be fine
    row, calls = _auto(project, monkeypatch, [{"op": "delete_furniture", "target": "F001", "reason": "moved to its scanned points"}], scorer=lambda _model: None)
    assert row["status"] == "needs_confirmation" and "retired" not in calls
    assert _names(IndoorDomain(project, LEVEL_ID).load_base()) == ["F001"]


MOVE = [{"op": "move_furniture", "target": "F001", "params": {"dx_m": 0.05, "dy_m": 0.0}, "reason": "moved to its scanned points"}]


@pytest.mark.parametrize("cut_before", [False, True])
def test_the_auto_stage_applies_nothing_when_a_hard_check_was_cut_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     cut_before: bool) -> None:
    project = make_project(tmp_path, with_cloud=True)
    start = _names(IndoorDomain(project, LEVEL_ID).load_base())
    cards = iter([cut_before, True])

    def scorer(plan: Any) -> Scorecard:
        return _card(plan, lambda _plan: [], check_id="indoor.furniture_overlap", cut=next(cards))

    row, calls = _auto(project, monkeypatch, copy.deepcopy(MOVE), scorer=scorer)
    assert row["status"] == "not_judged" and "indoor.furniture_overlap" in row["reason"]
    assert row["incomplete"] == ["indoor.furniture_overlap"] and "retired" not in calls
    assert not (project / "products" / "assistant" / LEVEL_ID / "edits.json").exists() and start == ["F001"]
    cards = iter([False, False])
    assert _auto(project, monkeypatch, copy.deepcopy(MOVE), scorer=scorer)[0]["status"] == "applied"


# --------------------------------------------------------------------------------------------- salvage of a rejected turn
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("bad", ["replacement", "deletion", "wall"])
def test_the_salvage_keeps_a_deletion_only_with_its_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                bad: str, grouped: bool) -> None:
    domain = _domain(tmp_path)
    base = domain.load_base()
    ctx = SimpleNamespace(proposal=domain.new_proposal(base), cloud_or_none=lambda: None)
    for op in [EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False}), *_replace()]:
        ctx.proposal.apply(op)

    def qa(_domain: Any, trial: Any, _base: Any, _dir: Any) -> Any:
        ops = [op.op for op in trial.ops]
        fails = {"replacement": "add_custom_element" in ops, "deletion": "delete_furniture" in ops, "wall": "set_wall_thickness" in ops}[bad]
        return SimpleNamespace(ok=not fails, new_findings=[] if not fails else [{"check": "x"}])

    monkeypatch.setattr(agent, "_domain_qa", qa)
    if grouped:
        monkeypatch.setattr(agent, "SALVAGE_MAX_OPS", 1)
    result = SimpleNamespace(rejected_findings=[], qa=None, rejected_changes=0)
    assert agent._salvage(result, ctx, domain, base, tmp_path)
    assert _names(ctx.proposal.plan) == (["new"] if bad == "wall" else ["F001"])
    assert [op.op for op in ctx.proposal.ops] == (["add_custom_element", "delete_furniture"] if bad == "wall" else ["set_wall_thickness"])


def test_a_pair_that_only_passes_the_qa_together_is_salvaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    domain = _domain(tmp_path)
    base = domain.load_base()
    ctx = SimpleNamespace(proposal=domain.new_proposal(base), cloud_or_none=lambda: None)
    for op in [*_replace(), EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False})]:
        ctx.proposal.apply(op)
    monkeypatch.setattr(agent, "_domain_qa", lambda _d, trial, _b, _w: SimpleNamespace(  # two tables overlap, the wall is wrong
        ok=len(trial.plan.furniture) == 1 and "set_wall_thickness" not in [op.op for op in trial.ops], new_findings=[]))
    result = SimpleNamespace(rejected_findings=[], qa=None, rejected_changes=0)
    assert agent._salvage(result, ctx, domain, base, tmp_path) and _names(ctx.proposal.plan) == ["new"]


# ----------------------------------------------------------------------------------------------------------- score guard
def _guard(domain: IndoorDomain, score: Any) -> tuple[ScoreGuard, list[str]]:
    logs: list[str] = []
    guard = ScoreGuard(project=domain.project, scope=LEVEL_ID, kind="indoor", domain=domain, score=score, log=logs.append)
    base = domain.load_base()
    guard.start(score(base), base)
    return guard, logs


def _turn(guard: ScoreGuard, domain: IndoorDomain, ops: list[EditOp]) -> None:
    proposal = domain.new_proposal(domain.load_base())
    for op in ops:
        proposal.apply(op)
    History.load(domain.project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)


@pytest.mark.parametrize("blame_both", [False, True])
def test_taking_the_replacement_back_brings_the_deleted_table_back(tmp_path: Path, blame_both: bool) -> None:
    domain = _domain(tmp_path)

    def bad(plan: Any) -> list[str]:
        new = [item.id for item in plan.furniture if item.id != "F001"]
        return new + (["F001"] if new and blame_both else [])

    guard, _logs = _guard(domain, lambda plan: _card(plan, bad))
    _turn(guard, domain, [EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False}), *_replace()])
    plan = domain.load_base()
    assert _names(plan) == ["F001"] and plan.walls[0].thickness_m == pytest.approx(0.25)


def test_the_end_rules_take_a_later_deletion_back_with_the_replacement(tmp_path: Path) -> None:
    domain = _domain(tmp_path)
    low = {"now": False}

    def bad(plan: Any) -> list[str]:
        return [item.id for item in plan.furniture if item.id != "F001"] if low["now"] else []

    guard, logs = _guard(domain, lambda plan: _card(plan, bad))
    _turn(guard, domain, _replace()[:1])
    _turn(guard, domain, [EditOp("set_wall_thickness", "W001", {"thickness_m": 0.25, "chain": False}), _replace()[1]])
    assert _names(domain.load_base()) == ["new"]
    low["now"] = True  # the check only sees the new table at the end
    guard.current = None
    guard.turns[0].delta = -5.0
    guard.finalize()
    plan = domain.load_base()
    assert _names(plan) == ["F001"], logs
    assert plan.walls[0].thickness_m == pytest.approx(0.25)  # the other edit of that turn stays


def test_a_regression_the_end_does_not_disprove_is_taken_back_and_reported(tmp_path: Path) -> None:
    from samcloud.assistant.score_guard import Regression

    domain = _domain(tmp_path)
    state = {"cut": False}

    def moved(plan: Any) -> list[str]:
        return ["F001"] if min(point[0] for point in plan.furniture[0].footprint) != 1.0 else []

    guard, logs = _guard(domain, lambda plan: _card(plan, lambda _plan: [], check_id="indoor.furniture_overlap", cut=state["cut"]))
    _turn(guard, domain, [EditOp("move_furniture", "F001", {"dx_m": 0.05, "dy_m": 0.0})])
    guard.pending.append(Regression("indoor.furniture_overlap", "overlap", 1.0, 0.5, guard.turn, "turn 1", "", ["F001"]))
    assert moved(domain.load_base())
    state["cut"], guard.current = True, None
    guard.finalize()
    assert not moved(domain.load_base()), logs
    report = SimpleNamespace(score_incomplete=[], notes=[], edit_ids=[], applied_edits=1, elements=[], status="ok", reason="")
    guard.apply_to_report(report)
    assert report.score_incomplete == ["indoor.furniture_overlap"]
