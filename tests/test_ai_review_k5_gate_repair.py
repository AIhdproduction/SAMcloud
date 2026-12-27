# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic AI review: the end gate gives its findings back to the model before it takes turns back.

* the end gate builds its finding list (check, before / after, turn, edits, elements, planned take-back) and asks the
  model in a repair turn BEFORE anything is taken back;
* ``G1 fix``: a repair edit fixes the finding, the original turn stays, ``gate_repair.fixed`` counts it;
* ``G1 undo`` / no answer / a broken answer / a failed turn: the take-back as before;
* ``G1 keep: <reason>`` stays only when the system measurement (photo realism + thin cloud) supports it; a hard veto
  is taken back anyway;
* at most ``review_gate_repair_rounds`` rounds, then the gate decides;
* the same behaviour with an Ollama and a Claude-subscription provider profile (full review run, fake providers);
* outdoor: the same rounds for a site;
* ``end_gate_undone`` (edit id, turn, reason) in the report and the reason on the edit record in edits.json;
* the outdoor scene overview no longer fails with "x and y must be the same size" (facade band subsampling).

Synthetic projects, fake providers / scorecards / realism only: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review, review_learning
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, Proposal, find_element
from samcloud.assistant.gate_repair import parse_answers, repair_prompt, run_gate_repair
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.score_guard import ScoreGuard
from test_assistant_agent import FakeProvider, call, say
from test_assistant_score_guard import PlanQuality, _thickness

CREDS = {"openai_api_key": "sk-test-DUMMY-0000"}


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "0")
    return tmp_path


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    values: dict[str, Any] = {"enabled": True, "auto_review": True, "provider": "openai", "model": "fake-model",
                              "cost_limit_request_usd": 0.0, "cost_limit_project_day_usd": 0.0, "review_batch_size": 6,
                              **overrides}
    return ai_settings.AssistantSettings(**values)


def _check(check_id: str, score: float, ids: list[str] | None = None) -> Check:
    return Check(id=check_id, title_de=check_id, title_en=check_id.split(".")[1], weight=1.0, score=score,
                 passed=score >= 0.999, details=f"{check_id} details", element_ids=list(ids or []))


def _card(checks: list[Check]) -> Scorecard:
    return Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score(checks), checks=checks, seconds=0.0)


class Realism:
    def __init__(self, fn: Callable[[Any], dict[str, float]]) -> None:
        self.fn = fn

    def scores(self, model: Any) -> dict[str, float]:
        return dict(self.fn(model))


def _guard(project: Path, score: Callable[[Any], Scorecard | None],
           realism: Callable[[Any], dict[str, float]] | None, logs: list[str],
           thin: bool | None = True) -> tuple[ScoreGuard, IndoorDomain]:
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=score, log=logs.append)
    guard.thin_judge = lambda element_id, model, cloud: thin
    guard.start(score(base), base)
    if realism is not None:
        guard.attach_realism(Realism(realism), base, 0.03)
    return guard, domain


def _turn(guard: ScoreGuard, domain: IndoorDomain, ops: list[EditOp], label: str = "") -> Proposal:
    proposal = domain.new_proposal(domain.load_base())
    for op in ops:
        proposal.apply(op)
    History.load(domain.project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.next_label = label
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    return proposal


def _report() -> SimpleNamespace:
    return SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[],
                           photo_not_checked=[], photo_review=[], notes=[], edit_ids=[], applied_edits=0, elements=[],
                           status="ok", reason="", gate_repair={}, end_gate_undone=[])


def _thick(plan: Any) -> bool:
    return float(find_element(plan, "W001")[1].thickness_m) > 0.31


def _w5(plan: Any) -> bool:
    return float(find_element(plan, "W005")[1].thickness_m) > 0.21


THICK_W001 = EditOp("set_wall_thickness", "W001", {"thickness_m": 0.34, "chain": False}, evidence="points",
                    evidence_source="declared")
FIX_W005 = EditOp("set_wall_thickness", "W005", {"thickness_m": 0.24, "chain": False}, evidence="points",
                  evidence_source="declared")


def _ceiling_card(hard: bool = False) -> Callable[[Any], Scorecard]:
    """W001 thick lowers a check that blames O001 (an element the turn did not change: an open regression); a thicker
    W005 repairs it without undoing the W001 turn.  ``hard``: the check is a hard limit (walls_closed_3d)."""
    check_id = "indoor.walls_closed_3d" if hard else "indoor.ceiling_closed"

    def card(plan: Any) -> Scorecard:
        broken = _thick(plan) and not _w5(plan)
        return _card([_check(check_id, 0.9 if broken else 1.0, ["O001"] if broken else []),
                      _check("indoor.furniture_fit", 0.8), _check("indoor.extent", 1.0)])

    return card


def _answer(text: str | None, *, error: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(reply=text or "", tool_log=[], error=error)


def _row(state_or_report: dict[str, Any], check: str) -> dict[str, Any]:
    return next(row for row in state_or_report["findings"] if row["check"] == check)


# ------------------------------------------------------------------------------------------- finding list, undo

def test_end_gate_lists_its_findings_and_asks_the_model_before_taking_back(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []
    guard, domain = _guard(project, _ceiling_card(), None, logs)
    _turn(guard, domain, [THICK_W001])
    edit_id = History.load(project, LEVEL_ID).active_edits()[0]["id"]
    asked: list[tuple[str, int, str, bool]] = []

    def ask(prompt: str, calls: int, label: str) -> Any:
        asked.append((prompt, calls, label, _thick(domain.load_base())))
        return _answer("G1 undo")

    state = run_gate_repair(guard, ask, settings=_settings(), log=logs.append, kind="indoor")

    assert len(asked) == 1 and asked[0][3] is True  # the turn is still applied while the model is asked
    prompt, calls, label, _ = asked[0]
    assert prompt.startswith("END GATE 1/2") and calls == 24 and label == "gate repair 1/2"
    assert "G1 indoor.ceiling_closed 1.00 -> 0.90 (turn 1) | blames O001 | turn changed" in prompt
    assert "planned: undo turn 1" in prompt and "G1 keep: <reason with a measured value>" in prompt
    row = _row(state, "indoor.ceiling_closed")
    assert row["answer"] == "undo" and row["outcome"] == "undo accepted" and row["turns"] == [1]
    assert edit_id in row["edits"] and "O001" in row["elements"] and "W001" in row["elements"]

    guard.finalize()
    assert not _thick(domain.load_base())
    report = _report()
    guard.apply_to_report(report)
    final = _row(report.gate_repair, "indoor.ceiling_closed")
    assert final["outcome"] == "undone" and final["note"] == "undo accepted" and report.gate_repair["undone"] >= 1
    assert report.gate_repair["rounds"] == 1 and report.gate_repair["fixed"] == 0
    assert report.end_gate_undone[0]["edit_id"] == edit_id and report.end_gate_undone[0]["turn"] == 1
    assert report.end_gate_undone[0]["reason"] == "end gate: indoor.ceiling_closed 1.00 -> 0.90"
    assert "W001" in report.end_gate_undone[0]["elements"]
    record = History.load(project, LEVEL_ID).edit(edit_id)
    assert record["status"] == "undone" and record["end_gate_reason"] == "end gate: indoor.ceiling_closed 1.00 -> 0.90"


def test_a_fix_answer_whose_repair_edit_fixes_the_finding_keeps_the_original_turn(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []
    guard, domain = _guard(project, _ceiling_card(), None, logs)
    _turn(guard, domain, [THICK_W001])
    assert guard.pending

    def ask(prompt: str, calls: int, label: str) -> Any:
        _turn(guard, domain, [FIX_W005], label=label)  # a normal turn: QA-stored, judged by the score guard
        return SimpleNamespace(reply="G1 fix", tool_log=[{"tool": "set_wall_thickness", "ok": True}], error=None)

    state = run_gate_repair(guard, ask, settings=_settings(), log=logs.append, kind="indoor")

    assert _row(state, "indoor.ceiling_closed")["outcome"] == "fixed" and state["fixed"] >= 1 and state["rounds"] == 1
    guard.finalize()
    plan = domain.load_base()
    assert _thick(plan) and _w5(plan)  # the original turn and the repair stay
    report = _report()
    guard.apply_to_report(report)
    assert report.gate_repair["fixed"] >= 1 and report.gate_repair["undone"] == 0 and not report.end_gate_undone
    assert "the AI fixed the regression of turn 1" in "\n".join(logs)
    assert len(History.load(project, LEVEL_ID).active_edits()) == 2


@pytest.mark.parametrize("answer", [_answer(""), _answer("I would rather not change anything."), _answer("G1 maybe"),
                                    _answer("G7 fix"), None, _answer("G1 fix", error="provider failed")],
                         ids=["empty", "prose", "unknown-word", "unknown-id", "no-turn", "error"])
def test_undo_no_answer_or_a_broken_answer_takes_the_turn_back_as_before(answer: Any, tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []
    guard, domain = _guard(project, _ceiling_card(), None, logs)
    _turn(guard, domain, [THICK_W001])
    calls: list[str] = []

    def ask(prompt: str, tool_calls: int, label: str) -> Any:
        calls.append(label)
        return answer

    state = run_gate_repair(guard, ask, settings=_settings(), log=logs.append, kind="indoor")
    guard.finalize()

    assert calls == ["gate repair 1/2"]  # no usable answer: no second round
    assert not _thick(domain.load_base())
    assert _row(state, "indoor.ceiling_closed")["outcome"].startswith("no answer")
    report = _report()
    guard.apply_to_report(report)
    assert _row(report.gate_repair, "indoor.ceiling_closed")["outcome"] == "undone"
    assert "turn 1 taken back at the end (open regression" in "\n".join(logs)


# ------------------------------------------------------------------------------------------------------- keep

@pytest.mark.parametrize(("after", "kept"), [(0.85, True), (0.5, False)], ids=["supported", "not-supported"])
def test_keep_stays_only_when_the_photo_measurement_in_a_thin_cloud_supports_it(after: float, kept: bool,
                                                                                tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []
    guard, domain = _guard(project, _ceiling_card(), lambda plan: {"W001": after if _thick(plan) else 0.5}, logs,
                           thin=True)
    _turn(guard, domain, [THICK_W001])
    state = run_gate_repair(
        guard, lambda prompt, calls, label: _answer("G1 keep: photo realism of W001 0.50 -> 0.85, thin cloud\nG2 undo"),
        settings=_settings(), log=logs.append, kind="indoor")
    row = _row(state, "indoor.ceiling_closed")
    assert row["answer"].startswith("keep: photo realism of W001")
    guard.finalize()
    report = _report()
    guard.apply_to_report(report)
    final = _row(report.gate_repair, "indoor.ceiling_closed")
    if kept:
        assert row["outcome"] == "kept" and "photo realism 0.50 -> 0.85" in row["measured"]
        assert "cloud thin there" in row["measured"]
        assert _thick(domain.load_base()) and final["outcome"] == "kept" and report.gate_repair["kept"] >= 1
        assert not report.end_gate_undone
        assert "kept in the gate repair" in "\n".join(logs)
    else:
        assert row["outcome"].startswith("keep refused") and "photo realism 0.50 -> 0.50" in row["outcome"]
        assert not _thick(domain.load_base()) and final["outcome"] == "undone"


def test_keep_against_a_hard_veto_is_taken_back_anyway(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []
    guard, domain = _guard(project, _ceiling_card(hard=True), lambda plan: {"W001": 0.9 if _thick(plan) else 0.5},
                           logs, thin=True)
    _turn(guard, domain, [THICK_W001])
    findings = guard.gate_findings()
    assert findings[0]["check"] == "indoor.walls_closed_3d" and findings[0]["hard"]
    assert "HARD" in repair_prompt(findings, kind="indoor")
    state = run_gate_repair(guard, lambda prompt, calls, label: _answer("G1 keep: photo realism 0.50 -> 0.90"),
                            settings=_settings(), log=logs.append, kind="indoor")
    assert _row(state, "indoor.walls_closed_3d")["outcome"] == "keep refused: hard limit (not negotiable)"
    guard.finalize()
    assert not _thick(domain.load_base())
    report = _report()
    guard.apply_to_report(report)
    assert _row(report.gate_repair, "indoor.walls_closed_3d")["outcome"] == "undone"
    assert report.end_gate_undone[0]["reason"] == "end gate: indoor.walls_closed_3d 1.00 -> 0.90"


# ----------------------------------------------------------------------------------------------------- rounds

@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_at_most_n_rounds_then_the_gate_decides(rounds: int, tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []
    guard, domain = _guard(project, _ceiling_card(), None, logs)
    _turn(guard, domain, [THICK_W001])
    calls: list[str] = []

    def ask(prompt: str, tool_calls: int, label: str) -> Any:  # says "fix" but changes nothing
        calls.append(label)
        return SimpleNamespace(reply="G1 fix\nG2 fix\nG3 fix", tool_log=[{"tool": "element_photos", "ok": True}],
                               error=None)

    state = run_gate_repair(guard, ask, settings=_settings(review_gate_repair_rounds=rounds), log=logs.append,
                            kind="indoor")
    assert calls == [f"gate repair {n}/{rounds}" for n in range(1, rounds + 1)]
    assert state["rounds"] == rounds and state["calls_used"] == rounds
    assert _row(state, "indoor.ceiling_closed")["outcome"] == "fix did not repair it"
    guard.finalize()
    assert not _thick(domain.load_base())


def test_the_call_pool_and_the_switch_bound_the_repair(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    guard, domain = _guard(project, _ceiling_card(), None, [])
    _turn(guard, domain, [THICK_W001])
    seen: list[int] = []

    def ask(prompt: str, tool_calls: int, label: str) -> Any:
        seen.append(tool_calls)
        return SimpleNamespace(reply="G1 fix", tool_log=[{"tool": "x", "ok": True}] * 5, error=None)

    run_gate_repair(guard, ask, settings=_settings(review_gate_repair_calls=6, review_gate_repair_rounds=4))
    assert seen == [6, 1]  # 5 calls used in round 1, 1 left for round 2, then the pool is empty
    off = run_gate_repair(guard, ask, settings=_settings(review_gate_repair=False))
    assert off["rounds"] == 0 and not off["findings"] and len(seen) == 2
    assert ai_settings.AssistantSettings().review_gate_repair is True
    assert ai_settings.AssistantSettings().review_gate_repair_rounds == 2
    assert ai_settings.AssistantSettings().review_gate_repair_calls == 24


def test_answers_are_read_line_by_line() -> None:
    reply = ("Checked the photos.\nG1 fix\n**G2 keep: depth 0.41 -> 0.78 in 3 views, thin cloud**\n- G3: undo\n"
             "G1 undo\nG9 keep: not asked")
    assert parse_answers(reply, {"G1", "G2", "G3"}) == {
        "G1": ("fix", ""), "G2": ("keep", "depth 0.41 -> 0.78 in 3 views, thin cloud"), "G3": ("undo", "")}
    assert parse_answers("g2 KEEP: thin cloud, realism +0.3 G3 undo", {"G2", "G3"}) == {
        "G2": ("keep", "thin cloud, realism +0.3"), "G3": ("undo", "")}
    assert parse_answers("", {"G1"}) == {}


# ------------------------------------------------------------------------------- full review, provider profiles

class GateScripted(FakeProvider):
    """Batch: W002 to 0.25 (lowers rooms_enclosed, blames O001: an open regression); the gate repair turn sets it back
    to 0.30 and answers ``G1 fix`` (or only answers ``answer``)."""

    def __init__(self, answer: str = "G1 fix", fix: bool = True) -> None:
        super().__init__([])
        self.moved = False
        self.gate_prompts: list[str] = []
        self.logs: list[str] = []
        self.answer = answer
        self.fix = fix

    def chat(self, messages: Any, tools: Any, **kwargs: Any) -> Any:
        prompt = next(str(m.content) for m in reversed(messages) if m.role == "user")
        if not self.script:
            if not self.moved and "Review batch" in prompt and '"W002"' in prompt:
                self.moved = True
                self.script = [call("set_wall_thickness", target="W002", thickness_m=0.25, chain=False, reason="measured"),
                               say('REVIEW {"elements": [], "suggestions": []}')]
            elif "END GATE" in prompt and prompt not in self.gate_prompts:
                self.gate_prompts.append(prompt)
                fix = [call("set_wall_thickness", target="W002", thickness_m=0.30, chain=False,
                            reason="gate repair G1")] if self.fix else []
                self.script = [*fix, say(self.answer)]
            else:
                self.script = [say('REVIEW {"elements": [], "suggestions": []}')]
        return super().chat(messages, tools, **kwargs)


def _review_run(provider_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> tuple[Any, Any, Path]:
    project = make_project(tmp_path / provider_name, with_cloud=True)
    provider = GateScripted(**kwargs)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review, "_free_vram_gb", lambda: None)
    monkeypatch.setattr(review_learning, "_quality", lambda: PlanQuality())
    creds = {"ollama_url": "http://127.0.0.1:9"} if provider_name == "ollama" else {"claude_oauth_token": "x", **CREDS}
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(provider=provider_name),
                               creds=creds, logger=provider.logs.append)
    return report, provider, project


def test_the_gate_repair_behaves_the_same_with_an_ollama_and_a_claude_code_profile(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def digest(run: tuple[Any, Any, Path]) -> dict[str, Any]:
        report, provider, project = run
        return {"profile": report.provider_profile.get("provider"),
                "gate": [(row["check"], row["answer"], row["outcome"]) for row in report.gate_repair["findings"]],
                "rounds": report.gate_repair["rounds"], "fixed": report.gate_repair["fixed"],
                "undone": report.gate_repair["undone"], "end_gate_undone": len(report.end_gate_undone),
                "w002": _thickness(IndoorDomain(project, LEVEL_ID).load_base(), "W002"),
                "prompts": len(provider.gate_prompts), "edits": len(History.load(project, LEVEL_ID).active_edits())}

    local = digest(_review_run("ollama", tmp_path, monkeypatch))
    cloud = digest(_review_run("claude_code", tmp_path, monkeypatch))
    assert local["profile"] == "ollama" and cloud["profile"] == "claude_code"
    assert local["prompts"] == 1 and local["rounds"] == 1
    assert ("indoor.rooms_enclosed", "fix", "fixed") in local["gate"]
    assert local["fixed"] >= 1 and local["undone"] == 0 and local["end_gate_undone"] == 0
    assert local["w002"] == pytest.approx(0.30) and local["edits"] == 2  # the batch turn and the repair stay
    assert {key: value for key, value in local.items() if key != "profile"} == {
        key: value for key, value in cloud.items() if key != "profile"}


def test_a_full_review_reports_end_gate_undone_with_edit_turn_and_reason(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    report, provider, project = _review_run("openai", tmp_path, monkeypatch, answer="G1 undo", fix=False)
    assert len(provider.gate_prompts) == 1, "\n".join(provider.logs)
    assert "G1 indoor.rooms_enclosed 1.00 -> 0.60" in provider.gate_prompts[0]
    assert _thickness(IndoorDomain(project, LEVEL_ID).load_base(), "W002") == pytest.approx(0.30)
    row = _row(report.gate_repair, "indoor.rooms_enclosed")
    assert row["answer"] == "undo" and row["outcome"] == "undone"
    undone = report.end_gate_undone
    assert [item["turn"] for item in undone] == [1] and undone[0]["reason"] == "end gate: indoor.rooms_enclosed 1.00 -> 0.60"
    assert History.load(project, LEVEL_ID).edit(undone[0]["edit_id"])["status"] == "undone"
    data = json.loads(json.dumps(report.to_dict()))  # in the report file / the pipeline report dict
    assert data["end_gate_undone"][0]["edit_id"] == undone[0]["edit_id"] and data["gate_repair"]["undone"] >= 1


# ------------------------------------------------------------------------------------------------------ outdoor

def test_outdoor_the_gate_repair_asks_before_the_site_turn_is_taken_back(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from assistant_outdoor_synthetic import copy_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_edits import kind_of

    monkeypatch.setattr("samcloud.assistant.visible_guard.check_outdoor", lambda *_a: set())  # the synthetic scan shows this fence
    project = copy_project(tmp_path / "site")
    elements = OutdoorDomain(project, "site", mode="outdoor").load_base().elements
    fence = next(e.id for e in elements.values() if kind_of(e) == "fence")
    other = next(e.id for e in elements.values() if e.id != fence and kind_of(e) == "building")
    empty = say('REVIEW {"elements": [], "suggestions": []}')

    class Scripted(FakeProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.done = False
            self.gate: list[str] = []

        def chat(self, messages: Any, tools: Any, **kwargs: Any) -> Any:
            prompt = next(str(m.content) for m in reversed(messages) if m.role == "user")
            if not self.script:
                if not self.done and f'"{fence}"' in prompt and "Review batch" in prompt:
                    self.done = True
                    self.script = [call("delete_fence", target=fence, reason="looks like a phantom"), empty]
                elif "END GATE" in prompt:
                    self.gate.append(prompt)
                    self.script = [say("G1 undo")]
                else:
                    self.script = [empty]
            return super().chat(messages, tools, **kwargs)

    class SiteQuality(PlanQuality):
        def compute_scorecard(self, project_dir: Path, scope: str, *, kind: str, plan: Any = None) -> Scorecard:
            present = fence in plan.elements  # deleting the fence leaves a gap the check blames on the building
            checks = [Check(id="outdoor.fence_continuity", title_de="x", title_en="Fence continuity", weight=1.0,
                            score=1.0 if present else 0.6, passed=present, details="gap next to the building",
                            element_ids=[] if present else [other]),
                      Check(id="outdoor.no_degenerate", title_de="x", title_en="No degenerate", weight=1.0, score=1.0,
                            passed=True, details="", element_ids=[])]
            return Scorecard(kind=kind, scope=scope, score=weighted_score(checks), checks=checks, seconds=0.01)

    provider = Scripted()
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review_learning, "_quality", lambda: SiteQuality())
    report = review.run_review(project, "site", kind="outdoor", settings=_settings(), creds=CREDS,
                               logger=lambda _m: None)

    assert provider.done and len(provider.gate) == 1
    assert "G1 outdoor.fence_continuity 1.00 -> 0.60" in provider.gate[0] and other in provider.gate[0]
    assert fence in OutdoorDomain(project, "site", mode="outdoor").load_base().elements  # taken back after "undo"
    assert _row(report.gate_repair, "outdoor.fence_continuity")["outcome"] == "undone"
    assert report.end_gate_undone[0]["reason"] == "end gate: outdoor.fence_continuity 1.00 -> 0.60"


# --------------------------------------------------------------------------------------------- scene overview

def test_outdoor_overview_facades_with_more_points_than_the_scatter_limit(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a facade band with more points than MAX_SCATTER_POINTS subsampled the points but not their facade
    coordinate -> "ValueError: x and y must be the same size" (17x in a drone run, no scene overview at all)."""
    from assistant_outdoor_synthetic import copy_project
    from samcloud.assistant.visual import overview

    import numpy as np

    project = copy_project(tmp_path / "site")
    monkeypatch.setattr(overview, "MAX_SCATTER_POINTS", 40)  # every facade band of the synthetic site is larger
    index = overview.build_overview(project, "site", "outdoor", force=True)
    facades = [image for image in index["images"] if image["kind"] == "facade"]
    assert len(facades) == 4
    xyz, codes, along = overview._subsample_with(np.zeros((100, 3)), np.zeros(100), np.arange(100.0), 40)
    assert len(xyz) == len(codes) == len(along) == 40
    assert set(along.tolist()) <= set(range(100))
