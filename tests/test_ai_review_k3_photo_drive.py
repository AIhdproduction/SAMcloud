# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The automatic AI review: the photo edits are driven by the system, and nothing gets stricter than before the photo-edit fixes.

* the system-led photo phase builds a ``fit_furniture_from_photos`` candidate for a missing furniture instance and
  measures the image check before / after it (on a copy of the model, the measured state is put back);
* a photo candidate with a better image check in a thin cloud is accepted and reported in ``photo_accepted``;
* a photo candidate that overlaps another item over the tolerance is vetoed with the name of the check;
* a photo edit without enough consistent views (or only a declared label) is reported as "not checked" with the reason;
* a point-based edit that came through before the photo-edit fixes still comes through; the end gate no longer undoes a turn that raised
  the score because another turn caused the deficit;
* the system's own calls (photo measurements, image checks) never count against the turn's tool budget.

Synthetic projects, fake providers / scorecards / realism / photo measurements only: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from assistant_synthetic import CHAIR_BOX, LEVEL_ID, TABLE_BOX, make_project
from samcloud.assistant import edit_evidence, photo_evidence, review, review_learning, review_tools_photo
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.base import TIER_FULL
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, Proposal, find_element
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.photo_phase import PhotoPhase, handled_by, read_answers
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.score_guard import ScoreGuard
from samcloud.assistant.tools import ToolContext, dispatch
from test_assistant_agent import FakeProvider, call, say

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


def _rect(x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _evidence(kind: str = "chair", box: tuple[float, float, float, float] = CHAIR_BOX, views: int = 4,
              top: float = 0.92, thin: bool = True) -> dict[str, Any]:
    """A registered photo measurement (what ``photo_evidence`` returns for a consistent object)."""
    x0, x1, y0, y1 = box
    evidence = {"ok": True, "kind": kind, "views": [f"view_{index}.jpg" for index in range(views)],
                "footprint_m": _rect(x0, x1, y0, y1), "z_m": [0.0, top], "center_m": [(x0 + x1) / 2, (y0 + y1) / 2],
                "size_m": [x1 - x0, y1 - y0], "points_m": [], "evidence": "photo",
                "cloud": {"thin": thin}, "replaces_point_evidence": thin}
    evidence["id"] = photo_evidence.register(evidence)
    return evidence


MISSING_CHAIR = {"id": "instance-78", "instance": 78, "label": "chair", "points": 2376,
                 "bbox": {"x": [CHAIR_BOX[0], CHAIR_BOX[1]], "y": [CHAIR_BOX[2], CHAIR_BOX[3]], "z": [0.0, 0.92]}}


def _new_furniture(plan: Any) -> list[str]:
    return sorted(item.id for item in plan.furniture if item.id != "F001")


# ------------------------------------------------------------------------------------------- the photo phase

class CountingRealism:
    """Per-element photo realism of a plan; records the plans it measured (the measured state follows the last)."""

    def __init__(self, fn: Callable[[Any], dict[str, float]]) -> None:
        self.fn = fn
        self.measured: list[list[str]] = []

    def scores(self, plan: Any) -> dict[str, float]:
        self.measured.append(_new_furniture(plan))
        return dict(self.fn(plan))


def test_photo_phase_builds_a_missing_furniture_candidate_and_measures_the_image_check(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    plan = domain.load_base()
    asked: list[dict[str, Any]] = []

    def measure(arguments: dict[str, Any]) -> dict[str, Any]:
        asked.append(arguments)
        return _evidence() if arguments["kind"] == "chair" else {"ok": False, "reason": "no photo edges"}

    def apply_trial(model: Any, op: dict[str, Any]) -> tuple[Any, list[str]]:
        proposal = domain.new_proposal(model)
        changes = proposal.apply(op)
        return proposal.plan, [change.element_id for change in changes if change.change == "added"]

    realism = CountingRealism(lambda model: {"F001": 0.7, **{item: 0.82 for item in _new_furniture(model)}})
    phase = PhotoPhase(plan, measure=measure, wall_thin=lambda model, wall_id: wall_id == "W002", realism=realism,
                       apply_trial=apply_trial, settings=_settings())

    proposed = phase.build([MISSING_CHAIR])

    furniture = [item for item in proposed if item.kind == "furniture"]
    assert len(furniture) == 1
    candidate = furniture[0]
    assert candidate.op["op"] == "fit_furniture_from_photos" and candidate.op["params"]["kind"] == "chair"
    assert candidate.element == "instance-78" and candidate.views == 4 and candidate.cloud == "thin"
    # image check before / after: no element before, the new element measured on the copy of the model
    assert candidate.before is None and candidate.after == pytest.approx(0.82)
    # the search box is the instance box plus the margin
    assert asked[0]["box"]["x"][0] == pytest.approx(CHAIR_BOX[0] - 0.15)
    # measured: before (base), the trial with the chair, then the base again (the state follows the real model)
    assert realism.measured[0] == [] and ["F002"] in realism.measured and realism.measured[-1] == []
    # the thin wall W002 was measured too, its photo edges do not agree: no candidate, with the reason
    assert {"element": "W002", "label": "wall", "why": "no photo edges"} in phase.skipped
    assert phase.system_calls["photo_evidence"] == 2 and phase.system_calls["image_check"] >= 3
    block = phase.prompt_block()
    assert block.startswith("PHOTO CANDIDATES") and "P1 add chair (instance-78)" in block and "4 photo views" in block
    assert "image check - -> 0.82" in block
    assert domain.load_base().furniture[-1].id == "F001"  # nothing applied by building the candidates


def test_the_answers_of_the_model_decide_which_candidates_are_applied(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    plan = IndoorDomain(project, LEVEL_ID).load_base()
    counter = iter(range(1, 10))

    def measure(arguments: dict[str, Any]) -> dict[str, Any]:
        next(counter)
        return _evidence()

    missing = [dict(MISSING_CHAIR, id=f"instance-{index}") for index in (1, 2, 3, 4, 5)]
    phase = PhotoPhase(plan, measure=measure, settings=_settings())
    phase.build(missing)
    reply = "P1 yes\nP2: no: it is a reflection in the mirror\n- P3 adjust\nREVIEW {}"
    assert read_answers(reply)["P2"] == ("no", "it is a reflection in the mirror")
    applied = phase.settle(reply, handled_evidence={phase.candidates[3].evidence_id},
                           still_missing=["instance-1", "instance-2", "instance-3", "instance-4"])
    assert [item.cid for item in applied] == ["P1", "P3"]  # yes, and adjust without an own edit (auto)
    status = {item.cid: item.status for item in phase.candidates}
    assert status["P2"] == "rejected" and status["P4"] == "handled" and status["P5"] == "handled"
    off = PhotoPhase(plan, measure=lambda arguments: _evidence(), settings=_settings(review_photo_phase_auto=False))
    off.build([MISSING_CHAIR])
    assert off.settle("nothing to say") == [] and off.candidates[0].status == "skipped"
    evidence, targets = handled_by(SimpleNamespace(ops=[EditOp("refit_wall_from_photos", "W002", {"evidence_id": "PE9"})]))
    assert evidence == {"PE9"} and targets == {"W002"}


# --------------------------------------------------------------------------------------------- score guard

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


def _guard(project: Path, score: Callable[[Any], Scorecard | None], realism: Callable[[Any], dict[str, float]] | None,
           logs: list[str], thin: bool | None = True) -> tuple[ScoreGuard, IndoorDomain]:
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=score, log=logs.append)
    guard.thin_judge = lambda element_id, model, cloud: thin
    guard.start(score(base), base)
    if realism is not None:
        guard.attach_realism(Realism(realism), base, 0.03)
    return guard, domain


def _turn(guard: ScoreGuard, domain: IndoorDomain, ops: list[EditOp], declared: str | None = None,
          label: str = "") -> Proposal:
    """One stored turn; ``declared``: the evidence label the edit call carried (stamped like the tool dispatch)."""
    proposal = domain.new_proposal(domain.load_base())
    for op in ops:
        proposal.apply(op)
    if declared is not None:
        edit_evidence.stamp(proposal.ops, declared)
    History.load(domain.project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.next_label = label
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    return proposal


def _report() -> SimpleNamespace:
    return SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[],
                           photo_not_checked=[], photo_review=[], notes=[], edit_ids=[], applied_edits=0, elements=[],
                           status="ok", reason="")


def _x0(plan: Any, element_id: str) -> float:
    return round(min(point[0] for point in find_element(plan, element_id)[1].footprint), 3)


def test_photo_candidate_with_better_image_check_in_thin_cloud_is_accepted_and_reported(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    logs: list[str] = []

    def moved(plan: Any) -> bool:
        return abs(_x0(plan, "F001") - TABLE_BOX[0]) > 1e-6

    def card(plan: Any) -> Scorecard:  # the thin cloud's point check disagrees with the photo refit
        return _card([_check("indoor.furniture_fit", 0.6 if moved(plan) else 0.8, ["F001"] if moved(plan) else []),
                      _check("indoor.extent", 1.0)])

    guard, domain = _guard(project, card, lambda plan: {"F001": 0.78 if moved(plan) else 0.52}, logs, thin=True)
    shifted = (TABLE_BOX[0] + 0.3, TABLE_BOX[1] + 0.3, TABLE_BOX[2], TABLE_BOX[3])
    evidence = _evidence("table", shifted, views=5, top=0.75)
    _turn(guard, domain, [EditOp("fit_furniture_from_photos", "F001", {"evidence_id": evidence["id"]})], "photo",
          label="photo candidate P1")

    assert moved(domain.load_base())  # the photo refit stays although the point check fell
    guard.finalize()
    assert moved(domain.load_base())
    report = _report()
    guard.apply_to_report(report)
    assert [row["element"] for row in report.photo_accepted] == ["F001"]
    row = report.photo_accepted[0]
    assert row["result"] == "accepted" and row["source"] == "tool" and row["views"] == 5
    assert row["ops"] == ["fit_furniture_from_photos"] and row["label"] == "photo candidate P1"
    assert "photo realism 0.52 -> 0.78" in row["why"] and "cloud thin there" in row["why"]
    assert not report.photo_vetoed and not report.photo_not_checked and report.photo_review == report.photo_accepted


def test_photo_candidate_overlapping_over_the_tolerance_is_vetoed_with_the_check_name(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []

    def card(plan: Any) -> Scorecard:
        new = _new_furniture(plan)
        overlap = [item for item in new if _x0(plan, item) < TABLE_BOX[1]]
        return _card([_check("indoor.furniture_overlap", 0.6 if overlap else 1.0, ["F001", *overlap] if overlap else []),
                      _check("indoor.extent", 1.0)])

    guard, domain = _guard(project, card, lambda plan: {item: 0.85 for item in _new_furniture(plan)}, logs)
    evidence = _evidence("chair", (1.5, 2.0, 1.2, 1.7))  # half of it inside the table F001
    _turn(guard, domain, [EditOp("fit_furniture_from_photos", None, {"evidence_id": evidence["id"], "kind": "chair"})],
          "photo")

    assert _new_furniture(domain.load_base()) == []  # the photos agree, the hard limit vetoes
    report = _report()
    guard.apply_to_report(report)
    assert not report.photo_accepted
    assert len(report.photo_vetoed) == 1
    row = report.photo_vetoed[0]
    assert row["element"] == "F002" and row["check"] == "indoor.furniture_overlap" and row["taken_back"]
    assert row["why"].startswith("taken back by indoor.furniture_overlap")


def test_photo_edit_without_enough_views_is_not_checked_with_the_reason(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []
    guard, domain = _guard(project, lambda plan: _card([_check("indoor.extent", 1.0)]),
                           lambda plan: {"F001": 0.6, "W005": 0.6}, logs)
    _turn(guard, domain, [
        EditOp("move_furniture", "F001", {"dx_m": 0.2, "dy_m": 0.0}, evidence="photo", photo_views=1,
               evidence_source="tool"),  # one photo is no consensus
        EditOp("set_wall_thickness", "W005", {"thickness_m": 0.18, "chain": False}, evidence="photo",
               evidence_source="declared"),  # only the model's label
    ])
    report = _report()
    guard.apply_to_report(report)
    reasons = {row["element"]: row["why"] for row in report.photo_not_checked}
    assert set(reasons) == {"F001", "W005"} and not report.photo_accepted and not report.photo_vetoed
    assert reasons["F001"] == "only 1 consistent photo view(s), 2 needed"
    assert "only declared by the model" in reasons["W005"]
    # without a quality score and photo realism the guard judges nothing: the rows say so
    unjudged = make_project(tmp_path / "off", with_cloud=False)
    guard, domain = _guard(unjudged, lambda plan: None, None, [])
    _turn(guard, domain, [EditOp("move_furniture", "F001", {"dx_m": 0.2, "dy_m": 0.0}, evidence="photo", photo_views=3,
                                 evidence_source="tool")])
    report = _report()
    guard.apply_to_report(report)
    assert [row["result"] for row in report.photo_review] == ["not_checked"]
    assert "does not judge this run" in report.photo_not_checked[0]["why"]


# ------------------------------------------------------------------------------------------ no regression

def test_point_based_edit_that_passed_before_k2_still_passes(tmp_path: Path) -> None:
    """A point edit that improves its check stays; next to an op whose regression it causes in the same turn, only
    that op goes, and a regression that blames an element the turn did not change no longer makes the guard keep the
    culprit ops as an open task (earlier every regression of the turn became an open task)."""
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []

    def card(plan: Any) -> Scorecard:
        table_moved = abs(_x0(plan, "F001") - TABLE_BOX[0]) > 1e-6
        thick = float(find_element(plan, "W005")[1].thickness_m) > 0.25
        return _card([_check("indoor.furniture_fit", 0.9 if table_moved else 0.7),
                      _check("indoor.wall_face_fit", 0.5 if thick else 0.9, ["W005"] if thick else []),
                      _check("indoor.ceiling_closed", 0.8 if thick else 1.0, ["W003"] if thick else []),
                      _check("indoor.extent", 1.0)])

    guard, domain = _guard(project, card, None, logs)
    _turn(guard, domain, [EditOp("move_furniture", "F001", {"dx_m": 0.2, "dy_m": 0.0}, evidence="points",
                                 evidence_source="declared")])
    assert _x0(domain.load_base(), "F001") == pytest.approx(TABLE_BOX[0] + 0.2)
    _turn(guard, domain, [
        EditOp("move_furniture", "F001", {"dx_m": 0.0, "dy_m": 0.1}, evidence="points", evidence_source="declared"),
        EditOp("set_wall_thickness", "W005", {"thickness_m": 0.30, "chain": False}, evidence="points",
               evidence_source="declared"),
    ])
    plan = domain.load_base()
    assert float(find_element(plan, "W005")[1].thickness_m) == pytest.approx(0.20)  # the culprit op went at once
    assert min(point[1] for point in find_element(plan, "F001")[1].footprint) == pytest.approx(TABLE_BOX[2] + 0.1)
    text = "\n".join(logs)
    assert "took back 1 of 2 edit operations (they changed W005)" in text
    assert "indoor.ceiling_closed is back" in text and not guard.pending
    guard.finalize()
    assert _x0(domain.load_base(), "F001") == pytest.approx(TABLE_BOX[0] + 0.2)  # both point moves of F001 stay
    assert not guard.photo_rows  # point edits never enter the photo ledger


def test_end_gate_keeps_a_turn_that_raised_the_score_when_another_turn_causes_the_deficit(tmp_path: Path) -> None:
    """The live home case: after an open regression took a turn back, the end score fell below the start although
    every remaining turn had raised it; before the photo drive the gate then undid them all.  Now it keeps the turn whose undo
    does not help and takes back the one that causes the deficit."""
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []

    def state(plan: Any) -> tuple[bool, bool, bool]:
        c = float(find_element(plan, "W001")[1].thickness_m) > 0.31  # turn 1
        b = float(find_element(plan, "W005")[1].thickness_m) > 0.21  # turn 2 (fine only while W001 is thick)
        a = abs(_x0(plan, "F001") - TABLE_BOX[0]) > 1e-6  # turn 3
        return a, b, c

    def card(plan: Any) -> Scorecard:
        a, b, c = state(plan)
        return _card([_check("indoor.furniture_fit", 0.75 if a else 0.7),
                      _check("indoor.wall_face_fit", 0.9 if b else 0.7),
                      _check("indoor.walls_no_stubs", 0.5 if (b and not c) else 1.0, ["W005"] if (b and not c) else []),
                      _check("indoor.ceiling_closed", 0.9 if c else 1.0, ["O001"] if c else []),
                      _check("indoor.extent", 1.0)])

    guard, domain = _guard(project, card, None, logs)
    _turn(guard, domain, [EditOp("set_wall_thickness", "W001", {"thickness_m": 0.34, "chain": False},
                                 evidence="points", evidence_source="declared")])
    assert guard.pending and guard.pending[0].check_id == "indoor.ceiling_closed"  # blames O001: an open task
    _turn(guard, domain, [EditOp("set_wall_thickness", "W005", {"thickness_m": 0.24, "chain": False},
                                 evidence="points", evidence_source="declared")])
    _turn(guard, domain, [EditOp("move_furniture", "F001", {"dx_m": 0.2, "dy_m": 0.0}, evidence="points",
                                 evidence_source="declared")])
    guard.finalize()

    a, b, c = state(domain.load_base())
    assert not c  # turn 1: its regression stayed open
    assert a  # turn 3 raised the score and stays
    assert not b  # turn 2 is the one that lowers the score without turn 1
    text = "\n".join(logs)
    assert "turn 3 stays: undoing it would not raise the end score" in text
    assert "turn 2 taken back at the end (end score" in text
    final = card(domain.load_base())
    from samcloud.assistant.score_guard import gate_ok

    assert gate_ok(guard.start_card, final)


# ------------------------------------------------------------------------------------- system calls, budget

def test_system_calls_do_not_count_against_the_exploration_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    measured: list[dict[str, Any]] = []

    def fake_evidence(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        measured.append(dict(arguments))
        if arguments.get("kind") == "chair":
            return _evidence()
        return {"ok": False, "kind": arguments.get("kind"), "views": 0, "reason": "no consensus"}

    def step(messages: list[Any]) -> Any:
        text = str(messages[-1].content or "") if messages else ""
        if "PHOTO CANDIDATES" in text:
            return say("P1 yes\nREVIEW " + json.dumps({"elements": [], "suggestions": []}))
        return say("done")

    first = [call("element_fit", element_id="W001"), say("done")]
    provider = FakeProvider([*first, *[step] * 40])
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review_learning, "_quality", lambda: None)
    monkeypatch.setattr(review_tools_photo, "photo_evidence_for", fake_evidence)
    monkeypatch.setattr(review, "_missing_furniture", lambda learning: [dict(MISSING_CHAIR)])

    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS),
                               logger=lambda _m: None)

    phase = report.photo_phase
    assert phase["candidates"] == 1 and phase["rows"][0]["status"] == "applied"
    assert phase["rows"][0]["answer"] == "yes"
    assert phase["system_calls"]["photo_evidence"] >= 1 and any(item.get("kind") == "chair" for item in measured)
    # the chair is in the plan, as a photo op measured by a tool (the server), applied through the edit history
    plan = IndoorDomain(project, LEVEL_ID).load_base()
    chairs = [item for item in plan.furniture if item.id != "F001"]
    assert len(chairs) == 1
    ops = [op for edit in History.load(project, LEVEL_ID).active_edits() for op in edit.get("ops") or []]
    photo_ops = [op for op in ops if op["op"] == "fit_furniture_from_photos"]
    assert photo_ops and photo_ops[0]["evidence_source"] == "tool" and photo_ops[0]["photo_views"] == 4
    # the system's measurements are no tool calls of the model: the budget counts only the model's one call
    assert report.tool_counts == {"element_fit": 1}
    used = report.tool_budget["used"]
    assert sum(used.values()) == report.tool_calls == 1 and used["photo"] == 0
    # every photo edit has its ledger row (here: no quality score, so the guard could not judge it)
    assert [row["result"] for row in report.photo_review] == ["not_checked"]
    assert report.photo_review[0]["element"] == chairs[0].id


def test_a_declared_photo_edit_is_measured_by_the_system_outside_the_budget(monkeypatch: pytest.MonkeyPatch,
                                                                             tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    asked: list[dict[str, Any]] = []

    def fake_evidence(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        asked.append(dict(arguments))
        return {"ok": True, "kind": arguments["kind"], "views": ["a.jpg", "b.jpg", "c.jpg"], "id": "PE77"}

    monkeypatch.setattr(review_tools_photo, "photo_evidence_for", fake_evidence)
    ctx = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain,
                      settings=_settings())
    moved = dispatch(ctx, ToolCall("c1", "move_furniture", {"target": "F001", "dx_m": 0.1, "dy_m": 0.0,
                                                            "evidence": "photo", "reason": "the photos show it"}))
    assert not moved.error
    op = ctx.proposal.ops[0].to_dict()
    assert (op["evidence"], op["photo_views"], op["evidence_source"]) == ("photo", 3, "tool")
    assert asked == [{"kind": "table", "box": asked[0]["box"], "target": "F001"}]
    assert ctx.stats["photo_autoverify"] == 1 and ctx.stats["calls"] == 1  # one tool call: the edit itself
    # a measurement of a search box proves the items whose centre lies in it
    plain = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain)
    measured = dispatch(plain, ToolCall("p1", "photo_evidence", {"kind": "table", "box": {"x": [0.9, 2.3],
                                                                                           "y": [0.9, 1.9]}}))
    assert not measured.error and plain.photo_tool_views == {"F001": 3}
    # without review settings (chat, bare context) nothing is measured on its own
    bare = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain)
    asked.clear()
    dispatch(bare, ToolCall("c2", "move_furniture", {"target": "F001", "dx_m": 0.1, "dy_m": 0.0, "evidence": "photo",
                                                    "reason": "the photos show it"}))
    assert not asked and bare.proposal.ops[0].evidence_source == "declared"


def test_stale_export_notes_of_the_score_before_are_marked_as_known() -> None:
    card = _card([_check("indoor.extent", 1.0)])
    card.notes = ["the IFC export was made from another plan_model.json than the current one",
                  "the DXF export is older than plan_model.json: the label check reads the last export", "other note"]
    score = card.score
    assert review_learning.mark_known_export_notes(card) == 2
    assert all(note.startswith("known before the review: ") for note in card.notes[:2])
    assert card.notes[2] == "other note" and card.score == score
    assert review_learning.mark_known_export_notes(card) == 0  # idempotent
