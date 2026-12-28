# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic AI review: photo edits get through.

* every applied edit op carries ``evidence`` (photo | points | mixed) in edits.json and the report counts them;
* the report has ``tool_counts`` and ``tool_budget``; exploration can never use up the reserved edit calls;
* the score guard accepts a photo-backed edit whose image check got better although a point check falls (thin cloud),
  takes back a photo edit whose image check got worse and still vetoes hard geometry limits (overlap, duplicate wall,
  window coverage); a new element with a small point-mean drop stays while an overlapping one of the same turn goes;
* an element a still active edit changes is not reported as "taken back";
* DXF + IFC are exported again after a review that applied edits.

Synthetic projects, fake providers / scorecards / realism only: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from assistant_synthetic import LEVEL_ID, make_plan, make_project
from samcloud.assistant import edit_evidence, review, review_learning
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.base import TIER_FULL
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, Proposal, find_element
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.score_guard import ScoreGuard
from samcloud.assistant.tool_budget import ToolBudget, merge_budget
from samcloud.assistant.tools import ToolContext, dispatch, tool_specs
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


def verdict(*ids: str) -> Any:
    return say("Done.\nREVIEW " + json.dumps({"elements": [{"id": i, "verdict": "fixed", "reason": "x"} for i in ids],
                                              "suggestions": []}))


# ----------------------------------------------------------------------------------------------------- evidence

def test_evidence_is_stored_in_the_edit_record_and_counted(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    ctx = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True)
    moved = dispatch(ctx, ToolCall("c1", "move_furniture", {"target": "F001", "dx_m": 0.1, "dy_m": 0.0, "evidence": "photo",
                                                            "reason": "5/6 photos agree on the shift"}))
    thick = dispatch(ctx, ToolCall("c2", "set_wall_thickness", {"target": "W005", "thickness_m": 0.18, "chain": False,
                                                                "reason": "fit_surface measures 0.18 m"}))
    mixed = dispatch(ctx, ToolCall("c3", "move_wall", {"target": "W002", "offset_m": 0.02, "chain": False,
                                                       "reason": "measured face and 14/18 photo consensus"}))
    assert not moved.error and not thick.error and not mixed.error
    # the reason text is never read: "5/6 photos" / "14/18 photo consensus" give no views and no photo label
    assert [(op.op, op.evidence, op.photo_views, op.evidence_source) for op in ctx.proposal.ops] == [
        ("move_furniture", "photo", None, "declared"), ("set_wall_thickness", "points", None, "default"),
        ("move_wall", "points", None, "default")]

    accepted = History.load(project, LEVEL_ID).accept_with_report(ctx.proposal, prompt="t", provider="fake", model="m",
                                                                    source="ai_review")
    stored = json.loads((project / "products" / "assistant" / LEVEL_ID / "edits.json").read_text(encoding="utf-8"))
    ops = next(edit for edit in stored["edits"] if edit["id"] == accepted.edit_id)["ops"]
    assert [op.get("evidence") for op in ops] == ["photo", "points", "points"]
    assert [op.get("evidence_source") for op in ops] == ["declared", "default", "default"]
    assert "photo_views" not in ops[0]
    # a replay (re-apply after a recompute) keeps the evidence of the op
    replayed = History.load(project, LEVEL_ID).edit(accepted.edit_id)
    assert EditOp.from_dict(replayed["ops"][0]).evidence == "photo"
    assert not edit_evidence.is_photo_op(replayed["ops"][0])  # a declared label is no proof
    stats = edit_evidence.record_stats([replayed])
    assert stats == {"applied_batches": 1, "applied_ops": 3, "edits_by_evidence": {"photo": 1, "points": 2, "mixed": 0},
                     "edits_photo_verified": 0}


def test_only_a_photo_tool_measurement_makes_the_evidence_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import review_tools_photo

    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    ctx = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain)
    monkeypatch.setattr(review_tools_photo, "photo_evidence_for",
                        lambda _ctx, args: {"ok": True, "kind": "table", "views": ["a.jpg", "b.jpg", "c.jpg"],
                                            "id": "PE7", "target": args.get("target")})
    measured = dispatch(ctx, ToolCall("p1", "photo_evidence", {"kind": "table", "target": "F001",
                                                               "box": {"x": [1.0, 2.2], "y": [1.0, 1.8]}}))
    assert not measured.error and ctx.photo_tool_views == {"F001": 3}
    dispatch(ctx, ToolCall("c1", "move_furniture", {"target": "F001", "dx_m": 0.1, "dy_m": 0.0, "evidence": "photo",
                                                    "reason": "the photo measurement PE7"}))
    dispatch(ctx, ToolCall("c2", "move_wall", {"target": "W002", "offset_m": 0.02, "chain": False, "evidence": "photo",
                                               "reason": "9/9 photos agree"}))  # claimed, never measured
    first, second = (op.to_dict() for op in ctx.proposal.ops)
    assert (first["evidence"], first["photo_views"], first["evidence_source"]) == ("photo", 3, "tool")
    assert (second["evidence"], second.get("photo_views"), second["evidence_source"]) == ("photo", None, "declared")
    assert edit_evidence.is_photo_op(first) and not edit_evidence.is_photo_op(second)
    # a photo op keeps its stored server measurement
    assert edit_evidence.classify("fit_furniture_from_photos", {"_evidence": {"views": [1, 2]}}) == ("photo", 2, "tool")


def test_edit_tools_offer_the_evidence_parameter_in_the_review_only() -> None:
    review_specs = {spec.name: spec for spec in tool_specs(None, TIER_FULL, review=True)}
    chat_specs = {spec.name: spec for spec in tool_specs(None, TIER_FULL, review=False)}
    assert review_specs["move_wall"].parameters["properties"]["evidence"]["enum"] == ["photo", "points", "mixed"]
    assert "evidence" not in chat_specs["move_wall"].parameters.get("properties", {})
    lean = {spec.name: spec for spec in tool_specs(None, TIER_FULL, review=True, lean=True)}
    assert "evidence" not in lean["move_wall"].parameters["properties"]  # small window: classified from the reason


# --------------------------------------------------------------------------------------------- tool budget

def test_exploration_cannot_use_up_the_edit_budget() -> None:
    budget = ToolBudget(3, 2, 2, edit_names=["move_wall"], script_names=["run_script"])
    assert [budget.take("element_fit") for _ in range(4)] == [True, True, True, False]
    assert budget.refused == {"element_fit": 1}
    # the batch limit is gone, the reserved calls are still there: edits + scripts and photo ops + their checks
    assert budget.take("move_wall") and budget.take("run_script")
    assert budget.take("photo_evidence") and budget.take("mcp__samcloud__rerender_check")
    assert not budget.take("element_photos")  # still exploration: refused
    budget.note_result("move_wall", True)  # an applied edit earns one rerender_check
    assert budget.take("rerender_check")
    assert not budget.take("move_wall") and budget.exhausted()
    data = budget.to_dict()
    assert data["used"] == {"explore": 3, "edit": 2, "photo": 3} and data["total"] <= data["hard_cap"]
    total = merge_budget(merge_budget({}, data), data)
    assert total["turns"] == 2 and total["refused"]["element_fit"] == 2 and total["limit_hits"] == 2


def test_the_hard_cap_holds_also_with_bonus_and_extensions() -> None:
    budget = ToolBudget(200, 100, 100, bonus=50, edit_names=["move_wall"])
    assert budget.hard_cap == 240
    budget.extend(500)
    assert budget.hard_cap == 240
    taken = sum(budget.take("move_wall") for _ in range(400))
    assert taken == 240 and budget.exhausted()
    small = ToolBudget.for_turn(SimpleNamespace(review_edit_reserve_calls=1, review_photo_reserve_calls=0,
                                                review_tool_hard_cap=3, review_budget_bonus=0), 5)
    assert small.hard_cap == 3


def test_a_turn_whose_exploration_hit_the_limit_still_applies_its_edit(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    script = [call("element_fit", element_id="W001"), call("element_fit", element_id="W002"),
              call("element_fit", element_id="W003"),  # over the batch limit of 2: refused
              call("set_wall_thickness", target="W005", thickness_m=0.15, chain=False, evidence="points",
                   reason="fit_surface measures 0.15 m"),  # the reserved edit budget lets it through
              verdict("W005")]
    provider = FakeProvider(script)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review_learning, "_quality", lambda: None)
    monkeypatch.setattr(review, "tool_call_limit", lambda objects, *, defects=0: 2)

    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS),
                               logger=lambda _m: None)

    assert round(float(find_element(IndoorDomain(project, LEVEL_ID).load_base(), "W005")[1].thickness_m), 3) == 0.15
    assert report.tool_counts.get("element_fit") == 2 and report.tool_counts.get("set_wall_thickness") == 1
    assert report.tool_budget["refused"] == {"element_fit": 1}
    assert report.tool_budget["used"]["edit"] == 1 and report.tool_budget["limits"]["edit"] >= 16
    assert report.edits_by_evidence == {"photo": 0, "points": 1, "mixed": 0}
    assert report.applied_ops == 1 and report.applied_batches == 1
    data = report.to_dict()
    for key in ("tool_counts", "tool_budget", "edits_by_evidence", "applied_ops", "applied_batches"):
        assert key in data


# --------------------------------------------------------------------------------------------- score guard

def _check(check_id: str, score: float, ids: list[str] | None = None) -> Check:
    return Check(id=check_id, title_de=check_id, title_en=check_id.split(".")[1], weight=1.0, score=score,
                 passed=score >= 0.999, details=f"{check_id} details", element_ids=list(ids or []))


def _x(plan: Any, element_id: str) -> float:
    element = find_element(plan, element_id)[1]
    return round(min(point[0] for point in element.footprint), 3)


class Realism:
    """Per-element photo realism of a model from a function of the plan (the check loop's interface)."""

    def __init__(self, fn: Callable[[Any], dict[str, float]]) -> None:
        self.fn = fn

    def scores(self, model: Any) -> dict[str, float]:
        return dict(self.fn(model))


def _guard(project: Path, score: Callable[[Any], Scorecard], realism: Callable[[Any], dict[str, float]] | None,
           logs: list[str], thin: bool | None = True) -> tuple[ScoreGuard, IndoorDomain]:
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=score, log=logs.append)
    guard.thin_judge = lambda element_id, model, cloud: thin
    guard.start(score(base), base)
    if realism is not None:
        guard.attach_realism(Realism(realism), base, 0.03)
    return guard, domain


def _turn(guard: ScoreGuard, domain: IndoorDomain, ops: list[EditOp]) -> Proposal:
    proposal = domain.new_proposal(domain.load_base())
    for op in ops:
        proposal.apply(op)
    History.load(domain.project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    return proposal


TABLE_X = 1.0  # x0 of the synthetic table F001


def _moved(plan: Any) -> bool:
    return abs(_x(plan, "F001") - TABLE_X) > 1e-6


def _card(checks: list[Check]) -> Scorecard:
    return Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score(checks), checks=checks, seconds=0.0)


def _point_card(plan: Any) -> Scorecard:
    """furniture_fit (a point check) falls when F001 moved: the thin cloud does not confirm the photo move."""
    return _card([_check("indoor.furniture_fit", 0.6 if _moved(plan) else 0.8, ["F001"] if _moved(plan) else []),
                  _check("indoor.extent", 1.0)])


def _photo_move(views: int = 4, evidence: str = "photo", source: str = "tool") -> EditOp:
    """A move whose photo evidence a photo tool measured (``source="tool"``) or the model only claimed."""
    return EditOp("move_furniture", "F001", {"dx_m": 0.3, "dy_m": 0.0}, evidence=evidence,
                  photo_views=views if source == "tool" else None, evidence_source=source)


def test_photo_edit_with_better_photo_check_but_worse_point_check_in_a_thin_cloud_stays(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    logs: list[str] = []
    guard, domain = _guard(project, _point_card, lambda plan: {"F001": 0.75 if _moved(plan) else 0.55}, logs)

    _turn(guard, domain, [_photo_move()])

    assert _moved(domain.load_base())  # the photo edit stays
    text = "\n".join(logs)
    assert "F001 accepted by its photos (photo realism 0.55 -> 0.75, cloud thin there)" in text
    assert "indoor.furniture_fit fell from 0.80 to 0.60 in turn 1, kept F001" in text
    assert not guard.pending and guard.photo_accepted[0]["element"] == "F001"
    guard.finalize()  # the end gate (total below the start) does not take a photo-accepted turn back either
    assert _moved(domain.load_base())
    assert "confirmed by their photos" in "\n".join(logs)
    report = SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[], notes=[],
                             edit_ids=[], applied_edits=0, elements=[], status="ok", reason="")
    guard.apply_to_report(report)
    assert report.photo_accepted and report.photo_accepted[0]["element"] == "F001"


def test_the_same_move_with_point_evidence_only_or_a_dense_cloud_is_taken_back(tmp_path: Path) -> None:
    def realism(plan: Any) -> dict[str, float]:
        return {"F001": 0.75 if _moved(plan) else 0.55}

    points_project = make_project(tmp_path / "points", with_cloud=True)
    guard, domain = _guard(points_project, _point_card, realism, [])
    _turn(guard, domain, [_photo_move(evidence="points")])
    assert not _moved(domain.load_base())
    claimed = make_project(tmp_path / "claimed", with_cloud=True)
    guard, domain = _guard(claimed, _point_card, realism, [])
    _turn(guard, domain, [_photo_move(source="declared")])  # "photo" claimed by the model, no tool measurement
    assert not _moved(domain.load_base()) and not guard.photo_accepted
    one_view = make_project(tmp_path / "one_view", with_cloud=True)
    guard, domain = _guard(one_view, _point_card, realism, [])
    _turn(guard, domain, [_photo_move(views=1)])  # a single photo is no consensus
    assert not _moved(domain.load_base())
    dense = make_project(tmp_path / "dense", with_cloud=True)
    guard, domain = _guard(dense, _point_card, realism, [], thin=False)
    _turn(guard, domain, [_photo_move()])  # dense points that disagree win over the photos
    assert not _moved(domain.load_base())


def test_photo_edit_whose_photo_check_gets_worse_is_taken_back(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    logs: list[str] = []
    def stable(plan: Any) -> Scorecard:
        return _card([_check("indoor.extent", 1.0)])

    guard, domain = _guard(project, stable, lambda plan: {"F001": 0.40 if _moved(plan) else 0.70}, logs)

    _turn(guard, domain, [_photo_move()])

    assert not _moved(domain.load_base())
    assert "check loop: photo realism of F001 fell from 0.70 to 0.40" in "\n".join(logs)
    assert not guard.photo_accepted


@pytest.mark.parametrize("hard", ["indoor.furniture_overlap", "indoor.walls_no_duplicates"])
def test_photo_edit_that_breaks_a_hard_limit_is_taken_back(hard: str, tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    logs: list[str] = []

    def card(plan: Any) -> Scorecard:
        return _card([_check(hard, 0.7 if _moved(plan) else 1.0, ["F001"] if _moved(plan) else []),
                      _check("indoor.extent", 1.0)])

    guard, domain = _guard(project, card, lambda plan: {"F001": 0.8 if _moved(plan) else 0.5}, logs)
    _turn(guard, domain, [_photo_move()])

    assert not _moved(domain.load_base())  # accepted by the photos, but the hard limit vetoes
    assert f"{hard} (" in "\n".join(logs) and "took back" in "\n".join(logs)


def test_photo_edit_that_lowers_the_window_coverage_is_taken_back(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    logs: list[str] = []

    def width(plan: Any) -> float:
        return round(float(find_element(plan, "O002")[1].width_m), 3)

    guard, domain = _guard(project, lambda plan: _card([_check("indoor.extent", 1.0)]),
                           lambda plan: {"O002": 0.8 if width(plan) < 1.2 else 0.5}, logs)
    _turn(guard, domain, [EditOp("set_opening", "O002", {"width_m": 0.8}, evidence="photo", photo_views=3,
                                                   evidence_source="tool")])

    assert width(domain.load_base()) == 1.2
    text = "\n".join(logs)
    assert "O002 not accepted by its photos - hard limit: window coverage fell by 0.40 m" in text
    assert guard.vetoed and guard.vetoed[0]["element"] == "O002"


def test_a_new_element_with_a_small_point_drop_stays_while_the_overlapping_one_goes(tmp_path: Path) -> None:
    """The live case F048 / F049: an add whose only "fault" is a slightly lower furniture-fit mean stays; the add that
    overlaps an existing item is taken back alone (it no longer takes the other add of the turn with it)."""
    project = make_project(tmp_path, with_cloud=False)
    logs: list[str] = []

    def card(plan: Any) -> Scorecard:
        ids = {item.id for item in plan.furniture}
        new = sorted(ids - {"F001"})
        overlap = [item for item in new if _x(plan, item) < 2.2]
        return _card([_check("indoor.furniture_fit", 0.80 - 0.004 * len(new), new),
                      _check("indoor.furniture_overlap", 0.6 if overlap else 1.0, ["F001", *overlap] if overlap else []),
                      _check("indoor.extent", 1.0)])

    guard, domain = _guard(project, card, None, logs)
    _turn(guard, domain, [
        EditOp("add_furniture", None, {"box": {"x": [5.3, 5.75], "y": [2.1, 2.6]}, "kind": "chair", "manual": True},
               evidence="points"),
        EditOp("add_furniture", None, {"box": {"x": [1.5, 2.0], "y": [1.2, 1.7]}, "kind": "chair", "manual": True},
               evidence="points"),
    ])

    furniture = {item.id: _x(domain.load_base(), item.id) for item in domain.load_base().furniture}
    assert set(furniture) == {"F001", "F002"} and furniture["F002"] == pytest.approx(5.3, abs=0.05)
    text = "\n".join(logs)
    assert "took back 1 of 2 edit operations (they changed F003)" in text
    assert "kept F002 (new element, small drop)" in text


def test_an_element_a_kept_edit_still_changes_is_not_reported_as_taken_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The live case W011 (office): moved with a turn that was undone, then deleted by a turn that stays."""
    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=lambda plan: None,
                       log=lambda _line: None)
    history = History.load(project, LEVEL_ID, domain.history_backend())
    first = domain.new_proposal(domain.load_base())
    first.apply(EditOp("move_furniture", "F001", {"dx_m": 0.2, "dy_m": 0.0}))
    undone = history.accept_with_report(first, prompt="a", provider="f", model="m", source="ai_review").edit_id
    history.undo(undone)
    monkeypatch.setattr("samcloud.assistant.visible_guard.check_indoor", lambda *_a, **_k: set())  # this test is about the report, not the scan points
    second = domain.new_proposal(domain.load_base())
    second.apply(EditOp("delete_furniture", "F001", {}))
    kept = history.accept_with_report(second, prompt="b", provider="f", model="m", source="ai_review").edit_id
    guard.enabled, guard.start_card = True, object()  # active guard without a scorecard
    guard.reverted_edits, guard.reverted_elements, guard.reverted_changes = [undone], {"F001"}, 1
    report = SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[], notes=[],
                             edit_ids=[undone, kept], applied_edits=2, status="ok", reason="",
                             elements=[{"id": "F001", "type_before": "furniture", "type_after": "", "action": "deleted",
                                        "reason": "duplicate"}],
                             geometry_fixed=0, type_changed=0, deleted=0, added=0, doubtful=0)
    guard.apply_to_report(report)
    assert report.edit_ids == [kept]
    assert report.elements[0]["action"] == "deleted" and not report.elements[0]["reason"].startswith("score guard")


# ---------------------------------------------------------------------------------------------- re-export

def test_dxf_and_ifc_are_exported_again_after_edits(tmp_path: Path) -> None:
    from samcloud.dxf import ai_review

    calls: list[tuple[Path, str]] = []

    def exporter(project: Path, scope: str) -> dict[str, Any]:
        calls.append((project, scope))
        return {"dxf": True, "ifc": True}

    review_dict = {"status": "ok", "edit_ids": ["E1"], "applied_ops": 2}
    result = ai_review.refresh_exports(tmp_path, LEVEL_ID, "indoor", review_dict, exporter=exporter, rescore=False)
    assert calls == [(tmp_path, LEVEL_ID)] and result["dxf"] and result["ifc"]
    assert review_dict["reexport"]["dxf"] is True
    # nothing applied, a failed review or an unknown kind: no export
    for kind, data in (("indoor", {"status": "ok", "edit_ids": []}), ("other", {"status": "ok", "edit_ids": ["E1"]}),
                       ("indoor", {"status": "failed", "edit_ids": ["E1"]})):
        assert ai_review.refresh_exports(tmp_path, LEVEL_ID, kind, data, exporter=exporter) == {}
    assert len(calls) == 1
    # an exporter that fails never breaks the step
    broken = {"status": "ok", "edit_ids": ["E1"]}
    failed = ai_review.refresh_exports(tmp_path, LEVEL_ID, "indoor", broken,
                                       exporter=lambda *_a: (_ for _ in ()).throw(RuntimeError("no LAS")))
    assert failed["error"].startswith("RuntimeError") and broken["reexport"]["error"]


def test_the_review_step_triggers_the_export_after_a_review_with_edits(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import samcloud.assistant as assistant_package
    from samcloud.dxf import ai_review

    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP", raising=False)
    result = {"status": "ok", "reason": "", "provider": "openai", "model": "m", "scope": LEVEL_ID, "turns": 2,
              "applied_edits": 3, "rejected_edits": 0, "edit_ids": ["E1", "E2"], "applied_ops": 3,
              "input_tokens": 1, "output_tokens": 1, "seconds": 1.0, "summary": "ok"}
    fake = types.ModuleType("samcloud.assistant.review")
    fake.review_settings_active = lambda settings=None, creds=None: (True, "")
    fake.setup_hint = lambda settings, creds: None
    fake.run_review = lambda *args, **kwargs: SimpleNamespace(to_dict=lambda: dict(result))
    monkeypatch.setitem(sys.modules, "samcloud.assistant.review", fake)
    monkeypatch.setattr(assistant_package, "review", fake, raising=False)
    monkeypatch.setattr(ai_review, "resolve_settings",
                        lambda **_k: SimpleNamespace(provider="openai", model="m", review_timeout_s=0.0))
    exported: list[str] = []

    report = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", ai_review=True, logger=lambda _t: None,
                                       poll_seconds=0.02, exporter=lambda project, scope: exported.append(scope) or
                                       {"dxf": True, "ifc": True})
    assert exported == [LEVEL_ID] and report["reexport"]["ifc"] is True
    skipped = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", ai_review=True, logger=lambda _t: None,
                                        poll_seconds=0.02, reexport=False,
                                        exporter=lambda project, scope: exported.append(scope) or {})
    assert exported == [LEVEL_ID] and "reexport" not in skipped


def test_new_settings_have_code_defaults_and_are_optional_config_keys() -> None:
    defaults = ai_settings.AssistantSettings()
    assert (defaults.review_edit_reserve_calls, defaults.review_photo_reserve_calls, defaults.review_budget_bonus_calls,
            defaults.review_tool_hard_cap) == (16, 12, 8, 0)
    assert defaults.review_photo_accept and defaults.review_photo_min_views == 2 and defaults.review_reexport
    loaded = ai_settings.AssistantSettings()
    ai_settings._apply(loaded, {"review_edit_reserve_calls": 24, "review_photo_accept": False})
    assert loaded.review_edit_reserve_calls == 24 and loaded.review_photo_accept is False


def test_missing_furniture_becomes_a_work_list_of_the_inventory_turn() -> None:
    from samcloud.assistant import prompts_review

    finding = {"id": "instance-78", "label": "chair", "points": 2376, "bbox": {"x": [10.2, 10.3], "y": [5.9, 6.4],
                                                                               "z": [0.05, 1.1]}, "room": "R005"}
    card = _card([Check(id="indoor.missing_furniture", title_de="x", title_en="No missing furniture", weight=2.0,
                        score=0.7, passed=False, details="1 of 75", element_ids=["instance-78"],
                        metrics={"findings": [finding]})])
    items = prompts_review.missing_furniture_items(card)
    assert items == [finding]
    text = prompts_review.review_cluster_prompt([], kind="indoor", missing=items)
    assert "MISSING FURNITURE (work list)" in text and "instance-78" in text and "fit_furniture_from_photos" in text
    assert "UNMODELLED CLUSTERS" not in text
    assert prompts_review.missing_furniture_items(_card([_check("indoor.extent", 1.0)])) == []


def test_make_plan_is_untouched_by_the_evidence_fields() -> None:
    proposal = Proposal(make_plan())
    proposal.apply(EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}))
    assert proposal.ops[0].to_dict() == {"op": "move_furniture", "target": "F001", "params": {"dx_m": 0.1, "dy_m": 0.0}}


def test_a_photo_drop_of_one_element_no_longer_costs_the_other_ops_of_the_turn(tmp_path: Path) -> None:
    """The live case turn 10 (home): one element's photo realism fell, and the kept part of the turn failed only because
    of a regression the turn had already noted as an open task, so all 7 ops were lost.  Now the kept ops stay."""
    project = make_project(tmp_path, with_cloud=True)
    logs: list[str] = []

    def thickness(plan: Any) -> float:
        return round(float(find_element(plan, "W005")[1].thickness_m), 3)

    def card(plan: Any) -> Scorecard:
        changed = thickness(plan) != 0.20
        return _card([_check("indoor.missing_furniture", 0.7 if changed else 0.85, ["instance-9"] if changed else []),
                      _check("indoor.extent", 1.0)])

    guard, domain = _guard(project, card, lambda plan: {"F001": 0.4 if _moved(plan) else 0.7}, logs)
    _turn(guard, domain, [EditOp("move_furniture", "F001", {"dx_m": 0.3, "dy_m": 0.0}),
                          EditOp("set_wall_thickness", "W005", {"thickness_m": 0.15, "chain": False})])

    plan = domain.load_base()
    assert not _moved(plan) and thickness(plan) == 0.15
    text = "\n".join(logs)
    assert "took back 1 of 2 edit operations (they changed F001) and kept the rest" in text
    assert [item.check_id for item in guard.pending] == ["indoor.missing_furniture"]  # still the next turn's task



def test_outdoor_review_with_edits_exports_the_site_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import ai_review

    calls: list[str] = []
    site = {"status": "ok", "edit_ids": ["E1"], "applied_ops": 1}
    result = ai_review.refresh_exports(tmp_path, "site", "outdoor", site, rescore=False,
                                       exporter=lambda project, scope: calls.append(scope) or {"dxf": True, "ifc": True})
    assert calls == ["site"] and result["dxf"] and site["reexport"]["ifc"] is True
    # the default outdoor exporter is the drone chain's cad-only path (scene rebuilt, IFC + DXF + publish)
    seen: dict[str, Any] = {}

    def fake_chain(project: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"steps": {"export": {"status": "done"}}}

    monkeypatch.setattr("samcloud.drone.run_environment.run_environment", fake_chain)
    default = ai_review.refresh_exports(tmp_path, "site", "outdoor", {"status": "ok", "edit_ids": ["E2"]}, rescore=False)
    assert default["dxf"] and default["ifc"]
    assert seen == {"steps": "scene,export", "cad_only": True, "ai_review": False}
    # inside the drone chain's own review step the chain exports next: nothing is exported from the review
    chain: dict[str, Any] = {"__name__": "samcloud.drone.run_environment", "ai_review": ai_review, "Path": Path}
    exec("def _step_ai_review(project, review):\n"  # noqa: S102 - a stand-in frame of the drone chain's review step
         "    return ai_review.refresh_exports(project, 'site', 'outdoor', review, rescore=False)\n", chain)
    nested = {"status": "ok", "edit_ids": ["E3"]}
    skipped = chain["_step_ai_review"](tmp_path, nested)
    assert "skipped" in skipped and nested["reexport"] == skipped


def test_outdoor_without_a_quality_map_needs_tool_measured_views(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)

    def realism(plan: Any) -> dict[str, float]:
        return {"F001": 0.75 if _moved(plan) else 0.55}

    for source, views, kept in (("tool", 3, True), ("declared", 3, False)):
        folder = make_project(tmp_path / f"{source}{views}", with_cloud=True)
        logs: list[str] = []
        domain = IndoorDomain(folder, LEVEL_ID)
        base = domain.load_base()
        guard = ScoreGuard(project=folder, scope=LEVEL_ID, kind="outdoor", domain=domain, score=_point_card,
                           log=logs.append)  # kind outdoor: no cloud quality map, no thin judge
        guard.start(_point_card(base), base)
        guard.attach_realism(Realism(realism), base, 0.03)
        _turn(guard, domain, [_photo_move(views=views, source=source)])
        assert _moved(domain.load_base()) is kept, (source, views, logs)
        if kept:
            assert "no cloud quality map outdoors, 3 consistent photo views" in "\n".join(logs)
    unknown = ScoreGuard(project=project, scope=LEVEL_ID, kind="outdoor", domain=IndoorDomain(project, LEVEL_ID),
                         score=_point_card, log=lambda _l: None)
    assert unknown._thin_or_unknown("F001", None, None, 1) == (False, "no cloud quality map outdoors and only 1 photo views")
    indoor = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=IndoorDomain(project, LEVEL_ID),
                        score=_point_card, log=lambda _l: None)
    assert indoor._thin_or_unknown("F001", None, None, 0)[0] is True  # indoor default: unknown = thin (as before)
    indoor.configure(SimpleNamespace(review_photo_unknown_cloud="dense"))
    assert indoor._thin_or_unknown("F001", None, None, 5)[0] is False
