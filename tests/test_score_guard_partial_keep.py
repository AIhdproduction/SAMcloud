# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Score guard rescue: a take-back that blames more elements than the real cause gets the innocent ops back.

Synthetic project, fake scorecard only: no GPU, no LLM, no real project."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, find_element
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.score_guard import RESCUE_TRIALS, ScoreGuard

WALLS = ("W001", "W002", "W003", "W004")
START_THICKNESS = {"W001": 0.30, "W002": 0.30, "W003": 0.30, "W004": 0.30}


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))


def _changed(plan: Any) -> list[str]:
    """The elements this test's turn changed: F001 (moved) and the walls with another thickness."""
    ids = [wall for wall in WALLS if abs(float(find_element(plan, wall)[1].thickness_m) - START_THICKNESS[wall]) > 1e-6]
    if min(point[0] for point in find_element(plan, "F001")[1].footprint) != 1.0:
        ids.insert(0, "F001")
    return ids


def _moved(plan: Any) -> bool:
    return "F001" in _changed(plan)


def _card(plan: Any, bad: Any = _moved) -> Scorecard:
    """One check that falls when ``bad(plan)`` and then blames EVERY changed element, the way a real regression does."""
    fell = bad(plan)
    check = Check(id="indoor.furniture_fit", title_de="x", title_en="furniture fit", weight=1.0, score=0.6 if fell else 1.0,
                  passed=not fell, details="fit", element_ids=_changed(plan) if fell else [])
    return Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score([check]), checks=[check], seconds=0.0)


def _run(tmp_path: Path, ops: list[EditOp], *, bad: Any = _moved, trials: int | None = None) -> tuple[ScoreGuard, IndoorDomain, str]:
    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    logs: list[str] = []
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=lambda plan: _card(plan, bad),
                       log=logs.append)
    guard.start(_card(base, bad), base)
    if trials is not None:
        guard.rescue_trials = trials
    proposal = domain.new_proposal(base)
    for op in ops:
        proposal.apply(op)
    History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    return guard, domain, "\n".join(logs)


def _wall_ops() -> list[EditOp]:
    return [EditOp("set_wall_thickness", wall, {"thickness_m": 0.25, "chain": False}) for wall in WALLS]


def _thickness(domain: IndoorDomain, wall: str) -> float:
    return round(float(find_element(domain.load_base(), wall)[1].thickness_m), 3)


def test_innocent_ops_of_a_blamed_group_are_rescued(tmp_path: Path) -> None:
    """6 ops, 2 on one element (F001) cause the regression, but the check blames all changed elements."""
    ops = [EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}),
           EditOp("move_furniture", "F001", {"dx_m": 0.2, "dy_m": 0.0}), *_wall_ops()]
    guard, domain, text = _run(tmp_path, ops)

    plan = domain.load_base()
    assert not _moved(plan)  # the group that adds the regression stays taken back
    assert [_thickness(domain, wall) for wall in WALLS] == [0.25] * 4  # the 4 innocent ops are kept
    assert "took back 2 of 6 edit operations (they changed F001) and kept the rest" in text
    assert "rescue tried 5 of 5 taken-back element groups, kept 4 (4 of 6 ops)" in text
    assert guard.reverted_elements == {"F001"}
    assert not guard.pending or all(item.check_id != "indoor.furniture_fit" for item in guard.pending)


def test_the_number_of_rescue_groups_is_bounded(tmp_path: Path) -> None:
    ops = [EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}), *_wall_ops()]
    guard, domain, text = _run(tmp_path, ops, trials=2)

    # only the first two groups (F001, W001) are tried: F001 fails, W001 stays, the rest is never tried
    assert [_thickness(domain, wall) for wall in WALLS] == [0.25, 0.30, 0.30, 0.30]
    assert "rescue tried 2 of 5 taken-back element groups, kept 1 (1 of 5 ops)" in text
    assert guard.rescue_trials == 2 and RESCUE_TRIALS >= 1
    assert guard.reverted_elements == {"F001", "W002", "W003", "W004"}


def test_rescue_off_takes_everything_back_as_before(tmp_path: Path) -> None:
    ops = [EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}), *_wall_ops()]
    guard, domain, text = _run(tmp_path, ops, trials=0)

    assert not _changed(domain.load_base())
    assert "rescue tried" not in text and guard.reverted_elements >= {"F001", *WALLS}


def test_a_group_that_adds_a_regression_with_the_kept_state_stays_taken_back(tmp_path: Path) -> None:
    """W001 and W002 alone are fine; together they break the check: the second one stays taken back."""
    def both(plan: Any) -> bool:
        return {"W001", "W002"} <= set(_changed(plan))

    ops = [EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}), *_wall_ops()[:2]]
    guard, domain, text = _run(tmp_path, ops, bad=lambda plan: _moved(plan) or both(plan))

    assert [_thickness(domain, wall) for wall in WALLS[:2]] == [0.25, 0.30]
    assert not _moved(domain.load_base())
    assert "rescue tried 3 of 3 taken-back element groups, kept 1 (1 of 3 ops)" in text


# ---------------------------------------------------------------------------------------- end rules, element by element

def _end(tmp_path: Path, ops: list[EditOp], bad: Any, *, trials: int = 24) -> tuple[ScoreGuard, IndoorDomain, str]:
    """A turn whose damage only shows as an open regression blaming a foreign element (the end rules decide)."""
    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    logs: list[str] = []

    def score(plan: Any) -> Scorecard:
        card = _card(plan, bad)
        card.checks[0].element_ids = ["O001"] if bad(plan) else []
        return card

    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=score, log=logs.append)
    guard.start(score(base), base)
    guard.rescue_trials = trials
    proposal = domain.new_proposal(base)
    for op in ops:
        proposal.apply(op)
    History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    assert guard.pending and _changed(domain.load_base())  # still applied: an open task until the end
    guard.finalize()
    return guard, domain, "\n".join(logs)


def test_the_end_rules_keep_the_good_elements_of_a_bad_turn(tmp_path: Path) -> None:
    ops = [EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}), *_wall_ops()]
    guard, domain, text = _end(tmp_path, ops, _moved)
    assert _changed(domain.load_base()) == list(WALLS)
    assert "taken back F001 (indoor.furniture_fit" in text and "kept W001" in text
    assert not guard.pending and all(turn.active for turn in guard.turns)
    report = SimpleNamespace(notes=[], edit_ids=[], applied_edits=6, status="ok", reason="", elements=[])
    guard.apply_to_report(report)
    assert len(report.edit_ids) == len(guard.turns[0].edit_ids) and 0 < report.applied_edits < 6


def test_the_end_rules_still_undo_a_turn_that_is_bad_everywhere(tmp_path: Path) -> None:
    guard, domain, _text = _end(tmp_path, _wall_ops(), lambda plan: bool(_changed(plan)))
    assert not _changed(domain.load_base()) and not any(turn.active for turn in guard.turns)


def test_the_end_rules_undo_the_whole_turn_without_a_budget(tmp_path: Path) -> None:
    ops = [EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}), *_wall_ops()]
    _guard, domain, _text = _end(tmp_path, ops, _moved, trials=0)
    assert not _changed(domain.load_base())


def test_a_kept_part_that_fails_as_a_whole_is_tried_element_by_element(tmp_path: Path) -> None:
    """The check blames only F001, but W003 is bad too: before, the whole turn was lost."""
    def bad(plan: Any) -> bool:
        return _moved(plan) or "W003" in _changed(plan)

    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()

    def score(plan: Any) -> Scorecard:
        card = _card(plan, bad)
        card.checks[0].element_ids = (["F001"] if _moved(plan) else ["W003"]) if bad(plan) else []
        return card

    logs: list[str] = []
    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=score, log=logs.append)
    guard.start(score(base), base)
    proposal = domain.new_proposal(base)
    for op in [EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}), *_wall_ops()]:
        proposal.apply(op)
    History.load(project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)
    assert _changed(domain.load_base()) == ["W001", "W002", "W004"]
