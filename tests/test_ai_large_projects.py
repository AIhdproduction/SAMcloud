# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Very large projects (more than 500 objects): the score is evaluated fully or says "incomplete", and a check that was cut
off never counts as a loss; lean batches stay small enough to be a real check."""

from __future__ import annotations

import time
from types import SimpleNamespace

from samcloud.assistant import quality
from samcloud.assistant.quality import common
from samcloud.assistant.quality.ledger import comparison_fields
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.review import time_limit
from samcloud.assistant.review_priority import MAX_LEAN_BATCH, LeanPlanner
from samcloud.assistant.score_guard import Regression, ScoreGuard, TurnRecord


def _card(values: dict[str, float | None]) -> Scorecard:
    checks = [Check(key, key, key, 1.0, 1.0 if value is None else value, value is None or value >= 1.0, "",
                    skipped=value is None, metrics={"unfinished": True} if value is None else {}) for key, value in values.items()]
    return Scorecard("indoor", "level_0", weighted_score(checks), checks, 0.0)


def test_the_time_budget_grows_with_the_model() -> None:
    small = SimpleNamespace(elements={str(i): None for i in range(20)})
    large = SimpleNamespace(elements={str(i): None for i in range(2000)})
    assert common.budget_for(small) == common.DEFAULT_BUDGET_S
    assert 500 < common.budget_for(large) <= common.MAX_BUDGET_S
    assert common.budget_for(SimpleNamespace(walls=[0] * 300, rooms=[0] * 200, meta={"a": 1})) > common.DEFAULT_BUDGET_S


def test_a_cut_off_check_is_marked_and_survives_the_report() -> None:
    ids = ["indoor.wall_geometry"]
    late = common.run_checks(ids, {}, None, budget_s=1.0, started=time.monotonic() - 5.0)
    card = Scorecard("indoor", "x", 100.0, late, 0.0)
    assert card.incomplete == ids and card.to_dict()["incomplete"] == ids
    assert Scorecard.from_dict(card.to_dict()).incomplete == ids
    # counter-example: a check without data is not "incomplete"
    assert not Scorecard("indoor", "x", 100.0, [common.skipped(ids[0], "no export yet")], 0.0).incomplete
    assert quality.compute_scorecard is not None


def test_a_cut_off_check_is_no_loss() -> None:
    before, after = _card({"a": 0.5, "b": 1.0, "c": 1.0}), _card({"a": 0.5, "b": None, "c": None})
    fields = comparison_fields(before, after)
    assert after.score == 50.0 and fields["delta"] == 0.0 and not fields["regressed"]  # 50 looks like a loss, is none
    worse = comparison_fields(before, _card({"a": 0.2, "b": None, "c": 1.0}))
    assert worse["regressed"] == ["a"] and worse["delta"] < 0  # counter-example: a real loss still counts


def test_the_end_rules_undo_a_measured_loss_the_end_cannot_disprove(tmp_path) -> None:
    lines: list[str] = []
    guard = ScoreGuard(project=tmp_path, scope="level_0", kind="indoor", domain=SimpleNamespace(load_base=lambda: None), score=lambda model: _card({"a": 1.0, "b": None}),
                       log=lines.append)
    guard.start(_card({"a": 1.0, "b": 1.0}), SimpleNamespace())
    guard.turns = [TurnRecord(1, "turn 1", ["E1"], 0.0, 1, {"W1"})]
    guard.pending = [Regression("b", "b", 1.0, 0.4, 1, "turn 1", "", [])]
    guard.current = _card({"a": 1.0, "b": None})
    guard.finalize()
    text = "\n".join(lines)
    assert not guard.turns[0].active and "not evaluated at the end" in text and "score incomplete" in text


def test_lean_batches_stay_a_real_check() -> None:
    planner = LeanPlanner(batches_done=2, seconds_done=4000.0)  # 2000 s per batch, as measured on a site with 2014 objects
    rows = [{"id": f"X{i}"} for i in range(1700)]
    batches = planner.lean_batches(rows, 10, None, lambda items, size, kind: [items], "outdoor", 15000.0)
    assert max(map(len, batches)) == MAX_LEAN_BATCH and sum(map(len, batches)) == 1700
    assert planner.photos == 8
    few = LeanPlanner(batches_done=2, seconds_done=200.0)
    assert max(map(len, few.lean_batches(rows[:60], 10, None, lambda items, size, kind: [items], "outdoor", 15000.0))) == 30


def test_the_automatic_time_limit_grows_only_for_very_large_projects() -> None:
    settings = SimpleNamespace()
    assert time_limit(settings, 400)[0] == 8 * 3600
    assert time_limit(settings, 1000)[0] == 16 * 3600 and time_limit(settings, 5000)[0] == 24 * 3600
