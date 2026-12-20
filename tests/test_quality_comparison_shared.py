# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Before / after comparison of two scorecards: score, realism and hygiene all on the checks evaluated in both runs,
and per-check changes below the tolerance are not reported as improved / regressed."""

from __future__ import annotations

from samcloud.assistant import quality
from samcloud.assistant.quality.common import result, skipped
from samcloud.assistant.quality.ledger import CHECK_CHANGE_TOLERANCE, comparison_fields, comparison_headlines
from samcloud.assistant.quality.model import Scorecard, weighted_score


def _card(*checks) -> Scorecard:
    checks = list(checks)
    return Scorecard("outdoor", "site", weighted_score(checks), checks, seconds=0.0)


def _site(roof_strict, photo_edges=0.365, labels=0.9):
    return _card(result("outdoor.facade_fit", 0.47), result("outdoor.photo_depth", 0.886),
                 result("outdoor.photo_edges", photo_edges), roof_strict,
                 result("outdoor.labels", labels), result("outdoor.no_degenerate", 1.0))


def test_quality_comparison_headlines_use_the_shared_checks_like_the_score(tmp_path) -> None:
    # like a drone test run: no edit, but roof_fit_strict ran out of time before and was evaluated (badly) after
    before = _site(skipped("outdoor.roof_fit_strict", "time budget of the scorecard used up"))
    after = _site(result("outdoor.roof_fit_strict", 0.19))
    assert after.realism < before.realism - 5  # the plain scorecard headlines would show a large drop

    fields = comparison_fields(before, after)
    assert fields["score_before"] == fields["score_after"] and fields["delta"] == 0.0
    assert fields["realism_before"] == fields["realism_after"] == round(before.realism, 2)
    assert fields["hygiene_before"] == fields["hygiene_after"] == round(before.hygiene, 2)
    assert fields["improved"] == [] and fields["regressed"] == []

    run = quality.record_scorecards(tmp_path, "site", kind="outdoor", before=before, after=after,
                                    provider="local", model="test")
    assert run["realism_before"] == run["realism_after"] and run["hygiene_before"] == run["hygiene_after"]
    assert quality.read_runs(tmp_path, "site")[-1]["realism_after"] == run["realism_after"]
    # the stored scorecards keep their own full headlines
    assert run["after"]["realism"] == round(after.realism, 2)


def test_quality_comparison_headlines_with_identical_check_sets_are_the_card_values() -> None:
    before = _site(result("outdoor.roof_fit_strict", 0.5), labels=0.5)
    after = _site(result("outdoor.roof_fit_strict", 0.8), labels=1.0)
    heads = comparison_headlines(before, after)
    assert heads == {"realism_before": round(before.realism, 2), "realism_after": round(after.realism, 2),
                     "hygiene_before": round(before.hygiene, 2), "hygiene_after": round(after.hygiene, 2)}
    assert heads["realism_after"] > heads["realism_before"] and heads["hygiene_after"] > heads["hygiene_before"]


def test_quality_comparison_ignores_check_changes_below_the_tolerance() -> None:
    roof = result("outdoor.roof_fit_strict", 0.5)
    assert CHECK_CHANGE_TOLERANCE == 1e-3
    tiny = comparison_fields(_site(roof, photo_edges=0.3650), _site(roof, photo_edges=0.3655))
    assert tiny["improved"] == [] and tiny["regressed"] == []
    tiny_down = comparison_fields(_site(roof, photo_edges=0.3655), _site(roof, photo_edges=0.3650))
    assert tiny_down["improved"] == [] and tiny_down["regressed"] == []

    up = comparison_fields(_site(roof, photo_edges=0.365), _site(roof, photo_edges=0.367))
    assert up["improved"] == ["outdoor.photo_edges"] and up["regressed"] == []
    down = comparison_fields(_site(roof, labels=0.9), _site(roof, labels=0.85))
    assert down["regressed"] == ["outdoor.labels"] and down["improved"] == []
