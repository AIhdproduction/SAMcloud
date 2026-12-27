# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Regression tests for transient connection loss during automatic AI reviews."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers.base import Unreachable
from samcloud.dxf.ai_review import format_summary_line, rescore_after_export
from samcloud.drone.run_environment import _step_ai_review
from samcloud.engine.auto_dxf import _collect_reviews
from samcloud.report.collect import collect_protocol_data
from test_assistant_agent import FakeProvider, call
from test_assistant_review import CREDS, _settings, _use, verdict


def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(review.time, "sleep", sleeps.append)
    return sleeps


def test_retries_one_connection_loss_without_applying_an_edit_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=False)
    sleeps = _no_sleep(monkeypatch)
    provider = _use(monkeypatch, FakeProvider([
        call("set_wall_thickness", target="W005", thickness_m=0.15, reason="measured 0.15 m"),
        verdict(("W005", "fixed", "measured 0.15 m")),
        verdict(("O001", "ok", "fits"), ("O002", "ok", "fits")),
        verdict(("F001", "ok", "fits")),
        Unreachable("connection refused"),
        verdict(("R001", "ok", "fits"), ("R002", "ok", "fits")),
        verdict(),
        verdict(),
    ]))
    logs: list[str] = []

    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS), logger=logs.append)

    assert report.status == "ok", report.reason
    assert report.elements_checked == report.elements_total
    assert sleeps == [5.0]
    assert sum("connection lost, retry 1/3 in 5 s: connection refused" in line for line in logs) == 1
    edits = json.loads((assistant_dir(project, LEVEL_ID) / "edits.json").read_text(encoding="utf-8"))["edits"]
    assert report.applied_edits > 0 and len(edits) == 1
    assert len(provider.requests) == 7  # requests 1-4 succeeded, request 5 failed, then the retried turn and final turn


def test_unreachable_after_an_answer_makes_the_review_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=False)
    sleeps = _no_sleep(monkeypatch)
    provider = _use(monkeypatch, FakeProvider([
        call("set_wall_thickness", target="W005", thickness_m=0.15, reason="measured 0.15 m"),
        verdict(("W005", "fixed", "measured 0.15 m")),
        Unreachable("connection refused"),
        Unreachable("connection refused"),
        Unreachable("connection refused"),
        Unreachable("connection refused"),
    ]))

    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS), logger=lambda _line: None)

    assert report.status == "incomplete"
    assert report.stop_error_kind == "unreachable"
    assert report.stop_reason == "connection refused"
    assert "incomplete" in report.summary.lower()
    assert report.elements_checked < report.elements_total
    assert report.applied_edits > 0
    assert sleeps == [5.0, 15.0, 30.0]
    edits = json.loads((assistant_dir(project, LEVEL_ID) / "edits.json").read_text(encoding="utf-8"))["edits"]
    assert len(edits) == 1


def test_first_request_unreachable_fails_without_a_retry_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=False)
    sleeps = _no_sleep(monkeypatch)
    _use(monkeypatch, FakeProvider([Unreachable("server down")]))

    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS), logger=lambda _line: None)

    assert report.status == "failed"
    assert report.elements_checked == 0
    assert sleeps == []


def test_auto_dxf_marks_an_incomplete_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines: list[list[str]] = []
    monkeypatch.setattr("samcloud.dxf.ai_review.record_in_run_summary", lambda _project, value: lines.append(value))
    result: dict[str, object] = {}
    runs = [{"level": "EG", "ai_review": {"status": "incomplete", "reason": "connection refused", "line": "incomplete"}}]

    _collect_reviews(result, runs, tmp_path)

    assert result["ai_review_incomplete"] == ["EG"]
    assert "connection refused" in str(result["ai_review_incomplete_reason"])
    assert lines == [["incomplete"]]


def test_incomplete_review_is_visible_in_summary_and_processing_report(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    report = {"status": "incomplete", "scope": "EG", "provider": "ollama", "model": "fake-model",
              "reason": "connection refused", "elements_checked": 2, "elements_total": 5}
    (reports / "ai_review_EG.json").write_text(json.dumps([report]), encoding="utf-8")

    assert "incomplete" in format_summary_line(report, language="en").lower()
    appendix = collect_protocol_data(tmp_path, "en").sections["appendix"]
    assert "AI review incomplete (EG): connection refused" in appendix.data["warnings"]


def test_rescore_after_export_runs_for_an_incomplete_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import quality

    calls: list[tuple[object, ...]] = []

    def score(*args: object, **_kwargs: object) -> object:
        calls.append(args)
        raise RuntimeError("scoring unavailable")

    monkeypatch.setattr(quality, "compute_scorecard", score)

    assert rescore_after_export(tmp_path, "site", "outdoor", {"status": "incomplete", "score_before": 80.0}) is None
    assert calls == [(tmp_path, "site")]


def test_outdoor_incomplete_review_preserves_stop_details_and_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import ai_review

    summary_lines: list[list[str]] = []
    monkeypatch.setattr(ai_review, "run_review_step", lambda *args, **kwargs: {
        "status": "incomplete", "reason": "connection refused", "stop_reason": "connection refused",
        "stop_error_kind": "unreachable", "line": "AI review incomplete: connection refused",
    })
    monkeypatch.setattr(ai_review, "record_in_run_summary", lambda _project, lines: summary_lines.append(lines))

    result = _step_ai_review(tmp_path, tmp_path, {}, tmp_path, ai_review=True)

    assert result["stop_reason"] == "connection refused"
    assert result["stop_error_kind"] == "unreachable"
    assert result["ai_review_incomplete"] == ["site"]
    assert result["ai_review_incomplete_reason"] == "site: connection refused"
    assert summary_lines == [["AI review incomplete: connection refused"]]
