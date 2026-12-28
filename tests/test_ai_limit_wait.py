# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Waiting for the reset of the Claude usage limit: when, how long, what stops it and what counts as time.  A fake clock
waits; there is no request to any AI."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.app.components.limit_wait import limit_wait_notice
from samcloud.app import splat_jobs
from samcloud.app.pages import home
from samcloud.app.pages.dxf import _stage_label
from samcloud.assistant import advisor as advisor_module
from samcloud.assistant import limit_wait, review
from samcloud.assistant.advisor import Advisor
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers import claude_code
from samcloud.assistant.providers.base import ConnectionResult, RateLimited
from samcloud.assistant.settings import AssistantSettings
from samcloud.core import awake
from samcloud.drone import env_job, run_environment
from samcloud.dxf import ai_review, jobs
from samcloud.dxf.cancel import CancelToken, Cancelled
from samcloud.dxf.job_runner import DxfJobRunner
from samcloud.engine import auto_dxf
from samcloud.app.processing import display_progress_text
from samcloud.scan import run as scan_run
import test_auto_dxf
from test_ai_account_limit import LimitProvider, _review
from test_ai_model_choice_project import _relink_samcloud_packages  # noqa: F401 - fixture after simulated pages
from test_ai_review_stall_retry import _six_ids
from test_apriltag_gui import _element, _page_user
from test_assistant_agent import call, say
from test_assistant_review import verdict
from test_dxf_views import HeldJobs, _page, _project, _storeys, held  # noqa: F401 - held is a fixture

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
HOUR = 3600.0


class Clock:
    """``time.time`` / ``time.monotonic`` that only a wait moves forward; ``at[seconds]`` runs once after that much waiting."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.offset, self.at, self.step = 0.0, {}, 60.0
        wall, mono = time.time, time.monotonic
        monkeypatch.setattr(time, "time", lambda: wall() + self.offset)
        monkeypatch.setattr(time, "monotonic", lambda: mono() + self.offset)
        monkeypatch.setattr(limit_wait, "_sleep", self.sleep)

    def sleep(self, _seconds: float) -> None:
        self.offset += self.step
        for moment in [key for key in self.at if key <= self.offset]:
            self.at.pop(moment)()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    monkeypatch.setattr(limit_wait, "_PROCESS_RUN", "test-run")
    monkeypatch.setattr(limit_wait, "_done_s", 0.0)
    monkeypatch.setattr(limit_wait, "_done_awake_s", 0.0)
    monkeypatch.delenv(limit_wait.RUN_ENV, raising=False)
    return Clock(monkeypatch)


def limit(after: float | None = HOUR, window: str = "five_hour", text: str = "You've hit your 5-hour limit") -> RateLimited:
    return RateLimited(text, after, quota=True, window=window)


def reset(after: float) -> float:
    return time.time() + after


# ------------------------------------------------------------------------------------------------- what is waited for


def test_only_a_near_known_reset_of_the_short_limit_is_waited_for(tmp_path: Path, clock: Clock) -> None:
    assert limit_wait.reset_of(limit(100.0)) == pytest.approx(time.time() + 100, abs=5)
    assert limit_wait.reset_of(limit(100.0, window="")) is not None  # an older program names no window
    for error in (limit(None), limit(window="seven_day"), limit(window="seven_day_opus"), limit(window="overage"),
                  limit(window="", text="You've hit your weekly limit"), RateLimited("429", 30.0), ValueError("x"), None):
        assert limit_wait.reset_of(error) is None, error
    assert limit_wait.near(reset(5 * HOUR + 14 * 60)) and not limit_wait.near(reset(5 * HOUR + 16 * 60))
    assert limit_wait.wait(tmp_path, None) is None and limit_wait.wait(tmp_path, reset(6 * HOUR)) is None
    assert clock.offset == 0 and not (tmp_path / "reports").exists()


def test_the_wait_ends_shortly_after_the_reset_and_is_no_working_time(tmp_path: Path, clock: Clock) -> None:
    ticks: list[str] = []
    before, resets_at = limit_wait.working_clock(), reset(2 * HOUR)
    result = limit_wait.wait(tmp_path, resets_at, tick=ticks.append)
    assert result is not None and result.resumed
    assert resets_at + 60 < time.time() < resets_at + 300
    assert result.seconds == pytest.approx(2 * HOUR + 120, abs=90) and limit_wait.waited() == pytest.approx(result.seconds)
    assert limit_wait.working_clock() - before < 30  # real seconds of this test only
    assert len(ticks) >= 2 * HOUR / limit_wait.TICK_S and limit_wait.TICK_S < ai_review.STALL_SECONDS / 2
    assert "KI" in _stage_label(ticks[0]) or "AI" in _stage_label(ticks[0])
    assert _stage_label(ticks[0]) != ticks[0]


def test_a_run_waits_three_times_over_all_its_processes(tmp_path: Path, clock: Clock) -> None:
    script = ("import sys, time; from samcloud.assistant import limit_wait as w; w.MARGIN_S = 0\n"
              "print(w.wait(sys.argv[1], time.time() - 1) is not None)")
    with limit_wait.one_run():
        with limit_wait.one_run():  # a part of the same run
            assert limit_wait.wait(tmp_path, reset(60)) and limit_wait.wait(tmp_path, reset(60))
        for expected in ("True", "False"):
            done = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, env=dict(os.environ))
            assert done.stdout.split()[-1] == expected, done.stderr
        assert limit_wait.wait(tmp_path, reset(60)) is None
        assert limit_wait.run_waited(tmp_path) > 240
    assert limit_wait.RUN_ENV not in os.environ
    assert limit_wait.wait(tmp_path, reset(60))  # the next run


def test_the_user_ends_the_waiting_for_the_whole_run(tmp_path: Path, clock: Clock) -> None:
    site = tmp_path / "products" / "scan_cad" / "outdoor"  # shown and stopped on the page of the capture
    seen: list[Any] = []
    clock.at[HOUR] = lambda: seen.append((limit_wait.current(tmp_path), limit_wait.request_stop(tmp_path)))
    result = limit_wait.wait(site, reset(4 * HOUR), scope="site")
    assert result is not None and result.outcome == "stopped" and result.seconds < 1.2 * HOUR
    assert seen[0][0]["scope"] == "site" and seen[0][1] is True
    assert limit_wait.current(tmp_path) is None and not limit_wait.request_stop(tmp_path)
    assert limit_wait.wait(tmp_path, reset(HOUR)) is None


def test_a_dead_process_waits_no_more(tmp_path: Path, clock: Clock) -> None:
    seen: list[Any] = []

    def look() -> None:
        path = tmp_path / "reports" / limit_wait.STATE
        seen.append(limit_wait.current(tmp_path))
        data = json.loads(path.read_text(encoding="utf-8"))
        data["waiting"]["pid_started_at"] -= 1000  # the number belongs to another process now
        path.write_text(json.dumps(data), encoding="utf-8")
        seen.append(limit_wait.current(tmp_path))

    clock.at[60.0] = look
    assert limit_wait.wait(tmp_path, reset(HOUR))
    assert seen[0] and seen[1] is None


# ------------------------------------------------------------------------------------------------- the review


def test_the_review_goes_on_with_the_open_elements_after_the_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    project = make_project(tmp_path)
    ids = _six_ids(project)
    stages: list[str] = []
    report, provider = _review(project, monkeypatch, [
        verdict(*[(item, "ok", "fine") for item in ids[:3]]), limit(4 * HOUR), verdict(*[(item, "ok", "fine") for item in ids[3:]])],
        progress=lambda _fraction, text: stages.append(text))
    assert report.status in ("ok", "no_changes") and report.elements_checked == 6 and not set(ids) & set(report.open_elements)
    assert report.stop_error_kind == "" and report.stop_reason == ""
    asked = [[m.content for m in request if m.role == "user" and "Review batch" in m.content] for request in provider.requests]
    assert sum(ids[0] in " ".join(texts) for texts in asked) == 1  # nothing is checked twice
    assert any(text.startswith("waiting for the Claude usage limit until ") for text in stages)
    assert report.limit_wait_seconds == pytest.approx(4 * HOUR + 120, abs=90) and len(report.limit_waits) == 1
    assert report.seconds < 10 * 60 and report.time_limit_s < 4 * HOUR  # the limit alone would have been over
    line = ai_review.format_summary_line(report.to_dict())
    assert "4 h" in line and ("limit" in line.lower())


def test_a_change_from_before_the_limit_is_there_exactly_once_after_the_wait(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    project = make_project(tmp_path, with_cloud=True)
    ids, path = ["W005", "W001", "W002", "W003", "W004", "O001"], assistant_dir(project, LEVEL_ID) / "edits.json"
    batches = review.make_batches
    seen: list[Any] = []
    clock.at[HOUR] = lambda: seen.append(json.loads(path.read_text(encoding="utf-8"))["edits"])
    script = [call("set_wall_thickness", target="W005", thickness_m=0.15, reason="fit_surface measures 0.15 m"),
              verdict((ids[0], "fixed", "thickness measured 0.15"), *[(item, "ok", "") for item in ids[1:3]]),
              limit(4 * HOUR), verdict(*[(item, "ok", "") for item in ids[3:]])]

    def in_my_order(rows: Any, size: int, kind: str) -> Any:
        known = {str(row["id"]): row for row in rows}
        return [[known[item] for item in ids[:3]], [known[item] for item in ids[3:]]] if set(ids) <= set(known) else batches(rows, size, kind)

    def setattr_(*args: Any, **options: Any) -> None:  # the helper takes the rows in their own order
        monkeypatch.setattr(*((review, "make_batches", in_my_order) if args[:2] == (review, "make_batches") else args), **options)

    report, _ = _review(project, SimpleNamespace(setattr=setattr_), script)
    after = json.loads(path.read_text(encoding="utf-8"))["edits"]
    assert len(report.limit_waits) == 1 and report.limit_waits[0]["outcome"] == "resumed"
    assert len(seen[0]) == 1 and seen[0][0]["status"] == "active"  # saved while it waits
    assert [item["id"] for item in after] == [seen[0][0]["id"]] == report.edit_ids and after[0]["status"] == "active"
    assert report.geometry_fixed == 1 and not set(ids) & set(report.open_elements)


def test_without_a_near_reset_the_review_stops_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    project = make_project(tmp_path)
    ids = _six_ids(project)
    for error in (limit(None), limit(window="seven_day"), limit(8 * HOUR)):
        report, _ = _review(project, monkeypatch, [verdict(*[(item, "ok", "") for item in ids[:3]]), error])
        assert report.status == "incomplete" and report.stop_error_kind == "rate_limited" and report.limit_waits == []
    assert clock.offset == 0


def test_after_three_waits_the_review_ends_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    project = make_project(tmp_path)
    ids = _six_ids(project)
    report, _ = _review(project, monkeypatch, [verdict(*[(item, "ok", "") for item in ids[:3]]), *[limit(HOUR) for _ in range(4)]])
    assert report.status == "incomplete" and len(report.limit_waits) == 3 and set(ids[3:]) <= set(report.open_elements)


def test_stopping_the_wait_keeps_and_exports_what_is_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    project = make_project(tmp_path)
    ids = _six_ids(project)
    clock.at[HOUR] = lambda: limit_wait.request_stop(project)
    exported: list[str] = []

    def reviewed(*_args: Any, **options: Any) -> Any:
        report, _ = _review(project, monkeypatch, [verdict(*[(item, "ok", "") for item in ids[:3]]), limit(4 * HOUR)],
                            progress=options["progress"])
        report.applied_ops = 1
        return report

    real = review.run_review
    monkeypatch.setattr(ai_review, "check_active", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(ai_review, "run_auto_tools", lambda *_a, **_k: None)
    calls: list[int] = []
    monkeypatch.setattr(review, "run_review", lambda *a, **k: real(*a, **k) if calls else (calls.append(1), reviewed(*a, **k))[1])
    result = ai_review.run_review_step(project, LEVEL_ID, "indoor", provider="openai", model="fake", poll_seconds=0.01,
                                       exporter=lambda _project, scope: (exported.append(scope), {"dxf": False, "ifc": False})[1])
    assert result["status"] == "incomplete" and result["elements_checked"] == 3 and exported == [LEVEL_ID]
    assert result["limit_waits"][0]["outcome"] == "stopped" and result["stop_error_kind"] == "rate_limited"
    assert ai_review.can_continue(result)


def test_a_fixed_time_limit_does_not_count_the_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    monkeypatch.setattr(ai_review, "check_active", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(ai_review, "run_auto_tools", lambda *_a, **_k: None)
    monkeypatch.setattr(ai_review, "review_timeout", lambda _settings: 600.0)

    def waits(_project: Any, _scope: str, **options: Any) -> Any:
        result = limit_wait.wait(tmp_path, reset(5 * HOUR), tick=lambda text: options["progress"](0.5, text))
        time.sleep(0.2)
        return review.ReviewReport(status="no_changes", limit_wait_seconds=result.seconds)

    monkeypatch.setattr(review, "run_review", waits)
    result = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", provider="openai", model="fake", reexport=False, poll_seconds=0.01)
    assert result["status"] == "no_changes" and result["seconds"] < 60 and result["limit_wait_seconds"] > 5 * HOUR


def test_cancelling_the_job_ends_the_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    monkeypatch.setattr(ai_review, "check_active", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(ai_review, "run_auto_tools", lambda *_a, **_k: None)
    clock.step, token, ended = 0.0, CancelToken(), []
    real_sleep = time.sleep
    clock.at[0.0] = token.cancel
    monkeypatch.setattr(limit_wait, "_sleep", lambda seconds: (clock.sleep(seconds), real_sleep(0.01)))
    monkeypatch.setattr(review, "run_review", lambda *_a, **_k: ended.append(limit_wait.wait(tmp_path, reset(HOUR)).outcome))
    with pytest.raises(Cancelled):
        ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", provider="openai", model="fake", cancel_check=token.is_cancelled,
                                  poll_seconds=0.01)
    for _ in range(300):
        if ended:
            break
        real_sleep(0.01)
    assert ended == ["cancelled"] and limit_wait.current(tmp_path) is None


# ------------------------------------------------------------------------------------------------- co-decision, times


def test_the_co_decision_waits_and_asks_the_same_question_again(tmp_path: Path, clock: Clock) -> None:
    answer = say(json.dumps({"choice": "arc", "confidence": 0.9, "reason": "x"}))
    advisor = Advisor(tmp_path, "level_1", AssistantSettings(), LimitProvider([limit(3 * HOUR), answer]), model="fake-model")
    assert advisor.ask("corner", "round?", ["sharp", "arc"], default="sharp") == "arc"
    assert len(advisor.entries) == 1 and advisor.spent_s < 60 and not advisor.stopped

    weekly = Advisor(tmp_path, "level_1", AssistantSettings(), LimitProvider([limit(window="seven_day")]), model="fake-model")
    assert weekly.ask("corner", "round?", ["sharp", "arc"]) is None and "RateLimited" in weekly.entries[0]["fallback"]

    cancelled = Advisor(tmp_path, "level_1", AssistantSettings(), LimitProvider([limit(3 * HOUR)]), model="fake-model",
                        cancel_check=lambda: True)
    assert cancelled.ask("corner", "round?", ["sharp", "arc"]) is None


def test_the_job_of_a_storey_hands_its_cancel_to_the_co_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    seen: dict[str, Any] = {}

    class Run:
        def __init__(self, *_args: Any, **options: Any) -> None:
            seen.update(options)

        __enter__ = lambda self: None  # noqa: E731
        __exit__ = lambda self, *_exc: False  # noqa: E731

    monkeypatch.setattr(advisor_module, "codecide_run", Run)
    monkeypatch.setattr(ai_review, "pin_run_model", lambda *_a: (None, None))

    def steps(*args: Any, timings: dict[str, float], **_options: Any) -> None:
        jobs._run_workflow_steps([("AI review", lambda _report: limit_wait.wait(tmp_path, reset(HOUR)), False)],
                                 lambda *_a: None, args[4], args[5], timings)

    monkeypatch.setattr(jobs, "_run_all_steps", steps)
    token = CancelToken()
    jobs.run_all(tmp_path, tmp_path / "x.las", LEVEL_ID, lambda *_a: None, token, jobs.logging.getLogger("x"))
    metrics = json.loads(jobs.dxf_run_metrics_path(tmp_path).read_text(encoding="utf-8"))
    assert seen["cancel_check"] == token.is_cancelled
    assert metrics["total_seconds"] < 60 and metrics["step_seconds"]["AI review"] < 60 and metrics["limit_wait_seconds"] > HOUR
    auto_dxf._combine_metrics(tmp_path, [{**metrics}, {**metrics}], ["a", "b"])
    both = json.loads(jobs.dxf_run_metrics_path(tmp_path).read_text(encoding="utf-8"))
    assert both["limit_wait_seconds"] > 2 * HOUR and both["total_seconds"] < 120


def test_the_expected_end_moves_by_the_wait(tmp_path: Path, clock: Clock) -> None:
    started, seen = time.time(), []
    clock.at[HOUR] = lambda: seen.append(limit_wait.seconds_since(tmp_path, started))
    limit_wait.wait(tmp_path, reset(2 * HOUR))
    assert seen[0] == pytest.approx(2 * HOUR + 120, abs=5)  # the whole wait is known from its start
    assert limit_wait.seconds_since(tmp_path, started) == pytest.approx(2 * HOUR + 120, abs=90)
    assert limit_wait.seconds_since(tmp_path, time.time() + 1) == 0
    assert home._remaining_seconds({"export_until": started + 100}, started + HOUR, HOUR) == pytest.approx(100)


# ------------------------------------------------------------------------------------------------- the export queue


@pytest.mark.parametrize("manual", [False, True])
def test_the_storeys_of_the_export_queue_are_one_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, clock: Clock, manual: bool) -> None:  # noqa: F811
    project = _project(tmp_path)
    _storeys(project, "level_2", "level_3")
    page, waits, stop = _page(project, monkeypatch), [], []
    start = DxfJobRunner.start

    def job(runner: DxfJobRunner, *args: Any, **options: Any) -> None:
        start(runner, *args, **options)
        monkeypatch.setattr(limit_wait, "_PROCESS_RUN", f"process {len(held.calls)}")  # every job is a process of its own
        if stop:
            clock.at.clear()
            clock.at[clock.offset] = lambda: limit_wait.request_stop(project)
        for _ in range(2):
            waits.append(limit_wait.wait(project, reset(600)))

    monkeypatch.setattr(DxfJobRunner, "start", job)
    storeys = [("run_all", name) for name in (LEVEL_ID, "level_2", "level_3")]

    def request() -> None:
        waits.clear()
        if manual:  # the button starts the first one itself, the queue has the others
            page.start(*storeys[0])
            page.shared.queue = storeys[1:]
        else:
            page.request_exports(list(storeys))
        for _ in storeys:
            held.end()
            page.poll()
        assert page.shared.queue == [] and limit_wait.RUN_ENV not in os.environ

    request()
    assert [item is not None for item in waits] == [True, True, True, False, False, False]
    stop.append(True)
    request()  # the next request waits again, until the user does not want to: then no storey waits any more
    assert [getattr(item, "outcome", None) for item in waits] == ["stopped", None, None, None, None, None]
    stop.clear()
    clock.at.clear()
    request()
    assert waits[0].resumed and len(held.calls) == 9


def test_a_request_during_a_running_export_is_a_new_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, clock: Clock) -> None:  # noqa: F811
    project = _project(tmp_path)
    page, runs = _page(project, monkeypatch), []
    start = DxfJobRunner.start
    monkeypatch.setattr(DxfJobRunner, "start", lambda runner, *args, **options: (
        runs.append(os.environ[limit_wait.RUN_ENV]), start(runner, *args, **options))[1])
    page.request_exports([("run_all", LEVEL_ID), ("export_ifc", LEVEL_ID)])
    clock.at[600.0] = lambda: limit_wait.request_stop(project)
    with limit_wait.one_run(runs[0]):  # the running job: the user does not want to wait
        assert limit_wait.wait(project, reset(HOUR)).outcome == "stopped"
    page.request_exports([("run_all", LEVEL_ID), ("export_ifc", LEVEL_ID)])
    assert len(runs) == 1
    with limit_wait.one_run(runs[0]):  # still holds for the running job
        assert limit_wait.wait(project, reset(HOUR)) is None
    for _ in range(3):
        held.end()
        page.poll()
    assert len(runs) == 3 and runs[1] == runs[2] != runs[0]
    with limit_wait.one_run(runs[1]):
        assert limit_wait.wait(project, reset(HOUR)).resumed


def test_the_drawings_and_the_outdoor_zone_of_a_run_share_their_waits(tmp_path: Path, clock: Clock) -> None:
    script = "import sys, time; from samcloud.assistant import limit_wait as w; w.MARGIN_S = 0\nprint(w.wait(sys.argv[1], time.time() - 1) is not None)"
    site = tmp_path / "products" / "scan_cad" / "outdoor"
    seen: list[bool] = []

    def surroundings(*_args: Any) -> None:
        done = subprocess.run([sys.executable, "-c", script, str(site)], capture_output=True, text=True, env=dict(os.environ))
        seen.append(done.stdout.split()[-1] == "True")

    @limit_wait.one_run()  # as run_auto_dxf and the drawings of a scan
    def stage() -> None:
        clock.at[clock.offset] = lambda: limit_wait.request_stop(tmp_path)
        assert limit_wait.wait(tmp_path, reset(HOUR)).outcome == "stopped"
        surroundings()

    stage()
    surroundings()
    assert seen == [False, True]


# ------------------------------------------------------------------------------------------------- a sleeping computer


def _step(monkeypatch: pytest.MonkeyPatch, work: Any) -> dict[str, Any]:
    monkeypatch.setattr(ai_review, "check_active", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(ai_review, "run_auto_tools", lambda *_a, **_k: None)
    monkeypatch.setattr(review, "run_review", work)
    return ai_review.run_review_step(Path("."), LEVEL_ID, "indoor", provider="openai", model="fake", reexport=False, poll_seconds=0.01)


@pytest.mark.parametrize("waiting", [False, True])
def test_a_sleeping_computer_is_no_silence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock, waiting: bool) -> None:
    monkeypatch.setattr(ai_review, "review_timeout", lambda _settings: 600.0)  # neither guard counts the sleep

    def work(*_args: Any, **options: Any) -> Any:
        options["progress"](0.1, "batch 1/2")
        time.sleep(0.05)
        if waiting:
            def night(_seconds: float) -> None:
                clock.offset += 3 * HOUR
                threading.Event().wait(0.2)  # the watching thread looks first after waking up

            monkeypatch.setattr(limit_wait, "_sleep", night)
            assert limit_wait.wait(tmp_path, reset(2 * HOUR), tick=lambda text: options["progress"](0.1, text)).resumed
        else:
            clock.offset += 8 * HOUR
            time.sleep(0.2)
        return review.ReviewReport(status="no_changes")

    result = _step(monkeypatch, work)
    assert result["status"] == "no_changes" and result["seconds"] < 60, result


def test_a_clock_that_is_set_back_is_no_sleep(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    before = awake.clock()
    clock.offset += 8 * HOUR
    assert awake.clock() - before < 5
    skipped = awake._skipped
    clock.offset -= 5 * HOUR
    awake.clock()
    assert awake._skipped == skipped >= 8 * HOUR - 5
    clock.offset += 10.0
    awake.clock()
    assert awake._skipped == skipped


def test_a_real_standstill_is_still_found(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    monkeypatch.setattr(ai_review, "review_timeout", lambda _settings: None)
    ended = threading.Event()

    def work(*_args: Any, **options: Any) -> Any:
        options["progress"](0.1, "batch 1/2")
        clock.offset += 8 * HOUR  # slept, and hangs afterwards while the computer runs
        for _ in range(400):
            awake.clock()
            clock.offset += 10.0
            if ended.wait(0.005):
                break
        return review.ReviewReport(status="no_changes")

    result = _step(monkeypatch, work)
    ended.set()
    assert result["status"] == "failed" and "hang guard" in result["reason"] and result["last_activity"] == "batch 1/2"
    assert ai_review.STALL_SECONDS <= result["last_activity_age_s"] < ai_review.STALL_SECONDS + 600


def test_the_guards_of_a_turn_do_not_count_the_sleep(clock: Clock) -> None:
    def turn() -> str:
        time.sleep(0.05)
        clock.offset += 8 * HOUR
        threading.Event().wait(review.POLL_S * 2 + 0.2)
        return "answer"

    assert review._run_watched(turn, {"t": 0.0}, 600.0, review._now() + 900.0) == (True, "answer")
    assert claude_code._run_coroutine(lambda: asyncio.to_thread(turn), 60.0) == "answer"


# ------------------------------------------------------------------------------------------------- progress while waiting


def test_the_co_decision_shows_the_wait_in_the_step_of_the_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    provider = LimitProvider([limit(HOUR), say(json.dumps({"choice": "arc", "confidence": 0.9, "reason": "x"}))])
    monkeypatch.setattr(advisor_module, "build_advisor", lambda project, scope, **options: (Advisor(
        project, scope, AssistantSettings(), provider, model="fake-model", cancel_check=options["cancel_check"], tick=options["tick"]), ""))
    monkeypatch.setattr(ai_review, "pin_run_model", lambda *_a: (None, None))
    shown: list[tuple[float, str]] = []

    def steps(*args: Any, timings: dict[str, float], **_options: Any) -> None:
        def draw(report: Any) -> None:
            report(0.5, "drawing")
            assert advisor_module.current().ask("corner", "round?", ["sharp", "arc"]) == "arc"

        jobs._run_workflow_steps([("Clean plan", draw, False)], args[3], args[4], args[5], timings)

    monkeypatch.setattr(jobs, "_run_all_steps", steps)
    jobs.run_all(tmp_path, tmp_path / "x.las", LEVEL_ID, lambda *args: shown.append(args), CancelToken(), jobs.logging.getLogger("x"))
    texts = [text for _fraction, text in shown]
    waits = [item for item in shown if "waiting for the Claude usage limit until " in item[1]]
    assert len(waits) >= HOUR / limit_wait.TICK_S and {item[0] for item in waits} == {0.5}  # job_status.json stays fresh
    assert waits[0][1].startswith("Step 1/1: Clean plan – ") and "waiting for" not in _stage_label(waits[0][1])
    assert texts[texts.index(waits[-1][1]) + len([t for t in texts if t == waits[-1][1]])] == "Step 1/1: Clean plan – drawing"


def test_the_start_page_does_not_take_a_waiting_job_for_dead(tmp_path: Path, clock: Clock) -> None:
    status = tmp_path / "products" / "dxf" / "job_status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({"action": "run_all", "state": "running", "fraction": 0.4}), encoding="utf-8")
    old = time.time() - HOUR
    os.utime(status, (old, old))
    assert home._dxf_ifc_step(tmp_path)["status"] != "running"
    seen: list[Any] = []
    clock.at[600.0] = lambda: seen.append(home._dxf_ifc_step(tmp_path))
    limit_wait.wait(tmp_path, reset(HOUR))
    assert seen == [{"status": "running", "percent": 40.0}]


def test_the_outdoor_chain_passes_the_progress_of_the_ai_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    out, heard, seen = tmp_path / "products" / "environment", [], []
    (out / "cache").mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    monkeypatch.setattr(env_job, "_current_job", lambda _project: ({"state": "running", "started_at": started}, True))

    def step(*_args: Any, progress: Any = None, **_options: Any) -> dict[str, Any]:
        clock.at[600.0] = lambda: seen.append(env_job.environment_job_status(tmp_path)["activity"])
        limit_wait.wait(tmp_path, reset(HOUR), tick=lambda text: progress(0.3, text))
        return {"status": "ok", "line": ""}

    monkeypatch.setattr(ai_review, "run_review_step", step)
    progress = run_environment._ai_progress(out, lambda *args: heard.append(args))
    run_environment._step_ai_review(tmp_path, out, {}, out / "cache", progress=progress)
    assert seen[0].startswith("waiting for the Claude usage limit until ") and heard[0] == (0.3, seen[0])
    progress(1.0, "")
    assert env_job.environment_job_status(tmp_path)["activity"] == ""


@pytest.mark.parametrize("scan", [True, False])
def test_the_progress_of_the_capture_names_the_wait_of_its_outdoor_zone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock, scan: bool) -> None:
    project = test_auto_dxf._project(tmp_path, mode="indoor", levels=test_auto_dxf._levels("L1"))
    site, progress = project / "products" / "scan_cad" / "outdoor", project / "reports" / "progress.json"
    out = site / "products" / "environment"
    (out / "cache").mkdir(parents=True)
    (out / "cache" / "scene.pkl").write_bytes(b"x")
    progress.parent.mkdir(exist_ok=True)
    monkeypatch.setattr(env_job, "FOLLOW_S", 0.02)
    seen: list[str] = []

    def shown(expected: str) -> None:
        for _ in range(200):
            detail = str(json.loads(progress.read_text(encoding="utf-8")).get("detail"))
            if detail.startswith(expected):
                break
            threading.Event().wait(0.02)
        seen.append(detail)

    def chain(*_args: Any, **_options: Any) -> Any:  # the process of the outdoor zone
        say_ = run_environment._ai_progress(out, None)
        clock.at[600.0] = lambda: shown("waiting for")
        assert limit_wait.wait(site, reset(HOUR), tick=lambda text: say_(0.3, text)).resumed
        say_(0.4, "batch 2/3")
        shown("AI review")
        say_(1.0, "")
        return SimpleNamespace(returncode=0)

    if scan:
        monkeypatch.setattr(scan_run.subprocess, "run", chain)
        monkeypatch.setattr("samcloud.scan_cad.project.activate_scan_profile", lambda _project: None)
        run = object.__new__(scan_run.ScanRun)
        run.project, run.products, run.progress_file = project, project / "products", progress
        run.progress_lock, run.drawing = threading.Lock(), False
        run._site_review(None, None)
    else:
        test_auto_dxf._install(monkeypatch, test_auto_dxf._FakeJobs(project))
        monkeypatch.setattr(auto_dxf, "_outside", lambda *_args: (chain(), {"status": "completed", "warnings": []})[1])
        auto_dxf.run_auto_dxf(project)
    assert len(seen) == 2 and seen[0].startswith("waiting for the Claude usage limit until ") and seen[1] == "AI review"
    assert display_progress_text(seen[0]) != seen[0] and seen[0][-5:] in display_progress_text(seen[0])
    assert "waiting" not in json.loads(progress.read_text(encoding="utf-8"))["detail"]


def test_a_waiting_splat_names_the_limit_as_the_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    monkeypatch.setattr(splat_jobs, "_projects", lambda: {tmp_path})
    usual, seen = splat_jobs.waiting_hint(), []
    clock.at[600.0] = lambda: seen.append((splat_jobs.waiting_hint(), limit_wait.clock_text(limit_wait.current(tmp_path)["resume_at"])))
    limit_wait.wait(tmp_path, reset(HOUR))
    assert seen[0][0] != usual and seen[0][1] in seen[0][0] and "Claude" in seen[0][0]
    assert splat_jobs.waiting_hint() == usual


# ------------------------------------------------------------------------------------------------- the provider


def _info(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"status": "rejected", "resets_at": time.time() + HOUR, "rate_limit_type": "five_hour",
                              "overage_status": None, "raw": {}, **values})


def test_paid_extra_usage_is_recognised_and_becomes_a_used_up_limit() -> None:
    assert claude_code._uses_extra_usage(_info(overage_status="allowed"))
    assert claude_code._uses_extra_usage(_info(status="allowed", raw={"isUsingOverage": True}))
    assert not claude_code._uses_extra_usage(_info(overage_status="rejected"))
    assert not claude_code._uses_extra_usage(_info(status="allowed", overage_status="allowed"))  # possible, not used
    error = claude_code._extra_usage_error(_info())
    assert error.quota and error.window == "five_hour" and limit_wait.near(limit_wait.reset_of(error))
    assert claude_code._extra_usage_error(_info(resets_at=None)).retry_after is None


@pytest.mark.parametrize("allowed", [True, False])
def test_an_automatic_session_ends_at_the_first_paid_request(monkeypatch: pytest.MonkeyPatch, allowed: bool) -> None:
    class RateLimitEvent:
        rate_limit_info = _info(overage_status="allowed")

    class ResultMessage:
        result, subtype, is_error, usage, total_cost_usd, session_id, num_turns = "paid", "success", False, {}, 0.0, "s", 1

    class Client:
        def __init__(self, options: Any) -> None:
            pass

        async def __aenter__(self) -> "Client":
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            pass

        async def query(self, _prompt: Any) -> None:
            pass

        async def receive_response(self) -> Any:
            yield RateLimitEvent()
            yield ResultMessage()

    sdk = SimpleNamespace(ClaudeSDKClient=Client, ClaudeAgentOptions=lambda **options: options)
    provider = claude_code.ClaudeCodeProvider("token")
    monkeypatch.setattr(provider, "_sdk", lambda: sdk)
    monkeypatch.setattr(provider, "_child_pids", lambda: set())
    provider.allow_extra_usage = allowed
    if allowed:  # the chat of the user stays as it is
        assert provider.run_agent("s", "p", [], None, model="m").text == "paid"
    else:
        with pytest.raises(RateLimited) as caught:
            provider.run_agent("s", "p", [], None, model="m")
        assert caught.value.quota and 3500 < caught.value.retry_after <= HOUR


def test_a_near_reset_before_the_run_is_only_a_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: "claude.exe")
    monkeypatch.setattr(claude_code, "_auth_status", lambda *_a: {"loggedIn": True})
    for window, problem in (("five_hour", False), ("seven_day", True)):
        monkeypatch.setattr(claude_code, "_LOGIN_CHECKS", {})
        answer = ConnectionResult(False, "rate_limited", "limit", quota=True, retry_after=HOUR, window=window)
        monkeypatch.setattr("samcloud.assistant.providers.base.get_provider",
                            lambda *_a: SimpleNamespace(timeout=0, test_connection=lambda _model: answer))
        warnings: list[str] = []
        found = claude_code.login_problem(SimpleNamespace(model="m", claude_cli_path=""), {}, probe=True, warn=warnings.append)
        assert bool(found) is problem and bool(warnings) is not problem


# ------------------------------------------------------------------------------------------------- the page


@pytest.mark.anyio
async def test_the_page_shows_the_wait_and_ends_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time()
    entry = {"id": "w1", "scope": "level_1", "pid": os.getpid(), "pid_started_at": limit_wait._process_started(os.getpid()),
             "since": now, "resets_at": now + HOUR, "resume_at": now + HOUR + 120}
    path = tmp_path / "reports" / limit_wait.STATE
    path.parent.mkdir()
    path.write_text(json.dumps({"run": "r", "waits": [], "waiting": entry}), encoding="utf-8")

    def route() -> None:
        limit_wait_notice(lambda: tmp_path)

    route.__module__ = "tests.limit_wait_route"
    async with _page_user("/limit_wait", route, tmp_path, monkeypatch) as user:
        await asyncio.sleep(0.2)
        assert limit_wait.clock_text(entry["resume_at"]) in _element(user, "limit-wait").text
        user.find(marker="limit-wait-stop").click()
        await asyncio.sleep(0.2)
        assert limit_wait.current(tmp_path)["stopping"] is True
        assert limit_wait.clock_text(entry["resume_at"]) not in _element(user, "limit-wait").text
        path.write_text(json.dumps({"run": "r", "waits": [], "waiting": None}), encoding="utf-8")
        await asyncio.sleep(2.5)
        await user.should_not_see(marker="limit-wait")


@pytest.mark.anyio
@pytest.mark.parametrize("processing, language", [(False, "en"), (True, "de")])
async def test_home_follows_one_wait_with_or_without_processing(tmp_path, monkeypatch, processing, language):
    from conftest import use_language
    from test_scan_pages import _home, _open

    use_language(monkeypatch, language)
    project = _open(tmp_path, scan=False, workflow={"classification": "running"} if processing else {})
    monkeypatch.setattr(home.state.projects, "projects_directory", tmp_path)
    monkeypatch.setattr(home.state.processing, "is_running", lambda *_: processing)
    monkeypatch.setattr(home, "_render_recent_projects", lambda: None)
    job = project / "products" / "dxf" / "job_status.json"
    job.parent.mkdir(parents=True, exist_ok=True)
    job.write_text(json.dumps({"action": "run_all", "state": "running"}), encoding="utf-8")
    entry = {"id": "review", "pid": os.getpid(), "pid_started_at": limit_wait._process_started(os.getpid()),
             "since": time.time(), "resume_at": time.time() + HOUR}
    path = project / "reports" / limit_wait.STATE
    path.parent.mkdir(exist_ok=True)
    async with _page_user("/", _home, project, monkeypatch) as user:
        await user.should_not_see(marker="limit-wait")
        path.write_text(json.dumps({"waiting": entry}), encoding="utf-8")
        await asyncio.sleep(2.5)
        clock = limit_wait.clock_text(entry["resume_at"])
        assert clock in _element(user, "limit-wait").text
        assert _element(user, "limit-wait-stop").enabled
        assert _element(user, "home-dxf-step-status").text == home.t("ai_review.progress_waiting", time=clock)
        path.write_text("{}", encoding="utf-8")
        await asyncio.sleep(2.5)
        await user.should_not_see(marker="limit-wait")
        await user.should_not_see(marker="limit-wait-stop")
        assert clock not in _element(user, "home-dxf-step-status").text
