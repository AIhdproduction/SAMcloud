# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Waiting for the reset of the Claude usage limit: when, how long, what stops it and what counts as time.  A fake clock
waits; there is no request to any AI."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.app.components.limit_wait import limit_wait_notice
from samcloud.app.pages import home
from samcloud.app.pages.dxf import _stage_label
from samcloud.assistant import advisor as advisor_module
from samcloud.assistant import limit_wait, review
from samcloud.assistant.advisor import Advisor
from samcloud.assistant.providers import claude_code
from samcloud.assistant.providers.base import ConnectionResult, RateLimited
from samcloud.assistant.settings import AssistantSettings
from samcloud.dxf import ai_review, jobs
from samcloud.dxf.cancel import CancelToken, Cancelled
from samcloud.engine import auto_dxf
from test_ai_account_limit import LimitProvider, _review
from test_ai_model_choice_project import _relink_samcloud_packages  # noqa: F401 - fixture after simulated pages
from test_ai_review_stall_retry import _six_ids
from test_apriltag_gui import _element, _page_user
from test_assistant_agent import say
from test_assistant_review import verdict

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
