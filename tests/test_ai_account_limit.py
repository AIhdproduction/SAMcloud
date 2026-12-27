# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Account and usage limit of the Claude subscription: who is logged in (screen only), a used-up limit before a long run,
and a review that stops in the middle and goes on later with the open elements only."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.app.components import assistant_settings as settings_card
from samcloud.app.pages import dxf as dxf_page
from samcloud.app.pages import projects as projects_page
from samcloud.assistant import review
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers import claude_code
from samcloud.assistant.providers.base import AuthError, ConnectionResult, RateLimited
from samcloud.core import secretfile
from samcloud.dxf import ai_review, jobs
from samcloud.dxf.job_runner import DxfJobRunner
from test_ai_review_stall_retry import StallProvider, _review_settings, _six_ids
from test_ai_model_choice_project import _relink_samcloud_packages  # noqa: F401 - fixture after simulated pages
from test_apriltag_gui import _element, _page_user
from test_assistant_review import CREDS, _use, verdict

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
REAL_ACCOUNT = claude_code.cli_account  # the suite replaces it by a stand-in
MAIL, ORG = "someone@example.org", "Example Ltd"
STATE = {"loggedIn": True, "email": MAIL, "orgName": ORG, "subscriptionType": "max", "loginExpiresAt": "2099-01-01T12:00:00.000Z"}


def _cli(monkeypatch: pytest.MonkeyPatch, state: dict, answer: ConnectionResult) -> list[Any]:
    asked: list[Any] = []
    monkeypatch.setattr(claude_code, "_LOGIN_CHECKS", {})
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: "claude.exe")
    monkeypatch.setattr(claude_code.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps(state)))
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda *_a: SimpleNamespace(
        timeout=0, test_connection=lambda model: (asked.append(model), answer)[1]))
    return asked


# ------------------------------------------------------------------------------------------------- account and limit

def test_the_account_is_read_and_stays_out_of_logs_and_messages(monkeypatch: pytest.MonkeyPatch, caplog: Any) -> None:
    caplog.set_level(logging.DEBUG)
    _cli(monkeypatch, STATE, ConnectionResult(True, "ok", ""))
    account = REAL_ACCOUNT()
    assert (account["email"], account["organisation"], account["plan"], account["until"].year) == (MAIL, ORG, "max", 2099)
    secretfile.write_private_yaml(ai_settings.user_settings_path(), {
        "enabled": True, "auto_review": True, "provider": "claude_code", "model": "claude-x", "privacy_ack_cloud": True})
    lines: list[str] = []
    _cli(monkeypatch, STATE, ConnectionResult(False, RateLimited.kind, "resets 12am", quota=True))
    assert ai_review.announce(None, lines.append, ai_review=True)
    text = " ".join(lines) + caplog.text
    assert MAIL not in text and ORG not in text
    _cli(monkeypatch, {"loggedIn": False}, ConnectionResult(True, "ok", ""))
    assert REAL_ACCOUNT()["logged_in"] is False
    monkeypatch.setattr(claude_code.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="an older program"))
    assert REAL_ACCOUNT() == {}


def test_a_used_up_limit_is_named_with_its_reset_before_the_long_run(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = SimpleNamespace(model="claude-x", claude_cli_path="")
    asked = _cli(monkeypatch, STATE, ConnectionResult(False, RateLimited.kind, "weekly limit - reset: 2099-01-02 00:00", quota=True))
    problem = claude_code.login_problem(settings, {}, probe=True)
    assert "limit" in problem and "2099-01-02 00:00" in problem and asked == ["claude-x"]
    asked = _cli(monkeypatch, STATE, ConnectionResult(True, "ok", ""))
    assert claude_code.login_problem(settings, {}, probe=True) == "" and len(asked) == 1


def test_too_many_requests_just_now_do_not_stop_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    settings, busy, warnings = SimpleNamespace(model="claude-x", claude_cli_path=""), ConnectionResult(False, RateLimited.kind, "429 rate limit"), []
    monkeypatch.setattr(claude_code, "RETRY_AFTER_S", 0.0)
    asked = _cli(monkeypatch, STATE, busy)
    assert claude_code.login_problem(settings, {}, probe=True, warn=warnings.append) == ""
    assert len(asked) == 2 and "too many requests" in warnings[0]  # asked again once, then started with a warning
    for text, status, resets, quota in (("API Error: rate limit exceeded", 429, None, False), ("Too many requests", 429, None, False),
                                        ("You've hit your weekly limit", None, None, True), ("rejected", 429, time.time() + 60, True)):
        error = claude_code._result_error(SimpleNamespace(result=text, errors=None, api_error_status=status, subtype="x"), (), resets)
        assert isinstance(error, RateLimited) and error.quota is quota, text


def test_the_reset_time_of_the_program_reaches_the_error() -> None:
    message = SimpleNamespace(result="You've hit your weekly limit", errors=None, api_error_status=None, subtype="success")
    resets = time.time() + 3600
    error = claude_code._result_error(message, (), resets)
    assert isinstance(error, RateLimited) and 3500 < error.retry_after <= 3600
    assert time.strftime("%Y-%m-%d %H:%M", time.localtime(resets)) in str(error)
    assert claude_code._result_error(message, ()).retry_after is None


@pytest.mark.anyio
async def test_the_project_form_and_the_settings_show_the_account(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("SAMCLOUD_AI_PROVIDER", "SAMCLOUD_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(settings_card, "provider_setup_hint", lambda settings, creds: None)
    _cli(monkeypatch, STATE, ConnectionResult(True, "ok", ""))
    monkeypatch.setattr(claude_code, "cli_account", REAL_ACCOUNT)

    def route() -> None:
        settings_card.render_assistant_settings_card()

    route.__module__ = "tests.claude_account_route"
    for path, page in (("/projects", projects_page.render), ("/claude-account", route)):
        async with _page_user(path, page, None, monkeypatch) as user:
            await asyncio.sleep(0.6)
            text = _element(user, "claude-account").text
            assert MAIL in text and ORG in text and "2099" in text
            assert "claude auth login" in _element(user, "claude-account-change").text


# --------------------------------------------------------------------------------------- stop and go on with the rest

class LimitProvider(StallProvider):
    def chat(self, messages: Any, tools: Any, **options: Any) -> Any:
        if self._script and isinstance(self._script[0], Exception):
            raise self._script.pop(0)
        return super().chat(messages, tools, **options)


def _review(project: Path, monkeypatch: pytest.MonkeyPatch, script: list[Any], **options: Any) -> tuple[Any, LimitProvider]:
    provider = LimitProvider(script)
    _use(monkeypatch, provider)
    monkeypatch.setattr(review, "make_batches", lambda rows, size, kind: [list(rows[i:i + 3]) for i in range(0, min(len(rows), 6), 3)])
    return review.run_review(project, LEVEL_ID, kind="indoor", creds=dict(CREDS), logger=lambda _line: None,
                             settings=_review_settings(review_priority=False), **options), provider


@pytest.mark.parametrize("error", [RateLimited("weekly limit"), AuthError("login expired")])
def test_a_stopped_review_goes_on_with_the_open_elements_only(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    project = make_project(tmp_path)
    ids = _six_ids(project)
    first, _ = _review(project, monkeypatch, [verdict(*[(item, "ok", "fine") for item in ids[:3]]), error])
    assert first.status == "incomplete" and first.elements_checked == 3
    assert not set(ids[:3]) & set(first.open_elements) and set(ids[3:]) <= set(first.open_elements)
    report = ai_review.latest_review(project, LEVEL_ID)
    assert ai_review.can_continue(report)

    # stopped again before anything was checked: nothing is lost
    again, _ = _review(project, monkeypatch, [error], only_open=True)
    assert again.open_elements == first.open_elements and again.elements_checked == 3 and again.status == "incomplete"

    second, provider = _review(project, monkeypatch, [verdict(*[(item, "ok", "fine") for item in ids[3:]])], only_open=True)
    batches = [m.content for m in provider.requests[0] if m.role == "user" and "Review batch" in m.content]
    assert batches and all(f'"{item}"' in batches[0] for item in ids[3:])
    assert second.elements_total == first.elements_total and second.elements_checked == 3 + 6  # two batches of three
    assert set(second.open_elements) == set(first.open_elements[6:])
    assert {entry["id"] for entry in second.elements} >= set(ids) and second.continued_from == again.started_at


def test_another_plan_is_checked_completely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path)
    ids = _six_ids(project)
    first, _ = _review(project, monkeypatch, [verdict(*[(item, "ok", "") for item in ids[:3]]), RateLimited("limit")])
    monkeypatch.setattr(review, "_plan_basis", lambda *_a: "computed again")
    second, _ = _review(project, monkeypatch, [RateLimited("limit")], only_open=True)
    assert len(second.open_elements) == second.elements_total == first.elements_total and not second.continued_from


def test_the_command_reaches_the_review_and_undoes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr("samcloud.dxf.job_runner.subprocess.Popen", lambda command, **_k: (
        started.append(command), SimpleNamespace(pid=1, poll=lambda: 0))[1])
    las = tmp_path / "cloud.las"
    las.write_bytes(b"")
    DxfJobRunner(tmp_path).start("run_all", las=las, level=LEVEL_ID, ai_review_fresh="open")
    command = started[0]
    assert command[command.index("--ai-review-fresh") + 1] == "open"
    assert jobs._cli_review_kwargs(SimpleNamespace(ai_review=None, ai_review_fresh="open"))["ai_review_fresh"] == "open"

    seen: list[dict] = []
    monkeypatch.setattr(ai_review, "undo_review_edits", lambda *_a, **_k: pytest.fail("a continued review undoes nothing"))
    monkeypatch.setattr(ai_review, "check_active", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(ai_review, "run_auto_tools", lambda *_a, **_k: None)
    monkeypatch.setattr(review, "run_review", lambda *_a, **options: (seen.append(options), review.ReviewReport(status="no_changes"))[1])
    ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", fresh="open", provider="openai", model="fake", reexport=False)
    assert seen and seen[0]["only_open"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("open_scope, expected", [
    ("level_1", ("run_all", "level_1", {"review_open": True})), ("site", ("site", False, {"review_open": True})), ("", None)])
async def test_the_page_offers_to_go_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, open_scope: str, expected: Any) -> None:
    project = tmp_path / "proj"
    (project / "reports").mkdir(parents=True)
    base = {"status": "incomplete", "provider": "claude_code", "model": "m", "stop_error_kind": "rate_limited"}
    for scope in ("level_1", "level_2", "site"):
        extra = {"open_elements": ["W002"]} if scope == open_scope else {"status": "ok", "stop_error_kind": "", "open_elements": []}
        (project / "reports" / f"ai_review_{scope}.json").write_text(json.dumps([{**base, "scope": scope, **extra}]), encoding="utf-8")
    started: list[tuple] = []
    controller = SimpleNamespace(project_dir=project, available_levels=lambda: [{"id": "level_1", "name": "EG", "floor_z": 0.0}],
                                 is_running=lambda: False, environment_running=lambda: False)

    def route() -> None:
        page = dxf_page.DxfPage.__new__(dxf_page.DxfPage)
        page.controller, page.job_buttons = controller, []
        page.start = lambda action, scope, **options: started.append((action, scope, options))
        page.start_environment = lambda rerun, **options: started.append(("site", rerun, options))
        page.build_ai_review_card()

    route.__module__ = "tests.ai_review_continue_route"
    monkeypatch.setattr(ai_review, "resolve_settings", lambda **_k: SimpleNamespace(provider="claude_code", model="m"))
    async with _page_user("/dxf_continue", route, project, monkeypatch) as user:
        await asyncio.sleep(0.3)
        if expected is None:
            await user.should_not_see(marker="ai-review-continue")
        else:
            user.find(marker="ai-review-continue").click()
            await asyncio.sleep(0.2)
    assert started == ([] if expected is None else [expected])
