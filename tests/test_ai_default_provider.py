# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The Claude subscription is the default provider; a stored choice stays; a missing login is said before a long run."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

from samcloud.assistant import review
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers import claude_code
from samcloud.assistant.providers.base import ConnectionResult
from samcloud.dxf import ai_review


def _store(**values) -> None:
    path = ai_settings.user_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(values), encoding="utf-8")


OLD = {"enabled": True, "provider": "ollama", "model": ai_settings.OLLAMA_DEFAULT_MODEL, "auto_review": True}


def test_a_new_installation_uses_the_claude_subscription() -> None:
    settings = ai_settings.load_settings()
    assert (settings.provider, settings.model) == ("claude_code", ai_settings.AUTO_OPUS)
    assert ai_settings.AssistantSettings().provider == "claude_code"


@pytest.mark.parametrize("stored, provider", [
    ({**OLD, "privacy_ack_cloud": True}, "ollama"),  # the former default: the user is asked, nothing moves silently
    (OLD, "ollama"),
    ({**OLD, "privacy_ack_cloud": True, "model": "gemma4:26b"}, "ollama"),  # another model = a choice
    ({**OLD, "privacy_ack_cloud": True, "provider_set_by_user": True}, "ollama"),  # saved since the change = a choice
    ({**OLD, "privacy_ack_cloud": True, "provider": "openrouter", "model": "x/y"}, "openrouter"),
])
def test_a_stored_provider_never_moves_on_its_own(stored: dict, provider: str) -> None:
    _store(**stored)
    settings = ai_settings.load_settings()
    assert settings.provider == provider
    assert settings.model == stored["model"]
    assert ai_settings.provider_question() is (provider == "ollama" and not stored.get("provider_set_by_user"))


def test_the_question_is_asked_once_and_the_answer_is_a_choice() -> None:
    assert not ai_settings.provider_question()  # a new installation has nothing to answer
    _store(**OLD, privacy_ack_cloud=True)
    ai_settings.save_settings(replace(ai_settings.load_settings(), privacy_blur=True))
    assert ai_settings.provider_question()  # saving something else is no answer
    settings = ai_settings.answer_provider_question(False)
    assert settings.provider == "ollama" and not ai_settings.provider_question()
    _store(**OLD, privacy_ack_cloud=True)
    settings = ai_settings.answer_provider_question(True)
    assert (settings.provider, settings.model, settings.enabled) == ("claude_code", ai_settings.AUTO_OPUS, True)
    assert not ai_settings.provider_question()


def test_the_switch_needs_the_consent_to_a_cloud_service() -> None:
    _store(**OLD)
    with pytest.raises(ValueError):
        ai_settings.answer_provider_question(True)
    assert ai_settings.load_settings().provider == "ollama" and ai_settings.provider_question()
    settings = ai_settings.answer_provider_question(True, consent=True)
    assert settings.provider == "claude_code" and settings.privacy_ack_cloud and not settings.consent_missing


def test_choosing_another_provider_in_the_settings_is_an_answer() -> None:
    _store(**OLD)
    ai_settings.save_settings(replace(ai_settings.load_settings(), provider="openrouter", model="x/y"))
    assert not ai_settings.provider_question()


def test_without_consent_nothing_goes_to_the_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, "login_problem", lambda *a, **k: "")
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: "claude.exe")
    fresh = ai_settings.load_settings()
    monkeypatch.setenv("SAMCLOUD_AI_REVIEW_STEP", "")
    active, reason = ai_review.check_active(None, fresh)
    assert not active and reason == ai_review.setup_hint(fresh) and "agree" in reason
    agreed = replace(fresh, privacy_ack_cloud=True)
    assert ai_review.setup_hint(agreed) is None and ai_review.check_active(None, agreed) == (True, "")
    assert review.consent_hint(replace(fresh, provider="ollama")) == ""  # a local provider needs no consent
    assert ai_review.resolve_settings(provider="claude_code").consent_missing is False  # named on the command line


def _cli(monkeypatch: pytest.MonkeyPatch, state: dict, kind: str = "ok") -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(claude_code, "_LOGIN_CHECKS", {})
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: "claude.exe")
    monkeypatch.setattr(claude_code.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps(state)))

    def adapter(*_a):
        calls.append("request")
        return SimpleNamespace(timeout=0, test_connection=lambda model: ConnectionResult(kind == "ok", kind, ""))

    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", adapter)
    return calls


def test_login_states(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _cli(monkeypatch, {"loggedIn": True, "loginExpiresAt": "2099-01-01T00:00:00.000Z"})
    assert claude_code.login_problem(None, {}) == "" and not calls
    assert claude_code.login_problem(None, {}, probe=True) == "" and calls == ["request"]  # one tiny request before a long run
    _cli(monkeypatch, {"loggedIn": False})
    assert claude_code.login_problem(None, {})
    calls = _cli(monkeypatch, {"loggedIn": True, "loginExpiresAt": "2020-01-01T00:00:00.000Z"}, "auth")
    assert "expired" in claude_code.login_problem(None, {}) or "abgelaufen" in claude_code.login_problem(None, {})
    # counter-examples: the CLI renewed the login on its own; a usage limit is no missing login
    _cli(monkeypatch, {"loggedIn": True, "loginExpiresAt": "2020-01-01T00:00:00.000Z"}, "ok")
    assert claude_code.login_problem(None, {}) == ""
    _cli(monkeypatch, {"loggedIn": True, "loginExpiresAt": "2020-01-01T00:00:00.000Z"}, "rate_limited")
    assert claude_code.login_problem(None, {}) == ""


def test_a_long_run_says_it_at_the_start_and_keeps_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    _store(enabled=True, provider="claude_code", privacy_ack_cloud=True, auto_review=True)
    monkeypatch.setattr(ai_review, "setup_hint", lambda settings: f"{settings.provider}: not logged in.")
    lines: list[str] = []
    assert ai_review.announce(None, lines.append, ai_review=True) and "goes on without the AI review" in lines[0]
    assert "claude_code" in lines[0]
    lines.clear()
    assert ai_review.announce(None, lines.append, ai_review=False) == "" and not lines  # switched off: nothing to say
