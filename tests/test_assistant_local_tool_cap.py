# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Local review batch tool-call cap: finalise edits early without changing the default behaviour."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import agent as agent_module
from samcloud.assistant import review
from samcloud.assistant.settings import AssistantSettings
from test_assistant_agent import FakeProvider, call, say


CREDS = {"ollama_url": "http://127.0.0.1:9"}


@pytest.fixture(autouse=True)
def _private_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setattr(review, "_free_vram_gb", lambda: None)


def _settings(**overrides: Any) -> AssistantSettings:
    values: dict[str, Any] = {
        "enabled": True,
        "auto_review": True,
        "provider": "ollama",
        "model": "fake-model",
        "cost_limit_request_usd": 0.0,
        "cost_limit_project_day_usd": 0.0,
        "review_batch_size": 6,
        **overrides,
    }
    return AssistantSettings(**values)


def _batch_prompts(provider: FakeProvider) -> list[str]:
    return [message.content for request in provider.requests for message in request
            if message.role == "user" and "Review batch " in message.content]


def test_local_batch_cap_finalises_and_keeps_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    final = say("Done.\nREVIEW " + json.dumps({"elements": [{"id": "W005", "verdict": "fixed", "reason": "0.15 m"}]}))
    provider = FakeProvider([
        call("set_wall_thickness", target="W005", thickness_m=0.15, reason="fit_surface measures 0.15 m"),
        call("element_fit", element_id="W001", reason="measure"),
        call("element_fit", element_id="W002", reason="measure"),
        final,
    ])
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda _name, _settings, _creds: provider)

    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(local_max_tool_calls_per_batch=2),
                               creds=dict(CREDS), logger=lambda _message: None)

    assert report.applied_edits >= 1 and report.geometry_fixed >= 1
    assert any(message.content == agent_module.LIMIT_HINT for request in provider.requests for message in request)
    prompts = _batch_prompts(provider)
    assert prompts and all("Local-model rule: first read the dossier line, then decide." in prompt for prompt in prompts)
    assert "at most 1 tool call per object" in prompts[0]


def test_local_batch_cap_off_keeps_existing_limit_and_omits_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = FakeProvider([
        call("set_wall_thickness", target="W005", thickness_m=0.15, reason="fit_surface measures 0.15 m"),
        call("element_fit", element_id="W001", reason="measure"),
        call("element_fit", element_id="W002", reason="measure"),
        say("Done.\nREVIEW " + json.dumps({"elements": [{"id": "W005", "verdict": "fixed", "reason": "0.15 m"}]})),
    ])
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda _name, _settings, _creds: provider)

    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(),
                               creds=dict(CREDS), logger=lambda _message: None)

    assert report.applied_edits >= 1 and report.geometry_fixed >= 1
    assert not any(message.content == agent_module.LIMIT_HINT for request in provider.requests for message in request)
    prompts = _batch_prompts(provider)
    assert prompts and all("Local-model rule:" not in prompt for prompt in prompts)
