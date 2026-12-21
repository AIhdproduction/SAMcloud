# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Anthropic API-key provider: vision + real context window, prompt caching, and the "no cost limit" defaults.

No network: ``samcloud.assistant.providers.anthropic.http_json`` is monkeypatched with a recorder that answers the
model endpoints and ``POST /v1/messages`` directly (same isolation style as ``tests/test_assistant_providers.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from samcloud.assistant import costs
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers import anthropic as anthropic_module
from samcloud.assistant.providers.anthropic import AnthropicProvider
from samcloud.assistant.providers.base import (
    ChatMessage,
    ToolSpec,
    claude_context_length,
)
from samcloud.assistant.settings import AssistantSettings

KEY = "sk-ant-test-DUMMY-0000"
PNG = b"\x89PNG\r\n\x1a\nfake"
TOOLS = [
    ToolSpec(
        "measure",
        "Measure an element",
        {"type": "object", "properties": {"id": {"type": "string"}}},
    ),
    ToolSpec(
        "section",
        "Cut a section",
        {"type": "object", "properties": {"z_m": {"type": "number"}}},
    ),
]
EPHEMERAL = {"type": "ephemeral"}


@pytest.fixture(autouse=True)
def _private_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read or write the real user's AI settings / credentials (redact() reads the store)."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


class FakeHttp:
    """Stand-in for ``http_json``: records every call and answers the Anthropic endpoints without network."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: Any = None,
        timeout: float = 30.0,
        secrets: Any = (),
        not_found_is_model: bool = True,
    ) -> Any:
        self.calls.append({"method": method, "url": url, "body": body})
        if method == "POST" and url.endswith("/v1/messages"):
            return {
                "model": "claude-opus-5-5",
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 3,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 100,
                },
                "content": [{"type": "text", "text": "ok"}],
            }
        if method == "GET" and "/v1/models" in url:
            if "?" in url:  # paginated list
                return {
                    "data": [
                        {"id": "claude-opus-5-5"},
                        {"id": "claude-opus-5-5-20260101"},
                        {"id": "claude-x"},
                    ],
                    "has_more": False,
                }
            return {"id": url.rsplit("/v1/models/", 1)[-1], "type": "model"}
        raise AssertionError(f"unexpected request {method} {url}")

    @property
    def last_body(self) -> dict[str, Any]:
        return self.calls[-1]["body"]


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch) -> FakeHttp:
    fake = FakeHttp()
    monkeypatch.setattr(anthropic_module, "http_json", fake)
    return fake


def _cache_breakpoints(body: dict[str, Any]) -> int:
    return json.dumps(body).count('"cache_control"')


# --------------------------------------------------------------------------------------- vision + context window


def test_models_report_vision_and_real_context_window(fake_http: FakeHttp) -> None:
    provider = AnthropicProvider(KEY, "https://api.anthropic.com")
    models = {info.id: info for info in provider.list_models()}
    assert models["claude-opus-5-5"].supports_images is True
    assert models["claude-opus-5-5"].context_length == 1_000_000
    # a dated id resolves to its family (longest-prefix match)
    assert models["claude-opus-5-5-20260101"].context_length == 1_000_000
    # an unknown id still sees images and falls back to the default window
    assert models["claude-x"].supports_images is True
    assert models["claude-x"].context_length == 200_000

    info = provider.model_info("claude-opus-5-5-20260101")
    assert info.supports_images is True and info.context_length == 1_000_000
    unknown = provider.model_info("claude-x")
    assert unknown.supports_images is True and unknown.context_length == 200_000

    # the shared table (also used by the claude_code adapter)
    assert claude_context_length("claude-sonnet-5-5") == 1_000_000
    assert claude_context_length("claude-haiku-5-5") == 1_000_000
    assert claude_context_length("claude-opus-5-5-20260101") == 1_000_000
    assert claude_context_length("claude-x") == 200_000


# --------------------------------------------------------------------------------------- prompt caching (chat)


def test_chat_body_caches_system_and_last_tool_only(fake_http: FakeHttp) -> None:
    provider = AnthropicProvider(KEY)
    response = provider.chat(
        [ChatMessage("system", "You edit plans."), ChatMessage("user", "hi")],
        TOOLS,
        model="claude-opus-5-5",
        max_tokens=64,
        timeout=5,
    )
    body = fake_http.last_body
    assert isinstance(body["system"], list)
    assert body["system"][-1]["type"] == "text"
    assert body["system"][-1]["text"] == "You edit plans."
    assert body["system"][-1]["cache_control"] == EPHEMERAL
    tools = body["tools"]
    assert len(tools) == 2
    assert "cache_control" not in tools[0]  # only the LAST tool is a breakpoint
    assert tools[-1]["cache_control"] == EPHEMERAL
    assert _cache_breakpoints(body) <= anthropic_module.MAX_CACHE_BREAKPOINTS
    assert "thinking" not in body and "effort" not in body  # no thinking / effort knobs
    # the answer and the cache usage are parsed
    assert response.message.content == "ok" and response.stop_reason == "end_turn"
    assert response.usage.cache_read_tokens == 900
    assert response.usage.cache_write_tokens == 100


def test_chat_without_tools_still_caches_system(fake_http: FakeHttp) -> None:
    provider = AnthropicProvider(KEY)
    response = provider.chat(
        [ChatMessage("system", "rules"), ChatMessage("user", "hi")],
        [],
        model="claude-opus-5-5",
        max_tokens=32,
        timeout=5,
    )
    body = fake_http.last_body
    assert "tools" not in body
    assert body["system"][-1]["cache_control"] == EPHEMERAL
    assert _cache_breakpoints(body) == 1
    assert response.message.content == "ok"


def test_large_static_first_user_message_is_cached(fake_http: FakeHttp) -> None:
    provider = AnthropicProvider(KEY)
    big = "static review context " * 150  # 3300 chars
    assert len(big) >= anthropic_module.STATIC_CONTEXT_MIN_CHARS

    provider.chat(
        [ChatMessage("user", big)],
        [],
        model="claude-opus-5-5",
        max_tokens=32,
        timeout=5,
    )
    first = fake_http.last_body["messages"][0]
    assert first["role"] == "user"
    assert first["content"][-1]["cache_control"] == EPHEMERAL

    # a photo review turn: the image block does not count as static text, the big text block does
    provider.chat(
        [ChatMessage("user", big, images=[PNG])],
        [],
        model="claude-opus-5-5",
        max_tokens=32,
        timeout=5,
    )
    with_photo = fake_http.last_body["messages"][0]["content"]
    assert with_photo[0]["type"] == "image"
    assert with_photo[-1]["cache_control"] == EPHEMERAL

    # a small first user message is NOT a breakpoint
    provider.chat(
        [ChatMessage("user", "hi")],
        [],
        model="claude-opus-5-5",
        max_tokens=32,
        timeout=5,
    )
    small = fake_http.last_body["messages"][0]
    assert all("cache_control" not in block for block in small["content"])

    # everything together stays within the breakpoint budget: system + last tool + static context
    provider.chat(
        [ChatMessage("system", "You edit plans."), ChatMessage("user", big)],
        TOOLS,
        model="claude-opus-5-5",
        max_tokens=64,
        timeout=5,
    )
    combined = fake_http.last_body
    assert combined["system"][-1]["cache_control"] == EPHEMERAL
    assert combined["tools"][-1]["cache_control"] == EPHEMERAL
    assert combined["messages"][0]["content"][-1]["cache_control"] == EPHEMERAL
    assert _cache_breakpoints(combined) == 3
    assert _cache_breakpoints(combined) <= anthropic_module.MAX_CACHE_BREAKPOINTS


# --------------------------------------------------------------------------------------- cost defaults (0 = no limit)


def test_shipped_cost_limits_are_zero() -> None:
    data = yaml.safe_load(ai_settings.DEFAULTS_PATH.read_text(encoding="utf-8"))
    assert data["cost_limit_request_usd"] == 0
    assert data["cost_limit_project_day_usd"] == 0
    settings = AssistantSettings()
    assert settings.cost_limit_request_usd == 0.0
    assert settings.cost_limit_project_day_usd == 0.0


def test_unknown_price_never_blocks_and_is_reported_unknown(tmp_path: Path) -> None:
    assert costs.estimate_request_cost(10_000, 1_000, None) is None
    settings = AssistantSettings(
        provider="openai",
        model="unpriced",
        cost_limit_request_usd=0.01,
        cost_limit_project_day_usd=0.01,
    )
    ledger = costs.CostLedger(tmp_path)
    # a model without a known price is never blocked, even with tight limits ...
    assert costs.check_limits(settings, None, ledger) is None
    # ... while a known price above the request limit still blocks
    assert costs.check_limits(settings, 0.05, ledger) is not None
    assert "unknown" in costs.describe_price(None).lower()

    # the panel's cost summary reports an unknown cost for a turn without a price
    from samcloud.app.components.assistant_panel import usage_text
    from samcloud.assistant.agent import TurnResult

    result = TurnResult(provider="openai", cost_usd=None)
    result.usage.input_tokens = 10
    assert usage_text(result).endswith("cost unknown")
