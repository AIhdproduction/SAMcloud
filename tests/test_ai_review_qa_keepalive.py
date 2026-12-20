# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""SAMcloud's own QA after an answer is progress, not a hung model.

Drone sites take minutes for the outdoor CAD QA (IFC + DXF build and checks).  It runs in the agentic followup of the
Claude subscription (and in ``domain.run_qa`` for every provider); the stall guard must not cancel the turn while it runs,
and the provider's session timeout must not count it.  A QA that runs longer than the keep-alive cap still ends with a
stall in phase ``qa``.  The CLI stderr is kept (redacted) for the failure log."""

from __future__ import annotations

import asyncio
import time
import types
from typing import Any

import pytest

from samcloud.assistant import review
from samcloud.assistant.providers import claude_code

TOKEN = "sk-ant-oat01-FAKE-TOKEN-0123456789"


@pytest.fixture(autouse=True)
def _fast_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review, "KEEPALIVE_TICK_S", 0.05)
    monkeypatch.setattr(review, "POLL_S", 0.02)
    monkeypatch.setattr(review, "CANCEL_WAIT_S", 0.2)


def _heartbeat() -> dict[str, Any]:
    return {"t": time.monotonic(), "phase": "model", "tool": "", "args_summary": ""}


def test_keep_alive_holds_the_stall_guard_off_while_the_qa_runs() -> None:
    heartbeat = _heartbeat()
    wrapper = review._DeadlineProvider(object(), float("inf"), heartbeat)

    def turn() -> str:
        with wrapper.keep_alive("qa"):
            assert heartbeat["phase"] == "qa"
            time.sleep(0.8)  # far longer than the stall guard
        return "done"

    finished, value = review._run_watched(turn, heartbeat, 0.3, cancel=wrapper.cancel)
    assert finished and value == "done"
    assert heartbeat["phase"] == "model" and not heartbeat.get("stall_detected")


def test_a_qa_longer_than_the_keepalive_cap_stalls_in_phase_qa() -> None:
    heartbeat = _heartbeat()
    wrapper = review._DeadlineProvider(object(), float("inf"), heartbeat, qa_keepalive_s=0.15)

    def turn() -> None:
        with wrapper.keep_alive("qa"):
            time.sleep(2.0)

    finished, _value = review._run_watched(turn, heartbeat, 0.3, cancel=wrapper.cancel)
    assert not finished
    assert heartbeat["stall_detected"] and heartbeat["phase"] == "qa"
    assert wrapper.abandoned


def test_agentic_followup_runs_inside_the_keep_alive() -> None:
    heartbeat = _heartbeat()
    phases: list[str] = []

    class Inner:
        def run_agent(self, system: Any, prompt: Any, tools: Any, handler: Any, *, timeout: float,
                      followup: Any = None, **kwargs: Any) -> str:
            assert followup("answer") == "correct this"  # the QA asks for one correction
            return "ok"

    def slow_qa(_text: str) -> str:
        phases.append(heartbeat["phase"])
        time.sleep(0.8)
        return "correct this"

    wrapper = review._DeadlineProvider(Inner(), float("inf"), heartbeat)
    finished, value = review._run_watched(
        lambda: wrapper.run_agent("s", "p", [], None, timeout=60, followup=slow_qa), heartbeat, 0.3,
        cancel=wrapper.cancel)
    assert finished and value == "ok" and phases == ["qa"]


def test_abandoned_turn_runs_no_followup() -> None:
    wrapper = review._DeadlineProvider(object(), float("inf"), _heartbeat())
    wrapper.abandoned = True
    calls: list[str] = []

    class Inner:
        def run_agent(self, *args: Any, followup: Any = None, **kwargs: Any) -> Any:
            return followup("answer")

    wrapper._inner = Inner()
    with pytest.raises(Exception):  # an abandoned wrapper refuses new requests
        wrapper.run_agent("s", "p", [], None, timeout=60, followup=lambda text: calls.append(text))
    assert calls == []


def test_domain_qa_is_kept_alive_and_everything_else_passes_through() -> None:
    heartbeat = _heartbeat()
    wrapper = review._DeadlineProvider(object(), float("inf"), heartbeat)
    seen: list[str] = []

    class Domain:
        kind = "outdoor"

        def run_qa(self, proposal: Any, baseline: Any, *, work_dir: Any) -> str:
            seen.append(heartbeat["phase"])
            time.sleep(0.8)
            return f"qa {proposal} {baseline} {work_dir}"

        def element_list(self) -> list[str]:
            return ["a"]

    inner = Domain()
    domain = review._keepalive_domain(inner, wrapper)
    assert domain.kind == "outdoor" and domain.element_list() == ["a"]
    domain.extra = 5  # attribute writes reach the wrapped domain
    assert inner.extra == 5
    finished, value = review._run_watched(lambda: domain.run_qa("p", "b", work_dir="w"), heartbeat, 0.3,
                                          cancel=wrapper.cancel)
    assert finished and value == "qa p b w" and seen == ["qa"]
    assert review._keepalive_domain(None, wrapper) is None
    plain = types.SimpleNamespace(kind="indoor")  # no own run_qa: unchanged
    assert review._keepalive_domain(plain, wrapper) is plain


# ------------------------------------------------------------------------------------- Claude subscription provider


class ResultMessage:
    def __init__(self, text: str) -> None:
        self.result, self.usage, self.total_cost_usd = text, {"input_tokens": 1, "output_tokens": 1}, None
        self.is_error, self.subtype, self.api_error_status = False, "success", None
        self.num_turns, self.session_id, self.errors = 1, "sess-1", None


def _sdk(model_delay: float, record: dict[str, Any]) -> types.SimpleNamespace:
    class ClaudeAgentOptions:
        def __init__(self, **kwargs: Any) -> None:
            record["options"] = kwargs

    class SdkMcpTool:
        def __init__(self, name: str, description: str, input_schema: dict, handler: Any) -> None:
            self.name, self.handler = name, handler

    class Client:
        def __init__(self, options: Any) -> None:
            self.text = ""

        async def __aenter__(self) -> "Client":
            return self

        async def __aexit__(self, *exc: Any) -> None:
            return None

        async def query(self, prompt: str) -> None:
            record.setdefault("prompts", []).append(prompt)
            await asyncio.sleep(model_delay)
            self.text = f"answer {len(record['prompts'])}"

        async def receive_response(self):
            yield ResultMessage(self.text)

    return types.SimpleNamespace(ClaudeAgentOptions=ClaudeAgentOptions, SdkMcpTool=SdkMcpTool,
                                 create_sdk_mcp_server=lambda name, tools: {"name": name}, ClaudeSDKClient=Client)


def _provider(monkeypatch: pytest.MonkeyPatch, model_delay: float) -> tuple[Any, dict[str, Any]]:
    record: dict[str, Any] = {}
    sdk = _sdk(model_delay, record)
    monkeypatch.setattr(claude_code.ClaudeCodeProvider, "_sdk", staticmethod(lambda: sdk))
    monkeypatch.setattr(claude_code, "THREAD_GRACE_S", 0.5)
    return claude_code.ClaudeCodeProvider(oauth_token=TOKEN), record


def test_followup_time_does_not_count_as_session_time(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, record = _provider(monkeypatch, model_delay=0.05)
    rounds: list[str] = []

    def slow_qa(text: str) -> str | None:
        rounds.append(text)
        time.sleep(1.5)  # longer than the whole session timeout + grace
        return "fix the finding" if len(rounds) == 1 else None

    run = provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=1.0, followup=slow_qa)
    assert run.text == "answer 2" and rounds == ["answer 1", "answer 2"]
    assert record["prompts"] == ["q", "fix the finding"]


def test_model_time_over_the_session_timeout_still_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.providers.base import ProviderTimeout

    provider, _record = _provider(monkeypatch, model_delay=3.0)
    started = time.monotonic()
    with pytest.raises(ProviderTimeout):
        provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=1.0)
    assert time.monotonic() - started < 2.9


def test_wait_excluding_pauses_stops_the_clock_only_during_the_followup() -> None:
    async def main() -> None:
        clock = claude_code._new_clock()

        async def work() -> str:
            await asyncio.sleep(0.1)
            clock["since"] = time.monotonic()
            await asyncio.sleep(0.6)  # "followup"
            clock["paused"] = claude_code._paused_s(clock)
            clock["since"] = None
            await asyncio.sleep(0.1)
            return "ok"

        assert await claude_code._wait_excluding_pauses(work(), 0.5, clock) == "ok"
        with pytest.raises(asyncio.TimeoutError):
            await claude_code._wait_excluding_pauses(asyncio.sleep(2.0), 0.2, claude_code._new_clock())

    asyncio.run(main())


def test_cli_stderr_is_kept_redacted_and_error_lines_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    provider = claude_code.ClaudeCodeProvider(oauth_token=TOKEN)
    with caplog.at_level("INFO", logger=claude_code.LOGGER.name):
        provider._on_stderr(f"API Error: 413 request too large token={TOKEN}\n")
        provider._on_stderr("debug: connected\n")
        provider._on_stderr("")
    tail = provider.stderr_tail()
    assert len(tail) == 2 and TOKEN not in "".join(tail)
    assert any("413" in record.getMessage() for record in caplog.records)
    assert TOKEN not in caplog.text


def test_options_route_stderr_through_the_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, record = _provider(monkeypatch, model_delay=0.0)
    provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=5.0)
    assert record["options"]["stderr"] == provider._on_stderr
