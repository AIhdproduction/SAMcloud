# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Measured prompt sizes drive the next request and the fresh-context retry."""

from types import SimpleNamespace

import pytest

from assistant_synthetic import make_project
from samcloud.assistant import agent
from samcloud.assistant.providers.base import ChatMessage, ToolSpec, Usage, map_http_error
from test_assistant_agent import FakeProvider, say, turn


class MeasuringProvider(FakeProvider):
    def __init__(self, *, overflow=False, agentic=False):
        super().__init__([say("Done.")])
        self.overflow = overflow
        self.agentic = agentic
        self.sizes = []

    def context_window_for(self, info):
        return 131072

    def measure(self, messages, tools):
        chars = agent._prompt_chars(messages, tools)
        self.sizes.append(chars)
        if self.overflow and len(self.sizes) == 1:
            raise map_http_error(400, "prompt is too long: 131706 tokens", {})
        cached = max(0, int(chars / 2.5) - 7)
        written = min(cached, 1000)
        return Usage(input_tokens=7, cache_read_tokens=cached - written, cache_write_tokens=written)

    def chat(self, messages, tools, **kwargs):
        usage = self.measure(messages, tools)
        response = super().chat(messages, tools, **kwargs)
        response.usage = usage
        return response

    def run_agent(self, system, prompt, tools, handler, **kwargs):
        usage = self.measure([ChatMessage("system", system), ChatMessage("user", prompt)], tools)
        return SimpleNamespace(text="Done.", usage=usage, num_turns=1)


@pytest.mark.parametrize("agentic", [False, True])
def test_cached_prompt_calibrates_from_the_full_input(tmp_path, monkeypatch, agentic):
    provider = MeasuringProvider(agentic=agentic)
    budget = agent.context_budget(131072, 4096)
    monkeypatch.setattr(agent, "context_budget", lambda window, max_tokens: budget)
    result = turn(make_project(tmp_path), provider)
    assert result.ok, result.error
    assert result.usage.input_tokens == 7
    assert result.usage.cache_read_tokens > 1000
    assert budget.chars_per_token == pytest.approx(provider.sizes[0] / result.usage.total_input_tokens)
    assert 2.49 < budget.chars_per_token < 2.51


@pytest.mark.parametrize("agentic", [False, True])
def test_reported_prompt_size_compacts_the_retry(tmp_path, monkeypatch, agentic):
    provider = MeasuringProvider(overflow=True, agentic=agentic)
    budget = agent.context_budget(131072, 4096)
    monkeypatch.setattr(agent, "context_budget", lambda window, max_tokens: budget)
    spec = ToolSpec("measure", "Measurement details. " * 14000, {})
    monkeypatch.setattr(agent, "turn_tools", lambda *args, **kwargs: ([spec], {}))
    result = turn(make_project(tmp_path), provider)
    assert result.ok and result.retried_fresh, result.error
    before, after = provider.sizes
    measured_ratio = before / 131706
    assert 2.0 < measured_ratio < 2.5
    assert budget.chars_per_token == pytest.approx(measured_ratio)
    assert after < before
    assert after / measured_ratio < budget.prompt_tokens


def test_excessive_token_counts_preserve_the_ratio_floor():
    budget = agent.context_budget(131072, 4096)
    budget.calibrate(100, 1000000)
    assert budget.chars_per_token == 2.0
