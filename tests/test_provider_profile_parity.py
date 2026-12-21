# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Review settings and reported reductions must agree across transports at the same window."""
from types import SimpleNamespace

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review, review_profiles
from samcloud.assistant.providers.base import ModelInfo
from samcloud.assistant.settings import PROVIDERS, AssistantSettings
from test_assistant_agent import FakeProvider


@pytest.mark.parametrize("window", [200000, 16384])
def test_review_profiles_match_through_the_review_entry_point(tmp_path, monkeypatch, window):
    provider = FakeProvider([], images=True)
    monkeypatch.setattr(provider, "model_info", lambda model: ModelInfo(model, True, True, context_length=window))
    monkeypatch.setattr(provider, "test_connection", lambda model: SimpleNamespace(ok=True))
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda *args: provider)
    monkeypatch.setattr(review, "setup_hint", lambda *args: None)
    monkeypatch.setattr(review, "_free_vram_gb", lambda: None)
    reference = None
    for name in PROVIDERS:
        settings = AssistantSettings(provider=name, model="fake-model", other_base_url="http://localhost",
                                     review_shape_probes=0, review_visual_flow=False)
        project = make_project(tmp_path / name, with_cloud=False)
        logs = []
        report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings, creds={}, logger=logs.append)
        assert report.context_tokens == window, report.reason
        profile = report.provider_profile
        values = tuple(profile[key] for key in ("images_per_turn", "images_per_call", "image_long_side",
                                                "parallel_tool_calls", "compact", "review_effort", "max_output_tokens"))
        assert values == ((24, 4, 1568, True, False, "high", 32000) if window == 200000 else
                          (3, 1, 768, True, True, "high", window // 5))
        reductions = report.to_dict()["profile_reductions"]
        assert reductions == [line for line in logs if line.startswith("[AI review] reduced for context window")]
        assert bool(reductions) == (window == 16384)
        if reductions:
            assert f"{window} tokens" in reductions[0] and "batch_size=" in reductions[0]
        actual = (values, report.batch_size, reductions)
        if reference is None:
            reference = actual
        assert actual == reference
        assert review.seconds_per_object(settings) == 180


def test_claude_subscription_and_ollama_thinking():
    settings = AssistantSettings()
    opus = review_profiles.profile_for(settings, "claude_code", "claude-opus-5-5")
    assert (opus.review_effort, opus.max_output_tokens, opus.request_timeout_s, opus.caching) == (
        "xhigh", 32000, 600, True)
    profile = review_profiles.profile_for(settings, "ollama", "thinking-model")
    assert review_profiles.review_effort(profile, settings, ModelInfo("m", effort_levels=("off", "on"))) == "on"
