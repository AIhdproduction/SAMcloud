# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Model lists of the settings card (best first, recommended marked) and the new defaults / back-compat of the settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers.base import ModelInfo


@pytest.fixture(autouse=True)
def _private_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _ollama_models() -> list[ModelInfo]:
    gb = 1024 ** 3
    return [
        ModelInfo("qwen2.5:14b-instruct", True, False, context_length=32768, size_bytes=9 * gb),
        ModelInfo("gemma4:e4b", True, True, context_length=131072, size_bytes=10 * gb),
        ModelInfo("kimi-k2.5:cloud", True, True, context_length=262144, remote=True),
        ModelInfo("ministral-3:14b", True, True, context_length=262144, size_bytes=9 * gb),
        ModelInfo("gemma4:26b", True, True, context_length=262144, size_bytes=18 * gb),
        ModelInfo("qwen3.5:27b", True, True, context_length=262144, size_bytes=17 * gb),
        ModelInfo("llava:13b", True, True, context_length=32768, size_bytes=8 * gb),
        ModelInfo("textonly:27b", True, False, context_length=262144, size_bytes=15 * gb),
        ModelInfo("smtek/Qwen3.8-27B:Q3_K_XL", True, True, context_length=262144, size_bytes=14 * gb),
    ]


@pytest.mark.parametrize("provider", ["claude_code", "anthropic"])
def test_claude_models_best_first_with_recommended_label(provider: str) -> None:
    rows = ai_settings.model_choices(provider, lang="de")
    assert [row["id"] for row in rows] == [ai_settings.AUTO_OPUS, "claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-haiku-5-5"]
    assert rows[0]["recommended"] and rows[0]["label"] == "Automatisch – neustes Opus (claude-opus-5-6)"
    assert not any(row["recommended"] for row in rows[1:])
    english = ai_settings.model_choices(provider, lang="en")
    assert english[0]["label"] == "Automatic – newest Opus (claude-opus-5-6)"


def test_ollama_ranking_vision_models_first_non_vision_marked_remote_last() -> None:
    rows = ai_settings.model_choices("ollama", models=_ollama_models(), lang="de")
    ids = [row["id"] for row in rows]
    assert ids[:5] == ["smtek/Qwen3.8-27B:Q3_K_XL", "qwen3.5:27b", "gemma4:26b", "ministral-3:14b", "gemma4:e4b"]
    assert "batiai/qwen3.8-27b:iq4" not in ai_settings.OLLAMA_PREFERRED  # no longer installed, not listed
    assert ids.index("llava:13b") < ids.index("qwen2.5:14b-instruct") < ids.index("kimi-k2.5:cloud")
    assert rows[0]["recommended"] and rows[0]["label"].endswith("· Bilder: ja (empfohlen)") and rows[0]["vision"]
    plain = next(row for row in rows if row["id"] == "qwen2.5:14b-instruct")
    assert plain["label"].endswith(" · Bilder: nein (ohne Bildverständnis)") and not plain["vision"] and not plain["recommended"]
    blind = next(row for row in rows if row["id"] == "textonly:27b")
    assert "ohne Bildverständnis" in blind["label"] and not blind["vision"] and not blind["recommended"]
    cloud = next(row for row in rows if row["id"] == "kimi-k2.5:cloud")
    assert cloud["remote"] and not cloud["recommended"]
    english = ai_settings.model_choices("ollama", models=_ollama_models()[:1], lang="en")
    assert english[0]["label"].endswith(" · images: no (no image understanding) (recommended)")


def test_ollama_model_without_vision_is_not_recommended_while_a_vision_model_is_installed() -> None:
    models = [info for info in _ollama_models() if info.id in ("textonly:27b", "gemma4:26b")]
    rows = ai_settings.model_choices("ollama", models=models, lang="de")
    assert rows[0]["id"] == "gemma4:26b" and rows[0]["recommended"]
    alone = ai_settings.model_choices("ollama", models=[info for info in models if info.id.startswith("textonly")], lang="de")
    assert alone[0]["id"] == "textonly:27b" and alone[0]["recommended"]  # the only installed model


def test_ollama_without_the_preferred_models_recommends_a_local_vision_model() -> None:
    models = [info for info in _ollama_models() if info.id not in ai_settings.OLLAMA_PREFERRED]
    rows = ai_settings.model_choices("ollama", models=models, lang="en")
    assert rows[0]["id"] == "llava:13b" and rows[0]["recommended"]


def test_openai_list_sorted_with_recommended_on_top_and_current_model_kept() -> None:
    models = [ModelInfo("gpt-4o", supports_images=True), ModelInfo("o9-mini", supports_images=False),
              ModelInfo("gpt-5", supports_images=True)]
    settings = ai_settings.AssistantSettings(provider="openai", model="my-finetune")
    rows = ai_settings.model_choices("openai", settings, models=models, lang="en")
    assert [row["id"] for row in rows] == ["gpt-5", "gpt-4o", "o9-mini", "my-finetune"]
    assert rows[0]["recommended"] and rows[0]["label"] == "gpt-5 (recommended)" and rows[0]["vision"]
    assert rows[2]["label"] == "o9-mini · images: no (no image understanding)" and rows[2]["vision"] is False


def test_every_provider_reports_vision() -> None:
    assert all(row["vision"] for row in ai_settings.model_choices("claude_code", lang="en"))
    openrouter = [ModelInfo("anthropic/claude-sonnet-5.6", supports_images=True), ModelInfo("text/only", supports_images=False)]
    rows = ai_settings.model_choices("openrouter", models=openrouter, lang="de")
    assert rows[0]["id"] == "anthropic/claude-sonnet-5.6" and rows[0]["vision"] and rows[0]["recommended"]
    assert rows[1]["label"] == "text/only · Bilder: nein (ohne Bildverständnis)" and not rows[1]["vision"]


def test_openai_vision_heuristic() -> None:
    from samcloud.assistant.providers.openai_compat import openai_vision

    assert openai_vision("gpt-5") and openai_vision("gpt-4o-mini") and openai_vision("gpt-4.1-nano")
    assert not openai_vision("gpt-3.5-turbo") and not openai_vision("o3-mini") and not openai_vision("gpt-4o-audio-preview")


def test_model_choices_never_raise_without_server(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args, **_kwargs):
        raise RuntimeError("down")

    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", broken)
    settings = ai_settings.AssistantSettings(provider="ollama", model="qwen3.5:27b")
    rows = ai_settings.model_choices("ollama", settings, {"ollama_url": "http://127.0.0.1:9"})
    assert [(row["id"], row["label"], row["recommended"]) for row in rows] == [("qwen3.5:27b", "qwen3.5:27b", False)]


def test_effective_model_defaults() -> None:
    assert ai_settings.effective_model(ai_settings.AssistantSettings(provider="claude_code", model="")) == "claude-opus-5-6"
    assert ai_settings.effective_model(ai_settings.AssistantSettings(provider="anthropic", model="")) == "claude-opus-5-6"
    assert ai_settings.effective_model(ai_settings.AssistantSettings(provider="ollama", model="")) == "smtek/Qwen3.8-27B:Q3_K_XL"
    assert ai_settings.effective_model(ai_settings.AssistantSettings(provider="openai", model="")) == ""
    assert ai_settings.effective_model(ai_settings.AssistantSettings(provider="ollama", model="x:1")) == "x:1"


def test_defaults_and_provider_names() -> None:
    settings = ai_settings.load_settings()  # config/ai_assistant.yaml, no user file
    assert settings.enabled is True and settings.auto_review is True
    assert settings.provider == "claude_code" and settings.model == "auto-opus"
    assert settings.review_timeout_s == 0 and settings.review_stall_s == 600  # limit computed from the objects + stall guard
    assert settings.review_seconds_per_object == 0 and settings.review_final_turn_s == 1800
    assert settings.review_batch_size == 6 and settings.review_token_budget == 0
    assert settings.review_photos is True and settings.ollama_num_ctx_max == 98304
    assert {"claude-opus-5-6", "claude-opus-5-5"} <= set(settings.prices_usd_per_mtok)
    assert ai_settings.PROVIDERS[:3] == ("claude_code", "ollama", "anthropic")
    assert ai_settings.provider_label("claude_code") == "Claude (Abo)"
    assert ai_settings.provider_label("anthropic") == "Claude (API-Key)"
    for name in ("auto_review", "review_timeout_s", "review_batch_size", "review_token_budget", "review_photos",
                 "review_seconds_per_object", "review_final_turn_s", "review_stall_s", "review_ollama_think"):
        assert name in ai_settings.USER_FIELDS


def test_old_user_file_keeps_working(tmp_path: Path) -> None:
    from samcloud.core import secretfile

    secretfile.write_private_yaml(ai_settings.user_settings_path(), {
        "enabled": True, "provider": "ollama", "model": "qwen2.5:14b-instruct", "text_only": True,
        "cost_limit_request_usd": 0.5, "cost_limit_project_day_usd": 5.0, "privacy_ack_cloud": False})
    settings = ai_settings.load_settings()
    assert settings.model == "qwen2.5:14b-instruct"  # the user's choice is never overwritten
    assert settings.auto_review is True and settings.review_batch_size == 6
    settings.auto_review = False
    ai_settings.save_settings(settings)
    assert ai_settings.load_settings().auto_review is False
    assert ai_settings.load_settings().model == "qwen2.5:14b-instruct"


def test_review_switch_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ai_settings.REVIEW_ENV, "0")
    assert ai_settings.review_enabled_by_env() is False
    monkeypatch.setenv(ai_settings.REVIEW_ENV, "1")
    assert ai_settings.review_enabled_by_env() is True


def test_live_opus_uses_release_date_across_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.providers.anthropic import AnthropicProvider

    settings = ai_settings.AssistantSettings(provider="anthropic", model=ai_settings.AUTO_OPUS)
    pages = [
        {"data": [{"id": "claude-opus-9", "created_at": "2026-12-01T00:00:00Z"},
                  {"id": "claude-haiku-8", "created_at": "2027-02-01T00:00:00Z"}], "has_more": True},
        {"data": [{"id": "claude-opus-6", "created_at": "2026-12-01T01:30:00+01:00"},
                  {"id": "claude-opus-10", "created_at": "invalid"}]},
    ]
    calls = []

    def request(self, method, path, **kwargs):
        calls.append((method, path))
        return pages.pop(0)

    monkeypatch.setattr(AnthropicProvider, "_request", request)
    assert ai_settings.effective_model(settings, {"anthropic_api_key": "dummy"}, network=True) == "claude-opus-6"
    assert len(calls) == 2 and "after_id=claude-haiku-8" in calls[1][1]
    rows = ai_settings.model_choices("anthropic", settings, lang="en")
    assert rows[0]["label"] == "Automatic – newest Opus (claude-opus-6)"
    assert "claude-opus-6" in [row["id"] for row in rows[1:]]


@pytest.mark.parametrize("provider", ai_settings.CLAUDE_PROVIDERS)
def test_stored_fixed_claude_model_skips_discovery(provider, monkeypatch) -> None:
    from samcloud.app.pages.projects import creation_ai_defaults

    monkeypatch.setattr(ai_settings, "_fetch_models", lambda *_: pytest.fail("unexpected discovery"))
    settings = ai_settings.AssistantSettings(provider=provider, model="claude-sonnet-5-5")
    ai_settings.save_settings(settings)
    loaded = ai_settings.load_settings()
    assert ai_settings.effective_model(loaded, {}, network=True) == settings.model
    assert creation_ai_defaults()["model"] == settings.model
    settings.model = ""
    ai_settings.save_settings(settings)
    assert creation_ai_defaults()["model"] == ai_settings.AUTO_OPUS


def test_offline_opus_falls_back_per_provider(monkeypatch) -> None:
    def offline(*args):
        raise OSError("offline")

    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", offline)
    settings = ai_settings.AssistantSettings(provider="anthropic")
    assert ai_settings.effective_model(settings, {}, network=True) == "claude-opus-5-6"
    ai_settings.newest_opus("anthropic", [ModelInfo("claude-opus-6", created=123)])
    assert ai_settings.effective_model(settings, {}, network=True) == "claude-opus-6"
    assert ai_settings.newest_opus("anthropic", [ModelInfo("claude-opus-7")]) == "claude-opus-6"
    settings.provider = "claude_code"
    assert ai_settings.effective_model(settings, {}, network=True) == "claude-opus-5-6"


@pytest.mark.parametrize("provider", ai_settings.CLAUDE_PROVIDERS)
def test_unknown_opus_inherits_context_and_effort_but_no_price(provider) -> None:
    from samcloud.assistant import costs, review_profiles
    from samcloud.assistant.providers.base import CLAUDE_EFFORT_LEVELS, claude_context_length

    settings = ai_settings.load_settings()
    settings.provider, settings.model = provider, "claude-opus-6-1"
    info = ModelInfo(settings.model, effort_levels=CLAUDE_EFFORT_LEVELS)
    assert claude_context_length(info.id) == 1_000_000
    assert review_profiles.review_effort(review_profiles.profile_for(settings), settings, info) == "xhigh"
    assert costs.describe_price(costs.price_for(info, settings)) == "Price unknown"
    assert costs.price_for("claude-opus-5-50", settings) is None
    assert costs.price_for("claude-opus-5-5-20260101", settings) == costs.price_for("claude-opus-5-5", settings)


@pytest.mark.parametrize("provider", ai_settings.CLAUDE_PROVIDERS)
def test_automatic_moves_on_from_a_remembered_older_opus_but_a_chosen_one_stays(provider) -> None:
    from samcloud.core import secretfile

    remembered = secretfile.config_dir() / f"latest_opus_{provider}.txt"
    remembered.parent.mkdir(parents=True, exist_ok=True)
    remembered.write_text("claude-opus-5-5", encoding="ascii")
    for stored in ("", ai_settings.AUTO_OPUS):
        ai_settings.save_settings(ai_settings.AssistantSettings(provider=provider, model=stored))
        assert ai_settings.effective_model(ai_settings.load_settings()) == "claude-opus-5-6"
    ai_settings.save_settings(ai_settings.AssistantSettings(provider=provider, model="claude-opus-5-5"))
    loaded = ai_settings.load_settings()
    assert ai_settings.effective_model(loaded) == "claude-opus-5-5"
    assert "claude-opus-5-5" in [row["id"] for row in ai_settings.model_choices(provider, loaded, lang="en")]


def test_an_api_account_without_the_shipped_opus_uses_its_own_newest() -> None:
    assert ai_settings.newest_opus("anthropic", [ModelInfo("claude-opus-5-5", created=123)]) == "claude-opus-5-5"


@pytest.mark.parametrize("model", [model_id for model_id, _label in ai_settings.CLAUDE_MODELS])
def test_every_fixed_claude_model_has_context_and_price(model) -> None:
    from samcloud.assistant import costs
    from samcloud.assistant.providers.base import CLAUDE_CONTEXT_TOKENS

    settings = ai_settings.load_settings()
    settings.provider = "anthropic"
    assert CLAUDE_CONTEXT_TOKENS[model] == 1_000_000
    assert costs.price_for(model, settings) is not None
