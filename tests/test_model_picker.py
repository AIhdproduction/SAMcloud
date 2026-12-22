# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-project AI model dialog: project file helpers and effort / apply-mode options (no UI, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from samcloud.app.components import model_picker
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers.base import (
    CLAUDE_EFFORT_LEVELS,
    OPENAI_EFFORT_LEVELS,
    OPENROUTER_EFFORT_LEVELS,
    ModelInfo,
)
from samcloud.assistant.providers import claude_code


def _project(tmp_path: Path, document: dict | None = None) -> tuple[Path, Path]:
    project = tmp_path / "proj"
    project.mkdir()
    path = project / model_picker.PROJECT_FILENAME
    path.write_text(
        yaml.safe_dump(
            document or {"project": {"name": "proj"}, "settings": {"workflow": {}}}
        ),
        encoding="utf-8",
    )
    return project, path


def test_save_project_ai_creates_the_entry_and_keeps_every_other_key(
    tmp_path: Path,
) -> None:
    document = {
        "project": {"name": "proj", "client": "ACME"},
        "settings": {
            "classification": {"class_set": "indoor"},
            "workflow": {"other_stage": "done"},
        },
    }
    project, path = _project(tmp_path, document)

    result = model_picker.save_project_ai(
        project,
        provider="openai",
        model="gpt-5.5",
        effort=" High ",
        chat_photos=False,
        apply_mode="auto",
    )

    assert result == path
    stored = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert stored["settings"]["workflow"]["ai_review"] == {
        "provider": "openai",
        "model": "gpt-5.5",
        "effort": "high",
        "chat_photos": False,
        "apply_mode": "auto",
    }
    assert stored["project"]["client"] == "ACME"
    assert stored["project"]["updated_at"]
    assert stored["settings"]["classification"] == {"class_set": "indoor"}
    assert stored["settings"]["workflow"]["other_stage"] == "done"
    text = path.read_text(encoding="utf-8")
    assert "api_key" not in text and "sk-" not in text and "token" not in text


def test_save_project_ai_merges_and_keeps_enabled(tmp_path: Path) -> None:
    document = {
        "project": {"name": "proj"},
        "settings": {
            "workflow": {
                "ai_review": {
                    "enabled": True,
                    "custom": "keep-me",
                    "provider": "ollama",
                }
            }
        },
    }
    project, path = _project(tmp_path, document)

    model_picker.save_project_ai(
        project,
        provider="anthropic",
        model="claude-opus-5-5",
        effort="max",
        chat_photos=True,
        apply_mode="no",
    )

    entry = yaml.safe_load(path.read_text(encoding="utf-8"))["settings"]["workflow"][
        "ai_review"
    ]
    assert entry["enabled"] is True
    assert entry["custom"] == "keep-me"
    assert entry["provider"] == "anthropic"
    assert entry["model"] == "claude-opus-5-5"
    assert entry["effort"] == "max"
    assert entry["chat_photos"] is True
    assert entry["apply_mode"] == "no"


def test_save_project_ai_keeps_a_legacy_boolean_enabled(tmp_path: Path) -> None:
    document = {
        "project": {"name": "proj"},
        "settings": {"workflow": {"ai_review": False}},
    }
    project, path = _project(tmp_path, document)

    model_picker.save_project_ai(
        project,
        provider="ollama",
        model="qwen3.5:27b",
        effort="",
        chat_photos=True,
        apply_mode="",
    )

    entry = yaml.safe_load(path.read_text(encoding="utf-8"))["settings"]["workflow"][
        "ai_review"
    ]
    assert entry["enabled"] is False
    assert entry["provider"] == "ollama"
    assert entry["apply_mode"] == ""


def test_save_project_ai_rejects_unknown_values(tmp_path: Path) -> None:
    project, _ = _project(tmp_path)
    with pytest.raises(ValueError):
        model_picker.save_project_ai(
            project,
            provider="unknown",
            model="x",
            effort="",
            chat_photos=True,
            apply_mode="no",
        )
    with pytest.raises(ValueError):
        model_picker.save_project_ai(
            project,
            provider="ollama",
            model="x",
            effort="",
            chat_photos=True,
            apply_mode="sometimes",
        )


def test_project_ai_reads_the_entry_and_never_raises(tmp_path: Path) -> None:
    project, path = _project(
        tmp_path,
        {"settings": {"workflow": {"ai_review": {"provider": "ollama", "model": "m"}}}},
    )
    assert model_picker.project_ai(project) == {"provider": "ollama", "model": "m"}

    path.write_text(
        yaml.safe_dump({"settings": {"workflow": {"ai_review": True}}}),
        encoding="utf-8",
    )
    assert model_picker.project_ai(project) == {}

    path.write_text("not: [valid", encoding="utf-8")
    assert model_picker.project_ai(project) == {}

    assert model_picker.project_ai(tmp_path / "missing") == {}
    assert model_picker.project_ai(None) == {}


def test_effort_options_uses_the_model_info_when_given() -> None:
    info = ModelInfo(id="whatever", effort_levels=("low", "high"))
    assert set(model_picker.effort_options("ollama", "whatever", info)) == {
        "low",
        "high",
    }
    assert model_picker.effort_options("anthropic", "claude-opus-5-5", info) == {
        "low": "Low",
        "high": "High",
    }


def test_effort_options_per_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(model_picker.effort_options("anthropic", "claude-opus-5-5")) == set(
        CLAUDE_EFFORT_LEVELS
    )

    monkeypatch.setattr(claude_code, "sdk_effort_levels", lambda: CLAUDE_EFFORT_LEVELS)
    assert set(model_picker.effort_options("claude_code", "claude-opus-5-5")) == set(
        CLAUDE_EFFORT_LEVELS
    )

    assert set(model_picker.effort_options("openai", "gpt-5.5")) == set(
        OPENAI_EFFORT_LEVELS
    )
    assert model_picker.effort_options("openai", "gpt-4o") == {}

    assert set(
        model_picker.effort_options("openrouter", "anthropic/claude-opus-5-5")
    ) == set(OPENROUTER_EFFORT_LEVELS)
    assert model_picker.effort_options("openrouter", "meta-llama/llama-3") == {}

    assert model_picker.effort_options("ollama", "qwen3.5:27b") == {}


def test_effort_options_labels_are_translated_with_a_fallback() -> None:
    options = model_picker.effort_options("anthropic", "")
    assert options["low"] == "Low"
    assert options["max"] == "Max"


def test_apply_mode_options_are_translated() -> None:
    assert model_picker.apply_mode_options() == {
        "yes": "Yes",
        "no": "No",
        "auto": "Auto",
    }


def test_newest_tool_vision_model_prefers_newest_usable_by_created() -> None:
    models = [
        ModelInfo("gpt-5-old", supports_tools=True, supports_images=True, created=10),
        ModelInfo("gpt-5-new", supports_tools=True, supports_images=True, created=20),
        ModelInfo(
            "gpt-5-blind", supports_tools=True, supports_images=False, created=30
        ),
        ModelInfo(
            "gpt-5-notools", supports_tools=False, supports_images=True, created=40
        ),
    ]
    assert ai_settings.newest_tool_vision_model(models, "openai") == "gpt-5-new"
    # Without timestamps the provider's preferred order decides.
    assert (
        ai_settings.newest_tool_vision_model(
            [
                ModelInfo("gpt-4o", supports_images=True),
                ModelInfo("gpt-5", supports_images=True),
            ],
            "openai",
        )
        == "gpt-5"
    )
    assert (
        ai_settings.newest_tool_vision_model(
            [ModelInfo("blind", supports_images=False)], "openai"
        )
        is None
    )


def test_provider_default_model_never_invents_ids() -> None:
    configured = ai_settings.AssistantSettings(
        default_models={"openai": "gpt-config", "openrouter": ""}
    )
    assert ai_settings.provider_default_model("openai", configured) == "gpt-config"
    assert ai_settings.provider_default_model("openrouter", configured) == ""
    assert (
        ai_settings.provider_default_model("anthropic", configured)
        == ai_settings.AUTO_OPUS
    )
    assert (
        ai_settings.provider_default_model("ollama", configured)
        == ai_settings.OLLAMA_DEFAULT_MODEL
    )
    # Empty config -> empty field (the UI shows a hint instead of inventing an id).
    assert (
        ai_settings.provider_default_model("openai", ai_settings.AssistantSettings())
        == ""
    )


@pytest.mark.parametrize("provider", ai_settings.CLAUDE_PROVIDERS)
def test_benchmarks_use_fixed_opus(tmp_path, provider) -> None:
    from samcloud.bench.measure import build_auto_dxf_command, build_drone_cad_command

    for builder in (build_auto_dxf_command, build_drone_cad_command):
        for model in ("", ai_settings.AUTO_OPUS, "claude-haiku-5-5"):
            command = builder(tmp_path, "ai", project_override={"provider": provider, "model": model})
            expected = model if model == "claude-haiku-5-5" else ai_settings.CLAUDE_MODELS[0][0]
            assert command[command.index("--ai-model") + 1] == expected
