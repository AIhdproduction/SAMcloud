# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-project AI model dialog: project file helpers and effort / apply-mode options (no UI, no network)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import pytest
import yaml
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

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


def test_effective_apply_mode_follows_provider_tier_when_unset() -> None:
    claude = ai_settings.AssistantSettings(
        provider="claude_code", apply_mode="", full_control=None
    )
    ollama = ai_settings.AssistantSettings(
        provider="ollama", apply_mode="", full_control=None
    )
    assert model_picker.effective_apply_mode(claude) == "yes"
    assert model_picker.effective_apply_mode(ollama) == "no"
    assert (
        model_picker.effective_apply_mode(
            ai_settings.AssistantSettings(
                provider="claude_code", apply_mode="", full_control=False
            )
        )
        == "no"
    )
    assert (
        model_picker.effective_apply_mode(
            ai_settings.AssistantSettings(
                provider="ollama", apply_mode="", full_control=True
            )
        )
        == "yes"
    )


def test_effective_apply_mode_keeps_stored_mode() -> None:
    assert (
        model_picker.effective_apply_mode(
            ai_settings.AssistantSettings(provider="claude_code", apply_mode="no")
        )
        == "no"
    )
    assert (
        model_picker.effective_apply_mode(
            ai_settings.AssistantSettings(provider="ollama", apply_mode="yes")
        )
        == "yes"
    )
    assert (
        model_picker.effective_apply_mode(
            ai_settings.AssistantSettings(provider="claude_code", apply_mode="no"),
            project_apply_mode="auto",
        )
        == "auto"
    )
    assert (
        model_picker.effective_apply_mode(
            ai_settings.AssistantSettings(provider="claude_code", apply_mode="auto"),
            project_apply_mode="",
        )
        == "auto"
    )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@asynccontextmanager
async def _picker_user(project: Path | None) -> AsyncIterator[User]:
    def route() -> None:
        ui.button(
            "open", on_click=lambda: model_picker.open_model_picker(project)
        ).mark("open-picker")

    route.__module__ = "tests.model_picker_route"
    async with user_simulation(root=lambda: None) as user:
        ui.page("/picker")(route)
        await user.open("/picker")
        user.find(marker="open-picker").click()
        await user.should_see(marker="model-picker-dialog")
        yield user
        await asyncio.sleep(0.05)


def _picker_element(user: User, marker: str):
    elements = user.find(marker=marker).elements
    assert len(elements) == 1
    return next(iter(elements))


@pytest.mark.anyio
async def test_dialog_apply_mode_follows_provider_until_touched(
    tmp_path: Path,
) -> None:
    ai_settings.save_settings(
        ai_settings.AssistantSettings(
            provider="claude_code", apply_mode="", privacy_ack_cloud=True
        )
    )
    project, _ = _project(tmp_path)

    async with _picker_user(project) as user:
        assert _picker_element(user, "model-picker-apply-mode").value == "yes"
        with user:
            _picker_element(user, "model-picker-provider").value = "ollama"
        assert _picker_element(user, "model-picker-apply-mode").value == "no"
        with user:
            _picker_element(user, "model-picker-provider").value = "claude_code"
        assert _picker_element(user, "model-picker-apply-mode").value == "yes"
        user.find(marker="model-picker-save").click()
        await asyncio.sleep(0.05)

    assert model_picker.project_ai(project)["apply_mode"] == ""


@pytest.mark.anyio
async def test_dialog_apply_mode_starts_no_for_ollama_and_keeps_user_choice(
    tmp_path: Path,
) -> None:
    ai_settings.save_settings(
        ai_settings.AssistantSettings(
            provider="ollama", apply_mode="", privacy_ack_cloud=True
        )
    )
    project, _ = _project(tmp_path)

    async with _picker_user(project) as user:
        assert _picker_element(user, "model-picker-apply-mode").value == "no"
        with user:
            _picker_element(user, "model-picker-provider").value = "claude_code"
        assert _picker_element(user, "model-picker-apply-mode").value == "yes"
        with user:
            _picker_element(user, "model-picker-apply-mode").value = "auto"
        with user:
            _picker_element(user, "model-picker-provider").value = "ollama"
        assert _picker_element(user, "model-picker-apply-mode").value == "auto"
        user.find(marker="model-picker-save").click()
        await asyncio.sleep(0.05)

    assert model_picker.project_ai(project)["apply_mode"] == "auto"


@pytest.mark.anyio
async def test_dialog_keeps_project_stored_apply_mode_across_provider_changes(
    tmp_path: Path,
) -> None:
    ai_settings.save_settings(
        ai_settings.AssistantSettings(
            provider="claude_code", apply_mode="", privacy_ack_cloud=True
        )
    )
    project_stored, _ = _project(
        tmp_path,
        {
            "project": {"name": "proj"},
            "settings": {
                "workflow": {
                    "ai_review": {"provider": "claude_code", "apply_mode": "no"}
                }
            },
        },
    )

    async with _picker_user(project_stored) as user:
        assert _picker_element(user, "model-picker-apply-mode").value == "no"
        with user:
            _picker_element(user, "model-picker-provider").value = "ollama"
        assert _picker_element(user, "model-picker-apply-mode").value == "no"
        with user:
            _picker_element(user, "model-picker-provider").value = "claude_code"
        assert _picker_element(user, "model-picker-apply-mode").value == "no"
        user.find(marker="model-picker-save").click()
        await asyncio.sleep(0.05)

    assert model_picker.project_ai(project_stored)["apply_mode"] == "no"


@pytest.mark.anyio
async def test_dialog_keeps_global_stored_apply_mode_across_provider_changes(
    tmp_path: Path,
) -> None:
    ai_settings.save_settings(
        ai_settings.AssistantSettings(
            provider="ollama", apply_mode="yes", privacy_ack_cloud=True
        )
    )
    project_global, _ = _project(tmp_path)

    async with _picker_user(project_global) as user:
        assert _picker_element(user, "model-picker-apply-mode").value == "yes"
        with user:
            _picker_element(user, "model-picker-provider").value = "claude_code"
        assert _picker_element(user, "model-picker-apply-mode").value == "yes"
        user.find(marker="model-picker-save").click()
        await asyncio.sleep(0.05)

    assert model_picker.project_ai(project_global)["apply_mode"] == ""
