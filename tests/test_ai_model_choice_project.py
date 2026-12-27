# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-project AI model choice: settings page, model picker, assistant header, chat service, IFC line and creation.

The project's ``settings.workflow.ai_review`` is the single source of truth; the global AI settings are only the
fallback.  These tests pin that down end to end (no network, no real model).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from samcloud.app.components import model_picker
from samcloud.app.components import assistant_settings as settings_card
from samcloud.app.components.assistant_panel import AssistantPanel
from samcloud.app.pages import dxf as dxf_page
from samcloud.app.pages import projects as projects_page
from samcloud.app.pages import settings as settings_page
from samcloud.assistant import credentials as ai_creds
from samcloud.assistant import service as service_module
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers import ModelInfo
from samcloud.assistant.settings import AssistantSettings
from samcloud.core import secretfile
from samcloud.core.project_manager import ProjectManager
from samcloud.dxf import ai_review
from test_apriltag_gui import _element, _page_user, _set

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(autouse=True)
def _no_setup_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings card asks the local Ollama server for its setup hint: never in these tests."""
    monkeypatch.setattr(
        settings_card, "provider_setup_hint", lambda settings, creds: None
    )


@pytest.fixture(autouse=True)
def _relink_samcloud_packages():
    """NiceGUI's simulated user resets page modules; re-link ``samcloud.*`` as attributes of their parents.

    Later tests monkeypatch dotted targets like ``samcloud.assistant.providers.base.get_provider`` and need those
    package attributes to exist even after a simulated page render dropped them.
    """
    yield
    import sys

    for name, module in list(sys.modules.items()):
        if name == "samcloud" or not name.startswith("samcloud."):
            continue
        parent_name, _, attribute = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, attribute, module)


def _clear_ai_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "SAMCLOUD_AI_PROVIDER",
        "SAMCLOUD_AI_MODEL",
        "SAMCLOUD_AI_REVIEW",
        "SAMCLOUD_AI_REVIEW_STEP",
    ):
        monkeypatch.delenv(name, raising=False)


def _save_global(provider: str, model: str, **values: Any) -> None:
    ai_settings.save_settings(
        AssistantSettings(provider=provider, model=model, **values)
    )


def _write_project(tmp_path: Path, provider: str, model: str, **extra: Any) -> Path:
    """A minimal project file with a project-level AI choice (enough for resolve_settings)."""
    project = tmp_path / "proj"
    project.mkdir()
    entry = {"provider": provider, "model": model, **extra}
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump(
            {
                "project": {"name": "proj"},
                "settings": {"workflow": {"ai_review": entry}},
            }
        ),
        encoding="utf-8",
    )
    return project


def _header_line(project: Path) -> str:
    panel = AssistantPanel.__new__(AssistantPanel)
    panel.service = SimpleNamespace(project=project)
    return panel._model_line()


def test_resolve_settings_prefers_the_project_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    _save_global("openai", "global-model")
    project = _write_project(tmp_path, "claude_code", "claude-sonnet-5-5")

    settings = ai_review.resolve_settings(project_dir=project)
    assert (settings.provider, settings.model) == ("claude_code", "claude-sonnet-5-5")

    # No project entry -> the global settings decide.
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "project.samcloud.yml").write_text(
        yaml.safe_dump({"settings": {"workflow": {}}}), encoding="utf-8"
    )
    fallback = ai_review.resolve_settings(project_dir=bare)
    assert (fallback.provider, fallback.model) == ("openai", "global-model")


def test_assistant_header_shows_the_project_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    _save_global("openai", "global-model")
    project = _write_project(tmp_path, "claude_code", "claude-sonnet-5-5")

    line = _header_line(project)
    assert "claude-sonnet-5-5" in line
    assert "global-model" not in line


def test_service_next_turn_uses_the_project_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    _save_global("openai", "global-model")
    project = _write_project(tmp_path, "ollama", "qwen3.5:27b")

    settings = service_module._resolved_settings(project)
    assert (settings.provider, settings.model) == ("ollama", "qwen3.5:27b")


def test_project_creation_stores_the_ai_choice(tmp_path: Path) -> None:
    manager = ProjectManager(tmp_path)
    choice = {
        "provider": "ollama",
        "model": "qwen3.5:27b",
        "effort": "high",
        "chat_photos": True,
        "apply_mode": "auto",
    }

    directory = projects_page.create_project_with_ai(
        manager, "created", "D:/images", ai_choice=choice
    )

    assert model_picker.project_ai(directory) == choice
    stored = yaml.safe_load(
        (directory / "project.samcloud.yml").read_text(encoding="utf-8")
    )
    assert stored["settings"]["workflow"]["ai_review"] == choice

    # Without a choice the new project keeps no override (the global settings decide).
    plain = projects_page.create_project_with_ai(
        manager, "plain", "D:/images", ai_choice=None
    )
    assert model_picker.project_ai(plain) == {}


@pytest.mark.parametrize(
    ("model", "usage"),
    [("large", "non_commercial"), ("moge2", "commercial"), ("small", "commercial")],
)
def test_projects_depth_model_round_trip(
    tmp_path: Path, model: str, usage: str
) -> None:
    manager = ProjectManager(tmp_path)
    options = {} if model == "moge2" else {"depth_model": model}
    directory = projects_page.create_project_with_ai(
        manager, "depth", str(tmp_path), **options
    )
    refinement = manager.load(directory)["settings"]["refinement"]
    assert (refinement["depth_model"], refinement["depth_usage"]) == (model, usage)
    settings_usage, commercial_model, off = settings_page._depth_form_values(
        {}, refinement
    )
    assert settings_usage == usage and not off
    if usage == "commercial":
        assert commercial_model == model


@pytest.mark.anyio
async def test_settings_page_writes_the_same_key_as_the_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    _save_global("openai", "global-model")
    project = ProjectManager(tmp_path).create_project("settings", "D:/images")
    model_picker.save_project_ai(
        project,
        provider="ollama",
        model="old:7b",
        effort="",
        chat_photos=True,
        apply_mode="no",
    )

    async with _page_user(
        "/settings", settings_page.render, project, monkeypatch
    ) as user:
        await asyncio.sleep(0.3)
        # The card shows the project-effective model, not the global one.
        assert _element(user, "assistant-provider").value == "ollama"
        assert _element(user, "assistant-model-select").value == "old:7b"
        _set(user, "assistant-model", "new:13b")
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.2)

    entry = model_picker.project_ai(project)
    assert entry["provider"] == "ollama"
    assert entry["model"] == "new:13b"
    stored = yaml.safe_load(
        (project / "project.samcloud.yml").read_text(encoding="utf-8")
    )
    assert stored["settings"]["workflow"]["ai_review"]["model"] == "new:13b"
    # The project-page save must not replace the global default with the project's choice.
    assert ai_settings.load_settings().provider == "openai"
    assert ai_settings.load_settings().model == "global-model"


def test_provider_without_config_returns_the_notice_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    settings = AssistantSettings(provider="anthropic", model="claude-sonnet-5-5")

    assert (
        model_picker.provider_notice("anthropic", settings, {})
        == "assistant.model_picker.provider_not_configured"
    )
    assert (
        model_picker.provider_notice("anthropic", settings, {"anthropic_api_key": "sk-DUMMY"})
        == "assistant.model_picker.consent_missing"
    )
    settings.privacy_ack_cloud = True
    assert (
        model_picker.provider_notice(
            "anthropic", settings, {"anthropic_api_key": "sk-DUMMY"}
        )
        is None
    )
    assert (
        model_picker.provider_notice(
            "ollama",
            AssistantSettings(provider="ollama", model="qwen3.5:27b"),
            {"ollama_url": "http://localhost:11434"},
        )
        is None
    )


def test_creation_defaults_are_the_global_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    _save_global("openai", "gpt-5.5", effort="high")

    assert projects_page.creation_ai_defaults() == {
        "provider": "openai",
        "model": "gpt-5.5",
        "effort": "high",
    }


def test_ifc_choice_line_uses_the_same_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    # Active review without a network request: an API-key provider with a key and an explicit model.
    ai_creds.save_ai_credentials({"anthropic_api_key": "sk-DUMMY"})
    _save_global("anthropic", "global-model", privacy_ack_cloud=True)
    project = _write_project(tmp_path, "anthropic", "claude-sonnet-5-5")

    text, active = dxf_page.ai_choice_text(project)
    assert active is True
    assert "claude-sonnet-5-5" in text
    assert "global-model" not in text
    assert "claude-sonnet-5-5" in _header_line(project)


def _markers_present(user: Any, marker: str) -> int:
    try:
        return len(user.find(marker=marker).elements)
    except AssertionError:
        return 0


def _picker_route(project: Path) -> Any:
    def route() -> None:
        model_picker.open_model_picker(project)

    route.__module__ = "tests.ai_model_picker_route"
    return route


@pytest.mark.anyio
async def test_picker_shows_the_setup_notice_for_an_unconfigured_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    project = _write_project(tmp_path, "anthropic", "claude-sonnet-5-5")

    async with _page_user(
        "/ai-model-picker", _picker_route(project), project, monkeypatch
    ) as user:
        await asyncio.sleep(0.3)
        assert "not configured" in _element(user, "model-picker-notice-text").text
        assert (
            _element(user, "model-picker-notice-setup").props.get("href") == "/settings"
        )


@pytest.mark.anyio
async def test_create_dialog_shows_the_setup_notice_and_has_no_key_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)

    async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "create-ai-provider", "anthropic")
        await asyncio.sleep(0.2)
        assert "not configured" in _element(user, "create-ai-notice-text").text
        assert _element(user, "create-ai-notice-setup").props.get("href") == "/settings"
        # The creation dialog offers no key entry; credentials are set up in the AI settings.
        assert _markers_present(user, "assistant-api-key") == 0


@pytest.mark.anyio
async def test_create_dialog_title_and_provider_change_model_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    _save_global("ollama", "old:1b")

    async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "create-ai-title").text == "AI model"
        depth = _element(user, "create-depth-model")
        assert depth.value == "moge2"
        assert depth.options == {
            "large": "V2 Large (non-commercial)",
            "moge2": "MoGe-2 (recommended, commercial use allowed)",
            "small": "V2 Small",
        }

        _set(user, "create-ai-model", "custom:1b")
        _set(user, "create-ai-provider", "openai")
        await asyncio.sleep(0.1)
        assert _element(user, "create-ai-model").value == ""

        _set(user, "create-ai-provider", "ollama")
        await asyncio.sleep(0.1)
        assert (
            _element(user, "create-ai-model").value == ai_settings.OLLAMA_DEFAULT_MODEL
        )

        _set(user, "create-ai-provider", "claude_code")
        await asyncio.sleep(0.1)
        assert (
            _element(user, "create-claude-model").value == ai_settings.AUTO_OPUS
        )


@pytest.mark.anyio
async def test_model_picker_provider_change_sets_default_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    project = _write_project(tmp_path, "anthropic", "claude-sonnet-5-5")

    async with _page_user(
        "/ai-model-picker", _picker_route(project), project, monkeypatch
    ) as user:
        await asyncio.sleep(0.3)
        _set(user, "model-picker-provider", "ollama")
        await asyncio.sleep(0.1)
        assert (
            _element(user, "model-picker-model-text").value
            == ai_settings.OLLAMA_DEFAULT_MODEL
        )

        _set(user, "model-picker-provider", "openai")
        await asyncio.sleep(0.1)
        assert _element(user, "model-picker-model-text").value == ""

        _set(user, "model-picker-provider", "claude_code")
        await asyncio.sleep(0.1)
        assert (
            _element(user, "model-picker-model").value
            == ai_settings.AUTO_OPUS
        )


# ------------------------------------------------------------------------- cloud provider defaults (model + effort)


class _FakeModelProvider:
    """Provider double: only the model list is used on a provider change (no network)."""

    def __init__(self, models: list[ModelInfo]) -> None:
        self._models = models

    def list_models(self) -> list[ModelInfo]:
        return self._models


def _usable_models() -> list[ModelInfo]:
    return [
        ModelInfo("gpt-5-old", supports_tools=True, supports_images=True, created=10),
        ModelInfo("gpt-5-new", supports_tools=True, supports_images=True, created=20),
        ModelInfo(
            "gpt-5-blind", supports_tools=True, supports_images=False, created=30
        ),
        ModelInfo(
            "gpt-5-notools", supports_tools=False, supports_images=True, created=40
        ),
    ]


@pytest.mark.anyio
async def test_create_dialog_provider_change_fills_effort_high(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    _save_global("ollama", "old:1b")

    async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "create-ai-provider", "anthropic")
        await asyncio.sleep(0.2)
        assert (
            _element(user, "create-claude-model").value == ai_settings.AUTO_OPUS
        )
        assert _element(user, "create-ai-effort").value == "high"


@pytest.mark.anyio
async def test_model_picker_provider_change_fills_effort_high(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    project = _write_project(tmp_path, "ollama", "old:1b")

    async with _page_user(
        "/ai-model-picker", _picker_route(project), project, monkeypatch
    ) as user:
        await asyncio.sleep(0.3)
        _set(user, "model-picker-provider", "anthropic")
        await asyncio.sleep(0.2)
        assert (
            _element(user, "model-picker-model").value
            == ai_settings.AUTO_OPUS
        )
        assert _element(user, "model-picker-effort").value == "high"


@pytest.mark.anyio
async def test_create_dialog_live_model_list_picks_newest_tool_and_vision_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    ai_creds.save_ai_credentials({"openai_api_key": "sk-DUMMY"})
    monkeypatch.setattr(
        projects_page,
        "get_provider",
        lambda name, settings, creds: _FakeModelProvider(_usable_models()),
    )

    async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "create-ai-provider", "openai")
        await asyncio.sleep(0.4)
        assert _element(user, "create-ai-model").value == "gpt-5-new"
        assert _element(user, "create-ai-effort").value == "high"


@pytest.mark.anyio
async def test_create_dialog_empty_config_and_no_key_keeps_model_empty_with_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(
        monkeypatch
    )  # no key and default_models empty in config/ai_assistant.yaml

    async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "create-ai-provider", "openai")
        await asyncio.sleep(0.3)
        assert _element(user, "create-ai-model").value == ""
        hint = _element(user, "create-ai-model-hint")
        assert "No model known" in hint.text
        assert (
            _markers_present(user, "create-ai-effort") == 0
        )  # no model -> no effort choice


@pytest.mark.anyio
async def test_create_dialog_configured_default_model_fills_the_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    # The user sets a fallback in the config (the repository file ships empty values).
    secretfile.write_private_yaml(
        ai_settings.user_settings_path(), {"default_models": {"openai": "gpt-5.5"}}
    )

    async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "create-ai-provider", "openai")
        await asyncio.sleep(0.3)
        assert _element(user, "create-ai-model").value == "gpt-5.5"
        assert _element(user, "create-ai-effort").value == "high"


@pytest.mark.anyio
async def test_settings_page_provider_change_prefills_the_live_cloud_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_ai_env(monkeypatch)
    ai_creds.save_ai_credentials({"openai_api_key": "sk-DUMMY"})
    monkeypatch.setattr(
        settings_card,
        "get_provider",
        lambda name, settings, creds: _FakeModelProvider(_usable_models()),
    )

    async with _page_user("/settings", settings_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "openai")
        await asyncio.sleep(0.4)
        # The settings page has no effort widget; it fills the model, like the project dialogs.
        assert _element(user, "assistant-model-select").value == "gpt-5-new"


def test_claude_defaults_in_project_forms(tmp_path, monkeypatch) -> None:
    from nicegui import Client, ui

    _clear_ai_env(monkeypatch)
    _save_global("ollama", "local-model")
    monkeypatch.setattr(projects_page, "render_page", lambda title, content, **kwargs: content())
    monkeypatch.setattr(ProjectManager, "discover_projects", lambda self: [])
    project = _write_project(tmp_path, "anthropic", "claude-sonnet-5-5")

    with Client(ui.page("/_project_forms")) as client:
        projects_page.render()
        model_picker._build_dialog(project, on_saved=None)

    def element(marker):
        return next(item for item in client.elements.values() if marker in item._markers)

    assert element("model-picker-model").value == "claude-sonnet-5-5"
    element("model-picker-provider").value = "claude_code"
    element("create-ai-provider").value = "anthropic"
    for marker in ("model-picker-model", "create-claude-model"):
        select = element(marker)
        assert select.visible and select.value == ai_settings.AUTO_OPUS
        assert list(select.options)[0] == ai_settings.AUTO_OPUS
        assert "claude-opus-5-6" in select.options[select.value]
    effort = element("create-ai-effort")
    assert effort.value == "high"
    select = element("create-claude-model")
    select.value = "claude-sonnet-5-5"
    assert effort.value == "high"
    effort.value = "medium"
    select.value = ai_settings.AUTO_OPUS
    assert effort.value == "medium"
    element("create-ai-provider").value = "ollama"
    assert not element("create-claude-model").visible
    assert element("create-ai-model").value == ai_settings.OLLAMA_DEFAULT_MODEL


def _former_default(**values: Any) -> None:
    secretfile.write_private_yaml(ai_settings.user_settings_path(), {
        "enabled": True, "provider": "ollama", "model": ai_settings.OLLAMA_DEFAULT_MODEL, **values})


@pytest.mark.anyio
async def test_the_project_form_asks_once_and_the_switch_sets_provider_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ai_env(monkeypatch)
    _former_default()
    async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "create-ai-provider").value == "ollama"
        user.find(marker="provider-question-switch").click()
        await asyncio.sleep(0.2)
        assert ai_settings.provider_question()  # the consent comes first
        user.find(marker="provider-question-consent").click()
        await asyncio.sleep(0.3)
        assert _element(user, "create-ai-provider").value == "claude_code"
        assert _element(user, "create-claude-model").value == ai_settings.AUTO_OPUS
        assert _markers_present(user, "provider-question") == 0
    stored = ai_settings.load_settings()
    assert (stored.provider, stored.model, stored.privacy_ack_cloud) == ("claude_code", ai_settings.AUTO_OPUS, True)


@pytest.mark.anyio
async def test_the_settings_ask_too_and_staying_is_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ai_env(monkeypatch)
    _former_default(privacy_ack_cloud=True)

    def route() -> None:
        settings_page.render()

    route.__module__ = "tests.provider_question_route"
    async with _page_user("/settings", route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        user.find(marker="provider-question-stay").click()
        await asyncio.sleep(0.2)
        assert _markers_present(user, "provider-question") == 0
        assert _element(user, "assistant-provider").value == "ollama"
    assert ai_settings.load_settings().provider == "ollama" and not ai_settings.provider_question()


@pytest.mark.anyio
async def test_the_switch_in_the_settings_takes_the_open_project_along(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ai_env(monkeypatch)
    _former_default(privacy_ack_cloud=True)
    project = _write_project(tmp_path, "ollama", ai_settings.OLLAMA_DEFAULT_MODEL)

    def route() -> None:
        settings_card.render_assistant_settings_card(project)

    route.__module__ = "tests.provider_question_project_route"
    async with _page_user("/provider-question", route, project, monkeypatch) as user:
        await asyncio.sleep(0.3)
        user.find(marker="provider-question-switch").click()
        await asyncio.sleep(0.3)
        assert _element(user, "assistant-provider").value == "claude_code"
    entry = model_picker.project_ai(project)
    assert (entry["provider"], entry["model"]) == ("claude_code", ai_settings.AUTO_OPUS)
