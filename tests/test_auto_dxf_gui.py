# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The "create DXF/IFC automatically" switch on the project-creation page and the settings page."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing.user_interaction import UserInteraction

from test_apriltag_gui import _element, _page_user, _projects_route, _select_by_label, _set
from test_i18n_settings import _element as _settings_element
from test_i18n_settings import _make_project, _saved_project, _settings_user, _use_config
from samcloud.app.state import state as app_state
from samcloud.assistant import focus
from samcloud.assistant.settings import AssistantSettings, save_settings

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.mark.anyio
@pytest.mark.parametrize("switched_off", [False, True])
async def test_projects_page_switch_defaults_on_and_is_passed_on_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switched_off: bool,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_create_project(self: Any, name: str, image_directory: str, **kwargs: Any) -> Path:
        calls.append(kwargs)
        raise ValueError("stop after capture")

    monkeypatch.setattr(type(app_state.projects), "create_project", fake_create_project)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        await user.should_see(marker="auto-dxf-switch")
        switch = _element(user, "auto-dxf-switch")
        assert switch.value is True and switch.text == "Create DXF/IFC automatically after processing"
        if switched_off:
            with user:
                switch.value = False
        with user:
            form_button = max(user.find("Create project", kind=ui.button).elements, key=lambda e: e.id)
        UserInteraction(user, {form_button}, "Create project").click()
        await asyncio.sleep(0.3)
    assert calls[0]["auto_dxf"] is (not switched_off)


@pytest.mark.anyio
async def test_projects_page_switch_is_german(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, german_ui: None) -> None:
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "auto-dxf-switch").text == "DXF/IFC nach der Berechnung automatisch erstellen"


@pytest.mark.anyio
async def test_ai_card_keeps_its_values_when_auto_dxf_is_toggled(monkeypatch: pytest.MonkeyPatch) -> None:
    save_settings(AssistantSettings(enabled=True, provider="claude_code"))
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        capture = _select_by_label(user, "Capture type")
        values = {
            "create-ai-provider": "claude_code", "create-claude-model": "claude-sonnet-5-5",
            "create-ai-effort": "medium", "project-focus-text": "Check the stairs.", "project-focus-hints": "Glass roof",
        }
        for marker, value in values.items():
            _set(user, marker, value)
        for kind in ("drone_gps", "camera", "panorama_360", "scan"):
            with user:
                capture.value = kind
            await user.should_see(marker="claude-account")
            _set(user, "auto-dxf-switch", False)
            for marker in ("create-ai-card", "create-ai-title", "claude-account", "create-ai-notice", *values):
                await user.should_not_see(marker=marker)
            _set(user, "auto-dxf-switch", True)
            await user.should_see(marker="create-ai-card")
            assert {key: _element(user, key).value for key in values} == values
        assert not user.notify.messages


@pytest.mark.anyio
async def test_flurseg_hides_both_controls_but_does_not_disable_scan_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        capture = _select_by_label(user, "Capture type")
        with user:
            _select_by_label(user, "Surroundings").value = "outdoor"
            engine = _select_by_label(user, "Classification model (outdoor)")
            engine.value = "flurseg"
        await user.should_not_see(marker="auto-dxf-switch")
        await user.should_not_see(marker="create-ai-card")
        with user:
            capture.value = "scan"
        assert _element(user, "auto-dxf-switch").value is True
        await user.should_see(marker="create-ai-card")
        with user:
            capture.value = "drone_gps"
        await user.should_not_see(marker="create-ai-card")
        with user:
            engine.value = "sam3"
        await user.should_see(marker="create-ai-card")


@pytest.mark.anyio
@pytest.mark.parametrize("focus_error", [False, True])
async def test_hidden_ai_without_credentials_still_saves_the_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, focus_error: bool,
) -> None:
    save_settings(AssistantSettings(enabled=True, provider="ollama"))
    monkeypatch.setattr(app_state.projects, "projects_directory", tmp_path / "projects")
    if focus_error:
        def fail_save(*_args):
            raise OSError("Cannot save the optional hints")

        monkeypatch.setattr(focus, "save", fail_save)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        with user:
            next(e for e in user.find(kind=ui.input).elements if e.props.get("label") == "Project name").value = "house"
        _set(user, "image-directory-input", str(tmp_path))
        _set(user, "create-ai-provider", "anthropic")
        _set(user, "create-claude-model", "claude-sonnet-5-5")
        _set(user, "create-ai-effort", "medium")
        _set(user, "project-focus-hints", "Check the roof.")
        await user.should_see(marker="create-ai-notice")
        _set(user, "auto-dxf-switch", False)
        await user.should_not_see(marker="create-ai-notice")
        user.find(marker="create-project").click()
        assert user.notify.messages == ["Project created: house"]
        workflow = app_state.active_project()["settings"]["workflow"]
        assert workflow["auto_dxf"] is False
        choice = workflow["ai_review"]
        assert (choice["provider"], choice["model"], choice["effort"]) == ("anthropic", "claude-sonnet-5-5", "medium")
        if not focus_error:
            assert workflow["project_focus"]["hints"] == "Check the roof."


@pytest.mark.anyio
async def test_settings_page_switch_reads_and_saves_the_project_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_config(monkeypatch, "en")
    project = _make_project(tmp_path)
    assert _saved_project(project)["settings"]["workflow"]["auto_dxf"] is True, "new projects start with the switch ON"
    async with _settings_user(project, monkeypatch) as user:
        switch = _settings_element(user, "auto-dxf-switch")
        assert switch.value is True
        with user:
            switch.value = False
        user.find("Save settings").click()
        await asyncio.sleep(0.3)
    assert _saved_project(project)["settings"]["workflow"]["auto_dxf"] is False
