# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF page: the read-only AI choice line ("KI: <provider> · <model>") and the "KI-Prüfung" card with the last review per
level, the changed objects and the AI suggestions (NiceGUI user simulation, the AI settings faked)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from samcloud.app.pages import dxf as dxf_page
from samcloud.dxf import ai_review
from test_apriltag_gui import _element, _page_user, _set

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _report(**values: Any) -> dict[str, Any]:
    base = {
        "status": "ok",
        "reason": "",
        "provider": "claude_code",
        "model": "claude-sonnet-5-5",
        "scope": "level_1",
        "turns": 3,
        "applied_edits": 5,
        "rejected_edits": 1,
        "input_tokens": 79040,
        "output_tokens": 5272,
        "cache_read_tokens": 61000,
        "cache_write_tokens": 0,
        "cost_usd": 0.31,
        "seconds": 142.0,
        "summary": "2 walls straightened",
        "elements_checked": 40,
        "geometry_fixed": 3,
        "type_changed": 1,
        "photos_used": 12,
        "elements": [
            {
                "id": "obj_7",
                "action": "type_changed",
                "before": "table",
                "after": "wardrobe",
                "reason": "photo 12",
            }
        ],
        "suggestions": [{"element_id": "wall_9", "text": "a door is missing here"}],
    }
    base.update(values)
    return base


class FakeController:
    def __init__(self, project: Path) -> None:
        self.project_dir = project

    def available_levels(self) -> list[dict[str, Any]]:
        return [
            {"id": "level_1", "name": "EG", "floor_z": 0.0},
            {"id": "level_2", "name": "OG", "floor_z": 3.0},
        ]


def _route_for(project: Path) -> Any:
    def route() -> None:
        page = dxf_page.DxfPage.__new__(dxf_page.DxfPage)
        page.controller = FakeController(project)
        page.build_ai_choice_line()
        page.build_ai_review_card()

    route.__module__ = "tests.ai_review_dxf_route"
    return route


def _settings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    active: bool,
    provider: str = "claude_code",
    model: str = "claude-sonnet-5-5",
    hint: str | None = None,
) -> None:
    monkeypatch.setattr(
        ai_review,
        "resolve_settings",
        lambda **_k: SimpleNamespace(provider=provider, model=model),
    )
    monkeypatch.setattr(
        ai_review, "check_active", lambda *_a, **_k: (active, "" if active else "off")
    )
    monkeypatch.setattr(ai_review, "setup_hint", lambda *_a, **_k: hint)
    monkeypatch.delenv(
        "SAMCLOUD_AI_REVIEW_STEP", raising=False
    )  # the suite's switch would hide the hint


@pytest.mark.anyio
async def test_choice_line_and_review_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    (project / "reports").mkdir(parents=True)
    old = _report(seconds=1.0, elements=[], suggestions=[])
    (project / "reports" / "ai_review_level_1.json").write_text(
        json.dumps([old, _report()]), encoding="utf-8"
    )
    _settings(monkeypatch, active=True)
    async with _page_user("/dxf_ai", _route_for(project), project, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert (
            _element(user, "ai-choice-text").text
            == "AI: Claude (subscription) · claude-sonnet-5-5"
        )
        link = _element(user, "ai-choice-link")
        assert (
            link.props.get("href") == "/settings" and link.text == "change in settings"
        )
        assert _element(user, "ai-review-card") is not None
        line = _element(user, "ai-review-line").text
        assert (
            "5 changes applied" in line
            and "145,312 tokens" in line
            and "≈ $0.31" in line
            and "2 min 22 s" in line
        )
        assert (
            "40 objects checked, 3 geometry fixed, 1 type changed" in line
            and "1 suggestions" in line
        )
        assert "undone" in _element(user, "ai-review-undo-hint").text
        changes = _element(user, "ai-review-changes")
        assert changes.props.get(
            "label"
        ) == "Changed objects (1)" or "Changed objects (1)" in str(changes._props)
        texts = [
            element.text
            for element in user.find(marker="ai-review-change").elements
            for element in element.default_slot.children
            if hasattr(element, "text")
        ]
        assert "obj_7: table → wardrobe" in texts and "Reason: photo 12" in texts
        suggestion = next(iter(user.find(marker="ai-review-suggestion").elements)).text
        assert suggestion == "• wall_9: a door is missing here"


@pytest.mark.anyio
async def test_choice_line_off_with_setup_hint_and_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    _settings(
        monkeypatch,
        active=False,
        provider="ollama",
        model="",
        hint="Model missing: ollama pull qwen3.5:27b",
    )
    async with _page_user(
        "/dxf_ai_off", _route_for(project), project, monkeypatch
    ) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "ai-choice-text").text == "AI review: off"
        for _ in range(40):
            if (
                user.find(marker="ai-setup-hint").elements
                and next(iter(user.find(marker="ai-setup-hint").elements)).visible
            ):
                break
            await asyncio.sleep(0.05)
        assert (
            _element(user, "ai-setup-hint").text
            == "Model missing: ollama pull qwen3.5:27b"
        )
        try:
            found = user.find(marker="ai-review-card").elements
        except AssertionError:
            found = set()
        assert not found  # no review yet and the review is off: no card


@pytest.mark.anyio
async def test_choice_line_model_picker_saves_per_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The AI-review line opens the per-project model dialog; saving writes provider / model / apply mode (no key)."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump({"project": {"name": "proj"}, "settings": {"workflow": {}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _settings(monkeypatch, active=True, provider="ollama", model="")
    from samcloud.assistant.settings import AssistantSettings, save_settings

    save_settings(AssistantSettings(provider="ollama"))
    async with _page_user(
        "/dxf_ai_picker", _route_for(project), project, monkeypatch
    ) as user:
        await user.should_see(marker="ai-choice-model-button")
        user.find(marker="ai-choice-model-button").click()
        await user.should_see(marker="model-picker-dialog")
        assert _element(user, "model-picker-provider").value == "ollama"
        _set(user, "model-picker-model-text", "qwen3.5:27b")
        _set(user, "model-picker-apply-mode", "auto")
        user.find(marker="model-picker-save").click()
        await asyncio.sleep(0.2)
    path = project / "project.samcloud.yml"
    stored = yaml.safe_load(path.read_text(encoding="utf-8"))
    entry = stored["settings"]["workflow"]["ai_review"]
    assert entry["provider"] == "ollama"
    assert entry["model"] == "qwen3.5:27b"
    assert entry["apply_mode"] == "auto"
    text = path.read_text(encoding="utf-8")
    assert "api_key" not in text and "sk-" not in text


def test_choice_text_uses_the_recommended_label_without_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings(monkeypatch, active=True, provider="ollama", model="")
    assert dxf_page.ai_choice_text() == ("AI: Ollama (local) · recommended model", True)


def test_automatic_opus_is_shown_with_its_name() -> None:
    from samcloud.assistant.settings import AUTO_OPUS, model_label, newest_opus

    model = newest_opus("claude_code")
    assert model_label("claude_code", AUTO_OPUS, "de") == f"Automatisch – neustes Opus ({model})"
    assert AUTO_OPUS not in model_label("anthropic", "", "en") and model in model_label("anthropic", "", "en")
    assert model_label("claude_code", "claude-sonnet-5-5") == "claude-sonnet-5-5" and model_label("ollama", "") == ""


def test_review_rows_follow_the_page_level_order(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    for scope in ("level_2", "level_1", "site"):
        (reports / f"ai_review_{scope}.json").write_text(
            json.dumps([_report(scope=scope)]), encoding="utf-8"
        )
    rows = dxf_page.ai_review_rows(FakeController(tmp_path))
    assert [label for label, _ in rows] == ["Storey EG", "Storey OG", "Site"]


def test_stage_labels_translate_the_review_progress() -> None:
    assert (
        dxf_page._stage_label("Step 5/7: AI review – starting")
        == "Step 5/7: AI review – starting"
    )
    assert (
        dxf_page._stage_label("Step 5/7: AI review – Checking object 3/40")
        == "Step 5/7: AI review – AI is checking object 3/40 …"
    )


# ------------------------------------------------------------------------------------------ indoor building view


@pytest.mark.anyio
async def test_indoor_building_view_keeps_the_assistant_on_the_first_storey(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building IFC view (all storeys) without a selected storey: the assistant works on the first storey and picks in
    the IFC viewer, instead of being unavailable."""
    import shutil

    from samcloud.bim import ui_data as bim_ui_data
    from test_assistant_panel import (
        LEVEL_ID,
        _dxf_user,
        _element as panel_element,
        _enable_assistant,
        _project,
        _record_jobs,
    )

    _record_jobs(monkeypatch)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    _enable_assistant()
    project = _project(tmp_path)
    level_dir = project / "products" / "bim" / LEVEL_ID
    building_dir = project / "products" / "bim" / bim_ui_data.BUILDING_KEY
    building_dir.mkdir(parents=True)
    for name in (bim_ui_data.GLB_NAME, bim_ui_data.PROPS_NAME):
        shutil.copyfile(level_dir / name, building_dir / name)
    assert bim_ui_data.has_building_viewer(project)
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see(marker="assistant-panel")
        await user.should_see(
            marker="ifc-viewer"
        )  # the IFC model loads in a worker thread
        viewer = panel_element(user, "ifc-viewer")
        assert viewer.props["pick-enabled"] is True
        assert (
            panel_element(user, "ifc-source").value == bim_ui_data.BUILDING_KEY
        )  # the storey panel's building default stays
