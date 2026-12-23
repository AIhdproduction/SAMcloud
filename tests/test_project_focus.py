# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project focus: stored in the project file, one text for every provider in review and chat, first in the review order."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.app.i18n import catalogue
from samcloud.app.pages import projects as projects_page
from samcloud.assistant import credentials as ai_creds
from samcloud.assistant import focus, review
from samcloud.assistant.review_priority import Priority
from samcloud.assistant.service import AssistantService
from samcloud.core.configuration import load_yaml
from samcloud.dxf.ai_review import format_summary_line
from samcloud.report.collect import collect_protocol_data as collect
from samcloud.report.pdf import sec_appendix
from test_ai_model_choice_project import _clear_ai_env, _picker_route, _write_project
from test_assistant_agent import FakeProvider, call, say
from test_apriltag_gui import _element, _page_user, _set
from test_assistant_panel import _has
from test_assistant_review import CREDS, _quiet, _settings, _use, verdict
from test_assistant_service import config, use  # noqa: F401 - fixture
from test_report_pdf_appendix import make_ctx
from test_report_pdf_round2 import texts

FOCUS = {"presets": ["walls"], "text": "Türen genau"}


def _with_file(project: Path) -> Path:
    (project / "project.samcloud.yml").write_text("project: {name: p}\nsettings: {workflow: {ai_review: {model: m}}}\n", encoding="utf-8")
    return project


def _contents(provider: FakeProvider) -> list[str]:
    return ["\n".join(message.content for message in request) for request in provider.requests]


def test_focus_is_cleaned_stored_and_removed(tmp_path: Path) -> None:
    project = _with_file(tmp_path)
    before = load_yaml(project / "project.samcloud.yml")
    stored = focus.save(project, {"presets": ["walls", "walls", "nonsense", 3], "text": " a\n\x00b\t" + "x" * 900})
    assert stored["presets"] == ["walls"] and stored["text"].startswith("a b x") and len(stored["text"]) == focus.MAX_TEXT
    assert focus.load(project) == stored
    assert load_yaml(project / "project.samcloud.yml")["settings"]["workflow"]["ai_review"] == {"model": "m"}
    assert focus.save(project, {"presets": [], "text": "  "}) == {} and focus.load(project) == {}
    after = load_yaml(project / "project.samcloud.yml")
    after["project"].pop("updated_at")
    assert after == before
    for broken in (None, "x", {"presets": "walls"}, {"text": None}):
        assert focus.normalize(broken) == {}
    assert focus.load(tmp_path / "missing") == {} and focus.prompt_block({}) == "" and focus.summary({}) == ""


def test_presets_follow_the_project_kind_and_have_both_languages() -> None:
    indoor, outdoor = focus.presets_for("indoor"), focus.presets_for("outdoor")
    assert "trees" in outdoor and "trees" not in indoor and "walls" in indoor and "walls" not in outdoor
    assert {"windows", "stairs"} <= set(indoor) & set(outdoor)
    assert focus.presets_for(None) == focus.presets_for("auto") == list(focus.PRESETS)
    for language in ("de", "en"):
        texts_of = catalogue(language)
        for key in focus.PRESETS:
            assert texts_of[f"assistant.focus.preset.{key}"] and texts_of[f"assistant.focus.text.{key}"]


@pytest.mark.parametrize("provider_name", ["openai", "ollama", "anthropic"])
def test_chat_gets_the_same_block_from_every_provider(config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                                      provider_name: str) -> None:
    from samcloud.assistant import settings as ai_settings

    values = ai_settings.load_settings()
    values.provider = provider_name
    ai_settings.save_settings(values)
    ai_creds.save_ai_credentials({"anthropic_api_key": "sk-ant-DUMMY"})
    project = _with_file(make_project(tmp_path))
    monkeypatch.setattr("samcloud.assistant.service.ChatStore.append", lambda *_a, **_k: None)
    asked = []
    for value in ({}, FOCUS, {}):
        focus.save(project, value)
        provider = use(monkeypatch, FakeProvider([say("ok")]))
        AssistantService(project, LEVEL_ID).ask("hello", [])
        asked.append((_contents(provider)[0], provider.tools_seen[0]))
    block = focus.prompt_block(focus.normalize(FOCUS))
    assert "Interior walls and doors" in block and "Türen genau" in block and "not a permission" in block
    assert asked[0] == asked[2] and "PROJECT FOCUS" not in asked[0][0]  # no focus: exactly the prompt of before
    assert asked[1][0].replace(f"\n\n{block}", "") == asked[0][0] and block in asked[1][0]
    assert asked[1][1] == asked[0][1]  # the same tools


def test_review_checks_the_focus_first_and_reports_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _with_file(make_project(tmp_path))
    focus.save(project, {"presets": ["fittings"], "text": ""})
    provider = _use(monkeypatch, FakeProvider([verdict()]))
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=CREDS, logger=_quiet().append)
    data = report.to_dict()
    assert data["focus"] and data["focus"] in format_summary_line(data)
    contents = _contents(provider)
    assert contents and all(focus.prompt_block({"presets": ["fittings"], "text": ""}) in text for text in contents[:1])
    first_batch = provider.requests[0][-1].content
    assert "F001" in first_batch and "W001" not in first_batch  # furniture before the walls
    assert "focus" not in review.ReviewReport().to_dict()


def test_priority_order_is_unchanged_without_a_focus() -> None:
    rows = [{"id": "W1", "type": "wall"}, {"id": "F1", "type": "furniture"}, {"id": "R1", "type": "room"}]
    batches = lambda items, _size, _kind: [[row] for row in items]  # noqa: E731
    plain = Priority().order(rows, 1, batches, "indoor")
    focused = Priority(focus_types=focus.element_types({"presets": ["fittings"]})).order(rows, 1, batches, "indoor")
    assert [batch[0]["id"] for batch in plain] == ["W1", "F1", "R1"]
    assert [batch[0]["id"] for batch in focused] == ["F1", "W1", "R1"]


def test_protocol_shows_the_focus(tmp_path: Path) -> None:
    project = _with_file(tmp_path)
    focus.save(project, FOCUS)
    section = collect(project).sections["appendix"]
    assert section.data["project_focus"] == FOCUS
    german = texts(sec_appendix(make_ctx("de", False), section))
    assert "Schwerpunkt des Projekts" in german and "Türen genau" in german
    focus.save(project, {})
    assert "project_focus" not in collect(project).sections["appendix"].data


@pytest.mark.anyio
async def test_create_form_offers_presets_only_while_the_assistant_is_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import settings as ai_settings

    _clear_ai_env(monkeypatch)
    for enabled in (False, True):
        ai_settings.save_settings(ai_settings.AssistantSettings(enabled=enabled, provider="ollama", model="m"))
        async with _page_user("/projects", projects_page.render, None, monkeypatch) as user:
            await asyncio.sleep(0.3)
            assert _has(user, "project-focus") is enabled


@pytest.mark.anyio
async def test_focus_is_editable_later_in_the_model_dialog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ai_env(monkeypatch)
    project = _write_project(tmp_path, "ollama", "m")
    async with _page_user("/ai-model-picker", _picker_route(project), project, monkeypatch) as user:
        await asyncio.sleep(0.3)
        user.find(marker="project-focus-walls").click()
        await asyncio.sleep(0.1)
        sentence = catalogue("en")["assistant.focus.text.walls"]
        assert _element(user, "project-focus-text").value == sentence
        _set(user, "project-focus-text", f"{sentence} Mind the niche.")
        user.find(marker="model-picker-save").click()
        await asyncio.sleep(0.3)
    assert focus.load(project) == {"presets": ["walls"], "text": f"{sentence} Mind the niche."}
