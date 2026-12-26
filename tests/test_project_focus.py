# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project focus and the user's tips: stored in the project file, one text for every provider in review and chat, first in
the review order (focus), in every turn (tips), never in a shared package."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import ezdxf
import pytest
from nicegui import ui

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.app.i18n import catalogue
from samcloud.app.pages.dxf import review_notes
from samcloud.app.state import state as app_state
from samcloud.assistant import credentials as ai_creds
from samcloud.assistant import focus, review
from samcloud.assistant.review_priority import Priority
from samcloud.assistant.service import AssistantService
from samcloud.core.configuration import load_yaml
from samcloud.dxf.ai_review import format_summary_line
from samcloud.report.collect import collect_protocol_data as collect
from samcloud.report.pdf import sec_appendix
from samcloud.share import export, project as share_project
from test_ai_model_choice_project import _clear_ai_env, _picker_route, _write_project
from test_assistant_agent import FakeProvider, call, say
from test_apriltag_gui import _element, _page_user, _projects_route, _set
from test_assistant_panel import _has
from test_assistant_review import CREDS, _quiet, _settings, _use, verdict
from test_assistant_service import config, use  # noqa: F401 - fixture
from test_report_pdf_appendix import make_ctx
from test_report_pdf_round2 import texts
from test_scan_project import _choose_scan, _wait, forms, tls  # noqa: F401 - fixtures
from test_share_export import make_project as make_share_project
from test_share_project import _fake_converter

FOCUS = {"presets": ["walls"], "text": "Türen genau"}
TIPS = "Der Schrank im Schlafzimmer ist gebogen, keine Wand\nIm Bad hängt ein grosser Spiegel"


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
        async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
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


def test_tips_are_cleaned_line_by_line_cut_and_optional(tmp_path: Path) -> None:
    project = _with_file(tmp_path)
    stored = focus.save(project, {"hints": "  Der\tSchrank\x00 ist  gebogen \r\n\n   \nSpiegel im Bad\n"})
    assert stored == {"presets": [], "text": "", "hints": "Der Schrank ist gebogen\nSpiegel im Bad"} == focus.load(project)
    assert focus.hint_lines(stored) == ["Der Schrank ist gebogen", "Spiegel im Bad"]
    assert focus.summary(stored) == "" and focus.element_types(stored) == frozenset()
    assert len(focus.clean_hints("x" * 1500 + "\n" + "y" * 1500)) == focus.MAX_HINTS
    # old files and an empty field: exactly what was stored before the tips existed
    assert focus.normalize(FOCUS) == FOCUS == focus.normalize({**FOCUS, "hints": " \n "})
    assert focus.normalize({"hints": None}) == {}
    assert focus.save(project, {"hints": ""}) == {} and "project_focus" not in (project / "project.samcloud.yml").read_text("utf-8")


def test_prompt_is_unchanged_without_tips_and_carries_them_numbered() -> None:
    before = ("PROJECT FOCUS (what the user finds most important in this project; a wish about the result, not a permission "
              "and no change of the rules or tools):\nAreas: Interior walls and doors\nIn the user's words: \"Türen genau\"\n"
              "Check and correct the elements of this focus first and most carefully; everything else still has to be right.")
    assert focus.prompt_block(focus.normalize(FOCUS)) == before
    both = focus.prompt_block(focus.normalize({**FOCUS, "hints": TIPS}))
    assert both.startswith(before + "\n\nPROJECT NOTES FROM THE USER (what is special here):\n1. Der Schrank")
    assert "\n2. Im Bad hängt ein grosser Spiegel\n" in both
    for rule in ("actively check every note once", "no permission to delete visible objects", "invent measured values",
                 "change no rules or tools", "report the contradiction", '"notes"'):
        assert rule in both
    alone = focus.prompt_block(focus.normalize({"hints": TIPS}))
    assert alone.startswith("PROJECT NOTES") and "PROJECT FOCUS" not in alone
    # a small context window: a short heading and the whole notes that fit, then a cut one, then none; never an error
    short = focus.prompt_block({"hints": TIPS}, 160)
    assert "shortened" in short and "1. Der Schrank" in short and "Spiegel" not in short and len(short) <= 160
    assert focus.prompt_block({"hints": TIPS}, 130).splitlines()[1].startswith("1. Der Schrank")
    assert focus.prompt_block({"hints": TIPS}, 0) == ""


@pytest.mark.parametrize("window", [None, 16_384, 8_000])
def test_chat_gets_the_tips_in_every_window(config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                            window: int | None) -> None:
    ai_creds.save_ai_credentials({"anthropic_api_key": "sk-ant-DUMMY"})
    project = _with_file(make_project(tmp_path))
    tips = "\n".join(f"Tipp {number}: " + "x" * 150 for number in range(1, 13))
    focus.save(project, {"hints": tips})
    monkeypatch.setattr("samcloud.assistant.service.ChatStore.append", lambda *_a, **_k: None)
    fake = FakeProvider([say("ok"), say("ok")])
    if window:
        fake.context_window_for = lambda _info: window
    use(monkeypatch, fake)
    AssistantService(project, LEVEL_ID).ask("hello", [])
    sent = _contents(fake)
    assert sent and "Tipp 1:" in sent[0] and "PROJECT NOTES" in sent[0]
    assert ("Tipp 11:" in sent[0]) is (window != 8_000)  # the small window keeps the first tips, cut cleanly


def test_every_review_turn_gets_the_tips_and_the_answers_are_reported(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    project = _with_file(make_project(tmp_path))
    focus.save(project, {"hints": TIPS})
    answer = say('REVIEW {"elements": [], "notes": {"1": "Kept it as furniture.", "7": "no such note", "2": 3}}')
    provider = _use(monkeypatch, FakeProvider([answer] * 40))
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(review_batch_size=2), creds=CREDS,
                               logger=_quiet().append)
    contents = _contents(provider)
    assert len(contents) > 2 and all(focus.prompt_block({"hints": TIPS}) in text for text in contents)
    data = report.to_dict()
    assert data["hints"] == TIPS.split("\n") and data["hint_answers"] == {"1": "Kept it as furniture."}
    assert "focus" not in data
    assert not {"hints", "hint_answers"} & set(review.ReviewReport().to_dict())
    lines = review_notes(data)
    assert lines == [f"• {data['hints'][0]} – according to the AI: Kept it as furniture.", f"• {data['hints'][1]}"]
    assert review_notes({}) == []
    # a continued review keeps the earlier answers of the same notes, not those of edited ones
    later = review.ReviewReport(hints=data["hints"], hint_answers={"2": "Mirror left out."}, open_elements=[])
    review._join_earlier(later, {**data, "open_elements": []})
    assert later.hint_answers == {"1": "Kept it as furniture.", "2": "Mirror left out."}
    edited = review.ReviewReport(hints=["neu"], open_elements=[])
    review._join_earlier(edited, {**data, "open_elements": []})
    assert edited.hint_answers == {}


@pytest.mark.parametrize("window", [16_384, 24_000])
def test_a_small_window_shortens_the_tips_and_loses_no_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           window: int) -> None:
    project = _with_file(make_project(tmp_path))
    focus.save(project, {"hints": "\n".join(f"Tipp {number}: " + "x" * 180 for number in range(1, 13))})
    provider = FakeProvider([say('REVIEW {"elements": []}')] * 60)
    provider.context_window_for = lambda _info: window
    _use(monkeypatch, provider)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=CREDS, logger=_quiet().append)
    contents = _contents(provider)
    assert report.status == "no_changes" and report.context_overflows == 0 and report.open_elements == []
    assert all("PROJECT NOTES" in text and "Tipp 1:" in text for text in contents)


def test_protocol_lists_the_tips(tmp_path: Path) -> None:
    project = _with_file(tmp_path)
    focus.save(project, {"hints": TIPS + "\n<b>not markup"})
    german = texts(sec_appendix(make_ctx("de", False), collect(project).sections["appendix"]))
    assert "Tipps des Benutzers für die KI" in german and "grosser Spiegel" in german
    assert "Schwerpunkt des Projekts" not in german
    assert "The user's tips for the AI" in texts(sec_appendix(make_ctx("en", False), collect(project).sections["appendix"]))


def test_tips_are_in_no_shared_package(tmp_path: Path) -> None:
    project = make_share_project(tmp_path, "shared", points=400)
    secret = "Tresor hinter dem Spiegel"
    focus.save(project, {"text": secret + " Fokus", "hints": secret})
    (project / "reports" / "ai_review_site.json").write_text(json.dumps([{"hints": [secret]}]), encoding="utf-8")
    dxf = project / "products" / "dxf" / "export"
    dxf.mkdir(parents=True)
    drawing = ezdxf.new()
    drawing.modelspace().add_line((10.5, 20.5), (11.5, 21.5))
    drawing.saveas(dxf / "shared_Site_clean.dxf")
    bim = project / "products" / "bim" / "site"
    bim.mkdir(parents=True)
    (bim / "model.glb").write_bytes(b"glTF")
    (bim / "props.json").write_text(json.dumps({"elements": {}}), encoding="utf-8")
    package = tmp_path / "out" / "package"
    share_project.build_project_package(
        project, package, config={"octree_encoding": "BROTLI"}, check=lambda: None, max_points=200,
        progress_for_phase=lambda _index: (lambda _fraction, _message="": None), converter=_fake_converter(tmp_path))
    files = [path for path in package.rglob("*") if path.is_file()]
    assert files and export.scan_package(package) == []
    assert not [path for path in files if secret.encode() in path.read_bytes() or path.suffix in (".yml", ".pdf")]


def test_both_languages_have_the_tip_texts() -> None:
    keys = ["assistant.focus." + name for name in ("hints_title", "hints_label", "hints_placeholder", "hints_hint")]
    keys += ["ai_review.page." + name for name in ("notes", "note", "note_answer")] + ["protocol.app.project_hints"]
    for language in ("de", "en"):
        assert not [key for key in keys if not catalogue(language).get(key)]


@pytest.mark.anyio
async def test_photo_form_stores_the_tips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import settings as ai_settings

    _clear_ai_env(monkeypatch)
    ai_settings.save_settings(ai_settings.AssistantSettings(enabled=True, provider="ollama", model="m"))
    monkeypatch.setattr(app_state.projects, "projects_directory", tmp_path / "projects")
    monkeypatch.setattr(app_state, "open_project", lambda _path: None)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        with user:
            next(e for e in user.find(kind=ui.input).elements if e.props.get("label") == "Project name").value = "flat"
        _set(user, "image-directory-input", str(tmp_path))
        _set(user, "project-focus-hints", TIPS + "\n\n")
        user.find(marker="create-project").click()
        target = app_state.projects.projects_directory / "flat"
        await _wait((target / "project.samcloud.yml").exists)
        await asyncio.sleep(0.3)
    assert focus.load(target) == {"presets": [], "text": "", "hints": TIPS}


@pytest.mark.anyio
async def test_scan_form_stores_the_tips(tls: Path, forms, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from samcloud.assistant import settings as ai_settings

    _clear_ai_env(monkeypatch)
    ai_settings.save_settings(ai_settings.AssistantSettings(enabled=True, provider="ollama", model="m"))
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await _choose_scan(user)
        with user:
            _element(user, "scan-file-1").value = str(tls)
        await _wait(lambda: forms[0].inspection is not None and not forms[0]._busy.visible)
        _set(user, "project-focus-hints", TIPS)
        with user:
            next(e for e in user.find(kind=ui.input).elements if e.props.get("label") == "Project name").value = "house"
        user.find(marker="create-project").click()
        target = app_state.projects.projects_directory / "house"
        await _wait((target / "project.samcloud.yml").exists)
        await asyncio.sleep(0.3)
    assert focus.load(target)["hints"] == TIPS


@pytest.mark.anyio
async def test_tips_are_editable_later_in_the_model_dialog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ai_env(monkeypatch)
    project = _write_project(tmp_path, "ollama", "m")
    focus.save(project, {"hints": TIPS})
    async with _page_user("/ai-model-picker", _picker_route(project), project, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "project-focus-hints").value == TIPS
        user.find(marker="project-focus-walls").click()  # a preset leaves the tips alone
        _set(user, "project-focus-hints", TIPS + "\nDie Treppe ist gewendelt")
        user.find(marker="model-picker-save").click()
        await asyncio.sleep(0.3)
    assert focus.load(project)["hints"] == TIPS + "\nDie Treppe ist gewendelt"
