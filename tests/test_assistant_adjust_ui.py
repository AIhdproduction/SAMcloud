# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Assistant card: mark something missing in the views, the guided "Adjust" steps, own photos, ask back with candidates."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest

from nicegui import ElementFilter

from assistant_synthetic import FLOOR_Z, LEVEL_ID
from samcloud.app.components import assistant_panel as panel_module
from samcloud.assistant import user_photos
from samcloud.assistant.locate import TOOL_NAME
from samcloud.assistant.service import AssistantService
from test_assistant_agent import FakeProvider, call, say
from test_assistant_markings import _jpeg
from test_assistant_panel import (  # noqa: F401 - fixtures
    _chips, _dxf_user, _element, _emit, _enable_assistant, _eventually, _has, _pick, _private_config, _project, _set, _use, jobs,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _panel(project: Path) -> Any:
    return next(panel for panels in panel_module._PANELS.values() for panel in panels if panel.service.project == project)


@pytest.mark.anyio
async def test_mark_a_place_and_a_rectangle_in_the_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list) -> None:  # noqa: F811
    _enable_assistant()
    project = _project(tmp_path, ifc=False)
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-panel")
        _pick(user, 4.01, 2.48)
        assert await _chips(user) == ["Door O001 (0.90 m)"]
        _set(user, "assistant-mark-mode", True)
        await asyncio.sleep(0.1)
        assert _element(user, "result-canvas").props["mark-mode"] is True
        _set(user, "assistant-mark-kind", "window")
        _pick(user, 6.0, 0.0)
        with user:
            _emit(_element(user, "result-canvas"), "pick", {"x": 6.0, "y": 3.0, "x2": 7.0, "y2": 4.0, "ctrl": False})
        assert await _chips(user) == ["Door O001 (0.90 m)", "Missing here: Window (6.00 / 0.00 / 0.00)",
                                      "Missing here: Window (6.50 / 3.50 / 0.00)"]
        overlay = _element(user, "result-canvas").props["selection-overlay"]
        assert [item.get("color") for item in overlay] == [None, panel_module.MARK_COLOR, panel_module.MARK_COLOR]
        assert overlay[2]["ring"] == [[6.0, 3.0], [7.0, 3.0], [7.0, 4.0], [6.0, 4.0]]
        _set(user, "assistant-mark-mode", False)
        _pick(user, 1.6, 1.4)  # a plain click replaces the element, never the markings
        assert (await _chips(user))[0].endswith("F001") and len(await _chips(user)) == 3
    panel_module._KEPT.clear()  # as after a restart of the app
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-panel")
        assert len(await _chips(user)) == 2
        user.find(marker="assistant-chip-clear").click()
        assert await _chips(user) == [] and AssistantService(project, LEVEL_ID).markings() == []


@pytest.mark.anyio
async def test_mark_in_the_ifc_view_keeps_the_height(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list) -> None:  # noqa: F811
    _enable_assistant()
    project = _project(tmp_path)
    async with _dxf_user(project, monkeypatch, "/dxf/ifc") as user:
        await user.should_see(marker="ifc-viewer", retries=60)
        _set(user, "assistant-mark-mode", True)
        viewer = _element(user, "ifc-viewer")
        with user:
            _emit(viewer, "pick", {"global_id": "", "ifc_class": "IfcWall", "ctrl": False, "point": [6.0, FLOOR_Z + 1.5, -0.1]})
        await _chips(user)
        (marking,) = AssistantService(project, LEVEL_ID).markings()
        assert (marking["view"], marking["z_source"]) == ("ifc", "clicked")
        offset = _panel(project).offset
        assert marking["x"] == pytest.approx(6.0 + offset[0]) and marking["z"] == pytest.approx(1.5 + offset[1])
        (box,) = [item for item in viewer.props["boxes"] if item.get("color") == panel_module.MARK_COLOR]
        assert box


@pytest.mark.anyio
async def test_guided_question_highlights_candidates_and_goes_on_with_the_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path, ifc=False)
    provider = _use(monkeypatch, FakeProvider([
        call(TOOL_NAME, question="Door or window?", candidates=["O001", "O002"]), say("Door or window?"), say("Now I know.")]))
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-adjust")
        user.find(marker="assistant-adjust").click()
        await user.should_see("1. Goal")
        with user:
            order = [marker for element in ElementFilter() for marker in element._markers
                     if marker in ("assistant-goal", "assistant-input", "assistant-photo-attach", "assistant-send")]
        assert order == ["assistant-goal", "assistant-input", "assistant-photo-attach", "assistant-send"]
        _set(user, "assistant-goal", "missing")
        await asyncio.sleep(0.1)
        assert _element(user, "result-canvas").props["mark-mode"] is True
        _set(user, "assistant-goal", "nothing")
        _set(user, "assistant-input", "the opening is too small")
        user.find(marker="assistant-send").click()
        await user.should_see(marker="assistant-candidate-1", retries=60)
        assert _element(user, "result-canvas").props["mark-mode"] is False
        assert len(_element(user, "result-canvas").props["selection-overlay"]) == 2  # both candidates are highlighted
        assert not _has(user, "assistant-no-proposal")  # a question, not a failed request
        user.find(marker="assistant-candidate-0").click()
        await user.should_see("Now I know.", retries=60)
        assert await _chips(user) == ["Door O001 (0.90 m)"]
        assert provider.requests[-1][-1].content.endswith("the opening is too small")
        assert TOOL_NAME not in provider.tools_seen[-1] and TOOL_NAME in provider.tools_seen[0]


@pytest.mark.anyio
async def test_photos_limit_privacy_blind_model_and_send(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list) -> None:  # noqa: F811
    _enable_assistant()
    project = _project(tmp_path, ifc=False)
    _use(monkeypatch, FakeProvider([say("Seen as text.")]))
    seen = [False]
    monkeypatch.setattr(AssistantService, "photos_seen", lambda self: seen[0])
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-photo-attach")
        assert not _has(user, "assistant-photo-privacy")
        panel = _panel(project)
        with user:
            await panel.attach_photo(b"no image")
            await user.should_see("The image cannot be read")
            for _index in range(user_photos.MAX_PHOTOS + 1):
                await panel.attach_photo(_jpeg((400, 300)))
        await asyncio.sleep(0.1)
        assert len(panel.photos) == user_photos.MAX_PHOTOS
        assert "chosen AI provider" in _element(user, "assistant-photo-privacy").text
        assert _has(user, "assistant-photo-blind")  # told before sending
        stored = user_photos.folder(project)
        assert len(list(stored.iterdir())) == user_photos.MAX_PHOTOS  # the one too many was not kept
        removed = panel.photos[0]["id"]
        user.find(marker="assistant-photo-remove-0").click()
        await asyncio.sleep(0.4)
        assert len(panel.photos) == user_photos.MAX_PHOTOS - 1
        assert sorted(path.stem for path in stored.iterdir()) == sorted(photo["id"] for photo in panel.photos)
        assert removed not in {path.stem for path in stored.iterdir()}
        sent = [photo["id"] for photo in panel.photos]
        _set(user, "assistant-input", "like on the photos")
        user.find(marker="assistant-send").click()
        await user.should_see("Seen as text.", retries=60)
        await user.should_see(marker="assistant-chat-photos")
        assert panel.photos == []
    chat = json.loads(next(project.rglob("chat.json")).read_text(encoding="utf-8"))["messages"]
    assert chat[0]["meta"]["photos"] == sent


@pytest.mark.anyio
async def test_project_photo_of_the_marked_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list) -> None:  # noqa: F811
    _enable_assistant()
    project = _project(tmp_path, ifc=False)
    asked: list[dict[str, Any]] = []
    photo = user_photos.normalize(_jpeg((400, 300)))
    monkeypatch.setattr(AssistantService, "place_photos",
                        lambda self, place, limit=6: asked.append(place) or [{"view": "a.jpg", "distance_m": 2.0, "jpeg": photo}])
    monkeypatch.setattr(AssistantService, "photos_seen", lambda self: True)
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-panel")
        assert not _has(user, "assistant-photo-project")
        _set(user, "assistant-mark-mode", True)
        _pick(user, 6.0, 0.0)
        await _chips(user)
        user.find(marker="assistant-photo-project").click()
        await user.should_see(marker="assistant-project-photo-0")
        user.find(marker="assistant-project-photo-0").click()
        await asyncio.sleep(0.4)
        assert asked[0]["type"] == "missing" and len(_panel(project).photos) == 1
        assert _panel(project).photos[0]["view"] == {"view": "a.jpg", "distance_m": 2.0}
        assert not _has(user, "assistant-photo-blind")


@pytest.mark.anyio
async def test_chat_start_removes_old_unsent_photos_but_not_the_attached_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list  # noqa: F811
) -> None:
    project = _project(tmp_path)
    _enable_assistant()
    left, attached = (user_photos.add(project, _jpeg((40, 30))) for _ in range(2))
    for path in user_photos.folder(project).iterdir():
        os.utime(path, (1000, 1000))
    monkeypatch.setitem(panel_module._KEPT, (str(project), "other storey"), {"photos": [{"id": attached, "thumb": "", "view": None}]})
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-panel")
        await _eventually(lambda: user_photos.path_of(project, left) is None)
    assert user_photos.path_of(project, attached) is not None
