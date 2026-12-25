# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The request list in the assistant card: collect, reload, send, eye in the 2D plan and the IFC view, accept all."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import EMPTY_BOX, LEVEL_ID, make_plan
from samcloud.app.components import assistant_panel as panel_module
from samcloud.app.components import assistant_queue as queue_ui
from samcloud.app.dxf_review_canvas import review_payload
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers.base import RateLimited
from samcloud.assistant.request_queue import RequestQueue
from samcloud.assistant.selection import global_id_for
from samcloud.assistant.service import AssistantService
from test_assistant_agent import FakeProvider, say
from test_assistant_panel import _eventually as _soon
from test_assistant_panel import (  # noqa: F401 - fixtures
    _chips, _dxf_user, _element, _emit, _enable_assistant, _has, _no_error_logs, _pick, _private_config, _project,
    _record_jobs, _set, _use, jobs,
)
from test_assistant_queue import DOOR, TABLE, THREE_DONE, WINDOW, answer, three

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(autouse=True)
def _fresh_memory() -> Any:
    yield
    queue_ui._HIDDEN.clear()
    panel_module._KEPT.clear()
    panel_module._TURNS.clear()


async def _eventually(check: Any) -> None:
    await _soon(check, timeout=40.0)  # each stored change runs the real quality check


def _files(project: Path) -> dict[str, bytes]:
    """Everything stored except the request list itself (and its lock)."""
    return {str(path): path.read_bytes() for path in project.rglob("*")
            if path.is_file() and path.name != "queue.json" and path.suffix != ".lock"}


async def _collect(user: Any, x: float, y: float, text: str, number: int) -> None:
    _pick(user, x, y)
    _set(user, "assistant-input", text)
    user.find(marker="assistant-queue-add").click()
    # the poll may draw the stored request a moment before the fields are free again
    await _eventually(lambda: _has(user, f"assistant-queue-item-{number}") and not _has(user, "assistant-chip-0"))


@pytest.mark.anyio
async def test_collect_reload_send_compare_and_accept_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    provider = _use(monkeypatch, FakeProvider(list(THREE_DONE)))
    service = AssistantService(project, LEVEL_ID)
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-panel")
        user.find(marker="assistant-queue-add").click()
        await user.should_see("Location and instruction are missing", retries=20)
        await _collect(user, 4.01, 2.48, "make it 80 cm", 1)
        assert _element(user, "assistant-input").value == "" and await _chips(user) == []
        service.queue.add([WINDOW], "sill at 1 m")
        service.queue.add([TABLE], "move it 30 cm")
        await user.open("/dxf")  # a reload shows the same list
        await _eventually(lambda: _has(user, "assistant-queue-packets")
                          and "1 packet" in _element(user, "assistant-queue-packets").text)
        numbers = [item["label"] for item in _element(user, "result-canvas").props["selection-overlay"] if item.get("label")]
        assert numbers == ["1", "2", "3"]

        user.find(marker="assistant-queue-send").click()
        await _eventually(lambda: service.queue.sending is not None or provider.requests)
        async with asyncio.timeout(600):  # only against a hang: the quality check of three changes takes its time under load
            while service.queue.sending is not None:
                await asyncio.sleep(0.1)
        await _eventually(lambda: _has(user, "assistant-queue-accept-all") and _element(user, "assistant-queue-eye-2").enabled)
        assert len(provider.requests) == 2 and jobs == []
        canvas = _element(user, "result-canvas")
        await _eventually(lambda: len(canvas.props["preview-overlay"]) == 3)  # all changes together

        before = _files(project)
        eye = _element(user, "assistant-queue-eye-2")
        assert eye.props["aria-pressed"] == "true" and "request 2" in eye.props["aria-label"]
        user.find(marker="assistant-queue-eye-2").click()
        await _eventually(lambda: len(_element(user, "result-canvas").props["preview-overlay"]) == 2)
        assert _element(user, "assistant-queue-eye-2").props["aria-pressed"] == "false"
        await user.should_see("1 hidden change is accepted too.")
        assert _files(project) == before and jobs == []

        await user.open("/dxf/ifc")  # the eye stays off in the other view
        await user.should_see(marker="ifc-viewer")
        await _eventually(lambda: len(_element(user, "ifc-viewer").props["highlight"]) == 2)
        user.find(marker="assistant-queue-eye-2").click()
        await _eventually(lambda: len(_element(user, "ifc-viewer").props["highlight"]) == 3)
        user.find(marker="assistant-queue-eye-2").click()
        await _eventually(lambda: len(_element(user, "ifc-viewer").props["highlight"]) == 2)

        await user.open("/dxf")
        await _eventually(lambda: _has(user, "assistant-queue-accept-all"))
        user.find(marker="assistant-queue-accept-all").click()
        await _eventually(lambda: len(service.edits()) == 3)
        assert [edit["status"] for edit in service.edits()] == ["active"] * 3
        await user.should_see("3 requests accepted.", retries=30)
        await _eventually(lambda: ("export", LEVEL_ID) in jobs)
        # there but locked while "accept all" is still working
        await _eventually(lambda: _has(user, "assistant-queue-undo-1") and _element(user, "assistant-queue-undo-1").enabled)
        undo = next(item for item in service.queue.items() if item["number"] == 1)
        user.find(marker="assistant-queue-undo-1").click()
        await _eventually(lambda: [edit["status"] for edit in service.edits()].count("undone") == 1)
        assert next(edit for edit in service.edits() if edit["status"] == "undone")["request_id"] == undo["uid"]
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_an_applied_change_switched_off_is_really_drawn_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    original = json.dumps(review_payload(project, LEVEL_ID, "ortho"), sort_keys=True, default=str)
    _use(monkeypatch, FakeProvider([
        answer((1, "set_opening", {"target": "O001", "width_m": 0.6}), (1, "done", "")), say("ok")]))
    service = AssistantService(project, LEVEL_ID)
    uid = service.queue.add([DOOR], "make it 60 cm")["uid"]
    service.queue.send()
    service.queue.accept(uid)
    changed = json.dumps(review_payload(project, LEVEL_ID, "ortho"), sort_keys=True, default=str)
    assert changed != original
    before = _files(project)
    without = json.dumps(review_payload(project, LEVEL_ID, "ortho", without=[uid]), sort_keys=True, default=str)
    assert without == original
    assert _files(project) == before
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-eye-1"))
        user.find(marker="assistant-queue-eye-1").click()
        await _eventually(lambda: f"&without={uid}" in _element(user, "result-canvas").props["payload-url"])
        with user:  # the browser could not load that state: the real one comes back
            _emit(_element(user, "result-canvas"), "without_failed", {})
        await _eventually(lambda: "without" not in _element(user, "result-canvas").props["payload-url"])
        await user.should_see("All changes are visible again.")
        user.find(marker="assistant-queue-eye-1").click()
        await _eventually(lambda: "without" in _element(user, "result-canvas").props["payload-url"])
        await user.open("/dxf/ifc")
        await _eventually(lambda: _has(user, "ifc-viewer")
                          and _element(user, "ifc-viewer").props.get("hidden-nodes") == [global_id_for(make_plan(), "opening", "O001")])
        assert [box for box in _element(user, "ifc-viewer").props["boxes"] if box.get("solid") and len(box["ring"]) > 3]
        await user.should_see(marker="assistant-queue-ifc-simple")
        assert _files(project) == before and jobs == []
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_the_next_request_is_collected_while_the_assistant_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    go_on = threading.Event()

    class Slow(FakeProvider):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            go_on.wait(10)
            return super().chat(*args, **kwargs)

    _use(monkeypatch, Slow([say("The door is 0.90 m wide.")]))
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-panel")
        _set(user, "assistant-input", "how wide is the door?")
        user.find(marker="assistant-send").click()
        await _eventually(lambda: _has(user, "assistant-busy"))
        await _collect(user, 4.01, 2.48, "make it 80 cm", 1)
        _set(user, "assistant-input", "half written")
        go_on.set()
        await user.should_see("The door is 0.90 m wide.", retries=60)
        assert _element(user, "assistant-input").value == "half written"
        assert _has(user, "assistant-queue-item-1")


@pytest.mark.anyio
async def test_removals_are_confirmed_once_and_cancel_keeps_them_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([
        answer((1, "delete_opening", {"target": "O001"}), (1, "done", ""), (2, "delete_opening", {"target": "O002"}), (2, "done", ""),
               (3, "move_furniture", {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}), (3, "done", "")), say("ok")]))
    service = AssistantService(project, LEVEL_ID)
    three(service)
    service.queue.send()
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-accept-all"))
        user.find(marker="assistant-queue-accept-all").click()
        await user.should_see(marker="assistant-queue-confirm")
        user.find(marker="assistant-queue-confirm-cancel").click()
        await asyncio.sleep(0.3)
        assert service.edits() == []
        user.find(marker="assistant-queue-accept-all").click()
        await user.should_see(marker="assistant-queue-confirm-ok")
        user.find(marker="assistant-queue-confirm-ok").click()
        await _eventually(lambda: len(service.edits()) == 3)


@pytest.mark.anyio
@pytest.mark.parametrize("everything", [False, True])
async def test_a_confirmation_the_proposal_did_not_announce_is_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list, everything: bool,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([answer((1, "delete_opening", {"target": "O001"}), (1, "done", "")), say("ok")]))
    service = AssistantService(project, LEVEL_ID)
    uid = service.queue.add([DOOR], "delete it")["uid"]
    service.queue.send()
    service.queue._change(uid, lambda item: item["change"].update(confirm=False))  # only the replay finds out
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-accept-1"))
        if everything:  # nothing was listed for confirmation: it stays open, and the list says why
            user.find(marker="assistant-queue-accept-all").click()
            await _eventually(lambda: _has(user, "assistant-queue-note"))
            assert "Request 1 stays open" in _element(user, "assistant-queue-note").text and service.edits() == []
            await _eventually(lambda: _element(user, "assistant-queue-accept-1").enabled)
        user.find(marker="assistant-queue-accept-1").click()
        await _eventually(lambda: _has(user, "assistant-queue-confirm-ok"))
        assert service.edits() == []
        user.find(marker="assistant-queue-confirm-ok").click()
        await _eventually(lambda: len(service.edits()) == 1)


@pytest.mark.anyio
async def test_a_proposal_that_came_after_the_dialog_stays_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([answer((1, "delete_opening", {"target": "O001"}), (1, "done", "")), say("ok"),
                                    answer((2, "delete_opening", {"target": "O002"}), (2, "done", "")), say("ok")]))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "delete it")
    service.queue.send()
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-accept-all"))
        user.find(marker="assistant-queue-accept-all").click()
        await _eventually(lambda: _has(user, "assistant-queue-confirm-ok"))
        service.queue.add([WINDOW], "delete it too")
        service.queue.send()  # another tab
        await _eventually(lambda: _has(user, "assistant-queue-accept-2"))
        user.find(marker="assistant-queue-confirm-ok").click()
        await _eventually(lambda: _has(user, "assistant-queue-note"))
        assert "Request 2 stays open" in _element(user, "assistant-queue-note").text
        assert [item["status"] for item in service.queue.items()] == ["applied", "proposed"] and len(service.edits()) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("when", ["same page", "page rebuilt during the run", "page opened after the run", "new text"])
async def test_a_failed_question_gives_its_text_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list, when: str,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    go_on = threading.Event()

    class Failing(FakeProvider):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            go_on.wait(20)
            raise RateLimited("too many requests")

    _use(monkeypatch, Failing([]))
    async with _dxf_user(project, monkeypatch) as user:
        await user.should_see(marker="assistant-panel")
        _set(user, "assistant-input", "make the door 80 cm wide")
        user.find(marker="assistant-send").click()
        await _eventually(lambda: _has(user, "assistant-busy"))
        assert _element(user, "assistant-input").value == ""
        if when == "page rebuilt during the run":
            await user.open("/dxf/ifc")
            await _eventually(lambda: _has(user, "assistant-busy"))
        if when == "new text":
            _set(user, "assistant-input", "something new")
        if when == "page opened after the run":
            await user.open("/")
        go_on.set()
        await _eventually(lambda: panel_module._TURNS and all(turn.done for turn in panel_module._TURNS.values()))
        if when == "page opened after the run":
            await user.open("/dxf")
        await _eventually(lambda: _has(user, "assistant-input") and not _has(user, "assistant-busy"))
        assert _element(user, "assistant-input").value == ("something new" if when == "new text" else "make the door 80 cm wide")


@pytest.mark.anyio
async def test_remove_finished_is_offered_only_for_finished_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider(list(THREE_DONE)))
    service = AssistantService(project, LEVEL_ID)
    uids = three(service)
    service.queue.send()
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-accept-1"))
        assert not _has(user, "assistant-queue-remove-finished")
        service.queue.accept(uids[0])
        service.queue.reject(uids[1])
        await _eventually(lambda: _has(user, "assistant-queue-remove-finished"))
        user.find(marker="assistant-queue-remove-finished").click()
        await _eventually(lambda: not _has(user, "assistant-queue-item-1"))
        assert [item["number"] for item in service.queue.items()] == [3] and not _has(user, "assistant-queue-remove-finished")
        assert [edit["status"] for edit in service.edits()] == ["active"]
        assert _has(user, "assistant-queue-item-3")


def test_a_deleted_storey_leaves_no_unsent_text(tmp_path: Path) -> None:
    project = _project(tmp_path)
    key = panel_module._level_key(AssistantService(project, LEVEL_ID))
    panel_module._KEPT[key] = {"draft": "make it wider", "selection": [DOOR]}
    panel_module.forget_level(project, LEVEL_ID)
    assert key not in panel_module._KEPT


@pytest.mark.anyio
async def test_edit_reorder_new_place_and_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([]))
    service = AssistantService(project, LEVEL_ID)
    three(service)
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-item-3"))
        user.find(marker="assistant-queue-down-1").click()
        await _eventually(lambda: [item["number"] for item in service.queue.items()] == [2, 1, 3])
        await _eventually(lambda: _has(user, "assistant-queue-edit-3"))
        user.find(marker="assistant-queue-edit-3").click()
        await _eventually(lambda: _has(user, "assistant-queue-edit-text"))
        _set(user, "assistant-queue-edit-text", "make it 85 cm")
        _pick(user, 4.01, 2.48)
        user.find(marker="assistant-queue-edit-place").click()
        await _eventually(lambda: service.queue.items()[2]["text"] == "make it 85 cm")
        assert service.queue.items()[2]["selection"]["id"] == "O001"
        await _eventually(lambda: _has(user, "assistant-queue-delete-2"))
        user.find(marker="assistant-queue-delete-2").click()
        await _eventually(lambda: [item["number"] for item in service.queue.items()] == [1, 3])
        calls: list[Any] = []
        canvas = _element(user, "result-canvas")
        monkeypatch.setattr(canvas, "focus_on", calls.append)
        await _eventually(lambda: _has(user, "assistant-queue-go-1"))
        user.find(marker="assistant-queue-go-1").click()
        await _eventually(lambda: bool(calls))
        assert calls[0][0] <= 4.01 <= calls[0][2]
        assert not (assistant_dir(project, LEVEL_ID) / "edits.json").exists()


@pytest.mark.anyio
async def test_a_click_while_another_change_is_stored_is_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([]))
    service = AssistantService(project, LEVEL_ID)
    three(service)
    started, go_on, move, add = threading.Event(), threading.Event(), RequestQueue.move, RequestQueue.add

    def slow_move(self: RequestQueue, uid: str, step: int) -> None:
        started.set()
        go_on.wait(20)
        move(self, uid, step)

    def slow_add(self: RequestQueue, selections: list, text: str) -> Any:
        started.set()
        go_on.wait(20)
        return add(self, selections, text)

    monkeypatch.setattr(RequestQueue, "move", slow_move)
    monkeypatch.setattr(RequestQueue, "add", slow_add)
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-item-3"))
        user.find(marker="assistant-queue-down-1").click()
        await _eventually(started.is_set)
        user.find(marker="assistant-queue-down-1").click()
        user.find(marker="assistant-queue-delete-2").click()
        await asyncio.sleep(0.3)
        go_on.set()
        await _eventually(lambda: [item["number"] for item in service.queue.items()] == [3, 1])

        started.clear()
        go_on.clear()
        _pick(user, 4.01, 2.48)
        _set(user, "assistant-input", "make it 80 cm")
        user.find(marker="assistant-queue-add").click()
        await _eventually(started.is_set)
        user.find(marker="assistant-queue-add").click()  # a double click adds it once
        await asyncio.sleep(0.1)
        _set(user, "assistant-input", "the next wish")
        go_on.set()
        await _eventually(lambda: _has(user, "assistant-queue-item-4") and not _has(user, "assistant-chip-0"))
        assert _element(user, "assistant-input").value == "the next wish" and await _chips(user) == []
        assert [item["number"] for item in service.queue.items()] == [3, 1, 4]


@pytest.mark.anyio
async def test_go_to_works_before_the_locations_are_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([]))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "make it 80 cm")
    service.queue.add([WINDOW], "sill at 1 m")
    window = service.queue.spots(service.queue.view(), service.queue.items())[service.queue.items()[1]["uid"]]["bounds"]
    clicked, go_on, spots, loads, calls = threading.Event(), threading.Event(), RequestQueue.spots, [], []

    def slow_first(self: RequestQueue, *args: Any) -> Any:
        loads.append(1)
        if not clicked.is_set():  # what the page loads by itself
            go_on.wait(60)
        return spots(self, *args)

    monkeypatch.setattr(RequestQueue, "spots", slow_first)
    async with _dxf_user(project, monkeypatch) as user:
        try:
            await _eventually(lambda: bool(loads) and _has(user, "assistant-queue-go-1"))
            monkeypatch.setattr(_element(user, "result-canvas"), "focus_on", calls.append)
            clicked.set()
            user.find(marker="assistant-queue-go-1").click()
            await _eventually(lambda: bool(calls))
            box = next(panel.queue for panel in panel_module.live_panels(panel_module._level_key(service)))
            assert box.spots == {}  # the page itself has still loaded nothing
            clicked.clear()
            seen = len(loads)
            user.find(marker="assistant-queue-go-1").click()
            await _eventually(lambda: len(loads) > seen)
            user.find(marker="assistant-queue-go-2").click()  # clicked while "go to 1" loads: the last one is shown
            await asyncio.sleep(0.3)
            go_on.set()
            await _eventually(lambda: len(calls) > 1)
            await asyncio.sleep(0.3)
            assert calls[-1] == pytest.approx(window)
        finally:
            go_on.set()
            await asyncio.sleep(0.5)  # the page draws what it loaded before it goes
        assert calls[0][0] <= 4.01 <= calls[0][2]


@pytest.mark.anyio
async def test_text_typed_after_save_keeps_the_editor_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([]))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "make it 80 cm")
    started, go_on, edit = threading.Event(), threading.Event(), RequestQueue.edit

    def slow_edit(self: RequestQueue, *args: Any, **kwargs: Any) -> None:
        started.set()
        go_on.wait(20)
        edit(self, *args, **kwargs)

    monkeypatch.setattr(RequestQueue, "edit", slow_edit)
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-edit-1"))
        user.find(marker="assistant-queue-edit-1").click()
        await _eventually(lambda: _has(user, "assistant-queue-edit-text"))
        _set(user, "assistant-queue-edit-text", "make it 85 cm")
        user.find(marker="assistant-queue-edit-save").click()
        await _eventually(started.is_set)
        _set(user, "assistant-queue-edit-text", "make it 85 cm, hinges left")
        go_on.set()
        await _eventually(lambda: service.queue.items()[0]["text"] == "make it 85 cm")
        await asyncio.sleep(0.5)
        assert _element(user, "assistant-queue-edit-text").value == "make it 85 cm, hinges left"
        user.find(marker="assistant-queue-edit-save").click()
        await _eventually(lambda: not _has(user, "assistant-queue-edit-text"))
        assert service.queue.items()[0]["text"] == "make it 85 cm, hinges left"


@pytest.mark.anyio
async def test_a_request_is_collected_while_the_list_is_being_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    go_on = threading.Event()

    class Slow(FakeProvider):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            go_on.wait(60)
            return super().chat(*args, **kwargs)

    _use(monkeypatch, Slow([answer((1, "answered", "It is 0.90 m wide.")), say("ok")]))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "how wide?")
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-send"))
        user.find(marker="assistant-queue-send").click()
        await _eventually(lambda: _has(user, "assistant-queue-progress"))
        try:
            await _collect(user, 4.01, 2.48, "make it 80 cm", 2)
        finally:
            go_on.set()
        await _eventually(lambda: [item["status"] for item in service.queue.items()] == ["answered", "draft"])


@pytest.mark.anyio
async def test_the_row_shows_the_reason_and_names_what_would_be_placed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([answer(
        (1, "set_opening", {"target": "O001", "width_m": 0.8}), (1, "done", "Hinge side unknown."),
        (2, "add_furniture", {"box": EMPTY_BOX, "kind": "table"}), (2, "question", "Nothing there.")), say("ok")]))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "make it 80 cm")
    service.queue.add([{"type": "point", "x": 7.0, "y": 4.0}], "put a table here")
    service.queue.send()
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-reason-1") and _has(user, "assistant-queue-manual-2"))
        assert "Hinge side unknown." in _element(user, "assistant-queue-reason-1").text
        assert "Table" in _element(user, "assistant-queue-manual-2").text


def test_both_languages_name_every_status() -> None:
    from samcloud.app.i18n import translate_or

    for status in ("draft", "sending", "proposed", "applied", "rejected", "undone", "question", "not_done", "failed", "lost", "stale"):
        assert translate_or(f"assistant.queue.status.{status}", "") != ""


@pytest.mark.anyio
async def test_an_answered_question_shows_its_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _use(monkeypatch, FakeProvider([answer((1, "answered", "It is 0.90 m wide.")), say("ok")]))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "how wide?")
    service.queue.send()
    async with _dxf_user(project, monkeypatch) as user:
        await _eventually(lambda: _has(user, "assistant-queue-message-1"))
        await user.should_see("Answered")
        assert _element(user, "assistant-queue-message-1").text == "It is 0.90 m wide."
        user.find(marker="assistant-queue-remove-finished").click()
        await _eventually(lambda: service.queue.items() == [])
