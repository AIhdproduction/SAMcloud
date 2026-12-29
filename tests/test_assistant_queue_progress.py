# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Live progress of collected requests and single questions in the assistant card."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID
from samcloud.app.components import assistant_panel as panel_module
from samcloud.app.components import assistant_queue as queue_ui
from samcloud.app.i18n import t
from samcloud.assistant import agent as agent_module
from samcloud.assistant import request_queue as queue_module
from samcloud.assistant import service as service_module
from samcloud.assistant.providers.base import ChatMessage, RateLimited
from samcloud.assistant.request_queue import RequestQueue
from samcloud.assistant.service import AssistantService
from test_assistant_agent import FakeProvider, call, calls, say
from test_assistant_panel import _eventually as _soon
from test_assistant_panel import (  # noqa: F401 - fixtures
    _dxf_user, _element, _enable_assistant, _has, _no_error_logs, _private_config, _project, _record_jobs, _set, _use,
    jobs,
)
from test_assistant_queue import DOOR, TABLE, THREE_DONE, WINDOW, answer, three

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(autouse=True)
def _fresh_memory() -> Any:
    yield
    queue_ui._HIDDEN.clear()
    panel_module._KEPT.clear()
    panel_module._TURNS.clear()
    queue_module._SENDS.clear()
    service_module._TURN_PROGRESS.clear()


async def _eventually(check: Any) -> None:
    await _soon(check, timeout=40.0)


def _step_provider(steps: list[Any]) -> FakeProvider:
    """FakeProvider whose entries are ``(entered, gate, reply)`` tuples or immediate replies/exceptions."""

    class Stepped(FakeProvider):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            if steps:
                entry = steps.pop(0)
                if isinstance(entry, tuple) and len(entry) == 3:
                    entered, gate, reply = entry
                    entered.set()
                    assert gate.wait(20)
                else:
                    reply = entry
                self.script.insert(0, reply)
            return super().chat(*args, **kwargs)

    return Stepped([])


@pytest.mark.anyio
async def test_progress_count_rises_with_reports_and_shows_badges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "how wide?")
    service.queue.add([WINDOW], "sill at 1 m")
    service.queue.add([TABLE], "move it 30 cm")

    e0, g0 = threading.Event(), threading.Event()
    e1, g1 = threading.Event(), threading.Event()
    e2, g2 = threading.Event(), threading.Event()
    e3, g3 = threading.Event(), threading.Event()
    _use(monkeypatch, _step_provider([
        (e0, g0, calls(("list_elements", {}))),
        (e1, g1, answer((1, "answered", "It is 0.90 m wide."))),
        (e2, g2, answer((2, "set_opening", {"target": "O002", "sill_m": 1.0}), (2, "done", ""))),
        (e3, g3, answer((3, "question", "How far?"))),
        say("ok"),
    ]))

    async with _dxf_user(project, monkeypatch) as user:
        try:
            await _eventually(lambda: _has(user, "assistant-queue-send"))
            user.find(marker="assistant-queue-send").click()

            await _eventually(
                lambda: e0.is_set()
                and _has(user, "assistant-queue-progress-bar")
                and "0 of 3 requests handled" in _element(user, "assistant-queue-progress").text
                and all(_element(user, f"assistant-queue-status-{number}").text == "In progress" for number in (1, 2, 3))
            )
            progress = _element(user, "assistant-queue-progress")
            bar = _element(user, "assistant-queue-progress-bar")
            activity = _element(user, "assistant-queue-activity")
            assert progress.props.get("role") == "status"
            assert "0 of 3 requests handled" in progress.text
            assert bar.props.get("indeterminate") is True
            assert "role" not in activity.props
            assert "0 steps" in activity.text
            for number in (1, 2, 3):
                assert _element(user, f"assistant-queue-status-{number}").text == "In progress"

            g0.set()
            await _eventually(lambda: e1.is_set() and "reads the plan" in _element(user, "assistant-queue-activity").text)
            assert "1 step" in _element(user, "assistant-queue-activity").text
            assert "list_elements" not in _element(user, "assistant-queue-activity").text
            assert _element(user, "assistant-queue-progress-bar").props.get("indeterminate") is True

            g1.set()
            await _eventually(lambda: e2.is_set() and "1 of 3 requests handled" in _element(user, "assistant-queue-progress").text)
            bar = _element(user, "assistant-queue-progress-bar")
            assert not bar.props.get("indeterminate")
            assert bar.value == pytest.approx(1.0 / 3.0)
            assert _element(user, "assistant-queue-status-1").text == "Answered"
            assert _element(user, "assistant-queue-status-2").text == "In progress"
            assert _element(user, "assistant-queue-status-3").text == "In progress"

            g2.set()
            await _eventually(lambda: e3.is_set() and "2 of 3 requests handled" in _element(user, "assistant-queue-progress").text)
            assert _element(user, "assistant-queue-progress-bar").value == pytest.approx(2.0 / 3.0)
            assert _element(user, "assistant-queue-status-2").text == "Handled, checking"
            for forbidden in ("set_opening", "request_result", "O002"):
                assert forbidden not in _element(user, "assistant-queue-activity").text

            g3.set()
            await _eventually(lambda: service.queue.sending is None)
            await user.should_not_see(marker="assistant-queue-progress")
            assert _element(user, "assistant-queue-status-1").text == "Answered"
            assert _element(user, "assistant-queue-status-2").text == "Proposed"
            assert _element(user, "assistant-queue-status-3").text == "Question"
        finally:
            for gate in (g0, g1, g2, g3):
                gate.set()
    _no_error_logs(caplog)


@pytest.mark.anyio
async def test_several_packets_show_waiting_and_in_progress_badges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    monkeypatch.setattr(RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    service = AssistantService(project, LEVEL_ID)
    three(service)
    steps = THREE_DONE[0].tool_calls

    e1, g1 = threading.Event(), threading.Event()
    e2, g2 = threading.Event(), threading.Event()
    _use(monkeypatch, _step_provider([
        (e1, g1, ChatMessage("assistant", "", steps[0:2])),
        say("a"),
        (e2, g2, ChatMessage("assistant", "", steps[2:4])),
        say("b"),
        ChatMessage("assistant", "", steps[4:6]),
        say("c"),
    ]))

    async with _dxf_user(project, monkeypatch) as user:
        try:
            await _eventually(lambda: _has(user, "assistant-queue-send"))
            user.find(marker="assistant-queue-send").click()

            await _eventually(
                lambda: e1.is_set()
                and _has(user, "assistant-queue-progress")
                and "0 of 3 requests handled" in _element(user, "assistant-queue-progress").text
                and "Packet 1 of 3" in _element(user, "assistant-queue-progress").text
                and _element(user, "assistant-queue-status-1").text == "In progress"
            )
            assert "0 of 3 requests handled" in _element(user, "assistant-queue-progress").text
            assert "Packet 1 of 3" in _element(user, "assistant-queue-progress").text
            assert _element(user, "assistant-queue-status-1").text == "In progress"
            assert _element(user, "assistant-queue-status-2").text == "Waiting"
            assert _element(user, "assistant-queue-status-3").text == "Waiting"

            g1.set()
            await _eventually(
                lambda: e2.is_set()
                and "1 of 3 requests handled" in _element(user, "assistant-queue-progress").text
                and "Packet 2 of 3" in _element(user, "assistant-queue-progress").text
                and _element(user, "assistant-queue-status-2").text == "In progress"
            )
            assert "Packet 2 of 3" in _element(user, "assistant-queue-progress").text
            assert _element(user, "assistant-queue-status-1").text == "Proposed"
            assert _element(user, "assistant-queue-status-2").text == "In progress"
            assert _element(user, "assistant-queue-status-3").text == "Waiting"

            g2.set()
            await _eventually(lambda: service.queue.sending is None)
            await user.should_not_see(marker="assistant-queue-progress")
            assert [item["status"] for item in service.queue.items()] == ["proposed", "proposed", "proposed"]
        finally:
            g1.set()
            g2.set()


@pytest.mark.anyio
async def test_cancel_stops_after_packet_and_keeps_waiting_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    monkeypatch.setattr(RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    service = AssistantService(project, LEVEL_ID)
    three(service)
    steps = THREE_DONE[0].tool_calls

    e1, g1 = threading.Event(), threading.Event()
    _use(monkeypatch, _step_provider([
        (e1, g1, ChatMessage("assistant", "", steps[0:2])),
        say("a"),
    ]))

    async with _dxf_user(project, monkeypatch) as user:
        try:
            await _eventually(lambda: _has(user, "assistant-queue-send"))
            user.find(marker="assistant-queue-send").click()
            await _eventually(lambda: e1.is_set() and _has(user, "assistant-queue-cancel"))

            user.find(marker="assistant-queue-cancel").click()
            await _eventually(lambda: t("assistant.queue.ui.stopping") in _element(user, "assistant-queue-progress").text)
            await user.should_not_see(marker="assistant-queue-cancel")

            g1.set()
            await _eventually(lambda: service.queue.sending is None)
            await user.should_not_see(marker="assistant-queue-progress")
            assert [item["status"] for item in service.queue.items()] == ["proposed", "draft", "draft"]
        finally:
            g1.set()


@pytest.mark.anyio
async def test_error_mid_run_stops_and_keeps_already_reported_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    monkeypatch.setattr(RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "how wide?")
    service.queue.add([WINDOW], "sill at 1 m")

    e1, g1 = threading.Event(), threading.Event()
    _use(monkeypatch, _step_provider([
        (e1, g1, answer((1, "answered", "0.90 m."))),
        say("a"),
        RateLimited("slow down"),
    ]))

    async with _dxf_user(project, monkeypatch) as user:
        try:
            await _eventually(lambda: _has(user, "assistant-queue-send"))
            user.find(marker="assistant-queue-send").click()
            await _eventually(lambda: e1.is_set() and _has(user, "assistant-queue-progress"))
            g1.set()
            await _eventually(lambda: service.queue.sending is None and _has(user, "assistant-queue-note"))
            assert "Sending stopped:" in _element(user, "assistant-queue-note").text
            assert [item["status"] for item in service.queue.items()] == ["answered", "draft"]
        finally:
            g1.set()


@pytest.mark.anyio
async def test_reload_in_the_middle_keeps_elapsed_time_progress_and_stale_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    monkeypatch.setattr(RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    service = AssistantService(project, LEVEL_ID)
    service.queue.add([DOOR], "make it 80 cm")
    service.queue.add([WINDOW], "sill at 1 m")
    steps = THREE_DONE[0].tool_calls

    e2, g2 = threading.Event(), threading.Event()
    _use(monkeypatch, _step_provider([
        ChatMessage("assistant", "", steps[0:2]),
        say("a"),
        (e2, g2, ChatMessage("assistant", "", steps[2:4])),
        say("b"),
    ]))

    async with _dxf_user(project, monkeypatch) as user:
        try:
            await _eventually(lambda: _has(user, "assistant-queue-send"))
            user.find(marker="assistant-queue-send").click()
            await _eventually(lambda: e2.is_set() and service.queue.sending is not None)

            state = service.queue.sending
            assert state is not None
            with state._lock:
                state.started_at = time.monotonic() - 75.0
                state.last_activity_at = time.monotonic() - 65.0

            await user.open("/dxf/ifc")
            await _eventually(lambda: _has(user, "assistant-queue-progress") and _has(user, "assistant-queue-activity"))
            progress = _element(user, "assistant-queue-progress")
            bar = _element(user, "assistant-queue-progress-bar")
            activity = _element(user, "assistant-queue-activity")
            assert "1 of 2 requests handled" in progress.text
            assert not bar.props.get("indeterminate")
            assert bar.value == pytest.approx(0.5)
            assert _element(user, "assistant-queue-status-1").text == "Proposed"
            assert _element(user, "assistant-queue-status-2").text == "In progress"
            assert re.search(r"\b1:[1-5]\d\b", activity.text)
            assert "last sign of life" in activity.text

            g2.set()
            await _eventually(lambda: service.queue.sending is None)
            await user.should_not_see(marker="assistant-queue-progress")
            assert [item["status"] for item in service.queue.items()] == ["proposed", "proposed"]
        finally:
            g2.set()


@pytest.mark.anyio
async def test_single_request_shows_activity_line_and_survives_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, jobs: list,  # noqa: F811
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    e1, g1 = threading.Event(), threading.Event()
    e2, g2 = threading.Event(), threading.Event()
    _use(monkeypatch, _step_provider([
        (e1, g1, call("section", z_m=1.0)),
        (e2, g2, call("set_opening", target="O001", width_m=0.8)),
        say("done"),
    ]))

    async with _dxf_user(project, monkeypatch) as user:
        try:
            await user.should_see(marker="assistant-panel")
            _set(user, "assistant-input", "make the door 80 cm wide")
            user.find(marker="assistant-send").click()

            await _eventually(lambda: e1.is_set() and _has(user, "assistant-activity"))
            activity = _element(user, "assistant-activity")
            assert "role" not in activity.props
            assert "0 steps" in activity.text

            g1.set()
            await _eventually(lambda: e2.is_set() and "looks at the point cloud or splat" in _element(user, "assistant-activity").text)
            text = _element(user, "assistant-activity").text
            assert "1 step" in text and "section" not in text and "1.0" not in text

            await user.open("/dxf/ifc")
            await _eventually(lambda: _has(user, "assistant-busy") and _has(user, "assistant-activity"))
            assert "looks at the point cloud or splat" in _element(user, "assistant-activity").text

            g2.set()
            await _eventually(lambda: _has(user, "assistant-accept"))
            await user.should_not_see(marker="assistant-busy")
        finally:
            g1.set()
            g2.set()
    _no_error_logs(caplog)


def test_activity_categories_and_german_texts(german_ui: None) -> None:  # noqa: F811
    assert agent_module.classify_tool_step("list_elements") == "reads_plan"
    assert agent_module.classify_tool_step("mcp__samcloud__element_photos") == "looks_photos"
    assert agent_module.classify_tool_step("mcp__samcloud__points_in_box") == "looks_cloud"
    assert agent_module.classify_tool_step("splat_view") == "looks_cloud"
    assert agent_module.classify_tool_step("set_opening", is_edit=True) == "prepares_change"
    assert agent_module.classify_tool_step("fit_furniture_from_photos", is_edit=True) == "prepares_change"
    assert agent_module.classify_tool_step("rerender_check") == "checks_change"
    assert agent_module.classify_tool_step("request_result") == "checks_change"

    assert t("assistant.queue.ui.requests_progress", done=2, total=4) == "2 von 4 Wünschen bearbeitet"
    assert t("assistant.queue.ui.waiting") == "Wartet"
    assert t("assistant.queue.ui.in_progress") == "In Arbeit"
    assert t("assistant.queue.ui.handled_checking") == "Bearbeitet, wird geprüft"

    progress = agent_module.ActivityProgress(started_at=100.0, last_activity_at=105.0, steps=2, step_key="looks_photos")
    assert queue_ui.activity_line(progress, now=112.0) == "0:12 · schaut Fotos an · 2 Schritte"
    stale_line = queue_ui.activity_line(progress, now=170.0)
    assert "1:10" in stale_line and "letztes Lebenszeichen vor 1 min 5 s" in stale_line
