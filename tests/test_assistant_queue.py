# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Collected change requests of the AI assistant (samcloud.assistant.request_queue): drafts, safe locations, packets, one
edit per request, dependencies, the eye view, accept / accept all / reject / undo, restart and limits."""

from __future__ import annotations

import copy
import json
import re
import threading
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import CHAIR_BOX, EMPTY_BOX, LEVEL_ID, renumbered_recompute
from samcloud.app.i18n import t
from samcloud.assistant import agent as agent_module
from samcloud.assistant import request_queue as queue_module
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.agent import TurnResult
from samcloud.assistant.chat_store import ChatStore
from samcloud.assistant.history import History, HistoryError
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers.base import (
    BadResponse, ChatMessage, ChatResponse, ContextError, ModelInfo, RateLimited, ToolCall, Usage, map_http_error)
from samcloud.assistant.qa import QaResult
from samcloud.assistant.service import AssistantService
from test_assistant_agent import FakeProvider, call, calls, say
from test_assistant_service import config, project, service, use  # noqa: F401 - fixtures

DOOR = {"type": "element", "kind": "opening", "id": "O001"}
WINDOW = {"type": "element", "kind": "opening", "id": "O002"}
TABLE = {"type": "element", "kind": "furniture", "id": "F001"}
WALL = {"type": "element", "kind": "wall", "id": "W005"}
CHAIR = {"x": [CHAIR_BOX[0] - 0.05, CHAIR_BOX[1] + 0.05], "y": [CHAIR_BOX[2] - 0.05, CHAIR_BOX[3] + 0.05]}


class Model(FakeProvider):
    """The scripted provider with a chosen context window."""

    def __init__(self, script: list[Any], window: int = 200_000, **kwargs: Any) -> None:
        super().__init__(script, **kwargs)
        self.window = window

    def context_window_for(self, _info: ModelInfo) -> int:
        return self.window


def answer(*steps: tuple[Any, ...]) -> ChatMessage:
    """One message that edits and reports requests: (number, tool, arguments) or (number, "status", reason)."""
    items = []
    for number, name, value in steps:
        if name in ("done", "not_done", "question", "answered"):
            items.append(("request_result", {"request": number, "status": name, **({"reason": value} if value else {})}))
        else:
            items.append((name, {"request": number, **value}))
    return calls(*items)


def add(service: AssistantService, place: dict[str, Any], text: str) -> str:
    return service.queue.add([place], text)["uid"]


def status(service: AssistantService) -> dict[int, str]:
    return {item["number"]: item["status"] for item in service.queue.items()}


def by_number(service: AssistantService, number: int) -> dict[str, Any]:
    return next(item for item in service.queue.items() if item["number"] == number)


def three(service: AssistantService) -> list[str]:
    return [add(service, DOOR, "make it 80 cm"), add(service, WINDOW, "sill at 1 m"), add(service, TABLE, "move it 30 cm")]


THREE_DONE = [
    answer((1, "set_opening", {"target": "O001", "width_m": 0.8}), (1, "done", ""),
           (2, "set_opening", {"target": "O002", "sill_m": 1.0}), (2, "done", ""),
           (3, "move_furniture", {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}), (3, "done", "")),
    say("ok"),
]


def disk(service: AssistantService) -> dict[str, bytes]:
    folder = assistant_dir(service.project, LEVEL_ID)
    files = [service.plan_path, *(folder / name for name in ("edits.json", "state.json", "plan_model.base.json"))]
    return {str(path): path.read_bytes() for path in files if path.is_file()}


# ------------------------------------------------------------------------------------------------------------ the list


def test_what_is_missing_is_said(service: AssistantService) -> None:
    for selection, text, key in (([], "", "nothing"), ([], "wider", "no_location"), ([DOOR], "  ", "no_text"),
                                 ([DOOR, WINDOW], "wider", "one_location")):
        with pytest.raises(HistoryError) as error:
            service.queue.add(selection, text)
        assert error.value.key == f"assistant.queue.{key}"
    assert service.queue.items() == []


def test_drafts_survive_a_restart_and_no_export_gets_outdated(service: AssistantService) -> None:
    uids = three(service)
    service.queue.move(uids[2], -1)
    service.queue.edit(uids[0], text="make it 85 cm")
    service.queue.choose(uids[1], False)
    again = AssistantService(service.project, LEVEL_ID).queue.items()
    assert [(item["number"], item["send"]) for item in again] == [(1, True), (3, True), (2, False)]
    assert again[0]["text"] == "make it 85 cm" and again[0]["selection"]["id"] == "O001"
    service.queue.remove(uids[0])
    assert list(status(service)) == [3, 2]
    from samcloud.dxf.assistant_hooks import has_edits

    assert not (assistant_dir(service.project, LEVEL_ID) / "edits.json").exists()
    assert not has_edits(service.project, LEVEL_ID)


def test_a_broken_file_is_reported_and_never_overwritten(service: AssistantService) -> None:
    add(service, DOOR, "wider")
    service.queue.path.write_text("{broken", encoding="utf-8")
    with pytest.raises(HistoryError):
        service.queue.items()
    with pytest.raises(HistoryError):
        service.queue.add([DOOR], "wider")
    assert service.queue.path.read_text(encoding="utf-8") == "{broken"


def test_a_reused_id_is_never_the_new_target(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    domain = service._work_domain()

    def store(op: dict[str, Any]) -> str:
        proposal = domain.new_proposal(domain.current_model())
        proposal.apply(op, cloud=domain.cloud_loader(proposal.base)())
        return service._history().accept(proposal, prompt="x", provider="p", model="m")

    first = store({"op": "add_furniture", "target": None, "params": {"box": CHAIR, "kind": "chair"}})
    chair = service.model().furniture[-1].id
    uid = add(service, {"type": "element", "kind": "furniture", "id": chair}, "turn it")
    service.undo(first)
    store({"op": "add_furniture", "target": None, "params": {"box": EMPTY_BOX, "kind": "table", "manual": True,
                                                              "size_m": [0.6, 0.6, 0.7]}})
    assert service.model().furniture[-1].id == chair  # the id was given away again
    provider = use(monkeypatch, Model([]))
    service.queue.send()
    assert provider.requests == [] and status(service) == {1: "lost"}
    assert "pick the location again" in by_number(service, 1)["message"] or "Ort" in by_number(service, 1)["message"]
    with pytest.raises(HistoryError):  # a new text alone does not bring the place back
        service.queue.edit(uid, text="turn it more")
    service.queue.edit(uid, selections=[TABLE])
    assert status(service) == {1: "draft"} and by_number(service, 1)["selection"]["id"] == "F001"


# ------------------------------------------------------------------------------------------------------------- sending


def test_one_edit_per_request_and_the_prompt_keeps_them_apart(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = three(service)
    provider = use(monkeypatch, Model(list(THREE_DONE)))
    assert service.queue.packet_count() == (3, 1)
    report = service.queue.send()
    assert (report.sent, report.packets, report.error, report.left) == (3, 1, None, 0)
    assert status(service) == {1: "proposed", 2: "proposed", 3: "proposed"}
    assert service.edits() == [] and service.pending() is None
    prompt = provider.requests[0][-1].content
    parts = prompt.split("### Request ")[1:]
    assert [part[0] for part in parts] == ["1", "2", "3"]
    assert "O001" in parts[0] and "make it 80 cm" in parts[0] and "sill" not in parts[0]
    marks = service.queue.marks(service.queue.view(), service.queue.items())
    assert {(entry["id"], entry["request"]) for entry in marks["moved"]} >= {("O001", 1), ("O002", 2), ("F001", 3)}
    edits = [service.queue.accept(uid) for uid in uids]
    assert len(set(edits)) == 3
    assert [edit["request_id"] for edit in service.edits()] == uids
    assert [edit["prompt"] for edit in service.edits()] == ["make it 80 cm", "sill at 1 m", "move it 30 cm"]
    service.queue.undo(uids[1])
    assert status(service) == {1: "applied", 2: "undone", 3: "applied"}
    plan = service.model()
    assert [round(o.width_m, 2) for o in plan.openings] == [0.8, 1.2] and plan.openings[1].sill_m == 0.9


def test_a_wrong_or_missing_number_changes_nothing(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    add(service, DOOR, "make it 80 cm")
    seen: list[str] = []

    def look(messages: list[ChatMessage]) -> ChatMessage:
        seen.extend(m.content for m in messages if m.role == "tool")
        return say("ok")

    use(monkeypatch, Model([
        calls(("set_opening", {"target": "O001", "width_m": 0.8}), ("set_opening", {"target": "O001", "width_m": 0.8, "request": 7}),
              ("set_opening", {"target": "O001", "width_m": 0.8, "request": True}), ("request_result", {"request": 9, "status": "done"}),
              ("request_result", {"request": 1, "status": "done"})), look]))
    service.queue.send()
    assert len(seen) == 5 and all("error" in text for text in seen)
    item = by_number(service, 1)
    assert item["status"] == "failed" and item["change"] is None  # never shown as done


def test_results_per_request(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    add(service, WALL, "do something")
    add(service, {"type": "point", "x": 7.0, "y": 4.0}, "put a table here")
    use(monkeypatch, Model([
        answer((1, "not_done", "The door cannot be wider."), (2, "question", "How high?"),
               (3, "move_furniture", {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}),
               (5, "add_furniture", {"box": EMPTY_BOX, "kind": "table"})), say("ok"), say("ok")]))
    service.queue.send()
    assert status(service) == {1: "not_done", 2: "question", 3: "proposed", 4: "failed", 5: "question"}
    assert by_number(service, 1)["message"] == "The door cannot be wider."
    assert by_number(service, 3)["message"]  # not reported as finished: the user is asked to check it
    assert by_number(service, 5)["manual"] is True
    service.queue.confirm_place(by_number(service, 5)["uid"])
    use(monkeypatch, Model([answer((5, "add_furniture", {"box": EMPTY_BOX, "kind": "table", "manual": True, "size_m": [0.6, 0.6, 0.7]}),
                                   (5, "done", "")), say("ok")]))
    service.queue.send()
    assert status(service)[5] == "proposed" and status(service)[3] == "proposed"


def test_a_pure_question_is_answered(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    add(service, WALL, "how thick?")
    move = {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}
    use(monkeypatch, Model([
        answer((1, "answered", "It is 0.90 m wide."), (2, "answered", ""), (3, "move_furniture", move), (3, "answered", "Moved."),
               (4, "answered", "0.20 m"), (4, "set_wall_thickness", {"target": "W005", "thickness_m": 0.25})), say("ok"), say("ok")]))
    service.queue.send()
    assert status(service) == {1: "answered", 2: "failed", 3: "proposed", 4: "proposed"}  # with an edit it is no pure question
    assert by_number(service, 1)["message"] == "It is 0.90 m wide." and by_number(service, 1)["send"] is False
    assert by_number(service, 3)["message"] and by_number(service, 4)["message"]  # not reported as done
    service.queue.choose(by_number(service, 1)["uid"], True)
    assert service.queue.remove_finished() == 0
    service.queue.choose(by_number(service, 1)["uid"], False)
    assert service.queue.remove_finished() == 1 and 1 not in status(service)


def test_a_failing_request_keeps_the_others(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    original = agent_module._domain_qa

    def qa(domain: Any, proposal: Any, base: Any, work_dir: Path) -> QaResult:
        if any(op.target == "O002" for op in proposal.ops):
            return QaResult(False, [{"check": "window", "subject": "O002", "detail": "bad"}], {}, None)
        return original(domain, proposal, base, work_dir)

    monkeypatch.setattr(agent_module, "_domain_qa", qa)
    provider = use(monkeypatch, Model([*THREE_DONE, say("sorry")]))
    service.queue.send()
    assert status(service) == {1: "proposed", 2: "failed", 3: "proposed"}
    assert "O002" in by_number(service, 2)["message"]
    assert "Request 2" in provider.requests[-1][-1].content and "Request 1" not in provider.requests[-1][-1].content


def test_a_second_packet_builds_on_and_keeps_the_first(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    monkeypatch.setattr(queue_module.RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    seen: list[tuple[int, int]] = []
    original = queue_module.RequestQueue._send_packet

    def packet(self: Any, *args: Any) -> Any:
        seen.append((self.sending.done + 1, self.sending.total))
        return original(self, *args)

    monkeypatch.setattr(queue_module.RequestQueue, "_send_packet", packet)
    steps = THREE_DONE[0].tool_calls
    use(monkeypatch, Model([ChatMessage("assistant", "", steps[0:2]), say("a"), ChatMessage("assistant", "", steps[2:4]), say("b"),
                            ChatMessage("assistant", "", steps[4:6]), say("c")]))
    assert service.queue.packet_count() == (3, 3)
    report = service.queue.send()
    assert report.packets == 3 and seen == [(1, 3), (2, 3), (3, 3)]
    view = service.queue.view()
    assert len(view.proposals) == 3
    assert view.model.openings[0].width_m == pytest.approx(0.8) and view.model.openings[1].sill_m == pytest.approx(1.0)


def test_a_waiting_request_follows_its_element_through_an_earlier_packet(service: AssistantService,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    add(service, TABLE, "move it 1.5 m up")
    add(service, TABLE, "delete it")
    monkeypatch.setattr(queue_module.RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    use(monkeypatch, Model([
        answer((1, "move_furniture", {"target": "F001", "dx_m": 0.0, "dy_m": 1.5}), (1, "done", "")), say("a"),
        answer((2, "delete_furniture", {"target": "F001"}), (2, "done", "")), say("b")]))
    service.queue.send()
    assert status(service) == {1: "proposed", 2: "proposed"}
    assert by_number(service, 2)["change"]["depends"] == [by_number(service, 1)["uid"]]


@pytest.mark.parametrize("window,expected", [(32_768, None), (200_000, 1)])
def test_packets_fit_the_context_window(service: AssistantService, monkeypatch: pytest.MonkeyPatch, window: int,
                                        expected: int | None) -> None:
    for index in range(10):
        add(service, DOOR, f"request {index} " + "x" * 1500)
    provider = use(monkeypatch, Model([], window=window))
    chosen, packets = service.queue.packet_count()
    assert chosen == 10
    assert packets == expected if expected else 1 < packets <= 10
    service.queue.send()
    budget = agent_module.context_budget(window, 4096).prompt_tokens
    assert all(sum(len(m.content) for m in request) / 3.0 < budget for request in provider.requests)


def test_a_request_too_large_on_its_own_is_reported(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    add(service, DOOR, "x" * 3900)
    add(service, WINDOW, "sill at 1 m")
    monkeypatch.setattr(queue_module, "PACKET_RESERVE_TOKENS", 0)
    monkeypatch.setattr(queue_module.agent_module, "review_context_plan",
                        lambda *a, **k: {"room": 2500, "system": 1, "tools": 1, "prompt": 1, "max_output": 100})
    use(monkeypatch, Model([answer((2, "set_opening", {"target": "O002", "sill_m": 1.0}), (2, "done", "")), say("ok")]))
    service.queue.send()
    assert status(service) == {1: "failed", 2: "proposed"} and by_number(service, 1)["message"]


def test_overflow_splits_the_packet_and_keeps_finished_requests(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    steps = THREE_DONE[0].tool_calls
    provider = use(monkeypatch, Model([
        ChatMessage("assistant", "", steps[0:2]), ContextError("prompt is too long"),
        ContextError("prompt is too long"),
        ChatMessage("assistant", "", steps[2:4]), say("b"), ChatMessage("assistant", "", steps[4:6]), say("c")]))
    report = service.queue.send()
    assert report.error is None and status(service) == {1: "proposed", 2: "proposed", 3: "proposed"}
    # request 1 was finished before the overflow and is not asked again
    assert all("### Request 1" not in request[-1].content for request in provider.requests[2:] if request[-1].role == "user")


def test_cancel_stops_after_the_running_packet(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    monkeypatch.setattr(queue_module.RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))

    def first(_messages: list[ChatMessage]) -> ChatMessage:
        service.queue.cancel()
        return ChatMessage("assistant", "", THREE_DONE[0].tool_calls[0:2])

    use(monkeypatch, Model([first, say("a")]))
    report = service.queue.send()
    assert report.cancelled and report.left == 2
    assert status(service) == {1: "proposed", 2: "draft", 3: "draft"} and by_number(service, 2)["send"] is True


@pytest.mark.parametrize("kind", ["cost_limit", "rate_limited"])
def test_limits_leave_the_rest_as_drafts(service: AssistantService, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    three(service)
    monkeypatch.setattr(queue_module.RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    if kind == "cost_limit":
        settings = ai_settings.load_settings()
        settings.cost_limit_project_day_usd = 0.02
        ai_settings.save_settings(settings)
        use(monkeypatch, Model([ChatMessage("assistant", "", THREE_DONE[0].tool_calls[0:2]), say("a")],
                               price=(1.0, 1.0), usage=(6000, 200)))
    else:
        use(monkeypatch, Model([ChatMessage("assistant", "", THREE_DONE[0].tool_calls[0:2]), say("a"), RateLimited("slow down")]))
    report = service.queue.send()
    assert report.error_kind == kind and report.error and report.left == 2
    assert status(service) == {1: "proposed", 2: "draft", 3: "draft"}


def test_the_request_cost_limit_makes_packets_smaller(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(6):
        add(service, DOOR, f"{index} " + "x" * 3000)
    use(monkeypatch, Model([], price=(10.0, 0.0)))
    assert service.queue.packet_count() == (6, 1)
    settings = ai_settings.load_settings()
    settings.cost_limit_request_usd = 0.12
    ai_settings.save_settings(settings)
    assert service.queue.packet_count()[1] > 1


def test_a_running_question_and_the_queue_exclude_each_other(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)

    def meanwhile(_messages: list[ChatMessage]) -> ChatMessage:
        assert service.ask("and now?", []).error_kind == "busy"
        assert service.queue.send().error_kind == "busy"
        service.queue.add([WALL], "added while sending")
        return THREE_DONE[0]

    use(monkeypatch, Model([meanwhile, say("ok")]))
    service.queue.send()
    assert status(service) == {1: "proposed", 2: "proposed", 3: "proposed", 4: "draft"}


# ------------------------------------------------------------------------------------------------------------- restart


def test_restart_while_sending_gives_sendable_drafts(service: AssistantService) -> None:
    uid = add(service, DOOR, "make it 80 cm")
    service.queue._change(uid, lambda item: item.update(status="sending"))
    assert status(AssistantService(service.project, LEVEL_ID)) == {1: "draft"}


def test_a_stored_edit_is_never_applied_twice(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = three(service)
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    proposal, _item = service.queue._proposal(uids[0])
    first = service._history().accept_with_report(proposal, prompt="x", provider="p", model="m", request_id=uids[0]).edit_id
    # the app stopped here: the edit is stored, the list still says "proposed" (or "sending")
    data = json.loads(service.queue.path.read_text(encoding="utf-8"))
    data["items"][0]["status"] = "sending"
    service.queue.path.write_text(json.dumps(data), encoding="utf-8")
    again = AssistantService(service.project, LEVEL_ID)
    assert status(again) == {1: "applied", 2: "proposed", 3: "proposed"}
    assert again.queue.accept(uids[0]) == first
    assert again._history().accept_with_report(proposal, prompt="x", provider="p", model="m", request_id=uids[0]).edit_id == first
    assert len(again.edits()) == 1
    provider = use(monkeypatch, Model([]))
    again.queue.send()
    assert provider.requests == []


# --------------------------------------------------------------------------------------------------- eye, dependencies


def _dependent(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """1 adds a chair, 2 widens the door, 3 turns the chair of request 1."""
    uids = [add(service, {"type": "point", "x": 5.5, "y": 2.3}, "add the chair"), add(service, DOOR, "make it 80 cm"),
            add(service, {"type": "point", "x": 5.5, "y": 2.3}, "turn the chair")]
    use(monkeypatch, Model([
        call("add_furniture", box=CHAIR, kind="chair", request=1),
        answer((1, "done", ""), (2, "set_opening", {"target": "O001", "width_m": 0.8}), (2, "done", ""),
               (3, "rotate_furniture", {"target": "F002", "angle_deg": 45}), (3, "done", "")), say("ok")]))
    service.queue.send()
    assert status(service) == {1: "proposed", 2: "proposed", 3: "proposed"}
    return uids


def test_the_eye_is_only_a_view_and_knows_dependencies(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = _dependent(service, monkeypatch)
    before = disk(service)
    stored = service.queue.path.read_bytes()
    view = service.queue.view({uids[0]})
    assert view.hidden == {uids[0], uids[2]} and view.follows == {uids[2]: 1}
    assert [f.id for f in view.model.furniture] == ["F001"] and view.model.openings[0].width_m == pytest.approx(0.8)
    assert len(service.queue.view().proposals) == 3
    service.queue.accept(uids[0])
    service.queue.accept(uids[1])
    applied = disk(service)
    view = service.queue.view({uids[0]})  # the stored change off: the model without it, disk untouched
    assert view.changed_disk and [f.id for f in view.model.furniture] == ["F001"]
    assert view.hidden == {uids[0], uids[2]} and view.model.openings[0].width_m == pytest.approx(0.8)
    marks = service.queue.marks(view, service.queue.items())
    assert [(entry["id"], entry["change"]) for entry in marks["without"]] == [("F002", "removed")]
    assert disk(service) == applied and before != applied
    assert json.loads(stored)["items"][0]["status"] == "proposed"


def test_accept_and_reject_respect_dependencies(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = _dependent(service, monkeypatch)
    with pytest.raises(HistoryError) as error:
        service.queue.accept(uids[2])
    assert error.value.key == "assistant.queue.builds_on" and error.value.params["number"] == 1
    assert service.queue.reject(uids[0]) == [3]
    assert status(service) == {1: "rejected", 2: "proposed", 3: "failed"} and "1" in by_number(service, 3)["message"]
    assert list(service.queue.view().proposals) == [uids[1]]
    assert service.edits() == []


def test_undoing_the_base_blocks_what_builds_on_it(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = _dependent(service, monkeypatch)
    service.queue.accept(uids[0])
    service.queue.undo(uids[0])
    view = service.queue.view()
    assert list(view.blocked) == [uids[2]] and list(view.proposals) == [uids[1]]


# --------------------------------------------------------------------------------------------------------- accept all


def test_accept_all_stores_separate_edits_in_order(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = _dependent(service, monkeypatch)
    add(service, WALL, "a draft")
    service.queue.move(uids[2], -2)  # the list order is not the dependency order
    service.queue.view({uids[1]})  # hidden by the eye: accepted all the same
    applied, failed = service.queue.accept_all()
    assert len(applied) == 3 and failed == {}
    assert [edit["request_id"] for edit in service.edits()] == uids
    assert status(service) == {1: "applied", 2: "applied", 3: "applied", 4: "draft"}
    assert service.queue.accept_all() == ([], {}) and len(service.edits()) == 3  # a second click
    service.queue.undo(uids[1])
    assert status(service) == {1: "applied", 2: "undone", 3: "applied", 4: "draft"}
    assert service.model().openings[0].width_m == pytest.approx(0.9) and len(service.model().furniture) == 2


def test_accept_all_goes_on_when_one_does_not_fit(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    domain = service._work_domain()
    other = domain.new_proposal(domain.current_model())
    other.apply({"op": "delete_opening", "target": "O002", "params": {}})
    service._history().accept(other, prompt="x", provider="p", model="m")
    applied, failed = service.queue.accept_all()
    assert len(applied) == 2 and list(failed) == [2]
    assert status(service) == {1: "applied", 2: "proposed", 3: "applied"} and by_number(service, 2)["message"]


# --------------------------------------------------------------------------------------------------------------- modes


@pytest.mark.parametrize("mode", ["yes", "auto"])
def test_direct_modes_apply_each_request_and_let_removals_wait(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                              mode: str) -> None:
    settings = ai_settings.load_settings()
    settings.apply_mode = mode
    ai_settings.save_settings(settings)
    if mode == "auto":
        from samcloud.assistant import auto_apply

        monkeypatch.setattr(auto_apply, "decide", lambda *_args: auto_apply.AutoVerdict(True, auto_apply.APPLY_BETTER))
    uids = [add(service, DOOR, "make it 80 cm"), add(service, TABLE, "delete it"), add(service, WINDOW, "sill at 1 m")]
    use(monkeypatch, Model([
        answer((1, "set_opening", {"target": "O001", "width_m": 0.8}), (1, "done", ""), (2, "delete_furniture", {"target": "F001"}),
               (2, "done", ""), (3, "set_opening", {"target": "O002", "sill_m": 1.0}), (3, "done", "")), say("ok")]))
    report = service.queue.send()
    assert report.applied == 2 and status(service) == {1: "applied", 2: "proposed", 3: "applied"}
    with pytest.raises(HistoryError) as error:
        service.queue.accept(uids[1])
    assert error.value.key == "assistant.agent.confirm_required"
    service.queue.accept(uids[1], confirmed=True)
    assert len(service.edits()) == 3


def test_a_marking_is_the_place_of_its_request(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    marking = service.add_marking(5.5, 2.35, None, what="chair")
    uid = service.queue.add([marking], "a chair is missing")["uid"]
    assert service.queue.marking_ids() == {marking["id"]}
    use(monkeypatch, Model([answer((1, "add_furniture", {"box": CHAIR, "kind": "chair", "marking": marking["id"]}), (1, "done", "")),
                            say("ok")]))
    service.queue.send()
    assert status(service) == {1: "proposed"}
    service.queue.accept(uid)
    assert service.markings() == []  # fulfilled by the edit
    service.queue.undo(uid)
    service.queue.remove(uid)
    assert service.markings() == []


def test_the_agentic_provider_works_through_a_packet(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from samcloud.assistant.providers.base import Usage

    three(service)

    class Agentic(Model):
        agentic = True

        def run_agent(self, _system: str, _prompt: str, _tools: Any, handler: Any, *, followup: Any, **_kwargs: Any) -> Any:
            for item in THREE_DONE[0].tool_calls[:4]:
                handler(ToolCall(item.id, item.name, dict(item.arguments)))
            assert "Request 3" in followup("ok")
            for item in THREE_DONE[0].tool_calls[4:]:
                handler(ToolCall(item.id, item.name, dict(item.arguments)))
            assert followup("ok") is None
            return SimpleNamespace(text="ok", usage=Usage(10, 10), num_turns=2, session_id="s")

    use(monkeypatch, Agentic([]))
    service.queue.send()
    assert status(service) == {1: "proposed", 2: "proposed", 3: "proposed"}


@pytest.mark.parametrize("queued", [False, True])
def test_shorten_wall_preview_accept_and_undo(service: AssistantService, monkeypatch: pytest.MonkeyPatch, queued: bool) -> None:
    text = "Shorten the start of this wall by 10 cm."
    params = {"target": WALL["id"], "start_m": -0.1}
    response = answer((1, "extend_wall", params), (1, "done", "")) if queued else call("extend_wall", **params)
    provider = use(monkeypatch, Model([response, say("Done.")]))
    before = service.model()
    if queued:
        uid = add(service, WALL, text)
        service.queue.send()
        assert status(service) == {1: "proposed"}
        preview = service.queue.view().model
    else:
        result = service.ask(text, [WALL])
        assert result.proposal is not None
        preview = result.proposal.plan
    assert provider.tools_seen[0].count("extend_wall") == 1
    assert preview.walls[-1].centreline[0] == pytest.approx([4.0, 0.1])
    assert preview.openings[0].center == before.openings[0].center
    assert service.model().walls[-1].centreline == before.walls[-1].centreline
    edit = service.queue.accept(uid) if queued else service.accept()
    assert service.model().walls[-1].centreline == preview.walls[-1].centreline
    if queued:
        service.queue.undo(uid)
    else:
        service.undo(edit)
    assert service.model().walls[-1].centreline == before.walls[-1].centreline


def test_the_single_question_is_unchanged(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    provider = use(monkeypatch, Model([call("set_opening", target="O001", width_m=0.8), say("done")]))
    result = service.ask("make it 80 cm", [DOOR])
    assert isinstance(result, TurnResult) and result.proposal is not None
    assert "request_result" not in provider.tools_seen[0]
    assert service.accept() and status(service)[1] == "draft"
    assert "request_id" not in History.load(service.project, LEVEL_ID).edits()[0]


# ----------------------------------------------------------------------------------------------- races, repair, numbers


def _write(service: AssistantService, number: int, **values: Any) -> None:
    data = json.loads(service.queue.path.read_text(encoding="utf-8"))
    next(item for item in data["items"] if item["number"] == number).update(values)
    service.queue.path.write_text(json.dumps(data), encoding="utf-8")


def test_a_poll_during_accept_never_takes_an_applied_change_for_undone(service: AssistantService,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    uids = three(service)
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    service.queue.accept(uids[0])
    _write(service, 1, status="proposed", edit_id=None)  # the edit is stored, the list does not know it yet
    poll = AssistantService(service.project, LEVEL_ID).queue
    update = poll._update

    def late(change: Any) -> Any:  # the next request is accepted before the poll gets the lock
        monkeypatch.setattr(poll, "_update", update)
        service.queue.accept(uids[1])
        return update(change)

    monkeypatch.setattr(poll, "_update", late)
    items = {item["number"]: item for item in poll.items()}
    assert [items[number]["status"] for number in (1, 2, 3)] == ["applied", "applied", "proposed"]
    assert items[2]["change"]["summary"] and by_number(service, 2)["change"]["summary"]


def test_polling_and_accept_all_at_the_same_time(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    stop, seen = threading.Event(), []

    def poll() -> None:
        queue = AssistantService(service.project, LEVEL_ID).queue
        while not stop.is_set():
            try:
                seen.extend((item["status"], bool(item["change"])) for item in queue.items())
            except HistoryError as error:
                seen.append((str(error), False))

    threads = [threading.Thread(target=poll, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    try:
        applied, failed = service.queue.accept_all()
    finally:
        stop.set()
        for thread in threads:
            thread.join(20)
    assert not any(thread.is_alive() for thread in threads)
    assert len(applied) == 3 and not failed and set(seen) <= {("proposed", True), ("applied", True)}


def test_an_applied_request_without_its_change_gets_it_back(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = _dependent(service, monkeypatch)
    service.queue.accept_all()
    before = by_number(service, 3)["change"]
    _write(service, 3, change=None)
    after = by_number(service, 3)["change"]
    assert after["depends"] == before["depends"] == [uids[0]] and after["summary"] == before["summary"]
    assert after["preview"] == before["preview"] and after["preview"]["moved"]
    view = service.queue.view({uids[0]})
    assert view.hidden == {uids[0], uids[2]} and view.follows == {uids[2]: 1}


def test_a_rejected_request_finds_the_element_an_accepted_one_moved(service: AssistantService,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    uids = [add(service, TABLE, "move it up"), add(service, TABLE, "move it right")]
    first = {"target": "F001", "dx_m": 0.0, "dy_m": 0.5}
    second = {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}
    use(monkeypatch, Model([answer((1, "move_furniture", first), (1, "done", ""), (2, "move_furniture", second), (2, "done", "")),
                            say("ok"), answer((2, "move_furniture", second), (2, "done", "")), say("ok")]))
    service.queue.send()
    service.queue.reject(uids[1])
    service.queue.accept(uids[0])
    service.queue.choose(uids[1], True)
    service.queue.send()
    assert status(service) == {1: "applied", 2: "proposed"}


def test_a_rejected_request_never_takes_the_new_owner_of_its_id(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = [add(service, TABLE, "move it up"), add(service, TABLE, "move it right")]
    use(monkeypatch, Model([answer((1, "move_furniture", {"target": "F001", "dx_m": 0.0, "dy_m": 0.5}), (1, "done", ""),
                                   (2, "move_furniture", {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}), (2, "done", "")), say("ok")]))
    service.queue.send()
    service.queue.reject(uids[1])
    service.queue.accept(uids[0])
    domain = service._work_domain()
    for op in ({"op": "delete_furniture", "target": "F001", "params": {}},
               {"op": "add_furniture", "target": None, "params": {"box": CHAIR, "kind": "chair"}}):
        proposal = domain.new_proposal(domain.current_model())
        proposal.apply(op, cloud=domain.cloud_loader(proposal.base)())
        service._history().accept(proposal, prompt="x", provider="p", model="m")
    assert [f.id for f in service.model().furniture] == ["F001"]  # the id was given away again
    provider = use(monkeypatch, Model([]))
    service.queue.choose(uids[1], True)
    service.queue.send()
    assert provider.requests == [] and status(service)[2] == "lost"


def test_a_number_is_never_given_twice(service: AssistantService) -> None:
    uids = three(service)
    service.queue.remove(uids[2])
    add(service, TABLE, "again")
    assert list(status(service)) == [1, 2, 4]
    for item in service.queue.items():
        service.queue.remove(item["uid"])
    add(service, TABLE, "again")
    assert list(status(service)) == [5]


@pytest.mark.parametrize("number", ["²", "①", "9" * 5000, "", None, 1.5, [1]])
def test_an_unusable_request_number_does_not_stop_the_packet(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                             number: Any) -> None:
    add(service, DOOR, "make it 80 cm")
    use(monkeypatch, Model([
        call("set_opening", target="O001", width_m=0.7, request=number),
        answer((1, "set_opening", {"target": "O001", "width_m": 0.8}), (1, "done", "")), say("ok")]))
    report = service.queue.send()
    assert report.error is None and status(service) == {1: "proposed"}
    assert service.queue.view().model.openings[0].width_m == pytest.approx(0.8)


def test_accept_all_confirms_only_what_was_listed(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = three(service)
    use(monkeypatch, Model([
        answer((1, "delete_opening", {"target": "O001"}), (1, "done", ""), (2, "delete_opening", {"target": "O002"}), (2, "done", ""),
               (3, "move_furniture", {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}), (3, "done", "")), say("ok")]))
    service.queue.send()
    applied, failed = service.queue.accept_all(uids[:2], confirmed=uids[:1])
    assert len(applied) == 1 and list(failed) == [2, 3]
    assert status(service) == {1: "applied", 2: "proposed", 3: "proposed"}
    applied, failed = service.queue.accept_all(confirmed=uids)
    assert len(applied) == 2 and not failed


def test_remove_finished_keeps_everything_open(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uids = [add(service, DOOR, str(index)) for index in range(8)]
    use(monkeypatch, Model([answer((1, "set_opening", {"target": "O001", "width_m": 0.8}), (1, "done", "")), say("ok"), say("ok")]))
    for uid in uids[1:]:
        service.queue.choose(uid, False)
    service.queue.send()
    edit = service.queue.accept(uids[0])
    for number, state in enumerate(("rejected", "undone", "draft", "question", "failed", "lost", "not_done"), 2):
        _write(service, number, status=state)
    before = disk(service)
    assert service.queue.remove_finished() == 3
    assert list(status(service)) == [4, 5, 6, 7, 8] and disk(service) == before
    assert [row["status"] for row in service.edits()] == ["active"]
    service.undo(edit)
    assert service.edits()[0]["status"] == "undone" and service.queue.remove_finished() == 0


# ------------------------------------------------------------------------------------------------------ deleted storeys


def _storey(service: AssistantService) -> Any:
    from samcloud.app.dxf_controller import DxfPageController
    from samcloud.dxf.state import save_state

    controller = DxfPageController(service.project)
    controller.state.levels = [{"id": LEVEL_ID, "name": "EG", "floor_z": 0.0, "ceiling_z": 2.6, "checked": True}]
    save_state(service.project, controller.state)
    return controller


@pytest.mark.parametrize("again", ["add", "detect"])
def test_a_new_storey_never_gets_the_requests_of_a_deleted_one(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                               again: str) -> None:
    from samcloud.dxf.assistant_hooks import levels_with_edits

    uids = three(service)
    add(service, {"type": "point", "x": 5.5, "y": 2.3}, "a point has no signature")
    service.queue.choose(service.queue.items()[-1]["uid"], False)
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    service.queue.accept(uids[0])
    kept = service.queue.path.read_bytes()
    controller = _storey(service)
    controller.delete_level(LEVEL_ID)
    assert levels_with_edits(service.project) == []
    new_id = LEVEL_ID if again == "detect" else controller.add_level(3.0, 5.6)["id"]
    if again == "add":
        assert new_id != LEVEL_ID  # its plan files are those of the deleted storey
    new = AssistantService(service.project, new_id)
    assert new.queue.items() == [] and new.edits() == [] and new.pending() is None and new.chat() == []
    assert kept in [path.read_bytes() for path in service.project.rglob("queue.json")]  # nothing is thrown away


def test_a_storey_the_assistant_works_on_is_not_deleted(service: AssistantService) -> None:
    add(service, DOOR, "wider")
    controller = _storey(service)
    with service._ask_lock(), pytest.raises(ValueError):
        controller.delete_level(LEVEL_ID)
    with service._ask_lock(), pytest.raises(ValueError, match=re.escape(t("assistant.agent.busy"))):  # the detection may give its id to another storey
        controller.start_job("prepare_levels")
    assert [level["id"] for level in controller.state.levels] == [LEVEL_ID] and len(service.queue.items()) == 1


# ------------------------------------------------------------------------------------------------ the same element or none


def _add_table(service: AssistantService, x: float, y: float) -> str:
    """A second table like F001 at (x, y), stored without the assistant; returns its id."""
    from samcloud.bim.plan_model import save_plan_model

    plan = service.model()
    first = next(item for item in plan.furniture if item.id == "F001")
    points = [tuple(point) for point in first.footprint]
    dx, dy = x - sum(p[0] for p in points) / len(points), y - sum(p[1] for p in points) / len(points)
    plan.furniture.append(replace(copy.deepcopy(first), id="F009", footprint=[(px + dx, py + dy) for px, py in points]))
    save_plan_model(plan, service.plan_path.parent)
    return "F009"


def _middle(plan: Any, element: str) -> tuple[float, float]:
    points = next(item for item in plan.furniture if item.id == element).footprint
    return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)


def test_a_rejected_change_never_leads_to_another_element(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = add(service, TABLE, "move it 1 m")
    add(service, TABLE, "turn it")
    service.queue.choose(by_number(service, 2)["uid"], False)
    use(monkeypatch, Model([answer((1, "move_furniture", {"target": "F001", "dx_m": 1.0, "dy_m": 0.0}), (1, "done", "")), say("ok")]))
    service.queue.send()
    assert status(service)[1] == "proposed", by_number(service, 1)["message"]
    x, y = _middle(service.model(), "F001")
    service.queue.reject(moved)
    _add_table(service, x + 1.0, y)  # an equal table where the rejected change wanted the first one
    model = service.model()
    place = service.queue._locate(by_number(service, 2), service._work_domain(), model)
    assert place is not None and place["id"] == "F001"
    model.furniture = [item for item in model.furniture if item.id != "F001"]
    assert service.queue._locate(by_number(service, 2), service._work_domain(), model) is None


def test_another_id_is_the_same_element_only_after_a_new_computation(service: AssistantService) -> None:
    from samcloud.bim.plan_model import load_plan_model, save_plan_model

    add(service, {"type": "element", "kind": "room", "id": "R002"}, "it is an office")
    item, domain, model = by_number(service, 1), service._work_domain(), service.model()
    room = next(room for room in model.rooms if room.id == "R002")
    room.id = "R077"  # the same computation: this is another element
    assert service.queue._locate(item, domain, model) is None
    plan_file = service.plan_path
    save_plan_model(renumbered_recompute(load_plan_model(plan_file)), plan_file.parent)
    place = service.queue._locate(item, domain, service.model())
    assert place is not None and place["id"] == "R001"


def test_remove_finished_keeps_what_is_ticked_for_sending_again(service: AssistantService) -> None:
    three(service)
    _write(service, 1, status="rejected", send=True)
    _write(service, 2, status="rejected", send=False)
    _write(service, 3, status="undone", send=False)
    assert service.queue.remove_finished() == 2
    assert status(service) == {1: "rejected"}


# ------------------------------------------------------------------------------------ deleted and newly detected storeys


def _applied(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The first request of ``three`` applied; returns the automatic plan before it."""
    automatic = service.model().to_dict()
    uids = three(service)
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    service.queue.accept(uids[0])
    assert service.model().to_dict() != automatic
    return automatic


def _put_aside(service: AssistantService) -> list[Path]:
    return sorted((service.project / "products" / "assistant" / "deleted").glob(f"{LEVEL_ID}_*"))


def test_a_deleted_storey_gives_the_automatic_plan_back(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim.building_export import stale_level_reasons

    automatic = _applied(service, monkeypatch)
    _storey(service).delete_level(LEVEL_ID)
    assert service.model().to_dict() == automatic  # a storey found again with this id may reuse the plan
    assert [(path / "edits.json").is_file() for path in _put_aside(service)] == [True]
    assert LEVEL_ID in stale_level_reasons(service.project, [LEVEL_ID])  # also without any storey left


def test_a_newly_computed_plan_is_not_replaced_by_the_old_one(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim.plan_model import load_plan_model, save_plan_model

    _applied(service, monkeypatch)
    fresh = renumbered_recompute(load_plan_model(assistant_dir(service.project, LEVEL_ID) / "plan_model.base.json"))
    save_plan_model(fresh, service.plan_path.parent)
    _storey(service).delete_level(LEVEL_ID)
    assert service.model().to_dict() == fresh.to_dict()


def test_an_old_tab_writes_nothing_for_a_deleted_storey(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    _applied(service, monkeypatch)
    waiting = by_number(service, 2)
    proposal, _item = service.queue._proposal(waiting["uid"])
    _storey(service).delete_level(LEVEL_ID)
    for write in (lambda: service.queue.add([DOOR], "wider"), lambda: service.queue.accept(waiting["uid"]),
                  lambda: service._history().accept(proposal, prompt="x", provider="p", model="m"),
                  lambda: ChatStore(service.project, LEVEL_ID).append("user", "hello")):
        with pytest.raises(HistoryError):
            write()
    assert service.is_available() == (False, "assistant.history.level_gone")
    assert service.ask("wider", [DOOR]).error_kind == "unavailable"
    assert not assistant_dir(service.project, LEVEL_ID).exists()


def test_a_deletion_during_accept_stores_no_edit(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uid = three(service)[0]
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    controller, real = _storey(service), service.queue._proposal

    def slow(*args: Any) -> Any:
        found = real(*args)
        controller.delete_level(LEVEL_ID)  # between the check and the storing
        return found

    monkeypatch.setattr(service.queue, "_proposal", slow)
    with pytest.raises(HistoryError):
        service.queue.accept(uid)
    assert not assistant_dir(service.project, LEVEL_ID).exists()
    assert not (_put_aside(service)[0] / "edits.json").exists()


def test_an_id_with_assistant_files_is_not_given_to_a_new_storey(service: AssistantService) -> None:
    controller = _storey(service)
    (service.project / "products" / "assistant" / "level_2").mkdir(parents=True)
    assert controller.add_level(6.0)["id"] == "level_3"


@pytest.mark.parametrize("stop", ["before", "after", "in use"])
def test_an_interrupted_deletion_is_finished_at_the_next_start(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                               stop: str) -> None:
    from samcloud.app.dxf_controller import DxfPageController
    from samcloud.assistant import storeys
    from samcloud.dxf.state import load_state

    automatic = _applied(service, monkeypatch)
    controller, real = _storey(service), storeys.replace_with_retry

    class Killed(BaseException):
        pass

    def die(source: Path, target: Path) -> None:
        if stop == "after":
            real(source, target)
        raise PermissionError if stop == "in use" else Killed

    monkeypatch.setattr(storeys, "replace_with_retry", die)
    with nullcontext() if stop == "in use" else pytest.raises(Killed):
        controller.delete_level(LEVEL_ID)
    assert load_state(service.project).levels == []  # the storey never stands there without its files
    with pytest.raises(HistoryError):
        service.queue.add([DOOR], "wider")
    monkeypatch.setattr(storeys, "replace_with_retry", real)
    DxfPageController(service.project)
    assert not assistant_dir(service.project, LEVEL_ID).exists() and len(_put_aside(service)) == 1
    assert load_state(service.project).levels_aside == [] and service.model().to_dict() == automatic


@pytest.mark.parametrize(("floors", "kept"), [([0.4], True), ([2.9], False), ([], False), ([-2.8, 0.0], True)])
def test_detecting_storeys_again_keeps_edits_only_on_the_same_floor(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                                    floors: list[float], kept: bool) -> None:
    import logging

    import numpy as np

    from samcloud.assistant.history import HistoryError
    from samcloud.bim.plan_model import load_plan_model
    from samcloud.dxf import jobs
    from samcloud.dxf.state import load_state

    automatic = _applied(service, monkeypatch)
    _storey(service)
    storeys_before = load_state(service.project).levels
    edits = (assistant_dir(service.project, LEVEL_ID) / "edits.json").read_bytes()
    old = assistant_dir(service.project, "level_2") / "edits.json"  # left there by a version without "deleted"
    old.parent.mkdir()
    old.write_text("{}", encoding="utf-8")
    found = [{"id": f"level_{i}", "name": str(i), "floor_z": floor, "ceiling_z": None, "checked": True} for i, floor in enumerate(floors, 1)]
    monkeypatch.setattr(jobs, "_load_points_for_analysis", lambda *_a: (np.zeros((1, 3)), np.zeros(1)))
    monkeypatch.setattr(jobs, "_detect_state_levels", lambda *_a, **_k: found)
    jobs.run_levels(service.project, service.project / "cloud.las", lambda *_a: None, None, logging.getLogger("test"))
    state = load_state(service.project)
    if len(floors) == 2:  # the same floor keeps its id, the new one below gets another
        found = [{**found[0], "id": "level_2"}, {**found[1], "id": LEVEL_ID}]
    assert state.levels == found
    assert (assistant_dir(service.project, LEVEL_ID) / "edits.json").is_file() == kept
    assert len(_put_aside(service)) == (0 if kept else 1)
    assert old.exists() == (len(floors) < 2)
    assert (state.levels_meta.get("set_aside") or {}) == {
        **({} if kept else {LEVEL_ID: "EG"}), **({"level_2": "1"} if len(floors) == 2 else {})}  # what the page tells the user
    folder, = (service.project / "products" / "outdated_storeys").iterdir()
    assert json.loads((folder / "storeys.json").read_text(encoding="utf-8"))["levels"] == storeys_before
    aside = folder / service.plan_path.relative_to(service.project)
    if kept:
        assert service.model().to_dict() != automatic and not aside.exists()
        return
    assert load_plan_model(aside).to_dict() == automatic  # without the edits, which are kept beside it
    assert (_put_aside(service)[0] / "edits.json").read_bytes() == edits
    # nothing under the id shows the old floor any more, and a page still open on it says why
    reason = "assistant.history.no_plan" if LEVEL_ID in {level["id"] for level in found} else "assistant.history.level_gone"
    assert not service.plan_path.exists() and not service.is_available()[0]
    for read in (service.model, service.plan, service.view_frame, lambda: service.hit_test(1.0, 1.0),
                 lambda: service.outlines_for([DOOR]), lambda: service.queue.add([DOOR], "wider"), lambda: service.add_marking(1.0, 1.0)):
        with pytest.raises(HistoryError) as refused:
            read()
        assert refused.value.key == reason
    assert service.markings() == [] and not service.plan_path.exists()


def test_a_list_of_an_earlier_build_is_still_read(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    data = json.loads(service.queue.path.read_text(encoding="utf-8"))
    for item in data["items"]:
        item["signatures"] = [item.pop("signature")]
        del item["looks"], item["computed"]
    service.queue.path.write_text(json.dumps(data), encoding="utf-8")
    use(monkeypatch, Model(list(THREE_DONE)))
    service.queue.send()
    assert status(service) == {1: "proposed", 2: "proposed", 3: "proposed"}
    model = service.model()
    next(item for item in model.furniture if item.id == "F001").id = "F009"
    assert service.queue._locate(by_number(service, 3), service._work_domain(), model) is None  # never a guess


# ------------------------------------------------------------------------- answers cut off, reasons, unknown objects, log

CUT = object()
OUTPUT_LIMIT = "limit for the answer length"


class Thinker(Model):
    """CUT in the script = the model used all its output tokens for thinking: empty answer, stop reason max_tokens."""

    def __init__(self, script: list[Any], window: int = 98_304, *, tokens: int = 18_814, **kwargs: Any) -> None:
        super().__init__(script, window, **kwargs)
        self.tokens, self.limits = tokens, []

    def chat(self, messages: list[ChatMessage], tools: list[Any], *, max_tokens: int, **kwargs: Any) -> ChatResponse:
        self.limits.append(max_tokens)
        if self.script and self.script[0] is CUT:
            self.script.pop(0)
            self.requests.append(copy.deepcopy(messages))
            return ChatResponse(ChatMessage("assistant", ""), Usage(self.tokens, max_tokens), "max_tokens", "fake-model")
        return super().chat(messages, tools, max_tokens=max_tokens, **kwargs)


def _steps(first: int, last: int) -> ChatMessage:
    return ChatMessage("assistant", "", THREE_DONE[0].tool_calls[first:last])


@pytest.mark.parametrize("provider_name", ["ollama", "openai"])
def test_a_cut_off_answer_is_asked_once_more_with_more_room(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                            provider_name: str) -> None:
    three(service)
    settings = ai_settings.load_settings()
    settings.provider = provider_name
    ai_settings.save_settings(settings)
    monkeypatch.setattr(AssistantService, "is_available", lambda _self: (True, None))
    provider = use(monkeypatch, Thinker([_steps(0, 2), CUT, _steps(2, 6), say("ok")]))
    report = service.queue.send()
    assert report.error is None and report.packets == 1  # nothing split, the finished request 1 is kept in the turn
    assert status(service) == {1: "proposed", 2: "proposed", 3: "proposed"}
    assert provider.requests[2] == provider.requests[1]  # the same call
    # paid: the larger limit counts for the one repeated call only
    assert provider.limits == [4096, 4096, 16384, 16384 if provider_name == "ollama" else 4096]


@pytest.mark.parametrize("again", [CUT, BadResponse("max_tokens: 16384 > 8192")])
def test_an_answer_cut_off_twice_has_its_own_message_and_keeps_the_rest(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                                        again: Any) -> None:
    three(service)
    monkeypatch.setattr(queue_module.RequestQueue, "_most_requests", staticmethod(lambda _settings: 2))
    provider = use(monkeypatch, Thinker([_steps(0, 2), CUT, again, _steps(4, 6), say("ok")]))
    report = service.queue.send()
    assert report.error is None and report.packets == 2 and len(provider.limits) == 5  # one retry, the next packet still goes
    assert status(service) == {1: "proposed", 2: "failed", 3: "proposed"}
    assert OUTPUT_LIMIT in by_number(service, 2)["message"]
    assert by_number(service, 2)["message"] != t("assistant.queue.too_large")


def test_a_cut_off_answer_costs_a_paid_provider_one_retry_within_the_limit(service: AssistantService,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    add(service, DOOR, "make it 80 cm")
    settings = ai_settings.load_settings()
    settings.provider, settings.cost_limit_request_usd = "openai", 0.3
    ai_settings.save_settings(settings)
    monkeypatch.setattr(AssistantService, "is_available", lambda _self: (True, None))
    provider = use(monkeypatch, Thinker([CUT, CUT, CUT], price=(1.0, 40.0)))  # 4096 tokens fit, 16384 cost 0.66 USD
    service.queue.send()
    assert provider.limits == [4096] and OUTPUT_LIMIT in by_number(service, 1)["message"]
    settings.cost_limit_request_usd = 0.0
    ai_settings.save_settings(settings)
    service.queue.choose(by_number(service, 1)["uid"], True)
    provider = use(monkeypatch, Thinker([_steps(0, 1), CUT, _steps(1, 2), CUT, CUT], price=(1.0, 40.0)))
    service.queue.send()
    assert provider.limits == [4096, 4096, 16384, 4096]  # the second cut-off is not paid for again
    assert status(service) == {1: "proposed"}


def test_a_full_context_window_is_still_a_question_of_size(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    add(service, DOOR, "make it 80 cm")
    use(monkeypatch, Thinker([CUT, CUT], tokens=94_000))  # nothing left of 98,304
    service.queue.send()
    assert by_number(service, 1)["message"] == t("assistant.queue.too_large")


def test_the_reason_of_a_finished_request_is_kept(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    uid = add(service, DOOR, "make it 80 cm")
    use(monkeypatch, Model([answer((1, "set_opening", {"target": "O001", "width_m": 0.8}), (1, "done", "Hinge side unknown.")), say("ok")]))
    service.queue.send()
    assert by_number(service, 1)["change"]["reason"] == "Hinge side unknown."
    service.queue.accept(uid)
    assert by_number(service, 1)["change"]["reason"] == "Hinge side unknown."


CLIMBING = {"name_de": "Kletterwand", "name_en": "Climbing wall", "category": "building_part", "mounting": "wall",
            "parts": [{"type": "box", "at": [0, 0, 0], "size": [1.0, 0.15, 1.8]}]}


def test_an_object_without_its_own_kind_is_placed_only_as_what_was_confirmed(service: AssistantService,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    marking = service.add_marking(7.0, 4.0, None)
    uid = service.queue.add([marking], "add a climbing wall")["uid"]
    add(service, DOOR, "make it 80 cm")
    custom = {**CLIMBING, "marking": marking["id"]}
    provider = use(monkeypatch, Model([answer((1, "add_custom_element", custom), (1, "question", "Nothing there. Place it?"),
                                              (2, "add_custom_element", {**CLIMBING, "name_de": "", "name_en": ""}), (2, "not_done", "no")),
                                       say("ok")]))
    service.queue.send()
    item = by_number(service, 1)
    assert "add_custom_element" in provider.tools_seen[0] and item["status"] == "question" and item["change"] is None
    assert item["manual"] is True and item["place"]["names"] == {"de": "Kletterwand", "en": "Climbing wall"}
    assert any("needs name_de" in message.content for message in provider.requests[1]) and status(service)[2] == "not_done"
    service.queue.remove(by_number(service, 2)["uid"])

    service.queue.confirm_place(uid)
    shelf = {"kind": "shelf", "manual": True, "size_m": [1.0, 0.15, 1.8], "marking": marking["id"], "box": EMPTY_BOX}
    provider = use(monkeypatch, Model([answer((1, "add_furniture", shelf)),
                                       answer((1, "add_custom_element", {**custom, "name_de": "Regal", "name_en": "Shelf"}), (1, "done", "")),
                                       say("ok")]))
    service.queue.send()
    assert "Kletterwand" in provider.requests[0][-1].content and "confirmed exactly" in provider.requests[1][-1].content
    assert status(service) == {1: "proposed"}
    service.queue.accept(uid)
    placed = service.model().furniture[-1]
    assert (placed.label, placed.label_en) == ("Kletterwand", "Climbing wall")


def test_without_a_new_object_the_tool_is_not_offered(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    add(service, DOOR, "make it 80 cm")
    provider = use(monkeypatch, Model([_steps(0, 2), say("ok")]))
    service.queue.send()
    assert "add_custom_element" not in provider.tools_seen[0]


@pytest.mark.parametrize("mode", ["", "yes"])
def test_the_chat_says_what_really_happened(service: AssistantService, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    settings = ai_settings.load_settings()
    settings.apply_mode = mode or "ask"
    ai_settings.save_settings(settings)
    add(service, DOOR, "make it 80 cm")
    use(monkeypatch, Model([answer((1, "set_opening", {"target": "O001", "width_m": 0.8}), (1, "done", "Measured.")), say("ok")]))
    service.queue.send()
    state = "applied" if mode else "proposed"
    assert status(service) == {1: state}
    assert ChatStore(service.project, LEVEL_ID).load()[-1]["text"] == f"1. {t('assistant.queue.status.' + state)}: Measured."


def test_only_the_clicked_object_counts_as_confirmed(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    marking = service.add_marking(7.0, 4.0, None)
    uid = service.queue.add([marking], "add a climbing wall")["uid"]
    custom = {**CLIMBING, "marking": marking["id"]}
    shelf = {"kind": "shelf", "size_m": [1.0, 0.15, 1.8], "marking": marking["id"], "box": EMPTY_BOX}
    use(monkeypatch, Model([answer((1, "add_custom_element", custom), (1, "question", "Place it?")), say("ok")]))
    service.queue.send()
    service.queue.confirm_place(uid)
    use(monkeypatch, Model([answer((1, "add_furniture", shelf), (1, "question", "Nothing there.")), say("ok")]))
    service.queue.send()
    item = by_number(service, 1)
    assert item["status"] == "question" and item["place"]["names"]["en"] == "Shelf" and item["allow_manual"] is False
    service.queue.choose(uid, True)  # sent again without pressing the button
    provider = use(monkeypatch, Model([answer((1, "add_furniture", {**shelf, "manual": True}), (1, "question", "Place it?")), say("ok")]))
    service.queue.send()
    assert "confirmed" not in provider.requests[0][-1].content
    assert status(service) == {1: "question"} and by_number(service, 1)["change"] is None
    service.queue.confirm_place(uid)  # now the shelf is what the button named
    use(monkeypatch, Model([answer((1, "add_furniture", {**shelf, "manual": True}), (1, "done", "")), say("ok")]))
    service.queue.send()
    assert status(service) == {1: "proposed"}


def _cut_tool_call() -> Exception:
    return map_http_error(500, json.dumps({"error": 'llama-server returned invalid tool call arguments for "section": '
                                                    "unexpected end of JSON input"}), {})


def test_a_tool_call_cut_off_by_the_server_is_an_output_limit(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    monkeypatch.setattr(queue_module.RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    provider = use(monkeypatch, Thinker([_cut_tool_call(), _steps(0, 2), say("ok"),  # helped by the larger limit
                                         _cut_tool_call(), _cut_tool_call(),  # not helped: only this packet fails
                                         _steps(4, 6), say("ok")]))
    report = service.queue.send()
    assert provider.limits == [4096, 16384, 4096, 4096, 16384, 4096, 4096]
    assert report.error is None and status(service) == {1: "proposed", 2: "failed", 3: "proposed"}
    assert OUTPUT_LIMIT in by_number(service, 2)["message"] and "16384" in by_number(service, 2)["message"]


def _turn(service: AssistantService, provider: Any, name: str, **kwargs: Any) -> TurnResult:
    settings = ai_settings.load_settings()
    settings.provider, settings.model = name, "fake-model"
    return agent_module.run_turn(project=service.project, level_id=LEVEL_ID, prompt="check", selection=[], settings=settings,
                                 creds={}, provider=provider, **kwargs)


def test_the_review_is_not_asked_again_with_a_larger_limit(service: AssistantService) -> None:
    provider = Thinker([CUT, CUT])
    result = _turn(service, provider, "ollama", review=True)
    assert provider.limits == [4096, 4096] and result.retried_fresh and result.error_kind == "context"
    error = _cut_tool_call()
    provider = Thinker([error])
    result = _turn(service, provider, "ollama", review=True)
    assert provider.limits == [4096] and (result.error, result.error_kind) == (str(error), "error")


def test_a_paid_turn_gets_one_larger_limit_also_after_a_fresh_start(service: AssistantService) -> None:
    provider = Thinker([CUT, calls(("list_elements", {})), ContextError("prompt is too long"), CUT, say("never asked")])
    result = _turn(service, provider, "openai")
    assert provider.limits == [4096, 16384, 4096, 4096]
    assert result.retried_fresh and result.error_kind == "output_limit"


@pytest.mark.parametrize("text, stops", [
    ("API Error: Claude's response exceeded the 32000 output token maximum. To configure this behavior, set the "
     "CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable.", False),
    ("API Error: 529 overloaded", True)])
def test_an_output_limit_of_the_claude_cli_fails_only_its_packet(service: AssistantService, monkeypatch: pytest.MonkeyPatch,
                                                                 text: str, stops: bool) -> None:
    from test_assistant_claude_code import ResultMessage, _provider

    three(service)
    service.queue.choose(by_number(service, 3)["uid"], False)
    monkeypatch.setattr(queue_module.RequestQueue, "_most_requests", staticmethod(lambda _settings: 1))
    done = [(item.name, dict(item.arguments)) for item in THREE_DONE[0].tool_calls[2:4]]
    claude, _record = _provider(monkeypatch, [{"text": text, "result": ResultMessage(result=text, is_error=True)},
                                              {"tools": done, "text": "ok", "result": ResultMessage(result="ok")}])
    use(monkeypatch, claude)
    report = service.queue.send()
    assert (report.error_kind == "error") is stops
    assert status(service) == {1: "draft" if stops else "failed", 2: "draft" if stops else "proposed", 3: "draft"}
    if not stops:
        assert OUTPUT_LIMIT in by_number(service, 1)["message"] and "32000" in by_number(service, 1)["message"]
