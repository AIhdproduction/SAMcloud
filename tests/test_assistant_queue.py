# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Collected change requests of the AI assistant (samcloud.assistant.request_queue): drafts, safe locations, packets, one
edit per request, dependencies, the eye view, accept / accept all / reject / undo, restart and limits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import CHAIR_BOX, EMPTY_BOX, LEVEL_ID
from samcloud.assistant import agent as agent_module
from samcloud.assistant import request_queue as queue_module
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.agent import TurnResult
from samcloud.assistant.history import History, HistoryError
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers.base import ChatMessage, ContextError, ModelInfo, RateLimited, ToolCall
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
        if name in ("done", "not_done", "question"):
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


def test_the_single_question_is_unchanged(service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> None:
    three(service)
    provider = use(monkeypatch, Model([call("set_opening", target="O001", width_m=0.8), say("done")]))
    result = service.ask("make it 80 cm", [DOOR])
    assert isinstance(result, TurnResult) and result.proposal is not None
    assert "request_result" not in provider.tools_seen[0]
    assert service.accept() and status(service)[1] == "draft"
    assert "request_id" not in History.load(service.project, LEVEL_ID).edits()[0]
