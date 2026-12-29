# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Self-check improvements for chat and queue turns: vision evidence tools, wall alignment hints (in_line_with / kink),
concise working order rules, and one-shot server-side post-edit control with user-visible remaining findings."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_outdoor_synthetic import MANHOLE, make_outdoor_project
from assistant_synthetic import LEVEL_ID, _wall, make_plan
from samcloud.app.i18n import set_language, t
from samcloud.assistant import agent as agent_module
from samcloud.assistant import prompts
from samcloud.assistant import settings as ai_settings
from samcloud.assistant import splat_view
from samcloud.assistant import tool_budget as tool_budget_module
from samcloud.assistant.costs import CostLedger
from samcloud.assistant.providers.base import ChatMessage, ToolCall, Usage
from samcloud.assistant.request_batch import RULES, BatchItem, RequestBatch, check_request_changes, findings_message
from samcloud.assistant.selection import element_details
from samcloud.assistant.service import AssistantService
from samcloud.assistant.settings import AssistantSettings
from samcloud.assistant.tools import REVIEW_LEAN_DROP, ToolContext, ToolResult
from samcloud.bim.plan_model import PlanOpening
from test_assistant_agent import calls, say
from test_assistant_queue import DOOR, Model, TABLE, WALL, WINDOW, add, answer, by_number, status
from test_assistant_service import config, project, service, use  # noqa: F401 - fixtures

_INDOOR_EVIDENCE = {"element_photos", "photos_at", "wall_continuation", "wall_behind", "splat_view"}
_OUTDOOR_EVIDENCE = {"element_photos", "splat_view"}
_PHOTO_TOOLS = {"element_photos", "photos_at", "splat_view"}


def _save_flags(**overrides: Any) -> None:
    from samcloud.core import secretfile

    params: dict[str, Any] = {
        "enabled": True,
        "provider": "openai",
        "model": "fake-model",
        "cost_limit_request_usd": 0.0,
        "cost_limit_project_day_usd": 0.0,
        "privacy_ack_cloud": True,
        "full_control": False,
        **overrides,
    }
    path = ai_settings.save_settings(AssistantSettings(**params))
    extra = {
        key: value
        for key, value in overrides.items()
        if key not in ai_settings.USER_FIELDS and key != ai_settings.TEXT_ONLY_MARKER
    }
    if extra:
        data = dict(secretfile.read_yaml(path) or {})
        data.update(extra)
        secretfile.write_private_yaml(path, data)


def _tool_error(messages: list[ChatMessage], tool_name: str = "request_result") -> str | None:
    call_names = {
        tc.id: tc.name
        for msg in messages
        if msg.role == "assistant"
        for tc in msg.tool_calls
    }
    for msg in messages:
        if msg.role == "tool" and call_names.get(msg.tool_call_id or "") == tool_name:
            try:
                payload = json.loads(msg.content)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and "error" in payload:
                return str(payload["error"])
    return None


# --------------------------------------------------------------------------------------------- 1. evidence tools gating


def test_evidence_tools_present_for_vision_chat_and_queue(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(splat_view, "unavailable", lambda _project: "")

    chat_provider = use(monkeypatch, Model([say("checked")], images=True, window=200_000))
    service.ask("The partition wall looks wrong.", [WALL])
    assert _INDOOR_EVIDENCE <= set(chat_provider.tools_seen[0])

    add(service, WALL, "The partition wall should run straight.")
    queue_provider = use(
        monkeypatch,
        Model(
            [
                answer((1, "extend_wall", {"target": "W005", "start_m": -0.1}), (1, "done", "checked")),
                say("ok"),
            ],
            images=True,
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 1
    assert _INDOOR_EVIDENCE <= set(queue_provider.tools_seen[0])


def test_outdoor_evidence_tools_present_and_indoor_tools_excluded(
    tmp_path: Path,
    config: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outdoor_project = make_outdoor_project(tmp_path)
    monkeypatch.setattr(splat_view, "unavailable", lambda _project: "")
    svc = AssistantService(outdoor_project, "site")
    svc.discard()

    chat_provider = use(monkeypatch, Model([say("checked")], images=True, window=200_000))
    svc.ask("Check this manhole.", [{"type": "element", "kind": "manhole", "id": MANHOLE["id"]}])
    seen = set(chat_provider.tools_seen[0])
    assert _OUTDOOR_EVIDENCE <= seen
    assert not ({"wall_continuation", "wall_behind", "photos_at"} & seen)

    svc.queue.add([{"type": "element", "kind": "manhole", "id": MANHOLE["id"]}], "Check elevation.")
    queue_provider = use(
        monkeypatch,
        Model([answer((1, "answered", "checked photos and splat")), say("ok")], images=True, window=200_000),
    )
    report = svc.queue.send()
    assert report.sent == 1
    queue_seen = set(queue_provider.tools_seen[0])
    assert _OUTDOOR_EVIDENCE <= queue_seen
    assert not ({"wall_continuation", "wall_behind", "photos_at"} & queue_seen)


@pytest.mark.parametrize(
    ("mode", "save_kwargs", "images", "window"),
    [
        ("chat_photos_off", {"chat_photos": False}, True, 200_000),
        ("text_only", {"text_only": True, "text_only_set_by_user": True}, True, 200_000),
        ("no_vision", {}, False, 200_000),
        ("small_window", {}, True, 16384),
    ],
)
def test_evidence_tools_absent_when_photos_disabled_or_small_window(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    save_kwargs: dict[str, Any],
    images: bool,
    window: int,
) -> None:
    monkeypatch.setattr(splat_view, "unavailable", lambda _project: "")
    _save_flags(**save_kwargs)

    chat_provider = use(monkeypatch, Model([say("ok")], images=images, window=window))
    result = service.ask("Does this look right?", [WALL])
    assert result.error is None
    chat_seen = set(chat_provider.tools_seen[0])
    if mode == "small_window":
        assert not (_INDOOR_EVIDENCE & chat_seen)
        assert {"list_elements", "rotate_furniture"} <= chat_seen
    else:
        assert not (_PHOTO_TOOLS & chat_seen)

    add(service, WALL, "Check this wall.")
    queue_provider = use(
        monkeypatch,
        Model([answer((1, "answered", "checked without images")), say("ok")], images=images, window=window),
    )
    report = service.queue.send()
    assert report.sent == 1
    queue_seen = set(queue_provider.tools_seen[0])
    if mode == "small_window":
        assert not (_INDOOR_EVIDENCE & queue_seen)
        assert {"list_elements", "rotate_furniture"} <= queue_seen
        full_chat = {
            spec.name
            for spec in agent_module.turn_tools(
                service._work_domain(), "full", images_allowed=True, review=False, window=window, project=service.project
            )[0]
        }
        assert {"list_elements", "split_room", "merge_rooms"} <= full_chat
        assert not (_INDOOR_EVIDENCE & full_chat)
        full_review = {
            spec.name
            for spec in agent_module.turn_tools(
                service._work_domain(), "full", images_allowed=True, review=True, window=window, project=service.project
            )[0]
        }
        assert not (REVIEW_LEAN_DROP & full_review)
    else:
        assert not (_PHOTO_TOOLS & queue_seen)


def test_splat_view_absent_when_splat_unavailable(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(splat_view, "unavailable", lambda _project: "no gaussian splat")

    chat_provider = use(monkeypatch, Model([say("ok")], images=True, window=200_000))
    service.ask("Inspect the wall.", [WALL])
    chat_seen = set(chat_provider.tools_seen[0])
    assert "splat_view" not in chat_seen
    assert {"element_photos", "photos_at", "wall_continuation", "wall_behind"} <= chat_seen


def test_no_images_returned_when_images_disallowed_and_photo_budget_tracked(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from samcloud.assistant.review_learning import ExtraTool
    from samcloud.assistant.providers.base import ToolCall, ToolSpec

    fake_png = b"\x89PNG\r\n\x1a\nfake"
    spec = ToolSpec("fake_photo_probe", "Test photo probe.", {"type": "object", "properties": {}})
    extra = {"fake_photo_probe": ExtraTool(spec, lambda _ctx, _call: ToolResult('{"images_sent":["a","b","c"]}', [fake_png] * 3))}

    ctx_off = ToolContext.for_project(service.project, LEVEL_ID, make_plan(), images_allowed=False)
    blocked = agent_module._dispatch_call(ctx_off, ToolCall("c1", "fake_photo_probe", {}), extra)
    assert blocked.images == []

    ctx_on = ToolContext.for_project(service.project, LEVEL_ID, make_plan(), images_allowed=True)
    ctx_on.stats["images"] = 22  # default per-turn limit is 24 -> 2 left
    budgeted = agent_module._dispatch_call(ctx_on, ToolCall("c2", "fake_photo_probe", {}), extra)
    assert len(budgeted.images) == 2
    assert ctx_on.stats["images"] == 24
    assert json.loads(budgeted.content)["images_omitted"] == 1


# ------------------------------------------------------------------------------------ 2. element_details wall alignment


def test_element_details_in_line_with_and_kink_three_walls() -> None:
    plan = make_plan()
    w1 = _wall("W101", (0.0, 0.0), (3.0, 0.0), 0.30, "exterior")
    w2 = _wall("W102", (3.0, 0.0), (5.0, 0.28), 0.30, "exterior")  # ~8.0 deg skew connecting W101 to W103 band
    w3 = _wall("W103", (5.0, 0.0), (8.0, 0.0), 0.30, "exterior")
    w_far = _wall("W104", (11.5, 0.0), (14.0, 0.0), 0.30, "exterior")  # gap 3.5 m > 3 m
    w_offset = _wall("W105", (-2.5, 0.12), (-0.5, 0.12), 0.20, "exterior")  # lateral offset 0.12 m > 0.05 m
    w_interior = _wall("W106", (0.0, 0.0), (2.0, 0.50), 0.20, "interior")  # touches W101 at ~14 deg, different chain
    plan.walls = [w1, w2, w3, w_far, w_offset, w_interior]
    snapshot_before = json.dumps(plan.to_dict(), sort_keys=True)

    d1 = element_details(plan, "W101")
    assert d1["in_line_with"] == [{"id": "W103", "gap_m": 2.0}]
    assert d1["kink"] == [{"id": "W102", "angle_deg": 8.0}]

    d2 = element_details(plan, "W102")
    assert d2["in_line_with"] == []
    assert d2["kink"] == [{"id": "W101", "angle_deg": 8.0}, {"id": "W103", "angle_deg": 8.0}]

    d3 = element_details(plan, "W103")
    assert d3["in_line_with"] == [{"id": "W101", "gap_m": 2.0}]
    assert d3["kink"] == [{"id": "W102", "angle_deg": 8.0}]

    assert json.dumps(plan.to_dict(), sort_keys=True) == snapshot_before


# --------------------------------------------------------------------------------------------- 3. working order rules


def test_working_order_rules_word_count_and_injection(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for lang in ("en", "de"):
        assert len(prompts.WORKING_ORDER[lang].split()) <= 110
        assert prompts.working_order(lang) == prompts.WORKING_ORDER[lang]
        assert prompts.WORKING_ORDER[lang] not in prompts.system_prompt(lang)

    assert prompts.WORKING_ORDER["en"] in RULES

    try:
        for lang in ("en", "de"):
            set_language(lang)
            provider = use(monkeypatch, Model([say("ok")], images=False, window=200_000))
            service.ask("Inspect wall W005.", [WALL])
            system_text = provider.requests[0][0].content
            assert prompts.WORKING_ORDER[lang] in system_text
    finally:
        set_language("en")


# ------------------------------------------------------------------------------------- 4. post-request control & messages


def test_control_feedback_once_then_fixed_clears_message(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add(service, WALL, "Shorten W005 at the south end by 30 cm and check.")
    observed_check: list[str] = []

    def step_fix(messages: list[ChatMessage]) -> ChatMessage:
        err = _tool_error(messages)
        assert err is not None and err.startswith("check:") and "fix it or say why it is right" in err
        observed_check.append(err)
        return answer(
            (1, "extend_wall", {"target": "W005", "start_m": 0.2}),
            (1, "done", "closed wall gap after control"),
        )

    use(
        monkeypatch,
        Model(
            [
                answer((1, "extend_wall", {"target": "W005", "start_m": -0.3}), (1, "done", "shortened wall")),
                step_fix,
                say("done"),
            ],
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 1
    assert len(observed_check) == 1
    item = by_number(service, 1)
    assert status(service)[1] == "proposed"
    assert item["message"] == ""


@pytest.mark.parametrize("lang", ["en", "de"])
def test_control_feedback_once_then_accepted_keeps_change_and_shows_remaining_finding(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
) -> None:
    set_language(lang)
    try:
        add(service, WALL, "Shorten W005 at the south end by 30 cm.")
        checks: list[str] = []

        def confirm_anyway(messages: list[ChatMessage]) -> ChatMessage:
            err = _tool_error(messages)
            assert err is not None and err.startswith("check:")
            checks.append(err)
            return answer((1, "done", "gap matches on-site doorway"))

        use(
            monkeypatch,
            Model(
                [
                    answer((1, "extend_wall", {"target": "W005", "start_m": -0.3}), (1, "done", "shortened wall")),
                    confirm_anyway,
                    say("done"),
                ],
                window=200_000,
            ),
        )
        report = service.queue.send()
        assert report.sent == 1
        assert len(checks) == 1
        item = by_number(service, 1)
        assert item["status"] == "proposed"
        assert "W005" in item["message"] and "W001" in item["message"]
        expected = findings_message(
            [{"key": "check_wall_gap", "params": {"wall": "W005", "other": "W001", "gap_m": "0.15"}}]
        )
        assert item["message"] == expected
        assert t("assistant.queue.check_remaining", details="x").split("x")[0].strip() in item["message"]
    finally:
        set_language("en")


def test_clean_edit_gives_no_control_feedback(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add(service, WALL, "Trim W005 by 10 cm at start.")
    provider = use(
        monkeypatch,
        Model(
            [
                answer((1, "extend_wall", {"target": "W005", "start_m": -0.1}), (1, "done", "trimmed inside junction")),
                say("done"),
            ],
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 1
    assert len(provider.requests) == 2
    assert _tool_error(provider.requests[1]) is None
    item = by_number(service, 1)
    assert item["status"] == "proposed"
    assert item["message"] == ""


def test_check_request_changes_detects_overlap_room_gap_and_opening_outside() -> None:
    base = make_plan()

    overlap_plan = copy.deepcopy(base)
    overlap_plan.walls.append(_wall("W006", (4.05, 0.5), (4.05, 4.5), 0.20, "interior"))
    overlap_findings = check_request_changes(base, overlap_plan, {("wall", "W006")})
    assert any(row["key"] == "check_wall_overlap" and {row["params"]["wall"], row["params"]["other"]} == {"W005", "W006"}
               for row in overlap_findings)

    room_plan = copy.deepcopy(base)
    room_plan.walls = [_wall("W005", (4.2, 0.0), (4.2, 5.0), 0.20, "interior") if w.id == "W005" else w
                       for w in room_plan.walls]
    room_findings = check_request_changes(base, room_plan, {("wall", "W005")})
    assert any(row["key"] == "check_room_gap" and row["params"]["room"] == "R001" for row in room_findings)

    opening_plan = copy.deepcopy(base)
    opening_plan.openings = [
        PlanOpening("O001", "door", [4.0, 5.4], 0.9, 1.5707963, 0.20, host_wall_id="W005", hinge_side="left",
                    swing_side=1, leaf_detected=True, sill_m=0.0, head_m=2.05, evidence="synthetic")
        if o.id == "O001" else o for o in opening_plan.openings
    ]
    opening_findings = check_request_changes(base, opening_plan, {("opening", "O001")})
    assert any(row["key"] == "check_opening_outside" and row["params"]["opening"] == "O001" for row in opening_findings)


# ----------------------------------------------------------------------------------- 5. explore/edit budget & reporting


_NO_MORE_LOOKING_HINT = "No more looking: make the edits now and report every request with request_result."


@pytest.mark.parametrize("agentic", [False, True])
def test_explore_limit_reached_allows_edits_and_request_result(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    agentic: bool,
) -> None:
    monkeypatch.setattr(splat_view, "unavailable", lambda _project: "")
    _save_flags(max_tool_calls=2)
    add(service, WALL, "Shorten W005 at the start by 10 cm.")

    if not agentic:
        def after_refusal(messages: list[ChatMessage]) -> ChatMessage:
            err = _tool_error(messages, "list_elements")
            assert err is not None
            tool_msgs = [m for m in messages if m.role == "tool"]
            assert any(_NO_MORE_LOOKING_HINT in m.content for m in tool_msgs)
            assert messages[-1].role == "user" and _NO_MORE_LOOKING_HINT in messages[-1].content
            return answer(
                (1, "extend_wall", {"target": "W005", "start_m": -0.1}),
                (1, "done", "trimmed after explore limit"),
            )

        use(
            monkeypatch,
            Model(
                [
                    calls(("element_photos", {"element_id": "W005"}), ("splat_view", {"element_id": "W005"})),
                    calls(("list_elements", {})),
                    after_refusal,
                    say("done"),
                ],
                images=True,
                window=200_000,
            ),
        )
    else:
        class Agentic(Model):
            agentic = True

            def run_agent(self, _system: str, _prompt: str, _tools: Any, handler: Any, *, followup: Any, **_kwargs: Any) -> Any:
                handler(ToolCall("c1", "element_photos", {"element_id": "W005"}))
                handler(ToolCall("c2", "splat_view", {"element_id": "W005"}))
                refused_text, is_err = handler(ToolCall("c3", "list_elements", {}))
                assert is_err is True and json.loads(refused_text)["hint"] == _NO_MORE_LOOKING_HINT
                _edit_text, edit_err = handler(ToolCall("c4", "extend_wall", {"request": 1, "target": "W005", "start_m": -0.1}))
                assert edit_err is False
                res_text, res_err = handler(ToolCall("c5", "request_result", {"request": 1, "status": "done", "reason": "trimmed"}))
                assert res_err is False and json.loads(res_text)["ok"] is True
                assert followup("done") is None
                return SimpleNamespace(text="done", usage=Usage(10, 10), num_turns=3, session_id="s")

        use(monkeypatch, Agentic([], images=True, window=200_000))

    report = service.queue.send()
    assert report.sent == 1 and report.error is None
    assert status(service) == {1: "proposed"}
    assert by_number(service, 1)["message"] == ""


def test_request_result_never_refused_even_when_edit_pool_exhausted(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_flags(max_tool_calls=1, review_edit_reserve_calls=1)
    add(service, WALL, "Shorten W005 at the start by 10 cm.")

    def after_both_exhausted(messages: list[ChatMessage]) -> ChatMessage:
        assert _tool_error(messages, "extend_wall") is not None
        return answer((1, "done", "reported despite empty edit pool"))

    use(
        monkeypatch,
        Model(
            [
                calls(("list_elements", {})),
                calls(("list_elements", {})),
                answer((1, "extend_wall", {"target": "W005", "start_m": -0.1})),
                answer((1, "extend_wall", {"target": "W005", "start_m": -0.05})),
                after_both_exhausted,
                say("done"),
            ],
            images=True,
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 1 and report.error is None
    assert status(service) == {1: "proposed"}
    assert by_number(service, 1)["message"] == ""


@pytest.mark.parametrize("agentic", [False, True])
def test_unreported_requests_asked_once_and_end_as_done(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    agentic: bool,
) -> None:
    add(service, DOOR, "make it 80 cm")
    add(service, WINDOW, "sill at 1 m")

    if not agentic:
        def report_both(messages: list[ChatMessage]) -> ChatMessage:
            prompt_text = messages[-1].content
            assert messages[-1].role == "user"
            assert "request_result" in prompt_text and "1" in prompt_text and "2" in prompt_text
            return answer((1, "done", "widened"), (2, "done", "raised sill"))

        provider = use(
            monkeypatch,
            Model(
                [
                    answer((1, "set_opening", {"target": "O001", "width_m": 0.8}), (2, "set_opening", {"target": "O002", "sill_m": 1.0})),
                    say("edited both"),
                    report_both,
                    say("all reported"),
                ],
                window=200_000,
            ),
        )
        report = service.queue.send()
        assert len(provider.requests) == 4
    else:
        class Agentic(Model):
            agentic = True

            def run_agent(self, _system: str, _prompt: str, _tools: Any, handler: Any, *, followup: Any, **_kwargs: Any) -> Any:
                handler(ToolCall("c1", "set_opening", {"request": 1, "target": "O001", "width_m": 0.8}))
                handler(ToolCall("c2", "set_opening", {"request": 2, "target": "O002", "sill_m": 1.0}))
                msg = followup("edited both")
                assert msg is not None and "request_result" in msg and "1" in msg and "2" in msg
                handler(ToolCall("c3", "request_result", {"request": 1, "status": "done", "reason": "widened"}))
                handler(ToolCall("c4", "request_result", {"request": 2, "status": "done", "reason": "raised sill"}))
                assert followup("all reported") is None
                return SimpleNamespace(text="all reported", usage=Usage(10, 10), num_turns=2, session_id="s")

        use(monkeypatch, Agentic([], window=200_000))
        report = service.queue.send()

    assert report.sent == 2 and report.error is None
    assert status(service) == {1: "proposed", 2: "proposed"}
    assert by_number(service, 1)["message"] == ""
    assert by_number(service, 2)["message"] == ""


@pytest.mark.parametrize("agentic", [False, True])
def test_unreported_asked_at_most_once_and_keeps_fallback_plus_separate_check(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    agentic: bool,
) -> None:
    add(service, WALL, "Shorten W005 at the south end by 30 cm.")

    if not agentic:
        provider = use(
            monkeypatch,
            Model(
                [
                    answer((1, "extend_wall", {"target": "W005", "start_m": -0.3})),
                    say("edited"),
                    say("still not reporting"),
                ],
                window=200_000,
            ),
        )
        report = service.queue.send()
        assert len(provider.requests) == 3
    else:
        class Agentic(Model):
            agentic = True

            def run_agent(self, _system: str, _prompt: str, _tools: Any, handler: Any, *, followup: Any, **_kwargs: Any) -> Any:
                handler(ToolCall("c1", "extend_wall", {"request": 1, "target": "W005", "start_m": -0.3}))
                msg1 = followup("edited")
                assert msg1 is not None and "1" in msg1 and "request_result" in msg1
                assert followup("still not reporting") is None
                return SimpleNamespace(text="still not reporting", usage=Usage(10, 10), num_turns=2, session_id="s")

        use(monkeypatch, Agentic([], window=200_000))
        report = service.queue.send()

    assert report.sent == 1 and report.error is None
    assert status(service) == {1: "proposed"}
    expected_finding = findings_message(
        [{"key": "check_wall_gap", "params": {"wall": "W005", "other": "W001", "gap_m": "0.15"}}]
    )
    assert by_number(service, 1)["message"] == f"{t('assistant.queue.not_confirmed')}\n{expected_finding}"


@pytest.mark.parametrize("limit_kind", ["cost", "time"])
def test_unreported_skips_followup_when_cost_or_time_limit_reached(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    limit_kind: str,
) -> None:
    add(service, DOOR, "make it 80 cm")
    clock = [100.0]

    if limit_kind == "cost":
        _save_flags(cost_limit_request_usd=1.0, cost_limit_project_day_usd=0.05)

        def spend_rest(_messages: list[ChatMessage]) -> ChatMessage:
            CostLedger(service.project).add(0.05)
            return say("edited")

        provider = use(
            monkeypatch,
            Model(
                [answer((1, "set_opening", {"target": "O001", "width_m": 0.8})), spend_rest],
                price=(1.0, 2.0),
                window=200_000,
            ),
        )
    else:
        _save_flags(request_timeout_s=0.01)
        monkeypatch.setattr(agent_module.time, "monotonic", lambda: clock[0])

        def advance_clock(_messages: list[ChatMessage]) -> ChatMessage:
            clock[0] += 1.0  # exceeds 0.01 * AGENT_TIMEOUT_FACTOR (0.05 s)
            return say("edited")

        provider = use(
            monkeypatch,
            Model(
                [answer((1, "set_opening", {"target": "O001", "width_m": 0.8})), advance_clock],
                window=200_000,
            ),
        )

    report = service.queue.send()
    assert report.error is None and report.sent == 1
    assert len(provider.requests) == 2  # never asked a third time
    assert status(service) == {1: "proposed"}
    assert by_number(service, 1)["message"] == t("assistant.queue.not_confirmed")


def test_queue_budget_grows_with_number_of_requests(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_flags(max_tool_calls=4)
    settings = ai_settings.load_settings()

    def run_with_items(count: int) -> agent_module.TurnResult:
        items = [BatchItem(i + 1, f"req {i + 1}", "Door O001", DOOR) for i in range(count)]
        batch = RequestBatch(items)
        return agent_module.run_turn(
            project=service.project,
            level_id=LEVEL_ID,
            prompt="requests",
            selection=[DOOR],
            settings=settings,
            creds={},
            provider=Model([say("ok")], images=True, window=200_000),
            requests=batch,
        )

    assert run_with_items(1).tool_budget["limits"]["explore"] == 4
    assert run_with_items(2).tool_budget["limits"]["explore"] == 16
    assert run_with_items(3).tool_budget["limits"]["explore"] == 28
    assert run_with_items(25).tool_budget["limits"]["explore"] == tool_budget_module.ABSOLUTE_MAX_CALLS

    # RequestQueue.send() must not double-count base + 12 when passing settings to run_turn
    add(service, DOOR, "make it 80 cm")
    add(service, TABLE, "move it 30 cm")
    use(
        monkeypatch,
        Model(
            [
                *[calls(("list_elements", {})) for _ in range(6)],
                answer(
                    (1, "set_opening", {"target": "O001", "width_m": 0.8}),
                    (1, "done", ""),
                    (2, "move_furniture", {"target": "F001", "dx_m": 0.3, "dy_m": 0.0}),
                    (2, "done", ""),
                ),
                say("done"),
            ],
            images=True,
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 2 and status(service) == {1: "proposed", 2: "proposed"}


def test_chat_turn_without_requests_keeps_looking_limit(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(splat_view, "unavailable", lambda _project: "")
    _save_flags(max_tool_calls=3)

    # With evidence tools: explore limit stays at base (3), refusal hints cleanly, edits still work
    def edit_after_refusal(messages: list[ChatMessage]) -> ChatMessage:
        assert _tool_error(messages, "element_details") is not None
        return calls(("extend_wall", {"target": "W005", "start_m": -0.1}))

    provider = use(
        monkeypatch,
        Model(
            [
                calls(("element_photos", {"element_id": "W005"}), ("splat_view", {"element_id": "W005"}), ("list_elements", {})),
                calls(("element_details", {"id": "W005"})),
                edit_after_refusal,
                say("proposal ready"),
            ],
            images=True,
            window=200_000,
        ),
    )
    result = service.ask("Shorten W005 at the start by 10 cm.", [WALL])
    assert result.error is None and result.proposal is not None
    assert result.tool_budget["limits"]["explore"] == 3
    assert len(provider.requests) == 4

    # Without evidence tools: keeps exact max_tool_calls cap
    blind = use(
        monkeypatch,
        Model([calls(("list_elements", {}))] * 5, images=False, window=200_000),
    )
    stopped = service.ask("List everything.", [WALL])
    assert stopped.error_kind == "too_many_tools" and "3" in (stopped.error or "")
    assert len(blind.requests) == 4
