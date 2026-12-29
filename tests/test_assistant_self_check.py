# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Self-check improvements for chat and queue turns: vision evidence tools, wall alignment hints (in_line_with / kink),
concise working order rules, and one-shot server-side post-edit control with user-visible remaining findings."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from assistant_outdoor_synthetic import MANHOLE, make_outdoor_project
from assistant_synthetic import LEVEL_ID, _wall, make_plan
from samcloud.app.i18n import set_language, t
from samcloud.assistant import agent as agent_module
from samcloud.assistant import prompts
from samcloud.assistant import settings as ai_settings
from samcloud.assistant import splat_view
from samcloud.assistant.providers.base import ChatMessage
from samcloud.assistant.request_batch import RULES, check_request_changes, findings_message
from samcloud.assistant.selection import element_details
from samcloud.assistant.service import AssistantService
from samcloud.assistant.settings import AssistantSettings
from samcloud.assistant.tools import REVIEW_LEAN_DROP, ToolContext, ToolResult
from samcloud.bim.plan_model import PlanOpening
from test_assistant_agent import say
from test_assistant_queue import Model, WALL, add, answer, by_number, status
from test_assistant_service import config, project, service, use  # noqa: F401 - fixtures

_INDOOR_EVIDENCE = {"element_photos", "photos_at", "wall_continuation", "wall_behind", "splat_view"}
_OUTDOOR_EVIDENCE = {"element_photos", "splat_view"}
_PHOTO_TOOLS = {"element_photos", "photos_at", "splat_view"}


def _save_flags(**overrides: Any) -> None:
    ai_settings.save_settings(
        AssistantSettings(
            enabled=True,
            provider="openai",
            model="fake-model",
            cost_limit_request_usd=0.0,
            cost_limit_project_day_usd=0.0,
            privacy_ack_cloud=True,
            full_control=False,
            **overrides,
        )
    )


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
