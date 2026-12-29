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
from samcloud.assistant.qa import QaResult
from samcloud.assistant.request_batch import (
    RULES,
    BatchItem,
    RequestBatch,
    check_request_changes,
    findings_message,
    qa_findings_message,
)
from samcloud.assistant.selection import element_details
from samcloud.assistant.service import AssistantService
from samcloud.assistant.settings import AssistantSettings
from samcloud.assistant.tools import REVIEW_LEAN_DROP, ToolContext, ToolResult
from samcloud.bim.plan_model import PlanOpening, load_plan_model, save_plan_model
from test_assistant_agent import calls, say
from test_assistant_queue import CHAIR, DOOR, Model, TABLE, WALL, WINDOW, add, answer, by_number, status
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
    assert "Room outlines follow the walls by themselves when the change is accepted." in prompts.WORKING_ORDER["en"]
    assert "Room outlines follow the walls by themselves when the change is accepted." in RULES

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
    room_plan.walls = [_wall("W005", (4.08, 0.0), (4.08, 5.0), 0.20, "interior") if w.id == "W005" else w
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


def test_straightened_wall_with_closable_room_strip_has_no_finding_and_no_extra_round(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = load_plan_model(service.plan_path)
    plan.walls = [
        *[w for w in plan.walls if w.id != "W005"],
        _wall("W005", (4.0, 0.0), (4.0, 3.0), 0.20, "interior"),
        _wall("W006", (3.82, 3.0), (3.82, 5.0), 0.20, "interior"),
    ]
    plan.openings = [
        PlanOpening(
            "O001", "door", [4.0, 1.5], 0.9, 1.5707963, 0.20,
            host_wall_id="W005", hinge_side="left", swing_side=1,
            leaf_detected=True, sill_m=0.0, head_m=2.05, evidence="synthetic",
        )
        if o.id == "O001" else o
        for o in plan.openings
    ]
    plan.rooms[0].polygon = {
        "exterior": [[0.15, 0.15], [3.9, 0.15], [3.9, 3.0], [3.72, 3.0], [3.72, 4.85], [0.15, 4.85]],
        "holes": [],
    }
    plan.rooms[0].area_m2 = 3.75 * 4.7 - 0.18 * 1.85
    save_plan_model(plan, service.plan_path.parent)

    add(service, {"type": "element", "kind": "wall", "id": "W005"}, "Wall goes straight on.")
    provider = use(
        monkeypatch,
        Model(
            [
                answer(
                    (1, "delete_wall", {"target": "W006"}),
                    (1, "extend_wall", {"target": "W005", "end_m": 2.0}),
                    (1, "done", "removed offset piece and extended wall straight on"),
                ),
                say("done"),
            ],
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 1 and report.error is None
    assert len(provider.requests) == 2
    assert _tool_error(provider.requests[1]) is None
    item = by_number(service, 1)
    assert item["status"] == "proposed"
    assert item["message"] == ""
    # Proposal itself stays unmutated; accepting closes the room strip onto the straightened wall.
    assert service.queue.view().proposals[item["uid"]].plan.rooms[0].area_m2 == pytest.approx(17.292, abs=0.01)
    service.queue.accept(item["uid"], confirmed=True)
    assert service.model().rooms[0].area_m2 == pytest.approx(3.75 * 4.7, abs=0.01)


def test_unclosable_room_gap_keeps_finding_and_respects_user_owned_room() -> None:
    base = make_plan()
    base.rooms[1].polygon = {"exterior": [[4.5, 0.15], [7.85, 0.15], [7.85, 4.85], [4.5, 4.85]], "holes": []}
    base.rooms[1].area_m2 = 3.35 * 4.7

    after_unclosable = copy.deepcopy(base)
    after_unclosable.walls = [
        *[_wall("W005", (4.0, 0.0), (4.0, 3.0), 0.20, "interior") if w.id == "W005" else w for w in after_unclosable.walls],
        _wall("W006", (4.4, 3.0), (4.4, 5.0), 0.20, "interior"),
        _wall("W007", (4.0, 3.0), (4.4, 3.0), 0.20, "interior"),
    ]
    findings = check_request_changes(base, after_unclosable, {("wall", "W005"), ("wall", "W006"), ("wall", "W007")})
    assert any(row["key"] == "check_room_gap_area" and row["params"]["room"] == "R001" for row in findings)

    # A user-drawn room keeps its outline (finding stays); an AI-review polygon does not block closing.
    std = make_plan()
    moved = copy.deepcopy(std)
    moved.walls = [_wall("W005", (4.2, 0.0), (4.2, 5.0), 0.20, "interior") if w.id == "W005" else w for w in moved.walls]
    moved.openings[0].center = [4.2, 2.5]
    moved.rooms[1].polygon = {"exterior": [[4.3, 0.15], [7.85, 0.15], [7.85, 4.85], [4.3, 4.85]], "holes": []}
    moved.rooms[1].area_m2 = 3.55 * 4.7
    moved.rooms[1].label_point = [6.075, 2.5]
    outline = std.rooms[0].polygon["exterior"]
    user_findings = check_request_changes(
        std, moved, {("wall", "W005")},
        edits=[{"ops": [{"op": "set_room_polygon", "params": {"outline": outline}}]}],
    )
    assert any(row["key"] == "check_room_gap" and row["params"]["room"] == "R001" for row in user_findings)
    auto_findings = check_request_changes(
        std, moved, {("wall", "W005")},
        edits=[{"source": "ai_review", "ops": [{"op": "set_room_polygon", "params": {"outline": outline}}]}],
    )
    assert not any(row["key"] in ("check_room_gap", "check_room_gap_area") for row in auto_findings)


def test_wall_tip_moved_away_while_another_wall_closes_room_has_no_finding() -> None:
    before = make_plan()
    before.walls = [
        *[_wall("W005", (4.0, 0.0), (4.0, 4.7), 0.20, "interior") if w.id == "W005" else w for w in before.walls],
        _wall("W006", (4.0, 4.7), (4.0, 5.0), 0.20, "interior"),
    ]

    closed = copy.deepcopy(before)
    closed.walls = [
        _wall("W005", (4.0, 0.0), (4.0, 5.0), 0.20, "interior") if w.id == "W005"
        else (_wall("W006", (4.0, 5.1), (4.0, 5.5), 0.20, "interior") if w.id == "W006" else w)
        for w in closed.walls
    ]
    findings = check_request_changes(before, closed, {("wall", "W005"), ("wall", "W006")})
    assert not any(row["key"] in ("check_room_gap", "check_room_gap_area") for row in findings)

    # Without the closing wall (and user-drawn room so closing does not fill the corner), the finding stays.
    open_plan = copy.deepcopy(before)
    open_plan.walls = [_wall("W006", (4.0, 5.1), (4.0, 5.5), 0.20, "interior") if w.id == "W006" else w for w in open_plan.walls]
    open_findings = check_request_changes(
        before, open_plan, {("wall", "W006")},
        extra_ops=[{"op": "set_room_polygon", "params": {"outline": before.rooms[0].polygon["exterior"]}}],
    )
    assert any(row["key"] == "check_room_gap" and row["params"]["room"] == "R001" for row in open_findings)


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


# ----------------------------------------------------------------------------------- 6. plan QA in RequestBatch & salvage


def _add_wall_w006(service: AssistantService) -> dict[str, Any]:
    plan = load_plan_model(service.plan_path)
    plan.walls.append(_wall("W006", (2.68, 2.0), (2.68, 0.40), 0.20, "interior"))
    save_plan_model(plan, service.plan_path.parent)
    return {"type": "element", "kind": "wall", "id": "W006"}


def _window_overlap_m(plan: Any, window_id: str = "O002") -> tuple[str, float] | None:
    from shapely.geometry import Polygon

    from samcloud.assistant.edits import find_element, wall_band

    found = find_element(plan, window_id)
    if found is None:
        return None
    opening = found[1]
    upm = float(plan.units_per_metre or 1.0)
    cx, cy = float(opening.center[0]) / upm, float(opening.center[1]) / upm
    hw = float(opening.width_m) / 2.0
    ht = float(opening.wall_thickness_m) / 2.0
    span = Polygon([(cx - hw, cy - ht), (cx + hw, cy - ht), (cx + hw, cy + ht), (cx - hw, cy + ht)])
    for wall in plan.walls:
        if wall.id == opening.host_wall_id:
            continue
        band = wall_band(wall, upm)
        if not band.intersects(span):
            continue
        inter = band.intersection(span)
        if inter.area <= 1e-5:
            continue
        x0, _y0, x1, _y1 = inter.bounds
        depth = min((cx + hw) - x0, x1 - (cx - hw))
        if depth > 0.005:
            return wall.id, round(float(depth), 4)
    return None


def _patch_window_qa(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls_count = [0]

    def qa(_domain: Any, proposal: Any, _base: Any, _work_dir: Path) -> QaResult:
        calls_count[0] += 1
        hit = _window_overlap_m(proposal.plan)
        if hit is not None:
            wall_id, overlap_m = hit
            finding = {
                "check": "opening_span",
                "subject": f"window|O002|{wall_id}",
                "detail": {"overlap_m": overlap_m},
            }
            return QaResult(False, [finding], [finding], None)
        return QaResult(True, [], [], None)

    monkeypatch.setattr(agent_module, "_domain_qa", qa)
    return calls_count


def test_qa_overshoot_window_sent_back_and_corrected_ends_proposed(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w006 = _add_wall_w006(service)
    qa_calls = _patch_window_qa(monkeypatch)
    add(service, w006, "Extend W006 straight to the facade.")
    seen_errors: list[str] = []

    def fix_overshoot(messages: list[ChatMessage]) -> ChatMessage:
        err = _tool_error(messages)
        assert err is not None
        assert "O002" in err and "W006" in err and "2 cm" in err
        assert "This would discard the request. Correct it (for example shorten the wall by the overlap) and report again." in err
        seen_errors.append(err)
        return answer(
            (1, "extend_wall", {"target": "W006", "end_m": -0.25}),
            (1, "done", "shortened wall to clear window O002"),
        )

    use(
        monkeypatch,
        Model(
            [
                answer((1, "extend_wall", {"target": "W006", "end_m": 0.40}), (1, "done", "extended to facade")),
                fix_overshoot,
                say("done"),
            ],
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 1 and report.error is None
    assert len(seen_errors) == 1
    assert qa_calls[0] == 3  # 1st check (fail), 2nd check (pass), 3rd in _separate (pass)
    assert status(service) == {1: "proposed"}
    assert by_number(service, 1)["message"] == ""


@pytest.mark.parametrize("lang", ["de", "en"])
def test_qa_ignored_proposes_prefix_without_last_op_and_explains(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
) -> None:
    set_language(lang)
    try:
        w006 = _add_wall_w006(service)
        _patch_window_qa(monkeypatch)
        add(service, w006, "Trim W005 and extend W006.")

        use(
            monkeypatch,
            Model(
                [
                    answer(
                        (1, "extend_wall", {"target": "W005", "start_m": -0.1}),
                        (1, "extend_wall", {"target": "W006", "end_m": 0.40}),
                        (1, "done", "extended"),
                    ),
                    say("done"),
                ],
                window=200_000,
            ),
        )
        report = service.queue.send()
        assert report.sent == 1 and report.error is None
        item = by_number(service, 1)
        assert item["status"] == "proposed"
        assert len(item["change"]["ops"]) == 1
        assert item["change"]["ops"][0]["target"] == "W005"
        expected_reason = qa_findings_message(
            [{"check": "opening_span", "subject": "window|O002|W006", "detail": {"overlap_m": 0.02}}]
        )
        assert item["message"] == t("assistant.queue.partial_proposal", reason=expected_reason)
        assert "opening_span" not in item["message"]
        assert "{" not in item["message"]
    finally:
        set_language("en")


def test_qa_prefix_drops_created_element_and_dependents_get_builds_on_failed(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_window_qa(monkeypatch)
    original_qa = agent_module._domain_qa

    def qa(domain: Any, proposal: Any, base: Any, work_dir: Path) -> QaResult:
        if any(op.op == "add_furniture" for op in proposal.ops):
            finding = {"check": "opening_span", "subject": "window|O002|W005", "detail": {"overlap_m": 0.02}}
            return QaResult(False, [finding], [finding], None)
        return original_qa(domain, proposal, base, work_dir)

    monkeypatch.setattr(agent_module, "_domain_qa", qa)
    add(service, WALL, "Trim W005 and add chair.")
    add(service, {"type": "point", "x": 5.5, "y": 2.3}, "Rotate the added chair.")
    use(
        monkeypatch,
        Model(
            [
                answer(
                    (1, "extend_wall", {"target": "W005", "start_m": -0.1}),
                    (1, "add_furniture", {"box": CHAIR, "kind": "chair"}),
                    (1, "done", "edited"),
                    (2, "rotate_furniture", {"target": "F002", "angle_deg": 45}),
                    (2, "done", "rotated"),
                ),
                say("done"),
                say("noted"),
            ],
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.error is None
    assert status(service) == {1: "proposed", 2: "failed"}
    assert len(by_number(service, 1)["change"]["ops"]) == 1
    assert by_number(service, 2)["message"] == t("assistant.queue.builds_on_failed", number=1)


@pytest.mark.parametrize("lang", ["de", "en"])
def test_qa_no_passing_prefix_fails_with_plain_sentence(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
) -> None:
    set_language(lang)
    try:
        w006 = _add_wall_w006(service)
        _patch_window_qa(monkeypatch)
        add(service, w006, "Extend W006 to the facade.")
        use(
            monkeypatch,
            Model(
                [
                    answer((1, "extend_wall", {"target": "W006", "end_m": 0.40}), (1, "done", "extended")),
                    say("done"),
                    say("cannot fix"),
                ],
                window=200_000,
            ),
        )
        report = service.queue.send()
        assert report.sent == 1 and report.error is None
        item = by_number(service, 1)
        assert item["status"] == "failed"
        assert "O002" in item["message"] and "W006" in item["message"] and "2 cm" in item["message"]
        assert "opening_span" not in item["message"] and "{" not in item["message"]
        if lang == "de":
            assert item["message"] == "Fenster O002 würde 2 cm von Wand W006 verdeckt."
        else:
            assert item["message"] == "Window O002 would be covered by wall W006 by 2 cm."
    finally:
        set_language("en")


def test_qa_clean_request_adds_no_extra_round_and_noop_skips_qa_and_state_cached(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Clean request with real run_qa adds no extra model round
    add(service, WALL, "Trim W005 by 10 cm at start.")
    provider = use(
        monkeypatch,
        Model(
            [
                answer((1, "extend_wall", {"target": "W005", "start_m": -0.1}), (1, "done", "trimmed")),
                say("done"),
            ],
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.sent == 1 and len(provider.requests) == 2
    assert status(service) == {1: "proposed"} and by_number(service, 1)["message"] == ""

    # 2. No-op edit does not trigger _domain_qa at request_result "done"
    qa_calls = _patch_window_qa(monkeypatch)
    uid_noop = add(service, DOOR, "Keep door width at 0.90 m.")
    use(
        monkeypatch,
        Model(
            [
                answer((2, "set_opening", {"target": "O001", "width_m": 0.9}), (2, "done", "already 0.9")),
                say("done"),
                say("no change"),
            ],
            window=200_000,
        ),
    )
    service.queue.send()
    assert qa_calls[0] == 0
    service.queue.remove(uid_noop)

    # 3. Blocking QA finding sent back at most 3 times and QA runs only once per proposal state
    qa_calls[0] = 0
    w006 = _add_wall_w006(service)
    add(service, w006, "Extend W006.")
    use(
        monkeypatch,
        Model(
            [
                answer((3, "extend_wall", {"target": "W006", "end_m": 0.40}), (3, "done", "try 1")),
                answer((3, "done", "try 2")),
                answer((3, "done", "try 3")),
                answer((3, "done", "try 4")),
                say("done"),
                say("still failing"),
            ],
            window=200_000,
        ),
    )
    service.queue.send()
    # 1 QA call in _check_item for the state + 1 QA call in _separate (the 3 repeats on the same state hit the cache)
    assert qa_calls[0] == 2
    assert status(service)[3] == "failed"


@pytest.mark.parametrize("lang", ["de", "en"])
def test_qa_findings_message_covers_all_qa_checks(lang: str) -> None:
    set_language(lang)
    try:
        samples = [
            {"check": "opening_span", "subject": "window|O007|W003", "detail": {"overlap_m": 0.0239}},
            {"check": "opening_flush", "subject": "door|O001|jamb_start_left", "detail": {"step_m": 0.03}},
            {"check": "opening_outside_wall", "subject": "O001", "detail": {"overhang_m": 0.25}},
            {"check": "opening_off_wall", "subject": "O001", "detail": {"distance_m": 0.12}},
            {"check": "opening_host_missing", "subject": "O001", "detail": {"host": "W005"}},
            {"check": "wall_overlap", "subject": "W001|W002", "detail": {"area_m2": 0.15}},
            {"check": "room_area", "subject": "R001", "detail": {"plan_m2": 17.6, "ifc_m2": 12.0}},
            {"check": "room_area", "subject": "total", "detail": {"plan_m2": 35.0, "ifc_m2": 20.0}},
            {"check": "room_outline", "subject": "R001", "detail": "room R001 spike"},
            {"check": "wall_body_outline", "subject": "0", "detail": "wall body 0 spike"},
            {"check": "scene_outline", "subject": "space|R001", "detail": "space spike"},
            {"check": "scene_outline", "subject": "slab|", "detail": "slab spike"},
            {"check": "door_invariant", "subject": "wall_in_door|O001", "detail": "blocked"},
            {"check": "door_invariant", "subject": "door_has_host|O001", "detail": "no host"},
            {"check": "door_invariant", "subject": "door_has_frame_or_lintel|O001", "detail": "no frame"},
            {"check": "opening_consistency", "subject": "window|O002", "detail": "missing in IFC"},
            {"check": "export_failed", "subject": "RuntimeError", "detail": "boom"},
            {"check": "15_count_tree", "subject": "outdoor", "detail": {"value": {"scene": 3, "dxf": 2}}},
        ]
        for finding in samples:
            msg = qa_findings_message([finding])
            assert msg and finding["check"] not in msg
            assert "{" not in msg and "|" not in msg and "RuntimeError" not in msg and "boom" not in msg
        assert qa_findings_message([samples[0]]) == (
            "Fenster O007 würde 2 cm von Wand W003 verdeckt."
            if lang == "de"
            else "Window O007 would be covered by wall W003 by 2 cm."
        )

        # Fallback general sentence with and without element ids
        gen_with_ids = qa_findings_message(
            [{"check": "ids", "subject": "Walls|Type|IfcWall|O007", "detail": "crossing W003"}]
        )
        assert gen_with_ids == (
            "Die Änderung verletzt eine Planprüfung bei O007, W003."
            if lang == "de"
            else "The change violates a plan check at O007, W003."
        )
        gen_without_ids = qa_findings_message(
            [{"check": "express", "subject": "Required|ObjectType|IfcWall|Missing", "detail": "Missing attribute"}]
        )
        assert gen_without_ids == (
            "Die Änderung verletzt eine Planprüfung."
            if lang == "de"
            else "The change violates a plan check."
        )
    finally:
        set_language("en")


# ----------------------------------------------------------------------- 7. review fixes: prefix, QA isolation & budget


def test_rescued_prefix_never_auto_applied_even_when_reported_done(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = ai_settings.load_settings()
    settings.apply_mode = "yes"
    ai_settings.save_settings(settings)
    w006 = _add_wall_w006(service)
    _patch_window_qa(monkeypatch)
    add(service, w006, "Trim W005 and extend W006.")

    use(
        monkeypatch,
        Model(
            [
                answer(
                    (1, "extend_wall", {"target": "W005", "start_m": -0.1}),
                    (1, "extend_wall", {"target": "W006", "end_m": 0.40}),
                    (1, "done", "try 1"),
                ),
                answer((1, "done", "try 2")),
                answer((1, "done", "try 3")),
                answer((1, "done", "try 4")),
                say("done"),
            ],
            window=200_000,
        ),
    )
    report = service.queue.send()
    assert report.error is None and report.sent == 1
    assert report.applied == 0
    assert service.edits() == []
    item = by_number(service, 1)
    assert item["status"] == "proposed"
    assert len(item["change"]["ops"]) == 1 and item["change"]["ops"][0]["target"] == "W005"
    expected_reason = qa_findings_message(
        [{"check": "opening_span", "subject": "window|O002|W006", "detail": {"overlap_m": 0.02}}]
    )
    assert item["message"] == t("assistant.queue.partial_proposal", reason=expected_reason)


def test_qa_isolated_per_request_ignores_foreign_bad_or_not_done_and_keeps_dependents(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w006 = _add_wall_w006(service)
    _patch_window_qa(monkeypatch)

    # 1. A bad op from request 1 that ended not_done does not block request 2
    add(service, w006, "Extend W006.")
    add(service, DOOR, "Make door 80 cm.")
    p1 = use(
        monkeypatch,
        Model(
            [
                answer(
                    (1, "extend_wall", {"target": "W006", "end_m": 0.40}),
                    (1, "not_done", "would cover window"),
                    (2, "set_opening", {"target": "O001", "width_m": 0.8}),
                    (2, "done", "widened"),
                ),
                say("done"),
            ],
            window=200_000,
        ),
    )
    r1 = service.queue.send()
    assert r1.error is None and len(p1.requests) == 2
    assert _tool_error(p1.requests[1]) is None
    assert status(service) == {1: "not_done", 2: "proposed"}
    assert by_number(service, 2)["message"] == ""

    # Clean up and test active bad request 1 alongside valid request 2 + dependent request 3
    uid2 = by_number(service, 2)["uid"]
    service.queue.reject(uid2)
    service.queue.remove(by_number(service, 1)["uid"])
    service.queue.remove(uid2)
    add(service, w006, "Extend W006.")
    add(service, {"type": "point", "x": 5.5, "y": 2.3}, "Add a chair.")
    add(service, {"type": "point", "x": 5.5, "y": 2.3}, "Rotate the added chair.")
    p2 = use(
        monkeypatch,
        Model(
            [
                answer(
                    (3, "extend_wall", {"target": "W006", "end_m": 0.40}),
                    (3, "done", "extended"),
                    (4, "add_furniture", {"box": CHAIR, "kind": "chair"}),
                    (4, "done", "added"),
                    (5, "rotate_furniture", {"target": "F002", "angle_deg": 45}),
                    (5, "done", "rotated"),
                ),
                say("done"),
                say("cannot fix W006"),
            ],
            window=200_000,
        ),
    )
    r2 = service.queue.send()
    assert r2.error is None
    # Request 3 got its own QA error; requests 4 and 5 got {"ok": true} without seeing W006
    req_by_call = {
        tc.id: tc.arguments.get("request")
        for msg in p2.requests[1]
        if msg.role == "assistant"
        for tc in msg.tool_calls
        if tc.name == "request_result"
    }
    res_by_req = {
        req_by_call[msg.tool_call_id]: json.loads(msg.content)
        for msg in p2.requests[1]
        if msg.role == "tool" and msg.tool_call_id in req_by_call
    }
    assert "W006" in res_by_req[3]["error"]
    assert res_by_req[4] == {"ok": True} and res_by_req[5] == {"ok": True}
    assert status(service) == {3: "failed", 4: "proposed", 5: "proposed"}
    assert by_number(service, 5)["change"]["depends"] == [by_number(service, 4)["uid"]]


def test_repeated_request_result_done_without_edit_is_bounded_and_ends_cleanly(
    service: AssistantService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid1 = add(service, DOOR, "Make door 80 cm.")
    p1 = use(
        monkeypatch,
        Model([answer((1, "done", ""))] * 25, window=200_000),
    )
    r1 = service.queue.send()
    assert r1.error is None
    assert len(p1.requests) == agent_module.MAX_RESULT_CALLS_PER_REQUEST + 2
    assert status(service) == {1: "failed"}
    assert by_number(service, 1)["message"] == t("assistant.queue.not_answered")
    service.queue.remove(uid1)

    add(service, DOOR, "Make door 80 cm.")
    p2 = use(
        monkeypatch,
        Model(
            [
                answer((2, "set_opening", {"target": "O001", "width_m": 0.8})),
                *[answer((2, "answered", "widened")) for _ in range(25)],
            ],
            window=200_000,
        ),
    )
    r2 = service.queue.send()
    assert r2.error is None
    assert len(p2.requests) == agent_module.MAX_RESULT_CALLS_PER_REQUEST + 3
    assert status(service) == {2: "proposed"}
    assert by_number(service, 2)["message"] == t("assistant.queue.not_confirmed")
