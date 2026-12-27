# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""P1e visual review flow + P5 provider profiles (samcloud.assistant.review_visual, review_tools_visual, review_profiles,
the check loop of samcloud.assistant.score_guard, the Anthropic thinking round-trip).

Fake providers, a fake realism state for the review runs and the synthetic realism scene of ``test_visual_realism`` for
the overlay tools (rendered "photos" written to temp folders); no network, no GPU, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review, review_learning, review_profiles, review_visual
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import find_element
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.providers.base import ChatMessage, ModelInfo, ToolCall
from samcloud.assistant.visual import realism
from test_assistant_agent import FakeProvider, call, calls, say

CREDS = {
    "openai_api_key": "sk-test-DUMMY-0000",
    "anthropic_api_key": "sk-ant-test-DUMMY-0000",
    "ollama_url": "http://127.0.0.1:9",
}


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "0")
    realism.clear_states()
    yield tmp_path
    realism.clear_states()


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    values: dict[str, Any] = {
        "enabled": True,
        "auto_review": True,
        "provider": "openai",
        "model": "fake-model",
        "cost_limit_request_usd": 0.0,
        "cost_limit_project_day_usd": 0.0,
        "review_batch_size": 6,
        **overrides,
    }
    return ai_settings.AssistantSettings(**values)


def verdict(*ids: str, todo: list[dict[str, Any]] | None = None) -> ChatMessage:
    body: dict[str, Any] = {
        "elements": [{"id": i, "verdict": "ok", "reason": "x"} for i in ids],
        "suggestions": [],
    }
    if todo is not None:
        body["todo"] = todo
    return say("Done.\nREVIEW " + json.dumps(body))


# ------------------------------------------------------------------------------------------- fake realism state
def _thickness(plan: Any, wall_id: str) -> float:
    return round(float(find_element(plan, wall_id)[1].thickness_m), 3)


class FakeRealism:
    """A realism state whose per-element scores follow the plan: W005 matches the photos at 0.20 m (0.9) and looks wrong
    at any other thickness (0.4); W003 is the visibly wrong wall of the visual pass (0.35, a hotspot); the rest 0.8."""

    def __init__(self) -> None:
        self.updates = 0
        self.state = SimpleNamespace(
            views=[SimpleNamespace(name=f"v{i:03d}") for i in range(30)], result=None
        )
        self.model = SimpleNamespace(transform=lambda points: np.asarray(points, float))
        self.project, self.kind, self.scope = None, "indoor", LEVEL_ID

    def _element(self, element_id: str, score: float) -> realism.ElementResult:
        hot = []
        if score < 0.5:
            hot = [
                {
                    "element_id": element_id,
                    "type": "wall",
                    "view": "v003",
                    "measure": "depth",
                    "offset_m": 0.18,
                    "severity": 3.0 if element_id == "W003" else 1.0,
                    "confidence": 0.8,
                    "text": f"photo v003: wall {element_id} face 18 cm in front of the measured surface (several views agree)",
                }
            ]
        return realism.ElementResult(
            id=element_id,
            type="wall",
            group="wall",
            views=6,
            pixels=900,
            depth_score=score,
            front_share=0.1,
            behind_share=0.0,
            edge_score=score,
            silhouette=0.9,
            score=score,
            depth_offset=None,
            edge_offset=None,
            seen_empty=False,
            seen_empty_views=0,
            hotspots=hot,
        )

    def update(self, plan: Any) -> realism.RealismResult:
        self.updates += 1
        scores = {wall.id: 0.8 for wall in plan.walls}
        scores["W003"] = 0.35
        scores["W005"] = 0.9 if abs(_thickness(plan, "W005") - 0.20) < 1e-6 else 0.4
        elements = {key: self._element(key, value) for key, value in scores.items()}
        hotspots = sorted(
            (spot for item in elements.values() for spot in item.hotspots),
            key=lambda spot: -spot["severity"],
        )
        self.state.result = realism.RealismResult(
            kind="indoor",
            views=30,
            labelled_views=30,
            elements=elements,
            silhouette_iou={},
            depth_score=0.7,
            edge_score=0.7,
            silhouette_score=0.9,
            seen_empty=[],
            hotspots=hotspots,
            seconds=0.0,
        )
        return self.state.result


def _use(
    monkeypatch: pytest.MonkeyPatch, provider: Any, fake: FakeRealism | None
) -> None:
    monkeypatch.setattr(
        "samcloud.assistant.providers.base.get_provider",
        lambda name, settings, creds: provider,
    )
    monkeypatch.setattr(review_learning, "_quality", lambda: None)
    if fake is not None:

        def start(
            project: Path, scope: str, kind: str, base: Any, log: Any = None
        ) -> FakeRealism:
            fake.update(base)
            return fake

        monkeypatch.setattr(review_visual, "start_realism", start)
        monkeypatch.setattr(
            review_visual, "holder_of", lambda project, scope, kind: fake
        )


def _prompts(provider: FakeProvider) -> list[str]:
    return [
        next(m.content for m in request if m.role == "user")
        for request in provider.requests
    ]


# --------------------------------------------------------------------------------------------- the review flow
def test_visual_pass_todo_list_seeds_the_batch_order_and_is_shown_in_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=True)
    todo = [
        {
            "id": "W003",
            "issue": "north wall face 0.18 m in front of the photos, 5 photos agree",
            "priority": 1,
        },
        {"id": "NOPE", "issue": "unknown id is dropped"},
    ]
    provider = FakeProvider(
        [
            verdict(todo=todo),
            verdict("W003"),
            verdict(),
            verdict(),
            verdict(),
            verdict(),
            verdict(),
        ]
    )
    _use(monkeypatch, provider, FakeRealism())
    logs: list[str] = []

    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(),
        creds=CREDS,
        logger=logs.append,
    )

    prompts = _prompts(provider)
    assert (
        prompts[0].startswith("VISUAL PASS")
        and "W003" in prompts[0]
        and '"todo"' in prompts[0]
    )
    first_batch = prompts[1]
    objects = json.loads(first_batch.split("Objects: ", 1)[1].split("\n", 1)[0])
    assert [item["id"] for item in objects] == [
        "W003"
    ]  # the todo element leads, alone in its seeded batch
    assert (
        "TODO of the visual pass for this batch" in first_batch
        and "0.18 m" in first_batch
    )
    assert (
        objects[0]["realism"]["score"] == 0.35
        and "18 cm" in objects[0]["realism"]["worst"]
    )
    assert (
        "PHOTO REALISM" in provider.requests[1][0].content
    )  # the visual-flow section of the system prompt
    assert (
        report.visual_flow and report.todo_items == 1 and report.todo[0]["id"] == "W003"
    )
    assert (
        report.elements_checked == report.elements_total
    )  # every element still exactly once
    flat = [
        item["id"]
        for p in prompts[1:]
        if "Objects: " in p
        for item in json.loads(p.split("Objects: ", 1)[1].split("\n", 1)[0])
    ]
    assert len(flat) == len(set(flat)) == report.elements_total
    assert any("visual pass: 1 todo items" in line for line in logs)
    stored = json.loads(
        review.report_path(project, LEVEL_ID).read_text(encoding="utf-8")
    )[-1]
    for key in (
        "visual_flow",
        "overlay_images",
        "todo_items",
        "todo",
        "check_loop_rollbacks",
        "check_loop",
        "realism_photo_before",
        "realism_photo_after",
        "realism_before",
        "hygiene_before",
        "provider_profile",
    ):
        assert key in stored


def test_the_check_loop_takes_back_an_edit_that_lowers_an_elements_photo_realism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=True)
    two = calls(
        (
            "set_wall_thickness",
            {
                "target": "W005",
                "thickness_m": 0.15,
                "chain": False,
                "reason": "measured",
            },
        ),
        (
            "set_wall_thickness",
            {
                "target": "W001",
                "thickness_m": 0.25,
                "chain": False,
                "reason": "measured",
            },
        ),
    )
    provider = FakeProvider(
        [
            verdict(todo=[]),
            two,
            verdict("W005", "W001"),
            verdict(),
            verdict(),
            verdict(),
            verdict(),
        ]
    )
    _use(monkeypatch, provider, FakeRealism())
    logs: list[str] = []

    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(),
        creds=CREDS,
        logger=logs.append,
    )

    plan = IndoorDomain(project, LEVEL_ID).load_base()
    assert _thickness(plan, "W005") == 0.20  # realism 0.9 -> 0.4: taken back
    assert _thickness(plan, "W001") == 0.25  # the other op of the same batch stays
    active = [
        [(op["op"], op.get("target")) for op in edit["ops"]]
        for edit in History.load(project, LEVEL_ID).active_edits()
    ]
    assert active == [[("set_wall_thickness", "W001")]]
    assert report.check_loop_rollbacks == 1
    assert report.check_loop and report.check_loop[0]["element"] == "W005"
    assert (
        report.check_loop[0]["before"] == 0.9 and report.check_loop[0]["after"] == 0.4
    )
    assert any(
        "check loop: photo realism of W005 fell from 0.90 to 0.40" in line
        for line in logs
    )
    entry = next(item for item in report.elements if item["id"] == "W005")
    assert entry["action"] == "checked"


def test_switch_off_keeps_the_previous_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = FakeProvider([verdict(), verdict(), verdict(), verdict(), verdict()])
    fake = FakeRealism()
    _use(monkeypatch, provider, fake)

    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(review_visual_flow=False),
        creds=CREDS,
        logger=[].append,
    )

    assert not report.visual_flow and report.todo_items == 0 and fake.updates == 0
    assert not _prompts(provider)[0].startswith("VISUAL PASS")
    assert "PHOTO REALISM" not in provider.requests[0][0].content


def test_no_measurable_photos_runs_the_previous_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(
        tmp_path, with_cloud=True
    )  # no dense views: the real start_realism finds nothing
    provider = FakeProvider([verdict(), verdict(), verdict(), verdict(), verdict()])
    _use(monkeypatch, provider, None)

    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(),
        creds=CREDS,
        logger=[].append,
    )

    assert not report.visual_flow and report.status in ("ok", "no_changes")
    assert not any(p.startswith("VISUAL PASS") for p in _prompts(provider))


@pytest.mark.parametrize("provider_name", ["ollama", "other"])
@pytest.mark.parametrize("window", [16384, 200000])
def test_compact_mode_and_fewer_images_follow_only_the_context_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider_name: str, window: int
) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = FakeProvider(
        [verdict(todo=[]), verdict(), verdict(), verdict(), verdict(), verdict()]
    )
    provider.context_window_for = lambda info: window  # type: ignore[attr-defined]
    _use(monkeypatch, provider, FakeRealism())
    monkeypatch.setattr(review, "gpu_plan", lambda *a, **k: ("fake-model", True, ""))
    monkeypatch.setattr(review, "ollama_context_plan", lambda *a, **k: None)
    provider.list_models = lambda: [ModelInfo("fake-model", True, False)]  # type: ignore[method-assign]

    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(
            provider=provider_name,
            other_base_url="http://127.0.0.1:9",
            other_model="fake-model",
        ),
        creds=CREDS,
        logger=[].append,
    )

    small = window < 28000
    profile = report.provider_profile
    assert profile["compact"] is small
    assert profile["images_per_call"] == (1 if small else 4)
    assert profile["image_long_side"] == (768 if small else 1568)
    assert bool(report.profile_reductions) is small  # the reduction is reported
    assert ("PHOTO REALISM: batch rows" in provider.requests[1][0].content) is small
    assert "VISUAL PASS" in _prompts(provider)[0]


# ------------------------------------------------------------------------------------------------- profiles
def test_profiles_per_provider_and_model() -> None:
    settings = ai_settings.load_settings()
    assert review_profiles.profile_for(settings, "anthropic", "claude-opus-5-6").review_effort == "xhigh"
    claude = review_profiles.profile_for(settings, "anthropic", "claude-opus-5-5")
    assert (
        claude.review_effort == "xhigh"
        and claude.image_long_side == 1568
        and claude.caching
    )
    sonnet = review_profiles.profile_for(settings, "claude_code", "claude-sonnet-5-5")
    assert sonnet.review_effort == "high" and sonnet.max_output_tokens >= 16000
    openai = review_profiles.profile_for(settings, "openai", "gpt-5.5")
    router = review_profiles.profile_for(settings, "openrouter", "qwen/qwen3-vl")
    local = review_profiles.profile_for(settings, "ollama", "vision-model")
    for profile in (openai, router, local):
        assert (profile.images_per_turn, profile.images_per_call, profile.image_long_side) == (24, 4, 1568)
        assert profile.review_effort == "high" and not profile.compact
    custom = SimpleNamespace(review_provider_profiles={"default": {"images_per_turn": 5},
                                                        "openai": {"images_per_turn": 2}})
    assert review_profiles.profile_for(custom, "openai", "gpt-5.5").images_per_turn == 5


def test_effort_is_set_explicitly_only_when_the_model_offers_it() -> None:
    profile = review_profiles.profile_for(
        ai_settings.AssistantSettings(), "anthropic", "claude-opus-5-5"
    )
    turn = SimpleNamespace(effort="", max_output_tokens=4096, request_timeout_s=120.0)
    claude = ModelInfo(
        "claude-opus-5-5",
        True,
        True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
    )
    applied = review_profiles.apply_to_turn_settings(
        turn, profile, SimpleNamespace(effort=""), claude
    )
    assert (
        turn.effort == "xhigh"
        and applied["effort"] == "xhigh"
        and turn.max_output_tokens == 32000
    )
    assert turn.review_images_per_call == 4 and turn.review_image_long_side == 1568
    unknown = SimpleNamespace(
        effort="", max_output_tokens=4096, request_timeout_s=120.0
    )
    review_profiles.apply_to_turn_settings(
        unknown, profile, SimpleNamespace(effort=""), ModelInfo("x", True, True)
    )
    assert unknown.effort == ""  # a model without effort levels gets nothing (no 400)
    chosen = SimpleNamespace(effort="", max_output_tokens=4096, request_timeout_s=120.0)
    review_profiles.apply_to_turn_settings(
        chosen, profile, SimpleNamespace(effort="medium"), claude
    )
    assert chosen.effort == "medium"  # the user's own choice wins


def test_openai_profile_sends_image_detail_and_parallel_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from samcloud.assistant.providers import openai_compat
    from samcloud.assistant.providers.base import ToolSpec

    bodies: list[dict[str, Any]] = []

    def fake_request(self: Any, method: str, path: str, **kwargs: Any) -> Any:
        bodies.append(kwargs.get("body") or {})
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {},
        }

    monkeypatch.setattr(openai_compat.OpenAICompatProvider, "_request", fake_request)
    adapter = openai_compat.OpenAICompatProvider("openai", "sk-test-DUMMY-0000")
    review_profiles.apply_to_provider(
        adapter,
        review_profiles.profile_for(
            ai_settings.AssistantSettings(), "openai", "gpt-5.5"
        ),
    )
    adapter.chat(
        [ChatMessage("user", "look", images=[b"\x89PNGfake"])],
        [ToolSpec("t", "d", {"type": "object", "properties": {}})],
        model="gpt-5.5",
        max_tokens=100,
        timeout=5,
    )
    part = bodies[0]["messages"][0]["content"][1]
    assert (
        part["image_url"]["detail"] == "high"
        and bodies[0]["parallel_tool_calls"] is True
    )


# ------------------------------------------------------------------------------- Anthropic thinking round-trip
def test_anthropic_tool_loop_round_trips_thinking_blocks_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant import agent
    from samcloud.assistant.providers import anthropic as anthropic_module
    from samcloud.assistant.providers.anthropic import AnthropicProvider

    project = make_project(tmp_path, with_cloud=True)
    thinking = {"type": "thinking", "thinking": "", "signature": "sig-Abc123=="}
    redacted = {"type": "redacted_thinking", "data": "opaque-xyz"}
    bodies: list[dict[str, Any]] = []
    answers = [
        {
            "content": [
                thinking,
                redacted,
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "list_elements",
                    "input": {},
                },
            ],
            "stop_reason": "tool_use",
        },
        {
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig-2"},
                {"type": "text", "text": "All fine."},
            ],
            "stop_reason": "end_turn",
        },
    ]

    def fake_http(method: str, url: str, **kwargs: Any) -> Any:
        if method == "POST":
            bodies.append(json.loads(json.dumps(kwargs.get("body"))))
            return {
                "model": "claude-opus-5-5",
                "usage": {"input_tokens": 10, "output_tokens": 5},
                **answers.pop(0),
            }
        return {"id": "claude-opus-5-5"}

    monkeypatch.setattr(anthropic_module, "http_json", fake_http)
    settings = _settings(provider="anthropic", model="claude-opus-5-5", effort="xhigh")
    result = agent.run_turn(
        project=project,
        level_id=LEVEL_ID,
        prompt="Check the walls.",
        selection=[],
        settings=settings,
        creds=CREDS,
        provider=AnthropicProvider("sk-ant-test-DUMMY-0000"),
    )

    assert result.error is None, result.error
    assert len(bodies) == 2
    assistant = next(m for m in bodies[1]["messages"] if m["role"] == "assistant")
    assert (
        assistant["content"][0] == thinking and assistant["content"][1] == redacted
    )  # first, byte-for-byte
    assert assistant["content"][2]["type"] == "tool_use"
    for body in bodies:
        assert body["output_config"] == {"effort": "xhigh"}
        assert not {"temperature", "top_p", "top_k", "tool_choice", "thinking"} & set(
            body
        )


# -------------------------------------------------------------------------- visual tools (synthetic scene)
def _scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A measured realism state of the synthetic box room (box shifted 0.2 m) with bright grey 'photos' on disk."""
    import cv2

    from test_visual_realism import _ring, _room, _state

    truth = _room()
    model = _room((0.33, 0.02, 0.45))
    views = _ring(6)
    state = _state(model, truth, views)
    state.full()
    for item, view in zip(state.views, views):
        path = tmp_path / f"{view.name}.png"
        cv2.imwrite(str(path), np.full((view.height, view.width, 3), 200, np.uint8))
        item.cam.view = SimpleNamespace(
            camera=view,
            name=view.name,
            image_path=path,
            depth_path=None,
            width=view.width,
            height=view.height,
            rotation=view.rotation,
            translation=view.translation,
            fx=view.fx,
            fy=view.fy,
            cx=view.cx,
            cy=view.cy,
        )
    holder = realism.ProjectRealism(
        tmp_path,
        "indoor",
        LEVEL_ID,
        realism.ProjectModel(model, lambda p: np.asarray(p, float), None, 1.0),
        state,
    )
    monkeypatch.setattr(review_visual, "holder_of", lambda project, scope, kind: holder)
    monkeypatch.setattr(
        review_visual, "proposal_geometry", lambda holder, native: holder.state.geometry
    )
    return holder


def _ctx(
    tmp_path: Path,
    *,
    images: bool = True,
    per_call: int = 4,
    per_turn: int = 6,
    compact: bool = False,
) -> Any:
    settings = SimpleNamespace(
        review_images_per_turn=per_turn,
        review_images_per_call=per_call,
        review_image_long_side=320,
        review_compact=compact,
    )
    return SimpleNamespace(
        project=tmp_path,
        level_id=LEVEL_ID,
        domain=SimpleNamespace(kind="indoor"),
        images_allowed=images,
        settings=settings,
        stats={},
        proposal=SimpleNamespace(plan=None),
    )


def _decode(data: bytes) -> np.ndarray:
    import cv2

    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def test_visual_tools_never_return_an_unmasked_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant import review_tools_visual as tools
    from samcloud.assistant.visual import privacy_masks

    _scene(tmp_path, monkeypatch)
    seen: list[str] = []

    def no_mask(project: Any, image_path: Any, image: np.ndarray) -> None:
        seen.append(str(image_path))
        return None

    monkeypatch.setattr(privacy_masks, "privacy_image", no_mask)
    ctx = _ctx(tmp_path)
    payload, images = tools.photo_overlay(ctx, "box", max_images=3)
    assert images == [] and payload["withheld"] >= 1 and seen and payload["findings"]
    payload, images = tools.mismatch_hotspots(ctx, max_images=2)
    assert images == [] and payload["findings"] and payload["worst_elements"]
    assert ctx.stats.get("images", 0) == 0 and ctx.stats.get("overlay_images", 0) == 0

    def blackout(project: Any, image_path: Any, image: np.ndarray) -> np.ndarray:
        return np.zeros_like(
            image
        )  # "blurred": nothing of the original 200-grey survives

    monkeypatch.setattr(privacy_masks, "privacy_image", blackout)
    ctx = _ctx(tmp_path)
    payload, images = tools.photo_overlay(ctx, "box", max_images=2)
    assert len(images) == 2 and payload["photos"]
    for data in images:
        picture = _decode(data)
        assert max(picture.shape[:2]) <= 320  # the profile's long side
        assert (
            np.mean(np.all(picture == 200, axis=2)) < 0.01
        )  # no unmasked original pixels
    payload, sheets = tools.mismatch_hotspots(ctx, max_images=1)
    assert len(sheets) == 1 and payload["overlays"] >= 1
    assert np.mean(np.all(_decode(sheets[0]) == 200, axis=2)) < 0.01
    assert ctx.stats["overlay_images"] == 2 + payload["overlays"]


def test_image_budget_per_call_and_per_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant import review_tools_visual as tools
    from samcloud.assistant.visual import privacy_masks

    _scene(tmp_path, monkeypatch)
    monkeypatch.setattr(
        privacy_masks,
        "privacy_image",
        lambda project, path, image: np.zeros_like(image),
    )
    ctx = _ctx(tmp_path, per_call=2, per_turn=3)
    _payload, first = tools.photo_overlay(ctx, "box", max_images=4)
    assert len(first) == 2  # per call
    ctx.stats["images"] = (
        ctx.stats.get("images", 0) + 0
    )  # the agent counted them already via the tool
    _payload, second = tools.photo_overlay(ctx, "box", max_images=4)
    assert len(second) == 1  # per turn: 3 - 2
    payload, third = tools.photo_overlay(ctx, "box", max_images=4)
    assert third == [] and "budget" in payload["note"] and payload["findings"]
    blind = _ctx(tmp_path, images=False)
    payload, none = tools.photo_overlay(blind, "box")
    assert none == [] and "sees no images" in payload["note"]


def test_rerender_check_compares_old_and_new_and_restores_the_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_visual_realism import _room

    holder = _scene(tmp_path, monkeypatch)
    before = holder.state.result.elements["box"].score
    fixed = _room()  # the box where the photos show it
    monkeypatch.setattr(
        review_visual, "proposal_geometry", lambda holder, native: fixed
    )
    report = review_visual.rerender_check(holder, object(), ["box"])
    row = next(item for item in report["elements"] if item["id"] == "box")
    assert "box" in report["changed_elements"] and row["verdict"] == "better"
    assert row["after"]["score"] > row["before"]["score"]
    assert holder.state.result.elements["box"].score == pytest.approx(
        before
    )  # the stored model is measured again


def test_realism_row_gives_the_signed_correction_in_the_plan_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder = _scene(tmp_path, monkeypatch)
    row = review_visual.realism_row(holder, "box")
    move = row["depth_offset"]["move_m"]
    assert row["depth_offset"]["consensus"] and move[0] == pytest.approx(
        -0.3, abs=0.08
    )  # model is 0.3 m too far +x
    assert abs(move[1]) < 0.08


def test_object_dossier_overlays_are_withheld_without_a_privacy_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant import dossier, review_tools_dossier
    from samcloud.assistant.visual import privacy_masks

    holder = _scene(tmp_path, monkeypatch)
    ctx = _ctx(tmp_path)
    ctx.proposal = SimpleNamespace(plan=None)
    monkeypatch.setattr(
        review_tools_dossier,
        "_adapter",
        lambda ctx: SimpleNamespace(project=tmp_path, scope=LEVEL_ID),
    )
    monkeypatch.setattr(
        review_tools_dossier,
        "_item",
        lambda adapter, element_id: SimpleNamespace(id="box"),
    )

    class FakeDossierBuilder:
        def __init__(self, adapter: Any, photos: bool = False) -> None:
            self.adapter = adapter

        def build(self, item: Any) -> dict[str, Any]:
            return {
                "id": item.id,
                "kind": "furniture",
                "photos": [{"view": "v000"}],
                "images": [],
                "text": "box",
            }

    monkeypatch.setattr(dossier, "DossierBuilder", FakeDossierBuilder)
    monkeypatch.setattr(dossier, "dossier_dir", lambda *args: tmp_path)

    seen: list[str] = []

    def no_mask(project: Any, image_path: Any, image: np.ndarray) -> None:
        seen.append(str(image_path))
        return None

    monkeypatch.setattr(privacy_masks, "privacy_image", no_mask)

    payload, images = review_tools_dossier.object_dossier(ctx, "box", max_images=3)

    assert images == []
    assert payload["overlays_withheld"] >= 1
    assert "overlay_photos" not in payload
    assert payload["id"] == "box"
    assert payload["realism"]["score"] is not None
    assert seen


def test_parse_todo_and_seed_batches() -> None:
    reply = 'x\nREVIEW {"elements": [], "todo": [{"id": "B", "issue": "b", "priority": 2}, {"id": "A", "issue": "a", "priority": 1}, "C: c"]}'
    todo = review_visual.parse_todo(reply)
    assert [item["id"] for item in todo] == ["A", "B", "C"]
    rows = [
        {"id": key, "type": "wall", "position": [i, 0]}
        for i, key in enumerate("ABCDEFG")
    ]
    batches, seeded = review_visual.seed_batches(
        rows, todo, 2, "indoor", review.make_batches
    )
    assert (
        seeded == 3
        and [row["id"] for row in batches[0]] == ["A", "B"]
        and [row["id"] for row in batches[1]] == ["C"]
    )
    flat = [row["id"] for batch in batches for row in batch]
    assert sorted(flat) == list("ABCDEFG") and len(flat) == 7
