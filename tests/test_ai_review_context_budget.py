# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Context budget of the automatic AI review for small local windows (Ollama at 16k / 32k / 64k tokens).

Covers: batch size and photos per batch follow the window and the room the tool loop keeps; the agent never sends a
request over its budget (older photos, details and tool exchanges go first, then the tool descriptions); the system
rules with the goal block stay complete in every request; the final turn is shorter for a small window; a model
without image understanding (Ollama /api/show "capabilities" without "vision") runs without photos and says so;
context fallbacks are shared by the review and the agent. Fake providers only, no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import agent as agent_module
from samcloud.assistant import prompts_review, review
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers import ollama as ollama_module
from samcloud.assistant.providers.base import ChatMessage, ModelInfo, ToolCall, ToolSpec
from test_assistant_agent import FakeProvider, call, say

CREDS = {"openai_api_key": "sk-test-DUMMY-0000", "ollama_url": "http://127.0.0.1:9"}
WINDOWS = (16384, 32768, 65536)


@pytest.fixture(autouse=True)
def _private_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    values: dict[str, Any] = {"enabled": True, "auto_review": True, "provider": "openai", "model": "fake-model",
                              "cost_limit_request_usd": 0.0, "cost_limit_project_day_usd": 0.0, "review_batch_size": 6,
                              "review_batch_size_max": 10, **overrides}
    return ai_settings.AssistantSettings(**values)


class _Window:
    def __init__(self, window: int) -> None:
        self.window = window

    def context_window_for(self, info: Any) -> int:
        return self.window


# ---------------------------------------------------------------------------------------------- budget per window

def test_batches_and_photos_follow_the_window() -> None:
    settings = _settings()
    info = ModelInfo("m")
    sizes = {window: review.review_budget(_Window(window), info, settings) for window in WINDOWS}
    assert sizes[16384]["batch_size"] == 2 and sizes[32768]["batch_size"] == 4 and sizes[65536]["batch_size"] == 7
    assert sizes[16384]["photos_per_batch"] <= sizes[32768]["photos_per_batch"] < sizes[65536]["photos_per_batch"]
    # an unknown window (a model that reports none) keeps the configured batch size
    assert review.review_budget(object(), ModelInfo("m", context_length=None), settings)["batch_size"] == 6


def _big_system(goal: str) -> str:
    return "CORE RULES " + "r" * 9000 + "\n\n" + goal + "\n\nWORKFLOW " + "w" * 6000


def _goal() -> str:
    spec = "\n".join(f"- indoor.check_{index:02d}: definition of done number {index}" for index in range(12))
    return prompts_review.goal_block("indoor", "en", goal_spec=spec, score=60.0,
                                     failing=[{"id": "indoor.check_00", "weight": 5, "score": 0.2, "details": "x"}])


def _tools(count: int = 40) -> list[ToolSpec]:
    parameters = {"type": "object", "properties": {
        "element_id": {"type": "string", "description": "Id of the element. " + "Details. " * 30},
        "mode": {"type": "string", "enum": ["a", "b"], "description": "Mode. " + "More. " * 20}},
        "required": ["element_id"]}
    return [ToolSpec(f"tool_{index}", "First sentence of the tool. " + "Long explanation. " * 40, parameters)
            for index in range(count)]


@pytest.mark.parametrize("window", WINDOWS)
def test_room_plan_shrinks_batches_but_keeps_the_goal_block(window: int) -> None:
    settings = _settings()
    budget = review.review_budget(_Window(window), ModelInfo("m"), settings)
    system = _big_system(_goal())
    plan = review.fit_budget_to_room(budget, system, _tools(), settings)
    assert plan["room"] >= review.MIN_LOOP_ROOM_TOKENS or budget["batch_size"] == 1
    assert plan["system"] == agent_module.context_budget(window, 4096).tokens(len(system))  # the rules are counted whole
    assert plan["system"] + plan["tools"] + plan["prompt"] + plan["room"] == plan["prompt_budget"]
    assert budget["photos_per_batch"] >= review.MIN_PHOTOS_PER_BATCH
    if window < 65536:
        assert plan["tool_level"] >= 1  # the tool descriptions were shortened, not the goal


def test_compact_tool_specs_keep_names_types_enums_and_required() -> None:
    tools = _tools(3)
    for level in (1, 2):
        short = agent_module.compact_tool_specs(tools, level)
        assert [spec.name for spec in short] == [spec.name for spec in tools]
        for spec in short:
            assert spec.parameters["required"] == ["element_id"]
            assert spec.parameters["properties"]["mode"]["enum"] == ["a", "b"]
            assert len(spec.description) <= agent_module.TOOL_DESCRIPTION_CHARS[level - 1]
            assert spec.description.startswith("First sentence")
    assert "description" not in agent_module.compact_tool_specs(tools, 2)[0].parameters["properties"]["element_id"]
    assert agent_module.compact_tool_specs(tools, 0) == tools


# ------------------------------------------------------------------------------------------------ _fit / shrinking

def _conversation(goal: str, exchanges: int, *, images: bool) -> agent_module._Conversation:
    conv = agent_module._Conversation(_big_system(goal), lambda cap: "", 0, [], "Batch 1/9: check W001, W002.")
    for index in range(exchanges):
        conv.loop.append(ChatMessage("assistant", "", [ToolCall(f"c{index}", "element_fit", {"element_id": "W001"})]))
        conv.loop.append(ChatMessage("tool", f"fit of W001, step {index}: " + "measured detail " * 120, tool_call_id=f"c{index}"))
        if images:
            conv.loop.append(ChatMessage("user", "photos", images=[b"jpg"]))
    return conv


@pytest.mark.parametrize("window", WINDOWS)
def test_fit_never_exceeds_the_budget_and_keeps_rules_and_newest_step(window: int) -> None:
    goal = _goal()
    budget = agent_module.context_budget(window, 4096)
    conv = _conversation(goal, 400, images=True)
    system_before = conv.system.content
    tools = _tools()
    agent_module._fit_static(conv, tools, budget)
    tokens = agent_module._fit(conv, tools, budget)
    assert tokens <= budget.prompt_tokens
    assert budget.tokens(agent_module._prompt_chars(conv.messages(), tools)) <= budget.prompt_tokens
    assert conv.system.content == system_before and goal in conv.system.content  # never shortened
    assert conv.prompt.content == "Batch 1/9: check W001, W002."
    assert conv.loop[-2].role == "tool" and conv.loop[-2].tool_call_id == "c399"  # the newest exchange stays
    assert conv.dropped > 0 and conv.loop[0].content.startswith("(Context limit")
    assert conv.loop[1].role == "assistant"  # after the note a complete exchange starts (no orphaned tool result)


def test_photos_of_earlier_steps_go_before_tool_results_and_exchanges() -> None:
    conv = _conversation(_goal(), 3, images=True)
    tools: list[ToolSpec] = []
    chars = agent_module._prompt_chars(conv.messages(), tools)
    # a budget that the three photos break but the text with the newest photo fits
    prompt_tokens = int((chars - 2 * agent_module.IMAGE_CHARS_ESTIMATE) / agent_module.CHARS_PER_TOKEN) + 10
    budget = agent_module.ContextBudget(window=200000, prompt_tokens=prompt_tokens, max_output=1000)
    agent_module._fit(conv, tools, budget)
    pictures = [message for message in conv.loop if message.role == "user" and message.content == "photos"]
    assert [bool(message.images) for message in pictures] == [False, False, True]  # the newest photos stay
    assert conv.dropped == 0 and all(len(m.content) > 1500 for m in conv.loop if m.role == "tool")


# ------------------------------------------------------------------------------------------- whole review, faked

class _ToolLoopProvider(FakeProvider):
    """A model with a fixed window that calls element_fit many times in every turn before it answers, and records the
    estimated size of every request."""

    def __init__(self, window: int, calls_per_turn: int = 24) -> None:
        super().__init__([])
        self.window = window
        self.calls_per_turn = calls_per_turn
        self.turns: dict[str, int] = {}
        self.sizes: list[int] = []
        self.systems: list[str] = []

    def context_window_for(self, info: Any) -> int:
        return self.window

    def chat(self, messages: list[ChatMessage], tools: list[Any], *, model: str, max_tokens: int, timeout: float) -> Any:
        self.sizes.append(agent_module._prompt_chars(messages, tools))
        self.systems.append(messages[0].content)
        question = next((message.content for message in messages[1:] if message.role == "user"), "")
        count = self.turns.get(question, 0)
        self.turns[question] = count + 1
        if count < self.calls_per_turn:
            self.script = [call("element_fit", element_id="W001", reason="measure")]
        else:
            self.script = [say("Done.\nREVIEW " + json.dumps({"elements": [], "suggestions": []}))]
        return super().chat(messages, tools, model=model, max_tokens=max_tokens, timeout=timeout)


@pytest.mark.parametrize("window", WINDOWS)
def test_review_with_a_small_window_never_overflows_and_keeps_the_goal(window: int, tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = _ToolLoopProvider(window)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    blocks: list[str] = []
    real_goal_block = prompts_review.goal_block

    def spying_goal_block(*args: Any, **kwargs: Any) -> str:
        blocks.append(real_goal_block(*args, **kwargs))
        return blocks[-1]

    monkeypatch.setattr(prompts_review, "goal_block", spying_goal_block)
    logs: list[str] = []
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS),
                               logger=logs.append)
    assert report.status in ("ok", "no_changes"), report.reason
    assert report.elements_checked == report.elements_total
    assert not any(": context:" in line or "Kontext des Modells" in line for line in logs), logs
    budget = agent_module.context_budget(window, ai_settings.AssistantSettings().max_output_tokens)
    assert provider.sizes and all(budget.tokens(chars) <= budget.prompt_tokens for chars in provider.sizes)
    assert blocks and all(blocks[-1] in system for system in provider.systems)  # the goal block in every request
    assert any("context budget: window" in line for line in logs)
    assert report.context_overflows == 0 and report.to_dict()["context_overflows"] == 0
    assert any("context overflows: 0" in line for line in logs)
    finals = [q for q in provider.turns if q.startswith("Final check, part")]
    assert [q.split(":", 1)[0] for q in finals] == ["Final check, part 1/3", "Final check, part 2/3", "Final check, part 3/3"]
    assert "rooms, floors and ceilings" in finals[0] and "\nroom_check: " in finals[0] and "\nroom_check: " not in finals[1]
    if window <= 32768:
        assert report.batch_size <= 4


def test_final_turn_is_shorter_for_a_small_window() -> None:
    small, middle, large = (review.final_limits(window) for window in WINDOWS)
    for key in ("doubtful", "list", "changed", "tool_calls"):
        assert small[key] <= middle[key] <= large[key]
    assert large["tool_calls"] == review.FINAL_TOOL_CALLS and review.final_limits(0) == large


# --------------------------------------------------------------------------------------------- vision capability

def _show(capabilities: list[str]) -> dict[str, Any]:
    return {"capabilities": capabilities, "details": {"parameter_size": "27B"},
            "model_info": {"general.architecture": "qwen35", "qwen35.context_length": 262144}}


def test_vision_comes_from_the_ollama_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = {"smtek/Qwen3.8-27B:Q3_K_XL": _show(["tools", "thinking", "completion", "vision"]),
               "batiai/qwen3.8-27b:iq4": _show(["completion", "tools", "thinking"])}
    monkeypatch.setattr(ollama_module, "http_json", lambda method, url, body=None, **_k: answers[body["model"]])
    provider = ollama_module.OllamaProvider("http://127.0.0.1:9")
    assert provider.model_info("smtek/Qwen3.8-27B:Q3_K_XL").supports_images is True
    blind = provider.model_info("batiai/qwen3.8-27b:iq4")
    assert blind.supports_images is False and blind.supports_tools is True


def test_a_model_without_vision_reviews_without_photos_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = FakeProvider([say("Done.\nREVIEW " + json.dumps({"elements": []}))] * 20, images=False)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review, "_lang", lambda: "de")
    logs: list[str] = []
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(review_photos=True),
                               creds=dict(CREDS), logger=logs.append)
    assert report.photos_enabled is False and report.photos_used == 0
    note = next(item for item in report.notes if "Bildverständnis" in item)
    assert "Fotos werden übersprungen" in note and "Vision-Modell" in note
    assert any("Bildverständnis" in line for line in logs)
    assert not any(message.images for request in provider.requests for message in request)  # no photo was sent


def test_gpu_never_switches_the_model_and_stops_clearly_when_not_even_the_floor_fits() -> None:
    gb = 1024 ** 3
    models = [ModelInfo("qwen3.5:27b", True, True, size_bytes=int(16.22 * gb), context_length=262144),
              ModelInfo("ministral-3:14b", True, True, size_bytes=int(8.46 * gb), context_length=262144)]
    # 20 GB: the context shrinks, the model stays
    assert review.gpu_plan(None, "qwen3.5:27b", models, 20.0, {}, num_ctx_min=16384)[:2] == ("qwen3.5:27b", True)
    model, fits, note = review.gpu_plan(None, "qwen3.5:27b", models, 15.0, {}, num_ctx_min=16384)
    assert model == "qwen3.5:27b" and not fits and "16384" in note and "ministral" not in note


def test_agent_uses_reported_window_before_cloud_fallback() -> None:
    from types import SimpleNamespace

    provider = SimpleNamespace(name="openai")
    assert agent_module.context_window(provider, ModelInfo("m", context_length=16384)) == 16384
    assert agent_module.context_window(provider, ModelInfo("m")) == 128000


# ------------------------------------------------------------------------------- quality goal spec per window

def test_goal_spec_and_summary_follow_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import review_learning

    assert [prompts_review.compact_goal_spec(window) for window in (*WINDOWS, 200000, 0)] == [True, True, False, False, False]
    small, large = prompts_review.summary_limits(16384), prompts_review.summary_limits(200000)
    assert small["limit"] < large["limit"] and small["max_ids"] < large["max_ids"]
    seen: list[bool] = []

    class Quality:
        @staticmethod
        def goal_spec(kind: str, *, compact: bool = False) -> str:
            seen.append(compact)
            return "- indoor.x: short" if compact else "- indoor.x (weight 1): the long goal"

    monkeypatch.setattr(review_learning, "_quality", lambda: Quality())
    learning = review_learning.ReviewLearning.__new__(review_learning.ReviewLearning)
    learning.kind = "indoor"
    for window in WINDOWS:
        learning.window = window
        learning._goal_spec()
    assert seen == [True, True, False]  # compact for a small local window, full for a large one


# ------------------------------------------------------------------------- break down instead of overflowing

def test_a_window_too_small_for_one_object_stops_with_a_clear_message(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = _ToolLoopProvider(8192)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review, "_lang", lambda: "en")
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS), logger=lambda _m: None)
    assert report.status == "failed" and "too small" in report.reason and "8192" in report.reason
    assert "At least" in report.reason and provider.requests == []  # nothing was sent that could overflow


def test_a_batch_whose_question_does_not_fit_is_split_per_object(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = _ToolLoopProvider(65536, calls_per_turn=0)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)

    def tight(budget: dict[str, int], system: str, tools: list[Any], settings: Any) -> dict[str, Any]:
        return {"window": 65536, "prompt_budget": 2400, "max_output": 4096, "system": 0, "tools": 0, "tool_level": 0,
                "prompt": 730, "room": 1670, "batch_size": budget["batch_size"], "photos_per_batch": 2}

    monkeypatch.setattr(review, "fit_budget_to_room", tight)  # room for the question of about one object only
    logs: list[str] = []
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS), logger=logs.append)
    assert any("do not fit the context window" in line for line in logs)
    assert report.elements_checked == report.elements_total and report.context_overflows == 0
    batch_questions = [q for q in provider.turns if not q.startswith("Final check")]
    assert len(batch_questions) > 4  # the five walls and the other groups went in smaller pieces


@pytest.mark.parametrize("answer", ["review_line", "empty"])
def test_the_tool_limit_asks_for_the_answer_and_keeps_the_edits(answer: str, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    final = (say("Done.\nREVIEW " + json.dumps({"elements": [{"id": "W005", "verdict": "fixed", "reason": "0.15 m"}]}))
             if answer == "review_line" else say(""))  # an empty answer must not throw the edits away (no fresh retry)
    script = [call("set_wall_thickness", target="W005", thickness_m=0.15, reason="fit_surface measures 0.15 m"),
              call("element_fit", element_id="W001", reason="measure"),
              call("element_fit", element_id="W002", reason="measure"),
              call("element_fit", element_id="W003", reason="measure"),  # over the limit: refused, answer asked for
              final]
    provider = FakeProvider(script)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review, "tool_call_limit", lambda objects, *, defects=0: 3)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS), logger=lambda _m: None)
    assert report.applied_edits >= 1 and report.geometry_fixed >= 1  # the edit before the limit was kept
    assert any(message.content == agent_module.LIMIT_HINT for request in provider.requests for message in request)


def test_gpu_too_full_stops_the_review_with_the_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)

    class Ollama(FakeProvider):
        def list_models(self) -> list[ModelInfo]:
            return [ModelInfo("smtek/Qwen3.8-27B:Q3_K_XL", True, True, size_bytes=int(13.38 * 1024 ** 3),
                              context_length=262144)]

    provider = Ollama([])
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review, "_free_vram_gb", lambda: 9.0)
    monkeypatch.setattr(review, "_ollama_loaded", lambda _provider: {})
    report = review.run_review(project, LEVEL_ID, kind="indoor",
                               settings=_settings(provider="ollama", model="smtek/Qwen3.8-27B:Q3_K_XL"),
                               creds=dict(CREDS), logger=lambda _m: None)
    assert report.status == "failed" and "GPU" in report.reason and report.model == "smtek/Qwen3.8-27B:Q3_K_XL"
    assert provider.requests == []



# ------------------------------------------------------------------------------- score after the export

def _card(score: float, labels: float) -> Any:
    from samcloud.assistant.quality.model import Scorecard

    return Scorecard.from_dict({"kind": "indoor", "scope": LEVEL_ID, "score": score, "version": 1, "checks": [
        {"id": "indoor.dxf_labels", "title_de": "Beschriftung", "title_en": "Labels", "weight": 2, "score": labels,
         "passed": labels >= 1.0, "details": "", "element_ids": [] if labels >= 1.0 else ["R005"], "skipped": False},
        {"id": "indoor.walls", "title_de": "Wände", "title_en": "Walls", "weight": 5, "score": 1.0, "passed": True,
         "details": "", "element_ids": [], "skipped": False}]})


def test_score_after_is_measured_again_after_the_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import quality
    from samcloud.assistant.review import report_path
    from samcloud.dxf import ai_review

    project = tmp_path / "project"
    # what the review recorded: its "after" read the OLD export (R005 not labelled yet)
    quality.record_scorecards(project, LEVEL_ID, kind="indoor", before=_card(99.0, 1.0), after=_card(98.0, 0.9),
                              provider="ollama", model="m")
    report_path(project, LEVEL_ID).write_text(json.dumps([{"status": "ok", "score_before": 99.0, "score_after": 98.0}]),
                                               encoding="utf-8")
    monkeypatch.setattr(quality, "compute_scorecard", lambda project_dir, scope, kind, plan=None: _card(99.5, 1.0))
    review_box = {"status": "ok", "score_before": 99.0, "score_after": 98.0}
    logs: list[str] = []
    assert ai_review.rescore_after_export(project, LEVEL_ID, "indoor", review_box, logger=logs.append) == 99.5
    run = quality.read_runs(project, LEVEL_ID)[-1]
    assert run["score_after"] == 99.5 and run["delta"] == 0.5 and run["after_export"] is True
    assert run["regressed"] == [] and "indoor.dxf_labels" not in run["failing_after"]
    assert json.loads(report_path(project, LEVEL_ID).read_text(encoding="utf-8"))[-1]["score_after"] == 99.5
    assert review_box["score_after"] == 99.5 and any("after the export" in line for line in logs)
    # nothing to do without a review score; never raises
    assert ai_review.rescore_after_export(project, LEVEL_ID, "indoor", {"status": "failed"}) is None
    monkeypatch.setattr(quality, "compute_scorecard", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    assert ai_review.rescore_after_export(project, LEVEL_ID, "indoor", dict(review_box)) is None


def test_export_refreshes_realism_after_and_hygiene_in_both_reports(tmp_path, monkeypatch):
    from samcloud.assistant import quality
    from samcloud.assistant.quality.common import result, skipped
    from samcloud.assistant.quality.model import Scorecard, weighted_score
    from samcloud.assistant.review import report_path
    from samcloud.dxf.ai_review import rescore_after_export

    def site_card(realism, labels, roof):
        checks = [result("outdoor.facade_fit", realism), result("outdoor.labels", labels), roof]
        return Scorecard("outdoor", "site", weighted_score(checks), checks, seconds=0.0)

    missing = skipped("outdoor.roof_fit_strict", "time budget of the scorecard used up")
    before = site_card(0.7024, 0.5, result("outdoor.roof_fit_strict", 0.19))
    previous = site_card(0.7024, 0.5, result("outdoor.roof_fit_strict", 0.19))
    exported = site_card(0.7696, 1.0, missing)
    run = quality.record_scorecards(tmp_path, "site", kind="outdoor", before=before, after=previous,
                                    provider="local", model="test")
    review = {key: run[key] for key in ("score_before", "score_after", "realism_after", "hygiene_after")}
    review["status"] = "ok"
    path = report_path(tmp_path, "site")
    path.write_text(json.dumps([review]), encoding="utf-8")
    monkeypatch.setattr(quality, "compute_scorecard", lambda *args, **kwargs: exported)

    assert rescore_after_export(tmp_path, "site", "outdoor", review) == 88.48
    final = quality.read_runs(tmp_path, "site")[-1]
    for entry in (review, final, json.loads(path.read_text(encoding="utf-8"))[-1]):
        assert entry["realism_after"] == final["after"]["realism"] == 76.96
        assert entry["hygiene_after"] == final["after"]["hygiene"] == 100.0
        assert entry["score_before"] == 60.12
        assert entry["score_after"] == 88.48
    assert final["delta"] == 28.36
    assert final["improved"] == ["outdoor.facade_fit", "outdoor.labels"]
    assert final["regressed"] == []
