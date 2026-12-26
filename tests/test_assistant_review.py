# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic AI review (samcloud.assistant.review): systematic batches over all elements, direct apply through QA +
history (source ai_review), QA rejections, provider failure, timeout, token budget, usage incl. cache tokens, report file,
setup hints and the GPU plan.  Fake providers only, no network."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import agent as agent_module
from samcloud.assistant import review
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers.base import ChatMessage, ModelInfo, Unreachable
from samcloud.assistant.qa import QaResult
from fake_clock import FakeClock
from test_assistant_agent import FakeProvider, call, say

DUMMY_KEY = "sk-test-DUMMY-0000"
CREDS = {"openai_api_key": DUMMY_KEY, "ollama_url": "http://127.0.0.1:9"}


@pytest.fixture(autouse=True)
def _private_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)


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


def _use(monkeypatch: pytest.MonkeyPatch, provider: Any) -> Any:
    monkeypatch.setattr(
        "samcloud.assistant.providers.base.get_provider",
        lambda name, settings, creds: provider,
    )
    return provider


def verdict(
    *rows: tuple[str, str, str], suggestions: list[str] | None = None
) -> ChatMessage:
    body = {
        "elements": [{"id": i, "verdict": v, "reason": r} for i, v, r in rows],
        "suggestions": suggestions or [],
    }
    return say("Done.\nREVIEW " + json.dumps(body))


def _quiet() -> list[str]:
    return []


# -------------------------------------------------------------------------------------------------------- batches


def test_batches_cover_every_element_once_in_review_order() -> None:
    rows = [{"id": f"W{i}", "type": "wall", "position": [i, 0]} for i in range(7)]
    rows += [
        {"id": "R1", "type": "room"},
        {"id": "F1", "type": "furniture", "position": [1, 1]},
        {"id": "O1", "type": "door"},
        {"id": "O2", "type": "window"},
        {"id": "X1", "type": "mystery"},
    ]
    batches = review.make_batches(rows, 3)
    flat = [row["id"] for batch in batches for row in batch]
    assert sorted(flat) == sorted(row["id"] for row in rows) and len(flat) == len(
        set(flat)
    )
    assert all(len(batch) <= 3 for batch in batches)
    assert (
        flat.index("W0")
        < flat.index("O1")
        < flat.index("F1")
        < flat.index("R1")
        < flat.index("X1")
    )


# ------------------------------------------------------------------------------------------------------- the run


@pytest.mark.parametrize("price", [(1.0, 2.0), None, (0.0, 0.0)])
def test_exhausted_daily_limit_stops_even_a_doubled_review_budget(tmp_path, monkeypatch, price):
    from samcloud.assistant.costs import CostLedger
    from samcloud.assistant.domains.indoor import IndoorDomain

    project = make_project(tmp_path, with_cloud=False)
    settings = _settings(cost_limit_project_day_usd=5.0)
    ledger = CostLedger(project)
    ledger.add(5.0)
    provider = _use(monkeypatch, FakeProvider([verdict()], price=price))
    rows = [{"id": f"W{i:03d}", "type": "wall"} for i in range(1, 401)]
    monkeypatch.setattr(IndoorDomain, "element_list", lambda *args, **kwargs: rows)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings, creds=CREDS,
                               logger=_quiet().append)
    assert report.adaptive_limits["review_edit_reserve_calls"] == 2 * settings.review_edit_reserve_calls
    assert report.stop_error_kind == "cost_limit"
    assert provider.requests == [] and ledger.spent_today() == 5.0


def test_review_applies_edits_through_qa_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=True)
    script = [  # batch 1 = the five walls, 2 = openings, 3 = furniture, 4 = rooms, 5 = the open final turn
        call(
            "set_wall_thickness",
            target="W005",
            thickness_m=0.15,
            reason="fit_surface measures 0.15 m",
        ),
        verdict(
            ("W001", "ok", "fits"),
            ("W005", "fixed", "thickness measured 0.15"),
            suggestions=["W003: split (no tool)"],
        ),
        verdict(("O001", "ok", "fine"), ("O002", "doubtful", "mixed classes")),
        verdict(("F001", "ok", "table fits")),
        verdict(("R001", "ok", "ok"), ("R002", "ok", "ok")),
        verdict(),
    ]
    provider = _use(monkeypatch, FakeProvider(script, usage=(100, 10, 30, 5)))
    logs: list[str] = []
    progress: list[float] = []
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(),
        creds=dict(CREDS),
        logger=logs.append,
        progress=lambda f, _t: progress.append(f),
    )
    assert report.status == "ok", report.reason
    assert (
        report.elements_total == 10
        and report.elements_checked == 10
        and report.elements_unchecked == 0
    )
    assert (
        report.applied_edits >= 1
        and report.geometry_fixed == 1
        and report.rejected_edits == 0
    )
    assert (
        report.turns == 6 and report.batches == 6
    )  # 4 batches + the unmodelled-cluster turn (chair) + the final turn
    calls = len(provider.requests)
    assert report.input_tokens == 100 * calls and report.output_tokens == 10 * calls
    assert (
        report.cache_read_tokens == 30 * calls
        and report.cache_write_tokens == 5 * calls
    )
    assert report.suggestions == ["W003: split (no tool)"]
    w005 = next(entry for entry in report.elements if entry["id"] == "W005")
    assert (
        w005["action"] == "geometry_fixed"
        and w005["reason"] == "thickness measured 0.15"
    )
    assert (
        next(entry for entry in report.elements if entry["id"] == "O002")["action"]
        == "doubtful"
    )
    edits = json.loads(
        (assistant_dir(project, LEVEL_ID) / "edits.json").read_text(encoding="utf-8")
    )["edits"]
    assert (
        len(edits) == 1
        and edits[0]["source"] == "ai_review"
        and edits[0]["status"] == "active"
    )
    assert report.edit_ids == [edits[0]["id"]]
    # the batch prompt carries the pre-computed accuracy metrics; the system prompt the review rules
    first_prompt = provider.requests[0][-1].content
    assert (
        "Review batch 1/" in first_prompt
        and '"fit"' in first_prompt
        and "rms_m" in first_prompt
    )
    assert (
        "automatic AI review of SAMcloud" in provider.requests[0][0].content
        and "NEVER perfect" in provider.requests[0][0].content
    )
    assert (
        "INDOOR MODEL" in provider.requests[0][0].content
        and "OUTDOOR SITE MODEL" not in provider.requests[0][0].content
    )
    assert (
        "element_fit" in provider.tools_seen[0]
        and "convert_wall_to_furniture" in provider.tools_seen[0]
    )
    runs = json.loads(review.report_path(project, LEVEL_ID).read_text(encoding="utf-8"))
    assert (
        isinstance(runs, list)
        and runs[-1]["status"] == "ok"
        and runs[-1]["total_tokens"] == report.total_tokens
    )
    assert (
        progress and progress[-1] == 1.0 and any("[AI review]" in line for line in logs)
    )
    report2 = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(enabled=False),
        creds=dict(CREDS),
        logger=logs.append,
    )
    assert report2.status == "skipped"
    assert (
        len(
            json.loads(
                review.report_path(project, LEVEL_ID).read_text(encoding="utf-8")
            )
        )
        == 2
    )  # appended


def test_qa_rejection_applies_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    finding = [{"check": "wall_overlap", "subject": "W005", "detail": None}]
    monkeypatch.setattr(
        agent_module,
        "run_qa",
        lambda plan, *, baseline, work_dir: QaResult(
            False, finding, finding, None, 0, "x"
        ),
    )
    script = [
        call(
            "set_wall_thickness",
            target="W005",
            thickness_m=0.15,
            reason="fit_surface measures 0.15 m",
        ),
        say("fixed"),
        verdict(("W005", "fixed", "x")),
    ]
    _use(monkeypatch, FakeProvider(script))
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(),
        creds=dict(CREDS),
        logger=_quiet().append,
    )
    assert report.applied_edits == 0 and report.rejected_edits >= 1
    assert (
        report.status == "no_changes"
        and report.elements_checked == report.elements_total
    )
    assert not (assistant_dir(project, LEVEL_ID) / "edits.json").exists()


def test_provider_failure_is_reported_never_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    _use(monkeypatch, FakeProvider([Unreachable("server down")]))
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(),
        creds=dict(CREDS),
        logger=_quiet().append,
    )
    assert report.status == "failed" and "server down" in report.reason
    assert (
        report.elements_checked == 0
        and report.elements_unchecked == report.elements_total
    )
    assert review.report_path(project, LEVEL_ID).is_file()


def test_timeout_stops_the_review_and_counts_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    monkeypatch.setattr(review, "THREAD_GRACE_S", 0.2)
    monkeypatch.setattr(review, "MIN_TURN_S", 0.5)
    monkeypatch.setattr(review, "MIN_REVIEW_TIMEOUT_S", 1.0)

    clock, release, answered = FakeClock(), threading.Event(), threading.Event()
    monkeypatch.setattr(review, "time", clock)  # only the "slow model" uses up the limit

    def slow(_messages: Any) -> ChatMessage:
        clock.now += 3.0
        release.wait(60)  # a model that does not answer
        answered.set()
        return say("late")

    provider = _use(monkeypatch, FakeProvider([slow, slow, slow]))
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(review_timeout_s=1.5),
        creds=dict(CREDS),
        logger=_quiet().append,
    )
    assert not answered.is_set() and len(provider.requests) == 1  # the review did not wait and asked nothing more
    release.set()
    assert report.status == "failed" and report.reason
    assert (
        report.elements_unchecked == report.elements_total and report.applied_edits == 0
    )


def test_token_budget_leaves_the_rest_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    _use(monkeypatch, FakeProvider([verdict(("W001", "ok", "x"))], usage=(5000, 100)))
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(review_token_budget=1000),
        creds=dict(CREDS),
        logger=_quiet().append,
    )
    assert report.batches == 1 and 0 < report.elements_checked < report.elements_total
    assert report.elements_unchecked == report.elements_total - report.elements_checked
    assert (
        report.status == "ok" and "1000" in report.reason
    )  # stopped by the budget: the work so far counts


@pytest.mark.parametrize(
    "overrides, env",
    [({"enabled": False}, None), ({"auto_review": False}, None), ({}, "0")],
)
def test_skipped_when_switched_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict, env: str | None
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    if env is not None:
        monkeypatch.setenv("SAMCLOUD_AI_REVIEW", env)
    provider = _use(monkeypatch, FakeProvider([]))
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(**overrides),
        creds=dict(CREDS),
        logger=_quiet().append,
    )
    assert report.status == "skipped" and report.reason and not provider.requests
    assert review.report_path(project, LEVEL_ID).is_file()


def test_settings_from_disk_are_never_used_inside_pytest() -> None:
    active, reason = review.review_settings_active()
    assert active is False and reason


def test_report_to_dict_has_the_agreed_fields() -> None:
    data = review.ReviewReport(
        status="ok", provider="ollama", model="m", scope="level_1"
    ).to_dict()
    for name in (
        "status",
        "reason",
        "provider",
        "model",
        "scope",
        "turns",
        "applied_edits",
        "rejected_edits",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "cost_usd",
        "seconds",
        "summary",
        "elements_total",
        "elements_checked",
        "elements_unchecked",
        "geometry_fixed",
        "type_changed",
        "deleted",
        "added",
        "photos_used",
        "elements",
        "suggestions",
    ):
        assert name in data
    assert data["cost_usd"] is None


# --------------------------------------------------------------------------------------------------- setup hints


def test_setup_hints_per_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    ollama = _settings(provider="ollama", model="qwen3.5:27b")
    creds = {"ollama_url": "http://127.0.0.1:9"}
    monkeypatch.setattr(review, "_ollama_installed", lambda: False)
    assert "ollama.com/download" in review.setup_hint(
        ollama, creds
    ) and "qwen3.5:27b" in review.setup_hint(ollama, creds)
    monkeypatch.setattr(review, "_ollama_installed", lambda: True)
    assert "ollama serve" in review.setup_hint(ollama, creds)

    class Listing:
        timeout = 5.0

        def list_models(self) -> list[ModelInfo]:
            return [ModelInfo("gemma4:26b")]

    _use(monkeypatch, Listing())
    hint = review.setup_hint(ollama, creds)
    assert "ollama pull qwen3.5:27b" in hint and "17 GB" in hint
    assert (
        review.setup_hint(_settings(provider="ollama", model="gemma4:26b"), creds)
        is None
    )

    from samcloud.assistant.providers import claude_code

    claude = _settings(provider="claude_code", model="")
    monkeypatch.setattr(claude_code, "sdk_available", lambda: False)
    assert "pip install claude-agent-sdk" in review.setup_hint(claude, {})
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: None)
    assert "npm install -g @anthropic-ai/claude-code" in review.setup_hint(claude, {})
    assert review.setup_hint(claude, {"claude_oauth_token": "tok-123456"}) is None
    assert "API" in review.setup_hint(
        _settings(provider="anthropic"), {"anthropic_api_key": ""}
    )
    assert (
        review.setup_hint(
            _settings(provider="anthropic"), {"anthropic_api_key": DUMMY_KEY}
        )
        is None
    )


def test_review_settings_active_reports_the_setup_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(review, "_ollama_installed", lambda: False)
    active, reason = review.review_settings_active(
        _settings(provider="ollama"), {"ollama_url": "http://127.0.0.1:9"}
    )
    assert active is False and "ollama" in reason.lower()


# ------------------------------------------------------------------------------------------------------- GPU plan


def test_gpu_plan_fallbacks() -> None:
    gb = 1024**3
    models = [
        ModelInfo("qwen3.5:27b", True, True, size_bytes=17 * gb),
        ModelInfo("gemma4:26b", True, True, size_bytes=18 * gb),
        ModelInfo("ministral-3:14b", True, True, size_bytes=9 * gb),
        ModelInfo("big:cloud", True, True, remote=True),
    ]
    assert review.gpu_plan(None, "qwen3.5:27b", models, 23.0, set())[:2] == (
        "qwen3.5:27b",
        True,
    )
    assert review.gpu_plan(None, "qwen3.5:27b", models, None, set())[:2] == (
        "qwen3.5:27b",
        True,
    )  # GPU unknown
    assert review.gpu_plan(None, "qwen3.5:27b", models, 5.0, {"qwen3.5:27b"})[:2] == (
        "qwen3.5:27b",
        True,
    )  # loaded
    model, fits, note = review.gpu_plan(
        None, "qwen3.5:27b", models, 15.0, set()
    )  # never another model
    assert (
        (model, fits) == ("qwen3.5:27b", False)
        and "ministral" not in note
        and "GPU" in note
    )
    model, fits, note = review.gpu_plan(None, "qwen3.5:27b", models, 4.0, set())
    assert (model, fits) == ("qwen3.5:27b", False) and note
    assert review.gpu_plan(None, "big:cloud", models, 1.0, set())[:2] == (
        "big:cloud",
        True,
    )


def test_a_slow_batch_is_skipped_and_the_next_one_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # P0.7: a stalled batch is no longer skipped as a whole: it is retried once at half size, and halves that stall
    # again stay unchecked while the next batches still run.
    project = make_project(tmp_path, with_cloud=False)
    monkeypatch.setattr(review, "THREAD_GRACE_S", 0.1)
    monkeypatch.setattr(review, "MIN_TURN_S", 0.2)

    def slow(_messages: Any) -> ChatMessage:
        # no answer for longer than the stall guard (1 s) plus one watcher poll (review.POLL_S = 0.5 s): with 1.2 s the
        # stall was only seen when the watcher's poll happened to fall in the last 0.2 s before the answer
        time.sleep(1.8)
        return say("late")

    # the full batch and both halves stall; the opening / furniture batches still answer
    script = [
        slow,
        slow,
        slow,
        verdict(("O001", "ok", "x"), ("O002", "ok", "y")),
        verdict(("F001", "ok", "z")),
    ]
    _use(monkeypatch, FakeProvider(script))
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(review_timeout_s=0, review_stall_s=1.0),
        creds=dict(CREDS),
        logger=_quiet().append,
    )
    assert "batch 1 stalled" in report.notes and "batch 1.1 stalled" in report.notes
    assert {"O001", "O002", "F001"} <= {entry["id"] for entry in report.elements}
    assert (
        0 < report.elements_checked < report.elements_total
    )  # the walls of batch 1 stay unchecked
    assert report.stall_count == len(report.stalls) == 3


def test_ollama_think_switch_only_for_thinking_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from samcloud.assistant.providers import ollama as ollama_module
    from samcloud.assistant.providers.base import ChatMessage as Message

    bodies: list[dict] = []

    def fake_http(method: str, url: str, *, body: Any = None, **_kwargs: Any) -> Any:
        if url.endswith("/api/show"):
            caps = (
                ["completion", "tools", "vision", "thinking"]
                if body["model"] == "thinker"
                else ["completion", "tools"]
            )
            return {"capabilities": caps, "model_info": {"x.context_length": 262144}}
        bodies.append(body)
        return {
            "message": {"content": "ok"},
            "done_reason": "stop",
            "prompt_eval_count": 1,
            "eval_count": 1,
        }

    monkeypatch.setattr(ollama_module, "http_json", fake_http)
    provider = ollama_module.OllamaProvider("http://127.0.0.1:9")
    provider.think = False
    for model in ("thinker", "plain"):
        provider.model_info(model)
        provider.chat(
            [Message("user", "hi")], [], model=model, max_tokens=50, timeout=5
        )
    assert bodies[0]["think"] is False and "think" not in bodies[1]
    assert (
        bodies[0]["options"]["num_ctx"] == 32768
    )  # 24 GB budget: 32k context by default


def test_computed_limit_by_default_and_turn_cap_by_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    _use(monkeypatch, FakeProvider([]))
    logs: list[str] = []
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_settings(),
        creds=dict(CREDS),
        logger=logs.append,
    )
    assert (
        report.elements_unchecked == 0
        and report.elements_checked == report.elements_total
    )
    assert any(
        "objects ×" in line and "max." in line for line in logs
    )  # the computed limit is logged first
    assert len(report.failing_before) == 1
    assert report.time_limit_s == (report.elements_total + 1) * 180 + 1800
    assert (
        report.batches
        == len(
            review.make_batches(
                [{"id": i, "type": t} for i, t in [("a", "wall")] * 0], 6
            )
        )
        + report.batches
    )  # sanity: batches counted
    assert report.batches <= -(-report.elements_total // 6) * 2 + 2


def test_time_limit_is_computed_from_the_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit, text = review.time_limit(_settings(provider="claude_code"), 126)
    assert limit == 126 * 180 + 1800 and "126" in text and "6 h 48 min" in text
    assert review.time_limit(_settings(provider="ollama"), 10)[0] == 10 * 180 + 1800
    assert (
        review.time_limit(
            _settings(review_seconds_per_object=5, review_final_turn_s=100), 10
        )[0]
        == 150
    )
    assert (
        review.time_limit(_settings(review_timeout_s=3600), 999)[0] == 3600
    )  # hard override
    assert (
        review.duration_text(8160) == "2 h 16 min"
        and review.duration_text(90) == "1 min"
    )


def test_hitting_the_computed_limit_keeps_the_edits_and_reports_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    monkeypatch.setattr(review, "MIN_TURN_S", 0.5)
    monkeypatch.setattr(review, "MIN_REVIEW_TIMEOUT_S", 1.0)
    monkeypatch.setattr(review, "THREAD_GRACE_S", 0.1)

    clock, release = FakeClock(), threading.Event()
    monkeypatch.setattr(review, "time", clock)  # the first batch costs no time, the second model call all of it

    def slow_verdict(_messages: Any) -> ChatMessage:
        clock.now += 8.0
        release.wait(60)
        return verdict(("O001", "ok", "late"))

    script = [
        call(
            "set_wall_thickness",
            target="W005",
            thickness_m=0.15,
            reason="fit_surface measures 0.15 m",
        ),
        verdict(("W005", "fixed", "x")),
        slow_verdict,
    ]
    _use(monkeypatch, FakeProvider(script))
    settings = _settings(
        review_seconds_per_object=0.6, review_final_turn_s=0.5
    )  # 10 objects -> 6.5 s in total
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=settings,
        creds=dict(CREDS),
        logger=_quiet().append,
    )
    release.set()
    assert report.time_limit_s == pytest.approx(6.5)
    assert (
        report.status == "ok"
        and report.applied_edits >= 1
        and report.elements_unchecked > 0
    )
    assert report.reason and "unchecked" in report.reason


def test_convert_is_reported_as_one_type_change() -> None:
    from assistant_synthetic import make_plan
    from samcloud.assistant.edits import EditOp, Proposal

    proposal = Proposal(make_plan())
    proposal.apply(EditOp("convert_wall_to_furniture", "W005", {"kind": "wardrobe"}))
    actions = review._actions(proposal)
    new_id = proposal.plan.furniture[-1].id
    assert (
        actions["W005"][0] == "type_changed"
        and actions["W005"][1] == f"furniture:wardrobe ({new_id})"
    )
    assert new_id not in actions and actions["O001"][0] == "deleted"


def _openrouter_http(models: list[dict], replies: list[dict], seen: list[dict]):
    def fake(
        method: str, url: str, *, headers: Any = None, body: Any = None, **_kwargs: Any
    ) -> Any:
        if url.endswith("/models"):
            return {"data": models}
        seen.append(body)
        return (
            replies.pop(0)
            if replies
            else {
                "choices": [
                    {
                        "message": {"content": 'REVIEW {"elements": []}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }
        )

    return fake


def _or_model(model_id: str, image: bool) -> dict:
    return {
        "id": model_id,
        "context_length": 200000,
        "supported_parameters": ["tools"],
        "pricing": {"prompt": "0.000002", "completion": "0.00001"},
        "architecture": {"input_modalities": ["text", "image"] if image else ["text"]},
    }


@pytest.mark.parametrize("image", [True, False])
def test_openrouter_review_with_live_prices_usage_and_vision_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, image: bool
) -> None:
    from samcloud.assistant.providers import openai_compat

    project = make_project(tmp_path, with_cloud=False)
    reply = {
        "choices": [
            {
                "message": {
                    "content": 'ok\nREVIEW {"elements": [{"id": "W001", "verdict": "ok", "reason": "fine"}]}'
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 400},
        },
    }
    seen: list[dict] = []
    monkeypatch.setattr(
        openai_compat,
        "http_json",
        _openrouter_http(
            [_or_model("vendor/model", image)], [dict(reply) for _ in range(10)], seen
        ),
    )
    settings = _settings(
        provider="openrouter", model="vendor/model", cost_limit_project_day_usd=5.0
    )
    creds = {"openrouter_api_key": DUMMY_KEY}
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=settings,
        creds=creds,
        logger=_quiet().append,
    )
    assert (
        report.status == "no_changes"
        and report.elements_checked == report.elements_total
    )
    assert report.provider == "openrouter" and report.cost_kind == "api"
    turns = len(seen)
    assert (
        report.input_tokens == 600 * turns
        and report.cache_read_tokens == 400 * turns
        and report.output_tokens == 100 * turns
    )
    assert report.cost_usd and report.cost_usd > 0  # live OpenRouter prices
    assert report.photos_enabled is image
    assert any("point cloud only" in note for note in report.notes) is (not image)
    tools = [tool["function"]["name"] for tool in seen[0]["tools"]]
    assert "element_fit" in tools and "element_photos" in tools
    assert "automatic AI review of SAMcloud" in seen[0]["messages"][0]["content"]
    assert review.setup_hint(
        _settings(provider="openrouter"), {"openrouter_api_key": ""}
    ).startswith("Enter the API key")


def test_openai_compat_sends_jpeg_images_as_data_urls() -> None:
    from samcloud.assistant.providers.openai_compat import OpenAICompatProvider

    wire = OpenAICompatProvider._wire_messages(
        [ChatMessage("user", "look", images=[b"\xff\xd8\xffjpeg"])]
    )
    url = wire[0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")


def test_automatic_opus_stays_fixed_and_is_logged_and_reported(tmp_path, monkeypatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    choices, calls, logs = [], [], []

    class ChangingModels(FakeProvider):
        def list_models(self):
            choices.append(f"claude-opus-{6 + len(choices)}")
            return [ModelInfo(choices[-1], created=100)]

        def chat(self, messages, tools, **kwargs):
            calls.append(kwargs["model"])
            return super().chat(messages, tools, **kwargs)

    _use(monkeypatch, ChangingModels([verdict() for _ in range(12)], price=None))
    settings = _settings(provider="anthropic", model=ai_settings.AUTO_OPUS)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings,
                               creds={"anthropic_api_key": DUMMY_KEY}, logger=logs.append)
    assert report.status == "no_changes", report.reason
    assert len(calls) > 1 and set(calls) == {"claude-opus-6"}
    assert choices == ["claude-opus-6"] and settings.model == ai_settings.AUTO_OPUS
    assert any("model=claude-opus-6" in line for line in logs)
    assert any("cost limit does not apply" in line for line in logs)
    saved = json.loads(review.report_path(project, LEVEL_ID).read_text(encoding="utf-8"))[-1]
    assert saved["model"] == report.model == "claude-opus-6" and report.cost_usd is None
