# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Chat apply mode "Auto", the "better / not better" feedback and the persistent review session the chat continues.

Fake providers and a fake claude-agent-sdk only (no network, no CLI); the Auto measurements are replaced by fixed
numbers so the rule itself is tested (the real scorecard / realism code has its own tests)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.app.i18n import t
from samcloud.assistant import agent as agent_module
from samcloud.assistant import auto_apply
from samcloud.assistant import review_session
from samcloud.assistant import score_guard
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.knowledge import paths as knowledge_paths
from samcloud.assistant.knowledge.store import NEGATIVE_HEAD, all_lessons
from samcloud.assistant.paths import plan_model_path
from samcloud.assistant.providers import claude_code
from samcloud.assistant.providers.base import BadResponse, ModelInfo, ToolCall, Usage
from samcloud.assistant.service import AssistantService
from samcloud.bim.plan_model import load_plan_model
from test_assistant_agent import FakeProvider, call, say
from test_assistant_claude_code import ResultMessage, fake_sdk
from test_assistant_service import DOOR, _base_door_08, _write_project_ai_review, config, project, service, use  # noqa: F401

KNOWLEDGE_SYNC = "SAMCLOUD_AI_KNOWLEDGE_SYNC"


@pytest.fixture(autouse=True)
def _knowledge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Private lesson / script store, lessons captured in the calling thread."""
    folder = tmp_path / "knowledge"
    monkeypatch.setenv(knowledge_paths.ENV_KNOWLEDGE_DIR, str(folder))
    monkeypatch.setenv(KNOWLEDGE_SYNC, "1")
    return folder


def _measure(monkeypatch: pytest.MonkeyPatch, *, realism: tuple[float, float] | None = (80.0, 80.0),
             hygiene: tuple[float, float] | None = (90.0, 90.0), photo: tuple[float, float] | None = None) -> list[Any]:
    """Fixed Auto numbers: the scorecards become markers, the paired headline scores and the photo realism are given."""
    seen: list[Any] = []

    def fake_card(project: Path, level_id: str, kind: str, model: Any) -> Any:
        seen.append(model)
        return {"model": model}

    def fake_pairs(before: Any, after: Any, group: str | None = None) -> tuple[float, float] | None:
        return {"realism": realism, "hygiene": hygiene}.get(str(group))

    monkeypatch.setattr(auto_apply, "scorecard", fake_card)
    monkeypatch.setattr(score_guard, "paired_scores", fake_pairs)
    monkeypatch.setattr(auto_apply, "photo_realism", lambda *args, **kwargs: photo)
    return seen


# ------------------------------------------------------------------------------------------------- Auto rule
def test_wish_kind_is_classified_from_the_ops() -> None:
    assert auto_apply.wish_kind([{"op": "rename_room"}]) == "rename"
    assert auto_apply.wish_kind([{"op": "delete_wall"}, {"op": "delete_opening"}]) == "delete"
    assert auto_apply.wish_kind([{"op": "set_furniture_class"}]) == "type"
    assert auto_apply.wish_kind([{"op": "rename_room"}, {"op": "delete_furniture"}]) == "cosmetic"
    assert auto_apply.wish_kind([{"op": "rename_room"}, {"op": "move_wall"}]) is None
    assert auto_apply.wish_kind([]) is None


def test_judge_rule() -> None:
    better = auto_apply.judge({"realism_photo": (60.0, 62.0), "hygiene": (90.0, 90.0)}, None)
    assert better.apply and better.reason == "better"
    worse = auto_apply.judge({"realism_photo": (60.0, 62.0), "hygiene": (90.0, 89.0)}, "rename")
    assert not worse.apply and worse.reason == "regression" and worse.regressions == ["hygiene"]
    neutral = auto_apply.judge({"realism": (80.0, 80.0), "hygiene": (90.0, 90.0)}, None)
    assert not neutral.apply and neutral.reason == "not_better"
    rename = auto_apply.judge({"realism": (80.0, 80.0), "hygiene": (90.0, 90.0)}, "rename")
    assert rename.apply and rename.reason == "cosmetic"
    assert auto_apply.judge({}, None).reason == "unmeasured"


def test_auto_applies_an_improving_edit(project: Path, service: AssistantService,  # noqa: F811
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    _write_project_ai_review(project, apply_mode="auto")
    _base_door_08(project)
    seen = _measure(monkeypatch, photo=(61.0, 63.5))
    use(monkeypatch, FakeProvider([call("set_opening", target="O001", width_m=0.9), say("Tür 0.90 m.")]))
    result = service.ask("mach diese Tür 90 cm breit", [DOOR])
    assert result.applied is True and result.edit_id and service.pending() is None
    assert len(seen) == 2  # base and proposal measured on copies
    assert result.auto["reason"] == "better" and result.auto["applied"] is True
    assert result.auto["metrics"]["realism_photo"] == [61.0, 63.5]
    assert "photo realism 61.0 → 63.5" in result.auto["text"] and result.auto["text"].startswith("Auto: applied")
    door = next(o for o in load_plan_model(plan_model_path(project, LEVEL_ID)).openings if o.id == "O001")
    assert door.width_m == pytest.approx(0.9)
    record = next(edit for edit in service.edits() if edit["id"] == result.edit_id)
    assert record["auto"]["reason"] == "better"  # visible in the history column
    assert service.chat()[-1]["meta"]["auto"]["applied"] is True


def test_auto_keeps_a_regressing_edit_as_proposal_with_the_reason(project: Path, service: AssistantService,  # noqa: F811
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    _write_project_ai_review(project, apply_mode="auto")
    original = _base_door_08(project)
    _measure(monkeypatch, realism=(80.0, 78.4), photo=(61.0, 63.0))
    use(monkeypatch, FakeProvider([call("set_opening", target="O001", width_m=0.9), say("Tür 0.90 m.")]))
    result = service.ask("mach diese Tür 90 cm breit", [DOOR])
    assert result.applied is False and service.pending() is result
    assert plan_model_path(project, LEVEL_ID).read_bytes() == original
    assert result.auto["reason"] == "regression" and result.auto["regressions"] == ["realism"]
    assert "kept as proposal" in result.auto["text"] and "point-cloud realism 80.0 → 78.4" in result.auto["text"]
    assert service.edits() == []


def test_auto_applies_a_neutral_rename(project: Path, service: AssistantService,  # noqa: F811
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    _write_project_ai_review(project, apply_mode="auto")
    _measure(monkeypatch)  # nothing changes in the numbers
    use(monkeypatch, FakeProvider([call("rename_room", target="R002", name="Gast", name_en="Guest room"), say("Gast.")]))
    result = service.ask("nenne den Raum Gast", [])
    assert result.applied is True and result.auto["reason"] == "cosmetic" and result.auto["wish"] == "rename"
    assert load_plan_model(plan_model_path(project, LEVEL_ID)).rooms[1].name == "Gast"


def test_auto_keeps_a_neutral_geometry_edit(project: Path, service: AssistantService,  # noqa: F811
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    _write_project_ai_review(project, apply_mode="auto")
    _base_door_08(project)
    _measure(monkeypatch)
    use(monkeypatch, FakeProvider([call("set_opening", target="O001", width_m=0.9), say("Tür 0.90 m.")]))
    result = service.ask("mach diese Tür 90 cm breit", [DOOR])
    assert result.applied is False and result.auto["reason"] == "not_better"
    assert "not measurably better" in result.auto["text"]


# ------------------------------------------------------------------------------------------- better / not better
def _apply_rename(project: Path, service: AssistantService, monkeypatch: pytest.MonkeyPatch) -> str:
    _write_project_ai_review(project, apply_mode="yes")
    use(monkeypatch, FakeProvider([call("rename_room", target="R002", name="Gast", name_en="Guest room"), say("Gast.")]))
    result = service.ask("nenne den Schlafraum Gast", [])
    assert result.applied is True
    return str(result.edit_id)


def test_not_better_undoes_and_stores_a_negative_lesson(project: Path, service: AssistantService,  # noqa: F811
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    edit_id = _apply_rename(project, service, monkeypatch)
    positive = [lesson for lesson in all_lessons("indoor", source="user_chat") if NEGATIVE_HEAD not in lesson.text]
    assert positive and positive[0].active  # the wish was learned when it was applied
    outcome = service.feedback(edit_id, False)
    assert outcome["undone"] is True and outcome["feedback"] == "not_better"
    record = next(edit for edit in service.edits() if edit["id"] == edit_id)
    assert record["status"] == "undone" and record["feedback"]["value"] == "not_better"
    assert load_plan_model(plan_model_path(project, LEVEL_ID)).rooms[1].name == "Schlafen"
    lessons = all_lessons("indoor", source="user_chat")
    negative = [lesson for lesson in lessons if NEGATIVE_HEAD in lesson.text]
    assert len(negative) == 1 and "rename_room" in negative[0].text and negative[0].active
    old = next(lesson for lesson in lessons if lesson.id == positive[0].id)
    assert old.status == "disabled" and old.hurt == 1


def test_better_counts_the_lesson_as_helped(project: Path, service: AssistantService,  # noqa: F811
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    edit_id = _apply_rename(project, service, monkeypatch)
    outcome = service.feedback(edit_id, True)
    assert outcome == {"edit_id": edit_id, "feedback": "better", "undone": False, "slots": []}
    record = next(edit for edit in service.edits() if edit["id"] == edit_id)
    assert record["status"] == "active" and record["feedback"]["value"] == "better"
    lesson = next(lesson for lesson in all_lessons("indoor", source="user_chat") if NEGATIVE_HEAD not in lesson.text)
    assert lesson.helped == 1 and lesson.active
    assert not [lesson for lesson in all_lessons("indoor") if NEGATIVE_HEAD in lesson.text]


def test_feedback_records_the_slot_signal_for_the_harvest(project: Path, service: AssistantService,  # noqa: F811
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.scripts import library

    _write_project_ai_review(project, apply_mode="yes")
    use(monkeypatch, FakeProvider([call("move_furniture", target="F001", dx_m=0.05, dy_m=0.0), say("Tisch verschoben.")]))
    result = service.ask("schieb den Tisch 5 cm nach rechts", [])
    assert result.applied is True
    outcome = service.feedback(str(result.edit_id), True)
    assert outcome["slots"] == ["desk_under_monitor"]
    assert library.feedback_stats("desk_under_monitor") == {"positive": 1, "negative": 0}
    rows = library.feedback_path("desk_under_monitor").read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[-1])
    assert row["signal"] == 1 and row["ops"] == ["move_furniture"] and row["edit"] == result.edit_id
    assert library.read_ledger("desk_under_monitor") == []  # the tournament ledger stays untouched
    use(monkeypatch, FakeProvider([call("move_furniture", target="F001", dx_m=-0.05, dy_m=0.0), say("zurück.")]))
    second = service.ask("schieb den Tisch zurück", [])
    assert service.feedback(str(second.edit_id), False)["slots"] == ["desk_under_monitor"]
    assert library.feedback_stats("desk_under_monitor") == {"positive": 1, "negative": 1}


def test_slots_for_edit_needs_an_unambiguous_match() -> None:
    from samcloud.assistant.scripts import library

    assert library.slots_for_edit("indoor", [{"op": "set_room_heights"}]) == ["ceiling"]
    assert library.slots_for_edit("indoor", [{"op": "move_furniture"}]) == []  # several furniture slots, no rows
    rows = [{"type": "furniture", "label": "Küche Spüle"}]
    assert library.slots_for_edit("indoor", [{"op": "move_furniture"}], rows) == ["kitchen_run"]
    assert library.slots_for_edit("indoor", [{"op": "rename_room"}]) == []


def test_feedback_refuses_an_edit_that_is_not_active(project: Path, service: AssistantService,  # noqa: F811
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.history import HistoryError

    edit_id = _apply_rename(project, service, monkeypatch)
    service.undo(edit_id)
    with pytest.raises(HistoryError) as error:
        service.feedback(edit_id, True)
    assert error.value.key == "assistant.history.not_active"


# ------------------------------------------------------------------------------------------- persistent session
def test_claude_code_resume_option(monkeypatch: pytest.MonkeyPatch) -> None:
    record: dict[str, Any] = {}
    sdk = fake_sdk([{"text": "OK", "result": ResultMessage(result="OK")}] * 2, record)
    monkeypatch.setattr(claude_code.ClaudeCodeProvider, "_sdk", staticmethod(lambda: sdk))
    provider = claude_code.ClaudeCodeProvider(oauth_token="")
    run = provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=30, resume="sess-0")
    assert record["options"]["resume"] == "sess-0" and run.resumed is True and run.session_id == "sess-1"
    provider.run_agent("s", "q2", [], None, model="claude-opus-5-5", timeout=30)
    assert "resume" not in record["options"]
    assert review_session.supports_resume(provider)


def test_installed_sdk_supports_resume() -> None:
    pytest.importorskip("claude_agent_sdk")
    assert claude_code.sdk_supports_resume() is True


class Agentic:
    """Agentic fake provider (Claude subscription stand-in) that records resume / system and renames a room."""

    name = "claude_code"
    agentic = True

    def __init__(self, *, fail_resume: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.outcomes: list[Any] = []
        self.fail_resume = fail_resume

    def model_info(self, model: str) -> Any:
        return ModelInfo(model, True, True, context_length=200000)

    def run_agent(self, system, prompt, tools, handler, *, model, max_tokens, timeout, max_turns, followup,
                  effort=None, resume=None):
        self.calls.append({"system": system, "prompt": prompt, "resume": resume, "tools": [spec.name for spec in tools]})
        if resume and self.fail_resume:
            raise BadResponse("No conversation found with session ID")
        content, error = handler(ToolCall("t1", "rename_room", {"target": "R002", "name": "Gast", "name_en": "Guest room"}))
        self.outcomes.append((content, error))
        followup("done")
        return claude_code.AgentRun(text="Gast.", usage=Usage(1, 1), num_turns=1, session_id=f"sess-{len(self.calls)}",
                                    resumed=bool(resume))


def _store_review_session(project: Path, *, provider: str = "claude_code", model: str = "claude-opus-5-5",
                          session_id: str = "sess-review", tools: list[str] | None = None) -> None:
    review_session.remember_review(project, LEVEL_ID, kind="indoor", provider=provider, model=model,
                                   session_id=session_id, tools=tools or [],
                                   summary="AI review summary of indoor level_1.\nOpen todo list:\n- W003: gap")


def test_review_session_file_has_no_secrets(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    review_session.save(project, LEVEL_ID, provider="claude_code", summary="x", oauth_token="secret-value",
                        nested={"api_key": "k", "ok": 1})
    text = review_session.session_path(project, LEVEL_ID).read_text(encoding="utf-8")
    assert "secret-value" not in text and "api_key" not in text and '"ok": 1' in text
    assert review_session.session_path(project, LEVEL_ID).parent.parts[-3:] == ("products", "assistant", LEVEL_ID)


def test_chat_resumes_the_review_session_and_remembers_the_new_one(tmp_path: Path, config: Path,  # noqa: F811
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=False)
    _store_review_session(project)
    _write_project_ai_review(project, provider="claude_code", model="claude-opus-5-5", apply_mode="no")
    monkeypatch.setattr(ai_settings, "is_configured", lambda settings, creds: True)
    provider = Agentic()
    monkeypatch.setattr(agent_module, "get_provider", lambda name, settings, creds: provider)
    svc = AssistantService(project, LEVEL_ID)
    svc.discard()
    result = svc.ask("nenne den Raum Gast", [])
    assert result.error is None and result.session_resumed is True and not result.session_seeded
    assert provider.calls[0]["resume"] == "sess-review"
    assert review_session.SEED_HEAD not in provider.calls[0]["system"]
    stored = review_session.load(project, LEVEL_ID)
    assert stored["session_id"] == "sess-1" and stored["review_session_id"] == "sess-review"
    assert "rename_room" in stored["tools"] and stored["summary"].startswith("AI review summary")
    assert svc.chat()[-1]["meta"]["session"] == {"resumed": True, "seeded": False}
    svc.discard()
    svc.ask("und nochmal", [])
    assert provider.calls[1]["resume"] == "sess-1"  # the next chat turn continues the chat's session


def test_chat_seeds_a_new_session_when_the_provider_differs(project: Path, service: AssistantService,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    _store_review_session(project)  # the review ran on the Claude subscription, the chat uses OpenAI
    provider = use(monkeypatch, FakeProvider([say("ok")]))
    result = service.ask("was ist offen?", [])
    assert result.error is None and result.session_seeded is True and result.session_resumed is False
    system = provider.requests[0][0].content
    assert review_session.SEED_HEAD in system and "W003: gap" in system
    assert review_session.load(project, LEVEL_ID)["session_id"] == "sess-review"  # untouched by other providers


def test_resume_failure_falls_back_to_a_seeded_session(tmp_path: Path) -> None:
    from samcloud.assistant.agent import run_turn
    from samcloud.assistant.domains.indoor import IndoorDomain

    project = make_project(tmp_path, with_cloud=False)
    _store_review_session(project)
    session = review_session.chat_session(project, LEVEL_ID, "claude_code", "claude-opus-5-5")
    assert session is not None and session.resume_id == "sess-review"
    provider = Agentic(fail_resume=True)
    settings = ai_settings.AssistantSettings(provider="claude_code", model="claude-opus-5-5", full_control=True)
    result = run_turn(project=project, level_id=LEVEL_ID, prompt="Raum umbenennen", selection=[], settings=settings,
                      creds={}, provider=provider, domain=IndoorDomain(project, LEVEL_ID), tier="full", session=session)
    assert result.error is None and result.summary
    assert [call["resume"] for call in provider.calls] == ["sess-review", None]
    assert review_session.SEED_HEAD in provider.calls[1]["system"]
    assert session.fallback == "resume_failed" and session.seeded and not session.resumed
    assert result.session_seeded is True and result.session_id == "sess-2"


def test_incompatible_tools_or_other_model_seed_instead_of_resuming(tmp_path: Path) -> None:
    from samcloud.assistant.agent import run_turn
    from samcloud.assistant.domains.indoor import IndoorDomain

    project = make_project(tmp_path, with_cloud=False)
    _store_review_session(project, tools=["element_fit"])  # the chat offers more tools than that session had
    session = review_session.chat_session(project, LEVEL_ID, "claude_code", "claude-opus-5-5")
    provider = Agentic()
    settings = ai_settings.AssistantSettings(provider="claude_code", model="claude-opus-5-5", full_control=True)
    run_turn(project=project, level_id=LEVEL_ID, prompt="Raum umbenennen", selection=[], settings=settings, creds={},
             provider=provider, domain=IndoorDomain(project, LEVEL_ID), tier="full", session=session)
    assert provider.calls[0]["resume"] is None and review_session.SEED_HEAD in provider.calls[0]["system"]
    assert session.fallback == "tools"
    other = review_session.chat_session(project, LEVEL_ID, "claude_code", "claude-sonnet-5-5")
    assert other.resume_id == "" and other.seed.startswith(review_session.SEED_HEAD)


def test_review_final_session_is_stored_for_the_chat(tmp_path: Path) -> None:
    from samcloud.assistant import review

    project = make_project(tmp_path, with_cloud=False)
    report = review.ReviewReport(provider="claude_code", model="claude-opus-5-5", scope=LEVEL_ID, kind="indoor")
    entries = {"W001": {"action": "doubtful", "type_before": "wall", "reason": "maybe a cabinet front"},
               "W002": {"action": "geometry_fixed", "type_before": "wall"}}
    todo = [{"id": "W003", "issue": "gap to the corner", "priority": 1}, {"id": "W002", "issue": "fixed", "priority": 2}]
    session, summary = review._final_session_start("indoor", LEVEL_ID, entries, todo, {"W001": "dossier text"}, None,
                                                   report, False)
    assert session is not None and summary.startswith("REVIEW SUMMARY")
    assert "W003: gap to the corner" in summary and "W001" in summary and "W002: fixed" not in summary
    assert "maybe a cabinet front" in summary and "Dossiers (1 objects" in summary
    session.session_id = "sess-final"
    session.tools = ["element_fit", "rename_room"]
    review._final_session_store(project, LEVEL_ID, "indoor", report, Agentic(), session, summary, None)
    stored = review_session.load(project, LEVEL_ID)
    assert stored["provider"] == "claude_code" and stored["session_id"] == "sess-final"
    assert stored["tools"] == ["element_fit", "rename_room"] and stored["summary"] == summary
    assert report.session["session_ids"] == ["sess-final"] and report.session["resumable"] is True
    assert report.to_dict()["session"]["file"] == review_session.FILENAME
    # a provider that cannot resume: only the summary is kept (the chat is seeded with it)
    report2 = review.ReviewReport(provider="ollama", model="qwen", scope=LEVEL_ID, kind="indoor")
    review._final_session_store(project, LEVEL_ID, "indoor", report2, FakeProvider([]), session, summary, None)
    stored = review_session.load(project, LEVEL_ID)
    assert stored["session_id"] == "" and stored["provider"] == "ollama" and report2.session["resumable"] is False


# ------------------------------------------------------------------------------------------------------ locales
NEW_KEYS = [
    "assistant.auto.applied_better", "assistant.auto.applied_cosmetic", "assistant.auto.kept_regression",
    "assistant.auto.kept_not_better", "assistant.auto.kept_unmeasured", "assistant.auto.kept_failed",
    "assistant.auto.metric_line", "assistant.auto.no_numbers", "assistant.auto.metric.realism_photo",
    "assistant.auto.metric.realism", "assistant.auto.metric.hygiene", "assistant.auto.wish.rename",
    "assistant.auto.wish.delete", "assistant.auto.wish.type", "assistant.auto.wish.text",
    "assistant.auto.wish.cosmetic", "assistant.feedback.question", "assistant.feedback.better",
    "assistant.feedback.not_better", "assistant.feedback.saved_better", "assistant.feedback.saved_not_better",
    "assistant.feedback.badge_better", "assistant.feedback.badge_not_better", "assistant.apply_mode.auto_note",
    "assistant.model_picker.apply_auto_note",
]


def _lookup(data: dict[str, Any], key: str) -> Any:
    node: Any = data
    for part in key.split(".")[1:]:
        node = node[part]
    return node


def test_new_locale_keys_exist_in_german_and_english() -> None:
    import re

    root = Path(__file__).resolve().parents[1] / "samcloud" / "app" / "locales"
    texts = {lang: json.loads((root / lang / "assistant.json").read_text(encoding="utf-8")) for lang in ("de", "en")}
    for key in NEW_KEYS:
        de, en = _lookup(texts["de"], key), _lookup(texts["en"], key)
        assert isinstance(de, str) and de and isinstance(en, str) and en, key
        assert set(re.findall(r"{(\w+)}", de)) == set(re.findall(r"{(\w+)}", en)), key
    assert "coming soon" not in _lookup(texts["en"], "assistant.apply_mode.auto_note")
    assert t("assistant.feedback.better") == "Better"


# ------------------------------------------------------------------------------------------------------------ panel
@pytest.mark.anyio
async def test_panel_feedback_buttons_not_better_undoes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_assistant_panel import _ask, _dxf_user, _enable_assistant, _eventually, _has, _project, _record_jobs, _use

    jobs = _record_jobs(monkeypatch)
    _enable_assistant()
    project = _project(tmp_path, ifc=False)
    _write_project_ai_review(project, apply_mode="yes")
    _use(monkeypatch, FakeProvider([call("rename_room", target="R002", name="Gast", name_en="Guest room"), say("Gast.")]))
    service = AssistantService(project, LEVEL_ID)
    async with _dxf_user(project, monkeypatch) as user:
        await _ask(user, "Raum umbenennen", "Gast.")
        await user.should_see(marker="assistant-applied")
        await _eventually(lambda: _has(user, "assistant-applied-feedback-not-better"))
        edit_id = service.edits()[0]["id"]
        assert _has(user, f"assistant-edit-{edit_id}-feedback-better")  # also in the history column
        exports = len(jobs)
        user.find(marker="assistant-applied-feedback-not-better").click()
        await _eventually(lambda: [edit["status"] for edit in service.edits()] == ["undone"])
        await _eventually(lambda: (service.edits()[0].get("feedback") or {}).get("value") == "not_better")
        assert load_plan_model(plan_model_path(project, LEVEL_ID)).rooms[1].name == "Schlafen"
        await _eventually(lambda: _has(user, f"assistant-edit-{edit_id}-verdict-not_better"))  # the verdict badge
        await _eventually(lambda: len(jobs) > exports)  # the exports run again after the undo
    lessons = all_lessons("indoor", source="user_chat")
    assert any(NEGATIVE_HEAD in lesson.text for lesson in lessons)


@pytest.mark.anyio
async def test_panel_better_keeps_the_change_and_shows_the_auto_numbers(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from test_assistant_panel import _ask, _dxf_user, _element, _enable_assistant, _eventually, _has, _project, \
        _record_jobs, _use

    _record_jobs(monkeypatch)
    _enable_assistant()
    project = _project(tmp_path, ifc=False)
    _write_project_ai_review(project, apply_mode="auto")
    _measure(monkeypatch, photo=(50.0, 52.0))
    _use(monkeypatch, FakeProvider([call("rename_room", target="R002", name="Gast", name_en="Guest room"), say("Gast.")]))
    service = AssistantService(project, LEVEL_ID)
    async with _dxf_user(project, monkeypatch) as user:
        await _ask(user, "Raum umbenennen", "Gast.")
        await _eventually(lambda: _has(user, "assistant-auto"))
        assert "photo realism 50.0 → 52.0" in _element(user, "assistant-auto").text
        await _eventually(lambda: _has(user, "assistant-applied-feedback-better"))
        user.find(marker="assistant-applied-feedback-better").click()
        await _eventually(lambda: service.edits()[0].get("feedback", {}).get("value") == "better")
        assert service.edits()[0]["status"] == "active"
        await _eventually(lambda: _has(user, "assistant-applied-verdict-better"))
        assert not _has(user, "assistant-applied-feedback-not-better")
