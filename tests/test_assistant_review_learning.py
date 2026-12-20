# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wiring of the self-improving AI review (samcloud.assistant.review_learning in samcloud.assistant.review): the quality
score before / after in the report, the goal + failing checks in the prompt, lessons read and stored, lesson outcomes,
script calls routed through the normal QA gate, the prompt budget per provider window, and the chat wish -> lesson path
of samcloud.assistant.service.  Fake providers and a fake quality package only, no network, temp folders only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import agent as agent_module
from samcloud.assistant import knowledge, prompts_review, review, review_learning
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.knowledge import capture, insights, paths, store
from samcloud.assistant.qa import QaResult
from samcloud.assistant.quality.model import Check, Scorecard
from test_assistant_agent import FakeProvider, call, say

CREDS = {"openai_api_key": "sk-test-DUMMY-0000", "openrouter_api_key": "sk-or-test-DUMMY", "anthropic_api_key": "sk-ant-test-DUMMY"}
LESSON = "A thin partition wall measured from both faces keeps the thickness measured between the two faces."


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.delenv("SAMCLOUD_AI_SCRIPTS", raising=False)
    from samcloud.assistant.scripts import config as script_config
    from samcloud.assistant.scripts import store as script_store

    monkeypatch.setattr(script_store, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(script_config, "_paths", lambda: (ai_settings.DEFAULTS_PATH, tmp_path / "user.yaml"))
    return tmp_path


class FakeQuality:
    """Stands in for samcloud.assistant.quality: one score per call (before, the final turn, after), N failing checks."""

    def __init__(self, scores: list[float], *, failing: int = 1, ids: list[str] | None = None) -> None:
        self.scores = list(scores)
        self.failing = failing
        self.ids = list(ids or ["W005"])
        self.calls = 0
        self.records: list[dict[str, Any]] = []

    def compute_scorecard(self, project_dir: Path, scope: str, *, kind: str, plan: Any = None) -> Scorecard:
        score = self.scores[min(self.calls, len(self.scores) - 1)]
        self.calls += 1
        checks = [Check(id=f"{kind}.check_{index:02d}", title_de=f"Prüfung {index}", title_en=f"Check {index}",
                        weight=10.0 - index * 0.5, score=0.4, passed=False,
                        details=f"check {index} fails for these elements", element_ids=list(self.ids))
                  for index in range(self.failing)]
        checks.append(Check(id=f"{kind}.check_ok", title_de="Gut", title_en="Fine", weight=1.0, score=1.0, passed=True,
                            details="ok", element_ids=[]))
        return Scorecard(kind=kind, scope=scope, score=score, checks=checks, seconds=0.01)

    def goal_spec(self, kind: str) -> str:
        return "\n".join(f"- {kind}.check_{index:02d}: definition of done number {index} " + "detail " * 30
                         for index in range(12))

    def record_scorecards(self, project_dir: Path, scope: str, *, kind: str, before: Scorecard, after: Scorecard,
                          provider: str, model: str, extra: dict | None = None) -> dict:
        self.records.append({"before": before.score, "after": after.score, "provider": provider, "model": model,
                             "extra": dict(extra or {})})
        return {}


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    values: dict[str, Any] = {"enabled": True, "auto_review": True, "provider": "openai", "model": "fake-model",
                              "cost_limit_request_usd": 0.0, "cost_limit_project_day_usd": 0.0, "review_batch_size": 6,
                              **overrides}
    return ai_settings.AssistantSettings(**values)


def _use(monkeypatch: pytest.MonkeyPatch, provider: Any, quality: Any) -> Any:
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review_learning, "_quality", lambda: quality)
    return provider


def verdict(*rows: tuple[str, str, str], lessons: list[str] | None = None) -> Any:
    body: dict[str, Any] = {"elements": [{"id": i, "verdict": v, "reason": r} for i, v, r in rows], "suggestions": []}
    if lessons is not None:
        body["lessons"] = lessons
    return say("Done.\nREVIEW " + json.dumps(body))


def _script(first: list[Any]) -> list[Any]:
    """Batch 1 (the walls) = first; then openings, furniture, rooms and the final turn with one lesson."""
    return [*first, verdict(), verdict(), verdict(), verdict(lessons=[LESSON])]


def _seed(tmp_path: Path, *texts: str) -> list[store.Lesson]:
    lessons = [store.Lesson(id=store.lesson_id("indoor", text), kind="indoor", text=text, source="repo", created="2026-01-01")
               for text in texts]
    store.write_lessons(tmp_path / "base" / "indoor.jsonl", lessons)
    return lessons


def _run(project: Path, **settings: Any) -> review.ReviewReport:
    return review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(**settings), creds=CREDS,
                             logger=lambda _message: None)


# --------------------------------------------------------------------------------------------- score + lessons

def test_review_reports_the_score_before_and_after_and_learns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    shipped = _seed(tmp_path, "The wall continues behind tall furniture along the same axis of the wall.")[0]
    quality = FakeQuality([60.0, 70.0, 80.0])
    provider = _use(monkeypatch, FakeProvider(_script([
        call("set_wall_thickness", target="W005", thickness_m=0.15, reason="fit_surface measures 0.15 m"),
        verdict(("W005", "fixed", "thickness measured 0.15"))])), quality)

    report = _run(project)

    assert report.status == "ok" and report.applied_edits > 0
    assert report.score_before == 60.0 and report.score_after == 80.0
    assert [row["id"] for row in report.failing_before] == ["indoor.check_00"]
    assert report.failing_before[0]["element_ids"] == ["W005"]
    assert report.lessons_used == 1
    assert [row["text"] for row in report.lessons_added] == [LESSON]
    # the record of the run: project report + ledger (the quality package's job), called once with both scorecards
    assert quality.records == [{"before": 60.0, "after": 80.0, "provider": "openai", "model": "fake-model",
                                "extra": {"applied_edits": report.applied_edits, "lessons_used": 1, "learning": True}}]
    # the stored lesson and the outcome of every lesson that was in the prompt (+20 points: helped)
    lessons = {lesson.text: lesson for lesson in knowledge.all_lessons("indoor")}
    assert lessons[LESSON].source == "review" and lessons[LESSON].helped == 1
    assert lessons[shipped.text].helped == 1 and lessons[shipped.text].seen == 1
    # the report file carries the new fields
    data = json.loads(review.report_path(project, LEVEL_ID).read_text(encoding="utf-8"))
    data = data[-1] if isinstance(data, list) else data
    assert data["score_before"] == 60.0 and data["score_after"] == 80.0 and data["lessons_added"][0]["text"] == LESSON
    # the prompts: goal + definition of done + failing checks (system), the batch hint, the score now (final turn)
    system = provider.requests[0][0].content
    assert "indoor.check_00" in system and "W005" in system and "definition of done number 11" in system
    assert shipped.text in system
    first_batch = provider.requests[0][-1].content
    assert "Quality checks that fail for objects of this batch" in first_batch and "W005" in first_batch
    final = provider.requests[-1][-1].content
    assert "Quality score now: 70.0/100 (before the review: 60.0)" in final and '"lessons"' in final


def test_a_score_drop_counts_as_hurt_and_learning_off_stores_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    shipped = _seed(tmp_path, "The wall continues behind tall furniture along the same axis of the wall.")[0]
    quality = FakeQuality([80.0, 75.0, 70.0])
    _use(monkeypatch, FakeProvider(_script([verdict(("W001", "ok", "fits"))])), quality)

    report = _run(project, knowledge_enabled=False)

    assert report.score_before == 80.0 and report.score_after == 70.0
    assert report.lessons_added == [] and report.lessons_used == 1  # the shipped lessons are still read
    assert len(quality.records) == 1 and quality.records[0]["extra"]["learning"] is False
    assert store.load_local("indoor") == []

    # learning on: the same drop marks the lessons of the prompt as hurting
    quality.calls = 0
    _use(monkeypatch, FakeProvider(_script([verdict(("W001", "ok", "fits"))])), quality)
    _run(project)
    lessons = {lesson.text: lesson for lesson in knowledge.all_lessons("indoor")}
    assert lessons[shipped.text].hurt == 1 and lessons[shipped.text].helped == 0
    assert lessons[LESSON].hurt == 1


def test_without_the_quality_package_the_review_runs_and_still_learns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = _use(monkeypatch, FakeProvider(_script([verdict(("W001", "ok", "fits"))])), None)

    report = _run(project)

    assert report.status in ("ok", "no_changes")
    assert report.score_before is None and report.score_after is None and report.failing_before == []
    assert [row["text"] for row in report.lessons_added] == [LESSON]
    system = provider.requests[0][0].content
    assert "Quality score before" not in system
    assert "THE GOAL" in system or "DAS ZIEL" in system


def test_a_skipped_review_records_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    quality = FakeQuality([60.0])
    _use(monkeypatch, FakeProvider([]), quality)
    report = _run(project, enabled=False)
    assert report.status == "skipped" and report.score_before is None and quality.calls == 0 and quality.records == []


# ------------------------------------------------------------------------------------------------------- scripts

WALL_SCRIPT = '''
def run(data, params):
    edits = []
    for element in data.get("elements", []):
        if element.get("id") == "W005":
            edits.append({"op": "set_wall_thickness", "target": "W005", "params": {"thickness_m": 0.15},
                          "reason": "measured between both faces"})
    walls = [element for element in data.get("elements", []) if element.get("type") == "wall"]
    return {"result": {"walls": len(walls)}, "edits": edits}
'''


def _script_call() -> Any:
    return call("run_script", name="Partition Thickness Setter", purpose="Set a partition wall to its measured thickness.",
                code=WALL_SCRIPT, params={})


def _tool_reply(provider: FakeProvider) -> dict[str, Any]:
    for message in provider.requests[1]:
        if message.role == "tool":
            return json.loads(message.content)
    raise AssertionError("no tool reply in the second request")


def test_script_edits_pass_the_qa_and_are_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    quality = FakeQuality([60.0, 70.0, 80.0])
    provider = _use(monkeypatch, FakeProvider(_script([_script_call(), verdict(("W005", "fixed", "script"))])), quality)
    seen: list[Any] = []
    real_qa = agent_module.run_qa

    def counting_qa(*args: Any, **kwargs: Any) -> Any:
        seen.append(args)
        return real_qa(*args, **kwargs)

    monkeypatch.setattr(agent_module, "run_qa", counting_qa)

    report = _run(project)

    assert "run_script" in provider.tools_seen[0]
    reply = _tool_reply(provider)
    assert reply["ok"] is True and reply["result"] == {"walls": 5}
    assert reply["edits_applied"] == [{"op": "set_wall_thickness", "target": "W005"}]
    assert seen and report.applied_edits > 0  # the script's edit went through the turn's QA into the history
    usage = report.scripts_used["Partition Thickness Setter"]
    assert usage["calls"] == 1 and usage["accepted"] == 1 and not usage.get("rejected")
    assert report.score_before == 60.0 and report.score_after == 80.0


def test_script_edits_rejected_by_the_qa_are_not_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    finding = [{"code": "x", "message": "rejected by the test"}]
    monkeypatch.setattr(agent_module, "run_qa", lambda plan, *, baseline, work_dir: QaResult(False, finding, finding, None, 0, "x"))
    _use(monkeypatch, FakeProvider(_script([_script_call(), verdict(("W005", "fixed", "script"))])), FakeQuality([60.0]))

    report = _run(project)

    assert report.applied_edits == 0
    usage = report.scripts_used["Partition Thickness Setter"]
    assert usage["calls"] == 1 and not usage.get("accepted") and usage["rejected"] >= 1


# --------------------------------------------------------------------------------------- budget per provider

class WindowProvider(FakeProvider):
    """A fake provider with a fixed context window (a small local Ollama context at 24k, OpenRouter at 32k, Claude at 200k).

    (At 16k the review's own tool set and system rules alone already fill the window; the goal block is not the limit,
    see test_goal_block_shrinks_with_the_window_but_keeps_goal_and_checks.)"""

    def __init__(self, script: list[Any], window: int) -> None:
        super().__init__(script)
        self.window = window

    def context_window_for(self, info: Any) -> int:
        return self.window


@pytest.mark.parametrize(("provider_name", "window"), [("openai", 24000), ("openrouter", 32768), ("anthropic", 200000)])
def test_every_provider_gets_the_goal_and_the_failing_checks_within_its_budget(
        provider_name: str, window: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    _seed(tmp_path, *[f"Rule number {index}: a wall with furniture points in front of it keeps its own axis and thickness."
                      for index in range(25)])
    ids = [f"W{index:03d}" for index in range(1, 21)]
    quality = FakeQuality([60.0, 61.0, 62.0], failing=10, ids=ids)
    blocks: list[str] = []
    real_goal_block = prompts_review.goal_block

    def spying_goal_block(*args: Any, **kwargs: Any) -> str:
        blocks.append(real_goal_block(*args, **kwargs))
        return blocks[-1]

    monkeypatch.setattr(prompts_review, "goal_block", spying_goal_block)
    provider = _use(monkeypatch, WindowProvider(_script([verdict()]), window), quality)

    report = _run(project, provider=provider_name)

    assert report.context_tokens == window and len(blocks) == 1
    block = blocks[0]
    budget = prompts_review.knowledge_budget(window)
    assert len(block) <= budget["chars"]
    assert block in provider.requests[0][0].content
    assert "THE GOAL" in block or "DAS ZIEL" in block
    for index in range(12):  # the definition of done stays complete (one line per check) for every window
        assert f"indoor.check_{index:02d}: definition of done number {index}" in block
    shown = [index for index in range(10) if f"- indoor.check_{index:02d} (weight" in block]
    assert shown == list(range(min(10, budget["checks"])))  # the heaviest failing checks first
    if budget["checks"] < 10:
        assert "more failing checks" in block
    assert report.lessons_used <= budget["lessons"]
    lean = window < agent_module.LEAN_REVIEW_WINDOW
    assert ("run_script" in provider.tools_seen[0]) is not lean  # a small model gets no script-writing tool


def test_goal_block_shrinks_with_the_window_but_keeps_goal_and_checks() -> None:
    failing = [{"id": f"indoor.check_{index:02d}", "weight": 10 - index * 0.5, "score": 0.3,
                "details": "fails " * 40, "element_ids": [f"W{n:03d}" for n in range(30)]} for index in range(10)]
    lessons = [{"text": f"Lesson {index}: a door is placed only where a photo shows the door leaf or frame.",
                "source": "review", "examples": ["set_opening {target: O006, width_m: 0.8}"]} for index in range(30)]
    spec = "\n".join(f"- indoor.check_{index:02d}: done line {index} " + "x" * 300 for index in range(12))
    sizes = {}
    for window in (16384, 32768, 200000):
        block = prompts_review.goal_block("indoor", "en", goal_spec=spec, score=55.0, failing=failing, lessons=lessons,
                                          scripts="full", window_tokens=window)
        budget = prompts_review.knowledge_budget(window)
        assert len(block) <= budget["chars"], window
        assert block.startswith(prompts_review.GOAL["indoor"]["en"])
        assert all(f"indoor.check_{index:02d}: done line {index}" in block for index in range(12))
        assert "- indoor.check_00 (weight" in block and "55.0/100" in block
        assert len(block) / 3.5 <= 0.07 * window  # the goal block takes at most ~7 % of the context window
        sizes[window] = len(block)
    assert sizes[16384] < sizes[32768] < sizes[200000]


# ------------------------------------------------------------------------------------------ chat wish -> lesson

@pytest.fixture
def chat_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from samcloud.assistant import credentials as ai_creds

    ai_settings.save_settings(ai_settings.AssistantSettings(enabled=True, provider="openai", model="fake-model",
                                                            cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0,
                                                            privacy_ack_cloud=True, full_control=False))
    ai_creds.save_ai_credentials({"openai_api_key": CREDS["openai_api_key"]})
    monkeypatch.setenv(capture.ENV_SYNC, "1")  # the capture runs inline instead of on a thread
    return make_project(tmp_path)


def _chat(monkeypatch: pytest.MonkeyPatch, project: Path, wish: str) -> Any:
    from samcloud.assistant.service import AssistantService

    provider = FakeProvider([call("set_opening", target="O001", width_m=0.9), say("Tür O001: 0.80 m -> 0.90 m.")])
    monkeypatch.setattr(agent_module, "get_provider", lambda name, settings, creds: provider)
    service = AssistantService(project, LEVEL_ID)
    service.discard()
    result = service.ask(wish, [{"type": "element", "kind": "opening", "id": "O001", "label": "door O001"}])
    assert result.error is None and result.proposal is not None
    return service


def test_an_accepted_chat_edit_becomes_a_user_lesson(chat_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _chat(monkeypatch, chat_project, "mach diese Tür 90 cm breit")
    assert insights.wishes("indoor") == []  # nothing before the accept
    service.accept()
    service.discard()
    wishes = insights.wishes("indoor")
    assert len(wishes) == 1
    lesson = wishes[0]
    assert lesson.source == "user_chat" and lesson.wish == "mach diese Tür 90 cm breit"
    assert lesson.examples == ["set_opening {target: O001, width_m: 0.9}"]
    assert "mach diese Tür 90 cm breit" in lesson.text and "set_opening" in lesson.text  # template (no model in tests)
    assert str(chat_project) not in json.dumps(lesson.__dict__, default=str)


def test_a_discarded_chat_edit_or_learning_off_stores_no_lesson(chat_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _chat(monkeypatch, chat_project, "mach diese Tür 90 cm breit")
    service.discard()
    assert insights.wishes("indoor") == []
    settings = ai_settings.load_settings()
    settings.knowledge_enabled = False
    ai_settings.save_settings(settings)
    service = _chat(monkeypatch, chat_project, "mach diese Tür 95 cm breit")
    service.accept()
    service.discard()
    assert insights.wishes("indoor") == []


# ------------------------------------------------------------------------------------------------------ UI texts

@pytest.mark.parametrize("language", ["de", "en"])
def test_dxf_card_shows_the_score_before_after_and_what_was_learned(language: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from conftest import use_language
    from samcloud.app.components.assistant_knowledge import kind_label
    from samcloud.app.pages.dxf import review_score

    use_language(monkeypatch, language)
    report = {"score_before": 72.44, "score_after": 81.0,
              "failing_after": [{"id": "indoor.room_floor_closed", "title_de": "Boden geschlossen", "title_en": "Floor closed",
                                 "score": 0.5}],
              "lessons_added": [{"id": "L1", "text": LESSON}], "scripts_used": {"Partition Thickness Setter": {"calls": 1}},
              "scripts_adopted": []}
    card = review_score(report)
    assert "72.4" in card["line"] and "81.0" in card["line"] and card["failing_count"] == 1
    title = "Boden geschlossen" if language == "de" else "Floor closed"
    assert card["failing"] == [f"{title} (50 %)"]
    assert len(card["notes"]) == 2 and "Partition Thickness Setter" in card["notes"][1]
    assert review_score({"score_before": None})["line"] == ""
    assert kind_label("indoor") == ("Innen" if language == "de" else "Indoor")
    assert kind_label("outdoor") == ("Aussen" if language == "de" else "Outdoor")


def test_a_crashing_script_reply_names_the_snapshot_fields_and_how_to_fix_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    crashing = "def run(data, params):\n    return {'result': data['elements'][0]['no_such_field']}\n"
    bad = call("run_script", name="Point Reader", purpose="Read the first point of an element.", code=crashing, params={})
    provider = _use(monkeypatch, FakeProvider(_script([bad, verdict()])), FakeQuality([60.0]))

    _run(project)

    reply = _tool_reply(provider)
    assert reply["ok"] is False and "elements" in reply["hint"] and "row.get('points')" in reply["hint"]
