# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The knowledge of the self-improving AI review (samcloud.assistant.knowledge): the lesson store, dedupe by similarity,
relevance, counters, statuses (disable / delete keep the record), scrubbing, the export into the repository baseline, the
shipped seed lessons and the chat-wish capture.  Temp folders only, no network."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from samcloud.assistant import knowledge
from samcloud.assistant.knowledge import capture, export, insights, paths, scrub, store
from samcloud.assistant.providers.base import ChatMessage, ChatResponse, ModelInfo, Usage
from samcloud.assistant.settings import AssistantSettings

REPO_BASE = Path(store.__file__).resolve().parents[1] / "knowledge_base"


@pytest.fixture(autouse=True)
def _private_knowledge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return tmp_path


def _seed_base(tmp_path: Path, kind: str, *texts: str) -> list[store.Lesson]:
    lessons = [store.Lesson(id=store.lesson_id(kind, text), kind=kind, text=text, source="repo", created="2026-01-01")
               for text in texts]
    store.write_lessons(tmp_path / "base" / f"{kind}.jsonl", lessons)
    return lessons


# ------------------------------------------------------------------------------------------------------------ paths

def test_knowledge_dir_follows_the_override_and_never_the_real_profile_in_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert paths.knowledge_dir() == tmp_path / "knowledge"
    assert paths.lessons_path("outdoor").name == "lessons_outdoor.jsonl" and paths.lessons_path("anything").name == "lessons_indoor.jsonl"
    monkeypatch.delenv(paths.ENV_KNOWLEDGE_DIR)
    inside_test = paths.knowledge_dir()
    assert "pytest" in inside_test.name and str(tmp_path / "appdata") not in str(inside_test)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert paths.knowledge_dir() == tmp_path / "appdata" / "SAMcloud" / "ai_knowledge"  # %APPDATA%\SAMcloud\ai_knowledge
    assert not (tmp_path / "appdata").exists()  # nothing is created by asking


def test_project_hash_is_stable_and_hides_the_path(tmp_path: Path) -> None:
    first = paths.project_hash(tmp_path / "MyHouse")
    assert first == paths.project_hash(str(tmp_path / "MyHouse")) and len(first) == 16
    assert first != paths.project_hash(tmp_path / "Other") and "MyHouse" not in first


# ------------------------------------------------------------------------------------------------------------ store

def test_add_lesson_stores_a_scrubbed_rule_with_example(tmp_path: Path) -> None:
    lesson = knowledge.add_lesson("indoor", "  A wall stub W012 made of furniture points   is a cabinet front. ", source="review",
                                  evidence={"example": {"op": "convert_wall_to_furniture", "target": "W012",
                                                        "params": {"kind": "wardrobe"}}})
    assert lesson.text == "A wall stub the wall made of furniture points is a cabinet front."
    assert lesson.kind == "indoor" and lesson.source == "review" and lesson.seen == 1 and lesson.status == "active"
    assert lesson.examples == ["convert_wall_to_furniture {target: W012, kind: wardrobe}"]  # ids only in examples
    assert lesson.id.startswith("L") and lesson.created
    lines = (tmp_path / "knowledge" / "lessons_indoor.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["id"] == lesson.id and "origin" not in json.loads(lines[0])
    assert not (tmp_path / "knowledge" / "lessons_outdoor.jsonl").exists()


def test_a_text_that_is_no_rule_is_refused() -> None:
    for text in ("", "ok", "W012 O003", "C:\\Users\\someone\\projects\\house"):
        with pytest.raises(ValueError):
            knowledge.add_lesson("indoor", text, source="review")
    assert store.load_local("indoor") == []


def test_similar_rules_are_stored_once_and_counted() -> None:
    first = knowledge.add_lesson("indoor", "A wall continues behind tall furniture along the same axis.", source="review",
                                 evidence={"example": "extend_wall {target: W016, end_m: 1.4}"})
    again = knowledge.add_lesson("indoor", "The wall continues behind tall furniture along the same axis!", source="review",
                                 evidence={"example": "merge_walls {target: W001, other: W002}"})
    reworded = knowledge.add_lesson("indoor", "Behind tall furniture the wall continues along the same axis.", source="review")
    other = knowledge.add_lesson("indoor", "Never delete a door without photo evidence.", source="review")
    assert again.id == first.id == reworded.id and other.id != first.id
    stored = {lesson.id: lesson for lesson in store.load_local("indoor")}
    assert len(stored) == 2 and stored[first.id].seen == 3
    assert stored[first.id].examples[0].startswith("merge_walls") and len(stored[first.id].examples) == 2
    assert store.is_similar("fences at roof height are railings", "Fences at roof height are railings, not site fences")
    assert not store.is_similar("fences at roof height are railings", "a tree below 2.5 m is a shrub")
    # the same words in the other kind are another lesson
    assert knowledge.add_lesson("outdoor", "A wall continues behind tall furniture along the same axis.", source="review").kind == "outdoor"
    assert len(store.load_local("outdoor")) == 1


def test_relevance_prefers_matching_helpful_and_user_lessons(tmp_path: Path) -> None:
    _seed_base(tmp_path, "indoor", "Shipped rule about ceilings and room heights in every room.")
    fence = knowledge.add_lesson("indoor", "A window belongs in an exterior wall of the building.", source="review")
    door = knowledge.add_lesson("indoor", "Never delete a door without photo evidence from two views.", source="review")
    wish = knowledge.add_lesson("indoor", "Interior doors are usually 0.8 m wide: check the door width.", source="user_chat",
                                evidence={"wish": "make this door 80 cm wide"})
    knowledge.update_lesson_outcomes("indoor", [door.id], 4.0)
    ranked = knowledge.relevant_lessons("indoor", context="window exterior wall check failing", limit=10)
    assert {lesson.id for lesson in ranked} >= {fence.id, door.id, wish.id} and len(ranked) == 4
    assert ranked[0].id == fence.id  # the context words decide first
    assert [lesson.source for lesson in ranked].count("repo") == 1
    no_context = knowledge.relevant_lessons("indoor", limit=2)
    assert [lesson.id for lesson in no_context] == [wish.id, door.id]  # the user's wish, then the one that helped
    assert knowledge.relevant_lessons("indoor", limit=0) == []
    assert [lesson.source for lesson in knowledge.relevant_lessons("indoor", local=False)] == ["repo"]  # learning off
    assert knowledge.relevant_lessons("outdoor") == []


def test_outcomes_count_helped_and_hurt_and_a_hurting_lesson_leaves_the_prompt(tmp_path: Path) -> None:
    shipped = _seed_base(tmp_path, "outdoor", "Fences at roof height are railings and not site fences.")[0]
    local = knowledge.add_lesson("outdoor", "A tree lower than 2.5 m with a wide crown is a shrub.", source="review")
    knowledge.update_lesson_outcomes("outdoor", [shipped.id, local.id, "L-unknown"], 3.5)
    knowledge.update_lesson_outcomes("outdoor", [local.id], 0.0)
    for _ in range(3):
        knowledge.update_lesson_outcomes("outdoor", [shipped.id], -2.0)
    merged = {lesson.id: lesson for lesson in knowledge.all_lessons("outdoor")}
    assert (merged[local.id].seen, merged[local.id].helped, merged[local.id].hurt) == (3, 1, 0)
    assert merged[local.id].score_delta_sum == pytest.approx(3.5)
    assert (merged[shipped.id].seen, merged[shipped.id].helped, merged[shipped.id].hurt) == (4, 1, 3)
    assert merged[shipped.id].source == "repo" and merged[shipped.id].origin == "repo"
    # the shipped file is untouched: the counters live in a local record with the same id
    assert json.loads((tmp_path / "base" / "outdoor.jsonl").read_text(encoding="utf-8").splitlines()[0])["seen"] == 0
    knowledge.update_lesson_outcomes("outdoor", [shipped.id], -2.0)  # hurt - helped = 3
    assert [lesson.id for lesson in knowledge.relevant_lessons("outdoor")] == [local.id]
    assert shipped.id in {lesson.id for lesson in knowledge.all_lessons("outdoor")}  # still stored


def test_disable_and_delete_mark_the_record_and_keep_the_file(tmp_path: Path) -> None:
    shipped = _seed_base(tmp_path, "indoor", "A shipped rule about walls that end below the ceiling.")[0]
    mine = knowledge.add_lesson("indoor", "Never delete a door without photo evidence.", source="user_chat",
                                evidence={"wish": "do not delete my doors"})
    assert knowledge.set_lesson_status(mine.id, "disabled").status == "disabled"
    assert knowledge.set_lesson_status(shipped.id, "disabled", "indoor").status == "disabled"
    assert knowledge.relevant_lessons("indoor") == []
    assert {lesson.id for lesson in knowledge.all_lessons("indoor")} == {mine.id, shipped.id}
    assert knowledge.set_lesson_status(mine.id, "active").status == "active"
    assert knowledge.set_lesson_status(mine.id, "deleted").status == "deleted"
    assert knowledge.set_lesson_status("L-nothing", "deleted") is None
    with pytest.raises(ValueError):
        knowledge.set_lesson_status(mine.id, "gone")
    lines = [json.loads(line) for line in (tmp_path / "knowledge" / "lessons_indoor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["id"]: row["status"] for row in lines} == {mine.id: "deleted", shipped.id: "disabled"}  # nothing removed
    assert [lesson.id for lesson in knowledge.all_lessons("indoor")] == [shipped.id]
    assert mine.id in {lesson.id for lesson in knowledge.all_lessons("indoor", include_deleted=True)}
    # a review that learns the deleted rule again does not bring it back; the user asking for it again does
    assert knowledge.add_lesson("indoor", "Never delete a door without photo evidence.", source="review").id != mine.id
    revived = knowledge.add_lesson("indoor", "Never delete a door without photo evidence!", source="user_chat")
    assert revived.status == "active"


def test_a_broken_line_never_loses_the_other_lessons(tmp_path: Path) -> None:
    lesson = knowledge.add_lesson("indoor", "Furniture must not cut through a wall of the room.", source="review")
    path = tmp_path / "knowledge" / "lessons_indoor.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "{broken\n\n# note\n[1, 2]\n", encoding="utf-8")
    assert [item.id for item in store.load_local("indoor")] == [lesson.id]
    assert [item.id for item in knowledge.relevant_lessons("indoor")] == [lesson.id]


def test_stats_and_wishes_for_the_ui(tmp_path: Path) -> None:
    _seed_base(tmp_path, "indoor", "Shipped rule number one about rooms and floors.", "Shipped rule number two about window sills.")
    knowledge.add_lesson("indoor", "A review rule about wall thickness from two faces.", source="review")
    wish = knowledge.add_lesson("outdoor", "Kerbs along one line with a small gap are one kerb.", source="user_chat",
                                evidence={"wish": "merge these two kerbs", "example": {"op": "merge_curbs", "target": "curb-2",
                                                                                         "params": {"other": "curb-3"}}})
    numbers = store.stats()
    assert (numbers["local"], numbers["repo"], numbers["user_chat"], numbers["review"]) == (2, 2, 1, 1)
    assert numbers["kinds"]["indoor"] == {"local": 1, "repo": 2}
    rows = insights.wishes()
    assert [row.id for row in rows] == [wish.id] and rows[0].wish == "merge these two kerbs"
    assert rows[0].examples == ["merge_curbs {target: curb-2, other: curb-3}"]
    assert insights.wishes("indoor") == []
    knowledge.set_lesson_status(wish.id, "deleted")
    assert insights.wishes() == []
    overview = insights.overview()
    assert overview["lessons"]["repo"] == 2 and overview["trend"] == [] and set(overview["scripts"]) == set(insights.SCRIPT_STATES)


def test_score_trend_reads_the_ledger(tmp_path: Path) -> None:
    ledger = paths.ledger_path()
    ledger.parent.mkdir(parents=True)
    lines = [{"time": f"2026-11-{day:02d}", "project_hash": "abc", "kind": "indoor", "score_before": 60.0 + day,
              "score_after": 70.0 + day, "provider": "ollama", "model": "m"} for day in range(1, 15)]
    ledger.write_text("\n".join(json.dumps(line) for line in lines) + "\nnot json\n", encoding="utf-8")
    trend = insights.score_trend(limit=3)
    assert [(row["before"], row["after"]) for row in trend] == [(72.0, 82.0), (73.0, 83.0), (74.0, 84.0)]
    assert trend[-1]["provider"] == "ollama" and "project" not in trend[-1]


# --------------------------------------------------------------------------------------------------------- scrubbing

def test_scrub_removes_paths_names_coordinates_and_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USERNAME", "Mustermann")
    monkeypatch.setenv("COMPUTERNAME", "WERKSTATT-PC")
    text = ("In D:\\SAMcloud\\projects\\haus_meier\\reports and /home/mustermann/scan the wall W012 at [12.34, 5.67] "
            "(E 2683123.4 N 1247456.1, x=4.2) of project haus_meier by Mustermann on WERKSTATT-PC, see "
            "https://example.org/x?id=1 or mail a.b@example.org, hash 9f86d081884c7d65, is 0.8 m too long and 30 % thin; "
            "building-11 and fence_7 too.")
    clean = scrub.scrub_text(text, forbidden=["haus_meier"])
    for secret in ("SAMcloud", "haus_meier", "mustermann", "Mustermann", "WERKSTATT", "example.org", "12.34", "5.67",
                   "2683123", "1247456", "4.2", "9f86d081", "W012", "building-11", "fence_7", "D:\\", "/home"):
        assert secret not in clean, secret
    assert "0.8 m" in clean and "30 %" in clean  # relative sizes stay
    assert "the wall" in clean and "the building" in clean and "the fence" in clean
    kept = scrub.scrub_text("wall W012 is 0.8 m long", keep_ids=True)
    assert "W012" in kept
    assert scrub.is_generic("A wall behind a wardrobe continues") and not scrub.is_generic("W012 [1, 2]")
    assert len(scrub.scrub_text("word " * 400)) <= scrub.MAX_TEXT_CHARS


def test_scrub_example_keeps_numbers_and_enums_and_drops_free_text_when_strict() -> None:
    op = {"op": "rename_room", "target": "R003", "params": {"name_de": "Zimmer von Anna", "name_en": "Annas room", "floor_m": 0.02,
                                                            "flat": True, "outline": [[1.0, 2.0], [3.0, 4.0]], "_internal": 1}}
    loose = scrub.scrub_example(op)
    strict = scrub.scrub_example(op, strict=True)
    assert loose.startswith("rename_room {target: R003") and "Zimmer von Anna" in loose and "floor_m: 0.02" in loose
    assert "Anna" not in strict and "floor_m: 0.02" in strict and "flat: True" in strict and "R003" in strict
    assert "outline" not in strict and "_internal" not in strict and "1.0" not in strict
    flat = scrub.scrub_example({"op": "set_opening", "target": "O006", "width_m": 0.8, "reason": "photo"})
    assert flat == "set_opening {target: O006, width_m: 0.8}"
    assert scrub.scrub_example("move_wall at C:\\temp\\x.json {offset_m: 0.1}") == "move_wall at {offset_m: 0.1}"


def test_strict_examples_keep_generic_room_names_and_drop_personal_ones() -> None:
    for name in ("Flur", "Hall", "Bad", "Bathroom", "Gäste-WC", "Living / Kitchen", "Küche / Essen", "Zimmer 2", "Schlafzimmer"):
        assert scrub.is_generic_room_name(name), name
    for name in ("Zimmer von Anna", "Annas room", "Haus Meier", "Room 12345", "", "Mustermann", "Kitchen of the Smiths"):
        assert not scrub.is_generic_room_name(name), name
    assert scrub.scrub_example("add_room {name_de: Flur, name_en: Hall}", strict=True) == "add_room {name_de: Flur, name_en: Hall}"
    assert scrub.scrub_example("rename_room {target: R003, name_de: Zimmer von Anna, name_en: Bedroom}", strict=True) == \
        "rename_room {target: R003, name_en: Bedroom}"
    op = {"op": "rename_room", "target": "R002", "params": {"name_de": "Bad", "name_en": "Annas bath"}}
    assert scrub.scrub_example(op, strict=True) == "rename_room {target: R002, name_de: Bad}"


# ------------------------------------------------------------------------------------------------------------ export

def test_export_writes_scrubbed_general_lessons_and_never_the_wish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USERNAME", "Mustermann")
    shipped = _seed_base(tmp_path, "indoor", "A wall continues behind tall furniture along the same axis.")[0]
    good = knowledge.add_lesson("indoor", "Interior doors are usually 0.8 m wide: check the measured door width.", source="user_chat",
                                evidence={"wish": "Mach die Tür im Zimmer von Mustermann 80 cm breit",
                                          "example": {"op": "set_opening", "target": "O006",
                                                      "params": {"width_m": 0.8, "note": "Zimmer von Anna"}}})
    hurting = knowledge.add_lesson("indoor", "Always delete every low wall below one metre of height.", source="review")
    knowledge.update_lesson_outcomes("indoor", [hurting.id], -5.0)
    disabled = knowledge.add_lesson("indoor", "Rooms get the name of the largest furniture item in them.", source="review")
    knowledge.set_lesson_status(disabled.id, "disabled")
    knowledge.update_lesson_outcomes("indoor", [shipped.id, good.id], 2.0)  # the shipped one was used locally
    same = knowledge.add_lesson("indoor", "The wall continues behind tall furniture on the same axis.", source="review")
    assert same.id == shipped.id
    outdoor = knowledge.add_lesson("outdoor", "Fences at roof height are railings, not site fences.", source="review")

    written = knowledge.export_to_repo()
    assert sorted(path.name for path in written) == ["indoor.jsonl", "outdoor.jsonl"]
    rows = [json.loads(line) for line in (tmp_path / "base" / "indoor.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = {row["text"]: row for row in rows}
    assert set(texts) == {shipped.text, good.text}  # not the hurting one, not the disabled one
    exported = texts[good.text]
    assert exported["source"] == "repo" and exported["wish"] == "" and exported["status"] == "active"
    assert exported["examples"] == ["set_opening {target: O006, width_m: 0.8}"]  # no free text
    assert exported["helped"] == 1 and len(exported["created"]) == 10
    assert texts[shipped.text]["helped"] == 1 and texts[shipped.text]["seen"] == 2  # local counters added
    dump = "".join(path.read_text(encoding="utf-8") for path in written)
    for secret in ("Mustermann", "Anna", "80 cm breit", str(tmp_path), tmp_path.name):
        assert secret not in dump, secret
    assert json.loads((tmp_path / "base" / "outdoor.jsonl").read_text(encoding="utf-8").splitlines()[0])["id"] == outdoor.id

    # a second export adds nothing twice; the local wish stays for the user's list
    assert knowledge.export_to_repo() == []
    after = [json.loads(line) for line in (tmp_path / "base" / "indoor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["text"]: (row["seen"], row["helped"]) for row in after} == {row["text"]: (row["seen"], row["helped"]) for row in rows}
    assert insights.wishes("indoor")[0].wish.startswith("Mach die Tür")
    merged = {lesson.text: lesson for lesson in knowledge.all_lessons("indoor")}
    assert merged[good.text].helped == 1 and merged[good.text].origin == "repo"  # counted once, not twice
    # new use after the export is exported as a delta
    knowledge.update_lesson_outcomes("indoor", [exported["id"]], 1.0)
    assert [path.name for path in knowledge.export_to_repo("indoor")] == ["indoor.jsonl"]
    final = {row["text"]: row for row in map(json.loads, (tmp_path / "base" / "indoor.jsonl").read_text(encoding="utf-8").splitlines())}
    assert final[good.text]["helped"] == 2


def test_export_calls_the_script_export_and_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    script_file = tmp_path / "library" / "indoor" / "gap_finder" / "script.py"
    fake = types.ModuleType("samcloud.assistant.scripts")
    fake.export_adopted_to_repo = lambda: [script_file]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "samcloud.assistant.scripts", fake)
    knowledge.add_lesson("indoor", "A wall shelf does not stand on the floor of the room.", source="review")
    report = knowledge.export_report()
    assert report["lessons_added"] == 1 and report["scripts"] == 1 and report["errors"] == []
    assert script_file in report["paths"] and tmp_path / "base" / "indoor.jsonl" in report["paths"]

    def broken() -> list[Path]:
        raise RuntimeError("boom")

    fake.export_adopted_to_repo = broken  # type: ignore[attr-defined]
    report = knowledge.export_report()
    assert report["errors"] == ["scripts: RuntimeError"] and report["paths"] == []


def test_export_inside_tests_never_touches_the_shipped_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.ENV_BASELINE_DIR)
    assert paths.baseline_dir() == REPO_BASE
    assert paths.export_dir() != REPO_BASE and "pytest" in paths.export_dir().name


# -------------------------------------------------------------------------------------------------- shipped lessons

@pytest.mark.parametrize("kind", ["indoor", "outdoor"])
def test_the_shipped_baseline_is_generic_and_clean(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.ENV_BASELINE_DIR)
    lessons = store.load_repo(kind)
    assert 10 <= len(lessons) <= 40
    assert len({lesson.id for lesson in lessons}) == len(lessons)
    for lesson in lessons:
        assert lesson.kind == kind and lesson.source == "repo" and lesson.status == "active" and not lesson.wish
        assert lesson.id == store.lesson_id(kind, lesson.text)
        assert scrub.scrub_text(lesson.text) == lesson.text and scrub.is_generic(lesson.text), lesson.text
        assert len(lesson.text) <= 220 and len(lesson.examples) <= 3
        for example in lesson.examples:
            assert scrub.scrub_example(example, strict=True) == example, example
    text = " ".join(lesson.text for lesson in lessons).lower()
    if kind == "indoor":
        for words in ("cabinet or wardrobe front", "continues behind tall furniture", "without photo evidence", "german and english"):
            assert words in text, words
    else:
        for words in ("railings, not site fences", "ridge height", "under cars", "straight lines", "label"):
            assert words in text, words
    for first_index, first in enumerate(lessons):
        for second in lessons[first_index + 1:]:
            assert not store.is_similar(first.text, second.text), (first.text, second.text)


# ----------------------------------------------------------------------------------------------- chat wish capture

class _Model:
    """A provider that answers the one generalisation request."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.requests: list[list[ChatMessage]] = []

    def model_info(self, model: str) -> ModelInfo:
        return ModelInfo(model, True, False, 0.0, 0.0)

    def chat(self, messages: list[ChatMessage], tools: list[Any], *, model: str, max_tokens: int, timeout: float) -> ChatResponse:
        self.requests.append(messages)
        assert tools == [] and max_tokens <= 300
        if isinstance(self.answer, Exception):
            raise self.answer
        return ChatResponse(ChatMessage("assistant", self.answer), Usage(50, 20), "end_turn", model)


def _settings(**values: Any) -> AssistantSettings:
    return AssistantSettings(**{"enabled": True, "provider": "openai", "model": "fake-model", "cost_limit_request_usd": 0.0,
                                "cost_limit_project_day_usd": 0.0, **values})


OPS = [{"op": "set_opening", "target": "O008", "params": {"width_m": 0.8}}]


def test_chat_wish_becomes_a_user_lesson_written_by_the_model(tmp_path: Path) -> None:
    model = _Model("Rule: An interior door narrower than 0.7 m is usually measured wrong; check its width against the wall points.")
    lesson = capture.capture_chat_lesson("indoor", "Mach die Tür O008 80 cm breit", OPS, settings=_settings(),
                                         creds={"openai_api_key": "sk-test-DUMMY"}, provider=model, project=tmp_path / "haus_meier")
    assert lesson is not None and lesson.source == "user_chat"
    assert lesson.text.startswith("An interior door narrower than 0.7 m") and "Rule:" not in lesson.text
    assert lesson.wish == "Mach die Tür O008 80 cm breit" and lesson.examples == ["set_opening {target: O008, width_m: 0.8}"]
    system, question = model.requests[0][0].content, model.requests[0][1].content
    assert "ONE generic rule" in system and "No element ids" in system
    assert "Mach die Tür O008 80 cm breit" in question and "set_opening" in question and "indoor floor plan" in question
    assert str(tmp_path) not in question and "haus_meier" not in question
    assert [row.id for row in insights.wishes("indoor")] == [lesson.id]


@pytest.mark.parametrize("answer", [RuntimeError("provider down"), "", "What do you mean?", "ok"])
def test_chat_wish_falls_back_to_the_template(answer: Any, tmp_path: Path) -> None:
    lesson = capture.capture_chat_lesson("outdoor", "merge the two kerbs at the entrance", [{"op": "merge_curbs", "target": "curb-2",
                                                                                           "params": {"other": "curb-3"}}],
                                         settings=_settings(), creds={}, provider=_Model(answer), project=tmp_path)
    assert lesson is not None and lesson.kind == "outdoor" and lesson.source == "user_chat"
    assert "merge the two kerbs at the entrance" in lesson.text and "merge_curbs" in lesson.text
    assert lesson.examples == ["merge_curbs {target: curb-2, other: curb-3}"]


def test_chat_capture_without_a_provider_never_calls_a_model_in_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("no provider may be created inside a test run")

    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", forbidden)
    lesson = capture.capture_chat_lesson("indoor", "the wardrobe is not a wall", [{"op": "convert_wall_to_furniture", "target": "W021",
                                                                                  "params": {"kind": "wardrobe"}}],
                                         settings=_settings(), creds={}, project=tmp_path)
    assert lesson is not None and "the wardrobe is not a wall" in lesson.text


def test_chat_capture_respects_the_learning_switch_and_empty_input(tmp_path: Path) -> None:
    assert capture.capture_chat_lesson("indoor", "make it wider", OPS, settings=_settings(knowledge_enabled=False), creds={}) is None
    assert capture.capture_chat_lesson("indoor", "   ", OPS, settings=_settings(), creds={}) is None
    assert capture.capture_chat_lesson("indoor", "make it wider", [], settings=_settings(), creds={}) is None
    assert not (tmp_path / "knowledge").exists()
    assert capture.learning_enabled(_settings()) is True and capture.learning_enabled(_settings(knowledge_enabled=False)) is False


def test_chat_capture_honours_the_cost_limit(tmp_path: Path) -> None:
    class Priced(_Model):
        def model_info(self, model: str) -> ModelInfo:
            return ModelInfo(model, True, False, 1000.0, 1000.0)  # absurdly expensive

    model = Priced("An interior door narrower than 0.7 m is usually measured wrong in the scan.")
    lesson = capture.capture_chat_lesson("indoor", "make the door wider", OPS, creds={}, provider=model, project=tmp_path,
                                         settings=_settings(cost_limit_request_usd=0.0001))
    assert lesson is not None and model.requests == [] and "make the door wider" in lesson.text  # template, no request


def test_capture_async_runs_inline_with_the_sync_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(capture.ENV_SYNC, "1")

    class Op:
        op, target, params = "delete_wall", "W030", {}

    assert capture.capture_async("indoor", "this wall does not exist", [Op()], settings=_settings(), creds={}) is None
    assert len(insights.wishes("indoor")) == 1
    monkeypatch.delenv(capture.ENV_SYNC)
    thread = capture.capture_async("indoor", "the low wall is a parapet of the stairs", [Op()], settings=_settings(), creds={})
    assert thread is not None
    thread.join(10)
    assert len(insights.wishes("indoor")) == 2
    assert os.environ.get(capture.ENV_SYNC) is None


# ------------------------------------------------------------------------------------- export preview / repo save

GAP_SCRIPT = "def run(data, params):\n    walls = [e for e in data.get('elements', []) if e.get('type') == 'wall']\n    return {'result': {'walls': len(walls)}, 'edits': []}\n"
PRIVATE_SCRIPT = "def run(data, params):\n    return {'result': {'where': 'C:\\\\Users\\\\someone\\\\scan'}, 'edits': []}\n"


def _adopt(kind: str, name: str, code: str) -> None:
    from samcloud.assistant.scripts import store as script_store

    meta, _state = script_store.register_candidate(kind, name, "Count the walls of the plan for a check.", code, None)
    assert meta is not None
    meta["status"] = script_store.STATUS_ADOPTED
    script_store.save_meta(meta)


@pytest.fixture
def _script_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from samcloud.assistant.scripts import store as script_store

    monkeypatch.setattr(script_store, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS_LIBRARY_DIR", str(tmp_path / "library"))
    return tmp_path / "library"


def test_export_preview_lists_lessons_and_scripts_and_writes_nothing(tmp_path: Path, _script_library: Path) -> None:
    _seed_base(tmp_path, "indoor", "A wall continues behind tall furniture along the same axis.")
    knowledge.add_lesson("indoor", "Interior doors are usually 0.8 m wide: check the measured door width.", source="review")
    knowledge.add_lesson("indoor", "The wall continues behind tall furniture on the same axis.", source="review")  # = shipped
    capture.capture_chat_lesson("indoor", "mach die Tür im Gang breiter", OPS, settings=_settings(), creds={})  # template
    _adopt("indoor", "Wall Counter", GAP_SCRIPT)
    _adopt("indoor", "Private Finder", PRIVATE_SCRIPT)
    base_before = (tmp_path / "base" / "indoor.jsonl").read_bytes()
    local_before = paths.lessons_path("indoor").read_bytes()

    preview = export.export_preview()

    assert preview["lessons_new"] == 1 and preview["lessons_merged"] == 1
    assert preview["new_texts"] == ["Interior doors are usually 0.8 m wide: check the measured door width."]
    assert preview["lessons_local"] == 1 and preview["wishes_local"] == 1  # the template wish stays local
    scripts = preview["scripts"]
    assert len(scripts["new"]) == 1 and "wall_counter" in scripts["new"][0].lower().replace(" ", "_")
    assert len(scripts["blocked"]) == 1 and scripts["changed"] == [] and scripts["unchanged"] == []
    assert str(tmp_path / "base" / "indoor.jsonl") in preview["targets"] and str(_script_library) in preview["targets"]
    assert (tmp_path / "base" / "indoor.jsonl").read_bytes() == base_before  # nothing written
    assert paths.lessons_path("indoor").read_bytes() == local_before and not _script_library.exists()

    report = knowledge.export_report()
    assert report["lessons_added"] == 1 and report["lessons_merged"] == 1 and report["scripts"] == 2 and report["errors"] == []
    dump = (tmp_path / "base" / "indoor.jsonl").read_text(encoding="utf-8")
    assert "mach die Tür" not in dump and store.TEMPLATE_HEAD not in dump  # the user's words never leave the machine
    assert "someone" not in "".join(path.read_text(encoding="utf-8") for path in _script_library.rglob("*") if path.is_file())

    again = export.export_preview()
    assert again["lessons_new"] == 0 and again["lessons_merged"] == 0
    assert again["scripts"]["new"] == [] and len(again["scripts"]["unchanged"]) == 1


def test_export_never_runs_git_or_any_other_process(tmp_path: Path, _script_library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the export must not start a process (no git add / commit / push)")

    for name in ("run", "call", "check_call", "check_output", "Popen"):
        monkeypatch.setattr(subprocess, name, forbidden)
    monkeypatch.setattr(os, "system", forbidden)
    monkeypatch.setattr(os, "startfile", forbidden, raising=False)
    knowledge.add_lesson("indoor", "A wall shelf does not stand on the floor of the room.", source="review")
    _adopt("indoor", "Wall Counter", GAP_SCRIPT)
    assert export.export_preview()["lessons_new"] == 1
    report = knowledge.export_report()
    assert report["errors"] == [] and report["lessons_added"] == 1 and report["scripts"] == 2
    sources = [Path(export.__file__).read_text(encoding="utf-8"),
               (Path(export.__file__).parents[2] / "app" / "components" / "assistant_knowledge.py").read_text(encoding="utf-8")]
    for source in sources:
        assert "subprocess" not in source and "import git" not in source and "os.system" not in source


@pytest.mark.parametrize("language", ["de", "en"])
def test_export_dialog_texts_preview_and_saved_hint(language: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from conftest import use_language
    from samcloud.app.components.assistant_knowledge import export_texts, preview_texts, saved_folders

    use_language(monkeypatch, language)
    preview = {"lessons_new": 2, "lessons_merged": 1, "lessons_local": 3, "new_texts": ["A rule one.", "A rule two."],
               "wishes_local": 2, "scripts": {"new": ["indoor/wall_counter"], "changed": [], "unchanged": ["outdoor/x"],
                                              "blocked": [{"name": "indoor/private", "reason": "path"}]},
               "targets": ["D:/repo/samcloud/assistant/knowledge_base/indoor.jsonl", "D:/repo/samcloud/assistant/scripts_library"]}
    lines, anything = preview_texts(preview)
    text = "\n".join(lines)
    assert anything and "2" in lines[0] and "3" in lines[0] and "A rule two." in text and "indoor/wall_counter" in text
    assert "indoor/private" in text and "knowledge_base" in text
    assert ("Chat" in text or "chat" in text)
    assert preview_texts({"scripts": {"unchanged": ["indoor/a"]}})[1] is False

    files = ["D:\\repo\\samcloud\\assistant\\knowledge_base\\indoor.jsonl",
             "D:\\repo\\samcloud\\assistant\\scripts_library\\indoor\\wall_counter\\script.py"]
    assert saved_folders(files) == ["D:/repo/samcloud/assistant/knowledge_base", "D:/repo/samcloud/assistant/scripts_library"]
    head, written, tone = export_texts({"paths": files, "lessons_added": 2, "lessons_merged": 1, "scripts": 2, "errors": []})
    assert tone == "positive" and len(written) == 3
    hint = written[-1]
    assert "knowledge_base" in hint and "scripts_library" in hint and "git" in hint
    assert ("committen" in hint) if language == "de" else ("commit" in hint)
