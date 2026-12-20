# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Unit tests of the quality-score core: data model, check runner, goal text (Definition of Done) and score history."""

from __future__ import annotations

import json
import time

import pytest

from samcloud.assistant import quality
from samcloud.assistant.quality import common, ledger
from samcloud.assistant.quality.model import Check, Scorecard, clamp01, weighted_score
from samcloud.assistant.quality.specs import INDOOR_SPECS, OUTDOOR_SPECS, spec, specs_for


@pytest.fixture(autouse=True)
def knowledge(tmp_path, monkeypatch):
    path = tmp_path / "knowledge"
    monkeypatch.setenv("SAMCLOUD_AI_KNOWLEDGE_DIR", str(path))
    return path


def card(kind: str = "indoor", scores: dict[str, float] | None = None, *, skipped: tuple[str, ...] = ()) -> Scorecard:
    checks = []
    for item in specs_for(kind):
        value = (scores or {}).get(item.id, 1.0)
        if item.id in skipped:
            checks.append(common.skipped(item.id, "no data"))
        else:
            checks.append(common.result(item.id, value, details=f"{item.id} at {value:.2f}", element_ids=[f"E{value:.2f}"]))
    return Scorecard(kind=kind, scope="level_1", score=weighted_score(checks), checks=checks, seconds=0.137)


# ------------------------------------------------------------------------------------------------------------- model

def test_specs_have_unique_ids_titles_and_positive_weights():
    ids = [item.id for item in INDOOR_SPECS + OUTDOOR_SPECS]
    assert len(ids) == len(set(ids))
    for item in INDOOR_SPECS + OUTDOOR_SPECS:
        assert item.title_de and item.title_en and item.goal and item.weight > 0
    assert all(i.startswith("indoor.") for i in (s.id for s in INDOOR_SPECS))
    assert all(i.startswith("outdoor.") for i in (s.id for s in OUTDOOR_SPECS))
    assert spec("outdoor.qa_cad").weight == 1.5
    with pytest.raises(KeyError):
        spec("indoor.nope")


def test_weighted_score_ignores_skipped_checks_and_clamps():
    good = common.result("indoor.extent", 1.0)
    bad = common.result("indoor.room_names", 0.0)  # weight 1.5
    skip = common.skipped("indoor.ifc_valid", "no export")
    assert weighted_score([good, bad, skip]) == pytest.approx(100.0 * 3.0 / 4.5)
    assert weighted_score([skip]) == 100.0
    assert clamp01(float("nan")) == 0.0 and clamp01(7) == 1.0 and clamp01("x") == 0.0 and clamp01(-0.3) == 0.0


def test_scorecard_roundtrip_failing_order_and_summary():
    scorecard = card(scores={"indoor.extent": 0.0, "indoor.walls_no_stubs": 0.4, "indoor.room_names": 0.9},
                     skipped=("indoor.ifc_valid",))
    data = scorecard.to_dict()
    assert data["failed"] == 3 and data["skipped"] == 1 and data["passed"] == len(INDOOR_SPECS) - 4
    json.dumps(data)  # JSON-safe
    again = Scorecard.from_dict(data)
    assert again.score == pytest.approx(round(scorecard.score, 2))
    assert [c.id for c in again.failing()] == ["indoor.extent", "indoor.walls_no_stubs", "indoor.room_names"]  # weight x missing
    lines = again.summary_lines(limit=2)
    assert len(lines) == 2 and lines[0].startswith("indoor.extent (0.00):") and "[E0.00]" in lines[0]
    assert again.check("indoor.ifc_valid").skipped


def test_check_dict_is_json_safe_and_caps_element_ids():
    check = Check("indoor.extent", "a", "b", 3.0, 0.5, False, "x", [f"E{i}" for i in range(100)],
                  metrics={"nan": float("nan"), "nested": {"v": 1.234567}, "arr": list(range(50))})
    data = check.to_dict()
    assert len(data["element_ids"]) == 60
    assert data["metrics"]["nan"] is None and data["metrics"]["nested"]["v"] == 1.2346 and len(data["metrics"]["arr"]) == 40
    json.dumps(data)


# ------------------------------------------------------------------------------------------------------------ runner

def test_run_checks_handles_skip_crash_missing_and_budget():
    def fine(_ctx):
        return common.result("indoor.extent", 0.73, details="ok")

    def skip(_ctx):
        raise common.Skip("nothing here")

    def crash(_ctx):
        raise ValueError("bad data")

    ids = ["indoor.extent", "indoor.outline_clean", "indoor.floor_closed", "indoor.ceiling_closed"]
    checks = common.run_checks(ids, {"indoor.extent": fine, "indoor.outline_clean": skip, "indoor.floor_closed": crash}, None)
    assert checks[0].score == 0.73 and not checks[0].passed
    assert checks[1].skipped and checks[1].details == "skipped: nothing here"
    assert checks[2].score == 0.0 and checks[2].details.startswith("error: ValueError: bad data")
    assert checks[3].skipped and "not implemented" in checks[3].details
    late = common.run_checks(ids[:1], {"indoor.extent": fine}, None, budget_s=1.0, started=time.monotonic() - 5.0)
    assert late[0].skipped and "time budget" in late[0].details


def test_score_delta_is_zero_when_only_the_check_budget_changes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    elapsed = 0.0
    calls = []
    values = {"outdoor.labels": 0.5, "outdoor.roof_fit": 0.8, "outdoor.roof_fit_strict": 0.19}
    monkeypatch.setattr(common, "time", SimpleNamespace(monotonic=lambda: elapsed))

    def measure(check_id):
        nonlocal elapsed
        elapsed += 1.0
        calls.append(check_id)
        return common.result(check_id, values[check_id])

    functions = {key: lambda ctx, key=key: measure(key) for key in values}

    def measure_card(budget):
        checks = common.run_checks(list(values), functions, None, budget_s=budget)
        return Scorecard("outdoor", "site", weighted_score(checks), checks, seconds=elapsed)

    before = measure_card(0.5)
    after = measure_card(10)
    assert calls == ["outdoor.roof_fit", "outdoor.roof_fit", "outdoor.roof_fit_strict", "outdoor.labels"]
    assert before.score > after.score
    run = quality.record_scorecards(tmp_path, "site", kind="outdoor", before=before, after=after,
                                    provider="local", model="test", extra={"applied_edits": 0})
    assert run["score_before"] == run["score_after"] == 80.0
    assert run["delta"] == ledger.read_ledger()[-1]["delta"] == 0.0
    assert run["regressed"] == run["improved"] == []
    roof = next(check for check in run["before"]["checks"] if check["id"] == "outdoor.roof_fit_strict")
    assert roof["skipped"] and "time budget" in roof["details"]
    assert "outdoor.roof_fit_strict" in run["failing_after"]


def test_geometry_helpers():
    assert common.cross2((1.0, 0.0), (0.0, 1.0)) == 1.0
    assert common.turn_deg(common.finite_points([[1, 0]])[0], common.finite_points([[0, 1]])[0]) == pytest.approx(90.0)
    assert len(common.finite_points([[0.1, 0.2], [float("nan"), 1.0], [0.3, 0.4]])) == 2
    assert common.polygon_of([[0.1, 0.1], [1.1, 0.13]]) is None
    bow_tie = common.polygon_of([[0.03, 0.01], [2.07, 2.02], [2.05, 0.04], [0.01, 2.03]])
    assert bow_tie is not None and bow_tie.is_valid and bow_tie.area > 0.9
    assert common.ratio_score(1, 4) == 0.75 and common.ratio_score(3, 0) == 1.0
    assert common.id_list([f"E{i}" for i in range(10)], 3) == "E0, E1, E2 (+7 more)"


def test_knowledge_dir_and_project_hash(knowledge, tmp_path):
    assert common.knowledge_dir() == knowledge
    first, second = common.project_hash(tmp_path / "a"), common.project_hash(tmp_path / "b")
    assert first != second and len(first) == 16 and common.project_hash(tmp_path / "a") == first


# -------------------------------------------------------------------------------------------------------------- goal

@pytest.mark.parametrize("kind", ["indoor", "outdoor"])
def test_goal_spec_lists_every_check_once(kind):
    text = quality.goal_spec(kind)
    assert text.startswith(f"DEFINITION OF DONE - {kind}")
    for item in specs_for(kind):
        assert text.count(f"- {item.id} ") == 1
    other = OUTDOOR_SPECS if kind == "indoor" else INDOOR_SPECS
    assert not any(item.id in text for item in other)
    assert text.isascii() or kind == "indoor"  # English prompt text
    assert 12 <= len(text.splitlines()) <= 50  # v2: 26 indoor checks + intro, "also" lines and outro; 40 outdoor checks
    assert "Also part of a clean result" in text


@pytest.mark.parametrize("kind", ["indoor", "outdoor"])
def test_goal_spec_compact_keeps_every_id_and_is_shorter(kind):
    full, compact = quality.goal_spec(kind), quality.goal_spec(kind, compact=True)
    assert len(compact) < 0.5 * len(full) and "Also part" not in compact
    for item in specs_for(kind):
        assert f"- {item.id}: " in compact


def test_goal_spec_unknown_kind_is_indoor():
    assert quality.goal_spec("whatever") == quality.goal_spec("indoor")


def test_goal_mentions_the_owner_targets():
    outdoor = quality.goal_spec("outdoor")
    assert "under parked" in outdoor and "swissBUILDINGS3D" in outdoor and "labelled" in outdoor
    indoor = quality.goal_spec("indoor")
    assert "German and English" in indoor and "floor and ceiling" in indoor


# ------------------------------------------------------------------------------------------------------------ ledger

def test_record_scorecards_writes_report_and_anonymous_ledger(tmp_path, knowledge):
    project = tmp_path / "some_project"
    before = card(scores={"indoor.extent": 0.0, "indoor.room_names": 0.5})
    after = card(scores={"indoor.extent": 1.0, "indoor.room_names": 0.5, "indoor.walls_no_stubs": 0.6})
    run = quality.record_scorecards(project, "level_1", kind="indoor", before=before, after=after, provider="ollama",
                                    model="qwen3.5:27b", extra={"edits": 7, "note": "free text with C:\\path", "ops": ["move_wall"]})
    assert run["delta"] == pytest.approx(round(after.score - before.score, 2))
    assert run["improved"] == ["indoor.extent"] and run["regressed"] == ["indoor.walls_no_stubs"]
    runs = quality.read_runs(project, "level_1")
    assert len(runs) == 1 and runs[0]["provider"] == "ollama"
    lines = (knowledge / "quality_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["project_hash"] == common.project_hash(project)
    assert "some_project" not in lines[0] and "path" not in json.dumps(row["extra"])
    assert row["extra"] == {"edits": 7, "ops": ["move_wall"]}
    assert row["checks_after"]["indoor.extent"] == 1.0


def test_record_scorecards_accepts_dicts_appends_and_caps_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "MAX_RUNS", 3)
    first = card("outdoor").to_dict()
    for index in range(5):
        quality.record_scorecards(tmp_path, "site", kind="outdoor", before=first, after=first, provider="claude_code",
                                  model=f"m{index}")
    runs = quality.read_runs(tmp_path, "site")
    assert [r["model"] for r in runs] == ["m2", "m3", "m4"]
    rows = ledger.read_ledger("outdoor")
    assert len(rows) == 5 and ledger.read_ledger("indoor") == []


def test_record_scorecards_survives_unwritable_report(tmp_path):
    blocker = tmp_path / "reports"
    blocker.write_text("a file where the reports folder should be", encoding="utf-8")
    run = quality.record_scorecards(tmp_path, "level_1", kind="indoor", before=card(), after=card(), provider="x", model="y")
    assert run["delta"] == 0.0
    assert quality.read_runs(tmp_path, "level_1") == []


def test_read_runs_and_ledger_tolerate_garbage(tmp_path, knowledge):
    path = ledger.quality_report_path(tmp_path, "lev el/1")
    assert path.name == "ai_quality_lev_el_1.json"
    path.parent.mkdir(parents=True)
    path.write_text("not json", encoding="utf-8")
    assert quality.read_runs(tmp_path, "lev el/1") == []
    knowledge.mkdir(parents=True, exist_ok=True)
    (knowledge / "quality_ledger.jsonl").write_text('{"kind": "indoor"}\nnot json\n[1]\n', encoding="utf-8")
    assert ledger.read_ledger() == [{"kind": "indoor"}]
