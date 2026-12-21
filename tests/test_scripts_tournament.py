# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Expert-script tournament (P3): slots, versions, ledger, retire rule, duplicate rejection, hold-out gate, plugin vs
ops path, the review wiring behind ``scripts_tournament`` and a fake-provider optimisation loop with its harvest report.
Fake scorers / quality / providers only; temp folders only; no network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review, review_learning
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.knowledge import paths
from samcloud.assistant.quality.model import Check, Scorecard
from samcloud.assistant.scripts import library, plugins, tournament
from samcloud.assistant.scripts.config import ScriptSettings
from samcloud.assistant.scripts.slots import SLOTS, V0, V0_CODE, PluginResult, ops_evidence_score

CEILING = SLOTS["ceiling"]
CREDS = {"openai_api_key": "sk-test-DUMMY-0000"}


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.delenv("SAMCLOUD_AI_SCRIPTS", raising=False)
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)
    monkeypatch.delenv(plugins.ENV_PLUGINS, raising=False)
    from samcloud.assistant.scripts import config as script_config
    from samcloud.assistant.scripts import store as script_store

    monkeypatch.setattr(script_store, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(script_config, "_paths", lambda: (ai_settings.DEFAULTS_PATH, tmp_path / "user.yaml"))
    return tmp_path


def _settings(**overrides: Any) -> ScriptSettings:
    values = {"scripts_tournament": True, "scripts_holdout_projects": ["holdout_bench"], "scripts_tournament_min_gain": 0.05}
    values.update(overrides)
    return ScriptSettings(**values)


def _card(realism: float, hygiene: float, ids: list[str] | None = None) -> Scorecard:
    checks = [Check("indoor.wall_face_fit", "Wand", "Wall fit", 10.0, realism, realism > 0.9, "fit", list(ids or [])),
              Check("indoor.wall_geometry", "Geo", "Geometry", 10.0, hygiene, hygiene > 0.9, "geo", [])]
    return Scorecard(kind="indoor", scope=LEVEL_ID, score=50.0 * (realism + hygiene), checks=checks, seconds=0.0)


class FakeScorer:
    """Score from the ops: realism 0.5 + gain per target (``gains``), hygiene ``hygiene`` per target (default flat)."""

    def __init__(self, gains: dict[str, float], hygiene: dict[str, float] | None = None) -> None:
        self.gains, self.hygiene, self.calls = gains, dict(hygiene or {}), 0

    def baseline(self) -> Scorecard:
        return _card(0.5, 0.8)

    def score(self, ops: list[dict[str, Any]]) -> tournament.ScoreOutcome:
        self.calls += 1
        targets = {str(op.get("target")) for op in ops}
        realism = 0.5 + sum(self.gains.get(target, 0.0) for target in targets)
        hygiene = 0.8 + sum(self.hygiene.get(target, 0.0) for target in targets)
        return tournament.ScoreOutcome(_card(min(1.0, realism), min(1.0, hygiene)), True, list(ops), 0)


def ops_code(*targets: str, height: float = 2.5) -> str:
    rows = ", ".join(f"{{'op': 'set_room_heights', 'target': '{target}', 'params': {{'ceiling_m': {height}}}}}"
                     for target in targets)
    return f"def run(evidence):\n    return [{rows}]\n"


EVIDENCE = {"slot": "ceiling", "params": {"min_points": 1}, "focus": [
    {"id": "R001", "type": "room", "outline": [[0, 0], [4, 0], [4, 5], [0, 5]], "points": [[1, 1, 2.5, 6, 0]] * 30,
     "point_count": 30},
    {"id": "R002", "type": "room", "outline": [[4, 0], [8, 0], [8, 5], [4, 5]], "points": [[5, 1, 2.5, 6, 0]] * 30,
     "point_count": 30}], "neighbours": []}


def _versions(*items: tuple[str, str]) -> list[tuple[str, str | None, str]]:
    return [(V0, None, V0_CODE), *((version, V0, code) for version, code in items)]


# ------------------------------------------------------------------------------------------------ best / ties
def test_best_version_wins_and_the_ledger_counts_runs_and_wins() -> None:
    settings = _settings()
    outcome = tournament.run_slot_tournament(CEILING, EVIDENCE, FakeScorer({"R001": 0.1, "R002": 0.2}), settings=settings,
                                             versions=_versions(("v1", ops_code("R001")), ("v2", ops_code("R001", "R002"))))
    assert outcome.winner == "v2" and [op["target"] for op in outcome.ops] == ["R001", "R002"]
    wins = {run.version: run.win for run in outcome.runs}
    assert wins == {V0: False, "v1": False, "v2": True}
    rows = tournament.ledger_rows(outcome, run_id="r1", project_hash="p1", kind="indoor", applied=True)
    library.append_ledger("ceiling", rows)
    stats = library.version_stats("ceiling")
    assert stats["v2"]["runs"] == 1 and stats["v2"]["wins"] == 1 and stats["v1"]["wins"] == 0
    assert stats["v2"]["mean_delta"] > stats["v1"]["mean_delta"] > 0


def test_ties_prefer_fewer_ops_then_the_older_version_and_v0_beats_no_gain() -> None:
    settings = _settings()
    gains = {"R001": 0.1, "R002": 0.0}
    fewer = tournament.run_slot_tournament(CEILING, EVIDENCE, FakeScorer(gains), settings=settings,
                                           versions=_versions(("v1", ops_code("R001", "R002")), ("v2", ops_code("R001"))))
    assert fewer.winner == "v2"  # same delta, one op instead of two
    older = tournament.run_slot_tournament(CEILING, EVIDENCE, FakeScorer(gains), settings=settings,
                                           versions=_versions(("v1", ops_code("R001")), ("v2", ops_code("R001", height=2.4))))
    assert older.winner == "v1"  # same delta, same op count: the older version
    none = tournament.run_slot_tournament(CEILING, EVIDENCE, FakeScorer({"R001": 0.0}), settings=settings,
                                          versions=_versions(("v1", ops_code("R001"))))
    assert none.winner == V0 and not none.ops and next(run for run in none.runs if run.version == V0).win


def test_the_guard_refuses_a_total_gain_bought_with_a_hygiene_drop() -> None:
    outcome = tournament.run_slot_tournament(CEILING, EVIDENCE, FakeScorer({"R001": 0.3}, {"R001": -0.1}),
                                             settings=_settings(), versions=_versions(("v1", ops_code("R001"))))
    assert outcome.winner == V0 and outcome.runs[1].deltas["total"] > 0 and outcome.runs[1].deltas["hygiene"] < 0


def test_the_best_per_element_merges_a_second_version_on_untouched_elements() -> None:
    outcome = tournament.run_slot_tournament(CEILING, EVIDENCE, FakeScorer({"R001": 0.2, "R002": 0.1}), settings=_settings(),
                                             versions=_versions(("v1", ops_code("R001")), ("v2", ops_code("R002"))))
    assert outcome.winner == "v1" and outcome.merged == ["v2"]
    assert sorted(op["target"] for op in outcome.ops) == ["R001", "R002"]
    assert all(run.win for run in outcome.runs if run.version in ("v1", "v2"))


# ------------------------------------------------------------------------------------------------------ retire
def _ledger(version: str, runs: int, wins: int, delta: float) -> None:
    library.append_ledger("ceiling", [{"run": f"r{i}", "project": "p", "slot": "ceiling", "version": version, "ok": True,
                                       "win": i < wins, "delta_total": delta, "at": f"2026-12-02T00:00:{i:02d}"}
                                      for i in range(runs)])


def test_retire_after_ten_runs_never_the_best_and_only_moved() -> None:
    for name in ("v1", "v2", "v3", "v4"):
        library.add_version("ceiling", ops_code("R001", height=2.0 + int(name[1]) / 10), parent=V0, status=library.ACTIVE)
    _ledger("v1", 10, 0, 0.0)  # never won in 10 runs -> retired
    _ledger("v2", 10, 6, -0.2)  # the best (most wins) although its mean delta is negative -> kept
    _ledger("v3", 10, 1, -0.5)  # consistently worse -> retired
    _ledger("v4", 9, 0, 0.0)  # only 9 runs -> kept
    planned = library.retire("ceiling", settings=_settings(), dry_run=True)
    assert sorted(item["version"] for item in planned) == ["v1", "v3"]
    assert (library.slot_dir("ceiling") / "v1.py").is_file()  # the dry run changed nothing
    done = library.retire("ceiling", settings=_settings())
    assert sorted(item["version"] for item in done) == ["v1", "v3"]
    retired = library.slot_dir("ceiling") / "retired"
    assert (retired / "v1.py").is_file() and (retired / "v1.json").is_file() and not (library.slot_dir("ceiling") / "v1.py").exists()
    meta, code = library.load_version("ceiling", "v1")
    assert meta["status"] == library.RETIRED and "0 wins" in meta["retired_reason"] and code
    assert sorted(meta["id"] for meta in library.active_versions("ceiling")) == ["v2", "v4"]
    assert library.best_version("ceiling") == "v2"


def test_the_active_cap_retires_the_worst_proven_version() -> None:
    for name in ("v1", "v2", "v3"):
        library.add_version("ceiling", ops_code("R001", height=2.0 + int(name[1]) / 10), parent=V0, status=library.ACTIVE)
    _ledger("v1", 10, 5, 0.3)
    _ledger("v2", 10, 2, 0.1)
    _ledger("v3", 10, 4, 0.2)
    planned = library.retire_decisions("ceiling", _settings(scripts_slot_max_active=2))
    assert [item["version"] for item in planned] == ["v2"] and "active versions" in planned[0]["reason"]


# ------------------------------------------------------------------------------------------------- duplicates
def test_duplicates_are_rejected_by_ast_and_by_behaviour() -> None:
    settings = _settings(scripts_holdout_projects=[])
    original = ops_code("R001")
    first = tournament.propose_version("ceiling", original, "first", evidence=EVIDENCE, settings=settings)
    assert first["ok"] and first["status"] == library.ACTIVE and first["parent"] == V0
    renamed = ("def run(evidence):\n    # the same, other words\n    result = [{'op': 'set_room_heights', 'target': 'R001', "
               "'params': {'ceiling_m': 2.5}}]\n    return result\n")
    same_ast = "def run(ev):\n    '''doc'''\n    return [{'op': 'set_room_heights', 'target': 'R001', 'params': {'ceiling_m': 2.5}}]\n"
    answer = tournament.propose_version("ceiling", same_ast, "renamed", evidence=EVIDENCE, settings=settings)
    assert not answer["ok"] and "duplicate" in answer["reason"] and answer["duplicate_of"] == first["version"]
    known = {first["version"]: tournament.run_version(CEILING, original, EVIDENCE, settings).behaviour}
    answer = tournament.propose_version("ceiling", renamed, "same output", evidence=EVIDENCE, known_behaviour=known,
                                        settings=settings)
    assert not answer["ok"] and "duplicate behaviour" in answer["reason"] and answer["duplicate_of"] == first["version"]
    noop = "def run(evidence):\n    found = [e for e in evidence.get('focus', []) if e.get('id') == 'none']\n    return found\n"
    answer = tournament.propose_version("ceiling", noop, "does nothing", evidence=EVIDENCE, settings=settings)
    assert not answer["ok"] and answer["duplicate_of"] == V0
    assert [meta["id"] for meta in library.all_versions("ceiling")] == [first["version"]]


def test_a_bad_version_is_refused_with_the_reason() -> None:
    settings = _settings(scripts_holdout_projects=[])
    assert "run(evidence)" in tournament.propose_version("ceiling", "def run(a, b):\n    return []\n", "x",
                                                         evidence=EVIDENCE, settings=settings)["reason"]
    assert "not allowed" in tournament.propose_version("ceiling", "import os\ndef run(e):\n    return []\n", "x",
                                                       evidence=EVIDENCE, settings=settings)["reason"]
    crash = tournament.propose_version("ceiling", "def run(e):\n    return 1 / 0\n", "x", evidence=EVIDENCE, settings=settings)
    assert not crash["ok"] and "ZeroDivisionError" in crash["reason"]


# -------------------------------------------------------------------------------------------------- hold-outs
def _holdout(evidence: dict[str, Any] | None) -> None:
    key = "holdoutkey000001"
    library.save_evidence("ceiling", key, evidence, holdout=True)
    tournament._write_holdout_index({"holdout_bench": {"kind": "indoor", "keys": [key], "at": "now"}})


def test_the_holdout_gate_blocks_a_regression_waits_without_evidence_and_activates_a_clean_version() -> None:
    settings = _settings()
    waiting = tournament.propose_version("ceiling", ops_code("R001"), "no hold-out evidence yet", evidence=EVIDENCE,
                                         settings=settings)
    assert waiting["ok"] and waiting["status"] == library.PENDING and "holdout_bench" in waiting["reason"]
    _holdout(EVIDENCE)
    assert tournament.promote_pending("ceiling", settings) == [waiting["version"]]
    bad = ("def run(evidence):\n    return [{'op': 'set_room_heights', 'target': 'R999', 'params': {'ceiling_m': 2.5}},\n"
           "            {'op': 'set_room_heights', 'target': 'R001', 'params': {'ceiling_m': 2.4}}]\n")
    blocked = tournament.propose_version("ceiling", bad, "touches an unknown room", evidence=EVIDENCE, settings=settings)
    assert blocked["ok"] and blocked["status"] == library.REJECTED and "invalid" in blocked["reason"]
    assert library.load_version("ceiling", blocked["version"])[0]["parent"] == V0  # no version has won yet: parent v0
    clean = tournament.propose_version("ceiling", ops_code("R001", "R002"), "both rooms", evidence=EVIDENCE,
                                       settings=settings)
    assert clean["status"] == library.ACTIVE and clean["gate"]["ok"] is True
    _holdout(None)  # a hold-out without focus elements of the slot counts as passed
    assert tournament.holdout_gate(CEILING, ops_code("R002"), V0, settings=settings)["ok"] is True


def test_evidence_score_proxy() -> None:
    assert ops_evidence_score(EVIDENCE, [])["score"] == 0
    assert ops_evidence_score(EVIDENCE, [{"op": "x", "target": "R001", "params": {}}])["score"] == 1.0
    assert ops_evidence_score(EVIDENCE, [{"op": "x", "target": "R404", "params": {}}])["invalid"] == 1


# ---------------------------------------------------------------------------------------- plugin vs ops path
def _pavement() -> tuple[list[Any], Any]:
    from shapely.geometry import box

    from samcloud.drone import contracts as c

    rng = np.random.default_rng(3)
    road = rng.uniform([0.03, 0.03], [11.97, 9.97], size=(2400, 2))
    grass = rng.uniform([12.03, 0.03], [15.97, 9.97], size=(600, 2))
    xyz = np.column_stack((np.vstack((road, grass)), np.full(3000, 400.0)))
    classes = np.concatenate((np.full(2400, c.ROAD), np.full(600, 2))).astype(np.uint16)
    polygons = [c.PavementPolygon(1, "road", box(0.0, 0.0, 10.0, 10.0))]
    return polygons, c.PointSet(xyz=xyz, classes=classes)


PAVEMENT_FIX = ("def run(evidence):\n    item = evidence['items'][0]\n"
                "    return {'replace': [{'id': item['id'], 'ring': [[0, 0], [12, 0], [12, 10], [0, 10]]}], 'notes': 'grown'}\n")


def test_plugin_slots_write_the_step_result_directly_and_respect_opt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    polygons, ps = _pavement()
    off, report = plugins.run_step_plugins("pavement", polygons, ps=ps, settings=_settings(scripts_tournament=False))
    assert off is polygons and report == {}
    versions = {"pavement_boundary": [(V0, None, V0_CODE), ("v1", V0, PAVEMENT_FIX)]}
    new, report = plugins.run_step_plugins("pavement", polygons, project=tmp_path, ps=ps, settings=_settings(), versions=versions)
    assert report["slots"]["pavement_boundary"]["winner"] == "v1" and report["slots"]["pavement_boundary"]["replaced"] == 1
    assert new[0].polygon.bounds == (0.0, 0.0, 12.0, 10.0) and polygons[0].polygon.bounds == (0.0, 0.0, 10.0, 10.0)
    rows = library.read_ledger("pavement_boundary")
    assert {row["version"]: row["win"] for row in rows} == {V0: False, "v1": True} and all(row["applied"] is not None for row in rows)
    assert not (Path(tmp_path) / "products" / "assistant").exists()  # no edits.json: the plugin path skips the history
    monkeypatch.setenv(plugins.ENV_PLUGINS, "0")  # undo = rerun the step with v0
    again, report = plugins.run_step_plugins("pavement", polygons, ps=ps, settings=_settings(), versions=versions)
    assert again is polygons and report == {}


def test_plugin_results_are_validated() -> None:
    result, warnings = PluginResult.from_json({"replace": [{"id": 1, "ring": [[0, 0], [1, 0]]}, {"id": 2, "ring": [[0, 0], [1, 0], [1, 1]]}]},
                                              "pavement_boundary")
    assert len(result.replace) == 1 and warnings and "3 points" in warnings[0]
    planes, _ = PluginResult.from_json({"replace": [{"building_id": 1, "index": 0, "normal": [2, 0, 0], "d": -4}]}, "facade_plane")
    assert planes.replace[0]["normal"] == [1.0, 0.0, 0.0] and planes.replace[0]["d"] == -2.0


class PlanQuality:
    """Fake quality package: realism 0.6, +0.15 per room whose dict changed against the first plan it saw."""

    def __init__(self) -> None:
        self.rooms: dict[str, str] | None = None
        self.calls = 0

    def _rooms(self, plan: Any) -> dict[str, str]:
        return {room.id: json.dumps(room.to_dict(), sort_keys=True, default=str) for room in getattr(plan, "rooms", [])}

    def compute_scorecard(self, project_dir: Any, scope: str, *, kind: str, plan: Any = None) -> Scorecard:
        self.calls += 1
        if plan is None:
            from samcloud.bim.plan_model import load_plan_model
            from samcloud.assistant.paths import plan_model_path

            plan = load_plan_model(plan_model_path(project_dir, scope))
        rooms = self._rooms(plan)
        if self.rooms is None:
            self.rooms = rooms
        changed = sum(1 for key, value in rooms.items() if self.rooms.get(key) != value)
        return _card(min(1.0, 0.6 + 0.15 * changed), 0.9, ["R001", "R002"])

    def goal_spec(self, kind: str, compact: bool = False) -> str:
        return "- indoor.wall_face_fit: walls fit the points"

    def record_scorecards(self, *args: Any, **kwargs: Any) -> dict:
        return {}


def test_ops_slots_go_through_qa_and_the_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    library.add_version("ceiling", ops_code("R001"), parent=V0, status=library.ACTIVE)
    monkeypatch.setattr(review_learning, "_quality", lambda: PlanQuality())
    domain = review._domain(project, LEVEL_ID, "indoor")
    result = tournament.run_tournament(project, LEVEL_ID, "indoor", domain, domain.load_base(), settings=_settings())
    assert not result.error and result.edit_id and result.applied_changes > 0
    assert [outcome.slot for outcome in result.slots] == ["wall_behind_occluder", "desk_under_monitor", "ceiling"]
    ceiling = next(outcome for outcome in result.slots if outcome.slot == "ceiling")
    assert ceiling.winner == "v1" and ceiling.summary()["deltas"]["realism"] > 0
    from samcloud.assistant.history import History

    record = History.load(project, LEVEL_ID, domain.history_backend()).edit(result.edit_id)
    assert record["source"] == "scripts_tournament" and record["ops"][0]["op"] == "set_room_heights"
    from assistant_synthetic import make_plan

    stored = {room.id: room.to_dict() for room in domain.load_base().rooms}
    fresh = {room.id: room.to_dict() for room in make_plan().rooms}
    assert stored["R001"] != fresh["R001"] and stored["R002"] == fresh["R002"]  # the plan file carries the winner
    evidence = result.evidence["ceiling"]
    assert evidence["focus"][0]["points"] and len(evidence["focus"][0]["points"][0]) == 5
    assert evidence["focus"][0]["hotspots"][0]["check"] == "indoor.wall_face_fit"
    assert library.load_evidence("ceiling", result.project_hash)["evidence"]["slot"] == "ceiling"
    assert tournament.last_report(project, LEVEL_ID)["edit_id"] == result.edit_id
    rows = library.read_ledger("ceiling")
    assert {row["version"]: row["win"] for row in rows} == {V0: False, "v1": True}


# ------------------------------------------------------------------------------------------------- review hook
def _review_settings() -> ai_settings.AssistantSettings:
    return ai_settings.AssistantSettings(enabled=True, auto_review=True, provider="openai", model="fake-model",
                                         cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0, review_batch_size=6)


def test_the_review_keeps_the_old_path_with_the_switch_off_and_runs_the_tournament_with_it_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bench.optimize_loop import FakeReviewProvider, provider_patch

    project = make_project(tmp_path, with_cloud=True)
    quality = PlanQuality()  # Keep one reference model for the tournament and the final measurement.
    monkeypatch.setattr(review_learning, "_quality", lambda: quality)
    monkeypatch.setattr("samcloud.assistant.agent.run_qa", lambda plan, *, baseline, work_dir: _qa_ok())
    (tmp_path / "user.yaml").write_text("scripts_tournament: false\n", encoding="utf-8")
    fake = FakeReviewProvider()
    seen: list[list[str]] = []
    original = fake.chat

    def chat(messages: list[Any], tools: list[Any], **kwargs: Any) -> Any:
        seen.append([spec.name for spec in tools])
        return original(messages, tools, **kwargs)

    fake.chat = chat  # type: ignore[method-assign]
    with provider_patch(fake):
        report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_review_settings(), creds=CREDS,
                                   logger=lambda _m: None)
    assert report.status in ("ok", "no_changes")
    assert not any("improve_slot_script" in names for names in seen) and "run_script" in seen[0]
    assert tournament.last_report(project, LEVEL_ID) is None and not any("tournament" in note for note in report.notes)

    (tmp_path / "user.yaml").write_text("scripts_tournament: true\nscripts_holdout_projects: []\n", encoding="utf-8")
    library.add_version("ceiling", ops_code("R001"), parent=V0, status=library.ACTIVE)
    seen.clear()
    fake.start_run(1)
    with provider_patch(fake):
        report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_review_settings(), creds=CREDS,
                                   logger=lambda _m: None)
    assert any("improve_slot_script" in names for names in seen)
    summary = tournament.last_report(project, LEVEL_ID)
    assert summary is not None and summary["edit_id"] and any("scripts tournament" in note for note in report.notes)
    assert summary["edit_id"] in report.edit_ids and report.applied_ops > 0
    assert report.score_after > report.score_before
    assert [call["tool"] for call in fake.calls if call["run"] == 1][:1] == ["improve_slot_script"]
    added = [meta for meta in library.all_versions("ceiling") if meta["id"] != "v1"]
    assert added and added[0]["parent"] == "v1" and added[0]["source"] == "ai"  # lineage: the best version it improved


def _qa_ok() -> Any:
    from samcloud.assistant.qa import QaResult

    return QaResult(True, [], [], None, 0, "ok")


# --------------------------------------------------------------------------------------- fake-provider loop
def test_a_fake_provider_loop_writes_ledger_versions_and_harvest_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bench import optimize_loop

    project = make_project(tmp_path / "bench", with_cloud=True)
    holdout = make_project(tmp_path / "hold", with_cloud=True)
    monkeypatch.setattr(review_learning, "_quality", lambda: PlanQuality())
    monkeypatch.setattr("samcloud.assistant.agent.run_qa", lambda plan, *, baseline, work_dir: _qa_ok())
    fake = optimize_loop.FakeReviewProvider()
    fake.correction_params = {"ceiling_m": 2.45}  # the synthetic ceiling points give the plan's own height
    summary = optimize_loop.run_loop([str(project)], runs=2, provider="fake", workspace="inplace",
                                     report_dir=tmp_path / "harvest", holdouts=[str(holdout)], log=lambda _m: None, fake=fake)
    runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in summary["reports"]]
    assert [item["run"] for item in runs] == [1, 2] and Path(summary["summary_path"]).is_file()
    # ledger + a new version with lineage
    rows = library.read_ledger("ceiling")
    assert {row["run"] for row in rows} and V0 in {row["version"] for row in rows}
    versions = library.all_versions("ceiling")
    assert versions and versions[0]["parent"] == V0 and versions[0]["status"] == library.ACTIVE
    assert "v1" in {row["version"] for row in rows}  # the AI's version competed in run 2
    # harvest: the AI corrected a room ceiling in both runs -> the ceiling slot is systematically wrong
    harvest = runs[-1]["harvest"]
    assert harvest["by_slot"].get("ceiling", 0) >= 2
    assert {"slot": "ceiling", "op": "set_room_heights", "runs": [1, 2]} in harvest["recurring"]
    assert harvest["systematically_wrong"][0]["slot"] == "ceiling"
    curve = summary["curve"]
    assert len(curve) == 2 and all(set(point) >= {"pipeline_v0", "scripts_only", "scripts_ai"} for point in curve)
    assert summary["library"]["ceiling"]["lineage"]["v1"] == V0


def test_harvest_counts_recurring_corrections() -> None:
    from samcloud.bench.optimize_loop import harvest

    run1 = [{"op": "move_wall", "slot": "wall_behind_occluder"}, {"op": "rename_room", "slot": "none"}]
    run2 = [{"op": "move_wall", "slot": "wall_behind_occluder"}]
    data = harvest([run1, run2])
    assert data["by_op"] == {"move_wall": 2, "rename_room": 1}
    assert data["recurring"] == [{"slot": "wall_behind_occluder", "op": "move_wall", "runs": [1, 2]}]
    assert data["systematically_wrong"] == [{"slot": "wall_behind_occluder", "corrections": 2}]


def test_tournament_blocks_a_new_export_mismatch_even_with_a_quality_gain(tmp_path, monkeypatch):
    project = make_project(tmp_path, with_cloud=True)
    domain = review._domain(project, LEVEL_ID, "indoor")
    base = domain.load_base()
    scorer = tournament.OpsScorer(project, LEVEL_ID, "indoor", domain, base, quality=PlanQuality())
    scorer.baseline()
    op = {"op": "set_wall_thickness", "target": "W005", "params": {"thickness_m": 0.15}}
    monkeypatch.setattr("samcloud.assistant.export_consistency.model_consistency",
                        lambda model: {} if model is base else {"keys": [["W005", "thickness"]]})
    outcome = scorer.score([op])
    assert outcome.applied and not outcome.qa_ok and outcome.card is None
