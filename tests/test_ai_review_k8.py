# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Smarter AI review: comparison sheets (A1), root-cause probe (A2), spread photo views (A3), scale check (A4),
work order / lean batches (A5), rejection table + check_edit + group salvage (A6), general rules (A7) and the auto
stage without an LLM (A8).

Synthetic projects, fake providers, fake scorecards and a fake sandbox runner where needed: no GPU, no LLM, no real
project."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review_depth
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.knowledge import paths
from samcloud.assistant.providers.base import ToolCall


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    _LEARNED["root"] = str(tmp_path / "learned")  # the repository folder samcloud/learned of this test
    review_depth.clear()
    yield tmp_path
    review_depth.clear()


_LEARNED: dict[str, str] = {}


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    return ai_settings.AssistantSettings(**{"enabled": True, "auto_review": True, "provider": "openai",
                                            "model": "fake-model", "review_learned_dir": "",
                                            "review_learned_repo_dir": _LEARNED.get("root", ""), **overrides})


# ================================================================================================ A1 sheets
def test_a1_sheet_is_four_tiles_with_the_score_caption_and_the_budget_caps_the_stored_files(tmp_path: Path) -> None:
    from samcloud.assistant.review_sheets import SheetBudget, compose_sheet, crop_box, score_caption

    tiles = [np.full((100, 80, 3), value, dtype=np.uint8) for value in (10, 80, 160, 240)]
    caption = score_caption("building-1", "DJI_0001.JPG", 0.52, 0.61)
    assert caption == "building-1 in DJI_0001.JPG: photo realism 0.52 -> 0.61 (+0.09)"
    sheet = compose_sheet(tiles, ["photo", "model before", "model after", "overlay"], caption, tile_height=120)
    assert sheet.shape[0] == 120 + 26 and sheet.shape[1] >= 4 * 96  # four tiles side by side + the caption bar
    assert crop_box((40, 40, 60, 60), (400, 600))[0] < 40 and crop_box(None, (400, 600)) == (0, 0, 600, 400)
    budget = SheetBudget(tmp_path / "sheets", limit=2)
    assert budget.store("building-1", b"png1") is not None and budget.store("fence-1", b"png2") is not None
    assert budget.store("tree-1", b"png3") is None and budget.refused == 1  # max N per run
    assert len(list((tmp_path / "sheets").glob("*.png"))) == 2


def _fake_view(tmp_path: Path) -> Any:
    import cv2

    image = tmp_path / "photo.jpg"
    cv2.imwrite(str(image), np.full((60, 90, 3), 128, dtype=np.uint8))
    return SimpleNamespace(name="photo.jpg", image_path=image, depth_path=None, cam=None)


def test_a1_comparison_sheet_is_withheld_without_a_privacy_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import review_sheets, review_visual

    view = _fake_view(tmp_path)
    monkeypatch.setattr(review_visual, "_privacy", lambda project, path, rgb: None)  # mask missing: fail-closed
    data, info = review_sheets.comparison_sheet(tmp_path, object(), "building-1", None, object(), view=view)
    assert data is None and info.get("withheld")


def test_a1_comparison_sheet_renders_and_the_rerender_check_attaches_it(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import review_sheets, review_tools_visual, review_visual
    from samcloud.assistant.visual import debug_overlay, views

    view = _fake_view(tmp_path)
    blurred: list[bool] = []

    def privacy(project: Any, path: Any, rgb: np.ndarray) -> np.ndarray:
        blurred.append(True)
        return np.zeros_like(rgb)

    edge = SimpleNamespace(element_id="building-1", samples=(), u0=20.0, v0=10.0, u1=50.0, v1=40.0)
    monkeypatch.setattr(review_visual, "_privacy", privacy)
    monkeypatch.setattr(views, "project_geometry", lambda geometry, photo, depth=None: SimpleNamespace(
        edges=[edge], width=90, height=60))
    monkeypatch.setattr(debug_overlay, "draw_projection", lambda image, projected, privacy=False: np.asarray(image))
    data, info = review_sheets.comparison_sheet(tmp_path, object(), "building-1", object(), object(), before=0.4,
                                                after=0.7, view=view)
    assert data and data[:4] == b"\x89PNG" and blurred == [True]  # the photo went through the privacy blur first
    assert "0.40 -> 0.70 (+0.30)" in info["caption"]
    # the rerender_check tool attaches the sheets of the changed elements and names them
    monkeypatch.setattr(review_tools_visual, "rerender_check_tool", lambda ctx, ids: {
        "elements": [{"id": "building-1", "changed": True, "before": {"score": 0.4}, "after": {"score": 0.7}}]})
    monkeypatch.setattr(review_sheets, "sheets_for_models", lambda ctx, before, after, rows, **kw: (
        [b"\x89PNGsheet"], [{"id": rows[0]["id"], "sheet": "x.png"}]))
    ctx = SimpleNamespace(plan="base", proposal=SimpleNamespace(plan="after"))
    result = review_tools_visual._rerender_handler(ctx, None, {"element_ids": ["building-1"]})
    assert result.images == [b"\x89PNGsheet"] and json.loads(result.content)["sheets"][0]["sheet"] == "x.png"


# ================================================================================================ A2 probe
def _box_points(x0: float, y0: float, x1: float, y1: float, height: float, *, east_shift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(3)
    walls = []
    for t in np.linspace(0.0, 1.0, 160):
        for z in np.linspace(0.5, height, 12):
            walls.append([x0 + t * (x1 - x0), y0, z])
            walls.append([x0 + t * (x1 - x0), y1, z])
            walls.append([x0, y0 + t * (y1 - y0), z])
            walls.append([x1 - east_shift, y0 + t * (y1 - y0), z])
    roof = np.column_stack([rng.uniform(x0, x1, 3000), rng.uniform(y0, y1, 3000), np.full(3000, height)])
    return np.vstack([np.asarray(walls) + rng.normal(0.0, 0.01, (len(walls), 3)), roof])


def test_a2_face_offsets_name_the_facade_the_offset_and_the_share() -> None:
    from samcloud.assistant.probe_mismatch import face_offsets, finding_text

    ring = [[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]]
    rows = face_offsets(ring, _box_points(0.0, 0.0, 10.0, 8.0, 6.0, east_shift=0.28), kind="building")
    east = next(row for row in rows if row["face"] == "east facade")
    assert east["offset_m"] == pytest.approx(0.28, abs=0.03) and east["side"] == "outside"
    assert east["coverage"] >= 0.85 and rows[0]["face"] == "east facade"  # the worst face first
    west = next(row for row in rows if row["face"] == "west facade")
    assert abs(west["offset_m"]) < 0.05 and west["side"] == "on the points"
    text = finding_text("building-1", east)
    assert text.startswith("building-1 east facade 0.28 m outside the wall points") and "% of the face" in text


class _FakeDomain:
    kind = "outdoor"

    def __init__(self, ring: list[list[float]]) -> None:
        self.ring = ring

    def element_list(self, model: Any = None) -> list[dict[str, Any]]:
        return [{"id": "building-1", "type": "building"}]

    def outline(self, sel: dict[str, Any], model: Any = None) -> list[list[list[float]]]:
        return [self.ring] if sel.get("id") == "building-1" else []

    def z_range(self, sel: dict[str, Any], model: Any = None) -> None:
        return None


class _FakeCloud:
    def __init__(self, xyz: np.ndarray) -> None:
        self.xyz = xyz

    def select(self, region: Any) -> tuple[np.ndarray, np.ndarray]:
        x0, x1, y0, y1 = region.bounds
        mask = (self.xyz[:, 0] >= x0) & (self.xyz[:, 0] <= x1) & (self.xyz[:, 1] >= y0) & (self.xyz[:, 1] <= y1)
        return self.xyz[mask], np.full(int(mask.sum()), 6)


def test_a2_probe_tool_answers_for_an_element_and_a_failing_check() -> None:
    from samcloud.assistant.probe_mismatch import ProbeTool

    ring = [[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]]
    cloud = _FakeCloud(_box_points(0.0, 0.0, 10.0, 8.0, 6.0, east_shift=0.28))
    ctx = SimpleNamespace(domain=_FakeDomain(ring), proposal=SimpleNamespace(plan=None), project=None, level_id="site",
                          cloud_or_none=lambda: cloud)
    tool = ProbeTool([{"id": "outdoor.facade_straight", "element_ids": ["building-1"]}])
    payload = json.loads(tool.handler(ctx, ToolCall("p", "probe_mismatch", {"element_id": "building-1"})).content)
    probe = payload["probes"][0]
    assert probe["findings"][0].startswith("building-1 east facade 0.28 m outside")
    assert "move the east facade by -0.28 m" in probe["next"]
    by_check = json.loads(tool.handler(ctx, ToolCall("p", "probe_mismatch", {"check_id": "outdoor.facade_straight"}))
                          .content)
    assert by_check["source"] == "check outdoor.facade_straight" and by_check["probes"][0]["element"] == "building-1"
    assert tool.handler(ctx, ToolCall("p", "probe_mismatch", {})).error


# ================================================================================================ A3 views
def test_a3_spread_selection_takes_both_sides_of_a_one_sided_flight() -> None:
    from samcloud.assistant.view_spread import coverage, spread_order

    # 30 cameras on the east side (better scores: larger, more central) + 6 on the west side
    azimuths = [float(a) for a in np.linspace(-20.0, 20.0, 30)] + [float(a) for a in np.linspace(170.0, 190.0, 6)]
    distances = [40.0 + (i % 3) for i in range(30)] + [45.0] * 6
    scores = [1.0 - 0.001 * i for i in range(30)] + [0.5] * 6
    chosen = spread_order(azimuths, distances, scores)[:6]
    sides = {"east" if (azimuths[i] % 360.0 < 90 or azimuths[i] % 360.0 > 270) else "west" for i in chosen}
    assert sides == {"east", "west"} and chosen[0] == 0  # the best ranked view stays the first pick
    # the plain ranking (the 24 most similar views) would never reach the west side
    assert all(i < 30 for i in sorted(range(36), key=lambda i: -scores[i])[:24])
    numbers = coverage([azimuths[i] for i in chosen], [distances[i] for i in chosen], candidates=36,
                       candidate_azimuths=azimuths)
    assert numbers["sectors"] >= 2 and numbers["views"] == 6 and numbers["candidates"] == 36


def test_a3_photo_ranking_is_reordered_by_spread() -> None:
    from samcloud.assistant.photos import spread_views

    centre = np.zeros(3)

    def view(angle: float, distance: float = 40.0) -> Any:
        rad = math.radians(angle)
        return SimpleNamespace(center=np.array([distance * math.cos(rad), distance * math.sin(rad), 30.0]))

    ranked = [(1.0 - 0.01 * i, view(-15 + i), (0, 0, 1, 1)) for i in range(30)]
    ranked += [(0.4, view(180 + i), (0, 0, 1, 1)) for i in range(6)]
    spread = spread_views(ranked, centre)
    assert spread[0] is ranked[0] and any(item[0] == 0.4 for item in spread[:3])


# ================================================================================================ A4 scale
def test_a4_scale_check_reports_factor_basis_and_warns_above_three_percent() -> None:
    from samcloud.assistant.scale_check import evaluate, storey_spacings

    good = evaluate([{"basis": "door_height", "value": 2.05, "id": "D1"}, {"basis": "storey_height", "value": 2.9},
                     {"basis": "parapet", "value": 1.0, "id": "R1"}, {"basis": "door_height", "value": 3.4}])
    assert good["factor"] == 1.0 and not good["warn"] and good["excluded"] == {"door_height": 1}
    assert set(good["basis"]) == {"door_height", "storey_height", "parapet"} and good["uncertainty_pct"] > 0
    scaled = evaluate([{"basis": "door_height", "value": 2.30}, {"basis": "door_height", "value": 2.32},
                       {"basis": "storey_height", "value": 3.45}, {"basis": "step", "value": 0.205}])
    assert scaled["factor"] < 0.97 and scaled["warn"] and "WARNING" in scaled["text"]
    assert scaled["deviation_pct"] < -3.0
    assert storey_spacings([0.9, 0.95, 3.85, 3.9, 6.8, 12.5]) == [2.95, 2.925]  # 12.5: a missed row is dropped
    assert evaluate([])["factor"] is None


def test_a4_indoor_plan_scale_check_from_measured_doors_and_sills() -> None:
    from samcloud.assistant.scale_check import scale_check

    openings = [SimpleNamespace(id="O1", kind="door", head_m=2.25, sill_m=0.0, height_source="measured"),
                SimpleNamespace(id="O2", kind="door", head_m=2.0, sill_m=0.0, height_source="default"),  # not measured
                SimpleNamespace(id="O3", kind="window", head_m=2.1, sill_m=1.12, height_source="measured")]
    result = scale_check(SimpleNamespace(openings=openings, stairs=[{"id": "S1", "riser_m": 0.19}]), kind="indoor")
    assert result["basis"]["door_height"]["ids"] == ["O1"] and "parapet" in result["basis"] and "step" in result["basis"]
    assert result["factor"] < 1.0


# ================================================================================================ A5 order
def test_a5_buildings_and_hard_defects_first_small_items_last_and_lean_batches() -> None:
    from samcloud.assistant.review import make_batches
    from samcloud.assistant.review_priority import LeanPlanner, Priority, coverage_report

    rows = [{"id": "fence-1", "type": "fence", "length": 1.2, "position": [0, 0]},
            {"id": "fence-2", "type": "fence", "length": 12.0, "position": [1, 0]},
            {"id": "site-wall-3", "type": "site_wall", "length": 9.0, "position": [2, 0]},
            {"id": "curb-4", "type": "curb", "length": 15.0, "position": [3, 0]},
            {"id": "manhole-5", "type": "manhole", "position": [4, 0]},
            {"id": "building-1", "type": "building", "position": [5, 0]},
            {"id": "tree-6", "type": "tree", "position": [6, 0]}]
    failing = [{"id": "outdoor.terrain_in_building", "weight": 1.0, "score": 0.9, "element_ids": ["curb-4"]},
               {"id": "outdoor.fence_continuity", "weight": 2.0, "score": 0.2, "element_ids": ["site-wall-3"]}]
    priority = Priority.build(None, None, rows, "outdoor", failing, candidates=[{"id": "tree-6", "op": "x"}])
    batches = priority.order(rows, 2, make_batches, "outdoor")
    flat = [row["id"] for batch in batches for row in batch]
    assert set(flat[:2]) == {"building-1", "tree-6"} or set(flat[:3]) >= {"building-1", "tree-6"}
    assert flat.index("site-wall-3") < flat.index("fence-2")  # a large defect before the normal ones
    assert set(flat[-2:]) == {"fence-1", "manhole-5"}  # small items last
    assert priority.must_review("building-1") and not priority.must_review("fence-1")
    # buildings with invisible windows / extra edges are checked early (tier 0) even when the check is light
    early = Priority.build(None, None, rows, "outdoor", [{"id": "outdoor.facade_windows", "weight": 0.1, "score": 0.9,
                                                         "element_ids": ["fence-2"]}], candidates=[])
    assert early.tier_of("fence-2") == 0 and "facade_windows" in early.reasons["fence-2"]
    lean = LeanPlanner(factor=3, photos=1)
    lean.note_batch(600.0)
    lean.note_batch(600.0)
    assert lean.should_switch(remaining_batches=6, time_left_s=1800.0) and not lean.should_switch(2, 1800.0)
    rest = lean.lean_batches(rows, 2, priority, make_batches, "outdoor", time_left_s=1800.0)
    assert lean.lean and sum(len(batch) for batch in rest) == len(rows) and len(rest) <= 4
    report = coverage_report(rows, {"building-1", "tree-6", "curb-4", "fence-2"}, {"fence-2"}, priority, "time limit")
    assert report["reviewed"] == 3 and report["lean"] == 1 and report["skipped"] == 3
    assert report["skipped_reasons"] == {"time limit": 3} and report["must_review_skipped"] == []


# ================================================================================================ A6 rejections
LOG = """[AI review] batch 1/25: 0 changes, 59 rejected, 98 tool calls
[AI review] score guard: turn 3: site-wall-26 not accepted by its photos - hard limit: depth evidence got worse: deleted although depth 0.68 in 8 views confirmed it
[AI review] score guard: turn 3: site-wall-31 not accepted by its photos - hard limit: depth evidence got worse: deleted although depth 0.90 in 8 views confirmed it
[AI review] batch 2/25: 3 changes applied, 0 rejected, 33 tool calls
[AI review] batch 4/25: 0 changes, 35 rejected, 110 tool calls
[AI review] score guard: turn 18: took back the edits of the turn (7 operations) - outdoor.object_point_fit (Objects fit their points) fell
"""


def test_a6_rejections_are_grouped_by_reason_and_become_rules() -> None:
    from samcloud.assistant.rejections import analyze, markdown_table, prompt_rules, qa_feedback

    report = {"rejected_edits": 94, "tool_errors": 3,
              "photo_vetoed": [{"turn": 3, "label": "turn 3", "element": "site-wall-26", "ops": ["delete_site_wall"],
                                "check": "depth_evidence (got worse)", "why": "deleted although depth 0.68"}],
              "photo_not_checked": [{"element": "curb-1", "ops": ["delete_curb"]}] * 2}
    result = analyze(LOG, report)
    counts = {row["category"]: row["count"] for row in result["rows"]}
    assert counts == {"qa_check": 94, "depth_veto": 2, "score_guard": 1}
    diagnostics = {row["category"]: row["count"] for row in result["diagnostics"]}
    assert diagnostics == {"schema_error": 3, "not_checked": 2}
    assert [batch["rejected"] for batch in result["batches"]] == [59, 35] and result["batches"][0]["whole_turn"]
    assert "| QA gate (CAD / BIM rules) | 94 |" in markdown_table(result)
    rules = prompt_rules(result)
    assert rules[0]["id"] == "R-qa_check-any" and any(rule["id"] == "R-depth_veto-delete" for rule in rules)
    feedback = qa_feedback([{"check": "pavement_flush", "subject": "outdoor", "detail": {"value": 0.2, "threshold": 0.1}}])
    assert feedback[0]["before"] == 0.1 and feedback[0]["after"] == 0.2 and "flush" in feedback[0]["what_would_pass"]


def test_a6_group_salvage_keeps_the_good_edits_of_a_large_rejected_turn(tmp_path: Path) -> None:
    from samcloud.assistant import agent

    class Proposal:
        def __init__(self) -> None:
            self.ops: list[Any] = []
            self.notes: list[str] = []

        def apply(self, op: Any, cloud: Any = None, replay: bool = False) -> None:
            self.ops.append(op)

        def summary(self) -> list[dict[str, Any]]:
            return [{"id": op.target} for op in self.ops]

    class Domain:
        kind = "outdoor"
        runs = 0

        def new_proposal(self, base: Any) -> Proposal:
            return Proposal()

        def run_qa(self, proposal: Any, base: Any, work_dir: Path) -> Any:
            Domain.runs += 1
            bad = [op for op in proposal.ops if op.target == "fence-7"]
            return SimpleNamespace(ok=not bad, new_findings=[{"check": "flush", "subject": "fence-7"}] if bad else [])

    ops = [SimpleNamespace(op="delete_fence", target=f"fence-{i}") for i in range(40)]
    turn = Proposal()
    turn.ops = list(ops)
    ctx = SimpleNamespace(proposal=turn, cloud_or_none=lambda: None)
    result = agent.TurnResult()
    assert agent._salvage(result, ctx, Domain(), None, tmp_path)
    kept = {op.target for op in ctx.proposal.ops}
    assert len(kept) == 39 and "fence-7" not in kept and result.rejected_changes == 1
    assert result.rejected_findings[0]["subject"] == "fence-7" and Domain.runs <= agent.SALVAGE_MAX_QA_RUNS


def test_a6_check_edit_dry_run_passes_or_fails_with_reasons_and_applies_nothing(tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import agent
    from samcloud.assistant.attempts import Attempts
    from samcloud.assistant.check_edit import CheckEditTool
    from samcloud.assistant.domains.base import TIER_FULL
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.edits import Proposal
    from samcloud.assistant.qa import QaResult
    from samcloud.assistant.review_depth import DepthJudge
    from samcloud.assistant.tools import ToolContext
    from test_ai_review_k4_depth import table_source

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    ctx = ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain,
                      settings=_settings(), project=project, level_id=LEVEL_ID)
    qa_ok = {"value": True}
    monkeypatch.setattr(agent, "run_qa", lambda plan, baseline=None, work_dir=None: QaResult(
        qa_ok["value"], [] if qa_ok["value"] else [{"check": "furniture_overlap", "subject": "F001", "detail": None}],
        [], None))
    tool = CheckEditTool(Attempts(domain, _settings(), depth=DepthJudge(table_source(shift_x=0.3))))

    def check(dx: float, **extra: Any) -> dict[str, Any]:
        ops = [{"op": "move_furniture", "target": "F001", "params": {"dx_m": dx, "dy_m": 0.0}}]
        return json.loads(tool.handler(ctx, ToolCall("c", "check_edit", {"ops": ops, **extra})).content)

    good = check(0.3)
    assert good["verdict"] == "pass" and good["measured"]["qa"]["ok"]
    worse = check(-0.2)
    assert worse["verdict"] == "fail" and worse["reasons"][0]["check"] == "depth_veto"
    assert worse["reasons"][0]["what_would_pass"]
    qa_ok["value"] = False
    rejected = check(0.3)
    assert rejected["verdict"] == "fail" and rejected["reasons"][0]["check"] == "qa:furniture_overlap"
    assert check(0.3, qa=False, evidence="photo")["verdict"] == "risky"  # declared photo evidence without a measurement
    assert ctx.proposal.ops == [] and tool.calls == 4  # nothing was applied
    refused = json.loads(tool.handler(ctx, ToolCall("c", "check_edit", {"ops": [{"op": "move_furniture",
                                                                              "target": "NOPE"}]})).content)
    assert refused["verdict"] == "fail" and refused["reasons"][0]["check"] == "op_refused"


# ================================================================================================ A7 rules
def test_a7_general_rules_have_id_text_check_scope_and_reach_the_goal_block(tmp_path: Path) -> None:
    from samcloud.assistant.knowledge.rules import load_rules, rules_block, rules_for
    from samcloud.assistant.review_learning import ReviewLearning

    rules = load_rules()
    assert all(set(rule) == {"id", "text", "check", "scope"} for rule in rules)
    wanted = {"G-roof-slabs", "G-parapet-consistent", "G-facade-straight", "G-windows-in-plane",
              "G-vegetation-separate", "G-terrain-under-buildings", "G-rebuild-not-patch", "G-windows-visible",
              "G-no-extra-edges", "G-rectangle-stays", "G-road-markings"}
    assert wanted <= {rule["id"] for rule in rules_for("outdoor")}
    indoor = {rule["id"] for rule in rules_for("indoor")}
    assert "G-roof-slabs" not in indoor and "G-facade-straight" in indoor and "G-check-edit" in indoor
    block = rules_block("outdoor", extra=[{"id": "R-x", "text": "Avoid X because Y.", "check": "qa_check",
                                           "scope": "both"}])
    assert "[G-roof-slabs]" in block and "(outdoor.proxy_on_roof)" in block and "[R-x] Avoid X because Y." in block
    learning = ReviewLearning(tmp_path, "site", "outdoor", _settings(), lambda _text: None)
    goal = learning._k8_goal(SimpleNamespace(elements={}), "GOAL")
    assert goal.startswith("GOAL") and "[G-terrain-under-buildings]" in goal and "G-roof-slabs" in learning.rules_used


def test_k8_tools_are_offered_to_every_provider_with_the_same_schema(tmp_path: Path) -> None:
    from samcloud.assistant.agent import turn_tools
    from samcloud.assistant.domains.base import TIER_FULL
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.review_learning import ReviewLearning

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    schemas = {}
    for provider, window in (("ollama", 24576), ("claude_code", 1000000), ("openai", 128000), ("anthropic", 200000)):
        learning = ReviewLearning(project, LEVEL_ID, "indoor", _settings(provider=provider), lambda _text: None)
        learning.window = window
        lean = window < 49152
        specs, extra = turn_tools(domain, TIER_FULL, images_allowed=False, review=True, window=window,
                                  extra_tools=learning.extra_tools(lean=lean))
        names = [spec.name for spec in specs]
        assert "probe_mismatch" in names and "check_edit" in names and {"probe_mismatch", "check_edit"} <= set(extra)
        schemas[provider] = {spec.name: set(spec.parameters.get("properties") or {}) for spec in specs
                             if spec.name in ("probe_mismatch", "check_edit")}
    assert len({json.dumps({k: sorted(v) for k, v in item.items()}, sort_keys=True) for item in schemas.values()}) == 1


def test_k8_review_with_a_fake_provider_uses_probe_and_check_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import review, review_learning
    from test_assistant_agent import FakeProvider, call, say
    from test_assistant_review_learning import FakeQuality

    project = make_project(tmp_path, with_cloud=True)
    done = say("Done.\nREVIEW " + json.dumps({"elements": [], "suggestions": []}))
    provider = FakeProvider([
        call("probe_mismatch", element_id="W005"),
        call("check_edit", ops=[{"op": "set_wall_thickness", "target": "W005", "params": {"thickness_m": 0.15}}],
             qa=False),
        done, done, done, done, done, done])
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review_learning, "_quality", lambda: FakeQuality([60.0, 60.0, 60.0]))
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(review_batch_size=6),
                               creds={"openai_api_key": "sk-test-DUMMY-0000"}, logger=lambda _message: None)
    assert all({"probe_mismatch", "check_edit"} <= set(seen) for seen in provider.tools_seen[:2])
    tool_texts = [message.content for request in provider.requests for message in request if message.role == "tool"]
    probe = next(json.loads(text) for text in tool_texts if '"probes"' in text)
    assert probe["probes"][0]["element"] == "W005" and probe["probes"][0].get("faces")
    assert any('"verdict"' in text for text in tool_texts)
    assert report.k8_tools["probe_mismatch"]["calls"] == 1 and report.k8_tools["check_edit"]["calls"] == 1
    assert report.coverage["total"] == report.elements_total and report.coverage["skipped"] == 0
    assert report.rules_used and "G-check-edit" in report.rules_used and report.scale_check.get("text")


# ================================================================================================ A8 auto stage
AUTO_CODE = '''
def run(data, params):
    return {"result": {"elements": len(data.get("elements") or [])},
            "edits": [{"op": "set_wall_thickness", "target": "W005", "params": {"thickness_m": 0.15},
                       "reason": "auto tool: both faces measured 0.15 m"}]}
'''


def _auto_entry(library: Any, *, projects: int = 3, code: str = AUTO_CODE) -> Any:
    from samcloud.assistant.learned_tools import SCHEMA_VERSION

    definition = {"schema": SCHEMA_VERSION, "kind": "script", "name": "wall_thickness_from_faces", "domain": "indoor",
                  "purpose": "thickness from both faces", "code": code, "params_schema": {}, "store_id": "s1"}
    entry = None
    for number in range(projects):
        run = {"project": f"p{number}", "domain": "indoor", "calls": 1, "accepted": 4, "rejected": 0,
               "crashed": False, "score_delta": 0.5, "proven": True, "failed": False, "checks": ["indoor.wall_face_fit"],
               "types": ["wall"]}
        entry, _change = library.record_script(definition, run, origin={"model": "m", "project": f"p{number}"},
                                               store_new=True)
    return entry


def test_a8_promotion_to_auto_and_demotion(tmp_path: Path) -> None:
    from samcloud.assistant.learned_tools import Library, auto_rule, trigger_matches

    library = Library(tmp_path / "lib").configure_auto(_settings())
    entry = _auto_entry(library, projects=2)
    assert entry.status == "trusted"  # 2 projects: trusted, not yet auto
    entry = _auto_entry(library, projects=3)
    assert entry.status == "auto" and entry.manifest["stats"]["acceptance"] == 1.0
    assert entry.manifest["trigger"]["checks"] == ["indoor.wall_face_fit"]
    assert trigger_matches(entry.manifest["trigger"], [{"id": "indoor.wall_face_fit", "score": 0.4}], [])[0]
    assert not trigger_matches(entry.manifest["trigger"], [], ["wall"])[0]
    # a hard-veto violation of an auto run demotes it to trusted
    assert library.record_auto_run(entry.id, {"project": "p9", "accepted": 0, "rejected": 2, "hard_veto": True}) == "demoted"
    manifest = json.loads((library.scripts_dir / entry.id / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "trusted" and "hard veto" in manifest["demoted_reason"]
    # a low acceptance never promotes
    low = {"status": "trusted", "runs": [{"project": f"p{i}", "proven": True, "accepted": 1, "rejected": 3}
                                         for i in range(4)]}
    assert auto_rule(low)[0] == ""


def _stage_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: list[float]) -> tuple[Path, Any, Any]:
    from samcloud.assistant import auto_stage
    from samcloud.assistant.learned_tools import Library
    from samcloud.assistant.quality.model import Check, Scorecard

    project = make_project(tmp_path, with_cloud=True)
    library_root = tmp_path / "lib"
    library = Library(library_root).configure_auto(_settings())
    entry = _auto_entry(library)
    calls = {"n": 0}

    def scorecard(project_dir: Any, scope: str, kind: str, model: Any) -> Scorecard:
        score = scores[min(calls["n"], len(scores) - 1)]
        calls["n"] += 1
        check = Check(id="indoor.wall_face_fit", title_de="", title_en="", weight=2.0, score=score / 100.0,
                      passed=False, details="", element_ids=["W005"])
        return Scorecard(kind="indoor", scope=scope, score=score, checks=[check], seconds=0.0)

    monkeypatch.setattr("samcloud.assistant.auto_apply.scorecard", scorecard)
    monkeypatch.setattr(auto_stage, "_qa", lambda domain, proposal, base, project_dir, scope: SimpleNamespace(
        ok=True, new_findings=[]))
    return project, entry, library_root


def test_a8_auto_tool_fires_without_a_provider_and_is_undoable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.history import History
    from samcloud.assistant.learned_tools import Library
    from samcloud.dxf import ai_review

    project, entry, library_root = _stage_setup(tmp_path, monkeypatch, [50.0, 60.0])
    settings = _settings(provider="openai", review_learned_dir=str(library_root), review_visual_flow=False,
                         review_depth=False)
    monkeypatch.setattr(ai_review, "resolve_settings", lambda **kwargs: settings)
    report = ai_review.run_review_step(project, LEVEL_ID, "indoor", ai_review=False, reexport=False)
    assert report["status"] == "skipped"  # no AI review (--ai-review 0) ...
    auto = report["auto_stage"]  # ... but the auto stage ran
    assert auto["fired"] == 1 and auto["applied_edits"] >= 1 and report["auto_applied_edits"] >= 1
    assert auto["runs"][0]["status"] == "applied" and auto["runs"][0]["score_after"] == 60.0
    records = json.loads((project / "products" / "assistant" / LEVEL_ID / "edits.json").read_text(encoding="utf-8"))
    record = [item for item in records["edits"] if item.get("source") == "auto_tool"]
    assert len(record) == 1 and record[0]["model"] == entry.id
    manifest = Library(library_root).script_entries()[0].manifest
    assert manifest["runs"][-1]["auto"] and manifest["runs"][-1]["accepted"] >= 1
    # a second run does not apply it twice; the edit is undoable like every edit
    again = ai_review.run_review_step(project, LEVEL_ID, "indoor", ai_review=False, reexport=False)
    assert again["auto_stage"]["applied_edits"] == 0 and "already applied" in again["auto_stage"]["runs"][0]["reason"]
    domain_backend = None
    History.load(project, LEVEL_ID, domain_backend).undo(record[0]["id"])
    undone = json.loads((project / "products" / "assistant" / LEVEL_ID / "edits.json").read_text(encoding="utf-8"))
    assert [item["status"] for item in undone["edits"] if item["id"] == record[0]["id"]] == ["undone"]


def test_a8_auto_tool_that_lowers_the_score_is_taken_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.auto_stage import run_auto_stage
    from samcloud.assistant.learned_tools import Library

    project, entry, library_root = _stage_setup(tmp_path, monkeypatch, [60.0, 40.0])
    settings = _settings(review_learned_dir=str(library_root), review_visual_flow=False, review_depth=False)
    report = run_auto_stage(project, LEVEL_ID, "indoor", settings)
    row = report["runs"][0]
    assert row["status"] == "taken_back" and "quality score" in row["reason"] and report["applied_edits"] == 0
    assert not (project / "products" / "assistant" / LEVEL_ID / "edits.json").is_file()  # nothing stored
    manifest = Library(library_root).script_entries()[0].manifest
    assert manifest["runs"][-1]["taken_back"] and manifest["runs"][-1]["rejected"] >= 1
    assert run_auto_stage(project, LEVEL_ID, "indoor", _settings(review_auto_tools=False))["status"] == "off"


# ================================================================================================ A8 repository folder
def test_a8_a_measured_better_entry_lands_in_the_repo_folder_and_a_worse_one_not(tmp_path: Path) -> None:
    from samcloud.assistant.learned_tools import Library

    library = Library(tmp_path / "lib").configure_auto(_settings())
    entry = _auto_entry(library)  # trusted -> auto, every run proven with a score gain
    folder = tmp_path / "learned" / "indoor" / "ops" / entry.id
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert (folder / "script.py").read_text(encoding="utf-8") == AUTO_CODE
    assert meta["state"] == "auto" and meta["scope"] == "indoor" and meta["hash"] == entry.manifest["hash"]
    assert set(meta["stats"]["projects"]) == {"p0", "p1", "p2"} and meta["origin"]["model"] == "m"
    assert meta["trigger"]["checks"] == ["indoor.wall_face_fit"] and meta["created"] and meta["updated"]
    # the same script with a run that lowered the score: never admitted (only the local candidate store)
    worse = Library(tmp_path / "lib2").configure_auto(_settings(review_learned_repo_dir=str(tmp_path / "learned2")))
    bad_code = AUTO_CODE.replace("0.15", "0.16")
    for number in range(3):
        worse.record_script({"schema": 1, "kind": "script", "name": "worse", "domain": "indoor", "purpose": "",
                             "code": bad_code, "params_schema": {}, "store_id": "s2"},
                            {"project": f"p{number}", "accepted": 4, "rejected": 0, "proven": True,
                             "score_delta": -0.2 if number == 0 else 0.3},
                            origin={"model": "m"}, store_new=True)
    assert worse.script_entries()[0].status in ("trusted", "auto")
    assert not (tmp_path / "learned2").exists()
    # an admitted entry whose later run makes a value worse is retired in its meta.json
    library.record_script(json.loads((folder / "entry.json").read_text(encoding="utf-8")) | {"code": AUTO_CODE},
                          {"project": "p7", "accepted": 1, "rejected": 0, "proven": False, "score_delta": -0.4},
                          origin={"model": "m"}, store_new=False)
    assert json.loads((folder / "meta.json").read_text(encoding="utf-8"))["state"] == "retired"


def test_a8_repo_entries_load_by_scope_and_an_error_retires_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant import auto_stage
    from samcloud.assistant.learned_repo import load_entries, repo_entries
    from samcloud.assistant.learned_tools import Library

    library = Library(tmp_path / "lib").configure_auto(_settings())
    entry = _auto_entry(library)
    root = tmp_path / "learned"
    assert [item.id for item in repo_entries("indoor", root=root)] == [entry.id]
    assert repo_entries("outdoor", root=root) == []  # only the scope of the run
    # a fresh installation (empty local store) loads the repository entry
    empty = Library(tmp_path / "fresh").configure_auto(_settings())
    loaded = load_entries("indoor", empty, root=root)
    assert [item.id for item in loaded] == [entry.id] and loaded[0].status == "auto"
    assert load_entries("outdoor", empty, root=root) == []
    # the entry throws in a project: retired (meta state), never applied again
    project = make_project(tmp_path, with_cloud=True)
    monkeypatch.setattr(auto_stage, "_qa", lambda *args: SimpleNamespace(ok=True, new_findings=[]))
    from samcloud.assistant.quality.model import Check, Scorecard

    failing = Scorecard(kind="indoor", scope=LEVEL_ID, score=50.0, seconds=0.0, checks=[
        Check(id="indoor.wall_face_fit", title_de="", title_en="", weight=2.0, score=0.5, passed=False, details="",
              element_ids=["W005"])])
    settings = _settings(review_learned_dir=str(tmp_path / "fresh"), review_visual_flow=False, review_depth=False)
    report = auto_stage.run_auto_stage(project, LEVEL_ID, "indoor", settings,
                                       runner=lambda code, data, params: {"ok": False, "error": "boom"},
                                       scorer=lambda model: failing)
    assert report["runs"][0]["status"] == "failed"
    meta = json.loads((root / "indoor" / "ops" / entry.id / "meta.json").read_text(encoding="utf-8"))
    assert meta["state"] == "retired" and "error" in meta["reason"]
    again = auto_stage.run_auto_stage(project, LEVEL_ID, "indoor", settings, scorer=lambda model: failing)
    assert again["tools"] == 0  # a retired entry is not applied automatically


def test_probe_mismatch_explains_a_numbered_qa_rule_and_a_check_without_elements() -> None:
    from samcloud.assistant.probe_mismatch import ProbeTool

    ctx = SimpleNamespace(domain=None, proposal=SimpleNamespace(plan=None), project=None, level_id="site",
                          cloud_or_none=lambda: None)
    failing = [{"id": "outdoor.facade_straight", "element_ids": ["building-1"]},
               {"id": "outdoor.labels", "element_ids": [], "details": "6 unlabelled objects"}]
    tool = ProbeTool(failing)
    numbered = tool.handler(ctx, ToolCall("p", "probe_mismatch", {"check_id": "10_terrain_no_pavement_overlap_no_degenerate"}))
    payload = json.loads(numbered.content)
    assert numbered.error and payload["available_checks"] == ["outdoor.facade_straight"]
    assert "Numbered CAD QA rules are not quality check ids" in payload["hint"]
    without_elements = tool.handler(ctx, ToolCall("p", "probe_mismatch", {"check_id": "outdoor.labels"}))
    answer = json.loads(without_elements.content)
    assert not without_elements.error and answer["probes"] == [] and answer["details"] == "6 unlabelled objects"
    assert "element_id" in answer["next"]


def test_check_edit_rejects_a_malformed_variant_before_measuring_anything() -> None:
    from samcloud.assistant.check_edit import CheckEditTool

    tool = CheckEditTool(SimpleNamespace())
    ctx = SimpleNamespace()
    for ops in ("not json", [{"params": {}}], [{"op": "move_furniture", "params": "1 + 1"}],
                [{"op": "move_furniture", "target": "F001", "params": {"target": "F002"}}], list(range(30))):
        reply = tool.check(ctx, {"ops": ops})
        assert "error" in reply and "hint" in reply, ops
    assert tool.calls == 5
