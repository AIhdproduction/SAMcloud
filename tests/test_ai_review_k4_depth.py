# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic AI review: depth maps as evidence (photos AND depth, local and cloud alike).

Synthetic depth maps rendered from a known "true" scene (tests/k4_depth_synthetic.py), synthetic projects, fake
providers / scorecards / realism / photo measurements: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest

from assistant_synthetic import CHAIR_BACK_M, CHAIR_BOX, FLOOR_Z, LEVEL_ID, TABLE_BOX, TABLE_TOP_M, make_project
from k4_depth_synthetic import box_scene, look_at, ring, ring_views, scene_source
from samcloud.assistant import photo_evidence, review, review_depth, review_learning, review_tools_photo
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditOp, find_element
from samcloud.assistant.knowledge import paths
from samcloud.assistant.photo_phase import PhotoPhase
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from samcloud.assistant.review_depth import DepthJudge, box_triangles, element_triangles, prior_status, unavailable
from samcloud.assistant.score_guard import ScoreGuard
from test_assistant_agent import FakeProvider, say


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "0")
    review_depth.clear()
    yield tmp_path
    review_depth.clear()


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    values: dict[str, Any] = {"enabled": True, "auto_review": True, "provider": "openai", "model": "fake-model",
                              "cost_limit_request_usd": 0.0, "cost_limit_project_day_usd": 0.0, "review_batch_size": 6,
                              **overrides}
    return ai_settings.AssistantSettings(**values)


TABLE_Z = (FLOOR_Z, FLOOR_Z + TABLE_TOP_M)
CHAIR_Z = (FLOOR_Z, FLOOR_Z + CHAIR_BACK_M)


def table_source(shift_x: float = 0.0) -> review_depth.DepthSource:
    """Depth maps of the room floor with the TRUE table (the plan table F001 moved by ``shift_x``)."""
    x0, x1, y0, y1 = TABLE_BOX
    scene = box_scene([(x0 + shift_x, x1 + shift_x, y0, y1, *TABLE_Z)], (0.0, 4.0, 0.0, 3.0), FLOOR_Z)
    return scene_source(scene, ring_views(((x0 + x1) / 2 + shift_x, (y0 + y1) / 2, 0.5)))


def chair_source() -> review_depth.DepthSource:
    x0, x1, y0, y1 = CHAIR_BOX
    scene = box_scene([(x0, x1, y0, y1, *CHAIR_Z)], (4.1, 7.9, 0.2, 4.8), FLOOR_Z)
    return scene_source(scene, ring_views(((x0 + x1) / 2, (y0 + y1) / 2, 0.55), radius=2.0))


def _rect(x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _evidence(kind: str, box: tuple[float, float, float, float], top: float, views: int = 4) -> dict[str, Any]:
    x0, x1, y0, y1 = box
    evidence = {"ok": True, "kind": kind, "views": [f"view_{index}.jpg" for index in range(views)],
                "footprint_m": _rect(x0, x1, y0, y1), "z_m": [0.0, top], "center_m": [(x0 + x1) / 2, (y0 + y1) / 2],
                "size_m": [x1 - x0, y1 - y0], "points_m": [], "evidence": "photo", "cloud": {"thin": True}}
    evidence["id"] = photo_evidence.register(evidence)
    return evidence


# ----------------------------------------------------------------------------------------------- measurement

def test_depth_measurement_gives_the_median_distance_and_the_share_within_tolerance() -> None:
    """A model surface on the true wall measures ~0 m and a high share; the same surface 0.25 m in front of the wall
    measures +0.25 m (the real surface is behind) and no pixel within tolerance."""
    wall = box_triangles(ring(0.0, 4.0, 3.0, 3.2), 0.0, 2.5)
    views = [look_at((x, 0.4, 1.5), (2.0, 3.0, 1.2), f"view_{index}") for index, x in enumerate((0.8, 1.8, 2.6, 3.4))]
    source = scene_source(wall, views)
    plane = np.asarray([[[0.5, 3.0, 0.2], [3.5, 3.0, 0.2], [3.5, 3.0, 2.2]], [[0.5, 3.0, 0.2], [3.5, 3.0, 2.2],
                                                                           [0.5, 3.0, 2.2]]])
    on_wall = source.measure_triangles(plane)
    assert on_wall["ok"] and on_wall["views_used"] >= 2
    assert abs(on_wall["offset_m"]) < 0.01 and on_wall["score"] > 0.95
    in_front = source.measure_triangles(plane - np.asarray([0.0, 0.25, 0.0]))
    assert in_front["ok"] and in_front["offset_m"] == pytest.approx(0.25, abs=0.02)
    assert in_front["score"] < 0.05 and in_front["median_abs_m"] == pytest.approx(0.25, abs=0.02)
    # an opening is a hole: the camera must see past the wall plane
    hole = source.measure_triangles(plane - np.asarray([0.0, 0.25, 0.0]), expect="hole")
    assert hole["score"] > 0.9


def test_photo_candidate_box_is_corrected_in_position_by_the_depth_maps(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    plan = domain.load_base()
    x0, x1, y0, y1 = CHAIR_BOX
    offset = (x0 - 0.2, x1 - 0.2, y0, y1)  # the photo hull is 0.2 m off in x

    def apply_trial(model: Any, op: dict[str, Any]) -> tuple[Any, list[str]]:
        proposal = domain.new_proposal(model)
        changes = proposal.apply(op)
        return proposal.plan, [change.element_id for change in changes if change.change == "added"]

    first = _evidence("chair", offset, CHAIR_BACK_M)
    phase = PhotoPhase(plan, measure=lambda arguments: first, apply_trial=apply_trial, settings=_settings(),
                       depth=DepthJudge(chair_source()))
    proposed = phase.build([{"id": "instance-78", "label": "chair",
                             "bbox": {"x": [x0, x1], "y": [y0, y1], "z": [0.0, CHAIR_BACK_M]}}])

    candidate = proposed[0]
    assert candidate.depth_refined["shift_m"] == pytest.approx([0.2, 0.0], abs=0.051)
    assert candidate.evidence_id != first["id"] and candidate.op["params"]["evidence_id"] == candidate.evidence_id
    refined = photo_evidence.lookup(candidate.evidence_id)
    assert refined["refined_from"] == first["id"]
    assert min(p[0] for p in refined["footprint_m"]) == pytest.approx(x0, abs=0.051)
    assert candidate.depth["verdict"] == "better" and candidate.depth["views"] >= 2
    assert phase.system_calls["depth_check"] >= 2
    line = candidate.line()
    assert "depth - -> " in line and "views), box refined +0.20/+0.00 m" in line and "4 photo views" in line
    assert phase.report()["depth"]["available"] is True


# --------------------------------------------------------------------------------------------- score guard

def _check(check_id: str, score: float, ids: list[str] | None = None) -> Check:
    return Check(id=check_id, title_de=check_id, title_en=check_id.split(".")[1], weight=1.0, score=score,
                 passed=score >= 0.999, details=f"{check_id} details", element_ids=list(ids or []))


def _card(checks: list[Check]) -> Scorecard:
    return Scorecard(kind="indoor", scope=LEVEL_ID, score=weighted_score(checks), checks=checks, seconds=0.0)


class Realism:
    def __init__(self, fn: Callable[[Any], dict[str, float]]) -> None:
        self.fn = fn

    def scores(self, model: Any) -> dict[str, float]:
        return dict(self.fn(model))


def _x0(plan: Any, element_id: str = "F001") -> float:
    return round(min(point[0] for point in find_element(plan, element_id)[1].footprint), 3)


def _moved(plan: Any) -> bool:
    return abs(_x0(plan) - TABLE_BOX[0]) > 1e-6


def _guard(project: Path, realism: Callable[[Any], dict[str, float]], judge: DepthJudge) -> tuple[ScoreGuard, Any]:
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()

    def card(plan: Any) -> Scorecard:  # the thin cloud's point check disagrees with every move of the table
        return _card([_check("indoor.furniture_fit", 0.6 if _moved(plan) else 0.8, ["F001"] if _moved(plan) else []),
                      _check("indoor.extent", 1.0)])

    guard = ScoreGuard(project=project, scope=LEVEL_ID, kind="indoor", domain=domain, score=card, log=lambda _m: None)
    guard.thin_judge = lambda element_id, model, cloud: True
    guard.start(card(base), base)
    guard.attach_realism(Realism(realism), base, 0.03)
    guard.attach_depth(judge)
    return guard, domain


def _photo_turn(guard: ScoreGuard, domain: Any, evidence: dict[str, Any]) -> None:
    from samcloud.assistant import edit_evidence
    from samcloud.assistant.history import History

    proposal = domain.new_proposal(domain.load_base())
    proposal.apply(EditOp("fit_furniture_from_photos", "F001", {"evidence_id": evidence["id"]}))
    edit_evidence.stamp(proposal.ops, "photo")
    History.load(domain.project, LEVEL_ID, domain.history_backend()).accept_with_report(
        proposal, prompt="turn", provider="fake", model="m", source="ai_review")
    guard.next_label = "photo candidate P1"
    guard.after_turn(SimpleNamespace(proposal=proposal, summary=proposal.summary(), cloud=None), True)


def _report() -> SimpleNamespace:
    return SimpleNamespace(check_loop_rollbacks=0, check_loop=[], photo_accepted=[], photo_vetoed=[],
                           photo_not_checked=[], photo_review=[], notes=[], edit_ids=[], applied_edits=0, elements=[],
                           status="ok", reason="", depth_evidence={}, dxf_ifc_consistency={})


def test_edit_with_better_depth_and_photo_evidence_in_a_thin_cloud_stays_against_the_point_check(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    guard, domain = _guard(project, lambda plan: {"F001": 0.6}, DepthJudge(table_source(shift_x=0.3)))
    shifted = (TABLE_BOX[0] + 0.3, TABLE_BOX[1] + 0.3, TABLE_BOX[2], TABLE_BOX[3])
    _photo_turn(guard, domain, _evidence("table", shifted, TABLE_TOP_M, views=5))

    assert _moved(domain.load_base())  # photo realism unchanged, the depth maps confirm: the point check cannot undo it
    guard.finalize()
    assert _moved(domain.load_base())
    report = _report()
    guard.apply_to_report(report)
    row = report.photo_accepted[0]
    assert row["element"] == "F001" and row["depth"]["verdict"] == "better" and row["depth"]["views"] >= 2
    assert row["depth"]["after"] > row["depth"]["before"]
    assert "depth" in row["why"] and "cloud thin there" in row["why"]
    assert report.photo_review == report.photo_accepted
    assert report.depth_evidence["available"] and report.depth_evidence["edits_supported"] == 1


def test_edit_with_worse_depth_evidence_is_taken_back(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    # the photos claim the table moved (realism 0.52 -> 0.78) but the depth maps show it where it was
    guard, domain = _guard(project, lambda plan: {"F001": 0.78 if _moved(plan) else 0.52}, DepthJudge(table_source()))
    shifted = (TABLE_BOX[0] + 0.3, TABLE_BOX[1] + 0.3, TABLE_BOX[2], TABLE_BOX[3])
    _photo_turn(guard, domain, _evidence("table", shifted, TABLE_TOP_M, views=5))

    assert not _moved(domain.load_base())
    report = _report()
    guard.apply_to_report(report)
    assert not report.photo_accepted
    row = report.photo_vetoed[0]
    assert row["element"] == "F001" and row["check"] == "depth_evidence (got worse)" and row["taken_back"]
    assert row["depth"]["verdict"] == "worse"
    assert report.depth_evidence["edits_contradicted"] == 1


def test_missing_or_unaligned_depth_maps_fall_back_to_k3_with_the_reason(tmp_path: Path) -> None:
    dense = tmp_path / "dense"
    assert "no depth_prior.json" in prior_status(dense)["reason"]
    (dense / "depth_prior").mkdir(parents=True)
    (dense / "depth_prior.json").write_text(json.dumps({"incomplete": True}), encoding="utf-8")
    assert "incomplete" in prior_status(dense)["reason"]
    (dense / "depth_prior.json").write_text(json.dumps({"aligned_views": 40, "global_fit_views": 2,
                                                        "median_fit_error": 0.2}), encoding="utf-8")
    assert prior_status(dense)["reason"].startswith("depth prior fit error 0.2 above 0.06")
    (dense / "depth_prior.json").write_text(json.dumps({"aligned_views": 40, "median_fit_error": 0.03}),
                                            encoding="utf-8")
    good = prior_status(dense)
    assert good["available"] and good["source"] == "depth_prior" and good["fit_error"] == 0.03

    project = make_project(tmp_path / "p", with_cloud=True)
    status = unavailable("no depth_prior.json (depth priors were not computed)")
    review_depth.register_source(project, LEVEL_ID, None, status)
    judge = review_depth.judge_for(project, LEVEL_ID, "indoor", _settings())
    assert not judge.available and review_depth.status_text(judge.status) == (
        "depth: unavailable (no depth_prior.json (depth priors were not computed))")
    guard, domain = _guard(project, lambda plan: {"F001": 0.78 if _moved(plan) else 0.52}, judge)
    shifted = (TABLE_BOX[0] + 0.3, TABLE_BOX[1] + 0.3, TABLE_BOX[2], TABLE_BOX[3])
    _photo_turn(guard, domain, _evidence("table", shifted, TABLE_TOP_M, views=5))
    assert _moved(domain.load_base())  # accepted by the better photo realism
    report = _report()
    guard.apply_to_report(report)
    assert [row["element"] for row in report.photo_accepted] == ["F001"] and "depth" not in report.photo_accepted[0]
    assert report.depth_evidence == {"available": False, "views_used": 0, "measurements": 0,
                                     "reason": "no depth_prior.json (depth priors were not computed)",
                                     "edits_supported": 0, "edits_contradicted": 0}
    off = review_depth.judge_for(project, LEVEL_ID, "indoor", _settings(review_depth=False))
    assert off.status["reason"] == "off (setting review_depth)"


# ------------------------------------------------------------------------------------- providers, outdoor

MISSING_CHAIR = {"id": "instance-78", "instance": 78, "label": "chair", "points": 2376,
                 "bbox": {"x": [CHAIR_BOX[0], CHAIR_BOX[1]], "y": [CHAIR_BOX[2], CHAIR_BOX[3]], "z": [0.0, 0.92]}}


def _run_with(provider_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    project = make_project(tmp_path / provider_name, with_cloud=True)
    review_depth.register_source(project, LEVEL_ID, chair_source())
    photo_evidence.clear()
    x0, x1, y0, y1 = CHAIR_BOX

    def fake_evidence(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        if arguments.get("kind") == "chair":
            return _evidence("chair", (x0 - 0.2, x1 - 0.2, y0, y1), CHAIR_BACK_M)
        return {"ok": False, "kind": arguments.get("kind"), "views": 0, "reason": "no consensus"}

    def step(messages: list[Any]) -> Any:
        text = str(messages[-1].content or "") if messages else ""
        if "PHOTO CANDIDATES" in text:
            return say("P1 yes\nREVIEW " + json.dumps({"elements": [], "suggestions": []}))
        return say("done")

    provider = FakeProvider([step] * 40)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review, "_free_vram_gb", lambda: None)
    monkeypatch.setattr(review_learning, "_quality", lambda: None)
    monkeypatch.setattr(review_tools_photo, "photo_evidence_for", fake_evidence)
    monkeypatch.setattr(review, "_missing_furniture", lambda learning: [dict(MISSING_CHAIR)])
    creds = {"ollama_url": "http://127.0.0.1:9"} if provider_name == "ollama" else {"claude_oauth_token": "x"}
    return review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(provider=provider_name),
                             creds=creds, logger=lambda _m: None)


def test_the_same_photo_phase_with_an_ollama_and_a_claude_code_profile_gives_the_same_candidates(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def digest(report: Any) -> dict[str, Any]:
        rows = report.photo_phase["rows"]
        return {"provider_profile": report.provider_profile.get("provider"),
                "candidates": [(row["cid"], row["kind"], row["element"], row["op"]["op"], row["status"], row["answer"],
                                row["depth"].get("verdict"), tuple(row["depth_refined"].get("shift_m") or ()))
                               for row in rows],
                "review": [(row["element"], row["result"]) for row in report.photo_review],
                "depth": report.photo_phase["depth"]["available"]}

    local = digest(_run_with("ollama", tmp_path, monkeypatch))
    cloud = digest(_run_with("claude_code", tmp_path, monkeypatch))
    assert local["candidates"] and local["candidates"][0][4] == "applied"
    assert local["candidates"][0][6] == "better" and local["candidates"][0][7]  # refined on the depth maps
    assert local["depth"] is True
    assert {key: value for key, value in local.items() if key != "provider_profile"} == {
        key: value for key, value in cloud.items() if key != "provider_profile"}


def test_depth_evidence_of_an_outdoor_facade() -> None:
    """A drone-style site: the facade of a building measured against COLMAP-style depth maps."""
    vertices = np.asarray([[0, 0, 0], [10, 0, 0], [10, 6, 0], [0, 6, 0], [0, 0, 8], [10, 0, 8], [10, 6, 8], [0, 6, 8]],
                          float)
    triangles = [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 6],
                 [4, 6, 7]]

    def scene(dy: float) -> Any:
        moved = vertices + np.asarray([0.0, dy, 0.0])
        building = SimpleNamespace(id="B1", kind="building", params=SimpleNamespace(
            vertices=moved, triangles=triangles, face_roles=[1] * 8 + [2, 2]))
        return SimpleNamespace(elements={"B1": building})

    true_faces, _expect = element_triangles(scene(0.0), "B1")
    views = [review_depth.DepthView(**vars(view)) for view in ring_views((5.0, 3.0, 4.0), radius=14.0, height=12.0)]
    source = scene_source(true_faces, views, kind="outdoor", source="colmap_stereo")
    judge = DepthJudge(source)
    right = judge.measure(scene(0.0), "B1")
    assert right["ok"] and right["score"] > 0.8 and right["views_used"] >= 2
    verdict = judge.compare(scene(0.0), scene(0.6), "B1")  # the facades 0.6 m off
    assert verdict["verdict"] == "worse" and verdict["views"] >= 2
    assert judge.compare(scene(0.6), scene(0.0), "B1")["verdict"] == "better"
    summary = judge.summary()
    assert summary["available"] and summary["source"] == "colmap_stereo"
