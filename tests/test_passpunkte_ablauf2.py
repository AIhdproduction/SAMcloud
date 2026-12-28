# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Recovery, review and progress for a flight without usable GPS."""

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app import application, gcp_review, processing
from samcloud.app.pages import home
from samcloud.app.state import state
from samcloud.colmap import matching
from samcloud.control_points import adjustment, target_proposal
from samcloud.control_points.repository import load_detections
from samcloud.engine import pipeline
from samcloud.engine.eta import ProgressEstimator, RateStore, stage_units
from test_photos_without_gps import TARGETS, _adjust, _clicks, _control_points_route, _mark, _project
from test_target_proposal import _continues, _payload, proposed  # noqa: F401 - fixture


@pytest.mark.parametrize("codes", [(0,), (1, 0), (1, 17)])
def test_only_the_verifier_retries_once(monkeypatch, capsys, codes):
    match = Mock(return_value=5)
    run = Mock(side_effect=[SimpleNamespace(returncode=code) for code in codes])
    monkeypatch.setattr(matching, "cuda_usable", lambda: True)
    monkeypatch.setattr(matching, "match_database", match)
    monkeypatch.setattr(matching.subprocess, "run", run)
    assert matching.run("colmap", "exhaustive_matcher", ["--database_path", "flight.db"]) == codes[-1]
    match.assert_called_once()
    assert [call.args[0] for call in run.call_args_list] == [
        ["colmap", "geometric_verifier", "--database_path", "flight.db", "--rig_verification", "0"]
    ] * len(codes)
    assert capsys.readouterr().out.count("Retrying once") == len(codes) - 1


def test_failed_alignment_names_the_step(tmp_path, monkeypatch):
    project = _project(tmp_path)
    document = state.projects.load(project)
    document["workflow"].update(alignment="running", dense_cloud="queued")
    state.projects.save(project, document)
    (project / "reports" / "progress.json").write_text(
        json.dumps({"stage_key": "matching", "updated_at": time.time()}), encoding="utf-8")
    manager = processing.ProcessingManager(state)
    process = manager._jobs[project] = SimpleNamespace(wait=lambda: 1)
    manager._watch_pipeline(project, "auto", process)
    error = state.projects.load(project)["processing"]["last_error"]
    assert "image matching" in processing.display_progress_text(error)
    use_language(monkeypatch, "de")
    assert "Bilder verknüpfen" in processing.display_progress_text(error)


def test_back_from_manual_marking_preserves_clicks(proposed, monkeypatch):
    directory = proposed / "control_points"
    proposals = target_proposal.load_proposals(directory)
    proposals["solutions"] = [proposals["solutions"][0]] * 2
    target_proposal.save_proposals(directory, proposals)
    decide = application.decide_control_point_proposal
    assert not _payload()["can_go_back"] and decide({"previous": True}).status_code == 409
    assert decide({"accept": False}).status_code == 200
    assert _payload()["can_go_back"] and _payload()["proposal"]["others"] == 0
    assert decide({"accept": False}).status_code == 200
    assert _payload()["can_go_back"] and "proposal" not in _payload()
    clicks = _clicks(TARGETS["T9"], 9)[:2]
    _mark(proposed, "T9", clicks)
    assert decide({"previous": True}).status_code == 200
    assert _payload()["proposal"]["others"] == 0
    kept = load_detections(directory / "detections.json")["T9"]["observations"]
    assert [{key: obs[key] for key in click} for obs, click in zip(kept, clicks, strict=True)] == clicks
    started = _continues(monkeypatch)
    assert decide({"accept": True}).status_code == 202
    assert started == [proposed] and not _payload()["can_go_back"]
    assert decide({"previous": True}).status_code == 409


@pytest.mark.anyio
@pytest.mark.parametrize("language, back", [("de", "Zurück zum vorherigen Vorschlag"), ("en", "Back to the previous proposal")])
async def test_review_actions_appear_once_before_import(proposed, monkeypatch, language, back):
    use_language(monkeypatch, language)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/control-points")(_control_points_route)
        await user.open("/control-points")
        banner, = user.find(marker="marks-needed").elements
        workspace, = [element for element in user.find(kind=ui.html).elements if "data-proposal-bar" in element.content]
        coordinates, = user.find(marker="control-points-crs").elements
        elements = list(user.client.content.descendants())
        assert elements.index(banner) < elements.index(workspace) < elements.index(coordinates)
        assert banner.text == gcp_review.marks_text(proposed)
        for token in ("data-accept", "data-refuse", back):
            assert workspace.content.count(token) == 1


def test_confirmed_count_includes_manual_marks(proposed, monkeypatch):
    _continues(monkeypatch)
    _mark(proposed, "T9", _clicks(TARGETS["T9"], 9)[:3])
    assert application.decide_control_point_proposal({"accept": True}).status_code == 202
    assert _payload()["message"].startswith("8 points are confirmed.")
    use_language(monkeypatch, "de")
    assert _payload()["message"] == "8 Punkte sind bestätigt. Mit „Verarbeitung fortsetzen“ geht es beim Ausgleich weiter."


def test_adjustment_times_solves_and_reports_each_checked_point(proposed, monkeypatch):
    _continues(monkeypatch)
    application.decide_control_point_proposal({"accept": True})
    now = 0
    units = stage_units("control_points", images=200, points=7)
    assert units > stage_units("control_points", images=200, points=5)
    assert units == 2 * stage_units("control_points", images=100, points=7)
    args = SimpleNamespace(control_points_mode="none", resume_after_control_points=True, control_point_count=7,
                           stop_after_alignment=False, geometry_refinement="0")
    plan = pipeline._build_estimator(args, 200, {}, resume=True).plan
    assert plan[0] == ("control_points", units)
    estimator = ProgressEstimator(plan, RateStore(None), clock=lambda: now)
    path = proposed / "reports" / "progress.json"
    tracker = pipeline.ProgressTracker(path, estimator)
    tracker.begin("control_points")
    assert estimator.snapshot()["stages"][0]["expected_seconds"] > 60
    records = []
    write, solve = tracker.write, adjustment._solve

    def record(**kwargs):
        write(**kwargs)
        records.append(json.loads(path.read_text(encoding="utf-8")))

    def timed_solve(*args):
        nonlocal now
        now += 20
        return solve(*args)

    monkeypatch.setattr(tracker, "write", record)
    monkeypatch.setattr(pipeline, "_ACTIVE_PROGRESS", tracker)
    monkeypatch.setattr(adjustment, "_solve", timed_solve)
    now += 90  # time spent finding the points is not repeated per solve
    assert _adjust(proposed, proposed / "products" / "sparse" / "pre_gcp") is not None
    assert records[0]["stage_eta_seconds"] == records[0]["stages"][0]["expected_seconds"]
    assert records[1]["stage_percent"] > 0 and records[1]["stage_eta_seconds"] == 160
    checks = [item for item in records if item["detail"].startswith("Points checked")]
    assert [item["detail"] for item in checks] == [f"Points checked {i}/7" for i in range(8)]
    assert [item["stage_eta_seconds"] for item in checks] == list(range(140, -1, -20))
    assert checks[-1]["stage_percent"] == 100
    assert "3 of 7 points checked" in home._phase_text("control_points", {"control_points": "running"}, checks[3])
    use_language(monkeypatch, "de")
    assert "3 von 7 Punkten geprüft" in home._phase_text("control_points", {"control_points": "running"}, checks[3])


def _solution_for(residual_m: float, observations: list[dict]) -> dict:
    return {"points": {"P1": {"residual_m": residual_m, "observations": observations}}}


def test_apply_solution_keeps_matching_manual_click_across_switch() -> None:
    solution_a = _solution_for(0.03, [
        {"image": "a.jpg", "u": 100.0, "v": 200.0, "source": "auto", "enabled": True},
        {"image": "b.jpg", "u": 300.0, "v": 400.0, "source": "auto", "enabled": True},
        {"image": "c.jpg", "u": 500.0, "v": 600.0, "source": "auto", "enabled": True},
    ])
    solution_b = _solution_for(0.05, [
        {"image": "a.jpg", "u": 1014.0, "v": 200.0, "source": "auto", "enabled": True},
        {"image": "b.jpg", "u": 350.0, "v": 450.0, "source": "auto", "enabled": True},
    ])
    detections = {"P1": {"observations": [{"image": "a.jpg", "u": 114.0, "v": 200.0, "source": "manual", "enabled": True}]}}

    target_proposal.apply_solution(detections, solution_b)
    entry = detections["P1"]
    assert not entry.get("proposed") and "residual_m" not in entry
    assert entry["observations"] == [{"image": "a.jpg", "u": 114.0, "v": 200.0, "source": "manual", "enabled": True}]

    target_proposal.apply_solution(detections, solution_a)
    assert entry["proposed"] is True and entry["residual_m"] == 0.03
    by_image = {item["image"]: item for item in entry["observations"]}
    assert set(by_image) == {"a.jpg", "b.jpg", "c.jpg"}
    assert by_image["a.jpg"]["source"] == "manual" and (by_image["a.jpg"]["u"], by_image["a.jpg"]["v"]) == (114.0, 200.0)
    assert by_image["b.jpg"]["source"] == "auto" and (by_image["b.jpg"]["u"], by_image["b.jpg"]["v"]) == (300.0, 400.0)
    assert by_image["c.jpg"]["source"] == "auto" and (by_image["c.jpg"]["u"], by_image["c.jpg"]["v"]) == (500.0, 600.0)


def test_apply_solution_skips_auto_finds_when_manual_click_is_far() -> None:
    solution_a = _solution_for(0.03, [
        {"image": "a.jpg", "u": 100.0, "v": 200.0, "source": "auto", "enabled": True},
        {"image": "b.jpg", "u": 300.0, "v": 400.0, "source": "auto", "enabled": True},
        {"image": "c.jpg", "u": 500.0, "v": 600.0, "source": "auto", "enabled": True},
    ])
    detections = {"P1": {"observations": [{"image": "a.jpg", "u": 1000.0, "v": 200.0, "source": "manual", "enabled": True}]}}

    target_proposal.apply_solution(detections, solution_a)
    entry = detections["P1"]
    assert not entry.get("proposed") and "residual_m" not in entry
    assert entry["observations"] == [{"image": "a.jpg", "u": 1000.0, "v": 200.0, "source": "manual", "enabled": True}]


def test_apply_solution_skips_auto_finds_when_manual_click_photo_has_no_find() -> None:
    solution_a = _solution_for(0.03, [
        {"image": "a.jpg", "u": 100.0, "v": 200.0, "source": "auto", "enabled": True},
        {"image": "b.jpg", "u": 300.0, "v": 400.0, "source": "auto", "enabled": True},
        {"image": "c.jpg", "u": 500.0, "v": 600.0, "source": "auto", "enabled": True},
    ])
    detections = {"P1": {"observations": [{"image": "d.jpg", "u": 50.0, "v": 60.0, "source": "manual", "enabled": True}]}}

    target_proposal.apply_solution(detections, solution_a)
    entry = detections["P1"]
    assert not entry.get("proposed") and "residual_m" not in entry
    assert entry["observations"] == [{"image": "d.jpg", "u": 50.0, "v": 60.0, "source": "manual", "enabled": True}]


def test_apply_solution_uses_all_three_finds_without_manual_clicks() -> None:
    solution_a = _solution_for(0.03, [
        {"image": "a.jpg", "u": 100.0, "v": 200.0, "source": "auto", "enabled": True},
        {"image": "b.jpg", "u": 300.0, "v": 400.0, "source": "auto", "enabled": True},
        {"image": "c.jpg", "u": 500.0, "v": 600.0, "source": "auto", "enabled": True},
    ])
    detections = {"P1": {"observations": []}}

    target_proposal.apply_solution(detections, solution_a)
    entry = detections["P1"]
    assert entry["proposed"] is True and entry["residual_m"] == 0.03
    assert [item["image"] for item in entry["observations"]] == ["a.jpg", "b.jpg", "c.jpg"]

