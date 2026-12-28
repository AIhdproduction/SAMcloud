# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Points that deserve a second look, a height corrected without help and a file with too few points are said clearly."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app import application, gcp_review
from samcloud.app.pages import home as home_page
from samcloud.app.state import state
from samcloud.control_points.point_check import check_proposal, final_levels, noticeable_points, proposal_limit
from samcloud.control_points.repository import read_control_points, write_control_points
from samcloud.report import collect, pdf
from test_photos_without_gps import TARGETS, _control_points_route, _home_route, _project
from test_report_pdf_round2 import ctx_for, texts
from test_target_proposal import FOUND, proposed  # noqa: F401 - fixture

# errors X, Y, height in metres of a real adjustment: one height is off by 20 cm while its position is exact
REAL = {"A": (-0.011, -0.013, -0.062), "B": (-0.019, 0.005, -0.073), "C": (0.0, -0.010, 0.043), "D": (-0.019, 0.0, -0.033),
        "E": (-0.003, 0.005, -0.059), "F": (0.013, 0.003, -0.010), "G": (-0.009, 0.017, 0.068), "H": (-0.013, 0.030, 0.022),
        "I": (-0.007, 0.010, -0.019), "J": (0.002, 0.003, -0.200), "K": (-0.001, 0.017, 0.036)}


def _points(errors: dict) -> list[dict]:
    return [{"name": name, "role": "pass", "enabled": True, "status": "accepted", "projections": 10, "reprojection_rms_px": 0.2,
             "error_x_m": x, "error_y_m": y, "error_z_m": z, "error_3d_m": float(np.linalg.norm((x, y, z)))} for name, (x, y, z) in errors.items()]


def _write_report(project: Path, **extra) -> None:
    (project / "reports").mkdir(exist_ok=True)
    (project / "reports" / "control_points_report.json").write_text(json.dumps(
        {"gate": {"passed": True, "reasons": []}, "points": _points(REAL), "totals": {}, **extra}), encoding="utf-8")


def test_the_height_that_is_off_is_not_green() -> None:
    levels = final_levels(_points(REAL))
    assert levels["J"] == "yellow" and set(levels.values()) == {"green", "yellow"} and list(levels.values()).count("yellow") == 1
    ((name, position, height),) = noticeable_points(_points(REAL))
    assert name == "J" and position < 0.005 and height == -0.2


@pytest.mark.parametrize("off, others, level", [(0.099, 0.02, "green"), (0.101, 0.02, "yellow"), (0.26, 0.02, "red"), (0.26, 0.08, "yellow"), (0.33, 0.08, "red")])
def test_the_limits_of_the_final_result(off: float, others: float, level: str) -> None:
    points = _points({"X": (0.0, 0.0, off), **{f"P{index}": (others, 0.0, 0.0) for index in range(5)}})
    assert final_levels(points)["X"] == level
    points[0]["enabled"] = False
    assert "X" not in final_levels(points) and not noticeable_points(points)


def test_a_point_is_measured_against_the_others() -> None:
    rng = np.random.default_rng(1)
    for used in (FOUND, tuple(TARGETS)):
        model = {name: TARGETS[name] + rng.normal(0, 0.02, 3) for name in used}
        assert not [name for name, (off, limit) in check_proposal(model, TARGETS, 0.0125).items() if off > limit]
        for name in used:  # also where a neighbour at the edge looks worse than the wrong point itself
            # beyond 60 photo pixels (0.75 m here) every single wrong point is named; below, three times the median decides
            for error in (0.7, 0.8, 3.0) if name == "T3" else (0.8, 3.0):
                checked = check_proposal(model, {**TARGETS, name: TARGETS[name] + [0.0, 0.0, error]}, 0.0125)
                assert [other for other, (off, limit) in checked.items() if off > limit] == [name]
                assert checked[name][0] == pytest.approx(error, abs=0.15)
    assert proposal_limit({"A": 0.4, "B": 0.5}, 0.0125) == pytest.approx(0.75)  # a bad median does not excuse everything
    assert proposal_limit({"A": 0.001, "B": 0.001}, 0.0125) == pytest.approx(0.0625)
    three = {name: TARGETS[name] for name in ("T1", "T2", "T3")}
    assert not check_proposal(three, three, 0.0125)


def test_a_wrong_coordinate_is_yellow_in_the_proposal(proposed: Path) -> None:  # noqa: F811
    def lights() -> dict[str, str]:
        gcp_review.refresh_marks(proposed)
        return {marker["name"]: marker["light"] for marker in json.loads(application.control_point_markers().body)["markers"]}

    assert {name for name, light in lights().items() if light == "green"} == set(FOUND)
    path = proposed / "control_points" / "control_points.csv"
    points = read_control_points(path)
    points.loc[points["name"] == "T3", "z"] += 0.7  # within what a bent model allows, so the fit itself accepts it
    write_control_points(points, path)
    assert {name for name, light in lights().items() if light == "yellow"} == {"T3"}


def test_the_review_page_and_the_protocol_name_position_and_height(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path / "flight")
    monkeypatch.setattr(state, "active_project_directory", project)
    _write_report(project, height_datum={"whole_photo_search": True, "height_offset_m": 30.2, "inlier_count": 5})
    (project / "control_points" / "detections.json").write_text(json.dumps(
        {name: {"role": "pass", "status": "accepted", "observations": []} for name in REAL}), encoding="utf-8")
    use_language(monkeypatch, "de")
    payload = json.loads(application.control_point_markers().body)
    assert {marker["name"]: marker["light"] for marker in payload["markers"]}["J"] == "yellow"
    assert "J (Lage 0.4 cm, Höhe -20.0 cm)" in payload["notice"] and "um -30.20 m korrigiert, anhand von 5 Passpunkten" in payload["notice"]
    section = collect.collect_protocol_data(project, language="de").sections["control_points"]
    story = texts(pdf.sec_control_points(ctx_for("de"), section))
    assert "J liegt nach dem Ausgleich daneben" in story and "korrigiert, anhand von 5 Passpunkten" in story and "! " in story
    assert "Bewertung je Punkt" in story


@pytest.mark.anyio
@pytest.mark.parametrize("language, height, point", [
    ("de", "um -30.20 m korrigiert, anhand von 5 Passpunkten", "Höhe -20.0 cm"), ("en", "by -30.20 m, based on 5 control points", "height -20.0 cm")])
async def test_the_start_page_reports_the_corrected_height(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, height: str, point: str) -> None:
    project = _project(tmp_path / "flight")
    monkeypatch.setattr(state, "active_project_directory", project)
    _write_report(project, height_datum={"whole_photo_search": True, "height_offset_m": 30.2, "inlier_count": 5})
    use_language(monkeypatch, language)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home_route)
        await user.open("/")
        await user.should_see(height)
        await user.should_see(point)
        await user.should_see(marker="control-point-notice-open")
        _write_report(project, points=[], height_datum={"whole_photo_search": False, "height_offset_m": 30.2, "inlier_count": 5})
        await user.open("/")
        await user.should_not_see(marker="control-point-notice")


@pytest.mark.anyio
@pytest.mark.parametrize("language, seen", [("de", "mindestens 3 Passpunkte"), ("en", "At least 3 control points")])
async def test_a_file_with_two_points_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, seen: str) -> None:
    project = _project(tmp_path / "flight", {name: TARGETS[name] for name in ("T1", "T2")})
    monkeypatch.setattr(state, "active_project_directory", project)
    use_language(monkeypatch, language)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/control-points")(_control_points_route)
        ui.page("/")(_home_route)
        for page in ("/", "/control-points"):
            await user.open(page)
            await user.should_see(seen)


@pytest.mark.parametrize("count, status", [(2, "skipped"), (3, "completed")])
def test_a_finished_run_with_two_points_skipped_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, status: str) -> None:
    project = _project(tmp_path / "flight", {name: TARGETS[name] for name in list(TARGETS)[:count]})
    monkeypatch.setattr(state.processing, "_owns_result", lambda *_args: True)
    state.processing._watch_pipeline(project, "auto", SimpleNamespace(wait=lambda: 0))
    assert state.projects.load(project)["workflow"]["control_points"] == status
    assert home_page.too_few_points_text(project) if count == 2 else not home_page.too_few_points_text(project)
