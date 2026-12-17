"""Coordinate-aware control-point defaults and safe automatic fallbacks."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from samcloud.app import processing
from samcloud.control_points.auto_detect import estimate_gps_height_offset
from samcloud.control_points.repository import write_control_points
from samcloud.core.project_manager import ProjectManager
from samcloud.engine import pipeline
from samcloud.engine.run_summary import RunSummary


def _write_points(directory: Path, count: int = 3) -> None:
    write_control_points(
        pd.DataFrame([
            {"name": f"P{index}", "x": float(index), "y": float(index + 1), "z": float(index + 2), "role": "pass"}
            for index in range(count)
        ]),
        directory / "control_points.csv",
    )


def _project() -> dict:
    return {
        "acquisition": {"type": "camera", "sources": {}},
        "settings": {"workflow": {}, "classification": {}, "coordinate_systems": {}, "refinement": {}},
    }


def test_auto_mode_with_three_surveyed_points_resolves_to_automatic(tmp_path: Path) -> None:
    control_points = tmp_path / "control_points"
    _write_points(control_points)

    assert pipeline._resolve_control_points_mode("auto", control_points) == "automatic"
    command = object.__new__(processing.ProcessingManager)._pipeline_command(tmp_path, _project(), "auto")
    assert command[command.index("--control-points-mode") + 1] == "auto"


@pytest.mark.parametrize("count", [0, 2])
def test_auto_mode_without_three_points_matches_none_pipeline_args(tmp_path: Path, count: int) -> None:
    control_points = tmp_path / "control_points"
    control_points.mkdir()
    if count:
        _write_points(control_points, count)
    mode = pipeline._resolve_control_points_mode("auto", control_points)
    manager = object.__new__(processing.ProcessingManager)

    assert mode == "none"
    assert manager._pipeline_command(tmp_path, _project(), mode) == manager._pipeline_command(tmp_path, _project(), "none")


def test_explicit_none_is_never_replaced_by_auto_detection(tmp_path: Path) -> None:
    control_points = tmp_path / "control_points"
    _write_points(control_points)

    assert pipeline._resolve_control_points_mode("none", control_points) == "none"


def test_new_and_legacy_projects_default_to_auto(tmp_path: Path) -> None:
    manager = ProjectManager(tmp_path / "projects")
    project_directory = manager.create_project("Coordinates", "D:/images")
    project = manager.load(project_directory)

    assert project["workflow"]["control_points_mode"] == "auto"
    project["workflow"].pop("control_points_mode")
    manager.save(project_directory, project)

    assert processing._project_control_points_mode(manager.load(project_directory)) == "auto"


def test_quick_height_correction_preserves_the_estimate_details(tmp_path: Path) -> None:
    checkpoint_report = tmp_path / "checkpoints_pre_gcp.json"
    checkpoint_report.write_text(json.dumps({
        "points": [
            {"name": "P1", "status": "ok", "dH": 0.02},
            {"name": "P2", "status": "ok", "dH": 0.03},
            {"name": "P3", "status": "ok", "dH": 0.04},
            {"name": "P4", "status": "not_found"},
        ],
    }), encoding="utf-8")

    correction = pipeline._quick_height_correction(checkpoint_report)

    assert correction is not None
    assert correction["height_offset_m"] == pytest.approx(-0.03)
    assert [point["name"] for point in correction["points"]] == ["P1", "P2", "P3"]


@pytest.mark.parametrize("offsets, expected", [
    ([-52.2, -52.0, -51.8, -20.0], -51.9),
    ([35.0, 35.0, 35.0], 35.0),
    ([-45.0, -32.0, -21.0, -10.0], None),
    ([0.1, 0.2, 0.1], None),
    ([-50.0, -50.0], None),
])
def test_sparse_ground_height_offset(offsets, expected):
    # A metre up corresponds to half a unit along model X.
    model_to_enu = 2.0 * np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    references = {}
    ties = []
    for index, offset in enumerate(offsets):
        survey = np.array([10.0 * index, 5.0 * index, 120.0 + index])
        references[str(index)] = np.linalg.solve(model_to_enu, survey)
        for dx, dy, dz in [(0.2, 0.1, -0.1), (-0.2, 0.5, 0), (1.0, -0.1, 0.1)]:
            ties.append(SimpleNamespace(xyz=np.linalg.solve(model_to_enu, survey + [dx, dy, offset + dz])))
    reconstruction = SimpleNamespace(points3D=dict(enumerate(ties)))
    actual = estimate_gps_height_offset(reconstruction, references, model_to_enu)
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


@pytest.mark.parametrize("rtk", [False, True])
def test_gps_height_offset_reaches_both_prediction_paths(tmp_path, monkeypatch, rtk):
    from samcloud.drone import checkpoints

    origin = np.array([6378137.0, 0.0, 0.0])
    survey = origin + np.array([[50, 0, 0], [55, 10, 0], [60, 0, 10]])
    points = pd.DataFrame(survey, columns=["x", "y", "z"]).assign(name=["A", "B", "C"], role="pass")
    write_control_points(points, tmp_path / "control_points.csv")
    gps_ref = tmp_path / "gps_ref.txt"
    gps_ref.touch()
    references = survey - origin
    ground = references - [50, 0, 0]
    ties = [SimpleNamespace(xyz=xyz + [0, dy, 0]) for xyz in ground for dy in (-0.5, 0, 0.5)]
    model = SimpleNamespace(points3D=dict(enumerate(ties)))
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: model))
    monkeypatch.setattr(pipeline, "ensure_text_model", lambda *_: None)
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_: {
        "scale": 1, "rotation": np.eye(3), "translation": origin,
    })
    expected = references if rtk else ground

    def evaluate(_model, surveyed, _paths, *, to_model, from_model, **_kwargs):
        np.testing.assert_allclose(list(surveyed.values()), survey)
        np.testing.assert_allclose(to_model(survey), expected, atol=0.001)
        np.testing.assert_allclose(from_model(ground), ground + origin)
        return {"target_type": "cross", "convention": "measured minus surveyed",
                "points": [], "totals": {"n_ok": 0, "n_points": 3}}

    def detect(_model, predicted, *_args, **_kwargs):
        np.testing.assert_allclose(list(predicted.values()), expected, atol=0.001)
        return {}, {}

    def finish(_model, _directory, _crs, _settings, _report, _detections, stats, fixed, *args, **kwargs):
        np.testing.assert_allclose(list(fixed.values()), references)
        if rtk:
            assert "gps_height_offset_m" not in stats and kwargs["initial_translation"] is None
        else:
            assert stats["gps_height_offset_m"] == pytest.approx(-50.0)
            np.testing.assert_allclose(kwargs["initial_translation"], [50, 0, 0], atol=0.001)

    monkeypatch.setattr(checkpoints, "evaluate_checkpoints_model", evaluate)
    monkeypatch.setattr(pipeline, "automatic_detection", detect)
    monkeypatch.setattr(pipeline, "_finish_control_point_adjustment", finish)
    pipeline._automatic_control_points(
        tmp_path, tmp_path, tmp_path, tmp_path, "EPSG:4978", gps_ref, {}, tmp_path / "report.json", rtk=rtk,
    )
    baseline = json.loads((tmp_path / "checkpoints_pre_gcp.json").read_text(encoding="utf-8"))
    if rtk:
        assert "gps_height_offset_m" not in baseline
    else:
        assert baseline["gps_height_offset_m"] == pytest.approx(-50.0)
        assert "-50.000 m" in (tmp_path / "checkpoints_pre_gcp.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("rtk, heights, expected_offset", [
    (True, [0.285, 0.285, 0.288], -0.286),
    (True, [-0.12, -0.12, -0.12], 0.12),
    (True, [0.25, 0.27, 0.35], None),
    (False, [0.285, 0.285, 0.288], None),
])
def test_automatic_path_evaluates_checkpoints_before_bundle_adjustment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rtk: bool, heights: list[float], expected_offset: float | None,
) -> None:
    control_points = tmp_path / "control_points"
    images = tmp_path / "images"
    reports = tmp_path / "reports"
    control_points.mkdir()
    images.mkdir()
    _write_points(control_points)
    gps_ref = tmp_path / "gps_ref.txt"
    gps_ref.write_text("reference\n", encoding="utf-8")
    events: list[str] = []

    model = tmp_path / "products" / "sparse" / "pre_gcp"
    model.mkdir(parents=True)
    (tmp_path / "products" / "database.db").touch()
    database_priors = [object()]
    centre = np.array([3.0, 7.0, 11.0])
    database = SimpleNamespace(read_all_pose_priors=lambda: database_priors)
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(
        Reconstruction=lambda _path: SimpleNamespace(cameras={}, points3D={}),
        Database=SimpleNamespace(open=lambda _path: nullcontext(database)),
    ))
    monkeypatch.setattr(pipeline, "ensure_text_model", lambda *_args: None)
    # ECEF up is X here. The inverse similarity maps it to model Y at half scale.
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_args: {
        "scale": 2.0, "rotation": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], "translation": [0, 0, 0],
    })
    monkeypatch.setattr(pipeline, "enu_rotation_at_ecef", lambda _: np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))
    monkeypatch.setattr(pipeline, "coordinates_to_ecef", lambda values, _crs: np.asarray(values, dtype=float))

    def evaluate(*_args, **_kwargs):
        events.append("checkpoints")
        reports.mkdir(parents=True, exist_ok=True)
        points = [{"name": f"P{i}", "status": "ok", "dH": height} for i, height in enumerate(heights)]
        (reports / "checkpoints_pre_gcp.json").write_text(json.dumps({"points": points}), encoding="utf-8")
        (reports / "checkpoints_pre_gcp.md").write_text("# pre_gcp\n", encoding="utf-8")
        return {"totals": {"n_ok": 3}}

    def convert(_model, priors, **_kwargs):
        assert priors is database_priors
        events.append("convert")
        return [SimpleNamespace(position=centre.copy())]

    def adjust(*_args, **kwargs):
        events.append("bundle_adjustment")
        if expected_offset is None:
            assert kwargs == {"pose_priors": database_priors, "prior_stddev": 0.05 if rtk else 5.0}
        else:
            shift = np.array([0.0, expected_offset / 2, 0.0])
            np.testing.assert_allclose(kwargs["pose_priors"][0].position, centre + shift)
            np.testing.assert_allclose(kwargs["initial_translation"], shift)
        return {"intrinsics": {}}

    monkeypatch.setattr(pipeline, "_evaluate_pre_gcp_checkpoints", evaluate)
    monkeypatch.setattr(pipeline, "pose_priors_in_model_frame", convert)
    monkeypatch.setattr(pipeline, "automatic_detection", lambda *_args, **_kwargs: ({}, {}))
    monkeypatch.setattr(pipeline, "run_gcp_bundle_adjustment", adjust)
    monkeypatch.setattr(pipeline, "quality_gate", lambda *_args: (False, [], {}))
    summary = RunSummary(tmp_path / "products", {
        "classified_output": str(tmp_path / "classified.ply"),
        "classification_summary": str(reports / "classification_summary.json"),
    })

    pipeline._automatic_control_points(
        model, tmp_path / "model_txt", images, control_points, "EPSG:4978", gps_ref,
        {"max_gate_iterations": 2}, reports / "control_points_report.json", rtk=rtk, summary=summary,
    )

    conversions = [] if expected_offset is None else ["convert"]
    assert events == ["checkpoints", *conversions, "bundle_adjustment", "bundle_adjustment"]
    assert (reports / "checkpoints_pre_gcp.json").is_file()
    assert (reports / "checkpoints_pre_gcp.md").is_file()
    report = json.loads((reports / "control_points_report.json").read_text(encoding="utf-8"))
    summary_text = summary.write(status="Waiting for review").read_text(encoding="utf-8")
    if expected_offset is None:
        assert "prior_height_offset_m" not in report and "prior_height_offset_m" not in summary.settings
    else:
        assert report["prior_height_offset_m"] == pytest.approx(expected_offset)
        assert summary.settings["prior_height_offset_m"] == pytest.approx(expected_offset)
        assert f"RTK prior height correction: {expected_offset:+.4f} m" in summary_text


def test_quick_height_fallback_skips_missing_georeference(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert not pipeline._apply_quick_height_correction(tmp_path, {"height_offset_m": -0.3})
    message = capsys.readouterr().out
    assert "Skipping quick height correction" in message
    assert str(tmp_path / "products" / "georeference.json") in message


@pytest.mark.parametrize("gate_passed, expected_calls", [(False, 1), (True, 0)])
def test_height_shift_is_only_applied_after_a_failed_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate_passed: bool, expected_calls: int,
) -> None:
    model = tmp_path / "project" / "products" / "sparse" / "pre_gcp"
    model.parents[1].mkdir(parents=True)
    (model.parents[1] / "georeference.json").write_text("{}", encoding="utf-8")
    control_points = tmp_path / "control_points"
    control_points.mkdir()
    applied: list[float] = []

    class Reconstruction:
        def __init__(self, _path: Path) -> None:
            pass

        def transform(self, _transform) -> None:
            pass

        def write(self, _path: Path) -> None:
            pass

    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=Reconstruction, Sim3d=lambda value: value))
    monkeypatch.setitem(
        sys.modules,
        "samcloud.drone.height_correction",
        SimpleNamespace(apply_height_shift=lambda _project, shift: applied.append(float(shift["height_offset_m"]))),
    )
    monkeypatch.setattr(pipeline, "camera_intrinsics", lambda _reconstruction: {})
    monkeypatch.setattr(pipeline, "run_gcp_bundle_adjustment", lambda *_args, **_kwargs: {"intrinsics": {}})
    monkeypatch.setattr(pipeline, "quality_gate", lambda *_args, **_kwargs: (gate_passed, [], {}))
    monkeypatch.setattr(pipeline, "populate_review_projections", lambda *_args: None)
    monkeypatch.setattr(pipeline, "save_detections", lambda *_args: None)
    monkeypatch.setattr(pipeline, "build_control_point_report", lambda *_args, **_kwargs: {"gate": {"passed": gate_passed}, "points": []})
    monkeypatch.setattr(pipeline, "fit_similarity", lambda *_args: (1.0, np.eye(3), np.zeros(3), {"max": 0.0}))
    monkeypatch.setattr(pipeline, "enu_rotation_at_ecef", lambda _ecef: np.eye(3))
    monkeypatch.setattr(pipeline, "leave_one_out_errors", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(pipeline, "_write_final_model", lambda *_args: None)
    monkeypatch.setattr(pipeline, "save_georeference", lambda *_args: None)
    detections = {
        f"P{index}": {"enabled": True, "triangulated_model_xyz": [float(index), 0.0, 0.0]}
        for index in range(3)
    }
    references = {name: np.asarray(entry["triangulated_model_xyz"]) for name, entry in detections.items()}
    ecef = {name: value.copy() for name, value in references.items()}
    report_path = tmp_path / "reports" / "control_points_report.json"

    result = pipeline._finish_control_point_adjustment(
        model, control_points, "EPSG:4978", {"max_gate_iterations": 1}, report_path,
        detections, {}, references, ecef, list(detections), rtk=False, use_pose_priors=False,
        quick_correction={"height_offset_m": 0.04}, summary=RunSummary(tmp_path / "project" / "products", {}),
    )

    assert (result is None) is (not gate_passed)
    assert applied == [0.04] * expected_calls
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["quick_correction"]["applied"] is (not gate_passed)
