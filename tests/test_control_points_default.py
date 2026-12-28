# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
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
    # A constant 50 m datum offset moves the predictions for RTK and standard GPS alike.
    expected = ground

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
        assert stats["gps_height_offset_m"] == pytest.approx(-50.0)
        np.testing.assert_allclose(kwargs["initial_translation"], [50, 0, 0], atol=0.001)

    monkeypatch.setattr(checkpoints, "evaluate_checkpoints_model", evaluate)
    monkeypatch.setattr(pipeline, "automatic_detection", detect)
    monkeypatch.setattr(pipeline, "_finish_control_point_adjustment", finish)
    pipeline._automatic_control_points(
        tmp_path, tmp_path, tmp_path, tmp_path, "EPSG:4978", gps_ref, {}, tmp_path / "report.json", rtk=rtk,
    )
    baseline = json.loads((tmp_path / "checkpoints_pre_gcp.json").read_text(encoding="utf-8"))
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
    monkeypatch.setattr(pipeline, "_camera_spread", lambda _model: None)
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
        SimpleNamespace(apply_height_shift=lambda _project, shift, _georeference: applied.append(float(shift["height_offset_m"]))),
    )
    monkeypatch.setattr(pipeline, "camera_intrinsics", lambda _reconstruction: {})
    monkeypatch.setattr(pipeline, "_camera_spread", lambda _model: None)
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
    detections["P9"] = {"enabled": False, "status": "not_found", "triangulated_model_xyz": None}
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
    assert report["not_found"]["message"] == "1 von 4 Passpunkten nicht gefunden: P9"


@pytest.mark.parametrize("bias", [0.3, 2.0, 30.0])
@pytest.mark.parametrize("rtk, camera_residual, expected_rtk", [(True, 0.02, True), (False, 3.0, False), (True, 7.7, False)])
def test_detected_datum_offset_starts_the_adjustment(
    tmp_path, monkeypatch, bias, rtk, camera_residual, expected_rtk,
):
    from samcloud.drone import checkpoints

    origin = np.array([6378137.0, 0.0, 0.0])
    survey = origin + np.array([[50, 0, 0], [55, 10, 0], [60, 0, 10], [52, -8, 5], [58, 6, -7]])
    points = pd.DataFrame(survey, columns=["x", "y", "z"]).assign(name=["A", "B", "C", "D", "E"], role="pass")
    write_control_points(points, tmp_path / "control_points.csv")
    gps_ref = tmp_path / "gps_ref.txt"
    gps_ref.touch()
    references = survey - origin
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: SimpleNamespace(points3D={})))
    monkeypatch.setattr(pipeline, "ensure_text_model", lambda *_: None)
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_: {
        "scale": 1, "rotation": np.eye(3), "translation": origin, "residual_m": {"mean": camera_residual},
    })
    monkeypatch.setattr(checkpoints, "evaluate_checkpoints_model", lambda *_a, **_k: {
        "target_type": "cross", "convention": "", "points": [], "totals": {"n_ok": 0, "n_points": 5}})
    # ECEF X is local up at this origin: the detected targets lie `bias` metres below the survey.
    up = np.array([bias, 0.0, 0.0])
    detected = {name: {"role": "pass", "enabled": True, "triangulated_model_xyz": (xyz - up).tolist(), "observations": []}
                for name, xyz in zip("ABCDE", references, strict=True)}
    detected["D"]["triangulated_model_xyz"] = (references[3] - up + [0.0, 0.0, 6.0]).tolist()  # one wrong point
    monkeypatch.setattr(pipeline, "automatic_detection", lambda *_a, **_k: (detected, {}))
    received = {}
    monkeypatch.setattr(pipeline, "_finish_control_point_adjustment", lambda *args, **kwargs: received.update(kwargs))
    summary = RunSummary(tmp_path, {"classified_output": str(tmp_path / "c.ply"), "classification_summary": str(tmp_path / "s.json")})

    pipeline._automatic_control_points(
        tmp_path, tmp_path, tmp_path, tmp_path, "EPSG:4978", gps_ref, {}, tmp_path / "report.json", rtk=rtk, summary=summary,
    )

    datum = received["height_datum"]
    assert received["rtk"] is expected_rtk and datum["rtk_ignored"] is (rtk and not expected_rtk)
    np.testing.assert_allclose(received["initial_translation"], up, atol=1e-5)
    assert datum["height_offset_m"] == pytest.approx(-bias)
    assert list(datum["outliers"]) == ["D"] and not detected["D"]["enabled"]
    assert f"um {bias:+.2f} m ab" in datum["message"]
    assert "Control-point height datum: Eingegebene" in summary.write(status="x").read_text(encoding="utf-8")


def _datum_detections(deltas: list[list[float]]) -> tuple[dict, dict]:
    references = {f"P{index}": np.array([10.0 * index, 3.0 * index, 0.0]) for index in range(len(deltas))}
    detections = {name: {"role": "pass", "enabled": True, "observations": [],
                         "triangulated_model_xyz": (references[name] + delta).tolist()}
                  for name, delta in zip(references, deltas, strict=True)}
    return detections, references


@pytest.mark.parametrize("deltas", [
    [[0, 0, -2.0], [0, 0, -2.01], [0, 0, -1.99]],  # consistent, but only three targets
    [[0, 0, -1.0], [0, 0, 0.2], [0, 0, 1.5]],      # three inconsistent targets
])
def test_datum_offset_from_three_points_is_reported_but_not_a_start_value(deltas):
    detections, references = _datum_detections(deltas)
    datum = pipeline._height_datum(detections, references, np.eye(3), rtk=False)
    assert datum["start_enu_m"] is None and "nicht als Startwert" in datum["message"]
    assert "Ausreisser-Schwelle 2.0 m (Standard-GPS)" in datum["message"]


def test_datum_start_uses_height_only_without_horizontal_consensus():
    deltas = [[1.5, -1.0, -30.0], [-1.2, 0.8, -30.02], [0.4, 1.1, -29.98], [-0.9, -1.3, -30.01], [0.3, 0.2, -30.0]]
    detections, references = _datum_detections(deltas)
    datum = pipeline._height_datum(detections, references, np.eye(3), rtk=False)
    assert datum["start_enu_m"] == [0.0, 0.0, pytest.approx(-30.0, abs=0.02)]
    consistent = [[0.8, -0.4, -30.0 + 0.01 * index] for index in range(5)]
    detections, references = _datum_detections(consistent)
    datum = pipeline._height_datum(detections, references, np.eye(3), rtk=True)
    assert datum["start_enu_m"][:2] == [pytest.approx(0.8), pytest.approx(-0.4)]
    assert "Ausreisser-Schwelle 0.3 m (RTK)" in datum["message"]


def test_manually_marked_point_is_not_dropped_as_outlier():
    deltas = [[0, 0, -2.0]] * 4 + [[0, 0, 3.0]]
    detections, references = _datum_detections(deltas)
    detections["P4"]["observations"] = [{"image": "a.jpg", "u": 1.0, "v": 2.0, "source": "manual"}]
    datum = pipeline._height_datum(detections, references, np.eye(3), rtk=True)
    assert not datum["outliers"] and detections["P4"]["enabled"] and "outlier_reason" not in detections["P4"]


def test_unusable_camera_fit_ignores_requested_rtk(tmp_path, monkeypatch):
    origin = np.array([6378137.0, 0.0, 0.0])
    survey = origin + np.array([[50, 0, 0], [55, 10, 0], [60, 0, 10]])
    write_control_points(pd.DataFrame(survey, columns=["x", "y", "z"]).assign(name=["A", "B", "C"], role="pass"),
                         tmp_path / "control_points.csv")
    (tmp_path / "gps_ref.txt").touch()
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: SimpleNamespace(points3D={})))
    monkeypatch.setattr(pipeline, "ensure_text_model", lambda *_: None)
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_: {
        "scale": 1, "rotation": np.eye(3), "translation": origin, "residual_m": {"mean": float("nan")},
    })
    monkeypatch.setattr(pipeline, "_evaluate_pre_gcp_checkpoints", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "automatic_detection", lambda *_a, **_k: ({}, {}))
    received = {}
    monkeypatch.setattr(pipeline, "_finish_control_point_adjustment", lambda *args, **kwargs: received.update(kwargs))
    pipeline._automatic_control_points(
        tmp_path, tmp_path, tmp_path, tmp_path, "EPSG:4978", tmp_path / "gps_ref.txt", {}, tmp_path / "r.json", rtk=True,
    )
    assert received["rtk"] is False and received["height_datum"]["rtk_ignored"] is True
    assert received["height_datum"]["camera_residual_m"] is None


@pytest.mark.parametrize("rtk", [False, True])
def test_standard_gps_starts_the_adjustment_from_a_checkpoint_helmert(tmp_path, monkeypatch, rtk):
    from samcloud.drone import checkpoints

    origin = np.array([6378137.0, 0.0, 0.0])
    survey = origin + np.array([[50, 0, 0], [55, 10, 0], [60, 0, 10], [52, -8, 5], [58, 6, -7]])
    points = pd.DataFrame(survey, columns=["x", "y", "z"]).assign(name=list("ABCDE"), role="pass")
    write_control_points(points, tmp_path / "control_points.csv")
    gps_ref = tmp_path / "gps_ref.txt"
    gps_ref.touch()
    references = survey - origin
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: SimpleNamespace(points3D={})))
    monkeypatch.setattr(pipeline, "ensure_text_model", lambda *_: None)
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_: {
        "scale": 1, "rotation": np.eye(3), "translation": origin, "residual_m": {"mean": 0.01},
    })
    shift = np.array([3.0, 1.0, -2.0])  # model = survey + shift
    monkeypatch.setattr(checkpoints, "evaluate_checkpoints_model", lambda *_a, **_k: {
        "target_type": "cross", "convention": "", "totals": {"n_ok": 0, "n_points": 5},
        "points": [{"name": name, "status": "ok", "dH": -2.0, "images_detected": 2, "images_predicted": 2, "reason": "", "model_xyz": (xyz + shift).tolist()}
                   for name, xyz in zip("ABCDE", references, strict=True)]})
    monkeypatch.setattr(pipeline, "automatic_detection", lambda *_a, **_k: ({}, {}))
    received = {}
    monkeypatch.setattr(pipeline, "_finish_control_point_adjustment", lambda *args, **kwargs: received.update(kwargs))

    pipeline._automatic_control_points(
        tmp_path, tmp_path, tmp_path, tmp_path, "EPSG:4978", gps_ref, {}, tmp_path / "report.json", rtk=rtk,
    )

    if rtk:
        assert received["initial_translation"] is None and "helmert" not in received["height_datum"]
    else:
        np.testing.assert_allclose(received["initial_translation"], np.column_stack((np.eye(3), -shift)), atol=1e-9)
        assert received["height_datum"]["helmert"]["inliers"] == list("ABCDE")


def test_collinear_checkpoints_keep_the_height_only_start(tmp_path, monkeypatch):
    from samcloud.drone import checkpoints

    origin = np.array([6378137.0, 0.0, 0.0])
    # ECEF Y is east and Z north here: all four targets on one east-west line.
    survey = origin + np.array([[50, 0, 0], [51, 40, 1], [52, 80, -1], [50.5, 120, 0.5]])
    points = pd.DataFrame(survey, columns=["x", "y", "z"]).assign(name=list("ABCD"), role="pass")
    write_control_points(points, tmp_path / "control_points.csv")
    gps_ref = tmp_path / "gps_ref.txt"
    gps_ref.touch()
    references = survey - origin
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: SimpleNamespace(points3D={})))
    monkeypatch.setattr(pipeline, "ensure_text_model", lambda *_: None)
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_: {
        "scale": 1, "rotation": np.eye(3), "translation": origin, "residual_m": {"mean": 5.0},
    })
    monkeypatch.setattr(checkpoints, "evaluate_checkpoints_model", lambda *_a, **_k: {
        "target_type": "cross", "convention": "", "totals": {"n_ok": 0, "n_points": 4},
        "points": [{"name": name, "status": "ok", "dH": -2.0, "images_detected": 2, "images_predicted": 2, "reason": "",
                    "model_xyz": (xyz + [3.0, 1.0, -2.0]).tolist()} for name, xyz in zip("ABCD", references, strict=True)]})
    monkeypatch.setattr(pipeline, "automatic_detection", lambda *_a, **_k: ({}, {}))
    received = {}
    monkeypatch.setattr(pipeline, "_finish_control_point_adjustment", lambda *args, **kwargs: received.update(kwargs))

    pipeline._automatic_control_points(
        tmp_path, tmp_path, tmp_path, tmp_path, "EPSG:4978", gps_ref, {}, tmp_path / "report.json", rtk=False,
    )

    assert received["initial_translation"] is None or np.shape(received["initial_translation"]) == (3,)
    assert "collinear" in received["height_datum"]["helmert_rejected"]["reason"]
