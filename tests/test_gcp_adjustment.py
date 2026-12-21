# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Real pycolmap regression tests for the GCP adjustment workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pycolmap
import pytest

from samcloud.control_points.adjustment import _totals, build_control_point_report, leave_one_out_errors, point_metrics, populate_review_projections, quality_gate, run_gcp_bundle_adjustment
from samcloud.control_points.repository import load_detections, save_detections
from synthetic_scene import clone_detections, make_scene


SETTINGS = {"max_marker_reprojection_px": 1.0, "min_projections": 3, "min_points": 3, "observation_outlier_factor": 3.0, "max_residual_warning_m": 0.1}


def _adjust(scene, destination: Path, detections=None, references=None, **kwargs):
    return run_gcp_bundle_adjustment(scene.model_dir, destination, clone_detections(scene.detections) if detections is None else detections, scene.references if references is None else references, **kwargs)


def test_gcp_ba_corrects_doming_and_scale(tmp_path: Path) -> None:
    scene = make_scene(tmp_path, perturbed=True)
    before = point_metrics(pycolmap.Reconstruction(scene.model_dir), scene.detections, scene.references)
    result = _adjust(scene, tmp_path / "adjusted")
    metrics = point_metrics(pycolmap.Reconstruction(tmp_path / "adjusted"), scene.detections, scene.references)
    assert before["CP1"]["error_3d_m"] > 0.05
    assert max(float(metrics[name]["error_3d_m"]) for name in ("P1", "P2", "P3", "P4")) < 0.02
    assert max(float(metrics[name]["error_3d_m"]) for name in ("CP1", "CP2")) < 0.05
    assert abs(result["intrinsics"]["1"][4] + 0.055) < 0.002


def test_control_points_do_not_influence_adjustment(tmp_path: Path) -> None:
    scene = make_scene(tmp_path, perturbed=True)
    first, second = clone_detections(scene.detections), clone_detections(scene.detections)
    shifted = {name: value.copy() for name, value in scene.references.items()}; shifted["CP1"] += [5.0, 0.0, 0.0]
    _adjust(scene, tmp_path / "first", first); _adjust(scene, tmp_path / "second", second, shifted)
    first_model, second_model = pycolmap.Reconstruction(tmp_path / "first"), pycolmap.Reconstruction(tmp_path / "second")
    for image_id in first_model.reg_image_ids():
        assert np.max(np.abs(first_model.image(image_id).cam_from_world().matrix() - second_model.image(image_id).cam_from_world().matrix())) < 1e-9
    first_error = point_metrics(first_model, first, scene.references)["CP1"]["error_3d_m"]
    second_error = point_metrics(second_model, second, shifted)["CP1"]["error_3d_m"]
    assert 4.94 < float(second_error) - float(first_error) < 5.06


def test_gate_disables_blunder_observation_and_passes(tmp_path: Path) -> None:
    scene = make_scene(tmp_path); detections = clone_detections(scene.detections)
    detections["P2"]["observations"][0]["u"] += 5.0
    passed, reasons, _ = quality_gate(pycolmap.Reconstruction(scene.model_dir), detections, scene.references, SETTINGS)
    assert not detections["P2"]["observations"][0]["enabled"]
    assert detections["P2"]["enabled"]
    assert passed and reasons == []


def test_gate_fails_with_too_few_good_pass_points(tmp_path: Path) -> None:
    scene = make_scene(tmp_path); detections = clone_detections(scene.detections)
    for name in ("P1", "P2"):
        for observation in detections[name]["observations"]:
            observation["u"] += 8.0
    passed, reasons, _ = quality_gate(pycolmap.Reconstruction(scene.model_dir), detections, scene.references, SETTINGS)
    assert not passed and any("fewer than 3 good pass points" in reason for reason in reasons)
    assert not detections["P1"]["enabled"] and not detections["P2"]["enabled"]
    assert detections["P1"]["reason"] and detections["P2"]["reason"]


def test_undetected_control_point_is_reported_without_failing_gate(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    detections = clone_detections(scene.detections)
    detections["CP1"]["observations"] = []

    gate = quality_gate(pycolmap.Reconstruction(scene.model_dir), detections, scene.references, SETTINGS)
    report = build_control_point_report(detections, gate, {}, {})
    control = next(point for point in report["points"] if point["name"] == "CP1")

    assert gate[0]
    assert control["status"] == "not_found" and not control["enabled"]
    assert control["error_x_m"] is None and control["error_y_m"] is None
    assert control["error_z_m"] is None and control["error_3d_m"] is None
    assert detections["CP1"]["reason"] == "kein Target erkannt – bitte manuell setzen"


def test_undetected_pass_point_still_counts_against_minimum(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    detections = clone_detections(scene.detections)
    detections["P1"]["observations"] = []

    passed, reasons, _ = quality_gate(
        pycolmap.Reconstruction(scene.model_dir), detections, scene.references, {**SETTINGS, "min_points": 4},
    )

    assert not passed
    assert any("fewer than 4 good pass points" in reason for reason in reasons)


def test_disabled_control_point_without_triangulation_can_be_saved(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    reconstruction = pycolmap.Reconstruction(scene.model_dir)
    control = scene.detections["CP1"]
    control.update(enabled=False, disabled_by_reviewer=True, triangulated_model_xyz=[np.nan] * 3)
    observations = control["observations"][:2]
    observations[1]["image"] = "unregistered.jpg"
    control["observations"] = observations
    for item in observations:
        item.update(reprojected_u=10.0, reprojected_v=20.0, reprojection_px=0.5)

    quality_gate(reconstruction, scene.detections, scene.references, SETTINGS)
    populate_review_projections(reconstruction, scene.detections, scene.references)
    path = tmp_path / "detections.json"
    save_detections(path, scene.detections)
    saved = load_detections(path)["CP1"]
    assert saved["disabled_by_reviewer"] and saved["status"] == "disabled"
    assert saved["triangulated_model_xyz"] is None and saved["predictions"]
    assert len(saved["observations"]) == 2
    for item in saved["observations"]:
        assert {"reprojection_px", "reprojected_u", "reprojected_v"}.isdisjoint(item)
    observations[0]["reprojection_px"] = np.nan
    with pytest.raises(ValueError, match="reprojection_px must be a finite number"):
        save_detections(path, scene.detections)


def test_report_errors_and_rms_totals_are_real(tmp_path: Path) -> None:
    scene = make_scene(tmp_path); references = {name: value.copy() for name, value in scene.references.items()}; references["P3"] += [0.03, -0.04, 0.0]
    detections = clone_detections(scene.detections); gate = quality_gate(pycolmap.Reconstruction(scene.model_dir), detections, references, SETTINGS)
    report = build_control_point_report(detections, gate, {}, {})
    point = next(value for value in report["points"] if value["name"] == "P3")
    assert abs(abs(float(point["error_x_m"])) - 0.03) < 0.005 and abs(abs(float(point["error_y_m"])) - 0.04) < 0.005
    errors = [float(value["error_3d_m"]) for value in report["points"] if value["role"] == "pass"]
    assert np.isclose(report["totals"]["pass"]["rms_3d_m"], np.sqrt(np.mean(np.square(errors))), atol=1e-12)


def test_rerun_from_pristine_is_idempotent(tmp_path: Path) -> None:
    scene = make_scene(tmp_path, perturbed=True); reports = []
    for index in range(2):
        detections = clone_detections(scene.detections); result = _adjust(scene, tmp_path / f"run_{index}", detections)
        gate = quality_gate(pycolmap.Reconstruction(tmp_path / f"run_{index}"), detections, scene.references, SETTINGS)
        reports.append(build_control_point_report(detections, gate, result["intrinsics_before"], result["intrinsics"]))
    _assert_close(reports[0], reports[1])


def test_pose_priors_reach_pose_prior_adjuster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene = make_scene(tmp_path)
    reconstruction = pycolmap.Reconstruction(scene.model_dir)

    offset = np.array([1.0e7, 0.0, 0.0])
    priors = []
    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.image(image_id)
        data_id = getattr(image, "data_id", None)
        if data_id is None:
            if hasattr(pycolmap, "CorrDataId"):
                try:
                    data_id = pycolmap.CorrDataId(image.image_id)
                except TypeError:
                    data_id = pycolmap.CorrDataId(id=image.image_id)
            else:
                data_id = getattr(image, "corr_data_id", None)

        prior = pycolmap.PosePrior(
            corr_data_id=data_id,
            position=image.projection_center() + offset,
            position_covariance=np.diag([0.01 ** 2] * 3),
            coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN,
        )
        priors.append(prior)

    calls: list[tuple] = []
    real = pycolmap.create_pose_prior_bundle_adjuster

    def wrapped(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(pycolmap, "create_pose_prior_bundle_adjuster", wrapped)
    _adjust(scene, tmp_path / "with_priors", pose_priors=priors, second_pass=False)

    assert len(calls) == 1
    passed_priors = calls[0][3]
    assert len(passed_priors) == len(priors)
    for prior in passed_priors:
        assert prior.coordinate_system == pycolmap.PosePriorCoordinateSystem.CARTESIAN
        image_id = int(prior.corr_data_id.id)
        expected_centre = reconstruction.image(image_id).projection_center()
        assert np.linalg.norm(np.asarray(prior.position, dtype=float) - expected_centre) < 0.01

    monkeypatch.setattr(pycolmap, "create_pose_prior_bundle_adjuster", lambda *_args: (_ for _ in ()).throw(AssertionError("unexpected prior adjuster")))
    _adjust(scene, tmp_path / "without_priors", pose_priors=None, second_pass=False)


def test_leave_one_out_errors(tmp_path: Path) -> None:
    scene = make_scene(tmp_path, perturbed=True); references = {name: value.copy() for name, value in scene.references.items()}; references["P4"] += [0.30, 0.0, 0.0]
    detections = clone_detections(scene.detections); _adjust(scene, tmp_path / "full", detections, references)
    normal = point_metrics(pycolmap.Reconstruction(tmp_path / "full"), detections, references)["P4"]["error_3d_m"]
    errors = leave_one_out_errors(scene.model_dir, tmp_path / "loo", detections, references)
    assert errors["P4"] is not None and float(errors["P4"]) > float(normal) + 0.10


def test_gcp_height_translation_keeps_fixed_points_in_the_survey_frame(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    model = pycolmap.Reconstruction(scene.model_dir)
    shift = np.array([0.12, 0.0, -0.27])
    references = {name: xyz + shift for name, xyz in scene.references.items()}
    priors = [
        pycolmap.PosePrior(
            corr_data_id=image.data_id, coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN,
            position=image.projection_center() + shift, position_covariance=np.eye(3) * 0.05 ** 2,
        )
        for image in model.images.values()
    ]
    adjusted = tmp_path / "adjusted"
    _adjust(scene, adjusted, references=references, pose_priors=priors, prior_stddev=0.05, initial_translation=shift)
    gate = quality_gate(pycolmap.Reconstruction(adjusted), scene.detections, references, SETTINGS)
    assert gate[0], gate[1]
    assert all(point["error_3d_m"] < 0.05 for point in gate[2].values())


def _assert_close(first, second) -> None:
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first: _assert_close(first[key], second[key])
    elif isinstance(first, list):
        assert len(first) == len(second)
        for left, right in zip(first, second, strict=True): _assert_close(left, right)
    elif isinstance(first, float):
        assert np.isclose(first, second, atol=1e-9, rtol=0.0) or (np.isnan(first) and np.isnan(second))
    else: assert first == second


def test_wgs84_priors_are_converted_into_model_frame(tmp_path: Path) -> None:
    from samcloud.control_points.adjustment import pose_priors_in_model_frame
    from samcloud.control_points.georeference import enu_rotation_at_ecef
    from samcloud.pointcloud.georeference import _transform_strict, strict_transformer

    scene = make_scene(tmp_path)
    reconstruction = pycolmap.Reconstruction(scene.model_dir)

    origin_lat, origin_lon, origin_h = 47.1345, 8.7555, 953.8
    to_ecef = strict_transformer("EPSG:4979", "EPSG:4978")
    origin_x, origin_y, origin_z = _transform_strict(to_ecef, [origin_lon], [origin_lat], [origin_h])
    origin = np.array([float(origin_x[0]), float(origin_y[0]), float(origin_z[0])])
    E = enu_rotation_at_ecef(origin)

    to_wgs84 = strict_transformer("EPSG:4978", "EPSG:4979")
    priors: list[Any] = []
    camera_centres: dict[int, np.ndarray] = {}

    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.image(image_id)
        c = np.asarray(image.projection_center(), dtype=float)
        camera_centres[image_id] = c
        ecef = origin + E.T @ c
        lon, lat, h = _transform_strict(to_wgs84, [ecef[0]], [ecef[1]], [ecef[2]])

        data_id = getattr(image, "data_id", None)
        if data_id is None:
            if hasattr(pycolmap, "CorrDataId"):
                try:
                    data_id = pycolmap.CorrDataId(image.image_id)
                except TypeError:
                    data_id = pycolmap.CorrDataId(id=image.image_id)
            else:
                data_id = getattr(image, "corr_data_id", None)

        prior = pycolmap.PosePrior(
            corr_data_id=data_id,
            position=np.array([float(lat[0]), float(lon[0]), float(h[0])]),
            position_covariance=np.diag([0.01 ** 2, 0.01 ** 2, 0.03 ** 2]),
            coordinate_system=pycolmap.PosePriorCoordinateSystem.WGS84,
        )
        priors.append(prior)

    converted = pose_priors_in_model_frame(reconstruction, priors)
    assert len(converted) == len(priors)
    for prior in converted:
        assert prior.coordinate_system == pycolmap.PosePriorCoordinateSystem.CARTESIAN
        image_id = int(prior.corr_data_id.id)
        distance = float(np.linalg.norm(np.asarray(prior.position, dtype=float) - camera_centres[image_id]))
        assert distance < 0.001


def test_gcp_ba_uses_full_weight_marker_observations(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    output_dir = tmp_path / "adjusted"
    references_shifted = {
        name: (ref - np.array([0.0, 0.0, 0.15]) if scene.detections[name]["role"] == "pass" else ref.copy())
        for name, ref in scene.references.items()
    }
    _adjust(scene, output_dir, references=references_shifted, pose_priors=None)
    adjusted = pycolmap.Reconstruction(output_dir)
    metrics = point_metrics(adjusted, scene.detections, references_shifted)
    for name in ("P1", "P2", "P3", "P4"):
        assert abs(float(metrics[name]["error_z_m"])) < 0.02


def test_gate_uses_estimated_marker_position_for_pixel_error(tmp_path: Path) -> None:
    from samcloud.control_points.auto_detect import project_point

    scene = make_scene(tmp_path)
    reconstruction = pycolmap.Reconstruction(scene.model_dir)
    detections = clone_detections(scene.detections)

    shifted_pt = scene.references["P1"] + np.array([0.0, 0.0, 0.012])
    new_obs = []
    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.image(image_id)
        camera = reconstruction.camera(image.camera_id)
        uv = project_point(image, camera, shifted_pt, margin_px=0.0)
        if uv is not None:
            new_obs.append({"image": image.name, "u": float(uv[0]), "v": float(uv[1]), "enabled": True, "source": "auto"})
    detections["P1"]["observations"] = new_obs

    settings = {**SETTINGS, "max_marker_reprojection_px": 1.5}
    passed, reasons, details = quality_gate(reconstruction, detections, scene.references, settings)

    entry = detections["P1"]
    assert entry["enabled"]
    assert entry["marker_rms_px"] < 0.2
    assert abs(float(details["P1"]["error_3d_m"]) - 0.012) <= 0.002


def test_automatic_disable_is_not_treated_as_reviewer_disable(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    detections = clone_detections(scene.detections)
    detections["P1"]["enabled"] = False
    detections["P1"]["status"] = "needs_review"
    detections["P1"].pop("disabled_by_reviewer", None)

    reconstruction = pycolmap.Reconstruction(scene.model_dir)
    passed, reasons, details = quality_gate(reconstruction, detections, scene.references, SETTINGS)

    assert detections["P1"]["enabled"] is True
    assert detections["P1"]["status"] == "accepted"

    detections["P1"]["disabled_by_reviewer"] = True
    passed, reasons, details = quality_gate(reconstruction, detections, scene.references, SETTINGS)

    assert detections["P1"]["enabled"] is False
    assert detections["P1"]["status"] == "disabled"
    assert detections["P1"]["reason"] == "disabled by reviewer"


def test_totals_ignore_disabled_points_and_use_none() -> None:
    points = [
        {
            "name": "P1",
            "role": "pass",
            "enabled": True,
            "error_x_m": 0.01,
            "error_y_m": 0.0,
            "error_z_m": 0.0,
            "error_3d_m": 0.01,
        },
        {
            "name": "P2",
            "role": "pass",
            "enabled": False,
            "error_x_m": 0.5,
            "error_y_m": 0.0,
            "error_z_m": 0.0,
            "error_3d_m": 0.5,
        },
        {
            "name": "C1",
            "role": "control",
            "enabled": True,
            "error_x_m": None,
            "error_y_m": None,
            "error_z_m": None,
            "error_3d_m": None,
        },
    ]
    totals = _totals(points)

    assert totals["pass"]["count"] == 1
    assert totals["pass"]["rms_x_m"] == pytest.approx(0.01)
    assert totals["pass"]["rms_y_m"] == pytest.approx(0.0)
    assert totals["pass"]["rms_z_m"] == pytest.approx(0.0)
    assert totals["pass"]["rms_xy_m"] == pytest.approx(0.01)
    assert totals["pass"]["rms_3d_m"] == pytest.approx(0.01)

    assert totals["control"]["count"] == 0
    assert totals["control"]["rms_x_m"] is None
    assert totals["control"]["rms_y_m"] is None
    assert totals["control"]["rms_z_m"] is None
    assert totals["control"]["rms_xy_m"] is None
    assert totals["control"]["rms_3d_m"] is None
    assert totals["control"]["mean_reprojection_px"] is None




def _triangulated(scene, detections):
    from samcloud.control_points.auto_detect import triangulate_observations
    reconstruction = pycolmap.Reconstruction(scene.model_dir)
    for entry in detections.values():
        entry["triangulated_model_xyz"] = triangulate_observations(reconstruction, entry["observations"])[0].tolist()
    return detections


@pytest.mark.parametrize("rtk", [True, False])
@pytest.mark.parametrize("bias", [0.3, 2.0, 30.0])
def test_constant_survey_height_bias_is_detected_and_corrected(tmp_path: Path, bias: float, rtk: bool) -> None:
    from samcloud.engine.pipeline import _height_datum

    scene = make_scene(tmp_path)
    # Survey heights entered in another height system: every surveyed target is `bias` metres higher.
    survey = {name: xyz + [0.0, 0.0, bias] for name, xyz in scene.references.items()}
    detections = _triangulated(scene, clone_detections(scene.detections))
    datum = _height_datum(detections, survey, np.eye(3), rtk=rtk)
    assert datum["height_offset_m"] == pytest.approx(-bias, abs=0.01)
    assert not datum["outliers"] and "konstant" in datum["message"] and f"{bias:+.2f} m" in datum["message"]

    model = pycolmap.Reconstruction(scene.model_dir)
    stddev = 0.05 if rtk else 5.0
    priors = [
        pycolmap.PosePrior(
            corr_data_id=image.data_id, coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN,
            position=image.projection_center() + np.array([0.0, 0.0, -datum["height_offset_m"]]),
            position_covariance=np.eye(3) * stddev ** 2,
        )
        for image in model.images.values()
    ]
    initial_translation = -np.asarray(datum["offset_enu_m"])
    _adjust(scene, tmp_path / "adjusted", detections=detections, references=survey,
            pose_priors=priors, prior_stddev=stddev, initial_translation=initial_translation)
    gate = quality_gate(pycolmap.Reconstruction(tmp_path / "adjusted"), detections, survey, SETTINGS)
    assert gate[0], gate[1]
    assert all(abs(float(gate[2][name]["error_z_m"])) < 0.02 for name in ("P1", "P2", "P3", "P4"))


@pytest.mark.parametrize("rtk, blunder", [(True, 0.5), (False, 4.0)])
def test_single_wrong_survey_point_is_an_outlier_not_a_failed_run(tmp_path: Path, rtk: bool, blunder: float) -> None:
    from samcloud.engine.pipeline import _height_datum

    scene = make_scene(tmp_path)
    survey = {name: xyz + [0.0, 0.0, 2.0] for name, xyz in scene.references.items()}
    survey["P3"] = survey["P3"] + [0.0, 0.0, blunder]  # typo in one height
    detections = _triangulated(scene, clone_detections(scene.detections))
    datum = _height_datum(detections, survey, np.eye(3), rtk=rtk)
    assert list(datum["outliers"]) == ["P3"] and datum["height_offset_m"] == pytest.approx(-2.0, abs=0.01)
    assert not detections["P3"]["enabled"] and "Ausreisser" in detections["P3"]["reason"]

    _adjust(scene, tmp_path / "adjusted", detections=detections, references=survey, initial_translation=np.array([0.0, 0.0, 2.0]))
    passed, reasons, _ = quality_gate(pycolmap.Reconstruction(tmp_path / "adjusted"), detections, survey, SETTINGS)
    assert passed, reasons
    assert not detections["P3"]["enabled"] and detections["P3"]["status"] == "needs_review"


def test_missing_round_sticker_does_not_fail_the_gate(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    detections = clone_detections(scene.detections)
    detections["P4"]["observations"] = []  # round sticker: the cross detector finds nothing
    passed, reasons, _ = quality_gate(pycolmap.Reconstruction(scene.model_dir), detections, scene.references, SETTINGS)
    report = build_control_point_report(detections, (passed, reasons, _), {}, {})
    sticker = next(point for point in report["points"] if point["name"] == "P4")
    assert passed, reasons
    assert sticker["status"] == "not_found" and not sticker["enabled"]


@pytest.mark.parametrize("secondary", ["none", "circle"])
def test_secondary_target_type_is_searched_only_where_crosses_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, secondary: str,
) -> None:
    from samcloud.control_points import auto_detect

    scene = make_scene(tmp_path)
    calls = []

    def detect_stage(_paths, predictions, *, radius_override, target_type, settings, existing=None):
        calls.append((target_type, radius_override, sorted(predictions)))
        found = {name: [dict(item) for item in scene.detections[name]["observations"]]
                 if (target_type == "cross") == (name != "P4") else [] for name in predictions}
        return found, {"windows_searched": len(predictions)}

    monkeypatch.setattr(auto_detect, "detect_stage", detect_stage)
    settings = {"detection": {"target_type": "cross", "secondary_target_type": secondary}, "stage2_radius_px": 25}
    roles = {name: entry["role"] for name, entry in scene.detections.items()}
    results, statistics = auto_detect.automatic_detection(
        pycolmap.Reconstruction(scene.model_dir), scene.references, roles, {}, settings, 0.03, 0.05,
    )
    names = sorted(scene.references)
    if secondary == "none":
        assert calls == [("cross", None, names), ("cross", 25.0, names)]
        assert results["P4"]["status"] == "not_found"
    else:
        assert calls == [("cross", None, names), ("cross", 25.0, names), ("circle", 25.0, ["P4"])]
        assert results["P4"]["status"] == "accepted" and statistics["secondary_windows_searched"] == 1


def test_wide_stage_one_windows_are_limited_to_the_most_central_views(tmp_path: Path) -> None:
    from samcloud.control_points.auto_detect import PredictedObservation, _central_large_windows

    scene = make_scene(tmp_path)
    reconstruction = pycolmap.Reconstruction(scene.model_dir)
    names = [reconstruction.image(image_id).name for image_id in reconstruction.reg_image_ids()]
    wide = [PredictedObservation(name, 1000.0 + 50 * index, 750.0, 300.0) for index, name in enumerate(names)]
    kept = _central_large_windows(reconstruction, wide)
    assert [item.image for item in kept] == names[:10]
    narrow = [PredictedObservation(item.image, item.u, item.v, 40.0) for item in wide]
    assert _central_large_windows(reconstruction, narrow) == narrow


def test_detections_inconsistent_with_the_triangulated_target_are_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.control_points import auto_detect

    scene = make_scene(tmp_path)

    def detect_stage(_paths, predictions, *, radius_override, target_type, settings, existing=None):
        found = {name: [dict(item) for item in scene.detections[name]["observations"]] for name in predictions}
        found["P1"][0]["u"] += 40.0  # false blob in one image
        return found, {}

    monkeypatch.setattr(auto_detect, "detect_stage", detect_stage)
    roles = {name: entry["role"] for name, entry in scene.detections.items()}
    results, _ = auto_detect.automatic_detection(
        pycolmap.Reconstruction(scene.model_dir), scene.references, roles, {}, {}, 0.03, 0.05,
    )
    flags = [item["enabled"] for item in results["P1"]["observations"]]
    assert flags[0] is False and all(flags[1:])


def test_reviewer_marked_point_overrides_the_automatic_outlier_mark(tmp_path: Path) -> None:
    scene = make_scene(tmp_path)
    detections = clone_detections(scene.detections)
    detections["P2"]["outlier_reason"] = "Ausreisser: test"
    quality_gate(pycolmap.Reconstruction(scene.model_dir), detections, scene.references, SETTINGS)
    assert not detections["P2"]["enabled"] and detections["P2"]["reason"] == "Ausreisser: test"

    detections["P2"]["observations"][0]["source"] = "manual"  # reviewer corrected the point in the review UI
    passed, reasons, _ = quality_gate(pycolmap.Reconstruction(scene.model_dir), detections, scene.references, SETTINGS)
    assert passed, reasons
    assert detections["P2"]["enabled"] and "outlier_reason" not in detections["P2"]


@pytest.mark.parametrize("centre", [(150.0, 120.0), (14.0, 120.0)])  # inside, and cut by the left image edge
def test_local_bowtie_masks_match_full_window_masks(monkeypatch: pytest.MonkeyPatch, centre) -> None:
    import cv2
    from samcloud.control_points import targets

    image = np.full((240, 300), 70, np.uint8)
    cx, cy = centre
    for sign in (1, -1):
        triangle = np.array([[cx, cy], [cx + sign * 14, cy - 9], [cx + sign * 14, cy + 9]], dtype=np.float32)
        cv2.fillPoly(image, [np.round(triangle * 16).astype(np.int32)], 230, cv2.LINE_AA, shift=4)
    image = cv2.GaussianBlur(image, (0, 0), 0.7)
    settings = targets.DetectionSettings(min_contrast=40, min_score=0.5)

    def run():
        return [(item.u, item.v, item.score) for item in targets._detect_window(image, centre, 60, "cross", max_results=20, settings=settings)]

    local = run()
    monkeypatch.setattr(targets, "_MASK_PAD", 10 ** 6)  # box = whole window: the former full-size masks
    assert local and local == run()
    assert np.hypot(local[0][0] - cx - 0.5, local[0][1] - cy - 0.5) < 1.5 or centre[0] < 20


@pytest.mark.parametrize("seeded", [True, False])
def test_empty_wide_stage_uses_checkpoint_positions_for_the_correction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seeded: bool,
) -> None:
    from samcloud.control_points import auto_detect

    scene = make_scene(tmp_path)
    reconstruction = pycolmap.Reconstruction(scene.model_dir)
    true_uv = {
        name: {item["image"]: (item["u"], item["v"]) for item in entry["observations"]}
        for name, entry in scene.detections.items()
    }

    def detect_stage(_paths, predictions, *, radius_override, target_type, settings, existing=None):
        if radius_override is None:
            return {name: [] for name in predictions}, {}  # wide windows find nothing
        found = {}
        for name, items in predictions.items():
            found[name] = [
                {"image": item.image, "u": true_uv[name][item.image][0], "v": true_uv[name][item.image][1],
                 "score": 1.0, "source": "auto", "enabled": True}
                for item in items if item.image in true_uv[name]
                and np.hypot(item.u - true_uv[name][item.image][0], item.v - true_uv[name][item.image][1]) <= radius_override
            ]
        return found, {}

    monkeypatch.setattr(auto_detect, "detect_stage", detect_stage)
    shifted = {name: xyz + np.array([20.0, -15.0, 10.0]) for name, xyz in scene.references.items()}  # wrong GPS frame
    seeds = {name: scene.references[name] for name in list(scene.references)[:4]} if seeded else None
    roles = {name: entry["role"] for name, entry in scene.detections.items()}
    results, statistics = auto_detect.automatic_detection(
        reconstruction, shifted, roles, {}, {"stage2_radius_px": 25}, 3.0, 5.0, seed_triangulations=seeds,
    )
    found = [name for name, entry in results.items() if entry["triangulated_model_xyz"] is not None]
    if seeded:
        assert statistics["seeded_correction_points"] == 4
        assert sorted(found) == sorted(scene.references)
        for name in found:
            assert np.linalg.norm(np.asarray(results[name]["triangulated_model_xyz"]) - scene.references[name]) < 0.05
    else:
        assert found == [] and "seeded_correction_points" not in statistics


def test_checkpoint_helmert_recovers_a_tilted_gps_model_and_the_adjustment_passes(tmp_path: Path) -> None:
    from scipy.spatial.transform import Rotation

    from samcloud.control_points.adjustment import robust_helmert

    scene = make_scene(tmp_path)
    # GPS-only model: survey frame scaled 1.2 %, tilted 1.5 deg, shifted 3/-2/-111 m.
    scale, rotation = 1.012, Rotation.from_euler("xyz", [1.5, -0.8, 2.0], degrees=True).as_matrix()
    translation = np.array([3.0, -2.0, -111.0])
    gps_model = tmp_path / "gps_model"
    gps_model.mkdir()
    reconstruction = pycolmap.Reconstruction(scene.model_dir)
    reconstruction.transform(pycolmap.Sim3d(np.column_stack((scale * rotation, translation))))
    reconstruction.write(gps_model)
    seeds = {name: scale * rotation @ xyz + translation for name, xyz in scene.references.items()}
    seeds["P4"] = seeds["P4"] + [4.0, 0.0, 0.0]  # misdetected checkpoint

    helmert = robust_helmert(seeds, scene.references)

    assert helmert["outliers"] == ["P4"] and len(helmert["inliers"]) == 5 and helmert["rms_m"] < 1e-6
    assert helmert["scale"] == pytest.approx(1 / scale)
    np.testing.assert_allclose(helmert["matrix"][:, :3], (rotation / scale).T, atol=1e-9)
    detections = clone_detections(scene.detections)
    run_gcp_bundle_adjustment(gps_model, tmp_path / "adjusted", detections, scene.references, initial_translation=helmert["matrix"])
    passed, reasons, _ = quality_gate(pycolmap.Reconstruction(tmp_path / "adjusted"), detections, scene.references, SETTINGS)
    assert passed, reasons


def test_helmert_needs_three_agreeing_points() -> None:
    from samcloud.control_points.adjustment import robust_helmert

    target = {"A": np.zeros(3), "B": np.array([10.0, 0, 0]), "C": np.array([0, 10.0, 0])}
    assert robust_helmert({"A": np.zeros(3), "B": np.array([10.0, 0, 0])}, target) is None
    assert robust_helmert({name: xyz + 100.0 for name, xyz in target.items()}, target)["inliers"] == ["A", "B", "C"]


def test_helmert_start_needs_enough_non_collinear_inliers() -> None:
    from samcloud.control_points.adjustment import helmert_start_usable

    line = np.array([[0.0, 0.0], [40.0, 1.0], [80.0, -1.0], [120.0, 0.5]])
    spread = np.array([[0.0, 0.0], [40.0, 30.0], [80.0, -10.0], [10.0, 50.0]])
    four = {"inliers": ["A", "B", "C", "D"]}
    assert helmert_start_usable(four, 4, spread)[0]
    assert not helmert_start_usable(four, 4, line)[0]  # collinear: rotation about the line is free
    assert not helmert_start_usable({"inliers": ["A", "B", "C"]}, 3, spread[:3])[0]  # three inliers only
    assert not helmert_start_usable(four, 10, spread)[0]  # fewer than half of ten plausible checkpoints
    assert not helmert_start_usable(None, 2, spread)[0]


def test_v6_like_helmert_falls_back_to_the_height_start() -> None:
    from samcloud.control_points.adjustment import helmert_start_usable

    # Drone v6 (LV95 E/N): 3 of 6 plausible checkpoints were inliers, lying along one street.
    inliers = np.array([[2685293.431, 1248546.656], [2685070.256, 1248531.648], [2685147.054, 1248546.284]])
    usable, reason = helmert_start_usable({"inliers": ["PP01", "PP09", "PP12"]}, 6, inliers)
    assert not usable and "needed" in reason
    usable, reason = helmert_start_usable({"inliers": ["PP01", "PP09", "PP12", "X"]}, 4, np.vstack([inliers, [2685200.0, 1248540.0]]))
    assert not usable and "collinear" in reason
