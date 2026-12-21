# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pre-GCP checkpoints with a large constant height offset (other height system, drone altitude without RTK)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pycolmap
import pytest
from test_drone_checkpoints import OFFSET, _Image, _pose, _Reconstruction, _render

from samcloud.drone import checkpoints as cp
from samcloud.engine import pipeline

TARGETS = {
    "A": (0.0, 0.0, 0.0), "B": (3.1, 1.7, 0.0), "C": (-2.9, 1.3, 0.0),
    "D": (0.2, -2.6, 0.0), "E": (2.8, -2.0, 0.0), "F": (-2.6, -2.2, 0.0),
}
SURVEY_ABOVE_MODEL_M = 111.0  # survey heights 111 m above the GPS-placed model


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    directory = tmp_path_factory.mktemp("bias_scene")
    camera = pycolmap.Camera.create_from_model_name(1, "OPENCV", 1500, 1600, 1200)
    camera.params = [1500.0, 1500.0, 800.0, 600.0, -0.05, 0.0, 0.0, 0.0]
    images, paths = [], {}
    for index, centre in enumerate([(-3.0, -2.5, 11.0), (3.5, -3.0, 10.5), (3.0, 3.5, 11.5), (-3.5, 3.0, 10.0)]):
        pose = _pose(np.array(centre), [0.3, 0.2, 0.0])
        name = f"cam{index}.png"
        cv2.imwrite(str(directory / name), _render(camera, pose, list(TARGETS.values()), index))
        images.append(_Image(name, 1, pose))
        paths[name] = directory / name
    return _Reconstruction(images, {1: camera}), paths


def _evaluate(scene, survey, *, height_offset_m, **kwargs):
    reconstruction, paths = scene
    shift = np.array([0.0, 0.0, height_offset_m])
    # Predictions are moved onto the model ground (pipeline prediction_shift); measurements are not.
    return cp.evaluate_checkpoints_model(
        reconstruction, survey, paths,
        to_model=lambda xyz: xyz - OFFSET - shift, from_model=lambda xyz: xyz + OFFSET, **kwargs,
    )


def _survey(names, height_offset_m, extra=None):
    survey = {n: np.array(TARGETS[n]) + OFFSET + [0.0, 0.0, height_offset_m] for n in names}
    for name, delta in (extra or {}).items():
        survey[name] = survey[name] + np.asarray(delta, dtype=float)
    return survey


def test_constant_offset_is_removed_misdetection_flagged_and_height_corrected(scene, tmp_path):
    # F's surveyed position is 0.8 m off: its target is still found, but deviates from the common offset.
    survey = _survey(TARGETS, SURVEY_ABOVE_MODEL_M, {"F": (0.8, 0.0, 0.0)})
    result = _evaluate(scene, survey, height_offset_m=SURVEY_ABOVE_MODEL_M, max_plausible_m=0.5)
    by_name = {p["name"]: p for p in result["points"]}

    assert result["height_bias"]["height_bias_m"] == pytest.approx(-SURVEY_ABOVE_MODEL_M, abs=0.05)
    assert [by_name[n]["status"] for n in "ABCDE"] == ["ok"] * 5
    assert all(abs(by_name[n]["dH_residual"]) < 0.05 for n in "ABCDE")
    assert by_name["F"]["status"] == "implausible" and "Höhenversatzes" in by_name["F"]["reason"]
    assert "Gemeinsamer Höhenversatz" in cp.render_markdown(result, "pre_gcp")

    report = tmp_path / "checkpoints_pre_gcp.json"
    report.write_text(json.dumps(result), encoding="utf-8")
    correction = pipeline._quick_height_correction(report)
    assert correction is not None
    assert correction["height_offset_m"] == pytest.approx(SURVEY_ABOVE_MODEL_M, abs=0.05)
    assert sorted(point["name"] for point in correction["points"]) == list("ABCDE")

    products = tmp_path / "project" / "products"
    products.mkdir(parents=True)
    (products / "georeference.json").write_text(json.dumps(
        {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0]},
    ), encoding="utf-8")
    assert pipeline._apply_quick_height_correction(tmp_path / "project", correction)
    applied = json.loads((products / "georeference.json").read_text(encoding="utf-8"))
    assert applied["height_offset_m"] == pytest.approx(SURVEY_ABOVE_MODEL_M, abs=0.05)


def test_small_offset_keeps_the_plain_check_and_rtk_spread(scene, tmp_path):
    # A +0.29 m survey offset (RTK case) stays below the plausibility limit: no bias step, 5 cm spread rule.
    result = _evaluate(scene, _survey("ABC", 0.29), height_offset_m=0.0)
    assert "height_bias" not in result
    assert [p["status"] for p in result["points"]] == ["ok"] * 3
    assert all(p["dH"] == pytest.approx(-0.29, abs=0.02) for p in result["points"])
    report = tmp_path / "checkpoints_pre_gcp.json"
    report.write_text(json.dumps(result), encoding="utf-8")
    assert pipeline._quick_height_correction(report)["height_offset_m"] == pytest.approx(0.29, abs=0.02)


def test_fewer_than_three_points_get_no_bias(scene, tmp_path, capsys):
    result = _evaluate(scene, _survey("AB", SURVEY_ABOVE_MODEL_M), height_offset_m=SURVEY_ABOVE_MODEL_M)
    assert "height_bias" not in result
    assert [p["status"] for p in result["points"]] == ["implausible"] * 2
    report = tmp_path / "checkpoints_pre_gcp.json"
    report.write_text(json.dumps(result), encoding="utf-8")
    assert pipeline._quick_height_correction(report) is None
    assert "at least 3 successful checkpoints" in capsys.readouterr().out


@pytest.mark.parametrize("values, expected", [
    ([-111.0, -111.2, -110.9, -111.1, -104.0], -111.0),  # one outlier does not move the median of the agreeing points
    ([-111.0, -105.0, -99.0], None),  # no three points agree
    ([0.3, 0.29, 0.31], None),  # within the plausibility limit: left to the plain check
])
def test_common_height_bias(values, expected):
    points = [{"name": f"P{index}", "status": "ok", "dH": value} for index, value in enumerate(values)]
    bias = cp.common_height_bias(points, max_plausible_m=1.0, tolerance_m=0.5)
    assert (bias is None) if expected is None else bias["height_bias_m"] == pytest.approx(expected, abs=0.051)
