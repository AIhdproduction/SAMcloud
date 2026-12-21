# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scale estimate of unreferenced projects without evidence: camera height + object sizes, agreement rule, integration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from samcloud.core import scale_estimate as se
from samcloud.core.metric_scale import metric_scale_decision
from samcloud.drone.contracts import LocalFrame, frame_metadata
from samcloud.drone.frames import unreferenced_frame
from samcloud.engine.class_refine.stage import class_names
from samcloud.engine.ply_io import write_classified_ply

pycolmap = pytest.importorskip("pycolmap")
OUT = class_names("outdoor")


def _hint(name: str, value: float) -> se.Hint:
    return se.Hint(name, value * 1.75, value, value * 0.9, value * 1.1)


# --------------------------------------------------------------------------------------------- agreement rule
def test_two_agreeing_hints_are_enough_and_the_median_wins():
    r = se.combine([_hint("camera height", 0.40), _hint("automobile length", 0.43), _hint("automobile height", 0.80)])
    assert r["status"] == "estimated" and r["units_per_metre"] == pytest.approx(0.415)
    assert r["scale_source"] == "estimated (camera height + objects)" and r["outliers"] == ["automobile height"]
    assert r["relative_uncertainty"] >= 0.09 and r["used"] == ["camera height", "automobile length"]


def test_a_spread_beyond_fifteen_percent_is_unknown():
    assert se.combine([_hint("camera height", 0.40), _hint("automobile length", 0.50)])["status"] == "unknown"   # 25 % apart
    assert se.combine([_hint("camera height", 0.40), _hint("automobile length", 0.44)])["status"] == "estimated"  # 10 % apart


def test_contradicting_groups_or_a_single_hint_are_unknown():
    split = se.combine([_hint("camera height", 0.4), _hint("automobile length", 0.41), _hint("door height", 1.0), _hint("storey height", 1.05)])
    # length and height of one automobile are one source: camera 0.4 against one car at 1.0 is no 2:1 majority
    assert se.combine([_hint("camera height", 0.4), _hint("automobile length", 1.0), _hint("automobile height", 1.02)])["status"] == "unknown"
    assert split["status"] == "unknown" and "contradicting" in split["reason"]
    assert se.combine([_hint("camera height", 0.4), _hint("automobile length", 0.8), _hint("door height", 1.6)])["status"] == "unknown"
    assert se.combine([_hint("camera height", 0.4)])["status"] == "unknown"
    assert se.combine([])["status"] == "unknown"


# --------------------------------------------------------------------------------------------- synthetic project
def _project(tmp_path: Path, k: float, *, car_scale: float | None = None, camera_scale: float | None = None) -> Path:
    """Outdoor project whose cloud unit is 1/k metre: ground, one automobile (4.5 x 1.8 x 1.5 m) and cameras 1.75 m high.

    ``car_scale`` / ``camera_scale`` let one hint disagree with the true scale."""
    rng = np.random.default_rng(4)
    project = tmp_path / "p"
    (project / "reports").mkdir(parents=True)
    (project / "products" / "classified").mkdir(parents=True)
    (project / "reports" / "gravity_alignment.json").write_text("{}", encoding="utf-8")
    (project / "project.samcloud.yml").write_text("settings:\n  classification:\n    class_set: outdoor\n", encoding="utf-8")
    gx, gy = np.meshgrid(np.arange(-30, 30, 0.4), np.arange(-20, 20, 0.4))
    ground = np.column_stack((gx.ravel(), gy.ravel(), rng.normal(0, 0.01, gx.size))) * k
    ck = k if car_scale is None else car_scale
    faces = rng.uniform(0, 1, (6000, 3)) * [4.5, 1.8, 1.5]
    side = rng.integers(0, 3, 6000)
    faces[np.arange(6000), side] = rng.choice([0.0, 1.0], 6000) * [4.5, 1.8, 1.5][0] * (side == 0) + \
        rng.choice([0.0, 1.0], 6000) * 1.8 * (side == 1) + rng.choice([0.0, 1.0], 6000) * 1.5 * (side == 2)
    car = (faces + [8.0, 6.0, 0.0]) * ck
    xyz = np.vstack((ground, car)).astype(np.float32)
    classes = np.r_[np.full(len(ground), OUT.index("ground")), np.full(len(car), OUT.index("vehicle"))].astype(np.uint8)
    write_classified_ply(project / "products" / "classified" / "classified.ply", xyz, np.full((len(xyz), 3), 90, np.uint8), classes)
    text = project / "txt"
    text.mkdir()
    (text / "cameras.txt").write_text("1 SIMPLE_PINHOLE 100 100 100 50 50\n")
    hk = k if camera_scale is None else camera_scale
    centres = np.column_stack((np.linspace(-12, 12, 20) * k, np.full(20, -4.0) * k, np.full(20, 1.75) * hk))
    (text / "images.txt").write_text("".join(f"{i + 1} 1 0 0 0 {-c[0]} {-c[1]} {-c[2]} 1 i{i}.jpg\n\n" for i, c in enumerate(centres)))
    (text / "points3D.txt").write_text("1 1 1 1 1 2 3 0.5\n")
    model = project / "products" / "sparse" / "0"
    model.mkdir(parents=True)
    pycolmap.Reconstruction(str(text)).write_binary(str(model))
    (project / "products" / "sparse" / "final_model.txt").write_text("0\n", encoding="utf-8")
    return project


@pytest.mark.parametrize("k", [0.4, 1.0, 2.5])
def test_known_scale_is_found_from_camera_height_and_the_automobile(tmp_path, k):
    result = se.estimate_scale(_project(tmp_path, k))
    assert result["status"] == "estimated", result
    assert result["units_per_metre"] == pytest.approx(k, rel=0.10)
    assert {"camera height", "automobile length", "automobile height"} <= set(result["used"])


def test_contradicting_object_and_camera_sizes_give_unknown(tmp_path):
    result = se.estimate_scale(_project(tmp_path, 0.4, car_scale=1.0))     # camera says 0.4, the car says 1.0
    assert result["status"] == "unknown" and len(result["hints"]) == 3


def test_not_levelled_or_without_cloud_is_unavailable(tmp_path):
    project = _project(tmp_path, 0.4)
    (project / "reports" / "gravity_alignment.json").unlink()
    assert se.estimate_scale(project)["status"] == "unavailable"


# --------------------------------------------------------------------------------------------- integration
def test_estimate_feeds_the_scale_decision_and_the_frame_but_real_evidence_wins(tmp_path):
    project = _project(tmp_path, 0.4)
    assert not metric_scale_decision(project, use_evidence=True).known_scale            # nothing cached yet
    result = se.ensure_estimate(project)
    assert result["status"] == "estimated" and (project / se.ESTIMATE_FILE).is_file()
    assert not metric_scale_decision(project, use_evidence=True).known_scale             # default: estimates are never used
    decision = metric_scale_decision(project, use_evidence=True, with_estimate=True)
    assert decision.estimated and decision.source == "estimated" and decision.units_per_metre == pytest.approx(0.4, rel=0.1)
    assert decision.known_scale and decision.relative_uncertainty >= 0.09
    frame = unreferenced_frame(project)
    assert frame.scale_estimated and frame.units_per_metre == pytest.approx(0.4, rel=0.1) and frame.scale_source.startswith("ESTIMATED")
    meta = frame_metadata(frame)
    assert meta["scale_estimated"] is True and meta["scale_uncertainty"] >= 0.09 and "ESTIMATED" in meta["scale_source"]
    assert "scale_estimated" not in frame_metadata(LocalFrame((0, 0, 0), epsg=None, units_per_metre=2.0))
    assert not metric_scale_decision(project, use_evidence=True, with_estimate=False).known_scale
    (project / "project.samcloud.yml").write_text("settings:\n  scale:\n    units_per_metre: 0.5\n", encoding="utf-8")
    real = metric_scale_decision(project, use_evidence=True, with_estimate=True)
    assert real.source == "project_setting" and not real.estimated and real.units_per_metre == 0.5   # a setting beats the estimate
    assert se.ensure_estimate(project, force=True) is None                                # and nothing is estimated beside evidence


def test_a_changed_model_invalidates_the_cached_estimate(tmp_path):
    project = _project(tmp_path, 0.4)
    se.ensure_estimate(project)
    assert se.load_estimate(project) is not None
    (project / "products" / "sparse" / "final_model.txt").write_text("0 \n\n", encoding="utf-8")
    assert se.load_estimate(project) is None and not metric_scale_decision(project, use_evidence=True, with_estimate=True).known_scale


def test_georeferenced_projects_are_never_estimated(tmp_path):
    project = _project(tmp_path, 0.4)
    (project / "products" / "gps_ref.txt").write_text("a 47.0 8.0 400\n", encoding="utf-8")
    assert se.ensure_estimate(project) is None and not (project / se.ESTIMATE_FILE).exists()


def test_environment_load_cuts_with_an_estimated_scale_and_reports_it(tmp_path):
    from samcloud.drone import perimeter
    from samcloud.drone.contracts import load_drone_config

    project = _project(tmp_path, 0.4)
    se.ensure_estimate(project)
    frame = unreferenced_frame(project)
    poly, info = perimeter.processing_boundary(project, frame, load_drone_config())
    assert poly is not None and info["scale_estimated"] is True and info["scale_source"] == "estimated"
    # the cameras span 24 m x 0 m: hull + 10 m buffer in metres, i.e. 24 + 20 m long (frame divides by units)
    assert poly.bounds[2] - poly.bounds[0] == pytest.approx(44.0, abs=1.0)
    unknown = _project(tmp_path / "u", 0.4, car_scale=1.0)
    se.ensure_estimate(unknown)
    assert perimeter.processing_boundary(unknown, unreferenced_frame(unknown), load_drone_config())[0] is None


# --------------------------------------------------------------------------------------------- indoor and other consumers
def test_indoor_projects_get_no_estimate_and_their_plan_scale_is_unchanged(tmp_path):
    from samcloud.core.metric_scale import plan_scale

    project = _project(tmp_path, 0.4)
    se.ensure_estimate(project)                                                           # a valid cache exists ...
    assert se.load_estimate(project)["status"] == "estimated"
    (project / "project.samcloud.yml").write_text("settings:\n  classification:\n    class_set: indoor\n", encoding="utf-8")
    assert se.ensure_estimate(project, force=True) is None                               # ... but none is produced for indoor
    default = metric_scale_decision(project)                                              # plans / reports use the default call
    assert not default.known_scale and not default.estimated and default.units_per_metre is None
    scale = plan_scale(default, storey_height_local=5.0, nominal_storey_height_m=2.5)
    assert scale.scale_source == "storey_height" and scale.units_per_metre == pytest.approx(2.0)   # storey heuristic, not 0.4


def test_report_density_uses_an_estimate_only_flagged(tmp_path):
    from samcloud.report import run_metrics_writer as writer

    project = _project(tmp_path, 0.4)
    ply = project / "products" / "classified" / "classified.ply"
    se.ensure_estimate(project)
    flagged = writer.project_density(ply, project, 0.8)
    assert flagged["scale_estimated"] is True and flagged["scale_uncertainty"] >= 0.09
    assert not writer.is_metric(project)                                                  # is_metric never counts an estimate
    # ground 60 x 40 m (+ car) in metres: the area follows the estimated scale, not the cloud units
    assert flagged["area_m2"] == pytest.approx(60 * 40, rel=0.25)
    (project / "project.samcloud.yml").write_text("settings:\n  scale:\n    units_per_metre: 0.4\n", encoding="utf-8")
    measured = writer.project_density(ply, project, 0.8)
    assert "scale_estimated" not in measured                                              # a setting is no estimate


def test_lines3d_units_are_flagged_when_estimated(tmp_path):
    from samcloud.lines3d.run import resolve_units

    project = _project(tmp_path, 0.4)
    assert resolve_units(project, "auto", None, None, "outdoor", None)[1]["source"] == "assumed"
    se.ensure_estimate(project)
    units, info = resolve_units(project, "auto", None, None, "outdoor", None)
    assert units == pytest.approx(0.4, rel=0.1) and info["scale_estimated"] is True and info["source"] == "estimated"
