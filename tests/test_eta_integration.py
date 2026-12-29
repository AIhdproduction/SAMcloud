# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Integration tests for pipeline ETA estimation and progress tracking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from samcloud.app.pages import home
from samcloud.core.configuration import load_global_config
from samcloud.engine import pipeline
from samcloud.engine.eta import ProgressEstimator, RateStore
from samcloud.engine.pipeline import ProgressTracker


def test_progress_tracker_writes_eta_snapshot(tmp_path: Path) -> None:
    progress_file = tmp_path / "p.json"
    estimator = ProgressEstimator(
        [("mapping", 10), ("classification", 10)],
        RateStore(None),
    )
    tracker = ProgressTracker(progress_file, estimator)
    tracker.begin("mapping")
    tracker.feed_line("Registering image #3 (num_reg_frames=5)")
    tracker.write(force=True)

    assert progress_file.is_file()
    data = json.loads(progress_file.read_text(encoding="utf-8"))
    assert data["stage_key"] == "mapping"
    assert data["stage_percent"] == 50.0
    assert data["eta_seconds"] > 0
    assert len(data["stages"]) == 2
    for stage in data["stages"]:
        assert "expected_seconds" in stage
        assert stage["expected_seconds"] is not None


def test_a_locked_progress_file_never_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    progress_file = tmp_path / "p.json"
    rates = RateStore(tmp_path / "rates.json")
    tracker = ProgressTracker(progress_file, ProgressEstimator([("mapping", 10)], rates))
    tracker.begin("mapping")
    before = progress_file.read_text(encoding="utf-8")

    def locked(*_args, **_options):
        raise PermissionError("locked")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline.os, "replace", locked)
        patch.setattr(rates, "save", locked)
        tracker.finish()
        assert progress_file.read_text(encoding="utf-8") == before  # the old file stays complete
        patch.setattr(Path, "write_text", locked)
        tracker.update(50, "Next")

    replace, calls = pipeline.os.replace, []

    def locked_once(*args):
        calls.append(1)
        return locked() if len(calls) == 1 else replace(*args)

    monkeypatch.setattr(pipeline.os, "replace", locked_once)
    tracker.update(100, "Complete")
    assert json.loads(progress_file.read_text(encoding="utf-8"))["percent"] == 100


def test_run_streams_lines_to_tracker(tmp_path: Path) -> None:
    tracker = ProgressTracker(
        tmp_path / "p.json",
        ProgressEstimator([("dense_fusion", 4)], RateStore(None)),
    )
    tracker.begin("dense_fusion")
    try:
        pipeline._ACTIVE_PROGRESS = tracker
        pipeline.run([sys.executable, "-c", "print('Fusing image [2/4] with index 1')"])
        assert tracker.estimator is not None
        assert tracker.estimator.current is not None
        assert tracker.estimator.current.done_fraction == 0.5
    finally:
        pipeline._ACTIVE_PROGRESS = None


def test_build_estimator_plan_for_automatic_full_run() -> None:
    args = argparse.Namespace(
        control_points_mode="automatic",
        stop_after_alignment=False,
        geometry_refinement="1",
    )
    colmap_config = load_global_config("colmap.yml")
    estimator = pipeline._build_estimator(args, 291, colmap_config, resume=False)
    expected_full = [
        "feature_extraction",
        "matching",
        "mapping",
        "tiepoint_filtering",
        "control_points",
        "undistortion",
        "dense_stereo",
        "dense_fusion",
        "classification",
        "photo_masks",
        "point_cleaning",
        "geometry_refinement",
    ]
    assert [name for name, _ in estimator.plan] == expected_full

    estimator_resumed = pipeline._build_estimator(args, 291, colmap_config, resume=True)
    expected_resumed = [
        "control_points",
        "undistortion",
        "dense_stereo",
        "dense_fusion",
        "classification",
        "photo_masks",
        "point_cleaning",
        "geometry_refinement",
    ]
    assert [name for name, _ in estimator_resumed.plan] == expected_resumed


def test_phase_percent_uses_weighted_stages() -> None:
    progress = {
        "stages": [
            {"key": "undistortion", "status": "done", "percent": 100, "expected_seconds": 10},
            {"key": "dense_stereo", "status": "running", "percent": 50, "expected_seconds": 90},
            {"key": "dense_fusion", "status": "pending", "percent": 0, "expected_seconds": 0},
        ],
    }
    assert home._phase_percent("dense_cloud", {}, progress) == pytest.approx((100 * 10 + 50 * 90 + 0 * 1) / 101)


def test_tracker_finish_persists_learned_rates(tmp_path: Path) -> None:
    rates_file = tmp_path / "rates.json"
    rates = RateStore(rates_file)
    clock = [0.0]
    estimator = ProgressEstimator(
        [("mapping", 10)],
        rates,
        clock=lambda: clock[0],
    )
    tracker = ProgressTracker(tmp_path / "progress.json", estimator)
    tracker.begin("mapping")
    clock[0] = 40.0
    tracker.finish()

    assert rates_file.is_file()
    data = json.loads(rates_file.read_text(encoding="utf-8"))
    expected_rate = (1 - 0.4) * 1.9 + 0.4 * 4.0
    assert data["rates"]["mapping"] == pytest.approx(expected_rate)


def test_idle_phase_shows_no_remaining_time() -> None:
    progress = {
        "stage_eta_seconds": 300.0,
        "stages": [{"key": "plane_fill", "status": "pending", "percent": 0, "expected_seconds": 700}],
    }
    assert home._phase_text("refinement", {"refinement": "not_started"}, progress) == "0%"
    assert home._phase_text("refinement", {"refinement": "running"}, progress).startswith("0% · ")


def _refinement_progress(depth_prior: str, geometry: str, percent: float = 0.0) -> dict:
    return {
        "stages": [
            {"key": "depth_prior", "status": depth_prior, "percent": percent, "expected_seconds": 100},
            {"key": "surface_fusion", "status": "pending" if depth_prior != "done" else "done",
             "percent": 100 if depth_prior == "done" else 0, "expected_seconds": 100},
            {"key": "geometry_refinement", "status": geometry, "percent": 100 if geometry == "skipped" else 0,
             "expected_seconds": 100},
        ],
    }


def test_queued_phase_with_skipped_stage_shows_zero_percent() -> None:
    progress = _refinement_progress("pending", "skipped")
    progress["stages"][1]["status"] = "pending"
    statuses = {"refinement": "queued"}
    assert home._phase_percent("refinement", statuses, progress) == 0.0
    assert home._phase_text("refinement", statuses, progress).startswith("0% · ")


def test_running_phase_with_skipped_stage_counts_done_and_skipped() -> None:
    progress = _refinement_progress("running", "skipped", percent=50.0)
    progress["stages"][1]["status"] = "pending"
    value = home._phase_percent("refinement", {"refinement": "running"}, progress)
    assert value == pytest.approx((50 + 0 + 100) / 3)


def test_completed_phase_with_skipped_stage_shows_full_percent() -> None:
    progress = _refinement_progress("done", "skipped")
    progress["stages"][0]["percent"] = 100
    assert home._phase_percent("refinement", {"refinement": "completed"}, progress) == 100.0
    assert home._phase_percent("refinement", {"refinement": "running"}, progress) == pytest.approx(100.0)
