# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tests for photo privacy mask staging after SAM3 classification, ETA planning, and reporting."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from samcloud.app import i18n, workflow_results
from samcloud.assistant.visual import privacy_masks
from samcloud.engine import pipeline, step_times
from samcloud.engine.eta import DEFAULT_RATES, PANORAMA_RATES, PHOTO_RATES, SPREAD, STAGE_LABELS, ProgressEstimator, RateStore, classification_units, mask_units
from samcloud.engine.pipeline import ProgressTracker, _build_estimator, _privacy_masks_stage, expected_run_time
from samcloud.engine.run_summary import RunSummary, _step_warnings
from samcloud.report import log_messages


def _clock(initial: float = 0.0):
    now = [initial]

    def tick() -> float:
        return now[0]

    return now, tick


def _stage(estimator: ProgressEstimator, key: str) -> dict:
    return next(item for item in estimator.snapshot()["stages"] if item["key"] == key)


def _base_args(outdir: Path, **overrides) -> Namespace:
    defaults = dict(
        outdir=str(outdir),
        images=None,
        video=None,
        recording=None,
        panorama_images=None,
        panorama_video=None,
        panorama_workdir=None,
        capture_type="camera",
        class_set="indoor",
        combined=False,
        classification_engine="sam3",
        classification_mode="segearth_ov3",
        control_points_mode="none",
        stop_after_alignment=False,
        geometry_refinement="0",
        classes_json="config/classes.json",
        min_votes=1,
        sam_tile_size=1008,
        sam_tile_min_overlap=0.2,
        background_threshold=0.4,
        query_threshold=0.4,
        threshold_sweep="",
        instances_enabled="0",
        no_instances=True,
        instance_query_threshold=0.5,
        instance_mask_threshold=0.5,
        instance_min_mask_pixels=12,
        instance_merge_overlap=0.5,
        instance_min_shared_points=10,
        instance_min_views=2,
        instance_min_points=100,
        instance_split_radius_m=0.05,
        instance_attach_radius_m=0.05,
        instance_debug_ply="0",
        depth_check_normals="0",
        depth_check_normal_tol=25.0,
        depth_fill="0",
        surface_fusion="0",
        depth_model="off",
        depth_usage=None,
        auto_dxf="0",
        skip_export=True,
        keep_processing_cache="0",
        keep_label_rasters="0",
        resume_after_control_points=False,
        resume_classification=False,
        resume_dense_stereo=False,
        reclassify=False,
        refine_from_cache=False,
        progress_file=None,
        colmap_bin="colmap",
        source_crs="LOCAL",
        export_crs="LOCAL",
        splat=False,
        gpu="1",
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def test_mask_units_matches_semantic_labeler_tiling_without_whole_limit() -> None:
    # 1920 px 360 face: classification_units uses whole_image_limit=2.0 -> 1 tile,
    # while SemanticLabeler._label_image_bgr uses default 1.5 -> 3x3 = 9 tiles.
    assert classification_units(2, 1920, "panorama_360", "indoor") == 2.0
    assert mask_units(2, 1920, "panorama_360") == 18.0
    assert mask_units(4, 1232, "panorama_360") == 4.0
    # 4:3 photo of 3200x2400 -> 4x3 = 12 tiles per photo
    assert mask_units(5, 3200, "drone_gps") == 60.0
    # 4:3 photo of 1920x1440 -> 3x2 = 6 tiles per photo
    assert mask_units(3, 1920, "camera") == 18.0


def test_eta_plan_includes_photo_masks_after_classification_except_flurseg(tmp_path: Path) -> None:
    images_dir = tmp_path / "inputs" / "images"
    images_dir.mkdir(parents=True)
    # Minimal 1000x750 JPEG header not required if we verify fallback size vs image size with PIL
    from PIL import Image

    Image.new("RGB", (4000, 3000)).save(images_dir / "img01.jpg")
    sam_args = _base_args(
        tmp_path / "products", images=str(images_dir), capture_type="drone_gps", class_set="outdoor",
        sam_tile_size=768, sam_tile_min_overlap=0.5,
    )
    sam_plan = _build_estimator(sam_args, 10, {}, resume=False, dense_max_image_size=2000).plan
    keys = [name for name, _units in sam_plan]
    assert keys[keys.index("classification") + 1] == "photo_masks"
    # Uses original 4000 px photo size and SemanticLabeler defaults (1008, 0.2), ignoring dense size and run tile options
    assert dict(sam_plan)["photo_masks"] == mask_units(10, 4000, "drone_gps")
    assert dict(sam_plan)["classification"] != classification_units(10, 2000, "drone_gps", "outdoor")

    # Resumed run without input arguments falls back to the undistorted photo size rather than dense_max_image_size
    dense_images = tmp_path / "products" / "dense" / "images"
    dense_images.mkdir(parents=True)
    Image.new("RGB", (3200, 2400)).save(dense_images / "img01.jpg")
    resumed_args = _base_args(
        tmp_path / "products", capture_type="drone_gps", class_set="outdoor",
        sam_tile_size=768, sam_tile_min_overlap=0.5,
    )
    resumed_plan = dict(_build_estimator(resumed_args, 10, {}, resume=True, dense_max_image_size=1200).plan)
    assert resumed_plan["photo_masks"] == mask_units(10, 3200, "drone_gps")

    flurseg_args = _base_args(tmp_path / "products", capture_type="drone_gps", class_set="outdoor", classification_engine="flurseg")
    flurseg_plan = [name for name, _units in _build_estimator(flurseg_args, 10, {}, resume=False, dense_max_image_size=2000).plan]
    assert "photo_masks" not in flurseg_plan

    low, high = expected_run_time("drone_gps", 10, 3200, class_set="outdoor", splat=False, auto_dxf=False, engine="sam3")
    flur_low, flur_high = expected_run_time("drone_gps", 10, 3200, class_set="outdoor", splat=False, auto_dxf=False, engine="flurseg")
    assert DEFAULT_RATES["photo_masks"] == PHOTO_RATES["photo_masks"] == PANORAMA_RATES["photo_masks"] == 0.35
    assert SPREAD["photo_masks"] == 1.5
    assert low > 0 and high > low and (flur_low < low or flur_high < high)


def test_parse_line_and_labels_for_photo_masks() -> None:
    estimator = ProgressEstimator([("classification", 10.0), ("photo_masks", 20.0)], RateStore(path=None))
    estimator.start_stage("photo_masks")
    assert STAGE_LABELS["photo_masks"] == "Fotos verpixeln"
    assert estimator.parse_line("[masks] 6/20") is True
    assert estimator.snapshot()["stage_percent"] == 30.0
    assert estimator.snapshot()["stage_key"] == "photo_masks"
    assert estimator.parse_line("[masks] done: built=20 reused=0 missing=0 seconds=10.5") is False


def test_classify_and_finish_runs_privacy_masks_after_cache_before_refine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "proj"
    outdir = project / "products"
    dense = outdir / "dense"
    for folder in (dense / "images", dense / "sparse_txt", outdir / "classified", project / "reports"):
        folder.mkdir(parents=True, exist_ok=True)
    (dense / "fused.ply").write_bytes(b"ply")
    (dense / "fused.ply.vis").write_bytes(b"vis")
    (outdir / "image_list.txt").write_text("a.jpg\nb.jpg\n", encoding="utf-8")

    order: list[str] = []
    args = _base_args(outdir, keep_processing_cache="1")
    summary = RunSummary(outdir, {})
    estimator = _build_estimator(args, 2, {}, resume=True, dense_max_image_size=1200)
    progress = ProgressTracker(project / "reports" / "progress.json", estimator)

    monkeypatch.setattr(pipeline, "run", lambda cmd, *, summary=None, stage=None, **kw: (order.append(stage), SimpleNamespace(returncode=0))[1])
    monkeypatch.setattr(pipeline, "_cache_after_sam", lambda *a, **k: order.append("cache"))
    monkeypatch.setattr(pipeline, "_refine_after_classification", lambda *a, **k: order.append("refine"))
    monkeypatch.setattr(pipeline, "_finish_classification", lambda *a, **k: order.append("finish"))
    monkeypatch.setattr(pipeline, "_snapshot_instances_safely", lambda *a, **k: None)
    monkeypatch.setattr(privacy_masks, "pending_masks", lambda _proj, names=None: 2)

    pipeline._classify_and_finish(
        args, outdir, dense, dense / "sparse_txt", project / "reports",
        summary, progress, outdir / "classified" / "classified.ply", False,
    )
    assert order == ["SAM3 classification", "cache", "Photo pixelation", "refine", "finish"]
    assert summary.settings["photo_pixelation"] == "completed"


def test_privacy_masks_failure_warns_and_continues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    project = tmp_path / "proj"
    outdir = project / "products"
    (outdir / "classified").mkdir(parents=True)
    (outdir / "image_list.txt").write_text("a.jpg\nb.jpg\n", encoding="utf-8")
    (project / "reports").mkdir()

    now, tick = _clock(0.0)
    args = _base_args(outdir)
    summary = RunSummary(outdir, {})
    estimator = ProgressEstimator([("classification", 2.0), ("photo_masks", 4.0)], RateStore(None), photos=2, clock=tick)
    progress = ProgressTracker(project / "reports" / "progress.json", estimator)

    def fail_run(cmd, *, summary=None, stage=None, **kw):
        now[0] += 50.0
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(pipeline, "run", fail_run)
    monkeypatch.setattr(privacy_masks, "pending_masks", lambda _proj, names=None: 2)

    _privacy_masks_stage(args, outdir, summary, progress)
    out = capsys.readouterr().out
    assert "WARNING: Photo pixelation failed" in out
    assert summary.settings["photo_pixelation"] == "failed"
    assert _stage(estimator, "photo_masks")["status"] == "failed"
    assert estimator.rates.rate("photo_masks") == DEFAULT_RATES["photo_masks"]


def test_privacy_masks_flurseg_and_empty_and_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "proj"
    outdir = project / "products"
    outdir.mkdir(parents=True)
    (project / "reports").mkdir()
    calls: list[list[str]] = []
    monkeypatch.setattr(pipeline, "run", lambda cmd, **kw: (calls.append(cmd), SimpleNamespace(returncode=0))[1])

    # FlurSeg: skipped, no setting, no process
    flur_args = _base_args(outdir, classification_engine="flurseg", class_set="outdoor")
    flur_summary = RunSummary(outdir, {})
    flur_est = ProgressEstimator([("photo_masks", 4.0)], RateStore(None), photos=2)
    monkeypatch.setattr(privacy_masks, "pending_masks", lambda _proj, names=None: 2)
    _privacy_masks_stage(flur_args, outdir, flur_summary, ProgressTracker(project / "reports" / "p1.json", flur_est))
    assert calls == []
    assert "photo_pixelation" not in flur_summary.settings
    assert _stage(flur_est, "photo_masks")["status"] == "skipped"

    # Project with no photos (total 0: missing or empty image_list.txt): skipped without setting, no process
    sam_args = _base_args(outdir)
    empty_summary = RunSummary(outdir, {})
    empty_est = ProgressEstimator([("photo_masks", 4.0)], RateStore(None))
    _privacy_masks_stage(sam_args, outdir, empty_summary, ProgressTracker(project / "reports" / "p2.json", empty_est))
    assert calls == []
    assert "photo_pixelation" not in empty_summary.settings
    assert _stage(empty_est, "photo_masks")["status"] == "skipped"

    (outdir / "image_list.txt").write_text("\n", encoding="utf-8")
    blank_summary = RunSummary(outdir, {})
    blank_est = ProgressEstimator([("photo_masks", 4.0)], RateStore(None))
    _privacy_masks_stage(sam_args, outdir, blank_summary, ProgressTracker(project / "reports" / "p2b.json", blank_est))
    assert calls == []
    assert "photo_pixelation" not in blank_summary.settings
    assert _stage(blank_est, "photo_masks")["status"] == "skipped"

    # Nothing pending with photos present -> kept, skip_stage, no process
    (outdir / "image_list.txt").write_text("a.jpg\nb.jpg\n", encoding="utf-8")
    monkeypatch.setattr(privacy_masks, "pending_masks", lambda _proj, names=None: 0)
    kept_summary = RunSummary(outdir, {})
    kept_est = ProgressEstimator([("photo_masks", 4.0)], RateStore(None), photos=2)
    _privacy_masks_stage(sam_args, outdir, kept_summary, ProgressTracker(project / "reports" / "p3.json", kept_est))
    assert calls == []
    assert kept_summary.settings["photo_pixelation"] == "kept"
    assert _stage(kept_est, "photo_masks")["status"] == "skipped"


def test_privacy_masks_partial_sets_units_without_learning_and_full_learns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    project = tmp_path / "proj"
    outdir = project / "products"
    (outdir / "dense" / "images").mkdir(parents=True)
    Image.new("RGB", (1920, 1440)).save(outdir / "dense" / "images" / "img0.jpg")
    (outdir / "image_list.txt").write_text("".join(f"img{i}.jpg\n" for i in range(10)), encoding="utf-8")
    (project / "reports").mkdir()

    now, tick = _clock(0.0)
    args = _base_args(outdir, sam_tile_size=768, sam_tile_min_overlap=0.5)
    snapshots: list[dict] = []
    active_est: ProgressEstimator | None = None

    def ok_run(cmd, **kw):
        assert cmd[:4] == [sys.executable, "-m", "samcloud.assistant.visual.privacy_masks", "--project"]
        assert Path(cmd[4]) == project.resolve()
        assert active_est is not None
        snapshots.append(active_est.snapshot())
        now[0] += 100.0
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline, "run", ok_run)
    expected_partial_units = mask_units(3, 1920, "camera")

    # Partial planned: 3 of 10 pending -> set_units uses mask_units(3, 1920, "camera"), ignores tile options, rate unchanged
    partial_rates = RateStore(None, alpha=0.5)
    active_est = ProgressEstimator([("photo_masks", 999.0)], partial_rates, photos=10, clock=tick)
    monkeypatch.setattr(privacy_masks, "pending_masks", lambda _proj, names=None: 3)
    partial_summary = RunSummary(outdir, {})
    _privacy_masks_stage(args, outdir, partial_summary, ProgressTracker(project / "reports" / "p1.json", active_est))
    assert partial_summary.settings["photo_pixelation"] == "completed"
    assert _stage(active_est, "photo_masks")["status"] == "done"
    assert next(s for s in snapshots[-1]["stages"] if s["key"] == "photo_masks")["expected_seconds"] == pytest.approx(
        expected_partial_units * DEFAULT_RATES["photo_masks"]
    )
    assert partial_rates.rate("photo_masks") == DEFAULT_RATES["photo_masks"]

    # Partial unplanned: sets units via progress.begin, rate unchanged
    unplanned_rates = RateStore(None, alpha=0.5)
    active_est = ProgressEstimator([], unplanned_rates, photos=10, clock=tick)
    unplanned_summary = RunSummary(outdir, {})
    _privacy_masks_stage(args, outdir, unplanned_summary, ProgressTracker(project / "reports" / "p2.json", active_est))
    assert unplanned_summary.settings["photo_pixelation"] == "completed"
    assert next(s for s in snapshots[-1]["stages"] if s["key"] == "photo_masks")["expected_seconds"] == pytest.approx(
        expected_partial_units * DEFAULT_RATES["photo_masks"]
    )
    assert unplanned_rates.rate("photo_masks") == DEFAULT_RATES["photo_masks"]

    # Complete build: 10 of 10 pending -> learns from duration / planned units
    full_rates = RateStore(None, alpha=0.5)
    active_est = ProgressEstimator([("photo_masks", 100.0)], full_rates, photos=10, clock=tick)
    monkeypatch.setattr(privacy_masks, "pending_masks", lambda _proj, names=None: 10)
    full_summary = RunSummary(outdir, {})
    _privacy_masks_stage(args, outdir, full_summary, ProgressTracker(project / "reports" / "p3.json", active_est))
    assert full_summary.settings["photo_pixelation"] == "completed"
    assert full_rates.rate("photo_masks") == pytest.approx((DEFAULT_RATES["photo_masks"] + 1.0) / 2)


def test_reporting_groups_phases_warnings_and_translations(monkeypatch: pytest.MonkeyPatch) -> None:
    assert step_times.group_of("Photo pixelation") == ("Klassifizierung", "classification")
    assert workflow_results.PHASE_STAGES["classification"] == ("classification", "photo_masks")
    assert _step_warnings({"photo_pixelation": "failed"}) == [
        "WARNING: Photo pixelation failed (missing masks are still made when needed)"
    ]
    assert log_messages.match("WARNING: Photo pixelation failed: boom") == ("step_failed", {"step": "Photo pixelation", "error": "boom"})

    for lang, expected in (("de", "Fotos verpixeln"), ("en", "Pixelate photos")):
        monkeypatch.setattr(i18n, "_read_config_language", lambda value=lang: value)
        i18n.reload_translations()
        assert i18n.t("workflow.stage.photo_masks") == expected
        protocol_de_en = json.loads(
            (Path(i18n.LOCALES_DIRECTORY) / lang / "protocol.json").read_text(encoding="utf-8")
        )
        assert protocol_de_en["step"]["photo_pixelation"] == expected
