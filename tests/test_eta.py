# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Unit tests for ETA calculation, progress parsing, and rate learning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from samcloud.engine.eta import (
    CAPTURE_DEFAULT_RATES,
    DEFAULT_RATES,
    ProgressEstimator,
    RateStore,
    stage_units,
)


def _create_clock(initial_time: float = 0.0):
    time_state = [initial_time]

    def fake_clock() -> float:
        return time_state[0]

    return time_state, fake_clock


def test_stage_units() -> None:
    assert stage_units("matching", images=291, matching="exhaustive") == 42195.0
    assert (
        stage_units("matching", images=291, matching="spatial", spatial_neighbors=50)
        == 7275.0
    )
    assert (
        stage_units(
            "dense_stereo",
            images=291,
            max_image_size=1600,
            num_iterations=3,
            geometric_consistency=True,
        )
        == 145.5
    )
    assert (
        stage_units(
            "dense_stereo",
            images=291,
            max_image_size=3200,
            num_iterations=3,
            geometric_consistency=False,
        )
        == 291.0
    )


def test_parse_colmap_lines() -> None:
    rates = RateStore(path=None)
    estimator = ProgressEstimator(
        plan=[
            ("feature_extraction", 10.0),
            ("matching", 36.0),
            ("mapping", 291.0),
            ("dense_fusion", 291.0),
        ],
        rates=rates,
    )

    estimator.start_stage("feature_extraction", units=10.0)
    assert estimator.parse_line("I20261103 Processed file [4/10]") is True
    assert estimator.snapshot()["stage_percent"] == 40.0

    estimator.start_stage("matching", units=36.0)
    assert estimator.parse_line("Processing block [2/6, 3/6]") is True
    assert abs(estimator.snapshot()["stage_percent"] - 25.0) < 0.1

    estimator.start_stage("mapping", units=291.0)
    assert estimator.parse_line("Registering image #17 (num_reg_frames=97)") is True
    assert abs(estimator.snapshot()["stage_percent"] - 33.3) < 0.1

    estimator.start_stage("dense_fusion", units=291.0)
    assert (
        estimator.parse_line("Fusing image [146/291] with index 3 in 0.2s")
        is True
    )
    assert abs(estimator.snapshot()["stage_percent"] - 50.2) < 0.1

    assert estimator.parse_line("Unrelated non-matching log output") is False


def test_dense_stereo_two_passes() -> None:
    rates = RateStore(path=None)
    estimator = ProgressEstimator(
        plan=[("dense_stereo", 582.0)],
        rates=rates,
    )
    estimator.start_stage("dense_stereo", units=2 * 291)

    for view_idx in range(1, 292):
        assert estimator.parse_line(f"Processing view {view_idx} / 291") is True

    for view_idx in range(1, 11):
        assert estimator.parse_line(f"Processing view {view_idx} / 291") is True

    expected_percent = 100.0 * (291 + 9) / 582
    snapshot = estimator.snapshot()
    assert abs(snapshot["stage_percent"] - expected_percent) <= 0.2


def test_eta_uses_live_rate_after_progress() -> None:
    time_state, fake_clock = _create_clock(0.0)
    rates = RateStore(path=None)
    estimator = ProgressEstimator(
        plan=[("dense_stereo", 100.0)],
        rates=rates,
        clock=fake_clock,
    )

    estimator.start_stage("dense_stereo")
    time_state[0] = 500.0
    estimator.update(0.5, 1.0)

    snapshot = estimator.snapshot()
    assert 450.0 <= snapshot["stage_eta_seconds"] <= 550.0
    assert snapshot["eta_seconds"] == snapshot["stage_eta_seconds"]


def test_slow_import_does_not_slow_down_the_classification_of_a_scan() -> None:
    now, clock = _create_clock(0.0)
    plan = [("scan_import", 72.5), ("classification", 5254), ("scan_cloud", 72.5)]
    estimator = ProgressEstimator(plan, RateStore(None, profile="scan_tiles"), clock=clock, own_speed=frozenset({"classification"}))
    estimator.start_stage("scan_import")
    now[0] = 2 * 72.5 * CAPTURE_DEFAULT_RATES["scan_tiles"]["scan_import"]  # twice the expected time
    estimator.finish_stage(learn=False)
    estimator.start_stage("classification")
    snapshot = estimator.snapshot()
    seconds = {stage["key"]: stage["expected_seconds"] for stage in snapshot["stages"]}
    rates = CAPTURE_DEFAULT_RATES["scan_tiles"]
    assert snapshot["stage_eta_seconds"] == pytest.approx(5254 * 2.6) and seconds["classification"] == pytest.approx(5254 * 2.6)
    assert snapshot["speed_factor"] == 2 and seconds["scan_cloud"] == pytest.approx(72.5 * rates["scan_cloud"] * 2, abs=.1)
    now[0] += 5254 * 2.6 * 3  # a slow GPU says nothing about the CPU
    estimator.finish_stage(learn=False)
    assert estimator.snapshot()["speed_factor"] == 2


def test_pending_stages_scaled_by_speed_factor() -> None:
    time_state, fake_clock = _create_clock(0.0)
    rates = RateStore(path=None)
    estimator = ProgressEstimator(
        plan=[("dense_fusion", 100.0), ("classification", 100.0)],
        rates=rates,
        clock=fake_clock,
    )

    estimator.start_stage("dense_fusion")
    time_state[0] = 290.0
    estimator.finish_stage(learn=False)

    snapshot = estimator.snapshot()
    assert snapshot["stage_key"] is None
    assert abs(snapshot["speed_factor"] - 2.0) < 0.01
    assert abs(snapshot["eta_seconds"] - 920.0) <= 1.0


def test_rate_store_learns_and_persists(tmp_path: Path) -> None:
    store_file = tmp_path / "r.json"
    store = RateStore(store_file, alpha=0.5)

    base_mapping_rate = DEFAULT_RATES["mapping"]
    store.update("mapping", 300.0, 100.0)
    expected_rate = (base_mapping_rate + 3.0) / 2.0
    assert store.rate("mapping") == pytest.approx(expected_rate)

    store.save()
    assert store_file.is_file()

    reloaded_store = RateStore(store_file)
    assert reloaded_store.rate("mapping") == pytest.approx(expected_rate)

    # Unknown stage keys in persisted JSON must be ignored
    payload = {
        "rates": {
            "mapping": 2.45,
            "foreign_stage": 123.4,
        }
    }
    store_file.write_text(json.dumps(payload), encoding="utf-8")

    clean_store = RateStore(store_file)
    assert "foreign_stage" not in clean_store.rates
    assert clean_store.rate("foreign_stage") == 1.0
    assert clean_store.rate("mapping") == pytest.approx(2.45)


def test_rate_profiles_are_kept_apart_per_capture_type(tmp_path: Path) -> None:
    from samcloud.engine.eta import CAPTURE_DEFAULT_RATES

    store_file = tmp_path / "rates.json"
    store_file.write_text(json.dumps({"rates": {"dense_stereo": 28.8}}), encoding="utf-8")  # old mixed block
    drone = RateStore(store_file, alpha=0.5, profile="drone_gps")
    pano = RateStore(store_file, alpha=0.5, profile="panorama_360")
    assert drone.rate("dense_stereo") == CAPTURE_DEFAULT_RATES["drone_gps"]["dense_stereo"]
    assert pano.rate("dense_stereo") == CAPTURE_DEFAULT_RATES["panorama_360"]["dense_stereo"]

    pano_start = pano.rate("dense_stereo")
    pano.update("dense_stereo", 100.0, 1.0)
    pano.save()
    drone.save()

    data = json.loads(store_file.read_text(encoding="utf-8"))
    assert data["profiles"]["panorama_360"]["dense_stereo"] == pytest.approx((pano_start + 100.0) / 2)
    assert data["profiles"]["drone_gps"]["dense_stereo"] == CAPTURE_DEFAULT_RATES["drone_gps"]["dense_stereo"]
    assert RateStore(store_file, profile="drone_gps").rate("dense_stereo") == CAPTURE_DEFAULT_RATES["drone_gps"]["dense_stereo"]
    assert RateStore(store_file, profile="panorama_360").rate("dense_stereo") == pytest.approx((pano_start + 100.0) / 2)


def test_siftgpu_times_never_predict_the_commercial_extractor(tmp_path: Path) -> None:
    from samcloud.engine.eta import PANORAMA_RATES

    store_file = tmp_path / "rates.json"
    learned = {"feature_extraction": 0.0090, "matching": 0.00254, "mapping": 0.3}  # as SiftGPU runs left them
    store_file.write_text(json.dumps({"profiles": {"panorama_360": learned, "camera": {"mapping": 1.0}}}), encoding="utf-8")
    own = RateStore(store_file, alpha=0.5, profile="panorama_360")
    assert own.rate("feature_extraction") == PANORAMA_RATES["feature_extraction"] >= 0.1
    assert own.rate("matching") == PANORAMA_RATES["matching"] == 0.006
    assert own.rate("mapping") == 0.3  # does not depend on the engine

    own.update("feature_extraction", 60.0, 100.0)
    own.save()
    learned_rate = (PANORAMA_RATES["feature_extraction"] + 0.6) / 2
    assert RateStore(store_file, profile="panorama_360").rate("feature_extraction") == pytest.approx(learned_rate)
    siftgpu = RateStore(store_file, profile="panorama_360", feature_engine="siftgpu")
    assert (siftgpu.rate("feature_extraction"), siftgpu.rate("matching")) == (0.0090, 0.00254)
    siftgpu.save()
    assert RateStore(store_file, profile="panorama_360").rate("feature_extraction") == pytest.approx(learned_rate)
    assert json.loads(store_file.read_text(encoding="utf-8"))["profiles"]["camera"] == {"mapping": 1.0}


def test_each_depth_model_learns_its_own_time(tmp_path: Path) -> None:
    from samcloud.engine.eta import PANORAMA_RATES

    store_file = tmp_path / "rates.json"
    store_file.write_text(json.dumps({"profiles": {"panorama_360": {"depth_prior": 0.146}}}), encoding="utf-8")
    moge = RateStore(store_file, alpha=0.5, profile="panorama_360", depth_provider="moge2")
    assert moge.rate("depth_prior") == PANORAMA_RATES["depth_prior"] == 0.65
    moge.update("depth_prior", 105.0, 100.0)
    moge.save()
    assert RateStore(store_file, profile="panorama_360", depth_provider="moge2").rate("depth_prior") == pytest.approx(0.85)
    assert RateStore(store_file, profile="panorama_360", depth_provider="depth_anything_v2").rate("depth_prior") == 0.146


def test_fusion_from_disk_is_planned_longer(monkeypatch) -> None:
    from types import SimpleNamespace

    from samcloud.engine.pipeline import _dense_fusion_units

    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=100 * 2**30))
    assert _dense_fusion_units(2778, 1232, "panorama_360") == 2778
    assert _dense_fusion_units(4626, 1920, "panorama_360") == pytest.approx(4626 * (1920 / 1232) ** 2 * 1.8)
    assert _dense_fusion_units(300, 2900, "drone_gps") == 300
    assert _dense_fusion_units(300, 1450, "drone_gps") == 75  # a quarter of the pixels


def test_long_360_recordings_plan_and_follow_the_loop_matching() -> None:
    from argparse import Namespace

    from samcloud.engine.pipeline import _build_estimator

    def plan(images, **extra):
        args = Namespace(capture_type="panorama_360", class_set="indoor", control_points_mode="none", stop_after_alignment=True,
                         geometry_refinement="0", **extra)
        return dict(_build_estimator(args, images, {}, resume=False).plan)

    assert plan(1998)["matching"] == 1998 * 1997 / 2 - 333 * 15
    assert plan(4626, gpu="0")["matching"] == 4626 * 60
    units = plan(4626)["matching"]
    assert units == 771 * 17 * 36 + 771**2 / 2 * 0.25
    estimator = ProgressEstimator([("matching", units)], RateStore(None, profile="panorama_360"))
    estimator.start_stage("matching")
    done = []
    for line in ("Comparing panorama [771/771]", "x] Processing block [50/100]", "x] Processing batch [1/2]"):
        assert estimator.parse_line(line)
        done.append(estimator.current.done_fraction)
    assert done == pytest.approx([0.1, 0.35, 0.8])


def test_panorama_matching_units_skip_pairs_inside_one_panorama() -> None:
    assert stage_units("matching", images=1350, matching="exhaustive", faces_per_frame=6) == 1350 * 1349 / 2 - 225 * 15
    assert stage_units("matching", images=3000, matching="sequential", sequential_overlap=60) == 3000 * 60


def test_estimator_plan_follows_capture_type_and_class_set() -> None:
    from argparse import Namespace

    from samcloud.engine.pipeline import _build_estimator

    config = {"dense_reconstruction": {"max_image_size": 1024}, "alignment": {"matching_strategy": "auto"}}
    common = dict(control_points_mode="none", stop_after_alignment=False, geometry_refinement="1")
    indoor = _build_estimator(Namespace(capture_type="panorama_360", class_set="indoor", depth_model="large", **common),
                              1350, config, resume=False)
    drone = _build_estimator(Namespace(capture_type="drone_gps", class_set="outdoor", depth_model="large", **common),
                             291, config, resume=False)

    indoor_keys = [stage.name for stage in indoor.stages]
    drone_keys = [stage.name for stage in drone.stages]
    assert {"depth_prior", "surface_fusion"} <= set(indoor_keys) and "plane_fill" not in indoor_keys
    from samcloud.engine.pipeline import _fusion_rebuilds_cloud

    replaced = _fusion_rebuilds_cloud(Namespace(capture_type="panorama_360", class_set="indoor", depth_model="large"))
    # extract mode replaces fill and cleaning; snap mode (default) needs both before fusion
    assert bool({"depth_fill", "point_cleaning"} & set(indoor_keys)) is not replaced
    classic = _build_estimator(Namespace(capture_type="panorama_360", class_set="indoor", depth_model="large",
                                         surface_fusion="0", **common), 1350, config, resume=False)
    assert {"depth_prior", "point_cleaning", "depth_fill"} <= {stage.name for stage in classic.stages}
    assert "point_cleaning" in drone_keys and not {"depth_prior", "depth_fill", "plane_fill"} & set(drone_keys)
    assert indoor.rates.profile == "panorama_360" and drone.rates.profile == "drone_gps"
    matching_units = next(stage.units for stage in indoor.stages if stage.name == "matching")
    assert matching_units == 1350 * 1349 / 2 - 225 * 15


def test_classification_time_follows_the_sam_tiles(tmp_path) -> None:
    from argparse import Namespace

    from samcloud.engine.pipeline import _build_estimator

    def seconds(capture, size, class_set="indoor", images=100):
        args = Namespace(capture_type=capture, class_set=class_set, control_points_mode="none", stop_after_alignment=False, geometry_refinement="0",
                         sam_tile_size=1008, sam_tile_min_overlap=0.2, depth_model="large")
        units = dict(_build_estimator(args, images, {}, resume=True, dense_max_image_size=size).plan)["classification"]
        return units * RateStore(None, profile=capture).rate("classification")

    store = tmp_path / "rates.json"  # learned per face, when 1920 px were nine tiles
    store.write_text(json.dumps({"profiles": {"panorama_360": {"classification": 32.0}}}), encoding="utf-8")
    learned = RateStore(store, alpha=0.5, profile="panorama_360")
    face = CAPTURE_DEFAULT_RATES["panorama_360"]["classification"]
    assert learned.rate("classification") == face
    learned.update("classification", 250.0, 100.0)
    learned.save()
    assert RateStore(store, profile="panorama_360").rate("classification") == pytest.approx((face + 2.5) / 2)

    assert seconds("panorama_360", 1232) == seconds("panorama_360", 1920) == pytest.approx(100 * face)
    assert seconds("panorama_360", 2048) == pytest.approx(900 * face)
    tile = CAPTURE_DEFAULT_RATES["camera"]["classification"] / 12
    assert seconds("drone_gps", 3200) == pytest.approx(1200 * tile)  # 4 x 3 tiles
    assert seconds("camera", 1920) == pytest.approx(100 * tile)      # one tile indoors
    assert seconds("camera", 1920, "outdoor") == pytest.approx(600 * tile) and seconds("camera", 1500, "outdoor") == pytest.approx(100 * tile)


@pytest.mark.parametrize("capture, class_set, size", [("panorama_360", "indoor", 2048), ("drone_gps", "outdoor", 1400), ("camera", "indoor", 2000)])
def test_photo_counter_shows_photos_not_units(tmp_path, capture, class_set, size) -> None:
    from argparse import Namespace

    from samcloud.engine.pipeline import ProgressTracker, _build_estimator

    args = Namespace(capture_type=capture, class_set=class_set, control_points_mode="none", stop_after_alignment=False, geometry_refinement="0",
                     sam_tile_size=1008, sam_tile_min_overlap=0.2, depth_model="large")
    progress = ProgressTracker(tmp_path / "progress.json")
    progress.estimator = _build_estimator(args, 7, {}, resume=True, dense_max_image_size=size)
    real = _build_estimator(args, 1000, {}, resume=True, dense_max_image_size=size)
    progress.estimator.replan(real.plan, 1000)
    progress.begin("classification")
    progress.estimator.update(500, 1000)
    progress.write(force=True)
    shown = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert (shown["photo_processed"], shown["photo_total"], shown["photo_percent"]) == (500, 1000, 50.0)
