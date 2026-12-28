# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Time estimate calibrated on finished runs: DXF/IFC and AI review, what must not be learned, the range in the form."""

from __future__ import annotations

import json
import time
from argparse import Namespace
from types import SimpleNamespace

import pytest

from samcloud.acquisition import preflight
from samcloud.app.components import preflight as panel
from samcloud.engine import auto_dxf, pipeline
from samcloud.engine import eta


def _estimator(plan, profile="drone_gps", path=None, **options):
    now = [0.0]
    return now, eta.ProgressEstimator(plan, eta.RateStore(path, alpha=.5, profile=profile), clock=lambda: now[0], **options)


def _args(capture="drone_gps", **options):
    return Namespace(**{"capture_type": capture, "class_set": "outdoor" if capture == "drone_gps" else "indoor", "control_points_mode": "none",
                        "stop_after_alignment": False, "geometry_refinement": "0", **options})


def _report(folder, name, started, size, reason="", engine="sam3", capture="drone_gps", **seconds):
    (folder / name / "reports").mkdir(parents=True)
    (folder / name / "reports" / "run_metrics_1.json").write_text(json.dumps({
        "status": "Completed", "started_at": started, "stage_seconds": {"Feature extraction": 1, "SAM3 classification": 9, **seconds},
        "settings": {"capture_type": capture, "class_set": "outdoor", "classification_engine": engine, "sam_tile_size": 1008,
                     "dense_max_image_size": size, "dense_size_reason": reason}}), encoding="utf-8")


def _learned(folder, **rates):
    path = folder / ".samcloud_stage_rates.json"
    path.write_text(json.dumps({"profiles": {"drone_gps": rates}}), encoding="utf-8")
    return path


def test_a_rate_per_photo_is_converted_with_the_sizes_of_its_runs(tmp_path) -> None:
    path = _learned(tmp_path, classification=30.0)
    start = eta.CAPTURE_DEFAULT_RATES["drone_gps"]["classification"]
    assert eta.RateStore(path, profile="drone_gps").rate("classification") == start  # sizes unknown: never the other unit
    _report(tmp_path, "video", "2026-01-02", 2300)
    assert eta.classification_units(100, 2300, "drone_gps", "outdoor") * eta.RateStore(path, profile="drone_gps").rate(
        "classification") == pytest.approx(3000)  # the same size takes as long as before
    _report(tmp_path, "fast", "2026-01-04", 4000, engine="flurseg")
    _report(tmp_path, "other", "2026-01-05", 4000, capture="camera")
    _report(tmp_path, "photos", "2026-01-01", 2900)
    mixed = eta.RateStore(path, alpha=1.0, profile="drone_gps")
    assert mixed.rate("classification") == pytest.approx(30 / ((.5 + .6 * 1) / 1.6))  # the latest run counts most
    mixed.save()
    stored = json.loads(path.read_text(encoding="utf-8"))["profiles"]["drone_gps"]
    assert stored["classification"] == 30 and stored["classification@12tiles"] == pytest.approx(mixed.rate("classification"))
    _report(tmp_path, "later", "2026-01-06", 2300)
    assert eta.RateStore(path, profile="drone_gps").rate("classification") == pytest.approx(mixed.rate("classification"))  # converted once


@pytest.mark.parametrize("content", [
    "[1, 2]", '"x"', "null", "7", "{broken", '{"profiles": [1]}', '{"profiles": null}', '{"profiles": {"drone_gps": [1, 2]}}',
    '{"profiles": {"drone_gps": "x"}, "rates": [1]}', '{"profiles": {"drone_gps": {"mapping": Infinity, "dense_stereo": [1]}}}'])
@pytest.mark.parametrize("profile", ["drone_gps", None])
def test_a_rate_file_of_another_structure_never_stops_a_run(tmp_path, content, profile) -> None:
    path = tmp_path / "rates.json"
    path.write_text(content, encoding="utf-8")
    store = eta.RateStore(path, alpha=1.0, profile=profile)
    assert store.rates == eta.RateStore(None, profile=profile).rates  # the starting rates
    store.update("mapping", 50.0, 10.0)
    store.save()
    assert eta.RateStore(path, profile=profile).rate("mapping") == 5


def test_a_wrong_rate_does_not_cost_the_others_and_other_profiles_stay(tmp_path) -> None:
    path = tmp_path / "rates.json"
    path.write_text('{"profiles": {"drone_gps": {"feature_extraction@commercial": "x", "dense_stereo": 7.5}, "camera": {"mapping": 2}}}', encoding="utf-8")
    store = eta.RateStore(path, profile="drone_gps")
    assert store.rate("dense_stereo") == 7.5 and store.rate("feature_extraction") == eta.PHOTO_RATES["feature_extraction"]
    store.save()
    assert json.loads(path.read_text(encoding="utf-8"))["profiles"]["camera"] == {"mapping": 2}


@pytest.mark.parametrize("size", [float("inf"), float("nan"), None, "x", [1], 0, -5])
def test_a_report_with_an_impossible_size_is_left_out(tmp_path, size) -> None:
    path = _learned(tmp_path, classification=30.0)
    _report(tmp_path, "broken", "2026-01-02", size)
    assert eta.RateStore(path, profile="drone_gps").rate("classification") == eta.PHOTO_RATES["classification"]
    _report(tmp_path, "good", "2026-01-01", 2900)
    assert eta.RateStore(path, profile="drone_gps").rate("classification") == pytest.approx(30)


def test_a_continued_run_classified_the_large_photos(tmp_path) -> None:
    path = _learned(tmp_path, classification=30.0)
    _report(tmp_path, "gcp", "2026-01-01", 2000, "Dense size 2000px from 2900px input", **{"Feature extraction": 0})
    report = tmp_path / "gcp" / "reports" / "run_metrics_1.json"
    content = json.loads(report.read_text(encoding="utf-8"))
    del content["stage_seconds"]["Feature extraction"]
    report.write_text(json.dumps(content), encoding="utf-8")
    assert eta.RateStore(path, profile="drone_gps").rate("classification") == pytest.approx(30)  # 12 tiles
    from PIL import Image

    (tmp_path / "products" / "dense" / "images").mkdir(parents=True)
    Image.new("RGB", (2900, 2175)).save(tmp_path / "products" / "dense" / "images" / "a.jpg")
    args = _args(outdir=tmp_path / "products")
    plan = [dict(pipeline._build_estimator(args, 10, {}, resume=resume, dense_max_image_size=2000).plan) for resume in (True, False)]
    assert [part["classification"] for part in plan] == [10, 5]


def test_depth_maps_and_fusion_keep_the_unit_of_their_learned_rates(monkeypatch) -> None:
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=100 * 2**30))
    panorama = dict(pipeline._build_estimator(_args("panorama_360"), 100, {}, resume=True, dense_max_image_size=960).plan)
    assert panorama["dense_stereo"] == pytest.approx(200 * (960 / 3200) ** 2)
    assert dict(pipeline._build_estimator(_args(), 100, {}, resume=True, dense_max_image_size=2000).plan)["dense_fusion"] == 100


def test_a_small_project_has_a_short_review(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", pipeline.Path("X:/none"))
    monkeypatch.setattr("samcloud.dxf.ai_review.check_active", lambda *_: (True, ""))
    review = lambda count, profile: eta.review_units(count, profile) * eta.CAPTURE_DEFAULT_RATES[profile]["ai_review"]  # noqa: E731
    assert review(3, "drone_gps") < 300 and review(200, "drone_gps") == review(5000, "drone_gps") == 13000
    assert review(5000, "panorama_360") <= 7000 and review(60, "panorama_360") < 600
    options = {"class_set": "outdoor", "frame_interval": 1.0}
    assert pipeline.expected_run_time("drone_gps", 3, 4000, **options)[1] < 3600
    low, high = pipeline.expected_run_time("drone_gps", 42, 2900, **options)
    assert low < 5400 < high


def test_flurseg_is_not_counted_and_not_learned_as_sam3(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)
    sam, flurseg = (pipeline.expected_run_time("drone_gps", 300, 2900, class_set="outdoor", auto_dxf=False, frame_interval=1.0,
                                               engine=engine) for engine in ("sam3", "flurseg"))
    assert sam[1] - flurseg[1] > 300 * 30
    estimator = pipeline._build_estimator(_args(classification_engine="flurseg"), 300, {}, resume=True, dense_max_image_size=2900)
    assert dict(estimator.plan)["classification"] == 300 and estimator.rates.rate("classification") == eta.FLURSEG_RATE
    estimator.rates.update("classification", 900, 300)
    path = tmp_path / "rates.json"
    estimator.rates.path = path
    estimator.rates.save()
    stored = json.loads(path.read_text(encoding="utf-8"))["profiles"]["drone_gps"]
    assert stored["classification@flurseg"] > 2 and "classification@12tiles" not in stored


@pytest.mark.parametrize("earlier, first_drawn, learned", [(False, True, {"dxf_ifc": 1, "ai_review": 1}), (True, True, {}), (False, False, {})])
def test_a_repeated_or_partial_scan_export_teaches_nothing(tmp_path, monkeypatch, earlier, first_drawn, learned) -> None:
    from samcloud.scan import run as scan_run

    seconds, scan = {}, object.__new__(scan_run.ScanRun)
    scan.reports, scan.project = tmp_path, tmp_path
    scan.state = {"stages": {"DXF/IFC": {"done": False}, "AI review": {"done": False}} if earlier else {}}
    scan.estimator = SimpleNamespace(learn_export=lambda new: seconds.update({key: 1 for key, value in new.items() if value}))

    def stage(name, *_args, **_options):
        done = first_drawn or name == "AI review"
        scan.state["stages"][name] = {"done": done, "seconds": 5.0, "finished": ["level_1"]}
        return True

    monkeypatch.setattr(scan, "_stage", stage, raising=False)
    monkeypatch.setattr(scan, "_workflow", dict, raising=False)
    scan._drawings("indoor")
    assert seconds == learned


def test_both_scenes_are_classified_twice() -> None:
    one = [eta.classification_units(100, 3200, "camera", side, 1008, .2) for side in ("indoor", "outdoor")]
    assert eta.classification_units(100, 3200, "camera", "both", 1008, .2) == pytest.approx(sum(one))


def test_an_unsteady_stage_says_nothing_about_the_speed_of_the_pc() -> None:
    now, estimator = _estimator([("mapping", 100), ("dense_fusion", 100), ("classification", 100)])
    estimator.start_stage("mapping")
    now[0] = 100 * estimator.rates.rate("mapping") * 3
    estimator.finish_stage(learn=False)
    assert estimator.snapshot()["speed_factor"] == 1


def test_stages_before_the_running_one_are_not_to_come() -> None:
    _, estimator = _estimator([("feature_extraction", 100), ("mapping", 100), ("dense_stereo", 100), ("classification", 100)])
    estimator.start_stage("dense_stereo")  # a continued run
    assert [stage["status"] for stage in estimator.snapshot()["stages"]] == ["skipped", "skipped", "running", "pending"]


def test_the_export_is_part_of_the_remaining_time_and_is_learned(tmp_path) -> None:
    path = tmp_path / "rates.json"
    _, estimator = _estimator([("undistortion", 100)], path=path, export=[("dxf_ifc", 100), ("ai_review", 1)])
    rates, alone = estimator.rates, _estimator([("undistortion", 100)])[1]
    expected = {"dxf_ifc": rates.rate("dxf_ifc") * 100, "ai_review": rates.rate("ai_review")}
    assert estimator.snapshot()["export_seconds"] == pytest.approx(expected)
    assert estimator.snapshot()["eta_seconds"] == pytest.approx(alone.snapshot()["eta_seconds"] + sum(expected.values()), abs=.2)
    before = rates.rate("ai_review")
    estimator.learn_export({"dxf_ifc": 100 * (rates.rate("dxf_ifc") + 2), "ai_review": 0.0})
    learned = eta.RateStore(path, profile="drone_gps")
    assert learned.rate("dxf_ifc") == pytest.approx(expected["dxf_ifc"] / 100 + 1) and learned.rate("ai_review") == before


def test_learned_rates_come_before_the_starting_rates(tmp_path) -> None:
    path = tmp_path / "rates.json"
    path.write_text(json.dumps({"profiles": {"drone_gps": {"dense_stereo": 7.5, "dxf_ifc": 1.25}}}), encoding="utf-8")
    store = eta.RateStore(path, profile="drone_gps")
    assert (store.rate("dense_stereo"), store.rate("dxf_ifc")) == (7.5, 1.25)


def test_frames_of_a_video_and_photos_learn_apart(tmp_path) -> None:
    path = tmp_path / "rates.json"
    video = eta.RateStore(path, alpha=1.0, profile="drone_gps", video=True)
    video.update("prepare_images", 50.0, 100.0)
    video.save()
    assert eta.RateStore(path, profile="drone_gps", video=True).rate("prepare_images") == .5
    assert eta.RateStore(path, profile="drone_gps").rate("prepare_images") == eta.DEFAULT_RATES["prepare_images"]


@pytest.mark.parametrize("made, learned", [("before", None), ("now", 1000.0)])
def test_a_kept_splat_teaches_nothing_and_a_new_one_its_whole_time(tmp_path, monkeypatch, made, learned) -> None:
    (tmp_path / "splat").mkdir()
    file = tmp_path / "splat" / "splat_meta.json"
    file.write_text(json.dumps({"total_s": 1000.0, "created_at": "before"}), encoding="utf-8")
    monkeypatch.setattr(pipeline, "_note_outdated_splat", lambda _: None)
    monkeypatch.setattr("samcloud.splat.meta.made_with_another_trainer", lambda _: False)
    monkeypatch.setattr(pipeline, "run", lambda *_, **__: file.write_text(json.dumps({"total_s": 1000.0, "created_at": made}), encoding="utf-8")
                        and SimpleNamespace(returncode=0))
    _, estimator = _estimator([("splat", 100)])
    taught = []
    monkeypatch.setattr(estimator.rates, "update", lambda name, seconds, units: taught.append(seconds))
    progress = SimpleNamespace(estimator=estimator, begin=estimator.start_stage, update=lambda *_: None)
    pipeline._splat_stage(Namespace(outdir=tmp_path, splat=True), SimpleNamespace(settings={}), progress)
    assert taught == ([] if learned is None else [learned]) and estimator.current is None


def test_the_expected_end_of_the_export_is_written_once_and_removed(tmp_path) -> None:
    file = tmp_path / "progress.json"
    file.write_text(json.dumps({"export_seconds": {"dxf_ifc": 100.0, "ai_review": 500.0}, "eta_seconds": 600.0}), encoding="utf-8")
    read = lambda: json.loads(file.read_text(encoding="utf-8"))  # noqa: E731
    auto_dxf._write_progress(file, auto_dxf.STAGE_TEXT)
    end = read()["export_until"]
    assert end == pytest.approx(time.time() + 600, abs=5)
    auto_dxf._write_progress(file, auto_dxf.STAGE_TEXT, "detail")
    assert read()["export_until"] == end
    auto_dxf._write_progress(file, "Complete")
    assert read()["export_until"] is None and read()["eta_seconds"] == 0


def test_the_page_counts_down_to_the_expected_end_and_then_shows_no_number() -> None:
    from samcloud.app.pages.home import _remaining_seconds

    assert _remaining_seconds({"eta_seconds": 50.0}, 1000.0) == 50
    assert _remaining_seconds({"eta_seconds": 50.0, "export_until": 1300.0}, 1000.0) == 300
    assert _remaining_seconds({"eta_seconds": 50.0, "export_until": 1300.0}, 1400.0) < 0


@pytest.mark.parametrize("status, ai", [("ok", 40.0), ("incomplete", 0.0)])
def test_only_a_complete_review_is_learned(monkeypatch, status, ai) -> None:
    learned = {}
    monkeypatch.setattr(pipeline, "_ACTIVE_PROGRESS", SimpleNamespace(estimator=SimpleNamespace(learn_export=learned.update)))
    pipeline._learn_export(100.0, [{"status": status, "seconds": 40.0}])
    assert learned == {"dxf_ifc": 60.0, "ai_review": ai}


def _expected(**options):
    return pipeline.expected_run_time("panorama_360", 600, 1232, class_set="indoor", frame_interval=1.0, **options)


def test_the_form_shows_a_range_with_every_switched_on_step(monkeypatch) -> None:
    monkeypatch.setattr("samcloud.dxf.ai_review.check_active", lambda *_: (True, ""))
    low, high = _expected()
    assert 0 < low < high
    assert _expected(splat=True) == (low, high)
    assert _expected(auto_dxf=False)[1] < high and _expected(splat=False)[1] < high
    assert _expected(engine="flurseg") == _expected(auto_dxf=False, splat=False)
    monkeypatch.setattr("samcloud.dxf.ai_review.check_active", lambda *_: (False, "off"))
    assert _expected()[1] < high


def test_the_errors_of_the_stages_add_up() -> None:
    rates = eta.RateStore(None, profile="drone_gps")
    one, two = eta.time_range([("dense_stereo", 100)], rates), eta.time_range([("dense_stereo", 100), ("dense_stereo", 100)], rates)
    assert two == pytest.approx((2 * one[0], 2 * one[1])) and one[0] < 100 * rates.rate("dense_stereo") < one[1]


def test_a_scan_has_a_wide_range(tmp_path) -> None:
    low, high = eta.scan_time_range(70_000_000, 70, tmp_path / "none.json")
    assert high > 2 * low > 0 and eta.scan_time_range(70_000_000, 70, tmp_path / "none.json", auto_dxf=False)[1] < high


@pytest.mark.parametrize("seconds, shown", [((1200, 2400), ("20", "40", False)), ((5400, 9000), ("1.5", "2.5", True)),
                                            ((30000, 72000), ("8", "20", True)), ((5, 20), ("1", "1", False))])
def test_times_are_shown_without_false_precision(seconds, shown) -> None:
    assert preflight.format_time_range(*seconds) == shown


def test_the_form_computes_the_time_with_the_images(monkeypatch) -> None:
    ready = preflight.PreflightResult("ready", capture_type="drone_gps", images=12, dense_size=2900)
    inputs = panel.PreflightInputs("drone_gps", "", "", "", 1.0, (), "", class_set="outdoor")
    result = panel.with_time(inputs, ready)
    assert result.time_range and result.time_range[0] < result.time_range[1]
    monkeypatch.setattr(pipeline, "expected_run_time", lambda *_, **__: 1 / 0)
    assert panel.with_time(inputs, ready) == ready  # the storage check never depends on the time


@pytest.mark.parametrize("language", ["de", "en"])
def test_the_time_has_texts_in_both_languages(language) -> None:
    folder = panel.Path(panel.__file__).parents[1] / "locales" / language
    texts = json.loads((folder / "projects.json").read_text(encoding="utf-8"))["preflight"]
    assert texts["time"] and all("{low}" in texts[key] and "{high}" in texts[key] for key in ("time_hours", "time_minutes"))
    assert json.loads((folder / "workflow.json").read_text(encoding="utf-8"))["stage"]["ai_review"]
