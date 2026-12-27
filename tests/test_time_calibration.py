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


def test_a_larger_cube_face_does_not_cost_as_much_more_as_it_has_pixels() -> None:
    options = {"num_iterations": 3, "geometric_consistency": True}
    small, large = (eta.stereo_units(100, size, "panorama_360", **options) for size in (1232, 1920))
    assert small == pytest.approx(eta.stage_units("dense_stereo", images=100, max_image_size=1232, **options))  # learned rates stay valid
    assert 1.8 < large / small < 2.0
    assert eta.stereo_units(100, 1600, "drone_gps", **options) == eta.stage_units("dense_stereo", images=100, max_image_size=1600, **options)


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


@pytest.mark.parametrize("total, units", [(1000.0, 0), (0.0, 100)])
def test_a_splat_taken_over_from_an_earlier_run_teaches_nothing(tmp_path, monkeypatch, total, units) -> None:
    (tmp_path / "splat").mkdir()
    (tmp_path / "splat" / "splat_meta.json").write_text(json.dumps({"total_s": total}), encoding="utf-8")
    monkeypatch.setattr(pipeline, "_note_outdated_splat", lambda _: None)
    monkeypatch.setattr("samcloud.splat.meta.made_with_another_trainer", lambda _: False)
    monkeypatch.setattr(pipeline, "run", lambda *_, **__: SimpleNamespace(returncode=0))
    _, estimator = _estimator([("splat", 100)])
    progress = SimpleNamespace(estimator=estimator, begin=estimator.start_stage, update=lambda *_: None)
    pipeline._splat_stage(Namespace(outdir=tmp_path, splat=True), SimpleNamespace(settings={}), progress)
    assert estimator.stages[0].units == units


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
    assert _expected(auto_dxf=False)[1] < high < _expected(splat=True)[1]
    assert _expected(engine="flurseg") == _expected(auto_dxf=False)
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
