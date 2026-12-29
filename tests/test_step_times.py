# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Every step shows the time its result needed, also after crashes and continued runs."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from samcloud.engine import pipeline, step_times
from samcloud.engine.eta import ProgressEstimator, RateStore
from samcloud.engine.run_summary import RunSummary
from samcloud.engine.step_times import DXF, OTHER_PROCESSING, SPLAT, StepTimes
from test_control_point_pipeline import _fake_run, _restart
from test_splat_staging import _meta


def _next(project: Path, run: str) -> StepTimes:
    return StepTimes(project, run, step_times._read(project / "reports" / step_times.FILE))


def _metrics(project: Path, start: str, stages: dict, total: float, status: str = "Completed", **settings) -> None:
    reports = project / "reports"
    reports.mkdir(exist_ok=True)
    data = {"status": status, "run_id": start, "started_at": f"2026-12-{start}:00:00+00:00", "finished_at": f"2026-12-{start}:59:00+00:00",
            "total_seconds": total, "stage_seconds": stages, "settings": settings}
    (reports / f"run_metrics_{start}.json").write_text(json.dumps(data), encoding="utf-8")


# ---- the record of the runs ----


def test_a_taken_over_step_keeps_the_time_of_the_run_that_did_it(tmp_path):
    first = StepTimes(tmp_path, "1")
    first.record("Dense stereo", 9000)
    first.record("Dense stereo", 20, failed=True)  # of a second start for missing maps, then the process ends
    second = _next(tmp_path, "2")
    second.go_on("Dense stereo")
    second.record("Dense stereo", 7)
    assert second.seconds("Dense stereo") == 9027
    second.record("Dense fusion", 100)
    third = _next(tmp_path, "3")
    third.replaced_from("classification")
    assert third.seconds("Dense fusion") == 100


@pytest.mark.parametrize("stage, counts", [("Dense stereo", True), ("Image matching", True), ("Dense fusion", False), ("SAM3 classification", False)])
def test_a_failed_attempt_counts_only_where_the_next_goes_on_with_it(tmp_path, stage, counts):
    first = StepTimes(tmp_path, "1")
    first.record(stage, 500, failed=True)
    second = _next(tmp_path, "2")
    second.record(stage, 40)
    assert second.seconds(stage) == (540 if counts else 40)


def test_a_killed_run_leaves_its_time_up_to_the_last_sign_of_life(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(step_times.time, "time", lambda: now[0])
    times = StepTimes(tmp_path, "1")
    times.begin("Dense stereo")
    for now[0] in (1010.0, 1400.0, 1410.0):
        times.beat()
    second = _next(tmp_path, "2")
    second.record("Dense stereo", 5)
    assert second.seconds("Dense stereo") == 405


def test_a_new_alignment_replaces_the_times_only_when_it_is_valid(tmp_path):
    first = StepTimes(tmp_path, "1")
    for name in ("Feature extraction", "Sparse reconstruction", "Dense stereo", "SAM3 classification"):
        first.record(name, 100)
    second = _next(tmp_path, "2")
    second.start_alignment()
    second.continues_database(True)
    second.record("Feature extraction", 3)
    second.record("Sparse reconstruction", 50, failed=True)
    assert (second.stages["Sparse reconstruction"]["seconds"], second.stages["SAM3 classification"]["seconds"]) == (100, 100)
    third = _next(tmp_path, "3")
    third.start_alignment()
    third.continues_database(True)
    third.record("Feature extraction", 2)
    third.record("Sparse reconstruction", 60)
    third.publish()
    assert {name: entry["seconds"] for name, entry in third.stages.items()} == {"Feature extraction": 105, "Sparse reconstruction": 60}
    fourth = _next(tmp_path, "4")
    fourth.start_alignment()
    fourth.continues_database(False)
    fourth.record("Feature extraction", 90)
    fourth.publish()
    assert fourth.seconds("Feature extraction") == 90


def test_switched_off_steps_disappear_and_the_rest_of_the_run_is_kept(tmp_path):
    first = StepTimes(tmp_path, "1")
    for name in ("Dense fusion", "SAM3 classification", "Depth prior", "Indoor cleanup"):
        first.record(name, 100)
    first.finish_run(450)
    second = _next(tmp_path, "2")
    second.replaced_from("refinement")
    second.record("Depth prior", 10)
    second.finish_run(12)
    assert {name: entry["seconds"] for name, entry in second.stages.items()} == {
        "Dense fusion": 100, "SAM3 classification": 100, "Depth prior": 10, OTHER_PROCESSING: 2}


def test_an_unwritable_file_never_stops_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(step_times, "_write", lambda *a: (_ for _ in ()).throw(OSError("full")))
    StepTimes(tmp_path, "1").record("Dense stereo", 5)
    assert "could not be written" in capsys.readouterr().out


# ---- the pipeline ----


@pytest.fixture
def quick(tmp_path, monkeypatch):
    for name in ("_count_points", "_attach_fine_terms", "_attach_instances", "_snapshot_instances_safely", "write_result_record", "_cache_after_sam",
                 "_refine_after_classification", "_indoor_cleanup_stage", "_level_fill_stage", "_window_filter_stage", "_class_refine_stage",
                 "_lines3d_stage", "_compact_completed_project"):
        monkeypatch.setattr(pipeline, name, lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "_join_outside", lambda args, *_a: str(args.classes_json))
    monkeypatch.setattr(pipeline, "_filter_stereo_workspace", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "_open_stereo_maps", lambda *a: ([], 1))
    monkeypatch.setattr(pipeline, "_is_georeferenced", lambda _outdir: False)
    seconds, colmap = {}, _fake_run([])

    def command(cmd, *, summary=None, stage=None, allow_failure=False, **options):
        spent, code = seconds.get(stage, (1.0, 0))
        colmap([str(part) for part in cmd], **options)
        if summary is not None and stage:
            summary.record_stage(stage, spent, **({"failed": True} if code else {}))
        if code and not allow_failure:
            sys.exit("failed")
        return SimpleNamespace(returncode=code)

    def go(*arguments, **spent):
        seconds.clear()
        seconds.update({name.replace("_", " "): value for name, value in spent.items()})
        _restart(tmp_path, monkeypatch, "--control-points-mode", "none", "--class-set", "indoor", *arguments, run=command)

    return go


def _seconds(project: Path, stage: str) -> float:
    return StepTimes(project, data=step_times._read(project / "reports" / step_times.FILE), save=False).seconds(stage)


def test_a_crash_in_the_depth_maps_and_two_continued_runs(quick, tmp_path):
    """The case behind this record: the maps took hours, the run that finished found them ready."""
    with pytest.raises(SystemExit):
        quick(Dense_stereo=(32000.0, 7), Sparse_reconstruction=(3800.0, 0))
    dense = tmp_path / "products/dense"
    (dense / "stereo").mkdir(exist_ok=True)
    for name in ("patch-match.cfg", "fusion.cfg"):
        (dense / "stereo" / name).write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        quick("--resume-dense-stereo", Dense_stereo=(14.0, 0), Dense_fusion=(300.0, 1))
    quick("--resume-dense-stereo", Dense_stereo=(7.0, 0), Dense_fusion=(6800.0, 0))
    (dense / "fused.ply.vis").write_bytes(b"vis")
    quick("--resume-classification", SAM3_classification=(12000.0, 0))
    assert _seconds(tmp_path, "Dense stereo") == 32021 and _seconds(tmp_path, "Dense fusion") == 6800
    assert _seconds(tmp_path, "Sparse reconstruction") == 3800 and _seconds(tmp_path, "SAM3 classification") == 12000
    shown = step_times.summary(tmp_path)
    assert shown["groups"]["Dichte Punktwolke"] == pytest.approx(38822, abs=2)
    assert shown["total_seconds"] == pytest.approx(sum(shown["groups"].values()))
    quick(Dense_stereo=(5000.0, 0))  # from the beginning: nothing of the old maps is used
    assert _seconds(tmp_path, "Dense stereo") == 5000


def test_the_estimate_learns_the_whole_time_or_nothing(tmp_path):
    now = [0.0]
    learned = []

    def estimator():
        made = ProgressEstimator([("dense_stereo", 10)], RateStore(None), clock=lambda: now[0])
        made.rates.update = lambda name, seconds, units: learned.append(seconds)
        return made

    for earlier in ({"Dense stereo": 990.0}, {}):
        progress = SimpleNamespace(estimator=estimator())
        summary = SimpleNamespace(times=SimpleNamespace(open=earlier))
        pipeline._count_earlier_parts(progress, summary, dense_stereo="Dense stereo")
        progress.estimator.start_stage("dense_stereo")
        now[0] += 10
        progress.estimator.finish_stage()
    assert learned == [1000.0]


# ---- projects without the record ----


def test_reports_of_several_runs_follow_the_same_rules(tmp_path):
    _metrics(tmp_path, "01T10", {"Sparse reconstruction": 500, "Preparing control points": 20}, 600, "Waiting for control points")
    _metrics(tmp_path, "01T12", {"Dense stereo": 900, "Dense fusion": 90, "SAM3 classification": 300, "Depth prior": 50, "Splat": 70}, 1500)
    _metrics(tmp_path, "02T10", {"Depth prior": 40, "Indoor cleanup": 30}, 80, refined_from_cache="x")
    groups = step_times.summary(tmp_path)["groups"]
    assert groups == {"Ausrichtung": 500, "Passpunkte": 20, "Dichte Punktwolke": 990, "Klassifizierung": 300, "Verbessern & filtern": 70, "Übrige Schritte": 90}


def _log(path: Path, sections: list[tuple[str, str, str, str]]) -> None:
    lines = []
    for command, first, last, end in sections:
        lines += [f">>> C:\\colmap\\COLMAP.bat {command} --x y"] + [f"I202612{moment}.000000 1 x.cc:1] line" for moment in (first, last)] + ([end] if end else [])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _crashed(project: Path) -> None:
    """The dense cloud was made by runs that wrote no report."""
    def utc(day, hour):
        return datetime.fromisoformat(f"2026-12-{day}T{hour}:00:00").astimezone(timezone.utc).isoformat()

    _metrics(project, "01T10", {"Sparse reconstruction": 500}, 1500, "Waiting for control points")
    _metrics(project, "02T10", {"SAM3 classification": 300}, 310, classification_resumed=True)
    for name, start, end in (("01T10", utc("01", "10"), utc("01", "11")), ("02T10", utc("02", "10"), utc("02", "11"))):
        file = project / "reports" / f"run_metrics_{name}.json"
        file.write_text(json.dumps({**json.loads(file.read_text(encoding="utf-8")), "started_at": start, "finished_at": end}), encoding="utf-8")
    _log(project / "reports/pipeline.log", [
        ("bundle_adjuster", "01 10:20:00", "01 10:30:00", ""),
        ("image_undistorter", "01 10:36:40", "01 10:40:00", ""),
        ("patch_match_stereo", "01 12:00:00", "01 20:00:00", "Command failed with exit code 5: x"),
        ("patch_match_stereo", "01 20:10:00", "01 20:11:00", ""),
        ("stereo_fusion", "01 20:12:00", "01 20:13:00", ""),
        ("patch_match_stereo", "01 20:20:00", "01 20:20:10", ""),
        ("stereo_fusion", "01 20:21:00", "01 22:21:00", "I20261201 22:21:30.000000 1 mvs.cc:395] Writing output: \"fused.ply\""),
        ("patch_match_stereo", "03 12:00:00", "03 20:00:00", ""),  # after the last finished run
    ])
    report = project / "reports/apriltag_report.json"
    report.write_text("{}", encoding="utf-8")
    moment = datetime.fromisoformat("2026-12-01T10:35:00").timestamp()
    os.utime(report, (moment, moment))


def test_the_command_adds_what_the_log_proves_once_and_keeps_the_old_files(tmp_path):
    _crashed(tmp_path)
    result = step_times.backfill(tmp_path)
    stages = {name: entry["seconds"] for name, entry in result["stages"].items()}
    assert stages["Dense stereo"] == 8 * 3600 + 60 + 10 and stages["Dense fusion"] == 7230
    assert stages["AprilTags"] == 400 and stages[step_times.OTHER_ALIGNMENT] == 600
    assert "line" in result["stages"]["Dense stereo"]["evidence"]
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert step_times.backfill(tmp_path)["changed"] == []
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def test_without_proof_nothing_is_added(tmp_path):
    _crashed(tmp_path)
    (tmp_path / "reports/pipeline.log").write_text("nothing here\n", encoding="utf-8")
    stages = step_times.backfill(tmp_path)["stages"]
    assert "Dense stereo" not in stages and "Dense fusion" not in stages and "AprilTags" not in stages
    with pytest.raises(SystemExit):
        step_times.backfill(tmp_path / "empty")


def test_a_dry_run_writes_nothing(tmp_path):
    _crashed(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    assert step_times.backfill(tmp_path, dry_run=True)["changed"] and sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("photos, total", [(["a", "b"], 11060.0), (["a", "other"], 3670.0)])
def test_the_masks_a_splat_took_over_count_only_with_the_same_photos(tmp_path, photos, total):
    _metrics(tmp_path, "01T10", {"Sparse reconstruction": 500}, 500)
    folder = tmp_path / "products/splat"
    data = {**_meta(folder), "photos": ["a", "b"], "timings_s": {"masks": 0.0, "train": 3670.0}, "total_s": 3670.0, "created_at": "now"}
    (folder / "splat_meta.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / "work").mkdir()
    (folder / "work/steps.json").write_text(json.dumps({"masks": {"signature": "s", "seconds": 0.0, "result": None}, "done_fine": {"inputs": "i", "meta": data}}), encoding="utf-8")
    (tmp_path / "project.samcloud.yml").write_text(yaml.safe_dump({"settings": {"splat": {"enabled": True}}}), encoding="utf-8")
    earlier = tmp_path / "earlier.json"
    earlier.write_text(json.dumps({"photos": photos, "timings_s": {"masks": 7390.0}}), encoding="utf-8")
    step_times.backfill(tmp_path, splat_metas=[earlier])
    assert step_times.summary(tmp_path)["groups"][SPLAT] == total
    steps = json.loads((folder / "work/steps.json").read_text(encoding="utf-8"))
    assert steps["masks"]["seconds"] == (7390.0 if total > 5000 else 0.0) and steps["done_fine"]["meta"]["total_s"] == total
    if total > 5000:
        (kept,) = (tmp_path / "reports").glob("before_step_times_*/products/splat/splat_meta.json")
        assert json.loads(kept.read_text(encoding="utf-8"))["total_s"] == 3670.0
        assert step_times.backfill(tmp_path, splat_metas=[earlier])["changed"] == []


# ---- what is shown ----


def test_a_step_that_runs_now_has_no_finished_time(tmp_path):
    _metrics(tmp_path, "01T10", {"Sparse reconstruction": 500}, 500)
    reports = tmp_path / "reports"
    (reports / "dxf_run_metrics.json").write_text(json.dumps({"status": "completed", "total_seconds": 1449.0, "step_seconds": {"Export DXF": 1449.0}}), encoding="utf-8")
    assert step_times.summary(tmp_path)["groups"][DXF] == 1449
    progress = reports / "progress.json"
    progress.write_text(json.dumps({"stage": "DXF/IFC export", "updated_at": time.time()}), encoding="utf-8")  # the second storey
    shown = step_times.summary(tmp_path)
    assert DXF not in shown["groups"] and shown["running"] == [DXF] and shown["total_seconds"] == 500
    from samcloud.report.collect import _Builder, _runtimes

    data = _runtimes(_Builder(tmp_path, "runtimes", {})).data  # the protocol says the same
    assert data["running"] == [DXF] and [step["name"] for step in data["steps"]] == ["Sparse reconstruction"]
    progress.write_text(json.dumps({"stage": "DXF/IFC export", "updated_at": time.time() - 7200}), encoding="utf-8")  # crashed long ago
    assert step_times.summary(tmp_path)["running"] == []


def test_overview_and_protocol_show_the_same(tmp_path):
    from samcloud.app.pages.home import _processing_time_summary
    from samcloud.report.collect import collect_protocol_data

    _crashed(tmp_path)
    (tmp_path / "project.samcloud.yml").write_text(yaml.safe_dump({"project": {"name": "x"}, "settings": {}}), encoding="utf-8")
    step_times.backfill(tmp_path)
    overview = _processing_time_summary(tmp_path)
    data = collect_protocol_data(tmp_path).sections["runtimes"].data
    assert data["total_seconds"] == overview["total_seconds"] == pytest.approx(sum(step["seconds"] for step in data["steps"]), abs=1)
    assert next(step for step in data["steps"] if step["name"] == "Dense stereo")["seconds"] == 28870


def test_the_protocol_names_the_drawings_of_a_scan(tmp_path):
    """The job file holds only the last job; the hours of the others stood under "Other steps"."""
    from samcloud.report.collect import collect_protocol_data

    config = {"project": {"name": "x"}, "acquisition": {"type": "scan"}, "settings": {}}
    (tmp_path / "project.samcloud.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    _metrics(tmp_path, "01T10", {"Scan import": 500, "Scan classification": 900, "DXF/IFC": 20000, "AI review": 725}, 22225)
    (tmp_path / "reports/dxf_run_metrics.json").write_text(json.dumps(
        {"status": "completed", "total_seconds": 30.0, "step_seconds": {"Export DXF": 10.0, "Export IFC": 20.0}}), encoding="utf-8")
    shown = step_times.summary(tmp_path)
    data = collect_protocol_data(tmp_path).sections["runtimes"].data
    steps = {step["name"]: step["seconds"] for step in data["steps"]}
    assert (steps["DXF/IFC"], steps["AI review"], steps["Other steps"]) == (20000, 725, 100)
    assert data["total_seconds"] == shown["total_seconds"] == sum(steps.values()) == 22225
    assert steps["DXF/IFC"] + steps["AI review"] == shown["groups"][DXF]


@pytest.mark.parametrize("total, names", [(30.0, ["Export DXF", "Export IFC"]), (40.0, ["Export DXF", "Export IFC", "DXF/IFC"]), (100.0, ["DXF/IFC"])])
def test_the_rows_of_the_drawings_add_up_to_their_time(tmp_path, total, names):
    from samcloud.report.collect import collect_protocol_data

    _metrics(tmp_path, "01T10", {"Sparse reconstruction": 500}, 500)
    (tmp_path / "project.samcloud.yml").write_text(yaml.safe_dump({"project": {"name": "x"}, "settings": {}}), encoding="utf-8")
    (tmp_path / "reports/dxf_run_metrics.json").write_text(json.dumps(
        {"status": "completed", "total_seconds": total, "step_seconds": {"Export DXF": 10.0, "Export IFC": 20.0}}), encoding="utf-8")
    data = collect_protocol_data(tmp_path).sections["runtimes"].data
    assert [step["name"] for step in data["steps"]] == ["Sparse reconstruction", *names]
    assert sum(step["seconds"] for step in data["steps"]) == data["total_seconds"] == 500 + total


def test_a_run_behind_the_finished_cloud_keeps_every_earlier_time(tmp_path):
    first = StepTimes(tmp_path, "1")
    for name in ("Dense fusion", "SAM3 classification", "Indoor cleanup", "LAS export"):
        first.record(name, 100)
    first.finish_run(450)
    second = _next(tmp_path, "2")
    second.take_over_cloud()
    second.record("LAS export", 7)
    second.finish_run(10)
    assert {name: entry["seconds"] for name, entry in second.stages.items()} == {
        "Dense fusion": 100, "SAM3 classification": 100, "Indoor cleanup": 100, OTHER_PROCESSING: 53, "LAS export": 7}


def test_the_run_report_feeds_the_record(tmp_path):
    summary = RunSummary(tmp_path / "products", {})
    summary.times = StepTimes(tmp_path, "1")
    summary.record_stage("Dense stereo", 12.0)
    assert _seconds(tmp_path, "Dense stereo") == 12


def test_reused_step_never_overwrites_real_duration(tmp_path):
    first = StepTimes(tmp_path, "1")
    first.record("SAM3 classification", 420.0)
    second = _next(tmp_path, "2")
    second.record("SAM3 classification", 0.0)
    assert second.seconds("SAM3 classification") == 420.0


def test_dxf_recompute_keeps_previous_real_step_durations(tmp_path):
    from samcloud.app.pages.home import _processing_time_summary
    from samcloud.dxf.jobs import write_dxf_run_metrics
    from samcloud.engine.auto_dxf import _combine_metrics

    _metrics(tmp_path, "01T10", {"Sparse reconstruction": 500}, 500)
    StepTimes.load(tmp_path, "1").record("Sparse reconstruction", 500)
    write_dxf_run_metrics(tmp_path, {
        "action": "run_all", "level": "EG", "status": "completed",
        "started_at": "2030-01-01T00:00:00+00:00", "finished_at": "2030-01-01T00:02:00+00:00",
        "total_seconds": 120.0,
        "step_seconds": {"Build orthophoto": 40.0, "Segment orthophoto": 50.0, "Generate clean plan": 20.0,
                         "Refine openings": 6.0, "Export DXF": 4.0},
    })
    write_dxf_run_metrics(tmp_path, {
        "action": "run_all", "level": "EG", "status": "completed",
        "started_at": "2030-01-01T01:00:00+00:00", "finished_at": "2030-01-01T01:00:05+00:00",
        "total_seconds": 5.0,
        "step_seconds": {"Build orthophoto": 0.0, "Segment orthophoto": 0.0, "Generate clean plan": 0.0,
                         "Refine openings": 0.0, "Export DXF": 4.8},
        "reused_steps": ["Build orthophoto", "Segment orthophoto", "Generate clean plan", "Refine openings"],
    })
    saved = json.loads((tmp_path / "reports" / "dxf_run_metrics.json").read_text(encoding="utf-8"))
    assert saved["step_seconds"]["Build orthophoto"] == 40.0
    assert saved["step_seconds"]["Segment orthophoto"] == 50.0
    assert saved["step_seconds"]["Export DXF"] == 4.8
    assert saved["total_seconds"] >= 120.8

    # Rerun of same storey inside _combine_metrics must not double-count reused steps.
    run1 = {"level": "EG", "status": "completed", "started_at": "t0", "finished_at": "t1",
            "total_seconds": 100.0, "step_seconds": {"Build orthophoto": 40.0, "Export DXF": 60.0}}
    run2 = {"level": "EG", "status": "completed", "started_at": "t1", "finished_at": "t2",
            "total_seconds": 10.0, "step_seconds": {"Build orthophoto": 40.0, "Export DXF": 10.0},
            "reused_steps": ["Build orthophoto"]}
    _combine_metrics(tmp_path, [run1, run2], ["EG", "EG"])
    combined = json.loads((tmp_path / "reports" / "dxf_run_metrics.json").read_text(encoding="utf-8"))
    assert combined["step_seconds"]["Build orthophoto"] == 40.0
    assert combined["step_seconds"]["Export DXF"] == 70.0

    # When only 0.0 s of a reused DXF export exists on disk, home summary reports reused_unrecorded.
    legacy = tmp_path / "legacy"
    (legacy / "reports").mkdir(parents=True, exist_ok=True)
    _metrics(legacy, "01T10", {"Sparse reconstruction": 500}, 500)
    (legacy / "reports" / "dxf_run_metrics.json").write_text(json.dumps({
        "status": "completed", "total_seconds": 0.0, "step_seconds": {"Build orthophoto": 0.0, "Export DXF": 0.0},
    }), encoding="utf-8")
    summary = _processing_time_summary(legacy)
    assert summary is not None and summary["dxf_pending"] is False and summary["dxf_reused_unrecorded"] is True
