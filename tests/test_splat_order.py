# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The splat comes after classification and filters and before the exports, on every route through the pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from samcloud.engine import pipeline
from samcloud.engine.eta import ProgressEstimator, RateStore
from samcloud.splat import finished_cloud, meta, run, scene, source, trainer
from test_control_point_pipeline import _fake_run, _restart
from test_splat_finished import _cloud, _photos, room  # noqa: F401 - fixture
from test_splat_staging import _keep_work, _project, fake_run  # noqa: F401 - fixture
from test_window_filter_pipeline import _project as workspace, _run as refine, only_window_filter  # noqa: F401 - fixture

FILTERS = ["_indoor_cleanup_stage", "_level_fill_stage", "_window_filter_stage", "_class_refine_stage", "_lines3d_stage"]
TAIL = ["SAM3 classification", "_refine_after_classification", *FILTERS, "Splat", "LAS export", "_compact_completed_project"]


@pytest.fixture(autouse=True)
def few_photos_judge(monkeypatch):
    monkeypatch.setattr(finished_cloud, "MAX_PHOTOS", 6)  # what comes back is tested in test_splat_finished


@pytest.fixture
def steps(tmp_path, monkeypatch):
    """Every step only notes its name; the splat step says whether the mirror masks are still there."""
    seen: list[str] = []
    colmap = _fake_run([])

    def note(name, result=None):
        monkeypatch.setattr(pipeline, name, lambda *a, **k: seen.append(name) or result)

    def refine(args, dense_dir, *_args, **_kwargs):
        seen.append("_refine_after_classification")
        (dense_dir / "sam_mirror").mkdir(exist_ok=True)

    def command(cmd, *, stage=None, **options):
        if "samcloud.splat.run" in cmd:
            assert "--keep-current" in cmd and Path(cmd[cmd.index("--mirror-masks") + 1]).is_dir()
        seen.append(stage)
        colmap([str(part) for part in cmd], **options)
        return SimpleNamespace(returncode=0)

    for name in (*FILTERS, "_compact_completed_project"):
        note(name)
    for name in ("_count_points", "_attach_fine_terms", "_attach_instances", "_snapshot_instances_safely", "write_result_record", "_cache_after_sam"):
        monkeypatch.setattr(pipeline, name, lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "_join_outside", lambda args, *_a: str(args.classes_json))
    monkeypatch.setattr(pipeline, "_refine_after_classification", refine)
    monkeypatch.setattr(pipeline, "_is_georeferenced", lambda _outdir: False)
    monkeypatch.setattr(pipeline, "_run_dense_stereo", lambda *a, **k: seen.append("Dense stereo") or [])
    (tmp_path / "project.samcloud.yml").write_text(yaml.safe_dump({"settings": {"splat": {"enabled": True}}}), encoding="utf-8")

    def go(*arguments, skip_export=False):
        seen.clear()
        monkeypatch.setattr(sys, "argv", sys.argv)
        original = pipeline._argument_parser

        def parser():
            made = original()
            parse = made.parse_args
            made.parse_args = lambda: _with(parse(), skip_export=skip_export)
            return made

        with monkeypatch.context() as patch:
            patch.setattr(pipeline, "_argument_parser", parser)
            _restart(tmp_path, monkeypatch, "--control-points-mode", "none", *arguments, run=command)
        return list(seen)

    return go


def _with(args, **values):
    for name, value in values.items():
        setattr(args, name, value)
    return args


def _tail(seen):
    return [name for name in seen if name in TAIL]


@pytest.mark.parametrize("kind", ["indoor", "outdoor"])
def test_a_normal_run_and_every_continued_one(steps, tmp_path, kind):
    options = ["--class-set", kind]
    seen = steps(*options)
    assert _tail(seen) == TAIL and seen.index("Dense fusion") < seen.index("SAM3 classification")
    dense = tmp_path / "products/dense"
    assert not (dense / "sam_mirror").exists()  # kept for the splat, removed after it
    (dense / "fused.ply.vis").write_bytes(b"vis")
    (dense / "stereo").mkdir(exist_ok=True)
    for name in ("patch-match.cfg", "fusion.cfg"):
        (dense / "stereo" / name).write_text("", encoding="utf-8")
    for route in ("--resume-classification", "--resume-dense-stereo", "--reclassify"):
        for capture in ("camera", "panorama_360", "drone_gps"):
            (dense / "images").mkdir(exist_ok=True)
            (dense / "images" / "image.jpg").write_bytes(b"image")
            assert _tail(steps(*options, route, "--capture-type", capture)) == TAIL, (route, capture)
            assert not (dense / "sam_mirror").exists()


def test_the_run_without_an_export(steps):
    assert _tail(steps(skip_export=True)) == [name for name in TAIL if name != "LAS export"]


def test_step_6_again_from_the_processing_cache(steps, tmp_path, monkeypatch):
    from samcloud.engine import processing_cache as cache_module

    cache = cache_module.cache_directory(tmp_path)
    for name in ("sparse", "stereo/depth_maps"):
        (cache / "dense" / name).mkdir(parents=True)
    (cache / cache_module.SAM_CLOUD).write_bytes(b"ply")
    (cache / cache_module.MANIFEST).write_text(json.dumps({"class_set": "indoor", "files": {"images": 3}, "created_at": "x"}), encoding="utf-8")
    seen = steps("--class-set", "indoor", "--refine-from-cache")
    assert _tail(seen) == TAIL[1:] and (cache / "dense/sam_mirror").is_dir()  # the masks of the cache stay


def test_after_the_control_points_the_same_steps_follow():
    import inspect

    for function in (pipeline._resume_after_control_points, pipeline._resume_automatic_control_points, pipeline._resume_dense_stereo, pipeline._resume_classification):
        text = inspect.getsource(function)
        assert "_classify_and_finish(" in text and "_splat" not in text


@pytest.mark.parametrize("enabled", [True, False])
def test_mirror_masks_live_until_the_splat_only(tmp_path, monkeypatch, only_window_filter, enabled):  # noqa: F811
    dense, _ = workspace(tmp_path)
    (tmp_path / "project.samcloud.yml").write_text(yaml.safe_dump({"settings": {"splat": {"enabled": enabled}}}), encoding="utf-8")
    (dense / "sam_mirror").mkdir()
    monkeypatch.setattr(pipeline, "_splat_requested", lambda args: enabled)
    refine(tmp_path, dense, class_set="outdoor")
    assert (dense / "sam_mirror").is_dir() == enabled


def test_a_failed_splat_step_removes_the_masks_too(tmp_path, monkeypatch):
    project = _project(tmp_path)
    (project / "products/dense/sam_mirror").mkdir()
    monkeypatch.setattr(pipeline, "_splat_requested", lambda args: True)
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("gone")))
    summary = SimpleNamespace(settings={})
    pipeline._splat_stage(SimpleNamespace(outdir=str(project / "products")), summary, None, project / "products/dense")
    assert summary.settings["splat"] == "failed" and not (project / "products/dense/sam_mirror").exists()


def test_the_plan_ends_with_the_splat_and_drops_one_that_stays(tmp_path, monkeypatch):
    args = SimpleNamespace(outdir=str(tmp_path), splat=True, capture_type="camera", class_set="indoor", control_points_mode="none",
                           stop_after_alignment=False, geometry_refinement="1", gpu="1", classification_engine="sam3")
    names = [name for name, _ in pipeline._build_estimator(args, 10, {}, resume=False, dense_max_image_size=1000).plan]
    assert names[-1] == "splat" and names.index("classification") < names.index("geometry_refinement") < names.index("splat")
    args.outdir = str(tmp_path / "products")
    (tmp_path / "project.samcloud.yml").write_text(yaml.safe_dump({"settings": {"splat": {"enabled": True}}}), encoding="utf-8")
    monkeypatch.setattr(meta, "stays", lambda project, quality: True)
    for option, planned in (("resume_classification", False), ("reclassify", False), ("resume_dense_stereo", True)):
        plan = pipeline._build_estimator(SimpleNamespace(**vars(args), **{option: True}), 10, {}, resume=True, dense_max_image_size=1000).plan
        assert ("splat" in dict(plan)) is planned, option


@pytest.mark.parametrize("photos, learned", [(100, [44.0]), (0, [])])
def test_a_splat_nobody_planned_teaches_the_time_per_photo_or_nothing(tmp_path, monkeypatch, photos, learned):
    """Switched on while the run works, or made again although one was there."""
    products = tmp_path / "products"
    products.mkdir()
    if photos:
        (products / "image_list.txt").write_text("a.jpg\n" * photos, encoding="utf-8")
    now, rates = [0.0], []
    estimator = ProgressEstimator([("classification", 100)], RateStore(None), photos=photos or None, clock=lambda: now[0])
    monkeypatch.setattr(estimator.rates, "update", lambda name, seconds, units: rates.append((name, seconds / units)))
    monkeypatch.setattr(pipeline, "_splat_requested", lambda args: True)
    made = iter([{}, {"created_at": "now", "total_s": 4400.0}])
    monkeypatch.setattr(pipeline, "_splat_meta", lambda args: next(made))
    tracker, seen = pipeline.ProgressTracker(tmp_path / "progress.json", estimator), []

    def look(*_args, **_kwargs):
        for _ in range(3):
            tracker.write(force=True)
            seen.append(json.loads(tracker.path.read_text(encoding="utf-8")))
            now[0] += 1000
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline, "run", look)
    tracker.begin("classification")
    now[0] += 300
    estimator.update(99, 100)
    tracker.write(force=True)
    before = json.loads(tracker.path.read_text(encoding="utf-8"))["percent"]
    pipeline._splat_stage(SimpleNamespace(outdir=str(products)), SimpleNamespace(settings={}), tracker, None)
    assert [rate for name, rate in rates if name == "splat"] == learned
    percents = [before, *(item["percent"] for item in seen)]
    assert percents == sorted(percents) and before > 90 and seen[0]["stage_key"] == "splat"


def test_a_splat_switched_off_during_the_run_leaves_the_estimate(tmp_path, monkeypatch):
    estimator = ProgressEstimator([("classification", 100), ("splat", 100)], RateStore(None))
    monkeypatch.setattr(pipeline, "_splat_requested", lambda args: False)
    pipeline._splat_stage(SimpleNamespace(outdir=str(tmp_path / "products")), SimpleNamespace(settings={}),
                          pipeline.ProgressTracker(tmp_path / "progress.json", estimator), None)
    assert estimator._find("splat").status == "skipped"


@pytest.mark.parametrize("reason, message", [("gsplat_missing", "gsplat installation"), ("no_gpu", "NVIDIA graphics card")])
def test_automatic_splat_skips_an_unavailable_trainer(tmp_path, monkeypatch, capsys, reason, message):
    from samcloud.core.project_manager import ProjectManager

    project = ProjectManager(tmp_path).create_project("Site", "D:/photos")
    key = f"splat.trainer.{reason}"
    monkeypatch.setattr(trainer, "availability", lambda kind: {"ok": False, "reason_key": key, "path": "tools/gsplat"})

    def command(cmd, **kwargs):
        monkeypatch.setattr(sys, "argv", cmd[2:])
        return SimpleNamespace(returncode=run.main())

    monkeypatch.setattr(pipeline, "run", command)
    estimator = ProgressEstimator([("splat", 20)], RateStore(None))
    tracker = pipeline.ProgressTracker(tmp_path / "progress.json", estimator)
    summary = SimpleNamespace(settings={})
    pipeline._splat_stage(SimpleNamespace(outdir=project / "products"), summary, tracker)
    assert summary.settings == {"splat": "skipped"}
    assert estimator._find("splat").status == "skipped"
    status = meta.load_splat_status(project)
    assert status["state"] == "skipped" and status["message_key"] == key
    output = capsys.readouterr()
    assert "splat skipped" in output.out and message in output.out and "Processing continues" in output.out
    assert "failed" not in output.err


def test_the_percentage_never_goes_back(tmp_path):
    now = [0.0]
    estimator = ProgressEstimator([("classification", 1000), ("geometry_refinement", 1000), ("splat", 1000)], RateStore(None), clock=lambda: now[0])
    tracker, seen = pipeline.ProgressTracker(tmp_path / "progress.json", estimator), []
    for key in ("classification", "geometry_refinement", "splat"):
        tracker.begin(key)
        for part in range(1, 5):
            now[0] += estimator.rates.rate(key) * 250
            estimator.update(part, 4)
            tracker.write(force=True)
            seen.append(json.loads(tracker.path.read_text(encoding="utf-8"))["percent"])
    assert seen == sorted(seen) and seen[-1] > 95


# ---- the run itself ----


def _classified(project, move=0.004):
    walls = source.read_xyz(project / "products/dense/fused.ply")
    _cloud(project / "products/classified/classified.ply", [(walls + np.float32([0, 0, move]), (128, 128, 128), 2)])
    return walls


def test_the_finished_cloud_is_the_default(fake_run):  # noqa: F811
    project, _ = fake_run
    _keep_work(project)
    walls = _classified(project)
    assert run.run_splat(project, "fine") == 0
    data = meta.load_splat_meta(project)
    assert data["start_cloud"] == "finished" and any("filtered" in note for note in data["notes"])
    with np.load(project / "products/splat/work/start_fine.npz") as stored:
        assert np.isin(stored["xyz"][:, 2], walls[:, 2] + np.float32(0.004)).mean() > 0.95


@pytest.mark.parametrize("case", ["missing", "old", "no classes", "broken"])
def test_without_a_usable_classified_cloud_the_dense_one_is_used(fake_run, capsys, case):  # noqa: F811
    project, _ = fake_run
    path = project / "products/classified/classified.ply"
    if case != "missing":
        _classified(project)
    if case == "old":
        (path.parent / "outdated.txt").write_text("x", encoding="utf-8")
    if case == "no classes":
        path.write_bytes((project / "products/dense/fused.ply").read_bytes())
    if case == "broken":
        path.write_bytes(b"nothing")
    assert run.run_splat(project, "compact") == 0
    data = meta.load_splat_meta(project)
    assert data["start_cloud"] == "dense" and any("dense cloud" in note for note in data["notes"])
    assert "starts from the dense cloud" in capsys.readouterr().out


def test_without_depth_points_the_filtered_cloud_is_still_used(fake_run, capsys):  # noqa: F811
    project, _ = fake_run
    _classified(project)
    assert run.run_splat(project, "compact") == 0
    assert meta.load_splat_meta(project)["start_cloud"] == "finished" and "no depth points" in capsys.readouterr().out


@pytest.mark.parametrize("first", ["dense", "finished"])
def test_new_classes_never_make_a_splat_useless(fake_run, first):  # noqa: F811
    project, state = fake_run
    if first == "finished":
        _classified(project)
    assert run.run_splat(project, "compact") == 0
    before, trained = meta.load_splat_meta(project), len(state["trained"])
    assert before["start_cloud"] == first
    if first == "dense":  # as written by an earlier version
        path = project / "products/splat/splat_meta.json"
        path.write_text(json.dumps({key: value for key, value in json.loads(path.read_text(encoding="utf-8")).items() if key not in ("start_cloud", "dense_cloud")}), encoding="utf-8")
    _classified(project, 0.01)
    assert not meta.load_splat_meta(project)["outdated"]
    assert run.run_splat(project, "compact", keep_current=True) == 0
    after = meta.load_splat_meta(project)
    assert after["created_at"] == before["created_at"] and len(state["trained"]) == trained and not after["outdated"]
    assert meta.load_splat_status(project)["state"] == "done"
    assert run.run_splat(project, "compact") == 0 and len(state["trained"]) > trained  # asked for in the app
    assert meta.load_splat_meta(project)["start_cloud"] == "finished"


def test_a_new_dense_cloud_or_a_missing_quality_is_computed(fake_run):  # noqa: F811
    project, state = fake_run
    assert run.run_splat(project, "compact") == 0
    trained = len(state["trained"])
    assert run.run_splat(project, "fine", keep_current=True) == 0 and len(state["trained"]) > trained
    trained, cloud = len(state["trained"]), project / "products/dense/fused.ply"
    content = bytearray(cloud.read_bytes())
    content[-10:] = bytes(10)
    cloud.write_bytes(bytes(content))
    assert run.run_splat(project, "fine", keep_current=True) == 0 and len(state["trained"]) > trained


def test_masks_of_the_classification_are_copied(room, tmp_path):  # noqa: F811
    project, groups = room
    photos = _photos(project)
    moved = tmp_path / "elsewhere"
    (project / "products/dense/sam_mirror").rename(moved)
    for i in range(len(photos.items)):
        photos.mirror(i).unlink(missing_ok=True)
    assert scene.keep_mirrors(photos, moved) > 0
    _, report = finished_cloud.finished_cloud(project, photos, 1.0, lambda p: None)
    assert report["mirror_masks"] > 0


def test_the_time_of_the_person_masks_stays_with_the_result(fake_run, monkeypatch):  # noqa: F811
    project, _ = fake_run
    assert run.run_splat(project, "compact") == 0
    path = project / "products/splat/work/steps.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["masks"]["seconds"] = 7000.0
    path.write_text(json.dumps(record), encoding="utf-8")
    _classified(project)
    assert run.run_splat(project, "compact") == 0
    data = meta.load_splat_meta(project)
    assert data["timings_s"]["masks"] >= 7000 and data["total_s"] >= 7000
