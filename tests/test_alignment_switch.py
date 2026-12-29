# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A restart over a finished project: it stays usable until the new alignment is valid, and never mixes with the old one."""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from colmap_test_model import write_usable_sparse_model
from samcloud.app.processing import reclassification_available
from samcloud.core.sparse_model import resolve_sparse_model
from samcloud.engine import classify, pipeline
from samcloud.engine.processing_cache import MANIFEST, cache_directory, stale_cache_reason
from samcloud.engine.run_summary import RunSummary
from test_control_point_pipeline import _fake_run, _junction, _restart, _write_text_model


def _finished(project: Path) -> Path:
    """What a compacted, finished project with control points keeps."""
    products, reports = project / "products", project / "reports"
    write_usable_sparse_model(products / "sparse" / "0", point_count=5_000)
    write_usable_sparse_model(products / "sparse" / "gcp_adjusted", point_count=5_000)
    (products / "sparse" / "final_model.txt").write_text("gcp_adjusted", encoding="utf-8")
    (products / "sparse" / "features.json").write_text("{}", encoding="utf-8")
    _write_text_model(products / "dense" / "sparse")
    for name in ("dense/fused.ply", "dense/fused.ply.vis", "classified/classified.ply", "depth/depth_points.npz", "depth/free_space.npz"):
        (products / name).parent.mkdir(parents=True, exist_ok=True)
        (products / name).write_bytes(b"old")
    reports.mkdir()
    (products / "georeference.json").write_text(json.dumps({"method": "gcp_bundle_adjustment"}), encoding="utf-8")
    (reports / "control_points_report.json").write_text('{"points": ["old"]}', encoding="utf-8")
    return products


def _state(project: Path) -> dict[str, bytes]:
    return {path.relative_to(project).as_posix(): path.read_bytes()
            for folder in ("products/sparse", "products/dense", "products/classified", "products/depth") for path in (project / folder).rglob("*")
            if path.is_file()} | {name: (project / name).read_bytes() for name in ("products/georeference.json", "reports/control_points_report.json")
                                  if (project / name).is_file()}


def _stopping(step: str, error: BaseException, commands: list):
    normal = _fake_run(commands)

    def run(command, **kwargs):
        if step in command:
            commands.append(command)
            raise error
        return normal(command, **kwargs)
    return run


@pytest.mark.parametrize("step", ["feature_extractor", "exhaustive_matcher", "mapper", "point_filtering", "bundle_adjuster"])
@pytest.mark.parametrize("error", [SystemExit("failed"), KeyboardInterrupt(), RuntimeError("broken")], ids=["exit", "user", "exception"])
def test_a_restart_that_fails_before_the_new_model_changes_nothing(tmp_path, monkeypatch, step, error):
    _finished(tmp_path)
    before, commands = _state(tmp_path), []
    with pytest.raises(type(error)):
        _restart(tmp_path, monkeypatch, "--control-points-mode", "none", run=_stopping(step, error, commands))
    assert step in commands[-1]
    assert _state(tmp_path) == before
    assert reclassification_available(tmp_path)


def test_gps_alignment_failure_changes_nothing(tmp_path, monkeypatch):
    _finished(tmp_path)
    before, commands = _state(tmp_path), []
    monkeypatch.setattr(pipeline, "write_pose_priors_from_gps_ref", lambda *_a, **_k: 0)
    monkeypatch.setattr(pipeline, "pose_prior_count", lambda *_a: 0)
    monkeypatch.setattr(pipeline, "pose_prior_covariance_count", lambda *_a: 0)
    with pytest.raises(SystemExit, match="failed"):
        _restart(tmp_path, monkeypatch, "--capture-type", "drone_gps", "--control-points-mode", "none",
                 run=_stopping("model_aligner", SystemExit("failed"), commands))
    assert commands[-1][1] == "model_aligner" and _state(tmp_path) == before and reclassification_available(tmp_path)


def test_an_unusable_new_model_changes_nothing(tmp_path, monkeypatch):
    _finished(tmp_path)
    before, normal = _state(tmp_path), _fake_run([])

    def run(command, **kwargs):
        if command[1] == "mapper":
            return write_usable_sparse_model(Path(command[command.index("--output_path") + 1]) / "0", point_count=10)
        return normal(command, **kwargs)
    with pytest.raises(SystemExit, match="too small"):
        _restart(tmp_path, monkeypatch, "--control-points-mode", "none", run=run)
    assert _state(tmp_path) == before and reclassification_available(tmp_path)


def test_a_failed_undistortion_is_never_continued_with_the_old_images(tmp_path, monkeypatch):
    products = _finished(tmp_path)
    (products / "dense" / "images").mkdir()
    (products / "dense" / "stereo").mkdir()
    for name in ("patch-match.cfg", "fusion.cfg"):
        (products / "dense" / "stereo" / name).write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        _restart(tmp_path, monkeypatch, "--control-points-mode", "none", run=_stopping("image_undistorter", SystemExit("failed"), []))
    assert pipeline._model_point_count(resolve_sparse_model(products / "sparse")) == 2_000
    assert not reclassification_available(tmp_path)
    args = SimpleNamespace(colmap_bin="colmap")
    monkeypatch.setattr(pipeline, "_run_dense_stereo", lambda *_a, **_k: [])
    monkeypatch.setattr(pipeline, "_fuse_dense", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline, "_classify_and_finish", lambda *_a, **_k: None)
    with pytest.raises(ValueError, match="not replaced completely"):
        pipeline._resume_dense_stereo(args, products, tmp_path / "reports", RunSummary(products, {}), None, {}, 10, 1, 0, products / "c.ply")
    with pytest.raises(ValueError, match="not replaced completely"):
        pipeline._create_pristine_gcp_backups(products / "dense" / "sparse", products / "dense" / "sparse",
                                              products / "dense" / "sparse_pre_gcp", products / "dense" / "sparse_txt_pre_gcp")
    _restart(tmp_path, monkeypatch, "--control-points-mode", "after_alignment")  # the next complete start heals it
    pipeline._require_replaced_cameras(products / "dense")


def _prepared(project: Path) -> Path:
    from samcloud.engine import alignment_switch

    products = _finished(project)
    (products / "dense" / "sparse_pre_gcp").mkdir()
    (products / "dense" / "sparse_pre_gcp" / "old").write_text("old", encoding="utf-8")
    cache_directory(project).mkdir()
    (cache_directory(project) / MANIFEST).write_text("{}", encoding="utf-8")
    staging = alignment_switch.start(products)
    write_usable_sparse_model(staging / "sparse" / "0", point_count=2_000)
    (staging / "georeference.json").write_text('{"new": 1}', encoding="utf-8")
    (staging / "reports" / "gravity_alignment.json").write_text(json.dumps({"aligned_model": str(staging / "sparse" / "0")}), encoding="utf-8")
    return products


def _check_exchanged(products: Path) -> None:
    project = products.parent
    assert not (products / "alignment_new").exists()
    assert pipeline._model_point_count(products / "sparse" / "0") == 2_000 and not (products / "sparse" / "gcp_adjusted").exists()
    (previous,) = (products / "sparse").glob("previous_*")
    assert (previous / "gcp_adjusted" / "points3D.bin").is_file() and (previous / "dense" / "sparse_pre_gcp" / "old").is_file()
    assert json.loads((products / "georeference.json").read_text(encoding="utf-8")) == {"new": 1}
    gravity = json.loads((project / "reports" / "gravity_alignment.json").read_text(encoding="utf-8"))
    assert gravity["aligned_model"] == str(products / "sparse" / "0")
    assert not (project / "reports" / "control_points_report.json").exists()
    (archive,) = (project / "reports").glob("previous_alignment_*")
    assert "old" in (archive / "control_points_report.json").read_text(encoding="utf-8")
    assert json.loads((archive / "georeference.json").read_text(encoding="utf-8"))["method"] == "gcp_bundle_adjustment"
    assert not reclassification_available(project) and "computed again" in stale_cache_reason(project)


def test_a_crash_anywhere_in_the_exchange_is_healed_by_the_next_start(tmp_path, monkeypatch):
    from samcloud.engine import alignment_switch

    class Crash(BaseException):
        pass

    move, moves = alignment_switch._move, []
    for stop in range(1, 40):
        project = tmp_path / str(stop); project.mkdir()
        products, count = _prepared(project), [0]

        def crashing(source, target):
            if source.exists():
                count[0] += 1
                if count[0] == stop:
                    raise Crash
            move(source, target)
        with monkeypatch.context() as patch:
            patch.setattr(alignment_switch, "_move", crashing)
            patch.setattr(alignment_switch, "_swap_back", lambda _products: None)  # the power is gone: nothing runs any more
            try:
                alignment_switch.publish(products)
            except Crash:
                moves.append(stop)
        if stop in moves:
            assert (products / "sparse").exists() or (products / "alignment_new" / "ready.json").is_file()
            assert alignment_switch.finish(products)
        _check_exchanged(products)
        assert not alignment_switch.finish(products)
        if stop not in moves:
            break
    assert len(moves) == 8


@pytest.mark.parametrize("stop", [1, 2])
def test_an_exchange_that_cannot_begin_leaves_the_old_alignment(tmp_path, monkeypatch, stop):
    from samcloud.engine import alignment_switch

    products = _prepared(tmp_path)
    before, move, count = _state(tmp_path), alignment_switch._move, [0]

    def locked(source, target):
        count[0] += 1
        if count[0] == stop:
            raise SystemExit("is open in another program")
        move(source, target)
    monkeypatch.setattr(alignment_switch, "_move", locked)
    with pytest.raises(SystemExit):
        alignment_switch.publish(products)
    assert _state(tmp_path) == before and not alignment_switch.finish(products) and reclassification_available(tmp_path)


def test_every_start_completes_an_interrupted_exchange_first(tmp_path, monkeypatch):
    from samcloud.engine import alignment_switch

    products = _prepared(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(alignment_switch, "finish", lambda _products: False)
        alignment_switch.publish(products)  # stopped right after the sparse folders
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    (products / "image_list.txt").write_text("image.jpg\n", encoding="utf-8")
    with pytest.raises((SystemExit, ValueError)):
        _restart(tmp_path, monkeypatch, "--resume-classification")
    _check_exchanged(products)


def test_the_old_report_and_georeference_survive_the_cleanup(tmp_path, monkeypatch):
    from samcloud.core.storage import compact_project

    products = _finished(tmp_path)
    (tmp_path / "project.samcloud.yml").write_text("{}", encoding="utf-8")
    _restart(tmp_path, monkeypatch, "--control-points-mode", "after_alignment")
    gc.collect()  # sqlite connections of the run
    compact_project(products, {})
    (report,) = (tmp_path / "reports").rglob("control_points_report.json")
    (georeference,) = [path for path in tmp_path.rglob("georeference.json")]
    assert "old" in report.read_text(encoding="utf-8") and report.parent == georeference.parent != tmp_path / "reports"


def test_a_linked_sparse_folder_stops_the_run_at_the_beginning(tmp_path, monkeypatch):
    other = tmp_path / "other"; write_usable_sparse_model(other / "0", point_count=5_000)
    (tmp_path / "products").mkdir(); _junction(tmp_path / "products" / "sparse", other)
    before, commands = {path: path.read_bytes() for path in other.rglob("*") if path.is_file()}, []
    with pytest.raises(SystemExit, match="points to another place"):
        _restart(tmp_path, monkeypatch, "--control-points-mode", "none", run=_fake_run(commands))
    assert commands == [] and {path: path.read_bytes() for path in other.rglob("*") if path.is_file()} == before


def test_control_points_of_a_restart_write_beside_the_finished_project(tmp_path, monkeypatch):
    from synthetic_scene import clone_detections, make_scene
    from test_control_point_pipeline import SETTINGS, _write_points

    from samcloud.engine import alignment_switch

    products = _finished(tmp_path)
    before = _state(tmp_path)
    staging = alignment_switch.start(products)
    scene = make_scene(staging / "sparse")
    control_points, images, text = tmp_path / "control_points", tmp_path / "images", staging / "sparse" / "pre_gcp_txt"
    for folder in (control_points, images, text):
        folder.mkdir()
    _write_points(control_points, scene.references)
    gps_ref = products / "gps_ref.txt"; gps_ref.write_text("synthetic\n", encoding="utf-8")
    origin = np.array([6_371_000.0, 0.0, 0.0])
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_args: {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": origin.tolist()})
    monkeypatch.setattr(pipeline, "coordinates_to_ecef", lambda values, _crs: np.asarray(values, dtype=float) + origin)
    monkeypatch.setattr(pipeline, "enu_rotation_at_ecef", lambda _ecef: np.eye(3))
    monkeypatch.setattr(pipeline, "automatic_detection", lambda *_args, **_kwargs: (clone_detections(scene.detections), {"found": 40, "rejected": 0}))
    result = pipeline._automatic_control_points(scene.model_dir, text, images, control_points, "LOCAL", gps_ref, SETTINGS,
                                                staging / "reports" / "control_points_report.json", rtk=True)
    assert result == staging / "sparse" / "gcp_adjusted" and _state(tmp_path) == before
    alignment_switch.publish(products)
    assert json.loads((products / "georeference.json").read_text(encoding="utf-8"))["source_frame"] == "gcp_local_enu"
    assert json.loads((tmp_path / "reports" / "control_points_report.json").read_text(encoding="utf-8"))["gate"]["passed"]


# ---- files shared with the processing cache ----


def _shared(path: Path, cached: Path, data: bytes = b"cached") -> None:
    path.parent.mkdir(parents=True, exist_ok=True); cached.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data); os.link(path, cached)


def test_label_rasters_never_write_into_the_cache(tmp_path):
    labels, cache = tmp_path / "dense" / "sam_labels", tmp_path / "cache"
    for write in (lambda: classify.blank_old_rasters(labels, ["x"]),
                  lambda: (classify.save_label_raster(labels, "x", np.full((4, 6), 5)), classify.save_mirror_raster(labels, "x", np.zeros((4, 6))))):
        classify.save_label_raster(labels, "x", np.full((4, 6), 3)); classify.save_mirror_raster(labels, "x", np.ones((4, 6), bool))
        files = [labels / "x.png", labels.parent / "sam_mirror" / "x.png"]
        for path in files:
            (cache / path.parent.name).mkdir(parents=True, exist_ok=True)
            (cache / path.parent.name / "x.png").unlink(missing_ok=True); os.link(path, cache / path.parent.name / "x.png")
        before = [path.read_bytes() for path in files]
        write()
        assert [(cache / path.parent.name / "x.png").read_bytes() for path in files] == before
        assert [path.read_bytes() for path in files] != before


@pytest.mark.parametrize("action, names", [
    ("image_undistorter", ["images/a/x.jpg", "sparse/images.bin", "stereo/fusion.cfg"]),
    ("model_converter", ["images.txt"]), ("stereo_fusion", ["fused.ply", "fused.ply.vis"]),
])
def test_colmap_never_writes_into_the_cache(tmp_path, monkeypatch, action, names):
    output = tmp_path / "output"
    for name in names:
        _shared(output / name, tmp_path / "cache" / name)

    def colmap(_command, **_kwargs):
        for name in names:
            with open(output / name, "wb") as file:  # like COLMAP: into the existing file
                file.write(b"new")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(pipeline.subprocess, "run", colmap)
    pipeline.run(["colmap", action, "--output_path", str(output / "fused.ply" if action == "stereo_fusion" else output)])
    assert all((tmp_path / "cache" / name).read_bytes() == b"cached" and (output / name).read_bytes() == b"new" for name in names)


def test_filled_and_cleaned_clouds_never_write_into_the_cache(tmp_path):
    from plyfile import PlyData, PlyElement

    from samcloud.colmap.plane_fill import FillResult, append_to_fused

    ply, vis = tmp_path / "fused.ply", tmp_path / "fused.ply.vis"
    PlyData([PlyElement.describe(np.zeros(1, [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]), "vertex")]).write(str(ply))
    vis.write_bytes(np.array([1], "<u8").tobytes() + np.array([1, 0], "<u4").tobytes())
    before = ply.read_bytes(), vis.read_bytes()
    for path in (ply, vis):
        os.link(path, tmp_path / f"cache_{path.name}")
    append_to_fused(ply, vis, FillResult(np.ones((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)), [[0]], {}))
    assert ((tmp_path / "cache_fused.ply").read_bytes(), (tmp_path / "cache_fused.ply.vis").read_bytes()) == before
    assert len(PlyData.read(str(ply), mmap=False)["vertex"]) == 2 and vis.read_bytes()[:8] == np.array([2], "<u8").tobytes()


def test_a_cache_of_the_older_alignment_is_not_classified(tmp_path, monkeypatch):
    products = tmp_path / "products"; products.mkdir()
    cached = cache_directory(tmp_path) / "dense"; cached.mkdir(parents=True)
    for name in ("fused.ply", "fused.ply.vis"):
        (cached / name).write_bytes(b"old")
    (cached.parent / MANIFEST).write_text("{}", encoding="utf-8")
    _restart(tmp_path, monkeypatch, "--control-points-mode", "after_alignment")
    from samcloud.engine.processing_cache import mark_reclassified

    (products / "dense" / "cloud_outdated.txt").unlink()  # a complete run without a new cache, its cloud cleaned up
    mark_reclassified(tmp_path)  # a later note does not hide the older alignment
    assert "computed again" in stale_cache_reason(tmp_path)
    with pytest.raises(SystemExit, match="computed again"):
        pipeline._reclassify_project(SimpleNamespace(), products, tmp_path / "reports", RunSummary(products, {}), None, products / "c.ply")


# ---- depth points and classified cloud of the older alignment ----


def test_depth_points_of_the_older_alignment_are_not_used(tmp_path, monkeypatch):
    from samcloud.bim.depth_evidence import DepthEvidence
    from samcloud.bim.depth_evidence.plan_use import plan_depth_fingerprint
    from samcloud.bim.room_objects.evidence import _depth_voxels
    from samcloud.ortho.plan import _object_products_fingerprint
    from samcloud.splat import source

    products = _finished(tmp_path)
    points = dict(xyz=np.full((5, 3), 7.0, np.float32), class_id=np.full(5, 2, np.uint8), confidence=np.ones(5), n_views=np.full(5, 9), source=np.ones(5, np.uint8))
    np.savez(products / "depth" / "depth_points.npz", **points)
    np.savez(products / "depth" / "free_space.npz", origin=np.zeros(3), voxel_m=0.1, indices=np.zeros((1, 3)), through=np.ones(1), ending=np.ones(1))
    frame = SimpleNamespace(to_local=lambda xyz: xyz)
    monkeypatch.setattr("samcloud.bim.depth_evidence.core.build_depth_product", lambda *_a, **_k: {"written": False})
    monkeypatch.setattr(source, "read_xyz", lambda _path: np.zeros((1, 3), np.float32))

    def used():
        fused = products / "dense" / "cloud_outdated.txt"
        kept = fused.read_bytes() if fused.is_file() else None
        fused.unlink(missing_ok=True)  # the new cloud is there, only the depth points were not made again
        try:
            return [DepthEvidence.open(tmp_path) is not None, plan_depth_fingerprint(tmp_path, {"use_in_plan": True}) is not None,
                    _depth_voxels(products, frame, 1, 0.0, 9.0)[0] is not None, _object_products_fingerprint(tmp_path) is not None,
                    len(source.read_dense_points(tmp_path)) == 6, source.depth_model(tmp_path) == "unknown"]
        finally:
            if kept is not None:
                fused.write_bytes(kept)
    assert used() == [True] * 6
    _restart(tmp_path, monkeypatch, "--control-points-mode", "after_alignment")
    assert used() == [False] * 6
    assert (products / "depth" / "depth_points.npz").is_file()


def test_the_old_classified_cloud_is_not_exported_with_new_coordinates(tmp_path, monkeypatch):
    from samcloud.app.processing import ProcessingManager

    _finished(tmp_path)
    manager = ProcessingManager(SimpleNamespace(projects=SimpleNamespace(load=lambda _path: {"settings": {}})))
    started: list[int] = []
    monkeypatch.setattr(manager, "_start_export", lambda *_a, **_k: started.append(1))
    monkeypatch.setattr(manager, "_ensure_georeference", lambda _path: None)
    manager.export_las(tmp_path)
    _restart(tmp_path, monkeypatch, "--control-points-mode", "after_alignment")
    with pytest.raises(ValueError, match="(?i)alignment|Ausrichtung"):
        manager.export_las(tmp_path)
    assert started == [1]


# ---- control points: the maps go before the undistortion ----


def test_automatic_control_points_clear_the_maps_before_the_undistortion(tmp_path, monkeypatch):
    products = tmp_path / "products"; dense = products / "dense"
    old = dense / "stereo" / "depth_maps" / "x.bin"; old.parent.mkdir(parents=True); old.write_bytes(b"old")
    images = tmp_path / "images"; images.mkdir()
    monkeypatch.setattr(pipeline, "_rerun_control_points", lambda *_a, **_k: products / "sparse" / "gcp_adjusted")
    monkeypatch.setattr(pipeline, "run", _stopping("image_undistorter", SystemExit("failed"), []))
    args = SimpleNamespace(images=str(images), colmap_bin="colmap", control_points_crs="LOCAL", rtk=False)
    with pytest.raises(SystemExit):
        pipeline._resume_automatic_control_points(args, products, tmp_path / "reports", RunSummary(products, {}), None, {}, 10, 1, 0,
                                                  products / "c.ply", tmp_path / "control_points")
    assert not old.exists()


# ---- environment model: again only for another cloud ----


def test_the_environment_model_is_made_again_only_when_its_inputs_changed(tmp_path, monkeypatch):
    from samcloud.drone import run_environment as module
    from samcloud.engine import auto_dxf

    products = tmp_path / "products"
    for folder in ("classified", "environment"):
        (products / folder).mkdir(parents=True)
    cloud = products / "classified" / "classified.ply"; cloud.write_bytes(b"cloud 1")
    calls: list[bool] = []
    monkeypatch.setattr(module, "run_environment", lambda _project, **kwargs: calls.append(kwargs["resume"]) or {"steps": {}})
    monkeypatch.setattr(auto_dxf, "pipeline_run_completed", lambda *_a: True)
    monkeypatch.setattr(pipeline, "_record_environment_stage", lambda *_a: None)
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", {"enabled": True, "project_dir": tmp_path, "progress_file": None, "started": 0.0,
                                                        "capture_type": "drone_gps", "class_set": "outdoor"})
    pipeline.run_auto_dxf_stage()
    os.utime(cloud, (1, 1)); pipeline.run_auto_dxf_stage()  # written again with the same content
    cloud.write_bytes(b"cloud 2"); pipeline.run_auto_dxf_stage()
    (products / "georeference.json").write_text("{}", encoding="utf-8"); pipeline.run_auto_dxf_stage()
    (products / "environment" / "settings.json").write_text('{"dxf": {"labels": {"enabled": false}}}', encoding="utf-8"); pipeline.run_auto_dxf_stage()
    pipeline.run_auto_dxf_stage()
    assert calls == [False, True, False, False, False, True]


# ---- damaged journal, second start, height correction of a new alignment ----


@pytest.mark.parametrize("content", ["", "{", "[]", "{}"])
def test_a_damaged_journal_never_blocks_the_project(tmp_path, monkeypatch, content):
    from samcloud.engine import alignment_switch

    class Crash(BaseException):
        pass

    move, stop = alignment_switch._move, 0
    while True:
        stop += 1
        project = tmp_path / str(stop); project.mkdir()
        products, before, count = _prepared(project), _state(project), [0]
        for path in (products / "georeference.json", project / "reports" / "control_points_report.json"):
            os.utime(path, (1_000_000_000, 1_000_000_000))  # of an earlier day

        def crashing(source, target):
            if source.exists():
                count[0] += 1
                if count[0] == stop:
                    raise Crash
            move(source, target)
        crashed = False
        with monkeypatch.context() as patch:
            patch.setattr(alignment_switch, "_move", crashing)
            patch.setattr(alignment_switch, "_swap_back", lambda _products: None)
            try:
                alignment_switch.publish(products)
            except Crash:
                crashed = True
        if not crashed:
            break
        (products / "alignment_new" / "ready.json").write_text(content, encoding="utf-8")
        exchanged = not (products / "alignment_new" / "sparse").is_dir()
        assert alignment_switch.finish(products) is exchanged
        if exchanged:
            _check_exchanged_files(products)
        else:
            assert _state(project) == before
        assert not alignment_switch.finish(products)
    assert stop == 9


def _check_exchanged_files(products: Path) -> None:
    assert pipeline._model_point_count(products / "sparse" / "0") == 2_000
    assert json.loads((products / "georeference.json").read_text(encoding="utf-8")) == {"new": 1}
    assert (products.parent / "reports" / "gravity_alignment.json").is_file()
    assert not (products.parent / "reports" / "control_points_report.json").exists()
    assert [path.read_text(encoding="utf-8") for path in (products.parent / "reports").glob("previous_alignment_*/control_points_report.json")] \
        == ['{"points": ["old"]}']


_HOLD = """
import sys
from types import SimpleNamespace
from pathlib import Path
from samcloud.engine import pipeline
args = pipeline._argument_parser().parse_args(["--capture-type", "camera", "--outdir", sys.argv[1]])
with pipeline._only_complete_run(args):
    print("locked", flush=True)
    sys.stdin.read()
"""


def _cli(monkeypatch, products: Path, *extra: str) -> list[str]:
    done: list[str] = []
    monkeypatch.setattr(pipeline, "main", lambda: done.append("main"))
    monkeypatch.setattr(pipeline, "run_auto_dxf_stage", lambda: None)
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "camera", "--outdir", str(products), *extra])
    pipeline.run_cli()
    return done


def test_a_second_complete_run_of_the_same_project_stops_with_a_message(tmp_path, monkeypatch):
    import subprocess

    products = tmp_path / "products"
    first = subprocess.Popen([sys.executable, "-c", _HOLD, str(products)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert first.stdout.readline().strip() == "locked"
        with pytest.raises(SystemExit) as stopped:
            _cli(monkeypatch, products)
        assert "wird bereits verarbeitet" in str(stopped.value) and "already being processed" in str(stopped.value)
        for resume in ("--resume-dense-stereo", "--resume-classification", "--resume-after-control-points", "--reclassify", "--refine-from-cache"):
            assert _cli(monkeypatch, products, resume) == ["main"]
        assert _cli(monkeypatch, tmp_path / "other" / "products") == ["main"]
    finally:
        first.kill(); first.wait()
    assert _cli(monkeypatch, products) == ["main"]  # the killed run left its number behind
    assert _cli(monkeypatch, products) == ["main"]


def test_a_dead_process_blocks_nothing_on_a_drive_without_locks(tmp_path, monkeypatch):
    from samcloud.assistant import history

    monkeypatch.setattr(history, "_try_lock", lambda _handle: False)
    lock = tmp_path / "products" / "pipeline_run.lock"; lock.parent.mkdir()
    lock.write_text(" 999999999 2020-01-01T00:00:00\n", encoding="utf-8")
    assert _cli(monkeypatch, lock.parent) == ["main"]
    with pytest.raises(SystemExit, match=str(os.getpid())):  # the number in the file is that of a living run
        _cli(monkeypatch, lock.parent)


def test_the_height_correction_of_a_new_alignment_leaves_the_finished_project(tmp_path, monkeypatch):
    from samcloud.engine import alignment_switch

    products = _finished(tmp_path)
    old = (products / "georeference.json").read_bytes()
    new = alignment_switch.start(products) / "georeference.json"
    new.write_text("{}", encoding="utf-8")
    model = new.parent / "sparse" / "0"; model.mkdir()
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _path: SimpleNamespace()))
    for name, value in {"camera_intrinsics": {}, "_camera_spread": None, "run_gcp_bundle_adjustment": {"intrinsics": {}}, "quality_gate": (False, [], {}),
                        "populate_review_projections": None, "save_detections": None,
                        "build_control_point_report": {"gate": {"passed": False}, "points": []}}.items():
        monkeypatch.setattr(pipeline, name, lambda *_a, _value=value, **_k: _value)
    detections = {f"P{index}": {"enabled": True, "triangulated_model_xyz": [float(index), 0.0, 0.0]} for index in range(3)}
    references = {name: np.asarray(entry["triangulated_model_xyz"]) for name, entry in detections.items()}
    report = new.parent / "reports" / "control_points_report.json"
    assert pipeline._finish_control_point_adjustment(
        model, tmp_path / "control_points", "EPSG:4978", {"max_gate_iterations": 1}, report, detections, {}, references, references,
        list(detections), rtk=False, use_pose_priors=False, quick_correction={"height_offset_m": 0.04}) is None
    assert json.loads(new.read_text(encoding="utf-8"))["height_offset_m"] == 0.04
    assert json.loads(report.read_text(encoding="utf-8"))["quick_correction"]["applied"] is True
    assert (products / "georeference.json").read_bytes() == old


def test_the_size_record_never_writes_into_the_cache(tmp_path, monkeypatch):
    dense = tmp_path / "products" / "dense"
    _shared(dense / "stereo" / "max_image_size.txt", tmp_path / "cache" / "max_image_size.txt", b"1520")
    monkeypatch.setattr(pipeline, "_filter_stereo_workspace", lambda _dense: [])
    monkeypatch.setattr(pipeline, "_open_stereo_maps", lambda *_a: (_ for _ in ()).throw(SystemExit("recorded")))
    with pytest.raises(SystemExit, match="recorded"):
        pipeline._run_dense_stereo("colmap", dense, {}, 0, 3, 1920, SimpleNamespace(settings={}))
    assert (dense / "stereo" / "max_image_size.txt").read_text(encoding="utf-8").strip() == "1920"
    assert (tmp_path / "cache" / "max_image_size.txt").read_bytes() == b"1520"
