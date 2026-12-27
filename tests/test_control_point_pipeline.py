# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""End-to-end control-point pipeline tests using real pycolmap models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pycolmap
import pytest
import yaml

from samcloud.app import processing
from samcloud.app.pages import settings as settings_page
from samcloud.control_points.repository import save_detections, write_control_points
from samcloud.engine import pipeline
from samcloud.engine.run_summary import RunSummary
from colmap_test_model import write_usable_sparse_model
from synthetic_scene import clone_detections, make_scene


SETTINGS = {"max_marker_reprojection_px": 1.0, "min_projections": 3, "min_points": 3,
            "min_observations_per_point": 2, "observation_outlier_factor": 3.0,
            "max_residual_warning_m": 0.1, "max_gate_iterations": 1}


def _write_points(directory: Path, references: dict[str, np.ndarray]) -> None:
    rows = [{"name": name, "x": xyz[0], "y": xyz[1], "z": xyz[2], "role": "pass" if name.startswith("P") else "control"} for name, xyz in references.items()]
    write_control_points(pd.DataFrame(rows), directory / "control_points.csv")


def _write_text_model(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cameras.txt").write_text("1 PINHOLE 10 10 5 5 5 5\n", encoding="utf-8")
    (directory / "images.txt").write_text("1 1 0 0 0 0 0 0 1 image.jpg\n\n", encoding="utf-8")
    (directory / "points3D.txt").write_text("1 0 0 1 255 255 255 0 1 0\n", encoding="utf-8")
    (directory / "rigs.txt").write_text("1 1 CAMERA 1\n", encoding="utf-8")
    (directory / "frames.txt").write_text("1 1 1 0 0 0 0 0 0 1 CAMERA 1 1\n", encoding="utf-8")


def _fake_run(commands: list[list[str]], cache_states: list[bool] | None = None):
    def run(command, **_kwargs):
        commands.append(command)
        action = command[1]
        if action == "mapper":
            write_usable_sparse_model(Path(command[command.index("--output_path") + 1]) / "0")
        elif action == "image_undistorter":
            output = Path(command[command.index("--output_path") + 1])
            (output / "images").mkdir(parents=True, exist_ok=True)
            _write_text_model(output / "sparse")
        elif action == "model_converter":
            output = Path(command[command.index("--output_path") + 1])
            assert output.is_dir(), "COLMAP requires a pre-existing model_converter output directory"
            _write_text_model(output)
        elif action == "patch_match_stereo":
            workspace = Path(command[command.index("--workspace_path") + 1])
            if cache_states is not None:
                cache_states.append(
                    not (workspace / "stereo" / "depth_maps" / "stale.bin").exists()
                    and not (workspace / "stereo" / "normal_maps" / "stale.bin").exists()
                )
            (workspace / "stereo" / "depth_maps").mkdir(parents=True, exist_ok=True)
        elif action == "stereo_fusion":
            Path(command[command.index("--output_path") + 1]).write_bytes(b"ply")
    return run


def test_after_alignment_stops_after_undistortion_and_text_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"; images.mkdir(); (images / "image.jpg").write_bytes(b"image")
    commands: list[list[str]] = []
    monkeypatch.setattr(pipeline, "run", _fake_run(commands))
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "camera", "--images", str(images), "--outdir", str(tmp_path / "products"), "--control-points-mode", "after_alignment", "--skip-export"])
    pipeline.main()
    actions = [command[1] for command in commands]
    assert "image_undistorter" in actions and "model_converter" in actions
    assert "patch_match_stereo" not in actions


def test_the_licence_record_follows_the_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A new alignment removes its old record, and never speaks for an older SiftGPU cloud while it waits."""
    from samcloud.core.licence_status import licence_status

    images = tmp_path / "images"; images.mkdir(); (images / "image.jpg").write_bytes(b"image")
    products = tmp_path / "products"
    sparse, dense, classified = products / "sparse", products / "dense", products / "classified"
    commands: list[list[str]] = []
    project = {"settings": {"classification": {"class_set": "outdoor"}}}
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    arguments = ["pipeline", "--capture-type", "camera", "--images", str(images), "--outdir", str(products), "--skip-export"]
    monkeypatch.setattr(sys, "argv", [*arguments, "--control-points-mode", "after_alignment"])

    def aborted(command, **_kwargs):
        raise SystemExit("stopped")

    sparse.mkdir(parents=True)
    (sparse / "features.json").write_text('{"commercial": true}', encoding="utf-8")
    monkeypatch.setattr(pipeline, "run", aborted)
    with pytest.raises(SystemExit, match="stopped"):
        pipeline.main()
    assert (sparse / "features.json").exists()  # still the record of the older model, which stays until a new one is valid

    classified.mkdir(); (classified / "classified.ply").write_bytes(b"older SiftGPU result")
    monkeypatch.setattr(pipeline, "run", _fake_run(commands))
    pipeline.main()
    assert json.loads((sparse / "features.json").read_text(encoding="utf-8"))["commercial"] is True
    assert licence_status(tmp_path, project) == {"commercial": False, "reasons": ["features_unrecorded"]}

    summary = RunSummary(products, {})
    pipeline._fuse_dense("colmap", dense, {}, "camera", summary, keep_depth_maps=True)
    assert json.loads((dense / "features.json").read_text(encoding="utf-8"))["commercial"] is True
    assert licence_status(tmp_path, project)["commercial"] is False  # the old classified cloud is still the result
    pipeline._discard_stale_instances(classified / "classified_raw.ply")
    pipeline.write_result_record(classified / "classified.ply", dense, None)
    assert licence_status(tmp_path, project)["commercial"] is True

    # the next alignment uses SiftGPU and waits: the finished cloud keeps its own record
    monkeypatch.setattr(sys, "argv", [*arguments, "--control-points-mode", "after_alignment", "--feature-engine", "siftgpu"])
    pipeline.main()
    assert json.loads((sparse / "features.json").read_text(encoding="utf-8"))["commercial"] is False
    assert licence_status(tmp_path, project)["commercial"] is True
    pipeline._fuse_dense("colmap", dense, {}, "camera", summary, keep_depth_maps=True)
    pipeline.write_result_record(classified / "classified.ply", dense, None)
    assert licence_status(tmp_path, project)["reasons"] == ["siftgpu"]


def _resume_args(control_points: Path) -> SimpleNamespace:
    return SimpleNamespace(control_points_dir=str(control_points), control_points_crs="EPSG:4979", colmap_bin="colmap", skip_export=True)


def test_resume_uses_pristine_backup_clears_cache_and_never_repeats_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outdir, dense, control_points = tmp_path / "products", tmp_path / "products" / "dense", tmp_path / "control_points"
    _write_text_model(dense / "sparse"); _write_text_model(dense / "sparse_txt")
    (dense / "images").mkdir(); (dense / "stereo" / "depth_maps").mkdir(parents=True); (dense / "stereo" / "normal_maps").mkdir()
    control_points.mkdir()
    (dense / "stereo" / "depth_maps" / "stale.bin").write_bytes(b"stale")
    (dense / "stereo" / "normal_maps" / "stale.bin").write_bytes(b"stale")
    commands: list[list[str]] = []; received: list[Path] = []; transformed: list[Path] = []; cache_states: list[bool] = []
    monkeypatch.setattr(pipeline, "run", _fake_run(commands, cache_states)); monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    def georeference(model, *_args, **_kwargs):
        received.append(Path(model)); return ({"scale": 1., "rotation": np.eye(3).tolist(), "translation": [0., 0., 0.], "pairs": 3, "residual_m": {"mean": 0., "p95": 0., "max": 0.}}, {"points": []}, (1., np.eye(3), np.zeros(3)))
    def transform(source, destination, *_args): transformed.append(Path(source)); _write_text_model(Path(destination))
    monkeypatch.setattr(pipeline, "georeference_from_control_points", georeference)
    monkeypatch.setattr(pipeline, "transform_text_model", transform)
    monkeypatch.setattr(pipeline, "_classify_and_finish", lambda *_args: None)
    summary = RunSummary(outdir, {})
    for index in range(2):
        pipeline._resume_after_control_points(_resume_args(control_points), outdir, tmp_path / "reports", summary, None, {}, 10, 1, 0, outdir / "classified.ply")
        if index == 0:
            (dense / "stereo" / "depth_maps" / "stale.bin").write_bytes(b"stale")
            (dense / "stereo" / "normal_maps").mkdir(parents=True, exist_ok=True)
            (dense / "stereo" / "normal_maps" / "stale.bin").write_bytes(b"stale")
    pristine = dense / "sparse_txt_pre_gcp"
    assert received == [pristine, pristine]
    assert transformed == [pristine, pristine]
    assert cache_states == [True, True]
    actions = [command[1] for command in commands]
    assert "patch_match_stereo" in actions and "stereo_fusion" in actions
    assert not {"feature_extractor", "exhaustive_matcher", "mapper", "image_undistorter"}.intersection(actions)


def test_resume_rejects_insufficient_control_points_before_dense_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outdir, dense, control_points = tmp_path / "products", tmp_path / "products" / "dense", tmp_path / "control_points"
    _write_text_model(dense / "sparse"); _write_text_model(dense / "sparse_txt"); (dense / "images").mkdir(); control_points.mkdir()
    commands: list[list[str]] = []
    monkeypatch.setattr(pipeline, "run", _fake_run(commands))
    monkeypatch.setattr(pipeline, "georeference_from_control_points", lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("At least 3 usable control points are required; found 2")))
    with pytest.raises(ValueError, match="At least 3 usable"):
        pipeline._resume_after_control_points(_resume_args(control_points), outdir, tmp_path / "reports", RunSummary(outdir, {}), None, {}, 10, 1, 0, outdir / "classified.ply")
    assert commands == []


def test_automatic_mode_is_accepted_by_pipeline_argparse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"; images.mkdir(); (images / "image.jpg").write_bytes(b"image")
    commands: list[list[str]] = []
    monkeypatch.setattr(pipeline, "run", _fake_run(commands))
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "camera", "--images", str(images), "--outdir", str(tmp_path / "products"), "--control-points-mode", "automatic", "--geometry-refinement", "0", "--skip-export"])
    pipeline.main()
    assert any(command[1] == "mapper" for command in commands)


def test_settings_offer_automatic_control_point_mode() -> None:
    assert settings_page.CONTROL_POINTS_MODE_OPTIONS["automatic"] == "Automatic (detect targets)"


def test_automatic_control_points_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    products = tmp_path / "products"; scene = make_scene(products / "sparse")
    control_points, images, model_txt = tmp_path / "control_points", tmp_path / "images", products / "sparse_txt"
    control_points.mkdir(); images.mkdir(); model_txt.mkdir(); _write_points(control_points, scene.references)
    gps_ref = products / "gps_ref.txt"; gps_ref.write_text("synthetic\n", encoding="utf-8")
    origin = np.array([6_371_000.0, 0.0, 0.0])
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_args: {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": origin.tolist()})
    monkeypatch.setattr(pipeline, "coordinates_to_ecef", lambda values, _crs: np.asarray(values, dtype=float) + origin)
    monkeypatch.setattr(pipeline, "enu_rotation_at_ecef", lambda _ecef: np.eye(3))
    monkeypatch.setattr(pipeline, "automatic_detection", lambda *_args, **_kwargs: (clone_detections(scene.detections), {"found": 40, "rejected": 0}))
    result = pipeline._automatic_control_points(scene.model_dir, model_txt, images, control_points, "LOCAL", gps_ref, SETTINGS, tmp_path / "reports" / "control_points_report.json", rtk=True)
    report = json.loads((tmp_path / "reports" / "control_points_report.json").read_text())
    georeference = json.loads((products / "georeference.json").read_text())
    assert result is not None and result.is_dir()
    assert (control_points / "detections.json").is_file()
    assert report["gate"]["passed"] and max(point["error_3d_m"] for point in report["points"]) < 0.05
    assert georeference["source_frame"] == "gcp_local_enu"


def test_continue_after_control_points_uses_detections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    products = tmp_path / "products"
    sparse_pre_gcp = products / "sparse" / "pre_gcp"
    sparse_pre_gcp.mkdir(parents=True)
    sparse_pre_gcp_txt = products / "sparse" / "pre_gcp_txt"
    sparse_pre_gcp_txt.mkdir(parents=True)
    (products / "image_list.txt").write_text("image.jpg\n", encoding="utf-8")
    control_points = tmp_path / "control_points"
    control_points.mkdir(parents=True)
    save_detections(control_points / "detections.json", {})
    images = tmp_path / "images"
    images.mkdir()

    recorded_automatic_models: list[Path] = []
    gcp_adjusted = products / "sparse" / "gcp_adjusted"

    def fake_automatic_control_points(model_path, *_args, **_kwargs):
        recorded_automatic_models.append(Path(model_path))
        return gcp_adjusted

    commands: list[list[str]] = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    def forbidden_bundle_adjustment(*_args, **_kwargs):
        raise AssertionError("run_gcp_bundle_adjustment was unexpectedly called")

    monkeypatch.setattr(pipeline, "_automatic_control_points", fake_automatic_control_points)
    monkeypatch.setattr(pipeline, "run", fake_run)
    monkeypatch.setattr(pipeline, "_prepare_detections_for_resume", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_clear_stereo_cache", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_classify_and_finish", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "run_gcp_bundle_adjustment", forbidden_bundle_adjustment)

    args = argparse.Namespace(
        images=str(images),
        colmap_bin="colmap",
        control_points_dir=str(control_points),
        control_points_crs="LOCAL",
        rtk=False,
    )
    summary = RunSummary(products, {})
    pipeline._resume_after_control_points(
        args, products, tmp_path / "reports", summary, None, {}, 10, 1, 0, products / "classified.ply",
    )

    assert recorded_automatic_models == [sparse_pre_gcp]
    assert len(commands) == 4
    first_cmd = commands[0]
    assert first_cmd[1] == "image_undistorter"
    input_path_idx = first_cmd.index("--input_path")
    assert Path(first_cmd[input_path_idx + 1]) == gcp_adjusted
    actions = [cmd[1] for cmd in commands]
    assert actions == ["image_undistorter", "patch_match_stereo", "stereo_fusion", "model_converter"]


def test_resume_automatic_uses_pristine_distorted_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    test_continue_after_control_points_uses_detections(tmp_path, monkeypatch)


def test_image_path_map_resolves_subfolders(tmp_path: Path) -> None:
    images = tmp_path / "images"
    flight_a = images / "flight_a"
    flight_b = images / "flight_b"
    flight_a.mkdir(parents=True)
    flight_b.mkdir(parents=True)
    file_ax = flight_a / "x.jpg"
    file_bx = flight_b / "x.jpg"
    file_by = flight_b / "y.jpg"
    file_ax.write_bytes(b"ax")
    file_bx.write_bytes(b"bx")
    file_by.write_bytes(b"by")

    mapping = pipeline._image_path_map(images)
    assert mapping["flight_a/x.jpg"] == file_ax
    assert mapping["flight_b/x.jpg"] == file_bx
    assert mapping["flight_b/y.jpg"] == file_by
    assert mapping["y.jpg"] == file_by
    assert "x.jpg" not in mapping


def test_clear_stereo_cache_recreates_image_subfolders(tmp_path: Path) -> None:
    dense = tmp_path / "dense"
    flight_a = dense / "images" / "flight_a"
    flight_b = dense / "images" / "flight_b"
    flight_a.mkdir(parents=True)
    flight_b.mkdir(parents=True)
    (flight_a / "x.jpg").write_bytes(b"")
    (flight_b / "y.jpg").write_bytes(b"")

    old_bin = dense / "stereo" / "depth_maps" / "old.bin"
    old_bin.parent.mkdir(parents=True)
    old_bin.write_bytes(b"old")

    pipeline._clear_stereo_cache(dense)

    assert not old_bin.exists()
    assert (dense / "stereo" / "depth_maps" / "flight_a").is_dir()
    assert (dense / "stereo" / "depth_maps" / "flight_b").is_dir()
    assert (dense / "stereo" / "normal_maps" / "flight_a").is_dir()
    assert (dense / "stereo" / "normal_maps" / "flight_b").is_dir()


def _restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, run=None) -> tuple[Path, list[list[str]]]:
    images = tmp_path / "images"; images.mkdir(exist_ok=True); (images / "image.jpg").write_bytes(b"image")
    commands: list[list[str]] = []
    monkeypatch.setattr(pipeline, "run", run or _fake_run(commands))
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    products = tmp_path / "products"
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "camera", "--images", str(images), "--outdir", str(products),
                                      "--geometry-refinement", "0", "--skip-export", *extra])
    pipeline.main()
    return products, commands


def _old_maps(products: Path) -> list[Path]:
    old = [products / "dense" / "stereo" / kind / "stale.bin" for kind in ("depth_maps", "normal_maps", "consistency_graphs")]
    for path in old:
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"old alignment")
    return old


def test_a_restart_computes_every_depth_map_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old, states = _old_maps(tmp_path / "products"), []
    products, _ = _restart(tmp_path, monkeypatch, "--control-points-mode", "none", run=_fake_run([], states))
    assert states and all(states) and not any(path.exists() for path in old)
    assert not (products / "dense" / "cloud_outdated.txt").exists()


def test_a_restart_takes_nothing_from_the_older_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    products, reports = tmp_path / "products", tmp_path / "reports"
    sparse, dense = products / "sparse", products / "dense"
    for name in ("1", "gcp_adjusted", "pre_gcp"):  # part 1 is larger than the new model
        write_usable_sparse_model(sparse / name, point_count=5_000)
    for folder in (dense / "sparse_pre_gcp", dense / "sparse_txt_pre_gcp"):
        folder.mkdir(parents=True); (folder / "old").write_text("old", encoding="utf-8")
    (sparse / "final_model.txt").write_text("gcp_adjusted", encoding="utf-8")
    reports.mkdir()
    (products / "georeference.json").write_text(json.dumps({"method": "gcp_bundle_adjustment"}), encoding="utf-8")
    (reports / "control_points_report.json").write_text("{}", encoding="utf-8")
    (dense / "stereo").mkdir()
    (dense / "stereo" / "max_image_size.txt").write_text("7", encoding="utf-8")
    _restart(tmp_path, monkeypatch, "--control-points-mode", "after_alignment")

    from samcloud.core.sparse_model import resolve_sparse_model

    assert not any((sparse / name).exists() for name in ("1", "gcp_adjusted", "pre_gcp"))
    assert resolve_sparse_model(sparse).parent == sparse and pipeline._model_point_count(sparse / "0") == 2_000
    assert not (products / "georeference.json").exists() and not (reports / "control_points_report.json").exists()
    assert not (dense / "sparse_pre_gcp").exists() and not (dense / "sparse_txt_pre_gcp").exists()
    assert (dense / "stereo" / "max_image_size.txt").read_text(encoding="utf-8").strip() != "7"
    (kept,) = sparse.glob("previous_*")  # set aside, not deleted
    assert (kept / "gcp_adjusted" / "points3D.bin").is_file() and (kept / "dense" / "sparse_pre_gcp" / "old").is_file()


def test_an_older_cloud_is_not_used_with_the_new_cameras(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.app.processing import reclassification_available
    from samcloud.engine.processing_cache import MANIFEST, cache_directory, stale_cache_reason
    from samcloud.splat.source import SplatError, cloud_file

    dense = tmp_path / "products" / "dense"
    dense.mkdir(parents=True)
    for name in ("fused.ply", "fused.ply.vis"):
        (dense / name).write_bytes(b"old")
    cache = cache_directory(tmp_path); cache.mkdir(parents=True); (cache / MANIFEST).write_text("{}", encoding="utf-8")
    products, _ = _restart(tmp_path, monkeypatch, "--control-points-mode", "after_alignment")  # ends before the new cloud
    assert not reclassification_available(tmp_path) and "computed again" in stale_cache_reason(tmp_path)
    with pytest.raises(SplatError, match="older alignment"):
        cloud_file(tmp_path)
    with pytest.raises(SystemExit, match="older alignment"):
        pipeline._resume_classification(_resume_args(tmp_path), products, tmp_path / "reports", RunSummary(products, {}), None, {}, 10, 1, 0, products / "classified.ply")
    with pytest.raises(SystemExit, match="older alignment"):
        pipeline._reclassify_project(_resume_args(tmp_path), products, tmp_path / "reports", RunSummary(products, {}), None, products / "classified.ply")
    assert (dense / "fused.ply").read_bytes() == b"old"


def _junction(link: Path, target: Path) -> None:
    if sys.platform != "win32":
        link.symlink_to(target, target_is_directory=True); return
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


def test_clearing_the_maps_never_reaches_through_a_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = tmp_path / "other"; (other / "sub").mkdir(parents=True)
    foreign = [other / "map.bin", other / "sub" / "map.bin"]
    for path in foreign:
        path.write_bytes(b"foreign")
    dense = tmp_path / "products" / "dense"
    (dense / "stereo" / "normal_maps").mkdir(parents=True)
    _junction(dense / "stereo" / "depth_maps", other)  # the folder itself
    _junction(dense / "stereo" / "normal_maps" / "linked", other)  # a folder inside
    pipeline._clear_stereo_cache(dense)
    assert all(path.read_bytes() == b"foreign" for path in foreign)
    assert not any((dense / "stereo" / "depth_maps").iterdir()) and not any((dense / "stereo" / "normal_maps").iterdir())

    foreign_stereo = other / "stereo" / "depth_maps" / "map.bin"
    foreign_stereo.parent.mkdir(parents=True); foreign_stereo.write_bytes(b"foreign")
    linked = tmp_path / "linked" / "products"; linked.mkdir(parents=True)
    _junction(linked / "dense", other)
    with pytest.raises(SystemExit, match="points to another place"):
        pipeline._clear_stereo_cache(linked / "dense")
    assert foreign_stereo.read_bytes() == b"foreign" and not (other / "cloud_outdated.txt").exists()
    commands: list[list[str]] = []
    with pytest.raises(SystemExit, match="points to another place"):  # before any work, not after the matching
        _restart(tmp_path / "linked", monkeypatch, "--control-points-mode", "none", run=_fake_run(commands))
    assert commands == []


def test_resuming_the_depth_maps_keeps_the_finished_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    products = tmp_path / "products"; dense = products / "dense"
    (dense / "images").mkdir(parents=True); _write_text_model(dense / "sparse")
    old = _old_maps(products)
    for name in ("patch-match.cfg", "fusion.cfg"):
        (dense / "stereo" / name).write_text("", encoding="utf-8")
    (dense / "cloud_outdated.txt").write_text("x", encoding="utf-8")
    seen: list[str] = []
    monkeypatch.setattr(pipeline, "run", _fake_run([])); monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    monkeypatch.setattr(pipeline, "_run_dense_stereo", lambda *_a, **_k: seen.append("stereo") or [])
    monkeypatch.setattr(pipeline, "_fuse_dense", lambda *_a, **_k: seen.append("fusion"))
    monkeypatch.setattr(pipeline, "_classify_and_finish", lambda *_a, **_k: seen.append("classify"))
    args = _resume_args(tmp_path)
    pipeline._resume_dense_stereo(args, products, tmp_path / "reports", RunSummary(products, {}), None, {}, 10, 1, 0, products / "classified.ply")
    assert seen == ["stereo", "fusion", "classify"] and all(path.is_file() for path in old)


def test_scores_and_fine_terms_of_an_earlier_run_are_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.engine.fine_terms import SOURCE_NAME

    products = tmp_path / "products"; products.mkdir()
    (products / "classified_scores.npz").write_bytes(b"old scores"); (products / SOURCE_NAME).write_bytes(b"old terms")
    used: list[bool] = []
    monkeypatch.setattr(pipeline, "_refine_after_classification", lambda _a, _d, _raw, scores, *_r, **_k: used.append(Path(scores).is_file()))
    _restart(tmp_path, monkeypatch, "--control-points-mode", "none", "--classification-mode", "legacy", "--classified-output", str(products / "classified.ply"))
    assert used == [False]
    args = argparse.Namespace(fine_terms_current=False, classes_json="", class_set="outdoor")
    called: list[int] = []
    monkeypatch.setattr(pipeline, "attach_fine_terms", lambda *_a, **_k: called.append(1) or {})
    (products / "classified.ply").write_bytes(b"ply")
    pipeline._attach_fine_terms(args, products / "classified_scores.npz", products / "classified.ply", RunSummary(products, {}))
    assert called == []


def test_old_label_rasters_of_an_interrupted_run_are_emptied(tmp_path: Path) -> None:
    import cv2

    from samcloud.engine import classify

    labels = tmp_path / "sam_labels"
    classify.save_label_raster(labels, "a/x.jpg", np.full((4, 6), 3)); classify.save_mirror_raster(labels, "a/x.jpg", np.ones((4, 6), bool))
    classify.blank_old_rasters(labels, ["a/x.jpg", "a/never.jpg"])
    for path in (classify.label_raster_path(labels, "a/x.jpg"), tmp_path / "sam_mirror" / "a" / "x.jpg.png"):
        raster = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert raster.shape == (4, 6) and not raster.any()
    assert not classify.label_raster_path(labels, "a/never.jpg").exists()


def test_line_segments_are_found_again_in_a_new_picture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from samcloud.lines3d import run as lines

    picture = tmp_path / "x.png"; picture.write_bytes(b"1")
    view, calls = SimpleNamespace(name="x.png", image_path=picture), []
    monkeypatch.setattr(lines, "make_detector", lambda *_a: (SimpleNamespace(name="d", key=lambda: "d"), []))
    monkeypatch.setattr(lines, "read_gray", lambda _v: None)
    monkeypatch.setattr(lines, "detect_image", lambda *_a: calls.append(1) or np.zeros((1, 4)))
    detect = lambda: lines.detect_all([view], {}, tmp_path / "cache", None)  # noqa: E731
    detect(); detect()
    assert len(calls) == 1
    later = picture.stat().st_mtime + 60
    os.utime(picture, (later, later)); detect()
    assert len(calls) == 2
    picture.unlink()  # removed to save space: the cache is all there is
    detect()
    assert len(calls) == 2


def test_the_old_maps_do_not_make_a_restart_smaller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from PIL import Image

    images = tmp_path / "images"; images.mkdir(); Image.new("L", (4000, 8)).save(images / "image.jpg")
    products = tmp_path / "products"
    for path in _old_maps(products):
        path.write_bytes(b"0" * 50_000_000)
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda _path: SimpleNamespace(free=100_000_000))
    (products / "image_list.txt").write_text("image.jpg\n", encoding="utf-8")
    config = {"max_image_size": "auto"}
    assert pipeline._dense_size_from_inputs(config, products, images)[0] < 2200  # what the disk holds with the old maps on it
    assert pipeline._dense_size_from_inputs(config, products, images, clears_maps=True)[0] == 2200
    (tmp_path / "cache").mkdir()
    for path in _old_maps(products):  # shared with the processing cache: deleting them frees nothing
        path.unlink(); path.write_bytes(b"0" * 50_000_000); os.link(path, tmp_path / "cache" / path.parent.name)
    assert pipeline._old_maps_bytes(products / "dense") == 0
