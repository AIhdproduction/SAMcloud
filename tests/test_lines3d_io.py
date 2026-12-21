# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""3D line mapping: output contract, frame transform, configuration, detector fallback, pipeline hook and an
end-to-end run on a tiny synthetic project (rendered images, COLMAP text model, classified PLY)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lines3d_synthetic import face_edges, line_errors, render_room, room_cameras, room_lines, wall_points, write_text_model
from samcloud.lines3d import load_lines3d
from samcloud.lines3d.cloud import OutputFrame, output_frame, score_lines
from samcloud.lines3d.config import DEFAULTS, load_lines3d_config, merged_with_defaults
from samcloud.lines3d.detect import DeepLsd, OpenCvLsd, make_detector, merge_collinear_2d
from samcloud.lines3d.io import REQUIRED_KEYS, empty_arrays, save_lines3d, validate_arrays


def _arrays(n: int) -> dict:
    rng = np.random.default_rng(0)
    ends = rng.normal(size=(n, 2, 3))
    vec = ends[:, 1] - ends[:, 0]
    return {"endpoints": ends, "direction": vec / np.linalg.norm(vec, axis=1)[:, None], "length_m": np.linalg.norm(vec, axis=1),
            "n_views": np.full(n, 3), "reproj_px": np.full(n, 0.4), "cloud_dist_m": np.full(n, np.nan),
            "class_a": np.full(n, -1), "class_b": np.full(n, -1), "class_share_b": np.zeros(n), "endpoints_colmap": ends,
            "n_expected": np.full(n, 4)}


def test_output_contract_round_trip(tmp_path: Path):
    written = save_lines3d(tmp_path / "lines3d", _arrays(5), {"frame_kind": "cloud_file", "frame": {"transform": "identity"},
                                                              "detector": {"detector": "opencv_lsd"}})
    assert written["npz"].name == "lines3d.npz" and written["json"].name == "lines3d.json" and written["ply"].is_file()
    data = load_lines3d(tmp_path)
    assert data is not None
    for key in REQUIRED_KEYS:
        assert key in data
    assert data["endpoints"].shape == (5, 2, 3) and data["endpoints"].dtype == np.float64
    assert data["direction"].shape == (5, 3)
    for key in ("n_views", "class_a", "class_b"):
        assert data[key].dtype == np.int64 and data[key].shape == (5,)
    for key in ("length_m", "reproj_px", "cloud_dist_m", "class_share_b"):
        assert data[key].dtype == np.float64 and data[key].shape == (5,)
    assert np.allclose(np.linalg.norm(data["direction"], axis=1), 1.0)
    assert data["meta"]["version"] == 1 and data["meta"]["count"] == 5 and data["meta"]["frame_kind"] == "cloud_file"
    assert load_lines3d(tmp_path / "missing") is None


def test_contract_rejects_wrong_shapes(tmp_path: Path):
    bad = _arrays(3)
    bad["direction"] = bad["direction"][:2]
    with pytest.raises(ValueError):
        validate_arrays(bad)
    missing = _arrays(3)
    del missing["class_b"]
    with pytest.raises(ValueError):
        validate_arrays(missing)
    save_lines3d(tmp_path, empty_arrays(), {}, write_ply=False)
    assert load_lines3d(None, out_dir=tmp_path)["endpoints"].shape == (0, 2, 3)


def test_frame_transform_applies_the_export_transform():
    offset = np.array([2_600_000.0, 1_200_000.0, 400.0])
    angle = np.radians(1.3)
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    frame = OutputFrame(lambda xyz: xyz @ rot.T + offset, {"export_crs": "EPSG:2056+5728"})
    ends = np.array([[[1.0, 2.0, 3.0], [4.0, 6.0, 3.5]]])
    out = frame.apply(ends)
    assert out.shape == (1, 2, 3)
    assert np.allclose(out[0, 0], rot @ ends[0, 0] + offset)
    assert np.isclose(np.linalg.norm(out[0, 1] - out[0, 0]), np.linalg.norm(ends[0, 1] - ends[0, 0]))
    assert frame.key == "lv95"
    identity = OutputFrame(None, {})
    assert identity.key == "cloud_file" and np.array_equal(identity.apply(ends), ends)
    assert OutputFrame(lambda xyz: xyz, {"export_crs": "EPSG:32632"}).key == "epsg:32632"


def test_output_frame_without_cloud_is_identity(tmp_path: Path):
    frame = output_frame(tmp_path, None)
    assert frame.transform is None and frame.key == "cloud_file"


def test_config_defaults_and_overlay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)
    settings = load_lines3d_config()
    assert settings["enabled"] is True and settings["detector"]["name"] == "opencv_lsd"  # shipped default since 2026-11-28
    assert settings["verify"]["min_views"] == 3
    overlay = tmp_path / "overlay.yml"
    overlay.write_text("lines3d:\n  enabled: true\n  neighbours:\n    count: 4\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    settings = load_lines3d_config()
    assert settings["enabled"] is True and settings["neighbours"]["count"] == 4
    assert settings["neighbours"]["min_covisible_points"] == DEFAULTS["neighbours"]["min_covisible_points"]
    assert merged_with_defaults({"filter": {"min_length_m": 0.2}})["filter"]["max_reproj_px"] == DEFAULTS["filter"]["max_reproj_px"]
    assert load_lines3d_config(tmp_path / "missing.yml")["enabled"] is False


def test_repo_config_file_is_enabled_and_complete():
    from samcloud.core.configuration import CONFIG_DIRECTORY, load_yaml

    data = load_yaml(CONFIG_DIRECTORY / "lines3d.yml")
    assert data["enabled"] is True and DEFAULTS["enabled"] is False  # file on, code default (no file) off
    assert set(DEFAULTS) <= set(data)


def test_detector_falls_back_to_opencv_when_deeplsd_is_missing(tmp_path: Path):
    settings = merged_with_defaults({"detector": {"name": "deeplsd", "deeplsd": {"weights": str(tmp_path / "none.tar")}}})["detector"]
    detector, notes = make_detector(settings, "cpu")
    assert isinstance(detector, OpenCvLsd)
    assert notes and "deeplsd unavailable" in notes[0]
    auto, _ = make_detector(merged_with_defaults({})["detector"], "cpu")
    assert isinstance(auto, OpenCvLsd)
    wireframe = tmp_path / "deeplsd_wireframe.tar"
    wireframe.write_bytes(b"x")
    with pytest.raises(RuntimeError):
        DeepLsd({"weights": str(wireframe)})
    with pytest.raises(ValueError):
        make_detector({"name": "sold2"})


def test_opencv_lsd_finds_a_drawn_rectangle():
    import cv2

    image = np.full((240, 320), 200, np.uint8)
    cv2.rectangle(image, (60, 50), (250, 190), 30, -1)
    segments = OpenCvLsd({}).detect(image)
    length = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    assert (length > 100).sum() >= 4


def test_2d_merge_joins_fragments_but_not_parallel_lines():
    pieces = np.array([[0, 0.2, 50, 0.3], [56, 0.25, 120, 0.4], [0, 6, 120, 6.1]], dtype=np.float32)
    merged = merge_collinear_2d(pieces, 1.5, 1.2, 8)
    assert len(merged) == 2
    lengths = np.sort(np.hypot(merged[:, 2] - merged[:, 0], merged[:, 3] - merged[:, 1]))
    assert lengths[0] > 115


def test_cloud_scores_distance_and_classes(tmp_path: Path):
    from samcloud.engine.ply_io import write_classified_ply

    rng = np.random.default_rng(2)
    floor = np.column_stack([rng.uniform(0, 4, 20000), rng.uniform(-2, 0, 20000), np.zeros(20000)])
    wall = np.column_stack([rng.uniform(0, 4, 20000), np.zeros(20000), rng.uniform(0, 2.5, 20000)])
    xyz = np.vstack([floor, wall])
    cls = np.r_[np.full(20000, 4), np.full(20000, 2)].astype(np.uint8)
    ply = tmp_path / "classified.ply"
    write_classified_ply(ply, xyz, None, cls)
    ends = np.array([[[0.31, 0.0, 0.0], [3.7, 0.0, 0.0]],      # floor-wall edge
                     [[0.31, -1.0, 1.0], [3.7, -1.0, 1.0]]])  # floating 1 m in front of the wall
    scores = score_lines(ply, ends, 1.0, merged_with_defaults({})["cloud"])
    assert scores["cloud_dist_m"][0] < 0.03
    assert scores["cloud_dist_m"][1] == pytest.approx(0.6)  # 1 m away: capped at 2 x reach_m
    assert {int(scores["class_a"][0]), int(scores["class_b"][0])} == {2, 4}
    assert 0.25 < scores["class_share_b"][0] <= 0.5
    assert scores["class_a"][1] == -1 and scores["class_share_b"][1] == 0.0


def test_pipeline_hook_is_inert_when_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from types import SimpleNamespace

    import samcloud.lines3d.run as run_module
    from samcloud.engine import pipeline

    overlay = tmp_path.parent / f"{tmp_path.name}_off.yml"
    overlay.write_text("lines3d:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    called = []
    monkeypatch.setattr(run_module, "run_lines3d", lambda *a, **k: called.append(1))
    summary = SimpleNamespace(settings={}, record_stage=lambda *a: called.append("stage"))
    pipeline._lines3d_stage(SimpleNamespace(gpu="0"), tmp_path / "products", summary, None)
    assert called == [] and summary.settings == {}
    assert list(tmp_path.iterdir()) == []


def test_pipeline_hook_on_by_default_skips_without_dense_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Default config (enabled): a project without an undistorted dense workspace (older / partial runs) is skipped
    with a warning; run_lines3d is never called, nothing is written and the run goes on."""
    from types import SimpleNamespace

    import samcloud.lines3d.run as run_module
    from samcloud.engine import pipeline

    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)
    assert load_lines3d_config()["enabled"] is True
    project = tmp_path / "old_project"
    (project / "products" / "classified").mkdir(parents=True)
    (project / "project.samcloud.yml").write_text("project: {}\n", encoding="utf-8")
    called = []
    monkeypatch.setattr(run_module, "run_lines3d", lambda *a, **k: called.append(1))
    summary = SimpleNamespace(settings={}, record_stage=lambda *a: called.append("stage"))
    pipeline._lines3d_stage(SimpleNamespace(gpu="0"), project / "products", summary, None, project / "products" / "classified" / "missing.ply")
    assert called == []
    assert summary.settings["lines3d"]["enabled"] is True
    assert "dense workspace" in summary.settings["lines3d"]["error"]
    assert not (project / "lines3d").exists()


def test_pipeline_hook_runs_and_survives_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from types import SimpleNamespace

    import samcloud.lines3d.run as run_module
    from samcloud.engine import pipeline

    project = tmp_path / "site"
    (project / "products" / "classified").mkdir(parents=True)
    (project / "project.samcloud.yml").write_text("project: {}\n", encoding="utf-8")
    dense = project / "processing_cache" / "dense"
    write_text_model(dense / "sparse_txt", room_cameras(3))
    (dense / "images").mkdir()
    cloud = project / "products" / "classified" / "classified.ply"
    cloud.write_bytes(b"ply")
    overlay = tmp_path / "overlay.yml"
    overlay.write_text("lines3d:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    calls = []

    def fake(project_dir, **kwargs):
        calls.append((project_dir, kwargs))
        return {"counts": {"final": 7}, "detector": {"detector": "opencv_lsd"}, "frame_kind": "cloud_file"}

    monkeypatch.setattr(run_module, "run_lines3d", fake)
    summary = SimpleNamespace(settings={}, record_stage=lambda *a: None)
    (tmp_path / "reports").mkdir()
    pipeline._lines3d_stage(SimpleNamespace(gpu="0"), project / "products", summary, tmp_path / "reports", cloud)
    assert len(calls) == 1
    project_dir, kwargs = calls[0]
    assert project_dir == project.resolve()
    assert kwargs["out_dir"] == project.resolve() / "lines3d"
    assert Path(kwargs["dense_dir"]) == (project / "processing_cache" / "dense").resolve()
    assert kwargs["cloud_path"] == cloud and kwargs["device"] == "cpu"
    assert summary.settings["lines3d"]["lines"] == 7

    def broken(project_dir, **kwargs):
        raise RuntimeError("no dense workspace")

    monkeypatch.setattr(run_module, "run_lines3d", broken)
    pipeline._lines3d_stage(SimpleNamespace(gpu="1"), project / "products", summary, tmp_path / "reports", cloud)
    assert summary.settings["lines3d"]["error"] == "no dense workspace"


def test_pipeline_project_dir_resolution(tmp_path: Path):
    from samcloud.engine import pipeline

    marked = tmp_path / "a" / "proj"
    (marked / "products").mkdir(parents=True)
    (marked / "project.samcloud.yml").write_text("{}", encoding="utf-8")
    assert pipeline._lines3d_project_dir(marked / "products") == marked.resolve()
    assert pipeline._lines3d_project_dir(marked) == marked.resolve()
    bare = tmp_path / "b" / "run" / "products"
    bare.mkdir(parents=True)
    assert pipeline._lines3d_project_dir(bare) == bare.parent.resolve()
    other = tmp_path / "c" / "out"
    other.mkdir(parents=True)
    assert pipeline._lines3d_project_dir(other) == other.resolve()


def test_deeplsd_weights_are_checked_by_hash(tmp_path: Path):
    from samcloud.lines3d.detect import DEEPLSD_MD_SHA256, check_deeplsd_weights

    fake = tmp_path / "deeplsd_md.tar"  # right name, wrong content
    fake.write_bytes(b"not the checkpoint")
    with pytest.raises(RuntimeError):
        check_deeplsd_weights(fake)
    detector, notes = make_detector(merged_with_defaults({"detector": {"name": "deeplsd", "deeplsd": {"weights": str(fake)}}})["detector"], "cpu")
    assert isinstance(detector, OpenCvLsd) and "deeplsd unavailable" in notes[0]
    check_deeplsd_weights(fake, "")  # an empty hash disables the check (own MIT weights)
    assert DEEPLSD_MD_SHA256 == merged_with_defaults({})["detector"]["deeplsd"]["sha256"]


def _fake_project(root: Path) -> tuple[Path, list, np.ndarray]:
    import cv2

    from samcloud.engine.ply_io import write_classified_ply

    project = root / "proj"
    dense = project / "processing_cache" / "dense"
    views = room_cameras(14)
    truth = room_lines()
    write_text_model(dense / "sparse_txt", views)
    (dense / "images").mkdir(parents=True)
    for view in views:
        cv2.imwrite(str(dense / "images" / view.name), render_room(view, truth))
    xyz, cls = wall_points(300_000)
    (project / "products" / "classified").mkdir(parents=True)
    write_classified_ply(project / "products" / "classified" / "classified.ply", xyz, None, cls)
    return project, views, truth


def test_end_to_end_on_a_rendered_room(tmp_path: Path):
    from samcloud.lines3d.run import run_lines3d

    project, views, truth = _fake_project(tmp_path)
    out = tmp_path / "out"
    meta = run_lines3d(project, out_dir=out, config={"detector": {"name": "opencv_lsd"}, "units_per_metre": 1.0},
                       logger=lambda message: None)
    data = load_lines3d(project, out_dir=out)
    assert data is not None and meta["frame_kind"] == "cloud_file" and meta["class_id_space"] == "samcloud_id"
    assert meta["depth_prior"] == "classified cloud z-buffer"
    n = len(data["endpoints"])
    assert n >= 10, meta["counts"]
    dist, angle = line_errors(data["endpoints"], face_edges())
    assert np.mean((dist <= 0.03) & (angle <= 2.0)) >= 0.85, (dist, angle)
    found, _ = line_errors(truth, data["endpoints"])  # most room edges are recovered
    assert np.mean(found <= 0.05) >= 0.6
    assert (data["n_views"] >= 3).all()
    assert np.nanmedian(data["cloud_dist_m"]) < 0.05
    assert (data["class_a"] >= 0).mean() > 0.8
    assert (out / "lines3d.ply").is_file() and (out / "lines3d_observations.npz").is_file()
    assert any((out / "cache").iterdir())
    json.loads((out / "lines3d.json").read_text(encoding="utf-8"))
    assert not (project / "lines3d").exists()  # --out keeps the project untouched
