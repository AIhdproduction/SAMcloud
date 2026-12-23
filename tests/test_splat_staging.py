# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CPU tests of the Gaussian splat staging and report helpers with synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pycolmap
import pytest
from PIL import Image

from samcloud.tools.splat_report import choose_views, write_report
from samcloud.tools.splat_runs import _JOB
from samcloud.tools.splat_staging import stage_project, voxel_subsample

OFFSET = np.array([2_688_100.0, 1_282_510.0, 460.0])
NAMES = [f"{face}/panorama_{i:06d}.jpg" for face in ("front", "back", "left") for i in range(2)]


def _project(root, points: bool):
    """Six cameras in national coordinates; the base names repeat in every face folder."""
    dense = root / "products" / "dense"
    (dense / "sparse").mkdir(parents=True)
    (root / "project.samcloud.yml").write_text("{}", encoding="utf-8")
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(model="PINHOLE", width=16, height=16, params=[8, 8, 8, 8], camera_id=1))
    centres, rng = {}, np.random.default_rng(3)
    for index, name in enumerate(NAMES, start=1):
        quat = rng.normal(size=4)
        rotation = pycolmap.Rotation3d(quat / np.linalg.norm(quat))
        centres[name] = OFFSET + rng.uniform(-5, 5, 3)
        pose = pycolmap.Rigid3d(rotation, -rotation.matrix() @ centres[name])
        model.add_image_with_trivial_frame(pycolmap.Image(name=name, camera_id=1, image_id=index), pose)
        path = dense / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), (index * 30, 0, 0)).save(path)
    if points:
        model.add_point3D(OFFSET + [1, 2, 3], pycolmap.Track(), np.array([10, 20, 30], np.uint8))
    model.write(dense / "sparse")
    return centres


def _read_like_perf_gs(scene):
    """PERF-GS drops blank lines and then takes every second line as an image."""
    lines = [line.split() for line in (scene / "sparse/0/images.txt").read_text().splitlines() if line.strip()][::2]
    poses = {}
    for parts in lines:
        w, x, y, z = map(float, parts[1:5])
        poses[parts[9]] = (pycolmap.Rotation3d(np.array([x, y, z, w])).matrix(), np.array(parts[5:8], float))
    return poses


def test_offset_and_names(tmp_path):
    centres = _project(tmp_path, points=True)
    with pytest.raises(ValueError, match="--offset"):
        stage_project(tmp_path)
    meta = stage_project(tmp_path, exclude_faces=("left",), offset=OFFSET)
    scene = tmp_path / "products/splat/scene"
    poses = _read_like_perf_gs(scene)
    assert set(poses) == {name for name in NAMES if not name.startswith("left/")}
    for name, (rotation, translation) in poses.items():
        np.testing.assert_allclose(-rotation.T @ translation, centres[name] - OFFSET, atol=1e-6)
        assert (scene / "images" / name).read_bytes() == (tmp_path / "products/dense/images" / name).read_bytes()
    point = (scene / "sparse/0/points3D.txt").read_text().split()
    np.testing.assert_allclose(np.array(point[1:4], float), [1, 2, 3], atol=1e-6)
    assert point[4:7] == ["10", "20", "30"]
    assert meta["offset"] == OFFSET.tolist()
    assert stage_project(tmp_path, exclude_faces=("left",), offset=OFFSET) == meta


def test_seed_from_cloud_without_sparse_points(tmp_path):
    _project(tmp_path, points=False)
    cloud = np.zeros(4000, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    cloud["x"] = np.random.default_rng(0).uniform(0, 4, 4000)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 4000\n" + "".join(
        f"property {'float' if name in 'xyz' else 'uchar'} {name}\n" for name in cloud.dtype.names) + "end_header\n"
    (tmp_path / "products/dense/fused.ply").write_bytes(header.encode() + cloud.tobytes())
    meta = stage_project(tmp_path, offset=OFFSET, seed_points=50)
    assert 0 < meta["initial_points"] <= 50
    xyz = np.random.default_rng(1).uniform(0, 3, (5000, 3))
    first, second = voxel_subsample(xyz, 200), voxel_subsample(xyz, 200)
    assert len(first[0]) <= 200 and np.array_equal(first[0], second[0])


def test_report_shows_worst_views(tmp_path):
    _project(tmp_path, points=True)
    stage_project(tmp_path, offset=OFFSET)
    views = [{"image_name": NAMES[i % 6], "psnr_srgb": 20.0 + (i * 7) % 12, "ssim_srgb": 0.8, "width": 8, "height": 8,
              "render_png": "cam_0000.png"} for i in range(12)]
    chosen = choose_views(views)
    assert len(chosen) == 8 and [view["psnr_srgb"] for _, view in chosen[:3]] == [20.0, 21.0, 22.0]
    run = tmp_path / "products/splat/outputs/train/balanced_ds2"
    (run / "test_renders").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(run / "test_renders/cam_0000.png")
    (run / "output.ply").write_bytes(b"x")
    (run / "splat_run.json").write_text(json.dumps({"ok": True, "process_seconds": 9.0, "peak_vram_mib": 2048}))
    (run / "run_report.json").write_text(json.dumps({
        "quality": {"psnr_srgb": 25.0, "ssim_srgb": 0.8, "per_view": views}, "model": {"n_gaussians": 5},
        "scene": {"width": 8, "height": 8, "n_train": 5, "n_test": 1}, "timing": {"train_wall_s": 4.0},
        "memory": {"max_splats": 10, "vram_usage_bytes": 2**30}}))
    page = write_report(tmp_path).read_text(encoding="utf-8")
    assert page.count("<figure>") == 8 and page.count("worst view") == 3


def test_other_gpu_jobs_are_recognised():
    assert _JOB.search(r"D:\x\python.exe -u -m samcloud.scan.run --project p")
    assert _JOB.search("colmap.exe patch_match_stereo --workspace_path x")
    assert not _JOB.search("python -m samcloud.tools.splat_runs --perf-gs x")
    assert not _JOB.search("ollama.exe serve")
