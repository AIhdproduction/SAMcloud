# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The window filter gets the depth maps it needs: step 6 frees everything else first and these maps after it."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest

from samcloud.colmap.plane_fill import load_views, write_colmap_array
from samcloud.engine import pipeline
from samcloud.engine.profiles.cloud_io import read_cloud, write_cloud
from test_window_filter import _depth_reader, _scene, _views

CLASSES = Path(__file__).resolve().parents[1] / "config" / "classes.json"


def _project(root: Path) -> tuple[Path, dict]:
    """A small real workspace: COLMAP model, geometric and photometric depth, normals, cloud, project file."""
    scene = _scene()
    dense, classified = root / "products" / "dense", root / "products" / "classified"
    for folder in (dense / "sparse", classified, root / "reports"):
        folder.mkdir(parents=True)
    (root / "project.samcloud.yml").write_text("{}", encoding="utf-8")
    model = pycolmap.Reconstruction()
    views = _views(room_b=True)
    for number, view in enumerate(views, start=1):
        model.add_camera_with_trivial_rig(pycolmap.Camera(
            model="PINHOLE", width=view.width, height=view.height, params=[view.fx, view.fy, view.cx, view.cy], camera_id=number))
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(view.rotation), view.translation)
        model.add_image_with_trivial_frame(pycolmap.Image(name=f"v{number}.jpg", camera_id=number, image_id=number), pose)
    model.write(str(dense / "sparse"))
    read_depth = _depth_reader(scene["xyz"].astype(np.float32).astype(np.float64), scene["region"] != "glass")
    for number, view in enumerate(views, start=1):
        depth = read_depth(view)
        for folder, kind in (("depth_maps", "geometric"), ("depth_maps", "photometric"),
                             ("normal_maps", "geometric"), ("normal_maps", "photometric")):
            path = dense / "stereo" / folder / f"v{number}.jpg.{kind}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_colmap_array(path, depth.astype(np.float32))
    assert len(load_views(dense / "sparse")) == len(views)
    cloud = np.zeros(len(scene["xyz"]), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("scalar_class", "u1")])
    cloud["x"], cloud["y"], cloud["z"] = scene["xyz"].T
    cloud["scalar_class"] = scene["labels"]
    write_cloud(classified / "classified.ply", cloud)
    return dense, scene


@pytest.fixture
def only_window_filter(monkeypatch):
    for name in ("_depth_prior_settings", "_depth_fill_settings", "_surface_fusion_settings", "_cleaning_settings",
                 "_plane_fill_settings", "_superpoint_vote_settings", "_layer_cleanup_settings"):
        monkeypatch.setattr(pipeline, name, lambda _args: None)
    for name in ("snapshot_fine_terms", "snapshot_instances", "_class_profiles_stage"):
        monkeypatch.setattr(pipeline, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr("samcloud.bim.depth_evidence.build_depth_product", lambda *_args, **_kwargs: {"written": False})


def _run(root: Path, dense: Path, class_set: str = "indoor", keep_caches: bool = False):
    cloud = root / "products" / "classified" / "classified.ply"
    scores = cloud.with_name("classified_scores.npz")
    summary = SimpleNamespace(settings={}, report_dir=root / "reports", record_stage=lambda *_args: None)
    args = SimpleNamespace(class_set=class_set, classes_json=str(CLASSES), capture_type="panorama_360")
    pipeline._refine_after_classification(args, dense, cloud, scores, summary, report_dir=root / "reports",
                                          keep_caches=keep_caches)
    between = sorted(path.name for path in (dense / "stereo").rglob("*.bin"))
    pipeline._window_filter_stage(args, scores, cloud, summary, root / "reports", root / "products", dense)
    return summary, between


def test_the_filter_runs_and_only_the_small_maps_live_until_then(tmp_path, only_window_filter) -> None:
    dense, scene = _project(tmp_path)
    views = len(_views(room_b=True))
    before = read_cloud(tmp_path / "products" / "classified" / "classified.ply")
    all_bytes = sum(path.stat().st_size for path in (dense / "stereo").rglob("*.bin"))
    summary, between = _run(tmp_path, dense)
    info = summary.settings["window_filter"]
    assert "skipped" not in info and "error" not in info and info["views_used"] > 0
    after = read_cloud(tmp_path / "products" / "classified" / "classified.ply")
    gone = len(before) - len(after)
    bush = int((scene["region"] == "bush").sum())
    assert gone == info["removed_points"] and 0.9 * bush < gone <= bush  # the scenery outside, nothing of the rooms
    assert len(between) == views and all(name.endswith(".geometric.bin") for name in between)
    assert not (dense / "stereo" / "depth_maps").exists() and not (dense / "stereo" / "normal_maps").exists()
    assert summary.settings["storage_freed_after_fusion_gb"] == pytest.approx(all_bytes / 1024 ** 3, abs=0.002)


def test_without_the_filter_everything_is_freed_at_once(tmp_path, only_window_filter, monkeypatch) -> None:
    dense, _ = _project(tmp_path)
    assert _run(tmp_path, dense, class_set="outdoor")[1] == []
    dense, _ = _project(tmp_path / "off")
    from samcloud.colmap import window_filter

    monkeypatch.setattr(window_filter, "load_settings", lambda *_args: window_filter.parse_settings({"enabled": False}))
    summary, between = _run(tmp_path / "off", dense)
    assert between == [] and "window_filter" not in summary.settings


def test_a_failing_filter_still_frees_the_maps(tmp_path, only_window_filter, monkeypatch) -> None:
    dense, _ = _project(tmp_path)

    def broken(*_args, **_kwargs):
        raise ValueError("broken")

    monkeypatch.setattr("samcloud.colmap.window_filter.run_stage", broken)
    summary, between = _run(tmp_path, dense)
    assert between and summary.settings["window_filter"]["error"] == "broken"
    assert not (dense / "stereo" / "depth_maps").exists()


def test_the_processing_cache_keeps_its_maps(tmp_path, only_window_filter) -> None:
    dense, _ = _project(tmp_path)
    count = len(list((dense / "stereo").rglob("*.bin")))
    summary, between = _run(tmp_path, dense, keep_caches=True)
    assert summary.settings["window_filter"]["removed_points"] > 0
    assert len(between) == count == len(list((dense / "stereo").rglob("*.bin")))


def test_both_ends_of_the_run_hand_over_their_workspace() -> None:
    for function in (pipeline._finish_classification, pipeline.main):
        assert "summary, report_dir, outdir, dense_dir)" in inspect.getsource(function).split("_window_filter_stage(", 1)[1].split("\n")[0]


def test_point_counts_per_step_are_recorded_without_extra_files(tmp_path) -> None:
    dense, scene = _project(tmp_path)
    cloud, summary = tmp_path / "products" / "classified" / "classified.ply", SimpleNamespace(settings={})
    files = sorted(tmp_path.rglob("*"))
    pipeline._count_points(summary, "surface_fusion", cloud)
    pipeline._count_points(summary, "missing", cloud.with_name("missing.ply"))  # a counter never stops the run
    (entry,) = summary.settings["point_counts"]
    values, counts = np.unique(scene["labels"], return_counts=True)
    assert entry["step"] == "surface_fusion" and entry["points"] == len(scene["labels"])
    assert entry["per_class"] == {str(value): int(count) for value, count in zip(values, counts)}
    assert sorted(tmp_path.rglob("*")) == files
    for function, steps in ((pipeline._refine_after_classification, ("classification", "depth_fill", "surface_fusion")),
                            (pipeline._finish_classification, ("indoor_cleanup", "level_fill", "window_filter", "class_refine")),
                            (pipeline.main, ("indoor_cleanup", "level_fill", "window_filter", "class_refine"))):
        source = inspect.getsource(function)
        assert all(f'_count_points(summary, "{step}"' in source for step in steps)
