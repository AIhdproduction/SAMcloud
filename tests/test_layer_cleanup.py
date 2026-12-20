# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from plyfile import PlyData, PlyElement

from samcloud.colmap.layer_cleanup import clean_layers_classified_cloud, eligible_mask, ghost_layer_mask
from samcloud.engine import pipeline

CLASSES = Path(__file__).parents[1] / "config" / "classes.json"


def _grid(x0: float, x1: float, y0: float, y1: float, step: float, seed: int, noise: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    pts = np.column_stack((xs.ravel(), ys.ravel(), np.zeros(xs.size)))
    pts[:, :2] += rng.uniform(-step / 3, step / 3, size=(len(pts), 2))
    pts[:, 2] += rng.normal(0.0, noise, len(pts))
    return pts


def _roof_with_ghosts(ghost_views: int = 4, roof_views: int = 12):
    roof = _grid(0.0, 8.0, 0.0, 8.0, 0.05, 1)
    above = _grid(2.0, 6.0, 2.0, 6.0, 0.1, 2)
    above[:, 2] += 0.45
    below = _grid(2.0, 6.0, 2.0, 6.0, 0.1, 3)
    below[:, 2] -= 0.5
    points = np.vstack((roof, above, below))
    views = np.r_[np.full(len(roof), roof_views), np.full(len(above) + len(below), ghost_views)]
    truth = np.r_[np.zeros(len(roof), bool), np.ones(len(above) + len(below), bool)]
    return points, views, truth


def test_weak_parallel_layers_above_and_below_are_removed():
    points, views, truth = _roof_with_ghosts()

    ghost = ghost_layer_mask(points, views)

    assert not ghost[~truth].any()
    assert ghost[truth].mean() > 0.95


def test_tilted_and_vertical_surfaces_are_handled_alike():
    points, views, truth = _roof_with_ghosts()
    angle = np.deg2rad(30.0)
    tilt = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    wall = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)  # the roof stood up as a facade

    for rotation in (tilt, wall):
        ghost = ghost_layer_mask(points @ rotation.T + 100.0, views)
        assert not ghost[~truth].any()
        assert ghost[truth].mean() > 0.9


def test_layers_with_equal_view_support_are_kept():
    points, views, truth = _roof_with_ghosts(ghost_views=12)
    dense_copy = _grid(2.0, 6.0, 2.0, 6.0, 0.05, 4)
    dense_copy[:, 2] += 0.45

    ghost = ghost_layer_mask(np.vstack((points[~truth], dense_copy)), np.full(int((~truth).sum()) + len(dense_copy), 12))

    assert not ghost.any()


def test_steps_curbs_and_walls_beside_a_surface_are_kept():
    road = _grid(0.0, 4.0, 0.0, 6.0, 0.05, 5)
    curb = _grid(4.0, 8.0, 0.0, 6.0, 0.05, 6)
    curb[:, 2] += 0.15
    step = _grid(8.0, 12.0, 0.0, 6.0, 0.05, 7)
    step[:, 2] += 0.6
    rng = np.random.default_rng(8)
    wall = np.column_stack((np.full(4000, 2.0) + rng.normal(0, 0.01, 4000), rng.uniform(0, 6, 4000), rng.uniform(0.05, 2.0, 4000)))
    points = np.vstack((road, curb, step, wall))
    views = np.r_[np.full(len(road) + len(curb) + len(step), 12), np.full(len(wall), 3)]

    assert not ghost_layer_mask(points, views).any()


def test_units_per_metre_scales_every_distance():
    points, views, truth = _roof_with_ghosts()

    ghost = ghost_layer_mask(points * 10.0, views, settings={"units_per_metre": 10.0})

    assert not ghost[~truth].any()
    assert ghost[truth].mean() > 0.95


def test_excluded_classes_and_ineligible_points_stay():
    points, views, truth = _roof_with_ghosts()
    names = json.loads(CLASSES.read_text(encoding="utf-8"))["outdoor"]
    short = [name.split(",", 1)[0].strip() for name in names]
    labels = np.where(truth, short.index("tree") + 1, short.index("building") + 1).astype(np.uint8)

    eligible = eligible_mask(labels, names, ["tree"])

    assert not ghost_layer_mask(points, views, eligible).any()
    assert eligible_mask(labels, names, []).all()


def test_classified_cloud_and_scores_lose_the_same_rows(tmp_path):
    points, views, truth = _roof_with_ghosts()
    vertex = np.empty(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
                                          ("blue", "u1"), ("scalar_class", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points.T
    vertex["red"] = vertex["green"] = vertex["blue"] = 128
    vertex["scalar_class"] = 7
    ply = tmp_path / "classified.ply"
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(ply))
    scores = tmp_path / "scores.npz"
    np.savez(scores, view_count=views.astype(np.uint16), row=np.arange(len(points)))

    report = clean_layers_classified_cloud(ply, scores_path=scores, report_path=tmp_path / "layer_cleanup.json")

    kept = PlyData.read(str(ply))["vertex"].data
    with np.load(scores) as archive:
        rows = archive["row"]
    assert report["removed_points"] == len(points) - len(kept) > 0
    assert report["scores_filtered"] is True and report["view_support"] is True
    assert len(rows) == len(kept)
    assert np.allclose(points[rows, 2], kept["z"], atol=1e-6)
    assert not truth[rows].any() or truth[rows].mean() < 0.01
    assert json.loads((tmp_path / "layer_cleanup.json").read_text(encoding="utf-8"))["removed_points"] == report["removed_points"]
    assert clean_layers_classified_cloud(ply, {"enabled": False}) == {"enabled": False, "removed_points": 0}


def test_step6_runs_the_cleanup_only_for_outdoor_class_sets(tmp_path, monkeypatch):
    calls: list[dict] = []
    dense = tmp_path / "products" / "dense"
    dense.mkdir(parents=True)
    (dense.parent / "georeference.json").write_text("{}", encoding="utf-8")
    classified = tmp_path / "classified.ply"
    classified.write_bytes(b"ply")
    summary = SimpleNamespace(settings={}, record_stage=lambda *_args: None, report_dir=None)
    for name in ("_depth_prior_settings", "_depth_fill_settings", "_surface_fusion_settings", "_cleaning_settings",
                 "_plane_fill_settings", "_superpoint_vote_settings"):
        monkeypatch.setattr(pipeline, name, lambda _args: None)
    monkeypatch.setattr(pipeline, "snapshot_fine_terms", lambda *_args: None)
    monkeypatch.setattr(pipeline, "snapshot_instances", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_class_profiles_stage", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_release_fusion_cache", lambda *_args: None)
    monkeypatch.setattr("samcloud.colmap.layer_cleanup.clean_layers_classified_cloud",
                        lambda _ply, settings, **_kwargs: calls.append(settings) or {"enabled": True, "removed_points": 3})

    for class_set in ("indoor", "outdoor"):
        args = SimpleNamespace(classes_json=str(CLASSES), class_set=class_set, capture_type="drone_gps")
        pipeline._refine_after_classification(args, dense, classified, tmp_path / "scores.npz", summary, keep_caches=True)

    assert len(calls) == 1
    assert calls[0]["units_per_metre"] == 1.0
    assert summary.settings["layer_cleanup"]["removed_points"] == 3


def test_real_second_surface_of_another_class_stays_and_same_class_ghost_goes():
    names = json.loads(CLASSES.read_text(encoding="utf-8"))["outdoor"]
    short = [name.split(",", 1)[0].strip() for name in names]
    ground, building, road = (short.index(name) + 1 for name in ("ground", "building", "road"))
    from samcloud.colmap.layer_cleanup import DEFAULTS, family_ids

    points, views, truth = _roof_with_ghosts()
    carport = np.where(truth, building, ground)  # weak roof 0.5 m over the ground, 4 views: a carport
    ghost_roof = np.full(len(points), building)  # the same layer over a roof of its own class: a ghost
    road_ghost = np.where(truth, road, ground)  # one family (ground / road): still a ghost

    families = DEFAULTS["class_families"]
    assert not ghost_layer_mask(points, views, family=family_ids(carport, names, families)).any()
    for labels in (ghost_roof, road_ghost):
        ghost = ghost_layer_mask(points, views, family=family_ids(labels, names, families))
        assert not ghost[~truth].any()
        assert ghost[truth].mean() > 0.95


def test_score_rows_not_matching_leave_cloud_untouched(tmp_path):
    points, views, _truth = _roof_with_ghosts()
    vertex = np.empty(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("scalar_class", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points.T
    vertex["scalar_class"] = 7
    ply = tmp_path / "classified.ply"
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(ply))
    before = ply.read_bytes()
    scores = tmp_path / "scores.npz"
    np.savez(scores, view_count=views.astype(np.uint16), short=np.arange(5))

    report = clean_layers_classified_cloud(ply, scores_path=scores, report_path=tmp_path / "layer_cleanup.json")

    assert report["removed_points"] == 0 and "skipped" in report
    assert ply.read_bytes() == before
    assert "skipped" in json.loads((tmp_path / "layer_cleanup.json").read_text(encoding="utf-8"))


def test_step6_skips_the_cleanup_without_a_known_scale(tmp_path, monkeypatch):
    calls: list[dict] = []
    dense = tmp_path / "products" / "dense"
    dense.mkdir(parents=True)
    classified = tmp_path / "classified.ply"
    classified.write_bytes(b"ply")
    summary = SimpleNamespace(settings={}, record_stage=lambda *_args: None, report_dir=None)
    for name in ("_depth_prior_settings", "_depth_fill_settings", "_surface_fusion_settings", "_cleaning_settings",
                 "_plane_fill_settings", "_superpoint_vote_settings"):
        monkeypatch.setattr(pipeline, name, lambda _args: None)
    monkeypatch.setattr(pipeline, "snapshot_fine_terms", lambda *_args: None)
    monkeypatch.setattr(pipeline, "snapshot_instances", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_class_profiles_stage", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_release_fusion_cache", lambda *_args: None)
    monkeypatch.setattr("samcloud.core.metric_scale.metric_scale_decision",
                        lambda *_args, **_kwargs: SimpleNamespace(known_scale=False, units_per_metre=None))
    monkeypatch.setattr("samcloud.colmap.layer_cleanup.clean_layers_classified_cloud",
                        lambda _ply, settings, **_kwargs: calls.append(settings) or {"removed_points": 3})

    args = SimpleNamespace(classes_json=str(CLASSES), class_set="outdoor", capture_type="drone_gps")
    pipeline._refine_after_classification(args, dense, classified, tmp_path / "scores.npz", summary, keep_caches=True)

    assert calls == []
    assert "scale unknown" in summary.settings["layer_cleanup"]["skipped"]
    assert "scale unknown" in json.loads((dense / "layer_cleanup.json").read_text(encoding="utf-8"))["skipped"]
