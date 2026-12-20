# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Depth model, depth fill and surface fusion for outdoor projects, plus the COLMAP companion of the
depth evidence of the AI review. No GPU, no project data."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from samcloud.assistant import review_depth
from samcloud.core.configuration import CONFIG_OVERLAY_ENV
from samcloud.engine import pipeline


def _overlay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    path = tmp_path / "overlay.yml"
    path.write_text(f"colmap:\n  dense_reconstruction:\n    outdoor_depth:\n      enabled: {str(enabled).lower()}\n",
                    encoding="utf-8")
    monkeypatch.setenv(CONFIG_OVERLAY_ENV, str(path))


@pytest.mark.parametrize("capture_type", ["drone_gps", "camera", "panorama_360"])
def test_outdoor_step6_follows_the_switch_and_uses_outdoor_values(tmp_path, monkeypatch, capture_type) -> None:
    _overlay(tmp_path, monkeypatch, True)
    args = Namespace(class_set="outdoor", capture_type=capture_type, depth_model="large")
    prior = pipeline._depth_prior_settings(args)
    assert prior is not None and (prior["provider"], prior["model"]) == ("depth_anything_v2", "large")
    fusion = pipeline._surface_fusion_settings(args)
    fill = pipeline._depth_fill_settings(args)
    assert fusion is not None and fill is not None  # snap mode keeps the fill
    assert fusion["plane_classes"] == [] and fusion["mirror_filter"] == {"enabled": False}
    assert fusion["max_prior_depth"] > 50 and fill["max_depth"] > 50 and fill["min_baseline_m"] >= 1.0
    assert pipeline._cleaning_settings(args) is None  # the fusion's visibility check replaces the point cleaning
    # per project: depth model off, fill off, fusion off
    assert pipeline._depth_prior_settings(Namespace(**{**vars(args), "depth_model": "off"})) is None
    assert pipeline._depth_fill_settings(Namespace(**{**vars(args), "depth_fill": "0"})) is None
    assert pipeline._surface_fusion_settings(Namespace(**{**vars(args), "surface_fusion": "0"})) is None
    # indoor keeps its own values
    indoor = Namespace(class_set="indoor", capture_type=capture_type, depth_model="large")
    assert pipeline._surface_fusion_settings(indoor)["plane_classes"] == ["ceiling", "floor", "wall"]
    assert pipeline._depth_fill_settings(indoor) is None or pipeline._depth_fill_settings(indoor)["max_depth"] == 4.0


def test_outdoor_step6_off_keeps_the_old_chain(tmp_path, monkeypatch) -> None:
    _overlay(tmp_path, monkeypatch, False)
    args = Namespace(class_set="outdoor", capture_type="drone_gps", depth_model="large")
    assert pipeline._depth_prior_settings(args) is None
    assert pipeline._depth_fill_settings(args) is None
    assert pipeline._surface_fusion_settings(args) is None
    assert pipeline._cleaning_settings(args) is not None


# ------------------------------------------------------------------------------------- AI review companion


def _row(source: str, ok: bool, score: float | None, views: int = 3, offset: float | None = 0.01,
         per_view: dict | None = None) -> dict:
    row = {"ok": ok, "source": source, "score": score, "views_used": views,
           "per_view": per_view or {f"v{i}": {"px": 50, "score": score} for i in range(views)}, "reason": "r"}
    if offset is not None:
        row["offset_m"] = offset
    return row


def test_with_companion_reports_sources_and_agreement() -> None:
    agree = review_depth.with_companion(_row("depth_prior", True, 0.8), _row("colmap_stereo", True, 0.7))
    assert agree["agreement"] == "agree" and set(agree["sources"]) == {"depth_prior", "colmap_stereo"}
    assert agree["score"] == 0.8 and "COLMAP depth 70%" in agree["reason"]
    disagree = review_depth.with_companion(_row("depth_prior", True, 0.9), _row("colmap_stereo", True, 0.3))
    assert disagree["agreement"] == "disagree"
    single = review_depth.with_companion(_row("depth_prior", True, 0.9), _row("colmap_stereo", False, None, views=1))
    assert single["agreement"] == "single" and single["score"] == 0.9


def test_same_source_falls_back_to_colmap_rows_when_the_priors_miss() -> None:
    before = review_depth.with_companion(_row("depth_prior", False, None, views=1), _row("colmap_stereo", True, 0.4))
    after = review_depth.with_companion(_row("depth_prior", True, 0.9), _row("colmap_stereo", True, 0.8))
    first, second = review_depth.same_source(before, after)
    assert first["source"] == second["source"] == "colmap_stereo"
    verdict = review_depth.compare(first, second)
    assert verdict["verdict"] == "better"
    both = review_depth.same_source(after, after)
    assert both[0]["source"] == "depth_prior"


def test_depth_source_measures_the_companion_next_to_the_priors() -> None:
    from k4_depth_synthetic import box_scene, ring_views, scene_source

    scene = box_scene([(1.0, 2.0, 1.0, 2.0, 0.0, 1.0)], (0.0, 3.0, 0.0, 3.0), 0.0)
    views = ring_views((1.5, 1.5, 0.5))
    prior = scene_source(scene, views)
    prior.status = {"available": True, "source": "depth_prior"}
    stereo = scene_source(scene, views)
    stereo.status = {"available": True, "source": "colmap_stereo"}
    prior.companion = stereo
    triangles = review_depth.box_triangles([(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)], 0.0, 1.0)
    row = prior.measure_triangles(np.asarray(triangles))
    assert row["ok"] and row["agreement"] == "agree"
    assert row["sources"]["colmap_stereo"]["score"] == row["sources"]["depth_prior"]["score"]
    judge = review_depth.DepthJudge(prior, {"available": True, "source": "depth_prior", "views": 8,
                                            "companion": "colmap_stereo", "companion_views": 8})
    assert "colmap_stereo" in review_depth.status_text(judge.status)


def test_unsnapped_classes_keep_their_measured_position(tmp_path) -> None:
    from plyfile import PlyData, PlyElement

    from samcloud.colmap.surface_fusion import consolidate_classified_cloud
    from test_plane_fill import WALL_Y, _views
    from test_surface_fusion import SETTINGS, _read, _workspace

    views = _views()
    dense, ply, priors = _workspace(tmp_path, views, lambda depth, bias, view: depth)
    rng = np.random.default_rng(3)
    wall = np.column_stack((rng.uniform(-1.0, 1.0, 3000), WALL_Y + rng.normal(0, 0.03, 3000), rng.uniform(0.3, 2.0, 3000)))
    data = np.zeros(len(wall), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
                                      ("blue", "u1"), ("scalar_class", "u1")])
    data["x"], data["y"], data["z"] = wall.T
    data["scalar_class"] = np.where(np.arange(len(wall)) % 2 == 0, 1, 2)  # 1 = building, 2 = tree
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(ply))
    settings = {**SETTINGS, "mode": "snap", "dedupe_m": 0.0, "class_coherence": False, "visibility_check": False,
                "unsnapped_classes": ["tree"]}
    report = consolidate_classified_cloud(dense, ply, views, priors.get, settings, class_names=["building", "tree"])
    out = PlyData.read(str(ply), mmap=False)["vertex"].data
    xyz, cls = _read(ply), np.asarray(out["scalar_class"])
    assert report["unsnapped"] == 1500
    assert np.std(xyz[cls == 1, 1]) < 0.01 < np.std(xyz[cls == 2, 1])  # building snapped onto one layer, foliage as measured


def test_keep_not_converged_leaves_unplaceable_points_unmoved() -> None:
    from samcloud.colmap.surface_fusion import DEFAULTS, Tsdf, snap_points

    tsdf = Tsdf(np.zeros(3), 0.1, (20, 20, 20), 0.3, "cpu")
    tsdf.tsdf[:] = 0.5  # flat field: no zero level a Newton step could reach
    tsdf.weight[:] = 10.0
    points = np.array([[1.0, 1.0, 1.0], [1.2, 0.8, 0.9]])
    settings = {**DEFAULTS, "max_residual_m": 0.01}
    _out, keep, stats, _n = snap_points(points, tsdf, settings)
    assert stats["not_converged"] == 2 and not keep.any()
    out, keep, stats, _n = snap_points(points, tsdf, {**settings, "keep_not_converged": True})
    assert keep.all() and np.allclose(out, points)


def test_below_measured_ground_drops_only_points_under_the_lowest_measured_point() -> None:
    from samcloud.colmap.depth_fill import _below_measured_ground

    existing = np.array([[0.5, 0.5, 0.0], [0.6, 0.4, 3.0], [5.5, 5.5, 2.0]])  # ground + roof in one column
    candidates = np.array([[0.4, 0.6, -0.5],   # under the measured ground: phantom
                           [0.4, 0.6, -0.1],   # within the margin
                           [0.4, 0.6, 1.5],    # between ground and roof (e.g. a facade): kept
                           [9.5, 9.5, -9.0]])  # column without measured points: no rule
    mask = _below_measured_ground(candidates, existing, {"below_ground_margin_m": 0.2, "below_ground_cell_m": 1.0})
    assert mask.tolist() == [True, False, False, False]
    assert _below_measured_ground(candidates, existing, {"below_ground_margin_m": 0.0}) is None
