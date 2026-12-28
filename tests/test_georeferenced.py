# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""One shared answer to "is this model georeferenced?", also without GPS and in a LOCAL survey system."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from samcloud.core.georeferenced import can_be_georeferenced, is_georeferenced
from samcloud.drone.perimeter import camera_positions_lv95
from samcloud.engine import pipeline
from samcloud.pointcloud.georeference import load_georeference, save_georeference
from test_photos_without_gps import MARKED, ORIGIN, TARGETS, _adjust, _clicks, _home_route, _mark, _model, _project
from samcloud.app import gcp_review
from samcloud.app.state import state
from synthetic_scene import _camera_centres


@pytest.fixture
def placed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request) -> Path:
    """Photos without usable GPS, placed by four marked control points."""
    crs = getattr(request, "param", "EPSG:2056+5728")
    project = _project(tmp_path / "flight")
    if crs == "LOCAL":
        path = project / "project.samcloud.yml"
        path.write_text(path.read_text(encoding="utf-8").replace("EPSG:2056+5728", "LOCAL"), encoding="utf-8")
    model = _model(project / "products" / "sparse" / "pre_gcp")
    (project / "products" / "gps_ref_unusable.txt").write_text("", encoding="utf-8")
    assert _adjust(project, model, crs=crs, search=False) is None
    monkeypatch.setattr(state, "active_project_directory", project)
    gcp_review._marking_model.cache_clear()
    for index, name in enumerate(MARKED, start=1):
        _mark(project, name, _clicks(TARGETS[name], index)[:3])
    assert _adjust(project, model, crs=crs) is not None
    return project


@pytest.mark.parametrize("placed", ["EPSG:2056+5728", "LOCAL"], indirect=True)
def test_a_continued_run_knows_the_position(placed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    products = placed / "products"
    local = not (products / "georeference.json").exists()
    assert is_georeferenced(placed) and can_be_georeferenced(placed) and not (products / "gps_ref.txt").exists()
    assert pipeline._may_be_georeferenced(products) and pipeline._outdoor_units_per_metre(products / "dense") == 1.0
    before = None if local else load_georeference(products / "georeference.json")
    dense = products / "dense"
    for name in ("images", "sparse", "sparse_txt", "stereo"):
        (dense / name).mkdir(parents=True)
    for name in ("stereo/patch-match.cfg", "stereo/fusion.cfg", "fused.ply", "fused.ply.vis"):
        (dense / name).write_text("x", encoding="utf-8")
    pycolmap.Reconstruction(products / "sparse" / "gcp_adjusted").write_text(dense / "sparse_txt")
    handed: list[bool] = []
    monkeypatch.setattr(pipeline, "_classify_and_finish", lambda *args, **_kwargs: handed.append(args[-1]))
    monkeypatch.setattr(pipeline, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_run_dense_stereo", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(pipeline, "_fuse_dense", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda *_args: "colmap")
    summary = SimpleNamespace(settings={}, times=None)
    monkeypatch.setattr(pipeline, "_with_times", lambda *_args: None)
    args = SimpleNamespace(colmap_bin=None, capture_type="drone_gps", class_set="outdoor")
    monkeypatch.setattr(pipeline, "_needs_depth_maps", lambda _args: False)
    for resume in (pipeline._resume_classification, pipeline._resume_dense_stereo):
        resume(args, products, placed / "reports", summary, None, {}, 2000, 3, 0, products / "classified" / "classified.ply")
    assert handed == [True, True]
    if not local:
        after = load_georeference(products / "georeference.json")
        np.testing.assert_allclose(after["translation"], before["translation"], atol=1e-3)


def test_the_boundary_uses_the_placed_cameras(placed: Path) -> None:
    sparse = placed / "products" / "sparse"
    pycolmap.Reconstruction(sparse / "gcp_adjusted").write(sparse)
    found = camera_positions_lv95(placed)
    truth = np.asarray(_camera_centres())[:, :2] + ORIGIN[:2]
    assert len(found) == len(truth) and max(np.linalg.norm(truth - xy, axis=1).min() for xy in found) < 0.5


def test_photos_without_any_position_are_not_georeferenced(tmp_path: Path) -> None:
    (tmp_path / "products").mkdir()
    assert not is_georeferenced(tmp_path) and not can_be_georeferenced(tmp_path)
    (tmp_path / "products" / "gps_ref.txt").write_text("", encoding="utf-8")
    assert not is_georeferenced(tmp_path) and can_be_georeferenced(tmp_path)
    summary = SimpleNamespace(settings={})
    assert not pipeline._resumed_georeference(tmp_path / "products", tmp_path, summary)  # nothing to fit from
    save_georeference(tmp_path / "products" / "georeference.json", {"method": "similarity_from_camera_centres"})
    (tmp_path / "products" / "gps_ref.txt").unlink()
    assert pipeline._resumed_georeference(tmp_path / "products", tmp_path, summary)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "control_points_report.json").write_text(json.dumps({"points": []}), encoding="utf-8")
    assert is_georeferenced(tmp_path)


@pytest.mark.anyio
@pytest.mark.parametrize("placed", ["LOCAL"], indirect=True)
async def test_the_start_page_does_not_miss_a_local_position(placed: Path) -> None:
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home_route)
        await user.open("/")
        await user.should_not_see(marker="no-position")
        (placed / "reports" / "control_points_report.json").write_text("{}", encoding="utf-8")
        await user.open("/")
        await user.should_see(marker="no-position")
