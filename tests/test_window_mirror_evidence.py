# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""WP5 window/mirror plane evidence: products, loader, refinement and mirror veto (switch default off)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from openings3d_synth import make_plan
from samcloud.bim.openings3d.config import load_openings_config
from samcloud.bim.openings3d.detect import apply_photo_evidence, load_photo_evidence
from samcloud.bim.openings3d.walls import wall_lines
from samcloud.colmap import mirror_filter, window_filter
from samcloud.colmap.window_filter import Opening

CELL = 0.05


def _enabled(**overrides):
    values = {"enabled": True}
    values.update(overrides)
    return load_openings_config(overrides={"window_mirror_evidence": values})


def _rectangle_opening(x0=1.0, x1=2.4, z0=0.9, z1=2.1) -> Opening:
    """Opening on the wall plane y = 0 whose world convex hull is the given rectangle."""
    nu = int(round((x1 - x0) / CELL)) + 1
    nv = int(round((z1 - z0) / CELL)) + 1
    mask = np.ones((nv, nu), dtype=bool)
    origin = np.array([x0 - CELL / 2.0, 0.0, z0 - CELL / 2.0])
    return Opening(
        0,
        np.array([0.0, 1.0, 0.0]),
        0.0,
        origin,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        0.0,
        0.0,
        mask,
        int(mask.sum()),
    )


def _mirror_rectangle(x0=1.0, x1=2.4, z0=0.9, z1=2.1) -> mirror_filter.Mirror:
    """Mirror on the wall plane y = 0 whose world frame polygon is the given rectangle."""
    center = np.array([(x0 + x1) / 2.0, 0.0, (z0 + z1) / 2.0])
    # _polygons_world uses _basis([0, 1, 0]) -> u along -x, v along +z
    u0, u1 = center[0] - x1, center[0] - x0
    v0, v1 = z0 - center[2], z1 - center[2]
    polygon = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)
    return mirror_filter.Mirror(np.array([0.0, 1.0, 0.0]), 0.0, center, [polygon], [])


def _window_product(x0=1.0, x1=2.4, z0=0.9, z1=2.1):
    opening = _rectangle_opening(x0, x1, z0, z1)
    return window_filter.window_evidence_product([opening], CELL)


def _window_photo_product(x0=1.0, x1=2.4, z0=0.9, z1=2.1):
    """The normalised product ``load_photo_evidence`` returns."""
    raw = _window_product(x0, x1, z0, z1)
    return {
        "windows": [
            {"polygon": plane["polygon"], "area_m2": plane["area_m2"]}
            for plane in raw["planes"]
        ],
        "mirrors": [],
    }


def _mirror_product(x0=1.0, x1=2.4, z0=0.9, z1=2.1):
    product = mirror_filter.mirror_evidence_product(
        [_mirror_rectangle(x0, x1, z0, z1)], 1.0
    )
    planes = product["planes"]
    return {
        "windows": [],
        "mirrors": [
            {"polygon": polygon, "area_m2": plane["area_m2"]}
            for plane in planes
            for polygon in plane["frame_polygons"]
        ],
    }


def _evidence(items):
    plan = make_plan(4.0)
    config = load_openings_config()
    line = wall_lines(plan, config)[0]
    store = {line.id: SimpleNamespace(line=line, items=items)}
    return store, plan, line


def test_window_and_mirror_products_carry_normals_and_polygons(tmp_path) -> None:
    window = _window_product()
    assert window["kind"] == "window_evidence"
    plane = window["planes"][0]
    assert np.allclose(plane["normal"], [0.0, 1.0, 0.0])
    assert len(plane["polygon"]) >= 3
    assert plane["area_m2"] > 0.0

    mirror = mirror_filter.mirror_evidence_product([_mirror_rectangle()], 1.0)
    assert mirror["kind"] == "mirror_evidence"
    entry = mirror["planes"][0]
    assert np.allclose(entry["normal"], [0.0, 1.0, 0.0])
    assert entry["frame_polygons"] and len(entry["frame_polygons"][0]) >= 3

    target = tmp_path / "mirror_evidence.json"
    mirror_filter.write_mirror_evidence(
        target, [_mirror_rectangle()], units_per_metre=1.0
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["kind"] == "mirror_evidence"
    assert payload["planes"][0]["frame_polygons"]


def test_load_photo_evidence_reads_products_and_falls_back(tmp_path) -> None:
    config = _enabled()
    root = tmp_path / "primary"
    (root / "reports").mkdir(parents=True)
    (root / "reports" / "window_evidence.json").write_text(
        json.dumps(_window_product()), encoding="utf-8"
    )
    (root / "reports" / "mirror_evidence.json").write_text(
        json.dumps(mirror_filter.mirror_evidence_product([_mirror_rectangle()])),
        encoding="utf-8",
    )
    loaded = load_photo_evidence(root, config)
    assert loaded["windows"] and loaded["windows"][0]["polygon"]
    assert loaded["mirrors"] and loaded["mirrors"][0]["polygon"]

    fallback = tmp_path / "fallback"
    (fallback / "reports").mkdir(parents=True)
    (fallback / "products" / "dense").mkdir(parents=True)
    window_plane = _window_product()["planes"][0]
    (fallback / "reports" / "window_filter.json").write_text(
        json.dumps(
            {
                "window_planes": [
                    {
                        "normal": window_plane["normal"],
                        "origin": window_plane["origin"],
                        "opening_area": window_plane["area_m2"],
                        "polygon": window_plane["polygon"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    mirror_plane = mirror_filter.mirror_evidence_product([_mirror_rectangle()])[
        "planes"
    ][0]
    (fallback / "products" / "dense" / "surface_fusion.json").write_text(
        json.dumps(
            {
                "mirrors": [
                    {
                        "area": mirror_plane["area_m2"],
                        "frame_polygons": mirror_plane["frame_polygons"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    fallback_loaded = load_photo_evidence(fallback, config)
    assert fallback_loaded["windows"] and fallback_loaded["windows"][0]["polygon"]
    assert fallback_loaded["mirrors"] and fallback_loaded["mirrors"][0]["polygon"]

    empty = load_photo_evidence(tmp_path / "missing", config)
    assert empty == {"windows": [], "mirrors": []}


def test_window_plane_refines_a_noisy_window_and_switch_off_is_unchanged() -> None:
    config = _enabled()
    item = {
        "type": "window",
        "u0": 1.08,
        "u1": 2.48,
        "v0": 0.84,
        "v1": 2.16,
        "src": "photo+points",
    }
    store, plan, _line = _evidence([item])
    product = _window_photo_product()

    apply_photo_evidence(store, product, plan, config, [])
    assert item["photo_evidence"] == "window-plane"
    assert abs(item["u0"] - 1.0) < 0.03
    assert abs(item["u1"] - 2.4) < 0.03
    assert abs(item["v0"] - 0.9) < 0.03
    assert abs(item["v1"] - 2.1) < 0.03

    off_item = {
        "type": "window",
        "u0": 1.08,
        "u1": 2.48,
        "v0": 0.84,
        "v1": 2.16,
        "src": "photo+points",
    }
    off_store, off_plan, _ = _evidence([off_item])
    before = dict(off_item)
    apply_photo_evidence(off_store, product, off_plan, load_openings_config(), [])
    assert off_item == before


def test_mirror_plane_never_becomes_an_opening() -> None:
    config = _enabled()
    product = _mirror_product()

    # only mirror evidence: nothing is created
    empty_store, plan, _ = _evidence([])
    apply_photo_evidence(empty_store, product, plan, config, [])
    assert empty_store[next(iter(empty_store))].items == []

    # a photo-only candidate over the mirror is a veto
    photo_item = {
        "type": "window",
        "u0": 1.0,
        "u1": 2.4,
        "v0": 0.9,
        "v1": 2.1,
        "src": "photo",
    }
    photo_store, photo_plan, _ = _evidence([photo_item])
    rejected = []
    apply_photo_evidence(photo_store, product, photo_plan, config, rejected)
    assert photo_store[next(iter(photo_store))].items == []
    assert any(
        item.get("reason") == "mirror plane: no window opening" for item in rejected
    )

    # a wall-point-backed window over the mirror stays
    backed = {
        "type": "window",
        "u0": 1.0,
        "u1": 2.4,
        "v0": 0.9,
        "v1": 2.1,
        "src": "photo+points",
    }
    backed_store, backed_plan, _ = _evidence([backed])
    apply_photo_evidence(backed_store, product, backed_plan, config, [])
    assert backed_store[next(iter(backed_store))].items == [backed]


def test_report_carries_window_polygons_and_mirror_frame_polygons() -> None:
    mirror = _mirror_rectangle()
    report = mirror_filter.mirror_report([mirror], np.zeros(0, dtype=bool), frame_polygons=True)
    assert report["mirrors"][0]["frame_polygons"]

    x, y = np.meshgrid(np.arange(1.0, 2.41, 0.04), np.arange(-0.20, 0.21, 0.04))
    floor = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    ceiling = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 2.6)])
    wx, wz = np.meshgrid(np.arange(1.0, 2.41, 0.04), np.arange(0.9, 2.11, 0.04))
    rng = np.random.default_rng(7)
    window = np.column_stack([wx.ravel(), np.zeros(wx.size), wz.ravel()]) + rng.normal(
        0.0, 0.002, (wx.size, 3)
    )
    xyz = np.vstack([window, floor, ceiling])
    labels = np.concatenate(
        [
            np.full(len(window), 6, np.uint8),
            np.full(len(floor) + len(ceiling), 4, np.uint8),
        ]
    )
    settings = window_filter.parse_settings({"enabled": True})
    removed, report = window_filter.through_window_mask(
        xyz,
        labels,
        [],
        lambda _view: None,
        [6],
        [3, 4],
        settings,
        plane_polygons=True,
    )
    assert not removed.any()
    assert report["window_planes"]
    assert all(plane["polygon"] for plane in report["window_planes"])
    _removed, plain = window_filter.through_window_mask(
        xyz, labels, [], lambda _view: None, [6], [3, 4], settings
    )
    assert plain["window_planes"]
    assert all("polygon" not in plane for plane in plain["window_planes"])  # switch off: report keys unchanged


def _tiny_cloud(path):
    from plyfile import PlyData, PlyElement

    vertex = np.zeros(4, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("scalar_class", "u1")])
    vertex["x"] = [0, 1, 2, 3]
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(path))


def test_window_evidence_file_only_with_switch(tmp_path):
    cloud = tmp_path / "classified.ply"
    _tiny_cloud(cloud)
    settings = window_filter.parse_settings({"enabled": True})
    off = tmp_path / "off"
    window_filter.run_stage(
        cloud, None, None, settings, report_dir=off, mode="audit", log=None, write_evidence=False
    )
    assert (off / window_filter.REPORT_NAME).is_file()
    assert not (off / window_filter.WINDOW_EVIDENCE_NAME).exists()
    on = tmp_path / "on"
    window_filter.run_stage(
        cloud, None, None, settings, report_dir=on, mode="audit", log=None, write_evidence=True
    )
    assert json.loads((on / window_filter.WINDOW_EVIDENCE_NAME).read_text())["kind"] == "window_evidence"


def test_window_evidence_follows_config_switch(tmp_path, monkeypatch):
    cloud = tmp_path / "classified.ply"
    _tiny_cloud(cloud)
    settings = window_filter.parse_settings({"enabled": True})
    monkeypatch.setattr(mirror_filter, "evidence_switch_enabled", lambda: False)
    window_filter.run_stage(cloud, None, None, settings, report_dir=tmp_path / "a", mode="audit", log=None)
    assert not (tmp_path / "a" / window_filter.WINDOW_EVIDENCE_NAME).exists()
    monkeypatch.setattr(mirror_filter, "evidence_switch_enabled", lambda: True)
    window_filter.run_stage(cloud, None, None, settings, report_dir=tmp_path / "b", mode="audit", log=None)
    assert (tmp_path / "b" / window_filter.WINDOW_EVIDENCE_NAME).is_file()


def test_mirror_report_polygons_only_when_asked():
    mirror = _mirror_rectangle()
    mirror.filter_stats = {}
    plain = mirror_filter.mirror_report([mirror], np.zeros(1, dtype=bool))
    assert "frame_polygons" not in plain["mirrors"][0]
    rich = mirror_filter.mirror_report([mirror], np.zeros(1, dtype=bool), frame_polygons=True)
    assert rich["mirrors"][0]["frame_polygons"]
