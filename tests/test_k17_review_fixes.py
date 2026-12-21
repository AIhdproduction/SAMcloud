# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The six review findings of the earlier review rounds (synthetic data only).

1. class_refine rasters over the bulk of the cloud (far outliers) and a cell limit; the stairs terrain raster too.
2. One SAM3 model shared by the facade photo detector and the ortho windows.
3. Canopy chains A-B-C keep every canopy.
4. Bounding box before the class test: same results.
5. PLY and scores replaced together (rollback on a failed replace).
6. Facade images of earlier runs are listed as stale, nothing is deleted.
"""

from __future__ import annotations

import json
import re
import sys
import tracemalloc
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
from shapely.geometry import Polygon

from samcloud.buildings.extrude import extrude_lod1
from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.context import RefineContext
from samcloud.engine.class_refine.rules import run_rules
from samcloud.engine.class_refine.stage import class_names, run_stage

ROOT = Path(__file__).resolve().parents[1]
OUT = class_names("outdoor")
GROUND_SAMPLER = lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2)))  # noqa: E731


def oid(name: str) -> int:
    return OUT.index(name)


def _plane(x0, x1, y0, y1, z, step):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, z, dtype=np.float64)))


def _wall(x0, x1, y, z0, z1, step):
    xs, zs = np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step))
    return np.column_stack((xs.ravel(), np.full(xs.size, y, dtype=np.float64), zs.ravel()))


def _scene(seed: int = 4):
    """Ground 30 x 30 m, a 10 x 10 m roof at 6 m with a ground-labelled patch, two walls, a lawn labelled low vegetation."""
    rng = np.random.default_rng(seed)
    parts = [(_plane(0, 30, 0, 30, 0.0, 0.1), "ground", (140, 120, 90)),
             (_plane(10, 20, 10, 20, 6.0, 0.1), "building", (150, 70, 60)),
             (_wall(10, 20, 10.0, 0.1, 6.0, 0.1), "building", (128, 128, 128)),
             (_wall(10, 20, 20.0, 0.1, 6.0, 0.1), "building", (128, 128, 128)),
             (_plane(2, 6, 2, 6, 0.02, 0.1), "low vegetation", (150, 120, 100))]
    xyz = np.vstack([p for p, _, _ in parts]) + rng.normal(0, 0.003, (sum(len(p) for p, _, _ in parts), 3))
    labels = np.concatenate([np.full(len(p), oid(n), np.uint8) for p, n, _ in parts])
    rgb = np.vstack([np.tile(np.asarray(c, np.uint8), (len(p), 1)) for p, _, c in parts])
    patch = np.flatnonzero((np.abs(xyz[:, 2] - 6.0) < 0.05) & (xyz[:, 0] < 13) & (xyz[:, 0] > 10) & (xyz[:, 1] > 10) & (xyz[:, 1] < 13))
    labels[patch] = oid("ground")
    return xyz, rgb, labels, patch


RASTER_RULES = ("vegetation_on_terrain", "roof", "facade", "surface_regions")


def _section(**overrides) -> dict:
    sec = section_for(load_settings(), "outdoor")
    for name in list(sec["rules"]):
        sec["rules"][name] = {**sec["rules"][name], "enabled": name in RASTER_RULES, **overrides.get(name, {})}
    return sec


def _run(xyz, rgb, labels, sec):
    ctx = RefineContext(xyz, rgb, labels.copy(), OUT, None, sec, "outdoor")
    final, reports = run_rules(ctx)
    return final, {entry["rule"]: entry for entry in reports}


# ---------------------------------------------------------------------------------------------- 1. rasters
def test_raster_rules_run_with_far_outliers_and_stay_small():
    xyz, rgb, labels, patch = _scene()
    base, base_reports = _run(xyz, rgb, labels, _section())
    outliers = np.array([[10_000.0, 10_000.0, 0.0], [-10_000.0, 5.0, 3.0], [5.0, 10_000.0, 40.0]])
    xyz_o = np.vstack([xyz, outliers])
    rgb_o = np.vstack([rgb, np.full((3, 3), 128, np.uint8)])
    labels_o = np.concatenate([labels, np.full(3, oid("ground"), np.uint8)])
    tracemalloc.start()
    try:
        final, reports = _run(xyz_o, rgb_o, labels_o, _section())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    for name in RASTER_RULES:
        assert "error" not in reports[name] and "skipped" not in reports[name], reports[name]
        assert reports[name]["outside_raster_points"] == 3
    # without the fix: >= 4e8 cells (several GB) or a MemoryError per rule
    assert peak < 400e6, f"peak {peak / 1e6:.0f} MB"
    # the rasters are the same; only the voxel grids of the point features / edge links start at the (outlier-shifted)
    # minimum, which moves a handful of roof-edge points (13 of 113,400 here)
    assert np.mean(final[: len(xyz)] != base) < 1e-3
    for name in ("vegetation_on_terrain", "facade", "surface_regions"):
        assert reports[name]["changed_points"] == base_reports[name]["changed_points"]
    assert np.mean(final[patch] == oid("building")) > 0.98   # and the rules did work
    assert reports["vegetation_on_terrain"]["changed_points"] > 0


def test_raster_rule_over_the_cell_limit_is_skipped_with_a_reason():
    xyz, rgb, labels, _ = _scene()
    final, reports = _run(xyz, rgb, labels, _section(roof={"max_cells": 1000}))
    assert "raster too large" in reports["roof"]["skipped"]
    assert "error" not in reports["roof"]


def test_stairs_terrain_raster_ignores_far_outliers(caplog):
    from samcloud.outdoor_model.stairs import _cfg, _terrain_candidates

    xs, ys = np.meshgrid(np.arange(0, 20, 0.05), np.arange(0, 10, 0.05))
    z = 0.15 * np.clip(np.floor((xs - 8.0) / 0.3) + 1, 0, 4)           # four risers of 0.15 m, treads 0.3 m
    ground = np.column_stack((xs.ravel(), ys.ravel(), z.ravel()))
    ground = np.vstack([ground, [[10_000.0, 10_000.0, 0.0], [-9_000.0, 0.0, 0.0], [0.0, 12_000.0, 0.0]]])
    found = _terrain_candidates(ground, _cfg({}))
    assert "too large" not in caplog.text
    assert len(found) >= 1 and all(np.abs(c[:, :2]).max() < 100 for c in found)


# ---------------------------------------------------------------------------------------------- 2. one SAM3
def _fake_sam(monkeypatch, gpu_calls: list, loads: list):
    module = ModuleType("samcloud.engine.sam_labeler")

    class SemanticLabeler:  # stands in for the SAM3 model (no torch import)
        def __init__(self, *args, **kwargs):
            loads.append(1)

    module.SemanticLabeler = SemanticLabeler
    monkeypatch.setitem(sys.modules, "samcloud.engine.sam_labeler", module)
    import samcloud.core.gpu_memory as gpu_memory

    def usable(min_free_gb=0.0):
        gpu_calls.append(min_free_gb)
        return True, ""

    monkeypatch.setattr(gpu_memory, "gpu_usable", usable)


def test_photo_detector_and_ortho_windows_share_one_sam3(tmp_path, monkeypatch):
    from samcloud.buildings.facade_photos import FacadePhotoDetector
    from samcloud.buildings.facade_windows import ortho_windows_for

    calls: list = []
    photo = FacadePhotoDetector(tmp_path, None, {"enabled": True}, labeler_factory=lambda: calls.append(1) or object())
    windows = ortho_windows_for({"enabled": True}, photo)
    first = windows._labeler_or_none()
    assert first is not None and windows._labeler_or_none() is first and photo._labeler_or_none() is first
    assert len(calls) == 1                                    # the factory (= the model load) ran once
    windows.close()
    assert photo._labeler is first                            # the owner keeps it until its own close


def test_one_gpu_check_and_one_model_load_in_a_run(tmp_path, monkeypatch):
    from samcloud.buildings.facade_photos import FacadePhotoDetector
    from samcloud.buildings.facade_windows import ortho_windows_for

    gpu_calls, loads = [], []
    _fake_sam(monkeypatch, gpu_calls, loads)
    photo = FacadePhotoDetector(tmp_path, None, {"enabled": True})
    windows = ortho_windows_for({"enabled": True}, photo)
    assert photo._labeler_or_none() is not None
    assert windows._labeler_or_none() is photo._labeler
    assert len(gpu_calls) == 1 and len(loads) == 1
    # different prompts / confidence: no sharing (the windows load their own model)
    own = ortho_windows_for({"enabled": True, "conf": 0.6}, photo)
    own._labeler_or_none()
    assert len(loads) == 2
    # no photo detector: unchanged behaviour
    assert ortho_windows_for({"enabled": True}, None)._labeler_factory is None


def test_shared_labeler_unavailable_falls_back_to_the_classic_detector(tmp_path):
    from samcloud.buildings.facade_photos import FacadePhotoDetector
    from samcloud.buildings.facade_windows import ortho_windows_for

    photo = FacadePhotoDetector(tmp_path, None, {"enabled": True}, labeler_factory=lambda: None)
    windows = ortho_windows_for({"enabled": True}, photo)
    assert windows._labeler_or_none() is None
    assert "unavailable" in windows.report["gpu"]


# ---------------------------------------------------------------------------------------------- 3. canopy chains
def _model(poly: Polygon, top_z: float, building_id: int) -> SimpleNamespace:
    vertices, faces, roles = extrude_lod1(poly, top_z, 0.0)
    return SimpleNamespace(building_id=building_id, vertices=vertices, faces=faces, face_roles=roles, heights={}, status="ok")


def _grid(x0, x1, y0, y1, step):
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    return gx.ravel(), gy.ravel()


def _roof_and_ground(poly: Polygon, top_z: float = 3.0, step: float = 0.2):
    x0, y0, x1, y1 = poly.bounds
    gx, gy = _grid(x0, x1, y0, y1, step)
    top = np.column_stack([gx, gy, np.full(len(gx), top_z)])
    low = np.column_stack([gx, gy, np.full(len(gx), top_z - 0.2)])
    ground = np.column_stack([gx, gy, np.zeros(len(gx))])
    return np.vstack([top, low, ground]), np.concatenate([np.full(2 * len(gx), 6), np.full(len(gx), 2)])


def _walls(poly: Polygon, z0=0.3, z1=2.5, step=0.2, dz=0.1):
    ring = list(poly.exterior.coords)[:-1]
    out = []
    for a, b in zip(ring, ring[1:] + [ring[0]]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = float(np.linalg.norm(b - a))
        for d in np.arange(step / 2, length, step):
            p = a + (b - a) * (d / length)
            out.extend((p[0], p[1], float(z)) for z in np.arange(z0, z1 + 1e-9, dz))
    return np.asarray(out, float)


def test_canopy_chain_keeps_every_canopy():
    from samcloud.buildings.canopies import convert_open_buildings

    a_poly = Polygon([(0, 0), (10, 0), (10, 3), (0, 3)])
    b_poly = Polygon([(10, 0), (20, 0), (20, 3), (10, 3)])
    c_poly = Polygon([(20, 0), (30, 0), (30, 10), (20, 10)])
    a, b, c = _model(a_poly, 3.0, 1), _model(b_poly, 3.0, 2), _model(c_poly, 3.0, 3)
    a_xyz, a_cls = _roof_and_ground(a_poly)
    b_xyz, b_cls = _roof_and_ground(b_poly)
    walls = _walls(c_poly)
    hx, hy = _grid(20, 30, 0, 10, 0.2)
    xyz = np.vstack([a_xyz, b_xyz, walls, np.column_stack([hx, hy, np.zeros(len(hx))])])
    classes = np.concatenate([a_cls, b_cls, np.full(len(walls), 6), np.full(len(hx), 2)])
    b.heights["open_parts"] = [{"columns": [{}], "area_m2": 4.0, "top_z": 3.0, "thickness": 0.2, "status": "ok"}]

    kept, report = convert_open_buildings([a, b, c], SimpleNamespace(xyz=xyz, classes=classes), GROUND_SAMPLER,
                                          {"buildings": {"canopies": {"enabled": True}}})

    assert [m.building_id for m in kept] == [3]
    canopies = c.heights["canopies"]
    sources = sorted(r.get("evidence", {}).get("source_building", 0) for r in canopies)
    assert len(canopies) == 3 and sources == [0, 1, 2]       # B, A (via B) and B's open part
    assert [r["id"] for r in canopies] == [f"building-3-canopy-{n}" for n in (1, 2, 3)]
    assert all(col["id"].startswith(r["id"] + "-column-") for r in canopies for col in r["columns"])
    assert report["moved"] == [{"from": 2, "to": 3, "canopies": 2}]
    ids = {r["id"] for r in canopies}
    assert all(entry["canopy"] in ids for entry in report["converted"])  # the report follows the renumbering


# ---------------------------------------------------------------------------------------------- 4. bbox first
def test_building_mesh_green_points_identical_to_the_full_scan(monkeypatch):
    import samcloud.buildings.roof_form as roof_form
    from samcloud.buildings.green_roof import GREEN_CODES
    from samcloud.buildings.reconstruct import _building_mesh
    from samcloud.drone.contracts import ROOF_FLAT, PointSet

    rng = np.random.default_rng(3)
    roof = np.column_stack([rng.uniform(0, 10, 400), rng.uniform(0, 8, 400), rng.normal(5.0, 0.05, 400)])
    points = PointSet(roof, np.full(len(roof), ROOF_FLAT, dtype=np.uint8))
    cxyz = np.column_stack([rng.uniform(-20, 30, 20000), rng.uniform(-20, 30, 20000), rng.uniform(0, 8, 20000)])
    green = int(sorted(GREEN_CODES)[0])
    ccls = rng.choice(np.array([green, 2, 6, 11], dtype=np.uint8), 20000)
    context = PointSet(cxyz, ccls)
    seen = {}
    monkeypatch.setattr(roof_form, "building_mesh", lambda xyz, cfg: seen.setdefault("xyz", xyz))
    _building_mesh(points, {"buildings": {"roof_form": {"enabled": True}}}, context)
    # the roof-form expression (class test over the whole cloud, then the box)
    from shapely.geometry import MultiPoint

    from samcloud.buildings.reconstruct import shapely_contains

    lo, hi = roof.min(axis=0), roof.max(axis=0)
    near = np.flatnonzero(np.isin(ccls, GREEN_CODES) & np.all((cxyz[:, :2] >= lo[:2]) & (cxyz[:, :2] <= hi[:2]), axis=1)
                          & (cxyz[:, 2] >= float(np.median(roof[:, 2])) - 1.0))
    hull = MultiPoint(roof[:: max(1, len(roof) // 5000), :2]).convex_hull
    near = near[shapely_contains(hull, cxyz[near, 0], cxyz[near, 1])]
    expected = np.vstack([roof, cxyz[near]])
    assert len(near) > 10 and np.array_equal(seen["xyz"], expected)


def test_open_parts_gives_open_below_the_same_points_as_the_full_cloud(monkeypatch):
    import samcloud.buildings.canopies as canopies

    poly = Polygon([(0, 0), (20, 0), (20, 6), (0, 6)])
    model = _model(poly, 4.0, 7)
    gx, gy = _grid(0, 20, 0, 6, 0.1)
    roof = np.vstack([np.column_stack([gx, gy, np.full(len(gx), 4.0)]), np.column_stack([gx, gy, np.full(len(gx), 3.8)])])
    left = gx < 8
    ground = np.column_stack([gx[left], gy[left], np.zeros(int(left.sum()))])
    right = Polygon([(8, 0), (20, 0), (20, 6), (8, 6)])
    walls = _walls(right, 0.3, 3.5)
    walls = walls[walls[:, 0] > 8.2]
    rng = np.random.default_rng(5)
    around = np.column_stack([rng.uniform(-3, 23, 3000), rng.uniform(-3, 9, 3000), rng.uniform(0, 5, 3000)])
    xyz = np.vstack([roof, ground, walls, around])
    classes = np.concatenate([np.full(len(roof), 6), np.full(len(ground), 2), np.full(len(walls), 6),
                              rng.choice(np.array([2, 6, 108]), len(around))])
    real = canopies.open_below
    compared = []

    def spy(single, points, cls, sampler, cfg, others=None):
        here = real(single, points, cls, sampler, cfg, others)
        assert here == real(single, xyz, classes, sampler, cfg, others)
        compared.append(here)
        return here

    monkeypatch.setattr(canopies, "open_below", spy)
    canopies.open_parts(model, xyz, classes, GROUND_SAMPLER, {"enabled": True})
    assert compared, "open_parts never reached open_below"


# ---------------------------------------------------------------------------------------------- 5. PLY + scores
def _product(tmp_path):
    from samcloud.engine.profiles.cloud_io import write_cloud

    rng = np.random.default_rng(15)
    ground = _plane(0, 12, 0, 12, 0.0, 0.1)
    d = rng.normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    shrub = np.array([6, 6, 0.6]) + d * (rng.random(3000) ** (1 / 3))[:, None] * np.array([0.9, 0.9, 0.6])
    shrub = shrub[shrub[:, 2] > 0.05]
    xyz = np.vstack([ground, shrub])
    labels = np.full(len(xyz), oid("ground"), np.uint8)
    rgb = np.vstack([np.tile(np.array([140, 120, 90], np.uint8), (len(ground), 1)),
                     np.tile(np.array([60, 140, 50], np.uint8), (len(shrub), 1))])
    vertex = np.zeros(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                                       ("scalar_class", "u1")])
    for k, axis in enumerate("xyz"):
        vertex[axis] = xyz[:, k]
    for k, channel in enumerate(("red", "green", "blue")):
        vertex[channel] = rgb[:, k]
    vertex["scalar_class"] = labels
    ply = tmp_path / "classified.ply"
    write_cloud(ply, vertex)
    scores = tmp_path / "classified_scores.npz"
    np.savez(scores, top1_class=labels.copy(), top1_conf=np.ones(len(labels), np.float16))
    return ply, scores, labels


def test_scores_are_replaced_before_the_ply(tmp_path, monkeypatch):
    import samcloud.engine.class_refine.stage as stage
    from samcloud.engine.profiles.cloud_io import read_cloud

    ply, scores, labels = _product(tmp_path)
    order = []
    real = stage.os.replace

    def spy(src, dst):
        if ".refine_" in Path(src).name and Path(dst).name in (ply.name, scores.name):
            order.append(Path(dst).name)
        real(src, dst)

    monkeypatch.setattr(stage.os, "replace", spy)
    report = run_stage(ply, scores, "outdoor", None, tmp_path, log=None)
    assert report["changed_points"] > 0 and "warnings" not in report
    assert order == [scores.name, ply.name]
    with np.load(scores) as data:
        assert np.array_equal(data["top1_class"], read_cloud(ply)["scalar_class"])
    assert not [p.name for p in tmp_path.iterdir() if ".refine_" in p.name]


def test_failed_ply_replace_rolls_back_to_the_old_pair(tmp_path, monkeypatch):
    import samcloud.engine.class_refine.stage as stage
    from samcloud.engine.profiles.cloud_io import read_cloud

    ply, scores, labels = _product(tmp_path)
    real = stage.os.replace
    failed = []

    def flaky(src, dst):
        # the second file (the PLY) is locked: the first move onto it (the new version) fails; the scores are
        # already replaced by then and must be rolled back
        if Path(dst) == ply and not failed:
            failed.append(src)
            raise PermissionError(13, "file in use", str(dst))
        real(src, dst)

    monkeypatch.setattr(stage.os, "replace", flaky)
    report = run_stage(ply, scores, "outdoor", None, tmp_path, log=None)

    assert failed, "the PLY replace was not attempted"
    assert report["applied"] is False and report["outputs"] == []
    assert "previous PLY / scores pair is kept" in report["warnings"][0]
    assert np.array_equal(read_cloud(ply)["scalar_class"], labels)            # old PLY
    with np.load(scores) as data:
        assert np.array_equal(data["top1_class"], labels)                      # old scores (rolled back)
    assert not [p.name for p in tmp_path.iterdir() if ".refine_" in p.name]   # no temporaries / backups left
    saved = json.loads((tmp_path / "class_refine_report.json").read_text(encoding="utf-8"))
    assert saved["warnings"]


# ---------------------------------------------------------------------------------------------- 6. stale images
def test_facade_images_of_earlier_runs_are_marked_stale_not_deleted(tmp_path):
    from samcloud.buildings.facade_ortho import STALE_NAME, mark_stale, write_overview

    out = tmp_path / "facades"
    out.mkdir()
    for name in ("building-1_facade-0", "building-9_facade-2"):
        (out / f"{name}.png").write_bytes(b"png")
        (out / f"{name}.json").write_text("{}", encoding="utf-8")
    (out / "notes.txt").write_text("keep", encoding="utf-8")
    current = SimpleNamespace(png=out / "building-1_facade-0.png", json_path=out / "building-1_facade-0.json", shape=(10, 20),
                              building_id=1, facade_index=0, name="building-1_facade-0", length=5.0, z_max=3.0, z_min=0.0,
                              cell=0.02, view_names=["a"])

    stale = mark_stale(out, [current])
    page = write_overview(out, [current]).read_text(encoding="utf-8")

    assert stale == ["building-9_facade-2.json", "building-9_facade-2.png"]
    record = json.loads((out / STALE_NAME).read_text(encoding="utf-8"))
    assert record["stale"] == stale and record["current"] == ["building-1_facade-0.json", "building-1_facade-0.png"]
    assert all((out / name).exists() for name in stale) and (out / "notes.txt").exists()   # nothing deleted
    assert "building-1_facade-0.png" in page and "building-9" not in page                  # index: current only
    assert mark_stale(tmp_path / "missing", []) == []
    # a later run with the same facades: no stale entry left over in stale.json
    (out / "building-9_facade-2.png").unlink()
    (out / "building-9_facade-2.json").unlink()
    assert mark_stale(out, [current]) == [] and json.loads((out / STALE_NAME).read_text(encoding="utf-8"))["stale"] == []


def test_exports_viewer_and_share_never_read_the_facade_folder():
    pattern = re.compile(r"[\"']facades[\"']|_facade-|stale\.json")
    sources = [p for d in ("dxf", "bim", "share", "app") for p in (ROOT / "samcloud" / d).rglob("*.py")]
    sources += [ROOT / "samcloud" / "drone" / name for name in ("publish.py", "export.py")]
    users = [str(p.relative_to(ROOT)) for p in sources if pattern.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert users == []
