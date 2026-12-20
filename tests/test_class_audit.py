# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class audit tool: projection, occlusion, voxel statistics, evidence counting and shadow manifests."""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pytest

from samcloud.tools.class_audit import geometry as geo
from samcloud.tools.class_audit.cameras import View, look_at, project_np, visible_points, zbuffer
from samcloud.tools.class_audit.common import load_class_table, read_cloud, read_vis_csr, write_cloud, invert_vis
from samcloud.tools.class_audit.evidence import accumulate_view, own_class_views, top3
from samcloud.tools.class_audit.metrics import compare_markdown, compute_metrics
from samcloud.tools.class_audit.render import render_view, spot_cameras
from samcloud.tools.class_audit.shadow import build_manifest, check_manifest, create_shadow


def _plane(rng, centre, size, normal_axis, n, noise=0.002):
    """Noisy points on an axis-aligned square (off grid boundaries)."""
    pts = rng.uniform(-size / 2, size / 2, (n, 3))
    pts[:, normal_axis] = rng.normal(0, noise, n)
    return pts + np.asarray(centre)


# --------------------------------------------------------------------------- cameras
def test_projection_round_trip():
    rng = np.random.default_rng(1)
    view = look_at([0.31, -2.07, 1.43], [0.02, 0.11, 0.97], fov_deg=60, width=640, height=480)
    pts = rng.uniform(-0.5, 0.5, (500, 3)) + [0.02, 0.11, 0.97]
    u, v, z = project_np(view, pts)
    assert np.all(z > 0)
    cam = np.column_stack([(u - view.cx) / view.fx * z, (v - view.cy) / view.fy * z, z])
    back = (cam - view.translation) @ view.rotation  # R^T (x - t)
    assert np.allclose(back, pts, atol=1e-9)
    # target projects onto the principal point and screen-up is world +z
    tu, tv, _ = project_np(view, np.array([[0.02, 0.11, 0.97], [0.02, 0.11, 1.2]]))
    assert abs(tu[0] - 320) < 1e-6 and abs(tv[0] - 240) < 1e-6
    assert tv[1] < tv[0]
    again = View.from_dict(view.to_dict())
    assert np.allclose(project_np(again, pts)[0], u)
    compact = View.from_dict({"eye": [0.31, -2.07, 1.43], "target": [0.02, 0.11, 0.97], "fov_deg": 60,
                              "width": 640, "height": 480})
    assert np.allclose(project_np(compact, pts)[1], v)


def test_top_camera_is_north_up():
    cams = spot_cameras([0, 0, 0], [1, 1, 1], margin=0.2)
    assert [c["name"] for c in cams] == ["oblique_0", "oblique_1", "oblique_2", "top"]
    top = View.from_dict(cams[3])
    u, v, _ = project_np(top, np.array([[0.5, 0.5, 0.5], [0.5, 0.9, 0.5], [0.9, 0.5, 0.5]]))
    assert v[1] < v[0] and u[2] > u[0]  # +y is up, +x is right in the top view


def test_zbuffer_occlusion():
    rng = np.random.default_rng(2)
    view = look_at([0, 0, 0], [0, 0, 5], up=[0, -1, 0], fov_deg=60, width=200, height=200)
    front = _plane(rng, [-0.6, 0.03, 2.013], 1.2, 2, 20000)   # covers the left half of the image
    back = _plane(rng, [0.01, 0.02, 4.017], 4.0, 2, 40000)
    pts = np.vstack([front, back])
    u, v, z = project_np(view, pts)
    inside = (u >= 0) & (u < 200) & (v >= 0) & (v < 200)
    vis = visible_points(u[inside], v[inside], z[inside], 200, 200, depth_map=None)
    is_back = np.zeros(len(pts), bool)
    is_back[len(front):] = True
    is_back = is_back[inside]
    # back points behind the front square are hidden, the rest of the back plane is visible
    behind = is_back & (u[inside] < 90) & (u[inside] > 10) & (np.abs(v[inside] - 102) < 45)
    clear = is_back & (u[inside] > 130)
    assert vis[~is_back].mean() > 0.95
    assert vis[behind].mean() < 0.05
    assert vis[clear].mean() > 0.95
    # a measured depth map takes precedence over the point z-buffer
    depth = np.full((100, 100), 2.0, np.float32)
    vis_depth = visible_points(u[inside], v[inside], z[inside], 200, 200, depth_map=depth)
    assert vis_depth[is_back].mean() < 0.01
    d, owner = zbuffer(np.array([10.2, 10.4]), np.array([5.1, 5.3]), np.array([3.0, 2.0]), 20, 20)
    assert owner[5, 10] == 1 and d[5, 10] == 2.0


# --------------------------------------------------------------------------- voxel statistics
def test_connected_components_same_class():
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 0.4, (3000, 3)) + 0.013
    b = rng.uniform(0, 0.4, (3000, 3)) + [2.013, 0.013, 0.013]       # far away, same class
    c = rng.uniform(0, 0.4, (1500, 3)) + [0.413, 0.013, 0.013]       # touches a, other class
    d = rng.uniform(0, 0.02, (20, 3)) + [1.017, 1.017, 1.017]        # tiny isolated blob of class 1
    xyz = np.vstack([a, b, c, d]).astype(np.float32)
    cls = np.r_[np.full(3000, 1), np.full(3000, 1), np.full(1500, 2), np.full(20, 1)].astype(np.uint8)
    point_comp, comp_class, comp_size = geo.same_class_components(xyz, cls, 0.05)
    assert sorted(comp_size.tolist()) == [20, 1500, 3000, 3000]
    assert len(set(point_comp[:3000])) == 1 and point_comp[0] != point_comp[3000]
    stats = geo.component_stats(point_comp, comp_class, comp_size, [1, 2], min_points=100)
    assert stats[1]["components"] == 3 and stats[1]["small_components"] == 1
    assert stats[1]["small_share"] == pytest.approx(20 / 6020)
    assert stats[2]["components"] == 1 and stats[2]["largest_share"] == 1.0


def test_entropy_and_salt_and_pepper():
    rng = np.random.default_rng(4)
    pure = rng.uniform(0.01, 0.09, (400, 3))
    mixed = rng.uniform(0.01, 0.09, (400, 3)) + [0.2, 0, 0]
    cls = np.r_[np.ones(400), np.r_[np.ones(200), np.full(200, 2)]].astype(np.uint8)
    xyz = np.vstack([pure, mixed]).astype(np.float32)
    grid = geo.VoxelGrid(xyz, 0.1, origin=np.zeros(3))
    voxels, entropy, point_entropy, _ = geo.voxel_entropy(xyz, cls, 0.1, grid)
    assert sorted(np.round(entropy, 6).tolist()) == [0.0, 1.0]
    assert np.allclose(point_entropy[:400], 0) and np.allclose(point_entropy[400:], 1)

    # 5x5x3 block of class 1 voxels with one class-2 voxel in the middle
    centres = np.array([(x, y, z) for x in range(5) for y in range(5) for z in range(3)], float) * 0.1 + 0.05
    xyz = np.repeat(centres, 10, axis=0) + rng.uniform(-0.03, 0.03, (len(centres) * 10, 3))
    cls = np.ones(len(xyz), np.uint8)
    middle = np.all(np.isclose(np.repeat(centres, 10, axis=0), [0.25, 0.25, 0.15]), axis=1)
    cls[middle] = 2
    flag, _v, vflag, majority = geo.salt_and_pepper(xyz.astype(np.float32), cls, 0.1)
    assert vflag.sum() == 1
    assert flag[middle].all() and not flag[~middle].any()


def test_pca_normals_of_floor_and_wall():
    rng = np.random.default_rng(5)
    floor = _plane(rng, [0.013, 0.017, 0.0], 2.0, 2, 20000)
    wall = _plane(rng, [3.013, 0.017, 1.0], 2.0, 0, 20000)
    normals, planarity, _ = geo.pca_normals(np.vstack([floor, wall]).astype(np.float32), 0.1)
    assert np.median(np.abs(normals[:20000, 2])) > 0.98
    assert np.median(np.abs(normals[20000:, 0])) > 0.98
    assert np.median(planarity) > 0.5


# --------------------------------------------------------------------------- evidence
def test_vis_reader_and_evidence_counting(tmp_path):
    vis = [np.array([0, 2], np.uint32), np.array([], np.uint32), np.array([1], np.uint32), np.array([2, 1, 0], np.uint32)]
    path = tmp_path / "fused.ply.vis"
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(vis)))
        for item in vis:
            handle.write(struct.pack("<I", len(item)))
            handle.write(item.astype("<u4").tobytes())
    offsets, indices = read_vis_csr(path)
    assert offsets.tolist() == [0, 2, 2, 3, 6] and indices.tolist() == [0, 2, 1, 2, 1, 0]
    view_offsets, point_ids = invert_vis(offsets, indices, 3)
    assert point_ids[view_offsets[0]:view_offsets[1]].tolist() == [0, 3]
    assert point_ids[view_offsets[2]:view_offsets[3]].tolist() == [0, 3]

    hits = np.zeros((3, 5), np.uint8)
    seen = np.zeros(3, np.uint16)
    labels = np.zeros((10, 10), np.uint8)
    labels[:, :5] = 2
    labels[:, 5:] = 3
    ids = np.array([0, 1, 2])
    u, v = np.array([2.3, 7.4, 7.6]), np.array([4.2, 4.4, 4.6])
    z = np.array([1.0, 1.0, 3.0])
    depth = np.full((10, 10), 1.0, np.float32)   # point 2 is hidden behind the measured surface
    for _ in range(3):
        accumulate_view(hits, seen, ids, u, v, z, labels, depth, 10, 10)
    accumulate_view(hits, seen, ids, u, v, z, np.full((10, 10), 4, np.uint8), None, 10, 10)
    assert seen.tolist() == [4, 4, 1]
    assert hits[0, 2] == 3 and hits[1, 3] == 3 and hits[2, 4] == 1 and hits[0, 4] == 1
    win_class, win_views = top3(hits)
    assert win_class[0].tolist() == [2, 4, 0] and win_views[0].tolist() == [3, 1, 0]
    evidence = {f"win{k}_class": win_class[:, k - 1] for k in (1, 2, 3)}
    evidence.update({f"win{k}_views": win_views[:, k - 1] for k in (1, 2, 3)})
    assert own_class_views(evidence, np.array([4, 3, 2], np.uint8)).tolist() == [1, 3, 0]
    saturated = np.full((1, 3), 255, np.uint8)
    accumulate_view(saturated, np.zeros(1, np.uint16), np.array([0]), np.array([1.0]), np.array([1.0]),
                    np.array([1.0]), np.full((10, 10), 1, np.uint8), None, 10, 10)
    assert saturated[0, 1] == 255


# --------------------------------------------------------------------------- metrics / render
def _room_cloud(rng, salt: bool):
    floor = _plane(rng, [0.013, 0.017, 0.0], 3.0, 2, 30000)
    wall = _plane(rng, [1.513, 0.017, 1.2], 2.4, 0, 20000)
    xyz = np.vstack([floor, wall]).astype(np.float32)
    table = load_class_table("indoor")
    cls = np.r_[np.full(30000, table.id_of("floor")), np.full(20000, table.id_of("wall"))].astype(np.uint8)
    if salt:
        flip = rng.choice(30000, 300, replace=False)
        cls[flip] = table.id_of("furniture")
    return xyz, cls, table


def test_metrics_and_compare(tmp_path):
    rng = np.random.default_rng(6)
    xyz, cls, table = _room_cloud(rng, salt=False)
    write_cloud(tmp_path / "a.ply", xyz, cls)
    xyz_b, cls_b, _ = _room_cloud(np.random.default_rng(6), salt=True)
    write_cloud(tmp_path / "b.ply", xyz_b, cls_b)
    assert read_cloud(tmp_path / "a.ply").cls.tolist() == cls.tolist()
    a = compute_metrics(tmp_path / "a.ply", "indoor", log=lambda *_: None)
    b = compute_metrics(tmp_path / "b.ply", "indoor", log=lambda *_: None)
    assert a["classes"]["floor"]["points"] == 30000 and a["classes"]["wall"]["components"] == 1
    assert a["global"]["salt_pepper_share"] < b["global"]["salt_pepper_share"]
    assert b["classes"]["furniture"]["small_share"] > 0.9
    assert a["classes"]["floor"]["entropy_mean"] < b["classes"]["floor"]["entropy_mean"]
    text = compare_markdown(a, b)
    assert "| furniture | 0 | 300 | new |" in text
    json.dumps(a)


def test_render_identical_viewpoints():
    rng = np.random.default_rng(7)
    xyz, cls, table = _room_cloud(rng, salt=False)
    cams = spot_cameras(xyz.min(axis=0), xyz.max(axis=0), margin=0.2, width=160, height=120)
    view = View.from_dict(cams[0])
    first = render_view(xyz, table.colours[cls], view, spacing=0.02)
    second = render_view(xyz, table.colours[cls], View.from_dict(cams[0]), spacing=0.02)
    assert np.array_equal(first, second)
    assert np.mean(np.any(first != 255, axis=2)) > 0.1


# --------------------------------------------------------------------------- shadow
def test_shadow_manifest(tmp_path):
    project = tmp_path / "proj"
    files = {
        "project.samcloud.yml": "project:\n  name: proj\n",
        "processing_cache/cache.json": '{"class_set": "indoor"}',
        "processing_cache/classified_after_sam.ply": "cloud",
        "processing_cache/dense/stereo/depth_maps/a.jpg.geometric.bin": "depth",
        "processing_cache/dense/images/a.jpg": "image",
        "processing_cache/dense/sam_labels/a.jpg.png": "labels",
        "processing_cache/dense/fused.ply.vis": "vis",
        "products/classified/classified.ply": "final",
        "colmap/database.db": "skip me",
    }
    for relative, text in files.items():
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    info = create_shadow(project, "variant_a", ab_root=tmp_path / "_ab", log=lambda *_: None)
    shadow = tmp_path / "_ab" / "variant_a"
    assert info["linked_files"] == 2 and not (shadow / "colmap").exists()
    linked = shadow / "processing_cache/dense/stereo/depth_maps/a.jpg.geometric.bin"
    copied = shadow / "processing_cache/dense/sam_labels/a.jpg.png"
    assert os.path.samefile(linked, project / "processing_cache/dense/stereo/depth_maps/a.jpg.geometric.bin")
    assert not os.path.samefile(copied, project / "processing_cache/dense/sam_labels/a.jpg.png")
    manifest = json.loads((shadow / "_shadow_original_manifest.json").read_text(encoding="utf-8"))
    assert check_manifest(project, manifest)["ok"]
    # pipeline-like writes in the shadow never reach the original
    copied.write_text("new labels", encoding="utf-8")
    (shadow / "products/classified/classified.ply").write_text("variant", encoding="utf-8")
    (shadow / "processing_cache/dense/surface_fusion.json").write_text("{}", encoding="utf-8")
    assert check_manifest(project, manifest)["ok"]
    # a change in the original is detected
    (project / "products/classified/classified.ply").write_text("changed!", encoding="utf-8")
    result = check_manifest(project, manifest)
    assert not result["ok"] and result["changed"] == ["products/classified/classified.ply"]
    with pytest.raises(FileExistsError):
        create_shadow(project, "variant_a", ab_root=tmp_path / "_ab", log=lambda *_: None)
    assert set(build_manifest(project)["files"]) == set(manifest["files"])
