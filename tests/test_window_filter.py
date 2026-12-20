# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic coverage for the window filter (points seen through windows to the outside)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from samcloud.colmap import window_filter as wf
from samcloud.colmap.plane_fill import View

WALL, CEILING, FLOOR, WINDOW, FURNITURE, UNKNOWN = 2, 3, 4, 6, 17, 0
SPACING = 0.05
OPENING = (1.5, 2.5, 0.9, 1.9)  # y0, y1, z0, z1 of both glazed openings


def _grid(a0: float, a1: float, b0: float, b1: float, step: float = SPACING) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.meshgrid(np.arange(a0, a1 + 1e-9, step), np.arange(b0, b1 + 1e-9, step))
    return a.ravel(), b.ravel()


def _in_opening(y: np.ndarray, z: np.ndarray, pad: float = 0.0) -> np.ndarray:
    y0, y1, z0, z1 = OPENING
    return (y > y0 - pad) & (y < y1 + pad) & (z > z0 - pad) & (z < z1 + pad)


def _glazed_wall(x: float, y0: float, y1: float) -> dict[str, np.ndarray]:
    """Wall at constant x with one opening: wall points, window frame ring, sparse glass points."""
    y, z = _grid(y0, y1, 0.0, 2.5)
    wall = np.column_stack([np.full(len(y), x), y, z])[~_in_opening(y, z, 0.08)]
    fy, fz = _grid(OPENING[0] - 0.08, OPENING[1] + 0.08, OPENING[2] - 0.08, OPENING[3] + 0.08, 0.02)
    ring = _in_opening(fy, fz, 0.08) & ~_in_opening(fy, fz)
    frame = np.column_stack([np.full(int(ring.sum()), x), fy[ring], fz[ring]])
    rng = np.random.default_rng(int(abs(x) * 100) + 7)
    glass = np.column_stack([np.full(25, x), rng.uniform(OPENING[0], OPENING[1], 25), rng.uniform(OPENING[2], OPENING[3], 25)])
    return {"wall": wall, "frame": frame, "glass": glass}


def _room(x0: float, x1: float, skip_x: tuple[float, ...]) -> list[tuple[np.ndarray, int]]:
    parts = []
    gx, gy = _grid(x0, x1, 0.0, 4.0)
    parts.append((np.column_stack([gx, gy, np.zeros(len(gx))]), FLOOR))
    parts.append((np.column_stack([gx, gy, np.full(len(gx), 2.5)]), CEILING))
    for y in (0.0, 4.0):
        a, z = _grid(x0, x1, 0.0, 2.5)
        parts.append((np.column_stack([a, np.full(len(a), y), z]), WALL))
    for x in (x0, x1):
        if x in skip_x:
            continue
        a, z = _grid(0.0, 4.0, 0.0, 2.5)
        parts.append((np.column_stack([np.full(len(a), x), a, z]), WALL))
    return parts


def _scene(seed: int = 20261126) -> dict[str, np.ndarray]:
    """Room A (x 0..4) with an exterior window at x=4, room B (x -3..0) behind a glass partition at x=0,
    a bush outside (x 5.5..6.0) and a table in room A. Small noise, no exact ties."""
    parts: list[tuple[np.ndarray, int, str]] = []
    for points, cls in _room(0.0, 4.0, skip_x=(0.0, 4.0)):
        parts.append((points, cls, "room_a"))
    for points, cls in _room(-3.0, 0.0, skip_x=(0.0,)):
        parts.append((points, cls, "room_b"))
    exterior = _glazed_wall(4.0, 0.0, 4.0)
    parts += [(exterior["wall"], WALL, "room_a"), (exterior["frame"], WINDOW, "frame"), (exterior["glass"], WINDOW, "glass")]
    sx, sy = _grid(4.02, 4.12, OPENING[0], OPENING[1], 0.02)
    sill = np.column_stack([sx, sy, np.full(len(sx), OPENING[2])])  # sill / reveal 2-12 cm behind the window plane
    parts.append((sill, WINDOW, "reveal"))
    partition = _glazed_wall(0.0, 0.0, 4.0)
    parts += [(partition["wall"], WALL, "partition"), (partition["frame"], WINDOW, "partition"),
              (partition["glass"], WINDOW, "glass")]
    by, bz = _grid(1.6, 2.4, 1.0, 1.8, 0.025)
    parts.append((np.column_stack([np.full(len(by), 5.75), by, bz]), UNKNOWN, "bush"))
    tx, ty = _grid(1.5, 2.5, 1.0, 2.0)
    parts.append((np.column_stack([tx, ty, np.full(len(tx), 0.75)]), FURNITURE, "room_a"))
    rng = np.random.default_rng(seed)
    xyz = np.concatenate([p for p, _, _ in parts]).astype(np.float64)
    xyz += rng.normal(0.0, 0.004, xyz.shape)
    labels = np.concatenate([np.full(len(p), c, np.uint8) for p, c, _ in parts])
    region = np.concatenate([np.full(len(p), r, dtype=object) for p, _, r in parts])
    return {"xyz": xyz, "labels": labels, "region": region}


def _look(index: int, centre, yaw_deg: float, pitch_deg: float = 0.0) -> View:
    yaw, pitch = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.vstack([right, down, forward])
    centre = np.asarray(centre, dtype=float)
    return View(index, f"view_{index:03d}.png", rotation, -rotation @ centre, 80.0, 80.0, 80.0, 60.0, 160, 120)


def _views(room_b: bool) -> list[View]:
    views: list[View] = []
    for centre in ((1.0, 1.6, 1.4), (1.2, 2.5, 1.3), (2.0, 2.0, 1.5), (2.6, 1.2, 1.2), (2.4, 3.0, 1.6)):
        for yaw, pitch in ((0, 0), (0, -20), (180, 0), (90, -30), (-90, -30)):
            views.append(_look(len(views), centre, yaw, pitch))
    if room_b:
        for centre in ((-1.0, 1.2, 1.4), (-2.0, 2.8, 1.4), (-1.5, 2.0, 1.2)):
            for yaw in (0, 90, 180, -90):
                for pitch in (0, -45):
                    views.append(_look(len(views), centre, yaw, pitch))
    return views


def _depth_reader(xyz: np.ndarray, occluder: np.ndarray):
    """Z-buffer depth maps; glass is transparent (stereo sees the scene behind it)."""
    occ = xyz[occluder]

    def read(view: View) -> np.ndarray:
        local = occ @ view.rotation.T + view.translation
        z = local[:, 2]
        ok = z > 0.05
        u = (view.fx * local[ok, 0] / z[ok] + view.cx).astype(np.int64)
        v = (view.fy * local[ok, 1] / z[ok] + view.cy).astype(np.int64)
        depth = np.full(view.width * view.height, np.inf)
        for du in (0, 1):
            for dv in (0, 1):
                uu, vv = u + du, v + dv
                inside = (uu >= 0) & (uu < view.width) & (vv >= 0) & (vv < view.height)
                np.minimum.at(depth, vv[inside] * view.width + uu[inside], z[ok][inside])
        depth[~np.isfinite(depth)] = 0.0
        return depth.reshape(view.height, view.width).astype(np.float32)

    return read


def _run(scene: dict, views: list[View], **overrides) -> tuple[np.ndarray, dict]:
    settings = wf.parse_settings({"enabled": True, **overrides})
    occluder = scene["region"] != "glass"
    return wf.through_window_mask(scene["xyz"], scene["labels"], views, _depth_reader(scene["xyz"], occluder),
                                  [WINDOW], [FLOOR, CEILING], settings)


@pytest.fixture(scope="module")
def scene() -> dict[str, np.ndarray]:
    return _scene()


@pytest.fixture(scope="module")
def visited(scene) -> tuple[np.ndarray, dict]:
    return _run(scene, _views(room_b=True))


def test_outside_points_seen_only_through_window_are_removed(scene, visited) -> None:
    removed, report = visited
    bush = scene["region"] == "bush"
    assert report["openings"] >= 2
    assert removed[bush].mean() >= 0.8
    assert removed.sum() == (removed & bush).sum()  # nothing but the outside scenery goes


def test_window_surface_frame_and_reveal_are_kept(scene, visited) -> None:
    removed, _ = visited
    assert not removed[scene["labels"] == WINDOW].any()
    assert not removed[scene["region"] == "reveal"].any()


def test_room_behind_interior_glass_seen_directly_is_kept_without_guard(scene) -> None:
    views = _views(room_b=True)
    removed, report = _run(scene, views, guard=False)
    settings = wf.parse_settings({"enabled": True})
    openings = wf.detect_openings(scene["xyz"][scene["labels"] == WINDOW], settings)
    counts = wf.count_observers(scene["xyz"], openings, views, _depth_reader(scene["xyz"], scene["region"] != "glass"),
                                settings)
    n_obs, n_through = counts["n_obs"].astype(int), counts["n_through"].astype(int)
    room_b = scene["region"] == "room_b"
    both = room_b & (n_through > 0) & (n_obs - n_through > 0)  # seen through the partition AND directly
    assert both.sum() > 1000
    assert removed[both].mean() < 0.01  # a point seen directly by more than 20 % of its observers always stays
    assert not removed[room_b & ((n_obs - n_through) * 5 > n_obs)].any()
    assert removed[scene["region"] == "bush"].mean() >= 0.8
    assert report["guarded_points"] == 0


def test_room_seen_only_through_glass_needs_the_footprint_guard(scene) -> None:
    views = _views(room_b=False)
    room_b = scene["region"] == "room_b"
    unguarded, _ = _run(scene, views, guard=False)
    guarded, report = _run(scene, views)
    assert unguarded[room_b].sum() > 100  # the ray test alone eats the room behind the glass partition
    assert not guarded[room_b].any()
    assert report["guarded_points"] >= unguarded[room_b].sum()
    assert guarded[scene["region"] == "bush"].mean() >= 0.8


def test_room_side_points_are_never_removed(scene, visited) -> None:
    removed, _ = visited
    x = scene["xyz"][:, 0]
    assert not removed[(x < 4.0 + 0.15) & (scene["region"] != "bush")].any()
    assert not removed[scene["region"] == "room_a"].any()


def test_margin_controls_the_kept_band(scene) -> None:
    removed, _ = _run(scene, _views(room_b=True), margin_m=0.05, guard=False)
    assert removed[scene["region"] == "reveal"].any()  # 2-12 cm behind the plane: only kept by the 15 cm margin


def test_result_is_deterministic(scene, visited) -> None:
    again, report = _run(scene, _views(room_b=True))
    assert np.array_equal(again, visited[0])
    assert report["window_planes"] == visited[1]["window_planes"]


def test_no_window_points_means_no_change(scene) -> None:
    labels = scene["labels"].copy()
    labels[labels == WINDOW] = WALL
    settings = wf.parse_settings({"enabled": True})
    removed, report = wf.through_window_mask(scene["xyz"], labels, _views(True), lambda view: None, [WINDOW],
                                             [FLOOR, CEILING], settings)
    assert not removed.any() and report["skipped"] == "no window plane"


def test_settings_defaults_overlay_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)
    defaults = wf.load_settings()  # shipped defaults since 2026-11-28
    assert defaults["enabled"] is True and defaults["margin_m"] == 0.25 and defaults["through_share"] == 0.8
    assert defaults["remove_outside_envelope"] is True
    assert wf.parse_settings(None)["enabled"] is False and wf.parse_settings(None)["margin_m"] == 0.15  # code defaults
    overlay = tmp_path / "overlay.yml"
    overlay.write_text("class_profiles:\n  window_filter:\n    enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    assert wf.load_settings()["enabled"] is False
    with pytest.raises(wf.WindowFilterError):
        wf.parse_settings({"margin": 0.1})
    with pytest.raises(wf.WindowFilterError):
        wf.parse_settings({"through_share": 0.0})
    from samcloud.engine.profiles.schema import parse_profiles

    parse_profiles({"version": 1, "window_filter": {"enabled": True}})  # section owned by the window filter


def test_run_stage_filters_rows_atomically(tmp_path: Path, scene, monkeypatch: pytest.MonkeyPatch) -> None:
    from plyfile import PlyData, PlyElement

    xyz, labels = scene["xyz"], scene["labels"]
    n = len(xyz)
    vertex = np.zeros(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("scalar_class", "u1"), ("instance_id", "u4"),
                                ("row", "i4")])
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["scalar_class"] = labels
    region = scene["region"]
    instance = np.zeros(n, np.uint32)
    instance[region == "bush"] = 1  # outside scenery: loses (almost) all points
    instance[labels == FURNITURE] = 2  # table in the room: untouched
    vertex["instance_id"] = instance
    vertex["row"] = np.arange(n)
    source = tmp_path / "in"
    source.mkdir()
    cloud = source / "classified.ply"
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(cloud))
    instances_payload = {"schema_version": 1, "count": 2, "points": int((instance > 0).sum()), "instances": [
        {"id": 1, "class_id": UNKNOWN, "label": "bush", "point_count": int((instance == 1).sum()), "centroid": [0, 0, 0]},
        {"id": 2, "class_id": FURNITURE, "label": "table", "point_count": int((instance == 2).sum()), "centroid": [0, 0, 0]}]}
    (source / "instances.json").write_text(json.dumps(instances_payload), encoding="utf-8")
    scores = source / "classified_scores.npz"
    np.savez(scores, top1_class=labels.astype(np.int16), conf=np.linspace(0, 1, n).astype(np.float32),
             class_names=np.array(["a", "b"]))
    dense = tmp_path / "dense"
    (dense / "sparse").mkdir(parents=True)
    (dense / "stereo" / "depth_maps").mkdir(parents=True)
    views = _views(room_b=True)
    occluder = scene["region"] != "glass"
    monkeypatch.setattr(wf, "_load_workspace", lambda path: (views, _depth_reader(xyz.astype(np.float32).astype(np.float64), occluder)))
    before = cloud.read_bytes()
    assert wf.run_stage(cloud, scores, dense, wf.parse_settings(None), log=None) is None  # disabled: nothing happens
    out = tmp_path / "out"
    report = wf.run_stage(cloud, scores, dense, wf.parse_settings({"enabled": True}), out_dir=out, log=None)
    assert cloud.read_bytes() == before
    removed = report["removed_points"]
    assert removed > 0
    written = PlyData.read(str(out / "classified.ply"))["vertex"].data
    kept_ids = np.asarray(written["row"])
    assert len(written) == n - removed
    bush_ids = np.flatnonzero(scene["region"] == "bush")
    assert np.isin(np.setdiff1d(np.arange(n), kept_ids), bush_ids).all()
    with np.load(out / "classified_scores.npz") as archive:
        assert len(archive["top1_class"]) == n - removed
        assert np.array_equal(archive["top1_class"], labels[kept_ids].astype(np.int16))
        assert list(archive["class_names"]) == ["a", "b"]
    instances_out = json.loads((out / "instances.json").read_text(encoding="utf-8"))
    kept_instance = np.asarray(written["instance_id"]).astype(int)
    by_id = {r["id"]: r for r in instances_out["instances"]}
    for iid in (1, 2):
        rows = int((kept_instance == iid).sum())
        if rows:
            assert by_id[iid]["point_count"] == rows
        else:
            assert iid not in by_id  # emptied instance dropped
    assert by_id[2] == instances_payload["instances"][1]  # untouched instance unchanged
    assert instances_out["count"] == len(instances_out["instances"])
    assert instances_out["points"] == int((kept_instance > 0).sum())
    assert report["instances_updated"] + report["instances_dropped"] == 1
    saved = json.loads((out / wf.REPORT_NAME).read_text(encoding="utf-8"))
    assert saved["removed_points"] == removed
    assert not list(out.glob(".*window_*"))  # no temporary files left behind
    skipped = wf.run_stage(cloud, scores, tmp_path / "missing", wf.parse_settings({"enabled": True}),
                           out_dir=tmp_path / "out2", log=None)
    assert skipped["removed_points"] == 0 and "dense workspace" in skipped["skipped"]


def test_updated_instances_recounts_and_drops_empty() -> None:
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [5, 5, 5], [6, 5, 5], [9, 9, 9]], dtype=np.float64) + 0.001
    instance_id = np.array([1, 1, 1, 2, 2, 0])
    removed = np.array([False, False, True, True, True, True])
    data = {"schema_version": 1, "count": 2, "points": 5, "instances": [
        {"id": 1, "point_count": 3, "label": "a"}, {"id": 2, "point_count": 2, "label": "b"}]}
    out, stats = wf.updated_instances(data, instance_id, xyz, removed)
    assert [r["id"] for r in out["instances"]] == [1]
    first = out["instances"][0]
    assert first["point_count"] == 2 and first["label"] == "a"
    assert np.allclose(first["centroid"], [0.501, 0.001, 0.001])
    assert np.allclose(first["bbox_max"], [1.001, 0.001, 0.001])
    assert out["count"] == 1 and out["points"] == 2
    assert stats == {"instances_updated": 1, "instances_dropped": 1}
    assert data["instances"][0]["point_count"] == 3  # input untouched


def test_guard_without_floor_or_ceiling_removes_nothing(scene) -> None:
    labels = scene["labels"].copy()
    labels[np.isin(labels, [FLOOR, CEILING])] = WALL
    settings = wf.parse_settings({"enabled": True})
    messages = []
    removed, report = wf.through_window_mask(scene["xyz"], labels, _views(True),
                                             _depth_reader(scene["xyz"], scene["region"] != "glass"), [WINDOW],
                                             [FLOOR, CEILING], settings, messages.append)
    assert not removed.any()
    assert report["guard_skipped"] == "no floor/ceiling points"
    assert any("floor/ceiling" in m for m in messages)
    unguarded, _ = wf.through_window_mask(scene["xyz"], labels, _views(True),
                                          _depth_reader(scene["xyz"], scene["region"] != "glass"), [WINDOW],
                                          [FLOOR, CEILING], wf.parse_settings({"enabled": True, "guard": False}))
    assert unguarded.any()  # with the guard switched off on purpose the filter still works


def test_compressed_or_misaligned_scores_fail_loudly(tmp_path: Path) -> None:
    import gzip

    plain = tmp_path / "classified_scores.npz"
    (tmp_path / "classified_scores.npz.zst").write_bytes(b"zst")
    with pytest.raises(wf.WindowFilterError):
        wf._resolve_scores(plain, in_place=True)
    gz = tmp_path / "other_scores.npz.gz"
    gz.write_bytes(gzip.compress(b"x"))
    with pytest.raises(wf.WindowFilterError):
        wf._resolve_scores(gz, in_place=True)
    assert wf._resolve_scores(gz, in_place=False) == gz
    assert wf._resolve_scores(tmp_path / "none.npz", in_place=True) is None
    with pytest.raises(wf.WindowFilterError):
        wf._check_scores_aligned({"top1_class": np.zeros(3)}, 4, plain)



def _scene_with_reflection_sheet(seed: int = 20261127) -> dict[str, np.ndarray]:
    """The base scene plus a sheet of window-labelled points OUTSIDE (x 4.6..6.4), perpendicular to the facade: the mirror
    image of an inner wall in the glass. It is planar and large enough to pass as a window plane of its own."""
    base = _scene()
    rng = np.random.default_rng(seed)
    sx, sz = _grid(4.6, 6.4, 1.0, 1.9, 0.03)
    sheet = np.column_stack([sx, np.full(len(sx), 1.9), sz]) + rng.normal(0.0, 0.004, (len(sx), 3))
    return {"xyz": np.concatenate([base["xyz"], sheet]),
            "labels": np.concatenate([base["labels"], np.full(len(sheet), WINDOW, np.uint8)]),
            "region": np.concatenate([base["region"], np.full(len(sheet), "sheet", dtype=object)])}


def test_window_plane_outside_the_envelope_is_no_opening() -> None:
    scene = _scene_with_reflection_sheet()
    views = _views(room_b=True)
    removed, report = _run(scene, views)
    assert len(report["openings_outside_envelope"]) >= 1
    assert all(item["inside_share"] < 0.5 for item in report["openings_outside_envelope"])
    assert removed[scene["region"] == "sheet"].mean() > 0.6
    for region in ("frame", "reveal", "room_a", "room_b", "partition"):
        assert not removed[scene["region"] == region].any(), region
    assert removed[scene["region"] == "bush"].mean() > 0.8
    _, report_off = _run(scene, views, opening_max_outside_m=0.0)
    assert "openings_outside_envelope" not in report_off
    assert report_off["openings"] == report["openings"] + len(report["openings_outside_envelope"])


def _scene_with_frameless_pane(seed: int = 20261128) -> dict[str, np.ndarray]:
    """The base scene with a second, frameless pane in the exterior wall (y 3.0..3.8, z 0.9..1.9: a hole in the wall without
    any window point, so no opening is detected there) and a reflection sheet outside behind it (x 4.7..6.2, y 3.4)."""
    base = _scene()
    xyz, labels, region = base["xyz"], base["labels"], base["region"]
    hole = (np.abs(xyz[:, 0] - 4.0) < 0.03) & (xyz[:, 1] > 3.0) & (xyz[:, 1] < 3.8) & (xyz[:, 2] > 0.9) & (xyz[:, 2] < 1.9) & (labels == WALL)
    rng = np.random.default_rng(seed)
    sx, sz = _grid(4.7, 6.2, 1.0, 1.8, 0.03)
    sheet = np.column_stack([sx, np.full(len(sx), 3.4), sz]) + rng.normal(0.0, 0.004, (len(sx), 3))
    keep = ~hole
    return {"xyz": np.concatenate([xyz[keep], sheet]),
            "labels": np.concatenate([labels[keep], np.full(len(sheet), UNKNOWN, np.uint8)]),
            "region": np.concatenate([region[keep], np.full(len(sheet), "sheet", dtype=object)])}


def test_outside_envelope_points_seen_only_from_inside_are_removed() -> None:
    scene = _scene_with_frameless_pane()
    views = _views(room_b=True)
    sheet = scene["region"] == "sheet"
    removed_off, report_off = _run(scene, views)
    assert report_off["outside_envelope_removed"] == 0
    # no opening at the frameless pane: the old rule only removes what some views also see through the framed window
    assert removed_off[sheet].mean() < 0.7
    removed, report = _run(scene, views, remove_outside_envelope=True)
    assert removed[sheet].mean() > 0.95
    assert report["outside_envelope_removed"] > 0
    for region in ("frame", "reveal", "room_a", "room_b", "partition", "glass"):
        assert not removed[scene["region"] == region].any(), region
    assert removed[scene["region"] == "bush"].mean() > 0.8
    # a camera outside the footprint that observes the sheet keeps it (outdoor capture)
    outdoor = views + [_look(len(views) + k, (7.5, 3.4 + 0.2 * k, 1.4), 180, 0) for k in range(-1, 2)]
    removed_outdoor, _ = _run(scene, outdoor, remove_outside_envelope=True)
    assert removed_outdoor[sheet].mean() < removed[sheet].mean() - 0.3


def test_envelope_check_keeps_every_window_of_the_base_scene(scene, visited) -> None:
    removed, report = visited
    assert report["openings_outside_envelope"] == []
    removed_off, _ = _run(scene, _views(room_b=True), opening_max_outside_m=0.0)
    assert np.array_equal(removed, removed_off)
    removed_env, _ = _run(scene, _views(room_b=True), remove_outside_envelope=True)
    assert not removed_env[np.isin(scene["region"], ["frame", "reveal", "room_a", "room_b", "partition"])].any()


def _scene_with_outer_blind(seed: int = 20261129) -> dict[str, np.ndarray]:
    """The base scene with an external blind 0.18 m outside the exterior window (x 4.18): horizontal slats of window points
    (2 rows per slat, 10 cm pitch) over the opening; the bush outside stays visible between the slats."""
    base = _scene()
    rng = np.random.default_rng(seed)
    ys = np.arange(OPENING[0] + 0.007, OPENING[1], 0.015)
    zs = np.concatenate([[z, z + 0.012] for z in np.arange(OPENING[2] + 0.047, OPENING[3] - 0.02, 0.10)])
    yy, zz = np.meshgrid(ys, zs)
    blind = np.column_stack([np.full(yy.size, 4.183), yy.ravel(), zz.ravel()]) + rng.normal(0.0, 0.003, (yy.size, 3))
    return {"xyz": np.concatenate([base["xyz"], blind]),
            "labels": np.concatenate([base["labels"], np.full(len(blind), WINDOW, np.uint8)]),
            "region": np.concatenate([base["region"], np.full(len(blind), "blind", dtype=object)])}


def test_outer_blind_layer_is_kept_with_reveal_merge() -> None:
    """Several parallel window planes (inner frame, outer blind 18 cm further out) are one opening: margin_m counts from the
    outermost layer, so the blind stays and only the scenery behind it goes. Without the merge the inner plane's margin
    (15 cm) removes the blind."""
    scene = _scene_with_outer_blind()
    views = _views(room_b=True)
    blind, bush = scene["region"] == "blind", scene["region"] == "bush"
    removed_old, report_old = _run(scene, views)
    assert report_old["opening_groups"] == []
    assert removed_old[blind].mean() > 0.5  # old rule: the blind lies 18 cm > 15 cm behind the inner window plane
    removed, report = _run(scene, views, reveal_merge_m=0.35)
    assert any(len(group) >= 2 for group in report["opening_groups"])
    assert not removed[blind].any()
    assert removed[bush].mean() > 0.8
    for region in ("frame", "reveal", "room_a", "room_b", "partition", "glass"):
        assert not removed[scene["region"] == region].any(), region


def test_reveal_merge_keeps_distant_or_offset_planes_apart() -> None:
    """Groups need parallel planes within reveal_merge_m and overlapping opening rasters: the exterior window (x 4) and the
    glass partition (x 0) stay two groups; reveal_merge_m 0 gives singletons."""
    scene = _scene_with_outer_blind()
    settings = wf.parse_settings({"enabled": True, "reveal_merge_m": 0.35})
    openings = wf.detect_openings(scene["xyz"][scene["labels"] == WINDOW], settings)
    groups = wf.group_parallel_openings(openings, settings)
    assert sorted(k for group in groups for k in group) == list(range(len(openings)))
    for group in groups:
        xs = [float(openings[k].origin[0]) for k in group]
        assert max(xs) - min(xs) < 0.35
    assert len(groups) < len(openings)
    assert wf.group_parallel_openings(openings, wf.parse_settings({"enabled": True})) == [[k] for k in range(len(openings))]


def test_reveal_merge_groups_use_complete_linkage() -> None:
    """Three parallel window planes 0.27 m apart with overlapping rasters (x 4.0 / 4.27 / 4.54): neighbours may merge, but no
    chain grows a group wider than reveal_merge_m (the outer plane is no layer of the inner one)."""
    settings = wf.parse_settings({"enabled": True, "reveal_merge_m": 0.35})
    mask = np.zeros((40, 50), dtype=bool)
    mask[8:32, 10:40] = True
    normal = np.array([1.0, 0.0, 0.0])
    eu, ev = wf._basis(normal)
    openings = [wf.Opening(k, normal, -x, np.array([x, 2.0, 1.4]), eu, ev, -1.0, -0.8, mask.copy(), 500)
                for k, x in enumerate((4.003, 4.271, 4.538))]
    groups = wf.group_parallel_openings(openings, settings)
    assert sorted(k for group in groups for k in group) == [0, 1, 2]
    assert max(len(group) for group in groups) == 2
    for group in groups:
        xs = [float(openings[k].origin[0]) for k in group]
        assert max(xs) - min(xs) <= 0.35
