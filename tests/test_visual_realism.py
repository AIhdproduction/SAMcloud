# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic tests of the P1c realism measurement (samcloud.assistant.visual.realism) and the realism / hygiene split.

The "photos" are rendered from a TRUE scene with the module's own rasteriser: measured depth = true z-buffer, the SAM
labels = true face groups, the photo edges = the visible true model edges drawn with their normal orientation.  The
model that is measured differs from the truth in controlled ways (a box shifted by 0.2 m, a ghost box in free space).
Coordinates avoid pixel / voxel boundaries; no GPU, no real project.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.assistant.visual import realism
from samcloud.assistant.visual.model_geometry import ModelGeometry
from samcloud.tools.class_audit.cameras import View

LABEL_OF_GROUP = {"wall": 2, "floor": 4, "furniture": 17, "opening": 6}


# --------------------------------------------------------------------------------------------------------- scene
def _box(center, size, element_id, element_type="furniture", kind="furniture"):
    cx, cy, cz = center
    sx, sy, sz = (value / 2.0 for value in size)
    corners = np.array([[cx + dx * sx, cy + dy * sy, cz + dz * sz] for dz in (-1, 1) for dy in (-1, 1) for dx in (-1, 1)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = []
    for a, b, c, d in quads:
        faces.append(corners[[a, b, c]])
        faces.append(corners[[a, c, d]])
    edge_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    edges = [corners[[a, b]] for a, b in edge_pairs]
    return faces, edges, [element_id] * len(faces), [element_type] * len(faces), [kind] * len(faces), \
        [element_id] * len(edges), [element_type] * len(edges), ["furniture_vertical"] * len(edges)


def _quad(p0, p1, p2, p3, element_id, element_type, kind, edge_kind):
    p = [np.asarray(v, float) for v in (p0, p1, p2, p3)]
    faces = [np.array([p[0], p[1], p[2]]), np.array([p[0], p[2], p[3]])]
    edges = [np.array([p[i], p[(i + 1) % 4]]) for i in range(4)]
    return faces, edges, [element_id] * 2, [element_type] * 2, [kind] * 2, [element_id] * 4, [element_type] * 4, [edge_kind] * 4


def _geometry(*parts) -> ModelGeometry:
    faces, edges, fid, ftype, fkind, eid, etype, ekind = [], [], [], [], [], [], [], []
    for part in parts:
        f, e, a, b, c, d, g, h = part
        faces += f
        edges += e
        fid += a
        ftype += b
        fkind += c
        eid += d
        etype += g
        ekind += h
    return ModelGeometry(faces=np.asarray(faces), face_element_id=fid, face_element_type=ftype, face_kind=fkind,
                         edges=np.asarray(edges), edge_element_id=eid, edge_element_type=etype, edge_kind=ekind)


BOX_TRUE = (0.03, 0.02, 0.45)
BOX_SIZE = (0.83, 1.21, 0.9)


def _room(box_center=BOX_TRUE, *, extra=()):
    floor = _quad((-3.03, -3.02, 0.0), (3.97, -3.02, 0.0), (3.97, 3.98, 0.0), (-3.03, 3.98, 0.0), "floor", "room", "floor", "floor")
    wall = _quad((-2.51, -3.02, 0.0), (-2.51, 3.98, 0.0), (-2.51, 3.98, 2.6), (-2.51, -3.02, 2.6), "wall", "wall", "wall_face_a", "wall_bottom")
    side = _quad((-3.03, -2.97, 0.0), (3.97, -2.97, 0.0), (3.97, -2.97, 2.6), (-3.03, -2.97, 2.6), "side", "wall", "wall_face_a", "wall_bottom")
    box = _box(box_center, BOX_SIZE, "box")
    return _geometry(floor, wall, side, box, *extra)


def _look_at(center, target, index, name, width=160, height=120, focal=110.0):
    center = np.asarray(center, float)
    forward = np.asarray(target, float) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.vstack([right, down, forward])
    return View(index, name, rotation, -rotation @ center, focal, focal, width / 2.0 + 0.13, height / 2.0 - 0.21, width, height)


def _ring(count, *, radius=3.1, spread_deg=70.0, target=(0.03, 0.02, 0.45), start=0, prefix="v", width=160, height=120):
    views = []
    for index in range(count):
        angle = math.radians(-spread_deg + 2 * spread_deg * (index + 0.37) / count)
        z = 1.25 + 0.45 * math.sin(index * 1.7)
        center = (target[0] + radius * math.cos(angle), target[1] + radius * math.sin(angle), z)
        views.append(_look_at(center, target, start + index, f"{prefix}{start + index:03d}", width, height))
    return views


def _truth_raster(true_geometry, view, *, labels=True, label_patch=None, noise_edges=0, seed=3):
    """Depth / labels / edges of a perfect photo of ``true_geometry``."""
    import cv2

    model = realism._Model(true_geometry, "indoor", {})
    cam = realism._Cam.of(view)
    height, width = int(view.height), int(view.width)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    cbuf = np.full((height, width), -1, dtype=np.int32)
    realism._render(model, cam, (height, width), 1.0, 1.0, 0.45, zbuf, cbuf, (0, 0, width, height))
    depth = np.where(np.isfinite(zbuf), zbuf, 0.0).astype(np.float32)
    face = realism._decode(model, cbuf)
    lab = np.zeros((height, width), dtype=np.int16)
    for position, group in enumerate(model.face_group.tolist()):
        lab[face == position] = LABEL_OF_GROUP.get(group, 0)
    if label_patch is not None:
        x0, y0, x1, y1 = label_patch
        lab[y0:y1, x0:x1] = 1  # loose items (foreground)
    if not labels:
        lab[:] = -1
    mask = np.zeros((height, width), dtype=np.uint8)
    orientation = np.zeros((height, width), dtype=np.float32)
    for a, b in model.edges:
        pa, pb = a @ cam.R.T + cam.t, b @ cam.R.T + cam.t
        if pa[2] < 0.05 or pb[2] < 0.05:
            continue
        steps = 200
        for t in np.linspace(0.0, 1.0, steps):
            p = pa + t * (pb - pa)
            u, v = cam.fx * p[0] / p[2] + cam.cx, cam.fy * p[1] / p[2] + cam.cy
            iu, iv = int(u), int(v)
            if not (0 <= iu < width and 0 <= iv < height):
                continue
            if p[2] > zbuf[iv, iu] + 0.02:
                continue
            ua = cam.fx * pa[0] / pa[2] + cam.cx
            va = cam.fy * pa[1] / pa[2] + cam.cy
            ub = cam.fx * pb[0] / pb[2] + cam.cx
            vb = cam.fy * pb[1] / pb[2] + cam.cy
            angle = math.atan2(ub - ua, -(vb - va)) % math.pi  # normal direction of the line
            mask[iv, iu] = 1
            orientation[iv, iu] = angle
    if noise_edges:
        rng = np.random.default_rng(seed)
        for _ in range(noise_edges):  # curtain folds: many parallel short vertical strokes
            x = int(rng.integers(5, width - 5))
            y0 = int(rng.integers(5, height - 30))
            cv2.line(mask, (x, y0), (x, y0 + 25), 1, 1)
            orientation[y0:y0 + 26, x] = 0.0
    return realism.ViewRaster(edge_mask=mask.astype(bool), orientation=orientation, depth=depth, labels=lab,
                              has_labels=bool(labels))


def _state(model_geometry, true_geometry, views, **raster_kwargs):
    rasters = {}
    for view in views:
        kwargs = dict(raster_kwargs.get("default", {}))
        kwargs.update(raster_kwargs.get(view.name, {}))
        rasters[view.name] = _truth_raster(true_geometry, view, **kwargs)
    return realism.RealismState(model_geometry, views, kind="indoor", rasters=rasters)


# ---------------------------------------------------------------------------------------------------------- tests
def test_shifted_box_depth_and_edge_offsets_have_sign_magnitude_and_consensus():
    truth = _room()
    shifted = (BOX_TRUE[0] + 0.2, BOX_TRUE[1], BOX_TRUE[2])
    model = _room(shifted)
    views = _ring(8)
    result = _state(model, truth, views).full()
    box = result.elements["box"]
    depth = box.depth_offset
    assert depth is not None and depth.consensus and depth.agree_views >= 3
    assert depth.vector_m[0] == pytest.approx(0.2, abs=0.05)
    assert abs(depth.vector_m[1]) < 0.05 and abs(depth.vector_m[2]) < 0.05
    edge = box.edge_offset
    assert edge is not None and edge.consensus and edge.agree_views >= 3
    assert edge.vector_m[0] == pytest.approx(0.2, abs=0.05)
    # the correct elements stay on the photo
    assert result.elements["floor"].depth_score > 0.9
    wall = result.elements["wall"]
    assert wall.depth_offset is None or not wall.depth_offset.consensus
    assert box.depth_score < result.elements["floor"].depth_score
    # hotspots name the box with a signed offset
    hot = [item for item in result.hotspots if item["element_id"] == "box"]
    assert hot and any(item["measure"] in ("depth", "edges", "seen_empty") for item in hot)
    assert all(item["bbox"] is None or len(item["bbox"]) == 4 for item in hot)


def test_correct_box_has_no_offset_and_curtain_noise_in_one_view_gives_no_consensus():
    truth = _room()
    views = _ring(8)
    noisy = {views[2].name: {"noise_edges": 160}}
    result = _state(truth, truth, views, **noisy).full()
    box = result.elements["box"]
    assert box.depth_offset is not None and not box.depth_offset.consensus
    assert box.depth_offset.magnitude_m < 0.02
    assert box.edge_offset is not None and not box.edge_offset.consensus
    assert box.depth_score > 0.95
    assert box.edge_score > 0.6


def test_silhouette_uses_only_labelled_views_and_masks_foreground():
    truth = _room()
    views = _ring(6)
    kwargs = {views[0].name: {"labels": False}, views[1].name: {"labels": False},
              views[3].name: {"label_patch": (40, 30, 120, 90)}}
    state = _state(truth, truth, views, **kwargs)
    result = state.full()
    assert result.labelled_views == 4
    slot = state._slots["box"]
    for view in state.views[:2]:
        assert view.stats[slot].sl == 0 and not view.group_counts
    # the loose-items patch is masked out: the box stays fully "furniture"
    assert result.elements["box"].silhouette == pytest.approx(1.0, abs=0.03)  # half-resolution label sampling at the outline
    assert result.silhouette_iou["furniture"] == pytest.approx(1.0, abs=0.04)
    # without foreground masking the patch would count as a mismatch
    patched = state.view_by_name[views[3].name]
    assert patched.stats[slot].sl < patched.stats[slot].px


def test_seen_empty_flags_a_box_in_free_space():
    truth = _room()
    ghost = _box((1.13, -1.07, 0.4), (0.51, 0.47, 0.8), "ghost")
    model = _room(extra=(ghost,))
    views = _ring(8)
    result = _state(model, truth, views).full()
    assert "ghost" in result.seen_empty
    assert "box" not in result.seen_empty
    assert result.elements["ghost"].front_share > 0.7
    assert any(item["element_id"] == "ghost" and item["measure"] == "seen_empty" for item in result.hotspots)


def test_incremental_rescore_touches_only_the_views_of_the_changed_element_fast():
    truth = _room()
    looking = _ring(100, spread_deg=80.0)
    # 100 views that look at the far wall corner, away from the box
    away = []
    for index in range(100):
        center = (2.5 + 0.004 * index, 3.0 - 0.01 * index, 1.4)
        away.append(_look_at(center, (2.9, 3.9, 1.2), 100 + index, f"a{index:03d}"))
    views = looking + away
    state = _state(truth, truth, views)
    state.full()
    visible_before = set(state.visibility().get("box", []))
    assert 0 < len(visible_before) < len(views)
    moved = _room((BOX_TRUE[0] + 0.1, BOX_TRUE[1] - 0.05, BOX_TRUE[2]))
    started = time.perf_counter()
    changed = state.update_geometry(moved)
    seconds = time.perf_counter() - started
    assert changed == {"box"}
    touched = set(state.last_touched)
    visible_after = set(state.visibility().get("box", []))
    assert touched <= (visible_before | visible_after) | {view.name for view in looking}
    assert not touched & {view.name for view in away if view.name not in visible_before | visible_after}
    assert len(touched) <= len(visible_before | visible_after) + 2
    assert seconds < 1.0, f"incremental rescore took {seconds:.2f} s"
    # the incremental result equals a full measurement of the moved model
    fresh = _state(moved, truth, views)
    full = fresh.full()
    assert state.result.elements["box"].depth_score == pytest.approx(full.elements["box"].depth_score, abs=0.02)
    assert state.result.elements["box"].edge_score == pytest.approx(full.elements["box"].edge_score, abs=0.02)
    assert state.result.silhouette_iou["furniture"] == pytest.approx(full.silhouette_iou["furniture"], abs=0.01)


def test_result_roundtrip_and_digest():
    truth = _room()
    views = _ring(4)
    result = _state(truth, truth, views).full()
    data = result.to_dict(scope="level_1")
    again = realism.result_from_dict(data)
    assert again.depth_score == pytest.approx(result.depth_score, abs=1e-3)
    assert set(again.elements) == set(result.elements)
    assert realism.geometry_digest(truth) == realism.geometry_digest(_room())
    assert realism.geometry_digest(truth) != realism.geometry_digest(_room((0.5, 0.0, 0.45)))
    assert 0.0 <= result.score <= 100.0


def test_metres_per_unit_of_a_scaled_transform():
    assert realism.metres_per_unit(lambda p: np.asarray(p) * 2.0, 1.0) == pytest.approx(0.5)
    assert realism.metres_per_unit(lambda p: np.asarray(p) * 0.5, 0.01) == pytest.approx(0.02)


def test_contact_sheet_is_fail_closed_without_privacy_mask(tmp_path):
    truth = _room()
    views = _ring(3)
    state = _state(_room((0.3, 0.0, 0.45)), truth, views)
    state.full()
    import cv2

    photo_views = []
    for view in views:
        path = tmp_path / f"{view.name}.png"
        cv2.imwrite(str(path), np.full((view.height, view.width, 3), 128, np.uint8))
        photo_views.append(SimpleNamespace(camera=view, name=view.name, image_path=path, depth_path=None,
                                           width=view.width, height=view.height, rotation=view.rotation,
                                           translation=view.translation, fx=view.fx, fy=view.fy, cx=view.cx, cy=view.cy))
    for item, photo in zip(state.views, photo_views):
        item.cam.view = photo
    holder = realism.ProjectRealism(tmp_path, "indoor", "level_1",
                                    realism.ProjectModel(_room((0.3, 0.0, 0.45)), lambda p: p, None, 1.0), state)
    calls = []

    def no_mask(project, image_path, image):
        calls.append(image_path)
        return None

    info = realism.render_contact_sheets(tmp_path, holder, tmp_path / "sheets", privacy=no_mask)
    assert info["sheets"] == [] and info["tiles"] == 0 and calls and len(info["withheld"]) == len(calls)

    def blur(project, image_path, image):
        return np.zeros_like(image)

    info = realism.render_contact_sheets(tmp_path, holder, tmp_path / "sheets2", privacy=blur)
    assert info["sheets"] and info["tiles"] >= 1


# ------------------------------------------------------------------------------------------ scorecard + score guard
def _check(check_id, score, weight=None):
    from samcloud.assistant.quality.model import Check
    from samcloud.assistant.quality.specs import spec

    item = spec(check_id)
    return Check(id=check_id, title_de=item.title_de, title_en=item.title_en,
                 weight=item.weight if weight is None else weight, score=score, passed=score >= 0.999, details="",
                 element_ids=[])


def _card(scores):
    from samcloud.assistant.quality.model import Scorecard, weighted_score

    checks = [_check(key, value) for key, value in scores.items()]
    return Scorecard(kind="indoor", scope="level_1", score=weighted_score(checks), checks=checks, seconds=0.0)


def test_scorecard_json_has_realism_and_hygiene_headlines():
    import json

    from samcloud.assistant.quality.model import Scorecard
    from samcloud.assistant.quality.specs import INDOOR_SPECS, OUTDOOR_SPECS, group_of

    card = _card({"indoor.photo_depth": 0.6, "indoor.wall_face_fit": 0.9, "indoor.room_names": 1.0, "indoor.extent": 0.5})
    data = card.to_dict()
    json.dumps(data)
    realism_expected = 100 * (3.0 * 0.6 + 2.0 * 0.9) / 5.0
    hygiene_expected = 100 * (1.5 * 1.0 + 3.0 * 0.5) / 4.5
    assert data["realism"] == pytest.approx(realism_expected, abs=0.01)
    assert data["hygiene"] == pytest.approx(hygiene_expected, abs=0.01)
    assert data["version"] == "2"
    again = Scorecard.from_dict(data)
    assert again.realism == pytest.approx(realism_expected, abs=0.01) and again.hygiene == pytest.approx(hygiene_expected, abs=0.01)
    old = dict(data)
    old.pop("realism")
    old.pop("hygiene")
    assert Scorecard.from_dict(old).realism == pytest.approx(realism_expected, abs=0.01)  # old reports: recomputed
    groups = {item.group for item in INDOOR_SPECS + OUTDOOR_SPECS}
    assert groups == {"realism", "hygiene"}
    assert group_of("indoor.photo_depth") == "realism" and group_of("indoor.room_names") == "hygiene"
    assert group_of("outdoor.roof_fit_strict") == "realism" and group_of("outdoor.qa_cad") == "hygiene"


def test_score_guard_rejects_a_realism_regression_even_if_hygiene_improves(tmp_path):
    from samcloud.assistant import score_guard

    before = _card({"indoor.photo_depth": 0.8, "indoor.room_names": 0.5})
    after = _card({"indoor.photo_depth": 0.6, "indoor.room_names": 1.0})
    assert score_guard.guard_score(after) > score_guard.guard_score(before)  # the total alone would accept it
    assert not score_guard.gate_ok(before, after)
    assert [name for name, *_rest in score_guard.gate_failures(before, after)] == ["realism"]
    assert score_guard.gate_ok(after, after) and score_guard.gate_ok(before, _card({"indoor.photo_depth": 0.8,
                                                                                    "indoor.room_names": 0.6}))
    # the end rule of the guard takes the turn back
    state = {"card": after}
    logs = []
    guard = score_guard.ScoreGuard(project=tmp_path, scope="level_1", kind="indoor",
                                   domain=SimpleNamespace(load_base=lambda: None), score=lambda _model: state["card"],
                                   log=logs.append)
    guard.start(before)
    guard.current = after
    guard.turns.append(score_guard.TurnRecord(1, "turn 1", ["edit-1"], delta=3.3, changes=1, element_ids={"W1"},
                                              deltas={"realism": -20.0, "hygiene": 50.0}))

    def undo(edit_ids, cloud):
        guard.reverted_edits.extend(edit_ids)
        state["card"] = before

    guard._undo = undo
    guard.finalize()
    text = "\n".join(logs)
    assert "turn 1 taken back at the end (realism 60.0 below the start 80.0" in text
    assert guard.reverted_edits == ["edit-1"] and not guard.turns[0].active
    assert "realism 80.0 -> 80.0" in text  # the head groups are paired (start -> end over the shared checks)


def test_photo_checks_read_the_registered_realism_state(tmp_path):
    from samcloud.assistant.quality import realism_checks
    from samcloud.assistant.quality.indoor import IndoorContext

    truth = _room()
    ghost = _box((1.13, -1.07, 0.4), (0.51, 0.47, 0.8), "ghost")
    model = _room(extra=(ghost,))
    views = _ring(6)
    state = _state(model, truth, views)
    state.full()
    holder = realism.ProjectRealism(tmp_path, "indoor", "level_1",
                                    realism.ProjectModel(model, lambda p: p, None, 1.0), state)
    realism.register_state(holder)
    try:
        ctx = IndoorContext(plan=None, project=tmp_path, scope="level_1")
        depth = realism_checks.check_photo_depth(ctx)
        assert 0.0 < depth.score < 1.0 and "ghost" in depth.element_ids
        empty = realism_checks._seen_empty_check(ctx, "indoor.seen_empty", [], 0)
        assert empty.element_ids == ["ghost"] and empty.score < 1.0
        silhouette = realism_checks.check_photo_silhouette(ctx)
        assert silhouette.metrics["labelled_views"] == 6
        off = IndoorContext(plan=None, project=tmp_path, scope="level_1", photos=False)
        with pytest.raises(Exception) as skipped:
            realism_checks.check_photo_depth(off)
        assert type(skipped.value).__name__ == "Skip"
    finally:
        realism.clear_states()


def test_bench_registers_the_realism_metrics():
    from samcloud.bench import metrics_realism
    from samcloud.bench.measure import BASE_SPECS
    from samcloud.bench.registry import registered_specs

    names = {spec.name for spec in metrics_realism.SPECS}
    assert {"realism.photo", "realism.depth", "realism.edges", "realism.silhouette", "realism.seen_empty"} <= names
    assert BASE_SPECS["scorecard_realism"].guard and BASE_SPECS["scorecard_hygiene"].guard
    assert not BASE_SPECS["scorecard_total"].guard
    assert metrics_realism.realism_metrics(SimpleNamespace(project=None, kind="indoor")) == {}
    specs = registered_specs()
    if specs:  # another test may have cleared the registry
        assert "realism.photo" in specs or "test.photo_realism" in specs


# --------------------------------------------------------------------------------------------- point-cloud realism
def _cloud_ctx(plan, boxes):
    """IndoorContext with a fake classified cloud: ``boxes`` = (x0, x1, y0, y1, h0, h1, class, instance)."""
    from samcloud.assistant.quality.indoor import IndoorContext

    rng = np.random.default_rng(7)
    xyz, cls, inst = [], [], []
    for x0, x1, y0, y1, h0, h1, code, instance in boxes:
        count = 1500
        pts = np.column_stack([rng.uniform(x0, x1, count), rng.uniform(y0, y1, count), rng.uniform(h0, h1, count)])
        pts[:, 2] += float(plan.floor_z)
        xyz.append(pts)
        cls.append(np.full(count, code))
        inst.append(np.full(count, instance))
    cloud = SimpleNamespace(xyz=np.vstack(xyz), cls=np.concatenate(cls), instance=np.concatenate(inst),
                            units_per_metre=1.0, floor_z=float(plan.floor_z))
    ctx = IndoorContext(plan=plan, project=None, scope="level_1")
    ctx.__dict__["cloud"] = cloud
    return ctx


def test_furniture_fit_measures_footprint_top_and_depth_and_drives_the_kitchen_rule():
    from assistant_synthetic import make_plan

    from samcloud.assistant.quality import indoor_layout, realism_checks
    from samcloud.bim.plan_model import PlanFurniture

    plan = make_plan()
    z = float(plan.floor_z)
    # a kitchen base unit modelled 0.93 m deep x 0.86 m high; its points are 0.60 m deep and end at 0.91 m
    plan.furniture.append(PlanFurniture("F010", 9, "Unterschrank", "kitchen cabinet", "kitchen_base", "A-EINB",
                                        [[4.43, 4.02], [6.47, 4.02], [6.47, 4.95], [4.43, 4.95]], z_min=z, z_max=z + 0.86,
                                        z_source="instance_bbox"))
    ctx = _cloud_ctx(plan, [(1.0, 2.2, 1.0, 1.8, 0.01, 0.75, 17, 5),  # the table exactly as modelled
                            (4.43, 6.47, 4.35, 4.95, 0.01, 0.91, 18, 9)])
    measures = realism_checks.furniture_measures(ctx)
    table, unit = measures["F001"], measures["F010"]
    assert table["iou"] > 0.85 and abs(table["top_m"] - 0.75) < 0.03
    assert unit["depth_m"] == pytest.approx(0.60, abs=0.04) and unit["top_m"] == pytest.approx(0.91, abs=0.03)
    check = realism_checks.check_furniture_fit(ctx)
    assert check.element_ids == ["F010"] and "deeper than its points" in check.details
    kitchen = indoor_layout.check_kitchen_plausible(ctx)
    assert kitchen.metrics["by_points"] == 1
    import re

    assert re.search(r"0\.93 m deep, its points 0\.(5[5-9]|6[0-4]) m", kitchen.details)  # measured, not the type range


def test_score_guard_compares_only_checks_judged_on_both_sides():
    from samcloud.assistant import score_guard

    before = _card({"outdoor.fence_continuity": 1.0, "outdoor.object_point_fit": 0.8, "outdoor.no_duplicates": 1.0})
    after = _card({"outdoor.object_point_fit": 0.8, "outdoor.no_duplicates": 1.0})  # the last fence was deleted
    assert score_guard.guard_headlines(after)["realism"] < score_guard.guard_headlines(before)["realism"]  # mean shifts
    assert score_guard.paired_scores(before, after, "realism") == pytest.approx((80.0, 80.0))
    assert score_guard.gate_ok(before, after)
