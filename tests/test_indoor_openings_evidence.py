# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Opening steps of the indoor cleanup with SAM view evidence (G1R window off-plane, D1R mixed openings).

Synthetic 4 x 5 m room with noisy surface samples (jittered grids, 3 mm noise, view counts with noise, so no
threshold sits on an exact tie): a window in the y = 0 wall with a plant on the sill, outside scenery behind it, a
chair and a curtain-like window patch on the room side, an object without any evidence, a glazed patio door, a high
window unit and a plain door. Evidence columns follow ``classify.save_score_summary`` (seen_valid, win1..3).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from samcloud.engine.indoor_cleanup.chain import run_chain
from samcloud.engine.indoor_cleanup.common import Context, levels_from_planes
from samcloud.engine.indoor_cleanup.config import load_cleanup_config, parse_cleanup
from samcloud.engine.indoor_cleanup.evidence import EVIDENCE_KEYS, view_evidence
from samcloud.engine.indoor_cleanup.openings import run_mixed_openings, run_window_offplane
from samcloud.engine.profiles.schema import DEFAULT_PROFILES_PATH, class_entries

NAMES = ["unknown"] + [entry.split(",", 1)[0].strip().lower() for entry in class_entries("indoor")]
ID = {name: index for index, name in enumerate(NAMES)}
U, WALL, CEIL, FLOOR, DOOR, WIN = ID["unknown"], ID["wall"], ID["ceiling"], ID["floor"], ID["door"], ID["window"]
FURN, APPL = ID["furniture"], ID["appliances"]
SX, SY, H = 4.0, 5.0, 2.5
WALLS = [
    {"normal": [1.0, 0.0, 0.0], "offset": 0.0, "extent": [0.0, SY]},     # x = 0 (t = y)
    {"normal": [1.0, 0.0, 0.0], "offset": -SX, "extent": [0.0, SY]},     # x = 4
    {"normal": [0.0, 1.0, 0.0], "offset": 0.0, "extent": [-SX, 0.0]},    # y = 0 (t = -x)
    {"normal": [0.0, 1.0, 0.0], "offset": -SY, "extent": [-SX, 0.0]},    # y = 5
]
PLANES = {"floor": {"levels": [0.0]}, "ceiling": {"levels": [H]}, "wall": {"walls": WALLS}}
WINDOW_HOLE = (1.0, 2.2, 0.9, 2.1)         # y = 0 wall: x0, x1, z0, z1
PATIO_HOLE = (1.5, 3.0, 0.0, 2.2)          # x = 4 wall: y0, y1, z0, z1
HIGH_WINDOW_HOLE = (2.0, 3.0, 1.0, 2.0)    # x = 0 wall
PLAIN_DOOR_HOLE = (3.6, 4.5, 0.0, 2.1)     # x = 0 wall


def _sheet(a0, a1, b0, b1, rng, step=0.04):
    """Jittered grid on a rectangle (a, b)."""
    a = np.arange(a0 + step / 2, a1, step)
    b = np.arange(b0 + step / 2, b1, step)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    aa = aa.ravel() + rng.uniform(-0.3, 0.3, aa.size) * step
    bb = bb.ravel() + rng.uniform(-0.3, 0.3, bb.size) * step
    return np.clip(aa, a0, a1), np.clip(bb, b0, b1)


def _box(lo, hi, rng, step=0.03, faces="xXyYZ"):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    out = []
    for axis, keys in ((0, "xX"), (1, "yY"), (2, "zZ")):
        others = [k for k in range(3) if k != axis]
        for key, value in zip(keys, (lo[axis], hi[axis])):
            if key not in faces:
                continue
            a, b = _sheet(lo[others[0]], hi[others[0]], lo[others[1]], hi[others[1]], rng, step)
            p = np.zeros((len(a), 3))
            p[:, axis], p[:, others[0]], p[:, others[1]] = value, a, b
            out.append(p)
    return np.concatenate(out)


def _inside(a, b, hole):
    return (a > hole[0]) & (a < hole[1]) & (b > hole[2]) & (b < hole[3])


class Scene:
    def __init__(self, seed=0):
        self.seed = seed
        self.rng = np.random.default_rng(seed)  # geometry of the parts
        self.parts: list[dict] = []
        self.instances: list[dict] = []

    def add(self, name, xyz, label, evidence=None, instance=0, top2=U, top2_conf=0.1, own=1.0):
        """``evidence``: [(class, mean share), ...] by rank, None = no evidence (depth fill); ``own``: share of the
        rows that carry their own evidence (the others are depth-fill rows next to them)."""
        label = np.asarray(label) if np.ndim(label) else np.full(len(xyz), label)
        self.parts.append({"name": name, "xyz": np.asarray(xyz, float), "label": label.astype(np.uint8),
                           "evidence": evidence, "instance": instance, "top2": top2, "top2_conf": top2_conf, "own": own})

    def instance(self, iid, class_name, xyz):
        self.instances.append({"id": iid, "class_name": class_name, "class_id": ID[class_name], "label": class_name,
                               "point_count": len(xyz), "bbox_min": np.min(xyz, 0).tolist(),
                               "bbox_max": np.max(xyz, 0).tolist()})

    @staticmethod
    def _evidence(part, rng):
        n = len(part["xyz"])
        cols = {key: np.zeros(n, np.uint16 if key.endswith(("views", "valid")) else np.uint8) for key in EVIDENCE_KEYS}
        cols["seen_count"] = np.zeros(n, np.uint16)
        if part["evidence"] is None:
            return cols
        valid = rng.integers(8, 14, n)
        has = rng.random(n) < part["own"]
        cols["seen_valid"] = np.where(has, valid, 0).astype(np.uint16)
        cols["seen_count"] = np.where(has, valid + rng.integers(0, 3, n), 0).astype(np.uint16)
        left = valid.astype(float)
        for rank, (cls, share) in enumerate(part["evidence"], start=1):
            views = np.clip(np.rint(valid * share + rng.normal(0, 0.6, n)), 0, left).astype(np.int64)
            left = left - views
            cols[f"win{rank}_class"] = np.where(has & (views > 0), cls, 0).astype(np.uint8)
            cols[f"win{rank}_views"] = np.where(has, views, 0).astype(np.uint16)
        return cols

    def arrays(self, evidence=True):
        """Noisy cloud + scores; the same on every call (own generator)."""
        rng = np.random.default_rng(self.seed + 1000)
        xyz, labels, iid, top1, top2, conf2, part, cols = [], [], [], [], [], [], [], []
        for k, p in enumerate(self.parts):
            n = len(p["xyz"])
            xyz.append(p["xyz"] + rng.normal(0, 0.003, (n, 3)))
            labels.append(p["label"])
            iid.append(np.full(n, p["instance"], np.int64))
            top1.append(p["label"])
            top2.append(np.full(n, p["top2"], np.uint8))
            conf2.append(np.full(n, p["top2_conf"], np.float32))
            part.append(np.full(n, k))
            cols.append(self._evidence(p, rng))
        cat = np.concatenate
        n = sum(map(len, labels))
        scores = {"top1_class": cat(top1), "top1_conf": np.full(n, 0.8, np.float32), "top2_class": cat(top2),
                  "top2_conf": cat(conf2)}
        if evidence:
            for key in cols[0]:
                scores[key] = cat([c[key] for c in cols])
        return cat(xyz).astype(np.float32), cat(labels), cat(iid), scores, cat(part)

    def mask(self, part, name):
        return part == [p["name"] for p in self.parts].index(name)


def build_scene(seed=0) -> Scene:
    s = Scene(seed)
    rng = s.rng
    wall_ev, floor_ev = [(WALL, 0.85), (DOOR, 0.05)], [(FLOOR, 0.9)]
    x, y = _sheet(0, SX, 0, SY, rng, 0.05)
    s.add("floor", np.column_stack([x, y, np.zeros_like(x)]), FLOOR, floor_ev)
    s.add("ceiling", np.column_stack([x, y, np.full_like(x, H)]), CEIL, [(CEIL, 0.9)], own=0.1)
    a, z = _sheet(0, SY, 0, H, rng, 0.05)
    keep = ~_inside(a, z, HIGH_WINDOW_HOLE) & ~_inside(a, z, PLAIN_DOOR_HOLE)
    s.add("wall_x0", np.column_stack([np.zeros(keep.sum()), a[keep], z[keep]]), WALL, wall_ev, own=0.2)
    keep = ~_inside(a, z, PATIO_HOLE)
    s.add("wall_x4", np.column_stack([np.full(keep.sum(), SX), a[keep], z[keep]]), WALL, wall_ev, own=0.2)
    a, z = _sheet(0, SX, 0, H, rng, 0.05)
    keep = ~_inside(a, z, WINDOW_HOLE)
    s.add("wall_y0", np.column_stack([a[keep], np.zeros(keep.sum()), z[keep]]), WALL, wall_ev, own=0.2)
    s.add("wall_y5", np.column_stack([a, np.full_like(a, SY), z]), WALL, wall_ev, own=0.2)

    # --- window in the y = 0 wall (no instance), a plant on the sill inside the pane
    a, z = _sheet(*WINDOW_HOLE, rng, 0.03)
    plant = (a < 1.35) & (z < 1.2)
    pane = np.column_stack([a, np.full_like(a, 0.01), z])
    s.add("window_pane", pane[~plant], WIN, [(WIN, 0.85), (WALL, 0.08)])
    s.add("sill_plant", pane[plant], WIN, [(FURN, 0.8), (WIN, 0.1)])
    # --- outside scenery seen through the window: SAM says window in every view (no proof of glass)
    n = 1500
    hedge = np.column_stack([rng.uniform(1.0, 2.2, n), rng.uniform(-1.5, -0.9, n), rng.uniform(0.3, 2.0, n)])
    s.add("hedge_outside", hedge, WIN, [(WIN, 0.9)])
    # --- room side, off the glazing slab
    s.add("chair", _box([1.2, 0.6, 0.0], [1.7, 1.0, 0.85], rng), WIN, [(FURN, 0.8), (WIN, 0.12)], own=0.5,
          top2=FURN, top2_conf=0.1)
    a, z = _sheet(2.5, 2.9, 1.0, 1.5, rng, 0.03)
    s.add("room_side_glazing", np.column_stack([a, np.full_like(a, 0.37), z]), WIN, [(WIN, 0.8), (WALL, 0.1)])
    s.add("no_evidence_box", _box([3.0, 0.6, 0.5], [3.3, 0.9, 0.9], rng), WIN, None, top2=APPL, top2_conf=0.5)

    # --- glazed patio door in the x = 4 wall (door-shaped unit): frame + handle door, panes window
    y0, y1, z0, z1 = PATIO_HOLE
    a, z = _sheet(y0, y1, z0, z1, rng, 0.03)
    frame = (a < y0 + 0.08) | (a > y1 - 0.08) | (z > z1 - 0.08) | (z < 0.1) | (np.abs(a - 2.25) < 0.04)
    plane = np.column_stack([np.full_like(a, SX - 0.01), a, z])
    frame_labels = np.where(rng.random(frame.sum()) < 0.7, DOOR, WIN)
    s.add("patio_frame", plane[frame], frame_labels, [(DOOR, 0.75), (WIN, 0.15)], instance=7)
    s.add("patio_panes", plane[~frame], WIN, [(WIN, 0.8), (DOOR, 0.1)], instance=7, own=0.7)
    handle = _box([SX - 0.07, 2.30, 1.0], [SX - 0.02, 2.34, 1.15], rng, 0.01, faces="xXyY")
    s.add("patio_handle", handle, DOOR, [(DOOR, 0.85)], instance=7)
    s.instance(7, "door", np.concatenate([plane, handle]))
    # --- high window unit in the x = 0 wall (not door-shaped): 20 % door labels, glass evidence
    a, z = _sheet(*HIGH_WINDOW_HOLE, rng, 0.03)
    labels = np.where(rng.random(len(a)) < 0.2, DOOR, WIN)
    unit = np.column_stack([np.full_like(a, 0.01), a, z])
    s.add("high_window", unit, labels, [(WIN, 0.8), (DOOR, 0.05)], instance=8)
    s.instance(8, "window", unit)
    # --- plain door in the x = 0 wall: 15 % window labels, door evidence
    a, z = _sheet(*PLAIN_DOOR_HOLE, rng, 0.03)
    labels = np.where(rng.random(len(a)) < 0.15, WIN, DOOR)
    unit = np.column_stack([np.full_like(a, 0.01), a, z])
    s.add("plain_door", unit, labels, [(DOOR, 0.8), (WALL, 0.1)], instance=9)
    s.instance(9, "door", unit)
    return s


def _context(scene: Scene, evidence=True, zero_evidence=False):
    xyz, labels, iid, scores, part = scene.arrays(evidence)
    if zero_evidence:
        scores = {**scores, **{k: np.zeros_like(scores[k]) for k in EVIDENCE_KEYS}}
    ctx = Context(xyz, labels, NAMES, scores=scores, instance_id=iid, instances=copy.deepcopy(scene.instances),
                  levels=levels_from_planes(PLANES), rgb=None)
    return ctx, part


def _params(step, **over):
    return {**parse_cleanup(None).steps[step].params, **over}


def _apply(ctx, result):
    return ctx.labels.copy() if result.labels is None else np.asarray(result.labels)


def _share(labels, mask, value):
    assert mask.any()
    return float((labels[mask] == value).mean())


@pytest.fixture(scope="module")
def scene():
    return build_scene()


# --------------------------------------------------------------------------- evidence lookup


def test_evidence_lookup_borrows_within_reach_and_ignores_foreign_classes():
    xyz = np.array([[0, 0, 0], [0.03, 0, 0], [0.2, 0, 0], [1, 1, 1]], np.float32)
    scores = {"seen_valid": np.array([10, 0, 0, 7], np.uint16),
              "win1_class": np.array([WIN, 0, 0, 250], np.uint8), "win1_views": np.array([8, 0, 0, 6], np.uint16),
              "win2_class": np.array([WALL, 0, 0, FURN], np.uint8), "win2_views": np.array([1, 0, 0, 1], np.uint16),
              "win3_class": np.zeros(4, np.uint8), "win3_views": np.zeros(4, np.uint16)}
    ctx = Context(xyz, np.full(4, WIN), NAMES, scores=scores)
    evidence = view_evidence(ctx, 0.05)
    rows = evidence.rows(np.arange(4))
    assert rows.has.tolist() == [True, True, False, True]
    assert rows.valid.tolist() == [10, 10, 0, 7]
    assert np.allclose(rows.class_share(WIN), [0.8, 0.8, 0.0, 0.0])
    assert rows.top()[0].tolist() == [WIN, WIN, 0, 0]  # class id 250 is not a class of this set
    assert np.isclose(rows.class_share(FURN)[3], 1 / 7)
    assert view_evidence(ctx, 0.05) is evidence  # cached per reach
    assert view_evidence(ctx, 0.0).rows(np.array([1])).has.tolist() == [False]
    assert view_evidence(Context(xyz, np.full(4, WIN), NAMES, scores={}), 0.05) is None
    zero = {**scores, "seen_valid": np.zeros(4, np.uint16)}
    assert view_evidence(Context(xyz, np.full(4, WIN), NAMES, scores=zero), 0.05) is None


# --------------------------------------------------------------------------- G1R window off-plane


def test_window_offplane_with_evidence(scene):
    ctx, part = _context(scene)
    labels = _apply(ctx, run_window_offplane(ctx, _params("window_offplane")))
    m = lambda name: scene.mask(part, name)  # noqa: E731
    assert _share(labels, m("hedge_outside"), U) > 0.97        # far side: unknown despite window consensus
    assert _share(labels, m("chair"), FURN) > 0.9              # SAM winner, incl. depth-fill rows (neighbour evidence)
    assert _share(labels, m("room_side_glazing"), WIN) > 0.95  # room side with window consensus keeps window
    assert _share(labels, m("sill_plant"), FURN) > 0.9         # in-plane contradiction -> object
    assert _share(labels, m("window_pane"), WIN) > 0.99
    assert _share(labels, m("no_evidence_box"), APPL) > 0.95   # no evidence: geometry fallback (top2)
    for name in ("patio_panes", "high_window", "plain_door", "wall_y0", "floor"):
        assert (labels[m(name)] == ctx.labels[m(name)]).all(), name


@pytest.mark.parametrize("variant", ["no_columns", "zero_evidence", "switched_off"])
def test_window_offplane_without_evidence_is_geometry_only(scene, variant):
    ctx_ref, part = _context(scene)
    reference = _apply(ctx_ref, run_window_offplane(ctx_ref, _params("window_offplane", evidence=False)))
    ctx, _ = _context(scene, evidence=variant != "no_columns", zero_evidence=variant == "zero_evidence")
    assert np.array_equal(ctx.xyz, ctx_ref.xyz)  # same noisy cloud
    result = run_window_offplane(ctx, _params("window_offplane", evidence=variant != "switched_off"))
    assert result.stats["evidence"] is False
    labels = _apply(ctx, result)
    assert (labels == reference).all()
    m = lambda name: scene.mask(part, name)  # noqa: E731
    assert _share(labels, m("hedge_outside"), U) > 0.97
    assert _share(labels, m("chair"), U) > 0.9                 # no replacement neighbours, top2 too weak
    assert _share(labels, m("room_side_glazing"), U) > 0.9
    assert _share(labels, m("sill_plant"), WIN) > 0.99


# --------------------------------------------------------------------------- D1R mixed openings


def test_mixed_openings_with_evidence_keeps_glass_panes(scene):
    ctx, part = _context(scene)
    result = run_mixed_openings(ctx, _params("mixed_openings"))
    labels = _apply(ctx, result)
    m = lambda name: scene.mask(part, name)  # noqa: E731
    assert _share(labels, m("patio_frame"), DOOR) > 0.97       # frame window labels -> door
    assert _share(labels, m("patio_handle"), DOOR) == 1.0
    assert _share(labels, m("patio_panes"), WIN) > 0.95        # glass keeps window: door-shaped unit never window
    assert _share(labels, m("high_window"), WIN) > 0.97        # not door-shaped + glass proof -> window
    assert _share(labels, m("plain_door"), DOOR) > 0.97
    units = {u["instance"]: u for u in result.stats["units_changed"]}
    assert units[7]["to"] == "door" and units[7]["door_shaped"] and units[7]["kept_by_evidence"] > 0
    assert units[8]["to"] == "window" and not units[8]["door_shaped"] and units[8]["glass"] > 0.6


def test_mixed_openings_without_evidence_is_skipped(scene):
    for kind in ({"evidence": False}, {"zero_evidence": True}):  # old score caches: no columns / no evidence rows
        ctx, _ = _context(scene, **kind)
        result = run_mixed_openings(ctx, _params("mixed_openings"))
        assert result.labels is None
        assert result.skipped == "no SAM view evidence (scores older than the evidence columns)"
        assert (_apply(ctx, result) == ctx.labels).all()


def test_mixed_openings_with_evidence_unaffected_by_require_evidence(scene):
    ctx, _ = _context(scene)
    required = run_mixed_openings(ctx, _params("mixed_openings"))
    ctx_free, _ = _context(scene)
    optional = run_mixed_openings(ctx_free, _params("mixed_openings", require_evidence=False))
    assert required.skipped is None and required.stats["evidence"] is True
    assert (_apply(ctx, required) == _apply(ctx_free, optional)).all()
    assert required.stats["units_changed"] == optional.stats["units_changed"]


def test_mixed_openings_without_evidence_is_geometry_only(scene):
    ctx, part = _context(scene, evidence=False)
    result = run_mixed_openings(ctx, _params("mixed_openings", require_evidence=False))
    labels = _apply(ctx, result)
    m = lambda name: scene.mask(part, name)  # noqa: E731
    assert result.stats["evidence"] is False
    for name in ("patio_frame", "patio_panes", "patio_handle", "plain_door"):
        assert _share(labels, m(name), DOOR) == 1.0, name       # door-shaped: everything door
    assert (labels[m("high_window")] == ctx.labels[m("high_window")]).all()  # door -> window never without evidence
    ctx_zero, _ = _context(scene, zero_evidence=True)
    assert (_apply(ctx_zero, run_mixed_openings(ctx_zero, _params("mixed_openings", require_evidence=False)))
            == labels).all()


def test_mixed_openings_rows_without_evidence_follow_the_unit(scene):
    ctx, part = _context(scene)
    labels = _apply(ctx, run_mixed_openings(ctx, _params("mixed_openings", evidence_reach_m=0.0)))
    panes = scene.mask(part, "patio_panes")
    own = ctx.scores["seen_valid"] > 0
    assert (panes & ~own).sum() > 100
    assert _share(labels, panes & ~own, DOOR) == 1.0
    assert _share(labels, panes & own, WIN) > 0.95
    frame = scene.mask(part, "patio_frame")
    assert _share(labels, frame, DOOR) > 0.97


# --------------------------------------------------------------------------- chain + config


def test_shipped_config_switches_both_steps_on_with_evidence_keys():
    config = load_cleanup_config(DEFAULT_PROFILES_PATH)
    defaults = parse_cleanup(None)
    for step in ("window_offplane", "mixed_openings"):
        assert config.steps[step].enabled  # G1R / D1R on by default since 2026-11-28
        assert not defaults.steps[step].enabled  # code default (no file) stays off
        assert config.steps[step].params == defaults.steps[step].params
        assert config.steps[step].params["evidence"] is True
    assert config.steps["window_offplane"].params["evidence_contra_classes"] == [
        "furniture", "appliances", "construction material", "sanitary fixtures"]


@pytest.mark.parametrize("evidence", [True, False])
def test_chain_with_both_steps_runs_with_and_without_evidence(scene, evidence):
    ctx, part = _context(scene, evidence=evidence)
    config = parse_cleanup({"steps": {"window_offplane": {"enabled": True}, "mixed_openings": {"enabled": True}}})
    labels, keep, report = run_chain(ctx, config, ["window_offplane", "mixed_openings"])
    entries = {e["step"]: e for e in report["steps"] if e["enabled"]}
    assert set(entries) == {"window_offplane", "mixed_openings"}
    assert not any("error" in e for e in entries.values())
    assert entries["window_offplane"]["stats"]["evidence"] is evidence
    assert ("skipped" in entries["mixed_openings"]) is not evidence  # no evidence: D1R skipped (require_evidence)
    assert keep.all()
    panes = scene.mask(part, "patio_panes")
    assert _share(labels, panes, WIN) > 0.95  # evidence keeps the panes; without it D1R does not touch them
    assert _share(labels, scene.mask(part, "hedge_outside"), U) > 0.97


# --------------------------------------------------------------------------- F3: far-side window points at a level


def _scene_with_far_threshold() -> Scene:
    """The base scene plus far-side window points at floor height beyond the y = 0 facade (a patio threshold strip,
    sloped 33 deg: level by the 0.8 normal rule of the levels, not 'horizontal' by the 0.85 rule) and a vertical
    far-side panel next to it."""
    s = build_scene()
    rng = np.random.default_rng(11)
    a, t = _sheet(1.03, 2.17, 0.0, 0.13, rng, 0.012)
    s.add("far_threshold", np.column_stack([a, -0.43 - t, 0.012 + 0.646 * t]), WIN, None)
    a, z = _sheet(2.6, 3.4, 0.25, 1.15, rng, 0.03)
    s.add("far_panel", np.column_stack([a, np.full_like(a, -0.71), z]), WIN, None)
    return s


@pytest.mark.parametrize("evidence", [True, False])
def test_window_offplane_far_side_level_points_go_to_floor(evidence):
    s = _scene_with_far_threshold()
    ctx, part = _context(s, evidence=evidence)
    threshold, panel = s.mask(part, "far_threshold"), s.mask(part, "far_panel")
    assert (ctx.nz[threshold] >= 0.8).mean() > 0.9 and not ctx.horiz[threshold].any()
    result = run_window_offplane(ctx, _params("window_offplane", evidence=evidence))
    labels = _apply(ctx, result)
    assert _share(labels, threshold, FLOOR) > 0.9
    assert _share(labels, panel, U) > 0.97                       # vertical far-side points: unknown as before
    assert _share(labels, s.mask(part, "hedge_outside"), U) > 0.97
    assert result.stats["far_side_floor"] >= int(0.9 * threshold.sum())
    off = _apply(ctx, run_window_offplane(ctx, _params("window_offplane", evidence=evidence, far_level_to_host=False)))
    assert _share(off, threshold, U) > 0.9                         # switched off: the old far-side rule
    assert ((labels == off) | threshold).all()


# --------------------------------------------------------------------------- R1: glazing inside the building footprint


def _scene_with_glass_partition() -> Scene:
    """The base scene plus an annex east of the x = 4 wall (floor and ceiling x 4.05..5.55, no fitted wall plane) with an
    interior glass partition at x 5.03 and a glazed annex facade 0.2 m beyond the annex floor edge (x 5.75), both window points
    with window consensus: 1-1.75 m beyond the nearest wall plane, but inside / at the edge of the building footprint."""
    s = build_scene()
    rng = np.random.default_rng(13)
    x, y = _sheet(4.05, 5.55, 0, SY, rng, 0.05)
    s.add("annex_floor", np.column_stack([x, y, np.zeros_like(x)]), FLOOR, [(FLOOR, 0.9)])
    s.add("annex_ceiling", np.column_stack([x, y, np.full_like(x, H)]), CEIL, [(CEIL, 0.9)], own=0.1)
    a, z = _sheet(1.03, 3.97, 0.3, 2.2, rng, 0.03)
    s.add("glass_partition", np.column_stack([np.full_like(a, 5.03), a, z]), WIN, [(WIN, 0.85), (WALL, 0.05)])
    a, z = _sheet(0.53, 4.47, 0.4, 2.1, rng, 0.03)
    s.add("annex_facade", np.column_stack([np.full_like(a, 5.753), a, z]), WIN, [(WIN, 0.85), (WALL, 0.05)])
    return s


def test_window_offplane_keeps_glazing_at_and_inside_the_footprint():
    s = _scene_with_glass_partition()
    ctx, part = _context(s)
    glass, facade, hedge = s.mask(part, "glass_partition"), s.mask(part, "annex_facade"), s.mask(part, "hedge_outside")
    old = _apply(ctx, run_window_offplane(ctx, _params("window_offplane")))  # default off: old rule
    assert _share(old, glass, U) > 0.9 and _share(old, facade, U) > 0.9   # old: 'far side' of the x = 4 plane -> unknown
    envelope = run_window_offplane(ctx, _params("window_offplane", footprint_guard="envelope"))  # footprint-edge band only
    labels = _apply(ctx, envelope)
    assert _share(labels, facade, WIN) > 0.97        # outer glazing just outside the floor edge: kept
    assert _share(labels, glass, U) > 0.9            # interior partition: old rule (glazed doors would read as windows)
    assert _share(labels, hedge, U) > 0.97           # outside scenery beyond the facade: unknown as before
    everywhere = _apply(ctx, run_window_offplane(ctx, _params("window_offplane", footprint_guard="all")))
    assert _share(everywhere, glass, WIN) > 0.97 and _share(everywhere, facade, WIN) > 0.97
    assert _share(everywhere, hedge, U) > 0.97
    assert envelope.stats["far_side_inside_footprint"] >= int(0.9 * facade.sum())
