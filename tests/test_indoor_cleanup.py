# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor cleanup chain (samcloud/engine/indoor_cleanup) on a synthetic 6 x 6 m room.

One scene holds every case: real structure (column, beam, stairs, railing) and fakes, ceiling equipment, instance
sanity cases, level smear, a kitchen row, washbasins, a bathtub, stray sanitary specks, a raised floor patch, a
curtain and a mirror. Points are surface samples (3 cm grid, 2 mm noise) so the label-independent geometry
(normals, planarity, wall distance) behaves like a real cloud.
"""

from __future__ import annotations

import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from plyfile import PlyData, PlyElement

from samcloud.engine.indoor_cleanup import chain as chain_module
from samcloud.engine.indoor_cleanup.chain import STEP_ORDER, run_chain, run_stage
from samcloud.engine.indoor_cleanup.common import Context, levels_from_planes, voxel_components
from samcloud.engine.indoor_cleanup.config import DEFAULT_SECTION, load_cleanup_config, parse_cleanup
from samcloud.engine.indoor_cleanup.common import CleanupError
from samcloud.engine.profiles.schema import DEFAULT_PROFILES_PATH, class_entries

NAMES = ["unknown"] + [entry.split(",", 1)[0].strip().lower() for entry in class_entries("indoor")]
ID = {name: index for index, name in enumerate(NAMES)}
U, CM, WALL, CEIL, FLOOR, DOOR, WIN = 0, 1, 2, 3, 4, 5, 6
STAIRS, RAIL, COL, BEAM, STEEL, PIPE, CABLE, ELEC, HVAC, CEQ, FURN, APPL, SAN = range(7, 20)
SIZE, HEIGHT, STEP = 6.0, 2.5, 0.03


# --------------------------------------------------------------------------- scene


def _grid(a0, a1, b0, b1, step=STEP):
    a = np.arange(a0 + step / 2, a1, step)
    b = np.arange(b0 + step / 2, b1, step)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    return aa.ravel(), bb.ravel()


def _box_surface(lo, hi, step=STEP, faces="xyzXYZ"):
    """Points on the faces of an axis-aligned box (x/X = min/max x face ...)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    out = []
    for axis, low_key, high_key in ((0, "x", "X"), (1, "y", "Y"), (2, "z", "Z")):
        others = [k for k in range(3) if k != axis]
        a, b = _grid(lo[others[0]], hi[others[0]], lo[others[1]], hi[others[1]], step)
        for key, value in ((low_key, lo[axis]), (high_key, hi[axis])):
            if key in faces and len(a):
                p = np.zeros((len(a), 3))
                p[:, axis] = value
                p[:, others[0]], p[:, others[1]] = a, b
                out.append(p)
    return np.concatenate(out) if out else np.zeros((0, 3))


def _yaw(points, centre, degrees):
    t = np.radians(degrees)
    rot = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    return (points - centre) @ rot.T + centre


class Scene:
    def __init__(self):
        self.parts: dict[str, dict] = {}
        self.instances: list[dict] = []

    def add(self, name, points, label, instance=0, top2=U, top2_conf=0.3, top1=None):
        self.parts[name] = {"points": np.asarray(points, float), "label": label, "instance": instance,
                            "top2": top2, "top2_conf": top2_conf, "top1": label if top1 is None else top1}

    def instance(self, iid, class_name, label, points):
        points = np.asarray(points, float)
        self.instances.append({"id": iid, "class_id": ID[class_name], "class_name": class_name, "label": label,
                               "point_count": int(len(points)), "bbox_min": points.min(0).tolist(),
                               "bbox_max": points.max(0).tolist(), "centroid": points.mean(0).tolist()})

    def arrays(self, seed=0):
        rng = np.random.default_rng(seed)
        xyz, labels, iid, top1, top2, conf2, part = [], [], [], [], [], [], []
        for k, (name, p) in enumerate(self.parts.items()):
            n = len(p["points"])
            xyz.append(p["points"] + rng.normal(0, 0.002, (n, 3)))
            labels.append(np.full(n, p["label"], np.uint8))
            iid.append(np.full(n, p["instance"], np.int64))
            top1.append(np.full(n, p["top1"], np.uint8))
            top2.append(np.full(n, p["top2"], np.uint8))
            conf2.append(np.full(n, p["top2_conf"], np.float32))
            part.append(np.full(n, k, np.int32))
        cat = np.concatenate
        scores = {"top1_class": cat(top1), "top1_conf": np.full(sum(map(len, labels)), 0.8, np.float32),
                  "top2_class": cat(top2), "top2_conf": cat(conf2)}
        return cat(xyz).astype(np.float32), cat(labels), cat(iid), scores, cat(part)

    def mask(self, part_index, name):
        return part_index == list(self.parts).index(name)


def _walls():
    return [
        {"normal": [1.0, 0.0, 0.0], "offset": 0.0, "extent": [0.0, SIZE]},           # x = 0, t = y
        {"normal": [1.0, 0.0, 0.0], "offset": -SIZE, "extent": [0.0, SIZE]},         # x = 6
        {"normal": [0.0, 1.0, 0.0], "offset": 0.0, "extent": [-SIZE, 0.0]},          # y = 0, t = -x
        {"normal": [0.0, 1.0, 0.0], "offset": -SIZE, "extent": [-SIZE, 0.0]},        # y = 6
    ]


PLANES = {"floor": {"levels": [0.0]}, "ceiling": {"levels": [HEIGHT]}, "wall": {"walls": _walls()},
          "mirrors": [{"normal": [0.0, 1.0, 0.0], "centre": [3.5, 0.0, 1.5], "area": 0.25}]}


def _room(scene: Scene, holes=()):
    x, y = _grid(0, SIZE, 0, SIZE)
    scene.add("floor", np.column_stack([x, y, np.zeros_like(x)]), FLOOR)
    scene.add("ceiling", np.column_stack([x, y, np.full_like(x, HEIGHT)]), CEIL)
    a, z = _grid(0, SIZE, 0, HEIGHT)
    scene.add("wall_x0", np.column_stack([np.zeros_like(a), a, z]), WALL)
    scene.add("wall_x6", np.column_stack([np.full_like(a, SIZE), a, z]), WALL)
    scene.add("wall_y0", np.column_stack([a, np.zeros_like(a), z]), WALL)
    scene.add("wall_y6", np.column_stack([a, np.full_like(a, SIZE), z]), WALL)


def _move(scene: Scene, source: str, name: str, select, label, **kw):
    """Split the points of part ``source`` selected by ``select(points)`` into a new part ``name``."""
    p = scene.parts[source]
    sel = select(p["points"])
    scene.add(name, p["points"][sel], label, **kw)
    p["points"] = p["points"][~sel]


@lru_cache(maxsize=None)
def full_scene():
    s = Scene()
    _room(s)
    # --- structure (STR-A): real ones kept, fakes relabelled
    s.add("column", _box_surface([4.35, 2.85, 0.0], [4.65, 3.15, HEIGHT], faces="xyXY"), COL)
    beam = _box_surface([2.0, 4.2, 2.3], [4.0, 4.4, HEIGHT], faces="xyXYz")
    s.add("beam", _yaw(beam, np.array([3.0, 4.3, 0.0]), 30), BEAM)
    steps = [_box_surface([4.6 + 0.3 * k, 0.6, 0.0], [5.5, 1.6, 0.2 * (k + 1)], faces="xXyYZ") for k in range(3)]
    s.add("stairs", np.concatenate(steps), STAIRS)
    a, z = _grid(-0.6, 0.6, 0.0, 0.9)
    rail = np.column_stack([5.0 + a, np.full_like(a, 4.6), z])
    s.add("railing", _yaw(rail, np.array([5.0, 4.6, 0.0]), 20), RAIL)
    s.add("fake_column", _box_surface([0.78, 3.48, 0.0], [0.84, 3.54, 0.9], faces="xyXY", step=0.01), COL, top2=FURN)
    # --- ceiling equipment (SRV-A): pendant kept, floor-lamp pole relabelled (its top2 'window' is not allowed)
    cable = np.column_stack([np.full(40, 3.0), np.full(40, 3.5), np.linspace(1.85, HEIGHT - 0.05, 40)])
    shade = _box_surface([2.85, 3.35, 1.65], [3.15, 3.65, 1.85], step=0.02)
    s.add("pendant", np.concatenate([cable, shade]), CEQ)
    s.add("floor_lamp", _box_surface([0.98, 4.38, 0.3], [1.04, 4.44, HEIGHT - 0.6], step=0.01), CEQ, top2=WIN)
    # --- I1: fake furniture box on a plain wall (dropped), wardrobe with contents (kept), sanitary on wall (kept)
    fake_pts = _box_surface([SIZE - 0.01, 2.0, 1.0], [SIZE - 0.005, 2.3, 1.3], step=0.04, faces="x")
    s.add("fake_box", fake_pts, FURN, instance=10)
    s.instance(10, "furniture", "refrigerator", np.vstack([fake_pts, [[SIZE - 0.2, 1.9, 0.9], [SIZE + 0.2, 2.4, 1.4]]]))
    shell = _box_surface([5.2, 1.4, 0.0], [5.8, 2.4, 2.0], faces="xXyYZ")
    contents = _box_surface([5.3, 1.6, 0.5], [5.7, 2.2, 1.5], step=0.02)
    s.add("wardrobe", shell, FURN, instance=11)
    s.add("wardrobe_contents", contents, CM, instance=0)
    s.instance(11, "furniture", "wardrobe", shell)
    _move(s, "wall_x0", "shower_fittings", lambda p: (p[:, 1] > 4.0) & (p[:, 1] < 4.4) & (p[:, 2] > 1.2) & (p[:, 2] < 1.8),
          SAN, instance=12)
    s.instance(12, "sanitary fixtures", "shower head", s.parts["shower_fittings"]["points"] + [0.15, 0, 0])
    # --- SRV-C: hvac instance with a far small part (shrinks to the large part, labels unchanged)
    big = _box_surface([2.0, 0.4, 2.0], [2.4, 0.8, 2.4], step=0.02)
    small = _box_surface([0.4, 0.4, 2.0], [0.5, 0.5, 2.1], step=0.02)
    s.add("hvac_big", big, HVAC, instance=13)
    s.add("hvac_small", small, HVAC, instance=13)
    s.instance(13, "hvac", "air duct", np.vstack([big, small]))
    # --- L1: ceiling smear, protected by ceiling equipment, floor smear, chair footprints, shower tray, outside
    _move(s, "ceiling", "ceiling_as_wall", lambda p: (p[:, 0] > 3.8) & (p[:, 0] < 4.4) & (p[:, 1] > 1.0) & (p[:, 1] < 1.6), WALL)
    s.add("ceiling_light", _box_surface([4.95, 1.25, HEIGHT - 0.06], [5.15, 1.45, HEIGHT - 0.02], step=0.015), CEQ)
    _move(s, "ceiling", "ceiling_near_light", lambda p: (p[:, 0] > 4.9) & (p[:, 0] < 5.2) & (p[:, 1] > 1.2) & (p[:, 1] < 1.5), WALL)
    _move(s, "floor", "door_on_floor", lambda p: (p[:, 0] > 3.0) & (p[:, 0] < 3.4) & (p[:, 1] > 0.3) & (p[:, 1] < 0.6), DOOR)
    _move(s, "floor", "furniture_smear", lambda p: (p[:, 0] > 4.0) & (p[:, 0] < 4.5) & (p[:, 1] > 2.0) & (p[:, 1] < 2.5), FURN)
    legs = [_box_surface([x, y, 0.03], [x + 0.04, y + 0.04, 0.45], step=0.01, faces="xyXY")
            for x in (4.8, 5.16) for y in (5.0, 5.36)]
    s.add("chair_legs", np.concatenate(legs + [_box_surface([4.8, 5.0, 0.45], [5.2, 5.4, 0.47], faces="zZ")]), FURN, instance=14)
    _move(s, "floor", "chair_feet", lambda p: (((p[:, 0] > 4.79) & (p[:, 0] < 4.85)) | ((p[:, 0] > 5.15) & (p[:, 0] < 5.21)))
          & (((p[:, 1] > 4.99) & (p[:, 1] < 5.05)) | ((p[:, 1] > 5.35) & (p[:, 1] < 5.41))), FURN, instance=14)
    s.instance(14, "furniture", "chair", np.vstack([s.parts["chair_legs"]["points"], s.parts["chair_feet"]["points"]]))
    _move(s, "floor", "shower_tray", lambda p: (p[:, 0] > 0.3) & (p[:, 0] < 1.1) & (p[:, 1] > 2.3) & (p[:, 1] < 3.1), SAN, instance=15)
    s.parts["shower_tray"]["points"][:, 2] = 0.02
    s.instance(15, "sanitary fixtures", "shower tray", s.parts["shower_tray"]["points"])
    x, y = _grid(SIZE + 0.4, SIZE + 0.9, 2.5, 3.0)
    s.add("outside_window", np.column_stack([x, y, np.zeros_like(x)]), WIN)
    # --- kitchen row along y = 6: counter (anchor), wrong fronts, free-standing chair, separate sideboard
    counter = _box_surface([0.5, 5.4, 0.06], [2.5, SIZE - 0.02, 0.9], faces="yZ")
    front = counter[(counter[:, 1] < 5.41) & (counter[:, 0] > 1.6)]
    counter = counter[~((counter[:, 1] < 5.41) & (counter[:, 0] > 1.6))]
    s.add("counter", counter, APPL, instance=20)
    s.add("counter_front_furniture", front, FURN, instance=0)
    s.instance(20, "appliances", "kitchen counter", np.vstack([counter, front]))
    kchair = _box_surface([1.0, 5.05, 0.05], [1.4, 5.35, 0.5], step=0.02)
    s.add("kitchen_chair", kchair, FURN, instance=21)
    s.instance(21, "furniture", "chair", kchair)
    sideboard = _box_surface([2.8, 5.6, 0.0], [3.5, SIZE - 0.02, 0.8], faces="xXyZ")
    s.add("sideboard", sideboard, FURN, instance=22)
    s.instance(22, "furniture", "sideboard", sideboard)
    # --- washbasins: wall-hung vanity on x = 0 (basket below, curtain behind), pedestal basin on y = 0
    rim = _box_surface([0.05, 1.0, 0.85], [0.5, 1.6, 0.86], faces="Z", step=0.015)
    body = _box_surface([0.03, 1.0, 0.45], [0.48, 1.6, 0.65], faces="Xy Y".replace(" ", ""), step=0.015)
    s.add("vanity_rim", rim, SAN, instance=30)
    s.add("vanity_body", body, SAN, instance=30)
    s.instance(30, "sanitary fixtures", "washbasin", np.vstack([rim, body, [[0.0, 1.0, 0.4]]]))
    s.add("basket", _box_surface([0.1, 1.1, 0.05], [0.4, 1.4, 0.35], step=0.02), CM)
    _move(s, "wall_x0", "curtain", lambda p: (p[:, 1] > 1.05) & (p[:, 1] < 1.55) & (p[:, 2] > 0.97) & (p[:, 2] < 1.18), U)
    prim = _box_surface([2.0, 0.05, 0.85], [2.5, 0.5, 0.86], faces="Z", step=0.015)
    pedestal = _box_surface([2.18, 0.12, 0.05], [2.32, 0.26, 0.62], faces="xyXY", step=0.01)
    s.add("pedestal_rim", prim, SAN, instance=31)
    s.add("pedestal", pedestal, WALL, instance=0)
    s.instance(31, "sanitary fixtures", "washbasin", np.vstack([prim, [[2.0, 0.0, 0.4]], [[2.5, 0.5, 0.4]]]))
    # --- bathtub (N1): rim strip labelled wall inside the hull -> sanitary; bottle on the rim shelf stays CM
    tub = _box_surface([1.5, 2.0, 0.0], [3.2, 2.8, 0.55], faces="xXyYZ")
    tub = tub[~((tub[:, 2] > 0.54) & (tub[:, 0] > 1.7) & (tub[:, 0] < 3.0) & (tub[:, 1] > 2.2) & (tub[:, 1] < 2.6))]
    inner = _box_surface([1.7, 2.2, 0.2], [3.0, 2.6, 0.55], faces="xXyY")  # inside walls of the tub
    strip_sel = (inner[:, 2] > 0.3) & (inner[:, 2] < 0.45) & (inner[:, 1] < 2.21) & (inner[:, 0] > 2.0) & (inner[:, 0] < 2.6)
    strip, tub = inner[strip_sel], np.vstack([tub, inner[~strip_sel]])
    s.add("tub", tub, SAN, instance=32)
    s.add("tub_strip", strip, WALL, instance=0)
    s.instance(32, "sanitary fixtures", "bathtub", np.vstack([tub, strip]))
    s.add("bottle", _box_surface([1.62, 2.4, 0.56], [1.68, 2.46, 0.78], step=0.01), CM)
    # --- stray sanitary (S1): speck on a wall -> wall; isolated floating speck -> deleted
    _move(s, "wall_x6", "stray_on_wall", lambda p: (p[:, 1] > 4.5) & (p[:, 1] < 4.62) & (p[:, 2] > 1.5) & (p[:, 2] < 1.62), SAN)
    s.add("stray_floating", np.array([[3.0, 1.0, 1.2], [3.01, 1.0, 1.2], [3.0, 1.01, 1.2], [3.01, 1.01, 1.21],
                                      [3.0, 1.0, 1.22]]), SAN, top2_conf=0.0)
    # --- R1: floor-labelled patch on a table top -> furniture
    table = _box_surface([1.6, 3.6, 0.73], [2.4, 4.2, 0.75], faces="zZ")
    patch = table[(table[:, 2] > 0.74) & (table[:, 0] > 1.9) & (table[:, 0] < 2.1) & (table[:, 1] > 3.8) & (table[:, 1] < 4.0)]
    table = table[~((table[:, 2] > 0.74) & (table[:, 0] > 1.9) & (table[:, 0] < 2.1) & (table[:, 1] > 3.8) & (table[:, 1] < 4.0))]
    s.add("table", table, FURN)
    s.add("table_floor_patch", patch, FLOOR)
    # --- mirror (plane y = 0 around x = 3.5, z = 1.5): sanitary specks on it stay untouched
    _move(s, "wall_y0", "mirror_specks", lambda p: (p[:, 0] > 3.4) & (p[:, 0] < 3.6) & (p[:, 2] > 1.4) & (p[:, 2] < 1.6), SAN)
    return s


def _context(scene: Scene, labels=None, seed=0):
    xyz, base_labels, iid, scores, part = scene.arrays(seed)
    ctx = Context(xyz, base_labels if labels is None else labels, NAMES, scores=scores, instance_id=iid,
                  instances=copy.deepcopy(scene.instances), levels=levels_from_planes(PLANES), rgb=None)
    return ctx, part


@lru_cache(maxsize=None)
def chain_result():
    scene = full_scene()
    ctx, part = _context(scene)
    before = ctx.labels.copy()
    labels, keep, report = run_chain(ctx, parse_cleanup(None))
    return scene, part, before, labels.copy(), keep.copy(), report, ctx


def _share(part, scene, name, labels, value):
    m = scene.mask(part, name)
    assert m.any(), name
    return float((labels[m] == value).mean())


# --------------------------------------------------------------------------- config


def test_shipped_config_is_on_and_lists_the_decided_steps():
    config = load_cleanup_config(DEFAULT_PROFILES_PATH)
    assert config.enabled and config.mode == "apply"  # on by default since 2026-11-28
    assert config.enabled_steps() == ["instance_sanity", "instance_compactness", "instance_repair", "structure_gates", "service_gates",
                                      "levels", "ceiling_attached", "kitchen", "washbasin", "sanitary_fill", "sanitary_stray",
                                      "floor_veto", "window_offplane", "mixed_openings"]
    assert not config.steps["ceiling_wall_plane"].enabled
    assert config.steps["instance_compactness"].params["relabel_unlinked_on_host"] is True  # F2
    assert config.steps["window_offplane"].params["footprint_guard"] is False  # R1 stays off
    shipped = yaml.safe_load(DEFAULT_PROFILES_PATH.read_text(encoding="utf-8"))["indoor_cleanup"]
    assert parse_cleanup(shipped).steps["kitchen"].params == parse_cleanup(None).steps["kitchen"].params
    assert STEP_ORDER.index("levels") < STEP_ORDER.index("kitchen") < STEP_ORDER.index("washbasin")


@pytest.mark.parametrize("raw, message", [
    ({"steps": {"no_such_step": {}}}, "unknown step"),
    ({"steps": {"kitchen": {"params": {"padding": 1}}}}, "unknown key"),
    ({"steps": {"levels": {"params": {"floor_classes": ["no such class"]}}}}, "Unknown class name"),
    ({"mode": "dry"}, "mode"),
    ({"guards": {"recipients": {"steps": ["nope"]}}}, "unknown step"),
    ({"steps": {"structure_gates": {"profiles": {"column": {"checks": [{"name": "nope"}]}}}}}, "unknown check"),
])
def test_config_rejects_invalid_entries(raw, message):
    with pytest.raises(CleanupError, match=message):
        parse_cleanup(raw)


def test_config_overlay_switches_the_section_on(tmp_path, monkeypatch):
    from samcloud.core.configuration import CONFIG_OVERLAY_ENV, effective_config_file

    overlay = tmp_path / "overlay.yml"
    overlay.write_text(yaml.safe_dump({"class_profiles": {"indoor_cleanup": {
        "enabled": False, "steps": {"kitchen": {"enabled": False, "params": {"pad_m": 0.2}}}}}}), encoding="utf-8")
    monkeypatch.setenv(CONFIG_OVERLAY_ENV, str(overlay))
    config = load_cleanup_config()
    assert not config.enabled and not config.steps["kitchen"].enabled and config.steps["kitchen"].params["pad_m"] == 0.2
    assert config.steps["levels"].enabled  # untouched steps keep their defaults
    merged = effective_config_file("class_profiles.yml", tmp_path / "reports")  # what the pipeline hands the stage
    assert not load_cleanup_config(merged).enabled
    monkeypatch.delenv(CONFIG_OVERLAY_ENV)
    assert load_cleanup_config().enabled  # shipped default: on


# --------------------------------------------------------------------------- structure and services


def test_real_structure_is_kept_and_fakes_are_relabelled():
    scene = full_scene()
    ctx, part = _context(scene)
    gated, _, _ = run_chain(ctx, parse_cleanup(None), steps=["structure_gates", "service_gates"])
    for name, cls in (("column", COL), ("beam", BEAM), ("stairs", STAIRS), ("railing", RAIL)):
        assert _share(part, scene, name, gated, cls) == 1.0, name
    scene, part, before, labels, keep, report, _ = chain_result()
    for name, cls in (("stairs", STAIRS), ("railing", RAIL)):
        assert _share(part, scene, name, labels, cls) == 1.0, name
    for name, cls in (("column", COL), ("beam", BEAM)):  # L1 takes only the top that meets the ceiling level
        member = scene.mask(part, name)
        assert (labels[member] == cls).mean() > 0.95 and np.isin(labels[member], [cls, CEIL]).all(), name
    fake = scene.mask(part, "fake_column")
    assert not np.isin(labels[fake], [COL, STAIRS, RAIL, BEAM, STEEL]).any()
    assert (labels[fake] == FURN).all()  # top2 furniture is an allowed recipient


def test_ceiling_equipment_mounting_gate_and_recipient_whitelist():
    scene, part, before, labels, keep, report, _ = chain_result()
    assert _share(part, scene, "pendant", labels, CEQ) == 1.0
    assert _share(part, scene, "ceiling_light", labels, CEQ) == 1.0
    lamp = scene.mask(part, "floor_lamp")
    assert not np.isin(labels[lamp], [CEQ, WIN, DOOR]).any()  # top2 'window' is not an allowed fallback


def test_pendant_without_scanned_cable_keeps_its_class():
    """Office pendants hang ~0.55 m below the ceiling and their cables are rarely scanned: still lamps (the IFC
    exports them as light fixtures); a floor lamp of the same top height stands on the floor and is relabelled."""
    s = Scene()
    _room(s)
    s.add("pendant_shade", _box_surface([2.0, 2.0, 1.75], [2.6, 2.3, 1.95], step=0.015), CEQ)
    s.add("floor_lamp", _box_surface([4.0, 4.0, 0.3], [4.06, 4.06, 1.95], step=0.01), CEQ, top2=FURN)
    xyz, labels, iid, scores, part = s.arrays(0)
    ctx = Context(xyz, labels, NAMES, scores=scores, instance_id=iid, instances=[], levels=levels_from_planes(PLANES),
                  rgb=None)
    out, _, _ = run_chain(ctx, parse_cleanup(None), steps=["service_gates"])
    assert _share(part, s, "pendant_shade", out, CEQ) == 1.0
    assert _share(part, s, "floor_lamp", out, CEQ) == 0.0


# --------------------------------------------------------------------------- instances


def test_instance_sanity_drops_wall_boxes_only():
    scene, part, before, labels, keep, report, ctx = chain_result()
    ids = {inst["id"] for inst in ctx.instances}
    assert 10 not in ids and {11, 12, 13, 14, 15, 20, 21, 22, 30, 31, 32} <= ids
    assert (labels[scene.mask(part, "fake_box")] == WALL).all()
    assert (ctx.instance_id[scene.mask(part, "fake_box")] == 0).all()
    wardrobe = scene.mask(part, "wardrobe")  # kept (only floor-level edge points may go to floor via L1)
    assert (labels[wardrobe] == FURN).mean() > 0.99 and np.isin(labels[wardrobe], [FURN, FLOOR]).all()
    assert _share(part, scene, "wardrobe_contents", labels, CM) == 1.0
    assert _share(part, scene, "shower_fittings", labels, SAN) == 1.0


def test_instance_compactness_shrinks_without_relabelling():
    scene, part, before, labels, keep, report, ctx = chain_result()
    hvac = next(inst for inst in ctx.instances if inst["id"] == 13)
    big = scene.mask(part, "hvac_big")
    assert np.allclose(hvac["bbox_min"], ctx.xyz[big].min(0), atol=1e-4)
    assert hvac["point_count"] == int(big.sum())
    assert (ctx.instance_id[scene.mask(part, "hvac_small")] == 0).all()
    assert (labels[big | scene.mask(part, "hvac_small")] == HVAC).all()


# --------------------------------------------------------------------------- levels


def test_levels_ceiling_floor_footprints_tray_and_seethrough():
    scene, part, before, labels, keep, report, ctx = chain_result()
    assert _share(part, scene, "ceiling_as_wall", labels, CEIL) > 0.95
    near = scene.mask(part, "ceiling_near_light")
    from scipy.spatial import cKDTree

    light = ctx.xyz[scene.mask(part, "ceiling_light")]
    close = near & (cKDTree(light).query(ctx.xyz)[0] <= 0.03)
    assert close.any() and (labels[close] == WALL).all()  # protected by the ceiling-mounted body
    assert _share(part, scene, "door_on_floor", labels, FLOOR) > 0.95
    assert _share(part, scene, "furniture_smear", labels, FLOOR) > 0.95
    assert _share(part, scene, "chair_feet", labels, FURN) == 1.0  # the legs stand on them
    assert _share(part, scene, "shower_tray", labels, SAN) == 1.0
    assert _share(part, scene, "outside_window", labels, U) == 1.0  # seen through the glass, not floor


def _levels_only(scene: Scene, planes: dict, labels=None):
    xyz, base_labels, iid, scores, part = scene.arrays(0)
    ctx = Context(xyz, base_labels if labels is None else labels, NAMES, scores=scores, instance_id=iid,
                  instances=[], levels=levels_from_planes(planes), rgb=None)
    before = ctx.labels.copy()
    labels, keep, report = run_chain(ctx, parse_cleanup(None), steps=["levels"])
    stats = next(entry for entry in report["steps"] if entry["step"] == "levels")["stats"]
    return part, before, labels, stats, ctx


def _ceiling_services_scene():
    s = Scene()
    _room(s)
    # pipe (r 2.5 cm) flush under the ceiling along x, its label smeared onto a 20 cm strip of the ceiling
    x = np.arange(1.0, 5.0, STEP)
    angle = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    xx, aa = np.meshgrid(x, angle, indexing="ij")
    r, centre_z = 0.025, HEIGHT - 0.03
    s.add("flush_pipe", np.column_stack([xx.ravel(), 3.0 + r * np.cos(aa.ravel()), centre_z + r * np.sin(aa.ravel())]),
          PIPE)
    _move(s, "ceiling", "pipe_smear", lambda p: (p[:, 0] > 1.0) & (p[:, 0] < 5.0) & (np.abs(p[:, 1] - 3.0) < 0.10), PIPE)
    # an L-shaped pipe run (bent runs are as thin as straight ones)
    _move(s, "ceiling", "pipe_bend", lambda p: ((p[:, 0] > 1.0) & (p[:, 0] < 3.0) & (np.abs(p[:, 1] - 5.0) < 0.08))
          | ((np.abs(p[:, 0] - 1.0) < 0.08) & (p[:, 1] > 3.6) & (p[:, 1] < 5.0)), PIPE)
    # label confusions on the ceiling: a wall-labelled patch, a broad pipe-labelled patch and a beam-labelled square
    _move(s, "ceiling", "ceiling_as_wall", lambda p: (p[:, 0] > 1.0) & (p[:, 0] < 2.5) & (p[:, 1] > 0.5) & (p[:, 1] < 2.0),
          WALL)
    _move(s, "ceiling", "pipe_patch", lambda p: (p[:, 0] > 3.2) & (p[:, 0] < 4.7) & (p[:, 1] > 0.5) & (p[:, 1] < 2.0),
          PIPE)
    _move(s, "ceiling", "beam_square", lambda p: (p[:, 0] > 4.2) & (p[:, 0] < 5.0) & (p[:, 1] > 4.2) & (p[:, 1] < 5.0),
          BEAM)
    return s


def test_flush_pipe_keeps_its_class_and_ceiling_confusions_are_fixed():
    s = _ceiling_services_scene()
    part, before, labels, stats, ctx = _levels_only(s, PLANES)
    for name in ("flush_pipe", "pipe_smear", "pipe_bend"):
        assert _share(part, s, name, labels, PIPE) == 1.0, name
    assert _share(part, s, "ceiling_as_wall", labels, CEIL) > 0.95
    assert _share(part, s, "pipe_patch", labels, CEIL) > 0.95  # a broad patch is label smear, not a pipe
    assert _share(part, s, "beam_square", labels, CEIL) > 0.95
    runs = stats["linear_runs"]
    assert runs["kept_by_class"]["pipe"] > 0 and runs["relabelled_by_class"]["pipe"] > 0
    # without the linear guard (old behaviour) the pipe smear would have become ceiling
    params = copy.deepcopy(parse_cleanup(None).steps["levels"].params)
    params["ceiling_linear_classes"] = []
    from samcloud.engine.indoor_cleanup.levels import run_levels

    ctx.labels = before.copy()
    old = run_levels(ctx, params).labels
    assert float((old[s.mask(part, "pipe_smear")] == CEIL).mean()) > 0.9


def _door_wall_scene():
    """A 10 cm partition at x = 3 with a door opening (y 2.5..3.4, up to 2.0 m) and the lintel above it up to the
    ceiling; a wall-labelled patch on the ceiling and one on the floor away from every wall (label smear)."""
    s = Scene()
    _room(s)
    for name, x in (("partition_a", 2.95), ("partition_b", 3.05)):
        a, z = _grid(0.0, SIZE, 0.0, HEIGHT)
        face = np.column_stack([np.full_like(a, x), a, z])
        door = (face[:, 1] > 2.5) & (face[:, 1] < 3.4) & (face[:, 2] < 2.0)
        lintel = (face[:, 1] > 2.5) & (face[:, 1] < 3.4) & ~door
        s.add(name, face[~door & ~lintel], WALL)
        s.add(f"lintel_{name[-1]}", face[lintel], WALL)
    s.add("lintel_soffit", _box_surface([2.95, 2.5, 2.0], [3.05, 3.4, 2.0], faces="z"), WALL)
    # the ceiling / floor directly over / under the partition is hidden by it
    for part in ("ceiling", "floor"):
        pts = s.parts[part]["points"]
        s.parts[part]["points"] = pts[~((pts[:, 0] > 2.94) & (pts[:, 0] < 3.06))]
    _move(s, "ceiling", "ceiling_patch_as_wall", lambda p: (p[:, 0] > 4.0) & (p[:, 0] < 4.6) & (p[:, 1] > 1.0) & (p[:, 1] < 1.6),
          WALL)
    _move(s, "floor", "floor_patch_as_wall", lambda p: (p[:, 0] > 4.0) & (p[:, 0] < 4.6) & (p[:, 1] > 4.0) & (p[:, 1] < 4.6),
          WALL)
    # the wall label smeared onto the floor strip in front of the partition, a door mat (clutter) in the doorway
    # and a box footprint in the middle of the room
    _move(s, "floor", "wall_foot_smear", lambda p: (p[:, 0] > 3.06) & (p[:, 0] < 3.25) & (p[:, 1] > 0.5) & (p[:, 1] < 2.0),
          WALL)
    _move(s, "floor", "door_mat", lambda p: (p[:, 0] > 2.6) & (p[:, 0] < 3.4) & (p[:, 1] > 2.6) & (p[:, 1] < 3.3), CM)
    _move(s, "floor", "clutter_in_room", lambda p: (p[:, 0] > 4.6) & (p[:, 0] < 5.2) & (p[:, 1] > 2.6) & (p[:, 1] < 3.2), CM)
    return s


def test_lintel_and_wall_face_ends_stay_wall_and_level_patches_move():
    s = _door_wall_scene()
    part, before, labels, stats, ctx = _levels_only(s, PLANES)
    for name in ("lintel_a", "lintel_b", "lintel_soffit", "partition_a", "partition_b", "wall_x0", "wall_y6"):
        assert _share(part, s, name, labels, WALL) == 1.0, name
    assert _share(part, s, "ceiling_patch_as_wall", labels, CEIL) > 0.95   # a real ceiling patch with a wrong label
    assert _share(part, s, "floor_patch_as_wall", labels, FLOOR) > 0.95
    assert _share(part, s, "clutter_in_room", labels, FLOOR) > 0.95      # F1: footprint without a body -> floor
    # the plan reads the strip in front of a face as the face foot and clutter there as not walkable
    assert _share(part, s, "wall_foot_smear", labels, WALL) == 1.0
    assert _share(part, s, "door_mat", labels, CM) == 1.0
    assert stats["ceiling_faces"]["protected"] > 0 and stats["floor_faces"]["protected"] > 0
    assert stats["object_faces"]["protected"] > 0
    # without the face guard (old behaviour) the corner-contaminated face ends near the ceiling / floor would move
    params = copy.deepcopy(parse_cleanup(None).steps["levels"].params)
    params["face_reach_m"] = 0.0
    from samcloud.engine.indoor_cleanup.levels import run_levels

    ctx.labels = before.copy()
    old = run_levels(ctx, params).labels
    faces = np.zeros(len(old), dtype=bool)
    for name in ("lintel_a", "lintel_b", "partition_a", "partition_b"):
        faces |= s.mask(part, name)
    assert int((faces & (old == CEIL)).sum()) > 0 and int((faces & (old == FLOOR)).sum()) > 0


def test_strip_shape_measures_bent_runs_as_thin():
    from samcloud.engine.indoor_cleanup.levels import strip_shape

    a = np.arange(0, 3, 0.02)
    straight = np.column_stack([a, np.zeros_like(a)])
    bent = np.concatenate([straight, np.column_stack([np.zeros_like(a), a])])
    square = np.column_stack([g.ravel() for g in np.meshgrid(a[:75], a[:75])])
    t1, l1 = strip_shape(straight, 0.05)
    t2, l2 = strip_shape(bent, 0.05)
    t3, l3 = strip_shape(square, 0.05)
    assert t1 <= 0.15 and t2 <= 0.15 and l1 > 2.5 and l2 > 1.5
    assert t3 > 1.0


def _floor_clutter_scene():
    s = Scene()
    _room(s)
    # floor-level confusions on the main floor: a wall-labelled patch and a furniture smear without a body above
    _move(s, "floor", "floor_as_wall", lambda p: (p[:, 0] > 1.0) & (p[:, 0] < 2.0) & (p[:, 1] > 1.0) & (p[:, 1] < 2.0), WALL)
    _move(s, "floor", "furniture_smear", lambda p: (p[:, 0] > 3.0) & (p[:, 0] < 4.0) & (p[:, 1] > 1.0) & (p[:, 1] < 2.0),
          FURN)
    return s


def test_floor_level_is_the_dominant_one_not_the_first():
    # surface fusion lists its floor levels by height: a small patch 12 cm below the main floor comes first
    planes = {**PLANES, "floor": {"levels": [-0.12, 0.0], "level_points": {"-0.120": 900, "0.000": 40000}}}
    levels = levels_from_planes(planes)
    assert levels["floor_z"] == 0.0 and levels["floor_choice"] == "support"
    assert [level["z"] for level in levels["floor_levels"]] == [-0.12, 0.0]
    s = _floor_clutter_scene()
    part, before, labels, stats, ctx = _levels_only(s, planes)
    assert stats["floor_z"] == 0.0 and stats["floor_levels_extra"] == []
    assert _share(part, s, "floor_as_wall", labels, FLOOR) > 0.95
    assert _share(part, s, "furniture_smear", labels, FLOOR) > 0.95
    # the first level (old behaviour) would leave both: 12 cm is outside the level tolerances
    first = {**PLANES, "floor": {"levels": [-0.12]}}
    part, before, labels, stats, ctx = _levels_only(s, first)
    assert _share(part, s, "floor_as_wall", labels, WALL) == 1.0
    assert _share(part, s, "furniture_smear", labels, FURN) == 1.0


def test_floor_level_without_support_counts_is_chosen_on_the_cloud():
    planes = {**PLANES, "floor": {"levels": [-0.12, 0.0]}}
    assert levels_from_planes(planes)["floor_choice"] == "unknown"
    s = _floor_clutter_scene()
    part, before, labels, stats, ctx = _levels_only(s, planes)
    assert ctx.levels["floor_choice"] == "cloud" and ctx.floor_z == 0.0
    assert abs(ctx.Hc - HEIGHT) < 1e-6
    assert _share(part, s, "floor_as_wall", labels, FLOOR) > 0.95


def test_second_real_floor_level_is_used_only_with_enough_support():
    s = _floor_clutter_scene()
    # split-level room: a 2 m deep platform 30 cm up along y = 4..6 with a wall-labelled patch on it
    x, y = _grid(0, SIZE, 4.0, SIZE)
    s.add("platform", np.column_stack([x, y, np.full_like(x, 0.30)]), FLOOR)
    _move(s, "platform", "platform_as_wall", lambda p: (p[:, 0] > 2.0) & (p[:, 0] < 3.0) & (p[:, 1] > 4.5) & (p[:, 1] < 5.5),
          WALL)
    big = {**PLANES, "floor": {"levels": [0.0, 0.30], "level_points": {"0.000": 40000, "0.300": 13000}}}
    part, before, labels, stats, ctx = _levels_only(s, big)
    assert stats["floor_z"] == 0.0 and stats["floor_levels_extra"] == [0.3]
    assert _share(part, s, "platform_as_wall", labels, FLOOR) > 0.95
    assert _share(part, s, "floor_as_wall", labels, FLOOR) > 0.95
    small = {**PLANES, "floor": {"levels": [0.0, 0.30], "level_points": {"0.000": 40000, "0.300": 2000}}}
    part, before, labels, stats, ctx = _levels_only(s, small)
    assert stats["floor_levels_extra"] == []
    assert _share(part, s, "platform_as_wall", labels, WALL) == 1.0


def test_floor_veto_keeps_the_floor_of_the_next_storey():
    """Stairwell: the next storey's floor (0.3 m slab above the ceiling, upper half of the cloud) is a real floor level;
    R1 measured it from the ground floor and sent it to unknown, so the DXF found one storey only."""
    s = Scene()
    _room(s)
    x, y = _grid(0, SIZE, 0, 3.0)
    s.add("upper_floor", np.column_stack([x, y, np.full_like(x, HEIGHT + 0.3)]), FLOOR)
    s.add("table_top", np.column_stack([x[:200] * 0.1 + 1.0, y[:200] * 0.1 + 1.0, np.full(200, HEIGHT + 1.05)]), FLOOR)
    planes = {**PLANES, "floor": {"levels": [0.0, HEIGHT + 0.3], "level_points": {"0.000": 40000, "2.800": 20000}},
              "ceiling": {"levels": [HEIGHT], "level_points": {"2.500": 40000}}}

    def veto(levels_planes):
        xyz, labels, iid, scores, part = s.arrays(0)
        ctx = Context(xyz, labels, NAMES, scores=scores, instance_id=iid, instances=[], levels=levels_from_planes(levels_planes))
        out, _, _ = run_chain(ctx, parse_cleanup(None), steps=["floor_veto"])
        return part, out

    part, labels = veto(planes)
    assert _share(part, s, "upper_floor", labels, FLOOR) > 0.99
    assert _share(part, s, "floor", labels, FLOOR) > 0.99
    assert _share(part, s, "table_top", labels, FLOOR) == 0.0  # 1.05 m above the upper storey: still vetoed
    weak = {**planes, "floor": {"levels": [0.0, HEIGHT + 0.3], "level_points": {"0.000": 40000, "2.800": 2000}}}
    part, labels = veto(weak)  # without enough support the upper patch is no storey: old behaviour
    assert _share(part, s, "upper_floor", labels, FLOOR) < 0.01


# --------------------------------------------------------------------------- ceiling-attached installation (C4)


def _cylinder_x(x0, x1, y, z, r, step=STEP):
    x = np.arange(x0 + step / 2, x1, step)
    angle = np.arange(0.0, 2 * np.pi, step / r)
    xx, aa = np.meshgrid(x, angle, indexing="ij")
    return np.column_stack([xx.ravel(), y + r * np.cos(aa.ravel()), z + r * np.sin(aa.ravel())])


def _ceiling_installation_scene():
    s = Scene()
    _room(s)
    # a boxed duct (30 x 22 cm) hanging flush under the ceiling, labelled pipe with HVAC, beam and lamp speckles
    duct = _box_surface([0.6, 1.007, HEIGHT - 0.227], [4.4, 1.311, HEIGHT - 0.012])
    hvac_bit = (duct[:, 0] > 2.0) & (duct[:, 0] < 2.3)
    beam_bit = (duct[:, 0] > 3.0) & (duct[:, 0] < 3.25)
    lamp_bit = (duct[:, 0] > 3.6) & (duct[:, 0] < 3.75)
    s.add("duct", duct[~(hvac_bit | beam_bit | lamp_bit)], PIPE)
    s.add("duct_hvac", duct[hvac_bit], HVAC)
    s.add("duct_beam", duct[beam_bit], BEAM)
    s.add("duct_lamp", duct[lamp_bit], CEQ)
    # a round duct (r 9 cm) touching the ceiling, labelled cable
    s.add("round_duct", _cylinder_x(0.6, 4.4, 2.003, HEIGHT - 0.103, 0.09), CABLE)
    # a thin pipe run (r 2 cm) flush with the ceiling: a real pipe / track, keeps its class
    s.add("thin_pipe", _cylinder_x(0.6, 4.4, 2.807, HEIGHT - 0.031, 0.021), PIPE)
    # a flush HVAC grille (40 x 40 cm, 3 cm deep)
    s.add("grille", _box_surface([4.807, 0.613, HEIGHT - 0.033], [5.211, 1.009, HEIGHT - 0.004], faces="xyzXY"), HVAC)
    # a lamp hanging 15 cm below the ceiling (50 x 50 cm), stays a lamp in variant B
    s.add("lamp", _box_surface([4.611, 2.403, HEIGHT - 0.163], [5.109, 2.897, HEIGHT - 0.009]), CEQ)
    # a real beam under the ceiling (all beam), keeps its class
    s.add("beam", _box_surface([0.613, 3.807, HEIGHT - 0.301], [4.403, 4.109, HEIGHT - 0.011]), BEAM)
    # a free-standing floor HVAC unit and a tall wall unit that touches the ceiling (deeper than max_depth_m)
    s.add("floor_unit", _box_surface([2.013, 5.109, 0.0], [2.807, 5.503, 0.793], faces="xyzXYZ"), HVAC)
    s.add("tall_unit", _box_surface([4.607, 5.307, 1.207], [5.203, 5.701, HEIGHT - 0.007]), HVAC)
    return s


def _attached_run(scene: Scene, raw=None, seed=0, permutation=None):
    xyz, labels, iid, scores, part = scene.arrays(seed)
    if permutation is not None:
        xyz, labels, part = xyz[permutation], labels[permutation], part[permutation]
        iid = iid[permutation]
        scores = {key: value[permutation] for key, value in scores.items()}
    ctx = Context(xyz, labels, NAMES, scores=scores, instance_id=iid, instances=copy.deepcopy(scene.instances),
                  levels=levels_from_planes(PLANES), rgb=None)
    before = ctx.labels.copy()
    out, _, report = run_chain(ctx, parse_cleanup(raw), steps=["ceiling_attached"])
    stats = next(entry for entry in report["steps"] if entry["step"] == "ceiling_attached")
    return part, before, out.copy(), stats


def test_ceiling_attached_installation_becomes_ceiling_variant_b():
    s = _ceiling_installation_scene()
    part, before, labels, entry = _attached_run(s)
    for name in ("duct", "duct_hvac", "duct_beam", "duct_lamp", "round_duct"):
        assert _share(part, s, name, labels, CEIL) == 1.0, name
    assert _share(part, s, "grille", labels, HVAC) == 1.0         # an air terminal of its own in the IFC
    assert _share(part, s, "thin_pipe", labels, PIPE) == 1.0      # thin run, not a duct
    assert _share(part, s, "lamp", labels, CEQ) == 1.0            # variant B: lamps keep their class
    assert _share(part, s, "beam", labels, BEAM) == 1.0           # a real beam is no duct fragment
    assert _share(part, s, "floor_unit", labels, HVAC) == 1.0     # free-standing, does not reach the ceiling
    assert _share(part, s, "tall_unit", labels, HVAC) == 1.0      # touches the ceiling but hangs deeper than 0.8 m
    changed = labels != before
    assert (labels[changed] == CEIL).all() and entry["recipient_reverted_points"] == 0
    stats = entry["stats"]
    assert stats["thin_runs"] >= 1 and stats["too_deep"] >= 1 and stats["variant"].startswith("B")


def test_ceiling_attached_keeps_grilles_and_lamps_but_moves_long_ducts():
    s = Scene()
    _room(s)
    # a long boxed duct entirely labelled hvac (3.8 m): installation -> ceiling, not an air terminal
    s.add("hvac_duct", _box_surface([0.6, 1.007, HEIGHT - 0.227], [4.4, 1.311, HEIGHT - 0.012]), HVAC)
    # a pipe-labelled duct with a grille panel in its underside (instance 'ventilation grille') and a small
    # unlabelled diffuser panel: the duct body moves, both panels stay hvac
    duct = _box_surface([0.6, 3.007, HEIGHT - 0.227], [4.4, 3.311, HEIGHT - 0.012], faces="xXyYZ")
    s.add("pipe_duct", duct, PIPE)
    grille = _box_surface([1.5, 3.03, HEIGHT - 0.229], [2.1, 3.29, HEIGHT - 0.229], faces="z", step=0.015)
    s.add("grille_panel", grille, HVAC, instance=40)
    s.instance(40, "hvac", "ventilation grille", grille)
    diffuser = _box_surface([3.0, 3.03, HEIGHT - 0.229], [3.4, 3.29, HEIGHT - 0.229], faces="z", step=0.015)
    s.add("diffuser_panel", diffuser, HVAC)
    # a 1.5 m linear luminaire flush against the duct side (variant B: a lamp stays a lamp at any length)
    lamp = _box_surface([0.8, 3.311, HEIGHT - 0.06], [2.3, 3.311, HEIGHT - 0.02], faces="y", step=0.012)
    s.add("linear_lamp", lamp, CEQ)
    part, before, labels, entry = _attached_run(s)
    assert _share(part, s, "hvac_duct", labels, CEIL) == 1.0
    assert _share(part, s, "pipe_duct", labels, CEIL) == 1.0
    assert _share(part, s, "grille_panel", labels, HVAC) == 1.0
    assert _share(part, s, "diffuser_panel", labels, HVAC) == 1.0
    assert _share(part, s, "linear_lamp", labels, CEQ) == 1.0
    stats = entry["stats"]
    assert stats["terminals_kept"] >= 2 and stats["terminal_points_kept"] > 0
    # the instance label alone keeps a grille that is not a flat panel
    raw = {"steps": {"ceiling_attached": {"params": {"terminal_flat_m": 0.0}}}}
    part, _, labels, _ = _attached_run(s, raw)
    assert _share(part, s, "grille_panel", labels, HVAC) == 1.0 and _share(part, s, "diffuser_panel", labels, CEIL) == 1.0
    # terminal_guard false = the behaviour before the CAD regression fix (everything attached becomes ceiling)
    raw = {"steps": {"ceiling_attached": {"params": {"terminal_guard": False}}}}
    part, _, labels, _ = _attached_run(s, raw)
    for name in ("grille_panel", "diffuser_panel", "linear_lamp"):
        assert _share(part, s, name, labels, CEIL) == 1.0, name


def test_ceiling_attached_variant_a_merges_lamps():
    s = _ceiling_installation_scene()
    part, _, labels, entry = _attached_run(s, {"steps": {"ceiling_attached": {"params": {"lamps_to_ceiling": True}}}})
    assert _share(part, s, "lamp", labels, CEIL) == 1.0
    assert _share(part, s, "duct", labels, CEIL) == 1.0
    for name, value in (("thin_pipe", PIPE), ("beam", BEAM), ("floor_unit", HVAC), ("tall_unit", HVAC)):
        assert _share(part, s, name, labels, value) == 1.0, name
    assert entry["stats"]["variant"].startswith("A")


def test_ceiling_attached_depth_limit_and_point_order():
    s = _ceiling_installation_scene()
    # a lower depth limit leaves the 15 cm lamp body and the 22 cm duct as they are
    raw = {"steps": {"ceiling_attached": {"params": {"max_depth_m": 0.1, "lamps_to_ceiling": True}}}}
    part, _, labels, _ = _attached_run(s, raw)
    assert _share(part, s, "lamp", labels, CEQ) == 1.0 and _share(part, s, "duct", labels, PIPE) == 1.0
    assert _share(part, s, "grille", labels, HVAC) == 1.0  # a fixture, never ceiling
    # deterministic and independent of the point order
    _, _, reference, _ = _attached_run(s)
    n = len(reference)
    permutation = np.random.default_rng(7).permutation(n)
    _, _, shuffled, _ = _attached_run(s, permutation=permutation)
    assert np.array_equal(shuffled, reference[permutation])


def test_ceiling_attached_without_ceiling_points_uses_the_level():
    s = _ceiling_installation_scene()
    _, labels, *_ = s.arrays(0)
    labels = labels.copy()
    labels[labels == CEIL] = WALL  # no ceiling-class point left: the fitted ceiling level is the reference
    xyz2, _, iid, scores, part2 = s.arrays(0)
    ctx = Context(xyz2, labels, NAMES, scores=scores, instance_id=iid, instances=[], levels=levels_from_planes(PLANES),
                  rgb=None)
    result, _, _ = run_chain(ctx, parse_cleanup(None), steps=["ceiling_attached"])
    assert _share(part2, s, "duct", result, CEIL) == 1.0 and _share(part2, s, "floor_unit", result, HVAC) == 1.0


# --------------------------------------------------------------------------- objects


def test_kitchen_row_becomes_appliances_with_guards():
    scene, part, before, labels, keep, report, _ = chain_result()
    assert _share(part, scene, "counter_front_furniture", labels, APPL) == 1.0
    assert _share(part, scene, "counter", labels, APPL) == 1.0
    assert _share(part, scene, "kitchen_chair", labels, FURN) == 1.0  # free-standing
    sideboard = scene.mask(part, "sideboard")  # 0.3 m away, not touching: never appliances
    assert not (labels[sideboard] == APPL).any() and (labels[sideboard] == FURN).mean() > 0.98
    assert _share(part, scene, "wall_y6", labels, WALL) == 1.0  # the wall plane behind the row stays wall


def test_room_without_kitchen_anchors_is_unchanged_by_the_kitchen_step():
    scene = copy.deepcopy(full_scene())
    scene.instances = [inst for inst in scene.instances if inst["label"] != "kitchen counter"]
    ctx, _ = _context(scene)
    result = chain_module.run_kitchen(ctx, parse_cleanup(None).steps["kitchen"].params)
    assert result.labels is None or (result.labels == ctx.labels).all()


def test_washbasins_vanity_pedestal_basket_and_curtain():
    scene, part, before, labels, keep, report, _ = chain_result()
    assert _share(part, scene, "vanity_body", labels, FURN) > 0.9
    assert _share(part, scene, "vanity_rim", labels, SAN) == 1.0
    assert _share(part, scene, "basket", labels, CM) == 1.0  # baskets under a vanity stay construction material
    pedestal = scene.mask(part, "pedestal")
    assert not (labels[pedestal] == FURN).any()
    assert (labels[pedestal & (before == WALL)] == SAN).mean() > 0.5
    assert _share(part, scene, "curtain", labels, U) == 1.0  # vertical unknown on the wall plane never changes


def test_sanitary_fill_and_small_object_guard():
    scene, part, before, labels, keep, report, _ = chain_result()
    assert _share(part, scene, "tub_strip", labels, SAN) > 0.9
    assert _share(part, scene, "bottle", labels, CM) == 1.0


def test_stray_sanitary_and_deferred_delete():
    scene, part, before, labels, keep, report, _ = chain_result()
    assert _share(part, scene, "stray_on_wall", labels, WALL) == 1.0
    floating = scene.mask(part, "stray_floating")
    assert not keep[floating].any() and keep[~floating].all()
    assert report["deleted_points"] == int(floating.sum())


def test_floor_veto_and_mirror_band():
    scene, part, before, labels, keep, report, _ = chain_result()
    assert _share(part, scene, "table_floor_patch", labels, FURN) == 1.0
    specks = scene.mask(part, "mirror_specks")  # default: changes on the mirror plane are only reported
    assert report["frozen_mirror_points"] == 0 and report["mirror_band_changed_points"] >= int(specks.sum())
    ctx, part = _context(scene)
    guarded, _, guarded_report = run_chain(ctx, parse_cleanup({"guards": {"mirror": {"enabled": True}}}))
    assert (guarded[specks] == SAN).all() and guarded_report["frozen_mirror_points"] > 0
    assert guarded_report["mirror_band_changed_points"] == 0


# --------------------------------------------------------------------------- global properties


def test_plain_room_is_barely_touched():
    s = Scene()
    _room(s)
    sofa = _box_surface([2.0, 2.0, 0.05], [3.8, 2.9, 0.8])
    s.add("sofa", sofa, FURN, instance=1)
    s.instance(1, "furniture", "sofa", sofa)
    s.add("boxes", _box_surface([0.5, 0.5, 0.0], [0.9, 0.9, 0.3], step=0.02, faces="xXyYZ"), CM)
    a, z = _grid(1.5, 2.5, 0.3, 2.3)
    s.add("curtain", np.column_stack([np.full_like(a, SIZE - 0.01), a, z]), U)
    ctx, _ = _context(s)
    before = ctx.labels.copy()
    labels, keep, report = run_chain(ctx, parse_cleanup(None))
    changed = (labels != before) | ~keep
    assert changed.mean() <= 0.005
    assert report["deleted_points"] == 0


def test_second_run_changes_nothing():
    scene, part, before, labels, keep, report, ctx = chain_result()
    scores = {name: values[keep] for name, values in ctx.scores.items()}
    moved = (labels != before)[keep]
    scores["top1_class"] = scores["top1_class"].copy()
    scores["top1_class"][moved] = labels[keep][moved]
    again = Context(ctx.xyz[keep], labels[keep], NAMES, scores=scores, instance_id=ctx.instance_id[keep],
                    instances=copy.deepcopy(ctx.instances), levels=levels_from_planes(PLANES))
    second, keep2, report2 = run_chain(again, parse_cleanup(None))
    assert report2["changed_points"] == 0 and report2["deleted_points"] == 0


def test_step_selection_and_unknown_step():
    scene = full_scene()
    ctx, part = _context(scene)
    before = ctx.labels.copy()
    labels, keep, report = run_chain(ctx, parse_cleanup(None), steps=["floor_veto"])
    ran = [entry["step"] for entry in report["steps"] if entry["enabled"]]
    assert ran == ["floor_veto"]
    assert ((labels != before) <= (before == FLOOR)).all()  # only floor points can change in R1
    with pytest.raises(CleanupError):
        run_chain(ctx, parse_cleanup(None), steps=["teleport"])


def test_voxel_components_are_26_connected():
    pts = np.array([[0.01, 0.01, 0.01], [0.06, 0.06, 0.06], [0.30, 0.30, 0.30]])
    comp, size = voxel_components(pts, 0.05)
    assert comp[0] == comp[1] != comp[2] and sorted(size.tolist()) == [1, 2]


# --------------------------------------------------------------------------- files, pipeline hook, CLI


def _write_products(directory: Path, scene: Scene):
    xyz, labels, iid, scores, part = scene.arrays()
    n = len(labels)
    vertex = np.zeros(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                                ("scalar_class", "u1"), ("fine_term", "u2"), ("instance_id", "u4")])
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = 120, 130, 140
    vertex["scalar_class"], vertex["fine_term"], vertex["instance_id"] = labels, 7, iid
    directory.mkdir(parents=True, exist_ok=True)
    cloud = directory / "classified.ply"
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(cloud))
    npz = directory / "classified_scores.npz"
    np.savez(npz, **scores, view_count=np.full(n, 3, np.uint16), fine_labels=np.array(["mirror", "towel"]))
    instances = directory / "instances.json"
    instances.write_text(json.dumps({"schema_version": 1, "instances": scene.instances}), encoding="utf-8")
    (directory / "fine_labels.json").write_text(json.dumps({"labels": ["towel"]}), encoding="utf-8")
    return cloud, npz, instances, part


def _digest(*paths):
    return [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]


def _config_file(directory: Path, **section) -> Path:
    path = directory / "profiles.yml"
    path.write_text(yaml.safe_dump({"version": 1, "indoor_cleanup": section}), encoding="utf-8")
    return path


def test_disabled_stage_leaves_files_byte_identical(tmp_path, monkeypatch):
    cloud, npz, instances, _ = _write_products(tmp_path / "products", full_scene())
    before = _digest(cloud, npz, instances)
    disabled = _config_file(tmp_path, enabled=False)  # the shipped file has the chain on since 2026-11-28
    assert run_stage(cloud, npz, instances, PLANES, disabled, tmp_path / "reports") is None
    from samcloud.core.configuration import CONFIG_OVERLAY_ENV
    from samcloud.engine import pipeline

    overlay = tmp_path / "overlay.yml"
    overlay.write_text(yaml.safe_dump({"class_profiles": {"indoor_cleanup": {"enabled": False}}}), encoding="utf-8")
    monkeypatch.setenv(CONFIG_OVERLAY_ENV, str(overlay))
    summary = SimpleNamespace(settings={"surface_fusion": {"planes": PLANES}}, report_dir=None,
                              record_stage=lambda *a, **k: None)
    pipeline._indoor_cleanup_stage(SimpleNamespace(class_set="indoor"), npz, cloud, summary, None)
    assert _digest(cloud, npz, instances) == before
    assert "indoor_cleanup" not in summary.settings and not (tmp_path / "reports").exists()


def test_pipeline_hook_applies_in_place_and_keeps_rows_aligned(tmp_path):
    cloud, npz, instances, part = _write_products(tmp_path / "products", full_scene())
    config = _config_file(tmp_path, enabled=True)
    from samcloud.engine import pipeline

    stages = []
    summary = SimpleNamespace(settings={"surface_fusion": {"planes": PLANES}, "units_per_metre": {"units_per_metre": 1.0}},
                              report_dir=tmp_path / "reports", record_stage=lambda name, seconds: stages.append(name))
    original = pipeline._overlay_config_file
    pipeline._overlay_config_file = lambda name, report_dir: config
    try:
        pipeline._indoor_cleanup_stage(SimpleNamespace(class_set="indoor", classes_json=None), npz, cloud, summary,
                                       tmp_path / "reports")
    finally:
        pipeline._overlay_config_file = original
    info = summary.settings["indoor_cleanup"]
    assert "error" not in info and info["changed_points"] > 0 and info["deleted_points"] == 5 and stages
    vertex = PlyData.read(str(cloud))["vertex"].data
    assert set(vertex.dtype.names) >= {"red", "fine_term", "instance_id", "scalar_class"}
    with np.load(npz) as archive:
        for name in archive.files:
            if name == "fine_labels":
                assert archive[name].tolist() == ["mirror", "towel"]
            else:
                assert archive[name].ndim == 1 and len(archive[name]) == len(vertex), name
        changed = archive["top1_class"] == vertex["scalar_class"]
        assert changed.all()  # top1 follows the final label (all synthetic top1 = label)
    data = json.loads(instances.read_text(encoding="utf-8"))
    assert 10 not in {inst["id"] for inst in data["instances"]}
    report = json.loads((tmp_path / "reports" / "indoor_cleanup.json").read_text(encoding="utf-8"))
    assert report["levels"]["walls"] == 4 and [s["step"] for s in report["steps"]][:2] == STEP_ORDER[:2]


def test_audit_mode_writes_only_the_report(tmp_path):
    cloud, npz, instances, _ = _write_products(tmp_path / "products", full_scene())
    before = _digest(cloud, npz, instances)
    report = run_stage(cloud, npz, instances, PLANES, _config_file(tmp_path, enabled=True, mode="audit"),
                       tmp_path / "reports")
    assert report["would_change_points"] > 0 and report["changed_points"] == 0 and report["outputs"] == {}
    assert _digest(cloud, npz, instances) == before
    assert (tmp_path / "reports" / "indoor_cleanup.json").is_file()


def test_failing_step_is_reported_and_others_still_run(monkeypatch):
    scene = full_scene()
    ctx, _ = _context(scene)

    def boom(ctx, params):
        raise RuntimeError("synthetic failure")

    steps = [(name, boom if name == "kitchen" else fn, needs) for name, fn, needs in chain_module.STEPS]
    monkeypatch.setattr(chain_module, "STEPS", steps)
    labels, keep, report = run_chain(ctx, parse_cleanup(None))
    entry = next(e for e in report["steps"] if e["step"] == "kitchen")
    assert "synthetic failure" in entry["error"]
    assert next(e for e in report["steps"] if e["step"] == "floor_veto")["changed_points"] > 0


def test_cli_round_trip(tmp_path):
    from samcloud.engine.indoor_cleanup.cli import main

    products = tmp_path / "project" / "products" / "classified"
    cloud, npz, instances, _ = _write_products(products, full_scene())
    reports = tmp_path / "project" / "reports"
    reports.mkdir(parents=True)
    (reports / "run_metrics.json").write_text(json.dumps({"settings": {
        "units_per_metre": {"units_per_metre": 1.0},
        "surface_fusion": {"planes": {k: v for k, v in PLANES.items() if k != "mirrors"}, "mirrors": PLANES["mirrors"]}}}),
        encoding="utf-8")
    before = _digest(cloud, npz, instances)
    out = tmp_path / "out"
    assert main(["--cloud", str(cloud), "--scores", str(npz), "--out-dir", str(out), "--steps", "levels", "kitchen"]) == 0
    assert _digest(cloud, npz, instances) == before
    report = json.loads((out / "indoor_cleanup.json").read_text(encoding="utf-8"))
    assert report["inputs"]["run_metrics"].endswith("run_metrics.json")
    assert [e["step"] for e in report["steps"] if e["enabled"]] == ["levels", "kitchen"]
    vertex = PlyData.read(str(out / "classified.ply"))["vertex"].data
    assert len(vertex) == len(PlyData.read(str(cloud))["vertex"].data) and "fine_term" in vertex.dtype.names
    assert (out / "classified_scores.npz").is_file() and (out / "instances.json").is_file()
    with pytest.raises(SystemExit):
        main(["--cloud", str(cloud), "--out-dir", str(products)])


def test_runner_reverts_forbidden_recipients_centrally(monkeypatch):
    scene = full_scene()
    ctx, part = _context(scene)
    target = scene.mask(part, "wall_x6") & (ctx.xyz[:, 2] > 2.0)

    def writes_pipe_and_unknown(ctx, params):
        labels = ctx.labels.copy()
        labels[target] = PIPE  # not an allowed recipient
        labels[scene.mask(part, "wall_y6") & (ctx.xyz[:, 2] > 2.0)] = U  # allowed
        return chain_module.StepResult(labels=labels)

    steps = [(name, writes_pipe_and_unknown if name in ("floor_veto", "kitchen") else fn, needs)
             for name, fn, needs in chain_module.STEPS]
    monkeypatch.setattr(chain_module, "STEPS", steps)
    labels, keep, report = run_chain(ctx, parse_cleanup(None), steps=["kitchen", "floor_veto"])
    by_step = {entry["step"]: entry for entry in report["steps"]}
    assert by_step["kitchen"]["recipient_reverted_points"] == 0  # not a fallback step: its own rule stands
    assert by_step["kitchen"]["changed_points"] >= int(target.sum())
    ctx, part = _context(scene)
    labels, keep, report = run_chain(ctx, parse_cleanup(None), steps=["floor_veto"])
    by_step = {entry["step"]: entry for entry in report["steps"]}
    assert (labels[target] == WALL).all()
    assert by_step["floor_veto"]["recipient_reverted_points"] == int(target.sum())
    assert report["recipient_reverted_points"] == int(target.sum())
    assert (labels[scene.mask(part, "wall_y6") & (ctx.xyz[:, 2] > 2.0)] == U).all()
    ctx, part = _context(scene)
    labels, _, report = run_chain(ctx, parse_cleanup({"guards": {"recipients": {"enabled": False}}}), steps=["floor_veto"])
    assert (labels[target] == PIPE).all() and report["recipient_reverted_points"] == 0


def test_write_failure_leaves_the_products_intact(tmp_path, monkeypatch):
    from samcloud.engine.profiles import cloud_io

    cloud, npz, instances, _ = _write_products(tmp_path / "products", full_scene())
    before = _digest(cloud, npz, instances)

    def broken(path, arrays):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(cloud_io, "write_npz", broken)
    with pytest.raises(OSError, match="simulated"):
        run_stage(cloud, npz, instances, PLANES, _config_file(tmp_path, enabled=True), tmp_path / "reports")
    assert _digest(cloud, npz, instances) == before  # the PLY (already written to its temporary) was not swapped in
    leftovers = [p.name for p in (tmp_path / "products").iterdir() if ".cleanup_" in p.name or ".profiles_" in p.name]
    assert leftovers == []


# --------------------------------------------------------------------------- F2: dissolved instance points to their host


def _host_scene():
    """Room with a fake 2.4 m 'ventilation grille' of sparse hvac speckles on the plain wall x = 0, and a real ceiling
    grille (0.3 m box flush below the ceiling) whose instance also holds a flat patch on the ceiling plane far away and a
    small part hanging at mid height."""
    rng = np.random.default_rng(7)
    s = Scene()
    _room(s)
    wall = s.parts["wall_x0"]["points"]
    iy, iz = np.rint((wall[:, 1] - STEP / 2) / STEP).astype(int), np.rint((wall[:, 2] - STEP / 2) / STEP).astype(int)
    # a connected zigzag over 7 wall columns (own share ~1/7 of its box, 2.4 m tall: the instance dissolves) plus
    # random speckles beside it (the unlinked part)
    zigzag = (iy == 64 + np.abs(iz % 12 - 6)) & (wall[:, 2] > 0.04) & (wall[:, 2] < 2.46)
    scatter = (rng.random(len(wall)) < 0.1) & (wall[:, 1] > 1.52) & (wall[:, 1] < 1.88) & (wall[:, 2] > 0.04) & (wall[:, 2] < 2.46)
    pick = zigzag | scatter
    _move(s, "wall_x0", "speckles", lambda p: pick, HVAC, instance=40)
    s.instance(40, "hvac", "ventilation grille", s.parts["speckles"]["points"])
    grille = _box_surface([3.02, 3.03, HEIGHT - 0.035], [3.31, 3.32, HEIGHT - 0.005], step=0.015)
    s.add("grille", grille, HVAC, instance=41)
    _move(s, "ceiling", "grille_far_patch", lambda p: (p[:, 0] > 0.61) & (p[:, 0] < 0.83) & (p[:, 1] > 5.11) & (p[:, 1] < 5.33),
          HVAC, instance=41)
    hanging = _box_surface([4.51, 0.81, 1.72], [4.62, 0.92, 1.83], step=0.015)
    s.add("grille_hanging", hanging, HVAC, instance=41)
    s.instance(41, "hvac", "ventilation grille", np.vstack([grille, s.parts["grille_far_patch"]["points"], hanging]))
    return s


def _compactness(scene: Scene, levels=True, **params):
    from samcloud.engine.indoor_cleanup.instance_sanity import run_instance_compactness

    xyz, labels, iid, scores, part = scene.arrays(0)
    ctx = Context(xyz, labels, NAMES, scores=scores, instance_id=iid, instances=copy.deepcopy(scene.instances),
                  levels=levels_from_planes(PLANES) if levels else None, rgb=None)
    p = {**parse_cleanup(None).steps["instance_compactness"].params, **params}
    return ctx, part, run_instance_compactness(ctx, p)


def test_dissolved_instance_points_go_to_their_host_plane():
    scene = _host_scene()
    ctx, part, result = _compactness(scene, relabel_unlinked_on_host=True)
    labels = result.labels
    assert labels is not None
    speckles = scene.mask(part, "speckles")
    assert (labels[speckles] == WALL).mean() >= 0.9  # fake tall grille on a plain wall -> wall
    assert (labels[scene.mask(part, "grille")] == HVAC).all()  # the real grille (kept core) is untouched
    assert (labels[scene.mask(part, "grille_far_patch")] == CEIL).mean() >= 0.9  # flat on the ceiling level -> ceiling
    assert (labels[scene.mask(part, "grille_hanging")] == HVAC).all()  # neither on a wall nor on the ceiling
    kept = {inst["id"]: inst for inst in result.instances}
    assert 40 not in kept and any(r["id"] == 40 and r.get("dissolved") for r in result.stats["instances"])
    assert 41 in kept and kept[41]["point_count"] == int(scene.mask(part, "grille").sum())
    assert (result.instance_id[scene.mask(part, "grille")] == 41).all()
    others = ~(speckles | scene.mask(part, "grille_far_patch"))
    assert (labels[others] == ctx.labels[others]).all()
    assert result.stats["to_wall"] >= int(0.9 * speckles.sum()) and result.stats["to_ceiling"] > 0


def test_host_relabel_is_off_by_default_and_needs_levels():
    scene = _host_scene()
    _, part, result = _compactness(scene)
    assert result.labels is None and result.stats["shrunk"] >= 2  # shipped default: point classes never change
    _, _, no_levels = _compactness(scene, levels=False, relabel_unlinked_on_host=True)
    assert no_levels.labels is None
    _, _, other_class = _compactness(scene, relabel_unlinked_on_host=True, relabel_classes=["electrical"])
    assert other_class.labels is None


# --------------------------------------------------------------------------- F5: moved cabinets are named kitchen cabinet


def test_kitchen_renames_moved_cabinet_instances_only():
    scene = copy.deepcopy(full_scene())
    cabinet = _box_surface([0.92, 5.43, 0.08], [1.48, 5.96, 0.87], step=0.02, faces="xXyZ")  # base unit below the counter
    scene.add("base_cabinet", cabinet, FURN, instance=50)
    scene.instance(50, "furniture", "wardrobe", cabinet)
    ctx, part = _context(scene)
    params = parse_cleanup(None).steps["kitchen"].params
    result = chain_module.run_kitchen(ctx, params)
    by_id = {inst["id"]: inst for inst in result.instances}
    assert _share(part, scene, "base_cabinet", result.labels, APPL) > 0.95
    assert by_id[50]["label"] == "kitchen cabinet" and by_id[50]["class_name"] == "appliances"
    assert by_id[50]["label_before_kitchen"] == "wardrobe"
    assert {"id": 50, "label": "wardrobe"} in result.stats["renamed"]
    assert by_id[11]["label"] == "wardrobe" and by_id[11]["class_name"] == "furniture"  # wardrobe outside the kitchen
    assert by_id[22]["label"] == "sideboard" and by_id[22]["class_name"] == "furniture"  # not moved: keeps its name
    off = chain_module.run_kitchen(ctx, {**params, "rename_to": ""})
    assert {inst["id"]: inst for inst in off.instances}[50]["label"] == "wardrobe"
    assert np.array_equal(off.labels, result.labels)  # the name never changes the point classes


# --------------------------------------------------------------------------- R2: real pillar behind furniture


def test_pillar_hidden_below_by_furniture_keeps_its_class():
    """A 0.35 m pillar labelled column only from 1.05 m up (a desk hides its foot): its 3D component fails the height and
    floor gates of structure_gates, but the pillar guard (compact 2D cluster, 1.45 m tall, reaching the ceiling) keeps it.
    A short free-standing 'column' stub is still relabelled."""
    s = Scene()
    _room(s)
    pillar = _box_surface([2.813, 1.207, 1.05], [3.161, 1.553, HEIGHT - 0.01], faces="xyXY", step=0.02)
    s.add("pillar", pillar, COL, top2=FURN)
    s.add("desk", _box_surface([2.4, 1.0, 0.72], [3.6, 1.9, 0.75], faces="zZ"), FURN)
    s.add("stub", _box_surface([4.78, 3.48, 0.0], [4.84, 3.54, 0.9], faces="xyXY", step=0.01), COL, top2=FURN)
    xyz, labels, iid, scores, part = s.arrays(0)

    def run(raw):
        ctx = Context(xyz, labels, NAMES, scores=scores, instance_id=iid, instances=[], levels=levels_from_planes(PLANES))
        out, _, report = run_chain(ctx, parse_cleanup(raw), steps=["structure_gates"])
        return out, report

    guarded, report = run(None)
    assert _share(part, s, "pillar", guarded, COL) == 1.0
    assert report["pillar_points"] == int(s.mask(part, "pillar").sum())
    assert _share(part, s, "stub", guarded, COL) == 0.0
    unguarded, _ = run({"guards": {"pillar": {"enabled": False}}})
    assert _share(part, s, "pillar", unguarded, COL) < 0.5  # old behaviour: the hidden-foot pillar is lost
