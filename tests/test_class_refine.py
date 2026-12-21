# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class refinement rules (samcloud/engine/class_refine) on synthetic point clouds.

Scenes: shrub on the ground, tree with trunk and crown, roof with noise (and a green roof), facade/wall, indoor
room with floor objects, wall islands and an off-plane fragment (no double-thick walls), plus the product stage."""

from __future__ import annotations

import numpy as np
import pytest

from samcloud.engine.class_refine.config import RefineConfigError, load_settings, section_for
from samcloud.engine.class_refine.context import NEVER_CLASSIFIED_ID, RefineContext
from samcloud.engine.class_refine.metrics import quality_metrics, reference_geometry, wall_layers
from samcloud.engine.class_refine.rules import run_rules
from samcloud.engine.class_refine.stage import class_names, run_stage

OUT = class_names("outdoor")
IN = class_names("indoor")
GREEN = (60, 140, 50)
GREY = (128, 128, 128)
BROWN = (110, 80, 50)


def oid(name: str) -> int:
    return OUT.index(name)


def iid(name: str) -> int:
    return IN.index(name)


class Scene:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.xyz: list[np.ndarray] = []
        self.rgb: list[np.ndarray] = []
        self.cls: list[np.ndarray] = []

    def add(self, points: np.ndarray, label: int, colour=GREY, noise: float = 0.0) -> slice:
        start = sum(len(part) for part in self.xyz)
        points = np.asarray(points, dtype=np.float64)
        if noise:
            points = points + self.rng.normal(0, noise, points.shape)
        self.xyz.append(points)
        colours = np.tile(np.asarray(colour, np.int64), (len(points), 1)) + self.rng.integers(-6, 7, (len(points), 3))
        self.rgb.append(np.clip(colours, 0, 255).astype(np.uint8))
        self.cls.append(np.full(len(points), label, dtype=np.uint8))
        return slice(start, start + len(points))

    def plane(self, x0, x1, y0, y1, z, step, label, colour=GREY, noise=0.005) -> slice:
        xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        pts = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, z, dtype=np.float64)))
        return self.add(pts, label, colour, noise)

    def wall_xz(self, x0, x1, y, z0, z1, step, label, colour=GREY, noise=0.003) -> slice:
        xs, zs = np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step))
        pts = np.column_stack((xs.ravel(), np.full(xs.size, y, dtype=np.float64), zs.ravel()))
        return self.add(pts, label, colour, noise)

    def arrays(self):
        return np.vstack(self.xyz), np.vstack(self.rgb), np.concatenate(self.cls)


def section(class_set: str, **rules) -> dict:
    """The shipped section with every rule disabled except the ones given (name -> overrides or True)."""
    settings = load_settings()
    sec = section_for(settings, class_set)
    for name in list(sec["rules"]):
        sec["rules"][name] = {**sec["rules"][name], "enabled": False}
    for name, extra in rules.items():
        sec["rules"][name] = {**sec["rules"][name], "enabled": True, **(extra if isinstance(extra, dict) else {})}
    return sec


def refine(xyz, rgb, labels, names, class_set, sec, scores=None):
    ctx = RefineContext(xyz, rgb, labels, names, scores, sec, class_set)
    final, reports = run_rules(ctx)
    return final, {entry["rule"]: entry for entry in reports}, ctx


def ground_scene(scene: Scene, size: float = 20.0) -> slice:
    return scene.plane(0, size, 0, size, 0.0, 0.1, oid("ground"), (140, 120, 90))


def blob(rng, centre, radii, count) -> np.ndarray:
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    scale = rng.random(count) ** (1 / 3)
    return np.asarray(centre) + direction * scale[:, None] * np.asarray(radii)


# --------------------------------------------------------------------------- outdoor
def test_shrub_on_ground_becomes_low_vegetation_and_ground_stays():
    scene = Scene(1)
    ground = ground_scene(scene)
    pts = blob(scene.rng, (10, 10, 0.6), (0.9, 0.9, 0.6), 3000)
    pts = pts[pts[:, 2] > 0.05]
    shrub = scene.add(pts, oid("ground"), GREEN)
    xyz, rgb, labels = scene.arrays()
    final, reports, ctx = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", ground_lift=True))
    hag = xyz[shrub, 2]
    raised = hag >= 0.35
    assert np.mean(final[shrub][raised] == oid("low vegetation")) > 0.95
    assert np.mean(final[ground] == oid("ground")) > 0.999
    assert reports["ground_lift"]["to_vegetation"] > 0


def test_grey_pile_on_ground_follows_multi_view_evidence():
    scene = Scene(2)
    ground_scene(scene)
    pts = blob(scene.rng, (8, 8, 0.5), (0.7, 0.7, 0.5), 2000)
    pile = scene.add(pts[pts[:, 2] > 0.05], oid("ground"), GREY)
    xyz, rgb, labels = scene.arrays()
    scores = {"win1_class": labels.copy(), "win1_views": np.full(len(labels), 3, np.uint16),
              "win2_class": np.zeros(len(labels), np.uint8), "win2_views": np.zeros(len(labels), np.uint16)}
    scores["win2_class"][pile] = oid("construction material")
    scores["win2_views"][pile] = 2
    final, _, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", ground_lift=True), scores)
    raised = xyz[pile, 2] >= 0.35
    assert np.mean(final[pile][raised] == oid("construction material")) > 0.95


def test_tree_with_trunk_and_crown_is_split_cleanly():
    scene = Scene(3)
    ground = ground_scene(scene)
    zs = np.repeat(np.arange(0.05, 3.0, 0.03), 40)
    angle = scene.rng.random(len(zs)) * 2 * np.pi
    trunk_pts = np.column_stack((10 + 0.15 * np.cos(angle), 10 + 0.15 * np.sin(angle), zs))
    trunk = scene.add(trunk_pts, oid("tree"), BROWN, noise=0.005)
    crown_pts = blob(scene.rng, (10, 10, 5.0), (2.5, 2.5, 2.0), 20000)
    crown = scene.add(crown_pts, oid("tree"), GREEN)
    low_crown = crown_pts[:, 2] < 4.0
    labels_crown = np.where(low_crown, oid("low vegetation"), oid("tree")).astype(np.uint8)
    xyz, rgb, labels = scene.arrays()
    labels[crown] = labels_crown
    # a small shrub (1.2 m) the model called tree
    shrub_pts = blob(scene.rng, (4, 4, 0.6), (0.6, 0.6, 0.6), 1500)
    shrub_pts = shrub_pts[shrub_pts[:, 2] > 0.05]
    xyz = np.vstack((xyz, shrub_pts))
    rgb = np.vstack((rgb, np.tile(np.array(GREEN, np.uint8), (len(shrub_pts), 1))))
    labels = np.concatenate((labels, np.full(len(shrub_pts), oid("tree"), np.uint8)))
    shrub = slice(len(labels) - len(shrub_pts), len(labels))
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_split=True))
    assert np.mean(final[crown] == oid("tree")) > 0.98                       # crown is one tree
    mid_trunk = (xyz[trunk, 2] > 0.5) & (xyz[trunk, 2] < 2.0)
    assert np.mean(final[trunk][mid_trunk] == oid("tree trunk")) > 0.8       # trunk found
    assert np.mean(final[shrub] == oid("low vegetation")) > 0.98             # shrub is low vegetation
    assert np.all(final[ground] == oid("ground"))
    assert reports["vegetation_split"]["to_trunk"] > 0


def roof_scene(seed: int = 4):
    scene = Scene(seed)
    ground = ground_scene(scene, 30)
    roof = scene.plane(10, 20, 10, 20, 6.0, 0.1, oid("building"), (150, 70, 60))
    for y in (10.0, 20.0):
        scene.wall_xz(10, 20, y, 0.1, 6.0, 0.1, oid("building"))
    xyz, rgb, labels = scene.arrays()
    return scene, ground, roof, xyz, rgb, labels


def test_roof_with_noise_ground_patch_and_green_roof():
    _scene, ground, roof, xyz, rgb, labels = roof_scene()
    roof_idx = np.arange(roof.start, roof.stop)
    patch = roof_idx[(xyz[roof_idx, 0] < 13) & (xyz[roof_idx, 1] < 13)]     # gravel patch labelled ground
    green = roof_idx[(xyz[roof_idx, 0] > 17) & (xyz[roof_idx, 1] > 17)]     # green roof labelled low vegetation
    labels[patch] = oid("ground")
    labels[green] = oid("low vegetation")
    rgb[green] = GREEN
    sec = section("outdoor", roof=True)
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", sec)
    assert np.mean(final[patch] == oid("building")) > 0.98
    assert np.all(final[green] == oid("low vegetation"))                    # vegetation on a roof is kept
    # opt-in vegetation sources: still only non-green ones
    sec = section("outdoor", roof={"source_classes": ["ground", "low vegetation"]})
    final, _, _ = refine(xyz, rgb, labels, OUT, "outdoor", sec)
    assert np.all(final[green] == oid("low vegetation"))
    assert np.mean(final[ground] == oid("ground")) > 0.999                  # terrain untouched


def test_spikes_below_ground_and_isolated_points_become_unknown():
    _scene, ground, _roof, xyz, rgb, labels = roof_scene(5)
    spikes = np.array([[5.0, 5.0, -3.0], [6.0, 5.0, -2.5], [25.0, 25.0, 12.0]])
    xyz = np.vstack((xyz, spikes))
    rgb = np.vstack((rgb, np.full((3, 3), 128, np.uint8)))
    labels = np.concatenate((labels, np.full(3, oid("low vegetation"), np.uint8)))
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", spikes=True))
    assert np.all(final[-3:] == 0)
    assert reports["spikes"]["below_ground"] == 2
    assert np.mean(final[ground] == oid("ground")) > 0.999


def test_facade_fills_unknown_and_needs_evidence_for_objects():
    _scene, _ground, _roof, xyz, rgb, labels = roof_scene(6)
    wall = np.flatnonzero((np.abs(xyz[:, 1] - 10.0) < 0.05) & (xyz[:, 2] > 1.0) & (labels == oid("building")))
    hole = wall[(xyz[wall, 0] > 12) & (xyz[wall, 0] < 14) & (xyz[wall, 2] > 2) & (xyz[wall, 2] < 4)]
    sheet = wall[(xyz[wall, 0] > 16) & (xyz[wall, 0] < 18) & (xyz[wall, 2] > 2) & (xyz[wall, 2] < 4)]
    labels[hole] = 0
    labels[sheet] = oid("construction material")
    sec = section("outdoor", facade={"source_classes": ["unknown", "ground", "construction material"]})
    final, _, _ = refine(xyz, rgb, labels, OUT, "outdoor", sec)
    assert np.mean(final[hole] == oid("building")) > 0.95
    assert np.all(final[sheet] == oid("construction material"))             # no SAM evidence: object stays
    scores = {"win1_class": labels.copy(), "win1_views": np.full(len(labels), 2, np.uint16),
              "win2_class": np.zeros(len(labels), np.uint8), "win2_views": np.zeros(len(labels), np.uint16)}
    scores["win2_class"][sheet] = oid("building")
    scores["win2_views"][sheet] = 1
    final, _, _ = refine(xyz, rgb, labels, OUT, "outdoor", sec, scores)
    assert np.mean(final[sheet] == oid("building")) > 0.95


def test_small_island_joins_surrounding_class_but_thin_classes_are_protected():
    scene = Scene(7)
    ground = ground_scene(scene)
    xyz, rgb, labels = scene.arrays()
    idx = np.arange(ground.start, ground.stop)
    island = idx[(np.abs(xyz[idx, 0] - 5) < 0.15) & (np.abs(xyz[idx, 1] - 5) < 0.15)]
    pole = idx[(np.abs(xyz[idx, 0] - 15) < 0.15) & (np.abs(xyz[idx, 1] - 15) < 0.15)]
    labels[island] = oid("vehicle")
    labels[pole] = oid("utility pole")
    labels[idx[:5]] = NEVER_CLASSIFIED_ID
    final, _, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", islands=True))
    assert np.all(final[island] == oid("ground"))
    assert np.all(final[pole] == oid("utility pole"))
    assert np.all(final[idx[:5]] == NEVER_CLASSIFIED_ID)


def test_vegetation_on_terrain_is_on_by_default_and_works_when_enabled():
    # lawn / meadow is ground (maintainer decision 2026-12-08); details in tests/test_k16_lawn_ground.py
    assert section_for(load_settings(), "outdoor")["rules"]["vegetation_on_terrain"]["enabled"] is True
    scene = Scene(8)
    ground_scene(scene)
    bare = scene.plane(2, 6, 2, 6, 0.0, 0.1, oid("low vegetation"), (150, 120, 100), noise=0.002)
    xyz, rgb, labels = scene.arrays()
    final, _, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_on_terrain=True))
    assert np.mean(final[bare] == oid("ground")) > 0.95


# --------------------------------------------------------------------------- indoor
def room_scene(seed: int = 10):
    scene = Scene(seed)
    floor = scene.plane(0, 6, 0, 5, 0.0, 0.02, iid("floor"), (170, 150, 120), noise=0.002)
    walls = []
    for y in (0.0, 5.0):
        walls.append(scene.wall_xz(0, 6, y, 0.02, 2.5, 0.02, iid("wall"), noise=0.002))
    ceiling = scene.plane(0, 6, 0, 5, 2.5, 0.02, iid("ceiling"), noise=0.002)
    # table: top at 0.75 m labelled floor (wrong), legs furniture
    top = scene.plane(2, 3.2, 2, 2.8, 0.75, 0.02, iid("floor"), (90, 60, 40), noise=0.002)
    legs = []
    for x, y in ((2.05, 2.05), (3.15, 2.05), (2.05, 2.75), (3.15, 2.75)):
        zs = np.repeat(np.arange(0.02, 0.74, 0.01), 12)
        a = np.linspace(0, 2 * np.pi, len(zs))
        legs.append(scene.add(np.column_stack((x + 0.03 * np.cos(a), y + 0.03 * np.sin(a), zs)), iid("furniture")))
    xyz, rgb, labels = scene.arrays()
    return scene, floor, walls, ceiling, top, legs, xyz, rgb, labels


def test_indoor_floor_objects_join_the_furniture():
    _s, floor, _walls, _c, top, legs, xyz, rgb, labels = room_scene()
    final, reports, _ = refine(xyz, rgb, labels, IN, "indoor", section("indoor", floor_objects=True))
    assert np.mean(final[top] == iid("furniture")) > 0.95
    assert np.mean(final[floor] == iid("floor")) > 0.999


def test_indoor_wall_island_and_no_double_thick_walls():
    scene, _floor, walls, _c, _top, _legs, xyz, rgb, labels = room_scene(11)
    wall = np.arange(walls[0].start, walls[0].stop)
    on_wall = wall[(np.abs(xyz[wall, 0] - 4.0) < 0.06) & (np.abs(xyz[wall, 2] - 1.5) < 0.06)]
    labels[on_wall] = iid("furniture")                                       # island inside the wall plane
    # off-plane fragment 8 cm in front of the wall (a picture frame, a ghost layer)
    off = scene.rng.random((20, 3)) * [0.1, 0.0, 0.1] + [1.0, 0.08, 1.2]
    xyz = np.vstack((xyz, off))
    rgb = np.vstack((rgb, np.full((len(off), 3), 128, np.uint8)))
    labels = np.concatenate((labels, np.full(len(off), iid("furniture"), np.uint8)))
    sec = section("indoor", islands=True)
    final, reports, _ = refine(xyz, rgb, labels, IN, "indoor", sec)
    assert np.all(final[on_wall] == iid("wall"))
    assert not np.any(final[-len(off):] == iid("wall"))                      # never glued onto the wall
    before = wall_layers(xyz, labels, iid("wall"))
    after = wall_layers(xyz, final, iid("wall"))
    assert after["wall_multilayer_share"] <= before["wall_multilayer_share"]


def test_wall_layers_metric_sees_a_second_layer():
    scene = Scene(12)
    scene.wall_xz(0, 4, 0.0, 0, 2.5, 0.03, iid("wall"), noise=0.002)
    xyz, _, labels = scene.arrays()
    single = wall_layers(xyz, labels, iid("wall"))
    scene.wall_xz(0, 4, 0.08, 0, 2.5, 0.03, iid("wall"), noise=0.002)
    xyz2, _, labels2 = scene.arrays()
    double = wall_layers(xyz2, labels2, iid("wall"))
    assert single["wall_multilayer_share"] < 0.05
    assert double["wall_multilayer_share"] > 0.9


def test_indoor_orientation_rule_moves_flat_wall_points_at_floor_level():
    _s, floor, walls, _c, _t, _l, xyz, rgb, labels = room_scene(13)
    fidx = np.arange(floor.start, floor.stop)
    strip = fidx[(xyz[fidx, 1] > 0.2) & (xyz[fidx, 1] < 0.6)]
    labels[strip] = iid("wall")
    final, _, _ = refine(xyz, rgb, labels, IN, "indoor", section("indoor", orientation=True))
    assert np.mean(final[strip] == iid("floor")) > 0.9
    wall = np.arange(walls[1].start, walls[1].stop)
    assert np.mean(final[wall] == iid("wall")) > 0.999


# --------------------------------------------------------------------------- config, metrics, stage
def test_unknown_rule_name_is_rejected():
    with pytest.raises(RefineConfigError):
        section_for({"outdoor": {"enabled": True, "rules": {"no_such_rule": {"enabled": True}}}}, "outdoor")


def test_shipped_defaults():
    settings = load_settings()
    outdoor, indoor = section_for(settings, "outdoor"), section_for(settings, "indoor")
    assert outdoor["enabled"] and indoor["enabled"]
    assert outdoor["mode"] == indoor["mode"] == "apply"


def test_metrics_reward_the_shrub_fix():
    scene = Scene(14)
    ground_scene(scene)
    pts = blob(scene.rng, (10, 10, 0.6), (0.9, 0.9, 0.6), 3000)
    scene.add(pts[pts[:, 2] > 0.05], oid("ground"), GREEN)
    xyz, rgb, labels = scene.arrays()
    final, _, ctx = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", ground_lift=True))
    reference = reference_geometry(ctx)
    before = quality_metrics(xyz, labels, OUT, "outdoor", reference)
    after = quality_metrics(xyz, final, OUT, "outdoor", reference)
    assert after["terrain_above_0_3m_share"] < before["terrain_above_0_3m_share"]
    assert after["height_plausible_share"] >= before["height_plausible_share"]


def test_stage_rewrites_product_and_keeps_rows(tmp_path):
    from samcloud.engine.profiles.cloud_io import read_cloud, write_cloud

    scene = Scene(15)
    ground_scene(scene, 12)
    pts = blob(scene.rng, (6, 6, 0.6), (0.9, 0.9, 0.6), 3000)
    scene.add(pts[pts[:, 2] > 0.05], oid("ground"), GREEN)
    xyz, rgb, labels = scene.arrays()
    labels[:3] = NEVER_CLASSIFIED_ID
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
             ("scalar_class", "u1"), ("instance_id", "u4")]
    vertex = np.zeros(len(xyz), dtype=dtype)
    for k, axis in enumerate("xyz"):
        vertex[axis] = xyz[:, k]
    for k, channel in enumerate(("red", "green", "blue")):
        vertex[channel] = rgb[:, k]
    vertex["scalar_class"] = labels
    vertex["instance_id"] = np.arange(len(xyz))
    path = tmp_path / "classified.ply"
    write_cloud(path, vertex)
    scores = tmp_path / "classified_scores.npz"
    np.savez(scores, top1_class=labels.copy(), top1_conf=np.ones(len(labels), np.float16))
    audit = run_stage(path, scores, "outdoor", _settings_with("outdoor", mode="audit"), tmp_path, log=None)
    assert audit["would_change_points"] > 0
    assert np.array_equal(read_cloud(path)["scalar_class"], labels)          # audit leaves the product as it is
    report = run_stage(path, scores, "outdoor", _settings_with("outdoor"), tmp_path, log=None)
    after = read_cloud(path)
    assert len(after) == len(vertex) and report["changed_points"] > 0
    assert np.array_equal(after["instance_id"], vertex["instance_id"])       # other properties untouched
    assert np.all(after["scalar_class"][:3] == NEVER_CLASSIFIED_ID)
    with np.load(scores) as data:
        assert np.array_equal(data["top1_class"], after["scalar_class"])
    assert (tmp_path / "class_refine_report.json").is_file()


def test_disabled_section_returns_none(tmp_path):
    assert run_stage(tmp_path / "missing.ply", None, "indoor", _settings_with("indoor", enabled=False), None,
                     log=None) is None


def _settings_with(class_set: str, **values) -> dict:
    settings = load_settings()
    settings[class_set] = {**settings[class_set], **values}
    return settings


def test_pipeline_stage_skips_non_georeferenced_outdoor_and_runs_indoor(tmp_path):
    from types import SimpleNamespace

    from samcloud.engine import pipeline
    from samcloud.engine.profiles.cloud_io import read_cloud, write_cloud

    recorded = []
    summary = SimpleNamespace(settings={}, record_stage=lambda *a: recorded.append(a[0]))
    args = SimpleNamespace(class_set="outdoor", classes_json=None, classification_engine="sam3")
    missing = tmp_path / "classified.ply"
    pipeline._class_refine_stage(args, tmp_path / "scores.npz", missing, summary, tmp_path, georeferenced=False)
    assert summary.settings == {}  # no product: nothing happens
    _s, _floor, _walls, _c, top, _legs, xyz, rgb, labels = room_scene(16)
    vertex = np.zeros(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
                                       ("blue", "u1"), ("scalar_class", "u1")])
    for k, axis in enumerate("xyz"):
        vertex[axis] = xyz[:, k]
    for k, channel in enumerate(("red", "green", "blue")):
        vertex[channel] = rgb[:, k]
    vertex["scalar_class"] = labels
    write_cloud(missing, vertex)
    pipeline._class_refine_stage(args, tmp_path / "scores.npz", missing, summary, tmp_path, georeferenced=False)
    assert summary.settings["class_refine"]["skipped"] == "not georeferenced"
    assert [r["rule"] for r in summary.settings["class_refine"]["rules"] if r["enabled"]] == ["road_markings"]
    args.class_set = "indoor"
    summary.settings = {"units_per_metre": {"units_per_metre": 1.0}}
    pipeline._class_refine_stage(args, tmp_path / "scores.npz", missing, summary, tmp_path)
    assert recorded == ["Class refinement"]
    assert summary.settings["class_refine"]["changed_points"] > 0
    after = read_cloud(missing)["scalar_class"]
    assert np.mean(after[top] == iid("furniture")) > 0.95
