# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class-profile framework: schema, checks, segments, reassignment, hooks and CLI (synthetic data)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from plyfile import PlyData, PlyElement

from samcloud.engine.profiles.checks import CHECKS, CheckResult, register_check, run_check
from samcloud.engine.profiles.cli import main as cli_main
from samcloud.engine.profiles.engine import apply_profiles, filter_rows
from samcloud.engine.profiles.features import FeatureContext, SegmentFeatures, rgb_to_hsv, rgb_to_lab
from samcloud.engine.profiles.hooks import run_indoor_stage, run_outdoor_stage
from samcloud.engine.profiles.schema import (
    DEFAULT_PROFILES_PATH,
    ProfileError,
    class_entries,
    load_profiles,
    parse_profiles,
    parse_section,
)
from samcloud.engine.profiles.segments import (
    build_segments,
    component_segments,
    from_groups,
    id_segments,
    map_ids_by_nearest,
    point_segments,
    voxel_component_labels,
)

INDOOR = class_entries("indoor")
OUTDOOR = class_entries("outdoor")
WALL, CEILING, FLOOR, DOOR, WINDOW, FURNITURE = 2, 3, 4, 5, 6, 17


def _section(raw: dict, class_set: str = "indoor"):
    return parse_section(class_set, {"enabled": True, **raw}, INDOOR if class_set == "indoor" else OUTDOOR)


def _features(xyz, labels, class_id, *, groups=None, scores=None, rgb=None, height_refs=None, settings=None,
              class_set="indoor", fine_terms=None, fine_labels=None):
    """SegmentFeatures for all points of ``class_id`` (one segment per group label)."""
    labels = np.asarray(labels, dtype=np.uint8)
    names = INDOOR if class_set == "indoor" else OUTDOOR
    ctx = FeatureContext(np.asarray(xyz, dtype=np.float32), labels, names, rgb=rgb, scores=scores,
                         height_refs=height_refs, settings={"neighbour_voxel_m": 0.1, "floor_cell_m": 1.0,
                                                            **(settings or {})},
                         class_set=class_set, fine_terms=fine_terms, fine_labels=fine_labels)
    indices = np.flatnonzero(labels == class_id)
    group_ids = np.zeros(len(indices), np.int64) if groups is None else np.asarray(groups)[indices]
    return SegmentFeatures(ctx, from_groups(indices, group_ids, 1), class_id)


def _plate(center, size, normal_axis, n, rng, noise=0.002):
    """Points on an axis-aligned rectangle (normal along ``normal_axis``)."""
    points = rng.uniform(-0.5, 0.5, (n, 3)) * np.asarray(size, float)
    points[:, normal_axis] = rng.normal(0, noise, n)
    return points + np.asarray(center, float)


# --------------------------------------------------------------------------- schema


def test_shipped_profiles_are_valid_and_neutral():
    sections = load_profiles(DEFAULT_PROFILES_PATH)
    for class_set, entries in (("indoor", INDOOR), ("outdoor", OUTDOOR)):
        section = sections[class_set]
        assert not section.enabled and not section.has_work
        assert len(section.classes) == len(entries)  # every class has a placeholder
        assert all(not profile.enabled and not profile.checks for profile in section.classes.values())
        assert not section.stage_enabled("before_superpoint" if class_set == "indoor" else "before_majority")


def test_missing_profile_file_means_disabled(tmp_path):
    sections = load_profiles(tmp_path / "missing.yml")
    assert not sections["indoor"].enabled and not sections["outdoor"].enabled


@pytest.mark.parametrize("raw, message", [
    ({"classes": {"wall": {"enabled": True, "checks": [{"name": "no_such_check"}]}}}, "unknown check"),
    ({"classes": {"wall": {"checks": [{"name": "planarity", "params": {"minimum": 1}}]}}}, "unknown key"),
    ({"classes": {"wall": {"enabled": True, "colour": 1}}}, "unknown key"),
    ({"classes": {"no such class": {}}}, "Unknown class name"),
    ({"classes": {"wall": {"on_fail": ["teleport"]}}}, "unknown on_fail action"),
    ({"classes": {"wall": {"on_fail": [{"neighbour": {"radius": 1}}]}}}, "unknown key"),
    ({"classes": {"wall": {"checks": [{"name": "orientation", "params": {"surface": "diagonal"}}]}}}, "not in"),
    ({"classes": {"wall": {"checks": [{"name": "colour", "params": {"space": "lab", "channel": "h", "min": 1}}]}}},
     "does not belong"),
    ({"classes": {"wall": {"checks": [{"name": "touch", "params": {"classes": ["nope"]}}]}}}, "Unknown class name"),
    ({"classes": {"wall": {"checks": ["planarity", "planarity"]}}}, "duplicate check id"),
    ({"conflicts": [{"specific": "railing", "generic": "railing", "ratio": 0.5}]}, "two different"),
    ({"conflicts": [{"specific": "railing", "generic": "wall", "ratio": 1.5}]}, "ratio"),
    ({"segment_source": "voxel"}, "segment_source"),
    ({"whatever": 1}, "unknown key"),
])
def test_schema_rejects_invalid_entries(raw, message):
    with pytest.raises(ProfileError, match=message):
        parse_section("indoor", raw, INDOOR)


def test_schema_resolves_first_tokens_aliases_and_defaults():
    section = parse_section("outdoor", {
        "classes": {"overhead power line": {"enabled": True, "checks": [
            {"name": "touch", "params": {"classes": ["kerb", "Road"]}}], "on_fail": ["top2", {"neighbour": {"min_share": 0.2}}]}},
        "conflicts": [{"specific": "curb", "generic": "road", "ratio": 0.4}],
    }, OUTDOOR)
    profile = section.classes[14]
    assert profile.name == "power line" and profile.active and profile.segment_source is None
    assert profile.checks[0].params["classes"] == ["curb", "road"]
    assert [a.action for a in profile.on_fail] == ["top2", "neighbour"]
    assert profile.on_fail[0].params == {"min_share": 0.3} and profile.on_fail[1].params["min_share"] == 0.2
    assert section.conflicts[0].evidence == ("top2", "win")
    assert not section.enabled  # sections stay off until switched on
    assert section.settings["component_voxel_m"] == 0.5 and section.settings["before_majority"] is True


def test_documented_example_entry_parses():
    example = yaml.safe_load("""
indoor:
  enabled: true
  classes:
    window:
      enabled: true
      segment_source: instance
      priority: 10
      require: all
      checks:
        - {name: min_points, params: {min: 30}}
        - {name: host_plane_return, params: {host_classes: [wall], max_offset_m: 0.03, min_host_share: 0.5}}
        - {name: min_view_ratio, params: {min_ratio: 0.3, stat: median}}
      on_fail: [host, top2, {neighbour: {min_share: 0.2}}, {delete_if_isolated: {radius_m: 0.2, max_points: 50}}, unknown]
      fine_terms:
        skylight: {mode: replace, checks: [{name: height_band, params: {reference: local_ceiling, stat: min, max: 0.3}}]}
  conflicts:
    - {specific: railing, generic: wall, ratio: 0.4, evidence: [top2, win], min_points: 20, require_profile: true}
""")
    sections = parse_profiles(example)
    window = sections["indoor"].classes[WINDOW]
    assert window.active and window.priority == 10 and "skylight" in window.fine_terms
    assert sections["indoor"].has_work and sections["indoor"].stage_enabled("before_superpoint")
    assert not sections["indoor"].stage_enabled("after_superpoint")


def test_new_checks_register_with_a_decorator():
    name = "test_only_count_parity"
    if name not in CHECKS:
        @register_check(name, odd=True)
        def parity(seg, cls, params):
            return CheckResult((seg.get("count") % 2 == 1) == bool(params["odd"]), seg.get("count"), name)
    section = _section({"classes": {"wall": {"enabled": True, "checks": [{"name": name}]}}})
    assert section.classes[WALL].active


# --------------------------------------------------------------------------- checks


def test_min_points_orientation_extent_and_shape_checks():
    rng = np.random.default_rng(0)
    floor_plate = _plate((0, 0, 0), (2.0, 1.0, 0), 2, 400, rng)
    wall_plate = _plate((5, 0, 1), (2.0, 0, 1.0), 1, 300, rng)
    pole = np.column_stack((rng.normal(9, 0.01, 200), rng.normal(0, 0.01, 200), rng.uniform(0, 3, 200)))
    xyz = np.vstack((floor_plate, wall_plate, pole))
    labels = np.full(len(xyz), WALL)
    groups = np.repeat([0, 1, 2], [400, 300, 200])
    sf = _features(xyz, labels, WALL, groups=groups)
    assert run_check("min_points", sf, WALL, {"min": 250}).passed.tolist() == [True, True, False]
    assert run_check("orientation", sf, WALL, {"surface": "horizontal", "max_angle_deg": 5}).passed.tolist()[:2] == [True, False]
    assert run_check("orientation", sf, WALL, {"surface": "vertical", "max_angle_deg": 5}).passed.tolist()[:2] == [False, True]
    assert run_check("orientation", sf, WALL, {"axis": "vertical", "max_angle_deg": 5}).passed.tolist()[2]
    extent = run_check("extent", sf, WALL, {"min_length": 1.5, "max_thickness": 0.05})
    assert extent.passed.tolist() == [True, True, False]
    assert abs(sf.get("length")[0] - 2.0) < 0.1 and abs(sf.get("width")[0] - 1.0) < 0.1
    assert abs(sf.get("height")[2] - 3.0) < 0.05 and abs(sf.get("footprint")[0] - 2.0) < 0.25
    assert run_check("planarity", sf, WALL, {"min": 0.2}).passed.tolist() == [True, True, False]  # 2 x 1 m: (l2 - l3) / l1 = 0.25
    assert run_check("linearity", sf, WALL, {"min": 0.8}).passed.tolist() == [False, False, True]
    assert run_check("scatter", sf, WALL, {"max": 0.01}).passed.all()


def test_degenerate_segments_pass_geometric_checks():
    xyz = np.array([[0, 0, 0], [1, 1, 1]], float)
    sf = _features(xyz, [WALL, WALL], WALL, groups=[0, 1])
    assert run_check("orientation", sf, WALL, {"surface": "vertical"}).passed.all()
    assert run_check("planarity", sf, WALL, {"min": 0.9}).passed.all()


def test_height_band_relative_to_local_floor_ceiling_and_ground():
    rng = np.random.default_rng(1)
    floor = _plate((2, 2, 0.0), (4, 4, 0), 2, 3000, rng)
    floor[:, 2] += np.where(floor[:, 0] > 2, 0.5, 0.0)  # raised floor on one side (local, not global)
    ceiling = _plate((2, 2, 2.6), (4, 4, 0), 2, 3000, rng)
    low_left = rng.normal([1, 2, 0.2], 0.02, (50, 3))
    low_right = rng.normal([3, 2, 0.7], 0.02, (50, 3))
    xyz = np.vstack((floor, ceiling, low_left, low_right))
    labels = np.concatenate((np.full(3000, FLOOR), np.full(3000, CEILING), np.full(100, FURNITURE)))
    groups = np.concatenate((np.zeros(6000, int), np.repeat([0, 1], 50)))
    sf = _features(xyz, labels, FURNITURE, groups=groups)
    above = run_check("height_band", sf, FURNITURE, {"reference": "local_floor", "stat": "min", "max": 0.3})
    assert above.passed.tolist() == [True, True]
    assert np.allclose(above.score, [0.15, 0.15], atol=0.06)
    below_ceiling = run_check("height_band", sf, FURNITURE, {"reference": "local_ceiling", "stat": "max", "min": 2.2})
    assert below_ceiling.passed.tolist() == [True, False]
    ground = np.full(len(xyz), 5.0)
    sf2 = _features(xyz, labels, FURNITURE, groups=groups, height_refs={"ground": ground})
    assert not run_check("height_band", sf2, FURNITURE, {"reference": "ground", "stat": "mean", "max": 4}).passed.any()


def test_support_touch_allowed_neighbours_and_host_plane_return():
    rng = np.random.default_rng(2)
    wall = _plate((0, 0, 1.25), (0, 4, 2.5), 0, 20000, rng)
    floor = _plate((1.5, 0, 0), (3, 4, 0), 2, 12000, rng)
    picture = _plate((0, 0.5, 1.5), (0, 0.6, 0.4), 0, 600, rng)  # flat patch inside the wall plane
    box = rng.uniform([0.5, -1.4, 0.0], [1.1, -0.8, 0.8], (1500, 3))  # stands on the floor, away from the wall
    xyz = np.vstack((wall, floor, picture, box))
    in_picture = (np.abs(wall[:, 1] - 0.5) < 0.3) & (np.abs(wall[:, 2] - 1.5) < 0.2)
    wall_keep = ~in_picture
    xyz = np.vstack((wall[wall_keep], floor, picture, box))
    labels = np.concatenate((np.full(wall_keep.sum(), WALL), np.full(len(floor), FLOOR),
                             np.full(len(picture), WINDOW), np.full(len(box), WINDOW)))
    groups = np.concatenate((np.zeros(wall_keep.sum() + len(floor), int), np.zeros(len(picture), int),
                             np.ones(len(box), int)))
    sf = _features(xyz, labels, WINDOW, groups=groups)
    support = run_check("support", sf, WINDOW, {"classes": ["floor"], "min_points": 10})
    assert support.passed.tolist() == [False, True]
    touch = run_check("touch", sf, WINDOW, {"classes": ["wall"], "min_share": 0.5})
    assert touch.passed.tolist() == [True, False]
    allowed = run_check("allowed_neighbours", sf, WINDOW, {"allowed": ["wall"], "max_foreign_share": 0.1})
    assert allowed.passed.tolist() == [True, False]
    forbidden = run_check("allowed_neighbours", sf, WINDOW, {"forbidden": ["floor"], "max_forbidden_share": 0.05})
    assert forbidden.passed.tolist() == [True, False]
    host = run_check("host_plane_return", sf, WINDOW, {"host_classes": ["wall"], "max_offset_m": 0.03,
                                                         "min_host_share": 0.5})
    assert host.passed.tolist() == [False, True]


def test_view_ratio_confidence_and_missing_evidence():
    xyz = np.random.default_rng(3).normal(0, 0.05, (6, 3))
    labels = np.full(6, DOOR)
    groups = np.array([0, 0, 0, 1, 1, 1])
    scores = {
        "seen_valid": np.array([10, 10, 0, 10, 10, 10], np.uint16),
        "win1_class": np.array([DOOR, DOOR, DOOR, WALL, WALL, WALL], np.uint8),
        "win1_views": np.array([8, 6, 9, 9, 9, 9], np.uint16),
        "win2_class": np.array([WALL, WALL, WALL, DOOR, DOOR, 0], np.uint8),
        "win2_views": np.array([2, 4, 1, 1, 2, 0], np.uint16),
        "win3_class": np.zeros(6, np.uint8), "win3_views": np.zeros(6, np.uint16),
        "top1_conf": np.array([0.9, 0.8, 0.7, 0.2, 0.3, 0.4], np.float16),
    }
    sf = _features(xyz, labels, DOOR, groups=groups, scores=scores)
    ratio = run_check("min_view_ratio", sf, DOOR, {"min_ratio": 0.5})
    assert ratio.passed.tolist() == [True, False]
    assert np.allclose(ratio.score, [0.7, 0.1])  # the unseen point (seen_valid 0) is ignored
    assert run_check("min_view_ratio", sf, WALL, {"min_ratio": 0.5}).passed.tolist() == [False, True]
    assert run_check("confidence", sf, DOOR, {"min": 0.5}).passed.tolist() == [True, False]
    bare = _features(xyz, labels, DOOR, groups=groups)
    assert run_check("min_view_ratio", bare, DOOR, {"min_ratio": 0.99}).passed.all()
    assert any("evidence columns" in message for message in bare.ctx.messages)


def test_colour_checks_hsv_lab_and_ring_contrast():
    assert np.allclose(rgb_to_lab(np.array([[255, 255, 255]], np.uint8)), [[100, 0, 0]], atol=0.05)
    assert np.allclose(rgb_to_hsv(np.array([[255, 0, 0], [0, 0, 255]], np.uint8))[:, 0], [0, 240])
    rng = np.random.default_rng(4)
    wall = _plate((0, 0, 1), (0, 2, 2), 0, 4000, rng)
    red = _plate((0, 0, 1), (0, 0.3, 0.3), 0, 300, rng) + [0.01, 0, 0]
    white = _plate((0, 0.7, 1.5), (0, 0.3, 0.3), 0, 300, rng) + [0.01, 0, 0]
    xyz = np.vstack((wall, red, white))
    rgb = np.vstack((np.full((4000, 3), 240), np.tile([200, 20, 20], (300, 1)), np.full((300, 3), 235))).astype(np.uint8)
    labels = np.concatenate((np.full(4000, WALL), np.full(600, DOOR)))
    groups = np.concatenate((np.zeros(4000, int), np.zeros(300, int), np.ones(300, int)))
    sf = _features(xyz, labels, DOOR, groups=groups, rgb=rgb)
    hue = run_check("colour", sf, DOOR, {"space": "hsv", "channel": "h", "min": 330, "max": 30})  # wraps through 0
    assert hue.passed.tolist() == [True, True]  # white has no hue (NaN) and passes
    saturation = run_check("colour", sf, DOOR, {"space": "hsv", "channel": "s", "min": 0.5})
    assert saturation.passed.tolist() == [True, False]
    lightness = run_check("colour", sf, DOOR, {"space": "lab", "channel": "L", "min": 80})
    assert lightness.passed.tolist() == [False, True]
    contrast = run_check("colour", sf, DOOR, {"min_delta_e": 20})
    assert contrast.passed.tolist() == [True, False]


# --------------------------------------------------------------------------- segments


def test_component_segments_are_deterministic_and_respect_connectivity():
    xyz = np.array([[0, 0, 0], [0.04, 0, 0], [1, 1, 1], [1.05, 1.05, 1.0], [5, 5, 5]], float)
    labels = voxel_component_labels(xyz, 0.05, 26)
    assert labels[0] == labels[1] and labels[2] == labels[3] and len(set(labels.tolist())) == 3
    assert len(set(voxel_component_labels(xyz[2:4], 0.05, 6).tolist())) == 2  # diagonal neighbours only with 26
    segs = component_segments(xyz, np.array([4, 0, 1, 2, 3]), 0.05)
    assert segs.S == 3 and segs.counts.tolist() == [2, 2, 1]
    assert segs.point_index.tolist() == [0, 1, 2, 3, 4]  # ordered by smallest point index
    again = component_segments(xyz, np.array([3, 2, 1, 0, 4]), 0.05)
    assert np.array_equal(again.segment_id, segs.segment_id)


def test_instance_superpoint_and_point_segments_with_fallback():
    xyz = np.array([[0, 0, 0], [0.01, 0, 0], [3, 0, 0], [3.01, 0, 0], [9, 9, 9]], float)
    ids = np.array([7, 7, 0, 0, 7])
    segs = id_segments(ids, np.arange(5), "instance", "component", xyz, 0.05)
    assert segs.S == 2 and segs.counts.tolist() == [3, 2]
    assert segs.source.tolist() == [2, 1]  # instance, component fallback
    by_point = id_segments(ids, np.arange(5), "superpoint", "point", xyz, 0.05)
    assert by_point.S == 3 and by_point.source.tolist() == [3, 0, 0]
    assert point_segments(np.array([3, 1])).S == 2
    notes = []
    fallback = build_segments("instance", np.arange(5), xyz, instances=None, voxel=0.05, note=notes.append)
    assert fallback.S == 3 and notes


def test_map_ids_by_nearest_respects_radius_and_class():
    source = np.array([[0, 0, 0], [1, 0, 0]], float)
    ids = map_ids_by_nearest(source, np.array([5, 6]), np.array([[0.01, 0, 0], [1.2, 0, 0], [1.01, 0, 0]]), 0.05,
                             np.array([2, 3]), np.array([2, 3, 4]))
    assert ids.tolist() == [5, 0, 0]


# --------------------------------------------------------------------------- engine


def _room(rng):
    """Wall, floor and a small window blob floating in the room plus a window patch on the wall."""
    wall = _plate((0, 0, 1.25), (0, 4, 2.5), 0, 20000, rng)
    floor = _plate((1.5, 0, 0), (3, 4, 0), 2, 12000, rng)
    patch = _plate((0.0, 0.5, 1.5), (0, 0.6, 0.4), 0, 600, rng)
    blob = rng.normal([2.0, -1.0, 1.2], 0.01, (12, 3))
    xyz = np.vstack((wall, floor, patch, blob)).astype(np.float32)
    labels = np.concatenate((np.full(len(wall), WALL), np.full(len(floor), FLOOR), np.full(len(patch), WINDOW),
                             np.full(len(blob), WINDOW))).astype(np.uint8)
    return xyz, labels


def test_disabled_and_neutral_profiles_return_identical_labels():
    xyz, labels = _room(np.random.default_rng(5))
    for raw in ({"enabled": False}, {"classes": {"wall": {"enabled": True}}}, {"classes": {"wall": {"checks": ["planarity"]}}}):
        section = parse_section("indoor", {"enabled": True, **raw} if "enabled" not in raw else raw, INDOOR)
        result = apply_profiles(xyz, labels, {"top1_class": labels.copy()}, None, section, "indoor", "apply")
        assert np.array_equal(result.labels, labels) and result.keep.all()
        assert result.report["changed_points"] == 0 and "skipped" in result.report


def test_reassignment_candidate_must_pass_its_own_profile():
    xyz, labels = _room(np.random.default_rng(6))
    base = {"window": {"enabled": True, "checks": [
        {"name": "host_plane_return", "params": {"host_classes": ["wall"], "min_host_share": 0.5}}],
        "on_fail": [{"host": {"classes": ["wall"]}}, "unknown"]}}
    accepting = _section({"classes": base})
    result = apply_profiles(xyz, labels, None, None, accepting, "indoor", "apply")
    patch = slice(32000, 32600)
    assert (result.labels[patch] == WALL).all()  # wall has no active profile: host accepted
    strict = _section({"classes": {**base, "wall": {"enabled": True, "checks": [
        {"name": "height_band", "params": {"reference": "local_floor", "stat": "min", "max": 0.3}}]}}})
    result = apply_profiles(xyz, labels, None, None, strict, "indoor", "apply")
    assert (result.labels[patch] == 0).all()  # a patch at 1.3 m cannot become a floor-reaching wall
    assert result.report["per_class"]["window"]["actions"]["unknown"]["points"] == 600


def test_audit_reports_without_changing_and_apply_deletes_isolated_segments():
    xyz, labels = _room(np.random.default_rng(7))
    section = _section({"classes": {"window": {"enabled": True, "checks": [{"name": "min_points", "params": {"min": 50}}],
                                               "on_fail": [{"delete_if_isolated": {"radius_m": 0.3, "max_points": 50}},
                                                           "unknown"]}}})
    scores = {"top1_class": labels.copy(), "top1_conf": np.ones(len(labels), np.float16)}
    audit = apply_profiles(xyz, labels, scores, None, section, "indoor", "audit")
    assert np.array_equal(audit.labels, labels) and audit.keep.all()
    assert audit.report["would_delete_points"] == 12 and audit.report["deleted_points"] == 0
    applied = apply_profiles(xyz, labels, scores, None, section, "indoor", "apply")
    assert applied.report["deleted_points"] == 12 and (~applied.keep).sum() == 12
    assert not applied.keep[-12:].any()
    assert applied.report["relabel_matrix"] == [{"from": "window", "to": "deleted", "points": 12}]
    kept = filter_rows({**applied.scores, "vocabulary": np.array(["a", "b"])}, applied.keep)
    assert all(len(v) == applied.keep.sum() for k, v in kept.items() if k != "vocabulary")
    assert kept["vocabulary"].tolist() == ["a", "b"]
    no_delete = apply_profiles(xyz, labels, scores, None, section, "indoor", "apply", allow_delete=False)
    assert no_delete.keep.all() and (no_delete.labels[-12:] == 0).all()
    assert no_delete.scores["top1_class"][-12:].tolist() == [0] * 12


def test_top2_neighbour_and_conflict_resolution():
    xyz, labels = _room(np.random.default_rng(8))
    top2 = np.zeros(len(labels), np.uint8)
    top2[32000:32600] = DOOR
    scores = {"top1_class": labels.copy(), "top2_class": top2}
    fail_all = {"enabled": True, "checks": [{"name": "min_points", "params": {"min": 10 ** 6}}]}
    section = _section({"classes": {"window": {**fail_all, "on_fail": ["top2", "neighbour", "unknown"]}}})
    result = apply_profiles(xyz, labels, scores, None, section, "indoor", "apply")
    assert (result.labels[32000:32600] == DOOR).all()  # top2 majority
    assert (result.labels[-12:] == 0).all()  # floating blob: no top2, no neighbours
    conflict = _section({"conflicts": [{"specific": "door", "generic": "window", "ratio": 0.8, "evidence": ["top2"]}]})
    result = apply_profiles(xyz, labels, scores, None, conflict, "indoor", "apply")
    assert (result.labels[32000:32600] == DOOR).all() and (result.labels[-12:] == WINDOW).all()
    assert result.report["conflicts"][0]["points"] == 600


def test_fine_term_sub_profiles_extend_or_replace():
    xyz, labels = _room(np.random.default_rng(9))
    fine = np.zeros(len(labels), np.int64)
    fine[32000:32600] = 2  # "skylight"
    section = _section({"classes": {"window": {"enabled": True, "checks": [{"name": "min_points", "params": {"min": 1}}],
                                               "on_fail": ["unknown"],
                                               "fine_terms": {"skylight": {"checks": [{"name": "height_band", "params": {
                                                   "reference": "local_floor", "stat": "min", "min": 2.0}}]}}}}})
    result = apply_profiles(xyz, labels, None, None, section, "indoor", "apply", fine_terms=fine,
                            fine_labels=["pane", "skylight"])
    assert (result.labels[32000:32600] == 0).all() and (result.labels[-12:] == WINDOW).all()
    assert "fine:skylight:height_band" in result.report["per_class"]["window"]["fail_reasons"]


def test_segments_table_and_all_features():
    xyz, labels = _room(np.random.default_rng(10))
    section = _section({})
    rgb = np.full((len(xyz), 3), 120, np.uint8)
    result = apply_profiles(xyz, labels, None, None, section, "indoor", "audit", rgb=rgb, compute_all_features=True,
                            return_segments=True)
    table = result.segments["window"]
    assert {"count", "planarity", "length", "height_min:local_floor", "lab_mean_0", "decision"} <= set(table)
    assert np.array_equal(result.labels, labels)


def test_outdoor_hook_keeps_point_count_and_freezes_unseen():
    rng = np.random.default_rng(11)
    ground = _plate((0, 0, 0), (20, 20, 0), 2, 5000, rng)
    floating = rng.normal([0, 0, 8], 0.05, (30, 3))
    xyz = np.vstack((ground, floating)).astype(np.float32)
    labels = np.concatenate((np.full(5000, 1), np.full(30, 1))).astype(np.uint8)
    frozen = np.zeros(len(labels), bool)
    frozen[:10] = True
    section = _section({"classes": {"ground": {"enabled": True, "checks": [
        {"name": "height_band", "params": {"reference": "ground", "stat": "min", "max": 1.0}}],
        "on_fail": [{"delete_if_isolated": {"radius_m": 1.0, "max_points": 100}}]}}}, "outdoor")
    hag = np.concatenate((np.zeros(5000), np.full(30, 8.0)))
    new, report = run_outdoor_stage("before_majority", section, xyz, labels, hag=hag, frozen=frozen)
    assert len(new) == len(labels) and (new[-30:] == 0).all() and (new[:5000] == 1).all()
    assert report["per_class"]["ground"]["actions"] == {"delete_as_unknown": {"segments": 1, "points": 30}}
    off, none = run_outdoor_stage("after_majority", section, xyz, labels, hag=hag)
    assert none is None and off is labels


# --------------------------------------------------------------------------- files


def _write_ply(path: Path, xyz, labels, extra: dict | None = None):
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
              ("scalar_class", "u1"), ("fine_term", "u1"), ("instance_id", "u4"), ("nx", "f4")]
    data = np.zeros(len(xyz), dtype=fields)
    data["x"], data["y"], data["z"] = np.asarray(xyz).T
    data["red"], data["green"], data["blue"] = 100, 150, 200
    data["scalar_class"] = labels
    data["fine_term"] = np.arange(len(xyz)) % 3
    data["instance_id"] = np.arange(len(xyz)) // 100
    data["nx"] = np.linspace(0, 1, len(xyz))
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(path))
    return data


def _profiles_file(tmp_path: Path, indoor: dict) -> Path:
    path = tmp_path / "profiles.yml"
    path.write_text(yaml.safe_dump({"version": 1, "indoor": indoor}), encoding="utf-8")
    return path


DELETE_BLOB = {"enabled": True, "classes": {"window": {"enabled": True, "checks": [
    {"name": "min_points", "params": {"min": 50}}], "on_fail": [{"delete_if_isolated": {"radius_m": 0.3, "max_points": 50}}]}}}


def test_cli_round_trip_preserves_ply_properties_and_writes_scores(tmp_path):
    xyz, labels = _room(np.random.default_rng(12))
    cloud = tmp_path / "classified.ply"
    original = _write_ply(cloud, xyz, labels)
    scores = tmp_path / "classified_scores.npz"
    np.savez(scores, top1_class=labels, top1_conf=np.ones(len(labels), np.float16),
             seen_valid=np.full(len(labels), 5, np.uint16), fine_labels=np.array(["x", "y"]))
    before = cloud.read_bytes()
    profiles = _profiles_file(tmp_path, DELETE_BLOB)
    out, report = tmp_path / "out" / "result.ply", tmp_path / "out" / "report.json"
    assert cli_main(["apply", "--cloud", str(cloud), "--scores", str(scores), "--class-set", "indoor",
                     "--profiles", str(profiles), "--out", str(out), "--report", str(report)]) == 0
    assert cloud.read_bytes() == before  # input untouched
    written = PlyData.read(str(out))["vertex"].data
    assert written.dtype.names == original.dtype.names and len(written) == len(original) - 12
    for name in ("x", "fine_term", "instance_id", "nx", "red"):
        assert np.array_equal(written[name], original[name][:-12])
    saved = np.load(out.with_name("result_scores.npz"))
    assert all(saved[name].ndim == 1 and len(saved[name]) == len(written) for name in ("top1_class", "top1_conf", "seen_valid"))
    assert saved["fine_labels"].tolist() == ["x", "y"]
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["deleted_points"] == 12 and data["mode"] == "apply"
    audit_out = tmp_path / "audit.ply"
    assert cli_main(["apply", "--cloud", str(cloud), "--scores", str(scores), "--class-set", "indoor",
                     "--profiles", str(profiles), "--out", str(audit_out), "--mode", "audit"]) == 0
    assert np.array_equal(PlyData.read(str(audit_out))["vertex"].data, original)


def test_cli_features_validate_and_checks(tmp_path, capsys):
    xyz, labels = _room(np.random.default_rng(13))
    cloud = tmp_path / "c.ply"
    _write_ply(cloud, xyz, labels)
    table = tmp_path / "segments.npz"
    assert cli_main(["features", "--cloud", str(cloud), "--class-set", "indoor", "--out", str(table)]) == 0
    assert "wall/planarity" in np.load(table).files
    assert cli_main(["validate"]) == 0 and cli_main(["checks"]) == 0
    assert "host_plane_return" in capsys.readouterr().out


def test_indoor_hook_is_off_by_default_and_keeps_npz_row_aligned(tmp_path):
    xyz, labels = _room(np.random.default_rng(14))
    cloud = tmp_path / "classified_raw.ply"
    original = _write_ply(cloud, xyz, labels)
    scores = tmp_path / "classified_scores.npz"
    n = len(labels)
    np.savez(scores, top1_class=labels, top2_class=np.zeros(n, np.uint8), view_count=np.ones(n, np.uint16),
             seen_count=np.ones(n, np.uint16), seen_valid=np.ones(n, np.uint16), win1_class=labels,
             win1_views=np.ones(n, np.uint16), suppressed=np.zeros(n, bool))
    before = (cloud.read_bytes(), scores.read_bytes())
    assert run_indoor_stage("before_superpoint", cloud, scores) is None  # shipped profiles: off
    assert (cloud.read_bytes(), scores.read_bytes()) == before
    profiles = _profiles_file(tmp_path, DELETE_BLOB)
    assert run_indoor_stage("after_superpoint", cloud, scores, profiles_path=profiles) is None  # stage flag off
    report = run_indoor_stage("before_superpoint", cloud, scores, profiles_path=profiles, report_dir=tmp_path / "rep")
    assert report["deleted_points"] == 12 and report["scores_updated"]
    written = PlyData.read(str(cloud))["vertex"].data
    assert written.dtype.names == original.dtype.names and len(written) == n - 12
    with np.load(scores) as archive:
        assert all(archive[name].ndim == 1 and len(archive[name]) == n - 12 for name in archive.files)
    assert (tmp_path / "rep" / "class_profiles_before_superpoint.json").is_file()


def test_refine_classification_unchanged_without_profiles_and_hooked_with_them():
    from samcloud.engine.geometry.refine import class_name_mapping, load_class_profiles, refine_classification

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config" / "geometry.yml").read_text(encoding="utf-8"))
    id_to_name, name_to_id = class_name_mapping(root / "config" / "classes.json", "outdoor")
    rng = np.random.default_rng(15)
    ground = np.column_stack((rng.uniform(0, 30, 6000), rng.uniform(0, 30, 6000), rng.normal(0, 0.02, 6000)))
    tree = rng.normal([15, 15, 6], [1.5, 1.5, 1.0], (800, 3))
    xyz = np.vstack((ground, tree)).astype(np.float32)
    labels = np.concatenate((np.full(6000, name_to_id["ground"]), np.full(800, name_to_id["tree"]))).astype(np.uint8)
    labels[:5] = 255
    assert load_class_profiles(None, root / "config" / "classes.json", "outdoor") is None  # shipped: off
    plain, plain_summary = refine_classification(xyz, labels, config, id_to_name, name_to_id)
    again, summary = refine_classification(xyz, labels, config, id_to_name, name_to_id, class_profiles=None)
    assert np.array_equal(plain, again) and "class_profiles" not in summary
    section = _section({"classes": {"tree": {"enabled": True, "checks": [
        {"name": "height_band", "params": {"reference": "ground", "stat": "min", "min": 50.0}}],
        "on_fail": ["unknown"]}}}, "outdoor")
    hooked, hooked_summary = refine_classification(xyz, labels, config, id_to_name, name_to_id, class_profiles=section)
    assert (hooked[6000:] == 0).all() and (hooked[:5] == 255).all()
    assert hooked_summary["class_profiles"]["before_majority"]["per_class"]["tree"]["points_failed"] == 800
    assert np.array_equal(hooked[5:6000], plain[5:6000])


def test_surface_fusion_debug_stage_masks(tmp_path):
    pytest.importorskip("torch")
    from samcloud.colmap.surface_fusion import STAGE_MASKS_NAME, consolidate_classified_cloud
    from test_plane_fill import _views
    from test_surface_fusion import SETTINGS, _workspace

    views = _views()
    dense, ply, priors = _workspace(tmp_path, views, lambda depth, bias, view: depth * (1 + bias))
    report = consolidate_classified_cloud(dense, ply, views, priors.get, {**SETTINGS, "mode": "snap"})
    assert not (dense / STAGE_MASKS_NAME).exists() and "debug_stage_masks" not in report
    dense2, ply2, priors2 = _workspace(tmp_path / "debug", views, lambda depth, bias, view: depth * (1 + bias))
    report = consolidate_classified_cloud(dense2, ply2, views, priors2.get, {**SETTINGS, "mode": "snap"},
                                          debug_stage_masks=True)
    with np.load(dense2 / STAGE_MASKS_NAME) as archive:
        names = archive["stage_names"].tolist()
        assert names[:3] == ["phantom", "snap", "visibility"] and names[-2:] == ["coherence", "haze"]
        final = archive[f"{len(names) - 1:02d}_haze_indices"]
        assert len(final) == report["final_points"] and final.max() < len(archive["input_xyz"])
        assert len(archive["00_phantom_indices"]) == len(archive["input_labels"])


# --------------------------------------------------------------------------- horizontal_length, after_instances


def _pole_and_rail():
    """A 0.9 m vertical pole and a 1.2 m rail (0.9 m high balustrade plate) at yaw 20 deg, both railing."""
    rng = np.random.default_rng(3)
    pole = np.column_stack([rng.uniform(-0.02, 0.02, 400), rng.uniform(-0.02, 0.02, 400), rng.uniform(0, 0.9, 400)])
    t = np.radians(20)
    along, up = rng.uniform(-0.6, 0.6, 1500), rng.uniform(0, 0.9, 1500)
    rail = np.column_stack([3 + along * np.cos(t), 3 + along * np.sin(t), up])
    return np.vstack([pole, rail]).astype(np.float32), np.r_[np.zeros(400, int), np.ones(1500, int)]


def test_horizontal_length_measures_the_plan_extent():
    xyz, groups = _pole_and_rail()
    labels = np.full(len(xyz), 8, np.uint8)  # railing
    sf = _features(xyz, labels, 8, groups=groups)
    result = run_check("horizontal_length", sf, 8, {"min": 0.6})
    assert result.passed.tolist() == [False, True]
    assert result.score[0] < 0.1 and abs(result.score[1] - 1.2) < 0.05
    assert run_check("extent", sf, 8, {"min_length": 0.6}).passed.tolist() == [True, True]  # vertical axis counts


def test_after_instances_stage_flag_and_cleanup_section_are_accepted():
    section = parse_section("indoor", {"enabled": True, "after_instances": True,
                                       "classes": {"railing": {"enabled": True, "checks": [
                                           {"name": "horizontal_length", "params": {"min": 0.6}}]}}}, INDOOR)
    assert section.stage_enabled("after_instances") and section.stage_enabled("before_superpoint")
    assert not parse_section("indoor", {}, INDOOR).settings["after_instances"]
    with pytest.raises(ProfileError, match="unknown key"):
        parse_section("outdoor", {"after_instances": True}, OUTDOOR)
    sections = parse_profiles({"version": 1, "indoor_cleanup": {"enabled": True}})
    assert not sections["indoor"].enabled
    assert "horizontal_length" in CHECKS and CHECKS["horizontal_length"].params == {"min": None, "max": None}
