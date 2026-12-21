# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor cleanup chain (samcloud/engine/geometry/outdoor_cleanup) on small synthetic scenes.

Every step gets its own scene with the production parameters (``STEP_DEFAULTS``). Points carry noise and lie off
voxel / cell boundaries so no decision depends on an exact tie.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.engine.geometry import refine
from samcloud.engine.geometry.outdoor_cleanup import chain as chain_module
from samcloud.engine.geometry.outdoor_cleanup.common import CleanupError, StepContext
from samcloud.engine.geometry.outdoor_cleanup.config import (
    RECIPIENTS, STEP_DEFAULTS, effective_geometry_config, parse_cleanup,
)
from samcloud.engine.geometry.outdoor_cleanup.fences import run_carpet_strip, run_fence_corridor
from samcloud.engine.geometry.outdoor_cleanup.lawn import run_lawn_segments
from samcloud.engine.geometry.outdoor_cleanup.manhole import run_raised_manhole, run_terrain_manhole
from samcloud.engine.geometry.outdoor_cleanup.objects import run_ground_window, run_pole_gate, run_power_line_gate
from samcloud.engine.geometry.outdoor_cleanup.paving import run_paving_unify
from samcloud.engine.geometry.outdoor_cleanup.reassign import (
    run_majority_guard, run_reassign_unknown_pass, run_unknown_all, whitelist_table,
)
from samcloud.engine.geometry.outdoor_cleanup.terrain import compute_pave_rel, run_curb_pave_rel, run_terrace_fill
from samcloud.engine.geometry.rules import passes_for_class

ID_TO_NAME, NAME_TO_ID = refine.class_name_mapping(CONFIG_DIRECTORY / "classes.json", "outdoor")
C = NAME_TO_ID
SHIPPED = refine.load_config(CONFIG_DIRECTORY / "geometry.yml")  # chain on by default since 2026-11-28
# The tests compare "flag off" against "flag on" explicitly: GEOMETRY is the shipped file with the chain switched off.
GEOMETRY = copy.deepcopy(SHIPPED)
GEOMETRY["outdoor_cleanup"]["enabled"] = False
RNG_SEED = 11


def P(step: str) -> dict:
    return copy.deepcopy(STEP_DEFAULTS[step])


def _ctx(xyz, labels, features=None, scores=None, rgb=None, input_labels=None, snapshots=None, config=None):
    n = len(xyz)
    feats = {"hag": np.zeros(n, np.float32), "normal_z": np.ones(n), "planarity": np.full(n, 0.5),
             "second_class": np.full(n, np.nan)}
    feats.update(features or {})
    return StepContext(xyz=np.asarray(xyz, np.float32), rgb=rgb, labels=np.asarray(labels, np.uint8).copy(),
                       input_labels=np.asarray(labels if input_labels is None else input_labels, np.uint8),
                       features=feats, scores=scores, id_to_name=ID_TO_NAME, name_to_id=NAME_TO_ID,
                       config=config or GEOMETRY, frozen=np.zeros(n, bool), snapshots=snapshots or {})


def _plate(x0, x1, y0, y1, z, step, rng, noise=0.003):
    xs = np.arange(x0 + step * 0.37, x1, step)
    ys = np.arange(y0 + step * 0.41, y1, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    pts += rng.normal(0.0, noise, pts.shape)
    return pts


def _line(p0, p1, step, rng, noise=0.01):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = int(np.linalg.norm(p1 - p0) / step) + 1
    t = (np.arange(n) + 0.37) / n
    return p0 + t[:, None] * (p1 - p0) + rng.normal(0.0, noise, (n, 3))


# ----------------------------------------------------------------------------- configuration
def test_default_config_is_on_and_matches_the_decided_parameters():
    section = SHIPPED.get("outdoor_cleanup")
    assert section is not None and section["enabled"] is True
    cleanup = parse_cleanup(section)
    assert cleanup.enabled and all(cleanup.on(step) for step in STEP_DEFAULTS)
    assert cleanup.params("wall_protect")["lock_points"] == "all" and cleanup.params("wall_protect")["min_erosion_share"] == 0.5
    assert cleanup.params("paving_unify")["surface_merge"] is True and cleanup.params("paving_unify")["lam"] == 2.0
    assert not parse_cleanup(GEOMETRY["outdoor_cleanup"]).enabled
    assert chain_module.outdoor_cleanup_for(GEOMETRY, xyz=None) is None  # flag off: the chain is not built
    assert cleanup.params("lawn_segments")["chroma_min"] == 38
    assert cleanup.params("terrain_manhole")["area_min"] == 0.08 and cleanup.params("terrain_manhole")["disc_radius"] == 0.6
    assert cleanup.params("carpet_strip")["centre_half_width_m"] == 0.2
    assert cleanup.recipients["unknown_all"] == RECIPIENTS["unknown_all"] and "building" not in RECIPIENTS["unknown_all"]
    assert chain_module.outdoor_cleanup_for(GEOMETRY, xyz=None) is None


def test_unknown_keys_are_rejected():
    with pytest.raises(CleanupError):
        parse_cleanup({"enabled": True, "lawn_segment": {}})
    with pytest.raises(CleanupError):
        parse_cleanup({"terrain_manhole": {"disc_radus": 0.5}})
    with pytest.raises(CleanupError):
        parse_cleanup({"recipients": {"windows": []}})


def test_effective_config_adds_rule_keys_and_flat_roof_sources_only_when_on():
    off = parse_cleanup({"enabled": False})
    assert effective_geometry_config(GEOMETRY, off) is GEOMETRY
    on = parse_cleanup({"enabled": True})
    eff = effective_geometry_config(GEOMETRY, on)
    assert "steel structure" in eff["flat_roof"]["source_classes"] and eff["flat_roof"]["min_normal_z"] == 0.8
    assert eff["rules"]["fence"]["carpet_hag"] == 0.2 and eff["rules"]["curb"]["max_pave_rel"] == 0.25
    assert "carpet_hag" not in GEOMETRY["rules"]["fence"] and "steel structure" not in GEOMETRY["flat_roof"]["source_classes"]
    partly = parse_cleanup({"enabled": True, "flat_roof": False, "fence_carpet": {"enabled": False}})
    eff2 = effective_geometry_config(GEOMETRY, partly)
    assert eff2["flat_roof"] == GEOMETRY["flat_roof"] and "carpet_hag" not in eff2["rules"]["fence"]


# ----------------------------------------------------------------------------- rule keys
def test_fence_carpet_and_curb_pave_rel_rule_keys():
    n = 4
    features = {"hag": np.array([0.05, 1.1, 0.12, np.nan], np.float32), "normal_z": np.array([0.97, 0.96, 0.3, 0.98]),
                "planarity": np.array([0.6, 0.7, 0.6, 0.6]), "hls": np.full(n, np.nan)}
    base = {"max_hag": 3.0, "max_height_above_support": 3.0}
    assert passes_for_class("fence", features, {"fence": base}).tolist() == [True, True, True, True]
    carpet = passes_for_class("fence", features, {"fence": {**base, "carpet_hag": 0.2}})
    assert carpet.tolist() == [False, True, True, True]   # flat + low fails; vertical / tall / NaN hag stay
    curb = {"hag": np.array([0.1, 0.1, 0.1], np.float32), "adjacent_road_sidewalk": np.array([5, 5, 5]),
            "pave_rel": np.array([0.12, 0.31, np.nan], np.float32)}
    assert passes_for_class("curb", curb, {"curb": {"max_hag": 0.6}}).tolist() == [True, True, True]
    assert passes_for_class("curb", curb, {"curb": {"max_hag": 0.6, "max_pave_rel": 0.25}}).tolist() == [True, False, False]


def test_whitelist_restricts_reassignment_targets():
    table = whitelist_table(RECIPIENTS["reassign"], NAME_TO_ID, max(ID_TO_NAME) + 1)
    assert table[C["curb"], C["sidewalk"]] and not table[C["curb"], C["vehicle"]]
    assert table[C["tree"], C["vehicle"]]   # sources without a list are not restricted
    assert whitelist_table({}, NAME_TO_ID, 30) is None
    # second-best vehicle is plausible by its rule but not an allowed recipient of a curb point
    labels = np.array([C["curb"], C["curb"]], np.uint8)
    features = {"hag": np.array([0.2, 0.02], np.float32), "normal_z": np.array([0.2, 0.99]),
                "roughness": np.array([0.3, 0.01])}
    ok = refine._candidate_passes(np.array([C["vehicle"], C["sidewalk"]]), features, ID_TO_NAME, GEOMETRY["rules"],
                                  np.array([0, 1]), labels, allowed_targets=table)
    assert ok.tolist() == [False, True]
    ok_free = refine._candidate_passes(np.array([C["vehicle"], C["sidewalk"]]), features, ID_TO_NAME, GEOMETRY["rules"],
                                       np.array([0, 1]), labels)
    assert ok_free.tolist() == [True, True]


# ----------------------------------------------------------------------------- 1 lawn segments
def _lawn_scene():
    rng = np.random.default_rng(RNG_SEED)
    pts = _plate(0.0, 12.0, 0.0, 8.0, 0.0, 0.07, rng, noise=0.004)
    n = len(pts)
    pts[pts[:, 0] > 8.0, 2] += rng.normal(0.0, 0.026, int((pts[:, 0] > 8.0).sum()))   # meadow: a bit rough
    vivid = np.array([70, 150, 50])           # mowed lawn: chroma ~ 55
    dull = np.array([120, 135, 100])          # dry meadow: chroma ~ 20
    weedy = pts[:, 0] > 8.0
    rgb = np.where(weedy[:, None], dull, vivid) + rng.integers(-6, 7, (n, 3))
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    labels = np.full(n, C["ground"], np.uint8)
    speckle = rng.random(n) < 0.25            # salt-and-pepper low vegetation from SAM
    labels[speckle] = C["low vegetation"]
    hag = (pts[:, 2] + 0.02).astype(np.float32)
    return pts.astype(np.float32), rgb, labels, hag, speckle, weedy


def test_lawn_segments_force_mowed_lawn_and_leave_meadow_to_the_cell_rule():
    pts, rgb, labels, hag, speckle, weedy = _lawn_scene()
    out, report = run_lawn_segments(labels, pts, rgb, hag, NAME_TO_ID, GEOMETRY["surface"], P("lawn_segments"))
    assert report["segments"] >= 1 and report["chroma_gate_cells_blocked"] > 0
    lawn = ~weedy & (pts[:, 0] > 0.6) & (pts[:, 0] < 7.4) & (pts[:, 1] > 0.6) & (pts[:, 1] < 7.4)
    assert np.mean(out[lawn] == C["ground"]) > 0.99
    from samcloud.engine.geometry.surface import apply_surface_rule

    repo, _ = apply_surface_rule(labels, pts, rgb, hag, NAME_TO_ID, GEOMETRY["surface"])
    meadow = weedy & (pts[:, 0] > 9.0) & (pts[:, 1] > 0.6) & (pts[:, 1] < 7.4)
    # the colour gate blocks forcing: the meadow keeps the repo cell decision (rough + green = low vegetation)
    assert np.mean(out[meadow] == repo[meadow]) > 0.95 and np.mean(out[meadow] == C["low vegetation"]) > 0.6
    off = run_lawn_segments(labels, pts, rgb, hag, NAME_TO_ID, GEOMETRY["surface"], {**P("lawn_segments"), "chroma_min": 0})[0]
    assert np.mean(off[meadow] == C["ground"]) > 0.95   # without the gate the meadow would be forced to ground
    out2, _ = run_lawn_segments(labels, pts, rgb, hag, NAME_TO_ID, GEOMETRY["surface"], P("lawn_segments"))
    assert np.array_equal(out, out2)


# ----------------------------------------------------------------------------- 3a raised manhole
def test_raised_manhole_components_become_window_or_building():
    rng = np.random.default_rng(RNG_SEED)
    facade = _plate(0.0, 1.2, 0.0, 1.0, 0.0, 0.05, rng)[:, [0, 2, 1]] + (0.0, 3.07, 1.53)   # vertical, hag ~2
    roof = _plate(5.0, 6.0, 0.0, 1.0, 6.0, 0.05, rng)
    ground = _plate(10.0, 10.6, 0.0, 0.6, 0.0, 0.05, rng)
    xyz = np.vstack([facade, roof, ground])
    labels = np.full(len(xyz), C["manhole"], np.uint8)
    second = np.concatenate([np.where(rng.random(len(facade)) < 0.7, C["window"], C["building"]),
                             np.where(rng.random(len(roof)) < 0.2, C["window"], C["building"]),
                             np.full(len(ground), C["road"])]).astype(float)
    hag = np.concatenate([facade[:, 2], roof[:, 2], ground[:, 2] + 0.01]).astype(np.float32)
    ctx = _ctx(xyz, labels, {"hag": hag, "second_class": second})
    out = run_raised_manhole(ctx, P("raised_manhole"))
    nf, nr = len(facade), len(roof)
    assert set(out[:nf].tolist()) == {C["window"]}
    assert set(out[nf:nf + nr].tolist()) == {C["building"]}
    assert set(out[nf + nr:].tolist()) == {C["manhole"]}
    assert ctx.report["components_decided"] == 2


# ----------------------------------------------------------------------------- 3b relative pavement height
def test_pave_rel_is_height_above_the_lowest_pavement_nearby():
    rng = np.random.default_rng(RNG_SEED)
    road = _plate(0.0, 4.0, 0.0, 4.0, 0.0, 0.1, rng)
    curb_low = np.array([[4.17, 2.03, 0.12], [4.21, 1.07, 0.11]])
    wall_foot = np.array([[4.33, 3.01, 0.47]])
    far = np.array([[9.13, 9.07, 0.1]])
    xyz = np.vstack([road, curb_low, wall_foot, far]).astype(np.float32)
    labels = np.r_[np.full(len(road), C["road"]), [C["curb"]] * 4].astype(np.uint8)
    rel = compute_pave_rel(xyz, labels, [C["road"], C["sidewalk"]], 0.5, 1.0)
    assert np.all(np.abs(rel[-4:-2] - curb_low[:, 2]) < 0.02)
    assert rel[-2] > 0.4 and np.isnan(rel[-1])
    ctx = _ctx(xyz, labels)
    run_curb_pave_rel(ctx, P("curb_pave_rel"))
    assert "pave_rel" in ctx.features and ctx.report["curb_rel_above_max"] == 1 and ctx.report["curb_without_pavement"] == 1


# ----------------------------------------------------------------------------- 4w unknown pass / guard, 4w2
def test_unknown_pass_of_whitelisted_sources_and_unknown_all():
    rng = np.random.default_rng(RNG_SEED)
    sidewalk = _plate(0.0, 3.0, 0.0, 3.0, 0.0, 0.1, rng)
    building = _plate(3.3, 6.0, 0.0, 3.0, 0.0, 0.1, rng)[:, [0, 2, 1]] + (0.0, 1.03, 0.0)
    lost_curb = np.array([[1.51, 1.47, 0.08]])            # was curb, now unknown, inside the sidewalk
    lost_far = np.array([[20.3, 20.1, 0.05]])              # was curb, nothing nearby
    lost_building = np.array([[3.36, 1.01, 0.13]])         # was building in the input, now unknown, at the facade
    xyz = np.vstack([sidewalk, building, lost_curb, lost_far, lost_building])
    n_s, n_b = len(sidewalk), len(building)
    current = np.r_[np.full(n_s, C["sidewalk"]), np.full(n_b, C["building"]), [0, 0, 0]].astype(np.uint8)
    after_roof = current.copy()
    after_roof[-3:] = [C["curb"], C["curb"], C["building"]]
    ctx = _ctx(xyz, current, input_labels=after_roof, snapshots={"after_flat_roof": after_roof})
    out = run_reassign_unknown_pass(ctx, P("reassign_whitelist"), RECIPIENTS["reassign"])
    assert out[-3] == C["sidewalk"] and out[-2] == 0 and out[-1] == 0   # only whitelisted sources
    ctx2 = _ctx(xyz, out, input_labels=after_roof)
    out2 = run_unknown_all(ctx2, P("unknown_all"), RECIPIENTS["unknown_all"])
    assert out2[-2] == 0                       # nothing within 1.2 m
    assert out2[-1] == C["sidewalk"]           # building is no recipient: the facade does not take it back


def test_majority_guard_reverts_moves_outside_the_whitelist():
    xyz = np.array([[0.13, 0.21, 0.0], [1.17, 0.23, 0.0], [2.11, 0.19, 0.0]], np.float32)
    after_roof = np.array([C["curb"], C["curb"], C["tree"]], np.uint8)
    before = np.array([C["sidewalk"], C["curb"], C["tree"]], np.uint8)
    after_majority = np.array([C["vehicle"], C["road"], C["vehicle"]], np.uint8)
    ctx = _ctx(xyz, after_majority, snapshots={"after_flat_roof": after_roof, "before_majority_end": before})
    out = run_majority_guard(ctx, RECIPIENTS["reassign"])
    assert out.tolist() == [C["sidewalk"], C["road"], C["vehicle"]]


# ----------------------------------------------------------------------------- 6a ground window
def test_flat_ground_windows_go_to_recipients():
    rng = np.random.default_rng(RNG_SEED)
    road = _plate(0.0, 6.0, 0.0, 3.0, 0.0, 0.1, rng)
    win_a = _plate(1.0, 1.8, 1.0, 1.8, 0.01, 0.05, rng)    # top2 sidewalk (a recipient)
    win_b = _plate(4.0, 4.8, 1.0, 1.8, 0.01, 0.05, rng)    # top2 vehicle (no recipient) -> neighbours = road
    facade_win = _plate(0.0, 1.0, 0.0, 1.0, 0.0, 0.05, rng)[:, [0, 2, 1]] + (10.0, 2.0, 1.5)
    xyz = np.vstack([road, win_a, win_b, facade_win])
    n_r, n_a, n_b = len(road), len(win_a), len(win_b)
    labels = np.r_[np.full(n_r, C["road"]), np.full(n_a + n_b + len(facade_win), C["window"])].astype(np.uint8)
    top2 = np.r_[np.zeros(n_r), np.full(n_a, C["sidewalk"]), np.full(n_b, C["vehicle"]), np.full(len(facade_win), C["building"])]
    hag = xyz[:, 2].astype(np.float32)
    nz = np.r_[np.ones(n_r + n_a + n_b), np.zeros(len(facade_win))]
    ctx = _ctx(xyz, labels, {"hag": hag, "normal_z": nz}, scores={"top2_class": top2.astype(np.uint8)})
    out = run_ground_window(ctx, P("ground_window"), RECIPIENTS["ground_window"])
    assert set(out[n_r:n_r + n_a].tolist()) == {C["sidewalk"]}
    assert set(out[n_r + n_a:n_r + n_a + n_b].tolist()) == {C["road"]}
    assert set(out[n_r + n_a + n_b:].tolist()) == {C["window"]}


# ----------------------------------------------------------------------------- 6b terrain manhole
def test_terrain_manhole_keeps_covers_plates_and_discs():
    rng = np.random.default_rng(RNG_SEED)
    road = _plate(-3.0, 20.0, -3.0, 6.0, 0.0, 0.1, rng)
    cover = _plate(0.0, 0.62, 0.0, 0.61, 0.005, 0.03, rng)                        # compact cover: kept
    plate = _plate(4.0, 6.5, 0.0, 1.5, 0.005, 0.04, rng)                          # 2.5 x 1.5 m plate: kept whole
    blob_core = np.vstack([_plate(10.0, 10.9, 0.0, 0.9, 0.005, 0.02, rng),          # dense cover in a big smear
                           _plate(10.38, 10.52, 0.38, 0.52, 0.005, 0.008, rng)])
    blob_tail = np.vstack([_plate(10.0, 13.8, 2.0, 2.3, 0.005, 0.05, rng), _plate(13.5, 13.8, 0.0, 2.3, 0.005, 0.05, rng),
                           _plate(10.0, 10.3, 0.9, 2.3, 0.005, 0.05, rng)])
    xyz = np.vstack([road, cover, plate, blob_core, blob_tail])
    n_road = len(road)
    sizes = [len(cover), len(plate), len(blob_core), len(blob_tail)]
    labels = np.r_[np.full(n_road, C["road"]), np.full(sum(sizes), C["manhole"])].astype(np.uint8)
    # the road under the plate is labelled road where SAM missed the plate (fill_shape gives it to the plate)
    under_plate = (xyz[:, 0] > 4.2) & (xyz[:, 0] < 6.3) & (xyz[:, 1] > 0.2) & (xyz[:, 1] < 1.3) & (np.arange(len(xyz)) < n_road)
    rgb = np.full((len(xyz), 3), 120, np.int64) + rng.integers(-5, 6, (len(xyz), 3))
    rgb = rgb.astype(np.uint8)
    hag = (xyz[:, 2] + 0.01).astype(np.float32)
    ctx = _ctx(xyz, labels, {"hag": hag, "normal_z": np.full(len(xyz), 0.99)}, rgb=rgb)
    out = run_terrain_manhole(ctx, P("terrain_manhole"), RECIPIENTS["terrain_manhole"])
    start = n_road
    s_cover = slice(start, start + sizes[0])
    s_plate = slice(s_cover.stop, s_cover.stop + sizes[1])
    s_core = slice(s_plate.stop, s_plate.stop + sizes[2])
    s_tail = slice(s_core.stop, s_core.stop + sizes[3])
    assert set(out[s_cover].tolist()) == {C["manhole"]}
    assert set(out[s_plate].tolist()) == {C["manhole"]}
    assert np.all(out[under_plate] == C["manhole"])
    core_xy = xyz[s_core, :2]
    near_centre = np.hypot(core_xy[:, 0] - 10.45, core_xy[:, 1] - 0.45) < 0.4
    assert np.all(out[s_core][near_centre] == C["manhole"])
    assert np.mean(out[s_tail] == C["road"]) > 0.9
    assert ctx.report["shape_kept"] == 1 and ctx.report["compact_disc"] == 1


# ----------------------------------------------------------------------------- 6c pole gate
def test_pole_gate_keeps_masts_and_attaches_fragments_near_unreassigned_points():
    rng = np.random.default_rng(RNG_SEED)
    mast = _line([2.03, 2.07, 0.0], [2.03, 2.07, 6.5], 0.02, rng, noise=0.03)
    bar = _line([10.0, 0.13, 2.0], [13.0, 0.13, 2.0], 0.02, rng, noise=0.02)      # lying pole: fails the angle
    xyz = np.vstack([mast, bar])
    labels = np.full(len(xyz), C["utility pole"], np.uint8)
    top2 = np.zeros(len(xyz), np.uint8)
    take = np.arange(len(xyz)) >= len(mast)
    take &= xyz[:, 0] < 11.5                                                      # first half of the bar: top2 building
    top2[take] = C["building"]
    hag = xyz[:, 2].astype(np.float32)
    ctx = _ctx(xyz, labels, {"hag": hag, "normal_z": np.zeros(len(xyz))}, scores={"top2_class": top2})
    out = run_pole_gate(ctx, P("pole_gate"), RECIPIENTS["pole_gate"])
    assert set(out[:len(mast)].tolist()) == {C["utility pole"]}
    bar_x = xyz[len(mast):, 0]
    bar_out = out[len(mast):]
    assert np.all(bar_out[bar_x >= 11.5] == C["utility pole"])                    # no fallback: stays
    assert np.all(bar_out[bar_x < 10.4] == C["building"])                         # moved, far from the rest
    assert np.all(bar_out[(bar_x > 10.6) & (bar_x < 11.5)] == C["utility pole"])  # moved, within 1 m: given back
    assert ctx.report["attach_restored"] > 0


# ----------------------------------------------------------------------------- 6d fence corridor
def test_fence_corridor_turns_thin_cm_along_fences_into_fence():
    rng = np.random.default_rng(RNG_SEED)
    posts = []
    for x in np.arange(0.31, 12.0, 0.08):
        for z in np.arange(0.27, 1.6, 0.1):
            posts.append([x, 0.03, z])
    fence = np.array(posts) + rng.normal(0.0, 0.01, (len(posts), 3))
    cm_strip = np.array([[x, 0.05, z] for x in np.arange(4.03, 6.0, 0.06) for z in np.arange(0.31, 1.4, 0.09)])
    cm_strip += rng.normal(0.0, 0.01, cm_strip.shape)
    cm_pile = np.array([[x, y, z] for x in np.arange(20.0, 22.5, 0.1) for y in np.arange(5.0, 7.5, 0.1)
                        for z in np.arange(0.3, 1.2, 0.15)]) + rng.normal(0.0, 0.01, (25 * 25 * 6, 3))
    xyz = np.vstack([fence, cm_strip, cm_pile])
    labels = np.r_[np.full(len(fence), C["fence"]), np.full(len(cm_strip) + len(cm_pile), C["construction material"])]
    labels = labels.astype(np.uint8)
    top2 = np.r_[np.zeros(len(fence)), np.full(len(cm_strip), C["fence"]), np.full(len(cm_pile), C["fence"])].astype(np.uint8)
    ctx = _ctx(xyz, labels, {"hag": xyz[:, 2].astype(np.float32), "normal_z": np.zeros(len(xyz))},
               scores={"top2_class": top2})
    out = run_fence_corridor(ctx, P("fence_corridor"))
    s = slice(len(fence), len(fence) + len(cm_strip))
    assert np.all(out[s] == C["fence"])
    assert np.all(out[len(fence) + len(cm_strip):] == C["construction material"])
    assert ctx.report["accepted"] == 1


# ----------------------------------------------------------------------------- 6d2 carpet strip
def test_carpet_strip_restores_only_the_centre_line_of_thin_bands():
    rng = np.random.default_rng(RNG_SEED)
    band = _plate(0.0, 9.0, 0.0, 1.2, 0.0, 0.05, rng)          # 1.2 m wide strip under a mesh fence
    patio = _plate(20.0, 26.0, 0.0, 5.0, 0.0, 0.1, rng)        # wide carpet
    xyz = np.vstack([band, patio])
    afr = np.full(len(xyz), C["fence"], np.uint8)
    now = np.full(len(xyz), C["ground"], np.uint8)
    feats = {"hag": (xyz[:, 2] + 0.03).astype(np.float32), "normal_z": np.full(len(xyz), 0.99),
             "planarity": np.full(len(xyz), 0.7)}
    ctx = _ctx(xyz, now, feats, snapshots={"after_flat_roof": afr})
    out = run_carpet_strip(ctx, P("carpet_strip"))
    nb = len(band)
    centre = np.abs(band[:, 1] - 0.6) < 0.1
    edge = np.abs(band[:, 1] - 0.6) > 0.45
    inner = (band[:, 0] > 1.0) & (band[:, 0] < 8.0)
    assert np.all(out[:nb][centre & inner] == C["fence"])
    assert np.all(out[:nb][edge] == C["ground"])
    assert np.all(out[nb:] == C["ground"])


# ----------------------------------------------------------------------------- 6e power-line gate
def test_power_line_gate_keeps_spans_and_removes_facade_items():
    rng = np.random.default_rng(RNG_SEED)
    span = _line([0.0, 0.13, 8.0], [30.0, 0.13, 8.4], 0.05, rng, noise=0.02)
    facade = _plate(40.0, 44.0, 0.0, 6.0, 0.0, 0.1, rng)[:, [0, 2, 1]] + (0.0, 5.03, 0.0)
    on_facade = _line([41.0, 4.85, 3.0], [42.5, 4.85, 3.1], 0.03, rng, noise=0.01)
    xyz = np.vstack([span, facade, on_facade])
    labels = np.r_[np.full(len(span), C["power line"]), np.full(len(facade), C["building"]),
                   np.full(len(on_facade), C["power line"])].astype(np.uint8)
    top2 = np.r_[np.zeros(len(span) + len(facade)), np.full(len(on_facade), C["building"])].astype(np.uint8)
    hag = xyz[:, 2].astype(np.float32)
    ctx = _ctx(xyz, labels, {"hag": hag, "normal_z": np.zeros(len(xyz))}, scores={"top2_class": top2})
    out = run_power_line_gate(ctx, P("power_line_gate"))
    assert np.all(out[:len(span)] == C["power line"])
    assert np.all(out[-len(on_facade):] == C["building"])
    assert ctx.report["kept_components"] == 1


# ----------------------------------------------------------------------------- 9 terrace fill
def test_terrace_fill_consolidates_a_raised_slab_next_to_a_building():
    rng = np.random.default_rng(RNG_SEED)
    terrain = np.vstack([_plate(-6.0, 0.0, -4.0, 8.0, 0.0, 0.2, rng), _plate(0.0, 10.0, -4.0, 0.0, 0.0, 0.2, rng),
                         _plate(0.0, 10.0, 6.0, 8.0, 0.0, 0.2, rng)])
    slab = _plate(0.0, 2.5, 0.0, 6.0, 0.62, 0.1, rng)
    wall = _plate(4.0, 10.0, 0.0, 6.0, 0.0, 0.2, rng)
    wall = np.column_stack([np.full(len(wall), 2.63), wall[:, 1], (wall[:, 0] - 4.0) * 0.5 + 0.03])
    xyz = np.vstack([terrain, slab, wall])
    labels = np.r_[np.full(len(terrain), C["ground"]), np.full(len(slab), C["sidewalk"]),
                   np.full(len(wall), C["building"])].astype(np.uint8)
    on_slab = rng.random(len(slab)) < 0.2
    labels[len(terrain):len(terrain) + len(slab)][on_slab] = C["ground"]   # ground speckles on the slab
    nz = np.r_[np.ones(len(terrain) + len(slab)), np.zeros(len(wall))]
    ctx = _ctx(xyz, labels, {"normal_z": nz})
    out = run_terrace_fill(ctx, P("terrace_fill"))
    s = slice(len(terrain), len(terrain) + len(slab))
    assert ctx.report["terrace_count"] == 1
    assert np.all(out[s] == C["sidewalk"])
    assert np.all(out[:len(terrain)] == C["ground"])


# ----------------------------------------------------------------------------- refinement integration
def _scene_for_refine(seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    ground = _plate(0.0, 30.0, 0.0, 20.0, 0.0, 0.15, rng, noise=0.01)
    road = _plate(30.0, 40.0, 0.0, 20.0, 0.0, 0.2, rng, noise=0.005)
    roof = _plate(5.0, 12.0, 5.0, 12.0, 6.0, 0.1, rng, noise=0.005)
    pole = _line([20.03, 10.07, 0.0], [20.03, 10.07, 7.0], 0.05, rng, noise=0.02)
    manhole = _plate(35.0, 35.6, 10.0, 10.6, 0.01, 0.05, rng)
    xyz = np.vstack([ground, road, roof, pole, manhole]).astype(np.float32)
    labels = np.r_[np.where(rng.random(len(ground)) < 0.2, C["low vegetation"], C["ground"]),
                   np.full(len(road), C["road"]), np.where(rng.random(len(roof)) < 0.5, C["steel structure"], C["building"]),
                   np.full(len(pole), C["utility pole"]), np.full(len(manhole), C["manhole"])].astype(np.uint8)
    labels[::97] = refine.NEVER_CLASSIFIED_ID
    rgb = np.clip(np.where((labels == C["ground"])[:, None], [70, 150, 50], [128, 128, 128]) + rng.integers(-5, 6, (len(xyz), 3)), 0, 255)
    n = len(xyz)
    top2 = rng.choice([C["ground"], C["road"], C["building"]], n).astype(np.uint8)
    scores = {"top1_class": labels.copy(), "top1_conf": np.full(n, 0.6, np.float32), "top2_class": top2,
              "top2_conf": np.full(n, 0.3, np.float32), "view_count": np.full(n, 5, np.uint16)}
    return xyz, rgb.astype(np.uint8), labels, scores


def test_refinement_flag_off_is_unchanged_and_flag_on_runs_every_step():
    xyz, rgb, labels, scores = _scene_for_refine()
    base, summary0 = refine.refine_classification(xyz, labels, GEOMETRY, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb,
                                                  outdoor_cleanup=False)
    default, summary1 = refine.refine_classification(xyz, labels, GEOMETRY, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb)
    assert np.array_equal(base, default) and "outdoor_cleanup" not in summary1
    on_config = copy.deepcopy(GEOMETRY)
    on_config["outdoor_cleanup"]["enabled"] = True
    on, summary = refine.refine_classification(xyz, labels, on_config, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb)
    report = summary["outdoor_cleanup"]
    assert all(report["steps_enabled"].values())
    assert not [s for s in report["steps"] if "error" in s], report["steps"]
    names = [s["step"] for s in report["steps"]]
    assert names[:3] == ["lawn_segments", "raised_manhole", "curb_pave_rel"] and names[-2:] == ["terrace_fill", "paving_unify"]
    assert on.shape == labels.shape and on.dtype == labels.dtype
    unseen = labels == refine.NEVER_CLASSIFIED_ID
    assert np.all(on[unseen] == refine.NEVER_CLASSIFIED_ID)
    roof = (xyz[:, 2] > 5.0) & (xyz[:, 0] < 13.0)
    assert np.mean(on[roof] == C["building"]) > np.mean(base[roof] == C["building"])   # steel roof -> building
    again, _ = refine.refine_classification(xyz, labels, on_config, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb)
    assert np.array_equal(on, again)
    forced, _ = refine.refine_classification(xyz, labels, GEOMETRY, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb,
                                             outdoor_cleanup=True)
    assert np.array_equal(on, forced)


def test_failing_step_is_logged_and_discarded(monkeypatch):
    xyz, rgb, labels, scores = _scene_for_refine()
    on_config = copy.deepcopy(GEOMETRY)
    on_config["outdoor_cleanup"] = {"enabled": True}

    def broken(ctx, p, recipients):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(chain_module, "run_pole_gate", broken)
    on, summary = refine.refine_classification(xyz, labels, on_config, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb)
    steps = {s["step"]: s for s in summary["outdoor_cleanup"]["steps"]}
    assert "synthetic failure" in steps["pole_gate"]["error"] and steps["pole_gate"]["changed_points"] == 0
    assert "error" not in steps["terrace_fill"]


# ----------------------------------------------------------------------------- standalone CLI
def _write_ply(path: Path, data: np.ndarray, gz: bool = False) -> None:
    from plyfile import PlyData, PlyElement

    target = path.with_suffix("") if gz else path
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(target))
    if gz:
        path.write_bytes(gzip.compress(target.read_bytes()))


def test_cli_refines_a_finished_project_without_touching_it(tmp_path):
    xyz, rgb, labels, scores = _scene_for_refine(seed=5)
    classified = tmp_path / "proj" / "products" / "classified"
    classified.mkdir(parents=True)
    raw = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                                    ("scalar_class", "u1")])
    raw["x"], raw["y"], raw["z"] = xyz.T
    raw["red"], raw["green"], raw["blue"] = rgb.T
    raw["scalar_class"] = labels
    _write_ply(classified / "classified_raw.ply.gz", raw, gz=True)
    buffer = __import__("io").BytesIO()
    np.savez(buffer, **scores)
    (classified / "classified_scores.npz.gz").write_bytes(gzip.compress(buffer.getvalue()))
    keep = np.ones(len(xyz), bool)
    keep[3::50] = False                                   # the pipeline dropped a few points after the refinement
    order = np.argsort(xyz[keep][:, 0], kind="stable")    # and stores them in another order
    product = np.empty(int(keep.sum()), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
                                               ("blue", "u1"), ("scalar_class", "u1"), ("instance_id", "i4")])
    for name in ("x", "y", "z", "red", "green", "blue", "scalar_class"):
        product[name] = raw[name][keep][order]
    product["instance_id"] = np.arange(len(product)) % 7
    _write_ply(classified / "classified.ply", product)
    before = {p.name: p.read_bytes() for p in classified.iterdir()}
    out_dir = tmp_path / "out"
    from samcloud.engine.geometry.outdoor_cleanup.cli import main, read_ply

    assert main(["--project", str(tmp_path / "proj"), "--out-dir", str(out_dir), "--config",
                 str(CONFIG_DIRECTORY / "geometry.yml")]) == 0
    assert {p.name: p.read_bytes() for p in classified.iterdir()} == before
    refined, _, _ = read_ply(out_dir / "classified_refined.ply")
    mapped, _, _ = read_ply(out_dir / "classified.ply")
    assert len(refined) == len(xyz) and len(mapped) == len(product)
    assert np.array_equal(mapped["instance_id"], product["instance_id"])
    assert np.array_equal(mapped["scalar_class"], refined["scalar_class"][keep][order])
    report = json.loads((out_dir / "outdoor_cleanup.json").read_text(encoding="utf-8"))
    assert report["product_mapping"]["max_distance_m"] == 0.0
    assert report["outdoor_cleanup"]["enabled"] and len(report["outdoor_cleanup"]["steps"]) >= 12
    direct, _ = refine.refine_classification(xyz, labels, GEOMETRY, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb,
                                             outdoor_cleanup=True)
    assert np.array_equal(refined["scalar_class"], direct)
    with pytest.raises(SystemExit):
        main(["--project", str(tmp_path / "proj"), "--out-dir", str(classified)])


# ----------------------------------------------------------------------------- 7a wall protection
def _wall_scene():
    rng = np.random.default_rng(RNG_SEED)
    road = _plate(0.0, 10.0, 0.0, 6.0, 0.0, 0.05, rng)
    xs = np.arange(1.03, 9.0, 0.1)
    zs = np.arange(0.031, 0.34, 0.1)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    faces = [np.column_stack([gx.ravel(), np.full(gx.size, y), gz.ravel()]) for y in (2.957, 3.093)]
    wall = np.vstack(faces) + rng.normal(0.0, 0.004, (2 * gx.size, 3))       # thin 0.14 m garden wall, 0.3 m tall
    flat = _plate(4.0, 5.0, 4.5, 5.5, 0.012, 0.1, rng)                        # flat patch wrongly labelled wall
    xyz = np.vstack([road, wall, flat]).astype(np.float32)
    labels = np.r_[np.full(len(road), C["road"]), np.full(len(wall) + len(flat), C["outdoor wall"])].astype(np.uint8)
    nz = np.r_[np.ones(len(road)), np.full(len(wall), 0.05), np.ones(len(flat))]
    return xyz, labels, nz, len(road), len(wall)


def test_wall_protection_keeps_real_wall_strips_through_the_majority():
    from samcloud.engine.geometry.outdoor_cleanup.walls import wall_locks
    from samcloud.engine.geometry.surface import neighbourhood_majority

    xyz, labels, nz, n_road, n_wall = _wall_scene()
    smoothing = GEOMETRY["smoothing"]
    kwargs = dict(voxel=smoothing["voxel_size"], iterations=smoothing["iterations"], own_max_share=smoothing["own_max_share"],
                  majority_min_share=smoothing["majority_min_share"], protected=(C["fence"], C["curb"]))
    plain = neighbourhood_majority(xyz, labels, max(ID_TO_NAME) + 1, **kwargs)
    wall = slice(n_road, n_road + n_wall)
    assert np.mean(plain[wall] == C["outdoor wall"]) < 0.5          # without protection the strip is smoothed away
    ctx = _ctx(xyz, labels, {"normal_z": nz})
    locks = wall_locks(ctx, P("wall_protect"))
    assert locks[wall].all() and not locks[:n_road].any()
    assert not locks[n_road + n_wall:].any()                         # the flat fake wall has no wall evidence
    assert ctx.report["locked_components"] == 1 and ctx.report["unlocked_components"] == 1
    kept = neighbourhood_majority(xyz, labels, max(ID_TO_NAME) + 1, locked=locks, **kwargs)
    assert np.all(kept[wall] == C["outdoor wall"])
    assert np.all(kept[:n_road] == C["road"])                        # no wall label bleeds into the road
    assert np.all(kept[n_road + n_wall:] == C["road"])               # the flat patch is still smoothed
    unlocked = neighbourhood_majority(xyz, labels, max(ID_TO_NAME) + 1, locked=np.zeros(len(xyz), bool), **kwargs)
    assert np.array_equal(unlocked, plain)                           # an empty lock changes nothing


def test_wall_protection_runs_only_with_the_chain():
    xyz, rgb, labels, scores = _scene_for_refine()
    on_config = copy.deepcopy(GEOMETRY)
    on_config["outdoor_cleanup"]["enabled"] = True
    _, summary = refine.refine_classification(xyz, labels, on_config, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb)
    steps = [s["step"] for s in summary["outdoor_cleanup"]["steps"]]
    assert "wall_protect" in steps and steps.index("wall_protect") < steps.index("neighbourhood_majority")
    off_wall = copy.deepcopy(on_config)
    off_wall["outdoor_cleanup"]["wall_protect"] = {"enabled": False}
    _, summary2 = refine.refine_classification(xyz, labels, off_wall, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb)
    assert "wall_protect" not in [s["step"] for s in summary2["outdoor_cleanup"]["steps"]]


def test_wall_protection_leaves_the_fringe_of_large_walls_to_the_majority():
    from samcloud.engine.geometry.outdoor_cleanup.walls import wall_locks
    from samcloud.engine.geometry.surface import neighbourhood_majority

    rng = np.random.default_rng(RNG_SEED + 1)
    road = _plate(0.0, 10.0, 0.0, 6.0, 0.0, 0.05, rng)
    xs = np.arange(1.02, 9.0, 0.05)
    zs = np.arange(0.026, 2.5, 0.05)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    body = np.vstack([np.column_stack([gx.ravel(), np.full(gx.size, y), gz.ravel()]) for y in (2.953, 3.247)])
    body += rng.normal(0.0, 0.004, body.shape)                                # dense 2.5 m wall: survives the majority
    fringe = np.column_stack([np.arange(1.13, 9.0, 0.21), np.full(38, 3.52), np.full(38, 0.06)])[:38]
    fringe += rng.normal(0.0, 0.004, fringe.shape)                            # stray wall points on the road beside it
    xyz = np.vstack([road, body, fringe]).astype(np.float32)
    labels = np.r_[np.full(len(road), C["road"]), np.full(len(body) + len(fringe), C["outdoor wall"])].astype(np.uint8)
    nz = np.r_[np.ones(len(road)), np.full(len(body), 0.03), np.full(len(fringe), 0.2)]
    ctx = _ctx(xyz, labels, {"normal_z": nz})
    locks = wall_locks(ctx, P("wall_protect"))
    assert not locks.any() and ctx.report["locked_components"] == 0  # not endangered as a whole: no lock
    smoothing = GEOMETRY["smoothing"]
    out = neighbourhood_majority(xyz, labels, max(ID_TO_NAME) + 1, voxel=smoothing["voxel_size"], iterations=2,
                                 own_max_share=0.25, majority_min_share=0.6, protected=(), locked=locks)
    body_slice = slice(len(road), len(road) + len(body))
    assert np.mean(out[body_slice] == C["outdoor wall"]) > 0.99


# ----------------------------------------------------------------------------- 10 paving unification
def _paving_scores(labels, rng, conf_top1=0.5, conf_top2=0.4):
    """SAM evidence that follows the (noisy) labels weakly: top1 = label, top2 = the other paving class."""
    n = len(labels)
    other = np.where(labels == C["road"], C["sidewalk"], C["road"]).astype(np.uint8)
    return {"top1_class": labels.astype(np.uint8).copy(), "top1_conf": (conf_top1 + rng.normal(0, 0.02, n)).astype(np.float32),
            "top2_class": other, "top2_conf": (conf_top2 + rng.normal(0, 0.02, n)).astype(np.float32),
            "view_count": rng.integers(4, 9, n).astype(np.uint16)}


def _grey(n, level, rng, spread=6.0):
    return np.clip(level + rng.normal(0, spread, (n, 1)) + rng.normal(0, 1.0, (n, 3)), 0, 255).astype(np.uint8)


def test_paving_mixed_yard_becomes_one_class():
    rng = np.random.default_rng(RNG_SEED)
    yard = _plate(0.0, 16.0, 0.0, 12.0, 0.0, 0.12, rng, noise=0.004)
    share_side = 0.25 + 0.5 * (yard[:, 0] / 16.0)                     # half-half gradient across the yard
    labels = np.where(rng.random(len(yard)) < share_side, C["sidewalk"], C["road"]).astype(np.uint8)
    ctx = _ctx(yard, labels, scores=_paving_scores(labels, rng), rgb=_grey(len(yard), 120, rng))
    out = run_paving_unify(ctx, P("paving_unify"), RECIPIENTS["paving"])
    major = max(np.mean(out == C["road"]), np.mean(out == C["sidewalk"]))
    assert major > 0.97, major
    assert np.all(np.isin(out, [C["road"], C["sidewalk"]]))
    assert ctx.report["paved_points"] == len(yard)


def _kerb_scene(rng, strip_width=2.7, raised=0.12):
    road = _plate(0.0, 12.0, 0.0, 20.0, 0.0, 0.12, rng, noise=0.004)
    kerb = np.vstack([_line([12.06 + 0.05 * k, 0.03, 0.03 + raised * 0.5], [12.06 + 0.05 * k, 19.97, 0.03 + raised * 0.5],
                            0.05, rng, noise=0.01) for k in range(3)])
    walk = _plate(12.23, 12.23 + strip_width, 0.0, 20.0, raised, 0.12, rng, noise=0.004)
    return road, kerb, walk


def test_paving_curb_bounded_sidewalk_survives():
    rng = np.random.default_rng(RNG_SEED + 1)
    road, kerb, walk = _kerb_scene(rng)
    xyz = np.vstack([road, kerb, walk])
    labels = np.r_[np.where(rng.random(len(road)) < 0.15, C["sidewalk"], C["road"]), np.full(len(kerb), C["curb"]),
                   np.where(rng.random(len(walk)) < 0.2, C["road"], C["sidewalk"])].astype(np.uint8)
    ctx = _ctx(xyz, labels, scores=_paving_scores(labels, rng), rgb=_grey(len(xyz), 125, rng))
    out = run_paving_unify(ctx, P("paving_unify"), RECIPIENTS["paving"])
    r, k = len(road), len(kerb)
    assert np.mean(out[:r] == C["road"]) > 0.97
    assert np.mean(out[r + k:] == C["sidewalk"]) > 0.97
    assert np.all(out[r:r + k] == C["curb"])                          # the curb itself is never touched


def test_paving_thin_flush_strip_along_a_curb_survives():
    rng = np.random.default_rng(RNG_SEED + 2)
    road = _plate(0.0, 10.0, 0.0, 20.0, 0.0, 0.12, rng, noise=0.004)
    strip = _plate(10.03, 10.73, 0.0, 20.0, 0.0, 0.12, rng, noise=0.004)          # 0.7 m, flush with the road
    kerb = np.vstack([_line([10.79 + 0.05 * k, 0.03, 0.08], [10.79 + 0.05 * k, 19.97, 0.08], 0.05, rng) for k in range(3)])
    lawn = _plate(11.0, 13.0, 0.0, 20.0, 0.1, 0.15, rng, noise=0.01)
    xyz = np.vstack([road, strip, kerb, lawn])
    labels = np.r_[np.where(rng.random(len(road)) < 0.05, C["sidewalk"], C["road"]),
                   np.where(rng.random(len(strip)) < 0.15, C["road"], C["sidewalk"]),
                   np.full(len(kerb), C["curb"]), np.full(len(lawn), C["ground"])].astype(np.uint8)
    ctx = _ctx(xyz, labels, scores=_paving_scores(labels, rng, 0.45, 0.4), rgb=_grey(len(xyz), 125, rng))
    out = run_paving_unify(ctx, P("paving_unify"), RECIPIENTS["paving"])
    r, s = len(road), len(strip)
    assert np.mean(out[r:r + s] == C["sidewalk"]) > 0.9, np.mean(out[r:r + s] == C["sidewalk"])
    assert np.mean(out[:r] == C["road"]) > 0.97
    assert np.all(out[r + s:] == labels[r + s:])
    assert ctx.report["strips_locked"] >= 1


def test_paving_changes_only_the_recipient_pair_and_is_deterministic():
    rng = np.random.default_rng(RNG_SEED + 3)
    yard = _plate(0.0, 10.0, 0.0, 10.0, 0.0, 0.12, rng, noise=0.004)
    other = _plate(10.2, 14.0, 0.0, 10.0, 0.0, 0.12, rng, noise=0.004)
    xyz = np.vstack([yard, other])
    labels = np.r_[np.where(rng.random(len(yard)) < 0.4, C["sidewalk"], C["road"]),
                   rng.choice([C["ground"], C["manhole"]], len(other))].astype(np.uint8)
    ctx = _ctx(xyz, labels, scores=_paving_scores(labels, rng), rgb=_grey(len(xyz), 120, rng))
    ctx.frozen[::13] = True
    out = run_paving_unify(ctx, P("paving_unify"), RECIPIENTS["paving"])
    changed = out != labels
    assert changed.any()
    assert np.all(np.isin(labels[changed], [C["road"], C["sidewalk"]]))
    assert np.all(np.isin(out[changed], [C["road"], C["sidewalk"]]))
    assert not changed[ctx.frozen].any()
    again = run_paving_unify(_ctx(xyz, labels, scores=ctx.scores, rgb=ctx.rgb), P("paving_unify"), RECIPIENTS["paving"])
    ctx2 = _ctx(xyz, labels, scores=ctx.scores, rgb=ctx.rgb)
    ctx2.frozen[::13] = True
    assert np.array_equal(run_paving_unify(ctx2, P("paving_unify"), RECIPIENTS["paving"]), out)
    assert again.shape == out.shape
    no_scores = run_paving_unify(_ctx(xyz, labels, rgb=None), P("paving_unify"), RECIPIENTS["paving"])
    assert np.all(np.isin(no_scores[no_scores != labels], [C["road"], C["sidewalk"]]))
    with pytest.raises(CleanupError):
        run_paving_unify(_ctx(xyz, labels), P("paving_unify"), ["road"])


def test_paving_step_is_last_and_configurable():
    assert chain_module.STEP_ORDER[-1] == "paving_unify"
    cleanup = parse_cleanup(GEOMETRY["outdoor_cleanup"])
    assert cleanup.recipients["paving"] == ["road", "sidewalk"]
    assert cleanup.params("paving_unify")["lam"] == 2.0 and not cleanup.on("paving_unify")
    assert parse_cleanup({"enabled": True}).on("paving_unify")
    assert not parse_cleanup({"enabled": True, "paving_unify": False}).on("paving_unify")
    with pytest.raises(CleanupError):
        parse_cleanup({"paving_unify": {"lamda": 1.0}})


def _two_half_yard(rng, with_vehicles):
    """One continuous flat asphalt yard; left half confidently road, right half confidently sidewalk."""
    yard = _plate(0.0, 24.0, 0.0, 14.0, 0.0, 0.12, rng, noise=0.004)
    labels = np.where(yard[:, 0] < 12.0 + rng.normal(0, 0.05, len(yard)), C["road"], C["sidewalk"]).astype(np.uint8)
    parts = [yard]
    extra = []
    if with_vehicles:
        car = _plate(16.13, 20.37, 4.11, 6.07, 1.2, 0.1, rng, noise=0.05)      # a parked car on the right half
        parts.append(car)
        extra = [np.full(len(car), C["vehicle"], np.uint8)]
    xyz = np.vstack(parts)
    labels = np.concatenate([labels, *extra])
    scores = _paving_scores(labels, rng, 0.85, 0.08)
    return xyz, labels, scores, len(yard)


@pytest.mark.parametrize("with_vehicles", [True, False])
def test_paving_open_border_segments_merge_into_one_class(with_vehicles):
    rng = np.random.default_rng(RNG_SEED + 5)
    xyz, labels, scores, n_yard = _two_half_yard(rng, with_vehicles)
    rgb = _grey(len(xyz), 120, rng)
    off = P("paving_unify")
    off["surface_merge"] = False
    cut_only = run_paving_unify(_ctx(xyz, labels, scores=scores, rgb=rgb), off, RECIPIENTS["paving"])
    assert 0.3 < np.mean(cut_only[:n_yard] == C["road"]) < 0.7        # strong evidence: the cut keeps both halves
    ctx = _ctx(xyz, labels, scores=scores, rgb=rgb)
    out = run_paving_unify(ctx, P("paving_unify"), RECIPIENTS["paving"])
    yard = out[:n_yard]
    major = max(np.mean(yard == C["road"]), np.mean(yard == C["sidewalk"]))
    assert major > 0.98, major
    assert ctx.report["surfaces_merged"] == 1
    if with_vehicles:                                                    # wide and parked on -> road
        assert np.mean(yard == C["road"]) > 0.98
        assert ctx.report["surface_rules"]["vehicles"] == 1
    assert np.all(out[n_yard:] == labels[n_yard:])                       # the car stays a car


def test_paving_curb_bounded_sidewalk_with_a_driveway_gap_survives_the_surface_pass():
    rng = np.random.default_rng(RNG_SEED + 6)
    road = _plate(0.0, 12.0, 0.0, 24.0, 0.0, 0.12, rng, noise=0.004)
    kerb = np.vstack([np.vstack([_line([12.06 + 0.05 * k, y0, 0.07], [12.06 + 0.05 * k, y1, 0.07], 0.05, rng, noise=0.01)
                                 for k in range(3)]) for y0, y1 in ((0.03, 10.0), (14.0, 23.97))])
    walk = _plate(12.23, 15.4, 0.0, 24.0, 0.12, 0.12, rng, noise=0.004)
    gap = (walk[:, 1] > 10.0) & (walk[:, 1] < 14.0)
    walk[gap, 2] = rng.normal(0.0, 0.004, int(gap.sum()))                 # lowered kerb: the driveway is flush
    car = _plate(3.13, 7.37, 4.11, 6.07, 1.2, 0.1, rng, noise=0.05)
    xyz = np.vstack([road, kerb, walk, car])
    labels = np.r_[np.full(len(road), C["road"]), np.full(len(kerb), C["curb"]), np.full(len(walk), C["sidewalk"]),
                   np.full(len(car), C["vehicle"])].astype(np.uint8)
    ctx = _ctx(xyz, labels, scores=_paving_scores(labels, rng, 0.85, 0.08), rgb=_grey(len(xyz), 125, rng))
    out = run_paving_unify(ctx, P("paving_unify"), RECIPIENTS["paving"])
    r, k = len(road), len(kerb)
    walk_out = out[r + k:r + k + len(walk)]
    assert np.mean(walk_out[~gap] == C["sidewalk"]) > 0.97
    assert np.mean(out[:r] == C["road"]) > 0.97
    assert ctx.report["surfaces_merged"] == 0


def test_paving_far_outlier_does_not_blow_up_the_grid():
    import time
    rng = np.random.default_rng(RNG_SEED + 7)
    yard = _plate(0.0, 16.0, 0.0, 12.0, 0.0, 0.12, rng, noise=0.004)
    share_side = 0.25 + 0.5 * (yard[:, 0] / 16.0)
    labels = np.where(rng.random(len(yard)) < share_side, C["sidewalk"], C["road"]).astype(np.uint8)
    rgb = _grey(len(yard), 120, rng)
    scores = _paving_scores(labels, rng)
    base = run_paving_unify(_ctx(yard, labels, scores=scores, rgb=rgb), P("paving_unify"), RECIPIENTS["paving"])
    far = np.array([[4000.37, 3000.41, 0.0], [np.nan, 5.0, 0.0]])          # 5 km away, and one non-finite point
    xyz = np.vstack([yard, far])
    lab2 = np.r_[labels, [C["road"], C["sidewalk"]]].astype(np.uint8)
    sc2 = {k: np.r_[v, v[:2]] for k, v in scores.items()}
    ctx = _ctx(xyz, lab2, scores=sc2, rgb=np.vstack([rgb, rgb[:2]]))
    clock = time.perf_counter()
    out = run_paving_unify(ctx, P("paving_unify"), RECIPIENTS["paving"])
    assert time.perf_counter() - clock < 5.0
    assert np.array_equal(out[:len(yard)], base)                           # the yard result does not change
    assert out[-2] == C["road"] and out[-1] == C["sidewalk"]               # lone point keeps its label, NaN untouched
    assert ctx.report["clusters"] == 2 and ctx.report["non_finite_points"] == 1


def test_chain_rejects_a_paving_step_that_leaves_its_recipients(monkeypatch):
    xyz, rgb, labels, scores = _scene_for_refine()
    on_config = copy.deepcopy(GEOMETRY)
    on_config["outdoor_cleanup"] = {"enabled": True}

    def rogue(ctx, p, recipients):
        out = ctx.labels.copy()
        out[ctx.labels == C["road"]] = C["building"]                       # outside road / sidewalk
        return out

    monkeypatch.setattr(chain_module, "run_paving_unify", rogue)
    out, summary = refine.refine_classification(xyz, labels, on_config, ID_TO_NAME, NAME_TO_ID, scores, rgb=rgb)
    steps = {s["step"]: s for s in summary["outdoor_cleanup"]["steps"]}
    assert "outside its recipients" in steps["paving_unify"]["error"] and steps["paving_unify"]["changed_points"] == 0
    assert not np.any((out == C["building"]) & (labels == C["road"]) & (xyz[:, 2] < 1.0))
