# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class refinement rules on synthetic scenes.

Covers the new R9 surface regions (ground / sidewalk per area with colour and height edges, foreign flat islands),
the stair rule R8 (flight from the detector, handrail as fence, no false stairs on flat ground or a ramp), the
shrub evidence of R1 ground_lift (hedge / raised planter, solid terrace kept, planter wall as outdoor wall),
the ``vegetation_as_ground`` quality metric and the rule order / shipped configuration.

The scenes are the ones from ``k10_probe/k13/syn_reference.py``: every rule is run alone through
``refine_arrays(..., rules=[...])`` so each assertion measures exactly one rule.
"""

from __future__ import annotations

import numpy as np

from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.metrics import (
    quality_metrics,
    reference_geometry,
    surface_metrics,
)
from samcloud.engine.class_refine.rules import INDOOR_RULES, OUTDOOR_RULES
from samcloud.engine.class_refine.stage import class_names, refine_arrays

NAMES = class_names("outdoor")
N = {name: index for index, name in enumerate(NAMES)}


def _run(xyz, rgb, labels, rules):
    """Run the given outdoor rules on fresh arrays; returns (labels, reports by rule name, context)."""
    section = section_for(load_settings(), "outdoor")
    final, reports, ctx = refine_arrays(
        np.asarray(xyz, dtype=np.float64),
        rgb,
        np.asarray(labels, dtype=np.uint8),
        NAMES,
        "outdoor",
        section,
        None,
        list(rules),
    )
    return final, {entry["rule"]: entry for entry in reports}, ctx


# --------------------------------------------------------------------------- scene builders
def _ground_sidewalk_mix(seed: int = 11):
    """20 x 20 m at z = 0, left half brown ground / right half grey sidewalk, 25 % labels flipped."""
    rng = np.random.default_rng(seed)
    n = 60_000
    xy = rng.uniform(0, 20, (n, 2))
    z = rng.normal(0, 0.01, n)
    right = xy[:, 0] > 10
    labels = np.where(right, N["sidewalk"], N["ground"])
    flip = rng.random(n) < 0.25
    labels[flip] = np.where(right[flip], N["ground"], N["sidewalk"])
    rgb = np.where(right[:, None], [170, 170, 170], [120, 90, 60]).astype(np.uint8)
    rgb = rgb + rng.integers(0, 10, (n, 3)).astype(np.uint8)
    return np.column_stack((xy, z)), rgb, labels.astype(np.uint8), right


def _height_step_scene(seed: int = 12):
    """Two areas with the same colour, split at x = 10 by a 0.15 m height step, 10 % labels flipped."""
    rng = np.random.default_rng(seed)
    n = 40_000
    xy = rng.uniform(0, 20, (n, 2))
    z = rng.normal(0, 0.01, n)
    step = xy[:, 0] > 10
    z[step] += 0.15
    labels = np.where(step, N["sidewalk"], N["ground"])
    flip = rng.random(n) < 0.10
    labels[flip] = np.where(step[flip], N["ground"], N["sidewalk"])
    rgb = np.tile(np.array([150, 150, 150], np.uint8), (n, 1)) + rng.integers(
        0, 6, (n, 3)
    ).astype(np.uint8)
    return np.column_stack((xy, z)), rgb, labels.astype(np.uint8), step


def _stair_scene(seed: int = 3, risers: int = 6):
    """130k points on 11 x 11 m: a flight of 6 x 0.16 m risers / 0.30 m treads, 1.5 m wide, on flat ground.

    40 % of the flight points are labelled low vegetation; a handrail line 0.95 m above the steps runs along the
    flight and is labelled low vegetation too."""
    rng = np.random.default_rng(seed)
    n = 130_000
    ground_xy = rng.uniform(-3, 8, (n, 2))
    run_length = risers * 0.30
    inside = (
        (ground_xy[:, 0] >= 0)
        & (ground_xy[:, 0] < run_length)
        & (ground_xy[:, 1] >= 0)
        & (ground_xy[:, 1] <= 1.5)
    )
    tread = np.clip(np.floor(ground_xy[:, 0] / 0.30) + 1, 0, risers)
    base_z = np.where(
        inside,
        tread * 0.16,
        np.where(ground_xy[:, 0] >= run_length, risers * 0.16, 0.0),
    )
    z = base_z + rng.normal(0, 0.01, n)
    labels = np.full(n, N["sidewalk"], dtype=np.uint8)
    labels[inside & (rng.random(n) < 0.4)] = N["low vegetation"]
    rail_s = rng.uniform(0, run_length, 600)
    rail_tread = np.clip(np.floor(rail_s / 0.30) + 1, 0, risers)
    rail = np.column_stack(
        (
            rail_s,
            np.full(600, 1.6) + rng.normal(0, 0.01, 600),
            rail_tread * 0.16 + 0.95 + rng.normal(0, 0.01, 600),
        )
    )
    xyz = np.vstack((np.column_stack((ground_xy, z)), rail))
    labels = np.r_[labels, np.full(600, N["low vegetation"], np.uint8)]
    # terrain-level flat ground beside the flight (left and side strips), not the raised top landing
    far_ground = (
        (~inside)
        & (base_z == 0.0)
        & (
            (ground_xy[:, 0] < -0.5)
            | (ground_xy[:, 1] < -0.5)
            | (ground_xy[:, 1] > 2.0)
        )
    )
    # masks over the whole cloud (the rail is appended after the ground points)
    flight_mask = np.r_[inside, np.zeros(600, dtype=bool)]
    far_mask = np.r_[far_ground, np.zeros(600, dtype=bool)]
    return xyz, labels, flight_mask, far_mask, run_length


def _flat_scene(seed: int = 4):
    rng = np.random.default_rng(seed)
    n = 60_000
    xy = rng.uniform(0, 10, (n, 2))
    xyz = np.column_stack((xy, rng.normal(0, 0.005, n)))
    return xyz, np.full(n, N["ground"], np.uint8)


def _ramp_scene(seed: int = 5, slope: float = 0.15):
    rng = np.random.default_rng(seed)
    n = 60_000
    xy = rng.uniform(0, 10, (n, 2))
    xyz = np.column_stack((xy, slope * xy[:, 0] + rng.normal(0, 0.005, n)))
    return xyz, np.full(n, N["ground"], np.uint8)


def _hedge_scene(seed: int = 15):
    """Ground plane plus a 12 x 1.5 m hedge strip: top at 1.2 m, 35 % of its points at a random depth inside."""
    rng = np.random.default_rng(seed)
    ground_xy = rng.uniform(0, 20, (40_000, 2))
    ground_z = rng.normal(0, 0.01, len(ground_xy))
    hx = rng.uniform(4, 16, 15_000)
    hy = rng.uniform(8, 9.5, 15_000)
    hz = 1.2 + rng.normal(0, 0.05, 15_000)
    deep = rng.random(15_000) < 0.35
    hz[deep] = rng.uniform(0.1, 1.0, int(deep.sum()))
    xyz = np.vstack(
        (np.column_stack((ground_xy, ground_z)), np.column_stack((hx, hy, hz)))
    )
    labels = np.r_[
        np.full(len(ground_xy), N["ground"]), np.full(len(hx), N["ground"])
    ].astype(np.uint8)
    rgb = np.vstack(
        (
            np.tile([130, 110, 90], (len(ground_xy), 1)),
            np.tile([60, 80, 50], (len(hx), 1)),  # dark green (60, 80, 50)
        )
    ).astype(np.uint8)
    return xyz, rgb, labels, slice(len(ground_xy), len(xyz)), hz


def _terrace_scene(seed: int = 16):
    """Ground plane plus a solid grey terrace 10 x 5 m at 0.6 m labelled sidewalk."""
    rng = np.random.default_rng(seed)
    ground_xy = rng.uniform(0, 20, (40_000, 2))
    ground_z = rng.normal(0, 0.01, len(ground_xy))
    tx = rng.uniform(4, 14, 20_000)
    ty = rng.uniform(4, 9, 20_000)
    tz = 0.6 + rng.normal(0, 0.005, 20_000)
    xyz = np.vstack(
        (np.column_stack((ground_xy, ground_z)), np.column_stack((tx, ty, tz)))
    )
    labels = np.r_[
        np.full(len(ground_xy), N["ground"]), np.full(len(tx), N["sidewalk"])
    ].astype(np.uint8)
    rgb = np.vstack(
        (
            np.tile([130, 110, 90], (len(ground_xy), 1)),
            np.tile([160, 160, 160], (len(tx), 1)),
        )
    ).astype(np.uint8)
    return xyz, rgb, labels, slice(len(ground_xy), len(xyz))


def _planter_scene(seed: int = 21):
    """The hedge strip plus two vertical planar grey side walls on x-z planes at y = 8.0 and y = 9.5 (0..1.2 m)."""
    rng = np.random.default_rng(seed)
    ground_xy = rng.uniform(0, 20, (40_000, 2))
    ground_z = rng.normal(0, 0.01, len(ground_xy))
    hx = rng.uniform(4, 16, 15_000)
    hy = rng.uniform(8, 9.5, 15_000)
    hz = 1.2 + rng.normal(0, 0.05, 15_000)
    deep = rng.random(15_000) < 0.35
    hz[deep] = rng.uniform(0.1, 1.0, int(deep.sum()))
    xs, zs = np.meshgrid(np.linspace(4, 16, 301), np.linspace(0, 1.2, 31))
    wall_one = np.column_stack((xs.ravel(), np.full(xs.size, 8.0), zs.ravel()))
    wall_two = np.column_stack((xs.ravel(), np.full(xs.size, 9.5), zs.ravel()))
    walls = np.vstack((wall_one, wall_two)) + rng.normal(
        0, 0.002, (2 * len(wall_one), 3)
    )
    xyz = np.vstack(
        (
            np.column_stack((ground_xy, ground_z)),
            np.column_stack((hx, hy, hz)),
            walls,
        )
    )
    planting = slice(len(ground_xy), len(ground_xy) + len(hx))
    wall_slice = slice(len(ground_xy) + len(hx), len(xyz))
    labels = np.full(len(xyz), N["ground"], dtype=np.uint8)
    rgb = np.vstack(
        (
            np.tile([130, 110, 90], (len(ground_xy), 1)),
            np.tile([60, 80, 50], (len(hx), 1)),
            np.tile([160, 160, 160], (len(walls), 1)),
        )
    ).astype(np.uint8)
    return xyz, rgb, labels, planting, wall_slice, hz


def _foreign_scene(seed: int = 22):
    """Sidewalk plane with a flat 0.5 x 0.5 m tree patch at terrain height and a raised construction-material box."""
    rng = np.random.default_rng(seed)
    n = 15_000
    xy = rng.uniform(0, 10, (n, 2))
    xyz = np.column_stack((xy, rng.normal(0, 0.003, n)))
    labels = np.full(n, N["sidewalk"], dtype=np.uint8)
    px, py = np.meshgrid(np.linspace(1.0, 1.5, 26), np.linspace(1.0, 1.5, 26))
    patch = np.column_stack((px.ravel(), py.ravel(), np.zeros(px.size)))
    # box 0.6 x 0.6 m, 0.45 m high: top plus four vertical sides
    xs, ys, zs = (
        np.linspace(7.0, 7.6, 31),
        np.linspace(7.0, 7.6, 31),
        np.linspace(0.0, 0.45, 24),
    )
    bx, by = np.meshgrid(xs, ys)
    gy, gz = np.meshgrid(ys, zs)
    gx, gz_side = np.meshgrid(xs, zs)
    top = np.column_stack((bx.ravel(), by.ravel(), np.full(bx.size, 0.45)))
    sides = np.vstack(
        (
            np.column_stack((np.full(gy.size, 7.0), gy.ravel(), gz.ravel())),
            np.column_stack((np.full(gy.size, 7.6), gy.ravel(), gz.ravel())),
            np.column_stack((gx.ravel(), np.full(gx.size, 7.0), gz_side.ravel())),
            np.column_stack((gx.ravel(), np.full(gx.size, 7.6), gz_side.ravel())),
        )
    )
    box = np.vstack((top, sides))
    xyz = np.vstack((xyz, patch, box))
    labels = np.r_[
        labels,
        np.full(len(patch), N["tree"], np.uint8),
        np.full(len(box), N["construction material"], np.uint8),
    ]
    rgb = np.tile(np.array([150, 150, 150], np.uint8), (len(xyz), 1))
    patch_slice = slice(n, n + len(patch))
    box_slice = slice(n + len(patch), len(xyz))
    return xyz, rgb, labels, patch_slice, box_slice


# --------------------------------------------------------------------------- R9 surface regions
def test_surface_regions_clean_ground_sidewalk_mix():
    xyz, rgb, labels, right = _ground_sidewalk_mix()
    expected = np.where(right, N["sidewalk"], N["ground"])
    final, _reports, ctx = _run(xyz, rgb, labels, ["surface_regions"])
    reference = reference_geometry(ctx)

    assert np.mean(final[~right] == expected[~right]) >= 0.98
    assert np.mean(final[right] == expected[right]) >= 0.98
    before = surface_metrics(xyz, labels, NAMES, reference["height"])
    after = surface_metrics(xyz, final, NAMES, reference["height"])
    assert before["salt_pepper_share"] > 0.15
    assert after["salt_pepper_share"] < 0.02
    assert after["edge_m_per_m2"] < before["edge_m_per_m2"]


def test_surface_regions_keeps_height_step_edge():
    xyz, rgb, labels, step = _height_step_scene()
    final, _reports, _ctx = _run(xyz, rgb, labels, ["surface_regions"])
    left, right = ~step, step

    assert np.mean(final[left] == N["ground"]) >= 0.95
    assert np.mean(final[right] == N["sidewalk"]) >= 0.95


def test_surface_regions_foreign_flat_island_and_raised_object():
    xyz, rgb, labels, patch, box = _foreign_scene()
    final, _reports, _ctx = _run(xyz, rgb, labels, ["surface_regions"])

    assert np.mean(final[patch] == N["sidewalk"]) >= 0.99
    assert np.all(final[box] == N["construction material"])


# --------------------------------------------------------------------------- R8 stairs
def test_stairs_flight_and_handrail():
    xyz, labels, flight, far_ground, _run_length = _stair_scene()
    rail = np.zeros(len(labels), dtype=bool)
    rail[-600:] = True
    final, reports, _ctx = _run(xyz, None, labels, ["stairs"])

    assert reports["stairs"].get("stairs", 0) >= 1
    assert np.mean(final[flight] == N["stairs"]) >= 0.85
    assert np.mean(final[rail] == N["fence"]) >= 0.90
    assert np.mean(final[far_ground] == N["stairs"]) < 0.01


def test_stairs_ignores_flat_ground_and_uniform_ramp():
    for xyz, labels in (_flat_scene(), _ramp_scene()):
        final, _reports, _ctx = _run(xyz, None, labels, ["stairs"])
        assert not np.any(final == N["stairs"])


# --------------------------------------------------------------------------- R1 ground_lift (shrub evidence)
def test_ground_lift_hedge_becomes_vegetation_and_terrace_stays():
    xyz, rgb, labels, hedge, hz = _hedge_scene()
    final, reports, _ctx = _run(xyz, rgb, labels, ["ground_lift"])
    raised = hz > 0.4
    assert reports["ground_lift"].get("shrub_components", 0) >= 1
    assert np.mean(final[hedge][raised] == N["low vegetation"]) >= 0.95

    terrace_xyz, terrace_rgb, terrace_labels, terrace = _terrace_scene()
    terrace_final, terrace_reports, _ctx = _run(
        terrace_xyz, terrace_rgb, terrace_labels, ["ground_lift"]
    )
    # the terrace really is a raised candidate that the rule deliberately keeps as a plateau
    assert terrace_reports["ground_lift"].get("components", 0) >= 1
    assert terrace_reports["ground_lift"].get("plateaus_kept", 0) >= 1
    assert np.mean(terrace_final[terrace] == N["sidewalk"]) >= 0.99


def test_ground_lift_planter_wall_and_planting():
    xyz, rgb, labels, planting, walls, hz = _planter_scene()
    final, reports, _ctx = _run(xyz, rgb, labels, ["ground_lift"])
    raised = hz > 0.4

    assert reports["ground_lift"].get("to_planter_wall", 0) > 0
    assert np.mean(final[walls] == N["outdoor wall"]) >= 0.60
    assert np.mean(final[planting] == N["low vegetation"]) >= 0.85
    assert np.mean(final[planting][raised] == N["low vegetation"]) >= 0.95


# --------------------------------------------------------------------------- metrics
def test_quality_metrics_vegetation_as_ground_hedge():
    xyz, rgb, labels, _hedge, _hz = _hedge_scene()
    final, _reports, ctx = _run(xyz, rgb, labels, ["ground_lift"])
    reference = reference_geometry(ctx)
    before = quality_metrics(xyz, labels, NAMES, "outdoor", reference)
    after = quality_metrics(xyz, final, NAMES, "outdoor", reference)

    assert before["vegetation_as_ground_points"] > 0
    assert (
        after["vegetation_as_ground_points"] == 0
        or after["vegetation_as_ground_points"]
        < 0.05 * before["vegetation_as_ground_points"]
    )


# --------------------------------------------------------------------------- config
def test_rule_order_and_shipped_config():
    order = list(OUTDOOR_RULES)
    assert "stairs" in order and "surface_regions" in order
    assert (
        order.index("facade")
        < order.index("stairs")
        < order.index("surface_regions")
        < order.index("spikes")
    )

    rules = section_for(load_settings(), "outdoor")["rules"]
    assert rules["stairs"]["enabled"] is True
    assert rules["surface_regions"]["enabled"] is True
    assert list(INDOOR_RULES) == ["floor_objects", "orientation", "islands"]
