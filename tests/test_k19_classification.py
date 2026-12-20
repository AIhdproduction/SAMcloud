# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class refinement: point-level class edges (R9b), raised vegetation (R1b), bare strips (R3), roof surfaces
(R4b), stair solids (R8) and the edge_blockiness metric. Synthetic scenes only, no project data."""

from __future__ import annotations

import numpy as np

from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.context import RefineContext
from samcloud.engine.class_refine.metrics import edge_blockiness, quality_metrics, reference_geometry
from samcloud.engine.class_refine.rules import OUTDOOR_RULES, run_rules
from samcloud.engine.class_refine.stage import class_names, refine_arrays

NAMES = class_names("outdoor")
N = {name: index for index, name in enumerate(NAMES)}


def _section(overrides: dict | None = None) -> dict:
    return section_for(load_settings(None, {"outdoor": {"rules": overrides}} if overrides else None), "outdoor")


def _run(xyz, rgb, labels, rules, overrides=None):
    final, reports, ctx = refine_arrays(np.asarray(xyz, dtype=np.float64), rgb, np.asarray(labels, dtype=np.uint8),
                                        NAMES, "outdoor", _section(overrides), None, list(rules))
    return final, {entry["rule"]: entry for entry in reports}, ctx


def _run_with_hag(xyz, rgb, labels, hag, rules):
    """Run rules with a given height above terrain (simulates a terrain model that swallowed a hedge)."""
    ctx = RefineContext(np.asarray(xyz, dtype=np.float64), rgb, np.asarray(labels, dtype=np.uint8), NAMES, None,
                        _section(), "outdoor")
    ctx.cache["hag"] = np.asarray(hag, dtype=np.float64)
    final, reports = run_rules(ctx, list(rules))
    return final, {entry["rule"]: entry for entry in reports}


# --------------------------------------------------------------------------- metric
def test_edge_blockiness_staircase_high_diagonal_low():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 10, (400_000, 2))
    stairs = (np.floor(xy[:, 0] / 0.25) + np.floor(xy[:, 1] / 0.25) > 40).astype(np.int64)
    diagonal = (xy[:, 0] + 0.6 * xy[:, 1] > 8).astype(np.int64)

    assert edge_blockiness(xy, stairs) >= 0.8
    assert edge_blockiness(xy, diagonal) <= 0.3


# --------------------------------------------------------------------------- R9b point-level edges
def _diagonal_lawn_scene(seed: int = 7):
    """20 x 20 m flat: brown ground below a slanted line, green low vegetation above it, 10 % labels flipped."""
    rng = np.random.default_rng(seed)
    n = 120_000
    xy = rng.uniform(0, 20, (n, 2))
    green = xy[:, 1] > 0.37 * xy[:, 0] + 5.0
    labels = np.where(green, N["low vegetation"], N["ground"])
    flip = rng.random(n) < 0.10
    labels[flip] = np.where(green[flip], N["ground"], N["low vegetation"])
    rgb = np.where(green[:, None], [70, 140, 50], [140, 105, 75]) + rng.integers(0, 12, (n, 3))
    xyz = np.column_stack((xy, rng.normal(0, 0.01, n)))
    return xyz, rgb.astype(np.uint8), labels.astype(np.uint8), green


def test_surface_regions_point_refine_follows_colour_edge():
    xyz, rgb, labels, green = _diagonal_lawn_scene()
    expected = np.where(green, N["low vegetation"], N["ground"])
    near = np.abs(xyz[:, 1] - (0.37 * xyz[:, 0] + 5.0)) < 0.4
    cells, _r, ctx = _run(xyz, rgb, labels, ["surface_regions"],
                          {"surface_regions": {"point_refine": {"enabled": False}}})
    points, reports, _ctx = _run(xyz, rgb, labels, ["surface_regions"])
    height = reference_geometry(ctx)["height"]
    use = np.abs(height) <= 0.3

    assert reports["surface_regions"]["edge_points_changed"] > 0
    assert np.mean(points[near] == expected[near]) > np.mean(cells[near] == expected[near]) + 0.03
    assert np.mean(points[near] == expected[near]) >= 0.95
    assert np.mean(points == expected) >= 0.98
    lut = {N["ground"]: 0, N["low vegetation"]: 1}
    blocky = edge_blockiness(xyz[use, :2], np.vectorize(lut.get)(cells[use]))
    smooth = edge_blockiness(xyz[use, :2], np.vectorize(lut.get)(points[use]))
    assert smooth < blocky


# --------------------------------------------------------------------------- R1b raised vegetation
def _wide_hedge_scene(seed: int = 8):
    """Ground at z = 0 plus a 12 x 3 m hedge (top 1.2 m, 35 % of its points inside the volume), everything labelled
    ground; the terrain model is assumed to have swallowed the hedge top (hag ~ 0 there)."""
    rng = np.random.default_rng(seed)
    ground_xy = rng.uniform(0, 20, (60_000, 2))
    off = (ground_xy[:, 0] > 4) & (ground_xy[:, 0] < 16) & (ground_xy[:, 1] > 8) & (ground_xy[:, 1] < 11)
    ground_xy = ground_xy[~off]
    hx, hy = rng.uniform(4, 16, 30_000), rng.uniform(8, 11, 30_000)
    hz = 1.2 + rng.normal(0, 0.04, 30_000)
    deep = rng.random(30_000) < 0.35
    hz[deep] = rng.uniform(0.1, 1.0, int(deep.sum()))
    xyz = np.vstack((np.column_stack((ground_xy, rng.normal(0, 0.01, len(ground_xy)))),
                     np.column_stack((hx, hy, hz))))
    labels = np.full(len(xyz), N["ground"], np.uint8)
    rgb = np.vstack((np.tile([130, 110, 90], (len(ground_xy), 1)), np.tile([60, 85, 50], (len(hx), 1)))).astype(np.uint8)
    hag = xyz[:, 2].copy()
    hedge = np.zeros(len(xyz), bool)
    hedge[len(ground_xy):] = True
    hag[hedge] = xyz[hedge, 2] - 1.2  # swallowed: the hedge top is "terrain"
    return xyz, rgb, labels, hag, hedge


def test_raised_vegetation_hedge_top_swallowed_by_terrain():
    xyz, rgb, labels, hag, hedge = _wide_hedge_scene()
    final, reports = _run_with_hag(xyz, rgb, labels, hag, ["raised_vegetation"])
    top = hedge & (xyz[:, 2] > 1.0)

    assert reports["raised_vegetation"]["vegetation_patches"] >= 1
    assert np.mean(final[top] == N["low vegetation"]) >= 0.95
    assert np.mean(final[~hedge] == N["ground"]) >= 0.99


def test_raised_vegetation_ignores_ramp_and_paved_terrace():
    rng = np.random.default_rng(9)
    # a uniform 15 % ramp: one smooth patch, never raised
    xy = rng.uniform(0, 20, (60_000, 2))
    ramp = np.column_stack((xy, 0.15 * xy[:, 0] + rng.normal(0, 0.005, len(xy))))
    labels = np.full(len(xy), N["ground"], np.uint8)
    rgb = np.tile(np.array([130, 110, 90], np.uint8), (len(xy), 1))
    final, _ = _run_with_hag(ramp, rgb, labels, np.zeros(len(xy)), ["raised_vegetation"])
    assert np.all(final == N["ground"])
    # a raised, flat, grey paved terrace: raised but no vegetation -> stays sidewalk
    terrace = (xy[:, 0] > 6) & (xy[:, 0] < 14) & (xy[:, 1] > 6) & (xy[:, 1] < 14)
    z = np.where(terrace, 0.8, 0.0) + rng.normal(0, 0.005, len(xy))
    labels = np.where(terrace, N["sidewalk"], N["ground"]).astype(np.uint8)
    rgb = np.where(terrace[:, None], [160, 160, 160], [130, 110, 90]).astype(np.uint8)
    hag = np.where(terrace, z - 0.8, z)
    final, reports = _run_with_hag(np.column_stack((xy, z)), rgb, labels, hag, ["raised_vegetation"])
    assert reports["raised_vegetation"]["raised_patches"] >= 1
    assert np.all(final == labels)


# --------------------------------------------------------------------------- R3 bare strip
def test_vegetation_on_terrain_bare_strip_next_to_hedge_becomes_ground():
    rng = np.random.default_rng(10)
    ground_xy = rng.uniform(0, 20, (50_000, 2))
    ground_xy = ground_xy[ground_xy[:, 1] < 8]
    # hedge volume 10..11 m (low vegetation 0.4..1.4 m up), strips at 8..10 m: grey paving (x < 10), lawn (x >= 10)
    hedge_xy = np.column_stack((rng.uniform(0, 20, 20_000), rng.uniform(10, 11, 20_000)))
    hedge_z = rng.uniform(0.4, 1.4, 20_000)
    strip_xy = np.column_stack((rng.uniform(0, 20, 20_000), rng.uniform(8, 10, 20_000)))
    grey = strip_xy[:, 0] < 10
    xyz = np.vstack((np.column_stack((ground_xy, rng.normal(0, 0.01, len(ground_xy)))),
                     np.column_stack((strip_xy, rng.normal(0, 0.01, len(strip_xy)))),
                     np.column_stack((hedge_xy, hedge_z))))
    labels = np.r_[np.full(len(ground_xy), N["ground"]), np.full(len(strip_xy) + len(hedge_xy), N["low vegetation"])]
    strip_rgb = np.where(grey[:, None], [150, 148, 150], [70, 140, 50])
    rgb = np.vstack((np.tile([130, 110, 90], (len(ground_xy), 1)), strip_rgb,
                     np.tile([60, 85, 50], (len(hedge_xy), 1)))).astype(np.uint8)
    strip = np.zeros(len(xyz), bool)
    strip[len(ground_xy):len(ground_xy) + len(strip_xy)] = True
    near_hedge = strip & (xyz[:, 1] > 9.6)  # inside the hedge's blocking buffer (one 0.5 m cell)
    final, reports, _ctx = _run(xyz, rgb, labels, ["vegetation_on_terrain"])
    grey_all = np.zeros(len(xyz), bool)
    grey_all[strip] = grey

    assert reports["vegetation_on_terrain"]["bare_points"] > 0
    assert np.mean(final[near_hedge & grey_all] == N["ground"]) >= 0.95
    assert np.mean(final[near_hedge & ~grey_all] == N["low vegetation"]) >= 0.95
    off, _r, _c = _run(xyz, rgb, labels, ["vegetation_on_terrain"],
                       {"vegetation_on_terrain": {"bare": {"enabled": False}}})
    assert np.mean(off[near_hedge & grey_all] == N["low vegetation"]) >= 0.95


# --------------------------------------------------------------------------- R4b roof surface
def _roof_scene(seed: int = 11):
    """Ground 30 x 30 m at z = 0, a 10 x 10 m tiled roof at 4 m (rough, building) with 15 % steel / unknown / material scatter
    and 300 scattered window points; a 2 x 2 m glass skylight (smooth, 60 % window); green moss on the roof."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(0, 30, (60_000, 2))
    g = g[~((g[:, 0] > 10) & (g[:, 0] < 20) & (g[:, 1] > 10) & (g[:, 1] < 20))]
    r = rng.uniform(10, 20, (90_000, 2))
    glass = (r[:, 0] > 12) & (r[:, 0] < 14) & (r[:, 1] > 12) & (r[:, 1] < 14)
    rz = 4.0 + np.where(glass, rng.normal(0, 0.002, len(r)), rng.normal(0, 0.03, len(r)) + 0.03 * np.sin(r[:, 0] * 20))
    labels_r = np.full(len(r), N["building"])
    tile = ~glass
    scatter = tile & (rng.random(len(r)) < 0.15)
    labels_r[scatter] = rng.choice([N["steel structure"], N["unknown"], N["construction material"]], int(scatter.sum()))
    window_scatter = np.flatnonzero(tile & ~scatter)[:300]
    labels_r[window_scatter] = N["window"]
    labels_r[glass & (rng.random(len(r)) < 0.6)] = N["window"]
    moss = tile & (r[:, 0] > 18.5) & (r[:, 1] > 18.5)  # small: a large one would seed the terrain fallback
    labels_r[moss] = N["low vegetation"]
    rgb_r = np.where(moss[:, None], [60, 140, 40], [150, 90, 70])
    xyz = np.vstack((np.column_stack((g, rng.normal(0, 0.01, len(g)))), np.column_stack((r, rz))))
    labels = np.r_[np.full(len(g), N["ground"]), labels_r].astype(np.uint8)
    rgb = np.vstack((np.tile([130, 110, 90], (len(g), 1)), rgb_r)).astype(np.uint8)
    offset = len(g)
    mask = lambda m: np.r_[np.zeros(offset, bool), m]  # noqa: E731
    window_points = np.zeros(len(r), bool)
    window_points[window_scatter] = True
    return xyz, rgb, labels, mask(scatter & ~moss), mask(window_points), mask(glass), mask(moss)


def test_roof_surface_all_classes_window_only_as_glass_area():
    xyz, rgb, labels, scatter, window_scatter, glass, moss = _roof_scene()
    final, reports, ctx = _run(xyz, rgb, labels, ["roof"])

    assert np.mean(final[scatter] == N["building"]) >= 0.95
    assert np.mean(final[window_scatter] == N["building"]) >= 0.95
    assert reports["roof"]["roof_windows"] == 1
    assert np.mean(final[glass] == N["window"]) >= 0.85
    assert np.mean(final[moss] == N["low vegetation"]) >= 0.95  # green roof stays
    metrics = quality_metrics(xyz, final, NAMES, "outdoor", reference_geometry(ctx))
    before = quality_metrics(xyz, labels, NAMES, "outdoor", reference_geometry(ctx))
    assert metrics["roof_foreign_share"] < before["roof_foreign_share"]
    off, _r, _c = _run(xyz, rgb, labels, ["roof"], {"roof": {"all_classes": False}})
    assert np.mean(off[scatter] == N["building"]) < 0.05


# --------------------------------------------------------------------------- R8 stair solid
def _solid_stair_scene(seed: int = 3, risers: int = 6):
    """A 6-riser flight (0.16 m / 0.30 m, 1.5 m wide) on flat ground plus sidewalk points below the step surface
    (riser faces / noisy treads, 0.13-0.15 m under the tread above)."""
    rng = np.random.default_rng(seed)
    n = 130_000
    xy = rng.uniform(-3, 8, (n, 2))
    run = risers * 0.30
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < run) & (xy[:, 1] >= 0) & (xy[:, 1] <= 1.5)
    tread = np.clip(np.floor(xy[:, 0] / 0.30) + 1, 0, risers)
    z = np.where(inside, tread * 0.16, np.where(xy[:, 0] >= run, risers * 0.16, 0.0)) + rng.normal(0, 0.01, n)
    m = 200
    sx = rng.uniform(0.02, run - 0.02, m)
    sy = rng.uniform(0.1, 1.4, m)
    st = np.clip(np.floor(sx / 0.30) + 1, 0, risers)
    sz = st * 0.16 - rng.uniform(0.13, 0.15, m)
    xyz = np.vstack((np.column_stack((xy, z)), np.column_stack((sx, sy, sz))))
    labels = np.full(len(xyz), N["sidewalk"], np.uint8)
    below = np.r_[np.zeros(n, bool), np.ones(m, bool)]
    return xyz, labels, below


def test_stairs_solid_takes_points_below_the_step_surface():
    xyz, labels, below = _solid_stair_scene()
    final, reports, ctx = _run(xyz, None, labels, ["stairs"])
    off, _r, _c = _run(xyz, None, labels, ["stairs"], {"stairs": {"solid": False}})

    assert reports["stairs"].get("stairs", 0) >= 1
    # the detector may miss the lowest risers (footprint shorter than the flight): points there stay outside
    assert np.mean(final[below] == N["stairs"]) >= 0.5
    assert np.mean(off[below] == N["stairs"]) < np.mean(final[below] == N["stairs"]) - 0.3
    assert ctx.cache["stair_inside"][below].mean() >= 0.5


# --------------------------------------------------------------------------- config
def test_k19_rule_order_and_shipped_config():
    order = list(OUTDOOR_RULES)
    assert order.index("ground_lift") < order.index("raised_vegetation") < order.index("vegetation_on_terrain")
    rules = _section()["rules"]
    assert rules["raised_vegetation"]["enabled"] is True
    assert rules["surface_regions"]["point_refine"]["enabled"] is True
    assert rules["roof"]["all_classes"] is True
    assert rules["stairs"]["solid"] is True
    assert rules["vegetation_on_terrain"]["bare"]["enabled"] is True


def test_stair_landing_between_two_flights_becomes_stairs():
    from types import SimpleNamespace

    from samcloud.engine.class_refine.rules import _stair_landings

    # lower flight: 5 risers of 0.16 m / 0.30 m from x = 0 (top 0.8 m at x = 1.5); landing to x = 3; upper flight
    lower = SimpleNamespace(params=SimpleNamespace(start=(0.0, 1.0), direction=0.0, width=2.0, step_count=5,
                                                   tread_length=0.30, riser_height=0.16, base_offset=0.0, flights=[]))
    upper = SimpleNamespace(params=SimpleNamespace(start=(3.0, 1.0), direction=0.0, width=2.0, step_count=5,
                                                   tread_length=0.30, riser_height=0.16, base_offset=0.8, flights=[]))
    rng = np.random.default_rng(12)
    xy = np.column_stack((rng.uniform(1.6, 2.9, 2000), rng.uniform(0.2, 1.8, 2000)))
    xyz = np.vstack((np.column_stack((xy, 0.8 + rng.normal(0, 0.01, 2000))), [[2.2, 1.0, 1.6]]))  # + one point above
    ctx = RefineContext(xyz, None, np.full(len(xyz), N["sidewalk"], np.uint8), NAMES, None, _section(), "outdoor")
    marked = np.zeros(len(xyz), bool)
    source = np.ones(len(xyz), bool)
    p = _section()["rules"]["stairs"]

    assert _stair_landings(ctx, p, [lower, upper], source, marked) == 1
    assert marked[:-1].mean() >= 0.95 and not marked[-1]
    rotated = SimpleNamespace(params=SimpleNamespace(**{**vars(upper.params), "direction": 90.0}))
    assert _stair_landings(ctx, p, [lower, rotated], source, np.zeros(len(xyz), bool)) == 0


# --------------------------------------------------------------------------- Follow-up: switches, passes, blocks
def test_raised_vegetation_disabled_equals_run_without_the_rule():
    xyz, rgb, labels, hag, _hedge = _wide_hedge_scene()
    rules = ["raised_vegetation", "vegetation_on_terrain", "surface_regions"]

    def run(section, only):
        ctx = RefineContext(np.asarray(xyz, dtype=np.float64), rgb, labels, NAMES, None, section, "outdoor")
        ctx.cache["hag"] = hag.copy()
        return run_rules(ctx, only)

    names = list(OUTDOOR_RULES)
    off = {name: {"enabled": name in rules[1:]} for name in names}
    disabled, reports = run(_section({**off, "raised_vegetation": {"enabled": False}}), None)
    without, _ = run(_section(off), rules[1:])
    enabled, _ = run(_section({**off, "raised_vegetation": {"enabled": True}}), None)

    assert {r["rule"]: r["enabled"] for r in reports}["raised_vegetation"] is False
    assert np.array_equal(disabled, without)
    assert not np.array_equal(enabled, disabled)  # the switch really matters on this scene


def _two_flight_scene(seed: int = 21):
    """Two separate 6-riser flights (0.16 / 0.30 m, 1.5 m wide) at y 0..1.5 and y 5..6.5 on flat sidewalk."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-3, 8, (150_000, 2))
    z = np.zeros(len(xy))
    flights = []
    for y0 in (0.0, 5.0):
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < 1.8) & (xy[:, 1] >= y0) & (xy[:, 1] <= y0 + 1.5)
        top = (xy[:, 0] >= 1.8) & (xy[:, 1] >= y0) & (xy[:, 1] <= y0 + 1.5)
        z[inside] = (np.floor(xy[inside, 0] / 0.30) + 1) * 0.16
        z[top] = 6 * 0.16
        flights.append(inside)
    xyz = np.column_stack((xy, z + rng.normal(0, 0.01, len(xy))))
    return xyz, np.full(len(xyz), N["sidewalk"], np.uint8), flights


def _flight(y0: float):
    from types import SimpleNamespace

    return SimpleNamespace(params=SimpleNamespace(start=(0.0, y0 + 0.75), direction=0.0, width=1.5, step_count=6,
                                                  tread_length=0.30, riser_height=0.16, base_offset=0.0, flights=[]))


def test_stairs_second_pass_searches_outside_the_first_flights(monkeypatch):
    """Detector stub: pass 1 returns flight A only, pass 2 must not see A's points and returns flight B."""
    import shapely

    import samcloud.outdoor_model.stairs as stairs_module
    from samcloud.engine.class_refine.rules import _stair_polygon

    xyz, labels, (flight_a, flight_b) = _two_flight_scene()
    calls = []

    def stub(points, codes, config=None):
        calls.append(np.asarray(points).copy())
        from types import SimpleNamespace

        element = _flight(0.0) if len(calls) == 1 else _flight(5.0) if len(calls) == 2 else None
        return SimpleNamespace(elements=[element] if element else [], report={"candidates": 1})

    monkeypatch.setattr(stairs_module, "detect_stairs", stub)
    final, reports, _ctx = _run(xyz, None, labels, ["stairs"])

    assert len(calls) == 2 and reports["stairs"]["stairs"] == 2
    footprint_a = _stair_polygon(_flight(0.0).params, 0.05)[0]
    assert not shapely.contains_xy(footprint_a, calls[1][:, 0], calls[1][:, 1]).any()  # pass 2 searched outside A
    assert len(calls[1]) < len(calls[0])
    assert np.mean(final[flight_a] == N["stairs"]) >= 0.9
    assert np.mean(final[flight_b] == N["stairs"]) >= 0.9

    calls.clear()
    single, reports_1, _c = _run(xyz, None, labels, ["stairs"], {"stairs": {"passes": 1}})
    assert len(calls) == 1 and reports_1["stairs"]["stairs"] == 1
    assert np.mean(single[flight_b] == N["stairs"]) < 0.05


def test_point_refine_blocks_give_identical_labels():
    xyz, rgb, labels, _green = _diagonal_lawn_scene()
    whole, reports, _ctx = _run(xyz, rgb, labels, ["surface_regions"])
    blocked, _r, _c = _run(xyz, rgb, labels, ["surface_regions"],
                           {"surface_regions": {"point_refine": {"block_points": 997}}})

    assert reports["surface_regions"]["edge_points"] > 997 * 3  # really several blocks
    assert np.array_equal(whole, blocked)
