# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A mowed lawn is ground (class_refine R3) and the terrain takes its lowest points; a hedge beside it stays low
vegetation."""

from __future__ import annotations

import numpy as np

from samcloud.drone import contracts as c
from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.context import RefineContext
from samcloud.engine.class_refine.rules import run_rules
from samcloud.engine.class_refine.stage import class_names
from samcloud.terrain.clean import lawn_ground_dtm, lawn_points
from samcloud.terrain.rasters import build_dtm_raster

OUT = class_names("outdoor")
GROUND, LOW = OUT.index("ground"), OUT.index("low vegetation")
GREEN, BROWN = (70, 140, 55), (130, 105, 85)
SIZE, RES = 30.0, 0.25


def _lawn_hedge_scene(seed: int = 3):
    """Bare ground, a lawn (10 cm grass, labelled low vegetation) and a 1.2 m hedge (low vegetation) beside it."""
    rng = np.random.default_rng(seed)
    parts, labels, colours = [], [], []

    def add(points, label, colour):
        parts.append(points)
        labels.append(np.full(len(points), label, np.uint8))
        colours.append(np.clip(np.asarray(colour) + rng.integers(-3, 4, (len(points), 3)), 0, 255).astype(np.uint8))

    xy = rng.uniform(0, SIZE, (90_000, 2))
    lawn_area = (xy[:, 0] > 3) & (xy[:, 0] < 20) & (xy[:, 1] > 3) & (xy[:, 1] < 27)
    hedge_area = (xy[:, 0] > 22) & (xy[:, 0] < 24) & (xy[:, 1] > 3) & (xy[:, 1] < 27)
    bare = ~lawn_area & ~hedge_area
    add(np.column_stack((xy[bare], rng.normal(0, 0.005, bare.sum()))), GROUND, BROWN)
    # lawn: soil at z = 0, the points are grass blades between 0 and 10 cm (mostly the tops, few soil hits)
    lawn_xy = xy[lawn_area]
    grass = np.where(rng.random(len(lawn_xy)) < 0.15, rng.uniform(0, 0.02, len(lawn_xy)), rng.uniform(0.04, 0.10, len(lawn_xy)))
    add(np.column_stack((lawn_xy, grass)), LOW, GREEN)
    # hedge: a leafy volume 0..1.2 m (skirt included), denser at the top
    hedge = np.column_stack((rng.uniform(22, 24, 20_000), rng.uniform(3, 27, 20_000), 1.2 * rng.random(20_000) ** 0.5))
    add(hedge, LOW, (50, 110, 40))
    return np.vstack(parts), np.vstack(colours), np.concatenate(labels), lawn_area, hedge_area


def _refine(xyz, rgb, labels):
    sec = section_for(load_settings(), "outdoor")
    ctx = RefineContext(xyz.astype(np.float64), rgb, labels.copy(), OUT, None, sec, "outdoor")
    final, reports = run_rules(ctx)
    return final, {entry["rule"]: entry for entry in reports}


def test_lawn_rule_is_on_by_default():
    rule = section_for(load_settings(), "outdoor")["rules"]["vegetation_on_terrain"]
    assert rule["enabled"] is True and rule["target_class"] == "ground"


def test_lawn_becomes_ground_and_hedge_stays_low_vegetation():
    xyz, rgb, labels, lawn_area, hedge_area = _lawn_hedge_scene()
    final, reports = _refine(xyz, rgb, labels)
    n_bare = int((~lawn_area & ~hedge_area).sum())
    lawn = slice(n_bare, n_bare + int(lawn_area.sum()))
    hedge = slice(lawn.stop, len(xyz))
    assert reports["vegetation_on_terrain"]["changed_points"] > 0
    # the lawn interior (away from the hedge skirt buffer) is ground
    inner = (xyz[lawn, 0] < 20.5) & (xyz[lawn, 0] > 3)
    assert np.mean(final[lawn][inner] == GROUND) > 0.97
    # the hedge, its low skirt included, stays low vegetation
    assert np.mean(final[hedge] == LOW) > 0.97
    skirt = xyz[hedge, 2] <= 0.3
    assert skirt.sum() > 500 and np.mean(final[hedge][skirt] == LOW) > 0.95


def test_lawn_on_a_roof_is_no_ground():
    """Green roofs: low vegetation far above the terrain is never turned into ground."""
    xyz, rgb, labels, lawn_area, hedge_area = _lawn_hedge_scene(4)
    n_bare = int((~lawn_area & ~hedge_area).sum())
    roof = np.arange(n_bare, n_bare + int(lawn_area.sum()))
    roof = roof[xyz[roof, 0] < 9]  # a 6 m wide strip of the lawn lifted onto a 6 m high roof
    xyz = xyz.copy()
    xyz[roof, 2] += 6.0
    final, _ = _refine(xyz, rgb, labels)
    assert np.mean(final[roof] == GROUND) < 0.02


def _lawn_dtm(xyz, classes, rgb, config):
    marks = lawn_points(classes, rgb, config)
    bounds = (0.0, 0.0, SIZE, SIZE)
    ground_like = np.isin(classes, (c.GROUND, c.LOW_VEGETATION)) & (xyz[:, 2] < 0.3)
    dtm, _validity, _ = build_dtm_raster(xyz[ground_like], resolution=RES, bounds=bounds)
    new, mask, report = lawn_ground_dtm(dtm, bounds, RES, xyz[marks], xyz[ground_like], config=config)
    rows, cols = np.indices(new.shape)
    x, y = (cols + 0.5) * RES, SIZE - (rows + 0.5) * RES
    inside = (x > 5) & (x < 18) & (y > 5) & (y < 25)
    return marks, dtm, new, mask, report, inside


def _env_classes(labels):
    return np.where(labels == GROUND, c.GROUND, np.where(labels == LOW, c.LOW_VEGETATION, 0)).astype(np.uint16)


def test_terrain_takes_the_lowest_points_of_the_lawn():
    xyz, rgb, labels, _lawn_area, _hedge_area = _lawn_hedge_scene(5)
    config = c.load_drone_config()
    assert config["terrain"]["lawn_ground_percentile"] == 5.0 and config["terrain"]["lawn_min_excess_green"] is None
    # default: lawn cells marked by low vegetation, the terrain there is the low envelope (5 %), not the grass tops
    marks, dtm, new, mask, report, inside = _lawn_dtm(xyz, _env_classes(labels), rgb, config)
    assert report["cells"] > 0 and mask[inside].mean() > 0.95
    assert np.nanmean(dtm[inside]) > 0.05          # the median sits on the grass
    assert abs(np.nanmean(new[inside])) < 0.03     # the terrain lies at the soil, not on the grass
    # opt-in: after R3 the lawn is ground; its green points mark the lawn cells (brown bare ground does not)
    final, _ = _refine(xyz, rgb, labels)
    classes = _env_classes(final)
    opt_in = {**config, "terrain": {**config["terrain"], "lawn_min_excess_green": 0.05}}
    marks, dtm, new, mask, report, inside = _lawn_dtm(xyz, classes, rgb, opt_in)
    assert mask[inside].mean() > 0.95 and abs(np.nanmean(new[inside])) < 0.03
    assert not marks[(xyz[:, 0] > 25) & (classes == c.GROUND)].any()

