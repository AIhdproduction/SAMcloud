# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The stairs terrain source works tiled on sites whose height raster exceeds ``max_cells``."""

from __future__ import annotations

import numpy as np

from samcloud.outdoor_model import stairs

from test_k10b_outdoor_stairs import stair_cloud

TILED = {"terrain": {"max_cells": 160_000, "max_extent_m": 4.0}}   # 400 x 400 cell window, core 224 cells = 11.2 m


def _site(stair_x: float, seed: int = 4) -> np.ndarray:
    """60 x 20 m flat ground (raster 1200 x 400 cells > 160k) with one flight (0.16 rise / 0.30 tread), foot at ``stair_x``."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(0.0, 60.0, 0.05), np.arange(10.0, 30.0, 0.05))
    ground = np.column_stack([gx.ravel(), gy.ravel(), rng.normal(0.0, 0.004, gx.size)])
    xyz, _ = stair_cloud(0.0, n=5, riser=0.16, tread=0.30)
    xyz = xyz + np.array([stair_x - 10.0, 0.0, 0.0])
    keep = ~((ground[:, 0] > stair_x - 1.4) & (ground[:, 0] < stair_x + 2.6) & (np.abs(ground[:, 1] - 20.0) < 1.0))
    return np.vstack([ground[keep], xyz])


def _stairs(xyz, config):
    return stairs.detect_stairs(xyz, None, config=config).elements


def test_big_site_is_tiled_and_the_stair_is_found(caplog):
    elements = _stairs(_site(40.0), TILED)
    assert "skipped" not in caplog.text
    assert len(elements) == 1
    p = elements[0].params
    assert p.step_count == 5 and abs(p.start[0] - 40.0) < 0.2 and abs(p.start[1] - 20.0) < 0.2


def test_stair_across_a_tile_border_is_found_once():
    # the tile border (core 11.2 m from the site minimum) at x = 22.4 cuts the flight (foot 21.8 .. top 23.0)
    elements = _stairs(_site(21.8), TILED)
    assert len(elements) == 1
    assert abs(elements[0].params.start[0] - 21.8) < 0.2


def test_small_raster_equals_untiled_result():
    for x in (21.8, 40.0):
        site = _site(x)
        untiled = _stairs(site, {})              # default max_cells: one raster
        tiled = _stairs(site, TILED)
        assert len(untiled) == len(tiled) == 1
        a, b = untiled[0].params, tiled[0].params
        assert a.step_count == b.step_count and np.allclose(a.start, b.start, atol=1e-6)
        assert abs(a.riser_height - b.riser_height) < 1e-6 and abs(a.direction - b.direction) < 1e-6
