# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Multi-band trunk diameter: circle fits on several height slices, median of the agreeing slices."""
from __future__ import annotations

import numpy as np

from samcloud.drone.contracts import PointSet
from samcloud.environment.vegetation import detect_trees, trunk_diameter_bands
from test_environment_vegetation import build, dtm, make_tree


def _trunk(rng, radius=0.15, z0=0.0, z1=2.8, n=2500, noise=0.01):
    ang = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(z0, z1, n)
    pts = np.column_stack([radius * np.cos(ang), radius * np.sin(ang), z])
    return pts + rng.normal(0, noise, pts.shape)


def test_bands_measure_the_diameter_and_report_the_slices():
    rng = np.random.default_rng(1)
    result = trunk_diameter_bands(_trunk(rng), (0.0, 0.0), 0.0)
    assert result is not None
    diameter, rms, info = result
    assert abs(diameter - 0.30) < 0.02 and rms < 0.02
    assert info["bands"] >= 5 and info["spread"] < 0.2 and len(info["band_diameters_m"]) == info["bands"]


def test_a_branch_stub_or_one_wrong_slice_does_not_decide():
    rng = np.random.default_rng(2)
    trunk = _trunk(rng)
    stub = np.column_stack([rng.uniform(0.1, 0.9, 700), rng.normal(0, 0.01, 700), rng.uniform(1.0, 1.6, 700)])  # a branch in the old band
    diameter, _rms, info = trunk_diameter_bands(np.vstack([trunk, stub]), (0.0, 0.0), 0.0)
    assert abs(diameter - 0.30) < 0.03 and info["bands"] >= 3


def test_too_few_slices_or_no_circle_gives_none():
    rng = np.random.default_rng(3)
    assert trunk_diameter_bands(_trunk(rng, z1=0.7), (0.0, 0.0), 0.0) is None          # only two slices
    wall = np.column_stack([rng.uniform(-0.5, 0.5, 3000), np.zeros(3000), rng.uniform(0.3, 2.5, 3000)])
    assert trunk_diameter_bands(wall + rng.normal(0, 0.005, wall.shape), (0.0, 0.0), 0.0) is None   # a flat wall is no trunk
    assert trunk_diameter_bands(_trunk(rng), (0.0, 0.0), 0.0, {"multi_band": {"enabled": False}}) is None


def test_the_terrain_height_is_subtracted():
    rng = np.random.default_rng(4)
    raised = _trunk(rng) + np.array([0.0, 0.0, 5.0])
    assert abs(trunk_diameter_bands(raised, (0.0, 0.0), 5.0)[0] - 0.30) < 0.02


def test_detect_trees_uses_the_bands_and_notes_them():
    rng = np.random.default_rng(5)
    ps = build([make_tree(rng, 0.0, 0.0, trunk_r=0.20)])
    tree = detect_trees(ps, dtm)[0]
    assert tree.status == "ok" and tree.trunk_measured and abs(tree.trunk_diameter_m - 0.40) < 0.04
    assert tree.evidence.notes["trunk_fit"] == "bands" and tree.evidence.notes["trunk_bands"] >= 3
