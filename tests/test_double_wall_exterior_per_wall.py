# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Storey-wide exterior thickness is measured per wall (``DoubleWallSettings.exterior_per_wall``).

Case behind it (MoGe-2 depth, test home): two measured exterior walls, a 0.155 m pair over 1.0 m (only 4 samples on the
exterior run) and a real 0.406 m wall over 0.4 m (8 samples).  The old sample median took 0.406 m for EVERY exterior wall of
the storey.  Per wall the longer measured wall wins; the thick wall keeps its thickness only for itself.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from samcloud.ortho.vector.double_walls import (
    DoubleWallSettings,
    WallRun,
    _Face,
    _Samples,
    _assign_thickness,
    _learn_thickness,
)

SETTINGS = DoubleWallSettings(double_line=True)
OLD = replace(SETTINGS, exterior_per_wall=False)
STEP = 0.05


def _wall(index: int, thickness: float, overlap: float, exterior_part: float, length: float = 3.0):
    """One measured wall: exterior face ``2*index`` (run over ``length``, the pair overlaps it on ``exterior_part``) and its
    partner face ``2*index+1`` (interior run, the pair overlaps it on ``overlap``)."""
    outer, inner = 2 * index, 2 * index + 1
    along = np.arange(0.0, length, STEP) + STEP / 2.0
    nothing = np.full(len(along), np.nan)
    void = np.zeros(len(along), dtype=bool)
    outer_pair = np.where(along < exterior_part, thickness, np.nan)
    inner_pair = np.where(along < overlap, thickness, np.nan)
    samples = {outer: _Samples(along, outer_pair, nothing, void), inner: _Samples(along, inner_pair, nothing, void)}
    runs = [WallRun(outer, 0.0, length, 0.0, "exterior", "pending"), WallRun(inner, 0.0, length, 0.0, "interior", "pending")]
    pairs = {outer: [(0.0, overlap, thickness, inner, True)], inner: [(0.0, overlap, thickness, outer, True)]}
    return samples, runs, pairs


def _storey(walls: list[tuple[float, float, float]]):
    samples: dict[int, _Samples] = {}
    runs: list[WallRun] = []
    pairs: dict[int, list] = {}
    for index, (thickness, overlap, exterior_part) in enumerate(walls):
        wall_samples, wall_runs, wall_pairs = _wall(index, thickness, overlap, exterior_part)
        samples.update(wall_samples)
        runs.extend(wall_runs)
        pairs.update(wall_pairs)
    return [samples[index] for index in range(len(samples))], runs, pairs


def test_a_single_thick_wall_among_normal_walls_does_not_set_the_exterior_thickness() -> None:
    # three normal exterior walls (0.15 m, measured over 0.8 m, 3 samples each on the exterior run) and one real thick wall
    # (0.41 m over 0.6 m, 12 samples on the exterior run): the old sample median takes the thick wall for the whole storey
    walls = [(0.150, 0.8, 0.15), (0.152, 0.8, 0.15), (0.149, 0.8, 0.15), (0.410, 0.6, 0.60)]
    samples, runs, pairs = _storey(walls)
    _interior, old_value, old_stats = _learn_thickness(runs, samples, pairs, 1.0, OLD)
    assert old_stats["double_wall_exterior_measured"] is True and old_value == pytest.approx(0.410)
    _interior, value, stats = _learn_thickness(runs, samples, pairs, 1.0, SETTINGS)
    assert stats["double_wall_exterior_measured"] is True
    assert 0.149 <= value <= 0.152
    assert stats["double_wall_exterior_source"] == "per-wall"
    assert len(stats["double_wall_exterior_walls_m"]) == 4


def test_the_test_home_case_takes_the_longer_measured_wall() -> None:
    # reconstructed MoGe-2 case: 0.155 m pair over 1.0 m (4 exterior samples), 0.406 m pair over 0.4 m (8 exterior samples)
    samples, runs, pairs = _storey([(0.155, 1.0, 0.2), (0.406, 0.4, 0.4)])
    _interior, old_value, _ = _learn_thickness(runs, samples, pairs, 1.0, OLD)
    _interior, value, stats = _learn_thickness(runs, samples, pairs, 1.0, SETTINGS)
    assert old_value == pytest.approx(0.406)
    assert value == pytest.approx(0.155) and value <= 0.20
    assert stats["double_wall_exterior_walls_m"] == [[0.155, 1.0], [0.406, 0.4]]


def test_the_thick_wall_keeps_its_own_thickness() -> None:
    walls = [(0.150, 0.8, 0.15), (0.152, 0.8, 0.15), (0.149, 0.8, 0.15), (0.410, 0.6, 0.60)]
    samples, runs, pairs = _storey(walls)
    # an unmeasured exterior wall elsewhere on the storey takes the learned exterior thickness
    along = np.arange(0.0, 3.0, STEP) + STEP / 2.0
    nothing = np.full(len(along), np.nan)
    samples.append(_Samples(along, nothing, nothing, np.zeros(len(along), dtype=bool)))
    plain = WallRun(len(samples) - 1, 0.0, 3.0, 0.0, "exterior", "pending")
    runs.append(plain)
    faces = [_Face(index, np.array([0.0, float(index)]), np.array([3.0, float(index)]), {"_source": "measured"}, side=1) for index in range(len(samples))]
    interior, exterior, _stats = _learn_thickness(runs, samples, pairs, 1.0, SETTINGS)
    _assign_thickness(runs, faces, samples, {}, interior, exterior, 1.0, SETTINGS, pairs)
    thick_runs = [run for run in runs if run.face in (6, 7)]
    assert thick_runs and all(run.thickness == pytest.approx(0.410) for run in thick_runs)
    assert plain.thickness == pytest.approx(exterior) and 0.149 <= plain.thickness <= 0.152


@pytest.mark.parametrize(
    "walls",
    [
        [(0.172, 2.6, 2.6)],                                          # one measured wall (V2 Large test home)
        [(0.150, 0.8, 0.5), (0.160, 1.2, 0.8), (0.155, 0.5, 0.4)],   # several agreeing walls (one cluster)
        [(0.240, 1.0, 1.0), (0.255, 2.0, 0.6)],                      # thicker, agreeing walls
    ],
)
def test_normal_walls_give_the_same_exterior_thickness_as_before(walls: list[tuple[float, float, float]]) -> None:
    samples, runs, pairs = _storey(walls)
    old = _learn_thickness(runs, samples, pairs, 1.0, OLD)
    new = _learn_thickness(runs, samples, pairs, 1.0, SETTINGS)
    assert new[1] == old[1]
    assert new[0] == old[0]
    assert new[2] == old[2]  # no per-wall stats: nothing changed
