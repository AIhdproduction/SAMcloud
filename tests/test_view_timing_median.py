# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""row_nanmedian equals np.nanmedian exactly; the view timing log only prints and never changes results."""

import warnings

import numpy as np
import pytest

import samcloud.engine.classify as classify
from samcloud.engine.classify import depth_consistent_probs, log_view_timing, row_nanmedian


def _nanmedian(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
        return np.nanmedian(values, axis=1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("width", [1, 2, 81, 700])
def test_row_nanmedian_equals_numpy(dtype, width):
    rng = np.random.default_rng(width)
    values = (rng.random((3000, width)) * 30 + 0.5).astype(dtype)
    values[:, : width // 2] = np.round(values[:, : width // 2], 1)  # repeated values: ties in the middle
    values[rng.random(values.shape) < 0.45] = np.nan
    values[0] = np.nan  # all-NaN row
    values[1, 0] = np.inf
    values[2] = 7.0
    got = row_nanmedian(values)
    want = _nanmedian(values)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)  # bit-identical, NaN where numpy gives NaN


def test_row_nanmedian_without_columns():
    assert np.isnan(row_nanmedian(np.zeros((4, 0), np.float32))).all()


def test_depth_check_identical_with_numpy_median(monkeypatch):
    rng = np.random.default_rng(5)
    height, width, count = 120, 160, 4000
    labels = rng.integers(0, 4, size=(height, width)).astype(np.uint8)
    depth = (rng.random((60, 80)) * 6 + 1).astype(np.float32)
    depth[rng.random(depth.shape) < 0.2] = 0.0
    ui = rng.integers(0, width, count)
    vi = rng.integers(0, height, count)
    z = (rng.random(count) * 6 + 1).astype(np.float32)
    probs = rng.random((count, 4)).astype(np.float32)
    fast = probs.copy()
    stats_fast = depth_consistent_probs(fast, ui, vi, z, labels, depth, 0.3)
    monkeypatch.setattr(classify, "row_nanmedian", _nanmedian)
    slow = probs.copy()
    stats_slow = depth_consistent_probs(slow, ui, vi, z, labels, depth, 0.3)
    assert stats_fast == stats_slow and stats_fast["class_removed"] > 0
    np.testing.assert_array_equal(fast, slow)


def test_log_view_timing_only_slow_or_every_25th(capsys):
    times = {"score": 3.0, "refine": 1.0, "check": 0.5}
    stats = {"points": 10, "tiles": 12, "masks": 900, "masks_used": 400, "capped_tiles": 2, "instance_seconds": 1.5}
    assert not log_view_timing(3, 100, "a.jpg", 10, times, 4.5, stats)
    assert capsys.readouterr().out == ""
    assert log_view_timing(25, 100, "b.jpg", 10, times, 4.5, stats)
    out = capsys.readouterr().out
    assert "View 25/100 b.jpg" in out and "12 tiles" in out and "900 instance masks (400 used, 2 tile(s) capped)" in out
    assert log_view_timing(7, 100, "c.jpg", 1234, times, 130.0, None)
    out = capsys.readouterr().out
    assert "1,234 points" in out and "total 130.0 s" in out
