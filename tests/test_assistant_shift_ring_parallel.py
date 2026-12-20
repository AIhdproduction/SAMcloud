# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shifting a room edge next to a nearly parallel neighbour edge must not create a far-away corner."""

from __future__ import annotations

import math

import numpy as np

from samcloud.assistant.edits import _shift_ring


def _area(ring: list[list[float]]) -> float:
    xy = np.asarray(ring, dtype=float)
    x, y = xy[:, 0], xy[:, 1]
    return abs(0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ring(slope_deg: float) -> list[list[float]]:
    rise = 10.0 * math.tan(math.radians(slope_deg))
    return [[0.0, 0.1], [5.0, 0.1], [15.0, 0.1 + rise], [15.0, 5.0], [0.0, 5.0]]


def _shift(ring, y0, delta):
    return _shift_ring(ring, np.array([0.0, y0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 5.0, 0.1,
                       (delta, 0.0, 0.0), 0.05, 0.1)


def test_nearly_parallel_neighbour_keeps_corners_near_the_ring():
    for slope in (0.3, 1.0, 1.9):
        ring = _ring(slope)
        moved, changed = _shift(ring, 0.0, 0.2)
        assert changed
        xy = np.asarray(moved)
        assert np.all(np.isfinite(xy))
        lo, hi = np.asarray(ring).min(axis=0) - 3.0, np.asarray(ring).max(axis=0) + 3.0
        assert np.all(xy >= lo) and np.all(xy <= hi)


def test_shift_forth_and_back_restores_area():
    ring = _ring(1.0)
    original = _area(ring)
    forth, _ = _shift(ring, 0.0, 0.2)
    assert abs(_area(forth) - original) > 1e-3  # the edit really changed the room
    back, _ = _shift(forth, 0.2, -0.2)
    assert abs(_area(back) - original) / original < 1e-6
