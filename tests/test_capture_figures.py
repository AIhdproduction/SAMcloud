# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Geometry behind the capture guide figures: room height and overlap of consecutive photos."""

import numpy as np
import pytest

from samcloud.tools import capture_figures as figures


def test_floor_and_ceiling_ignore_other_classes():
    z = np.array([0.1, 0.1, 0.7, 2.6, 2.6])
    classes = np.array([figures.FLOOR_CLASS] * 2 + [17] + [figures.CEILING_CLASS] * 2)
    assert figures.floor_and_ceiling(z, classes) == pytest.approx((0.1, 2.6))


def test_overlap_matches_the_numbers_in_the_guides():
    # Mavic 3E at 50 m: 53.1 m along the flight, 10.6 m spacing gives 80 %; the 11.3 m ridge gets less.
    assert 50 * figures.M3E_ALONG == pytest.approx(53.1, abs=0.05)
    assert 50 * figures.M3E_ACROSS == pytest.approx(70.9, abs=0.05)
    assert figures.overlap(10.62, 50, figures.M3E_ALONG) == pytest.approx(0.80, abs=0.001)
    assert figures.overlap(10.62, 50 - 11.3, figures.M3E_ALONG) == pytest.approx(0.74, abs=0.005)
    # second height: 63.7 m along, 12.7 m photo and 25.5 m line spacing
    second = figures.DRONE_HEIGHTS[1]
    assert (0.2 * second * figures.M3E_ALONG, 0.3 * second * figures.M3E_ACROSS) == pytest.approx((12.7, 25.5), abs=0.05)
    # phone at 1.5 m
    assert [round(figures.overlap(step, 1.5, figures.PHONE_ACROSS), 2) for step in (0.20, 0.30, 0.43, 0.65)] == [
        0.91, 0.86, 0.80, 0.70]
    assert figures.overlap(100, 1.5, figures.PHONE_ACROSS) == 0
