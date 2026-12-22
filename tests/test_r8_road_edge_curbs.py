# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""R8: curbs measured on the road edge where the curb class is missing (samcloud.environment.curbs.road_edge_curbs)."""
import numpy as np
import pytest

from samcloud.drone import contracts as c
from samcloud.environment import curbs as cb


def _street(profile, *, length=12.0, width=6.0, verge=1.5, spacing=0.04, noise=0.004, seed=3):
    """Road (class ROAD) for x < 0, the side (class SIDEWALK) for x >= 0; ``profile(x)`` gives the height across."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(-width, verge, spacing), np.arange(0.0, length, spacing))
    x, y = gx.ravel(), gy.ravel()
    z = profile(x) + rng.normal(0.0, noise, len(x))
    classes = np.where(x < 0.0, c.ROAD, c.SIDEWALK).astype(np.uint16)
    return c.PointSet(xyz=np.column_stack([x, y, z]), classes=classes)


def _rect(x):    # 12 cm rectangular curb face at x = 0
    return np.where(x >= 0.0, 0.12, 0.0)


def _sloped(x):  # 10 cm mountable curb rising over 0.3 m
    return np.clip(x / 0.3, 0.0, 1.0) * 0.10


def _measure(ps, **cfg):
    report: dict = {}
    axes = cb.road_edge_curbs(ps, [], {"from_road_edge": cfg} if cfg else {}, report=report)
    return axes, report["from_road_edge"]


@pytest.mark.parametrize("profile,top,sloped", [(_rect, 0.12, False), (_sloped, 0.10, True)])
def test_curb_is_measured_on_the_road_edge(profile, top, sloped):
    axes, stats = _measure(_street(profile))
    assert len(axes) == 1, stats
    pts = axes[0].points
    span = pts[:, 1].max() - pts[:, 1].min()
    assert span > 9.0                                  # along the whole edge (ring corners excepted)
    assert np.all(np.abs(pts[:, 0]) < 0.45)            # on the edge, not inside the road or the sidewalk
    assert np.median(pts[:, 2]) == pytest.approx(top, abs=0.02)
    assert axes[0].evidence.notes["source"] == "road_edge"
    assert (axes[0].evidence.notes["sloped_stations"] > 0) == sloped


@pytest.mark.parametrize("profile", [
    lambda x: np.zeros_like(x),                         # flush edge: no curb
    lambda x: np.where(x >= 0.0, 0.8, 0.0),             # wall / embankment: too high for a curb
    lambda x: 0.12 * np.clip(x / 1.5, 0.0, 1.0),        # gentle verge slope: transition too wide
])
def test_no_curb_without_a_curb_sized_short_rise(profile):
    axes, _stats = _measure(_street(profile))
    assert axes == []


def test_class_detected_curb_is_not_doubled():
    ps = _street(_rect)
    existing = c.CurbAxis(curb_id=0, points=np.array([[0.06, -1.0, 0.12], [0.06, 13.0, 0.12]]))
    assert cb.road_edge_curbs(ps, [existing], {}) == []


def test_curb_axes_adds_road_edge_curbs_and_can_switch_them_off():
    ps = _street(_rect)
    assert len(cb.curb_axes(ps, config={"curb": {}})) == 1
    assert cb.curb_axes(ps, config={"curb": {"from_road_edge": {"enabled": False}}}) == []
