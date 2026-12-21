# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Good / bad tests of the outdoor drone point-cloud realism checks
(:mod:`samcloud.assistant.quality.realism_checks`): ``_curb_fit`` (curb code 74), ``_manhole_fit`` (75),
``_tree_fit`` (canopy 5 / trunk 95), their aggregate ``check_object_point_fit``, ``check_facade_fit``
(codes 6/104 against vertical wall triangles) and ``check_roof_fit_strict`` (ROOF_CODES on the 0.5 m grid,
p90 tolerance 0.12 / 0.30 m).

Synthetic duck scenes and classified clouds only: real element classes from ``samcloud.bim.core.model``,
seeded ``numpy`` noise and no coordinate on the 0.5 m grid.  Every check is measured once with the element
placed on its points (good score) and once with the element shifted off its points (the score must drop and
``passed`` must flip).  The cloud is sorted by x because ``outdoor_fit._points`` binary-searches the x column
(``np.searchsorted``).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.assistant.quality import realism_checks
from samcloud.assistant.quality.outdoor import OutdoorContext
from samcloud.bim.core.model import (
    BuildingElement,
    BuildingParams,
    CurbElement,
    CurbParams,
    ManholeElement,
    ManholeParams,
    TreeElement,
    TreeParams,
)

# --------------------------------------------------------------------------------------------------------- helpers


def make_cloud(*parts):
    """``(xyz, codes)`` parts -> one classified cloud, sorted by x (outdoor_fit._points uses searchsorted)."""
    xyz = np.vstack([part[0] for part in parts]).astype(np.float64)
    classes = np.concatenate([part[1] for part in parts]).astype(np.int64)
    order = np.argsort(xyz[:, 0], kind="stable")
    return SimpleNamespace(xyz=xyz[order], classes=classes[order])


def ctx_of(elements, *parts):
    """An :class:`OutdoorContext` duck scene whose cached_property ``cloud`` is overridden in ``__dict__``."""
    scene = SimpleNamespace(
        elements={element.id: element for element in elements},
        settings=SimpleNamespace(origin_offset=(0.0, 0.0, 0.0)),
    )
    ctx = OutdoorContext(scene=scene, project=None)
    ctx.__dict__["cloud"] = make_cloud(*parts)
    return ctx


def box_building(element_id, x0, y0, x1, y1, z0, z1):
    """Closed box: bottom role 0, four vertical walls role 1 (two triangles each), flat roof role 2."""
    vertices = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    triangles = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    roles = [0, 0, 2, 2]
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        triangles += [(a, b, b + 4), (a, b + 4, a + 4)]
        roles += [1, 1]
    return BuildingElement(
        id=element_id,
        params=BuildingParams(vertices=vertices, triangles=triangles, face_roles=roles),
    )


# ---------------------------------------------------------------------------------------------------------- curb
CURB_Y = 0.17


def curb_points(seed=101, y=CURB_Y, count=800):
    """A straight curb (class 74) along x = 0.13..9.87 at y = 0.17 with a few centimetres of noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.13, 9.87, count)
    yy = y + rng.normal(0.0, 0.015, count)
    z = rng.uniform(0.0, 0.25, count)
    return np.column_stack((x, yy, z)), np.full(count, realism_checks.CURB_CODE)


def curb_element(y=CURB_Y):
    return CurbElement(
        id="curb-1", params=CurbParams(axis=[(0.13, y, 0.15), (9.87, y, 0.15)])
    )


def test_curb_fit_scores_the_axis_on_its_points_and_penalises_a_shift():
    cloud = make_cloud(curb_points())
    good, good_text = realism_checks._curb_fit(cloud, curb_element())
    assert good >= 0.95
    assert "cm from its curb points" in good_text
    # a 0.6 m shift stays inside the 1 m corridor, so the median offset is measured and ramps the score to 0
    bad, bad_text = realism_checks._curb_fit(cloud, curb_element(CURB_Y + 0.6))
    assert bad <= 0.05
    assert bad < good
    assert "60 cm" in bad_text


# ------------------------------------------------------------------------------------------------------- manhole
MANHOLE_XY = (5.13, 4.17)


def manhole_points(seed=202, count=220):
    """A round manhole cover (class 75) of ~0.7 m around (5.13, 4.17)."""
    rng = np.random.default_rng(seed)
    r = 0.35 * np.sqrt(rng.uniform(0.0, 1.0, count))
    a = rng.uniform(0.0, 2.0 * np.pi, count)
    x = MANHOLE_XY[0] + r * np.cos(a) + rng.normal(0.0, 0.01, count)
    y = MANHOLE_XY[1] + r * np.sin(a) + rng.normal(0.0, 0.01, count)
    z = 0.05 + rng.normal(0.0, 0.005, count)
    return np.column_stack((x, y, z)), np.full(count, realism_checks.MANHOLE_CODE)


def manhole_element(cx=MANHOLE_XY[0], cy=MANHOLE_XY[1]):
    return ManholeElement(
        id="manhole-1", params=ManholeParams(center=(cx, cy, 0.05), diameter=0.7)
    )


def test_manhole_fit_scores_the_cover_centre_and_penalises_a_shift():
    cloud = make_cloud(manhole_points())
    good, good_text = realism_checks._manhole_fit(cloud, manhole_element())
    assert good >= 0.95
    assert "centre of its manhole points" in good_text
    # the 0.7 m shifted cover is still inside the +/-1.5 m query box: the offset is measured, past the 0.6 m zero
    bad, _bad_text = realism_checks._manhole_fit(
        cloud, manhole_element(MANHOLE_XY[0] + 0.7, MANHOLE_XY[1])
    )
    assert bad <= 0.05
    assert bad < good


# ---------------------------------------------------------------------------------------------------------- tree
TRUNK_XY = (12.13, 18.27)


def tree_points(seed=303, canopy=800, trunk=120):
    """Canopy (class 5) as a 2 m disc up to ~8 m high plus trunk points (class 95) around (12.13, 18.27)."""
    rng = np.random.default_rng(seed)
    r = 2.0 * np.sqrt(rng.uniform(0.0, 1.0, canopy))
    a = rng.uniform(0.0, 2.0 * np.pi, canopy)
    cx = TRUNK_XY[0] + r * np.cos(a) + rng.normal(0.0, 0.03, canopy)
    cy = TRUNK_XY[1] + r * np.sin(a) + rng.normal(0.0, 0.03, canopy)
    cz = rng.uniform(4.5, 8.0, canopy)
    tr = 0.15 * np.sqrt(rng.uniform(0.0, 1.0, trunk))
    ta = rng.uniform(0.0, 2.0 * np.pi, trunk)
    tx = TRUNK_XY[0] + tr * np.cos(ta)
    ty = TRUNK_XY[1] + tr * np.sin(ta)
    tz = rng.uniform(0.1, 4.6, trunk)
    xyz = np.vstack([np.column_stack((cx, cy, cz)), np.column_stack((tx, ty, tz))])
    codes = np.concatenate([np.full(canopy, 5), np.full(trunk, 95)])
    return xyz, codes


def tree_element(xy=TRUNK_XY, height=8.0):
    return TreeElement(
        id="tree-1",
        params=TreeParams(
            trunk_xy=xy,
            base_z=0.0,
            height=height,
            crown_diameter=4.0,
            trunk_diameter=0.3,
        ),
    )


def test_tree_fit_scores_canopy_and_trunk_and_penalises_shift_or_wrong_height():
    cloud = make_cloud(tree_points())
    good, _good_text = realism_checks._tree_fit(cloud, tree_element())
    # the trunk centre sits on its points and base_z + height (8 m) matches the measured crown top
    assert good >= 0.95
    shifted, _text = realism_checks._tree_fit(
        cloud, tree_element(xy=(TRUNK_XY[0] + 1.5, TRUNK_XY[1]))
    )
    taller, _text = realism_checks._tree_fit(cloud, tree_element(height=11.0))
    both, _text = realism_checks._tree_fit(
        cloud, tree_element(xy=(TRUNK_XY[0] + 1.5, TRUNK_XY[1]), height=11.0)
    )
    assert (
        shifted < good - 0.2
    )  # the crown centre 1.5 m off drags the position half of the score down
    assert (
        taller < good - 0.2
    )  # the top 3 m above its points zeroes the height half of the score
    assert taller == pytest.approx(0.5, abs=0.1)
    assert both < shifted and both < taller
    assert both <= 0.35


# ----------------------------------------------------------------------------- aggregate: object point fit
def test_object_point_fit_passes_when_every_object_sits_on_its_points():
    ctx = ctx_of(
        [curb_element(), manhole_element(), tree_element()],
        curb_points(),
        manhole_points(),
        tree_points(),
    )
    check = realism_checks.check_object_point_fit(ctx)
    assert check.id == "outdoor.object_point_fit"
    assert check.score >= 0.95 and check.passed
    assert check.element_ids == []
    assert check.metrics["objects"] == 3
    assert set(check.metrics["per_kind"]) == {"curb", "manhole", "tree"}
    assert all(value >= 0.95 for value in check.metrics["per_kind"].values())


def test_object_point_fit_flags_shifted_curb_manhole_and_tree():
    ctx = ctx_of(
        [
            curb_element(CURB_Y + 0.6),
            manhole_element(MANHOLE_XY[0] + 0.7, MANHOLE_XY[1]),
            tree_element(xy=(TRUNK_XY[0] + 1.5, TRUNK_XY[1]), height=11.0),
        ],
        curb_points(),
        manhole_points(),
        tree_points(),
    )
    check = realism_checks.check_object_point_fit(ctx)
    assert not check.passed
    assert check.score <= 0.35
    assert set(check.element_ids) == {"curb-1", "manhole-1", "tree-1"}
    assert {finding["kind"] for finding in check.metrics["findings"]} == {
        "curb",
        "manhole",
        "tree",
    }


# ------------------------------------------------------------------------------------------------ facade fit
FACADE_BOX = (
    2.13,
    1.17,
    12.13,
    7.17,
)  # 10 x 6 m footprint, 3 m high, off the 0.5 m grid


def facade_points(seed=404, count=600):
    """Class 6 points on the south wall plane (y = 1.17), kept > 1.5 m away from the side walls so that only
    the south wall triangles come within FACADE_NEAR_M (1.0 m) of the points."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, _y1 = FACADE_BOX
    x = rng.uniform(x0 + 1.5, x1 - 1.5, count)
    y = y0 + rng.normal(0.0, 0.01, count)  # |offset| ~ 0 from the wall plane
    z = rng.uniform(0.3, 2.7, count)
    return np.column_stack((x, y, z)), np.full(count, 6)


def test_facade_fit_scores_the_wall_on_its_points_and_penalises_a_shift():
    x0, y0, x1, y1 = FACADE_BOX
    points = facade_points()
    good = realism_checks.check_facade_fit(
        ctx_of([box_building("bld-facade", x0, y0, x1, y1, 0.0, 3.0)], points)
    )
    assert good.id == "outdoor.facade_fit"
    assert good.score >= 0.85 and good.passed and good.element_ids == []
    assert abs(good.metrics["facades"]["bld-facade"]["median_offset_m"]) <= 0.05
    # shift the building 0.5 m perpendicular to the point-carrying wall: the wall plane moves off its points
    # (still inside FACADE_NEAR_M, so it is measured) and past FACADE_ZERO_M (0.35), so the area scores 0
    bad = realism_checks.check_facade_fit(
        ctx_of(
            [box_building("bld-facade", x0, y0 + 0.5, x1, y1 + 0.5, 0.0, 3.0)], points
        )
    )
    assert bad.score < good.score and bad.score < 0.85
    assert not bad.passed and bad.element_ids == ["bld-facade"]
    assert bad.metrics["facades"]["bld-facade"]["median_offset_m"] == pytest.approx(
        0.5, abs=0.05
    )


# --------------------------------------------------------------------------------------------- roof fit strict
ROOF_BOX = (20.13, 6.17, 32.13, 14.17)  # 12 x 8 m footprint, off the 0.5 m grid


def roof_points(seed=505, count=3000, z=3.0):
    """Jittered class 6 roof points on z ~ 3.0 (sigma 0.01), inset from the eaves, not on cell boundaries."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = ROOF_BOX
    x = rng.uniform(x0 + 0.15, x1 - 0.15, count)
    y = rng.uniform(y0 + 0.15, y1 - 0.15, count)
    zz = z + rng.normal(0.0, 0.01, count)
    return np.column_stack((x, y, zz)), np.full(count, 6)


def test_roof_fit_strict_scores_a_flat_roof_and_penalises_raised_or_lowered_roof():
    x0, y0, x1, y1 = ROOF_BOX
    points = roof_points()
    good = realism_checks.check_roof_fit_strict(
        ctx_of([box_building("bld-roof", x0, y0, x1, y1, 0.0, 3.0)], points)
    )
    assert good.id == "outdoor.roof_fit_strict"
    assert good.score >= 0.85 and good.passed and good.element_ids == []
    stats = good.metrics["roofs"]["bld-roof"]
    assert stats["cells"] >= 8  # enough valid 0.5 m cells with >= 3 points each
    assert stats["p90_m"] <= realism_checks.ROOF_P90_GOOD_M
    # every roof vertex 0.3 m too high / too low: the p90 deviation lands at ~0.3 m, far past the 0.12 m tolerance
    raised = realism_checks.check_roof_fit_strict(
        ctx_of([box_building("bld-roof", x0, y0, x1, y1, 0.0, 3.3)], points)
    )
    lowered = realism_checks.check_roof_fit_strict(
        ctx_of([box_building("bld-roof", x0, y0, x1, y1, 0.0, 2.7)], points)
    )
    for check, bias_sign in ((raised, -1.0), (lowered, +1.0)):
        assert check.score < good.score
        assert not check.passed and check.element_ids == ["bld-roof"]
        roof = check.metrics["roofs"]["bld-roof"]
        assert roof["p90_m"] == pytest.approx(0.3, abs=0.05)
        assert roof["p90_m"] > realism_checks.ROOF_P90_GOOD_M
        assert (
            roof["bias_m"] * bias_sign > 0.2
        )  # the roof sits above (raised) / below (lowered) its points
