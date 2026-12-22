# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tree position and crown shape taken from the tree's own points.

* Position: a tree stands where its trunk meets the ground.  The centre of the lowest trunk slice (not the mean of the
  whole trunk, which a leaning trunk or a branch drags sideways) is the trunk base, snapped to the terrain height.
* Crown: a profile of four horizontal rings (+ top pole, bottom pole or flat base) measured from the crown points,
  each ring with its own half widths along x / y and its own centre, so a one-sided or leaning crown stays one-sided.
  Too few points -> nothing is invented, the stylised crown shape (marked ASSUMED by the builder) stays.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from samcloud.bim.core.ifc.outdoor_props import _crown_extent
from samcloud.drone.contracts import Evidence, TreeInstance

logger = logging.getLogger(__name__)

DtmSampler = Callable[[np.ndarray], np.ndarray]

TRUNK_SEARCH_M = 1.0         # trunk base points are looked for this close to the detected trunk position
TRUNK_SLICE_M = 0.5          # thickness of the lowest slice that gives the trunk base
TRUNK_LOW_MAX_M = 1.5        # the lowest point must be this close to the terrain, else the base is hidden (not measured)
TRUNK_MIN_POINTS = 8         # points in the base slice
TRUNK_COMPACT_M = 0.5        # a trunk slice is compact: >= TRUNK_COMPACT_SHARE of its points within this of the median
TRUNK_COMPACT_SHARE = 0.7    # (a wide ring of low branches or a hedge is no trunk)
CROWN_MIN_POINTS = 150       # crown points needed for a measured profile
RING_MIN_POINTS = 20         # points per ring window
RING_FRACTIONS = (0.125, 0.375, 0.625, 0.875)   # ring heights (fraction of the crown height above its base); window = +-RING_HALF
RING_HALF = 0.125            # (4 rings: with 3 a round crown was covered to only ~80 %, with 4 to >= 93 % in the synthetic checks)
RING_EDGE_PERCENTILE = 1.0   # extent = p1..p99 of a window (the crown edge; a flying leaf does not widen it)
FLAT_BASE_RATIO = 0.6        # lowest ring this wide (vs the widest) -> flat crown base at h = 0, else it closes in a pole
TOP_WINDOW = 0.9             # the top pole sits at the centroid of the points above this height fraction
MAX_CROWN_RADIUS_M = 20.0    # plausibility limit (the IFC plausibility check allows 40 m crowns)


def trunk_base(points: np.ndarray, near_xy: Sequence[float], ground_z: float) -> tuple[tuple[float, float], int] | None:
    """Centre ``(x, y)`` and point count of the lowest trunk slice near ``near_xy``; None when the base is not seen.

    ``points`` are the tree's points (N, 3), ``ground_z`` the terrain height at ``near_xy``."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    near = pts[np.hypot(pts[:, 0] - near_xy[0], pts[:, 1] - near_xy[1]) <= TRUNK_SEARCH_M]
    if len(near) < TRUNK_MIN_POINTS:
        return None
    z = near[:, 2] - float(ground_z)
    z_low = float(np.percentile(z, 2))
    if z_low > TRUNK_LOW_MAX_M:
        return None
    base = near[z <= z_low + TRUNK_SLICE_M][:, :2]
    if len(base) < TRUNK_MIN_POINTS:
        return None
    median = np.median(base, axis=0)
    close = base[np.hypot(base[:, 0] - median[0], base[:, 1] - median[1]) <= TRUNK_COMPACT_M]
    if len(close) < TRUNK_COMPACT_SHARE * len(base):
        return None
    centre = close.mean(axis=0)
    return (float(centre[0]), float(centre[1])), int(len(close))


def _extent(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [RING_EDGE_PERCENTILE, 100.0 - RING_EDGE_PERCENTILE])
    return float(lo), float(hi)


def crown_profile(
    points: np.ndarray, centre_xy: Sequence[float], crown_base: float, crown_height: float,
) -> list[tuple[float, float, float, float, float]] | None:
    """Profile rows ``(h, rx, ry, dx, dy)`` (see :func:`samcloud.bim.core.ifc.shapes.crown_profile_mesh`; 4 rings = 96
    triangles) of the crown
    points between ``crown_base`` and ``crown_base + crown_height``; None when there are too few points in a ring."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if crown_height <= 0 or len(pts) < CROWN_MIN_POINTS:
        return None
    h = (pts[:, 2] - crown_base) / crown_height
    inside = (h >= -0.02) & (h <= 1.02)
    pts, h = pts[inside], h[inside]
    rings: list[tuple[float, float, float, float, float]] = []
    for fraction in RING_FRACTIONS:
        window = pts[np.abs(h - fraction) <= RING_HALF]
        if len(window) < RING_MIN_POINTS:
            return None
        (x0, x1), (y0, y1) = _extent(window[:, 0]), _extent(window[:, 1])
        rings.append((fraction, (x1 - x0) / 2.0, (y1 - y0) / 2.0, (x0 + x1) / 2.0 - centre_xy[0], (y0 + y1) / 2.0 - centre_xy[1]))
    top = pts[h >= TOP_WINDOW]
    top_dx, top_dy = ((float(top[:, 0].mean() - centre_xy[0]), float(top[:, 1].mean() - centre_xy[1])) if len(top) >= 5 else (0.0, 0.0))
    widest = max(max(r[1], r[2]) for r in rings)
    if widest <= 0.05 or widest > MAX_CROWN_RADIUS_M:
        return None
    first = rings[0]
    if (first[1] + first[2]) / 2.0 >= FLAT_BASE_RATIO * widest:
        rings[0] = (0.0, *first[1:])                    # wide lowest ring: a flat base at the crown base
        rows = rings
    else:
        base = pts[h <= 0.1]
        base_dx, base_dy = ((float(base[:, 0].mean() - centre_xy[0]), float(base[:, 1].mean() - centre_xy[1])) if len(base) >= 5 else (first[3], first[4]))
        rows = [(0.0, 0.0, 0.0, base_dx, base_dy), *rings]
    return [(float(a), float(b), float(c), float(d), float(e)) for a, b, c, d, e in [*rows, (1.0, 0.0, 0.0, top_dx, top_dy)]]


COVER_TOLERANCE_M = 0.2      # point cloud noise: a point this close outside the envelope still counts as covered


def crown_coverage(points: np.ndarray, centre_xy: Sequence[float], crown_base: float, crown_height: float,
                   rows: Sequence[Sequence[float]], tolerance_m: float = COVER_TOLERANCE_M) -> float:
    """Share (0..1) of ``points`` inside the lathe envelope of ``rows`` (linear between rows, ``tolerance_m`` wider; points
    above or below the crown count as outside)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or crown_height <= 0:
        return 0.0
    h = (pts[:, 2] - crown_base) / crown_height
    table = np.asarray(rows, dtype=np.float64)
    ok = (h >= 0.0) & (h <= 1.0)
    rx, ry, dx, dy = (np.interp(h, table[:, 0], table[:, k]) for k in (1, 2, 3, 4))
    u = (pts[:, 0] - centre_xy[0] - dx) / np.maximum(rx + tolerance_m, 1e-6)
    v = (pts[:, 1] - centre_xy[1] - dy) / np.maximum(ry + tolerance_m, 1e-6)
    return float(np.mean(ok & (u * u + v * v <= 1.0)))


def refine_tree(tree: TreeInstance, xyz: np.ndarray, dtm_sampler: DtmSampler | None) -> TreeInstance:
    """The tree with its trunk position at the trunk base (terrain height from the DTM) and a measured crown profile;
    unchanged where the points do not support it."""
    if tree.status in ("rejected", "failed") or not (math.isfinite(float(tree.base_z)) and tree.height_m is not None
                                                      and math.isfinite(float(tree.height_m))):
        return tree
    index = np.asarray(tree.point_indices, dtype=np.int64)
    index = index[(index >= 0) & (index < len(xyz))]
    pts = np.asarray(xyz, dtype=np.float64)[index]
    if len(pts) == 0:
        return tree
    top = float(tree.base_z) + float(tree.height_m)
    old_xy = (float(tree.trunk_xy[0]), float(tree.trunk_xy[1]))
    offset = tuple(getattr(tree, "crown_offset_xy", (0.0, 0.0)) or (0.0, 0.0))
    crown_xy = (old_xy[0] + offset[0], old_xy[1] + offset[1])          # the crown centre stays where the crown points put it
    update: dict = {}
    notes = dict((tree.evidence.notes or {}))
    base = trunk_base(pts, old_xy, float(tree.base_z))
    xy, base_z = old_xy, float(tree.base_z)
    if base is not None:
        xy, n_base = base
        ground = float(np.asarray(dtm_sampler(np.array([xy])), dtype=float).reshape(-1)[0]) if dtm_sampler is not None else float("nan")
        base_z = ground if math.isfinite(ground) and top - ground > 0.5 else float(tree.base_z)
        notes["trunk_xy"] = "trunk_base"
        update.update(trunk_xy=xy, base_z=base_z, height_m=top - base_z, crown_offset_xy=(crown_xy[0] - xy[0], crown_xy[1] - xy[1]),
                      trunk_base_n=n_base)
    height = top - base_z
    crown_d = tree.crown_diameter_m if tree.crown_diameter_m and math.isfinite(float(tree.crown_diameter_m)) else max(1.5, 0.5 * height)
    crown_base_z = getattr(tree, "crown_base_z", None)
    if crown_base_z is not None and not (math.isfinite(float(crown_base_z)) and base_z < float(crown_base_z) < top):
        crown_base_z = None
    crown_base, crown_height = _crown_extent(base_z, height, float(crown_d), crown_base_z)
    rows = crown_profile(pts[pts[:, 2] >= crown_base], crown_xy, crown_base, crown_height)
    if rows is not None:
        arr = np.asarray(rows)
        x_lo, x_hi = (arr[:, 3] - arr[:, 1]).min(), (arr[:, 3] + arr[:, 1]).max()
        y_lo, y_hi = (arr[:, 4] - arr[:, 2]).min(), (arr[:, 4] + arr[:, 2]).max()
        update.update(crown_profile=rows, crown_diameter_m=float(2.0 * max(arr[:, 1].max(), arr[:, 2].max())),
                      crown_width_xy=(float(x_hi - x_lo), float(y_hi - y_lo)), crown_base_z=float(crown_base),
                      crown_top_z=float(top))
    if not update:
        return tree
    evidence = Evidence(views=tree.evidence.views, points=tree.evidence.points, rmse=tree.evidence.rmse, notes=notes)
    return replace(tree, evidence=evidence, **update)


def refine_trees(trees: Sequence[TreeInstance], xyz: np.ndarray, dtm_sampler: DtmSampler | None) -> list[TreeInstance]:
    """:func:`refine_tree` for every tree; ``xyz`` is the point array the trees' ``point_indices`` refer to."""
    out = []
    for tree in trees:
        try:
            out.append(refine_tree(tree, xyz, dtm_sampler))
        except (ValueError, IndexError, FloatingPointError) as exc:    # a broken tree keeps its detected geometry
            logger.warning("tree %s not refined: %s", getattr(tree, "tree_id", "?"), exc)
            out.append(tree)
    return out
