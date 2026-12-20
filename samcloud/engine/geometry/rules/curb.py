# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Geometric plausibility check for the curb class."""

import numpy as np

from .base import at_least, basic_hag


def passes(features, cfg):
    """Pass low curbs only when valid road or sidewalk points are adjacent.

    Optional ``max_pave_rel`` (set by the outdoor cleanup chain): the point may lie at most this high above the
    lowest nearby pavement (feature ``pave_rel``; no pavement nearby fails).
    """
    adjacent = features.get("adjacent_road_sidewalk", np.zeros(len(features["hag"])))
    ok = basic_hag(features, cfg) & at_least(adjacent, cfg.get("min_adjacent_points", 3))
    limit = cfg.get("max_pave_rel")
    rel = features.get("pave_rel")
    if limit is None or rel is None:
        return ok
    return ok & np.isfinite(rel) & (rel <= float(limit))
