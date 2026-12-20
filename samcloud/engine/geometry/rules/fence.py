# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Geometric plausibility check for terrain and roof-supported fences."""

import numpy as np

from .base import at_most


def passes(features, cfg):
    """Pass low fences or roof railings close to their horizontal support.

    Optional ``carpet_hag`` (set by the outdoor cleanup chain): flat, planar points below this height are the
    ground strip under a fence, not the fence, and fail.
    """
    hls = features.get("hls", np.full(len(features["hag"]), np.nan))
    threshold = cfg.get("max_height_above_support")
    near_support = np.zeros(len(hls), dtype=bool) if threshold is None else (
        np.isfinite(hls) & (hls <= threshold)
    )
    ok = at_most(features["hag"], cfg.get("max_hag")) | near_support
    carpet_hag = cfg.get("carpet_hag")
    if carpet_hag is None or "normal_z" not in features or "planarity" not in features:
        return ok
    carpet = (features["normal_z"] >= 0.85) & (features["planarity"] >= 0.2) & (features["hag"] < float(carpet_hag))
    return ok & ~carpet
