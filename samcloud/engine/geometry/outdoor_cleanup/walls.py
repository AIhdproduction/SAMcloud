# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Step 7a: wall strips with real wall evidence keep their label through the neighbourhood majority.

The 3x3x3 majority relabels points whose own class is a minority (< 25 %) in their voxel neighbourhood. A thin
wall strip (a garden wall, the foot of a facade wall) between pavement points is such a minority wherever the
pavement around it is complete, and is smoothed away although it is a real vertical structure. A component of a
protected class (26-connected, voxel_m) is locked for the majority when it has min_points points, a vertical
extent (z p98 - p2) of at least min_vertical_extent_m and at least min_vertical_share of its points with
|normal_z| <= vertical_nz, and when the majority would remove at least min_erosion_share of it (predicted with one
majority pass on the current labels): only strips that would vanish as a whole are protected, the fringe of a
large wall body is still cleaned as before. Flat or tiny wall fragments (a mislabelled patch of pavement, single
speckles) are not locked and smooth as before. ``lock_points: all`` (default) locks the whole endangered
component; ``vertical`` locks only its points with |normal_z| <= vertical_nz (the flat foot then still follows the
majority). The lock only keeps the locked points; it never assigns the class to other points.
"""

from __future__ import annotations

import numpy as np

from samcloud.engine.geometry.outdoor_cleanup.common import StepContext, group_slices, same_class_components


def predicted_erosion(ctx: StepContext) -> np.ndarray:
    """Bool per point: the neighbourhood majority (refine's smoothing settings, one pass) would relabel it."""
    from samcloud.engine.geometry.rules.base import class_id_for_rule_name
    from samcloud.engine.geometry.surface import neighbourhood_majority

    smoothing = ctx.config.get("smoothing", {})
    names = list(ctx.id_to_name.values())
    alias = [cid for cid, name in ctx.id_to_name.items() if names.count(name) > 1]
    lookup = (class_id_for_rule_name(name, ctx.name_to_id) for name in smoothing.get("protected_classes", []))
    protected = tuple({*(cid for cid in lookup if cid is not None), *alias})
    n_classes = max(int(ctx.labels.max(initial=0)), max(ctx.id_to_name, default=0)) + 1
    once = neighbourhood_majority(
        ctx.xyz, ctx.labels, n_classes, voxel=float(smoothing.get("voxel_size", 0.3)), iterations=1,
        own_max_share=float(smoothing.get("own_max_share", 0.25)),
        majority_min_share=float(smoothing.get("majority_min_share", 0.6)), protected=protected,
    )
    return once != ctx.labels


def wall_locks(ctx: StepContext, p: dict) -> np.ndarray:
    """Bool per point: locked for the neighbourhood majority."""
    lab = ctx.labels
    locked = np.zeros(len(lab), dtype=bool)
    nz = ctx.features.get("normal_z")
    kept = rejected = 0
    min_erosion = float(p.get("min_erosion_share") or 0)
    eroded = predicted_erosion(ctx) if min_erosion > 0 else None
    for name in p["classes"]:
        if name not in ctx.name_to_id:
            continue
        idx = np.flatnonzero(lab == ctx.name_to_id[name])
        if len(idx) == 0:
            continue
        comp, _cls, _size = same_class_components(ctx.xyz[idx], np.zeros(len(idx), np.uint8), float(p["voxel_m"]))
        order, starts, ends = group_slices(comp)
        for s, e in zip(starts, ends):
            ii = idx[order[s:e]]
            if len(ii) < int(p["min_points"]):
                rejected += 1
                continue
            z = ctx.xyz[ii, 2]
            extent = float(np.percentile(z, 98) - np.percentile(z, 2))
            if nz is None:
                upright = np.ones(len(ii), dtype=bool)
            else:
                upright = np.abs(np.nan_to_num(nz[ii], nan=1.0)) <= float(p["vertical_nz"])
            endangered = eroded is None or float(eroded[ii].mean()) >= min_erosion
            if (extent >= float(p["min_vertical_extent_m"]) and float(upright.mean()) >= float(p["min_vertical_share"])
                    and endangered):
                locked[ii[upright] if p.get("lock_points", "all") == "vertical" else ii] = True
                kept += 1
            else:
                rejected += 1
    ctx.report.update(locked_components=kept, unlocked_components=rejected, locked_points=int(locked.sum()))
    return locked & ~ctx.frozen
