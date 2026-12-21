# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""R1 floor height veto: floor points that stand clearly above the local floor (or are vertical above the
floor level) take the class of their non-floor neighbours, else their top2 class, else unknown.

Heights are measured from the point's own storey: the highest real floor level (main level plus
:func:`secondary_floor_levels`, e.g. the next storey of a stairwell) at or below the point."""

from __future__ import annotations

import numpy as np

from samcloud.engine.indoor_cleanup.common import (
    Context, StepResult, ball_counts, first_argmax, lookup, secondary_floor_levels,
)


def grouped_percentile(keys: np.ndarray, values: np.ndarray, q: float, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear-interpolated percentile ``q`` of ``values`` per unique key (NaN for groups < min_count)."""
    order = np.lexsort((values, keys))
    keys_sorted, values_sorted = keys[order], values[order].astype(np.float64)
    unique, starts, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
    position = q / 100.0 * (counts - 1)
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, counts - 1)
    fraction = position - low
    a, b = values_sorted[starts + low], values_sorted[starts + high]
    result = a + (b - a) * fraction
    result[counts < min_count] = np.nan
    return unique, result


def storey_floor(ctx: Context, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """(index, z) of the storey floor level of every point: the highest real floor level (main + secondary) at most
    ``floor_band_m`` above the point, else the lowest level. With one level this is the main floor everywhere."""
    extra = secondary_floor_levels(ctx.levels, float(p["floor_secondary_min_share"]), float(p["level_band_m"]))
    levels = np.sort(np.asarray([ctx.floor_z, *extra], dtype=np.float64))
    index = np.searchsorted(levels, ctx.xyz[:, 2].astype(np.float64) + float(p["floor_band_m"]), side="right") - 1
    index = np.clip(index, 0, len(levels) - 1)
    return index, levels[index]


def local_floor_height(ctx: Context, cls: np.ndarray, p: dict) -> np.ndarray:
    """z above the local floor: ``percentile`` of floor points (within floor_band_m of the point's storey level) per
    cell_m cell and storey; cells with too few floor points use the fitted storey level."""
    xyz = ctx.xyz
    storey, base = storey_floor(ctx, p)
    h = xyz[:, 2] - base
    floor = (cls == ctx.cid("floor")) & (np.abs(h) < float(p["floor_band_m"]))
    cell = float(p["cell_m"])
    key2 = np.floor(xyz[:, :2] / cell).astype(np.int64)
    keys = ((key2[:, 0] + 100000) * 200000 + (key2[:, 1] + 100000)) * 64 + storey
    reference = base
    if floor.any():
        unique, level = grouped_percentile(keys[floor], xyz[floor, 2], float(p["percentile"]), int(p["min_floor_points"]))
        position = lookup(unique, keys)
        hit = position >= 0
        value = np.where(hit, level[np.maximum(position, 0)], np.nan)
        reference = np.where(np.isfinite(value), value, base)
    return (xyz[:, 2] - reference).astype(np.float32)


def run_floor_veto(ctx: Context, p: dict) -> StepResult:
    from scipy.spatial import cKDTree

    xyz, cls = ctx.xyz, ctx.labels
    floor, unknown = ctx.cid("floor"), ctx.cid("unknown")
    own = (ctx.xyz[:, 2] - storey_floor(ctx, p)[1]).astype(np.float32)  # height above the point's storey floor
    height = own if p["reference"] == "global" else local_floor_height(ctx, cls, p)
    is_floor = cls == floor
    raised = height > float(p["raised_m"])
    if p["defer_to_levels"]:  # horizontal points inside the level band belong to the level step (L1), not to R1
        raised &= ~((ctx.nz > float(p["level_normal_z"])) & (np.abs(own) <= float(p["level_band_m"])))
    cand = is_floor & (raised | (ctx.vert & (own > float(p["vertical_height_m"]))))
    labels = cls.copy()
    stats = {"candidates": int(cand.sum()), "to_neighbour": 0, "to_top2": 0, "to_unknown": 0}
    if not cand.any():
        return StepResult(stats=stats)
    pool = np.flatnonzero(~is_floor & ~cand)
    idx = np.flatnonzero(cand)
    new = np.full(len(idx), unknown, dtype=np.int64)
    done = np.zeros(len(idx), dtype=bool)
    if len(pool):
        tree = cKDTree(xyz[pool].astype(np.float64))
        hist, found = ball_counts(tree, xyz[idx].astype(np.float64), float(p["neighbour_radius_m"]), cls[pool],
                                  ctx.n_values)
        allowed = ctx.recipient_mask()
        hist = np.where(allowed[None, :], hist, 0)
        best = first_argmax(hist)
        share = hist[np.arange(len(idx)), best] / np.maximum(found, 1)
        done = (found >= int(p["neighbour_min"])) & (share >= float(p["neighbour_share"]))
        new[done] = best[done]
    stats["to_neighbour"] = int(done.sum())
    if "top2_class" in ctx.scores and "top2_conf" in ctx.scores:
        top2 = ctx.scores["top2_class"][idx].astype(np.int64)
        conf = ctx.scores["top2_conf"][idx].astype(np.float64)
        use = ~done & (top2 != floor) & (conf > 0) & (top2 >= 0) & (top2 < len(ctx.class_names))
        use &= ctx.recipient_mask()[np.clip(top2, 0, ctx.n_values - 1)]
        new[use] = top2[use]
        done |= use
        stats["to_top2"] = int(use.sum())
    stats["to_unknown"] = int((~done).sum())
    new = ctx.kitchen_map(idx, new)
    labels[idx] = new.astype(labels.dtype)
    stats["to"] = ctx.counts(labels, cand, 10)
    return StepResult(labels=labels, stats=stats)
