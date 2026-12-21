# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Sanitary steps: N1 hull fill (foreign off-plane points inside a fixture's own hull) and S1 stray sanitary
points far from every sanitary instance."""

from __future__ import annotations

import numpy as np

from samcloud.engine.indoor_cleanup.common import Context, StepResult, ball_counts, first_argmax, in_box, voxel_components


def run_sanitary_fill(ctx: Context, p: dict) -> StepResult:
    """N1: per sanitary instance, foreign-class points that are off every wall plane and off the floor, inside
    the instance's xy box and the shrunk convex hull of its own points, between the 5th percentile (+z_low_add)
    and the 98th percentile of its own heights -> the instance class. Real small objects inside the hull stay:
    construction-material components with >= cm_min_points points, >= cm_min_height_m tall and mostly off-plane
    are protected. Points owned by another instance are never taken."""
    import shapely
    from shapely.geometry import MultiPoint

    if not ctx.has_instances:
        return StepResult(skipped="no instance ids")
    xyz, h, cls, iid = ctx.xyz, ctx.h, ctx.labels, ctx.instance_id
    labels = cls.copy()
    cm = ctx.cid("construction material")
    offplane = (ctx.dwall > float(p["plane_guard_m"])) & (np.abs(h) > float(p["floor_guard_m"]))
    below_ceiling = xyz[:, 2] < ctx.ceil_z - float(p["ceiling_guard_m"])
    foreign = np.isin(cls, ctx.cids(p["foreign_classes"])) & offplane & below_ceiling
    scope = set(p["classes"])
    stats = {"instances": [], "protected_cm_components": [], "cm_relabelled": 0, "cm_protected_points": 0}
    for inst in ctx.instances:
        if inst.get("class_name") not in scope:
            continue
        class_id = ctx.cid(inst["class_name"])
        own = ctx.instance_points(int(inst["id"]))
        own = own[cls[own] == class_id]
        if len(own) < int(p["min_own_points"]):
            continue
        lo, hi = np.asarray(inst["bbox_min"], float), np.asarray(inst["bbox_max"], float)
        hull = MultiPoint(xyz[own, :2].astype(float)).convex_hull
        shrink = float(p["hull_shrink_m"])
        hull = hull.buffer(-shrink) if shrink > 0 else hull
        if hull.is_empty or hull.geom_type != "Polygon":
            continue
        z_low = np.percentile(h[own], float(p["z_low_percentile"])) + float(p["z_low_add_m"])
        z_high = np.percentile(h[own], float(p["z_high_percentile"]))
        prism = np.all((xyz[:, :2] >= lo[:2]) & (xyz[:, :2] <= hi[:2]), axis=1) & (h >= z_low) & (h <= z_high)
        cand = np.flatnonzero(prism & foreign)
        if p["protect_other_instances"]:
            owner = iid[cand]
            cand = cand[(owner == 0) | (owner == int(inst["id"]))]
        if not len(cand):
            continue
        sel = cand[shapely.contains_xy(hull, xyz[cand, 0], xyz[cand, 1])]
        protected = np.zeros(len(sel), dtype=bool)
        if p["cm_guard"]:
            small = np.flatnonzero(prism & (cls == cm) & below_ceiling)
            if p["protect_other_instances"]:
                owner = iid[small]
                small = small[(owner == 0) | (owner == int(inst["id"]))]
            if len(small):
                small = small[shapely.contains_xy(hull, xyz[small, 0], xyz[small, 1])]
            if len(small):
                comp, size = voxel_components(xyz[small], float(p["cm_voxel_m"]), origin="div")
                n = len(size)
                z = xyz[small, 2].astype(np.float64)
                z_max = np.full(n, -np.inf)
                z_min = np.full(n, np.inf)
                np.maximum.at(z_max, comp, z)
                np.minimum.at(z_min, comp, z)
                share = np.bincount(comp, weights=offplane[small], minlength=n) / np.maximum(size, 1)
                keep = (size >= int(p["cm_min_points"])) & (z_max - z_min >= float(p["cm_min_height_m"])) \
                    & (share >= float(p["cm_offplane_share"]))
                for c in np.flatnonzero(keep):
                    stats["protected_cm_components"].append({"instance": int(inst["id"]), "points": int(size[c]),
                                                             "height_m": round(float(z_max[c] - z_min[c]), 3),
                                                             "offplane_share": round(float(share[c]), 2)})
                protected = np.isin(sel, small[keep[comp]])
        final = sel[~protected]
        stats["cm_protected_points"] += int((cls[sel[protected]] == cm).sum())
        labels[final] = class_id
        foreign[sel] = False
        stats["cm_relabelled"] += int((cls[final] == cm).sum())
        stats["instances"].append({"id": int(inst["id"]), "label": inst.get("label"), "filled": int(len(final))})
    return StepResult(labels=labels, stats=stats)


def run_sanitary_stray(ctx: Context, p: dict) -> StepResult:
    """S1, repeated until nothing changes (a relabelled speck changes its neighbours' majority)."""
    original = ctx.labels
    labels, delete, rounds = original.copy(), np.zeros(ctx.N, dtype=bool), []
    try:
        for _ in range(max(1, int(p["max_rounds"]))):
            ctx.labels = labels
            result = _sanitary_stray_once(ctx, p, ~delete)
            rounds.append(result.stats)
            new = result.labels if result.labels is not None else labels
            gone = result.delete if result.delete is not None else np.zeros(ctx.N, dtype=bool)
            if not ((new != labels).any() or (gone & ~delete).any()):
                break
            labels, delete = new, delete | gone
    finally:
        ctx.labels = original
    stats = dict(rounds[0])
    stats["rounds"] = len(rounds)
    stats["later_rounds_changed"] = [int(r.get("to_neighbour", 0) + r.get("to_top2", 0)) for r in rounds[1:]]
    return StepResult(labels=labels, delete=delete if delete.any() else None, stats=stats)


def _sanitary_stray_once(ctx: Context, p: dict, alive: np.ndarray) -> StepResult:
    """S1: sanitary points outside every sanitary instance box (+pad_m). 5 cm components with >= keep_min_points
    points that are compact (height >= keep_min_height_m, thickness >= keep_min_thickness_m) stay (undetected
    fixtures). Other points take the majority class of their non-sanitary neighbours within neighbour_radius_m
    (share >= neighbour_share, receivers only), else top2 (not sanitary), else small isolated components
    (<= delete_max_points, nearest other point > delete_radius_m) are deleted."""
    from scipy.spatial import cKDTree

    xyz, cls = ctx.xyz, ctx.labels
    sanitary = ctx.cid("sanitary fixtures")
    labels = cls.copy()
    is_sanitary = cls == sanitary
    zone = np.zeros(ctx.N, dtype=bool)
    pad = float(p["pad_m"])
    for inst in ctx.instances:
        if inst.get("class_name") == "sanitary fixtures":
            zone |= in_box(xyz, inst["bbox_min"], inst["bbox_max"], pad)
    kitchen = ctx.shared.get("kitchen_zone")
    if p["kitchen_zone_is_stray"] and kitchen is not None:
        zone &= ~kitchen  # a kitchen sink belongs to the kitchen row (appliances), not to a sanitary fixture
    stray = np.flatnonzero(is_sanitary & ~zone & alive)
    stats = {"kitchen_zone_points": int((is_sanitary & kitchen).sum()) if kitchen is not None else 0,
             "stray_points": int(len(stray)), "components": 0, "kept_components": 0, "kept_points": 0,
             "to_neighbour": 0, "to_top2": 0, "deleted": 0, "left": 0}
    if not len(stray):
        return StepResult(stats=stats)
    points = xyz[stray].astype(np.float64)
    comp, size = voxel_components(points, float(p["voxel_m"]), origin="div")
    n = len(size)
    stats["components"] = int(n)
    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(n + 1))
    compact = np.zeros(n, dtype=bool)
    for c in np.flatnonzero(size >= int(p["keep_min_points"])):
        members = points[order[bounds[c]:bounds[c + 1]]]
        height = float(np.ptp(members[:, 2]))
        centred = members - members.mean(axis=0)
        _, vectors = np.linalg.eigh(np.cov(centred.T))
        projection = centred @ vectors
        thickness = float(np.percentile(projection[:, 0], 95) - np.percentile(projection[:, 0], 5))
        compact[c] = height >= float(p["keep_min_height_m"]) and thickness >= float(p["keep_min_thickness_m"])
    stats["kept_components"] = int(compact.sum())
    stats["kept_points"] = int(size[compact].sum())
    active = ~compact[comp]
    others = np.flatnonzero(~is_sanitary & alive)
    if not len(others):
        stats["left"] = int(active.sum())
        return StepResult(stats=stats)
    tree = cKDTree(xyz[others].astype(np.float64))
    idx = np.flatnonzero(active)
    hist, found = ball_counts(tree, points[idx], float(p["neighbour_radius_m"]), cls[others], ctx.n_values)
    receivers = np.zeros(ctx.n_values, dtype=bool)
    receivers[ctx.cids(p["receivers"])] = True
    allowed = ctx.recipient_mask()
    receivers &= allowed
    masked = np.where(receivers[None, :], hist, 0)
    best = first_argmax(masked)
    support = masked[np.arange(len(idx)), best]
    to_neighbour = (found > 0) & (support / np.maximum(found, 1) >= float(p["neighbour_share"])) & (best != sanitary)
    new = np.full(len(idx), -1, dtype=np.int64)
    new[to_neighbour] = best[to_neighbour]
    pending = ~to_neighbour
    if "top2_class" in ctx.scores and "top2_conf" in ctx.scores:
        top2 = ctx.scores["top2_class"][stray[idx]].astype(np.int64)
        conf = ctx.scores["top2_conf"][stray[idx]].astype(np.float64)
        to_top2 = pending & (top2 >= 0) & (top2 < len(ctx.class_names)) & (top2 != sanitary) & (conf > 0)
        to_top2 &= allowed[np.clip(top2, 0, len(allowed) - 1)]
        new[to_top2] = top2[to_top2]
        pending &= ~to_top2
        stats["to_top2"] = int(to_top2.sum())
    stats["to_neighbour"] = int(to_neighbour.sum())
    moved = new >= 0
    labels[stray[idx[moved]]] = ctx.kitchen_map(stray[idx[moved]], new[moved]).astype(labels.dtype)
    delete = np.zeros(ctx.N, dtype=bool)
    left = np.zeros(len(stray), dtype=bool)
    left[idx[pending]] = True
    rest_per_comp = np.bincount(comp, weights=left, minlength=n)
    small = (rest_per_comp > 0) & (rest_per_comp == size) & (size <= int(p["delete_max_points"]))
    for c in np.flatnonzero(small):
        members = order[bounds[c]:bounds[c + 1]]
        nearest = tree.query(points[members].mean(axis=0), k=1)[0]
        if nearest > float(p["delete_radius_m"]):
            delete[stray[members]] = True
            left[members] = False
    stats["deleted"] = int(delete.sum())
    stats["left"] = int(left.sum())
    return StepResult(labels=labels, delete=delete if delete.any() else None, stats=stats)
