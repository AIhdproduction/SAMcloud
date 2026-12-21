# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""K: the kitchen row is one class (appliances).

K1 builds a zone from checked kitchen anchor instances (padded boxes), grows it by built-in furniture
instances that overlap it and physically touch an anchor, and relabels furniture, off-plane door/wall and
sanitary points inside the zone. K2 completes the kitchen mass from appliance components that contain anchor
points. Free-standing furniture and fridges are never relabelled; with ``own_guard`` neither are points owned by
other object instances. A furniture instance with a cabinet label (``rename_labels``: wardrobe, shelf, ...) whose
points the step moved to appliances (at least ``rename_min_share`` of them appliances afterwards, fewer before) is
renamed ``rename_to`` ("kitchen cabinet") with class appliances, so the IFC/DXF object names match the kitchen row.
"""

from __future__ import annotations

import copy

import numpy as np

from samcloud.engine.indoor_cleanup.common import Context, StepResult, box_gap, in_box, voxel_components


def _check_anchors(ctx: Context, p: dict, cls: np.ndarray) -> tuple[list[dict], list[dict], list[dict]]:
    """Anchor instances (kitchen labels) whose box is not mostly wall, that own enough points in the zone height
    and that are linked to another anchor or a wall plane."""
    xyz, h, iid = ctx.xyz, ctx.h, ctx.instance_id
    wall = ctx.cid("wall")
    labels = set(p["anchor_labels"])
    first, rejected = [], []
    for inst in ctx.instances:
        if inst.get("label") not in labels:
            continue
        lo, hi = np.asarray(inst["bbox_min"], float), np.asarray(inst["bbox_max"], float)
        shrink = (hi - lo) * float(p["anchor_box_shrink"])
        box = in_box(xyz, lo + shrink, hi - shrink) & (h > float(p["zone_bottom_m"]))
        wall_share = float((cls[box] == wall).mean()) if box.sum() >= 50 else 0.0
        members = ctx.instance_points(int(inst["id"]))
        own = int(((h[members] > float(p["zone_bottom_m"])) & (h[members] < ctx.Hc - float(p["zone_top_m"]))).sum())
        record = {"id": int(inst["id"]), "label": inst.get("label"), "wall_share": round(wall_share, 3), "own_points": own}
        if wall_share > float(p["anchor_wall_max"]):
            rejected.append({**record, "why": "wall_share"})
        elif own < int(p["anchor_min_points"]):
            rejected.append({**record, "why": "own_points"})
        else:
            first.append((inst, record))
    accepted, records = [], []
    for inst, record in first:
        gap = min([box_gap(inst, other) for other, _ in first if other["id"] != inst["id"]] or [99.0])
        members = ctx.instance_points(int(inst["id"]))
        dwall = float(np.percentile(ctx.dwall[members], 5)) if len(members) else 99.0
        record = {**record, "gap_anchor_m": round(gap, 2), "dwall5_m": round(dwall, 2)}
        if gap <= float(p["anchor_link_m"]) or dwall <= float(p["anchor_link_m"]):
            accepted.append(inst)
            records.append(record)
        else:
            rejected.append({**record, "why": "isolated"})
    return accepted, records, rejected


def _padded(inst: dict, pad: float) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(inst["bbox_min"], float) - np.array([pad, pad, 0.0]),
            np.asarray(inst["bbox_max"], float) + np.array([pad, pad, 0.0]))


def _box_samples(lo: np.ndarray, hi: np.ndarray, n: int) -> np.ndarray:
    """n^3 cell centres of a regular grid filling the box (deterministic volume sampling)."""
    t = (np.arange(n) + 0.5) / n
    grid = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    return lo + grid * (hi - lo)


def run_kitchen(ctx: Context, p: dict) -> StepResult:
    from scipy.spatial import cKDTree

    if not ctx.has_instances:
        return StepResult(skipped="no instance ids")
    xyz, h, cls, iid = ctx.xyz, ctx.h, ctx.labels, ctx.instance_id
    Hc = ctx.Hc
    furniture, appliances, sanitary = ctx.cid("furniture"), ctx.cid("appliances"), ctx.cid("sanitary fixtures")
    door, wall = ctx.cid("door"), ctx.cid("wall")
    by_id = {int(inst["id"]): inst for inst in ctx.instances}
    labels = cls.copy()
    anchors, accepted, rejected = _check_anchors(ctx, p, cls)
    stats: dict = {"anchors_accepted": accepted, "anchors_rejected": rejected, "grown": [], "grown_rejected_no_touch": []}
    protected_labels = set(p["free_standing_labels"]) | set(p["fridge_labels"])
    protected_ids = [k for k, inst in by_id.items() if inst.get("label") in protected_labels]
    is_protected = np.isin(iid, protected_ids) if protected_ids else np.zeros(ctx.N, dtype=bool)
    if not anchors:
        return StepResult(stats={**stats, "zone_points": 0})
    pad = float(p["pad_m"])
    zone_height = (h > float(p["zone_bottom_m"])) & (h < Hc - float(p["zone_top_m"]))
    anchor_ids = [int(a["id"]) for a in anchors]
    anchor_points = np.isin(iid, anchor_ids)
    tree = cKDTree(xyz[anchor_points].astype(np.float64))

    def zone_of(boxes):
        mask = np.zeros(ctx.N, dtype=bool)
        for inst in boxes:
            lo, hi = _padded(inst, pad)
            mask |= in_box(xyz, lo, hi)
        return mask & zone_height

    zone = zone_of(anchors)
    anchor_boxes = [_padded(a, pad) for a in anchors]
    grow_classes = set(p["grow_classes"])
    grown = []
    for k, inst in by_id.items():
        if inst.get("class_name") not in grow_classes or inst.get("label") in protected_labels or k in anchor_ids:
            continue
        lo, hi = np.asarray(inst["bbox_min"], float), np.asarray(inst["bbox_max"], float)
        samples = _box_samples(lo, hi, int(p["overlap_samples"]))
        inside = np.zeros(len(samples), dtype=bool)
        for alo, ahi in anchor_boxes:
            inside |= np.all((samples >= alo) & (samples <= ahi), axis=1)
        sample_h = samples[:, 2] - ctx.floor_z
        inside &= (sample_h > float(p["zone_bottom_m"])) & (sample_h < Hc - float(p["zone_top_m"]))
        if inside.mean() < float(p["overlap"]):
            continue
        own = ctx.instance_points(k)
        if len(own) < int(p["grow_min_points"]):
            continue
        if float(np.percentile(ctx.dwall[own], 5)) > float(p["near_wall_m"]):
            continue
        distance, _ = tree.query(xyz[own].astype(np.float64), distance_upper_bound=float(p["touch_gap_m"]))
        touch = int(np.isfinite(distance).sum())
        if touch < int(p["touch_points"]):
            stats["grown_rejected_no_touch"].append({"id": k, "label": inst.get("label"), "touch": touch})
            continue
        grown.append(k)
        stats["grown"].append({"id": k, "label": inst.get("label"), "touch": touch})
    if grown:
        zone |= zone_of([by_id[k] for k in grown])
    keep_ids = set(anchor_ids) | set(grown)
    object_classes = set(p["object_classes"])
    other_objects = [k for k, inst in by_id.items() if inst.get("class_name") in object_classes and k not in keep_ids]
    sink_like = []  # sanitary instances inside the kitchen zone (kitchen sinks) belong to the kitchen row
    for k in list(other_objects):
        if by_id[k].get("class_name") == "sanitary fixtures":
            members = ctx.instance_points(k)
            if len(members) and zone[members].mean() >= float(p["sanitary_in_zone_share"]):
                sink_like.append(k)
    other_objects = [k for k in other_objects if k not in sink_like]
    stats["sanitary_instances_in_zone"] = sink_like
    ctx.shared["kitchen_zone"] = zone
    if p["own_guard"] and other_objects:
        is_protected = is_protected | np.isin(iid, other_objects)
    level_guard = (np.abs(h) < float(p["level_guard_m"])) | (h > Hc - float(p["level_guard_m"]))
    on_plane = ctx.dwall <= float(p["plane_guard_m"])
    d_off = float(p["door_offplane_m"])
    ceiling_band = ctx.horiz & (h > Hc - float(p["ceiling_band_m"]))
    free = zone & ~(level_guard | on_plane)
    free_objects = zone & ~level_guard
    # later steps that hand points to furniture inside the kitchen apply the same rule (furniture -> appliances)
    ctx.shared["kitchen_appliance_mask"] = free_objects & ~is_protected
    m_furniture = free_objects & (cls == furniture) & ~is_protected
    m_door = free & (cls == door) & (ctx.dwall > d_off) & ~is_protected
    m_wall = free & (cls == wall) & (ctx.dwall > d_off) & ~ceiling_band & ~is_protected
    m_sanitary = free_objects & (cls == sanitary) & ~is_protected
    labels[m_furniture | m_door | m_wall | m_sanitary] = appliances
    stats.update(zone_points=int(zone.sum()), k1_furniture=int(m_furniture.sum()), k1_door=int(m_door.sum()),
                 k1_wall=int(m_wall.sum()), k1_sanitary=int(m_sanitary.sum()), k1_changed=int((labels != cls).sum()))
    if p["k2"]:  # repeated until nothing changes, so a second run of the chain finds nothing left to grow
        anchor_zone = zone_of(anchors)
        ctx.shared["kitchen_k1_zone"] = zone
        stats["k2_rounds"] = []
        for _ in range(max(1, int(p["k2_iterations"]))):
            round_stats: dict = {}
            _complete(ctx, p, labels, anchor_points, other_objects, protected_labels, by_id, zone_height,
                      level_guard, ceiling_band, anchor_zone, round_stats)
            stats["k2_rounds"].append({key: round_stats.get(key) for key in ("k2_seed_points", "k2_changed")})
            if "k2_components" not in stats:
                stats["k2_components"] = round_stats.get("k2_components")
            if not round_stats.get("k2_changed"):
                break
        stats["k2_changed"] = int(sum(r.get("k2_changed") or 0 for r in stats["k2_rounds"]))
    stats["changed"] = int((labels != cls).sum())
    changed = labels != cls
    owners = iid[changed]
    stats["changed_by_instance"] = {int(k): int((owners == k).sum()) for k in np.unique(owners)}
    instances = None
    renamed = _renamed_instances(ctx, p, cls, labels, appliances)
    stats["renamed"] = [{"id": k, "label": by_id[k].get("label")} for k in sorted(renamed)]
    if grown or renamed:
        instances = copy.deepcopy(ctx.instances)
        for inst in instances:
            if int(inst["id"]) in grown or int(inst["id"]) in renamed:
                inst["class_id"], inst["class_name"] = appliances, ctx.name(appliances)
            if int(inst["id"]) in renamed:
                inst["label_before_kitchen"] = inst.get("label")
                inst["label"] = str(p["rename_to"])
    return StepResult(labels=labels, instances=instances, stats=stats)


def _renamed_instances(ctx: Context, p: dict, before: np.ndarray, after: np.ndarray, appliances: int) -> set[int]:
    """Ids of cabinet-labelled furniture instances whose points the step turned into appliances."""
    target = str(p["rename_to"] or "").strip()
    names = {str(name).strip().lower() for name in (p["rename_labels"] or [])}
    if not target or not names:
        return set()
    share = float(p["rename_min_share"])
    out = set()
    for inst in ctx.instances:
        if str(inst.get("label", "")).strip().lower() not in names or inst.get("class_name") not in set(p["grow_classes"]) | {"appliances"}:
            continue
        own = ctx.instance_points(int(inst["id"]))
        if not len(own):
            continue
        if float((after[own] == appliances).mean()) >= share and float((before[own] == appliances).mean()) < share:
            out.add(int(inst["id"]))
    return out


def _complete(ctx: Context, p: dict, labels: np.ndarray, anchor_points: np.ndarray, other_objects: list[int],
              protected_labels: set, by_id: dict, zone_height: np.ndarray, level_guard: np.ndarray,
              ceiling_band: np.ndarray, anchor_zone: np.ndarray, stats: dict) -> None:
    """K2 (in place): components of kitchen-like points seeded by large appliance components that contain anchor
    points; seeded components that are attached to a wall and look like a counter (top at counter height) or a
    tall unit become appliances within reach_m of the seed."""
    from scipy.spatial import cKDTree

    xyz, h, iid = ctx.xyz, ctx.h, ctx.instance_id
    furniture, appliances, sanitary = ctx.cid("furniture"), ctx.cid("appliances"), ctx.cid("sanitary fixtures")
    door, wall = ctx.cid("door"), ctx.cid("wall")
    d_off = float(p["door_offplane_m"])
    voxel = float(p["k2_voxel_m"])
    after_k1 = labels.copy()
    appl = after_k1 == appliances
    seed = np.zeros(ctx.N, dtype=bool)
    if appl.any():
        appl_idx = np.flatnonzero(appl)
        comp, size = voxel_components(xyz[appl_idx], voxel, origin="min")
        seeded = np.unique(comp[anchor_points[appl_idx]])
        seeded = seeded[size[seeded] >= int(p["seed_min_points"])]
        seed[appl_idx[np.isin(comp, seeded)]] = True
    stats["k2_seed_points"] = int(seed.sum())
    if not seed.any():
        return
    free_ids = [k for k, inst in by_id.items() if inst.get("label") in protected_labels]
    blocked = (np.isin(iid, free_ids) if free_ids else np.zeros(ctx.N, dtype=bool)) & ~seed
    if p["k2_own_guard"] and other_objects:
        blocked |= np.isin(iid, other_objects) & ~seed
    kitchen_like = (after_k1 == furniture) | (after_k1 == appliances) | ((after_k1 == door) & (ctx.dwall > d_off)) \
        | ((after_k1 == wall) & (ctx.dwall > d_off) & ~ceiling_band)
    if p["k2_sanitary"]:
        kitchen_like |= after_k1 == sanitary
    cand_idx = np.flatnonzero(zone_height & ~blocked & kitchen_like)
    comp, size = voxel_components(xyz[cand_idx], voxel, origin="min")
    n = len(size)
    n_seed = np.bincount(comp, weights=seed[cand_idx], minlength=n)
    near = np.bincount(comp, weights=ctx.dwall[cand_idx] <= float(p["near_wall_m"]), minlength=n)
    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(n + 1))
    take = np.zeros(ctx.N, dtype=bool)
    info = []
    bins = np.arange(0, ctx.Hc, float(p["top_bin_m"]))
    for c in np.flatnonzero(n_seed > 0):
        share = n_seed[c] / size[c]
        if share < float(p["seed_share"]):
            info.append({"size": int(size[c]), "seed_share": round(float(share), 3), "ok": False})
            continue
        members = cand_idx[order[bounds[c]:bounds[c + 1]]]
        attached = near[c] / size[c] >= float(p["near_share"])
        top = members[ctx.horiz[members]]
        tall = float(np.percentile(h[members], 99)) >= float(p["tall_m"])
        counter = False
        if len(top) and len(bins) > 1:
            hist, edges = np.histogram(h[top], bins=bins)
            counter = float(p["top_low_m"]) <= edges[int(np.argmax(hist))] <= float(p["top_high_m"])
        ok = bool(attached and (counter or tall))
        info.append({"size": int(size[c]), "seed_share": round(float(share), 3), "attached": bool(attached),
                     "counter_top": bool(counter), "tall": bool(tall), "ok": ok})
        if ok:
            take[members] = True
    if float(p["reach_m"]) > 0 and take.any():
        centres = np.unique(np.floor(xyz[seed] / voxel).astype(np.int64), axis=0) * voxel + voxel / 2
        seed_tree = cKDTree(centres)
        near_seed = np.zeros(ctx.N, dtype=bool)
        taken = np.flatnonzero(take)
        near_seed[taken] = seed_tree.query(xyz[taken], distance_upper_bound=float(p["reach_m"]))[0] < np.inf
        excluded = []
        owners = iid[taken]
        for k in np.unique(owners):
            if k <= 0:
                continue
            own = taken[owners == k]
            if near_seed[own].mean() < float(p["instance_share"]):
                excluded.append(int(k))
        if excluded:
            take &= ~np.isin(iid, excluded)
        take &= near_seed
        stats["k2_reach_excluded_instances"] = excluded
    take &= ~level_guard
    take &= ~((after_k1 == wall) & (ctx.dwall <= d_off))
    # the wall-plane band is only taken in front of an anchor at cabinet / worktop height (no strips along a wall)
    band = ctx.dwall <= float(p["wall_band_m"])
    cabinet_height = (h >= float(p["wall_band_low_m"])) & (h <= float(p["wall_band_high_m"]))
    take &= ~(band & ~(anchor_zone & cabinet_height))
    # wall-labelled points are only completed inside the K1 zone (anchor and grown boxes); outside it they are
    # wall-mounted things or plaster relief, not kitchen fronts (no appliance strips along a wall)
    if not p["k2_wall_outside_zone"]:
        take &= ~((after_k1 == wall) & ~ctx.shared.get("kitchen_k1_zone", anchor_zone))
    labels[take & (after_k1 != appliances)] = appliances
    stats["k2_changed"] = int((labels != after_k1).sum())
    stats["k2_components"] = info[:20]
