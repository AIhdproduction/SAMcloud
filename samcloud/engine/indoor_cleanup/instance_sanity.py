# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Instance steps: I1 instance sanity (fake furniture/appliance boxes on plain walls) and SRV-C instance
compactness (implausibly large hvac / ceiling equipment / electrical instances)."""

from __future__ import annotations

import copy

import numpy as np

from samcloud.engine.indoor_cleanup.common import Context, StepResult, in_box, voxel_components


def run_instance_sanity(ctx: Context, p: dict) -> StepResult:
    """I1: drop furniture/appliance instances whose (shrunk) box is mostly wall and either barely own class
    or thin against a wall plane; own points on the wall plane inside a wall-dominated dropped box -> wall.

    Drop rule: (own < own_share_max and wall >= wall_share_min) or (wall > wall_share_thin and the instance
    is thinner than thickness_max_m along its nearest wall normal). Sanitary instances are out of scope.
    """
    if not ctx.has_instances:
        return StepResult(skipped="no instance ids")
    xyz, cls, h = ctx.xyz, ctx.labels, ctx.h
    labels = cls.copy()
    iid = ctx.instance_id.copy()
    wall = ctx.cid("wall")
    scope = set(p["classes"])
    dropped = []
    for inst in ctx.instances:
        if inst.get("class_name") not in scope:
            continue
        idx = ctx.instance_points(int(inst["id"]))
        if len(idx) < int(p["min_points"]):
            continue
        lo, hi = np.asarray(inst["bbox_min"], float), np.asarray(inst["bbox_max"], float)
        shrink = (hi - lo) * float(p["box_shrink"])
        box = in_box(xyz, lo + shrink, hi - shrink) & (h > float(p["min_height_m"]))
        n_box = int(box.sum())
        if n_box < int(p["min_box_points"]):
            continue
        own_class = ctx.cid(inst["class_name"])
        own = float((cls[box] == own_class).mean())
        wall_share = float((cls[box] == wall).mean())
        near = ctx.dwall[idx] < float(p["near_wall_m"])
        thickness = None
        if near.sum() >= int(p["min_near_points"]):
            k = int(np.bincount(ctx.wall_id[idx][near].astype(np.int64)).argmax())
            along = xyz[idx].astype(np.float64) @ np.asarray(ctx.walls[k]["normal"], float)
            thickness = float(np.percentile(along, 95) - np.percentile(along, 5))
        own_rule = own < float(p["own_share_max"]) and wall_share >= float(p["wall_share_min"])
        thin_rule = (wall_share > float(p["wall_share_thin"]) and wall_share >= float(p["wall_share_min"])
                     and thickness is not None and thickness < float(p["thickness_max_m"]))
        if not (own_rule or thin_rule) or inst.get("label") in set(p["protect_labels"]):
            continue
        relabelled = 0
        if p["relabel_to_wall"] and wall_share > float(p["wall_share_thin"]):
            member = np.zeros(ctx.N, dtype=bool)
            member[idx] = True
            member &= (cls == own_class) & (ctx.dwall <= float(p["relabel_wall_distance_m"])) & box
            labels[member] = wall
            relabelled = int(member.sum())
        iid[idx] = 0
        dropped.append({"id": int(inst["id"]), "label": inst.get("label"), "class": inst.get("class_name"),
                        "own_share": round(own, 3), "wall_share": round(wall_share, 3),
                        "thickness_m": None if thickness is None else round(thickness, 3),
                        "rule": "own" if own_rule else "wall_thin", "relabelled_to_wall": relabelled})
    if not dropped:
        return StepResult(stats={"dropped": []})
    gone = {record["id"] for record in dropped}
    instances = [copy.deepcopy(inst) for inst in ctx.instances if int(inst["id"]) not in gone]
    return StepResult(labels=labels, instance_id=iid, instances=instances, stats={"dropped": dropped})


def _box_volume(points: np.ndarray, pad: float) -> float:
    return float(np.prod(np.maximum(points.max(axis=0) - points.min(axis=0), pad)))


def run_instance_compactness(ctx: Context, p: dict) -> StepResult:
    """SRV-C: an hvac / ceiling equipment / electrical instance is implausible when its box volume exceeds
    ``volume_ratio`` x the box of its largest own 5 cm component, or it is taller than ``height_limit_m``
    while fewer than ``own_share_limit`` of the points in its box carry its class. Implausible instances
    shrink to the largest own component; with ``dissolve`` an instance whose core is still implausible is
    removed. Point classes never change, except with ``relabel_unlinked_on_host`` (needs fitted levels): the points an
    instance of ``relabel_classes`` loses (unlinked part of a shrunk instance, all points of a dissolved one) that lie on
    a wall plane (dwall <= host_wall_m, vertical) become wall, those on the ceiling level (|z - ceiling| <=
    host_ceiling_m, horizontal) become ceiling (speckles of a fake tall grille on a plain wall); the rest keeps its
    class. Only recipient classes are assigned; the kept core of a shrunk instance (the real grille / lamp) is never
    touched."""
    if not ctx.has_instances:
        return StepResult(skipped="no instance ids")
    xyz, cls = ctx.xyz, ctx.labels
    iid = ctx.instance_id.copy()
    instances = copy.deepcopy(ctx.instances)
    scope = set(p["classes"])
    relabel = bool(p["relabel_unlinked_on_host"]) and ctx.has_levels
    relabel_scope = set(p["relabel_classes"] or [])
    labels = cls.copy()
    host_wall = host_ceiling = None
    if relabel:
        allowed = ctx.recipient_mask()
        wall_id, ceiling_id = ctx.cid("wall"), ctx.cid("ceiling")
        if allowed[wall_id]:
            host_wall = (ctx.dwall <= float(p["host_wall_m"])) & ctx.vert
        if allowed[ceiling_id]:
            host_ceiling = (np.abs(xyz[:, 2] - ctx.ceil_z) <= float(p["host_ceiling_m"])) & ctx.horiz
    pad, limit, own_limit = float(p["pad_m"]), float(p["height_limit_m"]), float(p["own_share_limit"])
    records = []
    for inst in instances:
        if inst.get("class_name") not in scope:
            continue
        class_id = ctx.cid(inst["class_name"])
        own = ctx.instance_points(int(inst["id"]))
        own = own[cls[own] == class_id]
        if len(own) < int(p["min_points"]):
            continue
        component, size = voxel_components(xyz[own], float(p["voxel_m"]))
        main = own[component == int(np.argmax(size))]
        lo, hi = np.asarray(inst["bbox_min"], float), np.asarray(inst["bbox_max"], float)
        volume = float(np.prod(np.maximum(hi - lo, pad)))
        main_volume = _box_volume(xyz[main], pad)
        inside = in_box(xyz, lo, hi)
        own_share = float((cls[inside] == class_id).mean()) if inside.any() else 0.0
        height = float(hi[2] - lo[2])
        by_volume = volume > float(p["volume_ratio"]) * main_volume
        by_height = height > limit and own_share < own_limit
        record = {"id": int(inst["id"]), "label": inst.get("label"), "class": inst.get("class_name"),
                  "own_points": int(len(own)), "components": int(len(size)), "main_points": int(len(main)),
                  "bbox_height_m": round(height, 2), "box_own_share": round(own_share, 3),
                  "volume_ratio": round(volume / main_volume, 1), "shrunk": bool(by_volume or by_height)}
        if by_volume or by_height:
            unlinked = np.setdiff1d(own, main)
            iid[unlinked] = 0
            core = xyz[main].astype(np.float64)
            inst["bbox_min"], inst["bbox_max"] = core.min(axis=0).tolist(), core.max(axis=0).tolist()
            inst["centroid"] = core.mean(axis=0).tolist()
            inst["point_count"] = int(len(main))
            record.update(reason="volume" if by_volume else "height_own_share", points_unlinked=int(len(unlinked)))
            if p["dissolve"]:
                inside_core = in_box(xyz, core.min(axis=0), core.max(axis=0))
                core_share = float((cls[inside_core] == class_id).mean()) if inside_core.any() else 0.0
                core_height = float(core[:, 2].max() - core[:, 2].min())
                if core_height > limit and core_share < own_limit:
                    iid[main] = 0
                    inst["_dissolved"] = True
                    record.update(dissolved=True, points_unlinked=int(len(unlinked) + len(main)))
                    unlinked = np.concatenate([unlinked, main])
            if relabel and inst.get("class_name") in relabel_scope and len(unlinked):
                to_wall = np.zeros(len(unlinked), dtype=bool) if host_wall is None else host_wall[unlinked]
                to_ceiling = (np.zeros(len(unlinked), dtype=bool) if host_ceiling is None else host_ceiling[unlinked]) & ~to_wall
                labels[unlinked[to_wall]] = wall_id
                labels[unlinked[to_ceiling]] = ceiling_id
                record.update(to_wall=int(to_wall.sum()), to_ceiling=int(to_ceiling.sum()))
        records.append(record)
    changed = [record for record in records if record["shrunk"]]
    if not changed:
        return StepResult(stats={"checked": len(records), "shrunk": 0, "dissolved": 0})
    instances = [inst for inst in instances if not inst.pop("_dissolved", False)]
    relabelled = labels != cls
    return StepResult(labels=labels if relabelled.any() else None, instance_id=iid, instances=instances, stats={
        "checked": len(records), "shrunk": len(changed), "dissolved": sum(1 for r in changed if r.get("dissolved")),
        "to_wall": int(sum(r.get("to_wall", 0) for r in changed)),
        "to_ceiling": int(sum(r.get("to_ceiling", 0) for r in changed)), "instances": changed})
