# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Step ``instance_repair``: make furniture / appliance instances match one real object each.

Five generic rules, applied in this order on every instance of ``classes``:

1. transient -- an instance that the photos show as a person (the camera operator of a 360 capture, a passer-by) is no
   object: its id is dropped and its points become unknown.  Evidence: ``ctx.shared["person_share"]`` = {instance id:
   share of the instance's visible sample points that fall on a SAM person mask}, filled by
   :func:`samcloud.engine.indoor_cleanup.transient.person_shares` (no evidence -> the rule is skipped).
2. split -- an instance too large for one object of its label (``split_max_size_m``) whose plan occupancy falls apart
   into separate cores once necks narrower than ``split_neck_m`` are cut is split (every part a real object of its
   own: enough points, share and vertical extent) is split; the largest part keeps the id and the
   label, each other part gets a new id and the label its per-point SAM fine terms vote for (else the old label).
3. merge -- pieces of one surface object (``merge_labels``: tables, desks, counters, shelves) that touch in plan
   (box gap <= ``merge_gap_m``) and share the top height (<= ``merge_top_m``) become one instance.
4. complete -- a floor-standing piece (``complete_labels``) whose points stop well above the floor gets the points of
   its own class without instance directly below it (inside its plan box), when they reach down to the floor.
5. relabel -- the label follows clear evidence only: the per-point fine terms vote with a clear majority for another
   label of the same role (``vote_groups``: storage stays storage, tables stay tables; a label whose size rule is broken
   may change role), or a "television" stands on a desk / table at desk height and is desk sized (-> monitor).  Unclear cases keep
   their label.

Point classes change only in rule 1 (transient -> unknown); everything else edits instance ids and instances.json.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from samcloud.engine.indoor_cleanup.common import Context, StepResult

TABLE_WORDS = ("table", "desk")
SCREEN_LABELS = ("television", "tv", "screen")


def _family(label: str) -> str:
    text = str(label or "").strip().lower()
    return "table" if any(word in text for word in TABLE_WORDS) else text


def _bbox(points: np.ndarray) -> tuple[list[float], list[float]]:
    return points.min(axis=0).astype(float).tolist(), points.max(axis=0).astype(float).tolist()


def _refresh(inst: dict, points: np.ndarray) -> None:
    inst["bbox_min"], inst["bbox_max"] = _bbox(points)
    inst["centroid"] = points.mean(axis=0).astype(float).tolist()
    inst["point_count"] = int(len(points))


def _plan_components(xy: np.ndarray, cell: float, erode_cells: int) -> np.ndarray:
    """Component index per point of the eroded plan occupancy (thin necks between objects break); 0 = no core."""
    from scipy import ndimage

    ij = np.floor((xy - xy.min(axis=0)) / cell).astype(np.int64) + erode_cells + 1
    shape = ij.max(axis=0) + erode_cells + 2
    grid = np.zeros(shape, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_closing(grid, structure=np.ones((3, 3), dtype=bool))  # close scan speckle holes first
    core = ndimage.binary_erosion(grid, structure=np.ones((3, 3), dtype=bool), iterations=erode_cells) if erode_cells else grid
    labels, _ = ndimage.label(core, structure=np.ones((3, 3), dtype=bool))
    return labels[ij[:, 0], ij[:, 1]]


def _longest_side(xy: np.ndarray) -> float:
    """Longest side of the robust oriented plan box (2..98 % along the principal axes)."""
    centred = xy - xy.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(centred.T))
    local = centred @ vectors
    return float(np.max(np.percentile(local, 98, axis=0) - np.percentile(local, 2, axis=0)))


def _family_votes(ctx: Context, idx: np.ndarray) -> dict[str, int]:
    terms = ctx.shared.get("fine_terms")
    names = ctx.shared.get("fine_labels")
    if terms is None or not names:
        return {}
    values = np.asarray(terms)[idx]
    values = values[(values > 0) & (values <= len(names))]
    votes: dict[str, int] = {}
    for value, count in zip(*np.unique(values, return_counts=True)):
        family = _family(names[int(value) - 1])
        votes[family] = votes.get(family, 0) + int(count)
    return votes


def _table_label(top_h: float, p: dict) -> str:
    return "coffee table" if top_h < float(p["coffee_table_top_max_m"]) else "table"


def run_instance_repair(ctx: Context, p: dict) -> StepResult:
    if not ctx.has_instances:
        return StepResult(skipped="no instance ids")
    scope = set(p["classes"])
    iid = ctx.instance_id.copy()
    labels = ctx.labels.copy()
    instances = copy.deepcopy(ctx.instances)
    by_id = {int(inst["id"]): inst for inst in instances}
    floor = ctx.floor_z if ctx.has_levels else float(np.percentile(ctx.xyz[:, 2], 2))
    xyz = ctx.xyz
    stats: dict[str, Any] = {"transient": [], "split": [], "merged": [], "completed": [], "relabelled": []}

    def points(instance: int) -> np.ndarray:
        return np.flatnonzero(iid == instance)

    # 1. transient (person) instances
    shares = ctx.shared.get("person_share") or {}
    unknown = ctx.cid("unknown")
    if shares:  # the strongest person evidence, for the report (also when nothing is dropped)
        ranked = sorted(shares.items(), key=lambda kv: -(float(kv[1].get("share", 0.0)) if isinstance(kv[1], dict) else float(kv[1])))
        stats["person_checked"] = len(shares)
        stats["person_top"] = [{"id": int(k), "label": (by_id.get(int(k)) or {}).get("label"),
                                "share": round(float(v.get("share", 0.0)) if isinstance(v, dict) else float(v), 3),
                                "views": int(v.get("views", 1)) if isinstance(v, dict) else 1} for k, v in ranked[:5]]
    for key, value in shares.items():
        inst = by_id.get(int(key))
        if inst is None or inst.get("class_name") not in scope:
            continue
        share = float(value.get("share", 0.0)) if isinstance(value, dict) else float(value)
        views = int(value.get("views", 1)) if isinstance(value, dict) else 1
        if share < float(p["person_share_min"]) or views < int(p["person_min_views"]):
            continue
        idx = points(int(key))
        labels[idx[labels[idx] == ctx.cid(inst["class_name"])]] = unknown
        iid[idx] = 0
        inst["_drop"] = True
        stats["transient"].append({"id": int(key), "label": inst.get("label"), "person_share": round(share, 3),
                                   "views": views, "points": int(len(idx))})

    # 2. split instances that are several objects
    next_id = max([int(i["id"]) for i in instances] + [int(iid.max()) if len(iid) else 0]) + 1
    cell = float(p["split_cell_m"])
    erode_cells = max(0, int(round(float(p["split_neck_m"]) / cell / 2.0)))
    max_sizes = {str(key).lower(): float(value) for key, value in (p["split_max_size_m"] or {}).items()}
    for inst in list(instances):
        limit = max_sizes.get(str(inst.get("label") or "").lower())
        if inst.get("_drop") or inst.get("class_name") not in scope or limit is None:
            continue
        idx = points(int(inst["id"]))
        above = idx[xyz[idx, 2] > floor + float(p["split_floor_band_m"])]
        if len(above) < 2 * int(p["split_min_points"]) or _longest_side(xyz[above, :2]) <= limit:
            continue  # only an instance too large for one object of its label can be several objects
        comp = _plan_components(xyz[above, :2].astype(np.float64), cell, erode_cells)
        ids, counts = np.unique(comp[comp > 0], return_counts=True)
        cores = [k for k, n in zip(ids, counts) if n >= int(p["split_core_points"])]
        if len(cores) < 2:
            continue
        from scipy.spatial import cKDTree

        core_rows = np.concatenate([np.flatnonzero(comp == k) for k in cores])
        core_owner = np.concatenate([np.full(int((comp == k).sum()), j) for j, k in enumerate(cores)])
        _, nearest = cKDTree(xyz[above[core_rows], :2]).query(xyz[above, :2])
        owner = core_owner[nearest]
        parts = []
        for j in range(len(cores)):
            member = above[owner == j]
            extent = float(np.percentile(xyz[member, 2], 98) - np.percentile(xyz[member, 2], 2)) if len(member) else 0.0
            if (len(member) >= int(p["split_min_points"]) and len(member) >= float(p["split_min_share"]) * len(above)
                    and extent >= float(p["split_min_height_m"])):
                parts.append(member)
        parts.sort(key=len, reverse=True)
        # a real second object is comparable in size to the first: small remnants (a leg, a rim) stay with it
        parts = [part for part in parts if len(part) >= float(p["split_min_part_ratio"]) * len(parts[0])] if parts else []
        if len(parts) < 2:
            continue
        # points outside the real parts (floor band, specks) follow the nearest part
        from scipy.spatial import cKDTree

        owner = np.concatenate([np.full(len(part), k) for k, part in enumerate(parts)])
        tree = cKDTree(xyz[np.concatenate(parts), :2])
        _, nearest = tree.query(xyz[idx, :2])
        assigned = owner[nearest]
        record = {"id": int(inst["id"]), "label": inst.get("label"), "parts": []}
        for k in range(len(parts)):
            member = idx[assigned == k]
            if k == 0:
                _refresh(inst, xyz[member].astype(np.float64))
                record["parts"].append({"id": int(inst["id"]), "label": inst.get("label"), "points": int(len(member))})
                continue
            votes = _family_votes(ctx, member)
            for other in p["vote_other_class_labels"]:
                votes.pop(_family(other), None)
            total = sum(votes.values())
            winner = max(votes, key=votes.get) if votes else None
            new_label = inst.get("label")
            if winner and total >= int(p["vote_min_points"]) and votes[winner] >= float(p["vote_share_min"]) * total:
                new_label = _table_label(float(np.percentile(xyz[member, 2], 95) - floor), p) if winner == "table" else winner
            new = copy.deepcopy(inst)
            new.update({"id": next_id, "label": new_label, "split_from": int(inst["id"])})
            _refresh(new, xyz[member].astype(np.float64))
            iid[member] = next_id
            instances.append(new)
            by_id[next_id] = new
            record["parts"].append({"id": next_id, "label": new_label, "points": int(len(member))})
            next_id += 1
        stats["split"].append(record)

    # 3. merge pieces of one surface object
    merge_families = {_family(label) for label in p["merge_labels"]}

    def top(instance: dict) -> float:
        idx = points(int(instance["id"]))
        return float(np.percentile(xyz[idx, 2], 95)) if len(idx) else float(instance["bbox_max"][2])

    candidates = [inst for inst in instances if not inst.get("_drop") and inst.get("class_name") in scope
                  and _family(inst.get("label")) in merge_families and len(points(int(inst["id"])))]
    parent = {int(inst["id"]): int(inst["id"]) for inst in candidates}

    def root(key: int) -> int:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    tops = {int(inst["id"]): top(inst) for inst in candidates}
    boxes = {int(inst["id"]): (np.asarray(inst["bbox_min"][:2], float), np.asarray(inst["bbox_max"][:2], float))
             for inst in candidates}
    for a_index, a in enumerate(candidates):
        for b in candidates[a_index + 1:]:
            if _family(a.get("label")) != _family(b.get("label")):
                continue
            ka, kb = int(a["id"]), int(b["id"])
            lo_a, hi_a = boxes[ka]
            lo_b, hi_b = boxes[kb]
            gap = float(np.max(np.maximum(lo_a - hi_b, lo_b - hi_a)))
            if gap <= float(p["merge_gap_m"]) and abs(tops[ka] - tops[kb]) <= float(p["merge_top_m"]):
                parent[root(kb)] = root(ka)
    groups: dict[int, list[int]] = {}
    for key in parent:
        groups.setdefault(root(key), []).append(key)
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda key: -len(points(key)))
        keep = by_id[members[0]]
        for other in members[1:]:
            iid[iid == other] = members[0]
            by_id[other]["_drop"] = True
        idx = points(members[0])
        _refresh(keep, xyz[idx].astype(np.float64))
        keep["merged_from"] = sorted(int(m) for m in members[1:])
        stats["merged"].append({"id": members[0], "label": keep.get("label"), "merged": sorted(members[1:])})

    # 4. complete floor-standing pieces down to the floor
    complete = {str(label).lower() for label in p["complete_labels"]}
    for inst in instances:
        if inst.get("_drop") or inst.get("class_name") not in scope or str(inst.get("label") or "").lower() not in complete:
            continue
        idx = points(int(inst["id"]))
        if len(idx) < int(p["complete_min_instance_points"]):
            continue
        bottom = float(np.percentile(xyz[idx, 2], 2))
        if bottom - floor < float(p["complete_min_gap_m"]):
            continue
        lo, hi = xyz[idx, :2].min(axis=0) - float(p["complete_margin_m"]), xyz[idx, :2].max(axis=0) + float(p["complete_margin_m"])
        own = ctx.cid(inst["class_name"])
        below = ((iid == 0) & (labels == own) & (xyz[:, 2] > floor + 0.01) & (xyz[:, 2] < bottom)
                 & (xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0]) & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1]))
        cand = np.flatnonzero(below)
        if len(cand) < int(p["complete_min_points"]):
            continue
        bins = np.arange(floor, bottom + 0.05, 0.05)
        filled = np.histogram(xyz[cand, 2], bins=bins)[0] > 0
        if not len(filled) or filled.mean() < float(p["complete_fill_min"]) or float(xyz[cand, 2].min()) - floor > float(p["complete_reach_m"]):
            continue
        iid[cand] = int(inst["id"])
        _refresh(inst, xyz[points(int(inst["id"]))].astype(np.float64))
        stats["completed"].append({"id": int(inst["id"]), "label": inst.get("label"), "added_points": int(len(cand)),
                                   "bottom_before_m": round(bottom - floor, 3),
                                   "bottom_after_m": round(float(inst["bbox_min"][2]) - floor, 3)})

    # 5. relabel on clear evidence
    tables = [inst for inst in instances if not inst.get("_drop") and _family(inst.get("label")) == "table"]
    for inst in instances:
        if inst.get("_drop") or inst.get("class_name") not in scope:
            continue
        idx = points(int(inst["id"]))
        if not len(idx):
            continue
        label = str(inst.get("label") or "").lower()
        lo, hi = np.asarray(inst["bbox_min"], float), np.asarray(inst["bbox_max"], float)
        new_label, reason = None, None
        if label in SCREEN_LABELS and lo[2] - floor >= float(p["monitor_min_bottom_m"]):
            width = float(max(hi[0] - lo[0], hi[1] - lo[1]))
            centre = (lo[:2] + hi[:2]) / 2.0
            on_table = any(np.all(centre >= np.asarray(t["bbox_min"][:2]) - 0.05) and np.all(centre <= np.asarray(t["bbox_max"][:2]) + 0.05)
                           and abs(float(t["bbox_max"][2]) - float(lo[2])) <= float(p["monitor_table_gap_m"]) for t in tables)
            if on_table and width <= float(p["monitor_max_width_m"]):
                new_label, reason = "monitor", "screen on a desk"
        votable = (inst.get("class_name") in set(p["vote_classes"])
                   and label not in {str(x).lower() for x in [*p["vote_keep_labels"], *p["vote_other_class_labels"]]})
        if new_label is None and votable:
            votes = _family_votes(ctx, idx)
            for other in p["vote_other_class_labels"]:  # a vote for another class is no label evidence here
                votes.pop(_family(other), None)
            total = sum(votes.values())
            own = votes.get(_family(label), 0)
            if total >= int(p["vote_min_points"]):
                winner = max(votes, key=votes.get)
                groups = {str(name).lower(): str(group) for group, names in (p["vote_groups"] or {}).items() for name in names}
                same_role = label in ("furniture", "") or groups.get(_family(label), groups.get(label)) == groups.get(winner)
                oversize = p["vote_cross_max_size_m"].get(label)
                if not same_role and oversize is not None and _longest_side(xyz[idx, :2]) > float(oversize):
                    same_role = True  # e.g. a 'nightstand' longer than any nightstand: the votes may name another role
                if (winner != _family(label) and same_role and votes[winner] >= float(p["vote_share_min"]) * total
                        and own <= float(p["vote_own_max"]) * total):
                    top_h = float(np.percentile(xyz[idx, 2], 95) - floor)
                    if winner == "table":
                        new_label = _table_label(top_h, p)
                    else:
                        new_label = winner
                    reason = f"fine terms {votes[winner]}/{total}"
        if new_label and new_label != label:
            stats["relabelled"].append({"id": int(inst["id"]), "from": inst.get("label"), "to": new_label, "reason": reason})
            inst["label_before_repair"] = inst.get("label")
            inst["label"] = new_label

    kept = [inst for inst in instances if not inst.pop("_drop", False)]
    actions = ("transient", "split", "merged", "completed", "relabelled")
    if not any(stats[key] for key in actions):
        return StepResult(stats={**{key: [] for key in actions}, **{k: v for k, v in stats.items() if k not in actions}})
    summary = {key: len(stats[key]) for key in actions}
    stats["counts"] = summary
    return StepResult(labels=labels if (labels != ctx.labels).any() else None, instance_id=iid, instances=kept, stats=stats)
