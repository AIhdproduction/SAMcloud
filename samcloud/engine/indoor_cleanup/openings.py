# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Optional opening steps (on in the shipped config): G1R window off-plane and D1R mixed door/window openings.

Both use the per-point SAM view evidence of the score file when it is there (``evidence: true``, module
:mod:`.evidence`) and fall back to the geometry-only rule for older runs and for rows without evidence.

Window filter (``samcloud/colmap/window_filter.py``, section ``window_filter``, on by default) runs AFTER the whole
cleanup chain at the end of step 6 and deletes points seen through windows (more than its margin_m behind a window
plane, judged per camera). The two steps prepare its input and never fight it: G1R turns far-side (outside) window
points into unknown, which the filter would delete anyway when they are seen through an opening; with fewer
off-plane window points its RANSAC finds fewer false "window planes" in outside scenery or reflection sheets. G1R's
window-consensus keep is room side only, so the filter never sees a kept outside point as glazing. D1R with
evidence keeps the panes of a glazed (patio) door as window, so the filter still finds that opening and removes the
scenery seen through it (the geometry-only D1R turned the whole unit into door and hid the opening from the filter).
"""

from __future__ import annotations

import numpy as np

from samcloud.engine.indoor_cleanup.common import NEIGHBOURS_26, Context, StepResult, in_box, lookup
from samcloud.engine.indoor_cleanup.evidence import view_evidence


def _side_of(ctx: Context, idx: np.ndarray, signs: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """(+1 room side / -1 far side / 0 unknown, distance) from the nearest wall plane with a room sign whose extent
    (+margin) covers the point."""
    xyz = ctx.xyz[idx].astype(np.float64)
    best = np.full(len(idx), 1e9)
    side = np.zeros(len(idx), dtype=np.int8)
    for k, wall in enumerate(ctx.walls):
        if signs[k] == 0:
            continue
        normal = np.asarray(wall["normal"], float)
        sd = xyz @ normal + float(wall["offset"])
        ok = np.ones(len(idx), dtype=bool)
        if wall.get("extent"):
            t = xyz @ np.array([-normal[1], normal[0], 0.0])
            ok = (t >= wall["extent"][0] - margin) & (t <= wall["extent"][1] + margin)
        a = np.abs(sd)
        better = ok & (a < best)
        best[better] = a[better]
        side[better] = np.where(sd[better] * signs[k] > 0, 1, -1)
    side[best > 1e8] = 0
    return side, best


def _ransac_line(xy: np.ndarray, tolerance: float, rng, iterations: int):
    n = len(xy)
    best = (None, None, np.zeros(n, dtype=bool))
    if n < 20:
        return best
    for _ in range(iterations):
        i, j = rng.integers(0, n, 2)
        v = xy[j] - xy[i]
        length = np.hypot(*v)
        if length < 0.2:
            continue
        normal = np.array([-v[1], v[0]]) / length
        c = -float(normal @ xy[i])
        inliers = np.abs(xy @ normal + c) <= tolerance
        if inliers.sum() > best[2].sum():
            best = (normal, c, inliers)
    if best[0] is not None and best[2].sum() >= 10:
        points = best[2]
        mean = xy[points].mean(axis=0)
        _, _, vt = np.linalg.svd(xy[points] - mean, full_matrices=False)
        normal = vt[1]
        c = -float(normal @ mean)
        best = (normal, c, np.abs(xy @ normal + c) <= tolerance)
    return best


def _recess_planes(ctx: Context, cls: np.ndarray, signs: np.ndarray, p: dict) -> dict:
    """Window instances whose points lie mostly on one vertical plane parallel to and recess_min..recess_max
    behind the nearest wall plane (a set-back glazing): instance id -> (normal2d, c)."""
    out = {}
    if not ctx.has_instances:
        return out
    rng = np.random.default_rng(0)
    window = cls == ctx.cid("window")
    xyz = ctx.xyz.astype(np.float64)
    for inst in ctx.instances:
        if inst.get("class_name") != "window":
            continue
        idx = ctx.instance_points(int(inst["id"]))
        idx = idx[window[idx]]
        if len(idx) < int(p["min_instance_points"]):
            continue
        sub = idx if len(idx) <= int(p["ransac_max_points"]) else rng.choice(idx, int(p["ransac_max_points"]), replace=False)
        normal, c, inliers = _ransac_line(xyz[sub, :2], float(p["ransac_tolerance_m"]), rng, int(p["ransac_iterations"]))
        if normal is None or inliers.mean() < float(p["recess_share"]):
            continue
        near = ctx.dwall[idx] < 0.6
        if not near.any():
            continue
        k = int(np.bincount(ctx.wall_id[idx][near].astype(np.int64)).argmax())
        wall_normal = np.asarray(ctx.walls[k]["normal"], float)
        cosine = abs(float(normal @ wall_normal[:2])) / max(np.hypot(*wall_normal[:2]), 1e-9)
        if np.degrees(np.arccos(min(cosine, 1.0))) > float(p["recess_parallel_deg"]) or signs[k] == 0:
            continue
        sd = (xyz[sub][inliers] @ wall_normal + float(ctx.walls[k]["offset"])) * signs[k]
        behind = -float(np.median(sd))
        if float(p["recess_min_m"]) <= behind <= float(p["recess_max_m"]):
            out[int(inst["id"])] = (normal, c)
    return out


def _own_plane_components(ctx: Context, cand: np.ndarray, p: dict) -> np.ndarray:
    """Candidate window points in 26-connected voxel components that are mostly vertical, planar and large
    (their own glazing plane, e.g. a bay window): protected."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    grid = ctx.grid
    voxels, inverse = np.unique(grid.code, return_inverse=True)
    inverse = inverse.ravel()
    n_vox = len(voxels)
    voxel_cand = np.bincount(inverse[cand], minlength=n_vox)
    rows, cols = [], []
    for offset in NEIGHBOURS_26:
        position = lookup(voxels, voxels + grid.delta(offset))
        sel = (position >= 0) & (voxel_cand > 0)
        sel[sel] &= voxel_cand[position[sel]] > 0
        rows.append(np.flatnonzero(sel))
        cols.append(position[sel])
    r, c = np.concatenate(rows), np.concatenate(cols)
    _, comp = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n_vox, n_vox)), directed=False)
    ci = np.flatnonzero(cand)
    unique, back = np.unique(comp[inverse[ci]], return_inverse=True)
    n_pts = np.bincount(back)
    vertical = np.bincount(back, weights=ctx.vert[ci]) / n_pts
    planar = np.bincount(back, weights=ctx.planarity[ci]) / n_pts
    active = np.flatnonzero(voxel_cand > 0)
    voxels_per = np.bincount(comp[active], minlength=comp.max() + 1)[unique]
    area = voxels_per * float(ctx.settings["voxel_m"]) ** 2
    good = (vertical >= float(p["guard_vertical_share"])) & (planar >= float(p["guard_planarity"])) \
        & (area >= float(p["guard_min_area_m2"]))
    out = np.zeros(ctx.N, dtype=bool)
    out[ci[good[back]]] = True
    return out


def _inside_footprint(ctx: Context, idx: np.ndarray, p: dict) -> np.ndarray:
    """Points ``idx`` inside the closed 2D footprint of the floor and ceiling points (dilated by footprint_dilate_m): inside
    the building, never outside scenery."""
    from samcloud.colmap.window_filter import footprint_mask

    guard = np.isin(ctx.labels, ctx.cids(["floor", "ceiling"]))
    if not guard.any() or not len(idx):
        return np.zeros(len(idx), dtype=bool)
    settings = {"guard_cell_m": float(p["footprint_cell_m"]), "guard_close_m": float(p["footprint_close_m"]),
                "guard_dilate_m": float(p["footprint_dilate_m"])}
    inside = footprint_mask(ctx.xyz[idx, :2], ctx.xyz[guard, :2], settings)
    if str(p["footprint_guard"]).lower() == "envelope" and inside.any():
        # only the envelope band (reveal, outer pane, blind just outside the floor/ceiling edge); deep inside the footprint
        # (interior glass partitions and glazed doors) the old far-side rule stays
        core = footprint_mask(ctx.xyz[idx, :2], ctx.xyz[guard, :2], {**settings, "guard_dilate_m": 0.0})
        inside &= ~core
    return inside


def run_window_offplane(ctx: Context, p: dict) -> StepResult:
    """G1R: window points must lie on the glazing slab: within slab_distance_m of a wall plane, in the reveal
    (up to reveal_m behind it) or on a recessed glazing plane. Others: far side -> unknown, inside a sanitary box
    -> sanitary, else neighbour majority / top2 among ``replacements``, else unknown. Horizontal window points at
    floor level are left to L1; large vertical planar components (own glazing planes) are protected.

    With SAM view evidence (``evidence``, see :mod:`.evidence`): the far side stays unknown whatever SAM says (the
    outside scenery seen through the glass wins 'window' in every view, so window consensus is no proof of glass);
    a room-side off-plane point with window consensus (window share >= evidence_keep_share in >= evidence_min_views
    valid views) keeps window; another room-side point takes its SAM view winner when that is one of the
    ``replacements`` with share >= evidence_winner_share (a chair at the window -> furniture), else the geometry
    fallback. In-plane window points whose views say an object (winner in evidence_contra_classes with share >=
    evidence_winner_share, window share <= evidence_contra_window_max) take that class. Points without evidence
    (older runs, depth-fill rows) get exactly the geometry-only result.

    ``far_level_to_host``: a far-side point that is level (|normal z| >= far_level_normal_z) and within
    floor_tolerance_m of the floor level becomes floor (of the ceiling level: ceiling) instead of unknown - the
    threshold / terrace of a patio door at floor height, not see-through scenery.

    ``footprint_guard`` ("envelope" | "all" | false): the side test uses the nearest wall plane, which can be metres away. With
    "all" a window point inside the closed floor/ceiling footprint (dilated by footprint_dilate_m) is never 'far side' (it
    takes the room-side rules: window consensus keeps it) - interior glass partitions keep their glazing, but their glazed doors
    then read as windows for the plan (buero: 2 -> 1 rooms). "envelope" spares only the band just outside the footprint edge
    (reveal, outer pane, external blind); it also cost the buero plan that room in the points-only CAD check, so the default
    is false (old rule)."""
    cls = ctx.labels
    window, unknown, sanitary = ctx.cid("window"), ctx.cid("unknown"), ctx.cid("sanitary fixtures")
    is_window = cls == window
    widx = np.flatnonzero(is_window)
    if not len(widx):
        return StepResult(stats={"candidates": 0})
    signs, _ = ctx.interior_signs(cls)
    margin = float(p["side_extent_margin_m"])
    side, best = _side_of(ctx, widx, signs, margin)
    reveal = np.zeros(ctx.N, dtype=bool)
    reveal[widx] = (side < 0) & (best <= float(p["reveal_m"]))
    near_recess = np.zeros(ctx.N, dtype=bool)
    recesses = _recess_planes(ctx, cls, signs, p) if p["recess"] else {}
    for instance, (normal, c) in recesses.items():
        idx = ctx.instance_points(instance)
        idx = idx[is_window[idx]]
        near_recess[idx] = np.abs(ctx.xyz[idx, :2].astype(np.float64) @ normal + c) <= float(p["slab_distance_m"])
    floor_level = ctx.horiz & (np.abs(ctx.h) <= float(p["floor_tolerance_m"]))
    invalid = is_window & ~floor_level & (ctx.horiz | ((ctx.dwall > float(p["slab_distance_m"])) & ~reveal & ~near_recess))
    bad = invalid.copy()
    stats: dict = {"recess_planes": len(recesses)}
    if p["guard"]:
        protect = _own_plane_components(ctx, invalid & ~ctx.horiz, p) & (ctx.dwall <= float(p["guard_max_m"]))
        bad &= ~(protect & ~ctx.horiz)
        stats["protected_points"] = int(protect.sum())
    evidence = view_evidence(ctx, float(p["evidence_reach_m"])) if p["evidence"] else None
    stats["evidence"] = evidence is not None
    min_views = int(p["evidence_min_views"])
    allowed = np.zeros(ctx.n_values, dtype=bool)
    allowed[ctx.cids(p["replacements"])] = True
    labels = cls.copy()
    idx = np.flatnonzero(bad)
    far = _side_of(ctx, idx, signs, margin)[0] < 0 if len(idx) else np.zeros(0, dtype=bool)
    if str(p["footprint_guard"]).lower() not in ("false", "off", "none", "0") and far.any():
        inside = _inside_footprint(ctx, idx[far], p)
        far[np.flatnonzero(far)[inside]] = False
        stats["far_side_inside_footprint"] = int(inside.sum())
    if evidence is not None and len(idx):
        rows = evidence.rows(idx)
        consensus = (rows.class_share(window) >= float(p["evidence_keep_share"])) & (rows.valid >= min_views)
        keep = consensus & ~far  # never on the far side: see-through scenery has window consensus too
        stats["kept_by_window_consensus"] = int(keep.sum())
        stats["far_side_consensus_not_kept"] = int((consensus & far).sum())
        idx, far = idx[~keep], far[~keep]
    stats["candidates"] = int(len(idx))
    if len(idx):
        new = np.full(len(idx), -1, dtype=np.int64)
        new[far] = unknown
        if p["far_level_to_host"] and far.any():
            level = ctx.nz[idx] >= float(p["far_level_normal_z"])
            tolerance = float(p["floor_tolerance_m"])
            to_floor = far & level & (np.abs(ctx.h[idx]) <= tolerance)
            to_ceiling = far & level & ~to_floor & (np.abs(ctx.xyz[idx, 2] - ctx.ceil_z) <= tolerance)
            new[to_floor] = ctx.cid("floor")
            new[to_ceiling] = ctx.cid("ceiling")
            stats.update(far_side_floor=int(to_floor.sum()), far_side_ceiling=int(to_ceiling.sum()))
        todo = ~far
        in_sanitary = np.zeros(len(idx), dtype=bool)
        for inst in ctx.instances:
            if inst.get("class_name") == "sanitary fixtures":
                in_sanitary |= in_box(ctx.xyz[idx], inst["bbox_min"], inst["bbox_max"], float(p["sanitary_pad_m"]))
        to_sanitary = todo & in_sanitary
        new[to_sanitary] = sanitary
        todo &= ~to_sanitary
        stats.update(far_side_unknown=int((far & (new == unknown)).sum()), to_sanitary=int(to_sanitary.sum()))
        rest = np.flatnonzero(todo)
        if len(rest) and evidence is not None:  # the SAM winner of the point's own (or neighbour) views
            rows = evidence.rows(idx[rest])
            winner, share = rows.top()
            ok = (rows.valid >= min_views) & (share >= float(p["evidence_winner_share"])) & (winner != window) \
                & allowed[np.clip(winner, 0, len(allowed) - 1)]
            new[rest[ok]] = winner[ok]
            stats["room_side_sam_winner"] = int(ok.sum())
            rest = rest[~ok]
        if len(rest):
            hist, voxel_of = ctx.voxel_neighbour_hist(cls)
            nb = hist[voxel_of[idx[rest]]].astype(np.float64)
            allowed_nb = np.zeros(nb.shape[1], dtype=bool)
            allowed_nb[ctx.cids(p["replacements"])] = True
            nb[:, ~allowed_nb] = 0
            total = nb.sum(axis=1)
            majority = nb.argmax(axis=1)
            share = nb.max(axis=1) / np.maximum(total, 1)
            result = np.full(len(rest), unknown, dtype=np.int64)
            ok = (total >= int(p["neighbour_min"])) & (share >= float(p["neighbour_share"]))
            result[ok] = majority[ok]
            if "top2_class" in ctx.scores and "top2_conf" in ctx.scores:
                top2 = ctx.scores["top2_class"][idx[rest]].astype(np.int64)
                conf = ctx.scores["top2_conf"][idx[rest]].astype(np.float32)
                valid = (top2 >= 0) & (top2 < len(allowed_nb))
                ok2 = ~ok & valid & allowed_nb[np.clip(top2, 0, len(allowed_nb) - 1)] & (conf > float(p["top2_min_conf"]))
                result[ok2] = top2[ok2]
                stats["interior_top2"] = int(ok2.sum())
            stats["interior_neighbour"] = int(ok.sum())
            new[rest] = result
        labels[idx] = new.astype(labels.dtype)
    if evidence is not None:  # in-plane contradiction: window points whose views say an object
        cand = np.flatnonzero((labels == window) & ~floor_level)
        contra_ids = np.asarray(ctx.cids(p["evidence_contra_classes"]), dtype=np.int64)
        if len(cand) and len(contra_ids):
            rows = evidence.rows(cand)
            winner, share = rows.top()
            contra = (rows.valid >= min_views) & np.isin(winner, contra_ids) \
                & (share >= float(p["evidence_winner_share"])) \
                & (rows.class_share(window) <= float(p["evidence_contra_window_max"]))
            labels[cand[contra]] = winner[contra].astype(labels.dtype)
            stats["contradiction_to_object"] = int(contra.sum())
    if not (labels != cls).any():
        return StepResult(stats=stats)
    return StepResult(labels=labels, stats=stats)


def _door_shaped(h: np.ndarray, p: dict) -> bool:
    p5, p98 = np.percentile(h, [5, 98])
    return bool(p5 <= float(p["door_bottom_m"]) and p98 - p5 >= float(p["door_min_height_m"]))


def run_mixed_openings(ctx: Context, p: dict) -> StepResult:
    """D1R: a door/window instance unit (its points within near_m of a wall plane, plus unowned door/window points
    within attach_m) with both classes >= mix_min that is door-shaped (bottom <= door_bottom_m, height >=
    door_min_height_m) becomes door. Units mostly inside a kitchen or sanitary box are skipped.

    With SAM view evidence (``evidence``, see :mod:`.evidence`): a door-shaped unit still never becomes window (a
    glazed patio door is a door), but its points with strong window evidence (window share >= evidence_keep_share
    in >= evidence_min_views valid views and door share < evidence_target_min_share) keep window: frame and handle
    door, the panes window. A unit that is not door-shaped becomes window with glass proof (>= evidence_glass_min of
    its evidenced window points have window share >= evidence_glass_share and the mean window share exceeds the
    mean door share by >= evidence_margin; ``evidence_glass_to_window``), or door when the door evidence leads by
    that margin; the same per-point keep rule protects points with strong evidence for their own class. Without
    evidence columns the step is skipped (``require_evidence``, default): the geometry-only rule turns whole glazed
    patio doors into doors. With ``require_evidence: false`` it applies instead. Points without evidence (depth fill)
    always follow the unit."""
    from scipy.spatial import cKDTree

    if not ctx.has_instances:
        return StepResult(skipped="no instance ids")
    evidence = view_evidence(ctx, float(p["evidence_reach_m"])) if p["evidence"] else None
    if evidence is None and p["evidence"] and p.get("require_evidence", True):
        return StepResult(skipped="no SAM view evidence (scores older than the evidence columns)")
    xyz, h, cls, iid = ctx.xyz, ctx.h, ctx.labels, ctx.instance_id
    door, window = ctx.cid("door"), ctx.cid("window")
    kitchen_labels = set(p["kitchen_labels"])
    kitchen = np.zeros(ctx.N, dtype=bool)
    sanitary = np.zeros(ctx.N, dtype=bool)
    for inst in ctx.instances:
        if inst.get("label") in kitchen_labels:
            kitchen |= in_box(xyz, inst["bbox_min"], inst["bbox_max"], float(p["kitchen_pad_m"]))
        if inst.get("class_name") == "sanitary fixtures":
            sanitary |= in_box(xyz, inst["bbox_min"], inst["bbox_max"], float(p["sanitary_pad_m"]))
    kitchen &= (h > 0.05) & (h < ctx.Hc - 0.15)
    cand = ((cls == door) | (cls == window)) & (ctx.dwall <= float(p["near_m"])) & ~ctx.horiz
    idx = np.flatnonzero(cand)
    owned = iid[idx] > 0
    a, u = idx[owned], idx[~owned]
    if len(u) and len(a):
        distance, nearest = cKDTree(xyz[a]).query(xyz[u], distance_upper_bound=float(p["attach_m"]), workers=-1)
        ok = np.isfinite(distance)
        attached, attached_to = u[ok], iid[a[nearest[ok]]]
    else:
        attached, attached_to = u[:0], iid[u[:0]]
    min_views = int(p["evidence_min_views"])
    labels = cls.copy()
    records = []
    for k in np.unique(iid[a]):
        unit = np.concatenate([a[iid[a] == k], attached[attached_to == k]])
        if len(unit) < int(p["min_points"]):
            continue
        is_door, is_window = cls[unit] == door, cls[unit] == window
        share_door, share_window = float(is_door.mean()), float(is_window.mean())
        mixed = min(share_door, share_window) >= float(p["mix_min"])
        skipped = kitchen[unit].mean() > 0.5 or sanitary[unit].mean() > 0.5
        if not mixed or skipped:
            continue
        door_shaped = _door_shaped(h[unit], p)
        record = {"instance": int(k), "points": int(len(unit)), "door": round(share_door, 3),
                  "window": round(share_window, 3), "door_shaped": door_shaped}
        if evidence is None:
            if not door_shaped:
                continue
            turn = unit[is_window]
            labels[turn] = door
            records.append({**record, "to": "door", "changed": int(len(turn))})
            continue
        rows = evidence.rows(unit)
        share_w, share_d = rows.class_share(window), rows.class_share(door)
        solid = rows.has & (rows.valid >= min_views)
        glazed = solid[is_window]
        glass = float(((share_w[is_window] >= float(p["evidence_glass_share"])) & glazed).sum() / max(glazed.sum(), 1)) \
            if is_window.any() else 0.0
        mean_w = float(share_w[rows.has].mean()) if rows.has.any() else 0.0
        mean_d = float(share_d[rows.has].mean()) if rows.has.any() else 0.0
        margin = float(p["evidence_margin"])
        if door_shaped:  # a glazed door is a door: never window as a unit
            target = door
        elif p["evidence_glass_to_window"] and glass >= float(p["evidence_glass_min"]) and mean_w - mean_d >= margin:
            target = window
        elif mean_d - mean_w >= margin:
            target = door
        else:
            continue
        other = is_window if target == door else is_door
        target_share = share_d if target == door else share_w
        other_share = share_w if target == door else share_d
        keep = solid & (other_share >= float(p["evidence_keep_share"])) & (target_share < float(p["evidence_target_min_share"]))
        turn = unit[other & ~keep]
        labels[turn] = target
        records.append({**record, "glass": round(glass, 3), "window_evidence": round(mean_w, 3),
                        "door_evidence": round(mean_d, 3), "to": ctx.name(target), "changed": int(len(turn)),
                        "kept_by_evidence": int((other & keep).sum())})
    return StepResult(labels=labels, stats={"evidence": evidence is not None, "units_changed": records})
