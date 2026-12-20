# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""W: washbasins. The rim is the densest horizontal off-wall level in the basin column; below it a vanity
cabinet is furniture, a pedestal is sanitary; the rim band is sanitary. W3 uses SAM score evidence for the
cabinet, W1 completes it geometrically. Construction material (baskets, bottles) is never relabelled; basins
inside the kitchen zone are left to the kitchen step."""

from __future__ import annotations

import numpy as np

from samcloud.engine.indoor_cleanup.common import Context, StepResult, in_box, in_box_xy, voxel_components


def _kitchen_zone(ctx: Context, p: dict) -> np.ndarray:
    labels = set(p["anchor_labels"])
    zone = np.zeros(ctx.N, dtype=bool)
    for inst in ctx.instances:
        if inst.get("label") in labels:
            zone |= in_box(ctx.xyz, inst["bbox_min"], inst["bbox_max"], float(p["kitchen_pad_m"]))
    return zone & (ctx.h > 0.05) & (ctx.h < ctx.Hc - 0.10)


def detect_basins(ctx: Context, p: dict) -> tuple[list[dict], list[dict]]:
    """Washbasin instances outside the kitchen zone with their rim height (label independent)."""
    xyz, h = ctx.xyz, ctx.h
    kitchen = _kitchen_zone(ctx, p)
    labels = set(p["basin_labels"])
    basins, skipped = [], []
    for inst in ctx.instances:
        if inst.get("class_name") != "sanitary fixtures" or inst.get("label") not in labels:
            continue
        lo, hi = np.asarray(inst["bbox_min"], float), np.asarray(inst["bbox_max"], float)
        column = in_box_xy(xyz, lo, hi, float(p["column_pad_m"]))
        in_kitchen = int((column & kitchen).sum())
        if in_kitchen >= int(p["kitchen_min_points"]):
            skipped.append({"id": int(inst["id"]), "kitchen_points": in_kitchen})
            continue
        low, high = float(p["rim_low_m"]), float(p["rim_high_m"])
        sel = column & ctx.horiz & (h > low) & (h < high) & (ctx.dwall > float(p["offplane_m"]))
        if sel.sum() >= int(p["rim_min_points"]):
            hist, edges = np.histogram(h[sel], bins=np.arange(low, high + 0.01, 0.01))
            rim, source = float(edges[int(np.argmax(hist))] + 0.005), "peak"
        else:
            rim, source = float(hi[2] - ctx.floor_z - float(p["rim_fallback_below_top_m"])), "bbox"
        basins.append({"id": int(inst["id"]), "lo": lo, "hi": hi, "col": column, "rim": rim, "rim_source": source})
    return basins, skipped


def _wall_direction(ctx: Context, column: np.ndarray) -> np.ndarray:
    on_wall = column & (ctx.wall_id >= 0)
    if on_wall.any():
        k = int(np.bincount(ctx.wall_id[on_wall].astype(np.int64)).argmax())
        normal = np.asarray(ctx.walls[k]["normal"], float)
        return np.array([-normal[1], normal[0], 0.0])
    return np.array([1.0, 0.0, 0.0])


def _w3(ctx: Context, p: dict, cls: np.ndarray, basins: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """W3: below the rim, points with furniture evidence (top1, or top2 with conf >= ratio x top1) become furniture;
    off-wall components seeded by enough furniture evidence grow; wall points in the rim band with sanitary top2
    become sanitary."""
    scores = ctx.scores
    labels = cls.copy()
    if not all(key in scores for key in ("top1_class", "top2_class", "top1_conf", "top2_conf")):
        return labels, [{"skipped": "no score evidence"}]
    xyz, h = ctx.xyz, ctx.h
    furniture, sanitary = ctx.cid("furniture"), ctx.cid("sanitary fixtures")
    unknown, door, wall = ctx.cid("unknown"), ctx.cid("door"), ctx.cid("wall")
    t1, t2 = scores["top1_class"], scores["top2_class"]
    c1, c2 = scores["top1_conf"].astype(np.float32), scores["top2_conf"].astype(np.float32)
    off = ctx.dwall > float(p["offplane_m"])
    delta = float(p["w3_delta_m"])
    stats = []
    for basin in basins:
        rim = basin["rim"]
        column = in_box_xy(xyz, basin["lo"], basin["hi"], float(p["w3_pad_m"]))
        band = column & (h > float(p["w3_band_low_m"])) & (h < rim - delta)
        evidence_pool = band & (np.isin(cls, [sanitary, unknown, door, furniture]) | ((cls == wall) & off))
        evidence = evidence_pool & ((t1 == furniture) | ((t2 == furniture) & (c2 >= float(p["w3_ratio"]) * c1)))
        new = evidence & (cls != furniture)
        cand = np.flatnonzero(band & off & np.isin(cls, [sanitary, unknown, door, wall, furniture]))
        if len(cand) >= int(p["w3_grow_min_points"]):
            comp, size = voxel_components(xyz[cand], float(p["w3_voxel_m"]))
            seeds = (evidence | (cls == furniture))[cand]
            share = np.bincount(comp, weights=seeds, minlength=len(size)) / np.maximum(size, 1)
            grow = (size >= int(p["w3_grow_min_points"])) & (share >= float(p["w3_grow_share"]))
            new[cand[grow[comp]]] = True
        new &= cls != furniture
        labels[new] = furniture
        rim_band = basin["col"] & (h >= rim - delta) & (h <= rim + float(p["rim_above_m"])) & (cls == wall) & off \
            & (t2 == sanitary)
        labels[rim_band] = sanitary
        stats.append({"id": basin["id"], "rim_h": round(rim, 3), "to_furniture": int(new.sum()),
                      "rim_to_sanitary": int(rim_band.sum())})
    return labels, stats


def _footprint_width(xyz: np.ndarray, sel: np.ndarray, direction: np.ndarray, cell: float, min_points: int) -> float:
    """Width along the wall of the largest 8-connected footprint of body cells (>= min_points points per cell)."""
    from scipy.ndimage import label

    if sel.sum() < min_points:
        return 0.0
    across = np.array([-direction[1], direction[0]])
    a = xyz[sel] @ direction
    b = xyz[sel][:, :2] @ across
    ia = np.floor((a - a.min()) / cell).astype(int)
    ib = np.floor((b - b.min()) / cell).astype(int)
    grid = np.zeros((ia.max() + 1, ib.max() + 1), int)
    np.add.at(grid, (ia, ib), 1)
    regions, count = label(grid >= min_points, structure=np.ones((3, 3)))
    if count == 0:
        return 0.0
    totals = np.bincount(regions.ravel(), weights=grid.ravel(), minlength=count + 1)[1:]
    biggest = int(np.argmax(totals)) + 1
    rows = np.flatnonzero((regions == biggest).any(axis=1))
    return float((rows.max() - rows.min() + 1) * cell)


def _body_test(ctx: Context, p: dict, cls: np.ndarray, basin: dict) -> bool:
    """Cabinet body below the rim from non-CM points: furniture, or off-wall sanitary/unknown/door/wall."""
    xyz, h = ctx.xyz, ctx.h
    furniture = ctx.cid("furniture")
    body_classes = ctx.cids(["furniture", "sanitary fixtures", "unknown", "door", "wall"])
    column, rim = basin["col"], basin["rim"]
    direction = _wall_direction(ctx, column)
    low, top_gap, step = float(p["body_low_m"]), float(p["body_gap_m"]), float(p["slice_m"])
    body = column & np.isin(cls, body_classes) & ((ctx.dwall > float(p["body_offwall_m"])) | (cls == furniture)) \
        & (h > low) & (h < rim - top_gap)
    edges = np.arange(low, max(rim - top_gap, low + 0.05) + 1e-6, step)
    hb = h[body]
    populated = np.array([((hb >= a) & (hb < a + step)).sum() >= int(p["slice_min_points"]) for a in edges[:-1]]) \
        if len(edges) > 1 else np.array([], dtype=bool)
    basin.update(body_bottom=None, cover=0.0, span=0.0, fp_width=0.0)
    if not populated.any():
        return False
    first = int(np.argmax(populated))
    window = populated[first:]
    top = column & (h >= rim - 0.10) & (h <= rim + 0.05) & (ctx.dwall > float(p["offplane_m"]))
    basin_width = np.ptp(xyz[top] @ direction) if top.sum() > 20 else float(np.ptp((basin["hi"] - basin["lo"])[:2]))
    bottom = float(edges[first])
    sel = body & (h >= bottom)
    spread = np.percentile(xyz[sel] @ direction, [3, 97])
    basin.update(cover=float(window.mean()), span=float((spread[1] - spread[0]) / max(basin_width, 0.05)),
                 body_bottom=bottom, fp_width=_footprint_width(xyz, sel, direction, float(p["footprint_cell_m"]),
                                                               int(p["footprint_min_points"])))
    height = len(window) * step
    return bool(height >= float(p["body_min_height_m"]) and basin["cover"] >= float(p["cover"])
                and basin["span"] >= float(p["width_ratio"]))


def _w1(ctx: Context, p: dict, cls: np.ndarray, basins: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """W1: cabinet (wide populated body) -> band below the rim furniture; pedestal (narrow populated body) -> band
    sanitary; no body evidence -> band untouched. Rim band (wall off-plane / unknown) -> sanitary."""
    xyz, h = ctx.xyz, ctx.h
    labels = cls.copy()
    furniture, sanitary = ctx.cid("furniture"), ctx.cid("sanitary fixtures")
    unknown, door, wall, cm = ctx.cid("unknown"), ctx.cid("door"), ctx.cid("wall"), ctx.cid("construction material")
    off = ctx.dwall > float(p["offplane_m"])
    delta = float(p["w1_delta_m"])
    stats = []
    for basin in basins:
        cabinet_body = _body_test(ctx, p, cls, basin)
        narrow = basin["fp_width"] < float(p["pedestal_max_width_m"])
        cabinet = bool(cabinet_body and not narrow)
        pedestal = bool(not cabinet and basin["body_bottom"] is not None and basin["cover"] >= float(p["cover"]) and narrow)
        column = in_box_xy(xyz, basin["lo"], basin["hi"], float(p["w1_pad_m"]))
        rim = basin["rim"]
        low = (basin["body_bottom"] - 0.03) if cabinet else float(p["band_low_m"])
        band = column & (h > low) & (h < rim - delta)
        if cabinet:
            mask = band & (np.isin(cls, [sanitary, unknown, door]) | ((cls == wall) & off))
            labels[mask] = furniture
        elif pedestal:
            mask = band & (((cls == wall) & off) | (cls == unknown))
            labels[mask] = sanitary
        else:
            mask = np.zeros(ctx.N, dtype=bool)
        rim_band = basin["col"] & (h >= rim - delta) & (h <= rim + float(p["rim_above_m"])) \
            & (((cls == wall) & off) | (cls == unknown))
        labels[rim_band] = sanitary
        stats.append({"id": basin["id"], "rim_h": round(rim, 3), "rim_source": basin["rim_source"], "cabinet": cabinet,
                      "pedestal": pedestal, "footprint_width_m": round(basin["fp_width"], 2),
                      "cover": round(basin["cover"], 2), "span": round(basin["span"], 2),
                      "band_changed": int(mask.sum()), "rim_changed": int(rim_band.sum()),
                      "cm_in_band": int((band & (cls == cm)).sum())})
    return labels, stats


def run_washbasin(ctx: Context, p: dict) -> StepResult:
    basins, skipped = detect_basins(ctx, p)
    if not basins:
        return StepResult(stats={"basins": 0, "skipped_kitchen": skipped})
    labels = ctx.labels.copy()
    stats: dict = {"basins": len(basins), "skipped_kitchen": skipped}
    if p["w3"]:
        labels, stats["w3"] = _w3(ctx, p, labels, basins)
    if p["w1"]:
        labels, stats["w1"] = _w1(ctx, p, labels, basins)
    return StepResult(labels=labels, stats=stats)
