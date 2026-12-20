# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Manhole steps: 3a raised manhole components, 6b terrain manhole covers (compact disc or shape-aware cover)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from samcloud.engine.geometry.outdoor_cleanup.common import (
    StepContext, components, group_slices, hull_area_extent, rgb_to_lab, same_class_components,
)


def run_raised_manhole(ctx: StepContext, p: dict) -> np.ndarray:
    """Manhole components above the terrain (median hag > min_median_hag) are windows or building parts: the whole
    component takes window when more of its SAM second classes say window than building (or >= min_window_share)."""
    lab = ctx.labels
    if any(name not in ctx.name_to_id for name in ("manhole", "window", "building")):
        return lab
    mid, wid, bid = ctx.name_to_id["manhole"], ctx.name_to_id["window"], ctx.name_to_id["building"]
    idx, comp = components(ctx.xyz, lab == mid, float(p["voxel_m"]))
    if len(idx) == 0:
        return lab
    order, starts, ends = group_slices(comp)
    second = ctx.features["second_class"]
    hag = ctx.features["hag"]
    share = p.get("min_window_share")
    decided = 0
    for s, e in zip(starts, ends):
        ii = idx[order[s:e]]
        if np.nanmedian(hag[ii]) <= float(p["min_median_hag"]):
            continue
        t = second[ii]
        w, b = np.mean(t == wid), np.mean(t == bid)
        if share is not None:
            new = wid if w >= float(share) else bid
        else:
            new = wid if w > b else bid
        lab[ii] = new
        decided += 1
    ctx.report["components_decided"] = decided
    return lab


def _shape_fit(xy: np.ndarray):
    """(kind, polygon, fill, long side, short side): 'rect' = hull / minimum rotated rectangle, 'circle' = hull /
    minimum bounding circle, whichever fills better."""
    import shapely
    from shapely.geometry import MultiPoint

    hull = MultiPoint(xy).convex_hull
    if hull.geom_type != "Polygon" or hull.area <= 0:
        return None, None, 0.0, 0.0, 0.0
    rect = hull.minimum_rotated_rectangle
    c = np.asarray(rect.exterior.coords)[:4]
    sides = sorted([float(np.hypot(*(c[1] - c[0]))), float(np.hypot(*(c[2] - c[1])))])
    rect_fill = hull.area / max(rect.area, 1e-9)
    circle = shapely.minimum_bounding_circle(hull)
    circle_fill = hull.area / max(circle.area, 1e-9)
    if circle_fill >= rect_fill:
        return "circle", circle, circle_fill, sides[1], sides[0]
    return "rect", rect, rect_fill, sides[1], sides[0]


def _cover_shape(xy: np.ndarray, rgb: np.ndarray | None, p: dict, info: dict):
    """Fitted cover polygon (shrunk 5 cm) when the component is one plausible plate, else None."""
    kind, poly, fill, long_side, short_side = _shape_fit(xy)
    info.update(shape=kind, fill=round(fill, 2), long=round(long_side, 2), short=round(short_side, 2))
    need = p["rect_fill_min"] if kind == "rect" else p["circle_fill_min"]
    ok = (kind is not None and fill >= float(need) and long_side <= float(p["cover_max_long"])
          and short_side <= float(p["cover_max_short"]))
    if ok and rgb is not None and float(p.get("homog_dL") or 0) > 0:
        # a pad or frame with a darker (or lighter) cover in its densest spot is not one plate -> disc rule
        cell = np.floor(xy / 0.3).astype(np.int64)
        u, cnt = np.unique(cell, axis=0, return_counts=True)
        c0 = (u[cnt.argmax()] + 0.5) * 0.3
        d = np.hypot(xy[:, 0] - c0[0], xy[:, 1] - c0[1])
        light = rgb_to_lab(rgb)[:, 0].astype(np.float64)
        inner, outer = d <= 0.4, d >= 0.7
        if inner.sum() >= 20 and outer.sum() >= 20:
            delta = float(abs(np.median(light[inner]) - np.median(light[outer])))
            info["dL"] = round(delta, 1)
            ok = delta < float(p["homog_dL"])
    return poly.buffer(-0.05) if ok else None


def terrain_majority(xyz, labels, targets, ids, cell=0.3, radii=(1, 2, 3, 5)):
    """Majority of the ``ids`` classes around the target points on a 0.3 m xy grid, growing the window until a
    vote exists; no vote at all -> ids[0]."""
    ids = np.asarray(ids)
    ter = np.isin(labels, ids)
    xy = xyz[:, :2].astype(np.float64)
    origin = xy[targets].min(0) - 6.0
    far = xy[targets].max(0) + 6.0
    shape = tuple(np.ceil((far - origin) / cell).astype(int) + 1)
    ti = np.flatnonzero(ter & (xy[:, 0] >= origin[0]) & (xy[:, 1] >= origin[1]) & (xy[:, 0] <= far[0]) & (xy[:, 1] <= far[1]))
    gi = np.floor((xy[ti] - origin) / cell).astype(np.int64)
    counts = np.zeros(shape + (len(ids),), np.float32)
    for c, cid in enumerate(ids):
        sel = labels[ti] == cid
        np.add.at(counts[..., c], (gi[sel, 0], gi[sel, 1]), 1)
    out = np.zeros(len(targets), labels.dtype)
    tg = np.floor((xy[targets] - origin) / cell).astype(np.int64)
    todo = np.ones(len(targets), bool)
    for r in radii:
        size = 2 * r + 1
        summed = np.stack([ndimage.uniform_filter(counts[..., c], size=size, mode="constant") * size * size
                           for c in range(len(ids))], -1)
        s = summed[tg[:, 0], tg[:, 1]]
        ok = todo & (s.sum(1) > 0.5)
        out[ok] = ids[s[ok].argmax(1)]
        todo &= ~ok
        if not todo.any():
            break
    out[todo] = ids[0]
    return out


def run_terrain_manhole(ctx: StepContext, p: dict, recipients) -> np.ndarray:
    """Low manhole components (hag < hag_max): compact covers stay; too big ones keep their densest disc or, when
    shape-aware, their whole extent if they are one rectangular/round plate of cover size; fragments and the rest
    take the terrain-class majority of the recipients."""
    lab = ctx.labels
    if "manhole" not in ctx.name_to_id:
        return lab
    rec = ctx.ids(recipients)
    if len(rec) == 0:
        return lab
    mid = ctx.name_to_id["manhole"]
    hag = ctx.features["hag"]
    nz = ctx.features["normal_z"]
    sel = np.flatnonzero((lab == mid) & np.isfinite(hag) & (hag < float(p["hag_max"])))
    rep = ctx.report
    rep["manhole_points_considered"] = int(len(sel))
    if len(sel) == 0:
        return lab
    comp, _cc, _size = same_class_components(ctx.xyz[sel], np.zeros(len(sel), np.uint8), float(p["voxel_m"]))
    order, starts, ends = group_slices(comp)
    remove, fills = [], []
    kept = disc = frag = 0
    min_points = int(p["min_points"])
    for s, e in zip(starts, ends):
        idx = sel[order[s:e]]
        n = len(idx)
        if n < min_points:
            remove.append(idx)
            frag += 1
            continue
        xy = ctx.xyz[idx, :2].astype(np.float64)
        area, ext = hull_area_extent(xy)
        horiz = float(np.mean(np.nan_to_num(nz[idx], nan=0.0) >= float(p["nz_min"])))
        too_big = area > float(p["area_max"]) or ext > float(p["max_extent"])
        info: dict = {}
        if float(p["area_min"]) <= area <= float(p["area_max"]) and ext <= float(p["max_extent"]) and horiz >= float(p["min_horizontal"]):
            kept += 1
            continue
        if (p["shape_aware"] and too_big and area <= float(p["cover_max_area"]) and horiz >= float(p["shape_min_horizontal"])):
            shape = _cover_shape(xy, None if ctx.rgb is None else ctx.rgb[idx], p, info)
            if shape is not None:
                kept += 1
                if p["fill_shape"]:
                    fills.append(shape)
                continue
        if too_big:
            cell = np.floor(xy / 0.3).astype(np.int64)
            u, cnt = np.unique(cell, axis=0, return_counts=True)
            c0 = (u[cnt.argmax()] + 0.5) * 0.3
            near = np.hypot(xy[:, 0] - c0[0], xy[:, 1] - c0[1]) <= float(p["disc_radius"])
            if near.sum() >= min_points:
                remove.append(idx[~near])
                disc += 1
                continue
        remove.append(idx)
        frag += 1
    rep.update(kept=kept, compact_disc=disc, removed_components_or_fragments=frag, shape_kept=len(fills))
    if fills:  # low terrain points inside a kept plate become manhole (the plate is complete)
        import shapely
        from shapely.ops import unary_union

        geom = unary_union(fills)
        ter = np.isin(lab, rec) & np.isfinite(hag) & (hag < float(p["hag_max"]))
        b = geom.bounds
        cand = np.flatnonzero(ter & (ctx.xyz[:, 0] >= b[0]) & (ctx.xyz[:, 0] <= b[2]) & (ctx.xyz[:, 1] >= b[1]) & (ctx.xyz[:, 1] <= b[3]))
        inside = cand[shapely.contains_xy(geom, ctx.xyz[cand, 0], ctx.xyz[cand, 1])] if len(cand) else cand
        lab[inside] = mid
        rep["shape_fill_points"] = int(len(inside))
    if not remove:
        return lab
    rm = np.concatenate(remove)
    if len(rm) == 0:
        return lab
    voting = lab.copy()
    voting[rm] = 0  # the removed points do not vote for themselves
    lab[rm] = terrain_majority(ctx.xyz, voting, rm, rec)
    rep["removed_points"] = int(len(rm))
    return lab
