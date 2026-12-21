# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Terrain steps: 3b relative pavement height for the curb rule, 9 raised-sidewalk terrace fill."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from samcloud.engine.geometry.outdoor_cleanup.common import StepContext, group_median, same_class_components

# Ground-like classes of the label-based reference DTM used by the terrace step (refine's own DTM contains the
# terraces as terrain, so their height above it is ~0).
REFERENCE_GROUND = ("ground", "road", "sidewalk", "curb", "manhole", "water", "low vegetation")


def compute_pave_rel(xyz: np.ndarray, labels: np.ndarray, pavement_ids, cell: float, window_m: float) -> np.ndarray:
    """z minus the lowest pavement cell median within +-window_m (NaN where no pavement is in the window)."""
    xy = xyz[:, :2].astype(np.float64)
    origin = xy.min(0) - 2 * cell
    ij = np.floor((xy - origin) / cell).astype(np.int64)
    shape = tuple(ij.max(0) + 3)
    pave = np.isin(labels, pavement_ids)
    grid = np.full(shape, np.inf)
    if pave.any():
        k, med, _ = group_median(ij[pave, 0] * shape[1] + ij[pave, 1], xyz[pave, 2].astype(np.float64))
        grid.flat[k] = med
    size = int(round(2 * window_m / cell)) + 1
    ref = ndimage.minimum_filter(grid, size=size, mode="constant", cval=np.inf)
    rel = xyz[:, 2] - ref[ij[:, 0], ij[:, 1]]
    rel[~np.isfinite(rel)] = np.nan
    return rel.astype(np.float32)


def run_curb_pave_rel(ctx: StepContext, p: dict) -> np.ndarray:
    """Stores ``features['pave_rel']``; the curb rule (``rules.curb.max_pave_rel``) reads it. Labels unchanged."""
    pavement = ctx.ids(["road", "sidewalk"])
    rel = compute_pave_rel(ctx.xyz, ctx.labels, pavement, float(p["cell_m"]), float(p["window_m"]))
    ctx.features["pave_rel"] = rel
    if "curb" in ctx.name_to_id:
        curb = ctx.labels == ctx.name_to_id["curb"]
        ctx.report.update(curb_points=int(curb.sum()),
                          curb_rel_above_max=int((curb & np.isfinite(rel) & (rel > float(p["max_rel_m"]))).sum()),
                          curb_without_pavement=int((curb & ~np.isfinite(rel)).sum()))
    return ctx.labels


def reference_hag(xyz: np.ndarray, labels: np.ndarray, ground_ids, cell: float = 1.0) -> np.ndarray:
    """Height above a low-percentile DTM of the ground-like classes (5th percentile, 1 m cells, 6 m opening)."""
    from samcloud.engine.geometry.terrain import build_dtm, height_above_ground

    ground = np.isin(labels, ground_ids)
    if ground.sum() < 50:
        return (xyz[:, 2] - np.percentile(xyz[:, 2], 2)).astype(np.float32)
    dtm, origin, size = build_dtm(xyz, ground, cell, 5.0, 3, 6.0)
    out = np.empty(len(xyz), dtype=np.float32)
    for start in range(0, len(xyz), 10_000_000):
        block = xyz[start:start + 10_000_000]
        out[start:start + len(block)] = height_above_ground(block, dtm, origin, size)
    return out


def run_terrace_fill(ctx: StepContext, p: dict) -> np.ndarray:
    """Raised sidewalk components next to buildings are terraces (step to the ring terrain >= step_min, not a ramp).

    mode ``sidewalk_fill``: horizontal points of ``fill_from`` classes inside the terrace footprint within fill_dz of
    the slab height become sidewalk. mode ``building``: the terrace sidewalk points become building.
    """
    need = ("sidewalk", "building")
    if any(name not in ctx.name_to_id for name in need):
        return ctx.labels
    sid = ctx.name_to_id["sidewalk"]
    lab, xyz = ctx.labels, ctx.xyz
    hag = reference_hag(xyz, lab, ctx.ids(REFERENCE_GROUND))
    nz = ctx.features["normal_z"]
    cell = 0.5
    xy = xyz[:, :2].astype(np.float64)
    origin = xy.min(0) - 2 * cell
    ij = np.floor((xy - origin) / cell).astype(np.int64)
    shape = tuple(ij.max(0) + 3)
    fk = ij[:, 0] * shape[1] + ij[:, 1]

    def grid(mask, values):
        g = np.full(shape, np.nan)
        if mask.any():
            k, m, _ = group_median(fk[mask], values[mask].astype(np.float64))
            g.flat[k] = m
        return g

    sw_hi = (lab == sid) & np.isfinite(hag) & (hag > float(p["raised_hag"]))
    ter = np.isin(lab, ctx.ids(["ground", "road", "sidewalk", "curb", "low vegetation"])) & ~sw_hi & np.isfinite(hag)
    th = grid(ter, hag)
    bm = np.isin(lab, ctx.ids(["building", "outdoor wall", "stairs"])) & (hag > 0.3)
    bflag = np.zeros(shape, bool)
    bflag.flat[np.unique(fk[bm])] = True
    bnear = ndimage.binary_dilation(bflag, iterations=2)
    ramp_reach = np.zeros(shape, bool)
    if p["exclude_ramp"]:
        pave = np.isin(lab, ctx.ids(["road", "sidewalk"]))
        pz, ph = grid(pave, xyz[:, 2]), grid(pave, hag)
        valid = np.isfinite(pz)
        index = np.arange(shape[0] * shape[1]).reshape(shape)
        first, second = [], []
        for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
            sa = (slice(0, shape[0] - di), slice(max(0, -dj), shape[1] - max(0, dj)))
            sb = (slice(di, shape[0]), slice(max(0, dj), shape[1] - max(0, -dj)))
            ok = valid[sa] & valid[sb] & (np.abs(pz[sa] - pz[sb]) <= 0.15 * cell * np.hypot(di, dj))
            first.append(index[sa][ok])
            second.append(index[sb][ok])
        a, b = np.concatenate(first), np.concatenate(second)
        n = shape[0] * shape[1]
        _, glab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
        glab = glab.reshape(shape)
        ramp_reach = np.isin(glab, np.unique(glab[valid & (ph < 0.2)])) & valid
    sub = np.flatnonzero(sw_hi)
    rep = ctx.report
    rep["raised_sidewalk_points"] = int(len(sub))
    if len(sub) == 0:
        return lab
    comp, _cc, _sz = same_class_components(xyz[sub], np.zeros(len(sub), np.uint8), 0.5)
    order = np.argsort(comp, kind="stable")
    cs = comp[order]
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    ends = np.r_[starts[1:], len(cs)]
    fill_ids = ctx.ids(p["fill_from"])
    # points sorted by cell once, so a terrace footprint finds its candidates without a pass over all points
    by_cell = np.argsort(fk, kind="stable")
    sorted_cells = fk[by_cell]
    terraces, moved, fill_moved = [], 0, 0
    for s, e in zip(starts, ends):
        pts = sub[order[s:e]]
        if len(pts) < int(p["min_points"]):
            continue
        cells = np.unique(fk[pts])
        ci = np.stack([cells // shape[1], cells % shape[1]], 1)
        foot = np.zeros(shape, bool)
        foot[ci[:, 0], ci[:, 1]] = True
        r0, r1 = max(ci[:, 0].min() - 4, 0), ci[:, 0].max() + 5
        c0, c1 = max(ci[:, 1].min() - 4, 0), ci[:, 1].max() + 5
        fw = foot[r0:r1, c0:c1]
        ring = ndimage.binary_dilation(fw, iterations=2) & ~fw
        rv = th[r0:r1, c0:c1][ring]
        rv = rv[np.isfinite(rv)]
        if len(rv) < 3:
            continue
        step = float(np.median(hag[pts]) - np.percentile(rv, 10))
        if np.percentile(rv, 50) > float(p["dtm_hole_hag"]) or step < float(p["step_min"]):
            continue
        if float(bnear[ij[pts, 0], ij[pts, 1]].mean()) < float(p["bld_share_min"]):
            continue
        if p["exclude_ramp"] and float(ramp_reach[ci[:, 0], ci[:, 1]].mean()) >= 0.5:
            continue
        terraces.append({"points": int(len(pts)), "step": round(step, 3),
                         "centre": [round(float(v), 2) for v in xyz[pts].mean(0)]})
        if p["mode"] == "building":
            lab[pts] = ctx.name_to_id["building"]
            moved += len(pts)
            continue
        kz, mz, _ = group_median(fk[pts], xyz[pts, 2].astype(np.float64))
        lo = np.searchsorted(sorted_cells, cells, side="left")
        hi = np.searchsorted(sorted_cells, cells, side="right")
        in_foot = np.concatenate([by_cell[a:b] for a, b in zip(lo, hi)]) if len(cells) else np.zeros(0, np.int64)
        cand = in_foot[np.isin(lab[in_foot], fill_ids) & (nz[in_foot] >= 0.85)]
        slab = mz[np.searchsorted(kz, fk[cand])]
        sel = cand[np.abs(xyz[cand, 2] - slab) <= float(p["fill_dz"])]
        lab[sel] = sid
        fill_moved += len(sel)
    rep["terraces"] = terraces[:50]
    rep["terrace_count"] = len(terraces)
    rep["sidewalk_to_building"] = int(moved)
    rep["filled_to_sidewalk"] = int(fill_moved)
    return lab
