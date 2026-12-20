# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Fence steps: 6d fence corridor (construction material along fence lines -> fence), 6d2 carpet-strip protection."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from samcloud.engine.geometry.outdoor_cleanup.common import (
    NEIGHBOURS_26, StepContext, VoxelGrid, hull_area, lookup, same_class_components,
)


# --------------------------------------------------------------------------- fence lines
def _seg_dist(points, a, b):
    ab = b - a
    length2 = float(ab @ ab)
    if length2 < 1e-12:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ ab) / length2, 0, 1)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def _fit(points, a, b, tol, depth=0):
    """Douglas-Peucker style split; vertex list from a to b."""
    if len(points) < 2 or depth > 14:
        return [a, b]
    d = _seg_dist(points, a, b)
    k = int(np.argmax(d))
    if d[k] <= tol:
        return [a, b]
    c = points[k]
    d1, d2 = _seg_dist(points, a, c), _seg_dist(points, c, b)
    left = _fit(points[d1 <= d2], a, c, tol, depth + 1)
    right = _fit(points[d1 > d2], c, b, tol, depth + 1)
    return left[:-1] + right


def _polyline_of(points, tol):
    cen = points - points.mean(0)
    axis = np.linalg.eigh(cen.T @ cen)[1][:, -1]
    proj = cen @ axis
    return _fit(points, points[int(np.argmin(proj))], points[int(np.argmax(proj))], tol)


def _dist_to_polyline(points, vertices):
    d = np.full(len(points), np.inf)
    for a, b in zip(vertices[:-1], vertices[1:]):
        d = np.minimum(d, _seg_dist(points, a, b))
    return d


def fence_polylines(cell_xy, labelled, tol, min_len, cell, rounds, max_thick=None):
    """Polylines through the occupied fence cells of every component (up to ``rounds`` per component)."""
    order = np.argsort(labelled, kind="stable")
    lab_sorted = labelled[order]
    starts = np.flatnonzero(np.r_[True, lab_sorted[1:] != lab_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    lines = []
    for s, e in zip(starts, ends):
        rest = cell_xy[order[s:e]]
        if len(rest) < 3:
            continue
        for _ in range(rounds):
            if len(rest) < 3:
                break
            vs = _polyline_of(rest, tol)
            if max_thick is not None:
                length = float(np.linalg.norm(np.diff(np.array(vs), axis=0), axis=1).sum())
                served = int((_dist_to_polyline(rest, vs) <= tol + cell).sum())
                if length < 1e-6 or served * cell * cell / length > max_thick:
                    break
            lines.append(np.array(vs))
            rest = rest[_dist_to_polyline(rest, vs) > tol + cell]
            if len(rest) < 6:
                break
    return [vs for vs in lines if float(np.linalg.norm(np.diff(vs, axis=0), axis=1).sum()) >= min_len]


def find_bridges(lines, gap, angle_deg, lateral):
    """Join free polyline ends that face each other within ``gap``: list of (p, q)."""
    ends = []
    for i, vs in enumerate(lines):
        for end, nxt in ((0, 1), (len(vs) - 1, len(vs) - 2)):
            d = vs[end] - vs[nxt]
            n = np.linalg.norm(d)
            if n > 1e-6:
                ends.append((i, vs[end], d / n))
    cand = []
    cos_max = np.cos(np.deg2rad(angle_deg))
    for x in range(len(ends)):
        for y in range(x + 1, len(ends)):
            i, p, dp = ends[x]
            j, q, dq = ends[y]
            if i == j:
                continue
            v = q - p
            g = np.linalg.norm(v)
            if g < 1e-6 or g > gap or -(dp @ dq) < cos_max or v @ dp <= 0 or (-v) @ dq <= 0:
                continue
            if abs(dp[0] * v[1] - dp[1] * v[0]) > lateral or abs(dq[0] * v[1] - dq[1] * v[0]) > lateral:
                continue
            cand.append((g, x, y))
    used, out = set(), []
    for g, x, y in sorted(cand):
        if x in used or y in used:
            continue
        used.update((x, y))
        out.append((ends[x][1], ends[y][1]))
    return out


def support_filter(lines, cell_xy, cell, min_frac, reach=0.35, min_len=1.0):
    """Split polylines at segments not backed by occupied fence cells (chords across blobs)."""
    tree = cKDTree(cell_xy)
    out = []
    for vs in lines:
        cur, pieces = [vs[0]], []
        for a, b in zip(vs[:-1], vs[1:]):
            n = max(int(np.ceil(np.linalg.norm(b - a) / (cell * 0.5))), 2)
            samples = a + np.linspace(0, 1, n + 1)[:, None] * (b - a)
            if float((tree.query(samples)[0] <= reach).mean()) >= min_frac:
                cur.append(b)
            else:
                if len(cur) > 1:
                    pieces.append(cur)
                cur = [b]
        if len(cur) > 1:
            pieces.append(cur)
        for piece in pieces:
            arr = np.array(piece)
            if float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum()) >= min_len:
                out.append(arr)
    return out


def corridor_mask(segments, halfwidths, bounds_xy, res=0.1, max_cells=40_000_000):
    """Raster corridor around the segments: (inside(xy) -> bool, area m2)."""
    lo = np.asarray(bounds_xy[0], float) - 2.0
    hi = np.asarray(bounds_xy[1], float) + 2.0
    while True:
        shape = np.ceil((hi - lo) / res).astype(int) + 1
        if shape[0] * shape[1] <= max_cells:
            break
        res *= 1.5
    axis = np.zeros(tuple(shape), bool)
    wmap = np.zeros(tuple(shape), np.float32)
    for (p, q), w in zip(segments, halfwidths):
        n = max(int(np.ceil(np.linalg.norm(q - p) / (res * 0.5))), 1)
        pts = p + np.linspace(0, 1, n + 1)[:, None] * (q - p)
        ij = np.floor((pts - lo) / res).astype(int)
        ij = ij[(ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])]
        axis[ij[:, 0], ij[:, 1]] = True
        wmap[ij[:, 0], ij[:, 1]] = np.maximum(wmap[ij[:, 0], ij[:, 1]], w)
    dist, idx = ndimage.distance_transform_edt(~axis, return_indices=True)
    inside = (dist * res) <= wmap[idx[0], idx[1]]
    del dist, idx

    def inside_fn(xy):
        ij = np.floor((xy - lo) / res).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        out = np.zeros(len(xy), bool)
        out[ok] = inside[ij[ok, 0], ij[ok, 1]]
        return out

    return inside_fn, int(inside.sum() * res * res)


def occupancy_components(xy, cell):
    """Centres of the occupied cells and their 8-connected component labels."""
    lo = xy.min(0) - 2 * cell
    ij = np.floor((xy - lo) / cell).astype(np.int64)
    occ = np.zeros(tuple(ij.max(0) + 3), bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    cells = np.argwhere(occ)
    return lo + (cells + 0.5) * cell, lab[cells[:, 0], cells[:, 1]], n


# --------------------------------------------------------------------------- 6d fence corridor
def run_fence_corridor(ctx: StepContext, p: dict) -> np.ndarray:
    """Construction-material groups inside a corridor along the fence lines become fence as a whole when
    (a) their share against the outside CM in their one-voxel shell >= s_in, (b) their p95 hag <= local fence top
    + dz_top, (c) footprint thickness (hull area / length) <= t_max, (d) share of SAM second class in
    {fence, low vegetation, tree, ground} >= g_min. Flat CM carpet (hag < carpet_hag) never joins."""
    labels = ctx.labels
    if "fence" not in ctx.name_to_id or "construction material" not in ctx.name_to_id:
        return labels
    hag = np.nan_to_num(ctx.features["hag"], nan=-9.0)
    xy = ctx.xyz[:, :2]
    fid, cmid = ctx.name_to_id["fence"], ctx.name_to_id["construction material"]
    rep = ctx.report
    lo_f, hi_f = p["fence_hag"]
    cell = float(p["cell_m"])
    fm = (labels == fid) & (hag > lo_f) & (hag < hi_f)
    if fm.sum() == 0:
        return labels
    cx, lab, _n = occupancy_components(xy[fm].astype(np.float64), cell)
    min_len = float(p["min_len_m"])
    lines = fence_polylines(cx, lab, float(p["resid_m"]), min_len, cell, int(p["rounds"]), p.get("max_thick_m"))
    if p.get("support_frac") is not None:
        lines = support_filter(lines, cx, cell, float(p["support_frac"]), min_len=min_len)
    bridges = find_bridges(lines, float(p["gap_m"]), float(p["bridge_angle_deg"]), float(p["bridge_lateral_m"])) if float(p["gap_m"]) > 0 else []
    width = float(p["width_m"])
    segs = [(a, b) for vs in lines for a, b in zip(vs[:-1], vs[1:])] + list(bridges)
    rep.update(fence_polylines=len(lines), bridges=len(bridges))
    if not segs:
        return labels
    pts = xy[fm]
    inside_fn, area = corridor_mask(segs, [width] * len(segs), (pts.min(0), pts.max(0)), res=float(p["raster_m"]))
    lo_c, hi_c = p["cm_hag"]
    cm_idx = np.flatnonzero(labels == cmid)
    if p.get("carpet_hag") is not None:
        f = ctx.features
        carpet = (f["normal_z"][cm_idx] >= 0.85) & (f["planarity"][cm_idx] >= 0.2) & (hag[cm_idx] < float(p["carpet_hag"]))
        cm_idx = cm_idx[~carpet]
    if len(cm_idx) == 0:
        return labels
    hg = hag[cm_idx]
    inside = np.zeros(len(cm_idx), bool)
    sel = np.flatnonzero((hg > lo_c) & (hg < hi_c))
    inside[sel] = inside_fn(xy[cm_idx[sel]].astype(np.float64))
    # local groups: 26-connected CM INSIDE the corridor; share = own / (own + outside CM in their one-voxel shell)
    vox = float(p["voxel_m"])
    inner = np.flatnonzero(inside)
    outer = np.flatnonzero(~inside)
    if len(inner) == 0:
        return labels
    xyz_cm = ctx.xyz[cm_idx].astype(np.float64)
    comp_in, _cls, csize = same_class_components(xyz_cm[inner], np.ones(len(inner), np.uint8), vox)
    k_count = len(csize)
    grid = VoxelGrid(xyz_cm, vox)
    ocode, ocnt = np.unique(grid.code[outer], return_counts=True)
    pairs = []
    for offset in [(0, 0, 0)] + [tuple(o) for o in NEIGHBOURS_26]:
        pos = lookup(ocode, grid.code[inner] + grid.delta(offset))
        hit = pos >= 0
        pairs.append(np.column_stack([comp_in[hit], pos[hit]]))
    pair = np.unique(np.vstack(pairs), axis=0)
    leak = np.bincount(pair[:, 0], weights=ocnt[pair[:, 1]], minlength=k_count) if len(pair) else np.zeros(k_count)
    share = csize / (csize + leak)
    comp = np.full(len(cm_idx), -1, np.int64)
    comp[inner] = comp_in
    order = np.argsort(comp, kind="stable")
    first = int((comp < 0).sum())
    bounds = np.r_[first, first + np.cumsum(np.bincount(comp_in, minlength=k_count))]
    s_in, dz, t_max = float(p["s_in"]), float(p["dz_top"]), float(p["t_max"])
    g_min = p.get("g_min")
    fence_pts = np.flatnonzero((labels == fid) & (hag > lo_f))
    ftree = cKDTree(xy[fence_pts]) if len(fence_pts) else None
    gate = None
    if g_min is not None and ctx.scores is not None:
        gate = np.isin(ctx.scores["top2_class"][cm_idx], ctx.ids(["fence", "low vegetation", "tree", "ground"]))
    rejected = {"a": 0, "b": 0, "c": 0, "d": 0}
    accepted = []
    for c in range(k_count):
        pi = order[bounds[c]:bounds[c + 1]]
        if share[c] < s_in:
            rejected["a"] += 1
            continue
        top = float(np.percentile(hg[pi], 95))
        pxy = xy[cm_idx[pi]].astype(np.float64)
        local_top = np.nan
        if ftree is not None:
            sample = pxy[:: max(1, len(pxy) // 40)]
            nb = ftree.query_ball_point(sample, 2.0)
            u = np.unique(np.concatenate([np.asarray(x, np.int64) for x in nb])) if len(nb) else np.array([], np.int64)
            local_top = float(np.percentile(hag[fence_pts[u]], 95)) if len(u) else np.nan
        if not np.isfinite(local_top) or top > local_top + dz:
            rejected["b"] += 1
            continue
        area_c = hull_area(pxy)
        cen = pxy - pxy.mean(0)
        if len(pxy) > 2:
            axis = np.linalg.eigh(cen.T @ cen)[1][:, -1]
            length = float((cen @ axis).max() - (cen @ axis).min()) + 0.3
        else:
            length = 0.3
        if area_c / length > t_max:
            rejected["c"] += 1
            continue
        if gate is not None and float(gate[pi].mean()) < float(g_min):
            rejected["d"] += 1
            continue
        accepted.append(pi)
    moved = 0
    if accepted:
        mv = cm_idx[np.concatenate(accepted)]
        labels[mv] = fid
        moved = int(len(mv))
    rep.update(groups=int(k_count), accepted=len(accepted), rejected_share=rejected["a"], rejected_top=rejected["b"],
               rejected_thick=rejected["c"], rejected_gate=rejected["d"], points_moved=moved, corridor_area_m2=area)
    return labels


# --------------------------------------------------------------------------- 6d2 carpet strip
def _thin_extent(xy, cell, max_width):
    """Per point: extent (m) of the thin part of the carpet it lies in (parts narrower than max_width vanish under
    a morphological opening with a disc of that diameter); 0 for points in wide areas."""
    origin = xy.min(0) - 2 * max_width
    ij = np.floor((xy - origin) / cell).astype(np.int64)
    shape = tuple(ij.max(0) + int(np.ceil(2 * max_width / cell)) + 2)
    occ = np.zeros(shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)), iterations=1)
    r = int(np.ceil(max_width / 2 / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    opened = ndimage.binary_opening(occ, structure=(xx ** 2 + yy ** 2) <= r * r)
    thin = occ & ~opened
    lab, n = ndimage.label(thin, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(len(xy))
    extents = np.array([0.0] + [max(s[0].stop - s[0].start, s[1].stop - s[1].start) * cell for s in ndimage.find_objects(lab)])
    return extents[lab[ij[:, 0], ij[:, 1]]]


def _centreline_keep(xy, thin_ext, cell, min_len, half_width):
    """Among points of long thin bands keep those within half_width of the band skeleton."""
    from skimage.morphology import skeletonize

    sel = thin_ext >= min_len
    if not sel.any():
        return sel
    origin = xy[sel].min(0) - 1.0
    ij = np.floor((xy - origin) / cell).astype(np.int64)
    ok = sel & (ij >= 0).all(1)
    shape = tuple(ij[ok].max(0) + 3)
    occ = np.zeros(shape, bool)
    occ[ij[ok, 0], ij[ok, 1]] = True
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)))
    dist = ndimage.distance_transform_edt(~skeletonize(occ)) * cell
    keep = np.zeros(len(xy), bool)
    inside = ok & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    keep[inside] = dist[ij[inside, 0], ij[inside, 1]] <= half_width
    return keep & sel


def run_carpet_strip(ctx: StepContext, p: dict) -> np.ndarray:
    """On see-through mesh fences the ground strip under the mesh is the only fence evidence. Points that were
    fence after the flat-roof stage, are not fence now and pass the carpet test form bands; the centre line
    (centre_half_width_m) of every band narrower than max_width_m and at least min_len_m long is fence again.
    Wide carpets (patios, lawns, parking areas) stay removed."""
    lab = ctx.labels
    if "fence" not in ctx.name_to_id:
        return lab
    afr = ctx.snapshots.get("after_flat_roof")
    if afr is None:
        ctx.report["skipped"] = "no after-flat-roof snapshot"
        return lab
    fid = ctx.name_to_id["fence"]
    f = ctx.features
    carpet = (f["normal_z"] >= 0.85) & (f["planarity"] >= 0.2) & (f["hag"] < float(p["carpet_hag"]))
    idx = np.flatnonzero((afr == fid) & (lab != fid) & carpet)
    ctx.report["carpet_removed_points"] = int(len(idx))
    if len(idx) == 0:
        return lab
    xy = ctx.xyz[idx, :2].astype(np.float64)
    cell = float(p["cell_m"])
    ext = _thin_extent(xy, cell, float(p["max_width_m"]))
    half = float(p.get("centre_half_width_m") or 0)
    if half > 0:
        back = idx[_centreline_keep(xy, ext, cell, float(p["min_len_m"]), half)]
    else:
        back = idx[ext >= float(p["min_len_m"])]
    out = lab.copy()
    out[back] = fid
    ctx.report["points_restored"] = int(len(back))
    return out
