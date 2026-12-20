# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Surface rule of the class refinement (outdoor): small islands inside another surface are not real surfaces.

Kept apart from ``rules.py``; helpers of ``rules.py`` are imported inside the function (``rules.py`` imports this module
while it is being defined).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from samcloud.engine.class_refine.context import RefineContext

_SHIFTS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
_EIGHT = np.ones((3, 3), bool)


def _shifted(raster: np.ndarray, di: int, dj: int, fill) -> np.ndarray:
    """``out[i, j] = raster[i + di, j + dj]`` (``fill`` outside)."""
    out = np.full_like(raster, fill)
    h, w = raster.shape[:2]
    out[max(0, -di):h - max(0, di), max(0, -dj):w - max(0, dj)] = raster[max(0, di):h - max(0, -di), max(0, dj):w - max(0, -dj)]
    return out


def rule_surface_islands(ctx: RefineContext, p: dict, report: dict) -> None:
    """R9c: ground / low vegetation / road / sidewalk speckles inside a larger surface take the surrounding class.

    The terrain-level points (|height above terrain| <= ``max_hag``) vote per ``cell_m`` cell (labels plus
    ``evidence_weight`` x SAM multi-view class); every connected region (8 neighbours) of one class smaller than
    ``max_island_m2`` is an island candidate. It joins the class around it when (1) at least ``min_enclosure`` of its
    border neighbours belong to that one class, (2) no geometry change supports it: its mean height differs from the
    surroundings by at most ``max_step_m`` (a curb, a bed edge or a step is a real boundary) and (3) the images do not
    support it: less than ``keep_evidence_share`` of its points carry multi-view SAM evidence for its own class and its
    mean colour is within ``colour_tol`` (RGB units) of the surroundings (a gravel patch in a lawn keeps its class).
    Curb cells never join; only relabelling, so no point layer is created. ``passes`` repeats the rule (a joined island
    can make its neighbour an island)."""
    from samcloud.engine.class_refine.rules import SkipRule, _bulk, terrain_height

    hag = terrain_height(ctx)
    if not np.isfinite(hag).any():
        raise SkipRule("no terrain model")
    names = p.get("classes", ["ground", "road", "sidewalk", "low vegetation"])
    ids = ctx.ids(names)
    if len(ids) < 2:
        raise SkipRule("surface classes missing")
    k = len(ids)
    lut = np.full(256, -1, dtype=np.int64)
    lut[ids] = np.arange(k)
    level = np.isfinite(hag) & (np.abs(hag) <= float(p.get("max_hag", 0.3)))
    for held in ("raised_vegetation", "vegetation_held"):  # hedge tops and the hedge skirt R3 kept are no surface
        if held in ctx.cache:
            level &= ~ctx.cache[held]
    inside = _bulk(ctx)
    base = ctx.mask(names) & level & inside
    if int(base.sum()) < 100:
        raise SkipRule("too few terrain-level points")
    xy = ctx.xyz[:, :2]
    lo, hi = xy[inside].min(axis=0), xy[inside].max(axis=0)
    cell = max(float(p.get("cell_m", 0.1)), float(np.sqrt(np.prod(hi - lo) / float(p.get("max_cells", 20_000_000)))))
    origin = lo - cell
    shape = tuple(int(v) for v in np.floor((hi - origin) / cell) + 2)
    size = shape[0] * shape[1]
    ij = np.floor((np.clip(xy, lo, hi) - origin) / cell).astype(np.int64)
    flat_all = ij[:, 0] * shape[1] + ij[:, 1]
    evidence = ctx.evidence_class(ids) if ctx.scores is not None else None
    min_cells = int(np.ceil(float(p.get("max_island_m2", 1.5)) / (cell * cell)))
    min_enclosure, max_step = float(p.get("min_enclosure", 0.6)), float(p.get("max_step_m", 0.04))
    keep_share, colour_tol = float(p.get("keep_evidence_share", 0.5)), float(p.get("colour_tol", 45.0))
    curb_ids = ctx.ids(p.get("barrier_classes", ["curb"]))
    report["islands_joined"] = 0
    report["cells"] = 0
    for _pass in range(int(p.get("passes", 2))):
        idx = np.flatnonzero(ctx.mask(names) & level & inside)
        flat, own = flat_all[idx], lut[ctx.labels[idx]]
        votes = np.bincount(flat * k + own, minlength=size * k).reshape(size, k).astype(np.float64)
        sure = np.zeros((size, k))
        if evidence is not None:
            ev = lut[evidence[idx]]
            has = ev >= 0
            sure = np.bincount(flat[has] * k + ev[has], minlength=size * k).reshape(size, k).astype(np.float64)
            votes += float(p.get("evidence_weight", 0.5)) * sure
        count = np.bincount(flat, minlength=size).astype(np.float64)
        occ = (count > 0).reshape(shape)
        label = np.where(occ, np.argmax(votes, axis=1).reshape(shape), -1)
        div = np.maximum(count, 1.0)
        z = (np.bincount(flat, weights=ctx.xyz[idx, 2], minlength=size) / div).reshape(shape)
        if ctx.rgb is not None:
            colour = np.stack([np.bincount(flat, weights=ctx.rgb[idx, c].astype(np.float64), minlength=size) / div
                               for c in range(3)], axis=-1).reshape(shape + (3,))
        else:
            colour = np.zeros(shape + (3,))
        barrier = np.zeros(size, dtype=bool)
        if len(curb_ids):
            curb = np.flatnonzero(np.isin(ctx.labels, curb_ids) & ~ctx.frozen & inside)
            barrier[flat_all[curb]] = True
        barrier = barrier.reshape(shape)
        target = np.full(shape, -1, dtype=np.int64)
        source = np.full(shape, -1, dtype=np.int64)
        report["cells"] = max(report["cells"], int(occ.sum()))
        for c in range(k):
            regions, nreg = ndimage.label(label == c, structure=_EIGHT)
            if nreg == 0:
                continue
            sizes = np.bincount(regions.ravel(), minlength=nreg + 1)
            small = np.zeros(nreg + 1, dtype=bool)
            small[1:] = sizes[1:] < min_cells
            if not small[1:].any():
                continue
            # border statistics: for every region cell and each of its 8 neighbours of another class, the pair (region, class)
            rid = np.where(small[regions], regions, 0)
            pair_region, pair_class, pair_z, pair_rgb = [], [], [], []
            for di, dj in _SHIFTS:
                nb_label = _shifted(label, di, dj, -1)
                hit = (rid > 0) & (nb_label >= 0) & (nb_label != c)
                if not hit.any():
                    continue
                pair_region.append(rid[hit])
                pair_class.append(nb_label[hit])
                pair_z.append(_shifted(z, di, dj, 0.0)[hit])
                pair_rgb.append(_shifted(colour, di, dj, 0.0)[hit])
            if not pair_region:
                continue
            pr, pc = np.concatenate(pair_region), np.concatenate(pair_class)
            pz, prgb = np.concatenate(pair_z), np.concatenate(pair_rgb)
            table = np.bincount(pr * k + pc, minlength=(nreg + 1) * k).reshape(nreg + 1, k)
            dominant = np.argmax(table, axis=1)
            total = table.sum(axis=1)
            enclosure = table[np.arange(nreg + 1), dominant] / np.maximum(total, 1)
            into = dominant[pr] == pc  # border pairs that lie in the dominant surrounding class
            n_ring = np.maximum(np.bincount(pr[into], minlength=nreg + 1), 1)
            ring_z = np.bincount(pr[into], weights=pz[into], minlength=nreg + 1) / n_ring
            ring_rgb = np.stack([np.bincount(pr[into], weights=prgb[into, q], minlength=nreg + 1) / n_ring
                                 for q in range(3)], axis=1)
            member = regions > 0
            cells_n = np.maximum(np.bincount(regions[member], minlength=nreg + 1), 1)
            reg_z = np.bincount(regions[member], weights=z[member], minlength=nreg + 1) / cells_n
            reg_rgb = np.stack([np.bincount(regions[member], weights=colour[member][:, q], minlength=nreg + 1) / cells_n
                                for q in range(3)], axis=1)
            own_sure = np.bincount(regions[member], weights=sure[:, c].reshape(shape)[member], minlength=nreg + 1)
            own_points = np.bincount(regions[member], weights=count.reshape(shape)[member], minlength=nreg + 1)
            region_barrier = np.bincount(regions[member], weights=barrier[member].astype(np.float64), minlength=nreg + 1) > 0
            join = small & (total > 0) & (enclosure >= min_enclosure) & ~region_barrier
            join &= np.abs(reg_z - ring_z) <= max_step
            join &= own_sure < keep_share * np.maximum(own_points, 1)
            if ctx.rgb is not None:
                join &= np.linalg.norm(reg_rgb - ring_rgb, axis=1) <= colour_tol
            join[0] = False
            if not join.any():
                continue
            cells = join[regions]
            target[cells] = dominant[regions[cells]]
            source[cells] = c
        joined_cells = target >= 0
        if not joined_cells.any():
            break
        # the rim: points of the island's class in the cells next to the island (its border cells voted for the surroundings)
        _, (ii, jj) = ndimage.distance_transform_edt(~joined_cells, return_indices=True)
        rim = ndimage.binary_dilation(joined_cells, structure=_EIGHT)
        target_all, source_all = np.where(rim, target[ii, jj], -1), np.where(rim, source[ii, jj], -1)
        pt_target = target_all.ravel()[flat]
        move = (pt_target >= 0) & (source_all.ravel()[flat] == own)
        joined = ctx.assign("surface_islands", idx[move], ids[pt_target[move]], report)
        report["islands_joined"] += int(joined_cells.sum())
        if joined == 0:
            break


def rule_surface_mixed(ctx: RefineContext, p: dict, report: dict) -> None:
    """R9d: a speckled surface (grass, gravel and path points mixed at a few centimetres) is one area.

    The terrain-level surface points vote per ``cell_m`` cell (labels plus ``evidence_weight`` x SAM multi-view class).
    A cell whose 3 x 3 neighbourhood is dominated (>= ``min_dominance`` of the votes) by one class lies inside an area of
    that class: its points of the other surface classes join it unless a geometry change supports them (the cell means in
    the neighbourhood span more than ``max_step_m`` in height, a curb cell is near). Cells at class boundaries (no class
    dominates) are not touched, so the real edges stay where the votes put them; relabel only."""
    from samcloud.engine.class_refine.rules import SkipRule, _bulk, terrain_height

    hag = terrain_height(ctx)
    if not np.isfinite(hag).any():
        raise SkipRule("no terrain model")
    names = p.get("classes", ["ground", "road", "sidewalk", "low vegetation"])
    ids = ctx.ids(names)
    if len(ids) < 2:
        raise SkipRule("surface classes missing")
    k = len(ids)
    lut = np.full(256, -1, dtype=np.int64)
    lut[ids] = np.arange(k)
    level = np.isfinite(hag) & (np.abs(hag) <= float(p.get("max_hag", 0.3)))
    for held in ("raised_vegetation", "vegetation_held"):  # hedge tops and the hedge skirt R3 kept are no surface
        if held in ctx.cache:
            level &= ~ctx.cache[held]
    inside = _bulk(ctx)
    idx = np.flatnonzero(ctx.mask(names) & level & inside)
    if len(idx) < 100:
        raise SkipRule("too few terrain-level points")
    xy = ctx.xyz[:, :2]
    lo, hi = xy[inside].min(axis=0), xy[inside].max(axis=0)
    cell = max(float(p.get("cell_m", 0.25)), float(np.sqrt(np.prod(hi - lo) / float(p.get("max_cells", 20_000_000)))))
    origin = lo - cell
    shape = tuple(int(v) for v in np.floor((hi - origin) / cell) + 2)
    size = shape[0] * shape[1]
    ij = np.floor((np.clip(xy[idx], lo, hi) - origin) / cell).astype(np.int64)
    flat, own = ij[:, 0] * shape[1] + ij[:, 1], lut[ctx.labels[idx]]
    votes = np.bincount(flat * k + own, minlength=size * k).reshape(size, k).astype(np.float64)
    if ctx.scores is not None:
        ev = lut[ctx.evidence_class(ids)[idx]]
        has = ev >= 0
        votes += float(p.get("evidence_weight", 0.5)) * np.bincount(flat[has] * k + ev[has], minlength=size * k).reshape(size, k)
    votes = votes.reshape(shape + (k,))
    count = np.bincount(flat, minlength=size).astype(np.float64).reshape(shape)
    z = (np.bincount(flat, weights=ctx.xyz[idx, 2], minlength=size).reshape(shape) / np.maximum(count, 1.0))
    window = 2 * int(p.get("window_cells", 1)) + 1
    near = np.stack([ndimage.uniform_filter(votes[..., c], size=window, mode="constant") for c in range(k)], axis=-1)
    dominant = np.argmax(near, axis=-1)
    share = np.take_along_axis(near, dominant[..., None], axis=-1)[..., 0] / np.maximum(near.sum(axis=-1), 1e-9)
    occ = count > 0
    zmax = ndimage.maximum_filter(np.where(occ, z, -np.inf), size=window)
    zmin = ndimage.minimum_filter(np.where(occ, z, np.inf), size=window)
    flat_area = (zmax - zmin) <= float(p.get("max_step_m", 0.08))
    curb_ids = ctx.ids(p.get("barrier_classes", ["curb"]))
    near_curb = np.zeros(shape, dtype=bool)
    if len(curb_ids):
        curb = np.flatnonzero(np.isin(ctx.labels, curb_ids) & ~ctx.frozen & inside)
        cij = np.floor((np.clip(xy[curb], lo, hi) - origin) / cell).astype(np.int64)
        near_curb[cij[:, 0], cij[:, 1]] = True
        near_curb = ndimage.binary_dilation(near_curb, structure=np.ones((3, 3), bool), iterations=int(p.get("window_cells", 1)))
    ok = occ & (count >= int(p.get("min_points", 8))) & (share >= float(p.get("min_dominance", 0.7))) & flat_area & ~near_curb
    target = np.where(ok, dominant, -1).ravel()[flat]
    move = (target >= 0) & (target != own)
    report["mixed_cells"] = int(ok.sum())
    ctx.assign("surface_mixed", idx[move], ids[target[move]], report)


def rule_surface_fine(ctx: RefineContext, p: dict, report: dict) -> None:
    """R9e: surface classes decided per point on a neighbour graph, with point colour as evidence (edges follow real edges).

    The terrain-level surface points are thinned to one representative per ``cell_m`` cell (3 cm, coarser on very large sites;
    the representatives are only a work set, every point takes the class of its nearest one). A representative carries the votes
    of its cell (labels plus ``evidence_weight`` x SAM multi-view class), mean height and mean colour. Colour and height are
    averaged over the neighbours (``blur_passes`` times, normalised by the cell counts), so a speckle of a few centimetres averages
    out while an edge between two areas stays. Per class a colour model (mean and spread of the averaged colour of its pure
    representatives) gives a colour cost (``colour_weight``): grass is green, gravel grey, soil brown. A Potts MRF over the kNN
    graph (``neighbours`` within ``radius_m``, iterated conditional modes on random halves) decides the classes; its pairwise weight
    (``smoothness``) falls across colour (``colour_sigma``) and height (``height_sigma_m``) edges and is zero at curbs. The graph is
    isotropic, so the class edge follows colour and height edges and is not tied to raster cells. Relabel only."""
    from scipy.spatial import cKDTree

    from samcloud.engine.class_refine.rules import SkipRule, _bulk, terrain_height

    hag = terrain_height(ctx)
    if not np.isfinite(hag).any():
        raise SkipRule("no terrain model")
    names = p.get("classes", ["ground", "road", "sidewalk", "low vegetation"])
    ids = ctx.ids(names)
    if len(ids) < 2:
        raise SkipRule("surface classes missing")
    k = len(ids)
    lut = np.full(256, -1, dtype=np.int64)
    lut[ids] = np.arange(k)
    level = np.isfinite(hag) & (np.abs(hag) <= float(p.get("max_hag", 0.3)))
    for held in ("raised_vegetation", "vegetation_held"):  # hedge tops and the hedge skirt R3 kept are no surface
        if held in ctx.cache:
            level &= ~ctx.cache[held]
    inside = _bulk(ctx)
    idx = np.flatnonzero(ctx.mask(names) & level & inside)
    if len(idx) < 100:
        raise SkipRule("too few terrain-level points")
    xyz = ctx.xyz
    lo, hi = xyz[idx, :2].min(axis=0), xyz[idx, :2].max(axis=0)
    cell = max(float(p.get("cell_m", 0.03)), float(np.sqrt(np.prod(hi - lo) / float(p.get("max_representatives", 1_500_000)))))
    ij = np.floor((xyz[idx, :2] - lo) / cell).astype(np.int64)
    key = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    cells, cell_of = np.unique(key, return_inverse=True)
    cell_of = cell_of.ravel()
    n = len(cells)
    own = lut[ctx.labels[idx]]
    votes = np.bincount(cell_of * k + own, minlength=n * k).astype(np.float32)
    if ctx.scores is not None:
        ev = lut[ctx.evidence_class(ids)[idx]]
        has = ev >= 0
        votes += float(p.get("evidence_weight", 0.5)) * np.bincount(cell_of[has] * k + ev[has], minlength=n * k).astype(np.float32)
    votes = votes.reshape(n, k)
    count = np.bincount(cell_of, minlength=n).astype(np.float32)
    pos = np.stack([np.bincount(cell_of, weights=xyz[idx, q], minlength=n) / count for q in range(3)], axis=1)
    has_rgb = ctx.rgb is not None
    colour = np.stack([np.bincount(cell_of, weights=ctx.rgb[idx, q].astype(np.float64), minlength=n) / count for q in range(3)],
                      axis=1).astype(np.float32) if has_rgb else np.zeros((n, 3), np.float32)
    kk, radius = int(p.get("neighbours", 16)), float(p.get("radius_m", 0.3))
    distance, nb = cKDTree(pos).query(pos, k=kk + 1, distance_upper_bound=radius, workers=-1)
    distance, nb = distance[:, 1:], nb[:, 1:]
    valid = np.isfinite(distance)
    nb = np.where(valid, nb, np.arange(n)[:, None])
    del distance
    # averaged colour / height: one step weights the neighbours (and the cell itself) by their point counts
    wcount = np.where(valid, count[nb], 0.0)
    z, col = pos[:, 2].astype(np.float32), colour
    for _ in range(int(p.get("blur_passes", 2))):
        den = count + wcount.sum(axis=1)
        z = (count * z + (wcount * z[nb]).sum(axis=1)) / den
        col = (count[:, None] * col + (wcount[..., None] * col[nb]).sum(axis=1)) / den[:, None]
    votes = votes + np.where(valid[..., None], votes[nb], 0.0).sum(axis=1) * float(p.get("neighbour_vote", 0.25))
    total = votes.sum(axis=1)
    unary = -np.log((votes + 0.5) / (total[:, None] + 0.5 * k)).astype(np.float32) * float(p.get("vote_weight", 1.0))
    top = np.argmax(votes, axis=1)
    share = votes[np.arange(n), top] / np.maximum(total, 1e-6)
    pure = (share >= float(p.get("pure_share", 0.85))) & (total >= float(p.get("min_pure_votes", 4.0)))
    models = {}
    colour_cost = np.zeros((n, k), np.float32)
    if has_rgb and float(p.get("colour_weight", 0.6)) > 0:
        sd_min = float(p.get("min_sd", 12.0))
        for c in range(k):
            sel = pure & (top == c)
            if int(sel.sum()) < int(p.get("min_model_cells", 200)):
                continue
            mu, sd = col[sel].mean(axis=0), np.maximum(col[sel].std(axis=0), sd_min)
            models[names[c]] = {"mean": [round(float(v), 1) for v in mu], "sd": [round(float(v), 1) for v in sd]}
            colour_cost[:, c] = np.minimum((((col - mu) / sd) ** 2).mean(axis=1), float(p.get("colour_cap", 4.0)))
        missing = [c for c in range(k) if names[c] not in models]
        if missing and models:  # a class without a model is neutral: the mean cost of the modelled ones
            neutral = colour_cost[:, [c for c in range(k) if names[c] in models]].mean(axis=1)
            for c in missing:
                colour_cost[:, c] = neutral
    unary += float(p.get("colour_weight", 0.6)) * colour_cost
    report["colour_models"] = models
    region_weight = float(p.get("region_weight", 0.0))
    if region_weight > 0:  # pull towards the class that holds the surroundings (``region_radius_m``): a mixed zone becomes one area
        rd, rn = cKDTree(pos).query(pos, k=int(p.get("region_neighbours", 48)) + 1, distance_upper_bound=float(p.get("region_radius_m", 0.6)),
                                    workers=-1)
        rvalid = np.isfinite(rd[:, 1:])
        rn = np.where(rvalid, rn[:, 1:], 0)
        first = np.argmin(unary, axis=1)
        hist = np.stack([(rvalid * (first[rn] == c) * count[rn]).sum(axis=1) + count * (first == c) for c in range(k)], axis=1)
        unary += region_weight * (1.0 - hist / np.maximum(hist.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)
    barrier = np.zeros(n, dtype=bool)
    curb_ids = ctx.ids(p.get("barrier_classes", ["curb"]))
    if len(curb_ids):
        curb = np.flatnonzero(np.isin(ctx.labels, curb_ids) & ~ctx.frozen & inside)
        if len(curb):
            near, _ = cKDTree(xyz[curb, :2]).query(pos[:, :2], distance_upper_bound=cell * 2)
            barrier = np.isfinite(near)
    smooth = float(p.get("smoothness", 3.0))
    sigma_c, sigma_z = float(p.get("colour_sigma", 40.0)), float(p.get("height_sigma_m", 0.04))
    dcol = np.linalg.norm(col[:, None, :] - col[nb], axis=-1) if has_rgb else 0.0
    weight = smooth * np.exp(-(dcol / sigma_c) ** 2) * np.exp(-((z[:, None] - z[nb]) / sigma_z) ** 2)
    weight = np.where(valid & ~barrier[:, None] & ~barrier[nb], weight, 0.0).astype(np.float32)
    label = np.argmin(unary, axis=1)
    rng = np.random.default_rng(0)
    for it in range(int(p.get("iterations", 20))):
        agree = np.zeros((n, k), np.float32)
        lab_nb = label[nb]
        for c in range(k):
            agree[:, c] = (weight * (lab_nb == c)).sum(axis=1)
        new = np.argmin(unary - agree, axis=1)
        flip = rng.random(n) < 0.5  # random halves: neighbours never flip against each other in lockstep
        new = np.where(flip, new, label)
        if it > 0 and np.array_equal(new, label):
            break
        label = new
    report["representatives"], report["iterations"] = int(n), it + 1
    target = label[cell_of]
    move = target != own
    ctx.assign("surface_fine", idx[move], ids[target[move]], report)
