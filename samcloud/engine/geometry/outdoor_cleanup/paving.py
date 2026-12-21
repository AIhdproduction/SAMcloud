# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Step 10 paving_unify: one class per paved surface (road <-> sidewalk), boundaries on physical edges.

Road and sidewalk points are binned into a 2D cell grid. A binary labelling of the cells minimises

    sum over cells of -log(p) (soft evidence: SAM votes of the two best classes + the current label)
  + sum over 8-neighbour pairs with different classes of lam / distance x f_step x f_curb x f_colour x f_texture

with an exact minimum cut (``scipy.sparse.csgraph.maximum_flow``, integer capacities; the result is the minimal
source set, so it is deterministic). The pair factors make a class boundary cheap where the surface changes
physically: a height step between the cell medians, curb points, a colour change or a texture change (grey-value
spread of the cell, e.g. asphalt next to cobbles). Gradients of mixed labels inside one surface therefore resolve
into one class, and the remaining boundaries run along curbs, steps and pavement changes.

Two guards around the cut:
- strip locks: thin strips of one class (smoothed evidence) with a curb or a height step along most of their border
  keep their class (narrow sidewalks along a kerb);
- segment merge: after the cut, small segments whose border to the other class is mostly non-physical join the
  other class (strips are kept);
- surface pass: neighbouring road / sidewalk segments whose shared border is largely open (no curb, no step, the
  same pavement texture, the sidewalk side not raised) form one surface with one class, decided by functional geometry
  (narrow band -> sidewalk; wide with vehicles -> road; otherwise the summed evidence). Narrow parts keep their class.

Only the two classes of the recipient list ``paving`` (default road, sidewalk) are read as sources and assigned;
every other label is unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow

from samcloud.engine.geometry.outdoor_cleanup.common import CleanupError, StepContext

_BIG = 10 ** 8
_BLOCK = 64        # cells per block side for the cluster split (16 m at 0.25 m cells); > 2 x the largest reach
_TILE_PAD = 16     # empty cells around a cluster tile; >= the largest reach of any neighbourhood operation (8)
_NEIGHBOURS = ((1, 0), (0, 1), (1, 1), (1, -1))


def _cell_median(key: np.ndarray, values: np.ndarray, n_keys: int) -> np.ndarray:
    order = np.lexsort((values, key))
    sorted_values = values[order]
    count = np.bincount(key, minlength=n_keys)
    start = np.cumsum(count) - count
    out = np.full(n_keys, np.nan)
    has = count > 0
    lo = start[has] + (count[has] - 1) // 2
    hi = start[has] + count[has] // 2
    out[has] = 0.5 * (sorted_values[lo] + sorted_values[hi])
    return out


def unify_paving(xyz: np.ndarray, rgb: np.ndarray | None, labels: np.ndarray, scores: dict | None, p: dict,
                 road: int, side: int, curb: int | None, frozen: np.ndarray | None = None,
                 vehicle: int | None = None) -> tuple[np.ndarray, dict]:
    """New labels (only road <-> sidewalk change) and a report. All arrays are 1-D / row-aligned.

    Memory scales with the occupied cells, not with the bounding box: the cells live on one global lattice (origin =
    lowest paved x/y minus 3 cells), occupied cells are grouped into blocks of ``_BLOCK`` x ``_BLOCK`` cells, and every
    8-connected group of occupied blocks (a cluster) is solved on its own dense tile (cluster bounding box plus
    ``_TILE_PAD`` cells, clipped to the lattice extent). Clusters are more than ``_BLOCK`` cells apart and no operation
    reaches further than 8 cells, so the result equals one dense grid over everything. Points with a non-finite
    coordinate are left unchanged.

    Ties: a cell with equal road and sidewalk costs has no terminal edge; it is road only when it is reachable from the
    source through neighbour edges in the residual graph (the minimal source set), otherwise sidewalk.
    """
    report: dict = {}
    usable = np.ones(len(labels), bool) if frozen is None else ~frozen
    finite = np.isfinite(xyz).all(axis=1)
    report["non_finite_points"] = int(np.count_nonzero(~finite))
    usable &= finite
    pave = np.flatnonzero(usable & ((labels == road) | (labels == side)))
    if len(pave) == 0:
        report["paved_points"] = 0
        return labels.copy(), report
    cell = float(p["cell_m"])
    origin = xyz[pave, :2].astype(np.float64).min(0) - 3 * cell
    ij = np.floor((xyz[pave, :2].astype(np.float64) - origin) / cell).astype(np.int64)
    extent = ij.max(0) + 4                                    # lattice size (x, y) of one dense grid over everything

    def lattice(ids):
        """Global cells of further points (curb, vehicle) inside the lattice extent."""
        if len(ids) == 0:
            return np.zeros((0, 2), np.int64)
        cij = np.floor((xyz[ids, :2].astype(np.float64) - origin) / cell).astype(np.int64)
        inside = (cij >= 0).all(1) & (cij < extent).all(1)
        return cij[inside]

    kerb_ij = lattice(np.flatnonzero(usable & (labels == curb))) if curb is not None else np.zeros((0, 2), np.int64)
    car_ij = lattice(np.flatnonzero(usable & (labels == vehicle))) if vehicle is not None else np.zeros((0, 2), np.int64)

    # soft evidence per point: SAM votes (view_count x confidence of top1/top2 when road / sidewalk) + label weight
    is_road = labels[pave] == road
    a = float(p["label_weight"])
    if scores is not None and all(k in scores for k in ("top1_class", "top1_conf", "top2_class", "top2_conf",
                                                        "view_count")):
        views = scores["view_count"][pave].astype(np.float64)
        t1, t2 = scores["top1_class"][pave], scores["top2_class"][pave]
        c1 = scores["top1_conf"][pave].astype(np.float64)
        c2 = scores["top2_conf"][pave].astype(np.float64)
        vote_road = views * (np.where(t1 == road, c1, 0.0) + np.where(t2 == road, c2, 0.0))
        vote_side = views * (np.where(t1 == side, c1, 0.0) + np.where(t2 == side, c2, 0.0))
        del views, t1, t2, c1, c2
        share = (vote_road + a * is_road) / np.maximum(vote_road + vote_side + a, 1e-9)
        del vote_road, vote_side
    else:
        share = (a * is_road) / max(a, 1e-9)
    z_pts = xyz[pave, 2]
    rgb_pts = rgb[pave] if rgb is not None else None

    # clusters of occupied blocks
    block = ij // _BLOCK
    bkey_all = block[:, 1] * (int(extent[0]) // _BLOCK + 3) + block[:, 0]
    bkeys, point_block = np.unique(bkey_all, return_inverse=True)
    del bkey_all
    row = int(extent[0]) // _BLOCK + 3
    bx, by = bkeys % row, bkeys // row
    src, dst = [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        nb = (by + dy) * row + (bx + dx)
        pos = np.searchsorted(bkeys, nb)
        hit = (pos < len(bkeys)) & (bkeys[np.minimum(pos, len(bkeys) - 1)] == nb) & (bx + dx >= 0) & (by + dy >= 0)
        src.append(np.flatnonzero(hit))
        dst.append(pos[hit])
    src_a, dst_a = np.concatenate(src), np.concatenate(dst)
    n_clusters, block_cluster = connected_components(
        coo_matrix((np.ones(len(src_a), np.int8), (src_a, dst_a)), shape=(len(bkeys), len(bkeys))), directed=False)
    point_cluster = block_cluster[point_block]
    del point_block

    def aux_by_cluster(aux_ij):
        """Indices of auxiliary cells per cluster: cells whose block or a neighbouring block belongs to the cluster."""
        if len(aux_ij) == 0:
            return [np.zeros(0, np.int64)] * n_clusters
        ab = aux_ij // _BLOCK
        idx_l, cl_l = [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = (ab[:, 1] + dy) * row + (ab[:, 0] + dx)
                pos = np.searchsorted(bkeys, k)
                hit = (pos < len(bkeys)) & (bkeys[np.minimum(pos, len(bkeys) - 1)] == k) & \
                      (ab[:, 0] + dx >= 0) & (ab[:, 1] + dy >= 0)
                idx_l.append(np.flatnonzero(hit))
                cl_l.append(block_cluster[pos[hit]])
        idx, cl = np.concatenate(idx_l), np.concatenate(cl_l)
        pairs = np.unique(np.stack([cl, idx], 1), axis=0)
        bounds = np.searchsorted(pairs[:, 0], np.arange(n_clusters + 1))
        return [pairs[bounds[c]:bounds[c + 1], 1] for c in range(n_clusters)]

    kerb_of = aux_by_cluster(kerb_ij)
    car_of = aux_by_cluster(car_ij)

    order = np.argsort(point_cluster, kind="stable")
    bounds = np.searchsorted(point_cluster[order], np.arange(n_clusters + 1))
    point_road = np.zeros(len(pave), bool)
    totals: dict = {}
    for c in range(n_clusters):
        idx = order[bounds[c]:bounds[c + 1]]
        cij = ij[idx]
        lo = np.maximum(cij.min(0) - _TILE_PAD, 0)
        hi = np.minimum(cij.max(0) + _TILE_PAD + 1, extent)

        def local(aux_ij, sel):
            pts = aux_ij[sel]
            pts = pts[(pts >= lo).all(1) & (pts < hi).all(1)]
            return pts - lo

        point_road[idx] = _unify_tile(cij - lo, int(hi[0] - lo[0]), int(hi[1] - lo[1]), share[idx], z_pts[idx],
                                      None if rgb_pts is None else rgb_pts[idx], local(kerb_ij, kerb_of[c]),
                                      local(car_ij, car_of[c]), p, totals)
    out = labels.copy()
    out[pave] = np.where(point_road, road, side).astype(labels.dtype)
    for key, value in totals.items():
        report[key] = value
    report.update(paved_points=int(len(pave)), clusters=int(n_clusters),
                  road_to_sidewalk=int(np.count_nonzero((labels == road) & (out == side))),
                  sidewalk_to_road=int(np.count_nonzero((labels == side) & (out == road))))
    return out, report


def _accumulate(totals: dict, part: dict) -> None:
    for key, value in part.items():
        if isinstance(value, dict):
            _accumulate(totals.setdefault(key, {}), value)
        else:
            totals[key] = totals.get(key, 0) + value


def _unify_tile(ij: np.ndarray, nx: int, ny: int, share: np.ndarray, z_pts: np.ndarray, rgb_pts: np.ndarray | None,
                kerb_ij: np.ndarray, car_ij: np.ndarray, p: dict, totals: dict) -> np.ndarray:
    """Dense solve of one cluster tile (local cell indices). Returns road True / False per point."""
    report: dict = {}
    n_cells = nx * ny
    flat = ij[:, 1] * nx + ij[:, 0]
    n = np.bincount(flat, minlength=n_cells).astype(np.float64)
    n_curb = np.bincount(kerb_ij[:, 1] * nx + kerb_ij[:, 0], minlength=n_cells) if len(kerb_ij) \
        else np.zeros(n_cells, np.int64)
    n_vehicle = np.bincount(car_ij[:, 1] * nx + car_ij[:, 0], minlength=n_cells) if len(car_ij) \
        else np.zeros(n_cells, np.int64)
    p_road = np.bincount(flat, weights=share, minlength=n_cells) / np.maximum(n, 1)
    z = _cell_median(flat, z_pts.astype(np.float64), n_cells)
    if rgb_pts is not None:
        colour = np.stack([np.bincount(flat, weights=rgb_pts[:, k].astype(np.float64), minlength=n_cells)
                           / np.maximum(n, 1) for k in range(3)], 1)
        grey = rgb_pts.astype(np.float64).mean(1)
        g1 = np.bincount(flat, weights=grey, minlength=n_cells) / np.maximum(n, 1)
        g2 = np.bincount(flat, weights=grey * grey, minlength=n_cells) / np.maximum(n, 1)
        del grey
        spread = np.sqrt(np.maximum(g2 - g1 * g1, 0.0))
        del g1, g2
        spread_sum = ndimage.uniform_filter((spread * n).reshape(ny, nx), 3, mode="constant")
        weight_sum = ndimage.uniform_filter(n.reshape(ny, nx), 3, mode="constant")
        texture = np.log((spread_sum / np.maximum(weight_sum, 1e-9)).ravel() + float(p["texture_offset"]))
        del spread, spread_sum, weight_sum
    else:
        colour = texture = None

    nodes = np.flatnonzero(n > 0)
    n_nodes = len(nodes)
    node_id = np.full(n_cells, -1, np.int64)
    node_id[nodes] = np.arange(n_nodes)
    pr = np.clip(p_road[nodes], float(p["p_clip"]), 1.0 - float(p["p_clip"]))
    support = n[nodes] / (n[nodes] + float(p["support_points"]))
    cost_road = -np.log(pr) * support
    cost_side = -np.log(1.0 - pr) * support

    lock = np.zeros(n_nodes, np.int8)       # 0 free, 1 road, 2 sidewalk
    if p["strip_protect"]:
        lock = _strip_locks(nodes, node_id, nx, ny, p_road, n, z, n_curb, p, report)

    # ---- graph: source side = road
    scale = float(p["capacity_scale"])
    low = np.minimum(cost_road, cost_side)
    cap_source = np.rint((cost_side - low) * scale).astype(np.int64)    # paid when the cell is sidewalk
    cap_sink = np.rint((cost_road - low) * scale).astype(np.int64)      # paid when the cell is road
    cap_source[lock == 1], cap_sink[lock == 1] = _BIG, 0
    cap_source[lock == 2], cap_sink[lock == 2] = 0, _BIG
    rows, cols, caps = [], [], []
    pair_a, pair_b, pair_f, pair_g = [], [], [], []
    cx, cy = nodes % nx, nodes // nx
    for dx, dy in _NEIGHBOURS:
        x2, y2 = cx + dx, cy + dy
        inside = np.flatnonzero((x2 >= 0) & (x2 < nx) & (y2 >= 0) & (y2 < ny))
        b = node_id[y2[inside] * nx + x2[inside]]
        keep = b >= 0
        first, b = inside[keep], b[keep]
        ga, gb = nodes[first], nodes[b]
        dz = np.nan_to_num(np.abs(z[ga] - z[gb]), nan=0.0)
        factor = np.exp(-(np.maximum(dz - float(p["dz_tol_m"]), 0.0) / float(p["dz_sigma_m"])) ** 2)
        factor *= np.where((n_curb[ga] >= p["curb_points"]) | (n_curb[gb] >= p["curb_points"]),
                           float(p["curb_factor"]), 1.0)
        physical = factor.copy()          # step x curb (x texture below), no colour (shadows): for the surface pass
        if colour is not None:
            dc = np.linalg.norm(colour[ga] - colour[gb], axis=1)
            factor *= float(p["colour_floor"]) + (1 - float(p["colour_floor"])) * np.exp(-(dc / float(p["colour_sigma"])) ** 2)
            dt = texture[ga] - texture[gb]
            ft = float(p["texture_floor"]) + (1 - float(p["texture_floor"])) * np.exp(-(dt / float(p["texture_sigma"])) ** 2)
            factor *= ft
            physical *= ft
        cap = np.rint(float(p["lam"]) / np.hypot(dx, dy) * factor * scale).astype(np.int64)
        pair_a.append(first)
        pair_b.append(b)
        pair_f.append(factor)
        pair_g.append(physical)
        good = cap > 0
        rows += [first[good], b[good]]
        cols += [b[good], first[good]]
        caps += [cap[good], cap[good]]
    source, sink = n_nodes, n_nodes + 1
    from_source = np.flatnonzero(cap_source > 0)
    to_sink = np.flatnonzero(cap_sink > 0)
    rows += [np.full(len(from_source), source), to_sink]
    cols += [from_source, np.full(len(to_sink), sink)]
    caps += [cap_source[from_source], cap_sink[to_sink]]
    capacity = np.concatenate(caps)
    if capacity.max(initial=0) >= 2 ** 31 - 1:
        raise CleanupError("paving_unify: capacity overflow (lower capacity_scale)")
    graph = csr_matrix((capacity.astype(np.int32), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n_nodes + 2, n_nodes + 2))
    graph.sort_indices()
    result = maximum_flow(graph, source, sink, method="dinic")
    residual = (graph.astype(np.int64) - result.flow.tocsr().astype(np.int64)).tocsr()
    residual.data = (residual.data > 0).astype(np.int8)
    residual.eliminate_zeros()
    reach = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    road_side = np.zeros(n_nodes + 2, bool)
    road_side[reach] = True
    node_road = road_side[:n_nodes].copy()
    report["cut_road_cells"] = int(node_road.sum())
    if float(p["merge_area_m2"]) > 0:
        node_road = _merge_segments(node_road, nodes, nx, lock, np.concatenate(pair_a), np.concatenate(pair_b),
                                    np.concatenate(pair_f), p, report)
    if p["surface_merge"]:
        node_road = _surface_pass(node_road, nodes, nx, ny, lock, np.concatenate(pair_a), np.concatenate(pair_b),
                                  np.concatenate(pair_g), cost_side - cost_road, n_vehicle, z,
                                  texture if texture is not None else np.zeros(n_cells), p, report)
    report.update(cells=int(n_nodes), locked_cells=int((lock > 0).sum()))
    _accumulate(totals, report)
    return node_road[node_id[flat]]


def _merge_segments(node_road: np.ndarray, nodes: np.ndarray, nx: int, lock: np.ndarray, pa: np.ndarray,
                    pb: np.ndarray, pf: np.ndarray, p: dict, report: dict) -> np.ndarray:
    """Small same-class segments of the cut whose border to the other class is mostly non-physical flip.

    Segment = 8-connected cells of one class. A border pair is physical when its pair factor < merge_edge_factor.
    A segment flips when its area < merge_area_m2, its physical border share < merge_phys_share, it is not a strip
    (bounding-box diagonal >= merge_strip_len_m and area / diagonal <= merge_strip_width_m) and has no locked cell.
    Smallest first; a neighbour of a flipped segment waits for the next pass (merge_passes passes).
    """
    cell = float(p["cell_m"])
    n_nodes = len(nodes)
    physical = pf < float(p["merge_edge_factor"])
    xs, ys = nodes % nx, nodes // nx
    flipped = 0
    for _ in range(int(p["merge_passes"])):
        same = node_road[pa] == node_road[pb]
        graph = coo_matrix((np.ones(int(same.sum()), np.int8), (pa[same], pb[same])), shape=(n_nodes, n_nodes))
        k, seg = connected_components(graph, directed=False)
        area = np.bincount(seg, minlength=k) * cell * cell
        diff = ~same
        sa, sb = seg[pa[diff]], seg[pb[diff]]
        border = np.bincount(np.concatenate([sa, sb]), minlength=k).astype(np.float64)
        phys = np.bincount(np.concatenate([sa[physical[diff]], sb[physical[diff]]]), minlength=k).astype(np.float64)
        x_lo = np.full(k, np.iinfo(np.int64).max)
        x_hi = np.full(k, -1)
        y_lo = np.full(k, np.iinfo(np.int64).max)
        y_hi = np.full(k, -1)
        np.minimum.at(x_lo, seg, xs)
        np.maximum.at(x_hi, seg, xs)
        np.minimum.at(y_lo, seg, ys)
        np.maximum.at(y_hi, seg, ys)
        diagonal = np.hypot(x_hi - x_lo + 1, y_hi - y_lo + 1) * cell
        strip = (diagonal >= float(p["merge_strip_len_m"])) & \
                (area / np.maximum(diagonal, cell) <= float(p["merge_strip_width_m"]))
        locked = np.bincount(seg, weights=(lock > 0), minlength=k) > 0
        flip = (border > 0) & (area < float(p["merge_area_m2"])) & (phys < float(p["merge_phys_share"]) * border) \
            & ~strip & ~locked
        if not flip.any():
            break
        pairs = np.unique(np.stack([np.concatenate([sa, sb]), np.concatenate([sb, sa])], 1), axis=0)
        starts = np.searchsorted(pairs[:, 0], np.arange(k + 1))
        chosen = np.zeros(k, bool)
        blocked = np.zeros(k, bool)
        for segment in np.argsort(area, kind="stable"):
            if flip[segment] and not blocked[segment]:
                chosen[segment] = True
                blocked[pairs[starts[segment]:starts[segment + 1], 1]] = True
        node_road = np.where(chosen[seg], ~node_road, node_road)
        flipped += int(chosen.sum())
    report["segments_merged"] = flipped
    return node_road


def _surface_pass(is_road: np.ndarray, nodes: np.ndarray, nx: int, ny: int, lock: np.ndarray, pa: np.ndarray,
                  pb: np.ndarray, pg: np.ndarray, road_logodds: np.ndarray, veh: np.ndarray, z: np.ndarray,
                  tex: np.ndarray, p: dict, rep: dict) -> np.ndarray:
    """Segments of different class that touch across a largely non-physical border form one surface.

    Border pairs between two segments: physical = step x curb x texture factor < surface_edge_factor (colour is left
    out: shadows). Two segments join when >= surface_min_open_pairs of their border pairs are non-physical and the
    physical share is < surface_max_phys_share, unless the sidewalk side is raised (median height of its cells within
    raised_reach_m of the other segment minus the same for the road side >= raised_m) and its border is at least
    raised_phys_share physical (a kerbed, raised sidewalk), or unless the pavement changes (median texture of the
    two segments within raised_reach_m of each other differs by >= surface_texture_delta). Locked segments never join.
    Class of a joined surface: width (2 x largest inscribed radius) <= sidewalk_max_width_m -> sidewalk;
    width >= road_min_width_m with vehicle cells (>= vehicle_points vehicle points) within vehicle_reach_m covering
    >= vehicle_min_area_m2 -> road; otherwise the summed evidence. Narrow parts of the surface (outside a morphological
    opening with a disk of diameter sidewalk_max_width_m) keep their class from the cut (paths along buildings).
    """
    cell = float(p["cell_m"])
    N = len(nodes)
    same = is_road[pa] == is_road[pb]
    g = coo_matrix((np.ones(int(same.sum()), np.int8), (pa[same], pb[same])), shape=(N, N))
    k, seg = connected_components(g, directed=False)
    locked = np.bincount(seg, weights=(lock > 0), minlength=k) > 0
    diff = ~same
    sa, sb = seg[pa[diff]], seg[pb[diff]]
    key = np.minimum(sa, sb) * k + np.maximum(sa, sb)
    uk, inv = np.unique(key, return_inverse=True)
    tot = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    phys = np.bincount(inv, weights=(pg[diff] < p["surface_edge_factor"]), minlength=len(uk))
    ea, eb = uk // k, uk % k
    cand = ((tot - phys) >= p["surface_min_open_pairs"]) & (phys < p["surface_max_phys_share"] * tot) \
        & ~locked[ea] & ~locked[eb]
    grid = np.full(nx * ny, -1, np.int64)
    grid[nodes] = seg
    grid = grid.reshape(ny, nx)
    zg = z.reshape(ny, nx)
    seg_road = np.zeros(k, bool)
    seg_road[seg] = is_road
    slices = ndimage.find_objects(grid + 1)
    reach = max(int(round(p["raised_reach_m"] / cell)), 1)
    st = np.ones((3, 3), bool)
    join = cand.copy()
    raised_blocked = texture_blocked = 0
    tg = tex.reshape(ny, nx)
    for i in np.flatnonzero(cand):
        a, b = int(ea[i]), int(eb[i])
        sl_a, sl_b = slices[a], slices[b]
        y0 = max(min(sl_a[0].start, sl_b[0].start) - reach, 0)
        y1 = min(max(sl_a[0].stop, sl_b[0].stop) + reach, ny)
        x0 = max(min(sl_a[1].start, sl_b[1].start) - reach, 0)
        x1 = min(max(sl_a[1].stop, sl_b[1].stop) + reach, nx)
        sub = grid[y0:y1, x0:x1]
        A, B = sub == a, sub == b
        near_a = A & ndimage.binary_dilation(B, st, iterations=reach)
        near_b = B & ndimage.binary_dilation(A, st, iterations=reach)
        texture_step = abs(float(np.median(tg[y0:y1, x0:x1][near_a]) - np.median(tg[y0:y1, x0:x1][near_b])))
        if texture_step >= p["surface_texture_delta"]:
            join[i] = False                    # pavement change (texture) between the two segments
            texture_blocked += 1
            continue
        if phys[i] < p["raised_phys_share"] * tot[i]:
            continue
        za = np.nanmedian(zg[y0:y1, x0:x1][near_a])
        zb = np.nanmedian(zg[y0:y1, x0:x1][near_b])
        side_minus_road = (zb - za) if seg_road[a] else (za - zb)
        if side_minus_road >= p["raised_m"]:
            join[i] = False                    # kerbed, raised sidewalk
            raised_blocked += 1
    rep["surface_texture_kept"] = texture_blocked
    rep["surface_joins"] = int(join.sum())
    rep["surface_raised_kept"] = raised_blocked
    if not join.any():
        rep["surfaces_merged"] = 0
        return is_road
    sg = coo_matrix((np.ones(int(join.sum()), np.int8), (ea[join], eb[join])), shape=(k, k))
    m, surf_of_seg = connected_components(sg, directed=False)
    members = np.bincount(surf_of_seg, minlength=m)
    surf = surf_of_seg[seg]
    multi = np.flatnonzero(members >= 2)
    sgrid = np.full(nx * ny, -1, np.int64)
    sgrid[nodes] = surf
    sgrid = sgrid.reshape(ny, nx)
    cut_road = np.zeros(nx * ny, bool)
    cut_road[nodes] = is_road
    cut_road = cut_road.reshape(ny, nx)
    vehg = (veh >= p["vehicle_points"]).reshape(ny, nx)
    vreach = max(int(round(p["vehicle_reach_m"] / cell)), 0)
    radius = max(int(round(p["sidewalk_max_width_m"] / cell / 2.0)), 1)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = (xx * xx + yy * yy) <= radius * radius
    pad = max(vreach, radius) + 2
    sslices = ndimage.find_objects(sgrid + 1)
    new_road = cut_road.copy()
    counts = {"narrow": 0, "vehicles": 0, "evidence_road": 0, "evidence_sidewalk": 0}
    lgrid = np.zeros(nx * ny)
    lgrid[nodes] = road_logodds
    lgrid = lgrid.reshape(ny, nx)
    st8 = np.ones((3, 3), bool)
    for sid in multi:
        sl = sslices[sid]
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, ny)
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, nx)
        mask = sgrid[y0:y1, x0:x1] == sid
        road_part = cut_road[y0:y1, x0:x1] & mask
        width = 2.0 * ndimage.distance_transform_edt(mask).max() * cell
        if width <= p["sidewalk_max_width_m"]:
            new_road[y0:y1, x0:x1][mask] = False
            counts["narrow"] += 1
            continue
        wide = ndimage.binary_opening(mask, structure=disk) & mask
        comp, ncomp = ndimage.label(wide, structure=st8)
        for c in range(1, ncomp + 1):
            cm = comp == c
            if not (road_part[cm].any() and (~road_part[cm]).any()):
                continue                      # only one class in this wide part: nothing to unify
            cwidth = 2.0 * ndimage.distance_transform_edt(cm).max() * cell
            near = ndimage.binary_dilation(cm, iterations=vreach) if vreach else cm
            vehicle_area = float((near & vehg[y0:y1, x0:x1]).sum()) * cell * cell
            if cwidth >= p["road_min_width_m"] and vehicle_area >= p["vehicle_min_area_m2"]:
                cls_road = True
                counts["vehicles"] += 1
            else:
                cls_road = bool(lgrid[y0:y1, x0:x1][cm].sum() > 0)
                counts["evidence_road" if cls_road else "evidence_sidewalk"] += 1
            new_road[y0:y1, x0:x1][cm] = cls_road
    rep["surfaces_merged"] = int(len(multi))
    rep["surface_rules"] = counts
    return new_road.ravel()[nodes]


def _strip_locks(nodes: np.ndarray, node_id: np.ndarray, nx: int, ny: int, p_road: np.ndarray, n: np.ndarray,
                 z: np.ndarray, n_curb: np.ndarray, p: dict, report: dict) -> np.ndarray:
    """Thin strips with a curb or a height step along their border keep their class.

    Class field = soft evidence smoothed (gaussian strip_sigma_cells), binarised. A component of one class is a strip
    when 2 x its largest inscribed radius <= strip_max_width_m and area / width >= strip_min_len_m; it is bounded when
    >= strip_edge_share of its border cells have a curb cell in their 3x3 block or a height step >= step_m to a
    neighbour cell.
    """
    cell = float(p["cell_m"])
    weight = np.zeros(nx * ny)
    weight_road = np.zeros(nx * ny)
    weight[nodes] = n[nodes]
    weight_road[nodes] = n[nodes] * p_road[nodes]
    sigma = float(p["strip_sigma_cells"])
    smooth = ndimage.gaussian_filter(weight.reshape(ny, nx), sigma, mode="constant")
    smooth_road = ndimage.gaussian_filter(weight_road.reshape(ny, nx), sigma, mode="constant")
    occupied = np.zeros(nx * ny, bool)
    occupied[nodes] = True
    occupied = occupied.reshape(ny, nx)
    road_field = (smooth_road > 0.5 * np.maximum(smooth, 1e-12)) & occupied
    side_field = ~road_field & occupied
    zg = z.reshape(ny, nx)
    zpad = np.pad(zg, 1, constant_values=np.nan)
    step = np.zeros((ny, nx), bool)
    with np.errstate(invalid="ignore"):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    step |= np.abs(zpad[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx] - zg) >= float(p["step_m"])
    kerb = ndimage.binary_dilation((n_curb >= p["curb_points"]).reshape(ny, nx), structure=np.ones((3, 3), bool))
    edge = (step | kerb) & occupied
    lock = np.zeros(len(nodes), np.int8)
    structure = np.ones((3, 3), bool)
    strips = 0
    for field, code in ((road_field, 1), (side_field, 2)):
        comp, k = ndimage.label(field, structure=structure)
        if k == 0:
            continue
        dist = ndimage.distance_transform_edt(field)
        width = 2.0 * np.asarray(ndimage.maximum(dist, comp, index=np.arange(1, k + 1)), dtype=np.float64) * cell
        area = np.bincount(comp.ravel(), minlength=k + 1)[1:].astype(np.float64)
        length = area * cell * cell / np.maximum(width, cell)
        rim = field & ~ndimage.binary_erosion(field, structure=structure, border_value=0)
        rim_cells = np.bincount(comp[rim], minlength=k + 1)[1:].astype(np.float64)
        rim_edge = np.bincount(comp[rim & edge], minlength=k + 1)[1:].astype(np.float64)
        strip = (width <= float(p["strip_max_width_m"])) & (length >= float(p["strip_min_len_m"])) \
            & (rim_edge >= float(p["strip_edge_share"]) * np.maximum(rim_cells, 1))
        ids = np.flatnonzero(strip) + 1
        if len(ids):
            lock[node_id[np.flatnonzero(np.isin(comp, ids).ravel())]] = code
            strips += len(ids)
    report["strips_locked"] = int(strips)
    return lock


def run_paving_unify(ctx: StepContext, p: dict, recipients: list) -> np.ndarray:
    """Chain step: road <-> sidewalk unification on the recipient pair (first = road-like, second = sidewalk-like)."""
    if len(recipients) != 2:
        raise CleanupError("outdoor_cleanup.recipients.paving must name exactly two classes")
    if any(name not in ctx.name_to_id for name in recipients):
        ctx.report["skipped"] = "paving classes not in the class set"
        return ctx.labels
    road, side = (ctx.cid(name) for name in recipients)
    curb_name = p.get("curb_class")
    curb = ctx.name_to_id.get(curb_name) if curb_name else None
    vehicle_name = p.get("vehicle_class")
    vehicle = ctx.name_to_id.get(vehicle_name) if vehicle_name else None
    out, report = unify_paving(ctx.xyz, ctx.rgb, ctx.labels, ctx.scores, p, road, side, curb, ctx.frozen, vehicle)
    ctx.report.update(report)
    return out
