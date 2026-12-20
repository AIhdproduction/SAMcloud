# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Step 1: lawn decision per terrain-level green segment (replaces the cell surface rule while the chain is on).

The repo surface rule decides per 0.5 m cell and leaves salt-and-pepper on mowed lawns. Here terrain-level green
points are grouped into segments (4-connected 0.5 m cells without height breaks). A smooth segment (median cell
roughness <= r_lo, median L* std <= t_max, >= min_seg_cells cells) is ground, except rough islands of at least
a_min_m2 (bushes inside the lawn). Only cells that look like mowed lawn (mean Lab chroma of the 3x3 cell block >=
chroma_min) are forced: weedy or dry meadow keeps the repo's per-point decision. A segment majority finally removes
patches below majority_patch_m2.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from samcloud.engine.geometry.outdoor_cleanup.common import Grid, group_median, label_2d, rgb_to_lab
from samcloud.engine.geometry.surface import excess_green, surface_roughness


def repo_decision(labels, cand, rough, green, hag, surface_cfg, ground, veg):
    """The decision of ``surface.apply_surface_rule`` on precomputed arrays."""
    out = labels.copy()
    rough_limit = float(surface_cfg.get("rough_vegetation_m", 0.025))
    to_veg = cand & (rough > rough_limit) & green
    to_ground = cand & (labels == veg) & (
        ((rough > rough_limit) & ~green)
        | ((rough <= float(surface_cfg.get("smooth_ground_m", 0.025))) & (hag <= float(surface_cfg.get("lawn_max_hag", 0.25)))))
    out[to_veg] = veg
    out[to_ground] = ground
    return out


def green_segments(grid: Grid, flat_terr, flat_g, z_g, min_green=5, min_green_frac=0.5, dz=0.10):
    """Terrain-level green segments: 4-connected cells, broken where |median z difference| > dz.

    Returns (segment raster int32 with -1 = none, number of segments)."""
    n_t = np.bincount(flat_terr, minlength=grid.n)
    n_g = np.bincount(flat_g, minlength=grid.n)
    k, zmed, _ = group_median(flat_g, z_g.astype(np.float64))
    zdense = np.full(grid.n, np.nan)
    zdense[k] = zmed
    valid = (n_g >= min_green) & (n_g >= min_green_frac * np.maximum(n_t, 1))
    idx = np.flatnonzero(valid)
    pos = -np.ones(grid.n, np.int64)
    pos[idx] = np.arange(len(idx))
    rows, cols = [], []
    for step in (1, grid.shape[1]):
        a = idx
        b = idx + step
        ok = b < grid.n
        if step == 1:
            ok &= b % grid.shape[1] != 0
        a, b = a[ok], b[ok]
        hit = pos[b] >= 0
        a, b = a[hit], b[hit]
        close = np.abs(zdense[a] - zdense[b]) <= dz
        rows.append(pos[a[close]])
        cols.append(pos[b[close]])
    r, c = np.concatenate(rows), np.concatenate(cols)
    nseg, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(idx), len(idx))), directed=False)
    seg = np.full(grid.n, -1, np.int32)
    seg[idx] = lab
    return seg.reshape(grid.shape), int(nseg)


def segment_majority(out, gidx, fg, grid, seg, nseg, ground, veg, min_patch_m2, cell):
    """Per segment: ground/low-veg cells whose majority differs from the segment majority are flipped to it unless
    they form an 8-connected patch >= min_patch_m2. Returns (labels, n_to_ground, n_to_veg)."""
    sflat = seg.ravel()
    pseg = sflat[fg]
    inseg = pseg >= 0
    cg = np.bincount(fg, weights=out[gidx] == ground, minlength=grid.n)
    cv = np.bincount(fg, weights=out[gidx] == veg, minlength=grid.n)
    cells = np.flatnonzero((sflat >= 0) & ((cg + cv) > 0))
    sg = np.bincount(sflat[cells], weights=cg[cells], minlength=nseg)
    sv = np.bincount(sflat[cells], weights=cv[cells], minlength=nseg)
    seg_major_ground = sg >= sv
    cell_ground_major = np.zeros(grid.n, bool)
    cell_ground_major[cells] = cg[cells] >= cv[cells]
    smaj = np.zeros(grid.n, bool)
    smaj[cells] = seg_major_ground[sflat[cells]]
    minority = np.zeros(grid.n, bool)
    minority[cells] = cell_ground_major[cells] != smaj[cells]
    lab, nl = label_2d(minority.reshape(grid.shape), 8)
    small_cells = np.zeros(grid.shape, bool)
    if nl:
        areas = np.bincount(lab.ravel(), minlength=nl + 1) * cell * cell
        small = areas < min_patch_m2
        small[0] = False
        small_cells = small[lab]
    sel = inseg & small_cells.ravel()[fg]
    to_g = sel & smaj[fg]
    to_v = sel & ~smaj[fg]
    out = out.copy()
    out[gidx[to_g]] = ground
    out[gidx[to_v]] = veg
    return out, int(to_g.sum()), int(to_v.sum())


def _box_sum(a: np.ndarray, w: int) -> np.ndarray:
    r = w // 2
    padded = np.pad(a, r)
    out = np.zeros_like(a)
    for dy in range(w):
        for dx in range(w):
            out += padded[dy:dy + a.shape[0], dx:dx + a.shape[1]]
    return out


def run_lawn_segments(labels, xyz, rgb, hag, name_to_id, surface_cfg, p) -> tuple[np.ndarray, dict]:
    """New labels and a report. Without colours or ground/low-veg classes the input labels are returned."""
    if rgb is None or "ground" not in name_to_id or "low vegetation" not in name_to_id:
        return labels.copy(), {"skipped": "no colours or no ground/low vegetation class"}
    ground, veg = name_to_id["ground"], name_to_id["low vegetation"]
    cell = float(p["cell_m"])
    low = np.isfinite(hag) & (hag < float(surface_cfg.get("max_hag", 2.5)))
    rough = surface_roughness(xyz, low, float(surface_cfg.get("cell_size", 0.5)), int(surface_cfg.get("min_points", 10)))
    exg = excess_green(rgb).astype(np.float32)
    classes = [name_to_id[n] for n in surface_cfg.get("classes", ["ground", "low vegetation", "sidewalk"]) if n in name_to_id]
    cand = np.isin(labels, classes) & low & np.isfinite(rough)
    green_repo = exg > float(surface_cfg.get("green_index_min", 0.05))
    terr = cand & (hag <= float(p["t_hag"]))
    gmask = terr & (exg > float(p["exg_min"])) & np.isin(labels, [ground, veg])
    base = repo_decision(labels, cand, rough, green_repo, hag, surface_cfg, ground, veg)
    tidx = np.flatnonzero(terr)
    gidx = np.flatnonzero(gmask)
    if len(gidx) == 0:
        return base, {"segments": 0, "forced_ground_points": 0}
    xy = xyz[:, :2]
    grid = Grid(xy[tidx], cell)
    ft = grid.flat(xy[tidx])
    fg = grid.flat(xy[gidx])
    seg, nseg = green_segments(grid, ft, fg, xyz[gidx, 2], int(p["seg_min_green"]), float(p["seg_min_green_frac"]),
                               float(p["seg_dz_m"]))
    k, cr, _ = group_median(fg, rough[gidx].astype(np.float64))
    crd = grid.dense(k, cr)
    lab_values = rgb_to_lab(rgb[gidx]).astype(np.float64)
    light = lab_values[:, 0]
    n = np.bincount(fg, minlength=grid.n).astype(float)
    s1 = np.bincount(fg, light, minlength=grid.n)
    s2 = np.bincount(fg, light * light, minlength=grid.n)
    with np.errstate(invalid="ignore", divide="ignore"):
        ctd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0)).reshape(grid.shape)
    sflat = seg.ravel()
    cells = np.flatnonzero(sflat >= 0)
    seg_cells = np.bincount(sflat[cells], minlength=nseg)
    ks, r_seg, _ = group_median(sflat[cells], crd.ravel()[cells])
    kt, t_seg, _ = group_median(sflat[cells], ctd.ravel()[cells])
    r_arr = np.full(nseg, np.nan)
    r_arr[ks] = r_seg
    t_arr = np.full(nseg, np.nan)
    t_arr[kt] = t_seg
    seg_ground = (r_arr <= float(p["r_lo"])) & (t_arr <= float(p["t_max"])) & (seg_cells >= int(p["min_seg_cells"]))
    cell_ground = np.zeros(grid.n, bool)
    cell_ground[cells] = seg_ground[sflat[cells]]
    cell_ground = cell_ground.reshape(grid.shape)
    island = cell_ground & (np.nan_to_num(crd, nan=0.0) > float(p["r_hi"]))
    island_lab, n_islands = label_2d(island, 8)
    keep = np.zeros(grid.shape, bool)
    if n_islands:
        areas = np.bincount(island_lab.ravel(), minlength=n_islands + 1) * cell * cell
        ok = areas >= float(p["a_min_m2"])
        ok[0] = False
        keep = ok[island_lab]
    force = cell_ground & ~keep
    report: dict = {}
    chroma_min = float(p.get("chroma_min") or 0)
    if chroma_min > 0:
        chroma = np.hypot(lab_values[:, 1], lab_values[:, 2])
        chroma_sum = np.bincount(fg, chroma, minlength=grid.n).reshape(grid.shape)
        window = int(p["chroma_win"])
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_chroma = _box_sum(chroma_sum, window) / _box_sum(n.reshape(grid.shape), window)
        lawn_like = np.nan_to_num(mean_chroma, nan=0.0) >= chroma_min
        report["chroma_gate_cells_blocked"] = int((force & ~lawn_like).sum())
        force &= lawn_like
    point_force = force.ravel()[fg]
    out = base.copy()
    out[gidx[point_force]] = ground
    patch = float(p.get("majority_patch_m2") or 0)
    if patch > 0:
        out, to_ground, to_veg = segment_majority(out, gidx, fg, grid, seg, nseg, ground, veg, patch, cell)
        report.update(majority_to_ground=to_ground, majority_to_lowveg=to_veg)
    report.update(segments=int(nseg), ground_segments=int(seg_ground.sum()),
                  forced_ground_points=int(point_force.sum()),
                  islands_kept=int(len(np.unique(island_lab[keep]))) if n_islands else 0)
    return out, report
