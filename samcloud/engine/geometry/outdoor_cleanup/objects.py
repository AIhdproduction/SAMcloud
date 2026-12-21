# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Object steps: 6a ground-level windows, 6c utility pole / column gate with attach, 6e power-line span gate."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from samcloud.engine.geometry.outdoor_cleanup.common import (
    StepContext, VoxelGrid, component_stats, components, group_slices, neighbour_hist, pca_normals, rules_passes,
    same_class_components,
)


def _n_classes(ctx: StepContext) -> int:
    return int(max(max(ctx.id_to_name, default=0), int(ctx.labels.max(initial=0)))) + 1


def run_ground_window(ctx: StepContext, p: dict, recipients) -> np.ndarray:
    """Window components lying flat at ground level (median hag < max_median_hag, >= horizontal_share of their
    points with normal_z >= horizontal_nz) take their SAM second class if it is a recipient, else the majority of
    the k nearest recipient points (hag < neighbour_max_hag) near the components; else they stay."""
    labels = ctx.labels
    if "window" not in ctx.name_to_id:
        return labels
    rec = ctx.ids(recipients)
    xyz, f = ctx.xyz, ctx.features
    wid = ctx.name_to_id["window"]
    idx, comp = components(xyz, labels == wid, float(p["voxel_m"]))
    rep = ctx.report
    if len(idx) == 0 or len(rec) == 0:
        return labels
    order, starts, ends = group_slices(comp)
    todo = []
    for s, e in zip(starts, ends):
        ii = idx[order[s:e]]
        if (np.nanmedian(f["hag"][ii]) < float(p["max_median_hag"])
                and np.mean(f["normal_z"][ii] >= float(p["horizontal_nz"])) >= float(p["horizontal_share"])):
            todo.append(ii)
    rep["components"] = len(todo)
    if not todo:
        return labels
    allii = np.concatenate(todo)
    new = labels[allii].copy()
    if ctx.scores is not None:
        s2 = ctx.scores["top2_class"][allii].astype(labels.dtype)
        ok = np.isin(s2, rec)
        new[ok] = s2[ok]
        rep["by_top2"] = int(ok.sum())
    left = np.flatnonzero(new == wid)
    rest = allii[left]
    if len(rest):
        reach = float(p["neighbour_reach_m"])
        ref = np.flatnonzero(np.isin(labels, rec) & (f["hag"] < float(p["neighbour_max_hag"])))
        lo, hi = xyz[allii].min(0) - reach, xyz[allii].max(0) + reach
        sel = ref[np.all((xyz[ref] >= lo) & (xyz[ref] <= hi), axis=1)]
        if len(sel):
            tree = cKDTree(xyz[sel])
            _d, nn = tree.query(xyz[rest], k=min(int(p["neighbours_k"]), len(sel)))
            nn = np.atleast_2d(nn)
            if nn.shape[0] != len(rest):  # k == 1 returns a flat array
                nn = nn.reshape(len(rest), -1)
            votes = labels[sel][nn]
            new[left] = np.array([np.bincount(row).argmax() for row in votes], dtype=labels.dtype)
    out = labels.copy()
    out[allii] = new
    rep.update(points_in_components=int(len(allii)), still_window=int((new == wid).sum()))
    return out


def _fallback(ctx: StepContext, labels: np.ndarray, fi: np.ndarray, own_ids, rec, voxel: float, min_share: float):
    """SAM second class when it is allowed and passes its rule, else the neighbour majority (min_share), else stay."""
    out = labels.copy()
    done = np.zeros(len(fi), bool)
    if ctx.scores is not None:
        t2 = ctx.scores["top2_class"][fi].astype(np.int64)
        bad = np.isin(t2, [0, *own_ids])
        if rec is not None:
            bad |= ~np.isin(t2, rec)
        feats = {k: v[fi] for k, v in ctx.features.items()}
        for cname, cid in ctx.name_to_id.items():
            m = (t2 == cid) & ~bad
            if not m.any():
                continue
            ok = rules_passes(ctx, cname, {k: v[m] for k, v in feats.items()})
            target = np.flatnonzero(m)[ok]
            out[fi[target]] = cid
            done[target] = True
    rest = np.flatnonzero(~done)
    n_nb = 0
    if len(rest):
        hist = neighbour_hist(ctx.xyz, labels, fi[rest], voxel, _n_classes(ctx))
        hist[:, list(own_ids)] = 0
        if rec is not None:  # unknown (0) is never a recipient
            keep = np.zeros(hist.shape[1], bool)
            keep[rec] = True
            hist[:, ~keep] = 0
        best = hist.argmax(1)
        share = hist.max(1) / np.maximum(hist.sum(1), 1)
        take = (share >= min_share) & (best > 0)
        out[fi[rest[take]]] = best[take]
        n_nb = int(take.sum())
    return out, int(done.sum()), n_nb


def _pole_gate(ctx: StepContext, p: dict, rec) -> np.ndarray:
    labels = ctx.labels
    vox = float(p["voxel_m"])
    max_angle, min_lin = float(p["angle_deg"]), float(p["linearity"])
    min_height = p.get("min_height") or {}
    rep = ctx.report
    failing_all = []
    for cname in p["classes"]:
        if cname not in ctx.name_to_id:
            continue
        cid = ctx.name_to_id[cname]
        idx = np.flatnonzero(labels == cid)
        if len(idx) < 10:
            continue
        xyz = ctx.xyz[idx]
        comp, _cc, size = same_class_components(xyz, np.zeros(len(idx), np.uint8), vox)
        n, _c, w, v, zmin, zmax = component_stats(xyz, comp, len(size))
        w = np.sqrt(np.maximum(w, 0))
        lin = (w[:, 2] - w[:, 1]) / np.maximum(w[:, 2], 1e-9)
        angle = np.degrees(np.arccos(np.clip(np.abs(v[:, 2, 2]), 0, 1)))
        keep = (angle <= max_angle) & (lin >= min_lin) & ((zmax - zmin) >= float(min_height.get(cname, 1.0)))
        if p.get("max_flat_share") is not None:
            if p.get("own_normals"):
                normals, planarity, _lin = pca_normals(xyz, 0.3, VoxelGrid(xyz, 0.3))
                flat = ((np.abs(normals[:, 2]) > 0.85) & (planarity > 0.2)).astype(np.float64)
            else:
                f = ctx.features
                flat = ((f["normal_z"][idx] >= 0.85) & (f["planarity"][idx] >= 0.2)).astype(np.float64)
            flat_share = np.bincount(comp, weights=flat, minlength=len(size)) / np.maximum(n, 1)
            keep &= flat_share <= float(p["max_flat_share"])
        rep[f"{cname}_components"] = int(len(size))
        rep[f"{cname}_kept_components"] = int(keep.sum())
        failing = ~keep[comp]
        failing_all.append(idx[failing])
    if not failing_all:
        return labels
    fi = np.concatenate(failing_all)
    if len(fi) == 0:
        return labels
    own = [ctx.name_to_id[name] for name in ("utility pole", "column") if name in ctx.name_to_id]
    out, by_top2, by_nb = _fallback(ctx, labels, fi, own, rec, vox, float(p["min_share"]))
    rep.update(failing_total=int(len(fi)), by_top2=by_top2, by_neighbour=by_nb)
    return out


def run_pole_gate(ctx: StepContext, p: dict, recipients) -> np.ndarray:
    """Utility pole / column components must be vertical, linear, tall enough and not flat; failing points go to
    an allowed SAM second class or the neighbour majority (points neither can take keep their class).

    Attach: a point the gate moved gets its class back when a point of the same pre-gate component (0.3 m) still
    carries the class after the gate and lies within attach_m. The gate decides per component on the same
    components, so in practice the anchor points are the un-reassignable rest of a failed component (lamp heads,
    sign arms and mast feet next to it come back), not a passing mast."""
    pre = ctx.labels.copy()
    rec = ctx.ids(recipients)
    out = _pole_gate(ctx, p, rec if len(rec) else None)
    attach = float(p.get("attach_m") or 0)
    restored = 0
    if attach > 0:
        for cname in p["classes"]:
            if cname not in ctx.name_to_id:
                continue
            cid = ctx.name_to_id[cname]
            idx = np.flatnonzero(pre == cid)
            if len(idx) == 0:
                continue
            kept = out[idx] == cid
            if kept.all() or not kept.any():
                continue
            comp, _c, _s = same_class_components(ctx.xyz[idx], np.zeros(len(idx), np.uint8), 0.3)
            cand = (~kept) & np.isin(comp, np.unique(comp[kept]))
            if not cand.any():
                continue
            tree = cKDTree(ctx.xyz[idx[kept]].astype(np.float64))
            dist, _ = tree.query(ctx.xyz[idx[cand]].astype(np.float64), distance_upper_bound=attach)
            back = idx[cand][np.isfinite(dist)]
            out[back] = cid
            restored += len(back)
    ctx.report["attach_restored"] = int(restored)
    return out


def run_power_line_gate(ctx: StepContext, p: dict) -> np.ndarray:
    """Power-line components are kept only when they look like a spanned wire: length >= min_len_m, PCA linearity
    >= linearity and at most max_host_share of their points within host_dist_m of a building/steel/wall point.
    Failing points -> SAM second class when it passes its rule, else the neighbour majority (min_share)."""
    labels = ctx.labels
    if "power line" not in ctx.name_to_id:
        return labels
    pl = ctx.name_to_id["power line"]
    idx = np.flatnonzero(labels == pl)
    rep = ctx.report
    rep["power_line_points"] = int(len(idx))
    if len(idx) == 0:
        return labels
    vox = float(p["voxel_m"])
    comp, _cc, _sz = same_class_components(ctx.xyz[idx], np.zeros(len(idx), np.uint8), vox)
    hosts = ctx.ids(p["host_classes"])
    lo, hi = ctx.xyz[idx].min(0) - 1, ctx.xyz[idx].max(0) + 1
    host_mask = np.isin(labels, hosts) & np.all((ctx.xyz >= lo) & (ctx.xyz <= hi), axis=1)
    tree = cKDTree(ctx.xyz[host_mask].astype(np.float64)) if host_mask.any() else None
    keep = np.zeros(len(idx), bool)
    kept_components = 0
    for c in np.unique(comp):
        m = comp == c
        pts = ctx.xyz[idx[m]].astype(np.float64)
        if len(pts) >= 3:
            values, vectors = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
            values = np.clip(values, 0, None)
            lin = float((values[2] - values[1]) / max(values[2], 1e-12))
            proj = (pts - pts.mean(0)) @ vectors[:, 2]
            length = float(proj.max() - proj.min())
        else:
            lin, length = 0.0, 0.0
        share = (float(np.mean([len(x) > 0 for x in tree.query_ball_point(pts, float(p["host_dist_m"]))]))
                 if tree is not None else 0.0)
        ok = length >= float(p["min_len_m"]) and lin >= float(p["linearity"]) and share <= float(p["max_host_share"])
        keep[m] = ok
        kept_components += int(ok)
    rep["kept_components"] = kept_components
    fi = idx[~keep]
    rep["failing_points"] = int(len(fi))
    if len(fi) == 0:
        return labels
    out = labels.copy()
    done = np.zeros(len(fi), bool)
    if ctx.scores is not None:
        t2 = ctx.scores["top2_class"][fi].astype(np.int64)
        feats = {k: v[fi] for k, v in ctx.features.items()}
        for cname, cid in ctx.name_to_id.items():
            if cid in (0, pl):
                continue
            m = t2 == cid
            if not m.any():
                continue
            ok = rules_passes(ctx, cname, {k: v[m] for k, v in feats.items()})
            target = np.flatnonzero(m)[ok]
            out[fi[target]] = cid
            done[target] = True
    rest = np.flatnonzero(~done)
    n_nb = 0
    if len(rest):
        hist = neighbour_hist(ctx.xyz, labels, fi[rest], vox, _n_classes(ctx))
        hist[:, pl] = 0
        hist[:, 0] = 0
        best = hist.argmax(1)
        share = hist.max(1) / np.maximum(hist.sum(1), 1)
        take = (share >= float(p["min_share"])) & (best > 0)
        out[fi[rest[take]]] = best[take]
        n_nb = int(take.sum())
    rep.update(by_top2=int(done.sum()), by_neighbour=n_nb, stay=int(len(fi) - done.sum() - n_nb))
    return out
