# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Recipient whitelist of the rule reassignment (4w), its unknown pass and majority guard, and the second unknown
pass for every rule-made unknown (4w2)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from samcloud.engine.geometry.outdoor_cleanup.common import StepContext


def whitelist_table(lists: dict[str, list[str]], name_to_id: dict[str, int], n_ids: int) -> np.ndarray | None:
    """Bool table [source id, target id]: True = allowed. Sources without a list allow every target.

    ``refine.neighbour_reassign`` ANDs it into every candidate check (SAM second class and neighbours)."""
    table = np.ones((n_ids, n_ids), dtype=bool)
    restricted = False
    for source, targets in (lists or {}).items():
        if source not in name_to_id:
            continue
        sid = name_to_id[source]
        table[sid, :] = False
        for target in targets:
            if target in name_to_id:
                table[sid, name_to_id[target]] = True
        restricted = True
    return table if restricted else None


def _cell_prefilter(xyz: np.ndarray, unknown_xyz: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Candidates whose 1 m xy cell is a cell of an unknown point or one of its 8 neighbours."""
    cell = np.floor(unknown_xyz[:, :2]).astype(np.int64)
    keys = np.unique(cell, axis=0)
    dilated = np.unique((keys[:, None, :] + np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])[None]).reshape(-1, 2), axis=0)
    cand_cell = np.floor(xyz[candidates, :2]).astype(np.int64)
    low = min(int(dilated.min()), int(cand_cell.min())) - 1
    width = int(max(int(dilated.max()), int(cand_cell.max())) - low + 3)
    dk = (dilated[:, 0] - low) * width + (dilated[:, 1] - low)
    ck = (cand_cell[:, 0] - low) * width + (cand_cell[:, 1] - low)
    return candidates[np.isin(ck, dk)]


def run_reassign_unknown_pass(ctx: StepContext, p: dict, lists: dict[str, list[str]]) -> np.ndarray:
    """Points of a whitelisted source class (labels after the flat-roof stage) that ended unknown take the
    majority of their allowed targets within a Chebyshev radius (unknown_radius_vox x unknown_voxel_m)."""
    labels0 = ctx.snapshots["after_flat_roof"]
    current = ctx.labels
    out = current.copy()
    radius = float(p["unknown_radius_vox"]) * float(p["unknown_voxel_m"])
    for source, targets in (lists or {}).items():
        if source not in ctx.name_to_id:
            continue
        sid = ctx.name_to_id[source]
        u = np.flatnonzero((labels0 == sid) & (current == 0))
        entry = ctx.report.setdefault(source, {})
        entry["unknown_before_pass"] = int(len(u))
        ids = ctx.ids(targets)
        if len(u) == 0 or len(ids) == 0:
            continue
        pts = ctx.xyz[u].astype(np.float64)
        lo, hi = pts.min(0) - 1.0, pts.max(0) + 1.0
        x, y = ctx.xyz[:, 0], ctx.xyz[:, 1]
        cand = np.flatnonzero(np.isin(current, ids) & (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]))
        if len(cand) == 0:
            continue
        cand = _cell_prefilter(ctx.xyz, pts, cand)
        if len(cand) == 0:
            continue
        tree = cKDTree(ctx.xyz[cand].astype(np.float64))
        neighbours = tree.query_ball_point(pts, r=radius, p=np.inf)
        result = np.zeros(len(u), current.dtype)
        lut = np.zeros(int(max(current.max(), ids.max())) + 1, np.int64)
        lut[ids] = np.arange(len(ids))
        for i, nb in enumerate(neighbours):
            if nb:
                result[i] = ids[np.bincount(lut[current[cand[nb]]], minlength=len(ids)).argmax()]
        out[u] = result
        entry["unknown_resolved_by_pass"] = int((result > 0).sum())
    return out


def run_unknown_all(ctx: StepContext, p: dict, recipients: list[str]) -> np.ndarray:
    """A point that is unknown now but had a class in the refine input (the rules rejected every candidate) takes
    the majority of the recipient labels within radii_m (tried in order); none -> stays unknown."""
    lab = ctx.labels
    rec = ctx.ids(recipients)
    u = np.flatnonzero((lab == 0) & (ctx.input_labels != 0))
    ctx.report["unknown_rule_made"] = int(len(u))
    if len(u) == 0 or len(rec) == 0:
        return lab
    lo, hi = ctx.xyz[u].min(0) - 2, ctx.xyz[u].max(0) + 2
    cand = np.flatnonzero(np.isin(lab, rec) & np.all((ctx.xyz >= lo) & (ctx.xyz <= hi), axis=1))
    if len(cand) == 0:
        return lab
    tree = cKDTree(ctx.xyz[cand].astype(np.float64))
    out = lab.copy()
    todo = np.ones(len(u), bool)
    lut = np.zeros(int(max(lab.max(), rec.max())) + 1, np.int64)
    lut[rec] = np.arange(len(rec))
    for radius in p["radii_m"]:
        ii = np.flatnonzero(todo)
        if len(ii) == 0:
            break
        neighbours = tree.query_ball_point(ctx.xyz[u[ii]].astype(np.float64), r=float(radius))
        for k, nb in zip(ii, neighbours):
            if nb:
                out[u[k]] = rec[np.bincount(lut[lab[cand[nb]]], minlength=len(rec)).argmax()]
                todo[k] = False
    ctx.report.update(resolved=int((~todo).sum()), still_unknown=int(todo.sum()))
    return out


def run_majority_guard(ctx: StepContext, lists: dict[str, list[str]]) -> np.ndarray:
    """The neighbourhood majority may not move a whitelisted-source point into a class outside its list: such
    points get their label from the end of the before-majority stage back."""
    labels0 = ctx.snapshots["after_flat_roof"]
    before = ctx.snapshots["before_majority_end"]
    cur = ctx.labels
    for source, targets in (lists or {}).items():
        if source not in ctx.name_to_id:
            continue
        sid = ctx.name_to_id[source]
        ok_ids = np.array([*ctx.ids(targets), sid, 0])
        m = (labels0 == sid) & (cur != before) & ~np.isin(cur, ok_ids)
        ctx.report[source] = {"reverted": int(m.sum())}
        cur[m] = before[m]
    return cur
