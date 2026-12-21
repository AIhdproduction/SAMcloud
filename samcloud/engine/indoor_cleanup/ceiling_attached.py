# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""C4: installation attached to the ceiling becomes ceiling (decision round 4, ceiling).

The ceiling and everything mounted on or hanging from it as part of the ceiling installation (ventilation ducts,
round or boxed, HVAC grilles and diffusers, pieces of the duct labelled beam or cable) is class ceiling. Free-standing
objects lower in the room (wall or floor HVAC units, radiators, furniture) keep their class, and so do thin pipe or
cable runs (a spotlight track, a conduit) and, by default, lamps.

Rule, per 26-connected component (``voxel_m``) of the points of ``classes`` + ``lamp_classes``:

* depth d = local ceiling height - z. The local ceiling height is the median z of the ceiling points per
  ``surface_cell_m`` cell (cells with at least ``surface_min_points`` points within ``surface_band_m`` of a fitted
  ceiling level); cells without enough ceiling points take the nearest such cell, without any the ceiling level.
* attached: the component reaches the ceiling (min d <= ``attach_m``) and does not hang deeper than
  ``max_depth_m`` (max d); tall bodies that touch the ceiling (wall units, smears down a wall) stay as they are.
* installation: at least ``always_share`` of the component's core points are ``always_classes`` (HVAC: grilles,
  diffusers, duct bodies at any size), or its footprint is at least ``duct_min_width_m`` thick
  (:func:`levels.strip_shape`), i.e. a duct and not a thin pipe or cable run.
* lamps (``lamp_classes``): with ``lamps_to_ceiling`` false (default, variant B) a lamp keeps its class; lamp points
  move only as a minority (< ``minority_share`` of the component) inside an installation component, where they are
  speckles of the duct or grille. With ``lamps_to_ceiling`` true (variant A) lamps count as ``always_classes``.
* ``minority_classes`` (beam) move only when they are a minority of the component: beam fragments of a duct become
  ceiling, a real beam keeps its class.

Fixtures the IFC export builds as elements of their own stay (CAD regression round 4): inside an installation
component, a flat sub-cluster (a panel: standard deviation along its thinnest principal axis at most
``terminal_flat_m``) of ``terminal_classes`` points (HVAC grilles, diffusers) of at least ``terminal_min_points``
points whose footprint is at most ``terminal_max_m`` long keeps its class (an air terminal, not the duct); in variant B
a flat lamp sub-cluster of at least ``terminal_min_points`` points keeps its class at any length (linear luminaires);
a piece of the duct wrapped in one label (hvac or lamp speckle around the duct body) is no panel and moves; the
``terminal_classes`` / lamp points of an instance labelled with one of ``terminal_labels`` keep their class as well
(``terminal_guard`` false: the round-4 behaviour without this protection).
Long HVAC runs (a duct labelled hvac), the pipe / cable / beam duct body and speckles smaller than
``terminal_min_points`` still become ceiling.

Only the class of the moved points changes (geometry untouched); everything else is left as it is.
"""

from __future__ import annotations

import numpy as np

from samcloud.engine.indoor_cleanup.common import Context, StepResult, voxel_components
from samcloud.engine.indoor_cleanup.levels import strip_shape


def ceiling_surface(xyz: np.ndarray, labels: np.ndarray, ceiling_id: int, levels: list[float], cell: float,
                    min_points: int, band: float) -> np.ndarray:
    """Local ceiling height (m) per point: median z of the ceiling points of its ``cell`` x ``cell`` column (only
    points within ``band`` of one of the ceiling ``levels``, columns with >= ``min_points``); columns without
    enough ceiling points take the nearest valid column; without any valid column the first level."""
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=np.float64)
    z = xyz[:, 2]
    near = np.zeros(len(xyz), dtype=bool)
    for level in levels:
        near |= np.abs(z - level) <= band
    own = (np.asarray(labels) == ceiling_id) & near
    fallback = np.full(len(xyz), float(levels[0]))
    if not own.any():
        return fallback
    keys, inverse = np.unique(np.floor(xyz[own, :2] / cell).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    heights = z[own]
    order = np.lexsort((heights, inverse))
    counts = np.bincount(inverse)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    median = heights[order][start + (counts - 1) // 2]
    valid = counts >= int(min_points)
    if not valid.any():
        return fallback
    _, nearest = cKDTree((keys[valid] + 0.5) * cell).query(xyz[:, :2])
    return median[valid][nearest]


def _terminal_rows(xyz: np.ndarray, terminal: np.ndarray, p: dict, cell: float, max_length: float) -> tuple[np.ndarray, int]:
    """Rows of one installation component that belong to a fixture: 26-connected sub-clusters (``voxel_m``) of the
    ``terminal`` rows with at least ``terminal_min_points`` points, flat (standard deviation along the thinnest
    principal axis at most ``terminal_flat_m``) and with a footprint at most ``max_length`` long
    (:func:`levels.strip_shape`). Returns (bool per row, number of such sub-clusters)."""
    keep = np.zeros(len(xyz), dtype=bool)
    idx = np.flatnonzero(terminal)
    if len(idx) < int(p["terminal_min_points"]):
        return keep, 0
    comp, size = voxel_components(xyz[idx], float(p["voxel_m"]))
    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(len(size) + 1))
    kept = 0
    for c in np.flatnonzero(size >= int(p["terminal_min_points"])):
        members = idx[order[bounds[c]:bounds[c + 1]]]
        points = xyz[members]
        thinnest = float(np.sqrt(max(np.linalg.eigvalsh(np.cov((points - points.mean(axis=0)).T))[0], 0.0)))
        if thinnest > float(p["terminal_flat_m"]):
            continue
        _, length = strip_shape(points[:, :2], cell)
        if length <= max_length:
            keep[members] = True
            kept += 1
    return keep, kept


def _terminal_instance_points(ctx: Context, candidates: np.ndarray, names: list[str]) -> np.ndarray:
    """Per candidate: True when its instance is labelled with one of ``names`` (case-insensitive)."""
    out = np.zeros(len(candidates), dtype=bool)
    wanted = {str(name).strip().lower() for name in names}
    if not wanted or ctx.instance_id is None or not ctx.instances:
        return out
    ids = [int(inst["id"]) for inst in ctx.instances
           if "id" in inst and str(inst.get("label") or "").strip().lower() in wanted]
    if ids:
        out = np.isin(np.asarray(ctx.instance_id)[candidates], ids)
    return out


def run_ceiling_attached(ctx: Context, p: dict) -> StepResult:
    """C4: ceiling-attached installation components -> ceiling (see the module docstring)."""
    labels = ctx.labels.copy()
    ceiling = ctx.cid("ceiling")
    lamps_to_ceiling = bool(p["lamps_to_ceiling"])
    lamp_ids = ctx.cids(p["lamp_classes"] or [])
    always_ids = ctx.cids(p["always_classes"] or []) + (lamp_ids if lamps_to_ceiling else [])
    minority_ids = ctx.cids(p["minority_classes"] or [])
    share = float(p["minority_share"])
    always_share = float(p["always_share"])
    stats: dict = {"variant": "A (lamps to ceiling)" if lamps_to_ceiling else "B (lamps keep their class)",
                   "components": 0, "attached": 0, "installation": 0, "thin_runs": 0, "too_deep": 0,
                   "thin_run_points": 0, "too_deep_points": 0}
    candidates = np.flatnonzero(np.isin(labels, ctx.cids(p["classes"] or []) + lamp_ids))
    if not len(candidates):
        stats["to_ceiling"] = 0
        return StepResult(labels=labels, stats=stats)
    # main ceiling level first (fallback height), further fitted ceiling levels (stepped ceilings) after it
    others = [float(level["z"]) for level in (ctx.levels.get("ceiling_levels") or [])]
    levels = [float(ctx.ceil_z)] + [level for level in others if level != float(ctx.ceil_z)]
    xyz = ctx.xyz.astype(np.float64)
    surface = ceiling_surface(xyz, labels, ceiling, levels, float(p["surface_cell_m"]), int(p["surface_min_points"]),
                              float(p["surface_band_m"]))
    depth = surface - xyz[:, 2]
    comp, size = voxel_components(xyz[candidates], float(p["voxel_m"]))
    n_comp = len(size)
    stats["components"] = int(n_comp)
    d = depth[candidates]
    d_min = np.full(n_comp, np.inf)
    d_max = np.full(n_comp, -np.inf)
    np.minimum.at(d_min, comp, d)
    np.maximum.at(d_max, comp, d)
    touching = d_min <= float(p["attach_m"])
    deep = touching & (d_max > float(p["max_depth_m"]))
    stats["too_deep"] = int(deep.sum())
    stats["too_deep_points"] = int(size[deep].sum())
    attached = np.flatnonzero(touching & ~deep)
    stats["attached"] = int(len(attached))
    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(n_comp + 1))
    cls = labels[candidates]
    move = np.zeros(len(candidates), dtype=bool)
    width = float(p["duct_min_width_m"])
    cell = float(p["shape_cell_m"])
    guard = bool(p.get("terminal_guard", True))
    terminal_ids = [k for k in ctx.cids(p.get("terminal_classes") or []) if k not in lamp_ids] if guard else []
    fixture_ids = terminal_ids + ([] if lamps_to_ceiling or not guard else lamp_ids)
    labelled = _terminal_instance_points(ctx, candidates, p.get("terminal_labels") or [])
    stats.update(terminals_kept=0, terminal_points_kept=0, terminal_instance_points_kept=0)
    for c in attached:
        rows = order[bounds[c]:bounds[c + 1]]
        members = cls[rows]
        n = len(rows)
        lamp = np.isin(members, lamp_ids)
        core = np.ones(n, dtype=bool) if lamps_to_ceiling else ~lamp
        if not core.any():
            continue  # a lamp on its own (variant B)
        if np.isin(members[core], always_ids).sum() / core.sum() < always_share:
            thickness, _ = strip_shape(xyz[candidates[rows], :2], cell)
            if thickness < width:
                stats["thin_runs"] += 1
                stats["thin_run_points"] += n
                continue
        stats["installation"] += 1
        chosen = np.ones(n, dtype=bool)
        if not lamps_to_ceiling and lamp.sum() / n >= share:
            chosen &= ~lamp
        for k in minority_ids:
            if (members == k).sum() / n >= share:
                chosen &= members != k
        if fixture_ids:
            local = xyz[candidates[rows]]
            keep, kept_clusters = _terminal_rows(local, np.isin(members, terminal_ids), p, cell, float(p["terminal_max_m"]))
            if not lamps_to_ceiling:  # (fixture_ids is empty without the guard)
                lamp_keep, lamp_clusters = _terminal_rows(local, lamp, p, cell, np.inf)
                keep |= lamp_keep
                kept_clusters += lamp_clusters
            by_instance = labelled[rows] & np.isin(members, fixture_ids)
            stats["terminals_kept"] += kept_clusters
            stats["terminal_points_kept"] += int((chosen & (keep | by_instance)).sum())
            stats["terminal_instance_points_kept"] += int((chosen & by_instance & ~keep).sum())
            chosen &= ~(keep | by_instance)
        move[rows[chosen]] = True
    moved = np.zeros(ctx.N, dtype=bool)
    moved[candidates[move]] = True
    stats["to_ceiling"] = int(moved.sum())
    stats["to_ceiling_by_class"] = ctx.counts(ctx.labels, moved, 10)
    labels[moved] = ceiling
    return StepResult(labels=labels, stats=stats)
