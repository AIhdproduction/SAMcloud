# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Remove ghost layers: weak copies of a surface stacked parallel to it (outdoor step 6).

On repetitive texture (roof tiles, corrugated sheets, paving) PatchMatch finds a
second, wrong depth that a few views agree on. Fusion keeps it, so a roof shows
as one dense layer plus thin parallel copies 0.2-1 m above or below it. The
copies carry few views each (2026-12-17, two drone projects: ghost layers 3-5
views per point, the real roof 10-20).

Per plane patch (``patch_m`` voxel, three grids shifted by a third of a patch so
that a layer pair split by voxel borders in one grid is whole in another):

1. the patch normal is the dominant normal of its planar quarter-size cells (a
   layer half a metre away cannot tilt it); the layer with the most view
   support along it (view-count weighted histogram) is the surface;
2. points ``>= max(min_gap_m, gap_sigmas * thickness)`` and ``<= max_gap_m`` off
   that plane are candidates;
3. a candidate is a ghost only when the surface lies under it in its own
   ``cell_m`` cell and in all eight neighbour cells (stacked inside the surface,
   not beside it: curbs, steps and roof edges stay), when its candidates in a
   ``spread_cell_m`` cell, side and offset slab form a sheet (at least three
   points spreading at least ``min_layer_width_m`` along both in-plane axes; a
   wall standing on the surface or a facade under an eave projects onto a line
   and stays), and when its layer has at most ``max_support_ratio`` of the
   surface's view support and a mean view count at most ``max_view_ratio`` of
   the surface's, and when it has the class family of the surface (a ghost copies
   the class too; a carport roof over the ground is a real second surface).

Only points are removed; nothing is moved, so no rule can add a layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "patch_m": 2.0,
    "min_points": 60,
    "bin_m": 0.02,
    "min_main_share": 0.4,      # the surface layer holds at least this share of the patch points
    "max_thickness_m": 0.06,    # robust sigma of the surface layer; thicker patches are no clean plane
    "min_gap_m": 0.12,
    "gap_sigmas": 4.0,
    "max_gap_m": 1.0,
    "cell_m": 0.15,
    "spread_cell_m": 0.5,
    "min_layer_width_m": 0.04,  # in-plane std (narrow axis) of a ghost sheet per spread cell; a wall is a line
    "max_support_ratio": 0.5,
    "max_view_ratio": 0.75,
    "exclude_classes": ["low vegetation", "tree", "tree trunk", "power line", "utility pole", "traffic sign",
                        "fence", "column", "beam", "steel structure", "vehicle", "construction machinery",
                        "canopy", "balcony", "carport", "pergola"],  # real second surfaces, when the class set has them
    # classes one surface can carry between them; a ghost keeps the family of the surface it copies
    "class_families": [["building", "window"], ["ground", "road", "sidewalk", "path", "curb", "manhole"]],
    "units_per_metre": 1.0,
}


def _group_pca(points: np.ndarray, group: np.ndarray, count: int, weights: np.ndarray):
    """Weighted centroid, unit normal (smallest eigenvector) and ascending eigenvalues per group."""
    total = np.bincount(group, weights=weights, minlength=count)
    safe = np.maximum(total, 1e-12)
    centroid = np.stack([np.bincount(group, weights=weights * points[:, k], minlength=count) for k in range(3)], 1) / safe[:, None]
    d = points - centroid[group]
    cov = np.zeros((count, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(group, weights=weights * d[:, i] * d[:, j], minlength=count) / safe
    values, vectors = np.linalg.eigh(cov)
    return centroid, vectors[:, :, 0], values


def _grouped_quantile(values: np.ndarray, group: np.ndarray, count: int, q: float) -> np.ndarray:
    out = np.full(count, np.nan)
    if len(values) == 0:
        return out
    order = np.lexsort((values, group))
    g, v = group[order], values[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    sizes = np.diff(np.r_[starts, len(g)])
    out[g[starts]] = v[starts + np.floor((sizes - 1) * q).astype(np.int64)]
    return out


def _keys(*columns: np.ndarray) -> np.ndarray:
    """One int64 key per row of small non-negative integer columns."""
    key = np.zeros(len(columns[0]), dtype=np.int64)
    for column in columns:
        column = np.asarray(column, dtype=np.int64)
        key = key * (int(column.max(initial=0)) + 3) + column
    return key


def _one_grid(points: np.ndarray, support: np.ndarray, settings: dict[str, Any], offset: float,
              family: np.ndarray | None = None) -> np.ndarray:
    unit = float(settings["units_per_metre"])
    patch, binw = float(settings["patch_m"]) * unit, float(settings["bin_m"]) * unit
    min_gap, max_gap = float(settings["min_gap_m"]) * unit, float(settings["max_gap_m"]) * unit
    ghost = np.zeros(len(points), dtype=bool)
    fine = np.floor((points - points.min(axis=0) + offset) / (patch / 4.0)).astype(np.int64)
    coarse = fine // 4
    _, group, counts = np.unique(_keys(coarse[:, 0], coarse[:, 1], coarse[:, 2]), return_inverse=True, return_counts=True)
    group = group.ravel()
    big = counts >= int(settings["min_points"])
    sel = np.flatnonzero(big[group])
    if len(sel) == 0:
        return ghost
    _, group = np.unique(group[sel], return_inverse=True)
    group = group.ravel()
    pts, sup, fine = points[sel], support[sel], fine[sel]
    fam = np.zeros(len(sel), dtype=np.int64) if family is None else np.asarray(family, dtype=np.int64)[sel]
    n = int(group.max()) + 1
    # 1. patch normal = dominant normal of its planar sub-cells (a layer half a metre away cannot tilt it)
    _, sub, sub_count = np.unique(_keys(fine[:, 0], fine[:, 1], fine[:, 2]), return_inverse=True, return_counts=True)
    sub = sub.ravel()
    m = len(sub_count)
    _, sub_normal, sub_values = _group_pca(pts, sub, m, np.ones(len(pts)))
    sub_planar = (sub_count >= 8) & (sub_values[:, 1] > 4.0 * np.maximum(sub_values[:, 0], 1e-12))
    sub_weight = np.bincount(sub, weights=sup, minlength=m) * sub_planar
    sub_patch = np.zeros(m, dtype=np.int64)
    sub_patch[sub] = group
    tensor = np.zeros((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            tensor[:, i, j] = tensor[:, j, i] = np.bincount(
                sub_patch, weights=sub_weight * sub_normal[:, i] * sub_normal[:, j], minlength=n)
    _, vectors = np.linalg.eigh(tensor)
    normal = vectors[:, :, 2]
    oriented = np.bincount(sub_patch, weights=sub_weight, minlength=n) > 0
    # 2. surface layer = view-weighted mode along that normal
    d = np.einsum("ij,ij->i", pts, normal[group])
    d -= (np.bincount(group, weights=d, minlength=n) / np.bincount(group, minlength=n))[group]
    half = int(np.ceil(np.sqrt(3.0) * patch / binw))
    b = np.clip(np.round(d / binw).astype(np.int64), -half, half) + half
    width = 2 * half + 1
    hist = np.bincount(group * width + b, weights=sup, minlength=n * width).reshape(n, width)
    smooth = hist.copy()
    smooth[:, 1:] += hist[:, :-1]
    smooth[:, :-1] += hist[:, 1:]
    mode = (smooth.argmax(axis=1) - half) * binw
    band = max(2.0 * binw, 0.5 * min_gap)
    near = np.abs(d - mode[group]) <= band
    offset_main = _grouped_quantile(d[near], group[near], n, 0.5)
    r = d - np.nan_to_num(offset_main)[group]
    centroid = np.stack([np.bincount(group, weights=pts[:, k], minlength=n) for k in range(3)], 1) / np.bincount(group, minlength=n)[:, None]
    near = np.abs(r) <= band
    sigma = 1.4826 * _grouped_quantile(np.abs(r[near]), group[near], n, 0.5)
    share = np.bincount(group, weights=near, minlength=n) / np.bincount(group, minlength=n)
    planar = oriented & (share >= float(settings["min_main_share"])) & (np.nan_to_num(sigma, nan=np.inf) <= float(settings["max_thickness_m"]) * unit)
    gap = np.maximum(min_gap, float(settings["gap_sigmas"]) * np.nan_to_num(sigma, nan=max_gap))
    main = planar[group] & (np.abs(r) < 0.5 * gap[group])
    cand = planar[group] & (np.abs(r) >= gap[group]) & (np.abs(r) <= max_gap)
    if not cand.any():
        return ghost
    # 3. in-plane cells: the surface must lie under the candidate and around it
    helper = np.where(np.abs(normal[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(normal, e1)
    rel = pts - centroid[group]
    uv = np.stack([np.einsum("ij,ij->i", rel, e1[group]), np.einsum("ij,ij->i", rel, e2[group])], 1)
    cell = float(settings["cell_m"]) * unit
    span = int(np.ceil(2.0 * np.sqrt(3.0) * patch / cell)) + 4  # a patch point lies within sqrt(3) * patch of its centroid
    ij = np.clip(np.floor(uv / cell).astype(np.int64) + span // 2, 0, span)

    def code(g, i, j):
        return (g * (span + 2) + i) * (span + 2) + j

    main_keys = np.unique(code(group[main], ij[main, 0] + 1, ij[main, 1] + 1))
    if len(main_keys) == 0:
        return ghost
    ci = np.flatnonzero(cand)
    stacked = np.ones(len(ci), dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            keys = code(group[ci], ij[ci, 0] + 1 + di, ij[ci, 1] + 1 + dj)
            pos = np.searchsorted(main_keys, keys)
            stacked &= (pos < len(main_keys)) & (main_keys[np.minimum(pos, len(main_keys) - 1)] == keys)
    ci = ci[stacked]
    if len(ci) == 0:
        return ghost
    # 4. a sheet parallel to the surface: per (spread cell, side, offset slab) the candidates spread in both in-plane
    #    directions; a wall or facade standing on (or under) the surface projects onto a line and stays
    side = (r[ci] > 0).astype(np.int64)
    scell = float(settings["spread_cell_m"]) * unit
    sij = np.floor(uv[ci] / scell).astype(np.int64)
    sij -= sij.min(axis=0)
    slab = np.floor(np.abs(r[ci]) / (2.0 * band)).astype(np.int64)
    _, sgroup = np.unique(_keys(group[ci], side, sij[:, 0], sij[:, 1], slab), return_inverse=True)
    sgroup = sgroup.ravel()
    k = int(sgroup.max()) + 1
    count = np.bincount(sgroup, minlength=k).astype(np.float64)
    mu = np.stack([np.bincount(sgroup, weights=uv[ci, a], minlength=k) for a in (0, 1)], 1) / count[:, None]
    du = uv[ci] - mu[sgroup]
    cuu, cvv, cuv = (np.bincount(sgroup, weights=x, minlength=k) / count
                     for x in (du[:, 0] ** 2, du[:, 1] ** 2, du[:, 0] * du[:, 1]))
    narrow = 0.5 * (cuu + cvv) - np.sqrt(0.25 * (cuu - cvv) ** 2 + cuv ** 2)  # smaller in-plane eigenvalue
    width = float(settings["min_layer_width_m"]) * unit
    sheet = (count >= 3) & (narrow >= width * width)
    ci = ci[sheet[sgroup]]
    if len(ci) == 0:
        return ghost
    # 5. weaker than the surface: view support of the layer (same patch and side, within the band of its offset)
    layer = group[ci] * 2 + (r[ci] > 0)
    layer_support, layer_count = _window_sums(layer, r[ci], sup[ci], band, max_gap)
    main_support = np.bincount(group[main], weights=sup[main], minlength=n)[group[ci]]
    main_count = np.bincount(group[main], minlength=n)[group[ci]]
    weak = layer_support <= float(settings["max_support_ratio"]) * main_support
    weak &= layer_support / np.maximum(layer_count, 1) <= float(settings["max_view_ratio"]) * main_support / np.maximum(main_count, 1)
    # 6. a ghost copies its surface, class included: a layer of another class family (a carport roof over the
    #    ground, a canopy over a road) is a real second surface and stays
    families = int(fam.max()) + 1
    votes = np.bincount(group[main] * families + fam[main], weights=sup[main], minlength=n * families)
    weak &= fam[ci] == votes.reshape(n, families).argmax(axis=1)[group[ci]]
    ghost[sel[ci[weak]]] = True
    return ghost


def _window_sums(groups: np.ndarray, values: np.ndarray, weights: np.ndarray, half_width: float, limit: float):
    """Per element: summed weights and count of the elements of its group whose value lies within +-half_width.

    ``values`` lie within +-limit, so ``group * scale + value`` keeps the groups apart in one sorted array.
    """
    scale = 4.0 * (limit + half_width) + 1.0
    key = groups.astype(np.float64) * scale + values
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    cumulative = np.r_[0.0, np.cumsum(np.asarray(weights, dtype=np.float64)[order])]
    lo = np.searchsorted(ordered, key - half_width, side="left")
    hi = np.searchsorted(ordered, key + half_width, side="right")
    return cumulative[hi] - cumulative[lo], hi - lo


def ghost_layer_mask(points: np.ndarray, view_count: np.ndarray | None = None, eligible: np.ndarray | None = None,
                     settings: dict[str, Any] | None = None, family: np.ndarray | None = None) -> np.ndarray:
    """True for points of weak layers stacked parallel to a stronger surface (see module doc).

    ``family`` (per point, small non-negative ints): a layer is removed only when it has the family of the surface
    under it; None = one family for all points."""
    settings = {**DEFAULTS, **(settings or {})}
    points = np.asarray(points, dtype=np.float64)
    ghost = np.zeros(len(points), dtype=bool)
    use = np.ones(len(points), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    index = np.flatnonzero(use)
    if len(index) < int(settings["min_points"]):
        return ghost
    support = np.ones(len(index)) if view_count is None else np.maximum(np.asarray(view_count, dtype=np.float64)[index], 1.0)
    patch = float(settings["patch_m"]) * float(settings["units_per_metre"])
    found = np.zeros(len(index), dtype=bool)
    for offset in (0.0, patch / 3.0, 2.0 * patch / 3.0):  # a layer pair split by voxel borders in one grid is whole in another
        found |= _one_grid(points[index], support, settings, offset, None if family is None else np.asarray(family)[index])
    ghost[index[found]] = True
    return ghost


def eligible_mask(labels: np.ndarray, class_names: list[str] | None, exclude: list[str]) -> np.ndarray:
    """Points of classes that form surfaces; ``labels`` are one-based ids into ``class_names`` (0 = unknown)."""
    labels = np.asarray(labels)
    if not class_names or not exclude:
        return np.ones(len(labels), dtype=bool)
    short = [str(name).split(",", 1)[0].strip().lower() for name in class_names]
    wanted = {str(name).strip().lower() for name in exclude}
    ids = [index + 1 for index, name in enumerate(short) if name in wanted]
    return ~np.isin(labels, ids)


def family_ids(labels: np.ndarray, class_names: list[str] | None, families: list[list[str]]) -> np.ndarray:
    """Class family per point: classes listed together in ``families`` share one id, every other class (and unknown)
    is its own family. ``labels`` are one-based ids into ``class_names``."""
    labels = np.asarray(labels, dtype=np.int64)
    lut = np.arange(max(int(labels.max(initial=0)), len(class_names or [])) + 1, dtype=np.int64)
    short = [str(name).split(",", 1)[0].strip().lower() for name in (class_names or [])]
    for members in families or []:
        ids = [short.index(str(name).strip().lower()) + 1 for name in members if str(name).strip().lower() in short]
        if ids:
            lut[ids] = ids[0]
    return lut[labels]


def clean_layers_classified_cloud(classified_ply: Path, settings: dict[str, Any] | None = None, *,
                                  scores_path: Path | None = None, class_names: list[str] | None = None,
                                  report_path: Path | None = None) -> dict[str, Any]:
    """Remove ghost layers from a classified cloud (and the rows of its score archive) in place."""
    from plyfile import PlyData, PlyElement

    from samcloud.engine.ply_io import read_vertex_array

    settings = {**DEFAULTS, **(settings or {})}
    if not bool(settings.get("enabled", True)):
        return {"enabled": False, "removed_points": 0}
    classified_ply = Path(classified_ply)
    vertex = read_vertex_array(classified_ply)
    points = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float64)
    arrays: dict[str, np.ndarray] | None = None
    view_count = None
    if scores_path is not None and Path(scores_path).is_file():
        with np.load(scores_path) as archive:
            arrays = {name: archive[name] for name in archive.files}
        if "view_count" in arrays and len(arrays["view_count"]) == len(points):
            view_count = arrays["view_count"]
    labels = vertex["scalar_class"] if "scalar_class" in (vertex.dtype.names or ()) else np.zeros(len(points), np.uint8)
    eligible = eligible_mask(labels, class_names, list(settings.get("exclude_classes") or []))
    family = family_ids(labels, class_names, list(settings.get("class_families") or []))
    if arrays is not None and any(len(values) != len(points) for values in arrays.values()):
        report = {"enabled": True, "removed_points": 0, "original_points": int(len(points)),
                  "skipped": "score archive rows do not match the classified cloud; nothing removed"}
        if report_path is not None:
            Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    remove = ghost_layer_mask(points, view_count, eligible, settings, family)
    report = {
        "enabled": True,
        "original_points": int(len(points)),
        "removed_points": int(np.count_nonzero(remove)),
        "removed_percent": round(100.0 * float(np.mean(remove)), 3) if len(points) else 0.0,
        "view_support": view_count is not None,
        "units_per_metre": float(settings["units_per_metre"]),
    }
    if np.any(remove):
        keep = ~remove
        kept = vertex[keep]
        del vertex
        PlyData([PlyElement.describe(kept, "vertex")], text=False).write(str(classified_ply))
        if arrays is not None:  # row counts checked above
            np.savez(scores_path, **{name: values[keep] for name, values in arrays.items()})
            report["scores_filtered"] = True
    if report_path is not None:
        Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
