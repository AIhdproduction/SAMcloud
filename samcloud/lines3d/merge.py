# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Join collinear 3D fragments of one edge after refinement.

Fragments are paired through a k-d tree on points sampled along the lines (no all-pairs loop). A pair joins when
the directions differ by at most ``max_angle_deg``, all end points of each lie within the perpendicular tolerance
of the other's line (``max_perp_m`` in metres, at least 0.3 % of the viewing distance) and the gap along the line
is at most ``max_gap_m``. Every joined group is refitted on the union of its observations; the merge is accepted
only when at least ``min_inlier_share`` of those observations remain inliers and the result still has
``min_views`` images, otherwise the fragments stay as they were.
"""

from __future__ import annotations

import math

import numpy as np

from samcloud.lines3d.tracks import Lines, Observations, fit_and_verify
from samcloud.lines3d.triangulate import CameraArrays


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def merge_pairs(
    endpoints: np.ndarray, depth: np.ndarray, settings: dict, units: float
) -> np.ndarray:
    """Candidate pairs (k, 2) of collinear fragments that satisfy the geometric merge rules."""
    from scipy.spatial import cKDTree

    n = len(endpoints)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    gap = float(settings.get("max_gap_m", 0.2)) * units
    perp_tol = np.maximum(
        float(settings.get("max_perp_m", 0.03)) * units,
        0.003 * np.nan_to_num(depth, nan=0.0),
    )
    vec = endpoints[:, 1] - endpoints[:, 0]
    length = np.linalg.norm(vec, axis=1)
    direction = _unit(vec)
    step = max(gap, 0.25 * units, 1e-9)
    counts = np.maximum(np.ceil(length / step).astype(np.int64), 1) + 1
    owner = np.repeat(np.arange(n), counts)
    fraction = np.concatenate([np.linspace(0.0, 1.0, c) for c in counts])
    samples = endpoints[owner, 0] + fraction[:, None] * vec[owner]
    radius = 0.5 * step + gap + float(perp_tol.max())
    pairs = cKDTree(samples).query_pairs(radius, output_type="ndarray")
    if not len(pairs):
        return np.zeros((0, 2), dtype=np.int64)
    a, b = owner[pairs[:, 0]], owner[pairs[:, 1]]
    keep = a != b
    pairs = np.unique(
        np.stack([np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])], axis=1),
        axis=0,
    )
    if not len(pairs):
        return pairs
    a, b = pairs[:, 0], pairs[:, 1]
    ok = np.abs(np.einsum("ij,ij->i", direction[a], direction[b])) >= math.cos(
        math.radians(float(settings.get("max_angle_deg", 2.0)))
    )
    tol = np.maximum(perp_tol[a], perp_tol[b])

    def offsets(i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = endpoints[j] - endpoints[i, 0][:, None, :]
        along = np.einsum("nkc,nc->nk", rel, direction[i])
        perp = np.linalg.norm(
            rel - along[..., None] * direction[i][:, None, :], axis=-1
        ).max(axis=1)
        gap_along = np.maximum(
            np.maximum(along.min(axis=1) - length[i], -along.max(axis=1)), 0.0
        )
        return perp, gap_along

    perp_ab, gap_ab = offsets(a, b)
    perp_ba, _ = offsets(b, a)
    ok &= (perp_ab <= tol) & (perp_ba <= tol) & (gap_ab <= gap)
    return pairs[ok]


def merge_lines(
    lines: Lines, cams: CameraArrays, settings: dict, units: float
) -> tuple[Lines, dict]:
    """Merge collinear fragments (see module docstring); returns the new lines and counts."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    merge = settings["merge"]
    stats = {"groups": 0, "accepted": 0, "fragments_joined": 0}
    n = len(lines)
    if not merge.get("enabled", True) or n < 2:
        return lines, stats
    pairs = merge_pairs(lines.endpoints, lines.depth, merge, units)
    if not len(pairs):
        return lines, stats
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    grouped = np.nonzero(sizes[labels] > 1)[0]
    if not len(grouped):
        return lines, stats
    group_ids, group_of_line = np.unique(labels[grouped], return_inverse=True)
    stats["groups"] = int(len(group_ids))
    remap = np.full(n, -1, dtype=np.int64)
    remap[grouped] = group_of_line
    length = np.linalg.norm(lines.endpoints[:, 1] - lines.endpoints[:, 0], axis=1)
    # initial line per group: the longest fragment, extended over all fragments
    best = np.full(len(group_ids), -1, dtype=np.int64)
    for line_index in grouped[np.argsort(-length[grouped], kind="stable")]:
        g = remap[line_index]
        if best[g] < 0:
            best[g] = line_index
    point = lines.point[best].copy()
    direction = lines.direction[best].copy()
    mask = remap[lines.obs.track] >= 0
    sub = lines.obs.subset(mask)
    obs = Observations(remap[sub.track], sub.view, sub.seg, sub.pts)
    pairs_unique = np.unique(
        np.stack([obs.track, obs.seg], axis=1), axis=0, return_index=True
    )[1]
    obs = obs.subset(np.sort(pairs_unique))
    total = np.bincount(obs.track, minlength=len(group_ids))
    merged = fit_and_verify(point, direction, obs, cams, settings)
    if not len(merged):
        return lines, stats
    kept_group = merged.source
    inliers = np.bincount(merged.obs.track, minlength=len(merged))
    share = inliers / np.maximum(total[np.maximum(kept_group, 0)], 1)
    accept = (kept_group >= 0) & (share >= float(merge.get("min_inlier_share", 0.8)))
    accepted_groups = set(kept_group[accept].tolist())
    stats["accepted"] = int(len(accepted_groups))
    replaced = (
        np.array([remap[i] in accepted_groups for i in range(n)])
        if n
        else np.zeros(0, bool)
    )
    stats["fragments_joined"] = int(replaced.sum())
    untouched = lines.subset(~replaced)
    joined = merged.subset(accept)
    return concat_lines([untouched, joined]), stats


def concat_lines(parts: list[Lines]) -> Lines:
    parts = [p for p in parts if p is not None]
    offset = 0
    tracks = []
    for p in parts:
        tracks.append(p.obs.track + offset)
        offset += len(p)
    obs = Observations(
        np.concatenate(tracks) if tracks else np.zeros(0, np.int64),
        np.concatenate([p.obs.view for p in parts]) if parts else np.zeros(0, np.int64),
        np.concatenate([p.obs.seg for p in parts]) if parts else np.zeros(0, np.int64),
        np.concatenate([p.obs.pts for p in parts]) if parts else np.zeros((0, 2, 2)),
    )
    kind = (
        np.concatenate([p.kind for p in parts])
        if parts and all(p.kind is not None for p in parts)
        else None
    )
    kind_share = (
        np.concatenate([p.kind_share for p in parts])
        if parts and all(p.kind_share is not None for p in parts)
        else None
    )
    return Lines(
        np.concatenate([p.point for p in parts]),
        np.concatenate([p.direction for p in parts]),
        np.concatenate([p.endpoints for p in parts]),
        np.concatenate([p.n_views for p in parts]),
        np.concatenate([p.reproj_px for p in parts]),
        np.concatenate([p.depth for p in parts]),
        obs,
        np.arange(offset, dtype=np.int64),
        None,
        np.concatenate(
            [p.sigma if p.sigma is not None else np.full(len(p), np.nan) for p in parts]
        ),
        kind,
        kind_share,
    )
