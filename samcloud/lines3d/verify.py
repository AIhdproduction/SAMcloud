# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Re-association and visibility check of refined 3D lines.

Every refined line is projected into its supporting views and their partner views. A view *expects* the line when
the projection lies in front of the camera, inside the image, at least ``min_length_px`` long and (when a depth
raster is available) not hidden behind a nearer surface. In each expecting view the 2D segments that lie on the
projection (both end points within ``tol_px``, direction within ``tol_angle_deg``, overlapping) become additional
observations; the lines are refitted and verified again. The share ``n_views / n_expected`` is kept as a
confidence measure: a line that many views should see but only three support is likely an accidental match.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from samcloud.lines3d.tracks import Lines, Observations, fit_and_verify
from samcloud.lines3d.triangulate import CameraArrays, ImageSegments

NEAR = 1e-3


def downsample_depth(depth: np.ndarray | None, max_side: int = 320) -> np.ndarray | None:
    """Nearest-surface (minimum) pooled copy of a depth raster for occlusion tests (0 = unknown)."""
    if depth is None or not depth.size:
        return None
    h, w = depth.shape
    factor = max(1, int(math.ceil(max(h, w) / float(max_side))))
    hh, ww = h // factor, w // factor
    if hh < 1 or ww < 1:
        return None
    block = depth[:hh * factor, :ww * factor].astype(np.float32).reshape(hh, factor, ww, factor)
    block = np.where(block > 0, block, np.inf)
    pooled = block.min(axis=(1, 3))
    return np.where(np.isfinite(pooled), pooled, 0.0).astype(np.float32)


def candidate_pairs(lines: Lines, neighbours: list[list[int]], n_views: int) -> tuple[np.ndarray, np.ndarray]:
    """(line, view) pairs: each line with its supporting views and all their partner views."""
    width = max((len(n) for n in neighbours), default=0)
    table = np.full((n_views, width + 1), -1, dtype=np.int64)
    for v, partners in enumerate(neighbours):
        table[v, 0] = v
        table[v, 1:1 + len(partners)] = partners
    supported = np.unique(np.stack([lines.obs.track, lines.obs.view], axis=1), axis=0)
    expanded_line = np.repeat(supported[:, 0], table.shape[1])
    expanded_view = table[supported[:, 1]].ravel()
    keep = expanded_view >= 0
    pairs = np.unique(np.stack([expanded_line[keep], expanded_view[keep]], axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


def reassociate(lines: Lines, image_segs: list[ImageSegments], offsets: np.ndarray, cams: CameraArrays,
                neighbours: list[list[int]], settings: dict, occlusion: Callable[[int], np.ndarray | None] | None = None) -> tuple[Lines, np.ndarray, dict]:
    """Add supporting segments from expecting views, refit and verify; returns lines, ``n_expected`` per line and
    counts."""
    verify = settings["verify"]
    tol_px = float(verify.get("tol_px", 2.0))
    cos_tol = math.cos(math.radians(float(verify.get("tol_angle_deg", 3.0))))
    min_len = float(settings["detector"].get("min_length_px", 20.0))
    stats = {"pairs": 0, "expected_pairs": 0, "added_observations": 0}
    n = len(lines)
    if n == 0:
        return lines, np.zeros(0, np.int64), stats
    line_idx, view_idx = candidate_pairs(lines, neighbours, len(image_segs))
    stats["pairs"] = int(len(line_idx))
    expected = np.zeros(len(line_idx), dtype=bool)
    new_track, new_seg = [], []
    fractions = np.linspace(0.1, 0.9, 5)
    order = np.argsort(view_idx, kind="stable")
    bounds = np.searchsorted(view_idx[order], np.arange(len(image_segs) + 1))
    for v in range(len(image_segs)):
        idx = order[bounds[v]:bounds[v + 1]]
        if not len(idx):
            continue
        seg = image_segs[v]
        view = seg.view
        ends = lines.endpoints[line_idx[idx]]                        # (k, 2, 3)
        uv, z = view.project(ends.reshape(-1, 3), NEAR)
        uv, z = uv.reshape(-1, 2, 2), z.reshape(-1, 2)
        front = (z > NEAR).all(axis=1)
        span = np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1)
        inside_pts = ((uv[..., 0] >= 0) & (uv[..., 0] < view.width) & (uv[..., 1] >= 0) & (uv[..., 1] < view.height))
        samples = ends[:, 0:1] + fractions[None, :, None] * (ends[:, 1:2] - ends[:, 0:1])   # (k, 5, 3)
        suv, sz = view.project(samples.reshape(-1, 3), NEAR)
        suv, sz = suv.reshape(-1, len(fractions), 2), sz.reshape(-1, len(fractions))
        in_image = (sz > NEAR) & (suv[..., 0] >= 0) & (suv[..., 0] < view.width) & (suv[..., 1] >= 0) & (suv[..., 1] < view.height)
        visible = in_image
        raster = occlusion(v) if occlusion is not None else None
        if raster is not None:
            rh, rw = raster.shape
            px = np.clip(((np.nan_to_num(suv[..., 0]) + 0.5) * rw / view.width).astype(np.int64), 0, rw - 1)
            py = np.clip(((np.nan_to_num(suv[..., 1]) + 0.5) * rh / view.height).astype(np.int64), 0, rh - 1)
            surface = raster[py, px]
            hidden = (surface > 0) & (surface < 0.93 * sz)
            visible = in_image & ~hidden
        ok = front & (span >= min_len) & (visible.mean(axis=1) >= 0.6) & (inside_pts.any(axis=1) | (in_image.mean(axis=1) >= 0.6))
        expected[idx] = ok
        if not ok.any() or not len(seg):
            continue
        rows = np.nonzero(ok)[0]
        a = uv[rows, 0]
        e = uv[rows, 1] - a
        elen = np.linalg.norm(e, axis=1)
        eh = e / np.maximum(elen, 1e-9)[:, None]
        normal = np.stack([-eh[:, 1], eh[:, 0]], axis=1)
        bx0 = np.minimum(uv[rows, 0, 0], uv[rows, 1, 0]) - tol_px
        bx1 = np.maximum(uv[rows, 0, 0], uv[rows, 1, 0]) + tol_px
        by0 = np.minimum(uv[rows, 0, 1], uv[rows, 1, 1]) - tol_px
        by1 = np.maximum(uv[rows, 0, 1], uv[rows, 1, 1]) + tol_px
        tb = seg.bbox
        r_parts, s_parts = [], []
        step = max(1, int(4_000_000 // max(len(seg), 1)))  # bounded memory: lines x segments in chunks
        for start in range(0, len(rows), step):
            sl = slice(start, start + step)
            hit = ((bx0[sl, None] <= tb[None, :, 2]) & (bx1[sl, None] >= tb[None, :, 0])
                   & (by0[sl, None] <= tb[None, :, 3]) & (by1[sl, None] >= tb[None, :, 1]))
            rr, ss = np.nonzero(hit)
            r_parts.append(rr + start)
            s_parts.append(ss)
        r, s = np.concatenate(r_parts), np.concatenate(s_parts)
        if not len(r):
            continue
        pts = seg.segments[s].reshape(-1, 2, 2)
        rel = pts - a[r][:, None, :]
        perp = np.abs(np.einsum("nkc,nc->nk", rel, normal[r])).max(axis=1)
        along = np.einsum("nkc,nc->nk", rel, eh[r])
        sdir = (pts[:, 1] - pts[:, 0]) / np.maximum(seg.length[s], 1e-9)[:, None]
        cosang = np.abs(np.einsum("nc,nc->n", sdir, eh[r]))
        covered = np.minimum(elen[r], along.max(axis=1)) - np.maximum(0.0, along.min(axis=1))
        good = (perp <= tol_px) & (cosang >= cos_tol) & (covered >= 0.5 * np.minimum(elen[r], seg.length[s]))
        if good.any():
            new_track.append(line_idx[idx][rows[r[good]]])
            new_seg.append(offsets[v] + s[good])
    stats["expected_pairs"] = int(expected.sum())
    n_expected = np.bincount(line_idx[expected], minlength=n).astype(np.int64)
    if new_track:
        add_track = np.concatenate(new_track)
        add_seg = np.concatenate(new_seg)
        seg_view = np.repeat(np.arange(len(image_segs)), [len(s) for s in image_segs])
        seg_pts = np.concatenate([s.segments for s in image_segs]).reshape(-1, 2, 2)
        track = np.concatenate([lines.obs.track, add_track])
        segs = np.concatenate([lines.obs.seg, add_seg])
        pairs, first = np.unique(np.stack([track, segs], axis=1), axis=0, return_index=True)
        stats["added_observations"] = int(len(pairs) - len(np.unique(np.stack([lines.obs.track, lines.obs.seg], axis=1), axis=0)))
        obs = Observations(pairs[:, 0], seg_view[pairs[:, 1]], pairs[:, 1], seg_pts[pairs[:, 1]])
        refit = fit_and_verify(lines.point, lines.direction, obs, cams, settings)
        return refit, n_expected[refit.source], stats
    return lines, n_expected, stats

