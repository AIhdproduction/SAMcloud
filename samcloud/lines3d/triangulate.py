# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Two-view line hypotheses and their multi-view agreement (own implementation, no third-party matcher).

For a 2D segment ``s`` of image ``i`` and a partner image ``j``:

1. The depth prior of ``s`` (depth maps or the classified cloud, see :func:`depth_ranges`) bounds where its end
   points can lie on their viewing rays; projected into ``j`` this gives a small search box. Only segments ``t`` of
   ``j`` whose bounding box meets it are tested (vectorised box test per image pair, no global search).
2. The end point rays of ``s`` are intersected with the viewing plane of ``t`` (plane through the centre of ``j``
   and ``t``). The pair is kept when both depths lie in the prior, the two viewing planes are not nearly parallel
   (``min_plane_angle_deg``, degenerate along epipolar lines) and ``t`` overlaps the projected 3D segment.
3. All hypotheses of one ``s`` (from all partner images) are compared pairwise: hypothesis ``a`` agrees with ``b``
   when ``a``'s 3D segment projected into ``b``'s image lies on ``b``'s segment (``tol_px``, ``tol_angle_deg``).
   The hypothesis with the most distinct agreeing images wins; it becomes a track candidate when it is seen in
   at least ``min_views`` images (``i``, its own partner and the agreeing ones).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from samcloud.lines3d.cameras import View

NEAR = 1e-3


@dataclass
class ImageSegments:
    """Segments of one view plus their viewing rays and plane normals (world frame)."""

    view_index: int
    view: View
    segments: np.ndarray  # (n, 4) float64
    ray1: np.ndarray  # (n, 3) world direction at camera depth 1
    ray2: np.ndarray
    normal: np.ndarray  # (n, 3) unit normal of the viewing plane
    length: np.ndarray  # (n,) px
    bbox: np.ndarray  # (n, 4) x0, y0, x1, y1
    kind: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )  # (n,) boundary kind

    @classmethod
    def build(
        cls,
        view_index: int,
        view: View,
        segments: np.ndarray,
        kind: np.ndarray | None = None,
    ) -> "ImageSegments":
        segments = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
        if kind is None:
            kind = np.full(len(segments), -1, dtype=np.int64)
        else:
            kind = np.asarray(kind, dtype=np.int64).reshape(-1)
            if len(kind) != len(segments):
                raise ValueError(
                    f"kind has {len(kind)} entries for {len(segments)} segments"
                )
        ray1 = view.rays(segments[:, 0:2])
        ray2 = view.rays(segments[:, 2:4])
        normal = np.cross(ray1, ray2)
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
        length = np.hypot(
            segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]
        )
        bbox = np.stack(
            [
                np.minimum(segments[:, 0], segments[:, 2]),
                np.minimum(segments[:, 1], segments[:, 3]),
                np.maximum(segments[:, 0], segments[:, 2]),
                np.maximum(segments[:, 1], segments[:, 3]),
            ],
            axis=1,
        )
        return cls(view_index, view, segments, ray1, ray2, normal, length, bbox, kind)

    def __len__(self) -> int:
        return len(self.segments)


def depth_ranges(
    seg: ImageSegments,
    depth: np.ndarray | None,
    settings: dict,
    fallback: tuple[float, float] | None,
) -> np.ndarray:
    """Per-segment depth interval (n, 2) from a depth raster (depth map or cloud z-buffer, 0/inf = none).

    Depths are sampled along the segment and 3 px to both sides (edges separate two surfaces); the range is
    ``[margin_low * min, margin_high * max]``. Segments without samples get the image's range (``fallback``).
    """
    n = len(seg)
    result = np.full((n, 2), np.nan)
    if n == 0:
        return result
    view = seg.view
    if depth is not None and depth.size:
        h, w = depth.shape
        sx, sy = w / float(view.width), h / float(view.height)
        fractions = np.linspace(0.05, 0.95, 7)
        offsets = np.array([-3.0, 0.0, 3.0])
        p1, p2 = seg.segments[:, 0:2], seg.segments[:, 2:4]
        direction = (p2 - p1) / np.maximum(seg.length, 1e-9)[:, None]
        normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
        points = (
            p1[:, None, None, :]
            + fractions[None, :, None, None] * (p2 - p1)[:, None, None, :]
            + offsets[None, None, :, None] * normal[:, None, None, :]
        )  # (n, 7, 3, 2)
        px = np.clip(
            np.round((points[..., 0] + 0.5) * sx - 0.5).astype(np.int64), 0, w - 1
        )
        py = np.clip(
            np.round((points[..., 1] + 0.5) * sy - 0.5).astype(np.int64), 0, h - 1
        )
        values = depth[py, px].reshape(n, -1).astype(np.float64)
        values[~np.isfinite(values) | (values <= 0)] = np.nan
        has = np.isfinite(values).any(axis=1)
        if has.any():
            low = np.nanmin(values[has], axis=1)
            high = np.nanmax(values[has], axis=1)
            result[has, 0] = float(settings.get("margin_low", 0.8)) * low
            result[has, 1] = float(settings.get("margin_high", 1.25)) * high
    if fallback is not None:
        missing = ~np.isfinite(result[:, 0])
        result[missing, 0] = fallback[0]
        result[missing, 1] = fallback[1]
    return result


def image_depth_fallback(
    depth: np.ndarray | None, settings: dict, default: tuple[float, float] | None
) -> tuple[float, float] | None:
    """Depth range of a whole image (2nd..98th percentile with the global margins) or ``default``."""
    if depth is not None and depth.size:
        values = depth[np.isfinite(depth) & (depth > 0)]
        if values.size >= 50:
            low, high = np.percentile(values, [2, 98])
            return (
                float(settings.get("global_margin_low", 0.6)) * float(low),
                float(settings.get("global_margin_high", 1.6)) * float(high),
            )
    return default


def pair_hypotheses(
    a: ImageSegments,
    b: ImageSegments,
    prior: np.ndarray,
    settings: dict,
    prior_b: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Hypotheses for segments of ``a`` triangulated against segments of ``b`` (see module docstring).

    With ``prior_b`` (depth intervals of ``b``'s segments) the partner must agree too: the rays through ``t``'s end
    points meet the viewing plane of ``s`` inside ``t``'s depth interval.

    Returns arrays ``s`` (segment of a), ``t`` (segment of b), ``X`` (k, 2, 3) 3D end points on the rays of
    ``s`` and ``lam`` (k, 2) their depths in ``a``.
    """
    empty = {
        "s": np.zeros(0, np.int64),
        "t": np.zeros(0, np.int64),
        "X": np.zeros((0, 2, 3)),
        "lam": np.zeros((0, 2)),
    }
    if not len(a) or not len(b):
        return empty
    va, vb = a.view, b.view
    ca, cb = va.center, vb.center
    lo, hi = prior[:, 0], prior[:, 1]
    usable = np.isfinite(lo) & np.isfinite(hi) & (hi > lo) & (hi > 0)
    if not usable.any():
        return empty
    lo = np.maximum(lo, NEAR)
    corners = ca + np.stack(
        [
            lo[:, None] * a.ray1,
            hi[:, None] * a.ray1,
            lo[:, None] * a.ray2,
            hi[:, None] * a.ray2,
        ],
        axis=1,
    )
    uv, z = vb.project(corners.reshape(-1, 3), NEAR)
    uv = uv.reshape(-1, 4, 2)
    valid = z.reshape(-1, 4) > NEAR
    usable &= valid.sum(axis=1) >= 2
    margin = 4.0
    with np.errstate(invalid="ignore"):
        bx0 = np.nanmin(np.where(valid, uv[..., 0], np.nan), axis=1) - margin
        bx1 = np.nanmax(np.where(valid, uv[..., 0], np.nan), axis=1) + margin
        by0 = np.nanmin(np.where(valid, uv[..., 1], np.nan), axis=1) - margin
        by1 = np.nanmax(np.where(valid, uv[..., 1], np.nan), axis=1) + margin
    usable &= (
        np.isfinite(bx0)
        & (bx1 >= 0)
        & (by1 >= 0)
        & (bx0 <= vb.width)
        & (by0 <= vb.height)
    )
    rows = np.nonzero(usable)[0]
    if not len(rows):
        return empty
    tb = b.bbox
    s_list, t_list = [], []
    chunk = max(1, int(4_000_000 // max(len(b), 1)))
    for start in range(0, len(rows), chunk):
        r = rows[start : start + chunk]
        overlap = (
            (bx0[r, None] <= tb[None, :, 2])
            & (bx1[r, None] >= tb[None, :, 0])
            & (by0[r, None] <= tb[None, :, 3])
            & (by1[r, None] >= tb[None, :, 1])
        )
        si, ti = np.nonzero(overlap)
        s_list.append(r[si])
        t_list.append(ti)
    s = np.concatenate(s_list)
    t = np.concatenate(t_list)
    if not len(s):
        return empty
    nt = b.normal[t]
    d1, d2 = a.ray1[s], a.ray2[s]
    numerator = nt @ (cb - ca)
    den1 = np.einsum("ij,ij->i", nt, d1)
    den2 = np.einsum("ij,ij->i", nt, d2)
    eps = 1e-9
    ok = (np.abs(den1) > eps) & (np.abs(den2) > eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam1 = np.where(ok, numerator / np.where(ok, den1, 1.0), np.nan)
        lam2 = np.where(ok, numerator / np.where(ok, den2, 1.0), np.nan)
    ok &= (lam1 >= lo[s]) & (lam1 <= hi[s]) & (lam2 >= lo[s]) & (lam2 <= hi[s])
    if prior_b is not None:
        ns = a.normal[s]
        back = np.einsum("ij,j->i", ns, ca - cb)
        e1 = np.einsum("ij,ij->i", ns, b.ray1[t])
        e2 = np.einsum("ij,ij->i", ns, b.ray2[t])
        with np.errstate(divide="ignore", invalid="ignore"):
            mu1 = back / np.where(np.abs(e1) > eps, e1, np.nan)
            mu2 = back / np.where(np.abs(e2) > eps, e2, np.nan)
        lo_b, hi_b = prior_b[t, 0], prior_b[t, 1]
        known = np.isfinite(lo_b) & np.isfinite(hi_b)
        with np.errstate(invalid="ignore"):
            inside = (mu1 >= lo_b) & (mu1 <= hi_b) & (mu2 >= lo_b) & (mu2 <= hi_b)
        ok &= ~known | inside
    sin_min = math.sin(math.radians(float(settings.get("min_plane_angle_deg", 2.0))))
    ok &= np.linalg.norm(np.cross(a.normal[s], nt), axis=1) >= sin_min
    idx = np.nonzero(ok)[0]
    if not len(idx):
        return empty
    s, t, lam1, lam2 = s[idx], t[idx], lam1[idx], lam2[idx]
    x1 = ca + lam1[:, None] * a.ray1[s]
    x2 = ca + lam2[:, None] * a.ray2[s]
    q1, z1 = vb.project(x1, NEAR)
    q2, z2 = vb.project(x2, NEAR)
    ok = (z1 > NEAR) & (z2 > NEAR)
    dq = q2 - q1
    span = np.linalg.norm(dq, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = dq / span[:, None]
    seg_t = b.segments[t]
    tau1 = np.einsum("ij,ij->i", seg_t[:, 0:2] - q1, u)
    tau2 = np.einsum("ij,ij->i", seg_t[:, 2:4] - q1, u)
    overlap = np.minimum(span, np.maximum(tau1, tau2)) - np.maximum(
        0.0, np.minimum(tau1, tau2)
    )
    shorter = np.minimum(span, b.length[t])
    min_px = float(settings.get("min_overlap_px", 10.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        ok &= (
            (span >= min_px)
            & (overlap >= min_px)
            & (overlap >= float(settings.get("min_overlap_ratio", 0.4)) * shorter)
        )
    idx = np.nonzero(ok)[0]
    if not len(idx):
        return empty
    s, t, lam1, lam2, x1, x2 = s[idx], t[idx], lam1[idx], lam2[idx], x1[idx], x2[idx]
    cap = int(settings.get("max_candidates_per_view", 6) or 0)
    mid = np.sqrt(np.maximum(lo[s] * hi[s], 1e-12))
    badness = np.abs(np.log(np.maximum(0.5 * (lam1 + lam2), 1e-12) / mid))
    pair_cap = int(settings.get("max_hypotheses_per_pair", 0) or 0)
    if (
        pair_cap > 0 and len(s) > pair_cap
    ):  # bounded work per image pair: keep the ones closest to the prior
        keep = np.sort(np.argpartition(badness, pair_cap)[:pair_cap])
        s, t, lam1, lam2, x1, x2, badness = (
            s[keep],
            t[keep],
            lam1[keep],
            lam2[keep],
            x1[keep],
            x2[keep],
            badness[keep],
        )
    if cap > 0 and len(s):
        order = np.lexsort((badness, s))
        s_sorted = s[order]
        first = np.searchsorted(s_sorted, s_sorted, side="left")
        rank = np.arange(len(order)) - first
        keep = order[rank < cap]
        s, t, lam1, lam2, x1, x2 = (
            s[keep],
            t[keep],
            lam1[keep],
            lam2[keep],
            x1[keep],
            x2[keep],
        )
    return {
        "s": s,
        "t": t,
        "X": np.stack([x1, x2], axis=1),
        "lam": np.stack([lam1, lam2], axis=1),
    }


@dataclass
class CameraArrays:
    """Poses and intrinsics of all views as arrays (for batched projection)."""

    R: np.ndarray  # (V, 3, 3)
    t: np.ndarray  # (V, 3)
    f: np.ndarray  # (V, 4) fx, fy, cx, cy
    C: np.ndarray  # (V, 3)

    @classmethod
    def build(cls, views: list[View]) -> "CameraArrays":
        return cls(
            np.array([v.rotation for v in views]).reshape(-1, 3, 3),
            np.array([v.translation for v in views]).reshape(-1, 3),
            np.array(
                [[v.fx, v.fy, v.cx, v.cy] for v in views], dtype=np.float64
            ).reshape(-1, 4),
            np.array([v.center for v in views]).reshape(-1, 3),
        )


def agree_hypotheses(
    s: np.ndarray,
    view: np.ndarray,
    tseg: np.ndarray,
    X: np.ndarray,
    cams: CameraArrays,
    settings: dict,
    min_views: int,
    max_per_segment: int,
) -> list[tuple[int, int, np.ndarray, np.ndarray, float]]:
    """Pick the best hypothesis per segment by multi-view agreement.

    ``s``, ``view``, ``tseg`` (partner segment end points), ``X`` describe the hypotheses of one reference image.
    Returns ``(segment, winner index, agreeing hypothesis indices, distinct agreeing views, mean error px)`` for
    segments whose winner is seen in at least ``min_views`` images (reference + partner + agreeing views).
    """
    results: list[tuple[int, int, np.ndarray, np.ndarray, float]] = []
    if not len(s):
        return results
    tol_px = float(settings.get("tol_px", 3.0))
    cos_tol = math.cos(math.radians(float(settings.get("tol_angle_deg", 5.0))))
    min_overlap = float(settings.get("min_overlap_ratio", 0.3))
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    sizes = np.minimum(ends - starts, max_per_segment)
    groups = np.nonzero(sizes >= (2 if min_views >= 3 else 1))[0]
    if min_views <= 2:
        for g in groups:
            members = order[starts[g] : starts[g] + sizes[g]]
            results.append(
                (
                    int(s_sorted[starts[g]]),
                    int(members[0]),
                    np.zeros(0, np.int64),
                    np.zeros(0, np.int64),
                    0.0,
                )
            )
        return results
    groups = groups[
        np.argsort(-sizes[groups], kind="stable")
    ]  # largest first: the chunk's first sets the padding
    budget = 250_000
    position = 0
    while position < len(groups):
        width = int(sizes[groups[position]])
        count = max(1, budget // max(width * width, 1))
        chunk = groups[position : position + count]
        position += len(chunk)
        index = np.full((len(chunk), width), -1, dtype=np.int64)
        for row, g in enumerate(chunk):
            index[row, : sizes[g]] = order[starts[g] : starts[g] + sizes[g]]
        present = index >= 0
        safe = np.where(present, index, 0)
        xa = X[safe]  # (G, M, 2, 3)
        vb = view[safe]  # (G, M)
        tb = tseg[safe]  # (G, M, 4)
        R = cams.R[vb]  # (G, M, 3, 3)
        T = cams.t[vb]
        F = cams.f[vb]
        P = (
            np.einsum("gakc,gbdc->gabkd", xa, R) + T[:, None, :, None, :]
        )  # (G, Ma, Mb, 2, 3)
        z = P[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = F[:, None, :, None, 0] * P[..., 0] / z + F[:, None, :, None, 2]
            v = F[:, None, :, None, 1] * P[..., 1] / z + F[:, None, :, None, 3]
            e = np.stack(
                [u[..., 1] - u[..., 0], v[..., 1] - v[..., 0]], axis=-1
            )  # (G, Ma, Mb, 2)
            elen = np.linalg.norm(e, axis=-1)
            eh = e / elen[..., None]
            normal = np.stack([-eh[..., 1], eh[..., 0]], axis=-1)
            origin = np.stack([u[..., 0], v[..., 0]], axis=-1)
            ends_b = tb.reshape(tb.shape[0], 1, width, 2, 2)  # (G, 1, Mb, 2, 2)
            rel = ends_b - origin[..., None, :]  # (G, Ma, Mb, 2, 2)
            perp = np.abs(np.einsum("gabkc,gabc->gabk", rel, normal))
            dir_b = tb[..., 2:4] - tb[..., 0:2]
            dir_b = dir_b / np.maximum(np.linalg.norm(dir_b, axis=-1), 1e-9)[..., None]
            cosang = np.abs(np.einsum("gabc,gbc->gab", eh, dir_b))
            along = np.einsum(
                "gabkc,gabc->gabk", rel, eh
            )  # t_b end points along X_a's image
            len_b = np.linalg.norm(tb[..., 2:4] - tb[..., 0:2], axis=-1)[:, None, :]
            covered = np.minimum(elen, along.max(axis=-1)) - np.maximum(
                0.0, along.min(axis=-1)
            )
            overlap_ok = covered >= min_overlap * np.minimum(elen, len_b)
            agree = (
                (z > NEAR).all(axis=-1)
                & (elen > 2.0)
                & (perp.max(axis=-1) <= tol_px)
                & (cosang >= cos_tol)
                & overlap_ok
                & present[:, :, None]
                & present[:, None, :]
                & (vb[:, :, None] != vb[:, None, :])
            )
        err = np.where(agree, perp.mean(axis=-1), 0.0)
        views_of_b = np.where(agree, vb[:, None, :], -1)
        views_sorted = np.sort(views_of_b, axis=-1)
        first = views_sorted[..., :1] >= 0
        distinct = first[..., 0].astype(np.int64) + np.sum(
            (views_sorted[..., 1:] != views_sorted[..., :-1])
            & (views_sorted[..., 1:] >= 0),
            axis=-1,
        )
        n_views = np.where(present, 2 + distinct, 0)
        n_agree = agree.sum(axis=-1)
        mean_err = np.where(
            n_agree > 0, err.sum(axis=-1) / np.maximum(n_agree, 1), np.inf
        )
        score = n_views * 1000.0 - np.minimum(mean_err, 999.0)
        best = np.argmax(np.where(present, score, -np.inf), axis=1)
        rows = np.arange(len(chunk))
        best_views = n_views[rows, best]
        for row in np.nonzero(best_views >= min_views)[0]:
            a = best[row]
            members = index[row]
            agreeing = members[agree[row, a]]
            distinct_views = np.unique(vb[row][agree[row, a]])
            results.append(
                (
                    int(s[members[a]]),
                    int(members[a]),
                    agreeing,
                    distinct_views,
                    float(mean_err[row, a]),
                )
            )
    return results
