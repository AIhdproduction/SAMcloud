# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Line tracks: join track candidates, refine each 3D line on all its 2D observations (poses fixed), verify.

* Candidates (one per winning 2D segment, see ``triangulate.agree_hypotheses``) that share a 2D observation and
  whose 3D lines agree (angle, distance) are joined (connected components of a sparse graph, linear in the
  number of observations).
* Each joined track is refined by robust Gauss-Newton / Levenberg-Marquardt on the perpendicular pixel distance
  of every observed segment end point to the projected 3D line (4 degrees of freedom per line: two for the
  point, two for the direction; all tracks are solved together as a block-diagonal system).
* Verification keeps observations with both end points within ``tol_px`` and the direction within
  ``tol_angle_deg``; a line needs ``min_views`` distinct images. Its end points are the part covered by at least
  ``min_extent_support`` observations (end point rays closest to the 3D line).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from samcloud.lines3d.boundaries import KIND_UNKNOWN
from samcloud.lines3d.triangulate import CameraArrays


@dataclass
class Observations:
    """Flat list of 2D observations: owning track, view, global segment id and segment end points (px)."""

    track: np.ndarray  # (O,)
    view: np.ndarray  # (O,)
    seg: np.ndarray  # (O,) global segment id
    pts: np.ndarray  # (O, 2, 2)

    def subset(self, mask: np.ndarray) -> "Observations":
        return Observations(
            self.track[mask], self.view[mask], self.seg[mask], self.pts[mask]
        )

    def __len__(self) -> int:
        return len(self.track)


@dataclass
class Lines:
    """Refined 3D lines with their verified observations."""

    point: np.ndarray  # (T, 3)
    direction: np.ndarray  # (T, 3) unit
    endpoints: np.ndarray  # (T, 2, 3)
    n_views: np.ndarray  # (T,)
    reproj_px: np.ndarray  # (T,) median over inlier observations
    depth: np.ndarray  # (T,) median camera distance
    obs: Observations  # inlier observations, track = index into these arrays
    source: np.ndarray | None = (
        None  # (T,) index of the input track each line was fitted from
    )
    n_expected: np.ndarray | None = (
        None  # (T,) views that should see the line (set by the run)
    )
    sigma: np.ndarray | None = None  # (T,) 1-sigma end point uncertainty (cloud units)
    kind: np.ndarray | None = (
        None  # (T,) boundary kind (see boundaries.KIND_*), set by the run
    )
    kind_share: np.ndarray | None = (
        None  # (T,) share of observations backing the kind, in [0, 1]
    )

    def __len__(self) -> int:
        return len(self.point)

    def subset(self, keep: np.ndarray) -> "Lines":
        keep = np.asarray(keep)
        index = np.nonzero(keep)[0] if keep.dtype == bool else keep
        remap = np.full(len(self.point), -1, dtype=np.int64)
        remap[index] = np.arange(len(index))
        mask = remap[self.obs.track] >= 0
        obs = self.obs.subset(mask)
        obs.track = remap[obs.track]
        return Lines(
            self.point[index],
            self.direction[index],
            self.endpoints[index],
            self.n_views[index],
            self.reproj_px[index],
            self.depth[index],
            obs,
            None if self.source is None else self.source[index],
            None if self.n_expected is None else self.n_expected[index],
            None if self.sigma is None else self.sigma[index],
            None if self.kind is None else self.kind[index],
            None if self.kind_share is None else self.kind_share[index],
        )


def line_kinds(
    obs: Observations, seg_kind: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Majority boundary kind per line and the share of its observations backing it.

    ``seg_kind`` is the per-2D-segment kind (global segment id); ``obs.seg`` indexes it.  Ties go to the
    smallest kind id (deterministic).  Lines without observations get ``(-1, 0.0)``.
    """
    kind = np.full(n, KIND_UNKNOWN, dtype=np.int64)
    share = np.zeros(n, dtype=np.float64)
    if n == 0 or not len(obs):
        return kind, share
    values = (
        np.asarray(seg_kind, dtype=np.int64).reshape(-1)[obs.seg] + 1
    )  # kind -1..6 -> code 0..7
    total = np.bincount(obs.track, minlength=n)
    if total.max(initial=0) <= 0:
        return kind, share
    width = 8
    counts = np.bincount(
        obs.track.astype(np.int64) * width + values, minlength=n * width
    ).reshape(n, width)
    has = total > 0
    rows = np.nonzero(has)[0]
    winners = np.argmax(counts[rows], axis=1)
    kind[rows] = winners - 1
    share[rows] = counts[rows, winners] / total[rows]
    return kind, share


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def _basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.where(
        np.abs(direction[:, 0:1]) < 0.9,
        np.array([[1.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0]]),
    )
    e1 = _normalize(np.cross(direction, helper))
    e2 = np.cross(direction, e1)
    return e1, e2


def line_residuals(
    point: np.ndarray, direction: np.ndarray, obs: Observations, cams: CameraArrays
) -> np.ndarray:
    """Signed perpendicular distances (O, 2) in px of each observation's end points to its projected line."""
    po = point[obs.track]
    do = direction[obs.track]
    R = cams.R[obs.view]
    f = cams.f[obs.view]
    pc = np.einsum("oij,oj->oi", R, po) + cams.t[obs.view]
    dc = np.einsum("oij,oj->oi", R, do)
    ln = np.cross(pc, dc)
    l0 = ln[:, 0] / f[:, 0]
    l1 = ln[:, 1] / f[:, 1]
    l2 = ln[:, 2] - f[:, 2] * l0 - f[:, 3] * l1
    norm = np.maximum(np.hypot(l0, l1), 1e-15)
    return (
        l0[:, None] * obs.pts[..., 0] + l1[:, None] * obs.pts[..., 1] + l2[:, None]
    ) / norm[:, None]


def _robust(r: np.ndarray, huber: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.abs(r)
    weight = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-15))
    cost = np.where(a <= huber, r * r, 2.0 * huber * a - huber * huber)
    return weight, cost


def refine_lines(
    point: np.ndarray,
    direction: np.ndarray,
    obs: Observations,
    cams: CameraArrays,
    *,
    iterations: int = 10,
    huber: float = 1.0,
    scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Robust LM refinement of all lines at once (poses fixed); returns the refined point and unit direction."""
    point = np.array(point, dtype=np.float64, copy=True)
    direction = _normalize(np.array(direction, dtype=np.float64, copy=True))
    n = len(point)
    if n == 0 or len(obs) == 0:
        return point, direction
    scale = (
        np.ones(n)
        if scale is None
        else np.maximum(np.asarray(scale, dtype=np.float64), 1e-6)
    )
    damping = np.full(n, 1e-3)
    step_p = 1e-6 * scale
    step_d = 1e-7
    for _ in range(max(int(iterations), 0)):
        e1, e2 = _basis(direction)
        r0 = line_residuals(point, direction, obs, cams)
        weight, cost = _robust(r0, huber)
        cost0 = np.bincount(obs.track, weights=cost.sum(axis=1), minlength=n)
        jac = np.empty(r0.shape + (4,))
        for k, (dp, dd, h) in enumerate(
            (
                (e1 * step_p[:, None], None, step_p),
                (e2 * step_p[:, None], None, step_p),
                (None, e1 * step_d, None),
                (None, e2 * step_d, None),
            )
        ):
            p_k = point + dp if dp is not None else point
            d_k = _normalize(direction + dd) if dd is not None else direction
            hk = h[obs.track] if h is not None else step_d
            jac[..., k] = (line_residuals(p_k, d_k, obs, cams) - r0) / (
                hk[:, None] if np.ndim(hk) else hk
            )
        wj = jac * weight[..., None]
        h_obs = np.einsum("oki,okj->oij", wj, jac)
        g_obs = np.einsum("oki,ok->oi", wj, r0)
        H = np.zeros((n, 4, 4))
        g = np.zeros((n, 4))
        np.add.at(H, obs.track, h_obs)
        np.add.at(g, obs.track, g_obs)
        diag = np.einsum("nii->ni", H)
        Hd = (
            H
            + (damping[:, None] * np.maximum(diag, 1e-12))[:, :, None] * np.eye(4)[None]
            + 1e-12 * np.eye(4)[None]
        )
        try:
            delta = -np.linalg.solve(Hd, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            delta = np.zeros((n, 4))
            for i in range(n):
                try:
                    delta[i] = -np.linalg.solve(Hd[i], g[i])
                except np.linalg.LinAlgError:
                    pass
        new_point = point + delta[:, 0:1] * e1 + delta[:, 1:2] * e2
        new_direction = _normalize(direction + delta[:, 2:3] * e1 + delta[:, 3:4] * e2)
        r1 = line_residuals(new_point, new_direction, obs, cams)
        _, cost_new = _robust(r1, huber)
        cost1 = np.bincount(obs.track, weights=cost_new.sum(axis=1), minlength=n)
        better = np.isfinite(cost1) & (cost1 <= cost0)
        point[better] = new_point[better]
        direction[better] = new_direction[better]
        damping = np.where(
            better, np.maximum(damping / 10.0, 1e-9), np.minimum(damping * 10.0, 1e6)
        )
    return point, direction


def line_sigma(
    point: np.ndarray,
    direction: np.ndarray,
    obs: Observations,
    cams: CameraArrays,
    sigma_px: float = 0.5,
    scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """1-sigma position (cloud units, at ``point``) and direction (rad) uncertainty of each line from the
    Gauss-Newton normal equations, assuming ``sigma_px`` noise per end point (poses fixed)."""
    n = len(point)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    scale = (
        np.ones(n)
        if scale is None
        else np.maximum(np.asarray(scale, dtype=np.float64), 1e-6)
    )
    step_p = 1e-6 * scale
    step_d = 1e-7
    e1, e2 = _basis(direction)
    r0 = line_residuals(point, direction, obs, cams)
    jac = np.empty(r0.shape + (4,))
    for k, (dp, dd) in enumerate(
        (
            (e1 * step_p[:, None], None),
            (e2 * step_p[:, None], None),
            (None, e1 * step_d),
            (None, e2 * step_d),
        )
    ):
        p_k = point + dp if dp is not None else point
        d_k = _normalize(direction + dd) if dd is not None else direction
        h = step_p[obs.track][:, None] if dp is not None else step_d
        jac[..., k] = (line_residuals(p_k, d_k, obs, cams) - r0) / h
    H = np.zeros((n, 4, 4))
    np.add.at(H, obs.track, np.einsum("oki,okj->oij", jac, jac))
    H += 1e-12 * np.eye(4)[None]
    try:
        cov = np.linalg.inv(H) * sigma_px**2
    except np.linalg.LinAlgError:
        cov = np.full((n, 4, 4), np.inf)
    pos = np.sqrt(np.maximum(np.linalg.eigvalsh(cov[:, 0:2, 0:2])[:, -1], 0.0))
    ang = np.sqrt(np.maximum(np.linalg.eigvalsh(cov[:, 2:4, 2:4])[:, -1], 0.0))
    return pos, ang


def observation_quality(
    point: np.ndarray, direction: np.ndarray, obs: Observations, cams: CameraArrays
) -> tuple[np.ndarray, np.ndarray]:
    """Maximum end point distance (px) and angle (deg) of each observation against its projected line."""
    r = line_residuals(point, direction, obs, cams)
    length = np.maximum(np.linalg.norm(obs.pts[:, 1] - obs.pts[:, 0], axis=1), 1e-9)
    angle = np.degrees(np.arcsin(np.clip(np.abs(r[:, 0] - r[:, 1]) / length, 0.0, 1.0)))
    return np.abs(r).max(axis=1), angle


def endpoint_params(
    point: np.ndarray, direction: np.ndarray, obs: Observations, cams: CameraArrays
) -> np.ndarray:
    """Line parameter (O, 2) of the closest point of the 3D line to each observation end point's viewing ray."""
    f = cams.f[obs.view]
    R = cams.R[obs.view]
    centre = cams.C[obs.view]
    po = point[obs.track]
    do = direction[obs.track]
    result = np.full((len(obs), 2), np.nan)
    for k in range(2):
        cam = np.stack(
            [
                (obs.pts[:, k, 0] - f[:, 2]) / f[:, 0],
                (obs.pts[:, k, 1] - f[:, 3]) / f[:, 1],
                np.ones(len(obs)),
            ],
            axis=1,
        )
        ray = _normalize(np.einsum("oji,oj->oi", R, cam))
        w = po - centre
        b = np.einsum("oi,oi->o", do, ray)
        d = np.einsum("oi,oi->o", do, w)
        e = np.einsum("oi,oi->o", ray, w)
        denominator = 1.0 - b * b
        ok = denominator > 1e-6
        result[ok, k] = (b[ok] * e[ok] - d[ok]) / denominator[ok]
    return result


def line_extents(
    point: np.ndarray,
    direction: np.ndarray,
    obs: Observations,
    cams: CameraArrays,
    support: int,
) -> np.ndarray:
    """End points (T, 2, 3): the part of each line covered by at least ``support`` observations (fewer
    observations: all of them)."""
    n = len(point)
    tau = endpoint_params(point, direction, obs, cams)
    lo = np.nanmin(tau, axis=1)
    hi = np.nanmax(tau, axis=1)
    good = np.isfinite(lo) & np.isfinite(hi)
    ends = np.full((n, 2), np.nan)
    order = np.argsort(obs.track, kind="stable")
    track_sorted = obs.track[order]
    bounds = np.searchsorted(track_sorted, np.arange(n + 1))
    for i in range(n):
        idx = order[bounds[i] : bounds[i + 1]]
        idx = idx[good[idx]]
        if not len(idx):
            continue
        starts = np.sort(lo[idx])
        stops = np.sort(hi[idx])[::-1]
        k = min(max(int(support), 1), len(idx)) - 1
        a, b = starts[k], stops[k]
        if b <= a:
            a, b = float(np.median(lo[idx])), float(np.median(hi[idx]))
        ends[i] = (a, b)
    return point[:, None, :] + ends[:, :, None] * direction[:, None, :]


def _track_depth(
    point: np.ndarray, obs: Observations, cams: CameraArrays, n: int
) -> np.ndarray:
    distance = np.linalg.norm(point[obs.track] - cams.C[obs.view], axis=1)
    depth = np.full(n, np.nan)
    order = np.argsort(obs.track, kind="stable")
    bounds = np.searchsorted(obs.track[order], np.arange(n + 1))
    for i in range(n):
        values = distance[order[bounds[i] : bounds[i + 1]]]
        if len(values):
            depth[i] = float(np.median(values))
    return depth


def _per_track_median(values: np.ndarray, track: np.ndarray, n: int) -> np.ndarray:
    result = np.full(n, np.nan)
    order = np.argsort(track, kind="stable")
    bounds = np.searchsorted(track[order], np.arange(n + 1))
    for i in range(n):
        chunk = values[order[bounds[i] : bounds[i + 1]]]
        if len(chunk):
            result[i] = float(np.median(chunk))
    return result


def distinct_views(obs: Observations, n: int) -> np.ndarray:
    if not len(obs):
        return np.zeros(n, dtype=np.int64)
    pairs = np.unique(np.stack([obs.track, obs.view], axis=1), axis=0)
    return np.bincount(pairs[:, 0], minlength=n).astype(np.int64)


def cap_observations(obs: Observations, limit: int) -> Observations:
    """At most ``limit`` observations per track, the longest 2D segments first."""
    if limit <= 0 or not len(obs):
        return obs
    length = np.linalg.norm(obs.pts[:, 1] - obs.pts[:, 0], axis=1)
    order = np.lexsort((-length, obs.track))
    track_sorted = obs.track[order]
    first = np.searchsorted(track_sorted, track_sorted, side="left")
    rank = np.arange(len(order)) - first
    return obs.subset(np.sort(order[rank < limit]))


def fit_and_verify(
    point: np.ndarray,
    direction: np.ndarray,
    obs: Observations,
    cams: CameraArrays,
    settings: dict,
) -> Lines:
    """Refine (all observations, then inliers), verify and compute end points; tracks failing ``min_views`` are
    dropped."""
    refine = settings["refine"]
    verify = settings["verify"]
    n = len(point)
    obs = cap_observations(obs, int(refine.get("max_observations", 96)))
    scale = _track_depth(point, obs, cams, n)
    scale = np.where(np.isfinite(scale), scale, 1.0)
    iterations = int(refine.get("iterations", 10))
    huber = float(refine.get("huber_px", 1.0))
    tol_px = float(verify.get("tol_px", 2.0))
    tol_angle = float(verify.get("tol_angle_deg", 3.0))
    min_views = int(verify.get("min_views", 3))
    point, direction = refine_lines(
        point, direction, obs, cams, iterations=iterations, huber=huber, scale=scale
    )
    error, angle = observation_quality(point, direction, obs, cams)
    loose = (error <= 2.0 * tol_px) & (angle <= 2.0 * tol_angle)
    obs = obs.subset(loose)
    point, direction = refine_lines(
        point,
        direction,
        obs,
        cams,
        iterations=max(iterations // 2, 3),
        huber=huber,
        scale=scale,
    )
    error, angle = observation_quality(point, direction, obs, cams)
    inlier = (error <= tol_px) & (angle <= tol_angle)
    obs = obs.subset(inlier)
    views = distinct_views(obs, n)
    keep = views >= min_views
    lines = Lines(
        point,
        direction,
        np.full((n, 2, 3), np.nan),
        views,
        np.full(n, np.nan),
        scale,
        obs,
        np.arange(n, dtype=np.int64),
    ).subset(keep)
    if not len(lines):
        return lines
    r = np.abs(line_residuals(lines.point, lines.direction, lines.obs, cams)).mean(
        axis=1
    )
    lines.reproj_px = _per_track_median(r, lines.obs.track, len(lines))
    lines.endpoints = line_extents(
        lines.point,
        lines.direction,
        lines.obs,
        cams,
        int(verify.get("min_extent_support", 2)),
    )
    lines.depth = _track_depth(lines.point, lines.obs, cams, len(lines))
    centre = 0.5 * (lines.endpoints[:, 0] + lines.endpoints[:, 1])
    lines.point = np.where(
        np.isfinite(centre), centre, lines.point
    )  # pivot at the line centre for the uncertainty
    pos, ang = line_sigma(
        lines.point,
        lines.direction,
        lines.obs,
        cams,
        float(refine.get("sigma_px", 0.5)),
        lines.depth,
    )
    length = np.linalg.norm(lines.endpoints[:, 1] - lines.endpoints[:, 0], axis=1)
    lines.sigma = pos + 0.5 * np.nan_to_num(length) * ang
    finite = np.isfinite(lines.endpoints).all(axis=(1, 2))
    return lines.subset(finite)


def join_candidates(
    cand_line: np.ndarray,
    cand_views: np.ndarray,
    cand_depth: np.ndarray,
    obs_cand: np.ndarray,
    obs_seg: np.ndarray,
    settings: dict,
    units: float,
) -> np.ndarray:
    """Connected-component label per candidate: candidates sharing a 2D segment whose 3D lines agree."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(cand_line)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((obs_cand, obs_seg))
    seg_sorted, cand_sorted = obs_seg[order], obs_cand[order]
    same = seg_sorted[1:] == seg_sorted[:-1]
    a = cand_sorted[:-1][same]
    b = cand_sorted[1:][same]
    keep = a != b
    a, b = a[keep], b[keep]
    if len(a):
        pairs = np.unique(
            np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1), axis=0
        )
        a, b = pairs[:, 0], pairs[:, 1]
        da = _normalize(cand_line[a, 1] - cand_line[a, 0])
        db = _normalize(cand_line[b, 1] - cand_line[b, 0])
        cos_limit = math.cos(math.radians(float(settings.get("compat_angle_deg", 5.0))))
        ok = np.abs(np.einsum("ij,ij->i", da, db)) >= cos_limit
        tol = float(settings.get("compat_dist_m", 0.10)) * units + float(
            settings.get("compat_dist_rel_depth", 0.01)
        ) * np.maximum(cand_depth[a], cand_depth[b])

        def perp(
            points: np.ndarray, origin: np.ndarray, direction: np.ndarray
        ) -> np.ndarray:
            rel = points - origin[:, None, :]
            along = np.einsum("nkc,nc->nk", rel, direction)
            return np.linalg.norm(
                rel - along[..., None] * direction[:, None, :], axis=-1
            ).max(axis=1)

        ok &= perp(cand_line[b], cand_line[a, 0], da) <= tol
        ok &= perp(cand_line[a], cand_line[b, 0], db) <= tol
        a, b = a[ok], b[ok]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.int64)


def tracks_from_candidates(
    cand_line: np.ndarray,
    cand_views: np.ndarray,
    cand_depth: np.ndarray,
    obs_cand: np.ndarray,
    obs_seg: np.ndarray,
    seg_view: np.ndarray,
    seg_pts: np.ndarray,
    cams: CameraArrays,
    settings: dict,
    units: float,
) -> Lines:
    """Join candidates, collect unique observations per track and fit/verify all tracks."""
    labels = join_candidates(
        cand_line, cand_views, cand_depth, obs_cand, obs_seg, settings["scoring"], units
    )
    if not len(labels):
        return fit_and_verify(
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            Observations(*(np.zeros(0, np.int64),) * 3, np.zeros((0, 2, 2))),
            cams,
            settings,
        )
    uniq, track_of_cand = np.unique(labels, return_inverse=True)
    n_tracks = len(uniq)
    # initial line per track: the candidate seen in most views (ties: first)
    order = np.lexsort((-cand_views, track_of_cand))
    first = order[np.r_[True, track_of_cand[order][1:] != track_of_cand[order][:-1]]]
    init = cand_line[first]
    point = 0.5 * (init[:, 0] + init[:, 1])
    direction = _normalize(init[:, 1] - init[:, 0])
    track = track_of_cand[obs_cand]
    pairs = np.unique(np.stack([track, obs_seg], axis=1), axis=0)
    obs = Observations(
        pairs[:, 0], seg_view[pairs[:, 1]], pairs[:, 1], seg_pts[pairs[:, 1]]
    )
    assert len(point) == n_tracks
    return fit_and_verify(point, direction, obs, cams, settings)
