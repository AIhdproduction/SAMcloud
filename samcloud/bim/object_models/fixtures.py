# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Parametric fixture models fitted to item-frame point clouds (metres, z above floor)."""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import MultiPoint, Point, Polygon, box as shapely_box
from shapely.geometry.polygon import orient

from samcloud.bim.furniture_recon.geometry import Solid, box, cone, cylinder, dome, ellipsoid, extrusion
from samcloud.bim.furniture_recon.parametric import _clamp

MAX_SOLIDS = 12
FixtureFitter = Callable[..., list[Solid] | None]


class _RectFit(NamedTuple):
    cx: float; cy: float; sx: float; sy: float; yaw: float; corner_p95: float; outside_ell_frac: float


def _canon_yaw(angle: float) -> float:
    angle = (angle + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    return 0.5 * math.pi if angle == -0.5 * math.pi else float(angle)

def _facing_vectors(facing_deg: float | None) -> tuple[np.ndarray, np.ndarray]:
    rad = math.radians(float(facing_deg)) if facing_deg is not None and math.isfinite(facing_deg) else -0.5 * math.pi
    front = np.array([math.cos(rad), math.sin(rad)], dtype=float)
    return front, -front

def _clean_points(points: object, min_points: int = 12) -> np.ndarray | None:
    try:
        pts = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < min_points:
        return None
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] >= -0.08)]
    if len(pts) < min_points:
        return None
    if (k := min(6, len(pts) - 1)) >= 3:
        mean_d = cKDTree(pts).query(pts, k=k + 1)[0][:, 1:].mean(axis=1)
        med = float(np.median(mean_d))
        if len(kept := pts[mean_d <= med + max(4.5 * 1.4826 * float(np.median(np.abs(mean_d - med))), 0.035)]) >= min_points:
            pts = kept
    if len(pts) >= 20:
        med_xy = np.median(pts[:, :2], axis=0)
        r_xy = np.hypot(pts[:, 0] - med_xy[0], pts[:, 1] - med_xy[1])
        if (r95 := float(np.percentile(r_xy, 95))) > 0.02 and len(kept := pts[r_xy <= max(1.8 * r95, r95 + 0.20)]) >= min_points:
            pts = kept
    return pts if len(pts) >= min_points else None

def _z_bounds(points: np.ndarray, *, snap_floor: bool = False) -> tuple[float, float]:
    z = points[:, 2]
    z_lo_p, z_hi_p = (float(v) for v in np.percentile(z, [1.0, 99.0]))
    low_band, high_band, min_cap = z[z <= z_lo_p + 0.015], z[z >= z_hi_p - 0.015], max(8, int(0.12 * len(z)))
    z0 = float(np.median(low_band)) if len(low_band) >= min_cap else z_lo_p
    z1 = float(np.median(high_band)) if len(high_band) >= min_cap else z_hi_p
    z0 = 0.0 if snap_floor and z0 <= 0.045 else z0
    return (z1, z0) if z1 < z0 else (z0, z1)

def _ceiling_top(z_max: float, ceiling_z: float | None, snap_gap: float = 0.12) -> tuple[float, str]:
    if ceiling_z is not None and math.isfinite(ceiling_z):
        if -0.05 <= (gap := float(ceiling_z) - z_max) <= 0.03:
            return float(ceiling_z), "measured"
        if 0.03 < gap <= snap_gap:
            return float(ceiling_z), "prior"
    return z_max, "measured"

def _radial_core(pts: np.ndarray, pct: float = 80.0, lo: float = 0.005, hi: float = 1.5) -> tuple[float, float, float]:
    cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
    return cx, cy, _clamp(float(np.percentile(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy), pct)), lo, hi)

def _vertical_cyl(
    role: str, pts: np.ndarray | None, z0: float, z1: float, fx: float, fy: float,
    r_prior: float, lo: float, hi: float, *, min_pts: int = 4, pct: float = 80.0, fix_xy: bool = False,
) -> Solid:
    if pts is None or len(pts) < min_pts:
        return cylinder(role, fx, fy, r_prior, z0, z1, source="prior")
    if fix_xy:
        return cylinder(role, fx, fy, _clamp(float(np.percentile(np.hypot(pts[:, 0] - fx, pts[:, 1] - fy), pct)), lo, hi), z0, z1)
    return cylinder(role, *_radial_core(pts, pct, lo, hi), z0, z1)

def _rect_box(role: str, cx: float, cy: float, sx: float, sy: float, z0: float, z1: float, yaw: float = 0.0, source: str = "measured") -> Solid:
    return box(role, cx - 0.5 * sx, cx + 0.5 * sx, cy - 0.5 * sy, cy + 0.5 * sy, z0, z1, source=source, yaw=yaw)

def _rbox(role: str, r: _RectFit, z0: float, z1: float, source: str = "measured") -> Solid:
    return _rect_box(role, r.cx, r.cy, r.sx, r.sy, z0, z1, yaw=r.yaw, source=source)

def _slice_spans(pts: np.ndarray, z0: float, z1: float, step: float, min_b: int, max_b: int, min_pts: int = 3) -> tuple[np.ndarray, list[float]]:
    edges = np.linspace(z0, z1, int(_clamp(round((z1 - z0) / step), min_b, max_b)) + 1)
    return edges, [float(max(np.ptp(sl[:, 0]), np.ptp(sl[:, 1]))) if len(sl := pts[(pts[:, 2] >= edges[i]) & (pts[:, 2] <= edges[i + 1])]) >= min_pts else 0.0 for i in range(len(edges) - 1)]

def _find_top_band(
    pts: np.ndarray, z0: float, z1: float, step: float, min_b: int, max_b: int,
    frac: float, min_w: float, break_at: float, init_at: float, min_pts: int = 3,
) -> tuple[int, float]:
    edges, widths = _slice_spans(pts, z0, z1, step, min_b, max_b, min_pts)
    n, top_max = len(widths), max(widths[len(widths) // 2 :])
    idx = max(int(init_at * n), 1) if init_at != 0.5 else n // 2
    for i in range(n - 1, 0, -1):
        if widths[i] >= max(min_w, frac * top_max):
            idx = i
        elif i < int(break_at * n):
            break
    return idx, float(edges[idx])

def _xy_clusters(points: np.ndarray, cell: float = 0.05, min_points: int = 8) -> list[np.ndarray]:
    if len(points) < min_points:
        return []
    idx = np.floor((points[:, :2] - (points[:, :2].min(axis=0) - cell)) / cell).astype(np.int64)
    occ = np.zeros((int(idx[:, 0].max()) + 3, int(idx[:, 1].max()) + 3), dtype=bool)
    occ[idx[:, 0], idx[:, 1]] = True
    labels, count = ndimage.label(occ, structure=np.ones((3, 3), dtype=bool))
    owner = labels[idx[:, 0], idx[:, 1]]
    return sorted((c for cid in range(1, count + 1) if len(c := points[owner == cid]) >= min_points), key=lambda c: -len(c))

def _ring_poly(cx: float, cy: float, r_out: float, r_in: float) -> Polygon:
    return orient(Polygon(Point(cx, cy).buffer(r_out, quad_segs=6).exterior, [Point(cx, cy).buffer(r_in, quad_segs=6).exterior]), 1.0)

def _frame_poly(cx: float, cy: float, sx: float, sy: float, yaw: float, border: float) -> Polygon:
    def _rot(w: float, h: float) -> Polygon:
        return affinity.rotate(shapely_box(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), yaw, origin=(cx, cy), use_radians=True)
    return orient(Polygon(_rot(sx, sy).exterior, [_rot(max(sx - 2.0 * border, 0.02), max(sy - 2.0 * border, 0.02)).exterior]), 1.0)

def _boundary_points_2d(xy: np.ndarray) -> np.ndarray:
    if len(xy) < 8 or (span := float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])))) < 0.015:
        return xy
    idx = np.floor((xy - xy.min(axis=0)) / _clamp(span / 18.0, 0.008, 0.025)).astype(np.int64) + 1
    shape = (int(idx[:, 0].max()) + 2, int(idx[:, 1].max()) + 2)
    occ = np.zeros(shape, dtype=bool)
    occ[idx[:, 0], idx[:, 1]] = True
    keep = (occ & ~ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_closing(occ, structure=np.ones((3, 3), dtype=bool)))))[idx[:, 0], idx[:, 1]]
    if int(keep.sum()) < 6:
        return xy
    codes = idx[keep, 0] * shape[1] + idx[keep, 1]
    order = np.argsort(codes)
    return np.asarray([g.mean(axis=0) for g in np.split(xy[keep][order], np.flatnonzero(np.diff(codes[order])) + 1)], dtype=float)

def _taubin_circle(xy: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic Taubin circle fit returning (cx, cy, radius), or None when degenerate."""
    if len(xy) < 5:
        return None
    mean = xy.mean(axis=0)
    u, v = xy[:, 0] - mean[0], xy[:, 1] - mean[1]
    if (zm := float((z := u * u + v * v).mean())) <= 1e-10:
        return None
    mat_x = np.column_stack((u, v, z - zm))
    scale = np.array([1.0, 1.0, 1.0 / math.sqrt(4.0 * zm)], dtype=float)
    evals, evecs = np.linalg.eigh(((mat_x.T @ mat_x) / len(xy)) * scale[None, :] * scale[:, None])
    b, c, a = (float(x) for x in evecs[:, int(np.argmin(evals))] * scale)
    if abs(a) < 1e-12 or (r_sq := (uc := -b / (2.0 * a)) ** 2 + (vc := -c / (2.0 * a)) ** 2 + zm) <= 1e-8:
        return None
    return float(mean[0] + uc), float(mean[1] + vc), math.sqrt(r_sq)

def _taubin_slice_fit(xy: np.ndarray, span: float) -> tuple[float, float, float, float] | None:
    """Taubin circle fit with one >3xMAD outlier rejection pass; returns (cx, cy, r, covered_rad)."""
    if (fit1 := _taubin_circle(xy)) is None:
        return None
    err1 = np.abs(np.hypot(xy[:, 0] - fit1[0], xy[:, 1] - fit1[1]) - fit1[2])
    med = float(np.median(err1))
    inliers = err1 <= med + max(3.0 * 1.4826 * float(np.median(np.abs(err1 - med))), 0.010)
    if int(inliers.sum()) < 5 or (fit2 := _taubin_circle(xy[inliers])) is None:
        return None
    cx, cy, r = fit2
    if not (0.008 <= r <= 1.8 * max(span, 0.02)) or float(np.median(np.abs(np.hypot(xy[inliers, 0] - cx, xy[inliers, 1] - cy) - r))) > max(0.025, 0.15 * r):
        return None
    ang = np.sort(np.arctan2(xy[inliers, 1] - cy, xy[inliers, 0] - cx))
    gaps = np.diff(np.append(ang, ang[0] + 2.0 * math.pi))
    return (cx, cy, r, cov) if (cov := max(0.0, 2.0 * math.pi - float(gaps[gaps > 0.55].sum()))) >= 0.75 else None

def _slice_circle_axis(pts: np.ndarray, z0: float, z1: float) -> tuple[float, float] | None:
    """Estimate symmetry axis (cx, cy) via angle-weighted median of thin Z-slice Taubin fits."""
    if len(pts) < 6 or (span := float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))) < 0.015:
        return None
    src, sz0, sz1 = (mid, z0 + 0.015, z1 - 0.015) if z1 - z0 >= 0.06 and len(mid := pts[(pts[:, 2] > z0 + 0.015) & (pts[:, 2] < z1 - 0.015)]) >= 16 else (pts, z0, z1)
    n_slices, fits = int(_clamp(round((sz1 - sz0) / (0.012 if sz1 - sz0 < 0.10 else 0.020)), 1, 22)), []
    if n_slices >= 2 and len(src) >= 12:
        edges = np.linspace(sz0, sz1, n_slices + 1)
        fits = [f for i in range(n_slices) if len(sl := src[(src[:, 2] >= edges[i] - 1e-6) & (src[:, 2] <= edges[i + 1] + 1e-6), :2]) >= 6 and (f := _taubin_slice_fit(sl, span))]
    if not fits and (fb := _taubin_slice_fit(_boundary_points_2d(pts[:, :2]), span)) is not None:
        fits.append(fb)
    if not fits:
        return None
    w = np.asarray([f[3] for f in fits], dtype=float)
    def _wmed(vals: list[float]) -> float:
        v = np.asarray(vals, dtype=float); order = np.argsort(v); cw = np.cumsum(w[order])
        return float(v[order][min(int(np.searchsorted(cw, 0.5 * float(cw[-1]), side="left")), len(v) - 1)])
    return _wmed([f[0] for f in fits]), _wmed([f[1] for f in fits])

def _fit_rect_2d(xy: np.ndarray) -> _RectFit | None:
    if len(xy) < 6 or (rect := MultiPoint([tuple(p) for p in xy]).convex_hull.minimum_rotated_rectangle).geom_type != "Polygon":
        return None
    corners = np.asarray(rect.exterior.coords, dtype=float)[:4]
    e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    if l1 < 1e-4 or l2 < 1e-4:
        return None
    yaw = _canon_yaw(math.atan2(*(e1[::-1] if l1 >= l2 else e2[::-1])))
    centre, c, s = corners.mean(axis=0), math.cos(yaw), math.sin(yaw)
    rel = xy - centre
    u, v = c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]
    u0, u1 = (float(val) for val in np.percentile(u, [0.5, 99.5]))
    v0, v1 = (float(val) for val in np.percentile(v, [0.5, 99.5]))
    cx_loc, cy_loc, sx, sy = 0.5 * (u0 + u1), 0.5 * (v0 + v1), max(u1 - u0, 0.01), max(v1 - v0, 0.01)
    norm_ell = np.hypot((u - cx_loc) / max(0.5 * sx, 1e-6), (v - cy_loc) / max(0.5 * sy, 1e-6))
    return _RectFit(float(centre[0] + c * cx_loc - s * cy_loc), float(centre[1] + s * cx_loc + c * cy_loc), sx, sy, yaw, float(np.percentile(norm_ell, 95)), float(np.mean(norm_ell > 1.13)))

def _rect_boundary_dist(bpts: np.ndarray, rect: _RectFit) -> float:
    rel, c, s = bpts - np.array([rect.cx, rect.cy]), math.cos(rect.yaw), math.sin(rect.yaw)
    dx, dy = np.abs(c * rel[:, 0] + s * rel[:, 1]) - 0.5 * rect.sx, np.abs(-s * rel[:, 0] + c * rel[:, 1]) - 0.5 * rect.sy
    return float(np.median(np.where((dx > 0.0) | (dy > 0.0), np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)), np.minimum(-dx, -dy))))

def _classify_xy_2d(xy: np.ndarray) -> tuple[str, _RectFit | tuple[float, float, float]]:
    rect, bpts = _fit_rect_2d(xy), _boundary_points_2d(xy)
    circ = _taubin_slice_fit(bpts, float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))))
    if rect is None:
        return "circle", circ[:3] if circ is not None else _radial_core(np.column_stack((xy, np.zeros(len(xy)))), pct=90.0, lo=0.02)
    aspect = max(rect.sx, rect.sy) / max(min(rect.sx, rect.sy), 1e-6)
    if circ is not None and circ[3] >= 2.5:
        if float(np.median(np.abs(np.hypot(bpts[:, 0] - circ[0], bpts[:, 1] - circ[1]) - circ[2]))) <= _rect_boundary_dist(bpts, rect) or (rect.corner_p95 < 1.15 and rect.outside_ell_frac < 0.08 and aspect <= 1.25):
            return "circle", circ[:3]
    return ("ellipse", rect) if aspect > 1.25 and rect.outside_ell_frac < 0.06 and rect.corner_p95 < 1.14 else ("rect", rect)

def _fit_cap_or_base(role: str, pts: np.ndarray, z0: float, z1: float, r_lo: float, r_hi: float) -> Solid:
    shape, geom = _classify_xy_2d(pts[:, :2])
    if shape == "rect":
        assert isinstance(geom, _RectFit)
        return _rbox(role, geom, z0, z1)
    cx, cy, r = (geom.cx, geom.cy, 0.5 * max(geom.sx, geom.sy)) if isinstance(geom, _RectFit) else geom
    return cylinder(role, cx, cy, _clamp(r, r_lo, r_hi), z0, z1)

def _huber_weights(res: np.ndarray, floor: float = 0.005) -> np.ndarray:
    ares = np.abs(res)
    k = 1.5 * max(1.4826 * float(np.median(ares)), floor)
    return np.where(ares <= k, 1.0, k / np.maximum(ares, 1e-12))

def _mantle_points(pts: np.ndarray, cx: float, cy: float, z0: float, z1: float) -> np.ndarray:
    """Separate flat bottom/top cap interior points so only mantle points enter surface fits."""
    if (h := z1 - z0) < 0.055 or len(pts) < 18:
        return pts
    band, d, keep = min(0.016, 0.15 * h), np.hypot(pts[:, 0] - cx, pts[:, 1] - cy), np.ones(len(pts), dtype=bool)
    for is_bot in (True, False):
        end = (pts[:, 2] <= z0 + band) if is_bot else (pts[:, 2] >= z1 - band)
        adj = ((pts[:, 2] > z0 + band) & (pts[:, 2] <= z0 + min(0.05, 0.35 * h))) if is_bot else ((pts[:, 2] < z1 - band) & (pts[:, 2] >= z1 - min(0.05, 0.35 * h)))
        if int(end.sum()) >= 10 and int(adj.sum()) >= 5:
            q20, q90 = (float(v) for v in np.percentile(d[end], [20.0, 90.0]))
            if q90 >= 0.90 * float(np.median(d[adj])) and q20 < 0.65 * q90:
                keep &= ~(end & (d < 0.82 * q90))
    return pts[keep] if int(keep.sum()) >= 10 else pts

def _fit_cone_params(d: np.ndarray, z: np.ndarray, z0: float, z1: float) -> tuple[float, float, float]:
    h, t, a, b, w = max(z1 - z0, 1e-4), np.clip((z - z0) / max(z1 - z0, 1e-4), 0.0, 1.0), float(np.median(d)), 0.0, np.ones(len(d))
    for _ in range(5):
        sw = np.sqrt(w)
        a, b = (float(v) for v in np.linalg.lstsq(np.column_stack((sw, sw * t)), sw * d, rcond=None)[0])
        w = _huber_weights(d - (a + b * t))
    r_bot, r_top = max(a, 0.005), max(a + b, 0.005)
    dr = r_top - r_bot
    u = np.clip(((d - r_bot) * dr + (z - z0) * h) / max(dr * dr + h * h, 1e-12), 0.0, 1.0)
    return r_bot, r_top, float(np.median(np.hypot(d - (r_bot + u * dr), z - (z0 + u * h))))

def _fit_curved_rev(d: np.ndarray, z: np.ndarray, z0: float, z1: float, mode: str) -> tuple[float, float]:
    h, cz = max(z1 - z0, 1e-4), 0.5 * (z0 + z1)
    rz, uy = (h, z - z0) if mode == "dome_up" else ((h, z1 - z) if mode == "dome_dn" else (0.5 * h, np.abs(z - cz)))
    basis = np.sqrt(np.maximum(0.0, 1.0 - np.clip(uy / rz, 0.0, 1.0) ** 2))
    db, bb = (d[m], basis[m]) if int((m := basis >= 0.35).sum()) >= max(6, len(d) // 4) else (d, basis)
    r_fit = float(np.median(db / np.maximum(bb, 0.15)))
    for _ in range(4):
        w = _huber_weights(db - r_fit * bb)
        if (denom := float(np.dot(w * bb, bb))) > 1e-12:
            r_fit = float(np.dot(w * bb, db) / denom)
    th = np.linspace(0.0, 0.5 * math.pi, 65)
    ct, st = np.cos(th), np.sin(th)
    def _dists(rad: float) -> np.ndarray:
        return np.min(np.hypot(d[:, None] - (rad * ct)[None, :], uy[:, None] - (rz * st)[None, :]), axis=1)
    r_fit = _clamp(r_fit, 0.01, 2.5)
    best_r = min(np.linspace(max(0.01, 0.88 * r_fit), min(2.5, 1.12 * r_fit), 13), key=lambda c: float(np.median(sd := _dists(float(c))) + 0.2 * np.mean(np.minimum(sd, 0.02))))
    return float(best_r), float(np.median(_dists(float(best_r))))

def _fit_any_shade(points: np.ndarray, z0: float, z1: float, role: str = "shade") -> Solid:
    h, z1, rect = max(z1 - z0, 0.015), z0 + max(z1 - z0, 0.015), _fit_rect_2d(points[:, :2])
    if h < 0.035 or (axis := _slice_circle_axis(points, z0, z1)) is None:
        shape, geom = _classify_xy_2d(points[:, :2])
        if shape == "rect":
            assert isinstance(geom, _RectFit); return _rbox(role, geom, z0, z1)
        if shape == "ellipse":
            assert isinstance(geom, _RectFit); return ellipsoid(role, geom.cx, geom.cy, 0.5 * geom.sx, 0.5 * geom.sy, z0, z1, yaw=geom.yaw)
        cx, cy, r = geom if isinstance(geom, tuple) else (geom.cx, geom.cy, 0.5 * max(geom.sx, geom.sy))
        return cylinder(role, cx, cy, r, z0, z1)
    cx, cy = axis
    mpts = _mantle_points(points, cx, cy, z0, z1)
    d, z = np.hypot(mpts[:, 0] - cx, mpts[:, 1] - cy), mpts[:, 2]
    r_cyl = float(np.median(d))
    for _ in range(4):
        r_cyl = float(np.dot(w := _huber_weights(d - r_cyl), d) / max(float(w.sum()), 1e-12))
    r_cyl, err_cyl = max(r_cyl, 0.005), float(np.median(np.abs(d - max(r_cyl, 0.005))))
    r_bot, r_top, err_cone = _fit_cone_params(d, z, z0, z1)
    r_dup, err_dup = _fit_curved_rev(d, z, z0, z1, "dome_up")
    r_ddn, err_ddn = _fit_curved_rev(d, z, z0, z1, "dome_dn")
    r_ell, err_ell = _fit_curved_rev(d, z, z0, z1, "ellipsoid")
    best_rev_err = min(err_cyl, err_cone, err_dup, err_ddn, err_ell)
    if rect is not None:
        res_rect = _rect_boundary_dist(_boundary_points_2d(points[:, :2]), rect)
        if rect.corner_p95 >= 1.13 and res_rect < best_rev_err:
            return _rbox(role, rect, z0, z1)
        if best_rev_err > max(0.018, 0.10 * max(rect.sx, rect.sy)) and max(rect.sx, rect.sy) / max(min(rect.sx, rect.sy), 1e-6) > 1.25 and rect.outside_ell_frac < 0.06 and rect.corner_p95 < 1.14:
            return ellipsoid(role, rect.cx, rect.cy, 0.5 * rect.sx, 0.5 * rect.sy, z0, z1, yaw=rect.yaw)
    dome_kind, err_dome, r_dome = ("dome_up", err_dup, r_dup) if err_dup <= err_ddn else ("dome_dn", err_ddn, r_ddn)
    best_kind, best_err = "cylinder", err_cyl
    for cand_kind, cand_err in (("cone", err_cone), (dome_kind, err_dome), ("ellipsoid", err_ell)):
        if cand_err < 0.75 * best_err and best_err - cand_err > 0.0015:
            best_kind, best_err = cand_kind, cand_err
    if best_kind == "cylinder": return cylinder(role, cx, cy, r_cyl, z0, z1)
    if best_kind == "cone": return cone(role, cx, cy, r_bot, r_top, z0, z1)
    if best_kind == "ellipsoid": return ellipsoid(role, cx, cy, r_ell, r_ell, z0, z1)
    return dome(role, cx, cy, r_dome, r_dome, z0, z1, up=(best_kind == "dome_up"))

def _trim_pole_stub(pts: np.ndarray, shade_pts: np.ndarray, z_s0: float) -> tuple[np.ndarray, float]:
    """Advance shade bottom z_s0 past any narrow stem/pole points included in the transition bin."""
    if len(shade_pts) < 15:
        return shade_pts, z_s0
    med_xy = np.median(shade_pts[:, :2], axis=0)
    d = np.hypot(shade_pts[:, 0] - med_xy[0], shade_pts[:, 1] - med_xy[1])
    if (r90 := float(np.percentile(d, 90))) < 0.08 or len(wide := shade_pts[d >= max(0.06, 0.40 * r90)]) < 12:
        return shade_pts, z_s0
    z_wide0 = float(np.percentile(wide[:, 2], 1.5))
    below_d = d[shade_pts[:, 2] < z_wide0 - 0.005]
    if z_wide0 > z_s0 + 0.02 and len(below_d) >= 2 and float(np.percentile(below_d, 90)) < min(0.05, 0.30 * r90):
        return pts[pts[:, 2] >= z_wide0], z_wide0
    return shade_pts, z_s0

def _disc_and_dome(
    cx: float, cy: float, rx: float, ry: float, z0: float, z1: float, z_split: float,
    cap_rx: float, cap_ry: float, cap_role: str, yaw: float = 0.0, top_src: str = "measured", cap_src: str = "measured",
) -> list[Solid]:
    r_max = max(rx, ry)
    base = cylinder("base", cx, cy, r_max, z_split, z1, source=top_src) if abs(rx - ry) <= 0.15 * r_max else ellipsoid("base", cx, cy, rx, ry, z_split, z1, source=top_src, yaw=yaw)
    return [base, dome(cap_role, cx, cy, cap_rx, cap_ry, z0, z_split, source=cap_src, yaw=yaw, up=False)]

def _panel_plane_xy(points: np.ndarray, facing_deg: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = points[:, :2]
    centre = xy.mean(axis=0)
    normal = np.linalg.eigh((xy - centre).T @ (xy - centre) / max(len(xy), 1))[1][:, 0]
    normal = -normal if float(np.dot(normal, _facing_vectors(facing_deg)[0])) < 0.0 else normal
    return centre, np.array([-normal[1], normal[0]], dtype=float), normal

def _fit_panel_box(pts: np.ndarray, z0: float, z1: float, facing_deg: float | None, role: str, min_w: float = 0.18, min_t: float = 0.015, max_t: float = 0.09) -> tuple[Solid, float, float, float, float, np.ndarray] | None:
    centre_xy, u, normal = _panel_plane_xy(pts, facing_deg)
    rel = pts[:, :2] - centre_xy
    u0, u1 = (float(v) for v in np.percentile(rel @ u, [0.5, 99.5]))
    n0, n1 = (float(v) for v in np.percentile(rel @ normal, [2.0, 98.0]))
    if not (min_w <= (width := u1 - u0) <= 3.80):
        return None
    thick, yaw = _clamp(n1 - n0, min_t, max_t), _canon_yaw(math.atan2(float(u[1]), float(u[0])))
    cx = float(centre_xy[0] + 0.5 * (u0 + u1) * u[0] + 0.5 * (n0 + n1) * normal[0])
    cy = float(centre_xy[1] + 0.5 * (u0 + u1) * u[1] + 0.5 * (n0 + n1) * normal[1])
    return _rect_box(role, cx, cy, width, thick, z0, z1, yaw=yaw), cx, cy, width, thick, normal

def _panel_frame(cx: float, cy: float, w: float, thick: float, z0: float, z1: float, yaw: float, b: float, source: str) -> list[Solid]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [_rect_box("frame", cx + c * du, cy + s * du, bw, thick, bz0, bz1, yaw=yaw, source=source) for du, bw, bz0, bz1 in ((0.0, w, z1 - b, z1), (0.0, w, z0, z0 + b), (-0.5 * w + 0.5 * b, b, z0 + b, z1 - b), (0.5 * w - 0.5 * b, b, z0 + b, z1 - b))]

def _panel_split_height(pts: np.ndarray, z0: float, z1: float, facing_deg: float | None) -> float:
    if z1 - z0 < 0.22:
        return z0
    u_vals = pts[:, :2] @ _panel_plane_xy(pts, facing_deg)[1]
    total_w, edges = float(np.percentile(u_vals, 99) - np.percentile(u_vals, 1)), np.linspace(z0, z1, max(int(math.ceil((z1 - z0) / 0.025)), 4) + 1)
    for i in range(len(edges) - 1):
        if len(sl := u_vals[(pts[:, 2] >= edges[i] - 0.01) & (pts[:, 2] <= edges[i + 1] + 0.01)]) >= 3 and float(np.percentile(sl, 97) - np.percentile(sl, 3)) >= 0.65 * total_w:
            return float(edges[i])
    return z0

def _split_canopy_and_body(points: np.ndarray, ceiling_z: float | None) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    canopy, body = (points[points[:, 2] >= ceiling_z - 0.08], points[points[:, 2] < ceiling_z - 0.08]) if ceiling_z is not None and _z_bounds(points)[1] >= ceiling_z - 0.12 else (None, points)
    if canopy is not None and (len(canopy) < 5 or len(body) < 10):
        canopy, body = None, points
    bz0, bz1 = _z_bounds(body)
    if bz1 - bz0 > 0.18 and len(body) >= 20:
        edges, spans = _slice_spans(body, bz0, bz1, 0.04, 4, 40)
        cord_cut = bz1
        for i in range(len(spans) - 1, 0, -1):
            if spans[i] <= 0.065: cord_cut = float(edges[i])
            else: break
        if bz1 - cord_cut >= 0.08 and cord_cut - bz0 >= 0.05 and len(shade := body[body[:, 2] <= cord_cut]) >= 10:
            return canopy, cord if len(cord := body[body[:, 2] > cord_cut]) >= 3 else None, shade
    return canopy, None, body


def fit_pendant_light(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 3.5:
        return None
    z1 = _z_bounds(pts)[1]
    canopy_pts, cord_pts, body_pts = _split_canopy_and_body(pts, ceiling_z)
    bz0, bz1 = _z_bounds(body_pts)
    clusters = _xy_clusters(body_pts[body_pts[:, 2] <= bz0 + max(0.65 * (bz1 - bz0), 0.15)], cell=0.05, min_points=10)
    if len(clusters) >= 2 and min(math.hypot(*(np.median(clusters[i][:, :2], axis=0) - np.median(clusters[j][:, :2], axis=0))) for i in range(min(len(clusters), 4)) for j in range(i + 1, min(len(clusters), 4))) >= 0.14:
        solids: list[Solid] = []
        top_pts = canopy_pts if canopy_pts is not None else pts[pts[:, 2] >= max(z1 - 0.08, bz1 + 0.05)]
        if len(top_pts) >= 8 and (cr := _fit_rect_2d(top_pts[:, :2])) is not None:
            cz0, cz1 = _z_bounds(top_pts)
            bar_z0 = min(cz0, (cz1 := _ceiling_top(cz1, ceiling_z)[0]) - 0.025)
            solids.append(_rbox("bar", cr, bar_z0, cz1))
        elif ceiling_z is not None and (br := _fit_rect_2d(pts[:, :2])) is not None:
            solids.append(_rect_box("bar", br.cx, br.cy, br.sx, 0.08, bar_z0 := float(ceiling_z) - 0.03, float(ceiling_z), yaw=br.yaw, source="prior"))
        else:
            bar_z0 = float(ceiling_z - 0.03) if ceiling_z is not None else bz1 + 0.15
        max_s = min(len(clusters), 4)
        pool = cand if len(cand := body_pts[body_pts[:, 2] < bar_z0 - 0.02]) >= max_s * 8 else body_pts
        nearest = np.argmin(np.linalg.norm(pool[:, None, :2] - np.asarray([np.median(c[:, :2], axis=0) for c in clusters[:max_s]])[None, :, :], axis=2), axis=1)
        for idx in range(max_s):
            cl = mem if len(mem := pool[nearest == idx]) >= 8 else clusters[idx]
            sz0, sz1 = _z_bounds(cl)
            solids.append(shade := _fit_any_shade(cl, sz0, max(sz1, sz0 + 0.02)))
            if bar_z0 > shade.z1 + 0.015 and len(solids) < MAX_SOLIDS:
                solids.append(cylinder("cord", shade.cx, shade.cy, 0.006, shade.z1, bar_z0, source="prior"))
        return solids[:MAX_SOLIDS]
    sz0, sz1 = _z_bounds(body_pts)
    solids = [shade := _fit_any_shade(body_pts, sz0, max(sz1, sz0 + 0.02))]
    if shade.kind == "dome" and not shade.up and 0.60 * (r_eq := 0.5 * (shade.rx + shade.ry)) <= shade.height <= 1.35 * r_eq:
        if (z_top := min(shade.z1 + r_eq, float(ceiling_z)) if ceiling_z is not None else shade.z1 + r_eq) > shade.z1 + 0.015:
            solids.append(dome("shade", shade.cx, shade.cy, shade.rx, shade.ry, shade.z1, z_top, source="prior", yaw=shade.yaw, up=True))
    shade_top, scx, scy, canopy_z0 = max(s.z1 for s in solids), shade.cx, shade.cy, None
    if canopy_pts is not None:
        cz0, cz1 = _z_bounds(canopy_pts); cz1, _ = _ceiling_top(cz1, ceiling_z)
        solids.insert(0, _fit_cap_or_base("canopy", canopy_pts, canopy_z0 := min(cz0, cz1 - 0.02), cz1, 0.03, 0.25))
    elif ceiling_z is not None and ceiling_z > shade_top + 0.04:
        solids.insert(0, cylinder("canopy", scx, scy, 0.06, canopy_z0 := float(ceiling_z) - 0.03, float(ceiling_z), source="prior"))
    if canopy_z0 is not None and canopy_z0 > shade_top + 0.01:
        solids.insert(1, _vertical_cyl("cord", cord_pts, shade_top, canopy_z0, scx, scy, 0.006, 0.005, 0.025, fix_xy=True))
    return solids[:MAX_SOLIDS]

def _fit_track_system(points: np.ndarray, ceiling_z: float | None) -> list[Solid] | None:
    z0, z1 = _z_bounds(points); z1, top_src = _ceiling_top(z1, ceiling_z)
    h, rect = z1 - z0, _fit_rect_2d(points[:, :2])
    if h < 0.06 or rect is None or rect.sx / max(rect.sy, 1e-6) < 2.2 or rect.sx < 0.45:
        return None
    rail_cut = z1 - min(0.06, 0.35 * h)
    if len(clusters := _xy_clusters(points[points[:, 2] < rail_cut], cell=0.04, min_points=6)) < 2:
        return None
    rail_pts = points[points[:, 2] >= rail_cut]
    rr = (_fit_rect_2d(rail_pts[:, :2]) if len(rail_pts) >= 8 else rect) or rect
    rail_z0 = min(rail_cut, z1 - 0.025)
    solids = [_rect_box("track", rr.cx, rr.cy, rr.sx, _clamp(rr.sy, 0.03, 0.12), rail_z0, z1, yaw=rr.yaw, source=top_src if len(rail_pts) >= 6 else "prior")]
    for cl in clusters[: MAX_SOLIDS - 1]:
        hz0, hz1 = _z_bounds(cl); hz1 = min(max(hz1, rail_z0), z1)
        solids.append(_fit_any_shade(cl, hz0 if hz1 - hz0 >= 0.02 else hz1 - 0.06, hz1, role="head"))
    return solids[:MAX_SOLIDS]

def fit_ceiling_lamp(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 3.5:
        return None
    if (track := _fit_track_system(pts, ceiling_z)) is not None:
        return track
    z0, z1 = _z_bounds(pts); z1, _ = _ceiling_top(z1, ceiling_z); z0 = z1 - 0.03 if z1 - z0 < 0.02 else z0
    if z1 - z0 >= 0.035:
        shade = _fit_any_shade(pts, z0, z1, role="diffuser")
        if shade.kind != "cylinder":
            if shade.kind == "box": shade.role = "panel"
            return [shade]
        cx, cy, rx, ry, yaw = shade.cx, shade.cy, shade.radius, shade.radius, 0.0
    else:
        shape, geom = _classify_xy_2d(pts[:, :2])
        if shape == "rect":
            assert isinstance(geom, _RectFit); return [_rbox("panel", geom, z0, z1)]
        cx, cy, rx, ry, yaw = (geom.cx, geom.cy, 0.5 * geom.sx, 0.5 * geom.sy, geom.yaw) if isinstance(geom, _RectFit) else (*geom[:2], geom[2], geom[2], 0.0)
    d_all, r_max = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy), max(rx, ry)
    in_z, out_z = pts[d_all <= 0.45 * r_max, 2], pts[d_all >= 0.70 * r_max, 2]
    if (h := z1 - z0) >= 0.035 and len(in_z) >= 4 and len(out_z) >= 4 and float(np.median(out_z)) - float(np.median(in_z)) >= 0.012:
        return _disc_and_dome(cx, cy, rx, ry, z0, z1, z1 - _clamp(0.35 * h, 0.015, 0.035), rx * 0.92, ry * 0.92, "diffuser", yaw=yaw)
    return [dome("diffuser", cx, cy, rx, ry, z0, z1, yaw=yaw, up=False) if abs(rx - ry) > 0.20 * r_max else cylinder("base", cx, cy, r_max, z0, z1)]

def fit_spotlight(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None or not (0.025 <= max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) <= 0.60):
        return None
    z0, z1 = _z_bounds(pts); z1, _ = _ceiling_top(z1, ceiling_z, snap_gap=0.06)
    if (drop := z1 - z0) < 0.015: z0, drop = z1 - 0.025, 0.025
    if drop <= 0.055:
        shape, geom = _classify_xy_2d(pts[:, :2])
        if shape == "rect":
            assert isinstance(geom, _RectFit); b = _clamp(0.18 * min(geom.sx, geom.sy), 0.01, 0.03)
            return [extrusion("trim", _frame_poly(geom.cx, geom.cy, geom.sx, geom.sy, geom.yaw, b), z1 - 0.015, z1),
                    _rect_box("body", geom.cx, geom.cy, max(geom.sx - 2 * b, 0.02), max(geom.sy - 2 * b, 0.02), z0, z1, yaw=geom.yaw)]
        cx, cy, r_raw = (geom.cx, geom.cy, 0.5 * max(geom.sx, geom.sy)) if isinstance(geom, _RectFit) else geom
        r_out = _clamp(r_raw, 0.025, 0.22); r_in = _clamp(0.72 * r_out, 0.018, 0.85 * r_out)
        return [extrusion("trim", _ring_poly(cx, cy, r_out, r_in), z1 - _clamp(0.35 * drop, 0.010, 0.022), z1), cylinder("body", cx, cy, r_in, z0, z1)]
    body = _fit_any_shade(pts, z0, z1, role="body")
    if body.kind == "box": return [body]
    top_pts, low_pts = pts[pts[:, 2] >= z1 - 0.025], pts[pts[:, 2] < z1 - 0.025]
    if len(top_pts) >= 5 and len(low_pts) >= 6:
        r_top = float(np.percentile(np.hypot(top_pts[:, 0] - body.cx, top_pts[:, 1] - body.cy), 88))
        r_low = float(np.median(np.hypot(low_pts[:, 0] - body.cx, low_pts[:, 1] - body.cy)))
        if r_top > 1.25 * r_low and 0.025 <= r_top <= 0.22:
            r_in = _clamp(r_low, 0.018, 0.85 * r_top)
            return [extrusion("trim", _ring_poly(body.cx, body.cy, r_top, r_in), z1 - _clamp(0.35 * drop, 0.010, 0.022), z1), cylinder("body", body.cx, body.cy, r_in, z0, z1)]
    return [body]

def fit_floor_lamp(points: np.ndarray) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=15)) is None or not (0.65 <= (height := (z1 := (zb := _z_bounds(pts, snap_floor=True))[1]) - (z0 := zb[0])) <= 2.80):
        return None
    z_s0 = _find_top_band(pts, z0, z1, 0.05, 8, 30, 0.40, 0.08, 0.85, 0.55)[1]
    z_s0 = z_s0 if z1 - z_s0 >= 0.08 else max(z0 + 0.55 * height, z1 - 0.35)
    if len(shade_pts := pts[pts[:, 2] >= z_s0]) < 8:
        shade_pts = pts[pts[:, 2] >= z1 - 0.35]; z_s0 = float(shade_pts[:, 2].min())
    shade_pts, z_s0 = _trim_pole_stub(pts, shade_pts, z_s0)
    shade = _fit_any_shade(shade_pts, z_s0, z1)
    scx, scy, sb = shade.cx, shade.cy, shade.outline().bounds
    if len(base_pts := pts[pts[:, 2] <= 0.18]) >= 8:
        bz0, bz1 = _z_bounds(base_pts, snap_floor=True)
        base = _fit_cap_or_base("base", base_pts, bz0, _clamp(bz1, bz0 + 0.015, bz0 + 0.08), 0.07, 0.45)
    else:
        base = cylinder("base", float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), _clamp(0.175 * ((sb[2] - sb[0]) + (sb[3] - sb[1])), 0.12, 0.30), 0.0, 0.03, source="prior")
    solids: list[Solid] = [base]
    if shade.z0 > base.z1 + 0.02:
        pole = _vertical_cyl("pole", pts[(pts[:, 2] > base.z1 + 0.03) & (pts[:, 2] < shade.z0 - 0.03)], base.z1, shade.z0, base.cx, base.cy, 0.018, 0.010, 0.040, min_pts=5)
        if (off := math.hypot(scx - pole.cx, scy - pole.cy)) > 0.12:
            pole.z1 = (arm_z := max(shade.z1, shade.z0 + 0.02))
            solids.extend([pole, _rect_box("arm", 0.5 * (pole.cx + scx), 0.5 * (pole.cy + scy), off, 2.0 * pole.radius, arm_z - 0.02, arm_z, yaw=math.atan2(scy - pole.cy, scx - pole.cx), source="prior")])
        else:
            solids.append(pole)
    return [*solids, shade][:MAX_SOLIDS]

def fit_table_lamp(points: np.ndarray) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or not (0.10 <= (z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0]) <= 1.00) or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 0.80:
        return None
    split_idx, z_split = _find_top_band(pts, z0, z1, 0.03, 4, 15, 0.55, 0.0, 1.0, 0.5, min_pts=2)
    if split_idx >= 1 and z_split - z0 >= 0.04 and z1 - z_split >= 0.06:
        high_pts, z_split = _trim_pole_stub(pts, pts[pts[:, 2] >= z_split], z_split)
        if len(low_pts := pts[pts[:, 2] <= z_split]) >= 5 and len(high_pts) >= 6:
            cx, cy, r_low = _radial_core(low_pts, 88.0, 0.025, 0.25)
            base_h = min(0.04, 0.35 * (z_split - z0))
            solids: list[Solid] = [cylinder("base", cx, cy, r_low, z0, z0 + base_h)]
            if z_split > z0 + base_h + 0.02:
                solids.append(_vertical_cyl("stem", low_pts[low_pts[:, 2] > z0 + base_h], z0 + base_h, z_split, cx, cy, 0.35 * r_low, 0.012, r_low, min_pts=3, fix_xy=True))
            return [*solids, _fit_any_shade(high_pts, z_split, z1)]
    return [_fit_any_shade(pts, z0, z1)]

def fit_wall_lamp(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None or not (0.03 <= (z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0]) <= 1.50) or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 1.20:
        return None
    along = pts[:, :2] @ _facing_vectors(facing_deg)[1]
    if (b_max := float(np.percentile(along, 98))) - float(np.percentile(along, 2)) >= 0.10:
        wall_pts, shade_pts = pts[along >= b_max - 0.04], pts[along < b_max - 0.03]
        if len(wall_pts) >= 5 and len(shade_pts) >= 6:
            wz0, wz1 = _z_bounds(wall_pts); sz0, sz1 = _z_bounds(shade_pts)
            return [*([_rbox("bracket", wr, wz0, max(wz1, wz0 + 0.02))] if (wr := _fit_rect_2d(wall_pts[:, :2])) is not None else []), _fit_any_shade(shade_pts, sz0, max(sz1, sz0 + 0.02))]
    return [_fit_any_shade(pts, z0, max(z1, z0 + 0.02))]

def _fit_detector_or_sprinkler(points: np.ndarray, ceiling_z: float | None, max_r: float, def_r: float) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None or not (0.015 <= max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) <= 2.4 * max_r):
        return None
    z0, z1 = _z_bounds(pts); z1, top_src = _ceiling_top(z1, ceiling_z, snap_gap=0.08)
    if (h := z1 - z0) > 0.25:
        return None
    cap_src = "prior" if h < 0.022 else "measured"
    if h < 0.022: z0, h = z1 - 0.032, 0.032
    z_split = z1 - 0.55 * h
    if (axis := _slice_circle_axis(pts, z0, z1)) is not None:
        cx, cy = axis
        r = _clamp(float(np.median(np.hypot(hi[:, 0] - cx, hi[:, 1] - cy))) if len(hi := pts[pts[:, 2] >= z_split]) >= 4 else float(np.percentile(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy), 88)), 0.015, max_r)
    else:
        cx, cy, r = _radial_core(pts, 90.0, 0.015, def_r)
    r_cap = _clamp(float(np.percentile(np.hypot(low[:, 0] - cx, low[:, 1] - cy), 88)), 0.35 * r, r) if len(low := pts[pts[:, 2] <= z_split]) >= 4 else 0.70 * r
    return _disc_and_dome(cx, cy, r, r, z0, z1, z_split, r_cap, r_cap, "cap", top_src=top_src, cap_src=cap_src)

def fit_smoke_detector(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    return _fit_detector_or_sprinkler(points, ceiling_z, max_r=0.14, def_r=0.055)

def fit_sprinkler(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    return _fit_detector_or_sprinkler(points, ceiling_z, max_r=0.08, def_r=0.03)

def fit_ventilation_grille(points: np.ndarray, ceiling_z: float | None = None, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 3.0 or ((z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0])) > 2.5:
        return None
    vecs = np.linalg.eigh((pts - pts.mean(axis=0)).T @ (pts - pts.mean(axis=0)) / max(len(pts), 1))[1]
    if abs(float(vecs[2, 0])) >= 0.65 or (ceiling_z is not None and abs(float(ceiling_z) - z1) <= 0.15 and z1 - z0 <= 0.18):
        z1, _ = _ceiling_top(z1, ceiling_z, snap_gap=0.08); z0 = z1 - 0.025 if z1 - z0 < 0.015 else z0
        shape, geom = _classify_xy_2d(pts[:, :2])
        if shape == "circle":
            cx, cy, r = geom if isinstance(geom, tuple) else (geom.cx, geom.cy, 0.5 * max(geom.sx, geom.sy))
            r_out = _clamp(r, 0.05, 0.70)
            return [extrusion("frame", _ring_poly(cx, cy, r_out, 0.72 * r_out), z0, z1), cone("diffuser", cx, cy, 0.396 * r_out, 0.612 * r_out, z0, z1, source="prior")]
        assert isinstance(geom, _RectFit)
        sx, sy = _clamp(geom.sx, 0.10, 2.50), _clamp(geom.sy, 0.08, 2.50); b = _clamp(0.08 * min(sx, sy), 0.015, 0.045)
        solids: list[Solid] = [extrusion("frame", _frame_poly(geom.cx, geom.cy, sx, sy, geom.yaw, b), z0, z1)]
        if (iy := sy - 2.0 * b) > 0.04 and (ix := sx - 2.0 * b) > 0.04:
            n_l, c, s = int(_clamp(round(iy / 0.06), 2, 5)), math.cos(geom.yaw), math.sin(geom.yaw)
            solids.extend(_rect_box("louver", geom.cx - s * float(o), geom.cy + c * float(o), ix, 0.01, z0 + 0.003, z1 - 0.003, yaw=geom.yaw, source="prior")
                          for o in (np.array([0.0]) if n_l == 1 else np.linspace(-0.5 * iy + iy / (n_l + 1), 0.5 * iy - iy / (n_l + 1), n_l)))
        return solids[:MAX_SOLIDS]
    if (fitted := _fit_panel_box(pts, z0, max(z1, z0 + 0.08), facing_deg, role="frame", min_w=0.10, min_t=0.02, max_t=0.08)) is None:
        return None
    panel, cx, cy, width, thick, _ = fitted; b = _clamp(0.08 * min(width, panel.height), 0.015, 0.045)
    solids = _panel_frame(cx, cy, width, thick, panel.z0, panel.z1, panel.yaw, b, source="measured")
    if (ih := panel.height - 2.0 * b) > 0.04 and (iw := max(width - 2.0 * b, 0.03)):
        n_l = int(_clamp(round(ih / 0.055), 2, 5))
        solids.extend(_rect_box("louver", cx, cy, iw, thick * 0.8, float(lz) - 0.005, float(lz) + 0.005, yaw=panel.yaw, source="prior") for lz in np.linspace(panel.z0 + b + ih / (n_l + 1), panel.z1 - b - ih / (n_l + 1), n_l))
    return solids[:MAX_SOLIDS]

def fit_projector(points: np.ndarray, ceiling_z: float | None = None, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 1.20 or ((z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0])) > 0.80:
        return None
    mount_pts, body_pts = None, pts
    if ceiling_z is not None and z1 >= ceiling_z - 0.08 and z1 - z0 > 0.16:
        for z_cut in np.linspace(z0, z1, 8)[-2:0:-1]:
            if len(sl := pts[pts[:, 2] >= z_cut]) >= 3 and max(float(np.ptp(sl[:, 0])), float(np.ptp(sl[:, 1]))) <= 0.12 and len(pts[pts[:, 2] < z_cut]) >= 10:
                mount_pts, body_pts = sl, pts[pts[:, 2] < z_cut]; break
    bz0, bz1 = _z_bounds(body_pts); bz1 = bz0 + 0.08 if bz1 - bz0 < 0.04 else bz1
    if (rect := _fit_rect_2d(body_pts[:, :2])) is None:
        return None
    sx, sy = _clamp(rect.sx, 0.14, 0.85), _clamp(rect.sy, 0.12, 0.75); r_c = _clamp(0.10 * min(sx, sy), 0.002, 0.45 * min(sx, sy))
    rounded = affinity.rotate(shapely_box(rect.cx - 0.5 * sx + r_c, rect.cy - 0.5 * sy + r_c, rect.cx + 0.5 * sx - r_c, rect.cy + 0.5 * sy - r_c).buffer(r_c, quad_segs=4), rect.yaw, origin=(rect.cx, rect.cy), use_radians=True)
    c, s, front = math.cos(rect.yaw), math.sin(rect.yaw), _facing_vectors(facing_deg)[0]
    f_dir, f_half = max(((np.array([c, s]), 0.5 * sx), (np.array([-c, -s]), 0.5 * sx), (np.array([-s, c]), 0.5 * sy), (np.array([s, -c]), 0.5 * sy)), key=lambda it: float(np.dot(it[0], front)))
    r_lens, lcz = _clamp(0.28 * (bz1 - bz0), 0.025, 0.055), 0.5 * (bz0 + bz1)
    solids = [extrusion("body", rounded, bz0, bz1), ellipsoid("lens", rect.cx + float(f_dir[0]) * (f_half - 0.1 * r_lens), rect.cy + float(f_dir[1]) * (f_half - 0.1 * r_lens), r_lens, r_lens, lcz - r_lens, lcz + r_lens, source="prior", yaw=rect.yaw)]
    if ceiling_z is not None and ceiling_z > bz1 + 0.02:
        solids.append(_vertical_cyl("mount", mount_pts, bz1, float(ceiling_z), rect.cx, rect.cy, 0.022, 0.015, 0.05, min_pts=3, pct=85.0))
    return solids[:MAX_SOLIDS]

def fit_television(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or not (0.14 <= (z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0]) <= 2.40) or (fitted := _fit_panel_box(pts, z0, z1, facing_deg, role="screen", min_w=0.25)) is None:
        return None
    panel, cx, cy, width, thick, _ = fitted
    return [panel, *_panel_frame(cx, cy, width, thick + 0.006, z0, z1, panel.yaw, _clamp(0.022 * min(width, z1 - z0), 0.010, 0.028), source="prior")]

def fit_monitor(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or not (0.14 <= (z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0]) <= 1.50):
        return None
    z_p0 = _panel_split_height(pts, z0, z1, facing_deg)
    panel_pts, z_p0 = (cand, z_p0) if len(cand := pts[pts[:, 2] >= z_p0 - 0.01]) >= 8 else (pts, z0)
    if (fitted := _fit_panel_box(panel_pts, z_p0, z1, facing_deg, role="screen", min_w=0.20)) is None:
        return None
    panel, cx, cy, width, thick, normal = fitted; below = pts[pts[:, 2] < z_p0]
    foot_pts, stand_pts = (below[below[:, 2] <= z0 + 0.05], below[below[:, 2] > z0 + 0.05]) if len(below) else (np.empty((0, 3)), np.empty((0, 3)))
    if len(foot_pts) >= 5:
        fz0, fz1 = _z_bounds(foot_pts); fz1 = _clamp(fz1, fz0 + 0.012, fz0 + 0.04)
        base = _rect_box("base", fr.cx, fr.cy, _clamp(fr.sx, 0.12, 0.70 * width + 0.10), _clamp(fr.sy, 0.10, 0.35), fz0, fz1, yaw=fr.yaw) if (fr := _fit_rect_2d(foot_pts[:, :2])) else _rect_box("base", cx, cy, _clamp(0.45 * width, 0.15, 0.40), 0.18, fz0, fz1, yaw=panel.yaw)
    else:
        bz0 = max(0.0, z_p0 - (0.10 if z_p0 > 0.25 else 0.08))
        base = _rect_box("base", cx - float(normal[0]) * 0.02, cy - float(normal[1]) * 0.02, _clamp(0.45 * width, 0.15, 0.40), 0.18, bz0, bz0 + 0.02, yaw=panel.yaw, source="prior")
    solids = [panel, base]
    if z_p0 > base.z1 + 0.01:
        solids.append(_vertical_cyl("stand", stand_pts, base.z1, z_p0, cx - float(normal[0]) * (0.5 * thick + 0.015), cy - float(normal[1]) * (0.5 * thick + 0.015), 0.022, 0.015, 0.05))
    return solids

def fit_laptop(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None or not (0.04 <= (z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0]) <= 0.55) or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 0.70:
        return None
    base_pts, lid_pts = pts[pts[:, 2] <= z0 + 0.04], pts[pts[:, 2] > z0 + 0.035]
    if len(base_pts) >= 6 and (b_rect := _fit_rect_2d(base_pts[:, :2])) is not None:
        bz0, bz1 = _z_bounds(base_pts); bz1 = _clamp(bz1, bz0 + 0.012, bz0 + 0.032); base = _rbox("base", b_rect, bz0, bz1)
        if len(lid_pts) >= 6 and (fitted := _fit_panel_box(lid_pts, bz1, z1, facing_deg, role="screen", min_w=0.18)) is not None:
            return [base, fitted[0]]
        n_cand = np.array([-math.sin(b_rect.yaw), math.cos(b_rect.yaw)])
        n_cand = -n_cand if float(np.dot(n_cand, _facing_vectors(facing_deg)[1])) < 0 else n_cand
        lid_h = max(z1 - bz1, _clamp(0.65 * b_rect.sx, 0.15, 0.30))
        return [base, _rect_box("screen", b_rect.cx + float(n_cand[0]) * (0.5 * b_rect.sy - 0.01), b_rect.cy + float(n_cand[1]) * (0.5 * b_rect.sy - 0.01), b_rect.sx, 0.016, bz1, bz1 + lid_h, yaw=b_rect.yaw, source="measured" if z1 > bz1 + 0.05 else "prior")]
    if len(lid_pts) >= 8 and (fitted := _fit_panel_box(lid_pts, z0 + 0.02, z1, facing_deg, role="screen", min_w=0.18)) is not None:
        lid, cx, cy, width, _, normal = fitted; depth = _clamp(0.68 * width, 0.16, 0.34)
        return [_rect_box("base", cx + float(normal[0]) * (0.5 * depth), cy + float(normal[1]) * (0.5 * depth), width, depth, z0, z0 + 0.02, yaw=lid.yaw, source="prior"), lid]
    return None

def fit_display(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None:
        return None
    z0, z1 = _z_bounds(pts); low = pts[pts[:, 2] <= z0 + 0.045]
    if z1 - z0 <= 0.50 and max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) <= 0.65 and len(low) >= max(6, int(0.25 * len(pts))) and (lr := _fit_rect_2d(low[:, :2])) is not None and lr.sy >= 0.13:
        return fit_laptop(pts, facing_deg)
    return fit_monitor(pts, facing_deg) if z1 - z0 <= 1.25 and _panel_split_height(pts, z0, z1, facing_deg) > z0 + 0.05 else fit_television(pts, facing_deg)

def _kmeans_ellipsoids(crown_pts: np.ndarray, max_k: int = 5) -> list[Solid]:
    def _to_ell(sub: np.ndarray) -> Solid:
        cz0, cz1 = (float(v) for v in np.percentile(sub[:, 2], [3.0, 97.0]))
        if cz1 - cz0 < 0.05: cz0, cz1 = 0.5 * (cz0 + cz1) - 0.03, 0.5 * (cz0 + cz1) + 0.03
        if (rect := _fit_rect_2d(sub[:, :2])) is not None:
            return ellipsoid("crown", rect.cx, rect.cy, _clamp(0.5 * rect.sx, 0.05, 1.30), _clamp(0.5 * rect.sy, 0.05, 1.30), cz0, cz1, yaw=rect.yaw)
        cx, cy, r = _radial_core(sub, 92.0, 0.05, 1.30); return ellipsoid("crown", cx, cy, r, r, cz0, cz1)
    if len(crown_pts) < 28:
        return [_to_ell(crown_pts)]
    best_labels, prev_sse = np.zeros(len(crown_pts), dtype=int), float(((crown_pts - crown_pts.mean(axis=0)) ** 2).sum())
    for k in range(2, max_k + 1):
        seeds = [int(np.argmin(np.linalg.norm(crown_pts - crown_pts.mean(axis=0), axis=1)))]
        for _ in range(1, k): seeds.append(int(np.argmax(np.min([np.linalg.norm(crown_pts - crown_pts[s], axis=1) for s in seeds], axis=0))))
        centers, labels = crown_pts[seeds].copy(), np.zeros(len(crown_pts), dtype=int)
        for _ in range(12):
            labels = np.argmin(np.linalg.norm(crown_pts[:, None, :] - centers[None, :, :], axis=2), axis=1)
            for cid in range(k):
                if (m := crown_pts[labels == cid]).size: centers[cid] = m.mean(axis=0)
        if np.bincount(labels, minlength=k).min() < max(10, int(0.08 * len(crown_pts))) or min(float(np.linalg.norm(centers[i] - centers[j])) for i in range(k) for j in range(i + 1, k)) < 0.14:
            break
        if (sse := float(sum(((crown_pts[labels == cid] - centers[cid]) ** 2).sum() for cid in range(k)))) > 0.60 * prev_sse:
            break
        prev_sse, best_labels = sse, labels
    return [_to_ell(crown_pts[best_labels == cid]) for cid in range(int(best_labels.max()) + 1)]

def fit_plant(points: np.ndarray) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=15)) is None or not (0.14 <= (height := (z1 := (zb := _z_bounds(pts, snap_floor=True))[1]) - (z0 := zb[0])) <= 3.50):
        return None
    n_bins = int(_clamp(round(height / 0.04), 5, 25)); edges = np.linspace(z0, z1, n_bins + 1)
    cx_low, cy_low = (float(v) for v in np.median(pts[pts[:, 2] <= z0 + min(0.30, 0.4 * height), :2], axis=0))
    slice_r = [float(np.percentile(np.hypot(sl[:, 0] - cx_low, sl[:, 1] - cy_low), 88)) if len(sl := pts[(pts[:, 2] >= edges[i]) & (pts[:, 2] <= edges[i + 1])]) >= 3 else 0.0 for i in range(n_bins)]
    pot_idx, base_r = max(int(round(0.28 * n_bins)), 1), max(slice_r[0], 0.05)
    for i in range(1, min(n_bins, max(int(round(0.55 * n_bins)), 2))):
        if slice_r[i] > 0.0 and (slice_r[i] < 0.55 * base_r or slice_r[i] > 1.45 * max(slice_r[:i])):
            pot_idx = i; break
        pot_idx = i + 1
    z_pot_1 = _clamp(float(edges[pot_idx]), z0 + 0.08, z0 + min(0.65, 0.50 * height))
    if len(pot_pts := pts[pts[:, 2] <= z_pot_1]) >= 8:
        pcx, pcy = axis if (axis := _slice_circle_axis(pot_pts, z0, z_pot_1)) is not None else (float(np.median(pot_pts[:, 0])), float(np.median(pot_pts[:, 1])))
        rb_raw, rt_raw, _ = _fit_cone_params(np.hypot(pot_pts[:, 0] - pcx, pot_pts[:, 1] - pcy), pot_pts[:, 2], z0, z_pot_1)
        r_bot, r_top = _clamp(rb_raw, 0.04, 0.45), _clamp(rt_raw, 0.05, 0.50)
        pot = cone("pot", pcx, pcy, 0.80 * r_top if r_bot > 1.15 * r_top else r_bot, r_top, z0, z_pot_1)
    else:
        pcx, pcy, r_top = cx_low, cy_low, _clamp(0.25 * float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))), 0.08, 0.30)
        pot = cone("pot", pcx, pcy, 0.78 * r_top, r_top, z0, z_pot_1, source="prior")
    if len(above := pts[pts[:, 2] > z_pot_1]) < 8:
        return [pot]
    z_crown_0, stem_pts, crown_pts = z_pot_1, np.empty((0, 3)), above
    if z1 - z_pot_1 > 0.15:
        z_crown_0 = next((float(edges[i]) for i in range(pot_idx, n_bins) if slice_r[i] > max(0.08, 0.90 * r_top)), z_pot_1)
        if z_crown_0 > z_pot_1 + 0.04 and len(cand := pts[pts[:, 2] >= z_crown_0]) >= 10:
            stem_pts, crown_pts = pts[(pts[:, 2] > z_pot_1) & (pts[:, 2] < z_crown_0)], cand
    solids = [pot, _vertical_cyl("stem", stem_pts, z_pot_1, z_crown_0, pcx, pcy, 0.022, 0.012, 0.06)] if z_crown_0 > z_pot_1 + 0.03 else [pot]
    return [*solids, *_kmeans_ellipsoids(crown_pts, max_k=5)][:MAX_SOLIDS]

def fit_carton(points: np.ndarray) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None:
        return None
    z0, z1 = _z_bounds(pts, snap_floor=True)
    if not (0.04 <= (height := z1 - z0) <= 2.20) or not (0.06 <= max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) <= 2.60) or (rect_all := _fit_rect_2d(pts[:, :2])) is None:
        return None
    if height >= 0.14 and len(pts) >= 24:
        n_sl, c, s = max(int(math.ceil(height / 0.025)), 4), math.cos(rect_all.yaw), math.sin(rect_all.yaw)
        edges = np.linspace(z0, z1, n_sl + 1); rel = pts[:, :2] - np.array([rect_all.cx, rect_all.cy])
        uv = np.column_stack((c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]))
        areas = [float(np.ptp(sl[:, 0]) * np.ptp(sl[:, 1])) if len(sl := uv[(pts[:, 2] >= edges[i]) & (pts[:, 2] <= edges[i + 1])]) >= 3 else 0.0 for i in range(n_sl)]
        top_idx = n_sl - 1
        while top_idx > 1 and areas[top_idx] < 0.35 * rect_all.sx * rect_all.sy: top_idx -= 1
        z_body = float(edges[top_idx + 1])
        if z1 - z_body >= 0.06 and z_body - z0 >= 0.06 and top_idx < n_sl - 2:
            body_pts, lid_pts = pts[pts[:, 2] <= z_body + 0.015], pts[pts[:, 2] > z_body + 0.015]
            if len(body_pts) >= 10 and len(lid_pts) >= 6 and (br := _fit_rect_2d(body_pts[:, :2])) and (lr := _fit_rect_2d(lid_pts[:, :2])) and min(lr.sx, lr.sy) <= 0.60 * min(br.sx, br.sy):
                return [_rbox("body", br, z0, z_body), _rect_box("lid", lr.cx, lr.cy, max(lr.sx, lr.sy), _clamp(min(lr.sx, lr.sy), 0.015, 0.08), z_body, max(float(np.percentile(lid_pts[:, 2], 98)), z_body + 0.02), yaw=lr.yaw)]
    return [_rbox("body", rect_all, z0, z1)]

def fit_ceiling_fixture(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None:
        return None
    z1, _ = _ceiling_top(_z_bounds(pts)[1], ceiling_z)
    return fit_pendant_light(pts, ceiling_z) if ceiling_z is not None and float(ceiling_z) - z1 > 0.15 else fit_ceiling_lamp(pts, ceiling_z)


_REGISTRY: tuple[tuple[FixtureFitter, tuple[str, ...], bool, bool], ...] = (
    (fit_pendant_light, ("pendant light", "pendelleuchte", "pendant", "pendant lamp", "hängeleuchte", "haengeleuchte", "chandelier", "kronleuchter"), True, False),
    (fit_ceiling_lamp, ("ceiling lamp", "ceiling light", "ceilinglight", "led ceiling light", "deckenleuchte", "deckenlampe", "lamp", "lampe", "light", "leuchte", "track light", "schienensystem"), True, False),
    (fit_ceiling_fixture, ("ceiling fixture", "ceiling mounted fixture", "ceilingobject", "ceiling object", "deckenobjekt"), True, False),
    (fit_spotlight, ("spotlight", "spot", "ceiling spotlight", "downlight", "einbauspot", "aufbauspot", "strahler"), True, False),
    (fit_floor_lamp, ("floor lamp", "stehleuchte", "stehlampe"), False, False),
    (fit_table_lamp, ("table lamp", "desk lamp", "tischleuchte", "tischlampe", "schreibtischlampe"), False, False),
    (fit_wall_lamp, ("wall lamp", "wall light", "sconce", "wandleuchte", "wandlampe"), False, True),
    (fit_smoke_detector, ("smoke detector", "smoke alarm", "rauchmelder"), True, False),
    (fit_sprinkler, ("sprinkler", "sprinklerkopf", "sprinkler head"), True, False),
    (fit_ventilation_grille, ("ventilation grille", "grille", "air vent", "vent", "lüftungsgitter", "lueftungsgitter", "gitter"), True, True),
    (fit_projector, ("projector", "ceiling projector", "beamer", "projektor"), True, True),
    (fit_television, ("television", "tv", "tv set", "flat screen tv", "tv screen", "wall tv", "fernseher"), False, True),
    (fit_monitor, ("monitor", "computer monitor", "computer screen", "desktop monitor"), False, True),
    (fit_laptop, ("laptop", "laptop computer", "notebook"), False, True),
    (fit_display, ("display", "screen", "flat screen", "bildschirm"), False, True),
    (fit_plant, ("plant", "potted plant", "pflanze", "topfpflanze", "zimmerpflanze"), False, False),
    (fit_carton, ("carton", "cardboard box", "karton", "box", "kiste", "crate", "paket", "parcel", "suitcase", "luggage", "koffer", "gepäck", "gepaeck"), False, False),
)
FIXTURES: dict[str, FixtureFitter] = {name: fitter for fitter, names, _, _ in _REGISTRY for name in names}
_FLAGS: dict[str, tuple[bool, bool]] = {name: (c, f) for _, names, c, f in _REGISTRY for name in names}


def fit_fixture(
    points: np.ndarray, footprint: Polygon, semantic: str, label: str = "", *, ceiling_z: float | None = None, facing_deg: float | None = None,
) -> list[Solid] | None:
    """Fit a parametric fixture model to item-frame points; return None when unplausible."""
    del footprint
    for raw in (semantic, label):
        key = str(raw or "").strip().lower().split(" h=")[0].strip()
        if (fitter := FIXTURES.get(key)) is not None:
            use_c, use_f = _FLAGS[key]
            kw = {k: v for k, v, use in (("ceiling_z", ceiling_z, use_c), ("facing_deg", facing_deg, use_f)) if use}
            solids = fitter(points, **kw)
            cleaned = [s for s in solids if s.z1 > s.z0 + 1e-4] if solids else []
            return cleaned[:MAX_SOLIDS] if cleaned else None
    return None
