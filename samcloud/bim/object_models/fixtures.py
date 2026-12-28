# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Parametric fixture models fitted to item-frame point clouds (metres, z above floor)."""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box as shapely_box
from shapely.geometry.polygon import orient

from samcloud.bim.furniture_recon.geometry import Solid, box, cone, cylinder, dome, ellipsoid, extrusion, sample_shape
from samcloud.bim.furniture_recon.metrics import FitMetrics, evaluate
from samcloud.bim.furniture_recon.parametric import _clamp
from samcloud.bim.object_models.fixture_groups import GroupFitOps, fit_light_groups

MAX_SOLIDS = 16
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
    if len(pts) >= 4:
        d3 = cKDTree(pts).query(pts, k=4)[0][:, 3]
        if len(kept := pts[d3 <= 0.06]) >= min_points:
            pts = kept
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

def _xy_clusters(points: np.ndarray, cell: float = 0.05, min_points: int = 8, *, diag: bool = True) -> list[np.ndarray]:
    if len(points) < min_points:
        return []
    idx = np.floor((points[:, :2] - (points[:, :2].min(axis=0) - cell)) / cell).astype(np.int64)
    occ = np.zeros((int(idx[:, 0].max()) + 3, int(idx[:, 1].max()) + 3), dtype=bool)
    occ[idx[:, 0], idx[:, 1]] = True
    struct = np.ones((3, 3), dtype=bool) if diag else ndimage.generate_binary_structure(2, 1)
    labels, count = ndimage.label(occ, structure=struct)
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

def _axis_directions(pts: np.ndarray) -> np.ndarray:
    angles = np.arange(12, dtype=float) * (math.pi / 12.0)
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    if len(pts) >= 3:
        xy = pts[:, :2] - pts[:, :2].mean(axis=0)
        evecs = np.linalg.eigh((xy.T @ xy) / len(xy))[1]
        dirs = np.vstack((dirs, evecs.T))
    return dirs


def _has_sector_coverage(pts: np.ndarray, cx: float, cy: float, min_frac: float = 0.60) -> bool:
    if len(pts) < 8:
        return False
    if min_frac <= 0.0:
        return True
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    sec = np.floor((ang + math.pi) / (2.0 * math.pi) * 12.0).astype(int) % 12
    counts = np.bincount(sec, minlength=12)
    min_cnt = max(1, len(pts) // 50)
    if int(np.count_nonzero(counts >= min_cnt)) / 12.0 < min_frac:
        return False
    kept_ang = np.sort(ang[counts[sec] >= min_cnt])
    if len(kept_ang) < 8:
        return False
    gaps = np.diff(np.append(kept_ang, kept_ang[0] + 2.0 * math.pi))
    return (2.0 * math.pi - float(gaps[gaps > 0.55].sum())) >= min(min_frac, 0.56) * 2.0 * math.pi


def _max_circle_radius(pts: np.ndarray, cx: float, cy: float, margin: float = 0.03) -> float:
    del cx, cy
    if len(pts) < 3:
        return 0.0
    dirs = _axis_directions(pts)
    proj = pts[:, :2] @ dirs.T
    max_span = float(np.max(proj.max(axis=0) - proj.min(axis=0)))
    return max(0.0, 0.5 * max_span + margin)


def _clamp_rect_to_pts(rect: _RectFit, xy: np.ndarray, margin: float = 0.04) -> _RectFit:
    if len(xy) < 3:
        return rect
    c, s = math.cos(rect.yaw), math.sin(rect.yaw)
    rel = xy - np.array([rect.cx, rect.cy], dtype=float)
    u = c * rel[:, 0] + s * rel[:, 1]
    v = -s * rel[:, 0] + c * rel[:, 1]
    u_lo, u_hi = float(u.min()), float(u.max())
    v_lo, v_hi = float(v.min()), float(v.max())
    nu0, nu1 = max(-0.5 * rect.sx, u_lo - margin), min(0.5 * rect.sx, u_hi + margin)
    nv0, nv1 = max(-0.5 * rect.sy, v_lo - margin), min(0.5 * rect.sy, v_hi + margin)
    if nu1 <= nu0 or nv1 <= nv0:
        return rect
    du, dv = 0.5 * (nu0 + nu1), 0.5 * (nv0 + nv1)
    return _RectFit(
        rect.cx + c * du - s * dv, rect.cy + s * du + c * dv,
        max(nu1 - nu0, 0.01), max(nv1 - nv0, 0.01), rect.yaw, rect.corner_p95, rect.outside_ell_frac,
    )


def _elongated_or_box(role: str, bpts: np.ndarray, rect: _RectFit, z0: float, z1: float) -> Solid:
    long_s, short_s = max(rect.sx, rect.sy), min(rect.sx, rect.sy)
    if long_s / max(short_s, 1e-6) >= 1.6 and len(bpts) >= 6:
        c, s = math.cos(rect.yaw), math.sin(rect.yaw)
        rel_b = bpts - np.array([rect.cx, rect.cy], dtype=float)
        u_b = c * rel_b[:, 0] + s * rel_b[:, 1]
        v_b = -s * rel_b[:, 0] + c * rel_b[:, 1]
        if rect.sy > rect.sx:
            u_b, v_b = v_b, u_b
        r_stad, half_str = 0.5 * short_s, 0.5 * (long_s - short_s)
        err_stad = float(np.median(np.abs(np.hypot(np.maximum(np.abs(u_b) - half_str, 0.0), v_b) - r_stad)))
        err_rect = _rect_boundary_dist(bpts, rect)
        if err_stad < 0.90 * err_rect and err_stad < 0.025:
            ang = rect.yaw if rect.sx >= rect.sy else rect.yaw + 0.5 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            p0 = (rect.cx - ca * half_str, rect.cy - sa * half_str)
            p1 = (rect.cx + ca * half_str, rect.cy + sa * half_str)
            return extrusion(role, LineString([p0, p1]).buffer(r_stad, quad_segs=6), z0, z1)
    return _rbox(role, rect, z0, z1)


def _is_filled_cluster(pts: np.ndarray, cx: float, cy: float, z0: float, z1: float) -> bool:
    if len(pts) < 20:
        return False
    p3, p97 = (float(v) for v in np.percentile(pts[:, 2], [3.0, 97.0]))
    cz, half_h = 0.5 * (p3 + p97), 0.5 * max(p97 - p3, z1 - z0, 0.02)
    mid = pts[np.abs(pts[:, 2] - cz) <= 0.35 * half_h]
    if len(mid) < 12:
        return False
    d_mid = np.hypot(mid[:, 0] - cx, mid[:, 1] - cy)
    r95 = float(np.percentile(d_mid, 95.0))
    return r95 > 0.03 and float(np.mean(d_mid < 0.70 * r95)) >= 0.15


def _solid_xy_overhang(pts: np.ndarray, solid: Solid) -> float:
    if len(pts) < 3:
        return 0.0
    if solid.kind == "box" or (solid.kind in ("ellipsoid", "dome") and abs(solid.rx - solid.ry) > 1e-4):
        hx, hy = (0.5 * solid.sx, 0.5 * solid.sy) if solid.kind == "box" else (solid.rx, solid.ry)
        c, s_ang = math.cos(solid.yaw), math.sin(solid.yaw)
        axes = np.array([[c, s_ang], [-s_ang, c]], dtype=float)
        proj = (pts[:, :2] - np.array([solid.cx, solid.cy], dtype=float)) @ axes.T
        p_min, p_max = proj.min(axis=0), proj.max(axis=0)
        return float(max(p_min[0] + hx, hx - p_max[0], p_min[1] + hy, hy - p_max[1], 0.0))
    if solid.kind in ("cylinder", "cone", "ellipsoid", "dome"):
        r = solid.radius if solid.kind == "cylinder" else (max(solid.r_bottom, solid.r_top) if solid.kind == "cone" else max(solid.rx, solid.ry))
        in_z = (pts[:, 2] >= solid.z0 - 0.01) & (pts[:, 2] <= solid.z1 + 0.01)
        in_r = np.hypot(pts[:, 0] - solid.cx, pts[:, 1] - solid.cy) <= r + 0.05
        sub = pts[in_z & in_r]
        if len(sub) < 3:
            return 2.0 * r
        dirs = _axis_directions(sub)
        proj = sub[:, :2] @ dirs.T
        max_span = float(np.max(proj.max(axis=0) - proj.min(axis=0)))
        # Callers compare against 0.04 m; map diameter <= max_span + 0.06 m to the 0.04 m threshold.
        return max(0.0, 2.0 * r - max_span - 0.02)
    poly = solid.outline()
    if poly.is_empty:
        return 0.0
    ring = np.asarray(poly.exterior.coords, dtype=float)[:-1]
    axes_list = list(_axis_directions(pts))
    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type == "Polygon":
        mc = np.asarray(mrr.exterior.coords, dtype=float)[:4]
        for e in (mc[1] - mc[0], mc[2] - mc[1]):
            if (el := float(np.hypot(*e))) > 1e-6:
                axes_list.append(e / el)
    axes_arr = np.asarray(axes_list, dtype=float)
    p_ring = ring @ axes_arr.T
    p_pts = pts[:, :2] @ axes_arr.T
    p_min = p_pts.min(axis=0)
    p_max = p_pts.max(axis=0)
    return float(max(float(np.max(p_min - p_ring.min(axis=0))), float(np.max(p_ring.max(axis=0) - p_max)), 0.0))


def points_inside_solid(pts: np.ndarray, solid: Solid) -> np.ndarray:
    """Return boolean mask of ``pts`` located inside ``solid``."""
    z = pts[:, 2]
    in_z = (z >= solid.z0) & (z <= solid.z1)
    if not np.any(in_z):
        return in_z
    if solid.kind == "cylinder":
        return in_z & (((pts[:, 0] - solid.cx) ** 2 + (pts[:, 1] - solid.cy) ** 2) <= solid.radius ** 2)
    if solid.kind == "cone":
        t = np.clip((z - solid.z0) / max(solid.height, 1e-6), 0.0, 1.0)
        r_t = (1.0 - t) * solid.r_bottom + t * solid.r_top
        return in_z & (((pts[:, 0] - solid.cx) ** 2 + (pts[:, 1] - solid.cy) ** 2) <= r_t ** 2)
    c, s_ang = math.cos(solid.yaw), math.sin(solid.yaw)
    dx, dy = pts[:, 0] - solid.cx, pts[:, 1] - solid.cy
    u, v = c * dx + s_ang * dy, -s_ang * dx + c * dy
    if solid.kind == "box":
        return in_z & (np.abs(u) <= 0.5 * solid.sx) & (np.abs(v) <= 0.5 * solid.sy)
    if solid.kind in ("ellipsoid", "dome"):
        h = max(solid.height, 1e-6)
        tz = (2.0 * (z - solid.z0) / h - 1.0) if solid.kind == "ellipsoid" else (((z - solid.z0) / h) if solid.up else ((solid.z1 - z) / h))
        return in_z & (((u / max(solid.rx, 1e-6)) ** 2 + (v / max(solid.ry, 1e-6)) ** 2 + tz ** 2) <= 1.0)
    return in_z & (np.hypot(dx, dy) <= 0.0)


def _evaluate_light(pts: np.ndarray, solids: list[Solid]) -> FitMetrics | None:
    shades = [s for s in solids if s.role == "shade" and s.source == "measured"]
    if len(shades) < 2:
        return evaluate(pts, solids, None)
    surface = sample_shape(solids, None)
    if not len(surface):
        return None
    dist, _ = cKDTree(surface).query(pts, k=1)
    inside = np.zeros(len(pts), dtype=bool)
    for shade in shades:
        inside |= points_inside_solid(pts, shade)
    dist = np.where(inside, 0.0, dist)
    return FitMetrics(
        points=int(len(pts)), mean_m=float(dist.mean()), median_m=float(np.median(dist)),
        p90_m=float(np.percentile(dist, 90)), coverage=float((dist <= 0.03).mean()), volume_m3=0.0,
    )


def _classify_xy_2d(xy: np.ndarray, max_ell_aspect: float | None = None, min_sector_frac: float = 0.60) -> tuple[str, _RectFit | tuple[float, float, float]]:
    rect, bpts = _fit_rect_2d(xy), _boundary_points_2d(xy)
    if rect is not None:
        rect = _clamp_rect_to_pts(rect, xy)
    circ = _taubin_slice_fit(bpts, float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))))
    if rect is None:
        if circ is not None and _has_sector_coverage(xy, circ[0], circ[1], min_sector_frac):
            return "circle", (circ[0], circ[1], min(circ[2], max(_max_circle_radius(xy, circ[0], circ[1]), 0.008)))
        cx_c, cy_c, r_c = _radial_core(np.column_stack((xy, np.zeros(len(xy)))), pct=90.0, lo=0.02)
        return "circle", (cx_c, cy_c, min(r_c, max(_max_circle_radius(xy, cx_c, cy_c), 0.01)))
    aspect = max(rect.sx, rect.sy) / max(min(rect.sx, rect.sy), 1e-6)
    if circ is not None and circ[3] >= 2.5 and _has_sector_coverage(xy, circ[0], circ[1], min_sector_frac):
        r_lim = _max_circle_radius(xy, circ[0], circ[1])
        if circ[2] <= r_lim and (
            float(np.median(np.abs(np.hypot(bpts[:, 0] - circ[0], bpts[:, 1] - circ[1]) - circ[2]))) <= _rect_boundary_dist(bpts, rect)
            or (rect.corner_p95 < 1.15 and rect.outside_ell_frac < 0.08 and aspect <= 1.25)
        ):
            return "circle", circ[:3]
    if aspect > 1.25 and (max_ell_aspect is None or aspect <= max_ell_aspect) and rect.outside_ell_frac < 0.06 and rect.corner_p95 < 1.14 and _has_sector_coverage(xy, rect.cx, rect.cy, min_sector_frac):
        return "ellipse", rect
    return "rect", rect

def _fit_cap_or_base(role: str, pts: np.ndarray, z0: float, z1: float, r_lo: float, r_hi: float) -> Solid:
    shape, geom = _classify_xy_2d(pts[:, :2], max_ell_aspect=1.35)
    if shape != "circle":
        assert isinstance(geom, _RectFit)
        return _rbox(role, geom, z0, z1)
    cx, cy, r = geom
    r_lim = _max_circle_radius(pts, cx, cy)
    if r_lim >= r_lo:
        return cylinder(role, cx, cy, _clamp(r, r_lo, min(r_hi, r_lim)), z0, z1)
    if (rect := _fit_rect_2d(pts[:, :2])) is not None:
        return _rbox(role, _clamp_rect_to_pts(rect, pts[:, :2]), z0, z1)
    return cylinder(role, cx, cy, max(r_lim, 0.01), z0, z1)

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

def _fit_curved_rev(d: np.ndarray, z: np.ndarray, z0: float, z1: float, mode: str, max_r: float = 2.5) -> tuple[float, float]:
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
    hi_r = max(0.01, min(2.5, max_r))
    r_fit = _clamp(r_fit, 0.01, hi_r)
    best_r = min(np.linspace(max(0.01, 0.88 * r_fit), min(hi_r, 1.12 * r_fit), 13), key=lambda c: float(np.median(sd := _dists(float(c))) + 0.2 * np.mean(np.minimum(sd, 0.02))))
    return float(best_r), float(np.median(_dists(float(best_r))))

def _fit_any_shade(points: np.ndarray, z0: float, z1: float, role: str = "shade", max_ell_aspect: float | None = None) -> Solid:
    h, z1 = max(z1 - z0, 0.015), z0 + max(z1 - z0, 0.015)
    bpts = _boundary_points_2d(points[:, :2])
    raw_rect = _fit_rect_2d(points[:, :2])
    rect = _clamp_rect_to_pts(raw_rect, points[:, :2]) if raw_rect is not None else None
    axis = _slice_circle_axis(points, z0, z1) if h >= 0.035 else None
    if axis is None and rect is not None and max(rect.sx, rect.sy) / max(min(rect.sx, rect.sy), 1e-6) <= 1.35:
        if _is_filled_cluster(points, rect.cx, rect.cy, z0, z1) and _has_sector_coverage(points, rect.cx, rect.cy, 0.60):
            fz0, fz1 = (float(v) for v in np.percentile(points[:, 2], [3.0, 97.0]))
            fz1 = max(fz1, fz0 + 0.02)
            r_lim = _max_circle_radius(points, rect.cx, rect.cy)
            d_all = np.hypot(points[:, 0] - rect.cx, points[:, 1] - rect.cy)
            r_p92 = min(float(np.percentile(d_all, 92.0)), r_lim)
            if r_p92 >= 0.015:
                cz, hh = 0.5 * (fz0 + fz1), 0.5 * (fz1 - fz0)
                mid_d = d_all[np.abs(points[:, 2] - cz) <= 0.35 * hh]
                top_d = d_all[(points[:, 2] - cz) >= 0.60 * hh]
                bot_d = d_all[(cz - points[:, 2]) >= 0.60 * hh]
                if len(mid_d) >= 6 and len(top_d) >= 4 and len(bot_d) >= 4:
                    rm, rt, rb = float(np.percentile(mid_d, 92.0)), float(np.percentile(top_d, 92.0)), float(np.percentile(bot_d, 92.0))
                    if rt <= 0.85 * rm and rb <= 0.85 * rm:
                        if 0.70 * 2.0 * r_p92 <= fz1 - fz0 <= 1.20 * 2.0 * r_p92:
                            return ellipsoid(role, rect.cx, rect.cy, r_p92, r_p92, cz - r_p92, cz + r_p92)
                        return ellipsoid(role, rect.cx, rect.cy, r_p92, r_p92, fz0, fz1)
                return cylinder(role, rect.cx, rect.cy, r_p92, fz0, fz1)
    if h < 0.035 or axis is None:
        shape, geom = _classify_xy_2d(points[:, :2], max_ell_aspect=max_ell_aspect)
        if shape == "rect":
            assert isinstance(geom, _RectFit); return _elongated_or_box(role, bpts, geom, z0, z1)
        if shape == "ellipse":
            assert isinstance(geom, _RectFit)
            if _has_sector_coverage(points, geom.cx, geom.cy, 0.60):
                return ellipsoid(role, geom.cx, geom.cy, 0.5 * geom.sx, 0.5 * geom.sy, z0, z1, yaw=geom.yaw)
            return _elongated_or_box(role, bpts, geom, z0, z1)
        cx, cy, r = geom if isinstance(geom, tuple) else (geom.cx, geom.cy, 0.5 * max(geom.sx, geom.sy))
        r_lim = _max_circle_radius(points, cx, cy)
        if not _has_sector_coverage(points, cx, cy, 0.60) or r_lim < 0.01:
            if rect is not None:
                return _elongated_or_box(role, bpts, rect, z0, z1)
        return cylinder(role, cx, cy, min(r, max(r_lim, 0.01)), z0, z1)
    cx, cy = axis
    r_lim = _max_circle_radius(points, cx, cy)
    if not _has_sector_coverage(points, cx, cy, 0.60) or r_lim < 0.015:
        if rect is not None:
            return _elongated_or_box(role, bpts, rect, z0, z1)
        return cylinder(role, cx, cy, max(r_lim, 0.01), z0, z1)
    mpts = _mantle_points(points, cx, cy, z0, z1)
    d, z = np.hypot(mpts[:, 0] - cx, mpts[:, 1] - cy), mpts[:, 2]
    r_cyl = float(np.median(d))
    for _ in range(4):
        r_cyl = float(np.dot(w := _huber_weights(d - r_cyl), d) / max(float(w.sum()), 1e-12))
    r_cyl = _clamp(r_cyl, 0.005, r_lim)
    err_cyl = float(np.median(np.abs(d - r_cyl)))
    r_bot, r_top, err_cone = _fit_cone_params(d, z, z0, z1)
    if max(r_bot, r_top) > r_lim:
        r_bot, r_top = min(r_bot, r_lim), min(r_top, r_lim)
        dr, dz = r_top - r_bot, max(z1 - z0, 1e-4)
        u_c = np.clip(((d - r_bot) * dr + (z - z0) * dz) / max(dr * dr + dz * dz, 1e-12), 0.0, 1.0)
        err_cone = float(np.median(np.hypot(d - (r_bot + u_c * dr), z - (z0 + u_c * dz))))
    r_dup, err_dup = _fit_curved_rev(d, z, z0, z1, "dome_up", max_r=r_lim)
    r_ddn, err_ddn = _fit_curved_rev(d, z, z0, z1, "dome_dn", max_r=r_lim)
    r_ell, err_ell = _fit_curved_rev(d, z, z0, z1, "ellipsoid", max_r=r_lim)
    best_rev_err = min(err_cyl, err_cone, err_dup, err_ddn, err_ell)
    if rect is not None:
        res_rect = _rect_boundary_dist(bpts, rect)
        aspect = max(rect.sx, rect.sy) / max(min(rect.sx, rect.sy), 1e-6)
        if (
            (rect.corner_p95 >= 1.13 and res_rect < best_rev_err)
            or (max_ell_aspect is not None and aspect > max_ell_aspect and res_rect < best_rev_err)
            or res_rect < 0.5 * best_rev_err
        ):
            return _elongated_or_box(role, bpts, rect, z0, z1)
        if best_rev_err > max(0.018, 0.10 * max(rect.sx, rect.sy)) and aspect > 1.25 and (max_ell_aspect is None or aspect <= max_ell_aspect) and rect.outside_ell_frac < 0.06 and rect.corner_p95 < 1.14 and _has_sector_coverage(points, rect.cx, rect.cy, 0.60):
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

def _robust_screen_plane(pts: np.ndarray, facing_deg: float | None) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Find densest upright plane orthogonal to facing_deg; return (u_xy, n_xy, d_plane, plane_pts)."""
    xy = pts[:, :2]
    has_facing = facing_deg is not None and math.isfinite(facing_deg)
    rad0 = math.radians(float(facing_deg)) if has_facing else 0.0
    angles = rad0 + np.radians(np.linspace(-25.0, 25.0, 21)) if has_facing else np.radians(np.linspace(0.0, 175.0, 36))
    best_score, best_ang, best_d, best_n = -1, 0.0, 0.0, np.array([1.0, 0.0])
    for ang in angles:
        n = np.array([math.cos(float(ang)), math.sin(float(ang))], dtype=float)
        proj = xy @ n
        lo, hi = float(proj.min()), float(proj.max())
        edges = np.arange(lo - 0.015, hi + 0.03, 0.015)
        if len(edges) < 2:
            d_c, score = 0.5 * (lo + hi), len(pts)
        else:
            counts = np.histogram(proj, bins=edges)[0]
            smooth = np.convolve(counts, np.ones(3, dtype=int), mode="same")
            pk = int(np.argmax(smooth))
            d_c = 0.5 * float(edges[pk] + edges[pk + 1])
            score = int(np.count_nonzero(np.abs(proj - d_c) <= 0.025))
        if score > best_score or (score == best_score and has_facing and abs(float(ang) - rad0) < abs(best_ang - rad0)):
            best_score, best_ang, best_d, best_n = score, float(ang), d_c, n
    inliers = xy[np.abs(xy @ best_n - best_d) <= 0.035]
    n_xy = best_n
    if len(inliers) >= 6:
        c_in = inliers.mean(axis=0)
        n_ref = np.linalg.eigh((inliers - c_in).T @ (inliers - c_in) / len(inliers))[1][:, 0]
        n_ref = -n_ref if float(n_ref @ best_n) < 0.0 else n_ref
        if float(n_ref @ best_n) >= math.cos(math.radians(20.0)):
            n_xy = n_ref
    if not has_facing and float(n_xy @ _facing_vectors(None)[0]) < 0.0:
        n_xy = -n_xy
    d_plane = float(np.median(inliers @ n_xy)) if len(inliers) >= 3 else best_d
    plane_pts = pts[np.abs(xy @ n_xy - d_plane) <= 0.06]
    return np.array([-n_xy[1], n_xy[0]], dtype=float), n_xy, d_plane, (plane_pts if len(plane_pts) >= 6 else pts)

def _fit_panel_box(pts: np.ndarray, z0: float, z1: float, facing_deg: float | None, role: str, min_w: float = 0.18, min_t: float = 0.03, max_t: float = 0.08) -> tuple[Solid, float, float, float, float, np.ndarray] | None:
    u, normal, d_plane, plane_pts = _robust_screen_plane(pts, facing_deg)
    u0, u1 = (float(v) for v in np.percentile(plane_pts[:, :2] @ u, [0.5, 99.5]))
    n0, n1 = (float(v) for v in np.percentile(plane_pts[:, :2] @ normal, [2.0, 98.0]))
    if not (min_w <= (width := u1 - u0) <= 3.80):
        return None
    thick, yaw = _clamp(n1 - n0, min_t, max_t), _canon_yaw(math.atan2(float(u[1]), float(u[0])))
    u_mid, n_mid = 0.5 * (u0 + u1), 0.5 * (n0 + n1)
    if abs(n_mid - d_plane) > 0.04:
        n_mid = d_plane
    cx, cy = float(u_mid * u[0] + n_mid * normal[0]), float(u_mid * u[1] + n_mid * normal[1])
    return _rect_box(role, cx, cy, width, thick, z0, z1, yaw=yaw), cx, cy, width, thick, normal

def _panel_frame(cx: float, cy: float, w: float, thick: float, z0: float, z1: float, yaw: float, b: float, source: str) -> list[Solid]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [_rect_box("frame", cx + c * du, cy + s * du, bw, thick, bz0, bz1, yaw=yaw, source=source) for du, bw, bz0, bz1 in ((0.0, w, z1 - b, z1), (0.0, w, z0, z0 + b), (-0.5 * w + 0.5 * b, b, z0 + b, z1 - b), (0.5 * w - 0.5 * b, b, z0 + b, z1 - b))]

def _panel_split_height(
    pts: np.ndarray, z0: float, z1: float, facing_deg: float | None, u_xy: np.ndarray | None = None,
) -> float:
    """Find screen bottom edge where horizontal point span drops below 50% of the screen width."""
    if z1 - z0 < 0.22:
        return z0
    if u_xy is None:
        u_xy = _robust_screen_plane(pts, facing_deg)[0]
    u_vals = pts[:, :2] @ u_xy
    top_u = u_vals[pts[:, 2] >= 0.5 * (z0 + z1)]
    if len(top_u) < 6:
        return z0
    total_w = float(np.percentile(top_u, 98.0) - np.percentile(top_u, 2.0))
    if total_w <= 0.05:
        return z0
    edges = np.linspace(z0, z1, max(int(math.ceil((z1 - z0) / 0.025)), 4) + 1)
    z_bot = z1
    for i in range(len(edges) - 2, -1, -1):
        sl = u_vals[(pts[:, 2] >= edges[i] - 0.01) & (pts[:, 2] <= edges[i + 1] + 0.01)]
        if len(sl) >= 2 and float(np.percentile(sl, 97.0) - np.percentile(sl, 3.0)) >= 0.50 * total_w:
            z_bot = float(edges[i])
        elif z_bot < z1 - 0.08:
            break
    return z0 if z_bot - z0 <= 0.04 else z_bot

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
    if canopy is not None and (c_r := _fit_rect_2d(canopy[:, :2])) is not None and (b_r := _fit_rect_2d(body[:, :2])) is not None:
        if min(c_r.sx, c_r.sy) > 0.70 * min(b_r.sx, b_r.sy) and max(c_r.sx, c_r.sy) > 0.70 * max(b_r.sx, b_r.sy):
            return None, None, points
    return canopy, None, body


def _standard_spotlight(pts: np.ndarray, ceiling_z: float | None) -> list[Solid]:
    cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
    r_med = 0.5 * float(np.median(2.0 * np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)))
    r_out = _clamp(r_med if r_med >= 0.035 else 0.055, 0.035, 0.12)
    r_in = _clamp(0.72 * r_out, 0.024, 0.85 * r_out)
    z1 = float(ceiling_z) if ceiling_z is not None and math.isfinite(ceiling_z) else float(np.percentile(pts[:, 2], 99.0))
    drop = _clamp(z1 - float(np.percentile(pts[:, 2], 5.0)), 0.025, 0.08)
    trim_h = _clamp(0.35 * drop, 0.010, 0.018)
    return [extrusion("trim", _ring_poly(cx, cy, r_out, r_in), z1 - trim_h, z1, source="prior"), cylinder("body", cx, cy, r_in, z1 - drop, z1, source="prior")]

def _raw_small_spotlight(points: object, ceiling_z: float | None) -> list[Solid] | None:
    try:
        raw = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if raw.ndim == 2 and raw.shape[1] == 3 and len(raw := raw[np.isfinite(raw).all(axis=1)]) >= 5 and max(float(np.ptp(raw[:, 0])), float(np.ptp(raw[:, 1]))) < 0.25:
        return _standard_spotlight(raw, ceiling_z)
    return None

def _has_clear_circle(pts: np.ndarray, bpts: np.ndarray, span: float) -> bool:
    circ = _taubin_slice_fit(bpts, span)
    if circ is None:
        return False
    cx, cy, r, cov_rad = circ
    res_med = float(np.median(np.abs(np.hypot(bpts[:, 0] - cx, bpts[:, 1] - cy) - r)))
    if cov_rad < 3.5 or res_med > min(0.010, 0.12 * r):
        return False
    z0, z1 = _z_bounds(pts)
    return z1 - z0 < 0.04 or _slice_circle_axis(pts, z0, z1) is not None


def _is_imprecise_small(pts: np.ndarray, solids: list[Solid] | None) -> bool:
    span = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))
    if span >= 0.25:
        return False
    if not solids or (m := evaluate(pts, solids, None)) is None or m.coverage < 0.72 or m.mean_m > 0.018:
        return True
    bpts = _boundary_points_2d(pts[:, :2])
    clear_circle = _has_clear_circle(pts, bpts, span)
    centered = pts - pts.mean(axis=0)
    cov = (centered.T @ centered) / max(len(pts), 1)
    vecs = np.linalg.eigh(cov)[1]
    xy_design = np.column_stack((centered[:, 0], centered[:, 1], np.ones(len(pts), dtype=float)))
    a_pl, b_pl, _ = np.linalg.lstsq(xy_design, centered[:, 2], rcond=None)[0]
    tilted_20 = (
        math.hypot(float(a_pl), float(b_pl)) > math.tan(math.radians(20.0))
        and abs(float(vecs[2, 0])) < math.cos(math.radians(20.0))
    )
    if tilted_20 and not clear_circle:
        return True
    if clear_circle:
        return False
    rect = _fit_rect_2d(pts[:, :2])
    return rect is None or _rect_boundary_dist(bpts, rect) > 0.015 or abs(float(vecs[2, 0])) < 0.92


_GROUP_OPS = GroupFitOps(
    z_bounds=_z_bounds,
    ceiling_top=_ceiling_top,
    radial_core=_radial_core,
    rect_box=_rect_box,
    rbox=_rbox,
    xy_clusters=_xy_clusters,
    ring_poly=_ring_poly,
    taubin_slice_fit=_taubin_slice_fit,
    fit_rect_2d=_fit_rect_2d,
    fit_cap_or_base=_fit_cap_or_base,
    slice_circle_axis=_slice_circle_axis,
    fit_cone_params=_fit_cone_params,
    fit_curved_rev=_fit_curved_rev,
    boundary_points_2d=_boundary_points_2d,
    rect_boundary_dist=_rect_boundary_dist,
    mantle_points=_mantle_points,
    huber_weights=_huber_weights,
    fit_any_shade=_fit_any_shade,
    canon_yaw=_canon_yaw,
    has_sector_coverage=_has_sector_coverage,
    max_circle_radius=_max_circle_radius,
    is_filled_cluster=_is_filled_cluster,
)

def _solid_min_width(solid: Solid) -> float:
    if solid.kind == "box":
        return min(solid.sx, solid.sy)
    if solid.kind in ("ellipsoid", "dome"):
        return 2.0 * min(solid.rx, solid.ry)
    if solid.kind == "cylinder":
        return 2.0 * solid.radius
    if solid.kind == "cone":
        return 2.0 * max(solid.r_bottom, solid.r_top)
    b = solid.outline().bounds
    return min(b[2] - b[0], b[3] - b[1])


def _fit_single_pendant(pts: np.ndarray, ceiling_z: float | None) -> list[Solid]:
    canopy_pts, cord_pts, body_pts = _split_canopy_and_body(pts, ceiling_z)
    sz0, sz1 = _z_bounds(body_pts)
    if canopy_pts is None and ceiling_z is not None:
        sz1, _ = _ceiling_top(sz1, ceiling_z, snap_gap=0.03)
    solids = [shade := _fit_any_shade(body_pts, sz0, max(sz1, sz0 + 0.02), max_ell_aspect=1.6)]
    if shade.kind == "dome" and not shade.up and 0.60 * (r_eq := 0.5 * (shade.rx + shade.ry)) <= shade.height <= 1.35 * r_eq:
        if (z_top := min(shade.z1 + r_eq, float(ceiling_z)) if ceiling_z is not None else shade.z1 + r_eq) > shade.z1 + 0.015:
            solids.append(dome("shade", shade.cx, shade.cy, shade.rx, shade.ry, shade.z1, z_top, source="prior", yaw=shade.yaw, up=True))
    shade_top, scx, scy, canopy_z0 = max(s.z1 for s in solids), shade.cx, shade.cy, None
    body_w = _solid_min_width(shade)
    if canopy_pts is not None:
        cz0, cz1 = _z_bounds(canopy_pts); cz1, _ = _ceiling_top(cz1, ceiling_z)
        canopy = _fit_cap_or_base("canopy", canopy_pts, canopy_z0 := min(cz0, cz1 - 0.02), cz1, 0.03, min(0.25, max(0.5 * body_w, 0.03)))
        if canopy.kind == "cylinder" and body_w >= 0.04:
            canopy.radius = min(canopy.radius, 0.5 * body_w)
        elif canopy.kind == "box" and min(canopy.sx, canopy.sy) > body_w >= 0.04:
            if canopy.sx <= canopy.sy:
                canopy.sx = body_w
            else:
                canopy.sy = body_w
        solids.insert(0, canopy)
    elif ceiling_z is not None and ceiling_z > shade_top + 0.04:
        r_can = min(0.06, max(0.5 * body_w, 0.03)) if body_w >= 0.06 else 0.06
        solids.insert(0, cylinder("canopy", scx, scy, r_can, canopy_z0 := float(ceiling_z) - 0.03, float(ceiling_z), source="prior"))
    if canopy_z0 is not None and canopy_z0 > shade_top + 0.01:
        solids.insert(1, _vertical_cyl("cord", cord_pts, shade_top, canopy_z0, scx, scy, 0.006, 0.005, 0.025, fix_xy=True))
    return solids[:MAX_SOLIDS]

def _fit_single_ceiling_candidates(pts: np.ndarray, ceiling_z: float | None) -> tuple[list[Solid], list[Solid] | None]:
    z0, z1 = _z_bounds(pts); z1, _ = _ceiling_top(z1, ceiling_z); z0 = z1 - 0.03 if z1 - z0 < 0.02 else z0
    if z1 - z0 >= 0.035:
        shade = _fit_any_shade(pts, z0, z1, role="diffuser", max_ell_aspect=1.6)
        if shade.kind != "cylinder":
            if shade.kind in ("cone", "dome", "ellipsoid") and not _has_sector_coverage(pts, shade.cx, shade.cy, 0.60):
                if (rect := _fit_rect_2d(pts[:, :2])) is not None:
                    return [_elongated_or_box("panel", _boundary_points_2d(pts[:, :2]), _clamp_rect_to_pts(rect, pts[:, :2]), z0, z1)], None
            if shade.kind == "box":
                shade.role = "panel"
            return [shade], None
        cx, cy, rx, ry, yaw = shade.cx, shade.cy, shade.radius, shade.radius, 0.0
    else:
        shape, geom = _classify_xy_2d(pts[:, :2], max_ell_aspect=1.6)
        if shape == "rect":
            assert isinstance(geom, _RectFit); return [_elongated_or_box("panel", _boundary_points_2d(pts[:, :2]), geom, z0, z1)], None
        cx, cy, rx, ry, yaw = (geom.cx, geom.cy, 0.5 * geom.sx, 0.5 * geom.sy, geom.yaw) if isinstance(geom, _RectFit) else (*geom[:2], geom[2], geom[2], 0.0)
    d_all, r_max = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy), max(rx, ry)
    r_lim = _max_circle_radius(pts, cx, cy)
    if not _has_sector_coverage(pts, cx, cy, 0.60) or r_max > r_lim:
        if (rect := _fit_rect_2d(pts[:, :2])) is not None:
            return [_elongated_or_box("panel", _boundary_points_2d(pts[:, :2]), _clamp_rect_to_pts(rect, pts[:, :2]), z0, z1)], None
    in_z, out_z = pts[d_all <= 0.45 * r_max, 2], pts[d_all >= 0.70 * r_max, 2]
    aspect = r_max / max(min(rx, ry), 1e-6)
    base_single = [_rect_box("panel", cx, cy, 2.0 * rx, 2.0 * ry, z0, z1, yaw=yaw)] if aspect > 1.6 else ([dome("diffuser", cx, cy, rx, ry, z0, z1, yaw=yaw, up=False)] if abs(rx - ry) > 0.20 * r_max else [cylinder("base", cx, cy, min(r_max, max(r_lim, 0.01)), z0, z1)])
    disc_dome = None
    if aspect <= 1.6 and (h := z1 - z0) >= 0.035 and len(in_z) >= 4 and len(out_z) >= 4 and float(np.median(out_z)) - float(np.median(in_z)) >= 0.012:
        r_d = min(rx, max(r_lim, 0.01))
        disc_dome = _disc_and_dome(cx, cy, r_d, min(ry, max(r_lim, 0.01)), z0, z1, z1 - _clamp(0.35 * h, 0.015, 0.035), r_d * 0.92, min(ry, max(r_lim, 0.01)) * 0.92, "diffuser", yaw=yaw)
    return base_single, disc_dome

def _select_light_model(pts: np.ndarray, single: list[Solid] | None, composites: list[list[Solid] | None]) -> list[Solid] | None:
    def _clean(solids: list[Solid] | None) -> list[Solid] | None:
        if not solids:
            return None
        kept = [s for s in solids if s.z1 > s.z0 + 1e-4][:MAX_SOLIDS]
        if not kept or any(s.kind in ("ellipsoid", "dome") and max(s.rx, s.ry) / max(min(s.rx, s.ry), 1e-6) > 1.6 for s in kept):
            return None
        if any(s.source == "measured" and _solid_xy_overhang(pts, s) > 0.04 for s in kept):
            return None
        return kept

    s_cand = _clean(single)
    s_met = _evaluate_light(pts, s_cand) if s_cand else None
    cleaned = [(cs, cm) for c in composites if (cs := _clean(c)) and (cm := _evaluate_light(pts, cs)) is not None]

    ring_comps = [(cs, cm) for cs, cm in cleaned if any(s.role == "ring" for s in cs)]
    if ring_comps and (s_cand is None or all(s.role in ("base", "diffuser", "shade", "panel", "body") for s in s_cand)):
        return ring_comps[0][0]

    track_comps = [(cs, cm) for cs, cm in cleaned if any(s.role == "track" for s in cs) and cm.coverage >= 0.65]
    if track_comps:
        return max(track_comps, key=lambda item: item[1].coverage)[0]

    best_comp: tuple[list[Solid], FitMetrics] | None = None
    for c_solids, c_met in cleaned:
        if best_comp is None or c_met.coverage >= best_comp[1].coverage + 0.05 or (
            abs(c_met.coverage - best_comp[1].coverage) < 0.05
            and (len(c_solids) < len(best_comp[0]) or (len(c_solids) == len(best_comp[0]) and c_met.mean_m < best_comp[1].mean_m))
        ):
            best_comp = (c_solids, c_met)
    if best_comp is None:
        return s_cand
    if s_cand is None or s_met is None:
        return best_comp[0]
    c_solids, c_met = best_comp
    if c_met.coverage >= s_met.coverage + 0.05:
        return c_solids
    if s_met.coverage >= c_met.coverage + 0.05:
        return s_cand
    return c_solids if s_met.mean_m > max(1.6 * c_met.mean_m, c_met.mean_m + 0.006) else s_cand

def _v_arms(pts: np.ndarray) -> list[Solid] | None:
    """Two thin straight arms meeting at an apex, in either principal direction."""
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    if len(pts) < 40 or min(np.ptp(xy, axis=0)) < 0.15:
        return None
    _, axes = np.linalg.eigh(np.cov(xy.T))
    for u, v in (axes.T, axes.T[::-1]):
        x, y = xy @ u, xy @ v
        middle = np.mean(np.percentile(x, [1, 99]))
        sides = [pts[x <= middle], pts[x > middle]]
        if min(map(len, sides)) < len(pts) * 0.25:
            continue
        # Fit each line independently. Unequal sampling can rotate the
        # principal axis substantially away from the angle bisector.
        fits = [np.polyfit(x[mask], y[mask], 1) for mask in (x <= middle, x > middle)]
        (a, b), (c, d) = fits
        if a * c >= 0 or min(abs(a), abs(c)) < 0.35 or max(abs(a), abs(c)) > 4:
            continue
        apex = (d - b) / (a - c)
        if abs(apex - middle) > 0.2 * np.ptp(x):
            continue
        residual = np.minimum(abs(y - a*x - b) / math.hypot(1, a), abs(y - c*x - d) / math.hypot(1, c))
        if np.percentile(residual, 90) > min(0.035, np.ptp(x) * 0.06):
            continue
        sides = [pts[x <= apex], pts[x > apex]]
        rects = [_fit_rect_2d(side[:, :2]) for side in sides]
        if all(r is not None and r.sx > 3 * r.sy for r in rects):
            z0, z1 = _z_bounds(pts)
            if z1 > z0 + 0.01:
                return [_rect_box("bar", r.cx, r.cy, r.sx, r.sy, z0, z1, yaw=r.yaw) for r in rects]
    return None


def _fit_ceiling_or_pendant(points: np.ndarray, ceiling_z: float | None, mode: str) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None:
        return _raw_small_spotlight(points, ceiling_z) if mode != "pendant" else None
    if max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 3.5:
        return None
    if (arms := _v_arms(pts)) is not None:
        return arms
    composites = fit_light_groups(pts, ceiling_z, _GROUP_OPS)
    is_pendant = mode == "pendant" or (
        mode == "fixture"
        and ceiling_z is not None
        and float(ceiling_z) - _ceiling_top(_z_bounds(pts)[1], ceiling_z)[0] > 0.15
    )
    if is_pendant:
        single = _fit_single_pendant(pts, ceiling_z)
    else:
        single, disc_dome = _fit_single_ceiling_candidates(pts, ceiling_z)
        if disc_dome is not None:
            composites.append(disc_dome)
    chosen = _select_light_model(pts, single, composites)
    return _standard_spotlight(pts, ceiling_z) if mode != "pendant" and _is_imprecise_small(pts, chosen) else chosen

def fit_pendant_light(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    return _fit_ceiling_or_pendant(points, ceiling_z, "pendant")

def fit_ceiling_lamp(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    return _fit_ceiling_or_pendant(points, ceiling_z, "ceiling_lamp")

def fit_spotlight(points: np.ndarray, ceiling_z: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None: return _raw_small_spotlight(points, ceiling_z)
    if not (0.025 <= (span := max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))) <= 0.60): return None
    z0, z1 = _z_bounds(pts); z1, _ = _ceiling_top(z1, ceiling_z, snap_gap=0.06)
    if (drop := z1 - z0) < 0.015: z0, drop = z1 - 0.025, 0.025
    solids: list[Solid] | None = None
    if drop <= 0.055:
        shape, geom = _classify_xy_2d(pts[:, :2], max_ell_aspect=1.6)
        if shape == "rect":
            assert isinstance(geom, _RectFit); b = _clamp(0.18 * min(geom.sx, geom.sy), 0.01, 0.03)
            solids = [extrusion("trim", _frame_poly(geom.cx, geom.cy, geom.sx, geom.sy, geom.yaw, b), z1 - 0.015, z1), _rect_box("body", geom.cx, geom.cy, max(geom.sx - 2 * b, 0.02), max(geom.sy - 2 * b, 0.02), z0, z1, yaw=geom.yaw)]
        else:
            cx, cy, r_raw = (geom.cx, geom.cy, 0.5 * max(geom.sx, geom.sy)) if isinstance(geom, _RectFit) else geom
            r_lim = _max_circle_radius(pts, cx, cy)
            r_out = _clamp(r_raw, 0.025, min(0.22, max(r_lim, 0.025))); r_in = _clamp(0.72 * r_out, 0.018, 0.85 * r_out)
            solids = [extrusion("trim", _ring_poly(cx, cy, r_out, r_in), z1 - _clamp(0.35 * drop, 0.010, 0.022), z1), cylinder("body", cx, cy, r_in, z0, z1)]
    else:
        body = _fit_any_shade(pts, z0, z1, role="body", max_ell_aspect=1.6)
        if body.kind != "box" and len(top_pts := pts[pts[:, 2] >= z1 - 0.025]) >= 5 and len(low_pts := pts[pts[:, 2] < z1 - 0.025]) >= 6:
            r_top = min(float(np.percentile(np.hypot(top_pts[:, 0] - body.cx, top_pts[:, 1] - body.cy), 88)), _max_circle_radius(pts, body.cx, body.cy))
            r_low = float(np.median(np.hypot(low_pts[:, 0] - body.cx, low_pts[:, 1] - body.cy)))
            if r_top > 1.25 * r_low and 0.025 <= r_top <= 0.22:
                r_in = _clamp(r_low, 0.018, 0.85 * r_top)
                solids = [extrusion("trim", _ring_poly(body.cx, body.cy, r_top, r_in), z1 - _clamp(0.35 * drop, 0.010, 0.022), z1), cylinder("body", body.cx, body.cy, r_in, z0, z1)]
        solids = solids or [body]
    if any(s.source == "measured" and _solid_xy_overhang(pts, s) > 0.04 for s in solids):
        return _standard_spotlight(pts, ceiling_z) if span < 0.25 else ([_rbox("body", _clamp_rect_to_pts(r, pts[:, :2]), z0, z1)] if (r := _fit_rect_2d(pts[:, :2])) is not None else solids)
    return _standard_spotlight(pts, ceiling_z) if span < 0.25 and _is_imprecise_small(pts, solids) else solids

def fit_floor_lamp(points: np.ndarray) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=15)) is None or not (0.65 <= (height := (z1 := (zb := _z_bounds(pts, snap_floor=True))[1]) - (z0 := zb[0])) <= 2.80):
        return None
    z_s0 = _find_top_band(pts, z0, z1, 0.05, 8, 30, 0.40, 0.08, 0.85, 0.55)[1]
    z_s0 = z_s0 if z1 - z_s0 >= 0.08 else max(z0 + 0.55 * height, z1 - 0.35)
    if len(shade_pts := pts[pts[:, 2] >= z_s0]) < 8:
        shade_pts = pts[pts[:, 2] >= z1 - 0.35]; z_s0 = float(shade_pts[:, 2].min())
    shade_pts, z_s0 = _trim_pole_stub(pts, shade_pts, z_s0)
    shade = _fit_any_shade(shade_pts, z_s0, z1, max_ell_aspect=1.6)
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
            return [*solids, _fit_any_shade(high_pts, z_split, z1, max_ell_aspect=1.6)]
    return [_fit_any_shade(pts, z0, z1, max_ell_aspect=1.6)]

def fit_wall_lamp(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None or not (0.03 <= (z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0]) <= 1.50) or max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) > 1.20:
        return None
    along = pts[:, :2] @ _facing_vectors(facing_deg)[1]
    if (b_max := float(np.percentile(along, 98))) - float(np.percentile(along, 2)) >= 0.10:
        wall_pts, shade_pts = pts[along >= b_max - 0.04], pts[along < b_max - 0.03]
        if len(wall_pts) >= 5 and len(shade_pts) >= 6:
            wz0, wz1 = _z_bounds(wall_pts); sz0, sz1 = _z_bounds(shade_pts)
            return [*([_rbox("bracket", wr, wz0, max(wz1, wz0 + 0.02))] if (wr := _fit_rect_2d(wall_pts[:, :2])) is not None else []), _fit_any_shade(shade_pts, sz0, max(sz1, sz0 + 0.02), max_ell_aspect=1.6)]
    return [_fit_any_shade(pts, z0, max(z1, z0 + 0.02), max_ell_aspect=1.6)]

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
        shape, geom = _classify_xy_2d(pts[:, :2], min_sector_frac=0.0)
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
    if (pts := _clean_points(points, min_points=12)) is None:
        return None
    plane_pts = _robust_screen_plane(pts, facing_deg)[3]
    z0, z1 = _z_bounds(plane_pts)
    if not (0.14 <= z1 - z0 <= 2.40) or (fitted := _fit_panel_box(plane_pts, z0, z1, facing_deg, role="screen", min_w=0.25)) is None:
        return None
    panel, cx, cy, width, thick, _ = fitted
    return [panel, *_panel_frame(cx, cy, width, thick + 0.006, z0, z1, panel.yaw, _clamp(0.022 * min(width, z1 - z0), 0.010, 0.028), source="prior")]

def fit_monitor(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=12)) is None or not (0.14 <= (z1 := (zb := _z_bounds(pts))[1]) - (z0 := zb[0]) <= 1.50):
        return None
    u, normal, _, plane_pts = _robust_screen_plane(pts, facing_deg)
    pz0, pz1 = _z_bounds(plane_pts)
    z_p0 = _panel_split_height(plane_pts, pz0, pz1, facing_deg, u_xy=u)
    panel_pts, z_p0 = (cand, z_p0) if len(cand := plane_pts[plane_pts[:, 2] >= z_p0 - 0.01]) >= 8 else (plane_pts, pz0)
    if (fitted := _fit_panel_box(panel_pts, z_p0, pz1, facing_deg, role="screen", min_w=0.20)) is None:
        return None
    panel, cx, cy, width, thick, normal = fitted
    u_mid, n_mid = float(cx * u[0] + cy * u[1]), float(cx * normal[0] + cy * normal[1])
    below_all = pts[pts[:, 2] < z_p0]
    if len(below_all):
        u_b, n_b = below_all[:, :2] @ u - u_mid, below_all[:, :2] @ normal - n_mid
        below = below_all[(np.abs(u_b) <= 0.40 * width) & (n_b >= -0.22) & (n_b <= 0.16)]
    else:
        below = np.empty((0, 3))
    foot_pts, stand_pts = (below[below[:, 2] <= z0 + 0.05], below[below[:, 2] > z0 + 0.05]) if len(below) else (np.empty((0, 3)), np.empty((0, 3)))
    if len(foot_pts) >= 5:
        fz0, fz1 = _z_bounds(foot_pts); fz1 = _clamp(fz1, fz0 + 0.012, fz0 + 0.04)
        base = _rect_box("base", fr.cx, fr.cy, _clamp(fr.sx, 0.12, 0.70 * width + 0.05), _clamp(fr.sy, 0.10, 0.28), fz0, fz1, yaw=fr.yaw) if (fr := _fit_rect_2d(foot_pts[:, :2])) else _rect_box("base", cx, cy, _clamp(0.45 * width, 0.15, 0.40), 0.18, fz0, fz1, yaw=panel.yaw)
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
        if len(lid_pts) >= 6 and (fitted := _fit_panel_box(lid_pts, bz1, z1, facing_deg, role="screen", min_w=0.18, min_t=0.015, max_t=0.08)) is not None:
            return [base, fitted[0]]
        n_cand = np.array([-math.sin(b_rect.yaw), math.cos(b_rect.yaw)])
        n_cand = -n_cand if float(np.dot(n_cand, _facing_vectors(facing_deg)[1])) < 0 else n_cand
        lid_h = max(z1 - bz1, _clamp(0.65 * b_rect.sx, 0.15, 0.30))
        return [base, _rect_box("screen", b_rect.cx + float(n_cand[0]) * (0.5 * b_rect.sy - 0.01), b_rect.cy + float(n_cand[1]) * (0.5 * b_rect.sy - 0.01), b_rect.sx, 0.016, bz1, bz1 + lid_h, yaw=b_rect.yaw, source="measured" if z1 > bz1 + 0.05 else "prior")]
    if len(lid_pts) >= 8 and (fitted := _fit_panel_box(lid_pts, z0 + 0.02, z1, facing_deg, role="screen", min_w=0.18, min_t=0.015, max_t=0.08)) is not None:
        lid, cx, cy, width, _, normal = fitted; depth = _clamp(0.68 * width, 0.16, 0.34)
        return [_rect_box("base", cx + float(normal[0]) * (0.5 * depth), cy + float(normal[1]) * (0.5 * depth), width, depth, z0, z0 + 0.02, yaw=lid.yaw, source="prior"), lid]
    return None

def fit_display(points: np.ndarray, facing_deg: float | None = None) -> list[Solid] | None:
    if (pts := _clean_points(points, min_points=10)) is None:
        return None
    u, _, _, plane_pts = _robust_screen_plane(pts, facing_deg)
    z0, z1 = _z_bounds(pts); pz0, pz1 = _z_bounds(plane_pts)
    z_p0 = _panel_split_height(plane_pts, pz0, pz1, facing_deg, u_xy=u)
    p_width = float(np.percentile(plane_pts[:, :2] @ u, 99.5) - np.percentile(plane_pts[:, :2] @ u, 0.5))
    low = pts[pts[:, 2] <= z0 + 0.045]
    if z1 - z0 <= 0.45 and p_width <= 0.50 and z_p0 <= z0 + 0.045 and len(low) >= max(6, int(0.25 * len(pts))) and (lr := _fit_rect_2d(low[:, :2])) is not None and 0.13 <= min(lr.sx, lr.sy) <= 0.36 and max(lr.sx, lr.sy) <= 0.50:
        return fit_laptop(pts, facing_deg)
    return fit_monitor(pts, facing_deg) if pz1 - z0 <= 1.25 and z_p0 > z0 + 0.04 else fit_television(pts, facing_deg)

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
    return _fit_ceiling_or_pendant(points, ceiling_z, "fixture")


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
