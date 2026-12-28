# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Composite parametric light fixture models (ring, multi-shade, star, track)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from samcloud.bim.furniture_recon.geometry import Solid, cone, cylinder, dome, ellipsoid, extrusion
from samcloud.bim.furniture_recon.parametric import _clamp

MAX_SOLIDS = 16


@dataclass(frozen=True, slots=True)
class GroupFitOps:
    """Geometric and primitive fitting helpers provided by fixtures.py without circular imports."""

    z_bounds: Callable[..., tuple[float, float]]
    ceiling_top: Callable[..., tuple[float, str]]
    radial_core: Callable[..., tuple[float, float, float]]
    rect_box: Callable[..., Solid]
    rbox: Callable[..., Solid]
    xy_clusters: Callable[..., list[np.ndarray]]
    ring_poly: Callable[[float, float, float, float], Polygon]
    taubin_slice_fit: Callable[[np.ndarray, float], tuple[float, float, float, float] | None]
    fit_rect_2d: Callable[[np.ndarray], Any]
    fit_cap_or_base: Callable[..., Solid]
    slice_circle_axis: Callable[[np.ndarray, float, float], tuple[float, float] | None]
    fit_cone_params: Callable[[np.ndarray, np.ndarray, float, float], tuple[float, float, float]]
    fit_curved_rev: Callable[[np.ndarray, np.ndarray, float, float, str], tuple[float, float]]
    boundary_points_2d: Callable[[np.ndarray], np.ndarray]
    rect_boundary_dist: Callable[[np.ndarray, Any], float]
    mantle_points: Callable[[np.ndarray, float, float, float, float], np.ndarray]
    huber_weights: Callable[..., np.ndarray]
    fit_any_shade: Callable[..., Solid]
    canon_yaw: Callable[[float], float]
    has_sector_coverage: Callable[[np.ndarray, float, float, float], bool]
    max_circle_radius: Callable[[np.ndarray, float, float], float]
    is_filled_cluster: Callable[[np.ndarray, float, float, float, float], bool]


def _xy_span(pts: np.ndarray) -> float:
    return max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))


def _assign_clusters(
    pool: np.ndarray, clusters: list[np.ndarray], max_d: float = 0.07, min_pts: int = 8,
) -> list[np.ndarray]:
    if not len(pool):
        return clusters
    dists = np.column_stack([cKDTree(cl[:, :2]).query(pool[:, :2])[0] for cl in clusters])
    owner = np.argmin(dists, axis=1)
    min_d = np.min(dists, axis=1)
    out: list[np.ndarray] = []
    for idx, cl in enumerate(clusters):
        mem = pool[(owner == idx) & (min_d <= max_d)]
        out.append(mem if len(mem) >= min_pts else cl)
    return out


def fit_ring_light(pts: np.ndarray, ceiling_z: float | None, ops: GroupFitOps) -> list[Solid] | None:
    """Fit an annular ceiling/pendant ring light with optional central canopy and suspension holders."""
    if len(pts) < 16 or not (0.22 <= (span := _xy_span(pts)) <= 3.0):
        return None
    z1_all = ops.z_bounds(pts)[1]
    body, canopy_pts = pts, None
    if ceiling_z is not None and math.isfinite(ceiling_z) and z1_all >= float(ceiling_z) - 0.12:
        non_can = pts[pts[:, 2] < float(ceiling_z) - 0.06]
        can_cand = pts[pts[:, 2] >= float(ceiling_z) - 0.06]
        small_can = len(can_cand) < 4 or _xy_span(can_cand) <= 0.65 * span
        if len(non_can) >= 16 and _xy_span(non_can) >= 0.70 * span and len(can_cand) <= 0.25 * len(pts) and small_can:
            body, canopy_pts = non_can, can_cand

    def _densest_z_band(src: np.ndarray, min_pts: int = 16, frac: float = 0.25) -> np.ndarray:
        z_lo, z_hi = ops.z_bounds(src)
        if z_hi - z_lo <= 0.10 or len(src) < 24:
            return src
        n_b = int(_clamp(round((z_hi - z_lo) / 0.025), 5, 30))
        edges = np.linspace(z_lo, z_hi, n_b + 1)
        counts = np.histogram(src[:, 2], bins=edges)[0]
        peak_b = int(np.argmax(counts))
        lo_b = hi_b = peak_b
        thr = max(2.0, frac * float(counts[peak_b]))
        while lo_b > 0 and counts[lo_b - 1] >= thr:
            lo_b -= 1
        while hi_b < n_b - 1 and counts[hi_b + 1] >= thr:
            hi_b += 1
        cand = src[(src[:, 2] >= edges[lo_b] - 1e-6) & (src[:, 2] <= edges[hi_b + 1] + 1e-6)]
        return cand if len(cand) >= min_pts else src

    cand_z = _densest_z_band(body, min_pts=16, frac=0.25)
    ring_pts = cand_z if _xy_span(cand_z) >= 0.70 * span else body

    cx = 0.5 * float(np.percentile(ring_pts[:, 0], 1.0) + np.percentile(ring_pts[:, 0], 99.0))
    cy = 0.5 * float(np.percentile(ring_pts[:, 1], 1.0) + np.percentile(ring_pts[:, 1], 99.0))
    for _ in range(2):
        d = np.hypot(ring_pts[:, 0] - cx, ring_pts[:, 1] - cy)
        if (r95 := float(np.percentile(d, 95.0))) < 0.10 or len(outer := ring_pts[d >= 0.45 * r95]) < 12:
            return None
        sec = np.floor((np.arctan2(outer[:, 1] - cy, outer[:, 0] - cx) + math.pi) / (2.0 * math.pi) * 24.0).astype(int) % 24
        d_out = np.hypot(outer[:, 0] - cx, outer[:, 1] - cy)
        rim_pts = [
            outer[m][int(np.argmin(np.abs(d_out[m] - np.percentile(d_out[m], 85.0)))), :2]
            for s_id in range(24)
            if np.any(m := sec == s_id)
        ]
        if len(rim_pts) >= 8 and (tf := ops.taubin_slice_fit(np.asarray(rim_pts, dtype=float), 2.0 * r95)) is not None:
            cx, cy = tf[0], tf[1]

    d = np.hypot(ring_pts[:, 0] - cx, ring_pts[:, 1] - cy)
    if (r_top := float(np.percentile(d, 98.0))) < 0.11:
        return None
    n_rb = int(_clamp(round(r_top / 0.025), 8, 16))
    r_edges = np.linspace(0.0, r_top, n_rb + 1)
    r_dens = np.histogram(d, bins=r_edges)[0] / np.maximum(math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2), 1e-9)
    peak_rb = int(n_rb // 2 + np.argmax(r_dens[n_rb // 2 :]))
    if r_dens[peak_rb] <= 0.0:
        return None
    b_in = b_out = peak_rb
    while b_in > 0 and r_dens[b_in - 1] >= 0.25 * r_dens[peak_rb]:
        b_in -= 1
    while b_out < n_rb - 1 and r_dens[b_out + 1] >= 0.25 * r_dens[peak_rb]:
        b_out += 1
    d_ann = d[(d >= r_edges[b_in] - 0.015) & (d <= r_edges[b_out + 1] + 0.015)]
    if len(d_ann) < 12:
        return None
    r_in, r_out = float(np.percentile(d_ann, 5.0)), float(np.percentile(d_ann, 95.0))
    r_out = min(r_out, ops.max_circle_radius(pts, cx, cy))
    if r_in >= r_out or r_in < 0.40 * r_out or not (0.018 <= r_out - r_in <= 0.60 * r_out) or r_out < 0.11:
        return None

    d_body = np.hypot(body[:, 0] - cx, body[:, 1] - cy)
    r_ring = 0.5 * (r_in + r_out)
    inner_area = math.pi * (0.60 * r_out) ** 2
    inner_dens = float(np.sum(d_body < 0.60 * r_out)) / max(inner_area, 1e-9)
    ring_area = math.pi * ((r_ring + 0.05) ** 2 - max(r_ring - 0.05, 0.0) ** 2)
    ring_dens = float(np.sum((d_body >= r_ring - 0.05) & (d_body <= r_ring + 0.05))) / max(ring_area, 1e-9)
    if ring_dens <= 0.0 or inner_dens >= 0.35 * ring_dens:
        return None

    ann_pts = ring_pts[(d >= r_in - 0.015) & (d <= r_out + 0.015)]
    sectors = np.floor((np.arctan2(ann_pts[:, 1] - cy, ann_pts[:, 0] - cx) + math.pi) / (2.0 * math.pi) * 12.0).astype(int) % 12
    if len(np.unique(sectors)) < 9:
        return None

    ann_all = body[(d_body >= r_in - 0.015) & (d_body <= r_out + 0.015)]
    ann_z = _densest_z_band(ann_all if len(ann_all) >= 12 else ann_pts, min_pts=12, frac=0.35)
    z_r0, z_r1 = ops.z_bounds(ann_z)
    z_r0 = z_r1 - 0.025 if z_r1 - z_r0 < 0.02 else z_r0
    can_z1 = (
        float(ceiling_z)
        if ceiling_z is not None and math.isfinite(ceiling_z)
        else (ops.z_bounds(canopy_pts)[1] if canopy_pts is not None and len(canopy_pts) >= 4 else None)
    )
    hanging = can_z1 is not None and can_z1 > z_r1 + 0.06
    if not hanging and ceiling_z is not None:
        z_r1, _ = ops.ceiling_top(z_r1, ceiling_z)
    solids: list[Solid] = [extrusion("ring", ops.ring_poly(cx, cy, r_out, r_in), z_r0, z_r1)]
    if hanging and can_z1 is not None:
        r_can = _clamp(0.28 * r_out, 0.05, min(0.12, 0.85 * r_in))
        solids.append(cylinder("canopy", cx, cy, r_can, can_z1 - 0.025, can_z1, source="prior"))
        r_mid = 0.5 * (r_in + r_out)
        for k in range(3):
            ang = k * 2.0 * math.pi / 3.0
            hx, hy = cx + r_mid * math.cos(ang), cy + r_mid * math.sin(ang)
            solids.append(cylinder("holder", hx, hy, 0.005, z_r1, can_z1, source="prior"))
    return solids


def _fit_similar_shades(items: list[tuple[np.ndarray, float, float]], ops: GroupFitOps) -> list[Solid]:
    """Fit all candidate forms jointly to similarly sized shades; best error sum wins, median dims."""
    centers: list[tuple[float, float]] = []
    rects: list[Any] = []
    bpts_list: list[np.ndarray] = []
    cyl_r: list[float] = []
    cone_rb: list[float] = []
    cone_rt: list[float] = []
    dup_r: list[float] = []
    ddn_r: list[float] = []
    ell_r: list[float] = []
    err_sum = {"cylinder": 0.0, "cone": 0.0, "dome_up": 0.0, "dome_dn": 0.0, "ellipsoid": 0.0, "box": 0.0}
    has_rev_axis = True

    filled_flags: list[bool] = []
    sector_ok_list: list[bool] = []
    r_lims: list[float] = []

    for cl, sz0, sz1 in items:
        h_i = max(sz1 - sz0, 0.02)
        rect_i = ops.fit_rect_2d(cl[:, :2])
        rects.append(rect_i)
        bpts_i = ops.boundary_points_2d(cl[:, :2])
        bpts_list.append(bpts_i)
        err_sum["box"] += ops.rect_boundary_dist(bpts_i, rect_i) if rect_i is not None else 1e6

        axis_i = ops.slice_circle_axis(cl, sz0, sz1) if h_i >= 0.035 else None
        if axis_i is None:
            has_rev_axis = False
            if rect_i is not None:
                cx_i, cy_i = rect_i.cx, rect_i.cy
            else:
                cx_i, cy_i = ops.radial_core(cl, 90.0, 0.02, 1.5)[:2]
        else:
            cx_i, cy_i = axis_i
        centers.append((cx_i, cy_i))
        filled_flags.append(ops.is_filled_cluster(cl, cx_i, cy_i, sz0, sz1))
        sector_ok_list.append(ops.has_sector_coverage(cl, cx_i, cy_i, 0.60))
        r_lim_i = ops.max_circle_radius(cl, cx_i, cy_i)
        r_lims.append(r_lim_i)

        mpts = ops.mantle_points(cl, cx_i, cy_i, sz0, sz1)
        d = np.hypot(mpts[:, 0] - cx_i, mpts[:, 1] - cy_i)
        z = mpts[:, 2]
        rc = float(np.median(d))
        for _ in range(4):
            w = ops.huber_weights(d - rc)
            rc = float(np.dot(w, d) / max(float(w.sum()), 1e-12))
        rc = _clamp(rc, 0.005, max(r_lim_i, 0.005))
        cyl_r.append(rc)
        err_sum["cylinder"] += float(np.median(np.abs(d - rc)))

        rb, rt, ec = ops.fit_cone_params(d, z, sz0, sz1)
        cone_rb.append(min(rb, max(r_lim_i, 0.005)))
        cone_rt.append(min(rt, max(r_lim_i, 0.005)))
        err_sum["cone"] += ec

        ru, eu = ops.fit_curved_rev(d, z, sz0, sz1, "dome_up", max_r=max(r_lim_i, 0.01))
        dup_r.append(ru)
        err_sum["dome_up"] += eu

        rd, ed = ops.fit_curved_rev(d, z, sz0, sz1, "dome_dn", max_r=max(r_lim_i, 0.01))
        ddn_r.append(rd)
        err_sum["dome_dn"] += ed

        re, ee = ops.fit_curved_rev(d, z, sz0, sz1, "ellipsoid", max_r=max(r_lim_i, 0.01))
        ell_r.append(re)
        err_sum["ellipsoid"] += ee

    all_rects = all(r is not None for r in rects)
    all_sectors_ok = all(sector_ok_list)
    if sum(filled_flags) >= max(1, (len(items) + 1) // 2):
        f_centers: list[tuple[float, float]] = []
        f_z: list[tuple[float, float]] = []
        f_r92: list[float] = []
        shrink_count = 0
        for cl, _, _ in items:
            fcx = 0.5 * float(np.percentile(cl[:, 0], 2.0) + np.percentile(cl[:, 0], 98.0))
            fcy = 0.5 * float(np.percentile(cl[:, 1], 2.0) + np.percentile(cl[:, 1], 98.0))
            fz0, fz1 = (float(v) for v in np.percentile(cl[:, 2], [0.5, 99.5]))
            fz1 = max(fz1, fz0 + 0.02)
            d_cl = np.hypot(cl[:, 0] - fcx, cl[:, 1] - fcy)
            r_lim = ops.max_circle_radius(cl, fcx, fcy)
            r_p92 = min(float(np.percentile(d_cl, 92.0)), max(r_lim, 0.01))
            f_centers.append((fcx, fcy))
            f_z.append((fz0, fz1))
            f_r92.append(r_p92)
            cz_cl, hh_cl = 0.5 * (fz0 + fz1), 0.5 * (fz1 - fz0)
            mid_d = d_cl[np.abs(cl[:, 2] - cz_cl) <= 0.35 * hh_cl]
            top_d = d_cl[(cl[:, 2] - cz_cl) >= 0.60 * hh_cl]
            bot_d = d_cl[(cz_cl - cl[:, 2]) >= 0.60 * hh_cl]
            if len(mid_d) >= 6 and len(top_d) >= 4 and len(bot_d) >= 4:
                rm, rt, rb = float(np.percentile(mid_d, 92.0)), float(np.percentile(top_d, 92.0)), float(np.percentile(bot_d, 92.0))
                # Filled scans bias the mantle fit. Compare the outer radii in
                # equal height bands, giving the two sparse ends equal weight.
                levels = np.linspace(fz0, fz1, 8)
                bands = [d_cl[(cl[:, 2] >= a) & (cl[:, 2] < b)] for a, b in zip(levels, levels[1:])]
                curved = False
                if min(map(len, bands)) >= 8:
                    radii = np.array([np.percentile(band, 90) for band in bands])
                    u = np.linspace(-1, 1, len(radii))
                    arc = np.polyfit(u, radii, 2)
                    line = np.polyfit(u, radii, 1)
                    curved = (arc[0] < -0.06 * rm and
                              np.linalg.norm(radii - np.polyval(arc, u)) < 0.8 * np.linalg.norm(radii - np.polyval(line, u)))
                if curved or (rt <= 0.85 * rm and rb <= 0.85 * rm):
                    shrink_count += 1
        r_mean = float(np.mean(f_r92))
        if all(ops.has_sector_coverage(cl, fcx, fcy, 0.60) for (cl, _, _), (fcx, fcy) in zip(items, f_centers)):
            if shrink_count >= max(1, (len(items) + 1) // 2):
                # A filled scan has many interior samples. Use the shell for the outer diameter.
                r_mean = float(np.median([np.percentile(np.hypot(cl[:, 0] - x, cl[:, 1] - y), 97)
                                          for (cl, _, _), (x, y) in zip(items, f_centers)]))
                spheres: list[Solid] = []
                for (fcx, fcy), (fz0, fz1) in zip(f_centers, f_z):
                    if 0.70 * 2.0 * r_mean <= fz1 - fz0 <= 1.20 * 2.0 * r_mean:
                        cz = 0.5 * (fz0 + fz1)
                        spheres.append(ellipsoid("shade", fcx, fcy, r_mean, r_mean, cz - r_mean, cz + r_mean))
                    else:
                        spheres.append(ellipsoid("shade", fcx, fcy, r_mean, r_mean, fz0, fz1))
                return spheres
            if not (all_rects and float(np.median([r.corner_p95 for r in rects])) >= 1.13):
                return [cylinder("shade", fcx, fcy, r_mean, fz0, fz1) for (fcx, fcy), (fz0, fz1) in zip(f_centers, f_z)]
        if all_rects:
            sx_med = float(np.median([r.sx for r in rects]))
            sy_med = float(np.median([r.sy for r in rects]))
            return [ops.rect_box("shade", r_i.cx, r_i.cy, sx_med, sy_med, fz0, fz1, yaw=r_i.yaw) for r_i, (fz0, fz1) in zip(rects, f_z)]

    if not has_rev_axis or not all_sectors_ok or float(np.median([sz1 - sz0 for _, sz0, sz1 in items])) < 0.035:
        if all_rects:
            aspects = [max(r.sx, r.sy) / max(min(r.sx, r.sy), 1e-6) for r in rects]
            out_ell = float(np.median([r.outside_ell_frac for r in rects]))
            c95 = float(np.median([r.corner_p95 for r in rects]))
            sx_med = float(np.median([r.sx for r in rects]))
            sy_med = float(np.median([r.sy for r in rects]))
            if all_sectors_ok and 1.25 < float(np.median(aspects)) <= 1.6 and out_ell < 0.06 and c95 < 1.14:
                return [
                    ellipsoid("shade", cx_i, cy_i, 0.5 * sx_med, 0.5 * sy_med, sz0, sz1, yaw=r_i.yaw)
                    for (cx_i, cy_i), r_i, (_, sz0, sz1) in zip(centers, rects, items)
                ]
            if not all_sectors_ok or c95 >= 1.13 or err_sum["box"] < err_sum["cylinder"]:
                return [
                    ops.rect_box("shade", r_i.cx, r_i.cy, sx_med, sy_med, sz0, sz1, yaw=r_i.yaw)
                    for r_i, (_, sz0, sz1) in zip(rects, items)
                ]
        r_med = min(float(np.median(cyl_r)), min(r_lims))
        return [cylinder("shade", cx_i, cy_i, max(r_med, 0.005), sz0, sz1) for (cx_i, cy_i), (_, sz0, sz1) in zip(centers, items)]

    best_rev_kind = "cylinder"
    best_rev_err = err_sum["cylinder"]
    for cand_kind in ("dome_up", "dome_dn", "ellipsoid"):
        if err_sum[cand_kind] < best_rev_err:
            best_rev_kind = cand_kind
            best_rev_err = err_sum[cand_kind]
    rb_med = float(np.median(cone_rb))
    rt_med = float(np.median(cone_rt))
    if err_sum["cone"] < 0.85 * err_sum["cylinder"] and err_sum["cone"] < best_rev_err and abs(rt_med - rb_med) >= 0.012:
        best_rev_kind = "cone"
        best_rev_err = err_sum["cone"]

    if all_rects:
        c95_med = float(np.median([r.corner_p95 for r in rects]))
        sx_med = float(np.median([r.sx for r in rects]))
        sy_med = float(np.median([r.sy for r in rects]))
        if c95_med >= 1.13 and err_sum["box"] < best_rev_err:
            return [
                ops.rect_box("shade", r_i.cx, r_i.cy, sx_med, sy_med, sz0, sz1, yaw=r_i.yaw)
                for r_i, (_, sz0, sz1) in zip(rects, items)
            ]
        aspects = [max(r.sx, r.sy) / max(min(r.sx, r.sy), 1e-6) for r in rects]
        out_ell = float(np.median([r.outside_ell_frac for r in rects]))
        mean_rev = best_rev_err / max(len(items), 1)
        if (
            mean_rev > max(0.018, 0.10 * max(sx_med, sy_med))
            and 1.25 < float(np.median(aspects)) <= 1.6
            and out_ell < 0.06
            and c95_med < 1.14
        ):
            return [
                ellipsoid("shade", r_i.cx, r_i.cy, 0.5 * sx_med, 0.5 * sy_med, sz0, sz1, yaw=r_i.yaw)
                for r_i, (_, sz0, sz1) in zip(rects, items)
            ]

    if best_rev_kind == "cylinder":
        r_med = float(np.median(cyl_r))
        return [cylinder("shade", cx_i, cy_i, r_med, sz0, sz1) for (cx_i, cy_i), (_, sz0, sz1) in zip(centers, items)]
    if best_rev_kind == "cone":
        return [cone("shade", cx_i, cy_i, rb_med, rt_med, sz0, sz1) for (cx_i, cy_i), (_, sz0, sz1) in zip(centers, items)]
    if best_rev_kind == "ellipsoid":
        r_med = float(np.median(ell_r))
        return [ellipsoid("shade", cx_i, cy_i, r_med, r_med, sz0, sz1) for (cx_i, cy_i), (_, sz0, sz1) in zip(centers, items)]
    r_med = float(np.median(dup_r if best_rev_kind == "dome_up" else ddn_r))
    up_flag = best_rev_kind == "dome_up"
    return [dome("shade", cx_i, cy_i, r_med, r_med, sz0, sz1, up=up_flag) for (cx_i, cy_i), (_, sz0, sz1) in zip(centers, items)]


def fit_multi_shade(pts: np.ndarray, ceiling_z: float | None, ops: GroupFitOps) -> list[Solid] | None:
    """Fit 2-7 hanging lamp shades, unifying shape and median dimensions across similarly sized shades."""
    if len(pts) < 20:
        return None
    z1_all = ops.z_bounds(pts)[1]
    body, canopy_pts = pts, None
    if ceiling_z is not None and math.isfinite(ceiling_z) and z1_all >= float(ceiling_z) - 0.12:
        b_pts = pts[pts[:, 2] < float(ceiling_z) - 0.08]
        c_pts = pts[pts[:, 2] >= float(ceiling_z) - 0.08]
        if len(b_pts) >= 16:
            body = b_pts
            canopy_pts = c_pts if len(c_pts) >= 4 else None

    bz0, bz1 = ops.z_bounds(body)
    shade_pool = body
    if bz1 - bz0 > 0.15 and len(body) >= 30:
        n_b = int(_clamp(round((bz1 - bz0) / 0.04), 4, 40))
        edges = np.linspace(bz0, bz1, n_b + 1)
        counts = np.histogram(body[:, 2], bins=edges)[0]
        cut_i = n_b - 1
        while cut_i > 1 and counts[cut_i] < max(3, 0.12 * int(counts.max())):
            cut_i -= 1
        if bz1 - float(edges[cut_i + 1]) >= 0.05 and len(cand := body[body[:, 2] <= float(edges[cut_i + 1])]) >= 16:
            shade_pool = cand

    core = shade_pool
    if len(shade_pool) >= 30:
        nb = np.asarray([len(idx) - 1 for idx in cKDTree(shade_pool[:, :2]).query_ball_point(shade_pool[:, :2], 0.065)], dtype=int)
        thresh = max(2, int(0.15 * float(np.median(nb)))) if float(np.median(nb)) >= 4.0 else 1
        if len(kept := shade_pool[nb >= thresh]) >= 16:
            core = kept

    clusters = ops.xy_clusters(core, cell=0.04, min_points=8, diag=False)
    if len(clusters) < 2:
        return None
    clusters = clusters[: min(len(clusters), 7)]
    min_sep = min(
        math.hypot(*(np.median(clusters[i][:, :2], axis=0) - np.median(clusters[j][:, :2], axis=0)))
        for i in range(len(clusters))
        for j in range(i + 1, len(clusters))
    )
    if min_sep < 0.14:
        return None

    assigned = _assign_clusters(shade_pool, clusters, 0.07, 8)
    raw_items: list[tuple[np.ndarray, float, float, float, float]] = []
    for cl in assigned:
        sz0, sz1 = ops.z_bounds(cl)
        sz1 = max(sz1, sz0 + 0.02)
        rect_i = ops.fit_rect_2d(cl[:, :2])
        d_est = 0.5 * (rect_i.sx + rect_i.sy) if rect_i is not None else 2.0 * ops.radial_core(cl, 90.0, 0.02, 1.5)[2]
        raw_items.append((cl, sz0, sz1, d_est, sz1 - sz0))

    shades_by_idx: list[Solid | None] = [None] * len(raw_items)
    used = [False] * len(raw_items)
    for idx, item in enumerate(raw_items):
        if used[idx]:
            continue
        _, _, _, d0, h0 = item
        group_ids = [
            j
            for j, cand in enumerate(raw_items)
            if not used[j] and 0.70 * d0 <= cand[3] <= 1.30 * d0 and 0.70 * h0 <= cand[4] <= 1.30 * h0
        ]
        d_med = float(np.median([raw_items[j][3] for j in group_ids]))
        h_med = float(np.median([raw_items[j][4] for j in group_ids]))
        group_ids = [
            j
            for j in group_ids
            if 0.70 * d_med <= raw_items[j][3] <= 1.30 * d_med and 0.70 * h_med <= raw_items[j][4] <= 1.30 * h_med
        ]
        if len(group_ids) >= 2:
            fitted = _fit_similar_shades([(raw_items[j][0], raw_items[j][1], raw_items[j][2]) for j in group_ids], ops)
            for j, sol in zip(group_ids, fitted):
                shades_by_idx[j] = sol
                used[j] = True
        else:
            cl, sz0, sz1, _, _ = item
            shades_by_idx[idx] = ops.fit_any_shade(cl, sz0, sz1, max_ell_aspect=1.6)
            used[idx] = True
    shades = [s for s in shades_by_idx if s is not None]

    shades_top = max(s.z1 for s in shades)
    top_solid: Solid | None = None
    if canopy_pts is not None:
        cz0, cz1 = ops.z_bounds(canopy_pts)
        cz1, _ = ops.ceiling_top(cz1, ceiling_z)
        bar_z0 = min(cz0, cz1 - 0.025)
        if len(canopy_pts) >= 8 and (cr := ops.fit_rect_2d(canopy_pts[:, :2])) is not None:
            if cr.sx / max(cr.sy, 1e-6) >= 2.0 and cr.sx >= 0.45:
                top_solid = ops.rbox("bar", cr, bar_z0, cz1)
            else:
                top_solid = ops.fit_cap_or_base("canopy", canopy_pts, bar_z0, cz1, 0.03, 0.30)
        else:
            top_solid = cylinder("canopy", *ops.radial_core(canopy_pts, 85.0, 0.04, 0.25), bar_z0, cz1)
    elif ceiling_z is not None and math.isfinite(ceiling_z) and float(ceiling_z) > shades_top + 0.03:
        cz1 = float(ceiling_z)
        bar_z0 = cz1 - 0.025
        br = ops.fit_rect_2d(np.asarray([[s.cx, s.cy] for s in shades]))
        if br is not None and br.sx >= 0.40 and br.sy <= 0.18:
            top_solid = ops.rect_box("bar", br.cx, br.cy, br.sx + 0.12, 0.08, bar_z0, cz1, yaw=br.yaw, source="prior")
        else:
            mx = float(np.mean([s.cx for s in shades]))
            my = float(np.mean([s.cy for s in shades]))
            top_solid = cylinder("canopy", mx, my, 0.08, bar_z0, cz1, source="prior")

    solids: list[Solid] = [top_solid] if top_solid is not None else []
    for shade in shades:
        solids.append(shade)
        if top_solid is not None and top_solid.outline().buffer(0.05).contains(Point(shade.cx, shade.cy)):
            cord_top: float | None = top_solid.z0
        elif ceiling_z is not None and math.isfinite(ceiling_z):
            cord_top = float(ceiling_z)
        else:
            cord_top = top_solid.z0 if top_solid is not None else None
        if cord_top is not None and cord_top > shade.z1 + 0.015 and len(solids) < MAX_SOLIDS:
            solids.append(cylinder("cord", shade.cx, shade.cy, 0.006, shade.z1, cord_top, source="prior"))
    return solids[:MAX_SOLIDS]


def _initial_star_center(bar_pts: np.ndarray, hub_cand: np.ndarray | None, span: float) -> tuple[float, float]:
    if hub_cand is not None and len(hub_cand) >= 4:
        return float(np.median(hub_cand[:, 0])), float(np.median(hub_cand[:, 1]))
    z75 = float(np.percentile(bar_pts[:, 2], 75.0))
    upper = bar_pts[bar_pts[:, 2] >= z75]
    if len(upper) >= 6 and _xy_span(upper) < 0.55 * span:
        return float(np.median(upper[:, 0])), float(np.median(upper[:, 1]))
    counts = np.asarray(
        [len(idx) for idx in cKDTree(bar_pts[:, :2]).query_ball_point(bar_pts[:, :2], 0.09)],
        dtype=float,
    )
    dense = bar_pts[counts >= float(np.percentile(counts, 80.0))]
    if len(dense) >= 4:
        return float(np.median(dense[:, 0])), float(np.median(dense[:, 1]))
    return float(np.median(bar_pts[:, 0])), float(np.median(bar_pts[:, 1]))


def _arm_z_bounds(z_vals: np.ndarray, fallback_z: np.ndarray) -> tuple[float, float]:
    src = z_vals if len(z_vals) >= 10 else fallback_z
    z15, z85 = (float(v) for v in np.percentile(src, [15.0, 85.0]))
    thick = _clamp(z85 - z15, 0.03, 0.10)
    if 0.03 <= z85 - z15 <= 0.10:
        return z15, z85
    z_mid = 0.5 * (z15 + z85)
    return z_mid - 0.5 * thick, z_mid + 0.5 * thick


def fit_star_light(pts: np.ndarray, ceiling_z: float | None, ops: GroupFitOps) -> list[Solid] | None:
    """Fit a 3-8 arm star ceiling light via modulo-360 ray peaks and iterative center refinement."""
    if len(pts) < 24 or not (0.40 <= (span := _xy_span(pts)) <= 2.20):
        return None
    z0_all, z1_all = ops.z_bounds(pts)
    bar_pts = pts
    hub_cand: np.ndarray | None = None
    if ceiling_z is not None and math.isfinite(ceiling_z) and z1_all - z0_all > 0.10:
        non_hub = pts[pts[:, 2] < float(ceiling_z) - 0.05]
        h_cand = pts[pts[:, 2] >= float(ceiling_z) - 0.05]
        if len(non_hub) >= 20 and len(h_cand) >= 3 and _xy_span(h_cand) < 0.55 * span and _xy_span(non_hub) >= 0.75 * span:
            bar_pts = non_hub
            hub_cand = h_cand

    cx, cy = _initial_star_center(bar_pts, hub_cand, span)
    kernel = np.array([0.15, 0.25, 0.40, 0.25, 0.15], dtype=float)
    phis: list[float] = []

    for _ in range(3):
        r = np.hypot(bar_pts[:, 0] - cx, bar_pts[:, 1] - cy)
        if (r_max := float(np.percentile(r, 98.0))) < 0.16:
            return None
        r_cut = _clamp(0.35 * r_max, 0.08, 0.20)
        outer = bar_pts[r > r_cut]
        if len(outer) < 12:
            return None

        ang_deg = np.degrees(np.arctan2(outer[:, 1] - cy, outer[:, 0] - cx)) % 360.0
        hist = np.histogram(ang_deg, bins=120, range=(0.0, 360.0))[0]
        smooth = np.convolve(np.concatenate((hist[-2:], hist, hist[:2])), kernel, mode="valid")
        peak_thr = max(2.0, 0.18 * float(smooth.max()))
        peaks = sorted(
            (
                i
                for i in range(120)
                if smooth[i] >= smooth[(i - 1) % 120] and smooth[i] >= smooth[(i + 1) % 120] and smooth[i] >= peak_thr
            ),
            key=lambda i: -smooth[i],
        )
        chosen: list[float] = []
        for idx in peaks:
            ang = (idx + 0.5) * 3.0
            if all(min(abs(ang - c), 360.0 - abs(ang - c)) >= 20.0 for c in chosen):
                chosen.append(ang)
            if len(chosen) >= 8:
                break
        if len(chosen) < 3:
            return None

        phis = []
        eq_a, eq_b = [], []
        rel_all = bar_pts[:, :2] - np.array([cx, cy], dtype=float)
        for ang in chosen:
            diff = np.abs(ang_deg - ang)
            in_pk = np.minimum(diff, 360.0 - diff) <= 16.0
            if int(in_pk.sum()) < 3:
                continue
            rad = np.radians(ang_deg[in_pk])
            phi = math.atan2(float(np.sin(rad).mean()), float(np.cos(rad).mean()))
            phis.append(phi)
            u_k = np.array([math.cos(phi), math.sin(phi)], dtype=float)
            v_k = np.array([-math.sin(phi), math.cos(phi)], dtype=float)
            u_p = rel_all @ u_k
            v_p = rel_all @ v_k
            arm_m = (u_p >= max(0.06, 0.5 * r_cut)) & (np.abs(v_p) <= 0.11)
            if int(arm_m.sum()) >= 4:
                eq_a.append(v_k)
                eq_b.append(float(v_k @ np.array([cx, cy])) + float(np.median(v_p[arm_m])))

        if len(phis) < 3:
            return None
        if len(eq_a) >= 3:
            mat_a = np.asarray(eq_a, dtype=float)
            if np.linalg.matrix_rank(mat_a) == 2:
                c_fit = np.linalg.lstsq(mat_a, np.asarray(eq_b, dtype=float), rcond=None)[0]
                if math.hypot(float(c_fit[0]) - cx, float(c_fit[1]) - cy) <= 0.35 * span:
                    cx, cy = float(c_fit[0]), float(c_fit[1])

    r = np.hypot(bar_pts[:, 0] - cx, bar_pts[:, 1] - cy)
    if (r_max := float(np.percentile(r, 98.0))) < 0.16:
        return None
    r_cut = _clamp(0.35 * r_max, 0.08, 0.20)
    outer = bar_pts[r > r_cut]
    if len(outer) < 12:
        return None

    rel_out = outer[:, :2] - np.array([cx, cy], dtype=float)
    valid_phis: list[float] = []
    min_arm_pts = max(4, int(0.06 * len(outer)))
    for phi in phis:
        u_k = np.array([math.cos(phi), math.sin(phi)], dtype=float)
        v_k = np.array([-math.sin(phi), math.cos(phi)], dtype=float)
        u_p = rel_out @ u_k
        v_p = rel_out @ v_k
        if int(np.sum((u_p > 0.04) & (np.abs(v_p) <= 0.10))) >= min_arm_pts:
            valid_phis.append(phi)
    phis = valid_phis[:8]
    if not (3 <= len(phis) <= 8):
        return None
    if max(abs(math.sin(phis[i] - phis[j])) for i in range(len(phis)) for j in range(i + 1, len(phis))) < math.sin(math.radians(20.0)):
        return None

    ray_dists = []
    for phi in phis:
        u_k = np.array([math.cos(phi), math.sin(phi)], dtype=float)
        v_k = np.array([-math.sin(phi), math.cos(phi)], dtype=float)
        u_p = rel_out @ u_k
        v_p = rel_out @ v_k
        ray_dists.append(np.where(u_p > 0.04, np.abs(v_p), np.hypot(u_p, v_p)))
    if float(np.mean(np.min(np.column_stack(ray_dists), axis=1) <= 0.10)) < 0.70:
        return None

    rel_all = bar_pts[:, :2] - np.array([cx, cy], dtype=float)
    arm_data: list[dict[str, Any]] = []
    for phi in phis:
        u_k = np.array([math.cos(phi), math.sin(phi)], dtype=float)
        v_k = np.array([-math.sin(phi), math.cos(phi)], dtype=float)
        u_p = rel_all @ u_k
        v_p = rel_all @ v_k
        on_arm = (u_p >= 0.04) & (np.abs(v_p) <= 0.10)
        if int(on_arm.sum()) < 6:
            return None
        v_off = float(np.median(v_p[on_arm]))
        arm_out = (u_p >= max(0.08, 0.30 * r_max)) & (np.abs(v_p - v_off) <= 0.11)
        if int(arm_out.sum()) < 4:
            arm_out = on_arm
        sy = _clamp(float(np.percentile(v_p[arm_out], 90.0) - np.percentile(v_p[arm_out], 10.0)), 0.04, 0.20)
        u_tip = float(np.percentile(u_p[on_arm], 99.0))
        arm_data.append({"phi": phi, "u_k": u_k, "v_k": v_k, "v_off": v_off, "sy": sy, "u_tip": u_tip, "arm_out": arm_out})

    r_hub = _clamp(0.75 * max(item["sy"] for item in arm_data), 0.05, 0.14)
    z_out_all = bar_pts[r > r_hub + 0.01, 2]
    if len(z_out_all) < 12:
        z_out_all = bar_pts[:, 2]

    # Final angle refinement per arm from the principal axis of arm points outside the hub
    ray_dirs = [(math.cos(item["phi"]), math.sin(item["phi"])) for item in arm_data]
    ray_perp = np.column_stack([
        np.abs(-s_a * rel_all[:, 0] + c_a * rel_all[:, 1])
        for c_a, s_a in ray_dirs
    ])
    ray_fwd = np.column_stack([
        c_a * rel_all[:, 0] + s_a * rel_all[:, 1]
        for c_a, s_a in ray_dirs
    ])
    ray_dist = np.where(ray_fwd > 0.0, ray_perp, np.hypot(rel_all[:, :1], rel_all[:, 1:2]))
    closest_ray = np.argmin(ray_dist, axis=1)
    for k, item in enumerate(arm_data):
        phi_cur = item["phi"]
        for pass_band in (0.10, max(0.06, 0.75 * item["sy"])):
            u_k = np.array([math.cos(phi_cur), math.sin(phi_cur)], dtype=float)
            v_k = np.array([-math.sin(phi_cur), math.cos(phi_cur)], dtype=float)
            u_p = rel_all @ u_k
            v_p = rel_all @ v_k
            on_k = (u_p >= 0.04) & (np.abs(v_p) <= 0.10)
            v_off = float(np.median(v_p[on_k])) if int(on_k.sum()) >= 6 else item["v_off"]
            arm_mask = (u_p > r_hub + 0.02) & (np.abs(v_p - v_off) <= pass_band) & (closest_ray == k)
            if int(arm_mask.sum()) < 6:
                arm_mask = (u_p > r_hub + 0.02) & (np.abs(v_p - v_off) <= pass_band)
            if int(arm_mask.sum()) < 6:
                continue
            pts_k = rel_all[arm_mask]
            cov_k = ((pts_k - pts_k.mean(axis=0)).T @ (pts_k - pts_k.mean(axis=0))) / len(pts_k)
            evals_k, evecs_k = np.linalg.eigh(cov_k)
            e_max = evecs_k[:, 1]
            if float(e_max @ u_k) < 0.0:
                e_max = -e_max
            if evals_k[1] > 2.0 * max(float(evals_k[0]), 1e-9) and float(e_max @ u_k) >= math.cos(math.radians(15.0)):
                phi_cur = math.atan2(float(e_max[1]), float(e_max[0]))
        u_k = np.array([math.cos(phi_cur), math.sin(phi_cur)], dtype=float)
        v_k = np.array([-math.sin(phi_cur), math.cos(phi_cur)], dtype=float)
        u_p = rel_all @ u_k
        v_p = rel_all @ v_k
        on_arm = (u_p >= 0.04) & (np.abs(v_p) <= 0.10)
        if int(on_arm.sum()) >= 6:
            v_off = float(np.median(v_p[on_arm]))
            arm_out = (u_p >= max(0.08, 0.30 * r_max)) & (np.abs(v_p - v_off) <= 0.11)
            if int(arm_out.sum()) < 4:
                arm_out = on_arm
            item["phi"] = phi_cur
            item["u_k"] = u_k
            item["v_k"] = v_k
            item["v_off"] = v_off
            item["sy"] = _clamp(float(np.percentile(v_p[arm_out], 90.0) - np.percentile(v_p[arm_out], 10.0)), 0.04, 0.20)
            item["u_tip"] = float(np.percentile(u_p[on_arm], 99.0))
            item["arm_out"] = arm_out

    used = [False] * len(arm_data)
    bars: list[Solid] = []
    for i, ai in enumerate(arm_data):
        if used[i]:
            continue
        pair_j: int | None = None
        best_ang = math.radians(5.0)
        for j in range(i + 1, len(arm_data)):
            if used[j]:
                continue
            aj = arm_data[j]
            ang_diff = abs(((aj["phi"] - ai["phi"]) % (2.0 * math.pi)) - math.pi)
            if ang_diff <= best_ang:
                th = ops.canon_yaw(
                    math.atan2(
                        math.sin(ai["phi"]) - math.sin(aj["phi"]),
                        math.cos(ai["phi"]) - math.cos(aj["phi"]),
                    )
                )
                v_mid = np.array([-math.sin(th), math.cos(th)], dtype=float)
                lat_i = float(np.median(rel_all[ai["arm_out"]] @ v_mid))
                lat_j = float(np.median(rel_all[aj["arm_out"]] @ v_mid))
                if abs(lat_i - lat_j) < 0.02:
                    pair_j = j
                    best_ang = ang_diff

        if pair_j is not None:
            aj = arm_data[pair_j]
            used[i] = used[pair_j] = True
            th = ops.canon_yaw(
                math.atan2(
                    math.sin(ai["phi"]) - math.sin(aj["phi"]),
                    math.cos(ai["phi"]) - math.cos(aj["phi"]),
                )
            )
            u_mid = np.array([math.cos(th), math.sin(th)], dtype=float)
            v_mid = np.array([-math.sin(th), math.cos(th)], dtype=float)
            u_all = rel_all @ u_mid
            v_all = rel_all @ v_mid
            v_c = 0.5 * (float(np.median(rel_all[ai["arm_out"]] @ v_mid)) + float(np.median(rel_all[aj["arm_out"]] @ v_mid)))
            on_bar = np.abs(v_all - v_c) <= 0.10
            bar_out = on_bar & (np.abs(u_all) > r_hub + 0.01)
            sy = (
                _clamp(float(np.percentile(v_all[bar_out], 90.0) - np.percentile(v_all[bar_out], 10.0)), 0.04, 0.20)
                if int(bar_out.sum()) >= 8
                else 0.5 * (ai["sy"] + aj["sy"])
            )
            u0 = float(np.percentile(u_all[on_bar], 1.0))
            u1 = float(np.percentile(u_all[on_bar], 99.0))
            if u1 - u0 < 0.28:
                return None
            bz0, bz1 = _arm_z_bounds(bar_pts[bar_out, 2], z_out_all)
            u_mid_val = 0.5 * (u0 + u1)
            bars.append(
                ops.rect_box(
                    "bar",
                    cx + u_mid_val * float(u_mid[0]) + v_c * float(v_mid[0]),
                    cy + u_mid_val * float(u_mid[1]) + v_c * float(v_mid[1]),
                    u1 - u0,
                    sy,
                    bz0,
                    bz1,
                    yaw=th,
                )
            )
        else:
            used[i] = True
            u_k, v_k, v_off = ai["u_k"], ai["v_k"], ai["v_off"]
            u0 = max(0.0, 0.7 * r_hub)
            u1 = ai["u_tip"]
            if u1 - u0 < 0.12:
                return None
            arm_z_m = ((rel_all @ u_k) > r_hub + 0.01) & (np.abs((rel_all @ v_k) - v_off) <= max(0.08, 0.7 * ai["sy"]))
            bz0, bz1 = _arm_z_bounds(bar_pts[arm_z_m, 2], z_out_all)
            u_mid_val = 0.5 * (u0 + u1)
            bars.append(
                ops.rect_box(
                    "bar",
                    cx + u_mid_val * float(u_k[0]) + v_off * float(v_k[0]),
                    cy + u_mid_val * float(u_k[1]) + v_off * float(v_k[1]),
                    u1 - u0,
                    ai["sy"],
                    bz0,
                    bz1,
                    yaw=ops.canon_yaw(ai["phi"]),
                )
            )

    bars_z0 = min(b.z0 for b in bars)
    bars_z1 = max(b.z1 for b in bars)
    if ceiling_z is not None and math.isfinite(ceiling_z):
        cz1 = float(ceiling_z)
        hub_z0 = min(bars_z0, cz1 - 0.03)
        hub_z1 = max(cz1, hub_z0 + 0.02)
    else:
        hub_z0 = min(bars_z0, z1_all - 0.03)
        hub_z1 = max(z1_all, hub_z0 + 0.02)
    return [*bars, cylinder("hub", cx, cy, r_hub, hub_z0, hub_z1, source="prior")][:MAX_SOLIDS]


def _track_spot_peaks(
    below: np.ndarray, u_axis: np.ndarray, centre_xy: np.ndarray,
) -> tuple[list[np.ndarray], float] | None:
    """Separate track spotlight heads using local maxima of smoothed 0.04 m axial point counts."""
    if len(below) < 12:
        return None
    u_vals = (below[:, :2] - centre_xy) @ u_axis
    u_min, u_max = float(u_vals.min()), float(u_vals.max())
    if u_max - u_min < 0.14:
        return None
    step = 0.04
    n_bins = max(int(math.ceil((u_max - u_min) / step)), 4)
    edges = np.linspace(u_min - 1e-6, u_min + n_bins * step + 1e-6, n_bins + 1)
    counts = np.histogram(u_vals, bins=edges)[0]
    smooth = np.convolve(np.pad(counts.astype(float), 1), np.array([0.125, 0.75, 0.125]), mode="valid")
    centers = 0.5 * (edges[:-1] + edges[1:])
    pk_min = max(2.0, 0.15 * float(smooth.max()))

    peaks: list[int] = []
    i = 0
    while i < n_bins:
        left_ok = i == 0 or smooth[i] >= smooth[i - 1]
        j = i
        while j + 1 < n_bins and smooth[j + 1] == smooth[i]:
            j += 1
        right_ok = j == n_bins - 1 or smooth[j] > smooth[j + 1]
        if left_ok and right_ok and smooth[i] >= pk_min:
            peaks.append((i + j) // 2)
        i = j + 1

    while len(peaks) >= 2:
        worst_idx: int | None = None
        worst_score = -1.0
        for k in range(len(peaks) - 1):
            a, b = peaks[k], peaks[k + 1]
            dist = float(centers[b] - centers[a])
            valley = float(smooth[a : b + 1].min())
            smaller = min(float(smooth[a]), float(smooth[b]))
            if dist < 0.10 or valley > 0.65 * smaller:
                score = (10.0 if dist < 0.10 else 0.0) + valley / max(smaller, 1e-6)
                if score > worst_score:
                    worst_score = score
                    worst_idx = k if smooth[a] <= smooth[b] else k + 1
        if worst_idx is None:
            break
        peaks.pop(worst_idx)

    if not (2 <= len(peaks) <= 6):
        return None

    valley_ratios = [
        float(smooth[peaks[k] : peaks[k + 1] + 1].min()) / max(min(float(smooth[peaks[k]]), float(smooth[peaks[k + 1]])), 1e-6)
        for k in range(len(peaks) - 1)
    ]
    splits = [
        float(centers[peaks[k] + int(np.argmin(smooth[peaks[k] : peaks[k + 1] + 1]))])
        for k in range(len(peaks) - 1)
    ]
    bounds = [-math.inf, *splits, math.inf]
    clusters: list[np.ndarray] = []
    for k in range(len(peaks)):
        sub = below[(u_vals >= bounds[k]) & (u_vals < bounds[k + 1])]
        if len(sub) < 5 or _xy_span(sub) > 0.30:
            return None
        clusters.append(sub)
    if sum(len(c) for c in clusters) < 0.70 * len(below):
        return None
    return clusters, max(valley_ratios)


def fit_track_system(points: np.ndarray, ceiling_z: float | None, ops: GroupFitOps) -> list[Solid] | None:
    """Fit a linear track rail with 2-6 cylindrical or conical spotlight heads."""
    z0, z_pts_max = ops.z_bounds(points)
    z1, top_src = ops.ceiling_top(z_pts_max, ceiling_z)
    h = z1 - z0
    rect = ops.fit_rect_2d(points[:, :2])
    if h < 0.06 or rect is None or rect.sx / max(rect.sy, 1e-6) < 2.5 or rect.sx < 0.40:
        return None

    u_axis = np.array([math.cos(rect.yaw), math.sin(rect.yaw)], dtype=float)
    c_xy = np.array([rect.cx, rect.cy], dtype=float)

    candidates: list[tuple[float, list[np.ndarray], float]] = []
    z_scan_hi = min(z1 - 0.02, z_pts_max - 0.005)
    z_scan_lo = max(z0 + 0.04, z_pts_max - 0.16)
    for zc in np.arange(z_scan_hi, z_scan_lo, -0.015):
        res = _track_spot_peaks(points[points[:, 2] < float(zc)], u_axis, c_xy)
        if res is not None:
            candidates.append((float(zc), res[0], res[1]))
    if not candidates:
        return None

    min_vr = min(vr for _, _, vr in candidates)
    rail_cut, clusters, _ = next(
        (zc, cl, vr) for zc, cl, vr in candidates if vr <= min_vr + 0.01
    )
    rail_pts = points[points[:, 2] >= rail_cut]
    rr = (ops.fit_rect_2d(rail_pts[:, :2]) if len(rail_pts) >= 8 else None) or rect
    rail_meas_z0 = ops.z_bounds(rail_pts)[0] if len(rail_pts) >= 6 else rail_cut
    rail_z0 = min(max(rail_cut, rail_meas_z0), z1 - 0.02)
    solids: list[Solid] = [
        ops.rect_box(
            "track",
            rr.cx,
            rr.cy,
            rr.sx,
            _clamp(rr.sy, 0.03, 0.12),
            rail_z0,
            z1,
            yaw=rr.yaw,
            source=top_src if len(rail_pts) >= 6 else "prior",
        )
    ]

    for sub in clusters:
        hz0, hz1 = ops.z_bounds(sub)
        if rail_z0 - hz1 > 0.15:
            return None
        hz1 = min(max(hz1, rail_z0 + 0.01), z1)
        hz0 = hz1 - 0.06 if hz1 - hz0 < 0.02 else hz0
        axis = ops.slice_circle_axis(sub, hz0, hz1)
        cx_h, cy_h = axis if axis is not None else (float(np.median(sub[:, 0])), float(np.median(sub[:, 1])))
        d_h = np.hypot(sub[:, 0] - cx_h, sub[:, 1] - cy_h)
        r_cyl = _clamp(float(np.median(d_h)), 0.02, 0.15)
        err_cyl = float(np.median(np.abs(d_h - r_cyl)))
        rb, rt, err_cone = ops.fit_cone_params(d_h, sub[:, 2], hz0, hz1)
        if err_cone < 0.75 * err_cyl and err_cyl - err_cone > 0.0015 and abs(rt - rb) >= 0.012 and max(rb, rt) <= 0.18:
            solids.append(cone("head", cx_h, cy_h, _clamp(rb, 0.015, 0.16), _clamp(rt, 0.015, 0.16), hz0, hz1))
        else:
            solids.append(cylinder("head", cx_h, cy_h, r_cyl, hz0, hz1))
    return solids[:MAX_SOLIDS]


def fit_light_groups(pts: np.ndarray, ceiling_z: float | None, ops: GroupFitOps) -> list[list[Solid] | None]:
    """Run all composite ceiling/pendant light fitters on cleaned points."""
    return [
        fit_ring_light(pts, ceiling_z, ops),
        fit_multi_shade(pts, ceiling_z, ops),
        fit_star_light(pts, ceiling_z, ops),
        fit_track_system(pts, ceiling_z, ops),
    ]
