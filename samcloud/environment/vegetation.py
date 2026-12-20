# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Measured tree and shrub instances from classified points and a DTM.

Every value is measured from the points.  A value the data cannot support is
``None`` (never guessed or defaulted).  ``dtm_sampler`` is a callable taking an
``(N, 2)`` array of local XY and returning ``(N,)`` terrain heights (NaN where
the terrain is unknown).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree
from shapely import concave_hull
from shapely.geometry import MultiPoint, Polygon

from samcloud.drone.contracts import (
    LOW_VEGETATION,
    MEDIUM_VEGETATION,
    SHRUB,
    TREE,
    TREE_TRUNK,
    Evidence,
    PointSet,
    QAEntry,
    ShrubInstance,
    TreeInstance,
    load_drone_config,
)
from samcloud.ortho.vector.raster_grid import RasterGrid
from samcloud.ortho.vector.trees import (
    TrunkSettings,
    _kasa_fit,
    detect_crowns,
    fit_trunk_diameter,
)

logger = logging.getLogger(__name__)

DtmSampler = Callable[[np.ndarray], np.ndarray]

_CROWN_DETECT_MIN_HEIGHT_M = 0.5   # detect low objects too, so they can be reported as rejected
_MIN_TRUNK_POINTS = 20
_TRUNK_BAND_M = (1.0, 1.6)
_TRUNK_FIT_MAX_RMS_M = 0.03
_SHRUB_EPS_M = 0.3
_SHRUB_MIN_POINTS = 10


def _vegetation_config(config: dict | None) -> dict:
    cfg = load_drone_config()["vegetation"] if config is None else config
    return cfg.get("vegetation", cfg)


def _sample(dtm_sampler: DtmSampler, xy: np.ndarray) -> np.ndarray:
    return np.asarray(dtm_sampler(np.asarray(xy, dtype=np.float64).reshape(-1, 2)), dtype=np.float64)


def canopy_height_model(
    ps: PointSet, dtm_sampler: DtmSampler, resolution: float = 0.25
) -> tuple[np.ndarray, RasterGrid | None]:
    """Max(Z - DTM) of tree-class points per cell; NaN where no tree point fell.

    Returns ``(chm, grid)``; with no tree points ``(empty (0,0) array, None)``.
    """
    mask = np.asarray(ps.classes) == TREE
    if not mask.any():
        return np.zeros((0, 0), dtype=np.float32), None
    xyz = np.asarray(ps.xyz, dtype=np.float64)[mask]
    ground = _sample(dtm_sampler, xyz[:, :2])
    ok = np.isfinite(ground)
    xyz, ground = xyz[ok], ground[ok]
    if len(xyz) == 0:
        return np.zeros((0, 0), dtype=np.float32), None
    pad = 2
    min_x = float(xyz[:, 0].min()) - pad * resolution
    max_y = float(xyz[:, 1].max()) + pad * resolution
    width = int(math.ceil((xyz[:, 0].max() - min_x) / resolution)) + pad + 1
    height = int(math.ceil((max_y - xyz[:, 1].min()) / resolution)) + pad + 1
    grid = RasterGrid(min_x, max_y, resolution, width, height)
    cols = np.clip(((xyz[:, 0] - min_x) / resolution).astype(int), 0, width - 1)
    rows = np.clip(((max_y - xyz[:, 1]) / resolution).astype(int), 0, height - 1)
    chm = np.full((height, width), -np.inf, dtype=np.float64)
    np.maximum.at(chm, (rows, cols), xyz[:, 2] - ground)
    chm[~np.isfinite(chm)] = np.nan
    return chm.astype(np.float32), grid


def _fill_chm(chm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Close sampling holes inside canopies: returns (filled chm, canopy mask)."""
    observed = np.isfinite(chm)
    mask = ndimage.binary_closing(observed, structure=np.ones((3, 3), bool), iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    value = np.where(observed, chm, 0.0)
    weight = observed.astype(np.float64)
    num = gaussian_filter(value, 1.5)
    den = gaussian_filter(weight, 1.5)
    interp = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    filled = np.where(observed, chm, interp)
    filled = np.where(mask, filled, np.nan)
    return filled.astype(np.float32), mask


# Multi-band trunk fit (``vegetation.trunk.multi_band``): the trunk (seen from below by a 360 camera) is fitted slice by slice
_MULTI_BAND = {"enabled": True, "band_m": [0.3, 2.5], "slice_m": 0.3, "min_slice_points": 12, "min_slices": 3,
               "max_spread": 0.25}


def _trunk_config(cfg: dict) -> dict:
    """Trunk gates with the documented defaults (``vegetation.trunk.*``)."""
    base = {"max_rms_m": _TRUNK_FIT_MAX_RMS_M, "min_points": _MIN_TRUNK_POINTS, "min_diameter_m": 0.05,
            "max_diameter_m": 2.0, "band_m": list(_TRUNK_BAND_M), "search_radius_m": 1.0}
    base.update(cfg.get("trunk", {}) or {})
    base["multi_band"] = {**_MULTI_BAND, **(base.get("multi_band") or {})}
    return base


def _trunk_diameter(
    trunk_xyz: np.ndarray, trunk_xy: tuple[float, float], base_z: float, trunk_cfg: dict | None = None,
) -> tuple[float | None, float | None]:
    """Circle fit on the trunk height band; (diameter, rms) or (None, None) when any gate fails."""
    tc = _trunk_config({"trunk": trunk_cfg or {}})
    lo, hi = float(tc["band_m"][0]), float(tc["band_m"][1])
    z = trunk_xyz[:, 2] - base_z
    band = trunk_xyz[(z >= lo) & (z <= hi)][:, :2]
    if len(band) < int(tc["min_points"]):
        return None, None
    settings = replace(TrunkSettings(), min_points=int(tc["min_points"]),
                       min_diameter_m=float(tc["min_diameter_m"]), max_diameter_m=float(tc["max_diameter_m"]),
                       search_radius_m=float(tc["search_radius_m"]))
    diameter = fit_trunk_diameter(band, trunk_xy, settings)
    if diameter is None:
        return None, None
    a = np.column_stack([2 * band[:, 0], 2 * band[:, 1], np.ones(len(band))])
    b = (band ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    centre = sol[:2]
    resid = np.hypot(band[:, 0] - centre[0], band[:, 1] - centre[1]) - diameter / 2.0
    rms = float(np.sqrt(np.mean(resid ** 2)))
    if rms >= float(tc["max_rms_m"]):
        return None, rms
    if not float(tc["min_diameter_m"]) <= diameter <= float(tc["max_diameter_m"]):
        return None, rms
    return float(diameter), rms


def trunk_diameter_bands(
    trunk_xyz: np.ndarray, trunk_xy: tuple[float, float], base_z: float, trunk_cfg: dict | None = None,
) -> tuple[float, float, dict] | None:
    """Robust trunk diameter from circle fits on several height slices: ``(diameter, rms, info)`` or None.

    Every ``slice_m`` slice of the band ``band_m`` above the terrain with at least ``min_slice_points`` points within
    ``search_radius_m`` of the trunk gets its own RANSAC circle fit (``fit_trunk_diameter``: inlier share and angular
    coverage gates).  The diameter is the median of the accepted slices; slices off the median by more than
    ``max_spread`` are dropped and at least ``min_slices`` must remain, so one branch stub, a bench leaning on the
    trunk or one noisy slice cannot decide.  ``rms`` is the pooled radial residual of the kept slices around their own
    fitted circles; ``info`` has the slice count, the relative spread and the per-slice diameters."""
    tc = _trunk_config({"trunk": trunk_cfg or {}})
    mb = tc["multi_band"]
    if not mb.get("enabled", True):
        return None
    pts = np.asarray(trunk_xyz, dtype=np.float64).reshape(-1, 3)
    z = pts[:, 2] - float(base_z)
    near = np.hypot(pts[:, 0] - trunk_xy[0], pts[:, 1] - trunk_xy[1]) <= float(tc["search_radius_m"])
    lo, hi, step = float(mb["band_m"][0]), float(mb["band_m"][1]), float(mb["slice_m"])
    need = int(mb["min_slice_points"])
    settings = replace(TrunkSettings(), min_points=need, min_inliers=max(int(0.6 * need), 6),
                       min_diameter_m=float(tc["min_diameter_m"]), max_diameter_m=float(tc["max_diameter_m"]),
                       search_radius_m=float(tc["search_radius_m"]))
    fits: list[tuple[float, float]] = []                  # (diameter, slice rms)
    for z0 in np.arange(lo, hi - 1e-9, step):
        sl = pts[near & (z >= z0) & (z < z0 + step)][:, :2]
        if len(sl) < need:
            continue
        diameter = fit_trunk_diameter(sl, trunk_xy, settings)
        circle = _kasa_fit(sl) if diameter is not None else None
        if diameter is None or circle is None:
            continue
        resid = np.hypot(sl[:, 0] - circle[0], sl[:, 1] - circle[1]) - circle[2]
        fits.append((float(diameter), float(np.sqrt(np.mean(resid ** 2)))))
    if len(fits) < int(mb["min_slices"]):
        return None
    d = np.array([f[0] for f in fits])
    median = float(np.median(d))
    keep = np.abs(d - median) <= float(mb["max_spread"]) * median
    if int(keep.sum()) < int(mb["min_slices"]):
        return None
    d_kept = d[keep]
    diameter = float(np.median(d_kept))
    if not float(tc["min_diameter_m"]) <= diameter <= float(tc["max_diameter_m"]):
        return None
    rms = float(np.sqrt(np.mean(np.array([f[1] for f, k in zip(fits, keep) if k]) ** 2)))
    return diameter, rms, {"bands": int(keep.sum()), "bands_tried": len(fits),
                           "spread": round(float((d_kept.max() - d_kept.min()) / diameter), 3),
                           "band_diameters_m": [round(float(v), 3) for v in d_kept]}


_ESTIMATE_BAND_M = (0.3, 2.5)
_ESTIMATE_MIN_POINTS = 8


def trunk_diameter_estimate(
    trunk_xyz: np.ndarray, trunk_xy: tuple[float, float], base_z: float, trunk_cfg: dict | None = None,
) -> float | None:
    """Robust trunk diameter from the trunk points when the strict circle fit fails (sparse, one-sided or noisy).

    Band 0.3..2.5 m above the terrain within ``search_radius_m`` of the trunk: an algebraic (Kasa) circle fit is used
    when its residual is plausible (<= 25 % of the radius + 3 cm), otherwise twice the p80 distance from the median
    centre.  The value must lie within ``min_diameter_m``..``max_diameter_m`` (0.05..2 m), else None.
    """
    tc = _trunk_config({"trunk": trunk_cfg or {}})
    pts = np.asarray(trunk_xyz, dtype=np.float64).reshape(-1, 3)
    z = pts[:, 2] - float(base_z)
    near = np.hypot(pts[:, 0] - trunk_xy[0], pts[:, 1] - trunk_xy[1]) <= float(tc["search_radius_m"])
    band = pts[(z >= _ESTIMATE_BAND_M[0]) & (z <= _ESTIMATE_BAND_M[1]) & near][:, :2]
    if len(band) < _ESTIMATE_MIN_POINTS:
        return None
    lo, hi = float(tc["min_diameter_m"]), float(tc["max_diameter_m"])
    a = np.column_stack([2 * band[:, 0], 2 * band[:, 1], np.ones(len(band))])
    b = (band ** 2).sum(axis=1)
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        radius = math.sqrt(max(float(sol[2] + sol[0] ** 2 + sol[1] ** 2), 0.0))
        resid = np.hypot(band[:, 0] - sol[0], band[:, 1] - sol[1]) - radius
        rms = float(np.sqrt(np.mean(resid ** 2)))
        if lo <= 2 * radius <= hi and rms <= 0.25 * radius + 0.03:
            return float(2 * radius)
    except (np.linalg.LinAlgError, ValueError):
        pass
    centre = np.median(band, axis=0)
    diameter = 2.0 * float(np.percentile(np.hypot(band[:, 0] - centre[0], band[:, 1] - centre[1]), 80))
    return diameter if lo <= diameter <= hi else None


def crown_width_xy(crown_xyz: np.ndarray, crown_base_z: float | None = None) -> tuple[float, float] | None:
    """Crown extent along local x and y (p2..p98 of the crown points above the crown base); None below 20 points."""
    pts = np.asarray(crown_xyz, dtype=np.float64).reshape(-1, 3)
    if crown_base_z is not None and math.isfinite(float(crown_base_z)):
        pts = pts[pts[:, 2] >= float(crown_base_z)]
    if len(pts) < 20:
        return None
    lo, hi = np.percentile(pts[:, :2], 2, axis=0), np.percentile(pts[:, :2], 98, axis=0)
    width = hi - lo
    return (float(width[0]), float(width[1])) if np.all(width > 0) else None


# ---------------------------------------------------------------------------
# Crown shape fit
# ---------------------------------------------------------------------------

CROWN_SHAPES = ("sphere", "ellipsoid", "cone", "umbrella", "cylinder")

_PROFILES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "ellipsoid": lambda h: np.sqrt(np.clip(1.0 - (2.0 * h - 1.0) ** 2, 0.0, 1.0)),
    "cone": lambda h: 1.0 - h,                       # conifer / pyramid: widest at the base, apex up
    "cylinder": lambda h: np.ones_like(h),           # columnar
}


@dataclass
class CrownFit:
    """Result of :func:`fit_crown_shape`; heights are absolute local Z."""

    shape: str
    status: str                       # "measured" | "assumed"
    base_z: float | None
    top_z: float | None
    diameter_m: float | None          # None when not measurable (caller keeps its own estimate)
    offset_xy: tuple[float, float]    # crown centre minus the reference position
    residual: float | None            # normalised profile RMS of the chosen shape
    residuals: dict[str, float] = field(default_factory=dict)   # all candidates (diagnostics)
    centre_xy: tuple[float, float] | None = None                # crown centre (centroid XY of the crown points)


def _crown_config(cfg: dict | None) -> dict:
    base = {"min_crown_points": 150, "slices": 12, "min_slice_points": 15, "base_radius_fraction": 0.2,
            "sphere_aspect_tol": 0.15, "margin": 0.15, "cone_rho": -0.6, "cylinder_aspect": 1.8,
            "cylinder_cv": 0.15, "envelope_percentile": 90.0, "umbrella_aspect": 0.6}
    base.update((cfg or {}).get("crown", {}) or {})
    return base


def _slice_envelope(rad: np.ndarray, z: np.ndarray, edges: np.ndarray, min_points: int, percentile: float) -> np.ndarray:
    """Upper envelope per height slice: the p90 radial distance from the crown axis; NaN below ``min_points``."""
    out = np.full(len(edges) - 1, np.nan)
    slot = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, len(edges) - 2)
    for k in range(len(edges) - 1):
        r = rad[slot == k]
        if len(r) >= min_points:
            out[k] = float(np.percentile(r, percentile))
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or np.ptp(y) <= 0:
        return 0.0
    from scipy.stats import spearmanr
    rho = float(spearmanr(x, y)[0])
    return rho if math.isfinite(rho) else 0.0


def fit_crown_shape(
    crown_xyz: np.ndarray, config: dict | None = None, *, reference_xy: tuple[float, float] | None = None,
) -> CrownFit:
    """Pick the crown shape (sphere/ellipsoid/cone/umbrella/cylinder) from the upper envelope r(z).

    The radius per height slice is the p90 radial distance from the crown axis (centroid XY), slices with
    fewer than ``min_slice_points`` are ignored, r is normalised by its maximum and z by the crown height.
    The ellipsoid is the default; another shape must (a) pass its own qualification and (b) have a residual
    at least ``margin`` (15 %) lower than the ellipsoid's:
    cone = r falls with height (Spearman <= -0.6 over the upper 70 %), cylinder = height/diameter >= 1.8 and a
    flat profile (CV <= 0.15 over the middle 80 %).  An ellipsoid that is much wider than tall
    (height/diameter < ``umbrella_aspect``) is an umbrella (flattened, rounded dome).  Shapes with the apex down do not exist.
    An ellipsoid whose height/diameter is within 1 +- ``sphere_aspect_tol`` is a sphere.
    Crown base = lowest height whose radius reaches ``base_radius_fraction`` of the maximum (trunk and stray
    low points are excluded).  Too few points or slices give an ellipsoid with status ``assumed``.
    """
    c = _crown_config(config)
    pts = np.asarray(crown_xyz, dtype=np.float64).reshape(-1, 3)
    top = float(np.percentile(pts[:, 2], 99)) if len(pts) else float("nan")
    median_xy = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))) if len(pts) else None
    assumed = CrownFit("ellipsoid", "assumed", None, top if math.isfinite(top) else None, None, (0.0, 0.0), None,
                       centre_xy=median_xy)
    if len(pts) < int(c["min_crown_points"]):
        return assumed
    min_pts, pct = int(c["min_slice_points"]), float(c["envelope_percentile"])
    centre = pts[:, :2].mean(axis=0)
    rad = np.hypot(pts[:, 0] - centre[0], pts[:, 1] - centre[1])
    zmin = float(np.percentile(pts[:, 2], 1))
    if top - zmin < 0.5:
        return assumed
    coarse = np.linspace(zmin, top, max(4, int(math.ceil((top - zmin) / 0.25))) + 1)
    ext = _slice_envelope(rad, pts[:, 2], coarse, min_pts, pct)
    if np.count_nonzero(np.isfinite(ext)) < 4:
        return assumed
    wide = np.flatnonzero(np.nan_to_num(ext, nan=0.0) >= float(c["base_radius_fraction"]) * float(np.nanmax(ext)))
    base = float(coarse[wide[0]]) if len(wide) else zmin
    height = top - base
    if height < 0.5:
        return assumed
    keep = pts[:, 2] >= base
    cp, crad = pts[keep], rad[keep]
    edges = np.linspace(base, top, int(c["slices"]) + 1)
    data = _slice_envelope(crad, cp[:, 2], edges, min_pts, pct)
    ok = np.isfinite(data)
    if ok.sum() < 5:
        return assumed
    d = data[ok] / float(data[ok].max())
    h_mid = ((edges[:-1] + edges[1:]) / 2.0 - base)[ok] / height
    # Crown diameter: 2x median of the per-direction maximum radial extent (12 directions, p98).
    rel = cp[:, :2] - centre
    sec = (np.floor((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) / (2 * np.pi) * 12).astype(int)) % 12
    ext12 = [float(np.percentile(crad[sec == q], 98)) for q in range(12) if np.count_nonzero(sec == q) >= 3]
    diameter = 2.0 * float(np.median(ext12)) if len(ext12) >= 6 else None
    # Unit-profile maximum inside every slice vs. the normalised envelope (free scale).
    sub = np.linspace(0.0, 1.0, 6)
    slice_h = (edges[:-1, None] + sub[None, :] * np.diff(edges)[:, None] - base) / height
    residuals: dict[str, float] = {}
    for name, fn in _PROFILES.items():
        model = np.max(fn(slice_h), axis=1)[ok]
        denom = float(np.dot(model, model))
        if denom <= 1e-12:
            continue
        scale = float(np.dot(model, d)) / denom
        residuals[name] = float(np.sqrt(np.mean((d - scale * model) ** 2)))
    # Cone = (truncated) cone with the apex UP: a straight envelope r = a + b*h with b < 0; a real conifer is
    # cut off at the tip, so the apex radius is fitted instead of forced to zero.
    slope, intercept = np.polyfit(h_mid, d, 1)
    line_rms = float(np.sqrt(np.mean((d - (intercept + slope * h_mid)) ** 2)))
    residuals["cone"] = line_rms if slope < 0 and intercept > 0 else float("inf")
    limit = (1.0 - float(c["margin"])) * residuals["ellipsoid"]
    upper = h_mid >= 0.3
    qualified: list[str] = []
    if residuals["cone"] <= limit and _spearman(h_mid[upper], d[upper]) <= float(c["cone_rho"]):
        qualified.append("cone")
    if residuals["cylinder"] <= limit and diameter and height / diameter >= float(c["cylinder_aspect"]):
        middle = (h_mid >= 0.1) & (h_mid <= 0.9)
        if middle.sum() >= 3 and float(np.std(d[middle]) / max(float(np.mean(d[middle])), 1e-9)) <= float(c["cylinder_cv"]):
            qualified.append("cylinder")
    best = min(qualified, key=residuals.get) if qualified else "ellipsoid"
    if best == "ellipsoid" and diameter and abs(height / diameter - 1.0) <= float(c["sphere_aspect_tol"]):
        best = "sphere"
    elif best == "ellipsoid" and diameter and height / diameter < float(c["umbrella_aspect"]):
        best = "umbrella"
    offset = (0.0, 0.0)
    if reference_xy is not None:
        offset = (float(centre[0] - reference_xy[0]), float(centre[1] - reference_xy[1]))
    return CrownFit(best, "measured", base, top, diameter, offset,
                    residuals["ellipsoid" if best in ("sphere", "umbrella") else best], residuals,
                    (float(centre[0]), float(centre[1])))


def detect_trees(
    ps: PointSet, dtm_sampler: DtmSampler, *, config: dict | None = None
) -> list[TreeInstance]:
    """Measured tree instances (watershed crowns, trunk circle fit); weak ones are 'rejected'."""
    cfg = _vegetation_config(config)
    min_height = float(cfg.get("tree_min_height_m", 2.0))
    min_points = int(cfg.get("tree_min_points", 200))
    chm_raw, grid = canopy_height_model(ps, dtm_sampler)
    if grid is None:
        return []
    chm, mask = _fill_chm(chm_raw)
    detect_min = min(_CROWN_DETECT_MIN_HEIGHT_M, min_height)
    crowns, labels = detect_crowns(chm, mask, grid, min_height=detect_min, return_labels=True)
    if not crowns:
        return []

    xyz = np.asarray(ps.xyz, dtype=np.float64)
    classes = np.asarray(ps.classes)

    def labels_of(idx: np.ndarray) -> np.ndarray:
        cols = np.floor((xyz[idx, 0] - grid.min_x) / grid.pixel_size).astype(int)
        rows = np.floor((grid.max_y - xyz[idx, 1]) / grid.pixel_size).astype(int)
        inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
        out = np.zeros(len(idx), dtype=np.int32)
        out[inside] = labels[rows[inside], cols[inside]]
        return out

    tree_idx = np.flatnonzero(classes == TREE)
    trunk_idx = np.flatnonzero(classes == TREE_TRUNK)
    tree_lab = labels_of(tree_idx)
    trunk_lab = labels_of(trunk_idx)

    trees: list[TreeInstance] = []
    used: set[int] = set()
    for crown in sorted(crowns, key=lambda c: (c.trunk[0], c.trunk[1])):
        prow, pcol = grid.local_to_pixel(*crown.trunk)
        label = int(labels[int(round(prow)), int(round(pcol))])
        if label == 0 or label in used:
            continue
        used.add(label)
        own_tree = tree_idx[tree_lab == label]
        own_trunk = trunk_idx[trunk_lab == label]
        notes: dict = {}
        tc = _trunk_config(cfg)
        min_trunk = int(tc["min_points"])
        fit = fit_crown_shape(xyz[own_tree], cfg, reference_xy=(float(crown.trunk[0]), float(crown.trunk[1])))
        # Crown = where its points are (centroid); trunk = measured position, else the crown centre.
        crown_xy = fit.centre_xy if fit.centre_xy is not None else (float(crown.trunk[0]), float(crown.trunk[1]))
        if len(own_trunk) >= min_trunk:
            trunk_xy = (float(xyz[own_trunk, 0].mean()), float(xyz[own_trunk, 1].mean()))
            notes["trunk_xy"] = "trunk_points"
        else:
            trunk_xy = crown_xy
            notes["trunk_xy"] = "crown_center"
        fit.offset_xy = (float(crown_xy[0] - trunk_xy[0]), float(crown_xy[1] - trunk_xy[1]))
        base = _sample(dtm_sampler, np.array([trunk_xy]))[0]
        indices = np.concatenate([own_tree, own_trunk]).astype(np.int64)
        views = 0
        if ps.view_count is not None and len(indices):
            views = int(np.median(np.asarray(ps.view_count)[indices]))
        evidence = Evidence(views=views, points=int(len(indices)), notes=notes)
        crown_d = 2.0 * math.sqrt(float(np.count_nonzero(labels == label)) * grid.pixel_size ** 2 / math.pi)
        if fit.diameter_m is not None and fit.status == "measured":
            crown_d = float(fit.diameter_m)
        crown_kw = dict(crown_shape=fit.shape, crown_shape_status=fit.status, crown_base_z=fit.base_z,
                        crown_top_z=fit.top_z, crown_offset_xy=fit.offset_xy, crown_fit_residual=fit.residual)
        if not np.isfinite(base):
            trees.append(TreeInstance(len(trees), trunk_xy, float("nan"), None, crown_d, None, indices,
                                      evidence, "rejected", "no terrain height at trunk position", **crown_kw))
            continue
        height = float(np.percentile(xyz[own_tree, 2], 99) - base) if len(own_tree) else None
        # Trunk candidates: class-95 points plus tree points that lie below the crown base.
        candidates = xyz[own_trunk]
        if fit.base_z is not None and len(own_tree):
            below = xyz[own_tree][xyz[own_tree, 2] < fit.base_z - 0.05]
            if len(below):
                near = np.hypot(below[:, 0] - trunk_xy[0], below[:, 1] - trunk_xy[1]) <= float(tc["search_radius_m"])
                candidates = np.vstack([candidates, below[near]])
        trunk_d, rms = (None, None)
        if len(candidates) >= min_trunk:
            banded = trunk_diameter_bands(candidates, trunk_xy, float(base), tc)
            if banded is not None and banded[0] < crown_d:        # several slices agree: more robust than the single band
                trunk_d, rms = banded[0], banded[1]
                notes["trunk_fit"] = "bands"
                notes["trunk_bands"] = banded[2]["bands"]
                notes["trunk_band_spread"] = banded[2]["spread"]
            else:
                trunk_d, rms = _trunk_diameter(candidates, trunk_xy, float(base), tc)
        estimate = None
        if trunk_d is None and len(candidates):
            estimate = trunk_diameter_estimate(candidates, trunk_xy, float(base), tc)
            if estimate is not None and estimate >= crown_d:
                estimate = None                        # a trunk is never wider than its crown
        crown_kw["trunk_estimate_m"] = estimate
        crown_kw["crown_width_xy"] = crown_width_xy(xyz[own_tree], fit.base_z) if len(own_tree) else None
        evidence.rmse = rms
        status, reason = "ok", ""
        if height is None or height < min_height:
            status, reason = "rejected", f"height below minimum {min_height:.1f} m"
        elif len(indices) < min_points:
            status, reason = "rejected", f"fewer than {min_points} points"
        trees.append(TreeInstance(len(trees), trunk_xy, float(base), height, crown_d, trunk_d, indices,
                                  evidence, status, reason, trunk_measured=trunk_d is not None, **crown_kw))
    return trees


def _connected_clusters(xy: np.ndarray, eps: float) -> np.ndarray:
    """Connected-component labels of points closer than eps (DBSCAN with minPts=1)."""
    tree = cKDTree(xy)
    pairs = tree.query_pairs(eps, output_type="ndarray")
    n = len(xy)
    if len(pairs) == 0:
        return np.arange(n)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def detect_shrubs(
    ps: PointSet, dtm_sampler: DtmSampler, *, min_area: float = 0.5, max_height: float = 3.0, raised_min_m: float | None = 0.5,
) -> list[ShrubInstance]:
    """Shrub / hedge clusters with concave outline and p95 height.

    Candidates: class 94 (legacy shrub code), untreed medium vegetation and -- shrubs are *low vegetation* in the
    classification -- low-vegetation points standing ``raised_min_m`` .. ``max_height`` above the terrain (a lawn stays a
    lawn; a green roof is far above the terrain and never a shrub).  ``raised_min_m=None`` keeps the old candidates."""
    xyz = np.asarray(ps.xyz, dtype=np.float64)
    classes = np.asarray(ps.classes)
    ground = np.full(len(xyz), np.nan)
    low = (classes == LOW_VEGETATION) if raised_min_m is not None else np.zeros(len(classes), dtype=bool)
    cand = np.flatnonzero((classes == SHRUB) | (classes == MEDIUM_VEGETATION) | low)
    if len(cand) == 0:
        return []
    ground[cand] = _sample(dtm_sampler, xyz[cand, :2])
    rel = xyz[:, 2] - ground
    ok = np.isfinite(rel[cand])
    is_medium = (classes[cand] == MEDIUM_VEGETATION) | (classes[cand] == LOW_VEGETATION)
    keep = ok & (~is_medium | (rel[cand] < max_height))
    if raised_min_m is not None:
        keep &= (classes[cand] != LOW_VEGETATION) | (rel[cand] >= float(raised_min_m))
    cand = cand[keep]
    if len(cand) == 0:
        return []
    if np.any(classes == TREE):
        chm, grid = canopy_height_model(ps, dtm_sampler)
        if grid is not None:
            _, mask = _fill_chm(chm)
            cols = np.floor((xyz[cand, 0] - grid.min_x) / grid.pixel_size).astype(int)
            rows = np.floor((grid.max_y - xyz[cand, 1]) / grid.pixel_size).astype(int)
            inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
            in_tree = np.zeros(len(cand), dtype=bool)
            in_tree[inside] = mask[rows[inside], cols[inside]]
            drop = in_tree & ((classes[cand] == MEDIUM_VEGETATION) | (classes[cand] == LOW_VEGETATION))
            cand = cand[~drop]
    if len(cand) == 0:
        return []
    comp = _connected_clusters(xyz[cand, :2], _SHRUB_EPS_M)
    shrubs: list[ShrubInstance] = []
    for cid in np.unique(comp):
        idx = cand[comp == cid]
        if len(idx) < _SHRUB_MIN_POINTS:
            continue
        hull = concave_hull(MultiPoint(xyz[idx, :2]), ratio=0.3)
        outline = hull if isinstance(hull, Polygon) else Polygon()
        height = float(np.percentile(rel[idx], 95))
        views = 0
        if ps.view_count is not None:
            views = int(np.median(np.asarray(ps.view_count)[idx]))
        evidence = Evidence(views=views, points=int(len(idx)))
        status, reason = "ok", ""
        lowest = float(np.percentile(rel[idx], 2))
        # Points only well above the terrain (a plant on a wall, in a raised planter, on a roof edge): the body
        # starts at its points, not at the ground (a tall column standing on the ground had no points below)
        base_rel = lowest if raised_min_m is not None and lowest > float(raised_min_m) + SHRUB_RAISED_GAP_M else 0.0
        fill = (shrub_body_fill(np.column_stack([xyz[idx, :2], rel[idx]]), outline, height, max(float(raised_min_m or 0.0), base_rel))
                if raised_min_m is not None else 1.0)
        if outline.area < min_area:
            status, reason = "rejected", f"outline area below {min_area:.2f} m2"
        elif height > max_height:
            status, reason = "rejected", f"height above {max_height:.1f} m (not a shrub)"
        elif fill < SHRUB_MIN_FILL:  # No body without matching points (a few branches give no 3 m shrub)
            status, reason = "rejected", f"body backed by its points on {fill:.0%} only (< {SHRUB_MIN_FILL:.0%})"
        shrubs.append(ShrubInstance(len(shrubs), outline, height, evidence, status, reason, base_rel_m=round(base_rel, 3)))
    return shrubs


SHRUB_UNDER_CROWN_SHARE = 0.5   # A shrub this much under a tree crown ...
SHRUB_CROWN_GAP_M = 0.5         # ... reaching within this of the crown base is that tree's crown, no separate body
SHRUB_MIN_FILL = 0.25           # a shrub body whose 0.5 m cells / 0.25 m layers hold points on less than this is no shrub
SHRUB_RAISED_GAP_M = 0.5        # lowest points this far above the candidate floor: the shrub stands on something


def shrub_body_fill(points_rel: np.ndarray, outline: Polygon, height: float, raised_min_m: float = 0.5) -> float:
    """How well a shrub body is backed by its points: (share of the outline's 0.5 m cells with points) x (share of
    the 0.25 m layers between ``raised_min_m`` and ``height`` with points).  ``points_rel``: x, y, height above terrain."""
    from shapely import contains_xy

    if outline.is_empty or not len(points_rel) or height <= raised_min_m:
        return 0.0
    x0, y0, x1, y1 = outline.bounds
    gx, gy = np.meshgrid(np.arange(x0 + 0.25, x1, 0.5), np.arange(y0 + 0.25, y1, 0.5))
    inside = contains_xy(outline, gx.ravel(), gy.ravel())
    cells = max(int(inside.sum()), 1)
    occupied = {(int(a), int(b)) for a, b in np.floor((points_rel[:, :2] - (x0, y0)) / 0.5)}
    plan = min(1.0, len(occupied) / cells)
    layers = np.arange(raised_min_m, height, 0.25)
    filled = len(np.unique(np.floor((points_rel[:, 2] - raised_min_m) / 0.25))) if len(layers) else 0
    return float(plan * min(1.0, filled / max(len(layers), 1)))


def shrubs_beside_trees(shrubs: list[ShrubInstance], trees: list[TreeInstance], dtm_sampler: DtmSampler) -> list[ShrubInstance]:
    """A shrub standing at least ``SHRUB_UNDER_CROWN_SHARE`` under the crown disc of
    a tree and reaching within ``SHRUB_CROWN_GAP_M`` of its crown base is the lower part of that crown (hanging
    branches), not a separate body: it is rejected (with the reason).  Understorey shrubs well below a crown stay."""
    from shapely.geometry import Point

    crowns = []
    for tree in trees:
        if tree.status != "ok" or not tree.crown_diameter_m:
            continue
        ox, oy = tree.crown_offset_xy or (0.0, 0.0)
        disc = Point(tree.trunk_xy[0] + ox, tree.trunk_xy[1] + oy).buffer(float(tree.crown_diameter_m) / 2.0)
        crowns.append((tree, disc))
    for shrub in shrubs:
        if shrub.status != "ok" or shrub.outline.is_empty or not shrub.height_m:
            continue
        centre = shrub.outline.representative_point()
        ground = float(np.asarray(_sample(dtm_sampler, np.array([[centre.x, centre.y]])), dtype=float)[0])
        top = ground + float(shrub.height_m)
        for tree, disc in crowns:
            share = float(shrub.outline.intersection(disc).area / max(shrub.outline.area, 1e-9))
            base = tree.crown_base_z if tree.crown_base_z is not None else tree.base_z
            if share >= SHRUB_UNDER_CROWN_SHARE and np.isfinite(top) and top >= float(base) - SHRUB_CROWN_GAP_M:
                shrub.status, shrub.reason = "rejected", (f"under the crown of tree {tree.tree_id} ({share:.0%}) up to its crown base: "
                                                          "part of the tree, no separate body")
                break
    return shrubs


def crown_detail_mesh(points: np.ndarray, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-shape surface (V, F) of crown points for glTF; vertices are input points, no smoothing.

    ``alpha`` is the maximum tetrahedron circumradius in metres; default is
    four times the median nearest-neighbour spacing.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    empty = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    if len(pts) < 4:
        return empty
    if alpha is None:
        spacing = cKDTree(pts).query(pts, k=2)[0][:, 1]
        alpha = 4.0 * float(np.median(spacing))
    try:
        tets = Delaunay(pts).simplices
    except Exception:  # degenerate (coplanar) input
        logger.warning("crown_detail_mesh: Delaunay failed")
        return empty
    p0, p1, p2, p3 = (pts[tets[:, i]] for i in range(4))
    a, b, c = p1 - p0, p2 - p0, p3 - p0
    vol6 = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    num = (
        (a ** 2).sum(1)[:, None] * np.cross(b, c)
        + (b ** 2).sum(1)[:, None] * np.cross(c, a)
        + (c ** 2).sum(1)[:, None] * np.cross(a, b)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.linalg.norm(num, axis=1) / (2.0 * vol6)
    kept = tets[np.isfinite(radius) & (radius <= alpha) & (vol6 > 1e-12)]
    if len(kept) == 0:
        return empty
    faces: dict[tuple[int, int, int], list] = {}
    for tet in kept:
        for opp in range(4):
            tri = [int(tet[j]) for j in range(4) if j != opp]
            key = tuple(sorted(tri))
            faces.setdefault(key, []).append((tri, int(tet[opp])))
    out = []
    for entries in faces.values():
        if len(entries) != 1:
            continue
        tri, opp = entries[0]
        normal = np.cross(pts[tri[1]] - pts[tri[0]], pts[tri[2]] - pts[tri[0]])
        if np.dot(normal, pts[opp] - pts[tri[0]]) > 0:
            tri = [tri[0], tri[2], tri[1]]
        out.append(tri)
    if not out:
        return empty
    f = np.asarray(out, dtype=np.int64)
    used, inverse = np.unique(f.ravel(), return_inverse=True)
    return pts[used], inverse.reshape(f.shape).astype(np.int64)


def vegetation_qa(trees: list[TreeInstance], shrubs: list[ShrubInstance]) -> list[QAEntry]:
    """QA entries for every rejected tree or shrub."""
    entries: list[QAEntry] = []
    for t in trees:
        if t.status == "rejected":
            entries.append(QAEntry("tree", str(t.tree_id), t.reason,
                                   {"height_m": t.height_m, "points": t.evidence.points}))
    for s in shrubs:
        if s.status == "rejected":
            entries.append(QAEntry("shrub", str(s.shrub_id), s.reason,
                                   {"height_m": s.height_m, "area_m2": float(s.outline.area),
                                    "points": s.evidence.points}))
    return entries
