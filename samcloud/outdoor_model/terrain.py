# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Terrain builder: labelled TIN -> ``TerrainElement`` (without pavement) + DXF TIN, contours, spot heights.

The terrain element is the labelled TIN *without* road / sidewalk / path triangles. Lawn triangles stay in
the element mesh (the DXF TIN is complete) but their indices are listed in ``evidence["lawn_triangle_indices"]``:
the IFC export moves them to the lawn surface elements. Because pavement and terrain come from one TIN they
share the boundary vertices, so there is no gap and no overlap.

DXF: the full TIN as 3DFACE on S-TOPO-TIN (the writer freezes that layer), contours (SPLINE) on
S-TOPO-MAJR / S-TOPO-MINR restricted to the measured part of the DTM, height labels of the major contours on
S-TOPO-TEXT (``dxf.contour_label_spacing_m``). Spot heights (S-ELEV) are only written with ``dxf.spot_heights``.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import shapely
from scipy import ndimage

from samcloud.bim.core.model import TerrainElement, TerrainParams
from samcloud.bim.core.model.enums import ParamOrigin, Status
from samcloud.drone import contracts as c

LOGGER = logging.getLogger(__name__)

PAVEMENT_LABELS = ("road", "sidewalk", "path")
LAWN_TRIANGLE_KEY = "lawn_triangle_indices"
TIN_LAYER = "S-TOPO-TIN"
MAJOR_LAYER = "S-TOPO-MAJR"
MINOR_LAYER = "S-TOPO-MINR"
LABEL_LAYER = "S-TOPO-TEXT"
SPOT_LAYER = "S-ELEV"
MEASURED = 1  # validity code of measured DTM cells
# 1 % above the QA limits (rule 10): a sliver right at the limit fell below it after the IFC coordinate rounding
MIN_TRIANGLE_AREA_M2 = 1.01e-6
MIN_TRIANGLE_ANGLE_DEG = 1.01
AUTO_NOISE_MAX_M = 0.05
AUTO_SLOPE_MAX = 0.10


# ---------------------------------------------------------------------------------- TIN helpers


def triangle_quality(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3D area (m2) and minimum angle (deg) per triangle."""
    a, b, cc = vertices[triangles[:, 0]], vertices[triangles[:, 1]], vertices[triangles[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, cc - a), axis=1)
    la, lb, lc = np.linalg.norm(b - cc, axis=1), np.linalg.norm(a - cc, axis=1), np.linalg.norm(a - b, axis=1)
    angles = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for opp, s1, s2 in ((la, lb, lc), (lb, la, lc), (lc, la, lb)):
            angles.append(np.degrees(np.arccos(np.clip((s1**2 + s2**2 - opp**2) / (2 * s1 * s2), -1.0, 1.0))))
    return area, np.nan_to_num(np.min(np.stack(angles), axis=0), nan=0.0)


def _orient_ccw(vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, cc = (vertices[tris[:, i], :2] for i in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])
    out = tris.copy()
    out[area2 < 0] = tris[area2 < 0][:, [0, 2, 1]]
    return out


class TinSampler:
    """Linear height interpolation on a triangle mesh (NaN outside)."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int64)
        self._tree = shapely.STRtree(shapely.polygons(self.vertices[self.triangles][:, :, :2])) if len(self.triangles) else None

    def sample(self, xy: np.ndarray) -> np.ndarray:
        """Heights at ``xy`` (N,2); NaN where no triangle covers the point."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        z = np.full(len(xy), np.nan)
        if self._tree is None or len(xy) == 0:
            return z
        pidx, tidx = self._tree.query(shapely.points(xy), predicate="intersects")
        _, first = np.unique(pidx, return_index=True)
        pidx, tidx = pidx[first], tidx[first]
        tri = self.vertices[self.triangles[tidx]]
        p = xy[pidx]
        v0, v1, v2 = tri[:, 0, :2], tri[:, 1, :2], tri[:, 2, :2]
        den = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
        ok = np.abs(den) > 1e-18
        w0 = np.where(ok, ((v1[:, 1] - v2[:, 1]) * (p[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (p[:, 1] - v2[:, 1])) / np.where(ok, den, 1), 0)
        w1 = np.where(ok, ((v2[:, 1] - v0[:, 1]) * (p[:, 0] - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (p[:, 1] - v2[:, 1])) / np.where(ok, den, 1), 0)
        w2 = 1.0 - w0 - w1
        zz = w0 * tri[:, 0, 2] + w1 * tri[:, 1, 2] + w2 * tri[:, 2, 2]
        z[pidx[ok]] = zz[ok]
        return z


# ---------------------------------------------------------------------------------- contour interval


def choose_minor_interval(
    dtm: np.ndarray, validity: np.ndarray, resolution: float, *, config: dict | None = None
) -> tuple[float, dict]:
    """Minor contour interval from ``dxf.contour_minor_m`` (number, or ``"auto"``).

    ``auto``: 0.2 m if the DTM noise (RMS of the residual to a 1 m box-smoothed DTM on measured
    cells, validity == 1, evaluated where the 1 m window is completely measured) is < 0.05 m and the
    median slope is < 10 %, else 0.5 m. Returns ``(interval, info)``; ``info`` reports noise, slope
    and the reason so the choice can be logged and written to the element evidence. Deterministic.
    """
    cfg = config if config is not None else c.load_drone_config()
    setting = cfg.get("dxf", {}).get("contour_minor_m", "auto")
    if not (isinstance(setting, str) and setting.lower() == "auto"):
        value = float(setting)
        return value, {"mode": "configured", "minor_interval_m": value, "reason": "dxf.contour_minor_m is a fixed value"}
    res = float(resolution)
    z = np.where(np.asarray(validity) == MEASURED, np.asarray(dtm, dtype=np.float64), np.nan)
    valid = np.isfinite(z)
    info: dict = {"mode": "auto", "measured_cells": int(valid.sum())}
    if valid.sum() < 9:
        info.update(minor_interval_m=0.5, noise_rms_m=None, median_slope=None, reason="too few measured DTM cells")
        return 0.5, info
    size = max(3, int(round(1.0 / res)))
    w = valid.astype(np.float64)
    num = ndimage.uniform_filter(np.nan_to_num(z), size=size, mode="constant")
    den = ndimage.uniform_filter(w, size=size, mode="constant")
    smooth = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    full = valid & (den > 1.0 - 1e-9)
    use = full if full.sum() >= 9 else valid
    noise = float(np.sqrt(np.mean((z[use] - smooth[use]) ** 2)))
    gy, gx = np.gradient(smooth, res)
    slope = np.hypot(gx, gy)
    finite = np.isfinite(slope) & valid
    median_slope = float(np.median(slope[finite])) if finite.any() else None
    if median_slope is not None and noise < AUTO_NOISE_MAX_M and median_slope < AUTO_SLOPE_MAX:
        interval, reason = 0.2, f"noise {noise:.3f} m < {AUTO_NOISE_MAX_M} m and median slope {median_slope * 100:.1f} % < {AUTO_SLOPE_MAX * 100:.0f} %"
    else:
        slope_txt = "unknown" if median_slope is None else f"{median_slope * 100:.1f} %"
        interval, reason = 0.5, f"noise {noise:.3f} m or median slope {slope_txt} above the 0.2 m limits"
    info.update(minor_interval_m=interval, noise_rms_m=round(noise, 5),
                median_slope=None if median_slope is None else round(median_slope, 5), reason=reason)
    LOGGER.info("contour minor interval %.1f m (%s)", interval, reason)
    return interval, info


# ---------------------------------------------------------------------------------- builder


WALL_SETTLE_DEFAULTS = {"band_m": 0.5, "inner_m": 0.0, "spike_m": 0.3, "radius_m": 2.5, "min_ring": 3, "inside": False, "inside_k": 12,
                        "inside_max_m": 15.0}


def settle_tin_at_walls(tin, footprints: Sequence, settings: dict | None = None):
    """:func:`settle_wall_band` on the final TIN around the building footprints, before the buildings take their
    wall bottoms from it (walls, terrain and markings follow the settled ground; nothing opens under a wall).
    Returns ``(tin, report)``; the TIN is changed in place only when vertices were lowered."""
    # source footprints may lie up to ~0.5 m off the final walls; under the building every TIN vertex is judged against
    # the ground around it (it is never visible, but the wall bottoms and the terrain edge at the wall interpolate it)
    cfg = {"inner_m": 0.5, "inside": True, **(settings or {})}
    vertices = np.asarray(tin.vertices, dtype=np.float64)
    new, report = settle_wall_band(vertices, np.asarray(tin.triangles), np.asarray(tin.labels), footprints, keep_xy=_pavement_xy(tin), settings=cfg)
    if report["lowered"]:
        tin.vertices = new
    return tin, report


def _pavement_xy(tin) -> set[tuple[int, int]]:
    """mm-rounded plan positions of every vertex of a pavement or step triangle of the TIN (shared with pavement / steps)."""
    labels = np.asarray(getattr(tin, "labels", ()))
    triangles = np.asarray(getattr(tin, "triangles", ()), dtype=np.int64).reshape(-1, 3)
    if not len(labels) or not len(triangles):
        return set()
    codes = [c.TIN_LABELS[name] for name in (*PAVEMENT_LABELS, "step") if name in c.TIN_LABELS]
    used = np.unique(triangles[np.isin(labels, codes)])
    xy = np.rint(np.asarray(tin.vertices, dtype=float)[used, :2] * 1000.0).astype(np.int64)
    return {(int(a), int(b)) for a, b in xy}


def settle_wall_band(vertices: np.ndarray, triangles: np.ndarray, labels: np.ndarray, footprints: Sequence, *,
                     keep_xy: set | None = None, settings: dict | None = None) -> tuple[np.ndarray, dict]:
    """Terrain vertices in the ``band_m`` strip outside the wall footprints that stand more than ``spike_m``
    above even the 90th percentile of the ground ``band_m`` .. ``radius_m`` away (within ``radius_m``, at least
    ``min_ring`` vertices) are lowered to the median of that ground.  A raised strip narrower than the band is no terrain
    (wall foot, plinth or green-roof edge cells in the DTM); a real terrace / slope reaches into the ring and is kept.
    Vertices shared with pavement or step triangles (``keep_xy``, mm plan positions) and step triangles stay."""
    import shapely
    from scipy.spatial import cKDTree
    from shapely.ops import unary_union

    cfg = {**WALL_SETTLE_DEFAULTS, **{k: v for k, v in (settings or {}).items() if k in WALL_SETTLE_DEFAULTS}}
    v = np.array(vertices, dtype=np.float64, copy=True)
    report = {"lowered": 0, "max_drop_m": 0.0}
    polygons = [p for p in footprints if p is not None and not p.is_empty]
    if not polygons or len(v) == 0:
        return v, report
    union = unary_union(polygons)
    band_m, radius, inner = float(cfg["band_m"]), float(cfg["radius_m"]), float(cfg["inner_m"])
    core = union.buffer(-inner, join_style=2) if inner > 0 else union
    band = union.buffer(band_m, join_style=2).difference(core)
    ring = union.buffer(band_m + radius, join_style=2).difference(union.buffer(band_m, join_style=2))
    in_band = np.flatnonzero(shapely.contains_xy(band, v[:, 0], v[:, 1]) | shapely.intersects_xy(core.boundary, v[:, 0], v[:, 1]))
    in_ring = np.flatnonzero(shapely.contains_xy(ring, v[:, 0], v[:, 1]))
    if not len(in_band) or len(in_ring) < int(cfg["min_ring"]):
        return v, report
    step_code = c.TIN_LABELS.get("step")
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    fixed = set(np.unique(tri[np.asarray(labels) == step_code]).tolist()) if step_code is not None and len(tri) else set()
    keep_xy = keep_xy or set()
    tree = cKDTree(v[in_ring, :2])
    ground = v[in_ring, 2].copy()
    drops = []
    for index, neighbours in zip(in_band, tree.query_ball_point(v[in_band, :2], radius)):
        if len(neighbours) < int(cfg["min_ring"]) or int(index) in fixed:
            continue
        if (int(round(v[index, 0] * 1000.0)), int(round(v[index, 1] * 1000.0))) in keep_xy:
            continue
        heights = ground[neighbours]
        if v[index, 2] - float(np.percentile(heights, 90)) > float(cfg["spike_m"]):
            target = float(np.median(heights))
            drops.append(v[index, 2] - target)
            v[index, 2] = target
    if bool(cfg["inside"]):  # vertices under the building: the k nearest ground vertices of the ring (any distance up to inside_max_m)
        under = np.setdiff1d(np.flatnonzero(shapely.contains_xy(core, v[:, 0], v[:, 1])), in_band)
        if len(under):
            k = min(int(cfg["inside_k"]), len(in_ring))
            distance, nearest = tree.query(v[under, :2], k=k)
            distance, nearest = np.atleast_2d(distance), np.atleast_2d(nearest)
            for row, index in enumerate(under):
                if int(index) in fixed or (int(round(v[index, 0] * 1000.0)), int(round(v[index, 1] * 1000.0))) in keep_xy:
                    continue
                chosen = nearest[row][distance[row] <= float(cfg["inside_max_m"])]
                if len(chosen) < int(cfg["min_ring"]):
                    continue
                heights = ground[chosen]
                if v[index, 2] - float(np.percentile(heights, 90)) > float(cfg["spike_m"]):
                    target = float(np.median(heights))
                    drops.append(v[index, 2] - target)
                    v[index, 2] = target
    if drops:
        report = {"lowered": len(drops), "max_drop_m": round(float(max(drops)), 3), "median_drop_m": round(float(np.median(drops)), 3)}
    return v, report


def build_terrain_elements(
    tin: c.LabeledTin,
    *,
    dtm: np.ndarray | None = None,
    validity: np.ndarray | None = None,
    resolution: float | None = None,
    config: dict | None = None,
    footprints: Sequence = (),
    site_walls: Sequence = (),
    measured_ground: np.ndarray | None = None,
    bounds: Sequence[float] | None = None,
) -> tuple[list[TerrainElement], list[c.QAEntry]]:
    """``TerrainElement`` from the TIN without road/sidewalk/path triangles (lawn stays).

    Degenerate triangles (area < 1e-6 m2 or minimum angle < 1 deg, the limits of qa_cad rule 10) are
    dropped and reported as ``QAEntry``; more than 5 % dropped sets the status to WARNING. When a
    DTM raster (north-up, ``validity`` 1 = measured) is given the contour interval choice is stored
    in the element evidence (``contour_minor_m``, ``dtm_noise_rms_m``, ``dtm_median_slope``).
    ``site_walls`` (``SiteWallElement``): the terrain is cut away under their footprints too and meets each wall
    at its foot on the low side and at the ground level on the high side (:func:`settle_terrain_at_site_walls`);
    vertices in the ``True`` cells of ``measured_ground`` (raster like ``dtm``, extent ``bounds``: dense measured ground,
    e.g. restored terraces) are not lowered there, and vertices on measured DTM cells not raised, by more than a few cm.
    """
    cfg = config if config is not None else c.load_drone_config()
    qa: list[c.QAEntry] = []
    terrain = tin.without(*PAVEMENT_LABELS)
    cut_report = wall_report = None
    from samcloud.bim.core.model import SiteWallElement

    walls = [w for w in site_walls if isinstance(w, SiteWallElement) and w.params.footprint]  # curbs etc. are not walls
    wall_polygons = site_wall_footprints(walls)
    if len(footprints) or wall_polygons:  # No terrain inside the buildings / site walls; it ends exactly at the wall foot
        from samcloud.terrain.footprints import cut_footprints

        cut_v, cut_t, cut_l, cut_report = cut_footprints(terrain.vertices, terrain.triangles, [*footprints, *wall_polygons],
                                                         labels=np.asarray(terrain.labels))
        if walls:
            protect = ground = None
            if bounds is not None and resolution is not None and (measured_ground is not None or validity is not None):
                from samcloud.terrain.clean import _cell_flat, points_in_mask

                mask = None
                if validity is not None:  # the DTM holds where it was measured (+ 0.25 m gaps between measured cells)
                    mask = ndimage.binary_dilation(np.asarray(validity) == MEASURED,
                                                   iterations=max(1, round(0.25 / float(resolution))))
                if measured_ground is not None:  # dense measured ground is measured too
                    mask = np.asarray(measured_ground, dtype=bool) if mask is None else mask | np.asarray(measured_ground, dtype=bool)
                if dtm is not None:
                    level = np.where(mask, np.asarray(dtm, dtype=float), np.nan).ravel()

                    def ground(xy, _level=level, _shape=mask.shape):
                        flat, inside = _cell_flat(xy, bounds, float(resolution), _shape)
                        z = np.full(len(xy), np.nan)
                        z[inside] = _level[flat[inside]]
                        return z
                if measured_ground is not None:
                    protect = points_in_mask(cut_v, np.asarray(measured_ground, dtype=bool), bounds, float(resolution))
            cut_v, wall_report = settle_terrain_at_site_walls(cut_v, cut_t, walls, band_m=float(
                ((cfg.get("terrain") or {}).get("ground_under_objects") or {}).get("site_wall_band_m", SITE_WALL_BAND_M)), protect=protect, ground=ground)
        terrain = c.LabeledTin(vertices=cut_v, triangles=cut_t, labels=cut_l)
    vertices = np.asarray(terrain.vertices, dtype=np.float64)
    triangles = np.asarray(terrain.triangles, dtype=np.int64)
    if len(triangles) == 0:
        qa.append(c.QAEntry("terrain", "terrain", "TIN has no non-pavement triangles"))
        return [], qa
    area, min_angle = triangle_quality(vertices, triangles)
    bad = (area < MIN_TRIANGLE_AREA_M2) | (min_angle < MIN_TRIANGLE_ANGLE_DEG)
    if bad.any():
        qa.append(c.QAEntry("terrain", "terrain", f"{int(bad.sum())} degenerate terrain triangle(s) dropped",
                            {"dropped": int(bad.sum()), "total": int(len(triangles))}))
    tris = _orient_ccw(vertices, triangles[~bad])
    if len(tris) == 0:
        qa.append(c.QAEntry("terrain", "terrain", "all terrain triangles degenerate"))
        return [], qa
    used, inverse = np.unique(tris.ravel(), return_inverse=True)
    verts = vertices[used]
    tri_idx = inverse.reshape(tris.shape)
    evidence: dict = {
        "triangle_count": int(len(tri_idx)), "dropped_degenerate": int(bad.sum()),
        "lawn_triangles": int((np.asarray(terrain.labels)[~bad] == c.TIN_LABELS["lawn"]).sum()),
        # Indices (into this element's triangles) of the lawn-labelled triangles: the IFC writer hands
        # exactly these over to the lawn surface elements (samcloud/bim/core/ifc/outdoor.py).
        LAWN_TRIANGLE_KEY: [int(i) for i in np.flatnonzero(np.asarray(terrain.labels)[~bad] == c.TIN_LABELS["lawn"])],
        "step_triangles": int((np.asarray(terrain.labels)[~bad] == c.TIN_LABELS["step"]).sum()),
        "pavement_triangles_removed": int(len(tin.triangles) - len(terrain.triangles)),
        "area_m2": round(float(_xy_area(verts, tri_idx)), 3),
        "z_range_m": round(float(verts[:, 2].max() - verts[:, 2].min()), 3),
    }
    if cut_report is not None:
        evidence["building_cut"] = cut_report
    if wall_report is not None:
        evidence["site_wall_settle"] = wall_report
    if dtm is not None and validity is not None and resolution is not None:
        interval, info = choose_minor_interval(dtm, validity, resolution, config=cfg)
        evidence["contour_minor_m"] = interval
        evidence["contour_choice"] = info.get("reason", "")
        if info.get("noise_rms_m") is not None:
            evidence["dtm_noise_rms_m"] = info["noise_rms_m"]
        if info.get("median_slope") is not None:
            evidence["dtm_median_slope"] = info["median_slope"]
    status = Status.WARNING if bad.sum() > 0.05 * len(triangles) else Status.OK
    element = TerrainElement(
        id="terrain-0", tag="terrain",
        params=TerrainParams(vertices=[tuple(map(float, v)) for v in verts],
                             triangles=[tuple(int(i) for i in t) for t in tri_idx]),
        param_origin={"vertices": ParamOrigin.FITTED, "triangles": ParamOrigin.FITTED},
        evidence=evidence, status=status,
    )
    element.metrics.point_count = int(len(verts))
    candidates = list(getattr(tin, "structure_candidates", None) or [])
    if candidates:  # large surface holes over tall unclassified objects (samcloud/terrain/holes.py): marked, not filled
        element.params.structure_candidates = candidates
        element.evidence["structure_candidates"] = len(candidates)
        element.notes.append(f"{len(candidates)} possible structure(s) without a model: the ground surface stays open there "
                             "(see params.structure_candidates)")
        qa.append(c.QAEntry("terrain", "terrain", "possible unmodelled structure(s) in the ground surface",
                            {"candidates": [{k: item.get(k) for k in ("id", "area_m2", "height_m", "centre")} for item in candidates]}))
    return [element], qa


STRUCTURE_LAYER = "S-ANNO-PRUEFEN"


def structure_candidate_entities(elements: Iterable, frame: c.LocalFrame, language: str | None = None) -> list[dict]:
    """Closed outline + text per structure candidate of the terrain elements (LV95), for the DXF check layer."""
    if language is None:
        try:
            from samcloud.dxf.text_language import current_dxf_language

            language = current_dxf_language()
        except Exception:  # noqa: BLE001
            language = None
    title = "Possible structure (check)" if language == "en" else "Mögliches Bauwerk (prüfen)"
    out: list[dict] = []
    for element in elements:
        if not isinstance(element, TerrainElement):
            continue
        for item in getattr(element.params, "structure_candidates", None) or []:
            ring = np.asarray(item.get("outline") or [], dtype=float).reshape(-1, 2)
            if len(ring) < 3:
                continue
            z = float(item.get("rim_z") or 0.0)
            out.append({"type": "lwpolyline", "closed": True, "elevation": float(frame.origin_lv95[2] + z),
                        "points": frame.to_lv95(np.column_stack([ring, np.full(len(ring), z)])).tolist()})
            centre = np.asarray(item.get("centre") or ring.mean(axis=0), dtype=float)
            height = item.get("height_m")
            text = title + (f" h={float(height):.1f} m" if height else "")
            out.append({"type": "text", "text": text, "height": 0.5,
                        "point": frame.to_lv95(np.array([centre[0], centre[1], z])).tolist()})
    return out


def _xy_area(vertices: np.ndarray, tris: np.ndarray) -> float:
    a, b, cc = (vertices[tris[:, i], :2] for i in range(3))
    return float(0.5 * np.abs((b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])).sum())


def category_counts(elements: Iterable) -> dict[str, int]:
    """``{"terrain": n}`` for ``qa_cad.count_consistency``."""
    return {"terrain": sum(1 for e in elements if isinstance(e, TerrainElement))}


# ---------------------------------------------------------------------------------- DXF


def _tin_faces(vertices: np.ndarray, triangles: np.ndarray, frame: c.LocalFrame) -> list[dict]:
    pts = frame.to_lv95(vertices[triangles])
    return [{"type": "3dface", "points": tri.tolist()} for tri in pts]


def _contours(
    dtm: np.ndarray, validity: np.ndarray, bounds: tuple[float, float, float, float], resolution: float,
    frame: c.LocalFrame, cfg: dict, footprints: Sequence = (),
) -> tuple[dict[str, list[dict]], dict]:
    from samcloud.dxf.writer import contours_as_splines
    from samcloud.ortho.vector.contours import ContourSettings, contour_entities
    from samcloud.ortho.vector.raster_grid import RasterGrid

    dcfg = cfg.get("dxf", {})
    minor, info = choose_minor_interval(dtm, validity, resolution, config=cfg)
    major = float(dcfg.get("contour_major_m", 1.0))
    z = np.where(np.asarray(validity) == MEASURED, np.asarray(dtm, dtype=np.float64), np.nan)
    xmin, _ymin, _xmax, ymax = bounds
    grid = RasterGrid(min_x=float(xmin), max_y=float(ymax), pixel_size=float(resolution), width=z.shape[1], height=z.shape[0])
    settings = ContourSettings(resolution=float(resolution), major_interval=major, minor_interval=float(minor),
                               smoothing_sigma_m=0.0)
    raw = contour_entities(z, grid, settings, z_offset=float(frame.origin_lv95[2]))
    out: dict[str, list[dict]] = {}
    for ent in raw:
        pts = frame.to_lv95(np.asarray(ent["points"], dtype=np.float64))
        ent = {**ent, "points": pts.tolist()}
        layer = MAJOR_LAYER if ent.get("layer_role") == "major" else MINOR_LAYER
        out.setdefault(layer, []).append(ent)
    clipped = {"before": int(sum(len(v) for v in out.values())), "after": None}
    if len(footprints):
        from shapely import affinity
        from shapely.ops import unary_union

        gap = float(dcfg.get("contour_building_gap_m", 0.10))
        forbidden = affinity.translate(unary_union(list(footprints)).buffer(gap), float(frame.origin_lv95[0]), float(frame.origin_lv95[1]))
        out = {layer: clip_contours(ents, forbidden) for layer, ents in out.items()}
        clipped["after"] = int(sum(len(v) for v in out.values()))
    labels = contour_labels(out.get(MAJOR_LAYER, []), spacing_m=float(dcfg.get("contour_label_spacing_m", 10.0)),
                            text_height_m=float(dcfg.get("contour_label_height_m", 0.25)))
    if labels:
        out[LABEL_LAYER] = labels
    if bool(dcfg.get("spline_contours", True)):
        out = {layer: contours_as_splines(ents) for layer, ents in out.items()}
    info = {**info, "major_interval_m": major, "contour_count": int(len(raw)), "contour_labels": int(len(labels)), "contour_pieces": clipped}
    return out, info


def building_footprints(elements: Iterable) -> list:
    """Plan footprint (shapely geometry, local frame) of every ``BuildingElement``: the union of its projected triangles
    (walls and roof, so eaves count)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.bim.core.model import BuildingElement

    out = []
    for element in elements:
        if not isinstance(element, BuildingElement) or not element.params.triangles:
            continue
        vertices = np.asarray(element.params.vertices, dtype=float)
        triangles = np.asarray(element.params.triangles, dtype=np.int64)
        polygons = [Polygon(tri) for tri in vertices[triangles][:, :, :2] if abs(np.cross(tri[1] - tri[0], tri[2] - tri[0])) > 1e-9]
        if polygons:
            out.append(unary_union(polygons))
    return out


SITE_WALL_BAND_M = 1.5  # terrain within this of a site wall is re-levelled to the wall foot / the ground behind the wall
SITE_WALL_PROTECT_DROP_M = 0.05  # the settling lowers ``protect`` ground and raises the terrain at a wall edge at most this much above the measured ground
SITE_WALL_GROUND_PROBE_M = 0.4  # the measured level beside a wall is read this far out, clear of the blended raster cells at its edge
SITE_WALL_HOLD_RAISE_M = 0.1  # measured ground that is no wall edge (slope, stair) is raised at most this much
SITE_WALL_SPIKE_M = 0.1  # a re-levelled vertex stands at most this far above / below all its neighbours
SITE_WALL_SPIKE_GROUP = 4  # so do groups of up to this many vertices ...
SITE_WALL_STEP_M = 0.3  # ... more than this above / below everything around them


def site_wall_footprints(elements: Iterable) -> list:
    """Footprint polygons (local frame) of every ``SiteWallElement`` with a footprint."""
    from shapely.geometry import Polygon

    from samcloud.bim.core.model import SiteWallElement

    out = []
    for element in elements:
        if isinstance(element, SiteWallElement) and element.params.footprint and len(element.params.footprint) >= 3:
            poly = Polygon(element.params.footprint)
            poly = poly if poly.is_valid else shapely.make_valid(poly).buffer(0)
            if not poly.is_empty and poly.area > 1e-6:
                out.append(poly)
    return out


def settle_terrain_at_site_walls(vertices: np.ndarray, triangles: np.ndarray, walls: Sequence, *, band_m: float = SITE_WALL_BAND_M,
                                 protect: np.ndarray | None = None, ground: Callable | None = None) -> tuple[np.ndarray, dict]:
    """Terrain vertices beside site walls (cut mesh: nothing under the walls) re-levelled: ``(vertices, report)``.

    A TIN built over the whole site runs as a ramp from the ground in front of a retaining wall up to the ground
    behind it. Per vertex within ``band_m`` of a wall footprint (beside the wall, not beyond its ends) the ground
    ``band_m`` away on the same side decides the side: below the middle of the wall it is the low side, the terrain
    there runs linearly from the wall foot (``base_z``) at the wall to that ground and is only lowered; otherwise the
    high side, the terrain keeps the level of that ground (at most the wall top) up to the wall and is only raised.
    Where the site step measured the ground beside the wall (``evidence["ground_left_z"]`` / ``["ground_right_z"]`` per
    axis vertex, from the ground points), the terrain meets the wall at that height (clipped to foot..top) instead.
    So the terrain ends at the wall foot, the wall rises, and the ground continues on top.
    ``protect`` (bool per vertex): measured, dense ground (a terrace the wall merely crosses) is lowered by at most
    ``SITE_WALL_PROTECT_DROP_M``; only unmeasured terrain follows the wall foot. ``ground``
    (``(N,2) xy -> z`` of the measured DTM, NaN = not measured): a measured vertex is raised at most
    ``SITE_WALL_HOLD_RAISE_M`` (an outside stair beside its flank wall stood up to 1 m high), except where the ground
    ``SITE_WALL_GROUND_PROBE_M`` further out is a step higher: the raster at the edge of a retaining wall blends both
    levels, there the ground behind the wall continues up to it. Measured and unmeasured vertices lie side by side, so the
    result is evened out over the mesh: none is left standing alone (:func:`_without_spikes`)."""
    from shapely.geometry import LineString, Polygon

    v = np.asarray(vertices, dtype=float).copy()
    report = {"walls": 0, "lowered": 0, "raised": 0, "max_change_m": 0.0}
    if not len(v) or not len(triangles) or band_m <= 0:
        return v, report
    sampler = TinSampler(np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int64))
    used = np.zeros(len(v), dtype=bool)
    used[np.unique(np.asarray(triangles, dtype=np.int64))] = True
    points = shapely.points(v[:, 0], v[:, 1])
    tree = shapely.STRtree(points)
    best = np.full(len(v), np.inf)
    target = np.full(len(v), np.nan)
    if ground is not None:
        own = ground(v[:, :2])
        level = np.fmax(v[:, 2], own)  # the TIN step line can lie below the raster
        behind = np.full(len(v), np.nan)  # ground behind a wall edge, the highest of all walls at the vertex
    for wall in walls:
        p = wall.params
        axis = np.asarray(p.axis or [], dtype=float)
        if len(axis) < 2 or not p.footprint:
            continue
        line = LineString(axis[:, :2])
        if line.length <= 1e-6:
            continue
        footprint = Polygon(p.footprint)
        footprint = footprint if footprint.is_valid else shapely.make_valid(footprint).buffer(0)
        idx = tree.query(footprint, predicate="dwithin", distance=band_m)
        idx = idx[used[idx]]
        if not len(idx):
            continue
        report["walls"] += 1
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(axis[:, :2], axis=0).T))]
        base_axis = np.asarray(p.base_z_axis if p.base_z_axis is not None else np.full(len(axis), p.base_z), dtype=float)
        top_axis = np.asarray(p.top_z_axis if p.top_z_axis is not None else np.full(len(axis), p.top_z), dtype=float)
        s = shapely.line_locate_point(line, points[idx])
        inside = (s > 0.05) & (s < line.length - 0.05)  # beside the wall, not around its ends
        idx, s = idx[inside], s[inside]
        if not len(idx):
            continue
        on = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        rel = v[idx, :2] - on
        across = np.hypot(rel[:, 0], rel[:, 1])
        out = rel / np.maximum(across, 1e-9)[:, None]
        dist = shapely.distance(points[idx], footprint)
        if ground is not None:
            far = ground(v[idx, :2] + out * SITE_WALL_GROUND_PROBE_M)
            far[~(far - level[idx] > SITE_WALL_GROUND_PROBE_M)] = np.nan  # up to 45 degrees: a slope or a stair, no wall edge
            behind[idx] = np.fmax(behind[idx], far)
        probe = v[idx, :2] + out * np.maximum(band_m - dist, 0.0)[:, None]
        z_far = sampler.sample(probe)
        base, top = np.interp(s, cum, base_axis), np.interp(s, cum, top_axis)
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(s + 0.05, line.length)))
        back = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(s - 0.05, 0.0)))
        tangent = ahead - back
        left = tangent[:, 0] * rel[:, 1] - tangent[:, 1] * rel[:, 0] > 0.0
        side = np.where(left, _axis_values(wall.evidence, "ground_left_z", s, cum), _axis_values(wall.evidence, "ground_right_z", s, cum))
        z_side = np.where(np.isfinite(side), side, z_far)  # the ground measured beside the wall (site step) decides the side
        ok = np.isfinite(z_far) & np.isfinite(z_side) & (across > 1e-6) & (dist < best[idx])
        frac = np.clip(dist / band_m, 0.0, 1.0)
        high = z_side >= 0.5 * (base + top)
        low_z = base + (z_far - base) * frac
        edge = np.minimum(z_side, top)
        high_z = edge + (z_far - edge) * frac
        new = np.where(high, np.maximum(v[idx, 2], high_z), np.minimum(v[idx, 2], low_z))
        anchored = np.clip(side, base, top)  # ground measured beside the wall: the terrain meets the wall at that height
        measured_z = anchored + (z_far - anchored) * frac
        new = np.where(np.isfinite(side), measured_z, new)
        if protect is not None:
            z, d = v[idx, 2], SITE_WALL_PROTECT_DROP_M
            new = np.where(np.asarray(protect, dtype=bool)[idx], np.maximum(new, z - d), new)
        best[idx[ok]] = dist[ok]
        target[idx[ok]] = new[ok]
    if ground is not None:
        cap = np.where(np.isfinite(behind), behind + SITE_WALL_PROTECT_DROP_M, level + SITE_WALL_HOLD_RAISE_M)
        capped = np.where(np.isfinite(own), np.minimum(target, cap), target)
        target = _without_spikes(v[:, 2], target, capped, triangles)
    change = np.isfinite(target) & (np.abs(target - v[:, 2]) > 1e-6)
    if change.any():
        delta = target[change] - v[change, 2]
        report.update(lowered=int((delta < 0).sum()), raised=int((delta > 0).sum()), max_change_m=round(float(np.abs(delta).max()), 3))
        v[change, 2] = target[change]
    return v, report


def _without_spikes(before: np.ndarray, free: np.ndarray, target: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """``target`` (NaN = vertex not re-levelled) without lone peaks and pits: a vertex, or a connected group of up to
    ``SITE_WALL_SPIKE_GROUP`` vertices a step apart from everything around it, further than ``SITE_WALL_SPIKE_M`` above
    (below) all its mesh neighbours follows the highest (lowest) of them. Only re-levelled vertices move, and only between
    their height ``before`` and the level ``free`` the wall alone would give them. A real step has neighbours on both
    levels and stays."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(target)
    moved = np.isfinite(target)
    z = np.where(moved, target, before)
    low, high = np.fmin(before, free), np.fmax(before, free)
    t = np.asarray(triangles, dtype=np.int64)
    a, b = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]], t[:, [1, 0]], t[:, [2, 1]], t[:, [0, 2]]]).T
    near = np.zeros(n, dtype=bool)  # the re-levelled vertices and what a small group with one of them can reach
    near[moved] = True
    for _ in range(SITE_WALL_SPIKE_GROUP):
        near[a[near[b]]] = True
    a, b = a[near[a]], b[near[a]]
    for step in range(60):  # neighbouring spikes settle one after the other; first single vertices, then groups
        if step % 2:
            link = np.abs(z[a] - z[b]) <= SITE_WALL_STEP_M
            _count, group = connected_components(coo_matrix((np.ones(int(link.sum())), (a[link], b[link])), shape=(n, n)), directed=False)
            small = np.bincount(group)[group] <= SITE_WALL_SPIKE_GROUP
        else:
            group, small = np.arange(n), np.ones(n, dtype=bool)
        outer = group[a] != group[b]
        top, bottom = np.full(n, -np.inf), np.full(n, np.inf)
        np.maximum.at(top, group[a[outer]], z[b[outer]])
        np.minimum.at(bottom, group[a[outer]], z[b[outer]])
        lowest, highest = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(lowest, group, z)
        np.maximum.at(highest, group, z)
        peak, pit = (lowest > top)[group], (highest < bottom)[group]
        top, bottom = top[group] + SITE_WALL_SPIKE_M, bottom[group] - SITE_WALL_SPIKE_M
        new = np.where(peak & (z > top), np.maximum(top, np.minimum(low, z)),
                       np.where(pit & (z < bottom), np.minimum(bottom, np.maximum(high, z)), z))
        new = np.where(moved & small & np.isfinite(top), new, z)
        done = np.abs(new - z).max() < 1e-4
        z = new
        if done and step % 2:
            break
    return np.where(moved, z, np.nan)


def _axis_values(evidence: dict | None, key: str, s: np.ndarray, cum: np.ndarray) -> np.ndarray:
    """Per-axis-vertex values ``evidence[key]`` (None = not measured) interpolated at the axis positions ``s``."""
    values = (evidence or {}).get(key)
    if not values or len(values) != len(cum):
        return np.full(len(s), np.nan)
    v = np.asarray([np.nan if x is None else float(x) for x in values])
    ok = np.isfinite(v)
    return np.interp(s, cum[ok], v[ok]) if ok.sum() >= 1 else np.full(len(s), np.nan)


def wall_footprints(elements: Iterable) -> list:
    """Wall-foot footprint (shapely polygon, local frame) of every ``BuildingElement``: the union of its ground faces
    (face role 0; all projected triangles when a mesh has none).  The roof overhang does not count: the terrain runs
    under it up to the wall (:func:`build_terrain_elements` ``footprints``)."""
    import shapely

    from samcloud.bim.core.model import BuildingElement

    out = []
    for element in elements:
        if not isinstance(element, BuildingElement) or not element.params.triangles:
            continue
        vertices = np.asarray(element.params.vertices, dtype=float)
        triangles = np.asarray(element.params.triangles, dtype=np.int64)
        roles = np.asarray(element.params.face_roles or [1] * len(triangles))
        chosen = triangles[roles == 0] if np.any(roles == 0) else triangles
        corners = vertices[chosen][:, :, :2]
        area = 0.5 * np.abs((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                            - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
        corners = corners[area > 1e-9]
        if not len(corners):
            continue
        union = shapely.union_all(shapely.polygons(np.concatenate([corners, corners[:, :1]], axis=1)), grid_size=1e-6)
        if not union.is_empty:
            out.append(union)
    return out


def clip_contours(entities: Iterable[dict], forbidden, *, min_length_m: float = 0.5) -> list[dict]:
    """Cut contour polylines (``points`` (N,3)) at ``forbidden`` (shapely geometry, same frame): the parts inside are
    removed, parts shorter than ``min_length_m`` are dropped. The elevation of every piece stays that of the contour."""
    from shapely.geometry import LineString

    if forbidden is None or forbidden.is_empty:
        return list(entities)
    import shapely

    shapely.prepare(forbidden)
    out: list[dict] = []
    for entity in entities:
        points = np.asarray(entity["points"], dtype=float)
        if len(points) < 2 or not shapely.intersects(forbidden, LineString(points[:, :2])):
            out.append(entity)
            continue
        z = float(np.median(points[:, 2]))
        rest = LineString(points[:, :2]).difference(forbidden)
        pieces = [rest] if rest.geom_type == "LineString" else [g for g in getattr(rest, "geoms", ()) if g.geom_type == "LineString"]
        for piece in pieces:
            if piece.is_empty or piece.length < min_length_m:
                continue
            xy = np.asarray(piece.coords, dtype=float)[:, :2]
            out.append({**{k: v for k, v in entity.items() if k != "points"}, "points": np.column_stack((xy, np.full(len(xy), z))).tolist(), "closed": False})
    return out


def contour_labels(
    entities: Iterable[dict], *, spacing_m: float = 10.0, text_height_m: float = 0.25, layer_role: str = "contour_label",
) -> list[dict]:
    """Height labels (TEXT) along major contour polylines.

    Every ``polyline3d`` / ``spline`` with ``layer_role == "major"`` and an ``elevation`` gets a label each
    ``spacing_m`` metres along the line (``round(length / spacing_m)`` labels spread evenly, at least one; a line
    shorter than the spacing gets one label in the middle). The text is the absolute elevation with one decimal
    ("432.0"), rotated along the line and never upside down (angle in (-90, 90]). Lines too short to carry the text
    stay unlabelled. Coordinates are used as given (already LV95 in the DXF chain).
    """
    labels: list[dict] = []
    spacing = max(float(spacing_m), 0.5)
    for entity in entities:
        if entity.get("layer_role") != "major" or "elevation" not in entity:
            continue
        key = "points" if "points" in entity else "fit_points" if "fit_points" in entity else None
        if key is None:
            continue
        points = np.asarray(entity[key], dtype=float)
        if points.ndim != 2 or len(points) < 2:
            continue
        closed = bool(entity.get("closed")) or bool(np.allclose(points[0], points[-1]) and len(points) > 3)
        coords = points if not closed or np.allclose(points[0], points[-1]) else np.vstack((points, points[:1]))
        steps = np.linalg.norm(np.diff(coords[:, :2], axis=0), axis=1)
        length = float(steps.sum())
        text = f"{float(entity['elevation']):.1f}"
        width = 0.7 * float(text_height_m) * len(text)
        if length < 1.5 * width:
            continue
        cumulative = np.r_[0.0, np.cumsum(steps)]
        count = max(1, int(round(length / spacing)))
        for index in range(count):
            arc = (index + 0.5) * length / count
            centre = _point_on(coords, cumulative, arc)
            before = _point_on(coords, cumulative, max(0.0, arc - 0.5 * width))
            after = _point_on(coords, cumulative, min(length, arc + 0.5 * width))
            tangent = after[:2] - before[:2]
            angle = math.degrees(math.atan2(tangent[1], tangent[0])) if np.hypot(*tangent) > 1e-9 else 0.0
            if angle > 90.0:
                angle -= 180.0
            elif angle <= -90.0:
                angle += 180.0
            labels.append({"type": "text", "text": text, "point": [float(centre[0]), float(centre[1]), float(centre[2])],
                           "height": float(text_height_m), "rotation": float(angle), "align": "MIDDLE_CENTER",
                           "layer_role": layer_role, "elevation": float(entity["elevation"])})
    return labels


def _point_on(coords: np.ndarray, cumulative: np.ndarray, arc: float) -> np.ndarray:
    index = int(np.clip(np.searchsorted(cumulative, arc, side="right") - 1, 0, len(coords) - 2))
    span = cumulative[index + 1] - cumulative[index]
    fraction = 0.0 if span <= 1e-12 else (arc - cumulative[index]) / span
    return coords[index] * (1.0 - fraction) + coords[index + 1] * fraction


def _spots(
    sampler: TinSampler, frame: c.LocalFrame, spacing: float, curbs: Sequence, manholes: Sequence,
    validity: np.ndarray | None = None, dtm_bounds: tuple[float, float, float, float] | None = None,
    resolution: float | None = None,
) -> list[dict]:
    from samcloud.ortho.vector.spots import SpotSettings, ground_grid_points, select_spots, spot_entities

    v = sampler.vertices
    bounds = (float(v[:, 0].min()), float(v[:, 1].min()), float(v[:, 0].max()), float(v[:, 1].max()))
    def measured(x: float, y: float) -> bool:
        if validity is None or dtm_bounds is None or resolution is None:
            return True
        xmin, _ymin, _xmax, ymax = dtm_bounds
        col = int(np.floor((x - xmin) / resolution))
        row = int(np.floor((ymax - y) / resolution))
        return 0 <= row < validity.shape[0] and 0 <= col < validity.shape[1] and validity[row, col] == MEASURED

    on_tin = lambda x, y: measured(x, y) and bool(np.isfinite(sampler.sample(np.array([[x, y]]))[0]))  # noqa: E731
    curb_xy = [(float(p[0]), float(p[1])) for a in curbs for p in np.asarray(getattr(a, "points", a))]
    mh_xy = [(float(m[0]), float(m[1])) for m in manholes]
    settings = SpotSettings(grid_spacing_m=float(spacing))
    groups = [("manhole", [p for p in mh_xy if on_tin(*p)]), ("curb", [p for p in curb_xy if on_tin(*p)]),
              ("grid", ground_grid_points(bounds, spacing, on_tin))]
    spots = select_spots(groups, settings)
    if not spots:
        return []
    heights = sampler.sample(np.array([[s.x, s.y] for s in spots]))
    absolute = heights + float(frame.origin_lv95[2])
    entities = spot_entities(spots, heights.tolist(), absolute.tolist(), settings)
    shift = np.asarray(frame.origin_lv95, dtype=np.float64)
    for ent in entities:
        for key in ("start", "end", "point"):
            if key in ent:
                ent[key] = (np.asarray(ent[key], dtype=np.float64) + shift).tolist()
    return entities


def terrain_dxf_entities(
    elements: Iterable,
    frame: c.LocalFrame,
    *,
    tin: c.LabeledTin | None = None,
    dtm: np.ndarray | None = None,
    validity: np.ndarray | None = None,
    dtm_bounds: tuple[float, float, float, float] | None = None,
    resolution: float | None = None,
    curbs: Sequence = (),
    manholes: Sequence = (),
    footprints: Sequence = (),
    config: dict | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    """Like :func:`to_dxf_entities` but also returns the contour report (interval choice, counts)."""
    cfg = config if config is not None else c.load_drone_config()
    terrain = [e for e in elements if isinstance(e, TerrainElement)]
    if tin is not None:
        vertices, triangles = np.asarray(tin.vertices, dtype=np.float64), np.asarray(tin.triangles, dtype=np.int64)
    elif terrain:
        vertices = np.asarray(terrain[0].params.vertices, dtype=np.float64)
        triangles = np.asarray(terrain[0].params.triangles, dtype=np.int64)
    else:
        return {}, {}
    out: dict[str, list[dict]] = {}
    if len(triangles):
        out[TIN_LAYER] = _tin_faces(vertices, triangles, frame)
    info: dict = {}
    if dtm is not None and validity is not None and dtm_bounds is not None and resolution is not None:
        contours, info = _contours(dtm, validity, dtm_bounds, resolution, frame, cfg, footprints)
        out.update(contours)
    if len(triangles) and bool(cfg.get("dxf", {}).get("spot_heights", False)):
        spots = _spots(TinSampler(vertices, triangles), frame, float(cfg.get("dxf", {}).get("spot_spacing_m", 10.0)),
                       curbs, manholes, validity, dtm_bounds, resolution)
        if spots:
            out[SPOT_LAYER] = spots
    marks = structure_candidate_entities(terrain, frame)
    if marks:
        out[STRUCTURE_LAYER] = marks
    return out, info


def to_dxf_entities(elements: Iterable, frame: c.LocalFrame, **kwargs) -> dict[str, list[dict]]:
    """DXF entity dicts per layer, coordinates already in LV95.

    * ``S-TOPO-TIN``: 3DFACE per triangle of the full TIN (``tin=``; default the terrain element mesh).
    * ``S-TOPO-MAJR`` / ``S-TOPO-MINR``: SPLINE contours (``dxf.spline_contours``) from the DTM raster
      (``dtm=``, ``validity=``, ``dtm_bounds=(xmin, ymin, xmax, ymax)``, ``resolution=``), measured cells only.
    * Contours are cut at ``footprints=`` (building footprints, local frame, see :func:`building_footprints`) buffered by
      ``dxf.contour_building_gap_m`` (0.10 m); pieces under 0.5 m are dropped and labels sit on the remaining pieces only.
    * ``S-TOPO-TEXT``: height label every ``dxf.contour_label_spacing_m`` (default 10 m) along each major contour.
    * ``S-ELEV``: only with ``dxf.spot_heights: true`` (default off): spot crosses + height text on a thinned grid
      (``dxf.spot_spacing_m``), at manholes (``manholes=`` xy list) and at curb break points (``curbs=`` CurbAxis list).
    """
    return terrain_dxf_entities(elements, frame, **kwargs)[0]
