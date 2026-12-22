# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Geometric path / sidewalk edges against the terrain (R8 P1).

The class raster leaves a wobbly outline where a gravel path or a sidewalk meets a lawn. Along the outline every
``station_m`` a cross profile of the ground points (``band_m`` either side) is searched for the real edge: the lawn
side is clearly rougher (``rough_ratio``) or the surface steps by ``step_m`` (a kerb-less path edge). Where several
neighbouring stations agree, the outline is moved onto that edge; the rest is smoothed along the outline (corners and
edges shared with other pavements or curbs are kept). Without evidence the change is a pure smoothing of the outline.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.validation import make_valid

from samcloud.drone import contracts as c

PATH_EDGE_DEFAULTS: dict = {
    "enabled": True,
    "kinds": ["path", "sidewalk"],
    "station_m": 0.25,           # profile spacing along the outline
    "band_m": 0.6,               # the real edge is searched this far inside / outside the class edge
    "along_m": 0.2,              # half length of a profile along the outline
    "bin_m": 0.1,                # profile bin across the outline
    "min_bin_points": 4,
    "min_side_bins": 3,          # bins needed on both sides of an edge candidate
    "rough_ratio": 2.0,          # the terrain side this much rougher than the path side: grass beside gravel / asphalt
    "min_rough_m": 0.01,         # ... and at least this rough (1 cm): below that both sides are smooth surfaces
    "step_m": [0.02, 0.15],      # a kerb-less path edge step; higher ones are walls / objects, lower ones noise
    "step_noise": 3.0,           # the step must exceed this many times the profile scatter
    "agree_window": 2,           # stations either side that vote
    "agree_stations": 3,         # strong stations (of 2 * window + 1) whose edges lie within agree_m
    "agree_m": 0.15,
    "smooth_m": 0.6,             # Gaussian sigma along the outline for the smoothing (twice the raster wobble)
    "corner_deg": 35.0,          # a turn sharper than this within corner_m is a corner and kept
    "corner_m": 1.0,
    "clear_m": 0.5,              # outline this close to other pavements or curbs is left to the curb / road logic
    "simplify_m": 0.05,          # straight stretches become one line (the later line / arc fit works at 4 cm)
    "max_area_change": 0.2,
    "max_fixed_share": 0.5,      # an outline mostly along roads / curbs (a street sidewalk) is left to the curb / road logic
}

#: classes that sample the ground surface of the profile (objects, walls and trees are no evidence)
GROUND_CODES = (c.GROUND, c.LOW_VEGETATION, c.ROAD, c.SEALED_TERRAIN, c.SIDEWALK, c.PATH)


def path_edge_settings(config: Mapping | None) -> dict:
    """``pavement.path_edges`` merged over :data:`PATH_EDGE_DEFAULTS`."""
    raw = ((config or {}).get("pavement") or {}).get("path_edges") or {}
    return {**PATH_EDGE_DEFAULTS, **raw}


def _line_fit(x: np.ndarray, y: np.ndarray, at: float) -> tuple[float, float]:
    """Value of a least-squares line at ``at`` and the scatter about it."""
    if len(x) >= 2 and np.ptp(x) > 0:
        k, d = np.polyfit(x, y, 1)
    else:
        k, d = 0.0, float(np.mean(y))
    return float(k * at + d), float(np.std(y - (k * x + d)))


def edge_offset(off: np.ndarray, z: np.ndarray, cfg: Mapping) -> float:
    """Offset (m, + = outward) of the path edge in one cross profile, NaN without clear evidence."""
    b = float(cfg["bin_m"])
    edges = np.arange(-float(cfg["band_m"]), float(cfg["band_m"]) + b / 2, b)
    centre = (edges[:-1] + edges[1:]) / 2
    idx = np.digitize(off, edges) - 1
    zm = np.full(len(centre), np.nan)
    rough = np.full(len(centre), np.nan)
    for i in range(len(centre)):
        s = z[idx == i]
        if len(s) >= int(cfg["min_bin_points"]):
            zm[i] = np.median(s)
            rough[i] = (np.percentile(s, 84) - np.percentile(s, 16)) / 2
    lo, hi = (float(v) for v in cfg["step_m"])
    need = int(cfg["min_side_bins"])
    log_rough = np.log(np.maximum(rough, 1e-3))
    finite = np.isfinite(log_rough)
    total = float(((log_rough[finite] - log_rough[finite].mean()) ** 2).sum()) if finite.any() else 0.0
    best, best_score = np.nan, 0.0
    for k in range(need, len(centre) - need + 1):
        split = edges[k]
        inn, out = slice(0, k), slice(k, None)
        ri, ro = rough[inn][np.isfinite(rough[inn])], rough[out][np.isfinite(rough[out])]
        if len(ri) < need or len(ro) < need:
            continue
        score = 0.0
        li, lo_ = np.log(np.maximum(ri, 1e-3)), np.log(np.maximum(ro, 1e-3))
        if np.exp(lo_.mean()) >= float(cfg["min_rough_m"]) and lo_.mean() - li.mean() >= np.log(float(cfg["rough_ratio"])):
            # the split that explains the roughness best (two-level fit of log roughness)
            sse = float(((li - li.mean()) ** 2).sum() + ((lo_ - lo_.mean()) ** 2).sum())
            score += (lo_.mean() - li.mean()) * (1.0 - sse / max(total, 1e-9))
        ci, co = centre[inn][np.isfinite(zm[inn])], centre[out][np.isfinite(zm[out])]
        zi_, zo_ = zm[inn][np.isfinite(zm[inn])], zm[out][np.isfinite(zm[out])]
        vi, si = _line_fit(ci, zi_, split)
        vo, so = _line_fit(co, zo_, split)
        step = abs(vo - vi)
        if lo <= step <= hi and step >= float(cfg["step_noise"]) * max(si, so, 0.002):
            score += step / lo
        if score > best_score:
            best, best_score = float(split), score
    return best


def _resample(ring: LineString, step: float) -> np.ndarray:
    n = max(int(np.ceil(ring.length / step)), 8)
    d = np.linspace(0.0, ring.length, n, endpoint=False)
    return shapely.get_coordinates(shapely.line_interpolate_point(ring, d))


def _ring_tangents(p: np.ndarray, k: int = 1) -> np.ndarray:
    """Unit chord direction from station i - k to i + k (a chord over the raster steps, not the steps themselves)."""
    t = np.roll(p, -k, axis=0) - np.roll(p, k, axis=0)
    return t / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]


def _snap_ring(ring: LineString, tree: cKDTree | None, xyz: np.ndarray, keep, cfg: Mapping, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    """Ring moved onto the evidence, and that ring smoothed (CCW exterior / CW hole: the right normal points away)."""
    step = float(cfg["station_m"])
    p = _resample(ring, step)
    n = len(p)
    t = _ring_tangents(p, max(int(round(0.5 / step)), 1))
    normal = np.column_stack([t[:, 1], -t[:, 0]])
    fixed = np.zeros(n, bool)
    if keep is not None:
        fixed = np.asarray(shapely.dwithin(shapely.points(p[:, 0], p[:, 1]), keep, float(cfg["clear_m"])), bool)
    off = np.full(n, np.nan)
    if tree is not None:
        reach = float(np.hypot(cfg["band_m"], cfg["along_m"]))
        for i in np.flatnonzero(~fixed):
            idx = tree.query_ball_point(p[i], reach)
            if len(idx) < 20:
                continue
            v = xyz[idx]
            d = v[:, :2] - p[i]
            across, along = d @ normal[i], d @ t[i]
            m = (np.abs(along) <= float(cfg["along_m"])) & (np.abs(across) <= float(cfg["band_m"]))
            off[i] = edge_offset(across[m], v[m, 2], cfg)
    # neighbouring stations must agree: a lone profile is noise
    w = int(cfg["agree_window"])
    accepted = np.zeros(n, bool)
    for i in np.flatnonzero(np.isfinite(off)):
        near = off[(np.arange(i - w, i + w + 1)) % n]
        accepted[i] = int((np.abs(near - off[i]) <= float(cfg["agree_m"])).sum()) >= int(cfg["agree_stations"])
    shift = np.where(accepted, off, 0.0)
    shift = ndimage.gaussian_filter1d(shift, 1.0, mode="wrap")
    shift[fixed] = 0.0
    moved = p + shift[:, None] * normal
    # smoothing along the outline: each stretch between two corners on its own (a corner stays sharp), stretches shared
    # with other pavements / curbs untouched
    sigma = float(cfg["smooth_m"]) / step
    k = max(int(round(float(cfg["corner_m"]) / step)), 1)
    a, b = p - np.roll(p, k, axis=0), np.roll(p, -k, axis=0) - p  # chords of corner_m before / after the station
    a = a / np.maximum(np.hypot(a[:, 0], a[:, 1]), 1e-9)[:, None]
    b = b / np.maximum(np.hypot(b[:, 0], b[:, 1]), 1e-9)[:, None]
    turn = np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1.0, 1.0)))
    peak = turn >= ndimage.maximum_filter1d(turn, 2 * k + 1, mode="wrap")
    corners = np.flatnonzero((turn > float(cfg["corner_deg"])) & peak)
    smooth = moved.copy()
    if len(corners) == 0:
        smooth = ndimage.gaussian_filter1d(moved, sigma, axis=0, mode="wrap")
    else:
        for c0, c1 in zip(corners, np.roll(corners, -1)):
            idx = np.arange(c0, c1 + (n if c1 <= c0 else 0) + 1) % n
            if len(idx) > 2:
                seg = ndimage.gaussian_filter1d(moved[idx], sigma, axis=0, mode="nearest")
                # pin both corners: the correction fades linearly from each end
                u = np.linspace(0.0, 1.0, len(idx))[:, None]
                seg -= (1 - u) * (seg[0] - moved[idx[0]]) + u * (seg[-1] - moved[idx[-1]])
                smooth[idx[1:-1]] = seg[1:-1]
    weight = np.ones(n)
    if fixed.any():
        dist = ndimage.distance_transform_edt(~np.tile(fixed, 3))[n:2 * n]  # wrap-around distance in stations
        weight = np.clip(dist / (2.0 * sigma), 0.0, 1.0)
    stats["corners"] = stats.get("corners", 0) + int(len(corners))
    stats["stations"] += n
    stats["evidence"] += int(accepted.sum())
    stats["fixed"] += int(fixed.sum())
    return moved, moved * (1.0 - weight[:, None]) + smooth * weight[:, None]


def _largest(geom) -> Polygon | None:
    parts = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and not g.is_empty]
    return max(parts, key=lambda g: g.area) if parts else None


def snap_path_edges(polygons: Sequence[c.PavementPolygon], ps: c.PointSet | None, curbs=(), *,
                    config: Mapping | None = None, report: dict | None = None) -> list[c.PavementPolygon]:
    """Path / sidewalk outlines against the terrain moved onto the geometric edge and smoothed (see module)."""
    from dataclasses import replace

    cfg = path_edge_settings(config)
    stats = {"enabled": bool(cfg["enabled"]), "polygons": 0, "stations": 0, "evidence": 0, "fixed": 0,
             "area_guard": 0, "changed": 0}
    if report is not None:
        report.update(stats)
    if not cfg["enabled"] or not polygons:
        return list(polygons)
    kinds = set(cfg["kinds"])
    targets = [i for i, p in enumerate(polygons) if p.kind in kinds and p.polygon is not None and not p.polygon.is_empty]
    if not targets:
        return list(polygons)
    tree, xyz = None, np.zeros((0, 3))
    if ps is not None and len(ps):
        sel = np.isin(ps.classes, np.asarray(GROUND_CODES, dtype=np.asarray(ps.classes).dtype))
        box = shapely.box(*unary_union([polygons[i].polygon for i in targets]).buffer(float(cfg["band_m"]) + 1.0).bounds)
        xyz = np.asarray(ps.xyz)[sel]
        xyz = xyz[shapely.contains_xy(box, xyz[:, 0], xyz[:, 1])]
        tree = cKDTree(xyz[:, :2]) if len(xyz) else None
    curb_lines = [LineString(np.asarray(getattr(cb, "points", cb))[:, :2]) for cb in (curbs or ())
                  if len(np.asarray(getattr(cb, "points", cb))) >= 2]
    out = list(polygons)
    for i in targets:
        poly = orient(polygons[i].polygon)
        others = [p.polygon for j, p in enumerate(polygons) if j != i and p.polygon is not None and not p.polygon.is_empty]
        keep = unary_union(others + curb_lines) if (others or curb_lines) else None
        if keep is not None and keep.is_empty:
            keep = None
        if keep is not None and poly.boundary.intersection(keep.buffer(float(cfg["clear_m"]))).length > float(cfg["max_fixed_share"]) * poly.boundary.length:
            continue  # R8 O1d: snapping the few free metres of street sidewalks only shook their road / curb joints (QA 18)
        shell = _snap_ring(LineString(poly.exterior.coords), tree, xyz, keep, cfg, stats)
        holes = [_snap_ring(LineString(h.coords), tree, xyz, keep, cfg, stats) for h in poly.interiors]
        moved = make_valid(Polygon(shell[0], [h[0] for h in holes])).buffer(0)
        new = make_valid(Polygon(shell[1], [h[1] for h in holes])).buffer(0)
        new = _largest(new)
        if new is None:
            continue
        new = new.simplify(float(cfg["simplify_m"]), preserve_topology=True)
        if new.length > 0 and moved.area > new.area:
            # smoothing cuts the outer tips of the raster steps: grow back to the area before smoothing
            new = _largest(new.buffer((moved.area - new.area) / new.length, join_style="mitre", mitre_limit=2.0))
        if new is not None:
            # resampling / simplify / the area buffer move every vertex: outside the snapped stretches the original outline
            # (shared exactly with roads and curbs) is kept, else near-coincident outlines break the TIN (R8 O1d: v7 58 -> 177
            # unrecovered constraint edges, roads split into slivers)
            free = poly.boundary if keep is None else poly.boundary.difference(keep.buffer(float(cfg["clear_m"])))
            if free.is_empty:
                continue
            zone = free.buffer(float(cfg["band_m"]) + float(cfg["station_m"]), cap_style="flat")
            if keep is not None:  # the band must not reach back over stretches next to curbs / neighbours either
                zone = zone.difference(keep.buffer(float(cfg["clear_m"])))
            new = _largest(make_valid(poly.difference(zone).union(new.intersection(zone))).buffer(0))
        others_union = unary_union([o for o in others if new is not None and o.intersects(new)]) if others else None
        if new is not None and others_union is not None and not others_union.is_empty:
            new = _largest(new.difference(others_union))  # never onto a neighbour
        if new is None:
            continue
        stats["polygons"] += 1
        if abs(new.area - poly.area) > float(cfg["max_area_change"]) * poly.area:
            stats["area_guard"] += 1
            continue
        out[i] = replace(polygons[i], polygon=new)
        stats["changed"] += 1
    if report is not None:
        report.update(stats)
    return out
