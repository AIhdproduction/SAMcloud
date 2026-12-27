# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Paired survey lines along a curb, with the existing axis retained in unsupported gaps."""

from __future__ import annotations

import warnings

import numpy as np
import shapely
from shapely.geometry import LineString

from samcloud.bim.core.model import CurbElement
from scipy.spatial import cKDTree

from samcloud.drone import contracts as c
from samcloud.drone.contracts import TIN_LABELS
from samcloud.environment.curbs import _directions, _station_arclengths, douglas_peucker_3d
from samcloud.outdoor_model.element_ids import tag_element


def _step_edges(tin):
    """The two longitudinal boundaries of the TIN step strip, excluding its diagonals and end caps."""
    if tin is None or getattr(tin, "labels", None) is None:
        return np.empty((0, 2, 3))
    tri = np.asarray(tin.triangles)[np.asarray(tin.labels) == TIN_LABELS["step"]]
    if not len(tri):
        return np.empty((0, 2, 3))
    edges = np.concatenate([tri[:, [i, (i + 1) % 3]] for i in range(3)])
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return np.asarray(tin.vertices)[edges[count == 1]]


def _sections(curb, lines, tree, measured, config):
    """Intersect parallel segments with transverse planes. Rank pairs by source, position and level."""
    p = curb.params
    axis = np.asarray(p.axis, float)
    station, cumulative = _station_arclengths(axis, 0.10)
    path = LineString(axis[:, :2])
    xy = shapely.get_coordinates(shapely.line_interpolate_point(path, station))
    tangent = _directions(path, station)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    top = np.interp(station, cumulative, axis[:, 2])
    foot = np.interp(station, cumulative, p.foot_z) if p.foot_z is not None and len(p.foot_z) == len(axis) else top
    reach = max(0.15, 1.5 * p.width)
    rows, ids = tree.query(shapely.points(xy), predicate="dwithin", distance=reach)
    delta = lines[ids, 1] - lines[ids, 0]
    along = np.sum(delta[:, :2] * tangent[rows], axis=1)
    length = np.linalg.norm(delta[:, :2], axis=1)
    t = np.sum((xy[rows] - lines[ids, 0, :2]) * tangent[rows], axis=1) / np.where(abs(along) > 1e-8, along, np.inf)
    crossed = lines[ids, 0] + delta * t[:, None]
    offset = np.sum((crossed[:, :2] - xy[rows]) * normal[rows], axis=1)
    valid = ((length >= 0.08) & (abs(along) >= 0.98 * length) & (abs(delta[:, 2]) <= 0.30 * length)
             & (t * length >= -0.025) & ((t - 1) * length <= 0.025) & (abs(offset) <= reach)
             & (abs(crossed[:, 2] - top[rows]) <= float(config.get("max_reveal_m", 0.35))))
    candidates = {}
    for j in np.flatnonzero(valid):
        candidates.setdefault(rows[j], []).append(j)
    pair = np.full((len(station), 2, 3), np.nan)
    for i, hits in candidates.items():
        best = np.inf
        for a in hits:
            for b in hits:
                rise = crossed[a, 2] - crossed[b, 2]
                width = offset[b] - offset[a]
                both_tin = min(ids[a], ids[b]) >= measured
                if not 0.025 <= rise <= float(config.get("max_reveal_m", 0.35)):
                    continue
                if not (0.002 if both_tin else 0.02) <= abs(width) <= 2 * p.width:
                    continue
                if p.road_side and top[i] - foot[i] >= 0.03 and width * p.road_side < 0:
                    continue
                dz = abs(crossed[a, 2] - top[i])
                if top[i] - foot[i] >= 0.03:
                    dz += abs(crossed[b, 2] - foot[i])
                if dz > 0.14:
                    continue
                score = dz + abs(offset[a] + offset[b]) / 2 + 0.10 * sum(int(ids[j] >= measured) for j in (a, b))
                if score < best:
                    best = score
                    pair[i] = crossed[[a, b]]
    return np.column_stack((xy, top)), station, pair, normal, foot


PROFILE_CLASSES = (c.CURB, c.ROAD, c.SIDEWALK, c.PATH, c.SEALED_TERRAIN, c.GROUND, c.ROAD_MARKING, c.MANHOLE)


def surface_index(points, axes, buffer=1.0):
    """KD-tree over the kerb, road and pavement points within ``buffer`` m (plan view) of the curb ``axes``, for
    :func:`_profile_pairs`; None without such points. Only the strip around the curbs is kept, not the whole cloud."""
    if points is None or not len(points) or not len(axes):
        return None
    keep = np.isin(points.classes, PROFILE_CLASSES) & np.isfinite(points.xyz).all(axis=1)
    if not keep.any():
        return None
    xyz = np.asarray(points.xyz, float)[keep]
    path = []
    for axis in axes:
        line = LineString(np.asarray(axis, float)[:, :2])
        path.append(shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0, line.length + 0.25, 0.25))))
    near = cKDTree(np.concatenate(path)).query(xyz[:, :2], distance_upper_bound=buffer + 0.25, workers=-1)[0]
    xyz = xyz[np.isfinite(near)]
    return (cKDTree(xyz[:, :2]), xyz) if len(xyz) else None


def _cross_section(u, z, cfg):
    """OK / UK of one cross-section profile ``z(u)``, ``u`` growing towards the road. (u_ok, z_ok, u_uk, z_uk) or None.

    Bin medians (robust against outliers) are searched for the steepest fall; the level above it is the kerb top
    (OK = last point on it), the level below the road (UK = first point on it). Points in between make a slanted face,
    a gap between the two levels a vertical face (OK = UK at the middle of the gap)."""
    width = float(cfg.get("profile_bin_m", 0.02))
    reach = float(cfg.get("profile_reach_m", 0.55))
    bins = np.floor((u + reach) / width).astype(int)
    ok = (bins >= 0) & (bins < int(2 * reach / width))
    if ok.sum() < int(cfg.get("profile_min_points", 20)):
        return None
    bins, z = bins[ok], z[ok]
    order = np.argsort(bins)
    bins, z = bins[order], z[order]
    first = np.r_[0, 1 + np.flatnonzero(np.diff(bins))]
    medians = np.array([np.median(g) for g in np.split(z, first[1:])])
    centre = (bins[first] + 0.5) * width - reach
    if len(centre) < 0.5 * (2 * reach / width):  # at least half of the section carries points
        return None
    levels = np.interp(centre[:, None] + np.arange(0, 2) * 0.16, centre, medians)  # z at u and u + 16 cm
    fall = levels[:, 0] - levels[:, 1]
    inside = np.abs(centre) <= float(cfg.get("profile_axis_tol_m", 0.40))
    if not inside.any() or fall[inside].max() < float(cfg.get("profile_min_step_m", 0.012)):
        return None
    k = np.flatnonzero(inside)[np.argmax(fall[inside])]
    top = np.median(medians[(centre >= centre[k] - 0.25) & (centre <= centre[k] + 0.02)])
    road = np.median(medians[(centre >= centre[k] + 0.14) & (centre <= centre[k] + 0.40)]) if ((centre >= centre[k] + 0.14) & (centre <= centre[k] + 0.40)).any() else np.nan
    if not np.isfinite(road) or not float(cfg.get("profile_min_step_m", 0.012)) <= top - road <= float(cfg.get("max_reveal_m", 0.35)):
        return None
    mid = 0.5 * (top + road)
    cross = np.flatnonzero((medians[:-1] >= mid) & (medians[1:] < mid) & (np.abs(centre[:-1] - centre[k]) <= 0.25))
    if not len(cross):
        return None
    j = cross[0]
    tol = max(0.015, 0.2 * (top - road))
    high = np.flatnonzero((medians[: j + 1] >= top - tol))
    low = j + 1 + np.flatnonzero(medians[j + 1:] <= road + tol)
    if not len(high) or not len(low):
        return None
    u_ok, u_uk = centre[high[-1]], centre[low[0]]
    if u_uk - u_ok < 0.06:  # nothing in between except the bin gap: a vertical face
        u_ok = u_uk = 0.5 * (u_ok + u_uk)
    return u_ok, top, u_uk, road


def _profile_pairs(curb, xy, tangent, normal, top, foot, index, cfg):
    """OK / UK per station from a cross-section through the kerb, road and pavement points; NaN where the points give no step."""
    pair = np.full((len(xy), 2, 3), np.nan)
    tree, cloud = index
    reach = float(cfg.get("profile_reach_m", 0.55))
    half = float(cfg.get("profile_half_window_m", 0.15))
    near = tree.query_ball_point(xy, r=float(np.hypot(reach, half)), workers=-1)
    sections = []
    for i, ids in enumerate(near):
        if len(ids) < 20:
            sections.append(None)
            continue
        d = cloud[ids, :2] - xy[i]
        a, o = d @ tangent[i], d @ normal[i]
        w = (np.abs(a) <= half) & (np.abs(o) <= reach)
        sections.append((o[w], cloud[ids, 2][w]))
    side = int(curb.params.road_side)
    if not side:  # the road is the lower side
        lower = []
        for sec in sections:
            if sec is not None:
                lo, hi = sec[1][(sec[0] > 0.1)], sec[1][(sec[0] < -0.1)]
                if len(lo) > 5 and len(hi) > 5:
                    lower.append(np.median(hi) - np.median(lo))
        side = 1 if lower and np.median(lower) > 0 else -1
    for i, sec in enumerate(sections):
        if sec is None:
            continue
        found = _cross_section(sec[0] * side, sec[1], cfg)
        if found is None:
            continue
        u_ok, z_ok, u_uk, z_uk = found
        if abs(z_ok - top[i]) > 0.15 or (top[i] - foot[i] >= 0.03 and abs(z_uk - foot[i]) > 0.15):
            continue  # not the kerb of this axis
        pair[i, 0] = (*(xy[i] + normal[i] * u_ok * side), z_ok)
        pair[i, 1] = (*(xy[i] + normal[i] * u_uk * side), z_uk)
    return pair


CURB_DISAGREE_M = 0.05      # image edge and point cross-section further apart than this (median) disagree ...
CURB_ASK_MIN_STATIONS = 5   # ... on at least this many stations (0.5 m): the run's AI advisor picks the source


def _ask_curb_source(advisor, curb, axis, pair, cross, both):
    """``image_edge`` / ``point_profile`` from the run's AI advisor where both sources measured the curb and disagree; else None."""
    from samcloud.assistant.advisor import resolve

    ai = resolve(advisor)
    if ai is None or both.sum() < CURB_ASK_MIN_STATIONS:
        return None
    gap = float(np.median(np.linalg.norm(pair[both] - cross[both], axis=2).max(axis=1)))
    if gap <= CURB_DISAGREE_M:
        return None
    ring = np.asarray(LineString(axis[both][:, :2]).buffer(0.4).exterior.coords)[:-1]
    z = axis[both][:, 2]
    return ai.ask("curb_edge", f"Curb {curb.id}: the edge lines from the photos (image_edge) and the step in the point cloud "
                  "(point_profile) disagree. Which one follows the real top / bottom edge of the curb?",
                  ["image_edge", "point_profile"], default="image_edge",
                  context={"stations": int(both.sum()), "median_gap_m": round(gap, 3), "curb_height_m": round(float(np.median(pair[both, 0, 2] - pair[both, 1, 2])), 3),
                           "profile_height_m": round(float(np.median(cross[both, 0, 2] - cross[both, 1, 2])), 3)},
                  photos=ai.site_photos(ring, (float(z.min()) - 0.3, float(z.max()) + 0.3)))


def replace_curb_axes(layers, elements, frame, lines, tin=None, config=None, points=None, advisor=None):
    """Replace matched lengths by OK/UK lines after the fitted-arc export, keeping the same element ids. Stations without
    a 3D edge pair take their OK/UK from a cross-section of ``points`` (a PointSet); the axis stays where neither gives one.
    Where both measured the curb and disagree, the run's AI advisor (``advisor`` or the current one) may pick the source."""
    if not layers.get("S-CURB"):
        return
    raw = np.asarray(lines, float).reshape(-1, 2, 3) if lines is not None else np.empty((0, 2, 3))
    raw = raw[np.isfinite(raw).all(axis=(1, 2))]
    segments = np.concatenate((raw, _step_edges(tin)))
    curbs = {e.id: e for e in elements if isinstance(e, CurbElement)}
    index = surface_index(points, [e.params.axis for e in curbs.values()])
    if not len(segments) and index is None:
        return
    tree = shapely.STRtree(shapely.linestrings(segments[:, :, :2]))
    remaining = []
    for entity in layers["S-CURB"]:
        curb = curbs.get(entity.get("_element_id"))
        if curb is None:
            remaining.append(entity)
            continue
        axis, s, pair, normal, foot = _sections(curb, segments, tree, len(raw), (config or {}).get("curb", {}))
        measured = np.isfinite(pair[:, 0, 2])
        profiled = np.zeros(len(axis), bool)
        if index is not None:
            tangent = np.column_stack((normal[:, 1], -normal[:, 0]))
            cross = _profile_pairs(curb, axis[:, :2], tangent, normal, axis[:, 2], foot, index, (config or {}).get("curb", {}))
            profiled = ~measured & np.isfinite(cross[:, 0, 2])
            pair[profiled] = cross[profiled]
            both = measured & np.isfinite(cross[:, 0, 2])
            if _ask_curb_source(advisor, curb, axis, pair, cross, both) == "point_profile":
                pair[both] = cross[both]
                profiled = profiled | both
            # Cross-sections are noisier than measured edges: smooth them along the axis (running median of 0.9 m).
            rel = pair - axis[:, None, :]
            rel[~np.isfinite(pair[:, 0, 2])] = np.nan
            win = np.lib.stride_tricks.sliding_window_view(np.pad(rel, ((4, 4), (0, 0), (0, 0)), constant_values=np.nan), 9, axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                smooth = np.nanmedian(win, axis=-1)
            soft = profiled & (np.isfinite(win[:, 0, 2]).sum(axis=-1) >= 3)
            pair[soft] = axis[soft, None, :] + smooth[soft]
        hits = np.flatnonzero(np.isfinite(pair[:, 0, 2]))
        # Short gaps are bridged when both traces continue at the same offset from the axis and height;
        # the axis supplies the course inside the gap. Short runs stay an axis (no confetti of 0.3 m lines).
        cfg = (config or {}).get("curb", {})
        gap, shortest = float(cfg.get("edge_bridge_m", 2.0)), float(cfg.get("edge_min_run_m", 0.5))
        residual = pair[hits] - axis[hits, None, :]
        # A lone station that flips to another candidate edge (>6 cm off its neighbours' median) is dropped, not a cut.
        if len(hits):
            window = np.lib.stride_tricks.sliding_window_view(np.pad(residual, ((5, 5), (0, 0), (0, 0)), mode="edge"), 11, axis=0)
            steady = np.linalg.norm(residual - np.median(window, axis=-1), axis=2).max(axis=1) <= 0.06
            hits, residual = hits[steady], residual[steady]
        jumps = np.linalg.norm(np.diff(residual, axis=0), axis=2).max(axis=1)
        runs = np.split(hits, np.flatnonzero((np.diff(s[hits]) > gap) | (jumps > float(cfg.get("edge_jump_m", 0.12)))) + 1)
        runs = [run for run in runs if len(run) >= 3 and s[run[-1]] - s[run[0]] >= shortest]
        if not runs:
            remaining.append(entity)
            continue
        for run in runs:  # fill the gaps inside a run: axis + offset interpolated between the measured stations
            span = np.arange(run[0], run[-1] + 1)
            for k in range(2):
                rel = pair[run, k] - axis[run]
                pair[span, k] = axis[span] + np.column_stack([np.interp(span, run, rel[:, d]) for d in range(3)])

        def line(points, plan=False):
            thin = douglas_peucker_3d(points, 0.012)
            if plan:  # an S-CURB axis: no vertex collinear in plan unless the height bends there (qa_cad rule 5)
                from samcloud.outdoor_model.civil import thin_collinear_xy, with_height_knees
                thin = with_height_knees(points, thin_collinear_xy(thin, float(cfg.get("dp_tolerance_m", 0.015))))
            return tag_element({"type": "polyline3d", "points": frame.to_lv95(thin).tolist(), "closed": False}, curb)

        start = 0
        for run in runs:
            if start < run[0]:
                remaining.append(line(axis[start:run[0] + 1], plan=True))
            for k, layer in enumerate(("S-CURB-OK", "S-CURB-UK")):
                layers.setdefault(layer, []).append(line(pair[run[0]:run[-1] + 1, k]))
            start = run[-1]
        if start < len(axis) - 1:
            remaining.append(line(axis[start:], plan=True))
    layers["S-CURB"] = remaining
