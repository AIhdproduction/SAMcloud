# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Survey-derived site walls and fences.

* Fences are traced as polylines (longest path + branches per XY cluster, so neighbouring fences stay
  separate and corners are kept). Per station along the axis the BOTTOM edge is the terrain height and
  the TOP edge a robust upper percentile of the fence points; both are median-smoothed and thinned with
  Douglas-Peucker. The IFC body is an upright ribbon between the two edges, the DXF line the top edge.
* Site walls follow their traced axis: the footprint is the mitred buffer of the whole axis, used identically for IFC
  and DXF. The thickness is measured only where the cloud shows where the wall ends at the back (two faces, or a crown
  standing free above the ground on both sides); the axis then lies in the middle. A wall seen from one side only (a
  retaining wall: the ground behind reaches its top) is modelled as its view face: a thin body
  (``view_thickness_m``) behind the measured face, ``thickness_source = "view_face"``. The base is the ground on the
  low side (wall foot), not the terrain on the axis.

Thresholds live in ``site.fence.*`` / ``site.wall.*`` / ``dxf.fence_bottom_line`` of the drone config.
"""
from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from samcloud.bim.core.model import FenceElement, FenceParams, ParamOrigin, SiteWallElement, SiteWallParams, Status
from samcloud.outdoor_model.element_ids import tag_element
from samcloud.drone import contracts as c

LOGGER = logging.getLogger(__name__)

LAYER_WALL = "S-WALL"
LAYER_FENCE = "S-FENC"
DtmSampler = Callable[[np.ndarray], np.ndarray]


@dataclass
class SiteWallFeature:
    wall_id: int
    axis: np.ndarray                      # (M,2) centre line
    thickness: float
    base_z: float
    top_z: float
    evidence: c.Evidence = field(default_factory=c.Evidence)
    status: c.Status = "ok"
    reason: str = ""
    top_z_axis: np.ndarray | None = None  # (M,) top height per axis vertex
    base_z_axis: np.ndarray | None = None  # (M,) base (terrain) height per axis vertex
    thickness_source: str = "measured"    # "measured" (back of the wall seen) | "view_face" (one side only)


@dataclass
class FenceFeature:
    fence_id: int
    axis: np.ndarray                      # (M,3) top edge polyline (z = top)
    height: float                         # median(top - bottom)
    evidence: c.Evidence = field(default_factory=c.Evidence)
    status: c.Status = "ok"
    reason: str = ""
    bottom_z: np.ndarray | None = None    # (M,) bottom edge (terrain) per vertex


@dataclass
class _Trace:
    xy: np.ndarray                        # (M,2) station centres in path order
    members: list[np.ndarray]             # point indices per station


def _components(xyz: np.ndarray, eps: float = 0.75) -> list[np.ndarray]:
    if len(xyz) == 0:
        return []
    pairs = cKDTree(xyz[:, :2]).query_pairs(eps, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    return [np.flatnonzero(labels == i) for i in range(count)]


def _dtm(sample: DtmSampler | None, xy: np.ndarray, fallback: float) -> float:
    if sample is None:
        return fallback
    values = np.asarray(sample(np.asarray(xy, float).reshape(-1, 2)), float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else fallback


def _trace_one(pts: np.ndarray, eps: float, step: float, branch_offset: float, min_station: int) -> tuple[_Trace | None, np.ndarray]:
    """Main axis stations of one XY cluster and the local indices left over (branches)."""
    voxel = eps / 4.0
    keys = np.floor(pts / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    thin = pts[np.sort(first)]
    if len(thin) < 2:
        return None, np.arange(len(pts))
    tree = cKDTree(thin)
    graph = tree.sparse_distance_matrix(tree, eps * 2.0, output_type="coo_matrix").tocsr()
    d0 = dijkstra(graph, directed=False, indices=0)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1.0)))
    dist_a, pred = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(dist_a), dist_a, -1.0)))
    path = [b]
    while path[-1] != a:
        nxt = int(pred[path[-1]])
        if nxt < 0:
            break
        path.append(nxt)
    path_idx = np.asarray(path[::-1])
    if len(path_idx) < 2:
        return None, np.arange(len(pts))
    nodes, node_s = thin[path_idx], dist_a[path_idx]
    seg_len = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    reps = np.maximum(np.ceil(seg_len / (voxel / 2.0)).astype(int), 1)
    path_pts, path_s = [nodes[:1]], [node_s[:1]]
    for k, m in enumerate(reps):
        u = (np.arange(1, m + 1) / m)[:, None]
        path_pts.append(nodes[k] * (1 - u) + nodes[k + 1] * u)
        path_s.append((node_s[k] * (1 - u) + node_s[k + 1] * u)[:, 0])
    path_pts, path_s = np.vstack(path_pts), np.concatenate(path_s)
    off, nearest = cKDTree(path_pts).query(pts)
    main = np.flatnonzero(off <= branch_offset)
    leftover = np.flatnonzero(off > branch_offset)
    if len(main) == 0:
        return None, np.arange(len(pts))
    s = path_s[nearest[main]]
    bins = np.floor((s - s.min()) / step).astype(np.int64)
    xy, members = [], []
    for bi in np.unique(bins):
        sel = main[bins == bi]
        if len(sel) < min_station:
            continue
        xy.append(pts[sel].mean(axis=0))
        members.append(sel)
    if len(xy) < 2:
        return None, leftover
    xy = np.asarray(xy)
    for end, inner in ((0, 1), (-1, -2)):  # the end stations reach the outermost points along the line
        d = xy[end] - xy[inner]
        norm = float(np.hypot(*d))
        if norm > 1e-9:
            d /= norm
            reach = float(((pts[members[end]] - xy[end]) @ d).max())
            xy[end] = xy[end] + d * max(reach, 0.0)
    return _Trace(xy, members), leftover


def _trace(xyz: np.ndarray, *, eps: float, step: float, branch_offset: float, min_points: int, min_station: int) -> list[_Trace]:
    """Polyline traces of all XY clusters of ``xyz``; branches (T-junctions) become their own traces."""
    traces: list[_Trace] = []
    queue = [ids for ids in _components(xyz, eps) if len(ids) >= min_points]
    while queue:
        ids = queue.pop(0)
        trace, leftover = _trace_one(xyz[ids, :2], eps, step, branch_offset, min_station)
        if trace is not None:
            traces.append(_Trace(trace.xy, [ids[m] for m in trace.members]))
        if len(leftover) >= min_points and len(leftover) < len(ids):
            rest = ids[leftover]
            for sub in _components(xyz[rest], eps):
                if len(sub) >= min_points:
                    queue.append(rest[sub])
    return traces


def _dp_indices(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Indices kept by a Douglas-Peucker thinning of an (M,D) polyline."""
    n = len(points)
    keep = np.zeros(n, dtype=bool)
    keep[[0, n - 1]] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = points[j] - points[i]
        seg2 = float(seg @ seg)
        rel = points[i + 1 : j] - points[i]
        if seg2 < 1e-18:
            dist = np.linalg.norm(rel, axis=1)
        else:
            t = np.clip((rel @ seg) / seg2, 0.0, 1.0)
            dist = np.linalg.norm(rel - t[:, None] * seg, axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            keep[i + 1 + k] = True
            stack.append((i, i + 1 + k))
            stack.append((i + 1 + k, j))
    return np.flatnonzero(keep)


def _snap_corners(xy: np.ndarray, keep: np.ndarray, min_angle: float = 20.0, group_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Kept vertices ``(xy, station indices)`` with every corner restored as the intersection of its two straight runs.

    Station means cut a corner (up to half a station, often over two vertices). Neighbouring corner vertices
    closer than ``group_m`` form one corner; a line is fitted to the stations of each straight run (the stations
    next to a corner are left out) and neighbouring lines are intersected. The corner group is replaced by the
    intersection (station index of the group's middle vertex).
    """
    keep = np.asarray(keep)
    pts = xy[keep].copy()
    if len(keep) < 3:
        return pts, keep
    vec = np.diff(pts, axis=0)
    ang = np.degrees(np.abs(np.arctan2(vec[:-1, 0] * vec[1:, 1] - vec[:-1, 1] * vec[1:, 0], np.einsum("ij,ij->i", vec[:-1], vec[1:]))))
    corner_pos = [int(k) + 1 for k in np.flatnonzero(ang > min_angle)]
    if not corner_pos:
        return pts, keep
    groups: list[list[int]] = [[corner_pos[0]]]
    for k in corner_pos[1:]:
        if float(np.hypot(*(pts[k] - pts[groups[-1][-1]]))) < group_m:
            groups[-1].append(k)
        else:
            groups.append([k])
    last = len(xy) - 1
    bounds = [0]
    for g in groups:
        bounds += [int(keep[g[0]]), int(keep[g[-1]])]
    bounds.append(last)
    lines = []
    for i in range(len(groups) + 1):  # run i lies between group i-1 and group i
        a0, b0 = bounds[2 * i], bounds[2 * i + 1]
        sel = xy[a0 + (1 if i > 0 else 0) : b0 - (1 if i < len(groups) else 0) + 1]
        if len(sel) < 3:
            lines.append(None)
            continue
        centre = sel.mean(axis=0)
        lines.append((centre, np.linalg.svd(sel - centre)[2][0]))
    drop: set[int] = set()
    for i, g in enumerate(groups):
        first, second = lines[i], lines[i + 1]
        if first is None or second is None:
            continue
        (c1, d1), (c2, d2) = first, second
        det = -d1[0] * d2[1] + d1[1] * d2[0]
        if abs(det) < 0.2:
            continue
        rhs = c2 - c1
        t = (-rhs[0] * d2[1] + rhs[1] * d2[0]) / det
        point = c1 + d1 * t
        mid = g[len(g) // 2]
        if float(np.hypot(*(point - pts[mid]))) < 1.5:
            pts[mid] = point
            drop.update(k for k in g if k != mid)
    mask = np.array([k not in drop for k in range(len(keep))])
    return pts[mask], keep[mask]


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    return ndimage.median_filter(values, size=window, mode="nearest") if window > 1 and len(values) >= window else values


def _cfg(config: dict | None, group: str) -> dict:
    cfg = config if config is not None else c.load_drone_config()
    return dict(cfg.get("site", {}).get(group, {}))


def _disc_median(sampler: DtmSampler, xy: np.ndarray, radius: float, quantile: float = 50.0, step: float = 0.0) -> np.ndarray:
    """Terrain height at ``xy`` as the median of samples in a disc (centre, half radius, full radius rings): smooth.
    With ``quantile`` below 50, a disc whose median lies more than ``step`` above that low quantile (a step, a TIN spike
    next to the ground) takes the low quantile: a fence stands on the low side; a plain slope keeps the median."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if radius <= 0.0:  # direct sampling (surface sampler of the final TIN)
        return np.asarray(sampler(xy), float).reshape(-1)
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    offsets = np.vstack([[0.0, 0.0], ring * radius * 0.5, ring * radius])
    pts = (xy[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
    values = np.asarray(sampler(pts), float).reshape(len(xy), len(offsets))
    values = np.where(np.isfinite(values), values, np.nan)
    with np.errstate(all="ignore"):
        out = np.nanmedian(values, axis=1)
        if quantile < 50.0:
            low = np.nanpercentile(values, quantile, axis=1)
            out = np.where(out - low > step, low, out)
    return out


#: Defaults of the newer ``site.wall`` keys (the yaml may lack them).
WALL_DEFAULTS: dict = {
    "view_thickness_m": 0.05,     # body behind a view face (one side seen): a face, not an invented thickness
    "crown_band_m": 0.10,         # crown = station points within max(this, crown_share * height) of the top
    "crown_share": 0.2,
    "face_min_share": 0.2,        # two faces: each side of the station holds at least this share of the face points ...
    "face_separation": 0.6,       # ... and the spread of each side stays below this share of the face distance
    "back_probe_m": [0.3, 0.6, 1.0],  # terrain probed this far beyond the outermost wall points on both sides
    "buried_slack_m": 0.15,       # ground within max(this, min(0.25 * height, 0.5 m)) of the top: the back is buried
    "min_classify_height_m": 0.3, # lower walls keep the plain cross-spread thickness
    "foot_cell_m": 0.3,           # flat wall-class cells (z spread < 0.1 m) that are the lowest around and lie at least ...
    "foot_rise_m": 0.5,           # ... this far below the wall rising next to them (within 3 cells) are ground at the foot
    "foot_share": 0.25,           # face points start this share of the height above the base (not the flat strip at the foot)
    "ground_classes": [c.GROUND, c.LOW_VEGETATION, c.ROAD, c.SEALED_TERRAIN, c.SIDEWALK, c.PATH],  # measured ground beside a wall
}


def _foot_strip(xyz: np.ndarray, cell: float, rise: float) -> np.ndarray:
    """Mask of wall-class points that are flat ground at a wall foot: their ``cell`` (XY grid) is flat (z spread below
    0.1 m, at least 3 points), lies within 0.1 m of the lowest wall point of the cells around it (3 cells each way) and a
    wall rises at least ``rise`` above it there; flat neighbour cells at the same level join such a strip (wide strips).
    A crown is flat too but has its face below it; a low wall has no rise."""
    out = np.zeros(len(xyz), dtype=bool)
    if len(xyz) < 3 or cell <= 0:
        return out
    keys = np.floor(xyz[:, :2] / cell).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    zmin = np.full(len(uniq), np.inf); zmax = np.full(len(uniq), -np.inf)
    np.minimum.at(zmin, inverse, xyz[:, 2]); np.maximum.at(zmax, inverse, xyz[:, 2])
    count = np.bincount(inverse, minlength=len(uniq))
    flat = (zmax - zmin < 0.1) & (count >= 3)
    if not flat.any():
        return out
    tree = cKDTree(uniq.astype(float))
    strip_cells = np.zeros(len(uniq), dtype=bool)
    for k in np.flatnonzero(flat):
        near = tree.query_ball_point(uniq[k].astype(float), 3.0 * np.sqrt(2.0) + 1e-6)
        strip_cells[k] = zmin[near].min() >= zmin[k] - 0.1 and zmax[near].max() >= zmin[k] + rise
    queue = list(np.flatnonzero(strip_cells))  # a wide strip: flat neighbour cells at the same level belong to it
    while queue:
        k = queue.pop()
        for j in tree.query_ball_point(uniq[k].astype(float), 1.5):
            if flat[j] and not strip_cells[j] and abs(zmin[j] - zmin[k]) < 0.1:
                strip_cells[j] = True
                queue.append(j)
    return strip_cells[inverse]


def _wall_settings(config: dict | None) -> dict:
    out = dict(WALL_DEFAULTS)
    out.update({k: v for k, v in _cfg(config, "wall").items() if v is not None})
    return out


def _station_normals(xy: np.ndarray) -> np.ndarray:
    tangent = np.gradient(np.asarray(xy, float), axis=0) if len(xy) >= 2 else np.array([[1.0, 0.0]])
    tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-12)[:, None]
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])


def _classify_station(cross: np.ndarray, z: np.ndarray, top: float, base: float, side_z: tuple[float, float],
                      cfg: dict) -> tuple[str, float, float, float, int]:
    """``(kind, thickness, centre offset, face offset, back side)`` of one wall station (offsets along the normal).

    kind ``measured``: two faces (thickness = face distance); ``crown``: free above the ground on both sides
    (thickness = crown width, else the cross spread); ``view``: one face, the ground on one side reaches the top (back = that side, +1 / -1);
    ``unknown``: too low / too few points (the plain cross spread is used)."""
    spread_lo, spread_hi = np.percentile(cross, [1.0, 99.0])
    plain = (float(spread_hi - spread_lo), float(0.5 * (spread_lo + spread_hi)))
    height = top - base
    lo_z, hi_z = side_z  # terrain on the - / + side (highest of the probes)
    back = 0
    if np.isfinite(lo_z) and np.isfinite(hi_z) and abs(hi_z - lo_z) > 0.05:
        back = 1 if hi_z > lo_z else -1
    if height < float(cfg["min_classify_height_m"]) or len(cross) < 6:
        return "unknown", *plain, plain[1], back
    band = max(float(cfg["crown_band_m"]), float(cfg["crown_share"]) * height)
    # face points between the crown band and the foot strip (flat ground at the foot is often labelled wall too)
    crown, face = cross[z >= top - band], cross[(z < top - band) & (z > base + float(cfg["foot_share"]) * height)]
    if len(face) >= 6:  # two faces: the face points split into two tight groups
        mid = 0.5 * float(np.percentile(face, 10) + np.percentile(face, 90))
        left, right = face[face < mid], face[face >= mid]
        if min(len(left), len(right)) >= float(cfg["face_min_share"]) * len(face):
            sep = float(np.median(right) - np.median(left))
            spread = max(float(np.ptp(np.percentile(left, [10, 90]))), float(np.ptp(np.percentile(right, [10, 90]))))
            if sep > 0.05 and spread < float(cfg["face_separation"]) * sep:
                centre = 0.5 * float(np.median(left) + np.median(right))
                if len(crown) >= 5:  # face medians sit inside a rough face: the crown edges give the full width
                    c_lo, c_hi = np.percentile(crown, [1.0, 99.0])
                    if c_hi - c_lo > sep:
                        sep, centre = float(c_hi - c_lo), float(0.5 * (c_lo + c_hi))
                return "measured", sep, centre, float(np.median(face)), back
    slack = max(float(cfg["buried_slack_m"]), min(0.25 * height, 0.5))
    buried = [np.isfinite(v) and v >= top - slack for v in (lo_z, hi_z)]
    if not any(buried):  # free above the ground on both sides: the crown edges are visible edges
        if len(crown) >= 5:
            c_lo, c_hi = np.percentile(crown, [1.0, 99.0])
            centre = 0.5 * float(np.sum(np.percentile(crown, [5.0, 95.0])))  # steadier than the outermost points
            return "crown", float(c_hi - c_lo), centre, float(np.median(face)) if len(face) else plain[1], back
        return "crown", *plain, plain[1], back
    if buried[0] and buried[1]:
        return "unknown", *plain, plain[1], back
    back = 1 if buried[1] else -1
    face_offset = float(np.median(face)) if len(face) >= 3 else float(spread_lo if back > 0 else spread_hi)
    return "view", *plain, face_offset, back


def site_wall_features(ps: c.PointSet, dtm_sampler: DtmSampler | None, *, config: dict | None = None) -> list[SiteWallFeature]:
    """Trace class-72 points into wall axes (polylines, corners kept) with thickness, base and top per vertex.

    Per station the cloud decides (:func:`_classify_station`): thickness measured where the back of the wall is seen,
    otherwise only the view face is modelled (thin body behind the face, ``thickness_source="view_face"``). The wall
    is one or the other by majority of its stations. The base is the lowest of the terrain on the axis, the terrain
    just beyond the wall on both sides (the low side is the wall foot) and the low station points; the top an upper
    percentile of the station points; both median-smoothed. ``base_z`` / ``top_z`` stay scalar summaries (median base,
    p95 top). Without a terrain sampler the plain cross spread gives the thickness (no side is known).
    """
    cfg = _wall_settings(config)
    xyz = np.asarray(ps.xyz, float)[np.asarray(ps.classes) == c.SITE_WALL]
    ground_pts = np.asarray(ps.xyz, float)[np.isin(np.asarray(ps.classes), np.asarray(cfg["ground_classes"], dtype=np.asarray(ps.classes).dtype))] if len(xyz) else np.zeros((0, 3))
    strip = _foot_strip(xyz, float(cfg["foot_cell_m"]), float(cfg["foot_rise_m"]))
    if strip.any():  # ground at the wall foot labelled as wall: no wall (it widens the trace), but ground beside it
        ground_pts = np.vstack([ground_pts, xyz[strip]])
        xyz = xyz[~strip]
    ground_tree = cKDTree(ground_pts[:, :2]) if len(ground_pts) else None

    def side_ground(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(measured, model)`` ground beside the wall: median of the ground points within 0.3 m (NaN where fewer than
        3) and the terrain sampler. A terrain model may smooth a terrace / the ground behind a retaining wall away and
        runs as a ramp across the wall; the points do not."""
        measured = np.full(len(xy), np.nan)
        if ground_tree is not None:
            for k, near in enumerate(ground_tree.query_ball_point(xy, 0.3)):
                if len(near) >= 3:
                    measured[k] = float(np.median(ground_pts[near, 2]))
        return measured, _disc_median(dtm_sampler, xy, 0.0)

    def side_level(samples: list[tuple[np.ndarray, np.ndarray]], highest: bool) -> np.ndarray:
        """Per station the highest (lowest) measured ground of the probes; the terrain model only where none is measured."""
        measured = np.stack([m for m, _ in samples], axis=1)
        model = np.stack([t for _, t in samples], axis=1)
        pick = np.nanmax if highest else np.nanmin
        with warnings.catch_warnings():  # all-NaN rows (nothing measured) take the model below
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.where(np.isfinite(measured).any(axis=1), pick(measured, axis=1), pick(model, axis=1) if highest else model[:, 0])

    window = int(cfg.get("smooth_window", 5))
    min_thickness = float(cfg.get("min_thickness_m", 0.1))
    probes = np.asarray(cfg["back_probe_m"], float)
    output: list[SiteWallFeature] = []
    for trace in _trace(xyz, eps=float(cfg.get("eps_m", 0.75)), step=float(cfg.get("step_m", 0.4)),
                        branch_offset=float(cfg.get("branch_offset_m", 0.8)), min_points=int(cfg.get("min_points", 4)),
                        min_station=int(cfg.get("min_station_points", 3))):
        all_idx = np.concatenate(trace.members)
        pts = xyz[all_idx]
        top_st = _smooth(np.array([np.percentile(xyz[m, 2], float(cfg.get("top_percentile", 95.0))) for m in trace.members]), window)
        low_st = np.array([np.percentile(xyz[m, 2], 5.0) for m in trace.members])
        base_st = low_st
        normals = _station_normals(trace.xy)
        cross_st = [(xyz[m, :2] - trace.xy[k]) @ normals[k] for k, m in enumerate(trace.members)]
        kinds: list[str] = []
        side_lo = side_hi = np.full(len(trace.xy), np.nan)
        if dtm_sampler is not None:
            terrain = _disc_median(dtm_sampler, trace.xy, float(cfg.get("terrain_radius_m", 0.5)))
            lo_edge = np.array([np.percentile(cr, 1.0) for cr in cross_st])
            hi_edge = np.array([np.percentile(cr, 99.0) for cr in cross_st])
            probe_lo = [side_ground(trace.xy + normals * (lo_edge - d)[:, None]) for d in probes]
            probe_hi = [side_ground(trace.xy + normals * (hi_edge + d)[:, None]) for d in probes]
            side_lo, side_hi = side_level(probe_lo, True), side_level(probe_hi, True)
            foot = np.fmin(side_level(probe_lo, False), side_level(probe_hi, False))
            base_st = np.where(np.isfinite(terrain), terrain, low_st)
            base_st = np.fmin(np.fmin(base_st, foot), low_st)  # the wall reaches down to the ground on its low side
            stations = [_classify_station(cross_st[k], xyz[m, 2], float(top_st[k]), float(base_st[k]), (side_lo[k], side_hi[k]), cfg)
                        for k, m in enumerate(trace.members)]
            kinds = [s[0] for s in stations]
        base_st = np.minimum(_smooth(base_st, window), top_st - 0.01)
        n_view, n_measured = kinds.count("view"), kinds.count("measured") + kinds.count("crown")
        source = "view_face" if n_view > 0 and n_view >= n_measured else "measured"
        if kinds and source == "view_face":
            back = 1 if sum(s[4] for s in stations if s[0] == "view") >= 0 else -1
            view_t = float(cfg["view_thickness_m"])
            offset = np.array([s[3] for s in stations]) + back * view_t / 2.0
            thickness = view_t
        elif kinds and n_measured:
            offset = np.array([s[2] for s in stations])
            faces = [s[1] for s in stations if s[0] == "measured"]
            if len(faces) * 2 >= n_measured:
                thickness = float(np.median(faces))
            else:  # crown widths pooled over the stations (one station holds too few points for its outer percentiles)
                band = lambda k: max(float(cfg["crown_band_m"]), float(cfg["crown_share"]) * float(top_st[k] - base_st[k]))
                dev = np.concatenate([cross_st[k][xyz[m, 2] >= top_st[k] - band(k)] - stations[k][2]
                                      for k, m in enumerate(trace.members) if stations[k][0] == "crown"])
                thickness = float(np.percentile(dev, 99.0) - np.percentile(dev, 1.0)) if len(dev) >= 10 else \
                    float(np.median([s[1] for s in stations if s[0] == "crown"]))
            thickness = max(min_thickness, thickness)
            if float(np.median(np.abs(offset))) < max(0.03, 0.1 * thickness):
                offset = np.zeros(len(offset))  # the station means already lie in the middle (points on both sides)
        else:
            offset = np.zeros(len(trace.xy))
            thickness = None
        if len(offset) >= 3:  # the face / centre offset varies slowly along a wall; single stations are noisy
            offset = ndimage.uniform_filter1d(_smooth(offset, 2 * window + 1), size=min(window, len(offset)), mode="nearest")
        station_xy = trace.xy + normals * offset[:, None]
        tol = float(cfg.get("dp_m", 0.02))
        keep = np.union1d(_dp_indices(np.column_stack([station_xy, np.zeros(len(station_xy))]), tol),
                          np.union1d(_dp_indices(np.column_stack([station_xy, top_st]), 0.05),
                                     _dp_indices(np.column_stack([station_xy, base_st]), 0.05)))
        axis, keep = _snap_corners(station_xy, keep)
        if thickness is None:  # no terrain: the plain cross spread about the traced axis (unchanged behaviour)
            line = LineString(axis)
            loc = shapely.line_locate_point(line, shapely.points(pts[:, :2]))
            on = shapely.get_coordinates(shapely.line_interpolate_point(line, loc))
            dirs = _tangents(line, loc)
            cross = np.einsum("ij,ij->i", pts[:, :2] - on, np.column_stack([-dirs[:, 1], dirs[:, 0]]))
            thickness = max(min_thickness, float(np.percentile(cross, 99) - np.percentile(cross, 1)))
        base = float(np.median(base_st))
        top = float(np.percentile(pts[:, 2], float(cfg.get("top_percentile", 95.0))))
        cum_axis = np.r_[0.0, np.cumsum(np.hypot(*np.diff(axis, axis=0).T))]
        top_axis, base_axis = top_st[keep], base_st[keep]
        ground_sides = {}  # measured ground beside the wall per axis vertex: left / right of the axis direction
        if np.isfinite(side_lo).any() or np.isfinite(side_hi).any():
            ground_sides = {"ground_left_z": [round(float(v), 3) if np.isfinite(v) else None for v in side_hi[keep]],
                            "ground_right_z": [round(float(v), 3) if np.isfinite(v) else None for v in side_lo[keep]]}
        status, reason = ("ok", "") if top > base + 0.05 else ("rejected", "top is not above terrain")
        evidence = c.Evidence(points=len(pts), notes={"top_variation_m": round(float(np.ptp(top_st)), 3),
                                                      "base_variation_m": round(float(np.ptp(base_st)), 3),
                                                      "length_m": round(float(cum_axis[-1]), 3),
                                                      "stations": {k: kinds.count(k) for k in ("measured", "crown", "view", "unknown")},
                                                      **ground_sides})
        output.append(SiteWallFeature(len(output), axis, thickness, base, top, evidence, status, reason, top_axis, base_axis, source))
    return output


def _tangents(line: LineString, dist: np.ndarray, delta: float = 0.1) -> np.ndarray:
    total = line.length
    lo = np.clip(np.asarray(dist, float) - delta, 0.0, total)
    hi = np.clip(np.asarray(dist, float) + delta, 0.0, total)
    a = shapely.get_coordinates(shapely.line_interpolate_point(line, lo))
    b = shapely.get_coordinates(shapely.line_interpolate_point(line, hi))
    v = b - a
    return v / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-12)[:, None]


@dataclass
class _FenceTrace:
    axis: np.ndarray        # (M,3) top edge
    bottom: np.ndarray      # (M,)
    points: int
    stations: int


def _end_direction(axis: np.ndarray, at_end: bool, reach: float = 0.5) -> np.ndarray:
    """Outward unit direction of a polyline end (from the vertex about ``reach`` m back to the end)."""
    xy = axis[:, :2][::-1] if not at_end else axis[:, :2]
    end = xy[-1]
    back = xy[0]
    for p in xy[::-1]:
        if float(np.hypot(*(end - p))) >= reach:
            back = p
            break
    v = end - back
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def _length(part: _FenceTrace) -> float:
    return float(np.hypot(*np.diff(part.axis[:, :2], axis=0).T).sum())


def _run_height(part: _FenceTrace, percentile: float = 75.0) -> float:
    """Robust height of a fence run: an upper percentile of top - bottom (sparse stations underestimate the top)."""
    return float(np.percentile(part.axis[:, 2] - part.bottom, percentile))


def _merge_fences(parts: list[_FenceTrace], *, gap_m: float, angle_deg: float, height_diff_m: float,
                  gap_ok: Callable[..., bool] | None = None, max_gap_m: float | None = None,
                  short_m: float = 0.0, stats: dict | None = None, ground: DtmSampler | None = None) -> list[_FenceTrace]:
    """Join collinear fence fragments: end gap < ``gap_m``, directions within ``angle_deg``, similar height.

    ``gap_ok(end_a, end_b, gap, aligned)`` (optional) decides about every candidate gap up to ``max_gap_m`` (default
    ``gap_m``): it keeps real gates / passages open and bridges stretches hidden behind vehicles or vegetation;
    ``aligned`` tells that both ends point straight at each other (within ``angle_deg``). With ``ground`` (terrain
    sampler) a bridged gap gets a vertex about every metre: bottom on the terrain, top at the height above ground of
    the two ends (the fence goes on at the same height). Fragments shorter
    than ``short_m`` skip the height test (their few stations do not give a reliable height). ``stats`` counts
    ``joined`` and ``bridged`` (joins across a gap of at least ``gap_m``).
    """
    parts = list(parts)
    reach = max(float(gap_m), float(max_gap_m or 0.0))
    while True:
        best = None
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                hi, hj = _run_height(parts[i]), _run_height(parts[j])
                short = min(_length(parts[i]), _length(parts[j])) < short_m
                if abs(hi - hj) >= height_diff_m and not short:
                    continue
                for ei in (False, True):
                    for ej in (False, True):
                        pi = parts[i].axis[-1 if ei else 0, :2]
                        pj = parts[j].axis[-1 if ej else 0, :2]
                        gap = float(np.hypot(*(pi - pj)))
                        if gap >= reach:
                            continue
                        if gap_ok is None and gap >= gap_m:
                            continue
                        di, dj = _end_direction(parts[i].axis, ei), _end_direction(parts[j].axis, ej)
                        # run directions over the last metres: a hooked end (noise at the last station) does not decide
                        ri = _end_direction(parts[i].axis, ei, reach=min(3.0, _length(parts[i])))
                        rj = _end_direction(parts[j].axis, ej, reach=min(3.0, _length(parts[j])))
                        if _angle(di, -dj) >= angle_deg and _angle(ri, -rj) >= angle_deg:
                            continue
                        if gap > 0.1 and _angle(di, (pj - pi) / gap) >= 2 * angle_deg and _angle(ri, (pj - pi) / gap) >= 2 * angle_deg:
                            continue
                        aligned = False
                        if gap > 0.1:  # one straight line through both ends, judged on the runs long enough to give a direction
                            ends = [(ri, pi, pj, parts[i]), (rj, pj, pi, parts[j])]  # (outward run direction, end, other end)
                            ends = [e for e in ends if _length(e[3]) >= short_m] or ends
                            aligned = all(_angle(r, (other - end) / gap) < angle_deg and abs(float(r[0] * (other - end)[1] - r[1] * (other - end)[0])) <= max(0.3, 0.1 * gap)
                                          for r, end, other, _part in ends)
                        if gap_ok is not None and gap > 0.05 and not gap_ok(pi, pj, gap, aligned):
                            continue
                        if best is None or gap < best[0]:
                            best = (gap, i, j, ei, ej)
        if best is None:
            return parts
        _gap, i, j, ei, ej = best
        if stats is not None:
            stats["joined"] = stats.get("joined", 0) + 1
            if _gap >= gap_m:
                stats["bridged"] = stats.get("bridged", 0) + 1
        a, b = parts[i], parts[j]
        a_axis, a_bot = (a.axis, a.bottom) if ei else (a.axis[::-1], a.bottom[::-1])
        b_axis, b_bot = (b.axis, b.bottom) if not ej else (b.axis[::-1], b.bottom[::-1])
        if ground is not None and _gap >= gap_m:  # the bridged stretch follows the terrain at the height of its ends
            n = max(int(np.ceil(_gap / 1.0)), 2)
            u = (np.arange(1, n) / n)[:, None]
            xy = a_axis[-1, :2] * (1 - u) + b_axis[0, :2] * u
            bottom = np.asarray(ground(xy), float).reshape(-1)
            ends = np.array([a_axis[-1, 2] - a_bot[-1], b_axis[0, 2] - b_bot[0]])
            rise = ends[0] * (1 - u[:, 0]) + ends[1] * u[:, 0]
            line_bottom = a_bot[-1] * (1 - u[:, 0]) + b_bot[0] * u[:, 0]
            bottom = np.where(np.isfinite(bottom), bottom, line_bottom)
            a_axis = np.vstack([a_axis, np.column_stack([xy, bottom + rise])])
            a_bot = np.concatenate([a_bot, bottom])
        merged = _FenceTrace(np.vstack([a_axis, b_axis]), np.concatenate([a_bot, b_bot]), a.points + b.points, a.stations + b.stations)
        parts = [p for k, p in enumerate(parts) if k not in (i, j)] + [merged]


def fence_settings(config: dict | None) -> dict:
    """``site.fence`` merged over :data:``FENCE_DEFAULTS`` (the yaml may lack the newer keys)."""
    out = dict(FENCE_DEFAULTS)
    out.update({k: v for k, v in _cfg(config, "fence").items() if v is not None})
    return out


#: Defaults of ``site.fence`` (config/drone_outdoor.yaml); the continuity keys are read defensively.
FENCE_DEFAULTS: dict = {
    "eps_m": 0.3, "step_m": 0.25, "min_points": 4, "min_station_points": 2, "branch_offset_m": 0.3,
    "top_percentile": 95.0, "smooth_window": 5, "dp_m": 0.02, "thickness_m": 0.04, "min_height_m": 0.2,
    "min_length_m": 0.5, "bottom_percentile": 3.0, "bottom_smooth_window": 9, "bottom_dp_m": 0.03,
    "ground_snap_m": 0.15, "terrain_radius_m": 0.7,
    "terrain_quantile": 10.0,      # fence ground = the terrain median in the disc, but the low quantile ...
    "terrain_step_m": 0.15,        # ... where the median lies more than this above it (a step / a TIN spike next to the ground)
    "merge_gap_m": 2.0,            # collinear fragments with an end gap below this are one fence (gates / passages excepted)
    "merge_angle_deg": 15.0, "merge_height_diff_m": 0.5,
    "duplicate_offset_m": 0.5,     # a part running alongside a longer fence within this ...
    "duplicate_share": 0.7,        # ... for at least this share of its length is a duplicate trace and is dropped
    "short_fragment_m": 3.0,       # shorter fragments join a collinear neighbour regardless of their (unreliable) height
    "raised_min_length_m": 2.0,    # a fence high above the terrain (roof, structure) needs this length ...
    "raised_min_points": 60,       # ... and this many points, otherwise it is a stray fragment
    # continuity: a fence stands on the ground unless something carries it
    "bottom_to_terrain": True,     # the bottom edge follows the terrain where nothing (wall, building, roof) carries the fence
    "support_classes": [c.SITE_WALL, c.BUILDING, c.DOOR, c.WINDOW, c.ROOF_INCLINED, c.ROOF_FLAT],
    "support_radius_m": 0.3,       # support points within this XY distance of a station ...
    "support_min_points": 5,       # ... at least this many between terrain and the fence bottom: fence on a wall / plinth
    "max_drop_m": 1.2,             # a fence bottom higher than this above the terrain keeps its own bottom (dock, roof edge)
    "uniform_height": True,        # one height per fence run (dips of sparse stations are filled)
    "height_percentile": 75.0,     # run height = this percentile of top - bottom
    "height_tolerance_m": 0.25,    # stations within this of the run height take it
    "min_step_length_m": 2.0,      # a higher stretch at least this long is a real height step and stays
    "bridge_occluded_m": 6.0,      # longer gaps are bridged when vehicles / vegetation / material hide the fence there
    "bridge_collinear_m": 10.0,    # gaps up to this are bridged when both ends point straight at each other at a similar
                                   # height and nothing (building, wall) stands in the gap: the fence goes on, only the
                                   # cloud misses it (thin wire / mesh); gates on pavement stay open
    "obstacle_classes": [c.BUILDING, c.SITE_WALL, c.DOOR, c.WINDOW, c.ROOF_INCLINED, c.ROOF_FLAT],
    "bridge_min_cover": 0.5,       # share of the gap stations with occluder points (at least 0.5 m above the terrain) ...
    "occluder_radius_m": 1.2,      # ... within this distance (a van parked in front hides the fence from oblique views)
    "occluder_classes": [91, 151, 180, c.LOW_VEGETATION, c.MEDIUM_VEGETATION, c.TREE, c.SHRUB],
    "passage_classes": [c.ROAD, c.SEALED_TERRAIN, c.SIDEWALK, c.ROAD_MARKING, c.PATH],
    "passage_share": 0.5,          # a gap on pavement (the fence ends are not) is a gate / passage and stays open
}


def _support_mask(xy: np.ndarray, terrain: np.ndarray, low: np.ndarray, tree: cKDTree | None, support_z: np.ndarray,
                  radius: float, min_points: int) -> np.ndarray:
    """Stations whose fence is carried by a wall / building / roof: support points between terrain and the fence bottom."""
    out = np.zeros(len(xy), dtype=bool)
    if tree is None:
        return out
    for k, neighbours in enumerate(tree.query_ball_point(xy, radius)):
        if len(neighbours) < min_points or not np.isfinite(terrain[k]):
            continue
        z = support_z[neighbours]
        out[k] = int(((z > terrain[k] + 0.1) & (z < low[k] + 0.1)).sum()) >= min_points
    return out


def _unify_height(axis: np.ndarray, bottom: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    """One height per run: tops of sparse stations below the run height are raised, short peaks lowered."""
    height = axis[:, 2] - bottom
    if len(height) < 2:
        return axis, 0
    run = float(np.percentile(height, float(cfg["height_percentile"])))
    tol = float(cfg["height_tolerance_m"])
    target = height.copy()
    target[height < run - tol] = run
    target[np.abs(height - run) <= tol] = run
    high = height > run + tol
    if high.any():
        seg = np.hypot(*np.diff(axis[:, :2], axis=0).T)
        start = None
        for k in range(len(high) + 1):
            if k < len(high) and high[k]:
                start = k if start is None else start
                continue
            if start is not None:
                stop = k - 1
                length = float(seg[max(start - 1, 0):min(stop + 1, len(seg))].sum())
                if length < float(cfg["min_step_length_m"]):
                    target[start:stop + 1] = run
                start = None
    changed = int(np.count_nonzero(np.abs(target - height) > 1e-6))
    out = axis.copy()
    out[:, 2] = bottom + target
    return out, changed


def fence_features(ps: c.PointSet, dtm_sampler: DtmSampler | None, *, config: dict | None = None,
                   report: dict | None = None) -> list[FenceFeature]:
    """Trace class-77 points into fences: top edge (upper percentile) and bottom edge per station.

    Bottom edge: a fence stands on the ground. The bottom is the smooth terrain (disc median of the DTM / the final
    TIN) unless something carries the fence: support points (``support_classes``: wall, building, roof) between the
    terrain and the lowest fence points, or a lower envelope more than ``max_drop_m`` above the terrain (dock, roof
    edge); there the lower envelope of the station points (p3 of z, smoothed) stays. So a fence whose lower part is
    hidden behind parked vans or grass gets no hole at the bottom. Top: upper percentile per station, smoothed; with
    ``uniform_height`` every run keeps one height (sparse stations no longer dip). Collinear fragments are merged up to
    ``merge_gap_m``, up to ``bridge_occluded_m`` where vehicles / vegetation / material hide the gap, and up to
    ``bridge_collinear_m`` where both ends point straight at each other and nothing stands in the gap (the bridged
    stretch follows the terrain at the height of the ends); a gap on
    pavement whose ends are not on pavement is a gate / passage and stays open. ``report`` receives ``traced``,
    ``merged``, ``bridged``, ``passages``, ``bottom_on_terrain_share`` and ``height_unified_vertices``.
    """
    cfg = fence_settings(config)
    xyz_all = np.asarray(ps.xyz, float)
    classes = np.asarray(ps.classes)
    xyz = xyz_all[classes == c.FENCE]
    window = int(cfg.get("smooth_window", 5))
    bwindow = int(cfg.get("bottom_smooth_window", 9))
    snap = float(cfg.get("ground_snap_m", 0.15))
    min_h = float(cfg.get("min_height_m", 0.2))
    to_terrain = bool(cfg.get("bottom_to_terrain", True))
    support_tree, support_z = None, np.zeros(0)
    if to_terrain:
        support = xyz_all[np.isin(classes, np.asarray(cfg["support_classes"], dtype=classes.dtype))]
        if len(support):
            support_tree, support_z = cKDTree(support[:, :2]), support[:, 2]
    stations_total = stations_ground = 0
    parts: list[_FenceTrace] = []
    for trace in _trace(xyz, eps=float(cfg.get("eps_m", 0.3)), step=float(cfg.get("step_m", 0.25)),
                        branch_offset=float(cfg.get("branch_offset_m", 0.3)), min_points=int(cfg.get("min_points", 4)),
                        min_station=int(cfg.get("min_station_points", 2))):
        top = _smooth(np.array([np.percentile(xyz[m, 2], float(cfg.get("top_percentile", 95.0))) for m in trace.members]), window)
        low = _smooth(np.array([np.percentile(xyz[m, 2], float(cfg.get("bottom_percentile", 3.0))) for m in trace.members]), bwindow)
        bottom = low.copy()
        if dtm_sampler is not None:
            terrain = _disc_median(dtm_sampler, trace.xy, float(cfg.get("terrain_radius_m", 0.5)), float(cfg.get("terrain_quantile", 50.0)), float(cfg.get("terrain_step_m", 0.0)))
            finite = np.isfinite(terrain)
            on_ground = finite & (np.abs(terrain - low) <= snap)
            if to_terrain:
                drop = low - terrain
                carried = _support_mask(trace.xy, terrain, low, support_tree, support_z, float(cfg["support_radius_m"]),
                                        int(cfg["support_min_points"]))
                on_ground = finite & ((drop <= snap) | (~carried & (drop <= float(cfg["max_drop_m"]))))
            if len(on_ground) >= bwindow > 1:  # majority vote (mirrored ends): sparse stations follow their neighbours
                on_ground = ndimage.median_filter(on_ground.astype(int), size=bwindow, mode="mirror") > 0
            bottom = np.where(on_ground & finite, terrain, low)
            stations_total += len(bottom)
            stations_ground += int((on_ground & finite).sum())
        bottom = _smooth(bottom, bwindow)
        top = np.maximum(top, bottom)
        tol = float(cfg.get("dp_m", 0.02))
        keep = np.union1d(_dp_indices(np.column_stack([trace.xy, top]), tol),
                          _dp_indices(np.column_stack([trace.xy, bottom]), float(cfg.get("bottom_dp_m", 0.03))))
        axis_xy, keep = _snap_corners(trace.xy, keep)
        parts.append(_FenceTrace(np.column_stack([axis_xy, top[keep]]), bottom[keep],
                                 int(sum(len(m) for m in trace.members)), int(len(top))))
    traced = len(parts)
    counters = {"joined": 0, "bridged": 0, "passages": 0, "collinear": 0}
    gap_ok = _gap_rule(xyz_all, classes, dtm_sampler, cfg, counters) if dtm_sampler is not None else None
    merge_args = dict(gap_m=float(cfg.get("merge_gap_m", 2.0)), angle_deg=float(cfg.get("merge_angle_deg", 15.0)),
                      height_diff_m=float(cfg.get("merge_height_diff_m", 0.5)), gap_ok=gap_ok,
                      max_gap_m=max(float(cfg.get("bridge_occluded_m", 0.0) or 0.0), float(cfg.get("bridge_collinear_m", 0.0) or 0.0)),
                      short_m=float(cfg.get("short_fragment_m", 0.0) or 0.0), stats=counters,
                      ground=(lambda xy: _disc_median(dtm_sampler, xy, float(cfg.get("terrain_radius_m", 0.5)), float(cfg.get("terrain_quantile", 50.0)),
                                                       float(cfg.get("terrain_step_m", 0.0)))) if dtm_sampler is not None else None)
    parts = _merge_fences(parts, **merge_args)
    duplicates = 0
    if float(cfg.get("duplicate_offset_m", 0.0) or 0.0) > 0:   # parallel traces of one fence: the longer one stays
        parts, duplicates = _drop_duplicate_fences(parts, float(cfg["duplicate_offset_m"]), float(cfg.get("duplicate_share", 0.7)))
        if duplicates:
            parts = _merge_fences(parts, **merge_args)
    unified = 0
    output: list[FenceFeature] = []
    for part in parts:
        axis, bottom = part.axis, part.bottom
        if bool(cfg.get("uniform_height", True)):
            axis, changed = _unify_height(axis, bottom, cfg)
            unified += changed
        height = float(np.median(axis[:, 2] - bottom))
        bottom = np.minimum(bottom, axis[:, 2] - 0.2)  # a fence is at least 0.2 m tall
        length = float(np.hypot(*np.diff(axis[:, :2], axis=0).T).sum())
        status, reason = ("ok", "") if height > min_h else ("rejected", "height is not above terrain")
        if status == "ok" and length < float(cfg.get("min_length_m", 0.5)):
            status, reason = "rejected", f"fence length {length:.2f} m below {float(cfg.get('min_length_m', 0.5)):.2f} m"
        if status == "ok" and dtm_sampler is not None and float(cfg.get("raised_min_length_m", 0.0) or 0.0) > 0:
            # a short, sparse fragment high above the terrain (on a roof, over a building) is noise, not a railing
            with np.errstate(all="ignore"):
                lift = float(np.nanmedian(bottom - np.asarray(dtm_sampler(axis[:, :2]), float).reshape(-1))) if len(axis) else np.nan
            raised = not np.isfinite(lift) or lift > float(cfg["max_drop_m"])
            if raised and (length < float(cfg["raised_min_length_m"]) or part.points < int(cfg.get("raised_min_points", 60))):
                status, reason = "rejected", "short fence fragment on a roof / structure"
        output.append(FenceFeature(len(output), axis, height, c.Evidence(points=part.points, notes={"stations": part.stations}), status, reason, bottom))
    if report is not None:
        report.update(traced=traced, merged=len(parts), joined=counters["joined"], bridged=counters["bridged"], passages=counters["passages"], duplicates=duplicates,
                      collinear_gaps_ok=counters["collinear"],
                      bottom_on_terrain_share=round(stations_ground / stations_total, 3) if stations_total else None,
                      height_unified_vertices=unified)
    return output


def _drop_duplicate_fences(parts: list[_FenceTrace], offset: float, share: float) -> tuple[list[_FenceTrace], int]:
    """Drop fence parts that run alongside a longer part (at least ``share`` of their length within ``offset``)."""
    def length(part: _FenceTrace) -> float:
        return float(np.hypot(*np.diff(part.axis[:, :2], axis=0).T).sum())

    order = sorted(parts, key=length, reverse=True)
    kept: list[_FenceTrace] = []
    lines: list[LineString] = []
    dropped = 0
    for part in order:
        line = LineString(part.axis[:, :2])
        if lines and line.length > 0:
            stations = shapely.line_interpolate_point(line, np.linspace(0.0, line.length, max(int(line.length / 0.25), 2)))
            near = np.zeros(len(stations), dtype=bool)
            for other in lines:
                near |= shapely.distance(stations, other) <= offset
            if near.mean() >= share:
                dropped += 1
                continue
        kept.append(part)
        lines.append(line)
    return kept, dropped


def _gap_rule(xyz: np.ndarray, classes: np.ndarray, sampler: DtmSampler, cfg: dict, counters: dict):
    """``gap_ok(end_a, end_b, gap)`` for :func:``_merge_fences``: passages stay open, hidden stretches are bridged."""
    occluders = xyz[np.isin(classes, np.asarray(cfg["occluder_classes"], dtype=classes.dtype))]
    occ_tree = cKDTree(occluders[:, :2]) if len(occluders) else None
    ground_like = ~np.isin(classes, np.asarray([c.FENCE, *cfg["occluder_classes"]], dtype=classes.dtype))
    ground_pts = xyz[ground_like]
    ground_tree = cKDTree(ground_pts[:, :2]) if len(ground_pts) else None
    paved = np.isin(classes[ground_like], np.asarray(cfg["passage_classes"], dtype=classes.dtype))
    merge_gap = float(cfg.get("merge_gap_m", 2.0))
    bridge = float(cfg.get("bridge_occluded_m", 0.0) or 0.0)
    collinear = float(cfg.get("bridge_collinear_m", 0.0) or 0.0)
    obstacles = xyz[np.isin(classes, np.asarray(cfg.get("obstacle_classes", ()), dtype=classes.dtype))]
    obstacle_tree = cKDTree(obstacles[:, :2]) if len(obstacles) else None

    def blocked(inner: np.ndarray) -> bool:
        """A building / wall standing in the gap (points at least 0.5 m above the terrain within 0.3 m of the line)."""
        if obstacle_tree is None:
            return False
        terrain = np.asarray(sampler(inner), float).reshape(-1)
        for k, neighbours in enumerate(obstacle_tree.query_ball_point(inner, 0.3)):
            if len(neighbours) >= 3 and int((obstacles[neighbours, 2] > (terrain[k] if np.isfinite(terrain[k]) else -np.inf) + 0.5).sum()) >= 3:
                return True
        return False

    def paved_share(points_xy: np.ndarray) -> float:
        if ground_tree is None or not len(points_xy):
            return 0.0
        terrain = np.asarray(sampler(points_xy), float).reshape(-1)
        hits = total = 0
        for k, neighbours in enumerate(ground_tree.query_ball_point(points_xy, 0.25)):
            if not neighbours:
                continue
            neighbours = np.asarray(neighbours)
            if np.isfinite(terrain[k]):
                neighbours = neighbours[ground_pts[neighbours, 2] < terrain[k] + 0.3]
            total += len(neighbours)
            hits += int(paved[neighbours].sum())
        return hits / total if total else 0.0

    memo: dict = {}

    def gap_ok(a: np.ndarray, b: np.ndarray, gap: float, aligned: bool = False) -> bool:
        key = (tuple(sorted((tuple(np.round(np.asarray(a, float), 3)), tuple(np.round(np.asarray(b, float), 3))))), bool(aligned))
        if key not in memo:
            memo[key] = decide(np.asarray(a, float), np.asarray(b, float), gap, bool(aligned))
        return memo[key]

    def decide(a: np.ndarray, b: np.ndarray, gap: float, aligned: bool) -> bool:
        u = (b - a) / max(gap, 1e-9)
        inner = a + np.outer(np.linspace(0.15, 0.85, max(int(gap / 0.25), 3)), b - a)
        ends = np.vstack([a - u * s for s in (0.3, 0.6, 0.9)] + [b + u * s for s in (0.3, 0.6, 0.9)])
        paved_gap = paved_share(inner) >= float(cfg["passage_share"])
        if paved_gap and paved_share(ends) < float(cfg["passage_share"]):
            counters["passages"] = counters.get("passages", 0) + 1
            return False
        if gap < merge_gap:
            return True
        if gap < bridge and occ_tree is not None:
            terrain = np.asarray(sampler(inner), float).reshape(-1)
            radius = float(cfg.get("occluder_radius_m", 1.2))
            covered = np.array([int((occluders[n, 2] > (t if np.isfinite(t) else -np.inf) + 0.5).sum()) >= 3 if n else False
                                for n, t in zip(occ_tree.query_ball_point(inner, radius), terrain)])
            if covered.mean() >= float(cfg["bridge_min_cover"]):
                return True
        # A paved gap (driveway, path, road) is never closed on alignment alone, even when the fence ends stand on pavement too.
        if aligned and gap < collinear and not paved_gap and not blocked(inner):
            counters["collinear"] = counters.get("collinear", 0) + 1
            return True
        return False

    return gap_ok


def _state(raw: str) -> Status:
    return {"ok": Status.OK, "warning": Status.WARNING}.get(raw, Status.FAIL)


def wall_polygon(axis_xy: np.ndarray, thickness: float) -> np.ndarray:
    """Footprint ring (counter-clockwise, no repeated end point) of the whole axis: mitre joins, flat caps."""
    poly = LineString(np.asarray(axis_xy, float)[:, :2]).buffer(float(thickness) / 2.0, cap_style=2, join_style=2)
    if poly.geom_type != "Polygon":
        poly = max((g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"), key=lambda g: g.area)
    return np.asarray(orient(Polygon(poly.exterior), 1.0).exterior.coords, float)[:-1]


def build_site_elements(
    walls: Sequence[SiteWallFeature], fences: Sequence[FenceFeature], *, config: dict | None = None,
) -> tuple[list[object], list[c.QAEntry]]:
    """Site wall and fence elements; rejected features become ``QAEntry``."""
    cfg = config if config is not None else c.load_drone_config()
    wall_cfg, fence_cfg = _cfg(cfg, "wall"), _cfg(cfg, "fence")
    bottom_line = bool(cfg.get("dxf", {}).get("fence_bottom_line", False))
    elements: list[object] = []
    qa: list[c.QAEntry] = []
    for wall in walls:
        ident = f"site-wall-{wall.wall_id}"
        if wall.status not in ("ok", "warning"):
            qa.append(c.QAEntry("site_wall", ident, wall.reason or "rejected"))
            continue
        axis = np.asarray(wall.axis, float)
        ring = wall_polygon(axis, wall.thickness)
        top_axis = base_axis = None
        limit = float(wall_cfg.get("top_variation_m", 0.10))
        if wall.top_z_axis is not None and float(np.ptp(wall.top_z_axis)) > limit:
            top_axis = [float(v) for v in wall.top_z_axis]
        if wall.base_z_axis is not None and float(np.ptp(wall.base_z_axis)) > limit:
            base_axis = [float(v) for v in wall.base_z_axis]
        if top_axis is not None or base_axis is not None:  # one varying edge: both per-vertex lists are written
            top_axis = [float(v) for v in (wall.top_z_axis if wall.top_z_axis is not None else np.full(len(axis), wall.top_z))]
            base_axis = [float(v) for v in (wall.base_z_axis if wall.base_z_axis is not None else np.full(len(axis), wall.base_z))]
        elements.append(SiteWallElement(
            id=ident, tag=str(wall.wall_id), name="Mauer",
            params=SiteWallParams(axis=[tuple(map(float, p[:2])) for p in axis], footprint=[tuple(map(float, p)) for p in ring],
                                  thickness=wall.thickness, base_z=wall.base_z, top_z=wall.top_z, top_z_axis=top_axis, base_z_axis=base_axis),
            param_origin={"axis": ParamOrigin.FITTED, "footprint": ParamOrigin.FITTED,
                          "thickness": ParamOrigin.FITTED if wall.thickness_source == "measured" else ParamOrigin.ASSUMED,
                          "base_z": ParamOrigin.MEASURED, "top_z": ParamOrigin.FITTED},
            evidence={"points": wall.evidence.points, "thickness_m": round(wall.thickness, 3), "vertices": int(len(axis)),
                      "top_varies": top_axis is not None, "thickness_source": wall.thickness_source,
                      "stations": (wall.evidence.notes or {}).get("stations"),
                      **{k: v for k, v in (wall.evidence.notes or {}).items() if k in ("ground_left_z", "ground_right_z")}},
            status=_state(wall.status)))
    for fence in fences:
        ident = f"fence-{fence.fence_id}"
        if fence.status not in ("ok", "warning"):
            qa.append(c.QAEntry("fence", ident, fence.reason or "rejected"))
            continue
        bottom = None if fence.bottom_z is None else [float(v) for v in fence.bottom_z]
        elements.append(FenceElement(
            id=ident, tag=str(fence.fence_id), name="Zaun",
            params=FenceParams(axis=[tuple(map(float, p)) for p in fence.axis], height=fence.height, bottom_z=bottom,
                               thickness=float(fence_cfg.get("thickness_m", 0.04))),
            param_origin={"axis": ParamOrigin.FITTED, "height": ParamOrigin.FITTED, "bottom_z": ParamOrigin.MEASURED},
            evidence={"points": fence.evidence.points, "height_m": round(fence.height, 3), "vertices": int(len(fence.axis)),
                      "dxf_bottom_line": bottom_line}, status=_state(fence.status)))
    return elements, qa


def to_dxf_entities(elements: Sequence[object], frame: c.LocalFrame) -> dict[str, list[dict]]:
    """``S-WALL`` closed LWPOLYLINE (the IFC footprint) and ``S-FENC`` polyline3d of the fence top edge.

    The fence bottom edge is added only when the element carries ``dxf_bottom_line`` (``dxf.fence_bottom_line``).
    """
    output: dict[str, list[dict]] = {}
    for el in elements:
        if isinstance(el, SiteWallElement):
            ring = np.asarray(el.params.footprint if el.params.footprint else wall_polygon(np.asarray(el.params.axis, float), float(el.params.thickness)), float)
            z = np.full((len(ring), 1), float(el.params.base_z))
            output.setdefault(LAYER_WALL, []).append(tag_element({
                "type": "lwpolyline", "points": frame.to_lv95(np.column_stack([ring, z])).tolist(), "closed": True,
                "elevation": float(frame.origin_lv95[2] + el.params.base_z)}, el))
        elif isinstance(el, FenceElement):
            axis = np.asarray(el.params.axis, float)
            output.setdefault(LAYER_FENCE, []).append(tag_element({"type": "polyline3d", "points": frame.to_lv95(axis).tolist(), "closed": False}, el))
            if el.evidence.get("dxf_bottom_line") and el.params.bottom_z is not None:
                bottom = np.column_stack([axis[:, :2], np.asarray(el.params.bottom_z, float)])
                output[LAYER_FENCE].append(tag_element({"type": "polyline3d", "points": frame.to_lv95(bottom).tolist(), "closed": False}, el))
    return output


def category_counts(elements: Sequence[object]) -> dict[str, int]:
    return {"site_wall": sum(isinstance(x, SiteWallElement) for x in elements), "fence": sum(isinstance(x, FenceElement) for x in elements)}


# ------------------------------------------------------------------------------------------- site elements on roofs

ON_ROOF_INSIDE_SHARE = 0.5   # this share of the axis inside a building footprint (0.3 m inset, as the phantom check)
ON_ROOF_BELOW_M = 1.0        # a base at most this far below the roof surface stands ON the roof
BUILDING_WALL_SHARE = 0.8    # a wall from the ground reaching this share of the roof height is the building's own wall
MIN_ROOF_HEIGHT_M = 2.0      # roofs lower than this above the building's ground are not judged (canopies, low annexes)
NEAR_ROOF_M = 2.5            # a wall at least MIN_ROOF_HEIGHT_M tall whose top is this close under the roof is a building wall


def _building_surfaces(building) -> tuple[object, Callable, Callable] | None:
    """(footprint polygon, roof height sampler, ground height sampler) of a building mesh (local metres)."""
    from shapely.ops import unary_union

    v = np.asarray(building.params.vertices, dtype=float)
    t = np.asarray(building.params.triangles, dtype=int).reshape(-1, 3)
    roles = np.asarray(building.params.face_roles or [1] * len(t))
    if not len(v) or not len(t):
        return None
    ground = t[roles == 0] if np.any(roles == 0) else t
    corners = v[ground][:, :, :2]
    polys = [Polygon(c) for c in corners if abs(np.cross(c[1] - c[0], c[2] - c[0])) > 1e-9]
    if not polys:
        return None
    footprint = unary_union(polys).buffer(0.05, join_style=2).buffer(-0.05, join_style=2)
    def sampler(faces: np.ndarray, highest: bool) -> Callable:
        tri = v[faces] if len(faces) else np.zeros((0, 3, 3))
        tree = shapely.STRtree(shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))) if len(tri) else None

        def sample(xy: np.ndarray) -> np.ndarray:
            xy = np.asarray(xy, dtype=float).reshape(-1, 2)
            out = np.full(len(xy), np.nan)
            if tree is None:
                return out
            pidx, tidx = tree.query(shapely.points(xy), predicate="intersects")
            for p, k in zip(pidx, tidx, strict=True):
                a, b, cc = tri[k]
                det = (b[1] - cc[1]) * (a[0] - cc[0]) + (cc[0] - b[0]) * (a[1] - cc[1])
                if abs(det) < 1e-12:
                    continue
                w1 = ((b[1] - cc[1]) * (xy[p, 0] - cc[0]) + (cc[0] - b[0]) * (xy[p, 1] - cc[1])) / det
                w2 = ((cc[1] - a[1]) * (xy[p, 0] - cc[0]) + (a[0] - cc[0]) * (xy[p, 1] - cc[1])) / det
                z = w1 * a[2] + w2 * b[2] + (1 - w1 - w2) * cc[2]
                out[p] = z if not np.isfinite(out[p]) else (max(out[p], z) if highest else min(out[p], z))
            return out

        return sample

    roof_z = sampler(t[roles == 2], True)
    ground_faces = sampler(t[roles == 0], False) if np.any(roles == 0) else None
    walls = t[roles == 1] if np.any(roles == 1) else t
    wall_points = v[np.unique(walls.ravel())]

    def ground_z(xy: np.ndarray) -> float:
        """The building's ground (its ground faces follow the terrain-following wall bottoms) at ``xy``."""
        point = np.asarray(xy, dtype=float).reshape(-1, 2)[:1]
        if ground_faces is not None:
            value = float(ground_faces(point)[0])
            if np.isfinite(value):
                return value
        from samcloud.outdoor_model.buildings import local_wall_bottom

        found = local_wall_bottom(wall_points, point[0], None, radius=5.0)
        return float(found) if found is not None else float(v[:, 2].min())

    return footprint, roof_z, ground_z


def site_elements_on_buildings(elements) -> list[tuple[object, str]]:
    """Pipeline site walls and fences that belong to a building instead of the site (14 "phantoms on the roof" in a test project):

    * ``on the roof`` -- the axis lies inside a building footprint and the base stands on its roof (at most
      ``ON_ROOF_BELOW_M`` below the roof surface): a roof parapet / railing, the building models it;
    * ``building wall`` -- the axis lies inside a footprint and the wall rises from the building's ground to
      ``BUILDING_WALL_SHARE`` of the roof height or more (or is a tall wall ending at most ``NEAR_ROOF_M`` under the
      roof): a facade / inner wall of the building measured again as a site wall.

    Low walls / fences inside a footprint (under a canopy) stay; elements the assistant added are never touched.
    Returns ``[(element, reason)]``."""
    from shapely.geometry import LineString as _Line

    items = list(elements or ())
    buildings = [e for e in items if type(e).__name__ == "BuildingElement"]
    surfaces = []
    for building in buildings:
        try:
            found = _building_surfaces(building)
        except Exception:  # noqa: BLE001 - an odd mesh is not judged
            found = None
        if found is not None:
            surfaces.append((building, *found))
    out: list[tuple[object, str]] = []
    if not surfaces:
        return out
    for element in items:
        is_fence, is_wall = isinstance(element, FenceElement), isinstance(element, SiteWallElement)
        if not (is_fence or is_wall):
            continue
        if str((element.evidence or {}).get("source") or "").startswith("assistant") or str(element.id).startswith("assistant-"):
            continue
        axis = np.asarray(getattr(element.params, "axis", None) or [], dtype=float)
        if len(axis) < 2:
            continue
        line = _Line(axis[:, :2])
        if line.length <= 1e-6:
            continue
        if is_fence:
            bottom = element.params.bottom_z
            base = float(np.min(bottom)) if bottom is not None and len(bottom) else float(axis[:, 2].min() - float(element.params.height))
            top = float(axis[:, 2].max())
        else:
            base, top = float(element.params.base_z), float(element.params.top_z)
        for building, footprint, roof_z, ground_z in surfaces:
            inner = footprint.buffer(-0.3)
            if inner.is_empty or line.intersection(inner).length < ON_ROOF_INSIDE_SHARE * line.length:
                continue
            middle = np.asarray(line.interpolate(0.5, normalized=True).coords[0], dtype=float)
            samples = np.asarray([line.interpolate(f, normalized=True).coords[0] for f in (0.25, 0.5, 0.75)], dtype=float)
            roofs = roof_z(samples)
            if not np.isfinite(roofs).any():
                continue
            roof = float(np.nanmax(roofs))
            ground = ground_z(middle)
            if roof - ground < MIN_ROOF_HEIGHT_M:
                continue
            if base >= roof - ON_ROOF_BELOW_M and base > ground + 1.0:
                out.append((element, f"on the roof of {building.id}"))
                break
            rises = base <= ground + 1.0 and top - ground >= BUILDING_WALL_SHARE * (roof - ground) and top - ground >= MIN_ROOF_HEIGHT_M
            tall = top >= roof - NEAR_ROOF_M and top - base >= MIN_ROOF_HEIGHT_M  # a tall wall right under the roof
            if rises or tall:
                out.append((element, f"wall of {building.id}"))
                break
    return out
