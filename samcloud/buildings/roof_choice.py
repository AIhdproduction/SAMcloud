# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Difficult roofs are built twice; the measurably better model is kept (``buildings.roof_choice``).

A roof is difficult when its edges zigzag or it misses the measured roof. The second build draws the roof with lines
(:mod:`samcloud.buildings.roof_plan`) instead of straightening raster regions. It replaces the first one only when it stays at least as
close to the measured roof (deviation, coverage, no added overhang) and its edges are clearly calmer, or it is clearly
closer with edges no rougher.
"""

from __future__ import annotations

import numpy as np
import shapely

from samcloud.drone.contracts import MEDIUM_VEGETATION, TREE

DEFAULTS: dict = {
    "enabled": True,
    "difficult_zigzag": 1.0,     # zigzags per 10 m of roof edge ...
    "difficult_p90_m": 0.3,      # ... or this vertical deviation (90th percentile) make a roof difficult
    "max_p90_loss_m": 0.03,      # the second model may miss the measured roof by this much more (90th percentile) ...
    "max_median_loss_m": 0.01,   # ... and this much more (median; up to twice as much when the 90th percentile gains)
    "max_coverage_loss": 0.025,  # ... cover this share less of it, and have this share more roof over nothing
    "max_opening_loss": 0.05,   # ... and this much less of the window / door points on its walls (the share of one house varies by that much between runs)
    "min_zigzag_gain": 0.2,      # it wins with this much calmer edges ...
    "min_p90_gain_m": 0.05,      # ... or this much closer with edges no rougher (90th percentile ...
    "min_median_gain_m": 0.005,  # ... or median)
    # the second build (buildings.roof / buildings.straighten overrides): the roof drawn with lines (samcloud/buildings/roof_plan.py)
    "variant": {"roof": {"line_plan": True, "merge_offset_m": 0.1}, "straighten": {"refine_direction": True}},
}


WALL_REACH_M = 0.6  # window points this far off a wall still belong to it (as in samcloud/buildings/openings.py)


def settings_of(value) -> dict:
    value = dict(value or {})
    variant = {key: {**node, **(value.get("variant") or {}).get(key, {})} for key, node in DEFAULTS["variant"].items()}
    return {**DEFAULTS, **value, "variant": variant}


def variant_config(cfg: dict, settings: dict, method: str | None) -> dict:
    """``cfg`` with the overrides of the second build (and the outline method the first build chose)."""
    buildings = dict(cfg.get("buildings") or {})
    for key, node in settings["variant"].items():
        buildings[key] = {**(buildings.get(key) or {}), **node}
    if method:
        buildings["footprint"] = {**(buildings.get("footprint") or {}), "method": method}
    return {**cfg, "buildings": buildings}


def _roof_faces(model) -> np.ndarray:
    v, f = np.asarray(model.vertices, float), np.asarray(model.faces, int)
    triangles = v[f[np.asarray(model.face_roles) == 2]]
    if not len(triangles):
        return triangles.reshape(0, 3, 3)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return triangles[np.abs(normal[:, 2]) > 0.05 * np.maximum(np.linalg.norm(normal, axis=1), 1e-12)]


def without_trees(dsm: np.ndarray, xyz: np.ndarray, classes: np.ndarray, reach_m: float = 0.3) -> np.ndarray:
    """The DSM points that are not a tree crown (class of the nearest cloud point): a crown over the roof is no roof, and
    the model that leaves it out must not count as the worse one.  Low vegetation stays (green roofs)."""
    if not len(dsm) or not len(xyz):
        return dsm
    from scipy.spatial import cKDTree

    distance, nearest = cKDTree(np.asarray(xyz, float)).query(dsm[:, :3], distance_upper_bound=reach_m)
    near = np.isfinite(distance)
    tree = np.zeros(len(dsm), dtype=bool)
    tree[near] = np.isin(np.asarray(classes)[nearest[near]], (MEDIUM_VEGETATION, TREE))
    return dsm[~tree]


def roof_heights(triangles: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Top roof height over every plan point (NaN without roof)."""
    out = np.full(len(xy), -np.inf)
    order = np.argsort(xy[:, 0])
    x = xy[order, 0]
    for a, b, c in triangles:
        lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        near = order[np.searchsorted(x, lo[0]):np.searchsorted(x, hi[0], "right")]
        near = near[(xy[near, 1] >= lo[1]) & (xy[near, 1] <= hi[1])]
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if not len(near) or abs(det) < 1e-12:
            continue
        dx, dy = xy[near, 0] - c[0], xy[near, 1] - c[1]
        u = ((b[1] - c[1]) * dx + (c[0] - b[0]) * dy) / det
        w = ((c[1] - a[1]) * dx + (a[0] - c[0]) * dy) / det
        inside = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        z = u * a[2] + w * b[2] + (1 - u - w) * c[2]
        np.maximum.at(out, near[inside], z[inside])
    out[np.isneginf(out)] = np.nan
    return out


def roof_edges(model) -> tuple[dict, dict]:
    """Plan lines of the drawn roof edges (outline, ridges, steps): node -> xy, node pair -> length.  A straight edge cut
    into collinear mesh pieces is one line; seams inside one roof surface (overhang strips) are no edges."""
    triangles = _roof_faces(model)
    if not len(triangles):
        return {}, {}
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    normal *= np.where(normal[:, 2] < 0, -1.0, 1.0)[:, None]
    edges: dict = {}
    for index, triangle in enumerate(triangles):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((tuple(np.round(triangle[a] * 200).astype(int)), tuple(np.round(triangle[b] * 200).astype(int)))))
            edges.setdefault(key, []).append((index, triangle[a, :2], triangle[b, :2]))
    drawn, open_edge = [], []
    for items in edges.values():
        if len(items) > 1 and float(normal[items[0][0]] @ normal[items[1][0]]) >= np.cos(np.radians(3.0)):
            continue  # a diagonal inside one roof face
        if np.linalg.norm(items[0][2] - items[0][1]) >= 0.02:
            drawn.append(items[0][1:])
            open_edge.append(len(items) == 1)
    if not drawn:
        return {}, {}
    ends = np.asarray(drawn)
    along = ends[:, 1] - ends[:, 0]
    across = np.column_stack((-along[:, 1], along[:, 0])) / np.linalg.norm(along, axis=1)[:, None]
    middle = ends.mean(axis=1)
    near, far, near_other, far_other = roof_heights(triangles, np.vstack([middle + d * across for d in (0.02, 0.04, -0.02, -0.04)])).reshape(4, -1)
    with np.errstate(invalid="ignore"):
        seam = np.asarray(open_edge) & (np.abs((2 * near - far) - (2 * near_other - far_other)) < 0.03) & (np.abs((far - near) + (far_other - near_other)) < 0.002)
    nodes: dict = {}
    around: dict = {}
    for a, b in ends[~seam]:
        ka, kb = tuple(np.round(a * 50).astype(int)), tuple(np.round(b * 50).astype(int))
        if ka != kb:
            nodes.setdefault(ka, a)
            nodes.setdefault(kb, b)
            around.setdefault(ka, set()).add(kb)
            around.setdefault(kb, set()).add(ka)
    for node in list(around):
        if len(around[node]) != 2:
            continue
        a, b = around[node]
        first, second, chord = nodes[node] - nodes[a], nodes[b] - nodes[node], nodes[b] - nodes[a]
        offset = abs(float(first[0] * second[1] - first[1] * second[0])) / max(float(np.linalg.norm(chord)), 1e-9)
        if float(first @ second) > 0 and offset < 0.02 and b not in around[a]:
            around[a] = (around[a] - {node}) | {b}
            around[b] = (around[b] - {node}) | {a}
            del around[node]
    return nodes, {(a, b): float(np.linalg.norm(nodes[a] - nodes[b])) for a in around for b in around[a] if a < b}


def zigzag(model) -> float:
    """Zigzags per 10 m of roof edge (:func:`roof_edges`): edge pieces under 0.6 m plus turns beside a piece under
    1.5 m (the corners of long straight eaves are no zigzag)."""
    nodes, edges = roof_edges(model)
    total = sum(edges.values())
    if not total:
        return 0.0
    around: dict = {}
    for (a, b), length in edges.items():
        around.setdefault(a, []).append((b, length))
        around.setdefault(b, []).append((a, length))
    count = sum(length < 0.6 for length in edges.values())
    for node, ends in around.items():
        if len(ends) == 2 and min(ends[0][1], ends[1][1]) < 1.5:
            first, second = nodes[node] - nodes[ends[0][0]], nodes[ends[1][0]] - nodes[node]
            count += float(first @ second) < np.cos(np.radians(10.0)) * np.linalg.norm(first) * np.linalg.norm(second)
    return 10.0 * float(count) / total


def wall_share(model, xy: np.ndarray | None) -> float:
    """Share of the plan points ``xy`` (measured windows and doors) a wall of the model can carry."""
    if xy is None or not len(xy):
        return 1.0
    corners = np.asarray(model.vertices, float)[np.asarray(model.faces, int)[np.asarray(model.face_roles) == 1]][:, :, :2]
    sides = np.stack((corners, np.roll(corners, -1, axis=1)), axis=2)  # (triangle, side, end, xy)
    length = np.linalg.norm(sides[:, :, 1] - sides[:, :, 0], axis=2)
    longest = sides[np.arange(len(sides)), length.argmax(axis=1)][length.max(axis=1) > 0.05]
    if not len(longest):
        return 0.0
    tree = shapely.STRtree(shapely.linestrings(longest))
    return float(len(np.unique(tree.query(shapely.points(xy), predicate="dwithin", distance=WALL_REACH_M)[0]))) / len(xy)


def measure(model, reference: np.ndarray, region, openings_xy: np.ndarray | None = None) -> dict:
    """``reference``: measured roof points (N, 3); ``region``: the plan area both models are judged on; ``openings_xy``:
    measured window and door points."""
    triangles = _roof_faces(model)
    points = reference[shapely.contains_xy(region, reference[:, 0], reference[:, 1])]
    height = roof_heights(triangles, points[:, :2])
    covered = np.isfinite(height)
    deviation = np.abs(points[covered, 2] - height[covered])
    # overhang: roof area (0.25 m cells) without a measured roof point within 0.35 m
    x0, y0, x1, y1 = region.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, 0.25), np.arange(y0, y1, 0.25))
    cells = np.column_stack((gx.ravel(), gy.ravel()))
    cells = cells[np.isfinite(roof_heights(triangles, cells))]
    empty = 0.0
    if len(cells) and len(points):
        from scipy.spatial import cKDTree

        empty = float((cKDTree(points[:, :2]).query(cells)[0] > 0.35).mean())
    return {"median_m": round(float(np.median(deviation)), 3) if len(deviation) else None,
            "p90_m": round(float(np.percentile(deviation, 90)), 3) if len(deviation) else None,
            "coverage": round(float(covered.mean()), 3) if len(points) else 0.0, "unsupported": round(empty, 3),
            "openings": round(wall_share(model, openings_xy), 3), "zigzag": round(zigzag(model), 3)}


def difficult(metrics: dict, settings: dict) -> bool:
    return metrics["zigzag"] > settings["difficult_zigzag"] or (metrics["p90_m"] or 0.0) > settings["difficult_p90_m"]


def second_is_better(first: dict, second: dict, settings: dict) -> bool:
    if first["p90_m"] is None or second["p90_m"] is None:
        return False
    traded = 0.5 * max(0.0, first["p90_m"] - second["p90_m"])  # islands drawn into a wavy flat roof: closer in the middle, farther off elsewhere
    not_worse = (second["p90_m"] <= first["p90_m"] + settings["max_p90_loss_m"]
                 and second["median_m"] <= first["median_m"] + settings["max_median_loss_m"] + min(traded, settings["max_median_loss_m"])
                 and second["openings"] >= first["openings"] - settings["max_opening_loss"]
                 and second["coverage"] >= first["coverage"] - settings["max_coverage_loss"]
                 and second["unsupported"] <= first["unsupported"] + settings["max_coverage_loss"])
    calmer = second["zigzag"] <= (1.0 - settings["min_zigzag_gain"]) * first["zigzag"]
    closer = second["zigzag"] <= first["zigzag"] and (second["p90_m"] <= first["p90_m"] - settings["min_p90_gain_m"]
                                                      or second["median_m"] <= first["median_m"] - settings["min_median_gain_m"] and second["p90_m"] <= first["p90_m"])
    return bool(not_worse and (calmer or closer))
