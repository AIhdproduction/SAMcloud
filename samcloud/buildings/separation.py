# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Every piece of roof belongs to one building (``buildings.separation``).

The instance step cuts the cloud where a grid cell holds two heights.  Under a roof overhang such cells are the facade
itself: the overhang outside the wall becomes a "building" of its own, a strip bent around the house.  Its hull and the
common DSM then make it a second body inside the house.

:func:`settle_roof_strips` compares roof surface by roof surface, on the cells the instances really occupy (never on
their hulls): a strip no wider than two overhangs that runs along the roof of another instance and continues its slope
without a step belongs to that roof.  A lower annex, a house beyond an alley and a roof at another height stay apart.

:func:`build_order` tells which of two touching buildings is built first (the one whose roof is higher at the common
border).  The other one is built beside its roof and continued below the overhang to its wall (:class:`Seam`): one border,
no gap, no second wall in front of or behind it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

DEFAULT_SEPARATION: dict[str, object] = {
    "enabled": True,
    "cell_m": 0.25,
    "strip_max_width_m": 2.0,      # an overhang strip is at most this wide
    "strip_min_area_m2": 2.0,      # smaller pieces stay where they are
    "min_border_share": 0.3,       # ... and this share of its cells lies beside the other roof (an end that only touches it does not)
    "max_step_m": 0.35,            # the roof plane of one side, continued to the other side, meets it within this ...
    "min_continuous_share": 0.75,  # ... at this share of the samples along the border
    "max_slope_change": 0.25,      # ... and its slope (rise per metre) differs by at most this: a flat annex below the eaves is none
    "min_rest_m2": 10.0,           # an instance with less roof of its own left, none of it another roof, is part of the building it gave the strip to
    "seam_gap_m": 2.0,             # touching buildings: the lower one is drawn on to the wall of the higher one over at most this distance
}

MIN_STRAIGHT_SHARE = 0.6  # of the outline of a completely measured roof
MIN_ANNEX_M2 = 4.0  # a smaller rest of another roof is no building of its own
CLEAR_BELOW_M = 0.25  # a lower roof runs on below an overhang with this much room under its top (the slab is 0.2 m thick)
OVERHANG_REACH_M = 1.5  # a roof running on further than this beyond the wall is no overhang


def separation_settings(value: Mapping[str, object] | None) -> dict[str, object]:
    """``buildings.separation`` completed with the defaults."""
    result = dict(DEFAULT_SEPARATION)
    for key, item in (value or {}).items():
        if key in result:
            result[key] = bool(item) if key == "enabled" else float(item)
    return result


@dataclass
class RoofCells:
    """Grid of the scene: DSM height and the instance index owning the visible surface of every cell (-1 = none)."""

    origin: np.ndarray
    cell: float
    height: np.ndarray
    owner: np.ndarray
    dsm: np.ndarray

    def index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ij = np.floor((np.asarray(xy, dtype=float)[:, :2] - self.origin) / self.cell).astype(int)
        inside = ((ij >= 0) & (ij < self.height.shape)).all(axis=1)
        ij = np.where(inside[:, None], ij, 0)
        return ij[:, 0], ij[:, 1], inside

    def centres(self, cells: np.ndarray) -> np.ndarray:
        return (cells + 0.5) * self.cell + self.origin

    def polygon(self, mask: np.ndarray):
        """Plan area of the cells of ``mask``."""
        cells = np.argwhere(mask)
        if not len(cells):
            return Polygon()
        low = cells * self.cell + self.origin
        return shapely.union_all(shapely.box(low[:, 0], low[:, 1], low[:, 0] + self.cell, low[:, 1] + self.cell), grid_size=1e-4)


def roof_cells(instances: list, xyz: np.ndarray, dsm_xyz: np.ndarray, cell: float = 0.25, agree_m: float = 0.4) -> RoofCells | None:
    """The cells whose measured surface (DSM) consists of points of an instance; walls below a roof own nothing."""
    shapes = [item.footprint for item in instances if getattr(item, "footprint", None) is not None and not item.footprint.is_empty]
    dsm = np.asarray(dsm_xyz, dtype=float)
    if not shapes or not len(dsm):
        return None
    x0, y0, x1, y1 = shapely.total_bounds(np.asarray(shapes, dtype=object))
    dsm = dsm[(dsm[:, 0] >= x0 - 2) & (dsm[:, 0] <= x1 + 2) & (dsm[:, 1] >= y0 - 2) & (dsm[:, 1] <= y1 + 2)]
    if not len(dsm):
        return None
    origin = np.array((x0 - 2, y0 - 2))
    shape = tuple((np.ceil((np.array((x1, y1)) + 2 - origin) / cell).astype(int) + 1).tolist())
    grid = RoofCells(origin, cell, np.full(shape, np.nan), np.full(shape, -1), dsm)
    i, j, _inside = grid.index(dsm)
    flat = i * shape[1] + j
    order = np.lexsort((dsm[:, 2], flat))
    unique, first, count = np.unique(flat[order], return_index=True, return_counts=True)
    grid.height.flat[unique] = dsm[order, 2][first + count // 2]
    most = np.zeros(shape, dtype=int)
    for number, item in enumerate(instances):
        points = np.asarray(xyz, dtype=float)[np.asarray(item.point_indices)]
        i, j, inside = grid.index(points)
        near = inside & (np.abs(points[:, 2] - grid.height[i, j]) <= agree_m)
        hits = np.bincount(i[near] * shape[1] + j[near], minlength=most.size).reshape(shape)
        grid.owner[hits > most] = number
        most = np.maximum(most, hits)
    return grid


def _surfaces(grid: RoofCells, mask: np.ndarray, max_step: float = 0.45) -> tuple[np.ndarray, int]:
    """Labels (0 = none) of the roof surfaces inside ``mask``: neighbouring cells without a height step."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    number = np.full(mask.shape, -1)
    number[mask] = np.arange(int(mask.sum()))
    rows, cols = [], []
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        joined = mask[a] & mask[b] & (np.abs(grid.height[a] - grid.height[b]) <= max_step)
        rows.append(number[a][joined])
        cols.append(number[b][joined])
    r, c = np.concatenate(rows), np.concatenate(cols)
    count, labels = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(int(mask.sum()),) * 2), directed=False)
    result = np.zeros(mask.shape, dtype=int)
    result[mask] = labels + 1
    return result, count


def _is_strip(mask: np.ndarray, cell: float, width: float) -> bool:
    """At least 80 % of the cells of ``mask`` lie in parts not wider than ``width``."""
    size = int(np.floor(width / cell)) + 1
    padded = np.pad(mask, size)
    grid = np.hypot(*np.mgrid[-size:size + 1, -size:size + 1]) * cell <= width / 2.0 + cell / 2.0
    wide = ndimage.binary_opening(padded, structure=grid)
    return float(wide.sum()) <= 0.2 * float(mask.sum())


def _continues(grid: RoofCells, tree: cKDTree, strip: np.ndarray, roof: np.ndarray, max_step: float, reach: float = 0.8) -> tuple[float, float, int, float]:
    """Two sets of cell centres: (share of the strip beside the roof, share of the border samples where the plane of one
    side, continued, meets the other side, number of samples, change of slope across the border; nan = strip too narrow)."""
    strip_tree, roof_tree = cKDTree(strip), cKDTree(roof)
    distance, nearest = roof_tree.query(strip, distance_upper_bound=reach)
    beside = np.isfinite(distance)
    if beside.sum() < 4:
        return 0.0, 0.0, 0, float("nan")
    middles = (strip[beside] + roof[nearest[beside]]) / 2.0
    good = samples = 0
    slopes = []
    for middle in middles[::max(1, len(middles) // 200)]:
        near = grid.dsm[tree.query_ball_point(middle, 1.0)]
        if len(near) < 16:
            continue
        a, b = strip_tree.query(near[:, :2])[0], roof_tree.query(near[:, :2])[0]
        sides = near[(a < b) & (a < 0.3)], near[(b < a) & (b < 0.3)]
        if min(map(len, sides)) < 8:
            continue
        steps = []
        for own, other in (sides, sides[::-1]):
            design = np.column_stack((own[:, :2] - middle, np.ones(len(own))))
            plane = np.linalg.lstsq(design, own[:, 2], rcond=1e-2)[0]
            steps.append(abs(float(np.median(other[:, 2] - np.column_stack((other[:, :2] - middle, np.ones(len(other)))) @ plane))))
        samples += 1
        good += min(steps) <= max_step
        slopes.append(_slope_change(grid.dsm[tree.query_ball_point(middle, 1.5)], middle, strip_tree, roof_tree))
    slopes = [value for value in slopes if np.isfinite(value)]
    return float(beside.mean()), good / samples if samples else 0.0, samples, float(np.median(slopes)) if len(slopes) >= 3 else float("nan")


def _slope_change(near: np.ndarray, middle: np.ndarray, strip_tree: cKDTree, roof_tree: cKDTree) -> float:
    """How fast (m per m) the strip leaves the plane of the roof beside it.  A strip is too narrow for a plane of its own."""
    to_strip, to_roof = strip_tree.query(near[:, :2])[0], roof_tree.query(near[:, :2])[0]
    own, strip, away = near[(to_roof < to_strip) & (to_roof < 0.18)], near[(to_strip < to_roof) & (to_strip < 0.18)], to_roof[(to_strip < to_roof) & (to_strip < 0.18)]
    if min(len(own), len(strip)) < 8:
        return float("nan")
    design, use = np.column_stack((own[:, :2] - middle, np.ones(len(own)))), np.ones(len(own), dtype=bool)
    for _ in range(4):
        plane = np.linalg.lstsq(design[use], own[use, 2], rcond=1e-2)[0]
        error = np.abs(own[:, 2] - design @ plane)
        use = error <= max(0.03, 1.5 * float(np.median(error)))
    left = strip[:, 2] - np.column_stack((strip[:, :2] - middle, np.ones(len(strip)))) @ plane
    first, second = np.random.default_rng(0).integers(0, len(strip), (2, 400))
    apart = np.abs(away[first] - away[second]) > 0.25
    return float(abs(np.median((left[first] - left[second])[apart] / (away[first] - away[second])[apart]))) if apart.sum() >= 20 else float("nan")


def _area(grid: RoofCells, mask: np.ndarray, closing_m: float = 0.5) -> Polygon:
    """One closed plan area around the cells of ``mask``."""
    shape = grid.polygon(mask).buffer(closing_m, join_style=2).buffer(-closing_m, join_style=2)
    parts = [part for part in getattr(shape, "geoms", [shape]) if isinstance(part, Polygon) and not part.is_empty]
    return Polygon(max(parts, key=lambda part: part.area).exterior).simplify(0.1) if parts else Polygon()


def settle_roof_strips(instances: list, xyz: np.ndarray, dsm_xyz: np.ndarray, settings: Mapping[str, object] | None = None) -> tuple[list, list[dict]]:
    """Give overhang strips to the building whose roof they continue; returns (instances, report rows).

    An instance that keeps less than ``min_rest_m2`` of roof is joined to the building that took most of it.  Instances
    without such a strip are returned as they are (the same objects)."""
    cfg = separation_settings(settings)
    items = list(instances or [])
    if not cfg["enabled"] or len(items) < 2:
        return items, []
    xyz = np.asarray(xyz, dtype=float)
    grid = roof_cells(items, xyz, dsm_xyz, float(cfg["cell_m"]))
    if grid is None:
        return items, []
    cell_m2 = grid.cell ** 2
    strips, roofs = [], []  # (instance, mask)
    for number in range(len(items)):
        labels, count = _surfaces(grid, grid.owner == number)
        for label in np.flatnonzero(np.bincount(labels.ravel(), minlength=count + 1)[1:] >= max(4, float(cfg["strip_min_area_m2"]) / cell_m2)) + 1:
            mask = labels == label
            (strips if _is_strip(mask, grid.cell, float(cfg["strip_max_width_m"])) else roofs).append((number, mask))
    if not strips or not roofs:
        return items, []
    tree = cKDTree(grid.dsm[:, :2])
    report: list[dict] = []
    moved: dict[int, list[tuple[np.ndarray, int]]] = {}
    for number, mask in strips:
        centres = grid.centres(np.argwhere(mask))
        around = ndimage.binary_dilation(mask, iterations=int(np.ceil(1.0 / grid.cell)))
        best = None
        for host, roof in roofs:
            if host == number or not (around & roof).any():
                continue
            share, continuous, samples, slope = _continues(grid, tree, centres, grid.centres(np.argwhere(roof & around)), float(cfg["max_step_m"]))
            row = {"strip_of": int(items[number].building_id), "roof_of": int(items[host].building_id), "area_m2": round(float(mask.sum()) * cell_m2, 2),
                   "border_share": round(share, 3), "continuous_share": round(continuous, 3), "samples": samples,
                   "slope_change": round(slope, 3) if np.isfinite(slope) else None, "moved": False}
            report.append(row)
            fits = samples >= 3 and share >= float(cfg["min_border_share"]) and continuous >= float(cfg["min_continuous_share"]) and not slope > float(cfg["max_slope_change"])
            if fits and (best is None or share * continuous > best[0]):
                best = (share * continuous, host, row)
        if best is not None:
            best[2]["moved"] = True
            moved.setdefault(number, []).append((mask, best[1]))
    if not moved:
        return items, report
    target = {number: np.asarray(item.point_indices) for number, item in enumerate(items)}
    received: dict[int, list[int]] = {}
    joined: dict[int, int] = {}
    for number, pieces in moved.items():
        taken = np.full(grid.owner.shape, -1)
        for mask, host in pieces:
            taken[mask] = host
            received.setdefault(host, []).append(number)
        hosts, areas = np.unique(taken[taken >= 0], return_counts=True)
        rest = (grid.owner == number) & (taken < 0)
        labels, count = _surfaces(grid, rest)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:] * cell_m2

        def other_roof(label: int) -> bool:  # an annex: at another height or slope than every house that took a strip
            mask = labels == label
            around = ndimage.binary_dilation(mask, iterations=int(np.ceil(1.0 / grid.cell)))
            for host in hosts:
                beside = around & ((grid.owner == host) | (taken == host))
                if not beside.any():
                    continue
                _share, continuous, samples, slope = _continues(grid, tree, grid.centres(np.argwhere(mask)), grid.centres(np.argwhere(beside)), float(cfg["max_step_m"]))
                if samples >= 3 and continuous >= float(cfg["min_continuous_share"]) and not slope > float(cfg["max_slope_change"]):
                    return False
            return True

        annex = any(other_roof(int(label) + 1) for label in np.flatnonzero(sizes >= MIN_ANNEX_M2))
        if not annex and float(sizes[sizes >= 0.5].sum()) < float(cfg["min_rest_m2"]):
            joined[number] = int(hosts[np.argmax(areas)])
            continue
        # every point goes with the nearest visible surface of its instance (the wall below an overhang with the overhang)
        cells = np.argwhere(grid.owner == number)
        points = target[number]
        goes = taken[tuple(cells[cKDTree(grid.centres(cells)).query(xyz[points, :2])[1]].T)]
        target[number] = points[goes < 0]
        for host in hosts:
            target[int(host)] = np.concatenate([target[int(host)], points[goes == host]])
        grid.owner[taken >= 0] = taken[taken >= 0]
    for number, host in joined.items():
        seen = {number}
        while host in joined and host not in seen:  # its host was joined itself
            seen.add(host)
            host = joined[host]
        if host in seen:
            continue
        target[host] = np.concatenate([target[host], target[number]])
        target[number] = np.empty(0, dtype=int)
        grid.owner[grid.owner == number] = host
        received.setdefault(host, []).append(number)
        report.append({"joined": int(items[number].building_id), "into": int(items[host].building_id)})
    result = []
    for number, item in enumerate(items):
        if not len(target[number]):
            continue
        if number not in moved and number not in received:
            result.append(item)
            continue
        givers = sorted({int(items[other].building_id) for other in received.get(number, [])})
        footprint = _area(grid, grid.owner == number)
        result.append(replace(
            item, point_indices=np.unique(target[number]), footprint=footprint if not footprint.is_empty else item.footprint,
            facades=list(item.facades or []) + [facade for other in sorted(set(received.get(number, []))) for facade in (items[other].facades or [])],
            reason=(str(item.reason or "") + (f" roof overhang from building {', '.join(map(str, givers))}" if givers else "")).strip()))
    return result, report


def with_overhang(config: dict, report: list[dict], building_id: int, outline: Polygon | None = None) -> dict:
    """The configuration for a building that got strips back: its outline runs out to the measured roof edge
    (:func:`out_to_roof_edge`), walls found on the facades would cut the strip off again.  ``outline``: the area of its
    roof cells, which keeps the inner corners a hull of its points would cut off."""
    if not any(row.get("moved") and row["roof_of"] == building_id or row.get("into") == building_id for row in report):
        return config
    buildings = dict(config.get("buildings") or {})
    return {**config, "buildings": {**buildings, "separation": {
        **dict(buildings.get("separation") or {}), "to_roof_edge": True, "roof_outline": inner_corners(outline)}}}


def inner_corners(cells: Polygon | None, convex_share: float = 0.9, jog_m: float = 0.5) -> Polygon | None:
    """The outline of an area of roof cells without its raster steps; None for an area that is nearly convex (the hull of
    the points is as good there and straighter) or frayed: less than ``MIN_STRAIGHT_SHARE`` of its outline in edges of
    3 m or more means gaps in the measured roof, no walls."""
    if cells is None or cells.is_empty or cells.area > convex_share * cells.convex_hull.area:
        return None
    straight = cells.simplify(0.35)  # first the raster steps, so that the corners stay sharp
    smooth = largest_part(straight.buffer(jog_m, join_style=2).buffer(-2.0 * jog_m, join_style=2).buffer(jog_m, join_style=2)).simplify(0.4)
    if smooth.is_empty or not smooth.is_valid or abs(smooth.area - cells.area) >= 0.1 * cells.area:
        return None
    lengths = np.linalg.norm(np.diff(np.asarray(smooth.exterior.coords)[:, :2], axis=0), axis=1)
    return Polygon(smooth.exterior) if lengths[lengths >= 3.0].sum() >= MIN_STRAIGHT_SHARE * lengths.sum() else None


def out_to_roof_edge(footprint: Polygon, dsm_xyz: np.ndarray, exclude=None, reach_m: float = OVERHANG_REACH_M, min_m: float = 0.15) -> Polygon:
    """Every outline edge moved out in parallel to where the roof just inside it ends (its surface steps down or is not
    measured any more); an edge whose roof goes on beyond ``reach_m`` stays: that is more than an overhang."""
    from samcloud.buildings.overhang import ccw_ring, facade_polygon

    outline = footprint.simplify(0.05)
    dsm = np.asarray(dsm_xyz, dtype=float)
    x0, y0, x1, y1 = outline.buffer(reach_m + 0.5).bounds
    dsm = dsm[(dsm[:, 0] >= x0) & (dsm[:, 0] <= x1) & (dsm[:, 1] >= y0) & (dsm[:, 1] <= y1)]
    if exclude is not None and not exclude.is_empty and len(dsm):
        dsm = dsm[~shapely.contains_xy(exclude, dsm[:, 0], dsm[:, 1])]
    if not isinstance(outline, Polygon) or len(dsm) < 50:
        return footprint
    tree = cKDTree(dsm[:, :2])
    ring = ccw_ring(outline)
    offsets = np.zeros(len(ring))
    distances = np.arange(-0.3, reach_m + 0.05, 0.1)
    for index, (first, second) in enumerate(zip(ring, np.roll(ring, -1, axis=0))):
        length = float(np.linalg.norm(second - first))
        if length < 0.8:
            continue
        along = (second - first) / length
        outward = np.array((along[1], -along[0]))
        starts = first + np.outer(np.arange(0.2, length - 0.19, 0.2), along)
        gap, nearest = tree.query((starts[:, None, :] + distances[None, :, None] * outward).reshape(-1, 2), distance_upper_bound=0.12)
        z = np.where(np.isfinite(gap), dsm[np.minimum(nearest, len(dsm) - 1), 2], np.nan).reshape(len(starts), len(distances))
        goes_on = np.cumprod(np.abs(np.diff(z, axis=1)) <= 0.25, axis=1).sum(axis=1)  # NaN ends it as well
        out = float(np.median(distances[goes_on]))
        if min_m <= out < reach_m - 0.1:
            offsets[index] = -(out + 0.05)  # the edge lies behind the last roof cell
    if not offsets.any():
        return footprint
    lengths = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    moved, *_rest = facade_polygon(outline, offsets, {"max_outset_m": 2.0 * reach_m, "min_area_ratio": 0.9, "min_edge_m": 1.0, "fold_short_edges": True}, priority=lengths)
    if moved is None or not moved.is_valid:
        return footprint
    # two edges moved out at a sharp corner meet far beyond the roof: the corner ends about as far out as its edges
    blunt = largest_part(moved.intersection(outline.buffer(float(-offsets.min()) + 0.1, join_style=2, mitre_limit=1.6)))
    return Polygon(blunt.exterior) if blunt.is_valid and blunt.area > footprint.area else footprint


def build_order(instances: list, xyz: np.ndarray, dsm_xyz: np.ndarray, settings: Mapping[str, object] | None = None) -> dict[int, dict[int, float]]:
    """``{lower: {higher: step in m}}`` (positions in ``instances``): the touching pairs, the one with the higher roof along
    the common border is built first (without a step: the larger one)."""
    cfg = separation_settings(settings)
    items = list(instances or [])
    grid = roof_cells(items, xyz, dsm_xyz, float(cfg["cell_m"])) if cfg["enabled"] and len(items) > 1 else None
    if grid is None:
        return {}
    reach = float(cfg["seam_gap_m"]) + grid.cell
    cells = [np.argwhere(grid.owner == number) for number in range(len(items))]
    trees = [cKDTree(grid.centres(own)) if len(own) else None for own in cells]
    size = [len(own) for own in cells]
    higher: dict[int, dict[int, float]] = {}
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            if trees[a] is None or trees[b] is None or items[a].footprint.distance(items[b].footprint) > reach:
                continue
            distance, near = trees[b].query(trees[a].data, distance_upper_bound=reach)
            close = np.isfinite(distance)
            if close.sum() < 4:
                continue
            step = float(np.median(grid.height[tuple(cells[a][close].T)]) - np.median(grid.height[tuple(cells[b][near[close]].T)]))
            first = a if (step > 0 if abs(step) > 0.3 else size[a] >= size[b]) else b
            higher.setdefault(b if first == a else a, {})[first] = abs(step)
    return higher


def far_below(number: int, higher: Mapping[int, Mapping[int, float]], step_m: float = 0.5) -> set[int]:
    """The touching neighbours whose roof lies clearly below the roof of ``number``: their (coarse) outlines do not
    limit it, they end at its wall themselves."""
    return {lower for lower, firsts in higher.items() if firsts.get(number, 0.0) > step_m}


def in_order(count: int, higher: Mapping[int, Mapping[int, float]]) -> list[int]:
    """Positions 0..count-1, every one after the ones it depends on (a circle is cut where it is met), else unchanged."""
    order: list[int] = []
    state: dict[int, int] = {}

    def visit(number: int) -> None:
        if state.get(number):
            return
        state[number] = 1
        for first in higher.get(number, {}):
            visit(first)
        order.append(number)

    for number in range(count):
        visit(number)
    return order


def ground_footprint(model) -> object:
    """The plan area enclosed by the walls of a building mesh (its bottom faces)."""
    vertices, faces = np.asarray(model.vertices, dtype=float), np.asarray(model.faces, dtype=int)
    bottom = faces[np.asarray(model.face_roles) == 0]
    if not len(bottom):
        return Polygon()
    triangles = shapely.polygons(vertices[bottom][:, :, :2])
    triangles = triangles[shapely.area(triangles) > 1e-9]
    return shapely.union_all(triangles).buffer(0.002, join_style=2).buffer(-0.002, join_style=2).simplify(0.001) if len(triangles) else Polygon()


@dataclass
class Seam:
    """The finished higher neighbours of a building: it ends at their walls, below their roof overhang."""

    roof: object
    walls: object
    triangles: np.ndarray
    gap_m: float
    models: tuple = ()

    def underside(self, xy: np.ndarray) -> np.ndarray:
        """Lowest roof face of the neighbours above each position (nan = none): the soffit of the overhang."""
        a, b, c = (self.triangles[:, k, :2] for k in range(3))
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        result = np.full(len(xy), np.nan)
        for index, (x, y) in enumerate(np.asarray(xy, dtype=float)[:, :2]):
            with np.errstate(divide="ignore", invalid="ignore"):
                u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (y - a[:, 1]) * (c[:, 0] - a[:, 0])) / det
                v = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0])) / det
            hit = np.isfinite(u) & np.isfinite(v) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            if hit.any():
                z = self.triangles[hit, :, 2]
                result[index] = float((z[:, 0] + u[hit] * (z[:, 1] - z[:, 0]) + v[hit] * (z[:, 2] - z[:, 0])).min())
        return result


def seam_of(models: list, footprint, settings: Mapping[str, object] | None = None) -> Seam | None:
    """The :class:`Seam` of the built ``models`` near ``footprint`` (None: no neighbour)."""
    from samcloud.buildings.canopies import roof_footprint

    gap = float(separation_settings(settings)["seam_gap_m"])
    roofs, walls, triangles, near = [], [], [], []
    for model in models:
        if model is None or model.status == "failed" or not len(model.faces):
            continue
        roof = roof_footprint(model.vertices, model.faces, model.face_roles)
        if roof.is_empty or footprint.distance(roof) > gap:
            continue
        roofs.append(roof)
        near.append(model)
        walls.append(ground_footprint(model))
        triangles.append(np.asarray(model.vertices, float)[np.asarray(model.faces, int)[np.asarray(model.face_roles) == 2]])
    return Seam(unary_union(roofs), unary_union(walls), np.concatenate(triangles), gap, tuple(near)) if roofs else None


def _polygons(shape) -> list[Polygon]:
    return [part for part in getattr(shape, "geoms", [shape]) if isinstance(part, Polygon) and not part.is_empty]


def largest_part(shape) -> Polygon:
    parts = _polygons(shape)
    return max(parts, key=lambda part: part.area) if parts else Polygon()


def keeps_together(outline, parts: list[dict], wing_m2: float = 10.0) -> list[dict]:
    """The open ``parts`` (records with an ``outline``) that can be cut out of a building without cutting off a wing of
    it: only the largest rest is built again, a wing behind a covered passage would be gone."""
    kept: list[dict] = []
    for part in sorted(parts, key=lambda item: Polygon(item["outline"]).area):
        cut = unary_union([Polygon(item["outline"]) for item in (*kept, part)]).buffer(0.05, join_style=2)
        rest = sorted((piece.area for piece in _polygons(outline.difference(cut))), reverse=True)
        if len(rest) < 2 or rest[1] < wing_m2:
            kept.append(part)
    return [part for part in parts if part in kept]


def own_chimneys(chimneys: list[dict], dsm_xyz: np.ndarray, seam=None, pipe_above_m: float = 1.0) -> list[dict]:
    """``chimneys`` without the ones a roof step feigns along the border of a separated building: a body no cloud point
    carries, one that does not rise above the neighbour's roof beside it, and a facade pipe that does not rise above
    every roof around it (its own roof ends there, the step up is the neighbour or the next roof)."""
    dsm = np.asarray(dsm_xyz, dtype=float).reshape(-1, 3)
    kept = []
    for item in chimneys:
        centre, top = np.asarray(item["center"][:2], dtype=float), float(item["top_z"])
        if item.get("source") == "facade_pipe":
            around = dsm[(np.abs(dsm[:, :2] - centre) <= 2.0).all(axis=1), 2]
            if len(around) >= 10 and top - float(np.percentile(around, 90)) < pipe_above_m:
                continue
        elif "support" not in item:
            continue
        if seam is not None and seam.roof.distance(Point(centre)) < 1.0:
            near = dsm[(np.hypot(*(dsm[:, :2] - centre).T) <= 2.0) & shapely.contains_xy(seam.roof, dsm[:, 0], dsm[:, 1]), 2]
            if len(near) >= 10 and top < float(np.percentile(near, 90)) + 0.3:
                continue
        kept.append(item)
    return kept


def without_spikes(shape: Polygon, width_m: float = 0.5) -> Polygon:
    """``shape`` without parts narrower than ``width_m`` that end in the open (corners sharper than about 25 degrees);
    the same object when there are none."""
    half = width_m / 2.0
    opened = largest_part(shape.buffer(-half, join_style=2, mitre_limit=5.0).buffer(half, join_style=2, mitre_limit=5.0).intersection(shape))
    if opened.is_empty or opened.area < 0.8 * shape.area:
        return shape
    spikes = [part for part in _polygons(shape.difference(opened)) if part.hausdorff_distance(opened) > width_m]
    if not spikes:
        return shape
    rest = largest_part(shape.difference(unary_union(spikes).buffer(0.01, join_style=2)))
    rest = Polygon(rest.exterior).simplify(0.03)
    return rest if rest.is_valid and not rest.is_empty else shape


def bridged(shape, walls, gap_m: float):
    """``shape`` continued to parallel ``walls`` across a gap of at most ``gap_m`` (the walls themselves stay out)."""
    joined = unary_union([shape, walls])
    closed = joined.buffer(gap_m / 2.0 + 0.01, join_style=2).buffer(-gap_m / 2.0 - 0.01, join_style=2)
    return unary_union([shape, closed.difference(walls).intersection(shape.buffer(gap_m + 0.02, join_style=2))]).difference(walls)


def beside(footprint: Polygon, seam: Seam) -> Polygon:
    """The part of an outline the higher neighbours leave free (their roofs hide the rest)."""
    if footprint.intersection(seam.roof).area < 1e-3:
        return footprint
    return Polygon(largest_part(footprint.difference(seam.roof).buffer(-0.1, join_style=2).buffer(0.1, join_style=2).intersection(footprint)
                            .difference(seam.roof)).exterior)


def up_to_walls(footprint: Polygon, seam: Seam, roof_height, dsm_xyz: np.ndarray | None = None) -> Polygon:
    """``footprint`` with every edge that faces a higher neighbour drawn straight on to that neighbour's wall.

    Only over what the overhang hides, below its soffit (``roof_height(xy)`` = this roof), and over strips in front of the
    neighbour the DSM shows as roof: an alley, where the DSM drops, stays open.  Unchanged without such an edge."""
    ring = np.asarray(footprint.exterior.coords)[:, :2]
    if not footprint.exterior.is_ccw:
        ring = ring[::-1]
    dsm = np.asarray(dsm_xyz, dtype=float) if dsm_xyz is not None else np.empty((0, 3))
    added = []
    for first, second in zip(ring[:-1], ring[1:]):
        length = float(np.linalg.norm(second - first))
        if length < 0.3:
            continue
        along = (second - first) / length
        outward = np.array((along[1], -along[0]))
        edge = shapely.LineString((first, second))
        reach = Polygon((first, second, second + outward * seam.gap_m, first + outward * seam.gap_m))
        for wall in getattr(reach.intersection(seam.walls), "geoms", [reach.intersection(seam.walls)]):
            if not isinstance(wall, Polygon) or wall.area < 1e-4:
                continue
            behind = (np.asarray(wall.exterior.coords)[:, :2] - first) @ np.column_stack((along, outward))
            low, high = float(behind[:, 0].min()), float(behind[:, 0].max())
            if high - low < 0.3:
                continue
            strip = Polygon((first + along * low, first + along * high, first + along * high + outward * seam.gap_m, first + along * low + outward * seam.gap_m))
            for part in _polygons(strip.difference(seam.walls)):
                if part.area < 1e-3 or part.buffer(0.005).intersection(edge).length < 0.3 or part.distance(seam.walls) > 0.005:
                    continue
                here = np.array([(1 - t) * (first + along * low) + t * (first + along * high) - 0.05 * outward for t in (0.1, 0.5, 0.9)])
                roof = float(np.nanmedian(roof_height(here))) if np.isfinite(roof_height(here)).any() else np.nan
                if not np.isfinite(roof):
                    continue
                # clear of the soffit everywhere: a roof that meets the overhang at its height ends there, or it would be drawn twice
                x0, y0, x1, y1 = part.bounds
                gx, gy = np.meshgrid(np.linspace(x0, x1, 12), np.linspace(y0, y1, 12))
                spots = np.vstack((np.column_stack((gx.ravel(), gy.ravel())), [part.representative_point().coords[0]]))
                spots = spots[shapely.contains_xy(part, spots[:, 0], spots[:, 1])]
                under, own = seam.underside(spots), roof_height(spots)
                if (np.isfinite(under) & np.isfinite(own)).any() and np.nanmin(under - own) < CLEAR_BELOW_M:
                    continue
                open_part = part.difference(seam.roof.buffer(0.15))
                if open_part.area > 0.05 * part.area:  # not hidden by the overhang: the DSM must show this roof there
                    seen = dsm[shapely.contains_xy(open_part, dsm[:, 0], dsm[:, 1])] if len(dsm) else dsm
                    if len(seen) < 3 or float(np.mean(seen[:, 2] < roof - 0.5)) > 0.3:
                        continue
                added.append(part)
    if not added:
        return footprint
    # a millimetre of overlap joins the strips to the edges they were drawn from; it is taken off again at the walls
    joined = largest_part(unary_union([footprint, *(part.buffer(0.002, join_style=2) for part in added)]))
    trimmed = largest_part(Polygon(joined.exterior).simplify(0.005).difference(seam.walls))
    # a wedge left between an edge and a wall that runs away from it is no roof: only what is half a metre wide stays
    broad = trimmed.buffer(-0.25, join_style=2).buffer(0.25, join_style=2).intersection(trimmed)
    trimmed = largest_part(unary_union([footprint.difference(seam.walls), broad.buffer(0.002, join_style=2).intersection(trimmed)]).simplify(0.005))
    return Polygon(trimmed.exterior) if not trimmed.is_empty and trimmed.is_valid else footprint


def on_seam(ring: np.ndarray, seam: Seam, tolerance: float = 0.02) -> np.ndarray:
    """Which edges of a closed ring lie on a wall or roof edge of the higher neighbours."""
    border = unary_union([seam.walls.boundary, seam.roof.boundary]).buffer(tolerance)
    return np.array([border.covers(shapely.LineString((first, second))) for first, second in zip(ring, np.roll(ring, -1, axis=0))])
