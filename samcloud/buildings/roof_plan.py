# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roof partition drawn with lines (``buildings.roof.line_plan``): straight eaves, ridges and steps, few clear faces.

The raster partition (:func:`samcloud.buildings.partition.partition_from_raster`) starts from label regions and has to
straighten their staircase afterwards.  Here every roof edge is a line from the start:

1. roof planes that only differ by noise become one plane: neighbouring regions without a measured height step between
   them and without a real change of slope (gravel, drainage falls, sagging) are fitted together;
2. candidate lines: exact plane intersections (ridge, hip, valley), straight pieces of the region borders in the
   directions of the building, moved to the measured height step, circles where a border is round, and the outline;
   nearly equal lines are one line;
3. the lines cut the footprint into cells, a graph cut (alpha expansion) gives every cell the plane its DSM points lie
   in and pays for every metre of edge: a small tooth or splinter costs more than it explains;
4. cells of one plane are joined; neighbours share exactly the same vertices, so the solid stays closed.

The caller keeps the raster partition when the result is not at least as close to the measured roof
(:mod:`samcloud.buildings.roof_choice`).
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, split, unary_union

from samcloud.buildings.outline_clean import fit_circle
from samcloud.buildings.partition import Partition, _adjacency, _label_image
from samcloud.buildings.straighten import (
    _chains, _drop_collinear, _key, _node_rings, _plane_heights, _plane_xy_line, _polyline_length, _step_refiner,
    dominant_directions, fit_straight_pieces, straighten_partition, straighten_settings,
)
from samcloud.drone.contracts import RoofPlane

MIN_STEP_M = 0.10          # a height step below this (median along the border) is noise, not a roof edge
STEP_SHARE = 0.6           # ... and the step must show along this share of the border
MIN_CREASE_DEG = 4.0       # planes meeting without a step are two roof faces only when their slopes differ this much
MERGE_LOSS_M = (0.02, 0.04)  # one plane instead of two may miss the DSM by this much more (median, 90th percentile)
FOLD_LOSS_M = (0.06, 0.12)   # ... and this much more when folds may explain the rest
EDGE_COST_M2 = 0.12        # graph cut: one metre of roof edge costs as much as this volume (m3 per m) between roof and DSM
CREASE_COST_SHARE = 0.2    # ... and this share of it where two planes meet at the same height (ridge, valley, fold)
STEP_COST_SHARE = 0.5      # ... this share along a measured height step
MAX_CUT_LOSS_M = 0.01      # when the lines miss the DSM by this much more than the raster regions (median), all edges cost ...
CALM_COST_SHARE = 0.4      # ... this share and the cut is made again
NOISE_M = 0.03             # DSM deviations below this cost nothing
MAX_ERROR_M = 0.6          # one DSM cell costs at most this deviation (clutter, vegetation)
LINE_MERGE_M = 0.3         # parallel candidate lines closer than this are one line
LINE_EXTEND_M = 3.0        # candidate lines run on this far past their ends to meet their neighbours
MAX_LINES = 160
MIN_FACE_M2 = 1.0          # smaller roof faces ...
MIN_FACE_WIDTH_M = 0.45    # ... or thinner ones (2 area / perimeter) join a neighbour
SHORT_EDGE_M = 0.6         # corners closer than this become one corner ...
RAGGED_PER_M = 0.05        # an outline with more short edges than this per metre is drawn anew
TIDY_AREA_M2 = 0.15        # ... when no more roof area than this changes its face
FOLD_MIN_ERROR_M = 0.05    # a face this far off its plane (median) is tried as a surface folded along parallel lines ...
FOLD_MIN_BINS = 6          # ... with strips of at least this many 0.25 m bins, ...
FOLD_PRICE = 0.004         # ... a price per strip (m2 squared error x m) ...
FOLD_GAIN = 0.75           # ... and at most this share of the error left
CIRCLE_RMS_M = 0.12        # a border this close to a circle over at least CIRCLE_MIN_DEG is drawn as an arc (5 % of the radius: no square)
CIRCLE_MIN_DEG = 120.0
BOX_MIN_RISE_M = 0.35      # a small body (lift head, dormer, unit) at least this high above its roof face ...
BOX_MIN_M2 = 0.8           # ... and this large ...
BOX_FLAT_M = 0.2           # ... whose cells lie this close to one top plane (a domed skylight does, a bush does not) ...
BOX_FLAT_SHARE = 0.7       # ... with this share ...
BOX_LEVEL_SHARE = 0.25     # ... with at most this share of the roof around it at the same height (it stands free) ...
BOX_FILL = 0.65            # ... and filling this share of its rectangle is drawn as a box


def _fit(points: np.ndarray, like: RoofPlane) -> RoofPlane | None:
    """Robust plane z = a x + b y + c (least squares, twice without the points far off)."""
    centre = points[:, :2].mean(axis=0)
    design = np.column_stack((points[:, :2] - centre, np.ones(len(points))))
    keep = np.ones(len(points), dtype=bool)
    solution = None
    for _round in range(3):
        if keep.sum() < 12:
            break
        solution, *_ = np.linalg.lstsq(design[keep], points[keep, 2], rcond=None)
        residual = np.abs(points[:, 2] - design @ solution)
        keep = residual <= max(0.08, 3.0 * float(np.median(residual)))
    if solution is None:
        return None
    a, b, c = float(solution[0]), float(solution[1]), float(solution[2] - solution[:2] @ centre)
    normal = np.array([-a, -b, 1.0]) / math.sqrt(a * a + b * b + 1.0)
    return RoofPlane(normal, float(-c * normal[2]), np.flatnonzero(keep), float(np.sqrt(np.mean(residual[keep] ** 2))),
                     building_id=like.building_id, slope_deg=math.degrees(math.atan(math.hypot(a, b))))


def _slope_angle(first: RoofPlane, second: RoofPlane) -> float:
    return math.degrees(math.acos(float(np.clip(abs(np.asarray(first.normal) @ np.asarray(second.normal)), -1.0, 1.0))))


def _border_step(labels: np.ndarray, zimg: np.ndarray, first: int, second: int) -> tuple[float, float, int]:
    """(median height step, share of the border showing it, border pixels) between two regions of a label image.

    The step is read on both sides of the border 1..4 pixels away, less the slope each side has on its own."""
    steps = []
    for axis in (0, 1):
        a, b = np.moveaxis(labels, axis, 0), np.moveaxis(zimg, axis, 0)
        if a.shape[0] < 9:
            continue
        for low, high in ((first, second), (second, first)):
            row, col = np.nonzero((a[4:-4] == low) & (a[5:-3] == high))
            row += 4
            if not len(row):
                continue
            left = b[row - 1, col], b[row - 3, col]
            right = b[row + 2, col], b[row + 4, col]
            same = (a[row - 3, col] == low) & (a[row + 4, col] == high)
            # height of both sides continued to the border
            jump = (right[0] - 0.75 * (right[1] - right[0])) - (left[0] + 0.75 * (left[0] - left[1]))
            value = (jump if low == first else -jump)[same]
            steps.append(value[np.isfinite(value)])
    values = np.concatenate(steps) if steps else np.empty(0)
    if len(values) < 3:
        return 0.0, 0.0, len(values)
    middle = float(np.median(values))
    return middle, float(np.mean(np.abs(values) * np.sign(values * middle) >= 0.7 * MIN_STEP_M)), len(values)


def merge_noise_regions(labels: np.ndarray, zimg: np.ndarray, planes: list[RoofPlane], points, loss=MERGE_LOSS_M) -> tuple[np.ndarray, list[RoofPlane]]:
    """Join neighbouring regions that are one roof face: no measured step between them, no real change of slope, and one
    plane explains both nearly as well as two.  ``points(mask)`` gives the DSM points of a region."""
    labels, planes = labels.copy(), list(planes)
    rejected: set = set()
    while True:
        pairs: dict = {}
        for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:])):
            both = (a != b) & (a >= 0) & (b >= 0) & (a < len(planes)) & (b < len(planes))
            low, high = np.minimum(a[both], b[both]), np.maximum(a[both], b[both])
            for key, count in zip(*np.unique(low * 10_000 + high, return_counts=True), strict=True):
                pairs[(int(key) // 10_000, int(key) % 10_000)] = pairs.get((int(key) // 10_000, int(key) % 10_000), 0) + int(count)
        merged = False
        for (first, second), _count in sorted(pairs.items(), key=lambda item: -item[1]):
            if (first, second) in rejected or _slope_angle(planes[first], planes[second]) >= MIN_CREASE_DEG:
                continue
            step, share, _pixels = _border_step(labels, zimg, first, second)
            if abs(step) >= MIN_STEP_M and share >= STEP_SHARE:
                rejected.add((first, second))
                continue
            one, two = points(labels == first), points(labels == second)
            both = np.vstack((one, two))
            joint = _fit(both, planes[first]) if len(both) >= 12 else None
            if joint is None:
                rejected.add((first, second))
                continue
            apart = np.concatenate((np.abs(one[:, 2] - _plane_heights(planes[first], one[:, :2])), np.abs(two[:, 2] - _plane_heights(planes[second], two[:, :2]))))
            together = np.abs(both[:, 2] - _plane_heights(joint, both[:, :2]))
            if (np.median(together) > np.median(apart) + loss[0]
                    or np.percentile(together, 90) > np.percentile(apart, 90) + loss[1]):
                rejected.add((first, second))
                continue
            labels[labels == second] = first
            planes[first] = joint
            rejected = {pair for pair in rejected if first not in pair and second not in pair}
            merged = True
            break
        if not merged:
            return labels, planes


def fold_plane(points: np.ndarray, plane: RoofPlane, directions: list[float]) -> tuple[np.ndarray, list[float], list[RoofPlane]] | None:
    """A face whose DSM is folded along parallel lines (drainage falls, shed or trough roofs): ``(unit vector across the
    folds, fold positions, planes between them)``, or None when folds do not explain it clearly better than one plane."""
    rest = points[:, 2] - _plane_heights(plane, points[:, :2])
    near = np.abs(rest) <= MAX_ERROR_M
    points, rest = points[near], rest[near]
    flat = float(np.median(np.abs(rest))) if len(rest) else 0.0
    if flat < FOLD_MIN_ERROR_M:
        return None
    best = None
    for angle in directions:
        across = np.array((-math.sin(angle), math.cos(angle)))
        s = points[:, :2] @ across
        low = float(s.min())
        bins = ((s - low) / 0.25).astype(int)
        used = np.flatnonzero(np.bincount(bins) >= 8)
        if len(used) < 2 * FOLD_MIN_BINS:
            continue
        order = np.argsort(bins, kind="stable")
        parts = np.split(rest[order], np.cumsum(np.bincount(bins))[:-1])
        x, y = low + (used + 0.5) * 0.25, np.array([np.median(parts[index]) for index in used])
        # dynamic programme: straight profile pieces of at least FOLD_MIN_BINS bins, a fixed price per piece
        sums = np.vstack((np.zeros(6), np.cumsum(np.column_stack((np.ones(len(x)), x - low, y, (x - low) ** 2, (x - low) * y, y * y)), axis=0)))
        cost, cut = np.full(len(x) + 1, np.inf), np.zeros(len(x) + 1, dtype=int)
        cost[0] = 0.0
        for end in range(FOLD_MIN_BINS, len(x) + 1):
            start = np.arange(0, end - FOLD_MIN_BINS + 1)
            n, sx, sy, sxx, sxy, syy = (sums[end] - sums[start]).T
            slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
            total = cost[start] + (syy - (sy - slope * sx) / n * sy - slope * sxy) * 0.25 + FOLD_PRICE
            cut[end] = int(start[np.argmin(total)])
            cost[end] = float(total.min())
        limits = [len(x)]
        while limits[-1] > 0:
            limits.append(int(cut[limits[-1]]))
        limits.reverse()
        folds = [float(x[at - 1] + x[at]) / 2.0 for at in limits[1:-1]] if np.isfinite(cost[-1]) else []
        while folds:  # one continuous profile through all strips; bends too weak to be a roof edge go, the weakest first
            design = np.column_stack((np.ones(len(x)), x, *(np.maximum(0.0, x - at) for at in folds)))
            solution, *_ = np.linalg.lstsq(design, y, rcond=None)
            weakest = int(np.argmin(np.abs(solution[2:])))
            if abs(solution[2 + weakest]) >= math.tan(math.radians(MIN_CREASE_DEG)):
                break
            folds.pop(weakest)
        if not folds:
            continue
        slopes = solution[1] + np.concatenate(([0.0], np.cumsum(solution[2:])))
        bases = solution[0] - np.concatenate(([0.0], np.cumsum(solution[2:] * folds)))
        piece = np.searchsorted(folds, s)
        error = float(np.median(np.abs(rest - slopes[piece] * s - bases[piece])))
        if best is None or error < best[0]:
            best = (error, across, folds, list(zip(slopes.tolist(), bases.tolist(), strict=True)))
    if best is None or best[0] > FOLD_GAIN * flat:
        return None
    _error, across, folds, fits = best
    normal = np.asarray(plane.normal, float)
    base = np.array((-normal[0] / normal[2], -normal[1] / normal[2], -float(plane.d) / normal[2]))
    planes = []
    for slope, offset in fits:
        a, b = base[:2] + slope * across
        unit = np.array((-a, -b, 1.0)) / math.sqrt(a * a + b * b + 1.0)
        planes.append(replace(plane, normal=unit, d=float(-(base[2] + offset) * unit[2]), slope_deg=math.degrees(math.atan(math.hypot(a, b)))))
    return across, folds, planes


def _boxes(zimg: np.ndarray, labels: np.ndarray, planes: list[RoofPlane], grid: tuple[np.ndarray, np.ndarray], across: np.ndarray, *, resolution: float,
           max_area_m2: float, own_bodies) -> tuple[list[tuple[Polygon, RoofPlane]], np.ndarray]:
    """Small raised bodies as rectangles in the building direction ``across`` with their top plane, and ``labels`` with
    the roof face below them (raster regions that small lose a side or two in the graph cut).  ``own_bodies``: centres of
    elements modelled apart (chimneys), left out here."""
    from scipy import ndimage

    below, reach = labels.copy(), math.sqrt(max_area_m2) / resolution / 2.0
    offset = np.arange(-int(reach), int(reach) + 1)
    disc = np.hypot(offset[:, None], offset[None, :]) <= reach  # fits into a face wider than such a body, whatever its direction
    for index, plane in enumerate(planes):
        mine = labels == index
        others = (labels >= 0) & ~mine
        if not mine.any() or not others.any():
            continue
        # how far the plane lies above the nearest other face; a body near a ridge took the plane of the other roof side
        nearest = ndimage.distance_transform_edt(~others, return_distances=False, return_indices=True)
        hosts = labels[nearest[0], nearest[1]]
        above = np.full(labels.shape, -np.inf)
        for host in np.unique(hosts[mine]):
            at = mine & (hosts == host)
            xy = np.column_stack((grid[0][at], grid[1][at]))
            above[at] = _plane_heights(plane, xy) - _plane_heights(planes[host], xy)
        face = ndimage.binary_opening(mine, structure=disc)
        raised = ~face & (above > BOX_MIN_RISE_M)
        parts, _count = ndimage.label(ndimage.binary_opening(raised, structure=np.ones((3, 3), dtype=bool)))
        for number, window in enumerate(ndimage.find_objects(parts), start=1):
            window = tuple(slice(max(item.start - 3, 0), item.stop + 3) for item in window)
            part = parts[window] == number
            joint = above[window][ndimage.binary_dilation(part, iterations=3) & mine[window] & ~raised[window]]
            # a bay of a higher roof is no body of its own: at its joint the plane lies above the other face as well
            if part.sum() * resolution ** 2 < max_area_m2 and not (len(joint) and np.median(joint) > BOX_MIN_RISE_M):
                below[window][part] = np.bincount(hosts[window][part]).argmax()
    rise = np.full(zimg.shape, np.nan)
    for index, plane in enumerate(planes):
        mine = (below == index) & np.isfinite(zimg)
        rise[mine] = zimg[mine] - _plane_heights(plane, np.column_stack((grid[0][mine], grid[1][mine])))
    raised = ndimage.binary_opening(np.nan_to_num(rise, nan=0.0) > BOX_MIN_RISE_M, structure=np.ones((3, 3), dtype=bool))
    blobs, _count = ndimage.label(raised)
    axes, result = np.array((across, (-across[1], across[0]))), []
    for number, window in enumerate(ndimage.find_objects(blobs), start=1):
        window = tuple(slice(max(item.start - 3, 0), item.stop + 3) for item in window)
        cells = blobs[window] == number
        area = float(cells.sum()) * resolution ** 2
        xy, heights = np.column_stack((grid[0][window][cells], grid[1][window][cells])), zimg[window][cells]
        low, high = np.percentile(xy @ axes.T, 2, axis=0) - resolution / 2, np.percentile(xy @ axes.T, 98, axis=0) + resolution / 2
        rectangle = Polygon([np.array(corner) @ axes for corner in ((low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1]))])
        if not BOX_MIN_M2 <= rectangle.area < max_area_m2 or min(high - low) < SHORT_EDGE_M or area < BOX_FILL * rectangle.area or any(rectangle.buffer(0.2).contains(shapely.Point(body[:2])) for body in own_bodies):
            continue
        round_body = fit_circle(xy[~ndimage.binary_erosion(np.pad(cells, 1))[1:-1, 1:-1][cells]])
        if round_body is not None and round_body[2] <= 0.05 * round_body[1]:
            continue  # its border is drawn as an arc
        host = planes[int(np.bincount(below[window][cells]).argmax())]
        tops = [_fit(np.column_stack((xy, heights)), host), replace(host, normal=np.array((0.0, 0.0, 1.0)), d=-float(np.median(heights)), slope_deg=0.0)]
        errors = [np.abs(heights - _plane_heights(top, xy)) if top is not None else np.full(len(xy), np.inf) for top in tops]
        best = 0 if np.median(errors[0]) < 0.7 * np.median(errors[1]) else 1  # flat unless the slope is measured
        ring = ndimage.binary_dilation(cells, iterations=3) & ~ndimage.binary_dilation(cells) & np.isfinite(zimg[window])
        level = np.abs(zimg[window][ring] - _plane_heights(tops[best], np.column_stack((grid[0][window][ring], grid[1][window][ring])))) <= BOX_FLAT_M
        if len(level) and level.mean() > BOX_LEVEL_SHARE:
            continue  # the edge strip of a neighbouring face
        if float(np.mean(errors[best] <= BOX_FLAT_M)) >= BOX_FLAT_SHARE:
            result.append((rectangle, tops[best]))
    return result, below


def _region_chains(labels: np.ndarray, transform) -> tuple[list, dict, list[int]]:
    """Borders between the regions of a label image as polylines with their two region ids."""
    from rasterio import features

    rings, owners_label = [], []
    pos: dict = {}
    for geometry, value in features.shapes(labels.astype(np.int32), transform=transform, connectivity=4):
        polygon = shapely.geometry.shape(geometry)
        for ring in (polygon.exterior, *polygon.interiors):
            keys = []
            for point in np.asarray(ring.coords[:-1], dtype=float):
                pos.setdefault(_key(point), point)
                keys.append(_key(point))
            rings.append(keys)
            owners_label.append(int(value))
    found = _chains(_node_rings(rings, pos, 1e-6), pos)
    return (found[0] if found else []), pos, owners_label


class _Lines:
    """Candidate segments; nearly equal ones are one line (the first, stronger one wins)."""

    def __init__(self) -> None:
        self.items: list[list] = []  # [point, direction, start, end]

    def add(self, first, second, *, exact: bool = False) -> None:
        first, second = np.asarray(first, float), np.asarray(second, float)
        length = float(np.linalg.norm(second - first))
        if length < 0.3:
            return
        for item in self.items:  # ``exact`` (a ridge): only the very same line is joined
            normal = np.array((-item[1][1], item[1][0]))
            if max(abs(float((first - item[0]) @ normal)), abs(float((second - item[0]) @ normal))) > (0.02 if exact else LINE_MERGE_M):
                continue
            if abs(float((second - first) @ item[1])) < 0.98 * length:
                continue
            low, high = sorted((float((first - item[0]) @ item[1]), float((second - item[0]) @ item[1])))
            if low <= item[3] + 2 * LINE_EXTEND_M and high >= item[2] - 2 * LINE_EXTEND_M:
                item[2], item[3] = min(item[2], low), max(item[3], high)
                return
        self.items.append([first, (second - first) / length, 0.0, length])

    def geometries(self) -> list[LineString]:
        return [LineString((p + (a - LINE_EXTEND_M) * d, p + (b + LINE_EXTEND_M) * d)) for p, d, a, b in self.items[:MAX_LINES]]


def _circle(points: np.ndarray) -> Polygon | None:
    """The circle a round border follows (32+ facets), or None."""
    fitted = fit_circle(points) if len(points) >= 12 else None
    if fitted is None:
        return None
    centre, radius, rms = fitted
    if rms > min(CIRCLE_RMS_M, 0.05 * radius) or not 0.8 <= radius <= 60.0:
        return None
    angle = np.unwrap(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))
    if math.degrees(float(np.ptp(angle))) < CIRCLE_MIN_DEG:
        return None
    count = max(32, min(72, int(2 * math.pi * radius / 0.5)))
    turn = np.arange(count) * 2 * math.pi / count
    return Polygon(centre + radius * np.column_stack((np.cos(turn), np.sin(turn))))


def _graph_cut(cost: np.ndarray, pairs: np.ndarray, weights: np.ndarray, start: np.ndarray, rounds: int = 4) -> np.ndarray:
    """Alpha expansion (Potts model) with integer capacities; ``cost`` (cells, labels), ``weights`` per neighbour pair."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    cells, labels = cost.shape
    scale = 2_000.0
    fixed = np.minimum(np.rint(cost * scale), 2e8).astype(np.int64)
    edge = np.maximum(1, np.rint(weights * scale)).astype(np.int64)
    current = start.copy()
    index = np.arange(cells)
    i, j = pairs[:, 0], pairs[:, 1]

    def energy(state: np.ndarray) -> int:
        return int(fixed[index, state].sum() + edge[state[i] != state[j]].sum())

    best = energy(current)
    for _round in range(rounds):
        changed = False
        for alpha in range(labels):
            # source side = keeps its label, sink side = takes alpha
            keep_cost, take_cost = fixed[index, current].copy(), fixed[:, alpha].copy()
            a, b = (np.where(current[i] == alpha, 0, edge)), (np.where(current[j] == alpha, 0, edge))
            differ = np.where(current[i] != current[j], edge, 0)
            # E(keep,keep)=differ, E(keep,take)=a, E(take,keep)=b, E(take,take)=0 (submodular: differ <= a + b)
            np.add.at(keep_cost, i, a)
            np.add.at(keep_cost, j, differ - a)
            link = a + b - differ
            low = np.minimum(keep_cost, take_cost)
            keep_cost, take_cost = keep_cost - low, take_cost - low
            source, sink = cells, cells + 1
            # j keeps while i takes costs ``link``
            rows = np.concatenate((np.full(cells, source), index, j))
            cols = np.concatenate((index, np.full(cells, sink), i))
            data = np.concatenate((take_cost, keep_cost, link))
            graph = coo_matrix((np.minimum(data, 2 ** 30), (rows, cols)), shape=(cells + 2, cells + 2)).tocsr().astype(np.int32)
            flow = maximum_flow(graph, source, sink, method="dinic").flow
            residual = graph - flow
            residual.data[residual.data < 0] = 0
            residual.eliminate_zeros()
            reached = np.zeros(cells + 2, dtype=bool)
            reached[breadth_first_order(residual, source, return_predecessors=False)] = True
            trial = np.where(reached[:cells], current, alpha)
            value = energy(trial)
            if value < best:
                current, best, changed = trial, value, True
        if not changed:
            break
    return current


def _neighbours(cells: list[Polygon], creases: list, steps: list) -> tuple[np.ndarray, np.ndarray]:
    """Neighbouring cells and the price of an edge between them; on a measured ridge, fold or step it is cheaper."""
    tree = shapely.STRtree(cells)
    first, second = tree.query(cells, predicate="touches")
    keep = first < second
    first, second = first[keep], second[keep]
    array = np.asarray(cells, dtype=object)
    border = shapely.intersection(array[first], array[second])
    shared = shapely.length(border)
    keep = shared > 1e-6
    price = shared * EDGE_COST_M2
    middle = shapely.centroid(border)
    share = np.ones(len(price))
    for measured, near, value in ((steps, LINE_MERGE_M, STEP_COST_SHARE), (creases, 0.02, CREASE_COST_SHARE)):
        if measured:
            share[shapely.distance(middle, unary_union([LineString(item) for item in measured])) <= near] = value
    price *= share
    return np.column_stack((first[keep], second[keep])), price[keep]


def _slice_holes(polygon: Polygon, direction: float) -> list[Polygon]:
    """Simple polygons without holes: cuts along the building direction through every hole."""
    parts = [polygon]
    vector = np.array((math.cos(direction), math.sin(direction)))
    for _round in range(2 * len(polygon.interiors) + 1):
        index = next((k for k, part in enumerate(parts) if part.interiors), None)
        if index is None:
            return parts
        part = parts.pop(index)
        middle = np.asarray(Polygon(part.interiors[0]).centroid.coords[0])
        reach = math.hypot(part.bounds[2] - part.bounds[0], part.bounds[3] - part.bounds[1]) + 1.0
        parts += [item for item in split(part, LineString((middle - reach * vector, middle + reach * vector))).geoms if isinstance(item, Polygon)]
    raise ValueError("holes could not be cut open")


def _share_corners(shapes: list[Polygon]) -> list[Polygon]:
    """Every corner on a neighbour's edge becomes a corner of the neighbour too (cuts through holes end on edges)."""
    corners = np.unique(np.vstack([np.asarray(shape.exterior.coords[:-1]) for shape in shapes]), axis=0)
    tree = shapely.STRtree(shapely.points(corners))
    result = []
    for shape in shapes:
        ring = []
        for first, second in zip(np.asarray(shape.exterior.coords[:-1]), np.asarray(shape.exterior.coords[1:]), strict=True):
            on = corners[tree.query(LineString((first, second)), predicate="dwithin", distance=2e-4)]
            along = (on - first) @ (second - first) / float((second - first) @ (second - first))
            ring += [first, *on[np.argsort(along)][(np.sort(along) > 1e-4) & (np.sort(along) < 1 - 1e-4)]]
        result.append(Polygon(ring))
    return result


def _tidy(shapes: list[Polygon]) -> list[Polygon]:
    """Edges under SHORT_EDGE_M go: the two edges beside them meet in one corner, or a small jog moves onto its neighbour
    line.  Corners are shared by the faces, so all of them move together; TIDY_AREA_M2 bounds what may change."""
    place: dict = {}
    rings = []
    for shape in shapes:
        ring = []
        for point in np.asarray(shape.exterior.coords[:-1]):
            place.setdefault(_key(point), point)
            ring.append(_key(point))
        rings.append(ring)
    fixed: set = set()
    while True:
        around: dict = {}
        of_node: dict = {}
        for number, ring in enumerate(rings):
            for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
                around.setdefault(a, set()).add(b)
                around.setdefault(b, set()).add(a)
                of_node.setdefault(a, set()).add(number)
        edges = sorted((float(np.linalg.norm(place[a] - place[b])), a, b) for a in around for b in around[a] if a < b and (a, b) not in fixed)
        for length, a, b in edges:
            if length >= SHORT_EDGE_M:
                return [Polygon([place[key] for key in ring]) for ring in rings]
            options = []  # (corner that goes, corner that stays, moved corners, allowed area)
            free_a, free_b = len(around[a]) == 2, len(around[b]) == 2
            if free_a and free_b:
                before, after = next(iter(around[a] - {b})), next(iter(around[b] - {a}))
                first, second = place[a] - place[before], place[after] - place[b]
                cross = float(first[0] * second[1] - first[1] * second[0])
                lengths = float(np.linalg.norm(first)), float(np.linalg.norm(second))
                if abs(cross) >= 0.17 * lengths[0] * lengths[1]:
                    gap = place[b] - place[a]
                    corner = place[a] + float(gap[0] * second[1] - gap[1] * second[0]) / cross * first
                    if max(float(np.linalg.norm(corner - place[a])), float(np.linalg.norm(corner - place[b]))) <= 2 * SHORT_EDGE_M:
                        options.append((a, b, {b: corner}, TIDY_AREA_M2))
                elif length <= LINE_MERGE_M and float(first @ second) > 0:  # a jog in one line: the shorter run moves
                    for run, mine, other, size in ((before, a, b, lengths[0]), (after, b, a, lengths[1])):
                        if len(around[run]) == 2 and size == min(lengths):
                            options.append((mine, other, {run: place[run] + place[other] - place[mine]}, 2 * length * size))
            if free_a:  # the free corner joins the other one, or the other one moves onto it
                options += [(a, b, {}, TIDY_AREA_M2), (a, b, {b: place[a]}, TIDY_AREA_M2)]
            if free_b:
                options += [(b, a, {}, TIDY_AREA_M2), (b, a, {a: place[b]}, TIDY_AREA_M2)]
            best = None
            for gone, stays, moved, allowed in options:
                touched = set().union(of_node[gone], of_node[stays], *(of_node[key] for key in moved))
                new_rings, change = {}, 0.0
                for number in touched:
                    ring = [stays if key == gone else key for key in rings[number]]
                    ring = [key for index, key in enumerate(ring) if key != ring[index - 1]]
                    polygon = Polygon([moved.get(key, place[key]) for key in ring]) if len(set(ring)) == len(ring) >= 3 else None
                    if polygon is None or not polygon.is_valid or polygon.area < 0.5 * MIN_FACE_M2:
                        break
                    new_rings[number] = ring
                    change += polygon.symmetric_difference(Polygon([place[key] for key in rings[number]])).area
                else:
                    if change <= 2 * allowed and (best is None or change < best[0]):
                        best = change, moved, new_rings
            if best is None:
                fixed.add((a, b))
                continue
            place.update(best[1])
            for number, ring in best[2].items():
                rings[number] = ring
            break
        else:
            return [Polygon([place[key] for key in ring]) for ring in rings]


def plan_partition(footprint: Polygon, raster_xyz: np.ndarray, planes: list[RoofPlane], *, resolution: float, low_xyz: np.ndarray | None = None,
                   keep_outline: bool = False, roof_outline: Polygon | None = None, own_bodies=(), options: dict) -> tuple[Partition, np.ndarray, list[RoofPlane]]:
    """Partition of ``footprint`` by straight lines; ``(partition, 1-based plane labels, planes)``.  ``options``: the
    keyword options of :func:`partition_from_raster`; ``roof_outline``: the roof outline when it is known;
    ``own_bodies``: see :func:`_boxes`.  Raises ``ValueError`` when no sound partition comes out."""
    from rasterio import features
    from rasterio.transform import Affine

    xyz = np.asarray(raster_xyz, dtype=float)
    straighten = straighten_settings(options.get("straighten"))
    image, x0, y_top, feature_mask, feature_list = _label_image(
        xyz, planes, resolution, float(options["tolerance"]), 1.0, low_xyz, footprint=footprint, min_feature_area_m2=float(options["min_feature_area_m2"]),
        min_step_m=MIN_STEP_M, absorb_roofless=bool(options["absorb_roofless"]))
    transform = Affine(resolution, 0.0, x0 - resolution / 2.0, 0.0, -resolution, y_top + resolution / 2.0)
    none = len(planes)
    labels = np.where(image == none, -1, image)
    rows = np.clip(np.rint((y_top - xyz[:, 1]) / resolution).astype(int), 0, image.shape[0] - 1)
    cols = np.clip(np.rint((xyz[:, 0] - x0) / resolution).astype(int), 0, image.shape[1] - 1)
    zimg = np.full(image.shape, np.nan)
    zimg[rows, cols] = xyz[:, 2]
    measured_z = zimg.copy()
    zimg[feature_mask] = np.nan  # generalised details are no evidence for roof planes

    def points_of(mask: np.ndarray) -> np.ndarray:
        return xyz[mask[rows, cols] & ~feature_mask[rows, cols]]

    if roof_outline is not None:  # the straightened outline of the raster partition, unless raster teeth were left in it
        sides = np.linalg.norm(np.diff(np.asarray(roof_outline.simplify(0.02).exterior.coords), axis=0), axis=1)
        if float((sides < SHORT_EDGE_M).sum()) > RAGGED_PER_M * float(sides.sum()) and _circle(np.asarray(roof_outline.exterior.coords)) is None:
            roof_outline = None
    outline = footprint if roof_outline is None else roof_outline
    if roof_outline is None and not keep_outline and straighten["enabled"] and _circle(np.asarray(footprint.exterior.coords)) is None:  # a round building stays round
        (outline,), _report = straighten_partition([footprint], np.ones(1, dtype=int), planes[:1], footprint, settings=straighten)
    directions = dominant_directions(outline, min_edge_m=float(straighten["direction_min_edge_m"]), min_delta_deg=float(straighten["direction_min_delta_deg"]), refine=True)

    grid_y, grid_x = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    grid_x, grid_y = x0 + grid_x * resolution, y_top - grid_y * resolution
    # height slices of a folded surface (drainage falls, waves) only show their folds once they are one face
    wide, wide_planes = merge_noise_regions(labels, zimg, planes, points_of, FOLD_LOSS_M)
    labels, planes = merge_noise_regions(labels, zimg, planes, points_of)
    for index in np.unique(wide[wide >= 0]):
        members = wide == index
        folded = fold_plane(points_of(members), wide_planes[index], directions[:2]) if members.sum() * resolution ** 2 >= 10.0 else None
        if folded is not None:
            across, folds, strips = folded
            labels[members] = len(planes) + np.searchsorted(folds, grid_x[members] * across[0] + grid_y[members] * across[1])
            planes = planes + strips
    used = np.unique(labels[labels >= 0])
    if not len(used):
        raise ValueError("no roof region")
    planes = [planes[index] for index in used]
    labels = np.where(labels < 0, -1, np.searchsorted(used, labels))

    boxes, rectangles, box_label = [], [], len(planes)  # planes from here on belong to boxes
    found, below = _boxes(measured_z, labels, planes, (grid_x, grid_y), np.array((math.cos(directions[0]), math.sin(directions[0]))),
                          resolution=resolution, max_area_m2=float(options["min_feature_area_m2"]), own_bodies=own_bodies)
    for rectangle, top in found:
        if not outline.contains(rectangle):
            continue
        near = shapely.contains_xy(rectangle.buffer(2 * resolution), grid_x, grid_y)
        labels[near] = below[near]
        members = shapely.contains_xy(rectangle, grid_x, grid_y)
        labels[members], feature_mask[members] = len(planes), False
        planes = planes + [top]
        rectangles.append(rectangle)
        corners = np.asarray(rectangle.exterior.coords)
        boxes += list(zip(corners[:-1], corners[1:], strict=True))

    # ---- candidate lines
    chains, pos, owner_label = _region_chains(np.where(labels < 0, len(planes), labels), transform)
    ring_of = np.full(len(xyz), -1)
    lines, circles, creases, pieces, steps = _Lines(), [], [], [], list(boxes)
    coordinates = np.asarray(outline.exterior.coords)
    for first, second in sorted(zip(coordinates[:-1], coordinates[1:], strict=True), key=lambda edge: -float(np.linalg.norm(edge[1] - edge[0]))):
        if float(np.linalg.norm(second - first)) >= 1.0:
            lines.add(first, second)
    point_label = labels[rows, cols]
    for chain in chains:
        xy = np.asarray([pos[key] for key in chain.keys], dtype=float)
        pair = [owner_label[index] for index in chain.owners]
        if len(pair) != 2 or pair[0] == pair[1] or not outline.buffer(0.3).intersects(LineString(xy)):
            continue
        refine, measured = None, False
        if max(pair) < len(planes):
            line = _plane_xy_line(planes[pair[0]], planes[pair[1]])
            if line is not None and math.hypot(line[0], line[1]) >= math.tan(math.radians(MIN_CREASE_DEG)):
                norm = math.hypot(line[0], line[1])
                offset = (xy @ np.array(line[:2]) + line[2]) / norm
                if float(np.median(np.abs(offset))) <= 0.5:
                    creases.append((_polyline_length(xy), tuple(sorted(pair)), xy))
                    if float(np.percentile(np.abs(offset), 80)) <= 0.5:
                        continue
            ring_of = np.where(point_label == pair[0], 0, np.where(point_label == pair[1], 1, -1))
            step, share, _pixels = _border_step(labels, zimg, *pair)
            measured = abs(step) >= MIN_STEP_M and share >= STEP_SHARE
            refine = _step_refiner(xyz, ring_of, (0, 1), np.array(pair) + 1, planes, float(straighten["max_shift_m"]))
        circle = _circle(xy)
        if circle is not None:
            circles.append(circle)
            continue
        fitted, corners = fit_straight_pieces(xy, tolerance=float(straighten["step_tolerance_m"]), min_segment=float(straighten["min_segment_m"]), directions=directions,
                                              snap_deg=float(straighten["snap_deg"]), merge_offset=float(straighten["merge_offset_m"]),
                                              max_shift=float(straighten["max_shift_m"]), refine=refine)
        for item in fitted:
            along = xy @ item.direction
            near = np.abs(xy @ item.normal - item.offset) <= 0.6
            if near.any():
                low, high = float(along[near].min()), float(along[near].max())
                base = item.offset * item.normal
                pieces.append((min(item.length, high - low), base + low * item.direction, base + high * item.direction))
                if measured:
                    steps.append(pieces[-1][1:])
    # closed round borders (a drum on the roof) are two chains without a junction: judged as one ring
    loops: dict = {}
    for chain in chains:
        loops.setdefault(chain.owners, []).append(np.asarray([pos[key] for key in chain.keys], dtype=float))
    for parts in loops.values():
        circle = _circle(np.vstack(parts)) if len(parts) > 1 else None
        if circle is not None:
            circles.append(circle)

    def crease_lines(current: list[RoofPlane], pairs) -> list[tuple[np.ndarray, np.ndarray]]:
        result = []
        for first, second, xy in pairs:
            line = _plane_xy_line(current[first], current[second])
            if line is None or math.hypot(line[0], line[1]) < math.tan(math.radians(MIN_CREASE_DEG)):
                continue
            normal = np.array(line[:2]) / math.hypot(line[0], line[1])
            direction, base = np.array((-normal[1], normal[0])), -line[2] / math.hypot(line[0], line[1]) * normal
            along = xy @ direction
            result.append((base + along.min() * direction, base + along.max() * direction))
        return result

    # ---- cells, plane per cell, planes fitted to their cells; ridges move with the planes, so twice
    def median_error(chosen: np.ndarray | None) -> float:
        """Median deviation of the DSM from the planes the cells chose (None: from the planes of the raster regions)."""
        state = np.where(point_cell >= 0, labels[rows, cols] if chosen is None else chosen[np.maximum(point_cell, 0)], -1)
        errors = [np.abs(xyz[mine, 2] - _plane_heights(planes[index], xyz[mine, :2])) for index in range(len(planes)) if (mine := good & (state == index)).any()]
        return float(np.median(np.concatenate(errors))) if errors else 0.0

    pixel = resolution * resolution
    crease_pairs = [(pair[0], pair[1], xy) for _length, pair, xy in sorted(creases, key=lambda item: -item[0])]
    good = ~feature_mask[rows, cols]
    for last in (False, True):
        candidates = _Lines()
        candidates.items = [list(item) for item in lines.items]
        folds = crease_lines(planes, crease_pairs)
        for first, second in folds:
            candidates.add(first, second, exact=True)
        for first, second in boxes:
            candidates.add(first, second, exact=True)
        for _length, first, second in sorted(pieces, key=lambda item: -item[0]):
            candidates.add(first, second)
        drawn = [item.intersection(outline) for item in candidates.geometries()] + [circle.exterior.intersection(outline) for circle in circles]
        noded = shapely.union_all([outline.exterior, *[item for item in drawn if not item.is_empty]], grid_size=0.005)
        cells = [cell for cell in polygonize(noded) if cell.area > 1e-5]
        if not cells or len(cells) > 6000:
            raise ValueError(f"{len(cells)} cells")
        ids = features.rasterize(((cell, index + 1) for index, cell in enumerate(cells)), out_shape=image.shape, transform=transform, fill=0, dtype="int32") - 1
        point_cell = ids[rows, cols]
        inside = (point_cell >= 0) & good
        cost = np.zeros((len(cells), len(planes) + 1))
        for index, plane in enumerate(planes):
            error = np.clip(np.abs(xyz[:, 2] - _plane_heights(plane, xyz[:, :2])) - NOISE_M, 0.0, MAX_ERROR_M) * pixel
            cost[:, index] = np.bincount(point_cell[inside], weights=error[inside], minlength=len(cells))
        roofless = (labels < 0) & (ids >= 0)
        cost[:, :-1] += (np.bincount(ids[roofless], minlength=len(cells)) * MAX_ERROR_M * pixel)[:, None]
        cost[:, -1] = np.bincount(ids[(labels >= 0) & (ids >= 0)], minlength=len(cells)) * MAX_ERROR_M * pixel + 1e3 * (roof_outline is not None)
        middles = [cell.representative_point() for cell in cells] if rectangles else []
        for index, rectangle in enumerate(rectangles, start=box_label):  # a measured body is no matter of price
            mine = np.flatnonzero(shapely.contains(rectangle, middles))
            cost[np.ix_(mine, np.arange(len(planes) + 1) != index)] += 1e3
        pairs, price = _neighbours(cells, folds, steps)
        chosen = _graph_cut(cost, pairs, price, cost.argmin(axis=1)) if len(pairs) else cost.argmin(axis=1)
        if len(pairs) and median_error(chosen) > median_error(None) + MAX_CUT_LOSS_M:  # too calm: edges cost less
            price = price * CALM_COST_SHARE
            chosen = _graph_cut(cost, pairs, price, chosen)
        if last:
            break
        for index in range(len(planes)):
            mine = inside & (chosen[np.maximum(point_cell, 0)] == index)
            fitted = _fit(xyz[mine], planes[index]) if mine.sum() >= 30 else None
            if fitted is not None:
                planes[index] = fitted

    # ---- faces: joined cells; too small or thin ones go to the neighbour whose plane fits them best
    def faces_of(state: np.ndarray) -> tuple[list[Polygon], list[int], list[np.ndarray]]:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        same = state[pairs[:, 0]] == state[pairs[:, 1]] if len(pairs) else np.zeros(0, dtype=bool)
        linked = pairs[same] if len(pairs) else np.zeros((0, 2), dtype=int)
        _count, part = connected_components(coo_matrix((np.ones(len(linked)), (linked[:, 0], linked[:, 1])), shape=(len(cells),) * 2), directed=False)
        result = [], [], []
        for number in range(int(part.max()) + 1):
            members = np.flatnonzero(part == number)
            result[0].append(unary_union([cells[index] for index in members]))
            result[1].append(int(state[members[0]]))
            result[2].append(members)
        return result

    def joined(chosen: np.ndarray) -> tuple[list[tuple[Polygon, int]], float]:
        """Roof faces of one connected body and the roof area lost with detached parts."""
        for _round in range(200):
            faces, face_labels, members = faces_of(chosen)
            # a cut into the outline (roofless cells) has to be twice as large as a roof face: no nibbled eaves
            small = [index for index, face in enumerate(faces) if face.area < (0.9 * BOX_MIN_M2 if box_label <= face_labels[index] < len(planes) else MIN_FACE_M2) * (1 + (face_labels[index] == len(planes)))
                     or 2.0 * face.area / face.length < MIN_FACE_WIDTH_M * (1 + (face_labels[index] == len(planes)))]
            moved = False
            for index in sorted(small, key=lambda item: faces[item].area):
                around = {}
                for other, face in enumerate(faces):
                    if other != index and face_labels[other] != face_labels[index]:
                        length = face.boundary.intersection(faces[index].boundary).length
                        if length > 1e-3:
                            around[face_labels[other]] = around.get(face_labels[other], 0.0) + length
                if around:
                    chosen[members[index]] = min(around, key=lambda label: float(cost[members[index], label].sum()) - EDGE_COST_M2 * around[label])
                    moved = True
                    break
            if not moved:
                break
        roof = [(face, label) for face, label in zip(faces, face_labels, strict=True) if label < len(planes)]
        if not roof:
            raise ValueError("no roof face")
        body = unary_union([face for face, _label in roof]).buffer(-0.05, join_style=2)  # a corner contact is no connection
        body = max(getattr(body, "geoms", [body]), key=lambda item: item.area)
        kept = [(face, label) for face, label in roof if face.representative_point().within(body) or face.intersection(body).area > 0.5 * face.area]
        return kept, 1.0 - sum(face.area for face, _label in kept) / sum(face.area for face, _label in roof)

    roof, lost = joined(chosen)
    if lost > 0.02:  # parts joined by a strip without roof points only: the strip is roof as well
        cost[:, -1] += 1e3
        roof, lost = joined(_graph_cut(cost, pairs, price, cost.argmin(axis=1)) if len(pairs) else cost.argmin(axis=1))
        if lost > 0.02:
            raise ValueError("roof falls apart")
    shapes, shape_labels = [], []
    for face, label in roof:
        for part in getattr(face, "geoms", [face]):
            for simple in _slice_holes(part, directions[0]):
                shapes.append(simple)
                shape_labels.append(label + 1)
    shapes = list(shapely.coverage_simplify(np.asarray(_share_corners(shapes), dtype=object), 0.12))
    shapes = _drop_collinear([Polygon([pos_ for pos_ in np.round(np.asarray(item.exterior.coords[:-1]), 4)]) for item in shapes])
    shapes = _drop_collinear(_tidy(shapes))
    whole = unary_union(shapes)
    if not isinstance(whole, Polygon) or any(item.is_empty or not item.is_valid for item in shapes) or abs(sum(item.area for item in shapes) - whole.area) > 1e-3 * whole.area:
        raise ValueError("faces overlap or split")
    feature_geometry = None
    if feature_mask.any():
        blobs = [shapely.geometry.shape(geometry) for geometry, _value in features.shapes(feature_mask.astype(np.uint8), mask=feature_mask, transform=transform, connectivity=8)]
        feature_geometry = unary_union(blobs).intersection(footprint)
    order = sorted(range(len(shapes)), key=lambda item: (shapes[item].centroid.x, shapes[item].centroid.y))
    shapes = [shapes[item] for item in order]
    report = {"applied": True, "method": "line_plan", "reason": "", "lines": len(candidates.items), "arcs": len(circles), "cells": len(cells)}
    partition = Partition(shapes, _adjacency(shapes), Polygon(whole.exterior), feature_list, feature_geometry, report)
    return partition, np.asarray([shape_labels[item] for item in order], dtype=int), planes


WALL_CORNER_M = 0.18  # a roof corner this close to a wall corner is that corner ...
WALL_EDGE_M = 0.10    # ... and a roof edge this close to a wall stands on it (one raster cell; no measurable overhang)


CREASE_DEG = 3.0      # roof faces meeting under a larger angle show an edge
CUT_DEPTH_M = 0.8     # an outline drawn more regular may move an edge inwards by this much ...
CUT_AREA_M2 = 0.5     # ... beyond it only over this area


def cuts_deep(outline: Polygon, regular: Polygon) -> bool:
    """Whether ``regular`` leaves a strip of ``outline`` out (an eave moved inwards), not only its jags."""
    half = CUT_DEPTH_M / 2.0
    return outline.difference(regular).buffer(-half).buffer(half).area > CUT_AREA_M2


def edges_on_walls(cells: list[Polygon], facade: Polygon) -> list[Polygon] | None:
    """The roof cells with their outline corners moved onto the ``facade`` corner or wall they practically stand on.

    Roof edge and wall are fitted independently, so without an overhang they cross at a tiny angle and leave
    centimetre strips and jogs.  Real overhangs (wider than the tolerances) stay.  None when nothing moves or a cell
    would become invalid."""
    outline = shapely.union_all(cells)
    ring, corners = facade.exterior, np.asarray(facade.exterior.coords)[:-1, :2]
    moved: dict[tuple[float, float], np.ndarray] = {}
    for x, y in np.unique(np.concatenate([shapely.get_coordinates(cell) for cell in cells]).round(6), axis=0):
        point = shapely.Point(x, y)
        if outline.boundary.distance(point) > 1e-4:
            continue
        away = np.hypot(*(corners - (x, y)).T)
        if away.min() <= WALL_CORNER_M:
            moved[(x, y)] = corners[int(away.argmin())]
        elif ring.distance(point) <= WALL_EDGE_M:
            moved[(x, y)] = np.asarray(ring.interpolate(ring.project(point)).coords[0])[:2]
    if not any(np.hypot(*(np.array(key) - target)) > 1e-4 for key, target in moved.items()):
        return None

    def onto(xy: np.ndarray) -> np.ndarray:
        return np.array([moved.get(tuple(key), point) for key, point in zip(xy.round(6), xy)])

    result = [shapely.remove_repeated_points(shapely.transform(cell, onto), 1e-6) for cell in cells]
    if not all(isinstance(cell, Polygon) and cell.is_valid and cell.area > 1e-3 for cell in result):
        return None
    joined = shapely.union_all(result)
    return result if abs(joined.area - sum(cell.area for cell in result)) < 0.01 else None


SLIVER_M = 0.05        # a roof triangle at most this high over its longest edge ...
SLIVER_OFF_M = 0.03    # ... whose tip is this close to the roof face beyond that edge belongs to that face


def without_slivers(vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray) -> np.ndarray:
    """The faces with the slivers of the roof turned into their neighbour face.

    Two corners a centimetre apart at equal height tilt the needle between them by 20 degrees and more: millimetres
    off the roof, but drawn as an edge right across it.  Its longest edge is swapped for the other diagonal of the two
    triangles where that leaves shorter drawn edges; every vertex and the closed shell stay."""
    faces = np.array(faces, dtype=int)
    points = np.asarray(vertices, dtype=float)
    owners: dict[frozenset, set[int]] = {}

    def edges(triangle) -> list[frozenset]:
        a, b, c = (int(corner) for corner in triangle)
        return [frozenset((a, b)), frozenset((b, c)), frozenset((c, a))]

    def normal(triangle) -> tuple[np.ndarray, float]:
        a, b, c = points[list(triangle)]
        cross = np.cross(b - a, c - a)
        size = float(np.linalg.norm(cross))
        return cross / max(size, 1e-15), size

    def drawn(pair) -> float:
        """Squared lengths of the edges of two triangles that show (to each other and to the faces around them)."""
        total = 0.0
        for edge in set(edges(pair[0]) + edges(pair[1])):
            sides = [normal(triangle)[0] for triangle in pair if edge in edges(triangle)]
            sides += [normal(faces[number])[0] for number in owners.get(edge, ()) if number not in (index, other)]
            if len(sides) != 2 or float(sides[0] @ sides[1]) < np.cos(np.radians(CREASE_DEG)):
                a, b = edge
                total += float(np.sum((points[a] - points[b]) ** 2))
        return total

    for index, triangle in enumerate(faces):
        for edge in edges(triangle):
            owners.setdefault(edge, set()).add(index)
    waiting = np.flatnonzero(np.asarray(roles) == 2).tolist()
    while waiting:
        index = waiting.pop()
        a, b, c = max((np.roll(faces[index], -turn).tolist() for turn in range(3)), key=lambda corner: float(np.linalg.norm(points[corner[1]] - points[corner[0]])))
        beyond = owners[frozenset((a, b))] - {index}
        if normal((a, b, c))[1] > SLIVER_M * float(np.linalg.norm(points[b] - points[a])) or len(beyond) != 1:
            continue
        other = next(iter(beyond))
        far = (set(faces[other].tolist()) - {a, b}).pop()
        plane, _ = normal(faces[other])
        if roles[other] != 2 or far == c or owners.get(frozenset((c, far))) or abs(float((points[c] - points[a]) @ plane)) > SLIVER_OFF_M:
            continue
        old, new = (faces[index].copy(), faces[other].copy()), ((a, far, c), (far, b, c))
        if min(float(normal(triangle)[0] @ plane) for triangle in new) <= 0.0 or drawn(new) > drawn(old) - 1e-6:
            continue
        for number, before, after in zip((index, other), old, new, strict=True):
            for edge in edges(before):
                owners[edge].discard(number)
            faces[number] = after
        for number, after in zip((index, other), new, strict=True):
            for edge in edges(after):
                owners.setdefault(edge, set()).add(number)
        waiting += [index, other]
    return faces


__all__ = ["cuts_deep", "edges_on_walls", "merge_noise_regions", "plan_partition", "without_slivers"]
