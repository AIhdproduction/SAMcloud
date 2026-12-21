# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Building footprints that follow the measured facades.

The footprint is the union of cells of a line arrangement.  The lines are the
vertical facade traces found in the dense cloud (regularised to the dominant
directions) plus, where no facade was measured, regularised roof-outline edges.
Each cell is labelled inside/outside with a graph cut: the data term is the
building occupancy of the cell, the boundary term charges outline length that no
facade supports.  Walls therefore stand on the facade points, the roof overhang
(occupied, but without facade) stays outside, and corners are real line
intersections instead of raster steps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

DEFAULT_FOOTPRINT: dict[str, object] = {
    "method": "facade_arrangement",
    "grid_m": 0.25,
    "closing_m": 0.5,
    "facade_max_nz": 0.3,
    "facade_min_height_m": 0.5,
    "min_wall_height_m": 1.0,
    "line_bin_m": 0.05,
    "line_tolerance_m": 0.12,
    "direction_tolerance_deg": 15.0,
    "direction_snap_deg": 6.0,
    "min_direction_share": 0.08,
    "min_segment_m": 1.0,
    "max_gap_m": 1.5,
    "min_points_per_m": 8.0,
    "min_facade_lines": 1,
    "roof_edge_support": 0.3,
    "edge_direction_tolerance_deg": 8.0,
    "edge_direction_min_m": 4.0,
    "edge_direction_min_delta_deg": 10.0,
    "min_width_m": 0.5,
    "roof_edge_merge_m": 1.5,
    "smoothness_m": 0.6,
    "max_lines": 120,
    "reduce_min_area_m2": 1.0,
    "min_area_ratio": 0.5,
    "max_area_ratio": 1.3,
}


def footprint_settings(value: Mapping[str, object] | None) -> dict[str, object]:
    """Complete ``buildings.footprint`` settings with defaults."""
    result = dict(DEFAULT_FOOTPRINT)
    if value:
        for key in result:
            if key in value:
                result[key] = value[key] if key == "method" else float(value[key])
    return result


def _unit(angle: float) -> np.ndarray:
    return np.array((math.cos(angle), math.sin(angle)))


def _occupancy(xy: np.ndarray, grid: float, closing_m: float):
    """Rasterised building occupancy: (mask, x0, y_top, grid)."""
    from scipy import ndimage

    margin = max(closing_m * 2.0, grid * 4.0)
    x0, y0 = xy.min(axis=0) - margin
    x1, y1 = xy.max(axis=0) + margin
    columns = int(math.ceil((x1 - x0) / grid)) + 1
    rows = int(math.ceil((y1 - y0) / grid)) + 1
    mask = np.zeros((rows, columns), dtype=bool)
    col = np.clip(((xy[:, 0] - x0) / grid).astype(int), 0, columns - 1)
    row = np.clip(((y1 - xy[:, 1]) / grid).astype(int), 0, rows - 1)
    mask[row, col] = True
    radius = max(1, int(round(closing_m / grid)))
    structure = ndimage.generate_binary_structure(2, 1)
    mask = ndimage.binary_closing(mask, structure=structure, iterations=radius)
    mask = ndimage.binary_fill_holes(mask)
    return mask, float(x0), float(y1), grid


def _mask_polygon(mask: np.ndarray, x0: float, y_top: float, grid: float) -> Polygon:
    import shapely.geometry
    from rasterio import features
    from rasterio.transform import Affine

    transform = Affine(grid, 0.0, x0, 0.0, -grid, y_top)
    parts = [shapely.geometry.shape(geometry) for geometry, value in features.shapes(mask.astype(np.uint8), mask=mask, transform=transform) if int(value) == 1]
    parts = [part for part in parts if isinstance(part, Polygon) and not part.is_empty]
    if not parts:
        return Polygon()
    return Polygon(max(parts, key=lambda part: part.area).exterior)


def _directions(normals_xy: np.ndarray, weights: np.ndarray, settings: Mapping[str, object]) -> list[float]:
    """Facade normal directions (radians, modulo pi), axis-snapped to the dominant direction."""
    angles = np.mod(np.arctan2(normals_xy[:, 1], normals_xy[:, 0]), math.pi)
    # dominant orthogonal pair from the 4-theta moment, refined on the points near it so
    # that walls in other directions do not bias it
    dominant = (0.25 * math.atan2(float((weights * np.sin(4 * angles)).sum()), float((weights * np.cos(4 * angles)).sum()))) % (math.pi / 2.0)
    for _round in range(2):
        delta = np.abs(((angles - dominant + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0)
        near = delta <= math.radians(8.0)
        if near.sum() < 3:
            break
        w = weights[near]
        dominant = (0.25 * math.atan2(float((w * np.sin(4 * angles[near])).sum()), float((w * np.cos(4 * angles[near])).sum()))) % (math.pi / 2.0)
    bins = np.arange(0.0, 180.0 + 1e-9, 2.0)
    histogram, _ = np.histogram(np.degrees(angles), bins=bins, weights=weights)
    smooth = histogram + 0.5 * (np.roll(histogram, 1) + np.roll(histogram, -1))
    total = float(smooth.sum())
    result = [dominant, (dominant + math.pi / 2.0) % math.pi]
    if total <= 0:
        return result
    snap = math.radians(float(settings["direction_snap_deg"]))
    share = float(settings["min_direction_share"])
    order = np.argsort(smooth)[::-1]
    for index in order:
        if smooth[index] < share * float(smooth.max()):
            break
        if smooth[index] < max(smooth[(index - 1) % len(smooth)], smooth[(index + 1) % len(smooth)]):
            continue
        angle = math.radians(float(bins[index] + 1.0))
        # refine the 2-degree bin to the mean normal direction around it
        delta = ((angles - angle + math.pi / 2.0) % math.pi) - math.pi / 2.0
        near = np.abs(delta) <= math.radians(3.0)
        if near.any():
            angle = (angle + float(np.average(delta[near], weights=weights[near]))) % math.pi
        if all(abs(((angle - other + math.pi / 2.0) % math.pi) - math.pi / 2.0) > snap for other in result):
            result.append(angle)
    return result


def _facade_directions(normals: np.ndarray, outline: Polygon, settings: Mapping[str, object]) -> list[float]:
    """Line directions from the facade normals; the occupancy outline when no facade was measured."""
    from samcloud.ortho.vector.regularize import dominant_direction

    nxy = np.asarray(normals[:, :2], dtype=float) if len(normals) else np.empty((0, 2))
    length = np.linalg.norm(nxy, axis=1)
    nxy = nxy[length > 1e-6] / length[length > 1e-6, None]
    if len(nxy) >= 10:
        return _directions(nxy, np.ones(len(nxy)), settings)
    dominant = dominant_direction([outline])
    return [dominant, (dominant + math.pi / 2.0) % math.pi]


def _extra_outline_directions(outline: Polygon, directions: list[float], settings: Mapping[str, object]) -> list[float]:
    """Normal directions of long outline edges that no facade direction explains (bevelled corners)."""
    snap = math.radians(float(settings["edge_direction_min_delta_deg"]))
    minimum = float(settings["edge_direction_min_m"])
    coordinates = np.asarray(outline.simplify(0.5).exterior.coords, dtype=float)
    ring = outline.exterior
    extra: list[float] = []
    for first, second in zip(coordinates[:-1], coordinates[1:], strict=False):
        vector = second - first
        length = float(np.linalg.norm(vector))
        if length < minimum:
            continue
        # only straight outline runs: a chord through a ragged boundary is no edge
        steps = np.linspace(0.0, 1.0, max(3, int(length / 0.25)))
        near = [ring.distance(Point(*(first + step * vector))) <= 0.2 for step in steps]
        if float(np.mean(near)) < 0.8:
            continue
        angle = math.atan2(-vector[0], vector[1]) % math.pi
        if all(abs(((angle - other + math.pi / 2.0) % math.pi) - math.pi / 2.0) > snap for other in list(directions) + extra):
            extra.append(angle)
    return extra


def _runs(occupied: np.ndarray, max_gap_bins: int) -> list[tuple[int, int]]:
    """Index runs of True bins, bridging gaps of up to ``max_gap_bins``."""
    indices = np.flatnonzero(occupied)
    if not len(indices):
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(indices[0])
    for index in indices[1:]:
        index = int(index)
        if index - previous > max_gap_bins + 1:
            runs.append((start, previous))
            start = index
        previous = index
    runs.append((start, previous))
    return runs


def facade_lines(
    xyz: np.ndarray,
    normals: np.ndarray,
    settings: Mapping[str, object],
    *,
    directions: list[float] | None = None,
    min_height: float | None = None,
    density: float | None = None,
    kind: str = "facade",
    support: float = 1.0,
    tolerance_deg: float | None = None,
) -> list[dict]:
    """Regularised line traces: dicts with ``normal``, ``offset``, ``segments`` (t-intervals), ``support``.

    Facade points need a vertical extent of ``min_wall_height_m`` along a segment (fascia
    boards and roof edges are low strips); outline samples pass ``min_height=0``.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    if len(xyz) < 10:
        return []
    nxy = np.asarray(normals[:, :2], dtype=float)
    length = np.linalg.norm(nxy, axis=1)
    keep = length > 1e-6
    xyz, nxy = xyz[keep], nxy[keep] / length[keep, None]
    if len(xyz) < 10:
        return []
    if directions is None:
        directions = _directions(nxy, np.ones(len(xyz)), settings)
    point_angles = np.mod(np.arctan2(nxy[:, 1], nxy[:, 0]), math.pi)
    tolerance = math.radians(float(settings["direction_tolerance_deg"]) if tolerance_deg is None else float(tolerance_deg))
    bin_m = float(settings["line_bin_m"])
    line_tol = float(settings["line_tolerance_m"])
    seg_bin = 0.5
    max_gap_bins = int(round(float(settings["max_gap_m"]) / seg_bin))
    min_segment = float(settings["min_segment_m"])
    min_height = float(settings["min_wall_height_m"]) if min_height is None else float(min_height)
    density = float(settings["min_points_per_m"]) if density is None else float(density)
    lines: list[dict] = []
    for angle in directions:
        delta = np.abs(((point_angles - angle + math.pi / 2.0) % math.pi) - math.pi / 2.0)
        chosen = delta <= tolerance
        if chosen.sum() < 10:
            continue
        normal = _unit(angle)
        direction = np.array((-normal[1], normal[0]))
        points = xyz[chosen]
        offsets = points[:, :2] @ normal
        along = points[:, :2] @ direction
        low, high = offsets.min() - 3 * bin_m, offsets.max() + 3 * bin_m
        edges = np.arange(low, high + bin_m, bin_m)
        if len(edges) < 3:
            continue
        histogram, _ = np.histogram(offsets, bins=edges)
        smooth = gaussian_filter1d(histogram.astype(float), 1.0)
        peaks, _props = find_peaks(smooth, height=max(3.0, density * min_segment * bin_m), distance=max(1, int(round(0.3 / bin_m))))
        taken = np.zeros(len(points), dtype=bool)
        for peak in peaks[np.argsort(smooth[peaks])[::-1]]:
            centre = 0.5 * (edges[peak] + edges[peak + 1])
            near = (np.abs(offsets - centre) <= line_tol) & ~taken
            if near.sum() < max(5, density * min_segment):
                continue
            offset = float(np.median(offsets[near]))
            near = (np.abs(offsets - offset) <= line_tol) & ~taken
            t = along[near]
            z = points[near, 2]
            t0 = math.floor(t.min() / seg_bin) * seg_bin
            index = ((t - t0) / seg_bin).astype(int)
            count = int(index.max()) + 1
            zmin = np.full(count, np.inf)
            zmax = np.full(count, -np.inf)
            np.minimum.at(zmin, index, z)
            np.maximum.at(zmax, index, z)
            hits = np.bincount(index, minlength=count)
            # vertical extent over a 1.5 m window: fascia boards and roof edges are low strips, walls are tall
            pad_min = np.minimum(np.minimum(zmin, np.r_[np.inf, zmin[:-1]]), np.r_[zmin[1:], np.inf])
            pad_max = np.maximum(np.maximum(zmax, np.r_[-np.inf, zmax[:-1]]), np.r_[zmax[1:], -np.inf])
            wall = (hits > 0) & ((pad_max - pad_min) >= min_height)
            segments = []
            supported_points = 0
            for first, last in _runs(wall, max_gap_bins):
                start, end = t0 + first * seg_bin, t0 + (last + 1) * seg_bin
                inside = (t >= start) & (t <= end)
                if end - start >= min_segment and inside.sum() >= density * (end - start):
                    segments.append((float(start), float(end)))
                    supported_points += int(inside.sum())
            taken |= near
            if segments:
                lines.append({"normal": normal, "offset": offset, "segments": segments, "support": float(support), "points": supported_points, "kind": kind})
    lines.sort(key=lambda item: -item["points"])
    return lines[: int(settings["max_lines"])]


def _outline_samples(outline: Polygon, spacing: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Points along the outline with the outward 2-D normal of their edge."""
    coordinates = np.asarray(outline.exterior.coords, dtype=float)
    if not outline.exterior.is_ccw:
        coordinates = coordinates[::-1]
    points, normals = [], []
    for first, second in zip(coordinates[:-1], coordinates[1:], strict=False):
        vector = second - first
        length = float(np.linalg.norm(vector))
        if length <= 1e-9:
            continue
        count = max(1, int(length / spacing))
        steps = (np.arange(count) + 0.5) / count
        points.append(first + steps[:, None] * vector)
        normals.append(np.repeat([[vector[1] / length, -vector[0] / length]], count, axis=0))
    if not points:
        return np.empty((0, 3)), np.empty((0, 3))
    xy = np.vstack(points)
    nxy = np.vstack(normals)
    return np.column_stack((xy, np.zeros(len(xy)))), np.column_stack((nxy, np.zeros(len(nxy))))


def _uncovered(candidates: list[dict], facades: list[dict], settings: Mapping[str, object]) -> list[dict]:
    """Outline traces that no near, parallel facade trace already covers (roof overhang, eaves)."""
    merge = float(settings["roof_edge_merge_m"])
    result = []
    for candidate in candidates:
        normal = candidate["normal"]
        covered = 0.0
        span = sum(end - start for start, end in candidate["segments"])
        for facade in facades:
            cosine = float(facade["normal"] @ normal)
            if abs(cosine) < math.cos(math.radians(10.0)):
                continue
            sign = 1.0 if cosine > 0 else -1.0
            if abs(facade["offset"] * sign - candidate["offset"]) > merge:
                continue
            for start, end in facade["segments"]:
                s_, e_ = sorted((start * sign, end * sign))
                for t_a, t_b in candidate["segments"]:
                    covered += max(0.0, min(e_, t_b) - max(s_, t_a))
        if covered < 0.5 * span:
            result.append(candidate)
    return result


def _line_geometry(line: dict, frame: Polygon) -> LineString | None:
    normal = np.asarray(line["normal"], dtype=float)
    direction = np.array((-normal[1], normal[0]))
    origin = normal * float(line["offset"])
    minx, miny, maxx, maxy = frame.bounds
    extent = math.hypot(maxx - minx, maxy - miny) + 1.0
    centre = np.array(((minx + maxx) / 2.0, (miny + maxy) / 2.0))
    base = origin + direction * float((centre - origin) @ direction)
    geometry = LineString([tuple(base - direction * extent), tuple(base + direction * extent)]).intersection(frame)
    return geometry if isinstance(geometry, LineString) and geometry.length > 1e-6 else None


def _edge_support(segment: LineString, lines: list[dict]) -> float:
    """Supported share (0..1) of an arrangement edge lying on one of the lines."""
    coordinates = np.asarray(segment.coords, dtype=float)
    a, b = coordinates[0], coordinates[-1]
    vector = b - a
    length = float(np.linalg.norm(vector))
    if length <= 1e-9:
        return 0.0
    mid = 0.5 * (a + b)
    unit = vector / length
    best = 0.0
    for line in lines:
        normal = np.asarray(line["normal"], dtype=float)
        if abs(float(unit @ normal)) > 1e-3 or abs(float(mid @ normal) - float(line["offset"])) > 1e-3:
            continue
        direction = np.array((-normal[1], normal[0]))
        t_a, t_b = sorted((float(a @ direction), float(b @ direction)))
        covered = sum(max(0.0, min(end, t_b) - max(start, t_a)) for start, end in line["segments"])
        best = max(best, float(line["support"]) * min(1.0, covered / max(t_b - t_a, 1e-9)))
    return best


def _cell_occupancy(cells: list[Polygon], mask: np.ndarray, x0: float, y_top: float, grid: float) -> np.ndarray:
    from rasterio import features
    from rasterio.transform import Affine

    transform = Affine(grid, 0.0, x0, 0.0, -grid, y_top)
    ids = features.rasterize(((cell, index + 1) for index, cell in enumerate(cells)), out_shape=mask.shape, transform=transform, fill=0, dtype="int32")
    total = np.bincount(ids.ravel(), minlength=len(cells) + 1)[1:]
    occupied = np.bincount(ids.ravel(), weights=mask.ravel().astype(float), minlength=len(cells) + 1)[1:]
    result = np.zeros(len(cells))
    measured = total > 0
    result[measured] = occupied[measured] / total[measured]
    # cells smaller than one pixel: sample their representative point
    for index in np.flatnonzero(~measured):
        point = cells[index].representative_point()
        col = int((point.x - x0) / grid)
        row = int((y_top - point.y) / grid)
        if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]:
            result[index] = float(mask[row, col])
    return result


def _graph_cut(cells: list[Polygon], occupancy: np.ndarray, lines: list[dict], frame: Polygon, smoothness: float) -> np.ndarray:
    import networkx as nx

    graph = nx.DiGraph()
    source, sink = "in", "out"
    for index, cell in enumerate(cells):
        area = float(cell.area)
        graph.add_edge(source, index, capacity=area * float(occupancy[index]))
        graph.add_edge(index, sink, capacity=area * (1.0 - float(occupancy[index])))
    tree = STRtree(cells)
    outer = frame.exterior
    for index, cell in enumerate(cells):
        for other in tree.query(cell):
            other = int(other)
            if other <= index:
                continue
            shared = cell.boundary.intersection(cells[other].boundary)
            pieces = [geometry for geometry in getattr(shared, "geoms", [shared]) if isinstance(geometry, LineString) and geometry.length > 1e-6]
            if not pieces:
                continue
            cost = 0.0
            for piece in pieces:
                coordinates = list(piece.coords)
                for first, second in zip(coordinates[:-1], coordinates[1:], strict=False):
                    part = LineString([first, second])
                    cost += part.length * (1.0 - _edge_support(part, lines))
            cost = smoothness * cost + 1e-6
            graph.add_edge(index, other, capacity=cost)
            graph.add_edge(other, index, capacity=cost)
        boundary = cell.boundary.intersection(outer)
        border = sum(item.length for item in getattr(boundary, "geoms", [boundary]) if isinstance(item, LineString))
        if border > 1e-6:
            graph.add_edge(index, sink, capacity=graph[index][sink]["capacity"] + smoothness * border)
    _value, (reachable, _rest) = nx.minimum_cut(graph, source, sink)
    labels = np.zeros(len(cells), dtype=bool)
    for node in reachable:
        if node != source:
            labels[int(node)] = True
    return labels


def facade_arrangement_footprint(
    xyz: np.ndarray,
    normals: np.ndarray | None,
    classes: np.ndarray | None,
    *,
    ground_sampler: Callable | None,
    settings: Mapping[str, object] | None = None,
    facade_codes: tuple[int, ...] = (6,),
    occupancy_xy: np.ndarray | None = None,
) -> tuple[Polygon, dict]:
    """Return the facade-following footprint of one building instance and a report.

    ``xyz``/``normals``/``classes`` are the instance points; vertical points with a
    facade class define the wall traces.  ``occupancy_xy`` (default: all instance
    points) defines what is building in plan.  An empty polygon (with ``reason`` in
    the report) means the caller should fall back to its previous footprint method.
    """
    cfg = footprint_settings(settings)
    report: dict[str, object] = {"method": "facade_arrangement"}
    xyz = np.asarray(xyz, dtype=float)
    if len(xyz) < 20:
        report["reason"] = "too few points"
        return Polygon(), report
    occupancy_points = np.asarray(occupancy_xy if occupancy_xy is not None else xyz[:, :2], dtype=float)
    mask, x0, y_top, grid = _occupancy(occupancy_points, float(cfg["grid_m"]), float(cfg["closing_m"]))
    outline = _mask_polygon(mask, x0, y_top, grid)
    if outline.is_empty:
        report["reason"] = "empty occupancy"
        return Polygon(), report
    facade_xyz = np.empty((0, 3))
    facade_normals = np.empty((0, 3))
    if normals is not None and len(normals) == len(xyz):
        normals = np.asarray(normals, dtype=float)
        vertical = np.abs(normals[:, 2]) < float(cfg["facade_max_nz"])
        if classes is not None and len(classes) == len(xyz):
            vertical &= np.isin(np.asarray(classes), facade_codes)
        facade_xyz, facade_normals = xyz[vertical], normals[vertical]
    if ground_sampler is not None and len(facade_xyz):
        try:
            ground = np.asarray(ground_sampler(facade_xyz[:, :2]), dtype=float).reshape(-1)
        except Exception:
            ground = np.array([float(ground_sampler(float(x), float(y))) for x, y in facade_xyz[:, :2]])
        above = facade_xyz[:, 2] > ground + float(cfg["facade_min_height_m"])
        facade_xyz, facade_normals = facade_xyz[above], facade_normals[above]
    directions = _facade_directions(facade_normals, outline, cfg)
    lines = facade_lines(facade_xyz, facade_normals, cfg, directions=directions)
    # Outline traces (roof edges where no facade was measured).  The pixel staircase is
    # simplified away first so its 0/90 degree steps do not count as directions.
    edge_outline = outline.simplify(max(0.3, 1.2 * grid))
    edge_samples, edge_normals = _outline_samples(edge_outline, 0.1)
    edge_support = float(cfg["roof_edge_support"])
    edge_tolerance = float(cfg["edge_direction_tolerance_deg"])
    edge_directions = list(directions) + _extra_outline_directions(outline, directions, cfg)
    roof_main = facade_lines(edge_samples, edge_normals, cfg, directions=edge_directions, min_height=0.0, density=5.0, kind="roof_edge",
                             support=edge_support, tolerance_deg=edge_tolerance)
    roof_lines = _uncovered(roof_main, lines, cfg)
    report.update({"facade_lines": len(lines), "roof_edge_lines": len(roof_lines), "facade_points": int(len(facade_xyz)),
                   "directions_deg": [round(math.degrees(item), 1) for item in edge_directions]})
    if len(lines) < int(cfg["min_facade_lines"]):
        report["reason"] = f"fewer than {int(cfg['min_facade_lines'])} facade lines"
        return Polygon(), report
    footprint, reason = _solve(lines + roof_lines, outline, mask, x0, y_top, grid, cfg, report)
    if footprint.is_empty and len(roof_main) > len(roof_lines):
        # Too few closing lines (e.g. two parallel facades only): use every outline trace.
        report["retry"] = reason
        report["roof_edge_lines"] = len(roof_main)
        footprint, reason = _solve(lines + roof_main, outline, mask, x0, y_top, grid, cfg, report)
    report["reason"] = reason
    return footprint, report


def _solve(all_lines: list[dict], outline: Polygon, mask: np.ndarray, x0: float, y_top: float, grid: float, cfg: Mapping[str, object], report: dict) -> tuple[Polygon, str]:
    """Arrangement + graph cut for one line set; returns (footprint, failure reason)."""
    frame = box(*outline.buffer(max(2.0, float(cfg["roof_edge_merge_m"]) + 0.5)).bounds)
    geometries = [geometry for geometry in (_line_geometry(line, frame) for line in all_lines) if geometry is not None]
    noded = unary_union([frame.exterior, *geometries])
    cells = [cell for cell in polygonize(noded) if cell.area > 1e-6]
    report["cells"] = len(cells)
    if not cells:
        return Polygon(), "empty arrangement"
    occupancy = _cell_occupancy(cells, mask, x0, y_top, grid)
    labels = _graph_cut(cells, occupancy, all_lines, frame, float(cfg["smoothness_m"]))
    inside = [cells[index] for index in np.flatnonzero(labels)]
    if not inside:
        return Polygon(), "graph cut kept no cell"
    union = unary_union(inside).buffer(1e-4, join_style=2).buffer(-1e-4, join_style=2)
    half = 0.5 * float(cfg["min_width_m"])
    if half > 0:
        # opening: wedges and strips narrower than min_width_m are arrangement artefacts, not building parts
        opened = union.buffer(-half, join_style=2, mitre_limit=2.0).buffer(half, join_style=2, mitre_limit=2.0)
        if not opened.is_empty:
            union = opened.intersection(union)
    parts =[part for part in getattr(union, "geoms", [union]) if isinstance(part, Polygon) and not part.is_empty]
    if not parts:
        return Polygon(), "graph cut kept no polygon"
    largest = max(parts, key=lambda part: part.area)
    report["dropped_parts"] = len(parts) - 1
    report["dropped_area_m2"] = float(sum(part.area for part in parts) - largest.area)
    footprint = Polygon(largest.exterior).simplify(0.01, preserve_topology=True)
    ratio = float(footprint.area / max(outline.area, 1e-9))
    report.update({"area_m2": float(footprint.area), "occupancy_area_m2": float(outline.area), "area_ratio": ratio,
                   "vertices": len(footprint.exterior.coords) - 1})
    if not footprint.is_valid or ratio < float(cfg["min_area_ratio"]) or ratio > float(cfg["max_area_ratio"]):
        return Polygon(), f"implausible area ratio {ratio:.2f}"
    return footprint, ""


__all__ = ["DEFAULT_FOOTPRINT", "facade_arrangement_footprint", "facade_lines", "footprint_settings"]
