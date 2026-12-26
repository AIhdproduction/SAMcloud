# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Straight roof and outline edges for raster-derived LoD2 partitions.

The 2.5D roof partition comes from DSM label regions, so the boundaries between two roof
regions (height steps) and the roof outline follow the raster: a staircase, which looks
"built from voxels" in DXF and IFC.  This stage replaces every boundary chain of the
partition by a few straight lines, in the spirit of swissBUILDINGS3D LoD2:

* the partition is read as a planar graph: nodes are junctions of three or more regions
  (or where a region boundary meets the outline), chains are the boundaries between them;
* a ridge, hip or valley chain becomes the exact plane-plane intersection line (most of its raster vertices near that
  line; single raster outliers up to ``ridge_max_outlier_m`` off it do not make it a step);
* a step chain or an outline chain is split into straight pieces (Douglas-Peucker), each
  piece gets a least-squares line that snaps to the building's dominant directions (only
  when the snapped line still fits), short jogs between parallel lines stay as perpendicular
  connectors, tiny pieces, thin spikes and small notches are generalised away;
* a step line is then moved (and turned by up to 3 degrees) to where the DSM heights jump,
  not where the raster label boundary happens to run;
* nodes move to the least-squares intersection of their incident lines, wall corners
  first, so neighbouring chains meet in clean corners (three-plane points for ridges/hips);
* every region keeps sharing exactly the same vertices with its neighbours (watertight
  extrusion); a chain whose result is invalid, overlaps a neighbour or moves too far from
  its course is fitted again with finer tolerances, and only as the last resort keeps its
  original geometry; the DSM residual guard does the same for the chains that cost the
  most accuracy.

The input and output are lists of simple polygons with the same order and labels.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from samcloud.drone.contracts import RoofPlane


DEFAULT_STRAIGHTEN: dict[str, object] = {
    "enabled": True,
    "step_tolerance_m": 0.35,
    "outline_tolerance_m": 0.5,
    "min_segment_m": 0.8,
    "snap_deg": 15.0,
    "merge_offset_m": 0.2,
    "outline_merge_offset_m": 0.45,
    "max_shift_m": 0.6,
    "max_mean_shift_m": 0.25,
    "outline_max_shift_m": 0.7,
    "ridge_max_offset_m": 0.5,
    "ridge_share": 0.8,         # a ridge / hip / valley chain: this share of its raster vertices within ridge_max_offset_m of the
                                # plane intersection line ...
    "ridge_max_outlier_m": 1.5, # ... and none farther (raster label outliers in all directions: the line is the ridge)
    "ridge_part_min_m": 6.0,    # a longer chain whose straight run of this length lies on the line: that run is the ridge part
    "direction_min_edge_m": 4.0,
    "direction_min_delta_deg": 10.0,
    "refine_direction": False,  # main direction from the edges near it only (skewed plans); on in the second build of roof_choice
    "max_rmse_increase_m": 0.05,
    "straighten_outline": True,
}

_KEY_SCALE = 1e5
UNREPAIRABLE = "invalid result after reverting"
# noding tolerances of the attempts: closing open T-junctions can itself make two cells overlap; no reverted chain repairs
# that and the whole building would keep its raster teeth, so the next attempt nodes finer
_NODE_TOLERANCES_M = ((0.05, 1e-6), (0.02, 1e-6), (1e-6,))
# local guard: a connected patch of roof points whose height error grows by more than LOCAL_RISE_M is a wrong roof height,
# not a moved raster tooth, from LOCAL_PATCH_M2 on (95 % of the straightened partitions of two drone sites stay below it)
LOCAL_RISE_M = 0.6
LOCAL_PATCH_M2 = 0.4
# (tolerance, minimum segment, merge offset) factors of the fitting levels: a chain that cannot be
# straightened coarsely (too far from its course, invalid cells) tries the finer levels first
_LEVELS = ((1.0, 1.0, 1.0), (0.6, 0.6, 0.75), (0.35, 0.4, 0.5))


def straighten_settings(value: Mapping[str, object] | None) -> dict:
    """Complete straightening settings (``buildings.straighten``)."""
    result = dict(DEFAULT_STRAIGHTEN)
    for key, default in DEFAULT_STRAIGHTEN.items():
        if value and key in value and value[key] is not None:
            result[key] = bool(value[key]) if isinstance(default, bool) else float(value[key])
    if value and value.get("fine_noding"):  # no user setting: buildings.reconstruct asks for it on an UNREPAIRABLE partition
        result["fine_noding"] = True
    return result


def _key(point) -> tuple[int, int]:
    return (round(float(point[0]) * _KEY_SCALE), round(float(point[1]) * _KEY_SCALE))


@dataclass
class _Line:
    """``normal . p = offset`` with unit ``direction`` (normal = left of direction)."""

    direction: np.ndarray
    offset: float
    length: float = 0.0

    @property
    def normal(self) -> np.ndarray:
        return np.array((-self.direction[1], self.direction[0]))

    def project(self, point: np.ndarray) -> np.ndarray:
        point = np.asarray(point, dtype=float)
        return point - (float(self.normal @ point) - self.offset) * self.normal


@dataclass
class _Chain:
    keys: list
    owners: tuple
    kind: str  # "inner" | "outline" | "seam"
    lines: list = field(default_factory=list)
    inner_points: list = field(default_factory=list)
    reverted: bool = False
    fixed: bool = False  # outline kept as it is
    level: int = 0  # fitting level (index into _LEVELS)
    xy: object = None
    refine: object = None
    ridge: object = None
    off_ridge: bool = False  # not on the plane intersection line: a height step beside it
    part: tuple | None = None  # (first, last) vertex index of the ridge part of a longer chain (curved building)


# --------------------------------------------------------------------------- geometry helpers


def _angle_diff(first: float, second: float, period: float = math.pi) -> float:
    value = (first - second) % period
    return min(value, period - value)


def dominant_directions(footprint: Polygon, *, min_edge_m: float = 4.0, min_delta_deg: float = 10.0, refine: bool = False) -> list[float]:
    """Return snapping directions (radians modulo pi): the main axis pair plus long edges in other directions."""
    if footprint is None or footprint.is_empty:
        return [0.0, math.pi / 2.0]
    simple = footprint.simplify(0.3)
    sine = cosine = 0.0
    edges: list[tuple[float, float]] = []
    coordinates = np.asarray(simple.exterior.coords, dtype=float)
    for first, second in zip(coordinates[:-1], coordinates[1:], strict=False):
        dx, dy = second - first
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            continue
        angle = math.atan2(dy, dx) % math.pi
        edges.append((angle, length))
        cosine += length * math.cos(4.0 * angle)
        sine += length * math.sin(4.0 * angle)
    base = (0.25 * math.atan2(sine, cosine)) % (math.pi / 2.0) if abs(sine) + abs(cosine) > 1e-12 else 0.0
    # ``refine``: a skewed plan pulls the mean off both of its directions, so only the edges near it decide
    near = [(angle, length) for angle, length in edges if abs(math.remainder(angle - base, math.pi / 2.0)) <= math.radians(min_delta_deg) / 2.0]
    if refine and near:
        base += math.atan2(sum(length * math.sin(4.0 * (angle - base)) for angle, length in near),
                           sum(length * math.cos(4.0 * (angle - base)) for angle, length in near)) / 4.0
        base %= math.pi / 2.0
    directions = [base, (base + math.pi / 2.0) % math.pi]
    delta = math.radians(min_delta_deg)
    # long edges in further directions (a bevel or survey cut) add their direction, longest first
    for angle, length in sorted(edges, key=lambda item: -item[1]):
        if length < min_edge_m:
            break
        if all(_angle_diff(angle, known) >= delta for known in directions):
            directions.append(angle)
    return directions


def _densify(points: np.ndarray, spacing: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Samples along a polyline and their weights (segment length per sample)."""
    samples, weights = [], []
    for start, end in zip(points[:-1], points[1:], strict=False):
        length = float(np.linalg.norm(end - start))
        if length <= 1e-12:
            continue
        count = max(1, int(math.ceil(length / spacing)))
        t = (np.arange(count) + 0.5) / count
        samples.append(start + t[:, None] * (end - start))
        weights.append(np.full(count, length / count))
    if not samples:
        return points[:1].copy(), np.ones(1)
    return np.vstack(samples), np.concatenate(weights)


def _fit_line(points: np.ndarray, directions: list[float], snap: float, fit_tolerance: float | None = None) -> _Line:
    """Weighted total-least-squares line through a polyline, snapped to a dominant direction.

    The snapped direction is used only when the snapped line still follows the polyline within
    ``fit_tolerance`` (a long edge a few degrees off the building axis keeps its own direction).
    """
    samples, weights = _densify(points)
    total = float(weights.sum())
    centre = (samples * weights[:, None]).sum(axis=0) / max(total, 1e-12)
    if len(points) >= 2 and np.linalg.norm(points[-1] - points[0]) > 1e-9 and len(samples) > 1:
        centred = samples - centre
        covariance = (centred * weights[:, None]).T @ centred
        values, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, int(np.argmax(values))]
    else:
        direction = np.array((1.0, 0.0))
    chord = points[-1] - points[0]
    if float(direction @ chord) < 0:
        direction = -direction
    angle = math.atan2(direction[1], direction[0])
    best = min(directions, key=lambda value: _angle_diff(angle, value)) if directions else None
    if best is not None and _angle_diff(angle, best) <= snap:
        snapped = np.array((math.cos(best), math.sin(best)))
        snapped = snapped if float(snapped @ direction) >= 0 else -snapped
        normal = np.array((-snapped[1], snapped[0]))
        spread = samples @ normal - float(normal @ centre)
        if fit_tolerance is None or float(np.max(np.abs(spread))) <= fit_tolerance:
            direction = snapped
    direction = direction / np.linalg.norm(direction)
    line = _Line(direction, 0.0)
    line.offset = float(line.normal @ centre)
    projections = samples @ direction
    line.length = float(projections.max() - projections.min()) if len(projections) else 0.0
    return line


def _intersect(first: _Line, second: _Line) -> np.ndarray | None:
    matrix = np.vstack((first.normal, second.normal))
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    return np.linalg.solve(matrix, np.array((first.offset, second.offset)))


def _line_angle(first: _Line, second: _Line) -> float:
    return _angle_diff(math.atan2(first.direction[1], first.direction[0]), math.atan2(second.direction[1], second.direction[0]))


def _douglas_peucker(points: np.ndarray, epsilon: float) -> list[int]:
    """Indices kept by Douglas-Peucker (first and last always)."""
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        chord = points[last] - points[first]
        length = float(np.linalg.norm(chord))
        middle = points[first + 1:last]
        if length < 1e-12:
            distances = np.linalg.norm(middle - points[first], axis=1)
        else:
            distances = np.abs(chord[0] * (middle[:, 1] - points[first][1]) - chord[1] * (middle[:, 0] - points[first][0])) / length
        worst = int(np.argmax(distances))
        if float(distances[worst]) > epsilon:
            split = first + 1 + worst
            keep.add(split)
            stack.extend(((first, split), (split, last)))
    return sorted(keep)


def _polyline_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.0


def fit_straight_pieces(
    points: np.ndarray,
    *,
    tolerance: float,
    min_segment: float,
    directions: list[float],
    snap_deg: float,
    merge_offset: float,
    max_shift: float,
    refine=None,
) -> tuple[list[_Line], list[np.ndarray]]:
    """Split a staircase polyline into straight lines; return the lines and the inner corner points.

    The corner points join consecutive lines (their intersection, or two points of a short
    perpendicular jog between parallel lines).  The polyline's end points are not part of the
    result: they belong to the chain's nodes.
    """
    points = np.asarray(points, dtype=float)
    snap = math.radians(snap_deg)
    if len(points) < 2:
        return [], []
    breaks = _douglas_peucker(points, tolerance)
    pieces = [[breaks[index], breaks[index + 1]] for index in range(len(breaks) - 1)]

    def fit(piece) -> _Line:
        return _fit_line(points[piece[0]:piece[1] + 1], directions, snap, fit_tolerance=max(tolerance, 0.1))

    lines = [fit(piece) for piece in pieces]

    def piece_length(index: int) -> float:
        """Chord length: a spike that runs out and back is short however long its path is."""
        return float(np.linalg.norm(points[pieces[index][1]] - points[pieces[index][0]]))

    def merge(first: int, last: int) -> None:
        pieces[first:last + 1] = [[pieces[first][0], pieces[last][1]]]
        lines[first:last + 1] = [fit(pieces[first])]

    def gap(first: _Line, second: _Line, at: np.ndarray) -> float:
        return abs(float(first.normal @ (second.project(at) - first.project(at))))

    parallel = math.radians(4.0)
    notch_depth, notch_length = min(2.5 * merge_offset, 0.5), min(3.0 * min_segment, 2.0)
    spike_width = max(0.6, 3.0 * merge_offset)
    changed = True
    rounds = 0
    while changed and rounds < 4 * len(points) + 10:
        changed = False
        rounds += 1
        # 0. a thin spike (out along a line and straight back, maybe over a short tip) is removed:
        #    the neighbours meet directly
        for index in range(len(lines) - 1):
            for tip in (0, 1):
                last = index + 1 + tip
                if last >= len(lines) or len(lines) <= 2 + tip:
                    continue
                first, second = lines[index], lines[last]
                if float(first.direction @ second.direction) > -math.cos(math.radians(25.0)):
                    continue
                if tip and piece_length(index + 1) > spike_width:
                    continue
                if gap(first, second, points[pieces[last][0]]) > spike_width:
                    continue
                if index > 0:
                    pieces[index - 1][1] = pieces[last][1]
                else:
                    pieces[last + 1][0] = pieces[index][0]
                del pieces[index:last + 1]
                del lines[index:last + 1]
                changed = True
                break
            if changed:
                break
        if changed:
            continue
        # 1. neighbours on the same line merge
        for index in range(len(lines) - 1):
            first, second = lines[index], lines[index + 1]
            if _line_angle(first, second) <= parallel and gap(first, second, points[pieces[index + 1][0]]) <= merge_offset:
                merge(index, index + 1)
                changed = True
                break
        if changed:
            continue
        # 2. the shortest piece below the minimum is resolved
        order = sorted(range(len(lines)), key=piece_length)
        for index in order:
            if piece_length(index) >= min_segment or len(lines) == 1:
                break
            if index == 0 or index == len(lines) - 1:
                neighbour = 1 if index == 0 else index - 1
                if piece_length(index) >= 0.5 * min_segment and _line_angle(lines[index], lines[neighbour]) >= math.radians(30.0):
                    continue  # a short wall piece at a node (a facade jog) stays
                merge(min(index, neighbour), max(index, neighbour))
                changed = True
                break
            previous, following = lines[index - 1], lines[index + 1]
            if _line_angle(previous, following) > math.radians(10.0):
                corner = _intersect(previous, following)
                if corner is not None and float(np.linalg.norm(corner - points[pieces[index][0]])) <= max_shift + piece_length(index):
                    # a tiny piece between two crossing lines: the lines meet directly
                    pieces[index - 1][1] = pieces[index][1]
                    del pieces[index]
                    del lines[index]
                    changed = True
                    break
                merge(index - 1, index)
                changed = True
                break
            if gap(previous, following, points[pieces[index][0]]) <= merge_offset:
                merge(index - 1, index + 1)
                changed = True
                break
            # a real jog between parallel lines: keep it, exactly perpendicular
            perpendicular = np.array((-previous.direction[1], previous.direction[0]))
            chord = points[pieces[index][1]] - points[pieces[index][0]]
            if float(perpendicular @ chord) < 0:
                perpendicular = -perpendicular
            jog = _Line(perpendicular, 0.0, piece_length(index))
            middle = (points[pieces[index][0]] + points[pieces[index][1]]) / 2.0
            jog.offset = float(jog.normal @ middle)
            lines[index] = jog
        if changed:
            continue
        # 3. a small notch, bump or tooth between two collinear lines is generalised away
        for first in range(len(lines) - 2):
            for last in range(first + 2, min(len(lines), first + 6)):
                outer_a, outer_b = lines[first], lines[last]
                if _line_angle(outer_a, outer_b) > parallel or gap(outer_a, outer_b, points[pieces[last][0]]) > merge_offset:
                    continue
                if float(outer_a.direction @ outer_b.direction) < 0:
                    continue
                start, stop = pieces[first][1], pieces[last][0]
                detail = points[start:stop + 1]
                along = (detail - points[start]) @ outer_a.direction
                if float(along.max() - along.min()) >= notch_length:
                    continue
                if float(np.max(np.abs(detail @ outer_a.normal - outer_a.offset))) > notch_depth:
                    continue
                merge(first, last)
                changed = True
                break
            if changed:
                break
    if refine is not None:
        # the measured height jump decides where a step line lies, not the raster label boundary
        # (short connectors keep their place between the refined long lines)
        lines = [refine(line, points[piece[0]:piece[1] + 1]) if piece_length(index) >= max(1.0, min_segment) else line
                 for index, (line, piece) in enumerate(zip(lines, pieces, strict=True))]
    corners: list[np.ndarray] = []
    for index in range(len(lines) - 1):
        first, second = lines[index], lines[index + 1]
        at = points[pieces[index][1]]
        corner = _intersect(first, second) if _line_angle(first, second) > math.radians(10.0) else None
        if corner is not None and float(np.linalg.norm(corner - at)) <= max_shift:
            corners.append(corner)
        else:
            # parallel lines (or a far intersection): a perpendicular connector at the break
            corners.append(first.project(at))
            corners.append(second.project(at))
    return lines, corners


# --------------------------------------------------------------------------- planar graph


def _plane_xy_line(first: RoofPlane, second: RoofPlane) -> tuple[float, float, float] | None:
    n1, n2 = np.asarray(first.normal, dtype=float), np.asarray(second.normal, dtype=float)
    if abs(n1[2]) < 1e-9 or abs(n2[2]) < 1e-9:
        return None
    a = -(n1[0] / n1[2] - n2[0] / n2[2])
    b = -(n1[1] / n1[2] - n2[1] / n2[2])
    c = -(float(first.d) / n1[2] - float(second.d) / n2[2])
    return float(a), float(b), float(c)


def _plane_heights(plane: RoofPlane, xy: np.ndarray) -> np.ndarray:
    normal = np.asarray(plane.normal, dtype=float)
    return -(xy @ normal[:2] + float(plane.d)) / float(normal[2])


def _node_rings(rings: list[list], pos: dict, tolerance: float = 0.05) -> list[list]:
    """Insert every vertex that lies on (or within ``tolerance`` of) another ring's edge into that edge.

    The raster clean-up can leave T-junctions a few centimetres open (an island cut by a seam whose
    neighbour vertex moved); noding them makes the boundary between the two cells one shared chain.
    """
    keys = list(pos)
    coordinates = np.asarray([pos[key] for key in keys], dtype=float)

    def noded(ring: list, limit: float) -> list:
        own = set(ring)
        out = []
        for position, start_key in enumerate(ring):
            end_key = ring[(position + 1) % len(ring)]
            out.append(start_key)
            start, end = pos[start_key], pos[end_key]
            vector = end - start
            length2 = float(vector @ vector)
            if length2 <= 1e-16:
                continue
            t = ((coordinates - start) @ vector) / length2
            closest = start + np.clip(t, 0.0, 1.0)[:, None] * vector
            distance = np.linalg.norm(coordinates - closest, axis=1)
            length = math.sqrt(length2)
            hits = np.flatnonzero((distance < limit) & (t * length > 1e-4) & ((1.0 - t) * length > 1e-4))
            for index in hits[np.argsort(t[hits])]:
                key = keys[int(index)]
                if key not in own and (not out or out[-1] != key):
                    out.append(key)
        return out

    result = []
    for ring in rings:
        out = noded(ring, tolerance)
        if tolerance > 1e-6 and len(out) != len(ring) and not Polygon([pos[key] for key in out]).is_valid:
            out = noded(ring, 1e-6)  # snapping this ring would pinch it: exact noding only
        result.append(out)
    return result


def _build_graph(rings: list[list]) -> tuple[dict, dict]:
    edges: dict = {}
    neighbours: dict = {}
    for index, ring in enumerate(rings):
        for position, vertex in enumerate(ring):
            other = ring[(position + 1) % len(ring)]
            if other == vertex:
                continue
            edges.setdefault(frozenset((vertex, other)), []).append(index)
            neighbours.setdefault(vertex, set()).add(other)
            neighbours.setdefault(other, set()).add(vertex)
    return edges, neighbours


def _chains(rings: list[list], pos: dict) -> tuple[list[_Chain], set] | None:
    edges, neighbours = _build_graph(rings)
    if any(len(owners) > 2 for owners in edges.values()):
        return None

    def owners(a, b) -> tuple:
        return tuple(sorted(edges[frozenset((a, b))]))

    nodes = set()
    for vertex, around in neighbours.items():
        if len(around) != 2:
            nodes.add(vertex)
            continue
        first, second = tuple(around)
        if owners(vertex, first) != owners(vertex, second):
            nodes.add(vertex)
    visited: set = set()
    chains: list[_Chain] = []

    def walk(start, following) -> list:
        chain = [start, following]
        visited.add(frozenset((start, following)))
        while chain[-1] not in nodes:
            nxt = [item for item in neighbours[chain[-1]] if item != chain[-2]]
            if not nxt:
                break
            edge = frozenset((chain[-1], nxt[0]))
            if edge in visited:
                break
            visited.add(edge)
            chain.append(nxt[0])
        return chain

    for node in sorted(nodes):
        for other in sorted(neighbours[node]):
            if frozenset((node, other)) not in visited:
                keys = walk(node, other)
                chains.append(_Chain(keys, owners(keys[0], keys[1]), ""))
    # closed loops without any node (an island region, a single-region outline): split at two pseudo nodes
    for edge in list(edges):
        if edge in visited:
            continue
        start = next(iter(edge))
        loop = [start]
        previous, current = None, start
        while True:
            options = [item for item in neighbours[current] if item != previous and frozenset((current, item)) not in visited]
            if not options:
                break
            nxt = options[0]
            visited.add(frozenset((current, nxt)))
            previous, current = current, nxt
            if current == start:
                break
            loop.append(current)
        if len(loop) < 3:
            continue
        xy = np.asarray([pos[key] for key in loop], dtype=float)
        first = int(np.argmax(np.linalg.norm(xy - xy.mean(axis=0), axis=1)))
        second = int(np.argmax(np.linalg.norm(xy - xy[first], axis=1)))
        first, second = sorted((first, second))
        if first == second:
            continue
        nodes.update((loop[first], loop[second]))
        ring = loop[first:] + loop[:first]
        cut = second - first
        part_a = ring[:cut + 1]
        part_b = ring[cut:] + [ring[0]]
        chain_owners = owners(loop[0], loop[1])
        chains.append(_Chain(part_a, chain_owners, ""))
        chains.append(_Chain(part_b, chain_owners, ""))
    return chains, nodes


# --------------------------------------------------------------------------- main entry


def _ridge_part(xy: np.ndarray, offsets: np.ndarray, cfg: Mapping[str, object]) -> tuple[int, int] | None:
    """(first, last) vertex index of the longest stretch of a chain that is a ridge on the plane intersection line: at
    least ``ridge_share`` of its vertices within ``ridge_max_offset_m`` of the line, none beyond ``ridge_max_outlier_m``,
    at least ``ridge_part_min_m`` long and 60 % of the chain; None otherwise (O(n^2) over the chain vertices)."""
    near = np.abs(offsets) <= float(cfg["ridge_max_offset_m"])
    ok = np.abs(offsets) <= float(cfg["ridge_max_outlier_m"])
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))))
    counts = np.concatenate(([0], np.cumsum(near)))
    best = None
    for first in range(len(xy)):
        if not near[first]:
            continue
        last = first
        while last + 1 < len(xy) and ok[last + 1]:
            last += 1
        for end in range(last, first, -1):  # the farthest end with enough vertices on the line
            if near[end] and (counts[end + 1] - counts[first]) / (end - first + 1) >= float(cfg["ridge_share"]):
                length = along[end] - along[first]
                if best is None or length > best[0]:
                    best = (length, first, end)
                break
    if best is None or best[0] < float(cfg["ridge_part_min_m"]) or best[0] < 0.6 * along[-1]:
        return None
    return best[1], best[2]


def straighten_partition(
    cells: list[Polygon],
    labels,
    planes: list[RoofPlane],
    footprint: Polygon | None,
    *,
    settings: Mapping[str, object] | None = None,
    keep_outline: bool = False,
    dsm_xyz: np.ndarray | None = None,
    resolution: float = 0.1,
) -> tuple[list[Polygon], dict]:
    """Return straightened cells (same order and labels) and a report.

    ``keep_outline`` keeps the outer boundary exactly (a facade-derived footprint is already
    straight); otherwise the outline is straightened as well, with its own tolerance.
    ``dsm_xyz`` (roof DSM points) enables the residual guard.  On any failure the input
    cells are returned unchanged with the reason in the report.
    """
    cfg = straighten_settings(settings)
    labels = np.asarray(labels, dtype=int)
    report: dict = {"applied": False, "chains": 0, "reverted": 0, "reason": ""}
    if not cfg["enabled"]:
        report["reason"] = "disabled"
        return cells, report
    if not cells or len(labels) != len(cells) or any((not isinstance(cell, Polygon)) or cell.is_empty for cell in cells):
        report["reason"] = "no cells"
        return cells, report
    try:
        for tolerances in _NODE_TOLERANCES_M:
            attempt = dict(report)
            result = _straighten(cells, labels, planes, footprint, cfg, keep_outline, dsm_xyz, resolution, attempt, tolerances)
            if attempt["reason"] != UNREPAIRABLE or not cfg.get("fine_noding"):
                break
        return result
    except Exception as exc:  # noqa: BLE001 - straightening is cosmetic; the raster partition always remains usable
        report["reason"] = f"failed: {type(exc).__name__}: {exc}"
        return cells, report


def _straighten(cells, labels, planes, footprint, cfg, keep_outline, dsm_xyz, resolution, report, node_tolerances):
    pos: dict = {}
    rings: list[list] = []
    for cell in cells:
        ring = []
        coordinates = np.asarray(cell.exterior.coords[:-1], dtype=float)
        for point in coordinates:
            key = _key(point)
            pos.setdefault(key, np.asarray(point, dtype=float))
            if not ring or ring[-1] != key:
                ring.append(key)
        if len(ring) > 1 and ring[0] == ring[-1]:
            ring.pop()
        rings.append(ring)
    raw_rings = rings
    original_pos = {key: value.copy() for key, value in pos.items()}
    found = None
    for tolerance in node_tolerances:
        rings = _node_rings(raw_rings, pos, tolerance)
        found = _chains(rings, pos)
        if found is not None:
            break
    if found is None:
        report["reason"] = "partition edges shared by more than two cells"
        return cells, report
    chains, nodes = found
    union = unary_union(cells)
    outline_polygon = union if isinstance(union, Polygon) else (footprint or union)
    directions = dominant_directions(outline_polygon if isinstance(outline_polygon, Polygon) else footprint,
                                     min_edge_m=float(cfg["direction_min_edge_m"]), min_delta_deg=float(cfg["direction_min_delta_deg"]),
                                     refine=bool(cfg["refine_direction"]))
    report["directions_deg"] = [round(math.degrees(value), 2) for value in directions]
    straighten_outline = bool(cfg["straighten_outline"]) and not keep_outline
    vertices_before = len(pos)

    dsm = np.asarray(dsm_xyz, dtype=float) if dsm_xyz is not None and len(dsm_xyz) else None
    if dsm is not None:
        dsm = dsm[np.isfinite(dsm).all(axis=1)]
    member = _cell_membership(cells, dsm) if dsm is not None and len(dsm) else None

    # ---- fit every chain (finer levels are the fallback before a chain keeps its raster course)
    counts = {"ridge": 0, "step": 0, "outline": 0, "seam": 0, "fixed": 0}

    def fit(chain: _Chain) -> None:
        scale_tolerance, scale_segment, scale_merge = _LEVELS[chain.level]
        if chain.kind == "ridge" and chain.level == 0:
            chain.lines, chain.inner_points = [chain.ridge], []
            if chain.part is not None:  # the ridge part on the plane intersection, the rest of the chain as straight pieces
                first, last = chain.part
                ends = []
                for piece in (chain.xy[:first + 1], chain.xy[last:]):
                    ends.append(fit_straight_pieces(piece, tolerance=float(cfg["step_tolerance_m"]), min_segment=float(cfg["min_segment_m"]),
                                                    directions=directions, snap_deg=float(cfg["snap_deg"]), merge_offset=float(cfg["merge_offset_m"]),
                                                    max_shift=float(cfg["max_shift_m"])) if len(piece) >= 2 and _polyline_length(piece) > 1e-6 else ([], []))
                (before, before_corners), (after, after_corners) = ends

                def joint(other: _Line, near_point: np.ndarray) -> np.ndarray:
                    hit = _intersect(other, chain.ridge) if _line_angle(other, chain.ridge) > math.radians(5.0) else None
                    if hit is not None and float(np.linalg.norm(hit - near_point)) <= float(cfg["ridge_max_outlier_m"]):
                        return hit
                    return chain.ridge.project(near_point)

                lines = [*before, chain.ridge, *after]
                inner = [*before_corners, *([joint(before[-1], chain.xy[first])] if before else []),
                         *([joint(after[0], chain.xy[last])] if after else []), *after_corners]
                chain.lines, chain.inner_points = lines, inner
            return
        outline = chain.kind == "outline"
        lines, corners = fit_straight_pieces(
            chain.xy, tolerance=float(cfg["outline_tolerance_m" if outline else "step_tolerance_m"]) * scale_tolerance,
            min_segment=float(cfg["min_segment_m"]) * scale_segment, directions=directions, snap_deg=float(cfg["snap_deg"]),
            merge_offset=float(cfg["outline_merge_offset_m" if outline else "merge_offset_m"]) * scale_merge,
            max_shift=float(cfg["outline_max_shift_m" if outline else "max_shift_m"]), refine=chain.refine,
        )
        chain.lines, chain.inner_points = lines, corners

    for chain in chains:
        chain.xy = np.asarray([pos[key] for key in chain.keys], dtype=float)
        xy = chain.xy
        if len(chain.owners) == 1:
            chain.kind = "outline"
            if not straighten_outline:
                chain.fixed = True
                counts["fixed"] += 1
                continue
            fit(chain)
            counts["outline"] += 1
            continue
        first_label, second_label = (int(labels[index]) for index in chain.owners)
        if first_label == second_label or not (0 < first_label <= len(planes)) or not (0 < second_label <= len(planes)):
            chain.kind = "seam"  # an artificial cut (island slicing): a straight segment between its nodes
            counts["seam"] += 1
            continue
        chain.kind = "step"
        chain.refine = _step_refiner(dsm, member, chain.owners, labels, planes, float(cfg["max_shift_m"])) if member is not None else None
        first_plane, second_plane = planes[first_label - 1], planes[second_label - 1]
        line = _plane_xy_line(first_plane, second_plane)
        if line is not None and math.hypot(line[0], line[1]) >= 0.04:
            norm = math.hypot(line[0], line[1])
            offsets = (xy @ np.array(line[:2]) + line[2]) / norm
            near = np.abs(offsets) <= float(cfg["ridge_max_offset_m"])
            if float(np.mean(near)) >= float(cfg["ridge_share"]) and float(np.max(np.abs(offsets))) <= float(cfg["ridge_max_outlier_m"]):
                # ridge, hip or valley: the boundary is the plane intersection line
                normal = np.array(line[:2]) / norm
                direction = np.array((normal[1], -normal[0]))
                chord = xy[-1] - xy[0]
                if float(direction @ chord) < 0:
                    direction = -direction
                ridge = _Line(direction, 0.0, _polyline_length(xy))
                ridge.offset = float(-line[2] / norm) if float(ridge.normal @ normal) > 0 else float(line[2] / norm)
                chain.ridge = ridge
                chain.kind = "ridge"
                counts["ridge"] += 1
                fit(chain)
                continue
            part = _ridge_part(xy, offsets, cfg)
            if part is not None:
                # a long ridge of a curved building: its straight part lies on this plane pair's intersection line, the
                # ends that bend away follow their own course (ridge polyline per straight roof part)
                normal = np.array(line[:2]) / norm
                direction = np.array((normal[1], -normal[0]))
                if float(direction @ (xy[part[1]] - xy[part[0]])) < 0:
                    direction = -direction
                ridge = _Line(direction, 0.0, _polyline_length(xy[part[0]:part[1] + 1]))
                ridge.offset = float(-line[2] / norm) if float(ridge.normal @ normal) > 0 else float(line[2] / norm)
                chain.ridge, chain.part, chain.kind = ridge, part, "ridge"
                counts["ridge"] += 1
                fit(chain)
                continue
        fit(chain)
        counts["step"] += 1

    def degrade(chain: _Chain) -> None:
        """Next finer fitting level; after the last one the chain keeps its original course.  A ridge that does not fit its
        plane intersection line is a height step beside it: one straight line along its own course first, then the pieces
        of the coarse level, not at once the finer levels that follow (and at last keep) the raster teeth."""
        if chain.kind == "ridge" and chain.level == 0:
            if chain.off_ridge:
                chain.kind = "step"
            else:
                chain.off_ridge, chain.part = True, None
                chain.ridge = _fit_line(chain.xy, directions, math.radians(float(cfg["snap_deg"])), fit_tolerance=float(cfg["step_tolerance_m"]))
            fit(chain)
            return
        chain.level += 1
        if chain.level >= len(_LEVELS):
            chain.reverted = True
        else:
            fit(chain)

    report.update({"chains": len(chains), **{f"{name}_chains": value for name, value in counts.items()}})

    # ---- node positions: least-squares intersection of the incident chain-end lines
    incident: dict = {}
    for index, chain in enumerate(chains):
        incident.setdefault(chain.keys[0], []).append((index, 0))
        incident.setdefault(chain.keys[-1], []).append((index, -1))

    def place_nodes() -> dict:
        placed: dict = {}
        for node in nodes:
            origin = original_pos[node]
            ends = incident.get(node, [])
            if any(chains[i].reverted for i, _end in ends):
                placed[node] = origin  # a reverted chain keeps its exact original course, end points included
                continue
            fixed_outline = [chains[i] for i, _end in ends if chains[i].fixed]
            constraints = []
            kinds = []
            for index, end in ends:
                chain = chains[index]
                if chain.reverted or chain.fixed or not chain.lines:
                    continue
                line = chain.lines[0] if end == 0 else chain.lines[-1]
                constraints.append((line, max(0.5, min(line.length, 10.0))))
                kinds.append(chain.kind)
            if not constraints:
                placed[node] = origin
                continue
            shift_limit = float(cfg["max_shift_m"])
            if fixed_outline:
                # the node slides along the fixed outline: intersect with the outline edges next to it
                shift_limit = float(cfg["outline_max_shift_m"])
                candidates = []
                around = [chain.keys[1] if chain.keys[0] == node else chain.keys[-2] for chain in fixed_outline]
                if len(around) != 2:
                    placed[node] = origin
                    continue
                u, v = original_pos[around[0]] - origin, original_pos[around[1]] - origin
                if float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12) > -0.995:
                    placed[node] = origin  # an outline corner never moves
                    continue
                for chain in fixed_outline:
                    neighbour = chain.keys[1] if chain.keys[0] == node else chain.keys[-2]
                    vector = original_pos[neighbour] - origin
                    length = float(np.linalg.norm(vector))
                    if length < 1e-9:
                        continue
                    edge = _Line(vector / length, 0.0, length)
                    edge.offset = float(edge.normal @ origin)
                    for line, _weight in constraints:
                        if _line_angle(edge, line) < math.radians(15.0):
                            continue
                        hit = _intersect(edge, line)
                        if hit is not None and 0.0 <= float((hit - origin) @ edge.direction) <= length - 1e-3:
                            candidates.append(hit)
                if not candidates:
                    placed[node] = origin
                    continue
                target = min(candidates, key=lambda item: float(np.linalg.norm(item - origin)))
            else:
                # wall corners first: a node on the outline lies on the outline lines; an inner line only ends there
                walls = [(line, weight) for (line, weight), kind in zip(constraints, kinds, strict=True) if kind == "outline"]
                inner = [(line, weight) for (line, weight), kind in zip(constraints, kinds, strict=True) if kind != "outline"]
                target = None
                if len(walls) >= 2 and max(_line_angle(a, b) for (a, _wa) in walls for (b, _wb) in walls) > math.radians(10.0):
                    target = _least_squares_point(walls, origin)
                elif walls and inner:
                    wall = max(walls, key=lambda item: item[1])[0]
                    hits = [hit for line, _weight in inner if _line_angle(wall, line) > math.radians(15.0) and (hit := _intersect(wall, line)) is not None]
                    if hits:
                        target = min(hits, key=lambda item: float(np.linalg.norm(item - origin)))
                if target is None:
                    target = _least_squares_point(constraints, origin)
            placed[node] = target if float(np.linalg.norm(target - origin)) <= shift_limit else origin
        return placed

    def chain_points(chain: _Chain, placed: dict) -> list[np.ndarray]:
        if chain.reverted or chain.fixed:
            inner = [original_pos[key] for key in chain.keys[1:-1]]
        elif chain.kind == "seam":
            inner = []
        else:
            inner = list(chain.inner_points)
        return [placed.get(chain.keys[0], original_pos[chain.keys[0]]), *inner, placed.get(chain.keys[-1], original_pos[chain.keys[-1]])]

    # directed chain lookup: (start key, second key) -> (chain index, forward)
    lookup: dict = {}
    for index, chain in enumerate(chains):
        lookup[(chain.keys[0], chain.keys[1])] = (index, True)
        lookup[(chain.keys[-1], chain.keys[-2])] = (index, False)

    def cell_rings(placed: dict) -> list[list[np.ndarray]] | None:
        geometry = {index: chain_points(chain, placed) for index, chain in enumerate(chains)}
        result = []
        for ring in rings:
            start = next((position for position, key in enumerate(ring) if key in nodes), None)
            if start is None:
                return None
            ordered = ring[start:] + ring[:start]
            points: list[np.ndarray] = []
            members: list[int] = []
            position = 0
            guard = 0
            while position < len(ordered) and guard <= len(ordered) + 1:
                guard += 1
                here, following = ordered[position], ordered[(position + 1) % len(ordered)]
                found = lookup.get((here, following))
                if found is None:
                    return None
                index, forward = found
                coordinates = geometry[index] if forward else geometry[index][::-1]
                points.extend(coordinates[:-1])
                members.append(index)
                position += len(chains[index].keys) - 1
            result.append((points, members))
        return result

    def polygons(placed: dict):
        built = cell_rings(placed)
        if built is None:
            return None, None
        shapes, members = [], []
        for points, chain_ids in built:
            cleaned = []
            for point in points:
                if not cleaned or float(np.linalg.norm(point - cleaned[-1])) > 1e-6:
                    cleaned.append(np.asarray(point, dtype=float))
            if len(cleaned) > 1 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1e-6:
                cleaned.pop()
            shapes.append(Polygon(cleaned) if len(cleaned) >= 3 else Polygon())
            members.append(chain_ids)
        return shapes, members

    max_shift = float(cfg["max_shift_m"])
    reverted_by = {"shift": 0, "invalid": 0, "guard": 0}
    report["reverted_by"] = reverted_by
    refined = {"shift": 0, "invalid": 0, "guard": 0}
    report["refined_by"] = refined

    def step_down(chain: _Chain, why: str) -> None:
        degrade(chain)
        if chain.reverted:
            reverted_by[why] += 1
        else:
            refined[why] += 1

    # a chain that moved too far from its original course is fitted finer, at last reverted
    for _level in range(len(_LEVELS) + 2):  # + 2: a ridge is one line beside the intersection, then a step first
        probe = place_nodes()
        moved = False
        for chain in chains:
            if chain.fixed or chain.reverted or chain.kind == "seam":
                continue
            new = LineString(chain_points(chain, probe))
            old = LineString([original_pos[key] for key in chain.keys])
            limit = float(cfg["outline_max_shift_m"]) if chain.kind == "outline" else max_shift
            if chain.kind == "ridge" and chain.level == 0:
                limit = max(limit, float(cfg["ridge_max_outlier_m"]))  # the plane intersection is the ridge; raster outliers are not
            mean_limit = float(cfg["max_mean_shift_m"])
            if chain.kind == "ridge" and chain.off_ridge:
                mean_limit = max(mean_limit, float(cfg["step_tolerance_m"]))  # one line instead of teeth: the step tolerance on average
            far, mean = _deviation(new, old)
            if far > limit + 0.05 or mean > mean_limit or not new.is_simple:
                step_down(chain, "shift")
                moved = True
        if not moved:
            break

    original_area = float(union.area)

    def find_bad(shapes: list[Polygon]) -> set[int]:
        import shapely

        bad = {index for index, shape in enumerate(shapes) if shape.is_empty or not shape.is_valid or shape.area < 1e-4}
        if bad:
            return bad
        tree = shapely.STRtree(shapes)
        for index, shape in enumerate(shapes):
            for other in tree.query(shape):
                other = int(other)
                if other > index and shape.intersection(shapes[other]).area > 1e-6:
                    bad.update((index, other))
        return bad

    def revertible(chain_id: int) -> bool:
        chain = chains[chain_id]
        return not chain.reverted and not chain.fixed and chain.kind != "seam"

    def snapshot(chain: _Chain) -> tuple:
        return chain.kind, chain.ridge, chain.off_ridge, chain.part, chain.level, chain.reverted, chain.lines, chain.inner_points

    def restore(chain: _Chain, state: tuple) -> None:
        chain.kind, chain.ridge, chain.off_ridge, chain.part, chain.level, chain.reverted, chain.lines, chain.inner_points = state

    shapes = members = None
    for _round in range(len(chains) * (len(_LEVELS) + 2) + 2):
        shapes, members = polygons(place_nodes())
        if shapes is None:
            report["reason"] = "ring reconstruction failed"
            return cells, report
        bad = find_bad(shapes)
        if not bad:
            break
        # one bad cell at a time: revert the single chain that repairs it, else all of its chains
        cell = min(bad)
        candidates = [chain_id for chain_id in dict.fromkeys(members[cell]) if revertible(chain_id)]
        if not candidates:
            candidates = [chain_id for index in bad for chain_id in dict.fromkeys(members[index]) if revertible(chain_id)]
            if not candidates:
                report["reason"] = UNREPAIRABLE
                return cells, report
            for chain_id in candidates:
                step_down(chains[chain_id], "invalid")
            continue
        repaired = False
        for chain_id in candidates:
            state = snapshot(chains[chain_id])
            degrade(chains[chain_id])
            trial, _members = polygons(place_nodes())
            if trial is not None:
                still = find_bad(trial)
                if cell not in still and len(still) < len(bad):
                    if chains[chain_id].reverted:
                        reverted_by["invalid"] += 1
                    else:
                        refined["invalid"] += 1
                    repaired = True
                    break
            restore(chains[chain_id], state)
        if not repaired:
            for chain_id in candidates:
                step_down(chains[chain_id], "invalid")
    else:
        report["reason"] = "no valid straightening"
        return cells, report
    new_union = unary_union(shapes)
    if not isinstance(new_union, Polygon) or abs(sum(shape.area for shape in shapes) - new_union.area) > 1e-6 * max(1.0, original_area):
        report["reason"] = "cells overlap or split"
        return cells, report
    if abs(new_union.area - original_area) > 0.05 * original_area or new_union.symmetric_difference(union).area > 0.1 * original_area:
        report["reason"] = "outline area changed too much"
        return cells, report

    # ---- DSM residual guard
    if dsm is not None and len(dsm) and planes:
        import shapely

        before = _residuals(cells, labels, planes, dsm, resolution)
        after = _residuals(shapes, labels, planes, dsm, resolution)
        covered = member >= 0

        def rises(trial: list[Polygon]) -> list[np.ndarray]:
            return local_rises(before[1], _residuals(trial, labels, planes, dsm, resolution)[1], dsm, resolution, covered)

        # local first (the mean below hides a small part of the roof at a wrong height): a chain that raises a patch goes
        # to its next safer level until the patch is gone
        patches = rises(shapes)
        report["local_patches"] = len(patches)
        while patches:
            area = sum(map(len, patches))
            taken_back = None
            for patch in patches:
                near = []
                for chain_id in range(len(chains)):
                    if revertible(chain_id):
                        old = LineString([original_pos[key] for key in chains[chain_id].keys])
                        reach = float(cfg["ridge_max_outlier_m"]) if chains[chain_id].kind == "ridge" else max_shift + 0.1
                        near.append((int(np.sum(shapely.distance(shapely.points(dsm[patch, :2]), old) <= reach)), chain_id))
                for hits, chain_id in sorted(near, key=lambda item: (-item[0], item[1])):
                    if not hits:
                        break
                    chain, state = chains[chain_id], snapshot(chains[chain_id])
                    while not chain.reverted and taken_back is None:
                        degrade(chain)
                        trial, _members = polygons(place_nodes())
                        if trial is not None and not find_bad(trial):
                            left = rises(trial)
                            if sum(map(len, left)) < area:
                                taken_back = trial, left
                    if taken_back is not None:
                        (reverted_by if chain.reverted else refined)["guard"] += 1
                        break
                    restore(chain, state)
                if taken_back is not None:
                    break
            if taken_back is None:
                break  # not caused by one chain alone: the mean guard below still holds
            shapes, patches = taken_back
        report["local_patches_left"] = len(patches)
        after = _residuals(shapes, labels, planes, dsm, resolution)
        report["dsm_rmse_before"], report["dsm_rmse_after"] = before[0], after[0]
        limit = float(cfg["max_rmse_increase_m"])
        guard_round = 0
        while after[0] is not None and before[0] is not None and after[0] > before[0] + limit and guard_round < 4 * len(_LEVELS):
            guard_round += 1
            # revert the chains with the largest local residual increase
            increase = after[1] - before[1]
            scores = []
            for chain_id, chain in enumerate(chains):
                if chain.reverted or chain.fixed or chain.kind == "seam":
                    continue
                old = LineString([original_pos[key] for key in chain.keys])
                region = old.buffer(max_shift + 0.1)
                inside = shapely.contains_xy(region, dsm[:, 0], dsm[:, 1])
                scores.append((float(np.nansum(increase[inside])), chain_id))
            scores = [item for item in scores if item[0] > 0]
            if not scores:
                break
            scores.sort(reverse=True)
            for _score, chain_id in scores[: max(1, len(scores) // 4)]:
                step_down(chains[chain_id], "guard")
            placed = place_nodes()
            shapes, members = polygons(placed)
            if shapes is None or any(shape.is_empty or not shape.is_valid for shape in shapes):
                report["reason"] = "invalid result in the residual guard"
                return cells, report
            after = _residuals(shapes, labels, planes, dsm, resolution)
            report["dsm_rmse_after"] = after[0]
        if after[0] is not None and before[0] is not None and after[0] > before[0] + limit:
            report["reason"] = "residual guard kept the raster boundaries"
            return cells, report
        new_union = unary_union(shapes)
        if not isinstance(new_union, Polygon) or abs(sum(shape.area for shape in shapes) - new_union.area) > 1e-6 * max(1.0, original_area):
            report["reason"] = "cells overlap after the residual guard"
            return cells, report

    # ---- drop vertices that are collinear in every ring that owns them
    shapes = _drop_collinear(shapes)
    if any(shape.is_empty or not shape.is_valid for shape in shapes):
        report["reason"] = "invalid after collinear clean-up"
        return cells, report
    from samcloud.buildings.extrude import _node_points, _split_ring, _triangulate_ring

    try:
        every = [point for shape in shapes for point in np.asarray(shape.exterior.coords[:-1], dtype=float)]
        noded = _node_points(every)
        for shape in shapes:
            _triangulate_ring(_split_ring(np.asarray(shape.exterior.coords[:-1], dtype=float), noded))
    except ValueError:
        report["reason"] = "not extrudable"
        return cells, report
    report.update({
        "applied": True,
        "reverted": sum(1 for chain in chains if chain.reverted),
        "ridges_as_steps": sum(1 for chain in chains if chain.off_ridge),
        "vertices_before": vertices_before,
        "vertices_after": len({_key(point) for shape in shapes for point in shape.exterior.coords[:-1]}),
        "max_shift_m": float(max((LineString(np.asarray(shape.exterior.coords)).hausdorff_distance(LineString(np.asarray(cell.exterior.coords))) for shape, cell in zip(shapes, cells, strict=True)), default=0.0)),
    })
    return shapes, report


def _least_squares_point(constraints: list, origin: np.ndarray) -> np.ndarray:
    """Weighted least-squares intersection of lines; a tiny pull to ``origin`` keeps parallel lines solvable."""
    matrix = np.zeros((2, 2))
    vector = np.zeros(2)
    for line, weight in constraints:
        normal = line.normal
        matrix += weight * np.outer(normal, normal)
        vector += weight * line.offset * normal
    regular = 1e-3
    return np.linalg.solve(matrix + regular * np.eye(2), vector + regular * np.asarray(origin, dtype=float))


def _deviation(new: LineString, old: LineString) -> tuple[float, float]:
    """(farthest distance of the new line from the old course, mean offset = area between them / length).

    The new line must stay near the old course everywhere; the old course may leave the new line
    where a thin spike or a small detail was generalised away, as long as the area between both
    lines stays small for the chain's length.
    """
    import shapely

    length = max(float(new.length), 1e-9)
    count = max(2, int(math.ceil(length / 0.25)) + 1)
    samples = shapely.line_interpolate_point(new, np.linspace(0.0, length, count))
    far = float(np.max(shapely.distance(samples, old)))
    ring = list(old.coords) + list(new.coords)[::-1]
    try:
        area = float(shapely.make_valid(Polygon(ring)).area) if len(ring) >= 4 else 0.0
    except Exception:  # noqa: BLE001 - a degenerate ring has no area between the lines
        area = 0.0
    return far, area / max(float(old.length), 1.0)


def _cell_membership(cells: list[Polygon], xyz: np.ndarray) -> np.ndarray:
    """Index of the cell covering each point (-1 outside every cell)."""
    import shapely

    member = np.full(len(xyz), -1, dtype=int)
    for index, cell in enumerate(cells):
        minx, miny, maxx, maxy = cell.bounds
        candidate = np.flatnonzero((member < 0) & (xyz[:, 0] >= minx) & (xyz[:, 0] <= maxx) & (xyz[:, 1] >= miny) & (xyz[:, 1] <= maxy))
        if len(candidate):
            member[candidate[shapely.contains_xy(cell, xyz[candidate, 0], xyz[candidate, 1])]] = index
    return member


def _step_refiner(xyz: np.ndarray, member: np.ndarray, owners: tuple, labels: np.ndarray, planes: list[RoofPlane], max_shift: float, clip: float = 1.0):
    """Return ``refine(line, piece_points)`` that moves a step line to the measured height jump.

    The DSM points of the two regions in a band around the line are assigned to the plane on
    their side; the offset (direction fixed) with the least clipped squared residual wins.
    """
    first, second = owners
    plane_a, plane_b = planes[int(labels[first]) - 1], planes[int(labels[second]) - 1]
    pool = np.flatnonzero((member == first) | (member == second))
    if len(pool) < 8:
        return None
    pool_xyz = xyz[pool]
    residual_a = np.minimum((pool_xyz[:, 2] - _plane_heights(plane_a, pool_xyz[:, :2])) ** 2, clip * clip)
    residual_b = np.minimum((pool_xyz[:, 2] - _plane_heights(plane_b, pool_xyz[:, :2])) ** 2, clip * clip)
    side_a = member[pool] == first

    def best_offset(direction: np.ndarray, centre: np.ndarray, half_length: float) -> tuple[float, float, float] | None:
        """(best cost, best offset, cost at the given line) for a line through ``centre`` with ``direction``."""
        normal = np.array((-direction[1], direction[0]))
        across = (pool_xyz[:, :2] - centre) @ normal
        position = (pool_xyz[:, :2] - centre) @ direction
        band = (np.abs(across) <= max_shift + 0.15) & (np.abs(position) <= half_length + 0.05)
        if int(band.sum()) < 8:
            return None
        t, ra, rb, sa = across[band], residual_a[band], residual_b[band], side_a[band]
        # which plane lies on the negative side of the line: decided by the original regions
        a_negative = float(np.mean(t[sa])) < float(np.mean(t[~sa])) if sa.any() and (~sa).any() else True
        order = np.argsort(t)
        t, ra, rb = t[order], ra[order], rb[order]
        low, high = (ra, rb) if a_negative else (rb, ra)
        # cost(c) = sum(low residual for t < c) + sum(high residual for t >= c)
        cost = np.concatenate(([0.0], np.cumsum(low))) + np.concatenate(([0.0], np.cumsum(high[::-1])))[::-1]
        cuts = np.concatenate(([t[0] - 1e-3], (t[:-1] + t[1:]) / 2.0, [t[-1] + 1e-3]))
        allowed = np.abs(cuts) <= max_shift
        if not allowed.any():
            return None
        cost = np.where(allowed, cost, np.inf)
        best = float(cost.min())
        # ties (a flat optimum) resolve to the cut nearest the fitted line
        candidates = np.flatnonzero(cost <= best + 1e-9)
        cut = float(cuts[candidates[np.argmin(np.abs(cuts[candidates]))]])
        current = float(cost[np.argmin(np.abs(np.where(allowed, cuts, np.inf)))])
        return best, cut, current

    def refine(line: _Line, piece: np.ndarray) -> _Line:
        along = piece @ line.direction
        half_length = float(along.max() - along.min()) / 2.0
        centre = line.project(piece[int(np.argmin(np.abs(along - (along.min() + along.max()) / 2.0)))])
        centre = centre + ((along.min() + along.max()) / 2.0 - float(centre @ line.direction)) * line.direction
        base = best_offset(line.direction, centre, half_length)
        if base is None:
            return line
        best_cost, best_cut, current = base
        best_direction = line.direction
        if half_length >= 0.75:
            # a small rotation only when the data clearly prefer it (the snapped direction otherwise wins)
            angle0 = math.atan2(line.direction[1], line.direction[0])
            for degrees in (-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0):
                angle = angle0 + math.radians(degrees)
                direction = np.array((math.cos(angle), math.sin(angle)))
                trial = best_offset(direction, centre, half_length)
                if trial is not None and trial[0] < 0.8 * best_cost - 0.05:
                    best_cost, best_cut, best_direction = trial[0], trial[1], direction
        if best_direction is line.direction and best_cost >= current - 1e-9:
            return line  # no measurable gain
        result = _Line(best_direction.copy(), 0.0, line.length)
        result.offset = float(result.normal @ centre) + best_cut
        return result

    return refine


def _residuals(cells: list[Polygon], labels: np.ndarray, planes: list[RoofPlane], xyz: np.ndarray, resolution: float) -> tuple[float | None, np.ndarray]:
    """RMS of DSM heights against the plane of the cell that covers them, plus the squared residual per point."""
    import shapely

    xyz = np.asarray(xyz, dtype=float)
    squared = np.full(len(xyz), np.nan)
    for cell, label in zip(cells, labels, strict=True):
        if not (0 < int(label) <= len(planes)) or cell.is_empty:
            continue
        minx, miny, maxx, maxy = cell.bounds
        candidate = np.flatnonzero((xyz[:, 0] >= minx) & (xyz[:, 0] <= maxx) & (xyz[:, 1] >= miny) & (xyz[:, 1] <= maxy))
        if not len(candidate):
            continue
        inside = candidate[shapely.contains_xy(cell, xyz[candidate, 0], xyz[candidate, 1])]
        heights = _plane_heights(planes[int(label) - 1], xyz[inside, :2])
        squared[inside] = (xyz[inside, 2] - heights) ** 2
    valid = np.isfinite(squared)
    if not valid.any():
        return None, np.zeros(len(xyz))
    return float(math.sqrt(float(np.mean(squared[valid])))), np.where(valid, squared, 0.0)


def local_rises(before: np.ndarray, after: np.ndarray, xyz: np.ndarray, resolution: float, covered: np.ndarray) -> list[np.ndarray]:
    """Connected patches (point indices, largest first) of at least ``LOCAL_PATCH_M2`` where the roof height error grows by
    more than ``LOCAL_RISE_M``; squared residuals of :func:`_residuals`, ``covered`` = points on the roof before and after."""
    from scipy import ndimage

    worse = np.flatnonzero(covered & (np.sqrt(after) - np.sqrt(before) > LOCAL_RISE_M))
    if len(worse) * resolution ** 2 < LOCAL_PATCH_M2:
        return []
    cells = np.floor((xyz[worse, :2] - xyz[worse, :2].min(axis=0)) / resolution + 0.5).astype(int)
    grid = np.zeros(cells.max(axis=0) + 1, dtype=bool)
    grid[tuple(cells.T)] = True
    patch = ndimage.label(grid, np.ones((3, 3)))[0][tuple(cells.T)]
    patches = [worse[patch == number] for number in range(1, int(patch.max()) + 1)]
    return sorted((item for item in patches if len(item) * resolution ** 2 >= LOCAL_PATCH_M2), key=len, reverse=True)


def _drop_collinear(shapes: list[Polygon]) -> list[Polygon]:
    """Remove vertices that are straight in every ring containing them (never shared corners)."""
    rings = [[_key(point) for point in shape.exterior.coords[:-1]] for shape in shapes]
    pos = {}
    for shape in shapes:
        for point in shape.exterior.coords[:-1]:
            pos.setdefault(_key(point), np.asarray(point, dtype=float))
    owners: dict = {}
    for index, ring in enumerate(rings):
        for key in ring:
            owners.setdefault(key, set()).add(index)
    _edges, neighbours = _build_graph(rings)
    for key, around in neighbours.items():
        if len(around) != 2:
            continue
        straight = True
        for index in owners[key]:
            ring = rings[index]
            position = ring.index(key)
            previous, following = pos[ring[position - 1]], pos[ring[(position + 1) % len(ring)]]
            here = pos[key]
            cross = float((here[0] - previous[0]) * (following[1] - here[1]) - (here[1] - previous[1]) * (following[0] - here[0]))
            span = float(np.linalg.norm(following - previous))
            if abs(cross) > 1e-6 * max(span, 1e-9) or float(np.dot(here - previous, following - here)) <= 0:
                straight = False
                break
        if straight and all(len(rings[index]) > 3 for index in owners[key]):
            for index in owners[key]:
                rings[index] = [item for item in rings[index] if item != key]
    return [Polygon([pos[key] for key in ring]) for ring in rings]
