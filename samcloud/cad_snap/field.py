# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Displacement field: moves every vertex lying on a snapped element, keeping shared vertices shared.

Each element becomes a band (its faces plus a margin, over its length plus a margin).  A vertex inside a moved band
follows that band's offset along the band normal; inside two non-parallel bands (a corner, a T-joint, a jamb on a
wall face) it moves to the intersection of both shifted lines, where unmoved bands count with offset 0 (the vertex
slides along them).  The result depends on the vertex coordinates only, so every representation of one edge (DXF
polylines, IFC wall pieces, room rings, opening symbols) is moved identically and stays consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon

from samcloud.cad_snap.match import SnapDecision, SnapElement


@dataclass(frozen=True)
class Band:
    id: str
    origin: np.ndarray
    direction: np.ndarray
    t_low: float
    t_high: float
    s_low: float
    s_high: float
    shift: float = 0.0
    slope: float = 0.0
    t_center: float = 0.0
    moved: bool = False

    @property
    def normal(self) -> np.ndarray:
        return np.asarray((-self.direction[1], self.direction[0]))

    @property
    def centre(self) -> np.ndarray:
        return self.origin + self.direction * 0.5 * (self.t_low + self.t_high) + self.normal * 0.5 * (self.s_low + self.s_high)

    @property
    def radius(self) -> float:
        return 0.5 * math.hypot(self.t_high - self.t_low, self.s_high - self.s_low)

    def offset_at(self, t: float) -> float:
        return self.shift + self.slope * (t - self.t_center) if self.moved else 0.0


def band_for(element: SnapElement, decision: SnapDecision | None, margin: float) -> Band:
    """Band of ``element``; moved only when ``decision`` snapped it."""
    moved = bool(decision is not None and decision.snapped)
    faces = element.faces
    moved_faces = decision.extra.get("moved_faces") if moved else None
    if moved_faces:  # only the face with line evidence moves; the far face is left to the static constraints
        faces = tuple(element.faces[index] for index in moved_faces)
    return Band(
        element.id, element.origin, element.direction, element.t_range[0] - margin, element.t_range[1] + margin,
        min(faces) - margin, max(faces) + margin, decision.shift if moved else 0.0, decision.slope if moved else 0.0,
        decision.t_center if decision is not None else 0.0, moved,
    )


class DisplacementField:
    """Pure function of the vertex position (see the module docstring)."""

    def __init__(self, bands: Iterable[Band], *, direction_cluster_deg: float = 10.0, min_pair_angle_deg: float = 25.0,
                 max_corner_factor: float = 2.5) -> None:
        self.bands = list(bands)
        self.moved = [band for band in self.bands if band.moved]
        self._cluster_cos = math.cos(math.radians(direction_cluster_deg))
        self._pair_sin = math.sin(math.radians(min_pair_angle_deg))
        self.max_corner_factor = max_corner_factor

    @property
    def active(self) -> bool:
        return bool(self.moved)

    def _containing(self, points: np.ndarray, bands: list[Band], tree: cKDTree) -> list[list[tuple[Band, float, float]]]:
        hits: list[list[tuple[Band, float, float]]] = [[] for _ in range(len(points))]
        for band in bands:
            candidates = tree.query_ball_point(band.centre, band.radius + 1e-9)
            if not candidates:
                continue
            index = np.asarray(candidates, dtype=np.int64)
            relative = points[index] - band.origin
            t = relative @ band.direction
            s = relative @ band.normal
            inside = (t >= band.t_low) & (t <= band.t_high) & (s >= band.s_low) & (s <= band.s_high)
            half = max(0.5 * (band.s_high - band.s_low), 1e-12)
            middle = 0.5 * (band.s_high + band.s_low)
            for position, value_t, value_s in zip(index[inside], t[inside], s[inside], strict=True):
                hits[int(position)].append((band, float(value_t), abs(float(value_s) - middle) / half))
        return hits

    def displacement(self, points: Any) -> np.ndarray:
        """(M, 2) displacement of (M, >=2) points (zeros outside every moved band)."""
        array = np.asarray(points, dtype=np.float64)
        xy = array.reshape(-1, array.shape[-1] if array.ndim > 1 else 2)[:, :2]
        result = np.zeros_like(xy)
        if not self.moved or not len(xy):
            return result
        tree = cKDTree(xy)
        touched = sorted({int(i) for band in self.moved for i in tree.query_ball_point(band.centre, band.radius + 1e-9)})
        if not touched:
            return result
        sub = xy[touched]
        hits = self._containing(sub, self.bands, cKDTree(sub))
        for position, entries in zip(touched, hits, strict=True):
            if any(band.moved for band, _, _ in entries):
                result[position] = self._resolve(entries)
        return result

    def _resolve(self, entries: list[tuple[Band, float, float]]) -> np.ndarray:
        clusters: list[list[tuple[Band, float, float]]] = []
        for entry in sorted(entries, key=lambda item: (not item[0].moved, item[2])):
            for cluster in clusters:
                if abs(float(cluster[0][0].direction @ entry[0].direction)) >= self._cluster_cos:
                    cluster.append(entry)
                    break
            else:
                clusters.append([entry])
        constraints: list[tuple[np.ndarray, float, bool]] = []
        for cluster in clusters:
            moved = [item for item in cluster if item[0].moved]
            band, t, _ = min(moved or cluster, key=lambda item: item[2])
            constraints.append((band.normal, band.offset_at(t), band.moved))
        moved_constraints = [item for item in constraints if item[2]]
        if not moved_constraints:
            return np.zeros(2)
        primary = max(moved_constraints, key=lambda item: abs(item[1]))
        selected = [primary] + [
            item for item in constraints if item is not primary and abs(float(primary[0][0] * item[0][1] - primary[0][1] * item[0][0])) >= self._pair_sin
        ]
        plain = primary[0] * primary[1]
        if len(selected) == 1:
            return plain
        design = np.asarray([item[0] for item in selected])
        target = np.asarray([item[1] for item in selected])
        solution, *_ = np.linalg.lstsq(design, target, rcond=None)
        largest = max(abs(item[1]) for item in moved_constraints)
        if float(np.linalg.norm(solution)) > self.max_corner_factor * largest + 1e-12:
            return plain
        return solution

    # ---- convenience wrappers -------------------------------------------------------------------------------
    def apply(self, points: Any) -> np.ndarray:
        """Points (M, 2) or (M, 3) with x, y displaced (z untouched); same shape and dtype float64."""
        array = np.array(points, dtype=np.float64, copy=True)
        if array.size == 0 or not self.moved:
            return array
        flat = array.reshape(-1, array.shape[-1])
        flat[:, :2] += self.displacement(flat)
        return flat.reshape(array.shape)

    def apply_list(self, points: Any) -> list[list[float]]:
        return self.apply(points).tolist()

    def apply_polygon(self, polygon: Polygon | MultiPolygon) -> Polygon | MultiPolygon:
        if not self.moved or polygon.is_empty:
            return polygon
        if isinstance(polygon, MultiPolygon):
            return MultiPolygon([self.apply_polygon(part) for part in polygon.geoms])
        exterior = self.apply(np.asarray(polygon.exterior.coords))
        holes = [self.apply(np.asarray(ring.coords)) for ring in polygon.interiors]
        return Polygon(exterior, holes)


def band_region(band: Band) -> Polygon:
    corners = [band.origin + band.direction * t + band.normal * s for t in (band.t_low, band.t_high) for s in (band.s_low, band.s_high)]
    return Polygon([corners[0], corners[1], corners[3], corners[2]])


def bands_touching(geometry: Any, bands: list[Band]) -> set[str]:
    """Ids of the bands whose region intersects ``geometry`` (any shapely geometry)."""
    hit = set()
    for band in bands:
        region = band_region(band)
        if region.is_valid and region.intersects(geometry):
            hit.add(band.id)
    return hit


def problem_area(before: Any, after: Any, radius: float) -> Any:
    """Where a snapped polygon went wrong: the spot shapely reports for an invalid result (buffered by ``radius``, which
    covers the snap distance), else the whole original polygon (area change, empty result)."""
    import re

    from shapely.geometry import Point
    from shapely.validation import explain_validity

    if after is not None and not after.is_empty and not after.is_valid:
        match = re.search(r"\[\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\]", explain_validity(after))
        if match:
            return Point(float(match.group(1)), float(match.group(2))).buffer(radius)
    return before
