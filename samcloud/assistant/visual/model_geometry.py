# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Geometric skeleton of the BIM/plan model for the visual AI packages.

Pure builders turn a :class:`samcloud.bim.plan_model.BuildingPlan` (indoor) or a
:class:`samcloud.bim.core.model.scene.Scene` (outdoor) into a renderable set of
triangles and explicit CAD edges.  ``geometry_from_plan`` emits plan-local units
and ``geometry_from_scene`` emits outdoor scene-local metres; a final camera
transform (see :func:`to_camera_world`) brings the native geometry into the
COLMAP camera frame, using the same frame chain as
:mod:`samcloud.assistant.photos`.

The module is deliberately pure and importable without OpenCV or torch.  All
builders accept plain dataclasses / duck-typed scene elements so they can be
tested without a real project.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)

def IDENTITY(points: np.ndarray) -> np.ndarray:  # noqa: N802 - the module's identity transform keeps its old name
    """The identity transform (points as float64)."""
    return np.asarray(points, dtype=np.float64)

_FACE_KINDS = {
    "wall",
    "wall_face_a",
    "wall_face_b",
    "opening",
    "floor",
    "ceiling",
    "roof",
    "furniture",
    "fence",
    "site_wall",
    "pavement",
    "terrain",
    "surface",
    "vehicle",
}

# Edge kinds the sibling packages rely on.  The union is intentionally a set
# (builders only emit the ones that apply to the loaded model).
EDGE_KINDS = frozenset(
    {
        "wall_top",
        "wall_bottom",
        "wall_vertical",
        "opening",
        "roof_ridge",
        "roof_eave",
        "footprint",
        "fence",
        "fence_top",
        "fence_bottom",
        "fence_vertical",
        "road_edge",
        "pavement_edge",
        "site_wall_top",
        "site_wall_bottom",
        "site_wall_vertical",
        "terrain_boundary",
        "furniture_top",
        "furniture_vertical",
        "floor",
        "ceiling",
        "vehicle_top",
        "vehicle_vertical",
    }
)


@dataclass
class ElementRange:
    """Slice of the face / edge arrays that belongs to one element id."""

    face_start: int
    face_stop: int
    edge_start: int
    edge_stop: int


@dataclass
class ModelGeometry:
    """Triangles and explicit CAD edges, all in one common coordinate frame."""

    faces: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float64)
    )
    face_element_id: list[str] = field(default_factory=list)
    face_element_type: list[str] = field(default_factory=list)
    face_kind: list[str] = field(default_factory=list)
    edges: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2, 3), dtype=np.float64)
    )
    edge_element_id: list[str] = field(default_factory=list)
    edge_element_type: list[str] = field(default_factory=list)
    edge_kind: list[str] = field(default_factory=list)
    element_index: dict[str, ElementRange] = field(default_factory=dict)

    def __post_init__(self) -> None:
        faces = np.asarray(self.faces, dtype=np.float64)
        if faces.size == 0:
            faces = np.zeros((0, 3, 3), dtype=np.float64)
        else:
            faces = faces.reshape(-1, 3, 3)
        edges = np.asarray(self.edges, dtype=np.float64)
        if edges.size == 0:
            edges = np.zeros((0, 2, 3), dtype=np.float64)
        else:
            edges = edges.reshape(-1, 2, 3)

        self.faces = np.ascontiguousarray(faces, dtype=np.float64)
        self.edges = np.ascontiguousarray(edges, dtype=np.float64)

        face_count, edge_count = len(self.faces), len(self.edges)
        if face_count == 0:
            self.face_element_id = []
            self.face_element_type = []
            self.face_kind = []
        else:
            self.face_element_id = [str(value) for value in self.face_element_id]
            self.face_element_type = [str(value) for value in self.face_element_type]
            self.face_kind = [str(value) for value in self.face_kind]
            if not (
                len(self.face_element_id)
                == len(self.face_element_type)
                == len(self.face_kind)
                == face_count
            ):
                raise ValueError(
                    "ModelGeometry face arrays and per-face label lists differ in length"
                )
        if edge_count == 0:
            self.edge_element_id = []
            self.edge_element_type = []
            self.edge_kind = []
        else:
            self.edge_element_id = [str(value) for value in self.edge_element_id]
            self.edge_element_type = [str(value) for value in self.edge_element_type]
            self.edge_kind = [str(value) for value in self.edge_kind]
            if not (
                len(self.edge_element_id)
                == len(self.edge_element_type)
                == len(self.edge_kind)
                == edge_count
            ):
                raise ValueError(
                    "ModelGeometry edge arrays and per-edge label lists differ in length"
                )

        if not self.element_index:
            self.element_index = self._build_index()

    def _build_index(self) -> dict[str, ElementRange]:
        index: dict[str, ElementRange] = {}
        face_bounds: dict[str, list[int]] = {}
        edge_bounds: dict[str, list[int]] = {}
        for position, element_id in enumerate(self.face_element_id):
            bounds = face_bounds.setdefault(element_id, [position, position + 1])
            bounds[0] = min(bounds[0], position)
            bounds[1] = max(bounds[1], position + 1)
        for position, element_id in enumerate(self.edge_element_id):
            bounds = edge_bounds.setdefault(element_id, [position, position + 1])
            bounds[0] = min(bounds[0], position)
            bounds[1] = max(bounds[1], position + 1)
        for element_id in set(face_bounds) | set(edge_bounds):
            face_start, face_stop = face_bounds.get(element_id, (0, 0))
            edge_start, edge_stop = edge_bounds.get(element_id, (0, 0))
            index[element_id] = ElementRange(
                face_start, face_stop, edge_start, edge_stop
            )
        return index

    @property
    def face_count(self) -> int:
        return int(len(self.faces))

    @property
    def edge_count(self) -> int:
        return int(len(self.edges))


# --------------------------------------------------------------------------- builder


class _Builder:
    """Accumulates triangles / edges with their labels, skipping degenerate ones."""

    def __init__(self) -> None:
        self._faces: list[np.ndarray] = []
        self._face_element_id: list[str] = []
        self._face_element_type: list[str] = []
        self._face_kind: list[str] = []
        self._edges: list[np.ndarray] = []
        self._edge_element_id: list[str] = []
        self._edge_element_type: list[str] = []
        self._edge_kind: list[str] = []

    def face(
        self,
        points: Sequence[Sequence[float]] | np.ndarray,
        kind: str,
        element_id: str,
        element_type: str,
    ) -> None:
        triangle = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(triangle) != 3:
            return
        cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        if float(np.linalg.norm(cross)) <= 1e-12 or not np.isfinite(triangle).all():
            return
        self._faces.append(triangle)
        self._face_element_id.append(str(element_id))
        self._face_element_type.append(str(element_type))
        self._face_kind.append(str(kind))

    def quad(
        self,
        p0: Any,
        p1: Any,
        p2: Any,
        p3: Any,
        kind: str,
        element_id: str,
        element_type: str,
    ) -> None:
        p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3))
        self.face([p0, p1, p2], kind, element_id, element_type)
        self.face([p0, p2, p3], kind, element_id, element_type)

    def edge(
        self,
        a: Any,
        b: Any,
        kind: str,
        element_id: str,
        element_type: str,
    ) -> None:
        start = np.asarray(a, dtype=np.float64).reshape(3)
        end = np.asarray(b, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(end - start)) <= 1e-9:
            return
        if not (np.isfinite(start).all() and np.isfinite(end).all()):
            return
        self._edges.append(np.stack([start, end]))
        self._edge_element_id.append(str(element_id))
        self._edge_element_type.append(str(element_type))
        self._edge_kind.append(str(kind))

    def ring_edges(
        self,
        ring_xy: np.ndarray,
        z: float,
        kind: str,
        element_id: str,
        element_type: str,
    ) -> None:
        points = _closed_ring(ring_xy)
        for index in range(len(points) - 1):
            a = (points[index][0], points[index][1], z)
            b = (points[index + 1][0], points[index + 1][1], z)
            self.edge(a, b, kind, element_id, element_type)

    def result(self) -> ModelGeometry:
        faces = (
            np.asarray(self._faces, dtype=np.float64)
            if self._faces
            else np.zeros((0, 3, 3), dtype=np.float64)
        )
        edges = (
            np.asarray(self._edges, dtype=np.float64)
            if self._edges
            else np.zeros((0, 2, 3), dtype=np.float64)
        )
        return ModelGeometry(
            faces=faces,
            face_element_id=list(self._face_element_id),
            face_element_type=list(self._face_element_type),
            face_kind=list(self._face_kind),
            edges=edges,
            edge_element_id=list(self._edge_element_id),
            edge_element_type=list(self._edge_element_type),
            edge_kind=list(self._edge_kind),
        )


# --------------------------------------------------------------------------- helpers


def _closed_ring(points: Any) -> np.ndarray:
    """(N,2) ring with the first point repeated at the end."""
    ring = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(ring) == 0:
        return ring
    if not np.allclose(ring[0], ring[-1]):
        ring = np.vstack([ring, ring[0]])
    return ring


def _polygon_xy(geometry: Any) -> list[Any]:
    """Polygon parts of a shapely geometry (invalid input is repaired with ``buffer(0)``)."""
    if geometry is None:
        return []
    try:
        if not geometry.is_valid:
            geometry = geometry.buffer(0)
    except Exception:  # noqa: BLE001 - a broken footprint simply yields nothing
        return []
    if geometry is None or geometry.is_empty:
        return []
    if getattr(geometry, "geom_type", "") == "Polygon":
        return [geometry]
    return [
        part
        for part in getattr(geometry, "geoms", ())
        if getattr(part, "geom_type", "") == "Polygon" and not part.is_empty
    ]


def _triangles_of_polygon(polygon: Any) -> list[np.ndarray]:
    """Triangulate a shapely polygon, keeping only triangles fully inside it."""
    try:
        from shapely.ops import triangulate
    except Exception:  # noqa: BLE001 - shapely unavailable: no surface triangles
        return []
    triangles: list[np.ndarray] = []
    for part in _polygon_xy(polygon):
        if float(part.area) <= 1e-12:
            continue
        try:
            candidates = triangulate(part)
        except Exception:  # noqa: BLE001
            continue
        for triangle in candidates:
            try:
                if triangle.is_empty or float(triangle.area) <= 1e-12:
                    continue
                if not part.covers(triangle):
                    continue
            except Exception:  # noqa: BLE001
                continue
            coords = np.asarray(triangle.exterior.coords, dtype=np.float64)[:3]
            triangles.append(coords)
    return triangles


def _ring_polygon(ring: Any, holes: Iterable[Any] = ()) -> Any:
    """Shapely polygon from a footprint ring, or None."""
    try:
        from shapely.geometry import Polygon
    except Exception:  # noqa: BLE001
        return None
    points = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3:
        return None
    hole_rings = []
    for hole in holes or ():
        hole_points = np.asarray(hole, dtype=np.float64).reshape(-1, 2)
        if len(hole_points) >= 3:
            hole_rings.append(hole_points)
    try:
        polygon = Polygon(points, hole_rings or None)
    except Exception:  # noqa: BLE001
        return None
    if polygon.is_empty or float(polygon.area) <= 1e-12:
        return None
    if not polygon.is_valid:
        repaired = polygon.buffer(0)
        return repaired if not repaired.is_empty else None
    return polygon


def _extrude(
    builder: _Builder,
    polygon: Any,
    z_low: float,
    z_high: float,
    *,
    face_kind: str,
    element_id: str,
    element_type: str,
    top_kind: str,
    vertical_kind: str,
) -> None:
    """Top/bottom triangulated caps plus vertical side quads of a polygon prism."""
    if not (math.isfinite(z_low) and math.isfinite(z_high)) or z_high <= z_low:
        return
    for part in _polygon_xy(polygon):
        rings = [np.asarray(part.exterior.coords, dtype=np.float64)[:-1]]
        rings += [
            np.asarray(interior.coords, dtype=np.float64)[:-1]
            for interior in part.interiors
        ]
        for triangle in _triangles_of_polygon(part):
            top = np.column_stack([triangle[:, :2], np.full(3, z_high)])
            bottom = np.column_stack([triangle[::-1][:, :2], np.full(3, z_low)])
            builder.face(top, face_kind, element_id, element_type)
            builder.face(bottom, face_kind, element_id, element_type)
        for ring in rings:
            if len(ring) < 3:
                continue
            closed = np.vstack([ring, ring[0]])
            for index in range(len(closed) - 1):
                p0, p1 = closed[index], closed[index + 1]
                p0_low = (p0[0], p0[1], z_low)
                p1_low = (p1[0], p1[1], z_low)
                p1_high = (p1[0], p1[1], z_high)
                p0_high = (p0[0], p0[1], z_high)
                builder.quad(
                    p0_low,
                    p1_low,
                    p1_high,
                    p0_high,
                    face_kind,
                    element_id,
                    element_type,
                )
                builder.edge(p0_high, p1_high, top_kind, element_id, element_type)
                builder.edge(p0_low, p0_high, vertical_kind, element_id, element_type)


def _add_triangle(
    builder: _Builder,
    triangle: Any,
    kind: str,
    element_id: str,
    element_type: str,
) -> None:
    points = np.asarray(triangle, dtype=np.float64).reshape(-1, 3)
    if len(points) == 3:
        builder.face(points, kind, element_id, element_type)


# --------------------------------------------------------------------------- indoor


def _plan_frame(plan: Any) -> Any:
    from samcloud.dxf.las_source import Frame

    data = getattr(plan, "frame", None) or {}
    return Frame(
        origin=np.asarray(data.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64),
        scale_factor=float(data.get("scale_factor", 1.0)),
        rotation=np.asarray(data.get("rotation", np.eye(3).tolist()), dtype=np.float64),
    )


def _wall_height_units(plan: Any, wall: Any) -> float:
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    if getattr(wall, "height_m", None) is not None:
        return float(wall.height_m) * upm
    floor = float(getattr(plan, "floor_z", 0.0) or 0.0)
    ceiling = getattr(plan, "ceiling_z", None)
    if ceiling is not None and float(ceiling) > floor:
        return float(ceiling) - floor
    return 2.5 * upm


def _wall_faces(wall: Any, upm: float) -> tuple[np.ndarray, np.ndarray] | None:
    face_a = getattr(wall, "face_a", None)
    face_b = getattr(wall, "face_b", None)
    if face_a and len(face_a) >= 2:
        a = np.asarray(face_a, dtype=np.float64)[:2]
    else:
        a = None
    if face_b and len(face_b) >= 2:
        b = np.asarray(face_b, dtype=np.float64)[:2]
    else:
        b = None
    centre = np.asarray(getattr(wall, "centreline", []), dtype=np.float64)
    if len(centre) < 2:
        if a is None and b is None:
            return None
        if a is None:
            a, b = b, b
        elif b is None:
            b = a
        return a, b
    start, end = centre[0][:2], centre[1][:2]
    if a is None or b is None:
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length <= 1e-12:
            return None
        normal = np.asarray([-direction[1], direction[0]]) / length
        half = float(getattr(wall, "thickness_m", 0.0) or 0.0) * upm / 2.0
        if a is None:
            a = np.vstack([start + normal * half, end + normal * half])
        if b is None:
            b = np.vstack([start - normal * half, end - normal * half])
    return np.asarray(a, dtype=np.float64)[:2], np.asarray(b, dtype=np.float64)[:2]


def _add_wall(
    builder: _Builder,
    wall: Any,
    plan: Any,
    upm: float,
    floor_z: float,
) -> None:
    faces = _wall_faces(wall, upm)
    if faces is None:
        return
    face_a, face_b = faces
    height = _wall_height_units(plan, wall)
    if not math.isfinite(height) or height <= 0.0:
        height = 2.5 * upm
    z0, z1 = float(floor_z), float(floor_z) + float(height)
    element_id = str(getattr(wall, "id", ""))
    for name, ring in (("wall_face_a", face_a), ("wall_face_b", face_b)):
        p0, p1 = ring[0], ring[1]
        builder.quad(
            (p0[0], p0[1], z0),
            (p1[0], p1[1], z0),
            (p1[0], p1[1], z1),
            (p0[0], p0[1], z1),
            name,
            element_id,
            "wall",
        )
        builder.edge(
            (p0[0], p0[1], z1),
            (p1[0], p1[1], z1),
            "wall_top",
            element_id,
            "wall",
        )
        builder.edge(
            (p0[0], p0[1], z0),
            (p1[0], p1[1], z0),
            "wall_bottom",
            element_id,
            "wall",
        )
        builder.edge(
            (p0[0], p0[1], z0),
            (p0[0], p0[1], z1),
            "wall_vertical",
            element_id,
            "wall",
        )
        builder.edge(
            (p1[0], p1[1], z0),
            (p1[0], p1[1], z1),
            "wall_vertical",
            element_id,
            "wall",
        )


def _add_indoor_opening(
    builder: _Builder,
    opening: Any,
    wall_ids: set[str],
    upm: float,
    floor_z: float,
) -> None:
    host_id = getattr(opening, "host_wall_id", None)
    if host_id is None or str(host_id) not in wall_ids:
        return
    center = np.asarray(getattr(opening, "center", []), dtype=np.float64)
    if center.size < 2:
        return
    angle = float(getattr(opening, "axis_angle", 0.0) or 0.0)
    axis = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    half_width = float(getattr(opening, "width_m", 0.0) or 0.0) * upm / 2.0
    if half_width <= 1e-9:
        return
    z0 = float(floor_z) + float(getattr(opening, "sill_m", 0.0) or 0.0) * upm
    z1 = float(floor_z) + float(getattr(opening, "head_m", 2.0) or 2.0) * upm
    if z1 <= z0:
        z1 = z0 + 2.0 * upm
    centre = center[:2]
    p0 = centre - axis * half_width
    p1 = centre + axis * half_width
    element_id = str(getattr(opening, "id", ""))
    builder.quad(
        (p0[0], p0[1], z0),
        (p1[0], p1[1], z0),
        (p1[0], p1[1], z1),
        (p0[0], p0[1], z1),
        "opening",
        element_id,
        "opening",
    )
    quad_edges = (
        ((p0[0], p0[1], z0), (p1[0], p1[1], z0)),
        ((p1[0], p1[1], z0), (p1[0], p1[1], z1)),
        ((p1[0], p1[1], z1), (p0[0], p0[1], z1)),
        ((p0[0], p0[1], z1), (p0[0], p0[1], z0)),
    )
    for a, b in quad_edges:
        builder.edge(a, b, "opening", element_id, "opening")


def _add_room(
    builder: _Builder,
    room: Any,
    plan: Any,
    upm: float,
) -> None:
    data = getattr(room, "polygon", None) or {}
    exterior = data.get("exterior") if isinstance(data, dict) else None
    holes = data.get("holes") if isinstance(data, dict) else None
    polygon = _ring_polygon(exterior, holes or ())
    if polygon is None:
        return
    floor_z = getattr(room, "floor_z", None)
    floor = (
        float(floor_z)
        if floor_z is not None
        else float(getattr(plan, "floor_z", 0.0) or 0.0)
    )
    ceiling_z = getattr(room, "ceiling_z", None)
    if ceiling_z is None:
        ceiling_z = getattr(plan, "ceiling_z", None)
    ceiling = float(ceiling_z) if ceiling_z is not None else floor + 2.5 * upm
    element_id = str(getattr(room, "id", ""))
    for triangle in _triangles_of_polygon(polygon):
        floor_triangle = np.column_stack([triangle[:, :2], np.full(3, floor)])
        ceiling_triangle = np.column_stack([triangle[:, :2], np.full(3, ceiling)])
        builder.face(floor_triangle, "floor", element_id, "room")
        builder.face(ceiling_triangle, "ceiling", element_id, "room")
    builder.ring_edges(
        np.asarray(polygon.exterior.coords, dtype=np.float64)[:-1],
        floor,
        "floor",
        element_id,
        "room",
    )
    builder.ring_edges(
        np.asarray(polygon.exterior.coords, dtype=np.float64)[:-1],
        ceiling,
        "ceiling",
        element_id,
        "room",
    )


def _furniture_z(item: Any, floor_z: float, upm: float) -> tuple[float, float]:
    z_min = getattr(item, "z_min", None)
    z_max = getattr(item, "z_max", None)
    default_height = getattr(item, "default_height_m", None)
    default_z = getattr(item, "default_z_m", None)
    if z_min is not None and z_max is not None and float(z_max) > float(z_min):
        return float(z_min), float(z_max)
    if z_min is not None:
        height = (
            float(default_height) * upm if default_height is not None else 0.8 * upm
        )
        return float(z_min), float(z_min) + height
    if z_max is not None:
        height = (
            float(default_height) * upm if default_height is not None else 0.8 * upm
        )
        return float(z_max) - height, float(z_max)
    if default_z is not None and len(default_z) >= 2:
        low, high = float(default_z[0]), float(default_z[1])
        if high > low:
            return floor_z + low * upm, floor_z + high * upm
    height = float(default_height) * upm if default_height is not None else 0.8 * upm
    return floor_z, floor_z + max(height, 0.05 * upm)


def _furniture_element_type(item: Any) -> str:
    layer = str(getattr(item, "layer", "") or "").strip().upper()
    if layer in ("A-EINB", "A-OBEN"):
        return "kitchen"
    text = " ".join(
        str(value or "").lower()
        for value in (
            getattr(item, "label", ""),
            getattr(item, "semantic_label", ""),
            getattr(item, "catalogue_kind", ""),
        )
    )
    if "kitchen" in text or "einb" in text:
        return "kitchen"
    return "furniture"


def _add_furniture(
    builder: _Builder,
    item: Any,
    floor_z: float,
    upm: float,
) -> None:
    polygon = _ring_polygon(getattr(item, "footprint", None))
    if polygon is None:
        return
    z_low, z_high = _furniture_z(item, floor_z, upm)
    element_id = str(getattr(item, "id", ""))
    element_type = _furniture_element_type(item)
    _extrude(
        builder,
        polygon,
        z_low,
        z_high,
        face_kind="furniture",
        element_id=element_id,
        element_type=element_type,
        top_kind="furniture_top",
        vertical_kind="furniture_vertical",
    )


def geometry_from_plan(plan: Any) -> ModelGeometry:
    """Build indoor geometry (plan-local units) from a ``BuildingPlan``-like object."""
    builder = _Builder()
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    floor_z = float(getattr(plan, "floor_z", 0.0) or 0.0)

    walls = list(getattr(plan, "walls", []) or [])
    wall_ids = {str(getattr(wall, "id", "")) for wall in walls}
    for wall in walls:
        _add_wall(builder, wall, plan, upm, floor_z)
    for opening in list(getattr(plan, "openings", []) or []):
        _add_indoor_opening(builder, opening, wall_ids, upm, floor_z)
    for room in list(getattr(plan, "rooms", []) or []):
        _add_room(builder, room, plan, upm)
    for item in list(getattr(plan, "furniture", []) or []):
        _add_furniture(builder, item, floor_z, upm)
    return builder.result()


# --------------------------------------------------------------------------- outdoor


def _kind_of(element: Any) -> str:
    kind = getattr(element, "kind", "")
    return str(getattr(kind, "value", kind))


def _element_id(element: Any) -> str:
    return str(getattr(element, "id", ""))


def _as_vertices(params: Any) -> np.ndarray:
    vertices = getattr(params, "vertices", None)
    if vertices is None:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3)


def _as_triangles(params: Any) -> np.ndarray:
    triangles = getattr(params, "triangles", None)
    if triangles is None:
        return np.zeros((0, 3), dtype=np.int64)
    array = np.asarray(triangles, dtype=np.int64)
    if array.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    return array.reshape(-1, 3)


def _mesh_footprint(element: Any) -> Any:
    from samcloud.assistant.domains.outdoor_edits import mesh_footprint

    return mesh_footprint(element)


def _add_building(builder: _Builder, element: Any) -> None:
    params = getattr(element, "params", None)
    vertices = _as_vertices(params)
    triangles = _as_triangles(params)
    if len(vertices) == 0 or len(triangles) == 0:
        return
    roles = getattr(params, "face_roles", None)
    if roles is None or len(roles) != len(triangles):
        roles = np.ones(len(triangles), dtype=np.int64)
    roles = np.asarray(roles, dtype=np.int64)
    element_id = _element_id(element)
    roof_id = f"{element_id}:roof"
    for triangle, role in zip(triangles, roles):
        if role == 1:
            _add_triangle(builder, vertices[triangle], "wall", element_id, "building")
        elif role == 2:
            _add_triangle(builder, vertices[triangle], "roof", roof_id, "building")
    ground_z = float(vertices[:, 2].min())
    footprint = _mesh_footprint(element)
    for part in _polygon_xy(footprint):
        builder.ring_edges(
            np.asarray(part.exterior.coords, dtype=np.float64)[:-1],
            ground_z,
            "footprint",
            element_id,
            "building",
        )
    roof_triangles = triangles[roles == 2]
    if len(roof_triangles):
        from samcloud.outdoor_model.buildings import roof_line_sets

        try:
            outline_chains, inner_chains = roof_line_sets(vertices, roof_triangles)
        except Exception as error:  # noqa: BLE001 - roof lines are optional detail
            LOGGER.warning(
                "model geometry: roof lines of %s failed: %s", element_id, error
            )
            outline_chains, inner_chains = [], []
        for chains, kind in (
            (outline_chains, "roof_eave"),
            (inner_chains, "roof_ridge"),
        ):
            for chain in chains:
                points = np.asarray(chain, dtype=np.float64).reshape(-1, 3)
                for index in range(len(points) - 1):
                    builder.edge(
                        points[index],
                        points[index + 1],
                        kind,
                        roof_id,
                        "building",
                    )


def _add_scene_opening(builder: _Builder, element: Any, walls: dict[str, Any]) -> None:
    params = getattr(element, "params", None)
    host_id = getattr(params, "host_wall_id", None)
    host = walls.get(str(host_id)) if host_id is not None else None
    if host is None:
        return
    host_params = getattr(host, "params", None)
    start = np.asarray(getattr(host_params, "start", []), dtype=np.float64)
    end = np.asarray(getattr(host_params, "end", []), dtype=np.float64)
    if start.size < 2 or end.size < 2:
        return
    start, end = start[:2], end[:2]
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length <= 1e-12:
        return
    direction /= length
    position = float(getattr(params, "position_along_axis", 0.0) or 0.0)
    width = float(getattr(params, "width", 0.0) or 0.0)
    if width <= 1e-9:
        return
    center = start + direction * position
    half = direction * (width / 2.0)
    p0, p1 = center - half, center + half
    z0 = float(getattr(host_params, "base_offset", 0.0) or 0.0) + float(
        getattr(params, "sill_height", 0.0) or 0.0
    )
    z1 = z0 + float(getattr(params, "height", 0.0) or 0.0)
    if z1 <= z0:
        return
    element_id = _element_id(element)
    builder.quad(
        (p0[0], p0[1], z0),
        (p1[0], p1[1], z0),
        (p1[0], p1[1], z1),
        (p0[0], p0[1], z1),
        "opening",
        element_id,
        "opening",
    )
    for a, b in (
        ((p0[0], p0[1], z0), (p1[0], p1[1], z0)),
        ((p1[0], p1[1], z0), (p1[0], p1[1], z1)),
        ((p1[0], p1[1], z1), (p0[0], p0[1], z1)),
        ((p0[0], p0[1], z1), (p0[0], p0[1], z0)),
    ):
        builder.edge(a, b, "opening", element_id, "opening")


def _add_fence(builder: _Builder, element: Any) -> None:
    params = getattr(element, "params", None)
    axis = np.asarray(getattr(params, "axis", []), dtype=np.float64)
    if axis.ndim != 2 or axis.shape[1] < 3 or len(axis) < 2:
        return
    height = float(getattr(params, "height", 0.0) or 0.0)
    bottoms = getattr(params, "bottom_z", None)
    if bottoms is not None and len(bottoms) == len(axis):
        bottom = np.asarray(bottoms, dtype=np.float64)
    else:
        bottom = axis[:, 2] - height
    element_id = _element_id(element)
    for index in range(len(axis) - 1):
        p0, p1 = axis[index], axis[index + 1]
        b0, b1 = float(bottom[index]), float(bottom[index + 1])
        t0, t1 = float(p0[2]), float(p1[2])
        if t0 <= b0 and t1 <= b1:
            continue
        builder.quad(
            (p0[0], p0[1], b0),
            (p1[0], p1[1], b1),
            (p1[0], p1[1], t1),
            (p0[0], p0[1], t0),
            "fence",
            element_id,
            "fence",
        )
        builder.edge(
            (p0[0], p0[1], t0), (p1[0], p1[1], t1), "fence_top", element_id, "fence"
        )
        builder.edge(
            (p0[0], p0[1], b0),
            (p1[0], p1[1], b1),
            "fence_bottom",
            element_id,
            "fence",
        )
        builder.edge(
            (p0[0], p0[1], b0),
            (p0[0], p0[1], t0),
            "fence_vertical",
            element_id,
            "fence",
        )
        builder.edge(
            (p1[0], p1[1], b1),
            (p1[0], p1[1], t1),
            "fence_vertical",
            element_id,
            "fence",
        )


def _site_wall_ring(params: Any) -> np.ndarray:
    footprint = getattr(params, "footprint", None)
    if footprint:
        return np.asarray(footprint, dtype=np.float64).reshape(-1, 2)
    axis = getattr(params, "axis", None)
    thickness = getattr(params, "thickness", None)
    if axis is None or thickness is None:
        return np.zeros((0, 2), dtype=np.float64)
    try:
        from samcloud.outdoor_model.site_walls import wall_polygon

        return np.asarray(
            wall_polygon(np.asarray(axis, dtype=np.float64), float(thickness)),
            dtype=np.float64,
        )
    except Exception:  # noqa: BLE001 - a degenerate axis has no footprint
        return np.zeros((0, 2), dtype=np.float64)


def _add_site_wall(builder: _Builder, element: Any) -> None:
    params = getattr(element, "params", None)
    ring = _site_wall_ring(params)
    if len(ring) < 3:
        return
    base = float(getattr(params, "base_z", 0.0) or 0.0)
    top = float(getattr(params, "top_z", 0.0) or 0.0)
    if top <= base:
        return
    element_id = _element_id(element)
    closed = _closed_ring(ring)
    for index in range(len(closed) - 1):
        p0, p1 = closed[index], closed[index + 1]
        builder.quad(
            (p0[0], p0[1], base),
            (p1[0], p1[1], base),
            (p1[0], p1[1], top),
            (p0[0], p0[1], top),
            "site_wall",
            element_id,
            "site_wall",
        )
        builder.edge(
            (p0[0], p0[1], top),
            (p1[0], p1[1], top),
            "site_wall_top",
            element_id,
            "site_wall",
        )
        builder.edge(
            (p0[0], p0[1], base),
            (p1[0], p1[1], base),
            "site_wall_bottom",
            element_id,
            "site_wall",
        )
        builder.edge(
            (p0[0], p0[1], base),
            (p0[0], p0[1], top),
            "site_wall_vertical",
            element_id,
            "site_wall",
        )


def _add_surface_mesh_faces(
    builder: _Builder,
    vertices: np.ndarray,
    triangles: np.ndarray,
    element_id: str,
    element_type: str,
) -> None:
    """Emit an indexed mesh directly as ``surface`` faces (holes are missing triangles)."""
    if len(vertices) == 0 or len(triangles) == 0:
        return
    for triangle in triangles:
        try:
            builder.face(vertices[triangle], "surface", element_id, element_type)
        except Exception:  # noqa: BLE001 - one bad index skips only that triangle
            continue


def _surface_polygon(element: Any) -> Any:
    """2D polygon (with holes) of an element, or None.

    The first present source wins: ``params.footprint`` / ``params.outline`` /
    ``params.polygon`` (a ring list or a shapely geometry) with ``params.holes``;
    the ``_dxf_footprint`` attribute (e.g. from
    :func:`samcloud.outdoor_model.pavement.element_footprint`) is the fallback.
    """
    params = getattr(element, "params", None)
    holes = getattr(params, "holes", None) if params is not None else None
    for name in ("footprint", "outline", "polygon"):
        value = getattr(params, name, None) if params is not None else None
        if value is None:
            continue
        if hasattr(value, "geom_type"):
            if getattr(value, "is_empty", False):
                continue
            return value
        polygon = _ring_polygon(value, holes or ())
        if polygon is not None:
            return polygon
    attribute = getattr(element, "_dxf_footprint", None)
    if (
        attribute is not None
        and hasattr(attribute, "geom_type")
        and not getattr(attribute, "is_empty", False)
    ):
        return attribute
    return None


def _add_draped_surface_faces(
    builder: _Builder,
    polygon: Any,
    terrain_sampler: Callable[[np.ndarray], np.ndarray] | None,
    element_id: str,
    element_type: str,
) -> None:
    """Triangulate a 2D polygon and drape it on the scene terrain mesh as ``surface`` faces."""
    if polygon is None or terrain_sampler is None:
        return
    for part in _polygon_xy(polygon):
        for triangle in _triangles_of_polygon(part):
            xy = np.asarray(triangle, dtype=np.float64).reshape(-1, 2)
            if len(xy) != 3:
                continue
            try:
                z = np.asarray(terrain_sampler(xy), dtype=np.float64).reshape(-1)
            except Exception:  # noqa: BLE001 - an unsampleable triangle is skipped
                continue
            if len(z) != len(xy) or not np.isfinite(z).all():
                continue
            builder.face(np.column_stack([xy, z]), "surface", element_id, element_type)


def _add_pavement(
    builder: _Builder,
    element: Any,
    terrain_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Pavement surface faces plus boundary edges at the mean of its mesh vertex heights.

    The boundary comes from ``mesh_footprint(element)``; using one representative
    height keeps a sloped road / path edge continuous, which is enough for the
    visual overlays (the terrain mesh stays the source of truth for height).
    """
    params = getattr(element, "params", None)
    vertices = _as_vertices(params)
    triangles = _as_triangles(params)
    element_id = _element_id(element)
    if len(vertices) and len(triangles):
        _add_surface_mesh_faces(builder, vertices, triangles, element_id, "pavement")
    else:
        _add_draped_surface_faces(
            builder,
            _surface_polygon(element),
            terrain_sampler,
            element_id,
            "pavement",
        )
    if len(vertices) == 0:
        return
    footprint = _mesh_footprint(element)
    if footprint is None:
        return
    z = float(np.mean(vertices[:, 2]))
    kind_name = str(getattr(params, "kind", "road") or "road")
    edge_kind = "road_edge" if kind_name == "road" else "pavement_edge"
    for part in _polygon_xy(footprint):
        builder.ring_edges(
            np.asarray(part.exterior.coords, dtype=np.float64)[:-1],
            z,
            edge_kind,
            element_id,
            "pavement",
        )


def _add_terrain(
    builder: _Builder,
    element: Any,
    terrain_sampler: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Terrain surface faces plus boundary edges at the mean of the terrain mesh vertex heights."""
    params = getattr(element, "params", None)
    vertices = _as_vertices(params)
    triangles = _as_triangles(params)
    element_id = _element_id(element)
    if len(vertices) and len(triangles):
        _add_surface_mesh_faces(builder, vertices, triangles, element_id, "terrain")
    else:
        _add_draped_surface_faces(
            builder,
            _surface_polygon(element),
            terrain_sampler,
            element_id,
            "terrain",
        )
    if len(vertices) == 0:
        return
    footprint = _mesh_footprint(element)
    if footprint is None:
        return
    z = float(np.mean(vertices[:, 2]))
    for part in _polygon_xy(footprint):
        builder.ring_edges(
            np.asarray(part.exterior.coords, dtype=np.float64)[:-1],
            z,
            "terrain_boundary",
            element_id,
            "terrain",
        )


def _add_vehicle(builder: _Builder, element: Any) -> None:
    params = getattr(element, "params", None)
    footprint = getattr(params, "footprint", None)
    vertices = getattr(params, "vertices", None)
    z_low = getattr(params, "z_min", None)
    z_high = getattr(params, "z_max", None)
    if footprint:
        polygon = _ring_polygon(footprint)
        source = None
    elif vertices:
        source = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        if len(source) == 0:
            return
        x0, y0 = source[:, 0].min(), source[:, 1].min()
        x1, y1 = source[:, 0].max(), source[:, 1].max()
        polygon = _ring_polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    else:
        return
    if polygon is None:
        return
    if z_low is None and source is not None:
        z_low = float(source[:, 2].min())
    if z_high is None and source is not None:
        z_high = float(source[:, 2].max())
    low = 0.0 if z_low is None else float(z_low)
    high = (low + 1.5) if z_high is None else float(z_high)
    _extrude(
        builder,
        polygon,
        low,
        high,
        face_kind="vehicle",
        element_id=_element_id(element),
        element_type="vehicle",
        top_kind="vehicle_top",
        vertical_kind="vehicle_vertical",
    )


def geometry_from_scene(scene: Any) -> ModelGeometry:
    """Build outdoor native geometry (scene-local metres) from a ``Scene``-like object."""
    builder = _Builder()
    elements = list((getattr(scene, "elements", None) or {}).values())
    terrain_sampler: Callable[[np.ndarray], np.ndarray] | None = None
    for element in elements:
        if _kind_of(element) != "terrain":
            continue
        params = getattr(element, "params", None)
        terrain_vertices = _as_vertices(params)
        terrain_triangles = _as_triangles(params)
        if len(terrain_vertices) == 0 or len(terrain_triangles) == 0:
            continue
        try:
            from samcloud.assistant.domains.outdoor_scene import mesh_sampler

            terrain_sampler = mesh_sampler(terrain_vertices, terrain_triangles)
        except Exception as error:  # noqa: BLE001 - without a sampler only mesh surfaces are built
            LOGGER.warning("model geometry: terrain sampler unavailable: %s", error)
            terrain_sampler = None
        break
    walls = {
        _element_id(element): element
        for element in elements
        if _kind_of(element) == "wall"
    }
    for element in elements:
        kind = _kind_of(element)
        try:
            if kind == "building":
                _add_building(builder, element)
            elif kind == "opening":
                _add_scene_opening(builder, element, walls)
            elif kind == "fence":
                _add_fence(builder, element)
            elif kind == "site_wall":
                _add_site_wall(builder, element)
            elif kind == "pavement":
                _add_pavement(builder, element, terrain_sampler)
            elif kind == "terrain":
                _add_terrain(builder, element, terrain_sampler)
            elif kind in ("vehicle", "car"):
                _add_vehicle(builder, element)
        except Exception as error:  # noqa: BLE001 - one broken element must not stop the model
            LOGGER.warning(
                "model geometry: element %s (%s) skipped: %s",
                _element_id(element),
                kind,
                error,
            )
    return builder.result()


# --------------------------------------------------------------------------- transforms


def apply_transform(
    geometry: ModelGeometry, transform: Callable[[np.ndarray], np.ndarray]
) -> ModelGeometry:
    """Return a new geometry with every face and edge passed through ``transform``."""
    faces = geometry.faces
    edges = geometry.edges
    if len(faces):
        moved_faces = np.asarray(
            transform(faces.reshape(-1, 3)), dtype=np.float64
        ).reshape(faces.shape)
    else:
        moved_faces = faces
    if len(edges):
        moved_edges = np.asarray(
            transform(edges.reshape(-1, 3)), dtype=np.float64
        ).reshape(edges.shape)
    else:
        moved_edges = edges
    return ModelGeometry(
        faces=moved_faces,
        face_element_id=list(geometry.face_element_id),
        face_element_type=list(geometry.face_element_type),
        face_kind=list(geometry.face_kind),
        edges=moved_edges,
        edge_element_id=list(geometry.edge_element_id),
        edge_element_type=list(geometry.edge_element_type),
        edge_kind=list(geometry.edge_kind),
        element_index={},
    )


def load_plan(project: Path | str, scope: str | None = None) -> Any | None:
    """Load the ``BuildingPlan`` of ``scope`` (or the first cached level) or None."""
    from samcloud.bim.plan_model import load_plan_model

    project = Path(project)
    candidates: list[Path] = []
    if scope:
        try:
            from samcloud.assistant.paths import plan_model_path

            candidates.append(plan_model_path(project, str(scope)))
        except Exception:  # noqa: BLE001 - fall back to the glob below
            candidates.append(
                project / "products" / "dxf" / str(scope) / "ortho" / "plan_model.json"
            )
    else:
        candidates = sorted(
            project.glob("products/dxf/*/ortho/plan_model.json"),
            key=lambda path: path.stat().st_mtime_ns if path.is_file() else 0,
            reverse=True,
        )
    for path in candidates:
        try:
            if path.is_file():
                return load_plan_model(path)
        except Exception as error:  # noqa: BLE001 - a broken plan is simply absent
            LOGGER.warning("model geometry: cannot read plan %s: %s", path, error)
    return None


def load_scene(project: Path | str, scope: str = "site") -> Any | None:
    """Load the outdoor ``Scene`` of ``scope`` or None."""
    try:
        from samcloud.assistant.domains.outdoor import OutdoorDomain

        return OutdoorDomain(project, str(scope or "site"), mode="outdoor").load_base()
    except Exception as error:  # noqa: BLE001 - no scene is not an error here
        LOGGER.warning("model geometry: cannot load outdoor scene: %s", error)
        return None


def _load_views(project: Path) -> list[Any] | None:
    try:
        from samcloud.tools.class_audit.cameras import load_dense_views
        from samcloud.tools.class_audit.common import project_layout

        layout = project_layout(project)
        if layout.sparse_dir is None:
            return None
        views = load_dense_views(Path(layout.sparse_dir))
        return views or None
    except Exception as error:  # noqa: BLE001 - no camera model is a documented fallback
        LOGGER.warning("model geometry: cannot load dense views: %s", error)
        return None


def _plan_sample(plan: Any) -> np.ndarray:
    """A representative sample of the plan in local units (for frame detection)."""
    points: list[list[float]] = []
    floor = float(getattr(plan, "floor_z", 0.0) or 0.0)
    ceiling = getattr(plan, "ceiling_z", None)
    top = float(ceiling) if ceiling is not None else floor + 2.5
    for wall in list(getattr(plan, "walls", []) or []):
        for point in getattr(wall, "centreline", []) or []:
            if len(point) >= 2:
                points.append([float(point[0]), float(point[1]), floor])
                points.append([float(point[0]), float(point[1]), top])
    for room in list(getattr(plan, "rooms", []) or []):
        data = getattr(room, "polygon", None) or {}
        exterior = data.get("exterior") if isinstance(data, dict) else None
        for point in exterior or ():
            if len(point) >= 2:
                points.append([float(point[0]), float(point[1]), floor])
    for item in list(getattr(plan, "furniture", []) or []):
        for point in getattr(item, "footprint", []) or ():
            if len(point) >= 2:
                points.append([float(point[0]), float(point[1]), floor])
    if not points:
        return np.zeros((1, 3), dtype=np.float64)
    values = np.asarray(points, dtype=np.float64)
    if len(values) > 2000:
        values = values[np.linspace(0, len(values) - 1, 2000).astype(int)]
    return values


def _element_sample(element: Any) -> list[list[float]]:
    params = getattr(element, "params", None)
    if params is None:
        return []
    out: list[list[float]] = []
    vertices = getattr(params, "vertices", None)
    if vertices:
        values = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        if len(values) > 256:
            values = values[np.linspace(0, len(values) - 1, 256).astype(int)]
        out.extend(values.tolist())
    axis = getattr(params, "axis", None)
    if axis:
        for point in axis:
            values = np.asarray(point, dtype=np.float64).reshape(-1)
            out.append(
                [
                    float(values[0]),
                    float(values[1]),
                    float(values[2]) if len(values) > 2 else 0.0,
                ]
            )
    footprint = getattr(params, "footprint", None)
    if footprint:
        for point in footprint:
            out.append([float(point[0]), float(point[1]), 0.0])
    center = getattr(params, "center", None)
    if center:
        values = np.asarray(center, dtype=np.float64).reshape(-1)
        out.append(
            [
                float(values[0]),
                float(values[1]),
                float(values[2]) if len(values) > 2 else 0.0,
            ]
        )
    for name in ("start", "end"):
        point = getattr(params, name, None)
        if point:
            values = np.asarray(point, dtype=np.float64).reshape(-1)
            out.append(
                [
                    float(values[0]),
                    float(values[1]),
                    float(getattr(params, "base_offset", 0.0) or 0.0),
                ]
            )
    return out


def _scene_sample(scene: Any) -> np.ndarray:
    points: list[list[float]] = []
    for element in (getattr(scene, "elements", None) or {}).values():
        try:
            points.extend(_element_sample(element))
        except Exception:  # noqa: BLE001 - sampling is best effort
            continue
    if not points:
        return np.zeros((1, 3), dtype=np.float64)
    values = np.asarray(points, dtype=np.float64)
    if len(values) > 2000:
        values = values[np.linspace(0, len(values) - 1, 2000).astype(int)]
    return values


def _frame_of_plan(plan: Any) -> Any | None:
    try:
        return _plan_frame(plan)
    except Exception as error:  # noqa: BLE001 - an invalid frame is a documented fallback
        LOGGER.warning("model geometry: invalid plan frame: %s", error)
        return None


def to_camera_world(
    project: Path | str,
    kind: str,
    *,
    scope: str | None = None,
    plan: Any | None = None,
    scene: Any | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the mapping from native geometry coordinates to the camera frame.

    Indoor: plan-local -> plan frame (``Frame.to_original``) -> camera.
    Outdoor: scene-local -> LV95/LN02 (``+ origin_offset``) -> camera.

    Missing dense views / a failing transform never raise: the documented
    partial mapping is returned and a warning is logged.
    """
    project = Path(project)
    kind = str(kind or "").strip().lower()
    if kind == "indoor":
        if plan is None:
            plan = load_plan(project, scope)
        if plan is None:
            LOGGER.warning("model geometry: no indoor plan, using identity")
            return IDENTITY
        frame = _frame_of_plan(plan)
        to_file = frame.to_original if frame is not None else IDENTITY
        views = _load_views(project)
        if not views:
            LOGGER.warning(
                "model geometry: no dense views for %s, keeping the file frame", project
            )
            return to_file
        try:
            from samcloud.tools.class_audit.cameras import frame_transform

            sample = to_file(_plan_sample(plan))
            transform, description = frame_transform(
                sample, views, project, log=LOGGER.warning
            )
        except Exception as error:  # noqa: BLE001 - never raise for a missing camera model
            LOGGER.warning("model geometry: indoor frame transform failed: %s", error)
            return to_file
        LOGGER.info("model geometry: indoor camera frame %s", description)
        if transform is None:
            return to_file

        def indoor(points: np.ndarray) -> np.ndarray:
            return np.asarray(
                transform(to_file(np.asarray(points, dtype=np.float64))),
                dtype=np.float64,
            )

        return indoor

    if kind == "outdoor":
        if scene is None:
            scene = load_scene(project, scope or "site")
        if scene is None:
            LOGGER.warning("model geometry: no outdoor scene, using identity")
            return IDENTITY
        try:
            offset = np.asarray(
                tuple(
                    getattr(scene.settings, "origin_offset", (0.0, 0.0, 0.0))
                    or (0.0, 0.0, 0.0)
                ),
                dtype=np.float64,
            )
            if getattr(scene.settings.crs, "name", None) == "LOCAL":
                offset = np.zeros(3, dtype=np.float64)  # the scene is on the axes of the cloud and the cameras
        except Exception:  # noqa: BLE001
            offset = np.zeros(3, dtype=np.float64)
        views = _load_views(project)
        if not views:
            LOGGER.warning(
                "model geometry: no dense views for %s, keeping native scene metres",
                project,
            )
            return IDENTITY
        try:
            from samcloud.tools.class_audit.cameras import frame_transform

            sample = _scene_sample(scene) + offset
            transform, description = frame_transform(
                sample, views, project, log=LOGGER.warning
            )
        except Exception as error:  # noqa: BLE001 - never raise for a missing camera model
            LOGGER.warning("model geometry: outdoor frame transform failed: %s", error)
            return IDENTITY
        LOGGER.info("model geometry: outdoor camera frame %s", description)
        if transform is None:
            return lambda points: np.asarray(points, dtype=np.float64) + offset

        def outdoor(points: np.ndarray) -> np.ndarray:
            absolute = np.asarray(points, dtype=np.float64) + offset
            return np.asarray(transform(absolute), dtype=np.float64)

        return outdoor

    raise ValueError(f"unknown geometry kind {kind!r}; expected 'indoor' or 'outdoor'")


def build_model_geometry(
    project: Path | str,
    kind: str,
    *,
    scope: str | None = None,
    plan: Any | None = None,
    scene: Any | None = None,
) -> ModelGeometry:
    """Build native geometry and apply the camera transform.

    If the camera transform falls back (no dense views), the result stays in the
    frame documented by :func:`to_camera_world` (plan file frame indoors, native
    scene metres outdoors).
    """
    kind = str(kind or "").strip().lower()
    if kind == "indoor":
        if plan is None:
            plan = load_plan(project, scope)
        if plan is None:
            return ModelGeometry()
        geometry = geometry_from_plan(plan)
    elif kind == "outdoor":
        if scene is None:
            scene = load_scene(project, scope or "site")
        if scene is None:
            return ModelGeometry()
        geometry = geometry_from_scene(scene)
    else:
        raise ValueError(
            f"unknown geometry kind {kind!r}; expected 'indoor' or 'outdoor'"
        )
    transform = to_camera_world(project, kind, scope=scope, plan=plan, scene=scene)
    return apply_transform(geometry, transform)


__all__ = [
    "EDGE_KINDS",
    "ElementRange",
    "ModelGeometry",
    "apply_transform",
    "build_model_geometry",
    "geometry_from_plan",
    "geometry_from_scene",
    "load_plan",
    "load_scene",
    "to_camera_world",
]
