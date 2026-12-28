# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shapes of a reconstructed furniture item: parametric solids and closed triangle meshes.

Fitting works in a metric *item frame*: origin at the footprint centre, x along the item's long axis, z in metres above
the storey floor.  :class:`ItemFrame` converts to and from the plan-local frame of ``plan_model.json`` (local units,
absolute local z).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

CYLINDER_SEGMENTS = 24


def robust_union(geoms: Any) -> Any:
    """``unary_union`` that survives GEOS non-noded intersections of touching / collinear outlines."""
    import shapely
    from shapely.errors import GEOSException
    from shapely.validation import make_valid

    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return Polygon()
    try:
        return unary_union(geoms)
    except GEOSException:
        pass
    try:
        return unary_union([shapely.set_precision(g, 1e-6) for g in geoms])
    except GEOSException:
        pass
    try:
        return unary_union([make_valid(g) for g in geoms])
    except GEOSException:
        return unary_union([g.buffer(0) for g in geoms])


@dataclass(frozen=True, slots=True)
class ItemFrame:
    """Plan-local <-> item metric frame."""

    origin: tuple[float, float]  # local units
    angle: float  # radians: item x axis direction in the plan frame
    upm: float  # local units per metre
    floor_z: float  # local units

    def to_item(self, local_xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(local_xyz, dtype=float)
        c, s = math.cos(self.angle), math.sin(self.angle)
        dx = (pts[:, 0] - self.origin[0]) / self.upm
        dy = (pts[:, 1] - self.origin[1]) / self.upm
        out = np.empty((len(pts), 3), dtype=float)
        out[:, 0] = c * dx + s * dy
        out[:, 1] = -s * dx + c * dy
        out[:, 2] = (pts[:, 2] - self.floor_z) / self.upm if pts.shape[1] > 2 else 0.0
        return out

    def xy_to_local(self, xy: np.ndarray) -> np.ndarray:
        pts = np.asarray(xy, dtype=float).reshape(-1, 2)
        c, s = math.cos(self.angle), math.sin(self.angle)
        x = (c * pts[:, 0] - s * pts[:, 1]) * self.upm + self.origin[0]
        y = (s * pts[:, 0] + c * pts[:, 1]) * self.upm + self.origin[1]
        return np.column_stack((x, y))

    def z_to_local(self, z: float) -> float:
        return float(self.floor_z + float(z) * self.upm)

    def polygon_to_item(self, polygon: Polygon) -> Polygon:
        ring = np.asarray(polygon.exterior.coords, dtype=float)
        local = self.to_item(np.column_stack((ring, np.zeros(len(ring)))))
        return Polygon(local[:, :2])


def frame_for_footprint(footprint: Polygon, upm: float, floor_z: float) -> ItemFrame:
    """Item frame of a footprint: centre of its minimum rotated rectangle, x along the rectangle's long side."""
    rectangle = footprint.minimum_rotated_rectangle
    if rectangle.geom_type != "Polygon":
        centre = footprint.centroid
        return ItemFrame((float(centre.x), float(centre.y)), 0.0, upm, floor_z)
    corners = np.asarray(rectangle.exterior.coords, dtype=float)[:4]
    first, second = corners[1] - corners[0], corners[2] - corners[1]
    edge = first if np.hypot(*first) >= np.hypot(*second) else second
    angle = math.atan2(edge[1], edge[0])
    # canonical: angle in (-pi/2, pi/2]
    if angle <= -math.pi / 2:
        angle += math.pi
    elif angle > math.pi / 2:
        angle -= math.pi
    centre = corners.mean(axis=0)
    return ItemFrame((float(centre[0]), float(centre[1])), float(angle), float(upm), float(floor_z))


@dataclass(slots=True)
class Solid:
    """One parametric part in the item frame (metres)."""

    kind: str
    role: str
    z0: float
    z1: float
    source: str = "measured"  # measured | symmetry | prior
    # box: centre, size, yaw (radians in the item frame); cylinder: centre + radius; extrusion: ring
    cx: float = 0.0
    cy: float = 0.0
    sx: float = 0.0
    sy: float = 0.0
    yaw: float = 0.0
    radius: float = 0.0
    ring: list[tuple[float, float]] = field(default_factory=list)

    holes: list[list[tuple[float, float]]] = field(default_factory=list)
    top_ring: list[tuple[float, float]] = field(default_factory=list)
    r_bottom: float = 0.0
    r_top: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    up: bool = True

    def section(self, t: float) -> Polygon:
        """Horizontal section at relative height t, from bottom to top."""
        if self.kind == "taper":
            return Polygon((1 - t) * np.asarray(self.ring) + t * np.asarray(self.top_ring))
        if self.kind in ("cone", "cylinder"):
            rx = ry = self.radius if self.kind == "cylinder" else (1 - t) * self.r_bottom + t * self.r_top
        elif self.kind in ("ellipsoid", "dome"):
            v = 2 * t - 1 if self.kind == "ellipsoid" else (t if self.up else 1 - t)
            scale = math.sqrt(max(0, 1 - v * v))
            rx, ry = self.rx * scale, self.ry * scale
        else:
            return self.outline()
        if not rx or not ry:
            return Polygon()
        angles = np.arange(CYLINDER_SEGMENTS) * (2 * math.pi / CYLINDER_SEGMENTS)
        x, y = rx * np.cos(angles), ry * np.sin(angles)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Polygon(np.column_stack((self.cx + c*x - s*y, self.cy + s*x + c*y)))

    def outline(self) -> Polygon:
        if self.kind == "taper":
            a, b = self.ring, self.top_ring
            sides = [Polygon([a[i-1], a[i], b[i], b[i-1]]).buffer(0) for i in range(len(a))]
            return robust_union([Polygon(a), Polygon(b), *sides])
        if self.kind in ("cylinder", "cone"):
            return self.section(float(self.r_top > self.r_bottom))
        if self.kind in ("dome", "ellipsoid"):
            return self.section(0.5 if self.kind == "ellipsoid" else float(not self.up))
        if self.kind == "box":
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            hx, hy = self.sx / 2.0, self.sy / 2.0
            corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
            return Polygon([(self.cx + c * x - s * y, self.cy + s * x + c * y) for x, y in corners])
        return Polygon(self.ring, self.holes)

    @property
    def height(self) -> float:
        return float(self.z1 - self.z0)

    def volume(self) -> float:
        h = max(self.height, 0.0)
        if self.kind == "cylinder":
            return math.pi * self.radius**2 * h
        if self.kind == "cone":
            a, b = self.r_bottom, self.r_top
            return math.pi * h * (a*a + a*b + b*b) / 3
        if self.kind in ("ellipsoid", "dome"):
            return 2 * math.pi * self.rx * self.ry * h / 3
        if self.kind == "taper":
            # Section area is quadratic in t, so Simpson's rule is exact.
            return h * (self.section(0).area + 4*self.section(0.5).area + self.section(1).area) / 6
        return float(self.outline().area * h)


def box(role: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, source: str = "measured", yaw: float = 0.0) -> Solid:
    return Solid("box", role, float(z0), float(z1), source, cx=(x0 + x1) / 2.0, cy=(y0 + y1) / 2.0, sx=abs(x1 - x0), sy=abs(y1 - y0), yaw=yaw)


def cylinder(role: str, cx: float, cy: float, radius: float, z0: float, z1: float, source: str = "measured") -> Solid:
    return Solid("cylinder", role, float(z0), float(z1), source, cx=float(cx), cy=float(cy), radius=float(radius))


def extrusion(role: str, polygon: Polygon, z0: float, z1: float, source: str = "measured") -> Solid:
    ring = [(float(x), float(y)) for x, y in list(polygon.exterior.coords)[:-1]]
    holes = [list(interior.coords)[:-1] for interior in polygon.interiors]
    return Solid("extrusion", role, float(z0), float(z1), source, ring=ring, holes=holes)


def cone(role, cx, cy, r_bottom, r_top, z0, z1, source="measured") -> Solid:
    if min(r_bottom, r_top) < 0 or max(r_bottom, r_top) <= 0:
        raise ValueError("A cone needs nonnegative radii and at least one positive radius")
    return Solid("cone", role, z0, z1, source, cx=cx, cy=cy, r_bottom=r_bottom, r_top=r_top)


def ellipsoid(role, cx, cy, rx, ry, z0, z1, source="measured", yaw=0.0) -> Solid:
    if min(rx, ry) <= 0:
        raise ValueError("Both radii must be positive")
    return Solid("ellipsoid", role, z0, z1, source, cx=cx, cy=cy, rx=rx, ry=ry, yaw=yaw)


def dome(role, cx, cy, rx, ry, z0, z1, source="measured", yaw=0.0, up=True) -> Solid:
    solid = ellipsoid(role, cx, cy, rx, ry, z0, z1, source, yaw)
    solid.kind, solid.up = "dome", bool(up)
    return solid


def taper(role, bottom: Polygon, top: Polygon, z0, z1, source="measured") -> Solid:
    from shapely.geometry.polygon import orient

    if any(not p.is_valid or p.interiors or p.is_empty for p in (bottom, top)):
        raise ValueError("Taper profiles must be simple polygons")
    a, b = (list(orient(p).exterior.coords)[:-1] for p in (bottom, top))
    if len(a) != len(b):
        raise ValueError("Taper profiles need the same number of corners")
    # Match corresponding corners even when one closed ring starts at a different vertex.
    offset = min(range(len(a)), key=lambda i: np.square(np.asarray(a) - np.roll(b, -i, axis=0)).sum())
    return Solid("taper", role, z0, z1, source, ring=a, top_ring=b[offset:] + b[:offset])


@dataclass(slots=True)
class Mesh:
    """Closed triangle mesh in the item frame (metres), outward normals."""

    vertices: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3) int

    def volume(self) -> float:
        v = self.vertices[self.faces]
        return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)

    def outline(self) -> Polygon:
        return _mesh_outline(self)


def solid_mesh(solid: Solid) -> Mesh:
    """Closed, outward oriented shell. Caps and adjacent bands share their vertices."""
    import shapely
    from shapely.geometry.polygon import orient

    vertices = []
    faces = []
    lookup = {}

    def vertex(xy, z):
        key = (*xy, z)
        if key not in lookup:
            lookup[key] = len(vertices)
            vertices.append(key)
        return lookup[key]

    levels = [0.0, 1.0]
    if solid.kind in ("ellipsoid", "dome"):
        half = np.sin(np.linspace(0, math.pi / 2, CYLINDER_SEGMENTS // 4 + 1))
        if solid.kind == "ellipsoid":
            levels = (np.r_[-half[:0:-1], half] + 1) / 2
        else:
            levels = half if solid.up else 1 - half[::-1]
    previous = []
    for t in levels:
        z = solid.z0 + t * solid.height
        section = orient(solid.section(t))
        if section.is_empty:
            rings = [[vertex((solid.cx, solid.cy), z)] * CYLINDER_SEGMENTS]
        else:
            rings = [[vertex(xy, z) for xy in list(r.coords)[:-1]] for r in (section.exterior, *section.interiors)]
            if t == 0 or t == 1:
                for tri in shapely.constrained_delaunay_triangles(section).geoms:
                    face = [vertex(xy, z) for xy in list(orient(tri).exterior.coords)[:-1]]
                    faces.append(face if t else face[::-1])
        for low, high in zip(previous, rings):
            for i in range(len(low)):
                a, b, c, d = low[i-1], low[i], high[i], high[i-1]
                if a != b:
                    faces.append([a, b, c])
                if c != d:
                    faces.append([a, c, d])
        previous = rings
    return Mesh(np.asarray(vertices, float), np.asarray(faces, int))


def unique_part_faces(geometry, faces: np.ndarray) -> np.ndarray:
    """Indices of distinct IFC triangles per part. Some kernels emit both end caps of a taper twice."""
    ids = np.asarray(getattr(geometry, "item_ids", ()), dtype=int)
    if len(ids) != len(faces):
        return np.arange(len(faces))
    keys = np.column_stack((ids, np.sort(faces, axis=1)))
    return np.sort(np.unique(keys, axis=0, return_index=True)[1])


def _mesh_outline(mesh: Mesh) -> Polygon:
    triangles = mesh.vertices[mesh.faces][:, :, :2]
    polygons = []
    for tri in triangles:
        polygon = Polygon(tri)
        if polygon.area > 1e-10:
            polygons.append(polygon)
    if not polygons:
        return MultiPoint([tuple(p) for p in mesh.vertices[:, :2]]).convex_hull
    union = robust_union(polygons).buffer(0.002).buffer(-0.002)
    if union.geom_type == "MultiPolygon":
        union = max(union.geoms, key=lambda item: item.area)
    return Polygon(union.exterior) if isinstance(union, Polygon) else MultiPoint([tuple(p) for p in mesh.vertices[:, :2]]).convex_hull


# ----------------------------------------------------------------------------------------------------------------------
# surface sampling (fit metrics)
# ----------------------------------------------------------------------------------------------------------------------

def _grid_inside(polygon: Polygon, spacing: float) -> np.ndarray:
    import shapely

    x0, y0, x1, y1 = polygon.bounds
    xs = np.arange(x0 + spacing / 2.0, x1, spacing)
    ys = np.arange(y0 + spacing / 2.0, y1, spacing)
    if not len(xs) or not len(ys):
        c = polygon.representative_point()
        return np.asarray([[c.x, c.y]])
    gx, gy = np.meshgrid(xs, ys)
    flat = np.column_stack((gx.ravel(), gy.ravel()))
    inside = shapely.contains_xy(polygon, flat[:, 0], flat[:, 1])
    pts = flat[inside]
    ring = np.asarray(polygon.exterior.coords, dtype=float)
    return np.vstack((pts, ring)) if len(pts) else ring


def _perimeter_points(polygon: Polygon, spacing: float) -> np.ndarray:
    ring = polygon.exterior
    count = max(int(math.ceil(ring.length / spacing)), 4)
    return np.asarray([ring.interpolate(i / count, normalized=True).coords[0] for i in range(count)], dtype=float)


def sample_solid(solid: Solid, spacing: float) -> np.ndarray:
    if solid.kind in ("cone", "ellipsoid", "dome", "taper") and solid.height > 0:
        return sample_mesh(solid_mesh(solid), spacing)
    polygon = solid.outline()
    if polygon.is_empty or solid.height <= 0:
        return np.empty((0, 3))
    cap = _grid_inside(polygon, spacing)
    rim = np.vstack([_perimeter_points(p, spacing) for p in (polygon, *(Polygon(r) for r in polygon.interiors))])
    levels = np.linspace(solid.z0, solid.z1, max(int(math.ceil(solid.height / spacing)) + 1, 2))
    side = np.column_stack((np.tile(rim, (len(levels), 1)), np.repeat(levels, len(rim))))
    return np.vstack((
        np.column_stack((cap, np.full(len(cap), solid.z0))),
        np.column_stack((cap, np.full(len(cap), solid.z1))),
        side,
    ))


def sample_mesh(mesh: Mesh, spacing: float) -> np.ndarray:
    tri = mesh.vertices[mesh.faces]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    counts = np.maximum(np.ceil(areas / (spacing * spacing)).astype(int), 1)
    rng = np.random.default_rng(0)
    owner = np.repeat(np.arange(len(tri)), counts)
    r1, r2 = rng.random(len(owner)), rng.random(len(owner))
    flip = r1 + r2 > 1.0
    r1[flip], r2[flip] = 1.0 - r1[flip], 1.0 - r2[flip]
    t = tri[owner]
    pts = t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0])
    return np.vstack((pts, mesh.vertices))


def sample_shape(solids: list[Solid], mesh: Mesh | None, spacing: float = 0.01, budget: int = 250_000) -> np.ndarray:
    """Points on the surface of the shape (solids and/or mesh), spacing adapted to stay within ``budget``."""
    area = sum(2.0 * s.outline().area + s.outline().length * s.height for s in solids)
    if mesh is not None:
        tri = mesh.vertices[mesh.faces]
        area += float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
    if area > 0 and area / (spacing * spacing) > budget:
        spacing = math.sqrt(area / budget)
    parts = [sample_solid(s, spacing) for s in solids]
    if mesh is not None:
        parts.append(sample_mesh(mesh, spacing))
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.empty((0, 3))


def shape_volume(solids: list[Solid], mesh: Mesh | None, cell: float = 0.02) -> float:
    """Volume of the union of the parts (voxel estimate for overlapping solids, exact for one mesh)."""
    if mesh is not None and not solids:
        return abs(mesh.volume())
    if not solids:
        return 0.0
    if len(solids) == 1:
        return solids[0].volume()
    import shapely

    lows = [s.z0 for s in solids]
    highs = [s.z1 for s in solids]
    boxes = [s.outline().bounds for s in solids if not s.outline().is_empty]
    if not boxes:
        return float(sum(s.volume() for s in solids))
    bounds = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    xs = np.arange(bounds[0] + cell / 2, bounds[2], cell)
    ys = np.arange(bounds[1] + cell / 2, bounds[3], cell)
    zs = np.arange(min(lows) + cell / 2, max(highs), cell)
    if not len(xs) or not len(ys) or not len(zs):
        return float(sum(s.volume() for s in solids))
    gx, gy = np.meshgrid(xs, ys)
    flat = np.column_stack((gx.ravel(), gy.ravel()))
    occupied = np.zeros((len(flat), len(zs)), dtype=bool)
    for s in solids:
        band = (zs >= s.z0) & (zs <= s.z1)
        if s.kind in ("cone", "ellipsoid", "dome", "taper") and s.height > 0:
            for i in np.flatnonzero(band):
                occupied[:, i] |= shapely.contains_xy(s.section((zs[i] - s.z0) / s.height), flat[:, 0], flat[:, 1])
            continue
        inside = shapely.contains_xy(s.outline(), flat[:, 0], flat[:, 1])
        occupied[np.ix_(inside, band)] = True
    return float(occupied.sum() * cell ** 3)


# ----------------------------------------------------------------------------------------------------------------------
# conversion to plan_model dictionaries (plan-local units)
# ----------------------------------------------------------------------------------------------------------------------

def _round(values: Any, digits: int = 4) -> Any:
    return [round(float(v), digits) for v in values]


def solid_to_plan(solid: Solid, frame: ItemFrame) -> dict[str, Any]:
    ring = frame.xy_to_local(np.asarray(solid.outline().exterior.coords, dtype=float)[:-1])
    out: dict[str, Any] = {
        "type": solid.kind, "role": solid.role, "part_source": solid.source,
        "z_min": round(frame.z_to_local(solid.z0), 4), "z_max": round(frame.z_to_local(solid.z1), 4),
        "outline": [_round(point) for point in ring],
    }
    centre = frame.xy_to_local(np.asarray([[solid.cx, solid.cy]]))[0]
    if solid.kind == "box":
        out["center"] = _round(centre)
        out["dims_m"] = _round((solid.sx, solid.sy, solid.height))
        out["rotation_deg"] = round(math.degrees(frame.angle + solid.yaw), 3)
    elif solid.kind == "cylinder":
        out["center"] = _round(centre)
        out["radius"] = round(solid.radius * frame.upm, 4)
        out["dims_m"] = _round((2.0 * solid.radius, 2.0 * solid.radius, solid.height))
    elif solid.kind == "cone":
        out.update(center=_round(centre), r_bottom=solid.r_bottom * frame.upm, r_top=solid.r_top * frame.upm)
    elif solid.kind in ("ellipsoid", "dome"):
        out.update(center=_round(centre), rx=solid.rx * frame.upm, ry=solid.ry * frame.upm,
                   rotation_deg=math.degrees(frame.angle + solid.yaw), up=solid.up)
    elif solid.kind == "taper":
        out.update(bottom_ring=frame.xy_to_local(solid.ring).tolist(), top_ring=frame.xy_to_local(solid.top_ring).tolist())
    if solid.holes:
        out["holes"] = [frame.xy_to_local(ring).tolist() for ring in solid.holes]
    return out


def scene_solid(raw: dict, upm: float) -> dict:
    """Convert a plan part to absolute scene metres, including its inner and end profiles."""
    result = {k: raw[k] for k in ("type", "role", "part_source", "rotation_deg", "up") if k in raw}
    result.setdefault("type", "extrusion")
    result.update(z_bottom=float(raw["z_min"]) / upm, z_top=float(raw["z_max"]) / upm)
    for key in ("outline", "center", "bottom_ring", "top_ring"):
        if raw.get(key) is not None:
            result[key] = (np.asarray(raw[key], float) / upm).tolist()
    for key in ("radius", "r_bottom", "r_top", "rx", "ry"):
        if raw.get(key) is not None:
            result[key] = float(raw[key]) / upm
    if raw.get("holes"):
        result["holes"] = [(np.asarray(r, float) / upm).tolist() for r in raw["holes"]]
    return result


def read_solid(raw: dict) -> Solid:
    """Restore a scene part. For boxes the stored outline also captures affine edits."""
    kind = raw.get("type", "extrusion")
    if kind not in ("cone", "dome", "ellipsoid", "taper", "cylinder"):
        kind = "extrusion"
    cx, cy = raw.get("center", (0, 0))[:2]
    return Solid(kind, raw.get("role", ""), raw["z_bottom"], raw["z_top"], raw.get("part_source", "measured"),
                 cx=cx, cy=cy, yaw=math.radians(raw.get("rotation_deg", 0)), ring=raw.get("bottom_ring", raw["outline"]),
                 top_ring=raw.get("top_ring", []), holes=raw.get("holes", []),
                 **{k: raw[k] for k in ("radius", "r_bottom", "r_top", "rx", "ry", "up") if k in raw})


def mesh_to_plan(mesh: Mesh, frame: ItemFrame) -> dict[str, Any]:
    xy = frame.xy_to_local(mesh.vertices[:, :2])
    z = frame.floor_z + mesh.vertices[:, 2] * frame.upm
    return {
        "vertices": [[round(float(x), 4), round(float(y), 4), round(float(h), 4)] for (x, y), h in zip(xy, z)],
        "faces": [[int(a), int(b), int(c)] for a, b, c in mesh.faces],
    }


def outline_to_plan(polygon: Polygon, frame: ItemFrame) -> list[list[float]]:
    ring = frame.xy_to_local(np.asarray(polygon.exterior.coords, dtype=float)[:-1])
    return [_round(point) for point in ring]


def projected_outline(solids: list[Solid], mesh: Mesh | None) -> Polygon | None:
    """Plan projection of the reconstructed shape (largest polygon, holes dropped, slightly simplified)."""
    pieces = [s.outline() for s in solids]
    if mesh is not None:
        pieces.append(mesh.outline())
    pieces = [p if p.is_valid else p.buffer(0) for p in pieces if not p.is_empty]
    if not pieces:
        return None
    union = robust_union(pieces).buffer(0.005).buffer(-0.005)
    if union.geom_type == "MultiPolygon":
        # disjoint legs under a top are inside the top's projection; separate pieces are joined by their hull
        union = union.convex_hull if union.convex_hull.area < 1.3 * sum(g.area for g in union.geoms) else max(union.geoms, key=lambda g: g.area)
    if not isinstance(union, Polygon) or union.is_empty:
        return None
    simple = Polygon(union.exterior).simplify(0.005, preserve_topology=True)
    return simple if isinstance(simple, Polygon) and simple.is_valid and not simple.is_empty else Polygon(union.exterior)
