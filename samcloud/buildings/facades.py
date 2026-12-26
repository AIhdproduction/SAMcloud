# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wall surfaces derived directly from an LoD2 building mesh."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from samcloud.drone.contracts import BuildingModel, FacadePlane


GROUP_ANGLE_DEG = 3.0  # coplanar wall faces: normals within this angle
GROUP_OFFSET_M = 0.10  # ... and every corner within this distance of the group plane
MIN_PART_M2 = 1.0  # detached wall parts of one plane smaller than this are no facade of their own


@dataclass(frozen=True)
class FacadeSurface:
    """One coplanar exterior wall in a mesh-aligned ``(u, z)`` frame."""

    building_id: int
    facade_index: int
    origin_xy: np.ndarray
    direction_xy: np.ndarray
    normal_xy: np.ndarray
    length: float
    z_min: float
    z_max: float
    polygon: Polygon
    face_indices: tuple[int, ...]
    facade_plane: FacadePlane | None = None


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        raise ValueError("zero-length facade direction")
    return vector / length


def _canonical_plane(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    """Return a stable vertical plane normal and offset for a wall triangle."""
    cross = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    if float(np.linalg.norm(cross)) <= 1e-10 or float(np.linalg.norm(cross[:2])) <= 1e-10:
        raise ValueError("degenerate wall triangle")
    normal = cross[:2]
    normal = _unit(normal)
    if normal[0] < -1e-10 or (abs(normal[0]) <= 1e-10 and normal[1] < 0.0):
        normal = -normal
    return normal, -float(normal @ vertices[0, :2])


def _match_plane(normal: np.ndarray, point: np.ndarray, facades: list[FacadePlane]) -> FacadePlane | None:
    best: tuple[float, FacadePlane] | None = None
    for facade in facades:
        candidate = np.asarray(facade.normal, dtype=float)[:2]
        if np.linalg.norm(candidate) <= 1e-12:
            continue
        candidate = _unit(candidate)
        dot = abs(float(normal @ candidate))
        angle = degrees(acos(float(np.clip(dot, -1.0, 1.0))))
        if angle >= 5.0:
            continue
        distance = abs(float(candidate @ point) + float(facade.d))  # at the wall, not at the frame origin
        if distance >= 0.3:
            continue
        score = angle + distance / 0.3
        if best is None or score < best[0]:
            best = (score, facade)
    return None if best is None else best[1]


def _direction(normal: np.ndarray, plane: FacadePlane | None) -> np.ndarray:
    """Axis direction of a wall surface: exactly in the mesh plane (perpendicular to ``normal``).

    The measured facade segment only decides the orientation; taking its direction (up to 5 degrees off the
    mesh plane) turned the host axis out of the visible facade, so windows far along a long facade sat up to a metre
    behind or in front of it."""
    direction = np.array([-normal[1], normal[0]], dtype=float)
    if plane is not None and plane.segment is not None and plane.segment.length > 1e-9:
        coords = list(plane.segment.coords)
        measured = np.asarray(coords[-1], dtype=float)[:2] - np.asarray(coords[0], dtype=float)[:2]
        if float(np.linalg.norm(measured)) > 1e-9 and abs(float(_unit(measured) @ normal)) < np.sin(np.deg2rad(5.0)):
            return direction if float(direction @ measured) >= 0.0 else -direction
    if direction[0] < -1e-10 or (abs(direction[0]) <= 1e-10 and direction[1] < 0.0):
        direction = -direction
    return direction


def _group_wall_faces(model: BuildingModel, report: dict | None = None) -> list[dict]:
    vertices = np.asarray(model.vertices, dtype=float)
    faces = np.asarray(model.faces, dtype=int)
    roles = np.asarray(model.face_roles)
    groups: list[dict] = []
    wall = np.flatnonzero(roles == 1)
    corners = vertices[faces[wall]]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    for index in wall[np.argsort(-areas, kind="stable")]:  # the largest triangle defines the group plane
        triangle = vertices[faces[index]]
        try:
            normal, offset = _canonical_plane(triangle)
        except ValueError:
            if report is not None:
                report["degenerate_wall_triangles"] = int(report.get("degenerate_wall_triangles", 0)) + 1
            continue
        for group in groups:
            if degrees(acos(float(np.clip(abs(group["normal"] @ normal), -1.0, 1.0)))) >= GROUP_ANGLE_DEG:
                continue
            # measured at the triangle itself: offsets compared at the frame origin differ by metres 70 m away from it
            if np.abs(triangle[:, :2] @ group["normal"] + group["offset"]).max() < GROUP_OFFSET_M:
                group["faces"].append(int(index))
                group["vertices"].append(triangle)
                raw = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])[:2]
                if np.linalg.norm(raw) > 1e-12:
                    group["outward"].append(_unit(raw))
                break
        else:
            raw = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])[:2]
            groups.append({"normal": normal, "offset": offset, "faces": [int(index)], "vertices": [triangle], "outward": [_unit(raw)]})
    return sorted(groups, key=lambda group: min(group["faces"]))  # numbering follows the mesh, not the areas


def _wall_polygon(triangles: list[np.ndarray], origin: np.ndarray, direction: np.ndarray):
    """The wall triangles as one shape in facade coordinates (u along the wall, z)."""
    return unary_union([Polygon(np.column_stack(((triangle[:, :2] - origin) @ direction, triangle[:, 2]))) for triangle in triangles])


def _detached_parts(groups: list[dict]) -> list[dict]:
    """Coplanar walls that do not touch (both sides of a bay or a lower wing) are facades of their own: one surface has one
    polygon, and the windows of all but the largest part were lost with it."""
    result = []
    for group in groups:
        direction = np.array((-group["normal"][1], group["normal"][0]))
        merged = _wall_polygon(group["vertices"], np.zeros(2), direction)
        parts = [item for item in getattr(merged, "geoms", [merged]) if isinstance(item, Polygon)]
        largest = max(parts, key=lambda item: item.area) if parts else None
        parts = [item for item in parts if item is largest or item.area >= MIN_PART_M2]
        if len(parts) < 2:
            result.append(group)
            continue
        middles = [Point(float(triangle[:, :2].mean(axis=0) @ direction), float(triangle[:, 2].mean())) for triangle in group["vertices"]]
        for part in parts:
            members = [index for index, middle in enumerate(middles) if part.distance(middle) <= 1e-6]
            if members:
                result.append({**group, **{key: [group[key][index] for index in members] for key in ("faces", "vertices", "outward")}})
    return result


def numbering_surfaces(model: BuildingModel) -> list[SimpleNamespace]:
    """Wall faces (``face_indices``, ``length``) grouped as the wall ids were first given out: in mesh order, by the plane
    offsets at the frame origin.  Only for the numbers of the walls (stored edits name them), not for their geometry."""
    vertices, faces = np.asarray(model.vertices, dtype=float), np.asarray(model.faces, dtype=int)
    planes: list[tuple[np.ndarray, float, list[int]]] = []  # (normal, offset, faces)
    for index in np.flatnonzero(np.asarray(model.face_roles) == 1):
        try:
            normal, offset = _canonical_plane(vertices[faces[index]])
        except ValueError:
            continue
        for other, distance, members in planes:
            cosine = float(np.clip(other @ normal, -1.0, 1.0))
            if degrees(acos(abs(cosine))) < GROUP_ANGLE_DEG and abs(distance - (offset if cosine >= 0 else -offset)) < GROUP_OFFSET_M:
                members.append(int(index))
                break
        else:
            planes.append((normal, offset, [int(index)]))
    return [SimpleNamespace(face_indices=tuple(members), length=float(np.ptp(vertices[faces[members]].reshape(-1, 3)[:, :2] @ (-normal[1], normal[0]))),
                            normal=normal, offset=offset)
            for normal, offset, members in planes]


def _numbering_groups(model: BuildingModel) -> list[dict]:
    vertices, faces = np.asarray(model.vertices, dtype=float), np.asarray(model.faces, dtype=int)
    groups = []
    for surface in numbering_surfaces(model):
        corners = [vertices[faces[index]] for index in surface.face_indices]
        groups.append({"normal": surface.normal, "offset": surface.offset, "faces": list(surface.face_indices), "vertices": corners,
                       "outward": [_unit(np.cross(corner[1] - corner[0], corner[2] - corner[0])[:2]) for corner in corners]})
    return groups


def facade_surfaces(model: BuildingModel, facades: list[FacadePlane], *, report: dict | None = None, as_numbered: bool = False) -> list[FacadeSurface]:
    """Return one mesh-exact surface for each coplanar LoD2 wall face group (``as_numbered``: of :func:`numbering_surfaces`)."""
    surfaces: list[FacadeSurface] = []
    if report is not None:
        report.setdefault("degenerate_wall_triangles", 0)
    for group in _detached_parts(_numbering_groups(model) if as_numbered else _group_wall_faces(model, report)):
        vertices = np.concatenate(group["vertices"], axis=0)
        plane = _match_plane(group["normal"], vertices[:, :2].mean(axis=0), facades)
        direction = _direction(group["normal"], plane)
        projected = vertices[:, :2] @ direction
        start = float(projected.min())
        origin = direction * start - group["normal"] * group["offset"]
        merged = _wall_polygon(group["vertices"], origin, direction)
        if not isinstance(merged, Polygon):
            polygons = [item for item in getattr(merged, "geoms", []) if isinstance(item, Polygon)]
            if not polygons:
                continue
            merged = max(polygons, key=lambda item: item.area)
        mean_outward = np.mean(group["outward"], axis=0)
        # Opposite-facing coplanar roof-step walls can cancel; keep the first normal then.
        outward = _unit(mean_outward if float(np.linalg.norm(mean_outward)) > 1e-6 else group["outward"][0])
        surfaces.append(FacadeSurface(
            building_id=model.building_id,
            facade_index=len(surfaces),
            origin_xy=np.asarray(origin, dtype=float),
            direction_xy=direction,
            normal_xy=outward,
            length=float(projected.max() - start),
            z_min=float(vertices[:, 2].min()),
            z_max=float(vertices[:, 2].max()),
            polygon=merged,
            face_indices=tuple(group["faces"]),
            facade_plane=plane,
        ))
    return surfaces
