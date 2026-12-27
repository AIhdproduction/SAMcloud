# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Closure of the wall shell of an IFC scene: where do walls fail to meet?

The owner's rule for the indoor model: every wall is closed - walls meet flush at corners and junctions, run from the
floor to the ceiling above them, and the openings (doors, windows, passages) are the only voids.  :func:`wall_gaps`
lists every place of a built :class:`~samcloud.bim.core.model.Scene` that breaks this rule:

* ``plan``: a slit or notch between wall bodies in plan that connects two spaces (a corner where one piece stops short,
  a T-junction that does not reach the through wall, a slit between two parallel pieces).  Found by a morphological
  closing of the union of the wall footprints (after the join cuts, mitred so square corners stay square) with radius
  ``closing_m``: a closed piece is a gap when it joins two otherwise separate parts of the free space (a notch on the
  outside of the envelope joins nothing and is no gap).  Gaps wider than ``2 * closing_m`` are passages, not holes.
* ``slit``: a crack narrower than ``slit_m`` between two bodies that joins nothing (both ends open to the same space,
  e.g. two parallel pieces of one exterior wall with a few centimetres between them).
* ``top``: a wall that is not a deliberately low wall (height >= ``low_wall_share`` of the storey) ends below the ceiling
  next to it (a slot between the wall head and the ceiling underside).
* ``base``: a wall that starts above the floor.
* ``opening_beyond_host``: an opening void that reaches past the end of its host wall body.
* ``opening_at_junction``: a wall that abuts the host inside an opening span (it stands free in the void and leaves an
  open strip beside it).

``close_vertical_gaps`` explicitly repairs base and head gaps. The read-only ``wall_gaps`` check is used by the build
report (:mod:`samcloud.bim.scene_builder`) and the hygiene check ``indoor.walls_closed_3d``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

DEFAULT_CLOSING_M = 0.30
"""Half the widest gap that counts as a hole (a wall gap of 0.6 m or more is a passage, the narrowest real doorway)."""
DEFAULT_LOW_WALL_SHARE = 0.75
"""A wall lower than this share of the storey height is a deliberately low wall (parapet, counter wall): no top gap."""
DEFAULT_TOLERANCE_M = 0.01
DEFAULT_SLIT_M = 0.06
"""A crack narrower than this between two wall bodies (at least 3x as long as wide) is a gap even when both of its ends
open to the same space (a slit between two parallel pieces of one facade)."""
MIN_GAP_AREA_M2 = 0.0005
MIN_GAP_WIDTH_M = 0.004


@dataclass(frozen=True)
class WallGap:
    kind: str  # plan | slit | top | base | opening_beyond_host | opening_at_junction
    x: float
    y: float
    size_m: float  # plan: gap width; top/base: height of the slot; opening: how far the void passes the wall end
    length_m: float  # plan: gap length along the slit; top/base: wall length; opening: opening width
    walls: tuple[str, ...]
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["walls"] = list(self.walls)
        for key in ("x", "y", "size_m", "length_m"):
            data[key] = round(float(data[key]), 3)
        return data


def _polygons(geometry: Any) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    return [g for g in getattr(geometry, "geoms", []) if isinstance(g, Polygon)]


def _components(geometry: Any) -> int:
    return len([p for p in _polygons(geometry) if p.area > 1e-6])


def _box_sides(polygon: Polygon) -> tuple[float, float]:
    rectangle = polygon.minimum_rotated_rectangle
    coords = np.asarray(getattr(rectangle, "exterior", rectangle).coords)
    if len(coords) < 4:
        return 0.0, 0.0
    sides = sorted(float(np.linalg.norm(coords[i + 1] - coords[i])) for i in range(2))
    return sides[0], sides[1]


def _scene_parts(scene: Any) -> tuple[list[Any], list[Any]]:
    from samcloud.bim.core.model.elements import WallElement, WallJoinElement

    walls = [e for e in scene.elements.values() if isinstance(e, WallElement)]
    joins = [e for e in scene.elements.values() if isinstance(e, WallJoinElement)]
    return walls, joins


def _footprints(geometries: dict[str, Any]) -> dict[str, Polygon]:
    footprints: dict[str, Polygon] = {}
    for key, geometry in geometries.items():
        try:
            polygon = Polygon(geometry.footprint).buffer(0)
        except (ValueError, TypeError):
            continue
        if not polygon.is_empty and polygon.area > 1e-8:
            footprints[key] = polygon if isinstance(polygon, Polygon) else max(_polygons(polygon), key=lambda p: p.area)
    return footprints


def _vertical_gaps(
    scene: Any, walls: list[Any], geometries: dict[str, Any], footprints: dict[str, Polygon],
    low_wall_share: float, tolerance_m: float, *, flat_only: bool = False,
) -> list[tuple[Any, WallGap]]:
    """Use the actual ceiling pieces beside each wall, including walls with only a default storey height."""
    ceilings = [
        (e.storey_id, Polygon(e.params.outline), float(e.params.elevation))
        for e in scene.elements.values()
        if getattr(getattr(e, "kind", None), "value", "") == "ceiling" and getattr(e.params, "outline", None)
        and not (flat_only and (e.params.plane_normal is not None or e.params.sag))
    ]
    found = []
    for wall in walls:
        geometry = geometries.get(wall.id)
        footprint = footprints.get(wall.id)
        if geometry is None or footprint is None:
            continue
        storey = scene.storeys.get(wall.storey_id)
        base_z, top_z = float(geometry.base_z), float(geometry.top_z)
        floor_z = float(storey.elevation) if storey is not None else base_z
        centre = footprint.representative_point()
        names = (str(wall.name or wall.id),)
        if base_z > floor_z + tolerance_m:
            found.append((wall, WallGap("base", centre.x, centre.y, base_z - floor_z, float(geometry.length), names,
                                        f"wall starts {base_z - floor_z:.2f} m above the floor")))
        if wall.params.follows_ceiling or float(geometry.height) < low_wall_share * float(getattr(storey, "height", 0.0) or 0.0):
            continue  # ends at the ceiling anyway, or a deliberately low wall
        probe = footprint.buffer(0.05)
        required = max((
            elevation for storey_id, outline, elevation in ceilings
            if storey_id == wall.storey_id and outline.is_valid and outline.intersects(probe)
            and outline.intersection(probe).area > 1e-4
        ), default=top_z)
        if required > top_z + tolerance_m:
            found.append((wall, WallGap("top", centre.x, centre.y, required - top_z, float(geometry.length), names,
                                        f"wall head {required - top_z:.2f} m below the ceiling next to it")))
    return found


def close_vertical_gaps(
    scene: Any, *, low_wall_share: float = DEFAULT_LOW_WALL_SHARE, tolerance_m: float = DEFAULT_TOLERANCE_M,
) -> list[dict[str, Any]]:
    """Extend walls to their floor and adjacent flat ceiling before computing final scene geometry.

    Return the corrected gaps. Lowering a wall base must preserve the absolute elevations of its openings.
    Uses ``flat_only=True``: walls next to sloped or sagging ceilings are skipped and keep their height.
    """
    from samcloud.bim.core.geometry.walls import compute_wall_geometries

    walls, joins = _scene_parts(scene)
    if not walls:
        return []
    elevations = {key: float(item.elevation) for key, item in scene.storeys.items()}
    geometries, _ = compute_wall_geometries(walls, joins, elevations)
    gaps = _vertical_gaps(scene, walls, geometries, _footprints(geometries), low_wall_share, tolerance_m, flat_only=True)
    for wall, gap in gaps:
        if gap.kind == "base":
            for element in scene.elements.values():
                if getattr(getattr(element, "kind", None), "value", "") == "opening" and element.params.host_wall_id == wall.id:
                    element.params.sill_height += gap.size_m
            wall.params.base_offset = 0.0
        wall.params.height += gap.size_m
    return [gap.as_dict() for _, gap in gaps]


def wall_gaps(
    scene: Any,
    *,
    closing_m: float = DEFAULT_CLOSING_M,
    low_wall_share: float = DEFAULT_LOW_WALL_SHARE,
    tolerance_m: float = DEFAULT_TOLERANCE_M,
    slit_m: float = DEFAULT_SLIT_M,
    geometries: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gaps of the wall shell of ``scene`` (see the module doc): ``{"gaps": [...], "count", "max_gap_m", "walls"}``."""
    from samcloud.bim.core.geometry.walls import compute_wall_geometries

    walls, joins = _scene_parts(scene)
    if not walls:
        return {"gaps": [], "count": 0, "max_gap_m": 0.0, "walls": 0, "by_kind": {}}
    elevations = {key: float(item.elevation) for key, item in scene.storeys.items()}
    if geometries is None:
        geometries, _ = compute_wall_geometries(walls, joins, elevations)
    names = {wall.id: str(wall.name or wall.id) for wall in walls}
    footprints = _footprints(geometries)
    gaps: list[WallGap] = []

    # --- plan: slits / notches that connect two spaces -------------------------------------------------------------
    if footprints:
        # seams between bodies that meet (join cuts) may leave hairline slivers: close them first (0.2 mm)
        union = unary_union(list(footprints.values())).buffer(2e-4, join_style=2)
        r = float(closing_m)
        closed = union.buffer(r, join_style=2, mitre_limit=5.0).buffer(-r, join_style=2, mitre_limit=5.0)
        pieces = [
            p
            for p in _polygons(closed.difference(union).buffer(-5e-4, join_style=2).buffer(5e-4, join_style=2))
            if p.area >= MIN_GAP_AREA_M2 and _box_sides(p)[0] >= MIN_GAP_WIDTH_M
        ]
        if pieces:
            x0, y0, x1, y1 = union.bounds
            frame = box(x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0)
            free = frame.difference(union)
            free_closed = free.difference(unary_union([p.buffer(1e-3, join_style=2) for p in pieces]))
            base = _components(free_closed)
            for piece in pieces:
                width, length = _box_sides(piece)
                # The piece is a hole when it joins two parts of the free space that are separate without it; a narrow
                # long slit between two bodies (open at both ends to the same space) is a crack in the shell as well.
                connects = _components(free_closed.union(piece.buffer(2e-3, join_style=2))) < base
                slit = width <= slit_m and length >= 3.0 * width
                if not connects and not slit:
                    continue
                point = piece.representative_point()
                near = sorted(footprints, key=lambda k: footprints[k].distance(piece))
                touching_keys = [k for k in near if footprints[k].distance(piece) < 0.01][:4]
                touching = tuple(names[k] for k in touching_keys)
                # gap size = the clear distance between the bodies it separates (the piece's other side is the wall depth)
                distances = [
                    footprints[a].distance(footprints[b])
                    for i, a in enumerate(touching_keys)
                    for b in touching_keys[i + 1 :]
                    if footprints[a].distance(footprints[b]) > 1e-4
                ]
                size = min(distances) if distances else width
                gaps.append(
                    WallGap("plan" if connects else "slit", point.x, point.y, size, length, touching,
                            f"{'gap' if connects else 'slit'} {width:.3f} x {length:.2f} m")
                )

    # --- top / base: walls from the floor to the ceiling next to them ----------------------------------------------
    gaps.extend(gap for _, gap in _vertical_gaps(scene, walls, geometries, footprints, low_wall_share, tolerance_m))

    # --- openings past the end of their host -------------------------------------------------------------------------
    window_openings = {
        e.params.opening_id
        for e in scene.elements.values()
        if getattr(getattr(e, "kind", None), "value", "") == "window"
    }
    for element in scene.elements.values():
        if getattr(getattr(element, "kind", None), "value", "") != "opening":
            continue
        params = element.params
        geometry = geometries.get(params.host_wall_id)
        if geometry is None:
            continue
        lo = float(params.position_along_axis) - float(params.width) / 2.0
        hi = float(params.position_along_axis) + float(params.width) / 2.0
        beyond = max(float(geometry.s_start) - lo, hi - float(geometry.s_end), 0.0)
        origin = np.asarray(geometry.param_start, dtype=float)
        direction = np.asarray(geometry.direction, dtype=float)
        normal = np.asarray(geometry.normal, dtype=float)
        host_name = names.get(params.host_wall_id, params.host_wall_id)
        if beyond > tolerance_m:
            point = origin + direction * ((lo + hi) / 2.0)
            gaps.append(
                WallGap("opening_beyond_host", float(point[0]), float(point[1]), beyond, float(params.width),
                        (host_name, str(element.tag or element.id)),
                        f"opening {element.tag} reaches {beyond:.2f} m past its wall")
            )
        # A wall abutting the host inside a door / passage span stands free in the void: the strip beside it is a hole
        # (a partition may meet a window at a mullion).
        for other in walls if element.id not in window_openings else ():
            if other.id == params.host_wall_id:
                continue
            a = np.asarray(other.params.start, dtype=float)
            b = np.asarray(other.params.end, dtype=float)
            axis = b - a
            if float(np.linalg.norm(axis)) < 1e-6:
                continue
            axis = axis / float(np.linalg.norm(axis))
            if abs(float(np.dot(axis, direction))) > np.cos(np.radians(20.0)):
                continue  # in line with the host: no junction
            reach = (float(geometry.thickness) + float(other.params.thickness)) / 2.0 + 0.02
            for end in (a, b):
                rel = end - origin
                if abs(float(np.dot(rel, normal))) > reach:
                    continue
                s = float(np.dot(rel, direction))
                half = float(other.params.thickness) / 2.0
                if lo + 0.02 < s - half and s + half < hi - 0.02:
                    side = min(s - half - lo, hi - s - half)
                    point = origin + direction * s
                    gaps.append(
                        WallGap("opening_at_junction", float(point[0]), float(point[1]), side, float(params.width),
                                (host_name, names.get(other.id, other.id), str(element.tag or element.id)),
                                f"wall {names.get(other.id, other.id)} ends inside opening {element.tag}: "
                                f"{side:.2f} m strip beside it open")
                    )

    by_kind: dict[str, int] = {}
    for gap in gaps:
        by_kind[gap.kind] = by_kind.get(gap.kind, 0) + 1
    return {
        "gaps": [gap.as_dict() for gap in gaps],
        "count": len(gaps),
        "max_gap_m": round(max((gap.size_m for gap in gaps), default=0.0), 3),
        "walls": len(walls),
        "by_kind": by_kind,
    }


__all__ = ["DEFAULT_CLOSING_M", "DEFAULT_LOW_WALL_SHARE", "WallGap", "close_vertical_gaps", "wall_gaps"]
