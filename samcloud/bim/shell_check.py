# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Findings on the closed shell of a model: walls through a stair, holes in ceilings, open facades, parts in the air.

Works on the derived geometry of a scene (one storey or the whole building), so it judges what the IFC shows.  Metres."""

from __future__ import annotations

from itertools import product
import logging
import math
from typing import Any

import shapely
from shapely.geometry import LineString, Polygon

from samcloud.bim.core.geometry._math import Vec2
from samcloud.bim.core.geometry.roof import TopFace

STAIR_INSET_M = 0.10  # a wall beside the flight may touch it
MIN_IN_STAIR_M2 = 0.02
EDGE_M = 0.25  # plaster, a stringer or a pillar over the ends of the treads: the wall touches the flight ...
PASS_M = 0.55  # ... as long as a person gets past it
ALONG = 0.8  # cosine between a wall and the way
ABOVE_TREADS_M = 0.10
MIN_HOLE_M2 = 0.05
MIN_HOLE_WIDTH_M = 0.05
MIN_GAP_M = 0.15  # length of an open edge
REACH_M = 0.15  # a wall this close to the edge of a room closes it
IN_AIR_M = 0.10


def _union(parts: list[Any]) -> Any:
    return shapely.union_all([part.buffer(0) for part in parts], grid_size=1e-5)  # cut faces of neighbours miss each other by rounding


def _polygons(geometry: Any) -> list[Polygon]:
    return [part for part in getattr(geometry, "geoms", [geometry]) if isinstance(part, Polygon) and not part.is_empty]


def _place(polygon: Any) -> list[float]:
    point = polygon.representative_point()
    return [round(float(point.x), 2), round(float(point.y), 2)]


def _absolute(face: TopFace, origin: Vec2) -> tuple[Polygon, tuple[float, float, float]]:
    from shapely.affinity import translate

    a, b, c = face.plane
    return translate(face.outline, *origin), (a, b, c - a * origin[0] - b * origin[1])


def _walls(geometry: Any) -> list[tuple[str, str | None, float, list[tuple[Polygon, tuple[float, float, float]]]]]:
    """Key, storey, base and top faces (outline, plane) of every wall with a body."""
    found = []
    for key, wall in geometry.walls.items():
        if wall.length <= 0.0:
            continue
        faces = [_absolute(face, geometry.origin) for face in wall.top_faces] or [(Polygon(wall.footprint).buffer(0), (0.0, 0.0, wall.top_z))]
        found.append((key, wall.storey_id, wall.base_z, faces))
    return found


def _flights(geometry: Any) -> list[tuple[str, str | None, Polygon, list[tuple[Polygon, tuple[float, float, float]]], float]]:
    """Key, storey, footprint, plane of the treads (region by region: a curved or winding flight step by step) and base of every flight."""
    found = []
    for key, stair in geometry.stairs.items():
        (dx, dy), (nx, ny), half = stair.direction, stair.normal, stair.width / 2
        for flight in stair.flights:
            if getattr(flight, "treads", ()):
                steps = [(Polygon(tread.outline).buffer(0), (0.0, 0.0, tread.top_z)) for tread in flight.treads]
                found.append((key, stair.storey_id, _union([step.buffer(0.005, join_style=2) for step, _ in steps]), steps, flight.origin[2]))
                continue
            x, y, z = flight.origin
            run = max(flight.tread_count, 1) * flight.tread_length
            slope = flight.riser_height / max(flight.tread_length, 1e-6)
            def part(first: float, last: float) -> Polygon:
                return Polygon([(x + dx * s + nx * t, y + dy * s + ny * t) for s, t in ((first, -half), (last, -half), (last, half), (first, half))])

            plane, count = (slope * dx, slope * dy, z - slope * (x * dx + y * dy)), max(flight.tread_count, 1)
            found.append((key, stair.storey_id, part(0.0, run), [(part(run * k / count, run * (k + 1) / count), plane) for k in range(count)], z))
    return found


def _beside(outline: Polygon, steps: list[Polygon], wall: Any, above: bool = False) -> bool:
    """Whether ``wall`` stands at the side of the flight and leaves a way of ``PASS_M`` over all steps: it covers no more than
    ``EDGE_M`` of the edge, or it is a wall of the storey above (its foot is ``above`` the treads that end under it) and runs in
    the direction one walks there. Across the flight nothing deeper is a contact."""
    if not outline.exterior.buffer(EDGE_M).covers(wall):
        if not above:
            return False
        touched = [k for k, step in enumerate(steps) if step.intersection(wall).area > 1e-3]
        middles = shapely.get_coordinates([step.centroid for step in steps])
        corners = shapely.get_coordinates(wall.minimum_rotated_rectangle)
        sides = sorted((corners[1] - corners[0], corners[2] - corners[1]), key=lambda side: math.hypot(*side))
        if not touched or len(steps) < 2 or math.hypot(*sides[1]) < 1.5 * math.hypot(*sides[0]):
            return False
        first, last = (touched[0], touched[-1]) if len(touched) > 1 else (max(touched[0] - 1, 0), min(touched[0] + 1, len(steps) - 1))
        way = middles[last] - middles[first]
        if abs(float(way @ sides[1])) < ALONG * math.hypot(*way) * math.hypot(*sides[1]):
            return False
    way = _polygons(outline.difference(wall.buffer(1e-3)).buffer(-PASS_M / 2))
    return any(all(part.distance(step) <= PASS_M / 2 + 0.02 for step in steps) for part in way)


def shell_report(scene: Any, geometry: Any) -> dict[str, Any]:
    """Counts per kind and the findings; never raises: the check is evidence, the model stays valid without it."""
    try:
        findings = shell_findings(scene, geometry)
    except Exception as error:  # noqa: BLE001
        logging.getLogger(__name__).warning("shell check unavailable (%s: %s)", type(error).__name__, error)
        return {"error": f"{type(error).__name__}: {error}", "findings": []}
    return {**summary(findings), "findings": findings}


def shell_findings(scene: Any, geometry: Any) -> list[dict[str, Any]]:
    """Every finding: ``{"kind", "element", "storey", "at", "size", ...}``; kinds ``wall_in_stair`` | ``wall_beside_stair``
    (at the side of the flight, with a way left: a contact, no error) | ``ceiling_hole`` | ``open_edge``
    | ``in_the_air``."""
    from samcloud.bim.core.geometry.roof import _above

    def name(key: str) -> str:
        element = scene.elements.get(key)
        return str(getattr(element, "tag", "") or getattr(element, "name", "") or key)

    walls, flights, findings = _walls(geometry), _flights(geometry), []
    storeys = {key: str(storey.name) for key, storey in scene.storeys.items()}
    for stair, storey, outline, steps, base in flights:
        core = outline.buffer(-STAIR_INSET_M, join_style=2)
        for key, _, bottom, faces in walls:
            if not any(face.intersects(core) for face, _ in faces):
                continue
            parts: list[Any] = []
            for (step, treads), (face, plane) in product(steps, faces):
                rise = (plane[0] - treads[0], plane[1] - treads[1], plane[2] - treads[2])
                # the part of the wall that reaches above the treads and starts below the head room of the flight
                low = (treads[0], treads[1], treads[2] + 2.0 - bottom)
                parts += [part for piece in _polygons(face.intersection(core).intersection(step)) for higher in _above(piece, rise, ABOVE_TREADS_M) for part in _above(higher, low, 0.0)]
            area = sum(part.area for part in parts)
            if area > MIN_IN_STAIR_M2:
                body = _union(parts)
                above = all(bottom >= treads[0] * step.centroid.x + treads[1] * step.centroid.y + treads[2] for step, treads in steps if step.intersects(body))
                kind = "wall_beside_stair" if _beside(outline, [step for step, _ in steps], body, above) else "wall_in_stair"
                findings.append({"kind": kind, "element": name(key), "stair": name(stair), "storey": storeys.get(storey or "", ""),
                                 "at": _place(core.intersection(_union([face for face, _ in faces]))), "size": round(area, 3)})
    for storey_id, storey_name in storeys.items():
        rooms = [Polygon(space.exterior, space.holes).buffer(0) for space in geometry.spaces.values() if space.storey_id == storey_id]
        if not rooms:
            continue
        covers = [Polygon(ceiling.outline).buffer(0) for ceiling in geometry.ceilings.values() if ceiling.storey_id == storey_id]
        shafts = _union([outline.buffer(0.5, join_style=2) for *_, outline, _, _ in flights])
        floor = _union(rooms)
        if covers:  # the void over a hall or a stair is open on purpose
            voids = _polygons(floor.difference(_union(covers)))
            # a stairwell is open over the flights and as much again: landings and the well between them
            for part in [part for void in voids if void.area > 2 * void.intersection(shafts).area for part in _polygons(void.difference(shafts))]:
                core = part.buffer(-MIN_HOLE_WIDTH_M / 2, join_style=2)
                if part.area >= MIN_HOLE_M2 and not core.is_empty:
                    findings.append({"kind": "ceiling_hole", "element": "", "storey": storey_name, "at": _place(part), "size": round(part.area, 2)})
        bodies = [face for _, wall_storey, _, faces in walls if wall_storey == storey_id for face, _ in faces]
        bodies += [Polygon(ceiling.outline) for ceiling in geometry.ceilings.values() if ceiling.storey_id == storey_id and ceiling.rises_to is not None]
        bodies += [Polygon(outline).buffer(0) for ceiling in geometry.ceilings.values() if ceiling.storey_id == storey_id for outline, _plane in ceiling.upstands]
        bodies += [Polygon(ring) for ring in _columns(scene, storey_id)]
        closed = _union([body.buffer(REACH_M, join_style=2) for body in bodies]) if bodies else Polygon()
        roofs = _roof_on_floor(geometry, storey_id)
        # the shell goes around the stairwell as well: a flight beside the rooms belongs to the storey
        wells = [outline for _, stair_storey, outline, _, _ in flights if stair_storey == storey_id and outline.distance(floor) <= 2 * REACH_M]
        whole = _union([part.buffer(REACH_M, join_style=2) for part in [*rooms, *wells]]).buffer(-REACH_M, join_style=2)
        for part in _polygons(whole):
            rest = LineString(part.exterior.coords).difference(closed).difference(roofs)
            for edge in getattr(rest, "geoms", [rest]):
                if edge.length >= MIN_GAP_M:
                    middle = edge.interpolate(0.5, normalized=True)
                    findings.append({"kind": "open_edge", "element": "", "storey": storey_name, "at": [round(middle.x, 2), round(middle.y, 2)], "size": round(edge.length, 2)})
    slabs = [(Polygon(slab.outline).buffer(0), slab.top_z) for slab in geometry.slabs.values()]
    for key, storey_id, bottom, faces in walls:
        foot = _union([face for face, _ in faces])
        below = [top for outline, top in slabs if outline.intersects(foot)] + [scene.storeys[storey_id].elevation if storey_id in scene.storeys else bottom]
        lift = min((bottom - top for top in below if top <= bottom + 0.02), default=0.0)
        if lift > IN_AIR_M:
            findings.append({"kind": "in_the_air", "element": name(key), "storey": storeys.get(storey_id or "", ""), "at": _place(foot), "size": round(lift, 2)})
    return findings


def _columns(scene: Any, storey_id: str) -> list[list[Vec2]]:
    from samcloud.bim.core.model import ColumnElement

    rings = []
    for element in scene.elements.values():
        if isinstance(element, ColumnElement) and element.storey_id == storey_id:
            x, y = element.params.center
            half = float(max(element.params.width, getattr(element.params, "depth", None) or 0.0)) / 2
            rings.append([(x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)])
    return rings


def _roof_on_floor(geometry: Any, storey_id: str) -> Any:
    """Where a roof slope is this close to the floor no wall is needed."""
    from samcloud.bim.core.geometry.roof import ceiling_plane

    low = []
    for ceiling in geometry.ceilings.values():
        if ceiling.storey_id != storey_id or ceiling.plane_normal is None or ceiling.rises_to is not None:
            continue
        a, b, c = ceiling_plane(ceiling, (0.0, 0.0))
        floor = min((space.floor_z for space in geometry.spaces.values() if space.storey_id == storey_id), default=0.0)
        from samcloud.bim.core.geometry.roof import _above

        whole = Polygon(ceiling.outline).buffer(0)
        low += [part.buffer(REACH_M) for piece in _polygons(whole) for part in _above(piece, (-a, -b, floor + 0.4 - c), 0.0)]
    return _union(low) if low else Polygon()


def summary(findings: list[dict[str, Any]]) -> dict[str, int]:
    kinds = ("wall_in_stair", "ceiling_hole", "open_edge", "in_the_air")
    return {kind: sum(item["kind"] == kind for item in findings) for kind in kinds}
