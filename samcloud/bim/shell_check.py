# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Findings on the closed shell of a model: walls through a stair, holes in ceilings, open facades, parts in the air.

Works on the derived geometry of a scene (one storey or the whole building), so it judges what the IFC shows.  Metres."""

from __future__ import annotations

from itertools import product
import logging
from typing import Any

import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon

from samcloud.bim.core.geometry._math import Vec2
from samcloud.bim.core.geometry.roof import TopFace

STAIR_INSET_M = 0.10  # a wall beside the flight may touch it
MIN_IN_STAIR_M2 = 0.02
EDGE_M = 0.25  # plaster, a stringer or a pillar over the ends of the treads: the wall touches the flight ...
PASS_M = 0.55  # ... as long as a person gets past it
ABOVE_TREADS_M = 0.10
HEAD_ROOM_M = 1.9  # a wall whose foot is this high above the treads is over the head of whoever climbs them
END_STEPS = 3  # treads at either end of a flight from which a person has to get onto the floor ...
APPROACH_M = 0.8  # ... within this distance of the last one ...
AWAY_M = 0.2  # ... clear of the flight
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


def _flights(geometry: Any) -> list[tuple[str, str | None, Polygon, list[tuple[Polygon, tuple[float, float, float]]], tuple[float, float]]]:
    """Key, storey, footprint, plane of the treads (region by region: a curved or winding flight step by step) and the levels every flight joins."""
    found = []
    for key, stair in geometry.stairs.items():
        (dx, dy), (nx, ny), half = stair.direction, stair.normal, stair.width / 2
        for flight in stair.flights:
            if getattr(flight, "treads", ()):
                steps = [(Polygon(tread.outline).buffer(0), (0.0, 0.0, tread.top_z)) for tread in flight.treads]
                found.append((key, stair.storey_id, _union([step.buffer(0.005, join_style=2) for step, _ in steps]), steps, (flight.origin[2], flight.top_z)))
                continue
            x, y, z = flight.origin
            run = max(flight.tread_count, 1) * flight.tread_length
            slope = flight.riser_height / max(flight.tread_length, 1e-6)
            def part(first: float, last: float) -> Polygon:
                return Polygon([(x + dx * s + nx * t, y + dy * s + ny * t) for s, t in ((first, -half), (last, -half), (last, half), (first, half))])

            plane, count = (slope * dx, slope * dy, z - slope * (x * dx + y * dy)), max(flight.tread_count, 1)
            found.append((key, stair.storey_id, part(0.0, run), [(part(run * k / count, run * (k + 1) / count), plane) for k in range(count)], (z, flight.top_z)))
    return found


def _beside(outline: Polygon, steps: list[Polygon], walls: Any) -> bool:
    """Whether ``walls`` (all that stand on the flight) cover no more than ``EDGE_M`` of its edge and leave a way of ``PASS_M`` over all steps."""
    if not outline.exterior.buffer(EDGE_M).covers(walls):
        return False
    way = _polygons(outline.difference(walls.buffer(1e-3)).buffer(-PASS_M / 2))
    return any(all(part.distance(step) <= PASS_M / 2 + 0.02 for step in steps) for part in way)


def _standing(geometry: Any, walls: list[Any], level: float, near: Polygon) -> dict[str, Any]:
    """What walls within ``near`` cover between the feet and the head of a person on ``level``, their doors and passages left out."""
    from samcloud.bim.core.geometry.roof import _above

    result = {}
    for key, _, bottom, faces in walls:
        if bottom >= level + HEAD_ROOM_M or not any(face.intersects(near) for face, _ in faces):
            continue
        high = [part for face, (a, b, c) in faces for piece in _polygons(face.intersection(near)) for part in _above(piece, (a, b, c - level), ABOVE_TREADS_M)]
        doors = [shapely.MultiPoint([corner[:2] for corner in opening.corners]).convex_hull.buffer(0.02, join_style=2) for opening in geometry.openings.values()
                 if opening.host_wall_id == key and opening.z_min <= level + ABOVE_TREADS_M and opening.z_max >= level + HEAD_ROOM_M]
        body = _union(high).difference(_union(doors)) if high and doors else _union(high) if high else Polygon()
        if not body.is_empty:
            result[key] = body
    return result


def _clear_width(outline: Polygon, treads: list[Polygon], walls: list[Any], wanted: float, flights: Any) -> float | None:
    """Width of the way between ``treads`` (from the end of the flight inwards) and the floor around it, None when it is ``wanted``."""
    # shortcut: only walls close the way, railings and missing floor do not, when stairs ending in the void have to be found as well
    if not walls:
        return None
    on = _union([step.buffer(0.005, join_style=2) for step in treads])
    around, away, closed = _union([on, treads[0].buffer(APPROACH_M).difference(_union([outline, flights]))]), outline.buffer(AWAY_M), _union(walls)
    clear = 0.0
    for width in (*(0.05 * k for k in range(1, int(wanted / 0.05) + 1)), wanted):
        middles = _polygons(around.difference(closed.buffer(width / 2)))  # where a person of this width can stand
        if not any(part.intersects(on) and part.difference(away).area > 1e-3 for part in middles):
            return round(clear, 2)
        clear = width
    return None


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
    (at the side of the flight, with a way left: a contact, no error) | ``stair_blocked`` (walls leave no way onto the first or off
    the last tread; ``element`` is the one straight ahead, ``size`` the width left) | ``ceiling_hole`` | ``open_edge`` | ``in_the_air``."""
    from samcloud.bim.core.geometry.roof import _above

    def name(key: str) -> str:
        element = scene.elements.get(key)
        return str(getattr(element, "tag", "") or getattr(element, "name", "") or key)

    walls, flights, findings = _walls(geometry), _flights(geometry), []
    storeys = {key: str(storey.name) for key, storey in scene.storeys.items()}
    for index, (stair, storey, outline, steps, levels) in enumerate(flights):
        core = outline.buffer(-STAIR_INSET_M, join_style=2)
        inside = []
        for key, _, bottom, faces in walls:
            if not any(face.intersects(core) for face, _ in faces):
                continue
            parts: list[Any] = []
            for (step, treads), (face, plane) in product(steps, faces):
                rise = (plane[0] - treads[0], plane[1] - treads[1], plane[2] - treads[2])
                # the part of the wall that reaches above the treads and starts below the head room of the flight
                low = (treads[0], treads[1], treads[2] + HEAD_ROOM_M - bottom)
                parts += [part for piece in _polygons(face.intersection(core).intersection(step)) for higher in _above(piece, rise, ABOVE_TREADS_M) for part in _above(higher, low, 0.0)]
            if parts:
                inside.append((key, _union(parts), _place(core.intersection(_union([face for face, _ in faces])))))
        treads_only = [step for step, _ in steps]
        # all of them together: two walls that each leave a way may close it
        kind = "wall_beside_stair" if inside and _beside(outline, treads_only, _union([body for _, body, _ in inside])) else "wall_in_stair"
        where = {"stair": name(stair), "storey": storeys.get(storey or "", "")}
        findings += [{"kind": kind, "element": name(key), **where, "at": at, "size": round(body.area, 3)} for key, body, at in inside if body.area > MIN_IN_STAIR_M2]
        width = geometry.stairs[stair].width
        for end, level in (("foot", levels[0]), ("head", levels[1])):
            treads = treads_only[:END_STEPS] if end == "foot" else treads_only[-END_STEPS:][::-1]
            standing = _standing(geometry, walls, level, treads[0].buffer(APPROACH_M + PASS_M))
            # nobody steps on or off over the side of the next flight; its treads over the head or as far below the floor do not matter,
            # and flights in one well do not end on one line
            others = _union([step.buffer(0.005, join_style=2) for number, (_, _, _, other, (low, high)) in enumerate(flights) if number != index and low < level + HEAD_ROOM_M and high > level - ABOVE_TREADS_M
                             for step, (a, b, c) in other if abs(a * step.centroid.x + b * step.centroid.y + c - level) < HEAD_ROOM_M]).buffer(-AWAY_M / 2, join_style=2)
            clear = _clear_width(outline, treads, list(standing.values()), min(PASS_M, 0.8 * width), others)
            if clear is not None:  # named after the wall straight ahead, else the nearest one
                (x0, y0), (x1, y1) = ((step.centroid.x, step.centroid.y) for step in (treads[min(1, len(treads) - 1)], treads[0]))
                ahead = _union([translate(treads[0], (x1 - x0) * k, (y1 - y0) * k) for k in (0.5, 1.0, 1.5)]).difference(outline)
                nearest = min(standing, key=lambda key: (-round(standing[key].intersection(ahead).area, 3), standing[key].distance(treads[0]), key))
                findings.append({"kind": "stair_blocked", "element": name(nearest), **where, "end": end, "at": _place(treads[0]), "size": clear})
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
    kinds = ("wall_in_stair", "stair_blocked", "ceiling_hole", "open_edge", "in_the_air")
    return {kind: sum(item["kind"] == kind for item in findings) for kind in kinds}
