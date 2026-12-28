# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""One plan for DXF, IFC, app and assistant: the plan model takes over what the exporter builds from it.

The IFC scene (:func:`samcloud.bim.scene_builder.build_scene`, also the source of the 2D DXF) has to adapt a measured plan
in places: two pieces measured of one wall become one body, a wall end that stops short of the next wall reaches it, an
opening moves out of a wall join, a room ends at the wall faces and falls into two where a wall runs through it.  Until
these values were written back there were two versions of a storey: the plan model and the exports.

:func:`as_built` builds the scene and writes the built values into a copy of the plan, until building it again changes
nothing.  Every plan piece keeps its id (stored edits refer to it): the pieces of one body lie on one axis with one
thickness.  A piece that no body carries (it lies inside another wall) leaves the plan, unless an opening names it.  The
values before stay in ``detected_*`` where the plan has such a field.  ``plan.source["as_built"]`` marks the result.

What the exporter cannot build (an opening without any wall near it) stays in the plan and is reported by
:mod:`samcloud.assistant.export_consistency` as before.
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from samcloud.bim.plan_model import SLIT_FILL, BuildingPlan, PlanOpening, PlanRoom, PlanWall, as_built_plan, load_plan_model, plan_model_path, save_plan_model

LOGGER = logging.getLogger(__name__)

VERSION = 1
ROUNDS = 4  # a value written back can move a neighbour once more; the plans measured so far were still after 2 or 3
SAME_M = 1e-3  # a smaller difference is no change
SAME_LINE_M = 0.01  # the parts of a wall split at a crossing lie on one line


def _merged_ids(wall: Any) -> list[str]:
    from samcloud.dxf.plan_sync import _members

    return _members(wall)


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    return vector / length if length > 0 else vector


def _change(rows: list[dict[str, Any]], element: str, what: str, before: Any, after: Any) -> None:
    rows.append({"element": element, "what": what, "from": before, "to": after})


def _set_axis(wall: PlanWall, p0: np.ndarray, p1: np.ndarray, thickness: float, upm: float) -> None:
    """New axis (metres) and thickness of a plan wall; its faces follow, the values as detected are kept once."""
    from samcloud.assistant.edits import _face_a_side, _rebuild_faces

    side = _face_a_side(wall)
    if wall.detected_centreline is None:
        wall.detected_centreline = [list(map(float, point)) for point in wall.centreline]
        wall.detected_thickness_m = float(wall.thickness_m)
    wall.centreline = [[float(p[0] * upm), float(p[1] * upm)] for p in (p0, p1)]
    wall.thickness_m = float(thickness)
    direction = _unit(p1 - p0)
    normal = np.array([-direction[1], direction[0]])
    _rebuild_faces(wall, upm, normal if float(normal @ side) >= 0.0 else -normal)


def _carrier(parts: list[Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """(start, end, thickness) of the body a plan piece belongs to: one scene wall, or the two halves of a split one."""
    main = max(parts, key=lambda e: math.dist(e.params.start, e.params.end))
    start, end = np.asarray(main.params.start, float), np.asarray(main.params.end, float)
    axis = _unit(end - start)
    normal = np.array([-axis[1], axis[0]])
    lo, hi = 0.0, float(np.linalg.norm(end - start))
    for part in parts:
        points = [np.asarray(part.params.start, float), np.asarray(part.params.end, float)]
        if part is main or max(abs(float((p - start) @ normal)) for p in points) > SAME_LINE_M:
            continue
        along = [float((p - start) @ axis) for p in points]
        lo, hi = min(lo, *along), max(hi, *along)
    return start + axis * lo, start + axis * hi, float(main.params.thickness)


def _walls(plan: BuildingPlan, scene: Any, upm: float, rows: list[dict[str, Any]]) -> None:
    built = [e for e in scene.elements.values() if e.kind.value == "wall"]
    own = {str(tag) for tag in scene.derived["samcloud_build"].get("facade_slits_closed") or []}
    carriers: dict[str, list[Any]] = {}
    for element in built:
        if str(element.tag) not in own:
            for member in _merged_ids(element):
                carriers.setdefault(member, []).append(element)
    plan_ids = {wall.id for wall in plan.walls}
    for member in [key for key in carriers if key not in plan_ids]:  # W021a / W021b: the halves of a wall split at a crossing
        if member[:-1] in plan_ids:
            carriers.setdefault(member[:-1], []).extend(carriers[member])
        elif member.rstrip("ab") in plan_ids:
            carriers.setdefault(member.rstrip("ab"), []).extend(carriers[member])
    groups: dict[tuple[str, ...], list[tuple[PlanWall, float, float, bool]]] = {}
    bodies: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray, float]] = {}
    for wall in plan.walls:
        parts = carriers.get(wall.id)
        if not parts or wall.evidence == SLIT_FILL:
            continue
        key = tuple(sorted({str(e.id) for e in parts}))
        if key not in bodies:
            bodies[key] = _carrier(parts)
        start, end, _thickness = bodies[key]
        axis, length = _unit(end - start), float(np.linalg.norm(end - start))
        ends = [float((np.asarray(p, float)[:2] / upm - start) @ axis) for p in (wall.centreline[0], wall.centreline[-1])]
        lo, hi = (min(max(value, 0.0), length) for value in sorted(ends))
        groups.setdefault(key, []).append((wall, lo, hi, ends[0] > ends[1]))
    for key, pieces in groups.items():
        start, end, thickness = bodies[key]
        axis, length = _unit(end - start), float(np.linalg.norm(end - start))
        first = min(range(len(pieces)), key=lambda i: pieces[i][1])  # the outermost pieces reach the ends of the body
        last = max(range(len(pieces)), key=lambda i: pieces[i][2])
        for index, (wall, lo, hi, backwards) in enumerate(pieces):
            lo, hi = 0.0 if index == first else lo, length if index == last else hi
            if hi - lo < SAME_M:
                continue
            ends = [start + axis * lo, start + axis * hi]
            if backwards:
                ends.reverse()
            before = [np.asarray(p, float)[:2] / upm for p in (wall.centreline[0], wall.centreline[-1])]
            moved = max(float(np.linalg.norm(a - b)) for a, b in zip(before, ends))
            if moved > SAME_M:
                _change(rows, wall.id, "axis", [p.round(3).tolist() for p in before], [p.round(3).tolist() for p in ends])
            if abs(float(wall.thickness_m) - thickness) > SAME_M:
                _change(rows, wall.id, "thickness", round(float(wall.thickness_m), 3), round(thickness, 3))
            elif moved <= SAME_M:
                continue
            _set_axis(wall, ends[0], ends[1], thickness, upm)
    hosts = {opening.host_wall_id for opening in plan.openings}
    kept = []
    for wall in plan.walls:
        if wall.evidence == SLIT_FILL:
            continue
        if wall.id not in carriers and wall.id not in hosts:
            _change(rows, wall.id, "removed", True, False)  # inside another wall, or shorter than the joins at its ends
            continue
        kept.append(wall)
    fills = {wall.id: wall for wall in plan.walls if wall.evidence == SLIT_FILL}
    for element in built:
        if str(element.tag) not in own:
            continue
        p0, p1 = np.asarray(element.params.start, float), np.asarray(element.params.end, float)
        old = fills.pop(str(element.tag), None)
        fill = PlanWall(id=str(element.tag), centreline=[(p0 * upm).tolist(), (p1 * upm).tolist()], thickness_m=float(element.params.thickness),
                        kind=str(element.params.function.value), evidence=SLIT_FILL, height_m=float(element.params.height), height_source="points")
        kept.append(fill)
        if old is None:
            _change(rows, fill.id, "added", False, True)
    for name in fills:
        _change(rows, name, "removed", True, False)
    plan.walls = kept


def _openings(plan: BuildingPlan, scene: Any, upm: float, rows: list[dict[str, Any]]) -> None:
    built = {str(e.tag): e for e in scene.elements.values() if e.kind.value == "opening"}
    for opening in plan.openings:
        element = built.get(opening.id)
        host = None if element is None else scene.elements.get(element.params.host_wall_id)
        if host is None:
            continue
        start, end = np.asarray(host.params.start, float), np.asarray(host.params.end, float)
        axis = _unit(end - start)
        centre = start + axis * float(element.params.position_along_axis)
        before = np.asarray(opening.center, float)[:2] / upm
        old_axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        if float(axis @ old_axis) < 0.0:
            axis = -axis
        width = float(element.params.width)
        if float(np.linalg.norm(centre - before)) > SAME_M:
            _change(rows, opening.id, "position", before.round(3).tolist(), centre.round(3).tolist())
            if opening.detected_center is None:
                opening.detected_center = [float(v) for v in opening.center]
                opening.detected_thickness_m = float(opening.wall_thickness_m)
            if opening.mullion_u:
                left = float((centre - before) @ axis) - (width - float(opening.width_m)) / 2.0  # how far the left edge moved
                opening.mullion_u = [u - left for u in opening.mullion_u if 0.0 < u - left < width]
            opening.center = [float(centre[0] * upm), float(centre[1] * upm)]
        if abs(width - float(opening.width_m)) > SAME_M:
            _change(rows, opening.id, "width", round(float(opening.width_m), 3), round(width, 3))
            opening.width_m = width
        if math.degrees(math.acos(min(1.0, abs(float(axis @ old_axis))))) > 0.05:
            opening.axis_angle = math.atan2(float(axis[1]), float(axis[0]))
        opening.wall_thickness_m = float(host.params.thickness)
        _host(plan, opening, _merged_ids(host), centre, upm)
        if opening.kind != "passage":  # a passage is open up to the ceiling, its head is no size of the plan
            sill, head = float(element.params.sill_height), float(element.params.sill_height + element.params.height)
            for name, value in (("sill_m", sill), ("head_m", head)):
                if abs(value - float(getattr(opening, name))) > SAME_M:
                    _change(rows, opening.id, name[:-2], round(float(getattr(opening, name)), 3), round(value, 3))
                    setattr(opening, name, value)


def _host(plan: BuildingPlan, opening: PlanOpening, members: list[str], centre: np.ndarray, upm: float) -> None:
    """The plan piece of the host body the opening sits in: its own host when the opening lies in it, else the one that does."""
    names = {name for member in members for name in (member, member[:-1] if member[-1:] in "ab" else member)}
    pieces = [wall for wall in plan.walls if wall.id in names and wall.evidence != SLIT_FILL]
    if not pieces:
        return

    def beyond(wall: PlanWall) -> float:
        p0, p1 = (np.asarray(p, float)[:2] / upm for p in (wall.centreline[0], wall.centreline[-1]))
        along = float((centre - p0) @ _unit(p1 - p0))
        return max(-along, along - float(np.linalg.norm(p1 - p0)), 0.0)

    best = min(pieces, key=lambda wall: (beyond(wall), wall.id))
    own = next((wall for wall in pieces if wall.id == opening.host_wall_id), None)
    if own is None or beyond(own) > beyond(best) + SAME_LINE_M:
        opening.host_wall_id = best.id


def _rooms(plan: BuildingPlan, scene: Any, upm: float, rows: list[dict[str, Any]]) -> None:
    spaces = {str(e.tag): e for e in scene.elements.values() if e.kind.value == "space"}
    known = {room.id for room in plan.rooms}
    rooms: list[PlanRoom] = []
    for room in plan.rooms:
        rooms.append(room)
        tags = [room.id, *sorted((tag for tag in spaces if tag.startswith(f"{room.id}.") and tag not in known), key=lambda tag: int(tag.rsplit(".", 1)[-1]))]
        for index, tag in enumerate(tags):
            space = spaces.get(tag)
            if space is None:
                continue
            shape = Polygon(space.params.outline, [ring for ring in space.params.holes or [] if len(ring) >= 3])
            target = room
            if index:  # a wall runs through the plan room: its other part is a room of its own, here as in the exports
                target = copy.deepcopy(room)
                target.id = _free_room_id({*known, *(r.id for r in rooms)})
                rooms.append(target)
                _change(rows, target.id, "added", False, f"part of {room.id}")
            else:
                old = Polygon(np.asarray(room.polygon["exterior"], float) / upm, [np.asarray(h, float) / upm for h in room.polygon.get("holes") or [] if len(h) >= 3])
                if len(tags) == 1 and abs(old.area - shape.area) <= 1e-3 and old.is_valid and old.symmetric_difference(shape).area <= 1e-3 * max(1.0, old.length):
                    continue
                _change(rows, room.id, "outline", round(old.area, 3), round(shape.area, 3))
            _set_room(target, shape, upm)
    plan.rooms = rooms


def _free_room_id(taken: set[str]) -> str:
    number = max((int(name[1:]) for name in taken if name[:1] == "R" and name[1:].isdigit()), default=0) + 1
    return f"R{number:03d}"


def _set_room(room: PlanRoom, shape: Polygon, upm: float) -> None:
    room.polygon = {"exterior": [[float(x * upm), float(y * upm)] for x, y in list(shape.exterior.coords)[:-1]],
                    "holes": [[[float(x * upm), float(y * upm)] for x, y in list(ring.coords)[:-1]] for ring in shape.interiors]}
    room.area_m2 = float(shape.area)
    label = np.asarray(room.label_point, float)[:2] / upm
    if not shape.contains(Point(*label)):
        point = shape.representative_point()
        room.label_point = [float(point.x * upm), float(point.y * upm)]


def _furniture_tops(plan: BuildingPlan, scene: Any, upm: float, rows: list[dict[str, Any]]) -> None:
    """An object measured higher than the ceiling above it ends there in the exports, so in the plan too."""
    floor = float(plan.floor_z) / upm
    built = {str(e.tag): e for e in scene.elements.values() if e.kind.value == "furniture"}
    for item in plan.furniture:
        element = built.get(item.id)
        top = None if element is None else getattr(element.params, "z_top", None)
        if top is None or item.z_max is None or float(item.z_max) / upm - float(top) <= SAME_M:
            continue
        if item.z_min is not None and float(top) <= float(item.z_min) / upm:
            continue
        _change(rows, item.id, "top", round(float(item.z_max) / upm - floor, 3), round(float(top) - floor, 3))
        item.z_max = float(top) * upm


def _wall_bodies(plan: BuildingPlan, scene: Any, upm: float) -> None:
    """The closed wall outlines of the plan from the built walls, and which one each piece belongs to."""
    if not plan.wall_bodies:
        return
    from samcloud.assistant.edits import wall_band
    from samcloud.bim.scene_builder import _polygons, _valid_footprint
    from samcloud.dxf.plan_sync import _wall_geometries

    shapes = [shape for shape in (_valid_footprint(g.footprint) for g in _wall_geometries(scene).values()) if shape is not None]
    if not shapes:
        return
    bodies = [body for body in _polygons(unary_union(shapes).buffer(1e-6).buffer(-1e-6)) if body.area > 1e-4]

    def ring(line: Any) -> list[list[float]]:
        return [[float(x * upm), float(y * upm)] for x, y in list(line.coords)[:-1]]

    plan.wall_bodies = [{"exterior": ring(body.exterior), "holes": [ring(hole) for hole in body.interiors]} for body in bodies]
    local = [Polygon(body["exterior"], body["holes"]).buffer(0) for body in plan.wall_bodies]
    for wall in plan.walls:
        band = wall_band(wall, upm)
        shares = [float(band.intersection(body).area) for body in local]
        wall.body_id = int(np.argmax(shares)) if shares and max(shares) > 0.0 else None


def as_built(plan: BuildingPlan, *, edits: list[str] | None = None) -> tuple[BuildingPlan, list[dict[str, Any]]]:
    """(copy of ``plan`` with the values the exporter builds, [{"element", "what", "from", "to"}]).

    ``edits``: ids of the assistant's edits ``plan`` holds, stored in the mark (:mod:`samcloud.assistant.history` knows by
    them that a plan is its own and not a new one of the pipeline)."""
    from samcloud.bim.scene_builder import build_scene

    settled = copy.deepcopy(plan)
    upm = float(settled.units_per_metre or 1.0)
    changes: list[dict[str, Any]] = []
    for _round in range(ROUNDS):
        rows: list[dict[str, Any]] = []
        scene = build_scene(settled)
        _walls(settled, scene, upm, rows)
        _openings(settled, scene, upm, rows)
        _rooms(settled, scene, upm, rows)
        _furniture_tops(settled, scene, upm, rows)
        settled.source = {**(settled.source or {}), "as_built": {"version": VERSION, **({} if edits is None else {"edits": list(edits)})}}
        if rows:
            _wall_bodies(settled, scene, upm)
        changes += rows
        if not rows:
            break
    return settled, changes


def not_built(before: BuildingPlan, wanted: BuildingPlan, built: BuildingPlan, ids: set[str], tol_m: float = 0.02) -> list[dict[str, Any]]:
    """What an edit (``before`` -> ``wanted``, elements ``ids``) asked for and the exports do not show (``built``).

    Taking over the built values must not hide an edit that had no effect: a wall or opening that is gone, or a thickness,
    width or place the exporter undid by more than ``tol_m`` and more than half of the change.  A wall end that reaches the
    next wall, or an opening moved a little out of a wall join, is no such case.  Rows like
    :func:`samcloud.assistant.export_consistency.compare_rows`."""
    upm = float(wanted.units_per_metre or 1.0)
    rows: list[dict[str, Any]] = []

    def add(element: str, kind: str, what: str, a: Any, b: Any, delta: float | None) -> None:
        rows.append({"element": element, "kind": kind, "what": what, "a": a, "b": b, "delta": None if delta is None else round(delta, 4), "source": "plan/ifc"})

    def undone(old: float | None, new: float, now: float, size: float) -> bool:
        change = size if old is None else abs(new - old)
        return abs(now - new) > max(tol_m, 0.5 * change)

    for kind, name, size in (("wall", "walls", "thickness_m"), ("opening", "openings", "width_m")):
        was, now = ({item.id: item for item in getattr(plan, name)} for plan in (before, built))
        for item in getattr(wanted, name):
            if item.id not in ids:
                continue
            old, new = was.get(item.id), now.get(item.id)
            if new is None:
                add(item.id, kind, "missing in ifc", True, False, None)
                continue
            value, result = float(getattr(item, size)), float(getattr(new, size))
            if value > 0.0 and undone(None if old is None else float(getattr(old, size)), value, result, value):
                add(item.id, kind, size[:-2], value, result, value - result)
            if kind == "wall":  # beside its line; along the line the ends may be closed
                p0, p1 = (np.asarray(p, float)[:2] / upm for p in (item.centreline[0], item.centreline[-1]))
                axis = _unit(p1 - p0)
                normal = np.array([-axis[1], axis[0]])

                def beside(wall: PlanWall) -> list[float]:
                    return [float((np.asarray(p, float)[:2] / upm - p0) @ normal) for p in (wall.centreline[0], wall.centreline[-1])]

                offset = max(beside(new), key=abs)
                moved = tol_m * 5 if old is None else max(abs(value) for value in beside(old))
                # the axis of a wall moves by half of a change of its thickness when one face stays
                if abs(offset) > max(tol_m, 0.5 * moved) + abs(result - value) / 2.0:
                    end = int(np.argmax([abs(value) for value in beside(new)]))
                    add(item.id, kind, f"axis end {'ab'[end]}", list(item.centreline[-end]), list(new.centreline[-end]), abs(offset))
            else:
                place = [np.asarray(o.center, float)[:2] / upm for o in (item, new)]
                delta = float(np.linalg.norm(place[1] - place[0]))
                moved = tol_m * 10 if old is None else float(np.linalg.norm(place[0] - np.asarray(old.center, float)[:2] / upm))
                if delta > max(tol_m * 5, 0.5 * moved):  # up to 0.1 m clears a wall join (openings.max_join_shift_m)
                    add(item.id, kind, "position", place[0].tolist(), place[1].tolist(), delta)
    return rows


def as_built_level(project: Path | str, level_key: str) -> bool:
    """Bring ``plan_model.json`` of a level to :func:`as_built` when it is not yet; True when the file was written.

    A level with an edit history goes through :meth:`samcloud.assistant.history.History.as_built` (its lock, base plan and
    state)."""
    from samcloud.bim.jobs import plan_model_file

    path = plan_model_file(project, level_key)
    if not path.is_file():
        return False
    from samcloud.assistant.history import History

    history = History(project, level_key)
    if history.edits_path.is_file():
        return history.as_built()
    plan = load_plan_model(path)
    if as_built_plan(plan):
        return False
    settled, changes = as_built(plan)
    assert plan_model_path(path.parent) == path
    save_plan_model(settled, path.parent)
    LOGGER.info("plan of level %s as built: %d value(s) taken over", level_key, len(changes))
    return True


__all__ = ["as_built", "as_built_level", "as_built_plan", "not_built"]
