# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``align_walls_to_line``: put one or more walls with one face onto a straight line (a facade flush, G10 / I1).

The line is given directly (``line``, two plan points, e.g. from ``occluded_edge``) or as the face of a reference wall
(``reference`` + ``reference_face``).  Each wall keeps its thickness; its chosen face (``face`` a / b, default
``room`` = the face towards the room for an exterior wall) lands on the line and the wall turns parallel to it (at
most ``max_angle_deg``).  A pure shift goes through the normal wall move (hosted openings, joining walls, room edges and
wall bodies follow); a turn moves the hosted openings and the ends of joining walls onto the new lines and rebuilds the
wall bodies.  Room outlines are also re-cut when the optional assistant setting enables it.  Merged into the review ops
(tier "full"); same
proposal, QA, score guard and edit history as every op; replays deterministically from its parameters.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.edits import (
    Change,
    EditError,
    EditOp,
    _check_in_host,
    _Context,
    _face_a_side,
    _number,
    _rebuild_faces,
    _require,
    _schema,
    _shift_wall,
    _update_bodies,
    _wall_axis,
    opening_overhang_m,
    snapshot,
    wall_band,
)
from samcloud.bim.plan_model import MIN_WALL_AXIS_M

MAX_ALIGN_ANGLE_DEG = 15.0
DEFAULT_ALIGN_ANGLE_DEG = 10.0
MAX_ALIGN_SHIFT_M = 2.0
DEFAULT_ALIGN_SHIFT_M = 1.0
PURE_SHIFT_DEG = 0.3
MAX_ALIGN_WALLS = 8


def _room_side(ctx: _Context, wall: Any) -> str | None:
    """'a' / 'b' when exactly one side of the wall lies in a room, else None."""
    from shapely.geometry import Point

    from samcloud.assistant.edits import _room_polygon

    upm = ctx.upm
    p0, p1, _u, _length = _wall_axis(wall)
    side = _face_a_side(wall)
    middle = (p0 + p1) / 2.0
    half = float(wall.thickness_m) * upm / 2.0
    polygons = [p for p in (_room_polygon(room) for room in ctx.plan.rooms) if p is not None]
    hits = []
    for sign in (1.0, -1.0):
        probe = Point(*(middle + side * sign * (half + 0.3 * upm)))
        hits.append(any(polygon.contains(probe) for polygon in polygons))
    if hits[0] and not hits[1]:
        return "a"
    if hits[1] and not hits[0]:
        return "b"
    return None


def _line_of(ctx: _Context, op: EditOp) -> tuple[np.ndarray, np.ndarray]:
    """(point, unit direction) of the target line in plan units."""
    upm = ctx.upm
    line = op.params.get("line")
    reference = op.params.get("reference")
    if (line is None) == (reference is None):
        raise EditError("Give either line [[x, y], [x, y]] or reference (a wall id).", key="assistant.edit.bad_params",
                        params={"param": "line"})
    if line is not None:
        try:
            a = np.asarray([float(line[0][0]), float(line[0][1])]) * upm
            b = np.asarray([float(line[1][0]), float(line[1][1])]) * upm
        except (TypeError, ValueError, IndexError):
            raise EditError("line must be two points [[x, y], [x, y]] in plan metres.", key="assistant.edit.bad_params",
                            params={"param": "line"}) from None
        length = float(np.linalg.norm(b - a))
        if length < 0.1 * upm:
            raise EditError("The line is shorter than 0.1 m.", key="assistant.edit.bad_params", params={"param": "line"})
        return a, (b - a) / length
    ref = _require(ctx.plan, str(reference), "wall")
    face = str(op.params.get("reference_face") or "").lower()
    if face not in ("a", "b"):
        face = _room_side(ctx, ref) or ""
        if not face:
            raise EditError(f"Wall {ref.id} has rooms on both sides (or none): give reference_face a or b.",
                            key="assistant.edit.bad_params", params={"param": "reference_face"})
    q0, _q1, v, _l = _wall_axis(ref)
    side = _face_a_side(ref) * (1.0 if face == "a" else -1.0)
    return q0 + side * float(ref.thickness_m) * ctx.upm / 2.0, v


def _align_one(ctx: _Context, wall: Any, point: np.ndarray, direction: np.ndarray, face_param: str,
               max_angle: float, max_shift: float) -> list[Change]:
    plan, upm = ctx.plan, ctx.upm
    p0, p1, u, _length = _wall_axis(wall)
    side_a = np.asarray(_face_a_side(wall), dtype=float)
    face = face_param
    if face == "room":
        face = _room_side(ctx, wall) or ""
        if not face:  # an interior wall: the face nearer the line
            normal = np.asarray((-direction[1], direction[0]))
            middle = (p0 + p1) / 2.0
            distance = {name: abs(float((middle + side_a * sign * float(wall.thickness_m) * upm / 2.0 - point) @ normal))
                        for name, sign in (("a", 1.0), ("b", -1.0))}
            face = min(distance, key=distance.get)
    if face not in ("a", "b"):
        raise EditError("face must be a, b or room.", key="assistant.edit.bad_params", params={"param": "face"})
    angle = math.degrees(math.acos(min(1.0, abs(float(u @ direction)))))
    if angle > max_angle + 1e-9:
        raise EditError(f"Wall {wall.id} is {angle:.1f} deg off the line (max {max_angle:g} deg).",
                        key="assistant.edit.invalid_value",
                        params={"name": "angle", "value": round(angle, 1), "min": 0, "max": max_angle})
    d = direction if float(u @ direction) >= 0 else -direction
    outward = side_a * (1.0 if face == "a" else -1.0)  # outward normal of the chosen face
    n_line = np.asarray((-d[1], d[0]))
    if float(n_line @ outward) < 0:
        n_line = -n_line
    half = float(wall.thickness_m) * upm / 2.0
    centre_point = point - n_line * half  # the new centreline lies half a thickness behind the line
    new0 = centre_point + d * float((p0 - centre_point) @ d)
    new1 = centre_point + d * float((p1 - centre_point) @ d)
    shift = float(np.linalg.norm((new0 + new1) / 2.0 - (p0 + p1) / 2.0)) / upm
    if shift > max_shift + 1e-9:
        raise EditError(f"Wall {wall.id} would move {shift:.2f} m (max {max_shift:g} m).", key="assistant.edit.invalid_value",
                        params={"name": "shift", "value": round(shift, 3), "min": 0, "max": max_shift})
    note = f"face_{face} onto the line ({angle:.1f} deg turned, {shift:.2f} m)"
    if angle <= PURE_SHIFT_DEG:
        delta = float((((new0 + new1) / 2.0) - (p0 + p1) / 2.0) @ side_a)
        if abs(delta) < 1e-6 * upm:
            return []
        return _shift_wall(ctx, wall, delta_a=delta, delta_c=delta, delta_b=delta, thickness_m=float(wall.thickness_m),
                           parallel=None, change="moved", note=note, chain=[wall])
    # turn + shift: the wall, its openings and the ends of joining walls
    before = snapshot(plan, "wall", wall)
    old_band = wall_band(wall, upm)
    old_p0, old_u, old_side = p0.copy(), u.copy(), side_a.copy()
    overhang_before = {o.id: (opening_overhang_m(plan, o) or 0.0) for o in plan.openings}
    wall.centreline = [[float(new0[0]), float(new0[1])], [float(new1[0]), float(new1[1])]]
    new_side_a = n_line if face == "a" else -n_line
    _rebuild_faces(wall, upm, new_side_a)
    changes = [Change(wall.id, "wall", "moved", before, snapshot(plan, "wall", wall), note)]
    angle_rad = math.atan2(d[1], d[0])
    for opening in plan.openings:
        if opening.host_wall_id != wall.id:
            continue
        opening_before = snapshot(plan, "opening", opening)
        station = float((np.asarray(opening.center, float) - old_p0) @ old_u)
        centre = new0 + d * station
        opening.center = [float(centre[0]), float(centre[1])]
        current = float(opening.axis_angle)
        opening.axis_angle = float(angle_rad if math.cos(current - angle_rad) >= 0 else angle_rad + math.pi)
        changes.append(Change(opening.id, "opening", "moved", opening_before, snapshot(plan, "opening", opening),
                              f"follows host wall {wall.id}"))
    lines = {1: (new0 + new_side_a * half, d), 0: (new0, d), -1: (new0 - new_side_a * half, d)}
    for other in plan.walls:
        if other.id == wall.id or len(other.centreline) < 2:
            continue
        try:
            q0, q1, v, _l = _wall_axis(other)
        except EditError:
            continue
        if abs(float(v @ old_side)) < math.sin(math.radians(30.0)):
            continue  # not a joining wall
        half2 = float(other.thickness_m) * upm / 2.0
        points = np.asarray(other.centreline, dtype=float)
        moved = False
        for index in (0, len(points) - 1):
            end = points[index]
            offset = float((end - old_p0) @ old_side)
            along = float((end - old_p0) @ old_u)
            if abs(offset) > half + half2 + 0.05 * upm or not (-half2 - 0.15 * upm <= along <= _length + half2 + 0.15 * upm):
                continue
            which = 1 if offset > half / 2.0 else -1 if offset < -half / 2.0 else 0
            if float(new_side_a @ old_side) < 0.0:  # ``lines`` counts from the new face a
                which = -which
            base, dl = lines[which]
            denom = float(v[0] * dl[1] - v[1] * dl[0])
            if abs(denom) < 1e-9:
                continue
            t = float(((base[0] - end[0]) * dl[1] - (base[1] - end[1]) * dl[0]) / denom)
            if abs(t) > 1.0 * upm:
                continue
            points[index] = end + v * t
            moved = True
        if moved:
            if float((points[-1] - points[0]) @ v) < MIN_WALL_AXIS_M * upm:  # nothing left of it, or turned around
                raise EditError(f"The edit would leave wall {other.id} without a length.",
                                key="assistant.edit.wall_too_short", params={"id": other.id})
            other_before = snapshot(plan, "wall", other)
            other_side = _face_a_side(other)
            other.centreline = [[float(x), float(y)] for x, y in points]
            _rebuild_faces(other, upm, other_side)
            changes.append(Change(other.id, "wall", "modified", other_before, snapshot(plan, "wall", other),
                                  f"end follows wall {wall.id}"))
    for opening in plan.openings:
        _check_in_host(plan, opening, overhang_before.get(opening.id, 0.0))
    _update_bodies(ctx, old_band, wall_band(wall, upm), wall.id)
    ctx.notes.append(f"wall {wall.id} turned {angle:.1f} deg onto the line; room outlines are not re-cut")
    return changes


def _op_align_walls_to_line(ctx: _Context, op: EditOp) -> list[Change]:
    target = _require(ctx.plan, op.target, "wall")
    others = op.params.get("others") or []
    if not isinstance(others, list):
        raise EditError("others must be a list of wall ids.", key="assistant.edit.bad_params", params={"param": "others"})
    ids = [target.id] + [str(item) for item in others if str(item) != target.id]
    if len(ids) > MAX_ALIGN_WALLS:
        raise EditError(f"At most {MAX_ALIGN_WALLS} walls per call.", key="assistant.edit.bad_params", params={"param": "others"})
    point, direction = _line_of(ctx, op)
    face = str(op.params.get("face") or "room").lower()
    max_angle = min(MAX_ALIGN_ANGLE_DEG, float(_number(op.params, "max_angle_deg") or DEFAULT_ALIGN_ANGLE_DEG))
    max_shift = min(MAX_ALIGN_SHIFT_M, float(_number(op.params, "max_shift_m") or DEFAULT_ALIGN_SHIFT_M))
    changes: list[Change] = []
    for wall_id in ids:
        wall = _require(ctx.plan, wall_id, "wall")
        changes.extend(_align_one(ctx, wall, point, direction, face, max_angle, max_shift))
    if not changes:
        raise EditError("The walls already lie on the line.", key="assistant.edit.invalid_value",
                        params={"name": "shift", "value": 0, "min": 0.001, "max": max_shift})
    return changes


_POINT2 = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
ALIGN_OPS: dict[str, Any] = {}
ALIGN_NOTES: dict[str, str] = {
    "align_walls_to_line": "Use occluded_edge (or the faces of the visible neighbours) for the line. The face lands on the "
                           "line, the thickness stays; face 'room' = the room side of an exterior wall. Several pieces of "
                           "one facade: target + others in ONE call. Never align a wall to a furniture front.",
}


def _register() -> None:
    from samcloud.assistant.edits import OpSpec

    ALIGN_OPS["align_walls_to_line"] = OpSpec(_op_align_walls_to_line, _schema({
        "target": {"type": "string", "description": "Plan id of the (first) wall, e.g. W027."},
        "others": {"type": "array", "items": {"type": "string"}, "description": "More walls aligned to the same line."},
        "line": {"type": "array", "items": _POINT2, "minItems": 2, "maxItems": 2,
                 "description": "Two points [[x, y], [x, y]] of the line in plan metres."},
        "reference": {"type": "string", "description": "Or: a wall whose face is the line."},
        "reference_face": {"type": "string", "enum": ["a", "b"], "description": "Face of the reference wall (default: its room side)."},
        "face": {"type": "string", "enum": ["a", "b", "room"], "description": "Face of the aligned walls (default room)."},
        "max_angle_deg": {"type": "number", "description": f"Largest turn (default {DEFAULT_ALIGN_ANGLE_DEG:g}, max {MAX_ALIGN_ANGLE_DEG:g})."},
        "max_shift_m": {"type": "number", "description": f"Largest move (default {DEFAULT_ALIGN_SHIFT_M:g} m, max {MAX_ALIGN_SHIFT_M:g} m)."},
    }, ["target"]), "Put walls with one face onto a straight line (facade flush), thickness kept; openings and joins follow.", "wall")


_register()

__all__ = ["ALIGN_NOTES", "ALIGN_OPS"]
