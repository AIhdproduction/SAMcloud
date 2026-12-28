# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Edit operations of the indoor AI review for rooms, floors / ceilings and furniture heights.

Every room of the plan gets a floor slab and a ceiling in the IFC / 3D DXF (built per room from its outline and its
floor / ceiling heights).  "Floor everywhere, ceiling everywhere" therefore means: every enclosed area is a room, its
outline is closed and its heights are right.  The ops:

* ``add_room``: a new room on an area that has floor points but no room (outline in plan metres, clipped to the wall
  faces; German and English name; heights measured from the point cloud when it is loaded, else the storey's);
* ``set_room_heights``: floor and / or ceiling height of a room (metres above the storey floor), or
  ``ceiling_from_points`` = measure the flat ceiling from the points inside the outline; a sloped ceiling is kept unless
  ``flat`` is true;
* ``set_furniture_z``: bottom and / or top height of a furniture item (a wall shelf at 1.9-2.05 m whose box wrongly
  reaches the floor, a cabinet that hangs, an item that is higher than its box);
* ``add_opening``: a missing door / window / passage in a wall (position along the wall, width, sill, head); with the
  point cloud loaded the wall must really be open there (few wall points in the opening's core);
* ``set_opening_kind``: door <-> window <-> passage (a terrace door modelled as a window, a passage that has a leaf).

They are merged into :data:`samcloud.assistant.edits_review.REVIEW_OPS` (tool tier "full"), go through the same
:class:`~samcloud.assistant.edits.Proposal`, the QA and the edit history and replay deterministically (measured values
are stored with the op).  Coordinates are plan metres, heights metres above the storey floor.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from samcloud.assistant.edits import (
    MAX_ROOM_NAME_LENGTH,
    Change,
    EditError,
    EditOp,
    OpSpec,
    _Context,
    _in_range,
    _number,
    _polygon_of,
    _require,
    _room_polygon,
    _schema,
    _storey_height_m,
    snapshot,
)
from samcloud.bim.plan_model import OPENING_SIZES, PlanRoom

ROOM_HEIGHT_RANGE_M = (-1.5, 8.0)
MIN_ROOM_CLEAR_M = 1.2
MIN_ADD_ROOM_FLOOR_POINTS = 60  # floor points inside a new room's outline (evidence), unless the cloud is not loaded
CEILING_BAND_M = 0.6
FURNITURE_Z_RANGE_M = (0.0, 4.0)
MIN_FURNITURE_HEIGHT_M = 0.02
ROOM_OP_NAMES = ("add_room", "set_room_heights", "set_furniture_z", "add_opening", "set_opening_kind")
OPENING_KINDS = ("door", "window", "passage")
OPENING_WIDTH_RANGE_M = (0.3, 6.0)
OPENING_DEFAULTS = {"door": (0.0, 2.05), "passage": (0.0, 2.05), "window": (0.9, 2.1)}  # sill, head (metres)
ADD_OPENING_MAX_WALL_POINTS_M2 = 400.0  # more wall points per m2 in the core: the wall is closed there

_TARGET = {"type": "string", "description": "Plan id of the element (e.g. R002, F007)."}


def _name(params: dict[str, Any], key: str) -> str:
    text = " ".join(str(params.get(key) or "").split())
    if len(text) > MAX_ROOM_NAME_LENGTH:
        raise EditError(f"A room name needs 1-{MAX_ROOM_NAME_LENGTH} characters.", key="assistant.edit.invalid_value",
                        params={"name": key, "value": len(text), "min": 1, "max": MAX_ROOM_NAME_LENGTH})
    return text


def _measure_room(ctx: _Context, polygon: Any, floor_guess: float, ceiling_guess: float) -> dict[str, Any]:
    """Floor / ceiling heights (metres above the storey floor) of the points inside ``polygon`` (local units) and the
    number of floor points; empty without a loaded cloud."""
    cloud = ctx.cloud
    if cloud is None:
        return {}
    import shapely

    upm = ctx.upm
    minx, miny, maxx, maxy = polygon.bounds
    box = {"x": [minx / upm, maxx / upm], "y": [miny / upm, maxy / upm]}
    result: dict[str, Any] = {}
    try:
        low = cloud.select({**box, "z": [floor_guess - 0.3, floor_guess + 0.3]}, classes=(4,))
        xy = cloud.xy_m(low) * upm
        inside = shapely.contains_xy(polygon, xy[:, 0], xy[:, 1]) if len(xy) else np.zeros(0, bool)
        result["floor_points"] = int(inside.sum())
        if int(inside.sum()) >= 30:
            result["floor_m"] = float(np.median(cloud.height_m(low)[inside]))
        high = cloud.select({**box, "z": [ceiling_guess - CEILING_BAND_M, ceiling_guess + CEILING_BAND_M]}, classes=(3,))
        xy = cloud.xy_m(high) * upm
        inside = shapely.contains_xy(polygon, xy[:, 0], xy[:, 1]) if len(xy) else np.zeros(0, bool)
        result["ceiling_points"] = int(inside.sum())
        if int(inside.sum()) >= 30:
            result["ceiling_m"] = float(np.median(cloud.height_m(high)[inside]))
    except Exception:  # noqa: BLE001 - no measurement: the caller's values stay
        return result
    return result


def _op_add_room(ctx: _Context, op: EditOp) -> list[Change]:
    from samcloud.assistant.edits_full import (
        MAX_OUTLINE_POINTS,
        MAX_ROOM_AREA_M2,
        MIN_ROOM_AREA_M2,
        _check_room_overlaps,
        _next_id,
        _set_room_geometry,
        _usable_parts,
        _wall_union,
        _xy,
    )

    plan, upm = ctx.plan, ctx.upm
    outline = op.params.get("outline")
    if not isinstance(outline, (list, tuple)) or not 3 <= len(outline) <= MAX_OUTLINE_POINTS:
        raise EditError(f"outline needs 3-{MAX_OUTLINE_POINTS} points [x, y] in plan metres.", key="assistant.edit.bad_params",
                        params={"param": "outline"})
    polygon = _polygon_of([[x * upm, y * upm] for x, y in (_xy(point, "outline") for point in outline)])
    if polygon is None:
        raise EditError("The outline is not a usable polygon.", key="assistant.edit.geometry", params={"id": "new room"})
    name = _name(op.params, "name_de") or _name(op.params, "name")
    name_en = _name(op.params, "name_en")
    if not name:
        raise EditError("add_room needs name_de (German) and name_en (English).", key="assistant.edit.bad_params",
                        params={"param": "name_de"})
    walls = _wall_union(plan)
    parts = _usable_parts(polygon.difference(walls) if not walls.is_empty else polygon, upm)
    if not parts:
        raise EditError("The outline lies inside the walls or is too small.", key="assistant.edit.geometry", params={"id": "new room"})
    result = parts[0]
    _in_range("area", result.area / (upm * upm), MIN_ROOM_AREA_M2, MAX_ROOM_AREA_M2)
    room_id = _next_id([room.id for room in plan.rooms], "R")
    _check_room_overlaps(plan, room_id, result)
    storey = _storey_height_m(plan)
    stored = op.params.get("_heights")
    if isinstance(stored, dict):  # replay: the heights measured when the edit was accepted
        measured = dict(stored)
    else:
        measured = _measure_room(ctx, result, 0.0, storey)
        if ctx.cloud is not None and int(measured.get("floor_points", 0)) < MIN_ADD_ROOM_FLOOR_POINTS:
            raise EditError("There are almost no floor points inside this outline: no evidence for a room here.",
                            key="assistant.edit.no_evidence", params={"kind": "room"})
        ctx.resolved["_heights"] = {key: measured[key] for key in ("floor_m", "ceiling_m") if key in measured}
    floor_m = _number(op.params, "floor_m")
    ceiling_m = _number(op.params, "ceiling_m")
    floor_m = float(measured.get("floor_m", 0.0)) if floor_m is None else float(floor_m)
    ceiling_m = float(measured.get("ceiling_m", storey)) if ceiling_m is None else float(ceiling_m)
    _in_range("floor", floor_m, *ROOM_HEIGHT_RANGE_M)
    _in_range("ceiling", ceiling_m, floor_m + MIN_ROOM_CLEAR_M, ROOM_HEIGHT_RANGE_M[1])
    base = float(plan.floor_z)
    room = PlanRoom(id=room_id, name=name, polygon={"exterior": [], "holes": []}, area_m2=0.0,
                    label_point=[float("nan"), float("nan")], floor_z=base + floor_m * upm, ceiling_z=base + ceiling_m * upm,
                    ceiling_source="points" if "ceiling_m" in measured else "level",
                    floor_source="points" if "floor_m" in measured else "level", name_en=name_en or None)
    _set_room_geometry(plan, room, result)
    plan.rooms.append(room)
    if polygon.area - result.area > 0.01 * polygon.area:
        ctx.notes.append(f"room {room.id}: outline clipped to the wall faces")
    return [Change(room.id, "room", "added", None, snapshot(plan, "room", room), f"new room {name}")]


def _op_set_room_heights(ctx: _Context, op: EditOp) -> list[Change]:
    plan, upm = ctx.plan, ctx.upm
    room = _require(plan, op.target, "room")
    floor_m = _number(op.params, "floor_m")
    ceiling_m = _number(op.params, "ceiling_m")
    from_points = bool(op.params.get("ceiling_from_points"))
    flat = bool(op.params.get("flat"))
    if floor_m is None and ceiling_m is None and not from_points and not flat:
        raise EditError("set_room_heights needs floor_m, ceiling_m, ceiling_from_points or flat.",
                        key="assistant.edit.bad_params", params={"param": "ceiling_m"})
    base = float(plan.floor_z)
    storey = _storey_height_m(plan)
    current_floor = 0.0 if room.floor_z is None else (float(room.floor_z) - base) / upm
    current_ceiling = storey if room.ceiling_z is None else (float(room.ceiling_z) - base) / upm
    if from_points and ceiling_m is None:
        stored = op.params.get("_ceiling_m")
        if stored is not None:
            ceiling_m = float(stored)
        else:
            polygon = _room_polygon(room)
            measured = _measure_room(ctx, polygon, current_floor, current_ceiling) if polygon is not None else {}
            if "ceiling_m" not in measured:
                raise EditError(f"No ceiling points could be measured in room {room.id}.", key="assistant.edit.no_evidence",
                                params={"kind": "ceiling"})
            ceiling_m = float(measured["ceiling_m"])
            ctx.resolved["_ceiling_m"] = round(ceiling_m, 4)
    before = snapshot(plan, "room", room)
    new_floor = current_floor if floor_m is None else float(floor_m)
    new_ceiling = current_ceiling if ceiling_m is None else float(ceiling_m)
    sloped_now = room.ceiling_plane is not None or bool(room.ceiling_planes)
    if abs(new_floor - current_floor) < 0.01 and abs(new_ceiling - current_ceiling) < 0.01 and not (flat and sloped_now):
        raise EditError(f"Room {room.id} already has these heights (floor {current_floor:.2f} m, ceiling "
                        f"{current_ceiling:.2f} m): nothing to change.", key="assistant.edit.invalid_value",
                        params={"name": "ceiling", "value": round(new_ceiling, 3), "min": 0, "max": 0})
    _in_range("floor", new_floor, *ROOM_HEIGHT_RANGE_M)
    _in_range("ceiling", new_ceiling, new_floor + MIN_ROOM_CLEAR_M, ROOM_HEIGHT_RANGE_M[1])
    notes = []
    if floor_m is not None:
        room.floor_z = base + new_floor * upm
        room.floor_source = "assistant"
        notes.append(f"floor {current_floor:.2f} -> {new_floor:.2f} m")
    if ceiling_m is not None:
        room.ceiling_z = base + new_ceiling * upm
        room.ceiling_source = "points" if from_points else "assistant"
        notes.append(f"ceiling {current_ceiling:.2f} -> {new_ceiling:.2f} m")
    sloped = room.ceiling_plane is not None or bool(room.ceiling_planes)
    if sloped and (flat or ceiling_m is not None and flat):
        room.ceiling_plane = None
        room.ceiling_planes = None
        notes.append("ceiling made flat")
    elif sloped and ceiling_m is not None:
        ctx.notes.append(f"room {room.id} keeps its sloped ceiling (use flat=true for a flat one)")
    change = Change(room.id, "room", "modified", before, snapshot(plan, "room", room), ", ".join(notes) or "heights")
    # the before / after snapshots of a room carry no heights: make the change visible in the summary
    if change.before == change.after:
        change.after = {**(change.after or {}), "floor_m": round(new_floor, 3), "ceiling_m": round(new_ceiling, 3)}
        change.before = {**(change.before or {}), "floor_m": round(current_floor, 3), "ceiling_m": round(current_ceiling, 3)}
    return [change]


def _op_set_furniture_z(ctx: _Context, op: EditOp) -> list[Change]:
    plan, upm = ctx.plan, ctx.upm
    item = _require(plan, op.target, "furniture")
    bottom = _number(op.params, "bottom_m")
    top = _number(op.params, "top_m")
    if bottom is None and top is None:
        raise EditError("set_furniture_z needs bottom_m and / or top_m (metres above the floor).",
                        key="assistant.edit.bad_params", params={"param": "bottom_m"})
    from samcloud.assistant.edits import furniture_height_m

    floor = float(plan.floor_z)
    if item.z_min is not None and item.z_max is not None and float(item.z_max) > float(item.z_min):
        low_old, high_old = float(item.z_min), float(item.z_max)
    else:
        low_old = floor + (float(item.default_z_m[0]) * upm if item.default_z_m else 0.0)
        high_old = low_old + max(furniture_height_m(plan, item), MIN_FURNITURE_HEIGHT_M) * upm
    low_new = low_old if bottom is None else floor + float(bottom) * upm
    high_new = high_old if top is None else floor + float(top) * upm
    _in_range("bottom", (low_new - floor) / upm, *FURNITURE_Z_RANGE_M)
    _in_range("top", (high_new - floor) / upm, (low_new - floor) / upm + MIN_FURNITURE_HEIGHT_M, FURNITURE_Z_RANGE_M[1])
    before = snapshot(plan, "furniture", item)
    scale = (high_new - low_new) / max(high_old - low_old, 1e-9)

    def remap(z: float) -> float:
        return low_new + (float(z) - low_old) * scale

    for solid in item.solids or []:
        if isinstance(solid, dict) and solid.get("z_min") is not None and solid.get("z_max") is not None:
            solid["z_min"], solid["z_max"] = remap(solid["z_min"]), remap(solid["z_max"])
            if solid.get("dims_m") and len(solid["dims_m"]) > 2:
                dims = list(solid["dims_m"])
                dims[2] = float((solid["z_max"] - solid["z_min"]) / upm)
                solid["dims_m"] = dims
    for part in item.parts or []:
        if isinstance(part, dict) and part.get("z_min") is not None and part.get("z_max") is not None:
            part["z_min"], part["z_max"] = remap(part["z_min"]), remap(part["z_max"])
    if isinstance(item.mesh, dict) and item.mesh.get("vertices"):
        vertices = np.asarray(item.mesh["vertices"], dtype=float)
        if vertices.ndim == 2 and vertices.shape[1] >= 3:
            vertices[:, 2] = low_new + (vertices[:, 2] - low_old) * scale
            item.mesh["vertices"] = [[float(v) for v in row] for row in vertices]
    item.z_min, item.z_max = float(low_new), float(high_new)
    item.z_source = "assistant"
    bottom_m, top_m = (low_new - floor) / upm, (high_new - floor) / upm
    item.default_height_m = round(top_m, 3)
    if item.default_z_m:
        item.default_z_m = [round(bottom_m, 3), round(top_m, 3)]
    if bottom_m > 0.05:
        item.mounting = item.mounting or "wall"
        item.floor_contact = False
    elif bottom is not None:
        item.floor_contact = True
        if item.mounting == "wall":
            item.mounting = None
    change = Change(item.id, "furniture", "modified", before, snapshot(plan, "furniture", item),
                    f"bottom {(low_old - floor) / upm:.2f} -> {bottom_m:.2f} m, top {(high_old - floor) / upm:.2f} -> {top_m:.2f} m")
    if change.before == change.after:
        change.before = {**(change.before or {}), "z_m": [round((low_old - floor) / upm, 3), round((high_old - floor) / upm, 3)]}
        change.after = {**(change.after or {}), "z_m": [round(bottom_m, 3), round(top_m, 3)]}
    return [change]


def _next_opening_id(plan: Any) -> str:
    numbers = [int(item.id[1:]) for item in plan.openings if str(item.id)[:1] == "O" and str(item.id)[1:].isdigit()]
    return f"O{max(numbers or [0]) + 1:03d}"


def _op_add_opening(ctx: _Context, op: EditOp) -> list[Change]:
    import math

    from samcloud.assistant.edits import _check_in_host, _wall_axis
    from samcloud.assistant.edits_full import OPENING_GAP_M, _ref, _xy
    from samcloud.bim.plan_model import PlanOpening

    plan, upm = ctx.plan, ctx.upm
    wall_id, wall = _ref(ctx, op, op.params.get("wall"), "wall")
    ctx.resolved["wall"] = wall_id
    kind = str(op.params.get("kind") or "").strip().lower()
    if kind not in OPENING_KINDS:
        raise EditError("kind must be door, window or passage.", key="assistant.edit.bad_params", params={"param": "kind"})
    photo = None
    if op.params.get("evidence_id") is not None or isinstance(op.params.get("_evidence"), dict):
        from samcloud.assistant.edits_photo import opening_params_from_photos

        photo = opening_params_from_photos(ctx, op, wall)  # fills position / width / sill / head from the photos
    width = float(_number(op.params, "width_m", required=True))
    _in_range("width", width, *OPENING_WIDTH_RANGE_M)
    p0, _p1, u, length = _wall_axis(wall)
    position = _number(op.params, "position_m")
    if position is not None:
        station = float(position) * upm
    elif op.params.get("center") is not None:
        station = float((np.asarray(_xy(op.params["center"], "center"), dtype=float) * upm - p0) @ u)
    else:
        raise EditError("add_opening needs position_m (metres from the wall's start) or center [x, y].",
                        key="assistant.edit.bad_params", params={"param": "position_m"})
    half = width * upm / 2.0
    if station - half < -1e-6 or station + half > length + 1e-6:
        raise EditError(f"A {width:.2f} m opening at {station / upm:.2f} m does not fit wall {wall.id} "
                        f"({length / upm:.2f} m long): extend the wall first or choose another place.",
                        key="assistant.edit.opening_outside_wall",
                        params={"id": "new opening", "wall": wall.id, "overhang_m": round(max(half - station, station + half - length) / upm, 2)})
    for other in plan.openings:
        if other.host_wall_id != wall.id:
            continue
        other_station = float((np.asarray(other.center[:2], dtype=float) - p0) @ u)
        if abs(other_station - station) < half + float(other.width_m) * upm / 2.0 + OPENING_GAP_M * upm - 1e-9:
            raise EditError(f"The new opening would overlap opening {other.id} on wall {wall.id}.",
                            key="assistant.edit.overlap", params={"id": "new opening", "other": other.id})
    storey = _storey_height_m(plan)
    sill_default, head_default = OPENING_DEFAULTS[kind]
    sill = _number(op.params, "sill_m")
    head = _number(op.params, "head_m")
    sill = float(sill_default if sill is None else sill) if kind == "window" else 0.0
    head = float(min(head_default, storey) if head is None else head)
    _in_range("sill", sill, 0.0, 2.5)
    _in_range("head", head, sill + 0.3, storey + 0.05)
    centre = p0 + u * station
    opening = PlanOpening(id=_next_opening_id(plan), kind=kind, center=[float(centre[0]), float(centre[1])], width_m=width,
                          axis_angle=float(math.atan2(float(u[1]), float(u[0])) % (2.0 * math.pi)),
                          wall_thickness_m=float(wall.thickness_m), host_wall_id=wall.id, sill_m=sill, head_m=head,
                          height_source="photo" if photo is not None else "assistant",
                          evidence="photo" if photo is not None else "assistant", leaf_detected=False if kind == "door" else None,
                          glazed=bool(op.params.get("glazed")) if kind != "passage" else False,
                          edited_sizes=[name for name in OPENING_SIZES if name == "center" or op.params.get(name) is not None])
    if op.params.get("_user_only"):
        opening.evidence = "manual"
    if ctx.cloud is not None and not op.params.get("_checked"):
        from samcloud.assistant.review_tools import _opening_fit

        try:
            fit = _opening_fit(ctx.cloud, plan, opening)
        except Exception:  # noqa: BLE001 - no measurement: the plan checks decide
            fit = {}
        if float(fit.get("wall_points_per_m2") or 0.0) > ADD_OPENING_MAX_WALL_POINTS_M2:
            # only a place the user marked AND confirmed may become an opening against the point cloud (flagged manual)
            if (op.params.get("_marking") or {}).get("allowed"):
                opening.evidence = "manual"
                ctx.resolved["_user_only"] = True
                ctx.notes.append(f"new {kind} in wall {wall.id}: specified by the user, the point cloud shows a closed wall")
            else:
                raise EditError(f"The wall is closed there ({fit['wall_points_per_m2']:.0f} wall points per m2 in the opening): "
                            "no evidence for an opening.", key="assistant.edit.no_evidence", params={"kind": kind})
    ctx.resolved["_checked"] = True
    plan.openings.append(opening)
    _check_in_host(plan, opening, 0.0)
    after = snapshot(plan, "opening", opening)
    note = f"new {kind} in wall {wall.id}"
    if photo is not None:
        after["evidence"] = "photo"
        note += f", evidence: photo ({len(photo.get('views') or [])} views)"
    return [Change(opening.id, "opening", "added", None, after, note)]


def _op_set_opening_kind(ctx: _Context, op: EditOp) -> list[Change]:
    plan = ctx.plan
    opening = _require(plan, op.target, "opening")
    kind = str(op.params.get("kind") or "").strip().lower()
    if kind not in OPENING_KINDS:
        raise EditError("kind must be door, window or passage.", key="assistant.edit.bad_params", params={"param": "kind"})
    if kind == opening.kind and op.params.get("glazed") is None:
        raise EditError(f"Opening {opening.id} is already a {kind}.", key="assistant.edit.invalid_value",
                        params={"name": "kind", "value": kind, "min": 0, "max": 0})
    before = snapshot(plan, "opening", opening)
    old = opening.kind
    opening.kind = kind
    if kind != "window":
        opening.sill_m = 0.0
        opening.mullion_count = 0
        opening.mullion_u = []
    elif old != "window" and float(opening.sill_m) <= 0.0 and op.params.get("sill_m") is None:
        opening.sill_m = min(OPENING_DEFAULTS["window"][0], max(0.0, float(opening.head_m) - 0.4))
    sill = _number(op.params, "sill_m")
    if sill is not None and kind == "window":
        _in_range("sill", float(sill), 0.0, max(0.0, float(opening.head_m) - 0.3))
        opening.sill_m = float(sill)
        opening.edited_sizes = [name for name in OPENING_SIZES if name in opening.edited_sizes or name == "sill_m"]
    if kind != "door":
        opening.hinge_side, opening.swing_side, opening.leaf_angle_deg, opening.leaf_detected = None, None, None, None
    if op.params.get("glazed") is not None:
        opening.glazed = bool(op.params.get("glazed")) and kind != "passage"
    elif kind == "passage":
        opening.glazed = False
    return [Change(opening.id, "opening", "modified", before, snapshot(plan, "opening", opening), f"{old} -> {kind}")]


_OUTLINE = {"type": "array", "minItems": 3, "description": "Closed outline [[x, y], ...] in plan metres.",
            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}}

ROOM_OPS: dict[str, OpSpec] = {
    "add_room": OpSpec(_op_add_room, _schema({
        "outline": _OUTLINE,
        "name_de": {"type": "string", "maxLength": MAX_ROOM_NAME_LENGTH, "description": "German name, e.g. Flur."},
        "name_en": {"type": "string", "maxLength": MAX_ROOM_NAME_LENGTH, "description": "English name, e.g. Hall."},
        "floor_m": {"type": "number", "description": "Floor height above the storey floor (default: measured / 0)."},
        "ceiling_m": {"type": "number", "description": "Ceiling height above the storey floor (default: measured / storey)."},
    }, ["outline", "name_de", "name_en"]),
        "Add a room on an enclosed area that has floor points but no room (it gets a floor slab and a ceiling).", None),
    "set_room_heights": OpSpec(_op_set_room_heights, _schema({
        "target": _TARGET,
        "floor_m": {"type": "number", "description": "Floor height above the storey floor (metres)."},
        "ceiling_m": {"type": "number", "description": "Ceiling height above the storey floor (metres)."},
        "ceiling_from_points": {"type": "boolean", "description": "True = measure the ceiling height from the points."},
        "flat": {"type": "boolean", "description": "True = replace a sloped ceiling by a flat one."},
    }, ["target"]), "Set a room's floor and / or ceiling height (its floor slab and ceiling follow).", "room"),
    "set_furniture_z": OpSpec(_op_set_furniture_z, _schema({
        "target": _TARGET,
        "bottom_m": {"type": "number", "description": "Bottom height above the floor (0 = stands on the floor)."},
        "top_m": {"type": "number", "description": "Top height above the floor."},
    }, ["target"]), "Set a furniture item's bottom and / or top height (wall shelf, hanging cabinet, too high box).",
        "furniture"),
    "add_opening": OpSpec(_op_add_opening, _schema({
        "wall": {"type": "string", "description": "Id of the host wall (e.g. W005)."},
        "kind": {"type": "string", "enum": list(OPENING_KINDS)},
        "position_m": {"type": "number", "description": "Centre of the opening in metres from the wall's start."},
        "center": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                   "description": "Or: a point near the centre in plan metres [x, y] (projected onto the wall)."},
        "width_m": {"type": "number", "minimum": OPENING_WIDTH_RANGE_M[0], "maximum": OPENING_WIDTH_RANGE_M[1]},
        "sill_m": {"type": "number", "description": "Windows: sill height above the floor (default 0.9; 0 = to the floor)."},
        "head_m": {"type": "number", "description": "Head height above the floor (default 2.05 / 2.1)."},
        "glazed": {"type": "boolean", "description": "Glazed door / floor-to-ceiling glazing."},
        "evidence_id": {"type": "string", "description": "Optional: a photo_evidence measurement of this opening (e.g. "
                        "PE4); position, width, sill and head default to the measured ones."},
    }, ["wall", "kind"]), "Add a missing door, window or passage to a wall (width_m required unless evidence_id).", None),
    "set_opening_kind": OpSpec(_op_set_opening_kind, _schema({
        "target": _TARGET,
        "kind": {"type": "string", "enum": list(OPENING_KINDS)},
        "sill_m": {"type": "number", "description": "New sill height when it becomes a window."},
        "glazed": {"type": "boolean", "description": "Glazed door / floor-to-ceiling glazing."},
    }, ["target", "kind"]), "Change what an opening is: door, window or passage.", "opening"),
}

ROOM_NOTES: dict[str, str] = {
    "add_room": "Use room_check first: its floor_without_room boxes show where a room is missing. The outline is clipped "
                "to the wall faces, must not overlap another room and needs floor points inside.",
    "set_room_heights": "Heights in metres above the storey floor. room_check gives measured_ceiling_m. The ceiling and "
                        "the floor are built per room, flush with the room outline (the wall faces).",
    "set_furniture_z": "Use the measured_z_m of element_fit or a points_in_box height histogram. A bottom above 0.05 m "
                       "makes the item wall-mounted / hanging.",
    "add_opening": "Only with evidence: photos show the door / window (photo_evidence {kind, wall} -> evidence_id), or "
                   "the wall points have a hole there (section / points_in_box). The opening must fit inside the wall (extend_wall first when the wall is too "
                   "short) and must not overlap another opening. A glass front to the floor is a window with sill_m 0 "
                   "or a glazed door.",
    "set_opening_kind": "A terrace / balcony door modelled as a window becomes a door (glazed=true); a doorway without "
                        "a leaf is a passage.",
}

__all__ = ["ROOM_NOTES", "ROOM_OPS", "ROOM_OP_NAMES"]
