# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Edit operation of the indoor AI review: rebuild a furniture item's clean parametric parts from measured parameters.

``set_furniture_structure`` replaces the solids of one item by clean boxes inside its current footprint (its oriented
box: width = longer side, depth = shorter side), from parameters the agent measured (``furniture_shape_probe``,
``element_fit``, photos):

* ``table``: top slab (``top_thickness_m``) + legs (``leg_count`` 4 = corners, 2 = side frames, 1 = central pedestal;
  ``leg_size_m`` thick, ``leg_inset_m`` from the edge) -- free space below instead of a block;
* ``chair``: seat (``seat_height_m``, ``seat_thickness_m``), back (``back_height_m``, ``back_thickness_m``, at the
  ``back_side``) and thin legs (``leg_count`` 4 or 1 = pedestal);
* ``cabinet``: body on an optional plinth (``plinth_m``);
* ``shelf``: two sides, top / bottom and the ``board_heights_m`` (open shelf boards).

The top height is the item's current top (``set_furniture_z`` / ``resize_furniture`` change it).  The TRELLIS shape of
the probe is never written: only these boxes.  Coordinates: metres; replays deterministically (all values in the op).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.edits import Change, EditError, EditOp, OpSpec, _Context, _in_range, _number, _polygon_of, _require, snapshot

STRUCTURES = ("table", "chair", "cabinet", "shelf")
SIDES = ("front", "back", "left", "right")
THIN_RANGE_M = (0.01, 0.30)
_TARGET = {"type": "string", "description": "Id of the furniture item (e.g. F012)."}


def _axes(polygon: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    from samcloud.assistant.edits_review import _item_axes

    return _item_axes(polygon)


def _box(role: str, centre: np.ndarray, axis_w: np.ndarray, axis_d: np.ndarray, u: tuple[float, float], v: tuple[float, float],
         z: tuple[float, float], upm: float) -> dict[str, Any]:
    """Box solid (plan dict) spanning u (along width axis) x v (along depth axis), local units, z local units."""
    corners = [centre + axis_w * a + axis_d * b for a, b in ((u[0], v[0]), (u[1], v[0]), (u[1], v[1]), (u[0], v[1]))]
    middle = centre + axis_w * (0.5 * (u[0] + u[1])) + axis_d * (0.5 * (v[0] + v[1]))
    return {
        "type": "box", "role": role, "part_source": "assistant",
        "z_min": round(float(z[0]), 4), "z_max": round(float(z[1]), 4),
        "outline": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in corners],
        "center": [round(float(middle[0]), 4), round(float(middle[1]), 4)],
        "dims_m": [round(abs(u[1] - u[0]) / upm, 4), round(abs(v[1] - v[0]) / upm, 4), round((z[1] - z[0]) / upm, 4)],
        "rotation_deg": round(math.degrees(math.atan2(axis_w[1], axis_w[0])), 3),
    }


def _value(params: dict, name: str, default: float, low: float, high: float) -> float:
    value = _number(params, name)
    value = default if value is None else float(value)
    _in_range(name, value, low, high)
    return value


def build_structure(structure: str, params: dict, polygon: Any, floor: float, top: float, upm: float) -> list[dict[str, Any]]:
    """The solids of ``structure`` inside ``polygon`` from the floor (local units) to ``top`` (local units)."""
    centre, axis_w, axis_d, length_w, length_d = _axes(polygon)
    hw, hd = 0.5 * length_w, 0.5 * length_d
    height_m = (top - floor) / upm
    if height_m < 0.1:
        raise EditError("The item is too low for a structure (set its top first).", key="assistant.edit.bad_params",
                        params={"param": "top_m"})
    solids: list[dict[str, Any]] = []
    if structure == "table":
        thickness = _value(params, "top_thickness_m", 0.03, 0.01, 0.15) * upm
        leg = _value(params, "leg_size_m", 0.05, *THIN_RANGE_M) * upm
        inset = _value(params, "leg_inset_m", 0.03, 0.0, 0.5) * upm
        count = int(_value(params, "leg_count", 4, 1, 4))
        solids.append(_box("top", centre, axis_w, axis_d, (-hw, hw), (-hd, hd), (top - thickness, top), upm))
        z = (floor, top - thickness)
        if count == 1:
            solids.append(_box("leg", centre, axis_w, axis_d, (-leg / 2, leg / 2), (-leg / 2, leg / 2), z, upm))
        elif count == 2:  # side frames along the depth
            for sign in (-1, 1):
                x0 = sign * (hw - inset) - (leg if sign > 0 else 0.0)
                solids.append(_box("leg", centre, axis_w, axis_d, (x0, x0 + leg), (-hd + inset, hd - inset), z, upm))
        else:
            for su in (-1, 1):
                for sv in (-1, 1):
                    u0 = su * (hw - inset) - (leg if su > 0 else 0.0)
                    v0 = sv * (hd - inset) - (leg if sv > 0 else 0.0)
                    solids.append(_box("leg", centre, axis_w, axis_d, (u0, u0 + leg), (v0, v0 + leg), z, upm))
    elif structure == "chair":
        seat_h = _value(params, "seat_height_m", min(0.46, 0.6 * height_m), 0.15, 1.0) * upm
        seat_t = _value(params, "seat_thickness_m", 0.04, 0.01, 0.25) * upm
        back_t = _value(params, "back_thickness_m", 0.04, *THIN_RANGE_M) * upm
        leg = _value(params, "leg_size_m", 0.03, *THIN_RANGE_M) * upm
        count = int(_value(params, "leg_count", 4, 1, 4))
        back_side = str(params.get("back_side") or "back")
        if back_side not in SIDES:
            raise EditError(f"back_side must be one of {', '.join(SIDES)}.", key="assistant.edit.bad_params",
                            params={"param": "back_side"})
        seat_top = floor + seat_h
        if seat_top >= top:
            raise EditError("seat_height_m must be below the chair's top.", key="assistant.edit.bad_params",
                            params={"param": "seat_height_m"})
        solids.append(_box("seat", centre, axis_w, axis_d, (-hw, hw), (-hd, hd), (seat_top - seat_t, seat_top), upm))
        # back: the depth side named back/front, or the width side named left/right
        if back_side in ("back", "front"):
            sign = 1 if back_side == "back" else -1
            v = (hd - back_t, hd) if sign > 0 else (-hd, -hd + back_t)
            solids.append(_box("back", centre, axis_w, axis_d, (-hw, hw), v, (seat_top, top), upm))
        else:
            sign = 1 if back_side == "right" else -1
            u = (hw - back_t, hw) if sign > 0 else (-hw, -hw + back_t)
            solids.append(_box("back", centre, axis_w, axis_d, u, (-hd, hd), (seat_top, top), upm))
        z = (floor, seat_top - seat_t)
        if count == 1:
            solids.append(_box("leg", centre, axis_w, axis_d, (-leg / 2, leg / 2), (-leg / 2, leg / 2), z, upm))
        else:
            for su in (-1, 1):
                for sv in (-1, 1):
                    u0 = su * hw - (leg if su > 0 else 0.0)
                    v0 = sv * hd - (leg if sv > 0 else 0.0)
                    solids.append(_box("leg", centre, axis_w, axis_d, (u0, u0 + leg), (v0, v0 + leg), z, upm))
    elif structure == "cabinet":
        plinth = _value(params, "plinth_m", 0.0, 0.0, 0.3) * upm
        if plinth > 0:
            inset = min(0.05 * upm, 0.25 * length_d)
            solids.append(_box("plinth", centre, axis_w, axis_d, (-hw + inset, hw - inset), (-hd + inset, hd - inset),
                               (floor, floor + plinth), upm))
        solids.append(_box("body", centre, axis_w, axis_d, (-hw, hw), (-hd, hd), (floor + plinth, top), upm))
    elif structure == "shelf":
        board = _value(params, "board_thickness_m", 0.02, 0.005, 0.10) * upm
        side = _value(params, "side_thickness_m", 0.02, 0.005, 0.15) * upm
        heights = params.get("board_heights_m") or []
        if not isinstance(heights, list) or len(heights) > 20:
            raise EditError("board_heights_m must be a list of at most 20 heights.", key="assistant.edit.bad_params",
                            params={"param": "board_heights_m"})
        for sign in (-1, 1):
            u = (hw - side, hw) if sign > 0 else (-hw, -hw + side)
            solids.append(_box("side", centre, axis_w, axis_d, u, (-hd, hd), (floor, top), upm))
        levels = sorted({0.0, *[float(h) for h in heights], (top - floor) / upm - board / upm})
        for level in levels:
            _in_range("board height", level, 0.0, height_m)
            z0 = floor + level * upm
            solids.append(_box("board", centre, axis_w, axis_d, (-hw + side, hw - side), (-hd, hd),
                               (z0, min(z0 + board, top)), upm))
    else:
        raise EditError(f"structure must be one of {', '.join(STRUCTURES)}.", key="assistant.edit.bad_params",
                        params={"param": "structure"})
    return solids


def _op_set_furniture_structure(ctx: _Context, op: EditOp) -> list[Change]:
    plan, upm = ctx.plan, ctx.upm
    item = _require(plan, op.target, "furniture")
    polygon = _polygon_of(item.footprint)
    if polygon is None:
        raise EditError(f"Furniture {item.id} has no usable outline.", key="assistant.edit.geometry", params={"id": item.id})
    structure = str(op.params.get("structure") or "")
    floor = float(plan.floor_z)
    if item.z_max is not None:
        top = float(item.z_max)
    else:
        from samcloud.assistant.edits import furniture_height_m

        top = floor + furniture_height_m(plan, item) * upm
    bottom = floor if structure != "cabinet" or item.z_min is None else max(floor, float(item.z_min))
    before = snapshot(plan, "furniture", item)
    item.solids = build_structure(structure, op.params, polygon, bottom, top, upm)
    item.mesh = None
    item.shape_source = "parametric"
    item.z_min, item.z_max = bottom, top
    item.z_source = "assistant" if item.z_source == "default" else item.z_source
    item.fit = {**(item.fit or {}), "structure": structure, "structure_by": "assistant"}
    note = f"{structure}: {len(item.solids)} parts"
    return [Change(item.id, "furniture", "modified", before, snapshot(plan, "furniture", item), note)]


_NUMBER = {"type": "number"}
STRUCTURE_OPS: dict[str, OpSpec] = {
    "set_furniture_structure": OpSpec(_op_set_furniture_structure, {
        "type": "object",
        "properties": {
            "target": _TARGET,
            "structure": {"type": "string", "enum": list(STRUCTURES)},
            **{key: _NUMBER for key in ("top_thickness_m", "leg_size_m", "leg_inset_m", "seat_height_m", "seat_thickness_m",
                                        "back_thickness_m", "plinth_m", "board_thickness_m", "side_thickness_m")},
            "leg_count": {"type": "integer", "minimum": 1, "maximum": 4},
            "back_side": {"type": "string", "enum": list(SIDES)},
            "board_heights_m": {"type": "array", "items": _NUMBER, "maxItems": 20},
        },
        "required": ["target", "structure"],
        "additionalProperties": False,
    }, "Rebuild a furniture item's clean parts from measured values: table (top, legs), chair (seat, back, legs), cabinet "
       "(plinth), shelf (board heights above the floor).",
        "furniture"),
}
STRUCTURE_NOTES = {
    "set_furniture_structure": "Values from furniture_shape_probe; footprint and top stay, only clean boxes (never a mesh).",
}
STRUCTURE_OP_NAMES = tuple(STRUCTURE_OPS)
