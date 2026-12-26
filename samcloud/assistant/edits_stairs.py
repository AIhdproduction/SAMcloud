# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stairs of any shape: straight, round / spiral, winding or free, with landings and (curved) railings.

A stair stays the plan dict the detection writes (:attr:`samcloud.bim.plan_model.BuildingPlan.stairs`).  A stair that is not
straight carries three more keys, lengths in plan units like the others:

* ``shape``: ``curved`` | ``free`` (missing = straight);
* ``treads``: the plan outline of every tread from the bottom up, ``riser_count - 1`` rings, one riser apart; the last riser
  arrives at the floor or landing above.  A landing inside the run is simply a large tread;
* ``arc`` (round stairs): ``{"center", "inner_radius_m", "outer_radius_m", "start_deg", "sweep_deg"}`` (sweep > 0 =
  counter-clockwise going up), the measured circle the treads were drawn from.

``landing["outline"]`` may be round; a railing with ``axis`` (``[[x, y, z]]``, its top edge) follows a curve.  ``start``,
``direction_deg``, ``width_m`` and ``tread_depth_m`` describe the walking line.  IFC, DXF and floor openings read this dict."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from samcloud.assistant.edits import (_TARGET, Change, EditError, EditOp, OpSpec, _polygon_of, _require, _room_polygon, _schema,
                                      snapshot, wall_band)
from samcloud.assistant.visible_guard import BECAUSE

BAD = "assistant.edit.bad_params"
RISER_M = (0.10, 0.25)
GOING_M = (0.10, 0.60)  # on the walking line
WIDTH_M = (0.40, 6.0)
SPIRAL_INNER_M = 0.30  # a smaller well is a spindle: spiral stair
ARC_STEP_DEG = 6.0
MAX_RISERS = 60
HEAD_ROOM_M = 1.8  # treads above each other (a full turn) need this much
CONNECT_M = 0.35  # first and last riser meet a floor or landing within this
SLAB_M = 0.70  # largest thickness of the floor above
TREAD_BAND_M = 0.07
MIN_TREAD_POINTS = 3
SAME_RISE = 0.8  # an edited stair takes the place of a found one only when it rises at least this share of its height
MIN_SEEN_TREADS = 0.35  # share of the treads that need points in the scan
_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_RING = {"type": "array", "items": _POINT, "minItems": 3, "maxItems": 96}
SHAPE: dict[str, Any] = {
    "shape": {"type": "string", "enum": ["straight", "curved", "free"]},
    "from_m": {"type": "number", "description": "Foot above the floor of this storey (default 0)."},
    "to_m": {"type": "number", "description": "Arrival above the floor (next floor or landing)."},
    "riser_count": {"type": "integer", "minimum": 2, "maximum": MAX_RISERS, "description": "Risers; the treads are one less."},
    "width_m": {"type": "number", "description": "straight: width of the flight."},
    "start": {**_POINT, "description": "straight: middle of the first riser, plan metres."},
    "direction_deg": {"type": "number", "description": "straight: direction going up, counter-clockwise from +x."},
    "tread_depth_m": {"type": "number", "description": "straight: going of one tread."},
    "center": {**_POINT, "description": "curved: centre of the circle, plan metres."},
    "inner_radius_m": {"type": "number", "description": "curved: 0.02-0.3 = spindle of a spiral stair."},
    "outer_radius_m": {"type": "number"},
    "start_deg": {"type": "number", "description": "curved: angle of the first riser seen from the centre."},
    "sweep_deg": {"type": "number", "description": "curved: angle climbed in total, > 0 counter-clockwise going up."},
    "treads": {"type": "array", "items": _RING, "maxItems": MAX_RISERS,
               "description": "free (winding, bent, with a landing inside): outline of every tread from the bottom up, plan metres."},
    "landing": {"type": "object", "description": "Landing beside the stair: {z_m, outline [[x, y]..]} or round "
                                                 "{z_m, center, radius_m, inner_radius_m?, from_deg?, to_deg?}; null removes it."},
    "railings": {"type": "array", "maxItems": 4, "items": {"type": "object"},
                 "description": "[{side: left | right (going up) | a name, height_m, path?: [[x, y]..] for a free stair}]."},
}


def _number(params: dict[str, Any], key: str, limits: tuple[float, float] | None = None, default: float | None = None) -> float:
    value = params.get(key, default)
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise EditError(f"The stair needs {key}.", key=BAD, params={"param": key}) from None
    if not math.isfinite(number) or limits and not limits[0] <= number <= limits[1]:
        raise EditError(f"{key} = {number:g} is outside {limits[0]:g}..{limits[1]:g}." if limits else f"{key} must be finite.",
                        key=BAD, params={"param": key})
    return number


def _ring(points: Any, name: str) -> Polygon:
    try:
        polygon = Polygon([(float(p[0]), float(p[1])) for p in points])
    except (TypeError, ValueError, IndexError):
        raise EditError(f"{name} must be a ring of [x, y] points.", key=BAD, params={"param": name}) from None
    if not polygon.is_valid or polygon.area < 0.005:
        raise EditError(f"{name} is no closed, simple outline.", key=BAD, params={"param": name})
    return polygon


def _coords(polygon: Polygon) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in list(polygon.exterior.coords)[:-1]]


def sector(center: Any, inner: float, outer: float, start_deg: float, sweep_deg: float) -> list[list[float]]:
    """Ring sector (a full disc or ring half when the inner radius is 0)."""
    steps = max(1, math.ceil(abs(sweep_deg) / ARC_STEP_DEG))
    angles = np.radians(np.linspace(start_deg, start_deg + sweep_deg, steps + 1))
    if abs(sweep_deg) >= 360.0:
        angles = angles[:-1]
    arc = np.column_stack((np.cos(angles), np.sin(angles)))
    ring = [*(arc * outer), *((arc * inner)[::-1] if inner > 1e-6 else [] if abs(sweep_deg) >= 360.0 else [np.zeros(2)])]
    return [[float(center[0] + x), float(center[1] + y)] for x, y in ring]


def build(params: dict[str, Any], storey_m: float) -> dict[str, Any]:
    """The stair dict in plan metres above the floor (``from_z`` / ``to_z`` relative) from tool parameters."""
    shape = str(params.get("shape") or "straight")
    low = _number(params, "from_m", (-6.0, 12.0), 0.0)
    high = _number(params, "to_m", (-6.0, 15.0), storey_m)
    if high - low < 2 * RISER_M[0]:
        raise EditError("to_m must be at least two risers above from_m.", key=BAD, params={"param": "to_m"})
    if shape == "free":
        rings = [_ring(points, f"treads[{index}]") for index, points in enumerate(params.get("treads") or [])]
        count = len(rings) + 1
        if len(rings) < 2:
            raise EditError("A free stair needs the outlines of its treads (at least 2).", key=BAD, params={"param": "treads"})
    else:
        rings = []
        count = int(params.get("riser_count") or max(2, round((high - low) / 0.175)))
    riser = (high - low) / count
    if not 2 <= count <= MAX_RISERS or not RISER_M[0] <= riser <= RISER_M[1]:
        raise EditError(f"{count} risers over {high - low:.2f} m give {riser * 100:.0f} cm per riser (allowed "
                        f"{RISER_M[0] * 100:.0f}-{RISER_M[1] * 100:.0f} cm): correct riser_count, from_m or to_m.", key=BAD, params={"param": "riser_count"})
    stair: dict[str, Any] = {"from_z": low, "to_z": high, "riser_count": count, "riser_height_m": riser}
    if shape == "curved":
        inner = _number(params, "inner_radius_m", (0.0, 30.0))
        outer = _number(params, "outer_radius_m", (0.3, 36.0))
        start, sweep = _number(params, "start_deg", (-720.0, 720.0)), _number(params, "sweep_deg", (-1080.0, 1080.0))
        try:
            center = [float(params["center"][0]), float(params["center"][1])]
        except (KeyError, TypeError, ValueError, IndexError):
            raise EditError("A curved stair needs center [x, y].", key=BAD, params={"param": "center"}) from None
        if not WIDTH_M[0] <= outer - inner <= WIDTH_M[1]:
            raise EditError(f"The flight is {outer - inner:.2f} m wide (outer - inner radius).", key=BAD, params={"param": "outer_radius_m"})
        step = sweep / (count - 1)
        walk = inner + min((outer - inner) / 2, 0.6) if inner >= SPIRAL_INNER_M else inner + (outer - inner) * 0.6
        rings = [_ring(sector(center, max(inner, 0.02), outer, start + index * step, step), "sweep_deg") for index in range(count - 1)]
        first, turn = math.radians(start), math.copysign(90.0, sweep)
        stair.update({"shape": "curved", "start": [center[0] + walk * math.cos(first), center[1] + walk * math.sin(first)],
                      "direction_deg": (start + turn) % 360.0, "width_m": outer - inner, "tread_depth_m": math.radians(abs(step)) * walk,
                      "arc": {"center": center, "inner_radius_m": inner, "outer_radius_m": outer, "start_deg": start, "sweep_deg": sweep},
                      "predefined_type": "SPIRAL_STAIR" if inner < SPIRAL_INNER_M else "CURVED_RUN_STAIR"})
    elif shape == "free":
        centres = [np.asarray(ring.centroid.coords[0]) for ring in rings]
        lengths = [float(np.linalg.norm(b - a)) for a, b in zip(centres[:-1], centres[1:])]
        heading = centres[1] - centres[0]
        unit = heading / max(float(np.linalg.norm(heading)), 1e-9)
        going = float(np.median(lengths))
        stair.update({"shape": "free", "start": [float(v) for v in centres[0] - unit * going / 2],
                      "direction_deg": math.degrees(math.atan2(unit[1], unit[0])) % 360.0, "tread_depth_m": going,
                      "width_m": float(np.median([ring.area for ring in rings]) / max(going, 1e-9)), "predefined_type": "QUARTER_WINDING_STAIR"})
    else:
        try:
            foot = [float(params["start"][0]), float(params["start"][1])]
        except (KeyError, TypeError, ValueError, IndexError):
            raise EditError("A straight stair needs start [x, y].", key=BAD, params={"param": "start"}) from None
        angle = math.radians(_number(params, "direction_deg", (-720.0, 720.0)))
        going, width = _number(params, "tread_depth_m", GOING_M, 0.28), _number(params, "width_m", WIDTH_M)
        ahead, left = np.asarray((math.cos(angle), math.sin(angle))), np.asarray((-math.sin(angle), math.cos(angle)))
        run = (count - 1) * going
        whole = Polygon([tuple(np.asarray(foot) + ahead * s + left * t) for s, t in ((0, -width / 2), (run, -width / 2), (run, width / 2), (0, width / 2))])
        stair.update({"start": foot, "direction_deg": math.degrees(angle) % 360.0, "width_m": width, "tread_depth_m": going, "footprint": _coords(whole)})
    if rings:
        _check_treads(rings, riser, stair["tread_depth_m"], stair["width_m"])
        whole = unary_union([ring.buffer(0.005, join_style=2) for ring in rings]).buffer(-0.005, join_style=2)
        stair.update({"treads": [_coords(ring) for ring in rings], "footprint": _coords(max(getattr(whole, "geoms", [whole]), key=lambda part: part.area))})
    landing = _landing(params.get("landing"), stair)
    if landing:
        stair["landing"] = landing
    stair["railings"] = [_railing(item, stair) for item in params.get("railings") or []]
    return stair


def _check_treads(rings: list[Polygon], riser: float, going: float, width: float) -> None:
    if not GOING_M[0] <= going <= 3.0 or not WIDTH_M[0] <= width <= WIDTH_M[1]:
        raise EditError(f"Treads of {going:.2f} m going and {width:.2f} m width are no stair.", key=BAD, params={"param": "treads"})
    for index, ring in enumerate(rings):
        if index and ring.distance(rings[index - 1]) > 0.03:
            raise EditError(f"Tread {index + 1} does not touch tread {index}: the stair would be in pieces.", key=BAD, params={"param": "treads"})
        for lower in range(index):
            if (index - lower) * riser < HEAD_ROOM_M and ring.intersection(rings[lower]).area > 0.15 * min(ring.area, rings[lower].area):
                raise EditError(f"Treads {lower + 1} and {index + 1} lie on top of each other without head room.", key=BAD, params={"param": "treads"})


def _landing(spec: Any, stair: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(spec, dict) or not spec:
        return None
    z = _number(spec, "z_m", (stair["from_z"] - 0.05, stair["to_z"] + 0.05), stair["to_z"])
    points = spec.get("outline")
    if points is None:
        if not isinstance(spec.get("center"), (list, tuple)) or len(spec["center"]) != 2:
            raise EditError("The landing needs outline, or center and radius_m.", key=BAD, params={"param": "landing"})
        first, last = float(spec.get("from_deg") or 0.0), float(spec.get("to_deg") if spec.get("to_deg") is not None else 360.0)
        inner = _number(spec, "inner_radius_m", (0.0, 30.0), 0.0) if abs(last - first) < 360.0 else 0.0
        points = sector(spec["center"], inner, _number(spec, "radius_m", (0.2, 36.0)), first, last - first)
    outline = _ring(points, "landing")
    if outline.distance(Polygon(stair["footprint"])) > 0.05:
        raise EditError("The landing does not touch the stair.", key=BAD, params={"param": "landing"})
    return {"outline": _coords(outline), "z": z}


def _railing(spec: Any, stair: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise EditError("railings must be a list of {side, height_m}.", key=BAD, params={"param": "railings"})
    side = str(spec.get("side") or "left")[:20]
    height = _number(spec, "height_m", (0.4, 1.6), 0.9)
    railing: dict[str, Any] = {"side": side, "height_m": height, "measured": bool(spec.get("measured", False))}
    low, riser, count = stair["from_z"], stair["riser_height_m"], stair["riser_count"]
    if spec.get("path"):
        points = [(float(p[0]), float(p[1])) for p in spec["path"]]
        rings = [Polygon(ring) for ring in stair.get("treads") or []]
        if len(points) < 2 or not rings:
            raise EditError("A railing path needs 2 points and a stair with treads.", key=BAD, params={"param": "railings"})
        axis = []
        for point in points:
            nearest = min(range(len(rings)), key=lambda index: rings[index].distance(Point(point)))
            if rings[nearest].distance(Point(point)) > 0.3:
                raise EditError("The railing path leaves the stair.", key=BAD, params={"param": "railings"})
            axis.append([*point, low + (nearest + 1) * riser + height])
        railing["axis"] = axis
    elif stair.get("arc"):
        arc = stair["arc"]
        outside = (side == "right") == (arc["sweep_deg"] > 0)  # counter-clockwise: the well is on the left
        radius = max(arc["outer_radius_m"] - 0.04 if outside else arc["inner_radius_m"] + 0.04, 0.03)
        steps = max(count - 1, math.ceil(abs(arc["sweep_deg"]) / ARC_STEP_DEG))
        railing["axis"] = [[arc["center"][0] + radius * math.cos(angle), arc["center"][1] + radius * math.sin(angle),
                            low + riser + (stair["to_z"] - low - riser) * index / steps + height]
                           for index in range(steps + 1) for angle in [math.radians(arc["start_deg"] + arc["sweep_deg"] * index / steps)]]
    elif stair.get("treads"):
        raise EditError("A railing of a free stair needs its path.", key=BAD, params={"param": "railings"})
    elif side not in ("left", "right"):
        raise EditError("side must be left or right (going up).", key=BAD, params={"param": "railings"})
    return railing


# --------------------------------------------------------------------------------------------------------- plan checks

def _storey_m(ctx: Any) -> float:
    ceiling = ctx.plan.ceiling_z
    return (float(ceiling) - float(ctx.plan.floor_z)) / ctx.upm if ceiling is not None and ceiling > ctx.plan.floor_z else 2.6


def inside_share(ctx: Any, footprint: Any) -> float:
    """Share of a footprint (plan metres) inside the building outline; 1 when the plan has neither rooms nor walls."""
    from shapely import affinity

    upm = ctx.upm
    parts = [room for room in (_room_polygon(item) for item in ctx.plan.rooms) if room is not None] + [wall_band(wall, upm) for wall in ctx.plan.walls]
    if not parts or footprint.area <= 0:
        return 1.0
    building = affinity.scale(unary_union(parts).convex_hull, 1.0 / upm, 1.0 / upm, origin=(0, 0)).buffer(0.1)
    return float(footprint.intersection(building).area / footprint.area)


def _check_in_plan(ctx: Any, stair: dict[str, Any], own_id: str | None) -> None:
    plan, upm = ctx.plan, ctx.upm
    if inside_share(ctx, Polygon(stair["footprint"])) < 0.9:
        raise EditError("The stair lies outside the building.", key=BAD, params={"param": "start"})
    floor = float(plan.floor_z)
    levels = [0.0]
    storey = _storey_m(ctx)
    for other in plan.stairs:
        if str(other.get("id")) != own_id:
            levels += [(float(other[key]) - floor) / upm for key in ("from_z", "to_z") if other.get(key) is not None]
            if isinstance(other.get("landing"), dict):
                levels.append((float(other["landing"]["z"]) - floor) / upm)
    if stair.get("landing"):
        levels.append(stair["landing"]["z"])
    reach = max(CONNECT_M, 1.5 * stair["riser_height_m"])
    if stair["from_z"] > -CONNECT_M and min(abs(stair["from_z"] - level) for level in levels) > reach:
        raise EditError(f"The stair starts in the air ({stair['from_z']:.2f} m above the floor): from_m must be a floor or a landing.",
                        key=BAD, params={"param": "from_m"})
    arrives = storey - CONNECT_M <= stair["to_z"] <= storey + SLAB_M or min(abs(stair["to_z"] - level) for level in levels) <= reach
    if not arrives:
        raise EditError(f"The stair ends in the air at {stair['to_z']:.2f} m: to_m must be the next floor (ceiling at {storey:.2f} m plus the "
                        "slab), a landing or another flight.", key=BAD, params={"param": "to_m"})


def tread_support(cloud: Any, stair: dict[str, Any], upm: float, floor_z: float) -> tuple[int, int]:
    """(treads with scan points at their height, treads) of a stair dict in plan units."""
    rings = [Polygon([(x / upm, y / upm) for x, y in ring]) for ring in stair.get("treads") or []]
    count = int(stair["riser_count"])
    if not rings:
        angle = math.radians(float(stair["direction_deg"]))
        ahead, left = np.asarray((math.cos(angle), math.sin(angle))), np.asarray((-math.sin(angle), math.cos(angle)))
        foot, going, half = np.asarray(stair["start"], float)[:2] / upm, float(stair["tread_depth_m"]), float(stair["width_m"]) / 2
        rings = [Polygon([tuple(foot + ahead * s + left * t) for s, t in ((k * going, -half), ((k + 1) * going, -half), ((k + 1) * going, half), (k * going, half))])
                 for k in range(count - 1)]
    low, high = ((float(stair[key]) - floor_z) / upm for key in ("from_z", "to_z"))
    seen = 0
    import shapely

    for index, ring in enumerate(rings, start=1):
        x0, y0, x1, y1 = ring.bounds
        z = low + (high - low) * index / count
        found = cloud.select({"x": [x0, x1], "y": [y0, y1], "z": [z - TREAD_BAND_M, z + TREAD_BAND_M]})
        xy = cloud.xy_m(found)
        seen += len(xy) > 0 and int(shapely.contains_xy(ring, xy[:, 0], xy[:, 1]).sum()) >= MIN_TREAD_POINTS
    return seen, len(rings)


def _native(ctx: Any, stair: dict[str, Any]) -> dict[str, Any]:
    """Plan units and absolute heights, as the detection writes them."""
    upm, floor = ctx.upm, float(ctx.plan.floor_z)
    out = copy.deepcopy(stair)

    def flat(points: Any) -> list[list[float]]:
        return [[float(x) * upm, float(y) * upm] for x, y in points]

    out["start"] = [value * upm for value in stair["start"]]
    out["footprint"] = flat(stair["footprint"])
    for key in ("from_z", "to_z"):
        out[key] = floor + stair[key] * upm
    if stair.get("treads"):
        out["treads"] = [flat(ring) for ring in stair["treads"]]
    if stair.get("arc"):
        out["arc"]["center"] = [value * upm for value in stair["arc"]["center"]]
    if stair.get("landing"):
        out["landing"] = {"outline": flat(stair["landing"]["outline"]), "z": floor + stair["landing"]["z"] * upm}
    for railing in out["railings"]:
        if railing.get("axis"):
            railing["axis"] = [[x * upm, y * upm, floor + z * upm] for x, y, z in railing["axis"]]
    return out


def _params_of(ctx: Any, stair: dict[str, Any]) -> dict[str, Any]:
    """The tool parameters that describe an existing stair: ``set_stair`` changes only what it is given."""
    upm, floor = ctx.upm, float(ctx.plan.floor_z)
    params: dict[str, Any] = {"shape": stair.get("shape") or "straight", "from_m": (float(stair["from_z"]) - floor) / upm,
                              "to_m": (float(stair["to_z"]) - floor) / upm, "riser_count": int(stair["riser_count"]),
                              "width_m": float(stair["width_m"]), "start": [float(v) / upm for v in stair["start"][:2]],
                              "direction_deg": float(stair["direction_deg"]), "tread_depth_m": float(stair["tread_depth_m"])}
    if stair.get("arc"):
        params.update({**stair["arc"], "center": [float(v) / upm for v in stair["arc"]["center"]]})
    if stair.get("treads"):
        params["treads"] = [[[x / upm, y / upm] for x, y in ring] for ring in stair["treads"]]
    if isinstance(stair.get("landing"), dict):
        params["landing"] = {"outline": [[x / upm, y / upm] for x, y in stair["landing"]["outline"]], "z_m": (float(stair["landing"]["z"]) - floor) / upm}
    params["railings"] = [{"side": item["side"], "height_m": item["height_m"], "measured": bool(item.get("measured")),
                           **({"path": [[x / upm, y / upm] for x, y, _z in item["axis"]]} if item.get("axis") and not stair.get("arc") else {})}
                          for item in stair.get("railings") or []]
    return params


def _finish(ctx: Any, params: dict[str, Any], own_id: str | None) -> dict[str, Any]:
    metric = build(params, _storey_m(ctx))
    _check_in_plan(ctx, metric, own_id)
    stair = _native(ctx, metric)
    if ctx.cloud is not None:
        seen, treads = tread_support(ctx.cloud, stair, ctx.upm, float(ctx.plan.floor_z))
        if seen < MIN_SEEN_TREADS * treads:
            raise EditError(f"The scan shows only {seen} of {treads} treads at these heights: measure the stair again (section, "
                            "points_in_box): position, first riser, riser count.", key="assistant.edit.no_evidence", params={"kind": "stair"})
        stair["confidence"] = round(seen / treads, 2)
    return stair


def _same_place(plan: Any, stair: dict[str, Any]) -> list[tuple[dict[str, Any], float, float]]:
    """``(stair, share of it under the new one, share of the new one under it)`` of the automatic stairs at the same height."""
    new = _polygon_of(stair.get("footprint"))
    found = []
    for other in plan.stairs:
        old = _polygon_of(other.get("footprint"))
        if new is None or old is None or (other.get("evidence") or {}).get("assistant"):
            continue
        low, high = max(float(stair["from_z"]), float(other["from_z"])), min(float(stair["to_z"]), float(other["to_z"]))
        if high - low < 0.5 * min(float(item["to_z"]) - float(item["from_z"]) for item in (stair, other)):
            continue  # another storey's flight above or below it
        area = new.intersection(old).area
        found.append((other, area / max(old.area, 1e-9), area / max(new.area, 1e-9)))
    return found


def _replace_found(ctx: Any, stair: dict[str, Any], other: dict[str, Any]) -> Change:
    """The computation has found this stair itself since the edit was made: one stair stays.  The user's takes its place; an
    automatic one only when it rises as far and the points back it at least as well, else the edit is refused."""
    def height(item: dict[str, Any]) -> float:
        return float(item["to_z"]) - float(item["from_z"])

    if ctx.scan is not None:  # an automatic edit; the user's needs no evidence
        found = {"id": str(other.get("id"))}
        if height(stair) < SAME_RISE * height(other):
            raise EditError(f"The new computation found stair {found['id']} here itself and it rises higher than the one of this edit.",
                            key="assistant.edit.stair_higher", params=found)
        cloud = ctx.scan()
        if cloud is None:
            raise EditError(f"The point cloud cannot be read, so stair {found['id']} was not replaced.",
                            key="assistant.edit.stair_no_cloud", params=found)
        new, old = (tread_support(cloud, item, ctx.upm, float(ctx.plan.floor_z)) for item in (stair, other))
        if new[0] / max(new[1], 1) * height(stair) < old[0] / max(old[1], 1) * height(other) - 1e-6:
            raise EditError(f"The new computation found stair {found['id']} here itself and the scan backs it better than this edit.",
                            key="assistant.edit.stair_better", params=found)
    change = Change(str(other.get("id")), "stair", "removed", snapshot(ctx.plan, "stair", other), None, "replaced by the edited stair")
    ctx.plan.stairs.remove(other)
    return change


def _op_add_stair(ctx: Any, op: EditOp) -> list[Change]:
    stored = op.params.get("_stair")
    stair = copy.deepcopy(stored) if isinstance(stored, dict) else _finish(ctx, op.params, None)
    same = _same_place(ctx.plan, stair)
    replaced: list[Change] = []
    if not isinstance(stored, dict):  # an automatic stair that was there already is a case for delete_stair
        ctx.resolved["_beside"] = any(max(mine, its) >= 0.5 for _other, mine, its in same)
    elif not op.params.get("_beside"):  # the computation has found this stair since: one stair, the edited one
        for other, covered, inside in same:
            if covered >= 0.5:
                replaced.append(_replace_found(ctx, stair, other))
            elif inside >= 0.5:  # only a part of the larger stair that is there now
                raise EditError(f"The new computation found the whole stair {other.get('id')} here: this edit added a part of it.",
                                key="assistant.edit.stair_found", params={"id": str(other.get("id"))})
    numbers = [int(digits) for item in ctx.plan.stairs if (digits := "".join(filter(str.isdigit, str(item.get("id")))))]
    ctx.resolved["_stair"] = copy.deepcopy(stair)
    stair = {"id": f"S{max(numbers, default=0) + 1:03d}", **stair, "evidence": {"assistant": True}}
    ctx.plan.stairs.append(stair)
    ctx.plan.source["stairs_edited"] = True
    return [*replaced, Change(stair["id"], "stair", "added", None, snapshot(ctx.plan, "stair", stair), f"{stair.get('shape') or 'straight'} stair")]


def _op_set_stair(ctx: Any, op: EditOp) -> list[Change]:
    stair = _require(ctx.plan, op.target, "stair")
    before = snapshot(ctx.plan, "stair", stair)
    old = copy.deepcopy(stair)
    stored = op.params.get("_stair")
    if isinstance(stored, dict):
        new = copy.deepcopy(stored)
    else:
        given = {key: value for key, value in op.params.items() if not key.startswith("_")}
        if not given:
            raise EditError("set_stair needs something to change.", key=BAD, params={"param": "shape"})
        if given.get("treads") and "shape" not in given:
            given["shape"] = "free"
        new = _finish(ctx, {**_params_of(ctx, stair), **given}, str(op.target))
    ctx.resolved["_stair"] = copy.deepcopy(new)
    # what was measured and is not part of the shape stays (waist, evidence)
    kept = {key: value for key, value in old.items() if key in ("id", "waist_m", "waist_measured", "evidence")}
    stair.clear()
    stair.update({**new, **kept, "evidence": {**(old.get("evidence") or {}), "assistant": True}})
    ctx.plan.source["stairs_edited"] = True
    return [Change(str(op.target), "stair", "modified", before, snapshot(ctx.plan, "stair", stair), f"{stair.get('shape') or 'straight'} stair")]


def _op_delete_stair(ctx: Any, op: EditOp) -> list[Change]:
    stair = _require(ctx.plan, op.target, "stair")
    before = snapshot(ctx.plan, "stair", stair)
    ctx.plan.stairs.remove(stair)
    ctx.plan.source["stairs_edited"] = True
    return [Change(str(op.target), "stair", "removed", before, None)]


def stair_snapshot(plan: Any, stair: dict[str, Any]) -> dict[str, Any]:
    upm, floor = plan.units_per_metre or 1.0, float(plan.floor_z)
    polygon = _polygon_of(stair.get("footprint"))
    centre = polygon.centroid if polygon is not None else Point(*[float(v) for v in stair["start"][:2]])
    entry = {"id": str(stair.get("id")), "type": "stair", "shape": stair.get("shape") or "straight",
             "center": [round(centre.x / upm, 3), round(centre.y / upm, 3)], "from_m": round((float(stair["from_z"]) - floor) / upm, 3),
             "to_m": round((float(stair["to_z"]) - floor) / upm, 3), "riser_count": int(stair["riser_count"]),
             "riser_height_m": round(float(stair["riser_height_m"]), 3), "tread_depth_m": round(float(stair["tread_depth_m"]), 3),
             "width_m": round(float(stair["width_m"]), 3), "direction_deg": round(float(stair["direction_deg"]), 1),
             "railings": [str(item.get("side")) for item in stair.get("railings") or []], "landing": bool(stair.get("landing"))}
    if stair.get("arc"):
        entry["arc"] = {key: value if key != "center" else [round(float(v) / upm, 3) for v in value] for key, value in stair["arc"].items()}
    return entry


_PLAIN = {name: {key: copy.deepcopy(value) for key, value in entry.items() if key != "description"} for name, entry in SHAPE.items()}
STAIR_OPS: dict[str, OpSpec] = {
    "add_stair": OpSpec(_op_add_stair, _schema(copy.deepcopy(SHAPE), ["shape"]),
                        "Add a stair the scan shows: straight, round / spiral (curved) or winding (free), with landing and railings.", None),
    "set_stair": OpSpec(_op_set_stair, _schema({"target": _TARGET, **_PLAIN}, ["target"]),
                        "Correct a stair: shape (straight flight that is round or winding in the scan), position, treads, heights, "
                        "landing, railings. Parameters as in add_stair; only the given values change.", "stair"),
    "delete_stair": OpSpec(_op_delete_stair, _schema({"target": _TARGET, "because": BECAUSE}, ["target"]),
                           "Delete a stair that does not exist.", "stair"),
}
STAIR_NOTES = {
    "add_stair": "Measured from the points: horizontal sections at several heights show the treads. Round: {shape: 'curved', center: [4.2, 3.1], "
                 "inner_radius_m: 0.1, outer_radius_m: 0.9, start_deg: 200, sweep_deg: 300, to_m: 2.75, riser_count: 15, railings: "
                 "[{side: 'right', height_m: 0.9}]}. Refused when the treads are not in the scan or the stair ends in the air.",
}

__all__ = ["STAIR_NOTES", "STAIR_OPS", "build", "sector", "stair_snapshot", "tread_support"]
