# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Edit operations of the indoor plan the automatic AI review needs on top of the full-control set.

* ``set_wall_height``: a wall's height (or back to the storey / ceiling height);
* ``extend_wall``: lengthen / shorten a wall at its start and / or end along its own axis (closing gaps, cutting
  overshoots); faces and wall bodies follow, hosted openings must stay inside;
* ``convert_wall_to_furniture``: a "wall" that is really a wardrobe, cabinet, shelf ... becomes a furniture item of that
  kind (footprint = the wall band, height from the point cloud when it is loaded, else the wall height); the wall and the
  openings it hosted are removed.  The furniture kind decides label, IFC class and DXF block like every furniture item;
* ``resize_furniture``: width / depth along the item's own axes (about its centre) and / or its height;
* ``resize_ceiling_object``: width / depth of a ceiling object (lamp, detector, ...) about its centre;
* ``merge_walls``: two collinear pieces of one straight wall (same direction, same line, same thickness, touching or
  with a small gap) become one wall; the other piece's openings move to it;
* ``split_wall``: a wall is split in two at a point on its axis (not inside an opening); its openings stay with the piece
  they are on.

They are registered in :data:`samcloud.assistant.edits_full.FULL_OPS` (tool tier "full"), go through the same
:class:`~samcloud.assistant.edits.Proposal`, the QA and the edit history, and replay deterministically after a recompute
(the converted item is stored with the op).  Coordinates are plan metres, heights metres above the floor.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from samcloud.assistant.edits import (
    MIN_WALL_LENGTH_M,
    Change,
    EditError,
    EditOp,
    OpSpec,
    _check_in_host,
    _Context,
    _face_a_side,
    _in_range,
    _kind,
    _next_furniture_id,
    _number,
    _polygon_of,
    _rebuild_faces,
    _require,
    _schema,
    _storey_height_m,
    _transform_furniture,
    _update_bodies,
    _wall_axis,
    opening_overhang_m,
    snapshot,
    wall_band,
)
from samcloud.assistant.evidence import FURNITURE_KINDS
from samcloud.bim.plan_model import PlanFurniture

WALL_HEIGHT_RANGE_M = (0.3, 10.0)
MAX_WALL_EXTEND_M = 8.0  # also through a span hidden behind furniture (wall_continuation measures it)
FURNITURE_DIM_RANGE_M = (0.05, 8.0)
FURNITURE_HEIGHT_RANGE_M = (0.02, 4.0)
CONVERT_MAX_THICKNESS_M = 1.2  # a converted "wall" deeper than this is no furniture
CONVERT_TOP_PERCENTILE = 98.0
REVIEW_OP_NAMES = ("set_wall_height", "extend_wall", "convert_wall_to_furniture", "resize_furniture",
                   "resize_ceiling_object", "merge_walls", "split_wall")
MERGE_MAX_ANGLE_DEG = 3.0
MERGE_MAX_OFFSET_M = 0.05
MERGE_MAX_GAP_M = 0.30
MERGE_BRIDGE_MAX_GAP_M = 8.0  # with max_gap_m: bridge a span hidden behind furniture / a kitchen front
MERGE_MAX_THICKNESS_DIFF_M = 0.03
SPLIT_MIN_PIECE_M = 0.20
CEILING_DIM_RANGE_M = (0.02, 6.0)

_TARGET = {"type": "string", "description": "Plan id of the element (e.g. W003, F007)."}
_KIND = {"type": "string", "enum": sorted(FURNITURE_KINDS)}


# --------------------------------------------------------------------------------------------------------- walls

def _op_set_wall_height(ctx: _Context, op: EditOp) -> list[Change]:
    wall = _require(ctx.plan, op.target, "wall")
    before = snapshot(ctx.plan, "wall", wall)
    if bool(op.params.get("to_ceiling")):
        if op.params.get("height_m") is not None:
            raise EditError("Give either height_m or to_ceiling, not both.", key="assistant.edit.bad_params",
                            params={"param": "height_m"})
        wall.height_m = None
        wall.height_source = "storey"
        note = "height = storey / ceiling"
    else:
        height = float(_number(op.params, "height_m", required=True))
        storey = _storey_height_m(ctx.plan)
        _in_range("height", height, WALL_HEIGHT_RANGE_M[0], max(WALL_HEIGHT_RANGE_M[0], min(WALL_HEIGHT_RANGE_M[1], storey + 0.5)))
        wall.height_m = float(height)
        wall.height_source = "assistant"
        note = f"height {height:.2f} m"
    after = snapshot(ctx.plan, "wall", wall)
    return [Change(wall.id, "wall", "modified", before, after, note)]


def _op_extend_wall(ctx: _Context, op: EditOp) -> list[Change]:
    plan, upm = ctx.plan, ctx.upm
    wall = _require(plan, op.target, "wall")
    start = _number(op.params, "start_m") or 0.0
    end = _number(op.params, "end_m") or 0.0
    if abs(start) < 1e-4 and abs(end) < 1e-4:
        raise EditError("extend_wall needs start_m and / or end_m (metres, + longer, - shorter).",
                        key="assistant.edit.bad_params", params={"param": "start_m"})
    from samcloud.assistant.review_tools_rooms import CONTINUATION_MAX_REACH_M, measure_continuation

    for name, value in (("start", start), ("end", end)):
        _in_range(name, value, -MAX_WALL_EXTEND_M, CONTINUATION_MAX_REACH_M)
        if value <= MAX_WALL_EXTEND_M:
            continue
        proof = [wall.centreline, upm, float(wall.thickness_m), value]
        key = f"_measured_{name}"
        if ctx.cloud is None and op.params.get(key) == proof:
            continue  # History replay on the same wall. New edits cannot supply internal parameters.
        if ctx.cloud is None:
            raise EditError("Long extensions need classified wall points.", key="assistant.edit.cloud_required")
        evidence = measure_continuation(plan, wall, ctx.cloud, value)[name]
        obstacle = evidence.get("next_wall", {}).get("gap_m", value)
        if min(evidence["continues_m"], evidence["continues_above_furniture_m"], obstacle) + 0.005 < value:
            raise EditError("Wall points must continue above furniture up to the proposed end without crossing a wall.",
                            key="assistant.edit.no_evidence", params={"kind": "wall"})
        ctx.resolved[key] = proof
    side = _face_a_side(wall)
    p0, p1, u, length = _wall_axis(wall)
    if length / upm + start + end < MIN_WALL_LENGTH_M:
        raise EditError(f"The edit would shrink wall {wall.id} below {MIN_WALL_LENGTH_M} m.",
                        key="assistant.edit.wall_too_short", params={"id": wall.id})
    overhang_before = {o.id: opening_overhang_m(plan, o) or 0.0 for o in plan.openings if o.host_wall_id == wall.id}
    before = snapshot(plan, "wall", wall)
    old_band = wall_band(wall, upm)
    points = np.asarray(wall.centreline, dtype=float)
    points[0] = p0 - u * start * upm
    points[-1] = p1 + u * end * upm
    wall.centreline = [[float(x), float(y)] for x, y in points]
    _rebuild_faces(wall, upm, side)
    for opening in plan.openings:
        if opening.host_wall_id == wall.id:
            _check_in_host(plan, opening, overhang_before.get(opening.id, 0.0))
    _update_bodies(ctx, old_band, wall_band(wall, upm), wall.id)
    ctx.notes.append(f"wall {wall.id}: start {start:+.2f} m, end {end:+.2f} m")
    return [Change(wall.id, "wall", "modified", before, snapshot(plan, "wall", wall),
                   f"extended start {start:+.2f} m, end {end:+.2f} m")]


def _converted_item(ctx: _Context, wall: Any, kind_key: str) -> PlanFurniture:
    plan, upm = ctx.plan, ctx.upm
    spec = FURNITURE_KINDS[kind_key]
    band = wall_band(wall, upm)
    footprint = [[float(x), float(y)] for x, y in list(band.exterior.coords)[:-1]]
    height = float(wall.height_m) if wall.height_m else _storey_height_m(plan)
    source = "wall"
    cloud = ctx.cloud
    if cloud is not None:
        try:
            minx, miny, maxx, maxy = band.bounds
            box = {"x": [minx / upm, maxx / upm], "y": [miny / upm, maxy / upm]}
            selection = cloud.select(box, min_height_m=0.05)
            if len(selection) >= 30:
                import shapely

                xy = cloud.xy_m(selection) * upm
                inside = shapely.contains_xy(band.buffer(0.02 * upm), xy[:, 0], xy[:, 1])
                heights = cloud.height_m(selection)[inside]
                if len(heights) >= 30:
                    height = float(np.percentile(heights, CONVERT_TOP_PERCENTILE))
                    source = "points"
        except Exception:  # noqa: BLE001 - the wall height is a usable fallback
            source = "wall"
    height = float(min(max(height, FURNITURE_HEIGHT_RANGE_M[0]), FURNITURE_HEIGHT_RANGE_M[1]))
    hanging = spec.default_z_m is not None
    bottom = float(spec.default_z_m[0]) if hanging else 0.0
    if hanging and height <= bottom:
        height = float(spec.default_z_m[1])
    p0, p1, u, _length = _wall_axis(wall)
    facing = (math.degrees(math.atan2(u[1], u[0])) + 90.0) % 360.0
    return PlanFurniture(
        id=_next_furniture_id(plan), instance_id=None, label=spec.label, semantic_label=spec.semantic_label,
        catalogue_kind=spec.catalogue_kind, layer=spec.layer, footprint=footprint,
        z_min=float(plan.floor_z) + bottom * upm, z_max=float(plan.floor_z) + height * upm, z_source=source,
        default_height_m=round(height, 3), facing_deg=round(facing, 3), mounting="wall" if hanging else None,
        fit={"added": "assistant", "evidence": "converted_from_wall", "source_wall": wall.id,
             "thickness_m": round(float(wall.thickness_m), 3)},
    )


def _op_convert_wall_to_furniture(ctx: _Context, op: EditOp) -> list[Change]:
    plan, upm = ctx.plan, ctx.upm
    wall = _require(plan, op.target, "wall")
    spec = _kind(op.params)
    if float(wall.thickness_m) > CONVERT_MAX_THICKNESS_M:
        raise EditError(f"Wall {wall.id} is {float(wall.thickness_m):.2f} m thick: too deep for a furniture item.",
                        key="assistant.edit.invalid_value",
                        params={"name": "thickness", "value": round(float(wall.thickness_m), 3), "min": 0,
                                "max": CONVERT_MAX_THICKNESS_M})
    stored = op.params.get("_item")
    if isinstance(stored, dict):  # replay: the item as it was converted when the edit was accepted
        item = PlanFurniture.from_dict({**copy.deepcopy(stored), "id": _next_furniture_id(plan)})
        band = wall_band(wall, upm)
        item.footprint = [[float(x), float(y)] for x, y in list(band.exterior.coords)[:-1]]
    else:
        item = _converted_item(ctx, wall, spec.key)
        ctx.resolved["_item"] = {key: value for key, value in item.to_dict().items() if key != "id"}
    changes = [Change(wall.id, "wall", "removed", snapshot(plan, "wall", wall), None, f"converted to {spec.key} {item.id}")]
    for opening in list(plan.openings):
        if opening.host_wall_id == wall.id:
            changes.append(Change(opening.id, "opening", "removed", snapshot(plan, "opening", opening), None,
                                  f"removed with wall {wall.id}"))
            plan.openings.remove(opening)
    old_band = wall_band(wall, upm)
    plan.walls.remove(wall)
    _update_bodies(ctx, old_band, None, wall.id)
    plan.furniture.append(item)
    changes.append(Change(item.id, "furniture", "added", None, snapshot(plan, "furniture", item),
                          f"{spec.label_en} from wall {wall.id}"))
    ctx.notes.append(f"wall {wall.id} is a {spec.label_en.lower()}: converted to furniture {item.id}")
    return changes


# ----------------------------------------------------------------------------------------------------- furniture

def _item_axes(polygon: Polygon) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Centre, width axis (longer side), depth axis and the side lengths (local units) of the item's oriented box."""
    rectangle = polygon.minimum_rotated_rectangle
    coords = np.asarray(rectangle.exterior.coords, dtype=float)[:4]
    edge_a, edge_b = coords[1] - coords[0], coords[2] - coords[1]
    length_a, length_b = float(np.linalg.norm(edge_a)), float(np.linalg.norm(edge_b))
    if length_a < length_b:
        edge_a, edge_b, length_a, length_b = edge_b, edge_a, length_b, length_a
    centre = np.asarray(polygon.centroid.coords[0], dtype=float)
    return centre, edge_a / max(length_a, 1e-12), edge_b / max(length_b, 1e-12), length_a, length_b


def _op_resize_furniture(ctx: _Context, op: EditOp) -> list[Change]:
    plan, upm = ctx.plan, ctx.upm
    item = _require(plan, op.target, "furniture")
    width, depth, height = (_number(op.params, name) for name in ("width_m", "depth_m", "height_m"))
    if width is None and depth is None and height is None:
        raise EditError("resize_furniture needs width_m, depth_m and / or height_m.", key="assistant.edit.bad_params",
                        params={"param": "width_m"})
    polygon = _polygon_of(item.footprint)
    if polygon is None:
        raise EditError(f"Furniture {item.id} has no usable outline.", key="assistant.edit.geometry", params={"id": item.id})
    before = snapshot(plan, "furniture", item)
    centre, axis_w, axis_d, length_w, length_d = _item_axes(polygon)
    notes = []
    if width is not None or depth is not None:
        sw = 1.0 if width is None else float(width) * upm / max(length_w, 1e-9)
        sd = 1.0 if depth is None else float(depth) * upm / max(length_d, 1e-9)
        for name, value in (("width", width), ("depth", depth)):
            if value is not None:
                _in_range(name, float(value), *FURNITURE_DIM_RANGE_M)
        basis = np.stack([axis_w, axis_d])  # rows: item axes
        matrix = basis.T @ np.diag([sw, sd]) @ basis

        def transform(points: np.ndarray) -> np.ndarray:
            return (points - centre) @ matrix.T + centre

        _transform_furniture(item, transform)
        for solid in item.solids or []:  # box dimensions follow their (scaled) outline
            if isinstance(solid, dict) and solid.get("type") == "box" and solid.get("outline") and solid.get("dims_m"):
                angle = math.radians(float(solid.get("rotation_deg") or 0.0))
                rotation = np.asarray(((math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle))))
                local = np.asarray(solid["outline"], dtype=float) @ rotation.T
                extent = local.max(axis=0) - local.min(axis=0)
                dims = list(solid["dims_m"])
                dims[0], dims[1] = float(extent[0] / upm), float(extent[1] / upm)
                solid["dims_m"] = dims
        if width is not None:
            notes.append(f"width {length_w / upm:.2f} -> {float(width):.2f} m")
        if depth is not None:
            notes.append(f"depth {length_d / upm:.2f} -> {float(depth):.2f} m")
    if height is not None:
        _in_range("height", float(height), *FURNITURE_HEIGHT_RANGE_M)
        floor = float(plan.floor_z)
        low = float(item.z_min) if item.z_min is not None else floor + (float(item.default_z_m[0]) * upm if item.default_z_m else 0.0)
        high_old = float(item.z_max) if item.z_max is not None else low + float(item.default_height_m or height) * upm
        bottom_m = (low - floor) / upm
        high_new = floor + (bottom_m + float(height)) * upm if not item.default_z_m else low + float(height) * upm
        scale = (high_new - low) / max(high_old - low, 1e-9)
        for solid in item.solids or []:
            if isinstance(solid, dict) and solid.get("z_min") is not None and solid.get("z_max") is not None:
                solid["z_min"] = low + (float(solid["z_min"]) - low) * scale
                solid["z_max"] = low + (float(solid["z_max"]) - low) * scale
                if solid.get("dims_m") and len(solid["dims_m"]) > 2:
                    dims = list(solid["dims_m"])
                    dims[2] = float((solid["z_max"] - solid["z_min"]) / upm)
                    solid["dims_m"] = dims
        if isinstance(item.mesh, dict) and item.mesh.get("vertices"):
            vertices = np.asarray(item.mesh["vertices"], dtype=float)
            if vertices.shape[1] >= 3:
                vertices[:, 2] = low + (vertices[:, 2] - low) * scale
                item.mesh["vertices"] = [[float(v) for v in row] for row in vertices]
        item.z_min, item.z_max = low, high_new
        item.default_height_m = round((high_new - floor) / upm, 3)
        if item.z_source == "default":
            item.z_source = "assistant"
        notes.append(f"height {(high_old - low) / upm:.2f} -> {float(height):.2f} m")
    return [Change(item.id, "furniture", "modified", before, snapshot(plan, "furniture", item), ", ".join(notes))]


# ------------------------------------------------------------------------------------------------ ceiling objects

def _op_resize_ceiling_object(ctx: _Context, op: EditOp) -> list[Change]:
    from samcloud.assistant.edits_full import _ceiling_snapshot

    plan, upm = ctx.plan, ctx.upm
    item = _require(plan, op.target, "ceiling_object")
    width, depth = _number(op.params, "width_m"), _number(op.params, "depth_m")
    if width is None and depth is None:
        raise EditError("resize_ceiling_object needs width_m and / or depth_m.", key="assistant.edit.bad_params",
                        params={"param": "width_m"})
    for name, value in (("width", width), ("depth", depth)):
        if value is not None:
            _in_range(name, float(value), *CEILING_DIM_RANGE_M)
    polygon = _polygon_of(item.get("footprint") or [])
    if polygon is None:
        raise EditError(f"Ceiling object {item.get('id')} has no usable outline.", key="assistant.edit.geometry",
                        params={"id": item.get("id")})
    before = _ceiling_snapshot(plan, item)
    centre, axis_w, axis_d, length_w, length_d = _item_axes(polygon)
    sw = 1.0 if width is None else float(width) * upm / max(length_w, 1e-9)
    sd = 1.0 if depth is None else float(depth) * upm / max(length_d, 1e-9)
    basis = np.stack([axis_w, axis_d])
    matrix = basis.T @ np.diag([sw, sd]) @ basis

    def transform(points: np.ndarray) -> np.ndarray:
        return (points - centre) @ matrix.T + centre

    item["footprint"] = [[float(x), float(y)] for x, y in transform(np.asarray(item["footprint"], dtype=float)[:, :2])]
    mesh = item.get("mesh")
    if isinstance(mesh, dict) and mesh.get("vertices"):
        vertices = np.asarray(mesh["vertices"], dtype=float)
        vertices[:, :2] = transform(vertices[:, :2])
        mesh["vertices"] = [[float(v) for v in row] for row in vertices]
    notes = []
    if width is not None:
        notes.append(f"width {length_w / upm:.2f} -> {float(width):.2f} m")
    if depth is not None:
        notes.append(f"depth {length_d / upm:.2f} -> {float(depth):.2f} m")
    return [Change(str(item.get("id")), "ceiling_object", "modified", before, _ceiling_snapshot(plan, item), ", ".join(notes))]


# -------------------------------------------------------------------------------------------------- merge / split

def _op_merge_walls(ctx: _Context, op: EditOp) -> list[Change]:
    from samcloud.assistant.edits_full import _ref

    plan, upm = ctx.plan, ctx.upm
    wall = _require(plan, op.target, "wall")
    other_id, other = _ref(ctx, op, op.params.get("other"), "wall")
    if other_id == wall.id:
        raise EditError("A wall cannot be merged with itself.", key="assistant.edit.bad_params", params={"param": "other"})
    ctx.resolved["other"] = other_id
    p0, _p1, u, length = _wall_axis(wall)
    q0, q1, v, _length2 = _wall_axis(other)
    angle = math.degrees(math.acos(min(1.0, abs(float(u @ v)))))
    normal = np.asarray((-u[1], u[0]))
    offsets = [abs(float((q - p0) @ normal)) / upm for q in (q0, q1)]
    if angle > MERGE_MAX_ANGLE_DEG or max(offsets) > MERGE_MAX_OFFSET_M:
        raise EditError(f"Walls {wall.id} and {other_id} are not on one straight line ({angle:.1f} deg, "
                        f"{max(offsets):.2f} m apart).", key="assistant.edit.not_adjacent",
                        params={"id": wall.id, "other": other_id})
    if abs(float(wall.thickness_m) - float(other.thickness_m)) > MERGE_MAX_THICKNESS_DIFF_M:
        raise EditError(f"Walls {wall.id} and {other_id} differ in thickness.", key="assistant.edit.invalid_value",
                        params={"name": "thickness", "value": round(float(other.thickness_m), 3),
                                "min": round(float(wall.thickness_m) - MERGE_MAX_THICKNESS_DIFF_M, 3),
                                "max": round(float(wall.thickness_m) + MERGE_MAX_THICKNESS_DIFF_M, 3)})
    stations = sorted([0.0, length, float((q0 - p0) @ u), float((q1 - p0) @ u)])
    a, b = sorted((float((q0 - p0) @ u), float((q1 - p0) @ u)))
    gap = max(a - length, -b, 0.0) / upm  # distance between the pieces along the axis (0 = touching / overlapping)
    allowed = _number(op.params, "max_gap_m")
    allowed = MERGE_MAX_GAP_M if allowed is None else min(max(float(allowed), MERGE_MAX_GAP_M), MERGE_BRIDGE_MAX_GAP_M)
    if gap > allowed + 1e-6:
        raise EditError(f"Walls {wall.id} and {other_id} are {gap:.2f} m apart (max {allowed:.2f} m; give max_gap_m to "
                        "bridge a span hidden behind furniture).",
                        key="assistant.edit.not_adjacent", params={"id": wall.id, "other": other_id})
    side = _face_a_side(wall)
    before = snapshot(plan, "wall", wall)
    old_band = wall_band(wall, upm).union(wall_band(other, upm))
    start, end = p0 + u * stations[0], p0 + u * stations[-1]
    wall.centreline = [[float(start[0]), float(start[1])], [float(end[0]), float(end[1])]]
    _rebuild_faces(wall, upm, side)
    changes = [Change(other_id, "wall", "removed", snapshot(plan, "wall", other), None, f"merged into wall {wall.id}")]
    for opening in plan.openings:
        if opening.host_wall_id == other_id:
            opening_before = snapshot(plan, "opening", opening)
            opening.host_wall_id = wall.id
            changes.append(Change(opening.id, "opening", "modified", opening_before, snapshot(plan, "opening", opening),
                                  f"now in wall {wall.id}"))
    plan.walls.remove(other)
    for opening in plan.openings:
        if opening.host_wall_id == wall.id:
            _check_in_host(plan, opening, 0.0)
    _update_bodies(ctx, old_band, wall_band(wall, upm), {wall.id, other_id})
    changes.insert(0, Change(wall.id, "wall", "modified", before, snapshot(plan, "wall", wall), f"merged with wall {other_id}"))
    return changes


def _op_split_wall(ctx: _Context, op: EditOp) -> list[Change]:
    from samcloud.assistant.edits_full import _next_id, _xy

    plan, upm = ctx.plan, ctx.upm
    wall = _require(plan, op.target, "wall")
    p0, p1, u, length = _wall_axis(wall)
    if op.params.get("at") is not None:
        point = np.asarray(_xy(op.params.get("at"), "at"), dtype=float) * upm
        station = float((point - p0) @ u)
    else:
        station = float(_number(op.params, "station_m", required=True)) * upm
    if station < SPLIT_MIN_PIECE_M * upm or station > length - SPLIT_MIN_PIECE_M * upm:
        raise EditError(f"The split point must be at least {SPLIT_MIN_PIECE_M} m from both ends of wall {wall.id}.",
                        key="assistant.edit.invalid_value",
                        params={"name": "station", "value": round(station / upm, 3), "min": SPLIT_MIN_PIECE_M,
                                "max": round(length / upm - SPLIT_MIN_PIECE_M, 3)})
    for opening in plan.openings:
        if opening.host_wall_id != wall.id:
            continue
        centre = float((np.asarray(opening.center, dtype=float) - p0) @ u)
        half = float(opening.width_m) * upm / 2.0
        if centre - half - 0.01 * upm < station < centre + half + 0.01 * upm:
            raise EditError(f"The split point lies inside opening {opening.id}.", key="assistant.edit.invalid_value",
                            params={"name": "station", "value": round(station / upm, 3), "min": 0, "max": 0})
    side = _face_a_side(wall)
    before = snapshot(plan, "wall", wall)
    cut = p0 + u * station
    new = copy.deepcopy(wall)
    new.id = _next_id([w.id for w in plan.walls], "W")
    new.body_id = wall.body_id
    wall.centreline = [[float(p0[0]), float(p0[1])], [float(cut[0]), float(cut[1])]]
    new.centreline = [[float(cut[0]), float(cut[1])], [float(p1[0]), float(p1[1])]]
    new.detected_centreline = None
    _rebuild_faces(wall, upm, side)
    _rebuild_faces(new, upm, side)
    plan.walls.insert(plan.walls.index(wall) + 1, new)
    changes = [Change(wall.id, "wall", "modified", before, snapshot(plan, "wall", wall), f"split, second piece {new.id}"),
               Change(new.id, "wall", "added", None, snapshot(plan, "wall", new), f"second piece of wall {wall.id}")]
    for opening in plan.openings:
        if opening.host_wall_id == wall.id and float((np.asarray(opening.center, dtype=float) - p0) @ u) > station:
            opening_before = snapshot(plan, "opening", opening)
            opening.host_wall_id = new.id
            changes.append(Change(opening.id, "opening", "modified", opening_before, snapshot(plan, "opening", opening),
                                  f"now in wall {new.id}"))
    return changes


# ---------------------------------------------------------------------------------------------------------- specs

REVIEW_OPS: dict[str, OpSpec] = {
    "set_wall_height": OpSpec(_op_set_wall_height, _schema({
        "target": _TARGET,
        "height_m": {"type": "number", "description": "New wall height above the floor (metres)."},
        "to_ceiling": {"type": "boolean", "description": "True = the wall reaches the ceiling (storey height)."},
    }, ["target"]), "Set a wall's height (or let it reach the ceiling).", "wall"),
    "extend_wall": OpSpec(_op_extend_wall, _schema({
        "target": _TARGET,
        "start_m": {"type": "number", "description": "Metres added at the start (negative = shorter)."},
        "end_m": {"type": "number", "description": "Metres added at the end (negative = shorter)."},
    }, ["target"]), "Lengthen or shorten a wall along its own axis (close a gap, cut an overshoot).", "wall"),
    "convert_wall_to_furniture": OpSpec(_op_convert_wall_to_furniture, _schema({
        "target": _TARGET, "kind": _KIND,
    }, ["target", "kind"]), "Turn a 'wall' that is really a wardrobe / cabinet / shelf ... into a furniture item.", "wall"),
    "resize_furniture": OpSpec(_op_resize_furniture, _schema({
        "target": _TARGET,
        "width_m": {"type": "number", "description": "New length of the longer side (metres)."},
        "depth_m": {"type": "number", "description": "New length of the shorter side (metres)."},
        "height_m": {"type": "number", "description": "New height of the item (metres; the bottom stays)."},
    }, ["target"]), "Change a furniture item's width / depth (about its centre) and / or height.", "furniture"),
    "resize_ceiling_object": OpSpec(_op_resize_ceiling_object, _schema({
        "target": _TARGET,
        "width_m": {"type": "number", "description": "New length of the longer side (metres)."},
        "depth_m": {"type": "number", "description": "New length of the shorter side (metres)."},
    }, ["target"]), "Change a ceiling object's width / depth about its centre.", "ceiling_object"),
    "merge_walls": OpSpec(_op_merge_walls, _schema({
        "target": _TARGET, "other": {"type": "string", "description": "Id of the collinear piece merged into the target."},
        "max_gap_m": {"type": "number", "description": "Largest gap bridged between the pieces (default 0.3 m, up to "
                                                         "8 m for a span hidden behind furniture)."},
    }, ["target", "other"]), "Merge two collinear pieces of one straight wall into one wall.", "wall"),
    "split_wall": OpSpec(_op_split_wall, _schema({
        "target": _TARGET,
        "at": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
               "description": "Split point [x, y] in plan metres (projected onto the axis)."},
        "station_m": {"type": "number", "description": "Or: split point in metres from the wall's start."},
    }, ["target"]), "Split a wall in two at a point on its axis.", "wall"),
}

REVIEW_NOTES: dict[str, str] = {
    "set_wall_height": "Use to_ceiling=true for walls that reach the ceiling in the point cloud.",
    "extend_wall": "start / end follow the wall's centreline direction (see element_details). Hosted openings must stay "
                   "inside the wall. Beyond 8 m (up to 16 m), wall_continuation must confirm the full span above furniture.",
    "convert_wall_to_furniture": "Only when the points show furniture (e.g. a front with doors, a top below the ceiling, "
                                 "SAM classes furniture / cabinet) instead of a wall. The wall's openings are removed.",
    "resize_furniture": "Measure first (points_in_box / element_fit); keep the item where the points are.",
    "resize_ceiling_object": "Use the measured size of element_fit (measured_size_m).",
    "merge_walls": "Only for pieces on one line (same direction, at most 5 cm apart sideways, same thickness); the gap "
                   "may be at most 0.3 m, or max_gap_m when wall_continuation shows that the wall goes on behind "
                   "furniture. The merged wall keeps the target's id and thickness.",
    "split_wall": "Not inside an opening; each piece keeps at least 0.2 m. Use it before moving only part of a wall.",
}


# rooms, floors / ceilings and furniture heights (same tier, own module)
from samcloud.assistant.edits_review_rooms import ROOM_NOTES, ROOM_OP_NAMES, ROOM_OPS  # noqa: E402 - needs the helpers above

REVIEW_OPS.update(ROOM_OPS)
REVIEW_NOTES.update(ROOM_NOTES)
REVIEW_OP_NAMES = (*REVIEW_OP_NAMES, *ROOM_OP_NAMES)

# facade alignment (object dossiers / occluded_edge, own module)
from samcloud.assistant.edits_review_align import ALIGN_NOTES, ALIGN_OPS  # noqa: E402 - needs the helpers above

REVIEW_OPS.update(ALIGN_OPS)
REVIEW_NOTES.update(ALIGN_NOTES)
REVIEW_OP_NAMES = (*REVIEW_OP_NAMES, *ALIGN_OPS)

# photo evidence where the cloud is thin (furniture from multi-view masks, wall refit on photo edges; own module)
from samcloud.assistant.edits_photo import PHOTO_NOTES, PHOTO_OP_NAMES, PHOTO_OPS  # noqa: E402 - needs the helpers above

REVIEW_OPS.update(PHOTO_OPS)
REVIEW_NOTES.update(PHOTO_NOTES)
REVIEW_OP_NAMES = (*REVIEW_OP_NAMES, *PHOTO_OP_NAMES)

# Custom elements composed of primitives where no family / op fits (own module)
from samcloud.assistant.edits_custom import CUSTOM_NOTES, CUSTOM_OPS  # noqa: E402 - needs the helpers above

REVIEW_OPS.update(CUSTOM_OPS)
REVIEW_NOTES.update(CUSTOM_NOTES)
REVIEW_OP_NAMES = (*REVIEW_OP_NAMES, *CUSTOM_OPS)

# Clean parametric parts (table legs, chair seat / back / legs, open shelf boards) from measured parameters
from samcloud.assistant.edits_review_structure import STRUCTURE_NOTES, STRUCTURE_OP_NAMES, STRUCTURE_OPS  # noqa: E402

REVIEW_OPS.update(STRUCTURE_OPS)
REVIEW_NOTES.update(STRUCTURE_NOTES)
REVIEW_OP_NAMES = (*REVIEW_OP_NAMES, *STRUCTURE_OP_NAMES)

# Stairs of any shape with landings and railings
from samcloud.assistant.edits_stairs import STAIR_NOTES, STAIR_OPS  # noqa: E402

REVIEW_OPS.update(STAIR_OPS)
REVIEW_NOTES.update(STAIR_NOTES)
REVIEW_OP_NAMES = (*REVIEW_OP_NAMES, *STAIR_OPS)

__all__ = ["REVIEW_NOTES", "REVIEW_OPS", "REVIEW_OP_NAMES"]
