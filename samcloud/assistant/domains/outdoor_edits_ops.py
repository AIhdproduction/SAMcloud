# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor review ops of the object dossiers: the ground under vehicles, fence gaps, facade windows, roof parts.

* ``fill_pavement_under``: the road / sidewalk continues under a vehicle: the part of the vehicle footprint (from the
  instance list of the classified cloud, else a circle / a given polygon) that no pavement covers, plus the pavement hole
  it stands in, is triangulated and appended to the surrounding pavement (heights interpolated from its vertices);
* ``close_fence_gap``: a fence continues like a real one: with ``other`` two pieces are joined across a gap (up to
  8 m or 16 m with point support, roughly in line); always the axis is densified and the bottom edge follows the terrain, so there is no hole
  below a fence whose top continues;
* ``add_window``: a window in a building facade (start / end on a facade line, sill and head); added as the scene
  elements of a detected facade window (host wall on the facade line + IfcOpeningElement + IfcWindow, see
  ``samcloud.outdoor_model.buildings.facade_window_elements``), so IFC, DXF and the facade_windows check see it;
* ``set_roof_part``: the roof inside a polygon (or a circle) is set to an absolute height (flat part) or shifted by
  ``dz_m``; the walls' top vertices inside follow, and so do the building's canopies (``params.canopies``, centre
  inside) and the beams on that roof (BeamElement of the building, midpoint inside: the underside stays on the roof).

All go through the normal outdoor proposal, the QA, the score guard and the edit history; fresh results are stored
with the op (``_polygon``, ``_window``) so a replay is deterministic.  Coordinates: LV95 e / n, LN02 heights.
"""

from __future__ import annotations

import math
import uuid
from typing import Any

import numpy as np

from samcloud.assistant.edits import Change, EditError, EditOp

FILL_DEFAULT_RADIUS_M = 2.5
FILL_MARGIN_M = 0.4
FILL_MAX_AREA_M2 = 250.0
FILL_SEARCH_M = 3.0
GAP_MAX_M = 8.0
MEASURED_GAP_MAX_M = 16.0
GAP_MAX_TURN_DEG = 35.0
FENCE_STEP_M = 1.0
WINDOW_FACADE_M = 0.8
WINDOW_WIDTH_RANGE_M = (0.3, 8.0)
WINDOW_HEIGHT_RANGE_M = (0.3, 5.0)
ROOF_MIN_ABOVE_GROUND_M = 2.0
ROOF_MAX_CHANGE_M = 15.0
WINDOWS_KEY = "facade_windows"  # no longer written: added windows are scene elements like detected ones (kept for imports)


def _oe() -> Any:
    from samcloud.assistant.domains import outdoor_edits as oe

    return oe


# ------------------------------------------------------------------------------------------------- pavement under cars

def _vehicle_region(ctx: Any, x: float, y: float) -> Any:
    from shapely.geometry import Point

    try:
        from samcloud.assistant.quality.outdoor import OutdoorContext, vehicle_footprints

        footprints = vehicle_footprints(OutdoorContext(ctx.scene, project=getattr(ctx, "project", None)))
    except Exception:  # noqa: BLE001 - no vehicle list: the circle
        footprints = []
    point = Point(x, y)
    best = None
    for _name, footprint in footprints:
        distance = float(footprint.distance(point))
        if distance <= FILL_SEARCH_M and (best is None or distance < best[0]):
            best = (distance, footprint)
    return None if best is None else best[1]


def _idw(xy: np.ndarray, source: np.ndarray, k: int = 8) -> np.ndarray:
    """Heights at ``xy`` from the nearest ``source`` vertices (x, y, z), inverse distance weighted."""
    out = np.empty(len(xy))
    for index, point in enumerate(xy):
        d = np.hypot(source[:, 0] - point[0], source[:, 1] - point[1])
        nearest = np.argsort(d)[:k]
        w = 1.0 / np.maximum(d[nearest], 0.05) ** 2
        out[index] = float((source[nearest, 2] * w).sum() / w.sum())
    return out


def _op_fill_pavement_under(ctx: Any, op: EditOp) -> list[Change]:
    import shapely
    from shapely import wkt
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    oe = _oe()
    stored = op.params.get("_polygon")
    pavements = oe.elements_of(ctx.scene, "pavement")
    if not pavements:
        raise EditError("The site has no pavement.", key=oe.NO_MATCH_KEY, params={"kind": "pavement"})
    footprints = {element.id: oe.mesh_footprint(element) for element in pavements}
    footprints = {key: value for key, value in footprints.items() if value is not None and not value.is_empty}
    if ctx.replay and isinstance(stored, str):
        fill = wkt.loads(stored)
        x, y = fill.representative_point().coords[0]
    else:
        if op.params.get("polygon") is not None:
            region = oe._polygon_arg(ctx, op.params.get("polygon"))
            x, y = region.representative_point().coords[0]
        else:
            if op.params.get("point") is None:
                raise EditError("Give point {e, n} (or polygon).", key=oe.BAD_PARAMS_KEY, params={"param": "point"})
            x, y = oe._point(ctx, op.params["point"])
            region = _vehicle_region(ctx, x, y)
            if region is None:
                radius = oe._number(op.params, "radius_m") or FILL_DEFAULT_RADIUS_M
                region = Point(x, y).buffer(oe._in_range("radius_m", radius, 0.5, 8.0))
        grown = region.buffer(FILL_MARGIN_M)
        holes = []
        for polygon in footprints.values():
            parts = [polygon] if polygon.geom_type == "Polygon" else list(getattr(polygon, "geoms", []))
            for part in parts:
                for ring in part.interiors:
                    hole = Polygon(ring)
                    if hole.intersects(grown) and hole.area <= FILL_MAX_AREA_M2:
                        holes.append(hole)
        fill = unary_union([grown, *holes])
        covered = unary_union(list(footprints.values()))
        buildings = [oe.mesh_footprint(b) for b in oe.elements_of(ctx.scene, "building")]
        fill = fill.difference(covered.buffer(-1e-4))
        blockers = [b for b in buildings if b is not None]
        if blockers:
            fill = fill.difference(unary_union(blockers))
        fill = fill.buffer(0)
    if fill.is_empty or fill.area < 0.05:
        raise EditError("Less than 0.05 m2 remains after excluding existing pavement and buildings. "
                        "Do not add a second surface here.", key=oe.NO_MATCH_KEY, params={"kind": "pavement"})
    if fill.area > FILL_MAX_AREA_M2:
        raise EditError(f"The area to fill is {fill.area:.0f} m2 (max {FILL_MAX_AREA_M2:.0f}).", key=oe.INVALID_KEY,
                        params={"name": "area", "value": round(fill.area, 1), "min": 0, "max": FILL_MAX_AREA_M2})
    target_id = str(op.params.get("pavement") or "")
    if target_id:
        target = ctx.get(target_id, "pavement")
    else:  # the pavement that borders the fill most
        def border(element: Any) -> float:
            polygon = footprints.get(element.id)
            return float(polygon.buffer(1.0).intersection(fill.buffer(1.0)).area) if polygon is not None else 0.0

        target = max(pavements, key=border)
        if border(target) <= 0.0:
            terrains = oe.elements_of(ctx.scene, "terrain")
            if not terrains:
                raise EditError("No pavement or terrain borders this place.", key=oe.NO_MATCH_KEY, params={"kind": "pavement"})
            target = terrains[0]  # a vehicle on unpaved ground: the terrain continues under it
    ctx.resolved["pavement"] = target.id
    ctx.resolved["_polygon"] = fill.wkt
    triangles = [t for t in shapely.get_parts(shapely.constrained_delaunay_triangles(fill)) if t.area > 1e-6]
    if not triangles:
        raise EditError("The area could not be triangulated.", key=oe.GEOMETRY_KEY, params={"id": target.id})
    vertices = np.asarray(target.params.vertices, dtype=np.float64)
    corners = np.asarray([list(t.exterior.coords)[:3] for t in triangles], dtype=np.float64).reshape(-1, 2)
    unique, inverse = np.unique(np.round(corners, 6), axis=0, return_inverse=True)
    heights = _idw(unique, vertices)
    base = len(vertices)
    new_vertices = [tuple(map(float, v)) for v in vertices] + [(float(p[0]), float(p[1]), float(z)) for p, z in zip(unique, heights)]
    new_triangles = [tuple(map(int, t)) for t in target.params.triangles]
    for tri in np.asarray(inverse).reshape(-1, 3):
        a, b, c = (int(i) + base for i in tri)
        pa, pb, pc = (np.asarray(new_vertices[i][:2]) for i in (a, b, c))
        if (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) < 0:
            b, c = c, b  # counter-clockwise (upward normal) like the rest of the surface
        new_triangles.append((a, b, c))
    changed = oe._replaced(target, {"vertices": new_vertices, "triangles": new_triangles}, "vertices")
    before = oe.snapshot(ctx.scene, target)
    ctx.put(changed)
    kind_name = getattr(target.params, "kind", "terrain")
    ctx.notes.append(f"{target.id}: {fill.area:.1f} m2 of {kind_name} filled under the vehicle at "
                     f"{float(x) + float(ctx.offset[0]):.1f} / {float(y) + float(ctx.offset[1]):.1f}")
    return [Change(target.id, oe.kind_of(target), "modified", before, oe.snapshot(ctx.scene, changed),
                   f"continues under a vehicle ({fill.area:.1f} m2 filled)")]


# --------------------------------------------------------------------------------------------------------- fences

def _densify(xyz: np.ndarray, step: float) -> np.ndarray:
    out = [xyz[0]]
    for a, b in zip(xyz[:-1], xyz[1:]):
        length = float(np.hypot(*(b[:2] - a[:2])))
        count = max(1, int(math.ceil(length / step)))
        for t in np.linspace(0.0, 1.0, count + 1)[1:]:
            out.append(a + (b - a) * t)
    return np.asarray(out, dtype=np.float64)


def _on_structure(ctx: Any, axis: np.ndarray) -> bool:
    """True when a site wall or a building lies under at least half of the fence axis (a railing on a wall / roof)."""
    import shapely
    from shapely.ops import unary_union

    oe = _oe()
    shapes = []
    for element in oe.elements_of(ctx.scene, "site_wall"):
        p = element.params
        if getattr(p, "footprint", None):
            shapes.append(shapely.Polygon(p.footprint))
        elif getattr(p, "axis", None):
            shapes.append(shapely.LineString([(float(q[0]), float(q[1])) for q in p.axis]).buffer(max(float(p.thickness or 0.2), 0.2)))
    shapes += [fp for fp in (oe.mesh_footprint(b) for b in oe.elements_of(ctx.scene, "building")) if fp is not None]
    if not shapes:
        return False
    line = shapely.LineString(axis[:, :2])
    return float(line.intersection(unary_union(shapes).buffer(0.3)).length) >= 0.5 * float(line.length)


def _fence_span_measured(cloud: Any, start: np.ndarray, end: np.ndarray) -> bool:
    """Require fence returns along the whole bridge, close to its proposed top edge."""
    from samcloud.assistant.domains.outdoor_cloud import Region
    from samcloud.assistant.review_tools_outdoor import LINE_CODES

    length = float(np.linalg.norm(end[:2] - start[:2]))
    if cloud is None or not GAP_MAX_M < length <= MEASURED_GAP_MAX_M:
        return False
    lo, hi = np.minimum(start, end) - 0.2, np.maximum(start, end) + 0.2
    xyz, _ = cloud.select(Region(box=(lo[0], hi[0], lo[1], hi[1])), codes=(LINE_CODES["fence"],))
    direction = (end[:2] - start[:2]) / length
    offset = xyz[:, :2] - start[:2]
    along = offset @ direction
    across = offset @ np.array([-direction[1], direction[0]])
    top = start[2] + (end[2] - start[2]) * along / length
    keep = (along >= 0) & (along < length) & (np.abs(across) <= 0.15) & (np.abs(xyz[:, 2] - top) <= 0.25)
    counts, _ = np.histogram(along[keep], bins=math.ceil(length / 0.5), range=(0, length))
    return bool(np.all(counts >= 3))


def _op_close_fence_gap(ctx: Any, op: EditOp) -> list[Change]:
    oe = _oe()
    fence = ctx.get(op.target, "fence")
    p = fence.params
    top = np.asarray(p.axis, dtype=np.float64)
    changes: list[Change] = []
    other_id = op.params.get("other")
    note = []
    if other_id:
        from samcloud.assistant.domains.outdoor_edits_review import _resolve_other

        other = _resolve_other(ctx, op, "fence")
        if other.id == fence.id:
            raise EditError("A fence cannot be joined with itself.", key=oe.BAD_PARAMS_KEY, params={"param": "other"})
        b = np.asarray(other.params.axis, dtype=np.float64)
        pairs = [(np.hypot(*(top[i, :2] - b[j, :2])), i, j) for i in (0, -1) for j in (0, -1)]
        gap, i, j = min(pairs)
        span = [top[i].tolist(), b[j].tolist()]
        replay = ctx.replay and ctx.cloud is None and op.params.get("_measured_span") == span
        if gap > GAP_MAX_M and not replay and not _fence_span_measured(ctx.cloud, top[i], b[j]):
            raise EditError(f"The pieces are {gap:.1f} m apart. Beyond {GAP_MAX_M} m, continuous fence points are required (max {MEASURED_GAP_MAX_M} m).", key="assistant.edit.not_adjacent",
                            params={"id": fence.id, "other": other.id})
        if gap > GAP_MAX_M:
            ctx.resolved["_measured_span"] = span
        first = top if i == -1 else top[::-1]
        second = b if j == 0 else b[::-1]
        out_dir = first[-1, :2] - first[-2, :2]
        bridge = second[0, :2] - first[-1, :2]
        in_dir = second[1, :2] - second[0, :2]
        for vector in (bridge, in_dir):
            if np.linalg.norm(vector) > 1e-6 and np.linalg.norm(out_dir) > 1e-6:
                cos = float(out_dir @ vector) / (np.linalg.norm(out_dir) * np.linalg.norm(vector))
                if gap > 0.3 and math.degrees(math.acos(max(-1.0, min(1.0, cos)))) > GAP_MAX_TURN_DEG:
                    raise EditError("The pieces do not continue each other (they turn too much).",
                                    key="assistant.edit.not_adjacent", params={"id": fence.id, "other": other.id})
        top = np.vstack([first, second])
        changes.append(Change(other.id, "fence", "removed", oe.snapshot(ctx.scene, other), None, f"joined into {fence.id}"))
        ctx.drop(other.id)
        note.append(f"joined with {other.id} across {gap:.2f} m")
    step = oe._number(op.params, "step_m") or FENCE_STEP_M
    dense = _densify(top, oe._in_range("step_m", step, 0.25, 5.0))
    def lower_ground(xy: np.ndarray) -> np.ndarray:  # the pipeline's fence ground (low quantile of the surface in a disc): not up on a TIN spike / step
        from samcloud.outdoor_model.site_walls import FENCE_DEFAULTS, _disc_median
        return _disc_median(ctx.surface, xy, FENCE_DEFAULTS["terrain_radius_m"], FENCE_DEFAULTS["terrain_quantile"], FENCE_DEFAULTS["terrain_step_m"])

    ground = lower_ground(dense[:, :2])
    old_bottom = (np.asarray(p.bottom_z, dtype=np.float64) if p.bottom_z is not None and len(p.bottom_z) == len(p.axis)
                  else np.asarray(p.axis, dtype=np.float64)[:, 2] - float(p.height))
    fallback = dense[:, 2] - float(p.height)
    bottom = np.where(np.isfinite(ground), ground, fallback)
    old_ground = lower_ground(np.asarray(p.axis, dtype=np.float64)[:, :2])
    hole = float(np.nanmax(old_bottom - old_ground)) if np.isfinite(old_ground).any() else 0.0
    buried = float(np.nanmax(old_ground - old_bottom)) if np.isfinite(old_ground).any() else 0.0
    if not other_id and max(hole, buried) < 0.03:
        raise EditError(f"{fence.id} already stands on the terrain without a gap.", key=oe.NO_MATCH_KEY, params={"kind": "fence"})
    if hole > 0.5 and _on_structure(ctx, top):
        raise EditError(f"{fence.id} stands {hole:.1f} m above the terrain on a wall / building: it is a railing, use "
                        "set_fence_base (railing) instead of pulling it down.", key=oe.INVALID_KEY,
                        params={"name": "bottom_gap", "value": round(hole, 2), "min": 0, "max": 0.5})
    heights = dense[:, 2] - bottom
    low = heights < oe.FENCE_HEIGHT_RANGE_M[0]
    dense[low, 2] = bottom[low] + max(oe.FENCE_HEIGHT_RANGE_M[0], float(np.median(heights[~low])) if (~low).any() else float(p.height))
    heights = dense[:, 2] - bottom
    if float(heights.max()) > oe.FENCE_HEIGHT_RANGE_M[1] + 0.5:
        raise EditError(f"The fence would be {heights.max():.1f} m high above the terrain somewhere.", key=oe.INVALID_KEY,
                        params={"name": "height", "value": round(float(heights.max()), 2), "min": 0, "max": oe.FENCE_HEIGHT_RANGE_M[1]})
    if hole >= 0.03:
        note.append(f"bottom down to the terrain (gap up to {hole:.2f} m closed)")
    if buried >= 0.03:
        note.append(f"bottom raised to the terrain (up to {buried:.2f} m buried)")
    changed = oe._replaced(fence, {"axis": [tuple(map(float, v)) for v in dense], "bottom_z": [float(v) for v in bottom],
                                   "height": float(np.median(heights))}, "axis")
    before = oe.snapshot(ctx.scene, fence)
    ctx.put(changed)
    changes.insert(0, Change(fence.id, "fence", "modified", before, oe.snapshot(ctx.scene, changed), ", ".join(note) or "densified"))
    return changes


# ---------------------------------------------------------------------------------------------------- buildings

def _facade_edges(building: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    oe = _oe()
    footprint = oe.mesh_footprint(building)
    if footprint is None:
        return []
    polygons = [footprint] if footprint.geom_type == "Polygon" else list(getattr(footprint, "geoms", []))
    edges = []
    for polygon in polygons:
        ring = np.asarray(polygon.exterior.coords, dtype=np.float64)
        edges.extend((ring[k], ring[k + 1]) for k in range(len(ring) - 1))
    return edges


def _op_add_window(ctx: Any, op: EditOp) -> list[Change]:
    oe = _oe()
    building = ctx.get(op.target, "building")
    stored = op.params.get("_window")
    heights = oe.building_heights(building)
    if ctx.replay and isinstance(stored, dict):
        window = dict(stored)
    else:
        a = np.asarray(oe._point(ctx, op.params.get("start"), "start"))
        b = np.asarray(oe._point(ctx, op.params.get("end"), "end"))
        mid = (a + b) / 2.0
        best = None
        for e0, e1 in _facade_edges(building):
            d = e1[:2] - e0[:2]
            length = float(np.linalg.norm(d))
            if length < 0.3:
                continue
            u = d / length
            t = float(np.clip((mid - e0[:2]) @ u, 0.0, length))
            distance = float(np.linalg.norm(mid - (e0[:2] + u * t)))
            if best is None or distance < best[0]:
                best = (distance, e0[:2], u, length)
        if best is None or best[0] > WINDOW_FACADE_M:
            raise EditError(f"start / end are not on a facade of {building.id} (more than {WINDOW_FACADE_M} m away).",
                            key=oe.INVALID_KEY, params={"name": "facade_distance", "value": None if best is None else round(best[0], 2),
                                                        "min": 0, "max": WINDOW_FACADE_M})
        _d, e0, u, length = best
        s = sorted((float(np.clip((a - e0) @ u, 0.0, length)), float(np.clip((b - e0) @ u, 0.0, length))))
        width = s[1] - s[0]
        oe._in_range("width", width, *WINDOW_WIDTH_RANGE_M)
        ground = heights["ground"]
        sill_abs, head_abs = oe._number(op.params, "sill_z"), oe._number(op.params, "head_z")
        sill = sill_abs - float(ctx.offset[2]) if sill_abs is not None else ground + float(oe._number(op.params, "sill_m") or 0.9)
        head = head_abs - float(ctx.offset[2]) if head_abs is not None else sill + float(oe._number(op.params, "height_m") or 1.3)
        oe._in_range("height", head - sill, *WINDOW_HEIGHT_RANGE_M)
        if sill < ground - 0.1 or head > max(heights["eave"], heights["ridge"]) + 0.1:
            raise EditError("The window must lie between the building's ground and its eave.", key=oe.INVALID_KEY,
                            params={"name": "head_z", "value": round(head + float(ctx.offset[2]), 2), "min": None, "max": None})
        p0, p1 = e0 + u * s[0], e0 + u * s[1]
        from samcloud.outdoor_model.buildings import facade_window_records

        normal = np.asarray((-u[1], u[0]))
        for other in facade_window_records(ctx.scene.elements.values()):  # the windows of the scene (detector + earlier edits)
            if other["building_id"] != building.id:
                continue
            q0, q1 = np.asarray(other["p0"], float), np.asarray(other["p1"], float)
            if abs(float((q0 - e0) @ normal)) < 0.2 and abs(float((q1 - e0) @ normal)) < 0.2:
                t0, t1 = sorted((float((q0 - e0) @ u), float((q1 - e0) @ u)))
                vertical = min(head, float(other["head_z"])) - max(sill, float(other["sill_z"]))
                if min(s[1], t1) - max(s[0], t0) > 0.05 and vertical > 0.05:
                    raise EditError("The window overlaps another window of this facade.", key=oe.INVALID_KEY,
                                    params={"name": "window", "value": other["window_id"], "min": None, "max": None})
        window = {"id": f"assistant-window-{uuid.uuid4().hex[:8]}", "p0": [float(p0[0]), float(p0[1])],
                  "p1": [float(p1[0]), float(p1[1])], "sill_z": float(sill), "head_z": float(head),
                  "facade": [[float(e0[0]), float(e0[1])], [float((e0 + u * length)[0]), float((e0 + u * length)[1])]],
                  "base_z": float(heights["ground"]), "outward": [float(u[1]), float(-u[0])], "source": "assistant"}
        ctx.resolved["_window"] = window
    # the F10 structure of a facade window (host wall on the facade line + IfcOpeningElement + IfcWindow), so the IFC, the
    # DXF rectangle on the facade line and the facade_windows check see it exactly like a detected window
    from samcloud.outdoor_model.buildings import facade_window_elements, facade_window_records

    facade = window.get("facade") or [window["p0"], window["p1"]]
    added = facade_window_elements(building.id, str(window["id"]), facade[0], facade[1], window["p0"], window["p1"],
                                   float(window["sill_z"]), float(window["head_z"]), base_z=float(window.get("base_z", heights["ground"])),
                                   outward=window.get("outward"))
    before = oe.snapshot(ctx.scene, building)
    for element in added:
        ctx.add(element)
    width = float(np.hypot(window["p1"][0] - window["p0"][0], window["p1"][1] - window["p0"][1]))
    after = oe.snapshot(ctx.scene, building)
    after["windows"] = sum(1 for record in facade_window_records(ctx.scene.elements.values()) if record["building_id"] == building.id)
    return [Change(building.id, "building", "modified", before, after,
                   f"window {width:.2f} x {window['head_z'] - window['sill_z']:.2f} m in the facade ({added[-1].id})")]


def _op_set_roof_part(ctx: Any, op: EditOp) -> list[Change]:
    import shapely
    from shapely.geometry import Point

    oe = _oe()
    building = ctx.get(op.target, "building")
    if op.params.get("polygon") is not None:
        region = oe._polygon_arg(ctx, op.params.get("polygon"))
    elif op.params.get("point") is not None:
        x, y = oe._point(ctx, op.params["point"])
        region = Point(x, y).buffer(oe._in_range("radius_m", oe._number(op.params, "radius_m") or 3.0, 0.3, 30.0))
    else:
        raise EditError("Give polygon [[e, n], ...] or point {e, n} with radius_m.", key=oe.BAD_PARAMS_KEY, params={"param": "polygon"})
    top_z, dz = oe._number(op.params, "top_z"), oe._number(op.params, "dz_m")
    if (top_z is None) == (dz is None):
        raise EditError("Give either top_z (LN02) or dz_m.", key=oe.BAD_PARAMS_KEY, params={"param": "top_z"})
    heights = oe.building_heights(building)
    ground = heights["ground"]
    vertices = np.asarray(building.params.vertices, dtype=np.float64).copy()
    inside = np.asarray(shapely.contains_xy(region.buffer(0.05), vertices[:, 0], vertices[:, 1]), dtype=bool)
    inside &= vertices[:, 2] >= ground + 1.0  # roof and wall-top vertices, never the ground ring
    level = float(top_z) - float(ctx.offset[2]) if top_z is not None else None
    # roof parts of the building inside the area follow: canopies (params.canopies, centre inside) and beams on the roof
    # (midpoint inside; their underside stays on the roof below them)
    canopies = [dict(item) for item in (getattr(building.params, "canopies", None) or [])]
    moved_canopies = []
    for item in canopies:
        ring = np.asarray(item.get("outline") or [], dtype=np.float64)
        if len(ring) >= 3 and region.covers(shapely.Polygon(ring[:, :2]).representative_point()):
            a, b, c = (float(v) for v in item["plane"])
            shift = (level - float(item["top_z"])) if level is not None else float(dz)
            item["plane"] = [0.0, 0.0, level] if level is not None else [a, b, c + shift]
            item["top_z"] = float(item["top_z"]) + shift
            item["underside_z"] = float(item.get("underside_z", item["top_z"] - 0.2)) + shift
            item["clearance_m"] = float(item.get("clearance_m", 0.0)) + shift
            moved_canopies.append(item["id"])
    beams = [element for element in ctx.scene.elements.values() if oe.kind_of(element) == "beam" and element.building_id == building.id
             and region.covers(Point((element.params.start[0] + element.params.end[0]) / 2.0, (element.params.start[1] + element.params.end[1]) / 2.0))]
    if not inside.any() and not moved_canopies and not beams:
        raise EditError("No roof vertex of the building lies inside the area.", key=oe.NO_MATCH_KEY, params={"kind": "building"})
    if inside.any():
        new = np.full(int(inside.sum()), level) if level is not None else vertices[inside, 2] + float(dz)
        change = np.abs(new - vertices[inside, 2])
        if float(change.max()) > ROOF_MAX_CHANGE_M:
            raise EditError(f"The roof would change by {change.max():.1f} m (max {ROOF_MAX_CHANGE_M} m).", key=oe.INVALID_KEY,
                            params={"name": "dz", "value": round(float(change.max()), 2), "min": 0, "max": ROOF_MAX_CHANGE_M})
        if float(new.min()) < ground + ROOF_MIN_ABOVE_GROUND_M:
            raise EditError(f"The roof would come lower than {ROOF_MIN_ABOVE_GROUND_M} m above the ground.", key=oe.INVALID_KEY,
                            params={"name": "top_z", "value": round(float(new.min()) + float(ctx.offset[2]), 2), "min": None, "max": None})
        vertices[inside, 2] = new
    updates: dict[str, Any] = {"vertices": [tuple(map(float, v)) for v in vertices]}
    changed = oe._replaced(building, updates, "vertices")
    if moved_canopies:
        params = type(changed.params).model_validate({**changed.params.model_dump(mode="json"), "canopies": canopies})
        changed = changed.model_copy(update={"params": params})
    before = oe.snapshot(ctx.scene, building)
    ctx.put(changed)
    for beam in beams:  # a beam keeps standing on the roof part it was measured on
        bottom = float(beam.params.bottom_z) + float(dz) if level is None else level
        ctx.put(beam.model_copy(update={"params": beam.params.model_copy(update={"bottom_z": bottom})}))
    parts = [f"roof part ({int(inside.sum())} vertices)"] if inside.any() else []
    parts += [f"{len(moved_canopies)} canopy"] if moved_canopies else []
    parts += [f"{len(beams)} beam(s)"] if beams else []
    return [Change(building.id, "building", "modified", before, oe.snapshot(ctx.scene, changed),
                   ", ".join(parts) + " " + (f"set to {top_z:.2f} m" if top_z is not None else f"shifted {dz:+.2f} m"))]


def dossier_specs() -> list[Any]:
    """The :class:`~samcloud.assistant.domains.outdoor_edits.OutdoorOpSpec` entries of these ops (tier "full")."""
    oe = _oe()
    point = dict(oe._POINT)
    polygon = {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
               "minItems": 3, "description": "LV95 polygon [[e, n], ...]."}
    return [
        oe._spec("fill_pavement_under", None, oe.TIER_FULL, _op_fill_pavement_under,
                 "The road / sidewalk continues under a vehicle: fill the part of its footprint (and the pavement hole it "
                 "stands in) that no pavement covers, as part of the surrounding pavement.",
                 {"point": {**point, "description": "LV95 point on / near the vehicle."},
                  "pavement": {"type": "string", "description": "Pavement to extend (default: the one bordering most)."},
                  "polygon": polygon, "radius_m": oe._n("Circle radius when no vehicle footprint is known (default 2.5 m).")}),
        oe._spec("close_fence_gap", "fence", oe.TIER_FULL, _op_close_fence_gap,
                 "Make a fence continuous: join it with another piece across a gap (other, in line, up to 8 m or 16 m with continuous measured fence points) and let "
                 "its bottom follow the terrain everywhere (no hole below while the top continues).",
                 {"other": {"type": "string", "description": "Optional second piece to join (it is removed)."},
                  "step_m": oe._n("Vertex spacing along the fence for the terrain-following bottom (default 1 m).")}),
        oe._spec("add_window", "building", oe.TIER_FULL, _op_add_window,
                 "Add a window to a building facade: start / end (LV95) on the facade line, sill / head as LN02 (sill_z, "
                 "head_z) or above the building ground (sill_m, height_m). Evidence: window points / holes in the facade "
                 "points, 3D lines, photos.",
                 {"start": point, "end": point, "sill_z": oe._n("Sill height LN02."), "head_z": oe._n("Head height LN02."),
                  "sill_m": oe._n("Sill above the building ground (default 0.9 m)."),
                  "height_m": oe._n("Window height (default 1.3 m).")}, ("start", "end")),
        oe._spec("set_roof_part", "building", oe.TIER_FULL, _op_set_roof_part,
                 "Adjust one roof part: the roof vertices inside polygon (or point + radius_m) get top_z (LN02, a flat "
                 "part) or move by dz_m; wall tops inside follow, and so do the building's canopies (centre inside) and "
                 "the beams standing on that roof. For a flat roof beside a gable, a canopy or a step.",
                 {"polygon": polygon, "point": point, "radius_m": oe._n("Radius around point (default 3 m)."),
                  "top_z": oe._n("New absolute height LN02 of that roof part."), "dz_m": oe._n("Or: height change in metres.")}),
    ]


__all__ = ["WINDOWS_KEY", "dossier_specs"]
