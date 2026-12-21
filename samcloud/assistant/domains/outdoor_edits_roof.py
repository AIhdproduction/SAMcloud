# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roof, parapet and corner edits of the outdoor (drone / terrestrial) site model.

* ``close_roof`` -- a hole, notch or slot in a roof (or the gap between two parts of one split roof) joins the
  neighbouring roof face: a roof fill (``params.roof_fills`` of the building) at the height of the adjacent roof or a
  given ``top_z``.  The IFC writes it as an ``IfcSlab`` ROOF under the building's ``IfcRoof`` plus the closing wall body;
  never a proxy.  Without ``polygon`` every hole the ``outdoor.roof_holes`` check finds on the building is closed.
* ``set_parapet`` -- parapet (Bruestung / Attika) on one edge, a list of edges, the edges still missing one, or all
  edges of a building outline; ``remove`` takes them away.  Parapets are own ``IfcWall`` PARAPET elements on the roof
  edge (like the pipeline's measured ones, :func:`samcloud.outdoor_model.buildings.parapet_elements`).
* ``set_corner`` -- one building corner becomes sharp (the two facades meet in their intersection) or a clean arc with a
  radius; the facade vertices of the corner move in plan (walls, roof edge and ground together).  Arcs are recorded in
  ``params.outline_arcs`` (DXF bulges, the checks do not flag them).  The corner candidates the pipeline could not decide
  (circle vs. corner fit, ``evidence.corner_candidates`` of the building) are listed by :func:`corner_candidates`.

Coordinates in the parameters are LV95 e / n metres, heights LN02 metres; the scene works in local metres.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.edits import Change, EditError, EditOp

USE_CLOSE_ROOF_KEY = "assistant.outdoor.use_close_roof"
NO_ROOF_HOLE_KEY = "assistant.outdoor.no_roof_hole"
PARAPET_HEIGHT_RANGE_M = (0.1, 2.0)
PARAPET_WIDTH_RANGE_M = (0.1, 1.0)
DEFAULT_PARAPET_HEIGHT_M = 0.6
DEFAULT_PARAPET_WIDTH_M = 0.25
FILL_SLAB_M = 0.2
CORNER_REACH_M = 3.0
ARC_RADIUS_RANGE_M = (0.3, 30.0)


def _oe():
    from samcloud.assistant.domains import outdoor_edits as oe

    return oe


def _arrays(building: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(building.params.vertices, dtype=float)
    t = np.asarray(building.params.triangles, dtype=int)
    roles = np.asarray(building.params.face_roles or [1] * len(t))
    return v, t, roles


def _footprint(building: Any) -> Any:
    from samcloud.assistant.quality.common import largest_polygon
    from samcloud.outdoor_model.terrain import wall_footprints

    prints = wall_footprints([building])
    return largest_polygon(prints[0]) if prints else None


def _extra_list(building: Any, key: str) -> list:
    value = getattr(building.params, key, None)
    if value is None:
        value = (getattr(building.params, "model_extra", None) or {}).get(key)
    return [dict(item) for item in (value or [])]


def _with_extra(building: Any, key: str, value: list) -> Any:
    params = building.params.model_copy(update={key: value})
    return building.model_copy(update={"params": params})


# ---------------------------------------------------------------------------------------------------------- close_roof

def roof_hole_regions(scene: Any, building: Any) -> list[Any]:
    """Holes of the roof of ``building`` (and of the gap to touching buildings), as ``outdoor.roof_holes`` sees them."""
    from samcloud.assistant.quality.outdoor_geometry import _roof_fills, _roof_projection, building_groups, roof_hole_pieces

    oe = _oe()
    rows = []
    for other in oe.elements_of(scene, "building"):
        footprint = _footprint(other)
        if footprint is not None:
            rows.append((other, footprint, _arrays(other)))
    mine = next((row for row in rows if row[0].id == building.id), None)
    if mine is None:
        return []
    for union, members in building_groups(rows):
        if not any(member[0].id == building.id for member in members):
            continue
        import shapely

        from samcloud.assistant.quality.common import largest_polygon

        joined = largest_polygon(union)
        roofs = [r for r in (_roof_projection(*m[2]) for m in members) if r is not None]
        fills = [fill for member in members for fill in _roof_fills(member[0])]
        pieces = roof_hole_pieces(joined, shapely.union_all(roofs) if roofs else None, fills)
        return [piece for piece in pieces if piece.distance(mine[1]) < 0.5]
    return []


def _adjacent_roof_z(building: Any, region: Any) -> float | None:
    """Median roof height of the building next to ``region`` (the roof the hole joins)."""
    from samcloud.assistant.quality.outdoor_geometry import _roof_sampler

    sample = _roof_sampler(*_arrays(building))
    ring = region.buffer(0.6, join_style=2).exterior
    points = np.asarray([ring.interpolate(d).coords[0] for d in np.linspace(0.0, ring.length, 60, endpoint=False)])
    z = sample(points)
    z = z[np.isfinite(z)]
    return float(np.median(z)) if len(z) else None


def _op_close_roof(ctx: Any, op: EditOp) -> list[Change]:
    oe = _oe()
    building = ctx.get(op.target, "building")
    if op.params.get("polygon") is not None:
        regions = [oe._polygon_arg(ctx, op.params.get("polygon"))]
    elif isinstance(op.params.get("_regions"), list) and ctx.replay:
        from shapely.geometry import Polygon

        regions = [Polygon(ring) for ring in op.params["_regions"]]
    else:
        regions = roof_hole_regions(ctx.scene, building)
    if not regions:
        raise EditError(f"{building.id} has no roof hole to close.", key=NO_ROOF_HOLE_KEY, params={"id": building.id})
    heights = oe.building_heights(building)
    top_abs = oe._number(op.params, "top_z")
    fills = _extra_list(building, "roof_fills")
    added = []
    for region in regions:
        top = (top_abs - float(ctx.offset[2])) if top_abs is not None else _adjacent_roof_z(building, region)
        if top is None:
            raise EditError("No roof next to the hole: give top_z.", key=oe.BAD_PARAMS_KEY, params={"param": "top_z"})
        if not heights["ground"] + 1.0 <= top <= heights["ridge"] + 0.5:
            raise EditError("top_z must lie between the building's ground + 1 m and its ridge.", key=oe.INVALID_KEY,
                            params={"name": "top_z", "value": round(top + float(ctx.offset[2]), 2), "min": None, "max": None})
        ring = np.asarray(region.exterior.coords, dtype=float)[:-1, :2]
        fill = {"id": f"{building.id}-roof-fill-{len(fills) + 1}", "outline": ring.round(4).tolist(), "top_z": round(float(top), 4),
                "base_z": round(float(heights["ground"]), 4), "thickness": FILL_SLAB_M, "area_m2": round(float(region.area), 2),
                "evidence": str((op.params.get("evidence") or op.evidence) or "assumed"), "source": "assistant"}
        fills.append(fill)
        added.append(fill)
    ctx.resolved["_regions"] = [fill["outline"] for fill in added]
    changed = _with_extra(building, "roof_fills", fills)
    ctx.put(changed)
    area = sum(fill["area_m2"] for fill in added)
    return [Change(building.id, "building", "modified", oe.snapshot(ctx.scene, building), oe.snapshot(ctx.scene, changed),
                   f"roof closed: {len(added)} hole(s), {area:.1f} m2 joined to the roof (IfcSlab ROOF, no proxy)")]


# ---------------------------------------------------------------------------------------------------------- set_parapet

def _ring(building: Any) -> np.ndarray:
    from samcloud.assistant.quality.outdoor_geometry import _ring as ring_of

    footprint = _footprint(building)
    if footprint is None:
        raise EditError(f"{building.id} has no footprint.", key=_oe().GEOMETRY_KEY, params={"id": building.id})
    return ring_of(footprint)


def parapet_edges(scene: Any, building: Any) -> list[dict]:
    """The outline edges of a building with their parapet state (``outdoor.parapet_consistent``)."""
    from samcloud.assistant.quality.outdoor_geometry import edge_parapets

    walls = [w for w in scene.elements.values() if getattr(w, "building_id", None) == building.id and (getattr(w, "evidence", None) or {}).get("parapet")]
    footprint = _footprint(building)
    return edge_parapets(footprint, _arrays(building), walls) if footprint is not None else []


def _op_set_parapet(ctx: Any, op: EditOp) -> list[Change]:
    from samcloud.assistant.quality.outdoor_geometry import _roof_sampler
    from samcloud.outdoor_model.buildings import parapet_elements

    oe = _oe()
    building = ctx.get(op.target, "building")
    ring = _ring(building)
    count = len(ring)
    edges_param = op.params.get("edges", "missing")
    rows = {row["edge"]: row for row in parapet_edges(ctx.scene, building)}
    if edges_param == "all":
        chosen = [i for i in range(count) if np.linalg.norm(ring[(i + 1) % count] - ring[i]) >= 1.0]
    elif edges_param == "missing":
        chosen = [i for i, row in rows.items() if not row["parapet"]]
    elif isinstance(edges_param, list):
        try:
            chosen = sorted({int(i) % count for i in edges_param})
        except (TypeError, ValueError):
            raise EditError("edges must be 'all', 'missing' or a list of edge indices.", key=oe.BAD_PARAMS_KEY, params={"param": "edges"}) from None
    else:
        raise EditError("edges must be 'all', 'missing' or a list of edge indices.", key=oe.BAD_PARAMS_KEY, params={"param": "edges"})
    if not chosen:
        raise EditError("No outline edge to change.", key=oe.NO_MATCH_KEY, params={"kind": "parapet"})
    existing = [w for w in ctx.scene.elements.values() if getattr(w, "building_id", None) == building.id and (getattr(w, "evidence", None) or {}).get("parapet")]
    changes: list[Change] = []
    if bool(op.params.get("remove")):
        from shapely.geometry import LineString

        for wall in existing:
            axis = LineString([wall.params.start[:2], wall.params.end[:2]])
            for i in chosen:
                edge = LineString([ring[i], ring[(i + 1) % count]])
                if axis.distance(edge) <= float(wall.params.thickness) + 0.1 and axis.length > 0 and \
                        edge.buffer(float(wall.params.thickness) + 0.2).intersection(axis).length >= 0.5 * axis.length:
                    changes.append(Change(wall.id, "wall", "removed", oe.snapshot(ctx.scene, wall), None, "parapet removed"))
                    ctx.drop(wall.id)
                    break
        if not changes:
            raise EditError("No parapet on these edges.", key=oe.NO_MATCH_KEY, params={"kind": "parapet"})
        return changes
    heights_existing = [float(w.params.height) for w in existing]
    height = oe._number(op.params, "height_m")
    height = float(np.median(heights_existing)) if height is None and heights_existing else (DEFAULT_PARAPET_HEIGHT_M if height is None else height)
    oe._in_range("height_m", height, *PARAPET_HEIGHT_RANGE_M)
    width = oe._number(op.params, "width_m")
    width = float(np.median([float(w.params.thickness) for w in existing])) if width is None and existing else (DEFAULT_PARAPET_WIDTH_M if width is None else width)
    oe._in_range("width_m", width, *PARAPET_WIDTH_RANGE_M)
    sample = _roof_sampler(*_arrays(building))
    items = []
    for i in chosen:
        a, b = ring[i], ring[(i + 1) % count]
        length = float(np.linalg.norm(b - a))
        if length < 0.5:
            continue
        u = (b - a) / length
        inward = np.array((-u[1], u[0]))
        z = sample(a + np.outer(np.linspace(0.1, 0.9, 9) * length, u) + inward * (width + 0.05))
        z = z[np.isfinite(z)]
        if not len(z):
            continue
        roof = float(np.median(z))
        items.append({"edge": i, "start": a.tolist(), "end": b.tolist(), "roof_z": roof, "top_z": roof + height, "width": width,
                      "evidence": "measured" if str((op.params.get("evidence") or op.evidence) or "") in ("points", "photo", "mixed") else "assumed"})
    if not items:
        raise EditError("No roof along these edges.", key=oe.NO_MATCH_KEY, params={"kind": "parapet"})
    built = parapet_elements(items, building.id)
    taken = {w.id for w in ctx.scene.elements.values()}
    for wall in built:
        suffix = 1
        new_id = f"{building.id}-parapet-a{suffix}"
        while new_id in taken:
            suffix += 1
            new_id = f"{building.id}-parapet-a{suffix}"
        taken.add(new_id)
        wall = wall.model_copy(update={"id": new_id, "evidence": {**wall.evidence, "source": "assistant"}})
        ctx.add(wall)
        changes.append(Change(wall.id, "wall", "added", None, oe.snapshot(ctx.scene, wall),
                              f"parapet {height:.2f} m high, {width:.2f} m thick on edge {wall.evidence.get('facade_edge', '')}"))
    return changes


# ---------------------------------------------------------------------------------------------------------- set_corner

def corner_candidates(scene: Any) -> list[dict]:
    """Uncertain corners the pipeline kept sharp (circle fit close to the corner fit): ``{"building", "corner" (local),
    "rms_arc", "rms_sharp", "turn_deg"}`` from ``evidence.corner_candidates`` of the buildings plus every irregular
    corner chain the ``outdoor.corners_sharp`` check finds."""
    from samcloud.assistant.quality.outdoor_geometry import irregular_corners

    oe = _oe()
    out = []
    for building in oe.elements_of(scene, "building"):
        for item in (getattr(building, "evidence", None) or {}).get("corner_candidates") or []:
            out.append({"building": building.id, **item, "source": "pipeline"})
        footprint = _footprint(building)
        if footprint is None:
            continue
        from samcloud.assistant.quality.outdoor_geometry import _ring as ring_of

        ring = ring_of(footprint)
        for chain in irregular_corners(ring, _extra_list(building, "outline_arcs")):
            out.append({"building": building.id, "corner": chain["at"], "turn_deg": chain["turn_deg"], "kind": chain["kind"], "source": "check"})
    return out


def _corner_chain(ring: np.ndarray, point: np.ndarray) -> dict | None:
    """The corner chain (or single corner vertex) of ``ring`` nearest to ``point`` within ``CORNER_REACH_M``."""
    from samcloud.buildings.outline_clean import chain_points, find_corner_chains, turn_angles

    best = None
    for chain in find_corner_chains(ring):
        distance = float(np.min(np.linalg.norm(chain_points(ring, chain) - point, axis=1)))
        if distance <= CORNER_REACH_M and (best is None or distance < best[0]):
            best = (distance, chain)
    if best is not None:
        return best[1]
    turns = np.abs(turn_angles(ring))
    candidates = [i for i in range(len(ring)) if turns[i] >= 20.0 and float(np.linalg.norm(ring[i] - point)) <= CORNER_REACH_M]
    if not candidates:
        return None
    i = min(candidates, key=lambda k: float(np.linalg.norm(ring[k] - point)))
    count = len(ring)
    return {"edges": [], "before": (i - 1) % count, "after": i, "turn_deg": float(turn_angles(ring)[i]), "kind": "vertex", "vertex": i}


def _move_plan_vertices(ctx: Any, building: Any, moves: list[tuple[np.ndarray, np.ndarray]]) -> Any:
    """Move vertices within 2 mm of each plan position and remap wall and roof faces when triangles collapse."""
    v, t, roles = _arrays(building)
    v = v.copy()
    for old, new in moves:
        near = np.linalg.norm(v[:, :2] - old[None, :], axis=1) <= 0.002
        v[near, 0], v[near, 1] = float(new[0]), float(new[1])
    keep = []
    for index, face in enumerate(t):
        a, b, c = v[face]
        if float(np.linalg.norm(np.cross(b - a, c - a))) > 1e-9:
            keep.append(index)
    if len(keep) != len(t):
        # Both the facade walls and the roof slabs index the building's original triangle list.
        remap = {old: new for new, old in enumerate(keep)}
        for wall in _oe().elements_of(ctx.scene, "wall"):
            if wall.building_id == building.id and wall.evidence.get("face_indices"):
                faces = [remap[i] for i in wall.evidence["face_indices"] if i in remap]
                ctx.put(wall.model_copy(update={"evidence": {**wall.evidence, "face_indices": faces}}))
        slabs = _extra_list(building, "roof_slabs")
        if slabs:
            for slab in slabs:
                slab["faces"] = [remap[i] for i in slab["faces"] if i in remap]
            building = _with_extra(building, "roof_slabs", [slab for slab in slabs if slab["faces"]])
    t, roles = t[keep], roles[keep]
    params = building.params.model_copy(update={"vertices": [tuple(map(float, p)) for p in v], "triangles": [tuple(map(int, f)) for f in t],
                                                "face_roles": [int(r) for r in roles]})
    return building.model_copy(update={"params": params})


def _op_set_corner(ctx: Any, op: EditOp) -> list[Change]:
    from samcloud.buildings.outline_clean import _arc_points, _intersect, _line_through, chain_points

    oe = _oe()
    building = ctx.get(op.target, "building")
    point = np.asarray(oe._point(ctx, op.params.get("point")), dtype=float)
    mode = str(op.params.get("mode") or "sharp")
    if mode not in ("sharp", "arc"):
        raise EditError("mode must be 'sharp' or 'arc'.", key=oe.BAD_PARAMS_KEY, params={"param": "mode"})
    ring = _ring(building)
    chain = _corner_chain(ring, point)
    if chain is None:
        raise EditError(f"No corner of {building.id} within {CORNER_REACH_M} m.", key=oe.NO_MATCH_KEY, params={"kind": "corner"})
    count = len(ring)
    first_line = _line_through(ring[chain["before"]], ring[(chain["before"] + 1) % count])
    second_line = _line_through(ring[chain["after"]], ring[(chain["after"] + 1) % count])
    corner = _intersect(first_line, second_line)
    if corner is None:
        raise EditError("The two facades are parallel: no corner.", key=oe.GEOMETRY_KEY, params={"id": building.id})
    points = chain_points(ring, chain) if chain["edges"] else ring[[chain["vertex"]]]
    arcs = _extra_list(building, "outline_arcs")
    if mode == "sharp":
        moves = [(p, corner) for p in points]
        text = f"corner at ({corner[0] + float(ctx.offset[0]):.2f}, {corner[1] + float(ctx.offset[1]):.2f}) made sharp"
        arcs = [arc for arc in arcs if float(np.linalg.norm(np.asarray(arc.get("centre", (1e9, 1e9))) - corner)) > 3.0 * float(arc.get("radius", 0.0)) + 0.5]
    else:
        radius = oe._in_range("radius_m", float(oe._number(op.params, "radius_m") or 0.0), *ARC_RADIUS_RANGE_M)
        # tangent points on both facades at distance r * tan(theta / 2) from the corner
        d1, d2 = first_line[1], second_line[1]
        turn = math.atan2(d1[0] * d2[1] - d1[1] * d2[0], float(d1 @ d2))
        tangent = radius * math.tan(abs(turn) / 2.0)
        start, end = corner - d1 * tangent, corner + d2 * tangent
        normal = np.array((-d1[1], d1[0])) * (1.0 if turn > 0 else -1.0)
        centre = start + normal * radius
        facets = _arc_points(centre, radius, start, end, 1.0 if turn > 0 else -1.0, max(5.0, math.degrees(abs(turn)) / max(len(points) - 1, 1)))
        if len(facets) < len(points):
            facets = _arc_points(centre, radius, start, end, 1.0 if turn > 0 else -1.0, math.degrees(abs(turn)) / max(len(points) - 1, 1))
        targets = facets[np.linspace(0, len(facets) - 1, len(points)).round().astype(int)] if len(points) > 1 else np.asarray([corner])
        if len(points) < 3:
            raise EditError("This corner has too few facade vertices for an arc: make it sharp or close it with more facets.",
                            key=oe.GEOMETRY_KEY, params={"id": building.id})
        moves = list(zip(points, targets, strict=True))
        arcs.append({"centre": centre.round(4).tolist(), "radius": round(radius, 4), "sweep_deg": round(math.degrees(abs(turn)), 2),
                     "start": start.round(4).tolist(), "end": end.round(4).tolist(), "ccw": bool(turn > 0),
                     "evidence": str((op.params.get("evidence") or op.evidence) or "assumed")})
        text = f"corner made a {radius:.2f} m arc"
    changed = _move_plan_vertices(ctx, building, moves)
    changed = _with_extra(changed, "outline_arcs", arcs)
    ctx.put(changed)
    return [Change(building.id, "building", "modified", oe.snapshot(ctx.scene, building), oe.snapshot(ctx.scene, changed), text)]


# ---------------------------------------------------------------------------------------------------------- redirect

def roof_hole_of_proxy(scene: Any, footprint: Any, z_top: float) -> tuple[Any, Any] | None:
    """(building, hole region) when a custom building part with plan ``footprint`` would sit in a roof hole / on a roof of
    a building (``outdoor.proxy_on_roof``): the redirect target of ``add_custom_element`` building_part."""
    oe = _oe()
    for building in oe.elements_of(scene, "building"):
        own = _footprint(building)
        if own is None:
            continue
        heights = oe.building_heights(building)
        if z_top < heights["ground"] + 2.0:
            continue
        hull = own.convex_hull
        if footprint.intersection(hull.buffer(0.3)).area < 0.5 * footprint.area:
            continue
        holes = [region for region in roof_hole_regions(scene, building) if region.intersects(footprint)]
        return building, (holes[0] if holes else None)
    return None


def roof_specs() -> list[Any]:
    """The :class:`~samcloud.assistant.domains.outdoor_edits.OutdoorOpSpec` entries of the roof ops (tier "full")."""
    oe = _oe()
    evidence = {"type": "string", "enum": ["points", "photo", "mixed", "assumed"],
                "description": "What the change is based on (photo / SAM mask / points); assumed when nothing was measured."}
    polygon = {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
               "minItems": 3, "description": "Optional LV95 ring [[e, n], ...] of the hole; default: every hole of the roof."}
    return [
        oe._spec("close_roof", "building", oe.TIER_FULL, _op_close_roof,
                 "Close a hole / notch / slot in a building's roof (also the gap to a touching building of the same roof): the "
                 "region joins the neighbouring roof face at its height (or top_z LN02) as part of the IfcRoof. Use this instead "
                 "of add_custom_element for anything missing in a roof.",
                 {"polygon": polygon, "top_z": oe._n("Absolute LN02 roof height of the fill (default: the adjacent roof)."),
                  "evidence": evidence}),
        oe._spec("set_parapet", "building", oe.TIER_FULL, _op_set_parapet,
                 "Parapet (Bruestung / Attika) on a flat roof edge: edges = 'missing' (default, every edge without one), 'all' or "
                 "a list of outline edge indices; height_m above the roof (0.1-2, default: as the existing parapets or 0.6), "
                 "width_m (0.1-1, default 0.25); remove=true takes the parapets of these edges away. Never on a pitched roof.",
                 {"edges": {"anyOf": [{"type": "string", "enum": ["missing", "all"]}, {"type": "array", "items": {"type": "integer"}}],
                            "description": "'missing' | 'all' | [outline edge indices]"}, "height_m": oe._n("Height above the roof in metres."),
                  "width_m": oe._n("Thickness in metres."), "remove": {"type": "boolean"}, "evidence": evidence}),
        oe._spec("set_corner", "building", oe.TIER_FULL, _op_set_corner,
                 "Make one building corner sharp (mode 'sharp': the two facades meet at their intersection) or a clean arc "
                 "(mode 'arc', radius_m 0.3-30) - only when photos / SAM masks / points prove a round corner; point = LV95 "
                 "position near the corner. Check the corner candidates (rms of arc vs. corner fit) first.",
                 {"point": oe._POINT, "mode": {"type": "string", "enum": ["sharp", "arc"]}, "radius_m": oe._n("Arc radius in metres."),
                  "evidence": evidence}, ("point", "mode")),
    ]


__all__ = ["NO_ROOF_HOLE_KEY", "USE_CLOSE_ROOF_KEY", "corner_candidates", "parapet_edges", "roof_hole_of_proxy",
           "roof_hole_regions", "roof_specs"]
