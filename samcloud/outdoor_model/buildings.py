# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Building envelopes, facade openings and their outdoor CAD representation."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
import math
import numpy as np

from samcloud.bim.core.model import (
    BeamElement, BeamParams, BuildingElement, BuildingParams, ColumnElement, ColumnParams, DoorElement, DoorParams,
    OpeningElement, OpeningParams, ParamOrigin, Status, WallElement, WallFunction, WallJustification, WallParams,
    WindowElement, WindowParams,
)
from samcloud.buildings.facades import facade_surfaces, numbering_surfaces
from samcloud.drone.contracts import BuildingModel, LocalFrame, Opening, QAEntry
from samcloud.outdoor_model.element_ids import roof_id, tag, tag_element

LAYER_BUILDING = "S-BLDG"
LAYER_ROOF = "S-BLDG-ROOF"
LAYER_ROOF_EDGE = "S-BLDG-ROOF-EDGE"
LAYER_WINDOW = "S-BLDG-WIND"
LAYER_DOOR = "S-BLDG-DOOR"
LAYER_BEAM = "S-BLDG-BEAM"      # beams on a roof (plan rectangle at the beam top)
LAYER_CANOPY = "S-BLDG-CANP"    # canopies (Vordach): dashed outline, overhead
LAYER_COLUMN = "S-BLDG-COLS"    # supports of a canopy
LAYER_CHIMNEY = "S-BLDG-CHIM"   # Chimneys / flue pipes on a roof (plan outline at the top)
LAYER_SKYLIGHT = "S-BLDG-SKYL"  # Roof windows (plan outline in the roof)
SKYLIGHT_THICKNESS_M = 0.08     # glazing body of a roof window, standing on the roof surface
LAYER_PARAPET = "S-BLDG-PARP"   # parapets (Bruestung / Attika) on the roof edge: plan outline at the parapet top
PARAPET_EMBED_M = 0.02          # a parapet starts this far below the roof edge (no gap to the roof surface)
CANOPY_KEY = "canopies"          # BuildingParams extra: modelled canopies (dicts, see samcloud.buildings.canopies)
CANOPY_CANDIDATES_KEY = "canopy_candidates"  # BuildingParams extra: unproven canopies, for the AI review only


def _status(value: str) -> Status:
    return {"ok": Status.OK, "lod1_fallback": Status.WARNING}.get(value, Status.FAIL)


MIN_FACADE_LENGTH = 0.5  # shorter wall pieces (stair-step risers) are merged into their neighbour
HOST_THICKNESS_M = 0.20  # opening host walls (assumed thickness); the opening body spans the host thickness
FRAME_REVEAL_M = 0.07    # Window / door frame centre this far behind the visible facade (openings.frame_reveal_m)


def frame_reveal(config: dict | None = None) -> float:
    """``openings.frame_reveal_m``: depth of the frame centre behind the visible facade (0 = frame centred in the facade
    plane).  Kept below half the host thickness, so the opening body always crosses the facade surface."""
    value = float(((config or {}).get("openings") or {}).get("frame_reveal_m", FRAME_REVEAL_M))
    return float(min(max(value, 0.0), HOST_THICKNESS_M / 2.0 - 0.02))


def _host_axis(origin: np.ndarray, direction: np.ndarray, outward: np.ndarray | None, reveal: float, *, footprint=None,
               length: float = 0.0) -> tuple[np.ndarray, dict]:
    """Host-wall axis start for a facade line: shifted ``reveal`` into the building, and the evidence the DXF needs to
    draw the window symbol on the visible facade again.  With the building ``footprint`` the outward side is checked
    (wall triangles of a mesh may be wound either way)."""
    if outward is None or reveal <= 0.0:
        return origin, {}
    outward = np.asarray(outward, dtype=float)[:2]
    outward = outward / max(float(np.linalg.norm(outward)), 1e-12)
    if footprint is not None and not footprint.is_empty:
        from shapely.geometry import Point

        middle = np.asarray(origin, float)[:2] + np.asarray(direction, float)[:2] * (length / 2.0)
        if footprint.covers(Point(*(middle + outward * 0.3))) and not footprint.covers(Point(*(middle - outward * 0.3))):
            outward = -outward
    return origin - outward * reveal, {"facade_offset_m": round(float(reveal), 4), "outward": [round(float(v), 6) for v in outward]}


def _facade_surface_list(model: BuildingModel, facades) -> list:
    """Return mesh-exact facade surfaces (one per coplanar LoD2 wall face group)."""
    given = [f for f in (facades or ()) if hasattr(f, "direction_xy") and hasattr(f, "face_indices")]
    if given and all(int(i) < len(model.faces) for f in given for i in f.face_indices):  # Surfaces of a replaced mesh are stale
        return given
    try:
        return facade_surfaces(model, [])
    except Exception:  # noqa: BLE001 - a bad wall mesh must not drop the building
        return []


def _merge_small_surfaces(model: BuildingModel, surfaces: list, protected: set[int]) -> list[tuple[object, list[int], int]]:
    """Group surfaces into walls: ``(primary surface, face indices, member surface positions)``.

    Pieces shorter than ``MIN_FACADE_LENGTH`` that host no opening join the longest touching surface.
    """
    faces = np.asarray(model.faces, int)
    verts = [set(int(v) for i in s.face_indices for v in faces[i]) for s in surfaces]
    target = list(range(len(surfaces)))
    for pos, surface in enumerate(surfaces):
        if pos in protected or float(surface.length) >= MIN_FACADE_LENGTH:
            continue
        best = None
        for other, osurf in enumerate(surfaces):
            if other == pos or float(osurf.length) < MIN_FACADE_LENGTH or not (verts[pos] & verts[other]):
                continue
            if best is None or osurf.length > surfaces[best].length:
                best = other
        if best is not None:
            target[pos] = best
    groups: dict[int, list[int]] = {}
    for pos, primary in enumerate(target):
        groups.setdefault(primary, []).append(pos)
    result = []
    for primary, members in groups.items():
        indices = sorted({int(i) for m in members for i in surfaces[m].face_indices})
        result.append((surfaces[primary], indices, members))
    return result


def _ground_polygon(model: BuildingModel):
    """Plan polygon of the ground faces (role 0) of a building mesh (None without)."""
    import shapely

    v, f, r = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
    ground = f[r == 0] if len(f) and np.any(r == 0) else f
    if not len(ground):
        return None
    corners = v[ground][:, :, :2]
    union = shapely.union_all(shapely.polygons(np.concatenate([corners, corners[:, :1]], axis=1)), grid_size=1e-6)
    return None if union.is_empty else union


def _wall_numbers(model: BuildingModel, hosting: list, merged: list[tuple[object, list[int], int]]) -> list[int]:
    """The id number of every wall in ``merged``: walls numbered earlier (:func:`numbering_surfaces`) keep their number, so
    stored edits stay on their wall; of several walls made from one the largest keeps it, the others follow at the end."""
    corners = np.asarray(model.vertices, float)[np.asarray(model.faces, int)]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    before = numbering_surfaces(model)
    position = {face: pos for pos, surface in enumerate(before) for face in surface.face_indices}
    protected = set()
    for surface in hosting:
        share: dict[int, float] = {}
        for face in position.keys() & set(surface.face_indices):
            share[position[face]] = share.get(position[face], 0.0) + area[face]
        protected.update([max(share, key=share.get)] if share else [])
    former = _merge_small_surfaces(model, before, protected)
    number_of = {face: number for number, (_, indices, _) in enumerate(former) for face in indices}
    shared: dict[tuple[int, int], float] = {}
    for wall, (_, indices, _) in enumerate(merged):
        for face in number_of.keys() & set(indices):
            shared[number_of[face], wall] = shared.get((number_of[face], wall), 0.0) + area[face]
    kept: dict[int, int] = {}
    for number, wall in sorted(shared, key=lambda key: (-shared[key], key)):
        if wall not in kept and number not in kept.values():
            kept[wall] = number
    new = (wall for wall in range(len(merged)) if wall not in kept)
    kept.update({wall: len(former) + rank for rank, wall in enumerate(new)})
    return [kept[wall] for wall in range(len(merged))]


def _wall_elements(model: BuildingModel, facades, protected: set[int] | None = None, reveal: float = 0.0) -> tuple[list[WallElement], dict[int, int]]:
    """One WallElement per facade plane; returns the walls and a surface-position -> wall-index map.

    The axis lies in the facade surface of the LoD2 mesh (the plane the IFC facade body is made of), shifted ``reveal``
    into the building: the window frames sit just behind the visible facade."""
    surfaces = _facade_surface_list(model, facades)
    vertices = np.asarray(model.vertices, float)
    faces = np.asarray(model.faces, int)
    walls: list[WallElement] = []
    index_map: dict[int, int] = {}
    footprint = _ground_polygon(model) if reveal > 0 else None
    merged = _merge_small_surfaces(model, surfaces, protected or set())
    numbers = _wall_numbers(model, [surfaces[pos] for pos in protected or () if pos < len(surfaces)], merged)
    for number, (primary, indices, members) in zip(numbers, merged):
        pts = vertices[faces[indices].ravel()]
        z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
        direction = np.asarray(primary.direction_xy, float)
        origin = np.asarray(primary.origin_xy, float)
        length = max(float(primary.length), float(((pts[:, :2] - origin) @ direction).max()))
        if length <= 1e-6:
            continue
        index = len(walls)
        for member in members:
            index_map[member] = index
        start, shift = _host_axis(origin, direction, getattr(primary, "normal_xy", None), reveal, footprint=footprint, length=length)
        walls.append(WallElement(
            id=f"building-{model.building_id}-facade-{number}", name=f"Building {model.building_id} facade {number}",
            building_id=f"building-{model.building_id}", params=WallParams(
                start=tuple(float(v) for v in start), end=tuple(float(v) for v in start + direction * length),
                thickness=HOST_THICKNESS_M, height=max(z_max - z_min, 0.1), base_offset=z_min,
                justification=WallJustification.CENTER, function=WallFunction.EXTERIOR,
            ), param_origin={"start": ParamOrigin.FITTED, "end": ParamOrigin.FITTED, "thickness": ParamOrigin.ASSUMED,
                           "height": ParamOrigin.FITTED, "base_offset": ParamOrigin.FITTED},
            evidence={"face_indices": indices, **shift}, status=_status(model.status),
        ))
    return walls, index_map


def _merged_wall(model: BuildingModel, facade_walls: list[WallElement]) -> WallElement:
    """The single exterior wall of a building: every facade face in one element.

    Its axis is that of the longest facade (only a reference line); the IFC body is the facade mesh.
    """
    faces = np.asarray(model.faces, int)
    vertices = np.asarray(model.vertices, float)
    indices = [int(i) for i in np.flatnonzero(np.asarray(model.face_roles) == 1)]
    points = vertices[faces[indices].ravel()] if indices else vertices
    z_min, z_max = float(points[:, 2].min()), float(points[:, 2].max())
    reference = max(facade_walls, key=lambda w: float(np.hypot(w.params.end[0] - w.params.start[0], w.params.end[1] - w.params.start[1])), default=None)
    if reference is not None:
        start, end = reference.params.start, reference.params.end
    else:
        low = points[:, :2]
        start, end = tuple(float(v) for v in low.min(axis=0)), tuple(float(v) for v in low.max(axis=0))
        if np.hypot(end[0] - start[0], end[1] - start[1]) < 1e-3:
            end = (start[0] + 1.0, start[1])
    bid = int(model.building_id)
    return WallElement(
        id=f"building-{bid}-wall", name=f"Fassade {bid}", building_id=f"building-{bid}", params=WallParams(
            start=tuple(float(v) for v in start), end=tuple(float(v) for v in end),
            thickness=0.20, height=max(z_max - z_min, 0.1), base_offset=z_min,
            justification=WallJustification.CENTER, function=WallFunction.EXTERIOR,
        ), param_origin={"start": ParamOrigin.FITTED, "end": ParamOrigin.FITTED, "thickness": ParamOrigin.ASSUMED,
                       "height": ParamOrigin.FITTED, "base_offset": ParamOrigin.FITTED},
        evidence={"face_indices": indices, "facade_count": len(facade_walls)}, status=_status(model.status),
    )


def build_building_elements(
    models: list[BuildingModel], openings_by_building: dict[int, list[Opening]], facades_by_building,
    *, config: dict | None = None,
) -> tuple[list[object], list[QAEntry]]:
    """Build LoD envelopes plus IFC-hosted accepted windows and doors.

    Facade ``WallElement`` records provide a proper IFC host for void/fill relations while the
    ``BuildingElement`` remains the authoritative measured LoD envelope.
    """
    elements: list[object] = []
    qa: list[QAEntry] = []
    for model in models:
        bid = int(model.building_id)
        if model.status == "failed":
            qa.append(QAEntry("building", f"building-{bid}", model.reason or "reconstruction failed"))
            continue
        vertices, faces = np.asarray(model.vertices, float), np.asarray(model.faces, int)
        squared = rectangular_outline_vertices(vertices, faces, np.asarray(model.face_roles))
        if squared is not None:  # An outline that is a rectangle within the tolerance gets sharp right angles
            vertices = squared
            model = replace(model, vertices=vertices)
        sharpened = sharpen_outline_corners(vertices, faces, np.asarray(model.face_roles), _outline_records(model.heights)[0])
        if sharpened is not None:  # Bevels / corner chains left by the shell (overhang sealing) become sharp
            vertices = sharpened
            model = replace(model, vertices=vertices)
        if len(vertices) < 4 or len(faces) == 0:
            qa.append(QAEntry("building", f"building-{bid}", "empty building mesh"))
            continue
        evidence = {"building_id": bid, "lod": model.lod, "coverage": model.coverage, "rmse": model.rmse}
        extras = {key: list(model.heights.get(key) or []) for key in (CANOPY_KEY, CANOPY_CANDIDATES_KEY, "roof_fills") if model.heights.get(key)}
        arcs, candidates = _outline_records(model.heights)
        if arcs:
            extras[OUTLINE_ARCS_KEY] = arcs  # evidenced round corners / curved facades (DXF bulges, not flagged by the checks)
        if candidates:
            evidence["corner_candidates"] = candidates  # uncertain corners for the AI review (set_corner)
        if model.heights.get("roof_evidence") == "assumed":
            evidence["roof_evidence"] = "assumed"  # Roof not measured (e.g. 360 capture from the ground), closed at the wall top
        counter = (model.heights.get("parapet_report") or {}).get("counter_segments")
        if counter:
            evidence["parapet_counter_evidence"] = counter  # edges measured flush: no parapet there (outdoor.parapet_consistent)
        if ((config or {}).get("buildings", {}).get("roof_slabs") or {}).get("enabled"):
            # one IfcSlab ROOF per roof face under the IfcRoof (buildings.roof_slabs); ids <building>-roof-face-<n>
            groups = roof_face_groups(vertices, faces, np.asarray(model.face_roles))
            if groups:
                extras[ROOF_SLABS_KEY] = [{**group, "id": f"building-{bid}-{group['id']}"} for group in groups]
                mark_dormer_slabs(extras[ROOF_SLABS_KEY], vertices, faces, (model.heights.get("roof_form") or {}).get("dormers") or [])
        form = model.heights.get("roof_form")
        if isinstance(form, dict) and form.get("form"):
            # Recognised roof form (outdoor.roof_form_fit, AI review); the dormer outlines stay in the model report
            evidence["roof_form"] = {key: form[key] for key in ("form", "confidence", "params", "applied", "reason", "parapet", "setbacks", "roof_form_fit")
                                     if key in form}
            if form.get("dormers"):
                evidence["roof_form"]["dormers"] = [{k: v for k, v in d.items() if k != "outline"} for d in form["dormers"]]
        building = BuildingElement(
            id=f"building-{bid}", tag=str(bid), name=f"Building {bid}",
            params=BuildingParams(vertices=[tuple(map(float, p)) for p in vertices], triangles=[tuple(map(int, f)) for f in faces],
                                 face_roles=[int(v) for v in np.asarray(model.face_roles)], **extras),
            param_origin={"vertices": ParamOrigin.FITTED, "triangles": ParamOrigin.FITTED, "face_roles": ParamOrigin.FITTED},
            source_instance_ids=[str(bid)], evidence={k: v for k, v in evidence.items() if v is not None}, status=_status(model.status),
            notes=[model.reason] if model.reason else [],
        )
        building.metrics.deviation_rms = model.rmse
        building.metrics.coverage = model.coverage
        elements.append(building)
        hosting = {int(o.facade_index) for o in (openings_by_building or {}).get(bid, ()) if o.facade_index >= 0}
        walls, index_map = _wall_elements(model, (facades_by_building or {}).get(bid, ()), hosting, reveal=frame_reveal(config))
        merged = _merged_wall(model, walls)
        used_hosts: set[int] = set()
        for ordinal, opening in enumerate(_spaced_on_hosts((openings_by_building or {}).get(bid, ()), index_map)):
            oid = f"building-{bid}-opening-{ordinal}"
            if opening.status not in ("ok", "warning") or opening.u1 <= opening.u0 or opening.z1 <= opening.z0:
                qa.append(QAEntry("opening", oid, opening.reason or "rejected opening"))
                continue
            if opening.facade_index not in index_map:
                qa.append(QAEntry("opening", oid, "facade index has no host wall"))
                continue
            width, height = float(opening.u1 - opening.u0), float(opening.z1 - opening.z0)
            used_hosts.add(index_map[opening.facade_index])
            host = walls[index_map[opening.facade_index]]
            opening_el = OpeningElement(
                id=oid, name=f"{opening.kind} opening", building_id=host.building_id,
                params=OpeningParams(host_wall_id=host.id, position_along_axis=max(width / 2.0, float(opening.u0) + width / 2.0), width=width,  # axis position = opening centre
                                     height=height, sill_height=max(0.0, float(opening.z0 - host.params.base_offset)),
                                     reveal_depth=float((opening.evidence.notes or {}).get("reveal_depth_m", host.params.thickness))),
                param_origin={"host_wall_id": ParamOrigin.FITTED, "position_along_axis": ParamOrigin.FITTED,
                              "width": ParamOrigin.FITTED, "height": ParamOrigin.FITTED, "sill_height": ParamOrigin.FITTED,
                              "reveal_depth": ParamOrigin.MEASURED if "reveal_depth_m" in (opening.evidence.notes or {}) else ParamOrigin.ASSUMED},
                evidence={"views": opening.evidence.views, "points": opening.evidence.points},
                status=_status(opening.status),
            )
            elements.append(opening_el)
            common = dict(id=f"{oid}-{opening.kind}", name=opening.kind.title(), building_id=host.building_id,
                          param_origin={"opening_id": ParamOrigin.FITTED}, status=_status(opening.status))
            if opening.kind == "door":
                elements.append(DoorElement(params=DoorParams(opening_id=oid), **common))
            elif opening.kind == "window":
                elements.append(WindowElement(params=WindowParams(opening_id=oid), **common))
            else:
                qa.append(QAEntry("opening", oid, f"unknown opening kind {opening.kind}"))
        elements.append(merged)
        elements.extend(parapet_elements(model.heights.get("parapets") or (), building.id, qa))
        elements.extend(_beam_elements(model, building.id, qa))
        elements.extend(_chimney_elements(model, building.id, qa))
        elements.extend(_skylight_elements(model, building.id, qa))
        elements.extend(_canopy_columns(extras.get(CANOPY_KEY) or [], building.id, qa))
        for position in sorted(used_hosts):  # facade walls survive only as opening hosts
            host = walls[position]
            host.evidence = {**{k: v for k, v in host.evidence.items() if k != "face_indices"}, "host_only": True, "merged_wall": merged.id}
            host.name = f"{host.name} (opening host)"
            elements.append(host)
    return elements, qa


def _spaced_on_hosts(openings: Sequence[Opening], index_map: dict) -> list[Opening]:
    """The window spacing rule as the very last step, on the host wall axis the IFC /
    DXF place the windows on (several facade surfaces can share one host wall): every window keeps ``min_spacing_m`` to its
    row neighbours (:func:`samcloud.buildings.facade_windows.space_windows`)."""
    from samcloud.buildings.facade_windows import space_windows, window_settings

    openings = list(openings)
    groups: dict[int, list[dict]] = {}
    for position, opening in enumerate(openings):
        if opening.facade_index in index_map and opening.status in ("ok", "warning") and opening.u1 > opening.u0:
            groups.setdefault(index_map[opening.facade_index], []).append(
                {"kind": opening.kind, "u0": float(opening.u0), "u1": float(opening.u1), "z0": float(opening.z0), "z1": float(opening.z1), "_at": position})
    spacing = float(window_settings(None)["min_spacing_m"])
    for items in groups.values():
        if len(items) >= 2 and space_windows(items, spacing):
            for item in items:
                opening = openings[item["_at"]]
                if (item["u0"], item["u1"]) != (opening.u0, opening.u1) and item["u1"] > item["u0"]:
                    openings[item["_at"]] = replace(opening, u0=item["u0"], u1=item["u1"])
    return openings


def _offset_line(a: np.ndarray, b: np.ndarray, distance: float) -> tuple[np.ndarray, np.ndarray]:
    direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
    inward = np.array((-direction[1], direction[0]))  # left of a CCW facade edge = inside the building
    return a + inward * distance, direction


def _line_cross(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    (p, r), (q, t) = first, second
    cross = float(r[0] * t[1] - r[1] * t[0])
    if abs(cross) < 1e-6:
        return None
    return p + r * (float((q - p)[0] * t[1] - (q - p)[1] * t[0]) / cross)


def parapet_elements(parapets, building_id: str, qa: list[QAEntry] | None = None) -> list[WallElement]:
    """IfcWall PARAPET elements of a building's parapets (``model.heights["parapets"]``, :mod:`samcloud.buildings.eaves`).

    Each parapet stands on the roof edge with its outer face on the facade line (axis ``width / 2`` inside it), from
    the roof height (``PARAPET_EMBED_M`` below) to the measured or harmonised top; parapets that meet at a facade corner
    meet with their axes at the corner of the inner offset lines (the wall join mitres them).  Ids
    ``<building>-parapet-<n>``; ``evidence.parapet`` marks them, ``evidence.measured`` false = assumed (no counter
    evidence, building-wide rule)."""
    items = [dict(item) for item in parapets or () if item.get("start") is not None and item.get("end") is not None]
    out: list[WallElement] = []
    if not items:
        return out
    lines = []
    for item in items:
        a, b = np.asarray(item["start"], float)[:2], np.asarray(item["end"], float)[:2]
        lines.append((a, b, _offset_line(a, b, float(item["width"]) / 2.0)))
    for number, (item, (a, b, line)) in enumerate(zip(items, lines, strict=True)):
        start, end = line[0], line[0] + line[1] * float(np.linalg.norm(b - a))
        for other, (oa, ob, oline) in enumerate(lines):
            if other == number:
                continue
            if float(np.linalg.norm(ob - a)) < 0.05:  # the previous parapet ends at this one's start (corner)
                corner = _line_cross(oline, line)
                if corner is not None and float(np.linalg.norm(corner - start)) < 2.0 * float(item["width"]) + 0.1:
                    start = corner
            if float(np.linalg.norm(oa - b)) < 0.05:  # the next parapet starts at this one's end
                corner = _line_cross(line, oline)
                if corner is not None and float(np.linalg.norm(corner - end)) < 2.0 * float(item["width"]) + 0.1:
                    end = corner
        height = float(item["top_z"]) - float(item["roof_z"]) + PARAPET_EMBED_M
        pid = f"{building_id}-parapet-{number}"
        if float(np.linalg.norm(end - start)) < 0.1 or height <= 0.05:
            if qa is not None:
                qa.append(QAEntry("parapet", pid, "parapet too short or too low: not built"))
            continue
        measured = item.get("evidence") == "measured"
        out.append(WallElement(
            id=pid, name=f"Building {building_id.rsplit('-', 1)[-1]} parapet {number}", building_id=building_id, predefined_type="PARAPET",
            params=WallParams(start=tuple(float(v) for v in start), end=tuple(float(v) for v in end), thickness=float(item["width"]),
                              height=height, base_offset=float(item["roof_z"]) - PARAPET_EMBED_M,
                              justification=WallJustification.CENTER, function=WallFunction.EXTERIOR),
            param_origin={"start": ParamOrigin.FITTED, "end": ParamOrigin.FITTED,
                          "thickness": ParamOrigin.MEASURED if measured else ParamOrigin.ASSUMED,
                          "height": ParamOrigin.MEASURED if measured else ParamOrigin.ASSUMED, "base_offset": ParamOrigin.FITTED},
            evidence={"parapet": True, "measured": measured, "source": "eaves", "facade_edge": item.get("facade_edge"),
                      "facade_start": [float(v) for v in a], "facade_end": [float(v) for v in b],
                      "top_z": float(item["top_z"]), "roof_z": float(item["roof_z"])},
            status=Status.OK if measured else Status.WARNING,
        ))
    return out


def parapet_plan_entity(wall: WallElement, frame: LocalFrame) -> dict:
    """Closed plan outline of a parapet (axis x thickness) at its top (LV95)."""
    p = wall.params
    start, end = np.asarray(p.start, float), np.asarray(p.end, float)
    corners = _rectangle((start + end) / 2.0, end - start, float(np.linalg.norm(end - start)), float(p.thickness))
    top = float(p.base_offset) + float(p.height)
    points = frame.to_lv95(np.column_stack([corners, np.full(4, top)]))
    return {"type": "lwpolyline", "points": points.tolist(), "closed": True, "elevation": float(points[0, 2])}


def is_parapet(element: object) -> bool:
    return isinstance(element, WallElement) and bool((element.evidence or {}).get("parapet"))


OUTLINE_ARCS_KEY = "outline_arcs"  # BuildingParams extra: arcs of the outline (samcloud.buildings.outline_clean)


def _params_extra(element: object, key: str) -> list[dict]:
    params = getattr(element, "params", None)
    value = getattr(params, key, None)
    if value is None:
        value = (getattr(params, "model_extra", None) or {}).get(key)
    return [dict(item) for item in (value or []) if isinstance(item, dict)]


def outline_bulges(ring: np.ndarray, arcs: list[dict], tolerance: float = 0.03) -> tuple[np.ndarray, list[float]] | None:
    """The outline ring with every run of facets on a recorded arc replaced by one DXF arc segment (bulge = tan(sweep/4)):
    ``(points (N, 3), bulges (N,))`` or None without arcs on the ring."""
    if not arcs or len(ring) < 3:
        return None
    ring = np.asarray(ring, dtype=float)
    count = len(ring)
    on = np.zeros(count, dtype=int) - 1
    for number, arc in enumerate(arcs):
        centre, radius = np.asarray(arc.get("centre", (0.0, 0.0)), float)[:2], float(arc.get("radius", 0.0))
        hit = np.abs(np.linalg.norm(ring[:, :2] - centre, axis=1) - radius) <= tolerance
        on[hit & (on < 0)] = number
    if not np.any(on >= 0):
        return None
    points, bulges = [], []
    index = 0
    start = int(np.flatnonzero(on < 0)[0]) if np.any(on < 0) else 0
    order = [(start + k) % count for k in range(count)]
    while index < count:
        i = order[index]
        j = order[(index + 1) % count]
        arc_id = on[i] if on[i] >= 0 and on[j] == on[i] else -1
        if arc_id < 0:
            points.append(ring[i])
            bulges.append(0.0)
            index += 1
            continue
        run_end = index + 1
        while run_end < count and on[order[run_end % count]] == arc_id and on[order[(run_end + 1) % count]] == arc_id:
            run_end += 1
        a, b = ring[i, :2], ring[order[run_end % count], :2]
        centre = np.asarray(arcs[arc_id]["centre"], float)[:2]
        a0, a1 = math.atan2(a[1] - centre[1], a[0] - centre[0]), math.atan2(b[1] - centre[1], b[0] - centre[0])
        sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        points.append(ring[i])
        bulges.append(math.tan(sweep / 4.0))
        index = run_end
    return np.asarray(points, dtype=float), [float(v) for v in bulges]


def _outline_records(heights: dict) -> tuple[list[dict], list[dict]]:
    """Arcs and uncertain corner candidates of the outline cleaning (source outline and facade polygon)."""
    arcs: list[dict] = []
    candidates: list[dict] = []
    for report in ((heights or {}).get("outline_clean") or {}, ((heights or {}).get("facade_inset") or {}).get("outline_clean") or {}):
        arcs.extend(dict(item) for item in report.get("arcs") or [])
        candidates.extend(dict(item) for item in report.get("candidates") or [])
    return arcs, candidates


def _beam_elements(model: BuildingModel, building_id: str, qa: list[QAEntry]) -> list[BeamElement]:
    """IfcBeam elements of the beams found on the roof (``model.heights["beams"]``, :mod:`samcloud.buildings.roof_beams`)."""
    out: list[BeamElement] = []
    for number, beam in enumerate(model.heights.get("beams") or (), start=1):
        bid = f"{building_id}-beam-{number}"
        try:
            out.append(BeamElement(
                id=bid, name=f"Beam {model.building_id}.{number}", building_id=building_id,
                params=BeamParams(start=tuple(map(float, beam["start"])), end=tuple(map(float, beam["end"])), width=float(beam["width"]),
                                  depth=float(beam["depth"]), bottom_z=float(beam["bottom_z"])),
                param_origin={"start": ParamOrigin.FITTED, "end": ParamOrigin.FITTED, "width": ParamOrigin.FITTED,
                              "depth": ParamOrigin.FITTED, "bottom_z": ParamOrigin.FITTED},
                evidence={"source": "dsm", "on_roof_of": building_id, **{k: beam[k] for k in ("cells", "pieces", "top_spread_m", "length") if k in beam}},
                status=Status.OK,
            ))
        except Exception as exc:  # noqa: BLE001 - a degenerate beam is reported, the building stays
            qa.append(QAEntry("beam", bid, f"beam not built: {exc}"))
    return out


def is_skylight(element: object) -> bool:
    """A roof window (ColumnElement written as IfcWindow SKYLIGHT, lying in the roof plane)."""
    return isinstance(element, ColumnElement) and getattr(element, "ifc_class", "") == "IfcWindow"


def is_chimney(element: object) -> bool:
    """A chimney / flue pipe (ColumnElement written as IfcChimney)."""
    return isinstance(element, ColumnElement) and getattr(element, "ifc_class", "") == "IfcChimney"


def _chimney_elements(model: BuildingModel, building_id: str, qa: list[QAEntry]) -> list[ColumnElement]:
    """IfcChimney elements of the chimneys / flue pipes found on the roof (``model.heights["chimneys"]``,
    :mod:`samcloud.buildings.chimneys`): a column body (rectangle or round pipe) from the roof to the measured top."""
    out: list[ColumnElement] = []
    roof_tris = _roof_triangles(model)
    number = 0
    for item in model.heights.get("chimneys") or ():
        item = item if item.get("source") == "facade_pipe" else _seated_on_roof(item, roof_tris)  # a flue pipe stands beside the facade
        if item is None:  # not over the modelled roof, or not clearly above it (roof step edge, buried in a higher roof part)
            continue
        number += 1
        cid = f"{building_id}-chimney-{number}"
        try:
            out.append(ColumnElement(
                id=cid, name=f"Chimney {model.building_id}.{number}", building_id=building_id, ifc_class="IfcChimney",
                params=ColumnParams(center=tuple(map(float, item["center"])), profile=item.get("profile", "rect"), width=float(item["width"]),
                                    depth=float(item.get("depth") or item["width"]), rotation=float(item.get("rotation", 0.0)),
                                    base_z=float(item["base_z"]), height=float(item["height"])),
                param_origin={"center": ParamOrigin.FITTED, "width": ParamOrigin.FITTED, "base_z": ParamOrigin.FITTED, "height": ParamOrigin.FITTED},
                evidence={"source": "dsm", "on_roof_of": building_id, **{k: item[k] for k in ("area_m2", "cells", "top_z", "rise_m") if k in item}},
                status=Status.OK,
            ))
        except Exception as exc:  # noqa: BLE001 - a degenerate chimney is reported, the building stays
            qa.append(QAEntry("chimney", cid, f"chimney not built: {exc}"))
    return out


CHIMNEY_MIN_RISE_M = 0.5


def _roof_triangles(model) -> np.ndarray:
    """(T, 3, 3) roof faces (role 2) of a building model; empty without a mesh."""
    v = np.asarray(getattr(model, "vertices", None) if getattr(model, "vertices", None) is not None else np.zeros((0, 3)), float)
    f = np.asarray(getattr(model, "faces", None) if getattr(model, "faces", None) is not None else np.zeros((0, 3)), int)
    r = np.asarray(getattr(model, "face_roles", None) if getattr(model, "face_roles", None) is not None else [])
    return v[f[r == 2]] if len(f) and len(r) == len(f) and len(v) else np.zeros((0, 3, 3))


def _roof_heights(roof_tris: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Highest modelled roof z above each plan point (NaN where no roof face covers it)."""
    out = np.full(len(xy), np.nan)
    if not len(roof_tris):
        return out
    a, b, c = roof_tris[:, 0], roof_tris[:, 1], roof_tris[:, 2]
    e1, e2 = (b - a)[:, :2], (c - a)[:, :2]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok = np.abs(det) > 1e-9
    a, b, c, e1, e2, det = a[ok], b[ok], c[ok], e1[ok], e2[ok], det[ok]
    for k, p in enumerate(np.asarray(xy, float)):
        d = p - a[:, :2]
        u = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / det
        w = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / det
        hit = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        if hit.any():
            out[k] = float(np.max(a[hit, 2] + u[hit] * (b[hit, 2] - a[hit, 2]) + w[hit] * (c[hit, 2] - a[hit, 2])))
    return out


def _seated_on_roof(item: dict, roof_tris: np.ndarray) -> dict | None:
    """A chimney stands on the modelled roof: its base is the lowest roof height under its footprint (no floating, no
    gap), and its measured top must clear the highest roof height there by ``CHIMNEY_MIN_RISE_M``; otherwise it is a roof
    step, an edge or something hidden in the roof mesh and is dropped. Without a roof mesh the DSM values stay."""
    if not len(roof_tris):
        return item
    cx, cy = map(float, item["center"][:2])
    angle = np.radians(float(item.get("rotation", 0.0)))
    d, n = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    hw, hd = float(item["width"]) / 2.0, float(item.get("depth") or item["width"]) / 2.0
    pts = np.array([[cx, cy]] + [[cx, cy] + sx * hw * d + sy * hd * n for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    z = _roof_heights(roof_tris, pts)
    if np.isnan(z[0]):
        return None
    top = float(item.get("top_z") or float(item["base_z"]) + float(item["height"]))
    base, roof_max = float(np.nanmin(z)), float(np.nanmax(z))
    if top - roof_max < CHIMNEY_MIN_RISE_M:
        return None
    return {**item, "base_z": base, "height": top - base}


def _skylight_elements(model: BuildingModel, building_id: str, qa: list[QAEntry]) -> list[ColumnElement]:
    """IfcWindow SKYLIGHT elements of the roof windows (``model.heights["roof_windows"]``,
    :mod:`samcloud.buildings.skylights`): a thin glazing body on the modelled roof surface, tilted with the roof face
    under its centre (``evidence["normal"]``).  A roof window not over a modelled roof face, or measured more than
    0.5 m off it (glass of another level), is left out."""
    out: list[ColumnElement] = []
    roof_tris = _roof_triangles(model)
    number = 0
    for item in model.heights.get("roof_windows") or ():
        centre = np.asarray(item["center"], float)[:2]
        z = _roof_heights(roof_tris, centre[None, :])[0]
        if not np.isfinite(z) or abs(z - float(item["z"])) > 0.5:
            qa.append(QAEntry("roof_window", f"{building_id}-roof-window", "roof window not on the modelled roof: left out"))
            continue
        normal = _roof_normal(roof_tris, centre)
        number += 1
        wid = f"{building_id}-roof-window-{number}"
        try:
            out.append(ColumnElement(
                id=wid, name=f"Roof window {model.building_id}.{number}", building_id=building_id, ifc_class="IfcWindow",
                predefined_type="SKYLIGHT",
                params=ColumnParams(center=tuple(map(float, centre)), profile="rect", width=float(item["width"]), depth=float(item["depth"]),
                                    rotation=float(item.get("rotation", 0.0)), base_z=float(z), height=SKYLIGHT_THICKNESS_M),
                param_origin={"center": ParamOrigin.FITTED, "width": ParamOrigin.FITTED, "base_z": ParamOrigin.FITTED},
                evidence={"source": "window points in the roof", "on_roof_of": building_id, "normal": [float(x) for x in normal],
                          "points": int(item.get("points", 0)), "area_m2": float(item.get("area_m2", 0.0))},
                status=Status.OK,
            ))
        except Exception as exc:  # noqa: BLE001 - a degenerate roof window is reported, the building stays
            qa.append(QAEntry("roof_window", wid, f"roof window not built: {exc}"))
    return out


def _roof_normal(roof_tris: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Upward unit normal of the highest roof face over ``xy`` (vertical when none)."""
    best, normal = -np.inf, np.array([0.0, 0.0, 1.0])
    for a, b, c in roof_tris:
        n = np.cross(b - a, c - a)
        if abs(n[2]) < 1e-9:
            continue
        e1, e2, d = (b - a)[:2], (c - a)[:2], xy - a[:2]
        det = e1[0] * e2[1] - e1[1] * e2[0]
        u, w = (d[0] * e2[1] - d[1] * e2[0]) / det, (e1[0] * d[1] - e1[1] * d[0]) / det
        if u >= -1e-6 and w >= -1e-6 and u + w <= 1 + 1e-6:
            z = a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2])
            if z > best:
                best, normal = z, (n if n[2] > 0 else -n) / np.linalg.norm(n)
    return normal


def _canopy_columns(canopies: list[dict], building_id: str, qa: list[QAEntry]) -> list[ColumnElement]:
    """IfcColumn elements of the supports measured below the modelled canopies."""
    out: list[ColumnElement] = []
    for canopy in canopies:
        for column in canopy.get("columns") or ():
            cid = str(column.get("id") or f"{canopy.get('id')}-column-{len(out) + 1}")
            try:
                out.append(ColumnElement(
                    id=cid, name=f"Canopy column {cid.rsplit('-', 1)[-1]}", building_id=building_id,
                    params=ColumnParams(center=tuple(map(float, column["center"])), profile="rect", width=float(column["width"]),
                                        depth=float(column["width"]), base_z=float(column["base_z"]), height=float(column["height"])),
                    param_origin={"center": ParamOrigin.FITTED, "width": ParamOrigin.FITTED, "base_z": ParamOrigin.FITTED, "height": ParamOrigin.FITTED},
                    evidence={"source": "points", "canopy": canopy.get("id"), "points": int(column.get("points") or 0)}, status=Status.OK,
                ))
            except Exception as exc:  # noqa: BLE001
                qa.append(QAEntry("column", cid, f"column not built: {exc}"))
    return out


def facade_window_records(elements: Iterable[object]) -> list[dict]:
    """Every facade window of a scene as one record (the structure the IFC and DXF writers use: WindowElement ->
    OpeningElement -> host WallElement of the building):
    ``{"window_id", "opening_id", "host_id", "building_id", "p0", "p1" (local x, y on the host axis), "sill_z", "head_z"}``."""
    items = list(elements)
    by_id = {getattr(item, "id", None): item for item in items}
    out = []
    for window in items:
        if not isinstance(window, WindowElement):
            continue
        opening = by_id.get(window.params.opening_id)
        host = by_id.get(opening.params.host_wall_id) if isinstance(opening, OpeningElement) else None
        if not isinstance(host, WallElement):
            continue
        a, b = np.asarray(host.params.start, float), np.asarray(host.params.end, float)
        direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        centre, width = float(opening.params.position_along_axis), float(opening.params.width)
        sill = float(host.params.base_offset) + float(opening.params.sill_height)
        out.append({"window_id": window.id, "opening_id": opening.id, "host_id": host.id, "building_id": host.building_id,
                    "p0": (a + direction * (centre - width / 2.0)).tolist(), "p1": (a + direction * (centre + width / 2.0)).tolist(),
                    "sill_z": sill, "head_z": sill + float(opening.params.height)})
    return out


def facade_window_elements(building_id: str, key: str, facade_start, facade_end, p0, p1, sill_z: float, head_z: float, *,
                           base_z: float, source: str = "assistant", outward=None, reveal: float = FRAME_REVEAL_M) -> list[object]:
    """Host wall (the facade line, ``host_only`` like the detector's opening hosts), opening and window of one added window
    (ids ``<building>-facade-<key>``, ``<building>-opening-<key>``, ``<opening>-window``).  ``p0`` / ``p1`` lie on the facade
    line ``facade_start`` -> ``facade_end`` (local x, y); ``sill_z`` / ``head_z`` / ``base_z`` are absolute local heights."""
    a, b = np.asarray(facade_start, float)[:2], np.asarray(facade_end, float)[:2]
    length = float(np.linalg.norm(b - a))
    direction = (b - a) / max(length, 1e-9)
    t0, t1 = sorted((float((np.asarray(p0, float)[:2] - a) @ direction), float((np.asarray(p1, float)[:2] - a) @ direction)))
    a_host, shift = _host_axis(a, direction, outward, float(reveal))  # The frame just behind the visible facade
    b_host = a_host + (b - a)
    host = WallElement(
        id=f"{building_id}-facade-{key}", name=f"Building {building_id.rsplit('-', 1)[-1]} facade (opening host)", building_id=building_id,
        params=WallParams(start=tuple(float(v) for v in a_host), end=tuple(float(v) for v in b_host), thickness=HOST_THICKNESS_M,
                          height=max(float(head_z) - float(base_z), 0.1), base_offset=float(base_z),
                          justification=WallJustification.CENTER, function=WallFunction.EXTERIOR),
        param_origin={"start": ParamOrigin.FITTED, "end": ParamOrigin.FITTED, "thickness": ParamOrigin.ASSUMED},
        evidence={"host_only": True, "merged_wall": f"{building_id}-wall", "source": source, **shift}, status=Status.OK,
    )
    oid = f"{building_id}-opening-{key}"
    width = t1 - t0
    opening = OpeningElement(
        id=oid, name="window opening", building_id=building_id,
        params=OpeningParams(host_wall_id=host.id, position_along_axis=(t0 + t1) / 2.0, width=width, height=float(head_z) - float(sill_z),
                             sill_height=max(0.0, float(sill_z) - float(base_z)), reveal_depth=0.20),
        param_origin={"position_along_axis": ParamOrigin.FITTED, "width": ParamOrigin.FITTED, "height": ParamOrigin.FITTED},
        evidence={"source": source}, status=Status.OK,
    )
    window = WindowElement(id=f"{oid}-window", name="Window", building_id=building_id, params=WindowParams(opening_id=oid),
                           param_origin={"opening_id": ParamOrigin.FITTED}, evidence={"source": source}, status=Status.OK)
    return [host, opening, window]


def _boundary_loop(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray | None:
    """Largest closed boundary loop (counter-clockwise, (N,3), first point not repeated) of a triangle set."""
    from collections import Counter

    counts = Counter(tuple(sorted((int(a), int(b)))) for face in faces for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])))
    neighbours: dict[int, list[int]] = {}
    for (a, b), count in counts.items():
        if count == 1:
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)
    if not neighbours or any(len(items) != 2 for items in neighbours.values()):
        return None  # open or pinched (non-manifold) boundary
    unvisited = set(neighbours)
    best: tuple[float, list[int]] | None = None
    while unvisited:
        start = unvisited.pop()
        loop, previous, current = [start], start, neighbours[start][0]
        while current != start:
            loop.append(current)
            unvisited.discard(current)
            following = neighbours[current][0] if neighbours[current][0] != previous else neighbours[current][1]
            previous, current = current, following
            if len(loop) > len(neighbours):
                return None
        xy = vertices[loop, :2]
        area = 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
        if best is None or abs(area) > abs(best[0]):
            best = (area, loop)
    if best is None or len(best[1]) < 3:
        return None
    area, loop = best
    return vertices[loop if area > 0 else loop[::-1]]


def _ring_from_mesh(element: BuildingElement) -> np.ndarray:
    """Footprint ring (wall bottoms, (N,3)) of a building mesh: the boundary of its ground faces.

    Sorting the ground vertices by angle only works for star-shaped outlines; concave facade
    outlines (L, U, courtyard notches) need the real boundary loop, which is used whenever the
    ground faces form one.
    """
    v, f, r = np.asarray(element.params.vertices, float), np.asarray(element.params.triangles, int), np.asarray(element.params.face_roles)
    if np.any(r == 0):
        loop = _boundary_loop(v, f[r == 0])
        if loop is not None:
            return loop
    ids = np.unique(f[r == 0].ravel()) if np.any(r == 0) else np.arange(len(v))
    pts = v[ids]
    c = pts[:, :2].mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    return pts[order]


DXF_SIMPLIFY_M = 0.01  # Douglas-Peucker tolerance of merged roof lines


def _simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker on a 3D polyline (open chain or closed loop whose last point repeats the first)."""
    if len(points) <= 2:
        return points
    start, end = points[0], points[-1]
    chord = end - start
    norm = float(np.linalg.norm(chord))
    if norm < 1e-9:  # closed loop: split at the farthest point
        index = int(np.argmax(np.linalg.norm(points - start, axis=1)))
        if index == 0:
            return points[:1]
        return np.vstack([_simplify(points[: index + 1], tolerance)[:-1], _simplify(points[index:], tolerance)])
    distance = np.linalg.norm(np.cross(points[1:-1] - start, chord / norm), axis=1)
    if len(distance) == 0 or float(distance.max()) <= tolerance:
        return np.vstack([start, end])
    index = int(np.argmax(distance)) + 1
    return np.vstack([_simplify(points[: index + 1], tolerance)[:-1], _simplify(points[index:], tolerance)])


FACET_TOLERANCE_M = 0.04  # roof triangles within this of a facet's plane belong to that facet (seams, slivers)


def _roof_facets(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, areas: np.ndarray, owners: dict, tolerance: float) -> np.ndarray:
    """Facet id per roof triangle: flood fill from the largest triangle over neighbours lying on its plane.

    Per-triangle normals of a fan triangulation are unreliable for slivers, and a welded ridge end warps a roof
    face by a few centimetres; grouping triangles by distance to the seed plane keeps both out of the roof lines.
    """
    neighbours: dict[int, list[int]] = {}
    for faces_at in owners.values():
        if len(faces_at) == 2:
            neighbours.setdefault(faces_at[0], []).append(faces_at[1])
            neighbours.setdefault(faces_at[1], []).append(faces_at[0])
    facet = np.full(len(faces), -1, dtype=int)
    current = 0
    for seed in np.argsort(-areas):
        if facet[seed] >= 0:
            continue
        normal, origin = normals[seed], vertices[faces[seed][0]]
        facet[seed] = current
        stack = [int(seed)]
        while stack:
            face = stack.pop()
            for other in neighbours.get(face, ()):
                if facet[other] >= 0:
                    continue
                if float(np.max(np.abs((vertices[faces[other]] - origin) @ normal))) <= tolerance:
                    facet[other] = current
                    stack.append(other)
        current += 1
    return facet


def roof_line_sets(vertices: np.ndarray, roof_faces: np.ndarray, *, coplanar_deg: float = 2.0, tolerance: float = DXF_SIMPLIFY_M) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Real roof lines of a triangulated roof as `(outline chains, inner chains)`.

    Outline = edges bordering one roof face only (eave and steps to walls); inner = ridges, hips, valleys.

    Roof triangles are grouped into planar facets (:func:`_roof_facets`, `FACET_TOLERANCE_M`); an edge is kept
    when it borders only one roof face (outline) or when it separates two facets whose seed normals differ by
    more than `coplanar_deg`.  Triangle seams inside a facet give nothing.  Edges are chained through vertices of
    degree two and simplified (Douglas-Peucker, `tolerance`).
    """
    vertices = np.asarray(vertices, float)
    faces = np.asarray(roof_faces, int)
    if len(faces) == 0:
        return [], []
    normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / np.where(lengths > 1e-12, lengths, 1.0)[:, None]
    up = normals[:, 2] > 0.05
    if up.any() and (normals[:, 2] < -0.05).any():
        # roof with an overhang slab (samcloud.buildings.overhang): fascia and soffit faces are no roof surface
        faces, normals, lengths = faces[up], normals[up], lengths[up]
    owners: dict[tuple[int, int], list[int]] = {}
    for index, face in enumerate(faces):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            if a != b:
                owners.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(index)
    facet = _roof_facets(vertices, faces, normals, lengths / 2.0, owners, FACET_TOLERANCE_M)
    seed_normal: dict[int, np.ndarray] = {}
    for index in np.argsort(-lengths):
        seed_normal.setdefault(int(facet[index]), normals[index])
    cosine = float(np.cos(np.deg2rad(coplanar_deg)))
    kept: set[tuple[int, int]] = set()
    for edge, faces_at in owners.items():
        if len(faces_at) != 2:
            kept.add(edge)
            continue
        first, second = int(facet[faces_at[0]]), int(facet[faces_at[1]])
        if first != second and float(seed_normal[first] @ seed_normal[second]) < cosine:
            kept.add(edge)
    outline = {edge for edge in kept if len(owners[edge]) == 1}
    return _chains(vertices, outline, tolerance), _chains(vertices, kept - outline, tolerance)


def roof_lines(vertices: np.ndarray, roof_faces: np.ndarray, *, coplanar_deg: float = 2.0, tolerance: float = DXF_SIMPLIFY_M) -> list[np.ndarray]:
    """All real roof lines (outline first, then ridges, hips, valleys and steps)."""
    outline, inner = roof_line_sets(vertices, roof_faces, coplanar_deg=coplanar_deg, tolerance=tolerance)
    return outline + inner


ROOF_SLABS_KEY = "roof_slabs"  # BuildingParams extra: one record per roof face (IfcSlab ROOF under the IfcRoof), see roof_face_groups


def mark_dormer_slabs(slabs: list[dict], vertices: np.ndarray, faces: np.ndarray, dormers: list[dict]) -> int:
    """A roof face whose upward triangles lie mostly (>= 50 % of its plan area) inside a recognised dormer outline
    (``heights["roof_form"]["dormers"]``) is that dormer's roof: ``slab["dormer"]`` = its type (shed / gable), so the IFC
    writes it as its own IfcSlab ROOF "Gaube" under the IfcRoof.  Returns the number of marked faces."""
    import shapely
    from shapely.geometry import Polygon

    outlines = [(Polygon(d["outline"]).buffer(0.3), d.get("type", "dormer")) for d in dormers if len(d.get("outline") or []) >= 3]
    marked = 0
    for slab in slabs if outlines else []:
        tri = np.asarray(vertices, float)[np.asarray(faces, int)[[int(i) for i in slab.get("faces") or []]]]
        if not len(tri):
            continue
        plan = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] / 2.0
        up = plan > 0
        if not up.any():
            continue
        centres = tri[up].mean(axis=1)
        for outline, kind in outlines:
            inside = shapely.contains_xy(outline, centres[:, 0], centres[:, 1])
            if float(plan[up][inside].sum()) >= 0.5 * float(plan[up].sum()):
                slab["dormer"] = kind
                marked += 1
                break
    return marked


def roof_face_groups(vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray, *, coplanar_deg: float = 2.0) -> list[dict]:
    """Roof faces of an LoD2 mesh as planar groups: ``{"faces": [triangle indices], "normal", "area_m2", "slope_deg"}``.

    The upward roof triangles (role 2) are grouped into planar facets (:func:`_roof_facets`); facets whose seed normals
    differ by less than ``coplanar_deg`` and that touch are one face.  Fascia and soffit triangles of an overhang slab
    (role 2, not upward) join the face whose upward triangle lies nearest above them.  Largest face first.
    """
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, int)
    roles = np.asarray(roles)
    roof_index = np.flatnonzero(roles == 2)
    if not len(roof_index):
        return []
    tri = faces[roof_index]
    normals = np.cross(vertices[tri[:, 1]] - vertices[tri[:, 0]], vertices[tri[:, 2]] - vertices[tri[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / np.where(lengths > 1e-12, lengths, 1.0)[:, None]
    up = normals[:, 2] > 0.05
    if not up.any():
        up = np.ones(len(tri), dtype=bool)
    top_local = np.flatnonzero(up)
    top = tri[top_local]
    owners: dict[tuple[int, int], list[int]] = {}
    for index, face in enumerate(top):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            owners.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(index)
    facet = _roof_facets(vertices, top, normals[top_local], lengths[top_local] / 2.0, owners, FACET_TOLERANCE_M)
    facet = _merge_coplanar_facets(vertices, top, normals[top_local], lengths[top_local], facet, coplanar_deg)
    groups: dict[int, list[int]] = {}
    for local, group in zip(top_local, facet, strict=True):
        groups.setdefault(int(group), []).append(int(local))
    rest = np.flatnonzero(~up)
    if len(rest):
        centres = vertices[top].mean(axis=1)
        group_of_top = {int(local): int(group) for local, group in zip(top_local, facet, strict=True)}
        for local in rest:
            centre = vertices[tri[local]].mean(axis=0)
            distance = np.linalg.norm(centres[:, :2] - centre[:2], axis=1) + 0.1 * np.abs(centres[:, 2] - centre[2])
            groups[group_of_top[int(top_local[int(np.argmin(distance))])]].append(int(local))
    result = []
    for members in groups.values():
        members = sorted(members)
        upward = [m for m in members if up[m]]
        area = float(lengths[upward].sum() / 2.0)
        normal = np.average(normals[upward], axis=0, weights=lengths[upward] + 1e-12) if upward else np.array((0.0, 0.0, 1.0))
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
        result.append({"faces": [int(roof_index[m]) for m in members], "normal": [round(float(v), 6) for v in normal],
                       "area_m2": round(area, 3), "slope_deg": round(float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0)))), 2)})
    result.sort(key=lambda item: -item["area_m2"])
    return [{**item, "id": f"roof-face-{number}"} for number, item in enumerate(result, start=1)]


def _merge_coplanar_facets(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, weights: np.ndarray, facet: np.ndarray,
                           coplanar_deg: float) -> np.ndarray:
    """Facets on one plane (normals within ``coplanar_deg``, offsets within ``1.5 * FACET_TOLERANCE_M``) are one roof
    face even when they do not touch (a flat roof split by a superstructure or a seam): one slab instead of several."""
    ids = np.unique(facet)
    if len(ids) < 2:
        return facet
    planes = {}
    for fid in ids:
        members = np.flatnonzero(facet == fid)
        weight = weights[members] + 1e-12
        normal = np.average(normals[members], axis=0, weights=weight)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
        centre = np.average(vertices[faces[members]].mean(axis=1), axis=0, weights=weight)
        planes[int(fid)] = (normal, float(normal @ centre))
    parent = {int(fid): int(fid) for fid in ids}

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    cosine = float(np.cos(np.deg2rad(coplanar_deg)))
    keys = sorted(planes)
    for i, first in enumerate(keys):
        for second in keys[i + 1:]:
            (n1, d1), (n2, d2) = planes[first], planes[second]
            if float(n1 @ n2) >= cosine and abs(d1 - d2) <= 1.5 * FACET_TOLERANCE_M:
                parent[find(second)] = find(first)
    return np.asarray([find(int(fid)) for fid in facet], dtype=int)


def _chains(vertices: np.ndarray, edges: set[tuple[int, int]], tolerance: float) -> list[np.ndarray]:
    """Chain edges through degree-two vertices and simplify; a chain that returns to its start is closed (first == last)."""
    adjacency: dict[int, set[int]] = {}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    used: set[tuple[int, int]] = set()

    def walk(first: int, second: int) -> list[int]:
        chain = [first, second]
        used.add((min(first, second), max(first, second)))
        while len(adjacency[chain[-1]]) == 2 and chain[-1] != chain[0]:
            nxt = next(n for n in adjacency[chain[-1]] if n != chain[-2])
            key = (min(chain[-1], nxt), max(chain[-1], nxt))
            if key in used:
                break
            used.add(key)
            chain.append(nxt)
        return chain

    chains: list[list[int]] = []
    for node in sorted(adjacency):
        if len(adjacency[node]) != 2:
            for other in sorted(adjacency[node]):
                if (min(node, other), max(node, other)) not in used:
                    chains.append(walk(node, other))
    for node in sorted(adjacency):  # pure loops (every vertex has degree two)
        for other in sorted(adjacency[node]):
            if (min(node, other), max(node, other)) not in used:
                chains.append(walk(node, other))
    return [_simplify(vertices[chain], tolerance) for chain in chains if len(chain) >= 2]


def _window_plan_symbol(a: np.ndarray, b: np.ndarray, thickness: float, u0: float, width: float, ring: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Plan symbol of a facade window: rectangle from the facade line `thickness` into the building plus its glass line.

    `a`/`b` is the host facade line (outer wall face).  The inside is the side of the building footprint `ring`
    (left of the line when no ring is known).  Returns `(rectangle corners (4, 2), glass line (2, 2))`.
    """
    direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
    normal = np.array([-direction[1], direction[0]])
    p0, p1 = a + direction * u0, a + direction * (u0 + width)
    if ring is not None and len(ring) >= 3:
        from shapely.geometry import Point, Polygon as _Polygon

        outline = _Polygon(ring[:, :2])
        middle = (p0 + p1) / 2.0
        probe = max(0.05, min(0.5, thickness))
        if outline.is_valid and not outline.covers(Point(*(middle + normal * probe))) and outline.covers(Point(*(middle - normal * probe))):
            normal = -normal
    rectangle = np.vstack([p0, p1, p1 + normal * thickness, p0 + normal * thickness])
    glass = np.vstack([p0 + normal * thickness / 2.0, p1 + normal * thickness / 2.0])
    return rectangle, glass


def to_dxf_entities(elements: Sequence[object], frame: LocalFrame, *, coplanar_deg: float | None = None) -> dict[str, list[dict]]:
    """Return LV95 CAD entities for building envelopes, roof edges and opening plan symbols.

    Windows: one closed rectangle per window on the facade line (wall thickness deep, into the building), layer
    `S-BLDG-WIND`, at the sill height (one entity per window, so DXF count = IFC count); doors: leaf line and swing
    arc on `S-BLDG-DOOR`.
    """
    if coplanar_deg is None:
        from samcloud.drone.contracts import load_drone_config
        coplanar_deg = float(load_drone_config()["buildings"].get("dxf", {}).get("coplanar_deg", 2.0))
    out: dict[str, list[dict]] = {}
    building_axes: dict[str, tuple[np.ndarray, np.ndarray, float, float, str]] = {}
    rings: dict[str, np.ndarray] = {}
    for el in elements:  # opening hosts and outlines first: their order in the element list is irrelevant
        if is_parapet(el):
            continue
        if isinstance(el, WallElement) and el.id.startswith("building-"):
            start, end = np.asarray(el.params.start, float), np.asarray(el.params.end, float)
            shift = float((el.evidence or {}).get("facade_offset_m") or 0.0)
            if shift and (el.evidence or {}).get("outward") is not None:  # The symbol starts on the visible facade line
                outward = np.asarray(el.evidence["outward"], float)[:2]
                start, end = start + outward * shift, end + outward * shift
            building_axes[el.id] = (start, end, float(el.params.thickness), float(el.params.base_offset), str(el.building_id))
        elif isinstance(el, BuildingElement):
            try:
                rings[el.id] = _ring_from_mesh(el)
            except Exception:  # noqa: BLE001 - a ring-less mesh only loses the inside test of its window symbols
                pass
    for el in elements:
        if isinstance(el, BuildingElement):
            local_ring = rings[el.id] if el.id in rings else _ring_from_mesh(el)
            local_ring = drop_plan_collinear(local_ring)  # One straight segment per facade, no extra DXF vertices
            ring = frame.to_lv95(local_ring)
            outline = {"type": "lwpolyline", "points": ring.tolist(), "closed": True, "elevation": float(np.min(ring[:, 2]))}
            bulges = outline_bulges(local_ring, _params_extra(el, OUTLINE_ARCS_KEY))
            if bulges is not None:  # Evidenced round corners / curved facades as true DXF arcs
                points, values = bulges
                ring = frame.to_lv95(points)
                outline = {**outline, "points": ring.tolist(), "bulges": values}
            out.setdefault(LAYER_BUILDING, []).append(tag(outline, el.id, "IfcBuilding"))
            v, f, r = np.asarray(el.params.vertices, float), np.asarray(el.params.triangles, int), np.asarray(el.params.face_roles)
            outline, inner = roof_line_sets(v, f[r == 2], coplanar_deg=coplanar_deg)
            roof = roof_id(el.id)
            for chain in inner:  # ridges, hips, valleys: nothing is drawn twice
                out.setdefault(LAYER_ROOF, []).append(tag({"type": "polyline3d", "points": frame.to_lv95(chain).tolist(), "closed": False}, roof, "IfcRoof"))
            for chain in outline:  # Dachkanten: the roof boundary, closed where it loops
                closed = len(chain) > 3 and bool(np.allclose(chain[0], chain[-1]))
                chain = _drop_collinear_chain(chain, closed)
                out.setdefault(LAYER_ROOF_EDGE, []).append(tag({"type": "polyline3d", "points": frame.to_lv95(chain[:-1] if closed else chain).tolist(), "closed": closed},
                                                               roof, "IfcRoof"))
            for fill in _params_extra(el, "roof_fills"):  # close_roof: the closed part of the roof, outline at its top
                ring_xy = np.asarray(fill.get("outline") or [], float)
                if len(ring_xy) >= 3:
                    points = frame.to_lv95(np.column_stack([ring_xy[:, :2], np.full(len(ring_xy), float(fill["top_z"]))]))
                    out.setdefault(LAYER_ROOF_EDGE, []).append(tag({"type": "polyline3d", "points": points.tolist(), "closed": True},
                                                                   str(fill["id"]), "IfcSlab"))
            for canopy in getattr(el.params, CANOPY_KEY, None) or ():  # overhead: dashed outline at the canopy top
                plan = canopy_plan_entity(canopy, frame)
                if plan is not None:
                    out.setdefault(LAYER_CANOPY, []).append(tag(plan, str(canopy["id"]), "IfcSlab"))
        elif isinstance(el, BeamElement):
            out.setdefault(LAYER_BEAM, []).append(tag_element(beam_plan_entity(el, frame), el, "IfcBeam"))
        elif is_parapet(el):
            out.setdefault(LAYER_PARAPET, []).append(tag_element(parapet_plan_entity(el, frame), el, "IfcWall"))
        elif is_chimney(el):
            out.setdefault(LAYER_CHIMNEY, []).append(tag_element(chimney_plan_entity(el, frame), el, "IfcChimney"))
        elif is_skylight(el):
            out.setdefault(LAYER_SKYLIGHT, []).append(tag_element(skylight_plan_entity(el, frame), el, "IfcWindow"))
        elif isinstance(el, ColumnElement) and el.building_id is not None and str(el.building_id).startswith("building-"):
            out.setdefault(LAYER_COLUMN, []).append(tag_element(column_plan_entity(el, frame), el, "IfcColumn"))
        elif isinstance(el, OpeningElement):
            axis = building_axes.get(el.params.host_wall_id)
            if axis is None:
                continue
            a, b, thickness, base, building_id = axis
            direction = b - a
            length = float(np.linalg.norm(direction))
            if length <= 1e-9:
                continue
            direction /= length
            z = base + float(el.params.sill_height)
            start_u = float(el.params.position_along_axis) - float(el.params.width) / 2.0  # position_along_axis is the opening centre
            filling = next((x for x in elements if getattr(getattr(x, "params", None), "opening_id", None) == el.id), None)
            if isinstance(filling, WindowElement):
                rectangle, _glass = _window_plan_symbol(a, b, thickness, start_u, float(el.params.width), rings.get(building_id))
                out.setdefault(LAYER_WINDOW, []).append(tag_element(
                    {"type": "lwpolyline", "points": frame.to_lv95(np.column_stack([rectangle, np.full(4, z)])).tolist(),
                     "closed": True, "elevation": float(frame.to_lv95(np.array([[*rectangle[0], z]]))[0, 2])}, filling, "IfcWindow", members=[el.id]))
            elif isinstance(filling, DoorElement):
                p0 = a + direction * start_u
                p1 = a + direction * (start_u + el.params.width)
                centre = frame.to_lv95(np.array([p0[0], p0[1], z])).tolist()
                end = frame.to_lv95(np.array([p1[0], p1[1], z])).tolist()
                out.setdefault(LAYER_DOOR, []).append(tag_element({"type": "line", "start": centre, "end": end}, filling, "IfcDoor", members=[el.id]))
                out.setdefault(LAYER_DOOR, []).append(tag_element({"type": "arc", "center": centre, "radius": el.params.width, "start_angle": math.degrees(math.atan2(direction[1], direction[0])) - 90, "end_angle": math.degrees(math.atan2(direction[1], direction[0]))},
                                                                  filling, "IfcDoor", members=[el.id]))
    return out


def _rectangle(centre: np.ndarray, direction: np.ndarray, length: float, width: float) -> np.ndarray:
    """Corners (4, 2) of a rectangle around ``centre``: ``length`` along ``direction``, ``width`` across."""
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    across = np.array([-direction[1], direction[0]])
    half_l, half_w = direction * length / 2.0, across * width / 2.0
    return np.vstack([centre - half_l - half_w, centre + half_l - half_w, centre + half_l + half_w, centre - half_l + half_w])


def beam_plan_entity(beam: BeamElement, frame: LocalFrame) -> dict:
    """Closed plan rectangle of a beam (axis length x width) at the beam top (LV95)."""
    p = beam.params
    start, end = np.asarray(p.start, float), np.asarray(p.end, float)
    corners = _rectangle((start + end) / 2.0, end - start, float(np.linalg.norm(end - start)), float(p.width))
    top = float(p.bottom_z) + float(p.depth)
    points = frame.to_lv95(np.column_stack([corners, np.full(4, top)]))
    return {"type": "lwpolyline", "points": points.tolist(), "closed": True, "elevation": float(points[0, 2])}


def column_plan_entity(column: ColumnElement, frame: LocalFrame) -> dict:
    """Closed plan rectangle (square) of a canopy support at its base (LV95)."""
    p = column.params
    angle = math.radians(float(p.rotation or 0.0))
    corners = _rectangle(np.asarray(p.center, float), np.array([math.cos(angle), math.sin(angle)]), float(p.width), float(p.depth or p.width))
    points = frame.to_lv95(np.column_stack([corners, np.full(4, float(p.base_z))]))
    return {"type": "lwpolyline", "points": points.tolist(), "closed": True, "elevation": float(points[0, 2])}


def chimney_plan_entity(chimney: ColumnElement, frame: LocalFrame) -> dict:
    """Plan outline of a chimney at its top (LV95): a closed rectangle, a circle for a round pipe."""
    p = chimney.params
    top = float(p.base_z) + float(p.height)
    if p.profile == "circle":
        centre = frame.to_lv95(np.array([[float(p.center[0]), float(p.center[1]), top]]))[0]
        return {"type": "circle", "center": centre.tolist(), "radius": float(p.width) / 2.0}
    angle = math.radians(float(p.rotation or 0.0))
    corners = _rectangle(np.asarray(p.center, float), np.array([math.cos(angle), math.sin(angle)]), float(p.width), float(p.depth or p.width))
    points = frame.to_lv95(np.column_stack([corners, np.full(4, top)]))
    return {"type": "lwpolyline", "points": points.tolist(), "closed": True, "elevation": float(points[0, 2])}


def skylight_plan_entity(window: ColumnElement, frame: LocalFrame) -> dict:
    """Plan outline of a roof window (LV95): the closed rectangle at its centre height."""
    p = window.params
    angle = math.radians(float(p.rotation or 0.0))
    corners = _rectangle(np.asarray(p.center, float), np.array([math.cos(angle), math.sin(angle)]), float(p.width), float(p.depth or p.width))
    points = frame.to_lv95(np.column_stack([corners, np.full(4, float(p.base_z))]))
    return {"type": "lwpolyline", "points": points.tolist(), "closed": True, "elevation": float(points[0, 2])}


def canopy_plan_entity(canopy: dict, frame: LocalFrame) -> dict | None:
    """Closed outline of a canopy at its median top height (LV95; the layer is dashed: overhead)."""
    ring = np.asarray(canopy.get("outline") or [], dtype=float)
    if len(ring) < 3:
        return None
    points = frame.to_lv95(np.column_stack([ring[:, :2], np.full(len(ring), float(canopy.get("top_z", 0.0)))]))
    return {"type": "lwpolyline", "points": points.tolist(), "closed": True, "elevation": float(points[0, 2])}


def category_counts(elements: Sequence[object]) -> dict[str, int]:
    return {"building": sum(isinstance(x, BuildingElement) for x in elements), "window": sum(isinstance(x, WindowElement) for x in elements), "door": sum(isinstance(x, DoorElement) for x in elements)}


def roof_part_counts(elements: Sequence[object]) -> dict[str, int]:
    """Beams, canopies, canopy candidates and canopy columns of the building elements (report / QA numbers)."""
    buildings = [x for x in elements if isinstance(x, BuildingElement)]
    return {"beam": sum(isinstance(x, BeamElement) for x in elements),
            "canopy": sum(len(getattr(b.params, CANOPY_KEY, None) or ()) for b in buildings),
            "canopy_candidate": sum(len(getattr(b.params, CANOPY_CANDIDATES_KEY, None) or ()) for b in buildings),
            "column": sum(isinstance(x, ColumnElement) and not is_chimney(x) and not is_skylight(x) and str(x.building_id or "").startswith("building-")
                          for x in elements),
            "chimney": sum(is_chimney(x) for x in elements), "roof_window": sum(is_skylight(x) for x in elements)}


# ------------------------------------------------------------------------------------------------ doors on the ground

DOOR_SEAT_EMBED_M = 0.02   # the wall bottoms end this far below the terrain (buildings.base.embed_m): the ground is this higher
DOOR_SEAT_MAX_M = 0.60     # a door further than this above / below the local wall bottom is left alone (upper-floor door)
DOOR_SEAT_RADIUS_M = 2.5   # wall-bottom vertices this close (plan) to the door describe the ground at the facade


def _bottom_edge_height(points: np.ndarray, faces: np.ndarray, centre: np.ndarray, across_max: float = 0.6) -> float | None:
    """Height of the wall mesh's bottom edge right at ``centre``: the boundary edges of the wall triangles whose two ends
    are the lowest points of their vertical vertex column, interpolated at the projection of ``centre`` (the facade edge
    closest across).  None when no bottom edge passes the point."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    tri = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if not len(pts) or not len(tri):
        return None
    keys = np.round(pts / 0.001).astype(np.int64)
    _u, weld = np.unique(keys, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    welded = np.zeros((weld.max() + 1, 3))
    welded[weld] = pts
    tri = weld[tri]
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique_edges[counts == 1]
    if not len(boundary):
        return None
    column = np.round(welded[:, :2] / 0.02).astype(np.int64)
    _c, column_index = np.unique(column, axis=0, return_inverse=True)
    column_index = column_index.reshape(-1)
    lows = np.full(column_index.max() + 1, np.inf)
    np.minimum.at(lows, column_index, welded[:, 2])
    is_low = welded[:, 2] <= lows[column_index] + 0.01
    boundary = boundary[is_low[boundary[:, 0]] & is_low[boundary[:, 1]]]
    best = None
    c = np.asarray(centre, dtype=float)[:2]
    for i, j in boundary:
        a, b = welded[i], welded[j]
        d = b[:2] - a[:2]
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            continue
        t = float((c - a[:2]) @ d) / (length * length)
        if t < -0.02 or t > 1.02:
            continue
        t = min(max(t, 0.0), 1.0)
        foot = a[:2] + t * d
        across = float(np.linalg.norm(c - foot))
        if across > across_max:
            continue
        z = float(a[2] + t * (b[2] - a[2]))
        if best is None or across < best[0] - 1e-6:
            best = (across, z)
    return None if best is None else best[1]


def local_wall_bottom(points: np.ndarray, centre, direction=None, radius: float = DOOR_SEAT_RADIUS_M,
                      faces: np.ndarray | None = None) -> float | None:
    """Height of a terrain-following wall bottom at ``centre`` (plan point) from the wall mesh ``points`` (N, 3).

    The wall bottoms follow the terrain at the outline vertices (``buildings.base``), so the bottom at a door is the
    bottom edge of the wall triangles at the point when ``faces`` are given, else the lowest point of each vertical vertex
    column near it, interpolated along the facade ``direction`` between the nearest column on either side (without a direction: the nearest columns, inverse-distance weighted).  The same rule is used to
    seat the doors (:func:`seat_doors`) and by the CAD QA (``qa_cad`` rule 12_openings), so both agree.  None when no wall
    vertex lies within ``2 * radius``."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    c = np.asarray(centre, dtype=float)[:2]
    if not len(pts):
        return None
    if faces is not None:  # the bottom edge of the wall triangles at the point (long facade edges have no vertex near it)
        edge = _bottom_edge_height(pts, faces, c)
        if edge is not None:
            return edge
    distance = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    for reach in (radius, 2.0 * radius):
        near = pts[distance <= reach]
        if len(near):
            break
    else:
        return None
    keys = np.round(near[:, :2] / 0.02).astype(np.int64)
    _unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    lows = np.full(inverse.max() + 1, np.inf)
    np.minimum.at(lows, inverse, near[:, 2])
    xy = np.zeros((len(lows), 2))
    xy[inverse] = near[:, :2]
    rel = xy - c
    if direction is not None and float(np.linalg.norm(np.asarray(direction, float)[:2])) > 1e-9:
        u = np.asarray(direction, dtype=float)[:2]
        u = u / float(np.linalg.norm(u))
        across = np.abs(rel @ np.array((-u[1], u[0])))
        on_line = across <= 0.6  # columns of this facade only (a set-back upper facade is not the ground)
        if on_line.any():
            lows, xy, rel = lows[on_line], xy[on_line], rel[on_line]
        t = rel @ u
        left, right = np.flatnonzero(t <= 1e-6), np.flatnonzero(t >= -1e-6)
        if len(left) and len(right):
            i = left[int(np.argmax(t[left]))]
            j = right[int(np.argmin(t[right]))]
            if i == j or abs(t[j] - t[i]) < 1e-6:
                return float(lows[i])
            w = (0.0 - t[i]) / (t[j] - t[i])
            return float(lows[i] + w * (lows[j] - lows[i]))
    d = np.hypot(rel[:, 0], rel[:, 1])
    order = np.argsort(d)[:2]
    if len(order) == 1 or d[order[0]] < 1e-6:
        return float(lows[order[0]])
    weights = 1.0 / d[order]
    return float(np.sum(lows[order] * weights) / np.sum(weights))


def _wall_mesh(building: BuildingElement) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, wall triangles) of a building mesh (every triangle when it has no wall role)."""
    v = np.asarray(building.params.vertices, dtype=float)
    f = np.asarray(building.params.triangles, dtype=int).reshape(-1, 3)
    roles = np.asarray(building.params.face_roles or [1] * len(f))
    walls = f[roles == 1] if np.any(roles == 1) else f
    return v, walls


def door_seat_updates(elements: Iterable, *, embed: float = DOOR_SEAT_EMBED_M, max_shift: float = DOOR_SEAT_MAX_M,
                      building_ids: set[str] | None = None) -> list[tuple[OpeningElement, OpeningParams, WallElement | None, WallParams | None, float]]:
    """``[(opening, new opening params, host, new host params or None, shift m)]`` that put every door bottom on the
    ground at its facade: the local wall bottom (:func:`local_wall_bottom`) plus ``embed`` (doors stood 23 cm
    above the ground).  The door head stays where it was measured; the host wall is never changed (its other openings
    keep their heights), so a door goes down to the host bottom at most.  Doors further than ``max_shift`` from the ground and doors of other buildings than
    ``building_ids`` (when given) are left alone.  Pure: the elements are not changed."""
    items = list(elements or ())
    by_id = {getattr(e, "id", None): e for e in items}
    buildings = {e.id: e for e in items if isinstance(e, BuildingElement)}
    wall_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    out = []
    for door in items:
        if not isinstance(door, DoorElement):
            continue
        opening = by_id.get(door.params.opening_id)
        if not isinstance(opening, OpeningElement):
            continue
        host = by_id.get(opening.params.host_wall_id)
        if not isinstance(host, WallElement):
            continue
        building_id = host.building_id or door.building_id
        if building_ids is not None and building_id not in building_ids:
            continue
        building = buildings.get(building_id)
        if building is None:
            continue
        if building_id not in wall_meshes:
            wall_meshes[building_id] = _wall_mesh(building)
        a, b = np.asarray(host.params.start, float)[:2], np.asarray(host.params.end, float)[:2]
        length = float(np.linalg.norm(b - a))
        if length <= 1e-9:
            continue
        u = (b - a) / length
        centre = a + u * float(opening.params.position_along_axis)
        vertices, walls = wall_meshes[building_id]
        bottom_wall = local_wall_bottom(vertices[np.unique(walls.ravel())] if len(walls) else vertices, centre, u,
                                        faces=None) if not len(walls) else local_wall_bottom(vertices, centre, u, faces=walls)
        if bottom_wall is None or not math.isfinite(bottom_wall):
            continue
        ground = bottom_wall + float(embed)
        base = float(host.params.base_offset)
        bottom = base + float(opening.params.sill_height)
        top = bottom + float(opening.params.height)
        shift = ground - bottom
        if abs(shift) < 0.005 or abs(shift) > float(max_shift) or ground >= top - 0.5:
            continue
        if ground < base:  # the host (and its other openings) stays: the door goes down to the host bottom at most
            if base - ground > 0.10:
                continue
            ground = base
            shift = ground - bottom
            if abs(shift) < 0.005:
                continue
        new_opening = opening.params.model_copy(update={"sill_height": max(0.0, ground - base), "height": top - ground})
        out.append((opening, new_opening, host, None, shift))
    return out


def seat_doors(elements: Iterable, *, embed: float = DOOR_SEAT_EMBED_M, max_shift: float = DOOR_SEAT_MAX_M) -> dict:
    """Put every door bottom on the ground at its facade, IN PLACE on the given elements (scene assembly: the DXF and
    the IFC are drawn from the same element objects).  Returns ``{"doors": n, "max_shift_m": m}``."""
    updates = door_seat_updates(elements, embed=embed, max_shift=max_shift)
    for opening, params, host, host_params, _shift in updates:
        opening.params = params
        if host is not None and host_params is not None:
            host.params = host_params
    return {"doors": len(updates), "max_shift_m": round(max((abs(u[4]) for u in updates), default=0.0), 3)}


# --------------------------------------------------------------------------------------- windows in the facade plane

WINDOW_VISIBLE_TOL_M = 0.30   # a frame at most this far behind the first facade surface a ray from outside hits is visible
WINDOW_FRONT_TOL_M = 0.05     # a frame further than this IN FRONT of the facade surface stands out of the wall
WINDOW_MAX_MOVE_M = 2.5       # a surface further than this in front of the frame is another wall (an annex), not its facade
RAY_START_M = 4.0


def _ray_hits(origin: np.ndarray, direction: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Distances along a ray to every triangle it hits (Moeller-Trumbore, both sides)."""
    if not len(tri):
        return np.zeros(0)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    s = origin - tri[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
    return t[hit]


def _opening_rows(items: list) -> list[dict]:
    """Every window / door with its opening, host, plan centre, outward normal and mid height."""
    by_id = {getattr(e, "id", None): e for e in items}
    rows = []
    for filling in items:
        if not isinstance(filling, (WindowElement, DoorElement)):
            continue
        opening = by_id.get(filling.params.opening_id)
        host = by_id.get(opening.params.host_wall_id) if isinstance(opening, OpeningElement) else None
        if not isinstance(host, WallElement):
            continue
        a, b = np.asarray(host.params.start, float)[:2], np.asarray(host.params.end, float)[:2]
        length = float(np.linalg.norm(b - a))
        if length <= 1e-9:
            continue
        u = (b - a) / length
        outward = (host.evidence or {}).get("outward")
        n = np.asarray(outward, float)[:2] if outward is not None else np.array((u[1], -u[0]))
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        bottom = float(host.params.base_offset) + float(opening.params.sill_height)
        rows.append({"filling": filling, "opening": opening, "host": host, "building_id": host.building_id or filling.building_id,
                     "centre": a + u * float(opening.params.position_along_axis), "normal": n,
                     "z": bottom + float(opening.params.height) / 2.0})
    return rows


def _facade_gaps(items: list) -> list[tuple[dict, float | None]]:
    """``[(row, gap)]``: how far the frame lies behind (+) / in front of (-) the first building surface a horizontal ray
    from outside hits at the opening centre (None: the ray hits no surface of the building within reach)."""
    walls: dict[str, np.ndarray] = {}
    for building in (e for e in items if isinstance(e, BuildingElement)):
        v = np.asarray(building.params.vertices, dtype=float)
        f = np.asarray(building.params.triangles, dtype=int).reshape(-1, 3)
        walls[building.id] = v[f] if len(f) else np.zeros((0, 3, 3))
    out = []
    for row in _opening_rows(items):
        tri = walls.get(row["building_id"])
        if tri is None:
            out.append((row, None))
            continue
        origin = np.array((*(row["centre"] + row["normal"] * RAY_START_M), row["z"]))
        direction = np.array((-row["normal"][0], -row["normal"][1], 0.0))
        hits = _ray_hits(origin, direction, tri)
        hits = hits[hits <= RAY_START_M + 1.0]
        out.append((row, None if not len(hits) else RAY_START_M - float(hits.min())))
    return out


def window_visibility(elements: Iterable) -> dict:
    """Share of the windows (and doors) visible from outside: a ray from outside at the opening centre meets the
    frame no further than ``WINDOW_VISIBLE_TOL_M`` behind the first building surface.  ``{"openings", "visible", "share",
    "hidden": [ids], "deepest_m"}``."""
    rows = _facade_gaps(list(elements or ()))
    hidden = [row["filling"].id for row, gap in rows if gap is not None and gap > WINDOW_VISIBLE_TOL_M]
    gaps = [gap for _row, gap in rows if gap is not None]
    total = len(rows)
    return {"openings": total, "visible": total - len(hidden), "share": round((total - len(hidden)) / total, 4) if total else 1.0,
            "hidden": hidden, "deepest_m": round(max(gaps), 3) if gaps else 0.0}


def place_openings_in_facade(elements: Iterable, *, reveal: float = FRAME_REVEAL_M) -> dict:
    """Window / door frames hidden behind the visible facade (or sticking out in front of it) are put ``reveal``
    behind the first building surface a ray from outside hits.  A host whose openings all lie off by about the same
    amount moves along its normal IN PLACE; openings off a host whose other openings are right get a new host of their own
    (shifted copy, id ``<host>-f<n>``).  Real walls (not ``host_only``) and surfaces further than ``WINDOW_MAX_MOVE_M`` in
    front (another wall) are left alone.  Returns ``{"hosts": moved, "new_hosts": [(new host, original host)], "moved_m"}``
    -- the caller adds the new hosts next to the originals (scene assembly: DXF and IFC see the same objects)."""
    items = list(elements or ())
    per_host: dict[str, list[tuple[dict, float]]] = {}
    for row, gap in _facade_gaps(items):
        if gap is not None:
            per_host.setdefault(row["host"].id, []).append((row, gap))
    moved, new_hosts = [], []
    for host_id, rows in per_host.items():
        host = rows[0][0]["host"]
        if not (host.evidence or {}).get("host_only"):
            continue  # a real wall is not moved
        off = [(row, gap) for row, gap in rows if not (-WINDOW_FRONT_TOL_M <= gap <= WINDOW_VISIBLE_TOL_M) and gap <= WINDOW_MAX_MOVE_M]
        if not off:
            continue
        n = rows[0][0]["normal"]
        a, b = np.asarray(host.params.start, float)[:2], np.asarray(host.params.end, float)[:2]
        groups: list[list[tuple[dict, float]]] = []
        for row, gap in sorted(off, key=lambda item: item[1]):
            if groups and gap - groups[-1][0][1] <= WINDOW_VISIBLE_TOL_M:
                groups[-1].append((row, gap))
            else:
                groups.append([(row, gap)])
        whole = len(groups) == 1 and len(groups[0]) == len(rows)
        for number, group in enumerate(groups, start=1):
            shift = float(np.median([gap for _row, gap in group])) - float(reveal)  # positive: outward
            params = host.params.model_copy(update={"start": tuple(float(v) for v in a + n * shift), "end": tuple(float(v) for v in b + n * shift)})
            evidence = {**(host.evidence or {}), "facade_offset_m": float(reveal), "outward": [float(n[0]), float(n[1])],
                        "moved_to_facade_m": round(shift, 3)}
            if whole:
                host.params, host.evidence = params, evidence
            else:
                new = host.model_copy(update={"id": f"{host.id}-f{number}", "params": params, "evidence": evidence})
                for row, _gap in group:
                    row["opening"].params = row["opening"].params.model_copy(update={"host_wall_id": new.id})
                new_hosts.append((new, host))
            moved.append(abs(shift))
    return {"hosts": len(moved), "new_hosts": new_hosts, "moved_m": round(max(moved), 3) if moved else 0.0}


# ------------------------------------------------------------------------------------- no edges where there are none

EXTRA_EDGE_DEG = 2.0       # A vertex turning less than this between two segments is no real edge
EXTRA_EDGE_OFFSET_M = 0.05  # ... when it lies this close to the line through its neighbours


def _turns(xy: np.ndarray, closed: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(turn angle deg, distance to the neighbours' chord) per vertex of a plan polyline (open ends: 180 / inf)."""
    n = len(xy)
    turn, offset = np.full(n, 180.0), np.full(n, np.inf)
    for i in range(n):
        if not closed and i in (0, n - 1):
            continue
        a, b, c = xy[i - 1], xy[i], xy[(i + 1) % n]
        u, w = b - a, c - b
        lu, lw = float(np.linalg.norm(u)), float(np.linalg.norm(w))
        if lu < 1e-9 or lw < 1e-9:
            turn[i], offset[i] = 0.0, 0.0
            continue
        cos = float(np.clip(u @ w / (lu * lw), -1.0, 1.0))
        turn[i] = math.degrees(math.acos(cos))
        chord = c - a
        lc = float(np.linalg.norm(chord))
        offset[i] = abs(float(chord[0] * (b - a)[1] - chord[1] * (b - a)[0])) / lc if lc > 1e-9 else 0.0
    return turn, offset


def extra_edge_count(points, closed: bool = True, angle_deg: float = EXTRA_EDGE_DEG, offset_m: float = EXTRA_EDGE_OFFSET_M) -> int:
    """``facade_extra_edges``: vertices of an outline / edge line that turn less than ``angle_deg`` (nearly
    collinear, within ``offset_m`` of the chord): edges a viewer shows where the facade is one straight surface."""
    xy = np.asarray(points, dtype=float)[:, :2]
    if len(xy) < 3:
        return 0
    turn, offset = _turns(xy, closed)
    return int(np.sum((turn < angle_deg) & (offset <= offset_m)))


def drop_plan_collinear(points, closed: bool = True, angle_deg: float = EXTRA_EDGE_DEG, offset_m: float = EXTRA_EDGE_OFFSET_M) -> np.ndarray:
    """``points`` (N, k) without the vertices that are no edge in plan (:func:`extra_edge_count`), removed one by one
    (the least turning first) so a long straight facade becomes one segment."""
    pts = np.asarray(points, dtype=float)
    while len(pts) > (3 if closed else 2):
        turn, offset = _turns(pts[:, :2], closed)
        candidates = np.flatnonzero((turn < angle_deg) & (offset <= offset_m))
        if not len(candidates):
            break
        pts = np.delete(pts, candidates[int(np.argmin(turn[candidates]))], axis=0)
    return pts


def _drop_collinear_chain(chain: np.ndarray, closed: bool) -> np.ndarray:
    """A 3D roof edge chain without nearly collinear vertices (plan turn < ``EXTRA_EDGE_DEG`` and level within 2 cm)."""
    pts = np.asarray(chain, dtype=float)
    body = pts[:-1] if closed else pts
    if len(body) < 3:
        return pts
    keep = drop_plan_collinear(body, closed)
    # a vertex where the edge changes height is kept (a slope change is a real edge)
    kept_rows = {tuple(np.round(p, 6)) for p in keep}
    out = []
    for i, p in enumerate(body):
        if tuple(np.round(p, 6)) in kept_rows:
            out.append(p)
            continue
        prev, nxt = body[i - 1], body[(i + 1) % len(body)]
        d1, d2 = float(np.linalg.norm(p[:2] - prev[:2])), float(np.linalg.norm(nxt[:2] - p[:2]))
        z_line = prev[2] + (nxt[2] - prev[2]) * (d1 / max(d1 + d2, 1e-9))
        if abs(p[2] - z_line) > 0.02:
            out.append(p)
    out = np.asarray(out)
    return np.vstack([out, out[:1]]) if closed else out


WINDOW_MIN_SILL_M = 0.40   # openings.window_min_sill_m: a window starts at least this far above the ground at its facade


def lift_windows_above_ground(elements: Iterable, *, min_sill: float = WINDOW_MIN_SILL_M, embed: float = DOOR_SEAT_EMBED_M) -> dict:
    """A window whose bottom lies below ``min_sill`` above the ground at its facade (the local wall bottom +
    ``embed``, the rule of :func:`seat_doors`) starts at that height; its head stays.  Windows that would become lower
    than 0.5 m are left alone.  IN PLACE (scene assembly).  Returns ``{"windows": n}``."""
    items = list(elements or ())
    buildings = {e.id: e for e in items if isinstance(e, BuildingElement)}
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    lifted = 0
    for row in _opening_rows(items):
        if not isinstance(row["filling"], WindowElement):
            continue
        building = buildings.get(row["building_id"])
        if building is None:
            continue
        if building.id not in meshes:
            meshes[building.id] = _wall_mesh(building)
        vertices, walls = meshes[building.id]
        host, opening = row["host"], row["opening"]
        a, b = np.asarray(host.params.start, float)[:2], np.asarray(host.params.end, float)[:2]
        u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
        wall_bottom = local_wall_bottom(vertices, row["centre"], u, faces=walls if len(walls) else None)
        if wall_bottom is None:
            continue
        floor = wall_bottom + float(embed) + float(min_sill)
        base = float(host.params.base_offset)
        bottom = base + float(opening.params.sill_height)
        top = bottom + float(opening.params.height)
        if bottom >= floor - 0.005 or top - floor < 0.5 or floor < base:
            continue
        opening.params = opening.params.model_copy(update={"sill_height": floor - base, "height": top - floor})
        lifted += 1
    return {"windows": lifted}


def rectangular_outline_vertices(vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray) -> np.ndarray | None:
    """The mesh vertices with the building outline squared, when the outline IS a rectangle within the tolerance
    (:func:`samcloud.buildings.outline_clean.rectangle_of`: area IoU >= 0.97, local deviations only, no evidenced arc):
    the outline vertex nearest to each rectangle corner moves onto the corner, every other outline vertex onto the nearest
    rectangle edge (at every height: walls, roof edge and parapet foot move together, the mesh topology stays).  None when
    the outline is no rectangle, already is one, or the squared mesh would change the footprint by more than 3 %."""
    from shapely.geometry import Polygon

    from samcloud.buildings.outline_clean import rectangle_of

    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int).reshape(-1, 3)
    r = np.asarray(roles)
    if not len(f) or not np.any(r == 0):
        return None
    loop = _boundary_loop(v, f[r == 0])
    if loop is None or len(loop) < 5:
        return None
    ring = drop_plan_collinear(loop)
    if len(ring) <= 4:
        return None
    outline = Polygon(loop[:, :2]).buffer(0)
    if outline.geom_type != "Polygon":
        return None
    rect = rectangle_of(outline)
    if rect is None:
        return None
    corners = np.asarray(rect.exterior.coords, dtype=float)[:-1, :2]
    plan = loop[:, :2]
    if Polygon(plan).exterior.is_ccw != Polygon(corners).exterior.is_ccw:
        corners = corners[::-1]
    anchors = [int(np.argmin(np.linalg.norm(plan - corner, axis=1))) for corner in corners]
    if len(set(anchors)) < 4 or max(float(np.linalg.norm(plan[i] - c)) for i, c in zip(anchors, corners)) > 1.5:
        return None
    order = np.argsort(anchors)  # the corners in loop order: the vertices between two corners go onto that edge
    if any(((list(order).index(k) + 1) % 4) != list(order).index((k + 1) % 4) for k in range(4)):
        return None  # the loop does not run round the rectangle in the same order
    target = plan.copy()
    n = len(plan)
    for k in range(4):
        i0, i1 = anchors[k], anchors[(k + 1) % 4]
        a, b = corners[k], corners[(k + 1) % 4]
        d = b - a
        idx = i0
        while True:
            t = float(np.clip((plan[idx] - a) @ d / max(float(d @ d), 1e-12), 0.0, 1.0))
            target[idx] = a + t * d
            if idx == i1:
                break
            idx = (idx + 1) % n
        target[i0], target[i1] = a, b
    if float(np.max(np.linalg.norm(target - plan, axis=1))) > 1.5:
        return None
    out = v.copy()
    keys = {tuple(np.round(p, 3)): t for p, t in zip(plan, target)}
    for j in range(len(out)):
        moved = keys.get(tuple(np.round(out[j, :2], 3)))
        if moved is not None:
            out[j, :2] = moved
    squared = Polygon(target).buffer(0)
    if squared.is_empty or abs(squared.area - outline.area) > 0.03 * outline.area:
        return None
    for faces_of_role in (f[r == 0], f[r == 2]):  # no triangle may flip (the plan triangulation stays valid)
        if not len(faces_of_role):
            continue
        def signed(points: np.ndarray) -> np.ndarray:
            a, b, c = points[faces_of_role[:, 0], :2], points[faces_of_role[:, 1], :2], points[faces_of_role[:, 2], :2]
            return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        before, after = signed(v), signed(out)
        flipped = (np.abs(before) > 1e-6) & (np.sign(before) != np.sign(after)) & (np.abs(after) > 1e-6)
        if np.any(np.abs(after[flipped]) > 0.02):  # only slivers below 0.01 m2 may turn over (they become degenerate)
            return None
    return out


def _flipped(v: np.ndarray, out: np.ndarray, faces: np.ndarray, roles: np.ndarray) -> bool:
    """True when a ground or roof triangle of more than 0.01 m2 turns over in plan between ``v`` and ``out``."""
    for chosen in (faces[roles == 0], faces[roles == 2]):
        if not len(chosen):
            continue

        def signed(points: np.ndarray) -> np.ndarray:
            a, b, c = points[chosen[:, 0], :2], points[chosen[:, 1], :2], points[chosen[:, 2], :2]
            return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])

        before, after = signed(v), signed(out)
        flipped = (np.abs(before) > 1e-6) & (np.sign(before) != np.sign(after)) & (np.abs(after) > 1e-6)
        if np.any(np.abs(after[flipped]) > 0.02):
            return True
    return False


def sharpen_outline_corners(vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray, arcs=()) -> np.ndarray | None:
    """The mesh vertices with every corner chain / bevel of the building outline (the rules of the
    ``corners_sharp`` check, :func:`samcloud.buildings.outline_clean.find_corner_chains`) made sharp: the chain vertices
    move onto the intersection of the two long facade lines around it (the first one onto the corner, the others onto
    the nearer line), at every height.  Evidenced arcs (``arcs``) stay; a corner further than 1.5 m from its chain or a
    plan triangle that would turn over cancels that corner.  None when nothing changes."""
    from samcloud.buildings.outline_clean import _intersect, _line_through, chain_points, find_corner_chains, point_on_arcs

    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int).reshape(-1, 3)
    r = np.asarray(roles)
    if not len(f) or not np.any(r == 0):
        return None
    loop = _boundary_loop(v, f[r == 0])
    if loop is None or len(loop) < 5:
        return None
    ring = drop_plan_collinear(loop)[:, :2]
    chains = find_corner_chains(ring)
    if not chains:
        return None
    out = v.copy()
    changed = False
    count = len(ring)
    for chain in chains:
        points = chain_points(ring, chain)
        if arcs and all(point_on_arcs(p, arcs) for p in points):
            continue
        b0, b1 = ring[chain["before"]], ring[(chain["before"] + 1) % count]
        a0, a1 = ring[chain["after"]], ring[(chain["after"] + 1) % count]
        first, second = _line_through(b0, b1), _line_through(a0, a1)
        corner = _intersect(first, second)
        if corner is None or float(np.linalg.norm(np.asarray(corner) - points.mean(axis=0))) > 1.5:
            continue
        trial = out.copy()
        for index, point in enumerate(points):
            if index == 0:
                target = np.asarray(corner, dtype=float)
            else:
                candidates = []
                for start, direction in (first, second):
                    d = np.asarray(direction, float) / max(float(np.linalg.norm(direction)), 1e-12)
                    q = np.asarray(start, float) + d * float((point - np.asarray(start, float)) @ d)
                    candidates.append(q)
                target = min(candidates, key=lambda q: float(np.linalg.norm(q - point)))
            hit = np.all(np.abs(trial[:, :2] - point) < 1e-3, axis=1)
            trial[hit, 0], trial[hit, 1] = target[0], target[1]
        if not _flipped(out, trial, f, r):
            out, changed = trial, True
    return out if changed else None
