# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scene elements for the measured building structure of a ``BuildingPlan`` (see ``samcloud.ortho.vector.structure``).

* Room ceilings: elevation (and plane for sloped ceilings) from ``PlanRoom.ceiling_z`` / ``ceiling_plane``.
* Columns -> ``ColumnElement`` (``IfcColumn``, rectangle / circle profile) and beams -> ``BeamElement`` (``IfcBeam``):
  own scene kinds written by ``samcloud.bim.core.ifc.structure`` (never furniture).
* Stairs -> ``StairElement`` per flight (``IfcStair`` + ``IfcStairFlight``, ``samcloud.bim.core.ifc.stairs``); its measured
  waist (``evidence["waist_m"]``) gives the sloped soffit under the flight.  The landing a flight arrives at -> ``SlabElement``
  (``IfcSlab`` LANDING), open flight sides -> railings (``FenceElement`` in the storey, ``IfcRailing``).  Flight ends are
  snapped to the floor / landing they meet (:func:`snap_flight`).

Everything here is in metres in the plan frame (local plan units divided by ``units_per_metre``).
"""

from __future__ import annotations

import math
from typing import Any, Callable


from samcloud.bim.core.model import BeamElement, BeamParams, ColumnElement, ColumnParams, ParamOrigin, Scene, StairElement
from samcloud.bim.core.model.elements import CeilingElement, CeilingParams, FenceElement, FenceParams, PropertyValue, SlabElement, SlabParams, StairParams
from samcloud.bim.core.model.scene import Storey
from shapely.geometry import Polygon
from samcloud.bim.plan_model import BuildingPlan, PlanRoom

SOFFIT_M = 0.2  # thickness of the floor and the roof of a covered terrace where no band shows it



def room_ceiling(room: PlanRoom, upm: float, default_elevation: float, origin_xy: tuple[float, float]) -> tuple[float, tuple[float, float, float] | None, float | None, bool]:
    """``(elevation, plane_normal, plane_offset, measured)`` of the ceiling underside of one room (metres, absolute).

    ``origin_xy`` is a plan point of the room (metres) where the elevation of a sloped ceiling is evaluated.
    """
    if room.ceiling_z is None or room.ceiling_source == "level":
        return default_elevation, None, None, False
    if room.ceiling_plane is not None and len(room.ceiling_plane) == 3:
        a, b, c = (float(value) for value in room.ceiling_plane)
        # local z = a x + b y + c  ->  metres: z_m = a x_m + b y_m + c / upm  ->  n . p = offset with n = (-a, -b, 1)
        offset = c / upm
        elevation = a * origin_xy[0] + b * origin_xy[1] + offset
        return float(elevation), (-a, -b, 1.0), float(offset), True
    return float(room.ceiling_z) / upm, None, None, True


def _plane_metric(plane: list[float], upm: float) -> tuple[float, float, float]:
    a, b, c = (float(value) for value in plane)
    return a, b, c / upm


def room_ceiling_pieces(
    room: PlanRoom, upm: float, default_elevation: float, shell: Polygon,
) -> list[tuple[Polygon, float, tuple[float, float, float] | None, float | None, bool]]:
    """Ceiling pieces of one room shell (metres): ``[(outline, elevation, plane_normal, plane_offset, measured)]``.

    A ceiling in pieces (``room.ceiling_steps``) has one flat piece per plateau and one sloped piece per roof slope.  A two-plane ceiling (``room.ceiling_planes``) is split along the line where both planes meet (ridge for the lower
    envelope, valley for the upper); each part carries its own plane.  Otherwise one piece (flat, one plane or storey).
    """
    if room.ceiling_steps:
        pieces, rest = [], shell
        for step in room.ceiling_steps:
            part = rest.intersection(Polygon([(float(x) / upm, float(y) / upm) for x, y in step["outline"]]).buffer(0))
            rest = rest.difference(part)
            if not part.is_empty:
                pieces.append([part, float(step["z"]) / upm, _plane_metric(step["plane"], upm) if step.get("plane") else None])
        if not pieces:  # moved away by an edit
            return [(shell, *room_ceiling(room, upm, default_elevation, (shell.representative_point().x, shell.representative_point().y)))]
        for part in getattr(rest, "geoms", [rest]):  # the ceiling over the walls belongs to the plateau beside it
            if not part.is_empty:
                nearest = max(pieces, key=lambda piece: (-round(piece[0].distance(part), 3), piece[0].buffer(0.02).intersection(part).area))
                nearest[0] = nearest[0].union(part)
        from samcloud.bim.scene_builder import _polygons, _without_holes

        # without spikes and vertices a hair apart: the triangulation of the IFC readers loses whole triangles there
        clean = [(geometry.buffer(-0.005, join_style=2).buffer(0.005, join_style=2).simplify(0.01), z, plane) for geometry, z, plane in pieces]
        return [(part, z if plane is None else plane[0] * part.centroid.x + plane[1] * part.centroid.y + plane[2], None if plane is None else (-plane[0], -plane[1], 1.0),
                 None if plane is None else plane[2], True)
                for geometry, z, plane in clean for whole in _polygons(geometry.buffer(0)) for part in _without_holes(whole) if part.area >= 0.05]
    planes = [_plane_metric(plane, upm) for plane in (room.ceiling_planes or []) if len(plane) == 3]
    if room.ceiling_source != "level" and room.ceiling_z is not None and len(planes) == 2:
        (a0, b0, c0), (a1, b1, c1) = planes
        nx, ny, d = a0 - a1, b0 - b1, c0 - c1  # plane 0 is lower where nx x + ny y + d <= 0
        if math.hypot(nx, ny) > 1e-9:
            x0, y0, x1, y1 = shell.bounds
            size = 4.0 * max(x1 - x0, y1 - y0, 1.0)
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            length = math.hypot(nx, ny)
            ux, uy = nx / length, ny / length  # towards the side where plane 0 is higher
            # closest point of the split line to the shell centre
            t = -(nx * cx + ny * cy + d) / (length * length)
            px, py = cx + nx * t, cy + ny * t
            vx, vy = -uy, ux
            lower_side = Polygon([
                (px + vx * size, py + vy * size), (px - vx * size, py - vy * size),
                (px - vx * size - ux * size, py - vy * size - uy * size), (px + vx * size - ux * size, py + vy * size - uy * size),
            ])
            first = shell.intersection(lower_side)  # plane 0 is the lower one here
            second = shell.difference(lower_side)
            if room.ceiling_envelope == "max":
                first, second = second, first
            pieces = []
            slivers = []
            for geometry, (a, b, c) in ((first, planes[0]), (second, planes[1])):
                parts = [geometry] if geometry.geom_type == "Polygon" else [part for part in getattr(geometry, "geoms", []) if part.geom_type == "Polygon"]
                for part in parts:
                    if part.is_empty:
                        continue
                    if part.area < 0.05:
                        slivers.append(part)  # too small for a plane of its own, but still ceiling: joins the piece it touches
                        continue
                    anchor = part.representative_point()
                    pieces.append((part, float(a * anchor.x + b * anchor.y + c), (-a, -b, 1.0), float(c), True))
            if len(pieces) >= 2:
                for sliver in slivers:
                    index = min(range(len(pieces)), key=lambda i: pieces[i][0].distance(sliver))
                    merged = pieces[index][0].union(sliver)
                    if merged.geom_type == "Polygon":
                        pieces[index] = (merged, *pieces[index][1:])
                return pieces
    anchor = shell.representative_point()
    elevation, normal, offset, measured = room_ceiling(room, upm, default_elevation, (anchor.x, anchor.y))
    return [(shell, elevation, normal, offset, measured)]


def add_structure_elements(
    plan: BuildingPlan, scene: Scene, storey: Storey, building_id: str, uid: Callable[[str, str], str], elevation: float, height: float,
    warnings: list[str],
) -> dict[str, int]:
    """Add columns, beams and stairs of the plan to the scene; returns how many of each were added."""
    upm = plan.units_per_metre or 1.0
    counts = {"columns": 0, "beams": 0, "stairs": 0}
    for column in plan.columns:
        try:
            z0 = float(column["z_min"]) / upm if column.get("z_min") is not None else elevation
            z1 = float(column["z_max"]) / upm if column.get("z_max") is not None else elevation + height
            shape = "circle" if str(column.get("shape") or "rect") == "circle" else "rect"
            width = float(column.get("diameter_m") or column["width_m"]) if shape == "circle" else float(column["width_m"])
            params = ColumnParams(
                center=(float(column["center"][0]) / upm, float(column["center"][1]) / upm), profile=shape, width=width,
                depth=None if shape == "circle" else float(column.get("depth_m") or width), rotation=math.degrees(float(column.get("angle") or 0.0)),
                base_z=z0, height=z1 - z0,
            )
        except (KeyError, TypeError, ValueError) as error:
            warnings.append(f"column {column.get('id')}: invalid parameters ({error}), skipped")
            continue
        scene.add(ColumnElement(
            id=uid("column", str(column["id"])), name=f"Column {column['id']}", tag=str(column["id"]), storey_id=storey.id, building_id=building_id,
            params=params, param_origin={"center": ParamOrigin.FITTED, "width": ParamOrigin.FITTED, "depth": ParamOrigin.FITTED, "height": ParamOrigin.MEASURED},
            properties={
                "ProfileFitResidual": PropertyValue(value=float(column.get("residual_m") or 0.0), value_type="number"),
                "MeasuredConfidence": PropertyValue(value=float(column.get("confidence") or 0.0), value_type="number"),
            },
        ))
        counts["columns"] += 1
    for beam in plan.beams:
        try:
            z0, z1 = float(beam["z_min"]) / upm, float(beam["z_max"]) / upm
            (ax, ay), (bx, by) = beam["axis"]
            params = BeamParams(start=(float(ax) / upm, float(ay) / upm), end=(float(bx) / upm, float(by) / upm), width=float(beam["width_m"]), depth=z1 - z0, bottom_z=z0)
        except (KeyError, TypeError, ValueError) as error:
            warnings.append(f"beam {beam.get('id')}: invalid parameters ({error}), skipped")
            continue
        scene.add(BeamElement(
            id=uid("beam", str(beam["id"])), name=f"Beam {beam['id']}", tag=str(beam["id"]), storey_id=storey.id, building_id=building_id,
            params=params, param_origin={"start": ParamOrigin.FITTED, "end": ParamOrigin.FITTED, "width": ParamOrigin.MEASURED, "depth": ParamOrigin.MEASURED, "bottom_z": ParamOrigin.MEASURED},
            properties={"MeasuredConfidence": PropertyValue(value=float(beam.get("confidence") or 0.0), value_type="number")},
        ))
        counts["beams"] += 1
    for terrace in plan.terraces:  # roofed places outdoors: floor, soffit and band, no space and no walls
        key = str(terrace["id"])
        outline = [(float(x) / upm, float(y) / upm) for x, y in terrace["outline"]]
        soffit = float(terrace["ceiling_z"]) / upm
        top = max([soffit + SOFFIT_M, *(float(band["z_max"]) / upm for band in terrace["bands"])])
        scene.add(SlabElement(
            id=uid("terrace-floor", key), name=f"Terrace floor {key}", tag=f"{key}-F", storey_id=storey.id, building_id=building_id,
            params=SlabParams(outline=outline, thickness=SOFFIT_M, top_elevation=float(terrace["floor_z"]) / upm), evidence={"terrace": True},
            param_origin={"outline": ParamOrigin.FITTED, "top_elevation": ParamOrigin.MEASURED, "thickness": ParamOrigin.ASSUMED},
        ))
        scene.add(CeilingElement(
            id=uid("terrace-ceiling", key), name=f"Terrace ceiling {key}", tag=f"{key}-C", storey_id=storey.id, building_id=building_id,
            params=CeilingParams(outline=outline, elevation=soffit, thickness=top - soffit, trim_to_walls=False), evidence={"terrace": True},
            param_origin={"outline": ParamOrigin.FITTED, "elevation": ParamOrigin.MEASURED, "thickness": ParamOrigin.ASSUMED},
        ))
        for number, band in enumerate(terrace["bands"], 1):
            (ax, ay), (bx, by) = band["axis"]
            low, high = float(band["z_min"]) / upm, float(band["z_max"]) / upm
            scene.add(BeamElement(
                id=uid("terrace-band", f"{key}-{number}"), name=f"Terrace band {key}-{number}", tag=f"{key}-B{number}", storey_id=storey.id, building_id=building_id,
                params=BeamParams(start=(float(ax) / upm, float(ay) / upm), end=(float(bx) / upm, float(by) / upm), width=float(band["width_m"]), depth=high - low, bottom_z=low),
                param_origin={name: ParamOrigin.MEASURED for name in ("start", "end", "depth", "bottom_z")} | {"width": ParamOrigin.ASSUMED},
            ))
    levels = [elevation] + [float(stair["landing"]["z"]) / upm for stair in plan.stairs if isinstance(stair.get("landing"), dict)]
    for stair in plan.stairs:
        try:
            base, top, risers, riser = snap_flight(float(stair["from_z"]) / upm, float(stair["to_z"]) / upm,
                                                   int(stair["riser_count"]), float(stair["riser_height_m"]), levels)
            treads = [[(float(x) / upm, float(y) / upm) for x, y in tread] for tread in stair.get("treads") or []]
            if treads:  # curved / winding: the drawn treads keep their number
                risers, riser = len(treads) + 1, (top - base) / (len(treads) + 1)
            params = StairParams(
                start=(float(stair["start"][0]) / upm, float(stair["start"][1]) / upm), direction=float(stair["direction_deg"]),
                base_offset=base - elevation, width=float(stair["width_m"]), step_count=risers,
                riser_height=riser, tread_length=float(stair["tread_depth_m"]), treads=treads,
            )
        except (KeyError, TypeError, ValueError) as error:
            warnings.append(f"stair {stair.get('id')}: invalid parameters ({error}), skipped")
            continue
        waist = float(stair.get("waist_m") or 0.0)
        measured_waist = bool(stair.get("waist_measured"))
        scene.add(StairElement(
            id=uid("stair", str(stair["id"])), name=f"Stair {stair['id']}", tag=str(stair["id"]), storey_id=storey.id, building_id=building_id,
            predefined_type=str(stair["predefined_type"]) if stair.get("predefined_type") else None,
            params=params, evidence={**({"waist_m": waist} if waist > 0 else {}),
                                     # one flight of a stair with landings: it rises part of the storey only
                                     **({"split_flight": True} if "split_from_cluster" in (stair.get("evidence") or {}) else {}),
                                     **({"shaft": True} if (stair.get("evidence") or {}).get("shaft") else {})},
            param_origin={name: ParamOrigin.MEASURED for name in ("start", "direction", "width", "step_count", "riser_height", "tread_length")},
            properties={"MeasuredConfidence": PropertyValue(value=float(stair.get("confidence") or 0.0), value_type="number"),
                        **({"SoffitWaist": PropertyValue(value=round(waist, 3), value_type="number",
                                                         origin=ParamOrigin.MEASURED if measured_waist else ParamOrigin.ASSUMED)} if waist > 0 else {})},
        ))
        counts["stairs"] += 1
        landing = stair.get("landing")
        if isinstance(landing, dict):
            try:
                scene.add(SlabElement(
                    id=uid("landing", str(stair["id"])), name=f"Landing {stair['id']}", tag=f"{stair['id']}-L", storey_id=storey.id,
                    building_id=building_id, predefined_type="LANDING",
                    params=SlabParams(outline=[(float(x) / upm, float(y) / upm) for x, y in landing["outline"]],
                                      thickness=waist if waist > 0 else params.landing_thickness, top_elevation=float(landing["z"]) / upm),
                    param_origin={"outline": ParamOrigin.FITTED, "top_elevation": ParamOrigin.MEASURED,
                                  "thickness": ParamOrigin.MEASURED if measured_waist else ParamOrigin.ASSUMED},
                ))
                counts["landings"] = counts.get("landings", 0) + 1
            except (KeyError, TypeError, ValueError) as error:
                warnings.append(f"landing of stair {stair.get('id')}: invalid outline ({error}), skipped")
        for railing in stair.get("railings") or []:
            try:
                if railing.get("axis"):  # along a curve: the top edge as drawn
                    bar = railing.get("kind") == "handrail"  # only the bar at the wall
                    scene.add(FenceElement(
                        id=uid("railing", f"{stair['id']}/{railing['side']}"), name=f"{'Handrail' if bar else 'Railing'} {railing['side']}", storey_id=storey.id,
                        building_id=building_id, predefined_type="HANDRAIL" if bar else "GUARDRAIL",
                        params=FenceParams(axis=[(float(x) / upm, float(y) / upm, float(z) / upm) for x, y, z in railing["axis"]],
                                           height=HANDRAIL_M if bar else float(railing["height_m"]), thickness=0.05),
                        param_origin={"height": ParamOrigin.MEASURED if railing.get("measured") else ParamOrigin.ASSUMED, "axis": ParamOrigin.FITTED},
                        evidence={"landing_of" if str(railing["side"]).startswith("landing") else "stair_id": uid("stair", str(stair["id"])), "side": str(railing["side"]),
                                  "height_measured": bool(railing.get("measured")), "own_axis": float(railing["height_m"]),
                                  **({"bridged": [[[float(x) / upm, float(y) / upm] for x, y in gap] for gap in railing["bridged"]]} if railing.get("bridged") else {})}))
                    counts["railings"] = counts.get("railings", 0) + 1
                    continue
                scene.add(flight_railing(uid("railing", f"{stair['id']}/{railing['side']}"), params, elevation, str(railing["side"]),
                                         float(railing["height_m"]), bool(railing.get("measured")), storey.id, building_id,
                                         uid("stair", str(stair["id"]))))
                counts["railings"] = counts.get("railings", 0) + 1
            except (KeyError, TypeError, ValueError) as error:
                warnings.append(f"railing of stair {stair.get('id')}: invalid ({error}), skipped")
    return counts


HANDRAIL_M = 0.05  # depth of the bar of a handrail
FLIGHT_SNAP_RISERS = 1.5  # a flight end this many risers from a floor / landing meets it (the end treads are often unseen)


def snap_flight(base: float, top: float, risers: int, riser: float, levels: list[float]) -> tuple[float, float, int, float]:
    """Flight ends moved onto the nearest floor / landing level within ``FLIGHT_SNAP_RISERS`` risers; the riser count is
    recomputed from the measured riser height and the riser height spread evenly.  Returns (base, top, risers, riser)."""
    def nearest(z: float) -> float:
        close = [level for level in levels if abs(level - z) <= FLIGHT_SNAP_RISERS * riser]
        return min(close, key=lambda level: abs(level - z)) if close else z

    new_base, new_top = nearest(base), nearest(top)
    if new_top - new_base < riser:
        return base, top, risers, riser
    count = max(2, int(round((new_top - new_base) / riser)))
    return new_base, new_top, count, (new_top - new_base) / count


def flight_railing(
    element_id: str, params: StairParams, elevation: float, side: str, height: float, measured: bool, storey_id: str, building_id: str | None,
    stair_id: str = "",
) -> FenceElement:
    """Railing along one side of a straight flight: top edge ``height`` above the nosing line from the first to the last nosing."""
    angle = math.radians(params.direction)
    d = (math.cos(angle), math.sin(angle))
    n = (-d[1], d[0])
    offset = (params.width / 2.0) * (1.0 if side == "left" else -1.0)
    run = (params.step_count - 1) * params.tread_length
    base = elevation + params.base_offset
    axis = []
    for s, z in ((0.0, base + params.riser_height), (run, base + params.step_count * params.riser_height)):
        axis.append((params.start[0] + d[0] * s + n[0] * offset, params.start[1] + d[1] * s + n[1] * offset, z + height))
    return FenceElement(
        id=element_id, name=f"Railing {side}", storey_id=storey_id, building_id=building_id, predefined_type="GUARDRAIL",
        params=FenceParams(axis=axis, height=height, thickness=0.05),
        param_origin={"height": ParamOrigin.MEASURED if measured else ParamOrigin.ASSUMED, "axis": ParamOrigin.FITTED},
        evidence={"stair_id": stair_id, "side": side, "height_measured": measured},
    )


def space_height_properties(room: PlanRoom, upm: float, elevation: float) -> dict[str, PropertyValue]:
    """Measured floor / ceiling information of a room as space properties."""
    props: dict[str, PropertyValue] = {
        "CeilingHeightSource": PropertyValue(value=str(room.ceiling_source), value_type="text"),
        "FloorHeightSource": PropertyValue(value=str(room.floor_source), value_type="text"),
    }
    if room.ceiling_z is not None and room.ceiling_source != "level":
        floor = float(room.floor_z) / upm if room.floor_z is not None else elevation
        props["MeasuredClearHeight"] = PropertyValue(value=round(float(room.ceiling_z) / upm - floor, 4), value_type="number")
    if room.floor_z is not None:
        props["MeasuredFloorOffset"] = PropertyValue(value=round(float(room.floor_z) / upm - elevation, 4), value_type="number")
    if room.ceiling_plane is not None:
        a, b, _ = room.ceiling_plane
        props["CeilingSlopeDeg"] = PropertyValue(value=round(math.degrees(math.atan(math.hypot(float(a), float(b)))), 3), value_type="number")
    # Room-level plane shell (samcloud.bim.plane_shell): the solved floor is the space floor (spaces.py reads FloorElevation),
    # so the IFC space height is the shell's ceiling minus its floor.  Only set for shell floors: other rooms are unchanged.
    from samcloud.bim.plane_shell import room_floor_elevation

    shell_floor = room_floor_elevation(room, upm)
    if shell_floor is not None:
        props["FloorElevation"] = PropertyValue(value=round(shell_floor, 6), value_type="number")
    return props
