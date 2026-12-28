# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ceiling objects of the plan model as scene elements (lamps, detectors, grilles, unknown fixtures)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from shapely.geometry import Polygon

from samcloud.bim.core.model import FurnitureElement, Scene
from samcloud.bim.core.model.elements import OpaqueParams
from samcloud.bim.core.model.scene import Storey
from samcloud.bim.furniture import FurnitureMapping
from samcloud.bim.furniture_recon.geometry import frame_for_footprint, read_solid, scene_solid
from samcloud.bim.room_objects.ceiling import _ceiling_outline

CEILING_LAYER = "A-CLNG-OBJ"


def _fit_plan_rectangle(parts: list[dict], outline: Polygon, target: Polygon) -> Polygon:
    """Apply rectangular plan edits to a panel or grille, including all its louvers."""
    if len(target.exterior.coords) != 5 or not target.is_valid or target.area <= 1e-4:
        return outline
    if any(part["type"] not in ("box", "extrusion") for part in parts):
        return outline
    frame = frame_for_footprint(target, 1.0, 0.0)
    bounds = np.array(frame.polygon_to_item(target).bounds).reshape(2, 2)
    current = np.array(frame.polygon_to_item(outline).bounds).reshape(2, 2)
    if np.max(abs(bounds - current)) < 0.001 or target.area < 0.999 * np.prod(bounds[1] - bounds[0]):
        return outline
    scale = (bounds[1] - bounds[0]) / (current[1] - current[0])

    def resize(ring):
        xy = frame.to_item(np.asarray(ring, float))[:, :2]
        return frame.xy_to_local((xy - current[0]) * scale + bounds[0]).tolist()

    for part in parts:
        part["outline"] = resize(part["outline"])
        if part.get("holes"):
            part["holes"] = [resize(ring) for ring in part["holes"]]
    return _ceiling_outline([read_solid(part) for part in parts])


def add_ceiling_objects(
    plan: Any, scene: Scene, storey: Storey, building_id: str, uid: Callable[[str], str],
    room_polygons: list[tuple[str, Polygon, Polygon]], mapping: FurnitureMapping, warnings: list[str],
) -> int:
    """Add ``plan.ceiling_objects`` and return how many were added.

    The objects keep their measured height: they follow the ceiling (also a sloped one, which rises above the storey
    height), so nothing is clipped at the storey top or pulled to the floor.
    """
    upm = plan.units_per_metre or 1.0
    numbers: dict[str, int] = {}
    added = 0
    for entry in plan.ceiling_objects:
        try:
            solids = [scene_solid(part, upm) for part in entry.get("solids") or []]
            if solids:
                z0, z1 = min(s["z_bottom"] for s in solids), max(s["z_top"] for s in solids)
                # An edited vertical extent applies to the complete assembly, including its trim.
                if entry.get("z_min") is not None and entry.get("z_max") is not None and z1 > z0:
                    low, high = float(entry["z_min"]) / upm, float(entry["z_max"]) / upm
                    if high > low and max(abs(low - z0), abs(high - z1)) > 1e-4:
                        for part in solids:
                            for key in ("z_bottom", "z_top"):
                                part[key] = low + (part[key] - z0) * (high - low) / (z1 - z0)
                        z0, z1 = low, high
                shape = {"solids": solids}
                model_outline = _ceiling_outline([read_solid(part) for part in solids])
                if model_outline is not None and len(entry.get("footprint", [])) == 4:
                    model_outline = _fit_plan_rectangle(solids, model_outline, Polygon(np.asarray(entry["footprint"]) / upm))
                polygon = (
                    model_outline
                    if model_outline is not None and model_outline.is_valid and model_outline.area > 1e-4
                    else Polygon(np.asarray(entry["footprint"], dtype=float) / upm)
                )
            else:
                polygon = Polygon(np.asarray(entry["footprint"], dtype=float) / upm)
                vertices = np.asarray(entry["mesh"]["vertices"], dtype=float) / upm
                faces = [[int(v) for v in face] for face in entry["mesh"]["faces"]]
                z0, z1 = float(vertices[:, 2].min()), float(vertices[:, 2].max())
                shape = {"mesh": {"vertices": vertices.tolist(), "faces": faces}}
            usable = polygon.is_valid and polygon.area > 1e-4 and z1 - z0 >= 0.01 and (bool(solids) or len(faces) >= 4)
        except (KeyError, TypeError, ValueError, IndexError):
            usable = False
        if not usable:
            warnings.append(f"ceiling object {entry.get('id')}: unusable geometry, skipped")
            continue
        label, semantic = str(entry.get("label") or ""), str(entry.get("semantic_label") or "ceiling fixture")
        klass, object_type = mapping.resolve(label=label, semantic_label=semantic, layer=CEILING_LAYER)
        if klass.key == mapping.default and "ceiling_proxy" in mapping.classes:
            klass = mapping.classes["ceiling_proxy"]
            object_type = klass.object_type or object_type
        point = polygon.representative_point()
        space = next((sid for sid, clipped, original in room_polygons if original.contains(point) or clipped.contains(point)), None)
        name = label or object_type
        numbers[name] = numbers.get(name, 0) + 1
        ring = [[float(x), float(y)] for x, y in polygon.exterior.coords[:-1]]
        scene.add(
            FurnitureElement(
                id=uid(str(entry.get("id"))),
                name=f"{name} {numbers[name]:02d}",
                tag=str(entry.get("id")),
                ifc_class=klass.ifc_class,
                predefined_type=klass.predefined_type,
                storey_id=storey.id,
                building_id=building_id,
                space_ids=[space] if space else [],
                params=OpaqueParams(
                    footprint=ring,
                    z_bottom=z0,
                    z_top=z1,
                    parts=[{"footprint": ring, "z_bottom": z0, "z_top": z1}],
                    **shape,
                    mounting="ceiling",
                    object_type=object_type,
                    colour=list(klass.colour),
                    label=label,
                    **({"label_en": str(entry["label_en"])} if entry.get("label_en") else {}),
                    semantic_label=semantic,
                    instance_id=entry.get("instance_id"),
                    confidence=entry.get("confidence"),
                    z_source=str(entry.get("z_source") or "points"),
                    layer=CEILING_LAYER,
                    catalogue_kind=None,
                    class_key=klass.key,
                    facing_deg=None,
                    back_wall_id=None,
                    shape_source="parametric" if solids else "mesh",
                ),
            )
        )
        added += 1
    return added
