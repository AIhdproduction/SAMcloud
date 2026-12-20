# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Assembly of outdoor BIM scenes and neutral DXF results."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import numpy as np
import yaml

from samcloud.bim.core.model import Building, BuildingElement, CrsInfo, DataSource, ProjectSettings, Scene, Site, Scope
from samcloud.drone.contracts import LocalFrame
from samcloud.dxf.las_source import Frame
from samcloud.dxf.result import BackgroundImage, DxfPlanResult, LayerStatus


def assemble_scene(*element_lists: Iterable[object], frame: LocalFrame) -> Scene:
    """Create an outdoor scene with one site and one spatial building per envelope."""
    site = Site(id="site-0", name="Survey site")
    settings = ProjectSettings(data_source=DataSource.PHOTOGRAMMETRY, scope=Scope.OUTDOOR_ONLY,
        origin_offset=tuple(float(v) for v in frame.origin_lv95),
        crs=CrsInfo(name="LOCAL") if frame.epsg is None else
            CrsInfo(epsg=frame.epsg, name=f"EPSG:{frame.epsg}", vertical_datum=frame.vertical_datum, source="input"))
    scene = Scene(settings=settings, sites={site.id: site})
    if frame.epsg is None:
        scene.derived["samcloud_frame"] = {"UnitsPerMetre": frame.units_per_metre, "ScaleSource": frame.scale_source,
                                          "Origin": list(frame.origin_lv95), "Rotation": np.eye(3).tolist(), "ScaleFactor": 1.0,
                                          **({"ScaleEstimated": "yes", "ScaleUncertainty": frame.scale_uncertainty} if frame.scale_estimated else {})}
    element_lists = _without_site_elements_on_buildings(element_lists)
    for group in element_lists:
        for element in group or ():
            if isinstance(element, BuildingElement):
                scene.buildings[element.id] = Building(id=element.id, name=element.name or element.id, site_id=site.id)
            if getattr(element, "site_id", None) is None:
                element.site_id = site.id
            if getattr(element, "building_id", None) is not None and element.building_id not in scene.buildings:
                # This can occur when a caller supplies facade records before the envelope.
                scene.buildings[element.building_id] = Building(id=element.building_id, name=element.building_id, site_id=site.id)
            scene.add(element)
    try:  # Every door bottom on the ground at its facade (in place: DXF and IFC are drawn from these objects)
        from samcloud.outdoor_model.buildings import lift_windows_above_ground, place_openings_in_facade, seat_doors

        placed = place_openings_in_facade(list(scene.elements.values()))  # Every frame in the visible facade
        for new_host, original in placed["new_hosts"]:
            scene.add(new_host)
            for group in element_lists:  # the DXF builders get the same lists: the new host goes next to its original
                if isinstance(group, list) and any(item is original for item in group):
                    group.append(new_host)
                    break
        seat_doors(list(scene.elements.values()))
        lift_windows_above_ground(list(scene.elements.values()))  # no window reaches into the ground
    except Exception:  # noqa: BLE001 - the doors keep their measured heights
        pass
    return scene


DROPPED_ON_BUILDINGS: list[tuple[str, str]] = []  # (element id, reason) of the last assembly (report / tests)


def _without_site_elements_on_buildings(element_lists):
    """Pipeline site walls / fences on a building roof or measured again as a building's own wall
    (:func:`samcloud.outdoor_model.site_walls.site_elements_on_buildings`) are dropped.  List groups are changed IN PLACE,
    so the DXF builders that get the same lists draw exactly the IFC elements."""
    groups = [group for group in element_lists]
    DROPPED_ON_BUILDINGS.clear()
    try:
        from samcloud.outdoor_model.site_walls import site_elements_on_buildings

        found = site_elements_on_buildings([element for group in groups for element in (group or ())])
    except Exception:  # noqa: BLE001 - nothing is dropped
        return groups
    drop = {id(element) for element, _reason in found}
    if not drop:
        return groups
    DROPPED_ON_BUILDINGS.extend((str(element.id), reason) for element, reason in found)
    out = []
    for group in groups:
        if isinstance(group, list):
            group[:] = [element for element in group if id(element) not in drop]
            out.append(group)
        else:
            out.append([element for element in (group or ()) if id(element) not in drop])
    return out


def _styles() -> tuple[dict[str, int], dict[str, str], dict[str, dict]]:
    config = Path("config/dxf_layers.yaml")
    raw = yaml.safe_load(config.read_text(encoding="utf-8")) if config.exists() else {}
    records = list(raw.get("layers", [])) + list(raw.get("outdoor_extra_layers", []))
    colors: dict[str, int] = {}; types: dict[str, str] = {}; styles: dict[str, dict] = {}
    for record in records:
        name = str(record["name"])
        colors[name] = int(record.get("color", 7)); types[name] = str(record.get("linetype", "CONTINUOUS"))
        styles[name] = {key: record[key] for key in ("lineweight", "true_color") if key in record}
    return colors, types, styles


def assemble_dxf(entities_by_builder, frame: LocalFrame, config: dict | None = None) -> DxfPlanResult:
    """Merge already-LV95 builder entities into the writer's neutral outdoor DXF result."""
    layers: dict[str, list[dict]] = {}
    values = entities_by_builder.values() if isinstance(entities_by_builder, dict) else entities_by_builder
    for value in values:
        if not value: continue
        for layer, entities in value.items(): layers.setdefault(layer, []).extend(entities)
    colors, types, styles = _styles()
    for layer in layers: colors.setdefault(layer, 7); types.setdefault(layer, "CONTINUOUS"); styles.setdefault(layer, {})
    all_points: list[np.ndarray] = []
    for entities in layers.values():
        for entity in entities:
            for key in ("points", "fit_points"):
                if key in entity and entity[key]: all_points.append(np.asarray(entity[key], float).reshape(-1, len(entity[key][0])))
            for key in ("point", "start", "end", "center"):
                if key in entity: all_points.append(np.asarray(entity[key], float).reshape(1, -1))
    joined = np.vstack([x[:, :3] if x.shape[1] >= 3 else np.column_stack([x, np.zeros(len(x))]) for x in all_points]) if all_points else np.zeros((1, 3))
    bounds = (float(joined[:, 0].min()), float(joined[:, 1].min()), float(joined[:, 0].max()), float(joined[:, 1].max()))
    blocks = sorted({str(entity.get("name")) for values in layers.values() for entity in values if entity.get("type") == "insert"})
    return DxfPlanResult("SAMcloud", "site", "outdoor", None, 1.0, Frame(np.zeros(3)), "outdoor-scene",
        layers, {name: LayerStatus(name, "ok", None, len(items)) for name, items in layers.items()}, colors,
        BackgroundImage(None, None, bounds), {}, types, {name: False for name in layers}, styles, blocks, "environment")
