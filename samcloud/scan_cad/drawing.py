# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Drawings of a project with inside and outside: the site plan shows the building, the ground floor plan its surroundings.

Both are made from the finished drawings and share the turned plan frame of the storeys."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

SITE_PREFIX = "S-"  # layers of the site; a storey plan has none of its own
NOT_ON_STOREY = ("S-TOPO", "S-BLDG")  # contours and terrain faces would cover the rooms
BUILDING_LAYERS = ("A-WALL", "A-WALL-PATT", "A-DOOR", "A-WIND", "A-STAI")  # the building on the site plan, without furniture and texts
GROUND_TOLERANCE_M = 1.0  # a ground floor may lie this far below the terrain


def ground_storey(plans: list[Any], terrain: float) -> Any:
    """The storey one enters from the terrain: the lowest that is not a basement."""
    above = [plan for plan in plans if plan.floor_z / plan.units_per_metre >= terrain - GROUND_TOLERANCE_M]
    return min(above, key=lambda plan: plan.floor_z / plan.units_per_metre) if above else plans[-1]


def _terrain(project: Path) -> float:
    from samcloud.assistant.domains.outdoor_scene import load_pipeline_scene
    from samcloud.scan_cad.outdoor import site_project

    heights = [np.asarray(element.params.vertices)[:, 2] for element in load_pipeline_scene(site_project(project)).elements.values()
               if str(getattr(element.kind, "value", element.kind)) == "terrain" and element.params.vertices]
    return float(np.median(np.concatenate(heights))) if heights else -np.inf


SURROUNDINGS_M = 4.0  # around the house on the ground floor plan; the site plan shows everything
QUIET_COLOUR = 8  # grey: the surroundings stay behind the walls of the plan
FLATTEN_M = 0.02
OUTER_WALL_M = 0.3  # from the rooms to the outside of the wall, beyond what the house outline has


def _around_the_house(site: Any, house: Any) -> None:
    """Cut the drawing of the surroundings (metres) for the ground floor plan: a strip around the house, nothing over it.

    Tree crowns, kerbs and outlines end at the wall; texts and symbols stay only when they lie completely beside the house."""
    from ezdxf import bbox, path
    from shapely.geometry import LineString, box

    space, window = site.modelspace(), house.buffer(SURROUNDINGS_M).difference(house)
    for tree in [entity for entity in space.query("INSERT") if entity.dxf.layer == "S-TREE"]:
        for part in tree.explode():
            part.dxf.layer = "S-TREE"
    for entity in list(space):
        if not entity.dxf.layer.startswith(SITE_PREFIX):
            continue
        if entity.dxf.layer.startswith(NOT_ON_STOREY):
            space.delete_entity(entity)
            continue
        entity.dxf.color = 256  # as its layer
        entity.dxf.discard("true_color")
        if house.is_empty:  # nothing the surroundings could cover
            continue
        if entity.dxftype() in ("TEXT", "MTEXT", "INSERT", "HATCH"):
            extents = bbox.extents([entity])
            if not extents.has_data or not window.contains(box(*extents.extmin.vec2, *extents.extmax.vec2)):
                space.delete_entity(entity)
            continue
        try:
            line = LineString([(point.x, point.y) for point in path.make_path(entity).flattening(FLATTEN_M)])
        except (TypeError, ValueError):  # no curve
            space.delete_entity(entity)
            continue
        if window.contains(line):
            continue
        parts = line.intersection(window)
        for part in getattr(parts, "geoms", [parts]):
            if part.geom_type == "LineString" and part.length > FLATTEN_M:
                space.add_lwpolyline(list(part.coords), dxfattribs={"layer": entity.dxf.layer})
        space.delete_entity(entity)
    _quiet(site)


def _quiet(document: Any) -> None:
    for layer in document.layers:
        if layer.dxf.name.startswith(SITE_PREFIX):
            layer.color = QUIET_COLOUR
            layer.dxf.discard("true_color")


def _element_id(entity: Any) -> str:
    """Id of the scene element an entity of the outdoor chain shows ("" without one); a roof belongs to its building."""
    data = entity.get_xdata("SAMCLOUD") if entity.has_xdata("SAMCLOUD") else []
    return next((str(tag.value).removesuffix("-roof") for tag in data if tag.code == 1000), "")


def _draw_roof(site: Any, roof: Any) -> None:
    """Roof of the building seen from above: edge, ridges, hips and valleys (metres)."""
    from samcloud.outdoor_model.buildings import LAYER_ROOF, LAYER_ROOF_EDGE, roof_line_sets

    edges, inner = roof_line_sets(np.asarray(roof.params.vertices), np.asarray(roof.params.triangles))
    for layer, chains in ((LAYER_ROOF_EDGE, edges), (LAYER_ROOF, inner)):
        if layer not in site.layers:
            site.layers.add(layer, color=151)
        for chain in chains:
            site.modelspace().add_polyline3d(chain.tolist(), dxfattribs={"layer": layer})


def _import(source: Any, target: Any, wanted: Any) -> int:
    from ezdxf.addons import Importer

    entities = [entity for entity in source.modelspace() if wanted(entity.dxf.layer)]
    importer = Importer(source, target)
    importer.import_entities(entities)
    importer.finalize()
    return len(entities)


def _on_the_ground(entity: Any, area: Any) -> bool:
    """Terrain faces, contours and heights without an element belong to the connected ground of the site."""
    from ezdxf import bbox
    from ezdxf.math import Vec3
    from shapely.geometry import Point

    if area.is_empty or not entity.dxf.layer.startswith("S-TOPO"):
        return True
    if entity.dxftype() == "3DFACE":  # as in the model
        corners = {corner.round(6) for corner in entity.wcs_vertices()}
        return area.distance(Point(*(sum(corners, Vec3()) / len(corners)).vec2)) < 0.01
    extents = bbox.extents([entity], fast=True)
    return extents.has_data and area.distance(Point(*extents.center.vec2)) < 1.0 or entity.dxftype() == "SPLINE"


def write_site_drawings(project: Path | str) -> Path | None:
    """``<project>_Site_clean.dxf`` beside the storey plans, and the surroundings on the ground floor plan; None without a site."""
    import ezdxf
    from ezdxf import transform
    from ezdxf.math import Matrix44

    from samcloud.bim.building_export import level_plan_models
    from samcloud.dxf.jobs import replace_with_retry
    from samcloud.dxf.state import load_state
    from samcloud.dxf.writer import sanitize_dxf_name
    from samcloud.pointcloud.georeference import local_scan_origin
    from samcloud.scan_cad.outdoor import _house, has_site, own_roof, plan_frame_of, shown_site, site_project

    project = Path(project)
    sources = sorted((site_project(project) / "products" / "dxf" / "export").glob("*_clean.dxf"))
    plans = level_plan_models(project)
    if not has_site(project, plans) or not sources or not plans:
        return None
    site, around = ezdxf.readfile(sources[0]), ezdxf.readfile(sources[0])
    hidden, area, strip = shown_site(project, plans)
    for document in (site, around):
        for entity in [entity for entity in document.modelspace() if _element_id(entity) in hidden or not _on_the_ground(entity, area)]:
            document.modelspace().delete_entity(entity)
    for face in strip:
        site.modelspace().add_3dface([*face.tolist(), face[-1].tolist()], dxfattribs={"layer": "S-TOPO-TIN"})
    ground = ground_storey(plans, _terrain(project))
    roof = own_roof(project)
    if roof is not None:
        _draw_roof(site, roof)
    _around_the_house(around, _house([ground], -np.inf).buffer(OUTER_WALL_M))
    frame, units = plan_frame_of(plans[0]), plans[0].units_per_metre
    matrix = np.eye(4)
    matrix[:3, :3] *= units  # the site is drawn in metres
    if load_state(project).view.get("coordinates") == "original":
        origin = local_scan_origin(project)
        matrix[:3, :3] = frame.rotation * units / frame.scale_factor  # ezdxf multiplies row vectors, like Frame.to_original
        matrix[3, :3] = frame.origin + (0. if origin is None else origin)
    for document in (site, around) if not np.array_equal(matrix, np.eye(4)) else ():
        log = transform.inplace(document.modelspace(), Matrix44(matrix.ravel()))
        if len(log):
            print(f"WARNING: {len(log)} elements of the site plan could not be moved to the coordinates of the storeys: {log.messages()[0]}", flush=True)
    folder, name = project / "products" / "dxf" / "export", sanitize_dxf_name(project.name)
    target = folder / f"{name}_Site_clean.dxf"
    folder.mkdir(parents=True, exist_ok=True)
    storey = folder / f"{name}_{sanitize_dxf_name(ground.level_name)}_clean.dxf"

    def save(document: Any, path: Path) -> None:
        temporary = path.with_name(f".{path.stem}.tmp.dxf")
        document.saveas(temporary)
        replace_with_retry(temporary, path)

    if storey.is_file():
        plan = ezdxf.readfile(storey)
        for entity in [entity for entity in plan.modelspace() if entity.dxf.layer.startswith(SITE_PREFIX)]:
            plan.modelspace().delete_entity(entity)  # of an earlier run
        _quiet(plan)  # an earlier run may have left the layers in full colour
        _import(plan, site, lambda layer: layer in BUILDING_LAYERS)
        _import(around, plan, lambda layer: layer.startswith(SITE_PREFIX))
        save(plan, storey)
    save(site, target)
    return target
