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


def _import(source: Any, target: Any, wanted: Any) -> int:
    from ezdxf.addons import Importer

    entities = [entity for entity in source.modelspace() if wanted(entity.dxf.layer)]
    importer = Importer(source, target)
    importer.import_entities(entities)
    importer.finalize()
    return len(entities)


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
    from samcloud.scan_cad.outdoor import has_site, plan_frame_of, site_project

    project = Path(project)
    sources = sorted((site_project(project) / "products" / "dxf" / "export").glob("*_clean.dxf"))
    plans = level_plan_models(project)
    if not has_site(project, plans) or not sources or not plans:
        return None
    site = ezdxf.readfile(sources[0])
    frame, units = plan_frame_of(plans[0]), plans[0].units_per_metre
    matrix = np.eye(4)
    matrix[:3, :3] *= units  # the site is drawn in metres
    if load_state(project).view.get("coordinates") == "original":
        origin = local_scan_origin(project)
        matrix[:3, :3] = frame.rotation * units / frame.scale_factor  # ezdxf multiplies row vectors, like Frame.to_original
        matrix[3, :3] = frame.origin + (0. if origin is None else origin)
    if not np.array_equal(matrix, np.eye(4)):
        log = transform.inplace(site.modelspace(), Matrix44(matrix.ravel()))
        if len(log):
            print(f"WARNING: {len(log)} elements of the site plan could not be moved to the coordinates of the storeys: {log.messages()[0]}", flush=True)
    folder, name = project / "products" / "dxf" / "export", sanitize_dxf_name(project.name)
    target = folder / f"{name}_Site_clean.dxf"
    folder.mkdir(parents=True, exist_ok=True)
    storey = folder / f"{name}_{sanitize_dxf_name(ground_storey(plans, _terrain(project)).level_name)}_clean.dxf"

    def save(document: Any, path: Path) -> None:
        temporary = path.with_name(f".{path.stem}.tmp.dxf")
        document.saveas(temporary)
        replace_with_retry(temporary, path)

    if storey.is_file():
        plan = ezdxf.readfile(storey)
        for entity in [entity for entity in plan.modelspace() if entity.dxf.layer.startswith(SITE_PREFIX)]:
            plan.modelspace().delete_entity(entity)  # of an earlier run
        _import(plan, site, lambda layer: layer in BUILDING_LAYERS)
        _import(site, plan, lambda layer: layer.startswith(SITE_PREFIX) and not layer.startswith(NOT_ON_STOREY))
        save(plan, storey)
    save(site, target)
    return target
