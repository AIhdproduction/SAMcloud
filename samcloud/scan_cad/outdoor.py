# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor zone of a scan: a nested site project in the frame of the storey plans, and its elements for the building IFC.

The site project (``products/scan_cad/outdoor``) holds the outdoor cloud in metres in the rotated plan frame, so the site
plan DXF, the storey plans and the one IFC share their coordinates without any later fit."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import laspy
import numpy as np

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.dxf.las_source import Frame
from samcloud.scan_cad.levels import terrain_height
from samcloud.scan_cad.project import MANIFEST, OUTDOOR, SCAN_VIEWS, clouds_dir

SITE_KINDS = ("terrain", "tree", "shrub", "site_wall", "fence", "pavement", "curb", "marking", "manhole", "vegetation_area")
"""Site elements merged into the building.  The facade is the outer face of the storey walls, a second building shell from
the outdoor zone would duplicate it; a roof the scanner never saw is left out."""
GRID_M = 0.03  # outdoor working cloud
MIN_POINTS = 50_000
FACADE_GREEN_M = 0.5  # climbing plants and scan noise on the outer face


def site_project(project: Path | str) -> Path:
    return clouds_dir(project) / OUTDOOR


def has_site(project: Path | str) -> bool:
    """The outdoor chain has a result."""
    return (site_project(project) / "products" / "environment" / "cache" / "scene.pkl").is_file()


def write_site_project(project: Path, frame: Frame) -> Path | None:
    """Write the nested site project from ``outdoor.las``; None without an outdoor zone."""
    from shapely import contains_xy, prepare

    from samcloud.bim.building_export import level_plan_models
    from samcloud.engine.ply_io import write_classified_ply
    from samcloud.scan.open_air import HOUSE_M, plants_and_fences

    source = clouds_dir(project) / f"{OUTDOOR}.las"
    if not source.is_file():
        raise FileNotFoundError(f"{source}: split the scan into storeys first ({MANIFEST})")
    cloud = laspy.read(source)
    if len(cloud) < MIN_POINTS:
        return None
    xyz = frame.to_local(np.column_stack((cloud.x, cloud.y, cloud.z)))
    cells = np.floor((xyz - xyz.min(axis=0)) / GRID_M).astype(np.int64)
    size = cells.max(axis=0) + 1
    _, keep = np.unique((cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2], return_index=True)
    codes = json.loads((CONFIG_DIRECTORY / "classes.json").read_text(encoding="utf-8"))["las_codes"]["outdoor"]
    internal = np.full(256, codes.index(1) if 1 in codes else 0, dtype=np.uint8)
    for index in range(len(codes) - 1, 0, -1):
        internal[codes[index]] = index
    internal[[6, 100, 103, 104]] = 0  # the facade belongs to the storeys: no second building shell from its outer face
    las_code = np.array(cloud.classification, dtype=np.uint8)
    ground = terrain_height(xyz, las_code)
    house = _house(level_plan_models(project), -math.inf if ground is None else ground)
    around = house.buffer(HOUSE_M)
    prepare(around)
    # what a station in the yard, taken for an indoor one, called furniture or a door
    for code, rows in plants_and_fences(xyz[keep], las_code[keep], ~contains_xy(around, xyz[keep, 0], xyz[keep, 1])).items():
        las_code[keep[rows]] = code
    if not house.is_empty:  # the storeys model everything inside the house; a green facade is no row of trees
        near = house.buffer(FACADE_GREEN_M)
        prepare([house, near])
        plants = np.isin(las_code[keep], (3, 4, 5))
        x, y = xyz[keep, 0], xyz[keep, 1]
        keep = keep[~(contains_xy(house, x, y) | plants & contains_xy(near, x, y))]
    colour = np.column_stack((cloud.red, cloud.green, cloud.blue))[keep]
    target = site_project(project)
    (target / "products" / "classified").mkdir(parents=True, exist_ok=True)
    target.joinpath(*SCAN_VIEWS).write_text(json.dumps({"stations": []}), encoding="utf-8")  # scan marker: real metres
    write_classified_ply(target / "products" / "classified" / "classified.ply", xyz[keep],
                         (colour >> 8 if colour.max(initial=0) > 255 else colour).astype(np.uint8), internal[las_code[keep]])
    return target


def _house(plans: list[Any], ground: float) -> Any:
    """Outline of the storeys that do not lie below the ground."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    return unary_union([Polygon(np.asarray(room.polygon["exterior"]) / plan.units_per_metre).buffer(0.2, join_style=2) for plan in plans
                        if plan.floor_z / plan.units_per_metre > ground - 2.0 for room in plan.rooms if len(room.polygon["exterior"]) >= 3])


def run_site(project: Path, *, resume: bool = False) -> dict[str, Any]:
    """Run the outdoor chain on the site project in its own process (its memory is returned before the merge)."""
    from samcloud.core.configuration import CONFIG_OVERLAY_ENV

    target = site_project(project)
    environment = {**os.environ, CONFIG_OVERLAY_ENV: str(CONFIG_DIRECTORY / "scan_profile.yaml")}
    subprocess.run([sys.executable, "-m", "samcloud.drone.run_environment", "--project", str(target), "--ai-review", "0", *(() if resume else ("--no-resume",))],
                   check=True, env=environment)
    steps = json.loads((target / "products" / "environment" / "state.json").read_text(encoding="utf-8"))["steps"]
    failed = {name: step.get("error") for name, step in steps.items() if step.get("status") == "failed"}
    if "scene" in failed or "export" in failed:
        raise RuntimeError(f"The outdoor zone failed: {failed}")
    return {"failed_steps": failed}


def add_site_elements(scene: Any, project: Path | str, plans: list[Any]) -> dict[str, int]:
    """Add the site elements of the outdoor zone to the combined building ``scene``; {} without an outdoor result."""
    from shapely import contains_xy, prepare

    from samcloud.assistant.domains.outdoor_scene import load_pipeline_scene
    from samcloud.bim.core.model import ElementKind, TerrainElement

    if not has_site(project):
        return {}
    outdoor = load_pipeline_scene(site_project(project))
    site = next(iter(scene.sites.values()))
    terrain_z = [np.asarray(e.params.vertices)[:, 2] for e in outdoor.elements.values() if isinstance(e, TerrainElement) and e.params.vertices]
    ground = float(np.median(np.concatenate(terrain_z))) if terrain_z else -math.inf
    # the ground ends at the house, but passes over basements that reach further
    house = _house(plans, ground)
    prepare(house)
    counts: dict[str, int] = {}
    for element in outdoor.elements.values():
        kind = ElementKind(element.kind).value
        if kind not in SITE_KINDS:
            continue
        if kind in ("terrain", "pavement") and element.params.triangles:
            vertices, triangles = np.asarray(element.params.vertices, dtype=float), np.asarray(element.params.triangles, dtype=np.int64)
            centre = vertices[triangles].mean(axis=1)
            triangles = triangles[~contains_xy(house, centre[:, 0], centre[:, 1])]
            if not len(triangles):
                continue
            used, inverse = np.unique(triangles, return_inverse=True)
            element = element.model_copy(update={"params": element.params.model_copy(update={
                "vertices": [tuple(row) for row in vertices[used].tolist()], "triangles": [tuple(row) for row in inverse.reshape(-1, 3).tolist()]})})
        scene.add(element.model_copy(update={"site_id": site.id, "building_id": None, "storey_id": None}))
        counts[kind] = counts.get(kind, 0) + 1
    return counts
