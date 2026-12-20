# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Offline check: re-run only the CAD / IFC export of a project with the 3D-line snap into an output folder.

The project is only read.  Indoor: every level's cached clean plan (``products/dxf/<level>/ortho/result.json`` and
``plan_model.json``) is snapped with the same code the pipeline uses and written as DXF + IFC (``before/`` = unsnapped,
``after/`` = snapped).  Outdoor (drone): the scene checkpoints are copied to ``<out>/cache``, the scene step runs with the
snap enabled, and ``outdoor.dxf`` / ``outdoor.ifc`` plus the CAD QA (before = the project's export, after = new) are written.

    python -m samcloud.cad_snap --project <dir> --lines <npz> --out <dir> [--level <id>] [--mode auto|indoor|outdoor]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import yaml
from shapely.geometry import Polygon

from samcloud.cad_snap.config import load_cad_snap_settings

_LOGGER = logging.getLogger("samcloud.cad_snap")
OUTDOOR_CHECKPOINTS = ("vegetation", "pavement", "tin", "buildings", "site", "terrain", "boundary")


@dataclass(frozen=True)
class _PlanOpening:
    """Opening view of a plan_model opening in local units (what the pipeline hook receives)."""

    kind: str
    center: tuple[float, float]
    width: float
    axis_angle: float
    wall_thickness: float
    sill_m: float | None = None
    head_m: float | None = None
    height_source: str | None = None
    leaf_hinge: tuple[float, float] | None = None
    leaf_free: tuple[float, float] | None = None


def _enable_overlay(out: Path, lines: Path | None) -> Path:
    """Write an overlay (the current one + cad_snap enabled + lines path) into ``out`` and activate it for this process."""
    from samcloud.core.configuration import CONFIG_OVERLAY_ENV, deep_merge, load_config_overlay

    data = deep_merge(load_config_overlay(), {"cad_snap": {"enabled": True, **({"lines_path": str(lines.resolve())} if lines else {})}})
    path = out / "cad_snap_overlay.yml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    os.environ[CONFIG_OVERLAY_ENV] = str(path)
    return path


# ------------------------------------------------------------------------------------------------------------ indoor

def _polygon(data: dict[str, Any]) -> Polygon:
    return Polygon(data["exterior"], data.get("holes") or [])


def _polygon_dict(polygon: Polygon) -> dict[str, Any]:
    return {"exterior": [list(map(float, p)) for p in list(polygon.exterior.coords)[:-1]],
            "holes": [[list(map(float, p)) for p in list(ring.coords)[:-1]] for ring in polygon.interiors]}


def snap_indoor_level(project: Path, level_dir: Path, out: Path, lines_override: Any = None) -> dict[str, Any]:
    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.bim.plan_model import load_plan_model, save_plan_model
    from samcloud.bim.scene_builder import build_scene
    from samcloud.cad_snap.indoor import snap_indoor_plan
    from samcloud.dxf.pipeline import load_cached_result, save_cached_result
    from samcloud.dxf.writer import export_plan

    result = load_cached_result(level_dir)
    plan = load_plan_model(level_dir / "plan_model.json")
    upm = float(plan.units_per_metre)
    settings = load_cad_snap_settings()
    walls = [wall for wall in plan.walls if wall.face_a and wall.face_b]
    pieces = [{"face": wall.face_a, "face_b": wall.face_b, "kind": wall.kind, "thickness": wall.thickness_m, "detected_centreline": wall.detected_centreline} for wall in walls]
    openings = [_PlanOpening(item.kind.upper(), tuple(item.center), item.width_m * upm, item.axis_angle, item.wall_thickness_m * upm,
                             item.sill_m, item.head_m, None if item.height_source == "default" else item.height_source) for item in plan.openings]
    rooms = [_polygon(room.polygon) for room in plan.rooms]
    bodies = [_polygon(body) for body in plan.wall_bodies]
    level_out = out / level_dir.parent.name
    outcome = snap_indoor_plan(project, frame=result.frame, units_per_metre=upm, floor_z=plan.floor_z, ceiling_z=plan.ceiling_z,
                               layers=result.layers, openings=openings, rooms=rooms, wall_pieces=pieces, wall_bodies=bodies,
                               settings=settings, lines=lines_override, report_dir=level_out)
    summary: dict[str, Any] = {"level": level_dir.parent.name, "report": str(level_out / "snap_report.json")}
    before_dir, after_dir = level_out / "before", level_out / "after"
    before_dir.mkdir(parents=True, exist_ok=True)
    ifc_before = before_dir / f"{level_dir.parent.name}.ifc"
    write_ifc(build_scene(plan), ifc_before)
    summary["before"] = {"dxf": str(export_plan(result, before_dir)), "ifc": str(ifc_before)}
    field = outcome.field if outcome is not None else None
    if outcome is not None and outcome.applied and field is not None:
        result = replace(result, layers=outcome.layers)
        for wall, piece in zip(walls, outcome.wall_pieces or [], strict=True):
            wall.face_a, wall.face_b = piece["face"], piece["face_b"]
            wall.thickness_m = float(piece["thickness"])
            wall.centreline = ((np.asarray(piece["face"]) + np.asarray(piece["face_b"])) / 2.0).tolist()
            wall.detected_centreline = piece.get("detected_centreline")
        for item, moved in zip(plan.openings, outcome.openings, strict=True):
            item.center = [float(moved.center[0]), float(moved.center[1])]
            item.width_m = float(moved.width) / upm
            item.wall_thickness_m = float(moved.wall_thickness) / upm
            if item.detected_center is not None:
                item.detected_center = field.apply(np.asarray([item.detected_center], float))[0].tolist()
        for room, polygon in zip(plan.rooms, outcome.rooms, strict=True):
            room.polygon, room.area_m2 = _polygon_dict(polygon), float(polygon.area) / upm ** 2
        plan.wall_bodies = [_polygon_dict(polygon) for polygon in outcome.wall_bodies]
        for furniture in plan.furniture:  # flush furniture follows the wall faces like its DXF outline
            furniture.footprint = field.apply(np.asarray(furniture.footprint, float)).tolist() if furniture.footprint else furniture.footprint
    after_dir.mkdir(parents=True, exist_ok=True)
    save_cached_result(result, after_dir / "ortho")
    save_plan_model(plan, after_dir / "ortho")
    ifc_after = after_dir / f"{level_dir.parent.name}.ifc"
    write_ifc(build_scene(plan), ifc_after)
    summary["after"] = {"dxf": str(export_plan(result, after_dir)), "ifc": str(ifc_after)}
    summary["summary"] = (outcome.report or {}).get("summary") if outcome is not None else None
    return summary


# ----------------------------------------------------------------------------------------------------------- outdoor

def snap_outdoor_project(project: Path, out: Path) -> dict[str, Any]:
    import pickle

    from samcloud.drone.contracts import load_drone_config
    from samcloud.drone.qa_cad import check_dxf, check_ifc, count_consistency
    from samcloud.outdoor_model import buildings, civil, pavement, vegetation
    from samcloud.drone.run_environment import build_scene_outputs, write_cad_exports

    source = project / "products" / "environment"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name in OUTDOOR_CHECKPOINTS:
        if (source / "cache" / f"{name}.pkl").is_file():
            shutil.copy2(source / "cache" / f"{name}.pkl", cache / f"{name}.pkl")
    with (source / "cache" / "load.pkl").open("rb") as handle:
        frame = pickle.load(handle)[1]
    cfg = load_drone_config()
    scene, dxf, _qa = build_scene_outputs(project, cfg, cache, frame=frame)
    ifc_path, dxf_path = out / "outdoor.ifc", out / "outdoor.dxf"
    write_cad_exports(scene, dxf, frame, cfg, ifc_path, dxf_path)

    def counts_of(the_scene: Any) -> dict[str, Any]:
        elements, counts = list(the_scene.elements.values()), {}
        for getter in (buildings.category_counts, civil.category_counts, pavement.category_counts, vegetation.category_counts):
            counts.update(getter(elements))
        return counts

    def qa(dxf_file: Path, ifc_file: Path, the_scene: Any) -> dict[str, Any]:
        if not dxf_file.is_file() or not ifc_file.is_file():
            return {"missing": True}
        results = check_dxf(dxf_file, cfg) + check_ifc(ifc_file, cfg)
        if the_scene is not None:  # same rules as the chain's QA step (without the LAZ / GLB export validation)
            results += count_consistency(counts_of(the_scene), dxf_file, ifc_file)
        return {"passed": sum(bool(item.get("ok")) for item in results), "total": len(results),
                "failed": [item.get("rule") or item.get("name") for item in results if not item.get("ok")]}

    before_scene = None
    if (source / "cache" / "scene.pkl").is_file():
        with (source / "cache" / "scene.pkl").open("rb") as handle:
            before_scene = pickle.load(handle).get("scene")
    report = {"before": qa(source / "outdoor.dxf", source / "outdoor.ifc", before_scene), "after": qa(dxf_path, ifc_path, scene),
              "dxf": str(dxf_path), "ifc": str(ifc_path), "report": str(out / "snap_report.json")}
    (out / "qa_before_after.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m samcloud.cad_snap", description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--lines", type=Path, default=None, help="lines3d.npz (default: <project>/lines3d/lines3d.npz)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--level", default=None, help="indoor level id (default: every level with a clean plan)")
    parser.add_argument("--mode", choices=("auto", "indoor", "outdoor"), default="auto")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    project, out = args.project.resolve(), args.out.resolve()
    if out == project or project in out.parents:
        parser.error("--out must not lie inside the project (the project is only read)")
    out.mkdir(parents=True, exist_ok=True)
    _enable_overlay(out, args.lines)
    mode = args.mode
    if mode == "auto":
        mode = "outdoor" if (project / "products" / "environment" / "cache" / "site.pkl").is_file() else "indoor"
    if mode == "outdoor":
        summary: Any = snap_outdoor_project(project, out)
    else:
        levels = sorted(path for path in (project / "products" / "dxf").glob("*/ortho") if (path / "plan_model.json").is_file() and (path / "result.json").is_file())
        if args.level:
            levels = [path for path in levels if path.parent.name == args.level]
        if not levels:
            parser.error("no indoor level with result.json + plan_model.json found")
        summary = [snap_indoor_level(project, level, out) for level in levels]
    (out / "cad_snap_run.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
