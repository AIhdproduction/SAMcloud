# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor zone of a scan or combined photo capture: a nested site project in the frame of the storey plans, and its elements for the building IFC.

The site project (``products/scan_cad/outdoor``) holds the outdoor cloud in metres in the rotated plan frame, so the site
plan DXF, the storey plans and the one IFC share their coordinates without any later fit."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.dxf.las_source import Frame, iter_source_chunks
from samcloud.scan_cad.levels import terrain_height
from samcloud.scan_cad.project import MANIFEST, OUTDOOR, SCAN_VIEWS, SITE_STATE, clouds_dir, file_stamp, is_combined, is_scan_project, read_site_state, same_stamp, site_problem

SITE_KINDS = ("terrain", "tree", "shrub", "site_wall", "fence", "pavement", "curb", "marking", "manhole", "vegetation_area")
"""Site elements merged into the building.  The facade is the outer face of the storey walls, a second building shell from
the outdoor zone would duplicate it; a roof the scanner never saw is left out."""
OUTSIDE_KINDS = ("furniture", "stair")  # merged when they stand outside the house
FLOATING_M = 1.0  # a neighbouring building whose base is higher above the ground around it was not seen completely
GROUND_REACH_M = 3.0
FRONT_RATIO = 2.5  # height to depth: a garage has 1, a detached house up to 2
OWN_FRONT_SHARE = 0.25  # of a building of the outside that lies on the house of the storeys
CARRIER_M = 1.0  # a railing stands at the edge of what carries it, a balcony reaches a little further
SCRAP_SHARE, GROUND_GAP_M = 0.05, 2.0  # smaller pieces of ground, further away from the house, are scraps seen through a gap
THREAD_M = 1.0  # narrower ground joins nothing: long thin triangles of the terrain reach towards scraps
PLACES = ("vertices", "footprint", "axis", "outline", "center", "position", "start", "trunk_xy")
GRID_M = 0.03  # outdoor working cloud
MIN_POINTS = 50_000
SLOPED_SHARE = 0.5  # of the house under sloped ceilings: they are its roof
OWN_ROOF = "own_roof.json"  # beside the manifest
HOUSE_GROWN_M2 = 5.0  # a storey that adds more to the outline of the house needs new surroundings
FACADE_GREEN_M = 0.5  # climbing plants and scan noise on the outer face


def site_project(project: Path | str) -> Path:
    return clouds_dir(project) / OUTDOOR


def has_site(project: Path | str, plans: list[Any] | None = None) -> bool:
    """The outdoor chain has a result of the present outdoor cloud (and of the frame of ``plans``), and the capture still
    shows both sides.  The result of an earlier run stays on disk, but belongs to no drawing any more."""
    if not (is_scan_project(project) or is_combined(project)) or not (
        site_project(project) / "products" / "environment" / "cache" / "scene.pkl"
    ).is_file():
        return False
    state = read_site_state(project)
    if not state:
        return is_scan_project(project)  # made before the state was written
    return bool(state.get("done")) and same_stamp(state.get("cloud"), _cloud_stamp(project)) and (
        not plans or not is_combined(project) or _same_frame(state.get("frame"), plan_frame_of(plans[0])))


def site_left_over(project: Path | str) -> bool:
    """Do the site plan and site model of the project belong to an earlier calculation?  A drone project has its own chain."""
    from samcloud.bim.building_export import level_plan_models

    project = Path(project)
    if is_scan_project(project) or is_combined(project):
        return not has_site(project, level_plan_models(project))
    # combined once, now classified as one side only
    return (clouds_dir(project) / MANIFEST).is_file() and not (project / "products" / "environment").is_dir()


def _outdoor_source(project: Path | str) -> Path:
    return clouds_dir(project) / f"{OUTDOOR}.{'ply' if is_combined(project) else 'las'}"


def _cloud_stamp(project: Path | str) -> list[int] | None:
    source = _outdoor_source(project)
    return file_stamp(source) if source.is_file() else None


def _frame_values(frame: Frame) -> list[float]:
    return [float(value) for value in (*np.ravel(frame.origin), frame.scale_factor, *np.ravel(frame.rotation))]


def _same_frame(stored: Any, frame: Frame) -> bool:
    return isinstance(stored, list) and len(stored) == 13 and bool(np.allclose(stored, _frame_values(frame), atol=1e-4))


def _note_state(project: Path | str, **values: Any) -> None:
    path = clouds_dir(project) / SITE_STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps({**read_site_state(project), **values}), encoding="utf-8")
    os.replace(temporary, path)


def _outdoor_cloud(project: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Coordinates, LAS codes and 8 bit colours of the outdoor zone; None when it is too small to model."""
    source = _outdoor_source(project)
    if not source.is_file():
        raise FileNotFoundError(f"{source}: split the scan into storeys first ({MANIFEST})")
    chunks = list(iter_source_chunks(source, 2_000_000))
    if sum(map(len, chunks)) < MIN_POINTS:
        return None
    colour = np.concatenate([np.column_stack((part.red, part.green, part.blue)) for part in chunks])
    return (np.concatenate([np.column_stack((part.x, part.y, part.z)) for part in chunks]),
            np.concatenate([np.asarray(part.classification) for part in chunks]),
            (colour >> 8 if colour.max(initial=0) > 255 else colour).astype(np.uint8))


def write_site_project(project: Path, frame: Frame, units_per_metre: float = 1.0) -> Path | None:
    """Write the nested site project from the outdoor cloud; None without an outdoor zone."""
    from shapely import contains_xy, prepare

    from samcloud.bim.building_export import level_plan_models
    from samcloud.engine.ply_io import write_classified_ply
    from samcloud.scan.open_air import HOUSE_M, plants_and_fences

    plans = level_plan_models(project)
    _note_state(project, done=False, problem="", cloud=_cloud_stamp(project), frame=_frame_values(frame), house=_house(plans, -math.inf).wkt)
    cloud = _outdoor_cloud(project)
    if cloud is None:
        return None
    xyz, classes, colour = cloud
    xyz = frame.to_local(xyz) / units_per_metre
    cells = np.floor((xyz - xyz.min(axis=0)) / GRID_M).astype(np.int64)
    size = cells.max(axis=0) + 1
    _, keep = np.unique((cells[:, 0] * size[1] + cells[:, 1]) * size[2] + cells[:, 2], return_index=True)
    codes = json.loads((CONFIG_DIRECTORY / "classes.json").read_text(encoding="utf-8"))["las_codes"]["outdoor"]
    internal = np.full(256, codes.index(1) if 1 in codes else 0, dtype=np.uint8)
    for index in range(len(codes) - 1, 0, -1):
        internal[codes[index]] = index
    facade = (6, 100, 103, 104)  # belongs to the storeys: no second building shell from its outer face
    if not is_combined(project):
        internal[list(facade)] = 0
    ground = terrain_height(xyz, classes)
    _write_own_roof(project, xyz, classes, plans, float(xyz[:, 2].min()) if ground is None else ground)
    house = _house(plans, -math.inf if ground is None else ground)
    if not is_combined(project):  # what a station in the yard, taken for an indoor one, called furniture or a door
        around = house.buffer(HOUSE_M)
        prepare(around)
        classes = classes.copy()
        for code, rows in plants_and_fences(xyz[keep], classes[keep], ~contains_xy(around, xyz[keep, 0], xyz[keep, 1])).items():
            classes[keep[rows]] = code
    if not house.is_empty:  # the storeys model everything inside the house; a green facade is no row of trees
        near = house.buffer(FACADE_GREEN_M)
        prepare([house, near])
        own = np.isin(classes[keep], (3, 4, 5, *facade))  # a photo capture keeps the buildings next door
        x, y = xyz[keep, 0], xyz[keep, 1]
        keep = keep[~(contains_xy(house, x, y) | own & contains_xy(near, x, y))]
    target = site_project(project)
    (target / "products" / "classified").mkdir(parents=True, exist_ok=True)
    target.joinpath(*SCAN_VIEWS).write_text(json.dumps({"stations": []}), encoding="utf-8")  # scan marker: real metres
    write_classified_ply(target / "products" / "classified" / "classified.ply", xyz[keep], colour[keep], internal[classes[keep]])
    return target


def _write_own_roof(project: Path, xyz: np.ndarray, classes: np.ndarray, plans: list[Any], ground: float) -> None:
    """Measure the roof over the storeys (:mod:`samcloud.scan_cad.own_roof`); a failure only costs the roof."""
    from samcloud.scan_cad.own_roof import build_own_roof

    storeys = [(outline, plan.floor_z / plan.units_per_metre) for plan in plans if not (outline := _house([plan], -math.inf)).is_empty]
    try:
        roof, reason = build_own_roof(xyz, classes, storeys, ground)
    except Exception as error:  # noqa: BLE001 - the surroundings stand without it
        roof, reason = None, f"{type(error).__name__}: {error}"
    print(f"Roof of the building: {'made' if roof is not None else reason}", flush=True)
    (clouds_dir(project) / OWN_ROOF).write_text(
        json.dumps({"reason": reason, "element": None if roof is None else roof.model_dump(mode="json")}), encoding="utf-8")


def own_roof(project: Path | str) -> Any:
    """Roof of the building measured in the present run (plan frame, metres), None without one."""
    from samcloud.bim.core.model import BuildingElement

    try:
        data = json.loads((clouds_dir(project) / OWN_ROOF).read_text(encoding="utf-8"))["element"]
        return BuildingElement.model_validate(data) if data else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError) as error:
        print(f"WARNING: the measured roof cannot be read: {error}", flush=True)
        return None


def _add_own_roof(scene: Any, project: Path | str, outline: Any, plans: list[Any] = ()) -> bool:
    """Give the building of the storeys its measured roof, unless the storeys already bring one: ceilings that slope over
    most of the house (``outline``) follow the roof from inside, a second skin above them would double it."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.bim.core.model import CeilingElement, WallElement
    from samcloud.scan_cad.own_roof import walls_to_the_roof

    roof = own_roof(project)
    house = next(iter(scene.buildings), None)
    sloped = unary_union([Polygon(element.params.outline).buffer(0) for element in scene.elements.values()
                          if isinstance(element, CeilingElement) and element.params.plane_normal is not None])
    if roof is None or house is None or sloped.intersection(outline).area > SLOPED_SHARE * outline.area:
        return False
    walls = [(np.asarray(wall.params.start, dtype=float), np.asarray(wall.params.end, dtype=float), wall.params.thickness,
              scene.storeys[wall.storey_id].elevation + wall.params.base_offset + wall.params.height)
             for wall in scene.elements.values() if isinstance(wall, WallElement) and wall.storey_id in scene.storeys]
    storeys = [(_house([plan], -math.inf), plan.floor_z / plan.units_per_metre) for plan in plans]
    roof = walls_to_the_roof(roof, walls, storeys)
    slabs = [{**slab, "id": f"{house}-{slab['id']}"} for slab in getattr(roof.params, "roof_slabs", None) or []]
    scene.add(roof.model_copy(update={"id": house, "building_id": None, "params": roof.params.model_copy(update={"roof_slabs": slabs})}))
    return True


def _house(plans: list[Any], ground: float) -> Any:
    """Outline of the storeys that do not lie below the ground."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    return unary_union([Polygon(np.asarray(room.polygon["exterior"]) / plan.units_per_metre).buffer(0.2, join_style=2) for plan in plans
                        if plan.floor_z / plan.units_per_metre > ground - 2.0 for room in plan.rooms if len(room.polygon["exterior"]) >= 3])


def plan_frame_of(plan: Any) -> Frame:
    """Frame from the project coordinates to the units of a storey plan."""
    return Frame(np.asarray(plan.frame["origin"]), float(plan.frame["scale_factor"]), np.asarray(plan.frame["rotation"]))


def run_site(project: Path, *, resume: bool = False, review: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the outdoor chain on the site project in its own process (its memory is returned before the merge)."""
    from samcloud.core.configuration import CONFIG_OVERLAY_ENV

    target = site_project(project)
    environment = {**os.environ, CONFIG_OVERLAY_ENV: str(CONFIG_DIRECTORY / "scan_profile.yaml")}
    options = ["--ai-review", "0"]
    if review is not None and review.get("ai_review") is not False:  # the settings of the run decide, as for the storeys
        options = [part for key in ("ai_review", "ai_provider", "ai_model") if (value := review.get(key)) not in (None, "")
                   for part in (f"--{key.replace('_', '-')}", str(int(value)) if isinstance(value, bool) else str(value))]
    _note_state(project, done=False, problem="not finished")  # stays when the chain ends early
    code = subprocess.run([sys.executable, "-m", "samcloud.drone.run_environment", "--project", str(target), *options,
                           *(() if resume else ("--no-resume",))], env=environment).returncode
    if code:
        raise RuntimeError(f"the calculation of the outside ended early (exit code {code})")
    steps = json.loads((target / "products" / "environment" / "state.json").read_text(encoding="utf-8"))["steps"]
    failed = {name: step.get("error") for name, step in steps.items() if step.get("status") == "failed"}
    if "scene" in failed or "export" in failed:
        raise RuntimeError(f"The outdoor zone failed: {failed}")
    _note_state(project, done=True, cloud=_cloud_stamp(project), problem="; ".join(f"{name}: {error}" for name, error in failed.items()))
    return {"failed_steps": failed}


def site_wanted(project: Path | str, plans: list[Any]) -> bool:
    """Must the surroundings of a combined capture be made (again) for these storey plans?  An attempt that failed with the
    same input is not repeated."""
    from shapely import from_wkt

    if not plans or not is_combined(project):
        return False
    state = read_site_state(project)
    if not same_stamp(state.get("cloud"), _cloud_stamp(project)) or not _same_frame(state.get("frame"), plan_frame_of(plans[0])):
        return True
    known = from_wkt(state["house"]) if state.get("house") else None
    return known is None or _house(plans, -math.inf).difference(known).area > HOUSE_GROWN_M2


def build_site(project: Path, review: dict[str, Any] | None = None) -> dict[str, Any]:
    """Outside of a capture with both sides: site model in the frame of the storeys, its review, then one IFC and the
    drawings with both.  ``status`` "failed" keeps the storeys; ``warnings`` are what the user must know although the
    files are written."""
    from samcloud.assistant import limit_wait
    from samcloud.bim.building_export import export_building_ifc, level_plan_models
    from samcloud.dxf.ai_review import run_override
    from samcloud.scan_cad.drawing import write_site_drawings

    review = review or {}
    started, clock, waited = datetime.now(timezone.utc), time.monotonic(), limit_wait.run_waited(project)
    result: dict[str, Any] = {"level": "site", "status": "completed", "started_at": started.isoformat(), "ai_review": {}, "warnings": []}
    try:
        plans = level_plan_models(project)
        if not plans:
            raise RuntimeError("no storey plan to place the outside at")
        if write_site_project(project, plan_frame_of(plans[0]), plans[0].units_per_metre) is None:
            result["reason"] = "too few points outside"
        else:
            run_site(project, review={**review, "ai_review": run_override(review.get("ai_review"), project)})
            steps = json.loads((site_project(project) / "products" / "environment" / "state.json").read_text(encoding="utf-8"))["steps"]
            result["ai_review"] = (steps.get("ai_review") or {}).get("outputs") or {}
            if problem := site_problem(project):
                result["reason"] = problem
                result["warnings"].append(f"The surroundings are incomplete: {problem}")
    except Exception as error:  # noqa: BLE001 - the storeys are finished and stay
        result.update(status="failed", reason=f"{type(error).__name__}: {error}")
        _note_state(project, done=False, problem=result["reason"])
    try:  # also without an outside: files of an earlier run must not keep its surroundings
        building = export_building_ifc(project) or {}
        if not building.get("written") and result["status"] == "completed":  # say so instead of a silent "completed"
            result.update(status="failed", reason=str(building.get("reason") or "no building IFC"))
        write_site_drawings(project)
    except Exception as error:  # noqa: BLE001
        result.update(status="failed", reason="; ".join(filter(None, (result.get("reason"), f"{type(error).__name__}: {error}"))))
    waited = limit_wait.run_waited(project) - waited
    return {**result, "finished_at": datetime.now(timezone.utc).isoformat(), "total_seconds": round(time.monotonic() - clock - waited, 1),
            **({"limit_wait_seconds": round(waited, 1)} if waited else {})}


def _outside(element: Any, house: Any) -> bool:
    """Does the element stand outside the house?"""
    from shapely.geometry import Point

    params = element.params
    vertices = getattr(params, "vertices", None)
    place = np.asarray(vertices, dtype=float).mean(axis=0) if vertices else next(
        (value for name in ("center", "position", "start") if (value := getattr(params, name, None)) is not None), None)
    return place is not None and not house.contains(Point(float(place[0]), float(place[1])))


def _on_ground(building: Any, terrain: np.ndarray) -> bool:
    """Was the building seen down to the ground?  From the street often only a roof behind a hedge is: that would float."""
    vertices = np.asarray(building.params.vertices, dtype=float)
    if not len(vertices) or not len(terrain):
        return False
    centre = vertices[:, :2].mean(axis=0)
    reach = np.hypot(*(vertices[:, :2] - centre).T).max() + GROUND_REACH_M
    around = terrain[np.hypot(*(terrain[:, :2] - centre).T) <= reach, 2]
    return bool(len(around) and vertices[:, 2].min() <= np.median(around) + FLOATING_M)


def _only_a_front(building: Any, house: Any) -> bool:
    """A tall thin slab is the front of a building whose depth nobody saw; one that covers the own house is its front."""
    from shapely.geometry import MultiPoint

    vertices = np.asarray(building.params.vertices, dtype=float)
    if len(vertices) < 3:
        return True
    outline = MultiPoint(vertices[:, :2]).minimum_rotated_rectangle
    if outline.geom_type != "Polygon":
        return True
    sides = np.linalg.norm(np.diff(np.asarray(outline.exterior.coords)[:3], axis=0), axis=1)
    return bool(np.ptp(vertices[:, 2]) > FRONT_RATIO * sides.min() or outline.intersection(house).area > OWN_FRONT_SHARE * outline.area)


def _floats(element: Any, terrain: np.ndarray, carriers: Any) -> bool:
    """Does a fence or wall hang in the air?  What stands on a building (``carriers``: their outlines) may be high."""
    from shapely.geometry import LineString, Polygon

    params = element.params
    axis = getattr(params, "axis", None)
    if not axis and not getattr(params, "footprint", None):
        return False
    path = np.asarray(axis or params.footprint, dtype=float)
    if getattr(params, "base_z_axis", None):
        bottom = float(np.median(params.base_z_axis))
    elif getattr(params, "bottom_z", None):
        bottom = float(np.median(params.bottom_z))
    elif path.shape[1] > 2:
        bottom = float(np.median(path[:, 2]) - params.height)
    elif getattr(params, "base_z", None) is not None:
        bottom = float(params.base_z)
    else:
        return False
    around = terrain[np.hypot(*(terrain[:, :2] - path[:, :2].mean(axis=0)).T) <= np.ptp(path[:, :2], axis=0).max() / 2.0 + GROUND_REACH_M, 2]
    if not len(around) or bottom <= around.max() + FLOATING_M:
        return False
    line = LineString(path[:, :2]) if axis else Polygon(path[:, :2]).exterior
    return carriers.is_empty or line.intersection(carriers).length < 0.5 * line.length


def _sorted_out(outdoor: Any, house: Any, scanned: bool = False) -> tuple[set[str], set[str]]:
    """(ids of the neighbouring buildings to show, ids of what is left out of model and drawings): buildings of which only
    a front or the upper part was seen, a second shell of the own ``house``, fences and walls in the air (not in a laser scan: it
    measured the railing of a footbridge or a wall behind a hidden yard where it is; photos invent such pieces)."""
    from shapely.ops import unary_union

    from samcloud.assistant.domains.outdoor_edits import mesh_footprint
    from samcloud.bim.core.model import BuildingElement, ElementKind, TerrainElement

    terrain = np.concatenate([np.asarray(e.params.vertices, dtype=float) for e in outdoor.elements.values()
                              if isinstance(e, TerrainElement) and e.params.vertices] or [np.empty((0, 3))])
    buildings = {key: element for key, element in outdoor.elements.items() if isinstance(element, BuildingElement)}
    neighbours = {key for key, element in buildings.items()
                  if _outside(element, house) and _on_ground(element, terrain) and not _only_a_front(element, house)}
    left_out = set(buildings) - neighbours
    left_out |= {key for key, element in outdoor.elements.items() if element.building_id in left_out}
    carriers = unary_union([house, *(outline for key in neighbours if (outline := mesh_footprint(buildings[key])) is not None)]).buffer(CARRIER_M)
    left_out |= {key for key, element in outdoor.elements.items()
                 if not scanned and ElementKind(element.kind).value in ("fence", "site_wall") and element.building_id is None and _floats(element, terrain, carriers)}
    return neighbours, left_out


def _site_ground(outdoor: Any, house: Any, scanned: bool = False) -> tuple[Any, np.ndarray, np.ndarray, set[str]]:
    """``(area, vertices, triangles, ids)``: the area of the connected ground without far scraps, the strip that is missing between it
    and the ``house`` (the wall hid it; heights of the ground beside it), and the elements that stand on no ground of the area.
    A laser scan (``scanned``) measured its scraps: they and what stands there stay."""
    import shapely
    from scipy.spatial import cKDTree

    from samcloud.bim.core.model import ElementKind

    none = shapely.Polygon(), np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), set()
    corners = [np.asarray(e.params.vertices, dtype=float)[np.asarray(e.params.triangles, dtype=np.int64)] for e in outdoor.elements.values()
               if ElementKind(e.kind).value in ("terrain", "pavement") and e.params.triangles]
    if not corners or house.is_empty:
        return none
    shapes = np.concatenate(corners)
    ground = shapely.union_all(shapely.polygons(shapes[:, :, :2]).tolist()).buffer(0.05, join_style=2)
    under = {e.id: shapely.MultiPoint(np.asarray(e.params.vertices, dtype=float)[:, :2]).convex_hull for e in outdoor.elements.values()
             if ElementKind(e.kind).value == "building" and len(getattr(e.params, "vertices", None) or [])}
    wide = shapely.get_parts(shapely.union_all([ground, *under.values()]).buffer(-THREAD_M / 2))  # the ground runs on under a building
    scraps = shapely.Polygon()
    if len(wide) > 1 and not scanned:
        far = (shapely.area(wide) < SCRAP_SHARE * shapely.area(wide).max()) & (shapely.distance(wide, house) > GROUND_GAP_M)
        hanging = shapely.get_parts(ground.difference(shapely.union_all(wide[~far]).buffer(THREAD_M)))
        scraps = shapely.union_all(wide[far])
        ground = ground.difference(shapely.union_all(hanging[shapely.distance(hanging, scraps) <= GROUND_GAP_M]))
    pieces = shapely.get_parts(ground)
    largest = max(piece.area for piece in pieces)
    area = shapely.union_all([piece for piece in pieces if scanned or piece.area >= SCRAP_SHARE * largest or piece.distance(house) <= GROUND_GAP_M])
    reach = area.buffer(GROUND_GAP_M)
    shapely.prepare(reach)
    alone = set()
    for element in outdoor.elements.values():
        place = next((np.atleast_2d(np.asarray(value, dtype=float))[:, :2].mean(axis=0) for name in PLACES
                      if (value := getattr(element.params, name, None)) is not None and len(value)), None)
        if place is not None and not scanned and ElementKind(element.kind).value not in ("terrain", "pavement") and (
                scraps.intersects(under[element.id]) if element.id in under else not reach.contains(shapely.Point(place))):
            alone.add(element.id)
    alone |= {element.id for element in outdoor.elements.values() if element.building_id in alone}
    both = shapely.union_all([area, house])
    gap = both.buffer(GROUND_GAP_M).buffer(-GROUND_GAP_M).intersection(house.buffer(2 * GROUND_GAP_M)).difference(both.buffer(0.01))
    points = shapes.reshape(-1, 3)
    points = points[shapely.contains_xy(area.buffer(0.1), points[:, 0], points[:, 1])]
    vertices, triangles = [], []
    for part in shapely.get_parts(gap):
        if part.geom_type == "Polygon" and part.area >= 0.05:
            for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(part.segmentize(0.5))):
                triangles.append(range(len(vertices), len(vertices) + 3))
                vertices += list(shapely.geometry.polygon.orient(triangle).exterior.coords)[:3]
    if not vertices:
        return area, none[1], none[2], alone
    places = np.asarray(vertices, dtype=float)[:, :2]
    distance, index = cKDTree(points[:, :2]).query(places, k=min(4, len(points)))
    distance, index = distance.reshape(len(places), -1), index.reshape(len(places), -1)
    weight = 1.0 / np.maximum(distance, 0.05)
    height = (points[index, 2] * weight).sum(axis=1) / weight.sum(axis=1)
    return area, np.column_stack([places, height]), np.asarray(triangles, dtype=np.int64), alone


def shown_site(project: Path | str, plans: list[Any]) -> tuple[set[str], Any, np.ndarray]:
    """What the combined model shows, for the drawings of the site: ``(ids it leaves out, area of its ground, faces of the ground
    added beside the house)``."""
    from samcloud.assistant.domains.outdoor_scene import load_pipeline_scene

    outdoor = load_pipeline_scene(site_project(project))
    house = _house(plans, _ground_height(outdoor))
    scanned = is_scan_project(project)
    area, vertices, triangles, alone = _site_ground(outdoor, house, scanned)
    return _sorted_out(outdoor, house, scanned)[1] | alone, area, vertices[triangles]


def _ground_height(outdoor: Any) -> float:
    from samcloud.bim.core.model import TerrainElement

    heights = [np.asarray(e.params.vertices)[:, 2] for e in outdoor.elements.values() if isinstance(e, TerrainElement) and e.params.vertices]
    return float(np.median(np.concatenate(heights))) if heights else -math.inf


def add_site_elements(scene: Any, project: Path | str, plans: list[Any]) -> dict[str, int]:
    """Add the site elements of the outdoor zone to the combined building ``scene``; {} without an outdoor result."""
    from shapely import contains_xy, prepare

    from samcloud.assistant.domains.outdoor_scene import load_pipeline_scene
    from samcloud.bim.core.model import ElementKind

    if not has_site(project, plans):
        return {}
    outdoor = load_pipeline_scene(site_project(project))
    site = next(iter(scene.sites.values()))
    # the ground ends at the house, but passes over basements that reach further
    house = _house(plans, _ground_height(outdoor))
    prepare(house)
    counts: dict[str, int] = {}
    scanned = is_scan_project(project)
    neighbours, left_out = _sorted_out(outdoor, house, scanned)
    area, strip, strip_triangles, alone = _site_ground(outdoor, house, scanned)
    neighbours -= alone
    prepare(area)
    if left_out:
        kinds = [ElementKind(outdoor.elements[key].kind).value for key in left_out]
        print("Left out (only a front or upper part seen, or nothing below): " + ", ".join(f"{kinds.count(kind)} {kind}" for kind in sorted(set(kinds))), flush=True)
    if _add_own_roof(scene, project, house, plans):
        counts["roof"] = 1
    for element in outdoor.elements.values():
        kind = ElementKind(element.kind).value
        if element.id in alone or element.id in left_out and kind in ("fence", "site_wall"):
            continue
        if element.id in neighbours or element.building_id in neighbours:  # another building of the capture, complete
            if element.building_id in outdoor.buildings and element.building_id not in scene.buildings:
                scene.buildings[element.building_id] = outdoor.buildings[element.building_id].model_copy(update={"site_id": site.id})
            scene.add(element.model_copy(update={"site_id": site.id, "storey_id": None}))
            counts[kind] = counts.get(kind, 0) + 1
            continue
        if kind not in SITE_KINDS and not (kind in OUTSIDE_KINDS and _outside(element, house)):
            continue
        if kind in ("terrain", "pavement") and element.params.triangles:
            vertices, triangles = np.asarray(element.params.vertices, dtype=float), np.asarray(element.params.triangles, dtype=np.int64)
            centre = vertices[triangles].mean(axis=1)
            triangles = triangles[~contains_xy(house, centre[:, 0], centre[:, 1]) & (area.is_empty | contains_xy(area, centre[:, 0], centre[:, 1]))]
            if not len(triangles):
                continue
            if kind == "terrain" and len(strip_triangles):
                triangles, vertices = np.concatenate([triangles, strip_triangles + len(vertices)]), np.concatenate([vertices, strip])
                strip_triangles = strip_triangles[:0]  # once
            used, inverse = np.unique(triangles, return_inverse=True)
            element = element.model_copy(update={"params": element.params.model_copy(update={
                "vertices": [tuple(row) for row in vertices[used].tolist()], "triangles": [tuple(row) for row in inverse.reshape(-1, 3).tolist()]})})
        scene.add(element.model_copy(update={"site_id": site.id, "building_id": None, "storey_id": None}))
        counts[kind] = counts.get(kind, 0) + 1
    return counts
