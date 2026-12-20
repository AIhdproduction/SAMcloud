# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor adapter: snap the drone scene inputs (pavement, curbs, edge fit, buildings, site walls, fences) once.

Called from ``samcloud.drone.run_environment.build_scene_outputs`` on in-memory copies of the step checkpoints, before
the pavement elements, the IFC scene and every DXF builder run, so ``outdoor.dxf`` and ``outdoor.ifc`` come from the same
snapped geometry.  The TIN (terrain step) is not re-triangulated; its breaklines keep the unsnapped position.

Elements are the straight runs of every curb axis (faces at +-width/2), pavement ring, building footprint (z range up to
the eaves, vertical corner lines count), site wall axis (faces at +-thickness/2) and fence axis.
"""

from __future__ import annotations

from dataclasses import replace
import logging
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from samcloud.cad_snap.config import CadSnapSettings, load_cad_snap_settings
from samcloud.cad_snap.field import DisplacementField, band_for, bands_touching, problem_area
from samcloud.cad_snap.lines import Lines3D, load_lines3d, quality_mask, with_class_codes
from samcloud.cad_snap.match import SnapDecision, SnapElement, match_elements, try_element
from samcloud.cad_snap.report import build_report, write_report

_LOGGER = logging.getLogger(__name__)
CURB_WIDTH_M = 0.12
PAVING_CLASSES = {"road": 11, "sidewalk": 73, "path": 73}  # SAMcloud outdoor class of each pavement kind
# A paving border separates its own surface from a different one: these are the possible neighbours (road, sidewalk,
# curb, ground, low vegetation, outdoor wall, fence, building, manhole).
BORDER_NEIGHBOURS = (11, 73, 74, 2, 3, 72, 77, 6, 75)


def straight_runs(points: Any, *, closed: bool, max_angle_deg: float, min_length: float, tolerance: float) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Straight runs (start, end, z_min, z_max) of a polyline: Douglas-Peucker key points, merged while the direction holds."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or len(array) < 2:
        return []
    if array.shape[1] == 2:
        array = np.column_stack((array, np.zeros(len(array))))
    if closed and not np.allclose(array[0, :2], array[-1, :2]):
        array = np.vstack((array, array[:1]))
    keys = _douglas_peucker(array[:, :2], tolerance)
    xy = array[:, :2]
    cos_limit = math.cos(math.radians(max_angle_deg))
    runs: list[tuple[np.ndarray, np.ndarray, float, float]] = []

    def close(first: int, last: int) -> None:
        if float(np.linalg.norm(xy[last] - xy[first])) >= min_length:
            z = array[first:last + 1, 2]
            runs.append((xy[first].copy(), xy[last].copy(), float(z.min()), float(z.max())))

    def straight(first: int, middle: int, last: int) -> bool:
        a, b = xy[middle] - xy[first], xy[last] - xy[middle]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na <= 0 or nb <= 0 or float(a @ b) / (na * nb) < cos_limit:
            return False
        chord = xy[last] - xy[first]
        length = float(np.linalg.norm(chord))
        offsets = (xy[first:last + 1] - xy[first]) @ np.asarray((-chord[1], chord[0])) / max(length, 1e-12)
        return float(np.max(np.abs(offsets))) <= tolerance

    start, previous = keys[0], keys[0]
    for key in keys[1:]:
        if previous != start and not straight(start, previous, key):
            close(start, previous)
            start = previous
        previous = key
    close(start, previous)
    return runs


def _douglas_peucker(xy: np.ndarray, tolerance: float) -> list[int]:
    keep = {0, len(xy) - 1}
    stack = [(0, len(xy) - 1)]
    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        chord = xy[last] - xy[first]
        length = float(np.linalg.norm(chord))
        segment = xy[first + 1:last] - xy[first]
        distance = np.abs(segment @ np.asarray((-chord[1], chord[0]))) / length if length > 0 else np.linalg.norm(segment, axis=1)
        index = int(np.argmax(distance))
        if float(distance[index]) > tolerance:
            middle = first + 1 + index
            keep.add(middle)
            stack.extend(((first, middle), (middle, last)))
    return sorted(keep)


def _runs_to_elements(prefix: str, kind: str, runs: list[tuple[np.ndarray, np.ndarray, float, float]], *, faces: tuple[float, ...] = (0.0,),
                      z_pad: tuple[float, float] = (0.0, 0.0), meta: dict[str, Any] | None = None,
                      skipped: list[SnapDecision] | None = None) -> list[SnapElement]:
    elements = []
    for number, (start, end, z_low, z_high) in enumerate(runs, start=1):
        key = f"{kind}:{prefix}:{number}"
        element = try_element(skipped, key, kind, lambda: SnapElement.from_segment(
            key, kind, start, end, faces=faces, z_range=(z_low - z_pad[0], z_high + z_pad[1]), meta=dict(meta or {})))
        if element is not None:
            elements.append(element)
    return elements


def _edge_tops(points: np.ndarray, along: np.ndarray) -> list[float]:
    """Highest vertex at each end of a footprint edge (= eave heights; the lower one is the eave on a gable side too)."""
    low, high = float(along.min()), float(along.max())
    ends = [along <= low + 0.10, along >= high - 0.10]  # every vertex stacked over each footprint corner
    return [float(points[mask, 2].max()) for mask in ends]


def _params(element: Any) -> Any:
    return getattr(element, "params", None)


def collect_elements(pave: dict[str, Any] | None, buildings: Iterable[Any], site: Iterable[Any], settings: CadSnapSettings,
                     skipped: list[SnapDecision] | None = None) -> list[SnapElement]:
    """All snap elements of the outdoor checkpoints (local metres); degenerate ones go to ``skipped`` with a reason."""
    from samcloud.bim.core.model import BuildingElement

    elements: list[SnapElement] = []

    def runs(points: Any, kind: str, closed: bool) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
        type_settings = settings.type(kind)
        return straight_runs(points, closed=closed, max_angle_deg=type_settings.run_max_angle_deg, min_length=type_settings.run_min_length_m, tolerance=0.03)

    curb_widths = {}
    for item in site:
        if type(item).__name__ == "CurbElement":
            curb_widths[str(item.id)] = float(item.params.width)
    if pave:
        for curb in pave.get("curbs") or ():
            width = next((value for key, value in curb_widths.items() if key.endswith(f"-{curb.curb_id}") or key == str(curb.curb_id)), CURB_WIDTH_M)
            side = int(getattr(curb, "road_side", 0) or 0)  # +1: road left of the axis direction = on the +normal face
            road_face, back_face = ("*", 11), ("*", 73, 2, 3)
            meta = {} if side == 0 else {"face_classes": [back_face, road_face] if side > 0 else [road_face, back_face]}
            elements += _runs_to_elements(str(curb.curb_id), "curb", runs(curb.points, "curb", False), faces=(-0.5 * width, 0.5 * width), z_pad=(0.30, 0.10), meta=meta, skipped=skipped)
        for item in pave.get("polygons") or ():
            polygon = item.polygon
            parts = list(polygon.geoms) if hasattr(polygon, "geoms") else [polygon]
            for part_number, part in enumerate(parts):
                for ring_number, ring in enumerate([part.exterior, *part.interiors]):
                    prefix = f"{item.pavement_id}:{part_number}.{ring_number}"
                    # flat 2D rings: the height window is open; the edge must border the polygon's own surface class
                    own = PAVING_CLASSES.get(str(item.kind), 11)
                    meta = {"classes": [((own,), tuple(code for code in BORDER_NEIGHBOURS if code != own))], "kind": str(item.kind)}
                    elements += [replace(element, z_range=None) for element in _runs_to_elements(prefix, "paving", runs(np.asarray(ring.coords)[:, :2], "paving", True), meta=meta, skipped=skipped)]
    for item in buildings:
        if isinstance(item, BuildingElement) and _params(item) is not None and item.params.vertices:
            from samcloud.outdoor_model.buildings import _ring_from_mesh

            ring = _ring_from_mesh(item)
            vertices = np.asarray(item.params.vertices, dtype=float)
            for number, (a, b, low, _) in enumerate(runs(ring, "building_outline", True), start=1):
                # the wall top above this footprint edge (eave, or the gable / ridge on a gable side)
                direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
                relative = vertices[:, :2] - a
                along, across = relative @ direction, np.abs(relative @ np.asarray((-direction[1], direction[0])))
                above = (across <= 0.05) & (along >= -0.05) & (along <= float(np.linalg.norm(b - a)) + 0.05)
                top = float(vertices[above, 2].max()) if above.any() else float(vertices[:, 2].max())
                eave = min(_edge_tops(vertices[above], along[above])) if above.any() else top
                # the footprint follows the facade: the height window ends at the eave and horizontal lines must lie in
                # its lower part (horizontal_max_rel_z), so eave / gutter / roof-edge lines never move the outline
                key = f"building_outline:{item.id}:{number}"
                element = try_element(skipped, key, "building_outline", lambda: SnapElement.from_segment(
                    key, "building_outline", a, b, z_range=(low, eave), meta={"eave_z": eave, "wall_top_z": top, "facade_only": True}))
                if element is not None:
                    elements.append(element)
    for item in site:
        name, params = type(item).__name__, _params(item)
        if name == "SiteWallElement":
            if params.axis is not None and params.thickness:
                axis = np.column_stack((np.asarray(params.axis, float)[:, :2], np.full(len(params.axis), float(params.base_z))))
                found = runs(axis, "site_wall", False)
                top = float(max(params.top_z_axis)) if params.top_z_axis else float(params.top_z)
                half = 0.5 * float(params.thickness)
                elements += _runs_to_elements(str(item.id), "site_wall", [(a, b, low, top) for a, b, low, _ in found], faces=(-half, half), z_pad=(0.1, 0.1), skipped=skipped)
            elif params.footprint is not None:
                ring = np.asarray(params.footprint, float)[:, :2]
                found = runs(ring, "site_wall", True)
                elements += _runs_to_elements(str(item.id), "site_wall", [(a, b, float(params.base_z), float(params.top_z)) for a, b, _, _ in found], skipped=skipped)
        elif name == "FenceElement":
            axis = np.asarray(params.axis, float)
            low = float(min(params.bottom_z)) if params.bottom_z else float(axis[:, 2].min() - params.height)
            found = runs(axis, "fence", False)
            elements += _runs_to_elements(str(item.id), "fence", [(a, b, low, high) for a, b, _, high in found], z_pad=(0.1, 0.1), skipped=skipped)
    return elements


# --------------------------------------------------------------------------------------------------------------
# applying the field
# --------------------------------------------------------------------------------------------------------------

def _apply_points(field: DisplacementField, points: Any) -> Any:
    if points is None:
        return None
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return points
    moved = field.apply(array)
    if isinstance(points, np.ndarray):
        return moved
    return [tuple(float(value) for value in row) for row in moved]


def _move_element(element: Any, field: DisplacementField) -> Any:
    params = _params(element)
    if params is None:
        return element
    name = type(element).__name__
    update: dict[str, Any] = {}
    if name == "BuildingElement":
        update["vertices"] = [tuple(float(value) for value in row) for row in field.apply(np.asarray(params.vertices, float))]
    elif name == "WallElement":
        start, end = field.apply(np.asarray([params.start, params.end], float))
        update.update(start=(float(start[0]), float(start[1])), end=(float(end[0]), float(end[1])))
    else:
        for key in ("axis", "gutter_axis", "footprint", "outline", "points"):
            value = getattr(params, key, None)
            if value is not None and len(value) and np.asarray(value).ndim == 2:
                update[key] = _apply_points(field, value)
        if name == "MarkingElement" and getattr(params, "holes", None):
            update["holes"] = [_apply_points(field, ring) for ring in params.holes]
        for key in ("center", "trunk_xy"):
            value = getattr(params, key, None)
            if value is not None and name in ("ManholeElement",):
                update[key] = tuple(float(v) for v in field.apply(np.asarray(value, float)[None, :])[0])
    if not update:
        return element
    return element.model_copy(update={"params": params.model_copy(update=update)})


def _move_edge_fit(fit: Any, field: DisplacementField) -> Any:
    if fit is None:
        return None
    regions = {kind: [[field.apply_polygon(face) for face in faces] for faces in items] for kind, items in (fit.regions or {}).items()}
    chains = [replace(chain, pts=field.apply(chain.pts)) for chain in fit.chains]
    curbs = [replace(curb, line=replace(curb.line, pts=field.apply(curb.line.pts)), dense_xyz=field.apply(curb.dense_xyz)) for curb in fit.curbs]
    return replace(fit, regions=regions, chains=chains, curbs=curbs, _tree=None, _owner=None, _dense=None)


def apply_outdoor_field(field: DisplacementField, pave: dict[str, Any] | None, buildings: dict[str, Any] | None, site: dict[str, Any] | None) -> tuple[Any, Any, Any]:
    """Snapped shallow copies of the three checkpoints (inputs untouched)."""
    new_pave = None
    if pave is not None:
        new_pave = dict(pave)
        new_pave["polygons"] = [replace(item, polygon=field.apply_polygon(item.polygon)) for item in pave.get("polygons") or ()]
        new_pave["lawns"] = [field.apply_polygon(item) for item in pave.get("lawns") or ()]
        new_pave["curbs"] = [replace(curb, points=field.apply(curb.points)) for curb in pave.get("curbs") or ()]
        if pave.get("edge_fit") is not None:
            new_pave["edge_fit"] = _move_edge_fit(pave["edge_fit"], field)
    new_buildings = None if buildings is None else {**buildings, "elements": [_move_element(item, field) for item in buildings.get("elements", [])]}
    new_site = None if site is None else {**site, "elements": [_move_element(item, field) for item in site.get("elements", [])]}
    return new_pave, new_buildings, new_site


# --------------------------------------------------------------------------------------------------------------
# topology checks
# --------------------------------------------------------------------------------------------------------------

def _polygon_broken(before: Any, after: Any) -> bool:
    """True when a polygon that was valid became invalid, empty or changed its area by more than 20 %."""
    if before is None or before.is_empty or not before.is_valid:
        return False
    if after is None or after.is_empty or not after.is_valid:
        return True
    return before.area > 0 and not 0.8 <= after.area / before.area <= 1.25


def _ring_polygon(points: Any) -> Any:
    from shapely.geometry import Polygon

    array = np.asarray(points, dtype=float)
    return Polygon(array[:, :2]) if array.ndim == 2 and len(array) >= 3 and np.isfinite(array).all() else None


def _line_broken(before: Any, after: Any) -> bool:
    """True when a simple (non self-crossing) polyline became non-simple or changed its length by more than 20 %."""
    from shapely.geometry import LineString

    old, new = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if old.ndim != 2 or len(old) < 2:
        return False
    if new.shape != old.shape or not np.isfinite(new).all():
        return True
    line_old, line_new = LineString(old[:, :2]), LineString(new[:, :2])
    if line_old.length <= 0 or not line_old.is_simple:
        return False
    return not line_new.is_simple or not 0.8 <= line_new.length / line_old.length <= 1.25


def _broken_geometries(pave: Any, buildings: Any, site: Any, result: tuple[Any, Any, Any]) -> list[tuple[str, Any]]:
    """(label, original geometry) of every pavement polygon, curb, building, site wall or fence that the field broke."""
    from shapely.geometry import LineString

    broken: list[tuple[str, Any]] = []
    new_pave, new_buildings, new_site = result
    if pave and new_pave:
        for old, new in zip(pave.get("polygons") or (), new_pave.get("polygons") or (), strict=True):
            if _polygon_broken(old.polygon, new.polygon):
                broken.append((f"pavement {old.pavement_id}", problem_area(old.polygon, new.polygon, 0.15)))
        for old, new in zip(pave.get("curbs") or (), new_pave.get("curbs") or (), strict=True):
            if _line_broken(old.points, new.points):
                broken.append((f"curb {old.curb_id}", LineString(np.asarray(old.points, float)[:, :2])))
    for before, after in ((buildings, new_buildings), (site, new_site)):
        if not before or not after:
            continue
        for old, new in zip(before.get("elements", []), after.get("elements", []), strict=True):
            if _element_broken(old, new):
                broken.append((str(old.id), _element_geometry(old)))
    return [(label, geometry) for label, geometry in broken if geometry is not None and not geometry.is_empty]


def _element_geometry(element: Any) -> Any:
    from shapely.geometry import LineString

    name = type(element).__name__
    if name == "BuildingElement":
        from samcloud.outdoor_model.buildings import _ring_from_mesh

        return _ring_polygon(_ring_from_mesh(element))
    params = element.params
    if getattr(params, "footprint", None) is not None:
        return _ring_polygon(params.footprint)
    if getattr(params, "axis", None) is not None and len(params.axis) >= 2:
        return LineString(np.asarray(params.axis, float)[:, :2])
    return None


def _broken_surfaces(before: dict[str, Any] | None, after: dict[str, Any] | None) -> list[str]:
    if not before or not after:
        return []
    broken = [f"pavement {old.pavement_id}" for old, new in zip(before.get("polygons") or (), after.get("polygons") or (), strict=True)
              if _polygon_broken(old.polygon, new.polygon)]
    broken += [f"curb {old.curb_id}" for old, new in zip(before.get("curbs") or (), after.get("curbs") or (), strict=True)
               if _line_broken(old.points, new.points)]
    return broken


def _element_broken(old: Any, new: Any) -> bool:
    name = type(old).__name__
    if name == "BuildingElement":
        from samcloud.outdoor_model.buildings import _ring_from_mesh

        if not old.params.vertices:
            return False
        return _polygon_broken(_ring_polygon(_ring_from_mesh(old)), _ring_polygon(_ring_from_mesh(new)))
    if name == "SiteWallElement":
        footprint = old.params.footprint is not None and _polygon_broken(_ring_polygon(old.params.footprint), _ring_polygon(new.params.footprint))
        axis = old.params.axis is not None and _line_broken(old.params.axis, new.params.axis)
        return bool(footprint or axis)
    if name == "FenceElement":
        return _line_broken(old.params.axis, new.params.axis)
    return False


def _rollback_broken_elements(buildings: dict[str, Any] | None, site: dict[str, Any] | None, result: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], set[str]]:
    """Buildings, site walls and fences whose outline / axis broke get their original geometry back (one element each;
    a building's own wall elements follow it).  Returns the new checkpoints and the element-id prefixes rolled back."""
    new_pave, new_buildings, new_site = result
    rolled: set[str] = set()
    if buildings is not None and new_buildings is not None:
        old_items, new_items = list(buildings.get("elements", [])), list(new_buildings.get("elements", []))
        bad = {str(old.id) for old, new in zip(old_items, new_items, strict=True) if _element_broken(old, new)}
        if bad:
            new_items = [old if str(old.id) in bad or str(getattr(old, "building_id", None)) in bad else new
                         for old, new in zip(old_items, new_items, strict=True)]
            new_buildings = {**new_buildings, "elements": new_items}
            rolled |= {f"building_outline:{key}:" for key in bad}
    if site is not None and new_site is not None:
        old_items, new_items = list(site.get("elements", [])), list(new_site.get("elements", []))
        prefixes = {"SiteWallElement": "site_wall", "FenceElement": "fence"}
        bad_site = {str(old.id): prefixes.get(type(old).__name__, "") for old, new in zip(old_items, new_items, strict=True) if _element_broken(old, new)}
        if bad_site:
            new_items = [old if str(old.id) in bad_site else new for old, new in zip(old_items, new_items, strict=True)]
            new_site = {**new_site, "elements": new_items}
            rolled |= {f"{kind}:{key}:" for key, kind in bad_site.items()}
    return (new_pave, new_buildings, new_site), rolled


# --------------------------------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------------------------------

def lines_to_local(lines: Lines3D, frame: Any) -> tuple[Lines3D | None, str]:
    """Lines in the scene's local metres, decided ONLY by ``frame_kind`` of ``lines3d.json``: "lv95" or the scene's CRS key
    (``EPSG:<epsg>``) -> ``frame.from_lv95``.  Anything else (missing, "cloud_file", other CRS) -> (None, reason): no guessing."""
    kind = (lines.frame_kind or "").strip()
    if getattr(frame, "epsg", 2056) is None:
        if kind.lower() in {"local", "cloud_file"}:
            return lines.transformed(lambda xyz: xyz / frame.units_per_metre), f"{kind} -> local metres"
        return None, f"Local scenes need lines in the cloud frame, got {kind!r}"
    epsg = int(getattr(frame, "epsg", 2056))
    accepted = {"lv95", f"epsg:{epsg}", str(epsg)} if epsg == 2056 else {f"epsg:{epsg}", str(epsg)}
    if not kind:
        return None, "frame_kind missing in lines3d.json"
    if kind.lower() in accepted:
        return lines.transformed(frame.from_lv95), f"{kind} -> local"
    return None, f"frame_kind {kind!r} is not usable for the drone scene (needs one of {sorted(accepted)})"


def snap_outdoor_checkpoints(
    project_dir: Path | str, frame: Any, pave: dict[str, Any] | None, buildings: dict[str, Any] | None, site: dict[str, Any] | None,
    *, settings: CadSnapSettings | None = None, lines: Lines3D | None = None, report_dir: Path | str | None = None,
) -> tuple[Any, Any, Any] | None:
    """Snapped (pave, buildings, site) or None when disabled; missing lines -> inputs returned unchanged (report written)."""
    chosen = settings if settings is not None else load_cad_snap_settings()
    if not chosen.enabled:
        return None
    lines_path = chosen.lines_file(project_dir)
    raw = lines if lines is not None else load_lines3d(lines_path)
    info: dict[str, Any] = {"path": str(lines_path) if lines is None else (lines.source or "<given>"), "total": 0 if raw is None else len(raw)}
    if raw is None or not len(raw):
        report = build_report([], mode="outdoor", lines_info=info, status="no_lines")
        if report_dir is not None:
            write_report(report, report_dir)
        return pave, buildings, site
    local, info["transform"] = lines_to_local(raw, frame)
    if local is None:
        _LOGGER.warning("cad_snap outdoor skipped: %s", info["transform"])
        report = build_report([], mode="outdoor", lines_info=info, status=f"frame_unknown: {info['transform']}")
        if report_dir is not None:
            write_report(report, report_dir)
        return pave, buildings, site
    local, info["classes"] = with_class_codes(local, project_dir)
    if local is None:
        _LOGGER.warning("cad_snap outdoor skipped: %s", info["classes"])
        report = build_report([], mode="outdoor", lines_info=info, status=f"classes_unknown: {info['classes']}")
        if report_dir is not None:
            write_report(report, report_dir)
        return pave, buildings, site
    keep, rejected = quality_mask(local, chosen.quality)
    good = local.subset(keep)
    info.update({"passed_quality": int(keep.sum()), "rejected": rejected})
    skipped: list[SnapDecision] = []
    elements = collect_elements(pave, (buildings or {}).get("elements", []), (site or {}).get("elements", []), chosen, skipped)
    decisions = match_elements(elements, good, chosen.type, 1.0)
    margin = chosen.field.band_margin_m
    by_id = {decision.id: decision for decision in decisions}
    status = "ok"
    result = (pave, buildings, site)
    rejected_rounds = 0
    for _attempt in range(6):
        field = DisplacementField([band_for(element, by_id[element.id], margin) for element in elements],
                                  direction_cluster_deg=chosen.field.direction_cluster_deg, min_pair_angle_deg=chosen.field.min_pair_angle_deg,
                                  max_corner_factor=chosen.field.max_corner_factor)
        if not field.active:
            result = (pave, buildings, site)
            break
        result = apply_outdoor_field(field, pave, buildings, site)
        broken = _broken_geometries(pave, buildings, site, result)
        if not broken:
            break
        # only the bands at the broken geometry are dropped; everything else keeps its snap
        guilty = set().union(*(bands_touching(geometry, field.moved) for _, geometry in broken))
        if not guilty:
            break
        rejected_rounds += 1
        for key in guilty:
            by_id[key].snapped, by_id[key].reason = False, "topology_rejected"
    else:
        broken = _broken_geometries(pave, buildings, site, result)
    if field.active:
        broken = _broken_geometries(pave, buildings, site, result)
        if broken:  # last resort, per element: buildings / site walls / fences get their geometry back one by one
            result, rolled_back = _rollback_broken_elements(buildings, site, result)
            for element in elements:
                if by_id[element.id].snapped and any(element.id.startswith(prefix) for prefix in rolled_back):
                    by_id[element.id].snapped, by_id[element.id].reason = False, "topology_rejected"
            if _broken_surfaces(pave, result[0]):  # pavement still broken after dropping its bands: nothing else is safe
                status = "topology_fallback"
                result = (pave, buildings, site)
                for decision in decisions:
                    if decision.snapped:
                        decision.snapped, decision.reason = False, "topology_rejected"
    if rejected_rounds:
        status = f"{status}; bands dropped at broken geometry in {rejected_rounds} round(s)"
    decisions = decisions + skipped
    report = build_report(decisions, mode="outdoor", lines_info=info, status=status)
    if report_dir is not None:
        write_report(report, report_dir)
    _LOGGER.info("cad_snap outdoor: %s", {name: (value["snapped"], value["elements"]) for name, value in report["summary"].items()})
    return result


def snap_outdoor_safely(project_dir: Path | str, frame: Any, pave: Any, buildings: Any, site: Any, report_dir: Path | str | None) -> tuple[Any, Any, Any]:
    """``snap_outdoor_checkpoints`` that never raises and returns the inputs when disabled or failing."""
    try:
        snapped = snap_outdoor_checkpoints(project_dir, frame, pave, buildings, site, report_dir=report_dir)
    except Exception:  # noqa: BLE001 - the unsnapped scene stays complete
        _LOGGER.warning("cad_snap failed; outdoor scene kept unsnapped", exc_info=True)
        return pave, buildings, site
    return (pave, buildings, site) if snapped is None else snapped
