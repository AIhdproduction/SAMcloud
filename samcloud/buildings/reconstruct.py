# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""End-to-end, failure-tolerant building reconstruction."""

from __future__ import annotations

import logging
import math
import time
from functools import partial

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split, unary_union

from samcloud.buildings.base import base_settings, make_ground_function
from samcloud.buildings.extrude import extrude_lod1, extrude_lod13, extrude_lod22
from samcloud.buildings.facade_footprint import facade_arrangement_footprint, footprint_settings
from samcloud.buildings.footprint import detect_facade_planes, footprint_from_facades
from samcloud.buildings.green_roof import ROOF_REFERENCE_CODES, find_green_roof, green_roof_record, green_roof_settings
from samcloud.buildings.labeling import LabelResult, label_cells
from samcloud.buildings.eaves import eaves_settings, harmonize_parapets, measure_eaves, snap_parapets
from samcloud.buildings.overhang import (
    ccw_ring, extrude_overhang, facade_inset_settings, facade_polygon, measure_facade_offsets, offset_ring, plane_roof_function,
)
from samcloud.buildings.partition import Partition, partition_footprint, partition_from_raster, plane_lines
from samcloud.buildings.straighten import UNREPAIRABLE, _cell_membership, _residuals, local_rises
from samcloud.buildings.roof_closure import roof_closure_settings
from samcloud.buildings.separation import OVERHANG_REACH_M, beside, bridged, keeps_together, largest_part, on_seam, own_chimneys, out_to_roof_edge, up_to_walls, without_spikes
from samcloud.buildings.outline_clean import clean_outline, outline_clean_settings, remove_notches
from samcloud.buildings.regularize import regularize_footprint, regularize_roof_planes, regularize_settings
from samcloud.buildings.chimneys import chimney_settings, detect_facade_pipes, detect_roof_chimneys, drop_floating_chimneys
from samcloud.buildings.skylights import detect_roof_window_holes, detect_roof_windows, skylight_settings
from samcloud.buildings.roof_beams import beam_settings, detect_roof_beams
from samcloud.buildings.roof_plan import cuts_deep, edges_on_walls, plan_partition, without_slivers
from samcloud.buildings.roof_planes import detect_raster_roof_planes, detect_roof_planes
from samcloud.buildings.validate import validate_model
from samcloud.assistant.advisor import resolve as resolve_advisor
from samcloud.drone.contracts import BUILDING, BuildingModel, PointSet, ROOF_FLAT, ROOF_INCLINED, RoofPlane, WINDOW, load_drone_config


logger = logging.getLogger(__name__)


def _failed(building_id: int, reason: str, timings: dict | None = None) -> BuildingModel:
    return BuildingModel(building_id, "1.2", np.empty((0, 3)), np.empty((0, 3), dtype=int), np.empty(0, dtype=np.uint8), "failed", reason, heights={"timings": timings or {}})


def _assumed_roof(building_id, footprint: Polygon, xyz: np.ndarray, ground: float, ground_fn, max_edge_m, timings: dict,
                  started: float) -> BuildingModel:
    """LoD1 envelope with a closed flat roof at the wall top (98th percentile of the building points, at least 2.5 m above the
    ground) for a building whose roof was not measured; ``heights["roof_evidence"] = "assumed"``."""
    top = max(float(np.percentile(np.asarray(xyz, dtype=float)[:, 2], 98)), float(ground) + 2.5)
    try:
        vertices, faces, roles = extrude_lod1(footprint, top, ground if ground_fn is None else ground_fn, max_edge_m)
    except Exception as exc:  # noqa: BLE001
        return _failed(building_id, f"no roof planes; assumed roof failed: {exc}", timings)
    if len(vertices) < 4 or len(faces) == 0:
        return _failed(building_id, "no roof planes", timings)
    timings["total"] = time.perf_counter() - started
    return BuildingModel(building_id, "1.2", vertices, faces, roles, "lod1_fallback",
                         "roof not measured: closed flat roof assumed at the wall top", None, None,
                         {"ground": ground, "eave": top, "ridge": top, "timings": timings, "roof_evidence": "assumed",
                          "roof_source": "assumed"})


def _ground_value(sampler, footprint: Polygon) -> float:
    point = footprint.representative_point()
    if sampler is None:
        return 0.0
    try:
        return float(sampler(point.x, point.y))
    except TypeError:
        return float(sampler((point.x, point.y)))


def _ground_array(sampler, xy: np.ndarray) -> np.ndarray:
    """Sample the DTM at many XY positions."""
    if sampler is None:
        return np.zeros(len(xy))
    try:
        return np.asarray(sampler(xy), dtype=float).reshape(-1)
    except Exception:
        return np.array([float(sampler(float(x), float(y))) for x, y in xy], dtype=float)


def _plausibility(footprint: Polygon, roof_xyz: np.ndarray, ground: float, settings: dict, *, cut_by_boundary: bool) -> dict:
    """Return the configured geometric building plausibility decision."""
    ring = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords[:-1], dtype=float)
    edges = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1) if len(ring) else np.empty(0)
    width = float(np.min(edges)) if len(edges) else 0.0
    area = float(footprint.area)
    height = float(np.nanpercentile(roof_xyz[:, 2], 95) - ground) if len(roof_xyz) else 0.0
    reasons = []
    if width < float(settings["min_width_m"]):
        reasons.append(f"minimum width {width:.2f} m < {float(settings['min_width_m']):.2f} m")
    if area < float(settings["min_area_m2"]):
        reasons.append(f"area {area:.2f} m2 < {float(settings['min_area_m2']):.2f} m2")
    if height < float(settings["min_height_m"]):
        reasons.append(f"height {height:.2f} m < {float(settings['min_height_m']):.2f} m")
    return {
        "decision": "rejected" if reasons else "accepted",
        "reason": "; ".join(reasons),
        "min_width_m": width,
        "area_m2": area,
        "height_above_dtm_m": height,
        "cut_by_boundary": bool(cut_by_boundary),
    }


def _roof_subset(points: PointSet, planes: list[RoofPlane]) -> tuple[np.ndarray, list[RoofPlane]]:
    classes = np.asarray(points.classes) if points.classes is not None else np.empty(0, dtype=int)
    selected = np.isin(classes, (ROOF_INCLINED, ROOF_FLAT)) if len(classes) == len(points) else np.zeros(len(points), dtype=bool)
    if not selected.any():
        for plane in planes:
            indices = np.asarray(plane.inliers, dtype=int)
            selected[indices[(indices >= 0) & (indices < len(points))]] = True
    mapping = np.full(len(points), -1, dtype=int)
    mapping[selected] = np.arange(int(selected.sum()))
    copied = []
    for plane in planes:
        inliers = np.asarray(plane.inliers, dtype=int)
        inliers = inliers[(inliers >= 0) & (inliers < len(mapping))]
        copied.append(RoofPlane(np.asarray(plane.normal), float(plane.d), mapping[inliers][mapping[inliers] >= 0], float(plane.rmse), building_id=plane.building_id, outline=plane.outline, slope_deg=plane.slope_deg))
    return np.asarray(points.xyz)[selected], copied


def _heights(partition: Partition, labels: np.ndarray, planes: list[RoofPlane], default: float) -> np.ndarray:
    result = np.full(len(partition.cells), default, dtype=float)
    for index, cell in enumerate(partition.cells):
        label = int(labels[index]) if index < len(labels) else 0
        if 0 < label <= len(planes):
            point = cell.representative_point()
            plane = planes[label - 1]
            result[index] = -float(plane.normal[0] * point.x + plane.normal[1] * point.y + plane.d) / float(plane.normal[2])
    return result


def _roof_extrema(partition: Partition, labels: np.ndarray, planes: list[RoofPlane], footprint: Polygon, default: float) -> tuple[float, float]:
    """Return eave on the outer boundary and ridge over all labelled roof cells."""
    eave_values: list[float] = []
    ridge_values: list[float] = []
    # Facade-derived footprints are normally a few centimetres outside the roof
    # support polygons.  Evaluate every nearby labelled-plane candidate at each
    # outer vertex so a higher annex cannot hide the main roof's eave.
    for coordinate in np.asarray(footprint.exterior.coords[:-1], dtype=float):
        point = Point(coordinate)
        for plane in planes:
            if plane.outline is not None and not plane.outline.is_empty and plane.outline.distance(point) <= 0.25:
                eave_values.append(-float(coordinate @ np.asarray(plane.normal[:2], dtype=float) + plane.d) / float(plane.normal[2]))
    for index, cell in enumerate(partition.cells):
        label = int(labels[index]) if index < len(labels) else 0
        boundary = cell.boundary.intersection(footprint.exterior)
        if not (0 < label <= len(planes)):
            if not boundary.is_empty:
                eave_values.append(default)
            ridge_values.append(default)
            continue
        plane = planes[label - 1]
        coordinates = np.asarray(cell.exterior.coords[:-1], dtype=float)
        if not len(coordinates):
            ridge_values.append(default)
            continue
        heights = -(coordinates @ np.asarray(plane.normal[:2], dtype=float) + float(plane.d)) / float(plane.normal[2])
        ridge_values.extend(np.asarray(heights, dtype=float))
        for line in getattr(boundary, "geoms", [boundary]):
            if not hasattr(line, "coords"):
                continue
            outer_coordinates = np.asarray(line.coords, dtype=float)
            outer_heights = -(outer_coordinates @ np.asarray(plane.normal[:2], dtype=float) + float(plane.d)) / float(plane.normal[2])
            eave_values.extend(np.asarray(outer_heights, dtype=float))
    eave = float(min(eave_values)) if eave_values else default
    ridge = float(max(ridge_values)) if ridge_values else default
    return eave, ridge


def _partition_options(settings: dict) -> dict:
    """Roof generalisation options read from ``buildings.roof`` with defaults."""
    roof = settings.get("roof", {})
    return {
        "tolerance": float(roof.get("inlier_tolerance_m", 0.08)),
        "simplify_m": float(roof.get("region_simplify_m", 0.35)),
        "min_cell_area": float(roof.get("min_region_area_m2", 1.0)),
        "outline_simplify_m": float(roof.get("outline_simplify_m", 0.3)),
        "step_simplify_m": float(roof.get("step_simplify_m", 0.12)),
        "min_feature_area_m2": float(roof.get("min_feature_area_m2", 6.0)),
        "min_step_m": float(roof.get("min_step_m", 0.35)),
        "straighten": dict(settings.get("straighten") or {}),
        "absorb_roofless": bool(roof_closure_settings(settings.get("roof_closure"))["absorb_roofless"]),
        "merge_parapet_strips": _parapet_elements(settings),
        "outline_clean": _outline_clean_option(settings),
    }


def _outline_clean_option(settings: dict) -> dict | None:
    cfg = outline_clean_settings(settings.get("outline_clean"))
    return cfg if cfg["enabled"] and cfg["on_source"] else None


def _parapet_elements(settings: dict) -> bool:
    """True when parapets are own elements (``buildings.eaves`` on, ``parapet_mode: element``, facade inset on)."""
    eaves = eaves_settings(settings.get("eaves"))
    return bool(eaves["enabled"] and eaves["parapet_mode"] == "element" and facade_inset_settings(settings.get("facade_inset"))["enabled"])


def _ridge_weld(settings: dict) -> float:
    """``buildings.roof.ridge_weld_m``: largest height gap at a ridge/hip/valley vertex that is joined (0 = off)."""
    from samcloud.buildings.extrude import RIDGE_WELD_M

    return float((settings.get("roof") or {}).get("ridge_weld_m", RIDGE_WELD_M))


def _lod2_candidate(points: PointSet, footprint: Polygon, planes: list[RoofPlane], settings: dict, **kwargs):
    """A DSM "roof plane" steeper than ``roof.max_slope_deg`` is a wall / step face: without it the cells on both
    sides keep their own roof planes and meet in a vertical step (a wall pulled up, no steep band / staircase).  Kept
    only when the built roof loses no more plan area than the steep faces themselves (+3 % / 2 m2); else the steep face
    is a real roof part (a building of a drone test project lost 100 m2)."""
    max_slope = float((settings.get("roof") or {}).get("max_slope_deg", ROOF_MAX_SLOPE_DEG))
    roof_like = [plane for plane in planes if abs(float(np.asarray(plane.normal)[2])) >= math.cos(math.radians(max_slope))]
    if not roof_like or len(roof_like) == len(planes):
        return _lod2_candidate_planes(points, footprint, planes, settings, **kwargs)
    full = _lod2_candidate_planes(points, footprint, planes, settings, **kwargs)
    try:
        steep_free = _lod2_candidate_planes(points, footprint, roof_like, settings, **kwargs)
    except ValueError:
        return full

    def area(result, steep_only: bool = False) -> float:  # plan area of the (steep) roof faces of the built mesh
        tri = np.asarray(result[4], float)[np.asarray(result[5], int)[np.asarray(result[6]) == 2]]
        if not len(tri):
            return 0.0
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        plan = np.abs(normal[:, 2]) / 2.0
        if steep_only:
            plan = plan[np.abs(normal[:, 2]) < math.cos(math.radians(max_slope)) * np.linalg.norm(normal, axis=1)]
        return float(plan.sum())

    # the steep band's own plan area becomes the vertical step; any further loss means a real roof part went missing
    allowed = area(full, steep_only=True) + max(2.0, 0.03 * area(full))
    return steep_free if area(steep_free) >= area(full) - allowed and steep_free[-1]["status"] == "ok" else full


def _lod2_candidate_planes(
    points: PointSet,
    footprint: Polygon,
    planes: list[RoofPlane],
    settings: dict,
    *,
    ground: float,
    ground_fn=None,
    max_edge_m: float | None = None,
    started: float,
    raster_resolution: float | None = None,
    low_xyz: np.ndarray | None = None,
    check_xyz: np.ndarray | None = None,
    outline_options: dict | None = None,
) -> tuple[Partition, object, list[RoofPlane], np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build and validate one roof candidate without choosing a fallback."""
    outline = footprint
    roof_xyz, label_planes = _roof_subset(points, planes)
    if raster_resolution is not None and len(roof_xyz):
        # 2.5D path: every DSM cell is labelled with its best-fitting plane, so
        # cell heights always come from planes and never from footprint corners.
        partition, cell_labels = partition_from_raster(footprint, roof_xyz, label_planes, resolution=raster_resolution, low_xyz=low_xyz, **_partition_options(settings), **(outline_options or {}))
        if (settings.get("roof") or {}).get("line_plan"):  # the roof drawn with lines (second build of buildings.roof_choice)
            try:
                partition, cell_labels, label_planes = plan_partition(footprint, roof_xyz, label_planes, resolution=raster_resolution, low_xyz=low_xyz,
                                                                      keep_outline=bool((outline_options or {}).get("keep_outline")), roof_outline=partition.footprint,
                                                                      own_bodies=settings["roof"].get("own_bodies") or (), options=_partition_options(settings))
            except ValueError as exc:
                logger.info("roof line plan not used: %s", exc)
        footprint = partition.footprint or footprint
        # A cell whose plane misses its own DSM points (offset / steps) gets the plane its points lie in
        cell_labels, label_planes = refit_off_cells(partition, cell_labels, label_planes, roof_xyz, settings.get("roof") or {})
        partition, cell_labels, label_planes, dormers = split_gable_dormers(partition, cell_labels, label_planes, roof_xyz)
        partition, sheds = snap_shed_dormers(partition, cell_labels, label_planes)
        if dormers or sheds:
            partition.straighten = {**(partition.straighten or {}), "gable_dormers": dormers, "shed_dormers_snapped": sheds}
        labels = LabelResult(cell_labels, 0.0, 0, False, [], 0.0)
    else:
        partition = partition_footprint(footprint, plane_lines(planes, footprint))
        remaining = max(0.0, float(settings["max_seconds_per_building"]) - (time.perf_counter() - started))
        labels = label_cells(
            partition,
            label_planes,
            roof_xyz,
            buffer=float(settings["label_pruning_buffer_m"]),
            complexity_factor=float(settings["complexity_factor"]),
            time_limit=remaining,
        )
    try:
        vertices, faces, roles = extrude_lod22(partition, labels.labels, label_planes, footprint, ground if ground_fn is None else ground_fn, max_edge_m, ridge_weld_m=_ridge_weld(settings))
    except ValueError:
        if raster_resolution is None or not len(roof_xyz):
            raise
        # An unclippable cell ring: retry the 2.5D partition without ridge snapping.
        retry_options = {**_partition_options(settings), "straighten": {"enabled": False}}
        partition, cell_labels = partition_from_raster(footprint, roof_xyz, label_planes, resolution=raster_resolution, low_xyz=low_xyz, ridge_snap_m=0.0, **retry_options, **(outline_options or {}))
        labels = LabelResult(cell_labels, 0.0, 0, False, [], 0.0)
        footprint = partition.footprint or footprint
        vertices, faces, roles = extrude_lod22(partition, labels.labels, label_planes, footprint, ground if ground_fn is None else ground_fn, max_edge_m, ridge_weld_m=_ridge_weld(settings))
    on_raster = raster_resolution is not None and len(roof_xyz) > 0
    exclude = partition.feature_geometry.buffer(0.3) if on_raster and getattr(partition, "feature_geometry", None) is not None else None
    report = validate_model(vertices, faces, check_xyz if on_raster and check_xyz is not None and len(check_xyz) else roof_xyz, footprint, vertical=on_raster, exclude=exclude)
    result = partition, labels, label_planes, roof_xyz, vertices, faces, roles, report
    if (partition.straighten or {}).get("reason") == UNREPAIRABLE and not (settings.get("straighten") or {}).get("fine_noding"):
        fine_settings = {**settings, "straighten": {**(settings.get("straighten") or {}), "fine_noding": True}}
        report["finer"] = partial(_lod2_candidate_planes, points, outline, planes, fine_settings, ground=ground, ground_fn=ground_fn, max_edge_m=max_edge_m,
                                  started=started, raster_resolution=raster_resolution, low_xyz=low_xyz, check_xyz=check_xyz, outline_options=outline_options)
    return result


def _finer_noding(selected: tuple, resolution: float) -> tuple:
    """The chosen roof kept its raster teeth because the noding made cells overlap: the same roof straightened with finer
    noding, when it is valid and no part of it gets a worse height.  After the choice on purpose - a variant that only
    finer noding makes valid would displace the one with better planes."""
    finer = selected[-1].pop("finer", None)
    if finer is None or selected[-1]["status"] != "ok":
        return selected
    try:
        fine = finer()
    except ValueError:
        return selected
    return fine if fine[-1]["status"] == "ok" and not _rises_locally(selected, fine, resolution) else selected


ROOF_MAX_SLOPE_DEG = 65.0       # Steeper DSM planes are walls (buildings.roof.max_slope_deg)
CELL_REFIT_TOLERANCE_M = 0.2   # A roof cell whose plane misses its points by more than this (median) is refitted
CELL_REFIT_MIN_POINTS = 30


def refit_off_cells(partition: Partition, labels, planes: list[RoofPlane], xyz: np.ndarray, roof_cfg: dict) -> tuple[np.ndarray, list[RoofPlane]]:
    """Every roof cell lies in the plane of its own DSM points.  A cell whose plane misses its interior points (0.15 m
    in from its border, at least ``CELL_REFIT_MIN_POINTS``) by more than ``cell_refit_tolerance_m`` (median) takes the
    best existing plane within 0.08 m, or a new plane fitted to its points (level when it slopes under 3 degrees) when
    that fits them (p90 residual under 0.15 m); else it stays.  Sloped glass / sheet roofs were built as steps of
    wrong plane heights before.  Returns ``(labels, planes)`` (planes appended, existing ones unchanged)."""
    import shapely

    tol = float(roof_cfg.get("cell_refit_tolerance_m", CELL_REFIT_TOLERANCE_M))
    labels = np.asarray(labels, dtype=int).copy()
    planes = list(planes)
    xyz = np.asarray(xyz, dtype=float)
    if tol <= 0 or not len(xyz) or not planes:
        return labels, planes

    def offsets(plane: RoofPlane, pts: np.ndarray) -> np.ndarray:
        n = np.asarray(plane.normal, float)
        return pts[:, 2] + (pts[:, 0] * n[0] + pts[:, 1] * n[1] + float(plane.d)) / n[2] if abs(n[2]) > 1e-6 else np.full(len(pts), np.inf)

    for index, cell in enumerate(partition.cells):
        if index >= len(labels) or not 0 < labels[index] <= len(planes):
            continue
        core = cell.buffer(-0.15)
        if core.is_empty:
            continue
        x0, y0, x1, y1 = core.bounds
        near = np.flatnonzero((xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1))
        pts = xyz[near[np.asarray(shapely.contains_xy(core, xyz[near, 0], xyz[near, 1]))]] if len(near) else xyz[:0]
        if len(pts) < CELL_REFIT_MIN_POINTS or abs(float(np.median(offsets(planes[labels[index] - 1], pts)))) <= tol:
            continue
        scores = [abs(float(np.median(offsets(plane, pts)))) for plane in planes]
        best = int(np.argmin(scores))
        if scores[best] <= 0.08:
            labels[index] = best + 1
            continue
        design = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
        (a, b, c), *_ = np.linalg.lstsq(design, pts[:, 2], rcond=None)
        if math.degrees(math.atan(math.hypot(a, b))) < 3.0:
            a = b = 0.0
            c = float(np.median(pts[:, 2]))
        residual = np.abs(pts[:, 2] - (a * pts[:, 0] + b * pts[:, 1] + c))
        if float(np.percentile(residual, 90)) >= 0.15:
            continue
        normal = np.array([-a, -b, 1.0]) / math.sqrt(a * a + b * b + 1.0)
        planes.append(RoofPlane(normal, float(-c * normal[2]), np.zeros(0, dtype=int), float(np.sqrt(np.mean(residual ** 2))),
                                building_id=planes[0].building_id, slope_deg=round(math.degrees(math.atan(math.hypot(a, b))), 2)))
        labels[index] = len(planes)
    return labels, planes


EAVES_MAX_M = 1.0  # roof overhang beyond the measured facade at most this (facade_inset.max_inset_m is clamped to it); an edge
                  # without a measured facade has no overhang (ASSUMED 0: the wall stands under the measured roof edge)
DORMER_AREA_M2 = (1.0, 20.0)   # plan area of a dormer cell: smaller is a detail, larger a roof part of its own
DORMER_HOST_MIN_SLOPE_DEG = 10.0  # a dormer stands on a pitched roof
DORMER_PITCH_DEG = (8.0, 60.0)  # the two faces of a gable dormer slope down away from its ridge within this range
DORMER_GABLE_GAIN = 0.6        # the gable fit must cut the single-plane RMSE to this share at least ...
DORMER_MIN_GAIN_M = 0.03       # ... and by this much (a flat-topped or shed dormer stays one plane)


def split_gable_dormers(partition: Partition, labels, planes: list[RoofPlane], xyz: np.ndarray) -> tuple[Partition, np.ndarray, list[RoofPlane], int]:
    """A gable dormer is two roof faces meeting in a ridge, not a block with one top plane.  A roof cell of plan area
    ``DORMER_AREA_M2`` that stands on a pitched host cell (the roof neighbour with the longest shared edge, at least
    ``DORMER_HOST_MIN_SLOPE_DEG``) and whose DSM points fit a symmetric gable ``z = c0 + c1 a + c2 |d - d0|`` (ridge along
    the host's fall line ``a``) clearly better than one plane is split along its ridge into two cells with their own
    planes; both planes give the same height on the ridge (one shared mesh edge).  Shed / flat dormers stay one plane
    (the single plane fits them as well).  Returns ``(partition, labels, planes, split count)``."""
    import shapely
    from dataclasses import replace

    from samcloud.buildings.partition import _adjacency

    labels = np.asarray(labels, dtype=int).copy()
    planes = list(planes)
    xyz = np.asarray(xyz, dtype=float)
    cells = list(partition.cells)
    if not len(xyz) or not planes or len(cells) < 2:
        return partition, labels, planes, 0
    lo_pitch, hi_pitch = (math.tan(math.radians(value)) for value in DORMER_PITCH_DEG)
    split_count = 0
    for index in range(len(cells)):
        cell = cells[index]
        if not DORMER_AREA_M2[0] <= cell.area <= DORMER_AREA_M2[1] or not 0 < labels[index] <= len(planes):
            continue
        shared = [(cell.boundary.intersection(other.boundary).length, other_index) for other_index, other in enumerate(cells)
                  if other_index != index and 0 < labels[other_index] <= len(planes) and labels[other_index] != labels[index]]
        shared = [item for item in shared if item[0] > 1e-6]
        if not shared:
            continue
        host = planes[labels[max(shared)[1]] - 1]
        normal = np.asarray(host.normal, dtype=float)
        normal = normal if normal[2] > 0 else -normal
        fall = normal[:2]
        if math.degrees(math.atan2(float(np.linalg.norm(fall)), float(normal[2]))) < DORMER_HOST_MIN_SLOPE_DEG:
            continue
        fall = fall / np.linalg.norm(fall)
        across = np.array([-fall[1], fall[0]])
        core = cell.buffer(-0.1)
        if core.is_empty:
            continue
        x0, y0, x1, y1 = core.bounds
        near = np.flatnonzero((xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1))
        pts = xyz[near[np.asarray(shapely.contains_xy(core, xyz[near, 0], xyz[near, 1]))]] if len(near) else xyz[:0]
        if len(pts) < 20:
            continue
        origin = np.asarray(cell.centroid.coords[0], dtype=float)
        a, d = (pts[:, :2] - origin) @ fall, (pts[:, :2] - origin) @ across
        single, *_ = np.linalg.lstsq(np.column_stack((np.ones(len(pts)), a, d)), pts[:, 2], rcond=None)
        rmse_single = float(np.sqrt(np.mean((pts[:, 2] - np.column_stack((np.ones(len(pts)), a, d)) @ single) ** 2)))
        width = float(np.ptp(d))
        best = None
        for d0 in np.linspace(-0.25 * width, 0.25 * width, 11):  # the ridge near the middle of the dormer
            if min(int((d < d0).sum()), int((d > d0).sum())) < 8:
                continue
            design = np.column_stack((np.ones(len(pts)), a, np.abs(d - d0)))
            coef, *_ = np.linalg.lstsq(design, pts[:, 2], rcond=None)
            rmse = float(np.sqrt(np.mean((pts[:, 2] - design @ coef) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, float(d0), coef)
        if best is None:
            continue
        rmse_gable, d0, (c0, c1, c2) = best
        if not (lo_pitch <= -c2 <= hi_pitch) or rmse_gable > DORMER_GABLE_GAIN * rmse_single or rmse_single - rmse_gable < DORMER_MIN_GAIN_M:
            continue
        reach = 2.0 * math.sqrt(cell.area) + 2.0 * float(np.linalg.norm(np.asarray(cell.bounds[2:]) - np.asarray(cell.bounds[:2])))
        base = origin + d0 * across
        halves = [part for part in split(cell, LineString([base - reach * fall, base + reach * fall])).geoms if isinstance(part, Polygon)]
        if len(halves) != 2 or min(part.area for part in halves) < 0.3:
            continue
        new_labels = []
        for part in halves:
            side = 1.0 if float((np.asarray(part.centroid.coords[0]) - base) @ across) > 0 else -1.0
            # z = c0 + c1 a + side c2 (d - d0) as z = A + B x + C y in the world frame
            gradient = c1 * fall + side * c2 * across
            const = c0 - float(gradient @ origin) - side * c2 * d0
            plane_normal = np.array([-gradient[0], -gradient[1], 1.0]) / math.sqrt(float(gradient @ gradient) + 1.0)
            planes.append(RoofPlane(plane_normal, float(-const * plane_normal[2]), np.zeros(0, dtype=int), rmse_gable,
                                    building_id=planes[0].building_id, slope_deg=round(math.degrees(math.atan(float(np.linalg.norm(gradient)))), 2)))
            new_labels.append(len(planes))
        cells[index] = halves[0]
        cells.append(halves[1])
        labels[index] = new_labels[0]
        labels = np.append(labels, new_labels[1])
        split_count += 1
    if not split_count:
        return partition, labels, planes, 0
    return replace(partition, cells=cells, adjacency=_adjacency(cells)), labels, planes, split_count


SHED_MIN_PITCH_DIFF_DEG = 8.0  # a shed dormer is at least this much flatter than its host roof (same fall direction) ...
SHED_SNAP_MAX_M = 1.5          # ... and its back edge moves at most this far (plan) onto the intersection line with the host


def _height_fn(plane: RoofPlane):
    n = np.asarray(plane.normal, dtype=float)
    return np.array([-n[0] / n[2], -n[1] / n[2]]), -float(plane.d) / n[2]  # z = g . xy + c


def snap_shed_dormers(partition: Partition, labels, planes: list[RoofPlane]) -> tuple[Partition, int]:
    """The back edge of a shed dormer is where its roof meets the host roof: the intersection line of both planes.  A cell
    of dormer size (``DORMER_AREA_M2``) whose plane falls the same way as its host (the roof neighbour behind it, uphill)
    but at least ``SHED_MIN_PITCH_DIFF_DEG`` flatter gets the host area up to that line within its width
    (at most ``SHED_SNAP_MAX_M`` uphill) and gives up the part beyond it; no step wall at the back.  Cells that would
    not stay simple polygons are left as they are.  Returns ``(partition, snapped count)``."""
    from dataclasses import replace

    from samcloud.buildings.partition import _adjacency

    labels = np.asarray(labels, dtype=int)
    cells = list(partition.cells)
    snapped = 0
    for index in range(len(cells)):
        cell = cells[index]
        if not DORMER_AREA_M2[0] <= cell.area <= DORMER_AREA_M2[1] or not 0 < labels[index] <= len(planes):
            continue
        shared = [(cell.boundary.intersection(other.boundary).length, other_index) for other_index, other in enumerate(cells)
                  if other_index != index and 0 < labels[other_index] <= len(planes) and labels[other_index] != labels[index]]
        shared = [item for item in shared if item[0] > 1e-6]
        if not shared:
            continue

        def uphill_of(other_index: int) -> float:
            """How far uphill (on the neighbour's own slope) the shared edge lies from the cell centre."""
            gradient, _c = _height_fn(planes[labels[other_index] - 1]) if abs(float(planes[labels[other_index] - 1].normal[2])) > 1e-6 else (np.zeros(2), 0.0)
            edge = cell.boundary.intersection(cells[other_index].boundary)
            if float(np.linalg.norm(gradient)) < 1e-6 or edge.is_empty:
                return -np.inf
            return float((np.asarray(edge.centroid.coords[0]) - np.asarray(cell.centroid.coords[0])) @ gradient / np.linalg.norm(gradient))

        host_index = max((uphill_of(other), other) for _length, other in shared)[1]  # the roof piece behind the dormer
        own, host = planes[labels[index] - 1], planes[labels[host_index] - 1]
        if abs(float(own.normal[2])) < 1e-6 or abs(float(host.normal[2])) < 1e-6:
            continue
        g_own, c_own = _height_fn(own)
        g_host, c_host = _height_fn(host)
        slope_own, slope_host = (math.degrees(math.atan(float(np.linalg.norm(g)))) for g in (g_own, g_host))
        if slope_host - slope_own < SHED_MIN_PITCH_DIFF_DEG or float(np.linalg.norm(g_own)) < 1e-6:
            continue
        uphill = g_host / np.linalg.norm(g_host)
        if float(g_own @ uphill) / float(np.linalg.norm(g_own)) < 0.7:
            continue  # not the host's fall direction: no shed dormer
        diff_g, diff_c = g_own - g_host, c_own - c_host  # dormer above host where diff . xy + c >= 0
        norm = float(np.linalg.norm(diff_g))
        if norm < 1e-6:
            continue
        ring = np.asarray(cell.exterior.coords, dtype=float)[:, :2]
        level = (ring @ diff_g + diff_c) / norm  # signed plan distance to the intersection line (+ = dormer above host)
        if float(level.min()) > SHED_SNAP_MAX_M or float(level.max()) <= 0.0:
            continue  # the line is too far behind the dormer, or the dormer lies under the host
        across = np.array([-uphill[1], uphill[0]])
        a, d = ring @ uphill, ring @ across
        reach = SHED_SNAP_MAX_M + float(np.ptp(a)) + 1.0
        strip = Polygon([across * d.min() + uphill * (a.min() - 0.01), across * d.max() + uphill * (a.min() - 0.01),
                         across * d.max() + uphill * (a.max() + reach), across * d.min() + uphill * (a.max() + reach)])
        normal = diff_g / norm
        foot = -diff_c / norm * normal
        tangent = np.array([-normal[1], normal[0]])
        big = 4.0 * reach + float(np.linalg.norm(ring.mean(axis=0) - foot))
        above = Polygon([foot + big * tangent, foot + big * tangent + big * normal, foot - big * tangent + big * normal, foot - big * tangent])
        host_cell = cells[host_index]
        dormer = unary_union([cell, strip.intersection(host_cell)]).intersection(above)
        dormer = dormer.intersection(unary_union([cell, host_cell]))
        rest = unary_union([cell, host_cell]).difference(dormer)
        if not (isinstance(dormer, Polygon) and isinstance(rest, Polygon)) or dormer.interiors or len(rest.interiors) > len(host_cell.interiors) \
                or dormer.area < 0.5 * cell.area or abs(dormer.area + rest.area - cell.area - host_cell.area) > 1e-6 * (cell.area + host_cell.area):
            continue
        if dormer.symmetric_difference(cell).area < 0.01:
            continue  # already on the line
        cells[index], cells[host_index] = dormer, rest
        snapped += 1
    if not snapped:
        return partition, 0
    return replace(partition, cells=cells, adjacency=_adjacency(cells)), snapped


def _rises_locally(first: tuple, second: tuple, resolution: float) -> bool:
    """The roof candidate ``second`` puts a patch of the roof at a clearly worse height than ``first`` (the whole-roof
    RMSE hides it), and more of it than it improves elsewhere."""
    if any(item[-1]["status"] != "ok" or not len(item[3]) for item in (first, second)):
        return False
    xyz = np.asarray(first[3], dtype=float)
    (before, on_first), (after, on_second) = (
        (_residuals(item[0].cells, item[1].labels, item[2], xyz, resolution)[1], _cell_membership(item[0].cells, xyz) >= 0) for item in (first, second))
    covered = on_first & on_second
    worse, better = (sum(map(len, local_rises(a, b, xyz, resolution, covered))) for a, b in ((before, after), (after, before)))
    return worse > better


def _robust_candidate(points, footprint, planes, settings, **kwargs):
    """Build a roof candidate; retry with coarser step tolerances when it is not watertight."""
    result = _lod2_candidate(points, footprint, planes, settings, **kwargs)
    roof = settings.get("roof", {})
    for extra in (0.08, 0.2):
        if result[-1]["status"] == "ok" or kwargs.get("raster_resolution") is None:
            break
        coarser = dict(settings)
        coarser["roof"] = {**roof, "step_simplify_m": float(roof.get("step_simplify_m", 0.12)) + extra}
        result = _lod2_candidate(points, footprint, planes, coarser, **kwargs)
    return result


def _extend_to_measured_roof(footprint: Polygon, points: PointSet, dtm_sampler, settings: dict, dsm_xyz: np.ndarray | None = None,
                             exclude=None) -> tuple[Polygon, dict]:
    facade_xy = _vertical_xy(points, dtm_sampler, max_points=20000) if points is not None else None
    """Join the parts of the building's measured roof (instance points at least ``min_roof_height_m`` above the terrain)
    that the facade outline left out: parts at least ``roof_closure.extend_min_width_m`` wide (eaves bands are not),
    ``extend_min_area_m2`` large and touching the outline.  Their walls are assumed under the measured roof edge."""
    from scipy import ndimage

    from samcloud.buildings.roof_closure import roof_closure_settings

    cfg = roof_closure_settings(settings.get("roof_closure"))
    report: dict = {"applied": False}
    if not cfg["enabled"] or not cfg["extend_to_roof"] or (dsm_xyz is None and (points is None or not len(points))):
        return footprint, report
    try:
        xyz = np.asarray(dsm_xyz if dsm_xyz is not None else points.xyz, dtype=float)  # the DSM sees roofs the instance missed
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        ground = _ground_array(dtm_sampler, xyz[:, :2]) if dtm_sampler is not None else np.full(len(xyz), np.nan)
        roof_min = float((settings.get("roof") or {}).get("min_roof_height_m", 1.5))
        high = xyz[np.isfinite(ground) & (xyz[:, 2] - ground >= roof_min)]
        if len(high) < 50:
            return footprint, report
        import shapely
        from scipy.spatial import cKDTree

        # only the roof that continues the building's own roof (within 1 m of the roof just inside the outline, grown
        # outward step by step): a neighbouring roof at another height or the ground never joins
        inside_mask = shapely.contains_xy(footprint.buffer(-0.3), high[:, 0], high[:, 1])
        accepted = inside_mask.copy()
        tree = cKDTree(high[:, :2])
        frontier = np.flatnonzero(inside_mask & ~shapely.contains_xy(footprint.buffer(-1.5), high[:, 0], high[:, 1]))
        for _round in range(200):
            if not len(frontier):
                break
            new_points = set()
            for index, neighbours in zip(frontier, tree.query_ball_point(high[frontier, :2], 0.4), strict=True):
                for other in neighbours:
                    if not accepted[other] and abs(high[other, 2] - high[index, 2]) <= 0.35:
                        accepted[other] = True
                        new_points.add(other)
            frontier = np.fromiter(new_points, dtype=int)
        high = high[accepted]
        cell = 0.25
        x0, y0 = high[:, 0].min() - 1.0, high[:, 1].min() - 1.0
        cols = np.floor((high[:, 0] - x0) / cell).astype(int)
        rows = np.floor((high[:, 1] - y0) / cell).astype(int)
        grid = np.zeros((rows.max() + 3, cols.max() + 3), dtype=bool)
        grid[rows, cols] = True
        grid = ndimage.binary_fill_holes(ndimage.binary_closing(grid, structure=np.ones((3, 3)), iterations=2))
        from rasterio import features
        from rasterio.transform import Affine

        shapes = [shapely.geometry.shape(g) for g, v in features.shapes(grid.astype(np.uint8), mask=grid,
                  transform=Affine(cell, 0, x0, 0, cell, y0)) if int(v) == 1]
        if not shapes:
            return footprint, report
        roof = unary_union(shapes)
        width = float(cfg["extend_min_width_m"])
        extra = roof.difference(footprint.buffer(0.05, join_style=2))
        if exclude is not None and not exclude.is_empty:  # never into another building
            extra = extra.difference(exclude.buffer(0.3, join_style=2))
        extra = extra.buffer(-width / 2.0, join_style=2).buffer(width / 2.0, join_style=2)
        parts = [part for part in getattr(extra, "geoms", [extra]) if isinstance(part, Polygon) and part.area >= float(cfg["extend_min_area_m2"])
                 and part.distance(footprint) <= 0.3]
        # the same roof continues (no step to a neighbouring roof): the part's roof height matches the roof next to it
        inside = high[shapely.contains_xy(footprint.buffer(-0.3), high[:, 0], high[:, 1])]
        kept = []
        for part in parts:
            own = high[shapely.contains_xy(part, high[:, 0], high[:, 1])]
            near = inside[shapely.contains_xy(part.buffer(3.0), inside[:, 0], inside[:, 1])] if len(inside) else inside
            if not (len(own) >= 10 and len(near) >= 10 and abs(float(np.median(own[:, 2])) - float(np.median(near[:, 2]))) <= 1.0):
                continue
            if facade_xy is not None and len(facade_xy):
                # facades measured inside the part: it is no unseen continuation of the roof but a part with own walls
                core = part.buffer(-0.5)
                if not core.is_empty and int(shapely.contains_xy(core, facade_xy[:, 0], facade_xy[:, 1]).sum()) >= 20:
                    continue
            kept.append(part)
        parts = kept
        if not parts:
            return footprint, report
        # straight edges in the building's directions (no raster staircase), the facade outline stays where it was measured
        from samcloud.ortho.vector.regularize import dominant_direction, regularize_polygon

        direction = dominant_direction([footprint])
        additions = []
        for part in parts:
            grown = part.buffer(0.3, join_style=2).intersection(roof.buffer(0.05)).simplify(0.3)
            grown = max(getattr(grown, "geoms", [grown]), key=lambda item: item.area) if not grown.is_empty else grown
            if isinstance(grown, Polygon) and not grown.is_empty:
                regular = regularize_polygon(grown, direction=direction, angle_tolerance_deg=15.0, min_edge_length=1.0)
                additions.append(regular if isinstance(regular, Polygon) and regular.is_valid and not regular.is_empty else grown)
        if exclude is not None and not exclude.is_empty:
            additions = [item.difference(exclude.buffer(0.3, join_style=2)) for item in additions]
        joined = unary_union([footprint, *additions])
        joined = joined.buffer(0.2, join_style=2).buffer(-0.2, join_style=2)
        pieces = [part for part in getattr(joined, "geoms", [joined]) if isinstance(part, Polygon)]
        if not pieces:
            return footprint, report
        extended = Polygon(max(pieces, key=lambda part: part.area).exterior).simplify(0.15)
        if not extended.is_valid or extended.area <= footprint.area:
            return footprint, report
        report = {"applied": True, "added_m2": round(float(extended.area - footprint.area), 2), "parts": len(parts),
                  "evidence": "roof measured (points), walls assumed below the roof edge"}
        return extended, report
    except Exception as exc:  # noqa: BLE001 - the facade outline stays
        return footprint, {"applied": False, "reason": f"{type(exc).__name__}: {exc}"}


def _green_roof_of(footprint: Polygon, context: PointSet | None, instance_points: PointSet, dtm_sampler, cfg: dict) -> tuple[dict, np.ndarray] | None:
    """``(found, candidate xyz)`` of the green roof (planted low / medium vegetation and shrub points on the roof, see
    :mod:`samcloud.buildings.green_roof`) of one building; None when switched off or without such points."""
    if not cfg["enabled"] or footprint is None or footprint.is_empty:
        return None
    source = context if context is not None and len(context) else instance_points
    xyz = np.asarray(source.xyz, dtype=float)
    margin = float(cfg["buffer_m"]) + 1.0
    x0, y0, x1, y1 = footprint.bounds
    chosen = np.flatnonzero((xyz[:, 0] >= x0 - margin) & (xyz[:, 0] <= x1 + margin) & (xyz[:, 1] >= y0 - margin) & (xyz[:, 1] <= y1 + margin))
    if not len(chosen):
        return None
    candidates = xyz[chosen]
    classes = np.asarray(source.classes)[chosen]
    own = np.asarray(instance_points.xyz, dtype=float)[np.isin(np.asarray(instance_points.classes), ROOF_REFERENCE_CODES)]
    found = find_green_roof(candidates, classes, footprint, lambda xy: _ground_array(dtm_sampler, xy), cfg, roof_xyz=own)
    return (found, candidates) if found["points"] else None


def _with_green(points: PointSet, green_xyz: np.ndarray) -> PointSet:
    """``points`` plus green-roof points as flat-roof points (normals up where the instance has normals)."""
    if not len(green_xyz):
        return points
    normals = None
    if points.normals is not None:
        normals = np.vstack([np.asarray(points.normals, dtype=float), np.tile((0.0, 0.0, 1.0), (len(green_xyz), 1))])
    return PointSet(np.vstack([np.asarray(points.xyz, dtype=float), green_xyz]),
                    np.concatenate([np.asarray(points.classes), np.full(len(green_xyz), ROOF_FLAT, dtype=np.asarray(points.classes).dtype)]),
                    normals=normals)


def _vertical_xy(points: PointSet | None, dtm_sampler, max_points: int = 4000) -> np.ndarray | None:
    """Plan positions of vertical facade points (|normal z| < 0.3, 0.5 m above the terrain): evidence of the outline
    cleaning (straight facades vs. real arcs); None without normals."""
    if points is None or points.normals is None or not len(points):
        return None
    xyz = np.asarray(points.xyz, dtype=float)
    vertical = np.abs(np.asarray(points.normals, dtype=float)[:, 2]) < 0.3
    if dtm_sampler is not None and vertical.any():
        ground = _ground_array(dtm_sampler, xyz[vertical, :2])
        keep = np.flatnonzero(vertical)
        vertical[keep[~(xyz[keep, 2] >= ground + 0.5)]] = False
    chosen = xyz[vertical, :2]
    if len(chosen) > max_points:
        chosen = chosen[np.linspace(0, len(chosen) - 1, max_points).astype(int)]
    return chosen if len(chosen) else None


def _facade_points(context: PointSet | None, footprint: Polygon, settings: dict) -> PointSet | None:
    """Points of ``context`` in the bounding box of the outline band that can hold the facade (None without context)."""
    if context is None or not len(context):
        return None
    xyz = np.asarray(context.xyz, dtype=float)
    margin = float(settings["max_outset_m"]) + 0.1
    x0, y0, x1, y1 = footprint.bounds
    chosen = (xyz[:, 0] >= x0 - margin) & (xyz[:, 0] <= x1 + margin) & (xyz[:, 1] >= y0 - margin) & (xyz[:, 1] <= y1 + margin)
    if not chosen.any():
        return None
    return context.subset(np.flatnonzero(chosen))


def _facade_inset(points: PointSet, partition: Partition, labels, planes: list[RoofPlane], footprint: Polygon, mesh: tuple,
                  *, dtm_sampler, ground_z, max_edge_m: float | None, ridge_weld_m: float, settings: dict, check_xyz: np.ndarray,
                  eaves_cfg: dict | None = None, outline_cfg: dict | None = None, photo_fn=None, squared: bool = False, seam=None) -> tuple:
    """Walls onto the measured facades, roof overhang as a slab (``buildings.facade_inset``); the input mesh on failure.

    A facade that IS a rectangle within the tolerance becomes that rectangle and the roof outline its parallel
    offset by the median overhang; the roof cells move onto that outline (:func:`partition_onto`) and the inset is built
    again on it (``squared``), so walls, overhang band and roof share sharp right angles.  Kept only when that mesh is
    valid; else the measured facade as before."""
    from samcloud.buildings.extrude import roof_top_function

    report: dict = {"applied": False}
    try:
        cells = [cell for cell in partition.cells]
        union_area = float(sum(cell.area for cell in cells))
        if not cells or abs(union_area - footprint.area) > max(0.05, 0.01 * footprint.area):
            report["reason"] = "partition does not tile the outline"
            return (*mesh, report)
        if not all(cell.is_valid for cell in cells) or abs(unary_union(cells).area - union_area) > max(0.05, 0.005 * union_area):
            report["reason"] = "partition cells are invalid or overlap"
            return (*mesh, report)
        labels = np.asarray(labels, dtype=int)

        def heights(cell: int, xy: np.ndarray) -> np.ndarray:
            label = int(labels[cell]) if cell < len(labels) else 0
            if not 0 < label <= len(planes):
                return np.full(len(xy), -np.inf)
            plane = planes[label - 1]
            return -(xy @ np.asarray(plane.normal[:2], dtype=float) + float(plane.d)) / float(plane.normal[2])

        offsets, edges = measure_facade_offsets(
            ccw_ring(footprint), np.asarray(points.xyz, dtype=float), points.normals, points.classes,
            ground_fn=(lambda xy: _ground_array(dtm_sampler, xy)) if dtm_sampler is not None else None,
            roof_fn=plane_roof_function(cells, heights), settings=settings,
        )
        shared = np.empty((0, 2, 2))
        if seam is not None:  # the wall towards a neighbour is the common border, no facade to look for
            ring = ccw_ring(footprint)
            border = on_seam(ring, seam)
            offsets[border] = 0.0
            shared = np.stack((ring, np.roll(ring, -1, axis=0)), axis=1)[border]
            squared = squared or bool(border.any())
        inset = np.abs(offsets).max(axis=1)[np.abs(offsets).max(axis=1) > 0]
        report.update({"edges": len(offsets), "inset_edges": int(len(inset)),
                       "median_inset_m": round(float(np.median(inset)), 3) if len(inset) else 0.0,
                       "edge_reports": edges})
        priority = np.array([float(edge.get("points", 0)) for edge in edges])
        facade, strips, reason, used = facade_polygon(footprint, offsets, settings, priority)
        report["used_edges"] = int((np.abs(used).max(axis=1) > 0).sum())
        fixed, used_area = settings.get("walls"), float(facade.area) if facade is not None else 0.0
        if fixed is not None and not fixed.is_empty:
            facade, strips = _facade_without_slivers(Polygon(fixed.exterior), footprint)
            reason, squared, outline_cfg = "walls as before the separation", True, {**(outline_cfg or {}), "enabled": False}
            report["fixed_walls"] = True
        elif facade is not None and settings.get("every_edge"):  # facades moved far in at a sharp corner leave a spike beyond it
            blunt = without_spikes(facade)
            if blunt is not facade:
                facade, strips = _facade_without_slivers(blunt, footprint)
                report["spikes_removed_m2"] = round(float(used_area - facade.area), 2)
        if facade is None:
            report["reason"] = reason
            if eaves_cfg is not None and eaves_cfg["enabled"] and eaves_cfg["parapet_mode"] == "element":
                # Flush facades (walls on the roof outline) still get their parapets measured; the mesh stays
                _flush_parapets(report, footprint, points, cells, heights, dtm_sampler, check_xyz, eaves_cfg, settings)
            return (*mesh, report)
        raw_facade, raw_strips = facade, strips
        alternative = None
        if outline_cfg is not None and outline_cfg["enabled"] and outline_cfg["on_facade"]:
            # The measured facade lines meet in sharp corners, nearly collinear pieces are one facade
            cleaned, clean_report = clean_outline(facade, outline_cfg, evidence_xy=_vertical_xy(points, dtm_sampler), photo_fn=photo_fn)
            report["outline_clean"] = {key: value for key, value in clean_report.items() if key != "sharp"}
            if clean_report.get("applied") and cleaned.is_valid and not cleaned.is_empty:
                facade, strips = _facade_without_slivers(cleaned, footprint)
                alternative = _facade_without_slivers(cleaned, footprint, drop_collinear_vertices=False)
                # the snapping onto the roof outline can leave centimetre jogs: one more cleaning pass, kept when valid
                again, again_report = clean_outline(facade, {**outline_cfg, "short_m": max(float(outline_cfg["short_m"]), 1.0)})
                if again_report.get("applied") and again.is_valid:
                    second = _facade_without_slivers(again, footprint, tolerance=0.02)
                    alternative = [second, alternative]
        if not squared and outline_cfg is not None and outline_cfg.get("enabled", True) and outline_cfg.get("square_roof_outline", True):
            from samcloud.buildings.outline_clean import rectangle_of

            square = rectangle_of(facade, outline_cfg)
            if square is not None:
                overhang = float(np.median(inset)) if len(inset) else 0.0
                outline = square.buffer(overhang, join_style=2) if overhang >= 0.05 else square
                outline = Polygon(np.asarray(outline.exterior.coords)[:-1, :2]) if isinstance(outline, Polygon) else None
                lost = float(footprint.difference(outline).area) if outline is not None else 0.0
                if outline is not None and (lost > 0.02 * footprint.area + 1.0 or outline.area > 1.05 * footprint.area + 1.0):
                    # The squared roof outline must keep the measured roof (lose at most 2 %, grow at most 5 %);
                    # else only the facade becomes the rectangle below (roof outline as measured)
                    report["rectangle"] = {"reason": f"squared roof outline {outline.area:.0f} m2 (loses {lost:.0f} m2) vs measured {footprint.area:.0f} m2"}
                    outline = None
                moved = partition_onto(partition, outline) if outline is not None and outline.is_valid else None
                if moved is not None:
                    again = _facade_inset(points, moved, labels, planes, outline, mesh, dtm_sampler=dtm_sampler, ground_z=ground_z,
                                          max_edge_m=max_edge_m, ridge_weld_m=ridge_weld_m, settings=settings, check_xyz=check_xyz,
                                          eaves_cfg=eaves_cfg, outline_cfg=outline_cfg, photo_fn=photo_fn, squared=True)
                    if again[3].get("applied"):
                        again[3]["rectangle"] = {"overhang_m": round(overhang, 3), "outline_area_m2": round(float(outline.area), 2)}
                        return again
                report.setdefault("rectangle", {"reason": "squared outline not built" if moved is not None else "the roof cells do not fit"})
        if not len(shared) and outline_cfg is not None and outline_cfg.get("enabled", True):
            # On a rectangular roof outline the facade is the rectangle too (parallel overhang band, sharp corners)
            from samcloud.buildings.outline_clean import rectangle_of

            if rectangle_of(footprint, outline_cfg) is not None and len(footprint.exterior.coords) == 5:
                squared = rectangle_of(facade, outline_cfg)
                if squared is not None and not footprint.contains(squared):
                    squared = squared.intersection(footprint)
                if isinstance(squared, Polygon) and squared.is_valid and squared.area > 0.5 * facade.area:
                    unsquared = (facade, strips)
                    facade, strips = squared, [part for part in getattr(footprint.difference(squared), "geoms", [footprint.difference(squared)])
                                               if isinstance(part, Polygon) and part.area > 1e-4]
                    report["facade_rectangle"] = True
        top = roof_top_function(partition, labels, planes, ground_z, ridge_weld_m)
        raised = None
        parapets: list[dict] = []
        if eaves_cfg is not None and eaves_cfg["enabled"]:
            # roof edge / fascia at the measured wall top where a parapet or upstand stands above the fitted plane
            inner_ring = offset_ring(ccw_ring(footprint), used)
            raised, eave_edges = measure_eaves(
                ccw_ring(footprint), inner_ring, np.asarray(points.xyz, dtype=float), points.normals, points.classes,
                roof_fn=plane_roof_function(cells, heights), ground_fn=(lambda xy: _ground_array(dtm_sampler, xy)) if dtm_sampler is not None else None,
                dsm_xyz=check_xyz, settings=eaves_cfg, soffit_thickness_m=float(settings["soffit_thickness_m"]),
            )
            report["eaves"] = {"raised_edges": len(raised), "edges": [edge for edge in eave_edges if edge.get("status") not in ("short edge", "not measured")]}
            if eaves_cfg["parapet_mode"] == "element":
                # Parapets are own elements, decided per edge and consistent per building; the mesh keeps the
                # plane height (only deep-fascia soffit bands still shape the mesh)
                parapets, parapet_report = harmonize_parapets(ccw_ring(footprint), inner_ring, eave_edges, eaves_cfg)
                report["parapet_report"] = parapet_report
                raised = [band for band in raised if band[1] is None]
        extra = alternative if isinstance(alternative, list) else ([alternative] if alternative is not None else [])
        first = [extra[0]] if len(extra) == 2 else []  # the twice-cleaned facade first, then the once-cleaned ones, then raw
        attempts = first + [(facade, strips)] + extra[len(first):] + ([(raw_facade, raw_strips)] if facade is not raw_facade else [])
        if report.get("facade_rectangle"):  # the rectangle first, the measured facade as the fallback
            attempts = [(facade, strips), unsquared] + [item for item in attempts if item[0] is not facade and item[0] is not unsquared[0]]
        if len(shared):  # a cleaned facade may not leave the common border
            attempts = [item for item in attempts if _keeps_border(item[0], shared)] or [(raw_facade, raw_strips)]
        if seam is not None:
            attempts = [_off_walls(*item, seam.walls, footprint) for item in attempts]
        failure = ""
        tries = [(cells, top, footprint, *item) for item in attempts]
        aligned = edges_on_walls(cells, attempts[0][0]) if (partition.straighten or {}).get("method") == "line_plan" else None
        if aligned is not None:  # first: roof edges without a measurable overhang exactly on the wall
            outline = unary_union(aligned)
            band = outline.difference(attempts[0][0])
            tries.insert(0, (aligned, roof_top_function(Partition(aligned, partition.adjacency), labels, planes, ground_z, ridge_weld_m), outline,
                             attempts[0][0], [part for part in getattr(band, "geoms", [band]) if isinstance(part, Polygon) and part.area > 1e-4]))
        for attempt, (cells_try, top_try, outline_try, facade_try, strips_try) in enumerate(tries):
            vertices, faces, roles = extrude_overhang(cells_try, top_try, facade_try, strips_try, ground_z, thickness=float(settings["soffit_thickness_m"]),
                                                      max_edge_m=max_edge_m, raised=raised)
            if raised:
                check = validate_model(vertices, faces, check_xyz, outline_try, vertical=True)
                if check["status"] != "ok":  # the raised edges broke the shell: plane heights everywhere
                    report.setdefault("eaves", {})["reason"] = f"raised mesh invalid: {check['reason']}"
                    report["eaves"]["raised_edges"] = 0
                    vertices, faces, roles = extrude_overhang(cells_try, top_try, facade_try, strips_try, ground_z, thickness=float(settings["soffit_thickness_m"]), max_edge_m=max_edge_m)
            check = validate_model(vertices, faces, check_xyz, outline_try, vertical=True)
            if check["status"] == "ok":
                facade = facade_try
                if facade_try is raw_facade and attempt:
                    report.setdefault("outline_clean", {})["reverted"] = f"cleaned facade gave an invalid shell ({failure})"
                break
            failure = check["reason"]
        else:
            report["reason"] = f"overhang mesh invalid: {failure}"
            return (*mesh, report)
        if parapets:
            report["parapets"] = snap_parapets(parapets, facade, eaves_cfg)
        report.update({"applied": True, "reason": reason, "facade_area_m2": round(float(facade.area), 2),
                       "outline_area_m2": round(float(footprint.area), 2), "facade_ring": np.asarray(facade.exterior.coords).round(4).tolist()})
        return vertices, faces, roles, report
    except Exception as exc:  # noqa: BLE001 - the roof-outline walls stay usable
        report["reason"] = f"facade inset failed: {type(exc).__name__}: {exc}"
        return (*mesh, report)


def _keeps_border(facade: Polygon, shared: np.ndarray, tolerance: float = 0.005) -> bool:
    """The facade still runs along the ``shared`` edges (K, 2, 2); their ends may move with the facades beside them."""
    band = facade.boundary.buffer(tolerance)
    for first, second in shared:
        length = float(np.linalg.norm(second - first))
        if length > 2.2:
            step = (second - first) / length
            if not band.covers(LineString((first + step, second - step))):
                return False
    return True


def _off_walls(facade: Polygon, strips: list, walls, footprint: Polygon) -> tuple:
    """``(facade, strips)`` ending at the ``walls`` of a neighbour where a facade beside the common border runs into them."""
    if facade.intersection(walls).area < 1e-3:
        return facade, strips
    left = facade.difference(walls)
    parts = [part for part in getattr(left, "geoms", [left]) if isinstance(part, Polygon) and not part.is_empty]
    return _facade_without_slivers(Polygon(max(parts, key=lambda part: part.area).exterior), footprint) if parts else (facade, strips)


def _onto_seam(partition: Partition, labels, planes: list[RoofPlane], footprint: Polygon, seam, ground, max_edge_m, ridge_weld_m: float,
               check_xyz: np.ndarray) -> tuple:
    """The roof cells continued to the walls of the higher neighbours: ``(partition, footprint, V, F, roles, info)`` or
    ``(None, ..., info)`` when nothing is to be moved or the mesh would be invalid."""
    cells, labels = list(partition.cells), np.asarray(labels, dtype=int)

    def roof_height(xy: np.ndarray) -> np.ndarray:
        result = np.full(len(xy), np.nan)
        for index, point in enumerate(xy):
            label = int(labels[int(np.argmin([cell.distance(Point(point)) for cell in cells]))])
            if 0 < label <= len(planes):
                plane = planes[label - 1]
                result[index] = -(float(np.asarray(plane.normal[:2], dtype=float) @ point) + float(plane.d)) / float(plane.normal[2])
        return result

    nothing = (None, None, None, None, None)
    outline = up_to_walls(footprint, seam, roof_height, check_xyz)
    info = {"applied": False, "added_m2": round(float(outline.area - footprint.area), 2)}
    if outline is footprint or footprint.symmetric_difference(outline).area < 1e-3:
        return (*nothing, {**info, "reason": "ends at the neighbour already"})
    moved = partition_onto(partition, outline)
    if moved is None:
        return (*nothing, {**info, "reason": "the roof cells do not fit"})
    vertices, faces, roles = extrude_lod22(moved, labels, planes, outline, ground, max_edge_m, ridge_weld_m=ridge_weld_m)
    check = validate_model(vertices, faces, check_xyz, outline)
    if check["status"] != "ok":
        return (*nothing, {**info, "reason": f"mesh invalid: {check['reason']}"})
    return moved, outline, vertices, faces, roles, {**info, "applied": True, "reason": ""}


PARAPET_FRAME_MAX_WIDTH_M = 1.5   # A roof cell along the outline at most this wide (mean) ...
PARAPET_FRAME_MAX_RAISE_M = 1.5   # ... and at most this far above its inner neighbour is a parapet top, not a roof level


def parapet_frame_labels(partition: Partition, labels, planes: list[RoofPlane], footprint: Polygon,
                         eaves_cfg: dict | None) -> tuple[np.ndarray, list[dict]]:
    """A narrow roof cell along the roof outline (mean width <= ``PARAPET_FRAME_MAX_WIDTH_M``, at least
    40 % of its boundary on the outline) lying ``min_raise_m`` .. ``PARAPET_FRAME_MAX_RAISE_M`` above the inner cell it
    shares the longest boundary with is the parapet's top, not a roof level: it takes that inner cell's roof plane, so
    the roof lies on its points and :func:`samcloud.buildings.eaves.measure_eaves` measures the parapet on that edge
    (a building was roofed at the 12.4 m parapet top over a 0.7 m step and lost its parapets).  Returns the labels for the
    facade inset and one record per relabelled cell."""
    labels = np.asarray(labels, dtype=int).copy()
    if eaves_cfg is None or not eaves_cfg.get("enabled", True) or len(partition.cells) < 2:
        return labels, []
    min_raise = float(eaves_cfg.get("min_raise_m", 0.15))
    outline = footprint.boundary.buffer(0.05)
    cells = list(partition.cells)

    def height(label: int, xy) -> float | None:
        if not 0 < label <= len(planes):
            return None
        plane = planes[label - 1]
        normal = np.asarray(plane.normal, dtype=float)
        return None if abs(normal[2]) < 0.5 else float(-(normal[0] * xy[0] + normal[1] * xy[1] + float(plane.d)) / normal[2])

    report: list[dict] = []
    for index, cell in enumerate(cells):
        if index >= len(labels) or not cell.is_valid or cell.length <= 0:
            continue
        width = float(cell.area / (cell.length / 2.0))
        if width > PARAPET_FRAME_MAX_WIDTH_M or float(cell.boundary.intersection(outline).length) < 0.4 * cell.length:
            continue
        shared = [(float(cell.boundary.intersection(other.buffer(0.05)).length), other_index) for other_index, other in enumerate(cells)
                  if other_index != index and other_index < len(labels) and int(labels[other_index]) != int(labels[index])]
        shared = [item for item in shared if item[0] > 0.5]
        if not shared:
            continue
        neighbour = max(shared)[1]
        point = cell.representative_point().coords[0]
        own, inner = height(int(labels[index]), point), height(int(labels[neighbour]), point)
        if own is None or inner is None or not min_raise <= own - inner <= PARAPET_FRAME_MAX_RAISE_M:
            continue
        report.append({"cell": index, "from_plane": int(labels[index]), "to_plane": int(labels[neighbour]),
                       "raise_m": round(own - inner, 3), "width_m": round(width, 2), "area_m2": round(float(cell.area), 2)})
        labels[index] = int(labels[neighbour])
    return labels, report


def partition_onto(partition: Partition, outline: Polygon) -> Partition | None:
    """The partition cells clipped to ``outline`` and the parts of ``outline`` no cell covers joined to the cell with the
    longest shared boundary (the roof planes on a regularised outline).  The cell order (= the roof labels)
    stays; None when a cell vanishes or a joined cell is no single polygon."""
    from samcloud.buildings.partition import _adjacency

    cells: list[Polygon] = []
    for cell in partition.cells:
        piece = cell.intersection(outline)
        parts = [part for part in getattr(piece, "geoms", [piece]) if isinstance(piece, Polygon) or isinstance(part, Polygon)]
        parts = [part for part in parts if isinstance(part, Polygon) and part.area > 1e-6]
        if not parts:
            return None
        cells.append(max(parts, key=lambda part: part.area))
    rest = outline.difference(unary_union(cells))
    for part in [part for part in getattr(rest, "geoms", [rest]) if isinstance(part, Polygon) and part.area > 1e-6]:
        shared = [float(part.buffer(1e-6).intersection(cell.boundary).length) for cell in cells]
        best = int(np.argmax(shared))
        if shared[best] <= 1e-6:
            continue
        joined = unary_union([cells[best], part]).buffer(0)
        if not isinstance(joined, Polygon):
            joined = joined.buffer(1e-7).buffer(-1e-7)
            if not isinstance(joined, Polygon):
                return None
        cells[best] = joined
    if abs(sum(cell.area for cell in cells) - outline.area) > max(0.05, 0.01 * outline.area):
        return None
    return Partition(cells, _adjacency(cells), outline, list(getattr(partition, "superstructures", []) or []),
                     getattr(partition, "feature_geometry", None), dict(getattr(partition, "straighten", {}) or {}))


def _squared_model(partition: Partition, labels, planes, footprint: Polygon, mesh: tuple, report: dict, ground, max_edge_m,
                   ridge_weld_m: float, check_xyz: np.ndarray, outline_cfg: dict | None) -> tuple:
    """When the roof outline IS a rectangle within the tolerance (:func:`samcloud.buildings.outline_clean.rectangle_of`),
    the partition is moved onto that rectangle and the LoD2 mesh is built again on it, BEFORE the facade inset (whose
    per-edge offsets then give a rectangular facade and a parallel overhang band).  Kept only when the mesh is valid and
    the roof fit does not get worse by more than 5 cm.  ``(partition, footprint, V, F, roles, report, info)``, or
    ``(None, ..., info)``."""
    from samcloud.buildings.outline_clean import rectangle_of

    info: dict = {"applied": False}
    try:
        if outline_cfg is not None and not outline_cfg.get("enabled", True):
            info["reason"] = "outline cleaning off"
            return (None, None, None, None, None, None, info)
        rect = rectangle_of(footprint, outline_cfg)
        if rect is None:
            info["reason"] = "not a rectangle"
            return (None, None, None, None, None, None, info)
        if len(footprint.exterior.coords) <= 5 and footprint.symmetric_difference(rect).area < 1e-4:
            info["reason"] = "already a rectangle"
            return (None, None, None, None, None, None, info)
        moved = partition_onto(partition, rect)
        if moved is None:
            info["reason"] = "the roof cells do not fit the rectangle"
            return (None, None, None, None, None, None, info)
        vertices, faces, roles = extrude_lod22(moved, labels, planes, rect, ground, max_edge_m, ridge_weld_m=ridge_weld_m)
        check = validate_model(vertices, faces, check_xyz, rect)
        if check["status"] != "ok":
            info["reason"] = f"squared mesh invalid: {check['reason']}"
            return (None, None, None, None, None, None, info)
        base = validate_model(mesh[0], mesh[1], check_xyz, footprint)
        if base.get("rmse") is not None and check.get("rmse") is not None and check["rmse"] > base["rmse"] + 0.05:
            info["reason"] = f"roof fit {check['rmse']:.3f} vs {base['rmse']:.3f}"
            return (None, None, None, None, None, None, info)
        info.update(applied=True, reason="rectangle", area_change_m2=round(float(rect.area - footprint.area), 3),
                    hausdorff_m=round(float(footprint.hausdorff_distance(rect)), 3))
        return (moved, rect, vertices, faces, roles, {**report, **check}, info)
    except Exception as exc:  # noqa: BLE001 - the outline stays as it was
        info["reason"] = f"failed: {type(exc).__name__}: {exc}"
        return (None, None, None, None, None, None, info)


def _without_micro_edges(polygon: Polygon, limit: float) -> Polygon:
    """Remove the vertices of edges shorter than ``limit`` (centimetre jogs left by snapping) while the polygon stays valid
    and its area changes by less than 0.05 m2 per vertex."""
    ring = [np.asarray(p, dtype=float) for p in np.asarray(polygon.exterior.coords)[:-1, :2]]
    changed = True
    while changed and len(ring) > 4:
        changed = False
        for index in range(len(ring)):
            if float(np.linalg.norm(ring[(index + 1) % len(ring)] - ring[index])) >= limit:
                continue
            for drop in (index, (index + 1) % len(ring)):
                trial = ring[:drop] + ring[drop + 1:]
                candidate = Polygon(trial)
                if candidate.is_valid and abs(candidate.area - Polygon(ring).area) < 0.05:
                    ring = trial
                    changed = True
                    break
            if changed:
                break
    result = Polygon(ring)
    return result if result.is_valid else polygon


def _align_to_outline(facade: Polygon, footprint: Polygon, tolerance: float) -> Polygon:
    """Whole facade edges that run within ``tolerance`` of (and parallel to) a roof-outline edge move onto that edge's
    line; the vertices are re-intersected, so every facade stays one straight line (no centimetre jogs)."""
    from samcloud.buildings.outline_clean import _intersect, ring_xy

    ring = ring_xy(facade)
    outline = ring_xy(footprint)
    count = len(ring)
    lines = []
    for i in range(count):
        a, b = ring[i], ring[(i + 1) % count]
        direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
        line = (a, direction)
        for j in range(len(outline)):
            p, q = outline[j], outline[(j + 1) % len(outline)]
            d = (q - p) / max(float(np.linalg.norm(q - p)), 1e-12)
            if abs(float(d[0] * direction[1] - d[1] * direction[0])) > math.sin(math.radians(1.0)):
                continue
            normal = np.array((-d[1], d[0]))
            if max(abs(float((a - p) @ normal)), abs(float((b - p) @ normal))) <= tolerance:
                line = (p, d if float(d @ direction) > 0 else -d)
                break
        lines.append(line)
    points = []
    for i in range(count):
        corner = _intersect(lines[i - 1], lines[i])
        points.append(ring[i] if corner is None or float(np.linalg.norm(corner - ring[i])) > 3.0 * tolerance + 0.05 else corner)
    aligned = Polygon(points)
    return aligned if aligned.is_valid and abs(aligned.area - facade.area) < 0.05 * facade.length + 0.5 else facade


def _facade_without_slivers(facade: Polygon, footprint: Polygon, tolerance: float = 0.05, drop_collinear_vertices: bool = True
                            ) -> tuple[Polygon, list[Polygon]]:
    """The cleaned facade snapped onto the roof outline where it runs within ``tolerance`` of it, and the band between
    them without slivers thinner than 2 x ``tolerance`` (they cannot be closed by the overhang shell); returns
    ``(facade, band strips)``."""
    import shapely
    from samcloud.buildings.outline_clean import drop_collinear

    snapped = _align_to_outline(facade, footprint, tolerance)
    band = footprint.difference(snapped).buffer(-tolerance, join_style=2).buffer(tolerance, join_style=2)
    outside = snapped.difference(footprint).buffer(-tolerance, join_style=2).buffer(tolerance, join_style=2)
    joined = unary_union([footprint.difference(band), outside.intersection(snapped.buffer(1e-6))]).buffer(0)
    parts = [part for part in getattr(joined, "geoms", [joined]) if isinstance(part, Polygon) and not part.is_empty]
    if not parts:
        return facade, [part for part in getattr(footprint.difference(facade), "geoms", [footprint.difference(facade)]) if isinstance(part, Polygon)]
    result = _without_micro_edges(Polygon(max(parts, key=lambda part: part.area).exterior), 2.0 * tolerance + 0.02)
    if drop_collinear_vertices:
        ring = drop_collinear(np.asarray(result.exterior.coords)[:-1, :2], 0.5, 0.005)
        candidate = Polygon(ring)
        result = candidate if candidate.is_valid and abs(candidate.area - result.area) < 0.05 else result
    band = footprint.difference(result)
    strips = [part for part in getattr(band, "geoms", [band]) if isinstance(part, Polygon) and part.area > 1e-4]
    return result, strips


def _flush_parapets(report: dict, footprint: Polygon, points: PointSet, cells: list, heights, dtm_sampler, check_xyz,
                    eaves_cfg: dict, settings: dict) -> None:
    """Parapets of a building whose walls stand on the roof outline (no facade offset): eaves measured on the outline."""
    ring = ccw_ring(footprint)
    _bands, eave_edges = measure_eaves(
        ring, ring, np.asarray(points.xyz, dtype=float), points.normals, points.classes,
        roof_fn=plane_roof_function(cells, heights), ground_fn=(lambda xy: _ground_array(dtm_sampler, xy)) if dtm_sampler is not None else None,
        dsm_xyz=check_xyz, settings=eaves_cfg, soffit_thickness_m=float(settings["soffit_thickness_m"]),
    )
    report["eaves"] = {"raised_edges": 0, "edges": [edge for edge in eave_edges if edge.get("status") not in ("short edge", "not measured")]}
    parapets, parapet_report = harmonize_parapets(ring, ring, eave_edges, eaves_cfg)
    report["parapet_report"] = parapet_report
    if parapets:
        report["parapets"] = snap_parapets(parapets, footprint, eaves_cfg)


def _building_mesh(points: PointSet, cfg: dict, context: PointSet | None = None):
    """The building mesh (:func:`samcloud.buildings.roof_form.building_mesh`) when ``buildings.roof_form`` is on.  A
    green roof is roof: vegetation points of ``context`` inside the building's plan hull and no lower than 1 m under the
    median roof point join the mesh (else the planted roof is a hole in it)."""
    from samcloud.buildings.green_roof import GREEN_CODES
    from samcloud.buildings.roof_form import building_mesh, roof_form_settings

    form_cfg = roof_form_settings((cfg.get("buildings") or {}).get("roof_form"))
    if not form_cfg["enabled"]:
        return None
    try:
        xyz = np.asarray(points.xyz, float)
        classes = np.asarray(points.classes) if getattr(points, "classes", None) is not None else np.empty(0)
        roof = xyz[np.isin(classes, (ROOF_FLAT, ROOF_INCLINED))] if len(classes) == len(xyz) else xyz[:0]
        if context is not None and getattr(context, "classes", None) is not None and len(roof) >= 50:
            from shapely.geometry import MultiPoint

            cxyz, ccls = np.asarray(context.xyz, float), np.asarray(context.classes)
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            # The cheap bounding box first, the class test only on its points (no isin over the whole cloud)
            near = np.flatnonzero((cxyz[:, 0] >= lo[0]) & (cxyz[:, 0] <= hi[0]) & (cxyz[:, 1] >= lo[1]) & (cxyz[:, 1] <= hi[1]))
            near = near[np.isin(ccls[near], GREEN_CODES) & (cxyz[near, 2] >= float(np.median(roof[:, 2])) - 1.0)]
            if len(near):
                hull = MultiPoint(roof[:: max(1, len(roof) // 5000), :2]).convex_hull
                near = near[shapely_contains(hull, cxyz[near, 0], cxyz[near, 1])]
                xyz = np.vstack([xyz, cxyz[near]])
        return building_mesh(xyz, form_cfg)
    except Exception as exc:  # noqa: BLE001 - no mesh: the existing roof route only
        logger.warning("building mesh failed: %s", exc)
        return None


def _with_roof_form_fit(model: BuildingModel, mesh) -> BuildingModel:
    """Check ``roof_form_fit`` of the final model: mesh roof against the BIM roof (RMSE, p90)."""
    record = model.heights.get("roof_form") if model.status != "failed" else None
    if mesh is None or not isinstance(record, dict):
        return model
    from samcloud.assistant.quality.realism_checks import parapet_zone
    from samcloud.buildings.roof_form import roof_form_fit

    try:
        zone = parapet_zone([(p["start"], p["end"], p.get("width")) for p in (model.heights.get("parapets") or []) if "start" in p and "end" in p])
        record["roof_form_fit"] = roof_form_fit(mesh, model.vertices, model.faces, model.face_roles, float(model.heights.get("ground", 0.0)), exclude=zone)
    except Exception as exc:  # noqa: BLE001
        record["roof_form_fit"] = {"error": f"{type(exc).__name__}: {exc}"}
    return model


def _roof_fit(candidate: tuple, check: np.ndarray) -> dict:
    """Roof RMSE / p90 of a candidate mesh against the measured roof points (the rules of roof_fit_strict)."""
    from samcloud.assistant.quality.realism_checks import mesh_fit_metrics

    vertices, faces, roles = candidate[4], candidate[5], candidate[6]
    return mesh_fit_metrics(vertices, faces, roles, check, np.full(len(check), ROOF_FLAT, dtype=np.uint16), facade=False)


ROOF_FORM_ASK_SHARE = 0.5   # the AI advisor is asked about a form down to this share of min_confidence (lower = noise)


def _ask_roof_form(advisor, question: str, recognized: dict, report: dict, footprint: Polygon, ground: float, mesh) -> bool:
    """True when the run's AI advisor picks the recognised form over the measured roof planes (None / no advisor = False)."""
    ai = resolve_advisor(advisor)
    if ai is None:
        return False
    form = str(recognized.get("form"))
    top = float(np.max(np.asarray(mesh[0], float)[:, 2])) if len(mesh[0]) else ground + 10.0
    context = {key: report.get(key) for key in ("confidence", "explained_share", "residual_m", "params", "fit_before", "fit_after", "reason")
               if report.get(key) is not None}
    choice = ai.ask("roof_form", question, [form, "measured_planes"], default="measured_planes", context=context,
                    photos=ai.site_photos(np.asarray(footprint.exterior.coords)[:-1], (ground, top)))
    if choice is not None:
        report["ai"] = choice
    return choice == form


def _form_candidate(selected: tuple, roof_source: PointSet, planes: list[RoofPlane], footprint: Polygon, ground: float, mesh,
                    form_cfg: dict, check: np.ndarray, build, advisor=None) -> tuple[tuple, dict]:
    """The roof form of the building mesh drives the roof.  A pitched / barrel form with confidence >= ``min_confidence``
    becomes idealised planes (:func:`samcloud.buildings.roof_form.form_planes`) built by the same candidate builder; it
    replaces ``selected`` only when its roof RMSE and p90 against the measured roof are not worse than ``fit_tolerance_m``
    (or when ``selected`` is no valid LoD2 roof).  Flat roofs keep their levels.  A form with a confidence from
    ``ROOF_FORM_ASK_SHARE`` x ``min_confidence`` goes to the run's AI advisor (:mod:`samcloud.assistant.advisor`); its
    choice still passes the fit check (geometry guards are never overridden).  Returns (candidate, report)."""
    from samcloud.buildings.roof_form import form_planes, recognize_roof, summary

    recognized = recognize_roof(mesh[0], mesh[1], footprint, ground, form_cfg)
    report = {**summary(recognized), "applied": False}
    if recognized.get("form") in ("flat", "none", "complex"):
        report["reason"] = f"{recognized.get('form')}: existing roof route"
        return selected, report
    minimum = float(form_cfg["min_confidence"])
    if recognized.get("confidence", 0.0) < minimum:
        report["reason"] = f"confidence {recognized.get('confidence')} < {form_cfg['min_confidence']}: existing roof route"
        if recognized.get("confidence", 0.0) < ROOF_FORM_ASK_SHARE * minimum or not _ask_roof_form(
                advisor, f"The script is unsure whether this roof is a {recognized.get('form')} roof (confidence below "
                f"{minimum}). Idealise it as {recognized.get('form')}, or keep the measured roof planes?",
                recognized, report, footprint, ground, mesh):
            return selected, report
        report["reason"] = f"confidence {recognized.get('confidence')} < {minimum}: AI advisor chose the {recognized.get('form')} form"
    idealised = form_planes(recognized, np.asarray(roof_source.xyz, float), planes, form_cfg)
    if idealised is None:
        report["reason"] = "no form planes from the measured roof: existing roof route"
        return selected, report
    report["planes"] = idealised[1]
    candidate = build(idealised[0])
    if candidate[-1]["status"] != "ok":
        report["reason"] = f"form roof invalid: {candidate[-1].get('reason')}"
        return selected, report
    after = _roof_fit(candidate, check)
    report["fit_after"] = after
    if selected[-1]["status"] != "ok":  # the DSM planes gave no valid LoD2 roof: the valid form roof replaces the fallback
        report.update(applied=True, reason=f"form roof valid where the measured planes failed ({selected[-1].get('reason')})")
        return candidate, report
    before = _roof_fit(selected, check)
    report["fit_before"] = before
    tolerance = float(form_cfg["fit_tolerance_m"])
    worse = [key for key in ("roof_rmse_m", "roof_p90_m") if before.get(key) is not None and (after.get(key) is None or after[key] > before[key] + tolerance)]
    if worse:
        report["reason"] = "form roof fits worse: " + ", ".join(f"{key} {after.get(key)} vs {before.get(key)}" for key in worse)
        return selected, report  # geometry fit guards are never overridden by the AI advisor
    report.update(applied=True, reason="form roof fits as well")
    return candidate, report


def reconstruct_building(instance_points: PointSet, building_id, **kwargs) -> BuildingModel:
    """Reconstruct one building (:func:`_reconstruct_closed`).  Covered walkway: the parts of it that are open
    underneath (:func:`samcloud.buildings.canopies.open_parts`: ground seen below the roof, no walls down to it) are cut
    off: the building is rebuilt without their points and they are returned as canopy records in
    ``model.heights["open_parts"]`` (the pipeline makes them canopies of this building: a roof slab with columns only
    where columns are measured, never a closed box to the ground).  ``buildings.canopies.open_parts: false`` = off."""
    cfg = kwargs.get("config") or load_drone_config()
    mesh = _building_mesh(instance_points, cfg, kwargs.get("context_points"))
    first = _with_roof_form_fit(_closed_best(instance_points, building_id, kwargs, mesh), mesh)

    def best(note: dict) -> BuildingModel:
        chosen = _best_roof(first, instance_points, building_id, kwargs, mesh, cfg)
        result = first if chosen is first else _with_roof_form_fit(chosen, mesh)
        result.heights.update(note)
        return result

    canopy_cfg = (cfg.get("buildings") or {}).get("canopies") or {}
    context = kwargs.get("context_points")
    if (first.status != "ok" or not canopy_cfg.get("enabled", True) or not canopy_cfg.get("open_parts", True)
            or context is None or getattr(context, "classes", None) is None or kwargs.get("dtm_sampler") is None):
        return best({})
    try:
        from samcloud.buildings.canopies import open_parts

        # found on the first build, whichever roof is kept in the end
        parts = open_parts(first, np.asarray(context.xyz, float), np.asarray(context.classes), kwargs["dtm_sampler"], canopy_cfg)
        separated = kwargs.get("seam") is not None or "to_roof_edge" in ((cfg.get("buildings") or {}).get("separation") or {})
        if separated:
            from samcloud.buildings.canopies import roof_footprint

            parts = keeps_together(roof_footprint(first.vertices, first.faces, first.face_roles), parts)
        if not parts:
            return best({})
        region = unary_union([Polygon(part["outline"]) for part in parts]).buffer(0.05, join_style=2)
        xyz = np.asarray(instance_points.xyz, float)
        keep = ~np.asarray(shapely_contains(region, xyz[:, 0], xyz[:, 1]), dtype=bool)
        dsm = kwargs.get("dsm_roof_points")
        again = dict(kwargs)
        if dsm is not None and len(dsm):
            dsm = np.asarray(dsm, float)
            again["dsm_roof_points"] = dsm[~np.asarray(shapely_contains(region, dsm[:, 0], dsm[:, 1]), dtype=bool)]
        existing = kwargs.get("exclude_footprints")  # a geometry (the union of the other buildings) or None
        again["exclude_footprints"] = region if existing is None or existing.is_empty else unary_union([existing, region])
        again["cut_footprint"] = region
        rest = instance_points.subset(np.flatnonzero(keep))
        rebuilt = _with_roof_form_fit(_best_roof(_closed_best(rest, building_id, again, mesh), rest, building_id, again, mesh, cfg), mesh)
        if rebuilt.status != "ok":
            return best({"open_parts_reverted": f"rebuilt without the open parts: {rebuilt.status} {rebuilt.reason}"})
        from samcloud.buildings.canopies import roof_footprint

        outline = roof_footprint(rebuilt.vertices, rebuilt.faces, rebuilt.face_roles)
        records = []
        for part in parts:  # the canopy ends at the rebuilt roof (no slab inside the building)
            piece = Polygon(part["outline"]).difference(outline)
            piece = max(getattr(piece, "geoms", [piece]), key=lambda item: item.area) if not piece.is_empty else piece
            if isinstance(piece, Polygon) and piece.area >= 2.0:
                records.append({**part, "outline": np.asarray(piece.exterior.coords)[:-1, :2].round(4).tolist(), "area_m2": round(float(piece.area), 2)})
        rebuilt.heights["open_parts"] = records
        if separated and dsm is not None and len(dsm) and rebuilt.heights.get("chimneys"):  # the edge of the open part is no chimney either
            above = float(chimney_settings((cfg.get("buildings") or {}).get("chimneys"))["pipe_above_roof_m"])
            rebuilt.heights["chimneys"] = own_chimneys(rebuilt.heights["chimneys"], dsm, kwargs.get("seam"), above)
        return rebuilt
    except Exception as exc:  # noqa: BLE001 - the closed building stays
        return best({"open_parts_error": f"{type(exc).__name__}: {exc}"})


def _best_roof(first: BuildingModel, instance_points: PointSet, building_id, kwargs: dict, mesh, cfg: dict) -> BuildingModel:
    """A difficult roof (``first``: its build) is built a second time, generalised harder; the measurably better one is kept and logged in
    ``model.heights["roof_choice"]`` (:mod:`samcloud.buildings.roof_choice`)."""
    from samcloud.buildings import roof_choice

    settings = roof_choice.settings_of((cfg.get("buildings") or {}).get("roof_choice"))
    dsm = kwargs.get("dsm_roof_points")
    if not settings["enabled"] or first.status != "ok" or dsm is None or not len(dsm):
        return first
    try:
        from samcloud.buildings.canopies import roof_footprint

        dsm = np.asarray(dsm, float)
        source = kwargs.get("context_points")
        source = instance_points if source is None or not len(source) else source
        reference, is_roof = roof_choice.measured_roof(dsm[dsm[:, 2] >= first.heights["ground"] + 1.5], source.xyz, source.classes)
        outline = roof_footprint(first.vertices, first.faces, first.face_roles)
        before = roof_choice.measure(first, reference, outline)
        if not roof_choice.difficult(before, settings):
            return first
        method = (first.heights.get("footprint_choice") or {}).get("chosen") or (first.heights.get("footprint") or {}).get("method")
        second = _reconstruct_closed(instance_points, building_id, **{**kwargs, "config": roof_choice.variant_config(cfg, settings, method)},
                                     roof_mesh=mesh)
        if second.status != "ok":
            first.heights["roof_choice"] = {"chosen": "first", "reason": f"second build {second.status}: {second.reason}", "first": before}
            return first
        second.faces = without_slivers(second.vertices, second.faces, second.face_roles)
        region = unary_union([outline, roof_footprint(second.vertices, second.faces, second.face_roles)])
        cell = float(kwargs.get("dsm_cell_area_m2", 0.01))
        roof = reference[is_roof]
        before, after = (roof_choice.measure(model, reference, region, roof, cell) for model in (first, second))
        after["gain"] = roof_choice.gain(before, after, settings) if None not in (before["p90_m"], after["p90_m"]) else None
        chosen = first
        if roof_choice.second_is_better(before, after, settings):
            after["lost_patch_m2"] = roof_choice.lost_patch(first, second, roof, cell)
            if after["lost_patch_m2"] <= settings["max_lost_patch_m2"]:
                records, lost = _openings_of_first(first, second, instance_points, kwargs, cfg)
                after["openings_lost"] = len(lost)
                if not lost:
                    chosen = second
                    second.heights["first_openings"] = records
        if chosen is second and "footprint_choice" in first.heights:
            second.heights["footprint_choice"] = first.heights["footprint_choice"]
        chosen.heights["roof_choice"] = {"chosen": "second" if chosen is second else "first", "first": before, "second": after}
        logger.info("building %s roof built twice: %s", building_id, chosen.heights["roof_choice"])
        return chosen
    except Exception as exc:  # noqa: BLE001 - the first model stays
        first.heights["roof_choice"] = {"chosen": "first", "reason": f"choice failed: {type(exc).__name__}: {exc}"}
        return first


def _openings_of_first(first: BuildingModel, second: BuildingModel, instance_points: PointSet, kwargs: dict, cfg: dict) -> tuple[list[dict], list[dict]]:
    """The windows and doors measured on the ``first`` model and those of them no wall of ``second`` can carry."""
    from samcloud.buildings.facades import facade_surfaces
    from samcloud.buildings.openings import carry_openings, detect_building_openings, opening_records

    def found(model: BuildingModel, walls: list) -> list:
        return detect_building_openings(instance_points, model, [], dtm_sampler=kwargs["dtm_sampler"], config=cfg,
                                        context_points=kwargs.get("context_points"), surfaces=walls)[0]

    records = []
    for as_numbered in (False, True):  # two walls 10 cm apart joined into one surface can stand too far off the points of one of them
        walls = facade_surfaces(first, [], as_numbered=as_numbered)
        records += [record for record in opening_records(found(first, walls), walls) if record["points"]]  # a hole without window points is no evidence
    walls = facade_surfaces(second, [])
    return records, carry_openings(records, found(second, walls), walls)[1]


def shapely_contains(polygon, x, y):
    import shapely

    return shapely.contains_xy(polygon, x, y)


def _reconstruct_closed(
    instance_points: PointSet,
    building_id,
    *,
    dtm_sampler,
    base_sampler=None,
    config=None,
    dsm_roof_points: np.ndarray | None = None,
    dsm_cell_area_m2: float = 0.01,
    cut_by_boundary: bool = False,
    context_points: PointSet | None = None,
    corner_photos=None,
    exclude_footprints=None,
    cut_footprint=None,
    roof_mesh=None,
    seam=None,
) -> BuildingModel:
    """Reconstruct one building (see :func:`_reconstruct_building`).

    ``corner_photos`` (optional ``samcloud.assistant.photo_evidence.PhotoSource``): SAM label rasters of the photos as a
    second evidence for round vs. sharp corners (:mod:`samcloud.buildings.corner_photos`); None = the points decide.

    When the cleaned source outline (``buildings.outline_clean``) makes the facade inset fail (an invalid overhang
    shell), the building is rebuilt once on the uncleaned source outline (the facade polygon is still cleaned) and that
    model is kept when its facade inset works: measured facades beat a cleaned roof outline."""
    kwargs = dict(dtm_sampler=dtm_sampler, base_sampler=base_sampler, config=config, dsm_roof_points=dsm_roof_points,
                  dsm_cell_area_m2=dsm_cell_area_m2, cut_by_boundary=cut_by_boundary, context_points=context_points,
                  corner_photos=corner_photos, exclude_footprints=exclude_footprints, cut_footprint=cut_footprint, roof_mesh=roof_mesh, seam=seam)
    model = _reconstruct_building(instance_points, building_id, **kwargs)
    cfg = config or load_drone_config()
    settings = cfg.get("buildings", {})
    if model.status != "ok" and (settings.get("separation") or {}).get("to_roof_edge"):  # never lose a building to its roof edge
        settings = {**settings, "separation": {**settings["separation"], "to_roof_edge": False, "roof_outline": None}}
        cfg = {**cfg, "buildings": settings}
        kwargs["config"] = cfg
        model = _reconstruct_building(instance_points, building_id, **kwargs)
    if model.status == "ok" and (model.heights.get("outline_extension") or {}).get("applied"):
        # the roof extension must not cost outline quality: built once more without it, the cleaner outline wins
        plain_cfg = {**cfg, "buildings": {**settings, "roof_closure": {**dict(settings.get("roof_closure") or {}), "extend_to_roof": False}}}
        plain = _reconstruct_building(instance_points, building_id, **{**kwargs, "config": plain_cfg})
        if plain.status == "ok" and _outline_defects(plain) < _outline_defects(model):
            plain.heights["outline_extension"] = {**model.heights["outline_extension"], "applied": False,
                                                  "reverted": f"outline defects {_outline_defects(model)} with the extension vs {_outline_defects(plain)}"}
            fills = green_roof_fills(model, plain)
            if fills:  # The green roof edge stays roof without changing the facades
                plain.heights["roof_fills"] = fills
            model = plain
    if model.status == "ok" and _used_rectangle(model):
        # The rectangle must not cost outline quality either: once more without it, the cleaner outline wins.
        # ... nor roof / facade fit: the rectangle is kept only when roof_fit, roof_fit_strict, roof_above_points
        # and facade_fit are not worse than without it (2 cm RMSE / p90, 2 % share), see :func:`_rectangle_fit_verdict`
        plain_cfg = {**cfg, "buildings": {**settings, "outline_clean": {**dict(settings.get("outline_clean") or {}), "rectangle_iou": 2.0}}}
        plain = _reconstruct_building(instance_points, building_id, **{**kwargs, "config": plain_cfg})
        if plain.status == "ok":
            reason = ""
            if _outline_defects(plain) < _outline_defects(model):
                reason = f"outline defects {_outline_defects(model)} as a rectangle vs {_outline_defects(plain)}"
            verdict = _rectangle_fit_verdict(model, plain, context_points if context_points is not None else instance_points)
            model.heights["rectangle_fit"] = verdict
            if not reason and not verdict["kept"]:
                reason = verdict["reason"]
            if not reason and "overhang_m" in ((model.heights.get("facade_inset") or {}).get("rectangle") or {}):
                model = _inner_rectangle_variant(model, plain, verdict, instance_points, building_id, kwargs, cfg, settings,
                                                 context_points if context_points is not None else instance_points)
            if reason:
                plain.heights["rectangle"] = {**(model.heights.get("rectangle") or {}), "applied": False, "reverted": reason}
                plain.heights["rectangle_fit"] = verdict
                model = plain
    inset = model.heights.get("facade_inset") or {}
    cleaned = (model.heights.get("outline_clean") or {}).get("applied")
    if model.status != "ok" or not cleaned or inset.get("applied") or not str(inset.get("reason", "")).startswith("overhang mesh invalid"):
        return model
    retry_cfg = {**cfg, "buildings": {**settings, "outline_clean": {**dict(settings.get("outline_clean") or {}), "on_source": False}}}
    retry = _reconstruct_building(instance_points, building_id, **{**kwargs, "config": retry_cfg})
    if retry.status == "ok" and (retry.heights.get("facade_inset") or {}).get("applied"):
        retry.heights["outline_clean"] = {**(model.heights.get("outline_clean") or {}), "applied": False,
                                          "reverted": "source outline kept: the facade inset failed on the cleaned outline"}
        return retry
    return model


GREEN_FILL_MIN_M2 = 4.0   # A green roof edge left out of the outline at least this large becomes a roof fill


def green_roof_fills(extended: BuildingModel, plain: BuildingModel) -> list[dict]:
    """When the roof extension was reverted for a cleaner outline, the parts of the extended
    roof that are green roof (``heights["green_roof"]["polygons"]``) stay roof as roof fills (IfcSlab ROOF
    "Dachergaenzung" at the roof height next to them, no wall: ``base_z`` = slab bottom): only the roof outline grows,
    the facades of the plain model stay as they are."""
    green = (extended.heights.get("green_roof") or {}).get("polygons") or []
    big, small = _roof_outline_of(extended), _roof_outline_of(plain)
    if not green or big is None or small is None:
        return []
    green_area = unary_union([Polygon(p).buffer(0) for p in green if len(p) >= 3]).buffer(0.3)
    extra = big.difference(small.buffer(0.05, join_style=2)).buffer(-0.1, join_style=2).buffer(0.1, join_style=2)
    from samcloud.buildings.canopies import roof_height_in

    fills = []
    for part in getattr(extra, "geoms", [extra]):
        if not isinstance(part, Polygon) or part.area < GREEN_FILL_MIN_M2 or part.intersection(green_area).area < 0.5 * part.area:
            continue
        part = part.simplify(0.1)
        top = roof_height_in(extended.vertices, extended.faces, extended.face_roles, part) if isinstance(part, Polygon) else None
        if top is None:
            continue
        fills.append({"id": f"building-{int(plain.building_id)}-roof-fill-{len(fills) + 1}", "outline": np.asarray(part.exterior.coords)[:-1, :2].round(4).tolist(),
                      "top_z": round(top, 4), "base_z": round(top - 0.2, 4), "thickness": 0.2, "area_m2": round(float(part.area), 2),
                      "evidence": "green roof (points)", "source": "pipeline"})
    return fills


RECTANGLE_FIT_TOLERANCE_M = 0.02      # The rectangle may cost at most this much roof RMSE / p90 ...
RECTANGLE_FIT_TOLERANCE_SHARE = 0.02  # ... and this much share (roof above / missing, facade off its points)


def _roof_outline_of(model: BuildingModel):
    from shapely.geometry import Polygon as _Polygon

    v, f, r = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
    tops = [_Polygon(v[t][:, :2]) for t in f[r == 2]]
    tops = [p for p in tops if p.is_valid and p.area > 1e-6]
    return unary_union(tops) if tops else None


def _building_fit(model: BuildingModel, points: PointSet, outline) -> dict:
    """:func:`samcloud.assistant.quality.realism_checks.mesh_fit_metrics` of a model against the points around it."""
    from samcloud.assistant.quality.realism_checks import mesh_fit_metrics, parapet_zone

    v = np.asarray(model.vertices, float)
    xyz = np.asarray(points.xyz, float)
    lo, hi = v.min(axis=0) - 1.0, v.max(axis=0) + 1.0
    near = np.all((xyz[:, :2] >= lo[:2]) & (xyz[:, :2] <= hi[:2]), axis=1)
    classes = np.asarray(points.classes)[near] if getattr(points, "classes", None) is not None else np.zeros(int(near.sum()), dtype=np.uint16)
    zone = parapet_zone([(p["start"], p["end"], p.get("width")) for p in (model.heights.get("parapets") or []) if "start" in p and "end" in p])
    return mesh_fit_metrics(v, np.asarray(model.faces, int), np.asarray(model.face_roles), xyz[near], classes, outline, zone)


def _rectangle_fit_verdict(rectangle: BuildingModel, plain: BuildingModel, points: PointSet) -> dict:
    """Keep the rectangle model only when no fit gets worse than the model without the rectangle rule beyond the
    tolerances (roof RMSE / p90 +2 cm, roof above its points / roof missing +2 %, facade on its points -2 %)."""
    try:
        outlines = [o for o in (_roof_outline_of(rectangle), _roof_outline_of(plain)) if o is not None]
        outline = unary_union(outlines) if outlines else None
        with_rule, without = _building_fit(rectangle, points, outline), _building_fit(plain, points, outline)
    except Exception as exc:  # noqa: BLE001 - unmeasurable: the plain model (no rule) is the safe side
        return {"kept": False, "reason": f"fit not measurable: {type(exc).__name__}: {exc}"}
    worse = []
    for key, sign, tolerance in (("roof_rmse_m", 1, RECTANGLE_FIT_TOLERANCE_M), ("roof_p90_m", 1, RECTANGLE_FIT_TOLERANCE_M),
                                 ("roof_above_share", 1, RECTANGLE_FIT_TOLERANCE_SHARE), ("roof_missing_share", 1, RECTANGLE_FIT_TOLERANCE_SHARE),
                                 ("facade_good_share", -1, RECTANGLE_FIT_TOLERANCE_SHARE)):
        a, b = with_rule.get(key), without.get(key)
        if a is not None and b is not None and sign * (a - b) > tolerance:
            worse.append(f"{key} {a} vs {b}")
    return {"kept": not worse, "reason": ("rectangle fits worse: " + ", ".join(worse)) if worse else "rectangle fits as well",
            "with_rectangle": with_rule, "without_rectangle": without}


def _inner_rectangle_variant(squared: BuildingModel, plain: BuildingModel, verdict: dict, instance_points: PointSet, building_id,
                             kwargs: dict, cfg: dict, settings: dict, points: PointSet) -> BuildingModel:
    """The rectangle guard compares three variants - squared roof outline (``squared``), the facade
    rectangle inside the measured roof outline (built here with ``outline_clean.square_roof_outline: false``) and the
    measured outline (``plain``).  The inner variant replaces the squared one when it is not worse than the measured one
    (:func:`_rectangle_fit_verdict`) and its facade lies on its points clearly better (+1 %) without a worse roof (+2 cm)."""
    inner_cfg = {**cfg, "buildings": {**settings, "outline_clean": {**dict(settings.get("outline_clean") or {}), "square_roof_outline": False}}}
    inner = _reconstruct_building(instance_points, building_id, **{**kwargs, "config": inner_cfg})
    record = {"squared": {k: verdict["with_rectangle"].get(k) for k in ("roof_rmse_m", "facade_good_share")}}
    if inner.status != "ok" or not _used_rectangle(inner):
        squared.heights["rectangle_fit"] = {**verdict, "variants": {**record, "inner": "not built"}}
        return squared
    inner_verdict = _rectangle_fit_verdict(inner, plain, points)
    a, b = verdict["with_rectangle"], inner_verdict["with_rectangle"]
    record["inner"] = {k: b.get(k) for k in ("roof_rmse_m", "facade_good_share")}
    record["measured"] = {k: verdict["without_rectangle"].get(k) for k in ("roof_rmse_m", "facade_good_share")}
    better = (inner_verdict["kept"] and None not in (a.get("facade_good_share"), b.get("facade_good_share"))
              and b["facade_good_share"] >= a["facade_good_share"] + 0.01
              and (a.get("roof_rmse_m") is None or b.get("roof_rmse_m") is None or b["roof_rmse_m"] <= a["roof_rmse_m"] + RECTANGLE_FIT_TOLERANCE_M))
    chosen = inner if better else squared
    chosen.heights["rectangle_fit"] = {**(inner_verdict if better else verdict), "variants": {**record, "chosen": "inner" if better else "squared"}}
    return chosen


def _used_rectangle(model: BuildingModel) -> bool:
    """True when a rectangle rule shaped the model (roof outline, source outline cleaning or the facade inset)."""
    heights = model.heights or {}
    inset = heights.get("facade_inset") or {}
    return bool((heights.get("rectangle") or {}).get("applied") or "rectangle" in ((heights.get("outline_clean") or {}).get("steps") or [])
                or inset.get("rectangle") or inset.get("facade_rectangle")
                or "rectangle" in ((inset.get("outline_clean") or {}).get("steps") or []))


def _outline_defects(model: BuildingModel) -> int:
    """Kinks plus irregular corners of the wall-foot outline of a model (the outline-clean checks' rules)."""
    try:
        import shapely

        from samcloud.assistant.quality.outdoor_geometry import _ring, facade_kinks, irregular_corners

        v, f, r = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
        ground = f[r == 0]
        union = shapely.union_all(shapely.polygons(np.concatenate([v[ground][:, :, :2], v[ground][:, :1, :2]], axis=1)), grid_size=1e-4)
        parts = [part for part in getattr(union, "geoms", [union]) if isinstance(part, Polygon)]
        ring = _ring(max(parts, key=lambda part: part.area))
        return len(facade_kinks(ring)) + len(irregular_corners(ring))
    except Exception:  # noqa: BLE001
        return 10**6


CHOICE_FACADE_GAIN = 0.05   # The facade-arrangement model must fit its facade points this much better (facade_fit rule) ...
CHOICE_ROOF_LOSS_M = 0.10   # ... and its roof p90 may be at most this much worse than the previous method's model ...
CHOICE_ROOF_MISSING = 0.02  # ... and it may leave at most this much more of the measured roof uncovered (probe: the
                            # arrangement keeps the overhang outside the roof: roof holes of a test project 0.73 -> 0.42 without this)


FOOTPRINT_ASK_BAND = 0.1  # area / width within 10 % of the plausibility limit: the AI advisor may decide the outline


def _choose_footprint(arranged: Polygon, instance_points: PointSet, settings: dict, report: dict, dtm_sampler, advisor=None) -> Polygon:
    """A facade-arrangement outline below the plausibility limits (area / width of ``buildings.plausibility``) gives
    way to the previous method (walls on the facade traces of a narrow annex or a shed lie inside its roof overhang: in
    the A/B run 2.41 m < 2.5 m wide, 9.6 m2 < 10 m2 rejected four buildings the previous outline keeps).  Within
    ``FOOTPRINT_ASK_BAND`` of a limit the run's AI advisor may decide.  Returns ``arranged`` or an empty polygon (= previous method)."""
    plausible = settings.get("plausibility") or {}
    ring = np.asarray(arranged.minimum_rotated_rectangle.exterior.coords[:-1], dtype=float)
    width = float(np.min(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1))) if len(ring) else 0.0
    min_area, min_width = float(plausible.get("min_area_m2", 10.0)), float(plausible.get("min_width_m", 2.5))
    implausible = arranged.area < min_area or width < min_width
    ai = resolve_advisor(advisor)
    if ai is not None and (abs(arranged.area / min_area - 1.0) <= FOOTPRINT_ASK_BAND or abs(width / min_width - 1.0) <= FOOTPRINT_ASK_BAND):
        xyz = np.asarray(instance_points.xyz, float)
        choice = ai.ask("footprint_outline", "This building is close to the size limit of the facade-trace outline. Which outline "
                        "is right: walls on the measured facade traces (facade_arrangement) or the previous facade-plane outline (previous)?",
                        ["facade_arrangement", "previous"], default="previous" if implausible else "facade_arrangement",
                        context={"area_m2": round(arranged.area, 2), "width_m": round(width, 2), "min_area_m2": min_area, "min_width_m": min_width},
                        photos=ai.site_photos(np.asarray(arranged.exterior.coords)[:-1], (float(xyz[:, 2].min()), float(np.percentile(xyz[:, 2], 95)))))
        if choice is not None:
            report["ai"] = choice
            implausible = choice == "previous"
    if implausible:
        report["reason"] = f"facade outline implausible ({arranged.area:.1f} m2, {width:.2f} m wide): previous method"
        return Polygon()
    return arranged


def _model_fit(model: BuildingModel, context: PointSet | None, fallback: PointSet, outline: Polygon | None = None) -> dict:
    """Facade fit (the ``outdoor.facade_fit`` rule: wall area whose facade points lie within 10 cm), roof p90 / RMSE
    (``roof_fit_strict`` rules) and, inside ``outline``, the share of measured roof cells without a model roof (the
    ``roof_holes`` evidence) of one model against the cloud around it."""
    from samcloud.assistant.quality.realism_checks import FACADE_CODES, FACADE_NEAR_M, _facade_areas, mesh_fit_metrics

    source = context if context is not None and getattr(context, "classes", None) is not None else fallback
    xyz, classes = np.asarray(source.xyz, float), np.asarray(source.classes)
    v, f, r = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
    lo, hi = v.min(axis=0) - FACADE_NEAR_M, v.max(axis=0) + FACADE_NEAR_M
    near = np.flatnonzero((xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0]) & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1]))
    facade = xyz[near[np.isin(classes[near], FACADE_CODES)]]
    good, bad, _d = _facade_areas(v, f[r == 1], facade) if len(facade) >= 50 else (0.0, 0.0, [])
    roof = mesh_fit_metrics(v, f, r, xyz[near], classes[near], outline=outline, facade=False)
    return {"facade": round(good / (good + bad), 3) if good + bad > 0 else None, "roof_p90_m": roof.get("roof_p90_m"),
            "roof_missing": roof.get("roof_missing_share")}


def _closed_best(instance_points: PointSet, building_id, kwargs: dict, mesh) -> BuildingModel:
    """With ``buildings.footprint.method: facade_arrangement`` the building is also built with the previous outline
    method and the model whose walls fit the facade points better is kept (``CHOICE_*``; a tie keeps the previous one).

    A/B on the three test projects (k18_probe/eval_ab.json, buildings both methods built): facade fit 0.48 -> 0.68
    (test project 1), 0.70 -> 0.89 (test project 2) with the arrangement alone, but it also made some facades worse (gcp building-1
    0.64 -> 0.55) and lost buildings; a per-building choice on a cheap outline proxy picked wrongly (test project 2, building-6
    0.80 rejected).  Choosing on the built models costs one more reconstruction per building."""
    cfg = kwargs.get("config") or load_drone_config()
    first = _reconstruct_closed(instance_points, building_id, **kwargs, roof_mesh=mesh)
    outline = (first.heights or {}).get("footprint") or {}
    if outline.get("method") != "facade_arrangement" or outline.get("reason"):
        return first  # the previous method built it already
    try:
        return _choose_model(first, instance_points, building_id, kwargs, mesh, cfg)
    except Exception as exc:  # noqa: BLE001 - the comparison failed: the facade-arrangement model already built stays
        first.heights["footprint_choice"] = {"chosen": "facade_arrangement", "reason": f"choice failed: {type(exc).__name__}: {exc}"}
        return first


CHOICE_ASK_BAND = 2 * CHOICE_FACADE_GAIN  # facade fits closer than this (roof guards passed): the AI advisor may pick the model
CHOICE_TIE_RMSE_SHARE = 0.05  # roof RMSEs within 5 % (relative) ...
CHOICE_TIE_RMSE_M = 0.01      # ... or 0.01 m of each other are a tie: the straighter outline wins (straight facades, clear edges)


def _outline_corners(model: BuildingModel) -> int:
    """Corners (turn > 3 degrees) of the wall-foot outline of a model; collinear wall-foot nodes do not count."""
    try:
        import shapely

        v, f, r = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
        ground = f[r == 0]
        union = shapely.union_all(shapely.polygons(np.concatenate([v[ground][:, :, :2], v[ground][:, :1, :2]], axis=1)), grid_size=1e-4)
        ring = np.asarray(max(getattr(union, "geoms", [union]), key=lambda part: part.area).exterior.coords)[:-1, :2]
        edge = np.roll(ring, -1, axis=0) - ring
        angle = np.arctan2(edge[:, 1], edge[:, 0])
        turn = np.abs((np.degrees(angle - np.roll(angle, 1)) + 180.0) % 360.0 - 180.0)
        return int((turn > 3.0).sum())
    except Exception:  # noqa: BLE001
        return 10**6


def straightness_tiebreak(first: BuildingModel, second: BuildingModel, fit_first: dict, fit_second: dict) -> str | None:
    """``"first"`` / ``"second"`` when both models pass the roof guards against each other (p90 within
    ``CHOICE_ROOF_LOSS_M``, uncovered roof within ``CHOICE_ROOF_MISSING``) and their roof RMSEs tie
    (``CHOICE_TIE_RMSE_SHARE`` / ``CHOICE_TIE_RMSE_M``) and their facade fits differ by less than ``CHOICE_FACADE_GAIN``
    (or one is unmeasured): the one with fewer outline defects (kinks, irregular corners),
    then fewer corners, wins.  None = no tie (the fit decides)."""
    def guard(a: dict, b: dict) -> bool:
        return ((a.get("roof_p90_m") is None or b.get("roof_p90_m") is None or a["roof_p90_m"] <= b["roof_p90_m"] + CHOICE_ROOF_LOSS_M)
                and (a.get("roof_missing") is None or b.get("roof_missing") is None or a["roof_missing"] <= b["roof_missing"] + CHOICE_ROOF_MISSING))

    facade_first, facade_second = fit_first.get("facade"), fit_second.get("facade")
    if facade_first is not None and facade_second is not None and abs(facade_first - facade_second) >= CHOICE_FACADE_GAIN:
        return None  # a clear facade-fit advantage decides, not the straightness
    rmse_first, rmse_second = getattr(first, "rmse", None), getattr(second, "rmse", None)
    if rmse_first is None or rmse_second is None or not (guard(fit_first, fit_second) and guard(fit_second, fit_first)):
        return None
    low = min(float(rmse_first), float(rmse_second))
    if abs(float(rmse_first) - float(rmse_second)) > max(CHOICE_TIE_RMSE_SHARE * low, CHOICE_TIE_RMSE_M):
        return None
    score_first = (_outline_defects(first), _outline_corners(first))
    score_second = (_outline_defects(second), _outline_corners(second))
    if score_first == score_second:
        return None
    return "first" if score_first < score_second else "second"


def _choose_model(first: BuildingModel, instance_points: PointSet, building_id, kwargs: dict, mesh, cfg: dict, advisor=None) -> BuildingModel:
    """The comparison of :func:`_closed_best` (the previous method's model built and measured against ``first``)."""
    import copy

    previous_cfg = copy.deepcopy(cfg)
    previous_cfg["buildings"].setdefault("footprint", {})["method"] = "facades"
    second = _reconstruct_closed(instance_points, building_id, **{**kwargs, "config": previous_cfg}, roof_mesh=mesh)
    if first.status != "ok" or second.status != "ok":
        chosen = first if first.status == "ok" else second
        chosen.heights["footprint_choice"] = {"chosen": "facade_arrangement" if chosen is first else "facades", "reason": "the other failed"}
        return chosen
    context = kwargs.get("context_points")
    from samcloud.buildings.canopies import roof_footprint

    try:  # both roofs measured on the same plan area: a roof that leaves measured roof (overhang) uncovered is a hole
        outline = unary_union([roof_footprint(m.vertices, m.faces, m.face_roles) for m in (first, second)])
    except Exception:  # noqa: BLE001
        outline = None
    fit_new, fit_old = _model_fit(first, context, instance_points, outline), _model_fit(second, context, instance_points, outline)
    roof_ok = ((fit_new["roof_p90_m"] is None or fit_old["roof_p90_m"] is None
                or fit_new["roof_p90_m"] <= fit_old["roof_p90_m"] + CHOICE_ROOF_LOSS_M)
               and (fit_new.get("roof_missing") is None or fit_old.get("roof_missing") is None
                    or fit_new["roof_missing"] <= fit_old["roof_missing"] + CHOICE_ROOF_MISSING))
    better = (fit_new["facade"] is not None and (fit_old["facade"] is None or fit_new["facade"] >= fit_old["facade"] + CHOICE_FACADE_GAIN)
              and roof_ok)
    tie = straightness_tiebreak(first, second, fit_new, fit_old)  # roof guards both ways + an RMSE tie: straight facades win
    if tie is not None:
        better = tie == "first"  # the canopy veto below still applies
    ai = resolve_advisor(advisor)
    close = (ai is not None and roof_ok and fit_new["facade"] is not None and fit_old["facade"] is not None
             and abs(fit_new["facade"] - fit_old["facade"]) < CHOICE_ASK_BAND)  # the AI may pick: the canopy veto must run first
    canopy_checked = False  # the AI may only pick when the canopy veto actually ran
    if (better or close) and context is not None and kwargs.get("dtm_sampler") is not None:
        # the pipeline turns a building "open underneath" into a canopy afterwards: the arrangement walls may not turn a
        # building the previous outline keeps closed into one (A/B on a test project: building-1 became a canopy of building-10)
        try:
            from samcloud.buildings.canopies import canopy_settings, open_below

            canopy_cfg = canopy_settings((cfg.get("buildings") or {}).get("canopies"))
            xyz, classes = np.asarray(context.xyz, float), np.asarray(context.classes)
            if canopy_cfg["enabled"] and open_below(first, xyz, classes, kwargs["dtm_sampler"], canopy_cfg) is not None \
                    and open_below(second, xyz, classes, kwargs["dtm_sampler"], canopy_cfg) is None:
                better = False
                fit_new["open_below"] = True
            canopy_checked = True
        except Exception:  # noqa: BLE001 - no canopy test: the fit decides
            pass
    choice_ai = None
    if close and canopy_checked and not fit_new.get("open_below"):
        z = np.asarray(first.vertices, float)[:, 2]
        rings = []
        for item in (first, second):  # both outlines on the photo: magenta = facade_arrangement, cyan = facades
            try:
                shape = roof_footprint(item.vertices, item.faces, item.face_roles)
                shape = max(getattr(shape, "geoms", [shape]), key=lambda part: part.area)
                rings.append(np.asarray(shape.exterior.coords)[:-1])
            except Exception:  # noqa: BLE001 - no outline: the vertices' hull
                rings.append(np.asarray(item.vertices, float)[:, :2])
        choice_ai = ai.ask("building_model", "Two models of this building fit the measured facades about equally. Which outline is right: "
                           "walls on the facade traces (facade_arrangement, magenta in the photos) or the facade-plane outline "
                           "(facades, cyan in the photos)?",
                           ["facade_arrangement", "facades"], default="facade_arrangement" if better else "facades",
                           context={"facade_arrangement": fit_new, "facades": fit_old},
                           photos=ai.site_photos(rings[0], (float(z.min()), float(z.max())), alternatives=[rings[1]]))
        if choice_ai is not None:
            better = choice_ai == "facade_arrangement"
    chosen = first if better else second
    chosen.heights["footprint_choice"] = {"chosen": "facade_arrangement" if better else "facades",
                                          "facade_arrangement": fit_new, "facades": fit_old, **({"ai": choice_ai} if choice_ai else {}),
                                          **({"tie_break": "straighter outline"} if tie is not None else {})}
    return chosen


def _reconstruct_building(
    instance_points: PointSet,
    building_id,
    *,
    dtm_sampler,
    base_sampler=None,
    config=None,
    dsm_roof_points: np.ndarray | None = None,
    dsm_cell_area_m2: float = 0.01,
    cut_by_boundary: bool = False,
    context_points: PointSet | None = None,
    corner_photos=None,
    exclude_footprints=None,
    cut_footprint=None,
    roof_mesh=None,
    seam=None,
) -> BuildingModel:
    """Reconstruct one building, returning a failed model instead of raising on bad data.

    ``context_points`` (optional, e.g. the whole classified cloud) supply the facade points of
    ``buildings.facade_inset``; the instance points are used without them.

    ``seam`` (:class:`samcloud.buildings.separation.Seam`): higher neighbours built before; their roof is no roof of this
    building, which ends at their walls.
    """
    timings: dict[str, float] = {}
    started = time.perf_counter()
    try:
        cfg = config or load_drone_config()
        settings = cfg["buildings"]
        xyz = np.asarray(instance_points.xyz, dtype=float)
        if seam is not None and len(xyz):  # roof points on the higher neighbour's roof (its eaves) are the neighbour's
            own = ~(np.isin(np.asarray(instance_points.classes), (ROOF_FLAT, ROOF_INCLINED)) & shapely_contains(seam.roof.buffer(0.1), xyz[:, 0], xyz[:, 1]))
            instance_points, xyz = instance_points.subset(np.flatnonzero(own)), xyz[own]
        if len(xyz) < 12:
            return _failed(building_id, "not enough points", timings)
        stage = time.perf_counter()
        footprint_cfg = footprint_settings(settings.get("footprint"))
        footprint = Polygon()
        outline_report: dict = {"method": "facades"}
        if footprint_cfg["method"] == "facade_arrangement":
            # walls on the measured facade traces (line arrangement + graph cut)
            footprint, outline_report = facade_arrangement_footprint(
                xyz, instance_points.normals, instance_points.classes, ground_sampler=dtm_sampler, settings=footprint_cfg, facade_codes=(BUILDING,),
            )
            outline_report = {key: value for key, value in outline_report.items() if key != "directions_deg"}
            if not footprint.is_empty:
                footprint = _choose_footprint(footprint, instance_points, settings, outline_report, dtm_sampler)
        if footprint.is_empty:
            facades = detect_facade_planes(instance_points, distance=float(settings["ransac_distance_m"]), min_points=max(20, min(100, len(xyz) // 8)), max_planes=16)
            cells = (settings.get("separation") or {}).get("roof_outline")  # its overhang was given back: no hull over inner corners
            footprint, _source = footprint_from_facades(facades, xyz[:, :2] if cells is None else cells)
            outline_report["fallback"] = _source
        timings["footprint"] = time.perf_counter() - stage
        if footprint.is_empty or footprint.area <= 0.1:
            return _failed(building_id, "no usable footprint", timings)
        # Roof measured where no facade was seen (processing boundary, occlusion): the outline follows the roof
        dsm_window = dsm_roof_points
        if seam is not None and dsm_roof_points is not None and len(dsm_roof_points):
            dsm_roof_points = np.asarray(dsm_roof_points, dtype=float)
            dsm_roof_points = dsm_roof_points[~shapely_contains(seam.roof.buffer(0.1), dsm_roof_points[:, 0], dsm_roof_points[:, 1])]
        dsm_all = np.asarray(dsm_roof_points, dtype=float) if dsm_roof_points is not None and len(dsm_roof_points) else None
        green_cfg = green_roof_settings(settings.get("green_roof"))
        extension_xyz = dsm_all
        if dsm_all is None and green_cfg.get("reconstruct"):  # no DSM: the planted roof next to the outline is measured by the green-roof points
            green_pre = _green_roof_of(footprint, context_points, instance_points, dtm_sampler, green_cfg)
            if green_pre is not None:
                extension_xyz = np.vstack([xyz, green_pre[1][green_pre[0]["mask"]]])
        footprint, extension_report = _extend_to_measured_roof(footprint, instance_points, dtm_sampler, settings, dsm_xyz=extension_xyz,
                                                               exclude=exclude_footprints)
        if dsm_all is not None and (settings.get("separation") or {}).get("to_roof_edge"):  # its overhang had been cut off as another building
            before = footprint.area
            footprint = out_to_roof_edge(footprint, dsm_all, exclude_footprints)
            extension_report["overhang_m2"] = round(float(footprint.area - before), 2)
        former = (settings.get("separation") or {}).get("walls")
        if former is not None and not former.is_empty:  # walls kept from before the separation: the roof reaches at least to them
            others = [item for item in (seam.roof if seam is not None else None, exclude_footprints) if item is not None and not item.is_empty]
            reach = former.difference(unary_union(others).buffer(0.05)) if others else former
            joined = largest_part(unary_union([footprint, reach]).buffer(0.1, join_style=2).buffer(-0.1, join_style=2))
            footprint = Polygon(joined.exterior) if joined.is_valid and joined.area >= footprint.area else footprint
        if cut_footprint is not None and not cut_footprint.is_empty:  # The parts open underneath are no building
            rest = footprint.difference(cut_footprint.buffer(0.05, join_style=2))
            rest = max(getattr(rest, "geoms", [rest]), key=lambda part: part.area) if not rest.is_empty else rest
            if not isinstance(rest, Polygon) or rest.area <= 0.1:
                return _failed(building_id, "no footprint left beside the open parts", timings)
            footprint = Polygon(rest.exterior)
        # Straight facades, sharp corners (or evidenced arcs), right angles before anything is built on it
        outline_cfg = outline_clean_settings(settings.get("outline_clean"))
        facade_xy = _vertical_xy(instance_points, dtm_sampler)
        ai = resolve_advisor(None)
        if ai is not None:  # height range for the AI advisor's photos of this building (corner questions know only plan points)
            ai.z_hint = (float(xyz[:, 2].min()), float(np.percentile(xyz[:, 2], 95)))
        photo_fn = None
        if corner_photos is not None:
            from samcloud.buildings.corner_photos import photo_decider

            z_ground = _ground_value(dtm_sampler, footprint)
            photo_fn = photo_decider(corner_photos, z_ground, float(np.percentile(xyz[:, 2], 95)))
        if outline_cfg["on_source"]:
            footprint, outline_clean_report = clean_outline(footprint, outline_cfg, evidence_xy=facade_xy, photo_fn=photo_fn)
        else:
            outline_clean_report = {"applied": False, "reason": "source outline kept"}
        footprint, outline_clean_report["notches"] = remove_notches(footprint, facade_xy)  # straight facades unless points back a jog
        if seam is not None:
            footprint = beside(footprint, seam)
            if footprint.is_empty or footprint.area <= 0.1:
                return _failed(building_id, "no footprint left beside the neighbours", timings)
        green = _green_roof_of(footprint, context_points, instance_points, dtm_sampler, green_cfg)  # Green roof = roof
        green_xyz = green[1][green[0]["mask"]] if green is not None else np.empty((0, 3), dtype=float)
        green_record = green_roof_record(green[0]) if green is not None else None
        roof_points = _with_green(instance_points, green_xyz) if green_cfg.get("reconstruct") else instance_points
        raster_xyz = np.asarray(dsm_roof_points, dtype=float) if dsm_roof_points is not None else np.empty((0, 3), dtype=float)
        raster_xyz = raster_xyz[np.isfinite(raster_xyz).all(axis=1)]
        beams: list[dict] = []
        beam_report: dict = {}
        if len(raster_xyz):
            # girders / purlins standing on the roof: separate beams, lowered onto the roof below before any roof plane sees them
            stage = time.perf_counter()
            beams, raster_xyz, beam_report = detect_roof_beams(raster_xyz, footprint, dtm_sampler, beam_settings(settings.get("beams")),
                                                               resolution=float(np.sqrt(dsm_cell_area_m2)))
            timings["beams"] = time.perf_counter() - stage
        chimneys: list[dict] = []
        chimney_report: dict = {}
        if len(raster_xyz):
            # Chimneys / flue pipes: own elements added on the roof (the DSM stays as measured)
            stage = time.perf_counter()
            chimneys, raster_xyz, chimney_report = detect_roof_chimneys(raster_xyz, footprint, dtm_sampler, chimney_settings(settings.get("chimneys")),
                                                                        resolution=float(np.sqrt(dsm_cell_area_m2)))
            pipe_source = context_points if context_points is not None else instance_points
            # a DSM spike of a few stray points floating above the roof is no chimney (no points along its body)
            chimneys, chimney_report["floating_dropped"] = drop_floating_chimneys(chimneys, pipe_source.xyz, pipe_source.classes,
                                                                                  chimney_settings(settings.get("chimneys")))
            pipes, pipe_report = detect_facade_pipes(pipe_source.xyz, pipe_source.classes, footprint, dtm_sampler, raster_xyz,
                                                     chimney_settings(settings.get("chimneys")))
            chimneys = chimneys + pipes
            if seam is not None or "to_roof_edge" in (settings.get("separation") or {}):  # new outline edges run along roof steps
                found = len(chimneys)
                chimneys = own_chimneys(chimneys, dsm_window, seam, float(chimney_settings(settings.get("chimneys"))["pipe_above_roof_m"]))
                chimney_report["beside_step_dropped"] = found - len(chimneys)
            chimney_report["facade_pipes"] = pipe_report
            if (settings.get("roof") or {}).get("line_plan"):  # modelled as chimneys, no roof boxes as well
                settings = {**settings, "roof": {**settings["roof"], "own_bodies": [item["center"] for item in chimneys]}}
            timings["chimneys"] = time.perf_counter() - stage
        # Roof windows: window-class points facing up in the roof, own IfcWindow SKYLIGHT elements
        window_source = context_points if context_points is not None else instance_points
        skylight_cfg = skylight_settings(settings.get("skylights"))
        roof_windows, roof_window_report = detect_roof_windows(window_source.xyz, window_source.normals, window_source.classes, footprint,
                                                               dtm_sampler, skylight_cfg, window_code=WINDOW)
        if len(raster_xyz):  # glass without points: enclosed rectangular DSM gaps in the roof plane
            gaps, gap_report = detect_roof_window_holes(raster_xyz, footprint, skylight_cfg, resolution=float(np.sqrt(dsm_cell_area_m2)))
            roof_window_report["dsm_gaps"] = gap_report
            for gap in gaps:
                if all(math.dist(gap["center"], seen["center"]) > 0.5 * max(seen["width"], seen["depth"]) for seen in roof_windows):
                    roof_windows.append(gap)
            roof_windows = roof_windows[:int(skylight_cfg["max_count"])]
        all_xyz = raster_xyz
        inner = footprint.buffer(-0.3)
        if inner.is_empty:
            inner = footprint.buffer(-0.05)
        if len(raster_xyz):
            raster_xyz = raster_xyz[np.fromiter((inner.covers(Point(row[0], row[1])) for row in raster_xyz), dtype=bool, count=len(raster_xyz))]
        roof_cfg = settings.get("roof", {"min_plane_area_m2": 4.0, "inlier_tolerance_m": 0.08})
        check_xyz = all_xyz  # unclipped DSM: validates candidates that move the outline
        low_xyz = np.empty((0, 3), dtype=float)
        if len(raster_xyz):
            above = raster_xyz[:, 2] - _ground_array(dtm_sampler, raster_xyz[:, :2])
            low = above < float(roof_cfg.get("min_roof_height_m", 1.5))
            low_xyz, raster_xyz = raster_xyz[low], raster_xyz[~low]
            check_xyz = all_xyz[_ground_array(dtm_sampler, all_xyz[:, :2]) + float(roof_cfg.get("min_roof_height_m", 1.5)) <= all_xyz[:, 2]]
        roof_source = roof_points
        if len(raster_xyz):
            roof_source = PointSet(raster_xyz, np.full(len(raster_xyz), ROOF_FLAT, dtype=np.uint16))
        ground = _ground_value(dtm_sampler, footprint)
        base_cfg = base_settings(settings)
        ground_fn = make_ground_function(base_sampler or dtm_sampler, footprint, base_cfg) if (base_sampler or dtm_sampler) is not None else None
        max_edge_m = float(base_cfg["max_edge_m"]) if ground_fn is not None else None
        plausibility_cfg = settings.get("plausibility", {"min_width_m": 2.5, "min_area_m2": 10.0, "min_height_m": 2.5})
        plausibility = _plausibility(footprint, np.asarray(roof_source.xyz, dtype=float), ground, plausibility_cfg, cut_by_boundary=cut_by_boundary)
        if plausibility["decision"] == "rejected":
            timings["total"] = time.perf_counter() - started
            return BuildingModel(building_id, "1.2", np.empty((0, 3)), np.empty((0, 3), dtype=int), np.empty(0, dtype=np.uint8), "failed", f"plausibility rejected: {plausibility['reason']}", heights={"timings": timings, "plausibility": plausibility})
        region = settings["region_growing"]
        # Beside a higher neighbour part of the roof lies hidden below its overhang: a plane over half of what is seen counts
        visible = 0.5 * len(raster_xyz) * float(dsm_cell_area_m2) if seam is not None else math.inf
        smallest_plane = min(float(roof_cfg["min_plane_area_m2"]), max(1.0, visible))
        stage = time.perf_counter()
        planes = detect_raster_roof_planes(
            raster_xyz,
            min_plane_area_m2=smallest_plane,
            inlier_tolerance_m=float(roof_cfg["inlier_tolerance_m"]),
            cell_area_m2=float(dsm_cell_area_m2),
            max_planes=int(roof_cfg.get("max_planes", 40)),
            merge_normal_deg=float(roof_cfg.get("merge_normal_deg", 4.0)),
            merge_offset_m=float(roof_cfg.get("merge_offset_m", 0.15)),
        ) if len(raster_xyz) else []
        if not planes:
            roof_source = roof_points  # instance roof points plus the green roof (the DSM path measured it already)
            planes = detect_roof_planes(roof_points, k=int(region["k"]), epsilon=float(region["epsilon_m"]), min_points=min(int(region["min_points"]), max(20, len(xyz) // 8)), normal_angle_deg=float(region["normal_angle_deg"]))
        raster_res = float(np.sqrt(dsm_cell_area_m2)) if (len(raster_xyz) and roof_source is not roof_points) else None
        timings["roof_planes"] = time.perf_counter() - stage
        if not planes:
            # Roof not measured (terrestrial 360 capture outside, roof hidden): a closed flat roof at the measured wall
            # top (eave) is assumed instead of a failed / open building; marked roof_evidence = assumed
            return _assumed_roof(building_id, footprint, xyz, ground, ground_fn, max_edge_m, timings, started)
        minimum_plane = min(float(plausibility_cfg.get("min_plane_area_m2", 4.0)), smallest_plane if seam is not None else math.inf)
        if raster_res is not None:
            largest = max(len(plane.inliers) for plane in planes) * float(dsm_cell_area_m2)
            if largest < minimum_plane:
                plausibility = {**plausibility, "decision": "rejected", "reason": f"largest roof plane {largest:.2f} m2 < {minimum_plane:.2f} m2"}
                timings["total"] = time.perf_counter() - started
                return BuildingModel(building_id, "1.2", np.empty((0, 3)), np.empty((0, 3), dtype=int), np.empty(0, dtype=np.uint8), "failed", f"plausibility rejected: {plausibility['reason']}", heights={"timings": timings, "plausibility": plausibility})
        stage = time.perf_counter()
        # A facade-derived outline already excludes roofless ground: only large roofless
        # regions (courtyards) are cut out, and the remaining edges stay straight.
        outline_options = {"reduce_min_area_m2": float(footprint_cfg["reduce_min_area_m2"]), "keep_outline": True} if outline_report.get("method") == "facade_arrangement" and not outline_report.get("reason") else None
        baseline = _robust_candidate(roof_source, footprint, planes, settings, ground=ground, ground_fn=ground_fn, max_edge_m=max_edge_m, started=started, raster_resolution=raster_res, low_xyz=low_xyz, check_xyz=check_xyz, outline_options=outline_options)
        timings["labeling"] = time.perf_counter() - stage
        reg_settings = regularize_settings(settings.get("regularize"))
        if outline_options is not None:
            # the facade footprint is already regular; snapping it again would move walls off the facade
            vertex_count = len(footprint.exterior.coords) - 1
            regular_footprint, footprint_report = footprint, {"vertices_before": vertex_count, "vertices_after": vertex_count, "iou": 1.0, "reason": "facade footprint kept"}
        else:
            regular_footprint, footprint_report = regularize_footprint(footprint, reg_settings)
            if (settings.get("roof") or {}).get("line_plan") and cuts_deep(footprint, regular_footprint):
                regular_footprint, footprint_report = footprint, {**footprint_report, "vertices_after": footprint_report["vertices_before"], "iou": 1.0, "reason": "regular outline cuts a strip off the roof"}
        if seam is not None and regular_footprint is not footprint:
            regular_footprint = beside(regular_footprint, seam)
        on_raster = raster_res is not None
        # DSM planes are already exact: ridges are intersections of fitted planes and
        # therefore horizontal.  Gradient snapping would only shift them off the DSM, so on
        # the raster path only the footprint is regularised.
        regular_planes = planes if on_raster else regularize_roof_planes(planes, regular_footprint, xyz=xyz, settings=reg_settings)
        stage = time.perf_counter()
        if regular_footprint is footprint and regular_planes is planes:
            regular = baseline  # identical inputs: the candidate would be rebuilt unchanged
        else:
            regular = _robust_candidate(roof_source, regular_footprint, regular_planes, settings, ground=ground, ground_fn=ground_fn, max_edge_m=max_edge_m, started=started, raster_resolution=raster_res, low_xyz=low_xyz, check_xyz=check_xyz, outline_options=outline_options)
        timings["regularization"] = time.perf_counter() - stage
        baseline_report, regular_report = baseline[-1], regular[-1]
        use_regular = regular_report["status"] == "ok"
        regular_reason = str(footprint_report["reason"])
        baseline_rmse, regular_rmse = baseline_report["rmse"], regular_report["rmse"]
        if use_regular and baseline_report["status"] == "ok" and baseline_rmse is not None and regular_rmse is not None:
            if regular_rmse > baseline_rmse + reg_settings["max_rmse_increase_m"]:
                use_regular = False
                regular_reason = "roof RMSE guard retained original model"
            elif on_raster and _rises_locally(baseline, regular, raster_res):
                use_regular = False
                regular_reason = "local roof height guard retained original model"
        elif not use_regular:
            regular_reason = f"regularized model invalid: {regular_report['reason']}"
        selected = regular if use_regular else baseline
        form_report = None
        if roof_mesh is not None and on_raster and not selected[1].timed_out:
            from samcloud.buildings.roof_form import roof_form_settings

            form_cfg = roof_form_settings(settings.get("roof_form"))
            form_footprint = regular_footprint if use_regular else footprint
            try:
                selected, form_report = _form_candidate(
                    selected, roof_source, regular_planes if use_regular else planes, form_footprint, ground, roof_mesh, form_cfg, check_xyz,
                    lambda form_planes: _robust_candidate(roof_source, form_footprint, form_planes, settings, ground=ground, ground_fn=ground_fn,
                                                          max_edge_m=max_edge_m, started=started, raster_resolution=raster_res, low_xyz=low_xyz,
                                                          check_xyz=check_xyz, outline_options=outline_options))
            except Exception as exc:  # noqa: BLE001 - the existing roof route stays
                form_report = {"applied": False, "reason": f"roof form failed: {type(exc).__name__}: {exc}"}
        selected = _finer_noding(selected, raster_res)
        partition, labels, label_planes, roof_xyz, vertices, faces, roles, report = selected
        regularization_report = {
            "footprint_vertices_before": footprint_report["vertices_before"],
            "footprint_vertices_after": footprint_report["vertices_after"] if use_regular else footprint_report["vertices_before"],
            "footprint_iou": footprint_report["iou"],
            "roof_rmse_before": baseline_rmse,
            "roof_rmse_after": regular_rmse,
            "regularized": use_regular,
            "reason": regular_reason if not use_regular else "regularized",
        }
        logger.info(
            "building %s regularization: footprint vertices %s/%s, IoU %.3f, roof RMSE %s/%s, regularized=%s (%s)",
            building_id,
            regularization_report["footprint_vertices_before"],
            regularization_report["footprint_vertices_after"],
            float(regularization_report["footprint_iou"]),
            baseline_rmse,
            regular_rmse,
            use_regular,
            regularization_report["reason"],
        )
        selected_footprint = (regular_footprint if use_regular else footprint)
        selected_footprint = partition.footprint or selected_footprint
        roof_height = _heights(partition, labels.labels, label_planes, float(np.percentile(roof_xyz[:, 2], 50)))
        eave, ridge = _roof_extrema(partition, labels.labels, label_planes, selected_footprint, float(np.percentile(roof_xyz[:, 2], 50)))
        height_info = {
            "ground": ground,
            "eave": eave,
            "ridge": ridge,
            "timings": timings,
            "regularization": regularization_report,
            "plausibility": plausibility,
            "roof_planes": [
                {"support": int(len(plane.inliers)), "normal": np.asarray(plane.normal, dtype=float).round(6).tolist(), "rmse": float(plane.rmse)}
                for index, plane in enumerate(label_planes, start=1) if index in set(int(item) for item in np.asarray(labels.labels, dtype=int))
            ],
            "rmse_lod2": report.get("rmse"),
            "rmse_all": report.get("rmse_all", report.get("rmse")),
            "superstructures": {
                "count": len(getattr(partition, "superstructures", [])),
                "area_m2": float(sum(item["area_m2"] for item in getattr(partition, "superstructures", []))),
                "items": list(getattr(partition, "superstructures", [])),
            },
            "partition_cells": len(partition.cells),
            "straighten": dict(getattr(partition, "straighten", {}) or {}),
            "labels": np.asarray(labels.labels, dtype=int).tolist(),
            "roof_source": "dsm" if len(raster_xyz) else "point_cloud",
            "green_roof": green_record,
            "footprint": outline_report,
            "outline_clean": {key: value for key, value in outline_clean_report.items() if key != "sharp"},
            "outline_extension": extension_report,
            "beams": beams,
            "beam_report": beam_report,
            "chimneys": chimneys,
            "chimney_report": chimney_report,
            "roof_windows": roof_windows,
            "roof_window_report": roof_window_report,
        }
        if form_report is not None:
            height_info["roof_form"] = form_report
        if not labels.timed_out and report["status"] == "ok":
            squared = _squared_model(partition, labels.labels, label_planes, selected_footprint, (vertices, faces), report,
                                     ground if ground_fn is None else ground_fn, max_edge_m, _ridge_weld(settings),
                                     check_xyz if on_raster else roof_xyz, outline_cfg)
            height_info["rectangle"] = squared[-1]
            if squared[0] is not None:  # A rectangular outline is the rectangle before any mesh is built on it
                partition, selected_footprint, vertices, faces, roles, report = squared[:6]
            if seam is not None:
                moved = _onto_seam(partition, labels.labels, label_planes, selected_footprint, seam, ground if ground_fn is None else ground_fn,
                                   max_edge_m, _ridge_weld(settings), check_xyz if on_raster else roof_xyz)
                height_info["seam"] = moved[-1]
                if moved[0] is not None:
                    partition, selected_footprint, vertices, faces, roles = moved[:5]
            inset_cfg = facade_inset_settings(settings.get("facade_inset"))
            inset_cfg["max_inset_m"] = min(float(inset_cfg["max_inset_m"]), EAVES_MAX_M)  # eaves = facade + measured overhang, capped
            if (settings.get("separation") or {}).get("to_roof_edge"):  # both sides of this overhang are measured: the strip beside the wall
                inset_cfg.update(max_inset_m=OVERHANG_REACH_M, every_edge=True)
            fixed = (settings.get("separation") or {}).get("walls")  # the walls stay where they were (samcloud.buildings.wall_choice)
            if fixed is not None:
                if seam is not None:
                    fixed = bridged(fixed, seam.walls, seam.gap_m)
                inset_cfg["walls"] = largest_part(fixed.intersection(selected_footprint))
            if inset_cfg["enabled"]:
                stage = time.perf_counter()
                inset_labels, frame_report = parapet_frame_labels(partition, labels.labels, label_planes, selected_footprint,
                                                                  eaves_settings(settings.get("eaves")))
                if frame_report:
                    height_info["parapet_frame"] = frame_report
                vertices, faces, roles, inset_report = _facade_inset(
                    _facade_points(context_points, selected_footprint, inset_cfg) or instance_points, partition, inset_labels, label_planes, selected_footprint, (vertices, faces, roles),
                    dtm_sampler=dtm_sampler, ground_z=ground if ground_fn is None else ground_fn, max_edge_m=max_edge_m,
                    ridge_weld_m=_ridge_weld(settings), settings=inset_cfg, check_xyz=check_xyz if on_raster else roof_xyz,
                    eaves_cfg=eaves_settings(settings.get("eaves")), outline_cfg=outline_cfg, photo_fn=photo_fn, seam=seam,
                )
                height_info["facade_inset"] = {key: value for key, value in inset_report.items() if key != "parapets"}
                edges = int(inset_report.get("edges") or 0)
                measured = int(inset_report.get("inset_edges") or 0)
                height_info["eaves"] = {"measured_edges": measured, "assumed_edges": max(edges - measured, 0), "max_overhang_m": EAVES_MAX_M,
                                        "assumed_overhang_m": 0.0}  # unmeasured: the wall stands under the measured roof edge
                height_info["parapets"] = list(inset_report.get("parapets") or [])
                if inset_report.get("parapet_report") is not None:
                    height_info["parapet_report"] = inset_report["parapet_report"]
                timings["facade_inset"] = time.perf_counter() - stage
            height_info["timings"]["total"] = time.perf_counter() - started
            return BuildingModel(building_id, "2.2", vertices, faces, roles, "ok", "", report["rmse"], report["coverage"], height_info)
        if labels.timed_out:
            lod2_reason = "labeling timed out"
        else:
            lod2_reason = report["reason"]
        vertices, faces, roles = extrude_lod13(partition, roof_height, ground if ground_fn is None else ground_fn, max_edge_m)
        report = validate_model(vertices, faces, roof_xyz, selected_footprint)
        if report["status"] == "ok":
            height_info["timings"]["total"] = time.perf_counter() - started
            return BuildingModel(building_id, "1.3", vertices, faces, roles, "lod1_fallback", lod2_reason, report["rmse"], report["coverage"], height_info)
        top = float(np.percentile(roof_xyz[:, 2], 50)) if len(roof_xyz) else ground + 3.0
        vertices, faces, roles = extrude_lod1(selected_footprint, top, ground if ground_fn is None else ground_fn, max_edge_m)
        report = validate_model(vertices, faces, roof_xyz, selected_footprint)
        if report["status"] == "ok":
            height_info["timings"]["total"] = time.perf_counter() - started
            return BuildingModel(building_id, "1.2", vertices, faces, roles, "lod1_fallback", f"LoD2 invalid: {lod2_reason}", report["rmse"], report["coverage"], height_info)
        return _failed(building_id, f"LoD fallbacks invalid: {report['reason']}", timings)
    except Exception as exc:
        return _failed(building_id, f"reconstruction failed: {exc}", timings)
