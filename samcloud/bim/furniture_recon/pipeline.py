# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Reconstruct every plan furniture item from its scan points and write the result into the PlanFurniture fields.

Per item: points inside the footprint (furniture classes, ownership between overlapping items) -> cleaning (voxel,
statistical outliers, vertical runs inside the family's height window) -> class model (parametric parts or slice-hull
mesh) -> fit metrics against the previous footprint body -> accept or keep the footprint body.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Polygon

from samcloud.bim.furniture_recon import parametric
from samcloud.bim.furniture_recon.cloud import (
    ItemDescriptor, SceneCloud, clean_item_points, grown_indices, load_scene_cloud, owned_indices, select_indices, xy_coverage,
)
from samcloud.bim.furniture_recon.families import STANDING_FAMILIES, WINDOW_KEY, allows_tall_gaps, family_of, is_low_piece, may_hang
from samcloud.bim.furniture_recon.geometry import (
    ItemFrame, Mesh, Solid, box, extrusion, frame_for_footprint, mesh_to_plan, outline_to_plan, projected_outline, robust_union, solid_to_plan,
)
from samcloud.bim.furniture_recon.mesh import fit_mesh
from samcloud.bim.furniture_recon.metrics import FitMetrics, evaluate
from samcloud.bim.furniture_recon.settings import ReconSettings, load_recon_settings

_LOGGER = logging.getLogger(__name__)

_ELEVATED_KINDS = frozenset({"worktop", "kitchen_sink", "cooktop"})
_MESH_STANDING = frozenset({"toilet"})


@dataclass(slots=True)
class _Work:
    item: Any
    polygon: Polygon  # local units
    family: str
    frame: ItemFrame
    hanging: bool
    key: tuple = ()  # footprint key at the start (kitchen base and worktop of one run share it)
    fitter: Any = None
    model_label: str = ""
    measured_top: bool = False
    aligned_front: bool = False
    pending_front: list[list[float]] | None = None


def _polygon(points: list[list[float]]) -> Polygon | None:
    try:
        polygon = Polygon(points)
        polygon = polygon if polygon.is_valid else polygon.buffer(0)
    except (TypeError, ValueError):
        return None
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda item: item.area)
    return polygon if isinstance(polygon, Polygon) and not polygon.is_empty and polygon.area > 0 else None


def _footprint_key(item: Any) -> tuple[tuple[float, float], ...]:
    return tuple((round(float(x), 3), round(float(y), 3)) for x, y in item.footprint)


def _previous_shape(work: _Work, upm: float, floor_z: float, fallback_height: float) -> list[Solid]:
    """The body the IFC export drew before: stepped parts or the footprint prism (scene_builder rules)."""
    item = work.item
    frame = work.frame
    elevated = str(item.catalogue_kind or "").lower() in _ELEVATED_KINDS
    if item.z_source in ("instance_bbox", "points") and item.z_min is not None and item.z_max is not None:
        z0, z1 = (float(item.z_min) - floor_z) / upm, (float(item.z_max) - floor_z) / upm
    elif item.default_z_m:
        z0, z1 = float(item.default_z_m[0]), float(item.default_z_m[1])
    else:
        z0, z1 = 0.0, float(item.default_height_m or fallback_height)
    if not work.hanging and not elevated:
        z0 = 0.0
    solids: list[Solid] = []
    for part in item.parts or []:
        polygon = _polygon(part.get("footprint") or [])
        if polygon is None:
            continue
        high = (float(part.get("z_max", item.z_max if item.z_max is not None else floor_z + z1 * upm)) - floor_z) / upm
        low = 0.0 if not work.hanging else (float(part.get("z_min", item.z_min if item.z_min is not None else floor_z)) - floor_z) / upm
        if high - low >= 0.02:
            solids.append(extrusion("part", frame.polygon_to_item(polygon), low, min(high, z1)))
    if solids:
        return solids
    return [extrusion("body", frame.polygon_to_item(work.polygon), z0, max(z1, z0 + 0.02))]


def _accept(new: FitMetrics | None, old: FitMetrics | None, settings: ReconSettings, model: str = "") -> bool:
    if new is None:
        return False
    if old is None:
        return True
    if model == "box":
        # a box replaces the footprint body only when it fits the points at least as well (it adds no detail)
        return new.mean_m <= old.mean_m + 0.005 and new.coverage >= old.coverage - 0.05
    if new.coverage < old.coverage - settings.max_coverage_drop:
        return False
    return new.mean_m <= max(old.mean_m * settings.max_mean_factor, settings.coverage_distance_m)


def _window(work: _Work, settings: ReconSettings, ceiling_m: float, upm: float, floor_z: float) -> tuple[float, float]:
    item = work.item
    if item.layer == "A-OBEN":
        if item.z_min is not None and item.z_max is not None:
            return (float(item.z_min) - floor_z) / upm - 0.10, (float(item.z_max) - floor_z) / upm + 0.10
        if item.default_z_m:
            return float(item.default_z_m[0]) - 0.10, float(item.default_z_m[1]) + 0.10
    return settings.window(WINDOW_KEY.get(work.family, "box"), ceiling_m)


def _low(work: _Work) -> bool:
    return is_low_piece(work.item.label, work.item.semantic_label, work.item.catalogue_kind)


def _fixture_solids(work: _Work, points: np.ndarray, footprint: Polygon, ceiling_m: float | None) -> list[Solid] | None:
    from samcloud.bim.object_models.fixtures import fit_fixture

    item = work.item
    facing = None if item.facing_deg is None else (float(item.facing_deg) - math.degrees(work.frame.angle)) % 360.0
    for semantic, label in ((item.semantic_label, item.label), (item.catalogue_kind or "", item.label)):
        solids = fit_fixture(points, footprint, semantic or "", label or "", ceiling_z=ceiling_m, facing_deg=facing)
        if solids:
            return solids
    return None


def _mesh_fallback(work: _Work, points: np.ndarray, settings: ReconSettings) -> Mesh | None:
    z_low, z_high = (float(v) for v in np.percentile(points[:, 2], [1, 99.5]))
    # what cannot hang stands on the floor: the lowest slice is carried down to it
    standing = (work.family in _MESH_STANDING and z_low < 0.10) or not work.hanging
    z_bottom = 0.0 if standing else z_low
    return fit_mesh(
        points, z_bottom=z_bottom, z_top=z_high, ring_vertices=settings.mesh_ring_vertices,
        slice_m=settings.mesh_slice_m, max_triangles=settings.mesh_max_triangles,
    )


def _fit_family(
    work: _Work, points: np.ndarray, footprint: Polygon, settings: ReconSettings, window: tuple[float, float],
    ceiling_m: float | None = None,
) -> tuple[str, list[Solid], Mesh | None]:
    family = work.family
    if work.fitter:
        solids = work.fitter(points, footprint, work.model_label)
        if solids:
            return work.fitter.__name__.removeprefix("fit_"), solids, None
    if family == "table":
        solids = parametric.fit_table(points, footprint, settings, window, measured=work.measured_top)
        if solids:
            return "table", solids, None
    elif family == "chair":
        solids = parametric.fit_chair(points, footprint, settings, window)
        if solids:
            return "chair", solids, None
    elif family == "sofa":
        solids = parametric.fit_sofa(points, footprint, settings, window)
        if solids:
            return "sofa", solids, None
    elif family == "bed":
        solids = parametric.fit_bed(points, footprint, settings, window, original=work.frame.polygon_to_item(work.polygon))
        if solids:
            return "bed", solids, None
    elif family in ("mesh", "carton") and not work.fitter:
        if (solids := _fixture_solids(work, points, footprint, ceiling_m)) is not None:
            return "fixture", solids, None
        if family != "carton" and (mesh := _mesh_fallback(work, points, settings)) is not None:
            return "mesh", [], mesh
    elif family in ("mesh", "toilet") or work.fitter:
        if (mesh := _mesh_fallback(work, points, settings)) is not None:
            return "mesh", [], mesh
    solids = parametric.fit_box(points, footprint, settings, hanging=work.hanging, low_piece=_low(work))
    if solids and family in ("chair", "bed", "carton", "table"):
        shape = solids[0].outline().minimum_rotated_rectangle
        radius = min(0.035, shape.minimum_clearance * 0.1)
        rounded = shape.buffer(-radius).buffer(radius, quad_segs=3)
        return "rounded_box", [extrusion("body", rounded, solids[0].z0, solids[0].z1)], None
    if solids and family == "counter":
        top = parametric.worktop_level(points)
        if top is not None and top > solids[0].z0 + 0.3:
            solids[0].z1 = top  # the measured worktop surface, not appliances standing on it
    return ("box", solids, None) if solids else ("none", [], None)


def _instance_rectangle(work: _Work, cloud: SceneCloud, upm: float) -> tuple[Polygon, np.ndarray] | None:
    """A new direction needs dense support and a substantially tighter rectangle."""
    ids = select_indices(cloud, work.polygon, 0.20 * upm)
    ids = ids[cloud.instance[ids] == work.item.instance_id]
    if len(ids) < 250:
        return None
    xy = cloud.xyz[ids, :2]
    _, inverse, counts = np.unique(np.floor(xy / (0.04 * upm)), axis=0, return_inverse=True, return_counts=True)
    dense = xy[counts[inverse.ravel()] >= 4]
    if len(dense) < 0.8 * len(ids):
        return None
    rect = MultiPoint(dense).minimum_rotated_rectangle
    if not isinstance(rect, Polygon) or rect.minimum_clearance < 0.20 * upm:
        return None
    frame = frame_for_footprint(rect, upm, work.frame.floor_z)
    turn = abs((frame.angle - work.frame.angle + math.pi/4) % (math.pi/2) - math.pi/4)
    previous = work.frame.to_item(dense)
    if turn < math.radians(5) or rect.area > 0.88 * np.prod(np.ptp(previous[:, :2], axis=0)) * upm**2:
        return None
    if rect.intersection(work.polygon).area < 0.60 * max(work.polygon.area, rect.area):
        return None
    return rect, ids


def _cross_front(work: _Work, cloud: SceneCloud, walls: list[LineString]) -> list[list[float]] | None:
    """Measure the front of a return whose backing wall is still missing."""
    upm = work.frame.upm
    cross = [line for line in walls if line.length >= 0.6 * upm and line.distance(work.polygon) < 0.1 * upm]
    if not cross:
        return None
    line = min(cross, key=work.polygon.centroid.distance)
    dx, dy = np.subtract(line.coords[-1], line.coords[0])
    angle = math.atan2(dy, dx) - math.pi / 2
    frame = replace(work.frame, angle=angle)
    x0, y0, x1, y1 = frame.polygon_to_item(work.polygon).bounds
    ids = select_indices(cloud, work.polygon, 0.42 * upm)
    x, y, z = frame.to_item(cloud.xyz[ids]).T
    near = (x > x0 - 0.2) & (x < x1 + 0.2) & (abs(y - (y0 + y1) / 2) < 0.36)
    front = near & (z > 0.12) & (z < 0.76)
    if front.sum() < 80:
        return None
    # Count occupied stations, so a dense perpendicular end face gets only one vote.
    stations = np.floor(x[front] / 0.05).astype(int)
    levels = np.arange(y[front].min(), y[front].max() + 0.02, 0.02)
    offset = max(levels, key=lambda v: len(np.unique(stations[abs(y[front] - v) < 0.05])))
    strip = front & (abs(y - offset) < 0.07)
    if strip.sum() < 80:
        return None
    left, right = np.percentile(x[strip], [1, 99])
    if right - left < 0.5 or len(np.unique(np.floor(x[strip] / 0.05))) * 0.05 < 0.8 * (right - left):
        return None
    offset = float(np.median(y[strip]))
    surface = (x >= left) & (x <= right) & (z > 0.80) & (z < 1.07) & (abs(y - offset) < 0.65)
    if surface.sum() < 60 or np.ptp(y[surface]) < 0.25:
        return None
    # There is no visible front in the inside corner. Only carry the return
    # through to the cross wall if the worktop itself continues all the way.
    stop = frame.to_item(np.asarray(line.coords))[0, 0]
    level = np.median(z[surface])
    end = left if abs(left - stop) < abs(right - stop) else right
    if 0.05 < abs(stop - end) < 0.70:
        top = (abs(z - level) < 0.055) & (abs(y - offset) < 0.45)
        edges = np.linspace(min(end, stop), max(end, stop), 1 + math.ceil(abs(stop - end) / 0.10))
        if np.histogram(x[top], edges)[0].min() >= 8:
            left, right = min(left, stop), max(right, stop)
    return frame.xy_to_local([[left, offset], [right, offset]]).tolist()


def _worktop_ends(frame: ItemFrame, cloud: SceneCloud, walls: list[LineString], wall: LineString,
                  sign: int, depth: float, left: float, right: float, level: float) -> tuple[float, float]:
    """Continue a measured top across wall joints, stopping at the first unsupported station."""
    start, end = 0.0, wall.length / frame.upm
    spans = []
    for line in walls:
        x, y = frame.to_item(np.asarray(line.coords))[:, :2].T
        if max(abs(y)) < 0.07 and np.ptp(x) > 0.25:
            spans.append((x.min(), x.max()))
    for a, b in sorted(spans, key=lambda span: max(-span[1], span[0] - end, 0.0)):
        if a <= end + 0.10 and b >= start - 0.10:
            start, end = min(a, start), max(b, end)
    strip = Polygon(frame.xy_to_local([[start, 0], [end, 0], [end, sign*depth], [start, sign*depth]]))
    ids = select_indices(cloud, strip, 0.04 * frame.upm)
    x, y, z = frame.to_item(cloud.xyz[ids]).T
    y *= sign
    top = (abs(z - level) < 0.045) & (y > 0) & (y < depth + 0.035)
    front = (z > 0.12) & (z < 0.76) & (abs(y - depth) < 0.065)

    def extend(edge: float, direction: int, limit: float) -> float:
        step = 0.08
        for station in np.arange(edge, limit, direction * step):
            band = ((x - station) * direction >= 0) & ((x - station) * direction < step)
            across = y[top & band]
            if len(across) < 8 or np.ptp(across) < 0.16 or (front & band).sum() < 5:
                break
            edge = station + direction * step
        return max(edge, limit) if direction < 0 else min(edge, limit)

    return extend(left, -1, start), extend(right, 1, end)


def _align_kitchen(works, cloud, walls, upm, floor_z):
    """Refit each misaligned leg to its own wall and the vertical strip of cabinet fronts."""
    corrected = {}
    pending = {}
    for work in works:
        if work.family != "kitchen_base":
            continue
        candidates = []
        for line in walls:
            if line.length < 0.6*upm or line.distance(work.polygon) > 0.32*upm:
                continue
            origin = np.asarray(line.coords[0])
            delta = np.asarray(line.coords[-1]) - origin
            angle = math.atan2(delta[1], delta[0])
            if abs(math.sin(angle-work.frame.angle)) > 0.72:
                continue
            candidates.append((work.polygon.centroid.distance(line), angle, line))
        if not candidates:
            if any(other is not work and other.family == "kitchen_base"
                   and other.polygon.distance(work.polygon) < 0.05 * upm for other in works):
                pending[work.key] = _cross_front(work, cloud, walls)
            continue
        _, angle, wall = min(candidates, key=lambda t: t[0])
        if abs(math.sin(angle-work.frame.angle)) < math.sin(math.radians(5)):
            continue
        frame = ItemFrame(tuple(wall.coords[0]), angle, upm, floor_z)
        x0, y0, x1, y1 = frame.polygon_to_item(work.polygon).bounds
        sign = 1 if y0+y1 > 0 else -1
        ids = select_indices(cloud, work.polygon, 0.42*upm)
        x, y, z = frame.to_item(cloud.xyz[ids]).T
        y *= sign
        near = (x > max(0, x0-0.20)) & (x < min(wall.length/upm, x1+0.20))
        front = near & (z > 0.12) & (z < 0.76) & (y > 0.36) & (y < 0.80)
        if front.sum() < 80:
            continue
        depth = float(np.median(y[front]))
        strip = front & (abs(y-depth) < 0.065)
        if strip.sum() < front.sum()*0.55:
            continue
        left, right = np.percentile(x[strip], [1, 99])
        surface = near & (z > 0.80) & (z < 1.07) & (y > 0) & (y < depth)
        if right-left < 0.5 or surface.sum() < 60 or np.ptp(y[surface]) < 0.25:
            continue
        left, right = _worktop_ends(frame, cloud, walls, wall, sign, depth, left, right, float(np.median(z[surface])))
        rectangle = Polygon(frame.xy_to_local([[left, 0], [right, 0], [right, sign*depth], [left, sign*depth]]))
        if rectangle.intersection(work.polygon).area > 0.3 * work.polygon.area:
            corrected[work.key] = rectangle
    for work in works:
        if work.family not in ("kitchen_base", "worktop"):
            continue
        work.pending_front = pending.get(work.key)
        if work.key in corrected:
            work.polygon = corrected[work.key]
            work.aligned_front = True
            work.frame = frame_for_footprint(work.polygon, upm, floor_z)


def _kitchen_tops(works: list[_Work], cloud: SceneCloud, descriptors: list[ItemDescriptor], fine_family: np.ndarray, settings: ReconSettings, upm: float) -> dict[tuple, float]:
    """Measured worktop height (metres above floor) per kitchen-run footprint."""
    tops: dict[tuple, float] = {}
    counts: dict[tuple, int] = {}
    runs: list[_Work] = []
    for work in works:
        if work.family != "kitchen_base":
            continue
        key = work.key
        if key in tops:
            continue
        descriptor = next(d for d in descriptors if d.key == work.item.id)
        indices = owned_indices(cloud, descriptor, descriptors, settings.footprint_margin_m * upm, fine_family)
        pts = work.frame.to_item(cloud.xyz[indices])
        pts = clean_item_points(pts, settings.window("kitchen", 3.0), settings, standing=True, tall=False)
        top = parametric.worktop_level(pts) if len(pts) >= settings.min_points else None
        if top is not None:
            tops[key] = top
            counts[key] = len(pts)
            runs.append(work)
    _level_abutting_tops(runs, tops, counts, settings.worktop_thickness_m, upm)
    return tops


def _level_abutting_tops(runs: list[_Work], tops: dict[tuple, float], counts: dict[tuple, int], tolerance_m: float, upm: float) -> None:
    """Abutting pieces of one run carry one worktop: levels closer than its thickness become the level measured by most points."""
    measured = dict(tops)
    waiting = sorted(runs, key=lambda work: -counts[work.key])
    while waiting:
        group = [waiting.pop(0)]
        for member in group:  # grows while abutting pieces at the same level are found
            for other in list(waiting):
                same_level = abs(measured[other.key] - measured[group[0].key]) <= tolerance_m
                if same_level and other.polygon.distance(member.polygon) <= 0.01 * upm:
                    group.append(other)
                    waiting.remove(other)
        for member in group:
            tops[member.key] = measured[group[0].key]


def _run_top_for(work: _Work, works: list[_Work], tops: dict[tuple, float]) -> float | None:
    best: tuple[float, float] | None = None
    for other in works:
        if other.family != "kitchen_base":
            continue
        top = tops.get(other.key)
        if top is None:
            continue
        overlap = work.polygon.intersection(other.polygon).area / max(work.polygon.area, 1e-12)
        if overlap > 0.3 and (best is None or overlap > best[0]):
            best = (overlap, top)
    return None if best is None else best[1]


_CHAIR_MIN_TOP_M = 0.45
_BACKED_CHAIRS = ("chair", "stuhl", "office chair", "bürostuhl", "buerostuhl")  # stools and benches may be lower


def _apply(work: _Work, model: str, solids: list[Solid], mesh: Mesh | None, fit: dict[str, Any]) -> None:
    item = work.item
    frame = work.frame
    outline = projected_outline(solids, mesh)
    item.solids = [solid_to_plan(solid, frame) for solid in solids]
    item.mesh = mesh_to_plan(mesh, frame) if mesh is not None else None
    item.shape_source = "mesh" if mesh is not None else "parametric"
    lows = [s.z0 for s in solids] + ([float(mesh.vertices[:, 2].min())] if mesh is not None else [])
    highs = [s.z1 for s in solids] + ([float(mesh.vertices[:, 2].max())] if mesh is not None else [])
    item.z_min, item.z_max = frame.z_to_local(min(lows)), frame.z_to_local(max(highs))
    item.z_source = "points"
    if outline is not None and outline.area > 1e-4:
        # the outline it started from: the 2D DXF redraws exactly that polyline (samcloud.bim.furniture_recon.dxf_outline)
        fit["plan_footprint"] = (item.fit or {}).get("plan_footprint") or [[round(float(x), 4), round(float(y), 4)] for x, y in item.footprint]
        # a kitchen piece that the simplification would move keeps its exact outline: abutting pieces must not overlap
        if work.pending_front:
            fit["pending_front"] = work.pending_front
        if work.aligned_front:
            fit["aligned_front"] = True
            item.footprint = outline_to_plan(frame.polygon_to_item(work.polygon), frame)
        elif model != "kitchen" or outline.hausdorff_distance(frame.polygon_to_item(work.polygon)) <= 1e-3:
            item.footprint = outline_to_plan(outline, frame)
    item.fit = fit


def _fit_candidates(
    work: _Work, points: np.ndarray, footprint_fit: Polygon, footprint_item: Polygon, settings: ReconSettings, window: tuple[float, float],
    before: FitMetrics | None, ceiling_m: float | None = None,
) -> tuple[str, list[Solid], Mesh | None, FitMetrics | None, bool]:
    """Class model, then mesh, then box: the first candidate accepted against the previous body (``before``)."""
    candidates = [_fit_family(work, points, footprint_fit, settings, window, ceiling_m)]
    if candidates[0][0] in ("box", "rounded_box") and footprint_fit is not footprint_item and work.family in ("table", "chair", "sofa", "bed"):
        # the class model may fail on the grown outline (a top surface diluted by it): retry on the plan outline
        retry = _fit_family(work, points, footprint_item, settings, window, ceiling_m)
        if retry[0] not in ("box", "rounded_box"):
            candidates = [retry]
    if candidates[0][0] == "fixture" and work.family != "carton":
        if (mesh := _mesh_fallback(work, points, settings)) is not None:
            box_solids = parametric.fit_box(points, footprint_fit, settings, hanging=work.hanging, low_piece=_low(work)) or []
            mesh_metrics = evaluate(points, [], mesh, settings.coverage_distance_m)
            box_metrics = evaluate(points, box_solids, None, settings.coverage_distance_m) if box_solids else None
            if not (mesh_metrics is not None and box_metrics is not None and mesh_metrics.coverage < box_metrics.coverage - 0.10):
                candidates.append(("mesh", [], mesh))
    elif candidates[0][0] == "mesh":
        # a mesh must explain the points at least as well as a plain box of them
        box_solids = parametric.fit_box(points, footprint_fit, settings, hanging=work.hanging, low_piece=_low(work)) or []
        mesh_metrics = evaluate(points, [], candidates[0][2], settings.coverage_distance_m)
        box_metrics = evaluate(points, box_solids, None, settings.coverage_distance_m) if box_solids else None
        if mesh_metrics is not None and box_metrics is not None and mesh_metrics.coverage < box_metrics.coverage - 0.10:
            candidates = [("box", box_solids, None)]
    elif work.family == "sofa":
        # an unusual piece (lounge chair, bean bag) the class model does not describe: compact mesh, then box
        z_high = float(np.percentile(points[:, 2], 99.5))
        fallback = fit_mesh(points, z_bottom=0.0, z_top=z_high, ring_vertices=settings.mesh_ring_vertices, slice_m=settings.mesh_slice_m, max_triangles=settings.mesh_max_triangles)
        if fallback is not None:
            candidates.insert(0 if candidates[0][0] == "box" else 1, ("mesh", [], fallback))
    if all(candidate[0] != "box" for candidate in candidates):
        candidates.append(("box", parametric.fit_box(points, footprint_fit, settings, hanging=work.hanging, low_piece=_low(work)) or [], None))
    model, solids, mesh, after = "none", [], None, None
    for c_model, c_solids, c_mesh in candidates:
        if not c_solids and c_mesh is None:
            continue
        c_after = evaluate(points, c_solids, c_mesh, settings.coverage_distance_m)
        if model == "none":
            model, solids, mesh, after = c_model, c_solids, c_mesh, c_after
        if work.fitter and c_model not in ("mesh", "box") and c_after is not None:
            return c_model, c_solids, c_mesh, c_after, True
        if _accept(c_after, before, settings, c_model):
            return c_model, c_solids, c_mesh, c_after, True
    return model, solids, mesh, after, False


def _choose_growth(plain: tuple, grown: tuple, own_points: np.ndarray, settings: ReconSettings) -> str:
    """Use the grown fit only when it is accepted and explains the item's own points (core + grown) better, or as well
    without adding much volume: growth that adds volume without improving coverage is rejected."""
    _g_model, g_solids, g_mesh, _g_after, g_ok = grown
    if not g_ok:
        return "plain: grown fit not accepted"
    _p_model, p_solids, p_mesh, _p_after, p_ok = plain
    g_metrics = evaluate(own_points, g_solids, g_mesh, settings.coverage_distance_m)
    p_metrics = evaluate(own_points, p_solids, p_mesh, settings.coverage_distance_m) if (p_solids or p_mesh is not None) else None
    if g_metrics is None:
        return "plain: no grown metrics"
    if p_metrics is None or not p_ok:
        return "grown"
    gain = g_metrics.coverage - p_metrics.coverage
    volume = g_metrics.volume_m3 / max(p_metrics.volume_m3, 1e-9)
    if gain < -0.02:
        return "plain: grown explains fewer own points"
    if volume > settings.grow_max_volume_factor and gain < settings.grow_min_coverage_gain:
        return f"plain: volume x{volume:.2f} without coverage gain ({gain:+.2f})"
    return "grown"


def orient_seat_back(item: Any, cloud: SceneCloud | None, upm: float) -> None:
    """Only a clear majority of high seat points overrides the wall or table direction."""
    backs = [s for s in item.solids if s["role"] == "back"]
    if cloud is None or len(backs) != 1 or backs[0]["type"] != "box":
        return
    back = backs[0]
    shape = Polygon(item.footprint)
    if shape.area < 0.98 * shape.minimum_rotated_rectangle.area or shape.area <= 0:
        return
    frame = frame_for_footprint(shape, upm, back["z_min"])
    ids = select_indices(cloud, shape, 0.02 * upm)
    labels = {"chair", "armchair", "sofa", "stool", "couch", "bench", "cushion"}
    if cloud.fine_names:
        eligible = np.array([False] + [name in labels for name in cloud.fine_names])
        ids = ids[eligible[cloud.fine[ids]]]
    points = frame.to_item(cloud.xyz[ids])
    height = (back["z_max"] - back["z_min"]) / upm
    high = points[(points[:, 2] > 0.12) & (points[:, 2] < height + 0.06)]
    if len(high) < 40:
        return
    half = np.ptp(frame.to_item(np.asarray(item.footprint))[:, :2], axis=0) / 2

    def sides(xy: np.ndarray) -> np.ndarray:
        scaled = xy / half
        return np.column_stack((scaled, -scaled)).argmax(axis=1)

    counts = np.bincount(sides(high[:, :2]), minlength=4)
    side = int(counts.argmax())
    if counts[side] < 0.60 * len(high) or side == sides(frame.to_item(np.array([back["center"]]))[:, :2])[0]:
        return
    direction = frame.angle + side * math.pi / 2
    width, depth = half[1 - side % 2], half[side % 2]
    thickness = min(*back["dims_m"][:2], depth)
    if any(s["role"] == "base" for s in item.solids):
        width = min(width, max(back["dims_m"][:2]) / 2)
    solid = box("back", -width, width, depth - thickness, depth, 0.0, height)
    back.update(solid_to_plan(solid, replace(frame, angle=direction - math.pi / 2)))
    item.facing_deg = (math.degrees(direction) + 180) % 360


def reconstruct_items(
    items: list[Any], cloud: SceneCloud | None, *, units_per_metre: float, floor_z: float, ceiling_z: float | None,
    settings: ReconSettings | None = None, fallback_height_m: float = 0.8,
    wall_lines: list[LineString] | None = None,
) -> dict[str, Any]:
    """Reconstruct ``items`` (PlanFurniture, modified in place) from ``cloud``; return a summary report."""
    from samcloud.bim.object_models import model_for
    from samcloud.bim.object_models.sanitary import fit_toilet, fit_washbasin, wall_angle

    settings = settings or load_recon_settings()
    upm = max(float(units_per_metre), 1e-9)
    report: dict[str, Any] = {"items": 0, "parametric": 0, "mesh": 0, "footprint": 0, "heights_measured": 0, "by_family": {}}
    if not settings.enabled or cloud is None or not len(cloud.xyz):
        report["skipped"] = "disabled" if not settings.enabled else "no furniture points"
        return report
    ceiling_m = (float(ceiling_z) - float(floor_z)) / upm if ceiling_z is not None else 3.0
    works: list[_Work] = []
    for item in items:
        polygon = _polygon(item.footprint)
        if polygon is None:
            continue
        family = family_of(item.label, item.semantic_label, item.catalogue_kind)
        mounting = getattr(item, "mounting", None)
        if mounting:
            hanging = mounting != "standing"
        else:
            hanging = may_hang(item.label, item.semantic_label, item.catalogue_kind, item.layer) and item.floor_contact is not True
        frame = frame_for_footprint(polygon, upm, float(floor_z))
        if family == "table" and wall_lines:
            nearby = (line for line in wall_lines if line.length >= upm)
            wall = min(nearby, key=polygon.distance, default=None)
            if wall is not None and polygon.distance(wall) <= 3 * upm:
                dx, dy = np.subtract(wall.coords[-1], wall.coords[0])
                turn = (math.atan2(dy, dx) - frame.angle + math.pi / 4) % (math.pi / 2) - math.pi / 4
                if abs(turn) <= math.radians(4):
                    frame = replace(frame, angle=frame.angle + turn)
        fitter, model_label = model_for(item.catalogue_kind, item.semantic_label, item.label)
        works.append(_Work(item, polygon, family, frame, hanging, _footprint_key(item), fitter, model_label))
    _align_kitchen(works, cloud, wall_lines or [], upm, float(floor_z))
    descriptors = [ItemDescriptor(w.item.id, w.polygon, w.family, w.item.instance_id) for w in works]
    fine_family = cloud.fine_families()
    margin = settings.footprint_margin_m * upm
    tops = _kitchen_tops(works, cloud, descriptors, fine_family, settings, upm)
    for work, descriptor in zip(works, descriptors):
        item = work.item
        measured_elsewhere = getattr(item, "mounting", None) or (item.fit or {}).get("measured_by") == "office_furniture"
        replace_mesh = item.shape_source == "mesh" and work.family in ("chair", "bed", "carton")
        if measured_elsewhere and not work.fitter and not replace_mesh:
            if work.family == "chair" and not (item.fit or {}).get("plan_edited"):
                orient_seat_back(item, cloud, upm)
            report["items"] += 1
            family_report = report["by_family"].setdefault(work.family, {"items": 0, "parametric": 0, "mesh": 0, "footprint": 0})
            family_report["items"] += 1
            kind = item.shape_source if item.shape_source in ("parametric", "mesh") else "footprint"
            report[kind] += 1
            family_report[kind] += 1
            continue
        report["items"] += 1
        family_report = report["by_family"].setdefault(work.family, {"items": 0, "parametric": 0, "mesh": 0, "footprint": 0})
        family_report["items"] += 1
        was_default = item.z_source == "default"
        indices = owned_indices(cloud, descriptor, descriptors, margin, fine_family)
        kitchen = work.family in ("kitchen_base", "worktop", "kitchen_insert")
        window = _window(work, settings, ceiling_m, upm, float(floor_z))
        standing = work.family in STANDING_FAMILIES or not work.hanging
        low_piece = _low(work) and not work.hanging
        tall = allows_tall_gaps(work.family, item.label, item.semantic_label, item.catalogue_kind) and not low_piece

        def cleaned(selection: np.ndarray) -> np.ndarray:
            return clean_item_points(work.frame.to_item(cloud.xyz[selection]), window, settings, standing=standing, tall=tall, anchor_floor=low_piece)

        if work.fitter and item.instance_id:
            own = indices[cloud.instance[indices] == item.instance_id]
            if len(own) >= settings.min_points:
                # Keep a vanity below the basin even if the classifier gave it a separate label.
                if work.fitter is fit_washbasin:
                    own = indices[(cloud.instance[indices] == item.instance_id) |
                                  (cloud.xyz[indices, 2] < floor_z + 0.78 * upm)]
                indices = own
        measured_top = None
        refined = None
        if (item.instance_id and not work.fitter and work.family in ("box", "bed", "sofa")
                and item.catalogue_kind not in ("tall_unit", "upper_cabinet") and item.layer != "A-OBEN"):
            refined = _instance_rectangle(work, cloud, upm)
            if refined is not None:
                top, indices = refined
                work.frame = frame_for_footprint(top, upm, float(floor_z))
        if work.family == "table" and item.instance_id:
            nearby = select_indices(cloud, work.polygon, 0.15 * upm)
            own = nearby[cloud.instance[nearby] == item.instance_id]
            if len(own) >= settings.min_points:
                local = cloud.xyz[own] / upm
                local[:, 2] -= floor_z / upm
                measured_top = parametric.measured_tabletop(local)
                if measured_top is not None:
                    top = Polygon(np.asarray(measured_top.exterior.coords) * upm)
                    work.measured_top = True
                    own = own[fine_family[cloud.fine[own]] != "chair"]
                    work.frame = frame_for_footprint(top, upm, float(floor_z))
                    xy = cloud.xyz[own, :2]
                    indices = own[shapely.contains_xy(top.buffer(0.01 * upm), xy[:, 0], xy[:, 1])]
        points = cleaned(indices)
        if work.fitter and len(points) >= settings.min_points:
            angle = work.frame.angle
            x, y = np.ptp(np.percentile(points[:, :2], [1, 99], axis=0), axis=0)
            if (x > y) == (work.fitter is fit_toilet):
                angle += math.pi / 2
            square = abs(x-y) < 0.1 * max(x, y)
            if item.facing_deg is not None:
                hint = math.radians(item.facing_deg + 90)
                if square or abs(math.sin(hint-angle)) < 0.5:
                    angle = hint
            elif work.fitter is fit_toilet:
                high = points[points[:, 2] > 0.60]
                if len(high) >= 10:
                    rear = high[:, :2].mean(axis=0)
                    if rear @ [-math.sin(angle-work.frame.angle), math.cos(angle-work.frame.angle)] < 0:
                        angle += math.pi
            angle = wall_angle(work.polygon, wall_lines or [], angle, square=square)
            work.frame = replace(work.frame, angle=angle)
            points = cleaned(indices)
        footprint_item = work.frame.polygon_to_item(top if measured_top is not None or refined is not None else work.polygon)
        before_shape = _previous_shape(work, upm, float(floor_z), fallback_height_m)
        footprint_fit = footprint_item
        growth: dict[str, Any] = {}
        grown_points = None
        if not kitchen and not work.fitter and refined is None and measured_top is None and settings.grow_m > 0:
            own_terms = {str(text or "").strip().lower() for text in (item.semantic_label, item.label)} - {""}
            grown = grown_indices(
                cloud, descriptor, descriptors, indices, settings.grow_m * upm, 0.05 * upm, fine_family, own_terms,
                extent_margin=settings.grow_extent_margin_m * upm,
            )
            if len(grown) >= 20:
                # the plan outline cut the object short: the fit may use the outline grown to the connected own-label points
                from shapely.geometry import MultiPoint

                grown_xy = work.frame.to_item(cloud.xyz[grown])[:, :2]
                hull = MultiPoint([tuple(p) for p in np.unique(np.round(grown_xy, 2), axis=0)]).convex_hull
                gap = settings.footprint_margin_m + 0.02  # the grown points start beyond the selection margin
                merged = robust_union([footprint_item, hull]).buffer(gap).buffer(-gap) if isinstance(hull, Polygon) else footprint_item
                # growth is evidence that the outline was cut short, not licence to swallow a neighbour: at most max_grow_ratio x the outline
                if isinstance(merged, Polygon) and footprint_item.area * 1.05 < merged.area <= footprint_item.area * (1.0 + settings.max_grow_ratio):
                    footprint_fit = Polygon(merged.exterior).simplify(0.01)
                    if work.family not in ("sofa", "bed"):
                        from shapely.geometry import box as _bounds_box

                        footprint_fit = _bounds_box(*footprint_fit.bounds)  # boxes, tops and seats are fitted in the item frame
                    grown_points = cleaned(np.concatenate((indices, grown)))
                    growth = {"grown_points": int(len(grown)), "grown_area_m2": round(footprint_fit.area - footprint_item.area, 3)}
                else:
                    growth = {"growth_rejected": "area cap", "growth_points": int(len(grown))}
        coverage_xy = xy_coverage(points, footprint_item)
        fit: dict[str, Any] = {"family": work.family, "points": int(len(points)), "xy_coverage": round(coverage_xy, 3), **growth}
        if refined is not None:
            fit["instance_rectangle"] = True
        before = evaluate(points, before_shape, None, settings.coverage_distance_m) if len(points) else None
        if before is not None:
            fit["before"] = before.as_dict()
        model, solids, mesh = "none", [], None
        after: FitMetrics | None = None
        accepted = False
        if kitchen:
            model, solids = _kitchen_solids(work, footprint_item, tops, works, settings, wall_lines)
            accepted = bool(solids)
            if work.family == "kitchen_base" and solids and len(points):
                # the run's points belong to base AND worktop: both are measured together on the base item
                top = solids[0].z1 + settings.worktop_thickness_m
                worktop = extrusion("worktop", footprint_item, solids[0].z1, top)
                old_top = before_shape[0].z1
                old_worktop = extrusion("worktop", footprint_item, old_top, old_top + 0.04)
                before = evaluate(points, [*before_shape, old_worktop], None, settings.coverage_distance_m)
                if before is not None:
                    fit["before"] = before.as_dict()
                after = evaluate(points, [*solids, worktop], None, settings.coverage_distance_m)
                fit["metrics_scope"] = "kitchen run (base + worktop)"
            elif solids:
                fit.pop("before", None)
                before = None
                fit["metrics_scope"] = "measured with the kitchen base item"
        elif len(points) >= settings.min_points and coverage_xy >= settings.min_xy_coverage:
            model, solids, mesh, after, accepted = _fit_candidates(work, points, footprint_item, footprint_item, settings, window, before, ceiling_m)
            if grown_points is not None and len(grown_points) >= settings.min_points:
                g_before = evaluate(grown_points, before_shape, None, settings.coverage_distance_m)
                g = _fit_candidates(work, grown_points, footprint_fit, footprint_item, settings, window, g_before, ceiling_m)
                choice = _choose_growth((model, solids, mesh, after, accepted), g, grown_points, settings)
                fit["growth_decision"] = choice
                if choice == "grown":
                    model, solids, mesh, after, accepted = g
                    points, before = grown_points, g_before
                    fit["points"] = int(len(points))
                    if before is not None:
                        fit["before"] = before.as_dict()
        else:
            fit["reason"] = "too few points" if len(points) < settings.min_points else "footprint poorly covered"
        # the floor-anchored cleaning can cut a sparse chair down to its legs: that is no measured height
        backed = work.family == "chair" and str(work.item.semantic_label or work.item.label or "").strip().lower() in _BACKED_CHAIRS
        lowest_top = _CHAIR_MIN_TOP_M if backed else 0.10
        if accepted and backed and max([s.z1 for s in solids] + ([float(mesh.vertices[:, 2].max())] if mesh is not None else [])) < lowest_top:
            accepted, fit["reason"] = False, "lower than a seat"
        if accepted:
            fit["model"] = model
            if after is not None:
                fit["after"] = after.as_dict()
                if before is not None and before.volume_m3 > 0:
                    fit["volume_ratio"] = round(after.volume_m3 / before.volume_m3, 3)
            fit["parts"] = {"measured": sum(s.source == "measured" for s in solids), "symmetry": sum(s.source == "symmetry" for s in solids), "prior": sum(s.source == "prior" for s in solids)}
            if work.fitter and solids:
                item.facing_deg = (math.degrees(work.frame.angle) - 90) % 360
                item.mounting = "wall" if min(s.z0 for s in solids) > 0.02 else "standing"
            _apply(work, model, solids, mesh, fit)
            kind = item.shape_source
            report[kind] += 1
            family_report[kind] += 1
            if was_default:
                report["heights_measured"] += 1
            continue
        if solids or mesh is not None:
            fit["reason"] = "fit worse than footprint body"
            fit["rejected_model"] = model
            if after is not None:
                fit["rejected"] = after.as_dict()
        item.shape_source = "footprint"
        if work.family == "table" and not work.hanging:
            # A competing desk can be added after reconstruction. Keep only occupied
            # cells of the candidate top (2 cm in plan, 1 cm above the floor).
            ids = select_indices(cloud, work.polygon, 0.0)
            if item.instance_id and np.any(cloud.instance[ids] == item.instance_id):
                ids = ids[cloud.instance[ids] == item.instance_id]
            band = cloud.xyz[ids[fine_family[cloud.fine[ids]] != "chair"]] / upm
            band[:, 2] -= floor_z / upm
            band = band[(band[:, 2] >= 0.60) & (band[:, 2] <= 0.85)]
            if len(band):
                fit["table_cells"] = np.unique(np.rint(band * [50, 50, 100]).astype(int), axis=0).tolist()
        if was_default and len(points) >= 30 and work.family not in ("kitchen_base", "worktop", "kitchen_insert"):
            z_low, z_high = (float(v) for v in np.percentile(points[:, 2], [2, 98]))
            if z_high >= lowest_top:
                item.z_min = work.frame.z_to_local(z_low if work.hanging and z_low > 0.15 else 0.0)
                item.z_max = work.frame.z_to_local(z_high)
                item.z_source = "points"
                fit["heights"] = "measured"
                report["heights_measured"] += 1
        item.fit = fit
        report["footprint"] += 1
        family_report["footprint"] += 1
    report["default_heights_left"] = sum(1 for w in works if w.item.z_source == "default")
    return report


def _kitchen_solids(
    work: _Work, footprint_item: Polygon, tops: dict[tuple, float], works: list[_Work], settings: ReconSettings,
    wall_lines: list[LineString] | None = None,
) -> tuple[str, list[Solid]]:
    """Kitchen run parts at the measured worktop height (structure of the plan kept)."""
    if work.family in ("kitchen_base", "worktop"):
        top = tops.get(work.key)
        if top is None and work.family == "worktop":
            top = _run_top_for(work, works, tops)  # a base standing back under its worktop has its own outline
    else:
        top = _run_top_for(work, works, tops)
    if top is None:
        return "none", []
    thickness = settings.worktop_thickness_m
    kind = str(work.item.catalogue_kind or "").lower()
    if work.family == "kitchen_base":
        return "kitchen", [extrusion("base", footprint_item, 0.0, top - thickness)]
    if work.family == "worktop":
        return "kitchen", [extrusion("worktop", footprint_item, top - thickness, top, source="measured")]
    if kind == "kitchen_sink":
        from shapely.geometry import Point
        from samcloud.bim.object_models import fit_kitchen_sink

        wall_side = 1
        if wall_lines:
            _x0, y0, _x1, y1 = footprint_item.bounds
            p_pos, p_neg = work.frame.xy_to_local([[0.0, y1], [0.0, y0]])
            d_pos = min(line.distance(Point(p_pos)) for line in wall_lines)
            d_neg = min(line.distance(Point(p_neg)) for line in wall_lines)
            wall_side = 1 if d_pos <= d_neg else -1
        return "kitchen", fit_kitchen_sink(footprint_item, top, wall_side=wall_side)
    if kind == "cooktop":
        from samcloud.bim.object_models import fit_cooktop

        return "kitchen", fit_cooktop(footprint_item, top)
    return "none", []


def reconstruct_from_project_files(
    items: list[Any], *, frame: Any, floor_z: float, ceiling_z: float | None, units_per_metre: float,
    instances_path: Path | str | None, settings: ReconSettings | None = None,
    wall_lines: list[LineString] | None = None,
) -> dict[str, Any] | None:
    """Plan hook: load ``classified.ply`` next to ``instances.json`` and reconstruct the items; None without a cloud."""
    settings = settings or load_recon_settings()
    if not settings.enabled or instances_path is None:
        return None
    ply = Path(instances_path).with_name("classified.ply")
    if not ply.is_file():
        return None
    cloud = load_scene_cloud(ply, frame, settings.classes)
    if cloud is None:
        return None
    from samcloud.bim.furniture_recon.discover import (
        canonical_semantic_labels, discover_missing_items, drop_doubles, load_instance_confidences, load_instance_labels, merge_split_appliances, relabel_storage_items,
    )

    relabelled = canonical_semantic_labels(items)
    added: list[Any] = []
    merged: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    storage_relabelled: list[dict[str, Any]] = []
    if settings.discover_instances:
        storage_relabelled = relabel_storage_items(
            items, cloud, load_instance_labels(instances_path), load_instance_confidences(instances_path), units_per_metre=units_per_metre, floor_z=floor_z,
        )
        merged = merge_split_appliances(items, cloud, units_per_metre=units_per_metre)
        from samcloud.bim.plan_model import PlanFurniture

        added = discover_missing_items(
            items, cloud, load_instance_labels(instances_path), units_per_metre=units_per_metre, floor_z=floor_z, item_factory=PlanFurniture,
            skipped=skipped,
        )
    report = reconstruct_items(items, cloud, units_per_metre=units_per_metre, floor_z=floor_z, ceiling_z=ceiling_z, settings=settings, wall_lines=wall_lines)
    if ply.parent.parent.name == "products":
        from .photo_check import check_furniture

        check_furniture(items, ply.parent.parent.parent, frame, units_per_metre)
    doubles = drop_doubles(items, units_per_metre, cloud)
    for item in added:  # keep the discovery provenance next to the fit metrics
        item.fit = {**(item.fit or {}), "added": "instance"}
    report["added_from_instances"] = [{"id": item.id, "label": item.semantic_label, "instance_id": item.instance_id} for item in added]
    report["semantic_labels_canonical"] = relabelled
    report["appliances_merged"] = merged
    report["doubles_dropped"] = doubles
    report["relabelled_storage"] = storage_relabelled
    done = {entry["id"]: entry for entry in storage_relabelled}
    for item in items:
        if item.id in done and item.fit is not None:
            item.fit["relabelled_from"] = done[item.id]["from"]
    report["discover_skipped"] = {reason: sum(1 for entry in skipped if entry["reason"].split(" (")[0] == reason) for reason in sorted({entry["reason"].split(" (")[0] for entry in skipped})}
    return {key: value for key, value in report.items()}
