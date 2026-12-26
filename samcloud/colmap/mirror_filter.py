# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Detect planar mirrors from SAM masks and remove reflected phantom geometry."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from samcloud.colmap.plane_fill import View, read_colmap_array


DEFAULTS = {
    "enabled": True, "ring_inner_px": 4, "ring_outer_px": 12, "min_depth_jump_m": 0.25,
    "merge_angle_deg": 3.0, "merge_offset_m": 0.03, "min_views": 2, "through_share": 0.8,
    "min_baseline_m": 0.3, "min_mask_share": 0.002, "mirror_dilate_px": 6, "merge_gap_m": 0.10,
    "ring_label_ids": [2, 5, 17], "fill_plane": False,
    # Kept with the mirror settings because the filter runs after depth fill.
    # These are the depth_fill tolerance and edge_tolerance defaults.
    "prior_tolerance": 0.03, "prior_edge_tolerance": 0.02,
    # The Depth-Anything prior counts as evidence only where COLMAP validates it: in a window
    # (fraction of the shorter image side) around the pixel at least ``prior_trust_min_valid``
    # of the pixels have valid COLMAP depth and their median relative residual is within
    # ``prior_tolerance``.  Elsewhere the prior is "unknown", neither support nor contradiction.
    "prior_trust_window_frac": 0.04, "prior_trust_min_valid": 0.05,
    "depth_edge_filter": {"enabled": True, "max_incidence_deg": 80.0, "edge_px": 1,
                          "edge_jump_rel": 0.05, "edge_jump_m": 0.03, "drop_lonely": False},
    # free_space_views: a reflection seen through the mirror (>= 2 views at its depth) that no plain view confirms and at
    # least this many plain views look straight through is removed (0 disables).  visibility_ignore_masks: SAM
    # mirror-mask pixels give no visibility evidence (their depth is virtual).
    "free_space_views": 2, "visibility_ignore_masks": True,
    # Experiment switches (all off by default; defaults reproduce the previous behaviour exactly):
    # phantom_min_behind_m: reflection ghosts are only removed this far (or the visibility margin, whichever is
    #   larger) behind the mirror plane; 0 keeps the visibility margin alone.
    # polygon_mask_all_views: project every confirmed mirror polygon into every view and treat the unoccluded
    #   part like the SAM mirror mask (TSDF fusion and visibility evidence), not only in the detection views.
    # protect_band_m / protect_front_m: points inside the mirror polygon prism from protect_band_m behind to
    #   protect_front_m in front of the plane survive the visibility, ray-march, class-coherence and haze removals.
    # max_area_m2 / require_wall_host_sides: detection sanity checks (0 = off); sanity_action "report" only
    #   records failing mirrors, "drop" discards them.
    # protect_phantom: band points also survive the phantom (reflection) removal - otherwise another mirror's
    #   cone can delete a mirror surface, whose own views see mirror pixels and so never count as direct views.
    # protect_band_track_input: the band test is made once at the step-6 input positions and the flag follows
    #   the points through all stages (snap / plane snapping can move a band point out of the band before the
    #   later removals test it at its new position).
    # protect_snap: "off" | "keep" | "plane": band points are not dropped by the TSDF snap (free space, behind
    #   surface, not converged) and are not put onto a wall/ceiling/floor plane; "keep" leaves them at their
    #   input position, "plane" projects them onto their own mirror plane (the nearest one whose prism holds them).
    "protect_phantom": False, "protect_band_track_input": False, "protect_snap": "off",
    "phantom_min_behind_m": 0.0, "polygon_mask_all_views": False, "protect_band_m": 0.0, "protect_front_m": 0.05,
    "max_area_m2": 0.0, "require_wall_host_sides": 0, "host_side_min_points": 10, "sanity_action": "report",
    # Detection hardening (all off by default; decisions are logged per mirror in ``Mirror.sanity`` and rejected
    # mirrors in ``detect_mirrors(...).dropped`` / the report's ``mirrors_dropped``):
    # plane_gate_max_tilt_deg / plane_gate_max_offset_m (0 = off): compare the mirror plane with the nearest
    #   roughly parallel wall plane (RANSAC on wall-class depth pixels in a band around the mirror mask,
    #   ``plane_gate_wall_label_ids``, ``plane_gate_wall_band_px`` beyond the ring); a plane tilted more than
    #   the maximum or further than the offset from that wall fails.  plane_gate_action: "report" (log only),
    #   "drop" (discard failing mirrors) or "snap_to_wall_parallel" (tilt failures take the wall normal and
    #   keep their offset, i.e. the plane through the mirror centre; offset failures are discarded).
    #   No wall found is only logged ("no_wall") unless plane_gate_require_wall is set.
    # min_camera_distance_m (0 = off): views whose camera centre lies closer than this to (or behind) the
    #   fitted plane are dropped as evidence; the group plane is refitted once without them and the mirror is
    #   rejected when fewer than ``min_views`` independent views remain.
    # mask_spill_guard: per view, mask pixels whose measured depth is not behind the final mirror plane by at
    #   least ``min_depth_jump_m`` (tiles, frames, objects in front: real surfaces, not reflections) are
    #   removed, the rest is opened by ``mask_spill_open_px``, the largest component kept and its convex hull
    #   becomes the polygon (falls back to the full mask below ``mask_spill_min_keep`` of the mask pixels).
    # merge_duplicates: after detection, merge mirrors of one physical mirror (normals within
    #   merge_duplicates_angle_deg, each plane within merge_duplicates_offset_m of the other centre, polygon
    #   overlap / smaller polygon >= merge_duplicates_overlap) into one record: union polygon, union views,
    #   area-weighted plane average.  (merge_angle_deg / merge_offset_m are the candidate grouping keys.)
    "plane_gate_max_tilt_deg": 0.0, "plane_gate_max_offset_m": 0.0, "plane_gate_action": "report",
    "plane_gate_require_wall": False, "plane_gate_wall_label_ids": [2], "plane_gate_wall_band_px": 40,
    "plane_gate_wall_ransac_m": 0.03,
    "min_camera_distance_m": 0.0,
    "mask_spill_guard": False, "mask_spill_open_px": 2, "mask_spill_min_keep": 0.2,
    "merge_duplicates": False, "merge_duplicates_angle_deg": 5.0, "merge_duplicates_offset_m": 0.05,
    "merge_duplicates_overlap": 0.3,
}


class MirrorList(list):
    """Confirmed mirrors; ``dropped`` lists mirrors/candidates the optional detection checks rejected."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.dropped: list[dict[str, Any]] = []


@dataclass
class MirrorCandidate:
    view: View
    normal: np.ndarray
    offset: float
    center: np.ndarray
    mask: np.ndarray
    outline: np.ndarray
    ring_points: np.ndarray
    ring_depths: np.ndarray
    # optional, only filled when the plane gate / mask spill guard is on
    wall_points: np.ndarray | None = None
    mask_depths: np.ndarray | None = None  # geometric depth at the mask pixels (np.nonzero order), 0 = invalid


@dataclass
class Mirror:
    normal: np.ndarray
    offset: float
    center: np.ndarray
    polygons: list[np.ndarray]
    views: list[View]
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    dilate_px: int = 6
    filter_stats: dict[str, int] = field(default_factory=dict)
    # minimum removal depth behind the plane in project units (phantom_min_behind_m x units_per_metre; 0 = margin only)
    min_behind: float = 0.0
    # detection sanity numbers/flags (only filled when a sanity check is configured)
    sanity: dict[str, Any] = field(default_factory=dict)
    # ring inlier points of the plane fit (kept for merging duplicates)
    ring_points: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def area(self) -> float:
        def fallback() -> float:
            total = 0.0
            for points in self.polygons:
                try:
                    array = np.asarray(points, dtype=np.float64)
                    if array.ndim == 2 and len(array) >= 3 and np.isfinite(array[:, :2]).all():
                        total += abs(_polygon_area(array[:, :2]))
                except (TypeError, ValueError):
                    continue
            return float(total)

        try:
            from shapely.geometry import MultiPolygon, Polygon
            from shapely.ops import unary_union
        except ImportError:
            return fallback()
        try:
            try:
                from shapely import make_valid
            except ImportError:
                make_valid = None
            parts = []
            for points in self.polygons:
                array = np.asarray(points, dtype=np.float64)
                if array.ndim != 2 or len(array) < 3 or not np.isfinite(array[:, :2]).all():
                    continue
                polygon = Polygon(array[:, :2])
                if not polygon.is_valid:
                    polygon = make_valid(polygon) if make_valid is not None else polygon.buffer(0)
                geometries = getattr(polygon, "geoms", [polygon])
                parts.extend(g for g in geometries if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty)
            if not parts:
                return 0.0
            area = float(unary_union(parts).area)
            return area if np.isfinite(area) else fallback()
        except Exception:  # GEOSException / TopologyException on odd geometry: the area is report-only
            return fallback()

    @property
    def baseline_m(self) -> float:
        if len(self.views) < 2:
            return 0.0
        centres = np.stack([view.center for view in self.views])
        return float(np.max(np.linalg.norm(centres[:, None] - centres[None, :], axis=2)))


def read_mirror_mask(masks_dir: Path | str | None, image_name: str) -> np.ndarray | None:
    if masks_dir is None:
        return None
    path = Path(masks_dir) / f"{image_name}.png"
    if not path.is_file():
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if mask is None else mask > 0


def _resized(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask.astype(bool, copy=False)
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def _world_points(view: View, pixels: np.ndarray, depths: np.ndarray, depth_shape: tuple[int, int]) -> np.ndarray:
    height, width = depth_shape
    u = (pixels[:, 0] + 0.5) * view.width / width
    v = (pixels[:, 1] + 0.5) * view.height / height
    local = np.column_stack(((u - view.cx) * depths / view.fx, (v - view.cy) * depths / view.fy, depths))
    return (local - view.translation) @ view.rotation


def _fit_plane_ransac(points: np.ndarray, depths: np.ndarray, seed: int = 0) -> tuple[np.ndarray, float, np.ndarray] | None:
    if len(points) < 20:
        return None
    threshold = 0.02 + 0.005 * float(np.median(depths))
    rng = np.random.default_rng(seed)
    best = np.zeros(len(points), dtype=bool)
    trials = min(512, max(96, len(points) // 3))
    for _ in range(trials):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        offset = -float(normal @ sample[0])
        inliers = np.abs(points @ normal + offset) <= threshold
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 3:
        return None
    centered = points[best] - points[best].mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    normal /= np.linalg.norm(normal)
    offset = -float(normal @ points[best].mean(axis=0))
    best = np.abs(points @ normal + offset) <= threshold
    return normal, offset, best


def _mask_hull(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(np.vstack(contours)).reshape(-1, 2).astype(float)
    return hull if len(hull) >= 3 else None


def mirror_candidate(view: View, geometric: np.ndarray, mask: np.ndarray, settings: dict[str, Any],
                     labels: np.ndarray | None = None) -> MirrorCandidate | None:
    """Fit one mirror plane from a SAM mask and its surrounding geometric-depth ring."""
    from samcloud.colmap.surface_fusion import view_depth

    settings = {**DEFAULTS, **(settings or {})}
    if mask.mean() < float(settings["min_mask_share"]):
        return None
    mask = _resized(mask, geometric.shape)
    outer = cv2.dilate(mask.astype(np.uint8), np.ones((2 * int(settings["ring_outer_px"]) + 1,) * 2, np.uint8)) > 0
    inner = cv2.dilate(mask.astype(np.uint8), np.ones((2 * int(settings["ring_inner_px"]) + 1,) * 2, np.uint8)) > 0
    ring = outer & ~inner
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != geometric.shape:
            labels = cv2.resize(labels, (geometric.shape[1], geometric.shape[0]), interpolation=cv2.INTER_NEAREST)
        ring &= np.isin(labels, np.asarray(settings["ring_label_ids"], dtype=np.uint8))
    combined = view_depth(view, geometric, None, None, (), {"max_geometric_depth": np.inf,
                          "geometric_weight": 1.0, "prior_weight": 0.0,
                          "depth_edge_filter": settings["depth_edge_filter"]}, device="cpu")
    if combined is None:
        return None
    depth = combined[0].cpu().numpy()
    pixels_yx = np.argwhere(ring & (depth > 0))
    if len(pixels_yx) < 20:
        return None
    pixels = pixels_yx[:, ::-1]
    depths = depth[pixels_yx[:, 0], pixels_yx[:, 1]]
    points = _world_points(view, pixels, depths, depth.shape)
    fitted = _fit_plane_ransac(points, depths, view.index)
    if fitted is None:
        return None
    normal, offset, inliers = fitted
    if inliers.mean() < 0.60:
        return None
    if abs(float(normal[2])) > np.sin(np.deg2rad(10.0)):
        return None
    center = points[inliers].mean(axis=0)
    if normal @ (view.center - center) < 0:
        normal, offset = -normal, -offset
    inside = mask & (depth > 0)
    py, px = np.nonzero(inside)
    if not len(px):
        return None
    observed = depth[py, px]
    u = (px + 0.5) * view.width / depth.shape[1]
    v = (py + 0.5) * view.height / depth.shape[0]
    directions = np.column_stack(((u - view.cx) / view.fx, (v - view.cy) / view.fy, np.ones(len(u)))) @ view.rotation
    denominator = directions @ normal
    plane_depth = -(view.center @ normal + offset) / denominator
    valid = np.isfinite(plane_depth) & (plane_depth > 0)
    if not valid.any() or float(np.median(observed[valid] - plane_depth[valid])) < float(settings["min_depth_jump_m"]) * float(settings.get("units_per_metre", 1.0)):
        return None
    hull = _mask_hull(mask)
    if hull is None:
        return None
    directions = np.column_stack((((hull[:, 0] + 0.5) * view.width / depth.shape[1] - view.cx) / view.fx,
                                  ((hull[:, 1] + 0.5) * view.height / depth.shape[0] - view.cy) / view.fy,
                                  np.ones(len(hull)))) @ view.rotation
    distances = -(view.center @ normal + offset) / (directions @ normal)
    outline = view.center + directions * distances[:, None]
    wall_points = _wall_band_points(view, depth, mask, labels, settings) if _plane_gate_active(settings) else None
    mask_depths = depth[mask].astype(np.float32) if bool(settings.get("mask_spill_guard", False)) else None
    return MirrorCandidate(view, normal, offset, center, mask, outline, points, depths, wall_points, mask_depths)


def _plane_gate_active(settings: dict[str, Any]) -> bool:
    return float(settings.get("plane_gate_max_tilt_deg", 0.0) or 0.0) > 0 \
        or float(settings.get("plane_gate_max_offset_m", 0.0) or 0.0) > 0


def _wall_band_points(view: View, depth: np.ndarray, mask: np.ndarray, labels: np.ndarray | None,
                      settings: dict[str, Any], limit: int = 4000) -> np.ndarray:
    """World points of wall-class pixels (any class without labels) in a band around the mirror mask."""
    inner_px = int(settings["ring_inner_px"])
    outer_px = int(settings["ring_outer_px"]) + max(1, int(settings.get("plane_gate_wall_band_px", 40)))
    outer = cv2.dilate(mask.astype(np.uint8), np.ones((2 * outer_px + 1,) * 2, np.uint8)) > 0
    inner = cv2.dilate(mask.astype(np.uint8), np.ones((2 * inner_px + 1,) * 2, np.uint8)) > 0
    band = outer & ~inner & (depth > 0)
    if labels is not None:
        band &= np.isin(labels, np.asarray(settings.get("plane_gate_wall_label_ids", [2]), dtype=np.int64))
    pixels_yx = np.argwhere(band)
    if len(pixels_yx) > limit:
        pixels_yx = pixels_yx[np.random.default_rng(view.index).choice(len(pixels_yx), limit, replace=False)]
    if not len(pixels_yx):
        return np.zeros((0, 3))
    return _world_points(view, pixels_yx[:, ::-1], depth[pixels_yx[:, 0], pixels_yx[:, 1]], depth.shape)


def _basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(normal, axis)
    first /= np.linalg.norm(first)
    return first, np.cross(normal, first)


def _polygon_area(points: np.ndarray) -> float:
    return 0.5 * float(np.dot(points[:, 0], np.roll(points[:, 1], -1)) - np.dot(points[:, 1], np.roll(points[:, 0], -1)))


def _point_in_polygon_2d(point: np.ndarray, polygon: np.ndarray) -> bool:
    x, y = point
    crossing = False
    for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
        if (first[1] > y) != (second[1] > y):
            crossing ^= x < (second[0] - first[0]) * (y - first[1]) / (second[1] - first[1] + 1e-12) + first[0]
    return crossing


def _segment_distance_2d(point: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    direction = second - first
    length_sq = float(direction @ direction)
    if length_sq <= 1e-12:
        return float(np.linalg.norm(point - first))
    fraction = np.clip(float((point - first) @ direction) / length_sq, 0.0, 1.0)
    return float(np.linalg.norm(point - (first + fraction * direction)))


def _polygon_distance_2d(first: np.ndarray, second: np.ndarray) -> float:
    if any(_point_in_polygon_2d(point, second) for point in first) or any(_point_in_polygon_2d(point, first) for point in second):
        return 0.0
    return min(_segment_distance_2d(point, edge_first, edge_second)
               for polygon, other in ((first, second), (second, first))
               for point in polygon
               for edge_first, edge_second in zip(other, np.roll(other, -1, axis=0)))


def _candidate_polygons(candidate: MirrorCandidate, normal: np.ndarray, center: np.ndarray) -> np.ndarray:
    first, second = _basis(normal)
    relative = candidate.outline - center
    return np.column_stack((relative @ first, relative @ second))


def _candidates_merge(first: MirrorCandidate, second: MirrorCandidate, settings: dict[str, Any]) -> bool:
    """Return whether two local mirror observations represent one physical mirror."""
    alignment = float(first.normal @ second.normal)
    if abs(alignment) < np.cos(np.deg2rad(float(settings["merge_angle_deg"]))):
        return False
    second_normal = second.normal if alignment >= 0 else -second.normal
    second_offset = second.offset if alignment >= 0 else -second.offset
    maximum_offset = float(settings["merge_offset_m"]) * float(settings.get("units_per_metre", 1.0))
    # Global plane offsets vary with the arbitrary reconstruction origin when normals differ.
    # Compare each fitted plane at the other observation's local polygon centre instead.
    if abs(float(first.normal @ second.center + first.offset)) > maximum_offset:
        return False
    if abs(float(second_normal @ first.center + second_offset)) > maximum_offset:
        return False
    first_polygon = _candidate_polygons(first, first.normal, first.center)
    second_polygon = _candidate_polygons(second, first.normal, first.center)
    maximum_gap = float(settings["merge_gap_m"]) * float(settings.get("units_per_metre", 1.0))
    return _polygon_distance_2d(first_polygon, second_polygon) <= maximum_gap


def detect_mirrors(views: list[View], stereo_dir: Path, masks_dir: Path | str | None, settings: dict[str, Any],
                   labels_dir: Path | str | None = None) -> list[Mirror]:
    """Return confirmed mirrors; an absent mask folder intentionally yields no mirrors."""
    settings = {**DEFAULTS, **(settings or {})}
    if not bool(settings["enabled"]) or masks_dir is None or not Path(masks_dir).is_dir():
        return []
    unit = float(settings.get("units_per_metre", 1.0))
    min_camera = max(0.0, float(settings.get("min_camera_distance_m", 0.0) or 0.0)) * unit
    result = MirrorList()
    candidates: list[MirrorCandidate] = []
    for view in views:
        mask = read_mirror_mask(masks_dir, view.name)
        path = Path(stereo_dir) / "depth_maps" / f"{view.name}.geometric.bin"
        if mask is None or mask.mean() < float(settings["min_mask_share"]) or not path.is_file():
            continue
        labels_path = Path(labels_dir) / f"{view.name}.png" if labels_dir is not None else None
        labels = cv2.imread(str(labels_path), cv2.IMREAD_UNCHANGED) if labels_path is not None and labels_path.is_file() else None
        candidate = mirror_candidate(view, read_colmap_array(path), mask, settings, labels)
        if candidate is not None and min_camera > 0:
            distance = float(candidate.normal @ view.center + candidate.offset)
            if distance < min_camera:
                result.dropped.append({"stage": "candidate", "reason": "camera_too_close", "views": [view.name],
                                       "camera_distance_m": round(distance / unit, 3),
                                       "centre": [round(float(value), 3) for value in candidate.center]})
                continue
        if candidate is not None:
            candidates.append(candidate)
    groups: list[list[MirrorCandidate]] = []
    for candidate in candidates:
        for group in groups:
            if any(_candidates_merge(candidate, other, settings) for other in group):
                group.append(candidate)
                break
        else:
            groups.append([candidate])
    gate_active = _plane_gate_active(settings)
    spill_guard = bool(settings.get("mask_spill_guard", False))
    for group in groups:
        if len(_independent(group, settings)) < int(settings["min_views"]):
            continue
        plane = _group_plane(group)
        if plane is None:
            continue
        normal, offset, center, ring_inliers = plane
        decisions: dict[str, Any] = {}
        if min_camera > 0:
            group, refit, camera_info = _camera_support(group, plane, min_camera, settings)
            decisions["camera_distance"] = camera_info
            if refit is None:
                result.dropped.append(_drop_record("camera_too_close", normal, center, group, camera_distance=camera_info))
                print(f"Mirror at {np.round(center, 2).tolist()} dropped: supporting cameras closer than "
                      f"{min_camera / unit:.2f} m to its plane")
                continue
            normal, offset, center, ring_inliers = refit
        snapped = False
        if gate_active:
            walls = [candidate.wall_points for candidate in group if candidate.wall_points is not None]
            wall_points = np.concatenate(walls) if walls else np.zeros((0, 3))
            normal, offset, gate_info, keep = _plane_gate(normal, offset, center, wall_points, settings,
                                                          min(candidate.view.index for candidate in group))
            decisions["plane_gate"] = gate_info
            if not keep:
                result.dropped.append(_drop_record("plane_gate", normal, center, group, plane_gate=gate_info))
                print(f"Mirror at {np.round(center, 2).tolist()} dropped by the plane gate: {gate_info.get('flags')}")
                continue
            snapped = gate_info.get("decision") == "snapped"
            if snapped and min_camera > 0:
                close = [candidate for candidate in group if float(normal @ candidate.view.center + offset) < min_camera]
                decisions["camera_distance"]["dropped_after_snap"] = [candidate.view.name for candidate in close]
                group = [candidate for candidate in group if all(candidate is not other for other in close)]
                if not group or len(_independent(group, settings)) < int(settings["min_views"]):
                    result.dropped.append(_drop_record("camera_too_close", normal, center, group or close,
                                                       camera_distance=decisions["camera_distance"]))
                    continue
        first, second = _basis(normal)
        polygons = []
        spill_status: dict[str, int] = {}
        for candidate in group:
            outline = None
            if spill_guard:
                outline, status = _spill_clipped_outline(candidate, normal, offset, settings)
                spill_status[status] = spill_status.get(status, 0) + 1
            if outline is None and snapped:
                outline = _rays_to_plane(candidate.view.center, candidate.outline, normal, offset)
            if outline is None:
                outline = candidate.outline
            relative = outline - center
            polygons.append(np.column_stack((relative @ first, relative @ second)))
        mirror = Mirror(normal, offset, center, polygons, [candidate.view for candidate in group],
                        {candidate.view.name: candidate.mask for candidate in group},
                        int(settings["mirror_dilate_px"]))
        mirror.ring_points = ring_inliers
        mirror.min_behind = max(0.0, float(settings.get("phantom_min_behind_m", 0.0) or 0.0)) * unit
        mirror.sanity = mirror_sanity(mirror, ring_inliers, settings)
        if spill_guard:
            unclipped = [np.column_stack(((candidate.outline - center) @ first, (candidate.outline - center) @ second))
                         for candidate in group]
            before = Mirror(normal, offset, center, unclipped, []).area
            decisions["spill_guard"] = {"views": spill_status, "area_before_m2": round(before / (unit * unit), 4),
                                        "area_after_m2": round(mirror.area / (unit * unit), 4)}
        if decisions:
            mirror.sanity = {**mirror.sanity, **decisions}
        if mirror.sanity.get("flags") and str(settings.get("sanity_action", "report")) == "drop":
            print(f"Mirror at {np.round(center, 2).tolist()} dropped by the sanity checks: {mirror.sanity['flags']}")
            result.dropped.append(_drop_record("sanity", normal, center, group, flags=list(mirror.sanity["flags"])))
            continue
        result.append(mirror)
    if bool(settings.get("merge_duplicates", False)) and len(result) > 1:
        merged = MirrorList(merge_duplicate_mirrors(list(result), settings))
        merged.dropped = result.dropped
        result = merged
    return result


def _independent(group: list[MirrorCandidate], settings: dict[str, Any]) -> list[MirrorCandidate]:
    """Candidates of ``group`` whose cameras are at least ``min_baseline_m`` apart (greedy, in order)."""
    independent: list[MirrorCandidate] = []
    for candidate in group:
        if not independent or all(np.linalg.norm(candidate.view.center - other.view.center) >= float(settings["min_baseline_m"]) * float(settings.get("units_per_metre", 1.0))
                                  for other in independent):
            independent.append(candidate)
    return independent


def _group_plane(group: list[MirrorCandidate]) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """(normal towards the first camera, offset, centre, ring inlier points) of a candidate group, or None."""
    all_points = np.concatenate([candidate.ring_points for candidate in group])
    all_depths = np.concatenate([candidate.ring_depths for candidate in group])
    fitted = _fit_plane_ransac(all_points, all_depths, min(candidate.view.index for candidate in group))
    if fitted is None or fitted[2].mean() < 0.60:
        return None
    normal, offset, inliers = fitted
    if abs(float(normal[2])) > np.sin(np.deg2rad(10.0)):
        return None
    center = all_points[inliers].mean(axis=0)
    if normal @ (group[0].view.center - center) < 0:
        normal, offset = -normal, -offset
    return normal, offset, center, all_points[inliers]


def _drop_record(reason: str, normal: np.ndarray, center: np.ndarray, group: list[MirrorCandidate],
                 **details: Any) -> dict[str, Any]:
    return {"stage": "mirror", "reason": reason, "centre": [round(float(value), 3) for value in center],
            "normal": [round(float(value), 4) for value in normal],
            "views": [candidate.view.name for candidate in group], **details}


def _camera_support(group: list[MirrorCandidate], plane: tuple, min_camera: float, settings: dict[str, Any]):
    """Drop views whose camera lies closer than ``min_camera`` to (or behind) the group plane; refit once.

    Returns (remaining group, plane or None when the mirror is rejected, log dict).
    """
    unit = float(settings.get("units_per_metre", 1.0))
    normal, offset = plane[0], plane[1]
    distances = [float(normal @ candidate.view.center + offset) for candidate in group]
    close = [candidate for candidate, distance in zip(group, distances) if distance < min_camera]
    info: dict[str, Any] = {"min_m": round(min(distances) / unit, 3), "dropped_views": [c.view.name for c in close]}
    if not close:
        info["decision"] = "kept"
        return group, plane, info
    kept = [candidate for candidate in group if all(candidate is not other for other in close)]
    if not kept or len(_independent(kept, settings)) < int(settings["min_views"]):
        info["decision"] = "dropped"
        return kept or group, None, info
    refit = _group_plane(kept)
    if refit is None:
        info["decision"] = "dropped_refit_failed"
        return kept, None, info
    after = [float(refit[0] @ candidate.view.center + refit[1]) for candidate in kept]
    info["min_after_m"] = round(min(after) / unit, 3)
    if min(after) < min_camera:
        info["decision"] = "dropped"
        return kept, None, info
    info["decision"] = "refit"
    return kept, refit, info


def _vertical_planes(points: np.ndarray, threshold: float, seed: int = 0, max_planes: int = 4,
                     trials: int = 256) -> list[tuple[np.ndarray, float, int]]:
    """Sequential RANSAC for near-vertical planes (|n_z| <= sin 10 deg): [(normal, offset, inliers)]."""
    rng = np.random.default_rng(seed)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) > 20000:
        points = points[rng.choice(len(points), 20000, replace=False)]
    minimum = max(30, int(0.05 * len(points)))
    max_z = np.sin(np.deg2rad(10.0))
    planes: list[tuple[np.ndarray, float, int]] = []
    remaining = points
    for _ in range(max_planes):
        if len(remaining) < minimum:
            break
        best, best_count = None, 0
        for _trial in range(trials):
            sample = remaining[rng.choice(len(remaining), 3, replace=False)]
            normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
            norm = np.linalg.norm(normal)
            if norm < 1e-12:
                continue
            normal = normal / norm
            if abs(float(normal[2])) > max_z:
                continue
            offset = -float(normal @ sample[0])
            count = int((np.abs(remaining @ normal + offset) <= threshold).sum())
            if count > best_count:
                best, best_count = (normal, offset), count
        if best is None or best_count < minimum:
            break
        normal, offset = best
        inliers = np.abs(remaining @ normal + offset) <= threshold
        centre = remaining[inliers].mean(axis=0)
        _u, _s, vt = np.linalg.svd(remaining[inliers] - centre, full_matrices=False)
        refined = vt[-1] / np.linalg.norm(vt[-1])
        if abs(float(refined[2])) <= max_z:
            normal, offset = refined, -float(refined @ centre)
            inliers = np.abs(remaining @ normal + offset) <= threshold
        planes.append((normal, offset, int(inliers.sum())))
        remaining = remaining[~inliers]
    return planes


def _plane_gate(normal: np.ndarray, offset: float, center: np.ndarray, wall_points: np.ndarray,
                settings: dict[str, Any], seed: int = 0) -> tuple[np.ndarray, float, dict[str, Any], bool]:
    """Compare a mirror plane with the nearest roughly parallel wall plane; returns (normal, offset, log, keep)."""
    unit = float(settings.get("units_per_metre", 1.0))
    max_tilt = float(settings.get("plane_gate_max_tilt_deg", 0.0) or 0.0)
    max_offset = float(settings.get("plane_gate_max_offset_m", 0.0) or 0.0) * unit
    action = str(settings.get("plane_gate_action", "report"))
    threshold = float(settings.get("plane_gate_wall_ransac_m", 0.03)) * unit
    info: dict[str, Any] = {"action": action, "wall_points": int(len(wall_points))}
    walls = [(n, d) for n, d, _count in _vertical_planes(wall_points, threshold, seed)
             if abs(float(n @ normal)) >= np.cos(np.deg2rad(45.0))] if len(wall_points) else []
    if not walls:
        keep = not (bool(settings.get("plane_gate_require_wall", False)) and action in ("drop", "snap_to_wall_parallel"))
        info.update({"wall_found": False, "flags": ["no_wall"], "decision": "kept" if keep else "dropped"})
        return normal, offset, info, keep
    wall_normal, wall_offset = min(walls, key=lambda wall: abs(float(wall[0] @ center + wall[1])))
    if float(wall_normal @ normal) < 0:
        wall_normal, wall_offset = -wall_normal, -wall_offset
    tilt = float(np.degrees(np.arccos(np.clip(float(wall_normal @ normal), -1.0, 1.0))))
    signed = float(wall_normal @ center + wall_offset)  # > 0: mirror in front of the wall (camera side)
    flags = []
    if max_tilt > 0 and tilt > max_tilt:
        flags.append("tilt_gt_max")
    if max_offset > 0 and abs(signed) > max_offset:
        flags.append("offset_gt_max")
    info.update({"wall_found": True, "wall_normal": [round(float(v), 4) for v in wall_normal],
                 "wall_offset": round(float(wall_offset), 4), "tilt_deg": round(tilt, 2),
                 "offset_m": round(signed / unit, 4), "flags": flags})
    decision = "kept"
    if flags and action == "drop":
        decision = "dropped"
    elif flags and action == "snap_to_wall_parallel":
        if "offset_gt_max" in flags:
            decision = "dropped"
        else:
            normal, offset, decision = wall_normal.copy(), -float(wall_normal @ center), "snapped"
    info["decision"] = decision
    return normal, offset, info, decision != "dropped"


def _rays_to_plane(origin: np.ndarray, points: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Intersect the rays origin -> points with a plane (orthogonal projection where a ray misses it)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    directions = points - origin
    denominator = directions @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = -(origin @ normal + offset) / np.where(np.abs(denominator) > 1e-12, denominator, np.nan)
    result = origin + directions * fraction[:, None]
    bad = ~np.isfinite(fraction) | (fraction <= 0)
    if bad.any():
        result[bad] = points[bad] - (points[bad] @ normal + offset)[:, None] * normal
    return result


def _spill_clipped_outline(candidate: MirrorCandidate, normal: np.ndarray, offset: float,
                           settings: dict[str, Any]) -> tuple[np.ndarray | None, str]:
    """Outline (on the given plane) of the part of the mask that looks through the mirror, or (None, reason).

    A reflection's measured depth is virtual and lies behind the mirror plane.  Mask pixels with a valid depth
    that is not at least ``min_depth_jump_m`` behind the plane (tiles around the glass, the frame, objects in
    front) are real surfaces: they are removed.  Pixels without depth stay (unknown).  The rest is opened,
    the largest component kept and its convex hull projected onto the plane, so inner gaps do not matter.
    """
    if candidate.mask_depths is None:
        return None, "no_depth"
    view, mask = candidate.view, np.asarray(candidate.mask, dtype=bool)
    py, px = np.nonzero(mask)
    measured = np.asarray(candidate.mask_depths, dtype=np.float64)
    if len(measured) != len(px) or not len(px):
        return None, "no_depth"
    height, width = mask.shape
    u = (px + 0.5) * view.width / width
    v = (py + 0.5) * view.height / height
    directions = np.column_stack(((u - view.cx) / view.fx, (v - view.cy) / view.fy, np.ones(len(u)))) @ view.rotation
    denominator = directions @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        plane = -(view.center @ normal + offset) / np.where(np.abs(denominator) > 1e-12, denominator, np.nan)
    jump = float(settings["min_depth_jump_m"]) * float(settings.get("units_per_metre", 1.0))
    spill = (measured > 0) & np.isfinite(plane) & (plane > 0) & (measured < plane + jump)
    if not spill.any():
        return None, "no_spill"
    keep = np.zeros(mask.shape, np.uint8)
    keep[py[~spill], px[~spill]] = 1
    radius = int(settings.get("mask_spill_open_px", 2))
    if radius > 0:
        keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((2 * radius + 1,) * 2, np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
    if count <= 1:
        return None, "fallback_empty"
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[largest, cv2.CC_STAT_AREA]) < float(settings.get("mask_spill_min_keep", 0.2)) * len(px):
        return None, "fallback_small"
    hull = _mask_hull(components == largest)
    if hull is None:
        return None, "fallback_empty"
    directions = np.column_stack((((hull[:, 0] + 0.5) * view.width / width - view.cx) / view.fx,
                                  ((hull[:, 1] + 0.5) * view.height / height - view.cy) / view.fy,
                                  np.ones(len(hull)))) @ view.rotation
    points = view.center + directions
    return _rays_to_plane(view.center, points, normal, offset), "clipped"


def _polygons_world(mirror: Mirror) -> list[np.ndarray]:
    first, second = _basis(mirror.normal)
    result = []
    for polygon in mirror.polygons:
        planar = np.asarray(polygon, dtype=np.float64)
        if planar.ndim == 2 and len(planar) >= 3 and np.isfinite(planar[:, :2]).all():
            result.append(mirror.center + planar[:, :1] * first + planar[:, 1:2] * second)
    return result


def evidence_switch_enabled() -> bool:
    """True when ``window_mirror_evidence.enabled`` (config/bim_openings.yaml) is on; any config problem means off."""
    try:
        from samcloud.bim.openings3d.config import load_openings_config

        section = getattr(load_openings_config(), "window_mirror_evidence", None)
        return bool(section is not None and getattr(section, "enabled", False))
    except Exception:  # noqa: BLE001 - the evidence products are optional
        return False


def mirror_evidence_product(
    mirrors: list[Mirror], units_per_metre: float = 1.0
) -> dict[str, Any]:
    """Machine-readable mirror planes (world polygons) for the opening refinement (WP5, additive)."""
    unit = float(units_per_metre) if units_per_metre and units_per_metre > 0 else 1.0
    planes = []
    for mirror in mirrors:
        polygons = [
            np.asarray(world, dtype=np.float64).tolist()
            for world in _polygons_world(mirror)
        ]
        planes.append(
            {
                "normal": [float(value) for value in mirror.normal],
                "offset": float(mirror.offset),
                "centre": [float(value) for value in mirror.center],
                "frame_polygons": polygons,
                "area_m2": float(mirror.area) / (unit * unit),
                "views": [view.name for view in mirror.views],
            }
        )
    return {"kind": "mirror_evidence", "planes": planes}


def write_mirror_evidence(
    path: Path | str, mirrors: list[Mirror], units_per_metre: float = 1.0
) -> Path:
    """Write ``mirror_evidence_product`` atomically as JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                mirror_evidence_product(mirrors, units_per_metre),
                indent=2,
                default=float,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def _polygon_overlap(first: Mirror, second: Mirror, cells: int = 256) -> float:
    """Overlap area / smaller area of two mirrors' polygon unions, rasterised in ``first``'s plane."""
    axis_u, axis_v = _basis(first.normal)
    planes = []
    for mirror in (first, second):
        planes.append([np.column_stack(((world - first.center) @ axis_u, (world - first.center) @ axis_v))
                       for world in _polygons_world(mirror)])
    if not planes[0] or not planes[1]:
        return 0.0
    stacked = np.concatenate(planes[0] + planes[1])
    low, high = stacked.min(axis=0), stacked.max(axis=0)
    cell = max(float(np.max(high - low)) / cells, 1e-9)
    shape = (int(np.ceil((high[1] - low[1]) / cell)) + 2, int(np.ceil((high[0] - low[0]) / cell)) + 2)
    rasters = []
    for polygons in planes:
        raster = np.zeros(shape, np.uint8)
        for polygon in polygons:
            corners = (polygon - low) / cell + 0.5
            cv2.fillPoly(raster, [np.round(corners * 16.0).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        rasters.append(raster > 0)
    smaller = min(int(rasters[0].sum()), int(rasters[1].sum()))
    return float((rasters[0] & rasters[1]).sum()) / smaller if smaller else 0.0


def _mirrors_duplicate(first: Mirror, second: Mirror, settings: dict[str, Any]) -> bool:
    unit = float(settings.get("units_per_metre", 1.0))
    if float(first.normal @ second.normal) < np.cos(np.deg2rad(float(settings.get("merge_duplicates_angle_deg", 5.0)))):
        return False
    maximum = float(settings.get("merge_duplicates_offset_m", 0.05)) * unit
    if abs(float(first.normal @ second.center + first.offset)) > maximum \
            or abs(float(second.normal @ first.center + second.offset)) > maximum:
        return False
    return _polygon_overlap(first, second) >= float(settings.get("merge_duplicates_overlap", 0.3))


def _merge_two(first: Mirror, second: Mirror, settings: dict[str, Any]) -> Mirror:
    """One record for two observations of a physical mirror.

    The plane is the area-weighted average of both planes (they already agree within the merge tolerances;
    a fresh RANSAC on the union ring could bring back a tilt the plane gate removed).
    """
    unit = float(settings.get("units_per_metre", 1.0))
    weights = np.array([max(first.area, 1e-9), max(second.area, 1e-9)])
    normal = weights[0] * first.normal + weights[1] * second.normal
    normal = normal / np.linalg.norm(normal)
    center = (weights[0] * first.center + weights[1] * second.center) / weights.sum()
    offset = -float(normal @ center)
    axis_u, axis_v = _basis(normal)
    polygons = [np.column_stack(((world - center) @ axis_u, (world - center) @ axis_v))
                for mirror in (first, second) for world in _polygons_world(mirror)]
    views, masks = list(first.views), dict(first.masks)
    for view in second.views:
        if all(view.name != other.name for other in views):
            views.append(view)
    for name, mask in second.masks.items():
        if name in masks and np.shape(masks[name]) == np.shape(mask):
            masks[name] = np.asarray(masks[name], dtype=bool) | np.asarray(mask, dtype=bool)
        else:
            masks.setdefault(name, mask)
    merged = Mirror(normal, offset, center, polygons, views, masks, max(first.dilate_px, second.dilate_px))
    merged.min_behind = max(float(first.min_behind or 0.0), float(second.min_behind or 0.0))
    rings = [mirror.ring_points for mirror in (first, second) if mirror.ring_points is not None]
    merged.ring_points = np.concatenate(rings) if rings else None
    members = []
    for mirror in (first, second):
        previous = (mirror.sanity or {}).get("merge")
        members.extend(previous["members"] if previous else [{
            "centre": [round(float(value), 3) for value in mirror.center],
            "normal": [round(float(value), 4) for value in mirror.normal],
            "area_m2": round(float(mirror.area) / (unit * unit), 4), "views": [view.name for view in mirror.views]}])
    merged.sanity = {**(first.sanity or {}), "merge": {"members": members, "count": len(members)}}
    return merged


def merge_duplicate_mirrors(mirrors: list[Mirror], settings: dict[str, Any]) -> list[Mirror]:
    """Merge mirror records of one physical mirror (``merge_duplicates``); larger records absorb smaller ones."""
    order = sorted(range(len(mirrors)), key=lambda index: -float(mirrors[index].area))
    items = [[index, mirrors[index]] for index in order]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if _mirrors_duplicate(items[i][1], items[j][1], settings):
                    first, second = items[i][1], items[j][1]
                    items[i] = [min(items[i][0], items[j][0]), _merge_two(first, second, settings)]
                    del items[j]
                    print(f"Mirror records at {np.round(first.center, 2).tolist()} and "
                          f"{np.round(second.center, 2).tolist()} merged as duplicates")
                    changed = True
                    break
            if changed:
                break
    return [mirror for _index, mirror in sorted(items, key=lambda item: item[0])]


def mirror_sanity(mirror: Mirror, ring_inliers: np.ndarray, settings: dict[str, Any]) -> dict[str, Any]:
    """Detection sanity numbers; empty unless ``max_area_m2`` or ``require_wall_host_sides`` is configured.

    ``host_sides``: on how many of the four sides of the mirror outline (left/right/below/above in the plane)
    at least ``host_side_min_points`` ring points lie on the mirror plane, i.e. a host wall frames it there.
    """
    max_area = float(settings.get("max_area_m2", 0.0) or 0.0)
    required_sides = int(settings.get("require_wall_host_sides", 0) or 0)
    if max_area <= 0 and required_sides <= 0:
        return {}
    unit = float(settings.get("units_per_metre", 1.0))
    area_m2 = float(mirror.area) / max(unit * unit, 1e-12)
    corners = np.concatenate([np.asarray(polygon, dtype=np.float64)[:, :2] for polygon in mirror.polygons]) \
        if mirror.polygons else np.zeros((1, 2))
    low, high = corners.min(axis=0), corners.max(axis=0)
    middle, half = 0.5 * (low + high), np.maximum(0.5 * (high - low), 1e-6)
    first, second = _basis(mirror.normal)
    relative = np.asarray(ring_inliers, dtype=np.float64).reshape(-1, 3) - mirror.center
    local = np.column_stack((relative @ first, relative @ second)) - middle
    scaled = local / half
    horizontal = np.abs(scaled[:, 0]) >= np.abs(scaled[:, 1])
    # in-plane axes are arbitrary: "left/right" = first axis, "below/above" = second axis
    sides = {"first_neg": horizontal & (scaled[:, 0] < 0), "first_pos": horizontal & (scaled[:, 0] >= 0),
             "second_neg": ~horizontal & (scaled[:, 1] < 0), "second_pos": ~horizontal & (scaled[:, 1] >= 0)}
    minimum = int(settings.get("host_side_min_points", 10))
    host_sides = int(sum(int(mask.sum()) >= minimum for mask in sides.values()))
    flags = []
    if max_area > 0 and area_m2 > max_area:
        flags.append("area_gt_max")
    if required_sides > 0 and host_sides < required_sides:
        flags.append("host_sides_lt_required")
    return {"area_m2": round(area_m2, 4), "host_sides": host_sides,
            "host_side_points": {name: int(mask.sum()) for name, mask in sides.items()}, "flags": flags,
            "action": str(settings.get("sanity_action", "report"))}


def plane_depth_map(view: View, shape: tuple[int, int], mirror: Mirror) -> np.ndarray:
    """Depth of a confirmed mirror plane in one geometric-depth-map frame."""
    height, width = shape
    y, x = np.mgrid[:height, :width]
    u = (x + 0.5) * view.width / width
    v = (y + 0.5) * view.height / height
    directions = np.stack(((u - view.cx) / view.fx, (v - view.cy) / view.fy, np.ones_like(u)), axis=-1) @ view.rotation
    denominator = directions @ mirror.normal
    return (-(view.center @ mirror.normal + mirror.offset) / denominator).astype(np.float32)


def _inside_polygons(points: np.ndarray, mirror: Mirror) -> np.ndarray:
    first, second = _basis(mirror.normal)
    relative = points - mirror.center
    x, y = relative @ first, relative @ second
    inside = np.zeros(len(points), dtype=bool)
    for polygon in mirror.polygons:
        crossing = np.zeros(len(points), dtype=bool)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            crossing ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
        inside |= crossing
    return inside


def _inside_polygons_torch(points, mirror: Mirror):
    import torch

    first, second = _basis(mirror.normal)
    first = torch.as_tensor(first, dtype=points.dtype, device=points.device)
    second = torch.as_tensor(second, dtype=points.dtype, device=points.device)
    centre = torch.as_tensor(mirror.center, dtype=points.dtype, device=points.device)
    relative = points - centre
    x, y = relative @ first, relative @ second
    inside = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    polygons = [np.asarray(polygon, dtype=np.float64) for polygon in mirror.polygons if len(polygon)]
    if not len(points) or not polygons:
        return inside
    # All edges at once: one GPU call per edge took 1.7 h of a 1.8 h fusion (mirrors with 700 edges, 2026-12-26).
    # Shorter polygons repeat their last corner; such an edge has no length and is never crossed.
    longest = max(len(polygon) for polygon in polygons)
    a = np.stack([np.pad(polygon, ((0, longest - len(polygon)), (0, 0)), mode="edge") for polygon in polygons])
    b = np.roll(a, -1, axis=1)
    a, b = (torch.as_tensor(value, dtype=points.dtype, device=points.device) for value in (a, b))
    low, high = a.amin(dim=(0, 1)) - 1e-3, a.amax(dim=(0, 1)) + 1e-3
    near = torch.nonzero((x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1]), as_tuple=False).squeeze(1)
    slope = b[..., 1] - a[..., 1] + 1e-12
    step = max(1, 40_000_000 // slope.numel())
    for start in range(0, len(near), step):
        part = near[start:start + step]
        px, py = x[part, None, None], y[part, None, None]
        crossed = ((a[..., 1] > py) != (b[..., 1] > py)) & (px < (b[..., 0] - a[..., 0]) * (py - a[..., 1]) / slope + a[..., 0])
        inside[part] = (crossed.sum(dim=2) % 2 == 1).any(dim=1)
    return inside


def behind_margin(mirror: Mirror, settings: dict[str, Any], margin_abs: float) -> float:
    """Absolute removal margin behind ``mirror``: max(min_behind, visibility margin) in project units.

    ``min_behind`` comes from the mirror (set at detection) or from ``phantom_min_behind_m`` in ``settings``;
    with both 0 (default) this is the visibility margin, i.e. the previous behaviour.
    """
    from_settings = float(settings.get("phantom_min_behind_m", 0.0) or 0.0) * float(settings.get("units_per_metre", 1.0))
    return max(float(margin_abs), float(getattr(mirror, "min_behind", 0.0) or 0.0), from_settings)


def behind_mirror_cone(points: np.ndarray, view: View, mirrors: list[Mirror], settings: dict[str, Any]) -> np.ndarray:
    """Return points beyond a mirror plane whose ray from ``view`` crosses its polygon."""
    points = np.asarray(points, dtype=np.float64)
    result = np.zeros(len(points), dtype=bool)
    margin = float(settings.get("visibility_margin_m", 0.03)) * float(settings.get("units_per_metre", 1.0))
    margin_rel = float(settings.get("visibility_margin_rel", 0.01))
    for mirror in mirrors:
        ray = points - view.center
        distance = np.linalg.norm(ray, axis=1)
        behind = points @ mirror.normal + mirror.offset < -(behind_margin(mirror, settings, margin) + margin_rel * distance)
        denominator = ray @ mirror.normal
        fraction = -(view.center @ mirror.normal + mirror.offset) / np.where(np.abs(denominator) > 1e-12, denominator, np.inf)
        crossing = behind & (fraction > 0) & (fraction < 1)
        if np.any(crossing):
            intersections = view.center + ray[crossing] * fraction[crossing, None]
            result[np.flatnonzero(crossing)[_inside_polygons(intersections, mirror)]] = True
    return result


def _dilated_mask(mask: np.ndarray | None, shape: tuple[int, int], radius: int) -> np.ndarray | None:
    if mask is None:
        return None
    resized = _resized(mask, shape)
    if radius <= 0:
        return resized
    return cv2.dilate(resized.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0


def mirror_mask_reader(masks_dir: Path | str | None, dilate_px: int, mirrors: list[Mirror] | None = None,
                       settings: dict[str, Any] | None = None) -> Callable[..., np.ndarray | None]:
    """name -> dilated SAM mirror mask at a depth-map shape, or None (no mask file / empty mask).

    With ``settings["polygon_mask_all_views"]`` and confirmed ``mirrors`` the projection of every mirror
    polygon (``polygon_view_mask``) is ORed in; the reader then takes the view's depth map as an optional
    third argument (``read.accepts_depth``) so that surfaces in front of the mirror are not masked.
    """
    use_polygons = bool(mirrors) and bool((settings or {}).get("polygon_mask_all_views", False))

    def read(view: View, shape: tuple[int, int], depth: np.ndarray | None = None) -> np.ndarray | None:
        mask = _dilated_mask(read_mirror_mask(masks_dir, view.name), shape, int(dilate_px))
        if use_polygons:
            polygon, _ = polygon_view_mask(view, shape, mirrors, depth, settings)
            if polygon is not None:
                mask = polygon if mask is None else (mask | polygon)
        return mask if mask is not None and mask.any() else None
    read.accepts_depth = use_polygons
    return read


def _clip_near(local: np.ndarray, near: float) -> np.ndarray:
    """Clip a camera-frame polygon against the plane z = ``near`` (Sutherland-Hodgman)."""
    clipped = []
    for index in range(len(local)):
        first, second = local[index], local[(index + 1) % len(local)]
        first_in, second_in = first[2] >= near, second[2] >= near
        if first_in:
            clipped.append(first)
        if first_in != second_in:
            fraction = (near - first[2]) / (second[2] - first[2])
            clipped.append(first + fraction * (second - first))
    return np.asarray(clipped, dtype=np.float64).reshape(-1, 3)


def mirror_polygon_mask(view: View, shape: tuple[int, int], mirror: Mirror, depth: np.ndarray | None = None,
                        settings: dict[str, Any] | None = None) -> np.ndarray | None:
    """Pixels (at ``shape``) where ``view`` looks at the confirmed mirror polygon, or None.

    The polygon is dilated like the SAM masks (``mirror.dilate_px``).  With ``depth`` (the view's geometric
    depth map, 0 = invalid) pixels whose measured surface lies clearly in front of the mirror plane are left
    out: an object in front of the mirror is not part of it.  Cameras behind the mirror wall get None.
    """
    settings = settings or {}
    if float(mirror.normal @ view.center + mirror.offset) <= 0:
        return None
    height, width = shape
    first, second = _basis(mirror.normal)
    raster = np.zeros((height, width), dtype=np.uint8)
    unit = float(settings.get("units_per_metre", 1.0))
    for polygon in mirror.polygons:
        planar = np.asarray(polygon, dtype=np.float64)
        if planar.ndim != 2 or len(planar) < 3 or not np.isfinite(planar[:, :2]).all():
            continue
        world = mirror.center + planar[:, :1] * first + planar[:, 1:2] * second
        local = _clip_near(world @ view.rotation.T + view.translation, 0.05 * unit)
        if len(local) < 3:
            continue
        x = (view.fx * local[:, 0] / local[:, 2] + view.cx) * width / view.width - 0.5
        y = (view.fy * local[:, 1] / local[:, 2] + view.cy) * height / view.height - 0.5
        corners = np.clip(np.column_stack((x, y)), -1.0e5, 1.0e5)
        cv2.fillPoly(raster, [np.round(corners * 16.0).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    if not raster.any():
        return None
    radius = int(getattr(mirror, "dilate_px", 0))
    if radius > 0:
        raster = cv2.dilate(raster, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    mask = raster > 0
    if depth is not None:
        measured = _resized_depth(np.asarray(depth, dtype=np.float32), shape)
        plane = plane_depth_map(view, shape, mirror)
        margin = float(settings.get("polygon_occlusion_margin_m", 0.05)) * unit \
            + float(settings.get("visibility_margin_rel", 0.01)) * np.where(plane > 0, plane, 0.0)
        mask &= ~((measured > 0) & (plane > 0) & (measured < plane - margin))
    return mask if mask.any() else None


def _resized_depth(depth: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if depth.shape[:2] == tuple(shape):
        return depth
    return cv2.resize(depth, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def polygon_view_mask(view: View, shape: tuple[int, int], mirrors: list[Mirror] | None, depth: np.ndarray | None = None,
                      settings: dict[str, Any] | None = None) -> tuple[np.ndarray | None, Mirror | None]:
    """Union of ``mirror_polygon_mask`` over all mirrors and the mirror covering most pixels (for fill_plane)."""
    combined = None
    best, best_pixels = None, 0
    for mirror in mirrors or []:
        mask = mirror_polygon_mask(view, shape, mirror, depth, settings)
        if mask is None:
            continue
        pixels = int(mask.sum())
        if pixels > best_pixels:
            best, best_pixels = mirror, pixels
        combined = mask if combined is None else (combined | mask)
    return combined, best


def mirror_band_mask(points: np.ndarray, mirrors: list[Mirror] | None, settings: dict[str, Any]) -> np.ndarray:
    """Points inside a mirror polygon prism from ``protect_band_m`` behind to ``protect_front_m`` in front of the plane.

    All False when ``protect_band_m`` is 0 (default) or there are no mirrors.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    result = np.zeros(len(points), dtype=bool)
    band = float(settings.get("protect_band_m", 0.0) or 0.0)
    if band <= 0 or not mirrors or not len(points):
        return result
    unit = float(settings.get("units_per_metre", 1.0))
    behind, front = band * unit, float(settings.get("protect_front_m", 0.05)) * unit
    for mirror in mirrors:
        distance = points @ mirror.normal + mirror.offset
        near = np.flatnonzero((distance >= -behind) & (distance <= front))
        if len(near):
            result[near[_inside_polygons(points[near], mirror)]] = True
    return result


PROTECT_SNAP_MODES = ("off", "keep", "plane")


def protect_snap_mode(settings: dict[str, Any]) -> str:
    """``protect_snap`` of the mirror settings ("off" | "keep" | "plane"); raises for other values."""
    mode = str(settings.get("protect_snap", "off") or "off").lower()
    if mode in ("false", "none", "0"):
        mode = "off"
    if mode not in PROTECT_SNAP_MODES:
        raise ValueError(f"mirror_filter.protect_snap must be one of {PROTECT_SNAP_MODES}, not {mode!r}")
    return mode


def mirror_band_index(points: np.ndarray, mirrors: list[Mirror] | None, settings: dict[str, Any]) -> np.ndarray:
    """Per point the index of the mirror whose protection prism holds it (the nearest plane wins), else -1.

    Same prism as ``mirror_band_mask`` (``protect_band_m`` behind to ``protect_front_m`` in front, inside the
    polygon); all -1 when ``protect_band_m`` is 0 or there are no mirrors.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    index = np.full(len(points), -1, dtype=np.int64)
    band = float(settings.get("protect_band_m", 0.0) or 0.0)
    if band <= 0 or not mirrors or not len(points):
        return index
    unit = float(settings.get("units_per_metre", 1.0))
    behind, front = band * unit, float(settings.get("protect_front_m", 0.05)) * unit
    best = np.full(len(points), np.inf)
    for number, mirror in enumerate(mirrors):
        distance = points @ mirror.normal + mirror.offset
        near = np.flatnonzero((distance >= -behind) & (distance <= front) & (np.abs(distance) < best))
        if not len(near):
            continue
        near = near[_inside_polygons(points[near], mirror)]
        index[near] = number
        best[near] = np.abs(distance[near])
    return index


def project_onto_mirrors(points: np.ndarray, mirrors: list[Mirror], index: np.ndarray) -> np.ndarray:
    """``points`` with every row of ``index >= 0`` moved onto the plane of ``mirrors[index]`` (others unchanged)."""
    out = np.array(points, dtype=np.float64, copy=True).reshape(-1, 3)
    index = np.asarray(index, dtype=np.int64)
    for number, mirror in enumerate(mirrors):
        rows = np.flatnonzero(index == number)
        if len(rows):
            normal = np.asarray(mirror.normal, dtype=np.float64)
            out[rows] -= (out[rows] @ normal + float(mirror.offset))[:, None] * normal[None, :]
    return out


def _prior_valid_mask_torch(depth, tolerance: float):
    """Return valid, non-edge pixels for an aligned Depth-Anything prior."""
    import torch

    valid = depth > 0
    safe = depth.clamp(min=1e-6)
    right = (depth[:, 1:] - depth[:, :-1]).abs() / safe[:, :-1]
    down = (depth[1:, :] - depth[:-1, :]).abs() / safe[:-1, :]
    valid[:, :-1] &= right <= tolerance
    valid[:, 1:] &= right <= tolerance
    valid[:-1, :] &= down <= tolerance
    valid[1:, :] &= down <= tolerance
    return valid


def _prior_trust_torch(prior, prior_ok, depth, depth_ok, settings: dict[str, Any]):
    """Return (trusted, both, agree): pixels where COLMAP validates the prior locally."""
    import torch
    import torch.nn.functional as functional

    both = prior_ok & depth_ok
    agree = both & ((prior - depth).abs() <= float(settings["prior_tolerance"]) * depth)
    window = max(9, int(float(settings["prior_trust_window_frac"]) * min(prior.shape)) | 1)
    height, width = prior.shape

    def window_sum(mask):  # from a summed-area table: the cost does not grow with the window
        table = functional.pad(mask.to(torch.int32).cumsum(0).cumsum(1), (1, 0, 1, 0))
        rows, cols = (torch.arange(size, device=mask.device) for size in (height, width))
        top, bottom = (rows - window // 2).clamp(min=0), (rows + window // 2 + 1).clamp(max=height)
        left, right = (cols - window // 2).clamp(min=0), (cols + window // 2 + 1).clamp(max=width)
        band = table[bottom] - table[top]
        return band[:, right] - band[:, left]

    valid_count, agree_count = window_sum(both), window_sum(agree)
    area = window_sum(torch.ones_like(both))
    # Median residual <= tolerance means at least half of the valid pixels agree.
    trusted = prior_ok & (valid_count >= float(settings["prior_trust_min_valid"]) * area) & (2 * agree_count >= valid_count)
    return trusted, both, agree


def phantom_mask(points: np.ndarray, mirrors: list[Mirror], views: list[View], stereo_dir: Path,
                 settings: dict[str, Any], chunk: int = 500_000, masks_dir: Path | str | None = None,
                 progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Return reflected points that lack sufficient direct, unoccluded observations."""
    settings = {**DEFAULTS, **(settings or {})}
    import torch
    from samcloud.colmap.depth_edges import geometric_valid_mask_torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    removed = np.zeros(len(points), dtype=bool)
    margin_abs = float(settings.get("visibility_margin_m", 0.03)) * float(settings.get("units_per_metre", 1.0))
    margin_rel = float(settings.get("visibility_margin_rel", 0.01))
    max_depth = float(settings.get("max_geometric_depth", np.inf))
    masks_dir = Path(masks_dir) if masks_dir is not None else Path(stereo_dir).parent / "sam_mirror"
    candidate_masks: list[np.ndarray] = []
    for mirror in mirrors:
        centres = np.stack([view.center for view in mirror.views])
        camera_distance = np.median(np.linalg.norm(points[:, None, :] - centres[None, :, :], axis=2), axis=1)
        behind = points @ mirror.normal + mirror.offset < -(behind_margin(mirror, settings, margin_abs)
                                                            + margin_rel * camera_distance)
        candidate_masks.append(behind)
    if not any(mask.any() for mask in candidate_masks):
        return removed
    candidate_matrix = np.column_stack(candidate_masks)
    candidate_rows = np.flatnonzero(candidate_matrix.any(axis=1))
    candidate_flags = torch.as_tensor(candidate_matrix[candidate_rows], dtype=torch.bool, device=device)
    candidate_points = torch.as_tensor(points[candidate_rows], dtype=torch.float32, device=device)
    through_counts = torch.zeros((len(candidate_rows), len(mirrors)), dtype=torch.int16, device=device)
    prior_through_counts = torch.zeros_like(through_counts)
    polygon_counts = torch.zeros_like(through_counts)
    direct_counts = torch.zeros_like(through_counts)
    blocked_counts = torch.zeros_like(through_counts)
    confirm_counts = torch.zeros_like(through_counts)
    free_counts = torch.zeros_like(through_counts)
    # Cull the point cloud by conservative spatial cells before projecting.  This keeps the
    # exact point test below, but avoids scanning every behind-plane point for every cubemap face.
    cell_size = max(0.10, 0.25 * float(settings.get("units_per_metre", 1.0)))
    cell_origin = points[candidate_rows].min(axis=0)
    cell_index = np.floor((points[candidate_rows] - cell_origin) / cell_size).astype(np.int32)
    cell_dims = cell_index.max(axis=0).astype(np.int64) + 1
    cell_flat, inverse = np.unique(np.ravel_multi_index(cell_index.T, cell_dims), return_inverse=True)
    cell_keys = np.column_stack(np.unravel_index(cell_flat, cell_dims))
    point_cells = torch.as_tensor(inverse, dtype=torch.int64, device=device)
    cell_centres = torch.as_tensor(cell_origin + (cell_keys.astype(np.float64) + 0.5) * cell_size,
                                   dtype=torch.float32, device=device)
    cell_radius = float(np.sqrt(3.0) * cell_size * 0.5)
    depth_maps_read = 0
    prior_maps_read = 0
    prior_pairs = {"in": [0, 0], "out": [0, 0]}
    prior_untrusted_views = 0
    for number, view in enumerate(views, start=1):
        if progress is not None:
            progress(number, len(views))
        rotation = torch.as_tensor(view.rotation, dtype=torch.float32, device=device)
        translation = torch.as_tensor(view.translation, dtype=torch.float32, device=device)
        camera = torch.as_tensor(view.center, dtype=torch.float32, device=device)
        camera_front = torch.as_tensor([float(mirror.normal @ view.center + mirror.offset) > margin_abs for mirror in mirrors],
                                       dtype=torch.bool, device=device)
        cell_local = cell_centres @ rotation.T + translation
        cell_z = cell_local[:, 2]
        x_slope = max(view.cx, view.width - view.cx) / view.fx
        y_slope = max(view.cy, view.height - view.cy) / view.fy
        cell_visible = (cell_z + cell_radius > 0.1) & \
                       (cell_local[:, 0].abs() <= x_slope * (cell_z + cell_radius) + cell_radius) & \
                       (cell_local[:, 1].abs() <= y_slope * (cell_z + cell_radius) + cell_radius)
        selected_indices = torch.nonzero(cell_visible[point_cells], as_tuple=False).squeeze(1)
        if not len(selected_indices):
            continue
        depth_loaded = False
        depth = None
        depth_ok = None
        prior = None
        prior_ok = None
        prior_trust = None
        shape: tuple[int, int] = (view.height, view.width)
        mask_t = None
        path = Path(stereo_dir) / "depth_maps" / f"{view.name}.geometric.bin"
        for start in range(0, len(selected_indices), chunk):
            local_indices = selected_indices[start:start + chunk]
            part = candidate_points[local_indices]
            local = part @ rotation.T + translation
            z = local[:, 2]
            u_frame = view.fx * local[:, 0] / z + view.cx
            v_frame = view.fy * local[:, 1] / z + view.cy
            in_frame = (z > 0.1) & (u_frame >= 0) & (u_frame < view.width) & (v_frame >= 0) & (v_frame < view.height)
            eligible = candidate_flags[local_indices]
            in_frame &= eligible.any(dim=1)
            if not bool(in_frame.any()):
                continue
            if not depth_loaded:
                if path.is_file():
                    depth = torch.as_tensor(read_colmap_array(path), dtype=torch.float32, device=device)
                    depth = torch.where(depth <= max_depth, depth, torch.zeros_like(depth))
                    depth_ok = geometric_valid_mask_torch(depth, view, settings) & (depth <= max_depth)
                    depth_maps_read += 1
                    shape = tuple(depth.shape)
                prior_path = Path(stereo_dir).parent / "depth_prior" / f"{view.name}.npy"
                if prior_path.is_file():
                    prior_array = np.load(prior_path).astype(np.float32, copy=False)
                    if prior_array.shape != shape:
                        prior_array = cv2.resize(prior_array, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
                    prior = torch.as_tensor(prior_array, dtype=torch.float32, device=device)
                    prior_ok = _prior_valid_mask_torch(prior, float(settings["prior_edge_tolerance"]))
                    prior_maps_read += 1
                mirror_mask = _dilated_mask(read_mirror_mask(masks_dir, view.name), shape, int(settings["mirror_dilate_px"]))
                mask_t = torch.as_tensor(mirror_mask, dtype=torch.bool, device=device) if mirror_mask is not None else None
                if prior is not None and depth is not None:
                    prior_trust, both, agree = _prior_trust_torch(prior, prior_ok, depth, depth_ok, settings)
                    regions = {"out": torch.ones_like(both) if mask_t is None else ~mask_t}
                    if mask_t is not None:
                        regions["in"] = mask_t
                    for key, region in regions.items():
                        prior_pairs[key][0] += int((both & region).sum().item())
                        prior_pairs[key][1] += int((agree & region).sum().item())
                    if int(both.sum().item()) and int(agree.sum().item()) < 0.5 * int(both.sum().item()):
                        prior_untrusted_views += 1
                depth_loaded = True
            positions = torch.nonzero(in_frame, as_tuple=False).squeeze(1)
            visible_local = local[positions]
            visible_flags = eligible[positions]
            height, width = shape
            u = ((view.fx * visible_local[:, 0] / visible_local[:, 2] + view.cx) * width / view.width).long().clamp(0, width - 1)
            v = ((view.fy * visible_local[:, 1] / visible_local[:, 2] + view.cy) * height / view.height).long().clamp(0, height - 1)
            ray = part[positions] - camera
            crossings = []
            plane_crossed = []
            for mirror_index, mirror in enumerate(mirrors):
                normal = torch.as_tensor(mirror.normal, dtype=torch.float32, device=device)
                fraction = -(camera @ normal + float(mirror.offset)) / (ray @ normal)
                crossed = (fraction > 0) & (fraction < 1)
                # The ray passes through this mirror's wall plane, so the view looks through that wall.
                plane_crossed.append(crossed & visible_flags[:, mirror_index])
                rows = torch.nonzero(crossed, as_tuple=False).squeeze(1)
                crossed[rows] = _inside_polygons_torch(camera + ray[rows] * fraction[rows, None], mirror)
                crossings.append(crossed)
            through_wall = torch.stack(plane_crossed).any(dim=0)
            inside_mask = mask_t[v, u] if mask_t is not None else torch.zeros(len(positions), dtype=torch.bool, device=device)
            target_rows = local_indices[positions]
            measured = depth[v, u] if depth is not None else torch.zeros(len(positions), dtype=torch.float32, device=device)
            valid_depth = depth_ok[v, u] if depth_ok is not None else torch.zeros(len(positions), dtype=torch.bool, device=device)
            tolerance = margin_abs + margin_rel * visible_local[:, 2]
            prior_match = torch.zeros(len(positions), dtype=torch.bool, device=device)
            prior_open = torch.zeros(len(positions), dtype=torch.bool, device=device)
            prior_confirm = torch.zeros(len(positions), dtype=torch.bool, device=device)
            if prior is not None and prior_ok is not None:
                prior_depth = prior[v, u]
                prior_match = ~valid_depth & prior_ok[v, u] & ((prior_depth - visible_local[:, 2]).abs()
                                                               <= float(settings["prior_tolerance"]) * visible_local[:, 2])
                # Where COLMAP has no depth (textureless ceilings) the prior still shows whether the
                # point is occluded: it is open to this view when the prior is not closer than the point.
                # The prior is only believed where COLMAP validates it locally, or where the ray stays on
                # the point's side of every mirror wall (a wrong prior cannot hide a wall in between).
                open_prior = ~valid_depth & prior_ok[v, u] & (prior_depth >= visible_local[:, 2] * (1.0 - float(settings["prior_tolerance"])))
                trusted = prior_trust[v, u] if prior_trust is not None else torch.zeros_like(open_prior)
                prior_open = open_prior & (trusted | ~through_wall)
                prior_confirm = prior_match & (trusted | ~through_wall)
            for mirror_index, crossed in enumerate(crossings):
                through_colmap = valid_depth & ((measured - visible_local[:, 2]).abs() <= tolerance)
                through = visible_flags[:, mirror_index] & camera_front[mirror_index] & crossed & (through_colmap | prior_match)
                through_counts[target_rows[through], mirror_index] += 1
                polygon_through = visible_flags[:, mirror_index] & camera_front[mirror_index] & crossed
                polygon_counts[target_rows[polygon_through], mirror_index] += 1
                through_prior = visible_flags[:, mirror_index] & camera_front[mirror_index] & crossed & prior_match
                prior_through_counts[target_rows[through_prior], mirror_index] += 1
            open_view = (valid_depth & (measured >= visible_local[:, 2] - tolerance)) | prior_open
            # A view that does not look through a mirror polygon but measures a surface clearly in
            # front of the point (COLMAP, or the prior) proves the point hidden from that view.
            closed_view = (valid_depth & (measured < visible_local[:, 2] - tolerance))
            if prior is not None and prior_ok is not None:
                closed_view = closed_view | (~valid_depth & prior_ok[v, u]
                                             & (prior[v, u] < visible_local[:, 2] * (1.0 - float(settings["prior_tolerance"]))))
            plain_view = ~torch.stack(crossings).any(dim=0) & ~inside_mask
            direct = plain_view & open_view
            blocked = plain_view & closed_view
            # A plain view that measures the point (COLMAP, or a believable prior) confirms it; one whose COLMAP depth lies
            # clearly beyond the point looks straight through it (free space).  ``direct`` above also counts the latter.
            confirmed = plain_view & ((valid_depth & ((measured - visible_local[:, 2]).abs() <= tolerance)) | prior_confirm)
            free = plain_view & valid_depth & (measured > visible_local[:, 2] + tolerance)
            for mirror_index in range(len(mirrors)):
                if bool(confirmed.any()):
                    confirm_counts[target_rows[confirmed & visible_flags[:, mirror_index]], mirror_index] += 1
                if bool(free.any()):
                    free_counts[target_rows[free & visible_flags[:, mirror_index]], mirror_index] += 1
                if bool(direct.any()):
                    kept = direct & visible_flags[:, mirror_index]
                    direct_counts[target_rows[kept], mirror_index] += 1
                if bool(blocked.any()):
                    hidden = blocked & visible_flags[:, mirror_index]
                    blocked_counts[target_rows[hidden], mirror_index] += 1
    for mirror_index, mirror in enumerate(mirrors):
        rows = candidate_masks[mirror_index][candidate_rows]
        through = through_counts[:, mirror_index][rows]
        prior_through = prior_through_counts[:, mirror_index][rows]
        direct = direct_counts[:, mirror_index][rows]
        polygon = polygon_counts[:, mirror_index][rows]
        blocked = blocked_counts[:, mirror_index][rows]
        enough_through = through >= 2
        depth_rule = enough_through & (through.float() >= float(settings["through_share"]) * (through + direct).float())
        # A reflection is seen through the mirror polygon but never directly: every other view that
        # could see the point is blocked by the wall in front of it (at least two such views).
        occluded_rule = (polygon >= 2) & (direct == 0) & (blocked >= 2)
        confirm = confirm_counts[:, mirror_index][rows]
        free = free_counts[:, mirror_index][rows]
        free_views = int(settings["free_space_views"])
        # A reflection inside a scanned room behind the mirror wall: seen in the mirror at its depth, never measured by a
        # plain view, and plain views look straight through it.
        free_rule = (enough_through & (confirm == 0) & (free >= free_views)) if free_views > 0 else torch.zeros_like(enough_through)
        rejected = depth_rule | occluded_rule | free_rule
        removed[candidate_rows[rows]] |= rejected.cpu().numpy()
        mirror.filter_stats = {
            "through_points": int((through > 0).sum().item()),
            "prior_through": int((prior_through > 0).sum().item()),
            "removed": int(rejected.sum().item()),
            "direct_kept": int((enough_through & ~rejected & (direct > 0)).sum().item()),
            "free_space_removed": int((free_rule & ~(depth_rule | occluded_rule)).sum().item()),
            "depth_maps_read": depth_maps_read,
            "prior_maps_read": prior_maps_read,
            "prior_disagree_share_out_mask": 1.0 - prior_pairs["out"][1] / max(1, prior_pairs["out"][0]),
            "prior_disagree_share_in_mask": 1.0 - prior_pairs["in"][1] / max(1, prior_pairs["in"][0]),
            "prior_untrusted_views": prior_untrusted_views,
        }
    return removed


def mirror_report(mirrors: list[Mirror], removed: np.ndarray, *, frame_polygons: bool = False) -> dict[str, Any]:
    return {
        "mirrors": [{"normal": [float(value) for value in mirror.normal], "centre": [float(value) for value in mirror.center],
                     "area": mirror.area, "baseline_m": mirror.baseline_m, "views": [view.name for view in mirror.views],
                     "through_points": int(mirror.filter_stats.get("through_points", 0)),
                     "prior_through": int(mirror.filter_stats.get("prior_through", 0)),
                     "removed": int(mirror.filter_stats.get("removed", 0)),
                     "direct_kept": int(mirror.filter_stats.get("direct_kept", 0)),
                     "free_space_removed": int(mirror.filter_stats.get("free_space_removed", 0)),
                     **({"sanity": mirror.sanity} if getattr(mirror, "sanity", None) else {}),
                     **({"frame_polygons": [np.asarray(world, dtype=np.float64).tolist()
                                            for world in _polygons_world(mirror)]} if frame_polygons else {})}
                    for mirror in mirrors],
        "mirror_points_removed": int(removed.sum()),
        "mirror_depth_maps_read": max((int(mirror.filter_stats.get("depth_maps_read", 0)) for mirror in mirrors), default=0),
        "mirror_prior_maps_read": max((int(mirror.filter_stats.get("prior_maps_read", 0)) for mirror in mirrors), default=0),
        **({"mirrors_dropped": list(mirrors.dropped)} if getattr(mirrors, "dropped", None) else {}),
    }
