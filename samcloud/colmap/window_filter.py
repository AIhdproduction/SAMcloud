# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Remove points seen through windows to the outside (indoor, post-step after classification).

Points of the outside scenery and reflections that the cameras see THROUGH a window float outside the building.
Like the mirror filter, the decision is made per camera position: window planes come from the window-class points
of the classified cloud (RANSAC, vertical planes only); on each plane the window points are rastered, gaps are
closed, holes filled and every component becomes its convex hull (a frame ring becomes a closed pane), dilated a
little: that is the opening. A camera observes a point when its stereo depth map agrees with the point. For every
observer the ray camera -> point is intersected with the window planes; the point is seen through a window when
the ray crosses a plane inside its opening and the point lies more than ``margin_m`` behind that plane (side away
from the camera). The window surface and frame within the margin are never touched.

A point is removed when at least ``through_share`` of its observers see it through a window. Points that many
cameras see directly stay (a room behind an interior glass partition that was also visited). Guard: points inside
the floor/ceiling footprint of the building are never removed, so rooms that are seen only through interior glass
survive too. Points without any depth-confirmed observer are never judged.

Configuration: section ``window_filter`` of ``config/class_profiles.yml`` (on by default). The pipeline runs it at
the end of step 6 after the indoor cleanup (it needs the dense workspace: ``sparse/`` and
``stereo/depth_maps/*.geometric.bin``). Standalone on finished products with a processing cache::

    python -m samcloud.colmap.window_filter --cloud <project>/products/classified/classified.ply \
        --project <project> --out-dir <dir> [--config class_profiles.yml] [--mode audit]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from samcloud.colmap.plane_fill import View, read_colmap_array

SECTION = "window_filter"
REPORT_NAME = "window_filter.json"
WINDOW_EVIDENCE_NAME = "window_evidence.json"

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "mode": "apply",                  # apply | audit (audit: report only, files untouched)
    "window_classes": ["window"],
    "guard_classes": ["floor", "ceiling"],
    "margin_m": 0.15,                 # keep the window surface / frame: only points farther behind the plane go
    # A window often yields several parallel window planes (inner frame, outer pane, external blind 10-25 cm further out).
    # Planes within this offset of each other (normals within 5 deg, overlapping opening rasters) form one opening group and
    # margin_m is measured from the plane of the group farthest from the observing camera: the outer glazing layer and the
    # blind stay, only points beyond it go.  0 = off (every plane on its own, old behaviour).
    "reveal_merge_m": 0.0,
    "through_share": 0.8,             # share of the depth-confirmed observers that see the point through a window
    # window planes (RANSAC on window-class points)
    "plane_tolerance_m": 0.05,
    "min_plane_points": 120,
    "max_planes": 60,
    "ransac_iterations": 400,
    "ransac_sample": 20000,
    "max_normal_z": 0.35,             # (near) vertical windows only; horizontal 'window' points are label noise
    # A window sits in the building envelope: a plane whose window points lie mostly farther than this outside the floor/ceiling
    # footprint is no opening but a sheet of outside or mirrored points labelled window (a reflection of an inner wall in the
    # glass); it is dropped, so its points are judged like any other point.  Needs the guard classes; 0 = off.
    "opening_max_outside_m": 0.6,
    # A point farther than opening_max_outside_m outside the floor/ceiling footprint that only cameras INSIDE the footprint observe
    # was seen through glass (a window, a glazed door, or as a reflection in the glass) whatever the opening rasters cover: it is
    # removed too.  Points that a camera outside observes stay (an outdoor capture).  Needs the guard classes; false = off.
    "remove_outside_envelope": False,
    "seed": 0,
    # opening raster on each plane
    "cell_m": 0.04,
    "close_m": 0.30,                  # transparent glass has no points: close the gaps between frame points
    "dilate_m": 0.08,
    "min_component_cells": 60,
    "hull_fill": True,                # a window is convex: a frame ring becomes a closed pane
    "hull_min_fill": 0.15,
    # observers
    "observer_abs_m": 0.10,           # |point depth - stereo depth| <= abs + rel * depth
    "observer_rel": 0.03,
    "near_m": 0.2,
    "camera_plane_min_m": 0.02,       # cameras closer to a window plane do not judge it
    # footprint guard (floor + ceiling points, 2D)
    "guard": True,
    "guard_cell_m": 0.05,
    "guard_close_m": 0.8,
    "guard_dilate_m": 0.10,
}
_BOOL_KEYS = {"enabled", "hull_fill", "guard", "remove_outside_envelope"}
_INT_KEYS = {"min_plane_points", "max_planes", "ransac_iterations", "ransac_sample", "seed", "min_component_cells"}
_LIST_KEYS = {"window_classes", "guard_classes"}
_METRE_KEYS = {"margin_m", "plane_tolerance_m", "cell_m", "close_m", "dilate_m", "observer_abs_m", "near_m",
               "camera_plane_min_m", "guard_cell_m", "guard_close_m", "guard_dilate_m", "opening_max_outside_m",
               "reveal_merge_m"}
REVEAL_MERGE_ANGLE_DEG = 5.0      # parallel window planes of one opening group
REVEAL_MERGE_MIN_OVERLAP = 0.25   # share of the smaller opening raster that lies inside the other one


class WindowFilterError(ValueError):
    """Invalid window filter configuration."""


# --------------------------------------------------------------------------- configuration


def parse_settings(section: dict[str, Any] | None) -> dict[str, Any]:
    """Validated settings (defaults for missing keys; unknown keys raise)."""
    settings = copy.deepcopy(DEFAULTS)
    if section is None:
        return settings
    if not isinstance(section, dict):
        raise WindowFilterError(f"{SECTION} must be a mapping")
    unknown = sorted(set(section) - set(DEFAULTS))
    if unknown:
        raise WindowFilterError(f"{SECTION}: unknown key(s) {', '.join(unknown)}")
    for key, value in section.items():
        if key in _BOOL_KEYS:
            if not isinstance(value, bool):
                raise WindowFilterError(f"{SECTION}.{key} must be true or false")
            settings[key] = value
        elif key in _LIST_KEYS:
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise WindowFilterError(f"{SECTION}.{key} must be a list of class names")
            settings[key] = [item.strip().lower() for item in value]
        elif key == "mode":
            if value not in ("apply", "audit"):
                raise WindowFilterError(f"{SECTION}.mode must be 'apply' or 'audit'")
            settings[key] = value
        elif key in _INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise WindowFilterError(f"{SECTION}.{key} must be a non-negative integer")
            settings[key] = int(value)
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise WindowFilterError(f"{SECTION}.{key} must be a non-negative number")
            settings[key] = float(value)
    if not 0.0 < settings["through_share"] <= 1.0:
        raise WindowFilterError(f"{SECTION}.through_share must be in (0, 1]")
    if settings["cell_m"] <= 0 or settings["guard_cell_m"] <= 0:
        raise WindowFilterError(f"{SECTION}: cell sizes must be positive")
    return settings


def load_settings(path: Path | str | None = None) -> dict[str, Any]:
    """The ``window_filter`` section of ``path`` (default: ``config/class_profiles.yml`` plus the optional
    ``SAMCLOUD_CONFIG_OVERLAY`` overlay). A missing file or section yields the (disabled) defaults."""
    import yaml

    if path is None:
        from samcloud.core.configuration import apply_config_overlay
        from samcloud.engine.profiles.schema import DEFAULT_PROFILES_PATH

        data = yaml.safe_load(DEFAULT_PROFILES_PATH.read_text(encoding="utf-8")) if DEFAULT_PROFILES_PATH.is_file() else {}
        data = apply_config_overlay("class_profiles.yml", data or {})
    else:
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if data is not None and not isinstance(data, dict):
        raise WindowFilterError("class profile configuration must contain a mapping")
    return parse_settings((data or {}).get(SECTION))


def _in_units(settings: dict[str, Any], units_per_metre: float) -> dict[str, Any]:
    scaled = dict(settings)
    for key in _METRE_KEYS:
        scaled[key] = float(settings[key]) * units_per_metre
    return scaled


# --------------------------------------------------------------------------- openings


@dataclass
class Opening:
    """A window opening: plane ``normal . x + offset = 0`` and a raster mask in plane coordinates."""

    index: int
    normal: np.ndarray
    offset: float
    origin: np.ndarray
    eu: np.ndarray
    ev: np.ndarray
    umin: float
    vmin: float
    mask: np.ndarray        # bool [nv, nu]
    n_points: int

    def area(self, cell: float) -> float:
        return float(self.mask.sum()) * cell * cell


def _basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    eu = np.cross(helper, normal)
    eu /= np.linalg.norm(eu)
    ev = np.cross(normal, eu)
    if abs(normal[2]) < 0.9 and ev[2] < 0:  # v points up for vertical windows
        ev, eu = -ev, -eu
    return eu, ev


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[2]
    return normal / np.linalg.norm(normal), centre


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    inverse = (~mask).astype(np.uint8)
    _, labels = cv2.connectedComponents(inverse, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    holes = ~np.isin(labels, border) & (inverse > 0)
    return mask | holes


def _opening_mask(uu: np.ndarray, vv: np.ndarray, umin: float, vmin: float, shape: tuple[int, int],
                  settings: dict[str, Any]) -> np.ndarray:
    cell = settings["cell_m"]
    grid = np.zeros(shape, np.uint8)
    grid[((vv - vmin) / cell).astype(np.int64), ((uu - umin) / cell).astype(np.int64)] = 1
    kernel = max(3, int(round(settings["close_m"] / cell)) | 1)
    closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8)) > 0
    closed = _fill_holes(closed)
    count, components = cv2.connectedComponents(closed.astype(np.uint8), connectivity=8)
    mask = np.zeros(shape, dtype=bool)
    for label in range(1, count):
        component = components == label
        size = int(component.sum())
        if size < settings["min_component_cells"]:
            continue
        if settings["hull_fill"]:
            rows, cols = np.nonzero(component)
            hull = cv2.convexHull(np.column_stack([cols, rows]).astype(np.int32))
            filled = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(filled, hull, 1)
            if size >= settings["hull_min_fill"] * int(filled.sum()):
                component = filled > 0
        mask |= component
    if settings["dilate_m"] > 0 and mask.any():
        radius = max(1, int(round(settings["dilate_m"] / cell)))
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0
    return mask


def detect_openings(window_xyz: np.ndarray, settings: dict[str, Any]) -> list[Opening]:
    """Window openings from the window-class points (sequential RANSAC, deterministic for a fixed seed)."""
    rng = np.random.default_rng(int(settings["seed"]))
    points = np.asarray(window_xyz, dtype=np.float64).reshape(-1, 3)
    remaining = np.ones(len(points), dtype=bool)
    tolerance, minimum = settings["plane_tolerance_m"], int(settings["min_plane_points"])
    cell, sample_size = settings["cell_m"], int(settings["ransac_sample"])
    openings: list[Opening] = []
    planes = 0
    while planes < settings["max_planes"] and int(remaining.sum()) >= max(minimum, 3):
        index = np.flatnonzero(remaining)
        sample = points[index] if len(index) < sample_size else points[rng.choice(index, sample_size, replace=False)]
        best, best_count = None, 0
        for _ in range(int(settings["ransac_iterations"])):
            triple = sample[rng.choice(len(sample), 3, replace=False)]
            normal = np.cross(triple[1] - triple[0], triple[2] - triple[0])
            length = np.linalg.norm(normal)
            if length < 1e-9:
                continue
            normal /= length
            if abs(normal[2]) > settings["max_normal_z"]:
                continue
            count = int((np.abs((sample - triple[0]) @ normal) < tolerance).sum())
            if count > best_count:
                best, best_count = (normal, triple[0]), count
        if best is None or best_count < minimum * len(sample) / len(index):
            break
        normal, centre = best
        for _ in range(3):
            inliers = index[np.abs((points[index] - centre) @ normal) < tolerance]
            if len(inliers) < 3:
                break
            normal, centre = _fit_plane(points[inliers])
        inliers = index[np.abs((points[index] - centre) @ normal) < tolerance]
        if not len(inliers):
            break
        remaining[inliers] = False
        if len(inliers) < minimum:
            continue
        planes += 1
        eu, ev = _basis(normal)
        local = points[inliers] - centre
        uu, vv = local @ eu, local @ ev
        umin, vmin = float(uu.min()) - 1.0, float(vv.min()) - 1.0
        shape = (int((vv.max() - vmin + 1.0) / cell) + 2, int((uu.max() - umin + 1.0) / cell) + 2)
        mask = _opening_mask(uu, vv, umin, vmin, shape, settings)
        if not mask.any():
            continue
        openings.append(Opening(len(openings), normal, -float(normal @ centre), centre, eu, ev, umin, vmin, mask,
                                int(len(inliers))))
    return openings


def _mask_cells(opening: Opening, cell: float) -> np.ndarray:
    """3D centres of the raster cells of an opening (on its plane)."""
    rows, cols = np.nonzero(opening.mask)
    u = opening.umin + (cols + 0.5) * cell
    v = opening.vmin + (rows + 0.5) * cell
    return opening.origin + u[:, None] * opening.eu + v[:, None] * opening.ev


def opening_polygon(opening: Opening, cell: float) -> list[list[float]]:
    """World 3D convex hull of the opening's mask cells (in-plane hull, then put onto the plane)."""
    rows, cols = np.nonzero(opening.mask)
    if len(rows) < 3:
        return []
    corners = np.column_stack([cols, rows]).astype(np.int32).reshape(-1, 1, 2)
    hull = cv2.convexHull(corners).reshape(-1, 2)
    if len(hull) < 3:
        return []
    u = opening.umin + (hull[:, 0].astype(np.float64) + 0.5) * cell
    v = opening.vmin + (hull[:, 1].astype(np.float64) + 0.5) * cell
    world = (
        opening.origin[None, :]
        + u[:, None] * opening.eu[None, :]
        + v[:, None] * opening.ev[None, :]
    )
    return [[float(value) for value in point] for point in world]


def window_evidence_product(openings: list[Opening], cell: float) -> dict[str, Any]:
    """Machine-readable window planes (world polygons) for the opening refinement (WP5, additive)."""
    planes = []
    for opening in openings:
        planes.append(
            {
                "normal": [float(value) for value in opening.normal],
                "offset": float(opening.offset),
                "origin": [float(value) for value in opening.origin],
                "polygon": opening_polygon(opening, cell),
                "area_m2": float(opening.area(cell)),
            }
        )
    return {"kind": "window_evidence", "planes": planes}


def group_parallel_openings(openings: list[Opening], settings: dict[str, Any]) -> list[list[int]]:
    """Opening groups (lists of opening indices, every opening in exactly one group): the layers of one window (frame, pane,
    blind).  Two planes are layers of one window when their normals are within REVEAL_MERGE_ANGLE_DEG, they lie at most
    ``reveal_merge_m`` apart and their opening rasters overlap (REVEAL_MERGE_MIN_OVERLAP of the smaller raster, projected onto
    the other plane).  Complete linkage: every two members of a group fulfil this, so no chain of neighbouring windows along a
    facade grows into one group wider than ``reveal_merge_m``.  Singletons when ``reveal_merge_m`` is 0."""
    count = len(openings)
    reach = float(settings.get("reveal_merge_m", 0.0))
    groups = [[index] for index in range(count)]
    if reach <= 0 or count < 2:
        return groups
    cell = settings["cell_m"]
    cosine = np.cos(np.deg2rad(REVEAL_MERGE_ANGLE_DEG))
    cells = [_mask_cells(opening, cell) for opening in openings]
    layer = np.zeros((count, count), dtype=bool)
    gaps: list[tuple[float, int, int]] = []
    for i in range(count):
        for j in range(i + 1, count):
            a, b = openings[i], openings[j]
            if abs(float(a.normal @ b.normal)) < cosine:
                continue
            gap = max(abs(float(a.normal @ b.origin + a.offset)), abs(float(b.normal @ a.origin + b.offset)))
            if gap > reach:
                continue
            small, large = (i, j) if len(cells[i]) <= len(cells[j]) else (j, i)
            points = cells[small]
            if not len(points):
                continue
            other = openings[large]
            projected = points - np.outer(points @ other.normal + other.offset, other.normal)
            if float(in_opening(other, projected, cell).mean()) >= REVEAL_MERGE_MIN_OVERLAP:
                layer[i, j] = layer[j, i] = True
                gaps.append((gap, i, j))
    member = list(range(count))
    for _, i, j in sorted(gaps):
        first, second = member[i], member[j]
        if first == second or not all(layer[a, b] for a in groups[first] for b in groups[second]):
            continue
        groups[first].extend(groups[second])
        for index in groups[second]:
            member[index] = first
        groups[second] = []
    return sorted(sorted(group) for group in groups if group)


def in_opening(opening: Opening, xyz: np.ndarray, cell: float) -> np.ndarray:
    """True for plane points (``xyz`` on the plane) inside the opening raster."""
    local = np.asarray(xyz, dtype=np.float64) - opening.origin
    ui = np.floor((local @ opening.eu - opening.umin) / cell).astype(np.int64)
    vi = np.floor((local @ opening.ev - opening.vmin) / cell).astype(np.int64)
    rows, cols = opening.mask.shape
    ok = (ui >= 0) & (ui < cols) & (vi >= 0) & (vi < rows)
    out = np.zeros(len(local), dtype=bool)
    out[ok] = opening.mask[vi[ok], ui[ok]]
    return out


# --------------------------------------------------------------------------- per-view ray test


DepthReader = Callable[[View], "np.ndarray | None"]


def count_observers(xyz: np.ndarray, openings: list[Opening], views: Iterable[View], read_depth: DepthReader,
                    settings: dict[str, Any], log: Callable[[str], None] | None = None,
                    outside_view: Callable[[View], bool] | None = None,
                    groups: list[list[int]] | None = None) -> dict[str, np.ndarray]:
    """Per point: depth-confirmed observers, those seeing it through an opening, first opening seen through, and (with
    ``outside_view``) the observers whose camera stands outside the building footprint.

    ``groups`` (default: :func:`group_parallel_openings`): a point is seen through an opening only when it lies more than
    ``margin_m`` beyond EVERY plane of the opening's group, i.e. beyond the group plane farthest from the camera."""
    X = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    n = len(X)
    n_obs = np.zeros(n, np.uint32)
    n_through = np.zeros(n, np.uint32)
    n_outside = np.zeros(n, np.uint32)
    first_opening = np.full(n, -1, np.int32)
    normals = np.array([o.normal for o in openings], dtype=np.float64).reshape(-1, 3)
    offsets = np.array([o.offset for o in openings], dtype=np.float64)
    margin, cell, near = settings["margin_m"], settings["cell_m"], settings["near_m"]
    plane_min = settings["camera_plane_min_m"]
    if groups is None:
        groups = group_parallel_openings(openings, settings)
    members = [[k] for k in range(len(openings))]
    for group in groups:
        for k in group:
            members[k] = list(group)
    views_used = 0
    started = time.perf_counter()
    for view in views:
        local = X @ np.asarray(view.rotation, dtype=np.float64).T + np.asarray(view.translation, dtype=np.float64)
        z = local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = view.fx * local[:, 0] / z + view.cx
            v = view.fy * local[:, 1] / z + view.cy
        selected = np.flatnonzero((z > near) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height))
        if not len(selected):
            continue
        views_used += 1
        depth = read_depth(view)
        if depth is None:
            continue
        zs, us, vs = z[selected], u[selected], v[selected]
        dh, dw = depth.shape[:2]
        measured = depth[np.clip((vs * dh / view.height).astype(np.int64), 0, dh - 1),
                         np.clip((us * dw / view.width).astype(np.int64), 0, dw - 1)]
        strict = (measured > 0) & (np.abs(zs - measured) <= settings["observer_abs_m"] + settings["observer_rel"] * zs)
        observed = selected[strict]
        if not len(observed):
            continue
        n_obs[observed] += 1
        if outside_view is not None and outside_view(view):
            n_outside[observed] += 1
        if not len(openings):
            continue
        centre = -np.asarray(view.rotation, dtype=np.float64).T @ np.asarray(view.translation, dtype=np.float64)
        side_camera = centre @ normals.T + offsets                  # [K]
        side_points = X[observed] @ normals.T + offsets             # [m, K]
        through = np.zeros(len(observed), dtype=bool)
        which = np.full(len(observed), -1, np.int32)
        beyond = (side_camera[None, :] * side_points < 0) & (np.abs(side_points) > margin)  # [m, K]
        for k, opening in enumerate(openings):
            if abs(side_camera[k]) <= plane_min:
                continue
            crossing = beyond[:, members[k]].all(axis=1)
            if not crossing.any():
                continue
            candidates = np.flatnonzero(crossing)
            t = side_camera[k] / (side_camera[k] - side_points[candidates, k])
            hit_points = centre + t[:, None] * (X[observed[candidates]] - centre)
            hits = candidates[in_opening(opening, hit_points, cell)]
            fresh = hits[~through[hits]]
            through[hits] = True
            which[fresh] = k
        seen_through = observed[through]
        n_through[seen_through] += 1
        fresh_points = first_opening[seen_through] < 0
        first_opening[seen_through[fresh_points]] = which[through][fresh_points]
        if log is not None and views_used % 200 == 0:
            log(f"Window filter: {views_used} views, {time.perf_counter() - started:.0f} s")
    return {"n_obs": n_obs, "n_through": n_through, "first_opening": first_opening, "n_outside": n_outside,
            "views": np.asarray(views_used, dtype=np.int64)}


def footprint_mask(xy: np.ndarray, guard_xy: np.ndarray, settings: dict[str, Any]) -> np.ndarray:
    """True for points inside the closed, hole-filled 2D footprint of ``guard_xy`` (dilated by guard_dilate_m)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    guard_xy = np.asarray(guard_xy, dtype=np.float64).reshape(-1, 2)
    if not len(guard_xy) or not len(xy):
        return np.zeros(len(xy), dtype=bool)
    cell = settings["guard_cell_m"]
    lo = xy.min(axis=0) - 1.0
    hi = xy.max(axis=0) + 1.0
    nx, ny = ((hi - lo) / cell).astype(np.int64) + 1
    grid = np.zeros((int(ny), int(nx)), np.uint8)
    gx = np.clip(((guard_xy[:, 0] - lo[0]) / cell).astype(np.int64), 0, nx - 1)
    gy = np.clip(((guard_xy[:, 1] - lo[1]) / cell).astype(np.int64), 0, ny - 1)
    grid[gy, gx] = 1
    kernel = int(round(settings["guard_close_m"] / cell)) | 1
    if kernel > 1:
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    filled = _fill_holes(grid > 0).astype(np.uint8)
    radius = int(round(settings["guard_dilate_m"] / cell))
    if radius > 0:
        filled = cv2.dilate(filled, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    ix = np.clip(((xy[:, 0] - lo[0]) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - lo[1]) / cell).astype(np.int64), 0, ny - 1)
    return filled[iy, ix] > 0


def _openings_in_envelope(openings: list[Opening], window_xyz: np.ndarray, guard_xy: np.ndarray,
                          settings: dict[str, Any]) -> tuple[list[Opening], list[dict[str, Any]]]:
    """(openings whose window points lie mostly within ``opening_max_outside_m`` of the floor/ceiling footprint, report of
    the dropped ones).  Indices are renumbered in order."""
    envelope = dict(settings, guard_dilate_m=float(settings["opening_max_outside_m"]))
    kept: list[Opening] = []
    dropped: list[dict[str, Any]] = []
    for opening in openings:
        near = np.abs(window_xyz @ opening.normal + opening.offset) < settings["plane_tolerance_m"]
        members = window_xyz[near]
        members = members[in_opening(opening, members, settings["cell_m"])]
        share = float(footprint_mask(members[:, :2], guard_xy, envelope).mean()) if len(members) else 0.0
        if share >= 0.5:
            opening.index = len(kept)
            kept.append(opening)
        else:
            dropped.append({"normal": np.round(opening.normal, 4).tolist(), "origin": np.round(opening.origin, 4).tolist(),
                            "points": opening.n_points, "inside_share": round(share, 3)})
    return kept, dropped


def through_window_mask(xyz: np.ndarray, labels: np.ndarray, views: list[View], read_depth: DepthReader,
                        window_ids: Iterable[int], guard_ids: Iterable[int], settings: dict[str, Any],
                        log: Callable[[str], None] | None = None, *,
                        plane_polygons: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """(removal mask, report) for one cloud. ``settings`` in cloud units (see :func:`_in_units`).

    ``plane_polygons`` adds the world ``polygon`` of every window plane to the report (only used with the
    ``window_mirror_evidence`` switch; off keeps the report identical to the version before the switch existed)."""
    xyz = np.asarray(xyz).reshape(-1, 3)
    labels = np.asarray(labels).reshape(-1)
    started = time.perf_counter()
    window = np.isin(labels, list(window_ids))
    report: dict[str, Any] = {"points": int(len(xyz)), "window_points": int(window.sum())}
    removed = np.zeros(len(xyz), dtype=bool)
    openings = detect_openings(xyz[window], settings) if window.any() else []
    report["openings"] = len(openings)
    if not openings:
        report["skipped"] = "no window plane"
        report["seconds"] = round(time.perf_counter() - started, 3)
        return removed, report
    guard_points = np.isin(labels, list(guard_ids)) if settings["guard"] else None
    if settings["opening_max_outside_m"] > 0 and guard_points is not None and guard_points.any():
        openings, outside = _openings_in_envelope(openings, xyz[window], xyz[guard_points, :2], settings)
        report["openings_outside_envelope"] = outside
        report["openings"] = len(openings)
        if not openings:
            report["skipped"] = "no window plane in the building envelope"
            report["seconds"] = round(time.perf_counter() - started, 3)
            return removed, report
    if guard_points is not None and not guard_points.any():
        # without floor/ceiling points the guard cannot protect rooms behind interior glass: remove nothing
        report["guard_skipped"] = "no floor/ceiling points"
        report["skipped"] = "footprint guard has no floor/ceiling points"
        report["removed_points"] = 0
        report["seconds"] = round(time.perf_counter() - started, 3)
        if log is not None:
            log("Window filter: no floor/ceiling points for the footprint guard; nothing removed.")
        return removed, report
    envelope_check = bool(settings["remove_outside_envelope"]) and guard_points is not None and settings["opening_max_outside_m"] > 0
    outside_view = None
    if envelope_check:
        centres = np.array([-np.asarray(v.rotation, dtype=np.float64).T @ np.asarray(v.translation, dtype=np.float64) for v in views]).reshape(-1, 3)
        inside_cameras = footprint_mask(centres[:, :2], xyz[guard_points, :2], settings) if len(centres) else np.zeros(0, dtype=bool)
        inside_of = {id(v): bool(flag) for v, flag in zip(views, inside_cameras)}
        outside_view = lambda view: not inside_of.get(id(view), False)  # noqa: E731
    groups = group_parallel_openings(openings, settings)
    report["opening_groups"] = [group for group in groups if len(group) > 1]
    counts = count_observers(xyz, openings, views, read_depth, settings, log, outside_view=outside_view, groups=groups)
    n_obs = counts["n_obs"].astype(np.int64)
    n_through = counts["n_through"].astype(np.int64)
    share = int(round(float(settings["through_share"]) * 1000))
    candidate = (n_obs > 0) & (n_through > 0) & (n_through * 1000 >= share * n_obs)
    guarded = np.zeros(len(xyz), dtype=bool)
    if guard_points is not None:
        guarded = footprint_mask(xyz[:, :2], xyz[guard_points, :2], settings)
    removed = candidate & ~guarded
    outside_removed = np.zeros(len(xyz), dtype=bool)
    if envelope_check:
        envelope = dict(settings, guard_dilate_m=float(settings["opening_max_outside_m"]))
        beyond = ~footprint_mask(xyz[:, :2], xyz[guard_points, :2], envelope)
        outside_removed = beyond & (n_obs > 0) & (counts["n_outside"] == 0) & ~removed
        removed = removed | outside_removed
    first = counts["first_opening"]
    cell = settings["cell_m"]
    report.update({
        "views_used": int(counts["views"]), "removed_points": int(removed.sum()),
        "candidate_points": int(candidate.sum()), "guarded_points": int((candidate & guarded).sum()),
        "outside_envelope_removed": int(outside_removed.sum()),
        "points_without_observer": int((n_obs == 0).sum()),
        "removed_by_class": {int(c): int(k) for c, k in zip(*np.unique(labels[removed], return_counts=True))},
        "window_planes": [{"index": o.index, "normal": np.round(o.normal, 4).tolist(),
                           "origin": np.round(o.origin, 4).tolist(), "points": o.n_points,
                           "opening_area": round(o.area(cell), 3),
                           **({"polygon": opening_polygon(o, cell)} if plane_polygons else {}),
                           "removed": int((removed & (first == o.index)).sum())}
                          for o in openings],
        "seconds": round(time.perf_counter() - started, 3),
    })
    return removed, report


# --------------------------------------------------------------------------- workspace and files


def find_dense_workspace(candidates: Iterable[Path | str]) -> Path | None:
    """First folder with ``sparse/`` and ``stereo/depth_maps/``."""
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate)
        if (path / "sparse").is_dir() and (path / "stereo" / "depth_maps").is_dir():
            return path
    return None


def project_workspaces(project: Path | str) -> list[Path]:
    root = Path(project)
    return [root / "processing_cache" / "dense", root / "products" / "dense"]


def _load_workspace(dense_dir: Path) -> tuple[list[View], DepthReader]:
    from samcloud.colmap.plane_fill import load_views

    views = load_views(dense_dir / "sparse")
    depth_dir = dense_dir / "stereo" / "depth_maps"

    def read(view: View) -> np.ndarray | None:
        path = depth_dir / f"{view.name}.geometric.bin"
        if not path.is_file():
            return None
        try:
            return read_colmap_array(path)
        except (OSError, ValueError):
            return None

    return views, read


def _overlaps_cameras(xyz: np.ndarray, views: list[View]) -> bool:
    """Cloud and cameras share one frame (same test as the class audit's frame check)."""
    if not views or not len(xyz):
        return False
    centres = np.array([v.center for v in views])
    lo, hi = centres.min(axis=0), centres.max(axis=0)
    span = max(float(np.max(hi - lo)), 1.0)
    step = max(1, len(xyz) // 200000)
    middle = np.median(np.asarray(xyz[::step], dtype=np.float64), axis=0)
    return float(np.linalg.norm(middle - (lo + hi) / 2)) < 5 * span + 50


def _class_ids(names: list[str], classes_json: Path | str | None) -> list[int]:
    from samcloud.engine.profiles.schema import ClassNameResolver, class_entries

    resolver = ClassNameResolver(class_entries("indoor", classes_json))
    unknown = [name for name in names if name not in resolver.ids]
    if unknown:
        raise WindowFilterError(f"{SECTION}: unknown class name(s) {', '.join(unknown)}")
    return sorted({resolver.ids[name] for name in names})


def _temporary(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{target.stem}.window_", suffix=target.suffix, dir=target.parent)
    os.close(handle)
    return Path(name)


def _atomic_write_text(path: Path, text: str) -> None:
    temporary = _temporary(path)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _resolve_scores(scores_path: Path | str | None, in_place: bool) -> Path | None:
    """The score sidecar to filter, or None when there is none. Fails loudly (before any file is written) when
    only a compressed variant exists or a compressed sidecar would be rewritten in place, so the cloud and its
    scores never diverge."""
    if scores_path is None:
        return None
    path = Path(scores_path)
    if not path.is_file():
        present = [str(v) for v in (Path(f"{path}.gz"), Path(f"{path}.zst")) if v.is_file()]
        if present:
            raise WindowFilterError(f"score sidecar {path} is missing but a compressed copy exists ({present[0]}); "
                                    "decompress it first")
        return None
    if path.suffix == ".zst":
        raise WindowFilterError(f"score sidecar {path} is zstd-compressed; decompress it first")
    if in_place and path.suffix == ".gz":
        raise WindowFilterError(f"score sidecar {path} is compressed and cannot be rewritten in place")
    return path


def _check_scores_aligned(arrays: dict[str, np.ndarray], n_points: int, path: Path) -> None:
    reference = arrays.get("top1_class")
    if reference is None:
        reference = next((a for a in arrays.values() if np.ndim(a) == 1 and len(a) == n_points), None)
    if reference is None or np.ndim(reference) != 1 or len(reference) != n_points:
        raise WindowFilterError(f"score sidecar {path} is not row aligned with the cloud ({n_points:,} points)")


def updated_instances(data: dict[str, Any], instance_id: np.ndarray, xyz: np.ndarray,
                      removed: np.ndarray) -> tuple[dict[str, Any], dict[str, int]]:
    """instances.json content after deleting the ``removed`` rows: point_count / centroid / bbox recomputed for
    the instances that lost points, instances that became empty dropped, top-level count / points refreshed."""
    instance_id = np.asarray(instance_id).astype(np.int64).reshape(-1)
    removed = np.asarray(removed, dtype=bool).reshape(-1)
    touched = np.unique(instance_id[removed & (instance_id > 0)])
    out = copy.deepcopy(data)
    stats = {"instances_updated": 0, "instances_dropped": 0}
    if len(touched):
        keep = ~removed
        kept_ids = instance_id[keep]
        kept_xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)[keep]
        selected = np.isin(kept_ids, touched)
        ids, points = kept_ids[selected], kept_xyz[selected]
        order = np.argsort(ids, kind="stable")
        ids, points = ids[order], points[order]
        values, starts, counts = np.unique(ids, return_index=True, return_counts=True)
        summary = {}
        for value, first, size in zip(values.tolist(), starts.tolist(), counts.tolist()):
            block = points[first:first + size]
            summary[int(value)] = (int(size), block.mean(axis=0), block.min(axis=0), block.max(axis=0))
        touched_set = {int(v) for v in touched.tolist()}
        records = []
        for record in out.get("instances") or []:
            rid = int(record.get("id", 0))
            if rid not in touched_set:
                records.append(record)
                continue
            if rid not in summary:
                stats["instances_dropped"] += 1
                continue
            size, mean, low, high = summary[rid]
            record = dict(record)
            record.update({"point_count": size, "centroid": mean.tolist(), "bbox_min": low.tolist(),
                           "bbox_max": high.tolist()})
            records.append(record)
            stats["instances_updated"] += 1
        out["instances"] = records
    if "count" in out:
        out["count"] = len(out.get("instances") or [])
    if "points" in out:
        out["points"] = int(np.count_nonzero(instance_id[~removed] > 0))
    return out, stats


def run_stage(classified_ply: Path | str, scores_path: Path | str | None, dense_dir: Path | str | None,
              settings: dict[str, Any] | None = None, *, units_per_metre: float = 1.0,
              classes_json: Path | str | None = None, mode: str | None = None, out_dir: Path | str | None = None,
              report_dir: Path | str | None = None, force: bool = False,
              instances_json: Path | str | None = None,
              log: Callable[[str], None] | None = print,
              write_evidence: bool | None = None) -> dict[str, Any] | None:
    """Run the window filter on product files.

    In the pipeline (``out_dir`` None) the PLY, the score NPZ and ``instances.json`` (default: next to the cloud)
    are rewritten in place, only when points are removed. With ``out_dir`` (CLI) all three are written there
    (inputs untouched). Returns None without touching any file when the section is disabled and ``force`` is False.

    ``window_evidence.json`` (and the ``polygon`` fields of the report) are produced only when ``write_evidence`` is
    true; None reads the openings switch ``window_mirror_evidence.enabled`` (config/bim_openings.yaml).
    """
    from samcloud.engine.profiles.cloud_io import cloud_arrays, read_cloud, read_npz, write_cloud, write_npz
    from samcloud.engine.profiles.engine import filter_rows

    settings = parse_settings(None) if settings is None else settings
    if not settings["enabled"] and not force:
        return None
    started = time.perf_counter()
    log = log or (lambda message: None)
    if write_evidence is None:
        from samcloud.colmap.mirror_filter import evidence_switch_enabled

        write_evidence = evidence_switch_enabled()
    mode = mode or settings["mode"]
    if mode not in ("apply", "audit"):
        raise WindowFilterError("mode must be 'apply' or 'audit'")
    classified_ply = Path(classified_ply)
    unit = float(units_per_metre) if units_per_metre and units_per_metre > 0 else 1.0
    report: dict[str, Any] = {"enabled": True, "mode": mode, "units_per_metre": unit,
                              "inputs": {"cloud": str(classified_ply), "dense_dir": None if dense_dir is None else str(dense_dir)},
                              "settings": settings}
    vertex = read_cloud(classified_ply)
    xyz, _, labels = cloud_arrays(vertex)
    report["points"] = int(len(labels))
    scores_file = _resolve_scores(scores_path, in_place=out_dir is None)
    score_arrays = None
    if scores_file is not None:
        score_arrays = read_npz(scores_file)
        _check_scores_aligned(score_arrays, len(labels), scores_file)
    instances_path = Path(instances_json) if instances_json is not None else classified_ply.with_name("instances.json")
    instances_path = instances_path if instances_path.is_file() else None
    report["inputs"].update(scores=None if scores_file is None else str(scores_file),
                            instances=None if instances_path is None else str(instances_path))
    removed = np.zeros(len(labels), dtype=bool)
    workspace = None if dense_dir is None else find_dense_workspace([dense_dir])
    if workspace is None:
        report["skipped"] = "no dense workspace with sparse/ and stereo/depth_maps/"
    else:
        views, read_depth = _load_workspace(workspace)
        if not _overlaps_cameras(xyz, views):
            report["skipped"] = "cloud is not in the camera frame"
        else:
            window_ids = _class_ids(settings["window_classes"], classes_json)
            guard_ids = _class_ids(settings["guard_classes"], classes_json)
            removed, details = through_window_mask(xyz, labels, views, read_depth, window_ids, guard_ids,
                                                   _in_units(settings, unit), log, plane_polygons=write_evidence)
            report.update(details)
    report["removed_points"] = int(removed.sum())
    outputs: dict[str, str] = {}
    if mode == "apply" and (removed.any() or out_dir is not None):
        keep = ~removed
        target_dir = Path(out_dir) if out_dir is not None else classified_ply.parent
        ply_out = target_dir / classified_ply.name
        staged: list[tuple[str, Path, Path]] = []
        try:
            staged.append(("cloud", _temporary(ply_out), ply_out))
            write_cloud(staged[-1][1], vertex[keep])
            if scores_file is not None:
                name = scores_file.name[:-3] if scores_file.name.endswith(".gz") else scores_file.name
                scores_out = target_dir / name
                staged.append(("scores", _temporary(scores_out), scores_out))
                write_npz(staged[-1][1], filter_rows(score_arrays, keep))
            if instances_path is not None and "instance_id" in (vertex.dtype.names or ()):
                data = json.loads(instances_path.read_text(encoding="utf-8"))
                data, instance_stats = updated_instances(data, np.asarray(vertex["instance_id"]), xyz, removed)
                report.update(instance_stats)
                instances_out = target_dir / instances_path.name
                staged.append(("instances", _temporary(instances_out), instances_out))
                staged[-1][1].write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except BaseException:
            for _, temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            raise
        for _, temporary, target in staged:  # all outputs complete on disk; swap them in one after the other
            os.replace(temporary, target)
        outputs = {key: str(target) for key, _, target in staged}
    if mode == "audit":
        report["would_remove_points"] = report.pop("removed_points")
        report["removed_points"] = 0
    report["outputs"] = outputs
    report["seconds_total_with_io"] = round(time.perf_counter() - started, 3)
    for directory in {d for d in (report_dir, out_dir) if d is not None}:
        _atomic_write_text(Path(directory) / REPORT_NAME, json.dumps(report, indent=2, default=_json_default))
        if write_evidence:
            _atomic_write_text(
                Path(directory) / WINDOW_EVIDENCE_NAME,
                json.dumps(_window_evidence_payload(report, unit), indent=2, default=_json_default),
            )
    return report


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _window_evidence_payload(
    report: dict[str, Any], units_per_metre: float
) -> dict[str, Any]:
    """Window evidence product from the report's ``window_planes`` (world polygons, additive)."""
    unit = float(units_per_metre) if units_per_metre and units_per_metre > 0 else 1.0
    planes = []
    for item in report.get("window_planes", []) or []:
        normal = [float(value) for value in item.get("normal") or []]
        origin = [float(value) for value in item.get("origin") or []]
        offset = (
            -float(
                np.dot(
                    np.asarray(normal, dtype=np.float64),
                    np.asarray(origin, dtype=np.float64),
                )
            )
            if normal and origin
            else 0.0
        )
        area = item.get("opening_area")
        planes.append(
            {
                "normal": normal,
                "offset": offset,
                "origin": origin,
                "polygon": item.get("polygon", []),
                "area_m2": None if area is None else float(area) / (unit * unit),
            }
        )
    return {"kind": "window_evidence", "planes": planes}


# --------------------------------------------------------------------------- command line


def _find_project(cloud: Path) -> Path | None:
    for parent in list(cloud.resolve().parents)[:4]:
        if (parent / "products").is_dir() or (parent / "processing_cache").is_dir():
            return parent
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m samcloud.colmap.window_filter",
                                     description="Remove points seen through windows (finished indoor products).")
    parser.add_argument("--cloud", type=Path, required=True, help="classified.ply")
    parser.add_argument("--scores", type=Path, help="classified_scores.npz or .npz.gz (row aligned with the cloud)")
    parser.add_argument("--instances", type=Path, help="instances.json (default: next to the cloud)")
    parser.add_argument("--project", type=Path, help="project folder (default: found above the cloud)")
    parser.add_argument("--dense-dir", type=Path, help="dense workspace with sparse/ and stereo/depth_maps/")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="class_profiles.yml (default: config/class_profiles.yml + overlay)")
    parser.add_argument("--classes-json", type=Path)
    parser.add_argument("--mode", choices=("apply", "audit"))
    parser.add_argument("--units-per-metre", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.out_dir.resolve() == args.cloud.resolve().parent:
        raise SystemExit("--out-dir must differ from the input folder (inputs are never overwritten)")
    candidates = [args.dense_dir] if args.dense_dir else project_workspaces(args.project or _find_project(args.cloud) or args.cloud.parent)
    dense_dir = find_dense_workspace(candidates)
    report = run_stage(args.cloud, args.scores, dense_dir, load_settings(args.config), units_per_metre=args.units_per_metre,
                       classes_json=args.classes_json, mode=args.mode, out_dir=args.out_dir, force=True,
                       instances_json=args.instances)
    removed = report.get("removed_points", 0) or report.get("would_remove_points", 0)
    extra = f" ({report['skipped']})" if report.get("skipped") else ""
    print(f"Window filter ({report['mode']}): {report.get('points', 0):,} points, {removed:,} removed, "
          f"{report['seconds_total_with_io']:.1f} s -> {args.out_dir}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
