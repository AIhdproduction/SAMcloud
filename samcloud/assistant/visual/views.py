# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photo views, deterministic view selection, model projection and per-view visibility of a project.

This module is the bridge between the dense COLMAP model (:mod:`samcloud.tools.class_audit.cameras`) and the
:class:`~samcloud.assistant.visual.model_geometry.ModelGeometry` produced by the sibling module.  It is intentionally
free of imports from ``model_geometry`` / ``visual_cache`` so it can be imported and unit-tested before those modules
exist; the geometry is consumed duck-typed through the documented fields.

Everything here is read only.  No GPU code and no OpenCV is needed for the projection itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.tools.class_audit import cameras
from samcloud.tools.class_audit.common import ProjectLayout, project_layout

NEAR = 1e-3
WORK_MAX_PX = 480.0

# Depth agreement tolerances, kept in line with :data:`samcloud.assistant.photos`.
ABS_TOL = 0.20
REL_TOL = 0.06
MODEL_ABS_TOL = 0.02
MODEL_REL_TOL = 0.005

VISIBILITY_VERSION = "1"
VISIBILITY_DIRECTORY = ("processing_cache", "visual_cache")

STATE_VISIBLE = "visible"
STATE_MODEL = "occluded_by_model"
STATE_SCENE = "occluded_by_scene"


# ----------------------------------------------------------------------------------------------------------- photo view
@dataclass(frozen=True)
class PhotoView:
    """A dense camera plus the on-disk paths of its image, depth map and SAM labels."""

    camera: Any  # samcloud.tools.class_audit.cameras.View
    image_path: Path | None
    depth_path: Path | None
    label_path: Path | None
    face: str

    @property
    def name(self) -> str:
        return self.camera.name

    @property
    def index(self) -> int:
        return self.camera.index

    @property
    def rotation(self) -> np.ndarray:
        return self.camera.rotation

    @property
    def translation(self) -> np.ndarray:
        return self.camera.translation

    @property
    def fx(self) -> float:
        return self.camera.fx

    @property
    def fy(self) -> float:
        return self.camera.fy

    @property
    def cx(self) -> float:
        return self.camera.cx

    @property
    def cy(self) -> float:
        return self.camera.cy

    @property
    def width(self) -> int:
        return self.camera.width

    @property
    def height(self) -> int:
        return self.camera.height

    @property
    def center(self) -> np.ndarray:
        return self.camera.center

    @property
    def forward(self) -> np.ndarray:
        return self.camera.forward


def _face_of(name: str) -> str:
    """First path component of a view name (``""`` when the name has no folder)."""
    text = str(name).replace("\\", "/")
    return text.split("/", 1)[0] if "/" in text else ""


def resolve_image_path(
    project: Path | str, name: str, layout: ProjectLayout | None = None
) -> Path | None:
    """Locate the image of a view name, falling back to the dense ``sam_mirror`` rasters.

    The mirror rasters are written as ``<dense>/sam_mirror/<view name>.png`` (for drone views the view name already
    contains the flight folder).  When the name starts with a face folder and the mirror dropped that prefix, the
    basename variants are tried too.  ``None`` when nothing exists.
    """
    layout = layout if layout is not None else project_layout(project)
    found = layout.image_path(str(name))
    if found is not None:
        return found

    dense = layout.dense_dir
    if dense is not None:
        mirror = Path(dense) / "sam_mirror"
        name_path = Path(str(name).replace("\\", "/"))
        candidates = [mirror / f"{name}.png", mirror / name]
        if str(name_path.parent) not in ("", "."):
            # The name already carries a face / flight folder: also accept a mirror named after the basename.
            candidates.append(mirror / f"{name_path.name}.png")
            candidates.append(mirror / name_path.name)
        for candidate in candidates:
            try:
                if candidate.is_file():
                    return candidate
            except OSError:  # noqa: PERF203 - a broken mirror path is simply not the image
                continue

    direct = Path(name)
    try:
        if direct.is_file():
            return direct
    except OSError:
        pass
    return None


def load_views(project: Path | str, kind: str) -> list[PhotoView]:
    """All registered dense views of a project, in registration order, with resolved image/depth/label paths."""
    layout = project_layout(project)
    if layout.sparse_dir is None:
        return []
    dense_views = cameras.load_dense_views(layout.sparse_dir)
    out: list[PhotoView] = []
    for camera in dense_views:
        name = camera.name
        out.append(
            PhotoView(
                camera=camera,
                image_path=resolve_image_path(project, name, layout),
                depth_path=layout.depth_path(name),
                label_path=layout.label_path(name),
                face=_face_of(name),
            )
        )
    return out


# ------------------------------------------------------------------------------------------------------------ selection
def _geometry_has_ceiling(geometry: Any) -> bool:
    kinds = getattr(geometry, "face_kind", None)
    if kinds is None:
        kinds = getattr(geometry, "face_kinds", None)
    if not kinds:
        return False
    try:
        return any(str(value).strip().lower() in {"ceiling", "roof"} for value in kinds)
    except TypeError:  # not iterable
        return False


def _view_key(view: Any) -> tuple[str, int]:
    try:
        index = int(view.index)
    except (TypeError, ValueError):
        index = 0
    return str(view.name), index


def _unit_rows(values: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(values, axis=1)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    return values / safe[:, None]


def select_views(
    views: list[PhotoView],
    kind: str,
    target: int | None = None,
    *,
    min_distance: float | None = None,
    geometry: Any = None,
    include_up: bool | None = None,
) -> list[PhotoView]:
    """Deterministic farthest-point selection of camera centre + viewing direction.

    Indoor views excluded: ``down`` always; ``up`` unless ``include_up`` is true, or (when ``include_up`` is
    ``None``) the geometry actually contains ``ceiling`` / ``roof`` faces.  Outdoor views are never excluded by face.
    ``target`` defaults to 250 indoors and to "all registered views" outdoors.  ``min_distance`` (metres) tries to
    keep cameras apart; when the spacing leaves fewer than ``target`` views a second pass fills up without it.
    """
    indoor = str(kind).strip().lower() == "indoor"
    if target is None:
        target = 250 if indoor else 0
    target = int(target)

    ceiling = geometry is not None and _geometry_has_ceiling(geometry)
    allow_up = bool(include_up) if include_up is not None else bool(ceiling)

    candidates: list[PhotoView] = []
    for view in views:
        face = str(getattr(view, "face", "") or "").strip().lower()
        if indoor:
            if face == "down":
                continue
            if face == "up" and not allow_up:
                continue
        candidates.append(view)

    if not candidates or target <= 0 or len(candidates) <= target:
        return list(candidates)

    positions = np.asarray(
        [np.asarray(view.center, dtype=float) for view in candidates]
    )
    directions = np.asarray(
        [np.asarray(view.forward, dtype=float) for view in candidates]
    )
    if positions.ndim != 2 or positions.shape[1] != 3:
        return list(candidates)

    span = positions.max(axis=0) - positions.min(axis=0)
    diagonal = float(np.linalg.norm(span))
    if not np.isfinite(diagonal) or diagonal <= 1e-9:
        diagonal = 1.0
    features = np.hstack([positions / diagonal, _unit_rows(directions)])

    order = sorted(range(len(candidates)), key=lambda i: _view_key(candidates[i]))
    centroid = positions.mean(axis=0)
    to_centroid = np.linalg.norm(positions - centroid, axis=1)

    start = order[0]
    best_distance = float(to_centroid[start])
    for index in order[1:]:
        distance = float(to_centroid[index])
        if distance < best_distance - 1e-12:  # first in (name, index) order wins ties
            best_distance = distance
            start = index

    selected: list[int] = [start]
    selected_set = {start}
    min_feature = np.linalg.norm(features - features[start], axis=1)
    min_centre = np.linalg.norm(positions - positions[start], axis=1)
    spacing_active = min_distance is not None and float(min_distance) > 0.0

    while len(selected) < target:
        pick = None
        pick_distance = -math.inf
        for index in order:
            if index in selected_set:
                continue
            if spacing_active and float(min_centre[index]) < float(min_distance):
                continue
            distance = float(min_feature[index])
            if distance > pick_distance + 1e-12:
                pick_distance = distance
                pick = index
        if pick is None:
            if spacing_active:
                # Second pass: ignore the spacing limit to fill up to the target.
                spacing_active = False
                continue
            break
        selected.append(pick)
        selected_set.add(pick)
        min_feature = np.minimum(
            min_feature, np.linalg.norm(features - features[pick], axis=1)
        )
        min_centre = np.minimum(
            min_centre, np.linalg.norm(positions - positions[pick], axis=1)
        )

    return [candidates[index] for index in selected]


# ----------------------------------------------------------------------------------------------------------- projection
@dataclass(frozen=True)
class EdgeSample:
    t: float
    u: float
    v: float
    z: float
    depth: float
    state: str


@dataclass(frozen=True)
class ProjectedEdge:
    element_id: str
    element_type: str
    edge_kind: str
    u0: float
    v0: float
    u1: float
    v1: float
    samples: tuple[EdgeSample, ...]


@dataclass
class ProjectedGeometry:
    view: Any
    width: int
    height: int
    work_width: int
    work_height: int
    scale: float
    edges: list[ProjectedEdge]
    depth_buffer: np.ndarray
    element_buffer: np.ndarray
    element_ids: list[str]
    face_count: int

    @property
    def segments(self) -> list[ProjectedEdge]:
        """Alias of :attr:`edges` (the debug overlay uses both names)."""
        return self.edges

    def element_visible_share(self) -> dict[str, float]:
        """Per element the sample-weighted share of samples in state ``visible`` (0.0 when it has no samples)."""
        totals: dict[str, list[int]] = {str(eid): [0, 0] for eid in self.element_ids}
        for edge in self.edges:
            pair = totals.setdefault(str(edge.element_id), [0, 0])
            pair[0] += len(edge.samples)
            pair[1] += sum(
                1 for sample in edge.samples if sample.state == STATE_VISIBLE
            )
        return {
            element_id: (visible / total if total else 0.0)
            for element_id, (total, visible) in totals.items()
        }


def _camera_of(view: Any) -> Any:
    return view.camera if isinstance(view, PhotoView) else view


def project_points(
    view: Any, xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(u, v, z)`` for world points; ``view`` may be a :class:`PhotoView` or a cameras.View."""
    camera = _camera_of(view)
    return cameras.project_np(camera, np.asarray(xyz, dtype=np.float64))


def _camera_coords(camera: Any, points: np.ndarray) -> np.ndarray:
    rotation = np.asarray(camera.rotation, dtype=np.float64)
    translation = np.asarray(camera.translation, dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ rotation.T + translation


def _project_camera(camera: Any, points: np.ndarray) -> np.ndarray:
    """Project camera-space points (``z >= NEAR``) to ``(u, v, z)`` rows."""
    z = points[:, 2]
    u = camera.fx * points[:, 0] / z + camera.cx
    v = camera.fy * points[:, 1] / z + camera.cy
    return np.column_stack([u, v, z])


def _clip_polygon_near(polyx: np.ndarray, near: float = NEAR) -> np.ndarray | None:
    """Sutherland-Hodgman clip of a camera-space polygon against ``z >= near``."""
    if len(polyx) < 3:
        return None
    out: list[np.ndarray] = []
    for index in range(len(polyx)):
        current = polyx[index]
        previous = polyx[index - 1]
        current_in = current[2] >= near
        previous_in = previous[2] >= near
        if current_in != previous_in:
            denominator = current[2] - previous[2]
            if abs(denominator) > 1e-15:
                t = (near - previous[2]) / denominator
                out.append(previous + t * (current - previous))
        if current_in:
            out.append(current)
    if len(out) < 3:
        return None
    return np.asarray(out, dtype=np.float64)


def _clip_segment_near(
    p0: np.ndarray, p1: np.ndarray, near: float = NEAR
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a camera-space segment against ``z >= near`` (interpolating the crossing point)."""
    in0 = p0[2] >= near
    in1 = p1[2] >= near
    if not in0 and not in1:
        return None
    if in0 and in1:
        return p0, p1
    denominator = p1[2] - p0[2]
    if abs(denominator) <= 1e-15:
        return None
    t = (near - p0[2]) / denominator
    crossing = p0 + t * (p1 - p0)
    return (crossing, p1) if not in0 else (p0, crossing)


def _clip_segment_rect(
    x0: float, y0: float, x1: float, y1: float, width: float, height: float
) -> tuple[float, float] | None:
    """Liang-Barsky clip of a 2D segment to ``[0, width] x [0, height]``; returns ``(t0, t1)``."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0), (dx, width - x0), (-dy, y0), (dy, height - y0)):
        if abs(p) <= 1e-15:
            if q < 0.0:
                return None
            continue
        ratio = q / p
        if p < 0.0:
            if ratio > t1:
                return None
            if ratio > t0:
                t0 = ratio
        else:
            if ratio < t0:
                return None
            if ratio < t1:
                t1 = ratio
    if t0 > t1:
        return None
    return t0, t1


def _rasterise_triangle(
    triangle: np.ndarray,
    element_index: int,
    depth_buffer: np.ndarray,
    element_buffer: np.ndarray,
    scale: float,
) -> None:
    """Barycentric depth rasterisation of one ``(u, v, z)`` triangle in original-pixel coordinates."""
    work = np.array(triangle, dtype=np.float64, copy=True)
    work[:, 0] *= scale
    work[:, 1] *= scale
    x = work[:, 0]
    y = work[:, 1]
    z = work[:, 2]
    height, width = depth_buffer.shape
    min_x = max(0, int(math.floor(float(x.min()))))
    max_x = min(width - 1, int(math.ceil(float(x.max()))))
    min_y = max(0, int(math.floor(float(y.min()))))
    max_y = min(height - 1, int(math.ceil(float(y.max()))))
    if max_x < min_x or max_y < min_y:
        return

    denominator = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
    if abs(denominator) <= 1e-12:
        return
    xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
    ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
    px, py = np.meshgrid(xs, ys)

    w0 = ((y[1] - y[2]) * (px - x[2]) + (x[2] - x[1]) * (py - y[2])) / denominator
    w1 = ((y[2] - y[0]) * (px - x[2]) + (x[0] - x[2]) * (py - y[2])) / denominator
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
    if not inside.any():
        return
    depth = w0 * z[0] + w1 * z[1] + w2 * z[2]
    existing = depth_buffer[min_y : max_y + 1, min_x : max_x + 1]
    update = inside & (depth < existing - 1e-9)
    if not update.any():
        return
    existing[update] = depth[update]
    element_region = element_buffer[min_y : max_y + 1, min_x : max_x + 1]
    element_region[update] = element_index


def _element_id_lookup(geometry: Any) -> tuple[list[str], dict[str, int]]:
    element_ids: list[str] = []
    lookup: dict[str, int] = {}
    for raw in getattr(geometry, "face_element_id", []) or []:
        element_id = str(raw)
        if element_id not in lookup:
            lookup[element_id] = len(element_ids)
            element_ids.append(element_id)
    return element_ids, lookup


def _as_list(value: Any) -> list[Any]:
    return list(value) if value is not None else []


def project_geometry(
    geometry: Any, view: Any, *, depth: Any = None, scale: float = 0.4
) -> ProjectedGeometry:
    """Project a :class:`ModelGeometry` through one camera, with near/edge clipping and depth states."""
    camera = _camera_of(view)
    width = int(camera.width)
    height = int(camera.height)
    work_scale = min(float(scale), WORK_MAX_PX / float(max(width, height, 1)))
    work_scale = max(work_scale, 1e-9)
    work_w = max(1, int(round(width * work_scale)))
    work_h = max(1, int(round(height * work_scale)))

    depth_buffer = np.full((work_h, work_w), np.inf, dtype=np.float32)
    element_buffer = np.full((work_h, work_w), -1, dtype=np.int32)
    element_ids, element_lookup = _element_id_lookup(geometry)

    faces = np.asarray(
        getattr(geometry, "faces", np.empty((0, 3, 3))), dtype=np.float64
    )
    face_count = int(faces.shape[0]) if faces.ndim == 3 else 0
    face_ids = _as_list(getattr(geometry, "face_element_id", []))

    for face_index in range(face_count):
        element_id = str(face_ids[face_index]) if face_index < len(face_ids) else ""
        element_index = element_lookup.get(element_id, -1)
        camera_triangle = _camera_coords(camera, faces[face_index])
        if np.any(camera_triangle[:, 2] < NEAR):
            polygon = _clip_polygon_near(camera_triangle)
            if polygon is None:
                continue
        else:
            polygon = camera_triangle
        projected = _project_camera(camera, polygon)
        for corner in range(1, len(projected) - 1):
            _rasterise_triangle(
                np.asarray([projected[0], projected[corner], projected[corner + 1]]),
                element_index,
                depth_buffer,
                element_buffer,
                work_scale,
            )

    depth_array: np.ndarray | None = None
    if depth is not None:
        if isinstance(depth, (str, Path)):
            depth_array = cameras.read_depth(Path(depth))
        else:
            depth_array = np.asarray(depth)
        if depth_array is not None and depth_array.ndim > 2:
            depth_array = depth_array[..., 0]

    edges = np.asarray(
        getattr(geometry, "edges", np.empty((0, 2, 3))), dtype=np.float64
    )
    edge_count = int(edges.shape[0]) if edges.ndim == 3 else 0
    edge_ids = _as_list(getattr(geometry, "edge_element_id", []))
    edge_types = _as_list(getattr(geometry, "edge_element_type", []))
    edge_kinds = _as_list(getattr(geometry, "edge_kind", []))

    projected_edges: list[ProjectedEdge] = []
    for edge_index in range(edge_count):
        world_start = np.asarray(edges[edge_index, 0], dtype=np.float64)
        world_end = np.asarray(edges[edge_index, 1], dtype=np.float64)
        clipped = _clip_segment_near(
            _camera_coords(camera, world_start[None, :])[0],
            _camera_coords(camera, world_end[None, :])[0],
        )
        if clipped is None:
            continue
        camera_start, camera_end = clipped
        start_projected = _project_camera(camera, camera_start[None, :])[0]
        end_projected = _project_camera(camera, camera_end[None, :])[0]
        rect = _clip_segment_rect(
            float(start_projected[0]),
            float(start_projected[1]),
            float(end_projected[0]),
            float(end_projected[1]),
            float(width),
            float(height),
        )
        if rect is None:
            continue
        t0, t1 = rect
        # Liang-Barsky parameters run linearly along the *projected* segment; under perspective the
        # camera-space parameter is the inverse-depth weighted variant below.  Mapping it back keeps the
        # stored endpoints identical to the clipped 2D endpoints (no endpoint drift on partially clipped edges).
        z_start = float(camera_start[2])
        z_end = float(camera_end[2])
        if z_start > 0.0 and z_end > 0.0 and abs(z_start - z_end) > 1e-12:
            inv_start = 1.0 / z_start
            inv_end = 1.0 / z_end

            def to_camera_param(value: float) -> float:
                denominator = (1.0 - value) * inv_start + value * inv_end
                return (value * inv_end) / denominator if denominator else value

            t0 = to_camera_param(t0)
            t1 = to_camera_param(t1)
        segment = camera_end - camera_start
        camera_start = camera_start + t0 * segment
        camera_end = camera_start + (t1 - t0) * segment
        # Recompute the exact endpoints for the stored original-pixel span.
        start_projected = _project_camera(camera, camera_start[None, :])[0]
        end_projected = _project_camera(camera, camera_end[None, :])[0]
        u0, v0 = float(start_projected[0]), float(start_projected[1])
        u1, v1 = float(end_projected[0]), float(end_projected[1])
        length_px = math.hypot(u1 - u0, v1 - v0)
        sample_count = max(2, min(64, int(math.ceil(length_px / 8.0))))

        ts = np.linspace(0.0, 1.0, sample_count)
        cam_samples = (
            camera_start[None, :] + ts[:, None] * (camera_end - camera_start)[None, :]
        )
        projected = _project_camera(camera, cam_samples)
        us = projected[:, 0]
        vs = projected[:, 1]
        zs = projected[:, 2]

        wu = np.floor(us * work_scale + 0.5).astype(np.int64)
        wv = np.floor(vs * work_scale + 0.5).astype(np.int64)
        in_buffer = (wu >= 0) & (wu < work_w) & (wv >= 0) & (wv < work_h)
        model_depth = np.full(len(ts), np.inf, dtype=np.float64)
        if in_buffer.any():
            model_depth[in_buffer] = depth_buffer[wv[in_buffer], wu[in_buffer]]

        measured = np.zeros(len(ts), dtype=np.float64)
        if depth_array is not None and depth_array.size:
            dh, dw = depth_array.shape[:2]
            if dw > 0 and dh > 0:
                du = np.clip(
                    np.floor(us * dw / float(width)).astype(np.int64), 0, dw - 1
                )
                dv = np.clip(
                    np.floor(vs * dh / float(height)).astype(np.int64), 0, dh - 1
                )
                measured = np.asarray(depth_array[dv, du], dtype=np.float64)
                measured = np.where(
                    np.isfinite(measured) & (measured > 0), measured, 0.0
                )

        scene_tolerance = ABS_TOL + REL_TOL * zs
        model_tolerance = MODEL_ABS_TOL + MODEL_REL_TOL * zs
        scene_hidden = (measured > 0) & (measured < zs - scene_tolerance)
        model_hidden = (
            (~scene_hidden)
            & np.isfinite(model_depth)
            & (model_depth > 0)
            & (model_depth < zs - model_tolerance)
        )
        states = np.where(
            scene_hidden,
            STATE_SCENE,
            np.where(model_hidden, STATE_MODEL, STATE_VISIBLE),
        )

        samples = tuple(
            EdgeSample(
                t=float(ts[index]),
                u=float(us[index]),
                v=float(vs[index]),
                z=float(zs[index]),
                depth=float(measured[index]),
                state=str(states[index]),
            )
            for index in range(len(ts))
        )
        projected_edges.append(
            ProjectedEdge(
                element_id=str(edge_ids[edge_index])
                if edge_index < len(edge_ids)
                else "",
                element_type=str(edge_types[edge_index])
                if edge_index < len(edge_types)
                else "",
                edge_kind=str(edge_kinds[edge_index])
                if edge_index < len(edge_kinds)
                else "",
                u0=u0,
                v0=v0,
                u1=u1,
                v1=v1,
                samples=samples,
            )
        )

    return ProjectedGeometry(
        view=view,
        width=width,
        height=height,
        work_width=work_w,
        work_height=work_h,
        scale=work_scale,
        edges=projected_edges,
        depth_buffer=depth_buffer,
        element_buffer=element_buffer,
        element_ids=element_ids,
        face_count=face_count,
    )


# ----------------------------------------------------------------------------------------------------------- visibility
def visibility_cache_path(project: Path | str, key: str) -> Path:
    return Path(project).joinpath(*VISIBILITY_DIRECTORY) / f"visibility_{key}.json"


def _view_depth_path(view: Any) -> Path | None:
    value = getattr(view, "depth_path", None)
    return Path(value) if value is not None else None


def _visibility_key(geometry: Any, views: list[Any]) -> str:
    digest = hashlib.sha1()
    digest.update(VISIBILITY_VERSION.encode("utf-8"))

    def add_array(name: str, value: Any) -> None:
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(array.tobytes())

    add_array("faces", getattr(geometry, "faces", np.empty((0,))))
    add_array("edges", getattr(geometry, "edges", np.empty((0,))))
    for name in (
        "face_element_id",
        "face_element_type",
        "face_kind",
        "edge_element_id",
        "edge_element_type",
        "edge_kind",
    ):
        values = [str(value) for value in (_as_list(getattr(geometry, name, [])))]
        digest.update(name.encode("utf-8"))
        digest.update(json.dumps(values, ensure_ascii=False).encode("utf-8"))

    for view in views:
        digest.update(str(getattr(view, "name", "")).encode("utf-8"))
        digest.update(
            np.ascontiguousarray(
                np.asarray(
                    getattr(view, "rotation", np.zeros((3, 3))), dtype=np.float64
                )
            ).tobytes()
        )
        digest.update(
            np.ascontiguousarray(
                np.asarray(getattr(view, "translation", np.zeros(3)), dtype=np.float64)
            ).tobytes()
        )
        intrinsics = [
            float(getattr(view, "fx", 0.0)),
            float(getattr(view, "fy", 0.0)),
            float(getattr(view, "cx", 0.0)),
            float(getattr(view, "cy", 0.0)),
            int(getattr(view, "width", 0)),
            int(getattr(view, "height", 0)),
        ]
        digest.update(json.dumps(intrinsics).encode("utf-8"))
        depth_path = _view_depth_path(view)
        if depth_path is None:
            digest.update(b"depth:none")
        else:
            try:
                stat = depth_path.stat()
                digest.update(
                    f"depth:{depth_path}:{stat.st_mtime_ns}:{stat.st_size}".encode(
                        "utf-8"
                    )
                )
            except OSError:
                digest.update(f"depth:{depth_path}:missing".encode("utf-8"))
    return digest.hexdigest()


def _load_visibility_cache(path: Path) -> dict[str, list[tuple[str, float]]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != VISIBILITY_VERSION:
        return None
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return None
    result: dict[str, list[tuple[str, float]]] = {}
    for element_id, pairs in entries.items():
        converted: list[tuple[str, float]] = []
        if isinstance(pairs, list):
            for pair in pairs:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    try:
                        converted.append((str(pair[0]), float(pair[1])))
                    except (TypeError, ValueError):
                        continue
        result[str(element_id)] = converted
    return result


def _write_visibility_cache(
    path: Path, key: str, entries: dict[str, list[tuple[str, float]]]
) -> None:
    payload = {
        "version": VISIBILITY_VERSION,
        "key": key,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entries": {
            element_id: [[name, float(share)] for name, share in pairs]
            for element_id, pairs in entries.items()
        },
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(path)
    except (OSError, TypeError, ValueError):
        return


def visibility_index(
    geometry: Any,
    views: list[Any],
    *,
    project: Path | str | None = None,
    force: bool = False,
    depth_maps: dict[str, np.ndarray] | None = None,
) -> dict[str, list[tuple[str, float]]]:
    """Per element the ``(view.name, visible_share)`` list over all views; optionally cached under the project."""
    key = _visibility_key(geometry, views)
    cache_path = visibility_cache_path(project, key) if project is not None else None
    if cache_path is not None and not force:
        cached = _load_visibility_cache(cache_path)
        if cached is not None:
            return cached

    element_ids = [str(value) for value in getattr(geometry, "element_index", {})]
    entries: dict[str, list[tuple[str, float]]] = {
        element_id: [] for element_id in element_ids
    }
    for view in views:
        name = str(getattr(view, "name", ""))
        if depth_maps is not None:
            depth = depth_maps.get(name)
        else:
            depth = cameras.read_depth(_view_depth_path(view))
        projected = project_geometry(geometry, view, depth=depth)
        shares = projected.element_visible_share()
        for element_id in element_ids:
            entries[element_id].append(
                (name, round(float(shares.get(element_id, 0.0)), 4))
            )

    if cache_path is not None:
        _write_visibility_cache(cache_path, key, entries)
    return entries


__all__ = [
    "ABS_TOL",
    "EdgeSample",
    "NEAR",
    "PhotoView",
    "ProjectedEdge",
    "ProjectedGeometry",
    "REL_TOL",
    "STATE_MODEL",
    "STATE_SCENE",
    "STATE_VISIBLE",
    "VISIBILITY_VERSION",
    "load_views",
    "project_geometry",
    "project_points",
    "resolve_image_path",
    "select_views",
    "visibility_cache_path",
    "visibility_index",
]
