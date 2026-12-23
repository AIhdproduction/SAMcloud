# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Object-centred oblique perspective views of one object, rendered from the source photos (360 cubemap faces).

The six cubemap faces of a 360 frame share one camera centre: a virtual pinhole camera at that centre looking at the
object (field of view fitted to the object) is rendered pixel by pixel from the face that sees each ray most centrally
-- the object is never cut at a cube face edge.  Plain photo projects have one "face" per frame (pixels outside the
photo stay black).  Frames are chosen by: distance, an oblique look down onto the object (not straight down, not from
below), how much of the object is visible (z-buffer of the rest of the cloud: walls, furniture in front) and different
directions around the object.  All geometry in the camera (COLMAP) frame, metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.core.images import read_stored

MIN_DISTANCE_M = 0.7
MAX_DISTANCE_M = 6.0
ELEVATION_DEG = (5.0, 60.0)  # camera above the object centre, looking down
MIN_VISIBLE = 0.55
MIN_AZIMUTH_GAP_DEG = 35.0
RENDER_PX = 640
FILL = 0.72  # share of the picture the object's bounding sphere fills
ZBUFFER_SCALE = 0.25
OCCLUSION_TOL_M = 0.06


@dataclass
class Frame:
    key: str
    centre: np.ndarray
    faces: list[Any] = field(default_factory=list)  # class_audit View objects


@dataclass
class ObjectView:
    frame: Frame
    camera: Any  # virtual View
    image: np.ndarray | None  # BGR render
    valid: np.ndarray | None  # pixels covered by a face
    visible: np.ndarray  # mask over the object samples: visible in this view
    uv: np.ndarray  # projected object samples (pixels)
    elevation_deg: float
    azimuth_deg: float
    distance_m: float
    score: float


def group_frames(views: list[Any]) -> list[Frame]:
    """Views with the same file name in different face folders (front/.., back/..) form one 360 frame."""
    frames: dict[str, Frame] = {}
    for view in views:
        name = str(view.name).replace("\\", "/")
        key = name.rsplit("/", 1)[-1] if "/" in name else name
        frame = frames.get(key)
        if frame is None:
            frame = frames[key] = Frame(key, np.asarray(view.center, float))
        frame.faces.append(view)
    for frame in frames.values():
        frame.centre = np.mean([np.asarray(face.center, float) for face in frame.faces], axis=0)
    return list(frames.values())


def virtual_camera(eye: np.ndarray, target: np.ndarray, radius: float, size: int = RENDER_PX) -> Any:
    from samcloud.tools.class_audit.cameras import look_at

    distance = max(float(np.linalg.norm(target - eye)), 1e-3)
    fov = math.degrees(2.0 * math.atan(min(radius / distance, 0.95) / FILL))
    up = (0.0, 0.0, 1.0) if _up_axis_is_z() else (0.0, -1.0, 0.0)
    return look_at(eye, target, up, float(np.clip(fov, 25.0, 100.0)), size, size, "virtual")


def _up_axis_is_z() -> bool:
    return True  # SAMcloud clouds are gravity aligned with +Z up (camera frame of COLMAP after alignment)


def render(frame: Frame, camera: Any, read_image) -> tuple[np.ndarray, np.ndarray]:
    """BGR render of the virtual ``camera`` from the faces of ``frame`` (``read_image(view) -> BGR | None``)."""
    import cv2

    h, w = camera.height, camera.width
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack(((u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, np.ones_like(u)), axis=-1).reshape(-1, 3)
    world = rays @ camera.rotation  # R^T d for every ray (rows)
    world /= np.linalg.norm(world, axis=1, keepdims=True)
    best = np.full(len(world), -np.inf)
    choice = np.full(len(world), -1)
    maps: list[tuple[np.ndarray, np.ndarray]] = []
    for index, face in enumerate(frame.faces):
        local = world @ np.asarray(face.rotation, float).T
        z = local[:, 2]
        safe = np.where(z > 1e-6, z, np.inf)
        fu = face.fx * local[:, 0] / safe + face.cx
        fv = face.fy * local[:, 1] / safe + face.cy
        inside = (z > 1e-6) & (fu >= -1.0) & (fu <= face.width) & (fv >= -1.0) & (fv <= face.height)
        better = inside & (z > best)
        best[better] = z[better]
        choice[better] = index
        maps.append((fu.astype(np.float32).reshape(h, w), fv.astype(np.float32).reshape(h, w)))
    image = np.zeros((h, w, 3), np.uint8)
    choice = choice.reshape(h, w)
    for index, face in enumerate(frame.faces):
        mask = choice == index
        if not mask.any():
            continue
        source = read_image(face)
        if source is None:
            choice[mask] = -1
            continue
        sx, sy = face.width / source.shape[1], face.height / source.shape[0]
        warped = cv2.remap(source, maps[index][0] / sx, maps[index][1] / sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        image[mask] = warped[mask]
    return image, choice >= 0


class PrivateSource:
    """Pixelated source images and their privacy rasters, from the project's privacy masks (built on demand)."""

    def __init__(self, project: Path | str) -> None:
        from samcloud.tools.class_audit.common import project_layout

        self._project = Path(project)
        self._layout = project_layout(self._project)
        self._cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}

    def _read(self, view: Any) -> tuple[np.ndarray, np.ndarray] | None:
        from samcloud.assistant.visual.privacy_masks import apply_privacy, masked_pixels

        name = str(view.name)
        if name not in self._cache:
            path = self._layout.image_path(name)
            source = None if path is None else masked_pixels(self._project, path)
            self._cache[name] = None if source is None else (apply_privacy(*source), source[1])
        return self._cache[name]

    def render(self, frame: Frame, camera: Any) -> tuple[np.ndarray, np.ndarray] | None:
        """(pixelated BGR render, privacy raster) of :func:`render`; ``None`` when a photo in it has no valid mask.

        The raster holds the widened regions of :func:`privacy_regions`, taken in the photo and not in the render:
        exactly the pixels that are pixelated."""
        from samcloud.assistant.visual.privacy_masks import MASK_PERSON, MASK_PLATE, MASK_SCREEN, ensure_privacy_masks, privacy_regions

        faces: list[Any] = []
        render(frame, camera, faces.append)  # only the photos this view really shows
        ensure_privacy_masks(self._project, [str(face.name) for face in faces])
        if not faces or any(self._read(face) is None for face in faces):
            return None
        raster = np.zeros((camera.height, camera.width), np.uint8)
        regions = {str(face.name): privacy_regions(self._read(face)[1]) for face in faces}
        for value in (MASK_SCREEN, MASK_PLATE, MASK_PERSON):  # the person wins
            def region(face: Any, value: int = value) -> np.ndarray:
                found = regions[str(face.name)].get(value)
                return np.zeros((*self._read(face)[1].shape, 3), np.uint8) if found is None else np.dstack([found * np.uint8(255)] * 3)

            layer, _valid = render(frame, camera, region)
            raster[layer[..., 0] > 0] = value
        return render(frame, camera, lambda face: self._read(face)[0])[0], raster


def visible_samples(camera: Any, samples: np.ndarray, occluders: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(visible mask, uv) of ``samples`` in ``camera``: inside the picture and not behind the occluder cloud."""
    from samcloud.tools.class_audit.cameras import project_np, zbuffer

    u, v, z = project_np(camera, samples)
    inside = (z > 0.05) & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    if len(occluders):
        ou, ov, oz = project_np(camera, occluders)
        front = oz > 0.05
        depth, _ = zbuffer(ou[front], ov[front], oz[front], camera.width, camera.height, scale=ZBUFFER_SCALE, splat=3)
        cu = np.clip((u * ZBUFFER_SCALE).astype(np.int64), 0, depth.shape[1] - 1)
        cv = np.clip((v * ZBUFFER_SCALE).astype(np.int64), 0, depth.shape[0] - 1)
        inside &= z <= depth[cv, cu] + OCCLUSION_TOL_M + 0.02 * z
    return inside, np.column_stack((u, v))


def candidate_views(frames: list[Frame], samples: np.ndarray, occluders: np.ndarray, *, limit: int = 12,
                    size: int = RENDER_PX) -> list[ObjectView]:
    """Scored oblique views (not rendered yet), best first, spread around the object."""
    centre = np.median(samples, axis=0)
    radius = float(np.percentile(np.linalg.norm(samples - centre, axis=1), 95)) + 0.05
    near = occluders[np.linalg.norm(occluders - centre, axis=1) < MAX_DISTANCE_M + 1.0] if len(occluders) else occluders
    scored: list[ObjectView] = []
    for frame in frames:
        offset = frame.centre - centre
        distance = float(np.linalg.norm(offset))
        if not MIN_DISTANCE_M + radius * 0.5 <= distance <= MAX_DISTANCE_M:
            continue
        elevation = math.degrees(math.asin(np.clip(offset[2] / max(distance, 1e-9), -1.0, 1.0)))
        if not ELEVATION_DEG[0] <= elevation <= ELEVATION_DEG[1]:
            continue
        camera = virtual_camera(frame.centre, centre, radius, size)
        visible, uv = visible_samples(camera, samples, near)
        share = float(visible.mean())
        if share < MIN_VISIBLE:
            continue
        angle = 1.0 if 15.0 <= elevation <= 45.0 else 0.8
        score = share * angle / (1.0 + 0.15 * distance)
        azimuth = math.degrees(math.atan2(offset[1], offset[0]))
        scored.append(ObjectView(frame, camera, None, None, visible, uv, elevation, azimuth, distance, score))
    scored.sort(key=lambda view: -view.score)
    chosen: list[ObjectView] = []
    for view in scored:
        if all(abs((view.azimuth_deg - other.azimuth_deg + 180.0) % 360.0 - 180.0) >= MIN_AZIMUTH_GAP_DEG for other in chosen):
            chosen.append(view)
        if len(chosen) >= limit:
            break
    return chosen


def image_reader(project: Path | str):
    """``read(view) -> BGR`` for the project's source images (cached per call site)."""
    import cv2

    from samcloud.tools.class_audit.common import project_layout

    layout = project_layout(Path(project))
    cache: dict[str, np.ndarray | None] = {}

    def read(view: Any) -> np.ndarray | None:
        name = str(view.name)
        if name not in cache:
            path = layout.image_path(name)
            cache[name] = None if path is None else read_stored(path)
        return cache[name]

    return read
