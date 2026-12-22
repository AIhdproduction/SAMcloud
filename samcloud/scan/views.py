# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Ring layout ported from our own project Nomivox, commit 8ad43b41.
"""Perspective views of one spherical or pinhole E57 image. The image and the written camera pose use the same rotation."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from samcloud.acquisition.panorama import CUBEMAP_FACE_NAMES, native_face_size
from samcloud.colmap.alignment import cubemap_rig_from_camera_rotations
from samcloud.engine.colmap_model import qvec2rotmat

from .cameras import Camera

VIEW_PLANS = ("cubemap", "rings")
CAMERA_KINDS = ("sphericalRepresentation", "pinholeRepresentation")
# (pitch, number of views, field of view) in degrees. E57 yaw turns counter-clockwise around +z.
_RINGS = ((0, 8, 95), (50, 4, 95), (-50, 4, 95), (90, 1, 95), (-10, 8, 50))
# Spherical E57 image frame (x forward, y left, z up) from the cubemap rig frame (x right, y down, z forward).
_E57_FROM_RIG = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


@dataclass(frozen=True)
class View:
    """A square pinhole view; ``rotation`` maps its axes (x right, y down, z forward) to the E57 image frame."""

    id: str
    rotation: np.ndarray
    fov: float
    size: int

    @property
    def focal(self) -> float:
        return self.size / (2 * math.tan(math.radians(self.fov) / 2))

    def rays(self, size: int, rows: slice = slice(None)) -> np.ndarray:
        """Directions (z = 1 in the view) through the pixel centres of a ``size`` px raster, in the E57 image frame."""
        axis = ((np.arange(size) + .5) * 2 / size - 1) * math.tan(math.radians(self.fov) / 2)
        x, y = np.meshgrid(axis, axis[rows])
        return np.stack((x, y, np.ones_like(x)), axis=-1) @ self.rotation.T

    def project(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel (COLMAP convention: first pixel centre at 0.5), z depth and inside flag of E57 image frame points."""
        local = np.asarray(xyz) @ self.rotation.astype(np.asarray(xyz).dtype)
        depth = local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = local[:, :2] / depth[:, None] * self.focal + self.size / 2
        return uv, depth, (depth > 0) & ((uv >= 0) & (uv < self.size)).all(axis=1)


def cube_rotations() -> dict[str, np.ndarray]:
    rotations = cubemap_rig_from_camera_rotations()
    return {name: np.rint(_E57_FROM_RIG @ qvec2rotmat(rotations[name])) for name in CUBEMAP_FACE_NAMES}


def plan_views(camera: Camera, plan: str = "cubemap") -> list[View]:
    """The views of one image at its native resolution; a pinhole image is one view in every plan."""
    if plan not in VIEW_PLANS:
        raise ValueError(f"Unknown view plan: {plan}")
    if camera.kind not in CAMERA_KINDS:
        raise ValueError(f"Views need a spherical or pinhole image, not {camera.kind}")
    if camera.kind == "pinholeRepresentation":
        # Square around the optical axis, so an off-centre principal point leaves a black margin.
        p = camera.params
        x, y = p["principalPointX"], p["principalPointY"]
        if not (0 <= x <= camera.width and 0 <= y <= camera.height):
            raise ValueError("The principal point lies outside the pinhole image")
        half = max(max(x, camera.width - x) * p["pixelWidth"], max(y, camera.height - y) * p["pixelHeight"])
        # The E57 pinhole frame has x right, y up and z backwards.
        return [View("pinhole", np.diag([1., -1., -1.]), math.degrees(2 * math.atan(half / p["focalLength"])),
                     round(2 * half / min(p["pixelWidth"], p["pixelHeight"])))]
    sampling = min(camera.params["pixelWidth"], camera.params["pixelHeight"])
    if plan == "cubemap":
        size = native_face_size(round(2 * math.pi / sampling))
        return [View(name, rotation, 90., size) for name, rotation in cube_rotations().items()]
    views = []
    for pitch, count, fov in _RINGS:
        for index in range(count):
            yaw, tilt = 2 * math.pi * index / count, math.radians(pitch)
            forward = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), math.sin(tilt)])
            right = np.array([math.sin(yaw), -math.cos(yaw), 0.])
            down = np.cross(forward, right)
            size = round(2 * math.tan(math.radians(fov) / 2) / sampling)
            views.append(View(f"view_{len(views):02d}", np.column_stack((right, down, forward)), float(fov), size))
    return views


def render_view(padded: np.ndarray, camera: Camera, view: View, band: int = 512) -> np.ndarray:
    """Sample ``pad_image(image, camera)`` bilinearly; directions outside a partial panorama stay black."""
    result = np.zeros((view.size, view.size, 3), np.uint8)
    for start in range(0, view.size, band):
        rays = view.rays(view.size, slice(start, start + band))
        uv, _, valid = camera.project(rays.reshape(-1, 3))
        # E57 pixel (0, 0) spans 0..1 and remap addresses pixel centres; the padding shifts by one pixel.
        uv = (uv + .5).astype(np.float32).reshape(*rays.shape[:2], 2)
        part = cv2.remap(padded, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        part[~valid.reshape(part.shape[:2])] = 0
        result[start:start + band] = part
    return result


def pad_image(image: np.ndarray, camera: Camera) -> np.ndarray:
    """One pixel of margin: the opposite edge across the seam, the edge itself elsewhere."""
    image = cv2.copyMakeBorder(image, 1, 1, 0, 0, cv2.BORDER_REPLICATE)
    return cv2.copyMakeBorder(image, 0, 0, 1, 1, cv2.BORDER_WRAP if camera.wraps else cv2.BORDER_REPLICATE)


def image_covers(camera: Camera, mask: np.ndarray | None, xyz: np.ndarray) -> np.ndarray:
    """True where the image shows the E57 image frame point and ``imageMask`` (nonzero = valid) does not exclude it.

    ``mask`` must be eroded by ``shrink_mask``, so no colour is interpolated from an excluded pixel.
    """
    uv, _, valid = camera.project(xyz)
    if mask is not None:
        column, row = np.where(valid[:, None], uv, 0).astype(np.int64).T
        valid &= mask[row, column] > 0
    return valid


def shrink_mask(mask: np.ndarray, camera: Camera) -> np.ndarray:
    valid = pad_image((mask > 0).astype(np.uint8), camera)
    return cv2.erode(valid, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
