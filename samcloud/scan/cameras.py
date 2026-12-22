# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Ported from our own project Nomivox, commit 8ad43b41.
"""Camera equations from the E57 committee's coordinate-system guide."""

from dataclasses import dataclass
import math

import numpy as np


def pose_status(pose: dict | None) -> str:
    """Validate one E57 pose without assigning semantics to a missing pose."""
    if pose is None:
        return "missing"
    try:
        q = np.array([pose["rotation"][key] for key in ("w", "x", "y", "z")], np.float64)
        t = np.array([pose["translation"][key] for key in "xyz"], np.float64)
    except (KeyError, TypeError, ValueError):
        return "invalid"
    # Some exporters round the quaternion; Pose.from_dict normalises what passes here.
    return "valid" if np.isfinite(t).all() and np.isfinite(q).all() and abs(np.linalg.norm(q)-1) <= 1e-3 else "invalid"


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def from_dict(cls, value: dict):
        if pose_status(value) != "valid":
            raise ValueError("A finite unit-quaternion pose is required")
        q = np.array([value["rotation"][k] for k in ("w", "x", "y", "z")], np.float64)
        w, x, y, z = q / np.linalg.norm(q)
        matrix = np.array([[1-2*y*y-2*z*z, 2*x*y-2*z*w, 2*x*z+2*y*w],
                           [2*x*y+2*z*w, 1-2*x*x-2*z*z, 2*y*z-2*x*w],
                           [2*x*z-2*y*w, 2*y*z+2*x*w, 1-2*x*x-2*y*y]], np.float64)
        return cls(matrix, np.array([value["translation"][k] for k in "xyz"], np.float64))

    def to_world(self, local):
        return np.asarray(local, np.float64) @ self.rotation.T + self.translation

    def from_world(self, world):
        return (np.asarray(world, np.float64) - self.translation) @ self.rotation


def scan_origin(metadata: dict) -> np.ndarray | None:
    """Return the declared scanner position, independently of orientation.

    Some existing inspection reports retain only ``pose.translation``.  That
    is sufficient for distance reporting, but not for transforming points, so
    ``scan_pose`` deliberately remains stricter.
    """
    try:
        origin = np.asarray([metadata["pose"]["translation"][key] for key in "xyz"], np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    return origin if np.isfinite(origin).all() else None


def scan_pose(metadata: dict) -> Pose:
    """Return a scan transform, using E57's implicit identity for no pose.

    A missing ``data3D.pose`` means that its point coordinates are already in
    file/world coordinates. It deliberately does not imply a scanner origin.
    """
    if not isinstance(metadata, dict):
        raise ValueError("Scan metadata must be a dictionary")
    value = metadata.get("pose")
    if value is None:
        return Pose(np.eye(3, dtype=np.float64), np.zeros(3, np.float64))
    return Pose.from_dict(value)


def scan_to_camera(local, scan: Pose, camera: Pose):
    # Subtract the large origins first; never cast georeferenced coordinates to float32.
    return np.asarray(local, np.float64) @ (scan.rotation.T @ camera.rotation) + (scan.translation - camera.translation) @ camera.rotation


@dataclass(frozen=True)
class Camera:
    kind: str
    params: dict

    def __post_init__(self):
        requirements = {
            "sphericalRepresentation": ("pixelWidth", "pixelHeight"),
            "pinholeRepresentation": ("pixelWidth", "pixelHeight", "focalLength", "principalPointX", "principalPointY"),
            "cylindricalRepresentation": ("pixelWidth", "pixelHeight", "radius", "principalPointY")}
        if self.kind not in requirements:
            raise ValueError(f"No projectable camera model: {self.kind}")
        keys = ("imageWidth", "imageHeight", *requirements[self.kind])
        if any(k not in self.params or not math.isfinite(self.params[k]) for k in keys):
            raise ValueError("Missing or nonfinite projection parameters")
        positive = [k for k in keys if not k.startswith("principal")]
        if any(self.params[k] <= 0 for k in positive):
            raise ValueError("Camera dimensions and sampling parameters must be positive")

    @property
    def width(self):
        return int(self.params["imageWidth"])

    @property
    def height(self):
        return int(self.params["imageHeight"])

    @property
    def wraps(self):
        return self.kind != "pinholeRepresentation" and abs(self.width * self.params["pixelWidth"] - 2*np.pi) < 1e-6

    def project(self, xyz):
        xyz = np.asarray(xyz, np.float64)
        x, y, z = xyz.T
        p = self.params
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.kind == "sphericalRepresentation":
                depth = np.linalg.norm(xyz, axis=1)
                u = self.width/2 - np.arctan2(y, x) / p["pixelWidth"]
                v = self.height/2 - np.arctan2(z, np.hypot(x, y)) / p["pixelHeight"]
            elif self.kind == "cylindricalRepresentation":
                depth = np.hypot(x, y)
                u = self.width/2 - np.arctan2(y, x) / p["pixelWidth"]
                v = p["principalPointY"] - z * p["radius"] / (depth*p["pixelHeight"])
            else:
                # The guide's figure shows x right, y up, z backwards and row 0 at the top. Its formula for the row
                # has the opposite sign, which contradicts the figure and would mirror the picture vertically.
                depth = -z
                u = p["principalPointX"] - x/z*p["focalLength"]/p["pixelWidth"]
                v = p["principalPointY"] + y/z*p["focalLength"]/p["pixelHeight"]
        if self.wraps:
            u = u % self.width
        uv = np.column_stack((u, v))
        valid = np.isfinite(uv).all(axis=1) & np.isfinite(depth) & (depth > 0)
        valid &= (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return uv, depth, valid

    def rays(self, uv):
        uv = np.asarray(uv, np.float64)
        p = self.params
        if self.kind == "pinholeRepresentation":
            rays = np.column_stack(((uv[:, 0] - p["principalPointX"])*p["pixelWidth"]/p["focalLength"],
                                    (p["principalPointY"] - uv[:, 1])*p["pixelHeight"]/p["focalLength"],
                                    -np.ones(len(uv))))
        else:
            theta = (self.width/2 - uv[:, 0])*p["pixelWidth"]
            if self.kind == "sphericalRepresentation":
                phi = (self.height/2 - uv[:, 1])*p["pixelHeight"]
                rays = np.column_stack((np.cos(phi)*np.cos(theta), np.cos(phi)*np.sin(theta), np.sin(phi)))
            else:
                rays = np.column_stack((np.cos(theta), np.sin(theta),
                                        (p["principalPointY"] - uv[:, 1])*p["pixelHeight"]/p["radius"]))
        return rays / np.linalg.norm(rays, axis=1)[:, None]
