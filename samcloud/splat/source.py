# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read-only access to what the splat step needs from a finished project: cameras, photos, clouds, scale."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.acquisition.scan import is_scan
from samcloud.core.configuration import load_yaml
from samcloud.core.project_manager import PROJECT_FILENAME
from samcloud.core.sparse_model import resolve_sparse_model


class SplatError(RuntimeError):
    """A problem with a message key for the app."""

    def __init__(self, key: str, message: str) -> None:
        super().__init__(message)
        self.key = key


@dataclass(frozen=True)
class Photo:
    name: str
    image_id: int
    camera_id: int
    quat_wxyz: tuple[float, float, float, float]
    pose: np.ndarray  # 3 x 4, camera from world

    @property
    def centre(self) -> np.ndarray:
        return -self.pose[:, :3].T @ self.pose[:, 3]

    @property
    def forward(self) -> np.ndarray:
        return self.pose[2, :3]


@dataclass(frozen=True)
class Cameras:
    """Pinhole cameras ``{id: (width, height, fx, fy, cx, cy)}`` and the photos sorted by name."""

    table: dict[int, tuple]
    photos: list[Photo]
    points: np.ndarray  # tie points

    @property
    def centres(self) -> np.ndarray:
        return np.array([photo.centre for photo in self.photos])


def load_project(project_dir: Path) -> dict[str, Any]:
    path = Path(project_dir) / PROJECT_FILENAME
    if not path.is_file():
        raise SplatError("splat.error.no_project", f"Not a SAMcloud project: {project_dir}")
    project = load_yaml(path)
    if is_scan(project):
        raise SplatError("splat.error.scan", "A laser scan project has no photos for a splat")
    return project


def is_indoor(project: dict[str, Any]) -> bool:
    return ((project.get("settings") or {}).get("classification") or {}).get("class_set") == "indoor"


CAMERA_HEIGHT_M, AERIAL_HEIGHT_M = 1.6, 30.0


def units_per_metre(project_dir: Path, cameras: Cameras, cloud: np.ndarray) -> float:
    """Cloud units per metre: 1 when metric, else the known or estimated scale. Right after the dense cloud there is
    no estimate yet: then the capture height over the ground tells it (hand-held 1.6 m, looking down from the air 30 m)."""
    from samcloud.core.metric_scale import metric_scale_decision
    from samcloud.splat.views import floor_below

    decision = metric_scale_decision(project_dir, with_estimate=True)
    if decision.units_per_metre:
        return float(decision.units_per_metre)
    if decision.metric:
        return 1.0
    centres = cameras.centres[:: max(1, len(cameras.photos) // 200)]
    looking_down = np.mean([photo.forward[2] for photo in cameras.photos]) < -0.3
    try:
        height = float(np.median(centres[:, 2] - floor_below(centres, cloud[:: max(1, len(cloud) // 1_500_000)])))
    except ValueError:
        return 1.0
    return height / (AERIAL_HEIGHT_M if looking_down else CAMERA_HEIGHT_M)


def dense_model(project_dir: Path) -> Path:
    model = Path(project_dir) / "products" / "dense" / "sparse"
    if not (model / "images.bin").is_file():
        raise SplatError("splat.error.no_dense", f"No dense reconstruction in {project_dir}")
    return model


def read_cameras(model_dir: Path) -> Cameras:
    import pycolmap

    model = pycolmap.Reconstruction(str(model_dir))
    table = {}
    for camera_id, camera in model.cameras.items():
        if camera.model.name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise SplatError("splat.error.no_dense", "The dense model is not a pinhole model")
        table[camera_id] = (camera.width, camera.height, camera.focal_length_x, camera.focal_length_y,
                            camera.principal_point_x, camera.principal_point_y)
    photos = []
    for image in sorted(model.images.values(), key=lambda item: item.name):
        pose = image.cam_from_world()
        x, y, z, w = pose.rotation.quat
        photos.append(Photo(image.name, image.image_id, image.camera_id, (w, x, y, z), np.asarray(pose.matrix())))
    if not photos:
        raise SplatError("splat.error.no_dense", "The dense model has no photos")
    points = np.array([point.xyz for point in model.points3D.values()], float).reshape(-1, 3)
    return Cameras(table, photos, points)


def source_photos(project_dir: Path, project: dict[str, Any]) -> Path | None:
    """Folder with the photos the dense ones are made from: cube faces of a 360 capture, frames of a video or the photos."""
    from samcloud.acquisition.video import effective_image_directory

    cubemap = Path(project_dir) / "inputs" / "cubemap"
    folder = cubemap if cubemap.is_dir() else effective_image_directory(project_dir, project)
    return folder if folder is not None and folder.is_dir() else None


def photo_folder(project_dir: Path, cameras: Cameras, undistorted: Path | None = None, originals: Path | None = None) -> Path | None:
    """Folder with the photos of the dense cameras; 360 cube faces are used directly. None: undistort first.

    ``undistorted``: photos the splat step made itself, if they belong to these cameras. Copies in the dense folders do
    not count when one of the ``originals`` was changed after them."""
    from PIL import Image

    products = Path(project_dir) / "products"
    sparse = resolve_sparse_model(products / "sparse")
    candidates = [products / "dense" / "images", Path(project_dir) / "processing_cache" / "dense" / "images"]
    if originals is not None:
        candidates = [folder for folder in candidates if not _older(folder, originals, cameras)]
    if undistorted is not None:
        candidates.append(undistorted)
    cubemap = Path(project_dir) / "inputs" / "cubemap"
    if cubemap.is_dir() and sparse is not None:
        try:  # undistortion changed nothing: identical pinhole cameras
            if read_cameras(sparse).table == cameras.table:
                candidates.append(cubemap)
        except SplatError:
            pass
    for folder in candidates:
        if all((folder / photo.name).is_file() for photo in cameras.photos):
            sizes = cameras.table[cameras.photos[0].camera_id][:2]
            with Image.open(folder / cameras.photos[0].name) as image:
                if image.size == tuple(sizes):
                    return folder
    return None


def _older(folder: Path, originals: Path, cameras: Cameras) -> bool:
    for photo in cameras.photos:
        try:
            if (originals / photo.name).stat().st_mtime_ns > (folder / photo.name).stat().st_mtime_ns:
                return True
        except OSError:
            continue
    return False


def cloud_file(project_dir: Path) -> Path:
    """The dense cloud: as fused, else as classified."""
    products = Path(project_dir) / "products"
    for path in (products / "dense" / "fused.ply", products / "dense" / "fused.ply.gz", products / "classified" / "classified.ply"):
        if path.is_file():
            return path
    raise SplatError("splat.error.no_dense", f"No dense cloud in {project_dir}")


def viewer_cloud_file(project_dir: Path) -> Path:
    """The cloud the point cloud viewer shows."""
    classified = Path(project_dir) / "products" / "classified" / "classified.ply"
    return classified if classified.is_file() else cloud_file(project_dir)


def read_xyz(path: Path) -> np.ndarray:
    from samcloud.engine.geometry.outdoor_cleanup.cli import read_ply

    vertex = read_ply(path)[0]
    return np.stack([vertex[k] for k in "xyz"], 1).astype(np.float32)


def read_dense_points(project_dir: Path) -> np.ndarray:
    """The dense cloud plus, where the project has them, the points of its depth maps seen by three or more photos."""
    parts = [read_xyz(cloud_file(project_dir))]
    depth = Path(project_dir) / "products" / "depth" / "depth_points.npz"
    if depth.is_file():
        with np.load(depth) as stored:
            if {"xyz", "n_views"} <= set(stored.files):
                parts.append(stored["xyz"][stored["n_views"] >= 3].astype(np.float32))
    return np.concatenate(parts)
