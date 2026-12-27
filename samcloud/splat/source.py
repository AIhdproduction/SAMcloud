# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read-only access to what the splat step needs from a finished project: cameras, photos, clouds, scale."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.acquisition.scan import is_scan
from samcloud.core.outdated import is_outdated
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


def source_folder(project_dir: Path, project: dict[str, Any]) -> Path | None:
    """Where the photos are that the dense ones are made from: cube faces of a 360 capture, frames of a video or the
    photos. The folder can be missing (disk not connected)."""
    from samcloud.acquisition.video import effective_image_directory

    cubemap = Path(project_dir) / "inputs" / "cubemap"
    return cubemap if cubemap.is_dir() else effective_image_directory(project_dir, project)


def holds(folder: Path, cameras: Cameras) -> bool:
    return all((folder / photo.name).is_file() for photo in cameras.photos)


def fits(folder: Path, cameras: Cameras) -> bool:
    """All photos are there, in the size of the dense cameras."""
    from PIL import Image

    if not holds(folder, cameras):
        return False
    with Image.open(folder / cameras.photos[0].name) as image:
        return image.size == tuple(cameras.table[cameras.photos[0].camera_id][:2])


def dense_copies(project_dir: Path, cameras: Cameras) -> Path | None:
    """Undistorted photos the dense step left. Nothing proves which version of the photos they show."""
    for folder in (Path(project_dir) / "products" / "dense" / "images", Path(project_dir) / "processing_cache" / "dense" / "images"):
        if fits(folder, cameras):
            return folder
    return None


def needs_no_undistortion(project_dir: Path, folder: Path, cameras: Cameras) -> bool:
    """Cube faces: the cameras of the alignment are already those of the dense cloud."""
    sparse = resolve_sparse_model(Path(project_dir) / "products" / "sparse")
    if folder != Path(project_dir) / "inputs" / "cubemap" or sparse is None:
        return False
    try:
        return read_cameras(sparse).table == cameras.table and fits(folder, cameras)
    except SplatError:
        return False


def cloud_file(project_dir: Path) -> Path:
    """The dense cloud: as fused, else as classified."""
    products = Path(project_dir) / "products"
    if is_outdated(products, "dense"):
        raise SplatError("splat.error.no_dense", "The dense cloud belongs to an older alignment than the cameras")
    for path in (products / "dense" / "fused.ply", products / "dense" / "fused.ply.gz", products / "classified" / "classified.ply"):
        if path.is_file():
            return path
    raise SplatError("splat.error.no_dense", f"No dense cloud in {project_dir}")


def viewer_cloud_file(project_dir: Path) -> Path:
    """The cloud the point cloud viewer shows; the dense one when the classified one belongs to other cameras or is broken."""
    problem = classified_problem(project_dir)
    return classified_file(project_dir) if problem in (None, NO_CLASSES) else cloud_file(project_dir)


NO_CLASSES = "the classified cloud has no classes"


def classified_file(project_dir: Path) -> Path:
    return Path(project_dir) / "products" / "classified" / "classified.ply"


def classified_problem(project_dir: Path) -> str | None:
    """Why the classified cloud cannot be used, None when it can."""
    from samcloud.engine.geometry.outdoor_cleanup.cli import _parse_header

    path = classified_file(project_dir)
    if not path.is_file():
        return "the project has no classified cloud"
    if is_outdated(path.parents[1], "classified"):
        return "the classified cloud belongs to an older alignment than the cameras"
    try:
        with path.open("rb") as file:
            dtype, count, *_ = _parse_header(file.read(65536))
    except (OSError, ValueError) as error:
        return f"the classified cloud cannot be read ({error})"
    return None if count and "scalar_class" in (dtype.names or ()) else NO_CLASSES


def read_xyz(path: Path) -> np.ndarray:
    from samcloud.engine.geometry.outdoor_cleanup.cli import read_ply

    vertex = read_ply(path)[0]
    return np.stack([vertex[k] for k in "xyz"], 1).astype(np.float32)


WALKED_ON = {"floor", "stairs", "ground", "road", "road marking", "sidewalk", "curb", "path", "parking", "manhole"}


def read_floor(project_dir: Path, own: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """The points classified as floor or ground, with the stairs, and the stairs alone; None before the classification.

    ``own``: the classified cloud can hold depth estimates that must stay out of this splat, see :func:`own_depth`."""
    from samcloud.classification.custom import class_name, cloud_classes
    from samcloud.engine.geometry.outdoor_cleanup.cli import read_ply

    if own or classified_problem(project_dir):
        return None
    vertex = read_ply(classified_file(project_dir))[0]
    entries = cloud_classes(project_dir)["indoor" if is_indoor(load_project(project_dir)) else "outdoor"]
    names = ["", *(class_name(entry) for entry in entries)]
    walked = vertex[np.isin(vertex["scalar_class"], [n for n, name in enumerate(names) if name in WALKED_ON])]
    xyz = np.stack([walked[k] for k in "xyz"], 1).astype(np.float64)
    return xyz, xyz[np.isin(walked["scalar_class"], [n for n, name in enumerate(names) if name == "stairs"])]


def depth_points_file(project_dir: Path | str) -> Path | None:
    """The depth points of the project, unless they were made with the cameras of an older alignment."""
    products = Path(project_dir) / "products"
    path = products / "depth" / "depth_points.npz"
    return path if path.is_file() and not is_outdated(products, "depth") else None


def depth_model(project_dir: Path | str) -> str:
    """Model behind the depth points of the project: ``large`` (not for commercial use), ``small``, ``moge2``, ``unknown`` or
    "" when only COLMAP's stereo depth was used."""
    products = Path(project_dir) / "products"
    try:
        made = json.loads((products / "dense" / "depth_prior.json").read_text(encoding="utf-8"))
        if made.get("provider") == "moge2":
            return "moge2"
        return "small" if made.get("model") == "small" else "large"
    except (OSError, ValueError, AttributeError):
        return "unknown" if depth_points_file(project_dir) or (products / "dense" / "depth_fill.json").is_file() else ""


def own_depth(project_dir: Path | str, trainer: str) -> bool:
    """True when the depth points of the project must stay out of a splat of this trainer: it makes its own."""
    return trainer == "gsplat" and depth_model(project_dir) in ("large", "unknown")


def read_stereo_points(project_dir: Path, cameras: Cameras) -> np.ndarray:
    """Only what COLMAP measured: ``fused.ply`` is never filled from depth estimates, ``classified.ply`` is."""
    path = cloud_file(project_dir)
    return read_xyz(path) if path.name.startswith("fused") else cameras.points.astype(np.float32)


def read_dense_points(project_dir: Path) -> np.ndarray:
    """The dense cloud plus, where the project has them, the points of its depth maps seen by three or more photos."""
    parts = [read_xyz(cloud_file(project_dir))]
    depth = depth_points_file(project_dir)
    if depth:
        with np.load(depth) as stored:
            if {"xyz", "n_views"} <= set(stored.files):
                parts.append(stored["xyz"][stored["n_views"] >= 3].astype(np.float32))
    return np.concatenate(parts)
