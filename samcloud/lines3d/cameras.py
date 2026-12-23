# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Cameras of the 3D line mapping: the undistorted (PINHOLE) dense workspace of a project, its images, the
sparse covisibility for neighbour selection and the optional COLMAP depth maps.

Nothing is written into the project: compressed files (``*.gz``) are read in memory, never restored on disk.
Poses follow COLMAP (world -> camera ``X_c = R X + t``, x right, y down, z forward).
"""

from __future__ import annotations

import fnmatch
import gzip
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class View:
    """One undistorted pinhole image with fixed pose."""

    index: int
    name: str
    rotation: np.ndarray
    translation: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    image_path: Path | None = None
    point_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    _center: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        self.translation = np.asarray(self.translation, dtype=np.float64).reshape(3)

    @property
    def center(self) -> np.ndarray:
        if self._center is None:
            self._center = -self.rotation.T @ self.translation
        return self._center

    @property
    def forward(self) -> np.ndarray:
        return self.rotation[2]

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def K_inv(self) -> np.ndarray:
        return np.array([[1.0 / self.fx, 0.0, -self.cx / self.fx], [0.0, 1.0 / self.fy, -self.cy / self.fy], [0.0, 0.0, 1.0]])

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """World directions of pixel rays scaled to camera depth 1 (point at depth z = center + z * ray)."""
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        cam = np.stack([(pixels[:, 0] - self.cx) / self.fx, (pixels[:, 1] - self.cy) / self.fy, np.ones(len(pixels))], axis=1)
        return cam @ self.rotation

    def project(self, points: np.ndarray, near: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (n, 2) and camera depths (n,) of world points; points behind give nan pixels."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        cam = points @ self.rotation.T + self.translation
        z = cam[:, 2]
        safe = np.where(z > near, z, np.nan)
        uv = np.stack([self.fx * cam[:, 0] / safe + self.cx, self.fy * cam[:, 1] / safe + self.cy], axis=1)
        return uv, z


def qvec_to_rotation(qvec: Iterable[float]) -> np.ndarray:
    w, x, y, z = (float(value) for value in qvec)
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def _read_text(path: Path) -> str | None:
    """Text of ``path`` or of its ``.gz`` copy (decompressed in memory), None when neither exists."""
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    compressed = path.with_name(path.name + ".gz")
    if compressed.is_file():
        with gzip.open(compressed, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    return None


@dataclass
class Workspace:
    """An undistorted dense workspace: images, sparse model and (optionally) depth maps."""

    dense_dir: Path
    views: list[View]
    points3d: dict[int, np.ndarray]
    depth_dir: Path | None

    def depth_map(self, view: View) -> np.ndarray | None:
        """COLMAP geometric depth map of ``view`` (0 = no depth), read without touching the project."""
        if self.depth_dir is None:
            return None
        from samcloud.colmap.plane_fill import read_colmap_array

        path = self.depth_dir / f"{view.name}.geometric.bin"
        if path.is_file():
            try:
                return read_colmap_array(path)
            except (OSError, ValueError):
                return None
        compressed = path.with_name(path.name + ".gz")
        if compressed.is_file():
            try:
                with gzip.open(compressed, "rb") as handle:
                    payload = handle.read()
                return _parse_colmap_array(payload)
            except (OSError, ValueError):
                return None
        return None


def _parse_colmap_array(payload: bytes) -> np.ndarray:
    separators = 0
    end = 0
    for end, char in enumerate(payload):
        if char == ord("&"):
            separators += 1
            if separators == 3:
                break
    width, height, channels = (int(value) for value in payload[:end].decode("ascii").split("&")[:3])
    data = np.frombuffer(payload[end + 1:], dtype=np.float32)
    if data.size != width * height * channels:
        raise ValueError("COLMAP array size mismatch")
    array = data.reshape((width, height, channels), order="F")
    return np.transpose(array, (1, 0, 2)).squeeze(axis=2) if channels == 1 else np.transpose(array, (1, 0, 2))


def find_dense_workspace(project_dir: Path | str, dense_dir: Path | str | None = None) -> Path:
    """The dense workspace with undistorted images: ``dense_dir`` when given, else processing_cache/dense, then
    products/dense. Raises when none has images and a sparse model."""
    candidates = [Path(dense_dir)] if dense_dir else [Path(project_dir) / "processing_cache" / "dense",
                                                      Path(project_dir) / "products" / "dense"]
    for candidate in candidates:
        has_model = any((candidate / sub / "images.txt").is_file() or (candidate / sub / "images.txt.gz").is_file()
                        for sub in ("sparse_txt",)) or (candidate / "sparse" / "images.bin").is_file()
        if (candidate / "images").is_dir() and has_model:
            return candidate
    raise FileNotFoundError(
        "No undistorted dense workspace (images/ + sparse model) found in "
        + ", ".join(str(path) for path in candidates)
        + ". Keep the processing cache (or run the step inside the pipeline) to map 3D lines.")


def _parse_text_model(sparse_txt: Path, want_points: bool) -> tuple[list[View], dict[int, np.ndarray]]:
    cameras_text = _read_text(sparse_txt / "cameras.txt")
    images_text = _read_text(sparse_txt / "images.txt")
    if cameras_text is None or images_text is None:
        raise FileNotFoundError(f"COLMAP text model incomplete in {sparse_txt}")
    cameras: dict[int, tuple[str, int, int, list[float]]] = {}
    for line in cameras_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cameras[int(parts[0])] = (parts[1], int(parts[2]), int(parts[3]), [float(p) for p in parts[4:]])
    lines = [line for line in images_text.splitlines() if not line.startswith("#")]
    views: list[View] = []
    for index in range(0, len(lines) - 1 if len(lines) % 2 == 0 else len(lines), 2):
        head = lines[index].strip()
        if not head:
            continue
        parts = head.split()
        camera = cameras[int(parts[8])]
        fx, fy, cx, cy = _pinhole(camera)
        point_ids = np.zeros(0, dtype=np.int64)
        if want_points and index + 1 < len(lines) and lines[index + 1].strip():
            values = np.array(lines[index + 1].split(), dtype=np.float64).reshape(-1, 3)
            ids = values[:, 2].astype(np.int64)
            point_ids = np.unique(ids[ids >= 0])
        views.append(View(int(parts[0]), " ".join(parts[9:]), qvec_to_rotation(parts[1:5]), np.array(parts[5:8], float),
                          fx, fy, cx, cy, camera[1], camera[2], point_ids=point_ids))
    points: dict[int, np.ndarray] = {}
    if want_points:
        points_text = _read_text(sparse_txt / "points3D.txt")
        if points_text:
            rows = [line.split(None, 4)[:4] for line in points_text.splitlines() if line and not line.startswith("#")]
            if rows:
                array = np.array(rows, dtype=np.float64)
                points = {"ids": array[:, 0].astype(np.int64), "xyz": array[:, 1:4]}  # type: ignore[dict-item]
    return views, points


def _pinhole(camera: tuple[str, int, int, list[float]]) -> tuple[float, float, float, float]:
    model, _, _, params = camera
    if model == "PINHOLE":
        return params[0], params[1], params[2], params[3]
    if model == "SIMPLE_PINHOLE":
        return params[0], params[0], params[1], params[2]
    raise ValueError(f"Camera model {model} is not undistorted; the dense workspace must hold PINHOLE cameras")


def _parse_binary_model(sparse_dir: Path, want_points: bool) -> tuple[list[View], dict[int, np.ndarray]]:
    import pycolmap

    reconstruction = pycolmap.Reconstruction(str(sparse_dir))
    views: list[View] = []
    for image_id, image in reconstruction.images.items():
        camera = reconstruction.cameras[image.camera_id]
        model = str(camera.model.name if hasattr(camera.model, "name") else camera.model).split(".")[-1]
        fx, fy, cx, cy = _pinhole((model, camera.width, camera.height, list(camera.params)))
        pose = image.cam_from_world() if callable(getattr(image, "cam_from_world", None)) else image.cam_from_world
        matrix = np.asarray(pose.matrix())
        point_ids = np.zeros(0, dtype=np.int64)
        if want_points:
            ids = [p.point3D_id for p in image.points2D if p.has_point3D()]
            point_ids = np.unique(np.asarray(ids, dtype=np.int64))
        views.append(View(int(image_id), image.name, matrix[:3, :3], matrix[:3, 3], fx, fy, cx, cy,
                          int(camera.width), int(camera.height), point_ids=point_ids))
    points: dict = {}
    if want_points and len(reconstruction.points3D):
        ids = np.fromiter(reconstruction.points3D.keys(), dtype=np.int64)
        xyz = np.array([reconstruction.points3D[int(i)].xyz for i in ids], dtype=np.float64)
        points = {"ids": ids, "xyz": xyz}
    return views, points


def load_workspace(project_dir: Path | str, dense_dir: Path | str | None = None, *, want_points: bool = True) -> Workspace:
    """Read the views (sorted by name) of the project's undistorted dense workspace."""
    workspace = find_dense_workspace(project_dir, dense_dir)
    sparse_txt = workspace / "sparse_txt"
    if (sparse_txt / "images.txt").is_file() or (sparse_txt / "images.txt.gz").is_file():
        views, points = _parse_text_model(sparse_txt, want_points)
    else:
        views, points = _parse_binary_model(workspace / "sparse", want_points)
    images_dir = workspace / "images"
    for view in views:
        view.image_path = images_dir / Path(view.name)
    views.sort(key=lambda view: view.name)
    depth_dir = workspace / "stereo" / "depth_maps"
    return Workspace(workspace, views, points, depth_dir if depth_dir.is_dir() else None)


def select_views(views: list[View], *, exclude_patterns: Iterable[str] = (), names: Iterable[str] | None = None,
                 seed: str | None = None, count: int = 0) -> list[View]:
    """Subset of ``views``: an explicit name list, the ``count`` views nearest to ``seed`` (camera distance plus
    viewing direction, as in the LIMAP comparison), or an even subsample to ``count`` by name order."""
    patterns = [str(p) for p in exclude_patterns or ()]
    pool = [v for v in views if not any(fnmatch.fnmatch(v.name, p) for p in patterns)]
    if names is not None:
        wanted = [str(n).strip().replace("\\", "/") for n in names if str(n).strip()]
        by_name = {v.name.replace("\\", "/"): v for v in pool}
        missing = [n for n in wanted if n not in by_name]
        if missing:
            raise ValueError(f"{len(missing)} listed images are not in the model, e.g. {missing[:3]}")
        return sorted((by_name[n] for n in dict.fromkeys(wanted)), key=lambda v: v.name)
    if seed:
        reference = next((v for v in pool if v.name.replace("\\", "/") == seed.replace("\\", "/")), None)
        if reference is None:
            raise ValueError(f"Seed image {seed} is not in the model")
        if count <= 0:
            count = len(pool)
        centers = np.array([v.center for v in pool])
        distance = np.linalg.norm(centers - reference.center, axis=1)
        scale = float(np.median(distance[distance > 0])) if np.any(distance > 0) else 1.0
        alignment = np.array([v.forward @ reference.forward for v in pool])
        score = distance / max(scale, 1e-9) + 2.0 * (1.0 - alignment)
        return sorted((pool[i] for i in np.argsort(score, kind="stable")[:count]), key=lambda v: v.name)
    if count and 0 < count < len(pool):
        picks = np.unique(np.round(np.linspace(0, len(pool) - 1, count)).astype(int))
        return [pool[i] for i in picks]
    return pool


def median_depths(views: list[View], points: dict) -> np.ndarray:
    """Median camera depth of each view's observed sparse points (nan without points)."""
    result = np.full(len(views), np.nan)
    if not points or "ids" not in points:
        return result
    order = np.argsort(points["ids"])
    ids_sorted = points["ids"][order]
    xyz_sorted = points["xyz"][order]
    for k, view in enumerate(views):
        if not len(view.point_ids):
            continue
        pos = np.searchsorted(ids_sorted, view.point_ids)
        valid = pos < len(ids_sorted)
        valid[valid] = ids_sorted[pos[valid]] == view.point_ids[valid]
        pos = pos[valid]
        if not len(pos):
            continue
        z = (xyz_sorted[pos] @ view.rotation.T + view.translation)[:, 2]
        z = z[z > 0]
        if len(z):
            result[k] = float(np.median(z))
    return result


def select_neighbours(views: list[View], *, count: int, min_covisible: int, min_baseline_ratio: float,
                      max_view_angle_deg: float, depths: np.ndarray | None = None) -> list[list[int]]:
    """Partner views per view (indices into ``views``).

    With sparse point ids: the views sharing the most points, skipping pairs whose baseline is below
    ``min_baseline_ratio`` times the median scene depth (same centre, e.g. faces of one 360 frame). Without
    point ids: camera distance plus viewing angle within ``max_view_angle_deg``. Sparse matrix products only,
    no Python loop over view pairs.
    """
    n = len(views)
    centers = np.array([v.center for v in views]) if n else np.zeros((0, 3))
    forwards = np.array([v.forward for v in views]) if n else np.zeros((0, 3))
    depths = np.full(n, np.nan) if depths is None else np.asarray(depths, dtype=np.float64)
    fallback_depth = float(np.nanmedian(depths)) if np.isfinite(depths).any() else np.nan
    has_points = n > 1 and sum(1 for v in views if len(v.point_ids)) >= max(2, n // 2)
    result: list[list[int]] = [[] for _ in range(n)]
    if has_points:
        from scipy import sparse

        rows = np.concatenate([np.full(len(v.point_ids), k, dtype=np.int64) for k, v in enumerate(views)])
        cols_raw = np.concatenate([v.point_ids for v in views])
        unique_ids, cols = np.unique(cols_raw, return_inverse=True)
        incidence = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(unique_ids)))
        covis = (incidence @ incidence.T).tocsr()
        covis.setdiag(0)
        covis.eliminate_zeros()
        for k in range(n):
            start, end = covis.indptr[k], covis.indptr[k + 1]
            partners = covis.indices[start:end]
            weights = covis.data[start:end]
            keep = weights >= min_covisible
            partners, weights = partners[keep], weights[keep]
            depth = depths[k] if np.isfinite(depths[k]) else fallback_depth
            if np.isfinite(depth) and len(partners):
                baseline = np.linalg.norm(centers[partners] - centers[k], axis=1)
                ok = baseline >= min_baseline_ratio * depth
                partners, weights = partners[ok], weights[ok]
            order = np.argsort(-weights, kind="stable")[:count]
            result[k] = [int(p) for p in partners[order]]
        return result
    if n < 2:
        return result
    from scipy.spatial import cKDTree

    tree = cKDTree(centers)
    spacing = tree.query(centers, k=2)[0][:, 1]
    typical = float(np.median(spacing)) if len(spacing) else 1.0
    cos_limit = math.cos(math.radians(max_view_angle_deg))
    for k in range(n):
        distance, idx = tree.query(centers[k], k=min(n, max(4 * count, 16)))
        distance, idx = np.atleast_1d(distance), np.atleast_1d(idx)
        keep = (idx != k) & (forwards[idx] @ forwards[k] >= cos_limit)
        depth = depths[k] if np.isfinite(depths[k]) else fallback_depth
        if np.isfinite(depth):
            keep &= distance >= min_baseline_ratio * depth
        else:
            keep &= distance > 1e-6 * max(typical, 1e-9)
        idx, distance = idx[keep], distance[keep]
        angle = np.degrees(np.arccos(np.clip(forwards[idx] @ forwards[k], -1, 1)))
        score = distance / max(typical, 1e-9) + angle / 20.0
        result[k] = [int(i) for i in idx[np.argsort(score, kind="stable")[:count]]]
    return result


def read_gray(view: View) -> np.ndarray:
    """Greyscale uint8 image of ``view`` (raises when it cannot be read)."""
    import cv2

    if view.image_path is None:
        raise FileNotFoundError(f"No image path for {view.name}")
    data = np.fromfile(str(view.image_path), dtype=np.uint8)
    # stored pixels, as the camera model (see samcloud.core.images)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION) if data.size else None
    if image is None:
        raise FileNotFoundError(f"Could not read image {view.image_path}")
    return image


__all__ = ["View", "Workspace", "load_workspace", "select_views", "select_neighbours", "median_depths", "read_gray",
           "find_dense_workspace", "qvec_to_rotation"]
