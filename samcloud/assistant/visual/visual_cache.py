# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Small per-view working rasters for the visual AI packages.

The raster is a cached, compact representation of one ORIGINAL (unblurred)
project image: a grey image, image edges, edge distance/orientation, the COLMAP
depth map and the SAM label raster, all at a common working resolution.  The
cache is keyed on the source file timestamps so a changed image / depth map /
label map invalidates the raster.

Only local CPU work is done here (no GPU, no torch).  Optional depth and label
files are best effort: a missing or unreadable file yields zeros / ``-1``.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.core.images import read_stored

LOGGER = logging.getLogger(__name__)

CACHE_VERSION = "2"  # 2: stored pixels, not turned by the EXIF orientation
CACHE_DIRECTORY = ("processing_cache", "visual_cache", "views")
DEFAULT_WORK_PX = 480
MIN_WORK_PX = 8


@dataclass
class WorkingRaster:
    """One view rendered at working resolution (all rasters share ``(height, width)``)."""

    view_name: str
    width: int
    height: int
    scale: float  # work_px / original long side
    gray: np.ndarray  # uint8 (h, w)
    edge_mask: np.ndarray  # bool (h, w) Canny | strong LSD
    edge_distance: np.ndarray  # float32 (h, w) distance to nearest edge pixel
    edge_orientation: np.ndarray  # float32 (h, w) radians mod pi (Sobel)
    depth: np.ndarray  # float32 (h, w), 0 = invalid
    labels: np.ndarray  # int32 (h, w), -1 = no SAM label
    key: str
    cache_path: Path | None
    cached: bool


def _cv2():
    import cv2

    return cv2


def working_raster_dir(project: Path | str) -> Path:
    """``<project>/processing_cache/visual_cache/views`` (not created here)."""
    return Path(project).joinpath(*CACHE_DIRECTORY)


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "view")).strip("._")
    return (cleaned or "view")[:80]


def _stat_token(path: Path | None) -> str:
    if path is None:
        return "-"
    try:
        stat = Path(path).stat()
    except OSError:
        return "-"
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _cache_key(
    view: Any,
    image_path: Path,
    depth_path: Path | None,
    label_path: Path | None,
    work_px: int,
) -> str:
    payload = "\n".join(
        (
            str(getattr(view, "name", "") or ""),
            _stat_token(image_path),
            _stat_token(depth_path),
            _stat_token(label_path),
            str(int(work_px)),
            CACHE_VERSION,
        )
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _optical_path(value: Any) -> Path | None:
    if value is None:
        return None
    try:
        path = Path(value)
    except TypeError:
        return None
    return path


def _working_size(width: int, height: int, work_px: int) -> tuple[int, int, float]:
    original_long = max(width, height)
    if original_long <= 0:
        return MIN_WORK_PX, MIN_WORK_PX, 1.0
    limit = max(MIN_WORK_PX, int(work_px))
    work_long = min(original_long, limit)
    scale = float(work_long) / float(original_long)
    w = max(MIN_WORK_PX, int(round(width * scale)))
    h = max(MIN_WORK_PX, int(round(height * scale)))
    # Keep the aspect as close as possible after the integer rounding.
    scale = float(max(w, h)) / float(original_long)
    return w, h, scale


def _read_labels(path: Path | None, width: int, height: int) -> np.ndarray:
    cv2 = _cv2()
    if path is None:
        return np.full((height, width), -1, dtype=np.int32)
    try:
        if not Path(path).is_file():
            return np.full((height, width), -1, dtype=np.int32)
        labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if labels is None:
            return np.full((height, width), -1, dtype=np.int32)
        if labels.ndim == 3:
            labels = labels[..., 0]
        if labels.shape[:2] != (height, width):
            labels = cv2.resize(
                labels, (width, height), interpolation=cv2.INTER_NEAREST
            )
        return labels.astype(np.int32, copy=False)
    except Exception as error:  # noqa: BLE001 - a broken label map only loses the labels
        LOGGER.info("visual cache: labels unavailable for %s (%s)", path, error)
        return np.full((height, width), -1, dtype=np.int32)


def _read_depth_map(path: Path | None, width: int, height: int) -> np.ndarray:
    cv2 = _cv2()
    if path is None:
        return np.zeros((height, width), dtype=np.float32)
    try:
        if not Path(path).is_file():
            return np.zeros((height, width), dtype=np.float32)
        from samcloud.tools.class_audit.cameras import read_depth

        depth = read_depth(Path(path))
        if depth is None:
            return np.zeros((height, width), dtype=np.float32)
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if depth.shape[:2] != (height, width):
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        return depth
    except Exception as error:  # noqa: BLE001 - a broken depth map only loses the depth
        LOGGER.info("visual cache: depth unavailable for %s (%s)", path, error)
        return np.zeros((height, width), dtype=np.float32)


def _load_cached(
    cache_path: Path,
    key: str,
    width: int,
    height: int,
    view_name: str,
) -> WorkingRaster | None:
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            stored_key = str(data["key"].item())
            if stored_key != key:
                return None
            gray = np.asarray(data["gray"], dtype=np.uint8)
            edge_mask = np.asarray(data["edge_mask"], dtype=np.uint8).astype(bool)
            edge_distance = np.asarray(data["edge_distance"], dtype=np.float32)
            edge_orientation = np.asarray(data["edge_orientation"], dtype=np.float32)
            depth = np.asarray(data["depth"], dtype=np.float32)
            labels = np.asarray(data["labels"], dtype=np.int32)
            stored_width = int(data["width"])
            stored_height = int(data["height"])
            scale = float(data["scale"])
        expected = (height, width)
        if stored_width != width or stored_height != height:
            return None
        for array in (
            gray,
            edge_mask,
            edge_distance,
            edge_orientation,
            depth,
            labels,
        ):
            if array.shape != expected:
                return None
        return WorkingRaster(
            view_name=view_name,
            width=width,
            height=height,
            scale=scale,
            gray=gray,
            edge_mask=edge_mask.astype(bool, copy=False),
            edge_distance=edge_distance,
            edge_orientation=edge_orientation,
            depth=depth,
            labels=labels,
            key=key,
            cache_path=cache_path,
            cached=True,
        )
    except Exception as error:  # noqa: BLE001 - a corrupt cache entry is rebuilt
        LOGGER.info("visual cache: ignoring %s (%s)", cache_path, error)
        return None


def _build(
    view: Any,
    image: np.ndarray,
    depth_path: Path | None,
    label_path: Path | None,
    work_px: int,
) -> tuple[
    int,
    int,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    cv2 = _cv2()
    from samcloud.colmap.image_edges import EDGE_DEFAULTS, detect_edges

    original_h, original_w = image.shape[:2]
    width, height, scale = _working_size(original_w, original_h, work_px)
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    if (original_h, original_w) == (height, width):
        resized = image
    else:
        resized = cv2.resize(image, (width, height), interpolation=interpolation)

    labels = _read_labels(label_path, width, height)
    gray = cv2.cvtColor(np.ascontiguousarray(resized[:, :, :3]), cv2.COLOR_RGB2GRAY)

    settings = dict(EDGE_DEFAULTS)
    settings["work_px"] = int(work_px)
    edges = detect_edges(resized, labels, (height, width), settings)
    edge_mask = np.asarray(edges.get("canny", False), dtype=bool) | np.asarray(
        edges.get("strong", False), dtype=bool
    )
    edge_distance = cv2.distanceTransform(
        (~edge_mask).astype(np.uint8), cv2.DIST_L2, 5
    ).astype(np.float32)

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_orientation = np.mod(np.arctan2(sobel_y, sobel_x), np.pi).astype(
        np.float32, copy=False
    )

    depth = _read_depth_map(depth_path, width, height)
    return (
        width,
        height,
        scale,
        gray.astype(np.uint8, copy=False),
        edge_mask,
        edge_distance,
        edge_orientation,
        depth,
        labels,
    )


def load_working_raster(
    project: Path | str,
    view: Any,
    *,
    work_px: int = DEFAULT_WORK_PX,
    force: bool = False,
) -> WorkingRaster | None:
    """Load (or build and cache) the working raster of ``view``.

    ``view`` is duck-typed: ``name``, ``image_path``, ``depth_path`` and
    ``label_path`` are enough.  Returns ``None`` only when the original image is
    missing or unreadable; optional depth / labels are never fatal.
    """
    image_path = _optical_path(getattr(view, "image_path", None))
    if image_path is None or not image_path.is_file():
        return None
    depth_path = _optical_path(getattr(view, "depth_path", None))
    label_path = _optical_path(getattr(view, "label_path", None))
    work_px = max(MIN_WORK_PX, int(work_px))
    key = _cache_key(view, image_path, depth_path, label_path, work_px)
    view_name = str(getattr(view, "name", "") or image_path.name)
    cache_dir = working_raster_dir(project)
    cache_path = cache_dir / f"{_safe_name(view_name)}_{key[:16]}.npz"

    # The cached dimensions are recovered from the image; the cache check only
    # needs the key and the stored shapes.
    if not force:
        cached = _load_cached_size(cache_path, key, view_name)
        if cached is not None:
            return cached

    cv2 = _cv2()
    bgr = read_stored(image_path)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    (
        width,
        height,
        scale,
        gray,
        edge_mask,
        edge_distance,
        edge_orientation,
        depth,
        labels,
    ) = _build(view, rgb, depth_path, label_path, work_px)

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            gray=gray,
            edge_mask=edge_mask.astype(np.uint8),
            edge_distance=edge_distance,
            edge_orientation=edge_orientation,
            depth=depth,
            labels=labels,
            key=np.array(key),
            width=np.int32(width),
            height=np.int32(height),
            scale=np.float32(scale),
        )
    except Exception as error:  # noqa: BLE001 - an unwritable cache is not fatal
        LOGGER.warning("visual cache: cannot write %s (%s)", cache_path, error)
        cache_path = None  # type: ignore[assignment]

    return WorkingRaster(
        view_name=view_name,
        width=width,
        height=height,
        scale=scale,
        gray=gray,
        edge_mask=edge_mask.astype(bool, copy=False),
        edge_distance=edge_distance,
        edge_orientation=edge_orientation,
        depth=depth,
        labels=labels,
        key=key,
        cache_path=cache_path,
        cached=False,
    )


def _load_cached_size(
    cache_path: Path, key: str, view_name: str
) -> WorkingRaster | None:
    """Validate an existing cache entry without knowing its (stored) size."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            stored_key = str(data["key"].item())
            if stored_key != key:
                return None
            width = int(data["width"])
            height = int(data["height"])
    except Exception as error:  # noqa: BLE001 - a corrupt cache entry is rebuilt
        LOGGER.info("visual cache: ignoring %s (%s)", cache_path, error)
        return None
    return _load_cached(cache_path, key, width, height, view_name)


__all__ = [
    "CACHE_VERSION",
    "WorkingRaster",
    "load_working_raster",
    "working_raster_dir",
]
