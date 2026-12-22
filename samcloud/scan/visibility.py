# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What one panorama really sees: a depth buffer around the camera centre, then a depth test for every point.

The buffer is rendered from the camera position with the points of all stations. The offset between camera and
scanner (14-20 cm) therefore needs no extra tolerance: a point only the scanner sees behind an edge is hidden.
"""

import math
from pathlib import Path

import cv2
import numpy as np

from .points import PointCloud, to_image_frame
from .views import View, cube_rotations

DEPTH_SIZE = 1200  # px, longest side of a depth map; about the angular step of a scanner (0.064 deg)
TOLERANCE = (.03, .01)  # metres + share of the depth
_KERNELS = (3, 5, 9, 17, 33, 65)  # closes gaps in surfaces whose points are 1, 2, 4 ... 32 px apart
_SURFACE_SPACING, _STRAY_LEVEL = .03, 3  # sparser points (metres) form no surface: only gaps up to 17 px are closed
_MIN_DEPTH = .05
_CULL = (.5, .1)  # tolerance for skipping whole 4 m blocks: wide, because only some of their points are tested


def depth_size(size: int) -> int:
    """A whole-number fraction of the image size, so the pixel grids match."""
    return max(1, round(size / math.ceil(size / DEPTH_SIZE)))


class DepthCube:
    """Depth (distance along the face axis) on six faces around one camera; coordinates in the E57 image frame."""

    def __init__(self, size: int):
        self.size = size
        self.rotations = np.stack(list(cube_rotations().values()))
        # face number by dominant axis and sign, from the forward axis of every face
        forward = self.rotations[:, :, 2]
        self.face_of = np.empty((3, 2), np.int64)
        for face, axis in enumerate(forward):
            dominant = int(np.argmax(np.abs(axis)))
            self.face_of[dominant, int(axis[dominant] < 0)] = face
        self.levels = [np.zeros(6 * size * size, np.float32) for _ in _KERNELS]  # 1 / depth, 0 = empty

    def locate(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flat pixel index and depth."""
        size = np.abs(xyz)
        axis = np.argmax(size, axis=1)
        index = np.empty(len(xyz), np.int64)
        depth = np.empty(len(xyz), xyz.dtype)
        for dominant in range(3):
            of_axis = axis == dominant
            for negative in (0, 1):
                rows = np.flatnonzero(of_axis & ((xyz[:, dominant] < 0) == negative))
                face = self.face_of[dominant, negative]
                local = xyz[rows] @ self.rotations[face].astype(xyz.dtype)
                depth[rows] = local[:, 2]
                uv = (local[:, :2] / np.maximum(local[:, 2:], 1e-9) + 1) * (self.size / 2)
                column, row = np.clip(uv, 0, self.size - 1).astype(np.int64).T
                index[rows] = (face * self.size + row) * self.size + column
        return index, depth

    def footprint(self, spacing: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Distance between neighbouring points in pixels."""
        return spacing * (self.size / 2) / np.maximum(depth, _MIN_DEPTH)

    def add(self, xyz: np.ndarray, spacing: np.ndarray) -> None:
        index, depth = self.locate(xyz)
        keep = depth >= _MIN_DEPTH
        index, depth = index[keep], depth[keep]
        level = np.ceil(np.log2(np.maximum(self.footprint(spacing[keep], depth), 1))).astype(np.int64)
        coarsest = np.where(spacing[keep] > _SURFACE_SPACING, _STRAY_LEVEL, len(_KERNELS) - 1)
        level = np.minimum(level, coarsest)
        near = 1 / depth
        for number, buffer in enumerate(self.levels):
            # The next coarser level also gets the points: spacings vary within one surface.
            selected = (level == number) | ((level == number - 1) & (number <= coarsest))
            np.maximum.at(buffer, index[selected], near[selected])

    def finish(self) -> None:
        """Close the gaps between the points of each surface and derive the local slope.

        A grey-scale closing of 1/depth fills holes narrower than the kernel, but does not grow silhouettes and
        only returns depths measured nearby, never a value between foreground and background.
        """
        shape = (6, self.size, self.size)
        front = np.zeros(shape, np.float32)
        for kernel, buffer in zip(_KERNELS, self.levels):
            if buffer.any():
                for face, raster in enumerate(buffer.reshape(shape)):
                    closed = cv2.morphologyEx(raster, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
                    np.maximum(front[face], closed, out=front[face])
        self.levels = []
        with np.errstate(divide="ignore"):
            self._set(np.where(front > 0, 1 / front, 0))

    def _set(self, front: np.ndarray) -> None:
        self.front = front.reshape(-1)
        self.slope = np.stack([_slope(np.where(raster > 0, raster, np.inf)) for raster in front]).reshape(-1)

    def save(self, path: Path) -> None:
        np.save(path, self.front.reshape(6, self.size, self.size))

    @classmethod
    def load(cls, path: Path) -> "DepthCube":
        front = np.load(path)
        cube = cls(front.shape[1])
        cube.levels = []
        cube._set(front)
        return cube

    def test(self, xyz: np.ndarray, spacing: np.ndarray, tolerance: tuple[float, float] = TOLERANCE):
        """(visible, pixel index, depth). The tolerance follows the slope, so oblique surfaces do not hide themselves."""
        index, depth = self.locate(xyz)
        reach = np.clip(self.footprint(spacing, depth), 1.5, 12)
        allowed = tolerance[0] + tolerance[1] * depth + np.minimum(self.slope[index] * reach, .04 * depth)
        front = self.front[index]
        return (depth >= _MIN_DEPTH) & (front > 0) & (depth <= front + allowed), index, depth

    def depth_map(self, view: View, front: np.ndarray) -> np.ndarray:
        """z depth of a view in metres from a depth buffer of this cube, 0 = empty."""
        size = depth_size(view.size)
        rays = view.rays(size).reshape(-1, 3)
        index, scale = self.locate(rays)
        return (front[index] / scale).reshape(size, size).astype(np.float32)


def _slope(depth: np.ndarray, step: int = 4) -> np.ndarray:
    """Depth change per pixel where both sides continue in the same direction; 0 at edges and thin objects."""
    result = np.zeros(depth.shape, np.float32)
    for axis in (0, 1):
        raster = np.moveaxis(depth, axis, 0)
        out = np.moveaxis(result, axis, 0)
        for distance in (1, step):
            if len(raster) <= 2 * distance:
                continue
            with np.errstate(invalid="ignore"):
                before = raster[distance:-distance] - raster[:-2 * distance]
                after = raster[2 * distance:] - raster[distance:-distance]
                same = np.isfinite(before) & np.isfinite(after) & (before * after > 0)
            change = np.where(same, np.minimum(np.abs(before), np.abs(after)), 0) / distance
            np.maximum(out[distance:-distance], change, out=out[distance:-distance])
    return result


def visible_points(cube: DepthCube, xyz: np.ndarray, spacing: np.ndarray, covers=None, *, max_range=None,
                   tolerance: tuple[float, float] = TOLERANCE) -> np.ndarray:
    """Mask of the points one panorama sees; call it chunk by chunk.

    ``xyz`` in the image frame of the panorama (``Panorama.to_image``), ``spacing`` from the point store, ``covers``
    a function that is False where the image or its imageMask has no picture (``Panorama.covers()``), ``max_range``
    in metres (SLAM). ``tolerance`` is (metres, share of the depth). ``View.project`` of the visible points then
    gives the pixels in any view of the station.
    """
    seen, _, _ = cube.test(xyz, spacing, tolerance)
    if max_range is not None:
        seen &= np.linalg.norm(xyz, axis=1) <= max_range
    if covers is not None:
        seen[seen] = covers(xyz[seen])
    return seen


def visible_in_view(cube: DepthCube, view: View, xyz: np.ndarray, spacing: np.ndarray, covers=None, *, max_range=None,
                    tolerance: tuple[float, float] = TOLERANCE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``visible_points`` for one perspective view: (row numbers, pixels (n, 2) with centres at .5, z depth)."""
    uv, depth, inside = view.project(xyz)
    rows = np.flatnonzero(inside)
    rows = rows[visible_points(cube, xyz[rows], spacing[rows], covers, max_range=max_range, tolerance=tolerance)]
    return rows, uv[rows], depth[rows]


def _samples(cloud: PointCloud, centre: np.ndarray, max_range: float | None, size: int):
    """(point numbers, spacing) with about half a pixel between points: far away a scan has 100 points per pixel."""
    near = cloud.distance(centre)
    for part in cloud.chunks(centre, max_range):
        block = np.searchsorted(cloud.starts, [part.start, part.stop - 1], side="right") - 1
        blocks = np.arange(block[0], block[1] + 1)
        edges = np.clip(cloud.starts[block[0]:block[1] + 2], part.start, part.stop)
        away = np.repeat(near[blocks], np.diff(edges))
        space = np.asarray(cloud.spacing[part])
        stride = np.clip((away / (size * space)) ** 2, 1, 100).astype(np.int64)
        rows = np.flatnonzero(np.arange(len(space)) % stride == 0)
        yield rows + part.start, space[rows] * np.sqrt(stride[rows])


def observe(cloud: PointCloud, rotation: np.ndarray, centre: np.ndarray, covers, views: list[View], *,
            max_range: float | None, photo_cloud: PointCloud | None = None):
    """Depth cube of one panorama and the points every view sees: (point numbers, view numbers, cube, refined front).

    The points come from ``photo_cloud`` if it differs from ``cloud``; the depths always come from all points.
    """
    cube = DepthCube(depth_size(views[0].size))
    for rows, space in _samples(cloud, centre, max_range, cube.size):
        cube.add(to_image_frame(cloud.xyz[rows], rotation, centre), space)
    cube.finish()

    total, count = np.zeros(len(cube.front)), np.zeros(len(cube.front), np.int32)
    source = photo_cloud or cloud
    open_blocks = np.zeros(len(source.low), bool)  # blocks with any point near the visible surface
    for number, sampled in enumerate([cloud] if source is cloud else [cloud, source]):
        for rows, space in _samples(sampled, centre, max_range, cube.size):
            xyz = to_image_frame(sampled.xyz[rows], rotation, centre)
            if number == 0:
                seen, index, depth = cube.test(xyz, space)
                np.add.at(total, index[seen], depth[seen])
                np.add.at(count, index[seen], 1)
            if sampled is source:
                close = cube.test(xyz, space, _CULL)[0]
                open_blocks[np.searchsorted(source.starts, rows[close], side="right") - 1] = True
    # The mean of the visible points where a pixel has any; gaps keep the closed depth.
    refined = np.where(count > 0, total / np.maximum(count, 1), cube.front).astype(np.float32)

    points, numbers = [np.empty(0, np.uint32)], [np.empty(0, np.uint8)]
    for part in source.chunks(centre, max_range, blocks=open_blocks):
        xyz = to_image_frame(source.xyz[part], rotation, centre)
        rows = np.flatnonzero(visible_points(cube, xyz, np.asarray(source.spacing[part]), covers, max_range=max_range))
        xyz, rows = xyz[rows], (rows + part.start).astype(np.uint32)
        for number, view in enumerate(views):
            inside = view.project(xyz)[2]
            points.append(rows[inside])
            numbers.append(np.full(int(inside.sum()), number, np.uint8))
    points, numbers = np.concatenate(points), np.concatenate(numbers)
    order = np.argsort(points, kind="stable")
    return points[order], numbers[order], cube, refined
