# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Vectorised sparse-voxel helpers: same-class components, entropy, salt-and-pepper, PCA normals, heights."""

from __future__ import annotations

import numpy as np

NEIGHBOURS_26 = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                          if (dx, dy, dz) != (0, 0, 0)], dtype=np.int64)
FORWARD_13 = np.array([offset for offset in NEIGHBOURS_26 if tuple(offset) > (0, 0, 0)], dtype=np.int64)
CLASS_SLOTS = 256


class VoxelGrid:
    """Sparse voxel coordinates with a one-cell padding so neighbour offsets never wrap."""

    def __init__(self, xyz: np.ndarray, size: float, origin: np.ndarray | None = None):
        self.size = float(size)
        self.origin = (np.floor(xyz.min(axis=0) / size) * size if origin is None else np.asarray(origin)) - size
        cells = np.floor((xyz - self.origin) / size).astype(np.int64)
        self.dims = cells.max(axis=0) + 2
        if float(np.prod(self.dims.astype(np.float64))) * CLASS_SLOTS > 2 ** 62:
            raise ValueError(f"Voxel grid too fine for the extent: {self.dims} cells at {size} m")
        self.code = (cells[:, 0] * self.dims[1] + cells[:, 1]) * self.dims[2] + cells[:, 2]

    def delta(self, offset) -> int:
        dx, dy, dz = (int(value) for value in offset)
        return (dx * int(self.dims[1]) + dy) * int(self.dims[2]) + dz

    def decode(self, code: np.ndarray) -> np.ndarray:
        z = code % self.dims[2]
        y = (code // self.dims[2]) % self.dims[1]
        x = code // (self.dims[2] * self.dims[1])
        return np.column_stack([x, y, z])

    def centres(self, code: np.ndarray) -> np.ndarray:
        return self.origin + (self.decode(code) + 0.5) * self.size


def _lookup(sorted_keys: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Position of each target in ``sorted_keys`` or -1."""
    position = np.searchsorted(sorted_keys, targets)
    position = np.minimum(position, len(sorted_keys) - 1)
    hit = sorted_keys[position] == targets
    return np.where(hit, position, -1)


# --------------------------------------------------------------------------- components
def same_class_components(xyz: np.ndarray, cls: np.ndarray, voxel: float, grid: VoxelGrid | None = None):
    """26-connected components of same-class occupied voxels.

    Returns (point_component[N] int64, component_class[K] uint8, component_size[K] int64 points).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    grid = grid or VoxelGrid(xyz, voxel)
    key = grid.code * CLASS_SLOTS + cls.astype(np.int64)
    cells, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    a_list, b_list = [], []
    for offset in FORWARD_13:
        target = cells + grid.delta(offset) * CLASS_SLOTS
        position = _lookup(cells, target)
        hit = position >= 0
        a_list.append(np.flatnonzero(hit))
        b_list.append(position[hit])
    a, b = np.concatenate(a_list), np.concatenate(b_list)
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(len(cells), len(cells)))
    n, cell_label = connected_components(graph, directed=False)
    comp_size = np.bincount(cell_label, weights=counts, minlength=n).astype(np.int64)
    comp_class = np.zeros(n, dtype=np.uint8)
    comp_class[cell_label] = (cells % CLASS_SLOTS).astype(np.uint8)
    return cell_label[inverse.ravel()].astype(np.int64), comp_class, comp_size


def component_stats(point_comp, comp_class, comp_size, class_ids, min_points: int) -> dict[int, dict]:
    out = {}
    for class_id in class_ids:
        sizes = comp_size[comp_class == class_id]
        total = int(sizes.sum())
        small = sizes < min_points
        out[int(class_id)] = {
            "components": int(len(sizes)),
            "small_components": int(small.sum()),
            "small_share": float(sizes[small].sum() / total) if total else 0.0,
            "largest_share": float(sizes.max() / total) if total else 0.0,
            "largest_points": int(sizes.max()) if len(sizes) else 0,
            "median_component_points": float(np.median(sizes)) if len(sizes) else 0.0,
        }
    return out


# --------------------------------------------------------------------------- entropy / salt and pepper
def voxel_class_table(xyz, cls, voxel, grid: VoxelGrid | None = None):
    """Unique (voxel, class) cells: (voxel_code[K], class[K], count[K], point_cell[N]) sorted by voxel then class."""
    grid = grid or VoxelGrid(xyz, voxel)
    key = grid.code * CLASS_SLOTS + cls.astype(np.int64)
    cells, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    return grid, cells // CLASS_SLOTS, (cells % CLASS_SLOTS).astype(np.uint8), counts, inverse.ravel()


def voxel_entropy(xyz, cls, voxel, grid: VoxelGrid | None = None):
    """Label entropy (bits) per occupied voxel; returns (voxel_codes[V], entropy[V], point_entropy[N], table)."""
    grid, vcode, vclass, counts, point_cell = voxel_class_table(xyz, cls, voxel, grid)
    voxels, vstart = np.unique(vcode, return_index=True)
    voxel_of_cell = np.searchsorted(voxels, vcode)
    total = np.bincount(voxel_of_cell, weights=counts)
    p = counts / total[voxel_of_cell]
    entropy = -np.bincount(voxel_of_cell, weights=p * np.log2(p))
    entropy = np.maximum(entropy, 0.0)
    point_entropy = entropy[voxel_of_cell[point_cell]]
    return voxels, entropy, point_entropy.astype(np.float32), (vcode, vclass, counts, voxel_of_cell)


def voxel_majority(vcode, vclass, counts):
    """Majority class per voxel (ties -> lower class id). Inputs sorted by voxel then class."""
    order = np.lexsort((-counts, vcode))
    first = np.ones(len(order), dtype=bool)
    sorted_codes = vcode[order]
    first[1:] = sorted_codes[1:] != sorted_codes[:-1]
    return sorted_codes[first], vclass[order][first]


def salt_and_pepper(xyz, cls, voxel, threshold: float = 0.7, min_neighbours: int = 3, grid: VoxelGrid | None = None):
    """Voxels whose majority class differs from >= ``threshold`` of their occupied 26 neighbours.

    Returns (point_flag[N] bool, voxel_codes, voxel_flag, voxel_majority_class).
    """
    grid, vcode, vclass, counts, point_cell = voxel_class_table(xyz, cls, voxel, grid)
    voxels, majority = voxel_majority(vcode, vclass, counts)
    occupied = np.zeros(len(voxels), dtype=np.int32)
    differ = np.zeros(len(voxels), dtype=np.int32)
    for offset in NEIGHBOURS_26:
        position = _lookup(voxels, voxels + grid.delta(offset))
        hit = position >= 0
        occupied += hit
        differ += hit & (majority[np.maximum(position, 0)] != majority)
    flag = (occupied >= min_neighbours) & (differ >= threshold * occupied)
    voxel_of_point = np.searchsorted(voxels, vcode[point_cell])
    return flag[voxel_of_point], voxels, flag, majority


# --------------------------------------------------------------------------- normals
def pca_normals(xyz: np.ndarray, voxel: float, grid: VoxelGrid | None = None):
    """Per-point PCA normal and planarity from the 3x3x3 voxel neighbourhood of the point's voxel.

    Returns (normals[N,3] float32 with nz >= 0, planarity[N] float32, linearity[N] float32).
    """
    grid = grid or VoxelGrid(xyz, voxel)
    voxels, inverse, counts = np.unique(grid.code, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    centre = xyz.astype(np.float64) - xyz.mean(axis=0)
    sums = np.zeros((len(voxels), 3))
    outer = np.zeros((len(voxels), 6))
    for axis in range(3):
        sums[:, axis] = np.bincount(inverse, weights=centre[:, axis], minlength=len(voxels))
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for column, (i, j) in enumerate(pairs):
        outer[:, column] = np.bincount(inverse, weights=centre[:, i] * centre[:, j], minlength=len(voxels))
    agg_n = counts.astype(np.float64).copy()
    agg_s, agg_o = sums.copy(), outer.copy()
    for offset in NEIGHBOURS_26:
        position = _lookup(voxels, voxels + grid.delta(offset))
        hit = np.flatnonzero(position >= 0)
        agg_n[hit] += counts[position[hit]]
        agg_s[hit] += sums[position[hit]]
        agg_o[hit] += outer[position[hit]]
    mean = agg_s / agg_n[:, None]
    cov = np.empty((len(voxels), 3, 3))
    for column, (i, j) in enumerate(pairs):
        value = agg_o[:, column] / agg_n - mean[:, i] * mean[:, j]
        cov[:, i, j] = value
        cov[:, j, i] = value
    values, vectors = np.linalg.eigh(cov)
    normal = vectors[:, :, 0]
    normal *= np.where(normal[:, 2:3] < 0, -1.0, 1.0)
    l1, l2, l3 = values[:, 2], values[:, 1], values[:, 0]
    safe = np.where(l1 > 0, l1, 1.0)
    planarity = np.where(agg_n >= 5, (l2 - l3) / safe, 0.0)
    linearity = np.where(agg_n >= 5, (l1 - l2) / safe, 0.0)
    return (normal[inverse].astype(np.float32), planarity[inverse].astype(np.float32),
            linearity[inverse].astype(np.float32))


# --------------------------------------------------------------------------- heights
INDOOR_FLOOR = ("floor",)
OUTDOOR_GROUND = ("ground", "road", "sidewalk", "curb", "manhole", "water", "low vegetation")


def height_above_floor(xyz: np.ndarray, cls: np.ndarray, floor_ids: list[int], cell: float = 1.0) -> np.ndarray:
    """Indoor: z above the local floor (10th percentile of floor points per ``cell``; reuses surface_fusion)."""
    from samcloud.colmap.surface_fusion import _local_floor_z

    floor = np.isin(cls, floor_ids)
    if floor.sum() < 50:
        return (xyz[:, 2] - np.percentile(xyz[:, 2], 2)).astype(np.float32)
    xy0 = xyz[:, :2].min(axis=0)
    out = np.empty(len(xyz), dtype=np.float32)
    floor_points = xyz[floor].astype(np.float64)
    for start in range(0, len(xyz), 10_000_000):
        block = xyz[start:start + 10_000_000]
        out[start:start + len(block)] = block[:, 2] - _local_floor_z(
            xyz, floor_points, block[:, :2].astype(np.float64), xy0, cell)
    return out


def height_above_ground(xyz: np.ndarray, cls: np.ndarray, ground_ids: list[int], cell: float = 1.0) -> np.ndarray:
    """Outdoor: z above a low-percentile DTM of the ground-like classes (reuses engine.geometry.terrain)."""
    from samcloud.engine.geometry.terrain import build_dtm, height_above_ground as hag

    ground = np.isin(cls, ground_ids)
    if ground.sum() < 50:
        return (xyz[:, 2] - np.percentile(xyz[:, 2], 2)).astype(np.float32)
    dtm, origin, size = build_dtm(xyz, ground, cell, 5.0, 3, 6.0)
    out = np.empty(len(xyz), dtype=np.float32)
    for start in range(0, len(xyz), 10_000_000):
        block = xyz[start:start + 10_000_000]
        out[start:start + len(block)] = hag(block, dtm, origin, size)
    return out


def heights(xyz, cls, table, cell: float = 1.0) -> np.ndarray:
    if table.class_set == "indoor":
        return height_above_floor(xyz, cls, table.ids_of(*INDOOR_FLOOR), cell)
    return height_above_ground(xyz, cls, table.ids_of(*OUTDOOR_GROUND), cell)


def box_mask(xyz: np.ndarray, box_min, box_max) -> np.ndarray:
    lo, hi = np.asarray(box_min, dtype=np.float32), np.asarray(box_max, dtype=np.float32)
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)
