# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared helpers of the outdoor cleanup chain: sparse voxels, components, grids, colour, step context.

Everything works on per-point arrays (1-D, length N, row aligned with ``xyz``) and is deterministic: no random
sampling, ties are broken by fixed orders (lowest class id / list order). The voxel helpers are the same
constructions as ``samcloud.tools.class_audit.geometry`` (kept here so the engine does not depend on the audit
tools).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy import ndimage

NEIGHBOURS_26 = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                          if (dx, dy, dz) != (0, 0, 0)], dtype=np.int64)
FORWARD_13 = np.array([offset for offset in NEIGHBOURS_26 if tuple(offset) > (0, 0, 0)], dtype=np.int64)
CLASS_SLOTS = 256


class CleanupError(ValueError):
    """Invalid configuration or input of the outdoor cleanup."""


@dataclass
class StepContext:
    """Everything a step may read. ``labels`` is the step's own copy; steps return the new labels."""

    xyz: np.ndarray
    rgb: np.ndarray | None
    labels: np.ndarray
    input_labels: np.ndarray          # refine input labels (never-classified -> 0)
    features: dict[str, np.ndarray]   # refine features (hag, normal_z, planarity, ..., hls, pave_rel)
    scores: dict[str, np.ndarray] | None
    id_to_name: dict[int, str]
    name_to_id: dict[str, int]
    config: dict                      # effective geometry configuration (rules incl. the cleanup's rule keys)
    frozen: np.ndarray                # never-classified points: no step may change them
    report: dict[str, Any] = field(default_factory=dict)
    snapshots: dict[str, np.ndarray] = field(default_factory=dict)

    def ids(self, names) -> np.ndarray:
        """Class ids of the given names (names unknown to the class set are skipped)."""
        return np.array([self.name_to_id[name] for name in names if name in self.name_to_id], dtype=np.int64)

    def cid(self, name: str) -> int:
        if name not in self.name_to_id:
            raise CleanupError(f"class '{name}' is not in the class set")
        return int(self.name_to_id[name])


# --------------------------------------------------------------------------- sparse voxels
class VoxelGrid:
    """Sparse voxel coordinates with a one-cell padding so neighbour offsets never wrap."""

    def __init__(self, xyz: np.ndarray, size: float, origin: np.ndarray | None = None):
        self.size = float(size)
        self.origin = (np.floor(xyz.min(axis=0) / size) * size if origin is None else np.asarray(origin)) - size
        cells = np.floor((xyz - self.origin) / size).astype(np.int64)
        self.dims = cells.max(axis=0) + 2
        if float(np.prod(self.dims.astype(np.float64))) * CLASS_SLOTS > 2 ** 62:
            raise CleanupError(f"Voxel grid too fine for the extent: {self.dims} cells at {size} m")
        self.code = (cells[:, 0] * self.dims[1] + cells[:, 1]) * self.dims[2] + cells[:, 2]

    def delta(self, offset) -> int:
        dx, dy, dz = (int(value) for value in offset)
        return (dx * int(self.dims[1]) + dy) * int(self.dims[2]) + dz


def lookup(sorted_keys: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Position of each target in ``sorted_keys`` or -1."""
    if len(sorted_keys) == 0:
        return np.full(len(targets), -1, dtype=np.int64)
    position = np.searchsorted(sorted_keys, targets)
    position = np.minimum(position, len(sorted_keys) - 1)
    hit = sorted_keys[position] == targets
    return np.where(hit, position, -1)


def same_class_components(xyz: np.ndarray, cls: np.ndarray, voxel: float, grid: VoxelGrid | None = None):
    """26-connected components of same-class occupied voxels: (point_component[N], component_class[K], size[K])."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    grid = grid or VoxelGrid(xyz, voxel)
    key = grid.code * CLASS_SLOTS + cls.astype(np.int64)
    cells, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    a_list, b_list = [], []
    for offset in FORWARD_13:
        position = lookup(cells, cells + grid.delta(offset) * CLASS_SLOTS)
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


def components(xyz: np.ndarray, mask: np.ndarray, voxel: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """26-connected components of the masked points: (indices, component id aligned with the indices)."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return idx, np.zeros(0, np.int64)
    comp, _cls, _size = same_class_components(xyz[idx], np.zeros(len(idx), np.uint8), voxel)
    return idx, comp


def group_slices(comp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(order, starts, ends): ``order[starts[k]:ends[k]]`` are the positions of the k-th component id."""
    order = np.argsort(comp, kind="stable")
    sorted_comp = comp[order]
    starts = np.flatnonzero(np.r_[True, sorted_comp[1:] != sorted_comp[:-1]])
    ends = np.r_[starts[1:], len(sorted_comp)]
    return order, starts, ends


def neighbour_hist(xyz: np.ndarray, labels: np.ndarray, idx: np.ndarray, voxel: float, n_classes: int,
                   grid: VoxelGrid | None = None) -> np.ndarray:
    """3x3x3 voxel label histogram (own voxel included) around the points ``idx``: (len(idx), n_classes) int32."""
    grid = grid or VoxelGrid(xyz, voxel)
    code = grid.code
    tcodes = np.unique(code[idx])
    offsets = np.array([0] + [grid.delta(o) for o in NEIGHBOURS_26], dtype=np.int64)
    neigh = np.unique((tcodes[:, None] + offsets[None, :]).ravel())
    pos = np.minimum(np.searchsorted(neigh, code), len(neigh) - 1)
    sel = np.flatnonzero(neigh[pos] == code)
    vox, inv = np.unique(code[sel], return_inverse=True)
    inv = inv.ravel()
    hist = np.zeros((len(vox), n_classes), np.int32)
    np.add.at(hist, (inv, np.minimum(labels[sel], n_classes - 1).astype(np.int64)), 1)
    agg = hist.copy()
    for offset in NEIGHBOURS_26:
        position = lookup(vox, vox + grid.delta(offset))
        hit = np.flatnonzero(position >= 0)
        agg[hit] += hist[position[hit]]
    return agg[lookup(vox, code[idx])]


def component_stats(xyz: np.ndarray, comp: np.ndarray, ncomp: int):
    """Per component: point count, centroid, covariance eigen-system (ascending), z min, z max."""
    n = np.bincount(comp, minlength=ncomp).astype(np.float64)
    points = xyz.astype(np.float64)
    centre = np.stack([np.bincount(comp, weights=points[:, k], minlength=ncomp) for k in range(3)], 1)
    centre /= np.maximum(n, 1)[:, None]
    d = points - centre[comp]
    cov = np.zeros((ncomp, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(comp, weights=d[:, i] * d[:, j], minlength=ncomp) / np.maximum(n, 1)
    values, vectors = np.linalg.eigh(cov)
    zmin = np.full(ncomp, np.inf)
    zmax = np.full(ncomp, -np.inf)
    np.minimum.at(zmin, comp, points[:, 2])
    np.maximum.at(zmax, comp, points[:, 2])
    return n, centre, values, vectors, zmin, zmax


def pca_normals(xyz: np.ndarray, voxel: float, grid: VoxelGrid | None = None):
    """Per-point PCA normal (nz >= 0), planarity and linearity from the 3x3x3 voxel neighbourhood."""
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
        position = lookup(voxels, voxels + grid.delta(offset))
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


# --------------------------------------------------------------------------- 2-D grids
def group_median(key: np.ndarray, values: np.ndarray):
    """(unique keys, upper median of the values per key, counts); exact, no interpolation."""
    if len(key) == 0:
        return key[:0], values[:0], np.zeros(0, np.int64)
    order = np.lexsort((values, key))
    k, v = key[order], values[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    counts = np.diff(np.r_[starts, len(k)])
    return k[starts], v[starts + counts // 2], counts


class Grid:
    """Dense 2-D grid anchored at the minimum xy of ``xy`` (all points that will ever be indexed)."""

    def __init__(self, xy: np.ndarray, cell: float):
        self.cell = float(cell)
        self.origin = xy.min(0).astype(np.float64) - 2 * cell
        ij = np.floor((xy - self.origin) / cell).astype(np.int64)
        self.shape = tuple(int(v) + 3 for v in ij.max(0))
        self.n = self.shape[0] * self.shape[1]

    def flat(self, xy: np.ndarray) -> np.ndarray:
        ij = np.floor((xy - self.origin) / self.cell).astype(np.int64)
        return ij[:, 0] * self.shape[1] + ij[:, 1]

    def dense(self, flat_keys, values, fill=np.nan, dtype=float):
        arr = np.full(self.n, fill, dtype)
        arr[flat_keys] = values
        return arr.reshape(self.shape)


def label_2d(mask: np.ndarray, connectivity: int = 4):
    """Connected components of a 2-D boolean raster (4- or 8-connected)."""
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    return ndimage.label(mask, structure=structure)


def rgb_to_lab(rgb: np.ndarray, chunk: int = 4_000_000) -> np.ndarray:
    """sRGB uint8 (N,3) -> float32 (N,3) L*, a*, b* (D65)."""
    out = np.empty((len(rgb), 3), np.float32)
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], np.float32)
    white = np.array([0.95047, 1.0, 1.08883], np.float32)
    for start in range(0, len(rgb), chunk):
        c = rgb[start:start + chunk].astype(np.float32) / 255.0
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        xyz = (lin @ matrix.T) / white
        f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
        out[start:start + chunk, 0] = 116.0 * f[:, 1] - 16.0
        out[start:start + chunk, 1] = 500.0 * (f[:, 0] - f[:, 1])
        out[start:start + chunk, 2] = 200.0 * (f[:, 1] - f[:, 2])
    return out


def hull_area_extent(xy: np.ndarray) -> tuple[float, float]:
    """(convex hull area m2, largest vertex distance m) of xy points; degenerate input gives area 0."""
    from scipy.spatial import ConvexHull

    if len(xy) < 3:
        return 0.0, 0.0
    try:
        hull = ConvexHull(xy)
    except Exception:  # noqa: BLE001 - collinear / duplicate points
        d = xy.max(0) - xy.min(0)
        return 0.0, float(np.hypot(*d))
    v = xy[hull.vertices]
    ext = np.sqrt(((v[:, None, :] - v[None, :, :]) ** 2).sum(-1)).max()
    return float(hull.volume), float(ext)


def hull_area(xy: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    if len(xy) < 3:
        return 0.0
    try:
        return float(ConvexHull(xy).volume)
    except Exception:  # noqa: BLE001
        return 0.0


def rules_passes(ctx: StepContext, class_name: str, features: dict[str, np.ndarray]) -> np.ndarray:
    """The repo class rule of ``class_name`` with the effective rule configuration (cleanup keys included)."""
    from samcloud.engine.geometry.rules import passes_for_class

    return passes_for_class(class_name, features, ctx.config.get("rules", {}))


def namespace(**values) -> SimpleNamespace:
    return SimpleNamespace(**values)
