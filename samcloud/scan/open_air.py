# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Hedges and fences that an indoor vocabulary called furniture and doors.

A station on a terrace or in a yard may be taken for an indoor one, and an indoor station sees the garden through a window.
The indoor classes have no plants and no fences.  Away from every ceiling the shape decides: leaves scatter in all directions,
furniture has surfaces; a door leaf is as high as a person and narrow, a fence is lower or goes on."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .patches import Scene
from .votes import INDOOR, OUTDOOR

CEILING, DOOR, FURNITURE, FENCE, SHRUB, TREE = 101, 103, 117, 77, 3, 5
COLUMN_M = 0.5
HOUSE_M = 1.0  # this close to a ceiling an object may belong to the house: front doors, a bench below the canopy
VOXEL_M = 0.25
SCATTER = 0.05  # smallest over largest variance of the points in a voxel; about 0.001 on a surface, 0.3 in leaves
LEAFY = 0.5  # share of the voxels of an object
LOW_M = 1.7  # lower than any door leaf
WIDE_M = 3.0  # wider than any double door
TREE_M = 1.5
SITE = (2, 3, 5, 11, 73, 74, 77)


def _parts(xyz: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """Voxel of every point and the connected object of every voxel (gaps of ``reach`` voxels are bridged)."""
    from scipy.spatial import cKDTree

    from .patches import join

    voxels, of = np.unique(np.floor(xyz / VOXEL_M).astype(np.int64), axis=0, return_inverse=True)
    pairs = cKDTree(voxels).query_pairs(reach + 0.5, p=np.inf, output_type="ndarray")
    return of.reshape(-1), join(len(voxels), *pairs.T)


def _scatter(xyz: np.ndarray, of: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per voxel: smallest over largest variance and whether there are enough points to tell."""
    count = np.bincount(of)
    local = xyz.astype(np.float64)
    local = local - np.stack([np.bincount(of, local[:, a]) / count for a in range(3)], axis=1)[of]
    spread = np.empty((len(count), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            spread[:, a, b] = spread[:, b, a] = np.bincount(of, local[:, a] * local[:, b]) / count
    values = np.linalg.eigvalsh(spread)
    return values[:, 0] / np.maximum(values[:, 2], 1e-9), count >= 8


def plants_and_fences(xyz: np.ndarray, code: np.ndarray, free: np.ndarray) -> dict[int, np.ndarray]:
    """New code -> rows of the points that get it.  ``free``: points in the open air, away from the house."""
    found: dict[int, list[np.ndarray]] = {}
    rows = np.flatnonzero(free & (code == FURNITURE))
    if len(rows):
        of, part = _parts(xyz[rows], 1)
        ratio, sure = _scatter(xyz[rows], of)
        leafy = np.bincount(part[sure], ratio[sure] >= SCATTER, part.max() + 1) >= LEAFY * np.maximum(np.bincount(part[sure], minlength=part.max() + 1), 1)
        leafy &= np.bincount(part[sure], minlength=part.max() + 1) >= 3
        own = part[of]
        height = ndimage.maximum(xyz[rows, 2], own, np.arange(part.max() + 1)) - ndimage.minimum(xyz[rows, 2], own, np.arange(part.max() + 1))
        for target, chosen in ((TREE, leafy & (height > TREE_M)), (SHRUB, leafy & (height <= TREE_M))):
            found.setdefault(target, []).append(rows[chosen[own]])
    rows = np.flatnonzero(free & (code == DOOR))
    if len(rows):
        of, part = _parts(xyz[rows], 2)
        own, index = part[of], np.arange(part.max() + 1)
        size = np.stack([ndimage.maximum(xyz[rows, a], own, index) - ndimage.minimum(xyz[rows, a], own, index) for a in range(3)], axis=1)
        fence = (size[:, 2] < LOW_M) | (np.hypot(size[:, 0], size[:, 1]) > WIDE_M)
        found.setdefault(FENCE, []).append(rows[fence[own]])
    return {target: np.concatenate(parts) for target, parts in found.items() if sum(map(len, parts))}


def _columns(xyz: np.ndarray, marks: np.ndarray, near: float) -> np.ndarray:
    """Points whose column lies within ``near`` metres of a column with several of the points ``marks``."""
    low = xyz[:, :2].min(axis=0) - 2 * near
    column = np.floor((xyz[:, :2] - low) / COLUMN_M).astype(np.int64)
    count = np.zeros(column.max(axis=0) + 1 + int(2 * near / COLUMN_M), dtype=np.int64)
    np.add.at(count, tuple(column[marks].T), 1)
    held = ndimage.binary_opening(ndimage.binary_closing(np.pad(count >= 5, 3), np.ones((3, 3))), np.ones((3, 3)))[3:-3, 3:-3]
    held = ndimage.binary_fill_holes(held)  # a hall or a stairwell whose ceiling nobody scanned
    return ndimage.binary_dilation(held, np.ones((3, 3)), iterations=int(near / COLUMN_M))[tuple(column.T)]


def open_air(scene: Scene) -> None:
    """The rule for ``apply_rules``; runs last, the votes belong to the old zone."""
    indoor = scene.zone == INDOOR
    ceiling, site = scene.has(CEILING) & indoor, scene.has(*SITE) & (scene.zone == OUTDOOR)
    if not ceiling.any() or not site.any():
        return
    free = indoor & ~_columns(scene.xyz, ceiling, HOUSE_M)
    for code, rows in plants_and_fences(scene.xyz, scene.code, free).items():
        rows = rows[scene.number[OUTDOOR, code] > 0]
        scene.zone[rows] = OUTDOOR
        scene.assign(rows, code, 50)
