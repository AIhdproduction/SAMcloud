# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Terrain model (lowest heights on a 0.5 m grid, triangles, 3 cm band) from our own project Nomivox, commit 8ad43b41.
"""Ground outdoors: one terrain surface, and one class where road, sidewalk and ground alternate at random."""

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from .patches import Scene, patch_keys, step_key
from .votes import OUTDOOR, find_keys

GROUND = (2, 11, 73)  # ground, road, sidewalk: surfaces that differ only in their material
_GROUND_LIKE = (*GROUND, 74, 75, 82)
_CELL, _GAP, _NEAR, _SLOPE, _BAND = .5, 5., 1., .75, .03  # metres and rise per metre
_MIXED, _ROUNDS = .1, 6  # metres, grid of the pooled votes
_MARGIN = 64  # lead (0..255) that keeps the own class of a cell


class Terrain:
    """Triangulated heights of the ground cells, at the border the nearest one; NaN where no ground is near."""

    def __init__(self, xyz: np.ndarray):
        nodes = _lowest(xyz.astype(np.float64))
        self.triangles = None
        if len(nodes) >= 3:
            distance, near = cKDTree(nodes[:, :2]).query(nodes[:, :2], k=min(5, len(nodes)))
            steep = np.abs(nodes[near[:, 1:], 2] - nodes[:, 2:]) / np.maximum(distance[:, 1:], 1e-9)
            nodes = nodes[(steep <= _SLOPE).any(axis=1)]
        if len(nodes) >= 3:
            try:
                self.triangles = Delaunay(nodes[:, :2])
            except QhullError:  # all nodes on one line
                return
            corners = nodes[self.triangles.simplices]
            self.nodes = cKDTree(nodes[:, :2])
            self.node_heights = nodes[:, 2]
            edges = np.linalg.norm(corners[:, :, :2] - np.roll(corners, 1, axis=1)[:, :, :2], axis=2)
            self.valid = edges.max(axis=1) <= _GAP
            self.heights = corners[:, :, 2]

    def height(self, xy: np.ndarray) -> np.ndarray:
        result = np.full(len(xy), np.nan)
        if self.triangles is None:
            return result
        xy = xy.astype(np.float64)
        simplex = self.triangles.find_simplex(xy)
        rows = np.flatnonzero((simplex >= 0) & self.valid[simplex])
        transform = self.triangles.transform[simplex[rows]]
        two = np.einsum("nij,nj->ni", transform[:, :2], xy[rows] - transform[:, 2])
        weights = np.column_stack((two, 1 - two.sum(axis=1)))
        result[rows] = (weights * self.heights[simplex[rows]]).sum(axis=1)
        rest = np.flatnonzero(np.isnan(result))
        distance, node = self.nodes.query(xy[rest], distance_upper_bound=_NEAR, workers=4)
        near = np.isfinite(distance)
        result[rest[near]] = self.node_heights[node[near]]
        return result


def _lowest(xyz: np.ndarray) -> np.ndarray:
    """Per 0.5 m column the point at the lower tenth of the heights."""
    if not len(xyz):
        return np.empty((0, 3))
    index = np.floor(xyz[:, :2] / _CELL).astype(np.int64)
    column = index[:, 0] * (1 << 24) + index[:, 1]
    order = np.lexsort((xyz[:, 2], column))
    start = np.flatnonzero(np.append(True, np.diff(column[order]) != 0))
    count = np.diff(np.append(start, len(order)))
    return xyz[order[start + (.1 * (count - 1)).astype(np.int64)]]


def ground(scene: Scene) -> None:
    """Level outdoor cells on the terrain become ground; steep or raised cells stop being ground."""
    patches, outdoor = scene.patches, scene.zone == OUTDOOR
    slope = np.abs(patches.normal[:, 2])
    level = (patches.flat & (slope > .8))[patches.of]
    family = scene.has(*_GROUND_LIKE)
    terrain = Terrain(scene.xyz[outdoor & family & level])
    rows = np.flatnonzero(outdoor & level & scene.has(1, 6, 72, 77, 100))
    height = scene.xyz[rows, 2] - terrain.height(scene.xyz[rows, :2])
    rows = rows[np.abs(height) <= _BAND]
    source = np.flatnonzero(outdoor & scene.has(*GROUND) & level)
    if len(rows) and len(source):
        distance, nearest = cKDTree(scene.xyz[source]).query(scene.xyz[rows], distance_upper_bound=.5, workers=4)
        found = np.isfinite(distance)
        scene.assign(rows[found], scene.code[source[nearest[found]]])
    wall = (patches.flat & (slope < .3))[patches.of]
    rows = np.flatnonzero(outdoor & wall & scene.has(*GROUND))
    height = scene.xyz[rows, 2] - terrain.height(scene.xyz[rows, :2])
    scene.reject(rows[height > .3], *_GROUND_LIKE)
    _harmonise(scene, np.flatnonzero(outdoor & scene.has(*GROUND)))


def _harmonise(scene: Scene, rows: np.ndarray) -> None:
    """Cells that are undecided between road, sidewalk and ground follow the pooled votes around them."""
    if not len(rows):
        return
    votes = scene.votes(rows, GROUND)
    places, place = np.unique(patch_keys(scene.xyz[rows], _MIXED), return_inverse=True)
    pooled = np.stack([np.bincount(place, votes[:, column]) for column in range(len(GROUND))], axis=1)
    around = [[find_keys(places, places + sign * step_key(*step)) for sign in (-1, 1)]
              for step in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    for _ in range(_ROUNDS):  # axis by axis, together a smooth weight that falls off to 0 at 0.6 m
        for before, after in around:
            pooled = pooled + sum(np.where((other >= 0)[:, None], pooled[other], 0) for other in (before, after))
    best = pooled.argmax(axis=1)[place]
    undecided = votes.max(axis=1) - votes[np.arange(len(rows)), best] <= _MARGIN
    scene.assign(rows[undecided], np.array(GROUND, np.uint8)[best[undecided]])
