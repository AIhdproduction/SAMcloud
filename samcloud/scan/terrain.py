# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Terrain model (lowest heights on a 0.5 m grid, triangles, 3 cm band) from our own project Nomivox, commit 8ad43b41.
"""Ground: one terrain surface outdoors, and its edge to the floor indoors."""

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from .patches import Scene
from .transfer import SUPPRESSED
from .votes import INDOOR, OUTDOOR

GROUND = (2, 11, 73)  # ground, road, sidewalk: surfaces that differ only in their material
_GROUND_LIKE = (*GROUND, 74, 75, 82)
_CELL, _GAP, _NEAR, _SLOPE, _BAND = .5, 5., 1., .75, .03  # metres and rise per metre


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
    rows = np.flatnonzero(outdoor & level & scene.has(6, 72, 77))  # open cells follow their neighbours after the rules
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


# --------------------------------------------------------------------------- the edge between floor and ground

_COLUMN, _ROOM = .3, (1.8, 4.5)  # metres; height of a ceiling above the floor
_COVERED, _AROUND = .5, .45  # share of the level patches within this distance in metres that lie below a ceiling


def _covered(centre: np.ndarray, ceiling: np.ndarray, top: float) -> np.ndarray:
    """True where a ceiling point lies in the column above, at least a room height and at most ``top`` higher."""
    floor = min(centre[:, 2].min(), ceiling[:, 2].min())

    def key(xyz, height):
        index = np.floor(xyz[:, :2] / _COLUMN).astype(np.int64) + (1 << 18)
        return (index[:, 0] << 41) + (index[:, 1] << 22) + ((height - floor) * 1000).astype(np.int64)

    known = np.sort(key(ceiling, ceiling[:, 2]))
    first = np.searchsorted(known, key(centre, centre[:, 2] + _ROOM[0]))
    return known[np.minimum(first, len(known) - 1)] <= key(centre, centre[:, 2] + top)


def _minority(patches, rows: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """Those of the ascending ``rows`` that are not ``sure`` in connected groups where most are."""
    if not len(rows):
        return rows
    group = patches.groups(rows)
    share = np.bincount(group, sure) / np.bincount(group)
    return rows[~sure & (share[group] >= .5)]


def zones(scene: Scene) -> None:
    """Floor below a ceiling is indoors, floor in the open is ground.

    Through an open door an outdoor station sees the floor and an indoor station the forecourt, so the zone follows
    the stations instead of the building. Has to run after the rules that read votes: those belong to the old zone.
    """
    from .rules import BUILDING, CEILING, FLOOR

    patches = scene.patches
    # one code and zone per patch is enough for surfaces
    member = np.zeros(len(patches), np.int64)
    member[patches.of] = np.arange(len(patches.of))
    code, zone = scene.code[member], scene.zone[member]
    level = patches.flat & (np.abs(patches.normal[:, 2]) > .9)
    ceiling = scene.xyz[scene.has(CEILING) & (scene.zone == INDOOR)]
    inside, outside = level & (zone == INDOOR) & (code == FLOOR), level & (zone == OUTDOOR) & np.isin(code, GROUND)
    wrong = level & (zone == OUTDOOR) & np.isin(code, (1, BUILDING, *_GROUND_LIKE))
    if not len(ceiling) or not inside.any() or not outside.any():
        return
    rows = np.flatnonzero(inside | wrong)  # wrong includes outside
    centre = patches.centre[rows]
    near, count = cKDTree(centre).query(centre, k=32, distance_upper_bound=_AROUND, workers=4)[1], len(rows)
    room, any_ceiling = (np.append(_covered(centre, ceiling, top), False)[near].sum(axis=1)
                         >= _COVERED * (near < count).sum(axis=1) for top in (_ROOM[1], 100.))
    for area, target in ((room, inside), (~any_ceiling & (inside | outside)[rows], outside)):
        moved = _minority(patches, rows[area], target[rows[area]])
        if not len(moved):
            continue
        mark = np.zeros(len(patches), bool)
        mark[moved] = True
        # a suppressed cell keeps its class, so also its zone
        cells = np.flatnonzero(mark[patches.of] & (scene.result["evidence"] != SUPPRESSED)
                               & (scene.zone != (INDOOR if target is inside else OUTDOOR)))
        if target is inside:
            scene.zone[cells] = INDOOR
            scene.assign(cells, FLOOR, 50)
        else:
            known = np.flatnonzero(outside)
            nearest = cKDTree(patches.centre[known]).query(patches.centre[patches.of[cells]], workers=4)[1]
            scene.zone[cells] = OUTDOOR
            scene.assign(cells, code[known[nearest]], 50)
