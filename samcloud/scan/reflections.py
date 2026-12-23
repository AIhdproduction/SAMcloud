# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Principle (mirrored geometry behind an opening of a wall) from our own project Nomivox, commit 8ad43b41.
"""Points a static scanner measured in a mirror or a pane of glass.

Such a point lies behind the pane, and its mirror image lies on a surface in front of it that the same scanner has
measured. A real room behind glass or an open door does not show this symmetry, except for floors and ceilings,
which therefore prove nothing. A surface that another station measured without looking through the pane is real.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .patches import PATCH, Scene
from .transfer import REFLECTION
from .votes import cell_keys, find_keys

_RANGE = 12.  # metres from the scanner to the pane
_AREA, _SEARCH = 1., 1.5  # m2 of the smallest wall with a pane; metres from an opening to its edges
_BEHIND, _SAME, _REAL = .1, .05, .03  # metres behind the pane; to the mirrored surface; to a point that proves reality
_CELLS, _SYMMETRY, _HINTED = 60, .6, .4  # smallest group; share of mirrored cells, lower where images show a mirror
_SAMPLE = 5_000
_SEEN = .1  # share of a group that other stations measured, from which on it is real


@dataclass
class Pane:
    """A vertical plane with a raster of its openings (empty but framed, or window) and of its windows alone."""

    centre: np.ndarray
    normal: np.ndarray
    along: np.ndarray
    low: np.ndarray
    open: np.ndarray
    window: np.ndarray

    def crossing(self, scanner: np.ndarray, xyz: np.ndarray, behind: float = _BEHIND) -> np.ndarray:
        """True where the ray from the scanner passes an opening at least ``behind`` metres before the point."""
        side = float((scanner - self.centre) @ self.normal)
        depth = (xyz - self.centre) @ self.normal
        result = np.zeros(len(xyz), bool)
        rows = np.flatnonzero(depth * np.sign(side) <= -behind)
        result[rows] = self.at(scanner + (xyz[rows] - scanner) * (side / (side - depth[rows]))[:, None], self.open)
        return result

    def at(self, xyz: np.ndarray, raster: np.ndarray) -> np.ndarray:
        """Value of a raster of this plane at the points, False outside."""
        local = xyz - self.centre
        pixel = np.floor((np.column_stack((local @ self.along, local[:, 2])) - self.low) / PATCH).astype(np.int64)
        inside = ((pixel >= 0) & (pixel < raster.shape)).all(axis=1)
        result = np.zeros(len(xyz), bool)
        result[inside] = raster[tuple(pixel[inside].T)]
        return result

    def in_range(self, scanner: np.ndarray, limit: float) -> bool:
        local = scanner - self.centre
        plane = np.array([local @ self.along, local[2]])
        outside = np.maximum(0, np.maximum(self.low - plane, plane - self.low - np.array(self.open.shape) * PATCH))
        distance = abs(local @ self.normal)
        return distance > _BEHIND and np.hypot(distance, np.linalg.norm(outside)) <= limit

    def mirrored(self, xyz: np.ndarray) -> np.ndarray:
        return xyz - 2 * ((xyz - self.centre) @ self.normal)[:, None] * self.normal


def _framed(occupied: np.ndarray) -> np.ndarray:
    """Empty pixels with something occupied within reach on at least three of four sides."""
    reach, sides = round(_SEARCH / PATCH), np.zeros(occupied.shape, np.uint8)
    for axis in (0, 1):
        place = np.arange(occupied.shape[axis]).reshape((-1, 1) if axis == 0 else (1, -1))
        for flip in (False, True):
            raster = np.flip(occupied, axis) if flip else occupied
            last = np.maximum.accumulate(np.where(raster, place, -10 ** 6), axis=axis)
            near = place - last <= reach
            sides += np.flip(near, axis) if flip else near
    return ~occupied & (sides >= 3)


def find_panes(scene: Scene, code: int = 104) -> list[Pane]:
    """Vertical planes with openings or with patches of a class (window), which are the ``glass`` of the pane."""
    patches = scene.patches
    segment, planes = patches.planes
    window = np.bincount(patches.of, scene.has(code), len(patches)) > np.bincount(patches.of, minlength=len(patches)) / 2
    rows = np.flatnonzero(patches.flat & (np.abs(patches.normal[:, 2]) < .2))
    rows = rows[np.bincount(segment[rows], minlength=planes)[segment[rows]] * PATCH ** 2 >= _AREA]
    rows, result = rows[np.argsort(segment[rows], kind="stable")], []
    for part in np.split(rows, np.flatnonzero(np.diff(segment[rows])) + 1) if len(rows) else ():
        centre = patches.centre[part].mean(axis=0)
        normal = np.linalg.eigh(np.cov((patches.centre[part, :2] - centre[:2]).T))[1][:, 0]
        normal = np.append(normal, 0.)
        along = np.array([-normal[1], normal[0], 0.])
        local = patches.centre[part] - centre
        if np.quantile(np.abs(local @ normal), .9) > .04:  # a curved wall is no mirror
            continue
        plane = np.column_stack((local @ along, local[:, 2]))
        low = plane.min(axis=0) - PATCH / 2
        pixel = np.floor((plane - low) / PATCH).astype(np.int64)
        occupied, glass = np.zeros((2, *pixel.max(axis=0) + 1), bool)
        occupied[tuple(pixel.T)] = True
        glass[tuple(pixel[window[part]].T)] = True
        opening = _framed(occupied) | glass
        if opening.any():
            result.append(Pane(centre, normal, along, low, opening, glass))
    return result


def find_reflections(scene: Scene, scanners: np.ndarray, measured_by) -> np.ndarray:
    """Numbers of the reflected cells. ``scanners[s]`` is the position of station s.

    ``measured_by(rows)`` returns (position in ``rows``, xyz, station) of the points of all stations close to these
    cells.
    """
    panes, cells, patches = find_panes(scene), scene.cells, scene.patches
    level = patches.flat & (np.abs(patches.normal[:, 2]) > .8)
    order = np.argsort(cells.station, kind="stable")
    starts = np.searchsorted(cells.station[order], np.arange(len(scanners) + 1))
    found = []
    for station, scanner in enumerate(scanners):
        own = np.sort(order[starts[station]:starts[station + 1]])
        near = [pane for pane in panes if pane.in_range(scanner, _RANGE)]
        if len(own) < _CELLS or not near:
            continue
        xyz, tree = scene.xyz[own].astype(np.float64), None
        for pane in near:
            behind = np.flatnonzero(pane.crossing(scanner, xyz))
            upright = behind[~level[patches.of[own[behind]]]]
            if len(upright) < _CELLS:
                continue
            tree = tree or cKDTree(xyz, balanced_tree=False, compact_nodes=False)
            sample = upright[::max(1, len(upright) // _SAMPLE)]
            hinted = scene.result["mirror"][own[sample]].mean() > .3
            if _symmetric(tree, pane, xyz[sample]).mean() < (_HINTED if hinted else _SYMMETRY):
                continue
            # through glass the scanner sees both: only cells with a mirror image in front are reflections
            behind = behind[_symmetric(tree, pane, xyz[behind])]
            rows = own[behind]
            position, others, source = measured_by(rows)
            real = np.zeros(len(rows), bool)
            for other in np.unique(source):
                points = np.flatnonzero(source == other)
                if other != station:
                    direct = points[~pane.crossing(scanners[other], others[points])]
                    close = np.linalg.norm(others[direct] - scene.xyz[rows[position[direct]]], axis=1) <= _REAL
                    real[position[direct[close]]] = True
            # another station measures a real surface at least in part; a few cells prove nothing
            patch, of = np.unique(patches.of[rows], return_inverse=True)
            group = patches.groups(patch)[of]
            size = np.bincount(group)
            unreal = (size >= _CELLS) & (np.bincount(group, real) < _SEEN * size)
            found.append(rows[~real & unreal[group]])
    return np.unique(np.concatenate(found)) if found else np.empty(0, np.int64)


def _symmetric(tree: cKDTree, pane: Pane, xyz: np.ndarray) -> np.ndarray:
    return np.isfinite(tree.query(pane.mirrored(xyz), distance_upper_bound=_SAME, workers=4)[0])


def scanner_positions(workspace) -> np.ndarray:
    return np.array([np.subtract(s["scanner_position"] or s.get("camera_position") or workspace.origin,
                                 workspace.origin) for s in workspace.stations], np.float64)


def points_near(cells, points):
    """The function ``measured_by`` for the points of an import: those in the cells around the wanted ones."""
    steps = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]) * .02

    def measured_by(rows: np.ndarray):
        around = np.unique(cell_keys((cells.xyz[rows][:, None] + steps).reshape(-1, 3)))
        low, high = cells.xyz[rows].min(axis=0) - .05, cells.xyz[rows].max(axis=0) + .05
        blocks = ((points.low <= high) & (points.high >= low)).all(axis=1)
        xyz, station = [np.empty((0, 3), np.float32)], [np.empty(0, np.uint16)]
        for part in points.chunks(blocks=blocks):
            close = np.asarray(points.xyz[part])
            keep = ((close >= low) & (close <= high)).all(axis=1)
            keep[keep] = find_keys(around, cell_keys(close[keep])) >= 0
            xyz.append(close[keep])
            station.append(np.asarray(points.station[part])[keep])
        xyz, station = np.concatenate(xyz), np.concatenate(station)
        position = cKDTree(cells.xyz[rows]).query(xyz, workers=4)[1] if len(xyz) else np.empty(0, np.int64)
        return position, xyz, station
    return measured_by


def reflections(scene: Scene, workspace) -> None:
    """Flag the reflections of static scans; their class stays."""
    if workspace.mode == "slam":  # a moving scanner has no single viewpoint per point
        return
    rows = find_reflections(scene, scanner_positions(workspace), points_near(scene.cells, workspace.points))
    scene.result["flags"][rows] |= REFLECTION
