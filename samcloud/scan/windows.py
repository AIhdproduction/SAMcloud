# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Doors and windows in a wall plane: the laser returns from frames and blinds in the plane of the window, or passes the glass."""

import cv2
import numpy as np

from .patches import PATCH, Scene
from .reflections import find_panes, scanner_positions

_CLOSE, _LEAST = .6, .25  # metres (an even number of patches) between parts of a window; m2 that make a window
_IN_PLANE, _BEHIND, _RANGE = .08, .4, 40.  # metres; blinds and reveals are up to 0.4 m behind the plane of the wall
_LEAF = (1.4, 2.6)  # metres between the posts of a door; between its top and the floor
_HINT = .2  # share of its votes a cell with another class needs for the window


def _bounds(pane) -> tuple[np.ndarray, np.ndarray]:
    size = np.array(pane.open.shape) * PATCH
    corners = np.array([pane.centre + pane.along * u + np.array([0, 0, 1.]) * v
                        for u in (pane.low[0], pane.low[0] + size[0]) for v in (pane.low[1], pane.low[1] + size[1])])
    return corners.min(axis=0) - _IN_PLANE - PATCH, corners.max(axis=0) + _IN_PLANE + PATCH


def windows(scene: Scene) -> None:
    """Undecided cells in the plane and within the outline of a window belong to it."""
    from .rules import BUILDING, STEEL, WALL, WINDOW

    rows = np.flatnonzero(scene.has(1, WALL, STEEL, BUILDING))
    rows = rows[(scene.code[rows] == 1) | (scene.share(rows, WINDOW) >= _HINT * 255)]
    kernel = np.ones((round(_CLOSE / PATCH) + 1,) * 2, np.uint8)

    def outline(raster):
        padded = cv2.morphologyEx(np.pad(raster.astype(np.uint8), len(kernel)), cv2.MORPH_CLOSE, kernel)
        return padded[(slice(len(kernel), -len(kernel)),) * 2] > 0

    _fill(scene, rows, WINDOW, outline)


def door_leaves(scene: Scene) -> None:
    """The leaf between the posts of a door is a door.

    Stations that found the door open show the room behind it at the place of the leaf, so its own votes mislead.
    """
    from .rules import DOOR, ELECTRICAL

    _fill(scene, np.flatnonzero(~scene.has(DOOR, ELECTRICAL)), DOOR, _between_posts)


def _between_posts(raster: np.ndarray) -> np.ndarray:
    """Pixels with door on the left and the right within a door width, and above or below within a door height."""
    def nearest(axis, flip):
        source = np.flip(raster, axis) if flip else raster
        place = np.arange(raster.shape[axis]).reshape((-1, 1) if axis == 0 else (1, -1))
        gap = place - np.maximum.accumulate(np.where(source, place, -10 ** 6), axis=axis)
        return np.flip(gap, axis) if flip else gap

    wide = nearest(0, False) + nearest(0, True) <= round(_LEAF[0] / PATCH)
    return wide & (np.minimum(nearest(1, False), nearest(1, True)) <= round(_LEAF[1] / PATCH))


def _fill(scene: Scene, rows: np.ndarray, code: int, outline) -> None:
    """Give those of the ``rows`` this class that lie in the ``outline`` of its raster in a vertical plane."""
    rows = rows[np.argsort(scene.patches.of[rows], kind="stable")]
    patch, start = np.unique(scene.patches.of[rows], return_index=True)
    centre, parts = scene.patches.centre[patch], np.split(rows, start[1:])
    for pane in find_panes(scene, code):
        if pane.window.sum() * PATCH ** 2 < _LEAST:
            continue
        low, high = _bounds(pane)
        close = np.flatnonzero(((centre >= low) & (centre <= high)).all(axis=1))
        close = close[np.abs((centre[close] - pane.centre) @ pane.normal) <= _IN_PLANE + PATCH]
        if not len(close):
            continue
        near = np.concatenate([parts[number] for number in close])
        near = near[np.abs((scene.xyz[near] - pane.centre) @ pane.normal) <= _IN_PLANE]
        scene.assign(near[pane.at(scene.xyz[near], outline(pane.window))], code, 50)


def behind_glass(scene: Scene, workspace) -> None:
    """What a scanner measured through a window is the room or the street behind it, although the image shows a window."""
    if workspace.mode == "slam":  # a moving scanner has no single viewpoint per point
        return
    find_behind_glass(scene, scanner_positions(workspace))


def find_behind_glass(scene: Scene, scanners: np.ndarray) -> None:
    from .rules import WINDOW

    rows = np.flatnonzero(scene.has(WINDOW))
    panes, station = find_panes(scene), scene.cells.station[rows]
    for number in np.unique(station):
        own = rows[station == number]
        xyz, behind = scene.xyz[own].astype(np.float64), np.zeros(len(own), bool)
        for pane in panes:
            if pane.in_range(scanners[number], _RANGE):
                behind |= pane.crossing(scanners[number], xyz, _BEHIND)
        scene.reject(own[behind], WINDOW)
