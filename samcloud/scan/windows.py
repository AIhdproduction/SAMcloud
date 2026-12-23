# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Windows: the laser returns from frames and blinds in the plane of the window, or passes the glass."""

import cv2
import numpy as np

from .patches import PATCH, Scene
from .reflections import find_panes, scanner_positions

_CLOSE, _LEAST = .6, .25  # metres (an even number of patches), gap between parts of one window; m2 of window patches that make a window
_IN_PLANE, _BEHIND, _RANGE = .08, .4, 40.  # metres; blinds and reveals are up to 0.4 m behind the plane of the wall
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
    rows = rows[np.argsort(scene.patches.of[rows], kind="stable")]
    patch, start = np.unique(scene.patches.of[rows], return_index=True)
    centre, parts = scene.patches.centre[patch], np.split(rows, start[1:])
    kernel = np.ones((round(_CLOSE / PATCH) + 1,) * 2, np.uint8)
    for pane in find_panes(scene):
        if pane.window.sum() * PATCH ** 2 < _LEAST:
            continue
        outline = np.pad(pane.window.astype(np.uint8), len(kernel))
        outline = cv2.morphologyEx(outline, cv2.MORPH_CLOSE, kernel)[(slice(len(kernel), -len(kernel)),) * 2] > 0
        low, high = _bounds(pane)
        close = np.flatnonzero(((centre >= low) & (centre <= high)).all(axis=1))
        close = close[np.abs((centre[close] - pane.centre) @ pane.normal) <= _IN_PLANE + PATCH]
        if not len(close):
            continue
        near = np.concatenate([parts[number] for number in close])
        near = near[np.abs((scene.xyz[near] - pane.centre) @ pane.normal) <= _IN_PLANE]
        near = near[pane.at(scene.xyz[near], outline)]
        scene.assign(near, WINDOW, 50)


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
