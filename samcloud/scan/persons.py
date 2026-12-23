# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Moving persons in the cloud of static scans.

Two signs have to agree: the image of the station shows a person at the point, and another station looked through it.
A person who is only in the image has points of the background there, which nobody looked through.
"""

import numpy as np

from .patches import Scene
from .reflections import scanner_positions
from .visibility import DepthCube

MOVED = 2  # bit of the LAZ field "flags", next to ``transfer.REFLECTION``
_CUBE, _RANGE = 600, 15.  # px of a cube face (0.15 deg); metres
_FREE, _SAME = (.15, .03), (.05, .01)  # metres + share of the depth: clearly behind; the same surface
_LEAST = 50  # cells of one person


def find_persons(scene: Scene, scanners: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Those of the ``candidates`` (cells an image shows as a person) that belong to a moving person."""
    cells = scene.cells
    if len(candidates) < _LEAST:
        return np.empty(0, np.int64)
    order = np.argsort(cells.station, kind="stable")
    starts = np.searchsorted(cells.station[order], np.arange(len(scanners) + 1))
    through, solid = np.zeros((2, len(candidates)), bool)
    for station, scanner in enumerate(scanners.astype(np.float32)):
        away = np.linalg.norm(scene.xyz[candidates] - scanner, axis=1)
        rows = np.flatnonzero((away <= _RANGE) & (cells.station[candidates] != station) & ~solid)
        own = order[starts[station]:starts[station + 1]]
        if not len(rows) or not len(own):
            continue
        cube = DepthCube(_CUBE)  # only what this station measured itself, a person never hides itself
        for part in np.array_split(own, len(own) // 1_000_000 + 1):
            cube.add(scene.xyz[part] - scanner, np.full(len(part), .02, np.float32))
        cube.finish()
        index, depth = cube.locate(scene.xyz[candidates[rows]] - scanner)
        front = cube.front[index]
        through[rows] |= front > depth + _FREE[0] + _FREE[1] * depth
        solid[rows] |= (front > 0) & (np.abs(front - depth) <= _SAME[0] + _SAME[1] * depth)
    moved = candidates[through & ~solid]
    if not len(moved):
        return moved
    patch, of = np.unique(scene.patches.of[moved], return_inverse=True)
    group = scene.patches.groups(patch)[of]
    return moved[np.bincount(group)[group] >= _LEAST]


def shown_as_person(cells, workspace) -> np.ndarray:
    """Cells where the panorama of the station that measured them shows a person."""
    from .classify import MOVERS, SamEvidence, _in_view, _person, panorama_views

    evidence = SamEvidence(workspace.dense.parent.parent, workspace,
                           dict.fromkeys({station["scene"] for station in workspace.stations}, MOVERS))
    found = [np.empty(0, np.int64)]
    for panorama in workspace.panoramas:
        masks = [(view, _person(evidence.load(panorama, "movers", view)[0]))
                 for view in panorama_views(panorama, "movers")]
        if any(mask.any() for _, mask in masks):
            own = np.flatnonzero(cells.station == panorama.station)
            xyz = panorama.to_image(cells.xyz[own])
            for view, mask in masks:
                rows, uv, _ = _in_view(view, xyz, len(mask))
                found.append(own[rows[mask[uv[:, 1], uv[:, 0]]]])
    return np.unique(np.concatenate(found))


def persons(scene: Scene, workspace) -> None:
    """Flag the points of moving persons; their class stays."""
    if workspace.mode != "slam":  # a moving scanner has no single viewpoint per point
        rows = find_persons(scene, scanner_positions(workspace), shown_as_person(scene.cells, workspace))
        scene.result["flags"][rows] |= MOVED
