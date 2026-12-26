# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Principles (stepped profile, votes per plane or object) follow our own project Nomivox, commit 8ad43b41.
"""Geometric corrections of the scan classes, the hook ``rules`` of ``Classifier.run``.

Only classes and flags change, never points. A rule corrects what the geometry contradicts; it never guesses a class
the votes know nothing about.
"""

import time

import numpy as np
from scipy.spatial import cKDTree

from .patches import PATCH, Scene, join, patch_keys

FLOOR, WALL, CEILING, DOOR, WINDOW, STAIRS, RAILING, ELECTRICAL, FURNITURE = 102, 100, 101, 103, 104, 105, 107, 113, 117
GROUND, SIDEWALK, BUILDING, STEEL, FENCE = 2, 73, 6, 110, 77


# --------------------------------------------------------------------------- stairs

_RISE, _GOING = (.10, .23), (.17, .60)  # metres; low outdoor and hall stairs have deep treads
_NODE = .05
_TREAD = (.10, .75)  # depth of one tread in metres; a deeper surface is a landing or floor
_REACH = 1.2  # metres around a voted stair


def _treads(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(nodes, tread of every node, verified treads): treads that belong to a flight of at least three steps.

    A node is the top of the points in a 5 cm column with nothing directly above it. Nodes at one height form a
    tread. On a ramp all nodes are joined to one wide surface, so it never looks like steps.
    """
    column = np.floor(xyz[:, :2].astype(np.float64) / _NODE).astype(np.int64)
    column = (column[:, 0] << 24) + column[:, 1]
    order = np.lexsort((xyz[:, 2], column))
    column, z = column[order], xyz[order, 2]
    top = np.append((column[1:] != column[:-1]) | (z[1:] - z[:-1] > .08), True)
    nodes = xyz[order[top]].astype(np.float64)
    grid = np.column_stack((np.floor(nodes[:, :2] / _NODE), nodes[:, 2] / .02))
    pairs = cKDTree(grid).query_pairs(1.01, p=np.inf, output_type="ndarray")
    tread = join(len(nodes), *pairs.T)
    count = np.bincount(tread)
    centre = np.stack([np.bincount(tread, nodes[:, axis]) / count for axis in range(3)], axis=1)
    local = nodes - centre[tread]
    xx, yy, xy = (np.bincount(tread, local[:, a] * local[:, b]) / count for a, b in ((0, 0), (1, 1), (0, 1)))
    angle = .5 * np.arctan2(2 * xy, xx - yy)
    along = np.column_stack((np.cos(angle), np.sin(angle)))  # the long side of the tread
    mean, half = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
    length, depth = (np.sqrt(12 * np.maximum(value, 0)) for value in (mean + half, mean - half))
    fits = np.flatnonzero((count >= 8) & (depth >= _TREAD[0] - _NODE) & (depth <= _TREAD[1]) & (length >= .3))
    verified = np.zeros(len(count), bool)
    if len(fits) < 3:
        return nodes, tread, verified
    low, high = fits[cKDTree(centre[fits, :2]).query_pairs(1.5, output_type="ndarray")].T
    swap = centre[low, 2] > centre[high, 2]
    low, high = np.where(swap, high, low), np.where(swap, low, high)
    across = centre[high] - centre[low]
    steps = np.where(across[:, 2] > _RISE[1], 2, 1)  # one hidden tread between two visible ones is common
    rise = across[:, 2] / steps
    going = np.abs(across[:, 0] * along[low, 1] - across[:, 1] * along[low, 0]) / steps
    aside = np.abs((across[:, :2] * along[low]).sum(axis=1))
    step = (rise >= _RISE[0]) & (rise <= _RISE[1]) & (going >= _GOING[0]) & (going <= _GOING[1])
    step &= aside <= (length[low] + length[high]) / 2
    low, high, rise, direction = low[step], high[step], rise[step], across[step, :2]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    # two steps in the same direction with an equal rise make three verified treads
    by_low = np.argsort(low, kind="stable")
    first, last = np.searchsorted(low[by_low], high, "left"), np.searchsorted(low[by_low], high, "right")
    for below, (start, stop) in enumerate(zip(first, last)):
        above = by_low[start:stop]
        above = above[(direction[above] @ direction[below] >= .7) & (np.abs(rise[above] - rise[below]) <= .03)]
        if len(above):
            verified[[low[below], high[below], *high[above]]] = True
    return nodes, tread, verified


def stairs(scene: Scene) -> None:
    """Stairs need at least three steps; other flat surfaces go back, and steps inside a flight become stairs."""
    rows = np.flatnonzero(scene.has(STAIRS))
    if not len(rows):
        return
    patches = scene.patches
    # Steps the votes gave to the floor count for the profile too. The reach has to be wider than a tread is deep, so
    # that the floor beside the flight never looks like one.
    voted = np.zeros(len(patches), bool)
    voted[patches.of[rows]] = True
    close = np.flatnonzero(~voted & ~(patches.flat & (np.abs(patches.normal[:, 2]) < .5)))
    distance = cKDTree(patches.centre[voted]).query(patches.centre[close], distance_upper_bound=_REACH, workers=4)[0]
    around = np.zeros(len(patches), bool)
    around[close[np.isfinite(distance)]] = True
    profile = np.flatnonzero(scene.has(FLOOR, GROUND, SIDEWALK, 1) & around[patches.of])
    nodes, tread, verified = _treads(scene.xyz[np.concatenate((rows, profile))])
    good = verified[tread]
    if good.any():
        flight = cKDTree(nodes[good])
        far = ~np.isfinite(flight.query(scene.xyz[rows], distance_upper_bound=1., workers=4)[0])
        # steps the votes gave to the floor or the wall: at the height of a verified tread, right at its nodes
        low, high = nodes[good].min(axis=0) - .2, nodes[good].max(axis=0) + .2
        near = np.flatnonzero(scene.has(FLOOR, GROUND, SIDEWALK, WALL, 1)
                              & ((scene.xyz >= low) & (scene.xyz <= high)).all(axis=1))
        distance, node = flight.query(scene.xyz[near], distance_upper_bound=.12, workers=4)
        near, node = near[np.isfinite(distance)], node[np.isfinite(distance)]
        level = np.abs(scene.xyz[near, 2] - nodes[good][node, 2]) <= .03
        patch = patches.of[near]
        level &= ~(patches.flat[patch] & (np.abs(patches.normal[patch, 2]) < .5))  # walls beside the flight stay
        scene.assign(near[level], STAIRS)
    else:
        far = np.ones(len(rows), bool)
    # Without a flight nearby only flat surfaces are contradicted; a clipped or sparse staircase keeps its votes.
    patch = patches.of[rows[far]]
    segment, planes = patches.planes
    size = np.bincount(segment[segment < planes], minlength=1) * PATCH ** 2
    flat = segment[patch] < planes
    flat[flat] = size[segment[patch[flat]]] >= .3
    level = np.abs(patches.normal[patch, 2]) > .97
    rows = rows[far]
    scene.reject(rows[flat & ~level], STAIRS)
    level = rows[flat & level]
    scene.assign(level, np.where(scene.zone[level] == 1, FLOOR, GROUND))


# --------------------------------------------------------------------------- doors

_DOOR_WIDTH = 2.6  # metres: a double door


def _extent(position: np.ndarray, group: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    low, high = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(low, group, position)
    np.maximum.at(high, group, position)
    return low, high


def doors(scene: Scene) -> None:
    """Long fronts of lockers, cupboards or walls are no doors."""
    rows = np.flatnonzero(scene.has(DOOR))
    if not len(rows):
        return
    patches = scene.patches
    patch, count = np.unique(patches.of[rows], return_counts=True)
    patch = patch[(count >= 4) & patches.flat[patch] & (np.abs(patches.normal[patch, 2]) < .2)]
    if not len(patch):
        return
    segment = patches.planes[0][patch]
    group = np.unique(segment, return_inverse=True)[1]  # doors in one plane, also with gaps between them
    group = _split_runs(patches, patch, group)
    number, centre = group.max() + 1, patches.centre[patch]
    normal = patches.normal[patch, :2] * np.where(patches.normal[patch, 0] + 1e-3 * patches.normal[patch, 1] < 0, -1, 1)[:, None]
    mean = np.stack([np.bincount(group, normal[:, axis], number) for axis in range(2)], axis=1)
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-9)[:, None]
    low, high = _extent(centre[:, 0] * -mean[group, 1] + centre[:, 1] * mean[group, 0], group, number)
    long = high - low + PATCH > _DOOR_WIDTH
    front = np.zeros(len(patches), bool)
    front[patch[long[group]]] = True
    label = np.full(len(patches), -1)
    label[patch] = group
    chosen = rows[front[patches.of[rows]]]
    if not len(chosen):
        return
    group = label[patches.of[chosen]]
    # a front of its own is furniture; where most of the same plane is wall, it was the wall
    segment = patches.planes[0]
    wall, door = (np.bincount(segment[patches.of[scene.has(code)]], minlength=segment.max() + 1) for code in (WALL, DOOR))
    own = segment[patches.of[chosen]]
    scene.assign(chosen, np.where(wall[own] > door[own], WALL, FURNITURE))


def _split_runs(patches, patch: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Parts of a group that touch each other."""
    touching = patches.groups(patch)
    return np.unique(group.astype(np.int64) * len(patches) + touching, return_inverse=True)[1]


# --------------------------------------------------------------------------- fences

_FENCE_CUBE, _FENCE_SHARE, _FENCE_REACH = 1., .5, .2  # metres; part of the steel votes; metres to a fence cell


def fences(scene: Scene) -> None:
    """The posts and the mesh of a fence are steel to the image model: steel with about as many fence votes is a fence."""
    patches = scene.patches
    upright = ~(patches.flat & (np.abs(patches.normal[:, 2]) > .8))[patches.of]  # not the ground below the fence
    rows = np.flatnonzero((scene.zone == 2) & upright & (scene.result["stations"] > 0))
    if not len(rows):
        return
    codes = np.flatnonzero(scene.number[2])
    cube, of = np.unique(patch_keys(scene.xyz[rows], _FENCE_CUBE), return_inverse=True)
    total = np.stack([np.bincount(of, scene.share(rows, code), len(cube)) for code in codes], axis=1)
    fence, steel = (total[:, np.flatnonzero(codes == code)[0]] for code in (FENCE, STEEL))
    rest = np.where(np.isin(codes, (FENCE, STEEL)), 0, total).max(axis=1)
    mesh = (fence >= _FENCE_SHARE * steel) & (np.maximum(fence, steel) >= rest)
    scene.assign(rows[mesh[of] & (scene.code[rows] == STEEL)], FENCE)
    # an open mesh hides most of itself from the camera
    fence = scene.has(FENCE)
    unseen = np.flatnonzero((scene.zone == 2) & scene.has(1) & upright & (scene.result["stations"] == 0))
    if fence.any() and len(unseen):
        near = cKDTree(scene.xyz[fence]).query(scene.xyz[unseen], distance_upper_bound=_FENCE_REACH, workers=4)[0]
        unseen, near = unseen[np.isfinite(near)], near[np.isfinite(near)]
        other = np.flatnonzero((scene.zone == 2) & ~scene.has(1, FENCE))
        # a hedge or a wall that is closer than the fence owns the cell
        closer = cKDTree(scene.xyz[other]).query(scene.xyz[unseen], distance_upper_bound=_FENCE_REACH, workers=4)[0]
        scene.assign(unseen[near <= closer], FENCE, 0)


# --------------------------------------------------------------------------- segments

_PROTECTED = (DOOR, WINDOW, STAIRS, RAILING, ELECTRICAL, 81, 75, 82, 74)  # small parts inside larger surfaces
_SEGMENT_SHARE, _WEAK, _SUPPORT = .6, .6, .25


def segments(scene: Scene) -> None:
    """Weak cells follow the class that dominates their plane or object, if they have votes for it themselves."""
    patches, votes = scene.patches, scene.result["class_votes"]
    segment = patches.planes[0]
    count = segment.max(initial=-1) + 1
    size = np.bincount(segment, minlength=count)
    for zone in (1, 2):
        codes = np.flatnonzero(scene.number[zone])
        rows = np.flatnonzero((scene.zone == zone) & (scene.result["stations"] > 0))
        if not len(rows):
            continue
        own = segment[patches.of[rows]]
        total = np.stack([np.bincount(own, votes[rows, scene.number[zone, code] - 1], count) for code in codes], axis=1)
        everything = total.sum(axis=1)
        best = total.argmax(axis=1)
        share = total[np.arange(count), best] / np.maximum(everything, 1)
        winner = codes[best][own]
        weak = (share[own] >= _SEGMENT_SHARE) & (size[own] >= 3) & (scene.code[rows] != winner)
        weak &= ~np.isin(winner, _PROTECTED) & ~np.isin(scene.code[rows], _PROTECTED)
        rows, winner = rows[weak], winner[weak]
        cell = np.maximum(sum(scene.share(rows, code).astype(np.float32) for code in codes), 1)
        keep = (scene.share(rows, scene.code[rows]) / cell < _WEAK) & (scene.share(rows, winner) / cell >= _SUPPORT)
        scene.assign(rows[keep], winner[keep])


# --------------------------------------------------------------------------- the hook

RULES = ("reflections", "stairs", "doors", "door_leaves", "windows", "behind_glass", "ground", "fences",
         "segments", "persons", "zones", "open_air")  # zones and open_air last: the votes belong to the old zone
# The others showed no gain on the benchmark; for persons no labelled case was at hand.
DEFAULT = ("reflections", "stairs", "doors", "door_leaves", "ground", "fences", "zones", "open_air")


def apply_rules(cells, result: dict[str, np.ndarray], workspace, *, only=DEFAULT) -> dict:
    """The hook ``rules`` of ``Classifier.run``. ``only`` names the rules to use (for A/B tests).

    Returns per rule the seconds, the changed cells and the most frequent changes ("code->code").
    """
    from samcloud.classification.custom import load_project_classes
    from samcloud.engine.export_las import classification_codes

    from .open_air import open_air
    from .persons import persons
    from .reflections import reflections
    from .terrain import ground, zones
    from .votes import INDOOR, OUTDOOR
    from .windows import behind_glass, door_leaves, windows

    steps = {"reflections": lambda s: reflections(s, workspace), "stairs": stairs, "doors": doors,
             "door_leaves": door_leaves, "windows": windows,
             "behind_glass": lambda s: behind_glass(s, workspace), "ground": ground, "fences": fences, "segments": segments,
             "persons": lambda s: persons(s, workspace), "zones": zones, "open_air": open_air}
    unknown = set(only) - set(RULES)
    if unknown:
        raise ValueError(f"Unknown scan rules: {sorted(unknown)}")
    config = load_project_classes(workspace.dense.parent.parent)
    scene = Scene(cells, result, {INDOOR: classification_codes(config, "indoor"),
                                  OUTDOOR: classification_codes(config, "outdoor")})
    report = {}
    for name in only:
        started, code, flags = time.perf_counter(), scene.code.copy(), result["flags"].copy()
        steps[name](scene)
        changed = np.flatnonzero(code != scene.code)
        kinds, count = np.unique(code[changed].astype(np.int64) * 256 + scene.code[changed], return_counts=True)
        largest = np.argsort(-count, kind="stable")[:8]
        report[name] = {"seconds": round(time.perf_counter() - started, 1), "changed": len(changed),
                        "flagged": int((flags != result["flags"]).sum()),
                        "changes": {f"{kinds[i] // 256}->{kinds[i] % 256}": int(count[i]) for i in largest}}
    return report
