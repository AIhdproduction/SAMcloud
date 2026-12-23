# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Segments (flat patches joined to planes, the rest to objects) follow our own project Nomivox, commit 8ad43b41.
"""What the geometric rules work on: the cells with their classes, 10 cm patches of them, planes and objects."""

from dataclasses import dataclass
import functools

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .transfer import CONTINUED, NONE, SUPPRESSED, VOTED, _planes
from .votes import INDOOR, OUTDOOR, Cells, find_keys

PATCH = .1  # metres
_PLANE_DISTANCE, _PLANE_COSINE = .03, float(np.cos(np.radians(15)))
_HALF = [(x, y, z) for x in (0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)]


def step_key(x: int, y: int, z: int) -> int:
    return (x << 42) + (y << 21) + z


def patch_keys(xyz: np.ndarray, size: float = PATCH) -> np.ndarray:
    index = np.floor(np.asarray(xyz, np.float64) / size).astype(np.int64) + (1 << 20)
    return (index[:, 0] << 42) + (index[:, 1] << 21) + index[:, 2]


def join(count: int, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Component number of every node of a graph."""
    graph = coo_matrix((np.ones(len(first), bool), (first, second)), shape=(count, count))
    return connected_components(graph, directed=False)[1]


@dataclass
class Patches:
    """Occupied 10 cm cubes sorted by key; ``of`` gives the patch of every cell."""

    key: np.ndarray
    of: np.ndarray
    centre: np.ndarray
    normal: np.ndarray
    flat: np.ndarray

    @classmethod
    def build(cls, xyz: np.ndarray) -> "Patches":
        key, of = np.unique(patch_keys(xyz), return_inverse=True)
        return cls(key, of.astype(np.int32), *_planes(xyz, of, len(key)))

    def __len__(self) -> int:
        return len(self.key)

    def neighbours(self, rows: np.ndarray, step: tuple[int, int, int]) -> np.ndarray:
        """Patch one ``step`` away from each of ``rows``, -1 where it is empty."""
        return find_keys(self.key, self.key[rows] + step_key(*step))

    def groups(self, rows: np.ndarray) -> np.ndarray:
        """Number of the touching group of every one of the ascending ``rows``."""
        first, second = [], []
        for step in _HALF:
            other = find_keys(self.key[rows], self.key[rows] + step_key(*step))
            hit = np.flatnonzero(other >= 0)
            first.append(hit)
            second.append(other[hit])
        return join(len(rows), np.concatenate(first), np.concatenate(second))

    @functools.cached_property
    def planes(self) -> tuple[np.ndarray, int]:
        """(segment of every patch, number of planes): flat patches in one plane form a plane, the others objects."""
        rows, pairs, objects = np.arange(len(self)), [], []
        for step in _HALF:
            other = self.neighbours(rows, step)
            a = np.flatnonzero(other >= 0)
            b = other[a]
            both, neither = self.flat[a] & self.flat[b], ~self.flat[a] & ~self.flat[b]
            objects.append((a[neither], b[neither]))
            a, b = a[both], b[both]
            across = self.centre[b] - self.centre[a]
            same = np.abs((self.normal[a] * self.normal[b]).sum(axis=1)) >= _PLANE_COSINE
            for side in (a, b):
                same &= np.abs((across * self.normal[side]).sum(axis=1)) <= _PLANE_DISTANCE
            pairs.append((a[same], b[same]))
        label = join(len(self), *(np.concatenate(part) for part in zip(*pairs, *objects)))
        order = np.unique(np.where(self.flat, 0, 1 << 40) + label, return_inverse=True)[1]
        return order, int(order[self.flat].max(initial=-1)) + 1


class Scene:
    """Cells, their result and the class tables, with the only way the rules change a class.

    The rules speak in LAS codes. ``number[zone, code]`` is the class number, 0 where a zone has no such class.
    """

    def __init__(self, cells: Cells, result: dict[str, np.ndarray], codes: dict[int, np.ndarray]):
        self.cells, self.result = cells, result
        self.number = np.zeros((3, 256), np.uint8)
        for zone, table in codes.items():
            for number in range(len(table) - 1, 0, -1):  # the first class wins if two share a code
                self.number[zone, table[number]] = number
        self.code, self.zone, self.xyz = result["code"], result["zone"], cells.xyz

    @functools.cached_property
    def patches(self) -> Patches:
        return Patches.build(self.xyz)

    def has(self, *codes: int) -> np.ndarray:
        """Cells with one of these codes."""
        table = np.zeros(256, bool)
        table[list(codes)] = True
        return table[self.code]

    def share(self, rows: np.ndarray, code: int | np.ndarray) -> np.ndarray:
        """Mean probability (0..255) of a class in the votes of these cells."""
        column = self.number[self.zone[rows], code].astype(np.int64) - 1
        found = self.result["class_votes"][rows, np.maximum(column, 0)]
        return np.where(column >= 0, found, 0)

    def votes(self, rows: np.ndarray, codes) -> np.ndarray:
        """(cells, codes) probabilities 0..255 as float32."""
        return np.stack([self.share(rows, code) for code in codes], axis=1).astype(np.float32)

    def assign(self, rows: np.ndarray, code: int | np.ndarray, confidence=None) -> int:
        """Change the class; cells whose zone lacks the class and suppressed cells (curtains) stay."""
        code = np.broadcast_to(np.asarray(code, np.uint8), rows.shape)
        number = self.number[self.zone[rows], code]
        keep = (number > 0) & (self.result["evidence"][rows] != SUPPRESSED) & (self.code[rows] != code)
        rows, code, number = rows[keep], code[keep], number[keep]
        if confidence is None:
            confidence = self.share(rows, code) / 2.55
        else:
            confidence = np.broadcast_to(confidence, keep.shape)[keep]
        self.code[rows], self.result["class"][rows] = code, number
        self.result["confidence"][rows], self.result["fine_term"][rows] = np.rint(confidence), 0
        self.result["evidence"][rows] = np.where(self.result["evidence"][rows] == VOTED, VOTED, CONTINUED)
        return len(rows)

    def reject(self, rows: np.ndarray, *codes: int) -> int:
        """Take these classes away: the best other class of the votes follows, otherwise the cell is open again."""
        rows = rows[self.result["evidence"][rows] != SUPPRESSED]
        best, value = np.zeros(len(rows), np.uint8), np.zeros(len(rows), np.uint8)
        for zone in (INDOOR, OUTDOOR):
            own = self.zone[rows] == zone
            for code in np.flatnonzero(self.number[zone]):
                if code not in codes and own.any():
                    share = self.share(rows[own], code)
                    better = share > value[own]
                    best[own] = np.where(better, code, best[own])
                    value[own] = np.maximum(share, value[own])
        self.assign(rows[value > 0], best[value > 0])
        rest = rows[value == 0]
        self.code[rest], self.result["class"][rest], self.result["evidence"][rest] = 1, 0, NONE
        self.result["confidence"][rest], self.result["fine_term"][rest] = 0, 0
        return len(rows)
