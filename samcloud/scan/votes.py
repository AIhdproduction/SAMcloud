# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Voting principle (one vote per station and 2 cm cell) ported from our own project Nomivox, commit 8ad43b41.
"""Class votes on 2 cm cells, one vote per station.

Several views of one station overlap and are not independent, so a station contributes the maximum over its views
and the stations are summed. All sums are integers (unit 1/255), so a repeated run gives exactly the same result.
"""

from dataclasses import dataclass

import cv2
import numpy as np

CELL = .02  # metres
_PER_METRE = 50  # times a float32 coordinate this is exact, so cells always contain whole 5 mm cells of the import
_SIDE = 200  # cells along a block of 4 m, the blocks of the import
_BLOCKS = 1 << 12  # blocks on either side of the origin, +-16 km
_CHUNK = 1_000_000
_CULL = (.5, .1)  # wide tolerance for skipping whole blocks: only a sample of their cells is tested
INDOOR, OUTDOOR = 1, 2  # zones


def cell_keys(xyz: np.ndarray) -> np.ndarray:
    """One int64 per point; sorting it sorts by 4 m block (x, y, z) first and by cell (x, y, z) inside."""
    index = np.floor(np.asarray(xyz, np.float64) * _PER_METRE).astype(np.int64)
    block, local = np.divmod(index, _SIDE)
    block += _BLOCKS
    if len(block) and (block.min() < 0 or block.max() >= 2 * _BLOCKS):
        raise ValueError("Points lie too far from the local origin")
    key = np.zeros(len(index), np.int64)
    for part, bits in ((block, 13), (local, 8)):
        for axis in range(3):
            key = key << bits | part[:, axis]
    return key


def find_keys(keys: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Row of every wanted key in the sorted ``keys``, -1 if missing."""
    if not len(keys):
        return np.full(len(wanted), -1, np.int64)
    rows = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return np.where(keys[rows] == wanted, rows, -1)


@dataclass
class Cells:
    """Occupied cells sorted by key. Each is represented by its measured point nearest to the cell centre."""

    key: np.ndarray
    xyz: np.ndarray
    spacing: np.ndarray
    station: np.ndarray  # that measured the representative point

    def __post_init__(self):
        self.starts = np.append(np.flatnonzero(np.append(True, np.diff(self.key >> 24) != 0)), len(self.key))
        self.low = np.minimum.reduceat(self.xyz, self.starts[:-1])
        self.high = np.maximum.reduceat(self.xyz, self.starts[:-1])

    def __len__(self) -> int:
        return len(self.key)

    def seen_by(self, panorama, cube, covers, tolerance) -> np.ndarray:
        """Numbers of the cells one panorama sees, ascending."""
        from .visibility import visible_points

        centre = panorama.centre
        away = np.linalg.norm(np.maximum(0, np.maximum(self.low - centre, centre - self.high)), axis=1)
        blocks = np.flatnonzero(away <= (np.inf if panorama.max_range is None else panorama.max_range))
        sample = np.concatenate([np.arange(self.starts[b], self.starts[b + 1], 16) for b in blocks]
                                or [np.empty(0, np.int64)])
        close = [np.empty(0, bool)]
        for start in range(0, len(sample), _CHUNK):
            rows = sample[start:start + _CHUNK]
            close.append(cube.test(panorama.to_image(self.xyz[rows]), self.spacing[rows] * 4, _CULL)[0])
        reached = np.unique(np.searchsorted(self.starts, sample[np.concatenate(close)], side="right") - 1)
        seen, buffer, size = [np.empty(0, np.int64)], [], 0
        for position, block in enumerate(reached):
            buffer.append(np.arange(self.starts[block], self.starts[block + 1]))
            size += len(buffer[-1])
            if size >= _CHUNK or position == len(reached) - 1:
                rows = np.concatenate(buffer)
                seen.append(rows[visible_points(cube, panorama.to_image(self.xyz[rows]), self.spacing[rows], covers,
                                                max_range=panorama.max_range, tolerance=tolerance)])
                buffer, size = [], 0
        return np.concatenate(seen)


def build_cells(points) -> Cells:
    """Cells of a ``PointCloud``, chunk by chunk."""
    keys, distances, rows = [], [], []
    for part in points.chunks(size=4 * _CHUNK):
        xyz = np.asarray(points.xyz[part], np.float64)
        key = cell_keys(xyz)
        distance = np.linalg.norm(xyz * _PER_METRE - np.floor(xyz * _PER_METRE) - .5, axis=1).astype(np.float32)
        order = np.lexsort((distance, key))
        first = order[np.append(True, key[order][1:] != key[order][:-1])]
        keys.append(key[first])
        distances.append(distance[first])
        rows.append(first + part.start)
    key, distance, row = np.concatenate(keys), np.concatenate(distances), np.concatenate(rows)
    del keys, distances, rows
    order = np.lexsort((row, distance, key))  # a cell can continue in another chunk
    key, row = key[order], row[order]
    first = np.append(True, key[1:] != key[:-1])
    key, row = key[first], row[first]
    order, columns = np.argsort(row), []  # in file order: random access to a large memory map is slow
    for source in (points.xyz, points.spacing, points.station):
        column = np.empty((len(row), *source.shape[1:]), source.dtype)
        for start in range(0, len(row), _CHUNK):
            part = order[start:start + _CHUNK]
            column[part] = source[row[part]]
        columns.append(column)
    return Cells(key, *columns)


def geometry_weight(distance: np.ndarray, cosine: np.ndarray, scale: float = 5.) -> np.ndarray:
    """Weight of an observation: closer and more perpendicular to the surface counts more."""
    return (scale / (np.maximum(distance, 0) + scale) * np.clip(cosine, .1, 1)).astype(np.float32)


class StationVote:
    """The vote of one station: the maximum over its views for every cell it may vote on."""

    def __init__(self, rows: np.ndarray, classes: int, terms: int):
        self.rows = rows  # ascending cell numbers
        self.classes = np.zeros((len(rows), classes), np.uint8)
        self.terms = np.zeros((len(rows), terms), np.uint8)
        self.weight = np.zeros(len(rows), np.uint8)
        self.mirror = np.zeros(len(rows), bool)

    def add_view(self, local: np.ndarray, classes: np.ndarray, terms: np.ndarray, threshold: float,
                 weight: np.ndarray | None = None) -> None:
        """``local`` indexes ``rows``; probabilities 0..1. Without a class above the threshold there is no vote."""
        keep = classes.max(axis=1, initial=0) >= threshold
        rows, weight = local[keep], np.ones(int(keep.sum()), np.float32) if weight is None else weight[keep]
        for target, values in ((self.classes, classes[keep]), (self.terms, terms[keep])):
            if values.shape[1]:
                target[rows] = np.maximum(target[rows], np.rint(values * weight[:, None] * 255).astype(np.uint8))
        self.weight[rows] = np.maximum(self.weight[rows], np.maximum(np.rint(weight * 255), 1).astype(np.uint8))


def _add(total: np.ndarray, rows: np.ndarray, values) -> None:
    limit = np.iinfo(total.dtype).max
    total[rows] = np.minimum(total[rows].astype(np.uint32) + values, limit).astype(total.dtype)


class CellVotes:
    """Sums over the stations. A cell only gets votes of its own zone, so one class table serves both scenes."""

    def __init__(self, count: int, classes: int, terms: int):
        self.classes = np.zeros((count, classes), np.uint16)
        self.terms = np.zeros((count, terms), np.uint16)
        self.weight = np.zeros(count, np.uint16)  # 255 per voting station without geometry weights
        self.stations = np.zeros(count, np.uint8)
        self.seen = np.zeros(count, np.uint8)  # stations that see the cell, with or without an answer of SAM3
        self.mirror = np.zeros(count, np.uint8)  # stations whose best answer in a view was a mirror

    @staticmethod
    def bytes_needed(count: int, classes: int, terms: int) -> int:
        return count * (2 * (classes + terms) + 5)

    def add_station(self, vote: StationVote) -> None:
        for start in range(0, len(vote.rows), _CHUNK):
            part = slice(start, start + _CHUNK)
            voted = vote.weight[part] > 0
            rows = vote.rows[part][voted]
            _add(self.mirror, vote.rows[part], vote.mirror[part])
            _add(self.stations, rows, 1)
            _add(self.weight, rows, vote.weight[part][voted])
            for total, values in ((self.classes, vote.classes), (self.terms, vote.terms)):
                if values.shape[1]:
                    block = total[rows]
                    block[:, :values.shape[1]] = np.minimum(
                        block[:, :values.shape[1]].astype(np.uint32) + values[part][voted], 65535)
                    total[rows] = block

    def class_means(self) -> np.ndarray:
        """Mean probability * 255 per class over the voting stations, uint8."""
        means = np.zeros(self.classes.shape, np.uint8)
        for start in range(0, len(means), _CHUNK):
            part = slice(start, start + _CHUNK)
            share = self.classes[part] / np.maximum(self.weight[part], 1)[:, None].astype(np.float32)
            means[part] = np.rint(np.minimum(share, 1) * 255)
        return means

    def winners(self, rows: np.ndarray, *, terms: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Column with the highest sum (-1 without votes) and its mean probability 0..1 over the voting stations."""
        totals = self.terms if terms else self.classes
        best, mean = np.full(len(rows), -1, np.int16), np.zeros(len(rows), np.float32)
        for start in range(0, len(rows) if totals.shape[1] else 0, _CHUNK):
            part = slice(start, start + _CHUNK)
            block = totals[rows[part]]
            column = block.argmax(axis=1)
            value = block[np.arange(len(block)), column]
            best[part] = np.where(value > 0, column, -1)
            mean[part] = np.minimum(value / np.maximum(self.weight[rows[part]], 1), 1)
        return best, mean


def _columns(xyz: np.ndarray, low: np.ndarray, shape: tuple[int, int], size: float) -> np.ndarray:
    index = ((xyz[:, :2] - low) / size).astype(np.int64)
    return index[:, 0] * shape[1] + index[:, 1]


def assign_zones(cells: Cells, near: dict[int, np.ndarray], station_zone: np.ndarray, size: float = .5) -> np.ndarray:
    """Zone of every cell. ``near`` holds the summed 1 / (1 + distance) of the stations of each zone that see it.

    The stations that see a cell better decide, otherwise the zone of the station that measured it. Two corrections
    need the outline of the building, taken from what the indoor stations see: a cell far outside the roofed area (a
    driveway in front of an open garage, a lawn behind a window) becomes outdoor, and a cell only outdoor stations see
    well inside the building and below its ceilings becomes indoor. If only stations of the other zone see such a cell,
    it stays unknown.
    """
    own = station_zone[cells.station]
    difference = near[INDOOR] - near[OUTDOOR]
    zone = np.where(difference > 0, INDOOR, np.where(difference < 0, OUTDOOR, own)).astype(np.uint8)
    inside = zone == INDOOR
    if not inside.any() or not (station_zone == INDOOR).any():
        return zone
    low = cells.low[:, :2].min(axis=0) - 2 * size
    shape = tuple(int(n) + 3 for n in np.ceil((cells.high[:, :2].max(axis=0) - low) / size))
    column = _columns(cells.xyz, low, shape, size)
    top, bottom = np.full(shape[0] * shape[1], -np.inf, np.float32), np.full(shape[0] * shape[1], np.inf, np.float32)
    np.maximum.at(top, column[inside], cells.xyz[inside, 2])
    np.minimum.at(bottom, column[inside], cells.xyz[inside, 2])
    with np.errstate(invalid="ignore"):
        roofed = (top - bottom >= 1.8).reshape(shape).astype(np.uint8)
    # A single wall or facade is high too, but only one or two columns wide.
    roofed = cv2.morphologyEx(cv2.morphologyEx(roofed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
                              cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    reach = cv2.dilate(roofed, np.ones((5, 5), np.uint8)).reshape(-1) > 0
    deep = cv2.erode(roofed, np.ones((5, 5), np.uint8)).reshape(-1) > 0
    zone[inside & ((near[OUTDOOR] > 0) | (own != OUTDOOR)) & ~reach[column]] = OUTDOOR
    zone[(near[INDOOR] == 0) & (own != INDOOR) & deep[column] & (cells.xyz[:, 2] < top[column] - .3)] = INDOOR
    return zone
