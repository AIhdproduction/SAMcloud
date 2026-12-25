# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Train a Gaussian splat room by room (experiment): block assignment, photo choice, crop and merge.

A block is a room polygon in the ground plane. Every point belongs to exactly one core (the room that holds it,
otherwise the nearest one), so the cropped blocks neither overlap nor leave a gap. Training sees more than the core:
all points within ``margin`` of the room at full density and the rest of the scene as a coarse backdrop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import shapely


def block_of(xy: np.ndarray, rooms: list[np.ndarray]) -> np.ndarray:
    """Index of the core that owns each point: the nearest room, distance 0 inside; the first one wins a tie."""
    points = shapely.points(np.asarray(xy, float)[:, :2])
    return np.argmin([shapely.distance(shapely.Polygon(room), points) for room in rooms], axis=0)


def block_seeds(xy: np.ndarray, rooms: list[np.ndarray], block: int, margin: float) -> np.ndarray:
    """True for points of the block's core and for points at most ``margin`` metres from its room."""
    near = shapely.distance(shapely.Polygon(rooms[block]), shapely.points(np.asarray(xy, float)[:, :2])) <= margin
    return near | (block_of(xy, rooms) == block)


def choose_images(visible: np.ndarray, core: np.ndarray, min_share: float) -> np.ndarray:
    """Photos (rows of ``visible``, bool per seed) in which at least ``min_share`` of the seen seeds is in the core."""
    seen = visible.sum(axis=1)
    return visible[:, core].sum(axis=1) >= np.maximum(min_share * seen, 1)


def _read(path: Path) -> tuple[list[bytes], np.ndarray]:
    header = []
    with path.open("rb") as file:
        while not header or header[-1].strip() != b"end_header":
            header.append(file.readline())
            if not header[-1]:
                raise ValueError(f"{path} has no complete PLY header")
        fields = [line.split()[1:] for line in header if line.startswith(b"property")]
        if b"format binary_little_endian 1.0" not in (line.strip() for line in header) or any(kind != b"float" for kind, _ in fields):
            raise ValueError(f"{path} is not a binary float splat PLY")
        return header, np.frombuffer(file.read(), dtype=[(name.decode(), "<f4") for _, name in fields])


def merge_blocks(paths: list[Path], rooms: list[np.ndarray], output: Path) -> list[int]:
    """Keep the splats of every block whose centre lies in its core and write one PLY; returns the kept counts."""
    parts, first = [], None
    for block, path in enumerate(paths):
        header, data = _read(path)
        rest = [line for line in header if not line.startswith(b"element vertex")]
        if first is None:
            first = rest
        elif rest != first:
            raise ValueError(f"{path} was trained with another splat format than {paths[0]}")
        parts.append(data[block_of(np.column_stack([data["x"], data["y"]]), rooms) == block])
    total = sum(map(len, parts))
    position = next(i for i, line in enumerate(header) if line.startswith(b"element vertex"))
    with output.open("xb") as file:
        file.writelines([*first[:position], b"element vertex %d\n" % total, *first[position:]])
        for part in parts:
            file.write(part.tobytes())
    return [len(part) for part in parts]
