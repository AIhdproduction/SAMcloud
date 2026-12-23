# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The thinned points of an import on disk (``dense/scan/points``), read in chunks so any size fits into memory."""

from pathlib import Path

import numpy as np

_COLUMNS = {"xyz": (np.float32, (3,)), "rgb": (np.uint8, (3,)), "intensity": (np.float32, ()),
            "station": (np.uint16, ()), "spacing": (np.float32, ())}


def to_image_frame(xyz: np.ndarray, rotation: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Local points in the E57 frame of an image with this pose (x forward, y left, z up)."""
    return (np.asarray(xyz) - centre.astype(np.float32)) @ rotation.astype(np.float32)


class PointCloud:
    """Memory-mapped columns, all in the same point order.

    ``xyz`` float32 metres minus the origin of products/scan_origin.json, ``rgb`` uint8, ``intensity`` as in the file
    (NaN if it has none), ``station`` = index in scan_views.json, ``spacing`` = distance to the neighbours in metres.
    ``starts``/``low``/``high`` give the first point and the bounds of consecutive blocks of 4 m.
    """

    def __init__(self, folder: Path | str):
        self.folder = Path(folder)
        for name in _COLUMNS:
            setattr(self, name, np.load(self.folder / f"{name}.npy", mmap_mode="r"))
        with np.load(self.folder / "blocks.npz") as blocks:
            self.starts, self.low, self.high = (blocks[name] for name in ("starts", "low", "high"))

    def __len__(self) -> int:
        return len(self.xyz)

    def distance(self, centre) -> np.ndarray:
        """Shortest possible distance from ``centre`` to the points of every block."""
        return np.linalg.norm(np.maximum(0, np.maximum(self.low - centre, centre - self.high)), axis=1)

    def chunks(self, centre=None, radius: float | None = None, size: int = 1_000_000, blocks=None):
        """Slices of at most ``size`` points; with a radius only the blocks that reach this close to ``centre``.

        ``blocks`` is an optional mask of the blocks to read.
        """
        near = np.ones(len(self.low), bool) if blocks is None else blocks.copy()
        if radius is not None:
            near &= self.distance(centre) <= radius
        edge = np.diff(np.concatenate(([0], near.astype(np.int8), [0])))
        for first, last in zip(np.flatnonzero(edge > 0), np.flatnonzero(edge < 0)):
            for start in range(int(self.starts[first]), int(self.starts[last]), size):
                yield slice(start, min(int(self.starts[last]), start + size))


def write_points(folder: Path, parts: list[dict]) -> PointCloud:
    """Join the described parts of ``thinning`` into one point store."""
    count = sum(part["count"] for part in parts)
    if not 0 < count < 1 << 32:
        raise ValueError(f"Unsupported number of points: {count:,}")
    folder.mkdir(parents=True)
    columns = {name: np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=dtype, shape=(count, *shape))
               for name, (dtype, shape) in _COLUMNS.items()}
    start = 0
    for part in parts:
        records = np.load(part["path"], mmap_mode="r")
        rows = slice(start, start + part["count"])
        for name, column in columns.items():
            column[rows] = np.load(part["spacing"]) if name == "spacing" else records[name]
        start = rows.stop
    for column in columns.values():
        column.flush()
    np.savez(folder / "blocks.npz", low=np.concatenate([part["low"] for part in parts]),
             high=np.concatenate([part["high"] for part in parts]),
             starts=np.append(0, np.cumsum(np.concatenate([np.diff(part["bounds"]) for part in parts]))))
    return PointCloud(folder)
