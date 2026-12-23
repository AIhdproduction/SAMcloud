# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Thin scans of any size to one measured point per grid cell, block by block and in parallel."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .cameras import Pose, scan_pose
from .e57_reader import E57Reader

BLOCK = 4.  # metres; cells never cross a block, so every block is thinned on its own
RECORD = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3), ("intensity", "<f4"), ("station", "<u2"), ("range", "<f4")])
_BUFFER = 6_000_000  # points one reader collects before thinning (about 1 GB per process at the peak)
_TASK = 12_000_000  # points one process merges at a time
_read_points = None  # in a worker process: points read so far by all of them, see ``count_reading``
_MIN_RANGE = .001  # metres; a shorter "measurement" is an empty record at the scanner origin


def snap_grid(size: float) -> float:
    """The nearest cell size that divides a block (0.1 % off at most for 5 mm)."""
    if not .001 <= size <= 1:
        raise ValueError("The grid must be between 1 mm and 1 m")
    return BLOCK / round(BLOCK / size)


def thin(records: np.ndarray, grid: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep the measured point with the shortest range of every cell; returns (records, block key), sorted by block."""
    cells = round(BLOCK / grid)
    cell = np.floor(records["xyz"].astype(np.float64) * (cells / BLOCK)).astype(np.int64)
    block = cell // cells
    cell -= block * cells
    block += 1 << 15
    if block.min(initial=0) < 0 or block.max(initial=0) >= 1 << 16:
        raise ValueError("Points lie more than 130 km from the local origin")
    key = block @ np.array([1 << 32, 1 << 16, 1])
    inner = cell @ np.array([cells * cells, cells, 1])
    order = np.lexsort((records["range"], inner, key))
    key, inner = key[order], inner[order]
    first = np.ones(len(order), bool)
    first[1:] = (key[1:] != key[:-1]) | (inner[1:] != inner[:-1])
    return records[order[first]], key[first]


def _save(path: Path, records, key):
    blocks, starts = np.unique(key, return_index=True)
    np.save(path, records)
    return {"path": str(path), "blocks": blocks, "bounds": np.append(starts, len(key))}


def count_reading(counter) -> None:
    """Start of a worker process: a ``multiprocessing.Value`` that ``read_scan`` adds every block of points to."""
    global _read_points
    _read_points = counter


def read_scan(task: dict) -> dict:
    """Read one scan: station pose, minus origin in float64, float32, thin. Runs in a worker process."""
    from scipy.spatial import cKDTree

    parts, counts, cameras = defaultdict(list), {"read": 0, "invalid": 0, "zero_range": 0}, task["cameras"]
    tree = cKDTree(cameras["positions"]) if task["station"] is None or not task["positioned"] else None

    def flush(scene):
        if buffers[scene]:
            records, key = thin(np.concatenate(buffers.pop(scene)), task["grids"][scene])
            path = Path(task["folder"]) / f"scan_{task['number']:05d}_{scene}_{len(parts[scene]):03d}.npy"
            parts[scene].append(_save(path, records, key))
        pending[scene] = 0

    buffers, pending = defaultdict(list), defaultdict(int)
    with E57Reader(task["file"]) as reader:
        pose = scan_pose(reader.scan_metadata(task["scan"]))
        pose = Pose(pose.rotation, pose.translation - task["origin"])
        for chunk in reader.chunks(task["scan"], 1_000_000, fields=("xyz", "rgb", "intensity")):
            distance = np.linalg.norm(chunk.xyz, axis=1)
            keep = chunk.valid & (distance >= _MIN_RANGE)
            counts["read"] += len(keep)
            if _read_points is not None:
                with _read_points.get_lock():
                    _read_points.value += len(keep)
            counts["invalid"] += int((~chunk.valid).sum())
            counts["zero_range"] += int((chunk.valid & ~keep).sum())
            records = np.zeros(int(keep.sum()), RECORD)
            world = pose.to_world(chunk.xyz[keep])
            records["xyz"] = world
            records["rgb"] = 200 if chunk.rgb is None else chunk.rgb[keep]
            records["intensity"] = np.nan if chunk.intensity is None else chunk.intensity[keep]
            records["range"], records["station"] = distance[keep], task["station"] or 0
            if tree is not None and len(world):
                records["range"], nearest = tree.query(world)
                if task["station"] is None:
                    records["station"] = cameras["stations"][nearest]
            scenes = task["scenes"][records["station"]]
            for scene in np.unique(scenes):
                buffers[scene].append(records[scenes == scene])
                pending[scene] += len(buffers[scene][-1])
                if pending[scene] >= _BUFFER:
                    flush(scene)
    for scene in list(buffers):
        flush(scene)
    return {"parts": dict(parts), "counts": counts}


def spacing(xyz: np.ndarray) -> np.ndarray:
    """Distance between neighbouring points from the number of points in 5 cm (sparse areas: 20 cm) cells."""
    result = np.empty(len(xyz), np.float32)
    dense = np.zeros(len(xyz), bool)
    for size in (.05, .2):
        cell = np.floor(xyz.astype(np.float64) / size).astype(np.int64)
        cell -= cell.min(axis=0)
        span = cell.max(axis=0) + 1
        _, inverse, count = np.unique((cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2],
                                      return_inverse=True, return_counts=True)
        count = count[inverse]
        result[~dense] = (size / np.sqrt(count))[~dense]
        dense |= count >= 4
    return result


def describe_part(part: dict) -> dict:
    """Point count, spacing and block bounds of a finished part."""
    records = np.load(part["path"], mmap_mode="r")
    space, low, high = [], [], []
    for start, stop in zip(part["bounds"][:-1], part["bounds"][1:]):
        xyz = np.array(records["xyz"][start:stop])
        space.append(spacing(xyz))
        low.append(xyz.min(axis=0))
        high.append(xyz.max(axis=0))
    path = part["path"].removesuffix(".npy") + "_spacing.npy"
    np.save(path, np.concatenate(space))
    return {**part, "count": len(records), "spacing": path, "low": np.array(low), "high": np.array(high)}


def _merge(task: dict) -> dict:
    """Thin every block over all parts that touch it."""
    results, keys = [], []
    maps = {path: np.load(path, mmap_mode="r") for _, pieces in task["blocks"] for path, _, _ in pieces}
    for _, pieces in task["blocks"]:
        records, key = thin(np.concatenate([maps[path][start:stop] for path, start, stop in pieces]), task["grid"])
        results.append(records)
        keys.append(key)
    return _save(Path(task["output"]), np.concatenate(results), np.concatenate(keys))


def merge_parts(pool, parts: list[dict], grid: float, folder: Path, label: str) -> list[dict]:
    pieces = defaultdict(list)
    for part in parts:
        for index, block in enumerate(part["blocks"]):
            pieces[int(block)].append((part["path"], int(part["bounds"][index]), int(part["bounds"][index + 1])))
    tasks, size = [], _TASK
    for block in sorted(pieces):
        points = sum(stop - start for _, start, stop in pieces[block])
        if size + points > _TASK:
            tasks.append({"blocks": [], "grid": grid, "output": str(folder / f"{label}_{len(tasks):05d}.npy")})
            size = 0
        tasks[-1]["blocks"].append((block, pieces[block]))
        size += points
    return list(pool.map(_merge, tasks))


def point_count(parts: list[dict]) -> int:
    return sum(int(part["bounds"][-1]) for part in parts)


def coarser_grid(merged: dict[str, list[dict]], used: dict[str, float], limit: int) -> float:
    """Smallest cell size (0.25 mm steps) expected to respect ``limit``, from a sample of whole blocks.

    Scenes that are already coarser keep their grid.
    """
    counts, samples = {}, {}
    rng = np.random.default_rng(0)
    for scene, parts in merged.items():
        counts[scene], chosen, size = point_count(parts), [], 0
        pieces = [(part, index) for part in parts for index in range(len(part["blocks"]))]
        for number in rng.permutation(len(pieces)):
            part, index = pieces[number]
            start, stop = part["bounds"][index:index + 2]
            chosen.append(np.array(np.load(part["path"], mmap_mode="r")[start:stop]))
            size += stop - start
            if size >= 4_000_000:
                break
        samples[scene] = np.concatenate(chosen)
    grid = min(used.values())
    while grid < 1:
        grid = min(1., grid + .00025)
        cell = snap_grid(grid)
        expected = sum(counts[scene] if used[scene] >= cell
                       else counts[scene] * len(thin(sample, cell)[0]) / len(sample)
                       for scene, sample in samples.items())
        if expected <= .98 * limit:
            return cell
    raise ValueError(f"The scan does not fit into {limit:,} points even on a 1 m grid")
