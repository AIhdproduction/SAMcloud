# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""How fine a splat gets: spacing of the start points, splats, steps and memory from the project and the graphics card.

Reference is a flat of 2,231 training photos on a 24 GB card: start points every 12 mm (8.6 million), 45 steps per
photo, full resolution. ``fine`` aims for that density. Surfaces only seen from afar get coarser points, because a
photo shows no more there. If the points do not fit the card, the spacing grows until they do, and ``rooms`` (one
training per room or area) is recommended.
"""

from __future__ import annotations

import functools
import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from samcloud.core.gpu_memory import nvidia_smi
from samcloud.engine.tiles import effective_tile_size, iter_tiles
from samcloud.splat import source
from samcloud.splat.meta import current_source, read_json, splat_directory, write_json
from samcloud.splat.settings import DEFAULT_TRAINER, QUALITIES, read_splat_settings

SPACING_M = 0.012
COMPACT_FACTOR = 2.5       # compact: every 30 mm, half resolution
FAR_PX = 3.3               # smallest useful distance of two start points in the nearest photo
STEPS_PER_PHOTO = {"fine": 45.0, "compact": 13.5, "joint": 9.0}
STEP_LIMITS = {"fine": (30_000, 200_000), "compact": (10_000, 60_000), "joint": (5_000, 40_000), "piece": (10_000, 200_000)}
MAX_PIECE = 10_000_000     # splats of one training; also what a desktop browser still shows smoothly
MIN_CAPACITY = 500_000     # minimum space for one training
MAX_TOTAL = 16_000_000     # all pieces of ``rooms``
MAX_COMPACT = 2_500_000    # phones
EXTRA_SHARE = 0.12         # outdoors: room for filled walls and the background shell
MAX_PIXELS = 4_000_000     # training resolution of one photo
RESERVE_GB = 3.0           # always left free on the card for other programs
VRAM_GB = {"gsplat": (2.5, 1.0), "perf_gs": (4.9, 0.67)}  # fixed, per million splats; measured
STEP_MS = {"gsplat": (10.0, 2.0, 3.7), "perf_gs": (2.2, 1.15, 1.6)}  # fixed, per million splats, per megapixel; measured
MASK_S = (0.3, 0.18)          # at least, per SAM tile; measured with 1 tile (1232 px) and 9 (1920 px, other jobs running)
OWN_DEPTH_S = (60.0, 0.25)  # fixed, per photo; measured
OWN_DEPTH = 1               # raise when depth_points.py gives other points
SPZ_BYTES = 16.0           # per splat, measured
LADDER = (1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0)


@dataclass(frozen=True)
class Size:
    """One training: ``spacing`` in cloud units."""

    spacing: float
    splats: int
    steps: int
    downsample: int


def voxel_first(xyz: np.ndarray, voxel: np.ndarray | float) -> np.ndarray:
    """Sorted indices of the first point in every voxel; ``voxel`` may differ per point (few distinct values)."""
    if not len(xyz):
        return np.empty(0, np.int64)
    low, sizes = xyz.min(axis=0), np.broadcast_to(np.asarray(voxel, float), len(xyz))
    chosen = []
    for size in np.unique(sizes):
        rows = np.flatnonzero(sizes == size)
        cell = np.floor((xyz[rows] - low) / size).astype(np.int64)
        if cell.max() >= 1 << 21:
            raise source.SplatError("splat.error.too_large", "The cloud is too large for the spacing of the start points")
        _, first = np.unique((cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2], return_index=True)
        chosen.append(rows[first])
    return np.sort(np.concatenate(chosen))


def local_spacing(near: np.ndarray, focal: float, base: float) -> np.ndarray:
    """Spacing per point: ``base``, coarser where even the nearest camera is far; in steps of a factor 1.41."""
    wanted = np.maximum(base, FAR_PX * near / focal)
    return base * 2.0 ** (np.floor(2 * np.log2(wanted / base)) / 2)


def within_scene(xyz: np.ndarray) -> np.ndarray:
    """False for stray points far outside (a single one would blow up the voxel grid)."""
    low, high = np.percentile(xyz[:: max(1, len(xyz) // 1_000_000)], [0.1, 99.9], axis=0)
    pad = 0.5 * (high - low).max()
    return ((xyz >= low - pad) & (xyz <= high + pad)).all(axis=1)


def checksum(path: Path) -> list[int]:
    state = path.stat()
    return _checksum(str(path.resolve()), state.st_mtime_ns, state.st_size)


def dense_checksum(project_dir: Path) -> list[int] | None:
    """Of the dense cloud as fused, packed or not; None when it was removed to save space."""
    path = source.cloud_file(project_dir)
    return checksum(path) if path.name.startswith("fused") else None


@functools.lru_cache(maxsize=64)
def _checksum(path: str, modified: int, size: int) -> list[int]:
    """CRC-32 and size of the content; a packed file carries them at its end, so packing a cloud changes nothing."""
    with open(path, "rb") as file:
        if path.endswith(".gz"):
            file.seek(-8, 2)
            tail = file.read(8)
            return [int.from_bytes(tail[:4], "little"), int.from_bytes(tail[4:], "little")]
        checksum = 0
        while block := file.read(1 << 24):
            checksum = zlib.crc32(block, checksum)
    return [checksum, size % 2**32]


def _signature(project_dir: Path, project: dict[str, Any], own: bool) -> list[Any]:
    """Everything the survey is made from: cameras, dense points, class set and scale. ``own``: with own depth points."""
    from samcloud.core.metric_scale import metric_scale_decision
    from samcloud.splat import depth_points

    clouds = []
    for path in (source.cloud_file(project_dir), source.depth_points_file(project_dir)):
        if path is not None and path.is_file() and not (own and path.name == "depth_points.npz"):
            clouds.append(checksum(path))
    scale = metric_scale_decision(project_dir, with_estimate=True)
    return [*current_source(project_dir), clouds, source.is_indoor(project), scale.metric, scale.units_per_metre,
            *(["own depth", OWN_DEPTH if depth_points.available() is None else 0] if own else [])]


OwnPoints = Callable[[np.ndarray, float], np.ndarray]


def survey(project_dir: Path, own_points: OwnPoints | None = None) -> dict[str, Any]:
    """Photos, resolution and number of start points per spacing; stored, because the first call reads the cloud.

    ``own_points(stereo cloud, units per metre)`` adds points that replace the depth points of the project."""
    project_dir = Path(project_dir)
    project = source.load_project(project_dir)
    own = own_points is not None
    signature = _signature(project_dir, project, own)
    path = splat_directory(project_dir) / "work" / ("survey_own.json" if own else "survey.json")
    stored = read_json(path)
    if stored is not None and stored.get("signature") == signature:
        return stored
    indoor = source.is_indoor(project)
    cameras = source.read_cameras(source.dense_model(project_dir))
    width, height, focal = cameras.table[cameras.photos[0].camera_id][:3]
    if own:
        xyz = source.read_stereo_points(project_dir, cameras)
        xyz = xyz[within_scene(xyz)]
        unit = source.units_per_metre(project_dir, cameras, xyz)
        xyz = own_points(xyz, unit)
    else:
        xyz = source.read_dense_points(project_dir)
        xyz = xyz[within_scene(xyz)]
        unit = source.units_per_metre(project_dir, cameras, xyz)
    share = 1.0
    if len(xyz) > 3_000_000:  # whole 0.25 m blocks, so the density inside stays what it is
        block = np.floor((xyz - xyz.min(axis=0)) / (0.25 * unit)).astype(np.int64)
        picked = ((block @ np.array([73856093, 19349663, 83492791])) % 1009) < 202
        share, xyz = 202 / 1009, xyz[picked]
    near = cKDTree(cameras.centres).query(xyz, workers=-1)[0]
    counts = {str(factor): round(len(voxel_first(xyz, local_spacing(near, focal, factor * SPACING_M * unit))) / share)
              for factor in LADDER}
    result = {"signature": signature, "source": signature[:2], "photos": len(cameras.photos), "width": width, "height": height, "focal": focal,
              "indoor": indoor, "units_per_metre": unit, "counts": counts,
              "near_median_m": round(float(np.median(near)) / unit, 3)}
    write_json(path, result)
    return result


def points_at(counts: dict[str, int], factor: float) -> float:
    """Start points at ``factor`` times the target spacing (log-log between the counted ones)."""
    known = sorted((float(key), max(1, value)) for key, value in counts.items())
    x, y = np.log([k for k, _ in known]), np.log([v for _, v in known])
    if factor > known[-1][0]:
        return float(np.exp(y[-1] - 2 * (math.log(factor) - x[-1])))
    return float(np.exp(np.interp(math.log(factor), x, y)))


def fitting_factor(counts: dict[str, int], limit: float, start: float = 1.0) -> float:
    """Smallest factor >= ``start`` whose start points stay within ``limit``."""
    factor = start
    while points_at(counts, factor) > limit:
        factor *= 1.02
    return factor


def capacity(free_gb: float | None, trainer: str = DEFAULT_TRAINER) -> int:
    """Splats one training can hold with ``free_gb`` free on the card (unknown: a 12 GB card)."""
    fixed, per_million = VRAM_GB[trainer]
    usable = (9.0 if free_gb is None else free_gb) - RESERVE_GB - fixed
    return int(min(MAX_PIECE, max(0.0, usable / per_million * 1e6)))


def steps_for(kind: str, photos: int) -> int:
    low, high = STEP_LIMITS[kind]
    return int(min(high, max(low, STEPS_PER_PHOTO["fine" if kind == "piece" else kind] * photos)))


def downsample_for(facts: dict[str, Any], free_ram_gb: float) -> int:
    """Training resolution: at most ``MAX_PIXELS``, and all photos (4 bytes per pixel) in 60 % of the free RAM."""
    pixels = min(MAX_PIXELS, 0.6 * free_ram_gb * 2**30 / 4 / facts["photos"])
    return max(1, math.ceil(math.sqrt(facts["width"] * facts["height"] / pixels) - 1e-6))


def size_for(facts: dict[str, Any], quality: str, free_gb: float | None, free_ram_gb: float = 64.0,
             trainer: str = DEFAULT_TRAINER) -> dict[str, Any]:
    """``{"fine"|"rooms"|"compact": Size, "pieces", "factor", "recommended", "reason_key"}`` from the survey."""
    if quality not in QUALITIES:
        raise ValueError(f"Unknown splat quality: {quality}")
    counts, unit, photos = facts["counts"], facts["units_per_metre"], facts["photos"] - facts["photos"] // 8
    extra = 1.0 if facts["indoor"] else 1.0 + EXTRA_SHARE
    room, down = capacity(free_gb, trainer), downsample_for(facts, free_ram_gb)
    if room < MIN_CAPACITY:
        raise source.SplatError("splat.error.gpu_memory", "Not enough free memory on the graphics card for a splat")
    result: dict[str, Any] = {"pieces": 1}

    def size(kind: str, factor: float) -> Size:
        return Size(factor * SPACING_M * unit, round(points_at(counts, factor) * extra), steps_for(kind, photos),
                    2 * down if kind == "compact" else down)

    result["compact"] = size("compact", fitting_factor(counts, min(room, MAX_COMPACT) / extra, COMPACT_FACTOR))
    fine = fitting_factor(counts, room / extra)
    result["factor"] = fine
    result["recommended"], result["reason_key"] = (
        ("compact", "splat.reason.low_memory") if room < 1_500_000 else
        ("rooms", "splat.reason.large") if fine > 1.3 else ("fine", ""))
    if quality == "fine":
        result["fine"] = size("fine", fine)
    elif quality == "rooms":
        # 25 % of a piece is overlap with its neighbours and the coarse backdrop
        factor = fitting_factor(counts, MAX_TOTAL / extra)
        result["rooms"], result["factor"] = size("fine", factor), factor
        result["pieces"] = max(2, math.ceil(result["rooms"].splats / (0.75 * room)))
    return result


def mask_seconds(width: float, height: float) -> float:
    """Finding persons in one photo; SAM works in tiles, a picture of any size costs one pass per tile."""
    tiles = list(iter_tiles(int(width), int(height), effective_tile_size(width, height, 1008)))
    return max(MASK_S[0], MASK_S[1] * len(tiles))


def training_seconds(splats: float, pixels: float, steps: int, trainer: str = DEFAULT_TRAINER) -> float:
    """Fitted to the measured runs on an RTX 4090, loading and saving included."""
    fixed, per_million, per_megapixel = STEP_MS[trainer]
    return steps * (fixed + per_million * splats / 1e6 + per_megapixel * pixels / 1e6) / 1000 + 25 + 6 * splats / 1e6


def minutes_for(facts: dict[str, Any], sizes: dict[str, Any], quality: str, trainer: str = DEFAULT_TRAINER) -> float:
    photos, pixels = facts["photos"], facts["width"] * facts["height"]

    def seconds(size: Size) -> float:
        return training_seconds(size.splats, pixels / size.downsample**2, size.steps, trainer)

    total = (mask_seconds(facts["width"], facts["height"]) + 0.1) * photos + 90 + 2 * seconds(sizes["compact"]) + 0.12 * photos  # masks, start points, reference + compact, exposure + score
    if quality == "fine":
        total += seconds(sizes["fine"])
    elif quality == "rooms":
        whole, pieces = sizes["rooms"], sizes["pieces"]
        total += pieces * training_seconds(whole.splats * 1.33 / pieces, pixels / whole.downsample**2,
                                           round(whole.steps * 1.5 / pieces), trainer)
    return total / 60


def free_memory_gb() -> float | None:
    rows = nvidia_smi("memory.free")
    return rows[0][0] / 1024 if rows else None


def estimate(project_dir: Path | str, quality: str, trainer: str | None = None) -> dict[str, Any]:
    """What a run would need now. Without a dense cloud all numbers are 0 and ``reason_key`` says why.

    The first call of a project reads its dense cloud (some seconds to a minute); later ones are instant."""
    empty = {"splats": 0, "steps": 0, "minutes": 0.0, "vram_gb": 0.0, "file_mb": 0.0, "pieces": 0, "recommended": "fine"}
    import psutil  # here, so that the app opens without it

    try:
        trainer = trainer or read_splat_settings(project_dir)["trainer"]
        facts = survey(Path(project_dir))
        sizes = size_for(facts, quality, free_memory_gb(), psutil.virtual_memory().available / 2**30, trainer)
    except source.SplatError as error:
        return {**empty, "reason_key": error.key}
    main = sizes[quality]
    piece = main.splats if quality != "rooms" else 1.33 * main.splats / sizes["pieces"]
    minutes = minutes_for(facts, sizes, quality, trainer)
    if source.own_depth(project_dir, trainer):
        minutes += (OWN_DEPTH_S[0] + OWN_DEPTH_S[1] * facts["photos"]) / 60
    fixed, per_million = VRAM_GB[trainer]
    return {"splats": main.splats, "steps": main.steps, "minutes": round(minutes, 1),
            "vram_gb": round(fixed + per_million * piece / 1e6, 1),
            "file_mb": round(main.splats * SPZ_BYTES / 1e6, 1), "pieces": sizes["pieces"],
            "recommended": sizes["recommended"], "reason_key": sizes["reason_key"]}
