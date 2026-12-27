# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Close holes of the floor and ceiling levels with the compact depth evidence (end of step 6, indoor).

Surface fusion puts one textureless or glossy floor (ceiling) onto one height and then drops many of the moved points
again in its visibility check: the finished cloud has holes where several cameras did measure the surface. The depth
evidence (``products/depth/depth_points.npz``) still has those measurements. This step adds points ON the level, in the
usual point density, in every 5 cm cell for which all of this holds:

* the level is real: the finished cloud has at least ``min_level_area_m2`` of the class exactly on it,
* evidence of the same class, confirmed by ``min_views`` views, lies within ``support_m`` of this level,
* the cloud has no surface there yet (any class on the level, or the same class within ``layer_m``: no second layer),
* the cell is part of a surface the cloud already has a piece of, not of a speck, a thin line or an island,
* the cameras do not look through the cell (``free_space.npz``: stair eyes, shafts, galleries),
* a camera standing over this floor (under this ceiling) sees the cell without a wall, window or door in between
  (nothing outside behind glass, no terrain below the windows),
* a floor cell lies below a measured ceiling (no terrace behind glass nobody recognised, no yard behind an open gate).

Existing points are never changed, moved or removed; new points are appended. A second run adds nothing.
Cloud, scores and report are exchanged together: a failure puts the old files back, and after a crash the next start
does (``_repair``). Without readable free space nothing is filled, a stair eye could not be told from a hole.

    python -m samcloud.engine.level_fill --project <project> [--mode audit] [--out-dir <dir>]
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

SECTION = "level_fill"
REPORT_NAME = "level_fill.json"
BACKUP_DIR = "before_level_fill"
SWAP_NAME = "level_fill_swap.json"  # exists only while the files are exchanged (or after a crash in that moment)
DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "mode": "apply",
    "cell_m": 0.05,
    "min_views": 2,             # independent views behind one evidence point
    "min_evidence": 2,          # evidence points per cell
    "support_m": 0.05,          # evidence within this height of the level
    "on_level_m": 0.03,         # cloud points this close lie on the level
    "layer_m": 0.25,            # same class this close: the cell has its surface already
    "min_level_area_m2": 1.0,
    "min_agreement": 0.5,       # share of the existing level the evidence must confirm (else another frame)
    "through_depth_m": 0.25,    # rays passing up to this far behind the level ...
    "max_through": 6.0,         # ... per ray ending on it
    "view_height_m": 3.5,       # cameras up to this far above a floor / below a ceiling
    "view_range_m": 12.0,
    "ceiling_reach_m": 0.3,     # a floor cell needs a measured ceiling above it, at most this far aside
    "blockers": ["wall", "window", "door"],
}
_MODES = ("apply", "audit")
MIN_POINTS = 3                  # points that make a cell covered


class LevelFillError(ValueError):
    """Invalid settings or inputs that do not belong together."""


def parse_settings(section: dict[str, Any] | None) -> dict[str, Any]:
    """Validated settings (defaults for missing keys; unknown keys raise)."""
    settings = {**DEFAULTS, "blockers": list(DEFAULTS["blockers"])}
    if section is None:
        return settings
    if not isinstance(section, dict):
        raise LevelFillError(f"{SECTION} must be a mapping")
    unknown = sorted(set(section) - set(DEFAULTS))
    if unknown:
        raise LevelFillError(f"{SECTION}: unknown key(s) {', '.join(unknown)}")
    for key, value in section.items():
        if key == "enabled":
            if not isinstance(value, bool):
                raise LevelFillError(f"{SECTION}.enabled must be true or false")
        elif key == "mode":
            if value not in _MODES:
                raise LevelFillError(f"{SECTION}.mode must be 'apply' or 'audit'")
        elif key == "blockers":
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise LevelFillError(f"{SECTION}.blockers must be a list of class names")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise LevelFillError(f"{SECTION}.{key} must be a non-negative number")
        settings[key] = value
    if settings["cell_m"] <= 0:
        raise LevelFillError(f"{SECTION}.cell_m must be positive")
    return settings


def load_settings(path: Path | str | None = None) -> dict[str, Any]:
    """The ``level_fill`` section of ``path`` (default: config/class_profiles.yml plus the overlay)."""
    import yaml

    from samcloud.core.configuration import apply_config_overlay
    from samcloud.engine.profiles.schema import DEFAULT_PROFILES_PATH

    source = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    data = yaml.safe_load(source.read_text(encoding="utf-8")) if source.is_file() else {}
    if path is None:
        data = apply_config_overlay("class_profiles.yml", data or {})
    if data is not None and not isinstance(data, dict):
        raise LevelFillError("class profile configuration must contain a mapping")
    return parse_settings((data or {}).get(SECTION))


# --------------------------------------------------------------------------- geometry (metres)


class _Grid:
    """Cells at fixed multiples of ``size`` (the same cells in every run), limited to the area of ``points``."""

    def __init__(self, points: np.ndarray, size: float):
        self.size = float(size)
        self.base = np.floor(points[:, :2].min(axis=0) / size).astype(np.int64) - 4
        self.shape = tuple((np.floor(points[:, :2].max(axis=0) / size).astype(np.int64) - self.base + 5).tolist())

    def cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(flat cell index, inside the grid) per point."""
        index = np.floor(np.asarray(xy[:, :2], dtype=np.float64) / self.size).astype(np.int64) - self.base
        inside = ((index >= 0) & (index < self.shape)).all(axis=1)
        return index[:, 0] * self.shape[1] + index[:, 1], inside

    def count(self, xy: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        flat, inside = self.cells(xy)
        weights = None if weights is None else np.asarray(weights, dtype=np.float64)[inside]
        return np.bincount(flat[inside], weights, self.shape[0] * self.shape[1]).reshape(self.shape)


def _barrier(xyz: np.ndarray, grid: _Grid, low: float, high: float) -> np.ndarray:
    """Cells with an upright surface between two heights: points in at least four 20 cm slices."""
    rows = (xyz[:, 2] > low) & (xyz[:, 2] < high)
    flat, inside = grid.cells(xyz[rows])
    level = np.floor((xyz[rows, 2] - low) / 0.2).astype(np.int64)
    slices = int(level.max()) + 1 if len(level) else 1
    columns = np.unique(flat[inside] * slices + level[inside]) // slices
    return np.bincount(columns, minlength=grid.shape[0] * grid.shape[1]).reshape(grid.shape) >= 4


def _in_view(cameras: np.ndarray, barrier: np.ndarray, grid: _Grid, reach: float) -> np.ndarray:
    """Cells a straight horizontal line joins with a camera without crossing the barrier."""
    from scipy import ndimage

    seen = np.zeros(barrier.shape, dtype=bool)
    if not len(cameras):
        return seen
    cross = ndimage.generate_binary_structure(2, 1)
    padded = np.pad(ndimage.binary_dilation(barrier, cross), 1, constant_values=True)  # lines end at the border
    flat_barrier, flat_seen = padded.ravel(), np.zeros(padded.size, dtype=bool)
    angles = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    steps = np.arange(int(reach / grid.size) + 1)
    du, dv = np.outer(steps, np.cos(angles)), np.outer(steps, np.sin(angles))
    _, first = np.unique(np.floor(cameras[:, :2] / 0.25).astype(np.int64), axis=0, return_index=True)
    for camera in cameras[np.sort(first), :2]:
        start = camera / grid.size - grid.base + 1
        i = np.clip(np.floor(start[0] + du), 0, padded.shape[0] - 1).astype(np.int64)
        j = np.clip(np.floor(start[1] + dv), 0, padded.shape[1] - 1).astype(np.int64)
        flat = i * padded.shape[1] + j
        blocked = flat_barrier[flat]
        blocked[:3] = False  # a camera close to a wall still looks away from it
        flat_seen[flat[~np.logical_or.accumulate(blocked, axis=0)]] = True
    seen = flat_seen.reshape(padded.shape)[1:-1, 1:-1]
    return ndimage.binary_dilation(seen, np.ones((3, 3), dtype=bool), iterations=2)  # up to the foot of the wall


def _colours(places: np.ndarray, known: np.ndarray, rgb: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """(colour from the surrounding points of the level, blended over ever wider areas; row of the nearest point)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(known).query(places, workers=4)
    grid = _Grid(np.vstack((known, places)), size)
    weight = grid.count(known)
    sums = [grid.count(known, rgb[:, axis]) for axis in range(3)]
    colour = np.tile(rgb.mean(axis=0), (*grid.shape, 1))
    for sigma in (32, 16, 8, 4, 2, 1):  # the closest scale with enough points decides
        near = ndimage.gaussian_filter(weight.astype(np.float64), sigma)
        trust = np.minimum(near / (0.05 * float(np.median(weight[weight > 0]))), 1.0)[..., None]
        local = np.dstack([ndimage.gaussian_filter(values, sigma) for values in sums]) / np.maximum(near, 1e-9)[..., None]
        colour = colour * (1 - trust) + local * trust
    flat, _ = grid.cells(places)
    return np.clip(np.round(colour.reshape(-1, 3)[flat]), 0, 255).astype(np.uint8), nearest


def missing_level_points(
    xyz: np.ndarray, labels: np.ndarray, evidence: dict[str, np.ndarray], free: dict[str, np.ndarray] | None,
    levels: list[tuple[str, int, float]], cameras: np.ndarray, blocker_ids: list[int], settings: dict[str, Any],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Points to add and one record per level. All coordinates in metres, z up.

    ``levels`` are (kind ``floor`` or ``ceiling``, class id, height); ``evidence`` has xyz, class_id and n_views,
    ``free`` has centres, through and ending of the free-space voxels.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree

    size, on_level = float(settings["cell_m"]), float(settings["on_level_m"])
    grid = _Grid(xyz, size)
    cell_area = size * size
    blockers = xyz[np.isin(labels, blocker_ids)]
    found: list[tuple[np.ndarray, ...]] = []
    records: list[dict[str, Any]] = []

    # everything seen of a ceiling: the evidence too, else a hole in the ceiling would keep the one in the floor open
    overhead = {class_id for kind, class_id, _ in levels if kind == "ceiling"}
    seen_ceiling = np.isin(evidence["class_id"], list(overhead)) & (evidence["n_views"] >= settings["min_views"])
    seen_ceiling, own_ceiling = evidence["xyz"][seen_ceiling], xyz[np.isin(labels, list(overhead))]

    def below_ceiling(height: float) -> np.ndarray:
        roof = grid.count(own_ceiling[own_ceiling[:, 2] > height + 1.5]) >= MIN_POINTS
        # filled points lie within support_m of their evidence: the lower limit keeps a second run the same
        roof |= grid.count(seen_ceiling[seen_ceiling[:, 2] > height + 1.5 - settings["support_m"]]) >= settings["min_evidence"]
        return ndimage.distance_transform_edt(~roof) * size <= settings["ceiling_reach_m"] if roof.any() else roof

    def on(height: float, class_id: int, tolerance: float) -> np.ndarray:
        return (labels == class_id) & (np.abs(xyz[:, 2] - height) <= tolerance)

    real = []
    for kind, class_id, height in levels:
        area = float((grid.count(xyz[on(height, class_id, 0.01)]) >= MIN_POINTS).sum() * cell_area)
        record = {"kind": kind, "height": round(height, 3), "area_m2": round(area, 2), "added_points": 0}
        records.append(record)
        if area < settings["min_level_area_m2"]:
            record["skipped"] = "no such level in the finished cloud"
            continue
        rows = (evidence["class_id"] == class_id) & (evidence["n_views"] >= settings["min_views"])
        rows &= np.abs(evidence["xyz"][:, 2] - height) <= settings["support_m"]
        support = grid.count(evidence["xyz"][rows]) >= settings["min_evidence"]
        surface = support | (grid.count(xyz[on(height, class_id, on_level)]) >= MIN_POINTS)
        close = ndimage.distance_transform_edt(~surface) * size <= 0.5
        real.append((area, kind, class_id, height, record, rows, support, close))
    new_xyz = np.empty((0, 3))
    new_labels = np.empty(0, dtype=np.int64)
    camera_cell, camera_inside = grid.cells(cameras)
    for area, kind, class_id, height, record, rows, support, _ in sorted(real, key=lambda item: -item[0]):  # main level first
        up = 1.0 if kind == "floor" else -1.0
        level_rows = np.abs(xyz[:, 2] - height) <= on_level
        counts = grid.count(xyz[level_rows & (labels == class_id)])
        own = counts >= MIN_POINTS
        near = np.vstack((xyz[on(height, class_id, settings["layer_m"])],
                          new_xyz[(new_labels == class_id) & (np.abs(new_xyz[:, 2] - height) <= settings["layer_m"])]))
        covered = (grid.count(xyz[level_rows]) >= MIN_POINTS) | (grid.count(near) >= MIN_POINTS)
        agreement = float((support & own).sum() / max(int(own.sum()), 1))
        record.update(evidence_m2=round(float(support.sum() * cell_area), 2), agreement=round(agreement, 3),
                      covered_before=round(float((covered & support).sum() / max(int(support.sum()), 1)), 4))
        if agreement < settings["min_agreement"]:
            record["skipped"] = "the depth evidence does not lie on this level"
            continue
        # a surface, not specks and lines: at least three cells wide together with what the cloud has there
        surface = ndimage.binary_opening(support | own, np.ones((3, 3), dtype=bool))
        hole = support & ~covered
        see_through = np.zeros(grid.shape, dtype=bool)
        if free is not None and len(free["centres"]):
            behind = (height - free["centres"][:, 2]) * up
            passing = (behind > 0.075) & (behind <= settings["through_depth_m"])
            ending = np.abs(behind) <= 0.075
            box = lambda values: ndimage.uniform_filter(values, 3, mode="constant") * 9  # noqa: E731
            passes = box(grid.count(free["centres"][passing], free["through"][passing]))
            ends = box(grid.count(free["centres"][ending], free["ending"][ending]))
            see_through = passes > settings["max_through"] * (ends + 1)
        above = (cameras[:, 2] - height) * up
        in_storey = (above > 0.2) & (above <= settings["view_height_m"])
        for _, other_kind, _, other, *_, close in real:  # a camera belongs to the level it stands over (hangs under)
            if other_kind == kind and (other - height) * up > settings["layer_m"]:
                between = in_storey & camera_inside & ((cameras[:, 2] - other) * up > 0)
                in_storey[between] = ~close.ravel()[camera_cell[between]]
        storey = cameras[in_storey]
        reach = max(2.3, float(np.median(np.abs(storey[:, 2] - height))) + 0.3) if len(storey) else 2.3
        low, high = (height + 0.3, height + reach) if up > 0 else (height - reach, height - 0.2)
        barrier = _barrier(blockers, grid, low, high)
        in_view = _in_view(storey, barrier, grid, float(settings["view_range_m"]))
        # holes of this level only: every piece between the walls needs a twentieth of the level's own cells
        pieces, number = ndimage.label(surface & ~barrier, np.ones((3, 3), dtype=bool))
        size_of_piece = np.bincount(pieces.ravel(), minlength=number + 1)
        belongs = np.bincount(pieces.ravel(), own.ravel(), number + 1) >= np.maximum(0.05 * size_of_piece, 1)
        belongs[0] = False
        kept = belongs[pieces]
        # up to the wall face, never into the piece on its other side: that piece would count as filled in a second run
        kept |= (pieces == 0) & ndimage.binary_dilation(kept, np.ones((3, 3), dtype=bool), iterations=2)
        surface &= kept
        inside = below_ceiling(height) if kind == "floor" else np.ones(grid.shape, dtype=bool)
        fill = hole & surface & ~see_through & in_view & inside
        # heights of one level a few centimetres apart are depth errors: such a side level only gets small holes closed
        if fill.sum() > own.sum() and any(other is not record and other_kind == kind and size_of > area and
                                          abs(other_height - height) <= settings["layer_m"]
                                          for size_of, other_kind, _, other_height, other, *_ in real):
            fill[:] = False
            record["skipped"] = "side height of a larger level"
        record.update(holes_m2=round(float(hole.sum() * cell_area), 2),
                      seen_through_m2=round(float((hole & see_through).sum() * cell_area), 2),
                      no_surface_m2=round(float((hole & ~surface).sum() * cell_area), 2),
                      not_in_view_m2=round(float((hole & ~see_through & ~in_view).sum() * cell_area), 2),
                      no_ceiling_m2=round(float((hole & surface & ~see_through & in_view & ~inside).sum() * cell_area), 2),
                      filled_m2=round(float(fill.sum() * cell_area), 2),
                      covered_after=round(float(((covered | fill) & support).sum() / max(int(support.sum()), 1)), 4))
        if not fill.any():
            continue
        side = int(np.clip(round(float(np.sqrt(np.median(counts[own])))), 3, 6))  # usual density of this level
        offsets = (np.arange(side) + 0.5) / side
        i, j = np.nonzero(fill)
        places = np.empty((len(i), side, side, 2))
        places[..., 0] = (i[:, None, None] + grid.base[0] + offsets[None, :, None]) * size
        places[..., 1] = (j[:, None, None] + grid.base[1] + offsets[None, None, :]) * size
        places = places.reshape(-1, 2)
        flat, _ = grid.cells(xyz)
        beside = xyz[level_rows & fill.ravel()[np.clip(flat, 0, fill.size - 1)], :2]
        if len(beside):  # a cell with one or two points keeps them
            distance, _ = cKDTree(beside).query(places, distance_upper_bound=0.6 * size / side, workers=4)
            places = places[~np.isfinite(distance)]
        points = np.column_stack((places, np.full(len(places), height)))
        views = np.zeros(grid.shape[0] * grid.shape[1], dtype=np.int64)
        flat, inside = grid.cells(evidence["xyz"][rows])
        np.maximum.at(views, flat[inside], evidence["n_views"][rows][inside].astype(np.int64))
        found.append((points, np.full(len(points), class_id), views[grid.cells(points)[0]],
                      np.full(len(points), height)))
        new_xyz, new_labels = np.vstack((new_xyz, points)), np.concatenate((new_labels, found[-1][1]))
        record["added_points"] = int(len(points))
    empty = {"xyz": np.empty((0, 3)), "labels": np.empty(0, np.int64), "views": np.empty(0, np.int64),
             "height": np.empty(0)}
    if not found:
        return empty, records
    return {"xyz": np.vstack([item[0] for item in found]), "labels": np.concatenate([item[1] for item in found]),
            "views": np.concatenate([item[2] for item in found]),
            "height": np.concatenate([item[3] for item in found])}, records


# --------------------------------------------------------------------------- files


def _temporary(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{target.name.split('.')[0]}.level_{os.getpid()}_", suffix=target.suffix,
                                    dir=target.parent)
    os.close(handle)
    return Path(name)


def _signature(path: Path) -> list[int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return [stat.st_size, stat.st_mtime_ns]


def _running(pid: int, started: float | None = None) -> bool:
    """Another process with this number (and start time, numbers are reused) is alive."""
    import psutil

    if pid == os.getpid():
        return False
    try:
        return psutil.pid_exists(pid) if started is None else abs(psutil.Process(pid).create_time() - started) < 1
    except psutil.Error:
        return False


def _drop(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:  # a leftover only; ``_sweep`` of a later run takes it
        pass


def _sweep(folder: Path) -> None:
    """Remove temporary files of level fill processes that are gone."""
    for left in folder.glob("*.level_*") if folder.is_dir() else ():
        match = re.search(r"\.level_(\d+)_", left.name)
        if match and left.is_file() and not _running(int(match.group(1))):
            _drop(left)


def _close_swap(folder: Path, record: dict[str, Any]) -> None:
    """The new files are in place: keep the old ones in the backup folder (or drop them), then forget the exchange."""
    for entry in record["files"]:
        old = folder / entry["old"]
        if record["backup"] and entry["keep"] and old.is_file():
            (folder / record["backup"]).mkdir(exist_ok=True)
            os.replace(old, folder / record["backup"] / Path(entry["target"]).name)
        _drop(old)
        _drop(folder / entry["new"])
    (folder / SWAP_NAME).unlink(missing_ok=True)


def _undo_swap(folder: Path, record: dict[str, Any]) -> None:
    """Put the old files back; may be repeated until it succeeds."""
    for entry in record["files"]:
        target, old = folder / entry["target"], folder / entry["old"]
        if entry["before"] is None:
            target.unlink(missing_ok=True)
        elif _signature(target) != entry["before"] and old.is_file():
            os.replace(old, target)
    for entry in record["files"]:
        _drop(folder / entry["old"])
        _drop(folder / entry["new"])
    (folder / SWAP_NAME).unlink(missing_ok=True)


def _repair(folder: Path, log: Callable[[str], None] | None, *, read_only: bool = False) -> None:
    """Finish what a crashed run left behind: never half of an exchange, no temporary files."""
    path = folder / SWAP_NAME
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if _running(record["pid"], record["started"]):
            raise LevelFillError("another level fill is writing this cloud right now")
        if read_only:
            raise LevelFillError("an earlier level fill was interrupted while it exchanged cloud and scores; "
                                 "run it once without --mode audit and --out-dir to repair that")
        now = [_signature(folder / entry["target"]) for entry in record["files"]]
        if now[0] not in (record["files"][0]["before"], record["files"][0]["after"]):  # a later step wrote a new cloud
            _close_swap(folder, {**record, "backup": None})
        elif now == [entry["after"] for entry in record["files"]]:
            _close_swap(folder, record)
        else:
            _undo_swap(folder, record)
            if log is not None:
                log("Level fill: an earlier run was interrupted while it exchanged cloud and scores; both are restored.")
    if not read_only:
        _sweep(folder)


def _swap(folder: Path, staged: list[tuple[Path, Path, bool]], backup: str | None) -> None:
    """Exchange (new file, target, keep the old one) together; the first target is the cloud. All or nothing."""
    import psutil

    files = []
    record = {"pid": os.getpid(), "started": psutil.Process().create_time(), "backup": backup, "files": files}

    def name(path: Path) -> str:
        try:
            return os.path.relpath(path, folder)
        except ValueError:  # another drive
            return str(path)

    try:
        for new, target, keep in staged:
            with open(new, "rb+") as handle:
                os.fsync(handle.fileno())
            old = _temporary(target)
            old.unlink()
            files.append({"target": name(target), "new": name(new), "old": name(old), "keep": keep,
                          "before": _signature(target), "after": _signature(new)})
            if target.is_file():
                try:
                    os.link(target, old)  # the exchange leaves the old content under this name
                except OSError:
                    shutil.copy2(target, old)
        _write_text(folder / SWAP_NAME, json.dumps(record))
        for new, target, _ in staged:
            os.replace(new, target)
    except BaseException as error:
        try:
            _undo_swap(folder, record)
        except OSError as second:
            raise LevelFillError(f"cloud and scores could not be exchanged ({error}) and not all old files could be put "
                                 f"back ({second}). They do not match until the next start of the level fill, which "
                                 "restores them") from error
        if isinstance(error, Exception):
            raise LevelFillError(f"cloud and scores could not be exchanged ({error}); both are as before") from error
        raise
    try:
        _close_swap(folder, record)
    except OSError:  # everything is in place; the next start tidies up
        pass


def _write_text(path: Path, text: str) -> None:
    temporary = _temporary(path)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _read_scores(path: Path | None, count: int) -> dict[str, np.ndarray] | None:
    from samcloud.engine.profiles.cloud_io import read_npz

    if path is None:
        return None
    if path.suffix not in (".npz", ".gz"):
        raise LevelFillError(f"score sidecar {path} must be an .npz or .npz.gz file")
    arrays = read_npz(path)
    if not any(np.ndim(values) == 1 and len(values) == count for values in arrays.values()):
        raise LevelFillError(f"score sidecar {path} is not row aligned with the cloud ({count:,} points)")
    return arrays


def _write_scores(path: Path, arrays: dict[str, np.ndarray], packed: bool) -> None:
    if not packed:
        with open(path, "wb") as handle:
            np.savez(handle, **arrays)
        return
    buffer = io.BytesIO()  # the zip writer seeks back, a gzip stream cannot
    np.savez(buffer, **arrays)
    with gzip.open(path, "wb", compresslevel=3) as handle:
        handle.write(buffer.getbuffer())


def _extended_scores(arrays: dict[str, np.ndarray], count: int, added: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Score rows of the new points, with the placeholders the depth fill uses for its points."""
    size = len(added["labels"])
    own = {"top1_class": added["labels"], "top1_conf": np.full(size, 0.5),
           "view_count": np.minimum(added["views"], 65535), "prior_only": np.ones(size, dtype=bool)}
    return {name: np.concatenate((values, own.get(name, np.zeros(size, values.dtype)).astype(values.dtype)))
            if np.ndim(values) == 1 and len(values) == count else values for name, values in arrays.items()}


def _levels(planes: dict[str, Any] | None, ids: dict[str, int], unit: float) -> list[tuple[str, int, float]]:
    return [(kind, ids[kind], float(height) / unit) for kind in ("floor", "ceiling")
            for height in ((planes or {}).get(kind) or {}).get("levels") or [] if kind in ids]


def _free_space(path: Path, unit: float) -> dict[str, np.ndarray]:
    """The free-space voxels; an error when they cannot be used, because only they show stair eyes and shafts."""
    try:
        with np.load(path) as archive:
            voxel = float(archive["voxel_m"])
            free = {"centres": (archive["origin"] + (archive["indices"] + 0.5) * voxel) / unit,
                    "through": archive["through"], "ending": archive["ending"]}
    except Exception as error:  # noqa: BLE001 - missing, cut off, not a zip file, arrays missing: all the same here
        reason = "is missing" if not path.is_file() else f"cannot be read ({type(error).__name__}: {error})"
        raise LevelFillError(f"{path} {reason}. Without it an open stair eye or shaft looks like a hole, so nothing was "
                             "filled; recompute step 6 to get it back") from error
    if not len(free["centres"]) or not len(free["centres"]) == len(free["through"]) == len(free["ending"]):
        raise LevelFillError(f"{path} is empty or incomplete. Without it an open stair eye or shaft looks like a hole, so "
                             "nothing was filled; recompute step 6 to get it back")
    return free


def _backup_name(folder: Path) -> str:
    name, number = BACKUP_DIR, 2
    while (folder / name).exists():
        name, number = f"{BACKUP_DIR}_{number}", number + 1
    return name


def run_stage(classified_ply: Path | str, scores_path: Path | str | None, depth_dir: Path | str,
              planes: dict[str, Any] | None, sparse_dir: Path | str, settings: dict[str, Any] | None = None, *,
              units_per_metre: float = 1.0, classes_json: Path | str | None = None, mode: str | None = None,
              out_dir: Path | str | None = None, report_dir: Path | str | None = None, backup: bool = False,
              cameras: np.ndarray | None = None, report_unchanged: bool = True,
              log: Callable[[str], None] | None = print) -> dict[str, Any]:
    """Fill the level holes of a classified cloud (in place, or into ``out_dir``) and keep the scores row aligned.

    ``planes`` is ``planes`` of the surface fusion report. Cloud and scores are only written when points are added; they
    and the report are complete on disk before they are exchanged together. ``backup`` keeps the replaced files."""
    from samcloud.engine.profiles.cloud_io import cloud_arrays, read_cloud, write_cloud
    from samcloud.engine.profiles.schema import ClassNameResolver, class_entries

    started = time.perf_counter()
    settings = parse_settings(None) if settings is None else settings
    mode = mode or settings["mode"]
    if mode not in _MODES:
        raise LevelFillError("mode must be 'apply' or 'audit'")
    classified_ply, depth_dir = Path(classified_ply), Path(depth_dir)
    _repair(classified_ply.parent, log, read_only=mode == "audit" or out_dir is not None)
    scores_file = Path(scores_path) if scores_path is not None and Path(scores_path).is_file() else None
    if scores_path is not None and scores_file is None:
        packed = [name for name in (f"{scores_path}.gz", f"{scores_path}.zst") if Path(name).is_file()]
        if packed:
            raise LevelFillError(f"score sidecar {scores_path} is missing but a compressed copy exists ({packed[0]})")
    unit = float(units_per_metre) if units_per_metre and units_per_metre > 0 else 1.0
    report: dict[str, Any] = {"enabled": True, "mode": mode, "units_per_metre": unit, "cloud": str(classified_ply),
                              "settings": settings, "added_points": 0, "levels": []}
    resolver = ClassNameResolver(class_entries("indoor", classes_json))
    levels = _levels(planes, resolver.ids, unit)
    if not levels:
        report["skipped"] = "surface fusion found no floor or ceiling level"
    elif not (depth_dir / "depth_points.npz").is_file():
        report["skipped"] = "no depth evidence"
    outputs: dict[str, str] = {}
    report["outputs"] = outputs
    if report_dir is not None and mode == "apply":
        _sweep(Path(report_dir))
    report_files = [Path(folder) / REPORT_NAME for folder in dict.fromkeys(
        str(folder) for folder in (report_dir, out_dir) if folder is not None)]
    if "skipped" not in report:
        free = _free_space(depth_dir / "free_space.npz", unit)
        vertex = read_cloud(classified_ply)
        xyz, rgb, labels = cloud_arrays(vertex)
        count = len(vertex)
        report["points"] = count
        scores = _read_scores(scores_file, count)
        xyz = xyz.astype(np.float64) / unit
        with np.load(depth_dir / "depth_points.npz") as archive:
            classes = archive["class_id"]
            rows = np.isin(classes, sorted({level[1] for level in levels}))
            evidence = {"xyz": archive["xyz"][rows].astype(np.float64) / unit, "class_id": classes[rows],
                        "n_views": archive["n_views"][rows]}
        if cameras is None:
            from samcloud.colmap.plane_fill import load_views

            cameras = np.array([view.center for view in load_views(Path(sparse_dir))]).reshape(-1, 3)
        unknown = [name for name in settings["blockers"] if name not in resolver.ids]
        if unknown:
            raise LevelFillError(f"{SECTION}.blockers: unknown class name(s) {', '.join(unknown)}")
        added, report["levels"] = missing_level_points(
            xyz, labels, evidence, free, levels,
            np.asarray(cameras, dtype=np.float64) / unit, [resolver.ids[name] for name in settings["blockers"]], settings)
        size = len(added["labels"])
        report["would_add_points" if mode == "audit" else "added_points"] = size
        report["final_points"] = count + (size if mode == "apply" else 0)
        if size and mode == "apply":
            new = np.zeros(size, dtype=vertex.dtype)
            for axis, name in enumerate(("x", "y", "z")):
                new[name] = added["xyz"][:, axis] * unit
            new["scalar_class"] = added["labels"]
            for class_id, height in np.unique(np.column_stack((added["labels"], added["height"])), axis=0):
                rows = (added["labels"] == class_id) & (added["height"] == height)
                known = np.flatnonzero((labels == class_id) & (np.abs(xyz[:, 2] - height) <= settings["on_level_m"]))
                colour, nearest = _colours(added["xyz"][rows, :2], xyz[known, :2],
                                           np.full((len(known), 3), 200) if rgb is None else rgb[known],
                                           settings["cell_m"])
                if rgb is not None:
                    for axis, name in enumerate(("red", "green", "blue")):
                        new[name][rows] = colour[:, axis]
                if "fine_term" in (vertex.dtype.names or ()):
                    new["fine_term"][rows] = vertex["fine_term"][known[nearest]]
            folder = Path(out_dir) if out_dir is not None else classified_ply.parent
            staged: list[tuple[Path, Path, bool]] = []

            def stage(target: Path, keep: bool) -> Path:
                staged.append((_temporary(target), target, keep))
                return staged[-1][0]

            try:
                target = folder / classified_ply.name
                outputs["cloud"] = str(target)
                write_cloud(stage(target, True), np.concatenate((vertex, new)))
                if scores is not None and scores_file is not None:
                    target = folder / scores_file.name
                    outputs["scores"] = str(target)
                    _write_scores(stage(target, True), _extended_scores(scores, count, added), scores_file.suffix == ".gz")
                kept = _backup_name(folder) if backup and out_dir is None else None
                if kept:
                    report["backup"] = str(folder / kept)
                report["seconds"] = round(time.perf_counter() - started, 2)
                for path in report_files:
                    stage(path, False).write_text(json.dumps(report, indent=2), encoding="utf-8")
                _swap(folder, staged, kept)
            except BaseException:
                if not (folder / SWAP_NAME).is_file():  # else the next start still needs them
                    for temporary, _, _ in staged:
                        temporary.unlink(missing_ok=True)
                raise
    if not outputs:
        report["seconds"] = round(time.perf_counter() - started, 2)
        for path in report_files if report_unchanged else ():
            _write_text(path, json.dumps(report, indent=2))
    if log is not None:
        extra = f" ({report['skipped']})" if report.get("skipped") else ""
        log(f"Level fill ({mode}): {report.get('would_add_points', report['added_points']):,} points in holes of "
            f"floor and ceiling{extra}.")
    return report


# --------------------------------------------------------------------------- command line


def _update_counters(project: Path, points: int) -> None:
    """The point counters of a finished project follow the cloud (the dated copies of the run stay). Nothing is written
    when they already do, so a run whose counters could not be written is caught up by the next one."""
    path, report_path = project / "reports" / "run_metrics.json", project / "reports" / REPORT_NAME
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    section = {key: report[key] for key in ("mode", "points", "added_points", "final_points", "levels", "seconds")
               if key in report}
    known = data.setdefault("settings", {}).get(SECTION)
    if report.get("final_points") != points or not report.get("added_points"):
        section = known  # the report is about another cloud
    if data.get("classified_points") == points and section == known:
        return
    data["classified_points"] = points
    if data.get("unknown_points") is not None and points:
        data["classified_coverage_percent"] = (points - data["unknown_points"]) / points * 100
    if section is not None:
        data["settings"][SECTION] = section
    _write_text(path, json.dumps(data, indent=2, ensure_ascii=False))


def fill_project(project: Path | str, settings: dict[str, Any], *, mode: str | None = None,
                 out_dir: Path | str | None = None, log: Callable[[str], None] | None = print) -> dict[str, Any]:
    """The step on a finished project: keeps the replaced cloud in ``products/classified/before_level_fill``."""
    from samcloud.core.outdated import is_outdated

    project = Path(project).resolve()
    products = project / "products"
    cloud = products / "classified" / "classified.ply"
    dense = next((folder for folder in (products / "dense", project / "processing_cache" / "dense")
                  if (folder / "sparse").is_dir()), products / "dense")
    fusion = products / "dense" / "surface_fusion.json"
    metrics = project / "reports" / "run_metrics.json"
    run_settings = json.loads(metrics.read_text(encoding="utf-8")).get("settings", {}) if metrics.is_file() else {}
    planes = (json.loads(fusion.read_text(encoding="utf-8")) if fusion.is_file()
              else run_settings.get("surface_fusion") or {}).get("planes")
    if not cloud.is_file() and not (cloud.parent / SWAP_NAME).is_file():
        raise LevelFillError(f"no classified cloud: {cloud}")
    for part in ("dense", "classified", "depth"):
        if is_outdated(products, part):
            raise LevelFillError(f"products/{part} belongs to an older alignment; process the project again first")
    unit = run_settings.get("units_per_metre")
    unit = float(unit.get("units_per_metre", 1.0)) if isinstance(unit, dict) else float(unit or 1.0)
    changes_project = out_dir is None and (mode or settings["mode"]) == "apply"
    _repair(cloud.parent, log, read_only=not changes_project)  # before the files are looked up
    scores = next((path for path in (cloud.with_name("classified_scores.npz"), cloud.with_name("classified_scores.npz.gz"))
                   if path.is_file()), None)
    report = run_stage(cloud, scores, products / "depth", planes, dense / "sparse", settings, units_per_metre=unit,
                       mode=mode, out_dir=out_dir, report_dir=project / "reports" if changes_project else None,
                       backup=True, report_unchanged=False, log=log)
    if changes_project and "final_points" in report:
        try:
            _update_counters(project, report["final_points"])
        except (OSError, ValueError) as error:
            raise LevelFillError(f"the cloud is complete ({report['added_points']:,} points added), but the counters in "
                                 f"{metrics} could not be written ({error}). Run the same command again to catch up") from error
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m samcloud.engine.level_fill", description=__doc__.split("\n")[0])
    parser.add_argument("--project", type=Path, required=True, help="project folder with a finished classification")
    parser.add_argument("--mode", choices=_MODES, help="audit: only report")
    parser.add_argument("--out-dir", type=Path, help="write the results here and leave the project as it is")
    parser.add_argument("--config", type=Path, help="class_profiles.yml (default: config/class_profiles.yml + overlay)")
    args = parser.parse_args(argv)
    if args.out_dir is not None and args.out_dir.resolve() == (args.project / "products" / "classified").resolve():
        raise SystemExit("--out-dir must differ from the folder of the cloud")
    try:
        report = fill_project(args.project, load_settings(args.config), mode=args.mode, out_dir=args.out_dir)
    except LevelFillError as error:
        raise SystemExit(f"Level fill: {error}") from error
    for level in report["levels"]:
        detail = level["skipped"] if "skipped" in level else (f"{level['covered_before']:.1%} -> {level['covered_after']:.1%} of "
                                          f"{level['evidence_m2']} m2 seen, {level['added_points']:,} points")
        print(f"  {level['kind']} {level['height']:+.3f} m: {detail}")
    if report.get("backup"):
        print(f"  previous cloud: {report['backup']}")
    print(f"  {report['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
