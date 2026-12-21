# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""File helpers for class profiles: PLY with all vertex properties, score NPZ (optionally .gz),
instance ids and fine terms mapped onto the cloud."""

from __future__ import annotations

import gzip
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from samcloud.engine.ply_io import read_vertex_array
from samcloud.engine.profiles.segments import map_ids_by_nearest


def read_cloud(path: Path | str) -> np.ndarray:
    """All vertex properties of a PLY as a structured array (scalar_class required)."""
    vertex = read_vertex_array(path)
    if "scalar_class" not in (vertex.dtype.names or ()):
        raise ValueError(f"Classified PLY has no scalar_class property: {path}")
    return np.array(vertex, copy=True)


def cloud_arrays(vertex: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    names = vertex.dtype.names
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32)
    rgb = np.column_stack((vertex["red"], vertex["green"], vertex["blue"])).astype(np.uint8) \
        if all(name in names for name in ("red", "green", "blue")) else None
    return xyz, rgb, np.asarray(vertex["scalar_class"]).copy()


def _atomic_target(path: Path) -> Path:
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}.profiles_", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    return Path(name)


def write_cloud(path: Path | str, vertex: np.ndarray) -> None:
    """Write the structured vertex array (every property kept) as binary PLY, atomically."""
    from plyfile import PlyData, PlyElement

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _atomic_target(path)
    try:
        PlyData([PlyElement.describe(np.ascontiguousarray(vertex), "vertex")], text=False).write(str(temporary))
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_npz(path: Path | str) -> dict[str, np.ndarray]:
    """All arrays of an NPZ; ``.gz`` files are decompressed in memory (nothing is written next to them)."""
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            buffer = io.BytesIO(handle.read())
        with np.load(buffer, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def write_npz(path: Path | str, arrays: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _atomic_target(path)
    try:
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def per_point_scores(arrays: dict[str, np.ndarray], point_count: int) -> dict[str, np.ndarray]:
    """Only the 1-D arrays with one value per point (``fine_labels`` etc. are left out)."""
    return {name: values for name, values in arrays.items() if np.ndim(values) == 1 and len(values) == point_count}


def instance_ids_for(vertex: np.ndarray, xyz: np.ndarray, labels: np.ndarray, source: Path | str | None,
                     radius: float) -> np.ndarray | None:
    """Instance ids of the cloud: the ``instance_id`` property, else an instances_source.npz snapshot
    mapped by nearest neighbour (same class only)."""
    if source is not None and Path(source).is_file():
        snapshot = read_npz(source)
        if "xyz" in snapshot and "instance_id" in snapshot:
            return map_ids_by_nearest(snapshot["xyz"], snapshot["instance_id"], xyz, radius,
                                      snapshot.get("scalar_class"), labels)
    if "instance_id" in (vertex.dtype.names or ()):
        return np.asarray(vertex["instance_id"]).astype(np.int64)
    return None


def fine_terms_for(vertex: np.ndarray, xyz: np.ndarray, *, labels_json: Path | str | None = None,
                   source: Path | str | None = None, radius: float = 0.05) -> tuple[np.ndarray | None, list[str]]:
    """Per-point fine term index (1-based into the returned labels, 0 none).

    Product PLY: property ``fine_term`` + ``fine_labels.json``; step 6: ``fine_terms_source.npz``
    (xyz, fine_term, fine_labels) mapped by nearest neighbour.
    """
    if source is not None and Path(source).is_file():
        snapshot = read_npz(source)
        if {"xyz", "fine_term", "fine_labels"} <= set(snapshot):
            terms = map_ids_by_nearest(snapshot["xyz"], snapshot["fine_term"], xyz, radius)
            return terms, [str(value) for value in snapshot["fine_labels"].tolist()]
    if "fine_term" in (vertex.dtype.names or ()) and labels_json is not None and Path(labels_json).is_file():
        data = json.loads(Path(labels_json).read_text(encoding="utf-8"))
        return np.asarray(vertex["fine_term"]).astype(np.int64), [str(label) for label in data.get("labels", [])]
    return None, []
