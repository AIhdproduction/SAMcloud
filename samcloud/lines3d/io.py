# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Output contract of the 3D line mapping.

``<project>/lines3d/lines3d.npz`` (float64 / int64 arrays, N lines). With an explicit output folder (CLI ``--out``)
the same files are written directly into that folder.

* ``endpoints`` (N, 2, 3): end points in the coordinates of the project's classified cloud as the DXF/IFC
  exporters read it (LAS export frame, see ``lines3d.json`` -> ``frame``)
* ``direction`` (N, 3): unit vector from end point 0 to end point 1
* ``length_m`` (N,): length in metres
* ``n_views`` (N,): distinct images with a supporting 2D segment
* ``reproj_px`` (N,): median reprojection error of the supporting segments (px)
* ``cloud_dist_m`` (N,): median distance of the line to the classified cloud in metres (nan = unknown)
* ``class_a``, ``class_b`` (N,): SAMcloud scalar class ids (``lines3d.json`` "class_id_space": "samcloud_id";
  0 = unknown, i = i-th name of the project's class list; not Cyclone codes) of the two dominant classes within
  15 cm (-1 = none)
* ``class_share_b`` (N,): share of ``class_b`` among the classified points within 15 cm
* ``kind`` (N,): boundary kind of the line from the class-aware filter (``boundaries.KIND_*``; -1 = unknown);
  ``kind_share`` (N,): share of the line's observations that back that kind, in [0, 1].  Both are optional
  extras, written only when ``boundaries.enabled``; old files load with ``kind = -1`` / ``kind_share = 0``.
* extra: ``endpoints_colmap`` (N, 2, 3) the same end points in the dense COLMAP frame; ``n_expected`` (N,) views
  that should see the line (in front, inside, not hidden); ``n_views / n_expected`` is a confidence measure

``<project>/lines3d/lines3d.json``: version, ``frame_kind`` (``"lv95"`` = georeferenced LV95 cloud coordinates,
``"cloud_file"`` = cloud file coordinates of a non-georeferenced project, or another explicit CRS key), ``frame``
(details of the transform), detector, configuration, counts, timings, licence summary.
``<project>/lines3d/lines3d.ply``: optional line set for viewing (vertices + edges).
``<project>/lines3d/lines3d_observations.npz``: supporting 2D segments per line (optional, for photo checks).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1
NPZ_NAME = "lines3d.npz"
JSON_NAME = "lines3d.json"
PLY_NAME = "lines3d.ply"
OBS_NAME = "lines3d_observations.npz"

FLOAT_KEYS = (
    "endpoints",
    "direction",
    "length_m",
    "reproj_px",
    "cloud_dist_m",
    "class_share_b",
    "endpoints_colmap",
    "kind_share",
)
INT_KEYS = ("n_views", "class_a", "class_b", "n_expected", "kind")
REQUIRED_KEYS = (
    "endpoints",
    "direction",
    "length_m",
    "n_views",
    "reproj_px",
    "cloud_dist_m",
    "class_a",
    "class_b",
    "class_share_b",
)


def output_dir(project_dir: Path | str) -> Path:
    return Path(project_dir) / "lines3d"


def empty_arrays() -> dict[str, np.ndarray]:
    return {
        "endpoints": np.zeros((0, 2, 3)),
        "direction": np.zeros((0, 3)),
        "length_m": np.zeros(0),
        "n_views": np.zeros(0, np.int64),
        "reproj_px": np.zeros(0),
        "cloud_dist_m": np.zeros(0),
        "class_a": np.zeros(0, np.int64),
        "class_b": np.zeros(0, np.int64),
        "class_share_b": np.zeros(0),
        "endpoints_colmap": np.zeros((0, 2, 3)),
        "n_expected": np.zeros(0, np.int64),
    }


def validate_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Arrays cast to the contract dtypes; raises when keys or shapes do not match."""
    missing = [key for key in REQUIRED_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"lines3d arrays miss {missing}")
    n = len(arrays["endpoints"])
    out: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        if key in INT_KEYS:
            out[key] = np.asarray(value, dtype=np.int64)
        else:
            out[key] = np.asarray(value, dtype=np.float64)
    shapes = {
        "endpoints": (n, 2, 3),
        "direction": (n, 3),
        "endpoints_colmap": (n, 2, 3),
    }
    for key in out:
        expected = shapes.get(key, (n,))
        if out[key].shape != expected:
            raise ValueError(
                f"lines3d array {key} has shape {out[key].shape}, expected {expected}"
            )
    return out


def _atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_lines3d(
    out_dir: Path | str,
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    *,
    write_ply: bool = True,
) -> dict[str, Path]:
    """Write ``lines3d.npz``, ``lines3d.json`` and (optionally) ``lines3d.ply`` into ``out_dir``."""
    out = Path(out_dir)
    data = validate_arrays(arrays)

    def write_npz(path: Path) -> None:
        with path.open("wb") as handle:
            np.savez_compressed(handle, **data)

    _atomic(out / NPZ_NAME, write_npz)
    meta = {"version": FORMAT_VERSION, **metadata, "count": int(len(data["endpoints"]))}
    _atomic(
        out / JSON_NAME,
        lambda path: path.write_text(
            json.dumps(meta, indent=2, default=_json_default), encoding="utf-8"
        ),
    )
    written = {"npz": out / NPZ_NAME, "json": out / JSON_NAME}
    if write_ply:
        _atomic(
            out / PLY_NAME,
            lambda path: write_lines_ply(path, data["endpoints"], data["n_views"]),
        )
        written["ply"] = out / PLY_NAME
    return written


def save_observations(out_dir: Path | str, lines: Any, image_names: list[str]) -> Path:
    """``lines3d_observations.npz``: the supporting 2D segments of every line (``line`` index, ``view`` index into
    ``image_names``, ``segment`` (O, 2, 2) end points in undistorted pixels) for photo checks."""
    target = Path(out_dir) / OBS_NAME
    obs = getattr(lines, "obs", None)
    line = np.asarray(obs.track if obs is not None else np.zeros(0), dtype=np.int64)
    view = np.asarray(obs.view if obs is not None else np.zeros(0), dtype=np.int64)
    segment = np.asarray(
        obs.pts if obs is not None else np.zeros((0, 2, 2)), dtype=np.float64
    )

    def write(path: Path) -> None:
        with path.open("wb") as handle:
            np.savez_compressed(
                handle,
                line=line,
                view=view,
                segment=segment,
                image_names=np.asarray(image_names, dtype=str),
            )

    _atomic(target, write)
    return target


def write_lines_ply(path: Path, endpoints: np.ndarray, n_views: np.ndarray) -> None:
    """ASCII PLY with two vertices per line and one edge (``n_views`` as edge property)."""
    endpoints = np.asarray(endpoints, dtype=np.float64).reshape(-1, 2, 3)
    n = len(endpoints)
    with Path(path).open("w", encoding="ascii", newline="\n") as handle:
        handle.write("ply\nformat ascii 1.0\ncomment SAMcloud 3D lines\n")
        handle.write(
            f"element vertex {2 * n}\nproperty double x\nproperty double y\nproperty double z\n"
        )
        handle.write(
            f"element edge {n}\nproperty int vertex1\nproperty int vertex2\nproperty int n_views\nend_header\n"
        )
        for point in endpoints.reshape(-1, 3):
            handle.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
        for i in range(n):
            handle.write(f"{2 * i} {2 * i + 1} {int(n_views[i])}\n")


def load_lines3d(
    project_dir: Path | str, *, out_dir: Path | str | None = None
) -> dict[str, Any] | None:
    """The arrays of ``<project>/lines3d/lines3d.npz`` plus ``meta`` (the json), or None when there are none."""
    folder = Path(out_dir) if out_dir is not None else output_dir(project_dir)
    npz = folder / NPZ_NAME
    if not npz.is_file():
        return None
    with np.load(npz, allow_pickle=False) as data:
        result: dict[str, Any] = {key: data[key] for key in data.files}
    count = len(result["endpoints"]) if "endpoints" in result else 0
    if "kind" not in result:
        result["kind"] = np.full(count, -1, dtype=np.int64)
    if "kind_share" not in result:
        result["kind_share"] = np.zeros(count, dtype=np.float64)
    meta_path = folder / JSON_NAME
    try:
        result["meta"] = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {}
        )
    except (OSError, ValueError):
        result["meta"] = {}
    return result


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")
