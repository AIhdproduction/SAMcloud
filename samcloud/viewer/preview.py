# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Create compact browser previews from COLMAP point cloud products."""

from __future__ import annotations

import json
import math
import struct
from samcloud.classification.profiles import NEVER_CLASSIFIED_ID
from pathlib import Path

import numpy as np

from samcloud.core.sparse_model import sparse_points_path


PREVIEW_MAGIC = b"SAMV"
PREVIEW_VERSION = 1
PREVIEW_RECORD = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("class_id", "u1"),
    ],
    align=False,
)


def ensure_preview(project_directory: Path, kind: str, *, max_points: int = 300_000) -> tuple[Path, int]:
    """Return a cached compact point preview for ``kind`` (``sparse`` or ``dense``)."""
    if kind not in {"sparse", "dense"}:
        raise ValueError("Unsupported point cloud kind")
    source = _source_path(project_directory, kind)
    if source is None:
        raise FileNotFoundError(f"No {kind} point cloud is available yet")
    output = project_directory / "products" / "viewer" / f"{kind}_preview.bin"
    metadata_path = output.with_suffix(".json")
    signature = {
        "source": str(source),
        "size": source.stat().st_size,
        "mtime_ns": source.stat().st_mtime_ns,
        "max_points": max_points,
    }
    if kind == "sparse":
        from samcloud.viewer.sparse_filter import FILTER_VERSION, sparse_cleaning_settings

        signature["sparse_filter"] = {"version": FILTER_VERSION, **sparse_cleaning_settings()}
    if output.exists() and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("signature") == signature:
                return output, int(metadata["point_count"])
        except (OSError, ValueError, TypeError):
            pass

    output.parent.mkdir(parents=True, exist_ok=True)
    if kind == "sparse":
        point_count = _write_sparse_preview(source, output, max_points)
    else:
        point_count = _write_ply_preview(source, output, max_points)
    metadata_path.write_text(
        json.dumps({"signature": signature, "point_count": point_count}, indent=2),
        encoding="utf-8",
    )
    return output, point_count


def _clipped_classified(project_directory: Path) -> Path | None:
    """Boundary-clipped classified cloud of an outdoor project, or ``None`` when clipping does not apply."""
    try:
        from samcloud.drone.export import ensure_clipped_classified_ply

        return ensure_clipped_classified_ply(project_directory)
    except Exception:  # never block the viewer
        return None


def _source_path(project_directory: Path, kind: str) -> Path | None:
    products = project_directory / "products"
    if kind == "sparse":
        return sparse_points_path(products / "sparse")
    else:
        clipped = _clipped_classified(project_directory)
        if clipped is not None:  # outdoor/drone: boundary-clipped copy; the raw classified.ply stays untouched
            return clipped
        candidates = (
            products / "classified" / "classified.ply",
            products / "dense" / "fused.ply",
        )
    return next((path for path in candidates if path.exists() and path.stat().st_size > 0), None)


def _write_header(file, point_count: int) -> None:
    file.write(PREVIEW_MAGIC)
    # Keep the payload aligned to a 16-byte record boundary.
    file.write(struct.pack("<III", PREVIEW_VERSION, point_count, 0))


def _write_sparse_preview(source: Path, output: Path, max_points: int) -> int:
    from samcloud.viewer.sparse_filter import load_clean_sparse_points

    xyz, rgb = load_clean_sparse_points(source)
    step = max(1, math.ceil(len(xyz) / max_points))
    records = np.zeros(len(xyz[::step]), dtype=PREVIEW_RECORD)
    records["x"], records["y"], records["z"] = xyz[::step, 0], xyz[::step, 1], xyz[::step, 2]
    records["red"], records["green"], records["blue"] = rgb[::step, 0], rgb[::step, 1], rgb[::step, 2]
    with output.open("wb") as output_file:
        _write_header(output_file, len(records))
        output_file.write(records.tobytes())
    return len(records)


def _read_ply_header(source: Path) -> tuple[int, int, np.dtype, dict[str, int]]:
    with source.open("rb") as file:
        header = bytearray()
        while b"end_header" not in header:
            line = file.readline()
            if not line:
                raise ValueError("PLY header is incomplete")
            header.extend(line)
        header_text = header.decode("ascii")
    lines = [line.strip().split() for line in header_text.splitlines()]
    if len(lines) < 3 or lines[0] != ["ply"] or lines[1][:2] != ["format", "binary_little_endian"]:
        raise ValueError("Only binary little-endian PLY files are supported")
    vertex_count = 0
    properties: list[tuple[str, str]] = []
    in_vertex = False
    for parts in lines:
        if parts[:2] == ["element", "vertex"]:
            vertex_count = int(parts[2])
            in_vertex = True
        elif parts[:2] == ["element"]:
            in_vertex = False
        elif in_vertex and parts[:1] == ["property"] and len(parts) == 3:
            properties.append((parts[1], parts[2]))
    type_map = {
        "float": "<f4", "float32": "<f4", "uchar": "u1", "uint8": "u1",
        "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
    }
    if not vertex_count or not properties or any(kind not in type_map for kind, _ in properties):
        raise ValueError("PLY does not contain a supported vertex element")
    dtype = np.dtype([(name, type_map[kind]) for kind, name in properties], align=False)
    offsets = {name: index for index, (_, name) in enumerate(properties)}
    return vertex_count, len(properties), dtype, offsets


def _write_ply_preview(source: Path, output: Path, max_points: int) -> int:
    total, _property_count, dtype, offsets = _read_ply_header(source)
    required = {"x", "y", "z"}
    if not required.issubset(offsets):
        raise ValueError("PLY is missing point coordinates")
    step = max(1, math.ceil(total / max_points))
    selected = math.ceil(total / step)
    header_size = _ply_header_size(source)
    with source.open("rb") as source_file, output.open("wb") as output_file:
        source_file.seek(header_size)
        _write_header(output_file, selected)
        written = 0
        while written < total:
            chunk = np.fromfile(source_file, dtype=dtype, count=min(250_000, total - written))
            if not len(chunk):
                break
            indices = np.flatnonzero((np.arange(len(chunk), dtype=np.int64) + written) % step == 0)
            for point in chunk[indices]:
                red = int(point["red"]) if "red" in offsets else 200
                green = int(point["green"]) if "green" in offsets else 200
                blue = int(point["blue"]) if "blue" in offsets else 200
                class_id = int(point["scalar_class"]) if "scalar_class" in offsets else 0
                if class_id == NEVER_CLASSIFIED_ID:
                    class_id = 0
                output_file.write(
                    struct.pack(
                        "<fffBBBB",
                        float(point["x"]), float(point["y"]), float(point["z"]),
                        red, green, blue, class_id,
                    )
                )
            written += len(chunk)
    return selected


def _ply_header_size(source: Path) -> int:
    with source.open("rb") as file:
        size = 0
        while True:
            line = file.readline()
            if not line:
                raise ValueError("PLY header is incomplete")
            size += len(line)
            if line.strip() == b"end_header":
                return size
