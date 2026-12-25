# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Files for the browser: the trained PLY with its 3D filter baked in, colour with SH degree 1, as ``.spz``.

The web renderer rounds a splat to 16 bytes anyway (8 bit colour, opacity and scale), so ``.spz`` (28 bytes before
gzip instead of 92) looks the same. Format: https://github.com/nianticlabs/spz, version 2.
"""

from __future__ import annotations

import gzip
import os
import struct
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
FRACTION_BITS = 12
SH_DEGREE = 1


def read_splats(path: Path) -> tuple[list[bytes], np.ndarray]:
    """(header lines, read-only vertex memmap) of a binary float splat PLY."""
    header: list[bytes] = []
    with Path(path).open("rb") as file:
        while not header or header[-1].strip() != b"end_header":
            header.append(file.readline(4096))
            if not header[-1] or len(header) > 500:
                raise ValueError(f"{path} has no complete PLY header")
        offset = file.tell()
    fields = [line.split()[1:] for line in header if line.startswith(b"property")]
    if b"format binary_little_endian 1.0" not in (line.strip() for line in header) or any(kind != b"float" for kind, _ in fields):
        raise ValueError(f"{path} is not a binary float splat PLY")
    count = next(int(line.split()[2]) for line in header if line.startswith(b"element vertex"))
    dtype = np.dtype([(name.decode(), "<f4") for _, name in fields])
    if Path(path).stat().st_size < offset + count * dtype.itemsize:
        raise ValueError(f"{path} is incomplete")
    return header, np.memmap(path, dtype, "r", offset, (count,)) if count else np.empty(0, dtype)


def bake_filter(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(log scales, opacity) with the trainer's 3D smoothing filter (Mip-Splatting), which web renderers do not know."""
    log_scales = np.stack([data[f"scale_{k}"] for k in range(3)], 1).astype(np.float64)
    opacity = 1 / (1 + np.exp(-data["opacity"].astype(np.float64)))
    if "filter_3D" in data.dtype.names:
        variance = np.exp(2 * log_scales)
        grown = variance + data["filter_3D"].astype(np.float64)[:, None] ** 2
        opacity *= np.sqrt(np.prod(variance / grown, 1))
        log_scales = 0.5 * np.log(grown)
    return log_scales, opacity


def _byte(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _curve(xyz: np.ndarray) -> np.ndarray:
    """Order along a Morton curve: neighbours share bytes, the gzip gets smaller."""
    low, high = np.percentile(xyz, [0.1, 99.9], axis=0)
    cell = np.clip((xyz - low) / np.maximum(high - low, 1e-6) * 1023, 0, 1023).astype(np.uint64)
    for shift, mask in ((16, 0x030000FF), (8, 0x0300F00F), (4, 0x030C30C3), (2, 0x09249249)):
        cell = (cell | (cell << np.uint64(shift))) & np.uint64(mask)
    return np.argsort(cell[:, 0] | (cell[:, 1] << np.uint64(1)) | (cell[:, 2] << np.uint64(2)), kind="stable")


def write_spz(source: Path, target: Path) -> dict:
    """Convert a trained PLY; returns ``{"bytes", "splats", "sh_degree"}``. Written atomically."""
    _, data = read_splats(source)
    if not len(data):
        raise ValueError(f"{source} holds no splats")
    xyz = np.stack([data[k] for k in "xyz"], 1).astype(np.float64)
    limit = (1 << 23) / (1 << FRACTION_BITS)
    keep = np.isfinite(xyz).all(1) & (np.abs(xyz) < limit).all(1)
    order = _curve(np.where(keep[:, None], xyz, 0))
    order = order[keep[order]]
    rest = sum(name.startswith("f_rest_") for name in data.dtype.names) // 3
    names = [f"f_rest_{channel * rest + k}" for k in range(3) for channel in range(3)] if rest else []
    planes: list[list[bytes]] = [[] for _ in range(6)]
    for part in np.array_split(order, len(order) // 1_000_000 + 1):
        rows = np.array(data[part])
        fixed = np.rint(xyz[part] * (1 << FRACTION_BITS)).astype("<i4")
        planes[0].append(fixed.view(np.uint8).reshape(-1, 3, 4)[:, :, :3].tobytes())
        log_scales, opacity = bake_filter(rows)
        planes[1].append(_byte(opacity * 255).tobytes())
        colour = np.stack([rows[f"f_dc_{k}"] for k in range(3)], 1)
        planes[2].append(_byte((colour * 0.15 + 0.5) * 255).tobytes())
        planes[3].append(_byte((log_scales + 10) * 16).tobytes())
        quat = np.stack([rows[f"rot_{k}"] for k in range(4)], 1).astype(np.float64)
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
        quat *= np.where(quat[:, :1] < 0, -1, 1)
        planes[4].append(_byte((quat[:, 1:] + 1) * 127.5).tobytes())
        if names:
            # rounded to 5 bits, which gzip packs well
            sh = np.rint(np.stack([rows[name] for name in names], 1) * 16) * 8 + 128
            planes[5].append(_byte(sh).tobytes())
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0) as file:
        file.write(struct.pack("<IIIBBBB", 0x5053474E, 2, len(order), SH_DEGREE if names else 0, FRACTION_BITS, 0, 0))
        for plane in planes:
            for chunk in plane:
                file.write(chunk)
    os.replace(temporary, target)
    return {"bytes": target.stat().st_size, "splats": len(order), "sh_degree": SH_DEGREE if names else 0}
