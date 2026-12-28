# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whether a point cloud file was written to its end."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from samcloud.engine.ply_io import _PLY_TYPES


@lru_cache(maxsize=256)
def _whole(path: Path, _modified_ns: int, size: int) -> bool:
    """Whether a PLY or LAS file holds every point its header names (an interrupted export does not)."""
    with path.open("rb") as file:
        if path.suffix == ".las":
            header = file.read(255)
            if len(header) < 227 or header[:4] != b"LASF":
                return False
            count = int.from_bytes(header[247:255] if header[25] >= 4 else header[107:111], "little")
            start, length = int.from_bytes(header[96:100], "little"), int.from_bytes(header[105:107], "little")
            return count > 0 and size >= start + count * length
        if file.readline().strip() != b"ply":
            return False
        count = length = 0
        element = ""
        for line in iter(file.readline, b""):
            words = line.decode("ascii", errors="replace").split()
            if words[:1] == ["end_header"]:
                return count > 0 and size >= file.tell() + count * length
            if words[:1] == ["element"]:
                element = words[1]
                count = int(words[2]) if element == "vertex" else count
            elif words[:1] == ["property"] and element == "vertex":
                length += int(_PLY_TYPES[words[1]][1:])
    return False


def complete(path: Path) -> bool:
    try:
        stat = path.stat()
        return _whole(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, KeyError, IndexError):
        return False
