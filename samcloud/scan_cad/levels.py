# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Storey names of a scan and storeys too small for the area threshold, both from the scanner stations."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.dxf.las_source import Frame
from samcloud.scan_cad.project import stations

STOREY_NAME = re.compile(r"(?<![A-Za-z0-9])(\d{1,2}\.?\s?(?:UG|OG)|(?:UG|OG)\d{1,2}|UG|OG|EG|DG|KG|ZG)(?![A-Za-z0-9])", re.IGNORECASE)
SCANNER_HEIGHT_M = (0.8, 2.3)  # tripod range; outside it a station stands on another storey, a landing or a table
SEARCH_M = 0.35  # a floor missed by the area threshold lies this close to scanner height below its stations
MIN_STOREY_M = 2.0


def storey_token(station_name: str) -> str | None:
    """``05_1OG 096`` -> ``1OG``; the ordering prefix and the running number are no part of the storey name."""
    match = STOREY_NAME.search(re.sub(r"^\d+[_-]+", "", str(station_name)).replace("_", " "))
    return re.sub(r"[\s.]", "", match.group(1)).upper() if match else None


def complete_levels(
    levels: list[dict[str, Any]], scans: list[dict[str, Any]], xyz: np.ndarray, classes: np.ndarray, *,
    terrain_z: float | None = None, max_floor_to_ceiling: float = 6.0,
) -> list[dict[str, Any]]:
    """Name the detected storeys and add the ones only the stations show.

    ``scans``: ``name`` and ``position`` (local plan frame) of the indoor stations. Names: station names, else the terrain
    height (UG / EG / OG), else the neutral numbers of the detector."""
    floors = [float(level["floor_z"]) for level in levels]
    named = [(storey_token(item["name"]), float(item["position"][2])) for item in scans]

    def below(z: float) -> int | None:
        hits = [i for i, floor in enumerate(floors) if SCANNER_HEIGHT_M[0] <= z - floor <= SCANNER_HEIGHT_M[1]]
        return min(hits, key=lambda i: z - floors[i]) if hits else None

    offsets = [z - floors[i] for _, z in named if (i := below(z)) is not None]
    result = [dict(level) for level in levels]
    if offsets:
        height = float(np.median(offsets))
        missing: dict[str, list[float]] = {}
        for token, z in named:
            if token and below(z) is None:
                missing.setdefault(token, []).append(z - height)
        seen = {token for token, z in named if token and below(z) is not None}
        for token, values in missing.items():
            if token in seen:
                continue  # a few stations of a known storey on a landing or a ramp
            free = [value for value in values if all(abs(value - floor) >= MIN_STOREY_M for floor in floors)]
            if not free:
                continue
            surface = np.isin(classes, (102, 1, 105))
            # one of its stations may stand on a landing: the storey keeps the rhythm of the others, else it is the highest
            rhythm = float(np.median(np.diff(sorted(floors)))) if len(floors) >= 3 else None
            expected = max(free) if rhythm is None else min(
                free, key=lambda value: min(abs(abs(value - floor) - rhythm) for floor in floors))
            hits = xyz[surface & (np.abs(xyz[:, 2] - expected) <= SEARCH_M), 2]
            floor = expected
            if len(hits):
                counts, edges = np.histogram(hits, bins=np.arange(expected - SEARCH_M, expected + SEARCH_M + 0.02, 0.02))
                mode = float(edges[int(np.argmax(counts))] + 0.01)
                floor = float(np.median(hits[np.abs(hits - mode) <= 0.02]))
            above = xyz[(classes == 101) & (xyz[:, 2] > floor + MIN_STOREY_M) & (xyz[:, 2] < floor + max_floor_to_ceiling), 2]
            ceiling = None
            if len(above):
                counts, edges = np.histogram(above, bins=np.arange(floor + MIN_STOREY_M, floor + max_floor_to_ceiling + 0.05, 0.05))
                ceiling = float(edges[int(np.argmax(counts))] + 0.025)
            result.append({"id": "", "name": "", "floor_z": floor, "ceiling_z": ceiling, "checked": True, "source": "stations"})
            floors.append(floor)
    order = np.argsort(floors)
    result, floors = [result[i] for i in order], [floors[i] for i in order]

    votes: list[Counter[str]] = [Counter() for _ in result]
    for token, z in named:
        index = below(z)
        if token and index is not None:
            votes[index][token] += 1
    names = [vote.most_common(1)[0][0] if vote else None for vote in votes]
    names = [name if name and names.count(name) == 1 else None for name in names]  # one name for two floors names neither
    if not any(names) and terrain_z is not None and floors:
        ground = int(np.argmin([abs(floor - terrain_z) for floor in floors]))
        names = ["EG" if i == ground else f"UG{ground - i}" if i < ground else f"{i - ground}OG" for i in range(len(floors))]
    for index, level in enumerate(result):
        level["id"], level["name"] = f"level_{index + 1}", names[index] or str(index + 1)
    return result


def detect_scan_levels(project: Path, state: Any, xyz: np.ndarray, classes: np.ndarray, *, progress: Any = None, cancel: Any = None) -> list[dict[str, Any]]:
    """Storeys of the scan preview (its voxel gives the floor area of a peak), completed and named from the stations."""
    from samcloud.dxf.config import load_dxf_config
    from samcloud.dxf.jobs import _detect_state_levels

    settings = load_dxf_config().levels
    with np.load(Path(project) / "products" / "dxf" / "preview.npz") as data:
        voxel, origin = float(data["voxel_size"]), np.asarray(data["origin"], dtype=np.float64)
    if settings.min_floor_area_m2 > 0:
        count = max(1, int(settings.min_floor_area_m2 / voxel**2))
        settings = replace(settings, min_point_count=count, min_prominence=count / 2.0)
    detected = _detect_state_levels(state, xyz, classes, config=settings, progress=progress, cancel=cancel)
    frame = Frame(origin, float(state.scale.get("factor", 1.0)), np.asarray((state.alignment or {}).get("rotation", np.eye(3))))
    indoor = [{"name": item.get("name") or "", "position": frame.to_local(np.asarray([item["scanner_position"]], dtype=np.float64))[0]}
              for item in stations(project) if item.get("scene") != "outdoor" and item.get("scanner_position")]
    local = np.asarray(xyz, dtype=np.float64) @ frame.rotation.T
    return complete_levels(detected, indoor, local, classes, terrain_z=terrain_height(local, classes), max_floor_to_ceiling=settings.max_floor_to_ceiling)


def terrain_height(xyz: np.ndarray, classes: np.ndarray) -> float | None:
    """Median height of the outdoor ground, None with fewer than 100 points of it."""
    ground = np.isin(classes, (2, 11, 73))
    return float(np.median(xyz[ground, 2])) if int(ground.sum()) >= 100 else None


def wall_yaw(walls_xy: np.ndarray) -> float:
    """Rotation (radians) that brings most walls onto the axes: the angle with the sharpest x / y histograms.

    A long building needs hundredths of a degree (0.02 degrees = 2 cm over 60 m), so the search refines to 0.002 degrees."""
    if len(walls_xy) < 100:
        return 0.0
    points = walls_xy - walls_xy.mean(axis=0)
    if len(points) > 300_000:
        points = points[np.random.default_rng(0).choice(len(points), 300_000, replace=False)]

    def sharpness(angle: float, cell: float) -> float:
        cos, sin = np.cos(angle), np.sin(angle)
        total = 0.0
        for values in (points[:, 0] * cos - points[:, 1] * sin, points[:, 0] * sin + points[:, 1] * cos):
            cells = np.floor((values - values.min()) / cell).astype(np.int64)
            total += float((np.bincount(cells).astype(np.float64) ** 2).sum()) * cell
        return total

    best, reach = np.radians(22.5), np.radians(45.0)
    for step, cell in ((0.5, 0.20), (0.05, 0.05), (0.01, 0.02), (0.002, 0.01)):
        angles = np.arange(best - reach, best + reach + 1e-12, np.radians(step))
        best, reach = float(angles[int(np.argmax([sharpness(a, cell) for a in angles]))]), np.radians(2.0 * step)
    return float((best + np.pi / 4) % (np.pi / 2) - np.pi / 4)
