# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Where a visitor of the splat starts: real capture positions with free space around them and a long free look.

Everything is in project coordinates; ``unit`` is the number of cloud units per metre (1 for a metric project).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

EYE_M = 1.6
CLEAR_M = 0.8        # nothing of the cloud closer than this around the eye
AERIAL_M = 3.0       # captured from higher above the ground than this: drone
PLACES = 8
STOREY_M = 1.8       # floors further apart than this are two storeys
_POINTS = 1_500_000


def floor_below(centres: np.ndarray, cloud: np.ndarray, unit: float = 1.0) -> np.ndarray:
    """Height of the floor under each centre: the strongest 5 cm layer below it, nearest storey first."""
    points = cloud[np.argsort(cloud[:, 0])]
    found = np.full(len(centres), np.nan)
    for i, (x, y, z) in enumerate(centres):
        a, b = np.searchsorted(points[:, 0], [x - 0.6 * unit, x + 0.6 * unit])
        q = points[a:b]
        below = q[(np.hypot(q[:, 0] - x, q[:, 1] - y) < 0.6 * unit) & (q[:, 2] < z - 0.1 * unit), 2]
        for reach in (2.6 * unit, np.inf):
            near = below[below > z - reach]
            if len(near) >= 20:
                layer = np.floor(near / (0.05 * unit)).astype(np.int64)
                values, counts = np.unique(layer, return_counts=True)
                found[i] = np.median(near[layer == values[counts.argmax()]])
                break
    known = ~np.isnan(found)
    if not known.any():
        raise ValueError("no floor found in the cloud below the capture positions")
    # median of the nearest captures: removes tables and gaps, keeps stairs and storeys
    near = cKDTree(centres[known]).query(centres, k=min(7, int(known.sum())))[1].reshape(len(centres), -1)
    return np.median(found[known][near], axis=1)


def view_score(eye: np.ndarray, yaw: float, pitch: float, cloud: np.ndarray, unit: float = 1.0) -> tuple[float, float]:
    """(score, median distance) of a 90 x 60 degree view, from a coarse depth image of the cloud."""
    forward = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    away = cloud - eye
    depth = away @ forward
    keep = depth > 0.05 * unit
    away, depth = away[keep], depth[keep]
    u, v = away @ right / depth, away @ np.cross(right, forward) / depth
    keep = (np.abs(u) < 1) & (np.abs(v) < 0.577)
    cell = np.minimum((u[keep] + 1) * 12, 23).astype(int) * 14 + ((v[keep] + 0.577) / 1.1541 * 14).astype(int)  # 1 + 0.99.. can be 2
    image = np.full(24 * 14, np.inf)
    np.minimum.at(image, cell, depth[keep])
    seen = image[np.isfinite(image)]
    if len(seen) < 30:
        return 0.0, unit
    distance, near = float(np.median(seen)), float(np.percentile(seen, 5))
    # a long look, filled by the cloud, nothing closer than 1.5 m in front
    return (len(seen) / image.size) ** 2 * distance * min(1.0, near / (1.5 * unit)), distance


def storeys(floors: np.ndarray, unit: float = 1.0) -> list[float]:
    """Heights of the distinct floors the captures stand on, lowest first; stairs in between are left out."""
    left, levels = np.sort(floors), []
    while len(left):
        # most captures within 15 cm
        counts = np.searchsorted(left, left + 0.15 * unit, "right") - np.searchsorted(left, left - 0.15 * unit)
        best = left[counts.argmax()]
        if counts.max() < max(1, 0.05 * len(floors)):
            break
        levels.append(float(np.median(left[np.abs(left - best) <= 0.15 * unit])))
        left = left[np.abs(left - best) > STOREY_M * unit]
    return sorted(levels)


def describe(centres: np.ndarray, forward: np.ndarray, cloud: np.ndarray, *, unit: float = 1.0, indoor: bool = False,
             limit: int = 300) -> dict[str, Any]:
    """``start_views``, ``floors``, ``bounds``, ``eye_height_m`` and ``ground`` of the meta file."""
    rng = np.random.default_rng(0)
    if len(cloud) > _POINTS:
        cloud = cloud[rng.choice(len(cloud), _POINTS, replace=False)]
    cloud = np.asarray(cloud, float)
    _, first, back = np.unique(np.round(centres / (0.05 * unit)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    stations, looks = centres[first], [forward[back.ravel() == i] for i in range(len(first))]
    floors = floor_below(stations, cloud, unit)
    height = stations[:, 2] - floors
    aerial = bool(np.median(height) > AERIAL_M * unit)
    eyes = stations.copy()
    if not aerial:
        eyes[:, 2] = floors + EYE_M * unit
    clear = cKDTree(cloud).query(eyes)[0]
    pool = np.flatnonzero(clear >= CLEAR_M * unit)
    if not len(pool):  # narrow everywhere: the freest places
        pool = np.argsort(-clear)[:20]
    pool = pool[np.unique(np.linspace(0, len(pool) - 1, min(limit, len(pool))).astype(int))]
    coarse, found = cloud[:: max(1, len(cloud) // 200_000)], []
    for i in pool:
        if aerial:
            heading = looks[i].mean(axis=0)
            pitch = float(np.clip(np.arcsin(np.clip(heading[2] / max(np.linalg.norm(heading), 1e-9), -1, 1)), -1.2, -0.3))
            yaws = [float(np.arctan2(heading[1], heading[0]))] if np.hypot(*heading[:2]) > 0.05 else np.arange(0, 360, 45) * np.pi / 180
        else:
            pitch, yaws = 0.0, np.arange(0, 360, 30) * np.pi / 180
        score, distance, yaw = max((*view_score(eyes[i], yaw, pitch, coarse, unit), float(yaw)) for yaw in yaws)
        look = eyes[i] + distance * np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
        found.append((score, i, look))
    found.sort(key=lambda item: -item[0])
    spacing = max(2.0 * unit, 0.12 * float(np.linalg.norm(np.ptp(stations[:, :2], axis=0))))
    chosen: list[tuple[int, np.ndarray]] = []
    for score, i, look in found:
        if chosen and (score < 0.3 * found[0][0] or len(chosen) == PLACES):
            break
        if all(np.linalg.norm(eyes[i] - eyes[j]) > spacing for j, _ in chosen):
            chosen.append((i, look))
    low, high = np.percentile(cloud, [0.2, 99.8], axis=0)
    levels = storeys(floors, unit) if indoor and not aerial else []
    return {
        "start_views": [{"position": eyes[i].round(4).tolist(), "look_at": look.round(4).tolist(),
                         "label_de": f"Standort {n}", "label_en": f"Viewpoint {n}"} for n, (i, look) in enumerate(chosen, 1)],
        "floors": [{"z": round(z, 4), "label_de": f"Ebene {n}", "label_en": f"Level {n}"} for n, z in enumerate(levels, 1)],
        "bounds": {"min": np.minimum(low, stations.min(0)).round(4).tolist(), "max": np.maximum(high, stations.max(0)).round(4).tolist()},
        "eye_height_m": round(EYE_M * unit, 4),  # in cloud units: equal to metres in a metric project
        "units_per_metre": round(unit, 6),
        "aerial": aerial,
        # floor height under every capture position [x, y, z, floor]: lets the viewer walk over terrain and stairs
        "ground": np.c_[stations, floors].round(3).tolist(),
    }
