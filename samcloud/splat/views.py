# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Where a visitor of the splat starts: real capture positions with free space around them and something to see.

The cloud finds the floor and free places. What a visitor sees is measured in the splat itself: plain walls are often
missing in the cloud, a view chosen with the cloud alone looked straight through one that filled the picture.

Everything is in project coordinates; ``unit`` is the number of cloud units per metre (1 for a metric project).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from samcloud.splat.export import SH_C0

EYE_M = 1.6
CLEAR_M = 0.8        # nothing of the cloud closer than this around the eye
CLEAR_SEEN_M = 0.5   # the same when the splat tells what stands in front
AERIAL_M = 3.0       # captured from higher above the ground than this: drone
PLACES = 8
STOREY_M = 1.8       # floors further apart than this are two storeys
_POINTS = 1_500_000
FREE_M = 1.5         # nothing in the middle of the picture closer than this
NEAR_M = 1.2         # closer things may only fill a small part of the picture
NEAR_SHARE = 0.12
CONTENT = 0.025      # difference of neighbouring 5 degree cells (colours 0..1): blank walls stay below
WORTH = 0.7          # share of the best score: rather two good places than three with a poor one
PLACES_TRIED = 120   # about half a second each
ROOM_M = 12.0        # farther away than this is outside of a flat
ENCLOSED = 0.9       # share of the look around that ends within ROOM_M: rooms have more, balconies less
_SPLATS = 1_000_000  # small ones looked at per place, the others count through them
_CELL = np.pi / 36
_AROUND, _HIGH = 72, 14  # cells of the look around: 360 x 70 degrees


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


class Around:
    """What a visitor sees of a splat in every direction, on the processor: distance and colour in cells of 5 degrees."""

    def __init__(self, splat: dict[str, np.ndarray], unit: float = 1.0) -> None:
        keep = np.flatnonzero((splat["opacity"] > 0.03) & np.isfinite(splat["xyz"]).all(1))
        size = np.maximum(np.exp(splat["log_scale"][keep].astype(np.float32)), 1e-4 * unit)
        turn = splat["rotation"][keep].astype(np.float32)
        w, x, y, z = (turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-9)).T
        axes = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
                         2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
                         2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
        self.unit, self.xyz, self.size = unit, splat["xyz"][keep].astype(np.float32), size.max(1)
        self.inverse, self.volume = (axes / size[:, :, None]).astype(np.float32), 2 * np.pi * size.prod(1)
        self.opacity = np.minimum(splat["opacity"][keep], 0.99).astype(np.float32)
        self.colour = np.clip(0.5 + SH_C0 * splat["colour"][keep, 0], 0, 1).astype(np.float32)
        around, high = (np.arange(_AROUND) + 0.5) * _CELL, (np.arange(_HIGH) - _HIGH / 2 + 0.5) * _CELL
        self.rays = np.stack([np.outer(np.cos(high), np.cos(around)), np.outer(np.cos(high), np.sin(around)),
                              np.repeat(np.sin(high)[:, None], _AROUND, 1)], -1).reshape(-1, 3).astype(np.float32)
        self.cell_size = np.repeat(_CELL**2 * np.cos(high), _AROUND)
        self.edges = np.geomspace(0.1, 60, 49) * unit
        self.middles = np.r_[self.edges[0], np.sqrt(self.edges[1:] * self.edges[:-1]), self.edges[-1]] / unit

    def __call__(self, eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(metres to where half of the light is gone, inf without a surface; colour) of every cell."""
        bins = len(self.middles)
        thick, tint = np.zeros(len(self.rays) * bins), np.zeros((3, len(self.rays) * bins))

        def add(cell: np.ndarray, distance: np.ndarray, value: np.ndarray, colour: np.ndarray) -> None:
            place = cell * bins + np.digitize(distance, self.edges)
            thick[:] += np.bincount(place, value, len(thick))
            for k in range(3):
                tint[k] += np.bincount(place, value * colour[:, k], len(thick))

        away = self.xyz - np.asarray(eye, np.float32)
        far = np.sqrt((away * away).sum(1))
        rows = np.flatnonzero((far > 0.05 * self.unit) & (np.abs(away[:, 2]) < np.sin(_HIGH / 2 * _CELL) * far + 2.5 * self.size))
        wide = self.size[rows] > 0.06 * far[rows]
        large, small = rows[wide], rows[~wide]
        step = max(1, -(-len(small) // _SPLATS))
        small = small[::step]
        # small ones: their shadow, spread over the cell they lie in
        ray = away[small] / far[small, None]
        row = np.floor(np.arcsin(np.clip(ray[:, 2], -1, 1)) / _CELL + _HIGH / 2).astype(int)
        inside = (row >= 0) & (row < _HIGH)
        small, ray, row = small[inside], ray[inside], row[inside]
        cell = row * _AROUND + np.minimum((np.arctan2(ray[:, 1], ray[:, 0]) % (2 * np.pi) / _CELL).astype(int), _AROUND - 1)
        shadow = self.volume[small] * np.linalg.norm(np.einsum("nij,nj->ni", self.inverse[small], ray), axis=1)
        add(cell, far[small], step * self.opacity[small] * shadow / (self.cell_size[cell] * far[small] ** 2), self.colour[small])
        # large ones: exactly along the middle of every cell
        for part in np.array_split(large, len(large) // 2_000 + 1):
            start = -np.einsum("nij,nj->ni", self.inverse[part], away[part])
            along = (self.inverse[part].reshape(-1, 3) @ self.rays.T).reshape(len(part), 3, len(self.rays))
            length, meet = (along * along).sum(1), -(along * start[:, :, None]).sum(1)
            distance = meet / length
            beside = np.maximum((start * start).sum(1)[:, None] - meet * distance, 0)
            i, cell = np.nonzero((beside < 9) & (distance > 0.05 * self.unit))
            add(cell, distance[i, cell], -np.log(1 - self.opacity[part][i] * np.exp(-0.5 * beside[i, cell])), self.colour[part][i])
        thick, tint = thick.reshape(-1, bins), tint.reshape(3, -1, bins) / np.maximum(thick.ravel(), 1e-12).reshape(-1, bins)
        left = np.exp(-np.cumsum(thick, 1))
        share = np.c_[np.ones(len(left)), left[:, :-1]] - left
        solid = left[:, -1] < 0.5
        distance = np.where(solid, self.middles[(left < 0.5).argmax(1)], np.inf)
        shape = (_HIGH, _AROUND)
        return distance.reshape(shape), np.moveaxis((tint * share).sum(2).reshape(3, *shape), 0, 2)


def best_look(distance: np.ndarray, colour: np.ndarray, indoor: bool = False) -> tuple[float, bool, float, float]:
    """(score, worth showing, yaw, metres of free sight) of the best 90 x 60 degree view of an :class:`Around` picture.

    ``indoor``: what lies behind the windows does not count, a flat shall start with its rooms."""
    found = []
    for first in range(0, _AROUND, 3):
        columns = (first + np.arange(18)) % _AROUND
        metres, picture = np.minimum(distance[1:-1, columns], 1000.0), colour[1:-1, columns]  # open sky: no surface
        middle = metres[3:9, 6:12]
        ahead = float(min(np.median(middle), 30.0))
        near = float((metres < NEAR_M).mean())
        depths = float(np.log(np.clip(metres, 0.3, ROOM_M if indoor else 30.0)).std())
        counts = metres < ROOM_M if indoor else np.ones_like(metres, bool)
        down = np.abs(np.diff(picture, axis=0)).mean(2) * (counts[1:] & counts[:-1])
        across = np.abs(np.diff(picture, axis=1)).mean(2) * (counts[:, 1:] & counts[:, :-1])
        content = float(down.mean() + across.mean()) / 2
        score = content * np.log1p(min(ahead, ROOM_M)) * (0.5 + min(depths, 1.0)) * (1 - near) * counts.mean() ** 3
        good = float(np.percentile(middle, 10)) >= FREE_M and near <= NEAR_SHARE and content >= CONTENT
        found.append((good, float(score), (first + 9) * _CELL, ahead))
    good, score, yaw, ahead = max(found)
    return score, good, yaw, ahead


def sees(distance: np.ndarray, eye: np.ndarray, places: np.ndarray, unit: float = 1.0) -> np.ndarray:
    """Which ``places`` are in free sight of ``eye``, from the distances of its :class:`Around` picture."""
    away = (places - eye) / unit
    far = np.maximum(np.linalg.norm(away, axis=1), 1e-9)
    row = np.floor(np.arcsin(np.clip(away[:, 2] / far, -1, 1)) / _CELL + _HIGH / 2).astype(int)
    column = (np.arctan2(away[:, 1], away[:, 0]) % (2 * np.pi) / _CELL).astype(int) % _AROUND
    inside = (row >= 0) & (row < _HIGH)
    return (far < 0.5) | (inside & (distance[np.clip(row, 0, _HIGH - 1), column] > 0.95 * far))


def choose(eyes: np.ndarray, distances: np.ndarray, scores: np.ndarray, good: np.ndarray, spacing: float, unit: float = 1.0,
           indoor: bool = False) -> list[int]:
    """The places to start from, best first: one view of every area, then the best others.

    Indoors the first one stands in a room, where the most of it is in free sight; balconies follow after the rooms."""
    if not good.any():
        return [int(np.argmax(scores))]
    seen = np.array([sees(distance, eye, eyes, unit) for distance, eye in zip(distances, eyes)])
    seen |= seen.T
    worth = good & (scores >= WORTH * scores[good].max())
    first, order = int(np.argmax(np.where(good, scores, -1))), np.argsort(-scores, kind="stable")
    if indoor:
        enclosed = (distances < ROOM_M).mean((1, 2)) >= ENCLOSED
        order, inside = np.lexsort((-scores, ~enclosed)), good & enclosed
        if inside.any():
            level = distances[:, _HIGH // 2 - 2:_HIGH // 2 + 2]
            area = np.where(level < ROOM_M, level, 0.0) ** 2
            inside &= scores >= WORTH * scores[inside].max()
            first = int(np.argmax(np.where(inside, area.mean((1, 2)), -1)))
    chosen = [first]
    for wanted, new_area in ((good, True), (worth, False)):
        for i in order:
            if len(chosen) < PLACES and wanted[i] and not (new_area and seen[i, chosen].any()) and (
                    np.linalg.norm(eyes[chosen] - eyes[i], axis=1) > spacing).all():
                chosen.append(int(i))
    return chosen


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
             limit: int = 300, splat: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """``start_views``, ``floors``, ``bounds``, ``eye_height_m`` and ``ground`` of the meta file.

    ``splat`` (see export.load) is what the visitor will see; from the air the cloud is enough."""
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
    pool = np.flatnonzero(clear >= (CLEAR_M if splat is None or aerial else CLEAR_SEEN_M) * unit)
    if not len(pool):  # narrow everywhere: the freest places
        pool = np.argsort(-clear)[:20]
    around = Around(splat, unit) if splat is not None and not aerial else None
    limit = min(limit, PLACES_TRIED) if around else limit
    pool = pool[np.unique(np.linspace(0, len(pool) - 1, min(limit, len(pool))).astype(int))]
    coarse, found, pictures = cloud[:: max(1, len(cloud) // 200_000)], [], []
    for i in pool:
        if around:
            distance, colour = around(eyes[i])
            score, good, yaw, ahead = best_look(distance, colour, indoor)
            found.append((score, i, eyes[i] + ahead * unit * np.array([np.cos(yaw), np.sin(yaw), 0.0]), good))
            pictures.append(distance)
            continue
        if aerial:
            heading = looks[i].mean(axis=0)
            pitch = float(np.clip(np.arcsin(np.clip(heading[2] / max(np.linalg.norm(heading), 1e-9), -1, 1)), -1.2, -0.3))
            yaws = [float(np.arctan2(heading[1], heading[0]))] if np.hypot(*heading[:2]) > 0.05 else np.arange(0, 360, 45) * np.pi / 180
        else:
            pitch, yaws = 0.0, np.arange(0, 360, 30) * np.pi / 180
        score, distance, yaw = max((*view_score(eyes[i], yaw, pitch, coarse, unit), float(yaw)) for yaw in yaws)
        look = eyes[i] + distance * np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
        found.append((score, i, look))
    spacing = max(2.0 * unit, 0.12 * float(np.linalg.norm(np.ptp(stations[:, :2], axis=0))))
    chosen: list[tuple[int, np.ndarray]] = []
    if around:
        order = choose(eyes[pool], np.array(pictures), np.array([item[0] for item in found]), np.array([item[3] for item in found]),
                       spacing, unit, indoor)
        chosen, found = [found[k][1:3] for k in order], []
    found.sort(key=lambda item: -item[0])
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
