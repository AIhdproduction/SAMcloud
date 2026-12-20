# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Spread the photo views of an element over the directions and distances it was seen from.

The photo tools rank the views of an element by how large and central it appears.  The best ranked views of a drone
flight usually come from one flight line: 24 almost identical pictures of the same facade.  This module reorders the
ranked candidates by farthest-point sampling over (azimuth, distance class), so the first picks look at the element
from different sides and distances; the ranking score only breaks ties and decides the first pick.

* :func:`spread_order` -- the indices of the candidates in spread order (pure, no I/O).
* :func:`coverage` -- what the chosen views cover: azimuth sectors (8 x 45 deg), distance classes, the largest azimuth
  gap; the dossier stores it as ``photo_coverage``.

Generic for every capture: drone (oblique and nadir), 360 deg outdoor and 360 deg indoor (distances in metres, the
classes are relative to the nearest candidate, so a room and a site both get near / middle / far).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

SECTORS = 8  # azimuth sectors of the coverage numbers (45 deg each)
DISTANCE_CLASSES = 3  # near / middle / far
DISTANCE_WEIGHT = 0.5  # one distance class counts like this share of 180 deg azimuth difference
SCORE_TIE = 0.15  # candidates within this share of the best spread distance count as equally far: the score decides


def azimuth_deg(dx: float, dy: float) -> float:
    """Azimuth of a horizontal direction (0 = +x / east, counter-clockwise, 0..360)."""
    return (math.degrees(math.atan2(float(dy), float(dx))) + 360.0) % 360.0


def angle_gap(a: float, b: float) -> float:
    """Smallest absolute difference of two azimuths in degrees (0..180)."""
    return abs(((float(a) - float(b)) + 180.0) % 360.0 - 180.0)


def distance_classes(distances: Sequence[float], classes: int = DISTANCE_CLASSES) -> list[int]:
    """Class 0..classes-1 per distance: log-spaced between the nearest and the farthest candidate (a single distance
    or equal distances are all class 0)."""
    values = [max(1e-3, float(value)) for value in distances]
    if not values:
        return []
    low, high = min(values), max(values)
    if high <= low * 1.15:
        return [0 for _ in values]
    span = math.log(high) - math.log(low)
    out = []
    for value in values:
        share = (math.log(value) - math.log(low)) / span
        out.append(min(classes - 1, int(share * classes)))
    return out


def _spread_distance(a: tuple[float, int], b: tuple[float, int]) -> float:
    return angle_gap(a[0], b[0]) / 180.0 + DISTANCE_WEIGHT * abs(a[1] - b[1])


def spread_order(azimuths: Sequence[float], distances: Sequence[float],
                 scores: Sequence[float] | None = None) -> list[int]:
    """Indices of the candidates in farthest-point order over (azimuth, distance class).

    The first index is the best scored candidate (the ranking's first choice).  Every next one is the candidate whose
    smallest spread distance to the chosen ones is largest; among candidates within :data:`SCORE_TIE` of that largest
    distance the higher score wins.  Deterministic; every index appears exactly once."""
    count = len(azimuths)
    if count == 0:
        return []
    if len(distances) != count:
        raise ValueError("azimuths and distances differ in length")
    weights = [float(value) for value in (scores if scores is not None else [1.0] * count)]
    classes = distance_classes(distances)
    features = [(float(azimuths[index]) % 360.0, classes[index]) for index in range(count)]
    first = max(range(count), key=lambda index: (weights[index], -index))
    chosen = [first]
    nearest = [_spread_distance(features[index], features[first]) for index in range(count)]
    left = set(range(count)) - {first}
    while left:
        far = max(nearest[index] for index in left)
        floor = far * (1.0 - SCORE_TIE)
        pool = [index for index in left if nearest[index] >= floor - 1e-12]
        pick = max(pool, key=lambda index: (weights[index], nearest[index], -index))
        chosen.append(pick)
        left.discard(pick)
        for index in left:
            nearest[index] = min(nearest[index], _spread_distance(features[index], features[pick]))
    return chosen


def coverage(azimuths: Iterable[float], distances: Iterable[float], *, candidates: int | None = None,
             candidate_azimuths: Iterable[float] | None = None) -> dict[str, Any]:
    """Coverage numbers of the chosen views: ``{"views", "sectors", "sectors_of", "max_gap_deg", "distance_classes",
    "distance_m": [min, max], "candidates", "candidate_sectors"}`` (sectors = 45 deg azimuth sectors with a view)."""
    az = [float(value) % 360.0 for value in azimuths]
    dist = [float(value) for value in distances]
    sectors = sorted({int(value // (360.0 / SECTORS)) % SECTORS for value in az})
    gap = 360.0
    if len(az) >= 2:
        ordered = sorted(az)
        gaps = [b - a for a, b in zip(ordered, ordered[1:])] + [ordered[0] + 360.0 - ordered[-1]]
        gap = max(gaps)
    out: dict[str, Any] = {"views": len(az), "sectors": len(sectors), "sectors_of": SECTORS,
                           "max_gap_deg": round(gap, 0) if az else None,
                           "distance_classes": len(set(distance_classes(dist))) if dist else 0,
                           "distance_m": [round(min(dist), 1), round(max(dist), 1)] if dist else None}
    if candidates is not None:
        out["candidates"] = int(candidates)
    if candidate_azimuths is not None:
        out["candidate_sectors"] = len({int((float(value) % 360.0) // (360.0 / SECTORS)) % SECTORS
                                        for value in candidate_azimuths})
    return out


__all__ = ["DISTANCE_CLASSES", "SECTORS", "angle_gap", "azimuth_deg", "coverage", "distance_classes", "spread_order"]
