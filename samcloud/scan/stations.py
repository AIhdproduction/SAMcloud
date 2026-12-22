# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Ported from our own project Nomivox, commit 8ad43b41.
"""Virtual stations along the trajectory of a mobile scanner."""

import numpy as np


def _order(positions, timestamps):
    """By explicit time, otherwise a deterministic nearest-neighbour chain."""
    if all(value is not None for value in timestamps):
        return sorted(range(len(positions)), key=lambda index: (timestamps[index], index))
    result = [min(range(len(positions)), key=lambda index: (*positions[index], index))]
    remaining = set(range(len(positions))) - set(result)
    while remaining:
        chosen = min(remaining, key=lambda index: (float(np.sum((positions[index] - positions[result[-1]])**2)), index))
        result.append(chosen)
        remaining.remove(chosen)
    return result


def cluster_stations(positions, timestamps, spacing: float = 1.) -> np.ndarray:
    """Station index per camera; a new one starts ``spacing`` metres from the first camera of the current one."""
    positions = np.asarray(positions, np.float64)
    membership = np.zeros(len(positions), np.int64)
    station, anchor = -1, None
    for index in _order(positions, timestamps) if len(positions) else ():
        if anchor is None or np.linalg.norm(positions[index] - anchor) >= spacing:
            station, anchor = station + 1, positions[index]
        membership[index] = station
    return membership


def image_timestamp(metadata: dict) -> float | None:
    """An explicitly stored E57 acquisition time, never guessed from other fields."""
    value = metadata.get("acquisitionDateTime")
    value = value.get("dateTimeValue") if isinstance(value, dict) else value
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
