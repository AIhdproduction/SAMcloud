# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Which control points deserve a second look: before the adjustment (proposal) and in the final result.

A fit pulls the model towards a wrong point and spreads its error over all others, so a limit taken from the mean error
never finds it. Before the adjustment every point is measured against the model placed by the other points; the limits of
the final result are fixed lengths.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from samcloud.control_points.apriltags import tags_are_non_collinear
from samcloud.pointcloud.georeference import fit_similarity

MEDIAN_FACTOR = 3.0
NOISE_PIXELS = 5.0  # below this a point is as good as it can be marked, whatever the others are
# An aligned model without coordinates is bent by up to about 40 pixels on the ground; a point farther off is no bend.
MOST_PIXELS = 60.0
FINAL_YELLOW_M = 0.10
FINAL_RED_M = 0.25
FINAL_RED_FACTOR = 4.0


def _distances(model: Mapping[str, np.ndarray], references: Mapping[str, np.ndarray], placing: list[str]) -> dict[str, float] | None:
    """Distance of every point when the points ``placing`` place the model; None when they cannot."""
    target = np.asarray([references[name] for name in placing], dtype=float)
    if len(placing) < 3 or not tags_are_non_collinear(target):
        return None
    scale, rotation, shift, _ = fit_similarity(np.asarray([model[name] for name in placing], dtype=float), target)
    return {name: float(np.linalg.norm(scale * rotation @ np.asarray(xyz, dtype=float) + shift - references[name])) for name, xyz in model.items()}


def check_proposal(model: Mapping[str, np.ndarray], references: Mapping[str, np.ndarray], pixel_m: float) -> dict[str, tuple[float, float]]:
    """(distance, limit) in metres per point; a distance above its limit is shown in yellow.

    Each point is measured against the model placed by the others. A wrong point also makes a neighbour at the edge look
    wrong, sometimes more than itself. So as long as something is off, the point without which the others agree best is
    set aside; in the end it is measured against those that remain, like every other point.
    """
    names = list(model)
    while True:
        left_out = {name: found for name in names if (found := _distances(model, references, [other for other in names if other != name]))}
        limit = proposal_limit({name: found[name] for name, found in left_out.items()}, pixel_m)
        if len(names) <= 4 or all(found[name] <= limit for name, found in left_out.items()):
            break
        names.remove(min(left_out, key=lambda name: sum(left_out[name][other] ** 2 for other in names if other != name)))
    result = {name: (found[name], limit) for name, found in left_out.items()}
    if len(names) < len(model) and (rest := _distances(model, references, names)):
        result.update({name: (rest[name], limit) for name in model if name not in names})
    return result


def proposal_limit(distances: Mapping[str, float], pixel_m: float) -> float:
    """Distance above which a point of the proposal is shown in yellow; ``pixel_m``: size of a photo pixel on the ground."""
    median = float(np.median(list(distances.values()))) if distances else 0.0
    return min(max(MEDIAN_FACTOR * median, NOISE_PIXELS * pixel_m), MOST_PIXELS * pixel_m)


def _errors(point: Mapping[str, Any]) -> tuple[float, float, float] | None:
    """Total, horizontal and height error of a used point of the control point report."""
    try:
        x, y, z = (float(point[f"error_{axis}_m"]) for axis in "xyz")
    except (KeyError, TypeError, ValueError):
        return None
    if point.get("enabled") is False or not all(map(math.isfinite, (x, y, z))):
        return None
    return math.sqrt(x * x + y * y + z * z), math.hypot(x, y), z


def final_levels(points: list[Mapping[str, Any]]) -> dict[str, str]:
    """green, yellow or red per used point after the adjustment."""
    totals = {str(point.get("name", point.get("id"))): errors[0] for point in points if (errors := _errors(point))}
    red = max(FINAL_RED_M, FINAL_RED_FACTOR * float(np.median(list(totals.values())))) if totals else FINAL_RED_M
    return {name: "red" if total >= red else "yellow" if total >= FINAL_YELLOW_M else "green" for name, total in totals.items()}


def noticeable_points(points: list[Mapping[str, Any]]) -> list[tuple[str, float, float]]:
    """(name, horizontal error, height error) of the points that are not green, the worst first."""
    levels = final_levels(points)
    found = [(str(point.get("name", point.get("id"))), _errors(point)) for point in points]
    found = [(name, errors) for name, errors in found if errors and levels[name] != "green"]
    return [(name, errors[1], errors[2]) for name, errors in sorted(found, key=lambda item: -item[1][0])]


def searched_height(report: Mapping[str, Any]) -> tuple[float, int] | None:
    """(metres the height of the model was moved, number of points) when targets found in the whole photos corrected the GPS."""
    datum = report.get("height_datum") or {}
    if not datum.get("whole_photo_search") or datum.get("height_offset_m") is None or (report.get("gate") or {}).get("passed") is not True:
        return None
    return -float(datum["height_offset_m"]), int(datum.get("inlier_count") or 0)
