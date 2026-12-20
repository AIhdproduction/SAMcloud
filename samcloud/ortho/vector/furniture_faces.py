# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Furniture-high wall faces: tables, shelves and cabinets the classification called wall are no walls in the plan.

A fresh classification can label the front or top of a desk, shelf or cabinet as wall.  The wall-face extraction then
fits a "wall" through the room, the room graph falls apart and furniture stands in the plan as walls.  A real wall
reaches (nearly) to the ceiling; furniture ends clearly below it.

Measured stretch by stretch (10 cm) on the structural points the faces were fitted to (wall, door, window and column
classes between 30 % and 95 % of the storey height):

* a stretch is storey-high when at least ``high_points`` points within ``search_m`` of the face lie above
  ``max_top_fraction`` of the storey height (2.0 m of a 2.4 m storey): a wall, a wall with a window above a parapet
  (window points count) or a wall behind furniture all reach there;
* a face is furniture-high when at most ``max_tall_share`` of its judged stretches are storey-high (at least
  ``min_judged_share`` of its stretches must carry points, otherwise the face is not judged and stays);
* a furniture-high face stays when it is a parapet or a half-height partition attached to the building: on the line of
  a storey-high face (collinear, a parapet between two piers) or touching a storey-high face with an end - unless a
  storey-high face runs parallel right behind it (``front_of_wall_m``): that is a shelf or cabinet standing in front of
  a wall, attached or not (``front_of_wall_m``, off by default);
* every other furniture-high face is dropped.

Storey-high faces are never touched, so plans without furniture-classified-as-wall stay exactly as before.  The raster
cells of a dropped face (and of the furniture body behind it up to ``erase_depth_m``) whose structural points end below
the furniture top are no wall evidence for the rooms either; cells near a kept face are never erased.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from shapely.geometry import LineString, Point

from .raster_grid import RasterGrid


@dataclass(frozen=True)
class FurnitureFaceSettings:
    enabled: bool = True
    # Furniture top: a wall reaches the ceiling, a desk / shelf / cabinet ends clearly below it.  0.83 of the storey
    # height is 2.0 m of a 2.4 m storey (tall shelves reach 2.0 m; walls are measured up to 95 % of the storey).
    max_top_fraction: float = 0.83
    high_points: int = 3  # points above the furniture top that make a stretch storey-high (fewer: noise)
    search_m: float = 0.10  # points this close to the face belong to it
    stretch_m: float = 0.10
    min_judged_share: float = 0.5  # a face is judged only when this share of its stretches carries points
    # A wall covers most of the storey: a face is furniture-high when at most this share of its judged stretches is
    # storey-high (>= 60 % of the face ends below the furniture top).
    max_tall_share: float = 0.40
    connect_m: float = 0.30  # an end this close to a storey-high face attaches a parapet / partition to the building
    collinear_m: float = 0.10  # lateral tolerance of "on the line of a storey-high face" (both faces of thick walls)
    collinear_gap_m: float = 3.0  # ... within this gap along that face (a parapet below a window between two piers)
    parallel_deg: float = 5.0
    # A storey-high face parallel behind it within this distance makes even an attached face furniture (a cabinet in front of
    # a wall).  0 = off (default since 2026-12-05: on an indoor test project it dropped a face in the bathroom and, through the
    # opening refinement, a room boundary was lost: 6 -> 4 rooms).
    front_of_wall_m: float = 0.0
    front_of_wall_share: float = 0.5  # ... along this share of its length: furniture standing in front of a wall
    erase_depth_m: float = 0.30  # wall-evidence cells of a dropped face are cleared up to this far on both sides (its own extent) ...
    protect_m: float = 0.20  # ... but never within this distance of a kept face


def _axis(line: LineString) -> tuple[np.ndarray, np.ndarray, float]:
    start, end = (np.asarray(line.coords[index], dtype=float)[:2] for index in (0, -1))
    length = float(np.linalg.norm(end - start))
    return start, (end - start) / max(length, 1e-12), length


def _tall_stretches(line: LineString, points: np.ndarray, top: float, settings: FurnitureFaceSettings, upm: float) -> tuple[np.ndarray, np.ndarray]:
    """Per stretch: (has points, storey-high)."""
    start, axis, length = _axis(line)
    step = settings.stretch_m * upm
    count = max(1, int(np.ceil(length / step)))
    normal = np.array((-axis[1], axis[0]))
    relative = points[:, :2] - start
    along = relative @ axis
    near = (np.abs(relative @ normal) <= settings.search_m * upm) & (along >= 0.0) & (along <= length)
    index = np.clip((along[near] / step).astype(np.int64), 0, count - 1)
    data = np.bincount(index, minlength=count) > 0
    high = np.bincount(index[points[near, 2] > top], minlength=count) >= settings.high_points
    return data, high


def _parallel(first: np.ndarray, second: np.ndarray, degrees: float) -> bool:
    return abs(float(first[0] * second[1] - first[1] * second[0])) <= np.sin(np.radians(degrees))


def _collinear(line: LineString, other: LineString, settings: FurnitureFaceSettings, upm: float) -> bool:
    start, axis, length = _axis(line)
    other_start, other_axis, other_length = _axis(other)
    if not _parallel(axis, other_axis, settings.parallel_deg):
        return False
    normal = np.array((-other_axis[1], other_axis[0]))
    if max(abs(float((start - other_start) @ normal)), abs(float((start + axis * length - other_start) @ normal))) > settings.collinear_m * upm:
        return False
    t = sorted(float((point - other_start) @ other_axis) for point in (start, start + axis * length))
    gap = max(t[0] - other_length, -t[1], 0.0)
    return gap <= settings.collinear_gap_m * upm


def _touches(line: LineString, other: LineString, settings: FurnitureFaceSettings, upm: float) -> bool:
    ends = (line.coords[0], line.coords[-1])
    return any(other.distance(Point(end[:2])) <= settings.connect_m * upm for end in ends)


def _in_front_of_wall(line: LineString, other: LineString, settings: FurnitureFaceSettings, upm: float) -> bool:
    start, axis, length = _axis(line)
    other_start, other_axis, other_length = _axis(other)
    if not _parallel(axis, other_axis, settings.parallel_deg):
        return False
    normal = np.array((-other_axis[1], other_axis[0]))
    offset = abs(float((start + 0.5 * length * axis - other_start) @ normal))
    if offset <= settings.collinear_m * upm or offset > settings.front_of_wall_m * upm:
        return False
    t = sorted(float((point - other_start) @ other_axis) for point in (start, start + axis * length))
    overlap = min(t[1], other_length) - max(t[0], 0.0)
    return overlap >= settings.front_of_wall_share * length


def drop_furniture_faces(
    faces: list[Any], wall_points: np.ndarray, storey_height: float, units_per_metre: float,
    settings: FurnitureFaceSettings = FurnitureFaceSettings(),
) -> tuple[list[Any], list[dict[str, Any]]]:
    """(faces without the free-standing furniture-high faces, reports of the dropped faces).

    ``wall_points``: the measured structural points (x, y, height above the floor) the faces were fitted to;
    ``storey_height`` and the heights are plan units.  Faces without a line (arcs) are always kept.
    """
    if not settings.enabled or not faces or storey_height <= 0.0:
        return list(faces), []
    measured = np.asarray(wall_points, dtype=float)
    if measured.ndim != 2 or measured.shape[1] < 3 or not len(measured):
        return list(faces), []
    upm = float(units_per_metre)
    top = settings.max_top_fraction * storey_height
    low: dict[int, float] = {}
    tall: list[LineString] = []
    for index, face in enumerate(faces):
        line = face.line if getattr(face, "kind", "") == "line" else None
        if line is None or line.length <= 1e-9:
            continue
        data, high = _tall_stretches(line, measured, top, settings, upm)
        judged = int(np.count_nonzero(data))
        share = float(np.count_nonzero(high & data)) / max(judged, 1)
        if judged >= settings.min_judged_share * len(data) and share <= settings.max_tall_share:
            low[index] = share
        else:
            tall.append(line)  # storey-high, or too little data to call it furniture: it stays and anchors parapets
    if not low:
        return list(faces), []
    kept: list[Any] = []
    dropped: list[dict[str, Any]] = []
    for index, face in enumerate(faces):
        if index not in low:
            kept.append(face)
            continue
        line = face.line
        collinear = any(_collinear(line, other, settings, upm) for other in tall)
        attached = any(_touches(line, other, settings, upm) for other in tall)
        in_front = any(_in_front_of_wall(line, other, settings, upm) for other in tall)
        if collinear or (attached and not in_front):
            kept.append(face)
            continue
        coordinates = [[float(x), float(y)] for x, y in (line.coords[0][:2], line.coords[-1][:2])]
        dropped.append({"line": coordinates, "length_m": round(line.length / upm, 3), "tall_share": round(low[index], 2),
                        "attached": bool(attached), "in_front_of_wall": bool(in_front)})
    return kept, dropped


def furniture_evidence_mask(
    dropped: list[dict[str, Any]], wall_bits: np.ndarray | None, bins: int, storey_height: float, grid: RasterGrid,
    units_per_metre: float, kept_faces: list[Any] | None = None, settings: FurnitureFaceSettings = FurnitureFaceSettings(),
) -> np.ndarray:
    """Wall-evidence cells to clear for the dropped faces: near them, structural points ending below the furniture top, clear of kept faces."""
    mask = np.zeros((grid.height, grid.width), dtype=np.uint8)
    if not dropped or wall_bits is None or np.shape(wall_bits) != (grid.height, grid.width) or storey_height <= 0.0:
        return mask.astype(bool)
    depth = settings.erase_depth_m * units_per_metre
    for item in dropped:
        start, end = (np.asarray(point, dtype=float) for point in item["line"])
        axis = (end - start) / max(float(np.linalg.norm(end - start)), 1e-12)
        normal = np.array((-axis[1], axis[0])) * depth
        corners = [start + normal, end + normal, end - normal, start - normal]  # flat ends: never past the face's own extent
        pixels = [grid.local_to_pixel(float(x), float(y)) for x, y in corners]
        cv2.fillConvexPoly(mask, np.asarray([[int(round(col)), int(round(row))] for row, col in pixels], dtype=np.int32), 1)
    zone = mask.astype(bool)
    bits = np.asarray(wall_bits).astype(np.uint64)
    first_high = int(np.floor(settings.max_top_fraction * bins))
    high = (bits >> np.uint64(max(first_high, 0))) != 0
    erase = zone & (bits != 0) & ~high
    lines = [face.line for face in (kept_faces or []) if getattr(face, "kind", "") == "line" and getattr(face, "line", None) is not None]
    if lines and erase.any():
        protect = np.zeros_like(mask)
        width = max(1, int(round(2.0 * settings.protect_m * units_per_metre / grid.pixel_size)))
        for line in lines:
            (x0, y0), (x1, y1) = line.coords[0][:2], line.coords[-1][:2]
            r0, c0 = grid.local_to_pixel(x0, y0)
            r1, c1 = grid.local_to_pixel(x1, y1)
            cv2.line(protect, (int(round(c0)), int(round(r0))), (int(round(c1)), int(round(r1))), 1, width)
        erase &= ~protect.astype(bool)
    return erase
