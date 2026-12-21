# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Recover measured glazing that the top view or photo refinement missed."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Point, Polygon

from .indoor import Opening
from .raster_grid import RasterGrid
from .wall_lines import WallFace

FACADE_EVIDENCE = "3d:points; facade glazing"


def is_facade_window(opening: Opening) -> bool:
    """A window recovered here: it sits in a wall that continues behind the glazing (the wall is its host)."""
    return opening.kind == "WINDOW" and str(opening.evidence or "") == FACADE_EVIDENCE


# shortcuts: the envelope closes gaps up to 0.7 m (a wall) and fills enclosed voids up to 25 m2 (a stair well or light shaft is inside the
# building, a courtyard is not); a window needs 0.4 m2 of glazing (a screen or a small mirror is smaller). Upgrade when a
# project has bigger shafts or smaller courtyards.
HULL_CLOSE_M = 0.35
HULL_MAX_VOID_M2 = 25.0
MIN_GLAZING_M2 = 0.4


def building_hull(floor: np.ndarray, grid: RasterGrid, upm: float) -> np.ndarray:
    """Floor cells closed over small gaps, with the enclosed voids of up to ``HULL_MAX_VOID_M2`` filled: the inside of the building."""
    radius = max(1, round(HULL_CLOSE_M * upm / grid.pixel_size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    closed = cv2.morphologyEx(floor.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    voids, count = ndimage.label(~closed)
    if not count:
        return closed
    areas = np.bincount(voids.ravel(), minlength=count + 1) * (grid.pixel_size / upm) ** 2
    outside = np.unique(np.concatenate((voids[0], voids[-1], voids[:, 0], voids[:, -1])))
    small = [i for i in range(1, count + 1) if areas[i] <= HULL_MAX_VOID_M2 and i not in outside]
    return closed | np.isin(voids, small)


def _one_sided(centre, axis, width, floor, hull, grid, upm):
    """A floor on the room side and, on the other side, nothing inside the building: an envelope face, not an interior glass wall."""
    normal = np.array([-axis[1], axis[0]])

    def hits(mask, sign):
        count = 0
        for offset in np.linspace(-0.4, 0.4, 5):
            for distance in (0.35, 0.55, 0.75, 1.0):
                xy = centre + axis * width * offset + normal * sign * distance * upm
                r, c = map(round, grid.local_to_pixel(*xy))
                if 0 <= r < grid.height and 0 <= c < grid.width and mask[r, c]:
                    count += 1
                    break
        return count

    return any(hits(floor, sign) >= 2 and hits(hull, -sign) <= 1 for sign in (-1, 1))


def facade_windows(points: np.ndarray, faces: list[WallFace], existing: list[Opening],
                   floor: np.ndarray, grid: RasterGrid, upm: float) -> list[Opening]:
    """Project local x/y, height above floor and class onto each distinct measured face.

    Glass often returns only a sill and upright frames. Check both directions in
    elevation, keeping real gaps and reserving existing openings before fitting.
    """
    cell = 0.05
    hull = building_hull(floor, grid, upm)
    lines = [f.line for f in faces if f.kind == "line" and f.line is not None and f.line.length >= 0.3 * upm]
    result = []
    visited = []
    for line in sorted(lines, key=lambda l: -l.length):
        a, b = np.asarray(line.coords)[[0, -1]]
        axis = (b - a) / line.length
        normal = np.array([-axis[1], axis[0]])
        if any(abs(axis @ n) < 1e-5 and abs((a - origin) @ n) < 0.02 * upm for origin, n in visited):
            continue
        visited.append((a, normal))
        near = points[np.abs((points[:, :2] - a) @ normal) <= 0.25 * upm]
        if not len(near):
            continue
        u = (near[:, :2] - a) @ axis / upm
        win = near[:, 3] == 104
        if not win.any():
            continue
        first = math.floor(u[win].min() / cell)
        col = np.floor(u / cell).astype(int) - first
        rows = np.floor(near[:, 2] / (cell * upm)).astype(int)
        counts = np.zeros((col[win].max() + 1, rows.max() + 1), dtype=np.int32)
        np.add.at(counts, (col[win], rows[win]), 1)
        occupied = counts.sum(axis=1) >= 2
        # Bridge only small sampling gaps, never a pier or an existing door.
        occupied = ndimage.binary_closing(np.pad(occupied, 2), np.ones(3))[2:-2]
        for other in [*existing, *result]:
            delta = (np.asarray(other.center) - a) / upm
            if abs(delta @ normal) < 0.45 and abs(np.array([math.cos(other.axis_angle), math.sin(other.axis_angle)]) @ normal) < 0.17:
                centres = (np.arange(len(occupied)) + first + 0.5) * cell
                occupied[np.abs(centres - delta @ axis) < other.width / (2 * upm) + cell] = False
        for (span,) in ndimage.find_objects(ndimage.label(occupied)[0]):
            width = (span.stop - span.start) * cell
            if width < 0.4:
                continue
            block = counts[span]
            door = (~win) & (col >= span.start) & (col < span.stop)
            if block.sum() <= 3 * door.sum():
                continue
            low, high = np.searchsorted(block.sum(axis=0).cumsum(), block.sum() * np.array([0.02, 0.98]))
            sill, head = low * cell, (high + 1) * cell
            # shortcut: a high strip window (sill up to 2.2 m, 0.4 m tall) counts; a ceiling-level light band would too
            if sill > 2.2 or head - sill < (0.6 if sill <= 1.4 else 0.4) or (sill < 0.25 and width < 1.2):
                continue
            if width * (head - sill) < MIN_GLAZING_M2:
                continue
            glazing = block[:, low:high + 1] > 0
            uprights = glazing.mean(axis=1) >= 0.55
            sill_cover = glazing[:, :3].any(axis=1).mean()
            if glazing.mean() < 0.5 and (sill_cover < 0.6 or uprights.mean() < 0.1):
                continue
            centre = a + axis * ((first + span.start) * cell + width / 2) * upm
            if not _one_sided(centre, axis, width * upm, floor, hull, grid, upm):
                continue
            # A run can end at a corner where the glass itself leaves no face.
            if not any(l.distance(Point(centre)) <= (width / 2 + 0.2) * upm for l in lines):
                continue
            bars = []
            for (bar,) in ndimage.find_objects(ndimage.label(uprights)[0]):
                pos = (bar.start + bar.stop) * cell / 2
                if (bar.stop - bar.start) * cell <= 0.45 and 0.35 < pos < width - 0.35 and (not bars or pos - bars[-1] >= 0.4):
                    bars.append(pos)
            result.append(Opening("WINDOW", tuple(centre), width * upm, math.atan2(axis[1], axis[0]), 0.10 * upm,
                                  evidence=FACADE_EVIDENCE, class_evidence=float(glazing.mean()),
                                  sill_m=sill, head_m=head, height_source="points", mullion_u=tuple(bars)))
    return result


def host_walls(openings: list[Opening], hosted: list[bool], upm: float) -> tuple[list[dict], list[Polygon]]:
    """Wall pieces and bodies for facade windows no wall run hosts (a glass facade without any measured wall).

    An IfcWindow needs a host wall: the recovered window gets a thin wall along its own span, centred on the glazing plane.
    """
    pieces, bodies = [], []
    for opening, has_host in zip(openings, [*hosted, *[False] * (len(openings) - len(hosted))]):
        if has_host or not is_facade_window(opening):
            continue
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        normal = np.array([-axis[1], axis[0]])
        centre, half, thickness = np.asarray(opening.center, dtype=float), axis * opening.width / 2, opening.wall_thickness
        face = [centre - half - normal * thickness / 2, centre + half - normal * thickness / 2]
        face_b = [face[0] + normal * thickness, face[1] + normal * thickness]
        pieces.append({"face": [p.tolist() for p in face], "face_b": [p.tolist() for p in face_b], "solid_normal": normal.tolist(),
                       "thickness": thickness / upm, "kind": "exterior", "evidence": "facade glazing", "source": None})
        bodies.append(Polygon([*face, *face_b[::-1]]))
    return pieces, bodies
