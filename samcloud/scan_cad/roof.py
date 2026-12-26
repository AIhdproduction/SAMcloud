# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Planes of a sloped roof seen from the rooms below it, and the straight-edged split of a room ceiling into its faces.

Heights are metres above the storey floor, a plane is ``(a, b, c)`` with ``height = a x + b y + c``."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.affinity import rotate
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

CELL_M = 0.25
WINDOW = 5  # cells of a local plane
FLAT = 0.12  # rise per metre: a flatter face counts as level (a wavy or sagging ceiling)
STEEP = 4.0
OFF_PLANE_M = 0.12  # foil and boards hang between the rafters
SAME_SLOPE_DEG = 15.0
AXIS_DEG = 6.0  # a slope this close to a building axis falls along it
FIRST_WIDTH_M = 2.5  # the underside of a stair is narrower
FIRST_M2 = 4.0
OTHER_WIDTH_M, OTHER_M2 = 1.0, 1.5  # beside a roof slope: dormers, the short side of a hip
RISE_M = 0.4  # a slope climbs at least this much
CREASE_M = 0.40  # two faces meet where their planes do when the border seen is this close to it
NOTCH_M = 1.0  # a chimney, niche or shaft cut out of the room
RUN_M = 0.75  # a straight step is at least this long
AGREE = 0.85  # share of the cells that must keep their face in the straight-edged split

FINE_M = 0.10
WALL_LIKE = 2.0  # rise per metre from which a face is a wall for the classes and for the plan

CLIMB_CELLS = 3  # fine cells over which a slope has to climb by itself
CLIMBING = 0.5  # share of its surface where a measured slope climbs like its plane; level parts at two heights climb only at their step

Plane = tuple[float, float, float]


def turned(points: np.ndarray, angle: float) -> np.ndarray:
    """``points`` in axes turned by ``angle`` (the building axes)."""
    along = np.array([math.cos(angle), math.sin(angle)])
    return np.column_stack((points[:, :2] @ along, points[:, :2] @ (-along[1], along[0]), *points[:, 2:].T))


def main_axis(outlines: list[Polygon]) -> float:
    """Direction (0..90 degrees, in radians) most of the outline runs along."""
    edges = [np.diff(np.asarray(ring.coords)[:, :2], axis=0) for outline in outlines for ring in (outline.exterior,)]
    if not edges:
        return 0.0
    edge = np.vstack(edges)
    length = np.hypot(*edge.T)
    angle = np.arctan2(edge[:, 1], edge[:, 0])
    counts, _ = np.histogram(np.degrees(angle) % 90, bins=np.arange(0, 91, 1), weights=length)
    peak = float(np.argmax(counts + np.roll(counts, 1) + np.roll(counts, -1))) + 0.5
    off = (np.degrees(angle) - peak + 45) % 90 - 45
    near = np.abs(off) <= 2
    return math.radians(peak + float(np.average(off[near], weights=length[near]))) if length[near].sum() > 0 else 0.0


def height_cells(points: np.ndarray, x0: float, y0: float, shape: tuple[int, int], cell: float = CELL_M) -> np.ndarray:
    """Median height per cell, nan where nothing was seen."""
    ij = np.floor((points[:, :2] - (x0, y0)) / cell).astype(np.int64)
    known = ((ij >= 0) & (ij < shape)).all(axis=1)
    ij, z = ij[known], points[known, 2]
    height = np.full(shape, np.nan)
    if len(z):
        key = ij[:, 0] * shape[1] + ij[:, 1]
        order = np.lexsort((z, key))
        cells, first, count = np.unique(key[order], return_index=True, return_counts=True)
        height.ravel()[cells] = z[order][first + count // 2]
    return height


def _fit(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack((x, y, np.ones(len(x)))), z, rcond=None)[0]


def _local_slopes(height: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(a, b)`` of the plane through the cells around every cell (nan where they show none) and its middle error."""
    known = np.isfinite(height)
    slope, error = np.full((*height.shape, 2), np.nan), np.full(height.shape, np.nan)
    half = WINDOW // 2
    for i, j in zip(*np.nonzero(known)):
        part = (slice(max(i - half, 0), i + half + 1), slice(max(j - half, 0), j + half + 1))
        near = known[part]
        if near.sum() < WINDOW * WINDOW * 0.5:
            continue
        px, py, pz = x[part][near], y[part][near], height[part][near]
        a, b, c = _fit(px, py, pz)
        slope[i, j], error[i, j] = (a, b), float(np.median(np.abs(a * px + b * py + c - pz)))
    return slope, error


def sloped_wall_points(points: np.ndarray, ceiling: np.ndarray) -> np.ndarray:
    """The wall points (x, y, height) that lie on a broad slope where no ``ceiling`` was seen: the classes call the steep underside
    of a roof a wall.  Seen from above a wall is a narrow line, a slope is broad."""
    if len(points) < 50:
        return points[:0]
    both = np.vstack((points, ceiling))  # a slope is often part ceiling, part wall
    low = both[:, :2].min(axis=0)
    shape = tuple(int(size / FINE_M) + 1 for size in both[:, :2].max(axis=0) - low)
    height = height_cells(both, *low, shape, FINE_M)
    part = tuple(slice(1, -1) for _ in range(2))
    sloped = np.zeros(shape, dtype=bool)
    if min(shape) >= 3:
        rise = np.full(shape, np.nan)
        rise[part] = np.hypot(height[2:, 1:-1] - height[:-2, 1:-1], height[1:-1, 2:] - height[1:-1, :-2]) / (2 * FINE_M)
        sloped = np.nan_to_num(rise, nan=0.0) >= 2 * FLAT
        sloped &= np.nan_to_num(rise, nan=np.inf) <= WALL_LIKE
    sloped = ndimage.binary_opening(sloped, np.ones((5, 5)))  # broader than any wall, reveal or board
    parts, count = ndimage.label(sloped)
    sizes = ndimage.sum(sloped, parts, np.arange(1, count + 1)) * FINE_M**2
    sloped = np.isin(parts, np.flatnonzero(sizes >= 1.0) + 1) & sloped
    covered = np.zeros(shape, dtype=bool)
    covered[tuple(np.floor((ceiling[:, :2] - low) / FINE_M).astype(np.int64).T)] = True
    sloped &= ~ndimage.binary_dilation(covered)
    i, j = np.floor((points[:, :2] - low) / FINE_M).astype(np.int64).T
    return points[sloped[i, j] & (np.abs(points[:, 2] - height[i, j]) <= FINE_M * WALL_LIKE)]


def _climbs(points: np.ndarray, plane: Plane) -> bool:
    """Whether the surface itself climbs along ``plane``: a plane also fits level ceilings at two heights and the coving between them."""
    a, b, c = plane
    points = points[np.abs(a * points[:, 0] + b * points[:, 1] + c - points[:, 2]) <= 2 * FINE_M]
    if len(points) < 50:
        return False
    low = points[:, :2].min(axis=0)
    height = height_cells(points, *low, tuple(int(size / FINE_M) + 1 for size in np.ptp(points[:, :2], axis=0)), FINE_M)
    along, fall = (0, a) if abs(a) >= abs(b) else (1, b)
    height = np.moveaxis(height, along, 0)
    rise = (height[CLIMB_CELLS:] - height[:-CLIMB_CELLS]) / (CLIMB_CELLS * FINE_M * fall)
    rise = rise[np.isfinite(rise)]
    climbing, level = np.abs(rise - 1.0) <= 0.5, np.abs(rise) < 0.25
    return bool(len(rise) and climbing.mean() >= CLIMBING and climbing.sum() >= 2 * level.sum())


def roof_planes(points: np.ndarray, axis: float = 0.0) -> list[Plane]:
    """The sloped faces in ceiling ``points`` (x, y, height; axes turned by ``axis``), the largest first; [] without a roof slope."""
    if len(points) < 50:
        return []
    x0, y0 = points[:, :2].min(axis=0)
    shape = tuple(int(np.floor(size / CELL_M)) + 1 for size in points[:, :2].max(axis=0) - (x0, y0))
    height = height_cells(points, x0, y0, shape)
    x, y = np.meshgrid(x0 + (np.arange(shape[0]) + 0.5) * CELL_M, y0 + (np.arange(shape[1]) + 0.5) * CELL_M, indexing="ij")
    slope, error = _local_slopes(height, x, y)
    rise = np.hypot(slope[..., 0], slope[..., 1])
    free = np.isfinite(rise) & (rise >= FLAT) & (rise <= STEEP) & (error <= OFF_PLANE_M / 2)
    direction = np.stack((-slope[..., 0], -slope[..., 1], np.ones(shape)), axis=-1) / np.sqrt(1 + rise**2)[..., None]
    seen = np.isfinite(height)
    planes: list[Plane] = []
    tried = np.zeros(shape, dtype=bool)
    while (free & ~tried).any():
        seeds = np.argwhere(free & ~tried)
        best: tuple[int, np.ndarray, np.ndarray] | None = None
        for i, j in seeds[:: max(1, len(seeds) // 150)]:
            a, b = slope[i, j]
            on = free & (np.abs(height - (height[i, j] + a * (x - x[i, j]) + b * (y - y[i, j]))) <= OFF_PLANE_M) & (direction @ direction[i, j] >= math.cos(math.radians(SAME_SLOPE_DEG)))
            if best is None or on.sum() > best[0]:
                best = (int(on.sum()), on, np.array([i, j]))
        _, on, seed = best
        if best[0] * CELL_M**2 < (OTHER_M2 if planes else FIRST_M2) / 2:
            break  # what is left are edges, ducts and lamps
        tried[tuple(seed)] = True
        plane = None
        for _round in range(4):
            if on.sum() < 6:
                break
            a, b, c = _fit(x[on], y[on], height[on])
            for snapped, flat in ((abs(b) <= abs(a) * math.tan(math.radians(AXIS_DEG)), 1), (abs(a) <= abs(b) * math.tan(math.radians(AXIS_DEG)), 0)):
                if snapped and np.ptp((x if flat else y)[on]) > CELL_M:  # ridge, eaves and walls run along the building axes
                    along = x if flat else y
                    fall, c = np.polyfit(along[on], height[on], 1)
                    a, b = (fall, 0.0) if flat else (0.0, fall)
            normal = np.array([-a, -b, 1.0]) / math.sqrt(a * a + b * b + 1)
            plane = (float(a), float(b), float(c))
            on = free & (np.abs(a * x + b * y + c - height) <= OFF_PLANE_M) & (direction @ normal >= math.cos(math.radians(SAME_SLOPE_DEG)))
            parts, count = ndimage.label(ndimage.binary_dilation(on, np.ones((3, 3))))  # no crumbs of other faces
            if count > 1:  # a dormer may stand in the middle of it
                sizes = ndimage.sum(on, parts, np.arange(1, count + 1))
                on &= np.isin(parts, np.flatnonzero((sizes == sizes.max()) | (sizes * CELL_M**2 >= OTHER_M2 / 2)) + 1)
        if plane is not None:  # beside a dormer or a wall the cells show no slope of their own
            unsure = seen & ~(error <= OFF_PLANE_M / 2) & (np.abs(plane[0] * x + plane[1] * y + plane[2] - height) <= OFF_PLANE_M / 2)
            on = ndimage.binary_propagation(on, mask=on | unsure)
        area = on.sum() * CELL_M**2
        if plane is None or area < OTHER_M2:
            tried |= on
            continue
        fall = math.hypot(plane[0], plane[1])
        across = (-plane[1] * x[on] + plane[0] * y[on]) / fall
        width = float(np.ptp(np.percentile(across, [2, 98]))) + CELL_M
        climbed = float(np.ptp(np.percentile(height[on], [2, 98])))
        needed = (OTHER_WIDTH_M, OTHER_M2) if planes else (FIRST_WIDTH_M, FIRST_M2)
        if width >= needed[0] and area >= needed[1] and climbed >= RISE_M and fall >= FLAT and _climbs(points, plane):
            planes.append(plane)
            free &= ~(np.abs(plane[0] * x + plane[1] * y + plane[2] - height) <= OFF_PLANE_M) | (~on & ~ndimage.binary_dilation(on, iterations=2))
        tried |= on
    return planes


def split_into_faces(region: Polygon, owner: np.ndarray, known: np.ndarray, planes: list[Plane], x0: float, y0: float) -> list[tuple[Polygon, int]]:
    """``region`` split with straight edges into the faces of the cell raster ``owner`` (index into ``planes`` per cell, ``known``: cells
    of the room).  Two faces meet on the line where their planes do, else on straight steps along the axes; [] where the borders
    seen are neither (round or oblique steps)."""
    bx0, by0, bx1, by1 = region.bounds
    span = 2 * max(bx1 - bx0, by1 - by0) + 1
    lines: list[LineString] = []
    contacts: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
    around = ndimage.binary_dilation(known, iterations=round(NOTCH_M / CELL_M))  # two faces may meet beside a chimney or a niche only
    for axis in (0, 1):
        first = tuple(slice(None, -1) if k == axis else slice(None) for k in (0, 1))
        second = tuple(slice(1, None) if k == axis else slice(None) for k in (0, 1))
        border = around[first] & around[second] & (owner[first] != owner[second])
        for i, j in np.argwhere(border):
            pair = tuple(sorted((int(owner[i, j]), int(owner[i + (axis == 0), j + (axis == 1)]))))
            contacts.setdefault(pair, []).append((x0 + (i + (1.0 if axis == 0 else 0.5)) * CELL_M, y0 + (j + (1.0 if axis == 1 else 0.5)) * CELL_M, axis))
    for (one, two), seen in contacts.items():
        at = np.asarray(seen)
        da, db, dc = (planes[one][k] - planes[two][k] for k in range(3))
        size = math.hypot(da, db)
        left = np.ones(len(at), dtype=bool)
        if size >= FLAT:
            far = np.abs(da * at[:, 0] + db * at[:, 1] + dc) / size
            near = far <= CREASE_M
            if near.sum() >= 3 and near.mean() >= 0.3:
                px, py = at[near, :2].mean(axis=0)
                off = (da * px + db * py + dc) / size**2
                px, py, ux, uy = px - da * off, py - db * off, -db / size, da / size
                lines.append(LineString([(px - ux * span, py - uy * span), (px + ux * span, py + uy * span)]))
                left = ~near
        for axis in (0, 1):  # steps: runs of border cells on one coordinate
            own = at[left & (at[:, 2] == axis)]
            place = own[:, axis]
            while len(place):
                counts = [(np.abs(place - value) <= CELL_M * 1.1).sum() for value in place]
                near = np.abs(place - place[int(np.argmax(counts))]) <= CELL_M * 1.1
                if near.sum() * CELL_M < RUN_M:
                    break
                value = float(np.median(place[near]))
                lines.append(LineString([(value, by0 - 1), (value, by1 + 1)]) if axis == 0 else LineString([(bx0 - 1, value), (bx1 + 1, value)]))
                place = place[~near]
    kept: list[LineString] = []
    for line in lines:  # the same edge found for two pairs of faces
        if all(line.hausdorff_distance(other) > 0.05 for other in kept):
            kept.append(line)
    cells = [cell.intersection(region) for cell in polygonize(unary_union([region.envelope.buffer(0.5, join_style=2).exterior, *kept]))]
    parts = [part for cell in cells for part in getattr(cell, "geoms", [cell]) if part.geom_type == "Polygon" and part.area > 1e-6]
    ci, cj = np.nonzero(known)
    cx, cy = x0 + (ci + 0.5) * CELL_M, y0 + (cj + 0.5) * CELL_M
    label = owner[ci, cj]
    faces: dict[int, list[Polygon]] = {}
    right = total = 0
    for part in parts:
        inside = contains_xy(part, cx, cy)
        if inside.any():
            counts = np.bincount(label[inside], minlength=len(planes))
            face = int(np.argmax(counts))
            right, total = right + int(counts[face]), total + int(inside.sum())
        else:  # over a wall or thinner than a cell: the face of the nearest cells
            middle = part.representative_point()
            nearest = np.argsort((cx - middle.x) ** 2 + (cy - middle.y) ** 2)[:3]
            face = int(np.bincount(label[nearest]).argmax())
        faces.setdefault(face, []).append(part.buffer(1e-6, join_style=2))
    if total == 0 or right < AGREE * total:
        return []
    result = []
    for face, members in faces.items():
        joined = unary_union(members).buffer(-1e-6, join_style=2)
        result += [(part.simplify(1e-4), face) for part in getattr(joined, "geoms", [joined]) if part.geom_type == "Polygon" and part.area > 1e-4]
    return result


def turned_back(outline: Polygon, axis: float) -> Any:
    return rotate(outline, axis, origin=(0, 0), use_radians=True)


def plane_turned_back(plane: Plane, axis: float) -> Plane:
    a, b, c = plane
    return (a * math.cos(axis) - b * math.sin(axis), a * math.sin(axis) + b * math.cos(axis), c)
