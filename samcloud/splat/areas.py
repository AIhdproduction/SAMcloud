# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Split a splat into rooms or areas: which points and photos each piece trains on, and how the pieces are joined.

A piece is a polygon in the ground plane with a height range. Every point belongs to exactly one core (the piece that
holds it, otherwise the nearest one), so the cropped pieces neither overlap nor leave a gap. Training sees more than
the core: all points within ``margin`` at full density and the rest of the scene as a coarse backdrop.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import shapely

from samcloud.splat.export import read_splats

MARGIN_M = 0.6
MIN_SHARE = 0.2  # a photo trains a piece when at least this share of what it sees lies there


class Piece(NamedTuple):
    ring: np.ndarray  # polygon corners, n x 2
    low: float = -np.inf
    high: float = np.inf


def _distances(points: np.ndarray, piece: Piece) -> np.ndarray:
    points = np.asarray(points, float)
    flat = shapely.distance(shapely.Polygon(piece.ring), shapely.points(points[:, :2]))
    z = points[:, 2] if points.shape[1] > 2 else np.zeros(len(points))
    return np.hypot(flat, np.maximum(0, np.maximum(piece.low - z, z - piece.high)))


def owner_of(points: np.ndarray, pieces: list[Piece]) -> np.ndarray:
    """Index of the core that owns each point: the nearest piece, distance 0 inside; the first one wins a tie."""
    return np.argmin([_distances(points, piece) for piece in pieces], axis=0)


def training_points(points: np.ndarray, pieces: list[Piece], index: int, margin: float) -> np.ndarray:
    """True for points of the piece's core and for points at most ``margin`` away from it."""
    return (_distances(points, pieces[index]) <= margin) | (owner_of(points, pieces) == index)


def choose_photos(visible: np.ndarray, core: np.ndarray, min_share: float = MIN_SHARE) -> np.ndarray:
    """Photos (rows of ``visible``, bool per point) in which at least ``min_share`` of the seen points is in the core."""
    seen = visible.sum(axis=1)
    return visible[:, core].sum(axis=1) >= np.maximum(min_share * seen, 1)


def balanced_areas(xy: np.ndarray, count: int) -> list[Piece]:
    """``count`` rectangles with about equally many points: halved again and again across the longer side."""
    xy = np.asarray(xy, float)[:, :2]

    def split(rows: np.ndarray, low: np.ndarray, high: np.ndarray, parts: int) -> list[Piece]:
        if parts == 1:
            return [Piece(np.array([low, [high[0], low[1]], high, [low[0], high[1]]]))]
        axis = int(np.argmax(high - low))
        cut = float(np.quantile(xy[rows, axis], (parts // 2) / parts)) if len(rows) else float((low[axis] + high[axis]) / 2)
        below, above = high.copy(), low.copy()
        below[axis] = above[axis] = cut
        left = xy[rows, axis] <= cut
        return split(rows[left], low, below, parts // 2) + split(rows[~left], above, high, parts - parts // 2)

    # trimmed box: a few far points must not stretch the areas; they still belong to the nearest one
    low, high = np.percentile(xy, [1, 99], axis=0)
    inside = np.flatnonzero(((xy >= low) & (xy <= high)).all(axis=1))
    return split(inside, low, high, max(1, count))


def merge_small(pieces: list[Piece], points: np.ndarray, *, limit: float, scale: float = 1.0, share: float = 0.3) -> list[Piece]:
    """Join a piece with less than ``share`` of the average to its nearest neighbour, up to ``limit`` points."""
    pieces = list(pieces)
    while len(pieces) > 2:
        counts = np.bincount(owner_of(points, pieces), minlength=len(pieces)) * scale
        small = int(np.argmin(counts))
        if counts[small] >= share * counts.mean():
            break
        own = shapely.Polygon(pieces[small].ring)
        others = [i for i in range(len(pieces)) if i != small and counts[i] + counts[small] <= limit
                  and pieces[i].low < pieces[small].high and pieces[small].low < pieces[i].high]
        if not others:
            break
        near = min(others, key=lambda i: own.distance(shapely.Polygon(pieces[i].ring)))
        hull = shapely.union_all([own, shapely.Polygon(pieces[near].ring)]).convex_hull
        joined = Piece(np.array(hull.exterior.coords)[:-1], min(pieces[small].low, pieces[near].low),
                       max(pieces[small].high, pieces[near].high))
        pieces = [joined if i == near else piece for i, piece in enumerate(pieces) if i != small]
    return pieces


def rooms_from_plan(project_dir: Path, centres: np.ndarray) -> list[Piece]:
    """Rooms of the project's own IFC files in cloud coordinates; empty when there are none or they do not fit.

    The frame of a storey (``ortho.json``) maps the cloud to the plan: plan = R (cloud - origin) / units per metre."""
    products, found = Path(project_dir) / "products", []
    for path in sorted((products / "bim").glob("level_*/*.ifc")):
        try:
            frame = json.loads((products / "ortho" / path.parent.name / "ortho.json").read_text(encoding="utf-8"))["frame"]
            found += _spaces(path, np.array(frame["rotation"], float), np.array(frame["origin"], float),
                             float(frame.get("scale") or 1.0))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError):
            return []
    if len(found) < 2:
        return []
    away = np.min([_distances(centres[:, :2], Piece(piece.ring)) for piece in found], axis=0)
    return found if (away < 0.3).mean() > 0.7 else []  # the captures must stand in the rooms


def _spaces(path: Path, rotation: np.ndarray, origin: np.ndarray, scale: float) -> list[Piece]:
    import ifcopenshell
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    model, found = ifcopenshell.open(str(path)), []  # keep the model: its elements do not keep it alive
    for space in model.by_type("IfcSpace"):
        shape = ifcopenshell.geom.create_shape(settings, space).geometry
        corners = np.array(shape.verts, float).reshape(-1, 3)
        xyz = (corners / scale) @ rotation + origin
        triangles = shapely.polygons(xyz[np.array(shape.faces).reshape(-1, 3)][:, :, :2])
        outline = shapely.union_all(shapely.buffer(triangles[shapely.area(triangles) > 1e-6], 1e-4))
        outline = max(shapely.get_parts(outline), key=lambda part: part.area).simplify(0.002)
        found.append(Piece(np.array(outline.exterior.coords)[:-1], float(xyz[:, 2].min()), float(xyz[:, 2].max())))
    return found


def merge_pieces(paths: list[Path], pieces: list[Piece], output: Path) -> list[int]:
    """Keep the splats of every piece whose centre lies in its core and write one PLY; returns the kept counts."""
    parts, first = [], None
    for index, path in enumerate(paths):
        header, data = read_splats(path)
        rest = [line for line in header if not line.startswith(b"element vertex")]
        if first is None:
            first, position = rest, next(i for i, line in enumerate(header) if line.startswith(b"element vertex"))
        elif rest != first:
            raise ValueError(f"{path} was trained with another splat format than {paths[0]}")
        parts.append(np.array(data[owner_of(np.column_stack([data[k] for k in "xyz"]), pieces) == index]))
    total = sum(map(len, parts))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as file:
        file.writelines([*first[:position], b"element vertex %d\n" % total, *first[position:]])
        for part in parts:
            file.write(part.tobytes())
    os.replace(temporary, output)
    return [len(part) for part in parts]
