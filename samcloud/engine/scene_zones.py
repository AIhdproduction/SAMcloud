# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Join the inside and the outside of one photo capture into one classified cloud.

A capture with both was classified twice: with the indoor classes (cleaned like every indoor project) and with the
outdoor classes.  Every point belongs to the side of the cameras that see it.  Products:

* ``products/classified/classified.ply``: all points, class ids of ``custom.cloud_classes``, ``zone`` 1 inside / 2 outside;
* ``products/scan_cad/interior.ply`` and ``outdoor.ply``: one side each, for the storey plans and the site;
* ``products/scan_cad/clouds.json`` with ``interior`` marks the project as combined."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

INDOOR, OUTDOOR = 1, 2
VOXEL_M = 0.10
CLOSE_M = 0.10  # nothing this near to the point or the camera hides it
NEAR_CAMERAS = 4  # nearest cameras asked per side
COLUMN_M, COVER_BELOW_M = 0.3, 0.3  # a ceiling covers the columns beside it and what ends just above it (wall tops)
OCCLUDERS = (100, 101, 102, 103, 6)  # LAS codes of walls, ceilings, floors, doors, facades (never windows)
CEILING = 101
HULL = (100, 103, 104, 6)  # walls, doors, windows, facades: they close a room ...
HULL_HEIGHT_M = 1.2  # ... where a column holds them over this height
FACADE_CODES = {6: 100, 100: 100}  # the outer face of an exterior wall, seen from outside
WALL_REACH_M = 0.7  # farthest outer face from the inner one
ROOM_CODES = (101, 102)  # ceiling, floor
ROOM_CELL_M = 0.2  # a floor or ceiling is at least five cells wide
ROOM_REACH_M = 1.0  # from its edge to the outer face of the wall, a bay or an unseen strip
ISLAND_CELL_M = 1.0  # plan cells that connect the inside to its cameras ...
ISLAND_DENSITY = 0.1  # ... when they hold this share of the points usual around a camera


def _keys(xyz: np.ndarray, low: np.ndarray, size: float) -> np.ndarray:
    cells = np.floor((xyz - low) / size).astype(np.int64)
    return (cells[:, 0] << 42) + (cells[:, 1] << 21) + cells[:, 2]


def _blocked(points: np.ndarray, camera: np.ndarray, solid: np.ndarray, low: np.ndarray, voxel: float, close: float) -> np.ndarray:
    """Is something solid between each point and its camera?  ``solid``: sorted voxel keys.

    The surface the point lies on does not count: seen at a flat angle the ray runs along it before it gets free."""
    way = camera - points
    length = np.linalg.norm(way, axis=1)
    result, free = np.zeros(len(points), dtype=bool), np.zeros(len(points), dtype=bool)
    if not len(solid):
        return result
    step, far = way / np.maximum(length, 1e-9)[:, None], float(length.max(initial=0.0)) - close
    for distance in np.arange(close, far, voxel * 0.7):
        rows = np.flatnonzero(~result & (length - close > distance))
        if not len(rows):
            break
        keys = _keys(points[rows] + step[rows] * distance, low, voxel)
        found = np.minimum(np.searchsorted(solid, keys), len(solid) - 1)
        hit = solid[found] == keys
        result[rows] = hit & free[rows]
        free[rows] |= ~hit
    return result


def split_zones(xyz: np.ndarray, codes: np.ndarray, cameras: np.ndarray, scenes: np.ndarray, units_per_metre: float = 1.0,
                chunk: int = 200_000) -> np.ndarray:
    """Zone (1 inside, 2 outside) of every point.

    ``codes``: LAS codes, ``cameras``: centres (N, 3), ``scenes``: their zones.  A point belongs to the side that sees it
    without looking through a wall, a window or a door.  Else the nearest camera with a free line of sight decides, and a
    point seen from both sides lies outside when nothing covers it."""
    from scipy.spatial import cKDTree

    if not {INDOOR, OUTDOOR} <= set(np.unique(scenes).tolist()):
        return np.full(len(xyz), int(scenes[0]) if len(scenes) else INDOOR, dtype=np.uint8)
    xyz, cameras = np.asarray(xyz, dtype=np.float64) / units_per_metre, np.asarray(cameras, dtype=np.float64) / units_per_metre
    low = np.minimum(xyz.min(axis=0), cameras.min(axis=0)) - 1.0
    keys, first, inverse = np.unique(_keys(xyz, low, VOXEL_M), return_index=True, return_inverse=True)
    places = xyz[first]
    solid = np.unique(_keys(xyz[np.isin(codes, OCCLUDERS)], low, VOXEL_M))
    hull = _filled_columns(xyz[np.isin(codes, HULL)], low)
    # highest ceiling over each column and its neighbours
    ceiling = xyz[codes == CEILING]
    covers = np.concatenate([ceiling + (dx * COLUMN_M, dy * COLUMN_M, 0.0) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    columns = np.floor((covers[:, :2] - low[:2]) / COLUMN_M).astype(np.int64) @ np.array([1 << 32, 1])
    order = np.lexsort((covers[:, 2], columns))
    last = np.append(np.flatnonzero(np.diff(columns[order])), len(order) - 1) if len(order) else np.empty(0, dtype=int)
    column_keys, column_top = columns[order][last], covers[order][last, 2]

    sides = {side: cameras[scenes == side] for side in (INDOOR, OUTDOOR)}
    trees = {side: cKDTree(centres) for side, centres in sides.items()}
    zone, inner = np.empty(len(places), dtype=np.uint8), np.zeros(len(places), dtype=bool)
    for begin in range(0, len(places), chunk):
        part = places[begin:begin + chunk]
        seen, near, same_room = {}, {}, {}
        for side, tree in trees.items():
            count = min(NEAR_CAMERAS, len(sides[side]))
            distance, index = tree.query(part, k=count)
            distance, index = distance.reshape(len(part), count), index.reshape(len(part), count)
            near[side], best, direct = distance[:, 0], np.full(len(part), np.inf), np.zeros(len(part), dtype=bool)
            for column in range(count):
                open_ = np.flatnonzero(~direct)
                if len(open_):
                    free = open_[~_blocked(part[open_], sides[side][index[open_, column]], solid, low, VOXEL_M, CLOSE_M)]
                    best[free] = np.minimum(best[free], distance[free, column])
                    direct[free] = ~_blocked(part[free], sides[side][index[free, column]], hull, low, VOXEL_M, CLOSE_M)
            seen[side], same_room[side] = best, direct
        both = np.isfinite(seen[INDOOR]) & np.isfinite(seen[OUTDOOR])
        neither = np.isinf(seen[INDOOR]) & np.isinf(seen[OUTDOOR])
        outside = np.where(neither, near[OUTDOOR] < near[INDOOR], seen[OUTDOOR] < seen[INDOOR])
        if len(column_keys):
            column = np.floor((part[:, :2] - low[:2]) / COLUMN_M).astype(np.int64) @ np.array([1 << 32, 1])
            found = np.minimum(np.searchsorted(column_keys, column), len(column_keys) - 1)
            covered = (column_keys[found] == column) & (column_top[found] > part[:, 2] - COVER_BELOW_M)
        else:
            covered = np.zeros(len(part), dtype=bool)
        peeped = np.isinf(seen[INDOOR]) & np.isfinite(seen[OUTDOOR]) & ~same_room[OUTDOOR]  # only through a window
        outside = np.where(peeped, near[OUTDOOR] < near[INDOOR], outside | both & ~covered)
        inner[begin:begin + chunk] = same_room[INDOOR] & ~same_room[OUTDOOR]
        outside &= ~inner[begin:begin + chunk]
        zone[begin:begin + chunk] = np.where(outside, OUTDOOR, INDOOR)
    zone[(zone == INDOOR) & ~_at_a_room(places, inner | (zone == INDOOR) & np.isin(codes[first], ROOM_CODES))] = OUTDOOR
    # second: a strip without any floor must not hold a far island to the rooms
    zone[(zone == INDOOR) & ~_reached_inside(places, zone == INDOOR, sides[INDOOR])] = OUTDOOR
    return zone[inverse.ravel()]


def _filled_columns(points: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Sorted voxel keys of the hull: every column with walls, windows or doors, closed from its lowest to its highest point."""
    if not len(points):
        return np.empty(0, dtype=np.int64)
    cells = np.unique(np.floor((points - low) / VOXEL_M).astype(np.int64), axis=0)  # sorted by column, then height
    first = np.flatnonzero(np.append(True, (np.diff(cells[:, :2], axis=0) != 0).any(axis=1)))
    bottom, top = cells[first, 2], cells[np.append(first[1:], len(cells)) - 1, 2]
    high = (top - bottom) * VOXEL_M >= HULL_HEIGHT_M
    columns, bottom, count = cells[first][high], bottom[high], (top - bottom + 1)[high]
    if not len(columns):
        return np.empty(0, dtype=np.int64)
    filled = np.repeat(columns, count, axis=0)
    filled[:, 2] = np.repeat(bottom, count) + np.arange(len(filled)) - np.repeat(np.cumsum(count) - count, count)
    return np.sort((filled[:, 0] << 42) + (filled[:, 1] << 21) + filled[:, 2])


def _reached_inside(places: np.ndarray, inside: np.ndarray, cameras: np.ndarray) -> np.ndarray:
    """Places whose plan cell hangs together with the cell of a camera inside: specks far out in the garden are no rooms."""
    from scipy.ndimage import binary_dilation, label

    low = np.minimum(places[:, :2].min(axis=0), cameras[:, :2].min(axis=0))
    cells, stand = (np.floor((points[:, :2] - low) / ISLAND_CELL_M).astype(int) for points in (places, cameras))
    counts = np.zeros(np.maximum(cells.max(axis=0), stand.max(axis=0)) + 1, dtype=np.int64)
    np.add.at(counts, tuple(cells[inside].T), 1)
    near = binary_dilation(_mark(counts.shape, stand), np.ones((3, 3)))
    typical = np.median(counts[near & (counts > 0)]) if (near & (counts > 0)).any() else 0.0
    regions, _ = label((counts >= ISLAND_DENSITY * typical) & (counts > 0) | near)
    return np.isin(regions, np.unique(regions[near]))[tuple(cells.T)]


def _at_a_room(places: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Places over, under or right beside a floor, a ceiling or what fills a room (``level``): the front of the house next
    door, seen along the own one, has none.  Fronts, sills and lintels are too narrow to count; without any every place passes."""
    from scipy.ndimage import binary_closing, binary_dilation, binary_opening

    reach = int(round(ROOM_REACH_M / ROOM_CELL_M))
    cells = np.floor((places[:, :2] - places[:, :2].min(axis=0)) / ROOM_CELL_M).astype(int) + reach + 1
    rooms = np.zeros(cells.max(axis=0) + reach + 2, dtype=bool)
    rooms[tuple(cells[level].T)] = True
    rooms = binary_opening(binary_closing(rooms, np.ones((3, 3))), np.ones((5, 5)))
    if not rooms.any():
        return np.ones(len(places), dtype=bool)
    grid = np.hypot(*np.mgrid[-reach:reach + 1, -reach:reach + 1]) <= reach
    return binary_dilation(rooms, grid)[tuple(cells.T)]


def _mark(shape: tuple[int, ...], cells: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(cells.T)] = True
    return mask


def outer_faces(xyz: np.ndarray, codes: np.ndarray, zone: np.ndarray, units_per_metre: float) -> np.ndarray:
    """Outside points that are the outer face of a wall whose inner face was seen: the storey plan measures one wall of the
    right thickness from both, instead of a second wall beside it."""
    from scipy.spatial import cKDTree

    result = np.zeros(len(xyz), dtype=bool)
    inner = np.flatnonzero((zone == INDOOR) & (codes == 100))
    outer = np.flatnonzero((zone == OUTDOOR) & np.isin(codes, tuple(FACADE_CODES)))
    if len(inner) and len(outer):
        distance, _ = cKDTree(xyz[inner]).query(xyz[outer], distance_upper_bound=WALL_REACH_M * units_per_metre, workers=-1)
        result[outer] = np.isfinite(distance)
    return result


def _write_ply(path: Path, vertex: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement

    temporary = path.with_name(f".{path.name}.tmp")
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(temporary))
    os.replace(temporary, path)


def _camera_zones(model: Path, scenes: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Centres and zones of the cameras of a COLMAP model; cameras without a known side are left out."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(str(model))
    centres, zones = [], []
    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.image(image_id)
        side = scenes.get(image.name.replace("\\", "/"))
        if side in ("indoor", "outdoor"):
            centres.append(image.projection_center())
            zones.append(INDOOR if side == "indoor" else OUTDOOR)
    return np.asarray(centres, dtype=float).reshape(-1, 3), np.asarray(zones, dtype=np.uint8)


def join_zones(project: Path, classified: Path, outdoor_cloud: Path, model: Path, scenes: dict[str, str],
               units_per_metre: float) -> dict[str, Any]:
    """Write the combined cloud and its two sides (module docstring); returns the counts for the report."""
    from samcloud.classification.custom import load_project_classes, cloud_classes
    from samcloud.engine.ply_io import read_vertex_array
    from samcloud.scan_cad.project import MANIFEST, clouds_dir, file_stamp

    project, classified = Path(project), Path(classified)
    centres, zones = _camera_zones(model, scenes)
    if not (zones == INDOOR).any() or not (zones == OUTDOOR).any():
        raise ValueError("The camera model has no cameras on one of the two sides")
    own = load_project_classes(project)["las_codes"]
    clouds = {INDOOR: np.asarray(read_vertex_array(classified)), OUTDOOR: np.asarray(read_vertex_array(outdoor_cloud))}
    codes = {side: _codes(cloud["scalar_class"], own[name]) for (side, cloud), name in zip(clouds.items(), ("indoor", "outdoor"))}
    xyz = np.concatenate([np.column_stack([cloud[axis] for axis in "xyz"]) for cloud in clouds.values()])
    joined = np.concatenate(list(codes.values()))
    zone = split_zones(xyz, joined, centres, zones, units_per_metre)
    split = len(clouds[INDOOR])
    side_of = np.repeat((INDOOR, OUTDOOR), (split, len(xyz) - split))
    used = zone == side_of  # every place exists in both clouds: once with the classes of its own side
    faces = np.zeros(len(xyz), dtype=bool)
    faces[used] = outer_faces(xyz[used], joined[used], zone[used], units_per_metre)
    keep = {INDOOR: zone[:split] == INDOOR, OUTDOOR: zone[split:] == OUTDOOR}

    target = clouds_dir(project)
    target.mkdir(parents=True, exist_ok=True)
    manifest = {"interior": "interior.ply", "levels": {}, "outdoor": {"file": "outdoor.ply", "points": int(keep[OUTDOOR].sum())}}
    _write_manifest(target / MANIFEST, manifest)  # from here on the ids of the project hold the classes of both sides
    merged = cloud_classes(project)["las_codes"]["indoor"]
    ids = np.zeros(256, dtype=np.uint8)
    ids[np.asarray(merged)[::-1]] = np.arange(len(merged))[::-1]
    inside = clouds[INDOOR][keep[INDOOR]]
    layout = [(name, inside.dtype[name]) for name in inside.dtype.names if name != "zone"] + [("zone", "u1")]
    parts = []
    for side, cloud in clouds.items():
        rows = cloud[keep[side]]
        part = np.zeros(len(rows), dtype=layout)
        for name, _kind in layout[:-1]:
            if name in rows.dtype.names:
                part[name] = rows[name]
        if side == OUTDOOR:
            part["scalar_class"] = ids[codes[side][keep[side]]]
        part["zone"] = side
        parts.append(part)
    walls = _write_sides(target, *parts, faces[split:][keep[OUTDOOR]], ids[100])
    _write_ply(classified, np.concatenate(parts))
    _write_manifest(target / MANIFEST, {**manifest, "source": str(classified.resolve()), "source_stamp": file_stamp(classified),
                                        "units_per_metre": units_per_metre})
    return {"indoor_points": int(len(parts[0])), "outdoor_points": int(len(parts[1])), "outer_wall_points": walls,
            "indoor_cameras": int((zones == INDOOR).sum()), "outdoor_cameras": int((zones == OUTDOOR).sum())}


def _write_sides(target: Path, inside: np.ndarray, outside: np.ndarray, faces: np.ndarray, wall_id: int) -> int:
    """Write both sides; the outer wall ``faces`` of ``outside`` also belong to the inside.  Returns their number."""
    walls = outside[faces].copy()
    walls["scalar_class"] = wall_id
    _write_ply(target / "interior.ply", np.concatenate((inside, walls)))
    _write_ply(target / "outdoor.ply", outside)
    return int(len(walls))


def can_refresh_zones(project: Path) -> bool:
    """Does the changed classified cloud still say which side every point belongs to?"""
    try:
        with (Path(project) / "products" / "classified" / "classified.ply").open("rb") as file:
            header = file.read(4096).split(b"end_header")[0]
    except OSError:
        return False
    return any(line.split()[-1:] == [b"zone"] for line in header.splitlines() if line.startswith(b"property"))


def refresh_zones(project: Path) -> bool:
    """Write both sides again from a classified cloud that was rewritten later (turned upright, copied); False when they are
    current.  A newly classified cloud has no sides yet: refused, never measured as a whole."""
    from samcloud.classification.custom import cloud_classes
    from samcloud.engine.ply_io import read_vertex_array
    from samcloud.scan_cad.project import MANIFEST, OutdatedZones, clouds_dir, file_stamp, is_combined, read_manifest, zones_current

    if not is_combined(project) or zones_current(project):
        return False
    manifest, classified = read_manifest(project), Path(project) / "products" / "classified" / "classified.ply"
    if not can_refresh_zones(project) or not manifest.get("units_per_metre"):
        raise OutdatedZones("The point cloud was classified again without splitting it into inside and outside. Start the classification again.")
    stamp, cloud = file_stamp(classified), np.array(read_vertex_array(classified))
    table = cloud_classes(project)["las_codes"]["indoor"]
    codes, xyz = _codes(cloud["scalar_class"], table), np.column_stack([cloud[axis] for axis in "xyz"])
    faces = outer_faces(xyz, codes, cloud["zone"], float(manifest["units_per_metre"]))
    _write_sides(clouds_dir(project), cloud[cloud["zone"] == INDOOR], cloud[cloud["zone"] == OUTDOOR],
                 faces[cloud["zone"] == OUTDOOR], list(table).index(100))
    _write_manifest(clouds_dir(project) / MANIFEST, {**manifest, "source": str(classified.resolve()), "source_stamp": stamp})
    return True


def _codes(ids: np.ndarray, table: list[int]) -> np.ndarray:
    """LAS codes of class ids; unknown and never classified points are 1."""
    codes = np.ones(256, dtype=np.uint8)
    codes[:len(table)] = table
    return codes[np.asarray(ids, dtype=np.uint8)]


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def forget_zones(project: Path) -> None:
    """The capture is no longer combined: nothing may read the sides of an earlier run."""
    from samcloud.scan_cad.project import MANIFEST, clouds_dir, is_combined

    if is_combined(project):
        _write_manifest(clouds_dir(project) / MANIFEST, {})
