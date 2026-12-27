# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Split the classified scan into one bounded cloud per storey and one for the outdoor zone (two streaming passes)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import laspy
import numpy as np
from scipy import ndimage

from samcloud.dxf.cancel import CancelToken, ProgressCallback, check_cancel, report_progress
from samcloud.dxf.las_source import Frame, iter_source_chunks
from samcloud.scan_cad.levels import open_air_stations
from samcloud.scan_cad.project import MANIFEST, OUTDOOR, clouds_dir, file_stamp, read_manifest

CHUNK = 5_000_000
CELL_M = 0.25  # plan raster of the storey footprint and of the slab evidence
MARGIN_M = 0.30  # points kept below the floor and above the next floor (slab faces, stairs that arrive)
FOOTPRINT_REACH_M = 1.0  # walls and window reveals lie outside the floor / ceiling cells of their room
CLUTTER_REACH_M = 3.0  # a cluttered room or a stairwell shows its ceiling but no floor
EAVES_CELLS = 5  # narrower ceilings away from a room are eaves and balcony slabs
STRIP_CELLS = 8  # least size of a strip of floor or ceiling between two parts of a storey
RECESS_M = 6.0  # longest stretch of a front that lies farther out than its neighbours in the same line, seen from the room
CORNER_CELLS = 2  # the outside of a side wall, not the neighbour's facade
MIN_FOOTPRINT_M2 = 4.0  # smaller islands are views through windows and reflections
TOP_M = 1.5  # without a storey above and without a ceiling height
# LAS codes that only exist outdoors: seen from inside through a window they are no part of a storey
OUTDOOR_CODES = (2, 3, 5, 6, 9, 11, 14, 72, 73, 74, 75, 77, 81, 82, 84, 91, 95, 151)
# Facade seen from outside: the outer face of the storey's exterior walls, so their thickness is measured
FACADE_CODES = {6: 100, 100: 100, 103: 103, 104: 104}
WALL_CODES = tuple(set(FACADE_CODES.values()))  # all a storey takes from a room nobody scanned: what is seen of the rest is no plan of it


def _zone(chunk: Any) -> np.ndarray:
    names = {str(name).lower() for name in chunk.point_format.dimension_names}
    return np.asarray(chunk["zone"], dtype=np.uint8) if "zone" in names else np.zeros(len(chunk), dtype=np.uint8)


OPEN_AIR_CODES = {102: 73, 107: 77}  # floor and railing of a terrace: paving and fence of the site


def _open_air(chunk: Any, stations: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Zone and LAS codes of a chunk with the points of ``stations`` (indoor by mistake) moved to the outdoor zone."""
    zone, codes = _zone(chunk), np.array(chunk.classification, dtype=np.uint8)
    if stations and "point_source_id" in {str(name).lower() for name in chunk.point_format.dimension_names}:
        moved = np.isin(np.asarray(chunk["point_source_id"]), stations)
        zone = np.where(moved, 2, zone)
        for indoor, site in OPEN_AIR_CODES.items():
            codes[moved & (codes == indoor)] = site
    return zone, codes


def _record(chunk: Any, xyz: np.ndarray, mask: np.ndarray, header: laspy.LasHeader, classes: np.ndarray | None = None) -> laspy.ScaleAwarePointRecord:
    names = {str(name).lower() for name in chunk.point_format.dimension_names}
    record = laspy.ScaleAwarePointRecord.zeros(int(mask.sum()), header=header)
    record.x, record.y, record.z = xyz[mask, 0], xyz[mask, 1], xyz[mask, 2]
    record.classification = np.asarray(chunk.classification if classes is None else classes)[mask]
    for name in ("red", "green", "blue", "instance_id", "point_source_id"):
        if name in names:
            record[name] = np.asarray(chunk[name])[mask]
    return record


def storey_windows(levels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per storey (lowest first) its height window and the slab band above it, local heights."""
    ordered = sorted(levels, key=lambda level: float(level["floor_z"]))
    windows = []
    for index, level in enumerate(ordered):
        floor = float(level["floor_z"])
        ceiling = None if level.get("ceiling_z") is None else float(level["ceiling_z"])
        upper = float(ordered[index + 1]["floor_z"]) if index + 1 < len(ordered) else None
        top = upper if upper is not None else (ceiling if ceiling is not None else floor + 3.0) + TOP_M
        windows.append({"id": level["id"], "name": level["name"], "floor_z": floor, "ceiling_z": ceiling, "upper": upper,
                        "z0": floor - MARGIN_M, "z1": top + MARGIN_M})
    for index, window in enumerate(windows):  # a room through two storeys keeps its ceiling, but no third storey
        window["z1_open"] = windows[index + 1]["z1"] if index + 1 < len(windows) else window["z1"]
    return windows


def _footprint(cells: np.ndarray) -> np.ndarray:
    closed = ndimage.binary_closing(np.pad(cells, 4), iterations=2)
    labels, count = ndimage.label(closed)
    if count:
        sizes = np.bincount(labels.ravel()) * CELL_M * CELL_M
        closed = (sizes >= MIN_FOOTPRINT_M2)[labels] & closed
    return ndimage.binary_fill_holes(closed)[4:-4, 4:-4]


def _straight_out(cells: np.ndarray, metres: float) -> np.ndarray:
    """``cells`` grown along the two plan axes only: nothing past a corner."""
    size = 2 * int(round(metres / CELL_M)) + 1
    return ndimage.binary_dilation(cells, np.ones((size, 1))) | ndimage.binary_dilation(cells, np.ones((1, size)))


def _between(area: np.ndarray) -> np.ndarray:
    """Cells with ``area`` on both sides along a plan axis."""
    result = np.zeros_like(area)
    for axis in (0, 1):
        before = np.logical_or.accumulate(area, axis=axis)
        after = np.flip(np.logical_or.accumulate(np.flip(area, axis), axis=axis), axis)
        result |= before & after
    return result


def _interior(floor: np.ndarray, ceiling: np.ndarray) -> np.ndarray:
    """Plan area of a storey: floor with a ceiling over it, and what shows only one of them (stairs, furniture, sloped ceilings)
    beside that or as wide as a room.  Eaves, balcony slabs and ground seen through a window are neither."""
    roofed = np.pad(floor & ndimage.binary_dilation(ceiling), 4)
    roofed = ndimage.binary_opening(ndimage.binary_closing(roofed, iterations=2))[4:-4, 4:-4]
    seen = floor | ceiling
    wide = ndimage.binary_opening(seen, np.ones((EAVES_CELLS, EAVES_CELLS)))
    area = _footprint(roofed | wide | seen & _straight_out(roofed, CLUTTER_REACH_M))
    area = ndimage.binary_opening(area, np.ones((EAVES_CELLS - 1, EAVES_CELLS - 1))) | roofed & area
    # between two parts of the house a strip is what was seen of rooms nobody scanned, mostly along their windows
    strips, _ = ndimage.label(ndimage.binary_closing(np.pad(seen & ~area & _between(area), 2), np.ones((3, 3)))[2:-2, 2:-2])
    return area | (np.bincount(strips.ravel()) >= STRIP_CELLS)[strips] & (strips > 0)


def _with_walls(interior: np.ndarray) -> np.ndarray:
    """The interior and the walls around it: ``FOOTPRINT_REACH_M`` straight out from its sides, ``CORNER_CELLS`` near its corners.

    Seen through a window or from the street the facade of a terraced house runs on along the neighbours."""
    reach = int(round(FOOTPRINT_REACH_M / CELL_M))
    out = np.zeros_like(interior)
    for line in (np.ones((2 * reach + 1, 1)), np.ones((1, 2 * reach + 1))):
        out |= ndimage.binary_dilation(ndimage.binary_erosion(interior, line.T), line)
    narrow = interior & ~ndimage.binary_opening(interior)  # a niche or passage the core has lost
    out |= ndimage.binary_dilation(interior, np.ones((3, 3)), iterations=CORNER_CELLS) | ndimage.binary_dilation(narrow, iterations=reach)
    recesses = np.zeros_like(out)  # a front runs on past a cavity, a deep sill or clutter when it goes on in the same line on both sides
    outwards, sideways = np.ones((4 * reach + 1, 1)), np.ones((1, int(RECESS_M / CELL_M)))
    for front, line in ((outwards, sideways), (outwards.T, sideways.T)):
        closed = ndimage.binary_closing(np.pad(out, line.size), line)[line.size:-line.size, line.size:-line.size]
        recess = ndimage.binary_opening(ndimage.binary_dilation(interior, front) & closed & ~out, np.ones((1, reach)) if front is outwards else np.ones((reach, 1)))
        recesses |= ndimage.binary_dilation(recess, np.ones((3, 1)) if front is outwards else np.ones((1, 3)))  # with the thickness of its wall
    return out | recesses


def _unscanned_fronts(interiors: list[np.ndarray], footprints: list[np.ndarray], ceilings: list[np.ndarray]) -> list[np.ndarray]:
    """Per storey (lowest first) the outer walls of rooms nobody scanned: outside its footprint, but the rooms have others in a
    storey below and in one above, so they are inside the house.  A neighbour's house, a terrace or the garden has none in one of them;
    over a yard or a light shaft between rooms no storey shows a ceiling."""
    fronts = []
    roofed = ndimage.binary_closing(np.pad(np.logical_or.reduce(ceilings), EAVES_CELLS), np.ones((EAVES_CELLS, EAVES_CELLS)))[EAVES_CELLS:-EAVES_CELLS, EAVES_CELLS:-EAVES_CELLS]
    reach = int(round(FOOTPRINT_REACH_M / CELL_M))
    walls = ndimage.binary_dilation(roofed, np.ones((3, 3)), iterations=reach)
    for index, (interior, footprint) in enumerate(zip(interiors, footprints)):
        below, above = (np.logical_or.reduce(part) if part else np.zeros_like(interior) for part in (interiors[:index], interiors[index + 1:]))
        house = below & above
        for line in (np.ones((int(RECESS_M / CELL_M), 1)), np.ones((1, int(RECESS_M / CELL_M)))):  # clutter hides a part of their floors
            house = house | ndimage.binary_closing(np.pad(house, line.size), line)[line.size:-line.size, line.size:-line.size]
        rooms = ndimage.binary_opening(house & roofed & ~footprint, np.ones((EAVES_CELLS - 1, EAVES_CELLS - 1)))  # not the ragged edge of an outline
        area = interior | footprint | rooms
        inside = ndimage.binary_erosion(np.pad(ndimage.binary_closing(np.pad(area, 2), np.ones((3, 3)))[2:-2, 2:-2], 1), np.ones((3, 3)), iterations=reach)[1:-1, 1:-1]
        fronts.append(_with_walls(interior | rooms) & walls & ~footprint & ~inside)  # not what is seen in there through the windows
    return fronts


def split_key(project: Path, levels: list[dict[str, Any]]) -> str:
    """Digest of what the storey clouds depend on besides the source: this module, the storeys, the stations moved outdoors."""
    heights = sorted((str(level["id"]), *(None if level.get(name) is None else round(float(level[name]), 3) for name in ("floor_z", "ceiling_z"))) for level in levels)
    code = Path(__file__).read_text(encoding="utf-8")  # line endings differ between copies of the program
    return hashlib.sha256(json.dumps([code, heights, open_air_stations(project)]).encode()).hexdigest()


def clouds_state(project: Path, source: Path) -> str:
    """``current``: the storey clouds are what a new split of ``source`` would write; ``old``: the same storeys of the same source,
    split by another version; ``other``: another source or other storeys (they are detected and split again), or no clouds."""
    from samcloud.dxf.state import load_state

    manifest, levels = read_manifest(project), load_state(project).levels
    stored = manifest.get("levels") or {}
    floors = {str(level["id"]): float(level["floor_z"]) for level in levels}
    if (not stored or stored.keys() != floors.keys() or any(abs(float(entry["floor_z"]) - floors[level]) > 0.01 for level, entry in stored.items())
            or not source.is_file() or manifest.get("source_stamp") != file_stamp(source)):
        return "other"
    files = all((clouds_dir(project) / entry["file"]).is_file() for entry in stored.values())
    return "current" if files and manifest.get("split_key") == split_key(project, levels) else "old"


def split_storeys(
    project: Path, source: Path, frame: Frame, levels: list[dict[str, Any]], bounds: tuple[np.ndarray, np.ndarray], *,
    progress: ProgressCallback | None = None, cancel: CancelToken | None = None,
) -> dict[str, Any]:
    """Write ``products/scan_cad/<level>.las`` and ``outdoor.las`` plus the manifest; memory is one chunk and the plan rasters.

    ``bounds``: minimum and maximum of the source in file coordinates."""
    if not levels:
        raise ValueError("A scan without storeys cannot be split")
    if len({str(level["id"]) for level in levels}) != len(levels):
        raise ValueError("Storey ids must be unique")
    corners = np.array([[x, y, z] for x in (bounds[0][0], bounds[1][0]) for y in (bounds[0][1], bounds[1][1]) for z in (bounds[0][2], bounds[1][2])])
    local_corners = frame.to_local(corners)
    lo = local_corners.min(axis=0)[:2] - 2 * CELL_M
    shape = tuple(np.ceil((local_corners.max(axis=0)[:2] + 2 * CELL_M - lo) / CELL_M).astype(int))
    windows = storey_windows(levels)
    open_air = open_air_stations(project)
    floors, ceilings, landings = ([np.zeros(shape, dtype=bool) for _ in windows] for _ in range(3))
    slabs = [np.zeros(shape, dtype=np.int32) for _ in windows]

    for chunk in iter_source_chunks(source, CHUNK, cancel=cancel):
        report_progress(progress, 0.0, "Measuring the storey footprints")
        zone, classes = _open_air(chunk, open_air)
        use = (zone != 2) & ~np.isin(classes, OUTDOOR_CODES)
        local = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[use])
        classes, z = classes[use], local[:, 2]
        cells = np.floor((local[:, :2] - lo) / CELL_M).astype(np.int64)
        for index, window in enumerate(windows):
            for plan, surface in ((floors, (classes == 102) & (np.abs(z - window["floor_z"]) <= 0.15)),
                                  (ceilings, (classes == 101) & (z > window["floor_z"] + 2.0) & (z < window["z1"])),
                                  (landings, (classes == 102) & (z > window["floor_z"] + 0.3) & (z < window["z1"] - MARGIN_M - 0.3))):
                plan[index][cells[surface, 0], cells[surface, 1]] = True
            if window["upper"] is not None:
                low = window["ceiling_z"] if window["ceiling_z"] is not None else window["upper"] - 0.5
                band = np.isin(classes, (101, 102)) & (z > min(low, window["upper"] - 0.2) - 0.1) & (z < window["upper"] + 0.1)
                slabs[index] += np.bincount(cells[band, 0] * shape[1] + cells[band, 1], minlength=shape[0] * shape[1]).reshape(shape).astype(np.int32)
    interiors: list[np.ndarray] = []
    for floor, ceiling, landing in zip(floors[::-1], ceilings[::-1], landings[::-1]):
        if interiors:  # the landings of a stairwell lie below the next storey, a terrace beside it; a sill or step is no landing
            floor = floor | ndimage.binary_opening(landing & interiors[0], np.ones((EAVES_CELLS, EAVES_CELLS)))
        interiors.insert(0, _interior(floor, ceiling))
    footprints = [_with_walls(cells) for cells in interiors]
    fronts = _unscanned_fronts(interiors, footprints, ceilings)
    opened = []
    for index, window in enumerate(windows):  # large part of the storey without a slab above: a double-height room
        void = footprints[index] & ~ndimage.binary_closing(slabs[index] >= 3, iterations=2)
        opened.append(ndimage.binary_opening(void, iterations=2) if window["upper"] is not None else np.zeros(shape, dtype=bool))
        opened[-1] = ndimage.binary_dilation(opened[-1], iterations=4) & void if opened[-1].any() else opened[-1]

    target = clouds_dir(project)
    target.mkdir(parents=True, exist_ok=True)
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales, header.offsets = np.full(3, 0.001), np.floor(np.asarray(bounds[0]))
    header.add_extra_dim(laspy.ExtraBytesParams("instance_id", "uint32"))
    names = [str(window["id"]) for window in windows] + [OUTDOOR]
    writers = {name: laspy.open(target / f".{name}.tmp.las", mode="w", header=header) for name in names}
    counts = dict.fromkeys(names, 0)
    try:
        for chunk in iter_source_chunks(source, CHUNK, cancel=cancel):
            check_cancel(cancel)
            report_progress(progress, 0.5, "Writing the storey clouds")
            xyz = np.column_stack((chunk.x, chunk.y, chunk.z))
            local = frame.to_local(xyz)
            z = local[:, 2]
            cells = np.floor((local[:, :2] - lo) / CELL_M).astype(np.int64)
            zone, codes = _open_air(chunk, open_air)
            outdoor = zone == 2
            facade = outdoor & np.isin(codes, tuple(FACADE_CODES))
            inside = (~outdoor & ~np.isin(codes, OUTDOOR_CODES)) | facade
            storey_codes = codes.copy()
            for code, structural in FACADE_CODES.items():
                storey_codes[facade & (codes == code)] = structural
            for index, window in enumerate(windows):
                low = inside & (z >= window["z0"]) & (z <= window["z1_open"])
                mask = low.copy()
                mask[low] = footprints[index][cells[low, 0], cells[low, 1]] & (
                    (z[low] <= window["z1"]) | (opened[index][cells[low, 0], cells[low, 1]] & ~facade[low]))
                mask[low] |= fronts[index][cells[low, 0], cells[low, 1]] & (z[low] <= window["z1"]) & np.isin(storey_codes[low], WALL_CODES)
                if mask.any():
                    writers[str(window["id"])].write_points(_record(chunk, xyz, mask, header, storey_codes))
                    counts[str(window["id"])] += int(mask.sum())
            if outdoor.any():
                writers[OUTDOOR].write_points(_record(chunk, xyz, outdoor, header, codes))
                counts[OUTDOOR] += int(outdoor.sum())
    finally:
        for writer in writers.values():
            writer.close()
    for name in names:
        os.replace(target / f".{name}.tmp.las", target / f"{name}.las")
    manifest = {
        "source": str(Path(source).resolve()), "source_stamp": file_stamp(source), "open_air_stations": open_air, "split_key": split_key(project, levels),
        "levels": {str(window["id"]): {"file": f"{window['id']}.las", "name": window["name"], "floor_z": window["floor_z"], "points": counts[str(window["id"])],
                                       "footprint_m2": round(float(interiors[index].sum()) * CELL_M**2, 1),
                                       "double_height_m2": round(float((opened[index] & interiors[index]).sum()) * CELL_M**2, 1)} for index, window in enumerate(windows)},
        OUTDOOR: {"file": f"{OUTDOOR}.las", "points": counts[OUTDOOR]},
    }
    temporary = target / f".{MANIFEST}.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, target / MANIFEST)
    report_progress(progress, 1.0, "Storey clouds written")
    return manifest
