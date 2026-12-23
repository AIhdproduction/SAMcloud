# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Split the classified scan into one bounded cloud per storey and one for the outdoor zone (two streaming passes)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import laspy
import numpy as np
from scipy import ndimage

from samcloud.dxf.cancel import CancelToken, ProgressCallback, check_cancel, report_progress
from samcloud.dxf.las_source import Frame, iter_source_chunks
from samcloud.scan_cad.project import MANIFEST, OUTDOOR, clouds_dir, file_stamp

CHUNK = 5_000_000
CELL_M = 0.25  # plan raster of the storey footprint and of the slab evidence
MARGIN_M = 0.30  # points kept below the floor and above the next floor (slab faces, stairs that arrive)
FOOTPRINT_REACH_M = 1.0  # walls and window reveals lie outside the floor / ceiling cells of their room
MIN_FOOTPRINT_M2 = 4.0  # smaller islands are views through windows and reflections
TOP_M = 1.5  # without a storey above and without a ceiling height
# LAS codes that only exist outdoors: seen from inside through a window they are no part of a storey
OUTDOOR_CODES = (2, 3, 5, 6, 9, 11, 14, 72, 73, 74, 75, 77, 81, 82, 84, 91, 95, 151)
# Facade seen from outside: the outer face of the storey's exterior walls, so their thickness is measured
FACADE_CODES = {6: 100, 100: 100, 103: 103, 104: 104}


def _zone(chunk: Any) -> np.ndarray:
    names = {str(name).lower() for name in chunk.point_format.dimension_names}
    return np.asarray(chunk["zone"], dtype=np.uint8) if "zone" in names else np.zeros(len(chunk), dtype=np.uint8)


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
    rooms = [np.zeros(shape, dtype=bool) for _ in windows]
    slabs = [np.zeros(shape, dtype=np.int32) for _ in windows]

    for chunk in iter_source_chunks(source, CHUNK, cancel=cancel):
        report_progress(progress, 0.0, "Measuring the storey footprints")
        indoor = _zone(chunk) != 2
        classes = np.asarray(chunk.classification, dtype=np.uint8)
        use = indoor & ~np.isin(classes, OUTDOOR_CODES)
        local = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z))[use])
        classes, z = classes[use], local[:, 2]
        cells = np.floor((local[:, :2] - lo) / CELL_M).astype(np.int64)
        for index, window in enumerate(windows):
            surface = ((classes == 102) & (np.abs(z - window["floor_z"]) <= 0.15)) | (
                (classes == 101) & (z > window["floor_z"] + 2.0) & (z < window["z1"]))
            rooms[index][cells[surface, 0], cells[surface, 1]] = True
            if window["upper"] is not None:
                low = window["ceiling_z"] if window["ceiling_z"] is not None else window["upper"] - 0.5
                band = np.isin(classes, (101, 102)) & (z > min(low, window["upper"] - 0.2) - 0.1) & (z < window["upper"] + 0.1)
                slabs[index] += np.bincount(cells[band, 0] * shape[1] + cells[band, 1], minlength=shape[0] * shape[1]).reshape(shape).astype(np.int32)
    interiors = [_footprint(cells) for cells in rooms]
    footprints = [ndimage.binary_dilation(cells, iterations=int(round(FOOTPRINT_REACH_M / CELL_M))) for cells in interiors]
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
            outdoor = _zone(chunk) == 2
            codes = np.asarray(chunk.classification, dtype=np.uint8)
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
                if mask.any():
                    writers[str(window["id"])].write_points(_record(chunk, xyz, mask, header, storey_codes))
                    counts[str(window["id"])] += int(mask.sum())
            if outdoor.any():
                writers[OUTDOOR].write_points(_record(chunk, xyz, outdoor, header))
                counts[OUTDOOR] += int(outdoor.sum())
    finally:
        for writer in writers.values():
            writer.close()
    for name in names:
        os.replace(target / f".{name}.tmp.las", target / f"{name}.las")
    manifest = {
        "source": str(Path(source).resolve()), "source_stamp": file_stamp(source),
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
