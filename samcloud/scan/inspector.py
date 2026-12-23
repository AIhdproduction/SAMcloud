# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Ported from our own project Nomivox, commit 8ad43b41.
"""Header-only E57 inspection. Station and image indices match the reader."""

from collections.abc import Iterable
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pye57.libe57 import E57Exception

from .cameras import pose_status, scan_origin, scan_pose
from .e57_reader import E57Reader
from .input_mode import _bounds, detect_input_mode


def _guid_name(item):
    """Some programs keep the readable station name only in the guid."""
    return item.get("guid", "").partition("/SCANS/")[2].split("/")[0].strip()


def _station_name(item, index):
    return item.get("name", "").strip() or _guid_name(item) or f"Scan {index + 1}"


def _world_bounds(scans, images):
    points = []
    for scan in scans:
        if scan["pose_status"] == "invalid":
            continue
        item = scan["metadata"]
        box = _bounds(scan)
        if box is not None:
            corners = list(product(*zip(*box)))
            points.extend(scan_pose(item).to_world(corners))
        elif scan["pose_status"] == "valid":
            points.append(scan_origin(item))
    if not points:
        points = [scan_origin(image["metadata"]) for image in images if image["pose_status"] == "valid"]
    if not points:
        return None
    return [np.min(points, axis=0).tolist(), np.max(points, axis=0).tolist()]


def _registered(boxes):
    """Allow a chain of adjoining files, even when its endpoints are far apart."""
    if len(boxes) < 2:
        return True
    boxes = np.asarray(boxes, np.float64)
    magnitude = np.max(np.abs(boxes.mean(axis=1)), axis=1)
    if magnitude.max() > 100 * max(100., magnitude.min()):
        return False
    pending = set(range(1, len(boxes)))
    connected = [0]
    while connected and pending:
        low, high = boxes[connected.pop()]
        for index in list(pending):
            other_low, other_high = boxes[index]
            gap = np.maximum(0, np.maximum(low - other_high, other_low - high))
            if np.linalg.norm(gap) <= 50:
                pending.remove(index)
                connected.append(index)
    return not pending


def _read_headers(reader):
    scans, images, by_guid, warnings = [], [], {}, []
    data = reader.vector("data3D")
    for index in range(data.childCount() if data else 0):
        item = reader.scan_metadata(index)
        count = item.pop("points", {}).get("record_count", 0)
        status = pose_status(item.get("pose"))
        scans.append({"index": index, "metadata": item, "record_count": count, "pose_status": status})
        if item.get("guid"):
            by_guid.setdefault(item["guid"], []).append(index)
        if status == "invalid":
            warnings.append({"code": "invalid_scan_pose", "scan": index})

    nodes = reader.vector("images2D")
    for index in range(nodes.childCount() if nodes else 0):
        item = reader.image_metadata(index)
        matches = by_guid.get(item.get("associatedData3DGuid"), [])
        status = pose_status(item.get("pose"))
        usable = status == "valid"
        if usable:
            try:
                reader.image_camera(index)
            except (E57Exception, ValueError, RuntimeError, OSError, SyntaxError, TypeError, Image.DecompressionBombError):
                usable = False
        if not usable:
            warnings.append({"code": "unusable_image", "image": index, "pose_status": status})
        images.append({"index": index, "metadata": item, "pose_status": status, "usable": usable,
                       "association_status": "explicit_guid" if len(matches) == 1 else "uncertain",
                       "scan_index": matches[0] if len(matches) == 1 else None})
    return scans, images, warnings


def _inspect_file(path, mode):
    before = path.stat()
    with E57Reader(path) as reader:
        scans, images, warnings = _read_headers(reader)
        crs = reader.root["coordinateMetadata"].value() if reader.root.isDefined("coordinateMetadata") else ""
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Input changed during inspection")

    detection = detect_input_mode({"scans": scans, "images": images}, mode)
    warnings.extend(detection.pop("warnings"))
    usable = [image for image in images if image["usable"]]
    linked = {image["scan_index"] for image in usable if image["scan_index"] is not None}
    stations = []
    for scan in scans:
        item, index = scan["metadata"], scan["index"]
        origin = scan_origin(item) if scan["pose_status"] == "valid" else None
        stations.append({"file": str(path), "index": index, "name": _station_name(item, index),
                         "label": _guid_name(item) or _station_name(item, index),
                         "point_count": scan["record_count"], "has_image": index in linked,
                         "pose_status": scan["pose_status"],
                         "position": origin.tolist() if origin is not None else None})

    errors = []
    if not any(s["point_count"] for s in stations):
        errors.append({"code": "no_points"})
    if detection["mode"] == "static":
        positioned = [s for s in stations if s["pose_status"] == "valid"]
        if not positioned:
            errors.append({"code": "no_scanner_positions"})
        eligible = any(s["has_image"] and s["point_count"] for s in positioned)
        missing = [s for s in stations if not s["has_image"]]
        if missing:
            warnings.append({"code": "stations_without_image", "stations": missing})
    else:
        # SLAM poses belong to the trajectory, with or without an associated data3D block.
        eligible = bool(usable)
    if not eligible:
        errors.append({"code": "no_usable_images"})
    return {"file": str(path), **detection, "scan_count": len(scans), "image_count": len(images),
            "point_count": sum(s["point_count"] for s in stations), "stations": stations,
            "coordinate_metadata": crs, "bounds": _world_bounds(scans, images),
            "warnings": warnings, "errors": errors, "importable": not errors}


def inspect_files(paths: Iterable[Path | str], mode: str = "auto") -> dict:
    """Inspect headers only. Each input must be importable and the modes must agree."""
    if mode not in ("auto", "static", "slam"):
        raise ValueError("Invalid input mode")
    files = []
    for source in paths:
        path = Path(source).absolute()
        try:
            files.append(_inspect_file(path, mode))
        except (E57Exception, OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            files.append({"file": str(path), "mode": None, "detected_mode": None, "requested": mode,
                          "scan_count": 0, "point_count": 0, "image_count": 0, "stations": [],
                          "coordinate_metadata": "", "bounds": None, "rules": [], "warnings": [],
                          "errors": [{"code": "unreadable_file", "detail": str(error)}], "importable": False})

    def collect(key):
        return [{"file": f["file"], **entry} for f in files for entry in f[key]]

    modes = {f["mode"] for f in files if f["mode"]}
    warnings, errors = collect("warnings"), collect("errors")
    if not files:
        errors.append({"code": "no_files"})
    if len(modes) > 1:
        errors.append({"code": "mixed_modes"})
    if not _registered([f["bounds"] for f in files if f["bounds"] is not None]):
        warnings.append({"code": "files_not_registered"})
    systems = {f["coordinate_metadata"] for f in files if f["coordinate_metadata"]}
    return {"files": files, "mode": modes.pop() if len(modes) == 1 else None, "requested": mode,
            "rules": collect("rules"), "stations": collect("stations"),
            "scan_count": sum(f["scan_count"] for f in files),
            "image_count": sum(f["image_count"] for f in files),
            "point_count": sum(f["point_count"] for f in files),
            "coordinate_metadata": systems.pop() if len(systems) == 1 else "",
            "warnings": warnings, "errors": errors, "importable": not errors}


def write_inspection(project_dir: Path | str, result: dict) -> Path:
    """Atomically publish a UTF-8 inspection report in the project directory.

    The import checks the same files again without the stations and the estimate of the form; those are kept.
    """
    from samcloud.engine.geometry.outdoor_cleanup.cli import write_text_atomic

    path = Path(project_dir) / "scan_inspection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        checked = json.loads(json.dumps(result))  # tuples become lists, as in the stored file
        if all(stored[key] == checked[key] for key in ("mode", "files", "point_count")):
            result = {**{key: stored[key] for key in ("precheck", "estimate") if key in stored}, **result}
    except (OSError, ValueError, KeyError, TypeError):
        pass  # no earlier check, or not one of these files
    write_text_atomic(path, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return path
