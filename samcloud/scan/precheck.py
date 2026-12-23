# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Check E57 files before a project is created::

    python -m samcloud.scan.precheck [--mode auto|static|slam] [--scenes] scan_1.e57 [scan_2.e57 ...]

The form runs this as a separate process, so large files never block the page and a cancelled check ends at once.
Every line of the output is one JSON object with an ``event``: ``inspection`` (headers only),
``progress`` and ``scenes`` (indoor or outdoor per station, reads the points) or ``scenes_unavailable``.
"""

import argparse
import json

import numpy as np

from .import_scan import _collect, _detect_crs
from .inspector import inspect_files
from .views import plan_views
from .visibility import depth_size

_JPEG_BYTES = .16  # per pixel, measured on real imports


def picture_bytes(cameras) -> int:
    """Disk space of the views, depth maps and depth cubes the import writes."""
    total = 0.
    for camera in cameras:
        views = plan_views(camera)
        side = depth_size(views[0].size)
        total += 4 * side ** 2 * (6 + len(views)) + _JPEG_BYTES * sum(view.size ** 2 for view in views)
    return int(total)


def inspect(files, mode: str = "auto", *, tiles: bool = False) -> dict:
    """``inspect_files`` plus the stations of the import, the coordinate system and what the estimate needs.
    ``tiles`` adds the number of SAM3 tiles; it loads torch, so the check of the form leaves it out."""
    result = inspect_files(files, mode)
    result["precheck"] = None
    if not result["importable"]:
        return result
    warnings, points = [], {}
    for file in result["files"]:
        points.update({(file["file"], station["index"]): station for station in file["stations"]})
    try:
        stations, _, pictures = _collect(result, None, warnings)
    except ValueError as error:
        result["errors"].append({"code": "no_usable_images", "detail": str(error)})
        result["importable"] = False
        return result
    listed = []
    for station in stations:
        block = points.get((station["file"], station["scan"]), {})
        listed.append({"index": station["index"], "name": station["name"], "file": station["file"],
                       "label": block.get("label") or station["name"], "points": block.get("point_count"),
                       "images": station["images"]})
    centre = np.median([picture["pose"].translation for picture in pictures], axis=0)
    result["warnings"] = result["warnings"] + warnings
    crs = _detect_crs(result["coordinate_metadata"], centre, result["warnings"])
    result["precheck"] = {"stations": listed, "crs": crs, "images": len(pictures),
                          "picture_bytes": picture_bytes(picture["camera"] for picture in pictures)}
    if tiles:
        from .classify import tile_count

        result["precheck"]["tiles"] = tile_count(picture["camera"] for picture in pictures)
    return result


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description="Check E57 files before the import; prints JSON lines.")
    parser.add_argument("--mode", choices=("auto", "static", "slam"), default="auto")
    parser.add_argument("--scenes", action="store_true", help="also decide indoor or outdoor per station")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(arguments)

    def emit(event: str, **values) -> None:
        print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)

    result = inspect(args.files, args.mode)
    emit("inspection", result=result)
    if not result["importable"]:
        return 0
    if not args.scenes:
        return 0
    try:
        from .scene import detect
    except ImportError as error:
        emit("scenes_unavailable", detail=str(error))
        return 0
    done, total = 0, len(result["precheck"]["stations"])
    emit("progress", done=done, total=total)

    def progress(_text) -> None:
        nonlocal done
        done += 1
        emit("progress", done=min(done, total), total=total)

    try:
        found = detect(args.files, mode=args.mode, images=False, progress=progress)
    except (OSError, RuntimeError, ValueError) as error:
        emit("scenes_unavailable", detail=str(error))
        return 0
    emit("scenes", stations=[{key: station[key] for key in ("index", "scene", "confidence", "reason")}
                             for station in found])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
