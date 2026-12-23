# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stations and panoramas of a laser scan for the camera markers of the viewer.

A panorama is only shown when every one of its views has a valid privacy mask: persons, screens and licence plates are
pixelated, or there is no picture at all.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

FULL_SIZE = 4096  # pixels, width of an opened panorama


def is_scan(project: Path) -> bool:
    return (Path(project) / "products" / "scan_views.json").is_file()


def _views(project: Path) -> dict:
    return json.loads((project / "products" / "scan_views.json").read_text(encoding="utf-8"))


def station_payload(project: Path) -> dict[str, object]:
    """One record per panorama and per station without one, in the local frame of the viewer cloud."""
    views = _views(project)
    try:
        summary = json.loads((project / "reports" / "classification_summary.json").read_text(encoding="utf-8"))
        counts = summary.get("stations") or {}
    except (OSError, ValueError, AttributeError):
        counts = {}
    stations = {station["index"]: station for station in views["stations"]}
    slam, records = views["mode"] == "slam", []

    def add(station: dict, position, image: int | None, name: str) -> None:
        points = counts.get(str(station["index"])) or {}
        records.append({
            "id": None if image is None else f"panorama-{image}", "image_name": name, "source_name": name or station.get("label") or station["name"],
            "position": [float(value) for value in position], "direction": [0., 0., 1.], "index": len(records),
            "station": True, "scene": station["scene"], "points": points.get("points", 0),
            "unknown_share": points["unknown"] / points["points"] if points.get("points") else None})

    for panorama in views["panoramas"]:
        add(stations[panorama["station"]], panorama["centre"], panorama["number"], str(panorama["name"]))
    shown = {panorama["station"] for panorama in views["panoramas"]}
    for number, station in stations.items():
        if number not in shown and station.get("local_position") and str(number) in counts:
            add(station, station["local_position"], None, "")
    return {"model": "scan", "path_available": slam and len(records) > 1, "is_panorama": True, "scan": True,
            "full_size": FULL_SIZE, "cameras": records}


@lru_cache(maxsize=2)
def _renderer(width: int):
    """Keeps the pixel map of the last widths (thumbnail and opened panorama)."""
    from samcloud.share.photos import PhotoRenderer

    return PhotoRenderer(width)


def panorama_picture(project: Path, camera_id: str, width: int) -> np.ndarray:
    """BGR picture of a station, pixelated like a shared photo; ``FileNotFoundError`` when a view has no valid mask."""
    from samcloud.share.photos import private_photo, scan_shots

    shot = next((s for s in scan_shots(Path(project)) if f"panorama-{int(s.sort_key)}" == camera_id), None)
    if shot is None:
        raise FileNotFoundError("Camera image not found")
    width = max(64, min(FULL_SIZE, int(width)))
    try:
        picture = private_photo(Path(project), shot, _renderer(width))
    except (OSError, ValueError) as error:
        raise FileNotFoundError("The scan image cannot be shown safely") from error
    if picture is None:
        raise FileNotFoundError("The scan image has no valid privacy mask")
    scale = min(1., width / picture.shape[1])
    return picture if scale == 1 else cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
