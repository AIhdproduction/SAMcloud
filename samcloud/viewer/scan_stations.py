# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stations and panoramas of a laser scan for the camera markers of the viewer.

A panorama is only shown when every one of its views has a valid privacy mask: persons are pixelated, or there is no
picture at all.
"""

from __future__ import annotations

import json
import math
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


def panorama_picture(project: Path, camera_id: str, width: int) -> np.ndarray:
    """BGR picture of a station with pixelated persons; ``FileNotFoundError`` when a view has no valid mask."""
    from samcloud.assistant.visual.privacy_masks import privacy_image
    from samcloud.scan.cameras import Camera
    from samcloud.scan.views import plan_views

    project, views = Path(project), _views(Path(project))
    entry = next((p for p in views["panoramas"] if f"panorama-{p['number']}" == camera_id), None)
    if entry is None:
        raise FileNotFoundError("Camera image not found")
    width = max(64, min(FULL_SIZE, int(width)))
    faces = []
    for name in entry["images"]:
        path = project / "products" / "dense" / "images" / name
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        image = None if image is None else privacy_image(project, path, image)
        if image is None:
            raise FileNotFoundError("The scan image has no valid privacy mask")
        side = min(len(image), width if len(entry["images"]) == 1 else math.ceil(width / 3))
        faces.append(cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA))
    if len(faces) == 1:
        return faces[0]
    height = width // 2
    longitude = np.pi * (1 - 2 * (np.arange(width) + .5) / width)
    latitude = np.pi * (.5 - (np.arange(height) + .5) / height)[:, None]
    rays = np.stack(np.broadcast_arrays(np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                                        np.sin(latitude)), axis=-1)
    picture = np.zeros((height, width, 3), np.uint8)
    camera = Camera(entry["camera"]["kind"], entry["camera"]["params"])
    for view, face in zip(plan_views(camera, views["view_plan"]), faces):
        x, y, z = np.moveaxis(rays @ view.rotation, -1, 0)  # right, down, forward
        reach = math.tan(math.radians(view.fov) / 2) * z
        inside = (z > 1e-6) & (np.abs(x) <= reach) & (np.abs(y) <= reach)
        scale = np.divide(len(face) / 2, reach, out=np.zeros_like(z), where=inside)
        part = cv2.remap(face, (x * scale + len(face) / 2 - .5).astype(np.float32),
                         (y * scale + len(face) / 2 - .5).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        picture[inside] = part[inside]
    return picture
