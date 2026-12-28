# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Optional, privacy-masked views for indoor dossiers. Only the images leave the renderer."""

from __future__ import annotations

import logging
import math
import shutil
import time
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np

from samcloud.assistant import splat_view
from samcloud.assistant.dossier.adapters import Adapter, Item

LOGGER = logging.getLogger(__name__)


def stamp(project: Path) -> tuple[str, int, int] | None:
    """The renderer checks the photo source and the selected splat, including stale products."""
    if splat_view.unavailable(project):
        return None
    path = splat_view._renderer().finished_splat(project)
    if path is None:
        return None
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def useful(rgb: np.ndarray) -> bool:
    """The target is centred. Require contrast and sharp edges there, even when the borders are detailed."""
    import cv2

    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        return False
    centre = cv2.cvtColor(rgb[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_RGB2GRAY)
    return float(centre.std()) >= 12 and float(np.mean(np.abs(cv2.Laplacian(centre, cv2.CV_32F)) > 12)) >= 0.015


def _cameras(adapter: Adapter, item: Item, rooms: list[Any]):
    from shapely.geometry import LineString

    main = item.main_axis
    if main is None or item.z is None:
        return
    _, axis, width = main
    centre = np.asarray(item.polygon().centroid.coords[0])
    target = np.array([*centre, sum(item.z) / 2])
    distance = max(1.2, width * 1.1, (item.z[1] - item.z[0]) * 1.4)
    eye_z = min(1.6, (splat_view._ceiling_m(adapter.model) or 2.5) - 0.2)
    normal = np.array([-axis[1], axis[0]])
    for label, angles in (("front", (0,)), ("oblique", (35, -35))):
        for scale, angle, sign in product((1.0, 0.7, 0.5), angles, (1, -1)):
            radians = math.radians(angle)
            direction = sign * (math.cos(radians) * normal + math.sin(radians) * axis)
            eye = np.array([*(centre + distance * scale * direction), eye_z])
            # Stay in one room up to the near face of the target, never looking through a partition.
            ray = LineString([eye[:2], centre + max(0.25, item.thickness or 0) * direction])
            if not any(room.covers(ray) for room in rooms):
                continue
            view, near = splat_view.camera_for(adapter.project, adapter.model, eye, target, splat_view.FOV_DEG, outdoor=False)
            if near <= splat_view.FAR_FROM_PHOTOS_M["indoor"]:
                yield label, view
                break


def draw(adapter: Adapter, items: list[Item], deadline: float | None,
         encode: Callable[[np.ndarray], bytes]) -> dict[str, dict[str, bytes]] | None:
    """One worker for the whole batch. Returns None when the renderer is busy; empty dict on timeout/failure."""
    from samcloud.assistant.review_tools_rooms import _room_polygon_m

    def remaining() -> float:
        return 1800 if deadline is None else deadline - time.monotonic()

    results: dict[str, dict[str, bytes]] = {}
    if remaining() < 1:
        return results
    if not splat_view.RENDER_LOCK.acquire(blocking=False):
        return None
    try:
        if splat_view._gpu_busy():
            return None
        rooms = [room for obj in adapter.model.rooms if (room := _room_polygon_m(adapter.model, obj)) is not None]
        requests = []
        expected: dict[str, int] = {}
        for item in items:
            if remaining() < 1:
                return results
            count = 0
            try:
                for label, view in _cameras(adapter, item, rooms):
                    requests.append((item.id, label, splat_view.camera_request(view, f"view_{len(requests)}")))
                    count += 1
            except Exception as error:  # one unusable camera must not cost the rest of the batch
                LOGGER.info("No splat camera for %s (%s)", item.id, type(error).__name__)
            expected[item.id] = count
        if remaining() < 1:
            return results
        if not requests:
            return {key: {} for key in expected}
        rendered: dict[str, dict[str, bytes]] = {}
        checked: dict[str, int] = {}
        folder = splat_view._drawing_folder()
        try:
            paths = splat_view._renderer().render_views(adapter.project, [row[2] for row in requests], folder,
                                                        timeout_s=remaining())
            for (key, label, _), path in zip(requests, paths):
                if remaining() <= 0:
                    break
                try:
                    image = splat_view._private(adapter.project, path)
                    if image is not None and remaining() > 0:
                        checked[key] = checked.get(key, 0) + 1
                        if useful(image):
                            data = encode(image)
                            if data:
                                rendered.setdefault(key, {})[label] = data
                except Exception as error:
                    LOGGER.info("Splat view withheld for %s (%s)", key, type(error).__name__)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        for key, count in expected.items():
            if rendered.get(key) or checked.get(key, 0) >= count:
                results[key] = rendered.get(key, {})
    finally:
        splat_view.RENDER_LOCK.release()
    return results


def combine_views(views: list[tuple[str, bytes]], *, quality: int = 72) -> bytes:
    """Place an object's splat views side by side at equal height with short labels in one JPEG."""
    import cv2

    decoded: list[tuple[str, np.ndarray]] = []
    for label, data in views:
        if not data:
            continue
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            decoded.append((str(label), image))
    if not decoded:
        return b""
    target_h = max(image.shape[0] for _, image in decoded)
    bar_h, gap_w = 24, 4
    panels: list[np.ndarray] = []
    for index, (label, image) in enumerate(decoded):
        h, w = image.shape[:2]
        if h != target_h:
            new_w = max(1, round(w * target_h / float(h)))
            interp = cv2.INTER_AREA if target_h < h else cv2.INTER_LINEAR
            image = cv2.resize(image, (new_w, target_h), interpolation=interp)
        bar = np.full((bar_h, image.shape[1], 3), 30, dtype=np.uint8)
        cv2.putText(bar, label[:24], (8, bar_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        panel = np.vstack((bar, image))
        if index > 0:
            panels.append(np.full((panel.shape[0], gap_w, 3), 24, dtype=np.uint8))
        panels.append(panel)
    combined = np.hstack(panels)
    ok, encoded = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return encoded.tobytes() if ok else b""
