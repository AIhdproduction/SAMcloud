# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Optional, privacy-masked views for indoor dossiers. Only the images leave the renderer."""

from __future__ import annotations

import logging
import math
import tempfile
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
         encode: Callable[[np.ndarray], bytes]) -> dict[str, dict[str, bytes]]:
    """One worker for the whole batch. Missing entries (busy, timed out or unmasked) can be retried."""
    from samcloud.assistant.review_tools_rooms import _room_polygon_m

    def remaining() -> float:
        return 1800 if deadline is None else deadline - time.monotonic()

    results: dict[str, dict[str, bytes]] = {}
    if remaining() < 1 or not splat_view.RENDER_LOCK.acquire(blocking=False):
        return results
    try:
        if splat_view._gpu_busy():
            return results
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
        with tempfile.TemporaryDirectory(prefix=splat_view.TEMP_PREFIX) as folder:
            paths = splat_view._renderer().render_views(adapter.project, [row[2] for row in requests], Path(folder),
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
        for key, count in expected.items():
            if rendered.get(key) or checked.get(key, 0) >= count:
                results[key] = rendered.get(key, {})
    finally:
        splat_view.RENDER_LOCK.release()
    return results
