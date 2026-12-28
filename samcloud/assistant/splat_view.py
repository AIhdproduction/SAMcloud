# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``splat_view``: a picture of the project's Gaussian splat from any place, as evidence for the review.

A photo shows an element only from where a camera stood; the splat shows it from everywhere.  The tool is offered only
when the project has a current splat and this computer can draw it (:func:`unavailable`).  The splat lives in the frame of
the photo cameras, so model coordinates take the same way as for ``element_photos``.  A picture goes through the same
privacy masks as a photo (persons, screens, number plates; without a mask it is withheld), needs the same photo consent
(``images_allowed``) and counts as a photo call and picture.  A busy graphics card or a failed drawing is a message to the
agent, never the end of the review."""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)
RENDER_LOCK = threading.Lock()
TEMP_PREFIX = "samcloud_splat_view_"

TOOL = "splat_view"
MAX_VIEWS_PER_TURN = 6
WIDTH, HEIGHT = 1024, 768
FOV_DEG = 65.0
FAR_FROM_PHOTOS_M = {"indoor": 3.0, "outdoor": 30.0}  # from the nearest photo camera: the splat gets poor there
MIN_FREE_GB = 8.0  # the picture and, after it, the privacy masks
BUSY_PERCENT = 40.0  # another job computes on the card
DISTANCE_M = {"indoor": (0.5, 12.0), "outdoor": (2.0, 200.0)}
_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "element_id": {"type": "string", "description": "Look at this element (or give target)."},
        "target": {**_POINT, "description": "Point to look at. Indoor [x, y, z above the floor]; outdoor [e, n, height]."},
        "position": {**_POINT, "description": "Where to stand, same coordinates. Default: chosen for the element."},
        "from_deg": {"type": "number", "description": "Without position: side to look from, degrees counter-clockwise from +x / east."},
        "distance_m": {"type": "number"},
        "fov_deg": {"type": "number", "minimum": 20, "maximum": 100},
    },
    "additionalProperties": False,
}
DESCRIPTION = ("Picture of the 3D splat of this place from any position: use it when no photo shows an element from the "
               "needed side. Stand where photos were taken: views inside rooms are clear, very near walls get soft. Indoors stay below "
               "the ceiling (from above the building the picture is only fog); for a view from above stand just under it. A blurred "
               "or empty splat picture is never evidence to delete or move something: the point cloud and the photos decide.")


def _renderer() -> Any:
    from samcloud.splat import render_views  # only in installations with the splat renderer

    return render_views


def unavailable(project: Path | str | None) -> str:
    """Why no splat picture can be drawn for this project; empty when it can."""
    if project is None:
        return "no project"
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return "GPU rendering is not available"
    try:
        renderer = _renderer()
        if renderer.finished_splat(project) is None:
            return "the project has no current splat"
        from samcloud.splat import trainer

        return "" if trainer.usable("gsplat")["ok"] else "gsplat is not installed on this computer or cannot draw"
    except Exception as error:  # noqa: BLE001 - optional evidence
        LOGGER.info("assistant: splat views unavailable (%s)", type(error).__name__)
        return "splat pictures are not available in this installation"


def _gpu_busy() -> str:
    """Never disturb another job on the card: what keeps it busy, or empty."""
    from samcloud.core.gpu_memory import nvidia_smi

    for _sample in range(3):
        rows = nvidia_smi("memory.free,utilization.gpu")
        if not rows:
            return "the state of the graphics card is unknown"
        free, load = rows[0][0] / 1024.0, rows[0][1]
        if free < MIN_FREE_GB:
            return f"only {free:.1f} GB of graphics memory are free ({MIN_FREE_GB:.0f} GB needed)"
        if load <= BUSY_PERCENT:
            return ""
        time.sleep(0.5)
    return "the graphics card is computing something else"


def _element_frame(ctx: Any, element_id: str, outdoor: bool) -> tuple[np.ndarray, float, float, float] | None:
    """(centre x / y, low, high, largest size) of an element in tool coordinates."""
    model = ctx.proposal.plan
    if outdoor:
        from samcloud.assistant.domains.outdoor_edits import find_element
        from samcloud.assistant.domains.outdoor_scene import origin_offset
        from samcloud.assistant.domains.outdoor_selection import element_rings, element_z_range

        element = find_element(model, element_id)
        rings = [ring for ring in element_rings(element) if len(ring) >= 3] if element is not None else []
        heights = element_z_range(model, element) if rings else None
        if heights is None:
            return None
        points = np.vstack([np.asarray(ring, dtype=float)[:, :2] for ring in rings]) + np.asarray(origin_offset(model)[:2], dtype=float)
    else:
        from samcloud.assistant.domains.indoor import height_range, outline_ring
        from samcloud.assistant.edits import find_element

        found = find_element(model, element_id)
        ring = outline_ring(model, found[0], element_id) if found else None
        if not ring:
            return None
        points = np.asarray(ring, dtype=float)[:, :2]
        floor = float(model.floor_z) / float(model.units_per_metre or 1.0)
        found_range = height_range(model, found[0], element_id)
        heights = (found_range[0] - floor, found_range[1] - floor) if found_range else (0.0, 2.4)
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) / 2.0, float(heights[0]), float(heights[1]), float(max(*(high - low), heights[1] - heights[0]))


def _room_eye(plan: Any, target: np.ndarray) -> np.ndarray | None:
    """Eye height in the middle of the nearest room: a place that is never inside a wall."""
    from shapely.geometry import Point

    from samcloud.assistant.review_tools_rooms import _room_polygon_m

    point = Point(target[:2])
    rooms = [polygon for room in plan.rooms if (polygon := _room_polygon_m(plan, room)) is not None and not polygon.is_empty]
    for polygon in sorted(rooms, key=lambda item: item.distance(point)):
        inside = polygon.representative_point()
        if inside.distance(point) >= 0.8:
            return np.asarray([inside.x, inside.y, 1.6])
    return None


def camera_points(ctx: Any, arguments: dict[str, Any], outdoor: bool) -> tuple[np.ndarray, np.ndarray]:
    """(eye, target) in tool coordinates (indoor plan metres above the floor, outdoor LV95 / LN02)."""
    frame = None
    if arguments.get("element_id"):
        frame = _element_frame(ctx, str(arguments["element_id"]), outdoor)
        if frame is None:
            raise ValueError(f"there is no element {arguments['element_id']!r} with an outline")
    if arguments.get("target") is not None:
        target = np.asarray(arguments["target"], dtype=float)
    elif frame is not None:
        target = np.asarray([*frame[0], (frame[1] + frame[2]) / 2.0])
    else:
        raise ValueError("give element_id or target")
    if arguments.get("position") is not None:
        eye = np.asarray(arguments["position"], dtype=float)
    else:
        size = frame[3] if frame is not None else 1.5
        near, far = DISTANCE_M["outdoor" if outdoor else "indoor"]
        distance = min(far, max(near, float(arguments.get("distance_m") or (max(8.0, 1.6 * size) if outdoor else max(1.8, 1.2 * size)))))
        eye = None
        if not outdoor and arguments.get("from_deg") is None and arguments.get("distance_m") is None:
            eye = _room_eye(ctx.proposal.plan, target)
        if eye is None:
            angle = math.radians(float(arguments.get("from_deg") if arguments.get("from_deg") is not None else 270.0))
            rise = 0.5 * distance if outdoor else max(0.0, 1.6 - target[2])
            eye = target + np.asarray([math.cos(angle) * distance, math.sin(angle) * distance, rise])
            ceiling = None if outdoor else _ceiling_m(ctx.proposal.plan)
            if ceiling is not None:
                eye[2] = min(eye[2], ceiling - 0.2)
    if eye.shape != (3,) or target.shape != (3,) or not np.isfinite([*eye, *target]).all():
        raise ValueError("position and target need three numbers")
    if float(np.linalg.norm(eye - target)) < 0.2:
        raise ValueError("position and target are the same place")
    if not outdoor:
        from shapely.geometry import Point

        from samcloud.assistant.edits_stairs import inside_share

        ceiling = _ceiling_m(ctx.proposal.plan)
        if ceiling is not None and not 0.0 < eye[2] < ceiling:
            raise ValueError(f"the position must be between the floor and the ceiling (0 to {ceiling:.2f} m): through the ceiling the splat is only fog")
        plan = ctx.proposal.plan
        if inside_share(SimpleNamespace(plan=plan, upm=float(plan.units_per_metre or 1.0)), Point(eye[:2]).buffer(0.05)) < 0.5:
            raise ValueError("the position is outside the building, nothing was captured there; choose a place in a room")
    return eye, target


def _ceiling_m(plan: Any) -> float | None:
    """Height of the ceiling above the floor."""
    if plan.ceiling_z is None or plan.ceiling_z <= plan.floor_z:
        return None
    return (float(plan.ceiling_z) - float(plan.floor_z)) / float(plan.units_per_metre or 1.0)


def photo_distance_m(cameras: Any, eye: np.ndarray, metre: float) -> float:
    """Metres from ``eye`` (frame of the photo cameras, ``metre`` = its units per metre) to the nearest photo camera."""
    return float(np.linalg.norm(np.asarray(cameras.centres) - eye, axis=1).min()) / metre if len(cameras.centres) else math.inf


def camera_for(project: Path, model: Any, eye: np.ndarray, target: np.ndarray, fov_deg: float, *, outdoor: bool) -> tuple[Any, float]:
    """(camera (:class:`samcloud.tools.class_audit.cameras.View`) in the frame of the photo cameras = of the splat, metres to
    the nearest photo camera)."""
    from samcloud.assistant import photos
    from samcloud.tools.class_audit.cameras import look_at

    cameras = photos._model(Path(project))
    if cameras is None:
        raise ValueError(photos.NO_MODEL)
    points = np.vstack((eye, target, eye + (0.0, 0.0, 1.0)))
    if outdoor:
        points = photos._site_to_camera(cameras, Path(project), points)
    else:
        upm = float(model.units_per_metre or 1.0)
        points = photos._to_camera_frame(cameras, Path(project), model, points * upm + (0.0, 0.0, float(model.floor_z)))
    up = points[2] - points[0]
    return look_at(points[0], points[1], up, fov_deg, WIDTH, HEIGHT, "splat"), photo_distance_m(cameras, points[0], float(np.linalg.norm(up)))


def _private(project: Path, path: Path) -> np.ndarray | None:
    """The picture with persons, screens and plates hidden; None without a valid mask (never sent then)."""
    from samcloud.assistant import photos
    from samcloud.assistant.visual.privacy_masks import privacy_image
    from samcloud.core.images import read_stored

    photos._ensure_privacy_masks(project, [str(path)])
    pixels = read_stored(path)
    return None if pixels is None else privacy_image(project, path, pixels[..., ::-1].copy())


def remove_left_drawings() -> None:
    """Remove leftover temporary drawing folders whose owning process has exited. Never raises."""
    try:
        import psutil

        for left in Path(tempfile.gettempdir()).glob(f"{TEMP_PREFIX}*"):
            owner = left.name[len(TEMP_PREFIX):].split("_")[0]
            if owner.isascii() and owner.isdigit() and left.is_dir() and not left.is_symlink() and not psutil.pid_exists(int(owner)):
                shutil.rmtree(left, ignore_errors=True)
    except Exception:
        pass


def _drawing_folder() -> Path:
    """A new folder outside the project for the drawing before its mask, named after this process."""
    remove_left_drawings()
    return Path(tempfile.mkdtemp(prefix=f"{TEMP_PREFIX}{os.getpid()}_"))


def _store(path: Path, image: np.ndarray) -> None:
    """Only the masked picture reaches the project."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(".png", np.ascontiguousarray(image[..., ::-1]))[1].tobytes())


def camera_request(view: Any, name: str) -> dict[str, Any]:
    return {"name": name, "camera": [view.width, view.height, view.fx, view.fy, view.cx, view.cy],
            "pose": np.column_stack((view.rotation, view.translation)).tolist()}


def handler(ctx: Any, call: Any) -> Any:
    from samcloud.assistant import photos
    from samcloud.assistant.tools import ToolResult, to_json

    arguments = dict(getattr(call, "arguments", None) or {})
    stats = ctx.stats if isinstance(getattr(ctx, "stats", None), dict) else {}

    def answer(note: str) -> Any:
        return ToolResult(to_json({"images": 0, "note": f"{note}: go on with the photos and the points"}))

    if not ctx.images_allowed:
        return answer("this model cannot see images (or images are off)")
    reason = unavailable(ctx.project)
    if reason:
        return answer(reason)
    if stats.get("splat_views", 0) >= MAX_VIEWS_PER_TURN:
        return answer(f"at most {MAX_VIEWS_PER_TURN} splat pictures per batch")
    project = Path(ctx.project)
    outdoor = str(getattr(getattr(ctx, "domain", None), "kind", "") or "indoor") == "outdoor"
    try:
        eye, target = camera_points(ctx, arguments, outdoor)
        view, distance = camera_for(project, ctx.proposal.plan, eye, target, min(100.0, max(20.0, float(arguments.get("fov_deg") or FOV_DEG))), outdoor=outdoor)
    except (ValueError, TypeError) as error:
        return answer(str(error))
    far = FAR_FROM_PHOTOS_M["outdoor" if outdoor else "indoor"]
    if distance > 3.0 * far:
        return answer(f"no photo was taken within {3.0 * far:.0f} m of this position, the splat shows nothing useful there; choose a nearer place")
    if not RENDER_LOCK.acquire(blocking=False):
        return answer("another splat view is being rendered")
    name = f"view_{time.time_ns()}"
    folder = None
    try:
        busy = _gpu_busy()
        if busy:
            return answer(f"no picture now, {busy}")
        stats["splat_views"] = stats.get("splat_views", 0) + 1
        folder = _drawing_folder()
        drawn = _renderer().render_views(project, [camera_request(view, name)], folder)
        image = _private(project, drawn[0]) if drawn else None
        if image is not None:
            _store(project / "processing_cache" / "splat_views" / f"{name}.png", image)
    except Exception as error:  # noqa: BLE001 - optional evidence, the review goes on
        LOGGER.warning("assistant: splat view failed (%s: %s)", type(error).__name__, error)
        return answer(f"the splat could not be drawn ({type(error).__name__})")
    finally:
        RENDER_LOCK.release()
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
    if not drawn:
        return answer("the splat could not be drawn")
    if image is None:
        return answer("picture withheld: privacy mask missing")
    data = photos._jpeg(np.ascontiguousarray(image))
    stats["images"] = stats.get("images", 0) + 1
    return ToolResult(to_json({"images": 1, "position": [round(float(v), 2) for v in eye], "target": [round(float(v), 2) for v in target],
                               "note": "drawn from the splat, not a photo; blurred or empty parts are no evidence to delete or move something: "
                                       "the points and photos decide"
                                       + (f". Warning: the nearest photo was taken {distance:.1f} m away, expect a poor picture" if distance > far else "")}),
                      [data])


def tool() -> Any:
    from samcloud.assistant.providers.base import ToolSpec
    from samcloud.assistant.review_learning import ExtraTool

    return ExtraTool(ToolSpec(TOOL, DESCRIPTION, SCHEMA), handler)


__all__ = ["TOOL", "camera_for", "camera_points", "handler", "remove_left_drawings", "tool", "unavailable"]
