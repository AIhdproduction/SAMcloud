# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photo evidence for the AI review: the source photos in which a plan element is visible, cropped around it.

The dense COLMAP model of the project (``processing_cache/dense`` or ``products/dense``: cameras, undistorted images and,
when present, the stereo depth maps) is read with the helpers of :mod:`samcloud.tools.class_audit` (views, projection,
frame transform, depth maps).  The element's 3D box (plan-local units, from its outline and height range) is brought to
the file frame of the classified cloud with the plan frame and then to the camera frame (identity, or the inverse
georeference for georeferenced clouds).  Views are ranked by how large and how central the element appears; a view where
the depth map shows something in front of the element (occlusion) is skipped.  The chosen crops get the projected box
drawn in magenta and are returned as JPEG (longest side at most :data:`MAX_SIDE_PX`).

Everything here is read only.  Without a dense model or images the functions return an empty result with a reason.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.core.images import read_stored

LOGGER = logging.getLogger(__name__)

MAX_SIDE_PX = 768
JPEG_QUALITY = 80
MAX_IMAGES = 6
CANDIDATES = 24  # views checked against their depth map after the geometric ranking
MASK_PREFER_CANDIDATES = (
    CANDIDATES * 3
)  # longer candidate budget when new privacy masks cannot be built right now
MAX_DISTANCE_M = 12.0
MIN_VISIBLE_SHARE = 0.45  # share of the element's sample points the depth map confirms
DEPTH_ABS_TOL_M = 0.20
DEPTH_REL_TOL = 0.06
MIN_CAMERA_SPACING_M = 0.6  # chosen views come from different places
FALLBACK_MIN_SHARE = 0.12  # fallback views (element partly hidden / cut off) need at least this visible share
FALLBACK_IMAGES = 2
NEAREST_LISTED = 4  # nearest camera positions named when no photo shows the element
AREA_GRID_M = 0.6  # sample spacing of an area (room, free box)
MIN_INSIDE_SHARE = (
    0.6  # normal objects: the element has to fit (nearly) whole into the picture
)
MIN_INSIDE_SHARE_LARGE = 0.25  # objects larger than the picture can never reach 0.6: accept a big visible part
MIN_LARGE_VISIBLE_SHARE = 0.12  # a large object is also accepted when its visible part fills this share of the frame
MIN_SIZE_SHARE = 0.004  # the visible part of the element must cover at least this share of the picture
OBLIQUE_NADIR_WEIGHT = 0.6  # buildings: straight-down views score this much of an otherwise equal oblique view
OBLIQUE_MAX_ELEVATION_DEG = (
    80.0  # above this the view is (almost) straight down: no facade seen
)
MAGENTA = (255, 0, 255)
ALTERNATIVE_COLOURS = ((0, 200, 255), (255, 200, 0))  # cyan, amber: alternative outlines next to the magenta one

_LOCK = threading.Lock()
_CACHE: dict[str, "_Model"] = {}


@dataclass
class _Model:
    layout: Any
    views: list[Any]
    centres: np.ndarray
    transforms: dict[str, Any] = field(default_factory=dict)


def _model(project: Path) -> "_Model | None":
    key = str(Path(project).resolve())
    with _LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        return cached
    from samcloud.tools.class_audit.cameras import load_dense_views
    from samcloud.tools.class_audit.common import project_layout

    layout = project_layout(project)
    if layout.sparse_dir is None or not layout.image_roots:
        return None
    views = load_dense_views(layout.sparse_dir)
    if not views:
        return None
    model = _Model(
        layout, views, np.asarray([view.center for view in views], dtype=float)
    )
    with _LOCK:
        _CACHE[key] = model
    return model


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def _min_privacy_gpu_gb() -> float | None:
    try:  # the configured free-memory margin must reach the actual gate (defaults to 6 GB on any problem)
        from samcloud.assistant.settings import load_settings

        return float(load_settings().privacy_min_gpu_gb)
    except Exception:  # noqa: BLE001 - a broken settings file must not disable the privacy gate
        return None


def _ensure_privacy_masks(project: Path, view_names: list[str]) -> dict[str, Any]:
    """Build missing / stale privacy masks before photos are read; tests monkeypatch this to stay off SAM / GPU."""
    from samcloud.assistant.visual.privacy_masks import ensure_privacy_masks

    return ensure_privacy_masks(project, view_names, min_gpu_gb=_min_privacy_gpu_gb())


def _can_build_masks() -> bool:
    """True when missing privacy masks can be built on demand (enough free GPU memory or active session)."""
    try:
        from samcloud.assistant.visual.privacy_masks import can_build_masks

        return bool(can_build_masks(min_gpu_gb=_min_privacy_gpu_gb()))
    except Exception:  # noqa: BLE001 - prefer cached masks when readiness cannot be determined
        return False


def _frame(plan: Any) -> Any:
    from samcloud.dxf.las_source import Frame

    data = plan.frame or {}
    return Frame(
        origin=np.asarray(data.get("origin", [0.0, 0.0, 0.0]), dtype=float),
        scale_factor=float(data.get("scale_factor", 1.0)),
        rotation=np.asarray(data.get("rotation", np.eye(3).tolist()), dtype=float),
    )


def _to_camera_frame(
    model: _Model, project: Path, plan: Any, local: np.ndarray
) -> np.ndarray:
    """Plan-local points -> classified cloud file frame -> camera (COLMAP) frame."""
    return _world_to_camera(
        model,
        project,
        np.asarray(_frame(plan).to_original(local), dtype=float),
        "frame",
    )


def _world_to_camera(
    model: _Model, project: Path, original: np.ndarray, key: str
) -> np.ndarray:
    """Points of the classified cloud's file frame (local COLMAP / LV95 + LN02 / ECEF) -> camera (COLMAP) frame; the
    transform is found once per project and frame kind (identity, or the inverse georeference)."""
    from samcloud.tools.class_audit.cameras import frame_transform

    if key not in model.transforms:
        transform, description = frame_transform(
            original, model.views, Path(project), log=lambda *_a: None
        )
        model.transforms[key] = transform
        LOGGER.info("assistant photos: camera frame %s", description)
    transform = model.transforms[key]
    return (
        original if transform is None else np.asarray(transform(original), dtype=float)
    )


def element_box_local(
    plan: Any, outline: list[list[float]], z_range: tuple[float, float] | None
) -> np.ndarray:
    """Sample points of an element (plan-local units): outline corners at bottom / middle / top plus the centre."""
    upm = float(plan.units_per_metre or 1.0)
    ring = np.asarray(outline, dtype=float).reshape(-1, 2)
    if len(ring) > 16:
        ring = ring[np.linspace(0, len(ring) - 1, 16).astype(int)]
    low_m, high_m = z_range if z_range is not None else (0.0, 2.5)
    floor = float(plan.floor_z)
    levels = [
        floor + low_m * upm,
        floor + (low_m + high_m) / 2.0 * upm,
        floor + high_m * upm,
    ]
    points = [[x, y, z] for z in levels for x, y in ring]
    centre = ring.mean(axis=0)
    points.append([centre[0], centre[1], levels[1]])
    return np.asarray(points, dtype=float)


def _visible_share(
    view: Any, u: np.ndarray, v: np.ndarray, z: np.ndarray, depth: np.ndarray | None
) -> float:
    inside = (z > 1e-3) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
    if not inside.any():
        return 0.0
    if depth is None:
        return float(inside.mean())
    dh, dw = depth.shape
    measured = depth[
        np.clip((v[inside] * dh / view.height).astype(int), 0, dh - 1),
        np.clip((u[inside] * dw / view.width).astype(int), 0, dw - 1),
    ]
    has = measured > 0
    ok = np.ones(int(inside.sum()), dtype=bool)
    # occluded: the depth map sees something clearly in front of the element point
    ok[has] = measured[has] >= z[inside][has] - (
        DEPTH_ABS_TOL_M + DEPTH_REL_TOL * z[inside][has]
    )
    return float(ok.sum()) / float(len(u))


def sample_points(
    ring_xy: list[list[float]] | np.ndarray, low: float, high: float
) -> np.ndarray:
    """Sample points of an element in any metric frame: outline corners at bottom / middle / top plus the centre
    (the layout :func:`_draw_outline` expects: three rings of equal length, then the centre)."""
    ring = np.asarray(ring_xy, dtype=float).reshape(-1, 2)
    if len(ring) > 16:
        ring = ring[np.linspace(0, len(ring) - 1, 16).astype(int)]
    levels = [float(low), (float(low) + float(high)) / 2.0, float(high)]
    points = [[x, y, z] for z in levels for x, y in ring]
    centre = ring.mean(axis=0)
    points.append([centre[0], centre[1], levels[1]])
    return np.asarray(points, dtype=float)


def _rank_views(
    model: _Model,
    points: np.ndarray,
    max_distance: float | None = MAX_DISTANCE_M,
    *,
    relaxed: bool = False,
    prefer_oblique: bool = False,
) -> list[tuple[float, Any, tuple[int, int, int, int]]]:
    """Views ranked by how large and central the element appears.  ``relaxed`` (fallback, rooms, free boxes): the
    element may be cut off by the picture or surround the camera; the views are ranked by the share of its sample points
    inside the picture and the crop is the part that is visible.

    A large object (its projected box is bigger than the picture) can never reach 0.6 inside share in one frame; for it
    the threshold drops to :data:`MIN_INSIDE_SHARE_LARGE` and a view whose visible part still fills
    :data:`MIN_LARGE_VISIBLE_SHARE` of the picture is accepted too.  Normal objects keep the strict 0.6.  With
    ``prefer_oblique`` (buildings) views from straight above are ranked below facade-oblique views."""
    from samcloud.tools.class_audit.cameras import project_np

    if relaxed:
        return _rank_views_relaxed(model, points, max_distance)

    centre = points.mean(axis=0)
    distances = np.linalg.norm(model.centres - centre, axis=1)
    order = np.argsort(distances)
    ranked = []
    for index in order[: max(200, CANDIDATES * 10)]:
        if max_distance is not None and distances[index] > max_distance:
            break
        view = model.views[int(index)]
        u, v, z = project_np(view, points)
        front = z > 1e-3
        if front.sum() < 0.8 * len(points):
            continue
        u0, u1 = float(np.min(u[front])), float(np.max(u[front]))
        v0, v1 = float(np.min(v[front])), float(np.max(v[front]))
        cu0, cu1 = max(u0, 0.0), min(u1, float(view.width))
        cv0, cv1 = max(v0, 0.0), min(v1, float(view.height))
        if cu1 <= cu0 or cv1 <= cv0:
            continue
        clipped = (cu1 - cu0) * (cv1 - cv0)
        full = max((u1 - u0) * (v1 - v0), 1e-6)
        inside_share = clipped / full  # how much of the element is in the picture
        size = clipped / float(view.width * view.height)
        frame_area = float(view.width * view.height)
        span = max((u1 - u0) / float(view.width), (v1 - v0) / float(view.height))
        large = span > 1.0 or (u1 - u0) * (v1 - v0) > frame_area
        if large:
            # the object is bigger than the picture: a large visible part is all one photo can show of it
            if inside_share < MIN_INSIDE_SHARE_LARGE and size < MIN_LARGE_VISIBLE_SHARE:
                continue
        elif inside_share < MIN_INSIDE_SHARE:
            continue
        if size < MIN_SIZE_SHARE:
            continue
        size_score = min(size, 0.35) / 0.35
        cu, cv = (
            (cu0 + cu1) / 2.0 / view.width - 0.5,
            (cv0 + cv1) / 2.0 / view.height - 0.5,
        )
        centrality = 1.0 - min(
            1.0, (cu * cu + cv * cv) ** 0.5 / 0.7
        )  # element near the picture centre
        nearness = (
            1.0 / (1.0 + 0.05 * float(distances[index]))
            if max_distance is not None
            else 1.0
        )
        score = (
            inside_share
            * (0.4 + 0.6 * size_score)
            * (0.5 + 0.5 * centrality)
            * nearness
        )
        if prefer_oblique:
            # camera centre vs element centre: straight down (elevation ~ 90 deg) gets the lowest weight, a facade
            # view from the side the highest; the camera centres are always part of the drone data
            vector = np.asarray(view.center, dtype=float) - centre
            horizontal = float(np.linalg.norm(vector[:2]))
            total = float(np.linalg.norm(vector)) or 1.0
            score *= OBLIQUE_NADIR_WEIGHT + (1.0 - OBLIQUE_NADIR_WEIGHT) * (
                horizontal / total
            )
        rect = (int(cu0), int(cv0), int(cu1), int(cv1))
        ranked.append((score, view, rect))
    ranked.sort(key=lambda item: -item[0])
    return ranked


def _rank_views_relaxed(
    model: _Model, points: np.ndarray, max_distance: float | None
) -> list[tuple[float, Any, tuple[int, int, int, int]]]:
    from samcloud.tools.class_audit.cameras import project_np

    centre = points.mean(axis=0)
    distances = np.linalg.norm(model.centres - centre, axis=1)
    ranked = []
    for index in np.argsort(distances)[: max(200, CANDIDATES * 10)]:
        if max_distance is not None and distances[index] > max_distance * 1.5:
            break
        view = model.views[int(index)]
        u, v, z = project_np(view, points)
        inside = (z > 1e-3) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
        share = float(inside.mean())
        if inside.sum() < 3 or share < FALLBACK_MIN_SHARE:
            continue
        u0, u1 = float(np.min(u[inside])), float(np.max(u[inside]))
        v0, v1 = float(np.min(v[inside])), float(np.max(v[inside]))
        if u1 - u0 < 8 or v1 - v0 < 8:
            continue
        nearness = (
            1.0 / (1.0 + 0.05 * float(distances[index]))
            if max_distance is not None
            else 1.0
        )
        ranked.append((share * nearness, view, (int(u0), int(v0), int(u1), int(v1))))
    ranked.sort(key=lambda item: -item[0])
    return ranked


def area_points(
    ring_xy: list[list[float]] | np.ndarray,
    low: float,
    high: float,
    step: float = AREA_GRID_M,
) -> np.ndarray:
    """Sample points of an area (room, free box) in any metric frame: a grid inside the outline at the bottom, the middle
    and the top, plus the outline corners (for the relaxed view ranking; no box is drawn for areas)."""
    import shapely
    from shapely.geometry import Polygon

    ring = np.asarray(ring_xy, dtype=float).reshape(-1, 2)
    polygon = Polygon(ring)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    minx, miny, maxx, maxy = polygon.bounds
    step = max(float(step), max(maxx - minx, maxy - miny) / 24.0, 1e-6)
    xs = np.arange(minx + step / 2.0, maxx, step)
    ys = np.arange(miny + step / 2.0, maxy, step)
    grid = np.asarray([(x, y) for x in xs for y in ys], dtype=float).reshape(-1, 2)
    if len(grid):
        grid = grid[shapely.contains_xy(polygon, grid[:, 0], grid[:, 1])]
    xy = np.vstack([grid, ring]) if len(grid) else ring
    levels = [float(low), (float(low) + float(high)) / 2.0, float(high)]
    return np.asarray([[x, y, z] for z in levels for x, y in xy], dtype=float)


def _crop(
    view: Any, rect: tuple[int, int, int, int], min_size: int = 260
) -> tuple[int, int, int, int]:
    u0, v0, u1, v1 = rect
    side_w = max((u1 - u0) * 1.6, min_size, 0.15 * view.width)
    side_h = max((v1 - v0) * 1.6, min_size, 0.15 * view.height)
    cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
    x0 = int(np.clip(cu - side_w / 2, 0, max(view.width - side_w, 0)))
    y0 = int(np.clip(cv - side_h / 2, 0, max(view.height - side_h, 0)))
    return x0, y0, int(min(view.width, x0 + side_w)), int(min(view.height, y0 + side_h))


def _draw_outline(
    image: np.ndarray,
    view: Any,
    points: np.ndarray,
    crop: tuple[int, int, int, int],
    rings: int,
    colour: tuple[int, int, int] = MAGENTA,
) -> None:
    import cv2

    from samcloud.tools.class_audit.cameras import project_np

    u, v, z = project_np(view, points[:-1])
    if np.any(z <= 1e-3):
        return
    per_ring = len(u) // max(rings, 1)
    thickness = max(1, int(round((crop[2] - crop[0]) / 300)))
    pts = np.column_stack((u - crop[0], v - crop[1])).astype(np.int32)
    for ring in (0, rings - 1):  # bottom and top outline, plus the verticals
        part = pts[ring * per_ring : (ring + 1) * per_ring]
        if len(part) >= 2:
            cv2.polylines(
                image, [part.reshape(-1, 1, 2)], True, colour, thickness, cv2.LINE_AA
            )
    for k in range(per_ring):
        a, b = pts[k], pts[(rings - 1) * per_ring + k]
        cv2.line(
            image,
            (int(a[0]), int(a[1])),
            (int(b[0]), int(b[1])),
            colour,
            thickness,
            cv2.LINE_AA,
        )


def _jpeg(image_rgb: np.ndarray) -> bytes:
    import cv2

    height, width = image_rgb.shape[:2]
    scale = min(1.0, MAX_SIDE_PX / float(max(height, width)))
    if scale < 1.0:
        image_rgb = cv2.resize(
            image_rgb,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, data = cv2.imencode(
        ".jpg", image_rgb[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    return bytes(data) if ok else b""


NO_MODEL = "no dense photo model (cameras / undistorted images) in this project"


def element_photos(
    project: Path | str,
    plan: Any,
    outline: list[list[float]],
    z_range: tuple[float, float] | None,
    *,
    max_images: int = MAX_IMAGES,
    min_angle_deg: float = 0.0,
) -> dict[str, Any]:
    """``{"views": [{"view", "visible_share", "distance_m", "direction_deg", "elevation_deg"}], "images": [JPEG bytes],
    "reason"}`` for one plan element (indoor: plan-local outline, heights above the storey floor).  ``min_angle_deg`` > 0:
    the chosen views also look at the element from directions at least this far apart (several sides of it)."""
    project = Path(project)
    model = _model(project)
    if model is None:
        return {"views": [], "images": [], "reason": NO_MODEL}
    points = _to_camera_frame(
        model, project, plan, element_box_local(plan, outline, z_range)
    )
    extra: dict[str, Any] = {}
    if min_angle_deg > 0:
        extra["min_angle_deg"] = min_angle_deg
    return _photos(
        model, points, max_images=max_images, max_distance=MAX_DISTANCE_M, **extra
    )


def area_photos(
    project: Path | str,
    plan: Any,
    outline: list[list[float]],
    z_range: tuple[float, float] | None,
    *,
    max_images: int = MAX_IMAGES,
) -> dict[str, Any]:
    """Photos of an area of an indoor plan (a room, a free box: plan-local outline, heights above the storey floor):
    the views that show most of it, from different places, cropped to the visible part (no box drawn)."""
    project = Path(project)
    model = _model(project)
    if model is None:
        return {"views": [], "images": [], "reason": NO_MODEL}
    upm = float(plan.units_per_metre or 1.0)
    low_m, high_m = z_range if z_range is not None else (0.0, 2.5)
    floor = float(plan.floor_z)
    local = area_points(
        outline, floor + low_m * upm, floor + high_m * upm, AREA_GRID_M * upm
    )
    points = _to_camera_frame(model, project, plan, local)
    return _photos(
        model, points, max_images=max_images, max_distance=MAX_DISTANCE_M, area=True
    )


def site_element_photos(
    project: Path | str,
    rings_lv95: list[list[float]],
    z_range_ln02: tuple[float, float],
    *,
    max_images: int = MAX_IMAGES,
    min_angle_deg: float = 0.0,
    prefer_oblique: bool = False,
    alternatives: list[list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Project an outdoor outline and height range into the COLMAP cameras (``alternatives``: further outlines of the
    same height range, drawn in :data:`ALTERNATIVE_COLOURS` next to the magenta one, e.g. two model choices).

    Referenced sites supply LV95/LN02 coordinates. LOCAL sites supply scene metres on the
    reconstruction axes, which the camera poses express in the original cloud units.
    """
    project = Path(project)
    model = _model(project)
    if model is None:
        return {"views": [], "images": [], "reason": NO_MODEL}

    def to_camera(rings: Any) -> np.ndarray:
        return _site_to_camera(model, project, sample_points(rings, z_range_ln02[0], z_range_ln02[1]))

    points = to_camera(rings_lv95)
    extra: dict[str, Any] = {}
    if alternatives:
        extra["alternatives"] = [to_camera(ring) for ring in alternatives]
    if min_angle_deg > 0:
        extra["min_angle_deg"] = min_angle_deg
    if prefer_oblique:
        extra["prefer_oblique"] = True
    return _photos(model, points, max_images=max_images, max_distance=None, **extra)


def _site_to_camera(model: _Model, project: Path, world: np.ndarray) -> np.ndarray:
    """LV95 / LN02 points (a site without reference: scene metres) -> camera (COLMAP) frame."""
    from samcloud.drone.frames import has_project_reference, unreferenced_frame
    from samcloud.tools.class_audit.common import photo_project

    if has_project_reference(project):
        return _world_to_camera(model, project, world, "lv95")
    frame = unreferenced_frame(project)
    native = frame.from_lv95(world) * frame.units_per_metre
    # the outdoor zone of a laser scan has the photos of the scan, in another frame
    return native if photo_project(project) == project else _world_to_camera(model, project, native, "site")


def _nearest_views(
    model: _Model, points: np.ndarray, count: int = NEAREST_LISTED
) -> list[dict[str, Any]]:
    centre = points.mean(axis=0)
    distances = np.linalg.norm(model.centres - centre, axis=1)
    return [
        {
            "view": model.views[int(index)].name,
            "distance_m": round(float(distances[index]), 2),
        }
        for index in np.argsort(distances)[:count]
    ]


def _direction(view: Any, centre: np.ndarray) -> np.ndarray:
    """Unit vector from the element centre to the camera (camera frame)."""
    vector = np.asarray(view.center, dtype=float) - centre
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def _elevation_deg(view: Any, centre: np.ndarray) -> float:
    """Elevation of the camera above the element centre (camera frame): ~90 deg is straight down, low is a facade."""
    vector = np.asarray(view.center, dtype=float) - centre
    horizontal = float(np.linalg.norm(vector[:2]))
    return math.degrees(math.atan2(float(vector[2]), horizontal))


def _photos(
    model: _Model,
    points: np.ndarray,
    *,
    max_images: int,
    max_distance: float | None,
    area: bool = False,
    min_angle_deg: float = 0.0,
    prefer_oblique: bool = False,
    alternatives: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """The chosen crops (``alternatives``: further outlines in the :func:`sample_points` layout, drawn in
    :data:`ALTERNATIVE_COLOURS` next to the magenta one).  Element mode: strict views first (element fully in the picture, not occluded); when none
    passes, the best partly hidden / cut-off views are returned and marked ``fallback`` (the caller tells the model);
    when no camera sees it at all, ``nearest_views`` names the nearest camera positions.  ``area``: relaxed ranking.
    ``min_angle_deg``: a further view must look at the element from a direction at least this far from the chosen ones
    (when not enough such views pass, the best remaining ones fill up).  ``prefer_oblique``: facade-oblique views rank
    above straight-down views (buildings); ``facade_note`` says so when no oblique view was available."""
    import cv2

    from samcloud.tools.class_audit.cameras import project_np, read_depth

    wanted = max(1, int(max_images))
    spacing = MIN_CAMERA_SPACING_M if max_distance is not None else 0.0
    centre = points.mean(axis=0)
    cos_limit = (
        math.cos(math.radians(float(min_angle_deg))) if min_angle_deg > 0 else 2.0
    )
    spread = view_spread_enabled()
    candidates_seen: list[tuple[float, Any, tuple[int, int, int, int]]] = []
    project = Path(getattr(model.layout, "root", "."))
    prefer_masked = not _can_build_masks()
    candidate_limit = MASK_PREFER_CANDIDATES if prefer_masked else CANDIDATES
    mask_check: Any = None
    if prefer_masked:
        from samcloud.assistant.visual.privacy_masks import valid_mask_lookup

        mask_check = valid_mask_lookup(project)

    def _has_mask(view: Any) -> bool:
        if mask_check is None:
            return False
        path = model.layout.image_path(view.name)
        return path is not None and bool(mask_check(path))

    def _select_from(
        pool: list[tuple[float, Any, tuple[int, int, int, int]]],
        picked: list[tuple[Any, tuple[int, int, int, int], float]],
        checked: int,
        minimum: float,
        limit: int,
    ) -> int:
        spare: list[tuple[Any, tuple[int, int, int, int], float]] = []
        for _score, view, rect in pool:
            if len(picked) >= limit or checked >= candidate_limit:
                break
            if any(
                np.linalg.norm(view.center - other.center) <= spacing
                for other, _r, _s in picked
            ):
                continue
            if cos_limit <= 1.0 and any(
                float(_direction(view, centre) @ _direction(other, centre)) > cos_limit
                for other, _r, _s in picked
            ):
                checked += 1
                u, v, z = project_np(view, points)
                share = _visible_share(
                    view, u, v, z, read_depth(model.layout.depth_path(view.name))
                )
                if share >= minimum:
                    spare.append((view, rect, share))
                continue
            checked += 1
            u, v, z = project_np(view, points)
            share = _visible_share(
                view, u, v, z, read_depth(model.layout.depth_path(view.name))
            )
            if share < minimum:
                continue
            picked.append((view, rect, share))
        for (
            extra
        ) in spare:  # not enough distinct directions: the best similar views fill up
            if len(picked) >= limit:
                break
            picked.append(extra)
        return checked

    def pick(
        relaxed: bool, minimum: float, limit: int
    ) -> list[tuple[Any, tuple[int, int, int, int], float]]:
        picked: list[tuple[Any, tuple[int, int, int, int], float]] = []
        ranked = _rank_views(
            model,
            points,
            max_distance,
            relaxed=relaxed,
            prefer_oblique=prefer_oblique,
        )
        if spread:  # Different sides and distances first, not the most similar views
            ranked = spread_views(ranked, centre)
        candidates_seen.extend(ranked[: SPREAD_POOL])
        if not prefer_masked:
            _select_from(ranked, picked, 0, minimum, limit)
            return picked
        # When GPU memory is too tight to build new masks, try already-masked views first across the larger pool.
        masked: list[tuple[float, Any, tuple[int, int, int, int]]] = []
        unmasked: list[tuple[float, Any, tuple[int, int, int, int]]] = []
        for item in ranked:
            (masked if _has_mask(item[1]) else unmasked).append(item)
        checked = _select_from(masked, picked, 0, minimum, limit)
        if len(picked) < limit and checked < candidate_limit:
            _select_from(unmasked, picked, checked, minimum, limit)
        return picked

    fallback = False
    if area:
        chosen = pick(True, FALLBACK_MIN_SHARE, wanted)
    else:
        chosen = pick(False, MIN_VISIBLE_SHARE, wanted)
        if not chosen:
            fallback = True
            limit = min(wanted, FALLBACK_IMAGES)
            chosen = pick(False, FALLBACK_MIN_SHARE, limit) or pick(
                True, FALLBACK_MIN_SHARE, limit
            )
    # privacy blur: every photo that leaves the project towards a model must carry a mask (fail-closed).  The masks
    # are built lazily here when the GPU is free; otherwise the photos below are withheld.
    from samcloud.assistant.visual.privacy_masks import WITHHELD_NOTE, privacy_image

    view_names = [
        view.name
        for view, _rect, _share in chosen
        if model.layout.image_path(view.name) is not None
    ]
    if view_names:
        try:
            _ensure_privacy_masks(project, view_names)
        except Exception as error:  # noqa: BLE001 - missing masks only cost the photos
            LOGGER.info("assistant photos: privacy masks not ensured (%s)", error)

    result: dict[str, Any] = {"views": [], "images": [], "reason": ""}
    elevations: list[float] = []
    rings = 3
    withheld = 0
    for view, rect, share in chosen:
        path = model.layout.image_path(view.name)
        if path is None:
            continue
        image = read_stored(path)
        if image is None:
            continue
        image = image[..., ::-1].copy()
        if image.shape[1] != view.width or image.shape[0] != view.height:
            image = cv2.resize(
                image, (view.width, view.height), interpolation=cv2.INTER_AREA
            )
        image = privacy_image(project, path, image)
        if image is None:  # no valid privacy mask: never send this photo (fail-closed)
            withheld += 1
            continue
        crop = _crop(view, rect)
        part = np.ascontiguousarray(image[crop[1] : crop[3], crop[0] : crop[2]])
        if not area:
            _draw_outline(part, view, points, crop, rings)
            for colour, other in zip(ALTERNATIVE_COLOURS, alternatives or ()):
                _draw_outline(part, view, other, crop, rings, colour)
        data = _jpeg(part)
        if not data:
            continue
        result["images"].append(data)
        direction = _direction(view, centre)
        elevation = _elevation_deg(view, centre)
        elevations.append(elevation)
        result["views"].append(
            {
                "view": view.name,
                "visible_share": round(share, 2),
                "distance_m": round(
                    float(np.linalg.norm(view.center - points.mean(axis=0))), 2
                ),
                "direction_deg": round(
                    math.degrees(math.atan2(direction[1], direction[0])) % 360.0, 0
                ),
                "elevation_deg": round(elevation, 0),
            }
        )
    if withheld:
        result["withheld"] = withheld
        result["withheld_note"] = WITHHELD_NOTE
    if not result["images"]:
        if withheld:
            result["reason"] = WITHHELD_NOTE
        else:
            result["reason"] = (
                "no camera sees this element (outside every picture or fully occluded): decide from the "
                "points; nearest_views lists the nearest camera positions"
            )
            result["nearest_views"] = _nearest_views(model, points)
    elif fallback:
        result["fallback"] = True
        result["reason"] = (
            "no photo shows the whole element unobstructed: these are the nearest views, the element is "
            "partly hidden or cut off (see visible_share)"
        )
    if withheld and result["images"]:
        result["reason"] = (
            (result["reason"] + " | ") if result.get("reason") else ""
        ) + WITHHELD_NOTE
    if prefer_oblique and elevations and min(elevations) >= OBLIQUE_MAX_ELEVATION_DEG:
        result["facade_note"] = (
            "no facade-oblique view available: the chosen views look almost straight down"
        )
    try:  # What the chosen views cover (azimuth sectors, distance classes) against the candidates
        from samcloud.assistant.view_spread import coverage

        pool = {id(item[1]): item for item in candidates_seen}.values()
        result["coverage"] = coverage(
            [float(row["direction_deg"]) for row in result["views"]],
            [float(row["distance_m"]) for row in result["views"]],
            candidates=len(pool),
            candidate_azimuths=[_azimuth(item[1], centre) for item in pool],
        )
        result["coverage"]["spread"] = bool(spread)
    except Exception as error:  # noqa: BLE001 - coverage numbers are informative only
        LOGGER.info("assistant photos: coverage not computed (%s)", type(error).__name__)
    return result


SPREAD_POOL = 120  # ranked candidates the spread order chooses from (the depth check still stops at CANDIDATES)


def view_spread_enabled() -> bool:
    """Setting ``review_view_spread`` (default on; a broken settings file keeps it on)."""
    try:
        from samcloud.assistant.settings import load_settings

        return bool(getattr(load_settings(), "review_view_spread", True))
    except Exception:  # noqa: BLE001
        return True


def _azimuth(view: Any, centre: np.ndarray) -> float:
    vector = np.asarray(view.center, dtype=float) - centre
    return (math.degrees(math.atan2(float(vector[1]), float(vector[0]))) + 360.0) % 360.0


def spread_views(
    ranked: list[tuple[float, Any, tuple[int, int, int, int]]], centre: np.ndarray, pool: int = SPREAD_POOL
) -> list[tuple[float, Any, tuple[int, int, int, int]]]:
    """The best ``pool`` ranked views reordered by farthest-point sampling over (azimuth, distance class)
    (:func:`samcloud.assistant.view_spread.spread_order`); the rest keeps its ranking order behind them."""
    from samcloud.assistant.view_spread import spread_order

    head, tail = ranked[: max(1, int(pool))], ranked[max(1, int(pool)):]
    if len(head) < 3:
        return list(ranked)
    azimuths = [_azimuth(view, centre) for _score, view, _rect in head]
    distances = [float(np.linalg.norm(np.asarray(view.center, dtype=float) - centre)) for _score, view, _rect in head]
    order = spread_order(azimuths, distances, [float(score) for score, _view, _rect in head])
    return [head[index] for index in order] + list(tail)


__all__ = [
    "MAX_IMAGES",
    "MAX_SIDE_PX",
    "area_photos",
    "area_points",
    "clear_cache",
    "element_box_local",
    "element_photos",
    "sample_points",
    "site_element_photos",
]
