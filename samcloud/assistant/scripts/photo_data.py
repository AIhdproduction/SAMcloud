# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read-only photo / plan / cloud data for the agent scripts (the sandbox snapshot, ``data`` of ``run(data, params)``).

A script runs in a separate process (:mod:`samcloud.assistant.scripts.sandbox`) on a JSON copy of this data: it can read
it, never write anything back, and it has no file or network access.  Its edits stay proposals that pass the QA gate
and the score guard (incl. photo realism) like every other edit.  What it gets here:

* ``plan``: the plan model in plan metres (walls with centreline / thickness / height, openings with host wall, centre,
  width, sill, head, furniture with footprint and height range, rooms with outline);
* ``photos``: the cameras (``P`` = 3 x 4 projection from plan metres with z above the floor to mask pixels, ``width`` /
  ``height`` of the mask raster, ``center_m``) and the SAM3 mask contours per view and class (pixel polygons, the
  largest first); no photo pixels (the privacy blur is never needed here);
* ``cloud_quality``: the thin rooms / elements of :func:`samcloud.assistant.cloud_quality.quality_map`;
* ``depth``: per view a coarse grid of the metric depth map (metres along the optical axis, 0 = invalid) with the
  same ``P`` as the camera (grid pixel ``(i, j)`` = mask pixel ``(j + 0.5, i + 0.5) * step``), so a script can derive a
  shape from photos + depth (e.g. the parts of an ``add_custom_element``); ``depth.status`` says why it is missing.

The point samples per element (the cloud excerpt) are already part of the snapshot (``elements[].points``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

MAX_VIEWS = 12
MAX_CONTOURS = 6  # per view and class
MAX_CONTOUR_POINTS = 40
MIN_CONTOUR_AREA_PX = 6.0
MASK_CLASSES: dict[int, str] = {2: "wall", 5: "door", 6: "window", 17: "furniture", 18: "appliances",
                                19: "sanitary fixtures"}


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def plan_snapshot(plan: Any) -> dict[str, Any]:
    """The plan model in plan metres (heights above the storey floor)."""
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    floor = float(getattr(plan, "floor_z", 0.0) or 0.0)

    def ring(points: Any) -> list[list[float]]:
        return [[_r(float(x) / upm), _r(float(y) / upm)] for x, y, *_rest in (points or [])]

    rooms = []
    for room in getattr(plan, "rooms", []) or []:
        polygon = room.polygon if isinstance(getattr(room, "polygon", None), dict) else {}
        rooms.append({"id": room.id, "name": room.name, "outline": ring(polygon.get("exterior"))})
    furniture = []
    for item in getattr(plan, "furniture", []) or []:
        z = None
        if item.z_min is not None and item.z_max is not None:
            z = [_r((float(item.z_min) - floor) / upm), _r((float(item.z_max) - floor) / upm)]
        furniture.append({"id": item.id, "label": item.label, "semantic_label": item.semantic_label,
                          "footprint": ring(item.footprint), "z_m": z,
                          "evidence": (item.fit or {}).get("evidence", "scan")})
    return {
        "walls": [{"id": wall.id, "kind": wall.kind, "centreline": ring(wall.centreline), "thickness_m": _r(wall.thickness_m),
                   "height_m": None if wall.height_m is None else _r(wall.height_m)} for wall in plan.walls],
        "openings": [{"id": o.id, "kind": o.kind, "host_wall_id": o.host_wall_id,
                      "center": [_r(float(o.center[0]) / upm), _r(float(o.center[1]) / upm)], "width_m": _r(o.width_m),
                      "sill_m": _r(o.sill_m), "head_m": _r(o.head_m)} for o in plan.openings],
        "furniture": furniture,
        "rooms": rooms,
    }


def _plan_centre(plan: Any) -> np.ndarray:
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    points = [np.asarray(point, dtype=float)[:2] for wall in plan.walls for point in wall.centreline]
    centre = np.mean(points, axis=0) / upm if points else np.zeros(2)
    return np.asarray([centre[0], centre[1], 1.0], dtype=float)


def camera_matrix(view: Any, to_camera: Any, centre_m: np.ndarray) -> list[list[float]]:
    """3 x 4 projection plan metres -> mask pixels (the camera mapping linearised at ``centre_m``)."""
    base = np.asarray(to_camera(centre_m.reshape(1, 3)), dtype=float).reshape(3)
    jac = np.stack([np.asarray(to_camera((centre_m + axis).reshape(1, 3)), dtype=float).reshape(3) - base
                    for axis in np.eye(3)], axis=1)
    rotation, translation = np.asarray(view.rotation, dtype=float), np.asarray(view.translation, dtype=float)
    k = np.asarray([[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]])
    extrinsic = np.column_stack((rotation @ jac, rotation @ (base - jac @ centre_m) + translation))
    return [[float(value) for value in row] for row in (k @ extrinsic)]


def _contours(mask: np.ndarray) -> list[list[list[int]]]:
    try:
        import cv2
    except ImportError:  # pragma: no cover - cv2 is a SAMcloud dependency
        return []
    found, _hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for contour in found:
        area = float(cv2.contourArea(contour))
        if area < MIN_CONTOUR_AREA_PX:
            continue
        simplified = cv2.approxPolyDP(contour, 1.5, True).reshape(-1, 2)
        if len(simplified) > MAX_CONTOUR_POINTS:
            simplified = simplified[np.linspace(0, len(simplified) - 1, MAX_CONTOUR_POINTS).astype(int)]
        rows.append((area, [[int(x), int(y)] for x, y in simplified]))
    rows.sort(key=lambda item: -item[0])
    return [points for _area, points in rows[:MAX_CONTOURS]]


def photo_snapshot(source: Any, plan: Any, *, max_views: int = MAX_VIEWS) -> dict[str, Any]:
    """Cameras and mask contours of a :class:`~samcloud.assistant.photo_evidence.PhotoSource` (read only)."""
    if source is None or not getattr(source, "views", None):
        return {"read_only": True, "cameras": [], "masks": {}, "note": "no measured photos for this review"}
    centre = _plan_centre(plan)
    views = list(source.views)
    if len(views) > max_views:
        views = [views[int(i)] for i in np.linspace(0, len(views) - 1, max_views)]
    cameras, masks = [], {}
    for view in views:
        try:
            matrix = camera_matrix(view, source.to_camera, centre)
            null = np.linalg.svd(np.asarray(matrix, dtype=float))[2][-1]  # the camera centre = null space of P
            centre_m = (null[:3] / null[3]).tolist() if abs(float(null[3])) > 1e-12 else None
            cameras.append({"name": view.name, "P": matrix, "width": int(view.width), "height": int(view.height),
                            "center_m": None if centre_m is None else [_r(value) for value in centre_m]})
        except Exception as error:  # noqa: BLE001 - one broken view is left out
            LOGGER.debug("script photo data: camera %s skipped (%s)", view.name, type(error).__name__)
            continue
        labels = np.asarray(view.labels)
        per_class = {}
        for code, name in MASK_CLASSES.items():
            mask = labels == code
            if mask.any():
                contours = _contours(mask)
                if contours:
                    per_class[name] = contours
        masks[view.name] = per_class
    return {"read_only": True, "frame": "P maps [x, y, z_above_floor, 1] in plan metres to mask pixels [u*w, v*w, w]",
            "cameras": cameras, "masks": masks}


DEPTH_VIEWS = 6
DEPTH_GRID = 48  # columns of the coarse depth grid per view


def depth_snapshot(depth_source: Any, status: dict[str, Any], *, max_views: int = DEPTH_VIEWS,
                   grid: int = DEPTH_GRID) -> dict[str, Any]:
    """Coarse metric depth grids of the views of a :class:`~samcloud.assistant.review_depth.DepthSource` (read only,
    numbers only)."""
    if depth_source is None:
        return {"read_only": True, "status": dict(status or {}), "views": []}
    views = list(depth_source.views)
    if len(views) > max_views:
        views = [views[int(i)] for i in np.linspace(0, len(views) - 1, max_views)]
    rows = []
    mpu = float(depth_source.metres_per_unit or 1.0)
    for view in views:
        depth = depth_source.depth_of(view)
        if depth is None:
            continue
        step = max(1, int(np.ceil(depth.shape[1] / float(grid))))
        coarse = depth[step // 2::step, step // 2::step] * mpu
        rows.append({"name": view.name, "step_px": float(step * view.width / depth.shape[1]),
                     "depth_m": np.round(coarse, 2).tolist()})
    return {"read_only": True, "status": dict(status or {}), "views": rows,
            "note": "depth_m[i][j] = metres along the optical axis at mask pixel ((j + 0.5) * step_px, (i + 0.5) * "
                    "step_px) of the camera with the same name in photos.cameras; 0 = no depth"}


def script_extras(project: Any, level_id: Any, plan: Any, cloud: Any = None, kind: str = "indoor") -> dict[str, Any]:
    """``plan`` / ``photos`` / ``cloud_quality`` for the script snapshot of an indoor review (empty dict outdoors);
    never raises (a missing part is left out)."""
    extras: dict[str, Any] = {}
    try:  # Metric depth grids (indoor and outdoor)
        from samcloud.assistant.review_depth import source_for as depth_source_for

        extras["depth"] = depth_snapshot(*depth_source_for(project, level_id, "outdoor" if str(kind) == "outdoor" else
                                                           "indoor"))
    except Exception as error:  # noqa: BLE001
        LOGGER.debug("script photo data: depth left out (%s)", type(error).__name__)
    if str(kind) == "outdoor" or plan is None or not hasattr(plan, "walls"):
        return extras
    try:
        extras["plan"] = plan_snapshot(plan)
    except Exception as error:  # noqa: BLE001
        LOGGER.debug("script photo data: plan left out (%s)", type(error).__name__)
    try:
        from samcloud.assistant.photo_evidence import source_for

        extras["photos"] = photo_snapshot(source_for(project, level_id, plan, "indoor"), plan)
    except Exception as error:  # noqa: BLE001
        LOGGER.debug("script photo data: photos left out (%s)", type(error).__name__)
    if cloud is not None:
        try:
            from samcloud.assistant.cloud_quality import quality_map

            quality = quality_map(cloud, plan, only_thin=True, max_rows=30)
            extras["cloud_quality"] = {"summary": quality.get("summary"), "thin": quality.get("elements"),
                                       "thin_rooms": quality.get("rooms")}
        except Exception as error:  # noqa: BLE001
            LOGGER.debug("script photo data: cloud quality left out (%s)", type(error).__name__)
    return extras


__all__ = ["camera_matrix", "depth_snapshot", "photo_snapshot", "plan_snapshot", "script_extras"]
