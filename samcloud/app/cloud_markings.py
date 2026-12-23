# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Markings of missing things in the point cloud viewer: the clicked point becomes a ``missing`` marking of the storey it
lies in (outdoors of the site), with its height; the markings of all storeys are shown as spheres.

The viewer shows the classified cloud in its file frame.  Indoors every storey's plan carries the transform to that
frame; outdoors the georeference does (:func:`samcloud.app.potree_viewer.local_to_viewer_matrix`), and a site without
reference keeps the cloud's axes and only has a scale.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.app.i18n import t

LOGGER = logging.getLogger(__name__)
MARKINGS_URL = "/api/assistant/markings"
FLOOR_TOLERANCE_M = 0.3  # a click on the floor belongs to the storey above it
_ROUTES_REGISTERED = False


def _services(project: Path) -> list[Any]:
    """The assistant services of the storeys that have a plan (outdoors: of the site)."""
    from samcloud.app.dxf_controller import DxfPageController
    from samcloud.assistant.service import AssistantService

    controller = DxfPageController(project)
    keys = [str(level["id"]) for level in controller.available_levels()] if controller.mode == "indoor" else ["site"]
    services = [AssistantService(project, key, mode=controller.mode) for key in keys or ["site"]]
    return [service for service in services if service.is_available()[0]]


def _viewer_transform(service: Any) -> np.ndarray:
    """4x4 from the service's metres (absolute heights) to the viewer frame."""
    from samcloud.app.potree_viewer import local_to_viewer_matrix
    from samcloud.drone import frames
    from samcloud.pointcloud.georeference import SCAN_TRANSLATION, enu_to_target, load_georeference

    offset = service.view_frame().get("origin_offset")
    matrix = np.eye(4)
    if offset is None:
        from samcloud.assistant.photos import _frame

        plan = service.model()
        corners = np.vstack([np.zeros(3), np.eye(3)]) * float(plan.units_per_metre or 1.0)
        mapped = np.asarray(_frame(plan).to_original(corners), dtype=float)
        matrix[:3, :3], matrix[:3, 3] = (mapped[1:] - mapped[0]).T, mapped[0]
        georeference = Path(service.project) / "products" / "georeference.json"
        if georeference.is_file():
            data = load_georeference(georeference)
            if data.get("method") == SCAN_TRANSLATION and data.get("crs") != "LOCAL":  # the viewer shows the reduced cloud
                matrix[:3, 3] -= enu_to_target(np.zeros((1, 3)), data, data["crs"])[0]
        return matrix
    if not frames.has_project_reference(service.project):
        matrix[:3, :3] *= float(frames.unreferenced_frame(service.project).units_per_metre)
        return matrix
    values = local_to_viewer_matrix(service.project, offset)
    if values is None:
        raise ValueError("no transform between the point cloud and the model")
    return np.asarray(values, dtype=float).reshape(4, 4)


def _absolute(service: Any, marking: dict[str, Any]) -> list[float]:
    frame = service.view_frame()
    offset = frame.get("origin_offset")
    base = -float(offset[2]) if offset is not None else float(frame.get("floor_z") or 0.0)
    return [float(marking["x"]), float(marking["y"]), float(marking["z"]) + base, 1.0]


def list_markings(project: Path) -> list[dict[str, Any]]:
    """``[{"id", "label", "position"}]`` of all open markings in the viewer frame."""
    rows = []
    for service in _services(project):
        items = service.markings()
        if not items:
            continue
        try:
            matrix = _viewer_transform(service)
        except Exception as error:  # noqa: BLE001 - one unreadable storey must not hide the others
            LOGGER.info("cloud markings: no viewer transform (%s)", type(error).__name__)
            continue
        for item in items:
            position = matrix @ np.asarray(_absolute(service, item))
            rows.append({"id": f"{service.level_id}:{item['id']}", "label": service.chip_label(item),
                         "position": [round(float(value), 4) for value in position[:3]]})
    return rows


def add_marking(project: Path, position: Any) -> dict[str, Any]:
    """Store a marking at a viewer position in the storey it lies in.  Raises ``ValueError`` when nothing fits."""
    point = np.asarray(position, dtype=float).reshape(-1)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("position must be three numbers")
    best: tuple[float, Any, np.ndarray] | None = None
    for service in _services(project):
        local = (np.linalg.inv(_viewer_transform(service)) @ np.append(point, 1.0))[:3]
        frame = service.view_frame()
        height = 0.0 if frame.get("origin_offset") is not None else float(local[2]) - float(frame.get("floor_z") or 0.0)
        if height >= -FLOOR_TOLERANCE_M and (best is None or height < best[0]):
            best = (height, service, local)  # the highest floor below the click
    if best is None:
        raise ValueError("no storey with a plan at this place")
    _height, service, local = best
    marking = service.add_marking(float(local[0]), float(local[1]), float(local[2]), view="cloud")
    return {"id": f"{service.level_id}:{marking['id']}", "label": service.chip_label(marking),
            "position": [float(value) for value in point]}


def markings_endpoint(project: Path | None) -> str | None:
    """The endpoint for the viewer when the assistant can take markings for this project; registers the routes."""
    if project is None or not _services(Path(project)):
        return None
    _register_routes()
    return MARKINGS_URL


def _register_routes() -> None:
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    from nicegui import app
    from starlette.responses import JSONResponse

    from samcloud.app.state import state
    from samcloud.assistant.history import HistoryError

    @app.get(MARKINGS_URL)
    def markings():
        project = state.active_project_directory
        return JSONResponse({"markings": list_markings(Path(project)) if project is not None else []},
                            headers={"Cache-Control": "no-store"})

    @app.post(MARKINGS_URL)
    def new_marking(payload: dict[str, object]):
        project = state.active_project_directory
        if project is None:
            return JSONResponse({"error": t("app.errors.no_project")}, status_code=404)
        try:
            return JSONResponse(add_marking(Path(project), payload.get("position")))
        except HistoryError as error:
            return JSONResponse({"error": t(error.key, **error.params)}, status_code=409)
        except (OSError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            LOGGER.info("cloud markings: not stored (%s)", error)
            return JSONResponse({"error": t("assistant.marking.no_storey")}, status_code=400)

    _ROUTES_REGISTERED = True


__all__ = ["MARKINGS_URL", "add_marking", "list_markings", "markings_endpoint"]
