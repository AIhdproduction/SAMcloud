# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Check accepted horizontal surfaces against edges in registered source photos."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from samcloud.bim.furniture_helper.views import candidate_views, group_frames, render
from samcloud.tools.class_audit.cameras import project_np

from .geometry import _perimeter_points
from samcloud.core.images import read_stored

_LOGGER = logging.getLogger(__name__)


def _edge_support(image: np.ndarray, valid: np.ndarray, uv: np.ndarray) -> np.ndarray | None:
    """Fraction of each projected rim within two pixels of an edge, on common visible samples."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 100)
    interior = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    edges[~interior] = 0
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    x, y = np.rint(uv).astype(int).transpose(2, 0, 1)
    h, w = gray.shape
    inside = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(axis=0)
    x, y = x[:, inside], y[:, inside]
    keep = interior[y, x].all(axis=0)
    if keep.sum() < 0.6 * uv.shape[1]:
        return None
    return (distance[y[:, keep], x[:, keep]] <= 2).mean(axis=1)


def _check_rim(part, upm, to_camera, frames, read):
    polygon = Polygon(part["outline"])
    xy = _perimeter_points(polygon, 0.025 * upm)
    centre = np.array(polygon.centroid.coords[0])
    # Control projections distinguish the rim from a textured background.
    variants = [(1, 0), (1, -0.06), (1, 0.06), (0.90, 0), (1.10, 0)]
    local = np.vstack([np.column_stack((centre + (xy - centre) * scale, np.full(len(xy), part["z_max"] + dz * upm)))
                       for scale, dz in variants])
    samples = to_camera(local)
    scores = []
    for view in candidate_views(frames, samples[:len(xy)], np.empty((0, 3)), limit=3, size=320):
        u, v, z = project_np(view.camera, samples)
        if np.any(z <= 0.05):
            continue
        image, valid = render(view.frame, view.camera, read)
        score = _edge_support(image, valid, np.column_stack((u, v)).reshape(len(variants), -1, 2))
        if score is not None:
            scores.append(score)
    if not scores:
        return {"status": "unavailable", "views": 0}
    support = np.median(scores, axis=0)
    height = support[0] - max(support[1:3])
    outline = support[0] - max(support[3:])
    confirmed = len(scores) >= 2 and support[0] >= 0.30 and min(height, outline) >= 0.05
    return {"status": "confirmed" if confirmed else "uncertain", "views": len(scores),
            "edge_support": round(float(support[0]), 3), "height_gain": round(float(height), 3),
            "outline_gain": round(float(outline), 3)}


def check_furniture(items: list[Any], project: Path, frame: Any, upm: float) -> None:
    """Record independent photo evidence. Occlusion or missing photos never override a scan fit."""
    from samcloud.assistant import photos

    try:
        model = photos._model(project)
        if model is None:
            return
        frames = group_frames(model.views)
    except Exception:
        _LOGGER.warning("Could not load furniture photo views", exc_info=True)
        return

    def read(view):
        path = model.layout.image_path(view.name)
        return read_stored(path) if path else None

    def to_camera(local):
        return photos._world_to_camera(model, project, frame.to_original(local), "frame")

    for item in items:
        if (item.fit or {}).get("model") not in ("table", "chair"):
            continue
        part = next((s for s in item.solids or [] if s["role"] in ("seat", "top")), None)
        if part is not None:
            try:
                item.fit["photo_check"] = _check_rim(part, upm, to_camera, frames, read)
            except Exception:
                _LOGGER.warning("Could not check furniture %s against photos", item.id, exc_info=True)
