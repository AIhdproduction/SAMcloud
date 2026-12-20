# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic depth maps for the depth tests: pinhole cameras looking at a few boxes on a floor, rendered with a small
z-buffer rasteriser (no GPU, no project data).  World = plan native coordinates (units_per_metre 1)."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from samcloud.assistant.review_depth import DepthSource, DepthView, box_triangles

WIDTH, HEIGHT, FOCAL = 128, 96, 110.0


def look_at(centre: Iterable[float], target: Iterable[float], name: str) -> DepthView:
    """A camera at ``centre`` looking at ``target`` (COLMAP convention: x right, y down, z forward)."""
    c, t = np.asarray(list(centre), float), np.asarray(list(target), float)
    forward = (t - c) / np.linalg.norm(t - c)
    right = np.cross(forward, np.asarray((0.0, 0.0, 1.0)))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.vstack([right, down, forward])
    return DepthView(name, rotation, -rotation @ c, FOCAL, FOCAL, WIDTH / 2.0, HEIGHT / 2.0, WIDTH, HEIGHT)


def floor_tiles(x0: float, x1: float, y0: float, y1: float, z: float, step: float = 0.2) -> np.ndarray:
    tris = []
    for x in np.arange(x0, x1 - 1e-9, step):
        for y in np.arange(y0, y1 - 1e-9, step):
            a, b, c, d = (x, y, z), (x + step, y, z), (x + step, y + step, z), (x, y + step, z)
            tris += [[a, b, c], [a, c, d]]
    return np.asarray(tris, float)


def render(view: DepthView, triangles: np.ndarray) -> np.ndarray:
    """Perspective-correct z-buffer of ``triangles`` (world) in ``view`` (0 = nothing seen)."""
    depth = np.full((view.height, view.width), np.inf)
    ys, xs = np.mgrid[0:view.height, 0:view.width]
    px, py = xs + 0.5, ys + 0.5
    for tri in np.asarray(triangles, float).reshape(-1, 3, 3):
        cam = tri @ view.rotation.T + view.translation
        if np.any(cam[:, 2] <= 0.05):
            continue
        u = view.fx * cam[:, 0] / cam[:, 2] + view.cx
        v = view.fy * cam[:, 1] / cam[:, 2] + view.cy
        x0, x1 = int(max(0, np.floor(u.min()))), int(min(view.width, np.ceil(u.max()) + 1))
        y0, y1 = int(max(0, np.floor(v.min()))), int(min(view.height, np.ceil(v.max()) + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
        if abs(area) < 1e-12:
            continue
        sx, sy = px[y0:y1, x0:x1], py[y0:y1, x0:x1]
        w0 = ((u[1] - sx) * (v[2] - sy) - (u[2] - sx) * (v[1] - sy)) / area
        w1 = ((u[2] - sx) * (v[0] - sy) - (u[0] - sx) * (v[2] - sy)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        inverse = w0 / cam[0, 2] + w1 / cam[1, 2] + w2 / cam[2, 2]
        z = 1.0 / np.where(inverse > 0, inverse, np.inf)
        window = depth[y0:y1, x0:x1]
        update = inside & (z < window)
        window[update] = z[update]
    depth[~np.isfinite(depth)] = 0.0
    return depth.astype(np.float32)


def ring(x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def ring_views(target: Iterable[float], radius: float = 2.4, height: float = 1.7, count: int = 4) -> list[DepthView]:
    tx, ty, tz = (float(v) for v in target)
    views = []
    for index in range(count):
        angle = 2.0 * np.pi * (index + 0.125) / count
        views.append(look_at((tx + radius * np.cos(angle), ty + radius * np.sin(angle), height), (tx, ty, tz),
                             f"view_{index}"))
    return views


def scene_source(scene_triangles: np.ndarray, views: list[DepthView], *, kind: str = "indoor",
                 source: str = "registered") -> DepthSource:
    """A depth source whose maps are rendered from the TRUE scene (identity camera mapping, metres)."""
    for view in views:
        view.depth = render(view, scene_triangles)
    return DepthSource(views, lambda points: np.asarray(points, float), 1.0, kind=kind,
                       status={"available": True, "source": source, "views": len(views)})


def box_scene(boxes: list[tuple[float, float, float, float, float, float]], floor: tuple[float, float, float, float],
              floor_z: float) -> np.ndarray:
    """Floor tiles plus boxes ``(x0, x1, y0, y1, z0, z1)`` (world)."""
    parts = [floor_tiles(*floor, floor_z)]
    for x0, x1, y0, y1, z0, z1 in boxes:
        parts.append(box_triangles(ring(x0, x1, y0, y1), z0, z1))
    return np.concatenate(parts)
