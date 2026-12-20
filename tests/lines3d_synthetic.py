# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic room for the 3D line mapping tests: known 3D edges, pinhole cameras inside the room (convex, so
every edge in front of a camera is visible), projected 2D segments with noise, fragments and clutter."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from samcloud.lines3d.cameras import View

LOW = np.array([0.137, -0.213, 0.052])
HIGH = np.array([6.311, 4.069, 2.613])


def room_lines() -> np.ndarray:
    """(L, 2, 3) edges of the room, a window, a door and a few wall panels (none on round coordinates)."""
    x0, y0, z0 = LOW
    x1, y1, z1 = HIGH
    corners = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)])
    edges = [(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    lines = [corners[[a, b]] for a, b in edges]
    # window on the wall x = x0
    wy0, wy1, wz0, wz1 = 1.137, 2.473, 0.931, 2.017
    window = [[(x0, wy0, wz0), (x0, wy1, wz0)], [(x0, wy0, wz1), (x0, wy1, wz1)],
              [(x0, wy0, wz0), (x0, wy0, wz1)], [(x0, wy1, wz0), (x0, wy1, wz1)]]
    # door on the wall y = y0
    dx0, dx1, dz1 = 2.213, 3.097, 2.071
    door = [[(dx0, y0, z0), (dx0, y0, dz1)], [(dx1, y0, z0), (dx1, y0, dz1)], [(dx0, y0, dz1), (dx1, y0, dz1)]]
    # panels on the walls x = x1 and y = y1 (a slanted one too)
    panels = [[(x1, 0.511, 1.203), (x1, 3.377, 1.203)], [(x1, 0.511, 0.391), (x1, 3.377, 0.391)],
              [(1.023, y1, 0.733), (4.861, y1, 1.657)], [(5.101, y1, 0.231), (5.101, y1, 2.287)]]
    lines += [np.array(seg, dtype=float) for seg in window + door + panels]
    return np.array(lines)


def look_at(eye, target, width=1200, height=900, fov_deg=80.0, index=0, name="cam") -> View:
    eye = np.asarray(eye, float)
    forward = np.asarray(target, float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    f = 0.5 * width / math.tan(math.radians(fov_deg) / 2)
    return View(index, name, rotation, -rotation @ eye, f, f, width / 2 - 0.37, height / 2 + 0.21, width, height)


def room_cameras(count: int = 16, seed: int = 3) -> list[View]:
    """Cameras on an ellipse inside the room, each looking at a different part of the walls."""
    rng = np.random.default_rng(seed)
    centre = 0.5 * (LOW + HIGH)
    views = []
    for k in range(count):
        a = 2 * math.pi * k / count
        eye = centre + np.array([1.7 * math.cos(a), 1.1 * math.sin(a), 0.0]) + rng.normal(0, 0.05, 3)
        eye[2] = 1.43 + 0.1 * math.sin(3 * a)
        yaw = a + math.pi + 0.9 * math.sin(2.3 * k)  # look across the room, varied
        target = eye + np.array([math.cos(yaw), math.sin(yaw), -0.08 + 0.05 * math.cos(k)])
        views.append(look_at(eye, target, index=k + 1, name=f"img_{k:03d}.png"))
    return views


def project_segment(view: View, a: np.ndarray, b: np.ndarray, near: float = 0.1) -> np.ndarray | None:
    """Projected and image-clipped 2D segment (4,) of the 3D segment a-b, or None."""
    za = (view.rotation @ a + view.translation)[2]
    zb = (view.rotation @ b + view.translation)[2]
    if za < near and zb < near:
        return None
    if za < near:
        a = a + (near - za) / (zb - za) * (b - a)
    elif zb < near:
        b = b + (near - zb) / (za - zb) * (a - b)
    uv, _ = view.project(np.stack([a, b]))
    p, q = uv[0], uv[1]
    # Liang-Barsky clip to the image
    t0, t1 = 0.0, 1.0
    d = q - p
    for pv, dv, lo, hi in ((p[0], d[0], 0.0, view.width - 1.0), (p[1], d[1], 0.0, view.height - 1.0)):
        for num, den in ((pv - lo, -dv), (hi - pv, dv)):
            if abs(den) < 1e-12:
                if num < 0:
                    return None
                continue
            r = num / den
            if den < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
    if t0 >= t1:
        return None
    return np.concatenate([p + t0 * d, p + t1 * d])


def observe(views: list[View], lines: np.ndarray, *, seed: int = 7, perp_noise: float = 0.3, clutter: int = 25,
            fragment_share: float = 0.3, min_length: float = 25.0, only_views: dict[int, list[int]] | None = None) -> list[np.ndarray]:
    """2D segments per view: noisy projections (perpendicular noise, shortened ends, random fragments) plus clutter.

    ``only_views`` maps a line index to the view indices that may see it (others drop it)."""
    rng = np.random.default_rng(seed)
    result = []
    for k, view in enumerate(views):
        segments = []
        for li, (a, b) in enumerate(lines):
            if only_views is not None and li in only_views and k not in only_views[li]:
                continue
            seg = project_segment(view, a, b)
            if seg is None:
                continue
            p, q = seg[:2], seg[2:]
            length = np.linalg.norm(q - p)
            if length < min_length:
                continue
            u = (q - p) / length
            n = np.array([-u[1], u[0]])
            s0, s1 = rng.uniform(0.0, 0.08), rng.uniform(0.0, 0.08)
            p2 = p + s0 * length * u + rng.normal(0, perp_noise) * n
            q2 = q - s1 * length * u + rng.normal(0, perp_noise) * n
            if rng.random() < fragment_share and length > 120:
                cut = rng.uniform(0.35, 0.65)
                m = p2 + cut * (q2 - p2)
                gap = rng.uniform(3, 15) * u
                segments.append(np.r_[p2, m - gap])
                segments.append(np.r_[m + gap, q2])
            else:
                segments.append(np.r_[p2, q2])
        for _ in range(clutter):
            c = rng.uniform([0, 0], [view.width, view.height])
            ang = rng.uniform(0, math.pi)
            half = rng.uniform(15, 80)
            d = half * np.array([math.cos(ang), math.sin(ang)])
            segments.append(np.r_[c - d, c + d])
        result.append(np.array(segments, dtype=np.float32).reshape(-1, 4))
    return result


def wall_points(count: int = 60000, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Points on the room's walls, floor and ceiling (class ids 2 wall, 3 ceiling, 4 floor; window points 6)."""
    rng = np.random.default_rng(seed)
    xyz, cls = [], []
    per = count // 6
    for axis in range(3):
        for side, value in ((0, LOW[axis]), (1, HIGH[axis])):
            p = rng.uniform(LOW, HIGH, (per, 3))
            p[:, axis] = value + rng.normal(0, 0.002, per)
            c = np.full(per, 2 if axis < 2 else (4 if side == 0 else 3), dtype=np.uint8)
            if axis == 0 and side == 0:
                inside = (p[:, 1] > 1.137) & (p[:, 1] < 2.473) & (p[:, 2] > 0.931) & (p[:, 2] < 2.017)
                c[inside] = 6
            xyz.append(p)
            cls.append(c)
    return np.concatenate(xyz), np.concatenate(cls)


def line_errors(found: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each found line: max end point distance to the best-matching true (infinite) line and the angle (deg)."""
    dist = np.full(len(found), np.inf)
    angle = np.full(len(found), 90.0)
    tu = truth[:, 1] - truth[:, 0]
    tu /= np.linalg.norm(tu, axis=1)[:, None]
    for i, (a, b) in enumerate(found):
        u = (b - a) / np.linalg.norm(b - a)
        ang = np.degrees(np.arccos(np.clip(np.abs(tu @ u), 0, 1)))
        d = []
        for p in (a, b):
            rel = p - truth[:, 0]
            along = np.einsum("ij,ij->i", rel, tu)
            d.append(np.linalg.norm(rel - along[:, None] * tu, axis=1))
        dmax = np.maximum(d[0], d[1])
        j = int(np.argmin(dmax + 0.01 * ang))
        dist[i], angle[i] = dmax[j], ang[j]
    return dist, angle


def write_text_model(folder: Path, views: list[View]) -> None:
    """COLMAP text model (PINHOLE cameras, no points) for ``views``."""
    from scipy.spatial.transform import Rotation

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "cameras.txt").open("w") as cams, (folder / "images.txt").open("w") as imgs:
        cams.write("# Camera list\n")
        imgs.write("# Image list\n")
        for k, v in enumerate(views, 1):
            cams.write(f"{k} PINHOLE {v.width} {v.height} {v.fx} {v.fy} {v.cx} {v.cy}\n")
            x, y, z, w = Rotation.from_matrix(v.rotation).as_quat()
            t = v.translation
            imgs.write(f"{k} {w} {x} {y} {z} {t[0]} {t[1]} {t[2]} {k} {v.name}\n\n")
    (folder / "points3D.txt").write_text("# 3D point list\n")


def _clip_near(cam: np.ndarray, near: float = 0.05) -> np.ndarray:
    """Sutherland-Hodgman clip of a camera-frame polygon against z >= near."""
    out = []
    n = len(cam)
    for k in range(n):
        a, b = cam[k], cam[(k + 1) % n]
        ina, inb = a[2] >= near, b[2] >= near
        if ina:
            out.append(a)
        if ina != inb:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def room_faces() -> list[tuple[np.ndarray, int]]:
    """Polygons (3D, grey value) whose borders are exactly the edges of :func:`room_lines` (walls, floor,
    ceiling, window, door and panel strips on the wall side of each panel line)."""
    x0, y0, z0 = LOW
    x1, y1, z1 = HIGH
    faces = [
        (np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]), 95),     # floor
        (np.array([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]), 225),    # ceiling
        (np.array([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]]), 175),    # wall x0
        (np.array([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]), 150),    # wall x1
        (np.array([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]), 200),    # wall y0
        (np.array([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]), 130),    # wall y1
    ]
    decals = [
        (np.array([[x0, 1.137, 0.931], [x0, 2.473, 0.931], [x0, 2.473, 2.017], [x0, 1.137, 2.017]]), 60),   # window
        (np.array([[2.213, y0, z0], [3.097, y0, z0], [3.097, y0, 2.071], [2.213, y0, 2.071]]), 90),         # door
        (np.array([[x1, 0.511, 1.203], [x1, 3.377, 1.203], [x1, 3.377, 1.353], [x1, 0.511, 1.353]]), 70),   # panel strips
        (np.array([[x1, 0.511, 0.241], [x1, 3.377, 0.241], [x1, 3.377, 0.391], [x1, 0.511, 0.391]]), 70),
        (np.array([[1.023, y1, 0.733], [4.861, y1, 1.657], [4.861, y1, 1.807], [1.023, y1, 0.883]]), 60),
        (np.array([[5.101, y1, 0.231], [5.251, y1, 0.231], [5.251, y1, 2.287], [5.101, y1, 2.287]]), 60),
    ]
    return faces + decals


def render_room(view: View, lines: np.ndarray | None = None) -> np.ndarray:
    """Greyscale image of the room's faces (inside view, convex room: walls first, decals on top) with light noise."""
    import cv2

    rng = np.random.default_rng(view.index)
    image = np.full((view.height, view.width), 128, np.uint8)
    for polygon, grey in room_faces():
        cam = polygon @ view.rotation.T + view.translation
        cam = _clip_near(cam)
        if len(cam) < 3:
            continue
        uv = np.stack([view.fx * cam[:, 0] / cam[:, 2] + view.cx, view.fy * cam[:, 1] / cam[:, 2] + view.cy], axis=1)
        cv2.fillPoly(image, [np.round((uv + 0.5) * 16 - 8).astype(np.int32)], int(grey), cv2.LINE_AA, shift=4)
    noise = rng.normal(0, 2.0, image.shape)
    return np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def face_edges() -> np.ndarray:
    """(E, 2, 3) every border edge of :func:`room_faces` (what a detector can see in :func:`render_room`)."""
    edges = []
    for polygon, _ in room_faces():
        for k in range(len(polygon)):
            edges.append(np.stack([polygon[k], polygon[(k + 1) % len(polygon)]]))
    return np.array(edges)
