# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Headless numpy z-buffer splat renderer with fixed virtual cameras (no open3d / GPU context needed)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .cameras import View, look_at, project_np, zbuffer

BACKGROUND = (255, 255, 255)
MAX_RENDER_POINTS = 3_000_000


def spot_cameras(box_min, box_max, margin: float, width: int = 720, height: int = 540, fov_deg: float = 45.0,
                 elevation_deg: float = 35.0, azimuths=(35.0, 155.0, 275.0)) -> list[dict]:
    """Three oblique cameras and one top camera around a box (compact look-at dicts for spot files)."""
    lo, hi = np.asarray(box_min, float) - margin, np.asarray(box_max, float) + margin
    centre = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
    half_fov = math.radians(fov_deg) / 2 * min(1.0, height / width)
    distance = radius / math.sin(half_fov) * 1.02
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def fitted(direction, up, name):
        """Move the camera along ``direction`` until the margin box just fills the frame."""
        d = distance
        for _ in range(6):
            cam = {"name": name, "eye": (centre + d * direction).round(4).tolist(),
                   "target": centre.round(4).tolist(), "up": up, "fov_deg": fov_deg, "width": width,
                   "height": height}
            u, v, z = project_np(View.from_dict(cam), corners)
            if np.any(z <= 1e-3):
                d *= 1.5
                continue
            extent = max(np.max(np.abs(u - width / 2)) / (width / 2), np.max(np.abs(v - height / 2)) / (height / 2))
            if 0.9 <= extent <= 0.97:
                break
            d *= 0.5 + 0.5 * extent / 0.93
        return cam

    cams = []
    for k, azimuth in enumerate(azimuths):
        a, e = math.radians(azimuth), math.radians(elevation_deg)
        direction = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        cams.append(fitted(direction, [0, 0, 1], f"oblique_{k}"))
    cams.append(fitted(np.array([0.0, 0.0, 1.0]), [0, 1, 0], "top"))
    return cams


def point_spacing(xyz: np.ndarray, sample: int = 3000) -> float:
    if len(xyz) < 10:
        return 0.05
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    tree_points = xyz
    if len(xyz) > 500_000:  # surface density: spacing scales with sqrt of the subsampling factor
        tree_points = xyz[rng.choice(len(xyz), 500_000, replace=False)]
    pick = tree_points[rng.choice(len(tree_points), min(sample, len(tree_points)), replace=False)]
    distance, _ = cKDTree(tree_points).query(pick, k=2, workers=-1)
    spacing = float(np.median(distance[:, 1])) or 0.01
    return spacing * float(np.sqrt(len(tree_points) / len(xyz)))


def eye_dome(depth: np.ndarray, strength: float = 12.0) -> np.ndarray:
    """Eye-dome lighting factor (0..1) from a depth image (inf = empty)."""
    filled = np.isfinite(depth)
    logd = np.where(filled, np.log(np.where(filled, depth, 1.0)), np.nan)
    response = np.zeros_like(depth, dtype=np.float32)
    padded = np.pad(logd, 1, constant_values=np.nan)
    h, w = depth.shape
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        neighbour = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        diff = logd - neighbour
        diff = np.where(np.isnan(neighbour), 0.0, diff)  # holes of sparse splats must not draw black dots
        response += np.nan_to_num(np.maximum(diff, 0.0), nan=0.0)
    return np.exp(-strength * response).astype(np.float32)


def render_view(xyz: np.ndarray, colours: np.ndarray, view: View, splat: int | None = None,
                spacing: float | None = None, shade: bool = True) -> np.ndarray:
    """Render points (N,3) with colours (N,3 uint8) into an (H, W, 3) uint8 image."""
    image = np.empty((view.height, view.width, 3), dtype=np.uint8)
    image[:] = BACKGROUND
    if not len(xyz):
        return image
    u, v, z = project_np(view, xyz)
    keep = (z > 1e-3) & (u > -10) & (u < view.width + 10) & (v > -10) & (v < view.height + 10)
    u, v, z, colours = u[keep], v[keep], z[keep], colours[keep]
    if not len(z):
        return image
    if splat is None:
        spacing = spacing or point_spacing(xyz)
        pixels = view.fx * spacing / float(np.median(z))
        splat = int(np.clip(math.ceil(pixels * 2.0), 1, 9))
    depth, owner = zbuffer(u, v, z, view.width, view.height, splat=splat)
    filled = owner >= 0
    image[filled] = colours[owner[filled]]
    if shade:
        factor = eye_dome(depth)
        image = (image.astype(np.float32) * np.where(filled, factor, 1.0)[..., None]).clip(0, 255).astype(np.uint8)
    return image


def draw_box(image: np.ndarray, view: View, box_min, box_max, colour=(0, 0, 0), thickness: int = 1) -> None:
    import cv2

    lo, hi = np.asarray(box_min, float), np.asarray(box_max, float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    u, v, z = project_np(view, corners)
    if np.any(z <= 1e-3):
        return
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    for a, b in edges:
        cv2.line(image, (int(u[a]), int(v[a])), (int(u[b]), int(v[b])), colour, thickness, cv2.LINE_AA)


def label(image: np.ndarray, text: str, origin=(6, 18), scale: float = 0.5) -> None:
    import cv2

    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def legend(class_ids, table, width: int, extra: list[tuple[str, tuple]] | None = None) -> np.ndarray:
    """Legend strip for the class ids (and extra (name, rgb) entries)."""
    import cv2

    entries = [(f"{int(i)} {table.name(int(i))}", tuple(int(c) for c in table.colours[int(i)])) for i in class_ids]
    entries += extra or []
    per_row = max(1, width // 210)
    rows = max(1, math.ceil(len(entries) / per_row))
    strip = np.full((rows * 22 + 6, width, 3), 255, dtype=np.uint8)
    for k, (text, colour) in enumerate(entries):
        x, y = 6 + (k % per_row) * 210, 6 + (k // per_row) * 22
        cv2.rectangle(strip, (x, y), (x + 16, y + 16), tuple(int(c) for c in colour), -1)  # strip is RGB
        cv2.rectangle(strip, (x, y), (x + 16, y + 16), (0, 0, 0), 1)
        cv2.putText(strip, text[:26], (x + 22, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return strip


def grid(panels: list[list[np.ndarray]], pad: int = 4) -> np.ndarray:
    """Stack rows of equally sized RGB panels with white padding."""
    rows = []
    width = max(sum(p.shape[1] for p in row) + pad * (len(row) - 1) for row in panels)
    for row in panels:
        height = max(p.shape[0] for p in row)
        line = np.full((height, width, 3), 255, dtype=np.uint8)
        x = 0
        for panel in row:
            line[:panel.shape[0], x:x + panel.shape[1]] = panel
            x += panel.shape[1] + pad
        rows.append(line)
        rows.append(np.full((pad, width, 3), 255, dtype=np.uint8))
    return np.concatenate(rows[:-1], axis=0)


def save_rgb(path: Path, image: np.ndarray) -> Path:
    import cv2

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.ascontiguousarray(image[..., ::-1])):
        raise OSError(f"Could not write {path}")
    return Path(path)


def render_spot(clouds: list, spot: dict, table, out_path: Path, *, class_filter: list[int] | None = None,
                rgb_row: bool = True, labels: list[str] | None = None, title: str = "") -> Path:
    """Sheet with one row per cloud (class colours) plus an optional RGB row, 4 fixed spot cameras each."""
    margin = float(spot.get("margin", 0.3))
    lo = np.asarray(spot["box_min"], float) - margin
    hi = np.asarray(spot["box_max"], float) + margin
    views = [View.from_dict(cam) for cam in spot["cameras"]]
    rows, present = [], set()
    rgb_source = None
    for k, cloud in enumerate(clouds):
        mask = np.all((cloud.xyz >= lo) & (cloud.xyz <= hi), axis=1)
        if class_filter:
            mask &= np.isin(cloud.cls, class_filter)
        idx = np.flatnonzero(mask)
        if len(idx) > MAX_RENDER_POINTS:  # keeps huge spots (whole facades, terrain) fast; splats grow to match
            idx = np.sort(np.random.default_rng(0).choice(idx, MAX_RENDER_POINTS, replace=False))
            mask = np.zeros(len(cloud.xyz), dtype=bool)
            mask[idx] = True
        xyz, cls = cloud.xyz[idx], cloud.cls[idx]
        present.update(np.unique(cls).tolist())
        spacing = point_spacing(xyz)
        colours = table.colours[cls]
        name = (labels[k] if labels and k < len(labels) else f"cloud {chr(65 + k)}")
        row = []
        for view in views:
            panel = render_view(xyz, colours, view, spacing=spacing)
            draw_box(panel, view, spot["box_min"], spot["box_max"])
            label(panel, f"{name} | {view.name} | {len(xyz):,} pts")
            row.append(panel)
        rows.append(row)
        if rgb_row and rgb_source is None and cloud.rgb is not None:
            rgb_source = (xyz, cloud.rgb[mask], spacing)
    if rgb_source is not None:
        xyz, rgb, spacing = rgb_source
        row = []
        for view in views:
            panel = render_view(xyz, rgb, view, spacing=spacing, shade=False)
            draw_box(panel, view, spot["box_min"], spot["box_max"], colour=(255, 0, 255))
            label(panel, f"RGB | {view.name}")
            row.append(panel)
        rows.append(row)
    sheet = grid(rows)
    header = np.full((26, sheet.shape[1], 3), 255, dtype=np.uint8)
    label(header, title or f"spot {spot['id']} ({spot.get('kind', '')})", origin=(6, 19), scale=0.55)
    sheet = np.concatenate([header, sheet, legend(sorted(present), table, sheet.shape[1])], axis=0)
    return save_rgb(out_path, sheet)
