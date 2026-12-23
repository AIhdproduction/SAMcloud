# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Cameras for the class audit: dense views, virtual look-at cameras, projection, z-buffers, frame checks."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class View:
    """Pinhole camera, COLMAP convention (x right, y down, z forward, world -> camera ``R @ X + t``)."""

    index: int
    name: str
    rotation: np.ndarray
    translation: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def center(self) -> np.ndarray:
        return -self.rotation.T @ self.translation

    @property
    def forward(self) -> np.ndarray:
        return self.rotation[2]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rotation": np.asarray(self.rotation).tolist(),
            "translation": np.asarray(self.translation).tolist(),
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, data: dict, index: int = 0) -> "View":
        if "eye" in data:  # compact look-at form stored in spot files
            return look_at(
                data["eye"],
                data["target"],
                data.get("up", [0, 0, 1]),
                float(data.get("fov_deg", 50)),
                int(data.get("width", 800)),
                int(data.get("height", 600)),
                data.get("name", "virtual"),
            )
        return cls(
            index,
            data["name"],
            np.asarray(data["rotation"], float),
            np.asarray(data["translation"], float),
            float(data["fx"]),
            float(data["fy"]),
            float(data["cx"]),
            float(data["cy"]),
            int(data["width"]),
            int(data["height"]),
        )


def load_dense_views(sparse_dir: Path) -> list[View]:
    """Dense views in COLMAP's MVS order (= the indices of fused.ply.vis); reuses plane_fill.load_views."""
    from samcloud.colmap.plane_fill import load_views

    return [
        View(
            v.index,
            v.name,
            np.asarray(v.rotation, float),
            np.asarray(v.translation, float),
            float(v.fx),
            float(v.fy),
            float(v.cx),
            float(v.cy),
            int(v.width),
            int(v.height),
        )
        for v in load_views(Path(sparse_dir))
    ]


def look_at(
    eye,
    target,
    up=(0, 0, 1),
    fov_deg: float = 50.0,
    width: int = 800,
    height: int = 600,
    name: str = "virtual",
) -> View:
    eye, target, up = (np.asarray(value, dtype=float) for value in (eye, target, up))
    forward = target - eye
    forward /= np.linalg.norm(forward) or 1.0
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:  # looking straight along up: pick +y as screen-up
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    f = 0.5 * width / math.tan(math.radians(fov_deg) / 2.0)
    return View(
        0,
        name,
        rotation,
        -rotation @ eye,
        f,
        f,
        width / 2.0,
        height / 2.0,
        int(width),
        int(height),
    )


def project_np(view: View, xyz: np.ndarray, near: float = 1e-3):
    """(u, v, z) float arrays; z <= near marks points behind the camera."""
    cam = xyz.astype(np.float64, copy=False) @ view.rotation.T + view.translation
    z = cam[:, 2]
    safe = np.where(z > near, z, np.inf)
    u = view.fx * cam[:, 0] / safe + view.cx
    v = view.fy * cam[:, 1] / safe + view.cy
    return u, v, z


class Projector:
    """Projects one (large) cloud into many views; keeps it on the GPU when torch + CUDA are available."""

    def __init__(self, xyz: np.ndarray, device: str | None = None):
        self.xyz = xyz
        self.torch = None
        self.points = None
        try:
            import torch

            if device is None:
                device = "cuda" if torch.cuda.is_available() else None
            if device is not None:
                self.torch = torch
                self.device = device
                self.points = torch.as_tensor(
                    np.ascontiguousarray(xyz, dtype=np.float32), device=device
                )
        except Exception:  # noqa: BLE001 - numpy fallback
            self.torch = None

    def visible_in(
        self, view: View, near: float = 1e-3, margin: float = 0.0, rect=None
    ):
        """Indices and (u, v, z) of points in front of the camera and inside the image (or ``rect`` x0,y0,x1,y1)."""
        x0, y0, x1, y1 = (
            rect
            if rect is not None
            else (-margin, -margin, view.width + margin, view.height + margin)
        )
        if self.torch is not None:
            torch = self.torch
            rotation = torch.as_tensor(
                view.rotation, dtype=torch.float64, device=self.device
            )
            centre = torch.as_tensor(
                view.center, dtype=torch.float64, device=self.device
            )
            idx_all, u_all, v_all, z_all = [], [], [], []
            chunk = 20_000_000
            for start in range(0, len(self.points), chunk):
                block = self.points[start : start + chunk].double() - centre
                cam = block @ rotation.T
                z = cam[:, 2]
                keep = z > near
                u = (
                    view.fx * cam[:, 0] / torch.where(keep, z, torch.ones_like(z))
                    + view.cx
                )
                v = (
                    view.fy * cam[:, 1] / torch.where(keep, z, torch.ones_like(z))
                    + view.cy
                )
                keep &= (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
                idx = torch.nonzero(keep).squeeze(1)
                idx_all.append((idx + start).cpu().numpy())
                u_all.append(u[idx].float().cpu().numpy())
                v_all.append(v[idx].float().cpu().numpy())
                z_all.append(z[idx].float().cpu().numpy())
            return (
                np.concatenate(idx_all),
                np.concatenate(u_all),
                np.concatenate(v_all),
                np.concatenate(z_all),
            )
        idx_all, u_all, v_all, z_all = [], [], [], []
        for start in range(0, len(self.xyz), 5_000_000):
            u, v, z = project_np(view, self.xyz[start : start + 5_000_000], near)
            keep = (z > near) & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
            idx = np.flatnonzero(keep)
            idx_all.append(idx + start)
            u_all.append(u[idx].astype(np.float32))
            v_all.append(v[idx].astype(np.float32))
            z_all.append(z[idx].astype(np.float32))
        return (
            np.concatenate(idx_all),
            np.concatenate(u_all),
            np.concatenate(v_all),
            np.concatenate(z_all),
        )


# --------------------------------------------------------------------------- z-buffers
def zbuffer(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    width: int,
    height: int,
    scale: float = 1.0,
    splat: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest depth per pixel and the index (into u/v/z) of the winning point; -1 / inf where empty.

    ``scale`` < 1 renders a coarser buffer (e.g. 0.25 for occlusion culling). ``splat`` > 1 draws each point as a
    ``splat`` x ``splat`` square so sparse clouds close their holes.
    """
    w, h = max(1, int(math.ceil(width * scale))), max(1, int(math.ceil(height * scale)))
    ui = np.floor(np.asarray(u) * scale).astype(np.int64)
    vi = np.floor(np.asarray(v) * scale).astype(np.int64)
    order_ids = np.arange(len(ui))
    if splat > 1:
        offsets = np.arange(splat) - splat // 2
        dx, dy = np.meshgrid(offsets, offsets)
        ui = (ui[:, None] + dx.ravel()[None]).ravel()
        vi = (vi[:, None] + dy.ravel()[None]).ravel()
        order_ids = np.repeat(order_ids, splat * splat)
        zz = np.repeat(np.asarray(z), splat * splat)
    else:
        zz = np.asarray(z)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    flat = vi[inside] * w + ui[inside]
    zz, ids = zz[inside], order_ids[inside]
    depth = np.full(w * h, np.inf, dtype=np.float32)
    owner = np.full(w * h, -1, dtype=np.int64)
    if len(flat):
        order = np.lexsort((zz, flat))
        flat_sorted = flat[order]
        first = np.ones(len(flat_sorted), dtype=bool)
        first[1:] = flat_sorted[1:] != flat_sorted[:-1]
        take = order[first]
        depth[flat[take]] = zz[take]
        owner[flat[take]] = ids[take]
    return depth.reshape(h, w), owner.reshape(h, w)


def visible_points(
    u,
    v,
    z,
    width,
    height,
    depth_map: np.ndarray | None = None,
    abs_tol: float = 0.03,
    rel_tol: float = 0.01,
    zbuffer_scale: float = 0.25,
) -> np.ndarray:
    """Occlusion cull: COLMAP depth where measured, else a coarse point z-buffer. Returns a boolean mask."""
    u, v, z = np.asarray(u), np.asarray(v), np.asarray(z)
    tol = abs_tol + rel_tol * z
    coarse, _ = zbuffer(
        u, v, z, width, height, scale=zbuffer_scale, splat=3
    )  # closes gaps of near surfaces
    cu = np.clip((u * zbuffer_scale).astype(np.int64), 0, coarse.shape[1] - 1)
    cv = np.clip((v * zbuffer_scale).astype(np.int64), 0, coarse.shape[0] - 1)
    visible = z <= coarse[cv, cu] + tol * 3.0
    if depth_map is not None:
        dh, dw = depth_map.shape[:2]
        du = np.clip((u * dw / width).astype(np.int64), 0, dw - 1)
        dv = np.clip((v * dh / height).astype(np.int64), 0, dh - 1)
        measured = depth_map[dv, du]
        has = measured > 0
        visible = np.where(has, z <= measured + tol, visible)
    return visible


def _parse_colmap_array(payload: bytes) -> np.ndarray:
    """Parse a COLMAP ``width&height&channels&`` header plus float32 body (as used by depth maps)."""
    separators = 0
    end = 0
    for end, char in enumerate(payload):
        if char == ord("&"):
            separators += 1
            if separators == 3:
                break
    width, height, channels = (
        int(value) for value in payload[:end].decode("ascii").split("&")[:3]
    )
    data = np.frombuffer(payload[end + 1 :], dtype=np.float32)
    if data.size != width * height * channels:
        raise ValueError("COLMAP array size mismatch")
    array = data.reshape((width, height, channels), order="F")
    return (
        np.transpose(array, (1, 0, 2)).squeeze(axis=2)
        if channels == 1
        else np.transpose(array, (1, 0, 2))
    )


def read_depth(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    from samcloud.colmap.plane_fill import read_colmap_array

    path = Path(path)
    try:
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as handle:
                return _parse_colmap_array(handle.read())
        return read_colmap_array(path)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- frames
def load_georeference(project: Path) -> dict | None:
    for candidate in (
        project / "products" / "georeference.json",
        project / "products" / "sparse" / "georeference.json",
    ):
        if candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except ValueError:
                return None
    return None


def georef_inverse(georef: dict):
    """Function mapping georeferenced points back to the COLMAP frame: X = R^T (Y - t) / s."""
    rotation = np.asarray(georef["rotation"], dtype=float)
    translation = np.asarray(georef["translation"], dtype=float)
    scale = float(georef.get("scale", 1.0))

    def inverse(points: np.ndarray) -> np.ndarray:
        return ((np.asarray(points, dtype=float) - translation) @ rotation) / scale

    return inverse


def frame_transform(
    xyz_sample: np.ndarray, views: list[View], project: Path, log=print
):
    """Return (function or None, description) bringing cloud coordinates into the camera frame.

    Identity when the cloud overlaps the camera centres; otherwise the inverse of the project's
    georeference (ECEF similarity, with an LV95 -> ECEF step when the cloud looks like LV95). The LV95
    step uses the export's compound CRS (LV95 + LN02 geoid) so heights round-trip to the same frame.
    """
    from samcloud.tools.class_audit.common import photo_project

    scan = photo_project(project)
    if scan != Path(project):  # outdoor zone of a laser scan: its cloud lies in the turned frame of the storey plans
        from samcloud.scan_cad.run import plan_frame

        frame = plan_frame(scan, scan / "products" / "classified" / "classified.las")
        to_camera, description = frame_transform(frame.to_original(xyz_sample), views, scan, log)

        def outdoor(points):
            original = frame.to_original(np.asarray(points, dtype=float))
            return original if to_camera is None else to_camera(original)

        return outdoor, f"plan frame of the scan, {description}"
    centres = np.array([view.center for view in views])
    lo, hi = centres.min(axis=0), centres.max(axis=0)
    span = max(float(np.max(hi - lo)), 1.0)

    def distance(points):
        mid = np.median(points, axis=0)
        return float(np.linalg.norm(mid - (lo + hi) / 2))

    if distance(xyz_sample) < 5 * span + 50:
        return None, "identity (cloud overlaps the camera centres)"
    georef = load_georeference(project)
    if georef is None:
        log(
            "WARNING: cloud does not overlap the cameras and there is no georeference.json"
        )
        return None, "identity (no georeference available)"
    inverse = georef_inverse(georef)
    candidates = [("inverse georeference (ECEF similarity)", inverse)]
    mid = np.median(xyz_sample, axis=0)
    from samcloud.pointcloud.georeference import SCAN_TRANSLATION

    if georef.get("method") == SCAN_TRANSLATION:  # laser scan: only the origin was subtracted, there is no ECEF step
        offset = np.array([0.0, 0.0, float(georef.get("height_offset_m", 0.0) or 0.0)])
        candidates = [("scan origin subtracted", lambda points: inverse(np.asarray(points, dtype=float) - offset))]
    elif 2.4e6 < mid[0] < 2.9e6 and 1.0e6 < mid[1] < 1.4e6:  # LV95 easting / northing
        try:
            from samcloud.pointcloud.georeference import (
                export_target_crs,
                strict_transformer,
            )

            target_definition = export_target_crs("EPSG:2056")
            to_ecef = strict_transformer(target_definition, "EPSG:4978")
            offset = float(georef.get("height_offset_m", 0.0) or 0.0)

            def lv95(points):
                x, y, z = to_ecef.transform(
                    points[:, 0], points[:, 1], points[:, 2] - offset
                )
                return inverse(np.column_stack([x, y, z]))

            candidates.insert(
                0, ("LV95 (EPSG:2056+5728) -> ECEF -> inverse georeference", lv95)
            )
        except Exception as error:  # noqa: BLE001
            log(f"WARNING: LV95 transform unavailable: {error}")
    best = min(candidates, key=lambda item: distance(item[1](xyz_sample.astype(float))))
    if distance(best[1](xyz_sample.astype(float))) < 5 * span + 50:
        return best[1], best[0]
    log("WARNING: no transform brings the cloud next to the cameras; using identity")
    return None, "identity (no matching transform)"


def depth_agreement(
    view: View, xyz: np.ndarray, depth_map: np.ndarray, abs_tol=0.05, rel_tol=0.02
) -> float:
    """Share of projected points whose depth agrees with a COLMAP depth map (frame sanity check)."""
    u, v, z = project_np(view, xyz)
    keep = (z > 1e-3) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
    if not keep.any():
        return float("nan")
    dh, dw = depth_map.shape
    measured = depth_map[
        np.clip((v[keep] * dh / view.height).astype(int), 0, dh - 1),
        np.clip((u[keep] * dw / view.width).astype(int), 0, dw - 1),
    ]
    has = measured > 0
    if not has.any():
        return float("nan")
    return float(
        np.mean(
            np.abs(z[keep][has] - measured[has]) <= abs_tol + rel_tol * measured[has]
        )
    )
