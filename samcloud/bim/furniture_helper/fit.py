# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Fit a TRELLIS mesh (arbitrary frame and scale) to the object's scan points (plan metres, z above the floor).

Orientation hypotheses (Z-up and Y-up, yaw grid around the mesh's principal axis), start scale from the observed
height / oriented box, then robust ICP (point-to-plane + point-to-point, Huber) over yaw, translation and per-axis scale
within +-25 % of the start, with the floor binding for standing furniture and a proportion prior (unobserved axes
are not squashed).  The best hypothesis by trimmed RMSE wins.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SCALE_LIMIT = 0.25
MAX_FACES = 60000
UPS = {"+z": np.eye(3), "+y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]), "-y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])}


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


@dataclass
class FitResult:
    vertices: np.ndarray  # fitted, plan metres (z above floor)
    faces: np.ndarray
    orientation: str
    rmse_m: float
    trimmed_rmse_m: float
    p90_m: float
    observed_share: float  # share of mesh samples within 3 cm of a scan point


def load_mesh(path: Any) -> Any:
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:  # floating fragments
        largest = max(part.area for part in parts)
        mesh = trimesh.util.concatenate([part for part in parts if part.area >= 0.05 * largest])
    if len(mesh.faces) > MAX_FACES:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=MAX_FACES)
        except Exception:  # noqa: BLE001 - keep the full mesh when decimation is unavailable
            pass
    return mesh


def _obb(points: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(xy.T))
    yaw = float(np.arctan2(vectors[1, 1], vectors[0, 1]))
    local = points @ rot_z(yaw)
    low, high = np.percentile(local, 1, axis=0), np.percentile(local, 99, axis=0)
    centre = rot_z(yaw) @ ((low + high) / 2.0)
    return centre, yaw, high - low


def _transform(params: np.ndarray, base: float, vertices: np.ndarray) -> np.ndarray:
    dyaw, tx, ty, tz, sx, sy, sz = params
    return (vertices * np.array([sx, sy, sz])) @ rot_z(base + dyaw).T + np.array([tx, ty, tz])


def _normals(params: np.ndarray, base: float, normals: np.ndarray) -> np.ndarray:
    dyaw, _, _, _, sx, sy, sz = params
    out = (normals / np.array([sx, sy, sz])) @ rot_z(base + dyaw).T
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _icp(observed: np.ndarray, samples: np.ndarray, normals: np.ndarray, base: float, start: np.ndarray, zmin: float,
         standing: bool, uniform: float) -> np.ndarray:
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    params = start.copy()
    low = np.array([-0.35, -np.inf, -np.inf, -np.inf, *(start[4:] * (1 - SCALE_LIMIT))])
    high = np.array([0.35, np.inf, np.inf, np.inf, *(start[4:] * (1 + SCALE_LIMIT))])
    for threshold in (0.25, 0.12, 0.07, 0.05, 0.03):
        moved = _transform(params, base, samples)
        distance, nearest = cKDTree(moved).query(observed)
        keep = distance < threshold
        if keep.sum() < 30:
            keep = distance <= np.percentile(distance, 50)
        target, index = observed[keep], nearest[keep]
        weight = np.sqrt(len(target))

        def residual(q: np.ndarray) -> np.ndarray:
            x = _transform(q, base, samples[index])
            n = _normals(q, base, normals[index])
            parts = [((x - target) * n).sum(axis=1), 0.2 * (x - target).ravel(), 0.1 * weight * np.log(q[4:7] / uniform)]
            if standing:
                parts.append(np.array([0.5 * weight * (q[3] + q[6] * zmin)]))
            return np.concatenate(parts)

        params = least_squares(residual, params, bounds=(low, high), loss="huber", f_scale=0.02, max_nfev=30).x
    return params


def fit_mesh(mesh: Any, observed: np.ndarray, *, standing: bool, max_points: int = 4000, seed: int = 0) -> FitResult:
    """Best rigid + per-axis-scale fit of ``mesh`` to ``observed`` (N x 3 plan metres, z above the floor)."""
    import trimesh
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    observed = np.asarray(observed, float)
    if len(observed) > max_points:
        observed = observed[rng.choice(len(observed), max_points, replace=False)]
    centre, yaw_obs, dims_obs = _obb(observed)
    best: FitResult | None = None
    for up_name, up in UPS.items():
        vertices = np.asarray(mesh.vertices, float) @ up.T
        samples, face_index = trimesh.sample.sample_surface(trimesh.Trimesh(vertices, mesh.faces, process=False), 3000, seed=1)
        xy = samples[:, :2] - samples[:, :2].mean(axis=0)
        _, vectors = np.linalg.eigh(np.cov(xy.T))
        yaw_mesh = float(np.arctan2(vectors[1, 1], vectors[0, 1]))
        steps = 8 if up_name == "+z" else 4
        for k in range(steps):
            rotation = rot_z(-yaw_mesh + k * 2.0 * np.pi / steps)
            v = vertices @ rotation.T
            mid = (v.max(axis=0) + v.min(axis=0)) / 2.0
            v = v - mid
            dims = np.maximum(v.max(axis=0) - v.min(axis=0), 1e-6)
            uniform = float(observed[:, 2].max() / dims[2]) if standing else float(np.median(dims_obs / dims))
            scale = np.array([max(uniform, dims_obs[0] / dims[0]), max(uniform, dims_obs[1] / dims[1]), uniform])
            scale[:2] = np.minimum(scale[:2], uniform * 1.6)
            local_mesh = trimesh.Trimesh(v, mesh.faces, process=False)
            s, fi = trimesh.sample.sample_surface(local_mesh, 3000, seed=2)
            n = local_mesh.face_normals[fi]
            zmin = float(v[:, 2].min())
            tz = -scale[2] * zmin if standing else float(observed[:, 2].min()) - scale[2] * zmin
            start = np.array([0.0, centre[0], centre[1], tz, *scale])
            params = _icp(observed, s, n, yaw_obs, start, zmin, standing, uniform)
            fitted = _transform(params, yaw_obs, v)
            dense, _ = trimesh.sample.sample_surface(trimesh.Trimesh(fitted, mesh.faces, process=False), 8000, seed=3)
            distance, _ = cKDTree(dense).query(observed)
            trimmed = float(np.sqrt(np.mean(np.sort(distance)[: int(0.9 * len(distance))] ** 2)))
            if best is None or trimmed < best.trimmed_rmse_m:
                back, _ = cKDTree(observed).query(dense)
                best = FitResult(fitted, np.asarray(mesh.faces), f"{up_name}/{360 * k // steps}",
                                 float(np.sqrt(np.mean(distance ** 2))), trimmed, float(np.percentile(distance, 90)),
                                 float(np.mean(back < 0.03)))
    assert best is not None
    return best
