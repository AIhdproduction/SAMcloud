# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Straighten a levelled sparse model without coordinates.

Indoor: rotate about the up (+Z) axis so the dominant wall directions are parallel to X/Y.
Outdoor: re-level from vertical facades + ground, then yaw-align to the facades; without clear
facades level by the ground only and leave the yaw. Input points are already roughly levelled.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from samcloud.colmap.gravity import largest_horizontal_plane, rotation_from_vectors, unit_vector

DEFAULTS = {
    "min_yaw_confidence": 0.3,  # |mean exp(4i*theta)| of the wall normals: 1 = perfect right angles, ~0 = no peak
    "min_wall_normals": 100,
    "wall_max_tilt_deg": 15.0,  # normals within this angle of horizontal count as walls / facades
    "outdoor_min_facade_fraction": 0.1,
    "outdoor_max_relevel_deg": 15.0,  # larger re-levelling than this is distrusted, the coarse up is kept
}
NEIGHBOURS = 16
MAX_FLATNESS = 0.05
MAX_POINTS = 40000


def _rz(angle_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def local_normals(points: np.ndarray) -> np.ndarray:
    """Unit normals of locally flat sparse-point patches (scattered points are dropped)."""
    from scipy.spatial import cKDTree

    values = np.asarray(points, dtype=float).reshape(-1, 3)
    values = values[np.all(np.isfinite(values), axis=1)]
    if len(values) > MAX_POINTS:
        values = values[np.linspace(0, len(values) - 1, MAX_POINTS, dtype=int)]
    if len(values) < NEIGHBOURS:
        return np.zeros((0, 3))
    _distance, index = cKDTree(values).query(values, k=NEIGHBOURS)
    normals = []
    for start in range(0, len(values), 20000):
        block = values[index[start:start + 20000]]
        block = block - block.mean(axis=1, keepdims=True)
        eigenvalues, eigenvectors = np.linalg.eigh(np.einsum("nki,nkj->nij", block, block))
        flat = eigenvalues[:, 0] / np.maximum(eigenvalues.sum(axis=1), 1e-18) <= MAX_FLATNESS
        normals.append(eigenvectors[flat, :, 0])
    return np.concatenate(normals)


def wall_yaw(normals: np.ndarray, settings: dict) -> dict:
    """Dominant wall direction (mod 90 deg) of the near-horizontal normals in a +Z-up frame."""
    limit = math.sin(math.radians(settings["wall_max_tilt_deg"]))
    walls = normals[np.abs(normals[:, 2]) < limit] if len(normals) else normals
    if len(walls) < settings["min_wall_normals"]:
        return {"applied": False, "yaw_deg": 0.0, "confidence": 0.0, "wall_normals": int(len(walls)),
                "reason": "too few wall normals"}
    theta = np.arctan2(walls[:, 1], walls[:, 0])
    resultant = np.mean(np.exp(4j * theta))
    confidence = float(abs(resultant))
    direction = math.degrees(np.angle(resultant)) / 4.0  # wall normal angle, in (-45, 45]
    applied = confidence >= settings["min_yaw_confidence"]
    return {"applied": applied, "yaw_deg": -direction if applied else 0.0, "confidence": confidence,
            "wall_normals": int(len(walls)), "wall_direction_before_deg": direction,
            "wall_direction_after_deg": 0.0 if applied else direction,
            "reason": None if applied else "no clear dominant wall direction"}


def straighten_transform(points: np.ndarray, mode: str, settings: dict | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rotation and translation (x' = R x + t) straightening levelled points; ``mode`` is indoor or outdoor."""
    rotation, report = straighten_rotation(points, mode, settings)
    pivot = np.asarray(report.get("pivot", np.zeros(3)), dtype=float)
    return rotation, pivot - rotation @ pivot, report


def straighten_rotation(points: np.ndarray, mode: str, settings: dict | None = None) -> tuple[np.ndarray, dict]:
    """Rotation (3x3) that straightens levelled points; outdoor reports a ground ``pivot`` to rotate about."""
    settings = {**DEFAULTS, **(settings or {})}
    normals = local_normals(points)
    report: dict = {"mode": mode, "flat_normals": int(len(normals))}
    level = np.eye(3)
    if mode == "outdoor":
        limit = math.sin(math.radians(30.0))
        facades = normals[np.abs(normals[:, 2]) < limit] if len(normals) else normals
        up = np.array([0.0, 0.0, 1.0])
        clear = len(facades) >= settings["min_wall_normals"] and len(facades) >= settings[
            "outdoor_min_facade_fraction"] * max(len(normals), 1)
        if clear:
            ground = normals[np.abs(normals[:, 2]) > math.cos(math.radians(30.0))]
            for _ in range(3):  # re-classify against the refined up
                facades = normals[np.abs(normals @ up) < limit]
                ground = normals[np.abs(normals @ up) > math.cos(math.radians(30.0))]
                matrix = facades.T @ facades / max(len(facades), 1)
                if len(ground):
                    matrix -= ground.T @ ground / len(ground)
                # facade normals are perpendicular to up, ground normals parallel: smallest eigenvector
                candidate = np.linalg.eigh(matrix)[1][:, 0]
                up = candidate if candidate[2] >= 0 else -candidate
            report["level_method"] = "facades_and_ground"
            report["facade_normals"] = int(len(facades))
            report["ground_normals"] = int(len(ground))
        else:
            plane = largest_horizontal_plane(points)
            report["level_method"] = "ground_only" if plane is not None else "none"
            report["facade_normals"] = int(len(facades))
            if plane is not None:
                up = plane.normal
        tilt = math.degrees(math.acos(min(1.0, abs(float(up[2])))))
        if tilt > settings["outdoor_max_relevel_deg"]:
            report["level_method"] = "kept_coarse"
            report["warning"] = f"re-levelling of {tilt:.1f} deg distrusted"
            up, tilt = np.array([0.0, 0.0, 1.0]), 0.0
        report["relevel_deg"] = tilt
        level = rotation_from_vectors(unit_vector(up), np.array([0.0, 0.0, 1.0]))
        # pivot on the ground-plane centroid so the levelled ground height stays put
        ground_plane = largest_horizontal_plane(points)
        if ground_plane is not None:
            values = np.asarray(points, dtype=float).reshape(-1, 3)
            distance = np.abs(values @ ground_plane.normal + ground_plane.offset)
            band = max(5.0 * float(np.percentile(distance, 20)), 1e-6)
            centre = np.median(values[distance <= band], axis=0)
            normal = ground_plane.normal
            report["pivot"] = (centre - (normal @ centre + ground_plane.offset) * normal).tolist()  # onto the plane
        normals = normals @ level.T
        if not clear:
            report["yaw"] = {"applied": False, "yaw_deg": 0.0, "confidence": 0.0,
                             "reason": "no clear vertical structures (ground-only levelling)"}
            return level, report
    report["yaw"] = wall_yaw(normals, settings)
    return _rz(report["yaw"]["yaw_deg"]) @ level, report


def straighten_model(source_model: Path, destination_model: Path, mode: str, settings: dict | None = None) -> dict:
    """Write the straightened COLMAP model; returns the report with ``rotation`` and ``translation``."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(Path(source_model))
    points = np.asarray([point.xyz for point in reconstruction.points3D.values()], dtype=float)
    rotation, translation, report = straighten_transform(points, mode, settings)
    Path(destination_model).mkdir(parents=True, exist_ok=True)
    reconstruction.transform(pycolmap.Sim3d(np.column_stack((rotation, translation))))
    reconstruction.write(Path(destination_model))
    report.update(rotation=rotation.tolist(), translation=translation.tolist(),
                  source_model=str(source_model), aligned_model=str(destination_model))
    return report
