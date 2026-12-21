# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic buildings for the outdoor geometry tests (no project data, no GPU, no LLM).

``synthetic_building(footprint, roof_fn, ...)`` returns the instance points (facade points with outward normals and roof
points), the DSM cells (roof inside the footprint, terrain 0 m around it) and the context cloud, ready for
:func:`samcloud.buildings.reconstruct.reconstruct_building` with a flat terrain at z = 0.
"""

from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import shapely
from shapely.geometry import Polygon

from samcloud.drone.contracts import PointSet, load_drone_config


def facade_points(footprint: Polygon, top_fn: Callable[[np.ndarray], np.ndarray], rng: np.random.Generator,
                  density: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Points on every wall of ``footprint`` from 0.6 m to the roof edge (``top_fn``), normals outward."""
    ring = np.asarray(footprint.exterior.coords)[:-1]
    if not footprint.exterior.is_ccw:
        ring = ring[::-1]
    xyz, normals = [], []
    for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        length = float(np.linalg.norm(b - a))
        count = int(length * density)
        t = rng.uniform(0.02, 0.98, count)
        xy = a + np.outer(t, b - a)
        top = np.asarray(top_fn(xy), float) - 0.25
        z = rng.uniform(0.6, 1.0, count) * (top - 0.6) + 0.6
        out = np.array(((b - a)[1], -(b - a)[0])) / length
        xy = xy + out[None, :] * rng.normal(0, 0.01, count)[:, None]
        xyz.append(np.column_stack((xy, z)))
        normals.append(np.tile([out[0], out[1], 0.0], (count, 1)) + rng.normal(0, 0.03, (count, 3)))
    return np.vstack(xyz), np.vstack(normals)


def dsm_cells(footprint: Polygon, roof_fn: Callable[[np.ndarray], np.ndarray], res: float = 0.1,
              skip: Polygon | None = None, margin: float = 1.5) -> np.ndarray:
    """DSM cell centres: the roof inside ``footprint`` (except ``skip``: no data there), terrain z = 0 around it."""
    x0, y0, x1, y1 = footprint.buffer(margin).bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, res) + 0.013, np.arange(y0, y1, res) + 0.017)
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    inside = shapely.contains_xy(footprint, xy[:, 0], xy[:, 1])
    z = np.where(inside, np.asarray(roof_fn(xy), float), 0.0)
    keep = np.ones(len(xy), dtype=bool)
    if skip is not None:
        keep &= ~shapely.contains_xy(skip, xy[:, 0], xy[:, 1])
    rng = np.random.default_rng(5)
    return np.column_stack((xy, z + rng.normal(0, 0.008, len(xy))))[keep]


def synthetic_building(footprint: Polygon, roof_fn: Callable[[np.ndarray], np.ndarray], *, seed: int = 3, roof_points: bool = True,
                       skip: Polygon | None = None) -> dict:
    rng = np.random.default_rng(seed)
    fxyz, fnormals = facade_points(footprint, roof_fn, rng)
    classes = [np.full(len(fxyz), 6)]
    xyz, normals = [fxyz], [fnormals]
    dsm = np.empty((0, 3))
    if roof_points:
        dsm = dsm_cells(footprint, roof_fn, skip=skip)
        roof = dsm[shapely.contains_xy(footprint, dsm[:, 0], dsm[:, 1])][::4]
        xyz.append(roof)
        normals.append(np.tile([0.0, 0.0, 1.0], (len(roof), 1)))
        classes.append(np.full(len(roof), 145))
    points = PointSet(np.vstack(xyz), np.concatenate(classes).astype(np.uint16), normals=np.vstack(normals))
    return {"points": points, "dsm": dsm, "footprint": footprint}


def reconstruct(data: dict, building_id: int = 1, config: dict | None = None):
    from samcloud.buildings.reconstruct import reconstruct_building

    cfg = copy.deepcopy(config or load_drone_config())
    cfg.setdefault("openings", {}).setdefault("photo", {})["enabled"] = False
    return reconstruct_building(data["points"], building_id, dtm_sampler=lambda x, y: 0.0 * np.asarray(x, float), config=cfg,
                                dsm_roof_points=data["dsm"] if len(data["dsm"]) else None, dsm_cell_area_m2=0.01,
                                context_points=data["points"])


def building_scene(models: list, extra: list | None = None):
    """Outdoor scene (LV95 frame) of reconstructed building models plus extra elements."""
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.buildings import build_building_elements
    from samcloud.outdoor_model.scene import assemble_scene

    elements, _qa = build_building_elements(models, {}, {}, config=load_drone_config())
    return assemble_scene(elements, list(extra or []), frame=LocalFrame((2_600_000.0, 1_200_000.0, 500.0)))


def flat(height: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda xy: np.full(len(np.asarray(xy).reshape(-1, 2)), float(height))


def gable(x0: float, x1: float, eave: float, ridge: float) -> Callable[[np.ndarray], np.ndarray]:
    mid, half = (x0 + x1) / 2.0, (x1 - x0) / 2.0
    return lambda xy: ridge - (ridge - eave) * np.abs(np.asarray(xy).reshape(-1, 2)[:, 0] - mid) / half


def hip(bounds: tuple[float, float, float, float], eave: float, slope: float) -> Callable[[np.ndarray], np.ndarray]:
    x0, y0, x1, y1 = bounds

    def roof(xy):
        xy = np.asarray(xy).reshape(-1, 2)
        distance = np.minimum.reduce([xy[:, 0] - x0, x1 - xy[:, 0], xy[:, 1] - y0, y1 - xy[:, 1]])
        return eave + slope * np.maximum(distance, 0.0)

    return roof


def shed(y0: float, y1: float, low: float, high: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda xy: low + (high - low) * (np.asarray(xy).reshape(-1, 2)[:, 1] - y0) / (y1 - y0)
