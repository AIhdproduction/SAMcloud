# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roof of the building whose storeys were captured from inside, measured from the outdoor cloud above it.

The roof reconstruction of the outdoor chain runs on the points above the top storeys only; walls and base of its closed
body are dropped, the storeys have their own.  A roof nobody saw is never made: too little of the house covered means no
roof, and a face without points stays out."""

from __future__ import annotations

from typing import Any

import numpy as np

EAVES_M = 1.2  # a roof may reach this far over the rooms (wall and overhang)
ABOVE_FLOOR_M = 1.0  # a slope may begin this low above the top floor
TOP_CELL_M = 0.25
TOP_BAND_M = 0.3
SEEN_SHARE = 0.6  # of the house outline that must show a roof
CLEAR_M = 1.8  # typical height of a roof above the top floor
FACE_SEEN = 0.4  # of a roof face that must lie on points
FACE_REACH_M = 0.25
VEGETATION_CODES = (3, 4, 5)


def roof_points(xyz: np.ndarray, codes: np.ndarray, storeys: list[tuple[Any, float]]) -> tuple[np.ndarray, str]:
    """(indices of the points of the roof, "") or (empty, reason).  ``storeys``: outline and floor height (m) of each."""
    from shapely import area, contains_xy, prepare, union_all

    none = np.empty(0, dtype=np.int64)
    if not storeys:
        return none, "no storey"
    house = union_all([outline for outline, _ in storeys])
    x0, y0, x1, y1 = house.buffer(EAVES_M).bounds
    near = np.flatnonzero((xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1) & ~np.isin(codes, VEGETATION_CODES))
    floor = np.full(len(near), -np.inf)
    for outline, height in storeys:  # the highest storey at each place decides: a lower wing has its own roof
        wide = outline.buffer(EAVES_M)
        prepare(wide)
        inside = contains_xy(wide, xyz[near, 0], xyz[near, 1])
        floor[inside] = np.maximum(floor[inside], height)
    above = xyz[near, 2] - floor
    chosen = np.isfinite(floor) & (above >= ABOVE_FLOOR_M)
    near, above = near[chosen], above[chosen]
    if not len(near):
        return none, "no roof seen"
    cells = np.floor(xyz[near, :2] / TOP_CELL_M).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    top = np.full(len(unique), -np.inf)
    np.maximum.at(top, inverse, xyz[near, 2])
    keep = xyz[near, 2] >= top[inverse] - TOP_BAND_M
    height = np.full(len(unique), -np.inf)
    np.maximum.at(height, inverse, above)
    centre = (unique + 0.5) * TOP_CELL_M
    over = contains_xy(house, centre[:, 0], centre[:, 1])
    share = float(over.sum() * TOP_CELL_M ** 2 / max(area(house), 1e-9))
    if share < SEEN_SHARE:
        return none, f"only {share:.0%} of the roof seen"
    if np.median(height[over]) < CLEAR_M:
        return none, "what lies above the rooms is no roof"
    return near[keep], ""


def build_own_roof(xyz: np.ndarray, codes: np.ndarray, storeys: list[tuple[Any, float]], ground: float) -> tuple[Any, str]:
    """(:class:`BuildingElement` with roof faces only, "") or (None, reason)."""
    from scipy.spatial import cKDTree

    from samcloud.buildings.reconstruct import reconstruct_building
    from samcloud.drone.contracts import PointSet, load_drone_config
    from samcloud.outdoor_model.buildings import build_building_elements

    chosen, reason = roof_points(xyz, codes, storeys)
    if reason:
        return None, reason
    points = np.asarray(xyz[chosen], dtype=float)
    config = load_drone_config()

    def terrain(x: Any, y: Any = None) -> Any:  # called with a place (x, y) or with many places at once
        return float(ground) if y is not None else np.full(len(np.atleast_2d(np.asarray(x, dtype=float))), float(ground))

    cells = np.floor(points[:, :2] / 0.1).astype(np.int64)
    order = np.lexsort((-points[:, 2], cells[:, 1], cells[:, 0]))
    first = np.r_[True, (np.diff(cells[order], axis=0) != 0).any(axis=1)]
    cloud = PointSet(xyz=points, classes=np.full(len(points), 6, dtype=np.uint16))
    model = reconstruct_building(cloud, 1, dtm_sampler=terrain, base_sampler=terrain, config=config, dsm_roof_points=points[order[first]],
                                 dsm_cell_area_m2=0.01)
    if model.status != "ok":
        return None, f"the roof could not be reconstructed: {model.reason or model.status}"
    elements, _ = build_building_elements([model], {}, {}, config=config)
    building = next((element for element in elements if type(element).__name__ == "BuildingElement"), None)
    if building is None:
        return None, "the roof could not be reconstructed"
    params = building.params
    vertices, faces = np.asarray(params.vertices, dtype=float), np.asarray(params.triangles, dtype=np.int64)
    roof = np.asarray(params.face_roles) == 2
    tree = cKDTree(points)
    slabs = []
    for slab in getattr(params, "roof_slabs", None) or [{"id": "roof", "faces": np.flatnonzero(roof).tolist()}]:
        indices = np.asarray([index for index in slab["faces"] if roof[index]], dtype=np.int64)
        if len(indices) and _seen(vertices[faces[indices]], tree):
            slabs.append((slab, indices))
    if not slabs:
        return None, "no roof face lies on points"
    kept = np.concatenate([indices for _, indices in slabs])
    renumbered = {int(old): new for new, old in enumerate(kept)}
    used, triangles = np.unique(faces[kept], return_inverse=True)
    metrics = building.metrics
    if metrics.coverage is not None:  # a share a rounding error above 1 could not be read back
        metrics = metrics.model_copy(update={"coverage": min(metrics.coverage, 1.0)})
    return building.model_copy(update={"name": "Dach", "metrics": metrics, "params": params.model_copy(update={
        "vertices": [tuple(row) for row in vertices[used].tolist()], "triangles": [tuple(row) for row in triangles.reshape(-1, 3).tolist()],
        "face_roles": [2] * len(kept), "roof_slabs": [{**slab, "faces": [renumbered[int(index)] for index in indices]} for slab, indices in slabs]})}), ""


def _seen(corners: np.ndarray, tree: Any) -> bool:
    """Do points lie on enough of the triangles ``corners`` (T, 3, 3)?"""
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    areas = np.linalg.norm(np.cross(first, second), axis=1) / 2.0
    rng = np.random.default_rng(0)
    pick = rng.choice(len(corners), size=int(np.clip(areas.sum() * 20, 50, 2000)), p=areas / areas.sum()) if areas.sum() > 0 else np.zeros(1, int)
    u, v = rng.random((2, len(pick)))
    turned = u + v > 1
    u[turned], v[turned] = 1 - u[turned], 1 - v[turned]
    places = corners[pick, 0] + u[:, None] * first[pick] + v[:, None] * second[pick]
    distance, _ = tree.query(places, distance_upper_bound=FACE_REACH_M)
    return bool(np.isfinite(distance).mean() >= FACE_SEEN)
