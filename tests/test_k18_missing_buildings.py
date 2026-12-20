# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A house with sparse facade points was lost as a "walkway roof" and its stale facades crashed the build.

Cause on the gcp project: ``open_below`` judged a 214 m2 gable house open underneath (strict wall share 0.18 < 0.2) and
``convert_open_buildings`` re-extruded it as a slab, while the facade surfaces of the old mesh (face indices up to 548)
were kept -> ``IndexError: index 233 is out of bounds for axis 0 with size 52`` in ``build_building_elements``, the house
was dropped.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon

from samcloud.buildings.canopies import open_below
from samcloud.buildings.extrude import extrude_lod1
from samcloud.drone.contracts import BuildingModel
from samcloud.outdoor_model.buildings import _wall_elements

GROUND = lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2)))  # noqa: E731
POLY = Polygon([(0, 0), (10, 0), (10, 8), (0, 8)])


def _model(poly: Polygon = POLY, top_z: float = 3.0) -> BuildingModel:
    vertices, faces, roles = extrude_lod1(poly, top_z, 0.0)
    return BuildingModel(5, "1.2", vertices, faces, roles, "ok")


def _cloud(wall_z: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Roof (class 6, z 2.8 / 3.0) and ground (class 2) on a 0.4 m grid plus wall-class points at ``wall_z`` along the outline."""
    gx, gy = np.meshgrid(np.arange(0.2, 10, 0.4), np.arange(0.2, 8, 0.4))
    gx, gy = gx.ravel(), gy.ravel()
    parts = [np.column_stack([gx, gy, np.full(len(gx), z)]) for z in (3.0, 2.8, 0.0)]
    classes = [np.full(len(gx), 6), np.full(len(gx), 6), np.full(len(gx), 2)]
    ring = list(POLY.exterior.coords)
    walls = []
    for a, b in zip(ring[:-1], ring[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        for d in np.arange(0.1, np.linalg.norm(b - a), 0.2):
            p = a + (b - a) * d / np.linalg.norm(b - a)
            walls += [(p[0], p[1], z) for z in wall_z]
    parts.append(np.asarray(walls, float).reshape(-1, 3))
    classes.append(np.full(len(walls), 6))
    return np.vstack(parts), np.concatenate(classes)


def test_house_with_sparse_tall_facade_points_is_not_a_walkway_roof() -> None:
    # facade points only in two height bands (oblique images): the strict wall test fails, but the wall reaches 2.4 m
    # above the ground along the whole outline: a building, not an open roof
    xyz, classes = _cloud([1.0, 1.1, 1.2, 1.3, 1.4, 2.0, 2.1, 2.2, 2.3, 2.4])
    assert open_below(_model(), xyz, classes, GROUND) is None


def test_low_wall_under_an_open_roof_stays_a_canopy() -> None:
    # negative: a 1.5 m wall / parapet below a roof is no facade, the roof stays an open canopy
    xyz, classes = _cloud([0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    assert isinstance(open_below(_model(), xyz, classes, GROUND), dict)


def test_roof_without_any_wall_points_stays_a_canopy() -> None:
    xyz, classes = _cloud([])
    assert isinstance(open_below(_model(), xyz, classes, GROUND), dict)


def test_stale_facade_surfaces_do_not_drop_the_building() -> None:
    # facades of the mesh before a re-extrusion (face indices beyond the new mesh) must not crash the wall build
    model = _model()
    stale = SimpleNamespace(direction_xy=(1.0, 0.0), origin_xy=(0.0, 0.0), length=10.0, face_indices=[len(model.faces) + 181])
    walls, index_map = _wall_elements(model, [stale])
    assert len(walls) >= 4


def test_a_narrow_walkway_roof_along_a_tall_wall_stays_a_canopy() -> None:
    """Probe: a narrow building (2.6 m wide, between a site wall and another building) has tall wall points along its
    length; the tall-wall rule only decides for a footprint a house fits in (>= 4 m wide)."""
    import samcloud.buildings.canopies as C

    narrow = Polygon([(0, 0), (10, 0), (10, 2.6), (0, 2.6)])
    gx, gy = np.meshgrid(np.arange(0.2, 10, 0.4), np.arange(0.2, 2.6, 0.4))
    gx, gy = gx.ravel(), gy.ravel()
    roof = [np.column_stack([gx, gy, np.full(len(gx), z)]) for z in (3.0, 2.8, 0.0)]
    walls = [(x, y, z) for x in np.arange(0.1, 10, 0.2) for y in (0.0, 2.6) for z in (1.0, 1.1, 1.2, 1.3, 1.4, 2.0, 2.1, 2.2, 2.3, 2.4)]
    xyz = np.vstack(roof + [np.asarray(walls, float)])
    classes = np.concatenate([np.full(len(gx), 6), np.full(len(gx), 6), np.full(len(gx), 2), np.full(len(walls), 6)])
    assert C.OPEN_BELOW_TALL_MIN_WIDTH_M > 2.6
    assert isinstance(open_below(_model(narrow), xyz, classes, GROUND), dict)
