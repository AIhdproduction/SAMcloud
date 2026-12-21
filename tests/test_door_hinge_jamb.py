# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Regression coverage for indoor door hinges on room-side jambs."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.dxf.result import expand_insert
from samcloud.ortho.vector.indoor import Opening, opening_entities
from samcloud.ortho.vector.raster_grid import RasterGrid


def _wall_free_space() -> tuple[RasterGrid, np.ndarray]:
    grid = RasterGrid(-0.25, 0.50, 0.001, 1500, 1000)
    rows = np.arange(grid.height, dtype=float)
    y = grid.max_y - (rows + 0.5) * grid.pixel_size
    free = np.abs(y[:, None]) > 0.10
    return grid, np.broadcast_to(free, (grid.height, grid.width)).copy()


def _door_insert(opening: Opening, free_space: np.ndarray, grid: RasterGrid) -> dict[str, object]:
    return next(entity for entity in opening_entities([opening], free_space, grid=grid) if entity.get("type") == "insert")


def test_hinge_inside_cross_wall_snaps_to_jamb_and_leaf_stays_outside_wall() -> None:
    grid, free_space = _wall_free_space()
    opening = Opening("DOOR", (0.50, 0.03), 0.80, 0.0, 0.20, leaf_detected=True, hinge_side="left", swing_side=1)

    insert = _door_insert(opening, free_space, grid)
    leaf, arc = expand_insert(insert)

    assert insert["point"] == pytest.approx([0.10, 0.10], abs=0.001)
    assert arc["center"] == pytest.approx([0.10, 0.10], abs=0.001)
    wall = box(-0.25, -0.10, 1.25, 0.10)
    assert Polygon(leaf["points"]).intersection(wall).area <= 1e-9


def test_hinge_already_on_jamb_stays_unchanged() -> None:
    grid, free_space = _wall_free_space()
    opening = Opening("DOOR", (0.50, 0.10), 0.80, 0.0, 0.20, leaf_detected=True, hinge_side="left", swing_side=1)

    insert = _door_insert(opening, free_space, grid)

    assert insert["point"] == pytest.approx([0.10, 0.10], abs=0.001)


@pytest.mark.parametrize(("hinge_side", "swing_side"), [("left", 1), ("left", -1), ("right", 1), ("right", -1)])
def test_jamb_snap_preserves_all_handing_and_swing_combinations(hinge_side: str, swing_side: int) -> None:
    grid, free_space = _wall_free_space()
    opening = Opening(
        "DOOR",
        (0.50, 0.03 * swing_side),
        0.80,
        0.0,
        0.20,
        leaf_detected=True,
        hinge_side=hinge_side,
        swing_side=swing_side,
    )

    insert = _door_insert(opening, free_space, grid)
    leaf, arc = expand_insert(insert)
    hinge_x = 0.10 if hinge_side == "left" else 0.90
    hinge = np.asarray((hinge_x, 0.10 * swing_side))
    normal = np.asarray((0.0, 1.0))
    points = np.asarray(leaf["points"])

    assert insert["_hinge_side"] == hinge_side and insert["_swing_side"] == swing_side
    assert arc["center"] == pytest.approx(hinge.tolist(), abs=0.001)
    assert np.all((points - hinge) @ (normal * swing_side) >= -1e-9)
    assert Polygon(points).intersection(box(-0.25, -0.10, 1.25, 0.10)).area <= 1e-9
