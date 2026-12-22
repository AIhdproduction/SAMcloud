# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A WC / washbasin is drawn with its back on the wall its back edge touches, not on a wall beside it (DXF = IFC position)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from samcloud.ortho.plan import _catalogue_fixture
from samcloud.ortho.vector.sanitary_facing import SanitaryFacingSettings, orient_sanitary_inserts

# Room 0..4 x 0..3 m seen from inside: wall A north (y = 3), wall B east (x = 4); faces as wall lines.
WALL_A = LineString([(0.0, 3.0), (4.0, 3.0)])
WALL_B = LineString([(4.0, 0.0), (4.0, 3.0)])
WALL_BODIES = box(-0.2, 3.0, 4.2, 3.2).union(box(4.0, -0.2, 4.2, 3.2))


def _measured(centre: tuple[float, float], rotation: float, long_m: float, short_m: float, upm: float) -> dict:
    return {"type": "insert", "name": "FURNITURE", "point": [centre[0] * upm, centre[1] * upm], "rotation": rotation, "xscale": long_m * upm, "yscale": short_m * upm, "attributes": {}}


def _back_and_front(entity: dict, depth_m: float, upm: float) -> tuple[np.ndarray, np.ndarray]:
    angle = math.radians(float(entity["rotation"]))
    y_axis = np.asarray((-math.sin(angle), math.cos(angle)))
    origin = np.asarray(entity["point"], dtype=float)
    return origin / upm, (origin + y_axis * depth_m * upm) / upm


@pytest.mark.parametrize("upm", [1.0, 0.8157])
@pytest.mark.parametrize("long_m, short_m, rotation", [
    (0.58, 0.39, 90.0),  # clean WC outline, depth axis parallel to the east wall 0.2 m beside it
    (0.64, 0.62, 176.0),  # polluted, nearly square outline: its long axis points at the east wall
])
def test_wc_back_goes_on_the_wall_its_back_touches_not_the_side_wall(upm: float, long_m: float, short_m: float, rotation: float) -> None:
    # Footprint x 3.4..3.8 (east wall B at 4.0, 0.2 m beside it), back edge at y = 3.0 (wall A), front at y ~ 2.44.
    centre = (3.6, 3.0 - long_m / 2.0 - 0.02) if rotation == 90.0 else (3.45, 3.0 - short_m / 2.0 - 0.02)
    walls = [LineString([(x * upm, y * upm) for x, y in wall.coords]) for wall in (WALL_A, WALL_B)]
    placed = _catalogue_fixture("WC", _measured(centre, rotation, long_m, short_m, upm), walls, upm)
    assert placed is not None and placed["name"].startswith("WC_WALL") and not placed["_catalogue"].get("end_on")
    back, front = _back_and_front(placed, 0.56, upm)
    assert back[1] == pytest.approx(3.0, abs=1e-6) and front[1] < back[1]  # back flush on wall A, front into the room
    # The whole drawn pass keeps it there and reports the same facing (south, 270 degrees) for DXF and IFC.
    layers = {"P-SANI": [placed]}
    orient_sanitary_inserts(layers, _scaled(WALL_BODIES, upm), upm, SanitaryFacingSettings())
    back, _front = _back_and_front(placed, 0.56, upm)
    assert back[1] == pytest.approx(3.0, abs=1e-6) and placed["_facing_deg"] == pytest.approx(270.0, abs=1.0)


def _scaled(geometry, upm: float):
    from shapely import affinity

    return affinity.scale(geometry, xfact=upm, yfact=upm, origin=(0.0, 0.0))


def test_wc_is_never_placed_end_on_a_wall() -> None:
    # Only a wall beside the long axis (east wall 0.2 m from the footprint side): the end-on mode of long fixtures (bathtub) is not for a WC.
    placed = _catalogue_fixture("WC", _measured((3.6, 1.0), 90.0, 0.58, 0.39, 1.0), [WALL_B], 1.0)
    assert placed is None or not placed["_catalogue"].get("end_on")


def test_washbasin_against_wall_a_is_not_turned_to_the_east_wall() -> None:
    centre = (3.5, 3.0 - 0.25 - 0.02)
    placed = _catalogue_fixture("WASHBASIN", _measured(centre, 0.0, 0.8, 0.5, 1.0), [WALL_A, WALL_B], 1.0)
    assert placed is not None and placed["name"].startswith("WASHBASIN")
    back, front = _back_and_front(placed, 0.5, 1.0)
    assert back[1] == pytest.approx(3.0, abs=1e-6) and front[1] < back[1]
    assert WALL_A.distance(Point(*back)) < 1e-6
