# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Standard window sizes in the IFC scene (samcloud.bim.scene_builder).

Synthetic flats with one window in an exterior wall: a measured clear opening is snapped to a nominal window size plus a
frame allowance per side, together with its sill and head.  The wall opening must equal the snapped window (no separate
hole / gap), the snap must be idempotent, and the switch is off by default (build report and elements unchanged).
Nothing comes from a project.
"""

from __future__ import annotations

import math

import pytest

from samcloud.bim.core.model.elements import OpeningElement, WindowElement
from samcloud.bim.plan_model import BuildingPlan, PlanOpening, PlanRoom, PlanWall
from samcloud.bim.scene_builder import build_scene

OX, OY = 0.011, 0.023
FLOOR_Z, CEILING_Z = 0.19, 2.81  # storey height 2.62 m

OFF = {
    "walls": {
        "closure": {"enabled": False},
        "full_height": {"enabled": False},
        "standard_thickness": {"enabled": False},
    },
    "openings": {
        "standard_doors": {"enabled": False},
        "standard_windows": {"enabled": False},
    },
}
ON = {**OFF, "openings": {**OFF["openings"], "standard_windows": {"enabled": True}}}


def P(x: float, y: float) -> list[float]:
    return [round(x + OX, 4), round(y + OY, 4)]


def wall(wall_id: str, a, b, thickness: float, kind: str, **extra) -> PlanWall:
    return PlanWall(
        id=wall_id,
        centreline=[P(*a), P(*b)],
        thickness_m=thickness,
        kind=kind,
        evidence="face",
        **extra,
    )


def room(room_id: str, name: str, box) -> PlanRoom:
    x0, y0, x1, y1 = box
    ring = [P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)]
    return PlanRoom(
        room_id,
        name,
        {"exterior": ring, "holes": []},
        (x1 - x0) * (y1 - y0),
        P((x0 + x1) / 2, (y0 + y1) / 2),
        ceiling_z=CEILING_Z,
    )


def envelope(t: float = 0.172) -> list[PlanWall]:
    """7.03 x 4.97 m box of exterior walls (centrelines), L-corners."""
    return [
        wall("W001", (0.0, 0.0), (7.03, 0.0), t, "exterior"),
        wall("W002", (7.03, 0.0), (7.03, 4.97), t, "exterior"),
        wall("W003", (7.03, 4.97), (0.0, 4.97), t, "exterior"),
        wall("W004", (0.0, 4.97), (0.0, 0.0), t, "exterior"),
    ]


def two_rooms() -> list[PlanRoom]:
    return [
        room("R1", "Wohnen", (0.086, 0.086, 3.451, 4.884)),
        room("R2", "Schlafen", (3.569, 0.086, 6.944, 4.884)),
    ]


def window(
    opening_id: str,
    centre,
    width: float,
    sill: float,
    head: float,
    axis_deg: float = 0.0,
    host: str = "W001",
    thickness: float = 0.172,
) -> PlanOpening:
    return PlanOpening(
        opening_id,
        "window",
        P(*centre),
        width,
        math.radians(axis_deg),
        thickness,
        host_wall_id=host,
        sill_m=sill,
        head_m=head,
        height_source="points",
    )


def flat(walls, rooms, openings=()) -> BuildingPlan:
    return BuildingPlan(
        project_name="windows",
        level_id="level_1",
        level_name="1",
        units_per_metre=1.0,
        frame={
            "origin": [0, 0, 0],
            "scale_factor": 1.0,
            "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        },
        floor_z=FLOOR_Z,
        ceiling_z=CEILING_Z,
        walls=list(walls),
        rooms=list(rooms),
        openings=list(openings),
        furniture=[],
    )


def window_plan(width: float, sill: float, head: float) -> BuildingPlan:
    return flat(
        envelope(), two_rooms(), [window("O001", (1.7, 0.0), width, sill, head)]
    )


def single_opening(scene) -> OpeningElement:
    return next(e for e in scene.elements.values() if isinstance(e, OpeningElement))


def test_window_width_snaps_to_the_nearest_standard_opening():
    # measured clear opening 0.947 m = nominal window 0.90 + 2 x 0.03 frame: the opening in the wall becomes 0.96 m
    scene = build_scene(window_plan(0.947, 0.9, 2.16), config=ON)
    opening = single_opening(scene)
    assert opening.params.width == pytest.approx(0.96)
    assert any(isinstance(e, WindowElement) for e in scene.elements.values())
    entry = scene.derived["samcloud_build"]["window_sizes"][0]
    assert entry["measured_width_m"] == pytest.approx(0.947)
    assert entry["standard_width_m"] == pytest.approx(0.90)
    assert entry["opening_width_m"] == pytest.approx(0.96)
    assert "flag" not in entry


def test_window_sill_and_head_snap_together():
    # measured sill 0.913 m -> 0.90; measured height 1.243 m -> nominal 1.20 + 2 x 0.03 = 1.26 m (head 2.16)
    scene = build_scene(window_plan(0.947, 0.913, 2.156), config=ON)
    opening = single_opening(scene)
    assert opening.params.sill_height == pytest.approx(0.90)
    assert opening.params.height == pytest.approx(1.26)
    entry = scene.derived["samcloud_build"]["window_sizes"][0]
    assert entry["standard_sill_m"] == pytest.approx(0.90)
    assert entry["standard_height_m"] == pytest.approx(1.20)
    assert entry["head_m"] - entry["sill_height_m"] == pytest.approx(1.20 + 2 * 0.03)
    assert "flag" not in entry


def test_window_snap_is_idempotent():
    first = build_scene(window_plan(0.947, 0.913, 2.156), config=ON)
    first_opening = single_opening(first)
    snapped = (
        first_opening.params.width,
        first_opening.params.sill_height,
        first_opening.params.height,
    )
    # feed the already snapped opening (width / sill / head) back through the public build: no double shift
    second = build_scene(
        window_plan(snapped[0], snapped[1], snapped[1] + snapped[2]), config=ON
    )
    second_opening = single_opening(second)
    assert (
        second_opening.params.width,
        second_opening.params.sill_height,
        second_opening.params.height,
    ) == pytest.approx(snapped)


def test_window_out_of_tolerance_keeps_the_measurement_and_is_flagged():
    # width 1.55, height 0.40 and sill 0.15 are all farther than their tolerance from every standard
    scene = build_scene(window_plan(1.55, 0.15, 0.55), config=ON)
    opening = single_opening(scene)
    assert opening.params.width == pytest.approx(1.55)
    assert opening.params.sill_height == pytest.approx(0.15)
    assert opening.params.height == pytest.approx(0.40)
    entry = scene.derived["samcloud_build"]["window_sizes"][0]
    assert entry["standard_width_m"] is None
    assert entry["standard_height_m"] is None
    assert entry["standard_sill_m"] is None
    flag = entry["flag"]
    assert "width" in flag and "height" in flag and "sill" in flag


def test_window_snap_off_keeps_the_measurement_and_has_no_report_key():
    scene = build_scene(window_plan(0.947, 0.913, 2.156), config=OFF)
    opening = single_opening(scene)
    assert opening.params.width == pytest.approx(0.947)
    assert opening.params.sill_height == pytest.approx(0.913)
    assert opening.params.height == pytest.approx(2.156 - 0.913)
    assert "window_sizes" not in scene.derived["samcloud_build"]


def test_window_opening_equals_the_snapped_window_and_count_is_stable():
    off = build_scene(window_plan(0.947, 0.913, 2.156), config=OFF)
    on = build_scene(window_plan(0.947, 0.913, 2.156), config=ON)
    off_openings = [e for e in off.elements.values() if isinstance(e, OpeningElement)]
    on_openings = [e for e in on.elements.values() if isinstance(e, OpeningElement)]
    assert len(off_openings) == len(on_openings) == 1  # no extra / missing opening
    opening = on_openings[0]
    entry = on.derived["samcloud_build"]["window_sizes"][0]
    # the built wall opening is exactly the snapped window recorded in the report (no separate hole / gap)
    assert opening.params.width == pytest.approx(entry["opening_width_m"])
    assert opening.params.sill_height == pytest.approx(entry["sill_height_m"])
    assert opening.params.height == pytest.approx(entry["opening_height_m"])
    assert opening.params.sill_height + opening.params.height == pytest.approx(
        entry["head_m"]
    )
