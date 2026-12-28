# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Closed wall shell of the IFC scene (samcloud.bim.wall_closure + scene_builder closure / standard sizes).

Synthetic flats with small, deliberate defects: a partition stopping short of the exterior wall, a wall head measured
below the ceiling, a crack between two parallel layers, a wall abutting inside a passage.  Coordinates carry a few
millimetres of offset and the defects are clearly beyond each threshold (no exact ties).  Nothing comes from a project.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from samcloud.bim.core.model.elements import DoorElement, OpeningElement, WallElement
from samcloud.bim.plan_model import BuildingPlan, PlanOpening, PlanRoom, PlanWall
from samcloud.bim.scene_builder import build_scene
from samcloud.bim.wall_closure import close_vertical_gaps, wall_gaps

OX, OY = 0.013, 0.027
FLOOR_Z, CEILING_Z = 0.21, 2.83  # storey height 2.62 m

ALL_OFF = {
    "walls": {
        "closure": {"enabled": False},
        "full_height": {"enabled": False},
        "standard_thickness": {"enabled": False},
    },
    "openings": {"standard_doors": {"enabled": False}},
}
ALL_ON = {
    "walls": {
        "closure": {"enabled": True},
        "full_height": {"enabled": True},
        "standard_thickness": {"enabled": True, "keep_measured": False},
    },
    "openings": {"standard_doors": {"enabled": True, "keep_measured": False}},
}


def P(x: float, y: float) -> list[float]:
    return [round(x + OX, 4), round(y + OY, 4)]


def wall(wall_id: str, a, b, thickness: float, kind: str, **extra) -> PlanWall:
    return PlanWall(id=wall_id, centreline=[P(*a), P(*b)], thickness_m=thickness, kind=kind, evidence="face", **extra)


def room(room_id: str, name: str, box) -> PlanRoom:
    x0, y0, x1, y1 = box
    ring = [P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)]
    return PlanRoom(room_id, name, {"exterior": ring, "holes": []}, (x1 - x0) * (y1 - y0), P((x0 + x1) / 2, (y0 + y1) / 2),
                    ceiling_z=CEILING_Z)


def door(opening_id: str, kind: str, centre, width: float, axis_deg: float, thickness: float, host: str,
         head: float = 2.043, source: str = "points") -> PlanOpening:
    return PlanOpening(opening_id, kind, P(*centre), width, math.radians(axis_deg), thickness, host_wall_id=host,
                       sill_m=0.0, head_m=head, height_source=source)


def flat(walls, rooms, openings=()) -> BuildingPlan:
    return BuildingPlan(project_name="closure", level_id="level_1", level_name="1", units_per_metre=1.0,
                        frame={"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                        floor_z=FLOOR_Z, ceiling_z=CEILING_Z, walls=list(walls), rooms=list(rooms),
                        openings=list(openings), furniture=[])


def envelope(t: float = 0.172) -> list[PlanWall]:
    """7.03 x 4.97 m box of exterior walls (centrelines), L-corners."""
    return [
        wall("W001", (0.0, 0.0), (7.03, 0.0), t, "exterior"),
        wall("W002", (7.03, 0.0), (7.03, 4.97), t, "exterior"),
        wall("W003", (7.03, 4.97), (0.0, 4.97), t, "exterior"),
        wall("W004", (0.0, 4.97), (0.0, 0.0), t, "exterior"),
    ]


def two_rooms() -> list[PlanRoom]:
    return [room("R1", "Wohnen", (0.086, 0.086, 3.451, 4.884)), room("R2", "Schlafen", (3.569, 0.086, 6.944, 4.884))]


def gaps_of(plan: BuildingPlan, config) -> dict:
    return wall_gaps(build_scene(plan, config=config))


def walls_by_name(scene) -> dict[str, WallElement]:
    return {e.name: e for e in scene.elements.values() if isinstance(e, WallElement)}


# ------------------------------------------------------------------------------------------------ detection

def test_closed_box_has_no_gaps():
    plan = flat(envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")], two_rooms())
    found = gaps_of(plan, ALL_OFF)
    assert found["count"] == 0, found["gaps"]


def test_partition_stopping_short_is_a_plan_gap_and_is_closed():
    # the partition ends 0.47 m below the north wall axis: beyond the join reach (0.40 m), a 0.39 m slit to its face
    plan = flat(envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.50), 0.118, "interior")], two_rooms())
    before = gaps_of(plan, ALL_OFF)
    plan_gaps = [g for g in before["gaps"] if g["kind"] == "plan"]
    assert len(plan_gaps) == 1
    assert plan_gaps[0]["size_m"] == pytest.approx(0.384, abs=0.01)
    assert set(plan_gaps[0]["walls"]) >= {"W005", "W003"}
    scene = build_scene(plan, config=ALL_ON)
    assert wall_gaps(scene)["count"] == 0
    extended = scene.derived["samcloud_build"]["closure"]["ends_extended"]
    assert [(e["wall"], e["to"]) for e in extended] == [("W005", "W003")]


def test_wide_gap_is_a_passage_and_stays_open():
    # 0.84 m between the partition end and the north wall face: a doorway width, not a crack
    plan = flat(envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.05), 0.118, "interior")], two_rooms())
    assert [g for g in gaps_of(plan, ALL_OFF)["gaps"] if g["kind"] == "plan"] == []
    scene = build_scene(plan, config=ALL_ON)
    assert scene.derived["samcloud_build"]["closure"]["ends_extended"] == []


def test_gap_with_an_opening_in_it_is_not_closed():
    # a 0.55 m gap holding a (narrow) passage of the plan: the passage is kept, the wall is not pushed through it
    walls = envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.28), 0.118, "interior")]
    opening = door("O001", "passage", (3.51, 4.60), 0.52, 90.0, 0.118, "W005", head=2.0)
    scene = build_scene(flat(walls, two_rooms(), [opening]), config=ALL_ON)
    assert all(e["wall"] != "W005" for e in scene.derived["samcloud_build"]["closure"]["ends_extended"])


def test_slit_between_parallel_layers_is_found_and_closed():
    # an outer layer 0.034 m outside the east wall (two pieces of one thick wall with a crack between them)
    walls = envelope() + [wall("W006", (7.03 + 0.172 / 2 + 0.034 + 0.06, 0.8), (7.03 + 0.172 / 2 + 0.034 + 0.06, 3.9), 0.12,
                               "exterior")]
    plan = flat(walls, [room("R1", "Wohnen", (0.086, 0.086, 6.944, 4.884))])
    slits = [g for g in gaps_of(plan, ALL_OFF)["gaps"] if g["kind"] == "slit"]
    assert len(slits) == 1 and slits[0]["size_m"] == pytest.approx(0.034, abs=0.003)
    scene = build_scene(plan, config=ALL_ON)
    assert wall_gaps(scene)["count"] == 0
    closed = scene.derived["samcloud_build"]["closure"]["slits_closed"]
    assert closed and closed[0]["wall"] == "W006"


def test_wall_head_below_the_ceiling_is_raised_low_walls_stay():
    walls = envelope() + [
        wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior", height_m=2.27, height_source="points"),
        wall("W006", (1.2, 2.3), (2.7, 2.3), 0.10, "interior", height_m=1.07, height_source="points"),  # counter wall
    ]
    plan = flat(walls, two_rooms())
    before = gaps_of(plan, ALL_OFF)
    tops = [g for g in before["gaps"] if g["kind"] == "top"]
    assert [g["walls"][0] for g in tops] == ["W005"]
    assert tops[0]["size_m"] == pytest.approx(2.62 - 2.27, abs=0.01)
    scene = build_scene(plan, config=ALL_ON)
    named = walls_by_name(scene)
    assert named["W005"].params.height == pytest.approx(2.62, abs=1e-6)
    assert named["W006"].params.height == pytest.approx(1.07, abs=1e-6)
    assert not [g for g in wall_gaps(scene)["gaps"] if g["kind"] == "top"]


def test_close_vertical_gaps_uses_room_ceiling_for_default_height_and_keeps_low_walls():
    rooms = two_rooms()
    for item in rooms:
        item.ceiling_z = CEILING_Z + 0.45
        item.ceiling_source = "points"  # "level" would ignore ceiling_z (see room_ceiling)
    low = wall("W005", (1.2, 2.3), (2.7, 2.3), 0.10, "interior", height_m=1.07, height_source="points")
    scene = build_scene(flat(envelope() + [low], rooms), config=ALL_OFF)
    walls = walls_by_name(scene)
    before = wall_gaps(scene)
    assert before["by_kind"] == {"top": 4}
    assert walls["W001"].params.height == pytest.approx(CEILING_Z - FLOOR_Z)
    changes = close_vertical_gaps(scene)
    assert len(changes) == 4
    assert walls["W001"].params.height == pytest.approx(CEILING_Z + 0.45 - FLOOR_Z)
    assert walls["W005"].params.height == pytest.approx(1.07)
    assert wall_gaps(scene)["count"] == 0
    assert not close_vertical_gaps(scene)


def test_lowering_a_wall_base_preserves_the_window_and_wall_head():
    window = PlanOpening("O001", "window", P(3.37, 0.0), 1.63, 0.0, 0.172, host_wall_id="W001",
                         sill_m=0.9, head_m=2.1, height_source="points")
    scene = build_scene(flat(envelope(), two_rooms(), [window]), config=ALL_OFF)
    host = walls_by_name(scene)["W001"]
    opening = next(e for e in scene.elements.values() if isinstance(e, OpeningElement))
    host.params.base_offset = 0.12
    host.params.height -= 0.12
    sill = opening.params.sill_height + host.params.base_offset
    assert wall_gaps(scene)["by_kind"] == {"base": 1}
    [change] = close_vertical_gaps(scene)
    assert change["walls"] == ["W001"] and change["size_m"] == pytest.approx(0.12)
    assert host.params.base_offset == 0.0
    assert host.params.height == pytest.approx(CEILING_Z - FLOOR_Z)
    assert opening.params.sill_height == pytest.approx(sill)
    assert wall_gaps(scene)["count"] == 0


def test_partition_meeting_a_window_is_no_gap_and_the_window_stays():
    walls = envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")]
    window = PlanOpening("O001", "window", P(3.37, 0.0), 1.63, 0.0, 0.172, host_wall_id="W001", sill_m=0.9, head_m=2.1,
                         height_source="points")
    plan = flat(walls, two_rooms(), [window])
    assert not [g for g in gaps_of(plan, ALL_OFF)["gaps"] if g["kind"] == "opening_at_junction"]
    scene = build_scene(plan, config=ALL_ON)
    width = next(e for e in scene.elements.values() if isinstance(e, OpeningElement)).params.width
    assert width == pytest.approx(1.63, abs=1e-6)


def test_wall_ending_inside_a_passage_narrows_it():
    # the passage in the north wall of room 1 spans the end of the partition: the larger side is kept
    walls = envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")]
    opening = door("O001", "passage", (3.21, 4.97), 1.43, 0.0, 0.172, "W003", head=2.3)
    plan = flat(walls, two_rooms(), [opening])
    junction = [g for g in gaps_of(plan, ALL_OFF)["gaps"] if g["kind"] == "opening_at_junction"]
    assert len(junction) == 1 and junction[0]["size_m"] == pytest.approx(3.21 + 0.715 - 3.51 - 0.059, abs=0.01)
    scene = build_scene(plan, config=ALL_ON)
    assert not [g for g in wall_gaps(scene)["gaps"] if g["kind"] == "opening_at_junction"]
    width = next(e for e in scene.elements.values() if isinstance(e, OpeningElement)).params.width
    assert width == pytest.approx(3.51 - 0.059 - (3.21 - 0.715), abs=0.01)


# ------------------------------------------------------------------------------------------- standard sizes

def door_scene(width: float, head: float, source: str, axis_host: str = "W005"):
    walls = envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")]
    if axis_host == "W005":
        opening = door("O001", "door", (3.51, 2.43), width, 90.0, 0.118, "W005", head=head, source=source)
    else:  # entrance in the south wall of room 1
        opening = door("O001", "door", (1.73, 0.0), width, 0.0, 0.172, "W001", head=head, source=source)
    scene = build_scene(flat(walls, two_rooms(), [opening]), config=ALL_ON)
    element = next(e for e in scene.elements.values() if isinstance(e, OpeningElement))
    report = scene.derived["samcloud_build"]["door_sizes"]
    return scene, element, report


def test_door_snaps_to_the_nearest_standard_size():
    # measured clear opening 0.947 m = nominal door 0.90 + 2 x 0.025 frame: the opening in the wall stays 0.95 m
    scene, element, report = door_scene(0.947, 2.043, "points")
    assert element.params.width == pytest.approx(0.95)
    assert element.params.height == pytest.approx(2.00)
    assert report[0]["standard_width_m"] == 0.9 and not report[0]["entrance"] and "flag" not in report[0]
    assert report[0]["opening_width_m"] == pytest.approx(0.95) and report[0]["leaf_width_m"] == pytest.approx(0.90)
    leaf = next(e for e in scene.elements.values() if isinstance(e, DoorElement))
    assert leaf.params.lining_thickness == pytest.approx(0.025)  # IFC leaf = opening - 2 x lining = nominal
    assert leaf.properties["NominalWidth"].value == pytest.approx(0.90)


@pytest.mark.parametrize(("measured", "nominal"), [(0.947, 0.90), (0.847, 0.80), (0.748, 0.70), (0.693, 0.60), (1.083, 1.00)])
def test_measured_opening_maps_to_the_nominal_door_via_the_frame(measured: float, nominal: float):
    _scene, element, report = door_scene(measured, 1.993, "points")
    assert report[0]["standard_width_m"] == pytest.approx(nominal)
    assert element.params.width == pytest.approx(nominal + 0.05)


def test_frame_allowance_zero_keeps_the_list_as_the_opening():
    walls = envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")]
    opening = door("O001", "door", (3.51, 2.43), 0.947, 90.0, 0.118, "W005")
    config = {**ALL_ON, "openings": {"standard_doors": {"enabled": True, "keep_measured": False, "frame_allowance_m": 0.0}}}
    scene = build_scene(flat(walls, two_rooms(), [opening]), config=config)
    element = next(e for e in scene.elements.values() if isinstance(e, OpeningElement))
    assert element.params.width == pytest.approx(0.90)
    leaf = next(e for e in scene.elements.values() if isinstance(e, DoorElement))
    assert leaf.params.lining_thickness is None


def test_door_head_of_2_20_is_a_standard():
    _scene, element, report = door_scene(0.837, 2.243, "points")
    assert element.params.height == pytest.approx(2.20) and "flag" not in report[0]


def test_unmeasured_entrance_door_gets_the_entrance_height():
    _scene, element, report = door_scene(0.863, 1.987, "default", axis_host="W001")
    assert report[0]["entrance"]
    assert element.params.width == pytest.approx(0.85) and report[0]["standard_width_m"] == pytest.approx(0.80)
    assert element.params.height == pytest.approx(2.10)


def test_double_door_and_out_of_tolerance_door():
    scene, element, _ = door_scene(1.237, 2.081, "points")
    assert element.params.width == pytest.approx(1.25)  # nominal 1.20 + frame
    leaf = next(e for e in scene.elements.values() if isinstance(e, DoorElement))
    assert leaf.params.operation.value == "double_swing"
    _scene, element, report = door_scene(1.347, 2.337, "points")
    assert element.params.width == pytest.approx(1.347)  # openings 1.25 / 1.45 both farther than 0.07 m: kept
    assert element.params.height == pytest.approx(2.337)
    assert "width" in report[0]["flag"] and "head" in report[0]["flag"]


def test_doors_keep_their_measurement_when_off():
    walls = envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")]
    opening = door("O001", "door", (3.51, 2.43), 0.947, 90.0, 0.118, "W005")
    scene = build_scene(flat(walls, two_rooms(), [opening]), config=ALL_OFF)
    element = next(e for e in scene.elements.values() if isinstance(e, OpeningElement))
    assert element.params.width == pytest.approx(0.947)
    assert scene.derived["samcloud_build"]["door_sizes"] == []


def _face_x(element: WallElement, sign: float) -> float:
    """x of a north-south wall face (+1 east / -1 west)."""
    return (element.params.start[0] + element.params.end[0]) / 2.0 + sign * element.params.thickness / 2.0


def test_wall_thickness_snaps_keeping_the_room_side_face():
    walls = envelope(0.172) + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")]
    plan = flat(walls, two_rooms())
    off = walls_by_name(build_scene(plan, config=ALL_OFF))
    on_scene = build_scene(plan, config=ALL_ON)
    on = walls_by_name(on_scene)
    # exterior west wall: 0.172 -> 0.175, its room-side (east) face stays, the outer face moves out
    assert on["W004"].params.thickness == pytest.approx(0.175)
    assert _face_x(on["W004"], +1) == pytest.approx(_face_x(off["W004"], +1), abs=1e-6)
    assert _face_x(on["W004"], -1) < _face_x(off["W004"], -1) - 0.002
    # interior partition with rooms on both sides: 0.118 -> 0.12 about its centreline
    assert on["W005"].params.thickness == pytest.approx(0.12)
    centre = lambda e: (e.params.start[0] + e.params.end[0]) / 2.0  # noqa: E731
    assert centre(on["W005"]) == pytest.approx(centre(off["W005"]), abs=1e-6)
    entries = {e["wall"]: e for e in on_scene.derived["samcloud_build"]["wall_thickness"]}
    assert entries["W004"]["type"] == "exterior" and entries["W005"]["type"] == "interior"


def test_wall_thickness_out_of_tolerance_is_kept_and_flagged():
    walls = envelope(0.133) + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")]
    scene = build_scene(flat(walls, two_rooms()), config=ALL_ON)
    assert walls_by_name(scene)["W001"].params.thickness == pytest.approx(0.133)
    entry = next(e for e in scene.derived["samcloud_build"]["wall_thickness"] if e["wall"] == "W001")
    assert entry["standard_m"] is None and "flag" in entry


# ------------------------------------------------------------------------------------------- quality check

def test_quality_check_walls_closed_3d():
    from samcloud.assistant.quality import indoor as Q

    good = flat(envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.97), 0.118, "interior")], two_rooms())
    bad = flat(envelope() + [wall("W005", (3.51, 0.0), (3.51, 4.50), 0.118, "interior")], two_rooms())
    ok = Q.FUNCTIONS["indoor.walls_closed_3d"](Q.IndoorContext(plan=good, project=None, scope="level_1"))
    assert ok.passed and ok.score == pytest.approx(1.0)
    ctx = Q.IndoorContext(plan=bad, project=None, scope="level_1")
    ctx.__dict__["scene"] = build_scene(bad, config=ALL_OFF)  # the scene as built without the closure
    flagged = Q.FUNCTIONS["indoor.walls_closed_3d"](ctx)
    assert not flagged.passed and flagged.score < 1.0
    assert "W005" in flagged.element_ids and flagged.metrics["gaps"] >= 1
    assert np.isfinite(flagged.metrics["max_gap_m"])


# ------------------------------------------------------------------------------------------- one standard per wall line (C4)

def _flush(plan, scene):
    from samcloud.bim.core.geometry import compute_scene_geometry
    from samcloud.bim.opening_flush import check_opening_flush

    return check_opening_flush(plan, scene, compute_scene_geometry(scene))


def _three_rooms() -> list[PlanRoom]:
    return [room("R1", "Wohnen", (0.086, 0.086, 3.447, 4.884)), room("R2", "Schlafen", (3.572, 0.086, 6.944, 2.541)),
            room("R3", "Bad", (3.572, 2.659, 6.944, 4.884))]


def _line_config(per_line: bool) -> dict:
    return {**ALL_ON, "walls": {**ALL_ON["walls"], "standard_thickness": {"enabled": True, "keep_measured": False, "per_line": per_line}}}


def _split_line(second: float, door_gap: bool = False):
    """Partition at x~3.51 measured in two pieces (0.128 m and ``second``) with flush west faces, a junction at y 2.6."""
    west = 3.51 - 0.064
    if door_gap:  # the pieces stop at the jambs of a door hosted on the first piece
        walls = [wall("W005", (3.51, 0.0), (3.5098, 2.31), 0.128, "interior"),
                 wall("W006", (west + second / 2.0, 3.257), (west + second / 2.0 + 0.0002, 4.97), second, "interior")]
        openings = [door("O001", "door", (3.5099, 2.7835), 0.947, 90.0, 0.128, "W005")]
    else:
        walls = [wall("W005", (3.51, 0.0), (3.5098, 2.6), 0.128, "interior"),
                 wall("W006", (west + second / 2.0, 2.6), (west + second / 2.0 + 0.0002, 4.97), second, "interior")]
        openings = [door("O001", "door", (west + second / 2.0 + 0.0001, 3.31), 0.947, 90.0, second, "W006")]
    walls += [wall("W007", (3.51, 2.6), (7.03, 2.6), 0.118, "interior")]
    return flat(envelope(0.172) + walls, _three_rooms(), openings)


def _line_walls(scene) -> list[WallElement]:
    return [
        e for e in walls_by_name(scene).values()
        if abs(e.params.start[0] - e.params.end[0]) < 0.05 and abs((e.params.start[0] + e.params.end[0]) / 2.0 - 3.52) < 0.1
    ]


def test_pieces_of_one_wall_line_take_one_standard_and_keep_their_common_face():
    plan = _split_line(0.141)
    scene = build_scene(plan, config=_line_config(True))
    pieces = _line_walls(scene)
    assert pieces and all(e.params.thickness == pytest.approx(0.125) for e in pieces)  # mean 0.134 -> 0.125 for both
    west = 3.51 - 0.064 + OX
    for element in pieces:
        assert _face_x(element, -1) == pytest.approx(west, abs=5e-4)  # the face in line stays (0.2 mm lean of the pieces)
        assert _face_x(element, +1) == pytest.approx(west + 0.125, abs=5e-4)
    entries = {e["wall"]: e for e in scene.derived["samcloud_build"]["wall_thickness"]}
    assert entries["W005"]["line"] == entries["W006"]["line"] and entries["W006"]["line_measured_m"] == pytest.approx(0.134, abs=1e-3)
    assert _flush(plan, scene)["ok"]


def test_per_piece_snapping_leaves_a_step_between_pieces_of_one_line():
    scene = build_scene(_split_line(0.141), config=_line_config(False))
    faces = sorted(_face_x(e, -1) for e in _line_walls(scene))
    assert len(faces) == 2 and faces[1] - faces[0] > 0.005  # 0.128 -> 0.125, 0.141 -> 0.15 about their centrelines


def test_door_host_wall_faces_stay_flush_after_thickness_snapping():
    for door_gap in (False, True):
        plan = _split_line(0.141, door_gap=door_gap)
        scene = build_scene(plan, config=_line_config(True))
        result = _flush(plan, scene)
        assert result["ok"] and not result["steps"], (door_gap, result)
        faces = {round(_face_x(e, side), 6) for e in _line_walls(scene) for side in (-1,)}
        assert len(faces) == 1, (door_gap, faces)


def test_a_piece_far_from_the_line_standard_snaps_on_its_own():
    scene = build_scene(_split_line(0.198), config=_line_config(True))
    entries = {e["wall"]: e for e in scene.derived["samcloud_build"]["wall_thickness"]}
    assert entries["W005"]["standard_m"] == pytest.approx(0.125) and entries["W006"]["standard_m"] == pytest.approx(0.20)
    assert "line" not in entries["W005"] and "line" not in entries["W006"]


def test_flagged_piece_of_a_line_keeps_its_measurement():
    # exterior walls 0.133 m: no exterior standard within 0.03 m, every piece keeps its measurement
    walls = envelope(0.133) + [wall("W008", (7.03, 4.97), (9.517, 4.9703), 0.133, "exterior")]
    scene = build_scene(flat(walls, two_rooms()), config=_line_config(True))
    by_name = walls_by_name(scene)
    assert by_name["W003"].params.thickness == pytest.approx(0.133)
    entries = [e for e in scene.derived["samcloud_build"]["wall_thickness"] if e["wall"] in ("W003", "W008")]
    assert entries and all(e["standard_m"] is None and "flag" in e for e in entries)


def test_a_crossing_wall_cut_by_the_next_door_is_a_corner_not_a_step():
    # door O001 in the partition W006 starts at the face of the crossing wall W005; door O002 in W005 starts 7 cm east of
    # W006: at jamb height the crossing wall runs on only 7 cm, above the doors it runs on (a corner of two doors)
    walls = envelope(0.172) + [wall("W005", (0.0, 2.43), (7.03, 2.43), 0.203, "interior"),
                               wall("W006", (3.51, 2.43), (3.51, 4.97), 0.118, "interior")]
    rooms = [room("R1", "A", (0.086, 0.086, 6.944, 2.3285)), room("R2", "B", (0.086, 2.5315, 3.451, 4.884)),
             room("R3", "C", (3.569, 2.5315, 6.944, 4.884))]
    openings = [door("O001", "door", (3.51, 3.0055), 0.947, 90.0, 0.118, "W006"),
                door("O002", "door", (4.1125, 2.43), 0.947, 0.0, 0.203, "W005")]
    plan = flat(walls, rooms, openings)
    result = _flush(plan, build_scene(plan, config=ALL_ON))
    assert result["ok"] and not result["steps"], result


def test_ifc_door_leaf_is_the_nominal_size(tmp_path):
    import ifcopenshell

    from samcloud.bim.core.ifc import write_ifc

    scene, _element, _report = door_scene(0.847, 1.993, "points")
    path = tmp_path / "door.ifc"
    write_ifc(scene, path)
    model = ifcopenshell.open(str(path))
    (door_entity,) = model.by_type("IfcDoor")
    assert door_entity.OverallWidth == pytest.approx(0.85)  # opening in the wall = nominal 0.80 + 2 x 0.025 frame
    linings = model.by_type("IfcDoorLiningProperties")
    assert linings and all(item.LiningThickness == pytest.approx(0.025) for item in linings)
    assert door_entity.OverallWidth - 2.0 * linings[0].LiningThickness == pytest.approx(0.80)


def test_several_wall_lines_in_one_plan_each_take_their_standard():
    # the south exterior wall in two pieces (0.168 / 0.174, inner faces in line) and the split partition: two lines
    plan = _split_line(0.141)
    south = [w for w in plan.walls if w.id == "W001"][0]
    plan.walls.remove(south)
    plan.walls += [wall("W001", (0.0, -0.002), (3.51, -0.002), 0.168, "exterior"),
                   wall("W009", (3.51, 0.001), (7.03, 0.001), 0.174, "exterior")]
    scene = build_scene(plan, config=_line_config(True))
    entries = {e["wall"]: e for e in scene.derived["samcloud_build"]["wall_thickness"]}
    assert entries["W001"]["line"] == entries["W009"]["line"] != entries["W005"]["line"]
    assert entries["W001"]["standard_m"] == pytest.approx(0.175) and entries["W005"]["standard_m"] == pytest.approx(0.125)
    assert entries["W001"]["fixed_face"] == entries["W009"]["fixed_face"] == "left"  # the room side (north) stays
