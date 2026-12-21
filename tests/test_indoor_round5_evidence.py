# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Round 5 indoor evidence rules (2026-12-02), each behind a switch.

1. openings3d ``doors.junction_gaps``: a floor gap is split at the body of a wall line crossing at the end of its line; the
   gap end meeting that wall is bounded by its face (a door beside a corner is kept), a crossing in the middle of a line
   leaves the gap alone.
2. openings3d ``classify.seeded_lintel_needs_floor``: a door kept by its lintel alone needs the floor running through the wall
   band also where the plan saw a door (wall points missing behind a washbasin under a head are no doorway).
3. plan furniture tidy: a desk built under monitors replaces the desk already there (``desk_merge_existing``); free-standing
   items without reconstructed points go (``drop_unsupported``); an appliance away from the kitchen is a generic cabinet
   (``lone_appliances``).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.bim.openings3d.classify import classify_features
from samcloud.bim.openings3d.config import load_openings_config
from samcloud.bim.openings3d.detect import crossing_bodies, junction_split_gaps
from samcloud.bim.openings3d.frames import FrameFeatures
from samcloud.bim.plan_model import PlanFurniture
from samcloud.ortho.vector.plan_furniture_tidy import FurnitureTidySettings, tidy_plan_furniture

CELL = 0.05


def _line(identifier: str, a, b, thickness_m: float, upm: float):
    a = np.asarray(a, float) * upm
    b = np.asarray(b, float) * upm
    d = (b - a) / np.linalg.norm(b - a)
    length = float(np.linalg.norm(b - a))
    return SimpleNamespace(id=identifier, a=a, d=d, n=np.array([-d[1], d[0]]), length=length, length_m=length / upm, thickness=thickness_m * upm)


def _evidence(*lines):
    return {line.id: SimpleNamespace(line=line) for line in lines}


@pytest.mark.parametrize("upm", [1.0, 0.9967])
def test_wall_at_the_end_of_a_line_bounds_the_gap_beside_it(upm):
    # a vertical partition from y 11.613 down to y 8.221 (its end overshoots a 0.19 m hall wall at y ~8.43 by ~0.2 m)
    rng = np.random.default_rng(3)
    jitter = rng.normal(0.0, 0.004, 4)
    vertical = _line("V", (10.666 + jitter[0], 11.613), (10.708 + jitter[1], 8.221), 0.125, upm)
    hall = _line("H", (7.858, 8.391 + jitter[2]), (15.245, 8.481 + jitter[3]), 0.194, upm)
    bodies = crossing_bodies("V", _evidence(vertical, hall), upm, end_zone_m=0.6)
    assert len(bodies) == 1
    u0, u1 = bodies[0]
    assert 3.05 < u0 < 3.15 and 3.25 < u1 < 3.35  # the hall wall's thickness along the partition, ~3.1-3.3 m from its top
    # the floor gap ran from u 2.15 to the line end (u 3.35): it is cut at the hall wall's face and bounded there
    gaps = junction_split_gaps([(43, 66)], bodies, CELL)
    assert gaps[0][0] == 43 and gaps[0][2] is False and gaps[0][3] is True
    assert 0.90 <= (gaps[0][1] + 1 - gaps[0][0]) * CELL <= 1.0
    assert all((piece[1] + 1 - piece[0]) * CELL < 0.6 for piece in gaps[1:])  # beyond the wall body only a sliver (no door) is left


@pytest.mark.parametrize("upm", [1.0, 0.9967])
def test_crossing_in_the_middle_of_a_line_leaves_the_gap_alone(upm):
    hall = _line("H", (7.858, 8.391), (15.245, 8.481), 0.194, upm)
    # a partition line drawn 1.25 m past the hall wall into the hall crosses the hall line in its middle
    partition = _line("P", (11.186, 9.694), (11.256, 3.904), 0.171, upm)
    assert crossing_bodies("H", _evidence(hall, partition), upm, end_zone_m=0.6) == []
    # a parallel line never counts
    parallel = _line("Q", (7.9, 8.9), (15.0, 9.0), 0.2, upm)
    assert crossing_bodies("H", _evidence(hall, parallel), upm, end_zone_m=0.6) == []


def test_split_gap_pieces_and_bounded_flags():
    # body inside the gap: two pieces, both bounded at the body
    pieces = junction_split_gaps([(10, 40)], [(1.0, 1.2)], CELL)
    assert pieces == [(10, 19, False, True), (24, 40, True, False)]
    # body just beyond the gap end (within two cells): the end is bounded, the gap stays whole
    assert junction_split_gaps([(10, 20)], [(1.1, 1.3)], CELL) == [(10, 20, False, True)]
    # body far away: unchanged
    assert junction_split_gaps([(10, 20)], [(3.0, 3.2)], CELL) == [(10, 20, False, False)]


def test_shipped_switches_are_on_and_overridable():
    config = load_openings_config()
    assert config.doors.junction_gaps is True and config.classify.seeded_lintel_needs_floor is True
    off = load_openings_config(overrides={"doors": {"junction_gaps": False}})
    assert off.doors.junction_gaps is False


def _features(*, floor: float, free: float = 0.63, blocked: float = 0.26) -> FrameFeatures:
    return FrameFeatures(
        ceiling_m=2.5, head_m=2.0, headroom_m=0.5, head_used_m=2.0, jamb_cov={"left": 0.0, "right": 0.0},
        side_wall_cov={"left": 0.91, "right": 1.0}, free_fraction=free, blocked_fraction=blocked, floor_fraction=floor, head_cov=0.05,
    )


def test_seeded_lintel_door_needs_the_floor_through_the_wall_band():
    lenient = load_openings_config(overrides={"classify": {"seeded_lintel_needs_floor": False}})
    strict = load_openings_config(overrides={"classify": {"seeded_lintel_needs_floor": True}})
    behind_basin = _features(floor=0.0)
    assert classify_features(behind_basin, lenient, seeded=True)[0] == "door"  # old rule: the plan seed and a head keep it
    kind, reason = classify_features(behind_basin, strict, seeded=True)
    assert kind == "none" and "no door evidence" in reason
    # a real doorway shows the floor through the wall band and stays a door
    doorway = _features(floor=0.97, free=0.99, blocked=0.0)
    kind, reason = classify_features(doorway, strict, seeded=True)
    assert kind == "door" and reason.startswith("lintel")


def _ring(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _item(identifier, label, semantic, rect, z0, z1, *, kind=None, layer="A-FURN", instance=None, fit=None, solids=None):
    return PlanFurniture(identifier, instance, label, semantic, kind, layer, _ring(*rect), z_min=z0, z_max=z1, z_source="points",
                         solids=solids if solids is not None else [], fit=fit)


def _monitor(identifier, rect, z0=0.76):
    item = _item(identifier, "Monitor", "monitor", rect, z0, z0 + 0.5)
    item.mounting = "resting"
    return item


def _hulls():
    return [{"id": 83, "label": "desk", "hull": box(10.35, 4.45, 11.0, 6.45), "z_min": 0.0, "z_max": 0.74, "confidence": 0.87},
            {"id": 84, "label": "table", "hull": box(10.4, 4.5, 10.95, 6.0), "z_min": 0.0, "z_max": 0.73, "confidence": 0.8}]


def test_desk_under_monitors_replaces_the_desk_already_there():
    existing = _item("F014", "Schreibtisch", "desk", (10.41, 4.47, 10.95, 6.04), 0.0, 0.70, fit={"points": 2139})
    monitors = [_monitor("F047", (10.94, 5.67, 11.09, 6.40), 0.73), _monitor("F048", (10.93, 3.94, 11.0, 4.68), 0.72)]
    off, _ = tidy_plan_furniture([existing, *monitors], _hulls(), None, 0.0, 1.0, FurnitureTidySettings())
    assert sum(item.label == "Schreibtisch" for item in off) == 2  # the old behaviour: a second desk over the first
    on, report = tidy_plan_furniture([_item("F014", "Schreibtisch", "desk", (10.41, 4.47, 10.95, 6.04), 0.0, 0.70, fit={"points": 2139}), *monitors],
                                     _hulls(), None, 0.0, 1.0, FurnitureTidySettings(desk_merge_existing=True))
    desks = [item for item in on if item.label == "Schreibtisch"]
    assert len(desks) == 1 and desks[0].id == "F014" and desks[0].fit["added"]
    assert Polygon(desks[0].footprint).area > Polygon(_ring(10.41, 4.47, 10.95, 6.04)).area  # the whole desk under all monitors
    assert report["desks_merged"] == [{"id": "F014", "replaced": ["F014"]}]


def test_desk_elsewhere_is_not_merged():
    other = _item("F007", "Schreibtisch", "desk", (8.3, 8.6, 9.2, 8.95), 0.0, 0.75, fit={"points": 5683})
    monitors = [_monitor("F047", (10.94, 5.67, 11.09, 6.40), 0.73)]
    out, report = tidy_plan_furniture([other, *monitors], _hulls(), None, 0.0, 1.0, FurnitureTidySettings(desk_merge_existing=True))
    assert {item.id for item in out if item.label == "Schreibtisch"} == {"F007", "F048"} and "desks_merged" not in report


def test_items_without_reconstructed_points_are_dropped():
    items = [
        _item("F002", "Objekt", "Objekt", (13.97, 9.02, 14.41, 9.72), 0.0, 1.0, fit={"points": 2, "reason": "too few points"}),
        _item("F013", "Objekt", "Objekt", (12.4, 7.85, 13.11, 8.3), 0.0, 1.0, fit={"points": 0}),
        _item("F011", "Bett", "bed", (13.0, 5.4, 15.2, 8.0), 0.0, 0.5, fit={"points": 31511}),
        _item("F034", "Hochschrank", "tall_unit", (5.31, 10.18, 5.79, 10.63), 0.0, 2.1, kind="tall_unit", layer="A-EINB", fit={"points": 1}),
        _item("F046", "Monitor", "monitor", (10.6, 4.7, 11.0, 5.4), 0.72, 1.28, fit={"added": "screen", "points": 2534}),
        _item("F050", "Regal", "shelf", (1.0, 1.0, 1.5, 1.3), 0.0, 1.8),  # never reconstructed: not judged
    ]
    off, _ = tidy_plan_furniture(list(items), [], None, 0.0, 1.0, FurnitureTidySettings())
    assert len(off) == len(items)
    on, report = tidy_plan_furniture(list(items), [], None, 0.0, 1.0, FurnitureTidySettings(drop_unsupported=True))
    assert {item.id for item in on} == {"F011", "F034", "F046", "F050"}  # kitchen units (A-EINB) are left to the kitchen rules
    assert sorted(entry["id"] for entry in report["dropped_unsupported"]) == ["F002", "F013"]


def test_appliance_away_from_the_kitchen_becomes_a_cabinet():
    kitchen = [
        _item("F043", "Hochschrank", "tall unit", (5.2, 9.3, 5.8, 9.95), 0.0, 2.2, kind="tall_unit", layer="A-EINB"),
        _item("F028", "Unterschrank", "kitchen cabinet", (1.7, 8.0, 4.0, 8.6), 0.0, 0.88, kind="kitchen_base", layer="A-EINB"),
    ]
    fridge_in_kitchen = _item("F008", "Kühlschrank", "refrigerator", (5.15, 8.6, 5.85, 9.3), 0.0, 1.8, fit={"points": 11180})
    lone = _item("F010", "Kühlschrank", "refrigerator", (7.32, 7.42, 7.82, 8.55), 0.0, 1.12, fit={"points": 811})
    empty = _item("F060", "Backofen", "oven", (12.0, 2.0, 12.6, 2.6), 0.0, 0.9, fit={"points": 3})
    out, report = tidy_plan_furniture([*kitchen, fridge_in_kitchen, lone, empty], [], None, 0.0, 1.0, FurnitureTidySettings(lone_appliances=True))
    by_id = {item.id: item for item in out}
    assert by_id["F008"].label == "Kühlschrank"  # stands beside the tall unit of the kitchen run
    assert by_id["F010"].label == "Möbel" and by_id["F010"].semantic_label == "cabinet"
    assert "F060" not in by_id
    assert report["appliances_relabelled"] == [{"id": "F010", "from": "Kühlschrank", "to": "Möbel"}]
    assert report["appliances_dropped"] == [{"id": "F060", "label": "Backofen"}]


def test_new_tidy_switches_default_off_in_code():
    settings = FurnitureTidySettings()  # code defaults stay off; config/ortho_plan.yaml switches them on
    assert not (settings.desk_merge_existing or settings.drop_unsupported or settings.lone_appliances)
    assert math.isclose(settings.appliance_kitchen_reach_m, 1.0)


def test_passage_joins_one_room_per_side_and_keeps_its_floor():
    from shapely.geometry import Point

    from samcloud.ortho.vector.door_rooms import _merge_through_passages

    def rooms():
        return [box(0.0, 0.12, 4.0, 2.0), box(0.0, -3.0, 1.6, -0.12), box(1.8, -3.0, 4.0, -0.12)]  # hall, office, bedroom

    passage = box(1.0, -0.12, 3.0, 0.12)  # the span runs past the partition (x 1.6-1.8) between office and bedroom
    fronts = [[(Point(x, 0.2), Point(x, -0.2)) for x in (1.5, 2.0, 2.5)]]
    old = rooms()
    _merge_through_passages(old, [passage], 0.06, fronts=fronts, front_reach=0.15)
    assert sum(room is not None for room in old) == 1  # all three joined, the office only through the rooms' union
    new = rooms()
    merged = _merge_through_passages(new, [passage], 0.06, fronts=fronts, front_reach=0.15, front_only=True)
    assert merged == 1 and new[1] is not None and new[1].equals(box(0.0, -3.0, 1.6, -0.12))  # the office stays a room
    joined = new[0] if new[0] is not None else new[2]
    assert joined.geom_type == "Polygon"  # hall and bedroom are one floor through the passage
    assert abs(joined.area - (8.0 * 0.94 + 2.2 * 2.88 + passage.area)) < 1e-6


def test_room_outline_needle_spike_is_removed():
    from samcloud.bim.outline_guard import outline_problems
    from samcloud.ortho.vector.door_rooms import DoorRoomSettings, door_bounded_rooms

    # one room whose outline carries a 1.5 cm wide, 0.6 m long wedge (what a door half-slab beside a wall end leaves)
    rng = np.random.default_rng(5)
    jitter = rng.normal(0.0, 0.003, 2)
    room = Polygon([(0.0, 0.0), (3.0 + jitter[0], 0.0), (3.0, 2.0 + jitter[1]), (1.5, 2.0), (1.5075, 2.6), (1.49, 2.0), (0.0, 2.0)])
    assert any("needle spike" in text for text in outline_problems(room, None))
    for flag in (False, True):
        out, stats = door_bounded_rooms([room], [], [], None, None, 1.0, DoorRoomSettings(clean_spikes=flag))
        spiky = any("needle spike" in text for polygon in out for text in outline_problems(polygon, None))
        assert spiky is (not flag)
        assert abs(sum(polygon.area for polygon in out) - 6.0) < 0.05
    assert stats.get("door_room_spikes_removed") == 1
