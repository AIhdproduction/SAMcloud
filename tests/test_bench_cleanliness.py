# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tests of the indoor cleanliness metrics (synthetic, tiny, no pipeline / GPU)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.bench import metrics_cleanliness as mc
from samcloud.bench.registry import registered_specs


def _wall(
    wall_id: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    thickness: float = 0.1,
    kind: str = "interior",
) -> dict:
    return {
        "id": wall_id,
        "kind": kind,
        "centreline": [[x0, y0], [x1, y1]],
        "thickness_m": thickness,
    }


def _room(room_id: str, name: str, x0: float, y0: float, x1: float, y1: float) -> dict:
    return {
        "id": room_id,
        "name": name,
        "area_m2": (x1 - x0) * (y1 - y0),
        "polygon": {
            "exterior": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            "holes": [],
        },
    }


def test_duplicate_wall_pairs_detected_and_removed_by_distance() -> None:
    near = [_wall("A", 0, 0, 4, 0), _wall("B", 0, 0.05, 4, 0.05)]
    pairs = mc.duplicate_wall_pairs(near)
    assert len(pairs) == 1
    first, second, distance, overlap = pairs[0]
    assert {first, second} == {"A", "B"}
    assert distance == pytest.approx(0.05, abs=1e-6)
    assert overlap > 0.99

    far = [_wall("A", 0, 0, 4, 0), _wall("B", 0, 0.30, 4, 0.30)]
    assert mc.duplicate_wall_pairs(far) == []


def test_jitter_groups_and_pieces() -> None:
    walls = [
        _wall("A", 0, 0, 4, 0),
        _wall("B", 0, 0.02, 4, 0.02),
        _wall("C", 0, 0.03, 4, 0.03),
    ]
    groups = mc.jitter_groups(walls)
    assert groups == [["A", "B", "C"]]

    level = mc.cleanliness_metrics({"walls": walls, "rooms": []})["level"]
    assert level["jitter_wall_lines"] == 1
    assert level["jitter_wall_pieces"] >= 2


def test_tiny_wall_fragments() -> None:
    walls = [_wall("T", 0, 0, 0.2, 0), _wall("L", 0, 0, 1.0, 0)]
    assert mc.tiny_wall_fragments(walls) == ["T"]


def test_overlapping_furniture_pairs() -> None:
    furniture = [
        {"id": "F1", "footprint": [[0, 0], [1, 0], [1, 1], [0, 1]]},
        {"id": "F2", "footprint": [[0.9, 0], [2, 0], [2, 1], [0.9, 1]]},
        {"id": "F3", "footprint": [[3, 3], [4, 3], [4, 4], [3, 4]]},
    ]
    pairs = mc.overlapping_furniture_pairs(furniture)
    assert len(pairs) == 1
    first, second, area = pairs[0]
    assert {first, second} == {"F1", "F2"}
    assert area > 0.01


def test_furniture_wall_intersections() -> None:
    wall = _wall("W", 0, 0, 4, 0, thickness=0.2)
    near = {"id": "F1", "footprint": [[0.5, 0.05], [1.5, 0.05], [1.5, 0.5], [0.5, 0.5]]}
    far = {"id": "F2", "footprint": [[0.5, 0.6], [1.5, 0.6], [1.5, 1.0], [0.5, 1.0]]}
    assert mc.furniture_wall_intersections([near, far], [wall]) == ["F1"]


def test_elements_outside_rooms_level_count() -> None:
    plan = {
        "rooms": [_room("R1", "Room", 0, 0, 4, 4)],
        "walls": [_wall("IN", 1, 1, 2, 1), _wall("OUT", 10, 10, 11, 10)],
        "furniture": [
            {"id": "FOUT", "footprint": [[20, 20], [21, 20], [21, 21], [20, 21]]}
        ],
    }
    rows = mc.elements_outside_rooms(plan)
    ids = {row["id"] for row in rows}
    assert "IN" not in ids
    assert {"OUT", "FOUT"} <= ids
    assert mc.cleanliness_metrics(plan)["level"]["elements_outside_rooms"] == 2


def test_zone_restricts_counts_and_zone_polygon_helpers() -> None:
    plan = {
        "rooms": [_room("R1", "Room", 0, 0, 4, 4)],
        "walls": [
            _wall("IN1", 0, 0, 4, 0),
            _wall("IN2", 0, 0.05, 4, 0.05),
            _wall("OUT1", 10, 10, 14, 10),
            _wall("OUT2", 10, 10.05, 14, 10.05),
        ],
        "furniture": [],
    }
    level = mc.cleanliness_metrics(plan)["level"]
    assert level["duplicate_wall_pairs"] == 2

    zoned = mc.cleanliness_metrics(plan, zone={"name": "inside", "box": [0, 0, 4, 4]})
    assert zoned["zone"] is not None
    assert zoned["zone"]["name"] == "inside"
    assert zoned["zone"]["metrics"]["duplicate_wall_pairs"] == 1

    resolved = mc.zone_polygon_from_settings(plan, {"name": "z", "box": [0, 0, 4, 4]})
    assert resolved is not None
    name, polygon = resolved
    assert name == "z"
    assert polygon.area == pytest.approx(16.0)
    resolved = mc.zone_polygon_from_settings(
        plan, {"polygon": [[0, 0], [2, 0], [2, 2], [0, 2]]}
    )
    assert resolved is not None
    name, polygon = resolved
    assert name == "zone"
    assert polygon.area == pytest.approx(4.0)
    resolved = mc.zone_polygon_from_settings(plan, {"room": "r1"})
    assert resolved is not None
    name, polygon = resolved
    assert name == "zone"
    assert polygon.area == pytest.approx(16.0)
    assert mc.zone_polygon_from_settings(plan, {"room": "missing"}) is None


def test_find_table_zone_picks_room_with_table_points() -> None:
    plan = {
        "rooms": [
            _room("RA", "Alpha", 0, 0, 4, 4),
            _room("RB", "Beta", 6, 0, 10, 4),
        ],
        "walls": [],
        "furniture": [],
    }
    points = np.array([[2.0, 2.0, 1.0], [7.0, 2.0, 1.0], [8.0, 2.0, 1.0]])
    classes = np.array([17, 17, 17])
    instance_ids = np.array([2, 1, 1])
    instance_labels = {1: "table", 2: "chair"}

    zone = mc.find_table_zone(plan, points, classes, instance_ids, instance_labels)
    assert zone is not None
    assert zone["room_id"] == "RB"
    assert zone["room_name"] == "Beta"
    assert zone["table_points"] == 2

    # the offset is added before the room test
    shifted = points.copy()
    shifted[:, 0] -= 1.0
    shifted_zone = mc.find_table_zone(
        plan,
        shifted,
        classes,
        instance_ids,
        instance_labels,
        offset=(1.0, 0.0),
    )
    assert shifted_zone is not None
    assert shifted_zone["room_id"] == "RB"
    assert shifted_zone["table_points"] == 2


def test_auto_zone_used_when_no_explicit_zone() -> None:
    plan = {
        "rooms": [
            _room("RA", "Alpha", 0, 0, 4, 4),
            _room("RB", "Beta", 6, 0, 10, 4),
        ],
        "walls": [_wall("W1", 6.5, 0, 9.5, 0)],
        "furniture": [],
    }
    points = np.array([[7.0, 2.0, 1.0], [8.0, 2.0, 1.0]])
    classes = np.array([17, 17])
    instance_ids = np.array([1, 1])
    instance_labels = {1: "dining table"}

    result = mc.cleanliness_metrics(
        plan,
        points=points,
        classes=classes,
        instance_ids=instance_ids,
        instance_labels=instance_labels,
        auto_zone=True,
    )
    assert result["auto_zone"]["room_id"] == "RB"
    assert result["zone"] is not None
    assert result["zone"]["name"] == "auto:RB"
    assert result["zone"]["room_id"] == "RB"
    assert result["zone"]["table_points"] == 2

    # an explicit zone wins over the auto zone, which is still recorded
    explicit = mc.cleanliness_metrics(
        plan,
        points=points,
        classes=classes,
        instance_ids=instance_ids,
        instance_labels=instance_labels,
        auto_zone=True,
        zone={"name": "box", "box": [0, 0, 4, 4]},
    )
    assert explicit["zone"]["name"] == "box"
    assert explicit["auto_zone"]["room_id"] == "RB"


def test_group_gating_disabled_and_enabled() -> None:
    plan = {
        "rooms": [_room("R1", "Room", 0, 0, 4, 4)],
        "walls": [_wall("W", 0, 0, 4, 0)],
        "furniture": [],
    }
    base = dict(
        kind="indoor",
        plan=plan,
        points=None,
        classes=None,
        offset=(0.0, 0.0),
        instance_ids=None,
        instance_labels=None,
    )

    disabled = SimpleNamespace(
        **base, bench_settings={"cleanliness": {"enabled": False}}
    )
    assert mc.cleanliness_metrics_group(disabled) == {}

    enabled = SimpleNamespace(**base, bench_settings={"cleanliness": {"enabled": True}})
    values = mc.cleanliness_metrics_group(enabled)
    assert any(key.startswith("cleanliness.") for key in values)
    assert "cleanliness.duplicate_wall_pairs" in values
    assert hasattr(enabled, "cleanliness_result")
    assert enabled.cleanliness_result["level"]["duplicate_wall_pairs"] == 0

    zoned = SimpleNamespace(
        **base,
        bench_settings={
            "cleanliness": {"enabled": True, "zone": {"box": [0, 0, 4, 4]}}
        },
    )
    zone_values = mc.cleanliness_metrics_group(zoned)
    assert "cleanliness.zone.tiny_wall_fragments" in zone_values
    assert zone_values["cleanliness.zone.table_points"] == 0.0


def test_plan_units_per_metre_are_converted_to_metres() -> None:
    # plan-local geometry in millimetres, thresholds still metres
    plan = {
        "units_per_metre": 1000.0,
        "rooms": [_room("R", "Room", 0, 0, 4000, 4000)],
        "walls": [_wall("A", 0, 0, 4000, 0), _wall("B", 0, 50, 4000, 50)],
        "furniture": [],
    }
    level = mc.cleanliness_metrics(plan)["level"]
    assert level["duplicate_wall_pairs"] == 1
    assert level["tiny_wall_fragments"] == 0

    tiny = {
        "units_per_metre": 1000.0,
        "rooms": [],
        "walls": [_wall("T", 0, 0, 200, 0)],
        "furniture": [],
    }
    assert mc.cleanliness_metrics(tiny)["level"]["tiny_wall_fragments"] == 1


def test_specs_direction_and_guard_metadata() -> None:
    specs = registered_specs()
    for name in (
        "cleanliness.tiny_wall_fragments",
        "cleanliness.duplicate_wall_pairs",
        "cleanliness.jitter_wall_lines",
        "cleanliness.jitter_wall_pieces",
        "cleanliness.overlapping_furniture_pairs",
        "cleanliness.furniture_wall_intersections",
        "cleanliness.elements_outside_rooms",
    ):
        assert specs[name]["direction"] == "lower"
        assert specs[name]["guard"] is True
    assert specs["cleanliness.zone.table_points"]["direction"] == "higher"
    assert specs["cleanliness.zone.table_points"]["guard"] is False
