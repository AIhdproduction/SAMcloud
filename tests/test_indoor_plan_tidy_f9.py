# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Round 4 indoor pipeline (F9): facade line behind a curtain, one bar board, kitchen out of the wall, desks under monitors."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.bim.plan_model import PlanFurniture
from samcloud.ortho.vector.double_walls import DoubleWallSettings, WallRun, _Face, _facade_flucht
from samcloud.ortho.vector.plan_furniture_tidy import FurnitureTidySettings, desks_under_monitors, move_furniture_out_of_walls, tidy_plan_furniture


def _ring(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _measured(index, x0, x1, y, side=1):
    # direction +x, normal +y; side -1 puts the wall body south (outward)
    return _Face(index, np.asarray((x0, y)), np.asarray((x1, y)), {"_source": "measured"}, side=side)


def test_hidden_wall_takes_the_facade_line_behind_the_data_end() -> None:
    faces = [_measured(0, 6.9, 9.0, 3.61, side=-1), _measured(1, 14.0, 15.3, 3.62, side=-1)]
    runs = [WallRun(0, 0.0, 2.1, 0.3, "exterior", "exterior"), WallRun(1, 0.0, 1.3, 0.3, "exterior", "exterior")]
    face_of = {face.index: face for face in faces}
    a, direction, outward = np.asarray((1.7, 3.85)), np.asarray((1.0, 0.0)), np.asarray((0.0, -1.0))
    # the data (curtain) ends 0.04 m behind the room edge; the facade line is 0.24 m behind it
    offset = _facade_flucht(runs, face_of, a, direction, outward, 0.0, 0.6, 0.04, 1.0, DoubleWallSettings())
    assert offset is not None and abs(offset - 0.235) < 0.01


def test_no_facade_line_in_front_of_the_data_or_too_far_behind() -> None:
    faces = [_measured(0, 6.9, 9.0, 3.95, side=-1), _measured(1, 10.0, 12.0, 3.20, side=-1)]
    runs = [WallRun(0, 0.0, 2.1, 0.3, "exterior", "exterior"), WallRun(1, 0.0, 2.0, 0.3, "exterior", "exterior")]
    face_of = {face.index: face for face in faces}
    a, direction, outward = np.asarray((1.7, 3.85)), np.asarray((1.0, 0.0)), np.asarray((0.0, -1.0))
    # 3.95 lies in front of the room edge (inside the room), 3.20 is 0.65 m behind: neither is this wall's line
    assert _facade_flucht(runs, face_of, a, direction, outward, 0.0, 0.6, 0.04, 1.0, DoubleWallSettings()) is None
    # invented runs never give the line
    runs = [WallRun(0, 0.0, 2.1, 0.3, "exterior", "room-edge")]
    faces[0] = _measured(0, 6.9, 9.0, 3.61, side=-1)
    assert _facade_flucht(runs, {0: faces[0]}, a, direction, outward, 0.0, 0.6, 0.04, 1.0, DoubleWallSettings()) is None


def _item(identifier, label, kind, layer, rect, z0, z1, **extra):
    solids = extra.pop("solids", [{"type": "extrusion", "role": "base" if kind == "kitchen_base" else "top", "part_source": "measured",
                                   "outline": _ring(*rect), "z_min": z0, "z_max": z1}])
    return PlanFurniture(identifier, None, label, extra.pop("semantic", label.lower()), kind, layer, _ring(*rect), z_min=z0, z_max=z1,
                         z_source="points", solids=solids, **extra)


def _kitchen():
    return [
        _item("F001", "Unterschrank", "kitchen_base", "A-EINB", (0.0, 0.0, 3.0, 0.6), 0.0, 0.88),
        _item("F002", "Arbeitsplatte", "worktop", "A-EINB", (0.0, 0.0, 3.0, 0.6), 0.88, 0.92),
        _item("F003", "Unterschrank", "kitchen_base", "A-EINB", (4.0, 2.0, 5.6, 2.8), 0.0, 1.08),
        _item("F004", "Arbeitsplatte", "worktop", "A-EINB", (4.0, 2.0, 5.6, 2.8), 1.08, 1.12),
        _item("F005", "Theke", "bar_top", "A-EINB", (4.0, 1.7, 5.6, 2.5), 1.08, 1.12, mounting="resting"),
    ]


def test_bar_is_one_board_on_fronts() -> None:
    items, report = tidy_plan_furniture(_kitchen(), [], None, 0.0, 1.0)
    ids = {item.id for item in items}
    assert "F004" not in ids and {"F001", "F002", "F003", "F005"} <= ids  # the worktop at bar level is the bar board itself
    bar = next(item for item in items if item.id == "F005")
    assert abs(Polygon(bar.footprint).area - Polygon(_ring(4.0, 1.7, 5.6, 2.8)).area) < 1e-6
    base = next(item for item in items if item.id == "F003")
    assert abs(base.z_max - 0.88) < 1e-9  # front height of the other base run, not raised to the board
    support = [solid for solid in bar.solids if solid["role"] == "support"]
    assert support and abs(support[0]["z_min"] - 0.88) < 1e-9 and abs(support[0]["z_max"] - 1.08) < 1e-9
    assert report["bar_worktops_merged"] == [{"bar": "F005", "worktop": "F004"}]


def test_worktop_below_the_bar_level_is_kept() -> None:
    items = _kitchen()
    items[3].z_max = 0.92  # a worktop at 0.92 under a bar at 1.12 is a real second surface
    out, report = tidy_plan_furniture(items, [], None, 0.0, 1.0)
    assert len(out) == 5 and "bar_worktops_merged" not in report


def test_kitchen_unit_is_cut_at_the_wall_face() -> None:
    wall = box(-0.3, -1.0, 0.07, 4.0)  # the run starts 7 cm inside the wall
    items, report = tidy_plan_furniture(_kitchen()[:2], [], wall, 0.0, 1.0)
    for item in items:
        assert abs(min(p[0] for p in item.footprint) - 0.07) < 1e-6
        assert all(abs(min(p[0] for p in s["outline"]) - 0.07) < 1e-6 for s in item.solids)
    assert {entry["id"] for entry in report["kitchen_cut_at_walls"]} == {"F001", "F002"}


def _monitor(identifier, rect, z0=0.76):
    return _item(identifier, "Monitor", None, "A-FURN", rect, z0, z0 + 0.5, semantic="monitor", mounting="resting", solids=[])


def test_desk_from_instances_under_floating_monitors() -> None:
    items = [_monitor("F010", (2.0, 0.1, 2.6, 0.2)), _monitor("F011", (2.8, 0.1, 3.4, 0.2), 0.75)]
    hulls = [{"id": 86, "label": "desk", "hull": box(1.9, 0.0, 3.0, 0.7), "z_min": 0.68, "z_max": 0.80, "confidence": 0.8},
             {"id": 85, "label": "table", "hull": box(2.9, 0.0, 3.6, 0.7), "z_min": 0.68, "z_max": 0.78, "confidence": 0.7},
             {"id": 90, "label": "chair", "hull": box(2.0, 0.8, 2.5, 1.2), "z_min": 0.0, "z_max": 0.9, "confidence": 0.9}]
    out, report = tidy_plan_furniture(items, hulls, None, 0.0, 1.0)
    desk = next(item for item in out if item.label == "Schreibtisch")
    assert abs(desk.z_max - 0.755) < 1e-9 and desk.z_min == 0.0
    assert Polygon(desk.footprint).buffer(1e-6).contains(box(1.9, 0.0, 3.6, 0.7))
    assert desk.fit["added"] and report["desks_added"][0]["monitors"] == ["F010", "F011"]


def test_no_desk_is_invented_without_instances_and_measured_desks_are_lowered() -> None:
    out, report = tidy_plan_furniture([_monitor("F010", (2.0, 0.1, 2.6, 0.2))], [], None, 0.0, 1.0)
    assert len(out) == 1 and report["monitors_without_desk_evidence"] == ["F010"]
    desk = _item("F001", "Schreibtisch", None, "A-FURN", (1.8, 0.0, 3.0, 0.8), 0.0, 1.30, semantic="desk", solids=[])
    out, report = tidy_plan_furniture([desk, _monitor("F010", (2.0, 0.1, 2.6, 0.2))], [], None, 0.0, 1.0)
    assert len(out) == 2 and abs(desk.z_max - 0.76) < 1e-9  # the instance box held the monitor too
    assert report["desk_tops_lowered"][0]["id"] == "F001"


def test_switch_off_changes_nothing() -> None:
    items = _kitchen()
    out, report = tidy_plan_furniture(items, [], None, 0.0, 1.0, FurnitureTidySettings(enabled=False))
    assert out is items and report == {}


def test_a_lowered_desk_keeps_no_monitor_in_its_mesh() -> None:
    desk = _item("F001", "Schreibtisch", "desk", "A-FURN", (0.0, 0.0, 1.6, 0.8), 0.0, 1.26)
    desk.mesh = {"vertices": [[0.0, 0.0, 0.0], [1.6, 0.0, 0.83], [0.8, 0.4, 1.26]], "faces": [[0, 1, 2]]}
    monitor = _monitor("F002", (0.5, 0.3, 1.0, 0.4), z0=0.83)
    desks_under_monitors([desk, monitor], [], None, 0.0, 1.0, FurnitureTidySettings(), {})
    assert desk.z_max == pytest.approx(0.83) and max(v[2] for v in desk.mesh["vertices"]) == pytest.approx(0.83)


def test_the_wall_rule_does_not_push_a_measured_table_into_a_cabinet() -> None:
    wall = box(-0.5, 0.0, 0.0, 6.0)
    shelf = _item("F002", "Regal", None, "A-FURN", (0.0, 0.0, 1.5, 1.0), 0.0, 1.1, semantic="shelf")
    table = _item("F001", "Schreibtisch", None, "A-FURN", (-0.16, 1.05, 1.44, 4.0), 0.0, 0.72, semantic="desk",
                  fit={"measured_by": "office_furniture"})
    settings = FurnitureTidySettings()
    report: dict = {}
    move_furniture_out_of_walls([table, shelf], wall, 1.0, settings, report)
    desk = Polygon(table.footprint)
    assert desk.intersection(wall).area < 0.01 and desk.intersection(Polygon(shelf.footprint)).area < 0.001
    # a shelf right beside it along the whole way: the table only comes as far as touching
    blocking = _item("F002", "Regal", None, "A-FURN", (1.5, 1.0, 2.0, 4.0), 0.0, 1.1, semantic="shelf")
    west = _item("F001", "Schreibtisch", None, "A-FURN", (-0.16, 1.05, 1.44, 4.0), 0.0, 0.72, semantic="desk",
                 fit={"measured_by": "office_furniture"})
    move_furniture_out_of_walls([west, blocking], wall, 1.0, settings, report)
    assert Polygon(west.footprint).intersection(Polygon(blocking.footprint)).area < 0.001
    assert Polygon(west.footprint).bounds[2] == pytest.approx(1.5, abs=0.002)
