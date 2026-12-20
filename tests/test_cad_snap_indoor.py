# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""samcloud.cad_snap.indoor on a synthetic room: double walls with a window, snapped to noisy synthetic 3D lines."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from samcloud.cad_snap.config import settings_from_mapping
from samcloud.cad_snap.indoor import snap_indoor_plan
from samcloud.cad_snap.lines import lines_from_arrays
from samcloud.dxf.las_source import Frame
from samcloud.ortho.vector.indoor import Opening

X0, X1, Y0, Y1, T = 0.013, 4.043, 0.021, 3.191, 0.197
WIN_L, WIN_R = 1.213, 2.317
# geometry tests: one line is enough and the CAD position is not protected (the evidence rules have their own tests)
_PERMISSIVE = {"min_lines": 1, "single_line_min_views": 0, "keep_share": 1.01, "min_overlap_m": 1.0, "min_overlap_fraction": 0.5,
               "max_shift_m": 0.15, "horizontal_classes": [], "horizontal_room_side_only": False, "move_far_face": True}
ENABLED = settings_from_mapping({"enabled": True, "types": {"wall": _PERMISSIVE, "opening_jamb": {"max_shift_m": 0.10}}})


def _piece(face, face_b):
    return {"face": [list(p) for p in face], "face_b": [list(p) for p in face_b], "thickness": T, "kind": "exterior", "evidence": "face", "solid_normal": [0.0, 0.0]}


def _plan():
    pieces = [
        _piece([(X0 - T, Y0), (WIN_L, Y0)], [(X0 - T, Y0 - T), (WIN_L, Y0 - T)]),  # south, left of the window
        _piece([(WIN_R, Y0), (X1 + T, Y0)], [(WIN_R, Y0 - T), (X1 + T, Y0 - T)]),  # south, right of the window
        _piece([(X0 - T, Y1), (X1 + T, Y1)], [(X0 - T, Y1 + T), (X1 + T, Y1 + T)]),  # north
        _piece([(X0, Y0 - T), (X0, Y1 + T)], [(X0 - T, Y0 - T), (X0 - T, Y1 + T)]),  # west
        _piece([(X1, Y0 - T), (X1, Y1 + T)], [(X1 + T, Y0 - T), (X1 + T, Y1 + T)]),  # east
    ]
    room = box(X0, Y0, X1, Y1)
    body = box(X0 - T, Y0 - T, X1 + T, Y1 + T).difference(room).difference(box(WIN_L, Y0 - T, WIN_R, Y0))
    assert isinstance(body, Polygon) and body.is_valid
    width = WIN_R - WIN_L
    centre = (0.5 * (WIN_L + WIN_R), Y0)
    window = Opening("WINDOW", centre, width, 0.0, T)
    ring = [list(p) for p in body.exterior.coords[:-1]]
    layers = {
        "A-WALL": [{"type": "polyline", "points": ring, "closed": True, "holes": []}],
        "A-WALL-PATT": [{"type": "hatch", "points": ring}],
        "A-AREA": [{"type": "polyline", "points": [list(p) for p in room.exterior.coords[:-1]], "closed": True, "holes": []}],
        "A-WIND": [
            {"type": "insert", "name": "WINDOW", "point": [WIN_L, Y0], "rotation": 0.0, "xscale": width, "yscale": T, "_opening_center": list(centre), "_on_face": True},
            {"type": "line", "start": [centre[0], Y0], "end": [centre[0], Y0 - T], "_mullion": True, "_opening_center": list(centre)},
        ],
        "A-ANNO": [{"type": "text", "text": "Zimmer", "point": [2.0, 1.6], "height": 0.12, "rotation": 0.0}],
    }
    return layers, [window], [room], pieces, [body]


def _lines(segments, classes, frame_kind="cloud_file"):
    ends = np.asarray(segments, dtype=float)
    count = len(ends)
    return lines_from_arrays(ends, n_views=[5] * count, reproj_px=[0.4] * count, cloud_dist_m=[0.011] * count,
                             class_a=[c[0] for c in classes], class_b=[c[1] for c in classes], frame_kind=frame_kind)


def _run(lines, tmp_path, settings=ENABLED, plan=None):
    layers, openings, rooms, pieces, bodies = plan or _plan()
    return snap_indoor_plan(tmp_path, frame=Frame(np.zeros(3)), units_per_metre=1.0, floor_z=0.0, ceiling_z=2.5, layers=layers,
                            openings=openings, rooms=rooms, wall_pieces=pieces, wall_bodies=bodies, settings=settings, lines=lines,
                            report_dir=tmp_path / "report")


NORTH = [[[0.51, Y1 + 0.073 + 0.002, 0.021], [3.43, Y1 + 0.073 - 0.003, 0.018]]]  # wall-floor line, wall 7.3 cm further out


def test_north_wall_snaps_and_room_follows(tmp_path):
    outcome = _run(_lines(NORTH, [(100, 102)]), tmp_path)
    assert outcome.applied
    north = next(item for item in outcome.decisions if item.snapped and item.type == "wall")
    assert north.shift_m == pytest.approx(0.073, abs=0.004)
    room = outcome.rooms[0]
    assert room.is_valid and room.exterior.is_closed and len(room.exterior.coords) == 5
    assert room.bounds[3] == pytest.approx(Y1 + north.shift, abs=1e-9)
    assert room.bounds[:3] == pytest.approx((X0, Y0, X1), abs=1e-9)
    piece = outcome.wall_pieces[2]
    assert np.allclose(np.asarray(piece["face"])[:, 1], Y1 + north.shift)
    assert np.allclose(np.asarray(piece["face_b"])[:, 1] - np.asarray(piece["face"])[:, 1], T)  # thickness kept
    # east / west walls stay put and are extended to the moved north wall (corners by line intersection)
    for index, x in ((3, X0), (4, X1)):
        face = np.asarray(outcome.wall_pieces[index]["face"])
        assert np.allclose(face[:, 0], x)
    body = outcome.wall_bodies[0]
    assert body.is_valid and body.area == pytest.approx(_plan()[4][0].area + 2 * T * north.shift, rel=1e-6)
    assert body.intersection(room).area == pytest.approx(0.0, abs=1e-9)
    # the DXF uses the same geometry as the IFC inputs
    assert outcome.layers["A-WALL"][0]["points"] == [list(map(float, p)) for p in body.exterior.coords[:-1]]
    assert outcome.layers["A-AREA"][0]["points"] == [list(map(float, p)) for p in room.exterior.coords[:-1]]
    report = json.loads((tmp_path / "report" / "snap_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["wall"]["snapped"] == 1 and report["status"] == "ok"


def test_window_jamb_snaps_and_opening_stays_in_wall(tmp_path):
    jamb = [[[WIN_L + 0.041, Y0 - 0.5 * T + 0.004, 0.913], [WIN_L + 0.043, Y0 - 0.5 * T + 0.003, 2.047]]]
    outcome = _run(_lines(jamb, [(104, 100)]), tmp_path)
    assert outcome.applied
    window = outcome.openings[0]
    assert window.width == pytest.approx(WIN_R - WIN_L - 0.042, abs=0.002)
    assert window.center[0] == pytest.approx(0.5 * (WIN_L + WIN_R) + 0.021, abs=0.001)
    assert window.center[1] == pytest.approx(Y0)
    left_piece = np.asarray(outcome.wall_pieces[0]["face"])
    assert left_piece[1, 0] == pytest.approx(WIN_L + 0.042, abs=0.002)
    assert np.allclose(np.asarray(outcome.wall_pieces[0]["face_b"])[1], [left_piece[1, 0], Y0 - T])
    # opening between its jambs, inside the wall run
    assert left_piece[1, 0] == pytest.approx(window.center[0] - 0.5 * window.width, abs=1e-9)
    assert outcome.wall_bodies[0].is_valid
    insert = outcome.layers["A-WIND"][0]
    assert insert["xscale"] == pytest.approx(window.width) and insert["yscale"] == pytest.approx(T)
    assert insert["point"][0] == pytest.approx(left_piece[1, 0])
    assert insert["_opening_center"] == pytest.approx(list(window.center))
    jambs = [item for item in outcome.decisions if item.type == "opening_jamb"]
    assert sorted(item.snapped for item in jambs) == [False, True]


def test_far_conflicting_or_furniture_lines_change_nothing(tmp_path):
    original = _plan()
    far = [[[0.51, Y1 + T + 0.163, 0.021], [3.43, Y1 + T + 0.161, 0.018]]]
    conflict = [[[0.31, Y1 + 0.061, 0.02], [2.1, Y1 + 0.059, 0.02]], [[2.2, Y1 - 0.062, 0.02], [3.9, Y1 - 0.059, 0.02]]]
    furniture = [[[0.51, Y1 - 0.043, 0.71], [3.43, Y1 - 0.041, 0.71]]]
    for segments, classes, reason in ((far, [(100, 102)], "no_line"), (conflict, [(100, 102)] * 2, "conflicting_lines"), (furniture, [(117, 117)], "class_context")):
        outcome = _run(_lines(segments, classes), tmp_path, plan=copy.deepcopy(original))
        assert not outcome.applied
        assert reason in {item.reason for item in outcome.decisions}
        assert outcome.rooms[0].equals_exact(original[2][0], 0.0)
        assert outcome.layers == original[0]


def test_missing_lines_and_disabled_leave_plan_untouched(tmp_path):
    layers, openings, rooms, pieces, bodies = _plan()
    outcome = snap_indoor_plan(tmp_path, frame=Frame(np.zeros(3)), units_per_metre=1.0, floor_z=0.0, ceiling_z=2.5, layers=layers,
                               openings=openings, rooms=rooms, wall_pieces=pieces, wall_bodies=bodies, settings=ENABLED, report_dir=tmp_path)
    assert outcome is not None and not outcome.applied
    assert outcome.layers is layers and outcome.wall_pieces is pieces
    assert json.loads((tmp_path / "snap_report.json").read_text(encoding="utf-8"))["status"] == "no_lines"
    disabled = snap_indoor_plan(tmp_path, frame=Frame(np.zeros(3)), units_per_metre=1.0, floor_z=0.0, ceiling_z=2.5, layers=layers,
                                openings=openings, rooms=rooms, wall_pieces=pieces, wall_bodies=bodies, settings=settings_from_mapping({}),
                                lines=_lines(NORTH, [(100, 102)]))
    assert disabled is None


def test_frame_transform_and_scaled_units(tmp_path):
    """Lines come in the cloud's file coordinates; the plan is in the rotated, scaled DXF frame."""
    angle = math.radians(9.5)
    rotation = np.asarray([[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    frame = Frame(np.asarray([2600013.7, 1200021.3, 431.9]), 1.0, rotation)
    local = np.asarray(NORTH[0], dtype=float)
    file_coords = frame.to_original(local)
    lines = _lines([file_coords], [(100, 102)])
    assert lines.frame_kind == "cloud_file"
    layers, openings, rooms, pieces, bodies = _plan()
    outcome = snap_indoor_plan(tmp_path, frame=frame, units_per_metre=1.0, floor_z=0.0, ceiling_z=2.5, layers=layers, openings=openings,
                               rooms=rooms, wall_pieces=pieces, wall_bodies=bodies, settings=ENABLED, lines=lines)
    assert outcome.applied
    assert outcome.rooms[0].bounds[3] == pytest.approx(Y1 + 0.073, abs=0.004)


def test_topology_kept_room_contains_label_and_openings(tmp_path):
    segments = NORTH + [[[WIN_L + 0.041, Y0 - 0.5 * T, 0.913], [WIN_L + 0.043, Y0 - 0.5 * T, 2.047]],
                        [[X1 - 0.052, 0.4, 1.31], [X1 - 0.049, 2.9, 1.29]]]  # east wall 5 cm inwards (horizontal line on its face)
    outcome = _run(_lines(segments, [(100, 102), (104, 100), (100, 101)]), tmp_path)
    snapped = {item.id for item in outcome.decisions if item.snapped}
    assert len(snapped) == 3
    room = outcome.rooms[0]
    assert room.is_valid and room.contains(Point(2.0, 1.6))
    assert room.bounds[2] == pytest.approx(X1 - 0.0505, abs=0.003)
    for body in outcome.wall_bodies:
        assert body.is_valid and body.intersection(room).area == pytest.approx(0.0, abs=1e-9)
    window = outcome.openings[0]
    left = window.center[0] - 0.5 * window.width
    right = window.center[0] + 0.5 * window.width
    assert X0 < left < right < room.bounds[2]
    for piece in outcome.wall_pieces:
        a, b = np.asarray(piece["face"]), np.asarray(piece["face_b"])
        direction = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0])
        normal = np.asarray((-direction[1], direction[0]))
        assert abs(float((b[0] - a[0]) @ normal)) == pytest.approx(T, abs=1e-9)


def test_unknown_frame_kind_skips_indoor_snap(tmp_path):
    for kind, expected in (("", "frame_kind missing"), ("lv95", "does not match")):
        outcome = _run(_lines(NORTH, [(100, 102)], frame_kind=kind), tmp_path)
        assert not outcome.applied and outcome.decisions == []
        report = json.loads((tmp_path / "report" / "snap_report.json").read_text(encoding="utf-8"))
        assert report["status"].startswith("frame_unknown") and expected in report["status"]


def test_frame_kind_is_read_from_the_json_sidecar(tmp_path):
    from samcloud.cad_snap.lines import load_lines3d

    folder = tmp_path / "lines3d"
    folder.mkdir()
    np.savez(folder / "lines3d.npz", endpoints=np.asarray(NORTH, dtype=float))
    assert load_lines3d(folder / "lines3d.npz").frame_kind == ""
    (folder / "lines3d.json").write_text(json.dumps({"frame": {"key": "cloud", "target": "x"}, "frame_kind": "cloud_file"}), encoding="utf-8")
    assert load_lines3d(folder / "lines3d.npz").frame_kind == "cloud_file"
    (folder / "lines3d.json").write_text(json.dumps({"frame": "cloud file coordinates"}), encoding="utf-8")
    assert load_lines3d(folder / "lines3d.npz").frame_kind == ""  # only frame_kind counts, never "frame"


def test_zero_length_piece_is_skipped_not_fatal(tmp_path):
    layers, openings, rooms, pieces, bodies = _plan()
    pieces.append(_piece([(1.7, Y1), (1.7, Y1)], [(1.7, Y1 + T), (1.7, Y1 + T)]))  # degenerate piece
    outcome = _run(_lines(NORTH, [(100, 102)]), tmp_path, plan=(layers, openings, rooms, pieces, bodies))
    assert outcome.applied
    assert any(item.reason == "invalid_element" for item in outcome.decisions)
    assert outcome.rooms[0].bounds[3] == pytest.approx(Y1 + 0.073, abs=0.004)


def test_wall_growing_into_an_opening_span_is_detected():
    """The IFC builder clips a lintel at crossing walls and drops a narrow opening: such a snap must be rejected."""
    from samcloud.cad_snap.indoor import _blocked_openings

    window = Opening("WINDOW", (7.068, 6.219), 0.394, math.radians(86.6), 0.295)
    axis = np.asarray((math.cos(window.axis_angle), math.sin(window.axis_angle)))
    normal = np.asarray((-axis[1], axis[0]))
    end = np.asarray(window.center) + axis * (0.5 * window.width + 0.02)  # crossing wall ends 2 cm beyond the jamb
    grown_end = end - axis * 0.076  # the snap slid its end 7.6 cm into the window span
    # the crossing piece runs across the opening axis, its end at the jamb (before) or inside the span (after)
    before = [{"face": [(end + normal * 0.0).tolist(), (end + normal * 1.7).tolist()], "face_b": [(end + axis * 0.143).tolist(), (end + axis * 0.143 + normal * 1.7).tolist()]}]
    after = [{"face": [(grown_end - normal * 0.2).tolist(), (grown_end + normal * 1.7).tolist()], "face_b": [(grown_end + axis * 0.143 - normal * 0.2).tolist(), (grown_end + axis * 0.143 + normal * 1.7).tolist()]}]
    assert _blocked_openings([window], [window], before, after, 1.0)
    assert not _blocked_openings([window], [window], before, before, 1.0)


def test_single_face_snap_moves_only_the_face_with_lines(tmp_path):
    settings = settings_from_mapping({"enabled": True, "types": {"wall": {**_PERMISSIVE, "move_far_face": False}}})
    line = [[[0.51, Y1 - 0.031 + 0.001, 0.021], [3.43, Y1 - 0.031 - 0.001, 0.018]]]  # room face 3.1 cm further inside
    outcome = _run(_lines(line, [(100, 102)]), tmp_path, settings=settings)
    north = next(item for item in outcome.decisions if item.snapped)
    assert north.extra["moved_faces"] == [0]
    piece = outcome.wall_pieces[2]
    assert np.allclose(np.asarray(piece["face"])[:, 1], Y1 - 0.031, atol=0.003)
    assert np.allclose(np.asarray(piece["face_b"])[:, 1], Y1 + T)  # the far (outer) face has no line and stays
    assert piece["thickness"] == pytest.approx(T + 0.031, abs=0.003)
    assert outcome.rooms[0].bounds[3] == pytest.approx(Y1 - 0.031, abs=0.003)
    body = outcome.wall_bodies[0]
    assert body.is_valid and body.bounds[3] == pytest.approx(Y1 + T)
    assert body.intersection(outcome.rooms[0]).area == pytest.approx(0.0, abs=1e-9)


def test_single_face_snap_outside_thickness_bounds_moves_rigidly(tmp_path):
    settings = settings_from_mapping({"enabled": True, "types": {"wall": {**_PERMISSIVE, "move_far_face": False, "max_thickness_m": 0.21}}})
    line = [[[0.51, Y1 - 0.031 + 0.001, 0.021], [3.43, Y1 - 0.031 - 0.001, 0.018]]]
    outcome = _run(_lines(line, [(100, 102)]), tmp_path, settings=settings)
    north = next(item for item in outcome.decisions if item.snapped)
    assert "moved_faces" not in north.extra and north.extra["thickness_out_of_bounds_m"] > 0.21
    piece = outcome.wall_pieces[2]
    assert np.allclose(np.asarray(piece["face_b"])[:, 1] - np.asarray(piece["face"])[:, 1], T)
