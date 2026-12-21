# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Plan stage: furniture-high faces are no walls (D), the exterior Flucht lies on the point side (E).

Synthetic storeys only (no project, no GPU): structural points as (x, y, height above floor) in the 30-95 % band the
wall-face extraction streams, faces as fitted by it.  Coordinates avoid cell borders.
"""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString

from samcloud.ortho.vector.ceiling import FluchtPointSideSettings, apply_point_side_moves, snap_exterior_faces_to_flucht
from samcloud.ortho.vector.indoor import Opening
from samcloud.ortho.vector.furniture_faces import FurnitureFaceSettings, drop_furniture_faces, furniture_evidence_mask
from samcloud.ortho.vector.raster_grid import RasterGrid
from samcloud.ortho.vector.wall_lines import WallFace

STOREY = 2.47
LOW, HIGH = 0.30 * STOREY, 0.95 * STOREY
RNG = np.random.default_rng(7)


def _points(start, end, top, count=1500, low=LOW, depth=0.004):
    start, end = np.asarray(start, float), np.asarray(end, float)
    t = RNG.uniform(0.0, 1.0, count)
    axis = (end - start) / np.linalg.norm(end - start)
    normal = np.array((-axis[1], axis[0]))
    xy = start + np.outer(t, end - start) + np.outer(RNG.normal(0.0, depth, count), normal)
    return np.column_stack((xy, RNG.uniform(low, top, count)))


def _face(start, end):
    return WallFace("line", np.asarray([start, end], float), line=LineString([start, end]), axis_snapped=True)


def _room():
    """A 4.3 x 3.7 m room: four storey-high walls."""
    corners = [(0.013, 0.021), (4.317, 0.021), (4.317, 3.731), (0.013, 3.731)]
    faces, points = [], []
    for first, second in zip(corners, corners[1:] + corners[:1]):
        faces.append(_face(first, second))
        points.append(_points(first, second, HIGH, 3000))
    return faces, points


def _lines(faces):
    return [np.round(np.asarray(face.line.coords), 6).tolist() for face in faces]


def test_plan_table_or_shelf_face_is_no_wall():
    faces, points = _room()
    shelf = _face((1.213, 1.817), (2.917, 1.817))  # free-standing shelf in the room, 1.6 m high
    table = _face((1.113, 2.913), (2.713, 2.913))  # desk / sideboard front, 1.1 m high
    cabinet = _face((0.023, 0.437), (1.513, 0.437))  # cabinet 0.42 m in front of the south wall, touching the west wall, 1.9 m
    points += [_points((1.213, 1.817), (2.917, 1.817), 1.6), _points((1.113, 2.913), (2.713, 2.913), 1.1),
               _points((0.023, 0.437), (1.513, 0.437), 1.9)]
    kept, dropped = drop_furniture_faces([*faces, shelf, table, cabinet], np.vstack(points), STOREY, 1.0)
    assert _lines(kept) == _lines([*faces, cabinet])  # default: the cabinet touching the west wall counts as attached
    assert len(dropped) == 2 and not any(item["attached"] for item in dropped)
    # with the optional in-front-of-a-wall rule the attached cabinet is furniture too
    kept, dropped = drop_furniture_faces([*faces, shelf, table, cabinet], np.vstack(points), STOREY, 1.0, FurnitureFaceSettings(front_of_wall_m=0.8))
    assert _lines(kept) == _lines(faces)
    assert [item["in_front_of_wall"] for item in dropped] == [False, False, True]
    # the furniture's wall-evidence cells (structural points ending below the furniture top) are cleared, the walls' not
    grid = RasterGrid(-0.5, 4.5, 0.02, 250, 250)
    bins = 16
    bits = np.zeros((250, 250), dtype=np.uint32)
    for xy, top in (((2.013, 1.817), 1.6), ((0.017, 2.0), HIGH)):
        row, col = (int(round(v)) for v in grid.local_to_pixel(*xy))
        bits[row, col] = sum(1 << b for b in range(int(LOW / STOREY * bins), int(top / STOREY * bins)))
    erase = furniture_evidence_mask(dropped, bits, bins, STOREY, grid, 1.0, kept_faces=kept)
    assert erase[tuple(int(round(v)) for v in grid.local_to_pixel(2.013, 1.817))]
    assert not erase[tuple(int(round(v)) for v in grid.local_to_pixel(0.017, 2.0))]


def test_plan_storey_high_wall_stays():
    faces, points = _room()
    partition = _face((2.213, 0.021), (2.213, 2.117))  # storey-high partition (a wall behind a desk: low points too)
    points += [_points((2.213, 0.021), (2.213, 2.117), HIGH, 2000), _points((2.213, 0.4), (2.213, 1.6), 0.8, 2000)]
    all_faces = [*faces, partition]
    kept, dropped = drop_furniture_faces(all_faces, np.vstack(points), STOREY, 1.0)
    assert dropped == [] and kept == all_faces  # regression: normal walls give exactly the same faces
    assert drop_furniture_faces(all_faces, np.vstack(points), STOREY, 1.0, FurnitureFaceSettings(enabled=False))[0] == all_faces


def test_plan_attached_half_height_parapet_stays():
    pier_a, pier_b = _face((0.013, 0.021), (1.207, 0.021)), _face((2.811, 0.021), (4.317, 0.021))
    parapet = _face((1.207, 0.021), (2.811, 0.021))  # below a window, between two piers (no window points here)
    partition = _face((3.513, 0.021), (3.513, 1.417))  # half-height partition (1.1 m) standing on the wall
    points = [_points((0.013, 0.021), (1.207, 0.021), HIGH), _points((2.811, 0.021), (4.317, 0.021), HIGH),
              _points((1.207, 0.021), (2.811, 0.021), 0.95), _points((3.513, 0.021), (3.513, 1.417), 1.1)]
    faces = [pier_a, pier_b, parapet, partition]
    kept, dropped = drop_furniture_faces(faces, np.vstack(points), STOREY, 1.0)
    assert dropped == [] and kept == faces
    # the same partition standing free in the room is furniture
    free = _face((3.513, 0.817), (3.513, 2.217))
    kept, dropped = drop_furniture_faces([pier_a, pier_b, free], np.vstack(points[:2] + [_points((3.513, 0.817), (3.513, 2.217), 1.1)]), STOREY, 1.0)
    assert len(dropped) == 1 and kept == [pier_a, pier_b]


# ---------------------------------------------------------------------------------------------------- E: point side
WALL_Y = 0.183  # room face of the window front (piers, wall beside the windows)
ON = FluchtPointSideSettings(enabled=True)  # off by default (window coverage), switched on here
GLASS_Y = 0.007  # window plane / frames inside the wall


def _window_front(extra=()):
    long_face = _face((0.513, GLASS_Y), (6.017, GLASS_Y + 0.002))  # longest fit: through frames and glass
    piers = [_face((0.013, WALL_Y), (0.517, WALL_Y)), _face((2.913, WALL_Y), (3.417, WALL_Y)), _face((6.013, WALL_Y), (7.517, WALL_Y))]
    return [long_face, *piers, *extra]


def _share(line, *_):
    """Wall-class share: the faces on the room face line are wall, the rest frames / glass."""
    y = float(np.mean(np.asarray(line.coords)[:, 1]))
    return 0.92 if abs(y - WALL_Y) < 0.01 else 0.05


def _offsets(faces):
    return sorted({round(float(np.mean(np.asarray(face.line.coords)[:, 1])), 3) for face in faces})


def test_plan_wall_face_on_point_side():
    grid = RasterGrid(-0.5, 2.0, 0.01, 900, 300)
    floor = np.zeros((300, 900), dtype=bool)
    faces = _window_front()
    snap_exterior_faces_to_flucht(faces, floor, grid, 1.0, wall_only_share=_share, point_side=ON)
    assert _offsets(faces) == [WALL_Y]  # every face on the room face of the wall, none on the window plane
    default = _window_front()
    snap_exterior_faces_to_flucht(default, floor, grid, 1.0, wall_only_share=_share)
    assert max(_offsets(default)) < 0.02  # default settings: off, the longest face decides as before
    # without the wall-class evidence the longest face decides (unchanged behaviour)
    old = _window_front()
    snap_exterior_faces_to_flucht(old, floor, grid, 1.0)
    assert max(_offsets(old)) < 0.02  # all on the window plane
    # regression: a wall-backed longest face keeps the group on its own line, exactly as before
    backed = [_face((0.513, WALL_Y), (6.017, WALL_Y)), _face((6.013, WALL_Y + 0.031), (7.517, WALL_Y + 0.031))]
    reference = [_face((0.513, WALL_Y), (6.017, WALL_Y)), _face((6.013, WALL_Y + 0.031), (7.517, WALL_Y + 0.031))]
    snap_exterior_faces_to_flucht(backed, floor, grid, 1.0, wall_only_share=lambda line, *_: 0.9, point_side=ON)
    snap_exterior_faces_to_flucht(reference, floor, grid, 1.0)
    assert _lines(backed) == _lines(reference)
    # ... and so does the other face of a wall running alongside the (not wall-backed) longest face: no window front
    pair = [_face((0.513, GLASS_Y), (6.017, GLASS_Y)), _face((0.613, WALL_Y), (5.917, WALL_Y))]
    plain = [_face((0.513, GLASS_Y), (6.017, GLASS_Y)), _face((0.613, WALL_Y), (5.917, WALL_Y))]
    snap_exterior_faces_to_flucht(pair, floor, grid, 1.0, wall_only_share=_share, point_side=ON)
    snap_exterior_faces_to_flucht(plain, floor, grid, 1.0)
    assert _lines(pair) == _lines(plain)


def test_plan_window_front_few_points_no_double_wall():
    grid = RasterGrid(-0.5, 2.0, 0.01, 900, 300)
    floor = np.zeros((300, 900), dtype=bool)
    frames = _face((3.913, GLASS_Y - 0.105), (5.613, GLASS_Y - 0.105))  # deep window frames: floor-to-ceiling, few wall points

    def any_class_share(line, any_class=False):  # the frames are a floor-to-ceiling plane of structural points
        y = float(np.mean(np.asarray(line.coords)[:, 1]))
        return 0.9 if abs(y - (GLASS_Y - 0.105)) < 0.01 else 0.1

    faces = _window_front([frames])
    snap_exterior_faces_to_flucht(faces, floor, grid, 1.0, wall_share=any_class_share, wall_only_share=_share, point_side=ON)
    assert _offsets(faces) == [WALL_Y]  # one wall line: the frames do not stay behind as a second parallel wall
    assert len(faces) == 5
    # in the clean plan the group is first snapped as before (pass 1 and the 3D openings see that wall); the recorded move
    # then takes the faces and the openings on them to the point side
    deferred, moves = _window_front([_face((3.913, GLASS_Y - 0.105), (5.613, GLASS_Y - 0.105))]), []
    snap_exterior_faces_to_flucht(deferred, floor, grid, 1.0, wall_share=any_class_share, wall_only_share=_share, point_side=ON, deferred_point_side=moves)
    assert len(moves) == 1 and max(_offsets(deferred)) < 0.02  # snapped as without the point side
    window = Opening("WINDOW", (4.763, GLASS_Y + 0.0015), 1.2, 0.0, 0.2)
    door = Opening("DOOR", (1.5, 1.2), 0.9, 1.5708, 0.1)  # elsewhere: stays
    moved_window, kept_door = apply_point_side_moves(moves, [window, door], 1.0)
    assert _offsets(deferred) == [WALL_Y] and len(deferred) == 5
    assert moved_window.center[1] == pytest.approx(WALL_Y, abs=1e-6) and moved_window.width == window.width
    assert kept_door is door
    disabled = _window_front([_face((3.913, GLASS_Y - 0.105), (5.613, GLASS_Y - 0.105))])
    snap_exterior_faces_to_flucht(disabled, floor, grid, 1.0, wall_share=any_class_share, wall_only_share=_share,
                                  point_side=FluchtPointSideSettings(enabled=False))
    assert max(_offsets(disabled)) < 0.02  # switched off: the longest face (window plane) decides, as before
