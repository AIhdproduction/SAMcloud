# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Walls that only show at their foot or as a lintel get their direction from the points there, not from the raster axes."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from samcloud.ortho.vector.double_walls import DoubleWallSettings, build_double_walls
from samcloud.ortho.vector.measured_lines import add_measured_lines, drop_pieces_behind, mark_foot_entities, windows_across_lines
from samcloud.ortho.vector.raster_grid import RasterGrid
from samcloud.ortho.vector.wall_lines import WallFace

BINS, HEIGHT, PIXEL = 16, 2.5, 0.01
FOOT = 0b0000000000001110  # 0.16-0.63 m
FULL = 0b0111111111111110
LINTEL = 0b0110000000000000


class Scene:
    def __init__(self, width: float = 7.0, height: float = 6.0) -> None:
        self.grid = RasterGrid(-0.5, height - 0.5, PIXEL, int(width / PIXEL), int(height / PIXEL))
        shape = (self.grid.height, self.grid.width)
        self.walls, self.all, self.floor = np.zeros(shape, np.uint32), np.zeros(shape, np.uint32), np.zeros(shape, bool)
        self.rng = np.random.default_rng(3)

    def room(self, corners) -> None:
        mask = np.zeros(self.floor.shape, np.uint8)
        cells = [((x - self.grid.min_x) / PIXEL, (self.grid.max_y - y) / PIXEL) for x, y in corners]
        cv2.fillPoly(mask, [np.round(np.asarray(cells)).astype(np.int32)], 1)
        self.floor |= mask.astype(bool)

    def line(self, start, end, bits: int, noise: float = 0.012, wall: bool = True) -> None:
        a, b = np.asarray(start, float), np.asarray(end, float)
        length = float(np.linalg.norm(b - a))
        axis = (b - a) / length
        along, across = self.rng.uniform(0, length, int(length * 400)), self.rng.normal(0, noise, int(length * 400))
        points = a + along[:, None] * axis + across[:, None] * np.asarray((-axis[1], axis[0]))
        rows = ((self.grid.max_y - points[:, 1]) / PIXEL).astype(int)
        cols = ((points[:, 0] - self.grid.min_x) / PIXEL).astype(int)
        self.all[rows, cols] |= np.uint32(bits)
        if wall:
            self.walls[rows, cols] |= np.uint32(bits)

    def run(self, faces):
        return add_measured_lines(faces, self.walls, self.all, BINS, HEIGHT, self.grid, 1.0, floor=self.floor)


def _face(start, end, facing=None) -> WallFace:
    points = np.linspace(start, end, 200)
    return WallFace("line", points, LineString([start, end]), rms=0.01, axis_snapped=True, z_span=2.0, facing=facing)


def _angle(face) -> float:
    (x0, y0), (x1, y1) = face.line.coords[0], face.line.coords[-1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0


def test_a_slanted_wall_hidden_behind_furniture_is_found_at_its_foot() -> None:
    """Rectangular room but for the east wall, whose upper part a cabinet hides."""
    scene = Scene()
    corners = [(0, 0), (4, 0), (5, 3), (0, 3)]
    scene.room(corners)
    for start, end in zip(corners, corners[1:] + corners[:1]):
        scene.line(start, end, FOOT if start == (4, 0) else FULL)
    faces = [_face((0, 0), (4, 0)), _face((0, 3), (5, 3)), _face((0, 0), (0, 3))]
    result, report = scene.run(faces)
    assert len(report) == 1 and report[0]["seen_at"] == "foot"
    slanted = [face for face in result if 20.0 < _angle(face) < 85.0]
    assert len(slanted) == 1 and abs(_angle(slanted[0]) - math.degrees(math.atan2(3, 1))) < 1.0
    assert slanted[0].line.hausdorff_distance(LineString([(4, 0), (5, 3)])) < 0.06
    assert slanted[0].facing is not None and slanted[0].facing[0] < 0.0  # the room is west of it
    assert sorted(round(_angle(face)) % 180 for face in result if face is not slanted[0]) == [0, 0, 90]


def test_a_noisy_wall_of_a_rectangular_room_stays_rectangular() -> None:
    scene = Scene()
    scene.room([(0, 0), (4, 0), (4, 3), (0, 3)])
    for start, end in (((0, 0), (4, 0)), ((4.0, 0), (4.05, 3)), ((4, 3), (0, 3)), ((0, 3), (0, 0))):
        scene.line(start, end, FULL, noise=0.025)
    faces = [_face((0, 0), (4, 0)), _face((0, 3), (4, 3)), _face((0, 0), (0, 3))]
    before = [face.line.wkt for face in faces]
    result, report = scene.run(faces)
    assert report == [] and [face.line.wkt for face in result] == before


def test_the_front_of_a_slanted_sofa_is_no_wall() -> None:
    scene = Scene()
    scene.room([(0, 0), (4, 0), (4, 3), (0, 3)])
    scene.line((0.0, 1.0), (2.0, 3.0), FOOT)
    faces = [_face((0, 0), (4, 0)), _face((0, 3), (4, 3)), _face((0, 0), (0, 3)), _face((4, 0), (4, 3))]
    assert scene.run(faces)[1] == []


def test_both_sides_of_a_slanted_lintel_replace_the_steps_of_the_raster() -> None:
    """Glazing between two rooms: only the lintel reflects, its raster steps ran along the main direction."""
    scene = Scene()
    scene.room([(0, 0), (5, 0), (5, 5), (0, 5)])
    slope = math.tan(math.radians(16.0))
    normal = np.asarray((-math.sin(math.radians(16.0)), math.cos(math.radians(16.0)))) * 0.3
    first, last = np.asarray((0.0, 2.0)), np.asarray((5.0, 2.0 + 5.0 * slope))
    for share in np.linspace(0.0, 1.0, 16):
        scene.line(first + share * normal, last + share * normal, LINTEL, noise=0.004)
    steps = [_face((1.0, 2.35), (1.8, 2.35)), _face((3.0, 2.92), (3.8, 2.92))]
    result, report = scene.run([_face((0, 0), (0, 5)), _face((5, 0), (5, 5)), *steps])
    assert [item["seen_at"] for item in report] == ["lintel", "lintel"]
    turned = [face for face in result if abs(_angle(face) - 16.0) < 1.5]
    assert len(turned) == 2 and len(result) == 4
    assert abs(turned[0].line.distance(turned[1].line) - 0.3) < 0.05


def test_assumed_pieces_behind_a_measured_line_go() -> None:
    report = [{"line": [[0.0, 0.0], [3.0, 1.0]], "facing": [-0.316, 0.949]}]
    pieces = [_face((1.0, 0.1), (1.0, 0.33)), _face((1.0, 0.5), (1.0, 2.0)), _face((0.0, -2.0), (3.0, -2.0))]
    kept, dropped = drop_pieces_behind(pieces, report, 1.0)
    assert dropped == 1 and [face.line.wkt for face in kept] == [face.line.wkt for face in pieces[1:]]


def _core(seen: bool):
    """Two slanted walls back to back, 0.6 m between the room sides, both 0.15 m thick by assumption."""
    scene = Scene(8.0, 8.0)
    axis = np.asarray((math.cos(math.radians(30)), math.sin(math.radians(30))))
    normal = np.asarray((-axis[1], axis[0]))
    a, b = np.asarray((1.0, 1.0)), np.asarray((1.0, 1.0)) + axis * 4.0
    c, d = a + normal * 0.6, b + normal * 0.6
    south, north = [a, b, b - normal * 0.9, a - normal * 0.9], [c, d, d + normal * 0.9, c + normal * 0.9]
    scene.room(south)
    scene.room(north)
    valid = scene.floor.copy()
    if seen:
        for share in np.linspace(0.05, 0.95, 40):
            scene.line(a + normal * 0.6 * share, b + normal * 0.6 * share, FULL, noise=0.004)
        valid |= scene.all != 0
    entities = [{"type": "polyline", "points": [list(map(float, p)), list(map(float, q))], "closed": False, "_source": "measured"} for p, q in ((a, b), (c, d))]
    result = build_double_walls(entities, [], [Polygon(south), Polygon(north)], scene.floor, valid, scene.grid, 1.0, DoubleWallSettings())
    middle = Polygon([a, b, d, c]).buffer(-0.02)
    return result, unary_union(result.polygons).intersection(middle).area / middle.area


def test_a_core_with_slanted_sides_has_no_cavity_nobody_saw() -> None:
    result, share = _core(False)
    assert share > 0.97, result.stats


def test_a_shaft_between_two_walls_with_points_in_it_stays_open() -> None:
    result, share = _core(True)
    assert result.stats["double_wall_unseen_cores_filled"] == 0


def test_a_narrow_window_standing_across_the_line_is_no_opening_of_it() -> None:
    from samcloud.ortho.vector.indoor import Opening

    report = [{"line": [[0.0, 0.0], [4.0, 0.0]], "facing": [0.0, 1.0]}]
    openings = [Opening("WINDOW", (2.0, -0.2), 0.4, math.pi / 2, 0.3), Opening("WINDOW", (1.0, 0.0), 0.4, 0.0, 0.3),
                Opening("WINDOW", (2.0, -1.5), 0.4, math.pi / 2, 0.3), Opening("DOOR", (3.0, -0.4), 0.8, math.pi / 2, 0.3)]
    assert windows_across_lines(openings, report, 1.0) == [0]


def test_a_partition_with_points_down_to_the_floor_is_no_lintel() -> None:
    scene = Scene()
    scene.room([(0, 0), (5, 0), (5, 5), (0, 5)])
    for shift in np.linspace(0.0, 0.3, 16):
        scene.line((0.0, 2.0 + shift), (5.0, 3.4 + shift), FULL, noise=0.004)
    assert scene.run([_face((0, 0), (0, 5)), _face((5, 0), (5, 5))])[1] == []


def test_wall_lines_seen_at_the_foot_are_marked_so_no_cabinet_rule_cuts_them() -> None:
    entities = [{"type": "polyline", "points": [[0.5, 0.01], [2.5, 0.0]]}, {"type": "polyline", "points": [[0.5, 0.4], [2.5, 0.4]]}]
    mark_foot_entities(entities, [{"line": [[0.0, 0.0], [3.0, 0.0]], "facing": [0.0, 1.0], "seen_at": "foot"}], 1.0)
    assert [entity.get("_seen_at_foot") for entity in entities] == [True, None]


def test_the_two_sides_of_a_lintel_give_the_thickness_of_its_wall() -> None:
    entities = [{"type": "polyline", "points": [[0.0, 0.3], [3.0, 0.3]]}]
    sides = [{"line": [[0.0, 0.0], [3.0, 0.0]], "facing": [0.0, -1.0], "seen_at": "lintel"}, {"line": [[0.0, 0.3], [3.0, 0.3]], "facing": [0.0, 1.0], "seen_at": "lintel"}]
    mark_foot_entities(entities, sides, 1.0)
    assert np.allclose(entities[0]["_lintel_body"], [0.3, 0.0, -1.0])


def test_a_piece_inside_a_longer_wall_is_built_once_unless_it_holds_an_opening() -> None:
    from samcloud.ortho.vector import double_walls
    from samcloud.ortho.vector.indoor import Opening

    faces = [double_walls._Face(0, np.array([0.0, 0.0]), np.array([4.0, 0.0]), {}, side=1), double_walls._Face(1, np.array([1.0, 0.05]), np.array([2.0, 0.07]), {}, side=1),
             double_walls._Face(2, np.array([1.0, 0.0]), np.array([1.0, 2.0]), {}, side=1)]
    for openings, left in (([], [0, 2]), ([Opening("WINDOW", (1.5, 0.1), 0.8, 0.0, 0.3)], [0, 1, 2])):
        runs = [double_walls.WallRun(face.index, 0.0, face.length, 0.3, "interior", "learned") for face in faces]
        assert double_walls._drop_swallowed_runs(runs, faces, openings) == 3 - len(left)
        assert [run.face for run in runs] == left


def _runs(*lines, thickness: float = 0.3, kind: str = "interior"):
    from samcloud.ortho.vector import double_walls

    faces = [double_walls._Face(index, np.array(a, dtype=float), np.array(b, dtype=float), {}, side=1) for index, (a, b) in enumerate(lines)]
    return double_walls, faces, [double_walls.WallRun(face.index, 0.0, face.length, thickness, kind, "exterior") for face in faces]


def test_the_edge_of_a_door_reveal_is_no_wall_beside_the_wall() -> None:
    module, faces, runs = _runs(([0.0, 0.0], [2.0, 0.0]), ([-0.05, -0.09], [0.08, -0.085]))
    assert module._drop_swallowed_runs(runs, faces, []) == 1 and [run.face for run in runs] == [0]


@pytest.mark.parametrize("end, turned", [([1.4, 0.025], 1), ([1.4, 0.12], 0), ([1.36, 0.17], 0)])
def test_a_short_piece_beside_a_door_takes_the_line_of_its_wall_only_when_it_lies_on_it(end: list[float], turned: int) -> None:
    module, faces, runs = _runs(([2.4, 0.0], [4.4, 0.0]), ([1.0, 0.0], end))
    before = faces[1].solid_normal.copy()
    assert module._align_short_pieces(runs, faces, 1.0) == turned
    if turned:
        assert np.allclose([faces[1].start[1], faces[1].end[1]], 0.0) and float(faces[1].solid_normal @ before) > 0.99
        assert runs[1].start == 0.0 and np.isclose(runs[1].end, faces[1].length)
    else:
        assert np.allclose(faces[1].end, end)


@pytest.mark.parametrize("thickness, kind, facade", [(0.34, "WINDOW", True), (0.15, "WINDOW", False), (0.34, "DOOR", False)])
def test_a_measured_thick_wall_with_a_window_behind_a_glazed_loggia_is_a_facade(thickness: float, kind: str, facade: bool) -> None:
    from samcloud.ortho.vector.indoor import Opening

    module, faces, runs = _runs(([0.0, 0.0], [4.0, 0.0]), thickness=thickness)
    faces[0].entity["_lintel_body"] = [thickness, 0.0, 1.0]
    assert module._glazed_facades(runs, faces, [Opening(kind, (2.0, 0.1), 1.2, 0.0, thickness)], 1.0) == int(facade)
    assert runs[0].kind == ("exterior" if facade else "interior")


def test_the_two_sides_of_a_lintel_lie_where_the_points_show_them() -> None:
    from types import SimpleNamespace

    module, faces, runs = _runs(([0.0, 0.0], [3.0, 0.0]), thickness=0.32)
    into = float(faces[0].solid_normal[1])
    rng = np.random.default_rng(3)
    x, z = rng.uniform(0.0, 3.0, 6000), rng.uniform(2.2, 2.4, 6000)
    side = np.where(rng.random(6000) < 0.5, 0.06, 0.31) + rng.normal(0.0, 0.005, 6000)
    seen = SimpleNamespace(wall_points=np.column_stack((x, into * side, z)), storey_height=2.5)
    assert np.allclose(module._lintel_sides(runs[0], faces[0], 0.32, seen, 1.0), (0.06, 0.31), atol=0.01)
    seen.wall_points = seen.wall_points[(side > 0.2) | (x < 1.0)]  # one side shows on a third of the length: nothing is known better
    assert module._lintel_sides(runs[0], faces[0], 0.32, seen, 1.0) == (0.0, 0.32)
