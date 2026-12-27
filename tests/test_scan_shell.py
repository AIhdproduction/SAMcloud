# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The closed shell of a scan model: rooms under a roof, flush storeys, walls the points prove, no wall through a stair."""

from __future__ import annotations

from types import SimpleNamespace

import ifcopenshell
import ifcopenshell.geom
from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import Polygon, box

import test_bim_scene_builder as scene_tests
from samcloud.bim.building_export import close_storey_edges, combine_level_scenes, level_flat_roofs, stack_storey_slabs
from samcloud.bim.core.geometry import compute_scene_geometry
from samcloud.bim.core.geometry.roof import prism_mesh, top_faces, volume
from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.model import CeilingElement, WallElement
from samcloud.bim.plan_model import PlanRoom
from samcloud.bim.scene_builder import build_scene
from samcloud.bim.shell_check import shell_findings, summary
from samcloud.scan_cad.ceilings import apply_ceilings
from samcloud.scan_cad.evidence import refuted_walls, walls_end_below_stairs
from samcloud.scan_cad.terraces import covered_places
from samcloud.scan_cad.walls import ScanFace, ScanWall, ScanWalls

FLOOR = scene_tests.FLOOR_Z


def _plate(x0, y0, x1, y1, height, step=0.05):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    x, y = x.ravel(), y.ravel()
    return np.column_stack((x, y, np.broadcast_to(height(x, y) if callable(height) else height, x.shape)))


def _room_plan(outline, top=2.6):
    return SimpleNamespace(units_per_metre=1.0, floor_z=0.0, rooms=[PlanRoom("R1", "Raum", {"exterior": list(outline.exterior.coords)}, outline.area, (1.0, 1.0))], ceiling_z=top)


def _planes(plan):
    return [step.get("plane") for step in plan.rooms[0].ceiling_steps or []]


def test_gable_roof_gives_two_slopes_that_meet_at_the_ridge():
    plan = _room_plan(box(0, 0, 8, 6))
    apply_ceilings(plan, _plate(0, 0, 8, 6, lambda x, y: 3.6 - 0.8 * np.abs(y - 3)), 3.0)
    planes = [plane for plane in _planes(plan) if plane]
    assert sorted(round(plane[1], 1) for plane in planes) == [-0.8, 0.8]
    for step in plan.rooms[0].ceiling_steps:
        ys = [y for _, y in step["outline"]]
        assert min(abs(y - 3) for y in ys) < 0.1  # both end at the ridge


@pytest.mark.parametrize("ceiling", [
    _plate(0, 0, 8, 6, 2.5),  # flat
    np.vstack([_plate(0, 0, 8, 6, 2.5), _plate(0, 2, 8, 2.2, 2.3)]),  # a beam below it
    _plate(0, 0, 8, 6, lambda x, y: 2.5 + 0.04 * x),  # a slab out of level
])
def test_flat_ceiling_stays_flat(ceiling):
    plan = _room_plan(box(0, 0, 8, 6))
    apply_ceilings(plan, ceiling, 3.0)
    assert not any(_planes(plan))


def test_body_under_slopes_is_closed_and_ends_where_the_roof_meets_the_floor():
    trimesh = pytest.importorskip("trimesh")
    roof = [(box(-1, -1, 11, 2), (0.0, 1.0, 0.0)), (box(-1, 2, 11, 6), (0.0, -1.0, 4.0))]
    faces = top_faces(box(0, -1, 10, 5), roof, 0.0)  # the slopes reach the floor at y = 0 and y = 4
    vertices, triangles = prism_mesh(faces, 0.0)
    body = trimesh.Trimesh(vertices, triangles, process=False)
    assert body.is_watertight and body.is_winding_consistent
    assert body.volume == pytest.approx(40.0, rel=0.01) and volume(faces, 0.0) == pytest.approx(40.0, rel=0.01)


def _attic():
    """The two-room flat below a ridge along x at y = 2.5; the slopes start 1.0 m above the floor at the long walls."""
    plan = scene_tests.make_plan()
    plan.openings = [opening for opening in plan.openings if opening.kind == "door"]
    for room in plan.rooms:
        x0, _, x1, _ = Polygon(room.polygon["exterior"]).bounds
        room.ceiling_z, room.ceiling_plane = FLOOR + 1.9, None
        room.ceiling_steps = [
            {"outline": [[x0 - 1, -1], [x1 + 1, -1], [x1 + 1, 2.5], [x0 - 1, 2.5]], "z": FLOOR + 1.9, "plane": [0.0, 0.8, FLOOR + 1.0]},
            {"outline": [[x0 - 1, 2.5], [x1 + 1, 2.5], [x1 + 1, 6], [x0 - 1, 6]], "z": FLOOR + 1.9, "plane": [0.0, -0.8, FLOOR + 5.0]},
        ]
    return plan


def test_walls_and_rooms_of_an_attic_follow_the_roof(tmp_path):
    scene = build_scene(_attic())
    geometry = compute_scene_geometry(scene)
    tops = {scene.elements[key].tag: wall for key, wall in geometry.walls.items()}
    gables = [wall for wall in tops.values() if abs(wall.direction[1]) > 0.9 and wall.thickness > 0.25]
    eaves = [wall for wall in tops.values() if abs(wall.direction[0]) > 0.9 and wall.thickness > 0.25]
    assert gables and eaves and all(wall.top_faces for wall in gables)
    assert all(wall.top_z - FLOOR == pytest.approx(3.0, abs=0.05) for wall in gables)
    assert all(wall.top_z - FLOOR < 1.4 for wall in eaves)
    for space in geometry.spaces.values():  # 4.7 m deep, on average 2.06 m high
        assert space.gross_area > 5 and len(space.top_faces) >= 2
    path = tmp_path / "attic.ifc"
    write_ifc(scene, path)
    model = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    highest = []
    for wall in model.by_type("IfcWall"):
        shape = ifcopenshell.geom.create_shape(settings, wall)
        vertices = np.asarray(shape.geometry.verts).reshape(-1, 3)
        assert len(vertices)
        highest.append(float(np.ptp(vertices[:, 2])))
    assert max(highest) == pytest.approx(3.0, abs=0.05) and min(highest) < 1.4


def test_an_overlay_goes_on_when_geos_fails_on_an_invalid_shape():
    import shapely
    from shapely.errors import GEOSException

    from samcloud.bim.scene_builder import _safe_overlay

    def difference(one, other, **grid):
        if not grid or not other.is_valid:
            raise GEOSException("TopologyException")
        return shapely.difference(one, other, **grid)

    bow_tie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
    assert _safe_overlay(difference, box(0, 0, 2, 2), bow_tie).area == pytest.approx(2.0)
    assert _safe_overlay(shapely.difference, box(0, 0, 2, 2), box(1, 0, 2, 2)).equals(box(0, 0, 1, 2))


def test_the_front_of_rooms_nobody_scanned_keeps_its_height():
    from copy import deepcopy

    plan = _attic()
    front = deepcopy(next(wall for wall in plan.walls if abs(wall.centreline[0][1] - wall.centreline[1][1]) < 0.01 and wall.thickness_m > 0.25))
    front.id, front.body_id, front.height_m = "W_FRONT", None, 2.9
    front.centreline = [[x, -9.0] for x, _ in front.centreline]
    plan.walls.append(front)
    walls = {wall.tag: wall.params for wall in build_scene(plan).elements.values() if hasattr(wall.params, "follows_ceiling")}
    assert walls["W_FRONT"].height == pytest.approx(front.height_m) and not walls["W_FRONT"].follows_ceiling  # the ceiling nearest to it belongs to a room 9 m away
    assert any(params.follows_ceiling for params in walls.values())


def test_a_low_ceiling_beside_the_end_of_a_wall_does_not_cut_it():
    from copy import deepcopy

    def height(first, last):
        plan = _attic()
        room = plan.rooms[0]
        room.ceiling_steps = [{"outline": [[-20, -20], [20, -20], [20, 20], [-20, 20]], "z": FLOOR + 1.9}]  # a landing
        x0, y0, x1, _ = Polygon(room.polygon["exterior"]).bounds
        front = deepcopy(next(wall for wall in plan.walls if abs(wall.centreline[0][1] - wall.centreline[1][1]) < 0.01 and wall.thickness_m > 0.25))
        front.id, front.body_id, front.height_m, front.centreline = "W_FRONT", None, 2.9, [[x0 + first, y0 - 0.45], [x0 + last, y0 - 0.45]]
        plan.walls.append(front)
        return next(element.params for element in build_scene(plan).elements.values() if element.tag == "W_FRONT").height

    assert height(-3.0, 0.4) == pytest.approx(2.9)
    assert height(0.2, 2.0) < 2.0


def _scan(walls, frames=(), floor=None, rays=None):
    """``walls``: (start, end, facing, thickness, exterior, evidence)."""
    faces = [ScanFace(np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(f, dtype=float), solid=np.ones(1, dtype=bool)) for a, b, f, *_ in walls]
    items = [ScanWall(index, 0.0, faces[index].length, wall[3], wall[4], wall[5]) for index, wall in enumerate(walls)]
    return ScanWalls(faces, items, frames=np.vstack(frames), floor=np.zeros((0, 2)) if floor is None else floor[:, :2], ceiling=_plate(-1, -1, 11, 7, 2.6, 0.1),
                     rays=np.zeros((0, 6)) if rays is None else rays)


def _surface(x0, x1, y, low=0.0, high=2.5):
    x, z = np.meshgrid(np.arange(x0, x1, 0.02), np.arange(low, high, 0.05))
    return np.column_stack((x.ravel(), np.full(x.size, float(y)), z.ravel(), np.full(x.size, 100.0)))


def test_beam_over_open_floor_is_no_wall_but_the_lintel_of_a_gate_is():
    beam = ((0, 3), (5, 3), (0, -1), 0.2, False, "one-sided")
    assert refuted_walls(_scan([beam], [_surface(0, 5, 3, 2.1)], _plate(0, 2, 5, 4, 0.0))) == {0: "hanging"}
    beside = [((-3, 3), (0, 3), (0, -1), 0.2, True, "one-sided"), ((5, 3), (8, 3), (0, -1), 0.2, True, "one-sided")]
    gate = _scan([(*beam[:4], True, "one-sided"), *beside], [_surface(0, 5, 3, 2.1), _surface(-3, 0, 3), _surface(5, 8, 3)], _plate(0, 2, 5, 4, 0.0))
    assert refuted_walls(gate) == {}


FAR = _surface(8, 10, 6)  # another wall of the storey, as high as it


def _views(x0, x1, low=0.1, high=2.5, stations=3, y=0.0):
    """Rays of ``stations`` scanners that pass through the wall on ``y`` everywhere between ``x0`` and ``x1``."""
    x, z = (values.ravel() for values in np.meshgrid(np.arange(x0 + 0.02, x1, 0.04), np.arange(low, high, 0.08)))
    rays = []
    for scanner in [(0.5 + 1.2 * index, y - 2.0, 1.5) for index in range(stations)]:
        start = np.broadcast_to(scanner, (x.size, 3))
        rays.append(np.column_stack((start, start + 2 * (np.column_stack((x, np.full(x.size, y), z)) - start))))
    return np.vstack(rays)


def _wall(length=4, exterior=False, evidence="one-sided"):
    return ((0, 0), (length, 0), (0, 1), 0.1, exterior, evidence)


GLASS = [_surface(x, x + 0.10, 0) for x in (0, 1.3, 2.6, 3.9)] + [_surface(0, 4, 0, 0, 0.1)]
CHEEK = (cheek := _surface(0, 1.6, 0, 0.3, 2.2))[cheek[:, 2] >= 2.1 - cheek[:, 0] * 1.2]


@pytest.mark.parametrize(("wall", "surface", "rays"), [
    (_wall(), [_surface(0, 4, 0, 0, 1.0)], _views(0, 4, 1.1)),  # a parapet, the view goes over it
    (_wall(), [_surface(0, 1.6, 0)], None),  # as high as the room, 40 % of its length scanned
    (_wall(), [_surface(0, 4, 0, 1.45)], None),  # cupboards before it up to 1.4 m
    (_wall(), [_surface(0, 4, 0, 1.45)], _views(0, 4, 0.1, 1.4, stations=1)),  # one scanner alone proves no free view
    (_wall(), [_surface(0, 4, 0, 1.85)], None),
    (_wall(exterior=True), [_surface(0, 1.5, 0, 1.4)], None),  # the wall of a stairwell above the landing
    (_wall(), GLASS, _views(0, 4)),  # posts and a sill: the view goes through glass
    (_wall(1.6), [CHEEK], None),
    (_wall(exterior=True), [_surface(0, 4, 0, 0.6, 1.0), _surface(0, 4, 0, 1.8, 2.2)], _views(0, 4)),  # sill and head of a band of windows
])
def test_what_was_not_seen_refutes_no_wall(wall, surface, rays):
    for floor in (None, _plate(0, -1, 4, 1, 0.0)):
        assert refuted_walls(_scan([wall], [*surface, FAR], floor, rays)) == {}


def test_the_cheek_of_a_dormer_stands_on_the_roof():
    scan = _scan([_wall(1.6)], [CHEEK, FAR], _plate(0, -1, 1.6, 1, 0.0), _views(0, 1.6, 0.1, 0.5))  # the room below the slope goes on
    roof = _plate(-1, -1, 3, 1, lambda x, y: 2.1 - 1.2 * x)
    assert refuted_walls(replace(scan, ceiling=roof[roof[:, 2] > 0.1])) == {}


def test_free_view_through_a_front_refutes_it():
    sparse = [_surface(0, 0.8, 0), FAR]
    assert refuted_walls(_scan([_wall()], sparse, rays=_views(0.9, 4))) == {0: "open"}
    assert refuted_walls(_scan([_wall()], sparse, rays=_views(0.9, 4, stations=1))) == {}
    assert refuted_walls(_scan([_wall(evidence="two-sided")], sparse, rays=_views(0.9, 4))) == {}
    assert refuted_walls(_scan([_wall(evidence="glazing")], sparse, rays=_views(0.9, 4))) == {}
    boards = [_surface(0, 4, 0, 1.3, 1.6), _surface(1, 2.6, 0, 0, 1.2), FAR]  # stored things under a beam, the room seen above
    assert refuted_walls(_scan([_wall()], boards, rays=_views(0, 4, 1.7))) == {0: "open"}
    canopy = [_surface(0, 4, 0, 2.1), _surface(0, 0.1, 0), _surface(3.9, 4, 0), FAR]  # two posts and a beam, no sill
    assert refuted_walls(_scan([_wall(exterior=True)], canopy, rays=_views(0.1, 3.9, 0.1, 2.0))) == {0: "open"}


def test_a_roof_seen_from_outdoors_is_no_wall_under_the_slope():
    scan = _scan([((0, 3), (3, 3), (0, 1), 0.2, True, "one-sided")], [_surface(0, 3, 3, 0.6, 1.4), FAR], _plate(0, 0, 3, 5, 0.0))
    low = replace(scan, ceiling=_plate(-1, -1, 4, 6, lambda x, y: 3.0 - 0.6 * y))
    assert refuted_walls(low) == {0: "indoors"}
    boards = replace(low, frames=np.vstack((low.frames, np.column_stack((_surface(0, 3, 3, 0.05, 1.1)[:, :3], np.full(len(_surface(0, 3, 3, 0.05, 1.1)), 100))))))
    assert refuted_walls(boards) == {}  # they part the room from the space below the eaves
    assert refuted_walls(replace(low, floor=low.floor[low.floor[:, 1] < 3])) == {}  # nothing of the room behind it: the outer wall


@pytest.mark.parametrize(("gap", "expected"), [(0.25, {1: "doubled"}), (0.60, {})])
def test_cladding_right_before_a_wall_is_no_second_wall(gap, expected):
    walls = [((0, 0), (5, 0), (0, 1), 0.2, True, "one-sided"), ((1, gap), (3, gap), (0, 1), 0.2, False, "one-sided")]
    assert refuted_walls(_scan(walls, [_surface(0, 5, 0), _surface(1, 3, gap)])) == expected


def _flight():
    return {"id": "ST001", "start": [1.0, 1.0], "direction_deg": 0.0, "width_m": 1.2, "riser_count": 11, "riser_height_m": 0.2, "tread_depth_m": 0.28,
            "from_z": FLOOR, "to_z": FLOOR + 2.2, "footprint": [[1.0, 0.4], [3.8, 0.4], [3.8, 1.6], [1.0, 1.6]], "waist_m": 0.18, "confidence": 1.0, "evidence": {}, "railings": []}


def _with_wall_in_flight():
    plan = scene_tests.make_plan()
    plan.stairs = [_flight()]
    plan.walls.append(scene_tests._wall("W9", (1.2, 1.3), (3.6, 1.3), 0.1, "interior"))
    return plan


def test_wall_under_a_flight_ends_at_its_underside_and_a_real_wall_stays():
    under, x = _with_wall_in_flight(), np.arange(1.2, 3.6, 0.02)
    low = np.vstack([np.column_stack((x, np.full(x.size, 1.3), np.full(x.size, z), np.full(x.size, 100.0))) for z in np.arange(0.05, 0.6, 0.05)])
    assert walls_end_below_stairs(under, low) == 1
    scene = build_scene(under)
    geometry = compute_scene_geometry(scene)
    wall = next(wall for key, wall in geometry.walls.items() if scene.elements[key].tag == "W9")
    below = [face for face in wall.top_faces if face.plane[0] > 0.5]  # the rest reaches on into the partition behind the flight
    assert sum(face.outline.length for face in below) > 0.9 * 2 * 2.4 and wall.net_volume < 0.7 * wall.length * 0.1 * 2.6
    assert summary(shell_findings(scene, geometry))["wall_in_stair"] == 0

    beside = _with_wall_in_flight()
    walls_end_below_stairs(beside, _surface(1.2, 3.6, 1.3, 0.0, 2.6))
    regions = [Polygon(ring) for ring in beside.stairs[0]["walls_end_below"]["outlines"]]
    assert all(region.distance(Polygon([(1.3, 1.29), (3.5, 1.29), (3.5, 1.31), (1.3, 1.31)])) > 0 for region in regions)


def test_a_stub_out_of_the_tooth_of_a_panelling_goes_and_a_pier_stays():
    from samcloud.scan_cad.evidence import without_stubs

    def left(*frames):
        return len(without_stubs(_scan([stub], list(frames), floor)).walls)

    stub = ((2, 0), (2, 0.55), (1, 0), 0.2, True, "one-sided")
    floor = _plate(0, -1, 4, 2, 0.0)
    turned = lambda low, high: _surface(low, high, 2.0)[:, [1, 0, 2, 3]]  # noqa: E731
    assert left(turned(0.0, 0.04), turned(0.2, 0.38)) == 0
    assert left(turned(0.0, 0.55)) == 1
    assert left(turned(0.0, 0.2), turned(0.35, 0.55)) == 1  # something stands before a part of it


def test_shell_findings_name_what_is_open():
    plan = scene_tests.make_plan()
    scene = build_scene(plan)
    assert summary(shell_findings(scene, compute_scene_geometry(scene))) == {"wall_in_stair": 0, "stair_blocked": 0, "ceiling_hole": 0, "open_edge": 0, "in_the_air": 0}
    broken = scene.model_copy(deep=True)
    ceiling = next(key for key, element in broken.elements.items() if isinstance(element, CeilingElement))
    outer = max((key for key, element in broken.elements.items() if isinstance(element, WallElement)), key=lambda key: compute_scene_geometry(broken).walls[key].length)
    del broken.elements[ceiling], broken.elements[outer]
    found = summary(shell_findings(broken, compute_scene_geometry(broken)))
    assert found["ceiling_hole"] >= 1 and found["open_edge"] >= 1

    crossed = _with_wall_in_flight()
    scene = build_scene(crossed)
    assert [item["element"] for item in shell_findings(scene, compute_scene_geometry(scene)) if item["kind"] == "wall_in_stair"] == ["W9"]


def test_missing_front_of_a_stairwell_is_reported():
    """The flight lies beside the room, not in it: the shell has to go around the stairwell."""
    plan = scene_tests.make_plan()
    scene = build_scene(plan)
    right = max(max(wall.axis_start[0], wall.axis_end[0]) for wall in compute_scene_geometry(scene).walls.values())
    x0, x1 = right + 0.1, right + 1.3
    plan.stairs = [{**_flight(), "start": [x0 + 0.6, 1.0], "direction_deg": 90.0, "footprint": [[x0, 1.0], [x1, 1.0], [x1, 3.8], [x0, 3.8]]}]
    sides = {"S": ((x0 - 0.1, 0.95), (x1 + 0.1, 0.95)), "N": ((x0 - 0.1, 3.95), (x1 + 0.1, 3.95)), "E": ((x1 + 0.1, 0.9), (x1 + 0.1, 4.0))}

    def findings(missing=""):
        around = scene_tests.make_plan()
        around.stairs = plan.stairs
        around.walls += [scene_tests._wall(f"W{key}", *ends, 0.2, "exterior") for key, ends in sides.items() if key != missing]
        built = build_scene(around)
        return [item for item in shell_findings(built, compute_scene_geometry(built)) if item["kind"] == "open_edge"]

    assert findings() == []
    (gap,) = findings("E")
    assert gap["size"] > 2.0 and gap["at"][0] == pytest.approx(x1, abs=0.1)


def _open_bodies(model, ifc_class):
    """Names of the elements whose body is not closed."""
    trimesh = pytest.importorskip("trimesh")
    found = []
    for item in model.by_type(ifc_class):
        shape = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), item).geometry
        mesh = trimesh.Trimesh(np.asarray(shape.verts).reshape(-1, 3).round(5), np.asarray(shape.faces).reshape(-1, 3))
        if not (mesh.is_watertight and mesh.volume > 0):
            found.append(item.Name)
    return found


def test_space_above_a_suspended_ceiling_is_closed_to_the_outside(tmp_path):
    lower, upper = scene_tests.make_plan(), scene_tests.make_plan()
    upper.level_id, upper.level_name = "level_2", "Upper"
    upper.floor_z, upper.ceiling_z = lower.floor_z + 3.6, lower.ceiling_z + 3.6
    for room in upper.rooms:
        for name in ("floor_z", "ceiling_z"):
            if getattr(room, name, None) is not None:
                setattr(room, name, getattr(room, name) + 3.6)
    scene = combine_level_scenes([build_scene(lower), build_scene(upper)])
    stack_storey_slabs(scene, set(), 1.5)  # nothing measured: the slab keeps its assumed thickness and a slot stays
    assert close_storey_edges(scene) > 0
    geometry = compute_scene_geometry(scene)
    strips = [strip for ceiling in geometry.ceilings.values() for strip in ceiling.upstands]
    underside = min(slab.bottom_z for slab in geometry.slabs.values() if slab.top_z > lower.floor_z + 1)
    assert all(plane[2] == pytest.approx(underside) for _, plane in strips)
    assert sum(Polygon(outline).area for outline, _ in strips) == pytest.approx(2 * (8.3 + 5.3) * 0.2, rel=0.1)
    write_ifc(scene, tmp_path / "edge.ifc")
    model = ifcopenshell.open(str(tmp_path / "edge.ifc"))
    assert len(model.by_type("IfcCovering")) == len(lower.rooms) + len(upper.rooms)  # the edge belongs to its ceiling
    assert _open_bodies(model, "IfcCovering") == [] and _open_bodies(model, "IfcWall") == []


def test_two_roofs_that_meet_only_beside_a_chimney_are_cut_there():
    outline = box(0, 0, 12, 6).difference(box(5, 0, 6, 4))
    roof = np.vstack([_plate(0, 0, 5.5, 6, lambda x, y: 4.0 - 0.6 * np.abs(y - 4.0)), _plate(5.5, 0, 12, 6, lambda x, y: np.minimum(0.4 + 0.6 * y, 6.4 - 0.6 * y))])
    plan = _room_plan(outline)
    apply_ceilings(plan, roof[~((roof[:, 0] > 5) & (roof[:, 0] < 6) & (roof[:, 1] < 4))], 5.0)
    areas = sorted(round(plane[2] + plane[1] * 2.0, 1) for plane in _planes(plan) if plane and plane[1] > 0)
    assert areas == [1.6, 2.8]  # both lower slopes keep their own height


def test_walls_share_no_volume_and_a_chimney_is_there_once():
    from samcloud.bim.scene_builder import _cut_wall_overlaps
    from samcloud.scan_cad.evidence import columns_once

    scene = build_scene(scene_tests.make_plan())
    walls = [element for element in scene.elements.values() if isinstance(element, WallElement)]
    host = next(wall for wall in walls if wall.name == "W001")
    middle = host.params.start[1]
    extra = host.model_copy(update={"id": "extra", "name": "X", "tag": "X", "params": host.params.model_copy(update={"start": (1.0, middle), "end": (1.0, middle + 1.0), "thickness": 0.2})})
    inside = host.model_copy(update={"id": "inside", "name": "Y", "tag": "Y", "params": host.params.model_copy(update={"start": (2.0, middle), "end": (3.0, middle), "thickness": 0.1})})
    scene.add(extra)
    scene.add(inside)
    footprints = {key: Polygon(wall.footprint) for key, wall in compute_scene_geometry(scene).walls.items()}
    assert _cut_wall_overlaps(scene, footprints, [{"a": "W001", "b": "X"}, {"a": "W001", "b": "Y"}]) == []
    assert "inside" not in scene.elements
    cut, whole = (compute_scene_geometry(scene).walls[key] for key in ("extra", host.id))
    assert cut.net_volume == pytest.approx(0.2 * 0.85 * cut.height, rel=0.01) and not whole.top_faces

    pier = [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]
    plan = SimpleNamespace(columns=[{"id": "C1", "footprint": pier}], furniture=[SimpleNamespace(footprint=[[0.05, 0.05], [0.5, 0.05], [0.5, 0.5], [0.05, 0.5]]), SimpleNamespace(footprint=[[0, 0], [2, 0], [2, 0.5], [0, 0.5]])])
    assert columns_once(plan) == 1 and len(plan.furniture) == 1  # the counter that reaches past the pier stays


def test_a_steep_roof_the_classes_call_a_wall_is_a_ceiling_and_a_dormer_stays_level():
    from samcloud.scan_cad.roof import sloped_wall_points

    outline = box(0, 0, 8, 5)
    slope = lambda x, y: np.minimum(np.minimum(0.8 + 0.85 * x, 2.1), 0.5 + 0.85 * (8 - x))
    whole = np.vstack([_plate(0, 0, 8, 5, slope), _plate(0, 1.6, 1.5, 3.2, lambda x, y: np.full_like(x, 2.1))])
    dormer = (whole[:, 0] < 1.5) & (whole[:, 1] > 1.6) & (whole[:, 1] < 3.2)
    whole = whole[~dormer | (whole[:, 2] == 2.1)]
    steep = whole[:, 2] < 2.05
    rows = np.linspace(0.2, 2.1, 60)
    wall = np.array([(x, y, z) for y in np.linspace(0, 5, 160) for x in (3.98, 4.0) for z in rows])
    slopes = sloped_wall_points(np.vstack((whole[steep], wall)), whole[~steep])
    assert len(slopes) > 0.6 * steep.sum() and not ((slopes[:, 0] > 1.7) & (slopes[:, 0] < 6.0)).any()  # the wall is no slope
    plan = _room_plan(outline)
    apply_ceilings(plan, np.vstack((whole[~steep], slopes)), 3.0)
    steps = plan.rooms[0].ceiling_steps
    tilted = [Polygon(step["outline"]).intersection(outline).area for step in steps if step.get("plane")]
    assert sum(tilted) == pytest.approx(1.53 * 3.4 + 1.88 * 5, rel=0.1)


def test_front_with_door_frames_between_two_walls_is_real_and_a_canopy_beam_is_not():
    front = ((0, 0), (3, 0), (0, 1), 0.2, True, "one-sided")
    walls = [front, ((0, -2), (0, 5), (1, 0), 0.2, True, "two-sided"), ((3, -2), (3, 5), (1, 0), 0.2, True, "two-sided")]
    beam = _surface(0, 3, 0, 2.2)
    sides = [np.column_stack((np.full(5000, x), np.tile(np.linspace(-2, 5, 100), 50), np.repeat(np.linspace(0, 2.5, 50), 100), np.full(5000, 100.0))) for x in (0.0, 3.0)]
    posts = [_surface(x, x + 0.08, 0) + (0, 0, 0, 3) for x in (0.4, 1.4, 1.5, 2.5)]
    seen = _views(0.1, 2.9, 0.1, 2.1)
    assert 0 in refuted_walls(_scan(walls, [beam, *sides], rays=seen))
    assert 0 not in refuted_walls(_scan(walls, [beam, *sides, *posts], rays=seen))
    assert 0 in refuted_walls(_scan(walls, [beam, *sides, *posts[2:]], rays=seen))  # a window at one end only


def test_a_gable_cuts_no_room_that_goes_on_under_the_next_roof():
    from samcloud.scan_cad.eaves import Eave, rooms_to_eaves

    high, low = Eave(0.0, 6.0, 3.5, 5.0, 0.0, 4.0, (True, True)), Eave(0.0, 5.0, 2.5, 4.0, 4.0, 9.0, (True, True))
    (room,) = rooms_to_eaves([Polygon([(0, 0), (5, 0), (5, 4), (4, 4), (4, 9), (0, 9)])], [high, low], [], 1.0)
    assert room.intersection(box(3.0, 3.0, 4.0, 4.0)).area == pytest.approx(1.0, abs=0.02)


def test_a_slit_in_the_facade_is_closed_and_a_door_gap_or_a_slit_indoors_is_not():
    from samcloud.bim.scene_builder import _close_facade_slits

    def run(gap, room_beyond=False, aside=0.05):
        scene = build_scene(scene_tests.make_plan())
        host = next(element for element in scene.elements.values() if isinstance(element, WallElement) and element.name == "W001")
        for key in [key for key, element in scene.elements.items() if isinstance(element, WallElement)]:
            del scene.elements[key]
        pieces = {"a": ((0, 0), (3, 0)), "b": ((3 + gap, aside), (6, aside)), "c": ((6, 0), (6, 4)), "d": ((6, 4), (0, 4)), "e": ((0, 4), (0, 0))}
        for key, (start, end) in pieces.items():
            scene.elements[key] = host.model_copy(update={"id": key, "name": key, "tag": key, "params": host.params.model_copy(update={"start": start, "end": end, "thickness": 0.2})})
        footprints = {key: box(min(a[0], b[0]) - 0.1 * (a[0] == b[0]), min(a[1], b[1]) - 0.1 * (a[1] == b[1]), max(a[0], b[0]) + 0.1 * (a[0] == b[0]), max(a[1], b[1]) + 0.1 * (a[1] == b[1])) for key, (a, b) in pieces.items()}
        rooms = [box(0.1, 0.2, 5.9, 3.9)] + ([box(0, -4, 6, -0.1)] if room_beyond else [])
        added = _close_facade_slits(scene, footprints, rooms, [], lambda tag: tag)
        return added, scene

    added, scene = run(0.2)
    assert len(added) == 1 and compute_scene_geometry(scene).walls[added[0]].net_volume > 0
    assert len(run(0.6)[0]) == 1 and run(0.6, aside=0.35)[0] == []  # a pier hid the wall there; two walls beside each other have a way between them
    assert run(0.8)[0] == [] and run(0.2, room_beyond=True)[0] == []


def test_a_room_inside_a_room_counts_once_and_a_pier_belongs_to_the_gross_area():
    plan = scene_tests.make_plan()
    room = plan.rooms[0]
    x0, y0, _, _ = Polygon(room.polygon["exterior"]).bounds
    before = next(iter(compute_scene_geometry(build_scene(plan)).spaces.values())).gross_area
    upm = plan.units_per_metre
    ring = lambda size: [[x0 + 0.5 * upm, y0 + 0.5 * upm], [x0 + (0.5 + size) * upm, y0 + 0.5 * upm], [x0 + (0.5 + size) * upm, y0 + (0.5 + size) * upm], [x0 + 0.5 * upm, y0 + (0.5 + size) * upm]]
    for size, missing in ((0.4, 0.0), (1.5, 2.25)):
        room.polygon = {**room.polygon, "holes": [ring(size)]}
        space = next(iter(compute_scene_geometry(build_scene(plan)).spaces.values()))
        assert space.gross_area == pytest.approx(before - missing, abs=0.01)


def test_a_wall_cut_in_two_by_another_wall_keeps_its_body_and_openings(tmp_path):
    from samcloud.bim.scene_builder import _cut_wall_overlaps

    scene = build_scene(scene_tests.make_plan())
    before = compute_scene_geometry(scene)
    host = next(element for element in scene.elements.values() if isinstance(element, WallElement) and any(o.host_wall_id == element.id for o in before.openings.values()))
    wall = before.walls[host.id]
    middle = next(np.asarray(wall.axis_start) + np.asarray(wall.direction) * at for at in np.arange(0.6, wall.length, 0.1)
                  if all(at < o.s_min - 0.3 or at > o.s_max + 0.3 for o in before.openings.values() if o.host_wall_id == host.id))
    normal = np.asarray((-wall.direction[1], wall.direction[0]))
    scene.add(host.model_copy(update={"id": "pier", "name": "P", "tag": "P", "params": host.params.model_copy(update={
        "start": tuple(middle - normal), "end": tuple(middle + normal), "thickness": 0.2, "height": host.params.height + 0.1})}))
    footprints = {key: Polygon(item.footprint) for key, item in compute_scene_geometry(scene).walls.items()}
    assert _cut_wall_overlaps(scene, footprints, [{"a": host.name, "b": "P"}]) == []
    write_ifc(scene, tmp_path / "cut.ifc")
    model = ifcopenshell.open(str(tmp_path / "cut.ifc"))
    cut = next(item for item in model.by_type("IfcWall") if item.Name == host.name)
    body = next(item for item in cut.Representation.Representations if item.RepresentationIdentifier == "Body")
    assert body.RepresentationType == "SweptSolid" and len(body.Items) == 2 and cut.HasOpenings
    shape = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), cut).geometry
    corners = np.asarray(shape.verts).reshape(-1, 3)[np.asarray(shape.faces).reshape(-1, 3)]
    made = float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6)
    assert made == pytest.approx(wall.net_volume - 0.2 * wall.thickness * wall.height, rel=0.01)


@pytest.mark.parametrize(("landing", "holes"), [(0.8, 0), (6.0, 1)])
def test_a_stairwell_with_its_landing_is_no_hole_in_the_ceiling(landing, holes):
    square = box(0, 0, 6, 12)
    well = box(0, 0, 2, 3 + landing + 1)  # flight 1 m wide and 3 m long along y, open beside it and over the landing
    scene = SimpleNamespace(elements={}, storeys={"1": SimpleNamespace(name="EG", elevation=0.0)})
    flight = SimpleNamespace(origin=(1.0, 0.5, 0.0), tread_count=12, tread_length=0.25, riser_height=0.18, top_z=2.34)
    geometry = SimpleNamespace(
        walls={}, slabs={}, columns={}, openings={}, windows={}, doors={},
        stairs={"s": SimpleNamespace(direction=(0.0, 1.0), normal=(-1.0, 0.0), width=1.0, storey_id="1", flights=[flight])},
        spaces={"r": SimpleNamespace(exterior=list(square.exterior.coords), holes=[], storey_id="1", floor_z=0.0)},
        ceilings={"c": SimpleNamespace(outline=list(square.difference(well).exterior.coords), storey_id="1", plane_normal=None, rises_to=None, upstands=(), elevation=2.5)},
    )
    assert holes == sum(item["kind"] == "ceiling_hole" for item in shell_findings(scene, geometry))


def test_a_narrow_flat_strip_beside_a_slope_keeps_the_slope_from_rising_over_it():
    room = box(0, 0, 3.4, 2.4)
    points = _plate(0, 0, 3.4, 2.4, lambda x, y: np.minimum(2.2, 2.84 - 0.8 * x))  # flat for 0.8 m, then down
    plan = _room_plan(room)
    apply_ceilings(plan, points, 3.0)
    steps = plan.rooms[0].ceiling_steps
    assert [bool(step.get("plane")) for step in steps].count(False) == 1
    flat = next(step for step in steps if not step.get("plane"))
    assert flat["z"] == pytest.approx(2.2, abs=0.05) and Polygon(flat["outline"]).intersection(room).area == pytest.approx(1.92, abs=0.5)


def test_a_ceiling_step_running_along_inside_a_wall_leaves_the_wall_its_body(tmp_path, monkeypatch):
    from samcloud.bim.core.geometry.roof import TopFace, over_whole_width
    from samcloud.bim.core.ifc import writer

    scene = build_scene(scene_tests.make_plan())
    geometry = compute_scene_geometry(scene)
    key = next(o.host_wall_id for o in geometry.openings.values())
    wall = geometry.walls[key]
    start, along = np.asarray(wall.axis_start) - np.asarray(geometry.origin), np.asarray(wall.direction)
    across = np.asarray((-along[1], along[0]))
    at = lambda s, t: tuple(start + along * s + across * t * wall.thickness)
    length, top = wall.length, wall.top_z
    faces = (  # the step runs at a slight angle through the thickness, the lower side slopes a little
        TopFace(Polygon([at(0, -0.5), at(length, -0.5), at(length, 0.2), at(0, 0.45)]), (0.03 * along[0], 0.03 * along[1], top - 0.2)),
        TopFace(Polygon([at(0, 0.45), at(length * 0.4, 0.35), at(length * 0.4, 0.5), at(0, 0.5)]), (0.0, 0.0, top)),
        TopFace(Polygon([at(length * 0.4, 0.35), at(length, 0.2), at(length, 0.5), at(length * 0.4, 0.5)]), (0.0, 0.0, top)),
    )
    whole = over_whole_width(list(faces), wall, geometry.origin)
    assert sum(face.outline.area for face in whole) == pytest.approx(length * wall.thickness, rel=0.01)
    assert all(face.plane[2] == pytest.approx(top) for face in whole if face.outline.area > 0.01)  # the higher side
    geometry.walls[key] = replace(wall, top_faces=tuple(whole))
    monkeypatch.setattr(writer, "compute_scene_geometry", lambda _scene, *args, **kwargs: geometry)
    write_ifc(scene, tmp_path / "step.ifc")
    model = ifcopenshell.open(str(tmp_path / "step.ifc"))
    item = next(entity for entity in model.by_type("IfcWall") if entity.Name == scene.elements[key].name)
    body = next(entry for entry in item.Representation.Representations if entry.RepresentationIdentifier == "Body")
    assert len(body.Items) == 1 and item.HasOpenings
    shape = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), item).geometry
    assert len(shape.faces) > 0
    assert _open_bodies(model, "IfcWall") == []


def test_a_wall_below_two_ceilings_and_a_ceiling_with_a_step_are_closed_bodies(tmp_path):
    plan = scene_tests.make_plan()
    room = max(plan.rooms, key=lambda item: item.area_m2)
    x0, y0, x1, y1 = Polygon(room.polygon["exterior"]).bounds
    plan.walls[0].evidence = "two-sided"  # from a scan
    middle = (x0 + x1) / 2
    room.ceiling_steps = [{"outline": [[x0 - 1, y0 - 1], [middle, y0 - 1], [middle, y1 + 1], [x0 - 1, y1 + 1]], "z": FLOOR + 2.3},
                          {"outline": [[middle, y0 - 1], [x1 + 1, y0 - 1], [x1 + 1, y1 + 1], [middle, y1 + 1]], "z": FLOOR + 2.6}]
    scene = build_scene(plan)
    ceilings = [element for element in scene.elements.values() if isinstance(element, CeilingElement)]
    assert len(ceilings) == len(plan.rooms) + 1 and sum(bool(item.params.upstands) for item in ceilings) == 1  # no body of its own for the step
    write_ifc(scene, tmp_path / "steps.ifc")
    model = ifcopenshell.open(str(tmp_path / "steps.ifc"))
    assert _open_bodies(model, "IfcCovering") == [] and _open_bodies(model, "IfcWall") == []


def test_a_ceiling_whose_outline_touches_itself_is_a_closed_body(tmp_path):
    scene = build_scene(scene_tests.make_plan())
    ceiling = next(element for element in scene.elements.values() if isinstance(element, CeilingElement))
    ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0), (1.0, 1.0), (0.0, 1.0)]
    scene.elements[ceiling.id] = ceiling.model_copy(update={"params": ceiling.params.model_copy(update={"outline": ring, "trim_to_walls": False})})
    write_ifc(scene, tmp_path / "touching.ifc")
    model = ifcopenshell.open(str(tmp_path / "touching.ifc"))
    assert len(model.by_type("IfcCovering")) and _open_bodies(model, "IfcCovering") == []


def test_strips_that_touch_in_a_point_are_one_closed_body():
    from collections import Counter
    from types import SimpleNamespace

    from samcloud.bim.core.geometry.roof import prism_mesh, upstand_faces

    slab = box(0, 0, 4, 4)
    square = lambda x, y, z: (tuple(box(x, y, x + 1, y + 1).exterior.coords)[:-1], (0.0, 0.0, z))
    ceiling = SimpleNamespace(upstands=(square(1, 1, 3.0), square(2, 2, 3.2)), thickness=0.1, polygon=lambda origin: slab, plane_normal=None, elevation=2.5)
    faces = upstand_faces(ceiling, (0.0, 0.0))
    _, triangles = prism_mesh(faces, 2.5)
    assert set(Counter(tuple(sorted(edge)) for a, b, c in triangles for edge in ((a, b), (b, c), (c, a))).values()) == {2}


def test_a_strip_a_hair_beside_a_slope_and_lower_than_its_top_leaves_the_body_closed():
    from collections import Counter
    from types import SimpleNamespace

    from samcloud.bim.core.geometry import roof

    base, slab = (0.8, 0.0, 0.0), Polygon([(0, 0), (2.067, 0), (2.067, 1.703), (0.246, 1.7), (0, 1.7)])
    strip = ((0.3512, 1.8005), (0.3529, 1.7005), (2.042, 1.7029), (2.0419, 1.8029)), (0.0, 0.0, 1.654)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(roof, "ceiling_plane", lambda ceiling, origin: base)
        faces = roof.upstand_faces(SimpleNamespace(upstands=(strip,), thickness=0.1, polygon=lambda origin: slab), (0.0, 0.0))
    assert len(faces) == 2 and max(x for face in faces if face.plane[0] == 0 for x, _ in face.outline.exterior.coords) == pytest.approx(1.9425, abs=2e-3)  # beyond, the slope itself is higher
    _, triangles = roof.prism_mesh(faces, base, roof.STRIP_GRID)
    assert set(Counter(tuple(sorted(edge)) for a, b, c in triangles for edge in ((a, b), (b, c), (c, a))).values()) == {2}


def test_ceilings_of_two_heights_meet_in_a_step_and_not_in_a_ramp():
    plan = _room_plan(box(0, 0, 12, 6), 3.4)
    beams = np.vstack([_plate(0, 0, 12, 6, lambda x, y: np.where((x % 4) < 1.0, 2.8, 3.2))])
    apply_ceilings(plan, beams, 5.0)
    steps = plan.rooms[0].ceiling_steps
    assert {round(step["z"], 1) for step in steps} == {2.8, 3.2} and not any(step.get("plane") for step in steps)
    assert sum(Polygon(step["outline"]).area for step in steps) == pytest.approx(14 * 8, rel=0.02)  # one metre past the room, no hole


def test_a_measured_slope_stays_one_and_is_not_continued_where_nothing_was_seen():
    plan = _room_plan(box(0, 0, 14, 8), 3.0)
    flat, slope = _plate(4, 0, 14, 8, 3.0), _plate(2.4, 0, 4, 8, lambda x, y: 3.0 - 0.8 * (4 - x))
    apply_ceilings(plan, np.vstack((flat, slope)), 5.0)
    assert min(step["z"] for step in plan.rooms[0].ceiling_steps or [{"z": 3.0}]) > 1.5  # the unseen 2.4 m would fall to -0.2
    raked = _room_plan(box(0, 0, 14, 8), 4.0)
    apply_ceilings(raked, _plate(0, 0, 14, 8, lambda x, y: 4.0 - 0.2 * x), 5.0)
    assert [round(plane[0], 2) for plane in _planes(raked) if plane] == [-0.2]


def test_a_flat_roof_keeps_one_top_over_beams_and_panels():
    scene = build_scene(scene_tests.make_plan())
    ceiling = next(key for key, element in scene.elements.items() if isinstance(element, CeilingElement))
    item, low = scene.elements[ceiling], scene.elements[ceiling].params.elevation
    scene.elements[ceiling] = item.model_copy(update={"params": item.params.model_copy(update={"outline": [(0, 0), (4, 0), (4, 4), (0, 4)]})})
    for key, x, drop in (("beam", 4, 0.3), ("panel", 5, 0.1), ("annex", 9, 2.0)):
        scene.add(item.model_copy(update={"id": key, "tag": key, "params": item.params.model_copy(update={"outline": [(x, 0), (x + (1 if key == "beam" else 4), 0), (x + (1 if key == "beam" else 4), 4), (x, 4)], "elevation": low - drop})}))
    for key in [key for key, element in scene.elements.items() if isinstance(element, CeilingElement) and key not in (ceiling, "beam", "panel", "annex")]:
        del scene.elements[key]
    assert level_flat_roofs(scene) == 2
    tops = {key: round(scene.elements[key].params.elevation + scene.elements[key].params.thickness - low - item.params.thickness, 3) for key in (ceiling, "beam", "panel", "annex")}
    assert tops == {ceiling: 0.0, "beam": 0.0, "panel": 0.0, "annex": -2.0}
    assert scene.elements["beam"].params.elevation == low - 0.3  # the underside stays as measured


def _loggia(floor=0.0, depth=2.5, soffit=2.4):
    """A house front along y 0 (rooms at y > 0) and a roofed place before it, open to three sides, tiles over the soffit."""
    front = np.column_stack([values.ravel() for values in np.meshgrid(np.arange(0, 6, 0.03), [-depth - 0.05], np.arange(soffit - 0.15, soffit + 0.25, 0.02))])
    over = np.vstack((_plate(0, -depth, 6, 0, soffit, 0.03), _plate(0, -depth, 6, 0, lambda x, y: soffit + 0.4 + 0.3 * (y + depth), 0.03), front))
    under = _plate(0, -depth, 6, 0, floor, 0.03)
    return covered_places(over, under[(under[:, 0] < 2) | (under[:, 0] > 4)], box(0, 0.2, 10, 6), box(-0.2, 0, 10.2, 0.2))  # a table hides a third


def test_a_covered_terrace_has_a_floor_a_soffit_and_a_band():
    (place,) = _loggia()
    assert (place["floor"], place["ceiling"]) == (pytest.approx(0.0, abs=0.02), pytest.approx(2.4, abs=0.03))
    assert Polygon(place["outline"]).symmetric_difference(box(0, -2.5, 6, 0)).area < 0.1 * 15
    assert Polygon(place["outline"]).bounds[3] == pytest.approx(0.0, abs=0.011)  # flush with the wall, no slit
    (band,) = place["bands"]
    assert band["z"] == pytest.approx((2.25, 2.65), abs=0.08) and all(y == pytest.approx(-2.5, abs=0.25) for _, y in band["axis"])


@pytest.mark.parametrize("case", [dict(depth=0.8), dict(floor=-2.0), dict(soffit=1.5)])
def test_eaves_a_balcony_and_a_low_roof_are_no_terrace(case):
    assert _loggia(**case) == []


def test_the_underside_of_a_flight_is_no_roof():
    plan = _room_plan(box(0, 0, 8, 4), 3.4)
    plan.stairs = [{"id": "ST1", "start": [1.0, 1.0], "direction_deg": 0.0, "riser_height_m": 0.17, "tread_depth_m": 0.29, "from_z": 0.0, "to_z": 3.5,
                    "footprint": [[1.0, 0.0], [7.0, 0.0], [7.0, 3.0], [1.0, 3.0]]}]
    points = _plate(0, 0, 8, 4, lambda x, y: np.where((x > 1.5) & (x < 6.5) & (y < 3.0), 0.586 * (x - 1.0) - 0.25, 3.4))
    apply_ceilings(plan, points, 3.6)
    assert not any(_planes(plan))
    plan.stairs = []
    apply_ceilings(plan, points, 3.6)
    assert any(_planes(plan))


@pytest.mark.parametrize("solid", [False, True])
def test_a_cupboard_under_the_slope_ends_at_the_roof(solid):
    from samcloud.bim.scene_builder import _furniture_ends_at_the_ceiling
    from samcloud.bim.core.model.elements import FurnitureElement, OpaqueParams

    def item(key, x0, x1):
        ring = [[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 1.0]]
        shape = {"solids": [{"type": "extrusion", "outline": ring, "z_bottom": 0.0, "z_top": 2.0}]} if solid else {}
        return FurnitureElement(id=key, name=key, tag=key, storey_id="s", params=OpaqueParams(footprint=ring, z_bottom=0.0, z_top=2.0, parts=None, **shape))

    scene = SimpleNamespace(elements={"low": item("low", 1.0, 2.0), "free": item("free", 3.0, 3.5)})
    roof = [(box(0, 0, 4, 4), (0.8, 0.0, 0.0))]  # 0.8 m high at x = 1, 2.4 m at x = 3
    assert _furniture_ends_at_the_ceiling(scene, roof) == 1
    mesh = scene.elements["low"].params.mesh
    assert all(z <= 0.8 * x + 0.01 for x, _, z in mesh["vertices"]) and scene.elements["low"].params.z_top == pytest.approx(1.6, abs=0.01)
    assert pytest.importorskip("trimesh").Trimesh(mesh["vertices"], mesh["faces"]).is_watertight
    assert getattr(scene.elements["free"].params, "mesh", None) is None
    assert _furniture_ends_at_the_ceiling(scene, []) == 0


def test_a_wall_cut_down_to_a_corner_stays_a_closed_body():
    from samcloud.bim.core.geometry.roof import without_regions

    geometry = compute_scene_geometry(build_scene(scene_tests.make_plan()))
    wall = max(geometry.walls.values(), key=lambda item: item.length)
    start, along = np.asarray(wall.axis_start) - np.asarray(geometry.origin), np.asarray(wall.direction)
    across = np.asarray((-along[1], along[0])) * wall.thickness
    block = lambda s0, s1, t0, t1: Polygon([tuple(start + along * s + across * t) for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))])
    cut = without_regions(wall, [block(0.5, 1.0, -0.6, 0.0), block(1.0, 1.5, 0.0, 0.6)], geometry.origin)  # what is left touches at one corner
    outlines = [face.outline for face in cut.top_faces]
    assert len(outlines) == 2 and outlines[0].distance(outlines[1]) > 1e-4


def test_a_sliver_thinner_than_the_grid_stops_no_export():
    from samcloud.bim.core.geometry import roof

    assert len(roof._triangles([[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]])) == 2
    sliver = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.0), (0.2, 0.0)]
    assert len(roof._triangles([sliver])) == 2


def test_openings_take_no_more_from_a_wall_than_stands_there():
    from samcloud.bim.core.geometry.openings import apply_openings
    from samcloud.bim.core.geometry.roof import TopFace, _with_top

    scene = build_scene(scene_tests.make_plan())
    wall = next(item for item in compute_scene_geometry(scene).walls.values() if item.opening_cuts and abs(item.direction[0]) > 0.99)
    x, y = wall.axis_start[0] - wall.origin[0], wall.axis_start[1] - wall.origin[1]
    side = wall.direction[0]

    def strip(low, high):
        ends = sorted((x + side * low, x + side * high))
        return Polygon(wall.footprint_relative_to(wall.origin)).intersection(box(ends[0], y - 9, ends[1], y + 9))

    # 1 m of the wall is left (from 1 to 2 m along it), 1 m high at one end and 2 m at the other
    base = wall.base_z
    short = _with_top(wall, [TopFace(strip(1, 2), (side, 0.0, base - side * x))])
    hole = SimpleNamespace(element_id="O", s_min=wall.s_start + 1.5, s_max=wall.s_start + 3.0, z_min=base + 0.5, z_max=base + 5.0)
    lower = SimpleNamespace(element_id="P", s_min=wall.s_start + 1.5, s_max=wall.s_start + 2.0, z_min=base, z_max=base + 1.0)
    cut = apply_openings(short, [hole])
    assert short.gross_side_area == pytest.approx(1.5, abs=0.01) and cut.net_side_area == pytest.approx(1.5 - 0.5 * 1.25, abs=0.01)
    both = apply_openings(short, [hole, lower])  # they overlap from 0.5 to 1 m above the base
    assert both.net_side_area == pytest.approx(0.625, abs=0.01) and both.net_volume == pytest.approx(0.625 * wall.thickness, abs=0.01)
    assert apply_openings(short, [SimpleNamespace(**{**vars(hole), "s_min": wall.s_start, "z_min": base})]).net_side_area == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("item, stays", [
    ({"footprint": [[1.0, 0.1], [2.0, 0.1], [2.0, 0.8], [1.0, 0.8]]}, False),  # on the lowest steps, nothing measured
    ({"footprint": [[2.6, 0.1], [3.6, 0.1], [3.6, 0.8], [2.6, 0.8]], "z_min": 5.0, "z_max": 6.6}, True),  # a cupboard under the high end
    ({"footprint": [[2.6, 0.1], [3.6, 0.1], [3.6, 0.8], [2.6, 0.8]], "z_min": 5.0, "z_max": 9.0}, False),  # reaches far through the flight
    ({"footprint": [[1.0, -0.6], [2.0, -0.6], [2.0, 0.2], [1.0, 0.2]]}, True),  # beside the stair
])
def test_no_furniture_stands_in_a_flight(item, stays):
    from samcloud.scan_cad.evidence import furniture_off_the_flights

    stair = {"footprint": [[1, 0], [4, 0], [4, 0.9], [1, 0.9]], "start": [1.0, 0.45], "direction_deg": 0.0, "riser_height_m": 0.18, "tread_depth_m": 0.25, "from_z": 5.0, "waist_m": 0.2}
    piece = SimpleNamespace(**{"z_min": None, "z_max": None, "default_height_m": 0.8, **item})
    plan = SimpleNamespace(units_per_metre=1.0, floor_z=5.0, stairs=[stair], furniture=[piece])
    assert furniture_off_the_flights(plan) == (0 if stays else 1) and bool(plan.furniture) is stays


def test_class_points_come_from_the_storey_cloud_of_a_scan_and_from_the_ply_of_a_photo_project(tmp_path):
    import laspy

    from samcloud.classification.custom import cloud_classes
    from samcloud.dxf.las_source import Frame
    from samcloud.engine.ply_io import write_classified_ply
    from samcloud.ortho.vector.upper_points import load_class_points

    codes = cloud_classes(None)["las_codes"]["indoor"]
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets, header.scales = (2_600_000.0, 1_200_000.0, 400.0), (0.001, 0.001, 0.001)
    header.add_extra_dim(laspy.ExtraBytesParams("instance_id", "uint32"))
    cloud = laspy.LasData(header)
    cloud.x, cloud.y = 2_600_000.0 + np.array([1.0, 1.001, 2.0, 3.0, 4.0]), np.full(5, 1_200_002.0)
    cloud.z = 400.0 + np.array([1.8, 1.8, 1.0, 1.0, 4.0])
    cloud.classification = np.array([codes[18], codes[18], codes[17], 100, codes[17]], dtype=np.uint8)  # two nearly the same, one wall, one of the next storey
    cloud.instance_id = np.array([7, 7, 8, 0, 9], dtype=np.uint32)
    cloud.write(tmp_path / "level_1.las")
    frame = Frame(origin=np.array([2_600_000.0, 1_200_000.0, 400.0]), scale_factor=1.0)
    points, classes, instances = load_class_points(tmp_path / "level_1.las", frame, 0.0, las_codes=codes, max_z=2.5)
    order = np.argsort(points[:, 0])
    assert classes[order].tolist() == [18, 17] and instances[order].tolist() == [7, 8]
    assert points[order] == pytest.approx(np.array([[1.0, 2.0, 1.8], [2.0, 2.0, 1.0]]), abs=0.005)
    assert not len(load_class_points(tmp_path / "level_1.las", frame, 0.0)[0])  # a photo project keeps reading the PLY only

    write_classified_ply(tmp_path / "classified.ply", np.array([[1.0, 0.0, 1.5], [2.0, 0.0, 1.5]], dtype=np.float32), np.zeros((2, 3), dtype=np.uint8), np.array([18, 3], dtype=np.uint8))
    assert load_class_points(tmp_path / "classified.ply", Frame(origin=np.zeros(3), scale_factor=1.0), 0.0)[1].tolist() == [18]


def test_parts_of_a_wall_with_one_height_are_one_part_without_splinters():
    from samcloud.bim.core.geometry.roof import TopFace, _joined

    def block(x0, x1, y0=0.0, y1=0.2):
        return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    flat, step = (0.0, 0.0, 2.5), (0.0, 0.0, 3.0)
    one = _joined([TopFace(block(0, 1), flat), TopFace(block(1, 1.00001), step), TopFace(block(1.00001, 4), flat)])
    assert len(one) == 1 and one[0].plane == flat and one[0].outline.area == pytest.approx(0.8, abs=1e-4) and len(one[0].outline.exterior.coords) == 5
    two = _joined([TopFace(block(0, 1), flat), TopFace(block(1, 4), step)])  # a real step stays
    assert sorted((face.plane[2], round(face.outline.area, 4)) for face in two) == [(2.5, 0.2), (3.0, 0.6)]
    slit = Polygon([(0, 0), (4, 0), (4, 0.2), (2.00001, 0.2), (2.00001, 0.1), (2.0, 0.1), (2.0, 0.2), (0, 0.2)], [[(1, 0.1), (1.00002, 0.1), (1.00002, 0.10002)]])
    (whole,) = _joined([TopFace(slit, flat)])
    assert len(whole.outline.exterior.coords) == 5 and not whole.outline.interiors
    shaft = Polygon(block(0, 4).exterior, [block(1, 1.1, 0.05, 0.15).exterior])
    assert len(_joined([TopFace(shaft, flat)])[0].outline.interiors) == 1  # a real hole stays


@pytest.mark.parametrize("turn", [0.0, 0.000271, 0.4, 1.9])
def test_openings_are_cut_from_a_wall_whose_top_changes(tmp_path, monkeypatch, turn):
    """The opening ends exactly at the sides of the wall: a mesh off by its rounding, or with a triangle that has no area, is not cut or is lost."""
    from samcloud.bim.core.geometry.roof import TopFace, _with_top
    from samcloud.bim.core.ifc import writer

    scene = build_scene(scene_tests.make_plan())
    geometry = compute_scene_geometry(scene)
    key = next(o.host_wall_id for o in geometry.openings.values())
    start = np.asarray(scene.elements[key].params.start)
    spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    params = scene.elements[key].params
    end = start + spin @ (np.asarray(params.end) - start)
    keep = {key} | {o.element_id for o in geometry.openings.values() if o.host_wall_id == key}
    for other in [k for k in scene.elements if k not in keep]:
        del scene.elements[other]
    params.end, params.thickness = (float(end[0]), float(end[1])), 0.1700435973899
    geometry = compute_scene_geometry(scene)
    wall = geometry.walls[key]
    corner, along = np.asarray(wall.axis_start) - np.asarray(geometry.origin), np.asarray(wall.direction)
    across, length = np.asarray((-along[1], along[0])), wall.length
    at = lambda s, t: tuple(corner + along * s + across * t * wall.thickness)
    part = lambda s0, s1, top: TopFace(Polygon([at(s0, -0.5), at(s1, -0.5), at(s1 + 0.0004, 0.5), at(s0 + 0.0004, 0.5)]), top)
    high, low = (0.0, 0.0, wall.top_z), (0.02 * along[0], 0.02 * along[1], wall.top_z - 0.1)
    cuts = [0.0, 0.3 * length, 0.3 * length + 1e-5, 0.55 * length, length - 0.0004]
    raised = _with_top(wall, [part(cuts[0], cuts[1], high), part(cuts[1], cuts[2], low), part(cuts[2], cuts[3], high), part(cuts[3], cuts[4], low)])
    assert len(raised.top_faces) == 2
    geometry.walls[key] = raised
    monkeypatch.setattr(writer, "compute_scene_geometry", lambda _scene, *args, **kwargs: geometry)
    write_ifc(scene, tmp_path / "wall.ifc")
    model = ifcopenshell.open(str(tmp_path / "wall.ifc"))
    (body,) = model.by_type("IfcWall")
    assert body.HasOpenings
    (mesh,) = model.by_type("IfcTriangulatedFaceSet")
    assert max(abs(abs(y) - wall.thickness / 2) for _x, y, _z in mesh.Coordinates.CoordList) < 1e-9

    def solid(cut):
        settings = ifcopenshell.geom.settings()
        settings.set("disable-opening-subtractions", not cut)
        shape = ifcopenshell.geom.create_shape(settings, body).geometry
        corners = np.array(shape.verts).reshape(-1, 3)[np.array(shape.faces, dtype=int).reshape(-1, 3)]
        return abs(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6)

    holes = sum(o.width * o.height for o in geometry.openings.values()) * wall.thickness
    assert solid(False) == pytest.approx(raised.gross_volume, rel=2e-3)
    assert solid(True) == pytest.approx(raised.gross_volume - holes, rel=5e-3)
