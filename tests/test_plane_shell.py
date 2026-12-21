# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Room-level plane shell (samcloud.bim.plane_shell) on synthetic rooms.

Two rooms (4.0 x 3.0 m | 2.865 x 3.0 m) with 0.30 m exterior walls and an interior wall whose faces measure 0.135 m apart.
Floor 0.00 m and ceiling 2.50 m above the level floor; the plan (as the structure analysis measured it) is a little off:
floor +0.012 m, ceiling 2.47 m.  Points carry 6 mm noise, everything is shifted by a few millimetres off the grid, and
furniture / window points sit in the evidence bands (they must be ignored).  Nothing here comes from a real project.
"""

from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from samcloud.assistant.quality import indoor as Q
from samcloud.bim import plane_shell as PS
from samcloud.bim.core.geometry import compute_scene_geometry
from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.invariants import plan_violations
from samcloud.bim.plan_model import BuildingPlan, PlanOpening, PlanRoom, PlanWall, save_plan_model
from samcloud.bim.scene_builder import build_scene
from samcloud.ortho.vector.structure import LevelPoints
from shapely.geometry import Polygon, box

from samcloud.bim.photo_fit import PlanInputs
from samcloud.bim.plan_model import build_plan_model
from samcloud.dxf.las_source import Frame
from samcloud.dxf.levels import Level
from samcloud.ortho.vector.indoor import Opening

OX, OY = 0.013, 0.021
UPM = 1.0
LEVEL_FLOOR = 0.37  # local units
TRUE_CEILING = 2.50
PLAN_CEILING = 2.47
PLAN_FLOOR = 0.012
NOISE = 0.006
DENSITY = 900.0  # points per m2 (production clouds: 1-3 cm spacing)
INNER_LEFT, INNER_RIGHT = 4.0, 4.135  # measured faces of the interior wall (0.12 m wall measured as 0.135 m)
ROOM_A = (0.0, 0.0, INNER_LEFT, 3.0)
ROOM_B = (INNER_RIGHT, 0.0, 7.0, 3.0)
FURNITURE, WINDOW = 1, 104


def P(x: float, y: float) -> list[float]:
    return [round((x + OX) * UPM, 6), round((y + OY) * UPM, 6)]


def settings(**changes) -> PS.PlaneShellSettings:
    return PS.settings_from_mapping({"enabled": True, **changes})


def standards() -> dict:
    return PS.wall_standards()


def make_plan(north_offset: float = 0.0) -> BuildingPlan:
    """The plan as the clean plan + structure analysis built it (heights a little off)."""
    mid = (INNER_LEFT + INNER_RIGHT) / 2.0
    north = 3.15 + north_offset

    def wall(wall_id: str, a: tuple[float, float], b: tuple[float, float], thickness: float, kind: str) -> PlanWall:
        return PlanWall(id=wall_id, centreline=[P(*a), P(*b)], thickness_m=thickness, kind=kind, evidence="face",
                        height_m=PLAN_CEILING, height_source="room_ceiling")

    walls = [
        wall("W001", (-0.15, -0.15), (7.15, -0.15), 0.30, "exterior"),
        wall("W002", (7.15, -0.15), (7.15, north), 0.30, "exterior"),
        wall("W003", (7.15, north), (-0.15, north), 0.30, "exterior"),
        wall("W004", (-0.15, north), (-0.15, -0.15), 0.30, "exterior"),
        wall("W005", (mid, 0.0), (mid, 3.0), INNER_RIGHT - INNER_LEFT, "interior"),
    ]
    top = 3.0 + north_offset

    def room(room_id: str, name: str, box: tuple[float, float, float, float]) -> PlanRoom:
        x0, y0, x1, _ = box
        ring = [P(x0, y0), P(x1, y0), P(x1, top), P(x0, top)]
        return PlanRoom(room_id, name, {"exterior": ring, "holes": []}, (x1 - x0) * (top - y0), P((x0 + x1) / 2, top / 2),
                        floor_z=(LEVEL_FLOOR + PLAN_FLOOR) * UPM, ceiling_z=(LEVEL_FLOOR + PLAN_CEILING) * UPM,
                        ceiling_source="points", floor_source="points")

    openings = [
        PlanOpening("O001", "door", P(mid, 1.52), 0.9, math.pi / 2.0, INNER_RIGHT - INNER_LEFT, host_wall_id="W005", head_m=2.05),
        PlanOpening("O002", "window", P(2.03, -0.15), 1.2, 0.0, 0.30, host_wall_id="W001", sill_m=0.9, head_m=2.1),
    ]
    return BuildingPlan(
        project_name="plane_shell_synthetic", level_id="level_1", level_name="EG", units_per_metre=UPM,
        frame={"origin": [0.0, 0.0, 0.0], "scale_factor": 1.0, "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        floor_z=LEVEL_FLOOR * UPM, ceiling_z=(LEVEL_FLOOR + 2.52) * UPM, walls=walls,
        rooms=[room("R001", "Wohnen", ROOM_A), room("R002", "Zimmer", ROOM_B)], openings=openings,
        source={"result_fingerprint": "synthetic"},
    )


def _shared_piece(face, face_b, thickness, kind):
    return {"face": [[a + OX, b + OY] for a, b in face], "face_b": [[a + OX, b + OY] for a, b in face_b], "thickness": thickness,
            "kind": kind, "evidence": "face", "solid_normal": [0.0, 0.0]}


def make_inputs(north_offset: float = 0.0) -> PlanInputs:
    """The SHARED plan of the clean plan (DXF layers, pieces, rooms, wall body) for the same two rooms, metric local units."""
    yn = 3.0 + north_offset
    t_int = INNER_RIGHT - INNER_LEFT
    win_l, win_r = 1.4, 2.6
    pieces = [
        _shared_piece([(-0.30, 0.0), (win_l, 0.0)], [(-0.30, -0.30), (win_l, -0.30)], 0.30, "exterior"),
        _shared_piece([(win_r, 0.0), (7.30, 0.0)], [(win_r, -0.30), (7.30, -0.30)], 0.30, "exterior"),
        _shared_piece([(-0.30, yn), (7.30, yn)], [(-0.30, yn + 0.30), (7.30, yn + 0.30)], 0.30, "exterior"),
        _shared_piece([(0.0, -0.30), (0.0, yn + 0.30)], [(-0.30, -0.30), (-0.30, yn + 0.30)], 0.30, "exterior"),
        _shared_piece([(7.0, -0.30), (7.0, yn + 0.30)], [(7.30, -0.30), (7.30, yn + 0.30)], 0.30, "exterior"),
        _shared_piece([(INNER_LEFT, 0.0), (INNER_LEFT, yn)], [(INNER_RIGHT, 0.0), (INNER_RIGHT, yn)], t_int, "interior"),
    ]
    room_a = box(0.0 + OX, 0.0 + OY, INNER_LEFT + OX, yn + OY)
    room_b = box(INNER_RIGHT + OX, 0.0 + OY, 7.0 + OX, yn + OY)
    body = box(-0.30 + OX, -0.30 + OY, 7.30 + OX, yn + 0.30 + OY).difference(room_a).difference(room_b)
    body = body.difference(box(win_l + OX, -0.30 + OY, win_r + OX, 0.0 + OY))
    assert isinstance(body, Polygon) and body.is_valid
    centre = (0.5 * (win_l + win_r) + OX, -0.15 + OY)
    window = Opening("WINDOW", centre, win_r - win_l, 0.0, 0.30, sill_m=0.93, head_m=2.11, height_source="refined")
    layers = {
        "A-WALL": [{"type": "polyline", "points": [list(q) for q in body.exterior.coords[:-1]], "closed": True,
                    "holes": [[list(q) for q in ring.coords[:-1]] for ring in body.interiors]}],
        "A-AREA": [{"type": "polyline", "points": [list(q) for q in room.exterior.coords[:-1]], "closed": True, "holes": []}
                   for room in (room_a, room_b)],
        "A-ANNO": [],
    }
    return PlanInputs(layers, [window], [room_a, room_b], pieces, [body], [], UPM, LEVEL_FLOOR, LEVEL_FLOOR + 2.52)


def _level() -> Level:
    return Level("level_1", "1", LEVEL_FLOOR, LEVEL_FLOOR + 2.52, 0, 1.0, False)


def model_of(inputs: PlanInputs) -> BuildingPlan:
    """plan_model.json of the shared plan (what the IFC is built from)."""
    return build_plan_model(
        project_name="plane_shell_synthetic", level=_level(), frame=Frame(np.zeros(3)), units_per_metre=UPM, layers=inputs.layers,
        openings=list(inputs.openings), rooms=[(polygon, "Zimmer") for polygon in inputs.rooms], wall_pieces=inputs.wall_pieces,
        wall_bodies=list(inputs.wall_bodies),
    )


def run_of(report: dict, piece: str) -> dict:
    return next(entry for entry in report.values() if piece in (entry.get("pieces") or []))


def ifc_faces(scene, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(left face start, right face start, thickness) of one IFC wall (metres)."""
    wall = next(e for e in scene.elements.values() if e.kind.value == "wall" and e.name == name)
    start, end = np.asarray(wall.params.start), np.asarray(wall.params.end)
    direction = (end - start) / np.linalg.norm(end - start)
    normal = np.array([-direction[1], direction[0]])
    half = wall.params.thickness / 2.0
    return start + normal * half, start - normal * half, float(wall.params.thickness)


def _area_points(rng, box, z, code, density=DENSITY):
    x0, y0, x1, y1 = box
    n = int((x1 - x0) * (y1 - y0) * density)
    xy = np.column_stack((rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)))
    return np.column_stack((xy, np.full(n, z) + rng.normal(0.0, NOISE, n))), np.full(n, code)


def _wall_points(rng, a, b, z0, z1, code=100, density=DENSITY, skip=None):
    """Points on the vertical face from ``a`` to ``b`` (plan metres), heights z0..z1; ``skip(z)`` removes points."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm(b - a))
    n = int(length * (z1 - z0) * density)
    t = rng.uniform(0.0, 1.0, n)
    z = rng.uniform(z0, z1, n)
    normal = np.array([-(b - a)[1], (b - a)[0]]) / length
    xy = a + np.outer(t, b - a) + np.outer(rng.normal(0.0, NOISE, n), normal)
    pts = np.column_stack((xy, z))
    if skip is not None:
        pts = pts[~skip(pts)]
    return pts, np.full(len(pts), code)


def make_points(seed: int = 7, *, hide_north: bool = False) -> LevelPoints:
    rng = np.random.default_rng(seed)
    parts = []
    for box in (ROOM_A, ROOM_B):
        parts.append(_area_points(rng, box, 0.0, 102))
        parts.append(_area_points(rng, box, TRUE_CEILING, 101))
    faces = [((0.0, 0.0), (INNER_LEFT, 0.0)), ((INNER_RIGHT, 0.0), (7.0, 0.0)), ((7.0, 0.0), (7.0, 3.0)),
             ((0.0, 3.0), (0.0, 0.0)), ((INNER_LEFT, 0.0), (INNER_LEFT, 3.0)), ((INNER_RIGHT, 3.0), (INNER_RIGHT, 0.0))]
    north = [((7.0, 3.0), (INNER_RIGHT, 3.0)), ((INNER_LEFT, 3.0), (0.0, 3.0))]
    for a, b in faces:
        parts.append(_wall_points(rng, a, b, 0.0, TRUE_CEILING))
    for a, b in north:
        if hide_north:  # wardrobes along the whole north wall: nothing in 0.3-2.0 m, a sparse strip above
            parts.append(_wall_points(rng, a, b, 2.0, TRUE_CEILING, density=6.0))
        else:
            parts.append(_wall_points(rng, a, b, 0.0, TRUE_CEILING))
    if hide_north:
        for x0, x1 in ((0.2, 3.8), (4.3, 6.8)):
            parts.append(_area_points(rng, (x0, 2.40, x1, 2.98), 2.0, FURNITURE, 600.0))  # wardrobe tops
            parts.append(_wall_points(rng, (x0, 2.40), (x1, 2.40), 0.0, 2.0, FURNITURE, 600.0))  # wardrobe fronts
    # clutter in the evidence bands: a table, a sofa against the interior wall, a window (glass slightly outside the face)
    parts.append(_area_points(rng, (1.0, 1.0, 2.0, 1.8), 0.74, FURNITURE))
    parts.append(_wall_points(rng, (INNER_LEFT - 0.05, 0.4), (INNER_LEFT - 0.05, 1.2), 0.0, 0.85, FURNITURE))
    parts.append(_wall_points(rng, (1.4, -0.04), (2.6, -0.04), 0.9, 2.1, WINDOW))
    xyz = np.vstack([item[0] for item in parts]) + np.array([OX, OY, 0.0])
    codes = np.concatenate([item[1] for item in parts]).astype(np.uint16)
    return LevelPoints(xyz=xyz, codes=codes, storey_height_m=2.52)


def make_lines(seed: int = 11, *, floor_z: float = 0.0, ceiling_z: float = TRUE_CEILING, with_kind: bool = True):
    """wall_floor + wall_ceiling lines along every room face (metric, z above the level floor)."""
    rng = np.random.default_rng(seed)
    faces = [((0.05, 0.0), (3.95, 0.0)), ((4.2, 0.0), (6.95, 0.0)), ((7.0, 0.05), (7.0, 2.95)), ((0.0, 2.95), (0.0, 0.05)),
             ((INNER_LEFT, 0.05), (INNER_LEFT, 1.0)), ((INNER_LEFT, 2.0), (INNER_LEFT, 2.95)),
             ((INNER_RIGHT, 2.95), (INNER_RIGHT, 2.0)), ((INNER_RIGHT, 1.0), (INNER_RIGHT, 0.05)),
             ((6.95, 3.0), (4.2, 3.0)), ((3.95, 3.0), (0.05, 3.0))]
    ends, kinds, a_cls, b_cls = [], [], [], []
    for a, b in faces:
        for z, kind, other in ((floor_z, PS.KIND_WALL_FLOOR, PS.FLOOR), (ceiling_z, PS.KIND_WALL_CEILING, PS.CEILING)):
            jitter = rng.normal(0.0, 0.003, 4)
            ends.append([[a[0] + OX + jitter[0], a[1] + OY + jitter[1], z + jitter[2]],
                         [b[0] + OX - jitter[1], b[1] + OY + jitter[0], z + jitter[3]]])
            kinds.append(kind)
            a_cls.append(PS.WALL)
            b_cls.append(other)
    ends = np.asarray(ends)
    n = len(ends)
    if with_kind:
        return PS.junction_lines(ends, settings(), kind=np.asarray(kinds), kind_share=np.full(n, 0.9), n_views=np.full(n, 8))
    # old lines3d file: no kind column -> the class pair (LAS codes) decides
    return PS.junction_lines(ends, settings(), class_a=np.asarray(a_cls), class_b=np.asarray(b_cls), n_views=np.full(n, 8))


def solve(plan, points, lines, **changes):
    return PS.solve_plane_shell(plan, points, lines, settings(**changes), standards=standards())


# ---------------------------------------------------------------------------------------------------------------- 1


def test_heights_flat_ceiling_2_50():
    plan = make_plan()
    block = solve(plan, make_points(), make_lines())
    for room_id in ("R001", "R002"):
        room = block["rooms"][room_id]
        assert room["status"] == "applied", room
        assert room["ceiling_m"] == pytest.approx(2.50, abs=0.01)
        assert room["floor_m"] == pytest.approx(0.00, abs=0.01)
        assert room["ceiling_plane"] is None  # flat room: no slope
    report = PS.apply_plane_shell(plan, block)
    assert sorted(report["rooms"]) == ["R001", "R002"]
    room = plan.rooms[0]
    assert (room.ceiling_z - plan.floor_z) / UPM == pytest.approx(2.50, abs=0.01)
    assert room.ceiling_source == PS.SOURCE and room.floor_source == PS.SOURCE
    assert all(w.height_m == pytest.approx(block["rooms"]["R001"]["ceiling_m"], abs=0.011) for w in plan.walls)


def test_thickness_snapped_on_the_shared_plan_dxf_equals_ifc():
    inputs = make_inputs()
    pristine = copy.deepcopy(inputs.wall_pieces)
    moved, report = PS.shell_wall_moves(inputs, make_points(), make_lines(), settings(), standards=standards())
    assert inputs.wall_pieces == pristine  # inputs never mutated
    wall = run_of(report, "W006")
    assert wall["measured_thickness_m"] == pytest.approx(0.135, abs=0.006)
    configured = standards()
    expected = PS.nearest_standard(wall["measured_thickness_m"], configured["interior_m"], configured["tolerance_m"])
    assert expected in (0.12, 0.125)
    assert wall["thickness_m"] == pytest.approx(expected) and wall["standard"] is True and wall["status"] == "applied"
    for piece in ("W001", "W004", "W005"):  # exterior walls: one measured face each, already in place
        assert run_of(report, piece)["status"] == "unchanged", run_of(report, piece)
    assert moved is not inputs
    # (a) DXF wall geometry (shared pieces) == IFC wall geometry, within 1 mm
    piece = moved.wall_pieces[5]
    dxf_a, dxf_b = float(np.asarray(piece["face"])[0, 0]), float(np.asarray(piece["face_b"])[0, 0])
    assert abs(dxf_b - dxf_a) == pytest.approx(expected, abs=1e-6)
    scene = build_scene(model_of(moved))
    left, right, thickness = ifc_faces(scene, "W006")
    assert thickness == pytest.approx(expected, abs=1e-6)
    assert sorted([left[0], right[0]]) == pytest.approx(sorted([dxf_a, dxf_b]), abs=1e-3)
    # (b) the room outlines follow the moved faces (no gap to the floor slab, IFC spaces = DXF rooms)
    assert moved.rooms[0].bounds[2] == pytest.approx(min(dxf_a, dxf_b), abs=1e-6)
    assert moved.rooms[1].bounds[0] == pytest.approx(max(dxf_a, dxf_b), abs=1e-6)
    ring = moved.layers["A-WALL"][0]
    body = Polygon(ring["points"], ring["holes"])
    assert body.intersection(moved.rooms[0]).area < 1e-6 and body.intersection(moved.rooms[1]).area < 1e-6
    footprint = box(-0.30 + OX, -0.30 + OY, 7.30 + OX, 3.30 + OY)
    covered = body.union(moved.rooms[0]).union(moved.rooms[1])
    assert footprint.difference(covered).area < 0.4  # only the window gap
    # the IFC walls of the shared plan model have the faces of the DXF pieces
    model = model_of(moved)
    for plan_wall in model.walls:
        assert plan_wall.thickness_m == pytest.approx(float(moved.wall_pieces[int(plan_wall.id[1:]) - 1]["thickness"]))


def test_slope_only_when_strongly_supported():
    plan = make_plan()
    points = make_points()
    xyz = points.xyz.copy()
    ceiling = points.codes == 101
    # a clearly sloped ceiling in room A (rise 0.20 m over 4 m), noise as before
    in_a = ceiling & (xyz[:, 0] < INNER_LEFT + OX)
    xyz[in_a, 2] = TRUE_CEILING - 0.10 + 0.05 * (xyz[in_a, 0] - OX)
    block = solve(plan, LevelPoints(xyz, points.codes, points.storey_height_m), None)
    sloped = block["rooms"]["R001"]
    assert sloped["status"] == "applied" and sloped["ceiling_plane"] is not None
    assert sloped["ceiling_plane"][0] == pytest.approx(0.05, abs=0.005)
    assert block["rooms"]["R002"]["ceiling_plane"] is None  # flat room stays flat


# ---------------------------------------------------------------------------------------------------------------- 2


def test_hidden_wall_recovered_from_junction_lines():
    inputs = make_inputs(north_offset=0.05)  # the plan put the north wall 5 cm too far out (its points were hidden)
    moved, report = PS.shell_wall_moves(inputs, make_points(hide_north=True), make_lines(), settings(), standards=standards())
    wall = run_of(report, "W003")
    side = "left" if wall["evidence"]["left"]["line_m"] > 0 else "right"
    assert wall["evidence"][side]["points"] == 0  # no usable wall points behind the wardrobes
    assert wall["evidence"][side]["line_m"] > 5.0
    assert wall["status"] == "applied" and wall["thickness_m"] == pytest.approx(0.30)
    # the shared plan: the north face, the room outlines and the IFC wall all lie on the measured face (truth 3.00)
    face_y = float(np.asarray(moved.wall_pieces[2]["face"])[0, 1])
    assert face_y == pytest.approx(3.0 + OY, abs=0.02)
    assert float(np.asarray(moved.wall_pieces[2]["face_b"])[0, 1]) - face_y == pytest.approx(0.30, abs=1e-6)
    assert moved.rooms[0].bounds[3] == pytest.approx(face_y, abs=1e-6)
    assert moved.rooms[1].bounds[3] == pytest.approx(face_y, abs=1e-6)
    left, right, _ = ifc_faces(build_scene(model_of(moved)), "W003")
    assert min(left[1], right[1]) == pytest.approx(face_y, abs=1e-3)


# ---------------------------------------------------------------------------------------------------------------- 3


def test_inconsistent_evidence_leaves_room_unchanged():
    plan = make_plan()
    before = copy.deepcopy(plan.to_dict())
    block = solve(plan, make_points(), make_lines(floor_z=0.12))  # junction lines 12 cm above the floor points
    for room_id in ("R001", "R002"):
        assert block["rooms"][room_id]["status"] == "rejected"
        assert any("disagree" in reason for reason in block["rooms"][room_id]["reasons"])
    PS.apply_plane_shell(plan, block)
    after = plan.to_dict()
    assert after.pop("plane_shell")["rooms"]["R001"]["status"] == "rejected"
    for key in ("rooms", "floor_z", "ceiling_z"):
        assert after[key] == before[key]
    assert [w["height_m"] for w in after["walls"]] == [w["height_m"] for w in before["walls"]]


def test_height_change_is_bounded():
    plan = make_plan()
    points = make_points()
    xyz = points.xyz.copy()
    xyz[points.codes == 101, 2] += 0.12  # ceiling 2.62: 0.15 m from the plan, with moderate evidence
    block = solve(plan, LevelPoints(xyz, points.codes, points.storey_height_m), None)  # points only: never "high evidence"
    room = block["rooms"]["R001"]
    assert room.get("ceiling_m") is None
    assert any("beyond the bound" in reason for reason in room["reasons"])


# ---------------------------------------------------------------------------------------------------------------- 4


def _ifc_bytes(plan: BuildingPlan, path: Path) -> bytes:
    stamp = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    path.mkdir()
    target = path / "level.ifc"  # same file name: the IFC header carries it
    write_ifc(build_scene(plan), target, timestamp=stamp)
    return target.read_bytes()


def test_switch_off_is_byte_identical(tmp_path, monkeypatch):
    from samcloud.ortho import plan as ortho_plan

    monkeypatch.setenv(PS.ENV_SWITCH, "0")
    assert PS.load_plane_shell_settings().enabled is False
    assert PS.plane_shell_fingerprint(tmp_path) is None
    reference = make_plan()
    plan = make_plan()
    ortho_plan._plane_shell_plan(tmp_path, plan, make_points(), None, None)
    assert plan.plane_shell is None
    shared = make_inputs()
    pristine = copy.deepcopy(shared)
    assert ortho_plan._plane_shell_walls(tmp_path, _level(), Frame(np.zeros(3)), UPM, UPM, shared.layers, shared.openings, shared.rooms,
                                         shared.wall_pieces, shared.wall_bodies, [], None, None) is None
    assert shared.layers == pristine.layers and shared.wall_pieces == pristine.wall_pieces
    assert [room.wkt for room in shared.rooms] == [room.wkt for room in pristine.rooms]
    save_plan_model(model_of(shared), tmp_path / "shared_a")
    save_plan_model(model_of(pristine), tmp_path / "shared_b")
    assert (tmp_path / "shared_a" / "plan_model.json").read_bytes() == (tmp_path / "shared_b" / "plan_model.json").read_bytes()
    save_plan_model(reference, tmp_path / "a")
    save_plan_model(plan, tmp_path / "b")
    assert (tmp_path / "a" / "plan_model.json").read_bytes() == (tmp_path / "b" / "plan_model.json").read_bytes()
    assert "plane_shell" not in json.loads((tmp_path / "b" / "plan_model.json").read_text(encoding="utf-8"))
    assert build_scene(plan).to_json() == build_scene(reference).to_json()
    assert _ifc_bytes(plan, tmp_path / "ifc_b") == _ifc_bytes(reference, tmp_path / "ifc_a")
    # an old plan_model.json (no block) round-trips unchanged
    data = reference.to_dict()
    assert BuildingPlan.from_dict(json.loads(json.dumps(data))).to_dict() == data
    # the env switch turns it on (and only then the fingerprint changes)
    monkeypatch.setenv(PS.ENV_SWITCH, "1")
    assert PS.load_plane_shell_settings().enabled is True
    assert PS.plane_shell_fingerprint(tmp_path) is not None
    ortho_plan._plane_shell_plan(tmp_path, plan, make_points(), None, None)
    assert plan.plane_shell is not None and plan.source["plane_shell"]["rooms_applied"] == 2
    saved = save_plan_model(plan, tmp_path / "c")
    loaded = BuildingPlan.from_dict(json.loads(saved.read_text(encoding="utf-8")))
    assert loaded.plane_shell == json.loads(json.dumps(plan.plane_shell))


def test_overlay_section_is_honoured(tmp_path, monkeypatch):
    overlay = tmp_path / "overlay.yml"
    overlay.write_text("plane_shell:\n  enabled: true\n  heights:\n    max_change_m: 0.05\n", encoding="utf-8")
    monkeypatch.delenv(PS.ENV_SWITCH, raising=False)
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    chosen = PS.load_plane_shell_settings()
    assert chosen.enabled is True and chosen.max_change_m == pytest.approx(0.05)


# ---------------------------------------------------------------------------------------------------------------- 5


def test_plan_and_ifc_heights_consistent_and_closed():
    plan = make_plan()
    baseline = make_plan()
    block = solve(plan, make_points(), make_lines())
    PS.apply_plane_shell(plan, block)
    assert plan_violations(plan) == []
    scene = build_scene(plan)
    geometry = compute_scene_geometry(scene)
    rooms = {room.id: room for room in plan.rooms}
    spaces = [e for e in scene.elements.values() if e.kind.value == "space"]
    assert spaces
    for space in spaces:
        room = rooms[str(space.properties["PlanRoomId"].value)]
        expected = (room.ceiling_z - room.floor_z) / UPM
        assert geometry.spaces[space.id].height == pytest.approx(expected, abs=1e-4)
        assert geometry.spaces[space.id].floor_z == pytest.approx(room.floor_z / UPM, abs=1e-6)
    # walls end at the ceiling underside (no slot), ceilings never inside a wall
    report = scene.derived["samcloud_build"]
    assert report["ceiling_wall_overlap_max_m2"] <= 1e-4
    storey = next(iter(scene.storeys.values()))
    ceilings = [e for e in scene.elements.values() if e.kind.value == "ceiling"]
    elevations = sorted({round(c.params.elevation, 4) for c in ceilings})
    for wall in (e for e in scene.elements.values() if e.kind.value == "wall"):
        top = storey.elevation + wall.params.height
        assert min(abs(top - z) for z in elevations) <= 1e-3
    # the existing indoor checks: closed ceiling and walls up to the ceiling, not worse than without the shell
    for check in (Q.check_ceiling_closed, Q.check_walls_to_ceiling):
        shell, base = check(Q.IndoorContext(plan=plan)), check(Q.IndoorContext(plan=baseline))
        assert shell.passed, shell.details
        assert shell.score >= base.score - 1e-9


# ---------------------------------------------------------------------------------------------------------------- 6


def test_missing_optional_inputs_fall_back(tmp_path):
    plan = make_plan()
    # old lines3d without `kind`: the class pair decides
    old_lines = make_lines(with_kind=False)
    assert old_lines.source["from_classes"] == len(old_lines.endpoints) > 0
    with_old = solve(plan, make_points(), old_lines)
    assert with_old["rooms"]["R001"]["ceiling_m"] == pytest.approx(2.50, abs=0.01)
    # no lines at all, no normals: points only
    points_only = solve(plan, make_points(), None)
    assert points_only["rooms"]["R002"]["ceiling_m"] == pytest.approx(2.50, abs=0.01)
    assert points_only["inputs"]["normals"] is False
    # old file without kind AND without class columns: nothing usable, still works
    bare = PS.junction_lines(old_lines.endpoints, settings())
    assert len(bare.endpoints) == 0
    assert solve(plan, make_points(), bare)["rooms"]["R001"]["status"] == "applied"
    # normals of the wrong length are ignored, matching normals are used
    points = make_points()
    assert solve(plan, points, None, )["rooms"]["R001"]["ceiling_m"] == pytest.approx(
        PS.solve_plane_shell(plan, points, None, settings(), standards=standards(), normals=np.zeros((3, 3)))["rooms"]["R001"]["ceiling_m"])
    normals = np.where((points.codes == 100)[:, None], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    with_normals = PS.solve_plane_shell(plan, points, None, settings(), standards=standards(), normals=normals)
    assert with_normals["inputs"]["normals"] is True
    assert with_normals["rooms"]["R001"]["ceiling_m"] == pytest.approx(2.50, abs=0.01)
    # project hook without lines3d / depth normals / depth evidence / points
    assert PS.project_lines(tmp_path, None, UPM, LEVEL_FLOOR, settings()) is None
    summary = PS.shell_for_project(tmp_path, plan, None, None, settings=settings())
    assert summary is not None and summary["rooms_applied"] == 0
    assert plan.plane_shell["inputs"]["per_view_normals"] == "absent"
    assert plan.rooms[0].ceiling_z == pytest.approx((LEVEL_FLOOR + PLAN_CEILING) * UPM)


def test_free_space_rejects_a_plane():
    plan = make_plan()

    def everything_seen_empty(_polygon, _z0, _z1):
        return 1.0

    block = PS.solve_plane_shell(plan, make_points(), make_lines(), settings(), standards=standards(), free_share=everything_seen_empty)
    room = block["rooms"]["R001"]
    assert room["status"] in ("unchanged", "no_evidence")
    assert any("free space" in reason for reason in room["reasons"])
    moved, report = PS.shell_wall_moves(make_inputs(), make_points(), make_lines(), settings(), standards=standards(),
                                        free_share=everything_seen_empty)
    assert run_of(report, "W006")["status"] == "rejected" and moved.wall_pieces == make_inputs().wall_pieces


def test_non_structural_points_never_move_a_face_floor_or_ceiling():
    """Furniture / door / window / kitchen points right in front of the walls, on the floor and under the ceiling."""
    assert PS.EVIDENCE_CLASSES == {"wall": (PS.WALL,), "ceiling": (PS.CEILING,), "floor": (PS.FLOOR,)}
    base = make_points()
    rng = np.random.default_rng(23)
    clutter = [
        _wall_points(rng, (INNER_LEFT - 0.03, 0.1), (INNER_LEFT - 0.03, 2.9), 0.0, 2.4, FURNITURE, 1500.0),  # wardrobe 3 cm off the face
        _wall_points(rng, (INNER_RIGHT + 0.025, 2.9), (INNER_RIGHT + 0.025, 0.1), 0.0, 2.1, 103, 1500.0),  # door leaf on the other face
        _wall_points(rng, (0.3, 0.04), (3.7, 0.04), 0.0, 2.4, WINDOW, 1500.0),  # glass / mirror in front of the south wall
        _area_points(rng, (0.2, 0.2, 3.8, 2.8), 0.035, FURNITURE, 1500.0),  # rug / low furniture on the floor
        _area_points(rng, (4.3, 0.2, 6.8, 2.8), 0.02, 118, 1500.0),  # kitchen class on the floor
        _area_points(rng, (0.2, 0.2, 3.8, 2.8), TRUE_CEILING - 0.03, 104, 1500.0),  # window class under the ceiling
    ]
    xyz = np.vstack([base.xyz] + [item[0] + np.array([OX, OY, 0.0]) for item in clutter])
    codes = np.concatenate([base.codes] + [item[1].astype(np.uint16) for item in clutter])
    cluttered = LevelPoints(xyz, codes, base.storey_height_m)
    assert len(cluttered.xyz) > len(base.xyz) + 20000
    plan = make_plan()
    clean_block, dirty_block = solve(plan, base, make_lines()), solve(plan, cluttered, make_lines())
    for room_id in ("R001", "R002"):
        for key in ("status", "floor_m", "ceiling_m", "ceiling_plane", "evidence"):
            assert dirty_block["rooms"][room_id][key] == clean_block["rooms"][room_id][key], (room_id, key)
    _moved, clean_walls = PS.shell_wall_moves(make_inputs(), base, make_lines(), settings(), standards=standards())
    moved, dirty_walls = PS.shell_wall_moves(make_inputs(), cluttered, make_lines(), settings(), standards=standards())
    for key, entry in clean_walls.items():
        for field in ("status", "face_left_m", "face_right_m", "thickness_m", "measured_left_m", "measured_right_m", "evidence"):
            assert dirty_walls[key].get(field) == entry.get(field), (key, field)
    assert moved.wall_pieces == _moved.wall_pieces
