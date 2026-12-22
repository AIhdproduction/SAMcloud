# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor CAD fixes (2026-11-28): wardrobe fronts, wall piers between windows, wall ends continued to the next wall, half-height
walls only with the ceiling seen above them, weak doors / open leaves, doorways are no niches, closed storey ceilings."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from samcloud.bim.core.geometry import compute_scene_geometry
from samcloud.bim.openings3d.classify import classify_features, drop_leaf_shadows
from samcloud.bim.openings3d.config import load_openings_config
from samcloud.bim.openings3d.frames import FrameFeatures
from samcloud.bim.openings3d.model import RefinedOpening
from samcloud.bim.plan_model import BuildingPlan, PlanOpening, PlanRoom, PlanWall
from samcloud.bim.scene_builder import build_scene
from samcloud.ortho.vector import double_walls as dw
from samcloud.ortho.vector.raster_grid import RasterGrid
from samcloud.ortho.vector.structure.common import CEILING, WALL, LevelPoints, StructureSettings
from samcloud.ortho.vector.structure.levels import wall_heights
from samcloud.ortho.vector.wardrobe_fronts import WardrobeFrontSettings, add_wardrobe_fronts

RNG = np.random.default_rng(7)


def _grid(x0: float = -2.0, y0: float = -2.0, x1: float = 6.0, y1: float = 4.0, pixel: float = 0.02) -> RasterGrid:
    return RasterGrid(min_x=x0, max_y=y1, pixel_size=pixel, width=int(round((x1 - x0) / pixel)), height=int(round((y1 - y0) / pixel)))


# --------------------------------------------------------------------------------------------------------------------------
# wardrobe fronts
# --------------------------------------------------------------------------------------------------------------------------

def _wall_piece() -> dict:
    # wall body below y = 0 (face at y = 0, body to y = -0.12), the room lies at y > 0
    return {"face": [[0.0, 0.0], [3.0, 0.0]], "face_b": [[0.0, -0.12], [3.0, -0.12]], "solid_normal": [0.0, -1.0], "thickness": 0.12, "kind": "interior"}


def _front_points(x0: float, x1: float, depth: float, z0: float, z1: float, code: int = 17, density: int = 6000) -> tuple[np.ndarray, np.ndarray]:
    x = RNG.uniform(x0, x1, density)
    y = depth + RNG.normal(0.0, 0.006, density)  # noise, off any bin edge
    z = RNG.uniform(z0, z1, density)
    return np.stack([x, y, z], axis=1), np.full(density, code, dtype=np.uint8)


def test_tall_front_in_front_of_a_wall_becomes_a_wardrobe_up_to_the_wall_face() -> None:
    points, classes = _front_points(0.43, 2.57, 0.613, 0.03, 2.31)
    grid = _grid()
    layers: dict = {"A-EINB": [], "A-FURN": []}
    stats = add_wardrobe_fronts(layers, [_wall_piece()], points, classes, np.zeros((grid.height, grid.width), bool), grid, 1.0, 2.45)
    assert stats["wardrobe_fronts"] == 1
    unit = stats["wardrobe_front_units"][0]
    assert unit["depth_m"] == pytest.approx(0.61, abs=0.04)
    assert unit["length_m"] == pytest.approx(2.1, abs=0.15)
    assert unit["top_m"] == pytest.approx(2.30, abs=0.05)
    strip = [entity for entity in layers["A-EINB"] if entity.get("type") == "polyline"][0]
    polygon = Polygon(strip["points"])
    assert polygon.bounds[1] == pytest.approx(0.0, abs=1e-6)  # the unit ends at the wall face, the wall does not move
    assert strip["_einb_kind"] == "builtin_front" and strip["_height_m"] == pytest.approx(unit["top_m"], abs=1e-3)


@pytest.mark.parametrize("case", ["sideboard", "short", "free_floor", "disabled"])
def test_no_wardrobe_without_a_tall_closed_front(case: str) -> None:
    grid = _grid()
    free = np.zeros((grid.height, grid.width), bool)
    if case == "sideboard":
        points, classes = _front_points(0.43, 2.57, 0.613, 0.03, 0.91)
    elif case == "short":
        points, classes = _front_points(1.03, 1.47, 0.613, 0.03, 2.31)
    else:
        points, classes = _front_points(0.43, 2.57, 0.613, 0.03, 2.31)
    if case == "free_floor":
        free[:, :] = True  # the strip floor was measured free: walkable, no unit
    settings = WardrobeFrontSettings(enabled=case != "disabled")
    layers: dict = {"A-EINB": [], "A-FURN": []}
    stats = add_wardrobe_fronts(layers, [_wall_piece()], points, classes, free, grid, 1.0, 2.45, settings=settings)
    assert stats["wardrobe_fronts"] == 0
    assert not layers["A-EINB"]


# --------------------------------------------------------------------------------------------------------------------------
# double walls: pier between windows, free end continued to the next wall
# --------------------------------------------------------------------------------------------------------------------------

class _Opening:
    def __init__(self, kind: str, center: tuple[float, float], width: float, angle: float = 0.0, thickness: float = 0.3) -> None:
        self.kind, self.center, self.width, self.axis_angle, self.thickness = kind, center, width, angle, thickness


def _face(index: int, a: tuple[float, float], b: tuple[float, float], source: str = "measured") -> dw._Face:
    return dw._Face(index, np.asarray(a, float), np.asarray(b, float), {"type": "polyline", "points": [list(a), list(b)], "closed": False, "_source": source})


def test_pier_between_two_windows_is_no_isolated_face() -> None:
    # windows 0.3-2.3 and 3.25-4.95 in one wall line; the 0.94 m pier between them touches no other wall face
    pier = _face(0, (2.32, 0.0), (3.24, 0.0))
    other = _face(1, (0.0, 3.0), (0.0, 5.0))
    openings = [_Opening("WINDOW", (1.3, 0.0), 2.0), _Opening("WINDOW", (4.1, 0.0), 1.7)]
    on = dw.DoubleWallSettings(isolated_opening_ends=True)
    kept, isolated = dw._split_isolated([pier, other], 1.0, on, [], openings)
    assert any(np.allclose(face.start, (2.32, 0.0)) for face in kept)
    old = dw.DoubleWallSettings(isolated_opening_ends=False)
    pier, other = _face(0, (2.32, 0.0), (3.24, 0.0)), _face(1, (0.0, 3.0), (0.0, 5.0))
    kept, isolated = dw._split_isolated([pier, other], 1.0, old, [], [])
    assert any(np.allclose(face.start, (2.32, 0.0)) for face in isolated)
    # a few centimetres of face beside a jamb is no pier
    sliver = _face(0, (2.32, 0.0), (2.37, 0.0))
    kept, isolated = dw._split_isolated([sliver, _face(1, (0.0, 3.0), (0.0, 5.0))], 1.0, on, [], openings)
    assert any(np.allclose(face.start, (2.32, 0.0)) for face in isolated)


def _t_gap_runs() -> tuple[list[dw.WallRun], list[dw._Face]]:
    # a wall along y = 0 (body below the face) and a wall along x = 2 that stops 0.83 m short of it
    bottom = _face(0, (-1.0, 0.0), (4.0, 0.0))
    bottom.side = -1
    upright = _face(1, (2.0, 0.87), (2.0, 3.0))
    upright.side = 1
    runs = [dw.WallRun(0, 0.0, bottom.length, 0.25, "exterior", "measured"), dw.WallRun(1, 0.0, upright.length, 0.2, "interior", "measured")]
    return runs, [bottom, upright]


@pytest.mark.parametrize("case", ["closed", "floor", "camera", "door"])
def test_free_wall_end_is_continued_to_the_wall_it_points_at_unless_it_is_a_doorway(case: str) -> None:
    runs, faces = _t_gap_runs()
    grid = _grid()
    floor = np.zeros((grid.height, grid.width), bool)
    cameras = None
    openings = []
    if case == "floor":
        floor[:, :] = True
    if case == "camera":
        cameras = np.asarray([[2.1, 0.43]])
    if case == "door":
        openings = [_Opening("DOOR", (2.1, 0.43), 0.8, math.pi / 2, 0.2)]
    evidence = dw.WallEvidence(floor=floor, cameras=cameras)
    settings = dw.DoubleWallSettings(extend_free_ends=True)
    added = dw._extend_free_ends(runs, faces, openings, evidence, floor, grid, 1.0, settings)
    if case == "closed":
        assert added == 1
        band = dw._band(faces[-1], runs[-1].start, runs[-1].end, runs[-1].thickness)
        assert band.intersects(dw._band(faces[0], runs[0].start, runs[0].end, runs[0].thickness))
        assert faces[-1].entity["_source"] == "end_extension"
    else:
        assert added == 0


@pytest.mark.parametrize("case", ["partial", "beside", "wall", "floor", "door", "desk"])
def test_partly_visible_cabinet_has_a_separate_back_wall(case: str) -> None:
    grid = _grid()
    rows, cols = np.indices((grid.height, grid.width))
    x = grid.min_x + (cols + 0.5) * grid.pixel_size
    y = grid.max_y - (rows + 0.5) * grid.pixel_size
    back = _face(0, (0.0, 0.0), (3.0, 0.0))
    front = _face(1, (0.5, 0.6), (2.5, 0.6))
    back.side = front.side = -1
    runs = [dw.WallRun(i, 0.0, face.length, 0.15, "interior", "room") for i, face in enumerate([back, front])]
    if case == "beside":
        runs[0].end = 0.5
    # Only the two ends of a cabinet below the ceiling were seen.
    furniture = (abs(y - 0.6) < 0.03) & ((x < 1.1) | (x > 1.9))
    wall = np.where(abs(y) < 0.03, 0xFFFF, 0).astype(np.uint32)
    if case == "wall":
        wall[abs(y - 0.6) < 0.03] = 0xFFFF
    bits = wall.copy()
    bits[furniture] = 0x10 if case == "desk" else 0x03FE
    floor = (y > 0.0) & (y < 0.6) if case == "floor" else np.zeros_like(furniture)
    openings = [_Opening("DOOR", (1.5, 0.6), 0.8)] if case == "door" else []
    evidence = dw.WallEvidence(wall_bits=wall, all_bits=bits, storey_height=2.8, floor=floor)
    _, units = dw._walls_behind_furniture(runs, [back, front], openings, furniture, evidence, floor, grid, 1.0, dw.DoubleWallSettings())
    if case in ("partial", "beside"):
        assert [run.face for run in runs] == [0]
        assert runs[0].end >= 2.5
        assert len(units) == 1
        assert units[0][0].bounds == pytest.approx((0.5, 0.0, 2.5, 0.6))
    else:
        assert len(runs) == 2 and not units


@pytest.mark.parametrize("case", ["hidden", "no_back", "walkable", "opening", "existing"])
def test_hidden_wall_continues_to_the_return_only_with_backing_evidence(case: str) -> None:
    grid = _grid()
    rows, cols = np.indices((grid.height, grid.width))
    x = grid.min_x + (cols + 0.5) * grid.pixel_size
    y = grid.max_y - (rows + 0.5) * grid.pixel_size
    faces = [_face(0, (3.0, 0.0), (5.0, 0.0)), _face(1, (0.0, 0.55), (0.0, 3.0))]
    faces[0].side, faces[1].side = -1, 1
    runs = [dw.WallRun(i, 0.0, face.length, 0.20, "exterior", "exterior") for i, face in enumerate(faces)]
    if case == "existing":
        faces.append(_face(2, (0.5, 0.0), (1.7, 0.0)))
        faces[-1].side = -1
        runs.append(dw.WallRun(2, 0.0, faces[-1].length, 0.20, "exterior", "room-edge"))
    furniture = (abs(y - 0.57) < 0.03) & (x > 0.1) & (x < 2.4)
    wall = np.zeros_like(x, dtype=np.uint32)
    if case != "no_back":
        wall[abs(y) < 0.03] = 0xC000  # only the strip above the cabinets
    bits = wall.copy()
    bits[furniture] = 0x03FE
    floor = (x > 2.2) & (x < 3.0) if case == "walkable" else np.zeros_like(furniture)
    openings = [_Opening("DOOR", (1.5, -0.1), 0.8)] if case == "opening" else []
    evidence = dw.WallEvidence(wall_bits=wall, all_bits=bits, storey_height=2.8, floor=floor)
    changes, _ = dw._walls_behind_furniture(runs, faces, openings, furniture, evidence, floor, grid, 1.0, dw.DoubleWallSettings())
    if case == "hidden":
        assert len(changes) == 1 and changes[0]["length_m"] == pytest.approx(3.0)
        for face, run in zip(faces, runs, strict=True):
            assert face.point(run.start) == pytest.approx((0.0, 0.0))
    else:
        assert not changes and all(run.start == 0 for run in runs)


@pytest.mark.parametrize("width, expected", [(0.48, 1), (0.60, 0), (0.82, 0)])
def test_narrow_wall_gap_is_closed_even_with_floor_and_camera_points(width: float, expected: int) -> None:
    runs, faces = _t_gap_runs()
    faces[1].start[1] = width
    runs[1].end = faces[1].length
    grid = _grid()
    floor = np.ones((grid.height, grid.width), bool)
    evidence = dw.WallEvidence(floor=floor, cameras=np.asarray([[1.9, 0.3]]))
    added = dw._extend_free_ends(runs, faces, [], evidence, floor, grid, 1.0, dw.DoubleWallSettings())
    assert added == expected


def test_passage_min_width_is_a_setting() -> None:
    runs, faces = _t_gap_runs()  # 0.87 m gap with floor everywhere: a passage at 0.6 m, a crack at 1.0 m
    grid = _grid()
    floor = np.ones((grid.height, grid.width), bool)
    evidence = dw.WallEvidence(floor=floor)
    assert dw._extend_free_ends(runs, faces, [], evidence, floor, grid, 1.0, dw.DoubleWallSettings(passage_min_width_m=1.0)) == 1


def test_floor_along_one_wall_face_is_not_a_passage() -> None:
    runs, faces = _t_gap_runs()
    grid = _grid()
    _, cols = np.indices((grid.height, grid.width))
    floor = grid.min_x + (cols + 0.5) * grid.pixel_size > 1.93
    evidence = dw.WallEvidence(floor=floor)
    assert dw._extend_free_ends(runs, faces, [], evidence, floor, grid, 1.0, dw.DoubleWallSettings()) == 1


# --------------------------------------------------------------------------------------------------------------------------
# wall heights: a half-height wall needs the ceiling seen above it
# --------------------------------------------------------------------------------------------------------------------------

def _level_points(ceiling_over_wall: bool) -> LevelPoints:
    n = 20000
    wall = np.stack([RNG.uniform(0.0, 2.0, n), RNG.normal(0.0, 0.01, n), RNG.uniform(0.02, 1.21, n)], axis=1)
    cx, cy = np.meshgrid(np.arange(-0.98, 3.0, 0.03), np.arange(-0.98, 1.0, 0.03))
    ceiling = np.stack([cx.ravel(), cy.ravel(), np.full(cx.size, 2.5)], axis=1)
    if not ceiling_over_wall:
        ceiling = ceiling[np.abs(ceiling[:, 1]) > 0.12]
    xyz = np.vstack([wall, ceiling])
    codes = np.concatenate([np.full(len(wall), WALL), np.full(len(ceiling), CEILING)]).astype(np.int32)
    return LevelPoints(xyz=xyz, codes=codes, storey_height_m=2.5)


@pytest.mark.parametrize("seen, flag, expected", [(True, True, "points"), (False, True, "ceiling_occluded"), (False, False, "points")])
def test_half_height_wall_only_with_the_ceiling_seen_above_it(seen: bool, flag: bool, expected: str) -> None:
    settings = replace(StructureSettings(), wall_half_needs_ceiling_above=flag)
    [height] = wall_heights(_level_points(seen), [((0.0, 0.0), (2.0, 0.0), 0.10)], [], [], 2.5, settings)
    assert height.source == expected
    if expected == "points":
        assert height.height_m == pytest.approx(1.2, abs=0.05)


# --------------------------------------------------------------------------------------------------------------------------
# doors: weak evidence needs a wall, a single strip does not protect a leaf shadow
# --------------------------------------------------------------------------------------------------------------------------

def _weak(side: float) -> FrameFeatures:
    return FrameFeatures(
        ceiling_m=2.5, head_m=None, headroom_m=None, head_used_m=2.0, jamb_cov={"left": 0.0, "right": 0.0}, frame_jambs=[],
        door_fraction=0.3, free_fraction=0.5, side_wall_cov={"left": side, "right": side}, floor_fraction=1.0,
    )


def test_weak_door_evidence_needs_an_observed_wall() -> None:
    config = load_openings_config(overrides={"classify": {"weak_door_needs_wall": True}})
    assert classify_features(_weak(1.0), config, seeded=True)[0] == "door"
    kind, reason = classify_features(_weak(0.1), config, seeded=True)
    assert kind == "none" and "not on an observed wall" in reason
    lenient = load_openings_config(overrides={"classify": {"weak_door_needs_wall": False}})
    assert classify_features(_weak(0.1), lenient, seeded=True)[0] == "door"


def _record(line: str, center: tuple[float, float], **extra) -> RefinedOpening:
    return RefinedOpening(id="", kind="door", center=list(center), width_m=0.9, axis_angle=0.0, wall_thickness_m=0.12, host_wall_id="W1",
                          sill_m=0.0, head_m=2.0, height_source="points", line=line, **extra)


def test_single_casing_strip_does_not_protect_an_open_leaf_shadow() -> None:
    door = _record("A", (0.0, 0.0), leaf_detected=True, leaf={"hinge": [0.0, 0.4], "free": [1.15, 0.78]})
    shadow = _record("B", (0.55, 0.66), frame_jambs=["right"], head_frame=False)
    config = load_openings_config(overrides={"classify": {"leaf_shadow_full_frame": True}})
    kept, dropped = drop_leaf_shadows([door, shadow], config, 1.0)
    assert len(kept) == 1 and len(dropped) == 1
    old = load_openings_config(overrides={"classify": {"leaf_shadow_full_frame": False}})
    kept, dropped = drop_leaf_shadows([door, shadow], old, 1.0)
    assert len(kept) == 2
    framed = replace(shadow, frame_jambs=["left", "right"], head_frame=True)
    kept, dropped = drop_leaf_shadows([door, framed], config, 1.0)
    assert len(kept) == 2


# --------------------------------------------------------------------------------------------------------------------------
# closed storey ceiling
# --------------------------------------------------------------------------------------------------------------------------

def _two_room_plan() -> BuildingPlan:
    def wall(wall_id: str, a: tuple[float, float], b: tuple[float, float], thickness: float, kind: str) -> PlanWall:
        return PlanWall(id=wall_id, centreline=[list(a), list(b)], thickness_m=thickness, kind=kind)

    def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    walls = [
        wall("W001", (0, 0), (8, 0), 0.30, "exterior"), wall("W002", (8, 0), (8, 5), 0.30, "exterior"),
        wall("W003", (8, 5), (0, 5), 0.30, "exterior"), wall("W004", (0, 5), (0, 0), 0.30, "exterior"),
        wall("W005", (4, 0), (4, 5), 0.20, "interior"),
    ]
    rooms = [
        PlanRoom("R1", "Living", {"exterior": rect(0.15, 0.15, 3.9, 4.85), "holes": []}, 3.75 * 4.7, [2.0, 2.5]),
        PlanRoom("R2", "Bedroom", {"exterior": rect(4.1, 0.15, 7.85, 4.85), "holes": []}, 3.75 * 4.7, [6.0, 2.5]),
    ]
    openings = [PlanOpening("O001", "door", [4.0, 2.5], 0.9, math.pi / 2, 0.2, host_wall_id="W005", sill_m=0.0, head_m=2.05)]
    return BuildingPlan(
        project_name="synthetic", level_id="level_1", level_name="1", units_per_metre=1.0,
        frame={"origin": [0.0, 0.0, 0.0], "scale_factor": 1.0, "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        floor_z=0.0, ceiling_z=2.5, walls=walls, rooms=rooms, openings=openings, furniture=[],
    )


def test_room_ceilings_close_over_the_walls_and_sit_on_the_wall_tops() -> None:
    scene = build_scene(_two_room_plan(), config={"ceiling": {"cover_walls": True}})
    geometry = compute_scene_geometry(scene)
    ceilings = [Polygon(ceiling.outline) for ceiling in geometry.ceilings.values()]
    walls = unary_union([Polygon(g.footprint) for g in geometry.walls.values()])
    outline = Polygon([(-0.15, -0.15), (8.15, -0.15), (8.15, 5.15), (-0.15, 5.15)])
    union = unary_union(ceilings)
    assert union.symmetric_difference(outline).area < 0.01  # closed over the whole storey, outer wall faces included
    for i, first in enumerate(ceilings):
        for second in ceilings[i + 1:]:
            assert first.intersection(second).area < 1e-4  # no two ceilings overlap
    # flush: every wall ends at the ceiling underside
    for ceiling in geometry.ceilings.values():
        for wall in geometry.walls.values():
            if Polygon(ceiling.outline).intersection(Polygon(wall.footprint)).area > 1e-4:
                assert wall.top_z == pytest.approx(ceiling.bottom_z, abs=0.005)
    assert scene.derived["samcloud_build"]["ceiling_wall_overlap_max_m2"] <= 1e-4
    # the old behaviour ends the ceilings at the inner wall faces
    old = compute_scene_geometry(build_scene(_two_room_plan(), config={"ceiling": {"cover_walls": False}}))
    for ceiling in old.ceilings.values():
        assert Polygon(ceiling.outline).intersection(walls).area <= 1e-4
