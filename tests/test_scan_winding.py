# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stairs of a scan that are not straight: winding, spiral and arc stairs, round landings, railings, and what is no such stair."""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from samcloud.ortho.vector.structure.common import LevelPoints, StructureSettings
from samcloud.scan_cad.stair_parts import rails_along, stair_shaft
from samcloud.scan_cad.stairs import detect_scan_stairs

TOP = 2.7
STEP = 0.02


def _sheet(shape: Polygon, z: float, code: int = 105, step: float = STEP) -> np.ndarray:
    x0, y0, x1, y1 = shape.bounds
    x, y = (axis.ravel() for axis in np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step)))
    keep = shapely.contains_xy(shape, x, y)
    return np.column_stack((x[keep], y[keep], np.full(keep.sum(), z), np.full(keep.sum(), code)))


def _upright(line: LineString, z0: float, z1: float, code: int, step: float = STEP) -> np.ndarray:
    at = np.arange(0.0, line.length, step)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
    z = np.arange(z0, z1, step)
    return np.column_stack((np.repeat(xy, len(z), axis=0), np.tile(z, len(xy)), np.full(len(xy) * len(z), code)))


def _flight(rings: list[Polygon], riser: float, base: float = 0.0) -> np.ndarray:
    parts = []
    for k, ring in enumerate(rings, start=1):
        parts.append(_sheet(ring, base + k * riser))
        if k > 1:
            edge = ring.intersection(rings[k - 2].buffer(1e-4)).buffer(1e-3)
            if not edge.is_empty:
                long = np.asarray(edge.minimum_rotated_rectangle.exterior.coords)
                sides = np.hypot(*np.diff(long, axis=0).T)
                a = int(np.argmin(sides[:2]))
                parts.append(_upright(LineString([(long[a] + long[a + 1]) / 2, (long[a + 2] + long[(a + 3) % 4]) / 2]), base + (k - 1) * riser, base + k * riser, 105))
    return np.vstack(parts)


def _floor(hole: Polygon) -> np.ndarray:
    return _sheet(box(*hole.buffer(1.5).bounds).difference(hole), 0.0, 102, 0.04)


def _detect(rows: np.ndarray, noise: float = 0.0):
    rng = np.random.default_rng(3)
    xyz = rows[:, :3] + rng.normal(0.0, noise, (len(rows), 3)) if noise else rows[:, :3].copy()
    settings = replace(StructureSettings(), stair_top_m=TOP)
    stairs, landings, _ = detect_scan_stairs(LevelPoints(xyz, rows[:, 3].astype(np.uint8), TOP), settings)
    return stairs, landings


def _straight(count: int, x0: float = 0.0, y0: float = 0.0, width: float = 1.0, depth: float = 0.27, up: int = 1) -> list[Polygon]:
    return [box(x0, min(y0 + up * k * depth, y0 + up * (k + 1) * depth), x0 + width, max(y0 + up * k * depth, y0 + up * (k + 1) * depth)) for k in range(count)]


def _sector(inner: float, outer: float, start: float, sweep: float) -> Polygon:
    angles = np.radians(np.linspace(start, start + sweep, 13))
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    return Polygon(np.vstack((ring * outer, ring[::-1] * inner)))


def _winder(turns: list[float], outside: Polygon, newel: tuple[float, float]) -> list[Polygon]:
    """Treads between rays through the newel at the given angles, cut by the well."""
    rings = []
    for a, b in zip(turns, turns[1:]):
        far = [(newel[0] + 9 * math.cos(math.radians(t)), newel[1] + 9 * math.sin(math.radians(t))) for t in np.linspace(a, b, 5)]
        rings.append(Polygon([newel, *far]).intersection(outside))
    return rings


def _quarter() -> list[Polygon]:
    """Six straight steps to the north, a quarter turn to the west in four winders, two straight steps."""
    first = _straight(6)
    turn = _winder([0.0, 22.5, 45.0, 67.5, 90.0], box(0.0, 1.62, 1.0, 2.62), (0.0, 1.62))
    return [*first, *turn, box(-0.27, 1.62, 0.0, 2.62), box(-0.54, 1.62, -0.27, 2.62)]


def _covers(stair, rings: list[Polygon]) -> float:
    """Median offset in height of the modelled treads over the real ones."""
    model = [Polygon(ring) for ring in stair.treads]
    errors = []
    for k, ring in enumerate(rings, start=1):
        x, y = _sheet(ring.buffer(-0.04), 0.0, step=0.06)[:, :2].T
        number = np.argmin([shapely.distance(tread, shapely.points(x, y)) for tread in model], axis=0) + 1
        errors += list(np.abs(stair.from_z_m + number * stair.riser_height_m - k * TOP / (len(rings) + 1)))
    return float(np.mean(np.asarray(errors) < 0.05))


SHAPES = {
    "quarter": _quarter(),
    "half": _winder(list(np.linspace(0.0, 180.0, 13)), box(-1.0, 0.0, 1.0, 1.0), (0.0, 0.0)),
    "spiral": [_sector(0.06, 0.9, 25.0 * k, 25.0) for k in range(13)],
    "arc": [_sector(1.5, 2.6, 8.0 * k, 8.0) for k in range(14)],
}


@pytest.mark.parametrize(("name", "noise"), [(name, noise) for name in SHAPES for noise in (0.0, 0.006)])
def test_a_stair_that_turns_gets_its_treads(name: str, noise: float) -> None:
    rings = SHAPES[name]
    stairs, _ = _detect(np.vstack((_flight(rings, TOP / (len(rings) + 1)), _floor(shapely.union_all(rings)))), noise)
    assert len(stairs) == 1
    stair = stairs[0]
    assert len(stair.treads) == len(rings) and stair.riser_count == len(rings) + 1
    assert stair.from_z_m == pytest.approx(0.0, abs=0.01) and stair.to_z_m == pytest.approx(TOP, abs=0.01)
    assert all(Polygon(ring).is_valid and Polygon(ring).area > 0.01 for ring in stair.treads)
    whole = shapely.union_all(rings)
    assert stair.footprint.intersection(whole).area / stair.footprint.union(whole).area > 0.85
    assert _covers(stair, rings) > 0.8
    assert (stair.predefined_type in ("SPIRAL_STAIR", "CURVED_RUN_STAIR")) == (name in ("spiral", "arc"))


def test_hidden_steps_are_completed_and_marked() -> None:
    rings = SHAPES["half"]
    rows = np.vstack((_flight(rings, TOP / 13), _floor(shapely.union_all(rings))))
    hidden = shapely.contains_xy(rings[4].union(rings[5]).buffer(0.02), rows[:, 0], rows[:, 1])
    stairs, _ = _detect(rows[~hidden])
    assert len(stairs) == 1 and len(stairs[0].treads) == 12
    assert stairs[0].evidence["treads_assumed"] and stairs[0].evidence["steps_seen"] < 12
    assert _covers(stairs[0], rings) > 0.75


def test_what_is_level_behind_a_wall_is_no_part_of_the_steps_before_it() -> None:
    rings, riser = SHAPES["quarter"], TOP / 13
    behind = [_sheet(box(1.12, 1.62 + 0.4 * k, 1.5, 2.02 + 0.4 * k), (7 + k) * riser) for k in range(2)]
    faces = [_upright(LineString([(x, 0.0), (x, 2.62)]), 0.0, TOP + 0.6, 100) for x in (1.01, 1.11)]
    stairs, _ = _detect(np.vstack((_flight(rings, riser), _floor(shapely.union_all(rings)), *behind, *faces)))
    assert len(stairs) == 1 and len(stairs[0].treads) == len(rings)
    assert stairs[0].footprint.bounds[2] == pytest.approx(1.0, abs=0.04)


def _two_flights(landing: Polygon) -> np.ndarray:
    lower, upper = _straight(6), _straight(6, x0=-1.1, y0=1.62, up=-1)
    return np.vstack((_flight(lower, TOP / 14), _sheet(landing, TOP / 2), _flight(upper, TOP / 14, TOP / 2), _floor(shapely.union_all([*lower, *upper]))))


def test_straight_flights_and_a_square_landing_stay_as_they_are() -> None:
    square = box(-1.1, 1.62, 1.0, 2.82)
    stairs, landings = _detect(_two_flights(square))
    assert len(stairs) == 2 and not any(stair.treads for stair in stairs)
    json.dumps([[stair.evidence, stair.railings] for stair in stairs])  # goes into the plan file
    assert len(landings) == 1 and landings[0].outline.symmetric_difference(square).area < 0.15 and len(landings[0].outline.exterior.coords) < 8


@pytest.mark.parametrize("radius", [0.8, 1.05])
def test_a_landing_with_round_corners_is_round(radius: float) -> None:
    square = box(-1.1, 1.62, 1.0, 2.82)
    round_one = square.buffer(-0.001).intersection(shapely.union_all([box(-1.1, 1.62, 1.0, 2.82 - radius), box(-1.1 + radius, 1.62, 1.0 - radius + 1e-6, 2.82),
                                                    shapely.Point(-1.1 + radius, 2.82 - radius).buffer(radius, 64), shapely.Point(1.0 - radius, 2.82 - radius).buffer(radius, 64)]))
    rows = _two_flights(round_one)
    _, landings = _detect(rows)  # nothing stands at the edge: the scan may just end there
    assert len(landings[0].outline.exterior.coords) < 12
    edge = LineString(round_one.exterior.coords).intersection(box(-2.0, 2.82 - radius, 2.0, 4.0))
    stairs, landings = _detect(np.vstack((rows, _upright(shapely.line_merge(edge), TOP / 2, TOP / 2 + 1.0, 107))))
    assert stairs[0].railings or stairs[1].railings
    assert len(stairs) == 2 and not any(stair.treads for stair in stairs)
    beyond = box(-2.0, 1.75, 2.0, 4.0)  # the flights end where the straight fit puts them
    found, real = landings[0].outline.intersection(beyond), round_one.intersection(beyond)
    assert found.symmetric_difference(real).area < 0.06 and found.hausdorff_distance(real) < 0.05


def test_a_bevelled_landing_corner_is_not_made_round() -> None:
    bevelled = box(-1.1, 1.62, 1.0, 2.82).difference(Polygon([(1.0, 1.92), (1.0, 2.82), (0.1, 2.82)]))
    _, landings = _detect(_two_flights(bevelled))
    assert len(landings[0].outline.exterior.coords) < 12


def _no_stair(name: str) -> np.ndarray:
    if name == "ramp":
        x, y = (axis.ravel() for axis in np.meshgrid(np.arange(0, 1.2, STEP), np.arange(0, 6, STEP)))
        return np.column_stack((x, y, y * 0.15, np.full(len(x), 105)))
    if name == "shelf":
        return np.vstack([_sheet(box(0, 0, 1.0, 0.35), 0.35 * k, 105) for k in range(1, 7)])
    if name == "tribune":  # rows to sit on
        return np.vstack([_sheet(box(0, 0.85 * k, 6.0, 0.85 * (k + 1)), 0.42 * (k + 1), 105) for k in range(6)])
    # a few wide steps in the garden
    return np.vstack([_sheet(box(0, 0.4 * k, 3.0, 0.4 * (k + 1)), 0.14 * (k + 1), 105) for k in range(4)])


@pytest.mark.parametrize("name", ["ramp", "shelf", "tribune", "garden"])
def test_no_winding_stair_out_of_other_things(name: str) -> None:
    stairs, _ = _detect(np.vstack((_no_stair(name), _floor(box(0, 0, 1, 1)))))
    assert not any(stair.treads for stair in stairs)


def test_railings_only_where_points_stand() -> None:
    line = LineString([(0.0, 0.0), (0.0, 3.0)])
    path = np.asarray([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]])

    def points(rows: np.ndarray) -> LevelPoints:
        return LevelPoints(rows[:, :3], rows[:, 3].astype(np.uint8), TOP)

    whole = rails_along(path, points(_upright(line, 0.05, 1.0, 107)))
    assert [rail["kind"] for rail in whole] == ["railing"] and whole[0]["height_m"] == pytest.approx(1.0, abs=0.05)
    assert LineString(np.asarray(whole[0]["axis"])[:, :2]).length == pytest.approx(3.0, abs=0.1)
    assert [rail["kind"] for rail in rails_along(path, points(_upright(line, 0.85, 0.9, 107)))] == ["handrail"]
    assert rails_along(path, points(_upright(line, 0.05, 1.0, 100))) == []  # a wall
    assert rails_along(path, points(_upright(LineString([(0, 0), (0, 0.4)]), 0.05, 1.0, 107))) == []


def test_the_opening_follows_the_stair() -> None:
    arc = shapely.union_all(SHAPES["arc"])
    assert stair_shaft([Polygon(ring) for ring in SHAPES["arc"]]).symmetric_difference(arc).area < 0.05 * arc.area
    # two flights with a gap between them and ends that do not line up: a plain rectangle
    shaft = stair_shaft([box(0, 0, 1, 3), box(1.1, 0.1, 2.1, 3)])
    assert shaft.area == pytest.approx(2.1 * 3, abs=0.02)


def test_the_symbol_shows_steps_way_cut_and_opening_in_both_languages() -> None:
    from samcloud.dxf.stair_symbols import hole_entities, stair_entities
    from samcloud.dxf.text_language import translate_text

    rings = [list(ring.exterior.coords)[:-1] for ring in SHAPES["half"]]
    stair = {"id": "ST001", "start": [0.5, 0.0], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 13, "riser_height_m": TOP / 13, "tread_depth_m": 0.25, "from_z": 0.0, "to_z": TOP,
             "footprint": list(shapely.union_all(SHAPES["half"]).exterior.coords)[:-1], "evidence": {"shaft": True, "arrives": True}, "treads": rings, "railings": [], "landing": None}
    plan = SimpleNamespace(units_per_metre=1.0, floor_z=0.0, stairs=[stair])
    drawn = stair_entities(plan)
    assert sum(bool(entity.get("closed")) for entity in drawn) == 12 and sum("_cut" in entity for entity in drawn) == 2
    text = next(entity["text"] for entity in drawn if entity["type"] == "text")
    assert "13" in text and translate_text(text, "de").startswith("Treppe 13 Stg.") and translate_text(translate_text(text, "de"), "en") == text
    assert Polygon(hole_entities(plan)[0]["points"]).area == pytest.approx(2.0, abs=0.1)
    stair["evidence"] = {"shaft": True, "arrives": False}
    assert hole_entities(plan) == []


def _turning(plan) -> dict:
    """An arc stair in the plan dict form of a scan, in the living room of the synthetic plan."""
    from assistant_synthetic import FLOOR_Z

    from samcloud.assistant.edits_stairs import sector

    rings = [sector((5.0, 0.3), 1.0, 2.0, 6.0 * k, 6.0) for k in range(15)]
    stair = {"id": "ST001", "start": [6.5, 0.3], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 16, "riser_height_m": 2.8 / 16, "tread_depth_m": 0.157, "from_z": FLOOR_Z,
             "to_z": FLOOR_Z + 2.8, "footprint": [list(point) for point in shapely.union_all([Polygon(ring).buffer(1e-4) for ring in rings]).exterior.coords[:-1]], "waist_m": 0.18,
             "confidence": 1.0, "evidence": {"shaft": True, "arrives": True}, "railings": [], "landing": None, "treads": rings, "predefined_type": "CURVED_RUN_STAIR", "shape": "curved"}
    plan.stairs = [stair]
    return stair


def test_a_wall_under_a_round_stair_ends_below_its_steps() -> None:
    from assistant_synthetic import make_plan

    from samcloud.bim.core.geometry import compute_scene_geometry
    from samcloud.bim.scene_builder import build_scene
    from samcloud.bim.shell_check import shell_findings, summary
    from samcloud.scan_cad.evidence import walls_end_below_stairs

    plan = make_plan()
    _turning(plan)
    wall = copy.deepcopy(plan.walls[0])
    wall.id, wall.centreline, wall.thickness_m = "W9", [[5.3, 1.6], [6.6, 1.6]], 0.1  # across the arc
    plan.walls.append(wall)
    before = build_scene(plan)
    assert summary(shell_findings(before, compute_scene_geometry(before)))["wall_in_stair"] == 1
    x = np.arange(5.3, 6.6, 0.02)
    low = np.vstack([np.column_stack((x, np.full(x.size, 1.6), np.full(x.size, z), np.full(x.size, 100.0))) for z in np.arange(0.05, 0.6, 0.05)])
    assert walls_end_below_stairs(plan, low) == 1
    after = build_scene(plan)
    assert summary(shell_findings(after, compute_scene_geometry(after)))["wall_in_stair"] == 0


def test_the_floor_opens_round_and_carries_the_measured_railing() -> None:
    from assistant_synthetic import make_plan

    from samcloud.bim.building_export import _stair_hole_railings, slab_openings_at_stairs
    from samcloud.bim.core.model import FenceElement, SlabElement
    from samcloud.bim.scene_builder import build_scene

    plan = make_plan()
    stair = _turning(plan)
    scene = build_scene(plan)
    [storey] = scene.storeys.values()
    upper = storey.model_copy(update={"id": "next", "elevation": storey.elevation + 2.8})
    scene.storeys["next"] = upper
    slab = next(element for element in scene.elements.values() if isinstance(element, SlabElement))
    outline = [(0.0, 0.0), (12.0, 0.0), (12.0, 8.0), (0.0, 8.0)]
    scene.elements["floor"] = slab.model_copy(update={"id": "floor", "storey_id": "next", "params": slab.params.model_copy(update={"outline": outline, "openings": [], "top_elevation": upper.elevation})})
    assert slab_openings_at_stairs(scene) == 1
    floor = scene.elements["floor"].params
    opened = 96.0 - Polygon(floor.outline, floor.openings).area
    assert opened == pytest.approx(Polygon(stair["footprint"]).buffer(0.05).area, rel=0.08)  # not the rectangle around it
    arc = LineString([(5.0 + 2.0 * math.cos(a), 0.3 + 2.0 * math.sin(a)) for a in np.linspace(0.1, 1.4, 60)])
    rail = _upright(arc, upper.elevation + 0.05, upper.elevation + 1.0, 107)

    def railings() -> list:
        return [element for element in scene.elements.values() if isinstance(element, FenceElement) and element.storey_id == "next"]

    _stair_hole_railings(scene, rail[:, :3], np.full(len(rail), 100))
    assert railings() == []  # a wall, no railing
    _stair_hole_railings(scene, rail[:, :3], rail[:, 3])
    [found] = railings()
    assert found.params.height == pytest.approx(1.0, abs=0.06)
    assert max(arc.distance(shapely.Point(x, y)) for x, y, _z in found.params.axis) < 0.06


def test_an_ifc_of_a_measured_round_stair_is_closed(tmp_path) -> None:
    import ifcopenshell
    import ifcopenshell.geom
    from assistant_synthetic import make_plan

    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.core.qa.validate import validate_ifc
    from samcloud.bim.scene_builder import build_scene

    plan = make_plan()
    stair = _turning(plan)
    stair["railings"] = [{"side": "right", "kind": "handrail", "height_m": 0.9, "measured": True, "axis": [[7.0, 0.5, 1.1], [6.9, 1.0, 1.4], [6.6, 1.5, 1.7]]}]
    stair["landing"] = {"outline": [[5.0, 1.3], [5.0, 2.3], [4.0, 2.3], [4.0, 1.3]], "z": stair["to_z"], "area_m2": 1.0}
    scene = build_scene(plan)
    result = write_ifc(scene, tmp_path / "level.ifc")
    assert not result.incomplete
    report = validate_ifc(tmp_path / "level.ifc", scene=scene, export_result=result, reports_dir=tmp_path)
    assert not [item for item in report.reimport_mismatches if item.check == "count"]  # the landing is a slab of its own
    model = ifcopenshell.open(str(tmp_path / "level.ifc"))
    [flight], [rail] = model.by_type("IfcStairFlight"), model.by_type("IfcRailing")
    assert rail.PredefinedType == "HANDRAIL" and model.by_type("IfcStair")[0].PredefinedType == "CURVED_RUN_STAIR"
    shape = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), flight).geometry
    v, f = np.asarray(shape.verts).reshape(-1, 3), np.asarray(shape.faces).reshape(-1, 3)
    volume = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0
    assert volume == pytest.approx(sum(Polygon(ring).area for ring in stair["treads"]) * (2.8 / 16 + 0.18), rel=0.1)


def test_steps_under_a_board_are_read_at_their_heights() -> None:
    """Something laid over the winders hides them from above, part of them carries the class of a wall."""
    rings, riser = SHAPES["quarter"], TOP / 13
    steps = _flight(rings, riser)
    steps[shapely.contains_xy(rings[8], steps[:, 0], steps[:, 1]), 3] = 100
    board = _sheet(box(-0.6, 1.70, 1.0, 2.62), 11 * riser + 0.33, 102)
    edge = _upright(LineString([(0.05, 2.0), (0.6, 2.0)]), 6 * riser, 9 * riser, 100)  # stored on edge: its top is no tread
    stairs, _ = _detect(np.vstack((steps, board, edge, _floor(shapely.union_all(rings)))))
    assert len(stairs) == 1 and len(stairs[0].treads) == len(rings)
    assert _covers(stairs[0], rings) > 0.8 and stairs[0].evidence["treads_assumed"] == []


def test_a_stair_with_a_turn_each_way_does_not_break_the_detection() -> None:
    first = _straight(4)
    left = _winder([0.0, 30.0, 60.0, 90.0], box(0.0, 1.08, 1.0, 2.08), (0.0, 1.08))
    middle = [box(-0.27 * (k + 1), 1.08, -0.27 * k, 2.08) for k in range(2)]
    right = _winder([270.0, 240.0, 210.0, 180.0], box(-1.54, 1.08, -0.54, 2.08), (-0.54, 2.08))
    last = [box(-1.54, 2.08 + 0.27 * k, -0.54, 2.35 + 0.27 * k) for k in range(2)]
    rings = [*first, *left, *middle, *right, *last]
    stairs, _ = _detect(np.vstack((_flight(rings, TOP / (len(rings) + 1)), _floor(shapely.union_all(rings)))))
    assert len(stairs) >= 1  # nothing found would pass the rest
    assert all(stair.riser_count >= 2 and stair.footprint.is_valid and stair.width_m < 3.0 for stair in stairs)
    assert not any(stair.treads and _covers(stair, rings) < 0.5 for stair in stairs)  # rather a plain flight than wrong winders


def test_a_railing_goes_on_through_a_gap_but_not_through_a_wall() -> None:
    path = np.asarray([[0.0, 0.0, 0.0], [0.0, 4.0, 0.0]])

    def rails(*rows: np.ndarray) -> list[dict]:
        rows = np.vstack(rows)
        return rails_along(path, LevelPoints(rows[:, :3], rows[:, 3].astype(np.uint8), TOP))

    def piece(a: float, b: float, top: float = 1.0) -> np.ndarray:
        return _upright(LineString([(0.0, a), (0.0, b)]), 0.05, top, 107)

    one = rails(piece(0.0, 1.4), piece(2.0, 4.0))
    assert len(one) == 1 and LineString(np.asarray(one[0]["axis"])[:, :2]).length == pytest.approx(4.0, abs=0.15)
    assert [[round(y, 1) for _, y in gap] for gap in one[0]["bridged"]] == [[1.4, 2.0]]
    assert len(rails(piece(0.0, 1.8), piece(2.4, 4.0), _upright(LineString([(0.0, 1.8), (0.0, 2.4)]), 0.0, 2.5, 100))) == 2
    assert len(rails(piece(0.0, 1.8), piece(2.4, 4.0, 0.75))) == 2  # another height
    assert rails(piece(1.0, 1.8)) == []  # a lone piece
    assert "bridged" not in rails(piece(0.0, 4.0))[0]


def _across(*surfaces: tuple[float, float, float, float], ends: tuple[float, float] = (-0.5, 1.5), along: bool = False):
    from samcloud.scan_cad.evidence import _middle, walls_at_stair_heads
    from samcloud.scan_cad.walls import ScanFace, ScanWall, ScanWalls

    line = np.asarray([[0.0, 1.0], [1.2, 1.0]] if along else [[0.45, ends[0]], [0.45, ends[1]]])
    face = ScanFace(line[0], line[1], np.asarray([0.0, 1.0] if along else [-1.0, 0.0]), solid=np.ones(1, dtype=bool))
    rows = np.vstack([_upright(LineString([face.start + face.direction * a, face.start + face.direction * b]), low, high, 100) for a, b, low, high in surfaces])
    scan = ScanWalls([face], [ScanWall(0, 0.0, face.length, 0.1, False, "one-sided")], frames=rows)
    result = walls_at_stair_heads(scan, [Polygon([(0, 0), (0, 1), (1.2, 1), (1.2, 0)])])
    return [[round(float((_middle(result, wall)[0])[1]), 1), round(wall.end - wall.start, 1)] for wall in result.walls]


def test_a_wall_across_the_head_of_a_stair_stands_only_where_points_carry_it() -> None:
    beside = (0.0, 0.5, 0.0, 2.5), (1.5, 2.0, 0.0, 2.5)
    assert _across((0.0, 0.5, 0.65, 2.2), ends=(0.0, 0.5)) == []  # a leaf over half the width, its foot in the air
    assert _across(*beside, (0.6, 1.0, 0.65, 2.2)) == [[-0.5, 0.5], [1.0, 0.5]]  # the walls on both sides of it stay
    assert _across((0.0, 2.0, 0.0, 2.5)) == [[-0.5, 2.0]]  # a real wall
    assert _across(*beside, (0.5, 1.5, 2.0, 2.5)) == [[-0.5, 2.0]]  # above the door at the head of the stair
    assert len(_across((0.0, 1.2, 0.65, 2.2), along=True)) == 1  # beside the flight


def _faced(lines: list, thickness: float = 0.2, **more):
    from samcloud.scan_cad.walls import ScanFace, ScanWall, ScanWalls

    faces = [ScanFace(np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(facing, dtype=float), solid=np.ones(int(round(np.hypot(*np.subtract(b, a)) / 0.05)), dtype=bool)) for a, b, facing in lines]
    return ScanWalls(faces, [ScanWall(index, 0.0, face.length, thickness, False, "one-sided") for index, face in enumerate(faces)], **more)


def test_a_door_in_a_corner_is_found_though_the_view_goes_on_behind_the_crossing_wall() -> None:
    from samcloud.scan_cad.walls import _moved_leaves

    y, z = (values.ravel() for values in np.meshgrid(np.r_[np.arange(0.31, 1.0, 0.02), np.arange(1.21, 1.6, 0.02)], np.arange(0.22, 2.0, 0.05)))
    rays = np.column_stack((np.full(len(y), 1.0), y, z, np.full(len(y), -1.5), y, z))
    leaf, before, behind = ((0.0, 0.3), (0.0, 1.0), (1.0, 0.0)), ((-1.0, 0.3), (1.5, 0.3), (0.0, 1.0)), ((-1.0, 1.0), (1.5, 1.0), (0.0, -1.0))

    def doors(*lines: tuple) -> list:
        scan = _faced(list(lines), rays=rays)
        scan.faces[0].end = np.asarray((0.0, 1.6))  # the face goes on into the next room
        scan.faces[0].solid = np.ones(26, dtype=bool)
        return [round(width, 2) for _, axis, width, _ in _moved_leaves(scan) if abs(axis[1]) > 0.9]

    assert doors(leaf, before, behind) == [0.7]
    assert doors(leaf, before) == []  # nothing at its far end: a leaf or a cupboard that was moved


def test_the_leaf_of_a_moved_door_is_no_wall_where_it_stands_open() -> None:
    from samcloud.scan_cad.walls import without_moved_leaves

    along, z = (values.ravel() for values in np.meshgrid(np.arange(0.01, 1.0, 0.02), np.arange(0.22, 2.0, 0.05)))
    door = np.column_stack((np.full(len(z), 1.5), 0.3 + 0.7 * along, z, np.full(len(z), -1.5), 0.3 + 0.7 * along, z))
    through = np.column_stack((0.1 + 0.8 * along, np.full(len(z), 0.05), z, 0.1 + 0.8 * along, np.full(len(z), 0.95), z))  # where the open leaf stands
    walls = [((0.0, 0.3), (0.0, 1.0), (1.0, 0.0)), ((-1.0, 0.3), (0.0, 0.3), (0.0, 1.0)), ((-1.0, 1.0), (1.5, 1.0), (0.0, -1.0)), ((0.1, 0.45), (0.9, 0.45), (0.0, 1.0))]

    def left(*rays: np.ndarray) -> int:
        scan = _faced(walls, rays=np.vstack(rays))
        return len(without_moved_leaves(scan).walls)

    assert left(door, through) == 3
    assert left(door) == 4  # nobody looked through it: a wall beside the door
    assert left(through) == 4  # no door that moved


def test_a_moved_door_is_as_wide_as_its_frame_not_as_the_rays_beside_its_open_leaf() -> None:
    from samcloud.scan_cad.walls import _moved_leaves

    z = np.arange(0.01, 2.0, 0.02)

    def upright(a: tuple, b: tuple) -> np.ndarray:
        places = np.linspace(a, b, int(np.hypot(*np.subtract(b, a)) / 0.01) + 1)
        return np.column_stack((np.repeat(places, len(z), axis=0), np.tile(z, len(places)), np.full(len(places) * len(z), 103.0)))

    y, h = (values.ravel() for values in np.meshgrid(np.arange(0.41, 1.2, 0.02), np.arange(0.22, 2.0, 0.05)))
    rays = np.column_stack((np.full(len(y), 1.0), y, h, np.full(len(y), -1.5), y, h))
    leaf, before, behind = ((0.0, 0.2), (0.0, 1.2), (1.0, 0.0)), ((-1.0, 0.2), (1.5, 0.2), (0.0, 1.0)), ((-1.0, 1.2), (1.5, 1.2), (0.0, -1.0))
    closed, opened = upright((0.0, 0.2), (0.0, 1.2)) + (0, 0, 0, 3.0), upright((0.0, 0.32), (0.9, 0.34))  # hung with an offset: a false jamb inside the opening
    jambs = np.vstack((upright((-0.3, 0.2), (0.0, 0.2)), upright((-0.3, 1.2), (0.0, 1.2))))

    def width(*frames: np.ndarray) -> list:
        return [round(w, 2) for _, axis, w, _ in _moved_leaves(_faced([leaf, before, behind], rays=rays, frames=np.vstack(frames))) if abs(axis[1]) > 0.9]

    (narrow,) = width(closed)
    assert narrow <= 0.85  # no edge to be seen: as far as the rays pass
    assert width(closed, opened, jambs) == pytest.approx([1.0], abs=0.03)


def test_the_railing_of_a_flight_is_no_wall() -> None:
    from samcloud.scan_cad.evidence import without_railings

    def kept(low, top, more=()) -> list:
        rows = [(x, 0.0, z, 100.0) for x in np.arange(0.01, 1.2, 0.02) for z in np.arange(low(x), top(x), 0.02)]
        scan = _faced([((0.0, 0.0), (2.0, 0.0), (0.0, 1.0))], frames=np.asarray(rows + list(more)))
        return [(round(wall.start, 1), round(wall.end, 1)) for wall in without_railings(scan).walls]

    pier = [(x, 0.0, z, 100.0) for x in np.arange(1.21, 2.0, 0.02) for z in np.arange(0.0, 2.4, 0.02)]
    assert kept(lambda x: 1.4 - 0.8 * x, lambda x: 1.7 - 0.8 * x, pier) == [(1.2, 2.0)]  # the wall it ends at stays
    assert kept(lambda x: 0.0, lambda x: 1.7 - 0.8 * x, pier) == [(0.0, 2.0)]  # stands on the floor
    assert kept(lambda x: 0.9, lambda x: 1.7, pier) == [(0.0, 2.0)]  # seen between a cupboard and a shelf
    assert kept(lambda x: 1.4 - 0.8 * x, lambda x: 2.4, pier) == [(0.0, 2.0)]  # above a flight that hides its foot


def test_a_surface_that_climbs_over_the_seen_floor_is_no_wall() -> None:
    from samcloud.scan_cad.evidence import without_railings

    def stays(low, floor: float) -> bool:
        rows = [(x, 0.0, z, 100.0) for x in np.arange(0.01, 0.8, 0.02) for z in np.arange(low(x), 1.8, 0.02)]
        ground = np.asarray([(x, y) for x in np.arange(0.01, floor, 0.02) for y in np.arange(-0.2, 0.2, 0.02)]).reshape(-1, 2)
        return bool(without_railings(_faced([((0.0, 0.0), (0.8, 0.0), (0.0, 1.0))], frames=np.asarray(rows), floor=ground)).walls)

    assert not stays(lambda x: 1.0 + 0.65 * x, 0.8)
    assert stays(lambda x: 1.0 + 0.65 * x, 0.0)  # what hides its foot hides the floor too
    assert stays(lambda x: 1.0, 0.8)  # a level lower edge: a lintel, a counter
    assert stays(lambda x: 0.0, 0.8)


def test_no_wall_is_continued_over_floor_that_goes_through() -> None:
    from samcloud.scan_cad.evidence import without_open_floor

    span = {"center": (150.0, 0.0), "axis_angle": 0.0, "width": 150.0, "thickness": 20.0}  # drawn in centimetres
    wall = np.asarray([(x, 0.0, z, 100.0) for x in np.arange(1.66, 2.25, 0.02) for z in np.arange(0.0, 2.4, 0.05)])

    def closed(frames: np.ndarray, floor: np.ndarray) -> list:
        return [(round(item["center"][0]), round(item["width"])) for item in without_open_floor(_faced([], frames=frames, floor=floor), [span], 100.0)]

    floor = np.asarray([(x, y) for x in np.arange(0.5, 2.5, 0.02) for y in (-0.05, 0.0, 0.05)])
    assert closed(wall, floor) == [(195, 60)]  # only where the wall was measured
    assert closed(wall, floor[:0]) == [(150, 150)]  # hidden: the wall goes on
    assert closed(np.vstack((wall, wall - (0.9, 0, 0, 0))), floor) == [(150, 150)]  # floor right up to a surface


def test_the_head_of_a_stair_is_found_at_the_edge_of_the_floor(tmp_path) -> None:
    import laspy

    from samcloud.dxf.las_source import Frame
    from samcloud.scan_cad.evidence import stair_heads

    def heads(step: Polygon, floor: Polygon) -> list[Polygon]:
        rows = np.vstack((_sheet(step, -0.19), _sheet(floor, 0.0, 102)))
        las = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
        las.header.scales = [0.001] * 3
        las.x, las.y, las.z = rows[:, :3].T
        las.classification = rows[:, 3].astype(np.uint8)
        las.write(tmp_path / "level.las")
        return stair_heads(tmp_path / "level.las", Frame(np.zeros(3)), 0.0, _sheet(floor, 0.0, 102, 0.03)[:, :2])

    found = heads(box(0.0, 0.0, 0.25, 1.0), box(-2.0, -0.5, 0.0, 1.5))
    assert len(found) == 1 and found[0].symmetric_difference(box(0.0, 0.0, 1.2, 1.0)).area < 0.08
    assert heads(box(0.0, 0.0, 0.25, 1.0), box(-2.0, -0.5, 2.0, 1.5).difference(box(0.0, 0.0, 0.25, 1.0))) == []  # a groove in the floor
    assert heads(box(0.0, 0.0, 1.5, 1.5), box(-2.0, -0.5, 0.0, 1.5)) == []  # a sunken floor


def test_a_wall_at_the_edge_of_a_flight_is_a_contact() -> None:
    from samcloud.bim.shell_check import _beside

    steps = [box(k * 0.27, 0.0, (k + 1) * 0.27, 1.0) for k in range(10)]
    flight = shapely.union_all(steps)
    assert _beside(flight, steps, box(0.5, 0.8, 1.5, 1.0))  # over the ends of some treads
    assert not _beside(flight, steps, box(0.5, 0.0, 0.7, 1.0))  # across
    assert not _beside(flight, steps, box(0.5, 0.5, 0.7, 1.0))  # half across
    assert not _beside(flight, steps, box(0.5, 0.4, 0.7, 0.6))  # a post in the way
    one, other = box(0.5, 0.0, 0.7, 0.24), box(0.5, 0.76, 0.7, 1.0)
    assert _beside(flight, steps, one) and _beside(flight, steps, other) and not _beside(flight, steps, shapely.union_all([one, other]))  # no way left between them


def _hall(*walls: tuple, doors: tuple = (), next_flight: tuple | None = None):
    """Findings about a straight flight along x (0 to 2.7 m, 1 m wide, up to 2.0 m) between ``(x0, y0, x1, y1, base, top)`` walls;
    ``next_flight``: origin, treads and way along x of another one."""
    from samcloud.bim.shell_check import shell_findings

    flat = {f"W{k}": SimpleNamespace(length=1.0, storey_id="s", base_z=low, top_z=high, top_faces=(), footprint=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            for k, (x0, y0, x1, y1, low, high) in enumerate(walls)}
    flight = SimpleNamespace(origin=(0.0, 0.5, 0.0), tread_count=10, tread_length=0.27, riser_height=2.0 / 11, top_z=2.0)
    origin, count, way = next_flight or ((0.0, 0.0, 0.0), 1, 1.0)
    other = SimpleNamespace(origin=origin, tread_count=count, tread_length=0.27, riser_height=2.0 / 11, top_z=origin[2] + (count + 1) * 2.0 / 11)
    openings = {f"O{k}": SimpleNamespace(host_wall_id=host, corners=[(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (low, high)], z_min=low, z_max=high)
                for k, (host, x0, y0, x1, y1, low, high) in enumerate(doors)}
    geometry = SimpleNamespace(origin=(0.0, 0.0), walls=flat, openings=openings, spaces={}, slabs={}, ceilings={},
                               stairs={"S": SimpleNamespace(direction=(1.0, 0.0), normal=(0.0, 1.0), width=1.0, storey_id="s", flights=[flight])}
                               | ({"T": SimpleNamespace(direction=(way, 0.0), normal=(0.0, 1.0), width=1.0, storey_id="s", flights=[other])} if next_flight else {}))
    scene = SimpleNamespace(elements={}, storeys={"s": SimpleNamespace(name="EG", elevation=0.0)})
    return {(item["kind"], item["element"]): item["size"] for item in shell_findings(scene, geometry) if "stair" in item["kind"]}


def test_walls_that_close_a_flight_together_are_an_error() -> None:
    one, other = (1.2, 0.0, 1.4, 0.24, 0.0, 4.0), (1.2, 0.76, 1.4, 1.0, 0.0, 4.0)
    assert set(_hall(one)) == {("wall_beside_stair", "W0")}
    assert set(_hall(one, other)) == {("wall_in_stair", "W0"), ("wall_in_stair", "W1")}


def test_a_wall_of_the_storey_above_needs_head_room() -> None:
    along = (0.5, 0.4, 1.5, 0.6)  # its highest tread below: 0.95 to 1.1 m
    assert set(_hall((*along, 2.2, 4.0))) == {("wall_in_stair", "W0")}  # 1.1 m over the treads
    assert _hall((*along, 3.1, 5.0)) == {}


def test_what_stands_before_the_first_or_after_the_last_riser_is_reported() -> None:
    shaft = [(-1.0, -0.2, 4.0, 0.0, 0.0, 4.5), (-1.0, 1.0, 4.0, 1.2, 0.0, 4.5)]
    before, after = (-0.23, 0.0, -0.03, 1.0, 0.0, 2.5), (2.75, 0.0, 2.9, 1.0, 2.0, 4.5)
    assert _hall(*shaft) == {}
    assert _hall(*shaft, before) == {("stair_blocked", "W2"): 0.0}
    assert set(_hall(*shaft, after)) == {("stair_blocked", "W2")}
    assert _hall(*shaft, before, doors=(("W2", -0.23, 0.1, -0.03, 0.9, 0.0, 2.0),)) == {}  # a door in it
    assert set(_hall(*shaft, before, doors=(("W2", -0.23, 0.1, -0.03, 0.9, 0.9, 2.0),))) == {("stair_blocked", "W2")}  # a window
    assert _hall(shaft[0], before) == {}  # one gets on from the side
    assert ("stair_blocked", "W1") in _hall(shaft[0], before, next_flight=((-0.1, 1.5, -1.6), 9, 1.0))  # not over the side of another flight
    assert _hall(*shaft, (-0.23, 0.0, -0.03, 0.3, 0.0, 2.5)) == {}  # beside a stub
    assert _hall(*shaft, (-0.23, 0.0, -0.03, 1.0, 2.1, 2.5)) == {}  # a lintel
    assert _hall(*shaft, next_flight=((-0.25, 0.5, 2.0), 14, 1.0)) == {}  # the next flight in the well passes over the head
    assert _hall(*shaft, next_flight=((-1.0, 0.5, -2.7), 14, 1.0)) == {}  # the one below starts under the floor before the first riser
    assert _hall(*shaft, next_flight=((2.65, 0.5, -2.0), 10, -1.0)) == {}  # the one below ends 5 cm before the first riser


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_walking_line_is_smooth(name: str) -> None:
    from samcloud.dxf.stair_symbols import _walking_line

    rings = SHAPES[name]
    first = rings[0].intersection(LineString([(0.0, 0.01), (9.0, 0.01)]))  # all of them start on this line
    line = _walking_line(np.asarray(first.centroid.coords[0]), [np.asarray(ring.exterior.coords)[:-1] for ring in rings])
    steps = np.diff(line, axis=0)
    turn = np.degrees(np.diff(np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))))
    assert np.abs(turn).max() < 25.0 and turn[turn < 0].sum() > -35.0  # these stairs turn left
    whole = shapely.union_all(rings).buffer(0.02)
    assert whole.contains(LineString(line))


def test_the_railing_beyond_the_storey_cloud_comes_from_the_whole_scan(tmp_path) -> None:
    import laspy

    from samcloud.dxf.las_source import Frame
    from samcloud.scan_cad.stairs import with_all_railings

    def store(name: str, rows: np.ndarray) -> None:
        las = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
        las.header.scales = [0.001] * 3
        las.x, las.y, las.z = rows[:, :3].T
        las.classification = rows[:, 3].astype(np.uint8)
        las.write(tmp_path / name)

    rail = _upright(LineString([(0, 0), (1, 0)]), 3.1, 3.6, 107)
    store("classified.las", np.vstack((rail, rail - (0, 0, 0, 7), rail + (0, 0, 9, 0))))
    (tmp_path / "clouds.json").write_text(json.dumps({"source": str(tmp_path / "classified.las")}))
    own = LevelPoints(np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 2.9], [1.0, 0.0, 2.8]]), np.asarray([100, 105, 107], dtype=np.uint16), TOP)
    both = with_all_railings(own, tmp_path / "level_1.las", Frame(np.zeros(3)), 0.5, 1.0)
    assert len(both.xyz) == 2 + len(rail) and (both.codes == 107).sum() == len(rail) and both.xyz[2:, 2].min() == pytest.approx(2.6, abs=0.01)
    assert with_all_railings(own, tmp_path / "elsewhere" / "cloud.las", Frame(np.zeros(3)), 0.5, 1.0) is own


def test_what_hangs_over_the_steps_is_no_wall_on_them() -> None:
    from samcloud.scan_cad.evidence import _hangs

    def hangs(low: float) -> bool:
        rows = _upright(LineString([(0.0, 0.0), (1.0, 0.0)]), low, 2.4, 100)
        return _hangs(rows[:, 0], rows[:, 2], 1.0)

    assert not hangs(0.0) and hangs(0.6)


def test_a_ceiling_at_the_height_of_a_tread_does_not_prove_it() -> None:
    """The last step was not seen; the ceiling of the room beside, 3 cm lower, runs over the whole turn."""
    rings = _quarter()
    riser = TOP / (len(rings) + 1)
    seen = np.vstack((_flight(rings[:-1], riser), _floor(shapely.union_all(rings))))
    ceiling = _sheet(box(-2.5, 0.8, 1.0, 3.6), len(rings) * riser - 0.03, 101)

    def last(*rows: np.ndarray) -> tuple[list[int], Polygon]:
        (stair,), _ = _detect(np.vstack((seen, *rows)))
        return stair.evidence["treads_assumed"], stair.footprint

    assumed, shape = last(ceiling)
    assert len(rings) in assumed and shape.symmetric_difference(shapely.union_all(rings)).area < 0.35
    assert last(ceiling, _sheet(rings[-1], len(rings) * riser))[0] == []  # the tread stands out of the ceiling


def test_hidden_steps_end_at_the_wall_beside_them() -> None:
    """Under boards, but the wall of the well stands on their level, and behind it something is level at the same height."""
    rings = _quarter()
    riser = TOP / (len(rings) + 1)
    wide = [shapely.union_all([ring, box(-1.6, 1.62, -0.54, 2.62)]) if k >= len(rings) - 2 else ring for k, ring in enumerate(rings)]
    rows = _flight(wide, riser)
    rows[rows[:, 2] > (len(rings) - 2.5) * riser, 3] = 1  # another class
    wall = _upright(LineString([(-0.55, 1.62), (-0.55, 2.62)]), 0.0, 3.6, 100)
    (stair,), _ = _detect(np.vstack((rows, wall, _floor(shapely.union_all(rings)))))
    assert stair.footprint.bounds[0] == pytest.approx(-0.54, abs=0.08)


def test_a_wall_below_a_landing_ends_there() -> None:
    from samcloud.scan_cad.evidence import walls_end_below_stairs

    def below(*heights: float) -> list:
        """Walls across a landing at 1.5 m (x 0 to 2, y 0 to 1.2), seen up to ``heights``."""
        lines = [[(0.2, 0.3 + 0.5 * k), (1.8, 0.3 + 0.5 * k)] for k in range(len(heights))]
        frames = np.vstack([*(_upright(LineString(line), 0.02, top, 100)[:, :3] for line, top in zip(lines, heights)), _upright(LineString([(5, 5), (6, 5)]), 0.0, 2.4, 100)[:, :3]])
        stair = {"footprint": [[3, 0], [4, 0], [4, 1], [3, 1]], "start": [3, 0.5], "direction_deg": 0.0, "tread_depth_m": 0.27, "riser_height_m": 0.17, "from_z": 11.5, "waist_m": 0.2,
                 "landing": {"outline": [[0, 0], [2, 0], [2, 1.2], [0, 1.2]], "z": 11.5}}
        plan = SimpleNamespace(units_per_metre=1.0, floor_z=10.0, ceiling_z=12.5, stairs=[stair], walls=[SimpleNamespace(centreline=line, thickness_m=0.1) for line in lines])
        walls_end_below_stairs(plan, frames)
        return stair.get("walls_end_below", [])

    (found,) = below(1.3)
    assert found["plane"] == pytest.approx([0.0, 0.0, 11.3]) and Polygon(found["outlines"][0]).bounds == pytest.approx((0.2, 0.25, 1.8, 0.35), abs=0.09)
    assert below(2.4) == []  # it stands on the landing as well
    assert [len(item["outlines"]) for item in below(1.3, 2.4)] == [1]


@pytest.mark.parametrize("storey", [False, True])
def test_walls_below_a_landing_end_there_though_the_points_stop_right_above_it(storey: bool) -> None:
    from samcloud.scan_cad.evidence import walls_end_below_stairs

    def ends(top: float, height: float) -> bool:
        line = [(0.2, 0.5), (1.8, 0.5)]
        points = np.vstack((_upright(LineString(line), 0.02, top, 100)[:, :3], _upright(LineString([(5, 5), (6, 5)]), 0.0, 3.5, 100)[:, :3]))
        stair = {"footprint": [[3, 0], [4, 0], [4, 1], [3, 1]], "start": [3, 0.5], "direction_deg": 0.0, "tread_depth_m": 0.27, "riser_height_m": 0.17, "from_z": 12.3, "waist_m": 0.2,
                 "landing": {"outline": [[0, 0], [2, 0], [2, 1.2], [0, 1.2]], "z": 12.3}}
        plan = SimpleNamespace(units_per_metre=1.0, floor_z=10.0, ceiling_z=12.5, stairs=[stair], walls=[SimpleNamespace(centreline=line, thickness_m=0.1, height_m=height)])
        walls_end_below_stairs(plan, points[points[:, 2] < 2.5], SimpleNamespace(xyz=points, codes=np.full(len(points), 100)) if storey else None)
        return bool(stair.get("walls_end_below"))

    assert ends(2.1, 2.5)
    assert not ends(3.5, 3.7)  # it stands on the landing as well


def test_the_wall_over_a_door_below_a_landing_ends_there_too() -> None:
    from samcloud.scan_cad.evidence import walls_end_below_stairs

    lines = [[(0.2, 0.5), (0.8, 0.5)], [(1.5, 0.5), (1.9, 0.5)], [(0.2, 1.0), (0.8, 1.0)], [(1.5, 1.0), (1.9, 1.0)]]
    frames = np.vstack([_upright(LineString(line), 0.02, top, 100)[:, :3] for line, top in zip(lines, (1.3, 1.3, 2.4, 2.4))])
    stair = {"footprint": [[3, 0], [4, 0], [4, 1], [3, 1]], "start": [3, 0.5], "direction_deg": 0.0, "tread_depth_m": 0.27, "riser_height_m": 0.17, "from_z": 11.5, "waist_m": 0.2,
             "landing": {"outline": [[0, 0], [2, 0], [2, 1.2], [0, 1.2]], "z": 11.5}}
    plan = SimpleNamespace(units_per_metre=1.0, floor_z=10.0, ceiling_z=12.5, stairs=[stair], walls=[SimpleNamespace(centreline=line, thickness_m=0.1) for line in lines])
    walls_end_below_stairs(plan, frames)
    (found,) = stair["walls_end_below"]
    ending = shapely.union_all([Polygon(ring) for ring in found["outlines"]])
    assert ending.contains(Point(1.15, 0.5))  # over the door between the two walls that carry the landing
    assert not ending.intersects(LineString([(0.2, 1.0), (1.9, 1.0)]))  # the walls that stand on it as well, and over their door
