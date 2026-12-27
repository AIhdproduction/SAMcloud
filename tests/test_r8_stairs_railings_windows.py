# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stair flights with landing, soffit and railings in the scene / IFC; flights meeting the storey floors, railings along
void edges and windows through several storeys in the combined building."""

from __future__ import annotations

import ifcopenshell
import ifcopenshell.geom
import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from samcloud.bim.core.geometry.stairs import _flight_profile, compute_stair_geometry
from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.model import SlabElement, StairElement
from samcloud.bim.core.model.elements import FenceElement
from samcloud.bim.scene_builder import build_scene

from test_structure_ifc import FLOOR, U, _pts, _rect, _z, make_plan


def _dog_leg_plan():
    """The structure test plan with a dog-leg stair: flight 1 up along +y to a landing at +1.3 m, flight 2 back along -y;
    flight 2's measured foot lies 0.12 m above the landing (its first tread unseen) and must meet it."""
    plan = make_plan()
    landing = {"outline": _pts(_rect(6.0, 3.2, 8.0, 4.4)), "z": _z(1.3)}
    plan.stairs = [
        {"id": "ST001", "start": [6.5 * U, 1.0 * U], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 8, "riser_height_m": 0.1625,
         "tread_depth_m": 0.28, "from_z": _z(0.0), "to_z": _z(1.3), "footprint": _pts(_rect(6.0, 1.0, 7.0, 2.96)), "confidence": 0.8,
         "evidence": {"split_from_cluster": 5000}, "waist_m": 0.2, "waist_measured": True,
         "railings": [{"side": "left", "height_m": 0.95, "measured": True}], "landing": landing},
        {"id": "ST002", "start": [7.5 * U, 3.2 * U], "direction_deg": -90.0, "width_m": 1.0, "riser_count": 7, "riser_height_m": 0.1625,
         "tread_depth_m": 0.28, "from_z": _z(1.42), "to_z": _z(2.6), "footprint": _pts(_rect(7.0, 1.52, 8.0, 3.2)), "confidence": 0.8,
         "evidence": {"split_from_cluster": 5000}, "waist_m": 0.18, "waist_measured": False,
         "railings": [{"side": "right", "height_m": 1.0, "measured": False}], "landing": None},
    ]
    return plan


def test_dog_leg_stair_gives_flights_landing_soffit_and_railings_in_the_ifc(tmp_path) -> None:
    scene = build_scene(_dog_leg_plan())
    stairs = sorted((e for e in scene.elements.values() if isinstance(e, StairElement)), key=lambda e: e.params.base_offset)
    assert len(stairs) == 2
    landing_z = FLOOR + 1.3
    second = compute_stair_geometry(stairs[1], FLOOR)
    assert second.base_z == pytest.approx(landing_z, abs=1e-6)  # snapped onto the landing it starts at
    assert second.top_z == pytest.approx(FLOOR + 2.6, abs=1e-6)
    landings = [e for e in scene.elements.values() if isinstance(e, SlabElement) and e.predefined_type == "LANDING"]
    assert len(landings) == 1 and landings[0].params.top_elevation == pytest.approx(landing_z)
    assert landings[0].params.thickness == pytest.approx(0.2)  # the measured waist of the flight arriving at it
    railings = [e for e in scene.elements.values() if isinstance(e, FenceElement)]
    assert sorted((r.param_origin["height"].value, r.params.height) for r in railings) == [("assumed", 1.0), ("measured", 0.95)]
    assert stairs[0].properties["SoffitWaist"].origin.value == "measured"
    path = tmp_path / "stairs.ifc"
    result = write_ifc(scene, path)
    assert not [w for w in result.warnings if "differs from the storey height" in w]  # flights of one stair rise part of it
    model = ifcopenshell.open(str(path))
    assert len(model.by_type("IfcStairFlight")) == 2 and len(model.by_type("IfcRailing")) == 2
    assert not model.by_type("IfcMapConversion")  # indoor railings are no survey data: the file stays unreferenced
    for railing in model.by_type("IfcRailing"):
        assert railing.ContainedInStructure[0].RelatingStructure.is_a("IfcBuildingStorey")
    assert {slab.PredefinedType for slab in model.by_type("IfcSlab")} >= {"LANDING", "FLOOR"}
    from samcloud.bim.core.qa.validate import reimport_check

    assert not [item for item in reimport_check(model, scene) if item.check == "count"]  # the landing is a slab of the scene and of the file


def test_flight_with_a_waist_has_a_soffit_parallel_to_the_pitch() -> None:
    riser, tread, waist = 0.18, 0.27, 0.2
    solid = Polygon(_flight_profile(9, riser, tread))
    slab = Polygon(_flight_profile(9, riser, tread, waist))
    assert slab.is_valid and slab.area < 0.6 * solid.area
    pitch = riser / tread
    drop = waist * np.sqrt(1 + pitch * pitch)
    run = 8 * tread
    # the underside at mid-run lies the waist below the nosing line
    underside = min(z for s, z in slab.exterior.coords if abs(s - run) < 1e-9)
    assert underside == pytest.approx(9 * riser - drop, abs=1e-9)


def _two_storey_scene(window_storeys: dict[int, tuple[float, float]]):
    """Two storeys (floors 0 / 3.0, walls 2.7 high), one facade wall each along y = 0; windows (sill, height) per storey."""
    from samcloud.bim.core.model import Scene
    from samcloud.bim.core.model.elements import OpeningElement, OpeningParams, SlabParams, WallElement, WallParams, WindowElement, WindowParams
    from samcloud.bim.core.model.scene import Storey

    scene = Scene()
    for index, floor in enumerate((0.0, 3.0)):
        storey = Storey(id=f"s{index}", name=str(index + 1), elevation=floor, height=2.7)
        scene.storeys[storey.id] = storey
        scene.add(WallElement(id=f"wall{index}", name="facade", storey_id=storey.id,
                              params=WallParams(start=(0.0, 0.0), end=(6.0, 0.0), thickness=0.3, height=2.7)))
        scene.add(SlabElement(id=f"slab{index}", name="slab", storey_id=storey.id,
                              params=SlabParams(outline=[(-0.15, -0.15), (6.15, -0.15), (6.15, 4.0), (-0.15, 4.0)], thickness=0.2, top_elevation=floor)))
        if index in window_storeys:
            sill, height = window_storeys[index]
            scene.add(OpeningElement(id=f"op{index}", name="opening", storey_id=storey.id,
                                     params=OpeningParams(host_wall_id=f"wall{index}", position_along_axis=3.0 + 0.04 * index, width=1.2, height=height, sill_height=sill)))
            scene.add(WindowElement(id=f"win{index}", name=f"window {index + 1}", storey_id=storey.id, params=WindowParams(opening_id=f"op{index}")))
    return scene


def test_window_band_through_two_storeys_becomes_one_window(tmp_path) -> None:
    from samcloud.bim.building_export import merge_storey_windows

    scene = _two_storey_scene({0: (1.0, 1.7), 1: (0.1, 2.0)})  # 1.0 .. 2.7 below, 3.1 .. 5.1 above
    merged = merge_storey_windows(scene)
    assert merged == [{"window": "window 1", "storeys": ["1", "2"], "bottom_m": 1.0, "top_m": 5.1}]
    assert "win1" not in scene.elements and "op1" in scene.elements  # the upper opening stays as the void in its wall
    assert scene.elements["op0"].params.height == pytest.approx(4.1)
    upper_slab = Polygon(scene.elements["slab1"].params.outline, scene.elements["slab1"].params.openings)
    assert upper_slab.area == pytest.approx(6.3 * 4.15 - 1.2 * 0.35, abs=1e-6)  # notch where the window passes the slab
    path = tmp_path / "band.ifc"
    result = write_ifc(scene, path)
    assert not [w for w in result.warnings if "above the wall top" in w]
    model = ifcopenshell.open(str(path))
    assert len(model.by_type("IfcWindow")) == 1 and len(model.by_type("IfcOpeningElement")) == 2
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    verts = np.array(ifcopenshell.geom.create_shape(settings, model.by_type("IfcWindow")[0]).geometry.verts).reshape(-1, 3)
    assert verts[:, 2].min() == pytest.approx(1.0, abs=0.01) and verts[:, 2].max() == pytest.approx(5.1, abs=0.01)


def test_separate_windows_of_two_storeys_stay_apart() -> None:
    from samcloud.bim.building_export import merge_storey_windows

    scene = _two_storey_scene({0: (0.9, 1.2), 1: (0.9, 1.2)})  # ordinary windows: neither reaches the slab
    assert merge_storey_windows(scene) == []
    assert "win0" in scene.elements and "win1" in scene.elements


def test_flights_meet_the_storey_floor_and_voids_get_railings() -> None:
    """A flight whose last tread was unseen ends 0.15 m below the next floor: the combined building moves its top onto it.
    The void through both storeys gets railings at the upper floor along its free edges (no walls there)."""
    from samcloud.bim.building_export import align_void_openings, connect_stairs_to_storeys
    from samcloud.bim.core.model.elements import StairParams
    from test_structure_building import _stack_scene, _void_cloud

    floors, ceilings = [0.0, 2.95, 5.85], [2.6, 5.55, 8.4]
    shaft = [(2.0, 1.0), (4.0, 1.0), (4.0, 3.0), (2.0, 3.0)]
    scene = _stack_scene(floors, ceilings, holes={0: shaft})
    scene.add(StairElement(id="st", name="flight", storey_id="s0", params=StairParams(
        start=(2.2, 1.2), direction=90.0, width=0.4, step_count=16, riser_height=0.175, tread_length=0.1)))
    assert connect_stairs_to_storeys(scene) == 1
    top = compute_stair_geometry(scene.elements["st"], 0.0).top_z
    assert top == pytest.approx(2.95, abs=1e-9)
    report = align_void_openings(scene, *_void_cloud(floors, ceilings, {0, 1, 2}), (102, 1, 105))
    railings = report[0]["railings"]
    assert {item["storey"] for item in railings} == {"2", "3"}
    assert all(item["origin"] == "assumed" and item["height_m"] == 1.0 for item in railings)
    on_three = sum(item["length_m"] for item in railings if item["storey"] == "3")
    assert on_three == pytest.approx(8.0, abs=0.01)  # no wall and no stair at the top floor: the whole void edge
    on_two = sum(item["length_m"] for item in railings if item["storey"] == "2")
    assert on_two < 8.0  # the flight arriving at floor 2 keeps its way free


@pytest.mark.parametrize(("case", "risers"), [("free", 16), ("wall", 16), ("wide treads", 16), ("raised room", 14), ("lower flight", 14), ("drawn treads", 14)])
def test_a_flight_whose_first_steps_were_hidden_stands_on_the_floor(case: str, risers: int) -> None:
    from samcloud.bim.building_export import connect_stairs_to_storeys
    from samcloud.bim.core.model import SpaceElement, WallElement
    from samcloud.bim.core.model.elements import PropertyValue, SpaceParams, StairParams, WallParams
    from test_structure_building import _stack_scene

    scene = _stack_scene([0.0, 2.8], [2.6, 5.4], holes={})
    flight = StairParams(start=(2.0, 1.5), direction=0.0, width=0.9, step_count=14, riser_height=0.175, tread_length=0.33 if case == "wide treads" else 0.27, base_offset=0.35)
    scene.add(StairElement(id="st", name="flight", storey_id="s0", params=flight))
    if case == "wall":
        scene.add(WallElement(id="w", name="w", storey_id="s0", params=WallParams(start=(1.8, 0.5), end=(1.8, 3.0), thickness=0.2, height=2.6)))
    elif case == "raised room":
        scene.add(SpaceElement(id="room", name="room", storey_id="s0", params=SpaceParams(outline=[(0, 0), (4, 0), (4, 3), (0, 3)]),
                               properties={"MeasuredFloorOffset": PropertyValue(value=0.34, value_type="number")}))
    elif case == "lower flight":
        scene.add(StairElement(id="low", name="low", storey_id="s0", params=flight.model_copy(update={
            "start": (1.0, 1.0), "direction": 90.0, "step_count": 2, "base_offset": 0.0, "flights": []})))
    elif case == "drawn treads":  # every tread has its place: no step is added below them
        treads = [[(2 + 0.27 * i, 1), (2.27 + 0.27 * i, 1), (2.27 + 0.27 * i, 2), (2 + 0.27 * i, 2)] for i in range(13)]
        scene.elements["st"] = scene.elements["st"].model_copy(update={"params": flight.model_copy(update={"treads": treads})})
    connect_stairs_to_storeys(scene)
    params = scene.elements["st"].params
    assert params.step_count == risers and params.base_offset + params.step_count * params.riser_height == pytest.approx(2.8)
    assert params.base_offset == pytest.approx(0.0 if risers == 16 else 0.35)
    assert params.start[0] == pytest.approx(2.0 - 2 * 0.27 if case == "free" else 2.0)
    assert params.start[0] + params.tread_length * (risers - 1) == pytest.approx(2.0 + flight.tread_length * 13)  # the top stays


@pytest.mark.parametrize(("gap", "railed"), [(0.05, False), (0.18, True), (0.22, True)], ids=["along the flight", "strip of floor", "wider strip"])
def test_void_edge_beside_a_flight_gets_a_railing_unless_it_is_the_flight_edge(gap: float, railed: bool) -> None:
    """The way onto a flight stays free at its ends; beside it a strip of floor with a drop behind needs the railing (no 1 cm switch at 0.20 m)."""
    from samcloud.bim.building_export import _void_railings
    from samcloud.bim.core.model.elements import StairParams
    from test_structure_building import _stack_scene

    scene = _stack_scene([0.0, 2.95], [2.6, 5.55], holes={})
    storey = max(scene.storeys.values(), key=lambda item: item.elevation)
    scene.add(StairElement(id="up", name="flight", storey_id=storey.id, params=StairParams(
        start=(2.0, 1.5), direction=0.0, width=1.0, step_count=16, riser_height=0.175, tread_length=0.125)))  # x 2..4, y 1..2
    void = Polygon([(1.0, 2.0 + gap), (4.0, 2.0 + gap), (4.0, 4.0), (1.0, 4.0)])
    railings = _void_railings(scene, void, storey, np.zeros((0, 3)), np.zeros(0, int))
    beside = LineString([(2.5, 2.0 + gap), (3.5, 2.0 + gap)])
    covered = sum(beside.intersection(LineString([point[:2] for point in item.params.axis]).buffer(0.01)).length for item in railings)
    assert covered == pytest.approx(1.0 if railed else 0.0, abs=0.01)


# --- P3b: floor-to-ceiling glass bands per storey (points-only openings) -----------------------------------------------


def _glass_band(grids, u0: float, u1: float, *, door: int = 0) -> None:
    """Glass from the floor to the ceiling at u0..u1: no wall points, window-class frame posts on both jambs over the full
    height, the glass between them returns only a few points at the head."""
    from test_openings3d_evidence_rules import _cells

    band = _cells(u0, u1)
    grids["wall"][_cells(0.1, 2.45), band] = 0
    grids["win"][_cells(0.0, 2.5), _cells(u0, u0 + 0.1)] = 15  # dense frame returns (real bands: ~5 window points per cell overall)
    grids["win"][_cells(0.0, 2.5), _cells(u1 - 0.15, u1)] = 15
    grids["win"][_cells(2.35, 2.45), band] = 2
    if door:
        grids["door"][_cells(0.1, 2.1), band] = door


def test_floor_to_ceiling_glass_band_is_a_window_not_a_passage() -> None:
    """Rejection path before: the band reached the floor (sill outside the window range) and its glass gave no dense glazing
    box, so it became a passage (and the classifier dropped it); its window-class frame posts make it a window now."""
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.evidence import build_line_evidence
    from samcloud.bim.openings3d.pointsonly import detect_point_openings
    from test_openings3d_evidence_rules import _finish, _grids, _line

    config = load_openings_config()
    grids = _grids(6.0)
    _glass_band(grids, 2.0, 3.2)
    items = detect_point_openings(build_line_evidence(_line(6.0), _finish(grids), None, config), config)
    assert [(item["kind"], round(item["u0"], 1), round(item["u1"], 1)) for item in items] == [("window", 2.0, 3.2)]
    assert items[0]["v0"] <= 0.15 and items[0]["v1"] >= 2.3
    old = load_openings_config(overrides={"points_only": {"glazed_jamb_cover": 0.0}})
    assert [item["kind"] for item in detect_point_openings(build_line_evidence(_line(6.0), _finish(_glass_band_grids()), None, old), old)] == ["passage"]
    # a glazed door: door-class leaf points dominate, it stays a door / passage
    grids = _grids(6.0)
    _glass_band(grids, 2.0, 3.2, door=3)
    assert "window" not in [item["kind"] for item in detect_point_openings(build_line_evidence(_line(6.0), _finish(grids), None, config), config)]


def _glass_band_grids():
    from test_openings3d_evidence_rules import _grids

    grids = _grids(6.0)
    _glass_band(grids, 2.0, 3.2)
    return grids


def test_wall_line_continues_over_a_glass_band_beyond_its_end() -> None:
    """The plan wall stops where the glass begins: the probe strip beyond its end finds the band (window-class points) and the
    line continues over it, up to the crossing wall at the corner; a line without glass beyond its ends stays as it was."""
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.points import extend_over_glazing, glazing_strips
    from test_openings3d_evidence_rules import _line

    config = load_openings_config()
    cell = 0.05
    facade = _line(4.0)  # x 0..4 at y 0; the glass runs on from x 4.0 to 5.0, the crossing wall stands at x 5.1
    corner = WallLineAt(5.1)
    plain = _line(3.0, identifier="L9", y=3.0)
    strips = {strip.id: strip for strip in glazing_strips([facade, corner, plain], config)}
    assert strips["L1>"].length_m == pytest.approx(1.0)  # stops at the crossing wall's face (5.1 - 0.1)
    assert strips["L9>"].length_m == pytest.approx(1.5) and "L1<" in strips
    nv = 50
    grids = {}
    for line in (facade, plain, *strips.values()):
        nu = int(round(line.length_m / cell))
        grids[line.id] = {name: np.zeros((nv, nu), np.int32) for name in ("wall", "win", "door", "other", "any")}
    end = grids["L1>"]["win"]
    end[:, 0:2] = 15  # frame post at the wall end
    end[:, 17:19] = 15  # frame post at the corner
    end[46:48, :] = 2  # head rail: two rows of glass returns along the band
    before = {name: grid.copy() for name, grid in grids["L9"].items()}
    lines = extend_over_glazing([facade, plain], grids, config)
    assert lines[1] is plain and all(np.array_equal(grids["L9"][name], before[name]) for name in before)
    assert lines[0].length_m == pytest.approx(5.0) and lines[0].pad_end_m == pytest.approx(1.0)
    assert grids["L1"]["win"].shape == (nv, 100) and grids["L1"]["win"][:, 80:82].sum() > 0
    assert not {"L1<", "L1>", "L9<", "L9>"} & set(grids)  # the probe grids are used up


def WallLineAt(x: float):
    """A wall line crossing the facade at ``x`` (running along +y, 0.2 m thick)."""
    from samcloud.bim.openings3d.walls import WallLine

    return WallLine("X1", ("X1",), np.array([x, -1.0]), np.array([0.0, 1.0]), np.array([-1.0, 0.0]), 4.0, 4.0, 0.2, "exterior")


def test_corner_glass_band_seen_end_on_gives_no_extension() -> None:
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.points import extend_over_glazing
    from test_openings3d_evidence_rules import _line

    config = load_openings_config()
    line = _line(4.0)
    grids = {"L1": {name: np.zeros((50, 80), np.int32) for name in ("wall", "win", "door", "other", "any")},
             "L1>": {name: np.zeros((50, 30), np.int32) for name in ("wall", "win", "door", "other", "any")}}
    grids["L1>"]["win"][:, 0:3] = 5  # 0.15 m of glass: the crossing band's thickness, seen end-on
    assert extend_over_glazing([line], grids, config) == [line]


def test_corner_window_band_pieces_of_different_width_merge() -> None:
    """Each storey sees the band trimmed differently (occlusion): pieces overlapping by most of the narrower one merge."""
    from samcloud.bim.building_export import merge_storey_windows

    scene = _two_storey_scene({0: (0.4, 2.3), 1: (0.1, 2.4)})
    scene.elements["op1"] = scene.elements["op1"].model_copy(update={"params": scene.elements["op1"].params.model_copy(update={"width": 0.85, "position_along_axis": 2.85})})
    assert [item["storeys"] for item in merge_storey_windows(scene)] == [["1", "2"]]


def test_few_window_points_in_a_floor_to_ceiling_hole_keep_it_a_passage() -> None:
    """Stray glass returns (2 posts of a few points) are no window band: minimum count and density of window points."""
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.evidence import build_line_evidence
    from samcloud.bim.openings3d.pointsonly import detect_point_openings
    from test_openings3d_evidence_rules import _cells, _finish, _grids, _line

    config = load_openings_config()
    grids = _grids(6.0)
    grids["wall"][_cells(0.1, 2.45), _cells(2.0, 3.2)] = 0
    grids["win"][_cells(0.0, 2.5), _cells(2.0, 2.05)] = 0
    grids["win"][_cells(0.2, 2.4), _cells(2.0, 2.05)] = 1  # a thin, sparse "post": 40 points, full height
    items = detect_point_openings(build_line_evidence(_line(6.0), _finish(grids), None, config), config)
    assert [item["kind"] for item in items] == ["passage"]


def test_sill_to_ceiling_glass_is_left_to_the_window_rules() -> None:
    """The floor-to-ceiling rule needs the hole to start at the floor; a hole from a 0.9 m sill to the ceiling is judged by the
    ordinary window rules (here a window from the sill)."""
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.evidence import build_line_evidence
    from samcloud.bim.openings3d.pointsonly import _glazed_jambs
    from test_openings3d_evidence_rules import _finish, _grids, _line

    config = load_openings_config()
    grids = _finish(_glass_band_grids())
    ev = build_line_evidence(_line(6.0), grids, None, config)
    window = {name: array.T for name, array in ev.grids.items()}
    floor = {"u0": 40, "u1": 64, "v0": 2, "v1": 48}
    sill = {**floor, "v0": 18}
    counts = {"win": int(window["win"][38:66].sum()), "door": 0}
    assert _glazed_jambs(window, floor, counts, config)
    assert not _glazed_jambs(window, sill, counts, config)
    assert not _glazed_jambs(window, {**floor, "u1": 40 + 60}, counts, config)  # 3 m: wider than one window band


def test_wall_end_at_a_door_jamb_with_cabinet_and_window_noise_behind_is_not_continued() -> None:
    """Beyond a wall end at a door jamb the probe strip runs into the room: a cabinet (other class) and a few window-class
    returns (a window behind, a mirror) there must not continue the wall line."""
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.points import extend_over_glazing
    from test_openings3d_evidence_rules import _line

    config = load_openings_config()
    line = _line(4.0)
    names = ("wall", "win", "door", "other", "any")
    grids = {"L1": {name: np.zeros((50, 80), np.int32) for name in names}, "L1>": {name: np.zeros((50, 30), np.int32) for name in names}}
    strip = grids["L1>"]
    strip["other"][0:40, 2:20] = 6  # a cabinet in the band
    strip["win"][10:40, 0:12] = 3  # window-class noise on it
    assert extend_over_glazing([line], grids, config) == [line]
    sparse = {"L1": {name: np.zeros((50, 80), np.int32) for name in names}, "L1>": {name: np.zeros((50, 30), np.int32) for name in names}}
    sparse["L1>"]["win"][::9, 0:12] = 1  # scattered single returns: no column with two window cells in a row of the band
    sparse["L1>"]["win"][:, 0] = 0
    assert extend_over_glazing([line], sparse, config) == [line]


def test_glazed_continuation_promotes_only_windows_beyond_the_voted_stretch() -> None:
    """Full mode: a window inside the photo-voted stretch of a continued line is not promoted again from points alone."""
    from samcloud.bim.openings3d.detect import Detection
    from samcloud.bim.openings3d.strongpoints import promote_strong_windows
    from test_openings3d_strongpoints import _glazed

    evidence, plan, config = _glazed(10.0)  # a strong window hole at u 1.0..2.6 of a 4 m line
    assert promote_strong_windows({evidence.line.id: evidence}, Detection([], [], []), plan, config, {evidence.line.id: (0.0, 4.0)}) == 0
    assert promote_strong_windows({evidence.line.id: evidence}, Detection([], [], []), plan, config, {evidence.line.id: (0.0, 2.0)}) == 1


# --- P9: floors and ceilings have no holes except over a stair ---------------------------------------------------------


def _ceiling_and_slab_holes(scene):
    from shapely.ops import unary_union

    from samcloud.bim.core.model import CeilingElement

    ceilings = unary_union([Polygon(e.params.outline) for e in scene.elements.values() if isinstance(e, CeilingElement)])
    slab = next(e for e in scene.elements.values() if isinstance(e, SlabElement))
    footprint = Polygon(slab.params.outline)  # the storey outline, openings included
    holes = [Polygon(ring) for part in getattr(ceilings, "geoms", [ceilings]) for ring in part.interiors if Polygon(ring).area > 0.01]
    return holes, footprint.difference(ceilings).area, slab.params.openings


def test_ceiling_and_floor_with_a_points_gap_stay_closed() -> None:
    """A 3 m2 pocket the rooms do not cover (no points there: a unscanned closet behind the partition) is no hole: the
    ceiling closes over it and the floor slab runs through."""
    from test_bim_scene_builder import _rect as rect, make_plan as room_plan

    plan = room_plan()
    # the bedroom misses a 1.5 x 2 m pocket in its middle (points gap): a hole in its outline
    plan.rooms[1].polygon = {"exterior": rect(4.1, 0.15, 7.85, 4.85), "holes": [rect(5.0, 1.5, 6.5, 3.5)]}
    holes, uncovered, slab_openings = _ceiling_and_slab_holes(build_scene(plan))
    assert holes == [] and uncovered == pytest.approx(0.0, abs=0.05)
    assert slab_openings == []


def test_floor_and_ceiling_keep_the_opening_over_a_stair() -> None:
    """The same pocket with a measured stair in it is a real stair opening in the ceiling; the floor it stands on is closed."""
    from test_bim_scene_builder import _rect as rect, make_plan as room_plan

    plan = room_plan()
    plan.rooms[1].polygon = {"exterior": rect(4.1, 0.15, 7.85, 4.85), "holes": [rect(5.0, 1.5, 6.5, 3.5)]}
    plan.stairs = [{"id": "ST001", "start": [5.75, 1.6], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 10, "riser_height_m": 0.17,
                    "tread_depth_m": 0.2, "from_z": plan.floor_z, "to_z": plan.floor_z + 1.7, "footprint": rect(5.25, 1.6, 6.25, 3.4), "confidence": 0.8}]
    holes, uncovered, slab_openings = _ceiling_and_slab_holes(build_scene(plan))
    assert uncovered == pytest.approx(3.0, abs=0.3)  # the ceiling is open over the stair pocket
    assert slab_openings == []  # the stair stands on this floor: closed (open over one from below, see the ground-floor test)


def test_two_plane_ceiling_keeps_its_small_split_parts() -> None:
    """A sliver of a two-plane ceiling (too small for a plane of its own) joins the neighbouring piece instead of leaving a hole."""
    from samcloud.bim.plan_model import PlanRoom
    from samcloud.bim.structure_scene import room_ceiling_pieces

    from shapely.geometry import box
    from shapely.ops import unary_union

    room = PlanRoom("R1", "Attic", {"exterior": [[0, 0], [4, 0], [4, 3], [0, 3]], "holes": []}, 12.0, [1.0, 1.5])
    room.ceiling_source, room.ceiling_z = "planes", 2.5
    room.ceiling_planes = [[0.5, 0.0, 1.5], [-0.5, 0.0, 3.5]]  # gable: the planes meet at x = 2
    # a 4 cm2-scale nub of the left room part reaches 0.2 m over the ridge (cut off from the right part)
    shell = unary_union([box(0, 0, 2, 3), box(1.5, 0, 2.2, 0.2), box(1.5, 2.5, 4, 3)])
    pieces = room_ceiling_pieces(room, 1.0, 2.5, shell)
    assert len(pieces) == 2
    assert sum(piece[0].area for piece in pieces) == pytest.approx(shell.area)


def test_wall_ending_inside_the_ceiling_layer_is_covered_not_cut_out() -> None:
    """The rooms' measured ceilings lie 3 cm below the storey height the walls reach: the walls end at the ceiling underside
    and the ceilings cover them (before, every wall top stayed uncovered: pits over the walls, open from above)."""
    from shapely.ops import unary_union

    from samcloud.bim.core.model import CeilingElement
    from test_bim_scene_builder import CEILING_Z, make_plan as room_plan

    plan = room_plan()
    for room in plan.rooms:
        room.ceiling_z, room.ceiling_source = CEILING_Z - 0.03, "points"
    scene = build_scene(plan)
    build = scene.derived["samcloud_build"]
    ceilings = unary_union([Polygon(e.params.outline) for e in scene.elements.values() if isinstance(e, CeilingElement)])
    slab = next(e for e in scene.elements.values() if isinstance(e, SlabElement))
    assert Polygon(slab.params.outline).difference(ceilings).area == pytest.approx(0.0, abs=0.01)
    assert build["walls_capped_to_ceiling"] > 0 and build["ceiling_wall_overlap_max_m2"] <= 1e-4


def _walls_by_name(scene):
    from samcloud.bim.core.model.elements import WallElement

    return {e.name: e for e in scene.elements.values() if isinstance(e, WallElement)}


def _lowered_ceilings(drops):
    from test_bim_scene_builder import CEILING_Z, make_plan as room_plan

    plan = room_plan()
    for room, drop in zip(plan.rooms, drops):
        room.ceiling_z, room.ceiling_source = CEILING_Z - drop, "points"
    return plan


def test_capping_keeps_walls_reaching_above_the_ceiling_layer_and_walls_with_an_opening_to_their_head() -> None:
    from test_bim_scene_builder import CEILING_Z, FLOOR_Z
    from samcloud.bim.plan_model import PlanOpening

    storey = CEILING_Z - FLOOR_Z
    # 0.2 m below the walls: more than the ceiling thickness (0.10): the walls stand above the ceiling layer, none is cut
    scene = build_scene(_lowered_ceilings((0.2, 0.2)))
    assert scene.derived["samcloud_build"]["walls_capped_to_ceiling"] == 0
    assert all(wall.params.height == pytest.approx(storey) for wall in _walls_by_name(scene).values())
    # 3 cm below: walls are cut to the ceilings, except the partition with a passage up to its head
    plan = _lowered_ceilings((0.03, 0.03))
    plan.openings.append(PlanOpening("O009", "passage", [4.0, 1.0], 0.8, 1.5707963267948966, 0.2, host_wall_id="W005", sill_m=0.0, head_m=storey))
    walls = _walls_by_name(build_scene(plan))
    partition = next(wall for wall in walls.values() if wall.params.thickness == pytest.approx(0.2))
    assert partition.params.height == pytest.approx(storey)
    assert sorted(round(wall.params.height, 3) for wall in walls.values() if wall is not partition) == [round(storey - 0.03, 3)] * (len(walls) - 1)


def test_wall_between_two_ceilings_ends_under_the_lower_one() -> None:
    from test_bim_scene_builder import CEILING_Z, FLOOR_Z

    scene = build_scene(_lowered_ceilings((0.03, 0.08)))
    partition = next(wall for wall in _walls_by_name(scene).values() if wall.params.thickness == pytest.approx(0.2))
    assert partition.params.height == pytest.approx(CEILING_Z - FLOOR_Z - 0.08)
    assert scene.derived["samcloud_build"]["ceiling_wall_overlap_max_m2"] <= 1e-4


def test_upper_floor_keeps_the_opening_where_the_stair_from_below_arrives() -> None:
    """The stair of the lower level ends at the upper floor; the upper level's own plan has no stair there, but its floor
    stays open over the arriving stair (and is closed without that knowledge)."""
    from samcloud.bim.building_export import stairs_arriving_at
    from test_bim_scene_builder import CEILING_Z, FLOOR_Z, _rect as rect, make_plan as room_plan

    lower, upper = room_plan(), room_plan()
    lower.level_id, upper.level_id = "level_1", "level_2"
    rise = CEILING_Z - FLOOR_Z + 0.3
    upper.floor_z, upper.ceiling_z = FLOOR_Z + rise, CEILING_Z + rise
    lower.stairs = [{"id": "ST001", "start": [5.75, 1.6], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 16, "riser_height_m": rise / 16,
                     "tread_depth_m": 0.11, "from_z": FLOOR_Z, "to_z": FLOOR_Z + rise, "footprint": rect(5.25, 1.6, 6.25, 3.4), "confidence": 0.8}]
    upper.rooms[1].polygon = {"exterior": rect(4.1, 0.15, 7.85, 4.85), "holes": [rect(5.0, 1.5, 6.5, 3.5)]}
    arriving = stairs_arriving_at(upper, [lower, upper])
    assert [stair["id"] for stair in arriving] == ["ST001"] and stairs_arriving_at(lower, [lower, upper]) == []
    _, _, kept = _ceiling_and_slab_holes(build_scene(upper, arriving_stairs=arriving))
    assert len(kept) == 1 and Polygon(kept[0]).area == pytest.approx(3.0, abs=0.3)
    assert _ceiling_and_slab_holes(build_scene(upper))[2] == []


def test_ground_floor_is_closed_under_a_rising_stair_and_open_over_one_from_below() -> None:
    """Points missing under a stair that stands on the floor are no opening; the same gap stays open when the stair comes up
    through the floor. The ceiling stays open over the level's own stair either way."""
    from shapely.ops import unary_union

    from samcloud.bim.core.model import CeilingElement
    from test_bim_scene_builder import CEILING_Z, FLOOR_Z, _rect as rect, make_plan as room_plan

    for start, holes in ((FLOOR_Z, 0), (FLOOR_Z + 0.1, 0), (FLOOR_Z - 1.4, 1)):
        plan = room_plan()
        plan.rooms[1].polygon = {"exterior": rect(4.1, 0.15, 7.85, 4.85), "holes": [rect(5.0, 1.5, 6.5, 3.5)]}
        plan.stairs = [{"id": "ST001", "start": [5.75, 1.6], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 8, "riser_height_m": 0.17,
                        "tread_depth_m": 0.25, "from_z": start, "to_z": CEILING_Z, "footprint": rect(5.25, 1.6, 6.25, 3.4), "confidence": 0.8}]
        scene = build_scene(plan)
        assert len(_ceiling_and_slab_holes(scene)[2]) == holes
        assert len(scene.derived["samcloud_stair_pockets"]) == 1  # the building export still finds the shaft
        ceilings = unary_union([Polygon(e.params.outline) for e in scene.elements.values() if isinstance(e, CeilingElement)])
        assert not ceilings.contains(Polygon(rect(5.5, 2.0, 6.0, 3.0)))


def test_broken_stair_footprint_does_not_stop_the_scene() -> None:
    from samcloud.bim.scene_builder import _stair_voids
    from test_bim_scene_builder import _rect as rect, make_plan as room_plan

    plan = room_plan()
    plan.stairs = [{"id": "bad", "footprint": [[0, "x"], [1, 1], [2, 2]]}, {"id": "none", "footprint": None}, {"id": "ok", "footprint": rect(1, 1, 2, 2)}]
    assert _stair_voids(plan, plan.stairs).area == pytest.approx(1.0)
    build_scene(plan)


def _probe(names=("wall", "win", "door", "other", "any"), width=30):
    return {name: np.zeros((50, width), np.int32) for name in names}


def test_glazing_columns_need_dense_cells_and_little_solid() -> None:
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.points import _glazing_columns

    config = load_openings_config()
    band = _probe()
    band["win"][:, 0:2] = 15
    band["win"][:, 14:16] = 15
    band["win"][46:48, :16] = 3
    assert _glazing_columns(band, config) == 16 + 5  # band + margin
    walled = {name: grid.copy() for name, grid in band.items()}
    walled["wall"][0:30, 0:16] = 4  # 60 % of the band's cells hold wall points: a wall continues, no glass
    assert _glazing_columns(walled, config) == 0
    furnished = {name: grid.copy() for name, grid in band.items()}
    furnished["other"][0:20, 0:16] = 4  # 40 % other-class (a cabinet)
    assert _glazing_columns(furnished, config) == 0
    single = _probe()
    single["win"][10, 0:16] = 60  # one row only: no column has two window cells
    assert _glazing_columns(single, config) == 0


def test_strong_window_beside_a_photo_window_is_not_promoted_twice() -> None:
    from samcloud.bim.openings3d.detect import Detection
    from samcloud.bim.openings3d.strongpoints import promote_strong_windows
    from test_openings3d_strongpoints import _glazed

    evidence, plan, config = _glazed(10.0)
    detection = Detection([], [], [])
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config) == 1  # stands for the photo window
    # the continued line reaches beyond the voted stretch, but the window there is the photo window already
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config, {evidence.line.id: (0.0, 1.5)}) == 0
    assert len(detection.openings) == 1


def test_per_level_scenes_get_the_stair_openings_of_the_building() -> None:
    """Upper level: its floor is cut where the stair from below arrives (its own plan has no hole there).  Lower level: its
    ceiling is cut over its stair.  Same geometry as the building export (stair footprint + 5 cm)."""
    from samcloud.bim.building_export import level_stair_openings
    from samcloud.bim.core.model import CeilingElement
    from shapely.ops import unary_union
    from test_bim_scene_builder import CEILING_Z, FLOOR_Z, _rect as rect, make_plan as room_plan

    lower, upper = room_plan(), room_plan()
    lower.level_id, upper.level_id = "level_1", "level_2"
    rise = CEILING_Z - FLOOR_Z + 0.3
    upper.floor_z, upper.ceiling_z = FLOOR_Z + rise, CEILING_Z + rise
    lower.stairs = [{"id": "ST001", "start": [5.75, 1.0], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 16, "riser_height_m": rise / 16,
                     "tread_depth_m": 0.2, "from_z": FLOOR_Z, "to_z": FLOOR_Z + rise, "footprint": rect(5.25, 1.0, 6.25, 4.2), "confidence": 0.8}]
    plans = [lower, upper]
    scene = build_scene(upper)
    assert level_stair_openings(scene, upper, plans) >= 1
    slab = next(e for e in scene.elements.values() if isinstance(e, SlabElement) and e.predefined_type != "LANDING")
    opening = Polygon(slab.params.outline).difference(Polygon(slab.params.outline, slab.params.openings)).area
    assert opening == pytest.approx(1.1 * 3.3, abs=0.15)  # 1.0 x 3.2 m flight (16 risers, 0.2 m treads) + 5 cm all round
    below = build_scene(lower)
    ceiling_before = unary_union([Polygon(e.params.outline) for e in below.elements.values() if isinstance(e, CeilingElement)]).area
    level_stair_openings(below, lower, plans)
    ceiling_after = unary_union([Polygon(e.params.outline) for e in below.elements.values() if isinstance(e, CeilingElement)]).area
    assert ceiling_before - ceiling_after == pytest.approx(1.1 * 3.3, abs=0.15)
    single = build_scene(lower)
    assert level_stair_openings(single, lower, [lower]) == 0  # one level: nothing to connect


def _two_level_plans():
    from test_bim_scene_builder import CEILING_Z, FLOOR_Z, _rect as rect, make_plan as room_plan

    lower, upper = room_plan(), room_plan()
    lower.level_id, upper.level_id = "level_1", "level_2"
    rise = CEILING_Z - FLOOR_Z + 0.3
    upper.floor_z, upper.ceiling_z = FLOOR_Z + rise, CEILING_Z + rise
    lower.stairs = [{"id": "ST001", "start": [5.75, 1.0], "direction_deg": 90.0, "width_m": 1.0, "riser_count": 16, "riser_height_m": rise / 16,
                     "tread_depth_m": 0.2, "from_z": FLOOR_Z, "to_z": FLOOR_Z + rise, "footprint": rect(5.25, 1.0, 6.25, 4.2), "confidence": 0.8,
                     "railings": [{"side": "left", "height_m": 0.95, "measured": True}]}]
    return lower, upper


def test_level_export_survives_failing_neighbour_levels(tmp_path, monkeypatch, caplog) -> None:
    """A neighbour level that cannot be built leaves the level's own scene as built: exported, warning logged."""
    from samcloud.bim import building_export, export
    from samcloud.bim.plan_model import save_plan_model

    lower, upper = _two_level_plans()
    project = tmp_path / "proj"
    for plan in (lower, upper):
        save_plan_model(plan, project / "products" / "dxf" / plan.level_id / "ortho")
    real = building_export.level_stair_openings

    def failing(scene, plan, plans):
        import samcloud.bim.scene_builder as builder

        monkeypatch.setattr(builder, "build_scene", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("neighbour broken")))
        try:
            return real(scene, plan, plans)
        finally:
            monkeypatch.undo()

    monkeypatch.setattr(building_export, "level_stair_openings", failing)
    with caplog.at_level("WARNING"):
        result = export.export_level(project, "level_2")
    assert result.ifc_path.is_file() and result.counts["IfcSlab"] == 1
    assert "neighbour broken" in caplog.text


def test_capped_wall_keeps_no_head_closure() -> None:
    """With the wall closure on, a wall cut to the lower of two ceilings is not raised again and has no head ('top') closure."""
    scene = build_scene(_lowered_ceilings((0.03, 0.08)))
    build = scene.derived["samcloud_build"]
    capped = {wall.name for wall in _walls_by_name(scene).values() if wall.params.thickness == pytest.approx(0.2)}
    assert build["walls_capped_to_ceiling"] > 0
    assert not [gap for gap in build["wall_gaps_closed"] if gap["kind"] != "base" and capped & set(gap["walls"])]


def test_level_stair_openings_keep_this_levels_railings() -> None:
    from samcloud.bim.building_export import level_stair_openings
    from samcloud.bim.core.model.elements import FenceElement

    lower, upper = _two_level_plans()
    scene = build_scene(lower)
    railings = {key for key, e in scene.elements.items() if isinstance(e, FenceElement)}
    assert railings
    level_stair_openings(scene, lower, [lower, upper])
    after = {key: e for key, e in scene.elements.items() if isinstance(e, FenceElement)}
    assert set(after) == railings and all(e.storey_id in scene.storeys for e in after.values())
