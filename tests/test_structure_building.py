# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Combined multi-storey IFC: one storey per level, slab opening where the stair of the level below arrives."""

from __future__ import annotations

import copy
from pathlib import Path

import ifcopenshell
import pytest

from samcloud.bim.building_export import export_building_ifc
from samcloud.bim.plan_model import save_plan_model

from test_structure_ifc import make_plan


def _write_levels(root: Path, count: int) -> None:
    ground = make_plan()
    save_plan_model(ground, root / "products" / "dxf" / "level_1" / "ortho")
    if count > 1:
        upper = copy.deepcopy(ground)
        upper.level_id, upper.level_name = "level_2", "OG"
        shift = 2.52 * upper.units_per_metre  # the ground floor stair rises 14 x 0.18 m
        upper.floor_z += shift
        upper.ceiling_z += shift
        for room in upper.rooms:
            room.floor_z = None if room.floor_z is None else room.floor_z + shift
            room.ceiling_z = None if room.ceiling_z is None else room.ceiling_z + shift
            room.ceiling_plane = None if room.ceiling_plane is None else [room.ceiling_plane[0], room.ceiling_plane[1], room.ceiling_plane[2] + shift]
        upper.columns, upper.beams, upper.stairs = [], [], []
        save_plan_model(upper, root / "products" / "dxf" / "level_2" / "ortho")


def test_single_level_project_writes_no_building_ifc(tmp_path: Path) -> None:
    _write_levels(tmp_path, 1)
    assert export_building_ifc(tmp_path) is None
    assert not (tmp_path / "products" / "bim" / "building").exists()


def test_two_levels_give_two_storeys_and_a_stair_opening(tmp_path: Path) -> None:
    _write_levels(tmp_path, 2)
    summary = export_building_ifc(tmp_path)
    assert summary is not None and summary["written"], summary
    assert summary["slab_openings_at_stairs"] == 1
    model = ifcopenshell.open(str(tmp_path / "products" / "bim" / "building" / f"{tmp_path.name}.ifc"))
    storeys = sorted(model.by_type("IfcBuildingStorey"), key=lambda item: item.Elevation)
    assert len(storeys) == 2
    assert storeys[1].Elevation - storeys[0].Elevation == pytest.approx(2.52, abs=1e-3)
    assert len(model.by_type("IfcBuilding")) == 1
    assert len(model.by_type("IfcStair")) == 1
    profiles = [item for item in model.by_type("IfcArbitraryProfileDefWithVoids")]
    assert profiles, "the upper floor slab carries the stair opening as a void"


def _stack_scene(floors: list[float], ceilings: list[float], holes: dict[int, list[tuple[float, float]]] | None = None):
    """Storeys of a 6 x 4 m plan: a 0.20 m assumed floor slab each, a 0.10 m ceiling at ``ceilings[i]``."""
    from samcloud.bim.core.model import CeilingElement, CeilingParams, Scene, SlabElement, SlabParams, Storey

    scene = Scene()
    plan = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
    for index, (floor, ceiling) in enumerate(zip(floors, ceilings)):
        storey = Storey(id=f"s{index}", name=str(index + 1), elevation=floor, height=ceiling - floor)
        scene.storeys[storey.id] = storey
        openings = [(holes or {}).get(index)] if (holes or {}).get(index) else []
        scene.add(SlabElement(id=f"slab{index}", name="slab", storey_id=storey.id,
                              params=SlabParams(outline=plan, thickness=0.20, top_elevation=floor, openings=openings)))
        scene.add(CeilingElement(id=f"ceiling{index}", name="ceiling", storey_id=storey.id,
                                 params=CeilingParams(outline=plan, elevation=ceiling, thickness=0.10)))
    return scene


def test_storeys_sit_flush_on_measured_slabs() -> None:
    from samcloud.bim.building_export import stack_storey_slabs

    scene = _stack_scene([0.0, 2.95, 5.85], [2.6, 5.55, 8.4])
    report = stack_storey_slabs(scene, {"s0", "s1", "s2"}, 1.0)
    assert [item["slab_thickness_m"] for item in report] == pytest.approx([0.25, 0.20])  # gap 0.35 / 0.30 minus the ceiling layer
    assert [item["measured_gap_m"] for item in report] == pytest.approx([0.35, 0.30])
    assert [item["origin"] for item in report] == ["MEASURED", "MEASURED"]
    assert [item["residual_gap_m"] for item in report] == pytest.approx([0.0, 0.0])
    slab = scene.elements["slab1"]
    assert slab.params.top_elevation == pytest.approx(2.95) and slab.params.thickness == pytest.approx(0.25)
    assert slab.param_origin["thickness"].value.lower() == "measured"
    # unknown ceiling below or an implausible gap (thicker than max_thickness_m): the assumed slab stays, the gap is reported
    scene = _stack_scene([0.0, 3.9], [2.6, 6.5])
    report = stack_storey_slabs(scene, {"s0"}, 1.0)
    assert report[0]["origin"] == "ASSUMED" and report[0]["slab_thickness_m"] == pytest.approx(0.20)
    assert report[0]["residual_gap_m"] == pytest.approx(1.0)
    scene = _stack_scene([0.0, 2.95], [2.6, 5.5])
    assert stack_storey_slabs(scene, set(), 1.0)[0]["origin"] == "ASSUMED"


def _void_cloud(floors: list[float], ceilings: list[float], open_storeys: set[int]) -> tuple:
    """Floor (102 / unclassified upper floors) and ceiling points of the 6 x 4 m plan; the shaft x, y = 2..4 x 1..3 has no
    floor on ``open_storeys`` and no ceiling under them, only the stair flights between the floors."""
    import numpy as np

    rng = np.random.default_rng(31)
    parts, codes = [], []

    def sheet(z: float, code: int, count: int = 6000) -> None:
        xy = np.column_stack([rng.uniform(0, 6, count), rng.uniform(0, 4, count)])
        parts.append(np.column_stack([xy, rng.normal(z, 0.005, count)]))
        codes.append(np.full(count, code, np.uint8))

    for index, (floor, ceiling) in enumerate(zip(floors, ceilings)):
        sheet(floor, 102 if index == 0 else 1)
        sheet(ceiling, 101)
    xyz, classes = np.vstack(parts), np.concatenate(codes)
    shaft = (xyz[:, 0] > 2) & (xyz[:, 0] < 4) & (xyz[:, 1] > 1) & (xyz[:, 1] < 3)
    drop = np.zeros(len(xyz), bool)
    for index in open_storeys:
        drop |= shaft & (np.abs(xyz[:, 2] - floors[index]) < 0.2)
        if index:
            drop |= shaft & (np.abs(xyz[:, 2] - ceilings[index - 1]) < 0.2)
    flights = []  # one 1 m wide flight per storey in the shaft, rising along y from floor to floor
    for low, high in zip(floors, floors[1:]):
        y = rng.uniform(1.2, 2.8, 1500)
        flights.append(np.column_stack([rng.uniform(2.2, 3.2, 1500), y, low + (y - 1.2) / 1.6 * (high - low)]))
    stairs = np.vstack(flights)
    return np.vstack([xyz[~drop], stairs]), np.concatenate([classes[~drop], np.full(len(stairs), 105, np.uint8)])


def test_void_through_storeys_is_one_aligned_opening_per_storey() -> None:
    from shapely.geometry import Polygon

    from samcloud.bim.building_export import align_void_openings

    floors, ceilings = [0.0, 2.95, 5.85], [2.6, 5.55, 8.4]
    shaft = [(2.0, 1.0), (4.0, 1.0), (4.0, 3.0), (2.0, 3.0)]
    # only the ground slab has the shaft as an opening (the rooms of the upper storeys cover it): open on all three storeys
    scene = _stack_scene(floors, ceilings, holes={0: shaft})
    report = align_void_openings(scene, *_void_cloud(floors, ceilings, {0, 1, 2}), (102, 1, 105))
    assert len(report) == 1 and report[0]["storeys"] == ["1", "2", "3"] and report[0]["area_m2"] == pytest.approx(4.0)
    outlines = [Polygon(scene.elements[f"slab{index}"].params.openings[0]) for index in range(3)]
    assert all(outline.symmetric_difference(outlines[0]).area < 1e-9 for outline in outlines)
    assert all(Polygon(scene.elements[f"slab{index}"].params.outline, scene.elements[f"slab{index}"].params.openings).area
               == pytest.approx(20.0) for index in range(3))
    # the ceilings of storeys 1 and 2 are open over the shaft (split into hole-free pieces), the top storey keeps its roof
    from samcloud.bim.core.model import CeilingElement

    assert report[0]["cut_ceilings"] == ["1", "2"]
    for storey, area in (("s0", 20.0), ("s1", 20.0), ("s2", 24.0)):
        pieces = [Polygon(e.params.outline) for e in scene.elements.values() if isinstance(e, CeilingElement) and e.storey_id == storey]
        assert sum(piece.area for piece in pieces) == pytest.approx(area)
        assert all(piece.intersection(outlines[0]).area < 1e-9 for piece in pieces) or storey == "s2"
    # the ground slab built closed (the stair stands on it) with its pocket recorded: the shaft is found, the ground stays closed
    scene = _stack_scene(floors, ceilings, holes={})
    scene.derived["samcloud_stair_pockets"] = [shaft]
    report = align_void_openings(scene, *_void_cloud(floors, ceilings, {0, 1, 2}), (102, 1, 105))
    assert report[0]["storeys"] == ["1", "2", "3"] and report[0]["cut_storeys"] == ["2", "3"] and report[0]["cut_ceilings"] == ["1", "2"]
    assert [len(scene.elements[f"slab{index}"].params.openings) for index in range(3)] == [0, 1, 1]
    # a hole of the ground slab under a seen upper floor (a closet without a room, a light well ending at the ceiling) stays local
    scene = _stack_scene(floors, ceilings, holes={0: shaft})
    assert align_void_openings(scene, *_void_cloud(floors, ceilings, {0}), (102, 1, 105)) == []
    assert scene.elements["slab1"].params.openings == [] and scene.elements["slab2"].params.openings == []


# --- plans left over from storeys that were detected again -------------------------------------------------------------


def _store_levels(root: Path, floors: dict[str, float | None], **fields) -> None:
    from samcloud.dxf.state import DxfProjectState, save_state

    save_state(root, DxfProjectState(levels=[{"id": key, "name": key, "floor_z": floor, "ceiling_z": None, "checked": True}
                                             for key, floor in floors.items()], **fields))


def _stored_floors(root: Path) -> dict[str, float]:
    from samcloud.bim.building_export import level_plan_models

    return {plan.level_id: plan.floor_z for plan in level_plan_models(root)}


def test_plans_of_replaced_storeys_are_left_out_with_a_log_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write_levels(tmp_path, 2)
    floors = _stored_floors(tmp_path)  # no state: every readable plan, as before
    assert list(floors) == ["level_1", "level_2"] and not caplog.records
    upm = make_plan().units_per_metre
    kept = [floors, {**floors, "level_2": floors["level_2"] + 0.35 * upm}, {**floors, "level_2": None}, {}]
    for stored in kept:  # unchanged, moved a little (the same storey), no stored floor, no stored storeys
        _store_levels(tmp_path, stored)
        assert list(_stored_floors(tmp_path)) == ["level_1", "level_2"] and not caplog.records
    _store_levels(tmp_path, {**floors, "level_2": floors["level_2"] - 1.5 * upm, "level_3": floors["level_2"]})  # a storey inserted below
    assert list(_stored_floors(tmp_path)) == ["level_1"]
    assert "level_2 skipped" in caplog.text and "its floor is at" in caplog.text
    caplog.clear()
    _store_levels(tmp_path, {"level_1": floors["level_1"]})
    assert list(_stored_floors(tmp_path)) == ["level_1"] and "not stored any more" in caplog.text
    assert (tmp_path / "products" / "dxf" / "level_2" / "ortho" / "plan_model.json").is_file()


def test_rescaled_project_keeps_its_plans(tmp_path: Path) -> None:
    _write_levels(tmp_path, 2)
    floors = _stored_floors(tmp_path)
    _store_levels(tmp_path, {key: floor * 3.0 for key, floor in floors.items()}, scale={"factor": 3.0 * make_plan().frame["scale_factor"]})
    assert list(_stored_floors(tmp_path)) == ["level_1", "level_2"]


def test_building_of_the_one_remaining_storey_ignores_the_left_over_ifc(tmp_path: Path) -> None:
    from samcloud.bim.export import export_level

    _write_levels(tmp_path, 2)
    floors = _stored_floors(tmp_path)
    for level in floors:
        export_level(tmp_path, level)
    assert export_building_ifc(tmp_path)["levels"] == ["level_1", "level_2"]
    _store_levels(tmp_path, {"level_1": floors["level_1"]})
    summary = export_building_ifc(tmp_path)
    assert summary["single_level"] and summary["levels"] == ["level_1"]


def test_outdoor_site_plan_is_no_storey(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    site = make_plan()
    site.level_id = "site"
    save_plan_model(site, tmp_path / "products" / "dxf" / "site" / "ortho")
    _store_levels(tmp_path, {"level_1": 50.0})
    assert _stored_floors(tmp_path) == {} and not caplog.records
