# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scene building and IFC export from a synthetic BuildingPlan (two rooms, door, window, furniture)."""

from __future__ import annotations

import json
from pathlib import Path

import ifcopenshell
import ifcopenshell.api.pset
import ifcopenshell.geom
import ifcopenshell.util.element as element_util
import numpy as np
import pytest
from shapely.geometry import Polygon
from shapely.ops import unary_union

from samcloud.bim.core.geometry import compute_scene_geometry
from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.model import ElementKind
from samcloud.bim.core.qa.validate import validate_ifc
from samcloud.bim.export import BimExportResult, export_level
from samcloud.bim.plan_model import (
    BuildingPlan,
    PlanFurniture,
    PlanOpening,
    PlanRoom,
    PlanWall,
    save_plan_model,
)
from samcloud.bim.scene_builder import build_scene

FLOOR_Z = 0.5
CEILING_Z = 3.1


def _wall(wall_id: str, a: tuple[float, float], b: tuple[float, float], thickness: float, kind: str) -> PlanWall:
    return PlanWall(id=wall_id, centreline=[list(a), list(b)], thickness_m=thickness, kind=kind)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def make_plan(units_per_metre: float = 1.0) -> BuildingPlan:
    """8 x 5 m flat: exterior walls 0.30 m, partition at x=4 (0.20 m), two rooms."""
    u = units_per_metre

    def pts(points: list[list[float]]) -> list[list[float]]:
        return [[x * u, y * u] for x, y in points]

    walls = [
        _wall("W001", (0, 0), (8, 0), 0.30, "exterior"),
        _wall("W002", (8, 0), (8, 5), 0.30, "exterior"),
        _wall("W003", (8, 5), (0, 5), 0.30, "exterior"),
        _wall("W004", (0, 5), (0, 0), 0.30, "exterior"),
        _wall("W005", (4, 0), (4, 5), 0.20, "interior"),
        _wall("W006", (4, 0.1), (4.0, 4.9), 0.20, "interior"),  # stacked duplicate of W005
    ]
    for wall in walls:
        wall.centreline = pts(wall.centreline)
    rooms = [
        PlanRoom("R1", "Living", {"exterior": pts(_rect(0.15, 0.15, 3.9, 4.85)), "holes": []}, 3.75 * 4.7, [2 * u, 2.5 * u]),
        PlanRoom("R2", "Bedroom", {"exterior": pts(_rect(4.1, 0.15, 7.85, 4.85)), "holes": []}, 3.75 * 4.7, [6 * u, 2.5 * u]),
    ]
    openings = [
        PlanOpening("O001", "door", [4.0 * u, 2.5 * u], 0.9, 1.5707963267948966, 0.2, host_wall_id="W005", sill_m=0.0, head_m=2.05),
        PlanOpening("O002", "window", [2.0 * u, 0.0], 1.2, 0.0, 0.3, host_wall_id="W001", sill_m=0.9, head_m=2.1, mullion_count=2),
    ]

    def z(value: float) -> float:
        return (FLOOR_Z + value) * u

    furniture = [
        PlanFurniture("F001", 7, "Sofa", "sofa", None, "A-FURN", pts(_rect(1.0, 1.0, 2.8, 1.9)), z_min=z(0.0), z_max=z(0.85), z_source="instance_bbox", confidence=0.9),
        PlanFurniture("F002", None, "WC", "WC", "WC_WALL", "P-SANI", pts(_rect(6.0, 0.4, 6.4, 0.9)), default_height_m=0.4),
        PlanFurniture("F003", None, "upper_cabinet", "upper_cabinet", "upper_cabinet", "A-OBEN", pts(_rect(5.0, 4.4, 6.5, 4.8)), default_z_m=[1.45, 2.15]),
        PlanFurniture("F004", 9, "Objekt", "Objekt", None, "A-FURN", pts(_rect(1.0, 3.0, 1.5, 3.4)), default_height_m=0.5),
    ]
    return BuildingPlan(
        project_name="synthetic", level_id="level_1", level_name="1", units_per_metre=units_per_metre,
        frame={"origin": [1.0, 2.0, 3.0], "scale_factor": 1.0, "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        floor_z=FLOOR_Z * u, ceiling_z=CEILING_Z * u, walls=walls, rooms=rooms, openings=openings, furniture=furniture,
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    scene = build_scene(make_plan(), config={"openings": {"standard_doors": {"enabled": False}}})  # measured door head kept
    path = tmp_path_factory.mktemp("ifc") / "synthetic.ifc"
    result = write_ifc(scene, path)
    return scene, result, ifcopenshell.open(str(path)), path


def _bbox(entity) -> np.ndarray:
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    verts = np.array(ifcopenshell.geom.create_shape(settings, entity).geometry.verts).reshape(-1, 3)
    return np.array([verts.min(axis=0), verts.max(axis=0)])


def test_duplicate_wall_piece_is_removed(built) -> None:
    scene, _, file, _ = built
    report = scene.derived["samcloud_build"]

    assert len(file.by_type("IfcWall")) == 5
    assert report["walls_in"] == 6
    assert report["duplicates_merged"] == 1
    assert report["walls_out"] == 5


def test_wall_ends_meet_without_overlap_or_gap(built) -> None:
    scene, *_ = built
    geometry = compute_scene_geometry(scene)
    footprints = [Polygon(g.footprint) for g in geometry.walls.values()]

    for i, a in enumerate(footprints):
        for b in footprints[i + 1:]:
            assert a.intersection(b).area <= 0.05 * min(a.area, b.area)
    union = unary_union(footprints)
    assert union.geom_type == "Polygon"
    assert len(union.interiors) == 2  # closed ring: one hole per room
    assert scene.derived["samcloud_build"]["wall_overlaps"] == []
    assert scene.derived["samcloud_build"]["joins_l"] == 4
    assert scene.derived["samcloud_build"]["joins_t"] == 2


def test_two_spaces_with_plan_areas(built) -> None:
    _, _, file, _ = built
    spaces = {s.Name: s for s in file.by_type("IfcSpace")}

    assert sorted(spaces) == ["Bedroom", "Living"]
    for space in spaces.values():
        quantities = element_util.get_pset(space, "Qto_SpaceBaseQuantities")
        assert quantities["NetFloorArea"] == pytest.approx(3.75 * 4.7, rel=0.01)
        assert quantities["Height"] == pytest.approx(CEILING_Z - FLOOR_Z)
        assert space.LongName == space.Name
    box = _bbox(spaces["Living"])
    assert box[0][2] == pytest.approx(FLOOR_Z)
    assert box[1][2] == pytest.approx(CEILING_Z, abs=1e-3)


def test_ceilings_cover_the_wall_tops_by_default(built) -> None:
    # config/bim_scene.yaml ceiling.cover_walls: true (2026-11-30): one closed ceiling per storey, split per room, over the wall tops
    scene, _, file, _ = built
    geometry = compute_scene_geometry(scene)
    assert len(file.by_type("IfcCovering")) == 2
    shells = [Polygon(ceiling.outline) for ceiling in geometry.ceilings.values()]
    assert unary_union(shells).area == pytest.approx(8.3 * 5.3, rel=0.01)  # the storey up to the outer wall faces
    assert shells[0].intersection(shells[1]).area <= 1e-4
    assert all(ceiling.elevation == pytest.approx(CEILING_Z) for ceiling in geometry.ceilings.values())


def test_ceilings_end_at_the_wall_faces_without_cover_walls() -> None:
    scene = build_scene(make_plan(), config={"ceiling": {"cover_walls": False}})
    geometry = compute_scene_geometry(scene)
    walls = unary_union([Polygon(g.footprint) for g in geometry.walls.values()])

    assert len(geometry.ceilings) == 2
    for ceiling in geometry.ceilings.values():
        shell = Polygon(ceiling.outline)
        assert shell.intersection(walls).area <= 1e-4  # 1 cm2
        assert shell.area == pytest.approx(3.75 * 4.7, rel=0.01)
        assert ceiling.elevation == pytest.approx(CEILING_Z)


def test_floor_slab_covers_rooms_and_walls(built) -> None:
    scene, *_ = built
    slabs = scene.elements_of(ElementKind.SLAB)

    assert len(slabs) == 1
    assert Polygon(slabs[0].params.outline).area == pytest.approx(8.3 * 5.3, rel=0.01)  # outer wall faces
    assert slabs[0].params.top_elevation == pytest.approx(FLOOR_Z)
    assert slabs[0].params.thickness == pytest.approx(0.20)


def test_opening_positions_along_the_wall(built) -> None:
    _, _, file, _ = built
    openings = {o.Name: o for o in file.by_type("IfcOpeningElement")}

    door = _bbox(openings["Door opening O001"])
    assert (door[0][1] + door[1][1]) / 2.0 == pytest.approx(2.5, abs=1e-3)
    assert door[1][1] - door[0][1] == pytest.approx(0.9, abs=1e-3)
    assert door[0][2] == pytest.approx(FLOOR_Z, abs=1e-3)
    assert door[1][2] == pytest.approx(FLOOR_Z + 2.05, abs=1e-3)
    window = _bbox(openings["Window opening O002"])
    assert (window[0][0] + window[1][0]) / 2.0 == pytest.approx(2.0, abs=1e-3)
    assert window[1][0] - window[0][0] == pytest.approx(1.2, abs=1e-3)
    assert window[0][2] == pytest.approx(FLOOR_Z + 0.9, abs=1e-3)
    assert window[1][2] == pytest.approx(FLOOR_Z + 2.1, abs=1e-3)
    assert len(file.by_type("IfcDoor")) == 1 and len(file.by_type("IfcWindow")) == 1


def test_window_mullion_count_is_stored(built) -> None:
    _, _, file, _ = built
    window = file.by_type("IfcWindow")[0]

    assert element_util.get_pset(window, "Raumlot_User")["MullionCount"] == 2


def test_furniture_classes_and_types(built) -> None:
    _, _, file, _ = built
    by_name = {
        e.Name: e
        for e in [*file.by_type("IfcFurniture"), *file.by_type("IfcSanitaryTerminal"), *file.by_type("IfcBuildingElementProxy")]
    }

    sofa = by_name["Sofa 01"]
    assert sofa.is_a() == "IfcFurniture" and sofa.PredefinedType == "SOFA"
    assert element_util.get_type(sofa).is_a() == "IfcFurnitureType"
    assert element_util.get_type(sofa).PredefinedType == "SOFA"
    wc = by_name["WC 01"]
    assert wc.is_a() == "IfcSanitaryTerminal" and wc.PredefinedType == "TOILETPAN"
    cabinet = by_name["upper_cabinet 01"]
    assert (cabinet.is_a(), cabinet.PredefinedType, cabinet.ObjectType) == ("IfcFurniture", "USERDEFINED", "WallCabinet")
    assert element_util.get_type(cabinet).ElementType == "WallCabinet"
    unknown = by_name["Objekt 01"]
    assert (unknown.is_a(), unknown.PredefinedType, unknown.ObjectType) == ("IfcBuildingElementProxy", "NOTDEFINED", "Objekt")


def test_furniture_z_ranges(built) -> None:
    _, _, file, _ = built
    by_name = {e.Name: e for e in file.by_type("IfcProduct") if e.Name}

    sofa = _bbox(by_name["Sofa 01"])
    assert (sofa[0][2], sofa[1][2]) == pytest.approx((FLOOR_Z, FLOOR_Z + 0.85), abs=1e-6)  # instance z
    assert sofa[0][0] == pytest.approx(1.0, abs=1e-6) and sofa[1][0] == pytest.approx(2.8, abs=1e-6)
    wc = _bbox(by_name["WC 01"])
    assert (wc[0][2], wc[1][2]) == pytest.approx((FLOOR_Z, FLOOR_Z + 0.4), abs=1e-6)  # default height
    cabinet = _bbox(by_name["upper_cabinet 01"])
    assert (cabinet[0][2], cabinet[1][2]) == pytest.approx((FLOOR_Z + 1.45, FLOOR_Z + 2.15), abs=1e-6)  # hanging


def test_furniture_scan_pset_style_and_room_reference(built) -> None:
    _, _, file, _ = built
    sofa = next(e for e in file.by_type("IfcFurniture") if e.Name == "Sofa 01")

    scan = element_util.get_pset(sofa, "SAMcloud_Scan")
    assert scan["InstanceId"] == 7 and scan["ZSource"] == "instance_bbox" and scan["Label"] == "Sofa"
    assert scan["Confidence"] == pytest.approx(0.9)
    assert scan["Height"] == pytest.approx(0.85)
    assert scan["Length"] == pytest.approx(1.8) and scan["Width"] == pytest.approx(0.9)
    assert element_util.get_container(sofa).is_a("IfcBuildingStorey")
    assert [r.RelatingStructure.Name for r in sofa.ReferencedInStructures] == ["Living"]
    wc = file.by_type("IfcSanitaryTerminal")[0]
    assert [r.RelatingStructure.Name for r in wc.ReferencedInStructures] == ["Bedroom"]
    representations = sofa.Representation.Representations
    assert {rep.RepresentationIdentifier for rep in representations} == {"Body", "Box", "FootPrint"}
    body = next(rep for rep in representations if rep.RepresentationIdentifier == "Body")
    assert all(item.StyledByItem for item in body.Items), "body must carry a surface style"


def test_project_frame_pset(built) -> None:
    _, _, file, _ = built
    frame = element_util.get_pset(file.by_type("IfcProject")[0], "SAMcloud_Frame")

    assert frame["UnitsPerMetre"] == 1.0 and frame["LevelId"] == "level_1"
    assert json.loads(frame["Origin"]) == [1.0, 2.0, 3.0]


def test_export_is_valid_and_deterministic(built, tmp_path: Path) -> None:
    scene, result, file, path = built
    report = validate_ifc(path, scene=scene, export_result=result, reports_dir=tmp_path)

    assert report.express_findings == []
    assert report.ids_failures == []
    assert report.reimport_checked and report.reimport_mismatches == []
    other = write_ifc(build_scene(make_plan(), config={"openings": {"standard_doors": {"enabled": False}}}), tmp_path / "again.ifc")
    ids_first = sorted(e.GlobalId for e in file.by_type("IfcRoot"))
    ids_second = sorted(e.GlobalId for e in ifcopenshell.open(other.path).by_type("IfcRoot"))
    assert ids_first == ids_second


def test_ids_catches_missing_furniture_data(built, tmp_path: Path) -> None:
    _, _, _, path = built
    file = ifcopenshell.open(str(path))
    sofa = next(e for e in file.by_type("IfcFurniture") if e.Name == "Sofa 01")
    pset = element_util.get_psets(sofa)["SAMcloud_Scan"]
    ifcopenshell.api.pset.edit_pset(file, pset=file.by_id(pset["id"]), properties={"ZSource": None})
    broken = tmp_path / "broken.ifc"
    file.write(str(broken))

    failures = validate_ifc(broken, reports_dir=tmp_path).ids_failures

    assert [f.name for f in failures] == ["Sofa 01"]
    assert "ZSource" in failures[0].requirement


def test_units_per_metre_is_applied() -> None:
    scene = build_scene(make_plan(units_per_metre=2.0))
    walls = scene.elements_of(ElementKind.WALL)
    storey = next(iter(scene.storeys.values()))

    assert storey.elevation == pytest.approx(FLOOR_Z) and storey.height == pytest.approx(CEILING_Z - FLOOR_Z)
    assert max(w.params.end[0] for w in walls) == pytest.approx(8.0)
    areas = [Polygon(s.params.outline).area for s in scene.elements_of(ElementKind.SPACE)]
    assert areas == pytest.approx([3.75 * 4.7, 3.75 * 4.7], rel=1e-6)


def test_room_drops_degenerate_and_sliver_holes(tmp_path: Path) -> None:
    plan = make_plan()
    plan.rooms = [
        PlanRoom(
            "R_BAD",
            "Bad",
            {
                "exterior": _rect(0.5, 0.5, 3.5, 4.5),
                "holes": [
                    [[1.0, 1.0], [1.01, 1.0], [1.02, 1.0]],
                    _rect(2.0, 2.0, 2.005, 2.005),
                ],
            },
            12.0,
            [2.0, 2.5],
        )
    ]

    scene = build_scene(plan)
    space = scene.elements_of(ElementKind.SPACE)[0]

    assert space.params.holes == []
    assert Path(write_ifc(scene, tmp_path / "sliver_holes.ifc").path).is_file()


def test_room_keeps_real_hole() -> None:
    plan = make_plan()
    plan.rooms = [
        PlanRoom(
            "R_HOLE",
            "Shaft",
            {"exterior": _rect(0.5, 0.5, 3.5, 4.5), "holes": [_rect(2.0, 2.0, 2.3, 2.3)]},
            11.91,
            [1.0, 1.0],
        )
    ]

    scene = build_scene(plan)
    space = scene.elements_of(ElementKind.SPACE)[0]

    assert len(space.params.holes) == 1
    assert Polygon(space.params.holes[0]).area == pytest.approx(0.09)


def test_single_line_wall_gets_the_default_thickness() -> None:
    plan = make_plan()
    plan.walls[4].thickness_m = 0.0
    scene = build_scene(plan)

    partition = next(w for w in scene.elements_of(ElementKind.WALL) if w.name == "W005")
    assert partition.params.thickness == pytest.approx(0.12)
    assert any("single line" in w for w in scene.derived["samcloud_build"]["warnings"])
    assert scene.derived["samcloud_build"]["single_line_default_thickness"] == 1


def test_opening_in_a_wall_gap_bridges_the_gap() -> None:
    plan = make_plan()
    # partition split at the door: two jamb pieces with a 0.9 m gap, the door sits in the gap
    plan.walls = [w for w in plan.walls if w.id not in ("W005", "W006")]
    plan.walls += [
        _wall("W005", (4, 0), (4, 2.05), 0.20, "interior"),
        _wall("W006", (4, 2.95), (4, 5), 0.20, "interior"),
    ]
    scene = build_scene(plan)

    partitions = [
        w
        for w in scene.elements_of(ElementKind.WALL)
        if w.params.start[0] == pytest.approx(4.0) and w.params.end[0] == pytest.approx(4.0)
    ]
    assert len(partitions) == 1
    assert abs(partitions[0].params.end[1] - partitions[0].params.start[1]) == pytest.approx(5.0)
    assert scene.derived["samcloud_build"]["bridged"] == 1
    assert scene.derived["samcloud_build"]["openings_hosted"] == 2


def test_opening_without_host_is_skipped_with_warning() -> None:
    plan = make_plan()
    plan.openings.append(PlanOpening("O003", "door", [30.0, 30.0], 0.9, 0.0, 0.2, host_wall_id=None))
    scene = build_scene(plan)

    assert scene.derived["samcloud_build"]["openings_skipped"] == 1
    assert any("O003" in w and "no host" in w for w in scene.derived["samcloud_build"]["warnings"])
    assert len(scene.elements_of(ElementKind.DOOR)) == 1


def test_crossing_walls_are_split_into_two_t_joins() -> None:
    plan = make_plan()
    plan.walls.append(_wall("W007", (2, -1), (2, 3), 0.10, "interior"))  # crosses the south wall
    scene = build_scene(plan)

    assert scene.derived["samcloud_build"]["split_crossings"] == 1
    assert scene.derived["samcloud_build"]["wall_overlaps"] == []


def test_exterior_t_junction_next_to_window_jamb_closes_the_envelope() -> None:
    """A noisy exterior split beside a window must not become an IFC slot at a partition."""
    plan = make_plan()
    plan.walls = [
        _wall("W001", (0.01, 0.0), (3.05, 0.01), 0.28, "exterior"),
        _wall("W002", (3.64, -0.01), (8.0, 0.0), 0.29, "exterior"),
        _wall("W003", (8.0, 0.0), (8.0, 5.0), 0.30, "exterior"),
        _wall("W004", (8.0, 5.0), (0.0, 5.0), 0.30, "exterior"),
        _wall("W005", (0.0, 5.0), (0.0, 0.0), 0.30, "exterior"),
        _wall("W006", (3.47, 0.23), (3.49, 4.95), 0.27, "interior"),
    ]
    plan.openings = [
        PlanOpening("O001", "window", [1.88, 0.005], 1.72, 0.004, 0.28, host_wall_id="W001", sill_m=0.9, head_m=2.1),
    ]

    scene = build_scene(plan)
    geometry = compute_scene_geometry(scene)
    footprints = unary_union([Polygon(item.footprint) for item in geometry.walls.values()])

    assert scene.derived["samcloud_build"]["envelope_bridged"] == 1
    assert footprints.buffer(1e-6).covers(Polygon([(3.18, -0.04), (3.51, -0.04), (3.51, 0.04), (3.18, 0.04)]))
    window = next(item for item in scene.elements.values() if item.name == "Window opening O001")
    assert window.params.width == pytest.approx(1.72)
    assert scene.derived["samcloud_build"]["joins_t"] >= 1


def test_door_gap_never_merges_a_thin_partition_with_an_offset_thick_wall() -> None:
    """A door between a thin partition and a thick wall piece 0.19 m beside its axis keeps both axes (no skewed merged solid)."""
    plan = make_plan()
    plan.walls = [
        _wall("W001", (0.0, 0.01), (8.0, 0.0), 0.30, "exterior"),
        _wall("W002", (8.0, 0.0), (8.0, 5.0), 0.30, "exterior"),
        _wall("W003", (8.0, 5.0), (0.0, 5.01), 0.30, "exterior"),
        _wall("W004", (0.0, 5.0), (0.0, 0.0), 0.30, "exterior"),
        _wall("W005", (4.0, 0.15), (4.01, 1.80), 0.17, "interior"),
        _wall("W006", (4.19, 3.25), (4.18, 4.85), 0.30, "exterior"),
    ]
    plan.openings = [PlanOpening("O001", "door", [4.0, 2.52], 1.0, 1.5707963, 0.17, host_wall_id="W005", sill_m=0.0, head_m=2.05)]
    plan.rooms = []
    plan.furniture = []

    scene = build_scene(plan, config={"walls": {"standard_thickness": {"enabled": False}}})  # measured 0.17 m kept
    report = scene.derived["samcloud_build"]
    geometry = compute_scene_geometry(scene)
    footprints = sorted((Polygon(item.footprint) for item in geometry.walls.values() if item.footprint), key=lambda poly: poly.bounds[1])
    partition_side = [poly for poly in footprints if poly.bounds[2] - poly.bounds[0] < 0.4 and poly.bounds[3] - poly.bounds[1] < 3.0 and 3.5 < (poly.bounds[0] + poly.bounds[2]) / 2 < 4.4]

    assert report["bridged"] == 0
    # the partition solid stays 0.17 m thick around x = 4.0; it is not widened to the 0.30 m piece
    assert any(abs((poly.bounds[2] - poly.bounds[0]) - 0.17) < 0.02 and abs((poly.bounds[0] + poly.bounds[2]) / 2 - 4.0) < 0.03 for poly in partition_side)
    assert any(item.name == "Door opening O001" for item in scene.elements.values())


def test_export_level_writes_files_and_qa(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    save_plan_model(make_plan(), project / "products" / "dxf" / "level_1" / "ortho")
    calls: list[tuple[float, str]] = []

    result = export_level(project, "level_1", progress=lambda f, s: calls.append((f, s)))

    assert isinstance(result, BimExportResult)
    assert result.ifc_path == project / "products" / "bim" / "level_1" / "synthetic_level_1.ifc"
    assert result.ifc_path.is_file() and result.qa_html_path.is_file()
    assert result.ids_failures == 0 and result.express_findings == 0
    assert result.counts["IfcWall"] == 5 and result.counts["IfcSpace"] == 2
    qa = json.loads(result.qa_json_path.read_text(encoding="utf-8"))
    assert set(qa) >= {"ids_failures", "express_findings", "reimport_ok", "elements", "counts", "warnings", "summary"}
    assert qa["reimport_ok"] is True and qa["wall_overlap_count"] == 0
    assert qa["consistency"]["spaces"] == {"plan_rooms": 2, "ifc_spaces": 2}
    assert qa["consistency"]["furniture"] == {"plan": 4, "ifc": 4}
    fractions = [f for f, _ in calls]
    assert fractions == sorted(fractions) and fractions[0] == 0.0 and fractions[-1] == 1.0


def test_export_level_cancel_raises_between_stages(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    save_plan_model(make_plan(), project / "products" / "dxf" / "level_1" / "ortho")
    state = {"n": 0}

    def cancel() -> None:
        state["n"] += 1
        if state["n"] == 3:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        export_level(project, "level_1", cancel=cancel)
    assert not list((project / "products" / "bim" / "level_1").glob("*.ifc"))


def test_export_level_without_plan_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        export_level(tmp_path, "level_1")


def test_valid_footprint_repairs_a_bow_tie() -> None:
    from samcloud.bim.scene_builder import _safe_union, _valid_footprint

    bow_tie = [(3.8, 0.0), (4.2, 1.0), (4.2, 0.0), (3.8, 1.0)]
    assert not Polygon(bow_tie).is_valid
    repaired = _valid_footprint(bow_tie)
    assert repaired is not None and repaired.is_valid and repaired.area == pytest.approx(0.2)
    assert _valid_footprint([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]) is None  # nothing polygonal left
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert _valid_footprint(square).equals(Polygon(square))
    union = _safe_union([Polygon([(0, 0), (4, 0), (4, 0.3), (0, 0.3)]), repaired, Polygon([(3.9, 0), (4.1, 0), (4.1, 3), (3.9, 3)])])
    assert union.is_valid and union.area > 1.2


def _bow_tie_scene(monkeypatch: pytest.MonkeyPatch, calls_with_bow_tie: int):
    """build_scene with the first wall's footprint turned into a bow-tie (crossed join cuts) for the first
    ``calls_with_bow_tie`` geometry passes; returns (scene, name of that wall)."""
    import dataclasses

    import samcloud.bim.scene_builder as scene_builder

    real = scene_builder.compute_wall_geometries
    state = {"calls": 0, "key": None}

    def with_bow_tie(walls, joins, elevations):
        geometries, rest = real(walls, joins, elevations)
        state["calls"] += 1
        if state["key"] is None:
            state["key"] = sorted(geometries)[0]
        key = state["key"]
        if key in geometries and state["calls"] <= calls_with_bow_tie:
            xs = [point[0] for point in geometries[key].footprint]
            ys = [point[1] for point in geometries[key].footprint]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            geometries[key] = dataclasses.replace(geometries[key], footprint=((x0, y0), (x1, y1), (x1, y0), (x0, y1)))
        return geometries, rest

    monkeypatch.setattr(scene_builder, "compute_wall_geometries", with_bow_tie)
    scene = scene_builder.build_scene(make_plan())
    return scene, state


def test_crossed_join_cuts_rebuild_the_wall_without_joins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Crossed join cuts leave a bow-tie footprint; the wall union used to raise a GEOS TopologyException."""
    scene, state = _bow_tie_scene(monkeypatch, calls_with_bow_tie=1)
    warnings = scene.derived["samcloud_build"]["warnings"]
    assert any("join cuts cross each other, joins dropped" in warning for warning in warnings)
    assert state["key"] in scene.elements  # rebuilt with square ends, not dropped
    assert sum(1 for e in scene.elements.values() if e.kind == ElementKind.SPACE) == 2


def test_wall_that_stays_invalid_is_dropped_and_the_scene_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    scene, state = _bow_tie_scene(monkeypatch, calls_with_bow_tie=99)
    warnings = scene.derived["samcloud_build"]["warnings"]
    assert state["key"] not in scene.elements
    assert any("dropped" in warning for warning in warnings)
    assert sum(1 for e in scene.elements.values() if e.kind == ElementKind.SPACE) == 2


def test_export_qa_wall_union_survives_an_invalid_footprint() -> None:
    from types import SimpleNamespace

    from samcloud.bim.export import _solid_wall_union

    walls = {
        "a": SimpleNamespace(footprint=[(0.0, 0.0), (4.0, 0.0), (4.0, 0.3), (0.0, 0.3)]),
        "b": SimpleNamespace(footprint=[(3.8, 0.0), (4.2, 1.0), (4.2, 0.0), (3.8, 1.0)]),  # bow-tie from a join cut
        "c": SimpleNamespace(footprint=[(3.9, 0.0), (4.1, 0.0), (4.1, 3.0), (3.9, 3.0)]),
        "d": SimpleNamespace(footprint=[(5.0, 5.0), (6.0, 5.0)]),  # nothing polygonal: skipped
    }
    merged = _solid_wall_union(SimpleNamespace(walls=walls, openings={}))
    assert merged.is_valid and merged.area > 1.2


def test_build_scene_closes_wall_head_gaps_with_the_closed_shell() -> None:
    """With the closed wall shell on, build_scene runs close_vertical_gaps: walls run up to the measured room ceiling
    (the report lists the closed gaps) and low walls keep their height."""
    from test_bim_wall_closure import CEILING_Z, FLOOR_Z, envelope, flat, two_rooms, wall, walls_by_name

    from samcloud.bim.scene_builder import build_scene
    from samcloud.bim.wall_closure import wall_gaps

    rooms = two_rooms()
    for item in rooms:
        item.ceiling_z = CEILING_Z + 0.45
        item.ceiling_source = "points"
    plan = flat(envelope() + [wall("W005", (1.2, 2.3), (2.7, 2.3), 0.10, "interior", height_m=1.07, height_source="points")], rooms)
    off = build_scene(plan, config={"walls": {"closure": {"enabled": False}}})
    assert off.derived["samcloud_build"]["wall_gaps_closed"] == [] and wall_gaps(off)["count"] == 4
    scene = build_scene(plan, config={"walls": {"closure": {"enabled": True}}})
    assert len(scene.derived["samcloud_build"]["wall_gaps_closed"]) == 4
    assert scene.derived["samcloud_build"]["wall_gaps"]["count"] == 0
    walls = walls_by_name(scene)
    assert walls["W001"].params.height == pytest.approx(CEILING_Z + 0.45 - FLOOR_Z)
    assert walls["W005"].params.height == pytest.approx(1.07)


def _overlapping(walls: list[PlanWall]) -> tuple[dict, list[dict]]:
    """(walls of the scene by id, overlaps between their solids of any size) of ``walls`` inside the flat."""
    plan = make_plan()
    plan.walls = [wall for wall in plan.walls if wall.id not in ("W005", "W006")] + walls
    plan.openings = []
    scene = build_scene(plan, config={"qa": {"max_wall_overlap_share": 0.0}})
    found = {element.tag: element.params for element in scene.elements.values() if element.kind == ElementKind.WALL}
    return found, [row for row in scene.derived["samcloud_build"]["wall_overlaps"] if row["area_m2"] > 1e-3]


def test_a_wall_beside_a_longer_one_only_loses_the_strip_inside_it() -> None:
    # 5 cm of the 20 cm wall lie inside the longer parallel one: a wall of its own (a jog), not a duplicate
    walls, overlaps = _overlapping([_wall("W010", (2, 2), (6, 2), 0.20, "interior"), _wall("W011", (3, 2.15), (4, 2.15), 0.20, "interior")])
    assert {"W010", "W011"} <= set(walls) and overlaps == []
    kept = walls["W011"]
    assert kept.thickness == pytest.approx(0.15, abs=0.003) and kept.start[1] == pytest.approx(2.175, abs=0.003)  # outer face stays at 2.25
    assert abs(kept.end[0] - kept.start[0]) == pytest.approx(1.0) and walls["W010"].thickness == pytest.approx(0.20)


@pytest.mark.parametrize("others, thin", [
    ([_wall("W010", (2, 2), (6, 2), 0.40, "interior")], _wall("W011", (3, 2.165), (4, 2.165), 0.10, "interior")),  # 85 % in one
    ([_wall("W010", (2, 1.965), (6, 1.965), 0.20, "interior"), _wall("W012", (2, 2.195), (6, 2.195), 0.20, "interior")],
     _wall("W011", (3, 2.08), (4, 2.08), 0.20, "interior")),  # 43 % in each of two
])
def test_a_wall_really_covered_by_others_is_still_removed(others: list[PlanWall], thin: PlanWall) -> None:
    walls, overlaps = _overlapping([*others, thin])
    assert "W011" not in walls and overlaps == []


def test_a_short_end_overlap_is_still_cut_back() -> None:
    walls, overlaps = _overlapping([_wall("W010", (1, 2), (4, 2), 0.20, "interior"), _wall("W011", (3.8, 2.13), (6, 2.13), 0.12, "interior")])
    assert overlaps == [] and walls["W011"].thickness == pytest.approx(0.12)
    assert min(walls["W011"].start[0], walls["W011"].end[0]) == pytest.approx(4.0, abs=0.01)


def test_two_ends_facing_each_other_close_the_gap_once() -> None:
    walls, overlaps = _overlapping([_wall("W010", (1, 2), (3, 2), 0.20, "interior"), _wall("W011", (3.1, 2), (5, 2), 0.12, "interior")])
    assert overlaps == []
    assert max(walls["W010"].start[0], walls["W010"].end[0]) == pytest.approx(min(walls["W011"].start[0], walls["W011"].end[0]), abs=0.003)


@pytest.mark.parametrize("opening_id, kind, sizes", [
    ("O001", "door", {"width_m": 0.83, "head_m": 2.07}), ("O002", "window", {"width_m": 1.23, "sill_m": 0.93, "head_m": 2.13}),
])
def test_opening_sizes_set_by_an_edit_are_not_snapped(opening_id: str, kind: str, sizes: dict[str, float]) -> None:
    config = {"openings": {"standard_doors": {"enabled": True, "keep_measured": False}, "standard_windows": {"enabled": True}}}

    def exported(edited: list[str]) -> dict[str, float]:
        plan = make_plan()
        opening = next(item for item in plan.openings if item.id == opening_id)
        for name, value in sizes.items():
            setattr(opening, name, value)
        opening.edited_sizes = edited
        plan = BuildingPlan.from_dict(json.loads(json.dumps(plan.to_dict())))  # the mark survives the file
        params = next(e.params for e in build_scene(plan, config=config).elements.values() if e.tag == opening_id and e.kind == ElementKind.OPENING)
        return {"width_m": params.width, "sill_m": params.sill_height, "head_m": params.sill_height + params.height}

    kept, detected = exported(list(sizes)), exported([])
    for name, value in sizes.items():
        assert kept[name] == pytest.approx(value, abs=1e-6)
        assert abs(detected[name] - value) > 0.005  # a detected size still takes the standard
    assert "edited_sizes" not in make_plan().openings[0].to_dict()  # files of plans without such an edit do not change


def test_a_bridged_facade_continues_in_its_longest_piece() -> None:
    # two pieces beside each other reach the same gap: a facade piece and the thin rest of a lining in front of it
    plan = make_plan()
    plan.walls = [
        _wall("W006", (3.407, 5.167), (5.957, 5.167), 0.331, "exterior"),
        _wall("W043", (2.741, 5.131), (3.091, 5.128), 0.125, "exterior"),
        _wall("W062", (2.0, 5.233), (3.107, 5.232), 0.200, "exterior"),
        _wall("W050", (3.25, 2.0), (3.25, 5.0), 0.15, "interior"),  # the T-junction at the gap
    ]
    plan.openings, plan.rooms, plan.furniture = [], [], []
    scene = build_scene(plan, config={"walls": {"closure": {"enabled": False}, "standard_thickness": {"enabled": False}}})
    facade = {e.tag: e.params for e in scene.elements.values() if e.kind == ElementKind.WALL and e.tag != "W050"}
    ends = {name: sorted((wall.start[0], wall.end[0])) for name, wall in facade.items()}
    assert ends["W006"][1] == pytest.approx(5.957, abs=0.01) and ends["W062"][0] == pytest.approx(2.0, abs=0.01)
    assert ends["W006"][0] <= ends["W062"][1] + 0.01  # the gap is closed
    assert facade["W006"].thickness == pytest.approx(0.331) and facade["W062"].thickness == pytest.approx(0.200, abs=0.005)  # each its own


def test_no_wall_is_trimmed_to_a_sliver() -> None:
    from samcloud.bim.scene_builder import SceneBuildReport, _trim_overlaps, _Wall, load_scene_config

    def wall(name: str, y: float, thickness: float, x0: float = 0.0, x1: float = 4.0) -> _Wall:
        return _Wall(name, np.array([x0, y]), np.array([x1, y]), thickness, "interior", [name])

    def trimmed(*walls: _Wall, passes: int = 1) -> dict[str, float]:
        left = list(walls)
        for _ in range(passes):
            left = _trim_overlaps(left, load_scene_config(), SceneBuildReport())
        return {item.id: round(item.thickness, 4) for item in left}

    # 45 % of a 5 cm wall lie inside: 2.75 cm would be left, so it goes as before; of a 6 cm wall 3.3 cm stay
    assert trimmed(wall("A", 0.0, 0.20), wall("B", 0.1025, 0.05, 1.0, 2.0)) == {"A": 0.2}
    assert trimmed(wall("A", 0.0, 0.20), wall("B", 0.103, 0.06, 1.0, 2.0)) == {"A": 0.2, "B": 0.033}
    # a second pass measures against the original thickness: 40 % from the one side, then 20 % from the other
    thin = wall("B", 0.11, 0.10, 1.0, 2.0)
    first = trimmed(wall("A", 0.0, 0.20), thin)
    assert first == {"A": 0.2, "B": 0.06}
    assert trimmed(wall("C", 0.24, 0.20), thin) == {"C": 0.2}


def _raw_wall(name: str, x0: float, x1: float, y: float, thickness: float, kind: str = "exterior"):
    from samcloud.bim.scene_builder import _Wall

    return _Wall(name, np.array([x0, y]), np.array([x1, y]), thickness, kind, [name])


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("facade, straight, beside", [
    # (x0, x1, y, thickness): a long lining 12 cm behind the facade never pulls the facade over
    ((0.0, 3.0, 0.0, 0.30), (3.4, 4.0, 0.0, 0.30), (3.4, 8.0, 0.12, 0.125)),
    # the piece left of the gap is the shortest: the straight long one goes on, not the shorter offset one
    ((2.0, 3.0, 0.0, 0.30), (3.45, 8.0, -0.02, 0.30), (3.4, 5.0, 0.12, 0.30)),
])
def test_the_flush_piece_carries_a_facade_on_whatever_the_ids(swapped: bool, facade: tuple, straight: tuple, beside: tuple) -> None:
    from samcloud.bim.scene_builder import SceneBuildReport, _bridge_exterior_t_gaps, _Wall, load_scene_config

    names = ("Z", "M", "A") if swapped else ("A", "M", "Z")
    pieces = [_raw_wall(name, *piece) for name, piece in zip(names, (facade, straight, beside))]
    inner = _Wall("P", np.array([3.2, -3.0]), np.array([3.2, -0.1]), 0.15, "interior", ["P"])
    walls = _bridge_exterior_t_gaps([*pieces, inner], [], 1.0, load_scene_config(), SceneBuildReport(), {})
    joined = next(wall for wall in walls if len(wall.members) == 2)
    assert set(joined.members) == {names[0], names[1]}
    assert joined.p0[1] == pytest.approx(max((facade, straight), key=lambda piece: piece[1] - piece[0])[2])
    assert sorted((joined.p0[0], joined.p1[0])) == pytest.approx([facade[0], straight[1]])


@pytest.mark.parametrize("swapped", [False, True])
def test_equally_flush_pieces_beside_each_other_the_longest_wins(swapped: bool) -> None:
    from samcloud.bim.scene_builder import SceneBuildReport, _bridge_exterior_t_gaps, _Wall, load_scene_config

    short, long = ("Y", "X") if swapped else ("X", "Y")
    inner = _Wall("P", np.array([3.2, -3.0]), np.array([3.2, -0.1]), 0.15, "interior", ["P"])
    walls = [_raw_wall("F", 0.0, 3.0, 0.0, 0.24), _raw_wall(short, 3.4, 4.0, 0.05, 0.20), _raw_wall(long, 3.4, 5.0, 0.052, 0.20), inner]
    joined = next(w for w in _bridge_exterior_t_gaps(walls, [], 1.0, load_scene_config(), SceneBuildReport(), {}) if w.id == "F")
    assert joined.members == ["F", long] and joined.p1[0] == pytest.approx(5.0)


def test_a_thick_pier_keeps_its_body_where_asked() -> None:
    from samcloud.bim.scene_builder import SceneBuildReport, _bridge_exterior_t_gaps, _Wall, load_scene_config

    for limit, closed in ((0.25, False), (float("inf"), True)):
        inner = _Wall("P", np.array([3.2, -3.0]), np.array([3.2, -0.1]), 0.15, "interior", ["P"])
        walls = [_raw_wall("F", 0.0, 3.0, 0.0, 0.20), _raw_wall("K", 3.4, 4.8, 0.05, 0.76), inner]
        built = {wall.id: wall for wall in _bridge_exterior_t_gaps(walls, [], 1.0, load_scene_config(), SceneBuildReport(), {}, limit)}
        assert built["F"].thickness == pytest.approx(0.20) and built["K"].thickness == pytest.approx(0.76)  # closed or not
        assert max(built["F"].p1[0], built["F"].p0[0]) == pytest.approx(3.4 if closed else 3.0)


@pytest.mark.parametrize("names", [("A", "B", "Q"), ("Q", "B", "A")])
def test_a_split_wall_remembers_its_original_thickness(names: tuple[str, str, str]) -> None:
    from samcloud.bim.scene_builder import SceneBuildReport, _split_crossings, _trim_overlaps, _Wall, load_scene_config

    cfg, report = load_scene_config(), SceneBuildReport()
    walls = _trim_overlaps([_raw_wall(names[0], 0, 4, 0.0, 0.20, "interior"), _raw_wall(names[1], 1, 3, 0.11, 0.10, "interior")], cfg, report)
    walls = _split_crossings([*walls, _Wall(names[2], np.array([2.0, -1.0]), np.array([2.0, 1.0]), 0.30, "interior", [names[2]])], cfg, report)
    halves = [wall for wall in walls if wall.members == ["B"]]
    assert len(halves) == 2 and all(half.thickness == pytest.approx(0.06) for half in halves)
    # 2 of the 6 cm lie inside the next wall: 4 cm would be left of 10 cm, so the pieces go
    walls = _trim_overlaps([*walls, _raw_wall("C", 0, 4, 0.24, 0.20, "interior")], cfg, report)
    assert not [wall for wall in walls if wall.members == ["B"]]


@pytest.mark.parametrize("names", [("A", "B"), ("B", "A")])
def test_a_thin_wall_that_only_touches_another_is_not_cut(names: tuple[str, str]) -> None:
    from samcloud.bim.scene_builder import SceneBuildReport, _trim_overlaps, load_scene_config

    thick, thin = _raw_wall(names[0], 0, 4, 0.0, 0.20, "interior"), _raw_wall(names[1], 1, 5, 0.1120, 0.025, "interior")
    walls = _trim_overlaps([thick, thin], load_scene_config(), SceneBuildReport())
    assert len(walls) == 2 and thin.length == pytest.approx(4.0) and thin.thickness == pytest.approx(0.025)


@pytest.mark.parametrize("names", [("F", "G"), ("G", "F")])
@pytest.mark.parametrize("y, joined", [(0.065, True), (-0.065, False)])
def test_a_partition_that_reaches_one_piece_only_joins_flush_faces_only(names: tuple[str, str], y: float, joined: bool) -> None:
    from samcloud.bim.scene_builder import SceneBuildReport, _bridge_exterior_t_gaps, _Wall, load_scene_config

    end = -0.16 if joined else 0.20  # touches the thick piece, not the thin one
    inner = _Wall("P", np.array([3.2, end - 3.0 if joined else end + 3.0]), np.array([3.2, end]), 0.10, "interior", ["P"])
    outer = y if joined else -0.10  # the partition stands on the inner side; faces 0 cm or 17.5 cm apart
    walls = [_raw_wall(names[0], 0.0, 3.0, 0.0, 0.33), _raw_wall(names[1], 3.4, 4.5, outer, 0.20), inner]
    result = _bridge_exterior_t_gaps(walls, [], 1.0, load_scene_config(), SceneBuildReport(), {})
    built = {wall.id: wall for wall in result}
    assert max(built[names[0]].p0[0], built[names[0]].p1[0]) == pytest.approx(3.4 if joined else 3.0)  # the gap is closed or not
    assert built[names[0]].thickness == pytest.approx(0.33) and built[names[1]].thickness == pytest.approx(0.20)


def _dedup_of(*pieces, openings=()):
    from samcloud.bim import scene_builder as sb

    plan = make_plan()
    template = plan.walls[0].to_dict()
    plan.walls = [type(plan.walls[0]).from_dict({**template, "id": name, "centreline": [list(a), list(b)], "thickness_m": thickness, "face_a": None, "face_b": None,
                                                "body_id": None, "detected_centreline": None, "detected_thickness_m": None}) for name, a, b, thickness in pieces]
    config = sb.load_scene_config()
    report = sb.SceneBuildReport()
    walls = sb._plan_walls(plan, config, report)
    return {wall.id: wall for wall in sb._dedup(walls, config, report, openings=list(openings), upm=1.0)[0]}


def test_a_wall_that_steps_back_keeps_its_measured_faces():
    walls = _dedup_of(("W115", (0, 0), (1.29, 0), 0.2), ("W119", (0.75, 0.09), (1.85, 0.09), 0.2))
    assert set(walls) == {"W115", "W119"}
    # an uneven end and a piece measured twice stay one wall
    assert len(_dedup_of(("A", (0, 0), (1.29, 0), 0.2), ("B", (0.75, 0.09), (1.40, 0.09), 0.2))) == 1
    assert len(_dedup_of(("A", (0, 0), (1.29, 0), 0.2), ("B", (0.75, 0.02), (1.85, 0.02), 0.2))) == 1


def test_a_pillar_between_two_windows_keeps_the_part_no_window_takes():
    from types import SimpleNamespace

    def window(at):
        return SimpleNamespace(center=(at, 0.0), width_m=1.3)

    pieces = (("W1", (0, 0), (6, 0), 0.37), ("P", (2.51, 0.09), (2.95, 0.09), 0.60))
    pillar = _dedup_of(*pieces, openings=[window(2.035), window(3.585)])["P"]
    assert (min(pillar.p0[0], pillar.p1[0]), max(pillar.p0[0], pillar.p1[0])) == (pytest.approx(2.685), pytest.approx(2.935))
    assert set(_dedup_of(*pieces, openings=[window(2.7)])) == {"W1"}
