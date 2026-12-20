# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Unit tests of the indoor quality checks (samcloud.assistant.quality.indoor) on synthetic plans.

Every check has a good and a bad case.  The plan is an 8 x 5 m flat with two rooms (kitchen | bedroom), a door in the
partition and a window in the south wall.  All coordinates are shifted by a few millimetres so nothing lies on a grid
line, and the bad cases are clearly beyond each threshold (no exact ties).  Nothing here comes from a real project.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon
from shapely.ops import unary_union

from samcloud.assistant.quality import compute_scorecard
from samcloud.assistant.quality import indoor as Q
from samcloud.assistant.quality.common import Skip
from samcloud.assistant.quality.specs import INDOOR_SPECS
from samcloud.bim.plan_model import BuildingPlan, PlanFurniture, PlanOpening, PlanRoom, PlanWall, save_plan_model

OX, OY = 0.013, 0.021
FLOOR_Z, CEILING_Z = 0.20, 2.80
LEVEL = "level_1"
KITCHEN_BOX = (0.15, 0.15, 3.92, 4.88)
BEDROOM_BOX = (4.12, 0.15, 7.89, 4.88)


def P(x: float, y: float) -> list[float]:
    return [round(x + OX, 4), round(y + OY, 4)]


def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)]


def make_wall(wall_id: str, a: tuple[float, float], b: tuple[float, float], thickness: float, kind: str, *,
              height_m: float | None = None, height_source: str = "storey", mid: tuple[float, float] | None = None) -> PlanWall:
    p0, p1 = np.asarray(P(*a)), np.asarray(P(*b))
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    right = np.array([u[1], -u[0]])
    centre = [[float(v) for v in p0]] + ([P(*mid)] if mid else []) + [[float(v) for v in p1]]
    return PlanWall(id=wall_id, centreline=centre, thickness_m=thickness, kind=kind, evidence="face",
                    face_a=[[float(v) for v in p0 + right * thickness / 2], [float(v) for v in p1 + right * thickness / 2]],
                    face_b=[[float(v) for v in p0 - right * thickness / 2], [float(v) for v in p1 - right * thickness / 2]],
                    height_m=height_m, height_source=height_source)


def make_room(room_id: str, name: str, name_en: str | None, box: tuple[float, float, float, float]) -> PlanRoom:
    x0, y0, x1, y1 = box
    return PlanRoom(room_id, name, {"exterior": rect(*box), "holes": []}, (x1 - x0) * (y1 - y0), P((x0 + x1) / 2, (y0 + y1) / 2),
                    name_en=name_en)


def make_furniture(item_id: str, label: str, semantic: str, box: tuple[float, float, float, float], height: float,
                   *, bottom: float = 0.0) -> PlanFurniture:
    return PlanFurniture(item_id, None, label, semantic, None, "A-FURN", rect(*box), z_min=FLOOR_Z + bottom,
                         z_max=FLOOR_Z + bottom + height, z_source="instance_bbox")


def _band(wall: PlanWall) -> Polygon:
    return Polygon(list(wall.face_a) + list(wall.face_b)[::-1])


def make_plan() -> BuildingPlan:
    walls = [
        make_wall("W001", (0.0, 0.0), (8.04, 0.0), 0.30, "exterior"),
        make_wall("W002", (8.04, 0.0), (8.04, 5.03), 0.30, "exterior"),
        make_wall("W003", (8.04, 5.03), (0.0, 5.03), 0.30, "exterior"),
        make_wall("W004", (0.0, 5.03), (0.0, 0.0), 0.30, "exterior"),
        make_wall("W005", (4.02, 0.0), (4.02, 5.03), 0.20, "interior"),
    ]
    rooms = [make_room("R001", "Küche", "Kitchen", KITCHEN_BOX), make_room("R002", "Schlafzimmer", "Bedroom", BEDROOM_BOX)]
    openings = [
        PlanOpening("O001", "door", P(4.02, 2.47), 0.9, math.pi / 2.0, 0.20, host_wall_id="W005", sill_m=0.0, head_m=2.05),
        PlanOpening("O002", "window", P(2.03, 0.0), 1.2, 0.0, 0.30, host_wall_id="W001", sill_m=0.9, head_m=2.1),
    ]
    furniture = [
        make_furniture("F001", "Herd", "stove", (0.43, 4.17, 1.01, 4.73), 0.91),
        make_furniture("F002", "Spüle", "kitchen sink", (1.23, 4.17, 2.02, 4.73), 0.89),
        make_furniture("F003", "Tisch", "table", (1.51, 1.47, 2.62, 2.38), 0.76),
        make_furniture("F004", "Bett", "bed", (5.03, 1.02, 6.61, 3.07), 0.53),
    ]
    body = unary_union([_band(w) for w in walls])
    return BuildingPlan(
        project_name="quality_synthetic", level_id=LEVEL, level_name="EG", units_per_metre=1.0,
        frame={"origin": [0.0, 0.0, 0.0], "scale_factor": 1.0, "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        floor_z=FLOOR_Z, ceiling_z=CEILING_Z, walls=walls, rooms=rooms, openings=openings, furniture=furniture,
        wall_bodies=[{"exterior": [[float(x), float(y)] for x, y in list(body.exterior.coords)[:-1]],
                      "holes": [[[float(x), float(y)] for x, y in list(r.coords)[:-1]] for r in body.interiors]}],
        source={"result_fingerprint": "synthetic"},
    )


def ctx_of(plan: BuildingPlan, project: Path | None = None, plan_file: Path | None = None) -> Q.IndoorContext:
    return Q.IndoorContext(plan=plan, project=project, scope=LEVEL, plan_file=plan_file)


def wall(plan: BuildingPlan, wall_id: str) -> PlanWall:
    return next(w for w in plan.walls if w.id == wall_id)


def fake_scene(slabs: list[list[list[float]]] = (), ceilings: list[tuple[str, list[list[float]]]] = ()) -> SimpleNamespace:
    """A minimal IFC scene: slab outlines and (room id, outline) ceilings, in metres."""
    elements: dict[str, SimpleNamespace] = {}
    for index, outline in enumerate(slabs):
        elements[f"slab-{index}"] = SimpleNamespace(id=f"slab-{index}", kind=SimpleNamespace(value="slab"),
                                                    params=SimpleNamespace(outline=outline, openings=[]), properties={}, space_ids=[])
    for index, (room_id, outline) in enumerate(ceilings):
        space = f"space-{room_id}"
        elements.setdefault(space, SimpleNamespace(id=space, kind=SimpleNamespace(value="space"), params=SimpleNamespace(),
                                                   properties={"PlanRoomId": SimpleNamespace(value=room_id)}, space_ids=[]))
        elements[f"ceiling-{index}"] = SimpleNamespace(id=f"ceiling-{index}", kind=SimpleNamespace(value="ceiling"),
                                                       params=SimpleNamespace(outline=outline), properties={}, space_ids=[space])
    return SimpleNamespace(elements=elements)


@pytest.fixture()
def plan() -> BuildingPlan:
    return make_plan()


# ------------------------------------------------------------------------------------------------- whole scorecard

def test_every_indoor_check_has_a_function_and_a_spec():
    assert [s.id for s in INDOOR_SPECS] == list(Q.FUNCTIONS)


def test_the_clean_synthetic_plan_scores_full_marks(plan):
    card = compute_scorecard(None, LEVEL, kind="indoor", plan=plan)
    evaluated = [c for c in card.checks if not c.skipped]
    failing = {c.id: c.details for c in evaluated if not c.passed}
    assert failing == {}
    assert card.score == pytest.approx(100.0)
    skipped = {c.id for c in card.checks if c.skipped}
    assert skipped == {"indoor.dxf_labels", "indoor.ifc_valid", "indoor.dxf_ifc_match",  # no project directory
                       "indoor.wall_face_fit", "indoor.cloud_coverage", "indoor.missing_furniture",  # no point cloud
                       "indoor.kitchen_plausible",  # no kitchen units in the synthetic flat
                       # P1c realism checks: no project (photos, free-space grid) and no point cloud
                       "indoor.photo_depth", "indoor.photo_edges", "indoor.photo_silhouette", "indoor.seen_empty",
                       "indoor.furniture_fit", "indoor.opening_fit"}
    assert card.hygiene == pytest.approx(100.0) and card.to_dict()["hygiene"] == pytest.approx(100.0)
    assert card.realism is None or card.realism == pytest.approx(100.0)
    assert card.seconds < 30.0


def test_scorecard_reads_plan_model_json_of_the_project(tmp_path, plan):
    from samcloud.assistant.paths import plan_model_path

    path = plan_model_path(tmp_path, LEVEL)
    save_plan_model(plan, path.parent)
    assert path.is_file()
    card = compute_scorecard(tmp_path, LEVEL, kind="indoor")
    assert card.kind == "indoor" and card.scope == LEVEL
    assert card.score == pytest.approx(100.0)


def test_scorecard_without_plan_never_raises(tmp_path):
    card = compute_scorecard(tmp_path, LEVEL, kind="indoor")
    assert card.score == 0.0
    assert all(c.details.startswith("error:") and not c.passed for c in card.checks)
    assert card.notes and "model not readable" in card.notes[0]


def test_scorecard_accepts_a_plan_dict_and_a_broken_check_scores_zero(plan, monkeypatch):
    def broken(_ctx):
        raise RuntimeError("boom")

    monkeypatch.setitem(Q.FUNCTIONS, "indoor.room_names", broken)
    card = compute_scorecard(None, LEVEL, kind="indoor", plan=plan.to_dict())
    check = card.check("indoor.room_names")
    assert check.score == 0.0 and not check.passed and check.details.startswith("error: RuntimeError")
    assert 90.0 < card.score < 100.0


# --------------------------------------------------------------------------------------------------- geometry checks

def test_extent_good(plan):
    check = Q.check_extent(ctx_of(plan))
    assert check.passed and check.score == 1.0


def test_extent_far_spike_scores_zero(plan):
    plan.rooms[1].polygon["exterior"].insert(2, [974_077.48, -11_047.82])
    check = Q.check_extent(ctx_of(plan))
    assert not check.passed and check.score == 0.0
    assert check.element_ids == ["R002"]
    assert "repair that outline" in check.details


def test_extent_moderate_overhang_is_partial(plan):
    plan.furniture[3].footprint = rect(5.03, 1.02, 12.47, 3.07)  # 4.4 m beyond the east wall
    check = Q.check_extent(ctx_of(plan))
    assert not check.passed and 0.0 < check.score < 1.0
    assert check.element_ids == ["F004"]


def test_outline_clean_good(plan):
    assert Q.check_outline_clean(ctx_of(plan)).passed


def test_outline_clean_flags_sliver_room(plan):
    plan.rooms.append(make_room("R003", "Abstellraum", "Storage", (0.37, 2.51, 3.71, 2.59)))
    check = Q.check_outline_clean(ctx_of(plan))
    assert not check.passed and check.element_ids == ["R003"]
    assert "sliver" in check.details
    assert check.score == pytest.approx(2 / 3)


def test_outline_clean_flags_needle_spike(plan):
    ring = plan.rooms[0].polygon["exterior"]
    ring.insert(2, P(3.93, 2.51))
    ring.insert(3, P(7.21, 2.53))
    ring.insert(4, P(3.93, 2.55))
    check = Q.check_outline_clean(ctx_of(plan))
    assert not check.passed and "R001" in check.element_ids


def test_floor_closed_good_on_the_real_scene(plan):
    check = Q.check_floor_closed(ctx_of(plan))
    assert check.passed, check.details
    assert check.metrics["slabs"] >= 1


def test_floor_closed_flags_uncovered_room(plan):
    ctx = ctx_of(plan)
    ctx.__dict__["scene"] = fake_scene(slabs=[rect(0.0, 0.0, 8.04, 5.03)[:2] + [P(8.04, 2.53), P(0.0, 2.53)]])
    check = Q.check_floor_closed(ctx)
    assert not check.passed
    assert set(check.element_ids) == {"R001", "R002"}
    assert 0.4 < check.score < 0.6


def test_ceiling_closed_good_on_the_real_scene(plan):
    check = Q.check_ceiling_closed(ctx_of(plan))
    assert check.passed, check.details


def test_ceiling_closed_flags_missing_ceiling_and_low_height(plan):
    plan.rooms[1].ceiling_z = FLOOR_Z + 1.53  # 1.53 m room height
    ctx = ctx_of(plan)
    ctx.__dict__["scene"] = fake_scene(ceilings=[("R002", rect(*BEDROOM_BOX))])
    check = Q.check_ceiling_closed(ctx)
    assert not check.passed
    assert set(check.element_ids) == {"R001", "R002"}
    assert "R001 ceiling covers 0 %" in check.details
    assert "ceiling height 1.53 m" in check.details


def test_walls_to_ceiling_good(plan):
    for item in plan.walls:
        item.height_m = 2.6
    assert Q.check_walls_to_ceiling(ctx_of(plan)).passed


def test_walls_to_ceiling_flags_low_and_too_high_walls(plan):
    wall(plan, "W005").height_m = 1.07
    wall(plan, "W002").height_m = 3.41
    check = Q.check_walls_to_ceiling(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"W005", "W002"}
    assert check.score == pytest.approx(1 - 2 / 5)


def test_walls_to_ceiling_measured_low_wall_is_only_a_hint(plan):
    wall(plan, "W005").height_m = 1.07
    wall(plan, "W005").height_source = "points"
    check = Q.check_walls_to_ceiling(ctx_of(plan))
    assert check.passed and "measured low walls" in check.details and "W005" in check.details


def test_wall_geometry_good(plan):
    assert Q.check_wall_geometry(ctx_of(plan)).passed


def test_wall_geometry_flags_bent_thick_and_thin_exterior_walls(plan):
    plan.walls[4] = make_wall("W005", (4.02, 0.0), (4.02, 5.03), 0.20, "interior", mid=(4.23, 2.51))  # 0.21 m bow
    wall(plan, "W002").thickness_m = 1.27
    wall(plan, "W004").thickness_m = 0.07
    check = Q.check_wall_geometry(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"W005", "W002", "W004"}
    assert "not straight" in check.details and "thickness 1.27 m" in check.details and "exterior wall only 0.07 m" in check.details


def test_rooms_enclosed_good(plan):
    check = Q.check_rooms_enclosed(ctx_of(plan))
    assert check.passed and check.score > 0.97


def test_rooms_enclosed_flags_missing_wall(plan):
    plan.walls = [w for w in plan.walls if w.id != "W003"]
    check = Q.check_rooms_enclosed(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"R001", "R002"}
    assert check.metrics["longest_gap_m"] > 3.0


# ------------------------------------------------------------------------------------------------- names and content

def test_room_names_good(plan):
    assert Q.check_room_names(ctx_of(plan)).passed


def test_room_names_flags_generic_empty_and_untranslated(plan):
    plan.rooms[0].name, plan.rooms[0].name_en = "Raum 2", "Room 2"
    plan.rooms[1].name, plan.rooms[1].name_en = "", None
    plan.rooms.append(make_room("R003", "Xyzkammer", None, (0.37, 2.51, 1.71, 3.83)))
    check = Q.check_room_names(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"R001", "R002", "R003"}
    assert "not specific" in check.details and "has no name" in check.details and "no English name" in check.details
    assert check.score == pytest.approx((0.5 + 0.0 + 0.5) / 3)


def test_room_name_fits_good(plan):
    assert Q.check_room_name_fits(ctx_of(plan)).passed


def test_room_name_fits_flags_kitchen_named_bedroom(plan):
    plan.rooms[0].name, plan.rooms[0].name_en = "Schlafzimmer", "Bedroom"
    check = Q.check_room_name_fits(ctx_of(plan))
    assert not check.passed and check.element_ids == ["R001"]
    assert "contains a stove" in check.details or "named bedroom" in check.details


def test_room_name_fits_flags_bath_without_fixtures(plan):
    plan.rooms[1].name, plan.rooms[1].name_en = "Bad", "Bathroom"
    check = Q.check_room_name_fits(ctx_of(plan))
    assert not check.passed and check.element_ids == ["R002"]
    assert "named bath" in check.details


# ---------------------------------------------------------------------------------------------------------- openings

def test_openings_in_walls_good(plan):
    assert Q.check_openings_in_walls(ctx_of(plan)).passed


def test_openings_in_walls_flags_missing_host_and_offset(plan):
    plan.openings[0].host_wall_id = None
    plan.openings[1].center = P(2.03, 1.13)  # 1.1 m inside the room, beside its wall
    check = Q.check_openings_in_walls(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"O001", "O002"}
    assert "no host wall" in check.details and "beside its wall" in check.details


def test_doors_connect_good(plan):
    assert Q.check_doors_connect(ctx_of(plan)).passed


def test_doors_connect_flags_door_with_one_room_on_both_sides(plan):
    plan.openings[0].center = P(2.03, 2.51)
    plan.openings[0].axis_angle = 0.0
    check = Q.check_doors_connect(ctx_of(plan))
    assert not check.passed and check.element_ids == ["O001"]
    assert "R001 on both sides" in check.details


def test_windows_exterior_good(plan):
    assert Q.check_windows_exterior(ctx_of(plan)).passed


def test_windows_exterior_flags_window_in_partition(plan):
    plan.openings[1].center = P(4.02, 3.61)
    plan.openings[1].axis_angle = math.pi / 2.0
    plan.openings[1].host_wall_id = "W005"
    check = Q.check_windows_exterior(ctx_of(plan))
    assert not check.passed and check.element_ids == ["O002"]
    assert "interior wall" in check.details


# --------------------------------------------------------------------------------------------------------- furniture

def test_furniture_clear_of_walls_good(plan):
    assert Q.check_furniture_clear_of_walls(ctx_of(plan)).passed


def test_furniture_clear_of_walls_flags_bed_in_wall(plan):
    plan.furniture[3].footprint = rect(6.83, 1.02, 8.17, 3.07)  # half of it in the east wall
    check = Q.check_furniture_clear_of_walls(ctx_of(plan))
    assert not check.passed and check.element_ids == ["F004"]


def test_furniture_heights_good(plan):
    assert Q.check_furniture_heights(ctx_of(plan)).passed


def test_furniture_heights_flags_tall_table_and_object_above_ceiling(plan):
    plan.furniture[2].z_max = FLOOR_Z + 2.07  # table 2.07 m
    plan.furniture[0].z_min, plan.furniture[0].z_max = FLOOR_Z + 1.9, FLOOR_Z + 3.11  # above the 2.6 m ceiling
    check = Q.check_furniture_heights(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"F001", "F003"}
    assert "above the ceiling" in check.details and "expected 0.40-1.20 m" in check.details


def test_furniture_heights_skips_without_measured_heights(plan):
    for item in plan.furniture:
        item.z_min = item.z_max = None
    with pytest.raises(Skip):
        Q.check_furniture_heights(ctx_of(plan))


def test_furniture_tokens_and_room_types():
    item = SimpleNamespace(semantic_label="kitchen sink", label="Spüle", catalogue_kind=None)
    tokens = Q.furniture_tokens(item)
    assert "kitchen_sink" in tokens and "washbasin" not in tokens
    assert Q.room_types("Bad / Bathroom") == {"bath"}
    assert Q.height_rule(SimpleNamespace(catalogue_kind=None, semantic_label="bed", label="Bett")) == (0.2, 1.45)


# -------------------------------------------------------------------------------------------------------- wall graph

def test_walls_no_duplicates_good(plan):
    assert Q.check_walls_no_duplicates(ctx_of(plan)).passed


def test_walls_no_duplicates_flags_overlapping_wall(plan):
    plan.walls.append(make_wall("W006", (0.53, 0.03), (6.97, 0.03), 0.28, "exterior"))
    check = Q.check_walls_no_duplicates(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"W001", "W006"}


def test_walls_no_stubs_good(plan):
    assert Q.check_walls_no_stubs(ctx_of(plan)).passed


def test_walls_no_stubs_flags_tiny_and_orphan_pieces(plan):
    plan.walls.append(make_wall("W007", (2.03, 3.51), (2.21, 3.51), 0.12, "partition"))  # 0.18 m
    plan.walls.append(make_wall("W008", (5.53, 3.83), (5.97, 3.83), 0.12, "partition"))  # 0.44 m, free
    check = Q.check_walls_no_stubs(ctx_of(plan))
    assert not check.passed and set(check.element_ids) == {"W007", "W008"}


# ----------------------------------------------------------------------------------------------------------- exports

def _write_dxf(path: Path, plan: BuildingPlan, *, doors: bool = True, windows: bool = True) -> None:
    import ezdxf

    document = ezdxf.new("R2010")
    space = document.modelspace()
    for room in plan.rooms:
        x, y = room.label_point
        space.add_text(f"{room.name}", dxfattribs={"layer": "A-AREA-IDEN", "insert": (x + 0.011, y + 0.017)})
        space.add_text(f"{room.area_m2:.1f} m²", dxfattribs={"layer": "A-AREA-IDEN", "insert": (x + 0.013, y - 0.31)})
    for opening in plan.openings:
        x, y = opening.center
        if opening.kind == "door" and doors:
            space.add_text("Tür 90", dxfattribs={"layer": "A-DOOR-IDEN", "insert": (x + 0.27, y + 0.13)})
        if opening.kind == "window" and windows:
            space.add_text("Fenster 120", dxfattribs={"layer": "A-WIND-IDEN", "insert": (x + 0.19, y + 0.41)})
    document.saveas(path)


def _export(tmp_path: Path, plan: BuildingPlan, *, language: str = "de", **kwargs) -> Path:
    export_dir = tmp_path / "products" / "dxf" / "export"
    export_dir.mkdir(parents=True)
    _write_dxf(export_dir / "plan_clean.dxf", plan, **kwargs)
    (export_dir / "last_export.json").write_text(json.dumps({"level": LEVEL, "files": ["plan_clean.dxf"], "coordinates": "local",
                                                             "language": language}), encoding="utf-8")
    return tmp_path


def test_dxf_labels_good(tmp_path, plan, monkeypatch):
    monkeypatch.setattr(Q, "_current_language", lambda: "de")
    check = Q.check_dxf_labels(ctx_of(plan, _export(tmp_path, plan)))
    assert check.passed and check.score == pytest.approx(1.0), check.details


def test_dxf_labels_flags_unlabelled_openings_and_wrong_language(tmp_path, plan, monkeypatch):
    from samcloud.dxf.text_language import record_dxf_language

    monkeypatch.setattr(Q, "_current_language", lambda: "de")
    project = _export(tmp_path, plan, language="en", doors=False, windows=False)
    # the export asked for English, the file holds German texts: wrong language
    record_dxf_language(project / "products" / "dxf" / "export" / "plan_clean.dxf", "de")
    check = Q.check_dxf_labels(ctx_of(plan, project))
    assert not check.passed and set(check.element_ids) == {"O001", "O002"}
    assert "DXF labels are in 'de', the export asked for 'en'" in check.details
    assert check.score == pytest.approx(0.5 * 0.6)


def test_dxf_labels_language_follows_the_requested_export_language(tmp_path, plan, monkeypatch):
    monkeypatch.setattr(Q, "_current_language", lambda: "en")
    project = _export(tmp_path, plan)  # German asked for and written: right although the UI is English
    assert Q.check_dxf_labels(ctx_of(plan, project)).passed
    info_path = project / "products" / "dxf" / "export" / "last_export.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.pop("language")  # no language recorded: German pipeline texts against the English UI
    info_path.write_text(json.dumps(info), encoding="utf-8")
    check = Q.check_dxf_labels(ctx_of(plan, project))
    assert not check.passed and check.score == pytest.approx(0.6)
    assert "DXF labels are in 'de', the export asked for 'en'" in check.details


def test_dxf_labels_skips_without_export(tmp_path, plan):
    with pytest.raises(Skip):
        Q.check_dxf_labels(ctx_of(plan, tmp_path))


def _bim(tmp_path: Path, *, express: int = 0, ids: int = 0, spaces: tuple[int, int] = (2, 2)) -> Path:
    level = tmp_path / "products" / "bim" / LEVEL
    level.mkdir(parents=True)
    (level / "export.json").write_text(json.dumps({"ifc": "level_1.ifc"}), encoding="utf-8")
    (level / "level_1.validation.json").write_text(json.dumps({
        "express_findings": [{"rule": f"r{i}"} for i in range(express)], "ids_failures": [{"spec": f"s{i}"} for i in range(ids)]}),
        encoding="utf-8")
    (level / "qa.json").write_text(json.dumps({"consistency": {"spaces": {"ifc_spaces": spaces[0], "plan_rooms": spaces[1]}},
                                               "warnings": []}), encoding="utf-8")
    return tmp_path


def test_ifc_valid_good(tmp_path, plan):
    check = Q.check_ifc_valid(ctx_of(plan, _bim(tmp_path)))
    assert check.passed and check.score == 1.0


def test_ifc_valid_flags_findings_and_count_mismatch(tmp_path, plan):
    check = Q.check_ifc_valid(ctx_of(plan, _bim(tmp_path, express=2, ids=1, spaces=(1, 2))))
    assert not check.passed
    assert check.score == pytest.approx(1.0 - 0.5 - 0.25 - 0.1)
    assert "2 EXPRESS" in check.details and "1 IDS" in check.details and "spaces plan 2 vs IFC 1" in check.details


def test_ifc_valid_skips_without_export(tmp_path, plan):
    with pytest.raises(Skip):
        Q.check_ifc_valid(ctx_of(plan, tmp_path))


def test_check_functions_do_not_modify_the_plan(plan):
    before = copy.deepcopy(plan.to_dict())
    compute_scorecard(None, LEVEL, kind="indoor", plan=plan)
    assert plan.to_dict() == before
