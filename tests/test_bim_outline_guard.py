# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outline guards: near-parallel corners, spike removal in room / slab outlines, the export safety net, the edit-gate check."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.bim.core.geometry import compute_wall_geometries
from samcloud.bim.core.model import ElementKind, JoinEnd, JoinType, Scene, Storey, WallJustification
from samcloud.bim.core.model.elements import (
    DoorElement,
    DoorParams,
    OpeningElement,
    OpeningParams,
    SlabElement,
    SlabParams,
    WallElement,
    WallJoinElement,
    WallJoinParams,
    WallParams,
)
from samcloud.bim.extent_guard import element_points, guard_scene_extents
from samcloud.bim.outline_guard import (
    clean_outline,
    clean_ring,
    outline_problems,
    outline_regressions,
    outline_sane,
    plan_bounds,
    robust_bounds,
    safe_line_intersection,
)
from samcloud.bim.plan_model import BuildingPlan, PlanRoom, PlanWall
from samcloud.bim.scene_builder import build_scene

# A room ring whose corner was computed from two nearly parallel edges: one vertex ~974 km away (the real case of the
# indoor demo plan, room R003 after an AI wall edit).
SPIKE = [-974077.4841, -11047.8215]


def _room_ring(spike: bool) -> list[list[float]]:
    ring = [[0.15, 0.15], [2.0, 0.15], [2.9, 0.16], [5.85, 0.15], [5.85, 3.85], [0.15, 3.85]]
    if spike:
        ring.insert(2, SPIKE)  # between two nearly collinear bottom edges
    return ring


# ------------------------------------------------------------------------------------------------- line intersection

def test_safe_line_intersection_regular_corner_is_exact() -> None:
    point = safe_line_intersection((0.0, 0.0), (1.0, 0.0), (3.0, -1.0), (0.0, 2.0), fallback=(2.9, 0.1), max_distance=1.0)
    assert point == pytest.approx([3.0, 0.0])


def test_safe_line_intersection_near_parallel_falls_back() -> None:
    angle = math.radians(1e-4)  # far below the 2 degree guard (the qwen case was ~1e-5 degree)
    fallback = (5.0, 0.07)
    point = safe_line_intersection((0.0, 0.0), (1.0, 0.0), (5.0, 0.07), (math.cos(angle), math.sin(angle)), fallback=fallback, max_distance=1.0)
    assert point == pytest.approx(fallback)


def test_safe_line_intersection_caps_the_miter() -> None:
    angle = math.radians(5.0)  # not parallel, but the intersection is ~11 m away from the shared point
    point = safe_line_intersection((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (math.cos(angle), math.sin(angle)), fallback=(0.0, 0.5), max_distance=2.0)
    assert point == pytest.approx([0.0, 0.5])
    far = safe_line_intersection((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (math.cos(angle), math.sin(angle)), fallback=(0.0, 0.5), max_distance=50.0)
    assert far[1] == pytest.approx(0.0, abs=1e-9) and abs(far[0]) > 10.0


def test_safe_line_intersection_zero_direction_falls_back() -> None:
    point = safe_line_intersection((0.0, 0.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0), fallback=(9.0, 9.0), max_distance=1.0)
    assert point == pytest.approx([9.0, 9.0])


def test_near_parallel_l_join_keeps_square_ends_instead_of_a_far_miter() -> None:
    # a hairpin: wall b folds back along wall a at 1 degree, so the mitre of their faces lies ~11 m behind the corner
    angle = math.radians(1.0)
    a = WallElement(params=WallParams(start=(0.0, 0.0), end=(4.0, 0.0), thickness=0.2, height=2.5, justification=WallJustification.CENTER))
    b = WallElement(params=WallParams(start=(4.0, 0.0), end=(4.0 - 4.0 * math.cos(angle), 4.0 * math.sin(angle)), thickness=0.2, height=2.5))
    join = WallJoinElement(params=WallJoinParams(wall_a=a.id, wall_b=b.id, join_type=JoinType.L, end_a=JoinEnd.END, end_b=JoinEnd.START))
    walls, issues = compute_wall_geometries([a, b], [join])
    assert "too far" in issues[join.id][0]
    for wall in walls.values():
        xs = [p[0] for p in wall.footprint]
        assert max(xs) < 4.5 and min(xs) > -0.5  # no vertex metres beyond the walls


def test_regular_l_join_still_mitred() -> None:
    a = WallElement(params=WallParams(start=(0.0, 0.0), end=(4.0, 0.0), thickness=0.2, height=2.5))
    b = WallElement(params=WallParams(start=(4.0, 0.0), end=(4.0, 3.0), thickness=0.2, height=2.5))
    join = WallJoinElement(params=WallJoinParams(wall_a=a.id, wall_b=b.id, join_type=JoinType.L, end_a=JoinEnd.END, end_b=JoinEnd.START))
    walls, issues = compute_wall_geometries([a, b], [join])
    assert not issues
    assert max(p[0] for p in walls[a.id].footprint) == pytest.approx(4.1)


# ------------------------------------------------------------------------------------------------------ cleaning

def test_clean_outline_removes_far_vertex_and_restores_area() -> None:
    raw = Polygon(_room_ring(spike=True))
    assert raw.length > 1e6
    cleaned, fixes = clean_outline(raw, (0.0, 0.0, 6.0, 4.0))
    assert cleaned is not None and cleaned.is_valid
    assert cleaned.area == pytest.approx(Polygon(_room_ring(spike=False)).area, rel=1e-6)
    assert cleaned.length < 20.0
    assert any("outside" in fix for fix in fixes)


def test_clean_ring_removes_needle_spike_inside_the_bounds() -> None:
    # a needle 2 m long and 1 cm wide (angle ~0.3 degree) that stays inside the plan bounds
    ring = [[0.0, 0.0], [3.0, 0.0], [3.005, 2.0], [3.01, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]
    cleaned, counts = clean_ring(ring, (0.0, 0.0, 6.0, 4.0))
    assert counts["spikes"] >= 1
    assert [3.005, 2.0] not in [list(p) for p in cleaned]
    assert Polygon(cleaned).area == pytest.approx(24.0, abs=0.02)


def test_clean_outline_keeps_a_clean_room_and_small_notches() -> None:
    # a right-angled 1 cm notch (a real wall corner detail) is not a spike
    ring = [[0.0, 0.0], [3.0, 0.0], [3.0, 0.01], [3.01, 0.01], [3.01, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]
    polygon = Polygon(ring)
    cleaned, fixes = clean_outline(polygon, (0.0, 0.0, 6.0, 4.0))
    assert fixes == [] and cleaned is polygon


def test_clean_outline_with_holes_and_invalid_input() -> None:
    hole = [[2.0, 1.0], [2.0, 2.0], SPIKE, [3.0, 2.0], [3.0, 1.0]]
    cleaned, fixes = clean_outline(Polygon(_room_ring(spike=False), [hole]), (0.0, 0.0, 6.0, 4.0))
    assert cleaned is not None and cleaned.is_valid and len(cleaned.interiors) == 1
    assert Polygon(cleaned.interiors[0]).area == pytest.approx(1.0)
    bow_tie = Polygon([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    repaired, fixes = clean_outline(bow_tie, None)
    assert repaired is not None and repaired.is_valid and repaired.area > 0.0
    assert any("make_valid" in fix or "pieces" in fix for fix in fixes)


def test_robust_and_plan_bounds_ignore_the_spike_vertex() -> None:
    points = _room_ring(spike=True) + [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    assert robust_bounds(points) == pytest.approx((0.15, 0.15, 5.85, 3.85))
    plan = _plan(spike=True)
    bounds = plan_bounds(plan)
    assert bounds is not None and bounds[0] > -1.0 and bounds[2] < 7.0
    plan_scaled = _plan(spike=True, upm=2.0)
    assert plan_bounds(plan_scaled, metres=True) == pytest.approx(plan_bounds(plan), abs=1e-9)


# ---------------------------------------------------------------------------------------------- checks / edit gate

def test_outline_problems_and_sane() -> None:
    bounds = (0.0, 0.0, 6.0, 4.0)
    good, bad = _room_ring(spike=False), _room_ring(spike=True)
    assert outline_sane(good, bounds)
    problems = outline_problems({"exterior": bad, "holes": []}, bounds, reference={"exterior": good, "holes": []})
    assert any("outside the plan bounds" in p for p in problems)
    assert any("perimeter grew" in p for p in problems)
    assert not outline_sane(bad, bounds)
    # perimeter growth alone (inside the bounds)
    small = [[1.0, 1.0], [1.5, 1.0], [1.5, 1.5], [1.0, 1.5]]
    assert any("perimeter" in p for p in outline_problems(good, bounds, reference=small))
    assert outline_problems([[0, 0], [1, 1]], bounds)  # unreadable / empty
    assert outline_problems([[0, 0], [float("nan"), 1], [1, 0]], bounds) == ["non-finite coordinates"]


def test_outline_regressions_ignore_problems_the_outline_already_had() -> None:
    bounds = (0.0, 0.0, 6.0, 4.0)
    needle = [[0.0, 0.0], [3.0, 0.0], [3.005, 2.0], [3.01, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]
    moved = [[x, y + (0.05 if y > 3.9 else 0.0)] for x, y in needle]  # an edit moved the top wall by 5 cm
    assert any("spike" in p for p in outline_problems(moved, bounds))
    assert outline_regressions(needle, moved, bounds) == []
    assert outline_regressions(_room_ring(False), _room_ring(True), bounds)


# --------------------------------------------------------------------------------------------- scene / safety net

def _plan(spike: bool, upm: float = 1.0) -> BuildingPlan:
    def wall(wall_id: str, a: tuple[float, float], b: tuple[float, float]) -> PlanWall:
        return PlanWall(id=wall_id, centreline=[[a[0] * upm, a[1] * upm], [b[0] * upm, b[1] * upm]], thickness_m=0.3, kind="exterior")

    walls = [wall("W1", (0, 0), (6, 0)), wall("W2", (6, 0), (6, 4)), wall("W3", (6, 4), (0, 4)), wall("W4", (0, 4), (0, 0))]
    ring = [[x * upm, y * upm] for x, y in _room_ring(spike)]
    area = Polygon(ring).area / (upm * upm)
    room = PlanRoom("R1", "Living", {"exterior": ring, "holes": []}, area, [3.0 * upm, 2.0 * upm])
    return BuildingPlan(project_name="guard", level_id="level_1", level_name="1", units_per_metre=upm, frame={},
                        floor_z=0.0, ceiling_z=2.6 * upm, walls=walls, rooms=[room], openings=[], furniture=[])


def _extent(scene: Scene, kind: ElementKind) -> list[float]:
    points = np.asarray([p for e in scene.elements_of(kind) for p in element_points(e)])
    return [float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())]


def test_build_scene_repairs_a_spiked_room_space_ceiling_and_slab() -> None:
    scene = build_scene(_plan(spike=True))
    build = scene.derived["samcloud_build"]
    for kind in (ElementKind.SPACE, ElementKind.SLAB, ElementKind.CEILING):
        x0, y0, x1, y1 = _extent(scene, kind)
        assert x0 > -0.5 and y0 > -0.5 and x1 < 6.5 and y1 < 4.5, kind
    slab = scene.elements_of(ElementKind.SLAB)[0]
    assert Polygon(slab.params.outline).length < 25.0  # ~6.3 x 4.3 m, closed and flush with the wall outsides
    assert Polygon(slab.params.outline).area == pytest.approx(6.3 * 4.3, rel=0.02)
    assert build["outlines_repaired"] and build["outlines_repaired"][0]["room"] == "R1"
    assert any("outline repaired" in w for w in build["warnings"])
    space = scene.elements_of(ElementKind.SPACE)[0]
    assert space.properties["PlanArea"].value == pytest.approx(Polygon(_room_ring(False)).area, rel=1e-3)
    assert build["room_areas"][0]["plan_m2"] == pytest.approx(build["room_areas"][0]["ifc_m2"], rel=0.05)


def test_build_scene_of_a_clean_plan_reports_nothing() -> None:
    scene = build_scene(_plan(spike=False))
    build = scene.derived["samcloud_build"]
    assert build["outlines_repaired"] == []
    assert build["extent_guard"]["ok"] is True and build["extent_guard"]["checked"] > 0
    assert not any("extent_guard" in w or "outline repaired" in w for w in build["warnings"])


def test_build_scene_guard_can_be_switched_off() -> None:
    scene = build_scene(_plan(spike=True), config={"guard": {"enabled": False}})
    build = scene.derived["samcloud_build"]
    assert build["outlines_repaired"] == [] and build["extent_guard"] == {}


def _guard_scene() -> tuple[Scene, dict[str, str]]:
    scene = Scene()
    storey = Storey(name="1", elevation=0.0, height=2.6)
    scene.storeys[storey.id] = storey
    near = WallElement(storey_id=storey.id, params=WallParams(start=(0.0, 0.0), end=(6.0, 0.0), thickness=0.3, height=2.6))
    far = WallElement(storey_id=storey.id, params=WallParams(start=(0.0, 4.0), end=(9000.0, 4.0), thickness=0.3, height=2.6))
    join = WallJoinElement(params=WallJoinParams(wall_a=near.id, wall_b=far.id, join_type=JoinType.L, end_a=JoinEnd.START, end_b=JoinEnd.START))
    opening = OpeningElement(storey_id=storey.id, params=OpeningParams(host_wall_id=far.id, position_along_axis=1.0, width=0.9, height=2.0))
    door = DoorElement(storey_id=storey.id, params=DoorParams(opening_id=opening.id))
    slab = SlabElement(storey_id=storey.id, params=SlabParams(outline=[(0.0, 0.0), (3.0, 0.0), tuple(SPIKE), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)],
                                                               thickness=0.2, top_elevation=0.0))
    for element in (near, far, join, opening, door, slab):
        scene.add(element)
    return scene, {"near": near.id, "far": far.id, "join": join.id, "opening": opening.id, "door": door.id, "slab": slab.id}


def test_extent_guard_repairs_outlines_and_drops_far_elements_with_dependents() -> None:
    scene, ids = _guard_scene()
    result = guard_scene_extents(scene, (0.0, 0.0, 6.0, 4.0), margin_m=5.0)
    assert result["ok"] is False
    assert [item["element"] for item in result["repaired"]] == [ids["slab"]]
    dropped = {item["element"] for item in result["dropped"]}
    assert dropped == {ids["far"], ids["join"], ids["opening"], ids["door"]}
    assert ids["near"] in scene.elements and ids["far"] not in scene.elements
    slab = scene.elements[ids["slab"]]
    assert max(abs(x) for x, _ in slab.params.outline) <= 6.0 + 1e-9
    assert not scene.check_references()
    assert len(result["warnings"]) == 5 and all(w.startswith("extent_guard:") for w in result["warnings"])


def test_extent_guard_without_bounds_checks_nothing() -> None:
    scene, _ids = _guard_scene()
    count = len(scene.elements)
    result = guard_scene_extents(scene, None)
    assert result["ok"] is True and result["checked"] == 0 and len(scene.elements) == count


def test_element_points_follow_coordinate_keys_only() -> None:
    scene, ids = _guard_scene()
    points = element_points(scene.elements[ids["near"]])
    assert points == [(0.0, 0.0), (6.0, 0.0)]
    assert element_points(scene.elements[ids["door"]]) == []  # doors are placed relative to their host
