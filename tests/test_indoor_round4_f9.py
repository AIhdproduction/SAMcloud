# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Round 4 indoor fixes (F9): deleted upper cabinet leaves no X in the DXF, assistant heights reach the IFC, ceiling switch."""

from __future__ import annotations

import yaml
from shapely.geometry import Polygon

from assistant_synthetic import FLOOR_Z, make_plan, make_result
from samcloud.assistant.dxf_patch import apply_dxf_patch
from samcloud.assistant.edits import EditOp, Proposal, furniture_height_m
from samcloud.bim.plan_model import PlanFurniture
from samcloud.bim.scene_builder import MEASURED_Z_SOURCES, build_scene
from samcloud.core.paths import CONFIG_DIRECTORY

UPPER = [[5.0, 4.5], [6.6, 4.5], [6.6, 4.85], [5.0, 4.85]]
BASE_RUN = [[4.8, 4.2], [7.0, 4.2], [7.0, 4.85], [4.8, 4.85]]


def _kitchen_plan():
    plan = make_plan()
    plan.furniture.append(PlanFurniture("F002", None, "Unterschrank", "kitchen counter", "kitchen_base", "A-EINB", BASE_RUN,
                                        z_min=FLOOR_Z, z_max=FLOOR_Z + 0.9, z_source="points", default_height_m=0.9))
    plan.furniture.append(PlanFurniture("F003", None, "Oberschrank", "upper cabinet", "upper_cabinet", "A-OBEN", UPPER,
                                        z_min=FLOOR_Z + 1.4, z_max=FLOOR_Z + 2.2, z_source="points", default_z_m=[1.4, 2.2]))
    return plan


def _with_cross(result):
    upper = result.layers["A-OBEN"]
    upper[:] = [e for e in upper if e.get("closed")]
    upper.append({"type": "polyline", "points": [UPPER[0], UPPER[2]], "closed": False, "_upper_cross": True})
    upper.append({"type": "polyline", "points": [UPPER[1], UPPER[3]], "closed": False, "_upper_cross": True})
    return result


def _patched(op):
    base = _kitchen_plan()
    result = _with_cross(make_result(base))
    proposal = Proposal(base)
    proposal.apply(op)
    return result, apply_dxf_patch(result, base, proposal.plan, proposal.changes)


def test_deleted_upper_cabinet_leaves_no_cross_lines() -> None:
    result, patched = _patched(EditOp("delete_furniture", "F003", {}))
    assert sum(1 for e in result.layers["A-OBEN"] if e.get("_upper_cross")) == 2
    assert patched.layers["A-OBEN"] == []
    # the base run below the deleted cabinet is untouched
    assert len(patched.layers["A-EINB"]) == len(result.layers["A-EINB"]) == 1


def test_deleting_the_base_run_keeps_the_upper_cabinet_cross() -> None:
    _result, patched = _patched(EditOp("delete_furniture", "F002", {}))
    assert patched.layers["A-EINB"] == []
    assert sum(1 for e in patched.layers["A-OBEN"] if e.get("_upper_cross")) == 2


def test_moved_upper_cabinet_takes_its_cross_along() -> None:
    _result, patched = _patched(EditOp("move_furniture", "F003", {"dx_m": -1.0, "dy_m": 0.0}))
    crosses = [e for e in patched.layers["A-OBEN"] if e.get("_upper_cross")]
    assert len(crosses) == 2
    corners = {(round(p[0], 6), round(p[1], 6)) for p in next(e for e in patched.layers["A-OBEN"] if e.get("closed"))["points"]}
    assert corners == {(round(x - 1.0, 6), round(y, 6)) for x, y in UPPER}
    ends = {(round(p[0], 6), round(p[1], 6)) for cross in crosses for p in cross["points"]}
    assert ends == corners


def test_assistant_heights_are_measured_heights_in_ifc_and_dxf_label() -> None:
    assert {"assistant", "user", "points", "instance_bbox"} <= MEASURED_Z_SOURCES
    plan = _kitchen_plan()
    upper = plan.furniture[-1]
    upper.z_source = "assistant"  # what the review's height edit leaves behind
    assert abs(furniture_height_m(plan, upper) - 2.2) < 1e-9
    scene = build_scene(plan)
    element = next(e for e in scene.elements.values() if getattr(e, "tag", None) == "F003")
    assert abs((element.params.z_bottom - FLOOR_Z) - 1.4) < 1e-6
    assert abs((element.params.z_top - FLOOR_Z) - 2.2) < 1e-6


def test_closed_ceiling_over_the_wall_tops_is_the_default() -> None:
    data = yaml.safe_load((CONFIG_DIRECTORY / "bim_scene.yaml").read_text(encoding="utf-8"))
    assert data["ceiling"]["cover_walls"] is True
    plan = make_plan()
    scene = build_scene(plan)
    kinds: dict[str, list] = {}
    for element in scene.elements.values():
        kinds.setdefault(element.kind.value, []).append(element)
    ceilings = [Polygon([tuple(p[:2]) for p in e.params.outline]).buffer(0) for e in kinds["ceiling"]]
    slab = Polygon([tuple(p[:2]) for p in kinds["slab"][0].params.outline]).buffer(0)
    from shapely.ops import unary_union

    covered = unary_union(ceilings)
    assert slab.difference(covered).area < 0.01 * slab.area  # the wall tops are covered too
