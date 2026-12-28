# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Visibility guard tests for indoor window coverage, settled deletions, and wall-deletion loopholes."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import CEILING_Z, FLOOR_Z, make_plan
from samcloud.assistant.edits import Change, EditError, EditOp, Proposal
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.assistant.visible_guard import KEY, check_indoor
from samcloud.bim.plan_model import PlanOpening


def _empty_cloud() -> ProjectCloud:
    return ProjectCloud(
        np.zeros((0, 3), dtype=float),
        np.zeros(0, dtype=np.uint8),
        units_per_metre=1.0,
        floor_z=FLOOR_Z,
        ceiling_z=CEILING_Z,
    )


def test_settled_window_deletion_stays_accepted_when_loss_barely_worsens() -> None:
    before = make_plan()
    before.openings.append(
        PlanOpening(
            "O003", "window", [2.02, 0.0], 1.16, 0.0, 0.30,
            host_wall_id="W001", sill_m=0.9, head_m=2.1, evidence="synthetic",
        )
    )
    after = copy.deepcopy(before)
    after.openings = [item for item in after.openings if item.id != "O002"]
    changes = [Change("O002", "opening", "removed", None, None)]
    cloud = _empty_cloud()

    passed: list[dict[str, Any]] = []
    check_indoor(before, after, changes, {}, cloud, before, settled=(), passed=passed)
    assert len(passed) == 1
    assert passed[0]["kind"] == "window" and passed[0]["loss"] == pytest.approx(0.04, abs=1e-3)

    drifted_before = copy.deepcopy(before)
    replacement = next(item for item in drifted_before.openings if item.id == "O003")
    replacement.center = [2.04, 0.0]
    replacement.width_m = 1.12  # leaves 0.08 m uncovered (> 0.05 m tolerance, within SETTLED_MORE)
    drifted_after = copy.deepcopy(drifted_before)
    drifted_after.openings = [item for item in drifted_after.openings if item.id != "O002"]

    with pytest.raises(EditError) as refused:
        check_indoor(drifted_before, drifted_after, changes, {}, cloud, drifted_before)
    assert refused.value.key == KEY

    replayed_passed: list[dict[str, Any]] = []
    check_indoor(drifted_before, drifted_after, changes, {}, cloud, drifted_before, settled=passed, passed=replayed_passed)
    assert replayed_passed == passed

    larger_before = copy.deepcopy(before)
    smaller = next(item for item in larger_before.openings if item.id == "O003")
    smaller.center = [2.20, 0.0]
    smaller.width_m = 0.80  # 0.40 m uncovered (> 0.04 + SETTLED_MORE)
    larger_after = copy.deepcopy(larger_before)
    larger_after.openings = [item for item in larger_after.openings if item.id != "O002"]
    with pytest.raises(EditError) as too_much:
        check_indoor(larger_before, larger_after, changes, {}, cloud, larger_before, settled=passed)
    assert too_much.value.key == KEY


def test_glass_front_without_wall_points_but_with_window_points_stays() -> None:
    plan = make_plan()
    glass_front = next(item for item in plan.openings if item.id == "O002")
    glass_front.sill_m = 0.0
    glass_front.head_m = 2.3

    xs = np.linspace(1.5, 2.5, 10)
    zs = FLOOR_Z + np.linspace(1.0, 2.0, 5)
    pts = np.array([[x, 0.0, z] for x in xs for z in zs], dtype=float)
    cls = np.full(len(pts), 6, dtype=np.uint8)
    cloud = ProjectCloud(pts, cls, units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=CEILING_Z)

    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    with pytest.raises(EditError) as err:
        proposal.apply(EditOp("delete_wall", "W001", {}))
    assert err.value.key == KEY and "O002" in err.value.message
    assert any(item.id == "O002" for item in proposal.plan.openings)


def test_hallucinated_wall_with_glazed_door_in_empty_space_can_be_deleted() -> None:
    plan = make_plan()
    glazed_door = next(item for item in plan.openings if item.id == "O001")
    glazed_door.glazed = True

    proposal = Proposal(plan)
    proposal.visible_cloud = _empty_cloud
    proposal.apply(EditOp("delete_wall", "W005", {}))
    assert all(wall.id != "W005" for wall in proposal.plan.walls)
    assert all(opening.id != "O001" for opening in proposal.plan.openings)
