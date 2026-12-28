# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Deterministic tests for visible_guard window-closure flushness and whole-wall deletion (Points 1 & 7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from assistant_synthetic import CEILING_Z, FLOOR_Z, _wall, make_cloud_points, make_plan
from samcloud.assistant import visible_guard
from samcloud.assistant.edits import EditError, EditOp, Proposal
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.bim.plan_model import PlanOpening


def _plane_points(
    rng: np.random.Generator,
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    y_val: float,
    *,
    step: float = 0.06,
    noise: float = 0.004,
) -> np.ndarray:
    xs = np.arange(x0 + 0.02, x1 - 0.01, step)
    zs = np.arange(z0 + 0.02, z1 - 0.01, step)
    gx, gz = np.meshgrid(xs, zs)
    n = gx.size
    return np.column_stack(
        (
            gx.ravel() + rng.normal(0.0, noise * 0.25, n),
            np.full(n, y_val) + rng.normal(0.0, noise, n),
            FLOOR_Z + gz.ravel() + rng.normal(0.0, noise * 0.25, n),
        )
    )


def _cloud_with_opening_fill(
    plan,
    fills: list[tuple[float, float, float, float, float, float, int]],
    *,
    seed: int = 11,
    skip_w001_sides: tuple[float, ...] = (),
    step: float = 0.06,
) -> ProjectCloud:
    base = make_cloud_points(plan, seed=seed)
    xyz, cls = base["xyz"], base["cls"]
    if skip_w001_sides:
        keep = np.ones(len(xyz), dtype=bool)
        for sign in skip_w001_sides:
            in_w001_ref = (
                (cls == 2)
                & (xyz[:, 0] >= 0.4)
                & (xyz[:, 0] <= 3.6)
                & (xyz[:, 1] * sign > 0.0)
                & (np.abs(xyz[:, 1]) <= 0.3)
            )
            keep &= ~in_w001_ref
        xyz, cls = xyz[keep], cls[keep]
    rng = np.random.default_rng(seed)
    extra_xyz = [xyz]
    extra_cls = [cls]
    for x0, x1, z0, z1, y_val, noise, code in fills:
        pts = _plane_points(rng, x0, x1, z0, z1, y_val, step=step, noise=noise)
        extra_xyz.append(pts)
        extra_cls.append(np.full(len(pts), code, dtype=np.uint8))
    return ProjectCloud(
        np.vstack(extra_xyz),
        np.concatenate(extra_cls),
        units_per_metre=1.0,
        floor_z=FLOOR_Z,
        ceiling_z=CEILING_Z,
    )


def test_blinds_recessed_004m_are_rejected_with_clear_reason() -> None:
    plan = make_plan()
    # 95% wall-class points (plus 5% unknown) recessed 0.04 m behind the interior wall face (0.15 -> 0.11).
    cloud = _cloud_with_opening_fill(
        plan,
        [(1.4, 2.6, 0.9, 2.1, 0.11, 0.004, 2), (1.4, 2.6, 0.9, 2.1, -0.11, 0.004, 2)],
        seed=101,
    )
    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    with pytest.raises(EditError) as raised:
        proposal.apply(EditOp("delete_opening", "O002", {}))
    assert raised.value.key == visible_guard.KEY
    assert "blinds or curtain" in str(raised.value).lower()


def test_curtain_010m_in_front_keeps_window() -> None:
    plan = make_plan()
    # Curtain 0.10 m in front of the interior wall face (0.15 + 0.10 = 0.25).
    cloud_front = _cloud_with_opening_fill(plan, [(1.4, 2.6, 0.9, 2.1, 0.25, 0.004, 2)], seed=102)
    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud_front
    with pytest.raises(EditError) as raised:
        proposal.apply(EditOp("delete_opening", "O002", {}))
    assert raised.value.key in (visible_guard.KEY, visible_guard.KEY_HOLE)
    assert "O002" in {o.id for o in proposal.plan.openings}

    # Curtain 0.10 m in front of window plane inside the wall band (0.05 vs wall face 0.15).
    cloud_band = _cloud_with_opening_fill(plan, [(1.4, 2.6, 0.9, 2.1, 0.05, 0.004, 2)], seed=103, step=0.03)
    proposal2 = Proposal(plan)
    proposal2.visible_cloud = lambda: cloud_band
    with pytest.raises(EditError) as raised2:
        proposal2.apply(EditOp("delete_opening", "O002", {}))
    assert raised2.value.key == visible_guard.KEY
    assert "blinds or curtain" in str(raised2.value).lower()


def test_flush_closed_wall_with_8mm_noise_allows_deletion() -> None:
    plan = make_plan()
    cloud = _cloud_with_opening_fill(
        plan,
        [(1.4, 2.6, 0.9, 2.1, 0.15, 0.008, 2), (1.4, 2.6, 0.9, 2.1, -0.15, 0.008, 2)],
        seed=104,
    )
    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    proposal.apply(EditOp("delete_opening", "O002", {}))
    assert "O002" not in {o.id for o in proposal.plan.openings}


def test_half_covered_window_stays() -> None:
    plan = make_plan()
    # Left half flush and dense (>400 wall pts/m2 overall), right half open.
    cloud = _cloud_with_opening_fill(
        plan,
        [(1.4, 2.0, 0.9, 2.1, 0.15, 0.004, 2), (1.4, 2.0, 0.9, 2.1, -0.15, 0.004, 2)],
        seed=105,
        step=0.03,
    )
    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    with pytest.raises(EditError) as raised:
        proposal.apply(EditOp("delete_opening", "O002", {}))
    assert raised.value.key == visible_guard.KEY
    assert "85%" in str(raised.value)


def test_unverified_side_or_glazing_still_blocks_deletion() -> None:
    plan = make_plan()
    # Opening has points on +y side, but no comparison points beside/above on +y side -> not proven.
    cloud = _cloud_with_opening_fill(
        plan,
        [(1.4, 2.6, 0.9, 2.1, 0.15, 0.004, 2)],
        seed=106,
        skip_w001_sides=(1.0,),
    )
    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    with pytest.raises(EditError):
        proposal.apply(EditOp("delete_opening", "O002", {}))

    # Existing glazing protection stays active even with flush wall-class points.
    plan_glazed = make_plan()
    plan_glazed.openings[1].evidence = "scan_glazing"
    cloud_flush = _cloud_with_opening_fill(
        plan_glazed,
        [(1.4, 2.6, 0.9, 2.1, 0.15, 0.004, 2), (1.4, 2.6, 0.9, 2.1, -0.15, 0.004, 2)],
        seed=107,
    )
    proposal_glazed = Proposal(plan_glazed)
    proposal_glazed.visible_cloud = lambda: cloud_flush
    with pytest.raises(EditError):
        proposal_glazed.apply(EditOp("delete_opening", "O002", {}))


def test_invented_wall_with_glazed_door_is_deletable_while_real_wall_with_window_stays() -> None:
    plan = make_plan()
    # Invented wall in empty space (no points in the cloud) hosting a glazed door.
    plan.walls.append(_wall("W006", (5.5, 3.6), (7.5, 3.6), 0.20, "interior"))
    plan.openings.append(
        PlanOpening(
            "O003",
            "door",
            [6.5, 3.6],
            0.9,
            0.0,
            0.20,
            host_wall_id="W006",
            glazed=True,
            sill_m=0.0,
            head_m=2.05,
            evidence="synthetic",
        )
    )
    pts = make_cloud_points(make_plan(), seed=7)
    cloud = ProjectCloud(pts["xyz"], pts["cls"], units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=CEILING_Z)

    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    proposal.apply(EditOp("delete_wall", "W006", {}))
    assert "W006" not in {w.id for w in proposal.plan.walls}
    assert "O003" not in {o.id for o in proposal.plan.openings}

    # Real wall W001 (with scan points) hosting window O002 cannot be deleted.
    with pytest.raises(EditError):
        proposal.apply(EditOp("delete_wall", "W001", {}))
    assert "W001" in {w.id for w in proposal.plan.walls}
    assert "O002" in {o.id for o in proposal.plan.openings}
