# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wall-joint checks, overlap absorption, collision warnings, connected parts and replay."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from assistant_synthetic import CEILING_Z, FLOOR_Z, FRAME_ORIGIN, LEVEL_ID, _wall, make_plan, make_result, renumbered_recompute
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.dxf_patch import apply_dxf_patch
from samcloud.assistant.edits import EditError, EditOp, Proposal, diff_plans, wall_band
from samcloud.assistant.history import History, ensure_applied
from samcloud.assistant.paths import plan_model_path
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.tools import ToolContext, dispatch, tool_specs
from samcloud.bim.plan_model import BuildingPlan, PlanOpening, PlanRoom, load_plan_model, save_plan_model


def _make_flat_case(*, with_pillar: bool = False) -> BuildingPlan:
    """Inline minimal geometry matching the real W020 / W029 / W026 case (plan metres, upm=1)."""
    w020 = _wall("W020", (7.387, 8.90), (6.115, 13.27), 0.368, "exterior")
    w029 = _wall("W029", (6.623, 12.197), (6.530, 13.077), 0.368, "interior")
    w026 = _wall("W026", (9.293, 13.99), (6.35, 13.13), 0.288, "interior")
    w021 = _wall("W021", (7.387, 8.90), (10.565, 9.83), 0.368, "exterior")
    w022 = _wall("W022", (10.565, 9.83), (9.293, 13.99), 0.368, "exterior")
    walls = [w020, w029, w026, w021, w022]
    if with_pillar:
        # Real perpendicular pillar ending at W020's centreline (90 deg, not a duplicate of W020).
        walls.append(_wall("W030", (6.892, 10.60), (7.50, 10.78), 0.36, "interior"))

    bands = [wall_band(w, 1.0) for w in walls]
    shell = Polygon([(7.387, 8.90), (10.565, 9.83), (9.293, 13.99), (6.156, 13.13)])
    interior = shell.difference(unary_union(bands))
    if interior.geom_type == "MultiPolygon":
        interior = max(interior.geoms, key=lambda part: part.area)
    pt = interior.representative_point()
    room = PlanRoom(
        id="R001",
        name="Wohnen",
        name_en="Living",
        polygon={"exterior": [[float(x), float(y)] for x, y in list(interior.exterior.coords)[:-1]], "holes": []},
        area_m2=float(interior.area),
        label_point=[float(pt.x), float(pt.y)],
        floor_z=FLOOR_Z,
        ceiling_z=CEILING_Z,
        floor_source="points",
        ceiling_source="points",
    )
    openings = [
        PlanOpening(
            "O001",
            "window",
            [8.976, 9.365],
            1.2,
            math.atan2(9.83 - 8.90, 10.565 - 7.387),
            0.368,
            host_wall_id="W021",
            sill_m=0.9,
            head_m=2.1,
            evidence="synthetic",
        )
    ]
    body = unary_union(bands)
    return BuildingPlan(
        project_name="flat_case",
        level_id=LEVEL_ID,
        level_name="EG",
        units_per_metre=1.0,
        frame={"origin": list(FRAME_ORIGIN), "scale_factor": 1.0, "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        floor_z=FLOOR_Z,
        ceiling_z=CEILING_Z,
        walls=walls,
        rooms=[room],
        openings=openings,
        furniture=[],
        wall_bodies=[
            {
                "exterior": [[float(x), float(y)] for x, y in list(body.exterior.coords)[:-1]],
                "holes": [[[float(x), float(y)] for x, y in list(r.coords)[:-1]] for r in body.interiors],
            }
        ],
        source={"result_fingerprint": "synthetic_flat"},
    )


def _wall_by_id(plan: BuildingPlan, wall_id: str) -> Any:
    return next(w for w in plan.walls if w.id == wall_id)


def _max_wall_overlap_m2(plan: BuildingPlan) -> float:
    worst = 0.0
    for i, a in enumerate(plan.walls):
        ba = wall_band(a, plan.units_per_metre or 1.0)
        for b in plan.walls[i + 1:]:
            bb = wall_band(b, plan.units_per_metre or 1.0)
            worst = max(worst, float(ba.intersection(bb).area))
    return worst


class _StubCloud:
    """Minimal point cloud stub for visible_guard tests (wall points on the real walls only)."""

    def __init__(self, xyz: np.ndarray) -> None:
        self._xyz = np.asarray(xyz, dtype=float)

    def storey_height_m(self) -> float:
        return CEILING_Z - FLOOR_Z

    def select(self, box: dict[str, Any] | None = None, min_height_m: float | None = None, classes: Any = None) -> np.ndarray:
        del classes
        mask = np.ones(len(self._xyz), dtype=bool)
        if box:
            x0, x1 = sorted(float(v) for v in box["x"][:2])
            y0, y1 = sorted(float(v) for v in box["y"][:2])
            mask &= (self._xyz[:, 0] >= x0) & (self._xyz[:, 0] <= x1) & (self._xyz[:, 1] >= y0) & (self._xyz[:, 1] <= y1)
            if box.get("z"):
                z0, z1 = sorted(float(v) for v in box["z"][:2])
                mask &= (self._xyz[:, 2] >= z0) & (self._xyz[:, 2] <= z1)
        if min_height_m is not None:
            mask &= self._xyz[:, 2] >= float(min_height_m)
        return np.flatnonzero(mask)

    def xy_m(self, idx: np.ndarray) -> np.ndarray:
        return self._xyz[idx, :2]

    def xyz_m(self, idx: np.ndarray) -> np.ndarray:
        return self._xyz[idx]

    def class_counts(self, idx: np.ndarray) -> dict[str, int]:
        return {"wall": int(len(idx))} if len(idx) else {}


def _wall_surface_points(walls: list[Any], z_max: float = 2.4) -> np.ndarray:
    pts: list[np.ndarray] = []
    for wall in walls:
        p0, p1 = np.asarray(wall.centreline[0], float), np.asarray(wall.centreline[-1], float)
        length = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / length
        n = np.asarray((-u[1], u[0]))
        ss = np.linspace(0.05, max(0.06, length - 0.05), max(4, int(length / 0.08)))
        zs = np.linspace(0.2, z_max, 16)
        gs, gz = np.meshgrid(ss, zs, indexing="ij")
        for side in (1.0, -1.0):
            base = p0 + n * side * (wall.thickness_m / 2.0)
            xy = base[None, :] + gs.ravel()[:, None] * u[None, :]
            pts.append(np.column_stack((xy, gz.ravel())))
    return np.concatenate(pts) if pts else np.zeros((0, 3), dtype=float)


# --------------------------------------------------------------------------------------------------------- real case

def test_w029_move_absorbs_into_w020_joins_w026_closes_rooms_and_undoes(tmp_path: Path) -> None:
    base = _make_flat_case()
    project = tmp_path / "project"
    cache = project / "products" / "dxf" / LEVEL_ID / "ortho"
    save_plan_model(base, cache)
    history = History.load(project, LEVEL_ID)

    op = EditOp("move_wall", "W029", {"dx_m": -0.308, "dy_m": -0.032, "chain": False})
    proposal = Proposal(base)
    proposal.apply(op)
    edited = proposal.plan

    wall_ids = {w.id for w in edited.walls}
    assert "W029" not in wall_ids and "W020" in wall_ids
    summary_by_id = {entry["element_id"]: entry for entry in proposal.summary()}
    assert summary_by_id["W029"]["change"] == "removed"
    assert any("W029 joins W020" in note for note in summary_by_id["W029"]["notes"])
    assert any("W029 joins W020" in note for note in proposal.notes)

    w020 = _wall_by_id(edited, "W020")
    w026 = _wall_by_id(edited, "W026")
    b020, b026 = wall_band(w020, 1.0), wall_band(w026, 1.0)
    # W026 ends right on W020's facing face (no gap, no poking through, no overlap).
    assert b020.distance(Point(w026.centreline[-1])) < 1e-6
    assert b020.intersection(b026).area < 0.005
    assert _max_wall_overlap_m2(edited) < 0.06  # only the standard L-corners at W021/W022/W020

    # Room R001 stays closed up to W020 and W026, with floor / ceiling heights untouched.
    room = edited.rooms[0]
    poly = Polygon(room.polygon["exterior"], room.polygon.get("holes") or [])
    assert poly.is_valid and poly.area > base.rooms[0].area_m2
    assert poly.intersection(unary_union([wall_band(w, 1.0) for w in edited.walls])).area < 1e-5
    assert poly.distance(b020) < 1e-4 and poly.distance(b026) < 1e-4
    assert (room.floor_z, room.ceiling_z) == (FLOOR_Z, CEILING_Z)

    # Undo via History gives back the exact base plan.
    edit_id = history.accept(proposal, prompt="W029 in W020 verschieben", provider="openai", model="fake")
    history.undo(edit_id)
    restored = load_plan_model(plan_model_path(project, LEVEL_ID))
    assert restored.to_dict() == base.to_dict()


def test_absorbed_wall_openings_move_if_they_fit_and_refuse_otherwise() -> None:
    # Fits into W020's band -> opening moves to W020.
    plan = _make_flat_case()
    w029 = _wall_by_id(plan, "W029")
    mid = ((w029.centreline[0][0] + w029.centreline[1][0]) / 2.0, (w029.centreline[0][1] + w029.centreline[1][1]) / 2.0)
    plan.openings.append(
        PlanOpening(
            "O002",
            "door",
            [mid[0], mid[1]],
            0.70,
            math.atan2(w029.centreline[1][1] - w029.centreline[0][1], w029.centreline[1][0] - w029.centreline[0][0]),
            0.368,
            host_wall_id="W029",
            sill_m=0.0,
            head_m=2.05,
            evidence="synthetic",
        )
    )
    proposal = Proposal(plan)
    proposal.apply(EditOp("move_wall", "W029", {"dx_m": -0.308, "dy_m": -0.032, "chain": False}))
    moved_door = next(o for o in proposal.plan.openings if o.id == "O002")
    assert moved_door.host_wall_id == "W020"
    assert moved_door.wall_thickness_m == pytest.approx(0.368)
    assert wall_band(_wall_by_id(proposal.plan, "W020"), 1.0).contains(Point(moved_door.center))

    # Overlaps an existing door on W020 -> refused with clear reason and base untouched.
    blocked = copy.deepcopy(plan)
    blocked.openings.append(
        PlanOpening("O003", "door", [mid[0] - 0.308, mid[1] - 0.032], 0.80, moved_door.axis_angle, 0.368, host_wall_id="W020")
    )
    before = blocked.to_dict()
    prop_blocked = Proposal(blocked)
    with pytest.raises(EditError) as raised:
        prop_blocked.apply(EditOp("move_wall", "W029", {"dx_m": -0.308, "dy_m": -0.032, "chain": False}))
    assert raised.value.key == "assistant.edit.overlap"
    assert prop_blocked.plan.to_dict() == before

    # Door extends past W020's end -> refused with opening_outside_wall.
    too_far = _make_flat_case()
    too_far.walls.append(_wall("W031", (6.959, 11.40), (6.319, 13.60), 0.368, "interior"))
    too_far.openings.append(
        PlanOpening(
            "O004",
            "door",
            [6.447, 13.160],
            0.80,
            math.atan2(2.20, -0.64),
            0.368,
            host_wall_id="W031",
        )
    )
    prop_far = Proposal(too_far)
    with pytest.raises(EditError) as raised_far:
        prop_far.apply(EditOp("move_wall", "W031", {"dx_m": -0.30, "dy_m": 0.0, "chain": False}))
    assert raised_far.value.key == "assistant.edit.opening_outside_wall"


# --------------------------------------------------------------------------------------------- refused vs allowed cases

def test_crossing_and_partial_overlap_refused_with_alternatives() -> None:
    plan = make_plan()
    plan.walls.append(_wall("W006", (4.5, 2.5), (7.5, 2.5), 0.20, "interior"))
    ctx = ToolContext(plan=plan, proposal=Proposal(plan))

    # Extending W006 across W005 creates an X-crossing -> refused with actionable error for the model.
    res = dispatch(ctx, ToolCall("c1", "extend_wall", {"target": "W006", "start_m": 2.0}))
    assert res.error and res.error_key == "assistant.edit.wall_overlap"
    payload = json.loads(res.content)
    assert "W006" in payload["error"] and "W005" in payload["error"]
    assert "m2" in payload["error"]
    assert any(word in payload["error"] for word in ("extend_wall", "delete_wall", "merge_walls", "move_wall"))
    assert ctx.proposal.ops == []

    # Partial parallel overlap (< 70 % covered) -> refused.
    parallel = make_plan()
    parallel.walls.append(_wall("W006", (4.05, 2.5), (4.05, 6.5), 0.20, "interior"))
    prop = Proposal(parallel)
    with pytest.raises(EditError) as raised:
        prop.apply(EditOp("move_wall", "W006", {"dx_m": -0.05, "dy_m": 0.0, "chain": False}))
    assert raised.value.key == "assistant.edit.wall_overlap"
    assert "W006" in raised.value.message and "W005" in raised.value.message


def test_corner_t_junction_acute_angle_and_old_overlaps_still_allowed() -> None:
    # 1. Ordinary T-junction & corner move + shorten overshoot via extend_wall.
    plan = make_plan()
    plan.walls.append(_wall("W006", (3.5, 2.5), (7.5, 2.5), 0.20, "interior"))  # pre-existing overlap at W005!
    # Unrelated edit on W002 is NOT blocked by the old overlap between W006 and W005.
    prop = Proposal(plan)
    prop.apply(EditOp("move_wall", "W002", {"offset_m": -0.5}))
    assert _wall_by_id(prop.plan, "W001").centreline[1] == pytest.approx([7.5, 0.0])

    # Shortening W006 back to W005's east face leaves a clean T-junction -> allowed.
    prop.apply(EditOp("extend_wall", "W006", {"start_m": -0.6}))
    assert wall_band(_wall_by_id(prop.plan, "W006"), 1.0).intersection(wall_band(_wall_by_id(prop.plan, "W005"), 1.0)).area < 1e-4

    # 2. Acute-angle corner junction (35 deg) -> allowed inside joint area.
    acute = make_plan()
    angle = math.radians(35.0)
    dx, dy = 3.0 * math.cos(angle), 3.0 * math.sin(angle)
    acute_prop = Proposal(acute)
    acute_prop.apply(EditOp("add_wall", None, {"start": [0.05, 0.05], "end": [dx, dy], "thickness_m": 0.20}))
    assert len(acute_prop.plan.walls) == len(acute.walls) + 1


def test_wall_running_into_furniture_or_cutting_opening_warns_without_refusal() -> None:
    plan = make_plan()
    ctx = ToolContext(plan=plan, proposal=Proposal(plan))
    # Move W005 into table F001 (x in [1.0, 2.2]): allowed, reported in tool result.
    res = dispatch(ctx, ToolCall("c1", "move_wall", {"target": "W005", "offset_m": -2.0}))
    assert not res.error
    payload = json.loads(res.content)
    assert any("F001" in msg for msg in payload.get("warnings", []))
    assert any("F001" in msg for msg in payload.get("notes", []))

    # Extend a perpendicular stub into W001's window O002 (stops at W001's centreline = T-junction, cuts O002).
    plan2 = make_plan()
    plan2.walls.append(_wall("W006", (2.0, 0.20), (2.0, 2.5), 0.20, "interior"))
    ctx2 = ToolContext(plan=plan2, proposal=Proposal(plan2))
    res2 = dispatch(ctx2, ToolCall("c2", "extend_wall", {"target": "W006", "start_m": 0.20}))
    assert not res2.error
    payload2 = json.loads(res2.content)
    assert any("O002" in msg for msg in payload2.get("warnings", []))


# --------------------------------------------------------------------------------------------- replay / auto / pillar

def test_replay_without_cloud_dxf_patch_and_legacy_overlap(tmp_path: Path) -> None:
    base = _make_flat_case()
    op = EditOp("move_wall", "W029", {"dx_m": -0.308, "dy_m": -0.032, "chain": False})

    direct = Proposal(base)
    direct.apply(op)
    assert direct.ops[0].params.get("_joins") == "W020"

    # New op WITH _joins flag reproduces the exact absorbed plan on replay.
    replayed = Proposal(base)
    replayed.apply(direct.ops[0].to_dict(), cloud=None, replay=True)
    assert replayed.plan.to_dict() == direct.plan.to_dict()

    # Old op WITHOUT _joins flag replays as before the rule: no absorption, no refusal, later ops on W029 still work.
    old_replayed = Proposal(base)
    old_replayed.apply(op.to_dict(), cloud=None, replay=True)
    assert "W029" in {w.id for w in old_replayed.plan.walls}
    old_replayed.apply(EditOp("set_wall_thickness", "W029", {"thickness_m": 0.25}), cloud=None, replay=True)
    assert _wall_by_id(old_replayed.plan, "W029").thickness_m == pytest.approx(0.25)

    # Old op with a conflicting opening on W029 also replays without absorption or refusal.
    old_with_door = _make_flat_case()
    w029 = _wall_by_id(old_with_door, "W029")
    mid = ((w029.centreline[0][0] + w029.centreline[1][0]) / 2.0, (w029.centreline[0][1] + w029.centreline[1][1]) / 2.0)
    angle = math.atan2(w029.centreline[1][1] - w029.centreline[0][1], w029.centreline[1][0] - w029.centreline[0][0])
    old_with_door.openings.append(PlanOpening("O002", "door", [mid[0], mid[1]], 0.70, angle, 0.368, host_wall_id="W029"))
    old_with_door.openings.append(PlanOpening("O003", "door", [mid[0] - 0.308, mid[1] - 0.032], 0.80, angle, 0.368, host_wall_id="W020"))
    old_door_prop = Proposal(old_with_door)
    old_door_prop.apply(op.to_dict(), cloud=None, replay=True)
    assert "W029" in {w.id for w in old_door_prop.plan.walls}
    assert next(o for o in old_door_prop.plan.openings if o.id == "O002").host_wall_id == "W029"

    # A model or client cannot supply _joins itself on non-replay apply.
    forged_prop = Proposal(make_plan())
    forged_prop.apply(EditOp("move_wall", "W005", {"offset_m": 0.1, "_joins": "W002"}))
    assert "_joins" not in forged_prop.ops[0].params
    assert "W005" in {w.id for w in forged_prop.plan.walls}
    ctx_forged = ToolContext(plan=make_plan(), proposal=Proposal(make_plan()))
    res_forged = dispatch(ctx_forged, ToolCall("c1", "move_wall", {"target": "W005", "offset_m": 0.1, "_joins": "W002"}))
    assert res_forged.error and res_forged.error_key == "assistant.edit.bad_params"

    # DXF patch layer applies cleanly without cloud.
    result = make_result(base)
    patched = apply_dxf_patch(result, base, direct.plan, diff_plans(base, direct.plan))
    wall_polys = [Polygon(e["points"], e.get("holes") or []) for e in patched.layers["A-WALL"]]
    assert any(p.covers(Point(6.4, 12.2)) for p in wall_polys)
    assert not any(p.covers(Point(6.62, 12.25)) for p in wall_polys)  # old W029 strip outside W020 is gone

    # History reload / ensure_applied replays stored W029 edit on base without cloud and produces absorbed result.
    project = tmp_path / "project"
    cache = project / "products" / "dxf" / LEVEL_ID / "ortho"
    save_plan_model(base, cache)
    History.load(project, LEVEL_ID).accept(direct, prompt="W029", provider="openai", model="fake")
    save_plan_model(base, cache)
    report = ensure_applied(project, LEVEL_ID, cloud=None)
    assert report.changed and report.stale == []
    rebuilt = load_plan_model(plan_model_path(project, LEVEL_ID))
    assert "W029" not in {w.id for w in rebuilt.walls}
    assert wall_band(_wall_by_id(rebuilt, "W020"), 1.0).distance(Point(_wall_by_id(rebuilt, "W026").centreline[-1])) < 1e-6

    # Recompute with renumbered walls still finds the host via id mapping and absorbs W029.
    renumbered = renumbered_recompute(base, (0.01, -0.01))
    save_plan_model(renumbered, cache)
    renum_report = ensure_applied(project, LEVEL_ID, cloud=None)
    assert renum_report.stale == []
    renum_rebuilt = load_plan_model(plan_model_path(project, LEVEL_ID))
    assert len(renum_rebuilt.walls) == len(base.walls) - 1

    # When the host wall no longer exists in a recomputed plan, replay does not absorb and does not fail.
    without_host = renumbered_recompute(base, (0.01, -0.01))
    # W020 was at index 0 in base -> reversed to the last wall in renumbered_recompute.
    without_host.walls = [w for w in without_host.walls if w.id != f"W{len(base.walls):03d}"]
    save_plan_model(without_host, cache)
    no_host_report = ensure_applied(project, LEVEL_ID, cloud=None)
    assert no_host_report.stale == []
    no_host_rebuilt = load_plan_model(plan_model_path(project, LEVEL_ID))
    assert len(no_host_rebuilt.walls) == len(without_host.walls)

    # Legacy stored edit that would now be refused as an overlap still replays without refusal.
    legacy = make_plan()
    legacy.walls.append(_wall("W006", (4.5, 2.5), (7.5, 2.5), 0.20, "interior"))
    legacy_prop = Proposal(legacy)
    legacy_prop.apply(EditOp("extend_wall", "W006", {"start_m": 2.0}), cloud=None, replay=True)
    assert _wall_by_id(legacy_prop.plan, "W006").centreline[0] == pytest.approx([2.5, 2.5])


def test_sweeping_across_room_onto_opposite_wall_refused() -> None:
    # 1. Sweeping > 0.5 m2 of room R002 onto opposite wall W002 is refused and names delete_wall + merge_rooms.
    walls = [
        _wall("W001", (0.0, 0.0), (6.0, 0.0), 0.30, "exterior"),
        _wall("W002", (6.0, 0.0), (6.0, 5.0), 0.30, "exterior"),
        _wall("W003", (6.0, 5.0), (0.0, 5.0), 0.30, "exterior"),
        _wall("W004", (0.0, 5.0), (0.0, 0.0), 0.30, "exterior"),
        _wall("W005", (4.0, 0.0), (4.0, 5.0), 0.20, "interior"),
    ]
    rooms = [
        PlanRoom("R001", "Wohnen", {"exterior": [[0.15, 0.15], [3.9, 0.15], [3.9, 4.85], [0.15, 4.85]], "holes": []}, 3.75 * 4.7, [2.0, 2.5]),
        PlanRoom("R002", "Schlafen", {"exterior": [[4.1, 0.15], [5.85, 0.15], [5.85, 4.85], [4.1, 4.85]], "holes": []}, 1.75 * 4.7, [5.0, 2.5]),
    ]
    plan = BuildingPlan(
        project_name="sweep_case", level_id=LEVEL_ID, level_name="EG", units_per_metre=1.0,
        frame={"origin": list(FRAME_ORIGIN), "scale_factor": 1.0, "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        floor_z=FLOOR_Z, ceiling_z=CEILING_Z, walls=walls, rooms=rooms, openings=[], furniture=[], wall_bodies=[],
    )
    before = plan.to_dict()
    prop = Proposal(plan)
    with pytest.raises(EditError) as raised:
        prop.apply(EditOp("move_wall", "W005", {"offset_m": 2.0}))
    assert raised.value.key == "assistant.edit.wall_sweeps_room"
    assert "delete_wall" in raised.value.message and "merge_rooms" in raised.value.message
    assert prop.plan.to_dict() == before

    # 2. Small room (< 0.5 m2 swept, > 20 % of the room) is also refused.
    small_walls = [
        _wall("W001", (0.0, 0.0), (2.0, 0.0), 0.20, "exterior"),
        _wall("W002", (2.0, 0.0), (2.0, 1.0), 0.20, "exterior"),
        _wall("W003", (2.0, 1.0), (0.0, 1.0), 0.20, "exterior"),
        _wall("W004", (0.0, 1.0), (0.0, 0.0), 0.20, "exterior"),
        _wall("W005", (1.4, 0.0), (1.4, 1.0), 0.20, "interior"),
    ]
    small_rooms = [
        PlanRoom("R001", "Flur", {"exterior": [[0.1, 0.1], [1.3, 0.1], [1.3, 0.9], [0.1, 0.9]], "holes": []}, 1.2 * 0.8, [0.7, 0.5]),
        PlanRoom("R002", "Nische", {"exterior": [[1.5, 0.1], [1.9, 0.1], [1.9, 0.9], [1.5, 0.9]], "holes": []}, 0.4 * 0.8, [1.7, 0.5]),
    ]
    small_plan = BuildingPlan(
        project_name="sweep_small", level_id=LEVEL_ID, level_name="EG", units_per_metre=1.0,
        frame={"origin": list(FRAME_ORIGIN), "scale_factor": 1.0, "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        floor_z=FLOOR_Z, ceiling_z=CEILING_Z, walls=small_walls, rooms=small_rooms, openings=[], furniture=[], wall_bodies=[],
    )
    small_prop = Proposal(small_plan)
    with pytest.raises(EditError) as small_raised:
        small_prop.apply(EditOp("move_wall", "W005", {"offset_m": 0.6}))
    assert small_raised.value.key == "assistant.edit.wall_sweeps_room"
    assert "delete_wall" in small_raised.value.message and "merge_rooms" in small_raised.value.message


def test_only_wall_placement_ops_absorb_thickness_and_height_never_remove() -> None:
    plan = make_plan()
    # W006 sits inside W005 (100 % covered): set_wall_thickness and set_wall_height must never remove it.
    plan.walls.append(_wall("W006", (4.0, 0.5), (4.0, 4.5), 0.10, "interior"))

    prop_thick = Proposal(plan)
    prop_thick.apply(EditOp("set_wall_thickness", "W006", {"thickness_m": 0.18, "chain": False}))
    assert "W006" in {w.id for w in prop_thick.plan.walls}
    assert _wall_by_id(prop_thick.plan, "W006").thickness_m == pytest.approx(0.18)

    prop_height = Proposal(plan)
    prop_height.apply(EditOp("set_wall_height", "W006", {"height_m": 2.0}))
    assert "W006" in {w.id for w in prop_height.plan.walls}
    assert _wall_by_id(prop_height.plan, "W006").height_m == pytest.approx(2.0)


def test_thickness_proportional_overlap_allowed_new_overlap_refused() -> None:
    # Pre-existing crossing overlap: 0.20 x 0.20 = 0.04 m2 between W005 and W006.
    plan = make_plan()
    plan.walls.append(_wall("W006", (3.0, 2.5), (5.0, 2.5), 0.20, "interior"))

    # Doubling one wall's thickness doubles the overlap (0.04 -> 0.08 <= 0.04 * 2 * 1.1) -> allowed.
    prop_one = Proposal(plan)
    prop_one.apply(EditOp("set_wall_thickness", "W006", {"thickness_m": 0.40, "chain": False}))
    assert _wall_by_id(prop_one.plan, "W006").thickness_m == pytest.approx(0.40)

    # Doubling both walls' thickness quadruples the crossing overlap (0.04 -> 0.16 <= 0.04 * 2 * 2 * 1.1) -> allowed.
    prop_both = Proposal(plan)
    prop_both.apply(EditOp("apply_to_kind", None, {
        "kind": "wall",
        "op": "set_wall_thickness",
        "params": {"thickness_m": 0.40},
        "filter": {"ids": ["W005", "W006"]},
    }))
    assert _wall_by_id(prop_both.plan, "W005").thickness_m == pytest.approx(0.40)
    assert _wall_by_id(prop_both.plan, "W006").thickness_m == pytest.approx(0.40)

    # Genuinely new overlap caused by thickening a wall that did not overlap W005 before -> refused.
    fresh = make_plan()
    fresh.walls.append(_wall("W007", (4.25, 0.5), (4.25, 4.5), 0.10, "interior"))
    prop_new = Proposal(fresh)
    with pytest.raises(EditError) as raised:
        prop_new.apply(EditOp("set_wall_thickness", "W007", {"thickness_m": 0.40, "chain": False}))
    assert raised.value.key == "assistant.edit.wall_overlap"


def test_automatic_plan_case_and_real_pillar_stays(tmp_path: Path) -> None:
    base = _make_flat_case(with_pillar=True)
    real_walls = [w for w in base.walls if w.id != "W029"]
    cloud = _StubCloud(_wall_surface_points(real_walls))

    proposal = Proposal(base)
    proposal.visible_cloud = lambda: cloud
    proposal.visible_start = base
    proposal.apply(EditOp("move_wall", "W029", {"dx_m": -0.308, "dy_m": -0.032, "chain": False}))

    # W029 was absorbed into W020; real pillar W030 stayed untouched.
    assert "W029" not in {w.id for w in proposal.plan.walls}
    assert "W030" in {w.id for w in proposal.plan.walls}
    assert _wall_by_id(proposal.plan, "W030").centreline == _wall_by_id(base, "W030").centreline

    # Thickening the real pillar W030 (90 deg to W020) keeps it as a real pillar (neither absorbed nor refused).
    proposal.apply(EditOp("set_wall_thickness", "W030", {"thickness_m": 0.40}))
    assert "W030" in {w.id for w in proposal.plan.walls}
    assert _wall_by_id(proposal.plan, "W030").thickness_m == pytest.approx(0.40)

    # Tool specs and indoor review principles carry the "no wall inside a wall" guidance; full closing stays concise.
    from samcloud.assistant.prompts_indoor import PRINCIPLES

    domain = IndoorDomain(tmp_path, LEVEL_ID, plan=base)
    specs = {spec.name: spec for spec in tool_specs(domain, "full")}
    assert "Where another wall already runs" in specs["move_wall"].description
    assert "check the result" in specs["move_wall"].description
    assert "negative shorten it" in specs["extend_wall"].description
    assert "Never wall in wall" in PRINCIPLES["en"]
    assert "Nie Wand in Wand" in PRINCIPLES["de"]
    assert "applied directly" in domain.vocabulary("en")["closing"]["full"]
    assert "direkt angewendet" in domain.vocabulary("de")["closing"]["full"]
