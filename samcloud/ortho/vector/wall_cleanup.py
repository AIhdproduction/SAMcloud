# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Finish automatic walls in plan coordinates, before user edits are replayed."""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from pathlib import Path
import re
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point

from samcloud.assistant.edits import (
    EditError, EditOp, Proposal, _Context, _face_a_side, _recut_rooms_after_wall_edit, _room_polygon, _update_bodies,
    wall_band,
)
from samcloud.assistant.edits_review import _op_merge_walls
from samcloud.assistant.edits_review_align import _align_one
from samcloud.assistant.wall_joints import (
    ABSORB_MAX_ANGLE_DEG, ABSORB_MIN_COVER, _absorb_wall, _angle_deg, _wall_geom_m,
)
from samcloud.bim.plan_model import BuildingPlan, PlanWall


def _automatic(wall: PlanWall) -> bool:
    return not wall.edited_sizes and wall.evidence not in ("assistant", "user")


def _geometry(plan):
    return {w.id: g for w in plan.walls if (g := _wall_geom_m(w, plan.units_per_metre)) is not None}


_ELEMENT_ID = re.compile(r"[A-Z]{1,3}\d{2,}")


def _ids_in_value(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set().union(*(_ids_in_value(v) for k, v in value.items() if not str(k).startswith("_")))
    if isinstance(value, list):
        return set().union(*map(_ids_in_value, value))
    return {value} if isinstance(value, str) and _ELEMENT_ID.fullmatch(value) else set()


def _wall_ids_in_params(params: dict[str, Any]) -> set[str]:
    ids = _ids_in_value(params)
    for key in ("other", "reference", "wall", "host_wall_id"):
        value = params.get(key)
        if isinstance(value, str) and value:
            ids.add(value)
    for key in ("others", "walls"):
        values = params.get(key)
        if isinstance(values, (list, tuple)):
            ids.update(value for value in values if isinstance(value, str) and value)
    flt = params.get("filter")
    if isinstance(flt, dict) and isinstance(flt.get("ids"), (list, tuple)):
        ids.update(value for value in flt["ids"] if isinstance(value, str) and value)
    refs = params.get("_refs")
    if isinstance(refs, dict):
        for key, sig in refs.items():
            if not isinstance(sig, dict) or sig.get("kind") in (None, "wall"):
                ids.add(str(key))
    joins = params.get("_joins")
    if isinstance(joins, str) and joins:
        ids.add(joins)
    elif isinstance(joins, dict):
        for key, value in joins.items():
            if key:
                ids.add(str(key))
            if isinstance(value, str) and value:
                ids.add(value)
    return ids


def _resolve_wall_id(backend: Any, plan: BuildingPlan | None, element_id: str, sig: Any) -> str | None:
    if plan is None or not isinstance(sig, dict) or sig.get("kind") != "wall":
        return None
    try:
        return backend.resolve_signature(plan, sig, preferred_id=element_id, strict=True)
    except (EditError, KeyError, TypeError, ValueError):
        return None


def _edited_walls(project: Path, level: str | None, plan: BuildingPlan | None = None) -> set[str]:
    """Walls touched by an active stored edit of this level (read-only, never locks or writes)."""
    if not project or not level:
        return set()
    from samcloud.assistant.history import History, indoor_backend

    try:
        edits = History.load(project, level).active_edits()
    except Exception:  # noqa: BLE001 - missing or unreadable history must not block cleanup
        return set()
    backend = indoor_backend()
    walls: set[str] = set()
    for edit in edits:
        if not isinstance(edit, dict):
            continue
        raw_ids: set[str] = set()
        resolved: dict[str, str] = {}
        sigs = edit.get("signatures")
        if isinstance(sigs, dict):
            for element_id, sig in sigs.items():
                if not isinstance(sig, dict) or sig.get("kind") in (None, "wall"):
                    key = str(element_id)
                    raw_ids.add(key)
                    target = _resolve_wall_id(backend, plan, key, sig)
                    if target is not None:
                        resolved[key] = target
        for op in edit.get("ops") or ():
            if not isinstance(op, dict):
                continue
            if op.get("target"):
                raw_ids.add(str(op["target"]))
            if isinstance(op.get("params"), dict):
                raw_ids.update(_wall_ids_in_params(op["params"]))
                refs = op["params"].get("_refs")
                if isinstance(refs, dict):
                    for element_id, sig in refs.items():
                        if not isinstance(sig, dict) or sig.get("kind") in (None, "wall"):
                            key = str(element_id)
                            target = _resolve_wall_id(backend, plan, key, sig)
                            if target is not None:
                                resolved.setdefault(key, target)
        for change in edit.get("changes") or ():
            if isinstance(change, dict) and change.get("element_id") and change.get("kind") in (None, "wall"):
                raw_ids.add(str(change["element_id"]))
        walls.update(resolved.get(element_id, element_id) for element_id in raw_ids)
    return walls


def _straight_runs(plan, protected=()):
    """Only bridge a single piece spanning the facing ends of two collinear exterior walls."""
    geo = _geometry(plan)
    exterior = [w.id for w in plan.walls if w.kind == "exterior" and _automatic(w) and w.id in geo]
    photos = {o.host_wall_id for o in plan.openings if "photo" in o.evidence.lower()}
    for middle in exterior:
        if middle in protected:
            continue
        a, b, u, length, _ = geo[middle]
        if length > 2.5 + 1e-9 or middle in photos:
            continue
        # At the upper angle limit even a centred piece can miss each tip by over half a metre.
        reach = max(0.45, length * np.sin(np.radians(25)) / 2 + 0.05)
        nearby = []
        for key in exterior:
            if key in protected:
                continue
            p, q, v, _, _ = geo[key]
            if not 3 - 1e-9 <= _angle_deg(u, v) <= 25 + 1e-9:
                continue
            near, far = sorted((p, q), key=lambda x: np.linalg.norm(x - (a + b) / 2))
            if min(np.linalg.norm(near - a), np.linalg.norm(near - b)) <= reach:
                nearby.append((key, near, near - far))
        for (left, start, toward), (right, end, back) in combinations(nearby, 2):
            d = toward / np.linalg.norm(toward)
            n = np.array([-d[1], d[0]])
            gap = float((end - start) @ d)
            if back @ d >= 0 or not 0 < gap <= 3 or _angle_deg(d, geo[right][2]) > 3:
                continue
            if max(abs((p - start) @ n) for p in geo[right][:2]) > 0.05:
                continue
            first, last = sorted((a, b), key=lambda x: x @ d)
            if max(np.linalg.norm(first - start), np.linalg.norm(last - end)) > reach:
                continue
            if abs((last - first) @ d - gap) > min(0.5, gap * 0.4):
                continue
            # A short return in the gap is part of a bay, even if both ends are near the anchors.
            if any(0 < ((geo[k][0] + geo[k][1]) / 2 - start) @ d < gap
                   and min(np.linalg.norm(x - y) for x in geo[k][:2] for y in (a, b)) < 0.1
                   for k in exterior if k not in (left, middle, right)):
                continue
            yield left, middle, right


def _proven(wall, upm, raw, lines):
    """The filled cloud can reproduce the grid's skew. Only independent measurements count."""
    p, _, d, length, _ = _wall_geom_m(wall, upm)
    normal = np.array([-d[1], d[0]])
    half = wall.thickness_m / 2
    if len(lines):
        xy = lines[:, :, :2] - p
        along, across = xy @ d, xy @ normal
        span = np.abs(along[:, 1] - along[:, 0])
        overlap = np.minimum(length, along.max(axis=1)) - np.maximum(0, along.min(axis=1))
        if np.any((overlap >= min(0.3, length / 2)) & (np.abs(across).max(axis=1) <= half + 0.04)
                  & (np.abs(across[:, 1] - across[:, 0]) <= np.tan(np.radians(2)) * span)):
            return True
    if len(raw):
        xy = raw[:, :2] - p
        along, across = xy @ d, xy @ normal
        for face in (half, -half):
            on_face = np.abs(across - face) <= 0.035
            for station in (along, length - along):
                heights = raw[on_face & (station >= 0) & (station <= min(length / 3, 0.25)), 2]
                if len(heights) < 5 or np.ptp(heights) < 0.45:
                    break
            else:
                return True
    return False


def _straighten(plan, left, middle, right, protected=()):
    ctx = _Context(deepcopy(plan), None)
    walls = {w.id: w for w in ctx.plan.walls}
    host, piece = walls[left], walls[middle]
    p, _, d, _, _ = _wall_geom_m(host, ctx.upm)
    n = np.array([-d[1], d[0]])
    if n @ _face_a_side(piece) < 0:
        n = -n
    face = (p + n * piece.thickness_m / 2) * ctx.upm
    changes = _align_one(ctx, piece, face, d, "a", 25, 0.45)
    if any(c.kind == "wall" and c.element_id in protected for c in changes):
        return plan
    for old in plan.walls:
        if old.id != middle and old.centreline != walls[old.id].centreline:
            _update_bodies(ctx, wall_band(old, ctx.upm), wall_band(walls[old.id], ctx.upm), old.id)
    _recut_rooms_after_wall_edit(ctx, plan, changes)
    for key in (middle, right):
        _op_merge_walls(ctx, EditOp("merge_walls", left, {"other": key, "max_gap_m": 0.5}))
    angle = float(np.arctan2(d[1], d[0]))
    for opening in ctx.plan.openings:
        if opening.host_wall_id == left:
            opening.center = (p * ctx.upm + d * ((opening.center - p * ctx.upm) @ d)).tolist()
            opening.axis_angle = angle if np.cos(opening.axis_angle - angle) >= 0 else angle + np.pi
            opening.wall_thickness_m = host.thickness_m
    return ctx.plan


def _absorb_strips(plan, protected=()):
    geo = _geometry(plan)
    for key in sorted(geo, key=lambda k: geo[k][3]):
        walls = {w.id: w for w in plan.walls}
        if key in protected or key not in walls or not _automatic(walls[key]):
            continue
        _, _, u, length, band = geo[key]
        candidates = [(band.intersection(g[4]).area, other) for other, g in geo.items()
                      if other != key and g[3] >= length and _angle_deg(u, g[2]) <= ABSORB_MAX_ANGLE_DEG]
        area, host = max(candidates, default=(0, None))
        if host in protected or area + 1e-12 < ABSORB_MIN_COVER * band.area:
            continue
        ctx = _Context(deepcopy(plan), None)
        copied = {w.id: w for w in ctx.plan.walls}
        changes: list[Any] = []
        try:
            _absorb_wall(ctx, plan, changes, copied[key], copied[host], set())
        except EditError:
            continue
        if any(c.kind == "wall" and c.element_id in protected for c in changes):
            continue
        plan = ctx.plan
        geo = _geometry(plan)
    return plan


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _last_junction(wall, tip, inward, geo, widths):
    nearest = None
    half = np.array([-inward[1], inward[0]]) * wall.thickness_m / 2
    cap = LineString([tip - half, tip + half])
    for key, (p, _, v, length, band) in geo.items():
        if key == wall.id:
            continue
        if band.distance(cap) <= 0.01:
            return None
        sine = _cross(inward, v)
        if abs(sine) < 0.5:
            continue
        distance = _cross(p - tip, v) / sine
        station = _cross(p - tip, inward) / sine
        reach = wall.thickness_m / (2 * abs(sine)) + 0.01
        if 0 < distance and -reach <= station <= length + reach and (nearest is None or distance < nearest[0]):
            nearest = distance, widths[key] / (2 * abs(sine)) + 0.04
    return nearest


def _room_at(xy_m: np.ndarray, rooms: list[tuple[int, object]], upm: float) -> int | None:
    point = Point(float(xy_m[0]) * upm, float(xy_m[1]) * upm)
    return next((idx for idx, poly in rooms if poly.contains(point)), None)


def _tip_splits_rooms(tip: np.ndarray, inward: np.ndarray, offset: float, span: float,
                      rooms: list[tuple[int, object]], upm: float) -> bool:
    """Keep a wall end when its sides lie in different rooms (or room and outside) over more than 0.15 m."""
    if not rooms or span <= 0.15 + 1e-9:
        return False
    normal = np.array([-inward[1], inward[0]])
    steps = max(5, int(np.ceil(span / 0.025)))
    step = span / steps
    differing = 0
    for index in range(steps):
        center = tip + inward * ((index + 0.5) * step)
        if _room_at(center + normal * offset, rooms, upm) != _room_at(center - normal * offset, rooms, upm):
            differing += 1
            if differing * step > 0.15 + 1e-9:
                return True
    return False


def trim_ends(plan: BuildingPlan, points: np.ndarray, protected=()) -> Proposal:
    """Trim only a bare tip beyond a crossing with measured wall on the retained side."""
    proposal = Proposal(plan)
    if not len(points):
        return proposal
    geo = _geometry(plan)
    widths = {w.id: w.thickness_m for w in plan.walls}
    upm = plan.units_per_metre or 1.0
    rooms = [(idx, poly) for idx, room in enumerate(plan.rooms) if (poly := _room_polygon(room)) is not None]
    for wall in plan.walls:
        if wall.id in protected or wall.id not in geo or not _automatic(wall):
            continue
        a, b, d, length, _ = geo[wall.id]
        for tip, inward, param in ((a, d, "start_m"), (b, -d, "end_m")):
            hit = _last_junction(wall, tip, inward, geo, widths)
            if hit is None:
                continue
            distance, margin = hit
            if not margin + 0.05 < distance <= length - 0.3:
                continue
            if any((np.asarray(o.center) / upm - tip) @ inward - o.width_m / 2 < distance - 1e-6
                   for o in plan.openings if o.host_wall_id == wall.id):
                continue
            xy = points[:, :2] - tip
            near = xy[np.abs(xy @ [-d[1], d[0]]) <= wall.thickness_m / 2 + 0.04] @ inward
            if np.any((near >= -0.02) & (near < distance - margin)):
                continue
            if np.count_nonzero((near > distance + margin) & (near < min(length, distance + margin + 0.35))) < 5:
                continue
            # Ignore the stretch within the crossing wall's thickness (margin includes +0.04 m point slack).
            if _tip_splits_rooms(tip, inward, wall.thickness_m / 2 + 0.10, distance - (margin - 0.04), rooms, upm):
                continue
            try:
                proposal.apply(EditOp("extend_wall", wall.id, {param: -float(distance)}))
            except EditError:  # A hosted opening or a short remaining wall takes priority.
                continue
    return proposal


def _wall_points(project, plan):
    from samcloud.assistant.pointcloud import ProjectCloud

    directory = project / "products" / "classified"
    path = directory / "before_level_fill" / "classified.ply"
    if not path.is_file():
        path = directory / "classified.ply"
    if not path.is_file():
        return np.empty((0, 2))
    cloud = ProjectCloud._read(path, plan)
    ids = cloud.select(None, classes=(2,), min_height_m=0.3)
    # Exclude lintels over doors and the ceiling band of the crossing wall.
    return cloud.xy_m(ids[cloud.height_m(ids) < 0.8 * (cloud.storey_height_m() or 2.5)])


def _measurements(project, plan, runs):
    from samcloud.cad_snap.indoor import indoor_frame_ok
    from samcloud.cad_snap.lines import load_lines3d
    from samcloud.dxf.las_source import Frame
    from samcloud.engine.geometry.outdoor_cleanup.cli import read_ply

    frame = Frame(**plan.frame) if plan.frame else Frame(np.zeros(3))
    upm = plan.units_per_metre
    height = (plan.ceiling_z - plan.floor_z) / upm if plan.ceiling_z is not None else 3.0
    lines = np.empty((0, 2, 3))
    for directory in (project / "products", project):
        source = load_lines3d(directory / "lines3d" / "lines3d.npz")
        if source is not None and indoor_frame_ok(source, project)[0]:
            local = (source.transformed(frame.to_local).endpoints - [0, 0, plan.floor_z]) / upm
            z = local[:, :, 2].mean(axis=1)
            lines = local[(z >= -0.05) & (z <= height + 0.05)]
            break
    # Only read the unfilled reconstruction when there is a plausible kink.
    path = project / "products" / "dense" / "fused.ply"
    if not path.is_file():
        path = path.with_suffix(".ply.gz")
    raw = []
    if path.is_file():
        geo = _geometry(plan)
        boxes = [geo[key][4].buffer(0.05).bounds for _, key, _ in runs]
        vertices = read_ply(path)[0]
        for start in range(0, len(vertices), 250_000):
            xyz = np.column_stack([vertices[k][start:start + 250_000] for k in "xyz"])
            local = (frame.to_local(xyz) - [0, 0, plan.floor_z]) / upm
            x, y, z = local.T
            for x0, y0, x1, y1 in boxes:
                raw.append(local[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= 0.2) & (z <= height - 0.2)])
    return np.concatenate(raw) if raw else np.empty((0, 3)), lines


def finish_walls(project: Path, plan: BuildingPlan, level: str | None = None) -> BuildingPlan:
    protected = _edited_walls(project, level if level is not None else getattr(plan, "level_id", None), plan)
    runs = list(_straight_runs(plan, protected))
    if runs:
        raw, lines = _measurements(project, plan, runs)
        for left, middle, right in runs:
            walls = {w.id: w for w in plan.walls}
            if not {left, middle, right} <= walls.keys() or _proven(walls[middle], plan.units_per_metre, raw, lines):
                continue
            try:
                plan = _straighten(plan, left, middle, right, protected)
            except EditError:
                continue
    plan = _absorb_strips(plan, protected)
    trims = trim_ends(plan, _wall_points(project, plan), protected)
    if not trims.ops:
        return plan
    from samcloud.assistant.room_gaps import close_room_gaps

    close_room_gaps(trims.plan, plan)
    return trims.plan


def trim_after_review(project: Path, level: str, report: dict) -> None:
    """Store the final trims in the same history so undo and rebuild replay them."""
    from samcloud.assistant.history import History, user_owned

    history = History.load(project, level)
    if not history.plan_path.is_file():
        return
    protected = {c["element_id"] for edit in history.active_edits() if user_owned(edit) for c in edit["changes"]}
    plan = history.current_plan()
    proposal = trim_ends(plan, _wall_points(project, plan), protected)
    if proposal.ops:
        accepted = history.accept_with_report(proposal, prompt="Trim unsupported wall ends at their last junction.",
                                              provider="geometry", model="wall cleanup", source="ai_review")
        report.setdefault("edit_ids", []).append(accepted.edit_id)
        report["applied_edits"] = int(report.get("applied_edits") or 0) + len(proposal.changes)
        report["applied_ops"] = int(report.get("applied_ops") or 0) + len(proposal.ops)
        if report["status"] == "no_changes":
            report["status"] = "ok"
