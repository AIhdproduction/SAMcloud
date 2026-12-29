# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wall-joint validation, overlap absorption and collision warnings for ``Proposal.apply``.

Every edit that adds, moves or modifies a wall passes through :func:`check_wall_edit`:

* ordinary corner (L) and T junctions are allowed (overlap confined to the joint area of the wall ends, growing
  naturally at acute angles);
* a wall edit is compared against the overlaps that already existed before the edit, so pre-existing plan overlaps
  never block unrelated edits;
* when the edited wall ends up nearly covered (>= 70 % of its area) by one other wall of similar direction (<= 20 deg),
  it is absorbed into that wall (hosted openings move if they fit, connected wall ends snap to its facing face, rooms
  stay closed without changing floor / ceiling heights, and the change note records ``"<victim> joins <host>"``);
* any other new overlap beyond a junction is refused (for new edits; stored edits replay without new refusals) with an
  :class:`~samcloud.assistant.edits.EditError` naming both walls, the overlap amount and alternative operations;
* a wall that newly runs into furniture or cuts another wall's opening is reported in ``ctx.notes`` (not refused).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from samcloud.assistant.edits import (
    JOIN_BAND_SLACK_M,
    JOIN_END_REACH_M,
    MIN_WALL_LENGTH_M,
    OPENING_OVERHANG_M,
    Change,
    EditError,
    EditOp,
    _check_in_host,
    _Context,
    _face_a_side,
    _polygon_of,
    _rebuild_faces,
    _room_polygon,
    _update_bodies,
    _wall_axis,
    opening_overhang_m,
    resolve_signature,
    signature_of,
    snapshot,
    wall_band,
)
from samcloud.bim.plan_model import BuildingPlan, PlanWall

ABSORB_MIN_COVER = 0.70
ABSORB_MAX_ANGLE_DEG = 20.0
MIN_JUNCTION_ANGLE_DEG = 20.0
MIN_OVERLAP_M2 = 0.005
OVERLAP_GROWTH_TOL_M2 = 0.002
THICKNESS_OVERLAP_MARGIN = 1.10
END_POKE_TOL_M = 0.04
COLLINEAR_TOUCH_AREA_M2 = 0.01
COLLINEAR_TOUCH_LEN_M = 0.05
JOINT_AREA_FACTOR = 1.25
JOINT_AREA_SLACK_M2 = 0.005
OPENING_BAND_TOL_M = 0.05
OPENING_GAP_M = 0.01
COLLISION_MIN_AREA_M2 = 0.01
ROOM_BRIDGE_M = 0.06
ROOM_TOUCH_AREA_M2 = 0.002
SWEEP_MAX_M2 = 0.50
SWEEP_MAX_SHARE = 0.20
WALL_PLACE_OPS = frozenset({"move_wall", "add_wall", "extend_wall", "align_walls_to_line"})


def _polygons(geometry: Any) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [part for part in getattr(geometry, "geoms", []) if part.geom_type == "Polygon" and not part.is_empty]


def _wall_geom_m(wall: PlanWall, upm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, Polygon] | None:
    """(p0_m, p1_m, unit_dir, length_m, band_m) of ``wall`` in metres, or None when degenerate."""
    if len(wall.centreline) < 2:
        return None
    try:
        p0, p1, u, length = _wall_axis(wall)
    except EditError:
        return None
    p0_m, p1_m, length_m = p0 / upm, p1 / upm, length / upm
    normal = np.asarray((-u[1], u[0])) * float(wall.thickness_m) / 2.0
    band = Polygon([tuple(p0_m + normal), tuple(p1_m + normal), tuple(p1_m - normal), tuple(p0_m - normal)])
    if not band.is_valid:
        band = band.buffer(0)
    if band.geom_type == "MultiPolygon":
        band = max(band.geoms, key=lambda part: part.area)
    return (p0_m, p1_m, u, length_m, band) if isinstance(band, Polygon) and not band.is_empty else None


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    return math.degrees(math.acos(min(1.0, abs(float(u @ v)))))


def _station_span(inter: Any, p0_m: np.ndarray, u: np.ndarray) -> tuple[float, float] | None:
    xs = [
        float((np.asarray(pt[:2], dtype=float) - p0_m) @ u)
        for poly in _polygons(inter)
        for pt in poly.exterior.coords
    ]
    return (min(xs), max(xs)) if xs else None


def _before_overlap_area(before_walls: dict[str, PlanWall], id_a: str, id_b: str, upm: float) -> float:
    wa, wb = before_walls.get(id_a), before_walls.get(id_b)
    if wa is None or wb is None:
        return 0.0
    ga, gb = _wall_geom_m(wa, upm), _wall_geom_m(wb, upm)
    if ga is None or gb is None:
        return 0.0
    return float(ga[4].intersection(gb[4]).area)


def _is_ordinary_junction(
    geom_a: tuple[np.ndarray, np.ndarray, np.ndarray, float, Polygon],
    wall_a: PlanWall,
    geom_b: tuple[np.ndarray, np.ndarray, np.ndarray, float, Polygon],
    wall_b: PlanWall,
    inter: Any,
) -> bool:
    """True when ``inter`` is confined to a corner (L) or T junction where at least one wall ends cleanly."""
    p0_a, _p1_a, u_a, len_a, _band_a = geom_a
    p0_b, _p1_b, u_b, len_b, _band_b = geom_b
    angle = _angle_deg(u_a, u_b)
    area = float(inter.area)
    span_a = _station_span(inter, p0_a, u_a)
    span_b = _station_span(inter, p0_b, u_b)
    if span_a is None or span_b is None:
        return True
    if angle < MIN_JUNCTION_ANGLE_DEG:
        # Nearly collinear walls: only a negligible end touch is fine, not a lateral or axial overlap.
        ends_a = span_a[0] <= END_POKE_TOL_M or span_a[1] >= len_a - END_POKE_TOL_M
        ends_b = span_b[0] <= END_POKE_TOL_M or span_b[1] >= len_b - END_POKE_TOL_M
        return area <= COLLINEAR_TOUCH_AREA_M2 and (span_a[1] - span_a[0]) <= COLLINEAR_TOUCH_LEN_M and ends_a and ends_b
    sin_a = max(math.sin(math.radians(angle)), math.sin(math.radians(MIN_JUNCTION_ANGLE_DEG)))
    max_joint = JOINT_AREA_FACTOR * (float(wall_a.thickness_m) * float(wall_b.thickness_m)) / sin_a + JOINT_AREA_SLACK_M2
    if area > max_joint:
        return False
    term_a = span_a[0] <= END_POKE_TOL_M or span_a[1] >= len_a - END_POKE_TOL_M
    term_b = span_b[0] <= END_POKE_TOL_M or span_b[1] >= len_b - END_POKE_TOL_M
    return term_a or term_b


def _replace_change(changes: list[Change], kind: str, element_id: str, new_change: Change) -> None:
    """Replace any earlier entries for ``(kind, element_id)`` in ``changes`` while preserving the original ``before``."""
    first_before = None
    kept: list[Change] = []
    inserted = False
    for entry in changes:
        if entry.kind == kind and entry.element_id == element_id:
            if first_before is None and entry.before is not None:
                first_before = entry.before
            if not inserted:
                kept.append(new_change)
                inserted = True
        else:
            kept.append(entry)
    if not inserted:
        kept.append(new_change)
    elif first_before is not None and new_change.before is None and new_change.change != "added":
        new_change.before = first_before
    changes[:] = kept


def _move_hosted_openings(ctx: _Context, before: BuildingPlan, victim: PlanWall, host: PlanWall, changes: list[Change]) -> None:
    """Move openings hosted by ``victim`` onto ``host`` if they fit its band and length; raise EditError otherwise."""
    plan, upm = ctx.plan, ctx.upm
    hosted = [opening for opening in plan.openings if opening.host_wall_id == victim.id]
    if not hosted:
        return
    q0, _q1, v, host_len = _wall_axis(host)
    normal_host = np.asarray((-v[1], v[0]))
    half_host_t = float(host.thickness_m) * upm / 2.0
    before_openings = {o.id: o for o in before.openings}

    for opening in hosted:
        centre_xy = np.asarray(opening.center[:2], dtype=float)
        lateral = abs(float((centre_xy - q0) @ normal_host))
        if lateral > half_host_t + OPENING_BAND_TOL_M * upm:
            raise EditError(
                f"Opening {opening.id} on wall {victim.id} lies {lateral / upm:.2f} m off wall {host.id} and does not fit its band.",
                key="assistant.edit.opening_outside_wall",
                params={"id": opening.id, "wall": host.id, "overhang_m": round(lateral / upm, 2)},
            )
        station = float((centre_xy - q0) @ v)
        half_w = float(opening.width_m) * upm / 2.0
        overhang = max(0.0, half_w - station, station + half_w - host_len) / upm
        if overhang > OPENING_OVERHANG_M + 1e-6:
            raise EditError(
                f"Opening {opening.id} ({opening.width_m:.2f} m) on wall {victim.id} would reach {overhang:.2f} m beyond the ends of wall {host.id}.",
                key="assistant.edit.opening_outside_wall",
                params={"id": opening.id, "wall": host.id, "overhang_m": round(overhang, 2)},
            )
        for other in plan.openings:
            if other is opening or other.host_wall_id != host.id:
                continue
            other_station = float((np.asarray(other.center[:2], dtype=float) - q0) @ v)
            other_half = float(other.width_m) * upm / 2.0
            if abs(other_station - station) < half_w + other_half + OPENING_GAP_M * upm - 1e-9:
                raise EditError(
                    f"Opening {opening.id} from wall {victim.id} would overlap opening {other.id} on wall {host.id}.",
                    key="assistant.edit.overlap",
                    params={"id": opening.id, "other": other.id},
                )
        old_opening = before_openings.get(opening.id)
        before_snap = snapshot(before, "opening", old_opening) if old_opening is not None else snapshot(plan, "opening", opening)
        new_centre = q0 + v * station
        angle = math.atan2(float(v[1]), float(v[0]))
        if math.cos(angle - float(opening.axis_angle)) < 0.0:
            angle += math.pi
        opening.center = [float(new_centre[0]), float(new_centre[1])]
        opening.axis_angle = float(angle % (2.0 * math.pi))
        opening.wall_thickness_m = float(host.thickness_m)
        opening.host_wall_id = host.id
        _check_in_host(plan, opening, 0.0)
        _replace_change(
            changes,
            "opening",
            opening.id,
            Change(opening.id, "opening", "moved", before_snap, snapshot(plan, "opening", opening), f"moved from wall {victim.id} to wall {host.id}"),
        )


def _snap_connected_walls(
    ctx: _Context,
    before: BuildingPlan,
    victim: PlanWall,
    host: PlanWall,
    followed_ids: set[str],
    changes: list[Change],
) -> None:
    """Snap any wall that ended at ``victim`` (or followed ``victim``) cleanly to the facing face of ``host``."""
    plan, upm = ctx.plan, ctx.upm
    before_walls = {w.id: w for w in before.walls}
    before_victim = before_walls.get(victim.id)
    victim_band_before = wall_band(before_victim, upm) if before_victim is not None else wall_band(victim, upm)
    q0, _q1, v, host_len = _wall_axis(host)
    side_host = _face_a_side(host)
    half_host = float(host.thickness_m) * upm / 2.0
    sin_join = math.sin(math.radians(MIN_JUNCTION_ANGLE_DEG))
    overhang_before = {o.id: (opening_overhang_m(plan, o) or 0.0) for o in plan.openings}

    for other in plan.walls:
        if other.id in (victim.id, host.id) or len(other.centreline) < 2:
            continue
        before_other = before_walls.get(other.id)
        ref_pts = np.asarray((before_other or other).centreline, dtype=float)
        if len(ref_pts) < 2:
            continue
        reach = (float(other.thickness_m) / 2.0 + JOIN_BAND_SLACK_M + JOIN_END_REACH_M) * upm
        dists = [float(victim_band_before.distance(Point(float(pt[0]), float(pt[1])))) for pt in (ref_pts[0], ref_pts[-1])]
        was_followed = other.id in followed_ids
        if not was_followed and min(dists) > reach:
            continue
        end_idx = 0 if dists[0] <= dists[1] else len(other.centreline) - 1
        far_idx = len(other.centreline) - 1 if end_idx == 0 else 0
        far_end = np.asarray(other.centreline[far_idx], dtype=float)
        ref_end = ref_pts[end_idx]
        ref_far = ref_pts[far_idx]
        vec = ref_end - ref_far
        ref_len = float(np.linalg.norm(vec))
        if ref_len <= 1e-12:
            continue
        d_to_end = vec / ref_len
        denom = float(d_to_end @ side_host)
        if abs(denom) < sin_join:
            continue
        sign = 1.0 if float((far_end - q0) @ side_host) >= 0.0 else -1.0
        face_origin = q0 + side_host * sign * half_host
        t = float((face_origin - far_end) @ side_host) / denom
        if t < MIN_WALL_LENGTH_M * upm:
            continue
        new_end = far_end + d_to_end * t
        station = float((new_end - q0) @ v)
        end_reach = (float(other.thickness_m) / 2.0 + JOIN_END_REACH_M) * upm
        if not (-end_reach <= station <= host_len + end_reach):
            continue
        old_other_band = wall_band(other, upm)
        other.centreline[end_idx] = [float(new_end[0]), float(new_end[1])]
        _rebuild_faces(other, upm, _face_a_side(other))
        _update_bodies(ctx, old_other_band, wall_band(other, upm), other.id)
        for opening in plan.openings:
            if opening.host_wall_id == other.id:
                _check_in_host(plan, opening, overhang_before.get(opening.id, 0.0))
        before_snap = snapshot(before, "wall", before_other) if before_other is not None else snapshot(plan, "wall", other)
        _replace_change(
            changes,
            "wall",
            other.id,
            Change(other.id, "wall", "modified", before_snap, snapshot(plan, "wall", other), f"end follows wall {host.id}"),
        )


def _update_rooms_after_absorption(
    ctx: _Context,
    before: BuildingPlan,
    victim: PlanWall,
    host: PlanWall,
    changes: list[Change],
) -> None:
    """Keep rooms closed after ``victim`` is absorbed into ``host`` without altering floor or ceiling heights."""
    from samcloud.assistant.edits_full import _set_room_geometry

    plan, upm = ctx.plan, ctx.upm
    before_victim = next((w for w in before.walls if w.id == victim.id), victim)
    victim_band_before = wall_band(before_victim, upm)
    wall_bands = [wall_band(w, upm) for w in plan.walls if len(w.centreline) >= 2]
    walls_union = unary_union(wall_bands) if wall_bands else Polygon()
    vacated = victim_band_before.difference(walls_union) if not walls_union.is_empty else victim_band_before
    vacated_parts = _polygons(vacated)

    before_rooms = {r.id: r for r in before.rooms}
    before_polys = {r.id: p for r in before.rooms if (p := _room_polygon(r)) is not None}
    bridge = ROOM_BRIDGE_M * upm

    # Assign each vacated strip to the single room with the largest shared contact so rooms never overlap.
    extra_for_room: dict[str, list[Polygon]] = {}
    for part in vacated_parts:
        if part.area < 1e-6 * upm * upm:
            continue
        best: tuple[float, str] | None = None
        part_buf = part.buffer(bridge, join_style=2)
        for room_id, bpoly in before_polys.items():
            contact = float(part_buf.intersection(bpoly).area)
            if contact > ROOM_TOUCH_AREA_M2 * upm * upm and (best is None or contact > best[0]):
                best = (contact, room_id)
        if best is not None:
            extra_for_room.setdefault(best[1], []).append(part)

    touched_room_ids = {c.element_id for c in changes if c.kind == "room"}
    for room in plan.rooms:
        bpoly = before_polys.get(room.id)
        old_room = before_rooms.get(room.id)
        if bpoly is None or old_room is None:
            continue
        current_poly = _room_polygon(room)
        additions = extra_for_room.get(room.id, [])
        overlaps_walls = current_poly is not None and not walls_union.is_empty and current_poly.intersection(walls_union).area > 1e-4 * upm * upm
        touches_victim = bpoly.buffer(bridge, join_style=2).intersects(victim_band_before)
        if room.id not in touched_room_ids and not additions and not overlaps_walls and not touches_victim:
            continue

        poly: Any = bpoly
        for part in additions:
            seam = part.buffer(bridge, join_style=2).intersection(bpoly.buffer(bridge, join_style=2))
            poly = poly.union(part).union(seam)
        others = [p for rid, p in before_polys.items() if rid != room.id]
        if others:
            poly = poly.difference(unary_union(others))
        if not walls_union.is_empty:
            poly = poly.difference(walls_union)
        parts = _polygons(poly)
        if not parts:
            raise EditError(f"The edit would collapse room {room.id}.", key="assistant.edit.geometry", params={"id": room.id})
        kept = max(parts, key=lambda p: p.area)
        if kept.area <= 1e-6 * upm * upm:
            raise EditError(f"The edit would collapse room {room.id}.", key="assistant.edit.geometry", params={"id": room.id})
        _set_room_geometry(plan, room, kept)
        if kept.symmetric_difference(bpoly).area <= 1e-6 * upm * upm:
            # Room effectively unchanged from before: undo any temporary shift from _shift_wall.
            changes[:] = [c for c in changes if not (c.kind == "room" and c.element_id == room.id)]
        else:
            _replace_change(
                changes,
                "room",
                room.id,
                Change(room.id, "room", "modified", snapshot(before, "room", old_room), snapshot(plan, "room", room), f"edge follows wall {host.id}"),
            )


def _absorb_wall(
    ctx: _Context,
    before: BuildingPlan,
    changes: list[Change],
    victim: PlanWall,
    host: PlanWall,
    followed_ids: set[str],
) -> None:
    """Absorb ``victim`` into ``host``: move openings, snap connected walls, remove victim, update rooms and bodies."""
    plan, upm = ctx.plan, ctx.upm
    before_walls = {w.id: w for w in before.walls}
    before_victim = before_walls.get(victim.id)
    victim_band_after = wall_band(victim, upm)
    victim_band_before = wall_band(before_victim, upm) if before_victim is not None else victim_band_after

    _move_hosted_openings(ctx, before, victim, host, changes)
    plan.walls.remove(victim)
    _snap_connected_walls(ctx, before, victim, host, followed_ids, changes)

    _update_bodies(ctx, victim_band_before.union(victim_band_after), None, victim.id)
    note = f"{victim.id} joins {host.id}"
    before_snap = snapshot(before, "wall", before_victim) if before_victim is not None else None
    _replace_change(changes, "wall", victim.id, Change(victim.id, "wall", "removed", before_snap, None, note))
    ctx.notes.append(note)

    _update_rooms_after_absorption(ctx, before, victim, host, changes)


def _check_absorption_room_sweep(
    before: BuildingPlan,
    victim: PlanWall,
    host: PlanWall,
    upm: float,
    *,
    op_name: str,
) -> None:
    """Refuse pushing a wall across a room onto another wall when the sweep covers > 0.5 m2 or > 20 % of a room."""
    if op_name not in ("move_wall", "align_walls_to_line"):
        return
    old_victim = next((w for w in before.walls if w.id == victim.id), None)
    if old_victim is None:
        return
    geom_before = _wall_geom_m(old_victim, upm)
    geom_after = _wall_geom_m(victim, upm)
    if geom_before is None or geom_after is None:
        return
    sweep = geom_before[4].union(geom_after[4]).convex_hull
    for room in before.rooms:
        room_poly = _room_polygon(room)
        if room_poly is None:
            continue
        room_poly_m = affinity.scale(room_poly, 1.0 / upm, 1.0 / upm, origin=(0, 0))
        room_area_m2 = float(room_poly_m.area)
        if room_area_m2 <= 1e-6:
            continue
        swept_m2 = float(sweep.intersection(room_poly_m).area)
        if swept_m2 > SWEEP_MAX_M2 or swept_m2 > SWEEP_MAX_SHARE * room_area_m2:
            share_pct = int(round(100.0 * swept_m2 / room_area_m2))
            raise EditError(
                f"Moving wall {victim.id} onto wall {host.id} sweeps over {swept_m2:.2f} m2 ({share_pct} %) of room "
                f"{room.id} ({room.name}), which would leave rooms without a separating wall. "
                f"Use delete_wall on {victim.id} and merge_rooms instead.",
                key="assistant.edit.wall_sweeps_room",
                params={
                    "id": victim.id,
                    "host": host.id,
                    "room": room.id,
                    "area_m2": round(swept_m2, 3),
                    "share_pct": share_pct,
                },
            )


def _record_join_ref(ctx: _Context, op: EditOp | None, host_id: str) -> None:
    sig = signature_of(ctx.plan, host_id)
    if sig is None:
        return
    base_refs = (op.params.get("_refs") or {}) if op is not None and isinstance(op.params.get("_refs"), dict) else {}
    refs = ctx.resolved.setdefault("_refs", dict(base_refs))
    refs[host_id] = sig


def _try_absorb_covered(
    ctx: _Context,
    before: BuildingPlan,
    changes: list[Change],
    primary_ids: set[str],
    followed_ids: set[str],
    *,
    op_name: str = "",
    op: EditOp | None = None,
) -> None:
    """Absorb any edited wall that ended up >= 70 % covered by one other wall within <= 20 degrees."""
    upm = ctx.upm
    before_walls = {w.id: w for w in before.walls}
    absorbed: list[tuple[str, str]] = []
    for wall_id in sorted(primary_ids):
        victim = next((w for w in ctx.plan.walls if w.id == wall_id), None)
        if victim is None:
            continue
        geom_v = _wall_geom_m(victim, upm)
        if geom_v is None or geom_v[4].area <= 1e-9:
            continue
        best: tuple[float, PlanWall] | None = None
        for other in ctx.plan.walls:
            if other is victim:
                continue
            geom_o = _wall_geom_m(other, upm)
            if geom_o is None:
                continue
            if _angle_deg(geom_v[2], geom_o[2]) > ABSORB_MAX_ANGLE_DEG:
                continue
            area = float(geom_v[4].intersection(geom_o[4]).area)
            if area / geom_v[4].area < ABSORB_MIN_COVER:
                continue
            # Prefer an unedited wall as the host, otherwise the larger/longer one.
            if other.id in primary_ids and (len(victim.centreline) >= 2 and geom_v[3] > geom_o[3]):
                continue
            before_area = _before_overlap_area(before_walls, victim.id, other.id, upm)
            if area <= before_area + OVERLAP_GROWTH_TOL_M2 and victim.id in before_walls and other.id in before_walls:
                continue
            if best is None or area > best[0]:
                best = (area, other)
        if best is not None:
            host = best[1]
            _check_absorption_room_sweep(before, victim, host, upm, op_name=op_name)
            _absorb_wall(ctx, before, changes, victim, host, followed_ids)
            absorbed.append((victim.id, host.id))
            _record_join_ref(ctx, op, host.id)
    if absorbed:
        if len(absorbed) == 1 and (op is None or op.target is None or absorbed[0][0] == op.target):
            ctx.resolved["_joins"] = absorbed[0][1]
        else:
            ctx.resolved["_joins"] = {v_id: h_id for v_id, h_id in absorbed}


def _resolve_replay_host(ctx: _Context, host_id: str, victim: PlanWall, refs: dict[str, Any]) -> PlanWall | None:
    """Resolve the host wall on replay from its id or stored signature; None when the host no longer exists."""
    stored = refs.get(host_id)
    resolved_id: str | None = host_id
    if isinstance(stored, dict):
        resolved_id = resolve_signature(ctx.plan, stored, preferred_id=host_id, strict=True)
    if resolved_id is None:
        return None
    return next((w for w in ctx.plan.walls if w.id == resolved_id and w is not victim), None)


def _replay_absorb(
    ctx: _Context,
    before: BuildingPlan,
    changes: list[Change],
    primary_ids: set[str],
    followed_ids: set[str],
    *,
    op: EditOp | None = None,
) -> None:
    """On replay, absorb only when the op carries ``_joins`` and the host wall still exists."""
    if op is None:
        return
    joins = op.params.get("_joins")
    if not joins:
        return
    refs = op.params.get("_refs") if isinstance(op.params.get("_refs"), dict) else {}
    pairs: list[tuple[str, str]]
    if isinstance(joins, str):
        target_id = op.target if op.target in primary_ids else (sorted(primary_ids)[0] if len(primary_ids) == 1 else "")
        pairs = [(target_id, joins)] if target_id else []
    elif isinstance(joins, dict):
        pairs = [(str(v_id), str(h_id)) for v_id, h_id in joins.items() if str(v_id) in primary_ids]
    else:
        return

    resolved_pairs: list[tuple[str, str]] = []
    for victim_id, host_id in pairs:
        victim = next((w for w in ctx.plan.walls if w.id == victim_id), None)
        if victim is None:
            continue
        host = _resolve_replay_host(ctx, host_id, victim, refs)
        if host is None:
            continue
        _absorb_wall(ctx, before, changes, victim, host, followed_ids)
        resolved_pairs.append((victim_id, host.id))
        _record_join_ref(ctx, op, host.id)
    if resolved_pairs:
        if isinstance(joins, str) and len(resolved_pairs) == 1:
            ctx.resolved["_joins"] = resolved_pairs[0][1]
        else:
            ctx.resolved["_joins"] = {v_id: h_id for v_id, h_id in resolved_pairs}


def _thickness_scale(before_walls: dict[str, PlanWall], wall: PlanWall) -> float:
    old = before_walls.get(wall.id)
    if old is None or float(old.thickness_m) <= 1e-9:
        return 1.0
    return max(1.0, float(wall.thickness_m) / float(old.thickness_m))


def _find_wall_overlaps(
    before: BuildingPlan,
    after: BuildingPlan,
    edited_ids: set[str],
    *,
    apply_thickness_margin: bool = True,
) -> list[dict[str, Any]]:
    """Return newly created wall overlaps beyond an ordinary corner / T junction."""
    upm = after.units_per_metre or 1.0
    before_walls = {w.id: w for w in before.walls}
    geoms = {w.id: _wall_geom_m(w, upm) for w in after.walls}
    walls = list(after.walls)
    overlaps: list[dict[str, Any]] = []

    for index, wall_a in enumerate(walls):
        geom_a = geoms.get(wall_a.id)
        if geom_a is None:
            continue
        for wall_b in walls[index + 1:]:
            if wall_a.id not in edited_ids and wall_b.id not in edited_ids:
                continue
            geom_b = geoms.get(wall_b.id)
            if geom_b is None:
                continue
            inter = geom_a[4].intersection(geom_b[4])
            area = float(inter.area)
            if area <= MIN_OVERLAP_M2:
                continue
            area_before = _before_overlap_area(before_walls, wall_a.id, wall_b.id, upm)
            scale = (_thickness_scale(before_walls, wall_a) * _thickness_scale(before_walls, wall_b)
                     if apply_thickness_margin else 1.0)
            margin = THICKNESS_OVERLAP_MARGIN if scale > 1.0 + 1e-9 else 1.0
            if area <= area_before * scale * margin + OVERLAP_GROWTH_TOL_M2:
                continue
            if _is_ordinary_junction(geom_a, wall_a, geom_b, wall_b, inter):
                continue

            first, g_first, second, g_second = (
                (wall_a, geom_a, wall_b, geom_b) if wall_a.id in edited_ids else (wall_b, geom_b, wall_a, geom_a)
            )
            angle = _angle_deg(g_first[2], g_second[2])
            span = _station_span(inter, g_first[0], g_first[2])
            overlap_len = (span[1] - span[0]) if span is not None else 0.0
            share = 100.0 * area / max(min(g_first[4].area, g_second[4].area), 1e-9)
            overlaps.append({
                "id": first.id,
                "other": second.id,
                "area": area,
                "area_m2": round(area, 3),
                "share_pct": int(round(share)),
                "angle_deg": round(angle, 1),
                "overlap_len": overlap_len,
            })
    return overlaps


def wall_overlap_findings(before: BuildingPlan, after: BuildingPlan, wall_ids: set[str]) -> list[dict[str, Any]]:
    """New wall overlaps involving ``wall_ids`` beyond ordinary junctions (for post-request control)."""
    if not wall_ids:
        return []
    return _find_wall_overlaps(before, after, wall_ids, apply_thickness_margin=True)


def _check_remaining_overlaps(
    ctx: _Context,
    before: BuildingPlan,
    edited_ids: set[str],
) -> None:
    """Refuse any newly created wall overlap beyond an ordinary corner / T junction (skipped on replay)."""
    for item in _find_wall_overlaps(before, ctx.plan, edited_ids, apply_thickness_margin=True):
        if item["angle_deg"] <= ABSORB_MAX_ANGLE_DEG:
            suggestion = (
                "Use delete_wall to remove the duplicate, merge_walls to combine collinear walls, "
                "extend_wall with negative start_m/end_m to shorten it, or move_wall with another distance."
            )
        else:
            suggestion = (
                "Use extend_wall with negative start_m/end_m to shorten it to the junction, "
                "delete_wall, merge_walls, or move_wall with another distance."
            )
        message = (
            f"Wall {item['id']} would overlap wall {item['other']} by {item['area']:.2f} m2 ({item['share_pct']} %, "
            f"{item['overlap_len']:.2f} m along wall, angle {item['angle_deg']:.1f} deg). {suggestion}"
        )
        if ctx.replay:
            ctx.notes.append(f"warning: {message}")
            continue
        raise EditError(
            message,
            key="assistant.edit.wall_overlap",
            params={
                "id": item["id"],
                "other": item["other"],
                "area_m2": item["area_m2"],
                "share_pct": item["share_pct"],
                "angle_deg": item["angle_deg"],
                "suggestion": suggestion,
            },
        )


def _report_wall_collisions(ctx: _Context, before: BuildingPlan, edited_ids: set[str]) -> None:
    """Report in ``ctx.notes`` when an edited wall newly runs into furniture or cuts another wall's opening."""
    plan, upm = ctx.plan, ctx.upm
    before_walls = {w.id: w for w in before.walls}

    for wall in plan.walls:
        if wall.id not in edited_ids:
            continue
        geom_after = _wall_geom_m(wall, upm)
        if geom_after is None:
            continue
        band_after = geom_after[4]
        old_wall = before_walls.get(wall.id)
        geom_before = _wall_geom_m(old_wall, upm) if old_wall is not None else None
        band_before = geom_before[4] if geom_before is not None else Polygon()

        for item in plan.furniture:
            poly = _polygon_of(item.footprint)
            if poly is None:
                continue
            poly_m = affinity.scale(poly, 1.0 / upm, 1.0 / upm, origin=(0, 0))
            hit_after = float(band_after.intersection(poly_m).area)
            hit_before = float(band_before.intersection(poly_m).area) if not band_before.is_empty else 0.0
            if hit_after > max(COLLISION_MIN_AREA_M2, hit_before + COLLISION_MIN_AREA_M2):
                label = item.label or item.semantic_label or item.id
                ctx.notes.append(f"warning: wall {wall.id} now runs into furniture {item.id} ({label}, {hit_after:.2f} m2)")

        for opening in plan.openings:
            if opening.host_wall_id == wall.id:
                continue
            cx, cy = float(opening.center[0]) / upm, float(opening.center[1]) / upm
            ax = np.asarray((math.cos(opening.axis_angle), math.sin(opening.axis_angle)))
            nm = np.asarray((-ax[1], ax[0]))
            hw = float(opening.width_m) / 2.0
            ht = max(float(opening.wall_thickness_m), 0.05) / 2.0
            centre = np.asarray((cx, cy))
            op_rect = Polygon([tuple(centre + ax * a + nm * b) for a, b in ((-hw, -ht), (hw, -ht), (hw, ht), (-hw, ht))])
            hit_after = float(band_after.intersection(op_rect).area)
            hit_before = float(band_before.intersection(op_rect).area) if not band_before.is_empty else 0.0
            if hit_after > max(COLLISION_MIN_AREA_M2, hit_before + COLLISION_MIN_AREA_M2):
                host_info = f" in {opening.host_wall_id}" if opening.host_wall_id else ""
                ctx.notes.append(
                    f"warning: wall {wall.id} now cuts opening {opening.id} ({opening.kind}{host_info}, {hit_after:.2f} m2)"
                )


def check_wall_edit(
    ctx: _Context,
    before: BuildingPlan,
    changes: list[Change],
    *,
    op_name: str = "",
    op: EditOp | None = None,
) -> None:
    """Validate wall-body changes after an edit: absorb nearly covered walls, refuse invalid overlaps, warn collisions."""
    wall_changes = [c for c in changes if c.kind == "wall" and c.change != "removed"]
    if not wall_changes:
        return
    followed_ids = {c.element_id for c in wall_changes if str(c.note or "").startswith("end follows")}
    primary_ids = {c.element_id for c in wall_changes} - followed_ids
    if not primary_ids:
        primary_ids = {c.element_id for c in wall_changes}

    if ctx.replay:
        if op_name in WALL_PLACE_OPS or not op_name:
            _replay_absorb(ctx, before, changes, primary_ids, followed_ids, op=op)
    elif op_name in WALL_PLACE_OPS:
        _try_absorb_covered(ctx, before, changes, primary_ids, followed_ids, op_name=op_name, op=op)

    remaining_ids = {c.element_id for c in changes if c.kind == "wall" and c.change != "removed"}
    _check_remaining_overlaps(ctx, before, remaining_ids)
    _report_wall_collisions(ctx, before, remaining_ids)


__all__ = [
    "ABSORB_MAX_ANGLE_DEG",
    "ABSORB_MIN_COVER",
    "MIN_JUNCTION_ANGLE_DEG",
    "check_wall_edit",
    "wall_overlap_findings",
]
