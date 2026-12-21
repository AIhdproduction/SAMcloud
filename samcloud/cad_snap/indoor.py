# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor adapter: snap the clean plan (DXF layers, openings, rooms, wall pieces / bodies) before DXF and IFC are written.

Called from ``samcloud.ortho.plan`` after all plan stages and before the DXF result and ``plan_model.json`` are built,
so the DXF (result.json) and the IFC (plan_model.json) are produced from the same snapped geometry.

Elements: every wall run (collinear double-wall pieces with both faces; single-line walls as one face) and both jambs
of every door / window (vertical 3D lines only).  A wall keeps its thickness: a line on either face shifts the whole
run, and everything inside the run's band (both faces, axis, hatch, opening symbols) moves with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from shapely.geometry import Polygon

from samcloud.lines3d.boundaries import (
    KIND_HEAD,
    KIND_JAMB,
    KIND_WALL_CEILING,
    KIND_WALL_FLOOR,
)

from samcloud.cad_snap.config import CadSnapSettings, load_cad_snap_settings
from samcloud.cad_snap.field import Band, DisplacementField, band_for, bands_touching, problem_area
from samcloud.cad_snap.lines import Lines3D, load_lines3d, quality_mask, with_class_codes
from samcloud.cad_snap.match import SnapDecision, SnapElement, match_elements, try_element
from samcloud.cad_snap.report import build_report, write_report

_LOGGER = logging.getLogger(__name__)
_PARALLEL_COS = math.cos(math.radians(1.0))


@dataclass
class IndoorSnapOutcome:
    applied: bool
    layers: dict[str, list[dict[str, Any]]]
    openings: list[Any]
    rooms: list[Polygon]
    wall_pieces: list[dict[str, Any]] | None
    wall_bodies: list[Polygon]
    extra_polygons: list[Polygon]
    decisions: list[SnapDecision] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    report_path: Path | None = None
    field: DisplacementField | None = None


# --------------------------------------------------------------------------------------------------------------
# elements
# --------------------------------------------------------------------------------------------------------------

def _wall_runs_from_pieces(pieces: list[dict[str, Any]], upm: float, z_range: tuple[float, float] | None,
                           skipped: list[SnapDecision] | None = None) -> list[SnapElement]:
    """One element per run of collinear pieces with coincident faces (gap along the run <= 3 m)."""
    records = []
    for index, piece in enumerate(pieces):
        a = np.asarray(piece["face"], dtype=float)[:, :2]
        b = np.asarray(piece["face_b"], dtype=float)[:, :2]
        length = float(np.linalg.norm(a[1] - a[0])) if a.shape == (2, 2) and b.shape == (2, 2) else 0.0
        if not np.isfinite(length) or length <= 1e-9:
            if skipped is not None:
                skipped.append(SnapDecision(f"wall:W{index + 1:03d}", "wall", False, "invalid_element", extra={"error": "zero-length or malformed wall piece"}))
            continue
        u = (a[1] - a[0]) / length
        n = np.asarray((-u[1], u[0]))
        records.append((index, a, b, u, n, float((b[0] - a[0]) @ n)))
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    eps = 0.02 * upm
    for i, (_, a_i, _, u_i, n_i, f_i) in enumerate(records):
        for j in range(i + 1, len(records)):
            _, a_j, b_j, u_j, _, _ = records[j]
            if abs(float(u_i @ u_j)) < _PARALLEL_COS:
                continue
            s_a = (a_j - a_i[0]) @ n_i
            s_b = (b_j - a_i[0]) @ n_i
            same = (np.abs(s_a).max() <= eps and np.abs(s_b - f_i).max() <= eps) or (np.abs(s_b).max() <= eps and np.abs(s_a - f_i).max() <= eps)
            if not same:
                continue
            t_i = sorted(((a_i - a_i[0]) @ u_i).tolist())
            t_j = sorted(((a_j - a_i[0]) @ u_i).tolist())
            if max(t_j[0] - t_i[1], t_i[0] - t_j[1]) > 3.0 * upm:
                continue
            parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for position in range(len(records)):
        groups.setdefault(find(position), []).append(position)
    elements = []
    for members in groups.values():
        first = records[members[0]]
        origin, u, n, f_b = first[1][0], first[3], first[4], first[5]
        ts = [float(value) for position in members for value in ((records[position][1] - origin) @ u)]
        piece_ids = [records[position][0] for position in members]
        meta: dict[str, Any] = {"pieces": [f"W{value + 1:03d}" for value in sorted(piece_ids)]}
        if any(str(pieces[value].get("kind")) == "exterior" for value in piece_ids):
            meta["face_classes"] = [("*",), ()]  # an exterior wall is seen from the room only: lines belong to its measured face
        meta["room_side"] = -1.0 if f_b > 0 else 1.0  # the measured face 0 looks into the room, away from the wall body
        key = f"wall:W{piece_ids[0] + 1:03d}"
        element = try_element(skipped, key, "wall", lambda: SnapElement(key, "wall", origin, u, (min(ts), max(ts)), (0.0, f_b), z_range, meta=meta))
        if element is not None:
            elements.append(element)
    return elements


def _wall_runs_from_lines(entities: list[dict[str, Any]], upm: float, z_range: tuple[float, float] | None,
                          skipped: list[SnapDecision] | None = None) -> list[SnapElement]:
    elements = []
    for entity in entities:
        if entity.get("type") == "line":
            points = [entity["start"], entity["end"]]
        elif entity.get("type") == "polyline" and not entity.get("closed") and len(entity.get("points", [])) >= 2:
            points = list(entity["points"])
        else:
            continue
        for start, end in zip(points[:-1], points[1:]):
            if float(np.linalg.norm(np.asarray(end, float)[:2] - np.asarray(start, float)[:2])) > 0.05 * upm:
                key = f"wall:L{len(elements) + 1:03d}"
                element = try_element(skipped, key, "wall", lambda: SnapElement.from_segment(key, "wall", start, end, z_range=z_range))
                if element is not None:
                    elements.append(element)
    return elements


def _host_run(opening: Any, walls: list[SnapElement], upm: float) -> SnapElement | None:
    centre = np.asarray(opening.center, dtype=float)[:2]
    axis = np.asarray((math.cos(float(opening.axis_angle)), math.sin(float(opening.axis_angle))))
    best, best_distance = None, math.inf
    for wall in walls:
        if abs(float(axis @ wall.direction)) < math.cos(math.radians(10.0)):
            continue
        relative = centre - wall.origin
        t, s = float(relative @ wall.direction), float(relative @ wall.normal)
        low, high = min(wall.faces), max(wall.faces)
        margin = 0.05 * upm
        if not (wall.t_range[0] - margin <= t <= wall.t_range[1] + margin and low - margin <= s <= high + margin):
            continue
        distance = abs(s - 0.5 * (low + high))
        if distance < best_distance:
            best, best_distance = wall, distance
    return best


def _jamb_elements(openings: list[Any], walls: list[SnapElement], upm: float, floor_z: float | None, ceiling_z: float | None,
                   skipped: list[SnapDecision] | None = None) -> tuple[list[SnapElement], dict[int, tuple[str | None, str | None, SnapElement | None]]]:
    elements: list[SnapElement] = []
    hosts: dict[int, tuple[str | None, str | None, SnapElement | None]] = {}
    for index, opening in enumerate(openings):
        kind = str(opening.kind).upper()
        if kind not in {"DOOR", "WINDOW"}:
            continue
        host = _host_run(opening, walls, upm)
        if host is None:
            hosts[index] = (None, None, None)
            continue
        t_c = float((np.asarray(opening.center, float)[:2] - host.origin) @ host.direction)
        reach = 0.5 * float(opening.width) + 0.15 * upm
        host.meta.setdefault("exclude_t", []).append((t_c - reach, t_c + reach))  # lines in the opening are not wall faces
        low, high = min(host.faces), max(host.faces)
        thickness = high - low
        z_range = None
        if floor_z is not None:
            sill = getattr(opening, "sill_m", None)
            head = getattr(opening, "head_m", None)
            bottom = floor_z + (float(sill) * upm if sill is not None and getattr(opening, "height_source", None) else 0.0)
            top = floor_z + float(head) * upm if head is not None and getattr(opening, "height_source", None) else (ceiling_z if ceiling_z is not None else floor_z + 2.2 * upm)
            z_range = (bottom, top)
        ids: list[str | None] = []
        for side in (-1.0, 1.0):
            t_j = t_c + side * 0.5 * float(opening.width)
            origin = host.origin + host.direction * t_j + host.normal * low
            key = f"jamb:O{index + 1:03d}{'L' if side < 0 else 'R'}"
            element = try_element(skipped, key, "opening_jamb", lambda: SnapElement(
                key, "opening_jamb", origin, host.normal, (0.0, max(thickness, 0.02 * upm)), (0.0,), z_range, True,
                {"opening": f"O{index + 1:03d}", "host": host.id, "side": side},
            ))
            if element is not None:
                elements.append(element)
            ids.append(None if element is None else element.id)
        if None in ids:  # one jamb degenerate: the opening keeps its width (both jambs or none)
            elements = [item for item in elements if item.id not in ids]
            continue
        hosts[index] = (ids[0], ids[1], host)
    return elements, hosts


def _kind_evidence_elements(base_elements: list[SnapElement], element_type: str, kinds: tuple[int, ...]) -> list[SnapElement]:
    """Clones of the base elements that match only lines of the given WP2 kinds.

    The clones carry no own band: a matching decision is copied onto the base element by ``_merge_kind_decisions``,
    so the displacement field only ever sees the base element (no double move).
    """
    clones: list[SnapElement] = []
    for base in base_elements:
        meta = dict(base.meta)
        meta["base"] = base.id
        meta["kinds"] = tuple(kinds)
        clones.append(SnapElement(
            f"{base.id}:{element_type}", element_type, base.origin.copy(), base.direction.copy(), base.t_range,
            base.faces, base.z_range, base.vertical_only, meta,
        ))
    return clones


def _shift_into_free_space(base_element: SnapElement, decision: SnapDecision, free_space: Callable[[np.ndarray], np.ndarray]) -> bool:
    """True when the proposed face position would land on observed free space (any of five sampled points)."""
    face_index = decision.faces_hit[0] if decision.faces_hit else 0
    face = base_element.faces[min(max(face_index, 0), len(base_element.faces) - 1)]
    t = np.linspace(base_element.t_range[0], base_element.t_range[1], 5)
    offsets = face + decision.shift + decision.slope * (t - decision.t_center)
    points = base_element.origin + np.outer(t, base_element.direction) + np.outer(offsets, base_element.normal)
    return bool(np.asarray(free_space(points)).any())


def _merge_kind_decisions(base_elements: list[SnapElement], evidence_elements: list[SnapElement], decisions: dict[str, SnapDecision],
                          free_space: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
    """Copy a snapped kind-evidence clone onto its base element (the only geometry the field moves) or reject it."""
    bases = {element.id: element for element in base_elements}
    for evidence in evidence_elements:
        base_id = evidence.meta.get("base")
        if base_id is None:
            continue
        d_evidence = decisions.get(evidence.id)
        d_base = decisions.get(base_id)
        if d_evidence is None or d_base is None or not d_evidence.snapped:
            continue
        if d_base.snapped:
            d_evidence.snapped, d_evidence.reason = False, "base_snapped"
            continue
        base = bases.get(base_id)
        if free_space is not None and base is not None and _shift_into_free_space(base, d_evidence, free_space):
            d_evidence.snapped, d_evidence.reason = False, "free_space"
            continue
        d_base.shift, d_base.slope = d_evidence.shift, d_evidence.slope
        d_base.t_center = d_evidence.t_center
        d_base.matched_lines = list(d_evidence.matched_lines)
        d_base.faces_hit = list(d_evidence.faces_hit)
        d_base.coverage_m = d_evidence.coverage_m
        d_base.snapped, d_base.reason = True, "snapped"
        for key in ("moved_faces", "thickness_m", "thickness_out_of_bounds_m"):
            if key in d_evidence.extra:
                d_base.extra[key] = d_evidence.extra[key]
        d_base.extra["evidence"] = evidence.type
        d_evidence.extra["base"] = base_id  # applied through the base element, kept snapped for the report


def _head_decisions(openings: list[Any], hosts: dict[int, tuple[str | None, str | None, SnapElement | None]],
                    lines: Lines3D, settings: Any, floor_z: float | None, upm: float) -> tuple[list[SnapDecision], dict[int, float]]:
    """Independent z-only head-height snaps of door / window openings from KIND_HEAD lines (no band)."""
    decisions: list[SnapDecision] = []
    changes: dict[int, float] = {}
    if not len(lines):
        return decisions, changes
    p0, p1 = lines.endpoints[:, 0], lines.endpoints[:, 1]
    delta = p1 - p0
    plan = np.linalg.norm(delta[:, :2], axis=1)
    direction = delta[:, :2] / np.maximum(plan, 1e-12)[:, None]
    zmid = 0.5 * (p0[:, 2] + p1[:, 2])
    kind_ok = np.asarray(lines.kind) == KIND_HEAD
    if settings.min_views > 0:
        kind_ok &= np.asarray(lines.n_views) >= int(settings.min_views)
    if settings.min_kind_share > 0:
        kind_ok &= (np.asarray(lines.kind) < 0) | (np.asarray(lines.kind_share) >= float(settings.min_kind_share))
    cos_limit = math.cos(math.radians(float(settings.max_angle_deg)))
    tol = float(settings.tolerance_m) * upm
    zm = float(settings.z_margin_m) * upm
    for index, opening in enumerate(openings):
        if str(opening.kind).upper() not in {"DOOR", "WINDOW"}:
            continue
        _left, _right, host = hosts.get(index, (None, None, None))
        if host is None:
            continue
        key = f"head:O{index + 1:03d}"
        decision = SnapDecision(key, "opening_edge", False, "no_head", upm=upm)
        head_m = getattr(opening, "head_m", None)
        if head_m is None or floor_z is None:
            decisions.append(decision)
            continue
        centre = np.asarray(opening.center, dtype=float)[:2]
        t_c = float((centre - host.origin) @ host.direction)
        half = 0.5 * float(opening.width)
        cad_z = float(floor_z) + float(head_m) * upm
        span_low, span_high = t_c - half - tol, t_c + half + tol
        ta = (p0[:, :2] - host.origin) @ host.direction
        tb = (p1[:, :2] - host.origin) @ host.direction
        overlap = (np.maximum(ta, tb) >= span_low) & (np.minimum(ta, tb) <= span_high)
        mask = (kind_ok & (plan > 1e-9) & overlap & (np.abs(direction @ host.direction) >= cos_limit)
                & (np.abs(zmid - cad_z) <= zm))
        candidates = np.flatnonzero(mask)
        decision.candidates = int(len(candidates))
        if not len(candidates):
            decision.reason = "no_line"
            decisions.append(decision)
            continue
        z = float(np.median(zmid[candidates]))
        dz = z - cad_z
        decision.matched_lines = [int(value) for value in candidates]
        if abs(dz) > float(settings.max_shift_m) * upm:
            decision.reason = "shift_too_large"
            decision.extra["proposed_shift_m"] = round(abs(dz) / upm, 4)
        elif abs(dz) < float(settings.min_shift_m) * upm:
            decision.reason = "aligned"
        else:
            decision.snapped, decision.reason, decision.shift = True, "snapped", dz
            changes[index] = (z - float(floor_z)) / upm
        decisions.append(decision)
    return decisions, changes


# --------------------------------------------------------------------------------------------------------------
# applying the field
# --------------------------------------------------------------------------------------------------------------

def _close(a: Any, b: Any, eps: float) -> bool:
    return a is not None and b is not None and float(np.max(np.abs(np.asarray(a, float)[:2] - np.asarray(b, float)[:2]))) <= eps


def _apply_entity(entity: dict[str, Any], displace: DisplacementField, opening_moves: list[tuple[np.ndarray, np.ndarray, float, float, Any]], eps: float) -> dict[str, Any]:
    moved = dict(entity)
    for key in ("points", "fit_points"):
        if moved.get(key):
            moved[key] = displace.apply_list(moved[key])
    if moved.get("holes"):
        moved["holes"] = [displace.apply_list(ring) for ring in moved["holes"]]
    for key in ("start", "end"):
        if moved.get(key) is not None:
            moved[key] = displace.apply_list([moved[key]])[0]
    centre = moved.get("_opening_center")
    match = next((item for item in opening_moves if _close(centre, item[0], eps)), None) if centre is not None else None
    for key in ("point", "center"):
        if moved.get(key) is None:
            continue
        if match is not None and moved.get("type") == "text":
            moved[key] = (np.asarray(moved[key], float)[:2] + (match[1] - match[0])).tolist() + list(moved[key][2:])
        else:
            moved[key] = displace.apply_list([moved[key]])[0]
    if match is not None:
        old_centre, new_centre, old_width, new_width, opening = match[:5]
        thickness_ratio = match[5] if len(match) > 5 else 1.0
        moved["_opening_center"] = new_centre.tolist()
        old_thickness = float(getattr(opening, "wall_thickness", 0.0) or 0.0)
        if moved.get("type") == "insert" and abs(thickness_ratio - 1.0) > 1e-12 and old_thickness > 0:
            if abs(float(moved.get("yscale", 0.0)) - old_thickness) <= 1e-6 * max(1.0, old_thickness):
                moved["yscale"] = old_thickness * thickness_ratio  # window symbol depth follows the new wall thickness
        if moved.get("type") == "insert" and abs(new_width - old_width) > 1e-12 and old_width > 0:
            if abs(float(moved.get("xscale", 0.0)) - old_width) <= 1e-6 * max(1.0, old_width):
                if abs(float(moved.get("yscale", 0.0)) - float(moved.get("xscale", 0.0))) <= 1e-9:
                    moved["yscale"] = new_width
                moved["xscale"] = new_width
    return moved


def _polygon_ok(before: Polygon, after: Polygon) -> bool:
    if after.is_empty or not after.is_valid or before.area <= 0:
        return after.is_valid and not after.is_empty
    ratio = after.area / before.area
    return 0.8 <= ratio <= 1.25


# --------------------------------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------------------------------

def snap_indoor_plan(
    project_dir: Path | str,
    *,
    frame: Any,
    units_per_metre: float,
    floor_z: float | None,
    ceiling_z: float | None,
    layers: dict[str, list[dict[str, Any]]],
    openings: list[Any],
    rooms: list[Polygon],
    wall_pieces: list[dict[str, Any]] | None,
    wall_bodies: list[Polygon],
    extra_polygons: list[Polygon] | None = None,
    settings: CadSnapSettings | None = None,
    lines: Lines3D | None = None,
    report_dir: Path | str | None = None,
    free_space: Callable[[np.ndarray], np.ndarray] | None = None,
) -> IndoorSnapOutcome | None:
    """Snapped copies of the plan inputs; None when snapping is disabled (callers keep their objects untouched).

    ``lines`` overrides the project's lines file (already in the cloud's file coordinates).  Never raises for missing
    or unusable lines: the inputs come back unchanged with the reason in the report.
    """
    chosen = settings if settings is not None else load_cad_snap_settings()
    if not chosen.enabled:
        return None
    upm = float(units_per_metre)
    unchanged = IndoorSnapOutcome(False, layers, list(openings), list(rooms), wall_pieces, list(wall_bodies), list(extra_polygons or []))
    lines_path = chosen.lines_file(project_dir)
    raw = lines if lines is not None else load_lines3d(lines_path)
    lines_info: dict[str, Any] = {"path": str(lines_path) if lines is None else (lines.source or "<given>"), "total": 0 if raw is None else len(raw)}
    if raw is None or not len(raw):
        unchanged.report = build_report([], mode="indoor", lines_info=lines_info, status="no_lines")
        unchanged.report_path = write_report(unchanged.report, report_dir) if report_dir is not None else None
        return unchanged
    frame_ok, frame_reason = indoor_frame_ok(raw, project_dir)
    lines_info["frame_kind"] = raw.frame_kind or None
    if not frame_ok:
        _LOGGER.warning("cad_snap indoor skipped: %s", frame_reason)
        unchanged.report = build_report([], mode="indoor", lines_info=lines_info, status=f"frame_unknown: {frame_reason}")
        unchanged.report_path = write_report(unchanged.report, report_dir) if report_dir is not None else None
        return unchanged
    coded, lines_info["classes"] = with_class_codes(raw, project_dir)
    if coded is None:
        _LOGGER.warning("cad_snap indoor skipped: %s", lines_info["classes"])
        unchanged.report = build_report([], mode="indoor", lines_info=lines_info, status=f"classes_unknown: {lines_info['classes']}")
        unchanged.report_path = write_report(unchanged.report, report_dir) if report_dir is not None else None
        return unchanged
    local = coded.transformed(frame.to_local)
    keep, rejected = quality_mask(local, chosen.quality, 1.0 / upm)
    good = local.subset(keep)
    lines_info.update({"passed_quality": int(keep.sum()), "rejected": rejected})
    z_range = (float(floor_z), float(ceiling_z)) if floor_z is not None and ceiling_z is not None else None
    skipped: list[SnapDecision] = []
    walls = _wall_runs_from_pieces(wall_pieces, upm, z_range, skipped) if wall_pieces else _wall_runs_from_lines(layers.get("A-WALL", []), upm, z_range, skipped)
    jambs, hosts = _jamb_elements(openings, walls, upm, floor_z, ceiling_z, skipped)
    wall_floor = chosen.type("wall_floor")
    wall_ceiling = chosen.type("wall_ceiling")
    opening_edge = chosen.type("opening_edge")
    evidence: list[SnapElement] = []
    wall_kinds: list[int] = []
    if wall_floor.enabled:
        evidence += _kind_evidence_elements(walls, "wall_floor", (KIND_WALL_FLOOR,))
        wall_kinds.append(KIND_WALL_FLOOR)
    if wall_ceiling.enabled:
        evidence += _kind_evidence_elements(walls, "wall_ceiling", (KIND_WALL_CEILING,))
        wall_kinds.append(KIND_WALL_CEILING)
    if wall_kinds:  # the generic wall yields these lines to the kind-matched type
        for wall in walls:
            wall.meta["exclude_kinds"] = tuple(wall_kinds)
    if opening_edge.enabled:
        evidence += _kind_evidence_elements(jambs, "opening_edge", (KIND_JAMB,))
        for jamb in jambs:
            jamb.meta["exclude_kinds"] = (KIND_JAMB,)
    elements = walls + jambs
    all_elements = elements + evidence
    decisions = {decision.id: decision for decision in match_elements(all_elements, good, chosen.type, upm)}
    _merge_kind_decisions(elements, evidence, decisions, free_space=free_space)
    head_decisions, head_changes = _head_decisions(openings, hosts, good, opening_edge, floor_z, upm) if opening_edge.enabled else ([], {})
    for decision in head_decisions:
        decisions[decision.id] = decision
    for index, (left, right, host) in hosts.items():
        if host is None:
            for side in ("L", "R"):
                key = f"jamb:O{index + 1:03d}{side}"
                decisions[key] = SnapDecision(key, "opening_jamb", False, "no_host_wall", upm=upm)
    margin = chosen.field.band_margin_m * upm
    by_id = {element.id: element for element in elements}
    status = "ok"
    outcome = unchanged
    for _attempt in range(4):
        _check_jamb_widths(openings, hosts, decisions, chosen, upm)
        bands = [band_for(by_id[key], decision, margin) for key, decision in decisions.items() if key in by_id]
        displace = DisplacementField(bands, direction_cluster_deg=chosen.field.direction_cluster_deg,
                                     min_pair_angle_deg=chosen.field.min_pair_angle_deg, max_corner_factor=chosen.field.max_corner_factor)
        if not displace.active and not head_changes:
            outcome = unchanged
            break
        outcome = _apply(displace, layers, openings, rooms, wall_pieces, wall_bodies, extra_polygons or [], hosts, decisions, upm,
                         head_changes=head_changes)
        outcome.field = displace
        pairs = zip([*rooms, *wall_bodies], [*outcome.rooms, *outcome.wall_bodies], strict=True)
        bad = [problem_area(before, after, 0.10 * upm) for before, after in pairs if not _polygon_ok(before, after)]
        bad += _blocked_openings(openings, outcome.openings, wall_pieces, outcome.wall_pieces, upm)
        if not bad:
            break
        guilty = set().union(*(bands_touching(polygon, displace.moved) for polygon in bad)) if bad else set()
        if not guilty and bad:
            guilty = {band.id for band in displace.moved}
        for key in guilty:
            if decisions[key].snapped:
                decisions[key].snapped, decisions[key].reason = False, "topology_rejected"
    else:
        status = "topology_fallback"
        outcome = unchanged
        for decision in decisions.values():
            if decision.snapped:
                decision.snapped, decision.reason = False, "topology_rejected"
    for evidence_element in evidence:  # a base rejected by the topology checks rejects its evidence clone too
        d_evidence = decisions.get(evidence_element.id)
        base_id = evidence_element.meta.get("base")
        if d_evidence is None or base_id is None:
            continue
        d_base = decisions.get(base_id)
        if d_base is not None and not d_base.snapped and d_evidence.snapped:
            d_evidence.snapped, d_evidence.reason = False, "topology_rejected"
    evidence_ids = {element.id for element in evidence}
    head_ids = {decision.id for decision in head_decisions}
    ordered = [decisions[element.id] for element in elements]
    ordered += [decisions[element.id] for element in evidence if element.id in decisions]
    ordered += list(head_decisions)
    ordered += [value for key, value in decisions.items() if key not in by_id and key not in evidence_ids and key not in head_ids]
    ordered += skipped
    outcome.decisions = ordered
    outcome.applied = any(item.snapped for item in ordered)
    outcome.report = build_report(ordered, mode="indoor", lines_info=lines_info, status=status, extra={"units_per_metre": upm})
    outcome.report_path = write_report(outcome.report, report_dir) if report_dir is not None else None
    _LOGGER.info("cad_snap indoor: %s", {name: (value["snapped"], value["elements"]) for name, value in outcome.report["summary"].items()})
    return outcome


def project_cloud_crs(project_dir: Path | str) -> str | None:
    """CRS key of the project's classified cloud as the DXF reads it (LAS export CRS of classified.ply), None if unknown."""
    ply = Path(project_dir) / "products" / "classified" / "classified.ply"
    if not ply.is_file():
        return None
    try:
        from samcloud.dxf.las_source import classified_ply_source

        return str(classified_ply_source(ply).target_crs)
    except Exception:  # noqa: BLE001 - unknown frame: only "cloud_file" is accepted then
        return None


def indoor_frame_ok(lines: Lines3D, project_dir: Path | str) -> tuple[bool, str]:
    """Indoor lines must be in the classified cloud's file frame: frame_kind "cloud_file" or the cloud's own CRS key."""
    kind = (lines.frame_kind or "").strip()
    if not kind:
        return False, "frame_kind missing in lines3d.json"
    if kind.lower() == "cloud_file":
        return True, "cloud_file"
    crs = project_cloud_crs(project_dir)
    if crs is not None and kind.lower() == crs.lower():
        return True, f"{kind} = project cloud CRS"
    return False, f"frame_kind {kind!r} does not match the project cloud frame (cloud_file{'' if crs is None else ' / ' + crs})"


def _opening_box(opening: Any, thickness: float) -> Polygon:
    from shapely.geometry import LineString

    axis = np.asarray((math.cos(float(opening.axis_angle)), math.sin(float(opening.axis_angle))))
    centre = np.asarray(opening.center, dtype=float)[:2]
    half = 0.5 * float(opening.width)
    return LineString([centre - axis * half, centre + axis * half]).buffer(0.5 * thickness, cap_style=2)


def _crossing_bodies(box: Polygon, axis_angle: float, pieces: list[dict[str, Any]] | None) -> float:
    """Area of the wall pieces running across an opening that lies inside its span (the IFC lintel is clipped by it)."""
    from shapely.geometry import LineString

    if not pieces:
        return 0.0
    axis = np.asarray((math.cos(axis_angle), math.sin(axis_angle)))
    total = 0.0
    for piece in pieces:
        a, b = np.asarray(piece["face"], float)[:, :2], np.asarray(piece["face_b"], float)[:, :2]
        direction = a[1] - a[0]
        length = float(np.linalg.norm(direction))
        if length <= 1e-9 or abs(float(direction @ axis)) / length > math.cos(math.radians(20.0)):
            continue  # pieces along the opening are its host, not a crossing wall
        body = Polygon([a[0], a[1], b[1], b[0]])
        if body.is_valid:
            total += body.intersection(box).area
    return total


def _blocked_openings(before: list[Any], after: list[Any], pieces_before: list[dict[str, Any]] | None, pieces_after: list[dict[str, Any]] | None, upm: float) -> list[Polygon]:
    """Opening spans into which a crossing wall piece grew: the IFC builder would clip or drop the opening's lintel."""
    bad = []
    for old, new in zip(before, after, strict=True):
        thickness = max(float(getattr(old, "wall_thickness", 0.0) or 0.0), 0.05 * upm)
        box_old, box_new = _opening_box(old, thickness), _opening_box(new, thickness)
        if _crossing_bodies(box_new, float(new.axis_angle), pieces_after) > _crossing_bodies(box_old, float(old.axis_angle), pieces_before) + 1e-4 * upm * upm:
            bad.append(box_old.buffer(0.02 * upm))
    return bad


def _face_gap(piece: dict[str, Any]) -> float:
    a, b = np.asarray(piece["face"], float)[:, :2], np.asarray(piece["face_b"], float)[:, :2]
    direction = a[1] - a[0]
    length = float(np.linalg.norm(direction))
    if length <= 1e-12:
        return 0.0
    normal = np.asarray((-direction[1], direction[0])) / length
    return abs(float((b.mean(axis=0) - a.mean(axis=0)) @ normal))


def _thickness_ratio(host: SnapElement | None, decision: SnapDecision | None) -> float:
    """New / old thickness of a host run whose snap moved only one face (1.0 otherwise)."""
    if host is None or decision is None or not decision.snapped or not decision.extra.get("moved_faces"):
        return 1.0
    low, high = host.faces
    old = abs(high - low)
    new = abs(high - (low + decision.shift)) if decision.extra["moved_faces"] == [0] else abs(high + decision.shift - low)
    return new / old if old > 0 else 1.0


def _check_jamb_widths(openings: list[Any], hosts: dict[int, tuple[str | None, str | None, SnapElement | None]], decisions: dict[str, SnapDecision], settings: CadSnapSettings, upm: float) -> None:
    """Reject jamb shifts that would make an opening narrower than ``min_width_m``."""
    minimum = settings.type("opening_jamb").min_width_m * upm
    for index, (left, right, host) in hosts.items():
        if host is None:
            continue
        width = float(openings[index].width) + _along(decisions[right]) - _along(decisions[left])
        if width < minimum:
            for key in (left, right):
                if decisions[key].snapped:
                    decisions[key].snapped, decisions[key].reason = False, "opening_too_narrow"


def _along(decision: SnapDecision) -> float:
    """Shift of a jamb along its host run direction (the jamb element normal is minus the run direction)."""
    return -decision.shift if decision.snapped else 0.0


def _apply(displace: DisplacementField, layers: dict[str, list[dict[str, Any]]], openings: list[Any], rooms: list[Polygon],
           wall_pieces: list[dict[str, Any]] | None, wall_bodies: list[Polygon], extra_polygons: list[Polygon],
           hosts: dict[int, tuple[str | None, str | None, SnapElement | None]], decisions: dict[str, SnapDecision], upm: float,
           *, head_changes: dict[int, float] | None = None) -> IndoorSnapOutcome:
    new_openings: list[Any] = []
    opening_moves: list[tuple[np.ndarray, np.ndarray, float, float, Any]] = []
    for index, opening in enumerate(openings):
        centre = np.asarray(opening.center, dtype=float)[:2]
        new_centre = displace.apply(centre[None, :])[0]
        width = float(opening.width)
        left, right, host = hosts.get(index, (None, None, None))
        if host is not None and left is not None and right is not None:
            d_left, d_right = _along(decisions[left]), _along(decisions[right])
            width = width + d_right - d_left
            new_centre = new_centre + host.direction * 0.5 * (d_left + d_right)
        changes: dict[str, Any] = {}
        if float(np.max(np.abs(new_centre - centre))) > 0.0:
            changes["center"] = (float(new_centre[0]), float(new_centre[1]))
        if width != float(opening.width):
            changes["width"] = width
        for key in ("leaf_hinge", "leaf_free"):
            value = getattr(opening, key, None)
            if value is not None:
                moved = displace.apply(np.asarray(value, float)[None, :2])[0]
                changes[key] = (float(moved[0]), float(moved[1]))
        ratio = _thickness_ratio(host, decisions.get(host.id) if host is not None else None)
        if abs(ratio - 1.0) > 1e-12 and getattr(opening, "wall_thickness", None):
            changes["wall_thickness"] = float(opening.wall_thickness) * ratio
        if head_changes and index in head_changes and "head_m" not in changes:
            changes["head_m"] = float(head_changes[index])
            changes["height_source"] = "lines3d_head"
        new_openings.append(replace(opening, **changes) if changes else opening)
        opening_moves.append((centre, new_centre, float(opening.width), width, opening, ratio))
    eps = 1e-6 * max(upm, 1.0)
    new_layers = {name: [_apply_entity(entity, displace, opening_moves, eps) for entity in entities] for name, entities in layers.items()}
    new_pieces = None
    if wall_pieces is not None:
        new_pieces = []
        for piece in wall_pieces:
            moved = dict(piece)
            for key in ("face", "face_b", "detected_centreline"):
                if moved.get(key) is not None:
                    moved[key] = displace.apply_list(moved[key])
            old_gap, new_gap = _face_gap(piece), _face_gap(moved)
            if old_gap > 0 and abs(new_gap - old_gap) > 1e-9 and piece.get("thickness") is not None:
                moved["thickness"] = float(piece["thickness"]) * new_gap / old_gap  # single-face snap: thickness follows
            new_pieces.append(moved)
    return IndoorSnapOutcome(
        True, new_layers, new_openings, [displace.apply_polygon(polygon) for polygon in rooms], new_pieces,
        [displace.apply_polygon(polygon) for polygon in wall_bodies], [displace.apply_polygon(polygon) for polygon in extra_polygons],
    )
