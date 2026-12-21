# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``occluded_edge``: where a wall face really is when the scan cannot see it (curtain, wardrobe, unknown points).

Indoor, for one wall the evidence for each of its two faces is collected in the wall's own frame (offset across the
axis, + = towards face_a):

* the faces of the neighbouring walls on the same line (same direction within 5 deg, at most 0.6 m apart sideways,
  at most 3 m away along the line): a straight facade continues;
* the glass plane of the windows in the band (class window at 0.8-2.0 m);
* the floor edge and the ceiling edge (where the floor / ceiling points stop) on the visible stretches;
* 3D lines parallel to the wall (within 5 deg) in the band: floor / ceiling edges, a curtain rail, window frames;
* what hides the wall: the share of unknown / furniture / loose points in the band.

The consensus per face is the weighted median of the evidence that agrees (within 4 cm); when it lies 3 cm or more
from the modelled face and at least two independent sources agree, a ready ``align_walls_to_line`` call is returned.

Outdoor, the hidden edge is the road / sidewalk under a vehicle: the ground surface kinds around the vehicle footprint and
the ready ``fill_pavement_under`` call (see :func:`samcloud.assistant.dossier.clusters.vehicle_holes`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.dossier.adapters import Adapter

NEIGHBOUR_ANGLE_DEG = 5.0
NEIGHBOUR_SIDE_M = 0.6
NEIGHBOUR_GAP_M = 3.0
AGREE_M = 0.04
MIN_FIX_M = 0.03
BAND_M = 0.8
# the floor edge on visible stretches is the direct measurement of a face; neighbours say "the facade is straight";
# ceiling edges and 3D lines at the ceiling also follow curtain boxes and rails, so they only support
WEIGHTS = {"floor_edge": 1.0, "neighbour_face": 0.6, "floor_line": 0.5, "glass": 0.4, "ceiling_edge": 0.4, "ceiling_line": 0.35}
HIDDEN_FACE_SUPPORT = ("floor_line", "glass", "floor_edge")  # a hidden face moves only with the facade + one of these


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def _vote(rows: list[dict[str, Any]], face: float) -> tuple[float, list[dict[str, Any]]]:
    """The face position most independent sources agree on: every evidence value is a candidate; its support is the sum
    of the weights of the distinct sources with a value within :data:`AGREE_M` (many 3D lines count as one source);
    ties go to the candidate nearer the modelled face.  Returns (median of the agreeing values, agreeing rows)."""
    best: tuple[float, float, float] | None = None
    for row in rows:
        candidate = float(row["offset_m"])
        support: dict[str, float] = {}
        for other in rows:
            if abs(float(other["offset_m"]) - candidate) <= AGREE_M:
                support[other["source"]] = max(support.get(other["source"], 0.0), WEIGHTS.get(other["source"], 0.5))
        score = sum(support.values())
        key = (score, -abs(candidate - face), candidate)
        if best is None or key[:2] > best[:2]:
            best = key
    assert best is not None
    candidate = best[2]
    agree = [row for row in rows if abs(float(row["offset_m"]) - candidate) <= AGREE_M]
    return float(np.median([float(row["offset_m"]) for row in agree])), agree


BIN_M = 0.25
HIDDEN_CLASSES = (0, 1, 17, 18, 19)
STRUCTURE_CLASSES = (2, 3, 4, 5, 6)  # indoor scalar classes wall, ceiling, floor, door, window
GAP_MIN_M = 0.04
SURFACE_REACH_M = 0.5


def _gap_edges(along: np.ndarray, across: np.ndarray, surface: np.ndarray, hidden: np.ndarray, half: float,
               length: float) -> tuple[list[float], list[float], int]:
    """Per 0.25 m stretch along the wall: the gap in the floor (ceiling) points across the wall = where the real wall
    body is.  Its upper end (towards face_a) and lower end (towards face_b) are face candidates; an end that reaches the
    border of the search band has no surface beyond it (outside, or nothing scanned) and gives no candidate.  A stretch
    is hidden (skipped) when unknown / furniture / loose points stand at the edge of the gap (a curtain or a cabinet:
    the floor then ends at the occluder, not at the wall).  Returns (face_a edges, face_b edges, hidden stretches)."""
    reach = half + SURFACE_REACH_M
    bins = max(1, int(math.ceil(length / BIN_M)))
    index = np.clip((along / max(length, 1e-9) * bins).astype(int), 0, bins - 1)
    edges_a: list[float] = []
    edges_b: list[float] = []
    hidden_bins = 0
    for k in range(bins):
        in_bin = index == k
        values = np.sort(across[in_bin & surface & (np.abs(across) <= reach)])
        if len(values) < 6:
            continue
        padded = np.concatenate([[-reach], values, [reach]])
        gaps = np.diff(padded)
        centres = (padded[:-1] + padded[1:]) / 2.0
        candidates = np.flatnonzero(gaps >= GAP_MIN_M)
        if not len(candidates):
            continue
        # the gap nearest the modelled wall band (largest overlap with it, then the nearest centre)
        overlap = np.minimum(padded[1:][candidates], half + 0.25) - np.maximum(padded[:-1][candidates], -half - 0.25)
        pick = candidates[int(np.lexsort((np.abs(centres[candidates]), -overlap))[0])]
        lo, hi = float(padded[pick]), float(padded[pick + 1])
        occluders = hidden & in_bin
        near = occluders & (((across >= hi - 0.03) & (across <= hi + 0.10)) | ((across <= lo + 0.03) & (across >= lo - 0.10)))
        if int(near.sum()) >= 25:
            hidden_bins += 1
            continue
        if hi < reach - 1e-6:
            edges_a.append(hi)
        if lo > -reach + 1e-6:
            edges_b.append(lo)
    return edges_a, edges_b, hidden_bins


def _room_sides(adapter: Adapter, centre: np.ndarray, n: np.ndarray, half: float) -> tuple[bool, bool]:
    """(room on the face_a side, room on the face_b side) from the plan's room outlines."""
    from shapely.geometry import Point

    try:
        from samcloud.assistant.review_tools_rooms import _room_polygon_m

        polygons = [p for p in (_room_polygon_m(adapter.model, room) for room in adapter.model.rooms) if p is not None]
    except Exception:  # noqa: BLE001 - no rooms: both sides count
        return True, True
    if not polygons:
        return True, True
    sides = []
    for sign in (1.0, -1.0):
        probe = Point(*(centre + n * sign * (half + 0.35)))
        sides.append(any(polygon.contains(probe) for polygon in polygons))
    return sides[0], sides[1]


def occluded_edge_indoor(adapter: Adapter, wall_id: str) -> dict[str, Any]:
    from samcloud.assistant.edits import _face_a_side, _wall_axis, find_element

    plan = adapter.model
    found = find_element(plan, str(wall_id))
    if found is None or found[0] != "wall":
        return {"id": wall_id, "found": False, "note": "occluded_edge needs a wall id"}
    wall = found[1]
    upm = float(plan.units_per_metre or 1.0)
    p0, _p1, u, length = _wall_axis(wall)
    p0, length = p0 / upm, length / upm
    n = np.asarray(_face_a_side(wall), dtype=float)
    half = float(wall.thickness_m) / 2.0
    storey = (adapter.storey() or (0.0, 2.6))[1]
    room_a, room_b = _room_sides(adapter, p0 + u * length / 2.0, n, half)
    evidence: dict[str, list[dict[str, Any]]] = {"a": [], "b": []}

    def add(side: str, source: str, offset: float, detail: str) -> None:
        evidence[side].append({"source": source, "offset_m": _r(offset), "detail": detail})

    def side_of(offset: float) -> str:
        """The face a measurement belongs to: an exterior wall's visible face is the room side; else the nearer face."""
        if room_a and not room_b:
            return "a" if offset >= -half - 0.05 else "b"
        if room_b and not room_a:
            return "b" if offset <= half + 0.05 else "a"
        return "a" if offset >= 0.0 else "b"

    # neighbouring walls on the same line
    for other in plan.walls:
        if other.id == wall.id or len(other.centreline) < 2:
            continue
        try:
            q0, q1, v, _l = _wall_axis(other)
        except Exception:  # noqa: BLE001 - degenerate wall
            continue
        if math.degrees(math.acos(min(1.0, abs(float(u @ v))))) > NEIGHBOUR_ANGLE_DEG:
            continue
        q0, q1 = q0 / upm, q1 / upm
        side_offset = float((((q0 + q1) / 2.0) - p0) @ n)
        if abs(side_offset) > NEIGHBOUR_SIDE_M:
            continue
        s0, s1 = sorted((float((q0 - p0) @ u), float((q1 - p0) @ u)))
        gap = max(s0 - length, -s1, 0.0)
        if gap > NEIGHBOUR_GAP_M or (s0 >= 0.0 and s1 <= length):
            continue  # too far along the line, or lying on the wall itself (a duplicate is the overlap check's job)
        other_half = float(other.thickness_m) / 2.0
        for side_name, value, own in (("a", side_offset + other_half, half), ("b", side_offset - other_half, -half)):
            if abs(value - own) > 0.01:  # a piece on exactly the same face line repeats the model, it is no evidence
                add(side_name, "neighbour_face", value, f"face of {other.id}")
    # points in the band
    corners = np.asarray([p0 + n * s + u * t for s in (-BAND_M, BAND_M) for t in (0.0, length)])
    xyz, codes = adapter.points(float(corners[:, 0].min()), float(corners[:, 0].max()),
                                float(corners[:, 1].min()), float(corners[:, 1].max()))
    occlusion: dict[str, Any] = {}
    if len(xyz):
        rel = xyz[:, :2] - p0
        along, across = rel @ u, rel @ n
        keep = (along >= 0.0) & (along <= length) & (np.abs(across) <= BAND_M)
        xyz, codes, across, along = xyz[keep], codes[keep], across[keep], along[keep]
        z = xyz[:, 2]
        floor = (codes == 4) & (z <= 0.15)
        ceiling = (codes == 3) & (z >= storey - 0.25)
        hidden_low = np.isin(codes, np.asarray(HIDDEN_CLASSES)) & (z >= 0.05) & (z <= storey - 0.3)
        hidden_high = np.isin(codes, np.asarray(HIDDEN_CLASSES)) & (z >= storey - 0.6)
        for source, surface, hidden in (("floor_edge", floor, hidden_low), ("ceiling_edge", ceiling, hidden_high)):
            edges_a, edges_b, hidden_bins = _gap_edges(along, across, surface, hidden, half, length)
            for side_name, edges in (("a", edges_a), ("b", edges_b)):
                if len(edges) >= 2:
                    add(side_name, source, float(np.median(edges)),
                        f"the {source.split('_')[0]} stops here on {len(edges)} visible stretches of 0.25 m"
                        + (f" ({hidden_bins} hidden ones ignored)" if hidden_bins else ""))
        glass = (codes == 6) & (z >= 0.8) & (z <= 2.0) & (np.abs(across) <= half + 0.3)
        if glass.sum() >= 30 and room_a != room_b:  # glass is evidence for an exterior wall only (screens are no windows)
            plane = float(np.median(across[glass]))
            add(side_of(plane), "glass", plane, "median of the window (glass) points")
        band = (np.abs(across) <= half + 0.25) & (z >= 0.3) & (z <= storey - 0.3)
        if band.any():
            hidden = np.isin(codes[band], np.asarray(HIDDEN_CLASSES))
            occlusion = {"hidden_share": _r(float(hidden.mean()), 2),
                         "classes": {adapter.class_name(int(c)): int(k) for c, k in zip(*np.unique(codes[band], return_counts=True))}}
    # 3D lines parallel to the wall at the floor / ceiling
    lines = adapter.lines()
    if lines:
        ends = np.asarray(lines["endpoints"], float)
        vec = ends[:, 1] - ends[:, 0]
        length3 = np.linalg.norm(vec, axis=1)
        flat = np.abs(vec[:, 2]) < 0.2 * np.maximum(length3, 1e-9)
        d2 = vec[:, :2] / np.maximum(np.linalg.norm(vec[:, :2], axis=1, keepdims=True), 1e-9)
        parallel = np.abs(d2 @ u) >= math.cos(math.radians(NEIGHBOUR_ANGLE_DEG))
        mids = ends.mean(axis=1)
        rel = mids[:, :2] - p0
        along, across = rel @ u, rel @ n
        structural = (mids[:, 2] <= 0.2) | (mids[:, 2] >= storey - 0.25)  # floor / ceiling edges, a curtain rail
        classes = np.stack([np.asarray(lines["class_a"]), np.asarray(lines["class_b"])], axis=1)
        known = (classes >= 0).any(axis=1)
        building = np.isin(classes, np.asarray(STRUCTURE_CLASSES)).any(axis=1)
        structural &= building | ~known  # a line beside furniture only (a shelf top) is no wall evidence
        ok = flat & parallel & structural & (length3 >= 0.3) & (np.abs(across) <= BAND_M) & (along >= -0.3) & (along <= length + 0.3)
        for i in np.flatnonzero(ok)[np.argsort(-length3[ok])][:24]:
            where = "floor" if float(mids[i, 2]) <= 0.2 else "ceiling"
            add(side_of(float(across[i])), f"{where}_line", float(across[i]), f"3D line at the {where}, {length3[i]:.2f} m")
    faces = {"a": half, "b": -half}
    result: dict[str, Any] = {"id": wall.id, "thickness_m": _r(wall.thickness_m), "length_m": _r(length),
                              "frame": "offsets across the wall axis in metres, + = towards face_a",
                              "room_side": {"a": room_a, "b": room_b}, "faces": {}}
    if occlusion:
        result["occlusion"] = occlusion
    fixes = []
    for side_name in ("a", "b"):
        rows = evidence[side_name]
        face = faces[side_name]
        entry: dict[str, Any] = {"model_face_m": _r(face), "evidence": rows[:12]}
        if rows:
            floor_rows = [row for row in rows if row["source"] == "floor_edge"]
            if floor_rows and abs(float(floor_rows[0]["offset_m"]) - face) < MIN_FIX_M:
                centre, agree = face, floor_rows  # the visible floor edge confirms the modelled face
                entry["confirmed"] = "the floor stops at the modelled face on the visible stretches"
            elif floor_rows:  # the visible floor edge decides; another source must agree with it
                anchor = float(floor_rows[0]["offset_m"])
                centre, agree = _vote([row for row in rows if abs(float(row["offset_m"]) - anchor) <= AGREE_M], face)
            else:  # hidden face: the straight facade (a neighbour) plus one more source
                centre, agree = _vote(rows, face)
                found_sources = {row["source"] for row in agree}
                if "neighbour_face" not in found_sources or not found_sources & set(HIDDEN_FACE_SUPPORT):
                    agree = agree[:1]  # not enough for a fix
            sources = {row["source"] for row in agree}
            entry["consensus_m"] = _r(centre)
            entry["agreeing_sources"] = sorted(sources)
            entry["shift_m"] = _r(centre - face)
            if len(sources) >= 2 and abs(centre - face) >= MIN_FIX_M and abs(centre - face) <= 1.0:
                line = [[_r(float((p0 + n * centre)[0])), _r(float((p0 + n * centre)[1]))],
                        [_r(float((p0 + n * centre + u * length)[0])), _r(float((p0 + n * centre + u * length)[1]))]]
                fixes.append({"tool": "align_walls_to_line", "target": wall.id, "line": line, "face": side_name,
                              "note": f"face_{side_name} {centre - face:+.2f} m onto {', '.join(sorted(sources))}"})
        result["faces"][side_name] = entry
    if fixes:
        result["suggested_fix"] = fixes
    else:
        result["note"] = "the evidence does not agree on another face position (or the face already fits)"
    return result


def occluded_edge_outdoor(adapter: Adapter, point_local: tuple[float, float]) -> dict[str, Any]:
    from samcloud.assistant.dossier.clusters import vehicle_holes

    rows = vehicle_holes(adapter)
    from shapely.geometry import Point, Polygon

    target = Point(*point_local)
    best = None
    for row in rows:
        polygon = Polygon(row["_ring_local"])
        distance = polygon.distance(target)
        if distance <= 3.0 and (best is None or distance < best[0]):
            best = (distance, row)
    if best is None:
        return {"point": adapter.out_xy(point_local), "found": False,
                "note": "no vehicle with a hole in the ground surface near this point"}
    row = {key: value for key, value in best[1].items() if not key.startswith("_")}
    return {"point": adapter.out_xy(point_local), "found": True, "vehicle": row}


__all__ = ["occluded_edge_indoor", "occluded_edge_outdoor"]
