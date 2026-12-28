# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor quality checks that compare the model with the classified point cloud and with itself (Pruefsumme v2).

* ``indoor.facade_alignment``  exterior wall pieces on one facade line: no unexplained offset, no skewed connector
* ``indoor.wall_face_fit``     modelled wall faces lie on the measured wall faces (wall-class points)
* ``indoor.cloud_coverage``    measured wall points and loose furniture points without a modelled element
* ``indoor.missing_furniture`` furniture instances of the cloud (desk, chair, washing machine ...) without an element
* ``indoor.shape_fidelity``    round objects round, slanted objects slanted, no raster staircases in outlines

All read-only.  The cloud is :class:`samcloud.assistant.pointcloud.ProjectCloud` (cached per project / plan frame) in
plan metres with floor-relative heights; a project without a classified cloud skips the cloud checks (the model-only
parts of facade_alignment and shape_fidelity still run).  Every finding names element ids (plan ids, or
``cluster-<n>`` / ``instance-<id>`` for unmodelled point clusters) and lists them in ``metrics["findings"]`` with the
numbers an object dossier needs.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, cross2, finite_points, id_list, polygon_of, result
from samcloud.assistant.quality.model import Check

# point classes of the indoor cloud (SAM3 indoor, config/classes.json order)
WALL_CLASS, DOOR_CLASS, WINDOW_CLASS = 2, 5, 6
FURNITURE_CLASSES = (17, 18, 19)
STRUCTURE_CLASSES = (WALL_CLASS, DOOR_CLASS, WINDOW_CLASS)

# facade alignment
FACADE_ANGLE_DEG = 3.0  # pieces this parallel belong to one facade line
FACADE_MIN_OFFSET_M, FACADE_MAX_OFFSET_M = 0.05, 0.45  # an inner-face offset in this range must be measured
FACADE_GAP_M = 2.5  # along-axis gap between two pieces of one facade
FACADE_BAND_M = 0.04  # support band around a face line
CONNECTOR_MIN_DEG, CONNECTOR_MAX_DEG, CONNECTOR_MAX_M = 2.0, 30.0, 3.0
# wall face fit
FACE_BAND_LOW_M = 0.9  # wall points above furniture ...
FACE_BAND_TOP_M = 0.25  # ... and below the ceiling
FACE_SEARCH_M = 0.35
FACE_FIT_TOL_M = 0.035  # a face is supported by the points within this distance
FACE_SUPPORTED = 0.30  # share of 0.1 m stations with points on the face
PEAK_SUPPORTED = 0.40
FACE_MISFIT_M = 0.07
STATION_M = 0.10
WALL_TURN_DEG = 3.0  # a wall whose points run at a larger angle has the wrong direction
WALL_TURN_MIN_M = 0.8
# coverage / missing furniture
CELL_M = 0.10
MIN_CELL_POINTS = 3
MIN_CLUSTER_M2 = 0.12
MIN_INSTANCE_POINTS = 400
MIN_INSTANCE_AREA_M2 = 0.06
EXPLAINED_SHARE = 0.30
# instance labels that are no furniture element of a plan (decoration, textiles, clutter, room parts)
IGNORED_INSTANCE_WORDS = (
    "pillow", "cushion", "blanket", "duvet", "towel", "curtain", "blind", "rug", "carpet", "mat", "plant", "flower",
    "picture", "painting", "poster", "frame", "clock", "mirror", "lamp", "light", "chandelier", "book", "bag", "box",
    "basket", "bottle", "cup", "vase", "toy", "clothes", "jacket", "shoe", "cable", "socket", "switch", "radiator",
    "door", "window", "wall", "floor", "ceiling", "mattress", "remote", "keyboard", "mouse", "speaker", "decoration",
    "kissen", "decke", "teppich", "vorhang", "pflanze", "bild", "lampe", "uhr", "spiegel",
)
# shape fidelity
STAIR_STEP_M = 0.25
ROUND_RMS = 0.08  # circle fit residual / radius below this: the object is round
ROUND_RADIUS_M = (0.15, 1.3)
SLANT_DEG = 12.0


# ------------------------------------------------------------------------------------------------------- the cloud

def cloud_of(ctx: Any) -> Any:
    """The project's classified cloud; raises Skip without one."""
    cloud = getattr(ctx, "cloud", None)
    if cloud is None:
        raise Skip("no classified point cloud for this level")
    return cloud


class _Subset:
    """Points sorted by x (box queries slice instead of scanning)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, h: np.ndarray, cls: np.ndarray, instance: np.ndarray) -> None:
        order = np.argsort(x, kind="stable")
        self.x, self.y, self.h, self.cls, self.instance = x[order], y[order], h[order], cls[order], instance[order]

    def __len__(self) -> int:
        return int(len(self.x))

    def box(self, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
        lo = int(np.searchsorted(self.x, x0, side="left"))
        hi = int(np.searchsorted(self.x, x1, side="right"))
        index = np.arange(lo, hi)
        keep = (self.y[lo:hi] >= y0) & (self.y[lo:hi] <= y1)
        return index[keep]


class _Points:
    """Plan-metre arrays of the cloud (x, y, floor-relative h, class, instance)."""

    def __init__(self, cloud: Any) -> None:
        upm = float(getattr(cloud, "units_per_metre", 1.0) or 1.0)
        xyz = np.asarray(cloud.xyz, dtype=float)
        self.x = np.asarray(getattr(cloud, "_xm", None)) if getattr(cloud, "_xm", None) is not None else xyz[:, 0] / upm
        self.y = np.asarray(getattr(cloud, "_ym", None)) if getattr(cloud, "_ym", None) is not None else xyz[:, 1] / upm
        self.h = (np.asarray(getattr(cloud, "_hm", None)) if getattr(cloud, "_hm", None) is not None
                  else (xyz[:, 2] - float(cloud.floor_z)) / upm)
        self.cls = np.asarray(cloud.cls)
        self.instance = np.asarray(cloud.instance)
        self.cloud = cloud

    def subset(self, mask: np.ndarray) -> _Subset:
        return _Subset(self.x[mask], self.y[mask], self.h[mask], self.cls[mask], self.instance[mask])


def _points(ctx: Any) -> _Points:
    cloud = cloud_of(ctx)
    cached = ctx.__dict__.get("_quality_points")
    if cached is None or cached.cloud is not cloud:
        cached = _Points(cloud)
        ctx.__dict__["_quality_points"] = cached
        for key in ("_quality_wall_points", "_quality_structure_points"):
            ctx.__dict__.pop(key, None)
    return cached


def _storey_m(ctx: Any) -> float:
    return float(ctx.storey_height_m or 2.5)


def _wall_points(ctx: Any) -> _Subset:
    """Wall-class points in the band above furniture and below the ceiling, without the points inside modelled
    furniture (built-in fronts, wardrobes classed as wall), cached on the context."""
    points = _points(ctx)
    cached = ctx.__dict__.get("_quality_wall_points")
    if cached is None:
        top = _storey_m(ctx) - FACE_BAND_TOP_M
        mask = (points.cls == WALL_CLASS) & (points.h >= FACE_BAND_LOW_M) & (points.h <= top)
        furniture = furniture_union_m(ctx, 0.03)
        if furniture is not None and np.any(mask):
            index = np.flatnonzero(mask)
            mask[index[_mask_of(furniture, points.x[index], points.y[index])]] = False
        cached = points.subset(mask)
        ctx.__dict__["_quality_wall_points"] = cached
    return cached


def _structure_points(ctx: Any) -> _Subset:
    """Wall / window / door points between 0.3 m and the ceiling (facade evidence: glass counts as the facade)."""
    points = _points(ctx)
    cached = ctx.__dict__.get("_quality_structure_points")
    if cached is None:
        top = _storey_m(ctx) - FACE_BAND_TOP_M
        cached = points.subset(np.isin(points.cls, STRUCTURE_CLASSES) & (points.h >= 0.3) & (points.h <= top))
        ctx.__dict__["_quality_structure_points"] = cached
    return cached


def _frame(wall: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(origin, axis, left normal, length) of a wall in plan units."""
    a, b = np.asarray(wall.a, float), np.asarray(wall.b, float)
    length = float(np.linalg.norm(b - a))
    axis = (b - a) / length if length > 0 else np.array([1.0, 0.0])
    return a, axis, np.array([-axis[1], axis[0]]), length


def _local(subset: _Subset, index: np.ndarray, origin_m: np.ndarray, axis: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(along, across) in metres of the points ``index`` relative to a frame whose origin is given in metres."""
    dx = subset.x[index] - origin_m[0]
    dy = subset.y[index] - origin_m[1]
    return dx * axis[0] + dy * axis[1], dx * normal[0] + dy * normal[1]


def _frame_box(origin_m: np.ndarray, axis: np.ndarray, normal: np.ndarray, s0: float, s1: float, d0: float, d1: float) -> tuple[float, float, float, float]:
    corners = np.asarray([origin_m + axis * s + normal * d for s in (s0, s1) for d in (d0, d1)])
    return float(corners[:, 0].min()), float(corners[:, 0].max()), float(corners[:, 1].min()), float(corners[:, 1].max())


def station_support(along: np.ndarray, across: np.ndarray, start_m: float, end_m: float, line_m: float,
                    tolerance_m: float = FACE_FIT_TOL_M, min_points: int = 2, step_m: float = 0.1) -> float:
    """Share of the ``step_m`` stations in [start, end] with at least ``min_points`` points within ``tolerance_m`` of the
    line at offset ``line_m`` (0 when the span is shorter than one station)."""
    if end_m - start_m < step_m:
        return 0.0
    edges = np.arange(start_m, end_m + 1e-9, step_m)
    if len(edges) < 2:
        return 0.0
    near = (np.abs(across - line_m) <= tolerance_m) & (along >= edges[0]) & (along < edges[-1])
    if not np.any(near):
        return 0.0
    counts, _ = np.histogram(along[near], bins=edges)
    return float(np.mean(counts >= min_points))


# ---------------------------------------------------------------------------------------------------- facade walls

def facade_walls(ctx: Any) -> dict[str, tuple[np.ndarray, float]]:
    """{wall id: (inward unit normal, half thickness in plan units)} of the walls with rooms on one side only (probes
    0.35 m beyond each face at 1/4, 1/2 and 3/4 of the length)."""
    cached = ctx.__dict__.get("_quality_facades")
    if cached is not None:
        return cached
    found: dict[str, tuple[np.ndarray, float]] = {}
    if ctx.rooms:
        for wall in ctx.walls:
            origin, axis, normal, length = _frame(wall)
            if length <= ctx.m(0.3):
                continue
            reach = wall.thickness / 2.0 + ctx.m(0.35)
            sides = [sum(1 for f in (0.25, 0.5, 0.75) if ctx.room_at(origin + axis * length * f + sign * normal * reach) is not None)
                     for sign in (1.0, -1.0)]
            if sides[0] >= 2 and sides[1] == 0:
                found[wall.id] = (normal, wall.thickness / 2.0)
            elif sides[1] >= 2 and sides[0] == 0:
                found[wall.id] = (-normal, wall.thickness / 2.0)
    ctx.__dict__["_quality_facades"] = found
    return found


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Unsigned angle between two lines (0..90 degrees)."""
    value = abs(math.degrees(math.atan2(cross2(u, v), float(u @ v)))) % 180.0
    return min(value, 180.0 - value)


def check_facade_alignment(ctx: Any) -> Check:
    facades = facade_walls(ctx)
    if len(facades) < 2:
        raise Skip("fewer than two facade walls")
    walls = [ctx.wall_by_id[wall_id] for wall_id in facades]
    upm = ctx.upm
    parent = {wall.id: wall.id for wall in walls}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    info: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = {}
    for wall in walls:
        origin, axis, _normal, length = _frame(wall)
        inward, half = facades[wall.id]
        info[wall.id] = (origin, axis, inward, length, (wall.a + wall.b) / 2.0 + inward * half)
    # groups: parallel pieces of one facade (same inward side, small lateral offset, short along-axis gap)
    for i, first in enumerate(walls):
        o1, u1, n1, l1, f1 = info[first.id]
        for second in walls[i + 1:]:
            _o2, u2, n2, _l2, f2 = info[second.id]
            if float(n1 @ n2) < 0.9 or _angle_deg(u1, u2) > FACADE_ANGLE_DEG:
                continue
            if abs(float((f2 - f1) @ n1)) / upm > FACADE_MAX_OFFSET_M + 0.05:
                continue
            s = sorted((float((second.a - o1) @ u1), float((second.b - o1) @ u1)))
            if max(s[0] - l1, -s[1], 0.0) / upm <= FACADE_GAP_M:
                parent[find(first.id)] = find(second.id)
    groups: dict[str, list[Any]] = {}
    for wall in walls:
        groups.setdefault(find(wall.id), []).append(wall)

    cloud_ok = getattr(ctx, "cloud", None) is not None
    structure = _structure_points(ctx) if cloud_ok else None
    findings: list[dict[str, Any]] = []
    flagged_length = 0.0
    total_length = sum(info[w.id][3] for w in walls) / upm
    for members in groups.values():
        if len(members) < 2:
            continue
        lengths = np.array([info[w.id][3] for w in members]) / upm
        longest = members[int(np.argmax(lengths))]
        ref_axis = info[longest.id][1]
        axes = np.array([info[w.id][1] * (1.0 if float(info[w.id][1] @ ref_axis) >= 0 else -1.0) for w in members])
        axis = (axes * lengths[:, None]).sum(axis=0)
        axis = axis / float(np.linalg.norm(axis))
        normal = np.array([-axis[1], axis[0]])
        if float(normal @ info[longest.id][2]) < 0:
            normal = -normal
        origin_m = info[longest.id][4] / upm
        offsets = np.array([float((info[w.id][4] / upm - origin_m) @ normal) for w in members])
        order = np.argsort(offsets)
        cumulative = np.cumsum(lengths[order])
        reference = float(offsets[order][int(np.searchsorted(cumulative, cumulative[-1] / 2.0))])
        deviation = offsets - reference
        spans = {k: sorted((float((members[k].a / upm - origin_m) @ axis), float((members[k].b / upm - origin_m) @ axis)))
                 for k in range(len(members))}
        candidates = [k for k in range(len(members)) if FACADE_MIN_OFFSET_M <= abs(deviation[k]) <= FACADE_MAX_OFFSET_M]
        runs: list[list[int]] = []  # candidates with the same offset (+-3 cm) next to each other
        for k in sorted(candidates, key=lambda k: spans[k][0]):
            if runs and abs(deviation[runs[-1][-1]] - deviation[k]) <= 0.03 and spans[k][0] - spans[runs[-1][-1]][1] <= 0.3:
                runs[-1].append(k)
            else:
                runs.append([k])
        others_all = [w.id for w in members]
        for run in runs:
            start, end = min(spans[k][0] for k in run), max(spans[k][1] for k in run)
            offset = float(np.mean([offsets[k] for k in run]))
            ids = [members[k].id for k in run]
            evidence = None
            if structure is not None:
                low, high = min(reference, offset) - 0.1, max(reference, offset) + 0.1
                index = structure.box(*_frame_box(origin_m, axis, normal, start, end, low, high))
                along, across = _local(structure, index, origin_m, axis, normal)
                cov_run = station_support(along, across, start + 0.1, end - 0.1, offset, FACADE_BAND_M, 3)
                cov_ref = station_support(along, across, start + 0.1, end - 0.1, reference, FACADE_BAND_M, 3)
                evidence = (cov_run, cov_ref)
                if cov_run >= 0.5 and cov_run >= cov_ref:
                    continue  # a measured jog of the facade
            length = end - start
            flagged_length += length * (1.0 if evidence is not None else 0.5)
            text = (f"{'+'.join(ids)} inner face {abs(offset - reference):.2f} m {'inside' if offset > reference else 'outside'} "
                    f"the facade line of {id_list([i for i in others_all if i not in ids], 4)}")
            text += (f" (points on its face {evidence[0] * 100:.0f} %, on the facade line {evidence[1] * 100:.0f} %)" if evidence is not None
                     else " (no point cloud to confirm the offset)")
            findings.append({"ids": ids, "kind": "offset", "offset_m": round(offset - reference, 3), "length_m": round(length, 2),
                             "support_face": None if evidence is None else round(evidence[0], 2),
                             "support_line": None if evidence is None else round(evidence[1], 2), "text": text})
    # skewed connectors: a short facade piece between two parallel facade pieces it is not parallel to
    for wall in walls:
        u, length = info[wall.id][1], info[wall.id][3] / upm
        if length > CONNECTOR_MAX_M:
            continue
        neighbours = [other for other in walls if other.id != wall.id and wall.body.distance(other.body) <= ctx.m(0.15)]
        done = False
        for i, first in enumerate(neighbours):
            for second in neighbours[i + 1:]:
                if done or _angle_deg(info[first.id][1], info[second.id][1]) > FACADE_ANGLE_DEG:
                    continue
                skew = _angle_deg(u, info[first.id][1])
                if not CONNECTOR_MIN_DEG <= skew <= CONNECTOR_MAX_DEG:
                    continue
                done = True
                flagged_length += length
                findings.append({"ids": [wall.id], "kind": "connector", "skew_deg": round(skew, 1), "length_m": round(length, 2),
                                 "between": [first.id, second.id],
                                 "text": f"{wall.id} is a skewed connector ({skew:.1f} deg) between the parallel walls {first.id} and "
                                         f"{second.id}: put the three on one facade line"})
    ids = [element for finding in findings for element in finding["ids"]]
    score = max(0.0, 1.0 - 4.0 * flagged_length / max(total_length, 1e-9))
    details = ("all facade pieces lie on their facade line" if not findings else
               "; ".join(f["text"] for f in findings[:5]) + " -- align them on the measured facade line (window/glass plane, floor edge)")
    return result("indoor.facade_alignment", score, not findings, details, ids,
                  metrics={"facade_walls": len(walls), "facade_m": round(total_length, 1), "flagged_m": round(flagged_length, 2),
                           "cloud": cloud_ok, "findings": findings[:20]})


# -------------------------------------------------------------------------------------------------- wall face fit

def _peaks(across: np.ndarray, low: float, high: float, step: float = 0.01) -> list[float]:
    """Positions of the strongest local maxima of the (smoothed) across histogram."""
    edges = np.arange(low, high + step, step)
    if len(across) == 0 or len(edges) < 3:
        return []
    counts, _ = np.histogram(across, bins=edges)
    smooth = np.convolve(counts, np.ones(3) / 3.0, mode="same")
    centres = (edges[:-1] + edges[1:]) / 2.0
    rows = [(float(smooth[i]), float(centres[i])) for i in range(len(smooth))
            if smooth[i] > 0 and (i == 0 or smooth[i] >= smooth[i - 1]) and (i == len(smooth) - 1 or smooth[i] > smooth[i + 1])]
    rows.sort(key=lambda row: -row[0])
    return [position for _value, position in rows[:6]]


def _slanted_line(along: np.ndarray, across: np.ndarray, length_m: float, face: float) -> tuple[float, float, float] | None:
    """(turn against the face in degrees, distance at the middle, share of the length) of the straight line the points beside
    ``face`` follow when it is no parallel of the face; None when they follow none."""
    stations, middles = np.floor(along / STATION_M).astype(np.int64), []
    for station in np.unique(stations):
        values = across[stations == station] - face
        peaks = _peaks(values, -FACE_SEARCH_M, FACE_SEARCH_M, 0.02)
        if peaks and len(values) >= 3:
            middles.append(((station + 0.5) * STATION_M, peaks[0]))
    if len(middles) < 5:
        return None
    points = np.asarray(middles)
    rises = np.subtract.outer(points[:, 1], points[:, 1])[np.triu_indices(len(points), 1)]
    runs = np.subtract.outer(points[:, 0], points[:, 0])[np.triu_indices(len(points), 1)]
    slope = float(np.median(rises / runs))
    offset = float(np.median(points[:, 1] - slope * points[:, 0]))
    fits = np.abs(points[:, 1] - slope * points[:, 0] - offset) <= 0.03
    share = float(fits.sum()) * STATION_M / max(length_m - 0.2, STATION_M)
    turn = float(np.degrees(np.arctan(slope)))
    if abs(turn) < WALL_TURN_DEG or share < PEAK_SUPPORTED or fits.mean() < 0.7:
        return None
    return turn, slope * length_m / 2.0 + offset, min(share, 1.0)


def check_wall_face_fit(ctx: Any) -> Check:
    cloud_of(ctx)
    if not ctx.walls:
        raise Skip("the plan has no walls")
    subset = _wall_points(ctx)
    facades = facade_walls(ctx)
    upm = ctx.upm
    findings: list[dict[str, Any]] = []
    evaluated = 0
    for wall in ctx.walls:
        origin, axis, normal, length = _frame(wall)
        origin_m, length_m, half = origin / upm, length / upm, wall.thickness / 2.0 / upm
        if length_m < 0.6:
            continue
        reach = half + FACE_SEARCH_M
        index = subset.box(*_frame_box(origin_m, axis, normal, 0.0, length_m, -reach, reach))
        if len(index) < 30:
            continue
        along, across = _local(subset, index, origin_m, axis, normal)
        keep = (along >= 0.1) & (along <= length_m - 0.1) & (np.abs(across) <= reach)
        along, across = along[keep], across[keep]
        if len(along) < 30:
            continue
        evaluated += 1
        start, end = 0.1, length_m - 0.1
        if wall.id in facades:  # from inside only the room-side face can be seen
            faces = [(half if float(facades[wall.id][0] @ normal) > 0 else -half, None)]
        else:
            faces = [(half, -half), (-half, half)]
        peaks = _peaks(across, -reach, reach)
        for face, other in faces:
            if station_support(along, across, start, end, face) >= FACE_SUPPORTED:
                continue
            best = None
            for peak in peaks:
                distance = abs(peak - face)
                if not FACE_MISFIT_M <= distance <= FACE_SEARCH_M:
                    continue
                if other is not None and distance >= abs(peak - other) - 0.02:
                    continue  # the points belong to the other face (this face is just not visible)
                support = station_support(along, across, start, end, peak)
                if support >= PEAK_SUPPORTED and (best is None or support > best[1]):
                    best = (peak, support)
            if best is None:
                slanted = _slanted_line(along, across, length_m, face) if length_m >= WALL_TURN_MIN_M and (other is None or (face > 0) == (float(np.median(across)) > 0)) else None
                if slanted is not None:
                    findings.append({"ids": [wall.id], "face_offset_m": round(face, 3), "turn_deg": round(slanted[0], 1), "shift_m": round(abs(slanted[1]), 3),
                                     "support": round(slanted[2], 2),
                                     "text": f"{wall.id}: the wall points beside its face run at {abs(slanted[0]):.0f} deg to it "
                                             f"({slanted[2] * 100:.0f} % of its length): turn the wall into their direction"})
                continue
            shift = best[0] - face
            into_wall = (shift < 0) == (face > 0)
            findings.append({"ids": [wall.id], "face_offset_m": round(face, 3), "measured_offset_m": round(best[0], 3),
                             "shift_m": round(abs(shift), 3), "support": round(best[1], 2), "into_wall": bool(into_wall),
                             "text": f"{wall.id}: its {'room-side ' if other is None else ''}face lies {abs(shift):.2f} m "
                                     f"{'in front of' if into_wall else 'behind'} the measured wall face "
                                     f"({best[1] * 100:.0f} % of its length has wall points there)"})
    if evaluated == 0:
        raise Skip("no wall with enough wall points")
    ids = sorted({f["ids"][0] for f in findings})
    score = max(0.0, 1.0 - 2.0 * len(ids) / evaluated)
    details = ("every wall face lies on the measured wall points" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- move the wall (not the furniture) onto the measured face")
    return result("indoor.wall_face_fit", score, not findings, details, ids,
                  metrics={"walls": evaluated, "bad": len(ids), "findings": findings[:20]})


# ------------------------------------------------------------------------------------------- coverage / missing

def _cells(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.column_stack((np.floor(x / CELL_M), np.floor(y / CELL_M))).astype(np.int64)


def _components(cells: np.ndarray) -> list[np.ndarray]:
    """8-connected components of unique integer cells."""
    if len(cells) == 0:
        return []
    from scipy import ndimage

    lo = cells.min(axis=0)
    shape = tuple(int(v) for v in (cells.max(axis=0) - lo + 1))
    if shape[0] * shape[1] > 25_000_000:
        return [cells]
    grid = np.zeros(shape, dtype=bool)
    grid[cells[:, 0] - lo[0], cells[:, 1] - lo[1]] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
    values = labels[cells[:, 0] - lo[0], cells[:, 1] - lo[1]]
    return [cells[values == k] for k in range(1, count + 1)]


def _mask_of(geometry: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    import shapely

    if geometry is None or geometry.is_empty or len(x) == 0:
        return np.zeros(len(x), dtype=bool)
    shapely.prepare(geometry)
    return shapely.contains_xy(geometry, x, y)


def _metres(ctx: Any, geometry: Any) -> Any:
    from shapely import affinity

    if geometry is None or ctx.upm == 1.0:
        return geometry
    return affinity.scale(geometry, xfact=1.0 / ctx.upm, yfact=1.0 / ctx.upm, origin=(0.0, 0.0))


def _union(parts: list[Any]) -> Any:
    from shapely.ops import unary_union

    parts = [part for part in parts if part is not None and not part.is_empty]
    return unary_union(parts) if parts else None


def furniture_union_m(ctx: Any, grow_m: float) -> Any:
    shapes = []
    for item in ctx.plan.furniture:
        polygon = polygon_of(item.footprint)
        if polygon is not None:
            shapes.append(_metres(ctx, polygon).buffer(grow_m))
    for item in ctx.plan.ceiling_objects or []:
        if isinstance(item, dict) and item.get("footprint"):
            polygon = polygon_of(item["footprint"])
            if polygon is not None:
                shapes.append(_metres(ctx, polygon).buffer(grow_m))
    return _union(shapes)


def _openings_union_m(ctx: Any, grow_m: float) -> Any:
    from samcloud.assistant.quality.indoor import _opening_span

    shapes = []
    for opening in ctx.plan.openings:
        span = _opening_span(ctx, opening, 0.0)
        if span is not None:
            shapes.append(_metres(ctx, span).buffer(grow_m))
    return _union(shapes)


def _rooms_m(ctx: Any, grow_m: float) -> Any:
    union = ctx.room_union
    return None if union is None else _metres(ctx, union).buffer(grow_m)


def check_cloud_coverage(ctx: Any) -> Check:
    """Measured wall points and furniture points that belong to no instance, which no modelled element explains:
    clusters of occupied 10 cm cells inside the rooms.  Door / window points are left out (open leaves and sashes
    stand in the room)."""
    points = _points(ctx)
    rooms = _rooms_m(ctx, 0.15)
    if rooms is None:
        raise Skip("the plan has no usable rooms")
    top = _storey_m(ctx) - 0.2
    walls = _metres(ctx, ctx.wall_union)
    furniture = furniture_union_m(ctx, 0.08)
    openings = _openings_union_m(ctx, 0.15)
    groups = {
        "wall": (points.cls == WALL_CLASS) & (points.h >= 0.5) & (points.h <= top),
        "furniture": np.isin(points.cls, FURNITURE_CLASSES) & (points.instance <= 0) & (points.h >= 0.1) & (points.h <= top),
    }
    explain = {
        "wall": _union([None if walls is None else walls.buffer(0.08), furniture, openings]),
        "furniture": _union([furniture, None if walls is None else walls.buffer(0.05)]),
    }
    clusters: list[dict[str, Any]] = []
    occupied_total = 0
    for name, mask in groups.items():
        if not np.any(mask):
            continue
        cells, counts = np.unique(_cells(points.x[mask], points.y[mask]), axis=0, return_counts=True)
        cells = cells[counts >= MIN_CELL_POINTS]
        if len(cells) == 0:
            continue
        cx, cy = (cells[:, 0] + 0.5) * CELL_M, (cells[:, 1] + 0.5) * CELL_M
        inside = _mask_of(rooms, cx, cy)
        cells, cx, cy = cells[inside], cx[inside], cy[inside]
        occupied_total += len(cells)
        free = cells[~_mask_of(explain[name], cx, cy)]
        for component in _components(free):
            area = len(component) * CELL_M ** 2
            if area < MIN_CLUSTER_M2:
                continue
            x0, y0 = component.min(axis=0) * CELL_M
            x1, y1 = (component.max(axis=0) + 1) * CELL_M
            clusters.append({"class": name, "area_m2": round(area, 2),
                             "bbox": {"x": [round(float(x0), 2), round(float(x1), 2)], "y": [round(float(y0), 2), round(float(y1), 2)]},
                             "room": ctx.room_at(np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0]) * ctx.upm, 0.2)})
    if occupied_total == 0:
        raise Skip("no measured wall or loose furniture points inside the rooms")
    clusters.sort(key=lambda item: -item["area_m2"])
    for number, cluster in enumerate(clusters, start=1):
        cluster["id"] = f"cluster-{number}"
    unexplained_area = sum(item["area_m2"] for item in clusters)
    occupied_area = occupied_total * CELL_M ** 2
    score = max(0.0, 1.0 - 3.0 * unexplained_area / max(occupied_area, 1e-9))
    texts = [f"{c['id']} {c['area_m2']:.2f} m2 of {c['class']} points at x {c['bbox']['x'][0]:.1f}-{c['bbox']['x'][1]:.1f} "
             f"y {c['bbox']['y'][0]:.1f}-{c['bbox']['y'][1]:.1f}" + (f" in {c['room']}" if c["room"] else "") for c in clusters[:5]]
    details = ("every measured wall / loose furniture cluster is modelled" if not clusters else
               f"{len(clusters)} measured cluster(s) without a modelled element ({unexplained_area:.1f} m2): " + "; ".join(texts)
               + " -- model them (wall, built-in, furniture) or confirm them as clutter/reflection")
    return result("indoor.cloud_coverage", score, not clusters, details, [c["id"] for c in clusters],
                  metrics={"occupied_m2": round(occupied_area, 2), "unexplained_m2": round(unexplained_area, 2),
                           "clusters": len(clusters), "findings": clusters[:20]})


def _ignored_label(label: str) -> bool:
    text = f" {str(label or '').casefold()} "
    return any(re.search(r"(?<![a-zäöüß])" + re.escape(word), text) for word in IGNORED_INSTANCE_WORDS)


def check_missing_furniture(ctx: Any) -> Check:
    """Furniture instances of the classified cloud (furniture / appliance / sanitary points) inside the rooms that no
    furniture element explains (fewer than 30 % of their points inside a footprint)."""
    import shapely

    points = _points(ctx)
    rooms = _rooms_m(ctx, 0.1)
    if rooms is None:
        raise Skip("the plan has no usable rooms")
    mask = np.isin(points.cls, FURNITURE_CLASSES) & (points.instance > 0) & (points.h >= -0.05) & (points.h <= _storey_m(ctx) + 0.1)
    if not np.any(mask):
        raise Skip("the cloud has no furniture instances")
    x, y, h, inst = points.x[mask], points.y[mask], points.h[mask], points.instance[mask]
    order = np.argsort(inst, kind="stable")
    x, y, h, inst = x[order], y[order], h[order], inst[order]
    ids, starts, counts = np.unique(inst, return_index=True, return_counts=True)
    furniture = furniture_union_m(ctx, 0.08)
    walls = _metres(ctx, ctx.wall_union)
    candidates = 0
    total_points = 0
    findings: list[dict[str, Any]] = []
    for identifier, start, count in zip(ids, starts, counts):
        if count < MIN_INSTANCE_POINTS:
            continue
        label = points.cloud.instance_label(int(identifier)) if hasattr(points.cloud, "instance_label") else ""
        if _ignored_label(label):
            continue
        px, py, ph = x[start:start + count], y[start:start + count], h[start:start + count]
        xy = np.column_stack((px, py))
        lo, hi = np.percentile(xy, 3, axis=0), np.percentile(xy, 97, axis=0)
        if float(np.prod(np.maximum(hi - lo, 0.0))) < MIN_INSTANCE_AREA_M2:
            continue
        centre = (lo + hi) / 2.0
        if not rooms.contains(shapely.Point(float(centre[0]), float(centre[1]))):
            continue  # outside the storey: reflection / phantom zone
        candidates += 1
        total_points += int(count)
        share = float(np.mean(_mask_of(furniture, px, py))) if furniture is not None else 0.0
        if share >= EXPLAINED_SHARE:
            continue
        in_wall = float(np.mean(_mask_of(walls, px, py))) if walls is not None else 0.0
        findings.append({"id": f"instance-{int(identifier)}", "instance": int(identifier), "label": label or "object", "points": int(count),
                         "explained": round(share, 2), "in_wall": round(in_wall, 2),
                         "bbox": {"x": [round(float(lo[0]), 2), round(float(hi[0]), 2)], "y": [round(float(lo[1]), 2), round(float(hi[1]), 2)],
                                  "z": [round(float(np.percentile(ph, 3)), 2), round(float(np.percentile(ph, 97)), 2)]},
                         "room": ctx.room_at(centre * ctx.upm, 0.2)})
    if candidates == 0:
        raise Skip("no furniture instance inside the rooms")
    findings.sort(key=lambda item: -item["points"])
    missing_points = sum(item["points"] for item in findings)
    score = max(0.0, 1.0 - 1.5 * len(findings) / candidates - 0.5 * missing_points / max(total_points, 1))
    texts = [f"{f['label']} ({f['id']}, {f['points']} points, x {f['bbox']['x'][0]:.1f}-{f['bbox']['x'][1]:.1f} y "
             f"{f['bbox']['y'][0]:.1f}-{f['bbox']['y'][1]:.1f}, z {f['bbox']['z'][0]:.2f}-{f['bbox']['z'][1]:.2f}"
             + (f", {f['in_wall'] * 100:.0f} % inside a wall" if f["in_wall"] >= 0.2 else "") + ")" for f in findings[:6]]
    details = ("every furniture instance of the cloud has an element" if not findings else
               f"{len(findings)} of {candidates} furniture instances have no element: " + "; ".join(texts)
               + " -- add the furniture (type, footprint and height from the points) or confirm it as clutter/reflection")
    return result("indoor.missing_furniture", score, not findings, details, [f["id"] for f in findings],
                  metrics={"instances": candidates, "missing": len(findings), "findings": findings[:20]})


# ---------------------------------------------------------------------------------------------------- shape fidelity

def staircase_steps(ring: Any, step: float) -> int:
    """Raster steps in a closed ring: short segments (< ``step``) between two ~90 degree turns of opposite sign whose
    next-but-one segment is such a step too (a single jog does not count)."""
    points = finite_points(ring)
    if len(points) >= 2:  # drop repeated vertices (zero-length segments have no direction)
        keep = np.ones(len(points), dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6
        points = points[keep]
    if len(points) >= 2 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    count = len(points)
    if count < 6:
        return 0
    segments = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(segments, axis=1)
    turns = np.array([math.degrees(math.atan2(cross2(segments[i - 1], segments[i]), float(segments[i - 1] @ segments[i])))
                      for i in range(count)])
    riser = np.zeros(count, dtype=bool)
    for i in range(count):
        before, after = turns[i], turns[(i + 1) % count]
        # a raster riser: visible (>= 1/6 of the step, micro jogs of a few cm are noise) and short
        if step / 6.0 <= lengths[i] < step and 60 <= abs(before) <= 120 and 60 <= abs(after) <= 120 and before * after < 0:
            riser[i] = True
    return int(sum(1 for i in np.flatnonzero(riser) if riser[(i - 2) % count] or riser[(i + 2) % count]))


def _circle_fit(xy: np.ndarray) -> tuple[float, float, float] | None:
    """(cx, cy, r) of the algebraic circle fit, None for a degenerate set."""
    if len(xy) < 8:
        return None
    a = np.column_stack((2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))))
    b = (xy ** 2).sum(axis=1)
    try:
        solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c = solution
    value = c + cx * cx + cy * cy
    return (float(cx), float(cy), float(math.sqrt(value))) if value > 0 else None


def rectangle_of(polygon: Any) -> tuple[float, float, float] | None:
    """(long side, short side, angle of the long side in degrees 0..180) of the minimum rotated rectangle."""
    if polygon is None or polygon.is_empty:
        return None
    coords = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
    if len(coords) < 4:
        return None
    e1, e2 = coords[1] - coords[0], coords[2] - coords[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    edge = e1 if l1 >= l2 else e2
    return max(l1, l2), min(l1, l2), math.degrees(math.atan2(edge[1], edge[0])) % 180.0


def check_shape_fidelity(ctx: Any) -> Check:
    """Outlines drawn like built: no raster staircases (rooms, furniture, ceiling objects); with the cloud, objects
    whose points are round are round in the model and objects whose points stand slanted are slanted."""
    from shapely.geometry import MultiPoint

    findings: list[dict[str, Any]] = []
    evaluated = 0
    rings: list[tuple[str, Any]] = []
    for room in ctx.plan.rooms:
        data = room.polygon if isinstance(room.polygon, dict) else {}
        rings.append((str(room.id), data.get("exterior") or []))
    for item in ctx.plan.furniture:
        if str(getattr(item, "shape_source", "") or "") not in ("mesh", "parametric"):  # symbols / meshes are drawn on purpose
            rings.append((str(item.id), item.footprint))
    for item in ctx.plan.ceiling_objects or []:
        if isinstance(item, dict) and item.get("footprint"):
            rings.append((str(item.get("id", "")), item["footprint"]))
    for element_id, ring in rings:
        if len(finite_points(ring)) < 3:
            continue
        evaluated += 1
        steps = staircase_steps(ring, ctx.m(STAIR_STEP_M))
        if steps >= 3:
            findings.append({"ids": [element_id], "kind": "staircase", "steps": steps,
                             "text": f"{element_id}: outline has {steps} raster steps (draw one straight, slanted or round edge)"})
    if getattr(ctx, "cloud", None) is not None and ctx.plan.furniture:
        points = _points(ctx)
        mask = np.isin(points.cls, FURNITURE_CLASSES) & (points.instance > 0) & (points.h >= 0.05)
        subset = points.subset(mask)
        for item in ctx.plan.furniture:
            polygon = polygon_of(item.footprint)
            if polygon is None or str(getattr(item, "shape_source", "") or "") == "mesh":
                continue
            from samcloud.assistant.quality.indoor_layout import roles

            if "seat" in roles(item) or "soft" in roles(item):
                continue  # chair symbols, cushions: drawn as symbols on purpose
            polygon = _metres(ctx, polygon)
            if polygon.area < 0.08:
                continue
            grown = polygon.buffer(0.05)
            index = subset.box(*[grown.bounds[i] for i in (0, 2, 1, 3)])
            if len(index) < 200:
                continue
            index = index[_mask_of(grown, subset.x[index], subset.y[index])]
            if len(index) < 200:
                continue
            values, counts = np.unique(subset.instance[index], return_counts=True)
            member = index[subset.instance[index] == values[int(np.argmax(counts))]]
            if len(member) < 200:
                continue
            heights = subset.h[member]
            top, bottom = np.percentile(heights, 97), np.percentile(heights, 3)
            band = member[heights >= top - max(0.3 * (top - bottom), 0.05)]
            xy = np.column_stack((subset.x[band], subset.y[band]))
            if len(xy) < 50:
                continue
            evaluated += 1
            hull = MultiPoint([tuple(p) for p in xy[:: max(1, len(xy) // 2000)]]).convex_hull
            if hull.geom_type != "Polygon" or hull.area <= 0.02:
                continue
            boundary = np.asarray(hull.exterior.coords)
            circle = _circle_fit(boundary)
            compact = 4.0 * math.pi * polygon.area / max(polygon.length ** 2, 1e-12)
            if circle is not None and ROUND_RADIUS_M[0] <= circle[2] <= ROUND_RADIUS_M[1]:
                distances = np.hypot(boundary[:, 0] - circle[0], boundary[:, 1] - circle[1])
                rms = float(np.sqrt(np.mean((distances - circle[2]) ** 2))) / circle[2]
                hull_compact = 4.0 * math.pi * hull.area / max(hull.length ** 2, 1e-12)
                if rms < ROUND_RMS and hull_compact > 0.85 and compact < 0.82:
                    findings.append({"ids": [str(item.id)], "kind": "round", "radius_m": round(circle[2], 2), "rms": round(rms, 3),
                                     "text": f"{item.id}: the points are round (r {circle[2]:.2f} m) but the outline is angular: draw a circle/arc"})
                    continue
            own, measured = rectangle_of(polygon), rectangle_of(hull)
            if own is None or measured is None or own[1] <= 0 or measured[1] <= 0:
                continue
            if own[0] / own[1] < 1.6 or measured[0] / measured[1] < 1.6:
                continue
            if hull.area / max(measured[0] * measured[1], 1e-9) < 0.85:
                continue  # the points do not form a clean rectangle (clutter on top): no reliable direction
            diff = abs(own[2] - measured[2]) % 180.0
            diff = min(diff, 180.0 - diff)
            if diff > SLANT_DEG:
                findings.append({"ids": [str(item.id)], "kind": "slant", "angle_deg": round(diff, 1),
                                 "text": f"{item.id}: the points stand {diff:.0f} deg turned against the outline: rotate it to the points"})
    if evaluated == 0:
        raise Skip("no outline to judge")
    ids = sorted({f["ids"][0] for f in findings})
    score = max(0.0, 1.0 - 2.0 * len(ids) / evaluated)
    details = "outlines are straight, slanted or round like the points" if not findings else "; ".join(f["text"] for f in findings[:6])
    return result("indoor.shape_fidelity", score, not findings, details, ids,
                  metrics={"evaluated": evaluated, "bad": len(ids), "findings": findings[:20]})


__all__ = ["check_cloud_coverage", "check_facade_alignment", "check_missing_furniture", "check_shape_fidelity", "check_wall_face_fit",
           "facade_walls", "furniture_union_m", "rectangle_of", "staircase_steps", "station_support"]
