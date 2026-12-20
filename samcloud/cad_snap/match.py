# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Match CAD edges to measured 3D lines and estimate one robust perpendicular shift per element.

An element is one straight CAD edge or a set of parallel faces that must move together (both faces of a wall, all
collinear pieces of one wall run).  Coordinates are local plan units; ``upm`` converts the metre settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from samcloud.cad_snap.config import TypeSettings
from samcloud.cad_snap.lines import Lines3D


@dataclass
class SnapElement:
    """Straight element: faces are lines ``origin + t * direction + f * normal`` for every ``f`` in ``faces``."""

    id: str
    type: str
    origin: np.ndarray
    direction: np.ndarray
    t_range: tuple[float, float]
    faces: tuple[float, ...] = (0.0,)
    z_range: tuple[float, float] | None = None
    vertical_only: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.origin = np.asarray(self.origin, dtype=np.float64)[:2]
        direction = np.asarray(self.direction, dtype=np.float64)[:2]
        norm = float(np.linalg.norm(direction))
        if norm <= 0.0:
            raise ValueError(f"element {self.id} has no direction")
        self.direction = direction / norm
        low, high = float(self.t_range[0]), float(self.t_range[1])
        self.t_range = (min(low, high), max(low, high))
        self.faces = tuple(float(value) for value in self.faces)

    @property
    def normal(self) -> np.ndarray:
        return np.asarray((-self.direction[1], self.direction[0]))

    @property
    def length(self) -> float:
        return self.t_range[1] - self.t_range[0]

    @classmethod
    def from_segment(cls, element_id: str, element_type: str, start: Any, end: Any, *, faces: tuple[float, ...] = (0.0,),
                     z_range: tuple[float, float] | None = None, meta: dict[str, Any] | None = None) -> "SnapElement":
        a = np.asarray(start, dtype=np.float64)[:2]
        b = np.asarray(end, dtype=np.float64)[:2]
        length = float(np.linalg.norm(b - a))
        return cls(element_id, element_type, a, (b - a) / max(length, 1e-12), (0.0, length), faces, z_range, False, dict(meta or {}))


@dataclass
class SnapDecision:
    """Outcome for one element.  ``shift``/``slope`` in local units: offset(t) = shift + slope * (t - t_center)."""

    id: str
    type: str
    snapped: bool
    reason: str
    shift: float = 0.0
    slope: float = 0.0
    t_center: float = 0.0
    upm: float = 1.0
    candidates: int = 0
    matched_lines: list[int] = field(default_factory=list)
    coverage_m: float = 0.0
    length_m: float = 0.0
    faces_hit: list[int] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def offset_at(self, t: Any) -> Any:
        return self.shift + self.slope * (np.asarray(t, dtype=np.float64) - self.t_center)

    @property
    def shift_m(self) -> float:
        return self.shift / self.upm

    @property
    def rotation_deg(self) -> float:
        return math.degrees(math.atan(self.slope))

    def to_report(self) -> dict[str, Any]:
        return {
            "type": self.type, "id": self.id, "snapped": self.snapped, "reason": self.reason,
            "shift_m": round(self.shift_m, 4), "rotation_deg": round(self.rotation_deg, 4),
            "matched_lines": [int(value) for value in self.matched_lines], "candidates": int(self.candidates),
            "coverage_m": round(self.coverage_m, 3), "length_m": round(self.length_m, 3),
            "faces_hit": sorted({int(value) for value in self.faces_hit}), **self.extra,
        }


def try_element(skipped: list["SnapDecision"] | None, element_id: str, element_type: str, build: Any) -> SnapElement | None:
    """``build()`` or None for a degenerate element (zero length, no direction); the reason goes to ``skipped``."""
    try:
        return build()
    except (ValueError, ZeroDivisionError, FloatingPointError) as error:
        if skipped is not None:
            skipped.append(SnapDecision(element_id, element_type, False, "invalid_element", extra={"error": str(error)}))
        return None


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, 0.5 * cumulative[-1]))
    return float(values[order][min(index, len(order) - 1)])


def _interval_union(intervals: list[tuple[float, float]]) -> float:
    total, current_low, current_high = 0.0, None, None
    for low, high in sorted(intervals):
        if current_high is None or low > current_high:
            if current_high is not None:
                total += current_high - current_low
            current_low, current_high = low, high
        else:
            current_high = max(current_high, high)
    if current_high is not None:
        total += current_high - current_low
    return total


@dataclass
class _Sample:
    line: int
    r: float
    weight: float
    vertical: bool
    t_low: float = 0.0
    t_high: float = 0.0
    r_low: float = 0.0
    r_high: float = 0.0
    face: int = 0
    z_top: float = 0.0
    options: list[tuple[int, float, float, float]] = field(default_factory=list)  # (face, r, r_low, r_high) per eligible face
    views: int = 0

    def choose(self, value: float) -> None:
        """Assign the face whose offset is nearest ``value`` (resolves lines between two faces by consensus)."""
        if self.options:
            self.face, self.r, self.r_low, self.r_high = min(self.options, key=lambda option: abs(option[1] - value))


def _line_kind_ok(element: SnapElement, settings: TypeSettings, lines: Lines3D, index: int) -> bool:
    """WP2 kind gates of one line for this element (all rules empty by default, so a no-op)."""
    kind = int(lines.kind[index])
    share = float(lines.kind_share[index])
    allowed = element.meta.get("kinds", settings.kinds)
    excluded = element.meta.get("exclude_kinds", settings.exclude_kinds)
    if allowed and kind not in allowed:
        return False
    if excluded and kind in excluded:
        return False
    min_share = float(element.meta.get("min_kind_share", settings.min_kind_share))
    if min_share > 0 and kind >= 0 and share < min_share:
        return False
    min_views = int(element.meta.get("min_views", settings.min_views))
    if min_views > 0 and int(lines.n_views[index]) < min_views:
        return False
    return True


def element_samples(element: SnapElement, lines: Lines3D, settings: TypeSettings, upm: float) -> tuple[list[_Sample], int]:
    """Offsets of all lines that geometrically and semantically match ``element`` (and the number of geometric candidates)."""
    if not len(lines):
        return [], 0
    tol = settings.tolerance_m * upm
    p0, p1 = lines.endpoints[:, 0], lines.endpoints[:, 1]
    delta = p1 - p0
    length = np.linalg.norm(delta, axis=1)
    plan = np.linalg.norm(delta[:, :2], axis=1)
    u, n, o = element.direction, element.normal, element.origin
    t_low, t_high = element.t_range
    faces = np.asarray(element.faces)
    face_low, face_high = float(faces.min()) - tol, float(faces.max()) + tol
    ta, tb = (p0[:, :2] - o) @ u, (p1[:, :2] - o) @ u
    sa, sb = (p0[:, :2] - o) @ n, (p1[:, :2] - o) @ n
    cos_limit = math.cos(math.radians(settings.max_angle_deg))
    sin_limit = math.sin(math.radians(settings.max_angle_deg))
    vertical = np.abs(delta[:, 2]) >= cos_limit * np.maximum(length, 1e-12)
    z_range = element.z_range
    zm = settings.z_margin_m * upm
    samples: list[_Sample] = []
    candidates = 0
    # inside an opening of a solid (wall) a line between both faces is a jamb, mullion, sill or head, not a face
    inner_low, inner_high = float(faces.min()) + settings.inlier_m * upm, float(faces.max()) - settings.inlier_m * upm
    exclusions = [(float(a), float(b)) for a, b in element.meta.get("exclude_t", ())] if len(faces) > 1 and inner_high > inner_low else []

    def in_opening(t_mid: float, s_mid: float) -> bool:
        return inner_low < s_mid < inner_high and any(a <= t_mid <= b for a, b in exclusions)

    face_classes = element.meta.get("face_classes")
    room_side = element.meta.get("room_side")  # +1 / -1: side of face 0 that the room is on (along the normal)
    override = element.meta.get("classes")  # element-specific class rules (e.g. per pavement kind) replace the type's rules
    class_ok = settings.class_ok if override is None else (lambda a, b: TypeSettings(classes=tuple(override)).class_ok(a, b))

    def eligible_faces(s_mid: float, index: int) -> list[int]:
        """Faces within tolerance.  ``face_classes`` (per face: class ids and/or "*") restrict them: a face is allowed with "*"
        or a matching id, and faces whose ids match the line's classes win over faces allowed by "*" only."""
        near_faces = [i for i in range(len(faces)) if abs(s_mid - faces[i]) <= tol]
        if not face_classes:
            return near_faces
        pair = (int(lines.class_a[index]), int(lines.class_b[index]))
        allowed = [i for i in near_faces if "*" in face_classes[i] or any(value in face_classes[i] for value in pair)]
        explicit = [i for i in allowed if any(value in face_classes[i] for value in pair)]
        return explicit or allowed

    # cheap box prefilter: any part of the line inside the element's (t, s) box
    near = (np.maximum(ta, tb) >= t_low - tol) & (np.minimum(ta, tb) <= t_high + tol) & (np.maximum(sa, sb) >= face_low) & (np.minimum(sa, sb) <= face_high)
    for index in np.flatnonzero(near):
        if not _line_kind_ok(element, settings, lines, index):
            continue
        if vertical[index]:
            if not (settings.use_vertical_lines or element.vertical_only):
                continue
            point_t, point_s = 0.5 * (ta[index] + tb[index]), 0.5 * (sa[index] + sb[index])
            if point_t < t_low - tol or point_t > t_high + tol or in_opening(point_t, point_s):
                continue
            options = [(i, float(point_s - faces[i])) for i in eligible_faces(point_s, index)]
            if not options:
                continue
            face, r = min(options, key=lambda option: abs(option[1]))
            z0, z1 = sorted((float(p0[index, 2]), float(p1[index, 2])))
            overlap = z1 - z0 if z_range is None else min(z1, z_range[1] + zm) - max(z0, z_range[0] - zm)
            if overlap < settings.min_vertical_m * upm:
                continue
            candidates += 1
            if not class_ok(int(lines.class_a[index]), int(lines.class_b[index])):
                continue
            weight = overlap / upm if element.vertical_only else settings.vertical_evidence_m
            samples.append(_Sample(int(index), r, float(weight), True, float(point_t), float(point_t), r, r, face, z1,
                                   [(i, value, value, value) for i, value in options], int(lines.n_views[index])))
            continue
        if element.vertical_only or not settings.use_horizontal_lines or plan[index] < 0.05 * upm:
            continue
        cross = abs(float(delta[index, 0] * u[1] - delta[index, 1] * u[0])) / plan[index]
        if cross > sin_limit:
            continue
        low, high = max(min(ta[index], tb[index]), t_low), min(max(ta[index], tb[index]), t_high)
        if high - low < settings.min_line_overlap_m * upm or abs(tb[index] - ta[index]) <= 1e-12:
            continue
        frac = (np.asarray((low, high)) - ta[index]) / (tb[index] - ta[index])
        s_ends = sa[index] + frac * (sb[index] - sa[index])
        z_ends = p0[index, 2] + frac * delta[index, 2]
        if in_opening(0.5 * (low + high), float(s_ends.mean())):
            continue
        options = [(i, s_ends - faces[i]) for i in eligible_faces(float(s_ends.mean()), index) if float(np.max(np.abs(s_ends - faces[i]))) <= tol]
        if not options:
            continue
        face, r_ends = min(options, key=lambda option: abs(float(option[1].mean())))
        if z_range is not None and (float(z_ends.max()) < z_range[0] - zm or float(z_ends.min()) > z_range[1] + zm):
            continue
        if z_range is not None and settings.horizontal_max_rel_z < 1.0 and float(z_ends.max()) > z_range[0] + settings.horizontal_max_rel_z * (z_range[1] - z_range[0]):
            continue  # e.g. an eave / gutter line above a facade footprint
        if settings.horizontal_room_side_only and room_side is not None and face == 0 and float(r_ends.mean()) * room_side < -settings.inlier_m * upm:
            continue  # behind the room face, inside the wall body: not the junction seen from the room
        candidates += 1
        pair = (int(lines.class_a[index]), int(lines.class_b[index]))
        if not class_ok(*pair) or not settings.horizontal_class_ok(*pair):
            continue
        samples.append(_Sample(int(index), float(r_ends.mean()), float((high - low) / upm), False, float(low), float(high),
                               float(r_ends[0]), float(r_ends[1]), face, float(z_ends.max()),
                               [(i, float(value.mean()), float(value[0]), float(value[1])) for i, value in options], int(lines.n_views[index])))
    return samples, candidates


def _rotation_fit(element: SnapElement, samples: list[_Sample], mask: np.ndarray, centre: float, settings: TypeSettings) -> tuple[float, float] | None:
    """Weighted line fit offset(t) = a + b (t - centre) on the masked horizontal samples; None without enough spread."""
    chosen = [item for item, keep in zip(samples, mask, strict=True) if keep and not item.vertical]
    if len(chosen) < 2:
        return None
    t_values = np.asarray([value for item in chosen for value in (item.t_low, item.t_high)])
    if float(np.ptp(t_values)) < 0.3 * element.length:
        return None
    r_values = np.asarray([value for item in chosen for value in (item.r_low, item.r_high)])
    w_values = np.sqrt(np.repeat([max(item.weight, 1e-6) for item in chosen], 2))
    design = np.column_stack((np.ones_like(t_values), t_values - centre)) * w_values[:, None]
    solution, *_ = np.linalg.lstsq(design, r_values * w_values, rcond=None)
    if abs(math.degrees(math.atan(float(solution[1])))) > settings.max_rotation_deg:
        return None
    return float(solution[0]), float(solution[1])


def _resolve_faces(samples: list[_Sample], weights: np.ndarray, window: float) -> None:
    """Lines between two faces: pick the offset with the largest line support (ties: the smaller shift), assign faces."""
    if all(len(item.options) <= 1 for item in samples):
        return
    best, best_key = 0.0, None
    for item in samples:
        for _, value, _, _ in item.options:
            support = sum(weight for other, weight in zip(samples, weights, strict=True) if any(abs(option[1] - value) <= window for option in other.options))
            key = (round(support, 9), -abs(value))
            if best_key is None or key > best_key:
                best, best_key = value, key
    for item in samples:
        item.choose(best)


def match_element(element: SnapElement, lines: Lines3D, settings: TypeSettings, upm: float = 1.0) -> SnapDecision:
    """Robust shift of ``element`` from the matching lines, or the reason why it stays unchanged."""
    length_m = element.length / upm
    decision = SnapDecision(element.id, element.type, False, "no_line", t_center=0.5 * sum(element.t_range), upm=upm, length_m=length_m)
    if not settings.enabled:
        decision.reason = "type_disabled"
        return decision
    samples, decision.candidates = element_samples(element, lines, settings, upm)
    return single_face(element, decide(element, samples, decision, settings, upm), settings, upm)


def match_elements(elements: list[SnapElement], lines: Lines3D, settings_of: Any, upm: float = 1.0) -> list[SnapDecision]:
    """Decisions for all elements; a line claimed by several elements only counts for the nearest ones
    (offset within ``inlier_m`` of its smallest offset), so one line never pulls two neighbouring edges."""
    prepared = []
    for element in elements:
        settings = settings_of(element.type)
        decision = SnapDecision(element.id, element.type, False, "no_line", t_center=0.5 * sum(element.t_range), upm=upm, length_m=element.length / upm)
        samples: list[_Sample] = []
        if settings.enabled:
            samples, decision.candidates = element_samples(element, lines, settings, upm)
        prepared.append((element, settings, decision, samples))
    def distance_of(item: _Sample) -> float:
        return min(abs(option[1]) for option in item.options) if item.options else abs(item.r)

    claims: dict[int, list[tuple[np.ndarray, float]]] = {}
    for element, _, _, samples in prepared:
        for item in samples:
            claims.setdefault(item.line, []).append((element.direction, distance_of(item)))
    parallel = math.cos(math.radians(10.0))

    def nearest_parallel(item: _Sample, direction: np.ndarray) -> float:
        return min(value for other, value in claims[item.line] if abs(float(other @ direction)) >= parallel)

    results = []
    for element, settings, decision, samples in prepared:
        if not settings.enabled:
            decision.reason = "type_disabled"
            results.append(decision)
            continue
        window = settings.inlier_m * upm
        kept = [item for item in samples if distance_of(item) <= nearest_parallel(item, element.direction) + window]
        if len(kept) < len(samples):
            decision.extra["lines_claimed_elsewhere"] = len(samples) - len(kept)
        results.append(single_face(element, decide(element, kept, decision, settings, upm), settings, upm))
    return results


def single_face(element: SnapElement, decision: SnapDecision, settings: TypeSettings, upm: float) -> SnapDecision:
    """``move_far_face`` False: a snapped two-face element whose lines all lie on one face moves only that face (the
    thickness changes) while the new thickness stays within bounds; otherwise the element keeps moving rigidly."""
    if settings.move_far_face or not decision.snapped or len(element.faces) != 2 or settings.two_face_axis:
        return decision
    hit = sorted(set(decision.faces_hit))
    if len(hit) != 1:
        return decision
    low, high = element.faces
    offset = decision.shift
    new_faces = (low + offset, high) if hit[0] == 0 else (low, high + offset)
    thickness = abs(new_faces[1] - new_faces[0]) / upm
    if settings.min_thickness_m <= thickness <= settings.max_thickness_m and abs(decision.slope) < 1e-12:
        decision.extra["moved_faces"] = hit
        decision.extra["thickness_m"] = [round(abs(high - low) / upm, 4), round(thickness, 4)]
    else:
        decision.extra["thickness_out_of_bounds_m"] = round(thickness, 4)  # rigid move instead
    return decision


def decide(element: SnapElement, samples: list[_Sample], decision: SnapDecision, settings: TypeSettings, upm: float) -> SnapDecision:
    """Robust shift from the matched samples (see ``match_element``)."""
    length_m = element.length / upm
    if not samples:
        decision.reason = "no_line" if decision.candidates == 0 else "class_context"
        return decision
    weights = np.asarray([max(item.weight, 1e-6) for item in samples])
    if not settings.two_face_axis:
        _resolve_faces(samples, weights, settings.inlier_m * upm)
    values = np.asarray([item.r for item in samples])
    if settings.keep_share <= 1.0:
        confirming = np.abs(values) <= settings.inlier_m * upm
        if float(weights[confirming].sum()) >= settings.keep_share * float(weights.sum()):
            decision.reason = "aligned"
            decision.extra["confirming_share"] = round(float(weights[confirming].sum() / weights.sum()), 3)
            return decision
    if settings.two_face_axis and len(element.faces) == 2:
        return _decide_axis(element, samples, weights, decision, settings, upm)
    median = weighted_median(values, weights)
    outliers = np.abs(values - median) > settings.conflict_gap_m * upm
    if outliers.any() and float(weights[outliers].sum()) >= settings.conflict_share * float(weights.sum()):
        decision.reason = "conflicting_lines"
        decision.extra["offsets_m"] = sorted(round(float(value) / upm, 4) for value in values)
        return decision
    inlier = np.abs(values - median) <= settings.inlier_m * upm
    shift, slope = weighted_median(values[inlier], weights[inlier]), 0.0
    if settings.allow_rotation:
        # a slightly rotated CAD edge: fit offset(t) on all non-conflicting horizontal lines, inliers by their residual
        rotated = _rotation_fit(element, samples, np.abs(values - median) <= settings.conflict_gap_m * upm, decision.t_center, settings)
        if rotated is not None:
            shift, slope = rotated
            residual = np.asarray([0.5 * (abs(item.r_low - shift - slope * (item.t_low - decision.t_center)) + abs(item.r_high - shift - slope * (item.t_high - decision.t_center))) for item in samples])
            inlier = residual <= settings.inlier_m * upm
            refit = _rotation_fit(element, samples, inlier, decision.t_center, settings)
            if refit is not None:
                shift, slope = refit
            else:
                shift, slope = weighted_median(values[inlier], weights[inlier]), 0.0
    kept = [item for item, keep in zip(samples, inlier, strict=True) if keep]
    if not _enough(element, kept, decision, settings, upm):
        return decision
    return _finish(element, decision, settings, upm, shift, slope)


def _enough(element: SnapElement, kept: list[_Sample], decision: SnapDecision, settings: TypeSettings, upm: float) -> bool:
    """Coverage and evidence-strength rules on the agreeing lines; sets the reason when they fail."""
    decision.matched_lines = [item.line for item in kept]
    decision.faces_hit = [item.face for item in kept]
    length_m = element.length / upm
    if element.vertical_only:
        coverage = float(sum(item.weight for item in kept))
        enough = coverage >= settings.min_vertical_m
    else:
        horizontal = [(item.t_low, item.t_high) for item in kept if not item.vertical]
        coverage = _interval_union(horizontal) / upm + settings.vertical_evidence_m * sum(item.vertical for item in kept)
        enough = coverage >= settings.min_overlap_m or coverage >= settings.min_overlap_fraction * length_m - 1e-9
    decision.coverage_m = coverage
    if not enough:
        decision.reason = "insufficient_overlap"
        return False
    strong = len({item.line for item in kept}) >= settings.min_lines or (
        settings.single_line_min_views > 0 and max((item.views for item in kept), default=0) >= settings.single_line_min_views)
    if not strong:
        decision.reason = "weak_evidence"
        return False
    return True


def _decide_axis(element: SnapElement, samples: list[_Sample], weights: np.ndarray, decision: SnapDecision, settings: TypeSettings, upm: float) -> SnapDecision:
    """Axis between two physical edges: per-face robust offsets, both faces required, shift = their mean."""
    per_face: list[float] = []
    kept: list[_Sample] = []
    for face in range(2):
        chosen = []
        for item, weight in zip(samples, weights, strict=True):
            nearest = min(item.options, key=lambda value: abs(value[1])) if item.options else None  # one physical edge per line
            if nearest is not None and nearest[0] == face:
                chosen.append((item, nearest, weight))
        if not chosen:
            decision.reason = "one_face_only"
            return decision
        values = np.asarray([option[1] for _, option, _ in chosen])
        face_weights = np.asarray([weight for _, _, weight in chosen])
        median = weighted_median(values, face_weights)
        outliers = np.abs(values - median) > settings.conflict_gap_m * upm
        if outliers.any() and float(face_weights[outliers].sum()) >= settings.conflict_share * float(face_weights.sum()):
            decision.reason = "conflicting_lines"
            decision.extra["offsets_m"] = sorted(round(float(value) / upm, 4) for value in values)
            return decision
        inlier = np.abs(values - median) <= settings.inlier_m * upm
        per_face.append(weighted_median(values[inlier], face_weights[inlier]))
        for (item, option, _), keep in zip(chosen, inlier, strict=True):
            if keep:
                item.face, item.r, item.r_low, item.r_high = option
                kept.append(item)
    if abs(per_face[0] - per_face[1]) > settings.conflict_gap_m * upm:
        decision.reason = "conflicting_lines"  # the two edges disagree (other width than the CAD element)
        decision.extra["face_offsets_m"] = [round(value / upm, 4) for value in per_face]
        return decision
    unique = list({id(item): item for item in kept}.values())
    if not _enough(element, unique, decision, settings, upm):
        return decision
    return _finish(element, decision, settings, upm, 0.5 * (per_face[0] + per_face[1]), 0.0)


def _finish(element: SnapElement, decision: SnapDecision, settings: TypeSettings, upm: float, shift: float, slope: float) -> SnapDecision:
    half = 0.5 * element.length
    peak = abs(shift) + abs(slope) * half
    limit = settings.max_shift_m * upm
    if peak > limit:  # large snaps were mostly wrong on held-out photos: reject instead of clamping
        decision.reason = "shift_too_large"
        decision.extra["proposed_shift_m"] = round(peak / upm, 4)
        return decision
    if abs(shift) + abs(slope) * half < settings.min_shift_m * upm:
        decision.reason = "aligned"
        decision.shift, decision.slope = shift, slope
        return decision
    decision.snapped, decision.reason, decision.shift, decision.slope = True, "snapped", shift, slope
    return decision
