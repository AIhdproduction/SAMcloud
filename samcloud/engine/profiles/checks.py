# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Registry of generic, parameterised segment checks for class profiles.

A check judges every segment of one :class:`~samcloud.engine.profiles.features.SegmentFeatures`
set at once and returns a :class:`CheckResult` (one pass flag and one score per segment).
Checks never know about concrete classes: every class name or threshold arrives as a
parameter from ``config/class_profiles.yml``.

Missing evidence (NaN feature, absent evidence column, segment too small for PCA) passes,
like the NaN-tolerant predicates of ``samcloud.engine.geometry.rules``.

Adding a check::

    @register_check("my_check", min_value=None, max_value=None)
    def my_check(seg, cls, params):
        value = seg.get("planarity")
        return CheckResult.from_bounds(value, params["min_value"], params["max_value"], "my_check")

All lengths are metres, all angles degrees.  ``cls`` is the class the segment is judged as
(its own class, or a reassignment candidate).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class CheckResult:
    """Per-segment verdict of one check."""

    passed: np.ndarray  # bool, one per segment
    score: np.ndarray  # float, the measured value (NaN when not measurable)
    reason: str  # reason code reported for failing segments

    @staticmethod
    def from_bounds(value: np.ndarray, minimum: float | None, maximum: float | None, reason: str) -> "CheckResult":
        """Pass values inside [minimum, maximum]; NaN (no evidence) passes."""
        value = np.asarray(value, dtype=np.float64)
        passed = np.ones(len(value), dtype=bool)
        finite = np.isfinite(value)
        if minimum is not None:
            passed &= ~finite | (value >= float(minimum))
        if maximum is not None:
            passed &= ~finite | (value <= float(maximum))
        return CheckResult(passed, value, reason)


@dataclass
class CheckDef:
    """A registered check: function, accepted parameters with defaults, documentation."""

    name: str
    func: Callable[[Any, int, dict], CheckResult]
    params: dict[str, Any]
    doc: str = ""
    choices: dict[str, tuple] = field(default_factory=dict)
    validate: Callable[[dict], None] | None = None  # raises ValueError for inconsistent parameters


CHECKS: dict[str, CheckDef] = {}


def register_check(name: str, *, choices: dict[str, tuple] | None = None,
                   validate: Callable[[dict], None] | None = None, **param_defaults):
    """Decorator registering ``func(seg, cls, params) -> CheckResult`` under ``name``.

    ``param_defaults`` lists every accepted parameter (``None`` = not set); unknown
    parameters in a profile are rejected by the schema. ``choices`` restricts string
    parameters to the given values; ``validate(params)`` may reject inconsistent combinations
    when the profile file is loaded.
    """

    def decorator(func):
        if name in CHECKS:
            raise ValueError(f"Check registered twice: {name}")
        CHECKS[name] = CheckDef(name, func, dict(param_defaults), (func.__doc__ or "").strip(),
                               dict(choices or {}), validate)
        return func

    return decorator


def run_check(name: str, seg, cls: int, params: dict) -> CheckResult:
    """Run a registered check with its defaults merged under ``params``."""
    definition = CHECKS[name]
    merged = {**definition.params, **(params or {})}
    result = definition.func(seg, int(cls), merged)
    result.passed = np.asarray(result.passed, dtype=bool)
    result.score = np.asarray(result.score, dtype=np.float64)
    if len(result.passed) != seg.S:
        raise ValueError(f"Check {name} returned {len(result.passed)} verdicts for {seg.S} segments")
    return result


def describe_checks() -> list[dict[str, Any]]:
    """Machine-readable list of every check with its parameters (for docs/CLI)."""
    return [
        {"name": item.name, "params": dict(item.params), "choices": {k: list(v) for k, v in item.choices.items()},
         "doc": item.doc}
        for item in sorted(CHECKS.values(), key=lambda entry: entry.name)
    ]


def _angle_from_axis(vectors: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Unsigned angle (deg, 0..90) between undirected vectors and an axis."""
    dots = np.abs(vectors @ axis)
    return np.degrees(np.arccos(np.clip(dots, 0.0, 1.0)))


def _share(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    out = np.full(len(numerator), np.nan)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


# --------------------------------------------------------------------------- size / shape


@register_check("min_points", min=None, max=None)
def check_min_points(seg, cls, params):
    """Point count of the segment within [min, max]."""
    return CheckResult.from_bounds(seg.get("count").astype(np.float64), params["min"], params["max"], "min_points")


@register_check("orientation", surface=None, axis=None, max_angle_deg=20.0,
                choices={"surface": (None, "horizontal", "vertical"), "axis": (None, "horizontal", "vertical")})
def check_orientation(seg, cls, params):
    """Surface normal (``surface``) and/or principal axis (``axis``) horizontal or vertical within max_angle_deg.

    ``surface: horizontal`` = floor-like patch (normal close to z); ``surface: vertical`` = wall-like patch.
    ``axis: vertical`` = pole-like elongated segment; ``axis: horizontal`` = beam/cable-like segment.
    """
    limit = float(params["max_angle_deg"])
    z_axis = np.array([0.0, 0.0, 1.0])
    passed = np.ones(seg.S, dtype=bool)
    score = np.full(seg.S, np.nan)
    for key, feature in (("surface", "normal"), ("axis", "principal")):
        wanted = params[key]
        if wanted is None:
            continue
        angle_to_z = _angle_from_axis(seg.get(feature), z_axis)
        deviation = angle_to_z if (wanted == "horizontal") == (key == "surface") else 90.0 - angle_to_z
        finite = np.isfinite(deviation)
        passed &= ~finite | (deviation <= limit)
        score = np.where(np.isfinite(score), np.fmax(score, deviation), deviation)
    return CheckResult(passed, score, "orientation")


@register_check("extent", min_length=None, max_length=None, min_width=None, max_width=None,
                min_thickness=None, max_thickness=None, min_height=None, max_height=None,
                min_footprint=None, max_footprint=None)
def check_extent(seg, cls, params):
    """Oriented extents (m): length >= width >= thickness (PCA axes), z ``height``, xy ``footprint`` (m^2)."""
    passed = np.ones(seg.S, dtype=bool)
    score = np.full(seg.S, np.nan)
    for feature in ("length", "width", "thickness", "height", "footprint"):
        low, high = params[f"min_{feature}"], params[f"max_{feature}"]
        if low is None and high is None:
            continue
        result = CheckResult.from_bounds(seg.get(feature), low, high, "extent")
        passed &= result.passed
        score = np.where(np.isfinite(score), score, result.score)
    return CheckResult(passed, score, "extent")


@register_check("horizontal_length", min=None, max=None)
def check_horizontal_length(seg, cls, params):
    """Major side (m) of the oriented 2-D (xy) bounding rectangle of the segment within [min, max].

    Unlike ``extent`` ``min_length`` (longest PCA axis, which may be vertical) this is a plan length: a 0.9 m
    vertical pole has a horizontal length of a few centimetres, a 1.2 m rail at any yaw keeps its 1.2 m.
    """
    if not seg.S:
        return CheckResult(np.ones(0, dtype=bool), np.zeros(0), "horizontal_length")
    xyz = seg.entries(seg.ctx.xyz).astype(np.float64) / seg.ctx.unit
    sid = seg.segments.segment_id
    starts = seg.segments.starts
    d = xyz - seg.seg_mean(xyz)[sid]
    sums = seg.seg_sum(np.stack([d[:, 0] * d[:, 0], d[:, 0] * d[:, 1], d[:, 1] * d[:, 1]], axis=1))
    angle = 0.5 * np.arctan2(2 * sums[:, 1], sums[:, 0] - sums[:, 2])
    cos, sin = np.cos(angle)[sid], np.sin(angle)[sid]
    u = d[:, 0] * cos + d[:, 1] * sin
    v = -d[:, 0] * sin + d[:, 1] * cos
    length_u = np.maximum.reduceat(u, starts) - np.minimum.reduceat(u, starts)
    length_v = np.maximum.reduceat(v, starts) - np.minimum.reduceat(v, starts)
    return CheckResult.from_bounds(np.maximum(length_u, length_v), params["min"], params["max"], "horizontal_length")


@register_check("planarity", min=None, max=None)
def check_planarity(seg, cls, params):
    """PCA planarity (l2 - l3) / l1 of the segment within [min, max]."""
    return CheckResult.from_bounds(seg.get("planarity"), params["min"], params["max"], "planarity")


@register_check("linearity", min=None, max=None)
def check_linearity(seg, cls, params):
    """PCA linearity (l1 - l2) / l1 of the segment within [min, max]."""
    return CheckResult.from_bounds(seg.get("linearity"), params["min"], params["max"], "linearity")


@register_check("scatter", min=None, max=None)
def check_scatter(seg, cls, params):
    """PCA scattering l3 / l1 (volumetric, bush-like) within [min, max]."""
    return CheckResult.from_bounds(seg.get("scatter"), params["min"], params["max"], "scatter")


# --------------------------------------------------------------------------- height


@register_check("height_band", reference="local_floor", stat="min", min=None, max=None,
                choices={"reference": ("local_floor", "local_ceiling", "ground", "support", "absolute"),
                         "stat": ("min", "max", "mean", "median")})
def check_height_band(seg, cls, params):
    """Height of the segment (``stat`` of its points) relative to ``reference`` within [min, max] m.

    local_floor: z above the local floor (1 m cells), local_ceiling: distance below the local ceiling,
    ground: height above the DTM (outdoor hag), support: height above local horizontal support (hls),
    absolute: raw z in metres.
    """
    value = seg.get(f"height_{params['stat']}:{params['reference']}")
    return CheckResult.from_bounds(value, params["min"], params["max"], "height_band")


# --------------------------------------------------------------------------- neighbourhood


@register_check("support", classes=None, min_share=None, min_points=None, include_unknown=False)
def check_support(seg, cls, params):
    """Contacts directly below the segment (voxel layer under it) with ``classes`` (None = any labelled class).

    Passes when the contact count >= min_points and the share among all foreign contacts below >= min_share.
    Segments with no foreign contact below fail as soon as a threshold is set.
    """
    return _contact_check(seg, cls, params, "support_hist", "support")


@register_check("touch", classes=None, min_share=None, min_points=None, include_unknown=False)
def check_touch(seg, cls, params):
    """Contacts in any direction (one voxel ring) with ``classes``; same thresholds as ``support``."""
    return _contact_check(seg, cls, params, "neighbour_hist", "touch")


def _contact_check(seg, cls, params, feature: str, reason: str) -> CheckResult:
    hist = seg.foreign_hist(feature, cls, include_unknown=bool(params["include_unknown"]))
    total = hist.sum(axis=1)
    ids = seg.ctx.resolve_ids(params["classes"]) if params["classes"] else None
    hits = total if ids is None else hist[:, ids].sum(axis=1)
    passed = np.ones(seg.S, dtype=bool)
    if params["min_points"] is not None:
        passed &= hits >= float(params["min_points"])
    share = _share(hits, total)
    if params["min_share"] is not None:
        passed &= np.nan_to_num(share, nan=0.0) >= float(params["min_share"])
    return CheckResult(passed, share, reason)


@register_check("allowed_neighbours", allowed=None, forbidden=None, max_foreign_share=None,
                max_forbidden_share=None, include_unknown=False)
def check_allowed_neighbours(seg, cls, params):
    """Share of boundary contacts with classes outside ``allowed`` (<= max_foreign_share) and/or
    inside ``forbidden`` (<= max_forbidden_share). Segments without foreign contacts pass."""
    hist = seg.foreign_hist("neighbour_hist", cls, include_unknown=bool(params["include_unknown"]))
    total = hist.sum(axis=1)
    passed = np.ones(seg.S, dtype=bool)
    score = np.full(seg.S, np.nan)
    if params["allowed"] is not None:
        allowed = seg.ctx.resolve_ids(params["allowed"])
        foreign = total - hist[:, allowed].sum(axis=1)
        share = _share(foreign, total)
        limit = 0.0 if params["max_foreign_share"] is None else float(params["max_foreign_share"])
        passed &= ~np.isfinite(share) | (share <= limit)
        score = share
    if params["forbidden"] is not None:
        forbidden = seg.ctx.resolve_ids(params["forbidden"])
        share = _share(hist[:, forbidden].sum(axis=1), total)
        limit = 0.0 if params["max_forbidden_share"] is None else float(params["max_forbidden_share"])
        passed &= ~np.isfinite(share) | (share <= limit)
        score = np.where(np.isfinite(score), np.fmax(score, share), share)
    return CheckResult(passed, score, "allowed_neighbours")


@register_check("host_plane_return", host_classes=None, max_offset_m=0.03, min_host_share=0.3,
                max_thickness_m=None)
def check_host_plane_return(seg, cls, params):
    """Fail flat patches that lie inside the plane of a host class (e.g. a 'window' that is only a
    picture on a wall): host share of boundary contacts >= min_host_share, mean distance of the host
    contact voxels to the segment plane <= max_offset_m and (optional) thickness <= max_thickness_m.
    Combine with ``on_fail: [host]`` to return the patch to its host class."""
    hist = seg.foreign_hist("neighbour_hist", cls, include_unknown=False)
    total = hist.sum(axis=1)
    hosts = seg.ctx.resolve_ids(params["host_classes"]) if params["host_classes"] else None
    offsets = seg.get("host_offset")  # S x n_cols mean plane distance (m) of contact voxels per dominant class
    if hosts is None:
        host_hits = total
        weights = hist.astype(np.float64)
    else:
        host_hits = hist[:, hosts].sum(axis=1)
        weights = np.zeros_like(hist, dtype=np.float64)
        weights[:, hosts] = hist[:, hosts]
    finite = np.isfinite(offsets)
    weighted = np.where(finite, offsets, 0.0) * np.where(finite, weights, 0.0)
    norm = np.where(finite, weights, 0.0).sum(axis=1)
    offset = _share(weighted.sum(axis=1), norm)
    share = _share(host_hits, total)
    in_plane = (np.nan_to_num(share, nan=0.0) >= float(params["min_host_share"])) & np.isfinite(offset) \
        & (offset <= float(params["max_offset_m"]))
    if params["max_thickness_m"] is not None:
        thickness = seg.get("thickness")
        in_plane &= np.isfinite(thickness) & (thickness <= float(params["max_thickness_m"]))
    return CheckResult(~in_plane, offset, "host_plane_return")


# --------------------------------------------------------------------------- evidence


@register_check("min_view_ratio", min_ratio=None, stat="mean", min_seen=1, choices={"stat": ("mean", "median")})
def check_min_view_ratio(seg, cls, params):
    """Views that voted for the judged class (winN_views where winN_class == class) / seen_valid,
    aggregated per segment (mean or median) >= min_ratio. Points with seen_valid < min_seen are ignored.
    Missing evidence columns pass (logged once)."""
    value = seg.view_ratio(cls, params["stat"], int(params["min_seen"]))
    return CheckResult.from_bounds(value, params["min_ratio"], None, "min_view_ratio")


@register_check("confidence", min=None, max=None)
def check_confidence(seg, cls, params):
    """Mean SAM top-1 confidence of the segment within [min, max] (no score file: passes)."""
    return CheckResult.from_bounds(seg.get("conf_mean"), params["min"], params["max"], "confidence")


def _validate_colour(params: dict) -> None:
    channels = {"hsv": "hsv", "lab": "Lab"}[params.get("space") or "hsv"]
    if (params.get("min") is not None or params.get("max") is not None) and params.get("channel") not in channels:
        raise ValueError(f"colour: channel {params.get('channel')!r} does not belong to space {params.get('space')!r}")


@register_check("colour", validate=_validate_colour, space="hsv", channel="v", min=None, max=None, min_delta_e=None, max_delta_e=None,
                choices={"space": ("hsv", "lab"), "channel": ("h", "s", "v", "L", "a", "b")})
def check_colour(seg, cls, params):
    """Mean colour of the segment: channel of HSV (h degrees 0..360, circular; s, v 0..1) or CIE Lab
    (L 0..100, a, b) within [min, max] (for hue, min > max wraps through 0), and/or Lab ΔE76 against the
    surrounding ring of other-class points within [min_delta_e, max_delta_e]."""
    passed = np.ones(seg.S, dtype=bool)
    score = np.full(seg.S, np.nan)
    if params["min"] is not None or params["max"] is not None:
        space, channel = params["space"], params["channel"]
        channels = {"hsv": "hsv", "lab": "Lab"}[space]
        if channel not in channels:
            raise ValueError(f"colour: channel {channel!r} does not belong to space {space!r}")
        index = channels.index(channel)
        value = seg.get("hsv_mean" if space == "hsv" else "lab_mean")[:, index]
        score = value
        low, high = params["min"], params["max"]
        finite = np.isfinite(value)
        if space == "hsv" and channel == "h" and low is not None and high is not None and float(low) > float(high):
            inside = (value >= float(low)) | (value <= float(high))
        else:
            inside = CheckResult.from_bounds(value, low, high, "colour").passed
        passed &= ~finite | inside
    if params["min_delta_e"] is not None or params["max_delta_e"] is not None:
        delta = np.linalg.norm(seg.get("lab_mean") - seg.get("ring_lab"), axis=1)
        result = CheckResult.from_bounds(delta, params["min_delta_e"], params["max_delta_e"], "colour")
        passed &= result.passed
        score = np.where(np.isfinite(score), score, delta)
    return CheckResult(passed, score, "colour")
