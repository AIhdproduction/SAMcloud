# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""One physical opening is one opening: find and settle openings that lie on each other.

The detectors work per wall line.  A facade that is a few degrees off the building grid is seen on two wall lines, a reveal or
an open casement shows glass on a short line across the window; each line then reports a window of its own.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Iterable, NamedTuple

from .indoor import Opening

PARALLEL_DEG = 20.0  # two lines of one wall; the segments of a bay turn by more or meet end to end
SAME_SHARE = 0.4  # shared part of the narrower one: the same opening (as dedupe.overlap_fraction)
HEIGHT_SHARE = 0.3  # less common height: one above the other (a window over a door, two rows of windows)
FRONT_M = 0.5  # two parallel windows closer than this are one: no room fits between them
JAMB_M = 0.1  # measuring tolerance at the ends of a window
POST_M = 0.3  # a post between a window and the opening beside it
TOUCH_M = 0.02


class Span(NamedTuple):
    """An opening in metres: centre, axis angle (rad), width, wall thickness, sill, head."""

    x: float
    y: float
    angle: float
    width: float
    thickness: float
    sill: float
    head: float
    window: bool


def _on_axis(base: Span, other: Span) -> tuple[float, float, float, float]:
    """``other`` in the axis system of ``base``: centre along / across, half extent along / across."""
    c, s = math.cos(base.angle), math.sin(base.angle)
    dx, dy = other.x - base.x, other.y - base.y
    turn = other.angle - base.angle
    return dx * c + dy * s, dy * c - dx * s, abs(math.cos(turn)) * other.width / 2, abs(math.sin(turn)) * other.width / 2


def conflict(first: Span, second: Span) -> str | None:
    """How two openings collide: ``same`` (one opening seen twice), ``across`` (the narrower window is a reveal or an open
    casement of the wider one), ``partial`` (neighbours in one wall that overlap a little) or None."""
    height = min(first.head, second.head) - max(first.sill, second.sill)
    if height <= HEIGHT_SHARE * min(first.head - first.sill, second.head - second.sill):
        return None
    wide, narrow = (first, second) if first.width >= second.width else (second, first)
    along, across, half_along, half_across = _on_axis(wide, narrow)
    band = max(wide.thickness, narrow.thickness, 0.1) / 2
    windows = first.window and second.window
    if abs(math.sin(first.angle - second.angle)) <= math.sin(math.radians(PARALLEL_DEG)):
        shared = min(wide.width / 2, along + half_along) - max(-wide.width / 2, along - half_along)
        # beside a door only the wall itself counts, a window may stand in the next wall
        if abs(across) > (FRONT_M if windows else band) or shared <= TOUCH_M:
            return None
        if shared > SAME_SHARE * narrow.width:
            return "same"
        return "partial" if abs(across) <= band else None
    if not windows:
        return None  # doors of two walls meeting in a corner
    in_wall = min(band, across + half_across) - max(-band, across - half_across)
    # no window is as narrow as the wall it stands across: glass seen edge-on, also behind the post beside the jamb
    edge_on = in_wall >= 0.8 * 2 * half_across and half_across > half_along
    reach = wide.width / 2 + (POST_M if edge_on else JAMB_M)
    inside = min(reach, along + half_along) - max(-reach, along - half_along)
    if inside < 0.8 * 2 * half_along - 1e-6 or in_wall <= 0:
        return None  # a corner window or the next segment of a bay goes on past the jamb
    # A reveal lies in the wall; a casement hinges at the pane and stands in front of the glass.
    if in_wall >= 0.5 * 2 * half_across or abs(along) + half_along <= wide.width / 2:
        return "across"
    return None


def opening_span(opening: Opening, upm: float) -> Span:
    return Span(opening.center[0] / upm, opening.center[1] / upm, opening.axis_angle, opening.width / upm, opening.wall_thickness / upm,
                float(opening.sill_m or 0.0), float(opening.head_m or 2.0), opening.kind == "WINDOW")


def plan_opening_span(opening: Any, upm: float) -> Span:
    """The same for a ``PlanOpening``."""
    return Span(opening.center[0] / upm, opening.center[1] / upm, opening.axis_angle, opening.width_m, opening.wall_thickness_m,
                float(opening.sill_m), float(opening.head_m), opening.kind == "window")


def plan_conflicts(openings: Iterable[Any], upm: float) -> dict[tuple[str, str], str]:
    """All colliding pairs of a plan model: (id, id) -> kind of the conflict."""
    items = sorted(openings, key=lambda item: item.id)
    spans = [plan_opening_span(item, upm) for item in items]
    found = {}
    for i, first in enumerate(spans):
        for j in range(i + 1, len(spans)):
            kind = conflict(first, spans[j])
            if kind is not None:
                found[(items[i].id, items[j].id)] = kind
    return found


def _strength(opening: Opening) -> tuple[int, float, float]:
    """Measured by points and photographs, by points, in photographs only; then the larger measured extent."""
    source = str(opening.height_source or "")
    return 2 * ("points" in source) + ("photo" in source), round(float(opening.width), 3), float(opening.confidence or 0.0)


def _door_strength(opening: Opening) -> float:
    return float(opening.confidence if opening.confidence is not None else opening.class_evidence or 0.0)


def _cut(opening: Opening, keep: Opening, upm: float) -> Opening | None:
    """``opening`` without the stretch ``keep`` covers; None when no opening is left."""
    along, _across, half_keep, _ = _on_axis(opening_span(opening, upm), opening_span(keep, upm))
    half = opening.width / upm / 2
    low, high = (along + half_keep, half) if along < 0 else (-half, along - half_keep)
    if high - low < (0.4 if opening.kind == "WINDOW" else 0.6):
        return None
    return _resized(opening, low, high, upm)


def _resized(opening: Opening, low: float, high: float, upm: float) -> Opening:
    """The opening from ``low`` to ``high`` (metres from its centre along its axis); its mullions keep their place."""
    shift, start = (low + high) / 2 * upm, -opening.width / upm / 2 - low
    bars = tuple(u + start for u in opening.mullion_u or () if 0.05 < u + start < high - low - 0.05)
    centre = (opening.center[0] + math.cos(opening.axis_angle) * shift, opening.center[1] + math.sin(opening.axis_angle) * shift)
    return replace(opening, center=centre, width=(high - low) * upm, mullion_u=bars)


def settle_openings(openings: list[Opening], upm: float) -> tuple[list[Opening], list[dict[str, Any]]]:
    """Openings without collisions, and what was dropped, joined or cut (with the opening it gave way to)."""
    result = list(openings)
    report: list[dict[str, Any]] = []

    def note(action: str, loser: Opening, winner: Opening, kind: str) -> None:
        report.append({"action": action, "conflict": kind, "kind": loser.kind, "center": [round(v / upm, 2) for v in loser.center], "width_m": round(loser.width / upm, 2),
                       "evidence": str(loser.evidence or "")[:80], "kept_center": [round(v / upm, 2) for v in winner.center], "kept_width_m": round(winner.width / upm, 2)})

    rank = {"across": 0, "same": 1, "partial": 2}  # false pieces go first, so they never cut or widen a real window
    for _round in range(4 * len(result) + 1):
        spans = [opening_span(item, upm) for item in result]
        pairs = [(rank[kind], i, j, kind) for i in range(len(result)) for j in range(i + 1, len(result)) if (kind := conflict(spans[i], spans[j]))]
        if not pairs:
            break
        _, i, j, kind = min(pairs)
        a, b = result[i], result[j]
        if kind == "across":
            weaker = i if a.width < b.width else j
        elif a.kind == b.kind == "WINDOW":
            weaker = i if _strength(a) < _strength(b) else j
        else:
            weaker = i if _door_strength(a) < _door_strength(b) else j
        loser, winner_at = result[weaker], i + j - weaker
        winner = result[winner_at]
        if kind == "partial":
            cut = _cut(loser, winner, upm)
            note("cut" if cut is not None else "dropped", loser, winner, kind)
            if cut is not None:
                result[weaker] = cut
                continue
        else:
            joined = _joined(winner, loser, upm) if kind == "same" else None
            note("joined" if joined is not None else "dropped", loser, winner, kind)
            if joined is not None:
                result[winner_at] = joined
        del result[weaker]
    return result, report


def _joined(winner: Opening, loser: Opening, upm: float) -> Opening | None:
    """The winner over both spans when the loser is glass measured by points in the same wall and reaches further."""
    if not (winner.kind == loser.kind == "WINDOW") or "points" not in str(loser.height_source or ""):
        return None
    base = opening_span(winner, upm)
    along, across, half_along, _ = _on_axis(base, opening_span(loser, upm))
    half = base.width / 2
    if abs(across) > max(base.thickness, 0.1) / 2 or half_along + abs(along) <= half + 0.05:
        return None
    return _resized(winner, min(-half, along - half_along), max(half, along + half_along), upm)
