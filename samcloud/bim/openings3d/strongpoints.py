# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Windows the point cloud shows strongly but no photograph voted on (full mode).

A missing / unknown photograph vote is no counter-evidence: window-class points that fill a wall hole densely, with no door
dominance and no wall behind the glass, keep the window.  A photograph that votes against it (door evidence, a visible wall) or
a hole with weak window points still drops it.  Photographs may refine height and width of a kept window as before.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.bim.plan_model import BuildingPlan

from .config import Settings
from .detect import Detection, _deduplicate, _number, _room_polygons, rooms_on_both_sides
from .evidence import LineEvidence
from .model import RefinedOpening
from .pointsonly import detect_point_openings, point_opening_record

NOTE = "point-cloud window, photograph vote unknown (no counter-evidence); strong window-class evidence"


def strong_window_evidence(counts: dict[str, int], cells: float, config: Settings) -> bool:
    """Window-class points dominate the hole: dense, outnumbering door-class and wall-class points."""
    cfg = config.strong_points
    win, door, wall = counts["win"], counts["door"], counts["wall"]
    return bool(
        win >= cfg.min_points
        and win / max(cells, 1.0) >= cfg.min_density
        and door * cfg.door_dominance <= win
        and wall <= cfg.max_wall_ratio * win
    )


def _exterior_span(ev: LineEvidence, item: dict[str, Any], rooms: list[Any], upm: float, config: Settings) -> bool:
    """The interior-wall plausibility of ``classify_glazing_and_split``: glass of an interior wall (a line that is not exterior, or a
    span with a room on both sides) needs the photographs' vote; points alone never make it a window."""
    return ev.line.kind == "exterior" and not rooms_on_both_sides(ev.line, item["u0"], item["u1"], rooms, float(config.windows.interior_probe_m), upm)


def _one_sided(ev: LineEvidence, item: dict[str, Any], rooms: list[Any], upm: float, config: Settings) -> bool:
    """No room on both sides, but the plan does not call the wall exterior: the adjacent storey can confirm the glass."""
    return ev.line.kind != "exterior" and not rooms_on_both_sides(ev.line, item["u0"], item["u1"], rooms, float(config.windows.interior_probe_m), upm)


def _covered(centre: Any, windows: list[RefinedOpening], upm: float, limit_m: float) -> bool:
    return any(math.hypot(r.center[0] - centre[0], r.center[1] - centre[1]) / upm < limit_m for r in windows)


def _plan_window_item(ev: LineEvidence, opening: Any, upm: float, config: Settings) -> dict[str, Any] | None:
    """The plan window as a point item: its own span along the line, the glazing rows of the window-class grid as height."""
    cell = config.grid.cell_m
    line = ev.line
    delta = np.asarray(opening.center, dtype=float)[:2] - line.a
    along = float(np.dot(delta, line.d)) / upm
    if abs(float(np.dot(delta, line.n))) / upm > 0.5 or not 0.0 <= along <= line.length_m:
        return None
    u0, u1 = max(along - opening.width_m / 2, 0.0), min(along + opening.width_m / 2, ev.nu * cell)
    a, b = int(u0 / cell), int(math.ceil(u1 / cell))
    if (b - a) * cell < config.strong_points.min_width_m:
        return None
    columns = ev.grids["win"][:, a:b] > 0
    rows = np.nonzero(columns.mean(axis=1) >= config.points_only.glazing_min_cover)[0]
    if not len(rows) or (rows[-1] + 1 - rows[0]) * cell < config.points_only.window_min_height_m:
        return None
    v0, v1 = int(rows[0]), int(rows[-1]) + 1
    counts = {name: int(ev.grids[name][max(v0 - 2, 0):v1 + 2, max(a - 2, 0):b + 2].sum()) for name in ("win", "door", "other", "wall")}
    return {"kind": "window", "u0": a * cell, "u1": b * cell, "v0": v0 * cell, "v1": v1 * cell, "ev": counts, "mullions": [], "cells": (v1 - v0) * (b - a)}


def promote_strong_windows(
    evidence: dict[str, LineEvidence], detection: Detection, plan: BuildingPlan, config: Settings, voted: dict[str, tuple[float, float]] | None = None,
) -> int:
    """Add the strongly evidenced windows the photograph detection did not emit (in place); returns how many were added.

    ``voted`` ({line id: (u0, u1) in metres}) restricts the candidates to windows reaching beyond that stretch of their line
    (the stretch the photographs voted on; a line continued over a glass band adds only what lies on the continuation) and
    skips the plan-window pass.

    Strong windows on a wall the plan does not call exterior go to ``detection.storey_candidates`` instead.
    """
    if not bool(config.strong_points.enabled):
        return 0
    upm, limit = plan.units_per_metre, config.dedupe.unconfirmed_distance_m
    cell = config.grid.cell_m
    windows = [r for r in detection.openings if r.kind == "window"]
    rooms = _room_polygons(plan)
    added: list[RefinedOpening] = []
    for ev in evidence.values():
        for item in detect_point_openings(ev, config):
            if item["kind"] != "window" or item["u1"] - item["u0"] < config.strong_points.min_width_m:
                continue
            if voted is not None and ev.line.id in voted and voted[ev.line.id][0] <= item["u0"] and item["u1"] <= voted[ev.line.id][1]:
                continue  # inside the photo-voted stretch: the photographs decided there
            cells = (item["u1"] - item["u0"]) * (item["v1"] - item["v0"]) / cell**2
            if not strong_window_evidence(item["ev"], cells, config):
                continue
            record = point_opening_record(ev, item, plan, config, NOTE)
            if not _exterior_span(ev, item, rooms, upm, config):
                if _one_sided(ev, item, rooms, upm, config):
                    detection.storey_candidates.append(record)
                continue
            if not _covered(record.center, windows + added, upm, limit):
                added.append(record)
    for opening in plan.openings if voted is None else ():
        if opening.kind != "window" or _covered(opening.center, windows + added, upm, limit):
            continue
        for ev in evidence.values():
            item = _plan_window_item(ev, opening, upm, config)
            if item is not None and strong_window_evidence(item["ev"], item["cells"], config) and _exterior_span(ev, item, rooms, upm, config):
                added.append(point_opening_record(ev, item, plan, config, NOTE + "; plan window"))
                break
    if added:
        detection.openings = _number(_deduplicate(detection.openings + added, plan, config, detection.rejected, detection.duplicates))
    return len(added)
