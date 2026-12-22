# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Windows that only the storey above or below confirms (a glass band through several storeys).

Dense window-class points on a wall the plan does not call exterior may be a mirror or a glass partition, so one level alone
keeps them as a candidate (``unconfirmed``, source ``storey``).  A confirmed window of the adjacent storey that runs up to the
slab between them at the same place shows the glass continues: then the candidate is a window.  The levels are computed one
after the other, so this is evaluated again when all of them exist (``samcloud.engine.auto_dxf``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .model import OpeningsResult, RefinedOpening, load_openings_3d, openings_3d_path, save_openings_3d

STOREY_SOURCE = "storey"
STOREY_NOTE = "continues the window of the adjacent storey"
WINDOW_MERGE_XY_M = 0.15  # the host walls of one window seen from two storeys lie this close (plan noise), or overlap in plan
WINDOW_MERGE_OVERLAP = 0.6  # ... and its spans along them overlap over this share of the narrower one (occlusion trims a storey's piece)
WINDOW_MERGE_GAP_M = 0.30  # the lower piece reaches this close to its wall top, the upper starts this close to its floor
WINDOW_MERGE_MAX_SLAB_M = 1.2  # ... and the gap between them is no more than a slab (plus both margins)


def window_continues(low: dict[str, Any], high: dict[str, Any]) -> bool:
    """True when ``high`` continues the window ``low`` of the storey below.  Pieces hold ``centre`` / ``direction`` (2D arrays) and,
    in metres, ``width``, ``thickness`` (wall), ``z0``, ``z1``, ``floor`` and ``wall_top`` (absolute heights)."""
    offset = high["centre"] - low["centre"]
    direction = low["direction"]
    along = float(offset @ direction)
    overlap = min(low["width"], along + high["width"] / 2.0 + low["width"] / 2.0, low["width"] / 2.0 - along + high["width"] / 2.0, high["width"])
    across = max(WINDOW_MERGE_XY_M, (low["thickness"] + high["thickness"]) / 2.0)
    return bool(
        abs(float(offset[0] * direction[1] - offset[1] * direction[0])) <= across
        and overlap >= WINDOW_MERGE_OVERLAP * min(low["width"], high["width"])
        and abs(float(high["direction"][0] * direction[1] - high["direction"][1] * direction[0])) <= math.sin(math.radians(5.0))
        and low["z1"] >= low["wall_top"] - WINDOW_MERGE_GAP_M and high["z0"] <= high["floor"] + WINDOW_MERGE_GAP_M
        and 0.0 <= high["z0"] - low["z1"] <= WINDOW_MERGE_MAX_SLAB_M
    )


def candidate_entry(record: RefinedOpening) -> dict[str, Any]:
    """The ``unconfirmed`` entry of a strong point window that needs the adjacent storey."""
    return {"source": STOREY_SOURCE, "center": record.center, "width_m": record.width_m, "record": record.to_dict(),
            "note": "strong window-class evidence on a wall the plan does not call exterior: a window only when the adjacent storey continues it"}


def _piece(record: RefinedOpening, plan: Any) -> dict[str, Any]:
    from .walls import storey_height_m

    upm = float(plan.units_per_metre)
    floor = float(plan.floor_z) / upm
    return {"centre": np.asarray(record.center, float)[:2] / upm, "direction": np.array([math.cos(record.axis_angle), math.sin(record.axis_angle)]),
            "width": float(record.width_m), "thickness": float(record.wall_thickness_m), "floor": floor,
            "z0": floor + float(record.sill_m), "z1": floor + float(record.head_m), "wall_top": floor + storey_height_m(plan)}


def _own(result: OpeningsResult) -> list[RefinedOpening]:
    return [item for item in result.openings if not item.evidence.startswith(STOREY_NOTE)]


def _candidates(result: OpeningsResult) -> list[RefinedOpening]:
    return [RefinedOpening.from_dict(item["record"]) for item in result.unconfirmed if item.get("source") == STOREY_SOURCE and isinstance(item.get("record"), dict)]


def _levels(project_root: Path) -> list[tuple[str, OpeningsResult, Any]]:
    """(level, openings, plan in one common unit) of the project's current storeys with refined openings, lowest first."""
    from samcloud.bim.building_export import load_level_plan, plan_level_keys, stale_level_reasons

    keys = plan_level_keys(project_root)
    stale = stale_level_reasons(project_root, keys)  # openings left over from a replaced storey confirm nothing
    levels = []
    for key in keys:
        directory = project_root / "products" / "dxf" / key / "ortho"
        plan = None if key in stale or not openings_3d_path(directory).is_file() else load_level_plan(project_root, key)
        if plan is None:
            continue
        try:
            levels.append((key, load_openings_3d(directory), plan))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            logging.getLogger(__name__).warning("openings3d: openings of %s unreadable, not used for the adjacent storeys: %s", key, error)
    return sorted(levels, key=lambda item: float(item[2].floor_z) / float(item[2].units_per_metre))


def _with_storey_windows(project_root: Path | str, level_key: str) -> tuple[OpeningsResult, list[RefinedOpening]] | None:
    """(stored result, the openings it should hold) of the level; None without readable refined openings."""
    from .config import load_openings_config
    from .detect import _number, is_covered

    levels = _levels(Path(project_root))
    index = next((i for i, item in enumerate(levels) if item[0] == level_key), None)
    if index is None:
        return None
    if not any(_candidates(result) for _, result, _ in levels):
        return levels[index][1], _own(levels[index][1])
    config = load_openings_config()
    # Only windows with evidence of their own start a chain; a confirmed candidate passes it on to the next storey.
    confirmed = [[item for item in _own(result) if item.kind == "window"] for _, result, _ in levels]
    waiting = [sorted((item for item in _candidates(result) if not is_covered(item, _own(result), plan, config)), key=lambda item: -item.confidence)
               for _, result, plan in levels]
    added: list[RefinedOpening] = []
    changed = True
    while changed:
        changed = False
        for i, (_, _, plan) in enumerate(levels):
            for item in list(waiting[i]):
                piece = _piece(item, plan)
                below = i > 0 and any(window_continues(_piece(other, levels[i - 1][2]), piece) for other in confirmed[i - 1])
                above = i + 1 < len(levels) and any(window_continues(piece, _piece(other, levels[i + 1][2])) for other in confirmed[i + 1])
                if not (below or above):
                    continue
                waiting[i].remove(item)
                if is_covered(item, confirmed[i], plan, config):
                    continue  # the same glass seen on two wall lines: one window
                confirmed[i].append(item)
                changed = True
                if i == index:
                    added.append(replace(item, evidence=f"{STOREY_NOTE}; {item.evidence}"))
    result = levels[index][1]
    return result, _number(_own(result) + added) if added else _own(result)


def _places(openings: list[RefinedOpening]) -> set[tuple[Any, ...]]:
    return {(item.line, item.u0, item.u1) for item in openings if item.evidence.startswith(STOREY_NOTE)}


def storey_windows_current(project_root: Path | str, level_key: str) -> bool:
    """False when the adjacent storeys confirm another set of the level's window candidates than its openings hold."""
    found = _with_storey_windows(project_root, level_key)
    return found is None or _places(found[0].openings) == _places(found[1])


def apply_storey_windows(project_root: Path | str, level_key: str) -> int:
    """Update the level's ``openings_3d.json`` to the windows the adjacent storeys confirm; returns how many it holds."""
    found = _with_storey_windows(project_root, level_key)
    if found is None:
        return 0
    result, openings = found
    if _places(result.openings) != _places(openings):
        result.openings = openings
        save_openings_3d(result, Path(project_root) / "products" / "dxf" / level_key / "ortho")
    return len(_places(openings))
