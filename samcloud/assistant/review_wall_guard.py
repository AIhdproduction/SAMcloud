# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""After the review edits, no furniture reaches into a wall body.

Same rule as the furniture tidy step (:func:`samcloud.ortho.vector.plan_furniture_tidy.move_furniture_out_of_walls`):
an item overlapping a wall body moves out along the shortest free direction by at most ``furniture_wall_max_shift_m``
(its size is kept); deeper overlaps stay and are reported.  Here kitchen units are included too: the clean plan cuts
them at the walls, so an overlap after the review comes from a review edit.  The shifts are stored as one undoable
``move_furniture`` edit, so they keep applying like every other review edit.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger(__name__)
MIN_OVERLAP_M2 = 1e-4  # 1 cm2: below that a footprint only touches the wall face


def wall_guard_ops(plan: Any, settings: Any = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(``move_furniture`` ops in metres, items left in a wall) for the furniture of ``plan``."""
    from shapely.ops import unary_union

    from samcloud.bim.deviation_qa import _polygon, wall_bodies
    from samcloud.ortho.vector.plan_furniture_tidy import _configured_settings, _wall_escape

    settings = settings or _configured_settings()
    if not settings.furniture_wall_shift:
        return [], []
    bodies = [body for _, body in wall_bodies(plan)]
    if not bodies:
        return [], []
    walls = unary_union(bodies)
    upm = float(plan.units_per_metre or 1.0)
    max_shift = float(settings.furniture_wall_max_shift_m)
    ops: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    for item in getattr(plan, "furniture", None) or []:
        shape = _polygon(np.asarray(item.footprint, float) / upm)
        if shape is None:
            continue
        inside = shape.intersection(walls).area
        if inside <= MIN_OVERLAP_M2:
            continue
        shift = None if inside >= settings.max_wall_share * shape.area else _wall_escape(shape, walls, max_shift)
        if shift is None or float(np.hypot(*shift)) < 0.001:
            left.append({"id": item.id, "m2": round(inside, 4)})
            continue
        ops.append({"op": "move_furniture", "target": item.id,
                    "params": {"dx_m": round(float(shift[0]), 4), "dy_m": round(float(shift[1]), 4)},
                    "reason": f"out of the wall body ({inside:.3f} m2 inside)"})
    return ops, left


def run_wall_guard(project: Path | str, scope: str, domain: Any, backend: Any, *, provider: str, model: str,
                   source: str, log: Callable[[str], None]) -> dict[str, Any]:
    """Apply :func:`wall_guard_ops` to the current model as one stored edit; never raises."""
    try:
        from samcloud.assistant.edits import apply_ops
        from samcloud.assistant.history import History

        plan = domain.current_model()
        ops, left = wall_guard_ops(plan)
        result: dict[str, Any] = {"moved": [op["target"] for op in ops], "left": left}
        if ops:
            proposal = apply_ops(plan, ops)
            accepted = History.load(project, scope, backend).accept_with_report(
                proposal, prompt="wall guard: furniture moved out of wall bodies after the review edits",
                provider=provider, model=model, source=source)
            result["edit_id"] = accepted.edit_id
        if ops or left:
            log(f"wall guard: {len(ops)} furniture moved out of walls ({', '.join(result['moved'])})"
                + (f", {len(left)} left (too deep): {', '.join(row['id'] for row in left)}" if left else ""))
        return result
    except Exception as error:  # noqa: BLE001 - the review result stands without the guard
        LOGGER.warning("assistant review: wall guard failed (%s: %s)", type(error).__name__, error)
        return {"error": f"{type(error).__name__}: {error}"}
