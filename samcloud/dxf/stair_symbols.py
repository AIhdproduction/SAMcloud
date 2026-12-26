# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The stair layer of a plan whose stairs were edited: every flight drawn from the plan dict, straight ones like the pipeline."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

STAIR_LAYER = "A-STAI"
STAIR_COLOUR = 3


def edited(plan: Any) -> bool:
    return bool((getattr(plan, "source", None) or {}).get("stairs_edited"))


def stair_entities(plan: Any) -> list[dict[str, Any]]:
    from samcloud.ortho.vector.indoor import flight_entities

    upm = float(plan.units_per_metre or 1.0)
    output: list[dict[str, Any]] = []
    for stair in plan.stairs or []:
        if stair.get("treads"):
            drawn = _curved(stair, upm)
        else:
            drawn = flight_entities([SimpleNamespace(start=[float(v) / upm for v in stair["start"][:2]], direction_deg=float(stair["direction_deg"]),
                                                     riser_count=int(stair["riser_count"]), tread_depth_m=float(stair["tread_depth_m"]),
                                                     width_m=float(stair["width_m"]))], upm)
        if isinstance(stair.get("landing"), dict):
            drawn.append({"type": "polyline", "points": [list(map(float, p[:2])) for p in stair["landing"]["outline"]], "closed": True, "holes": [], "layer_role": "detail"})
        drawn += [{"type": "polyline", "points": [list(map(float, p[:2])) for p in railing["axis"]], "closed": False, "layer_role": "detail", "_railing": True}
                  for railing in stair.get("railings") or [] if railing.get("axis")]
        output += [{**entity, "_stair_id": str(stair.get("id"))} for entity in drawn]
    return output


def _curved(stair: dict[str, Any], upm: float) -> list[dict[str, Any]]:
    """Every tread outline, the walking line with an arrow going up and the text."""
    rings = [np.asarray(ring, dtype=float)[:, :2] for ring in stair["treads"]]
    drawn: list[dict[str, Any]] = [{"type": "polyline", "points": ring.tolist(), "closed": True, "holes": [], "layer_role": "detail"} for ring in rings]
    line = np.asarray([stair["start"][:2], *[ring.mean(axis=0) for ring in rings]], dtype=float)
    heading = line[-1] - line[-2]
    heading = heading / max(float(np.linalg.norm(heading)), 1e-9)
    across = np.asarray((-heading[1], heading[0]))
    tip = line[-1]
    drawn.append({"type": "polyline", "closed": False, "layer_role": "detail", "points": [
        *line.tolist(), (tip - heading * 0.18 * upm + across * 0.12 * upm).tolist(), tip.tolist(), (tip - heading * 0.18 * upm - across * 0.12 * upm).tolist()]})
    middle = line[len(line) // 2]
    drawn.append({"type": "text", "text": "Stairs", "point": middle.tolist(), "height": 0.12, "rotation": math.degrees(math.atan2(heading[1], heading[0])),
                  "layer_role": "label"})
    return drawn


def redraw(result: Any, plan: Any) -> Any:
    """``result`` with the stairs of ``plan`` when an edit changed them, else ``result`` itself."""
    if not edited(plan):
        return result
    from dataclasses import replace

    from samcloud.dxf.result import LayerStatus

    entities = stair_entities(plan)
    return replace(result, layers={**result.layers, STAIR_LAYER: entities}, layer_colors={STAIR_LAYER: STAIR_COLOUR, **result.layer_colors},
                   layer_linetypes={STAIR_LAYER: "CONTINUOUS", **result.layer_linetypes}, layer_hatches={STAIR_LAYER: False, **result.layer_hatches},
                   statuses={**result.statuses, STAIR_LAYER: LayerStatus(STAIR_LAYER, "ok" if entities else "empty", None, len(entities))})


__all__ = ["edited", "redraw", "stair_entities"]
