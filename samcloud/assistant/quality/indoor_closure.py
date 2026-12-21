# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Hygiene check ``indoor.walls_closed_3d``: the wall shell of the IFC scene is closed.

Builds the IFC scene of the plan exactly like the export (``IndoorContext.scene``) and lists every place where walls fail
to meet (:func:`samcloud.bim.wall_closure.wall_gaps`): slits between bodies at corners / T-junctions / pieces that stop
short, cracks between parallel layers, wall heads below the ceiling next to them, walls standing in an opening.  The
openings are the only voids allowed.
"""

from __future__ import annotations

from typing import Any

from samcloud.assistant.quality.common import Skip, id_list, ratio_score, result
from samcloud.assistant.quality.model import Check


def check_walls_closed_3d(ctx: Any) -> Check:
    if not getattr(ctx.plan, "walls", None):
        raise Skip("the plan has no walls")
    from samcloud.bim.wall_closure import wall_gaps

    found = wall_gaps(ctx.scene)
    if not found["walls"]:
        raise Skip("the scene has no walls")
    gaps = found["gaps"]
    walls = sorted({name for gap in gaps for name in gap["walls"] if str(name).startswith("W")})
    texts = [
        f"{gap['kind']} at ({gap['x']:.2f}, {gap['y']:.2f}) {gap['size_m']:.2f} m between {'/'.join(gap['walls'][:3])}"
        for gap in sorted(gaps, key=lambda g: -g["size_m"])
    ]
    details = (
        "the wall shell is closed: walls meet at every junction and reach the ceiling, openings are the only voids"
        if not gaps
        else f"{len(gaps)} gap(s) in the wall shell (largest {found['max_gap_m']:.2f} m): " + "; ".join(texts[:6])
        + (f" - close them (extend / join the walls {id_list(walls, 6)})" if walls else "")
    )
    return result(
        "indoor.walls_closed_3d",
        ratio_score(len(gaps), found["walls"]),
        not gaps,
        details,
        walls,
        metrics={
            "gaps": len(gaps),
            "max_gap_m": found["max_gap_m"],
            "by_kind": found["by_kind"],
            "walls": found["walls"],
            "list": gaps[:20],
        },
    )


__all__ = ["check_walls_closed_3d"]
