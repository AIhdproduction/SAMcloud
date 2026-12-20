# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Realism metrics of the benchmark harness (P1c), registered in :mod:`samcloud.bench.registry`.

The scorecard already carries the two headline values (``scorecard_realism`` / ``scorecard_hygiene``, added by
:func:`samcloud.bench.measure._add_scorecard`); this group adds the photo measures behind them so a comparison shows
*which* part of the realism moved: photo realism (0..100), depth agreement, edge alignment, silhouette IoU, the number
of seen-empty elements and the measurement time.  Values come from the in-memory realism state the scorecard used
(``samcloud.assistant.visual.realism.state_for``); without photo measures the group returns nothing.
"""

from __future__ import annotations

from typing import Any

from samcloud.bench.registry import MetricSpec, register_group

SPECS = (
    MetricSpec("realism.photo", "higher", 0.5, True, False, "photo realism (0..100)"),
    MetricSpec("realism.depth", "higher", 0.01, False, False, "photo depth agreement (0..1)"),
    MetricSpec("realism.edges", "higher", 0.01, False, False, "photo edge alignment (0..1)"),
    MetricSpec("realism.silhouette", "higher", 0.01, False, False, "photo silhouette IoU (0..1)"),
    MetricSpec("realism.seen_empty", "lower", 0.0, True, False, "elements standing in seen-empty space"),
    MetricSpec("realism.seconds", "lower", 5.0, False, False, "photo measurement seconds"),
)


def _scope(ctx: Any) -> str:
    if getattr(ctx, "kind", "") == "indoor":
        return str(getattr(ctx, "level", None) or "level_1")
    return "site"


@register_group(SPECS)
def realism_metrics(ctx: Any) -> dict[str, float]:
    from samcloud.assistant.visual import realism

    project = getattr(ctx, "project", None)
    if project is None:
        return {}
    kind = "indoor" if getattr(ctx, "kind", "") == "indoor" else "outdoor"
    holder = realism.state_for(project, kind, _scope(ctx))
    result = None if holder is None else holder.state.result
    if result is None:
        return {}
    values: dict[str, float] = {"realism.seen_empty": float(len(result.seen_empty)), "realism.seconds": float(result.seconds)}
    if result.score is not None:
        values["realism.photo"] = float(result.score)
    for name, value in (("realism.depth", result.depth_score), ("realism.edges", result.edge_score),
                        ("realism.silhouette", result.silhouette_score)):
        if value is not None:
            values[name] = float(value)
    return values


__all__ = ["SPECS", "realism_metrics"]
