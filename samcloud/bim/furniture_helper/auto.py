# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic shape probes for the worst furniture before the AI review.

The deviation QA (:mod:`samcloud.bim.deviation_qa`) ranks the furniture against the scan; items of the probed kinds that
are clearly unclean (P90 / size deviation / wall penetration / floating) get an evidence line for the review batches.
Kinds with a structure (table, desk, chair, stool, shelf, sofa) get :func:`probe_object` (cached, TRELLIS when WSL + GPU
are free, else the point parameters only); cabinets, kitchens and built-ins only their deviation line.  A
``set_furniture_structure`` proposal is passed on only when the photos cover at least ``min_coverage`` of the TRELLIS
mesh, else it is marked "not reliable"; the agent decides whether to take it.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

MAX_PROBES = 6
P90_MIN_M = 0.15
SIZE_DELTA_MIN_M = 0.25
WALL_MIN_M2 = 0.01
FLOAT_GAP_M = 0.05
MIN_POINTS = 100
MIN_COVERAGE = 0.30  # photo coverage of the TRELLIS mesh below which its structure proposal is not reliable
# kinds with a structure (legs, boards, seat): TRELLIS probe; the other kinds only get their deviation line
STRUCTURE_WORDS = ("table", "desk", "chair", "stool", "armchair", "sofa", "couch", "shelf", "bookcase")
PROBED_WORDS = ("table", "desk", "chair", "stool", "armchair", "sofa", "couch", "shelf", "bookcase", "cabinet",
                "wardrobe", "sideboard", "drawers", "tv stand", "nightstand", "worktop", "counter", "kitchen", "base unit",
                "tall unit")


def _probed_kind(label: str) -> bool:
    text = str(label or "").lower().replace("_", " ")
    return any(word in text for word in PROBED_WORDS)


def has_structure(label: str) -> bool:
    text = str(label or "").lower().replace("_", " ")
    return any(word in text for word in STRUCTURE_WORDS) and "kitchen" not in text


def pick_candidates(furniture_rows: list[dict[str, Any]], max_items: int = MAX_PROBES) -> list[dict[str, Any]]:
    """The worst unclean items of the probed kinds, worst first, with the reasons."""
    picked = []
    for row in furniture_rows:
        if not _probed_kind(row.get("label")) or int(row.get("points") or 0) < MIN_POINTS:
            continue
        reasons, score = [], 0.0
        p90 = float(row.get("p90_m") or 0.0)
        if p90 > P90_MIN_M:
            reasons.append(f"P90 {p90:.2f} m")
            score += p90
        delta = max((abs(float(v)) for v in row.get("size_delta_m") or []), default=0.0)
        if delta > SIZE_DELTA_MIN_M:
            reasons.append(f"size off by {delta:.2f} m")
            score += 0.5 * delta
        wall = float(row.get("wall_penetration_m2") or 0.0)
        if wall > WALL_MIN_M2:
            reasons.append(f"{wall:.3f} m2 in a wall")
            score += 1.0 + wall
        gap = float(row.get("floor_gap_m") or 0.0)
        if gap > FLOAT_GAP_M and not row.get("supported_by") and not row.get("mounting"):
            reasons.append(f"floats {gap:.2f} m")
            score += 0.5 + gap
        if reasons:
            picked.append({"id": row["id"], "label": row.get("label"), "score": round(score, 3), "reasons": reasons})
    picked.sort(key=lambda entry: -entry["score"])
    return picked[:max(0, int(max_items))]


def points_text(row: dict[str, Any], reasons: list[str]) -> str:
    """The deviation line of a kind without a structure (cabinet, kitchen, built-in): no TRELLIS probe."""
    keep = ("rmse_m", "p90_m", "size_model_m", "size_points_m", "wall_penetration_m2", "floor_gap_m")
    return (f"deviation ({', '.join(reasons)}): "
            + json.dumps({k: row[k] for k in keep if row.get(k) not in (None, [], 0)}) + " (points only, no shape probe)")


def evidence_text(result: dict[str, Any], reasons: list[str], min_coverage: float = MIN_COVERAGE) -> str:
    """One compact line for the review batch (the overlays: ``furniture_shape_probe`` returns them from the cache)."""
    if not result.get("available"):
        return f"shape probe ({', '.join(reasons)}): unavailable ({result.get('reason')})"
    parts = [f"shape probe ({', '.join(reasons)})"]
    trellis = result.get("trellis") or {}
    if result.get("fit"):
        fit = result["fit"]
        parts.append(f"TRELLIS fit rmse {fit.get('trimmed_rmse_m')} m, seen {fit.get('observed_share')}")
    elif trellis:
        parts.append(f"TRELLIS {'ok' if trellis.get('ok') else 'unavailable: ' + str(trellis.get('reason'))}")
    params = result.get("params_trellis") or result.get("params_points") or {}
    keep = ("size_m", "leg_count", "leg_thickness_m", "top_thickness_m", "seat_height_m", "back_side", "board_heights_m")
    parts.append("params " + json.dumps({k: params[k] for k in keep if params.get(k) not in (None, [], 0)}))
    if result.get("model_deviation"):
        parts.append(f"current model rmse {result['model_deviation'].get('rmse_m')} m")
    coverage = float((result.get("fit") or {}).get("observed_share") or 0.0)
    if result.get("suggestion") and coverage >= min_coverage:
        parts.append("suggested " + json.dumps(result["suggestion"]))
    elif result.get("suggestion"):
        parts.append(f"structure proposal not reliable (photo coverage {coverage:.0%} < {min_coverage:.0%}), withheld")
    parts.append("overlays: furniture_shape_probe (cached)")
    return "; ".join(parts)


def auto_probe(project: Path | str, plan: Any, level_id: str, *, max_items: int = MAX_PROBES,
               seconds: float = 900.0, min_coverage: float = MIN_COVERAGE, log: Callable[[str], None] | None = None,
               report_fn: Callable[..., dict] | None = None, probe_fn: Callable[..., dict] | None = None) -> dict[str, Any]:
    """{"candidates": [...], "results": {id: probe result}, "texts": {id: evidence line}}; never raises."""
    out: dict[str, Any] = {"candidates": [], "results": {}, "texts": {}}
    try:
        if report_fn is None:
            from samcloud.bim.deviation_qa import deviation_report as report_fn
        if probe_fn is None:
            from samcloud.bim.furniture_helper.tool import probe_object as probe_fn
        report = report_fn(project, level_id, plan)
        if report.get("error"):
            out["error"] = report["error"]
            return out
        rows = {row["id"]: row for row in report.get("furniture") or []}
        ranked = pick_candidates(list(rows.values()), len(rows))
        probed = [e for e in ranked if has_structure(e["label"])][:max(0, int(max_items))]
        for entry in [e for e in ranked if not has_structure(e["label"])][:max(0, int(max_items))]:
            out["texts"][entry["id"]] = points_text(rows[entry["id"]], entry["reasons"])
        out["candidates"] = probed
        deadline = time.monotonic() + max(0.0, float(seconds))
        for entry in probed:
            if time.monotonic() > deadline:
                out["texts"][entry["id"]] = f"shape probe ({', '.join(entry['reasons'])}): skipped (time budget)"
                continue
            result = probe_fn(project, plan, entry["id"], level_id=level_id)
            out["results"][entry["id"]] = result
            out["texts"][entry["id"]] = evidence_text(result, entry["reasons"], min_coverage)
        if log is not None:
            with_trellis = sum(1 for r in out["results"].values() if r.get("fit"))
            log(f"shape probes: {len(out['results'])} of {len(out['candidates'])} unclean furniture probed "
                f"({with_trellis} with a TRELLIS fit): "
                + ", ".join(f"{e['id']} ({'; '.join(e['reasons'])})" for e in out["candidates"]))
    except Exception as error:  # noqa: BLE001 - the review runs without the probes
        LOGGER.warning("automatic shape probes failed (%s: %s)", type(error).__name__, error)
        out["error"] = f"{type(error).__name__}: {error}"
    return out
