# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Score history: per project ``reports/ai_quality_<scope>.json`` and the anonymous local ``quality_ledger.jsonl``."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from samcloud.assistant.quality.common import knowledge_dir, project_hash
from samcloud.assistant.quality.model import Scorecard, headline_scores, weighted_score

LOGGER = logging.getLogger(__name__)

LEDGER_NAME = "quality_ledger.jsonl"
MAX_RUNS = 50
_LOCK = threading.Lock()
_SCOPE = re.compile(r"[^A-Za-z0-9_.-]+")
# per-check score change (0..1) below which a check counts as unchanged in ``improved`` / ``regressed``
CHECK_CHANGE_TOLERANCE = 1e-3


def ledger_path() -> Path:
    try:
        from samcloud.assistant.knowledge.paths import ledger_path as _ledger_path

        return Path(_ledger_path())
    except Exception:  # noqa: BLE001
        return knowledge_dir() / LEDGER_NAME


def quality_report_path(project_dir: Path | str, scope: str) -> Path:
    return Path(project_dir) / "reports" / f"ai_quality_{_SCOPE.sub('_', str(scope)) or 'level'}.json"


def _card(value: Any) -> Scorecard:
    if isinstance(value, Scorecard):
        return value
    if isinstance(value, dict):
        return Scorecard.from_dict(value)
    raise TypeError(f"not a scorecard: {type(value).__name__}")


def _scalar(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _ledger_extra(extra: dict[str, Any] | None) -> dict[str, Any]:
    """Only small numbers / flags / short identifiers go into the shared ledger (never paths, names or free text)."""
    safe: dict[str, Any] = {}
    for key, value in (extra or {}).items():
        if _scalar(value):
            safe[str(key)[:40]] = value
        elif isinstance(value, str) and len(value) <= 40 and re.fullmatch(r"[A-Za-z0-9_.:+-]*", value):
            safe[str(key)[:40]] = value
        elif isinstance(value, (list, tuple)) and len(value) <= 20 and all(
                isinstance(item, str) and len(item) <= 60 and re.fullmatch(r"[A-Za-z0-9_.:+-]*", item) for item in value):
            safe[str(key)[:40]] = list(value)
    return safe


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def read_runs(project_dir: Path | str, scope: str) -> list[dict[str, Any]]:
    """The recorded runs of a level (oldest first); [] when none."""
    try:
        data = json.loads(quality_report_path(project_dir, scope).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    runs = data.get("runs") if isinstance(data, dict) else data
    return [item for item in runs or [] if isinstance(item, dict)]


def _shared_checks(before: Scorecard, after: Scorecard) -> tuple[list, list] | None:
    """The checks evaluated in both runs (``after`` with the baseline weights), or None when both runs evaluated the
    same checks with the same weights (then the scorecards compare as they are)."""
    old = {check.id: check for check in before.checks if not check.skipped}
    new = {check.id: check for check in after.checks if not check.skipped}
    if old and old.keys() == new.keys() and all(check.weight == new[key].weight for key, check in old.items()):
        return None
    baseline, current = [], []
    for key, check in old.items():
        if key in new:
            baseline.append(check)
            current.append(replace(new[key], weight=check.weight))
    return baseline, current


def comparison_scores(before: Scorecard, after: Scorecard) -> tuple[float, float]:
    """Score both runs on shared measurements using the baseline weights, including export checks."""
    shared = _shared_checks(before, after)
    if shared is None:
        return before.score, after.score
    return weighted_score(shared[0]), weighted_score(shared[1])


def comparison_headlines(before: Scorecard, after: Scorecard) -> dict[str, float | None]:
    """``realism_before`` / ``realism_after`` / ``hygiene_before`` / ``hygiene_after`` (rounded) on the same shared
    checks and baseline weights as :func:`comparison_scores`: a check skipped in one run counts in neither."""
    shared = _shared_checks(before, after)
    if shared is None:
        first = {"realism": before.realism, "hygiene": before.hygiene}
        second = {"realism": after.realism, "hygiene": after.hygiene}
    else:
        first, second = headline_scores(shared[0]), headline_scores(shared[1])

    def rounded(value: Any) -> float | None:
        return None if value is None else round(float(value), 2)

    return {
        "realism_before": rounded(first["realism"]), "realism_after": rounded(second["realism"]),
        "hygiene_before": rounded(first["hygiene"]), "hygiene_after": rounded(second["hygiene"]),
    }


def comparison_fields(before: Scorecard, after: Scorecard) -> dict[str, Any]:
    """Scores, headlines and the improved / regressed checks of two runs, all on the checks evaluated in both."""
    score_before, score_after = comparison_scores(before, after)
    previous = {check.id: check.score for check in before.checks if not check.skipped}
    shared = [check for check in after.checks if not check.skipped and check.id in previous]
    return {
        "score_before": round(score_before, 2), "score_after": round(score_after, 2),
        "delta": round(score_after - score_before, 2),
        **comparison_headlines(before, after),
        "improved": [c.id for c in shared if c.score > previous[c.id] + CHECK_CHANGE_TOLERANCE],
        "regressed": [c.id for c in shared if c.score < previous[c.id] - CHECK_CHANGE_TOLERANCE],
    }


def record_scorecards(project_dir: Path | str, scope: str, *, kind: str, before: Scorecard, after: Scorecard,
                      provider: str, model: str, extra: dict | None = None) -> dict:
    """Append one run (both scorecards, the delta, provider / model, ``extra``) to ``reports/ai_quality_<scope>.json``
    (newest last, at most 50 runs) and one anonymous line to the local ledger (project hash, kind, scores, per-check
    scores, provider / model, scalar ``extra`` values).  Returns the run record.  File errors are logged, never raised."""
    first, second = _card(before), _card(after)
    kind = "outdoor" if str(kind or "").strip().lower() == "outdoor" else "indoor"
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    run = {
        "time": now, "kind": kind, "scope": str(scope), "provider": str(provider or ""), "model": str(model or ""),
        **comparison_fields(first, second),  # incl. realism / hygiene before + after on the shared checks
        "failing_after": [c.id for c in second.failing()],
        "incomplete": sorted({*first.incomplete, *second.incomplete}),  # cut off by the time limit: not compared
        "before": first.to_dict(), "after": second.to_dict(), "extra": dict(extra or {}),
    }
    try:
        with _LOCK:
            runs = read_runs(project_dir, scope)
            runs.append(run)
            _write_json(quality_report_path(project_dir, scope), {"version": first.version, "runs": runs[-MAX_RUNS:]})
    except (OSError, TypeError, ValueError) as error:
        LOGGER.warning("quality report not written: %s", error)
    line = {
        "time": now, "project_hash": project_hash(project_dir), "kind": kind, "scope": _SCOPE.sub("_", str(scope))[:20],
        "provider": str(provider or "")[:40], "model": str(model or "")[:80], "version": second.version,
        "score_before": run["score_before"], "score_after": run["score_after"], "delta": run["delta"],
        "realism_before": run["realism_before"], "realism_after": run["realism_after"],
        "hygiene_before": run["hygiene_before"], "hygiene_after": run["hygiene_after"],
        "checks_before": {c.id: round(c.score, 3) for c in first.checks if not c.skipped},
        "checks_after": {c.id: round(c.score, 3) for c in second.checks if not c.skipped},
        "failing_after": run["failing_after"], "extra": _ledger_extra(extra),
    }
    try:
        path = ledger_path()
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError as error:
        LOGGER.warning("quality ledger not written: %s", error)
    return run


def read_ledger(kind: str | None = None, *, limit: int = 200) -> list[dict[str, Any]]:
    """The newest ``limit`` ledger lines (optionally of one kind), oldest first; unreadable lines are skipped."""
    try:
        lines = ledger_path().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for text in lines:
        try:
            row = json.loads(text)
        except ValueError:
            continue
        if isinstance(row, dict) and (kind is None or row.get("kind") == kind):
            rows.append(row)
    return rows[-limit:]


__all__ = ["LEDGER_NAME", "ledger_path", "quality_report_path", "read_ledger", "read_runs", "record_scorecards"]
