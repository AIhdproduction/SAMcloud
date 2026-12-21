# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``snap_report.json``: one entry per element plus summary counts per type."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from samcloud.cad_snap.match import SnapDecision

REPORT_NAME = "snap_report.json"


def summarise(decisions: Iterable[SnapDecision]) -> dict[str, Any]:
    by_type: dict[str, dict[str, Any]] = defaultdict(lambda: {"elements": 0, "snapped": 0, "reasons": Counter(), "shifts_m": []})
    for item in decisions:
        entry = by_type[item.type]
        entry["elements"] += 1
        entry["reasons"][item.reason] += 1
        if item.snapped:
            entry["snapped"] += 1
            entry["shifts_m"].append(abs(item.shift_m))
    summary: dict[str, Any] = {}
    for name, entry in sorted(by_type.items()):
        shifts = np.asarray(entry["shifts_m"], dtype=float)
        summary[name] = {
            "elements": entry["elements"], "snapped": entry["snapped"], "reasons": dict(entry["reasons"]),
            "abs_shift_m_median": round(float(np.median(shifts)), 4) if len(shifts) else None,
            "abs_shift_m_p90": round(float(np.percentile(shifts, 90)), 4) if len(shifts) else None,
            "abs_shift_m_max": round(float(shifts.max()), 4) if len(shifts) else None,
        }
    return summary


def build_report(decisions: list[SnapDecision], *, mode: str, lines_info: dict[str, Any], status: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode, "status": status,
        "lines": lines_info, "summary": summarise(decisions), "elements": [item.to_report() for item in decisions], **(extra or {}),
    }


def write_report(report: dict[str, Any], directory: Path | str) -> Path:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    path = target / REPORT_NAME
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(report, indent=1, default=_json_default), encoding="utf-8")
    temporary.replace(path)
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
