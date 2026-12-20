# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Compare two benchmark reports and judge the candidate.

Every metric carries a direction (``higher`` / ``lower`` better) and a tolerance.  A regression is a guard metric
that got worse by more than its tolerance: wall face support at 20 cm, furniture IoU, furniture items without points,
kitchen coverage, the scorecard total, the drone building fit and the DXF counts of windows / fences / curbs (not
more than 10 % lower).  The verdict is ``WORSE`` if any guard regressed, else ``BETTER`` if a guard improved beyond
tolerance, else ``EQUAL``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SPEC = {
    "direction": "higher",
    "tolerance": 0.0,
    "guard": False,
    "relative": False,
    "label": "",
}


@dataclass
class Row:
    name: str
    a: float | None
    b: float | None
    delta: float | None
    direction: str
    tolerance: float
    guard: bool
    relative: bool
    status: str  # "better" | "worse" | "equal" | "missing"


@dataclass
class Comparison:
    rows: list[Row]
    verdict: str
    regressions: list[Row]
    improvements: list[Row]

    def label_of(self, row: Row) -> str:
        return row.name


def load_report(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


_KNOWN_SPECS: dict[str, dict[str, Any]] | None = None


def _known_specs() -> dict[str, dict[str, Any]]:
    """Directions/tolerances of the optional metric groups, used when a report omits ``metric_specs``.

    Imported lazily; a missing module never breaks a comparison.
    """
    global _KNOWN_SPECS
    if _KNOWN_SPECS is not None:
        return _KNOWN_SPECS
    known: dict[str, dict[str, Any]] = {}
    try:
        from samcloud.bench import (
            metrics_cleanliness,
            metrics_completeness,
            metrics_gt,
            metrics_wall_sharpness,
        )

        for module in (
            metrics_completeness,
            metrics_cleanliness,
            metrics_gt,
            metrics_wall_sharpness,
        ):
            for spec in getattr(module, "SPECS", ()) or ():
                known[spec.name] = spec.to_dict()
    except Exception:  # noqa: BLE001 - a missing optional group must not break compare
        known = {}
    _KNOWN_SPECS = known
    return known


def _specs(*reports: dict[str, Any]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {
        name: {**DEFAULT_SPEC, **spec} for name, spec in _known_specs().items()
    }
    for report in reports:
        for name, spec in (report.get("metric_specs") or {}).items():
            merged.setdefault(str(name), dict(DEFAULT_SPEC))
            merged[str(name)].update(
                {
                    key: value
                    for key, value in (spec or {}).items()
                    if key in DEFAULT_SPEC
                }
            )
    return merged


def _judge(a: float, b: float, spec: dict[str, Any]) -> tuple[float, str]:
    direction = str(spec.get("direction") or "higher")
    tolerance = float(spec.get("tolerance") or 0.0)
    relative = bool(spec.get("relative"))
    change = (b - a) if direction == "higher" else (a - b)
    if relative:
        if abs(a) > 1e-12:
            change /= abs(a)
        else:
            change = 0.0 if b == a else (1.0 if change > 0 else -1.0)
    if change > tolerance:
        return change, "better"
    if change < -tolerance:
        return change, "worse"
    return change, "equal"


def compare_reports(reference: dict[str, Any], candidate: dict[str, Any]) -> Comparison:
    """Compare ``candidate`` against ``reference`` (both report dicts)."""
    metrics_a = {
        str(key): float(value)
        for key, value in (reference.get("metrics") or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    metrics_b = {
        str(key): float(value)
        for key, value in (candidate.get("metrics") or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    specs = _specs(reference, candidate)
    rows: list[Row] = []
    for name in sorted(set(metrics_a) | set(metrics_b)):
        spec = dict(DEFAULT_SPEC)
        spec.update(specs.get(name, {}))
        a, b = metrics_a.get(name), metrics_b.get(name)
        if a is None or b is None:
            rows.append(
                Row(
                    name,
                    a,
                    b,
                    None,
                    str(spec["direction"]),
                    float(spec["tolerance"]),
                    bool(spec["guard"]),
                    bool(spec["relative"]),
                    "missing",
                )
            )
            continue
        delta, status = _judge(a, b, spec)
        rows.append(
            Row(
                name,
                a,
                b,
                delta,
                str(spec["direction"]),
                float(spec["tolerance"]),
                bool(spec["guard"]),
                bool(spec["relative"]),
                status,
            )
        )
    rows.sort(key=lambda row: (not row.guard, row.name))
    regressions = [row for row in rows if row.guard and row.status == "worse"]
    improvements = [row for row in rows if row.guard and row.status == "better"]
    if regressions:
        verdict = "WORSE"
    elif improvements:
        verdict = "BETTER"
    else:
        verdict = "EQUAL"
    return Comparison(rows, verdict, regressions, improvements)


def _format_value(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_table(comparison: Comparison) -> str:
    lines = [
        f"{'metric':52s} {'A':>10s} {'B':>10s} {'delta':>9s} {'dir':>6s} {'tol':>6s} G  status"
    ]
    for row in comparison.rows:
        tolerance = (
            f"{row.tolerance * 100:.0f}%" if row.relative else f"{row.tolerance:.3f}"
        )
        lines.append(
            f"{row.name[:52]:52s} {_format_value(row.a):>10s} {_format_value(row.b):>10s} "
            f"{('n/a' if row.delta is None else f'{row.delta:+.3f}'):>9s} {row.direction:>6s} "
            f"{tolerance:>6s} {'G' if row.guard else ' '}  {row.status}"
        )
    return "\n".join(lines)


def _detail(row: Row) -> str:
    return (
        f"{row.name} {_format_value(row.a)} -> {_format_value(row.b)} "
        f"(delta {row.delta:+.3f}, tol {row.tolerance:g}{' relative' if row.relative else ''})"
    )


def verdict_line(comparison: Comparison) -> str:
    if comparison.verdict == "WORSE":
        return (
            "VERDICT: WORSE (regressions: "
            + "; ".join(_detail(row) for row in comparison.regressions)
            + ")"
        )
    if comparison.verdict == "BETTER":
        return (
            "VERDICT: BETTER (improvements: "
            + "; ".join(_detail(row) for row in comparison.improvements)
            + ")"
        )
    return "VERDICT: EQUAL"


def compare_paths(reference: Path | str, candidate: Path | str) -> Comparison:
    return compare_reports(load_report(reference), load_report(candidate))


__all__ = [
    "Comparison",
    "Row",
    "compare_paths",
    "compare_reports",
    "format_table",
    "load_report",
    "verdict_line",
]
