# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Data model of the quality score ("Pruefsumme"): one :class:`Check` per rule, a weighted :class:`Scorecard`.

A check that cannot be evaluated (no data for it, e.g. no IFC export yet) is ``skipped``: it is listed, but it does not
count in the score.  A check that crashed scores 0 with ``details`` starting with ``"error:"``.

Version 2 (P1c, 2026-12-02): besides the weighted total the scorecard carries two headline values, ``realism`` (checks
against the point cloud and the photos) and ``hygiene`` (formal checks), each 0..100 over its evaluated checks (``None``
when a group has none).  The total stays for backwards compatibility; the score guard gates on both headlines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

SCORECARD_VERSION = "2"
MAX_ELEMENT_IDS = 60


@dataclass
class Check:
    id: str  # stable, e.g. "indoor.room_floor_closed"
    title_de: str
    title_en: str
    weight: float  # importance
    score: float  # 0..1 (1 = fully good)
    passed: bool
    details: str  # short, English, for the agent
    element_ids: list[str] = field(default_factory=list)  # offending elements (plan/scene ids)
    # compatible extensions
    skipped: bool = False  # not evaluable (no data): listed, but not counted in the score
    metrics: dict[str, Any] = field(default_factory=dict)  # small numbers behind the score (JSON-safe)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title_de": self.title_de, "title_en": self.title_en, "weight": float(self.weight),
            "score": round(float(self.score), 4), "passed": bool(self.passed), "details": self.details,
            "element_ids": [str(item) for item in self.element_ids[:MAX_ELEMENT_IDS]], "skipped": bool(self.skipped),
            "metrics": _json_safe(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Check":
        return cls(
            id=str(data.get("id", "")), title_de=str(data.get("title_de", "")), title_en=str(data.get("title_en", "")),
            weight=float(data.get("weight", 0.0) or 0.0), score=float(data.get("score", 0.0) or 0.0),
            passed=bool(data.get("passed", False)), details=str(data.get("details", "")),
            element_ids=[str(item) for item in data.get("element_ids") or []], skipped=bool(data.get("skipped", False)),
            metrics=dict(data.get("metrics") or {}),
        )


@dataclass
class Scorecard:
    kind: str  # "indoor" | "outdoor"
    scope: str
    score: float  # 0..100 weighted
    checks: list[Check]
    seconds: float
    # compatible extensions
    version: str = SCORECARD_VERSION
    notes: list[str] = field(default_factory=list)  # e.g. "the DXF export is older than the model"
    realism: float | None = None  # 0..100 over the evaluated realism checks (None: none evaluated)
    hygiene: float | None = None  # 0..100 over the evaluated hygiene checks

    def __post_init__(self) -> None:
        if self.realism is None and self.hygiene is None and self.checks:
            heads = headline_scores(self.checks)
            self.realism, self.hygiene = heads["realism"], heads["hygiene"]

    @property
    def incomplete(self) -> list[str]:
        """The checks the time budget cut off: unknown, neither good nor a loss."""
        return [item.id for item in self.checks if item.skipped and item.metrics.get("unfinished")]

    def headlines(self) -> dict[str, float | None]:
        return {"realism": self.realism, "hygiene": self.hygiene}

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "scope": self.scope, "score": round(float(self.score), 2), "seconds": round(float(self.seconds), 3),
            "realism": None if self.realism is None else round(float(self.realism), 2),
            "hygiene": None if self.hygiene is None else round(float(self.hygiene), 2),
            "version": self.version, "passed": sum(1 for item in self.checks if item.passed and not item.skipped),
            "failed": sum(1 for item in self.checks if not item.passed and not item.skipped),
            "skipped": sum(1 for item in self.checks if item.skipped), "notes": list(self.notes),
            "incomplete": self.incomplete,
            "checks": [item.to_dict() for item in self.checks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scorecard":
        checks = [Check.from_dict(item) for item in data.get("checks") or []]
        heads = headline_scores(checks)
        return cls(
            kind=str(data.get("kind", "")), scope=str(data.get("scope", "")), score=float(data.get("score", 0.0) or 0.0),
            checks=checks, seconds=float(data.get("seconds", 0.0) or 0.0),
            version=str(data.get("version", SCORECARD_VERSION)), notes=[str(item) for item in data.get("notes") or []],
            realism=_optional(data.get("realism"), heads["realism"]), hygiene=_optional(data.get("hygiene"), heads["hygiene"]),
        )

    def failing(self) -> list[Check]:
        """The evaluated checks that did not pass, the costliest first (weight x missing score)."""
        items = [item for item in self.checks if not item.passed and not item.skipped]
        return sorted(items, key=lambda item: (-(item.weight * (1.0 - item.score)), item.id))

    def check(self, check_id: str) -> Check | None:
        return next((item for item in self.checks if item.id == check_id), None)

    def summary_lines(self, *, limit: int = 12, max_ids: int = 8) -> list[str]:
        """Short English lines of the failing checks ("id (score): details [ids]") for a prompt."""
        lines: list[str] = []
        for item in self.failing()[:limit]:
            ids = ", ".join(item.element_ids[:max_ids])
            more = len(item.element_ids) - max_ids
            if more > 0:
                ids += f" (+{more} more)"
            lines.append(f"{item.id} ({item.score:.2f}): {item.details}" + (f" [{ids}]" if ids else ""))
        return lines


def weighted_score(checks: list[Check]) -> float:
    """0..100 from the evaluated checks (skipped ones do not count); 100 when nothing could be evaluated."""
    total = sum(max(float(item.weight), 0.0) for item in checks if not item.skipped)
    if total <= 0.0:
        return 100.0
    value = sum(max(float(item.weight), 0.0) * clamp01(item.score) for item in checks if not item.skipped)
    return 100.0 * value / total


def group_score(checks: list[Check], group: str) -> float | None:
    """0..100 over the evaluated checks of one headline group (``None`` when the group has none)."""
    from samcloud.assistant.quality.specs import group_of

    members = [item for item in checks if not item.skipped and group_of(item.id) == group]
    total = sum(max(float(item.weight), 0.0) for item in members)
    if not members or total <= 0.0:
        return None
    return 100.0 * sum(max(float(item.weight), 0.0) * clamp01(item.score) for item in members) / total


def headline_scores(checks: list[Check]) -> dict[str, float | None]:
    """``{"realism": .., "hygiene": ..}`` of a check list (see :func:`group_score`)."""
    return {"realism": group_score(checks, "realism"), "hygiene": group_score(checks, "hygiene")}


def _optional(value: Any, fallback: float | None) -> float | None:
    if value is None:
        return fallback
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if math.isfinite(number) else fallback


def clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return min(1.0, max(0.0, number))


def _json_safe(value: Any, depth: int = 0) -> Any:
    if depth > 7:  # v2 findings: metrics -> findings -> item -> bbox -> axis -> number
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item, depth + 1) for key, item in list(value.items())[:40]}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth + 1) for item in list(value)[:40]]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return None
    return round(number, 4)


__all__ = ["Check", "MAX_ELEMENT_IDS", "SCORECARD_VERSION", "Scorecard", "clamp01", "group_score", "headline_scores",
           "weighted_score"]
