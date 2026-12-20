# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Metric registry of the benchmark harness.

The harness measures a fixed base set (scorecard, point fit, element counts, run time).  Later metrics (photo
realism, ...) register themselves here without changing the harness::

    from samcloud.bench.registry import register_metric

    @register_metric("photo_realism", direction="higher", tolerance=0.02, guard=True)
    def photo_realism(ctx) -> float:
        return ...

:func:`collect_metrics` calls every registered function once per benchmark run and returns the numeric values plus
the comparison metadata stored in the report.  A failing metric never fails the run: the error is recorded in the
returned notes and the metric is omitted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

DIRECTIONS = ("higher", "lower")


@dataclass(frozen=True)
class MetricSpec:
    """Comparison metadata of one metric: which direction is better, its tolerance and whether it guards."""

    name: str
    direction: str = "higher"  # "higher" | "lower"
    tolerance: float = 0.0
    guard: bool = False
    relative: bool = False  # tolerance is a share of the reference value (e.g. counts: 0.10 = 10 % drop)
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "tolerance": float(self.tolerance),
            "guard": bool(self.guard),
            "relative": bool(self.relative),
            "label": self.label or self.name,
        }


@dataclass(frozen=True)
class _Entry:
    func: Callable[[Any], Any]
    specs: tuple[MetricSpec, ...]
    kind: str | None = None


_REGISTRY: dict[str, _Entry] = {}


def register_metric(
    name: str,
    *,
    direction: str = "higher",
    tolerance: float = 0.0,
    guard: bool = False,
    relative: bool = False,
    label: str = "",
    kind: str | None = None,
) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
    """Register a ``ctx -> number`` metric (decorator).  ``kind`` limits it to ``"indoor"`` or ``"drone"``."""
    if not str(name or "").strip():
        raise ValueError("metric name must not be empty")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, not {direction!r}")
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    spec = MetricSpec(
        str(name),
        direction,
        float(tolerance),
        bool(guard),
        bool(relative),
        str(label or name),
    )

    def decorator(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
        _REGISTRY[f"metric:{spec.name}"] = _Entry(func, (spec,), kind)
        return func

    return decorator


def register_group(
    specs: list[MetricSpec] | tuple[MetricSpec, ...], *, kind: str | None = None
) -> Callable[[Callable[[Any], dict[str, Any]]], Callable[[Any], dict[str, Any]]]:
    """Register one function that computes several metrics at once (``ctx -> {name: value}``)."""
    declared = tuple(specs)
    if not declared:
        raise ValueError("a metric group needs at least one spec")
    for spec in declared:
        if spec.direction not in DIRECTIONS:
            raise ValueError(
                f"direction must be one of {DIRECTIONS}, not {spec.direction!r}"
            )

    def decorator(
        func: Callable[[Any], dict[str, Any]],
    ) -> Callable[[Any], dict[str, Any]]:
        qualname = getattr(func, "__qualname__", "group")
        _REGISTRY[f"group:{func.__module__}.{qualname}"] = _Entry(func, declared, kind)
        return func

    return decorator


def collect_metrics(
    ctx: Any, *, kind: str | None = None
) -> tuple[dict[str, float], dict[str, dict[str, Any]], list[str]]:
    """Run every registered metric for ``kind``; returns ``(values, specs, notes)``.  Never raises."""
    values: dict[str, float] = {}
    specs: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    for key, entry in list(_REGISTRY.items()):
        if entry.kind is not None and kind is not None and entry.kind != kind:
            continue
        try:
            result = entry.func(ctx)
        except Exception as error:  # noqa: BLE001 - one broken later metric must not fail the benchmark
            notes.append(
                f"metric {entry.specs[0].name} failed: {type(error).__name__}: {error}"
            )
            LOGGER.debug("bench metric failed", exc_info=True)
            continue
        if isinstance(result, dict):
            for spec in entry.specs:
                if spec.name in result:
                    value = _number(result[spec.name])
                    if value is not None:
                        values[spec.name] = value
                        specs[spec.name] = spec.to_dict()
        else:
            spec = entry.specs[0]
            value = _number(result)
            if value is not None:
                values[spec.name] = value
                specs[spec.name] = spec.to_dict()
    return values, specs, notes


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def registered_specs() -> dict[str, dict[str, Any]]:
    """Metadata of every registered metric (for tooling / tests)."""
    result: dict[str, dict[str, Any]] = {}
    for entry in _REGISTRY.values():
        for spec in entry.specs:
            result[spec.name] = spec.to_dict()
    return result


def clear_registry() -> None:
    """Drop every registered metric (tests only)."""
    _REGISTRY.clear()


__all__ = [
    "DIRECTIONS",
    "MetricSpec",
    "clear_registry",
    "collect_metrics",
    "register_group",
    "register_metric",
    "registered_specs",
]
