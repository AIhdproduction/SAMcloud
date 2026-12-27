# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Apply mode "Auto" of the DXF / IFC chat: a proposal that passed the QA is applied when it is measurably better.

:func:`decide` measures the proposal on a copy (nothing on disk changes):

* **hygiene** and **point-cloud realism**: the quality scorecard (:func:`samcloud.assistant.quality.compute_scorecard`
  with ``photos=False``) of the proposal's base and of the proposal's model, compared over the checks judged in both
  (:func:`samcloud.assistant.score_guard.paired_scores`, per headline group);
* **photo realism**: the project's realism state (:func:`samcloud.assistant.visual.realism.state_for`, created once
  and cached per project / scope) measured again incrementally for the changed elements
  (:func:`samcloud.assistant.review_visual.rerender_check`, the shared state is restored afterwards).  Without photos /
  depth maps only the scorecard values count.

Rule: apply when nothing gets worse (no headline value falls by more than its tolerance) AND either the realism is
better (photo or point-cloud realism) or the wish is an explicit cosmetic one -- rename a room / label, change a type /
class, delete an element -- which is classified deterministically from the edit operations (:func:`wish_kind`), never
by asking a model.  Otherwise the proposal stays pending and :class:`AutoVerdict` says why, with the numbers.

Nothing here raises: a measurement that fails is left out (and an unmeasurable non-cosmetic proposal stays pending).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

LOGGER = logging.getLogger(__name__)

SCORE_TOLERANCE = 0.01  # points (0..100) a scorecard headline may fall before it counts as a regression
SCORE_GAIN = 0.01  # points the point-cloud realism must rise to count as better
PHOTO_TOLERANCE = 0.05  # points (0..100) of the photo realism (rounded to 2 digits by the re-measurement)
PHOTO_GAIN = 0.05

RENAME_OPS = frozenset({"rename_room", "rename_rooms_bulk", "set_label", "rename_element", "set_room_name", "set_name"})
TYPE_OPS = frozenset({"set_furniture_class", "set_opening_kind", "set_pavement_kind", "convert_tree_to_shrub",
                      "convert_fence_to_site_wall", "convert_site_wall_to_fence", "set_type", "set_class"})
TEXT_OPS = frozenset({"set_text", "set_note"})
WISH_RENAME, WISH_DELETE, WISH_TYPE, WISH_TEXT, WISH_COSMETIC = "rename", "delete", "type", "text", "cosmetic"

APPLY_BETTER, APPLY_COSMETIC = "better", "cosmetic"
KEEP_REGRESSION, KEEP_NOT_BETTER, KEEP_UNMEASURED = "regression", "not_better", "unmeasured"

METRICS = ("realism_photo", "realism", "hygiene")


def _op_name(op: Any) -> str:
    if isinstance(op, dict):
        return str(op.get("op") or "")
    return str(getattr(op, "op", "") or "")


def op_wish(name: str) -> str | None:
    """The cosmetic wish class of one edit operation (``rename`` / ``delete`` / ``type`` / ``text``), else None."""
    name = str(name or "")
    if name in RENAME_OPS:
        return WISH_RENAME
    if name.startswith("delete_"):
        return WISH_DELETE
    if name in TYPE_OPS:
        return WISH_TYPE
    if name in TEXT_OPS:
        return WISH_TEXT
    return None


def wish_kind(ops: Iterable[Any]) -> str | None:
    """The explicit cosmetic wish carried out by ``ops``: ``"rename"`` / ``"delete"`` / ``"type"`` / ``"text"`` when every
    op is of that class, ``"cosmetic"`` for a mix of those classes, None when any op changes geometry (or no op)."""
    kinds = [op_wish(_op_name(op)) for op in list(ops or [])]
    if not kinds or any(kind is None for kind in kinds):
        return None
    unique = set(kinds)
    return kinds[0] if len(unique) == 1 else WISH_COSMETIC


@dataclass
class AutoVerdict:
    """Outcome of :func:`decide`: ``apply`` and why (``reason``), the wish class and the measured numbers.

    ``metrics``: ``{"realism_photo" | "realism" | "hygiene": [before, after]}`` (0..100, only the measured ones);
    ``regressions``: the names of the values that fell."""

    apply: bool
    reason: str
    wish: str | None = None
    metrics: dict[str, list[float]] = field(default_factory=dict)
    regressions: list[str] = field(default_factory=list)
    seconds: float = 0.0
    applied: bool = False  # set by the service once the history stored it
    edit_id: str | None = None
    note: str = ""  # e.g. why the history refused it

    def to_dict(self) -> dict[str, Any]:
        return {"apply": bool(self.apply), "reason": self.reason, "wish": self.wish,
                "metrics": {key: [round(float(a), 2), round(float(b), 2)] for key, (a, b) in self.metrics.items()},
                "regressions": list(self.regressions), "seconds": round(float(self.seconds), 2),
                "applied": bool(self.applied), "edit_id": self.edit_id, "note": self.note, "text": self.text()}

    def numbers(self) -> str:
        """``"photo realism 71.2 → 72.0 · hygiene 88.0 → 88.0"`` in the UI language."""
        from samcloud.app.i18n import t

        parts = []
        for key in METRICS:
            pair = self.metrics.get(key)
            if pair is None:
                continue
            parts.append(t("assistant.auto.metric_line", name=t(f"assistant.auto.metric.{key}"),
                           before=f"{float(pair[0]):.1f}", after=f"{float(pair[1]):.1f}"))
        return " · ".join(parts) if parts else t("assistant.auto.no_numbers")

    def text(self) -> str:
        """The answer-box line: what Auto did and why, with the numbers."""
        from samcloud.app.i18n import t

        numbers = self.numbers()
        if self.apply and self.applied:
            key = "assistant.auto.applied_better" if self.reason == APPLY_BETTER else "assistant.auto.applied_cosmetic"
            return t(key, numbers=numbers, wish=t(f"assistant.auto.wish.{self.wish or WISH_COSMETIC}"))
        if self.apply and not self.applied:
            return t("assistant.auto.kept_failed", numbers=numbers, reason=self.note or "-")
        if self.reason == KEEP_REGRESSION:
            names = ", ".join(t(f"assistant.auto.metric.{name}") for name in self.regressions)
            return t("assistant.auto.kept_regression", names=names, numbers=numbers)
        if self.reason == KEEP_UNMEASURED:
            return t("assistant.auto.kept_unmeasured")
        return t("assistant.auto.kept_not_better", numbers=numbers)


# ------------------------------------------------------------------------------------------------- measurements
def scorecard(project: Path, level_id: str, kind: str, model: Any) -> Any:
    """The quality scorecard of ``model`` without touching photos (None when the quality package fails)."""
    try:
        from samcloud.assistant.quality import compute_scorecard

        return compute_scorecard(project, level_id, kind=kind, plan=model, photos=False)
    except Exception as error:  # noqa: BLE001 - no scorecard: only the photo realism counts
        LOGGER.info("assistant auto: scorecard unavailable (%s)", type(error).__name__)
        return None


def photo_realism(project: Path, level_id: str, kind: str, base: Any, model: Any,
                  changed_ids: Iterable[str]) -> tuple[float, float] | None:
    """(before, after) photo realism 0..100 of the changed elements' re-measurement, None without photos."""
    try:
        from samcloud.assistant import review_visual
        from samcloud.assistant.visual import realism

        kind = "outdoor" if str(kind) == "outdoor" else "indoor"
        with review_visual.LOCK:
            holder = realism.state_for(project, kind, review_visual.realism_scope(kind, level_id), create=True)
            if holder is None or not getattr(holder.state, "views", None):
                return None
            if base is not None:
                holder.update(base)
            check = review_visual.rerender_check(holder, model, list(changed_ids or []))
        before = (check.get("headline_before") or {}).get("realism")
        after = (check.get("headline_after") or {}).get("realism")
        if before is None or after is None:
            return None
        return float(before), float(after)
    except Exception as error:  # noqa: BLE001 - no photos: hygiene + point checks only
        LOGGER.info("assistant auto: photo realism unavailable (%s)", type(error).__name__)
        return None


def changed_ids_of(proposal: Any) -> list[str]:
    ids: list[str] = []
    for change in list(getattr(proposal, "changes", None) or []):
        element_id = change.get("element_id") if isinstance(change, dict) else getattr(change, "element_id", None)
        if element_id not in (None, "") and str(element_id) not in ids:
            ids.append(str(element_id))
    for op in list(getattr(proposal, "ops", None) or []):
        target = op.get("target") if isinstance(op, dict) else getattr(op, "target", None)
        if target not in (None, "") and str(target) not in ids:
            ids.append(str(target))
    return ids


# ---------------------------------------------------------------------------------------------------- decision
def judge(metrics: dict[str, tuple[float, float]], wish: str | None) -> AutoVerdict:
    """The rule on measured numbers (see the module doc)."""
    regressions = []
    for name in METRICS:
        pair = metrics.get(name)
        if pair is None:
            continue
        tolerance = PHOTO_TOLERANCE if name == "realism_photo" else SCORE_TOLERANCE
        if float(pair[1]) < float(pair[0]) - tolerance:
            regressions.append(name)
    stored = {key: [float(a), float(b)] for key, (a, b) in metrics.items()}
    if regressions:
        return AutoVerdict(False, KEEP_REGRESSION, wish, stored, regressions)
    photo, points = metrics.get("realism_photo"), metrics.get("realism")
    better = (photo is not None and float(photo[1]) > float(photo[0]) + PHOTO_GAIN) or \
             (points is not None and float(points[1]) > float(points[0]) + SCORE_GAIN)
    if better:
        return AutoVerdict(True, APPLY_BETTER, wish, stored)
    if wish is not None:
        return AutoVerdict(True, APPLY_COSMETIC, wish, stored)
    if not metrics:
        return AutoVerdict(False, KEEP_UNMEASURED, wish, stored)
    return AutoVerdict(False, KEEP_NOT_BETTER, wish, stored)


def decide(project: Path | str, level_id: str, kind: str, proposal: Any) -> AutoVerdict:
    """Measure ``proposal`` (base vs. edited model, on copies) and apply the Auto rule.  Never raises."""
    started = time.monotonic()
    project = Path(project)
    kind = "outdoor" if str(kind or "") == "outdoor" else "indoor"
    ops = list(getattr(proposal, "ops", None) or [])
    wish = wish_kind(ops)
    metrics: dict[str, tuple[float, float]] = {}
    try:
        from samcloud.assistant.score_guard import paired_scores

        base = getattr(proposal, "base", None)
        model = getattr(proposal, "plan", None)
        before_card = scorecard(project, level_id, kind, base)
        after_card = scorecard(project, level_id, kind, model)
        if before_card is not None and after_card is not None:
            for name in ("realism", "hygiene"):
                pair = paired_scores(before_card, after_card, name)
                if pair is not None:
                    metrics[name] = (float(pair[0]), float(pair[1]))
        photo = photo_realism(project, level_id, kind, base, model, changed_ids_of(proposal))
        if photo is not None:
            metrics["realism_photo"] = photo
    except Exception as error:  # noqa: BLE001 - judged on what was measured
        LOGGER.info("assistant auto: measurement incomplete (%s)", type(error).__name__)
    verdict = judge(metrics, wish)
    verdict.seconds = time.monotonic() - started
    LOGGER.info("assistant auto: %s (%s) in %.1f s %s", "apply" if verdict.apply else "keep", verdict.reason,
                verdict.seconds, {key: [round(a, 2), round(b, 2)] for key, (a, b) in metrics.items()})
    return verdict


__all__ = ["APPLY_BETTER", "APPLY_COSMETIC", "AutoVerdict", "KEEP_NOT_BETTER", "KEEP_REGRESSION", "KEEP_UNMEASURED",
           "changed_ids_of", "decide", "judge", "op_wish", "photo_realism", "scorecard", "wish_kind"]
