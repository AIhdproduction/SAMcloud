# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Attempts per target: the model may try several variants for one wall, object or room; the best one is applied.

The model decides what the best solution is, with few barriers; SAMcloud measures every variant on a COPY of the
turn's model and gives concrete feedback:

* ``attempt_variant`` (an extra tool of every provider): ``target`` (element or room id), ``scope`` (``element`` |
  ``room``), ``ops`` (the edit ops of the variant, the same as the edit tools), optionally ``self_check`` (the model's
  own verdict ``better`` | ``same`` | ``worse`` with its reason and numbers from its own measurements: element_fit,
  rerender_check, depth evidence, a sandbox script) and ``finish`` (apply the best variant now).
* **Measurement** (:meth:`Attempts.measure`, nothing is applied): the ops' own limits (an op that refuses = veto with its
  message), the hard vetoes (furniture overlapping furniture / walls, window coverage, standing furniture on the floor,
  and every hard check of the quality score that falls), the photo realism of the touched elements (the score guard's
  realism, put back after the measurement), the depth evidence (:mod:`samcloud.assistant.review_depth`) and the
  quality score (when the guard has one).  Local score = realism gain + depth gain + score gain / 100.
* **Feedback**: a vetoed / worse variant gets the check, the numbers and the views; the answer always says "Find the
  best solution for <target>. You have k of N attempts left. Last attempt: ... Best so far: ..." (compact for a small
  context window).
* **Apply**: on ``finish``, when the attempts of the target are used up, or at the end of the turn
  (:meth:`Attempts.finish_turn`), the best variant (positive local score, no veto) is applied through the normal edit
  dispatch of the turn (QA gate, edit history, score guard, undo).  Without a good variant the model stays as it was.
* **Pools**: ``review_attempts_element`` (3) / ``review_attempts_room`` (5) variants per target and
  ``review_attempts_total`` (40) per review; the tool's calls use the ``attempt`` pool of the tool budget, never the
  exploration budget; the hard cap of the turn and the review's time limit stay.
* **Report** (``attempts``): per target the variants, the best values, the reasons of the dropped ones, the model's own
  verdict and whether it disagreed strongly with the measurement.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from typing import Any

LOGGER = logging.getLogger(__name__)

TOOL = "attempt_variant"
PER_ELEMENT = 3
PER_ROOM = 5
HARD_OPS = ("add_stair", "set_stair", "add_custom_element")  # as many variants as a room
TOTAL = 40
MAX_OPS = 12
OVERLAP_M2 = 0.02  # furniture footprint overlap (m2) that counts as a hard overlap
DISAGREE = 0.05  # |local score| beyond which an opposite self-check verdict counts as a strong disagreement


@dataclass
class Variant:
    number: int
    ops: list[dict[str, Any]]
    score: float | None = None
    veto: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    feedback: str = ""
    self_check: dict[str, Any] = field(default_factory=dict)
    disagreement: bool = False
    after: Any = field(default=None, repr=False, compare=False)  # The measured copy (for the sheet)

    def summary(self) -> str:
        if self.veto:
            return f"variant {self.number}: vetoed ({self.veto})"
        return f"variant {self.number}: local score {self.score:+.3f} ({self.feedback})"

    def to_dict(self) -> dict[str, Any]:
        return {"variant": self.number, "ops": [op.get("op") for op in self.ops], "score": self.score,
                "veto": self.veto, "metrics": self.metrics, "feedback": self.feedback, "self_check": self.self_check,
                "disagreement": self.disagreement}


@dataclass
class Target:
    key: str
    scope: str
    limit: int
    variants: list[Variant] = field(default_factory=list)
    applied: int | None = None  # number of the applied variant
    status: str = "open"  # open | applied | kept_start | refused

    def best(self) -> Variant | None:
        good = [item for item in self.variants if not item.veto and item.score is not None and item.score > 0]
        return max(good, key=lambda item: item.score) if good else None

    def left(self) -> int:
        return max(0, self.limit - len(self.variants))


def variant_ops(value: Any) -> list[dict[str, Any]]:
    """Decode a complete variant or reject it before measuring or applying any part of it."""
    from samcloud.assistant.tools import object_argument

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("Send ops as a JSON array of {op, target, params} objects.") from None
    if not isinstance(value, list) or len(value) > MAX_OPS:
        raise ValueError(f"Send at most {MAX_OPS} ops in one JSON array.")
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, dict) or not isinstance(item.get("op"), str) or not item["op"].strip():
            raise ValueError(f"ops[{index}] needs an op name and a params object.")
        params = dict(object_argument(item.get("params", {}), f"ops[{index}].params"))
        nested = params.pop("target", None)
        if nested and item.get("target") and nested != item["target"]:
            raise ValueError(f"Conflicting targets in ops[{index}]. Give target once, alongside op.")
        row = {**item, "params": params}
        if nested:
            row["target"] = nested
        result.append(row)
    return result


class Attempts:
    """The variants of one review (see the module doc).  ``domain`` gives ``new_proposal(plan)``; ``guard`` (optional)
    the realism, the quality score and the hard vetoes; ``depth`` (optional) a DepthJudge."""

    def __init__(self, domain: Any, settings: Any = None, *, guard: Any = None, depth: Any = None,
                 compact: bool = False) -> None:
        self.domain = domain
        self.guard = guard
        self.depth = depth
        self.compact = bool(compact)
        self.enabled = bool(getattr(settings, "review_attempts", True))
        self.per_element = max(1, int(getattr(settings, "review_attempts_element", PER_ELEMENT) or PER_ELEMENT))
        self.per_room = max(1, int(getattr(settings, "review_attempts_room", PER_ROOM) or PER_ROOM))
        self.total = max(0, int(getattr(settings, "review_attempts_total", TOTAL) or 0))
        self.used = 0
        self.targets: dict[str, Target] = {}

    # ------------------------------------------------------------------------------------------------ the tool
    def tool_spec(self, lean: bool = False) -> dict[str, Any]:
        op = {"type": "object", "properties": {"op": {"type": "string"}, "target": {"type": "string"},
                                               "params": {"type": "object"}}, "required": ["op"]}
        return {"name": TOOL,
                "description": (f"Try a variant for one target (element: up to {self.per_element}, room: up to "
                                f"{self.per_room} variants) WITHOUT applying it: SAMcloud measures it on a copy "
                                "(photos, depth maps, points, hard limits, score) and answers with the numbers. Try "
                                "again with a better variant, then finish=true applies the best one (also applied "
                                "when the attempts are used up or the turn ends). A decided target cannot be retried. "
                                "Add self_check with your own verdict and numbers."),
                "parameters": {"type": "object", "properties": {
                    "target": {"type": "string", "description": "Element or room id (or a name for a new element)."},
                    "scope": {"type": "string", "enum": ["element", "room"]},
                    "ops": {"type": "array", "items": op, "maxItems": MAX_OPS},
                    "self_check": {"type": "object", "properties": {
                        "verdict": {"type": "string", "enum": ["better", "same", "worse"]},
                        "reason": {"type": "string"}, "numbers": {"type": "object"}}},
                    "finish": {"type": "boolean"}}, "required": ["target"]}} | (
                {"description": "Try a variant for a target on a copy (measured, not applied); finish=true applies the "
                                "best."} if lean else {})

    def _target(self, key: str, scope: str, ops: list[dict[str, Any]] = ()) -> Target:
        scope = "room" if scope == "room" else "element"
        name = f"{scope}:{key}"
        if name not in self.targets:
            self.targets[name] = Target(name, scope, self.per_room if scope == "room" else self.per_element)
        if any(op["op"] in HARD_OPS for op in ops):  # a free shape is rarely right at once
            self.targets[name].limit = max(self.targets[name].limit, self.per_room)
        return self.targets[name]

    def prompt(self, target: Target, last: Variant | None) -> str:
        """The short instruction of the next attempt (the same for local and cloud models; compact for small ones)."""
        best = target.best()
        name = target.key.split(":", 1)[1]
        if self.compact:
            return (f"Best solution for {name}: {target.left()}/{target.limit} attempts left. Last: "
                    f"{last.summary() if last else '-'}. Best: {best.summary() if best else 'none (start state)'}.")
        return (f"Find the best solution for {name}. You have {target.left()} of {target.limit} attempts left. "
                f"Last attempt: {last.summary() if last else 'none'}. Best variant so far: "
                f"{best.summary() if best else 'none - the start state stays'}.")

    def handler(self, ctx: Any, call: Any) -> Any:
        from samcloud.assistant.tools import ToolResult

        arguments = call.arguments if isinstance(call.arguments, dict) else {}
        payload = self.attempt(ctx, arguments)
        images = self._sheets(ctx, payload)
        return ToolResult(json.dumps(payload, ensure_ascii=False, default=str), images, not payload.get("ok", True),
                          None if payload.get("ok", True) else "assistant.agent.tool_failed")

    def _sheets(self, ctx: Any, payload: dict[str, Any]) -> list[bytes]:
        """The comparison sheet (photo | before | after | overlay) of the variant just measured."""
        variant = getattr(self, "_last", None)
        self._last = None
        if variant is None or variant.after is None:
            return []
        rows = [{"id": key, "before": None, "after": None} for key in (variant.metrics.get("touched") or [])]
        deltas = dict(variant.metrics.get("photo_realism") or {})
        try:
            from samcloud.assistant import review_visual

            holder = review_visual.holder_for_ctx(ctx)
            scores = review_visual.element_scores(holder) if holder is not None else {}
            for row in rows:  # before = the measured state of the turn's model, after = before + the measured delta
                before = scores.get(row["id"])
                row["before"] = before
                if before is not None and row["id"] in deltas:
                    row["after"] = float(before) + float(deltas[row["id"]])
            from samcloud.assistant.review_sheets import sheets_for_models

            images, notes = sheets_for_models(ctx, ctx.proposal.plan, variant.after, rows,
                                              label=f"variant{variant.number}", max_images=1)
        except Exception as error:  # noqa: BLE001 - the numbers stay
            LOGGER.info("attempts: comparison sheet failed (%s)", type(error).__name__)
            return []
        finally:
            variant.after = None  # the copy is not kept
        if notes:
            payload["sheets"] = notes
        return images

    def attempt(self, ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "error": "attempts are switched off (review_attempts)"}
        key = str(arguments.get("target") or "").strip()
        if not key:
            return {"ok": False, "error": "target is missing"}
        try:
            ops = variant_ops(arguments.get("ops", []))
        except ValueError as error:
            return {"ok": False, "error": str(error), "hint": "Correct all ops. No attempt was used."}
        target = self._target(key, str(arguments.get("scope") or "element"), ops)
        if not ops:  # finish without a new variant: apply the best one
            if target.variants:
                return self.apply_best(ctx, target)
            return {"ok": False, "error": "give the ops of a variant"}
        if target.status != "open":
            return {"ok": False, "error": f"{target.key} is decided ({target.status}).",
                    "hint": "Inspect the current element with element_details. Use check_edit for a new correction."}
        if target.left() <= 0 or self.used >= self.total:
            result = self.apply_best(ctx, target)
            result["note"] = ("no attempts left for this target" if target.left() <= 0 else
                              "the attempt pool of this review is used up") + "; " + str(result.get("note") or "")
            return result
        self.used += 1
        variant = Variant(len(target.variants) + 1, copy.deepcopy(ops))
        self.measure(ctx, variant)
        self._last = variant if not variant.veto.startswith("op ") else None
        check = arguments.get("self_check") if isinstance(arguments.get("self_check"), dict) else {}
        if check:
            variant.self_check = {"verdict": str(check.get("verdict") or ""), "reason": str(check.get("reason") or "")[:300],
                                  "numbers": check.get("numbers") if isinstance(check.get("numbers"), dict) else {}}
            measured = -1.0 if variant.veto else float(variant.score or 0.0)
            verdict = variant.self_check["verdict"]
            variant.disagreement = bool((verdict == "better" and measured < -DISAGREE)
                                        or (verdict == "worse" and measured > DISAGREE)
                                        or (verdict == "better" and variant.veto))
        target.variants.append(variant)
        result: dict[str, Any] = {"ok": True, "variant": variant.number, "measured": variant.metrics,
                                  "local_score": variant.score, "veto": variant.veto or None,
                                  "feedback": variant.feedback, "attempts_left": target.left()}
        if variant.disagreement:
            result["self_check_note"] = "your own verdict disagrees with SAMcloud's measurement (noted in the report)"
        if arguments.get("finish") or target.left() <= 0 or self.used >= self.total:
            applied = self.apply_best(ctx, target)
            result.update({key: value for key, value in applied.items() if key != "ok"})
        result["prompt"] = self.prompt(target, variant)
        return result

    # --------------------------------------------------------------------------------------------- measurement
    def measure(self, ctx: Any, variant: Variant) -> None:
        """Apply the variant on a copy of the turn's model and measure it (sets score / veto / metrics / feedback)."""
        from samcloud.assistant.edits import EditError

        base = ctx.proposal.plan
        try:
            proposal = self.domain.new_proposal(base)
            changes = []
            for op in variant.ops:
                params = dict(op.get("params") or {})
                changes += proposal.apply({"op": str(op.get("op") or ""), "target": op.get("target"), "params": params},
                                          cloud=_cloud(ctx))
        except EditError as error:
            variant.veto = f"op refused: {error.message}"[:240]
            variant.feedback = variant.veto
            return
        except Exception as error:  # noqa: BLE001 - a broken variant is a veto with its reason
            variant.veto = f"op failed: {type(error).__name__}"
            variant.feedback = variant.veto
            return
        after = proposal.plan
        variant.after = after
        touched = sorted({str(change.element_id) for change in changes if getattr(change, "change", "") != "deleted"})
        metrics: dict[str, Any] = {"touched": touched}
        notes: list[str] = []
        veto = self._overlaps(after, touched)
        if not veto and self.guard is not None:
            try:
                hard = self.guard._hard_vetoes(set(touched), base, after)
            except Exception:  # noqa: BLE001 - no extra hard limits
                hard = {}
            if hard:
                element, why = next(iter(sorted(hard.items())))
                veto = f"hard limit at {element}: {why}"
        score = 0.0
        realism = getattr(self.guard, "realism", None) if self.guard is not None else None
        if realism is not None and touched:
            try:
                before_scores = dict(realism.scores(base) or {})
                after_scores = dict(realism.scores(after) or {})
                realism.scores(base)  # the measured state follows the turn's model again
                deltas = {key: round(after_scores[key] - before_scores.get(key, 0.0), 3) for key in touched
                          if key in after_scores}
                if deltas:
                    metrics["photo_realism"] = deltas
                    score += sum(deltas.values()) / len(deltas)
                    notes.append("photo " + ", ".join(f"{key} {value:+.2f}" for key, value in deltas.items()))
            except Exception as error:  # noqa: BLE001 - measured without realism
                LOGGER.info("attempts: realism unavailable (%s)", type(error).__name__)
        if self.depth is not None and getattr(self.depth, "available", False) and touched:
            rows = {}
            for key in touched:
                row = self.depth.compare(base, after, key)
                rows[key] = {name: row.get(name) for name in ("verdict", "before", "after", "views")}
                if row.get("after") is not None:
                    score += float(row["after"]) - float(row["before"] if row.get("before") is not None else 0.5)
                if row.get("verdict") == "worse" and not veto:
                    veto = f"depth evidence of {key} got worse ({row.get('why')})"
            metrics["depth"] = rows
            notes.append("depth " + ", ".join(f"{key} {value['before']}->{value['after']} ({value['views']} views)"
                                              for key, value in rows.items()))
        if self.guard is not None and getattr(self.guard, "active", False) and callable(getattr(self.guard, "score",
                                                                                                 None)):
            try:
                from samcloud.assistant.score_guard import HARD_CHECKS, guard_score, regressions

                card = self.guard.score(after)
                current = self.guard.current
                if card is not None and current is not None:
                    delta = (guard_score(card) or 0.0) - (guard_score(current) or 0.0)
                    metrics["score_delta"] = round(delta, 2)
                    score += delta / 100.0
                    notes.append(f"score {delta:+.2f}")
                    hard = [item for item in regressions(current, card) if item.check_id in HARD_CHECKS]
                    if hard and not veto:
                        veto = f"hard check {hard[0].check_id} fell to {hard[0].after:.2f}"
            except Exception as error:  # noqa: BLE001 - measured without the score
                LOGGER.info("attempts: score unavailable (%s)", type(error).__name__)
        variant.metrics = metrics
        variant.score = round(score, 4)
        variant.veto = veto
        variant.feedback = (f"vetoed: {veto}; " if veto else "") + ("; ".join(notes) or "no measurement of the change")
        if not veto and score <= 0:
            variant.feedback = "not better: " + variant.feedback

    @staticmethod
    def _overlaps(plan: Any, touched: list[str]) -> str:
        """Hard overlap of a touched furniture item with other furniture or a wall band (plan geometry)."""
        furniture = {str(item.id): item for item in getattr(plan, "furniture", None) or []}
        if not any(key in furniture for key in touched):
            return ""
        try:
            from shapely.geometry import Polygon

            from samcloud.assistant.edits import wall_band
        except Exception:  # noqa: BLE001 - no geometry check
            return ""
        upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
        area = OVERLAP_M2 * upm * upm
        for key in touched:
            item = furniture.get(key)
            if item is None or len(item.footprint or []) < 3:
                continue
            polygon = Polygon(item.footprint).buffer(0)
            for other_id, other in furniture.items():
                if other_id == key or len(other.footprint or []) < 3:
                    continue
                if polygon.intersection(Polygon(other.footprint).buffer(0)).area > area:
                    return f"furniture_overlap: {key} overlaps {other_id}"
            if str(getattr(item, "mounting", "") or "") == "wall":
                continue
            for wall in getattr(plan, "walls", None) or []:
                if polygon.intersection(wall_band(wall, upm)).area > area:
                    return f"furniture_clear_of_walls: {key} cuts into wall {wall.id}"
        return ""

    # --------------------------------------------------------------------------------------------------- apply
    def apply_best(self, ctx: Any, target: Target) -> dict[str, Any]:
        """Apply the best variant of ``target`` through the turn's edit dispatch (QA, history, score guard)."""
        if target.status != "open":
            return {"ok": True, "decided": target.status, "applied_variant": target.applied}
        best = target.best()
        if best is None:
            target.status = "kept_start"
            return {"ok": True, "decided": "kept_start", "note": "no variant was better: the start state stays"}
        from samcloud.assistant.providers.base import ToolCall
        from samcloud.assistant.tools import dispatch

        errors = []
        for index, op in enumerate(best.ops):
            arguments = dict(op.get("params") or {})
            if op.get("target") not in (None, ""):
                arguments["target"] = str(op["target"])
            arguments.setdefault("reason", f"best of {len(target.variants)} variants for {target.key} "
                                           f"(local score {best.score:+.3f})")
            result = dispatch(ctx, ToolCall(f"attempt-{target.key}-{best.number}-{index}", str(op.get("op")), arguments))
            if result.error:
                errors.append(str(result.content)[:200])
        if errors:
            target.status = "refused"
            return {"ok": False, "decided": "refused", "error": "; ".join(errors)[:400]}
        target.status, target.applied = "applied", best.number
        return {"ok": True, "decided": "applied", "applied_variant": best.number,
                "note": f"variant {best.number} applied (local score {best.score:+.3f}); it goes through the QA and "
                        "the score guard like every edit"}

    def finish_turn(self, ctx: Any) -> None:
        """The open targets of a turn: their best variant is applied before the turn's QA."""
        for target in self.targets.values():
            if target.status == "open" and target.variants:
                try:
                    self.apply_best(ctx, target)
                except Exception as error:  # noqa: BLE001 - one target never breaks the turn
                    LOGGER.info("attempts: best variant of %s not applied (%s)", target.key, type(error).__name__)

    def report(self) -> list[dict[str, Any]]:
        rows = []
        for target in self.targets.values():
            best = target.best()
            rows.append({"target": target.key, "scope": target.scope, "attempts": len(target.variants),
                         "limit": target.limit, "status": target.status, "applied_variant": target.applied,
                         "best": None if best is None else {"variant": best.number, "score": best.score,
                                                            "metrics": best.metrics},
                         "dropped": [{"variant": item.number, "why": item.veto or item.feedback}
                                     for item in target.variants if best is None or item.number != best.number],
                         "self_checks": [{"variant": item.number, **item.self_check, "disagreement": item.disagreement}
                                         for item in target.variants if item.self_check],
                         "disagreements": sum(1 for item in target.variants if item.disagreement)})
        return rows


def _cloud(ctx: Any) -> Any:
    getter = getattr(ctx, "cloud_or_none", None)
    try:
        return getter() if callable(getter) else None
    except Exception:  # noqa: BLE001 - no cloud
        return None


__all__ = ["TOOL", "Attempts", "Target", "Variant"]
