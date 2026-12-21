# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``check_edit``: a dry run of edits before they are submitted (a read-only tool of every provider).

The model gives the edit ops it plans (the same op objects as ``attempt_variant``: ``{"op", "target", "params"}``).
SAMcloud applies them on a COPY of the turn's model (the turn's earlier edits included) and runs the same gates an
applied edit meets:

* the ops' own limits (an op that refuses -> its message),
* the QA gate of the domain (CAD / BIM rules, IFC export) on the copy -- the gate that rejected whole turns before,
* the hard vetoes, the photo realism of the touched elements, the depth evidence and the score-guard estimate
  (:meth:`samcloud.assistant.attempts.Attempts.measure` -- the attempt loop's measurement, nothing applied),
* the evidence rule: an edit declared as ``photo`` / ``mixed`` without a photo measurement of its target in this turn
  is not counted as photo evidence.

The answer is a verdict ``pass`` | ``fail`` | ``risky`` with the reasons (check, before / after, what would pass).
Nothing is applied and nothing counts against the attempts of a target.  The calls use the attempt pool of the tool
budget (:mod:`samcloud.assistant.tool_budget`), never the exploration budget.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from samcloud.assistant.attempts import MAX_OPS, variant_ops

LOGGER = logging.getLogger(__name__)

TOOL = "check_edit"
MAX_QA_RUNS = 12  # QA gate runs of check_edit per review (an outdoor QA exports the IFC: tens of seconds each)


class CheckEditTool:
    """The ``check_edit`` tool of one review: ``attempts`` (optional) measures, the domain QA gates."""

    def __init__(self, attempts: Any = None, *, qa: bool = True, max_qa: int = MAX_QA_RUNS) -> None:
        self.attempts = attempts
        self.qa = bool(qa)
        self.max_qa = max(0, int(max_qa))
        self.qa_runs = 0
        self.calls = 0
        self.verdicts: dict[str, int] = {}

    def spec(self, lean: bool = False) -> dict[str, Any]:
        op = {"type": "object", "properties": {"op": {"type": "string"}, "target": {"type": "string"},
                                               "params": {"type": "object"}}, "required": ["op"]}
        description = ("Dry run BEFORE a risky edit (delete, move, rebuild, many edits): SAMcloud applies the ops on a "
                       "copy and runs the QA gate, the hard vetoes, photo / depth evidence and the score estimate. "
                       "Answers pass / risky / fail with the reasons and what would pass. Nothing is applied.")
        if lean:  # a small context window: the same parameters, a short description
            description = "Dry run of edit ops on a copy: pass / fail + reasons."
        return {"name": TOOL, "description": description,
                "parameters": {"type": "object", "properties": {
                    "ops": {"type": "array", "items": op, "minItems": 1, "maxItems": MAX_OPS},
                    "evidence": {"type": "string", "enum": ["photo", "points", "mixed"]},
                    "qa": {"type": "boolean", "description": "run the QA gate too (default true; slower)"}},
                    "required": ["ops"]}}

    def handler(self, ctx: Any, call: Any) -> Any:
        from samcloud.assistant.tools import ToolResult, compact

        arguments = call.arguments if isinstance(call.arguments, dict) else {}
        payload = self.check(ctx, arguments)
        return ToolResult(json.dumps(compact(payload, digits=3, max_list=16), ensure_ascii=False, default=str), [],
                          bool(payload.get("error")), "assistant.agent.tool_failed" if payload.get("error") else None)

    # --------------------------------------------------------------------------------------------- the check
    def check(self, ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        """The verdict of the ops in ``arguments`` on a copy of the turn's model (see the module doc)."""
        self.calls += 1
        try:
            ops = variant_ops(arguments.get("ops", []))
        except ValueError as error:
            return {"error": str(error), "hint": "Send the complete array with target alongside op and params."}
        if not ops:
            return {"error": "check_edit needs ops: [{op, target, params}]"}
        domain = getattr(ctx, "domain", None)
        reasons: list[dict[str, Any]] = []
        measured: dict[str, Any] = {}
        # 1. the ops on a copy (their own limits)
        trial, refused = self._trial(ctx, domain, ops)
        if refused:
            reasons.append({"check": "op_refused", "detail": refused,
                            "what_would_pass": "use the listed ops with valid parameters / an existing target"})
            return self._verdict("fail", reasons, measured)
        # 2. measurement: hard vetoes, photo realism, depth, score estimate (the attempt loop's measurement)
        if self.attempts is not None:
            try:
                from samcloud.assistant.attempts import Variant

                variant = Variant(0, ops)
                self.attempts.measure(ctx, variant)
                measured = dict(variant.metrics or {})
                measured["local_score"] = variant.score
                if variant.veto:
                    check = "hard_veto"
                    text = variant.veto.lower()
                    if "depth" in text:
                        check = "depth_veto"
                    elif "score" in text or "hard check" in text:
                        check = "score_guard"
                    reasons.append({"check": check, "detail": variant.veto,
                                    "what_would_pass": _veto_hint(check)})
                for key, delta in (measured.get("photo_realism") or {}).items():
                    if float(delta) < -0.03:
                        reasons.append({"check": "photo_veto", "detail": f"photo realism of {key} {delta:+.2f}",
                                        "before": None, "after": delta,
                                        "what_would_pass": "an edit that matches the photos better (rerender_check)"})
                if float(measured.get("score_delta") or 0.0) < -0.05:
                    reasons.append({"check": "score_guard", "detail": f"quality score {measured['score_delta']:+.2f}",
                                    "what_would_pass": "an edit that does not lower a quality check"})
            except Exception as error:  # noqa: BLE001 - checked without the measurement
                LOGGER.info("check_edit: measurement failed (%s)", type(error).__name__)
                measured["measurement"] = f"not available ({type(error).__name__})"
        # 3. the QA gate on the copy (the gate that rejects whole turns)
        if (self.qa and bool(arguments.get("qa", True)) and trial is not None and domain is not None
                and self.qa_runs >= self.max_qa):
            measured["qa"] = {"ok": None, "summary": f"QA gate not run: the {self.max_qa} QA runs of check_edit in "
                                                     "this review are used up (the real gate still runs at the end of "
                                                     "the turn)"}
        elif self.qa and bool(arguments.get("qa", True)) and trial is not None and domain is not None:
            self.qa_runs += 1
            qa = self._qa(ctx, domain, trial)
            if qa is not None:
                measured["qa"] = {"ok": bool(qa.ok), "summary": str(getattr(qa, "summary", "") or "")[:200]}
                if not qa.ok:
                    from samcloud.assistant.rejections import qa_feedback

                    for row in qa_feedback(qa.new_findings or [], limit=4):
                        reasons.append({"check": f"qa:{row['check']}", "detail": row["subject"],
                                        "before": row["before"], "after": row["after"],
                                        "what_would_pass": row["what_would_pass"]})
        # 4. the evidence rule
        declared = str(arguments.get("evidence") or "")
        if declared in ("photo", "mixed"):
            views = dict(getattr(ctx, "photo_tool_views", None) or {})
            unmeasured = sorted({str(op.get("target")) for op in ops if op.get("target") and
                                 int(views.get(str(op.get("target")), 0) or 0) < 2})
            if unmeasured:
                reasons.append({"check": "not_checked", "detail": f"no photo measurement of {', '.join(unmeasured)}",
                                "what_would_pass": "measure them with photo_evidence first, or declare evidence points"})
        hard = {"op_refused", "hard_veto", "depth_veto", "score_guard"}
        if any(row["check"] in hard or str(row["check"]).startswith("qa:") for row in reasons):
            return self._verdict("fail", reasons, measured)
        if reasons:
            return self._verdict("risky", reasons, measured)
        return self._verdict("pass", reasons, measured)

    def _verdict(self, verdict: str, reasons: list[dict[str, Any]], measured: dict[str, Any]) -> dict[str, Any]:
        self.verdicts[verdict] = self.verdicts.get(verdict, 0) + 1
        note = {"pass": "the edit would pass the gates: apply it with the edit tools",
                "risky": "it passes the hard gates, but see the reasons before applying it",
                "fail": "it would be rejected: change it as the reasons say (nothing was applied)"}[verdict]
        return {"verdict": verdict, "reasons": reasons, "measured": measured, "note": note}

    @staticmethod
    def _trial(ctx: Any, domain: Any, ops: list[dict[str, Any]]) -> tuple[Any, str]:
        """A copy of the turn's model with its earlier edits and ``ops`` applied: (proposal, "") or (None, why)."""
        from samcloud.assistant.edits import EditError

        if domain is None:
            return None, ""
        base = getattr(ctx, "plan", None)
        cloud = None
        try:
            cloud = ctx.cloud_or_none()
        except Exception:  # noqa: BLE001
            cloud = None
        try:
            trial = domain.new_proposal(base)
            for item in list(getattr(ctx.proposal, "ops", None) or []):
                trial.apply(item, cloud=cloud, replay=True)
            for op in ops:
                trial.apply({"op": str(op.get("op")), "target": op.get("target"),
                             "params": dict(op.get("params") or {})}, cloud=cloud)
        except EditError as error:
            return None, str(error.message)[:240]
        except Exception as error:  # noqa: BLE001
            return None, f"{type(error).__name__}: {str(error)[:160]}"
        return trial, ""

    @staticmethod
    def _qa(ctx: Any, domain: Any, trial: Any) -> Any:
        try:
            from samcloud.assistant.agent import QA_DIRNAME, _domain_qa
            from samcloud.assistant.paths import assistant_dir

            work = assistant_dir(ctx.project, ctx.level_id) / QA_DIRNAME / "check_edit"
            return _domain_qa(domain, trial, getattr(ctx, "plan", None), work)
        except Exception as error:  # noqa: BLE001 - no QA verdict
            LOGGER.info("check_edit: QA not run (%s)", type(error).__name__)
            return None


def _veto_hint(check: str) -> str:
    return {"depth_veto": "keep the surface where the depth maps see it (probe_mismatch shows the offset); do not "
                          "delete what the depth maps confirm",
            "score_guard": "an edit that keeps every hard quality check",
            "hard_veto": "no overlap with other elements, openings inside their wall"}.get(check, "change the edit")


__all__ = ["CheckEditTool", "TOOL"]
