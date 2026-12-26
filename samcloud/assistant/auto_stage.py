# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Auto stage of the review: proven scripts run first, without an LLM.

The long-term goal: the review runs without AI for the known cases; the AI is only needed for new or unclear ones.
Scripts of the learned-tools library (:mod:`samcloud.assistant.learned_tools`) go candidate -> trusted -> **auto**
(:func:`~samcloud.assistant.learned_tools.auto_rule`: trusted, proven on >= 3 projects, >= 80 % accepted edits, no
hard-veto violation; demoted again after a hard veto, two runs that were taken back or a falling acceptance).

:func:`run_auto_stage` runs in the ``ai_review`` step of the drone chain and of the indoor workflow (through
:func:`samcloud.dxf.ai_review.run_review_step`, BEFORE the AI review and also when no provider is configured or
``--ai-review 0``).  Per auto script whose trigger fires (:func:`~samcloud.assistant.learned_tools.trigger_matches`:
one of its checks fails / one of its element types is in the model):

1. the script runs in the sandbox on the JSON snapshot of the model (the same snapshot the AI's scripts get);
2. its edits go through the normal edit dispatch on a proposal (the ops' own limits, required reason);
3. the QA gate of the domain (CAD / BIM rules, IFC export);
4. the score guard rule: no hard check may fall, the score may not fall (:func:`default_judge`, the quality scorecard
   without photos), the depth evidence of the touched elements may not get worse, and with a measured photo state the
   photo realism may not fall -- an auto edit that makes things worse is taken back (never stored);
5. a passing proposal is stored in the edit history with ``source: auto_tool`` (undoable like every edit; a fresh
   review undoes it with the AI review's edits and the stage runs again).

Every run is recorded in the library (per project: accepted / rejected edits, score delta, hard veto, taken back), so
the promotion and the demotion follow the real outcome.  Setting ``review_auto_tools`` (default true) switches the
stage off.  Nothing here raises into the pipeline.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

AUTO_SOURCE = "auto_tool"
SCORE_TOLERANCE = 0.01  # points (0..100) the guard score may fall before an auto edit counts as worse
PHOTO_TOLERANCE = 0.05


def _log(logger: Callable[[str], None] | None, text: str) -> None:
    LOGGER.info(text)
    if logger is not None:
        try:
            logger(text)
        except Exception:  # noqa: BLE001 - logging is cosmetic
            pass


def default_runner(code: str, data: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    """The script in the sandbox (static check first): ``{"ok", "edits", "error"}``."""
    from samcloud.assistant.scripts.checker import check_code
    from samcloud.assistant.scripts.config import load_script_settings
    from samcloud.assistant.scripts.sandbox import SandboxLimits, run_sandboxed

    checked = check_code(code)
    if not getattr(checked, "ok", False):
        return {"ok": False, "edits": [], "error": f"code check failed: {checked.message()}"[:300]}
    settings = load_script_settings()
    limits = SandboxLimits(timeout_s=settings.scripts_timeout_s, memory_mb=settings.scripts_memory_mb,
                           max_output_bytes=settings.scripts_max_output_kb * 1024,
                           max_input_bytes=settings.scripts_max_input_mb * 1024 * 1024)
    outcome = run_sandboxed(code, data, params or {}, limits=limits)
    return {"ok": bool(outcome.ok), "edits": list(outcome.edits or []), "error": outcome.error}


def default_scorer(project: Path, scope: str, kind: str) -> Callable[[Any], Any]:
    from samcloud.assistant import auto_apply

    return lambda model: auto_apply.scorecard(project, scope, kind, model)


def default_judge(project: Path, scope: str, kind: str, settings: Any, scorer: Callable[[Any], Any]
                  ) -> Callable[[Any, Any, list[str], Any], dict[str, Any]]:
    """The score-guard rule of the auto stage: ``judge(base, proposal_model, touched_ids, before_card)`` ->
    ``{"ok", "reason", "score_before", "score_after", "hard_veto"}``."""
    from samcloud.assistant.score_guard import HARD_CHECKS, _cut_hard, guard_score, paired_scores, regressions

    depth = None
    if bool(getattr(settings, "review_depth", True)):
        try:
            from samcloud.assistant.review_depth import judge_for

            depth = judge_for(project, scope, kind, settings)
        except Exception as error:  # noqa: BLE001 - judged without depth
            LOGGER.info("auto stage: depth evidence unavailable (%s)", type(error).__name__)

    def judge(base: Any, model: Any, touched: list[str], before_card: Any) -> dict[str, Any]:
        after_card = scorer(model)
        out: dict[str, Any] = {"ok": True, "reason": "", "hard_veto": False, "score_before": None, "score_after": None,
                               "incomplete": sorted({str(item) for card in (before_card, after_card)
                                                     for item in getattr(card, "incomplete", None) or []})}
        if before_card is not None and after_card is not None:
            before, after = guard_score(before_card), guard_score(after_card)
            if getattr(before_card, "incomplete", None) or getattr(after_card, "incomplete", None):
                before, after = paired_scores(before_card, after_card) or (None, None)  # cut off by time: like with like
            out["score_before"] = None if before is None else round(float(before), 2)
            out["score_after"] = None if after is None else round(float(after), 2)
            hard = [item for item in regressions(before_card, after_card) if item.check_id in HARD_CHECKS]
            if hard:
                out.update(ok=False, hard_veto=True, reason=f"hard check {hard[0].check_id} fell to {hard[0].after:.2f}")
                return out
            if before is not None and after is not None and float(after) < float(before) - SCORE_TOLERANCE:
                out.update(ok=False, reason=f"quality score {float(before):.2f} -> {float(after):.2f}")
                return out
        cut = sorted(_cut_hard(before_card) | _cut_hard(after_card))
        if cut or (before_card is not None and after_card is None):
            out.update(ok=False, unfinished=True, reason="hard checks not evaluated (time limit): " + ", ".join(cut) if cut
                       else "no quality score of the result")
            return out
        if depth is not None and getattr(depth, "available", False):
            for element_id in touched[:24]:
                row = depth.compare(base, model, element_id)
                if row.get("verdict") == "worse":
                    out.update(ok=False, hard_veto=True, reason=f"depth evidence of {element_id} got worse "
                                                                f"({row.get('why')})")
                    return out
        if bool(getattr(settings, "review_visual_flow", True)) and touched:
            try:
                from samcloud.assistant.auto_apply import photo_realism

                photo = photo_realism(project, scope, kind, base, model, touched)
                if photo is not None and float(photo[1]) < float(photo[0]) - PHOTO_TOLERANCE:
                    out.update(ok=False, reason=f"photo realism {photo[0]:.2f} -> {photo[1]:.2f}")
            except Exception as error:  # noqa: BLE001 - judged without photos
                LOGGER.info("auto stage: photo check unavailable (%s)", type(error).__name__)
        return out

    return judge


def _already_applied(history: Any, entry_id: str) -> bool:
    try:
        return any(record.get("source") == AUTO_SOURCE and str(record.get("model")) == str(entry_id)
                   and record.get("status") in ("active", "stale") for record in history.edits())
    except Exception:  # noqa: BLE001
        return False


def run_auto_stage(project: Path | str, scope: str, kind: str, settings: Any = None, *,
                   logger: Callable[[str], None] | None = None, runner: Callable[..., dict[str, Any]] | None = None,
                   scorer: Callable[[Any], Any] | None = None, judge: Callable[..., dict[str, Any]] | None = None,
                   domain: Any = None, library: Any = None, dry_run: bool = False, qa: bool = True) -> dict[str, Any]:
    """The auto stage of one scope (see the module doc).  Returns ``{"status", "tools", "fired", "applied_edits",
    "edit_ids", "runs": [{id, name, status, reason, edits, refused, score_before, score_after}], "seconds"}``;
    status ``off`` | ``none`` | ``ok`` | ``failed``.  ``runner`` / ``scorer`` / ``judge`` / ``domain`` / ``library``
    replace the real parts in tests.  ``dry_run``: everything is measured, nothing is stored (no history entry, no
    library record); ``qa`` False skips the QA gate (only with ``dry_run``)."""
    started = time.monotonic()
    report: dict[str, Any] = {"status": "none", "tools": 0, "fired": 0, "applied_edits": 0, "edit_ids": [],
                              "runs": [], "seconds": 0.0}
    if settings is None:
        try:
            from samcloud.assistant.settings import load_settings

            settings = load_settings()
        except Exception:  # noqa: BLE001
            settings = None
    if not bool(getattr(settings, "review_auto_tools", True)):
        report["status"] = "off"
        return report
    try:
        from samcloud.assistant.learned_tools import STATUS_AUTO, Library, library_dir, trigger_matches

        kind = "outdoor" if str(kind) == "outdoor" else "indoor"
        library = library if library is not None else Library(library_dir(settings)).configure_auto(settings)
        from samcloud.assistant.learned_repo import load_entries

        # samcloud/learned/<kind>/** (this scope only) + the local store; retired entries are never applied
        root = getattr(library, "repo_root", None)
        pool = load_entries(kind, library, root=root) if root is not None else list(library.script_entries(kind))
        entries = [entry for entry in pool if entry.status == STATUS_AUTO]
        report["tools"] = len(entries)
        if not entries:
            return report
        project = Path(project)
        if domain is None:
            from samcloud.assistant.review import _domain

            domain = _domain(project, str(scope), kind)
        available, why = domain.availability()
        if not available:
            report.update(status="none", reason=f"no model ({why})")
            return report
        report["cloud_unreadable"] = domain.cloud_unreadable()
        if report["cloud_unreadable"]:
            _log(logger, "auto stage: WARNING: point cloud not readable, nothing is removed")
        from samcloud.assistant.history import History, HistoryError
        from samcloud.assistant.knowledge.paths import project_hash
        from samcloud.assistant.review_learning import build_snapshot, check_rows

        scorer = scorer or default_scorer(project, str(scope), kind)
        judge = judge or default_judge(project, str(scope), kind, settings, scorer)
        runner = runner or default_runner
        backend = domain.history_backend()
        digest = project_hash(project)
        report["status"] = "ok"
        for entry in entries:
            name = str(entry.definition.get("name") or entry.id)
            row: dict[str, Any] = {"id": entry.id, "name": name, "status": "skipped", "reason": "", "edits": 0,
                                   "refused": 0}
            report["runs"].append(row)
            history = History.load(project, str(scope), backend)
            if not dry_run and _already_applied(history, entry.id):
                row["reason"] = "already applied (undo it or run a fresh review to run it again)"
                continue
            base = domain.load_base()
            before_card = scorer(base)
            failing = check_rows(before_card)
            types = sorted({str(item.get("type") or item.get("kind") or "") for item in domain.element_list(model=base)
                            if isinstance(item, dict)})
            fires, why = trigger_matches(entry.manifest.get("trigger"), failing, types)
            row["trigger"] = why
            if not fires:
                row["reason"] = f"trigger not met: {why}"
                continue
            report["fired"] += 1
            outcome = _run_one(entry, project, str(scope), kind, settings, domain, base, runner, name)
            row.update({key: outcome[key] for key in ("edits", "refused") if key in outcome})
            if outcome.get("error"):
                row.update(status="failed", reason=str(outcome["error"])[:240])
                if not dry_run:  # An entry that throws in a project is retired (no longer applied)
                    library.retire(entry, f"error in a project: {row['reason']}"[:240])
                _record(library, dry_run, entry.id, {"project": digest, "accepted": 0, "rejected": 0, "failed": True,
                                                   "score_delta": None, "hard_veto": False})
                continue
            proposal = outcome.get("proposal")
            if proposal is None or not proposal.summary():
                row["reason"] = outcome.get("why") or "the script proposed no applicable edit"
                _record(library, dry_run, entry.id, {"project": digest, "accepted": 0, "rejected": int(row["refused"]),
                                                   "score_delta": 0.0, "hard_veto": False})
                continue
            if proposal.needs_confirmation():  # removals and large changes: nobody is here to confirm them
                row.update(status="needs_confirmation", changes=len(proposal.summary()),
                           reason="removals or many changes need a confirmation; nothing was applied")
                _record(library, dry_run, entry.id, {"project": digest, "accepted": 0, "rejected": int(row["refused"]),
                                                   "score_delta": None, "hard_veto": False})
                _log(logger, f"auto stage: {name} needs a confirmation, not applied")
                continue
            check = _qa(domain, proposal, base, project, str(scope)) if (qa or not dry_run) else None
            if check is None:
                row["qa"] = "skipped (dry run)"
            if check is not None and not check.ok:
                from samcloud.assistant.prompts import format_findings

                row.update(status="refused", reason=("QA: " + format_findings(check.new_findings or [], limit=3))[:240])
                _record(library, dry_run, entry.id, {"project": digest, "accepted": 0,
                                                   "rejected": len(proposal.summary()), "score_delta": None,
                                                   "hard_veto": False})
                continue
            touched = _touched(proposal)
            verdict = judge(base, proposal.plan, touched, before_card)
            row.update(score_before=verdict.get("score_before"), score_after=verdict.get("score_after"))
            if verdict.get("incomplete"):
                row["incomplete"] = list(verdict["incomplete"])
            delta = None
            if verdict.get("score_before") is not None and verdict.get("score_after") is not None:
                delta = round(float(verdict["score_after"]) - float(verdict["score_before"]), 3)
            row["changes"] = [dict(item) for item in proposal.summary()][:20] if dry_run else len(proposal.summary())
            if dry_run:
                row.update(status="would_apply" if verdict.get("ok") else "would_take_back",
                           reason=str(verdict.get("reason") or why)[:240])
                continue
            if not verdict.get("ok") and verdict.get("unfinished"):  # nobody's fault: the tool stays, nothing is applied
                row.update(status="not_judged", reason=str(verdict.get("reason") or "")[:240])
                _record(library, dry_run, entry.id, {"project": digest, "accepted": 0, "rejected": int(row["refused"]),
                                                   "score_delta": None, "hard_veto": False})
                _log(logger, f"auto stage: {name} not applied ({row['reason']})")
                continue
            if not verdict.get("ok"):
                row.update(status="taken_back", reason=str(verdict.get("reason") or "worse")[:240])
                library.retire(entry, f"made a value worse in a project: {row['reason']}"[:240])
                _record(library, dry_run, entry.id, {"project": digest, "accepted": 0,
                                                   "rejected": len(proposal.summary()), "score_delta": delta,
                                                   "hard_veto": bool(verdict.get("hard_veto")), "taken_back": True})
                _log(logger, f"auto stage: {name} taken back ({row['reason']})")
                continue
            try:
                accepted = history.accept_with_report(proposal, prompt=f"auto stage: {name} ({why})",
                                                      provider=AUTO_SOURCE, model=entry.id, source=AUTO_SOURCE)
            except HistoryError as error:
                row.update(status="refused", reason=f"history: {getattr(error, 'key', '') or error}")
                continue
            row.update(status="applied", edit_id=accepted.edit_id, reason=why)
            report["edit_ids"].append(accepted.edit_id)
            report["applied_edits"] += len(proposal.summary())
            _record(library, dry_run, entry.id, {"project": digest, "accepted": len(proposal.summary()),
                                               "rejected": int(row["refused"]), "score_delta": delta,
                                               "hard_veto": False, "proven": bool(delta is None or delta >= 0.0)})
            _log(logger, f"auto stage: {name} applied {len(proposal.summary())} changes ({why})")
    except Exception as error:  # noqa: BLE001 - the pipeline goes on without the auto stage
        LOGGER.warning("auto stage failed (%s: %s)", type(error).__name__, error)
        report.update(status="failed", reason=f"{type(error).__name__}: {error}"[:300])
    report["seconds"] = round(time.monotonic() - started, 2)
    if report["tools"]:
        _log(logger, f"auto stage: {report['tools']} auto tools, {report['fired']} fired, "
                     f"{report['applied_edits']} changes applied without an LLM ({report['seconds']:.1f} s)")
    return report


def _run_one(entry: Any, project: Path, scope: str, kind: str, settings: Any, domain: Any, base: Any,
             runner: Callable[..., dict[str, Any]], name: str) -> dict[str, Any]:
    """Run one auto script and dispatch its edits on a proposal: ``{"proposal", "edits", "refused", "error"}``."""
    from samcloud.assistant.domains.base import TIER_FULL
    from samcloud.assistant.providers.base import ToolCall
    from samcloud.assistant.review_learning import build_snapshot
    from samcloud.assistant.scripts.api import validate_edits
    from samcloud.assistant.scripts.config import load_script_settings
    from samcloud.assistant.tools import dispatch

    ctx = domain.tool_context(base, settings=settings, tier=TIER_FULL)
    ctx.require_reason = True
    cloud = ctx.cloud_or_none()
    data = build_snapshot(domain, base, kind, scope, cloud=cloud)
    try:
        outcome = runner(str(entry.definition.get("code") or ""), data, {})
    except Exception as error:  # noqa: BLE001
        return {"error": f"script failed: {type(error).__name__}"}
    if not outcome.get("ok"):
        return {"error": str(outcome.get("error") or "script error")}
    edits, warnings = validate_edits(outcome.get("edits") or [], kind,
                                     max_edits=int(getattr(load_script_settings(), "scripts_max_edits", 50) or 50),
                                     default_reason=f"auto tool {name}")
    refused, warnings = len(warnings), list(warnings)
    for index, edit in enumerate(edits):
        params = dict(edit.get("params") or {})
        if edit.get("target") not in (None, ""):
            params["target"] = str(edit["target"])
        params["reason"] = str(edit.get("reason") or f"auto tool {name}")[:300]
        params.setdefault("evidence", "points")
        result = dispatch(ctx, ToolCall(f"auto-{entry.id}-{index}", str(edit["op"]), params))
        if result.error:
            refused += 1
            warnings.append(str(result.content)[:160])
    return {"proposal": ctx.proposal, "edits": len(edits), "refused": refused,
            "why": "; ".join(warnings[:2]) if warnings else ""}


def _record(library: Any, dry_run: bool, entry_id: str, run: dict[str, Any]) -> str:
    """One auto run in the library (nothing in a dry run)."""
    return "" if dry_run else library.record_auto_run(entry_id, run)


def _qa(domain: Any, proposal: Any, base: Any, project: Path, scope: str) -> Any:
    try:
        from samcloud.assistant.agent import QA_DIRNAME, _domain_qa
        from samcloud.assistant.paths import assistant_dir

        return _domain_qa(domain, proposal, base, assistant_dir(project, scope) / QA_DIRNAME)
    except Exception as error:  # noqa: BLE001 - without a QA verdict nothing is applied
        LOGGER.info("auto stage: QA failed (%s)", type(error).__name__)

        class _Failed:
            ok = False
            new_findings = [{"check": "qa_failed", "subject": "auto stage", "detail": type(error).__name__}]

        return _Failed()


def _touched(proposal: Any) -> list[str]:
    ids: list[str] = []
    for change in getattr(proposal, "changes", None) or []:
        element_id = getattr(change, "element_id", None) if not isinstance(change, dict) else change.get("element_id")
        if element_id not in (None, "") and str(element_id) not in ids:
            ids.append(str(element_id))
    return ids


__all__ = ["AUTO_SOURCE", "default_judge", "default_runner", "run_auto_stage"]
