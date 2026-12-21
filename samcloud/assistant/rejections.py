# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Why edits of the automatic review are rejected, grouped by reason, and the feedback / rules made from it.

Sources of one review run (all optional):

* the review log (``reports/<...>.log``: the lines ``[AI review] batch i/n: k changes, m rejected`` and the score-guard
  lines ``turn t: <element> not accepted by its photos - hard limit: <why>`` / ``took back ...``),
* the review report (``reports/ai_review_<scope>.json``: ``photo_vetoed``, ``photo_not_checked``, ``end_gate_undone``,
  ``rejection_log``, ``tool_errors``, ``rejected_edits``).

:func:`analyze` groups the rejections into the categories of :data:`CATEGORIES`:

=================  ======================================================================================
``qa_check``       the QA gate (CAD / BIM rules, IFC export) rejected the turn or dropped edits in the salvage
``photo_veto``     the photo acceptance: the image check of the element did not get better
``depth_veto``     the depth maps contradict the edit (a deleted element they confirm, a surface that got worse)
``score_guard``    a quality check fell: the guard / the end gate took the turn's edits back
=================  ======================================================================================

Tool errors and unverified photo evidence are reported separately as diagnostics.

:func:`markdown_table` writes the table for the report / ``docs/ai_review.md``; :func:`prompt_rules` turns the frequent
reasons into short prompt rules ("avoid X because Y"); :func:`qa_feedback` gives a rejected QA turn concrete feedback
(which check, before / after, what would pass).  Pure functions, no I/O except :func:`analyze_files`.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

CATEGORIES = ("qa_check", "photo_veto", "depth_veto", "score_guard", "history")
DIAGNOSTICS = ("schema_error", "not_checked")
TITLES = {
    "qa_check": "QA gate (CAD / BIM rules)",
    "history": "edit history refused the change",
    "photo_veto": "photo veto (image check not better)",
    "depth_veto": "depth veto (depth maps contradict the edit)",
    "score_guard": "score guard (a quality check fell)",
    "schema_error": "tool errors",
    "not_checked": "photo evidence not checked",
}

_BATCH = re.compile(r"batch (?P<label>[\w.]+)/\d+: (?P<changes>\d+) changes(?P<applied> applied)?, (?P<rejected>\d+) rejected")
_VETO = re.compile(r"score guard: (?P<turn>turn \d+|[\w ]+?): (?P<element>\S+) not accepted by its photos - (?P<why>.+)$")
_TOOK_BACK = re.compile(r"score guard: (?P<turn>turn \d+): took back (?P<what>.+?) - (?P<check>[\w.]+) \(")
_END_TAKEN = re.compile(r"score guard: (?P<turn>turn \d+) taken back at the end \(open regression: (?P<check>[\w.]+)")
_OP_IN_WHY = re.compile(r"\b(delete|deleted|moved|set|convert|merge|offset)\w*", re.I)

# what would pass, per QA rule family (substring of the rule / check name) -- generic for every project
QA_HINTS = {
    "flush": "keep pavement / terrain joints flush (no lip > 0.10 m): move the edge onto the measured ground instead",
    "terrain": "terrain must stay one closed TIN under the edit: no hole, no spike, keep it under buildings",
    "opening": "windows / doors must stay inside their wall face and in the facade plane",
    "curb": "a curb needs a continuous axis on its points and a step to the road; do not cut it into stubs",
    "tree": "trees need a trunk position, crown and height within the plausible range",
    "ids": "keep the IFC classes / properties of the element type (IDS rules)",
    "coordinates": "stay in the project frame (no element far outside the site)",
    "block": "a block-type object (tree, manhole, post) needs exactly one insert on its layer",
    "area": "an area layer needs a closed outline (no self-intersection)",
    "contour": "contours come from the terrain: change the terrain, not the contours",
    "export_failed": "the edit breaks the export: undo it or split it into smaller edits",
    "qa_failed": "the QA could not run on this model: split the edits and check them one by one",
    "wall_overlap": "walls may not overlap: shorten or move one of them",
    "room": "rooms must stay closed polygons bounded by walls",
}
GENERIC_QA_HINT = "split the turn's edits into small groups per element and test each with check_edit first"

# generic prompt rules per (category, op family): the frequent reasons become "avoid X because Y"
RULE_TEMPLATES = {
    ("depth_veto", "delete"): ("Do not delete an element the depth maps confirm (depth score >= 0.6 in >= 2 views): "
                               "the depth veto takes it back. Probe it first (probe_mismatch); fix its geometry "
                               "instead, or delete only what the depth maps do not see."),
    ("depth_veto", "other"): ("Do not move a surface away from where the depth maps see it: an edit whose depth "
                              "evidence gets worse is taken back. Check the offset with probe_mismatch / check_edit."),
    ("photo_veto", "any"): ("A photo edit stays only when its image check gets better: run rerender_check / "
                            "check_edit before claiming photo evidence."),
    ("qa_check", "any"): ("Never put many edits into one unchecked turn: one failing CAD / BIM rule used to drop all "
                          "of them. Apply edits per element, run check_edit before risky ones."),
    ("score_guard", "any"): ("An edit that lowers a quality check is taken back: compare the check with check_edit "
                             "(score estimate) before you apply it."),
    ("schema_error", "any"): ("Use only the listed ops and their parameter names; every edit needs a reason."),
    ("not_checked", "any"): ("Evidence 'photo' / 'mixed' needs a photo measurement of that element in the same turn "
                             "(photo_evidence / rerender_check); otherwise use evidence 'points'."),
}


def _op_family(text: str) -> str:
    lowered = str(text or "").lower()
    if "delete" in lowered:
        return "delete"
    return "other"


def _category_of_veto(why: str, check: str = "") -> str:
    text = f"{check} {why}".lower()
    if "depth" in text:
        return "depth_veto"
    if "photo" in text or "image check" in text or "realism" in text:
        return "photo_veto"
    return "score_guard"


def analyze(log_text: str = "", report: dict[str, Any] | None = None) -> dict[str, Any]:
    """The rejections of one review run grouped by category (see the module doc).

    Returns ``{"total_rejected", "rows": [{category, title, count, examples, ops}], "batches": [...],
    "sources": [...], "diagnostics": [...]}``. Only rejection reasons appear in ``rows``."""
    report = dict(report or {})
    counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    ops: dict[str, Counter[str]] = defaultdict(Counter)
    batches: list[dict[str, Any]] = []
    sources: list[str] = []
    seen_veto: set[tuple[str, str]] = set()

    def note(category: str, count: int, example: str = "", op: str = "") -> None:
        if count <= 0:
            return
        counts[category] += int(count)
        if example and len(examples[category]) < 4 and example not in examples[category]:
            examples[category].append(example[:200])
        if op:
            ops[category][op] += int(count)

    qa_log = {str(item.get("label")): item for item in report.get("rejection_log") or [] if isinstance(item, dict)}
    if log_text:
        sources.append("log")
        for line in str(log_text).splitlines():
            match = _BATCH.search(line)
            if match and int(match.group("rejected")) > 0:
                label, rejected = match.group("label"), int(match.group("rejected"))
                whole = int(match.group("changes")) == 0 or not match.group("applied")
                detail = qa_log.get(label, {})
                batches.append({"batch": label, "rejected": rejected, "whole_turn": whole,
                                "findings": detail.get("findings") or []})
                example = (f"batch {label}: {rejected} changes " + ("dropped as a whole turn" if whole else
                                                                     "dropped by the salvage"))
                if detail.get("findings"):
                    example += f" ({'; '.join(str(item) for item in detail['findings'][:2])})"
                note("qa_check", rejected, example)
                continue
            match = _VETO.search(line)
            if match:
                key = (match.group("turn"), match.group("element"))
                if key in seen_veto:
                    continue
                seen_veto.add(key)
                why = match.group("why")
                category = _category_of_veto(why)
                note(category, 1, f"{match.group('element')}: {why}",
                     "" if report.get("photo_vetoed") else _op_family(why))
                continue
            match = _END_TAKEN.search(line)
            if match:
                note("score_guard", 1, f"{match.group('turn')}: {match.group('check')} (end gate)")
                continue
            match = _TOOK_BACK.search(line)
            if match and "photo.hard_limit" not in match.group("check"):
                note("score_guard", 1, f"{match.group('turn')}: {match.group('check')} fell", "")
    if report:
        sources.append("report")
        if not log_text:  # the report alone: the vetoes and the QA count come from its fields
            for row in report.get("photo_vetoed") or []:
                if not isinstance(row, dict):
                    continue
                key = (str(row.get("label") or row.get("turn")), str(row.get("element")))
                if key in seen_veto:
                    continue
                seen_veto.add(key)
                op = ",".join(str(item) for item in row.get("ops") or [])
                note(_category_of_veto(str(row.get("why") or ""), str(row.get("check") or "")), 1,
                     f"{row.get('element')} ({op}): {row.get('check')}", _op_family(op))
            refused = max(0, int(report.get("history_rejected_edits") or 0))
            note("history", refused, "Edit history refused the proposal")
            qa = max(0, int(report.get("rejected_edits") or 0) - refused)
            logged = [item for item in report.get("rejection_log") or [] if isinstance(item, dict)]
            first = "rejected_edits of the report (QA gate)"
            if logged:
                item = logged[0]
                first = (f"turn {item.get('turn')}: {item.get('rejected')} changes "
                         + ("(whole turn)" if item.get("whole_turn") else "(salvage drops)")
                         + (f": {'; '.join(item.get('findings') or [])}" if item.get("findings") else ""))
            note("qa_check", qa, first)
            for item in logged[1:4]:
                text = (f"turn {item.get('turn')}: {item.get('rejected')} changes"
                        + (f": {'; '.join(item.get('findings') or [])}" if item.get("findings") else ""))
                if text not in examples["qa_check"]:
                    examples["qa_check"].append(text[:200])
            for row in report.get("end_gate_undone") or []:
                if isinstance(row, dict):
                    note("score_guard", 1, str(row.get("reason") or "end gate")[:160])
        for row in report.get("photo_not_checked") or []:
            if isinstance(row, dict):
                op = ",".join(str(item) for item in row.get("ops") or [])
                note("not_checked", 1, f"{row.get('element')} ({op})", op)
        errors = int(report.get("tool_errors") or 0)
        note("schema_error", errors, f"{errors} failed tool calls")
        if log_text:  # the photo-veto rows of the report carry the op names the log lines do not
            for row in report.get("photo_vetoed") or []:
                if isinstance(row, dict):
                    op = ",".join(str(item) for item in row.get("ops") or [])
                    category = _category_of_veto(str(row.get("why") or ""), str(row.get("check") or ""))
                    if op:
                        ops[category].update({op: 1})
    rows = []
    diagnostics = []
    for category in (*CATEGORIES, *DIAGNOSTICS):
        if not counts.get(category):
            continue
        group = diagnostics if category in DIAGNOSTICS else rows
        group.append({"category": category, "title": TITLES[category], "count": int(counts[category]),
                      "examples": examples.get(category, []),
                      "ops": dict(ops[category].most_common(4)) if ops.get(category) else {}})
    rows.sort(key=lambda row: -row["count"])
    return {"total_rejected": int(report.get("rejected_edits") or 0) if report else None,
            "rows": rows, "diagnostics": diagnostics, "batches": batches, "sources": sources}


def analyze_files(paths: Iterable[Path | str], report_path: Path | str | None = None) -> dict[str, Any]:
    """:func:`analyze` of log files (joined) and the last run of a review report file."""
    text = []
    for path in paths:
        try:
            text.append(Path(path).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    report: dict[str, Any] | None = None
    if report_path is not None:
        try:
            data = json.loads(Path(report_path).read_text(encoding="utf-8"))
            report = data[-1] if isinstance(data, list) and data else data if isinstance(data, dict) else None
        except (OSError, ValueError):
            report = None
    return analyze("\n".join(text), report)


def markdown_table(analysis: dict[str, Any]) -> str:
    """The rejection table (Markdown) of :func:`analyze`."""
    lines = ["| Reason | Count | Most affected ops | Example |", "|---|---:|---|---|"]
    for row in analysis.get("rows") or []:
        ops = ", ".join(f"{name} {count}" for name, count in (row.get("ops") or {}).items() if name) or "-"
        example = (row.get("examples") or ["-"])[0].replace("|", "/")
        lines.append(f"| {row['title']} | {row['count']} | {ops} | {example} |")
    if analysis.get("diagnostics"):
        lines.extend(["", "| Diagnostic | Count |", "|---|---:|"])
        for row in analysis["diagnostics"]:
            lines.append(f"| {row['title']} | {row['count']} |")
    return "\n".join(lines)


def prompt_rules(analysis: dict[str, Any], *, limit: int = 4, min_count: int = 2) -> list[dict[str, Any]]:
    """Frequent rejections and diagnostics as prompt rules ``{"id", "text", "check", "scope", "count"}`` (most frequent
    first, at most ``limit``)."""
    out: list[dict[str, Any]] = []
    counters = [*(analysis.get("rows") or []), *(analysis.get("diagnostics") or [])]
    for row in sorted(counters, key=lambda item: -item["count"]):
        if int(row.get("count") or 0) < min_count:
            continue
        category = row["category"]
        families = Counter()
        for op, count in (row.get("ops") or {}).items():
            families[_op_family(op)] += int(count)
        family = families.most_common(1)[0][0] if families else "any"
        text = (RULE_TEMPLATES.get((category, family)) or RULE_TEMPLATES.get((category, "other"))
                or RULE_TEMPLATES.get((category, "any")))
        if not text:
            continue
        rule_id = f"R-{category}-{family}"
        if any(item["id"] == rule_id for item in out):
            continue
        out.append({"id": rule_id, "text": text, "check": category, "scope": "both", "count": int(row["count"])})
        if len(out) >= limit:
            break
    return out


def qa_hint(check: str) -> str:
    text = str(check or "").lower()
    for key, hint in QA_HINTS.items():
        if key in text:
            return hint
    return GENERIC_QA_HINT


def qa_feedback(findings: Iterable[dict[str, Any]], *, limit: int = 6) -> list[dict[str, Any]]:
    """Concrete feedback per new QA finding: ``{"check", "subject", "before", "after", "what_would_pass"}``."""
    rows = []
    for item in list(findings or [])[:limit]:
        if not isinstance(item, dict):
            continue
        detail = item.get("detail")
        before = after = None
        if isinstance(detail, dict):
            before = detail.get("threshold", detail.get("before"))
            after = detail.get("value", detail.get("after"))
        rows.append({"check": str(item.get("check") or ""), "subject": str(item.get("subject") or ""),
                     "before": before, "after": after, "what_would_pass": qa_hint(str(item.get("check") or ""))})
    return rows


def qa_feedback_text(findings: Iterable[dict[str, Any]], *, limit: int = 6) -> str:
    """The feedback lines of :func:`qa_feedback` for the model's answer."""
    lines = []
    for row in qa_feedback(findings, limit=limit):
        numbers = ""
        if row["before"] is not None or row["after"] is not None:
            numbers = f" (limit {row['before']}, now {row['after']})"
        lines.append(f"- {row['check']} {row['subject']}{numbers}: would pass if you {row['what_would_pass']}")
    return "\n".join(lines)


__all__ = ["CATEGORIES", "QA_HINTS", "TITLES", "analyze", "analyze_files", "markdown_table", "prompt_rules",
           "qa_feedback", "qa_feedback_text", "qa_hint"]
