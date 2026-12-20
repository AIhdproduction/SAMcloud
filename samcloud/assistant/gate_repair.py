# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Gate repair of the automatic AI review: the end gate tells the model what it would take back, and why.

Before the gate repair the end rules of :class:`samcloud.assistant.score_guard.ScoreGuard` (open regressions, the end gate on the
total / ``realism`` / ``hygiene``) took turns back silently at the very end.  Now, before they run, the review asks the
model in a repair turn (same provider, same tools: photos / depth, ``add_custom_element``, ``attempt_variant`` ...):

1. :meth:`ScoreGuard.gate_findings` lists what the gate would take back: per finding the check (or guarded value),
   the value before / after, the turn(s) and history edits that caused it, the elements and the planned take-back.
2. :func:`repair_prompt` puts the findings on top of a short prompt (fits a 27B model) with one answer per finding:
   ``G1 fix`` (repair it now with the edit tools), ``G1 undo`` (accept the take-back) or ``G1 keep: <reason>``.
3. The answer is read by :func:`parse_answers`.  ``fix`` edits are normal turns: they pass the QA gate, the score guard,
   the photo / depth checks and stay undoable.  ``keep`` counts only when the system measurement supports it
   (:meth:`ScoreGuard.keep_support`: the image check of the turn's elements better since the start - photo realism
   and / or depth maps - in a thin cloud, nothing worse, no hard limit); hard limits (:data:`GATE_HARD`) are never
   negotiable.  No answer, a broken answer or an error: the take-back stands (as before the gate repair).
4. The gate is measured again; at most ``review_gate_repair_rounds`` (2) rounds and ``review_gate_repair_calls`` (24)
   tool calls in all; then the end rules decide as before.

Provider independent: the rounds use the review's own ``ask`` (local Ollama with ``parallel_tool_calls`` false and its
image budget, Claude subscription, Anthropic / OpenAI / OpenRouter with a key).  Nothing here raises into the review.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from samcloud.assistant.score_guard import GATE_HARD

LOGGER = logging.getLogger(__name__)

ROUNDS = 2
CALLS = 24
MAX_FINDINGS_IN_PROMPT = 8
MAX_IDS_IN_PROMPT = 6
ANSWERS = ("fix", "undo", "keep")
_ANSWER = re.compile(r"\bG\s*(\d{1,3})\s*[:.)\-]?\s*(fix|undo|keep)\b", re.IGNORECASE)

Ask = Callable[[str, int, str], Any]


def settings_of(settings: Any) -> tuple[bool, int, int]:
    """(on, rounds, calls) from the settings (code defaults for missing / broken values)."""
    def number(name: str, default: int) -> int:
        try:
            return max(0, int(getattr(settings, name, default)))
        except (TypeError, ValueError):
            return default

    return (bool(getattr(settings, "review_gate_repair", True)), number("review_gate_repair_rounds", ROUNDS),
            number("review_gate_repair_calls", CALLS))


def _value(value: Any, kind: str) -> str:
    try:
        return f"{float(value):.2f}" if kind == "regression" else f"{float(value):.1f}"
    except (TypeError, ValueError):
        return "?"


def finding_line(row: dict[str, Any], *, compact: bool = False) -> str:
    """One finding as the model reads it."""
    ids = MAX_IDS_IN_PROMPT if not compact else 4
    labels = ", ".join(row.get("labels") or []) or "?"
    parts = [f"{row['id']} {row['check']} {_value(row.get('before'), row.get('kind', ''))} -> "
             f"{_value(row.get('after'), row.get('kind', ''))} ({labels})"]
    if row.get("hard"):
        parts.append("HARD")
    blamed = list(row.get("blamed") or [])[:ids]
    if blamed:
        parts.append("blames " + ", ".join(blamed))
    changed = [item for item in row.get("elements") or [] if item not in blamed][:ids]
    if changed:
        parts.append("turn changed " + ", ".join(changed))
    if row.get("details") and not compact:
        parts.append(str(row["details"])[:140])
    parts.append(f"planned: {row.get('planned', 'undo')}")
    return " | ".join(parts)


def repair_prompt(findings: list[dict[str, Any]], *, kind: str = "", tool_calls: int = CALLS, round_no: int = 1,
                  rounds: int = ROUNDS, compact: bool = False) -> str:
    """The repair turn: the findings first, then the answer form (short, for a small local model too)."""
    shown = findings[:MAX_FINDINGS_IN_PROMPT]
    lines = [f"END GATE {round_no}/{rounds} - the review is about to end. These findings would be taken back:"]
    lines += [finding_line(row, compact=compact) for row in shown]
    if len(findings) > len(shown):
        lines.append(f"(+{len(findings) - len(shown)} more: they are taken back as planned)")
    lines += [
        "",
        "Answer ONE line per finding:",
        "G1 fix - repair it now with the edit tools (photos / depth, add_custom_element, attempt_variant), then write "
        "the line",
        "G1 undo - accept the take-back",
        "G1 keep: <reason with a measured value> - counts only when SAMcloud measures photos + depth better in a thin "
        "cloud",
        "HARD findings (overlaps, duplicate / parallel walls, window coverage, furniture on the floor, DXF = IFC) can "
        "only be fixed or undone. No answer = undo.",
        f"Up to {int(tool_calls)} tool calls. Change only what the findings name"
        + (" (indoor plan)." if kind == "indoor" else " (site)." if kind == "outdoor" else "."),
    ]
    return "\n".join(lines)


def parse_answers(reply: str, ids: set[str]) -> dict[str, tuple[str, str]]:
    """``{finding id: (fix | undo | keep, reason)}`` of the lines ``G1 fix`` / ``G1 undo`` / ``G1 keep: <reason>``
    (several answers on one line are split; the first answer of a finding counts; ids that were not asked are
    ignored)."""
    answers: dict[str, tuple[str, str]] = {}
    for line in str(reply or "").splitlines():
        text = line.strip().strip("*-` ")
        matches = list(_ANSWER.finditer(text))
        for index, match in enumerate(matches):
            finding = f"G{int(match.group(1))}"
            if finding not in ids or finding in answers:
                continue
            answer = match.group(2).lower()
            reason = ""
            if answer == "keep":
                end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
                reason = text[match.end():end].strip().lstrip(":-").strip().strip("*` ")
            answers[finding] = (answer, reason[:300])
    return answers


def _row(finding: dict[str, Any]) -> dict[str, Any]:
    return {"id": finding["id"], "key": finding["key"], "check": finding["check"], "kind": finding.get("kind", ""),
            "before": finding.get("before"), "after": finding.get("after"), "elements": list(finding.get("elements") or []),
            "turns": list(finding.get("turns") or []), "edits": list(finding.get("edits") or []),
            "planned": finding.get("planned", ""), "hard": bool(finding.get("hard")), "answer": "", "outcome": "open",
            "round": 0}


def run_gate_repair(guard: Any, ask: Ask, *, settings: Any = None, log: Callable[[str], None] | None = None,
                    can_continue: Callable[[], bool] | None = None, kind: str = "", compact: bool = False) -> dict[str, Any]:
    """The repair rounds before the end rules (see the module doc).  ``ask(prompt, tool_calls, label)`` runs one review
    turn and records it (its edits go through the QA gate and the score guard); it returns the turn result or None.
    The state is stored on ``guard.gate_repair`` (the report block is :meth:`ScoreGuard.gate_repair_report`, filled
    after the end rules).  Never raises."""
    on, rounds, calls = settings_of(settings)
    state: dict[str, Any] = {"enabled": on, "rounds": 0, "calls_used": 0, "findings": [], "fixed": 0, "kept": 0,
                             "undone": 0}
    say = log or (lambda text: LOGGER.info("%s", text))
    if guard is None:
        return state
    try:
        guard.gate_repair = state
    except Exception:  # noqa: BLE001 - a guard without the attribute: the report misses the block
        pass
    if not on or rounds <= 0 or calls <= 0 or not getattr(guard, "active", False):
        return state
    try:
        _rounds(guard, ask, state, rounds, calls, say, can_continue or (lambda: True), kind, compact)
    except Exception as error:  # noqa: BLE001 - the end rules decide as before
        LOGGER.warning("gate repair failed (%s)", type(error).__name__, exc_info=True)
        say(f"gate repair: stopped ({type(error).__name__}); the end gate decides as before")
    return state


def _rounds(guard: Any, ask: Ask, state: dict[str, Any], rounds: int, calls: int, say: Callable[[str], None],
            can_continue: Callable[[], bool], kind: str, compact: bool) -> None:
    rows: dict[str, dict[str, Any]] = {}
    decided: set[str] = set()
    pool = calls
    for number in range(1, rounds + 1):
        if pool <= 0 or not can_continue():
            break
        findings = [row for row in guard.gate_findings() if row["key"] not in decided]
        if not findings:
            break
        for index, finding in enumerate(findings, start=1):  # numbered G1.. for this round's prompt
            finding["id"] = f"G{index}"
            row = rows.get(finding["key"])
            if row is None:
                row = rows[finding["key"]] = _row(finding)
                state["findings"].append(row)
            row.update(id=finding["id"], after=finding.get("after"), turns=list(finding.get("turns") or []),
                       planned=finding.get("planned", ""))
        prompt = repair_prompt(findings, kind=kind, tool_calls=pool, round_no=number, rounds=rounds, compact=compact)
        say(f"gate repair {number}/{rounds}: {len(findings)} findings to the model before the end gate: "
            + "; ".join(f"{row['id']} {row['check']} {_value(row.get('before'), row.get('kind', ''))} -> "
                        f"{_value(row.get('after'), row.get('kind', ''))}" for row in findings[:MAX_FINDINGS_IN_PROMPT]))
        try:
            result = ask(prompt, pool, f"gate repair {number}/{rounds}")
        except Exception as error:  # noqa: BLE001 - no answer: the take-back stands
            LOGGER.info("gate repair turn failed (%s)", type(error).__name__)
            result = None
        state["rounds"] = number
        used = len(getattr(result, "tool_log", None) or []) if result is not None else 0
        state["calls_used"] += used
        pool -= max(1, used)
        failed = result is None or getattr(result, "error", None) is not None
        answers = {} if failed else parse_answers(str(getattr(result, "reply", "") or ""),
                                                  {row["id"] for row in findings})
        open_keys = {row["key"] for row in guard.gate_findings()}
        for finding in findings:
            row = rows[finding["key"]]
            answer, reason = answers.get(finding["id"], ("", ""))
            row["answer"] = (f"{answer}: {reason}" if reason else answer) or "none"
            row["round"] = number
            if finding["key"] not in open_keys:
                row["outcome"] = "fixed"
                decided.add(finding["key"])
                continue
            if answer == "keep":
                row["outcome"] = _keep(guard, finding, reason, row)
                if row["outcome"] == "kept":
                    decided.add(finding["key"])
            elif answer == "undo":
                row["outcome"] = "undo accepted"
                decided.add(finding["key"])
            elif answer == "fix":
                row["outcome"] = "fix did not repair it"
            else:
                row["outcome"] = "no answer" if not failed else "no answer (turn failed)"
        still = {row["key"] for row in guard.gate_findings()}
        for finding in findings:  # findings that vanished with another finding's keep (the same turn)
            row = rows[finding["key"]]
            if row["outcome"] not in ("fixed", "kept") and finding["key"] not in still:
                if all(turn in getattr(guard, "kept_turns", {}) for turn in finding.get("turns") or []):
                    row["outcome"] = "kept"
                else:
                    row["outcome"] = "fixed"
                decided.add(finding["key"])
        say(f"gate repair {number}/{rounds}: " + ", ".join(f"{rows[f['key']]['id']} {rows[f['key']]['answer']} -> "
                                                            f"{rows[f['key']]['outcome']}" for f in findings))
        if failed:
            break  # no (usable) answer: a second round would ask the same again; the end gate decides
        if not any(rows[f["key"]]["outcome"] in ("fix did not repair it",) or
                   str(rows[f["key"]]["outcome"]).startswith("keep refused") for f in findings
                   if f["key"] not in decided):
            break  # nothing the model is still working on (no answer / all decided): the end gate decides
    # counters so far; "undone" is known only after the end rules (ScoreGuard.gate_repair_report)
    state["fixed"] = sum(1 for item in state["findings"] if item["outcome"] == "fixed")
    state["kept"] = sum(1 for item in state["findings"] if item["outcome"] == "kept")


def _keep(guard: Any, finding: dict[str, Any], reason: str, row: dict[str, Any]) -> str:
    if finding.get("hard") or str(finding.get("check")) in GATE_HARD:
        return "keep refused: hard limit (not negotiable)"
    if not reason:
        return "keep refused: no reason given"
    supported, why, turns = guard.keep_support(finding)
    row["measured"] = why[:300]
    if not supported:
        return f"keep refused: {why[:200]}"
    guard.keep(turns, reason, why)
    return "kept"


__all__ = ["CALLS", "ROUNDS", "finding_line", "parse_answers", "repair_prompt", "run_gate_repair", "settings_of"]
