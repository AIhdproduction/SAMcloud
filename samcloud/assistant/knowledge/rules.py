# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""General modelling rules of the automatic review: shipped rules with id, text, check and scope.

Lessons (:mod:`.store`) are learned, scored and may be retired.  Rules are the fixed, reviewed part: findings of a user
turned into generic rules for every project, and the frequent rejection reasons of the review itself.  Every
rule has

* ``id`` -- stable, e.g. ``G-roof-slabs``;
* ``text`` -- one generic sentence, no project, no person, no coordinates;
* ``check`` -- the quality check (or rejection category) it belongs to;
* ``scope`` -- ``outdoor`` | ``indoor`` | ``both``.

The shipped rules live in ``samcloud/assistant/knowledge_base/rules.jsonl``; :func:`rules_for` picks the ones of a kind
and :func:`rules_block` writes them into the goal block of the review (the same text for every provider; a 24k context
window gets the two most important rules in short lines, a 16k window none: its room is needed for the goal and the
checks).  Broken lines are skipped.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

LOGGER = logging.getLogger(__name__)

RULES_FILE = Path(__file__).resolve().parents[1] / "knowledge_base" / "rules.jsonl"
SCOPES = ("outdoor", "indoor", "both")
TITLE = "Rules (always apply them; [id] check):"
REQUIRED = ("id", "text", "check", "scope")
SMALL_MAX = 2  # rules in the goal block of a small context window
TINY_WINDOW = 20000  # below this context window the rules are left out of the goal block


def load_rules(path: Path | str | None = None) -> list[dict[str, Any]]:
    """The shipped rules (validated: id, text, check, scope in :data:`SCOPES`)."""
    source = Path(path) if path is not None else RULES_FILE
    rules: list[dict[str, Any]] = []
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rules
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            LOGGER.warning("review rules: line %d of %s is not JSON", number, source.name)
            continue
        if not isinstance(row, dict) or any(not str(row.get(key) or "").strip() for key in REQUIRED):
            continue
        if row["scope"] not in SCOPES:
            continue
        rules.append({key: str(row[key]) for key in REQUIRED})
    return rules


def rules_for(kind: str, extra: Iterable[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The rules of ``kind`` (``indoor`` / ``outdoor``: its own and the ``both`` rules), then the ``extra`` ones
    (e.g. the rejection rules of :func:`samcloud.assistant.rejections.prompt_rules`), without duplicate ids."""
    wanted = "outdoor" if str(kind) == "outdoor" else "indoor"
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in [*load_rules(), *[dict(item) for item in extra or [] if isinstance(item, dict)]]:
        if row.get("scope") not in (wanted, "both") or not row.get("id") or row["id"] in seen:
            continue
        seen.add(str(row["id"]))
        out.append(row)
    return out


def rules_block(kind: str, *, window_tokens: int | None = None, extra: Iterable[dict[str, Any]] | None = None) -> str:
    """The rules part of the goal block: ``- [id] text (check)``; a small context window gets shorter lines."""
    rows = rules_for(kind, extra)
    if not rows:
        return ""
    window = int(window_tokens or 0)
    if 0 < window < TINY_WINDOW:  # a 16k local model: no room left for the rules (the goal + checks stay whole)
        return ""
    small = 0 < window < 28000  # a 24k local model: the most important rules only, short lines
    limit = 64 if small else 240
    if small:
        rows = sorted(rows, key=lambda row: (not str(row["id"]).startswith("R-"), row["scope"] != "both"))[:SMALL_MAX]
    lines = []
    for row in rows:
        text = " ".join(str(row["text"]).split())
        if len(text) > limit:
            text = text[: limit - 1].rstrip() + "…"
        lines.append(f"- [{row['id']}] {text}" + ("" if small else f" ({row['check']})"))
    return TITLE + "\n" + "\n".join(lines)


__all__ = ["RULES_FILE", "load_rules", "rules_block", "rules_for"]
