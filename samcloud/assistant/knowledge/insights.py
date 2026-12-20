# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read-only views of the knowledge for the UI: lesson counts, script counts, the score trend of the last reviews and
the list "what you wanted improved".  Everything here tolerates missing files and never raises."""

from __future__ import annotations

import json
import logging
from typing import Any

from samcloud.assistant.knowledge import paths
from samcloud.assistant.knowledge.store import STATUS_DELETED, Lesson, load_local, stats

LOGGER = logging.getLogger(__name__)

TREND_RUNS = 10
SCRIPT_STATES: tuple[str, ...] = ("candidate", "adopted", "retired")


def _score(entry: dict[str, Any], *names: str) -> float | None:
    for name in names:
        value = entry.get(name)
        if isinstance(value, dict):
            value = value.get("score")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def score_trend(limit: int = TREND_RUNS) -> list[dict[str, Any]]:
    """The last ``limit`` reviews of the quality ledger, oldest first: ``{"kind", "before", "after", "provider",
    "model", "time"}`` (no project names: the ledger only holds a project hash)."""
    path = paths.ledger_path()
    rows: list[dict[str, Any]] = []
    try:
        if not path.is_file():
            return rows
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines[-max(1, int(limit)) * 4:]:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        before = _score(entry, "score_before", "before")
        after = _score(entry, "score_after", "after")
        if before is None and after is None:
            continue
        rows.append({"kind": str(entry.get("kind") or ""), "before": before, "after": after,
                     "provider": str(entry.get("provider") or ""), "model": str(entry.get("model") or ""),
                     "time": str(entry.get("time") or entry.get("timestamp") or entry.get("created") or "")})
    return rows[-max(1, int(limit)):]


def script_counts() -> dict[str, int]:
    """``{"candidate", "adopted", "retired"}``: helper scripts the agents wrote on this installation plus the adopted
    ones shipped with SAMcloud.  Asks the script package when it offers a summary, else reads the ``meta.json`` files."""
    counts = {name: 0 for name in SCRIPT_STATES}
    try:
        from samcloud.assistant import scripts as script_package

        function = getattr(script_package, "script_stats", None)
        if callable(function):
            data = function()  # {"indoor": {"candidate": n, "adopted": n, "retired": n}, "outdoor": {...}, ...}
            if isinstance(data, dict):
                groups = [data] if any(key in data for key in SCRIPT_STATES) else [
                    value for value in data.values() if isinstance(value, dict)]
                if groups:
                    for group in groups:
                        for key in SCRIPT_STATES:
                            counts[key] += int(group.get(key) or 0)
                    return counts
    except Exception as error:  # noqa: BLE001 - optional package, fall through to the files
        LOGGER.debug("assistant knowledge: script summary unavailable (%s)", type(error).__name__)
    seen: set[str] = set()
    roots = [paths.knowledge_dir() / "scripts", paths.baseline_dir().parent / "scripts_library"]
    for root in roots:
        try:
            if not root.is_dir():
                continue
            for meta in root.rglob("meta.json"):
                try:
                    data = json.loads(meta.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                key = str(data.get("id") or data.get("hash") or meta.parent)
                if key in seen:
                    continue
                seen.add(key)
                status = str(data.get("status") or ("adopted" if "scripts_library" in meta.parts else "candidate"))
                if status in counts:
                    counts[status] += 1
        except OSError:
            continue
    return counts


def overview() -> dict[str, Any]:
    """Everything the settings card shows: ``{"lessons", "scripts", "trend", "dir"}``."""
    try:
        lessons = stats()
    except Exception:  # noqa: BLE001
        lessons = {"local": 0, "repo": 0, "user_chat": 0, "review": 0, "disabled": 0, "kinds": {}}
    return {"lessons": lessons, "scripts": script_counts(), "trend": score_trend(), "dir": str(paths.knowledge_dir())}


def wishes(kind: str | None = None) -> list[Lesson]:
    """The user's own wishes from the chat (``source="user_chat"``), newest first, without the deleted ones."""
    kinds = [paths.normalize_kind(kind)] if kind else list(paths.KINDS)
    result: list[Lesson] = []
    for name in kinds:
        try:
            result.extend(lesson for lesson in load_local(name)
                          if (lesson.source == "user_chat" or lesson.wish) and lesson.status != STATUS_DELETED)
        except Exception as error:  # noqa: BLE001
            LOGGER.info("assistant knowledge: wishes unreadable (%s)", type(error).__name__)
    result.sort(key=lambda lesson: lesson.created, reverse=True)
    return result


__all__ = ["SCRIPT_STATES", "overview", "score_trend", "script_counts", "wishes"]
