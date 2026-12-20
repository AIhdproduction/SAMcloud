# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The persistent session of the automatic AI review that the DXF / IFC chat continues.

The review's open final turn runs in ONE persistent provider session that starts with a compact overall summary of the
review (todo list, open doubts, dossier index, last hotspots / overlays, score).  The summary and the session are kept
in ``products/assistant/<level>/review_session.json`` (no keys, no tokens, no images):

``{"version", "kind", "level", "provider", "model", "session_id", "review_session_id", "review_provider",
"review_model", "tools", "summary", "updated", "source"}``

The chat of that level then continues the same session when the provider supports resuming (the Claude subscription,
``claude_code``: ``ClaudeAgentOptions(resume=<session id>)``), the provider and the model are the same and the chat's
tool list is compatible (every chat tool was offered in that session).  Otherwise -- other providers, another model,
an incompatible tool list, or a resume that fails -- the chat starts a new session seeded with the same compact summary
as starting context (:class:`ChatSession.seed`).  After a chat turn on a resumable provider the record points to the
newest session, so the next chat turn continues the conversation.  Nothing here raises.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

LOGGER = logging.getLogger(__name__)

FILENAME = "review_session.json"
VERSION = 1
RESUME_PROVIDERS = frozenset({"claude_code"})
MAX_SUMMARY_CHARS = 6000
MAX_ROWS = 20
SEED_HEAD = ("Context from the automatic AI review of this level (compact summary; the review's own session could not "
             "be continued, so it starts here):")
_SECRET_PARTS = ("key", "token", "secret", "password", "authorization", "credential", "bearer")


@dataclass
class ChatSession:
    """What a chat (or the review's final turn) continues: ``resume_id`` (provider session, "" = a new one), ``seed``
    (the compact summary, the starting context of a new session) and ``tools`` (tool names offered in the session of
    ``resume_id``; empty = unknown, any list counts as compatible).  ``run_turn`` fills in the outcome:
    ``resumed`` / ``seeded`` / ``session_id`` / ``fallback`` (why a resume was not used)."""

    resume_id: str = ""
    seed: str = ""
    tools: list[str] = field(default_factory=list)
    resumed: bool = False
    seeded: bool = False
    session_id: str = ""
    fallback: str = ""


def session_path(project: Path | str, level_id: str) -> Path:
    from samcloud.assistant.paths import assistant_dir

    return assistant_dir(project, level_id) / FILENAME


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()
                if not any(part in str(k).lower() for part in _SECRET_PARTS)}
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    if isinstance(value, str):
        try:
            from samcloud.assistant.credentials import redact

            return redact(value)
        except Exception:  # noqa: BLE001 - without the credentials module nothing is stored to redact
            return value
    return value


def load(project: Path | str, level_id: str) -> dict[str, Any] | None:
    """The stored record, None when there is none (or it is unreadable)."""
    try:
        data = json.loads(session_path(project, level_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def save(project: Path | str, level_id: str, **values: Any) -> dict[str, Any] | None:
    """Merge ``values`` into the record and write it atomically (keys are scrubbed); returns the record or None."""
    try:
        record = load(project, level_id) or {}
        record.update({key: value for key, value in values.items() if value is not None})
        record["version"] = VERSION
        record["level"] = str(level_id)
        record["updated"] = _now()
        if isinstance(record.get("summary"), str):
            record["summary"] = record["summary"][:MAX_SUMMARY_CHARS]
        record = _scrub(record)
        path = session_path(project, level_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        temporary.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
        return record
    except Exception as error:  # noqa: BLE001 - the chat simply starts fresh next time
        LOGGER.info("assistant: review session not stored (%s)", type(error).__name__)
        return None


# ----------------------------------------------------------------------------------------------------- summary
def _line(text: Any, limit: int = 160) -> str:
    return " ".join(str(text or "").split())[:limit]


def compact_summary(*, kind: str, scope: str, todo: Iterable[dict[str, Any]] = (),
                    doubts: Iterable[dict[str, Any]] = (), dossier_index: dict[str, str] | None = None,
                    hotspots: Iterable[dict[str, Any]] = (), overlays: int = 0, score: dict[str, Any] | None = None,
                    changed: dict[str, str] | None = None) -> str:
    """The compact overall summary of a review (plain text, bounded by :data:`MAX_SUMMARY_CHARS`)."""
    lines = [f"AI review summary of {kind} {scope}."]
    if score:
        parts = [f"{key} {float(value):.1f}" for key, value in score.items()
                 if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if parts:
            lines.append("Score: " + ", ".join(parts) + ".")
    todo = [item for item in todo or [] if isinstance(item, dict) and item.get("id")][:MAX_ROWS]
    if todo:
        lines.append("Open todo list (visual pass):")
        lines.extend(f"- {item['id']}: {_line(item.get('issue'))}" for item in todo)
    doubts = [item for item in doubts or [] if isinstance(item, dict) and item.get("id")][:MAX_ROWS]
    if doubts:
        lines.append("Open doubts (objects the review could not settle):")
        lines.extend(f"- {item['id']} ({_line(item.get('type_after') or item.get('type_before'), 40)}): "
                     f"{_line(item.get('reason'))}" for item in doubts)
    if changed:
        items = list(changed.items())[:MAX_ROWS]
        lines.append("Changed by the review: " + ", ".join(f"{key} {value}" for key, value in items)
                     + (f" (+{len(changed) - len(items)} more)" if len(changed) > len(items) else "") + ".")
    hotspots = [item for item in hotspots or [] if isinstance(item, dict)][:MAX_ROWS]
    if hotspots:
        lines.append("Last photo hotspots (worst first):")
        for item in hotspots:
            element = item.get("element_id") or item.get("id") or "?"
            what = item.get("kind") or item.get("issue") or item.get("type") or ""
            severity = item.get("severity")
            sev = f" severity {float(severity):.2f}" if isinstance(severity, (int, float)) else ""
            lines.append(f"- {element}: {_line(what, 80)}{sev}")
    if overlays:
        lines.append(f"Overlay photos sent in the review: {int(overlays)} (privacy-blurred).")
    if dossier_index:
        keys = sorted(dossier_index)[:60]
        lines.append(f"Dossiers ({len(dossier_index)} objects; object_dossier shows one): " + ", ".join(keys)
                     + (" ..." if len(dossier_index) > len(keys) else ""))
    text = "\n".join(lines)
    return text if len(text) <= MAX_SUMMARY_CHARS else text[: MAX_SUMMARY_CHARS - 3] + "..."


def seed_text(summary: str) -> str:
    return f"{SEED_HEAD}\n{summary}" if str(summary or "").strip() else ""


# ---------------------------------------------------------------------------------------------------- resuming
def _target(provider: Any) -> Any:
    inner = provider.__dict__.get("_inner") if hasattr(provider, "__dict__") else None
    return inner if inner is not None else provider


def provider_name(provider: Any) -> str:
    return str(getattr(_target(provider), "name", "") or "")


def supports_resume(provider: Any) -> bool:
    """True for an agentic provider whose ``run_agent`` takes ``resume`` (the Claude subscription)."""
    target = _target(provider)
    if not getattr(target, "agentic", False):
        return False
    run_agent = getattr(target, "run_agent", None)
    if not callable(run_agent):
        return False
    try:
        parameters = inspect.signature(run_agent).parameters
    except (TypeError, ValueError):
        return False
    return "resume" in parameters


def tools_compatible(session_tools: Iterable[str], tools: Iterable[str]) -> bool:
    known = {str(item) for item in session_tools or []}
    return not known or {str(item) for item in tools or []} <= known


def chat_session(project: Path | str, level_id: str, provider: str, model: str) -> ChatSession | None:
    """The session the chat of this level continues (None: no review session stored).

    ``resume_id`` only when the stored session is of the same resumable provider and model; the seed always (the
    fallback when the resume is not possible)."""
    record = load(project, level_id)
    if not record:
        return None
    summary = str(record.get("summary") or "")
    session_id = str(record.get("session_id") or "")
    if not summary and not session_id:
        return None
    same = (str(record.get("provider") or "") == str(provider or "") and str(provider or "") in RESUME_PROVIDERS
            and str(record.get("model") or "") == str(model or "") and bool(session_id))
    return ChatSession(resume_id=session_id if same else "", seed=seed_text(summary),
                       tools=[str(item) for item in (record.get("tools") or [])] if same else [])


def remember_chat_turn(project: Path | str, level_id: str, provider: str, model: str, session: ChatSession | None,
                       tools: Iterable[str] = ()) -> None:
    """After a chat turn: point the record to the newest session of a resumable provider (the next chat turn continues
    it).  Other providers keep the record as it is (they are seeded again next time)."""
    if session is None or str(provider or "") not in RESUME_PROVIDERS or not session.session_id:
        return
    save(project, level_id, provider=str(provider), model=str(model), session_id=session.session_id,
         tools=sorted({str(item) for item in tools or []} | ({str(item) for item in session.tools} if session.resumed
                                                              else set())),
         source="chat")


def remember_review(project: Path | str, level_id: str, *, kind: str, provider: str, model: str, session_id: str,
                    tools: Iterable[str], summary: str) -> dict[str, Any] | None:
    """After the review's final turn: the summary and the review's session (session id "" for providers that cannot
    resume; the chat is seeded with the summary then)."""
    return save(project, level_id, kind=str(kind), provider=str(provider), model=str(model),
                session_id=str(session_id or ""), review_session_id=str(session_id or ""),
                review_provider=str(provider), review_model=str(model),
                tools=sorted({str(item) for item in tools or []}), summary=str(summary or ""), source="review")


__all__ = ["ChatSession", "FILENAME", "RESUME_PROVIDERS", "chat_session", "compact_summary", "load",
           "provider_name", "remember_chat_turn", "remember_review", "save", "seed_text", "session_path",
           "supports_resume", "tools_compatible"]
