# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Lessons from the DXF / IFC chat: what the user asked for and accepted becomes a rule for the next reviews.

When the user asks the assistant for a change and the edit is accepted (the accept button, or applied directly with
full control), :func:`capture_chat_lesson` stores a lesson with ``source="user_chat"``: a generic rule, the accepted
operation as example and the user's sentence (kept locally for the list "what you wanted improved").  The rule is
written by the active provider in one short request (:func:`generalize`); when that is not possible (no model, error,
cost limit, an unusable answer) a template rule is stored instead.  Nothing here ever raises into the chat, and the
request runs on a background thread (:func:`capture_async`) so accepting an edit never waits for it.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

from samcloud.assistant.knowledge import paths
from samcloud.assistant.knowledge.scrub import is_generic, scrub_example, scrub_text
from samcloud.assistant.knowledge.store import TEMPLATE_HEAD, TEMPLATE_TAIL, Lesson, add_lesson

LOGGER = logging.getLogger(__name__)

GENERALIZE_TIMEOUT_S = 45.0
GENERALIZE_MAX_TOKENS = 200
MAX_RULE_CHARS = 300
ENV_SYNC = "SAMCLOUD_AI_KNOWLEDGE_SYNC"  # "1": capture_async runs in the calling thread (tests)
ENV_LLM = "SAMCLOUD_AI_KNOWLEDGE_LLM"  # "1": allow the model request inside a test run


def learning_enabled(settings: Any = None) -> bool:
    """Whether this installation learns (setting ``knowledge_enabled``, default on).  Off: nothing new is stored and
    only the shipped lessons are used."""
    if settings is None:
        try:
            from samcloud.assistant.settings import load_settings

            settings = load_settings()
        except Exception:  # noqa: BLE001 - unreadable settings: the default
            return True
    return bool(getattr(settings, "knowledge_enabled", True))


def op_dicts(ops: Any) -> list[dict[str, Any]]:
    """Edit operations (objects with ``op`` / ``target`` / ``params`` or dicts) as plain dicts."""
    result = []
    for op in list(ops or []):
        if isinstance(op, dict):
            name, target, params = op.get("op"), op.get("target"), op.get("params")
        else:
            name, target, params = getattr(op, "op", None), getattr(op, "target", None), getattr(op, "params", None)
        if not name:
            continue
        result.append({"op": str(name), "target": None if target is None else str(target),
                       "params": dict(params or {}) if isinstance(params, dict) else {}})
    return result


def template_rule(kind: str, wish: str, ops: list[dict[str, Any]]) -> str:
    """The rule stored when no model can generalise the wish: the user's sentence and the tools that carried it out."""
    tools = ", ".join(dict.fromkeys(op["op"] for op in ops))[:80]
    wish = " ".join(str(wish or "").split())[:160].rstrip(".!? ")
    text = f"{TEMPLATE_HEAD} \"{wish}\""
    if tools:
        text += f" (done with {tools})"
    return f"{text}. {TEMPLATE_TAIL}"


def _clean_rule(answer: str) -> str:
    """The one rule sentence of a model answer ("" when the answer is no usable rule)."""
    text = str(answer or "").strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
    lines = [line.strip(" -*\t\"'`") for line in text.splitlines() if line.strip(" -*\t\"'`")]
    if not lines:
        return ""
    text = re.sub(r"^(?:rule|lesson|regel)\s*[:\-]\s*", "", lines[0], flags=re.IGNORECASE).strip()
    if text.endswith("?") or len(text) < 20:
        return ""
    return text[:MAX_RULE_CHARS]


def generalize(kind: str, wish: str, ops: list[dict[str, Any]], *, settings: Any = None, creds: dict[str, Any] | None = None,
               provider: Any = None, project: Path | str | None = None) -> tuple[str, bool]:
    """(rule text, written by the model?) for a user wish and the accepted operations.  One short request to the
    active provider; the template rule when there is no provider, a cost limit, an error or an unusable answer.
    Inside a test run no provider is created (only a ``provider`` passed in is used)."""
    fallback = template_rule(kind, wish, ops)
    try:
        from samcloud.assistant.prompts_review import lesson_from_wish_prompt
        from samcloud.assistant.providers.base import ChatMessage

        if settings is None:
            from samcloud.assistant.settings import load_settings

            settings = load_settings()
        if creds is None:
            from samcloud.assistant.credentials import load_ai_credentials

            creds = load_ai_credentials()
        if provider is None:
            if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get(ENV_LLM, "") != "1":
                return fallback, False
            from samcloud.assistant.providers.base import get_provider

            provider = get_provider(str(getattr(settings, "provider", "") or ""), settings, creds)
        from samcloud.assistant.settings import effective_model

        model = effective_model(settings, creds)
        if not model:
            return fallback, False
        system, question = lesson_from_wish_prompt(kind, scrub_text(wish, keep_ids=True, limit=400),
                                                   [scrub_example(op) for op in ops[:4]])
        from samcloud.assistant.costs import CostLedger, check_limits, cost_of, estimate_request_cost, price_for

        price = price_for(provider.model_info(model), settings)
        ledger = CostLedger(Path(project)) if project is not None else None
        if check_limits(settings, estimate_request_cost(len(system) + len(question), GENERALIZE_MAX_TOKENS, price), ledger,
                        provider=str(getattr(settings, "provider", "") or ""), model=model):
            return fallback, False
        response = provider.chat([ChatMessage("system", system), ChatMessage("user", question)], [], model=model,
                                 max_tokens=GENERALIZE_MAX_TOKENS, timeout=GENERALIZE_TIMEOUT_S)
        try:
            from samcloud.assistant.costs import UNLIMITED_PROVIDERS

            cost = cost_of(response.usage, price)
            if ledger is not None and cost and str(getattr(settings, "provider", "")) not in UNLIMITED_PROVIDERS:
                ledger.add(cost)
        except Exception:  # noqa: BLE001 - the ledger is best effort here
            pass
        rule = scrub_text(_clean_rule(response.message.content))
        if is_generic(rule):
            return rule, True
    except Exception as error:  # noqa: BLE001 - the template is always good enough
        LOGGER.info("assistant knowledge: wish not generalised by the model (%s)", type(error).__name__)
    return fallback, False


def capture_chat_lesson(kind: str, wish: str, ops: Any, *, settings: Any = None, creds: dict[str, Any] | None = None,
                        provider: Any = None, project: Path | str | None = None) -> Lesson | None:
    """Store the ``user_chat`` lesson of an accepted chat edit; None when learning is off, the wish is empty, there
    is no operation or the lesson could not be stored.  Never raises."""
    try:
        if not learning_enabled(settings):
            return None
        wish = " ".join(str(wish or "").split())
        operations = op_dicts(ops)
        if not wish or not operations:
            return None
        kind = paths.normalize_kind(kind)
        forbidden = [Path(project).name] if project is not None else []
        rule, _by_model = generalize(kind, wish, operations, settings=settings, creds=creds, provider=provider,
                                     project=project)
        evidence = {"examples": operations[:2], "wish": wish, "forbidden": forbidden}
        try:
            return add_lesson(kind, rule, source="user_chat", evidence=evidence)
        except ValueError:
            return add_lesson(kind, template_rule(kind, wish, operations), source="user_chat", evidence=evidence)
    except Exception as error:  # noqa: BLE001 - learning never disturbs the chat
        LOGGER.info("assistant knowledge: chat lesson not stored (%s)", type(error).__name__)
        return None


def capture_async(kind: str, wish: str, ops: Any, **kwargs: Any) -> threading.Thread | None:
    """:func:`capture_chat_lesson` on a background thread (returns it), or at once when ``SAMCLOUD_AI_KNOWLEDGE_SYNC=1``."""
    operations = op_dicts(ops)  # copied now: the proposal may change after the accept
    if os.environ.get(ENV_SYNC, "") == "1":
        capture_chat_lesson(kind, wish, operations, **kwargs)
        return None
    thread = threading.Thread(target=capture_chat_lesson, args=(kind, wish, operations), kwargs=kwargs,
                              name="ai-knowledge-capture", daemon=True)
    thread.start()
    return thread


def negative_rule(kind: str, wish: str, ops: list[dict[str, Any]]) -> str:
    """The rule of a chat edit the user applied and then rejected as "not better" (it was undone)."""
    from samcloud.assistant.knowledge.store import NEGATIVE_HEAD, NEGATIVE_TAIL

    del kind
    tools = ", ".join(dict.fromkeys(op["op"] for op in ops))[:80]
    wish = " ".join(str(wish or "").split())[:160].rstrip(".!? ")
    text = f"{NEGATIVE_HEAD} \"{wish}\""
    if tools:
        text += f" (done with {tools})"
    return f"{text}. {NEGATIVE_TAIL}"


def _wish_lessons(kind: str, wish: str, project: Path | str | None) -> list[Lesson]:
    """The positive ``user_chat`` lessons stored for exactly this wish (newest first)."""
    from samcloud.assistant.knowledge.store import all_lessons, is_negative

    forbidden = [Path(project).name] if project is not None else []
    wanted = scrub_text(wish, forbidden=forbidden, keep_ids=True, limit=300)
    found = [lesson for lesson in all_lessons(kind, source="user_chat")
             if lesson.wish and lesson.wish == wanted and not is_negative(lesson.text)]
    found.sort(key=lambda lesson: lesson.updated or lesson.created, reverse=True)
    return found


def feedback_lesson(kind: str, wish: str, ops: Any, *, positive: bool, settings: Any = None,
                    project: Path | str | None = None) -> Lesson | None:
    """The user's verdict on an applied chat edit.

    ``positive`` ("better"): the wish's lesson (stored when the edit was applied, else captured now) counts as helped.
    Not positive ("not better", the edit was undone): the wish's positive lessons count as hurt and are switched off,
    and a negative lesson ("a user rejected this correction ...") is stored.  None when learning is off or nothing
    could be stored; never raises."""
    try:
        if not learning_enabled(settings):
            return None
        from samcloud.assistant.knowledge.store import set_lesson_status, update_lesson_outcomes

        wish = " ".join(str(wish or "").split())
        operations = op_dicts(ops)
        if not wish or not operations:
            return None
        kind = paths.normalize_kind(kind)
        matches = _wish_lessons(kind, wish, project)
        if positive:
            lesson = matches[0] if matches else capture_chat_lesson(kind, wish, operations, settings=settings,
                                                                    project=project)
            if lesson is not None:
                update_lesson_outcomes(kind, [lesson.id], 1.0)
            return lesson
        if matches:
            update_lesson_outcomes(kind, [lesson.id for lesson in matches], -1.0)
            for lesson in matches:
                set_lesson_status(lesson.id, "disabled", kind)
        forbidden = [Path(project).name] if project is not None else []
        evidence = {"examples": operations[:2], "wish": wish, "forbidden": forbidden}
        return add_lesson(kind, negative_rule(kind, wish, operations), source="user_chat", evidence=evidence)
    except Exception as error:  # noqa: BLE001 - learning never disturbs the chat
        LOGGER.info("assistant knowledge: feedback lesson not stored (%s)", type(error).__name__)
        return None


def feedback_async(kind: str, wish: str, ops: Any, *, positive: bool, **kwargs: Any) -> threading.Thread | None:
    """:func:`feedback_lesson` on a background thread, or at once when ``SAMCLOUD_AI_KNOWLEDGE_SYNC=1``."""
    operations = op_dicts(ops)
    if os.environ.get(ENV_SYNC, "") == "1":
        feedback_lesson(kind, wish, operations, positive=positive, **kwargs)
        return None
    thread = threading.Thread(target=feedback_lesson, args=(kind, wish, operations),
                              kwargs={"positive": positive, **kwargs}, name="ai-knowledge-feedback", daemon=True)
    thread.start()
    return thread


__all__ = ["capture_async", "capture_chat_lesson", "feedback_async", "feedback_lesson", "generalize",
           "learning_enabled", "negative_rule", "op_dicts", "template_rule"]
