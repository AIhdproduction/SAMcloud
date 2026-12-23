# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Guided "Adjust" question without a selection: the assistant looks for the element itself and, when several fit, asks
back with :data:`TOOL_NAME`; the panel then highlights the candidates and the user clicks the right one."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from samcloud.assistant.providers.base import ToolCall, ToolSpec

TOOL_NAME = "ask_which_element"
MAX_CANDIDATES = 8
PROMPT = (
    "The user selected nothing. Find the element the request means yourself (list_elements, the rooms, the photos). If "
    f"exactly one element fits, go on. If several fit, change nothing and call {TOOL_NAME} with a short question in the "
    "user's language and the ids of the candidates: the user sees them highlighted and picks one. If nothing fits, say so."
)


@dataclass
class ExtraTool:
    spec: ToolSpec
    handler: Callable[[Any, ToolCall], Any]


def ask_tool(result: dict[str, Any]) -> ExtraTool:
    """The tool; a valid call writes ``question`` and ``candidates`` (element ids) into ``result``."""

    def handler(ctx: Any, call: ToolCall) -> Any:
        from samcloud.assistant.tools import ToolResult

        known = {str(row.get("id")) for row in ctx.domain.element_list(model=ctx.proposal.plan)}
        asked = [str(item) for item in call.arguments.get("candidates") or []]
        candidates = [item for item in dict.fromkeys(asked) if item in known][:MAX_CANDIDATES]
        if len(candidates) < 2:
            return ToolResult(json.dumps({"error": "candidates needs at least two existing element ids."}), [], True,
                              "assistant.edit.bad_params")
        result["question"] = " ".join(str(call.arguments.get("question") or "").split())[:300]
        result["candidates"] = candidates
        return ToolResult(json.dumps({"ok": True, "note": "The user sees the candidates highlighted. Stop here and end "
                                                          "your answer with the question."}))

    return ExtraTool(ToolSpec(TOOL_NAME, "Ask the user which of several elements is meant; they are highlighted.", {
        "type": "object", "required": ["question", "candidates"], "additionalProperties": False, "properties": {
            "question": {"type": "string", "maxLength": 300},
            "candidates": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": MAX_CANDIDATES,
                           "description": "Element ids."}}}), handler)


__all__ = ["PROMPT", "TOOL_NAME", "ask_tool"]
