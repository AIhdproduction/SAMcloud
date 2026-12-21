# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Batch size and prompt budget of the automatic review from the model's context window.

A larger context lets the review look at more objects per turn and at more photos per object. :func:`review_budget`
turns a context size into the numbers a review turn needs; with Ollama the context is the ``num_ctx`` the GPU memory
plan picked at the start of the review (``samcloud.assistant.review.last_gpu_plan`` / ``OllamaProvider.plan_context``),
with cloud models the provider's window (:data:`CLOUD_CONTEXT`).

Token figures are estimates (``samcloud.assistant.providers.base.estimate_tokens`` uses ~4 characters per token):

* fixed part of every turn: system prompt + review context + tool schemas (:data:`FIXED_PROMPT_TOKENS`) and the answer
  (:data:`OUTPUT_TOKENS`);
* per object: its payload line plus room for one ``element_photos`` call (``IMAGES_PER_PHOTO_CALL`` crops of
  ~``IMAGE_TOKENS`` tokens each) and two measuring tool results (:data:`TOKENS_PER_OBJECT`).

Pure functions, no I/O.
"""

from __future__ import annotations

from typing import Any

FIXED_PROMPT_TOKENS = 9000  # system prompt + review context + tool schemas of one turn
OUTPUT_TOKENS = 4096  # answer of one turn (max_output_tokens)
IMAGE_TOKENS = 600  # one photo crop (768 px longest side) for a qwen3.5-style vision encoder (patch 16, merge 2)
IMAGES_PER_PHOTO_CALL = 3  # crops one element_photos call returns
TOOL_RESULT_TOKENS = 700  # one measuring tool result (fit, profile, points)
PAYLOAD_TOKENS = 350  # one object's line in the batch prompt
TOKENS_PER_OBJECT = PAYLOAD_TOKENS + IMAGES_PER_PHOTO_CALL * IMAGE_TOKENS + 2 * TOOL_RESULT_TOKENS + 200
MIN_BATCH = 3
DEFAULT_MAX_BATCH = 12
CLOUD_CONTEXT = {"claude_code": 200_000, "anthropic": 200_000, "openai": 128_000, "openrouter": 128_000}
DEFAULT_CONTEXT = 32_768


# Only the automatic budgets grow. Explicit non-default limits, including zero, stay in force.
AUTO_TIME_CAP_S = 8 * 3600
ADAPTIVE_POOLS = (
    "review_edit_reserve_calls", "review_photo_reserve_calls", "review_attempts_total",
    "review_photo_phase_max_furniture", "review_photo_phase_max_walls", "review_photo_phase_max_outdoor",
    "review_gate_trials", "review_gate_repair_calls",
)


def adaptive_limits(settings: Any, elements: int, defects: int) -> dict[str, int]:
    """Add up to four quarters for large inventories and failing checks, at most twice each default."""
    from samcloud.assistant.settings import AssistantSettings

    defaults = AssistantSettings()
    quarters = min(4, max(0, elements) // 100 + (max(0, defects) + 4) // 5)
    limits = {}
    for name in ADAPTIVE_POOLS:
        base = getattr(defaults, name)
        value = getattr(settings, name, base)
        limits[name] = base + base * quarters // 4 if value == base else value
    return limits


def reported_window(*values: Any) -> int:
    """First positive integer token count in endpoint metadata, or zero if unknown."""
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            continue
        try:
            window = int(value)
        except ValueError:
            continue
        if window > 0:
            return window
    return 0


def model_window(entry: Any) -> int:
    """Context length advertised for a specific model in a compatible model list."""
    if not isinstance(entry, dict):
        return 0
    meta = entry.get("meta")
    return reported_window(entry.get("context_length"), entry.get("max_model_len"),
                           meta.get("n_ctx_train") if isinstance(meta, dict) else None)


def context_for(provider: str, num_ctx: int | None = None, settings: Any = None) -> int:
    """The context window to plan with: ``num_ctx`` when known, else the provider's window, else 32k."""
    configured = None
    if provider == "other":
        configured = getattr(settings, "other_context_window", None)
    elif provider == "ollama":
        configured = getattr(settings, "ollama_num_ctx", None)
    return reported_window(num_ctx, configured) or CLOUD_CONTEXT.get(provider, DEFAULT_CONTEXT)


def review_budget(provider: str, num_ctx: int | None = None) -> dict[str, Any]:
    """Budget of one review turn for ``provider`` with a ``num_ctx`` token window (None = the provider's window).

    Keys:

    * ``num_ctx``: the window planned with;
    * ``prompt_tokens``: room for the prompt of one turn including all tool results (window - answer);
    * ``output_tokens``: answer budget;
    * ``batch_size``: objects per turn (``MIN_BATCH`` .. ``MAX_BATCH``); 32k -> 5, 64k -> 12 with Ollama;
    * ``photo_calls``: ``element_photos`` calls one turn can afford (at least 1 per 2 objects when the window allows);
    * ``images_per_call``: crops per photo call;
    * ``tool_result_tokens``: budget for all tool results of one turn (prompt minus the fixed part and the payload).
    """
    window = context_for(provider, num_ctx)
    prompt = max(1024, window - OUTPUT_TOKENS)
    variable = max(0, prompt - FIXED_PROMPT_TOKENS)
    cap = DEFAULT_MAX_BATCH
    batch = max(MIN_BATCH, min(cap, variable // TOKENS_PER_OBJECT))
    tool_tokens = max(0, variable - batch * PAYLOAD_TOKENS)
    photo_calls = max(1, tool_tokens // (IMAGES_PER_PHOTO_CALL * IMAGE_TOKENS + 2 * TOOL_RESULT_TOKENS))
    return {"num_ctx": window, "prompt_tokens": prompt, "output_tokens": OUTPUT_TOKENS, "batch_size": int(batch),
            "photo_calls": int(min(photo_calls, batch * 2)), "images_per_call": IMAGES_PER_PHOTO_CALL,
            "tool_result_tokens": int(tool_tokens)}


__all__ = ["CLOUD_CONTEXT", "context_for", "review_budget"]
