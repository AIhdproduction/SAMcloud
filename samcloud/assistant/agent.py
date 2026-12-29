# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Agent loop of the AI assistant: one user sentence + selection -> a checked edit proposal.

:func:`run_turn` talks to the configured provider with the tools of the project's domain
(:mod:`samcloud.assistant.domains`, default indoor) for the active tool tier, executes the tool calls on a proposal of the
domain (never on the model file), runs the domain's QA once the model is done and returns a :class:`TurnResult`.  The
system prompt is built from the domain's vocabulary and the tier (proposal or full-control wording).  It never raises for provider, tool or QA problems: they end up in
``TurnResult.error`` / ``error_kind`` (translated and redacted).  ``plan_model.json`` is only read, never written.

Guards before every request: provider configured and a model chosen, tool support (Ollama), cost limits
(:func:`samcloud.assistant.costs.check_limits` with an upper estimate; Ollama is never limited) and at most
``settings.max_tool_calls`` tool calls per turn.  Images (section slices) are only sent when ``settings.text_only`` is
auto (default) / off and the model reports image support; photos and panoramas are never sent.

Context budget: every request is kept inside :data:`CONTEXT_BUDGET_RATIO` of the model's effective context window
(:func:`context_window`; Ollama: the ``num_ctx`` the adapter sends).  When a prompt would be larger, older tool results
are compressed, older chat turns dropped and the element list shortened (selected / nearby elements stay) -- a request
over the budget is never sent.  When the provider still reports a full context or a repeating model (Ollama "token repeat
limit reached") or the answer comes back empty / truncated, the same question with the same selection is asked ONCE more
in a fresh context (no chat history, short element list, no tool history); ``TurnResult.retried_fresh`` marks that.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from samcloud.app.i18n import current_language, t
from samcloud.assistant import prompts
from samcloud.assistant.costs import (
    UNLIMITED_PROVIDERS,
    CostLedger,
    check_limits,
    cost_of,
    estimate_request_cost,
    price_for,
)
from samcloud.assistant.credentials import KEY_FIELDS, redact
from samcloud.assistant.domains.base import normalize_tier
from samcloud.assistant.edits import Proposal
from samcloud.assistant.focus import load as load_focus
from samcloud.assistant.focus import prompt_parts
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers.base import (
    CHARS_PER_TOKEN,
    BadResponse,
    ChatMessage,
    ToolCall,
    ModelInfo,
    OutputLimitError,
    ProviderError,
    ToolSpec,
    Usage,
    get_provider,
    is_context_error,
)
from samcloud.assistant.qa import QaResult, run_qa
from samcloud.assistant.tools import (
    MANUAL_NOT_ALLOWED_KEY,
    NO_EVIDENCE_KEY,
    ToolResult,
    compact,
    dispatch,
    recovery_hint,
    short_args,
    tool_defs,
    tool_specs,
)
from samcloud.assistant.request_batch import REQUEST_PARAM, RESULT_TOOL
from samcloud.assistant.tool_budget import ABSOLUTE_MAX_CALLS, ToolBudget, base_name

LOGGER = logging.getLogger(__name__)

HISTORY_TURNS = 3  # previous question/answer pairs sent as context (default of settings.context_history_turns)
HISTORY_CHARS = 800  # characters per previous message
IMAGE_CHARS_ESTIMATE = 6000  # an attached image counted as this many characters in the cost / size estimate
QA_DIRNAME = "qa_tmp"
MAX_QA_CORRECTIONS = 1

DEFAULT_CONTEXT_TOKENS = (
    32768  # context window assumed when the provider does not report one
)
# share of the context window a prompt may use. Measured with Ollama qwen3.5:27b (2026-11-29): the character estimate
# (CHARS_PER_TOKEN 3.0) counts ~7 % more tokens than the model really gets for rules + tools (3.2 characters per token)
# and an image crop costs ~270 tokens against the 2000 of IMAGE_CHARS_ESTIMATE, so 0.80 still leaves room to spare.
CONTEXT_BUDGET_RATIO = 0.80
OUTPUT_SHARE = 5  # the answer gets at most 1/OUTPUT_SHARE of the window (16k: 3276 tokens, 32k and more: max_output_tokens)
OUTPUT_MARGIN_TOKENS = 256
OUTPUT_RETRY_FACTOR = 4  # an answer cut off at its limit is asked for once more with up to this many times the tokens,
OUTPUT_RETRY_TOKENS = 16_384  # but at most this, or twice the limit when that is more (a thinking model used 8,038)
MIN_OUTPUT_TOKENS = 256
MIN_CHARS_PER_TOKEN = (
    2.0  # calibration never goes below this (protects against odd usage numbers)
)
ELEMENT_CAPS: tuple[int, ...] = (
    prompts.MAX_CONTEXT_ELEMENTS,
    40,
    20,
    10,
    0,
)  # element-list sizes, largest first
HALF_ELEMENT_CAP = (
    40  # the element list is first cut to this size, then older chat turns are dropped
)
FRESH_ELEMENT_CAP = (
    10  # element list of the fresh-context retry (selection and nearest elements)
)
NOTES_SHARE = 0.10  # the user's project notes use at most this share of the prompt budget (only a small window cuts them)
NOTES_STEPS: tuple[int, ...] = (900, 600, 420, 0)  # characters left for them when the request still does not fit
KEEP_RECENT_TOOL_RESULTS = 2  # newest tool results compressed last
TOOL_RESULT_CHARS: tuple[int, ...] = (
    1500,
    400,
)  # compression steps of tool results (characters)
KEEP_RECENT_EXCHANGES = 1  # newest tool exchanges (model call + its results) kept when older ones are dropped to fit
# review: the system rules (with the goal block), the question and the tool list may use this share of the prompt
# budget; the rest is room for the tool loop (results, photos). Over it the tool descriptions are shortened (names,
# types, enums and required fields stay); the system rules and the question are never shortened.
STATIC_SHARE = 0.60
TOOL_DESCRIPTION_CHARS: tuple[int, ...] = (
    200,
    100,
)  # tool description length per compaction level
PARAMETER_DESCRIPTION_CHARS: tuple[int, ...] = (
    80,
    0,
)  # parameter description length per level (0 = left out)
QA_CORRECTION_CALLS = (
    8  # review: tool calls the QA correction round gets on top of the ones used
)
REQUEST_CALLS_PER_ITEM = (
    12  # collected requests: extra looking calls per additional open request in the turn
)
MAX_RESULT_CALLS_PER_REQUEST = (
    6  # collected requests: enough for 3 QA repairs + soft finding + normal report (+ 1 retry)
)
LIMIT_GRACE_CALLS = (
    4  # review: tool calls refused after the limit before the turn stops
)
REFUSED_GRACE_CALLS = (
    8  # review: refused calls (one pool used up) before the model is asked for its final answer
)
LIMIT_HINT = (
    "The tool-call limit of this turn is reached: no more measuring or looking. If you planned edits, apply them now "
    "(the edit and photo tools keep a reserved budget) and confirm them with rerender_check; otherwise call no more "
    "tools. Then give your final answer: the REVIEW line for the objects of this turn. Your edits so far are kept and "
    "go through the QA."
)
DROPPED_NOTE = (
    "(Context limit: the {count} oldest tool calls of this turn and their results were removed to make room. "
    "Every edit you made so far is kept and stays applied; do not repeat it. Continue with what is not "
    "done yet.)"
)


@dataclass
class TurnResult:
    """Outcome of one assistant turn (also what the UI shows).

    ``context_window`` is the effective context window (tokens) of the model, ``prompt_tokens`` the estimated size of the
    largest request of this turn, ``retried_fresh`` True when the question was asked again in a fresh chat context after a
    context / repetition error (a note says so).
    """

    reply: str = ""
    proposal: Proposal | None = None
    summary: list[dict[str, Any]] = field(default_factory=list)
    qa: QaResult | None = None
    needs_confirmation: bool = False
    asks_manual: bool = False
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    error_kind: str | None = None
    limit_reset: float | None = None  # epoch time of a limit reset worth waiting for (samcloud.assistant.limit_wait)
    provider: str = ""
    model: str = ""
    notes: list[str] = field(default_factory=list)
    retried_fresh: bool = False
    context_window: int | None = None
    prompt_tokens: int = 0
    # full control: the service applied the proposal directly after the passed QA (history entry ``edit_id``)
    applied: bool = False
    edit_id: str | None = None
    tier: str = "elements"
    # element changes of a proposal the QA rejected (discarded after the correction round); the point cloud the turn
    # loaded (not serialised; the automatic review hands it to its next turn); model turns of an agentic provider
    rejected_changes: int = 0
    # The QA findings that rejected edits of this turn (whole turn or salvage drops), for the report / log
    rejected_findings: list[dict[str, Any]] = field(default_factory=list)
    cloud: Any = field(default=None, repr=False, compare=False)
    model_turns: int = 0
    # automatic review: {element id: reason} of the applied edit calls and the turn's tool counters
    edit_reasons: dict[str, str] = field(default_factory=dict)
    tool_stats: dict[str, int] = field(default_factory=dict)
    # automatic review: the turn's tool budget (samcloud.assistant.tool_budget.ToolBudget.to_dict: pools, refusals)
    tool_budget: dict[str, Any] = field(default_factory=dict)
    # apply mode "Auto": the verdict of samcloud.assistant.auto_apply (numbers + text for the answer box)
    auto: dict[str, Any] | None = None
    # the provider session of this turn (agentic providers), whether it continued a stored one, the tools offered
    session_id: str = ""
    session_resumed: bool = False
    session_seeded: bool = False
    tool_names: list[str] = field(default_factory=list)
    output_retried: bool = False  # an answer that was cut off was asked for again with a larger output limit
    images_seen: bool = False  # the user's own photos went to the model with the question
    notes_cut: bool = False  # the user's project notes were shortened or left out to fit a small context window
    notes_missing: list[int] = field(default_factory=list)  # numbers of the notes the last request did not carry in full
    # guided question without a selection: {"question", "candidates": [element ids]} when the assistant asks back
    asked: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view for the UI (no proposal object, no plan data beyond the summary)."""
        return {
            "reply": self.reply,
            "summary": self.summary,
            "needs_confirmation": self.needs_confirmation,
            "asks_manual": self.asks_manual,
            "has_proposal": self.proposal is not None,
            "qa": None
            if self.qa is None
            else {
                "ok": self.qa.ok,
                "new_findings": self.qa.new_findings,
                "summary": self.qa.summary,
            },
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "cache_read_tokens": self.usage.cache_read_tokens,
                "cache_write_tokens": self.usage.cache_write_tokens,
            },
            "rejected_changes": self.rejected_changes,
            "cost_usd": self.cost_usd,
            "tool_log": self.tool_log,
            "error": self.error,
            "error_kind": self.error_kind,
            "provider": self.provider,
            "model": self.model,
            "notes": list(self.notes),
            "retried_fresh": self.retried_fresh,
            "context_window": self.context_window,
            "prompt_tokens": self.prompt_tokens,
            "applied": self.applied,
            "edit_id": self.edit_id,
            "tier": self.tier,
        }


class _Stop(Exception):
    """Ends the loop with a translated message (no proposal)."""

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind


class _ContextFull(Exception):
    """The prompt does not fit the budget even after every reduction (nothing was sent)."""

    def __init__(self, tokens: int, budget: int) -> None:
        super().__init__(f"{tokens} > {budget}")
        self.tokens = tokens
        self.budget = budget


class _EmptyAnswer(Exception):
    """The model answered nothing (no text, no tool call) or was cut off -- typical for an overflowing context."""


_CONTEXT_PROBLEMS = (ProviderError, _ContextFull, _EmptyAnswer)

_CHECK_TOOLS = frozenset({"element_fit", "room_check", "rerender_check", "compare_to_photos", "request_result"})
_PHOTO_TOOLS = frozenset({
    "element_photos", "photos_at", "best_photos", "photo_evidence", "photo_overlay", "mismatch_hotspots",
    "facade_elevation",
})
_CLOUD_TOOLS = frozenset({
    "points_in_box", "section", "fit_surface", "measure_tree", "cloud_quality", "unmodelled_clusters",
    "furniture_shape_probe", "object_dossier", "splat_view",
})
_EDIT_PREFIXES = (
    "add_", "move_", "set_", "delete_", "rename_", "rotate_", "resize_", "split_", "merge_", "extend_",
    "align_", "convert_", "fit_furniture", "refit_", "apply_to_", "close_", "fill_", "offset_", "adjust_",
    "rebuild_", "place_",
)


def classify_tool_step(tool_name: str, *, is_edit: bool = False) -> str:
    """Plain-word activity category for a tool call (no tool names or arguments leak to the UI)."""
    short = str(tool_name or "").rsplit("__", 1)[-1]
    if short in _CHECK_TOOLS:
        return "checks_change"
    if is_edit or short.startswith(_EDIT_PREFIXES):
        return "prepares_change"
    if short in _PHOTO_TOOLS or "photo" in short:
        return "looks_photos"
    if short in _CLOUD_TOOLS or any(word in short for word in ("splat", "cloud", "points", "section")):
        return "looks_cloud"
    return "reads_plan"


@dataclass
class ActivityProgress:
    """Live step and sign-of-life state of one running assistant turn or request batch."""

    started_at: float = field(default_factory=time.monotonic)
    last_activity_at: float = field(default_factory=time.monotonic)
    steps: int = 0
    step_key: str = "waiting"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def touch(self, step_key: str | None = None) -> None:
        now = time.monotonic()
        with self._lock:
            self.last_activity_at = now
            if step_key is not None:
                self.step_key = step_key

    def tool_started(self, tool_name: str, *, is_edit: bool = False) -> None:
        key = classify_tool_step(tool_name, is_edit=is_edit)
        now = time.monotonic()
        with self._lock:
            self.last_activity_at = now
            self.steps += 1
            self.step_key = key

    def tool_finished(self) -> None:
        self.touch()

    def snapshot(self) -> tuple[float, float, int, str]:
        with self._lock:
            return self.started_at, self.last_activity_at, self.steps, self.step_key


# ------------------------------------------------------------------------------------------------------ context budget


@dataclass
class ContextBudget:
    """Token budget of the requests of one turn."""

    window: int
    prompt_tokens: int
    max_output: int
    chars_per_token: float = CHARS_PER_TOKEN

    def tokens(self, chars: int) -> int:
        return int(max(0, chars) / self.chars_per_token) + 1

    def calibrate(self, chars: int, input_tokens: int) -> None:
        """Use the real token count of a request when it shows more tokens per character (never fewer)."""
        if input_tokens > 0 and chars > 0:
            ratio = chars / float(input_tokens)
            if ratio < self.chars_per_token:
                self.chars_per_token = max(MIN_CHARS_PER_TOKEN, ratio)

    @contextmanager
    def request(self, chars: int) -> Iterator[None]:
        """Learn from a rejected prompt before the caller retries with the same budget."""
        try:
            yield
        except ProviderError as error:
            match = re.search(r"\bprompt is too long:\s*([1-9][0-9]*)\s+tokens\b", str(error), re.I)
            if match and is_context_error(error):
                self.calibrate(chars, int(match[1]))
                # Even at the ratio floor, leave headroom below the size the server refused.
                retry_limit = max(512, int(self.tokens(chars) * CONTEXT_BUDGET_RATIO))
                self.prompt_tokens = min(self.prompt_tokens, retry_limit)
            raise


def context_budget(window: int, max_tokens: int) -> ContextBudget:
    """Budget for a context window: prompts up to :data:`CONTEXT_BUDGET_RATIO` of it, the answer always fits."""
    window = max(1024, int(window))
    max_output = max(MIN_OUTPUT_TOKENS, min(int(max_tokens), window // OUTPUT_SHARE))
    prompt = min(
        int(window * CONTEXT_BUDGET_RATIO), window - max_output - OUTPUT_MARGIN_TOKENS
    )
    return ContextBudget(
        window=window, prompt_tokens=max(512, prompt), max_output=max_output
    )


def larger_output(budget: ContextBudget, input_tokens: int, limit: int) -> int:
    """Output limit for asking again after an answer was cut off at ``limit``; 0 when the context window has no room for
    clearly more, which means the window itself is full."""
    room = budget.window - input_tokens - OUTPUT_MARGIN_TOKENS
    if room < 2 * limit:
        return 0
    return min(room, OUTPUT_RETRY_FACTOR * limit, max(OUTPUT_RETRY_TOKENS, 2 * limit))


def context_window(provider: Any, info: ModelInfo, settings: Any = None) -> int:
    """Effective context window (tokens): what the adapter uses (Ollama ``num_ctx``), else the model's reported context
    length, else :data:`DEFAULT_CONTEXT_TOKENS`."""
    method = getattr(provider, "context_window_for", None)
    if callable(method):
        try:
            value = int(method(info))
        except Exception:  # noqa: BLE001 - a broken adapter hint must not stop the turn
            value = 0
        if value > 0:
            return value
    from samcloud.assistant.review_budget import context_for

    return context_for(getattr(provider, "name", ""), info.context_length, settings)


class _Conversation:
    """The messages of one attempt: system rules, context (element list), chat history, the question, the tool loop."""

    def __init__(
        self,
        system: str,
        context_for: Callable[[int], str],
        element_cap: int,
        history: list[ChatMessage],
        prompt: str,
    ) -> None:
        self.system = ChatMessage("system", system)
        self._context_for = context_for
        self.element_cap = element_cap
        self.context = ChatMessage("user", context_for(element_cap))
        self.history = list(history)
        self.prompt = ChatMessage("user", prompt)
        self.loop: list[ChatMessage] = []
        # (context text with the project notes, notes shortened, notes left out), longest first (see shorten_notes)
        self.versions: list[tuple[str, bool, list[int]]] = [("", False, [])]
        self.version = 0
        self.dropped = 0  # tool calls removed from the loop to fit the budget (their edits stay in the proposal)
        self.drop_note: ChatMessage | None = None
        self.full_tools: list[ToolSpec] | None = (
            None  # the tool list before its descriptions were shortened
        )
        self.tool_level = 0  # compaction level of the tool descriptions (0 = full)

    def messages(self) -> list[ChatMessage]:
        context = [self.context] if self.context.content else []
        return [self.system, *context, *self.history, self.prompt, *self.loop]

    def shorten_notes(self) -> bool:
        """The next shorter version of the user's project notes (the last reduction before giving up)."""
        if self.version + 1 >= len(self.versions):
            return False
        self.version += 1
        self.context.content = self._context_for(self.element_cap)
        return True

    def note_state(self, result: TurnResult) -> None:
        """What of the project notes the request about to be sent carries."""
        _text, result.notes_cut, missing = self.versions[self.version]
        result.notes_missing = list(missing)

    def shrink_elements(self, floor: int = 0) -> bool:
        smaller = [cap for cap in ELEMENT_CAPS if floor <= cap < self.element_cap]
        if not smaller:
            return False
        self.element_cap = smaller[0]
        self.context.content = self._context_for(self.element_cap)
        return True


def compress_tool_result(text: str, limit: int) -> str:
    """A tool result of at most about ``limit`` characters: JSON re-compacted (fewer list items, 2 decimals), else cut."""
    if len(text) <= limit:
        return text
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if value is not None:
        for max_list in (10, 4, 2):
            candidate = json.dumps(
                compact(value, digits=2, max_list=max_list),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if len(candidate) <= limit:
                return candidate
    return json.dumps(
        {"truncated": True, "preview": text[: max(0, limit - 40)]}, ensure_ascii=False
    )


def _compress(messages: list[ChatMessage], limit: int) -> bool:
    changed = False
    for message in messages:
        if len(message.content or "") > limit:
            message.content = compress_tool_result(message.content, limit)
            changed = True
    return changed


def _short_text(text: Any, limit: int) -> str:
    """``text`` in at most ``limit`` characters: whole sentences when one ends in the last two thirds, else cut."""
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    cut = value[:limit]
    stop = max(cut.rfind(". "), cut.rfind("; "))
    if stop >= limit // 3:
        return cut[: stop + 1]
    return cut[: max(1, limit - 1)].rstrip() + "…"


def _strip_descriptions(value: Any, limit: int) -> Any:
    """A JSON schema with every ``description`` text cut to ``limit`` characters (0 = left out); names, types, enums,
    ranges and required fields stay."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if key == "description" and isinstance(item, str):
                if limit > 0:
                    result[key] = _short_text(item, limit)
            else:
                result[key] = _strip_descriptions(item, limit)
        return result
    if isinstance(value, list):
        return [_strip_descriptions(item, limit) for item in value]
    return value


def compact_tool_specs(tools: list[ToolSpec], level: int) -> list[ToolSpec]:
    """The tool list with shorter descriptions: level 1 = first sentences (:data:`TOOL_DESCRIPTION_CHARS`) and short
    parameter notes, level 2 = one short sentence and no parameter notes; level 0 = unchanged."""
    index = min(int(level), len(TOOL_DESCRIPTION_CHARS)) - 1
    if index < 0:
        return list(tools)
    return [
        ToolSpec(
            spec.name,
            _short_text(spec.description, TOOL_DESCRIPTION_CHARS[index]),
            _strip_descriptions(spec.parameters, PARAMETER_DESCRIPTION_CHARS[index]),
        )
        for spec in tools
    ]


def _compact_tools(conv: _Conversation, tools: list[ToolSpec]) -> bool:
    """One compaction level more for ``tools`` (changed in place); False when the shortest level is reached."""
    if conv.full_tools is None:
        conv.full_tools = list(tools)
    if conv.tool_level >= len(TOOL_DESCRIPTION_CHARS):
        return False
    conv.tool_level += 1
    tools[:] = compact_tool_specs(conv.full_tools, conv.tool_level)
    return True


def _drop_oldest_exchange(conv: _Conversation) -> bool:
    """Remove the oldest tool exchange of the loop (the model's tool calls and the results / photos after them; the
    newest :data:`KEEP_RECENT_EXCHANGES` stay). The edits of those calls stay in the proposal; a note tells the model."""
    loop = conv.loop
    starts = [
        index for index, message in enumerate(loop) if message.role == "assistant"
    ]
    ranges = [
        (start, starts[k + 1] if k + 1 < len(starts) else len(loop))
        for k, start in enumerate(starts)
        if loop[start].tool_calls
    ]
    if len(ranges) <= KEEP_RECENT_EXCHANGES:
        return False
    start, end = ranges[0]
    conv.dropped += max(1, len(loop[start].tool_calls))
    del loop[start:end]
    if conv.drop_note is None:
        conv.drop_note = ChatMessage("user", "")
        loop.insert(0, conv.drop_note)
    conv.drop_note.content = DROPPED_NOTE.format(count=conv.dropped)
    return True


def _shrink_steps(
    conv: _Conversation, tool_list: list[ToolSpec] | None = None
) -> Iterator[None]:
    """Reductions in the order of least loss; yields after each one.  Photos and details go first (older photos, older
    tool results, the chat history, the newest photos, older tool exchanges), then the tool descriptions; the system
    rules (the review's goal block) and the question are never shortened."""
    tools = [message for message in conv.loop if message.role == "tool"]
    pictures = [message for message in conv.loop if message.images]
    if (
        len(pictures) > 1
    ):  # photos of earlier steps first: the model has looked at them already
        _strip_images(pictures[:-1])
        yield
    if _compress(tools[:-KEEP_RECENT_TOOL_RESULTS], TOOL_RESULT_CHARS[0]):
        yield
    while conv.shrink_elements(floor=HALF_ELEMENT_CAP):
        yield
    while conv.history:
        del conv.history[0]
        yield
    while conv.shrink_elements(floor=FRESH_ELEMENT_CAP):
        yield
    for limit in TOOL_RESULT_CHARS:
        if _compress(tools, limit):
            yield
    if any(message.images for message in conv.loop):
        _strip_images(conv.loop)
        yield
    while _drop_oldest_exchange(conv):
        yield
    while tool_list is not None and _compact_tools(conv, tool_list):
        yield
    while conv.shrink_elements():
        yield
    while conv.shorten_notes():
        yield


def _fit_static(
    conv: _Conversation, tools: list[ToolSpec], budget: ContextBudget
) -> int:
    """Shorten the tool descriptions (in place) until system rules + question + tools use at most :data:`STATIC_SHARE`
    of the prompt budget, so the tool loop keeps room; returns the compaction level.  The system rules (with the goal
    block) and the question stay complete."""
    if conv.full_tools is None:
        conv.full_tools = list(tools)
    limit = budget.prompt_tokens * STATIC_SHARE
    while budget.tokens(
        _prompt_chars([conv.system, conv.prompt], tools)
    ) > limit and _compact_tools(conv, tools):
        pass
    return conv.tool_level


_CHAT_PHOTO_TOOLS = frozenset({
    "element_photos", "photos_at", "splat_view", "best_photos",
    "photo_overlay", "mismatch_hotspots", "compare_to_photos",
    "scene_overview", "facade_elevation",
})
_CHAT_EVIDENCE_TOOLS = frozenset({
    "element_photos", "photos_at", "splat_view", "wall_continuation", "wall_behind",
})


def _extra_from_tool_def(tool_def: Any) -> Any:
    """Wrap an existing read-only ``ToolDef`` as an ``ExtraTool`` without duplicating its handler."""
    from samcloud.assistant.review_learning import ExtraTool

    spec = ToolSpec(tool_def.name, tool_def.description, copy.deepcopy(tool_def.parameters))

    def handler(ctx: Any, call: Any) -> Any:
        args = dict(call.arguments) if isinstance(call.arguments, dict) else {}
        return tool_def.handler(ctx, call, args)

    return ExtraTool(spec, handler)


def _chat_evidence_tools(domain: Any, project: Path | None) -> list[Any]:
    """Read-only evidence tools reused from the automatic review for vision chat / request turns."""
    kind = str(getattr(domain, "kind", "") or "indoor")
    tools: list[Any] = []
    if kind == "outdoor":
        try:
            from samcloud.assistant.review_tools_outdoor import outdoor_review_read_tools

            for tool_def in outdoor_review_read_tools():
                if tool_def.name == "element_photos":
                    tools.append(_extra_from_tool_def(tool_def))
        except Exception as error:  # noqa: BLE001 - optional evidence tools
            LOGGER.info("assistant: outdoor evidence tools unavailable (%s)", type(error).__name__)
    else:
        try:
            from samcloud.assistant.review_tools import review_read_tools

            for tool_def in review_read_tools():
                if tool_def.name in ("element_photos", "photos_at", "wall_continuation", "wall_behind"):
                    tools.append(_extra_from_tool_def(tool_def))
        except Exception as error:  # noqa: BLE001 - optional evidence tools
            LOGGER.info("assistant: indoor evidence tools unavailable (%s)", type(error).__name__)
    if project is not None:
        try:
            from samcloud.assistant import splat_view

            if not splat_view.unavailable(project):
                tools.append(splat_view.tool())
        except Exception as error:  # noqa: BLE001 - optional splat_view
            LOGGER.info("assistant: splat_view unavailable (%s)", type(error).__name__)
    return tools


def turn_tools(
    domain: Any,
    tier: str,
    *,
    images_allowed: bool,
    review: bool,
    window: int,
    extra_tools: list[Any] | None = None,
    project: Path | str | None = None,
) -> tuple[list[ToolSpec], dict[str, Any]]:
    """(tool specs, {name: extra tool}) of a turn: the domain tools (a review with a small window gets the lean set,
    :data:`LEAN_REVIEW_WINDOW`), evidence tools for vision chat/request turns when the window allows, plus the run's
    own tools that do not clash with them."""
    small_window = int(window) < LEAN_REVIEW_WINDOW
    tools = tool_specs(
        domain,
        tier,
        images_allowed=images_allowed,
        review=review,
        lean=review and small_window,
    )
    if not review:
        if not images_allowed:
            tools = [spec for spec in tools if spec.name not in _CHAT_PHOTO_TOOLS]
        if small_window:
            tools = [spec for spec in tools if spec.name not in _CHAT_EVIDENCE_TOOLS]
        elif images_allowed:
            resolved_project = Path(project) if project is not None else getattr(domain, "project", None)
            extra_tools = [*(extra_tools or []), *_chat_evidence_tools(domain, resolved_project)]
    known = {spec.name for spec in tools}
    extra = {
        tool.spec.name: tool
        for tool in (extra_tools or [])
        if tool.spec.name not in known
    }
    return [*tools, *(tool.spec for tool in extra.values())], extra


def review_context_plan(
    system: str, tools: list[ToolSpec], prompt: str | int, window: int, max_tokens: int
) -> dict[str, int]:
    """Estimated tokens of a review turn before its tool loop, with the same budget and tool shortening as
    :func:`run_turn`: ``{"window", "prompt_budget", "max_output", "system", "tools", "tool_level", "prompt", "room"}``;
    ``room`` is what is left for tool results and photos.  ``prompt`` is the question or its estimated tokens."""
    budget = context_budget(window, max_tokens)
    question = prompt if isinstance(prompt, str) else ""
    conv = _Conversation(system, lambda cap: "", 0, [], question)
    tools = list(tools)
    prompt_tokens = (
        budget.tokens(len(question)) if isinstance(prompt, str) else int(prompt)
    )
    if not isinstance(
        prompt, str
    ):  # an estimate: the question counted as that many characters
        conv.prompt.content = " " * int(prompt_tokens * budget.chars_per_token)
    level = _fit_static(conv, tools, budget)
    system_tokens = budget.tokens(len(system))
    tool_tokens = budget.tokens(_prompt_chars([], tools))
    return {
        "window": budget.window,
        "prompt_budget": budget.prompt_tokens,
        "max_output": budget.max_output,
        "system": system_tokens,
        "tools": tool_tokens,
        "tool_level": level,
        "prompt": prompt_tokens,
        "room": budget.prompt_tokens - system_tokens - tool_tokens - prompt_tokens,
    }


def _fit(conv: _Conversation, tools: list[ToolSpec], budget: ContextBudget,
         messages: Callable[[], list[ChatMessage]] | None = None) -> int:
    """Shrink ``conv`` (and, last, the tool descriptions of ``tools``, in place) until its estimated size fits
    ``budget.prompt_tokens``; returns the estimated prompt tokens.  The system message is never changed."""
    messages = messages or conv.messages
    tokens = budget.tokens(_prompt_chars(messages(), tools))
    if tokens <= budget.prompt_tokens:
        return tokens
    for _ in _shrink_steps(conv, tools):
        tokens = budget.tokens(_prompt_chars(messages(), tools))
        if tokens <= budget.prompt_tokens:
            return tokens
    raise _ContextFull(tokens, budget.prompt_tokens)


# ----------------------------------------------------------------------------------------------------------- helpers


def _secrets(creds: dict[str, Any] | None) -> tuple[str, ...]:
    """The non-empty key / token values of ``creds`` (the Ollama address is not a secret) for :func:`redact`."""
    return tuple(
        str(creds.get(name) or "").strip()
        for name in KEY_FIELDS.values()
        if creds and str(creds.get(name) or "").strip()
    )


def _effort_of(settings: Any) -> str:
    """The provider effort / thinking level of the settings ("" = the provider's default)."""
    try:
        return str(getattr(settings, "effort", "") or "").strip()
    except Exception:  # noqa: BLE001 - odd settings objects fall back to the provider default
        return ""


def _history(
    history_messages: list[Any] | None,
    secrets: tuple[str, ...] = (),
    turns: int = HISTORY_TURNS,
) -> list[ChatMessage]:
    """The last ``turns`` previous user / assistant message pairs (short, text only) as chat messages."""
    count = max(0, int(turns)) * 2
    if count == 0:
        return []
    messages: list[ChatMessage] = []
    for item in list(history_messages or [])[-count:]:
        if isinstance(item, ChatMessage):
            role, text = item.role, item.content
        elif isinstance(item, dict):
            role, text = (
                str(item.get("role") or ""),
                str(item.get("text") or item.get("content") or ""),
            )
        else:
            continue
        if role not in ("user", "assistant") or not text.strip():
            continue
        if len(text) > HISTORY_CHARS:
            text = text[: HISTORY_CHARS - 3] + "..."
        messages.append(ChatMessage(role, redact(text, secrets)))
    return messages


def _prompt_chars(messages: list[ChatMessage], tools: list[ToolSpec]) -> int:
    total = 0
    for message in messages:
        total += len(message.content or "")
        for call in message.tool_calls:
            total += len(call.name) + len(json.dumps(call.arguments, default=str))
        total += IMAGE_CHARS_ESTIMATE * len(message.images)
    total += sum(
        len(spec.name) + len(spec.description) + len(json.dumps(spec.parameters))
        for spec in tools
    )
    return total


def _strip_images(messages: list[ChatMessage]) -> None:
    for message in messages:
        if message.images:
            message.images = []


def _error_result(
    result: TurnResult, message: str, kind: str, secrets: tuple[str, ...] = ()
) -> TurnResult:
    result.error = redact(message, secrets)
    result.error_kind = kind
    result.proposal = None
    result.summary = []
    result.needs_confirmation = False
    if not result.reply:
        result.reply = result.error
    return result


def _add_cost(
    result: TurnResult, usage: Usage, price: Any, ledger: CostLedger | None
) -> None:
    result.usage.input_tokens += int(usage.input_tokens or 0)
    result.usage.output_tokens += int(usage.output_tokens or 0)
    result.usage.cache_read_tokens += int(getattr(usage, "cache_read_tokens", 0) or 0)
    result.usage.cache_write_tokens += int(getattr(usage, "cache_write_tokens", 0) or 0)
    cost = cost_of(usage, price)
    if cost is None:
        return
    result.cost_usd = (result.cost_usd or 0.0) + cost
    if result.provider in UNLIMITED_PROVIDERS:
        return  # Ollama / the Claude subscription are not billed per token: nothing for the daily ledger
    if ledger is not None and cost > 0:
        try:
            ledger.add(cost)
        except OSError as error:
            LOGGER.warning(
                "assistant: cost ledger not written (%s)", type(error).__name__
            )


def _cut_off(limit: int) -> Exception:
    """What an empty answer means: its output limit was too small (``limit``), or the context is full (0)."""
    return _Stop(t("assistant.agent.output_limit", tokens=limit), "output_limit") if limit else _EmptyAnswer()


def _is_context_problem(error: BaseException) -> bool:
    if isinstance(error, ProviderError):
        return is_context_error(error)
    return isinstance(error, (_ContextFull, _EmptyAnswer))


def _describe_context_problem(error: BaseException, budget: ContextBudget) -> str:
    if isinstance(error, _ContextFull):
        return t(
            "assistant.agent.context_full", tokens=error.tokens, window=budget.window
        )
    if isinstance(error, _EmptyAnswer):
        return t("assistant.agent.empty_answer")
    return str(error)


def _resolve_tier(domain: Any, settings: Any) -> str:
    from samcloud.assistant.domains.registry import resolve_tier

    return resolve_tier(domain, settings)


def _domain_qa(domain: Any, proposal: Any, base: Any, work_dir: Path) -> QaResult:
    """QA of a proposal through its domain.  The indoor plan QA goes through this module's ``run_qa`` (the name tests
    replace); other domains run their own :meth:`~samcloud.assistant.domains.base.AssistantDomain.run_qa`."""
    if getattr(domain, "kind", "") == "indoor":
        return run_qa(proposal.plan, baseline=base, work_dir=work_dir)
    return domain.run_qa(proposal, base, work_dir=work_dir)


# ---------------------------------------------------------------------------------------------------------- run_turn


def run_turn(
    *,
    project: Path | str,
    level_id: str,
    prompt: str,
    selection: list[dict[str, Any]] | None,
    settings: Any,
    creds: dict[str, Any],
    provider: Any = None,
    allow_manual: bool = False,
    history_messages: list[Any] | None = None,
    plan: Any = None,
    ledger: CostLedger | None = None,
    cloud: Any = None,
    domain: Any = None,
    tier: str | None = None,
    system_extra: str | None = None,
    review: bool = False,
    extra_tools: list[Any] | None = None,
    session: Any = None,
    images: list[bytes] | None = None,
    markings: list[dict[str, Any]] | None = None,
    context_extra: str = "",
    requests: Any = None,
    progress: Any = None,
) -> TurnResult:
    """One assistant turn; never raises for provider / tool / QA problems and never writes ``plan_model.json``.

    ``extra_tools`` are tools of this run that do not belong to the domain (the automatic review's helper scripts):
    objects with ``spec`` (a :class:`ToolSpec`) and ``handler(ctx, call) -> ToolResult``.  They are offered next to the
    domain's tools; what they change, they change through the normal edit tools on the turn's proposal, so the QA
    after the answer judges it like every other edit.

    ``review`` marks a turn of the automatic review: every edit tool needs a ``reason`` (an edit without one is
    refused), the chat notes about the user's confirmation are left out of the tool descriptions and the per-turn
    context message is the review's own prompt (no second element list).

    It only reads the plan; re-applying accepted edits after a pipeline recompute (``ensure_applied``) is done by
    :meth:`samcloud.assistant.service.AssistantService.ask`, never here.  Every text it returns or sends is redacted with
    the stored keys and the non-empty key values of ``creds``.

    ``plan`` (optional) is the base plan to work on (default: ``plan_model.json`` of the level); ``ledger`` the
    project's :class:`CostLedger` (default: the one of ``project``); ``cloud`` an already loaded point cloud.
    ``domain`` is the project's :class:`~samcloud.assistant.domains.base.AssistantDomain` (default: the indoor plan of
    the level); ``tier`` the tool tier (default: :func:`~samcloud.assistant.domains.registry.resolve_tier` of the
    domain and the settings); ``system_extra`` is appended to the system prompt (e.g. the automatic review rules).

    Agentic providers (``provider.agentic``, the Claude subscription) run the tool loop themselves through
    ``provider.run_agent``; the tools, the QA (with its one correction round) and the cost accounting stay the same.

    ``images`` (the user's own photos) go with the question to a model that sees images; ``markings`` (places where the
    user says something is missing) give the ``add_*`` tools a ``marking`` parameter; ``context_extra`` is appended to
    the context message.  Without them prompt and tools are unchanged.

    ``requests`` (:class:`samcloud.assistant.request_batch.RequestBatch`, optional): the turn works on several collected
    requests.  The edits stay in the batch, taken apart per request (``settle``); the result carries no proposal.

    ``session`` (:class:`samcloud.assistant.review_session.ChatSession`, optional): the stored provider session to
    continue (``resume_id``: only a provider whose ``run_agent`` takes ``resume`` and only when every tool of this turn
    was offered in that session) and the compact summary (``seed``) that starts a new session instead -- for every
    other provider, an incompatible tool list or a resume that fails.  The outcome is written back to ``session`` and
    to ``TurnResult.session_id`` / ``session_resumed`` / ``session_seeded``.
    """
    project = Path(project)
    language = current_language()
    model = str(getattr(settings, "model", "") or "").strip()
    provider_name = str(getattr(settings, "provider", "") or "")
    if provider_name == "other" and not model:
        model = str(getattr(settings, "other_model", "") or "").strip()
    result = TurnResult(provider=provider_name, model=model)
    secrets = _secrets(creds)
    try:
        return _run(
            result,
            project=project,
            level_id=str(level_id),
            prompt=redact(str(prompt or ""), secrets),
            selection=list(selection or []),
            settings=settings,
            creds=creds or {},
            provider=provider,
            allow_manual=allow_manual,
            history_messages=history_messages,
            plan=plan,
            ledger=ledger,
            cloud=cloud,
            language=language,
            domain=domain,
            tier=tier,
            system_extra=system_extra,
            review=bool(review),
            extra_tools=list(extra_tools or []),
            session=session,
            images=list(images or []),
            markings=list(markings or []),
            focus=load_focus(project),
            context_extra=str(context_extra or ""),
            requests=requests,
            progress=progress,
        )
    except ProviderError as error:
        if isinstance(error, OutputLimitError) and not review:
            return _error_result(result, t("assistant.agent.output_limit", tokens=error.tokens), "output_limit", secrets)
        from samcloud.assistant.limit_wait import reset_of

        result.limit_reset = reset_of(error)
        return _error_result(result, str(error), error.kind, secrets)
    except _Stop as stop:
        return _error_result(result, stop.message, stop.kind, secrets)
    except Exception as error:  # noqa: BLE001 - a turn must never crash the page
        LOGGER.exception("assistant: turn failed (%s)", type(error).__name__)
        return _error_result(
            result,
            t(
                "assistant.agent.unexpected",
                detail=redact(type(error).__name__, secrets),
            ),
            "error",
            secrets,
        )


def _run(
    result: TurnResult,
    *,
    project: Path,
    level_id: str,
    prompt: str,
    selection: list[dict[str, Any]],
    settings: Any,
    creds: dict[str, Any],
    provider: Any,
    allow_manual: bool,
    history_messages: list[Any] | None,
    plan: Any,
    ledger: CostLedger | None,
    cloud: Any,
    language: str,
    domain: Any = None,
    tier: str | None = None,
    system_extra: str | None = None,
    review: bool = False,
    extra_tools: list[Any] | None = None,
    session: Any = None,
    images: list[bytes] | None = None,
    markings: list[dict[str, Any]] | None = None,
    context_extra: str = "",
    focus: dict[str, Any] | None = None,
    requests: Any = None,
    progress: Any = None,
) -> TurnResult:
    model = result.model
    secrets = _secrets(creds)
    if not prompt.strip():
        raise _Stop(t("assistant.agent.empty_prompt"), "empty_prompt")
    if provider is None:
        if not result.provider:
            raise _Stop(t("assistant.agent.not_configured"), "not_configured")
        try:
            provider = get_provider(result.provider, settings, creds)
        except ValueError:
            raise _Stop(t("assistant.agent.not_configured"), "not_configured") from None
    from samcloud.assistant.settings import automatic_opus, newest_opus

    if automatic_opus(result.provider, model):
        try:
            models = provider.list_models()
        except Exception as error:
            LOGGER.info("Claude model discovery failed (%s)", type(error).__name__)
            models = []
        result.model = model = newest_opus(result.provider, models)
    if not model:
        raise _Stop(t("assistant.agent.no_model"), "no_model")

    # model capabilities (one small request; for Ollama /api/show) -- no chat is sent before these checks pass
    info = provider.model_info(model)
    if not isinstance(info, ModelInfo):
        info = ModelInfo(id=model)
    if info.supports_tools is False:
        raise _Stop(t("assistant.agent.no_tools", model=model), "no_tools")
    from samcloud.assistant.settings import images_allowed as _images_allowed, photos_wanted

    # text_only auto (default) / false: a model that sees images gets them; explicit text_only true: never
    images_allowed = _images_allowed(settings, info.supports_images) and (
        review or photos_wanted(settings, "chat_photos")
    )
    price = price_for(info, settings)
    if not review and result.provider == "anthropic" and price is None:
        LOGGER.warning("Price unknown for %s. The cost limit does not apply.", model)

    # the domain and the model this turn works on (read only)
    if domain is None:
        from samcloud.assistant.domains.indoor import IndoorDomain

        domain = IndoorDomain(project, level_id)
        domain.protect_visible = bool(review)
    tier = normalize_tier(tier) if tier is not None else _resolve_tier(domain, settings)
    result.tier = tier
    if plan is None:
        available, reason = domain.availability()
        if not available:
            key = reason or "assistant.agent.no_plan"
            raise _Stop(t(key), key.rsplit(".", 1)[-1])
        plan = domain.load_base()
    if ledger is None:
        ledger = CostLedger(project)
    if session is not None:
        from samcloud.assistant.review_session import supports_resume

        if not (session.resume_id and supports_resume(provider)):
            # no session to continue with this provider: a new session that starts with the compact summary
            if session.resume_id:
                session.fallback = "provider"
            session.resume_id = ""
            if session.seed:
                system_extra = f"{system_extra}\n\n{session.seed}" if system_extra else session.seed
                session.seeded = True
                result.session_seeded = True

    budget = context_budget(
        context_window(provider, info, settings),
        int(getattr(settings, "max_output_tokens", 4096) or 4096),
    )
    result.context_window = budget.window
    notes_room = int(budget.prompt_tokens * NOTES_SHARE * budget.chars_per_token)
    # the context text with the project notes, then (only with notes) ever shorter versions of it for a full window
    full = prompt_parts(focus or {})[0]
    versions: list[tuple[str, bool, list[int]]] = []
    for room in [notes_room, *(step for step in NOTES_STEPS if step < notes_room)]:
        block, missing = prompt_parts(focus or {}, room)
        text = "\n\n".join(part for part in (block, context_extra) if part)
        if not versions or versions[-1][0] != text:
            versions.append((text, block != full, missing))
    try:
        turns = max(0, int(getattr(settings, "context_history_turns", HISTORY_TURNS)))
    except (TypeError, ValueError):
        turns = HISTORY_TURNS
    attempt = dict(
        project=project,
        level_id=level_id,
        prompt=prompt,
        selection=selection,
        settings=settings,
        provider=provider,
        allow_manual=allow_manual,
        plan=plan,
        ledger=ledger,
        cloud=cloud,
        language=language,
        images_allowed=images_allowed,
        price=price,
        budget=budget,
        secrets=secrets,
        domain=domain,
        tier=tier,
        system_extra=system_extra,
        review=review,
        extra_tools=extra_tools,
        images=images,
        markings=markings,
        context_versions=versions,
        requests=requests,
        progress=progress,
    )
    try:
        return _attempt(
            result,
            history=_history(history_messages, secrets, turns),
            element_cap=ELEMENT_CAPS[0],
            session=session,
            **attempt,
        )
    except _CONTEXT_PROBLEMS as error:
        if not _is_context_problem(error):
            raise
        LOGGER.info(
            "assistant: context / repetition problem (%s); asking again in a fresh context",
            type(error).__name__,
        )

    if requests is not None and len(requests.items) > 1:  # the queue sends fewer requests instead, finished ones are kept
        raise _Stop(t("assistant.queue.packet_too_large"), "context")

    # the same question with the same selection once more: no chat history, short element list, no tool history
    result.retried_fresh = True
    if not review:
        result.tool_log = []
    try:
        _attempt(result, history=[], element_cap=FRESH_ELEMENT_CAP, **attempt)
    except _CONTEXT_PROBLEMS as error:
        if not _is_context_problem(error):
            raise
        raise _Stop(
            t(
                "assistant.agent.context_failed",
                detail=_describe_context_problem(error, budget),
            ),
            "context",
        ) from None
    result.notes = [t("assistant.agent.retried_fresh"), *result.notes]
    return result


def _attempt(
    result: TurnResult,
    *,
    project: Path,
    level_id: str,
    prompt: str,
    selection: list[dict[str, Any]],
    settings: Any,
    provider: Any,
    allow_manual: bool,
    plan: Any,
    ledger: CostLedger,
    cloud: Any,
    language: str,
    images_allowed: bool,
    price: Any,
    budget: ContextBudget,
    secrets: tuple[str, ...],
    history: list[ChatMessage],
    element_cap: int,
    domain: Any,
    tier: str,
    system_extra: str | None = None,
    review: bool = False,
    extra_tools: list[Any] | None = None,
    session: Any = None,
    images: list[bytes] | None = None,
    markings: list[dict[str, Any]] | None = None,
    context_versions: list[tuple[str, bool, list[int]]] | None = None,
    requests: Any = None,
    progress: Any = None,
) -> TurnResult:
    """One run of the tool loop on a fresh proposal; raises the context problems for :func:`_run` to retry."""
    model = result.model
    ctx = domain.tool_context(
        plan,
        settings=settings,
        allow_manual=allow_manual,
        images_allowed=images_allowed,
        tier=tier,
    )
    if progress is not None:
        ctx.progress = progress
    if cloud is not None:
        ctx.cloud = cloud
    if review:
        ctx.require_reason = True
    result.edit_reasons = ctx.edit_reasons
    result.tool_stats = ctx.stats
    base = ctx.proposal.base
    # a review with a small context window (local model at 16k-24k tokens) gets the lean tool set
    tools, extra = turn_tools(
        domain,
        tier,
        images_allowed=images_allowed,
        review=review,
        window=budget.window,
        extra_tools=extra_tools,
        project=project,
    )
    if requests is not None:
        tools = [*tools, *requests.own_type_tools(domain, tier)]
    if markings:
        from samcloud.assistant.markings import with_marking_parameter

        frame = domain.view_frame()
        ctx.markings = [dict(item) for item in markings]
        ctx.marking_offset = [float(value) for value in frame.get("origin_offset") or (0.0, 0.0, 0.0)]
        tools = with_marking_parameter(tools, ctx.markings)
    if requests is not None:
        requests.begin(ctx, domain, base, assistant_dir(project, level_id) / QA_DIRNAME)
        tools = requests.tools(tools, {tool.name for tool in tool_defs(domain, tier) if tool.is_edit})
    result.tool_names = [spec.name for spec in tools]
    conv = _Conversation(
        prompts.system_prompt(
            language, vocabulary=domain.vocabulary(language), tier=tier
        ),
        # the review prompt carries its own batch / storey context: no second element list
        (lambda cap: "")
        if review
        else (
            lambda cap: domain.context_message(
                plan, selection, language, max_elements=cap
            )
        ),
        element_cap,
        history,
        prompt,
    )
    if images and images_allowed:
        conv.prompt.images = list(images)
        result.images_seen = True
        if review:
            ctx.stats["images"] = len(images)
            ctx.stats["splat_images"] = len(images)
    conv.versions = context_versions or conv.versions
    if conv.versions[0][0]:
        inner = conv._context_for
        conv._context_for = lambda cap: f"{inner(cap)}\n\n{conv.versions[conv.version][0]}"
        conv.context.content = conv._context_for(conv.element_cap)
    if system_extra:
        # the automatic review brings its complete, self-contained system prompt (no chat rules about asking the user)
        conv.system.content = (
            system_extra if review else f"{conv.system.content}\n\n{system_extra}"
        )
    if review:  # the tool loop keeps room: shorter tool descriptions instead of a cut goal block
        _fit_static(conv, tools, budget)
    base_calls = max(0, int(getattr(settings, "max_tool_calls", 20) or 0))
    if requests is not None:
        open_requests = sum(1 for item in requests.items.values() if getattr(item, "outcome", "open") == "open")
        max_calls = min(
            ABSOLUTE_MAX_CALLS,
            base_calls + REQUEST_CALLS_PER_ITEM * max(0, (open_requests or len(requests.items)) - 1),
        )
    else:
        max_calls = base_calls
    timeout = float(getattr(settings, "request_timeout_s", 120.0) or 120.0)
    turn_started = time.monotonic()
    agent_timeout = float(getattr(settings, "agent_timeout_s", 0) or 0) or timeout * AGENT_TIMEOUT_FACTOR
    # review, collected requests and vision chat with evidence tools split calls into explore + edit pools
    has_evidence_tools = any(spec.name in _CHAT_EVIDENCE_TOOLS for spec in tools)
    tool_budget = (
        _turn_budget(settings, max_calls, domain, tier, extra, review=review, requests=requests)
        if (review or requests is not None or has_evidence_tools)
        else None
    )
    if tool_budget is not None:
        result.tool_budget = tool_budget.to_dict()
    if getattr(provider, "agentic", False):
        return _attempt_agentic(
            result,
            ctx=ctx,
            conv=conv,
            tools=tools,
            provider=provider,
            settings=settings,
            project=project,
            level_id=level_id,
            ledger=ledger,
            language=language,
            price=price,
            budget=budget,
            secrets=secrets,
            domain=domain,
            base=base,
            max_calls=max_calls,
            timeout=timeout,
            turn_started=turn_started,
            images_allowed=images_allowed,
            review=review,
            extra=extra,
            session=session,
            tool_budget=tool_budget,
            requests=requests,
            progress=progress,
        )
    calls_used = 0
    refused = 0  # review: calls the tool budget refused in this turn
    rounds = 0
    result_calls: dict[int | None, int] = {}
    result_refused = 0
    qa_corrections = 0
    qa: QaResult | None = None
    reply = ""
    raised = 0  # larger output limit after an answer that was cut off; stays for unbilled providers
    billed = result.provider not in UNLIMITED_PROVIDERS

    def _finish_requests() -> TurnResult:
        if progress is not None:
            progress.touch("checks_change")
        requests.settle()
        result.reply = redact(reply, secrets)
        return result

    def _max_rounds() -> int:
        base_limit = tool_budget.hard_cap if tool_budget is not None else max_calls
        extra_result = MAX_RESULT_CALLS_PER_REQUEST * max(1, len(requests.items)) if requests is not None else 0
        return base_limit + AGENT_EXTRA_TURNS + REFUSED_GRACE_CALLS + LIMIT_GRACE_CALLS + extra_result

    while True:
        if rounds >= _max_rounds():
            if requests is not None:
                return _finish_requests()
            if review and ctx.proposal.summary():
                break
            raise _Stop(
                t(
                    "assistant.agent.too_many_tools",
                    count=tool_budget.hard_cap if tool_budget is not None else max_calls,
                ),
                "too_many_tools",
            )
        rounds += 1
        if not images_allowed:
            _strip_images(conv.messages())
        try:
            tokens = _fit(conv, tools, budget)
        except _ContextFull:
            if requests is not None and qa_corrections > 0:
                result.reply = redact(reply, secrets)
                return result
            raise
        conv.note_state(result)
        result.prompt_tokens = max(result.prompt_tokens, tokens)
        messages = conv.messages()
        chars = _prompt_chars(messages, tools)
        estimate = estimate_request_cost(chars, budget.max_output, price)
        reason = check_limits(
            settings, estimate, ledger, provider=result.provider, model=model
        )
        if reason:
            raise _Stop(reason, "cost_limit")
        effort = _effort_of(settings)
        effort_kwargs = {"effort": effort} if effort else {}

        def ask(limit: int) -> Any:
            if progress is not None:
                progress.touch()
            with budget.request(chars):
                answered = provider.chat(
                    messages,
                    tools,
                    model=model,
                    max_tokens=limit,
                    timeout=timeout * max(1.0, limit / budget.max_output),  # a longer answer takes longer
                    **effort_kwargs,
                )
            if progress is not None:
                progress.touch()
            _add_cost(result, answered.usage, price, ledger)
            budget.calibrate(chars, answered.usage.total_input_tokens)
            return answered

        limit = max(budget.max_output, min(raised, budget.window - tokens - OUTPUT_MARGIN_TOKENS))
        cut_at = 0  # output limit that cut the answer off although the context window had room
        try:
            response = ask(limit)
        except OutputLimitError:
            if review:
                raise
            response = None
        # the review keeps its own way (fresh context, smaller batches): no longer and dearer turns
        if not review and (response is None or response.stop_reason == "max_tokens"):
            used = response.usage.total_input_tokens if response is not None else 0
            larger = larger_output(budget, max(used, budget.tokens(chars)), limit)
            cut_at = limit if larger else 0
            if larger and not (billed and result.output_retried) and not check_limits(
                settings, estimate_request_cost(chars, larger, price), ledger, provider=result.provider, model=model
            ):
                LOGGER.info("assistant: answer cut off at %d tokens, asking again with %d", limit, larger)
                result.output_retried = True
                try:
                    response = ask(larger)
                    cut_at = larger
                    if not billed:
                        raised = larger
                except ProviderError as error:  # the model does not take this limit: the first answer counts
                    if not isinstance(error, BadResponse):
                        raise
                    if isinstance(error, OutputLimitError):
                        cut_at = larger
                    LOGGER.info("assistant: larger output limit did not help (%s)", type(error).__name__)
            if response is None:
                raise _cut_off(cut_at)
        answer = response.message
        answer.images = []
        conv.loop.append(  # provider blocks (Anthropic thinking) go back unchanged with the tool results
            ChatMessage(
                "assistant",
                answer.content or "",
                list(answer.tool_calls),
                blocks=list(getattr(answer, "blocks", None) or []),
            )
        )

        if answer.tool_calls:
            images: list[bytes] = []
            limit_hint = ""
            for call in answer.tool_calls:
                is_result_tool = requests is not None and base_name(call.name) == RESULT_TOOL
                if is_result_tool:
                    if not _take_result_call(requests, call, result_calls):
                        result_refused += 1
                        limit_hint = "The request_result limit of this turn is reached: call no more tools and give your final answer now."
                        conv.loop.append(
                            ChatMessage(
                                "tool",
                                json.dumps({"error": "request_result limit reached", "hint": limit_hint}),
                                tool_call_id=call.id,
                            )
                        )
                        continue
                elif tool_budget is not None:
                    if not tool_budget.take(call.name):
                        refused += 1
                        result.tool_budget = tool_budget.to_dict()
                        if refused > REFUSED_GRACE_CALLS + LIMIT_GRACE_CALLS:
                            raise _Stop(
                                t("assistant.agent.too_many_tools", count=tool_budget.hard_cap),
                                "too_many_tools",
                            )
                        limit_hint = _budget_hint(tool_budget, review=review, requests=requests)
                        conv.loop.append(
                            ChatMessage(
                                "tool",
                                json.dumps({"error": "tool budget of this turn", "hint": limit_hint}),
                                tool_call_id=call.id,
                            )
                        )
                        continue
                    calls_used += 1
                elif calls_used >= max_calls:
                    if not review or calls_used >= max_calls + LIMIT_GRACE_CALLS:
                        raise _Stop(
                            t("assistant.agent.too_many_tools", count=max_calls),
                            "too_many_tools",
                        )
                    # the review keeps what it did: the call is refused and the model is asked for its final answer
                    calls_used += 1
                    limit_hint = LIMIT_HINT
                    conv.loop.append(
                        ChatMessage(
                            "tool",
                            json.dumps(
                                {"error": "tool-call limit reached", "hint": LIMIT_HINT}
                            ),
                            tool_call_id=call.id,
                        )
                    )
                    continue
                else:
                    calls_used += 1
                started = getattr(provider, "tool_started", None)
                if callable(started):
                    started(call)
                try:
                    outcome = _dispatch(ctx, call, extra, requests)
                finally:
                    finished_hook = getattr(provider, "tool_finished", None)
                    if callable(finished_hook):
                        finished_hook(call)
                result.tool_log.append(
                    {
                        "tool": call.name,
                        "args": redact(short_args(call.arguments), secrets),
                        "ok": not outcome.error,
                        "error_key": outcome.error_key,
                    }
                )
                conv.loop.append(
                    ChatMessage("tool", outcome.content, tool_call_id=call.id)
                )
                if images_allowed:
                    images.extend(outcome.images)
                if tool_budget is not None and review:
                    tool_budget.note_result(call.name, not outcome.error)
                    result.tool_budget = tool_budget.to_dict()
            if images and images_allowed:
                conv.loop.append(
                    ChatMessage("user", prompts.images_note(language), images=images)
                )
            if limit_hint:
                conv.loop.append(ChatMessage("user", limit_hint))
            if requests is not None and result_refused > 1:
                return _finish_requests()
            continue

        reply = (answer.content or "").strip()
        if requests is not None:
            if not reply and response.stop_reason == "max_tokens":
                raise _cut_off(cut_at)
            if progress is not None:
                progress.touch("checks_change")
            correction = requests.settle()
            if correction and qa_corrections < MAX_QA_CORRECTIONS:
                followup_chars = _prompt_chars([*conv.messages(), ChatMessage("user", correction)], tools)
                if _can_followup(
                    followup_chars, budget, settings, ledger, price, result.provider, model, turn_started, agent_timeout
                ):
                    qa_corrections += 1
                    refused = 0
                    if tool_budget is not None:
                        tool_budget.extend(QA_CORRECTION_CALLS, pools=("edit",))
                        result.tool_budget = tool_budget.to_dict()
                    conv.loop.append(ChatMessage("user", correction))
                    continue
            result.reply = redact(reply, secrets)
            return result
        # an empty answer is a context problem (fresh retry), except in the review when edits are already made: they go
        # through the QA instead of being thrown away with a retry (e.g. an empty answer after the tool-call limit)
        if (
            not reply
            and not (review and ctx.proposal.summary())
            and (response.stop_reason == "max_tokens" or not ctx.proposal.summary())
        ):
            raise _cut_off(cut_at if response.stop_reason == "max_tokens" else 0)
        if review:  # The open attempt targets of the turn apply their best variant before the QA
            for tool in (extra or {}).values():
                finish_turn = getattr(getattr(getattr(tool, "handler", None), "__self__", None), "finish_turn", None)
                if callable(finish_turn):
                    try:
                        finish_turn(ctx)
                    except Exception as error:  # noqa: BLE001 - the turn goes on without the best variant
                        LOGGER.info("assistant: attempts not finished (%s)", type(error).__name__)
        if not ctx.proposal.summary():
            qa = None
            break
        if progress is not None:
            progress.touch("checks_change")
        qa = _domain_qa(
            domain, ctx.proposal, base, assistant_dir(project, level_id) / QA_DIRNAME
        )
        if qa.ok:
            break
        if review and uncorrectable_findings(qa.new_findings):
            # A finding no edit tool can fix (doors / openings, export, IDS) gets no correction round: the group
            # salvage keeps every edit that passes, the finding is reported as not correctable
            note = not_correctable_note(qa.new_findings)
            if _salvage(result, ctx, domain, base, assistant_dir(project, level_id) / QA_DIRNAME):
                ctx.proposal.notes = [*list(getattr(ctx.proposal, "notes", []) or []), note]
                return _finish(result, ctx, result.qa, reply, secrets)
            ctx.proposal.notes = [*list(getattr(ctx.proposal, "notes", []) or []), note]
            return _qa_rejected(result, ctx, qa, reply, secrets)
        if qa_corrections < MAX_QA_CORRECTIONS:
            qa_corrections += 1
            conv.loop.append(
                ChatMessage("user", prompts.qa_feedback(qa.new_findings, language))
            )
            if review:  # the correction gets real tool calls, also when the turn used up its limit
                max_calls = max(max_calls, calls_used) + QA_CORRECTION_CALLS
                if tool_budget is not None:
                    tool_budget.extend(QA_CORRECTION_CALLS)
                    refused = 0
                    result.tool_budget = tool_budget.to_dict()
            continue
        # still failing after the correction round: the proposal is discarded, the findings are reported
        if review and _salvage(
            result, ctx, domain, base, assistant_dir(project, level_id) / QA_DIRNAME
        ):
            return _finish(result, ctx, result.qa, reply, secrets)
        return _qa_rejected(result, ctx, qa, reply, secrets)

    return _finish(result, ctx, qa, reply, secrets)


def _take_result_call(requests: Any, call: ToolCall, counts: dict[int | None, int]) -> bool:
    """Count one ``request_result`` call per request; False once that request's cap is reached."""
    args = call.arguments if isinstance(call.arguments, dict) else {}
    item = requests._item(args.get(REQUEST_PARAM)) if hasattr(requests, "_item") else None
    key = item.number if item is not None else None
    used = counts.get(key, 0)
    if used >= MAX_RESULT_CALLS_PER_REQUEST:
        return False
    total_cap = MAX_RESULT_CALLS_PER_REQUEST * max(1, len(getattr(requests, "items", None) or ()))
    if sum(counts.values()) >= total_cap:
        return False
    counts[key] = used + 1
    return True


def _budget_hint(tool_budget: ToolBudget, *, review: bool, requests: Any) -> str:
    """Refusal hint matching the turn kind (review keeps its own, request/chat turns get plain instructions)."""
    if review:
        return LIMIT_HINT
    if requests is not None:
        if tool_budget.can_call("edit"):
            return "No more looking: make the edits now and report every request with request_result."
        return "The edit budget of this turn is used up: report every request with request_result and give your final answer now."
    if tool_budget.can_call("edit"):
        return "No more looking: make the edits now or give your final answer."
    return "The tool-call budget of this turn is used up: call no more tools and give your final answer now."


def _can_followup(
    chars: int,
    budget: ContextBudget,
    settings: Any,
    ledger: CostLedger,
    price: Any,
    provider_name: str,
    model: str,
    started_at: float,
    time_limit_s: float,
) -> bool:
    """True when time and cost limits allow asking the model once more in the same conversation."""
    if time_limit_s > 0 and (time.monotonic() - started_at) >= time_limit_s:
        return False
    estimate = estimate_request_cost(chars, budget.max_output, price)
    return not check_limits(settings, estimate, ledger, provider=provider_name, model=model)


def _turn_budget(
    settings: Any,
    explore_calls: int,
    domain: Any,
    tier: str,
    extra: dict[str, Any] | None,
    *,
    review: bool = False,
    requests: Any = None,
) -> ToolBudget:
    """Tool budget of a turn: ``explore_calls`` for looking plus the edit reserve (review also gets photo/attempt pools)."""
    try:
        edit_names = [tool.name for tool in tool_defs(domain, tier) if getattr(tool, "is_edit", False)]
    except Exception as error:  # noqa: BLE001 - without the list every call counts as exploration
        LOGGER.info("assistant: edit tool names unavailable (%s)", type(error).__name__)
        edit_names = []
    if requests is not None:
        edit_names.extend(getattr(requests, "edit_names", ()))
    if review:
        return ToolBudget.for_turn(settings, explore_calls, edit_names=edit_names, script_names=list(extra or {}))
    return ToolBudget.for_turn(
        settings,
        explore_calls,
        edit_names=edit_names,
        script_names=list(extra or {}),
        photo_reserve=0,
        attempt_reserve=0,
    )


def _review_budget(settings: Any, max_calls: int, domain: Any, tier: str, extra: dict[str, Any] | None) -> ToolBudget:
    """The tool budget of a review turn: ``max_calls`` for exploration plus the edit / photo reserves of the settings
    (:class:`samcloud.assistant.tool_budget.ToolBudget`)."""
    return _turn_budget(settings, max_calls, domain, tier, extra, review=True)


def _call_has_splats(ctx: Any, call: ToolCall, result: ToolResult) -> bool:
    """True when the turn or this tool call includes splat images."""
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict) and stats.get("splat_images"):
        return True
    name = str(getattr(call, "name", "") or "").rsplit("__", 1)[-1]
    if name == "splat_view":
        return True
    if name == "object_dossier":
        try:
            payload = json.loads(result.content)
            return any(str(item).startswith("splat") for item in (payload.get("images_sent") or []))
        except (TypeError, ValueError, AttributeError):
            return False
    return False


def _note_dropped_images(content: str, kept: int, dropped: int) -> str:
    note = f"{dropped} image(s) omitted due to the turn image budget ({kept} attached)."
    try:
        payload = json.loads(content)
        if isinstance(payload, dict):
            payload["images_omitted"] = dropped
            payload["image_budget_note"] = note
            if isinstance(payload.get("images_sent"), list):
                payload["images_sent"] = payload["images_sent"][:kept]
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        pass
    return f"{content}\n{note}" if content else note


def _is_edit_tool(ctx: Any, tool_name: str, requests: Any = None) -> bool:
    short = str(tool_name or "").rsplit("__", 1)[-1]
    if requests is not None and short in getattr(requests, "edit_names", ()):
        return True
    try:
        return any(tool.name == short and tool.is_edit for tool in tool_defs(ctx.domain, ctx.tier))
    except Exception:  # noqa: BLE001 - fall back to prefix classification
        return False


def _dispatch(ctx: Any, call: ToolCall, extra: dict[str, Any] | None, requests: Any = None) -> ToolResult:
    """Run one tool call: a tool of ``extra`` (a run's own tools, also under a prefixed name) through its handler,
    everything else through :func:`samcloud.assistant.tools.dispatch`.  Never raises.  ``requests``: the turn's
    collected requests check and note first which request an edit belongs to."""
    progress = getattr(ctx, "progress", None)
    if progress is not None:
        progress.tool_started(call.name, is_edit=_is_edit_tool(ctx, call.name, requests))
    try:
        if requests is not None:
            return requests.dispatch(ctx, call, lambda inner_ctx, inner_call: _dispatch_call(inner_ctx, inner_call, extra))
        return _dispatch_call(ctx, call, extra)
    finally:
        if progress is not None:
            progress.tool_finished()


def _dispatch_call(ctx: Any, call: ToolCall, extra: dict[str, Any] | None) -> ToolResult:
    if ctx.images_allowed:
        from samcloud.assistant.review_profiles import images_left

        allowed, _ = images_left(ctx)
        used = ctx.stats.get("images", 0)
        result = _run_tool(ctx, call, extra)
        if result.images and (not getattr(ctx, "require_reason", False) or _call_has_splats(ctx, call, result)):
            before = len(result.images)
            result.images = result.images[:allowed]
            ctx.stats["images"] = used + len(result.images)
            dropped = before - len(result.images)
            if dropped > 0:
                result.content = _note_dropped_images(result.content, len(result.images), dropped)
        return result
    return _run_tool(ctx, call, extra)


def _run_tool(ctx: Any, call: ToolCall, extra: dict[str, Any] | None) -> ToolResult:
    name = str(call.name or "")
    tool = None
    if extra:
        tool = extra.get(name) or (
            extra.get(name.rsplit("__", 1)[-1]) if "__" in name else None
        )
    if tool is None:
        return dispatch(ctx, call)
    arguments = call.arguments if isinstance(call.arguments, dict) else {}
    try:
        result = tool.handler(
            ctx, ToolCall(id=call.id, name=tool.spec.name, arguments=dict(arguments))
        )
        if not isinstance(result, ToolResult):
            result = ToolResult(
                json.dumps(compact(result), ensure_ascii=False, separators=(",", ":"))
            )
    except Exception as error:  # noqa: BLE001 - a tool must never crash the turn
        LOGGER.warning(
            "assistant: tool %s failed (%s)", tool.spec.name, type(error).__name__
        )
        result = ToolResult(
            json.dumps(
                {
                    "error": f"The tool {tool.spec.name} failed ({type(error).__name__}).",
                    "key": "assistant.agent.tool_failed",
                }
            ),
            [],
            True,
            "assistant.agent.tool_failed",
        )
    ctx.stats["calls"] = ctx.stats.get("calls", 0) + 1
    if result.error:
        recovery_hint(result, tool.spec)
        ctx.stats["errors"] = ctx.stats.get("errors", 0) + 1
        ctx.last_error_key = result.error_key
    if result.images and not ctx.images_allowed:
        result.images = []
    return result


LEAN_REVIEW_WINDOW = 28000  # tokens: below this a review turn uses the lean tool set (tools.REVIEW_LEAN_DROP)
AGENT_TIMEOUT_FACTOR = 5  # an agentic turn (whole tool loop in one session) may take this many request timeouts
AGENT_EXTRA_TURNS = 6  # model turns of an agentic session on top of the tool-call limit


def tool_prefix(provider: Any) -> str:
    """The prefix an agentic provider puts in front of every tool name (the Claude subscription: ``mcp__samcloud__``);
    empty for the others.  The model must be told: the rules name the tools without it."""
    prefix = getattr(provider, "tool_prefix", None)
    if isinstance(prefix, str):
        return prefix
    if str(getattr(provider, "name", "") or "") == "claude_code":
        from samcloud.assistant.providers.claude_code import MCP_SERVER

        return f"mcp__{MCP_SERVER}__"
    return ""


_PREFIX_NOTE = (
    "Tool names in this session: every tool named in these rules is called with the prefix {prefix} "
    "(element_fit is {prefix}element_fit, move_wall is {prefix}move_wall, and so on). A name without the "
    "prefix does not exist. All the listed tools are available; if a call fails, read the error and "
    "correct the call instead of giving up on the tool."
)


def _agentic_prompt(conv: _Conversation, *, resumed: bool = False) -> str:
    """Context, short chat history and the question as one prompt (the agentic session starts fresh each turn; a
    resumed session already holds the earlier conversation, so the history is left out)."""
    parts = [conv.context.content]
    for message in [] if resumed else conv.history:
        parts.append(f"[{message.role}] {message.content}")
    parts.append(conv.prompt.content)
    return "\n\n".join(part for part in parts if part)


def _attempt_agentic(
    result: TurnResult,
    *,
    ctx: Any,
    conv: _Conversation,
    tools: list[ToolSpec],
    provider: Any,
    settings: Any,
    project: Path,
    level_id: str,
    ledger: CostLedger,
    language: str,
    price: Any,
    budget: ContextBudget,
    secrets: tuple[str, ...],
    domain: Any,
    base: Any,
    max_calls: int,
    timeout: float,
    turn_started: float | None = None,
    images_allowed: bool = False,
    review: bool = False,
    extra: dict[str, Any] | None = None,
    session: Any = None,
    tool_budget: ToolBudget | None = None,
    requests: Any = None,
    progress: Any = None,
) -> TurnResult:
    """The turn with an agentic provider: one ``run_agent`` session; the tool calls go through :func:`dispatch` on the
    proposal, the QA runs after the answer and may send one correction message into the same session.

    ``session``: continue a stored provider session (``resume``) when every tool of this turn was offered in it; else,
    or when the resume fails before any tool ran, a new session seeded with the session's compact summary."""
    resume = ""
    if session is not None and session.resume_id:
        from samcloud.assistant.review_session import tools_compatible

        if tools_compatible(session.tools, [spec.name for spec in tools]):
            resume = str(session.resume_id)
        else:
            session.fallback = "tools"

    def seed() -> None:
        if session is not None and session.seed and not session.seeded:
            conv.system.content = f"{conv.system.content}\n\n{session.seed}"
            session.seeded = True
            result.session_seeded = True

    if session is not None and not resume:
        seed()
    state: dict[str, Any] = {
        "calls": 0,
        "result_calls": {},
        "qa": None,
        "corrections": 0,
        "rejected": False,
    }

    started_at = time.monotonic() if turn_started is None else turn_started
    agent_timeout = (
        float(getattr(settings, "agent_timeout_s", 0) or 0)
        or timeout * AGENT_TIMEOUT_FACTOR
    )

    def handler(call: ToolCall) -> tuple[Any, bool]:
        if requests is not None and base_name(call.name) == RESULT_TOOL:
            if not _take_result_call(requests, call, state["result_calls"]):
                return (
                    json.dumps(
                        {
                            "error": "request_result limit reached",
                            "hint": "Stop calling request_result and give your final answer now.",
                        }
                    ),
                    True,
                )
        elif tool_budget is not None:
            if not tool_budget.take(call.name):
                result.tool_budget = tool_budget.to_dict()
                return (
                    json.dumps(
                        {
                            "error": "tool budget of this turn",
                            "hint": _budget_hint(tool_budget, review=review, requests=requests),
                        }
                    ),
                    True,
                )
            state["calls"] += 1
        elif state["calls"] >= max_calls:
            return (
                json.dumps(
                    {
                        "error": t("assistant.agent.too_many_tools", count=max_calls),
                        "hint": "Stop calling tools and give your final answer now.",
                    }
                ),
                True,
            )
        else:
            state["calls"] += 1
        outcome = _dispatch(ctx, call, extra, requests)
        result.tool_log.append(
            {
                "tool": call.name,
                "args": redact(short_args(call.arguments), secrets),
                "ok": not outcome.error,
                "error_key": outcome.error_key,
            }
        )
        if tool_budget is not None and review:
            tool_budget.note_result(call.name, not outcome.error)
            result.tool_budget = tool_budget.to_dict()
        images = list(outcome.images) if images_allowed else []
        if images:
            return (outcome.content, images), bool(outcome.error)
        return outcome.content, bool(outcome.error)

    def followup(_text: str) -> str | None:
        if requests is not None:
            if progress is not None:
                progress.touch("checks_change")
            correction = requests.settle()
            if correction and state["corrections"] < MAX_QA_CORRECTIONS:
                followup_chars = int(result.prompt_tokens * budget.chars_per_token) + len(correction)
                if _can_followup(
                    followup_chars, budget, settings, ledger, price, result.provider, result.model, started_at, agent_timeout
                ):
                    state["corrections"] += 1
                    if tool_budget is not None:
                        tool_budget.extend(QA_CORRECTION_CALLS, pools=("edit",))
                        result.tool_budget = tool_budget.to_dict()
                    return correction
            return None
        if not ctx.proposal.summary():
            state["qa"] = None
            return None
        if progress is not None:
            progress.touch("checks_change")
        qa = _domain_qa(
            domain, ctx.proposal, base, assistant_dir(project, level_id) / QA_DIRNAME
        )
        state["qa"] = qa
        if qa.ok:
            return None
        if review and uncorrectable_findings(qa.new_findings):  # No correction round, straight to the salvage
            state["rejected"] = True
            return None
        if state["corrections"] < MAX_QA_CORRECTIONS:
            state["corrections"] += 1
            if tool_budget is not None:
                tool_budget.extend(QA_CORRECTION_CALLS)
            return prompts.qa_feedback(qa.new_findings, language)
        state["rejected"] = True
        return None
    prefix = tool_prefix(provider)
    if prefix:
        conv.system.content = f"{conv.system.content}\n\n" + _PREFIX_NOTE.format(
            prefix=prefix
        )
    effort = _effort_of(settings)
    effort_kwargs = {"effort": effort} if effort else {}

    def run_once(resume_id: str) -> Any:
        def messages() -> list[ChatMessage]:
            return [conv.system, ChatMessage("user", _agentic_prompt(conv, resumed=bool(resume_id)), images=conv.prompt.images)]

        tokens = _fit(conv, tools, budget, messages)
        conv.note_state(result)
        result.prompt_tokens = max(result.prompt_tokens, tokens)
        system, prompt = messages()
        chars = _prompt_chars([system, prompt], tools)
        reason = check_limits(settings, estimate_request_cost(chars, budget.max_output, price), ledger,
                              provider=result.provider, model=result.model)
        if reason:
            raise _Stop(reason, "cost_limit")
        resume_kwargs = {"resume": resume_id} if resume_id else {}
        if conv.prompt.images:
            resume_kwargs["images"] = list(conv.prompt.images)
        if progress is not None:
            progress.touch()
        with budget.request(chars):
            run = provider.run_agent(
                system.content,
                prompt.content,
                tools,
                handler,
                model=result.model,
                max_tokens=budget.max_output,
                timeout=agent_timeout,
                max_turns=(
                    (tool_budget.hard_cap if tool_budget is not None else max_calls)
                    + AGENT_EXTRA_TURNS
                    + (len(requests.items) if requests is not None else 0)
                ),
                followup=followup,
                **effort_kwargs,
                **resume_kwargs,
            )
        if progress is not None:
            progress.touch()
        # Session usage measures this prompt only for a single, fresh model call.
        if not resume_id and getattr(run, "num_turns", 0) == 1:
            budget.calibrate(chars, run.usage.total_input_tokens)
        return run

    try:
        run = run_once(resume)
    except ProviderError as error:
        # a stored session that cannot be continued (gone, other machine, CLI refused it): when nothing ran yet, the
        # same question in a new session that starts with the compact summary; auth / limits / timeouts stay errors
        if not resume or state["calls"] or error.kind in ("auth", "rate_limited", "timeout", "cost_limit"):
            raise
        LOGGER.info("assistant: stored session not resumed (%s); new session with the summary", type(error).__name__)
        if session is not None:
            session.fallback = "resume_failed"
        resume = ""
        seed()
        run = run_once("")
    resumed = bool(resume) and bool(getattr(run, "resumed", True))
    result.session_id = str(getattr(run, "session_id", "") or "")
    result.session_resumed = resumed
    if session is not None:
        session.resumed = resumed
        session.session_id = result.session_id
    _add_cost(result, run.usage, price, ledger)
    result.model_turns += int(getattr(run, "num_turns", 0) or 0)
    reply = str(getattr(run, "text", "") or "").strip()
    if requests is not None:
        if requests.unsettled:
            requests.settle()  # the session may end without the follow-up (e.g. its turn limit)
        result.reply = redact(reply, secrets)
        return result
    qa = state["qa"]
    if (
        ctx.proposal.summary() and qa is None
    ):  # the session ended without the QA (e.g. max turns): check it now
        qa = _domain_qa(
            domain, ctx.proposal, base, assistant_dir(project, level_id) / QA_DIRNAME
        )
        state["rejected"] = not qa.ok
    if ctx.proposal.summary() and (state["rejected"] or (qa is not None and not qa.ok)):
        if review and _salvage(
            result, ctx, domain, base, assistant_dir(project, level_id) / QA_DIRNAME
        ):
            return _finish(result, ctx, result.qa, reply, secrets)
        return _qa_rejected(result, ctx, qa, reply, secrets)
    return _finish(result, ctx, qa, reply, secrets)


UNCORRECTABLE_RULES = frozenset({  # CAD QA rule ids no edit tool reaches (exact ids of samcloud.drone.qa_cad)
    "12_openings", "13_ids", "20_ifc_attribute_sets", "21_ifc_attributes_vs_dxf", "11_georeferencing", "qa_failed", "exports",
})


def uncorrectable_findings(findings: Any) -> bool:
    """True when every new QA finding belongs to a rule no edit tool can fix (doors / openings in the export, the
    IDS / attribute / export checks, a QA that could not run), compared by the exact rule id.  An empty list is not
    uncorrectable."""
    rows = [item for item in (findings or []) if isinstance(item, dict)]
    if not rows:
        return False
    return all(str(item.get("check") or "").strip() in UNCORRECTABLE_RULES for item in rows)


def not_correctable_note(findings: Any) -> str:
    checks = sorted({str(item.get("check") or "") for item in (findings or []) if isinstance(item, dict)})
    return (f"QA: {', '.join(checks)} cannot be corrected with the edit tools (export / openings); the edits that pass "
            "were kept by the group salvage, the rest dropped")


SALVAGE_MAX_OPS = (
    30  # a rejected review turn with more edit calls than this is salvaged in groups (bisection), not one by one
)
SALVAGE_MAX_QA_RUNS = 24  # QA runs the group salvage of a large turn may always spend ...
SALVAGE_MORE_S = 1800.0  # ... and beyond them as long as it took less than this (fast QA: every group is judged)


def _salvage(
    result: TurnResult, ctx: Any, domain: Any, base: Any, work_dir: Path
) -> bool:
    """Automatic review only: the QA still rejects the turn's proposal after the correction round.  Instead of dropping
    every change of the batch because of one bad edit, the edit calls are applied again one by one on the base and each
    is kept when the proposal still passes the QA with it.  True when at least one edit survives: ``ctx.proposal`` is
    then the passing proposal, ``result.qa`` its QA and ``result.rejected_changes`` the element changes that were dropped."""
    from samcloud.assistant.visible_guard import bundles

    ops = list(getattr(ctx.proposal, "ops", None) or [])
    if len(ops) < 2:
        return False
    if len(ops) > SALVAGE_MAX_OPS:  # A large turn used to be dropped as a whole (a live drone run: 59 + 35 changes)
        return _salvage_groups(result, ctx, domain, base, work_dir, ops)
    before = len(ctx.proposal.summary())
    cloud = ctx.cloud_or_none()
    kept: list[Any] = []
    proposal, passed = None, None
    place = {id(op): index for index, op in enumerate(ops)}
    for bundle in bundles(ops, getattr(ctx.proposal, "visible_links", None)):  # a deletion and its replacement: both or none
        group = [ops[index] for index in bundle]
        trial = domain.new_proposal(base)
        try:
            for item in sorted((*kept, *group), key=lambda op: place[id(op)]):
                trial.apply(item, cloud=cloud, replay=True)
            check = _domain_qa(domain, trial, base, work_dir)
        except Exception as error:  # noqa: BLE001 - an edit that no longer applies alone is dropped
            LOGGER.info(
                "assistant: salvage dropped %s (%s)",
                ", ".join(str(getattr(op, "op", "?")) for op in group),
                type(error).__name__,
            )
            continue
        if check.ok:
            kept.extend(group)
            proposal, passed = trial, check
        elif len(result.rejected_findings) < 12:  # Why this edit call was dropped
            result.rejected_findings.extend(list(check.new_findings or [])[:2])
    if proposal is None or not proposal.summary():
        return False
    dropped = len(ops) - len(kept)
    proposal.notes = [
        *list(getattr(proposal, "notes", []) or []),
        f"QA: {dropped} of {len(ops)} edit calls of this turn were dropped, the others pass" + _dropped_text(ops, kept),
    ]
    ctx.proposal = proposal
    result.qa = passed
    result.rejected_changes = max(0, before - len(proposal.summary()))
    return True


def _dropped_text(ops: list[Any], kept: list[Any]) -> str:
    """": dropped move_wall W003, ..." for the note of a salvage ("" when nothing was dropped)."""
    left = {id(op) for op in kept}
    names = [f"{getattr(op, 'op', '?')} {getattr(op, 'target', None) or ''}".strip() for op in ops if id(op) not in left]
    return f"; dropped: {', '.join(names[:12])}{' ...' if len(names) > 12 else ''}" if names else ""


def _salvage_groups(
    result: TurnResult, ctx: Any, domain: Any, base: Any, work_dir: Path, ops: list[Any]
) -> bool:
    """The salvage of a large rejected turn.  The edit calls are grouped by target and by what they depend on (in their order) and the
    groups are tried by bisection: a chunk that passes the QA together with the kept ones is kept, a failing chunk is
    split until single groups fail; at most :data:`SALVAGE_MAX_QA_RUNS` QA runs, the rest is dropped.  Same result
    fields as :func:`_salvage`; the findings of the dropped groups go to ``result.rejected_findings``."""
    from samcloud.assistant.visible_guard import bundles

    keys = [f"t:{op.target}" if getattr(op, "target", None) not in (None, "") else f"o:{id(op)}" for op in ops]
    groups = [[ops[index] for index in bundle] for bundle in bundles(ops, getattr(ctx.proposal, "visible_links", None), keys)]
    before = len(ctx.proposal.summary())
    cloud = ctx.cloud_or_none()
    kept: list[Any] = []
    state: dict[str, Any] = {"runs": 0, "proposal": None, "qa": None, "findings": []}
    began = time.monotonic()

    def spent() -> bool:
        return state["runs"] >= SALVAGE_MAX_QA_RUNS and time.monotonic() - began > SALVAGE_MORE_S

    def trial(chunk: list[list[Any]]) -> bool:
        if spent():
            return False
        state["runs"] += 1
        proposal = domain.new_proposal(base)
        try:
            for item in (*kept, *(op for group in chunk for op in group)):
                proposal.apply(item, cloud=cloud, replay=True)
            check = _domain_qa(domain, proposal, base, work_dir)
        except Exception as error:  # noqa: BLE001 - a chunk that no longer applies is split / dropped
            LOGGER.info("assistant: group salvage chunk failed (%s)", type(error).__name__)
            return False
        if check.ok:
            kept.extend(op for group in chunk for op in group)
            state["proposal"], state["qa"] = proposal, check
            return True
        if len(chunk) == 1:
            state["findings"].extend(list(check.new_findings or [])[:4])
        return False

    def walk(chunk: list[list[Any]]) -> None:
        if not chunk or trial(chunk) or len(chunk) == 1 or spent():
            return
        middle = len(chunk) // 2
        walk(chunk[:middle])
        walk(chunk[middle:])

    walk(groups)
    proposal = state["proposal"]
    result.rejected_findings = list(state["findings"])[:12]
    if proposal is None or not proposal.summary():
        return False
    dropped = len(ops) - len(kept)
    proposal.notes = [
        *list(getattr(proposal, "notes", []) or []),
        f"QA: {dropped} of {len(ops)} edit calls of this turn were dropped (group salvage, {state['runs']} QA runs), "
        "the others pass" + _dropped_text(ops, kept),
    ]
    ctx.proposal = proposal
    result.qa = state["qa"]
    result.rejected_changes = max(0, before - len(proposal.summary()))
    return True


def _qa_rejected(
    result: TurnResult, ctx: Any, qa: QaResult, reply: str, secrets: tuple[str, ...]
) -> TurnResult:
    """The proposal still fails the QA after the correction round: it is discarded and the findings are reported
    (with concrete feedback per finding - the check, before / after and what would pass)."""
    result.qa = qa
    result.rejected_changes = len(ctx.proposal.summary())
    result.rejected_findings = list(qa.new_findings or [])[:12]
    result.reply = t(
        "assistant.agent.qa_failed", findings=prompts.format_findings(qa.new_findings)
    )
    try:
        from samcloud.assistant.rejections import qa_feedback_text

        feedback = qa_feedback_text(qa.new_findings or [])
        if feedback:
            result.reply = f"{result.reply}\n{feedback}"
    except Exception:  # noqa: BLE001 - the plain findings stay
        pass
    if reply:
        result.reply = f"{result.reply}\n\n{reply}"
    result.proposal = None
    result.summary = []
    result.needs_confirmation = False
    result.notes = list(ctx.proposal.notes)
    result.reply = redact(result.reply, secrets)
    result.cloud = getattr(ctx, "cloud", None)
    return result


def _finish(
    result: TurnResult,
    ctx: Any,
    qa: QaResult | None,
    reply: str,
    secrets: tuple[str, ...],
) -> TurnResult:
    """Fill ``result`` from the turn's proposal (passed QA or no change)."""
    result.cloud = getattr(ctx, "cloud", None)
    summary = ctx.proposal.summary()
    result.qa = qa
    result.notes = list(ctx.proposal.notes)
    result.asks_manual = ctx.last_edit_key in (NO_EVIDENCE_KEY, MANUAL_NOT_ALLOWED_KEY)
    if summary:
        result.proposal = ctx.proposal
        result.summary = summary
        result.needs_confirmation = ctx.proposal.needs_confirmation()
        result.reply = reply or t("assistant.agent.proposal_ready", count=len(summary))
    else:
        result.reply = reply or t("assistant.agent.no_change")
    result.reply = redact(result.reply, secrets)
    return result


__all__ = [
    "ActivityProgress",
    "ContextBudget",
    "TurnResult",
    "classify_tool_step",
    "compress_tool_result",
    "context_budget",
    "context_window",
    "run_turn",
]
