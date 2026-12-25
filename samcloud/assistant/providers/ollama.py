# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ollama adapter (local or LAN server, no API key, no costs).

Endpoints: ``GET /api/tags`` (models), ``POST /api/show`` (capabilities, context length), ``POST /api/chat``
(non-streaming chat with tools).

Ollama silently truncates a prompt longer than its ``num_ctx`` (default only 2048-4096 tokens) and the model then tends to
repeat itself until the server aborts ("token repeat limit reached").  Every chat request therefore sends ``options`` with an
explicit ``num_ctx`` (see :func:`request_num_ctx`), ``num_predict`` and conservative sampling values.  ``num_ctx`` stays the
same between requests of one model (the model's window, capped by the settings) so Ollama does not reload the model; it only
grows when a prompt would not fit.

GPU memory (automatic review): :meth:`OllamaProvider.plan_context` picks the largest ``num_ctx`` between
``ollama_num_ctx_min`` and ``ollama_num_ctx_max`` whose estimated GPU memory (:func:`vram_need_gb`: model weights + KV
cache + runtime, measured profiles in :data:`VRAM_PROFILES`) fits into the free GPU memory minus
``ollama_vram_reserve_gb``; the chosen value is then sent with every request of that model (no reloads).
:meth:`OllamaProvider.unload` frees the GPU after a review (``keep_alive: 0``).
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import urlparse

from samcloud.app.i18n import t
from samcloud.assistant.providers.base import (
    OLLAMA_THINK_LEVELS,
    BadResponse,
    BaseProvider,
    ChatMessage,
    ChatResponse,
    ConnectionResult,
    ModelInfo,
    ToolCall,
    ToolSpec,
    Usage,
    estimate_tokens,
    http_json,
    parse_arguments,
    tool_names_by_id,
)

LOGGER = logging.getLogger(__name__)
_REMOTE: dict[tuple[str, str], bool] = {}  # (server, model) -> it runs at a remote service, as the server last said
_STOP_REASONS = {"stop": "end_turn", "length": "max_tokens"}

DEFAULT_NUM_CTX_MAX = (
    32768  # fallback of ``ollama_num_ctx_max`` (config/ai_assistant.yaml sets 65536)
)
MIN_NUM_CTX = 2048
DEFAULT_NUM_CTX_MIN = (
    16384  # settings ``ollama_num_ctx_min``: floor of the VRAM-adaptive review context
)
DEFAULT_VRAM_RESERVE_GB = (
    1.0  # settings ``ollama_vram_reserve_gb``: GPU memory kept free beyond the estimate
)
NUM_CTX_STEP = 8192  # the adaptive context is a multiple of this
GB = 1024.0**3
# GPU memory a model needs beyond its file size (GB) at a context size, measured on an RTX 4090 with Ollama 0.40.18
# (2026-11-29). qwen3.5:27b during a real review at 65536 (19.7k-token prompts with photo crops): the runner held
# 20.3 GB dedicated + 1.04 GB spilled to shared system memory = 21.34 GB (file 16.22 GB): KV cache 4.1 GB, compute,
# the vision projector's worst case (1.3 GB, allocated when images arrive) and the CUDA runtime. A short probe with one
# small image showed only +20.05 GB, so the profile uses the real-review value. qwen3.5 has hybrid attention (1 of 4
# layers full attention): ~2 GB KV cache per 32k tokens; beyond 64k the steps follow the growth ``ollama ps`` showed.
# Between / beyond the points the values are interpolated / extrapolated linearly.
VRAM_PROFILES: dict[str, tuple[tuple[int, float], ...]] = {
    "qwen3.5:27b": ((32768, 3.10), (65536, 5.12), (98304, 7.98), (131072, 10.50)),
    # smtek/Qwen3.8-27B:Q3_K_XL (file 13.38 GB, qwen35 hybrid attention), measured 2026-11-29 with one 768 px photo:
    # nvidia-smi delta 18.08 GB at 65536, 18.16 at 81920, 18.40 at 98304; at 131072 Ollama moved layers to the CPU
    # (size 15.4 GB, only 13.1 GB on the GPU), so that point is set high enough never to be chosen on a 24 GB GPU
    "smtek/Qwen3.8-27B:Q3_K_XL": (
        (32768, 4.55),
        (65536, 4.70),
        (81920, 4.78),
        (98304, 5.02),
        (131072, 9.50),
    ),
}
GENERIC_RUNTIME_GB = (
    0.6  # runtime + compute buffers of a model without a measured profile
)
GENERIC_KV_FACTOR = (
    1.3  # safety factor on the KV cache estimated from the model's architecture
)
GENERIC_KV_BYTES_PER_TOKEN = (
    160 * 1024
)  # KV cache per token when the architecture is unknown (conservative)
RECOMMENDED_MIN_CONTEXT = 16384  # models with a smaller window are not recommended (our prompts need ~8-17k tokens)
OUTPUT_MARGIN_TOKENS = (
    256  # template / special tokens on top of the estimated prompt and the answer
)
IMAGE_TOKENS = 1600  # an attached image counted as this many prompt tokens
MESSAGE_OVERHEAD_CHARS = 16  # role markers of the chat template per message
SAMPLING_OPTIONS: dict[str, float] = {
    "temperature": 0.2,
    "repeat_penalty": 1.1,
    "top_p": 0.9,
}
_INSTRUCT = re.compile(r"(instruct|chat|[-_:.]it(\b|[-_.]))", re.IGNORECASE)


def parse_num_ctx(value: Any) -> int | None:
    """The fixed context size of the ``ollama_num_ctx`` setting, or ``None`` for ``"auto"`` / invalid values."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = int(value)
    else:
        text = str(value).strip().lower().replace("_", "").replace(" ", "")
        if not text.isdigit():
            return None
        number = int(text)
    return number if number > 0 else None


def context_window(
    model_max: int | None, num_ctx: Any = "auto", num_ctx_max: int | None = None
) -> int:
    """Effective context window (tokens) of a model: the model maximum capped by the settings.

    ``num_ctx`` is the ``ollama_num_ctx`` setting (``"auto"`` or a number), ``num_ctx_max`` the ``ollama_num_ctx_max``
    setting (default :data:`DEFAULT_NUM_CTX_MAX`).  The model maximum always wins over a larger setting.
    """
    limit = int(num_ctx_max or DEFAULT_NUM_CTX_MAX)
    cap = int(model_max) if model_max else limit
    manual = parse_num_ctx(num_ctx)
    base = manual if manual is not None else min(limit, cap)
    return int(min(cap, max(MIN_NUM_CTX, base)))


def request_num_ctx(
    model_max: int | None, num_ctx: Any, num_ctx_max: int | None, needed_tokens: int
) -> int:
    """``options.num_ctx`` for one request: the :func:`context_window`, raised to ``needed_tokens`` but never above the
    model maximum (the agent keeps prompts inside the window, so the raise is only a safety net)."""
    window = context_window(model_max, num_ctx, num_ctx_max)
    cap = (
        int(model_max)
        if model_max
        else max(window, int(num_ctx_max or DEFAULT_NUM_CTX_MAX))
    )
    return int(min(max(window, int(needed_tokens)), cap))


def kv_bytes_per_token(model_info: dict[str, Any] | None) -> int | None:
    """KV cache bytes per context token (f16) from ``/api/show`` ``model_info``: attention layers (``block_count``, divided
    by ``full_attention_interval`` for hybrid models) x KV heads x (key + value length) x 2; None when unknown."""
    if not isinstance(model_info, dict):
        return None
    values: dict[str, Any] = {}
    for name, value in model_info.items():
        parts = str(name).split(".")
        if len(parts) < 2 or parts[1] in ("vision", "audio"):
            continue
        values.setdefault(".".join(parts[1:]), value)

    def number(value: Any) -> float | None:
        if isinstance(value, list):
            numbers = [
                float(item)
                for item in value
                if isinstance(item, (int, float)) and not isinstance(item, bool)
            ]
            return max(numbers) if numbers else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    blocks = number(values.get("block_count"))
    heads = number(values.get("attention.head_count"))
    kv_heads = number(values.get("attention.head_count_kv")) or heads
    embedding = number(values.get("embedding_length"))
    key = number(values.get("attention.key_length")) or (
        embedding / heads if embedding and heads else None
    )
    value = number(values.get("attention.value_length")) or key
    if not blocks or not kv_heads or not key or not value:
        return None
    pattern = values.get("attention.sliding_window_pattern")
    if (
        isinstance(pattern, list)
        and pattern
        and all(isinstance(item, bool) for item in pattern)
    ):
        # sliding-window layers keep only the window (a constant, inside the runtime margin): count the full layers
        heads_raw = values.get("attention.head_count_kv")
        per_layer = (
            heads_raw
            if isinstance(heads_raw, list) and len(heads_raw) == len(pattern)
            else [kv_heads] * len(pattern)
        )
        full = sum(
            float(per_layer[index])
            for index, sliding in enumerate(pattern)
            if not sliding
        )
        return int(max(1.0, full) * (key + value) * 2)
    interval = number(values.get("full_attention_interval")) or 1.0
    layers = max(1.0, blocks / max(1.0, interval))
    return int(layers * kv_heads * (key + value) * 2)


def _interpolate(points: tuple[tuple[int, float], ...], num_ctx: int) -> float:
    ordered = sorted(points)
    if len(ordered) == 1:
        return ordered[0][1]
    pairs = list(zip(ordered, ordered[1:]))
    for index, ((x0, y0), (x1, y1)) in enumerate(pairs):
        if num_ctx <= x1 or index == len(pairs) - 1:
            return y0 + (y1 - y0) * (num_ctx - x0) / float(x1 - x0)
    return ordered[-1][1]


def vram_need_gb(
    model: str, size_bytes: int | None, num_ctx: int, kv_per_token: int | None = None
) -> float:
    """Estimated GPU memory (GB) of ``model`` loaded with ``num_ctx``: file size + measured profile
    (:data:`VRAM_PROFILES`), else file size + runtime + KV cache x safety factor."""
    size_gb = float(size_bytes or 0) / GB
    profile = VRAM_PROFILES.get(str(model))
    if profile:
        return size_gb + max(0.3, _interpolate(profile, int(num_ctx)))
    per_token = int(kv_per_token or GENERIC_KV_BYTES_PER_TOKEN)
    return (
        size_gb + GENERIC_RUNTIME_GB + GENERIC_KV_FACTOR * per_token * int(num_ctx) / GB
    )


@dataclass
class ContextPlan:
    """Result of :func:`plan_num_ctx`: the context size and how it was chosen."""

    num_ctx: int
    need_gb: float | None  # estimated GPU memory of the model with num_ctx
    free_gb: (
        float | None
    )  # GPU memory counted as available (free + releasable + idle Ollama models)
    fits: bool  # the model fits into the GPU with at least the floor context
    source: str  # "vram" (adaptive), "manual" (fixed ollama_num_ctx), "unknown" (no GPU info)

    def describe(self, model: str, photos: bool | None = None) -> str:
        """ "Ollama qwen3.5:27b, num_ctx 65536, photos on, 20.0 GB of 21.3 GB free (vram)"."""
        parts = [f"Ollama {model}", f"num_ctx {self.num_ctx}"]
        if photos is not None:
            parts.append(f"photos {'on' if photos else 'off'}")
        if self.need_gb is not None:
            parts.append(
                f"{self.need_gb:.1f} GB"
                + (
                    f" of {self.free_gb:.1f} GB free"
                    if self.free_gb is not None
                    else ""
                )
            )
        return ", ".join(parts) + f" ({self.source})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_ctx": self.num_ctx,
            "need_gb": None if self.need_gb is None else round(self.need_gb, 2),
            "free_gb": None if self.free_gb is None else round(self.free_gb, 2),
            "fits": self.fits,
            "source": self.source,
        }


def plan_num_ctx(
    model: str,
    size_bytes: int | None,
    free_gb: float | None,
    *,
    model_max: int | None = None,
    kv_per_token: int | None = None,
    num_ctx: Any = "auto",
    num_ctx_min: int | None = None,
    num_ctx_max: int | None = None,
    reserve_gb: float | None = None,
) -> ContextPlan:
    """The largest context (multiple of :data:`NUM_CTX_STEP`) from ``num_ctx_min`` to ``num_ctx_max`` (and the model
    maximum) whose :func:`vram_need_gb` plus ``reserve_gb`` fits into ``free_gb``.

    A fixed ``num_ctx`` setting is kept as it is (``source`` "manual"). Unknown free memory or size gives the
    :func:`context_window` (``source`` "unknown"). When even the floor does not fit, the floor is returned with
    ``fits`` False (the caller falls back to a smaller model / no photos)."""
    upper = int(num_ctx_max or DEFAULT_NUM_CTX_MAX)
    lower = int(num_ctx_min or DEFAULT_NUM_CTX_MIN)
    if model_max:
        upper = min(upper, int(model_max))
    upper = max(MIN_NUM_CTX, upper)
    lower = max(MIN_NUM_CTX, min(lower, upper))
    reserve = (
        DEFAULT_VRAM_RESERVE_GB if reserve_gb is None else max(0.0, float(reserve_gb))
    )
    manual = parse_num_ctx(num_ctx)
    if manual is not None:
        value = int(min(manual, int(model_max))) if model_max else int(manual)
        need = (
            vram_need_gb(model, size_bytes, value, kv_per_token) if size_bytes else None
        )
        fits = free_gb is None or need is None or need + reserve <= free_gb
        return ContextPlan(value, need, free_gb, fits, "manual")
    if free_gb is None or not size_bytes:
        return ContextPlan(
            context_window(model_max, "auto", upper), None, free_gb, True, "unknown"
        )
    candidates = [upper] + [
        value
        for value in range(
            (upper // NUM_CTX_STEP) * NUM_CTX_STEP, lower - 1, -NUM_CTX_STEP
        )
        if value < upper
    ]
    if candidates[-1] != lower:
        candidates.append(lower)
    for value in candidates:
        if value < lower:
            continue
        need = vram_need_gb(model, size_bytes, value, kv_per_token)
        if need + reserve <= free_gb:
            return ContextPlan(int(value), need, free_gb, True, "vram")
    return ContextPlan(
        lower,
        vram_need_gb(model, size_bytes, lower, kv_per_token),
        free_gb,
        False,
        "vram",
    )


def is_local_url(url: str) -> bool:
    """True for an Ollama server on this machine (its GPU is the one nvidia-smi reports)."""
    try:
        host = (urlparse(str(url)).hostname or "").lower()
    except ValueError:
        return False
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(
        ".localhost"
    )


def _server(url: str | None) -> str:
    return str(url or "http://localhost:11434").strip().rstrip("/")


def known_remote(url: str, model: str) -> bool | None:
    """Whether a model of this Ollama server runs at a remote service (also an alias without "cloud" in its name); None
    when the server was not asked yet.  No request."""
    return _REMOTE.get((_server(url), model))


def is_instruct(model_id: str) -> bool:
    """True for instruction / chat tuned model names (``...-instruct``, ``...-chat``, ``...-it``)."""
    return bool(_INSTRUCT.search(str(model_id or "")))


def is_suitable(info: ModelInfo) -> bool:
    """A local model with tool support and a context window of at least :data:`RECOMMENDED_MIN_CONTEXT` tokens."""
    return (
        info.supports_tools is True
        and not info.remote
        and info.context_length is not None
        and info.context_length >= RECOMMENDED_MIN_CONTEXT
    )


def model_warnings(info: ModelInfo | None) -> list[str]:
    """Warning codes for a model: ``no_tools``, ``tools_unknown``, ``small_context``, ``remote``."""
    if info is None:
        return []
    codes = []
    if info.supports_tools is False:
        codes.append("no_tools")
    elif info.supports_tools is None:
        codes.append("tools_unknown")
    if (
        info.context_length is not None
        and info.context_length < RECOMMENDED_MIN_CONTEXT
    ):
        codes.append("small_context")
    if info.remote:
        codes.append("remote")
    return codes


def rank_models(models: Iterable[ModelInfo]) -> list[ModelInfo]:
    """Models that can (or might) call tools, most suitable first: local models with tools and a large window, instruct
    models before others, larger before smaller.  Models known to lack tool support are left out."""
    candidates = [info for info in models if info.supports_tools is not False]

    def key(info: ModelInfo) -> tuple:
        return (
            0 if is_suitable(info) else 1,
            1 if info.remote else 0,
            0 if info.supports_tools else 1,
            0 if is_instruct(info.id) else 1,
            -(info.size_bytes or 0),
            -(info.context_length or 0),
            info.id,
        )

    return sorted(candidates, key=key)


def recommended_model(models: Iterable[ModelInfo]) -> str | None:
    """Id of the recommended model (first suitable one of :func:`rank_models`), or ``None``."""
    for info in rank_models(models):
        if is_suitable(info):
            return info.id
    return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _capabilities(info: ModelInfo, capabilities: Any) -> None:
    if isinstance(capabilities, list):
        names = {str(item).lower() for item in capabilities}
        info.supports_tools = "tools" in names
        info.supports_images = "vision" in names
        if "thinking" in names:
            info.effort_levels = OLLAMA_THINK_LEVELS


def _context_from_show(data: dict[str, Any]) -> int | None:
    """``model_info.<arch>.context_length``, else ``details.context_length``, else ``num_ctx`` of the parameters."""
    model_info = data.get("model_info")
    if isinstance(model_info, dict):
        for name, value in model_info.items():
            if str(name).endswith(".context_length") and _int_or_none(value):
                return _int_or_none(value)
    details = data.get("details")
    if isinstance(details, dict) and _int_or_none(details.get("context_length")):
        return _int_or_none(details.get("context_length"))
    parameters = data.get("parameters")
    if isinstance(parameters, str):
        match = re.search(r"^\s*num_ctx\s+(\d+)", parameters, re.MULTILINE)
        if match:
            return _int_or_none(match.group(1))
    return None


class OllamaProvider(BaseProvider):
    """Chat with models served by an Ollama server at ``base_url`` (e.g. ``http://localhost:11434``).

    ``num_ctx`` / ``num_ctx_max`` are the ``ollama_num_ctx`` / ``ollama_num_ctx_max`` settings (see :func:`context_window`).
    """

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        *,
        timeout: float = 30.0,
        num_ctx: Any = "auto",
        num_ctx_max: int | None = None,
    ) -> None:
        self.base_url = _server(base_url)
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.num_ctx_max = _int_or_none(num_ctx_max) or DEFAULT_NUM_CTX_MAX
        self._show_cache: dict[
            str, ModelInfo
        ] = {}  # /api/show answers per model (this adapter instance)
        self._arch: dict[
            str, dict[str, Any]
        ] = {}  # raw ``model_info`` of /api/show per model (KV cache estimate)
        self._planned: dict[
            str, int
        ] = {}  # model -> num_ctx fixed by plan_context (GPU memory plan of the review)
        self._thinking: dict[
            str, bool
        ] = {}  # model -> reports the "thinking" capability
        self.last_options: dict[str, Any] = {}
        # An explicit effort overrides the model's default when it supports thinking.
        self.think: bool | None = None
        self._cancel = threading.Event()
        self._response: Any = (
            None  # open response of the active chat request (closed by ``cancel``)
        )
        self._response_lock = threading.Lock()

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    # -------------------------------------------------------------------------------- cancellation

    def cancel(self) -> None:
        """Abort the running chat request: set the cancel flag and close its open response. Never raises."""
        try:
            self._cancel.set()
            with self._response_lock:
                response = self._response
            if response is not None:
                response.close()
        except Exception:  # noqa: BLE001 - cancellation is best effort
            LOGGER.debug("Ollama cancel failed", exc_info=True)

    def _begin_request(self) -> None:
        """Reset the cancel state before a new request (tracked under the lock)."""
        with self._response_lock:
            self._cancel.clear()
            self._response = None

    def _track_response(self, response: Any) -> None:
        """Remember the open response of the active request; close it right away if cancel was already requested."""
        with self._response_lock:
            self._response = response
            cancelled = self._cancel.is_set()
        if cancelled:
            try:
                response.close()
            except Exception:  # noqa: BLE001 - a half-read response must never raise
                pass

    def _end_request(self) -> None:
        """Forget the response of the request that just finished."""
        with self._response_lock:
            self._response = None

    def context_window_for(self, info: ModelInfo | None) -> int:
        """Effective context window the chat requests use for ``info`` (see :func:`context_window`; a context fixed by
        :meth:`plan_context` wins)."""
        model_max = info.context_length if info is not None else None
        planned = self._planned.get(info.id) if info is not None else None
        if planned:
            return int(min(planned, model_max)) if model_max else int(planned)
        return context_window(model_max, self.num_ctx, self.num_ctx_max)

    # -------------------------------------------------------------------------------- GPU memory

    def is_local(self) -> bool:
        """True when the server runs on this machine (nvidia-smi sees its GPU)."""
        return is_local_url(self.base_url)

    def kv_bytes_per_token(self, model: str) -> int | None:
        """KV cache bytes per token of ``model`` from its architecture (:func:`kv_bytes_per_token`), None if unknown."""
        if model not in self._arch:
            try:
                self.model_info(model)
            except Exception:  # noqa: BLE001 - unknown architecture: the generic estimate applies
                return None
        return kv_bytes_per_token(self._arch.get(model))

    def loaded_models(self) -> dict[str, dict[str, Any]]:
        """``{name: {"size_gb", "vram_gb", "num_ctx"}}`` of the models the server holds in memory (``/api/ps``); ``{}``
        when the server cannot tell. Never raises."""
        try:
            data = http_json(
                "GET",
                self._url("/api/ps"),
                timeout=min(self.timeout, 5.0),
                not_found_is_model=False,
            )
        except Exception:  # noqa: BLE001 - unknown = nothing loaded
            return {}
        result: dict[str, dict[str, Any]] = {}
        for item in (data.get("models") if isinstance(data, dict) else None) or []:
            if not isinstance(item, dict) or not (
                item.get("name") or item.get("model")
            ):
                continue
            size = _int_or_none(item.get("size")) or 0
            vram = _int_or_none(item.get("size_vram"))
            result[str(item.get("name") or item.get("model"))] = {
                "size_gb": round(size / GB, 3),
                "vram_gb": round((vram if vram is not None else size) / GB, 3),
                "num_ctx": _int_or_none(item.get("context_length")),
            }
        return result

    def unload(self, model: str) -> bool:
        """Unload ``model`` from the GPU now (``/api/generate`` with ``keep_alive: 0``); True when the server accepted.
        Never raises."""
        if not str(model or "").strip():
            return False
        try:
            http_json(
                "POST",
                self._url("/api/generate"),
                body={"model": str(model), "keep_alive": 0},
                timeout=min(self.timeout, 30.0),
            )
        except Exception as error:  # noqa: BLE001 - a model that is not loaded / an unreachable server is fine
            LOGGER.info(
                "Ollama unload of the review model failed: %s", type(error).__name__
            )
            return False
        self._planned.pop(str(model), None)
        return True

    def plan_context(
        self,
        model: str,
        *,
        free_gb: float | None,
        size_bytes: int | None = None,
        num_ctx_min: int | None = None,
        num_ctx_max: int | None = None,
        reserve_gb: float | None = None,
        loaded_num_ctx: int | None = None,
    ) -> ContextPlan:
        """Pick ``num_ctx`` for ``model`` from the GPU memory counted as available (``free_gb``, see :func:`plan_num_ctx`)
        and send it with every following request of that model (until :meth:`unload`). ``num_ctx_max`` defaults to
        the adapter's ``num_ctx_max``; a fixed ``ollama_num_ctx`` setting is kept. Never raises."""
        model_max = self._model_max(model)
        if loaded_num_ctx and parse_num_ctx(self.num_ctx) is None:
            # the model is already loaded (another review / the chat): keep its context, a new one would reload it
            plan = ContextPlan(int(loaded_num_ctx), None, free_gb, True, "loaded")
            self._planned[str(model)] = int(plan.num_ctx)
            return plan
        try:
            plan = plan_num_ctx(
                model,
                size_bytes,
                free_gb,
                model_max=model_max,
                kv_per_token=self.kv_bytes_per_token(model),
                num_ctx=self.num_ctx,
                num_ctx_min=num_ctx_min,
                num_ctx_max=num_ctx_max or self.num_ctx_max,
                reserve_gb=reserve_gb,
            )
        except Exception as error:  # noqa: BLE001 - planning is an optimisation: keep the configured window
            LOGGER.warning(
                "Ollama context plan failed (%s); keeping the configured window",
                type(error).__name__,
            )
            return ContextPlan(
                context_window(model_max, self.num_ctx, self.num_ctx_max),
                None,
                free_gb,
                True,
                "unknown",
            )
        self._planned[str(model)] = int(plan.num_ctx)
        return plan

    # -------------------------------------------------------------------------------- models

    def list_models(self) -> list[ModelInfo]:
        """All models of the server with capabilities, context length and size.

        Newer servers report capabilities and context length in ``/api/tags``; for older ones ``/api/show`` is asked per
        model (failures leave the values unknown).
        """
        data = http_json(
            "GET",
            self._url("/api/tags"),
            timeout=self.timeout,
            not_found_is_model=False,
        )
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            raise BadResponse(t("assistant.settings.error.bad_json"))
        result = []
        for entry in models:
            if not isinstance(entry, dict) or not (
                entry.get("name") or entry.get("model")
            ):
                continue
            info = ModelInfo(
                id=str(entry.get("name") or entry.get("model")),
                input_usd_per_mtok=0.0,
                output_usd_per_mtok=0.0,
                size_bytes=_int_or_none(entry.get("size")),
                remote=bool(entry.get("remote_host") or entry.get("remote_model")),
            )
            details = (
                entry.get("details") if isinstance(entry.get("details"), dict) else {}
            )
            info.context_length = _int_or_none(details.get("context_length"))
            info.parameter_size = str(details.get("parameter_size") or "") or None
            _capabilities(info, entry.get("capabilities"))
            if info.supports_tools is None or info.context_length is None:
                try:
                    shown: ModelInfo | None = self.model_info(info.id)
                except Exception as error:  # noqa: BLE001 - one broken model must not hide the others
                    LOGGER.info(
                        "Ollama /api/show for one model failed: %s",
                        type(error).__name__,
                    )
                    shown = None
                if shown is not None:
                    if info.supports_tools is None:
                        info.supports_tools, info.supports_images = (
                            shown.supports_tools,
                            shown.supports_images,
                        )
                    info.context_length = info.context_length or shown.context_length
                    info.parameter_size = info.parameter_size or shown.parameter_size
                    info.effort_levels = info.effort_levels or shown.effort_levels
            _REMOTE[self.base_url, info.id] = info.remote
            result.append(info)
        return result

    def model_info(self, model: str) -> ModelInfo:
        """Capabilities and context length of ``model`` from ``/api/show`` (cached per model on this adapter)."""
        cached = self._show_cache.get(model)
        if cached is not None:
            return ModelInfo(**vars(cached))
        data = http_json(
            "POST", self._url("/api/show"), body={"model": model}, timeout=self.timeout
        )
        info = ModelInfo(id=model, input_usd_per_mtok=0.0, output_usd_per_mtok=0.0)
        if isinstance(data, dict):
            if isinstance(data.get("model_info"), dict):
                self._arch[model] = {
                    str(key): value
                    for key, value in data["model_info"].items()
                    if not isinstance(value, list) or len(value) <= 512
                }
            _capabilities(info, data.get("capabilities"))
            caps = data.get("capabilities")
            self._thinking[model] = isinstance(caps, list) and "thinking" in {
                str(item).lower() for item in caps
            }
            info.context_length = _context_from_show(data)
            details = (
                data.get("details") if isinstance(data.get("details"), dict) else {}
            )
            info.parameter_size = str(details.get("parameter_size") or "") or None
            info.remote = bool(data.get("remote_host") or data.get("remote_model"))
            _REMOTE[self.base_url, model] = info.remote
        self._show_cache[model] = info
        return ModelInfo(**vars(info))

    def _model_max(self, model: str) -> int | None:
        try:
            return self.model_info(model).context_length
        except Exception as error:  # noqa: BLE001 - the chat request itself reports server problems
            LOGGER.debug(
                "Ollama context length of the model unknown (%s)", type(error).__name__
            )
            return None

    def options_for(
        self,
        model: str,
        wire_messages: list[dict[str, Any]],
        wire_tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> dict[str, Any]:
        """``options`` of one chat request (``num_ctx`` from the estimated prompt size, see :func:`request_num_ctx`)."""
        images = 0
        chars = 0
        for item in wire_messages:
            images += len(item.get("images") or [])
            chars += len(str(item.get("content") or "")) + MESSAGE_OVERHEAD_CHARS
            if item.get("tool_calls"):
                chars += len(
                    json.dumps(item["tool_calls"], ensure_ascii=False, default=str)
                )
        if wire_tools:
            chars += len(json.dumps(wire_tools, ensure_ascii=False))
        needed = (
            estimate_tokens(chars)
            + images * IMAGE_TOKENS
            + int(max_tokens)
            + OUTPUT_MARGIN_TOKENS
        )
        planned = self._planned.get(model)
        if planned:  # GPU memory plan of the review: the fixed window (raised only for an oversized prompt)
            num_ctx = request_num_ctx(self._model_max(model), planned, planned, needed)
        else:
            num_ctx = request_num_ctx(
                self._model_max(model), self.num_ctx, self.num_ctx_max, needed
            )
        return {"num_ctx": num_ctx, "num_predict": min(int(max_tokens), num_ctx), **SAMPLING_OPTIONS}

    # -------------------------------------------------------------------------------- chat

    @staticmethod
    def _wire_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        names = tool_names_by_id(messages)
        wire: list[dict[str, Any]] = []
        for message in messages:
            item: dict[str, Any] = {
                "role": message.role,
                "content": message.content or "",
            }
            if message.images:
                item["images"] = [
                    base64.b64encode(image).decode("ascii") for image in message.images
                ]
            if message.role == "assistant" and message.tool_calls:
                item["tool_calls"] = [
                    {"function": {"name": call.name, "arguments": call.arguments}}
                    for call in message.tool_calls
                ]
            if message.role == "tool":
                item["tool_name"] = names.get(message.tool_call_id or "", "")
            wire.append(item)
        return wire

    def chat(
        self,
        messages: list[ChatMessage],
        tools: list[ToolSpec],
        *,
        model: str,
        max_tokens: int,
        timeout: float,
        effort: str | None = None,
    ) -> ChatResponse:
        wire = self._wire_messages(messages)
        wire_tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
        options = self.options_for(model, wire, wire_tools, max_tokens)
        self.last_options = dict(options)
        body: dict[str, Any] = {
            "model": model,
            "messages": wire,
            "stream": False,
            "options": options,
        }
        if wire_tools:
            body["tools"] = wire_tools
        think = self.think
        if effort is not None:
            text = str(effort).strip().lower()
            if text in {"on", "true", "yes", "1", "low", "medium", "high", "xhigh", "max"}:
                think = True
            elif text in {"off", "false", "no", "0"}:
                think = False
        if think is not None and self._thinking.get(model):
            body["think"] = bool(think)
        self._begin_request()
        try:
            data = http_json(
                "POST",
                self._url("/api/chat"),
                body=body,
                timeout=timeout,
                on_response=self._track_response,
            )
        finally:
            self._end_request()
        message = data.get("message") if isinstance(data, dict) else None
        if not isinstance(message, dict):
            raise BadResponse(t("assistant.settings.error.bad_json"))
        calls = []
        for index, raw in enumerate(message.get("tool_calls") or []):
            function = raw.get("function") if isinstance(raw, dict) else None
            if not isinstance(function, dict) or not function.get("name"):
                continue
            call_id = str(raw.get("id") or f"call_{index}_{uuid.uuid4().hex[:8]}")
            calls.append(
                ToolCall(
                    id=call_id,
                    name=str(function["name"]),
                    arguments=parse_arguments(function.get("arguments")),
                )
            )
        done_reason = str(data.get("done_reason") or "").strip()
        if calls and done_reason != "length":  # cut off: the last call may be incomplete
            reason = "tool_use"
        elif not done_reason:
            reason = "end_turn"
        else:
            reason = _STOP_REASONS.get(done_reason, done_reason)
        usage = Usage(
            int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)
        )
        return ChatResponse(
            ChatMessage("assistant", str(message.get("content") or ""), calls),
            usage,
            reason,
            str(data.get("model") or model),
        )

    # -------------------------------------------------------------------------------- test

    def _probe(self, model: str | None) -> ConnectionResult:
        # list the models first: a clear "unreachable" before any model question
        models = self.list_models()
        if not model:
            return ConnectionResult(
                True, "ok", t("assistant.settings.test.ok_models", count=len(models))
            )
        return super()._probe(model)


__all__ = [
    "ContextPlan",
    "DEFAULT_NUM_CTX_MAX",
    "DEFAULT_NUM_CTX_MIN",
    "DEFAULT_VRAM_RESERVE_GB",
    "OllamaProvider",
    "RECOMMENDED_MIN_CONTEXT",
    "VRAM_PROFILES",
    "context_window",
    "is_instruct",
    "is_local_url",
    "is_suitable",
    "kv_bytes_per_token",
    "model_warnings",
    "parse_num_ctx",
    "plan_num_ctx",
    "rank_models",
    "recommended_model",
    "request_num_ctx",
    "vram_need_gb",
]
