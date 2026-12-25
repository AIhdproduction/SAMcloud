# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""OpenAI and OpenRouter adapter (OpenAI-compatible Chat Completions API).

One class for both services, differing by base URL and small flags:

* OpenAI: ``max_completion_tokens``; ``GET {base}/models`` (ids only), ``GET {base}/models/{id}``.
* OpenRouter: ``max_tokens``; neutral ``HTTP-Referer``/``X-Title`` headers; ``GET {base}/models`` with live prices
  (USD per token, converted to USD per million tokens), tool and image support; ``GET {base}/key`` checks the key.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import urllib.parse
import uuid
from typing import Any

from samcloud.assistant.review_budget import model_window
from samcloud.app.i18n import t
from samcloud.assistant.providers.base import (
    OPENAI_EFFORT_LEVELS,
    OPENROUTER_EFFORT_LEVELS,
    BadResponse,
    BaseProvider,
    ChatMessage,
    ChatResponse,
    ModelInfo,
    ModelMissing,
    ToolCall,
    ToolSpec,
    Usage,
    http_json,
    parse_arguments,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
_STOP_REASONS = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
}


# OpenAI models that accept image input (prefixes); anything else is treated as text only
OPENAI_VISION_PREFIXES: tuple[str, ...] = (
    "gpt-5",
    "gpt-4.1",
    "gpt-4o",
    "gpt-4-turbo",
    "chatgpt-4o",
    "o3",
    "o4",
    "o1",
)
OPENAI_TEXT_ONLY_MARKERS: tuple[str, ...] = (
    "-audio",
    "-realtime",
    "-search",
    "-transcribe",
    "-tts",
    "o1-mini",
    "o3-mini",
    "-codex",
)


def openai_vision(model_id: str) -> bool:
    """Whether an OpenAI model id accepts images (known vision families; unknown ids count as text only)."""
    name = str(model_id or "").lower()
    if any(marker in name for marker in OPENAI_TEXT_ONLY_MARKERS):
        return False
    return name.startswith(OPENAI_VISION_PREFIXES)


OPENAI_REASONING_PREFIXES: tuple[str, ...] = ("gpt-5", "o1", "o3", "o4")
OPENROUTER_REASONING_PREFIXES: tuple[str, ...] = (
    "anthropic/claude",
    "openai/gpt-5",
    "openai/o1",
    "openai/o3",
    "openai/o4",
    "google/gemini-2.5",
    "deepseek/",
    "x-ai/grok",
    "qwen/qwq",
)


def openai_reasoning(model_id: str) -> bool:
    """Whether an OpenAI model id belongs to a reasoning family that accepts ``reasoning_effort``."""
    name = str(model_id or "").lower()
    if any(marker in name for marker in OPENAI_TEXT_ONLY_MARKERS):
        return False
    return name.startswith(OPENAI_REASONING_PREFIXES)


def openrouter_reasoning(model_id: str) -> bool:
    """Whether an OpenRouter model id belongs to a known reasoning family (accepts ``reasoning.effort``)."""
    name = str(model_id or "").lower()
    return name.startswith(OPENROUTER_REASONING_PREFIXES)


def _image_url(image: bytes) -> str:
    mime = "image/png" if image[:4] == b"\x89PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(image).decode("ascii")


def _per_mtok(value: Any) -> float | None:
    """USD per token (string or number) → USD per million tokens; negative/invalid → None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number * 1_000_000, 6) if number >= 0 else None


class OpenAICompatProvider(BaseProvider):
    """Chat Completions client for ``name`` ``"openai"`` or ``"openrouter"``."""

    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str | None = None,
        *,
        timeout: float = 30.0,
    ) -> None:
        if name not in DEFAULT_BASE_URLS and not (name == "other" and base_url):
            raise ValueError(f"unknown OpenAI-compatible provider: {name}")
        self.name = name
        self._api_key = str(api_key or "").strip()
        self.base_url = str(base_url or DEFAULT_BASE_URLS[name]).strip().rstrip("/")
        self.timeout = timeout
        self._models: dict[str, ModelInfo] | None = None
        self._cancel = threading.Event()
        self._response: Any = (
            None  # open response of the active chat request (closed by ``cancel``)
        )
        self._response_lock = threading.Lock()
        # review profile (samcloud.assistant.review_profiles): image detail ("" = not sent) and parallel tool calls
        # (None = not sent)
        self.image_detail = ""
        self.parallel_tool_calls: bool | None = None

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatProvider(name={self.name!r}, base_url={self.base_url!r})"

    @property
    def is_openrouter(self) -> bool:
        return self.name == "openrouter"

    def _secrets(self) -> tuple[str, ...]:
        return (self._api_key,)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if self.is_openrouter:
            headers.update({"HTTP-Referer": "SAMcloud", "X-Title": "SAMcloud"})
        return headers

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
            LOGGER.debug("OpenAI-compatible cancel failed", exc_info=True)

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

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: Any = None,
        timeout: float | None = None,
        not_found_is_model: bool = True,
        track: bool = False,
    ) -> Any:
        extra: dict[str, Any] = {"on_response": self._track_response} if track else {}
        return http_json(
            method,
            f"{self.base_url}{path}",
            headers=self._headers(),
            body=body,
            timeout=self.timeout if timeout is None else timeout,
            secrets=self._secrets(),
            not_found_is_model=not_found_is_model,
            **extra,
        )

    # -------------------------------------------------------------------------------- models

    def _parse_model(self, entry: dict[str, Any]) -> ModelInfo:
        info = ModelInfo(id=str(entry["id"]), context_length=model_window(entry) or None)
        try:  # the list endpoint reports a creation timestamp (OpenAI and OpenRouter)
            info.created = int(entry.get("created") or 0) or None
        except (TypeError, ValueError):
            info.created = None
        if self.name == "other":
            modalities = entry.get("input_modalities")
            info.supports_images = "image" in modalities if isinstance(modalities, list) else True
            info.effort_levels = OPENAI_EFFORT_LEVELS
            return info
        if not self.is_openrouter:
            info.supports_images = openai_vision(info.id)
            info.effort_levels = (
                OPENAI_EFFORT_LEVELS if openai_reasoning(info.id) else ()
            )
            return info
        pricing = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
        info.input_usd_per_mtok = _per_mtok(pricing.get("prompt"))
        info.output_usd_per_mtok = _per_mtok(pricing.get("completion"))
        parameters = entry.get("supported_parameters")
        if isinstance(parameters, list):
            info.supports_tools = "tools" in parameters
        info.effort_levels = (
            OPENROUTER_EFFORT_LEVELS
            if (isinstance(parameters, list) and "reasoning" in parameters)
            or openrouter_reasoning(info.id)
            else ()
        )
        architecture = (
            entry.get("architecture")
            if isinstance(entry.get("architecture"), dict)
            else {}
        )
        modalities = architecture.get("input_modalities")
        if isinstance(modalities, list):
            info.supports_images = "image" in modalities
        return info

    def list_models(self) -> list[ModelInfo]:
        data = self._request("GET", "/models", not_found_is_model=False)
        entries = data.get("data") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise BadResponse(t("assistant.settings.error.bad_json"))
        models = [
            self._parse_model(entry)
            for entry in entries
            if isinstance(entry, dict) and entry.get("id")
        ]
        models.sort(key=lambda info: info.id)
        self._models = {info.id: info for info in models}
        return models

    def model_info(self, model: str) -> ModelInfo:
        if self.name == "other":
            return self.endpoint_model_info(model)
        if self.is_openrouter:
            models = (
                self._models
                if self._models is not None
                else {m.id: m for m in self.list_models()}
            )
            info = models.get(model)
            if info is None:
                raise ModelMissing(
                    t("assistant.settings.error.model_missing", detail=model)
                )
            return info
        data = self._request("GET", "/models/" + urllib.parse.quote(model, safe=""))
        entry = data if isinstance(data, dict) else {}
        return self._parse_model({**entry, "id": entry.get("id") or model})

    def _check_auth(self) -> None:
        if (
            self.is_openrouter
        ):  # the OpenRouter model list is public; the key endpoint needs a valid key
            self._request("GET", "/key", not_found_is_model=False)

    # -------------------------------------------------------------------------------- chat

    @staticmethod
    def _wire_messages(
        messages: list[ChatMessage], detail: str = ""
    ) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "tool":
                wire.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.tool_call_id or "",
                        "content": message.content or "",
                    }
                )
                continue
            if message.role == "assistant":
                item: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or None,
                }
                if message.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in message.tool_calls
                    ]
                wire.append(item)
                continue
            if message.images and message.role == "user":
                parts: list[dict[str, Any]] = []
                if message.content:
                    parts.append({"type": "text", "text": message.content})
                for image in message.images:
                    image_url: dict[str, Any] = {"url": _image_url(image)}
                    if detail:
                        image_url["detail"] = detail
                    parts.append({"type": "image_url", "image_url": image_url})
                wire.append({"role": "user", "content": parts})
                continue
            wire.append({"role": message.role, "content": message.content or ""})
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
        body: dict[str, Any] = {
            "model": model,
            "messages": self._wire_messages(
                messages, str(getattr(self, "image_detail", "") or "")
            ),
        }
        body["max_tokens" if self.name in ("other", "openrouter") else "max_completion_tokens"] = int(
            max_tokens
        )
        if effort:
            if self.is_openrouter:
                body["reasoning"] = {"effort": effort}
            else:
                body["reasoning_effort"] = effort
        if tools:
            body["tools"] = [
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
            parallel = getattr(self, "parallel_tool_calls", None)
            if parallel is not None:
                body["parallel_tool_calls"] = bool(parallel)
        self._begin_request()
        try:
            data = self._request(
                "POST", "/chat/completions", body=body, timeout=timeout, track=True
            )
        finally:
            self._end_request()
        choices = data.get("choices") if isinstance(data, dict) else None
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
        ):
            raise BadResponse(t("assistant.settings.error.bad_json"))
        choice = choices[0]
        message = (
            choice.get("message") if isinstance(choice.get("message"), dict) else {}
        )
        calls: list[ToolCall] = []
        for index, raw in enumerate(message.get("tool_calls") or []):
            function = raw.get("function") if isinstance(raw, dict) else None
            if not isinstance(function, dict) or not function.get("name"):
                continue
            call_id = (
                str(raw.get("id") or "").strip()
                or f"call_{index}_{uuid.uuid4().hex[:8]}"
            )
            calls.append(
                ToolCall(
                    id=call_id,
                    name=str(function["name"]),
                    arguments=parse_arguments(function.get("arguments")),
                )
            )
        finish = str(choice.get("finish_reason") or ("tool_calls" if calls else "stop"))
        reason = "tool_use" if calls and finish != "length" else _STOP_REASONS.get(finish, finish)
        usage_data = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        details = (
            usage_data.get("prompt_tokens_details")
            if isinstance(usage_data.get("prompt_tokens_details"), dict)
            else {}
        )
        cached = int(details.get("cached_tokens") or 0)
        prompt = int(usage_data.get("prompt_tokens") or 0)
        usage = Usage(
            max(0, prompt - cached),
            int(usage_data.get("completion_tokens") or 0),
            cache_read_tokens=cached,
        )
        if (
            self.is_openrouter and usage_data.get("cost") is not None
        ):  # OpenRouter usage accounting: USD of the request
            try:
                usage.cost_usd = float(usage_data["cost"])
            except (TypeError, ValueError):
                usage.cost_usd = None
        return ChatResponse(
            ChatMessage("assistant", str(message.get("content") or ""), calls),
            usage,
            reason,
            str(data.get("model") or model),
        )
