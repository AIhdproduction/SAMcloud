# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Cost estimation and per-project daily cost limits of the AI assistant.

Prices are USD per million tokens: live from OpenRouter (:class:`ModelInfo` fields) or from the editable table
``prices_usd_per_mtok`` in ``config/ai_assistant.yaml`` (longest model-id prefix wins; optional ``cache_read`` /
``cache_write`` prices, default 0.1x / 1.25x of the input price). Ollama is free and never limited; the Claude subscription
(``claude_code``) is not billed per token and is never limited either (its runs record the API-equivalent cost the CLI
reports).
A limit of 0 means "no limit". A model without a known price is never blocked; its cost is recorded as unknown.
The daily spend of a project is kept in ``<project>/products/assistant/cost_ledger.json``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import threading
from datetime import date
from pathlib import Path

from samcloud.app.i18n import t
from samcloud.assistant.providers.base import ModelInfo, Usage
from samcloud.assistant.settings import AssistantSettings

LOGGER = logging.getLogger(__name__)
LEDGER_RELATIVE = Path("products") / "assistant" / "cost_ledger.json"
CHARS_PER_TOKEN = 4
Price = tuple[
    float, ...
]  # (input, output[, cache_read, cache_write]) USD per million tokens
CACHE_READ_FACTOR = (
    0.1  # cache-read price relative to the input price when the table has none
)
CACHE_WRITE_FACTOR = (
    1.25  # cache-write price relative to the input price when the table has none
)
UNLIMITED_PROVIDERS: tuple[str, ...] = (
    "ollama",
    "claude_code",
)  # never blocked by a cost limit
_LOCK = threading.Lock()


def price_for(
    model_info: ModelInfo | str | None, settings: AssistantSettings
) -> Price | None:
    """``(input, output)`` USD per million tokens: live model price, else the settings table, else ``None``."""
    if isinstance(model_info, ModelInfo):
        if (
            model_info.input_usd_per_mtok is not None
            and model_info.output_usd_per_mtok is not None
        ):
            return float(model_info.input_usd_per_mtok), float(
                model_info.output_usd_per_mtok
            )
        model_id = model_info.id
    else:
        model_id = str(model_info or settings.model or "")
    if settings.provider == "ollama" or (settings.provider == "other" and not settings.is_cloud):
        return 0.0, 0.0
    best: str | None = None
    for prefix in settings.prices_usd_per_mtok:
        if (
            prefix
            and model_id.startswith(prefix)
            # A new version such as 5-50 must never inherit the price of 5-5.
            and (not prefix.startswith("claude-opus-") or re.fullmatch(r"(-[0-9]{8})?", model_id[len(prefix):]))
            and (best is None or len(prefix) > len(best))
        ):
            best = prefix
    if best is None:
        return None
    entry = settings.prices_usd_per_mtok[best]
    price_in, price_out = float(entry["input"]), float(entry["output"])
    if "cache_read" not in entry and "cache_write" not in entry:
        return (
            price_in,
            price_out,
        )  # cache tokens then cost CACHE_READ_FACTOR / CACHE_WRITE_FACTOR x input
    return (
        price_in,
        price_out,
        float(entry.get("cache_read", price_in * CACHE_READ_FACTOR)),
        float(entry.get("cache_write", price_in * CACHE_WRITE_FACTOR)),
    )


def estimate_request_cost(
    prompt_chars: int, max_output_tokens: int, price: Price | None
) -> float | None:
    """Upper estimate of one request in USD (≈ 4 characters per input token, full output budget); ``None`` without price."""
    if price is None:
        return None
    input_tokens = math.ceil(max(0, int(prompt_chars)) / CHARS_PER_TOKEN)
    return (
        input_tokens * price[0] + max(0, int(max_output_tokens)) * price[1]
    ) / 1_000_000


def cost_of(usage: Usage, price: Price | None) -> float | None:
    """Actual cost of a request in USD from its token usage (cache tokens at the cache prices); ``None`` without price.

    A cost the provider reported itself (``usage.cost_usd``, e.g. the Claude CLI) wins over the price table."""
    reported = getattr(usage, "cost_usd", None)
    if reported is not None:
        return float(reported)
    if price is None:
        return None
    cache_read = (
        float(price[2]) if len(price) > 2 else float(price[0]) * CACHE_READ_FACTOR
    )
    cache_write = (
        float(price[3]) if len(price) > 3 else float(price[0]) * CACHE_WRITE_FACTOR
    )
    return (
        usage.input_tokens * price[0]
        + usage.output_tokens * price[1]
        + int(getattr(usage, "cache_read_tokens", 0) or 0) * cache_read
        + int(getattr(usage, "cache_write_tokens", 0) or 0) * cache_write
    ) / 1_000_000


class CostLedger:
    """Daily assistant spend (USD) of one project, keyed by ISO date."""

    def __init__(self, project_dir: Path | str) -> None:
        self.project_dir = Path(project_dir)
        self.path = self.project_dir / LEDGER_RELATIVE

    def _read(self) -> dict[str, float]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        result: dict[str, float] = {}
        for key, value in data.items():
            try:
                result[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        return result

    @staticmethod
    def _today() -> str:
        return date.today().isoformat()

    def spent_today(self) -> float:
        """USD spent today in this project."""
        return self._read().get(self._today(), 0.0)

    def add(self, usd: float) -> float:
        """Add ``usd`` to today's spend (ignored when not positive); returns the new total of today."""
        with _LOCK:
            data = self._read()
            today = self._today()
            if usd and usd > 0:
                data[today] = round(data.get(today, 0.0) + float(usd), 6)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                handle, temporary = tempfile.mkstemp(
                    prefix=".cost_ledger_", suffix=".json", dir=self.path.parent
                )
                try:
                    with os.fdopen(handle, "w", encoding="utf-8") as stream:
                        json.dump(data, stream, indent=2, sort_keys=True)
                    os.replace(temporary, self.path)
                except BaseException:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
                    raise
            return data.get(today, 0.0)


def _money(value: float) -> str:
    return f"{value:.2f}"


def check_limits(
    settings: AssistantSettings,
    estimated_usd: float | None,
    ledger: CostLedger | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> str | None:
    """Translated reason why the next request must not be sent, or ``None`` when it is allowed.

    Call before every provider request with the :func:`estimate_request_cost` result. Ollama and the Claude subscription
    are never limited. A limit of 0 means no limit. Unknown prices cannot predict a crossing, but an exhausted
    daily allowance already rules out another API request.
    """
    provider = provider or settings.provider
    if provider in UNLIMITED_PROVIDERS:
        return None
    request_limit = max(0.0, float(settings.cost_limit_request_usd or 0))
    day_limit = max(0.0, float(settings.cost_limit_project_day_usd or 0))
    if request_limit <= 0 and day_limit <= 0:
        return None
    if estimated_usd is not None and request_limit > 0 and estimated_usd > request_limit:
        return t(
            "assistant.settings.cost.request_limit",
            cost=_money(estimated_usd),
            limit=_money(request_limit),
        )
    if day_limit > 0 and ledger is not None:
        spent = ledger.spent_today()
        if spent >= day_limit or (estimated_usd is not None and spent + estimated_usd > day_limit):
            return t(
                "assistant.settings.cost.day_limit",
                spent=_money(spent),
                cost=_money(estimated_usd) if estimated_usd is not None else "?",
                limit=_money(day_limit),
            )
    return None


def describe_price(price: Price | None) -> str:
    """Short display text of a price (for the UI)."""
    if price is None:
        return t("assistant.settings.cost.price_unknown")
    return t(
        "assistant.settings.cost.price", input=_money(price[0]), output=_money(price[1])
    )


__all__ = [
    "CACHE_READ_FACTOR",
    "CACHE_WRITE_FACTOR",
    "UNLIMITED_PROVIDERS",
    "Price",
    "price_for",
    "estimate_request_cost",
    "cost_of",
    "CostLedger",
    "check_limits",
    "describe_price",
    "LEDGER_RELATIVE",
]
