# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared review defaults and context-dependent visual budgets."""

from __future__ import annotations

import copy
import logging
from dataclasses import asdict, dataclass, fields
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass
class ReviewProfile:
    """The review profile of one provider / model (see the module doc)."""

    provider: str = ""
    images_per_turn: int = 24
    images_per_call: int = 4
    image_long_side: int = 1568
    image_detail: str = ""  # Empty uses the high-detail transport setting on Chat Completions.
    parallel_tool_calls: bool | None = True  # None = not sent
    review_effort: str = "high"
    max_output_tokens: int = 32000  # 0 = keep the settings value
    request_timeout_s: float = 600.0  # 0 = keep the settings value
    caching: bool = True
    compact: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "default": {**ReviewProfile().to_dict(), "models": {"claude-opus-5-6": {"review_effort": "xhigh"},
                                                        "claude-opus-5-5": {"review_effort": "xhigh"}}},
}
_FIELDS = {item.name for item in fields(ReviewProfile)} - {"provider"}
MIN_LONG_SIDE = 256
MAX_LONG_SIDE = 4096


def _merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if key == "models" and isinstance(value, dict):
            models = dict(out.get("models") or {})
            for prefix, entry in value.items():
                if isinstance(entry, dict):
                    models[str(prefix)] = {**dict(models.get(str(prefix)) or {}), **entry}
            out["models"] = models
        else:
            out[key] = value
    return out


def _coerce(name: str, value: Any, default: Any) -> Any:
    try:
        if name == "parallel_tool_calls":
            return None if value is None else bool(value)
        if isinstance(default, bool):
            return bool(value)
        if isinstance(default, int):
            return max(0, int(value))
        if isinstance(default, float):
            return max(0.0, float(value))
        return "" if value is None else str(value).strip().lower()
    except (TypeError, ValueError):
        return default


def profile_for(settings: Any, provider: str | None = None, model: str | None = None) -> ReviewProfile:
    """The review profile of ``provider`` / ``model`` (default: the settings' own): code defaults, then the settings'
    ``review_provider_profiles`` entry, then the longest matching ``models`` prefix.  Never raises."""
    name = str(provider or getattr(settings, "provider", "") or "")
    model_id = str(model if model is not None else getattr(settings, "model", "") or "")
    try:
        configured = dict(getattr(settings, "review_provider_profiles", None) or {})
        shared = configured.get("default")
        data = _merge(DEFAULT_PROFILES["default"], shared if isinstance(shared, dict) else None)
        models = data.pop("models", None) or {}
        best = max((prefix for prefix in models if model_id.startswith(str(prefix))), key=len, default=None)
        if best is None:
            from samcloud.assistant.settings import CLAUDE_MODELS, is_opus

            if is_opus(model_id):
                best = CLAUDE_MODELS[0][0]
        if best is not None and isinstance(models.get(best), dict):
            data.update(models[best])
        profile = ReviewProfile(provider=name)
        defaults = ReviewProfile()
        for key, value in data.items():
            if key in _FIELDS:
                setattr(profile, key, _coerce(key, value, getattr(defaults, key)))
        if profile.image_long_side:
            profile.image_long_side = int(min(MAX_LONG_SIDE, max(MIN_LONG_SIDE, profile.image_long_side)))
        profile.images_per_call = max(0, min(profile.images_per_call, profile.images_per_turn or profile.images_per_call))
        return profile
    except Exception as error:  # noqa: BLE001 - a broken profile falls back to the safe default
        LOGGER.warning("assistant review: provider profile of %s unreadable (%s)", name, type(error).__name__)
        return ReviewProfile(provider=name)


def review_effort(profile: ReviewProfile, settings: Any, info: Any) -> str:
    """The effort of the review turns: the user's own choice, else the profile's when the model offers that level."""
    chosen = str(getattr(settings, "effort", "") or "").strip().lower()
    if chosen:
        return chosen
    wanted = str(profile.review_effort or "").strip().lower()
    levels = tuple(getattr(info, "effort_levels", None) or ())
    if "on" in levels and wanted in ("high", "xhigh", "max"):
        return "on"
    return wanted if wanted and wanted in levels else ""


def apply_to_turn_settings(turn: Any, profile: ReviewProfile, settings: Any, info: Any) -> dict[str, Any]:
    """Write the profile into the (copied) settings of the review turns: effort, answer tokens, request timeout and the
    image budget the visual tools read (``review_images_per_turn`` / ``review_images_per_call`` /
    ``review_image_long_side`` / ``review_compact``).  Returns what was applied (for the log / report)."""
    applied: dict[str, Any] = {"provider": profile.provider}
    effort = review_effort(profile, settings, info)
    if effort:
        turn.effort = effort
        applied["effort"] = effort
    if profile.max_output_tokens:
        turn.max_output_tokens = int(profile.max_output_tokens)
        applied["max_output_tokens"] = turn.max_output_tokens
    if profile.request_timeout_s and profile.request_timeout_s > float(getattr(turn, "request_timeout_s", 0) or 0):
        turn.request_timeout_s = float(profile.request_timeout_s)
        applied["request_timeout_s"] = turn.request_timeout_s
    turn.review_images_per_turn = int(profile.images_per_turn)
    turn.review_images_per_call = int(profile.images_per_call)
    turn.review_image_long_side = int(profile.image_long_side)
    turn.review_compact = bool(profile.compact)
    applied.update(images_per_turn=profile.images_per_turn, images_per_call=profile.images_per_call,
                   image_long_side=profile.image_long_side, compact=profile.compact, caching=profile.caching)
    return applied


def apply_to_provider(provider: Any, profile: ReviewProfile) -> dict[str, Any]:
    """Provider-side switches of the profile: OpenAI-compatible adapters get ``image_detail`` and
    ``parallel_tool_calls`` (sent with every request that has images / tools).  Other adapters are left alone."""
    applied: dict[str, Any] = {}
    inner = getattr(provider, "_inner", provider)
    if hasattr(inner, "is_openrouter"):
        # Chat Completions uses detail=high to preserve the shared image resolution.
        inner.image_detail = profile.image_detail or "high"
        applied["image_detail"] = inner.image_detail
        if profile.parallel_tool_calls is not None:
            inner.parallel_tool_calls = bool(profile.parallel_tool_calls)
            applied["parallel_tool_calls"] = bool(profile.parallel_tool_calls)
    return applied


# ------------------------------------------------------------------------------------------------- image budget
def images_left(ctx: Any) -> tuple[int, int]:
    """(images this call may still return, long side) for a tool call of the turn in ``ctx`` (0 = text only)."""
    if not bool(getattr(ctx, "images_allowed", False)):
        return 0, 0
    settings = getattr(ctx, "settings", None)
    per_turn = int(getattr(settings, "review_images_per_turn", 0) or 0) or 24
    per_call = int(getattr(settings, "review_images_per_call", 0) or 0) or 4
    long_side = int(getattr(settings, "review_image_long_side", 0) or 0) or 1568
    stats = getattr(ctx, "stats", None)
    used = int(stats.get("images", 0) or 0) if isinstance(stats, dict) else 0
    return max(0, min(per_call, per_turn - used)), long_side


def compact_mode(ctx: Any) -> bool:
    return bool(getattr(getattr(ctx, "settings", None), "review_compact", False))


def fit_png(image_rgb: Any, long_side: int) -> bytes | None:
    """PNG bytes of an RGB array with its long side at most ``long_side`` (never enlarged); None on failure."""
    try:
        import cv2
        import numpy as np

        array = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8))
        height, width = array.shape[:2]
        scale = float(long_side) / float(max(height, width)) if long_side else 1.0
        if scale < 1.0:
            array = cv2.resize(array, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                               interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".png", cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
        return bytes(data.tobytes()) if ok else None
    except Exception as error:  # noqa: BLE001 - no picture, the text stays
        LOGGER.info("assistant review: image not encoded (%s)", type(error).__name__)
        return None


__all__ = ["DEFAULT_PROFILES", "ReviewProfile", "apply_to_provider", "apply_to_turn_settings", "compact_mode", "fit_png",
           "images_left", "profile_for", "review_effort"]
