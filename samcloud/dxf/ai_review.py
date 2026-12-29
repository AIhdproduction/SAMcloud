# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic AI review during the DXF/IFC generation (indoor "Compute everything", drone chain, automatic stage).

The review itself lives in :mod:`samcloud.assistant.review` (``run_review``); this module is the pipeline side:

* :func:`run_review_step` decides whether the review runs (user AI settings, a per-run override ``--ai-review 0|1`` or
  the environment variable ``SAMCLOUD_AI_REVIEW``), runs it under a watchdog (``review_timeout_s`` + a grace period, so
  a run never hangs) and never raises for AI problems: a missing assistant module, a provider error or a timeout only
  give a ``failed`` / ``skipped`` report and the DXF/IFC is exported exactly as without AI.
* :func:`format_summary_line` writes the one-line token summary printed at the end of a run
  ("KI-Prüfung (Claude (Abo), claude-sonnet-5-5): 3 Runden, 5 Änderungen übernommen, 1 verworfen · 84 312 Tokens ...").
* :func:`latest_reviews` reads ``reports/ai_review_<scope>.json`` (written by ``run_review``) for the DXF page.
* :func:`review_is_current` / :func:`stamp_review` let an up-to-date indoor plan skip a second review of the same plan.
* :func:`refresh_exports`: after a review that left edits applied, the DXF and the IFC are exported again (and the
  score measured on the fresh files), so no check reports an export older than the edited model (setting
  ``review_reexport``, default on).  Indoor: the level's DXF + IFC in-process like the DXF job.  Outdoor / drone:
  the existing cad-only path of the drone chain (``run_environment(steps="scene,export", cad_only=True)``: scene
  rebuilt with the edits, then IFC + DXF + publish).  Inside the drone chain itself (the review step
  ``_step_ai_review``) nothing is exported here: the chain rebuilds the scene right after the review and its export
  step follows, so an export from inside the review would write the scene from before the edits.

Nothing of ``samcloud.assistant`` is imported at module level.
"""

from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

STEP_NAME = "AI review"
"""English name of the indoor workflow step (translated for display via ``dxf.stage.step_names.ai_review``)."""
ENV_OVERRIDE = "SAMCLOUD_AI_REVIEW"
"""``0`` / ``1`` switches the review off / on for every run that has no explicit ``--ai-review`` flag."""
ENV_STEP_OVERRIDE = "SAMCLOUD_AI_REVIEW_STEP"
"""Like ``SAMCLOUD_AI_REVIEW`` but only for the pipeline step (wins over it); the test suite sets it to ``0``."""
ENV_TEST_ALLOW_UNLOAD = "SAMCLOUD_TEST_ALLOW_OLLAMA_UNLOAD"
"""Inside pytest, :func:`unload_ollama` does nothing unless this is ``1`` (tests that fake the Ollama server)."""
ENV_PROVIDER = "SAMCLOUD_AI_PROVIDER"
ENV_MODEL = "SAMCLOUD_AI_MODEL"
GRACE_SECONDS = 90.0
"""Extra seconds the watchdog waits beyond a set ``review_timeout_s`` before it abandons the review."""
STALL_SECONDS = 1800.0
"""Hang guard: the review is abandoned when it shows no sign of life (progress / log line) for this long. There is no
total time limit unless the user sets ``review_timeout_s`` > 0: the review runs until every object is checked."""
STAMP_NAME = "ai_review_stamp.json"
SUMMARY_MARKER = "[AI review]"
UNAVAILABLE_TEXT = "KI-Prüfung nicht verfügbar"

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]


class _Abandoned(RuntimeError):
    """Raised inside the review thread (through its progress callback) after the watchdog gave up on it."""


# --------------------------------------------------------------------------- override parsing


def parse_flag(value: Any) -> bool | None:
    """``"1"``/``"on"``/True -> True, ``"0"``/``"off"``/False -> False, anything else (None, "") -> None."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None


def effective_override(ai_review: bool | None) -> bool | None:
    """The explicit per-run choice, else the ``SAMCLOUD_AI_REVIEW`` environment variable, else None (= settings)."""
    if ai_review is not None:
        return bool(ai_review)
    step = parse_flag(os.environ.get(ENV_STEP_OVERRIDE))
    if step is not None:
        return step
    return parse_flag(os.environ.get(ENV_OVERRIDE))


# --------------------------------------------------------------------------- settings


def _with(settings: Any, **values: Any) -> Any:
    """``dataclasses.replace`` with only the fields the settings class knows (older assistant versions lack some)."""
    try:
        known = {item.name for item in fields(settings)}
    except TypeError:
        return settings
    accepted = {
        name: value
        for name, value in values.items()
        if name in known and value is not None
    }
    return replace(settings, **accepted) if accepted else settings


def project_override(project_dir: Path | str | None) -> dict[str, Any]:
    """The optional per-project AI choice ``settings.workflow.ai_review: {enabled, provider, model, effort,
    chat_photos, apply_mode, co_decide}`` of ``project.samcloud.yml`` (``{}`` without one). Never contains secrets; credentials
    always come from the user's AI credentials file."""
    if project_dir is None:
        return {}
    try:
        from samcloud.core.configuration import load_yaml
        from samcloud.core.project_manager import PROJECT_FILENAME

        from samcloud.tools.class_audit.common import photo_project

        project = load_yaml(photo_project(project_dir) / PROJECT_FILENAME)
    except Exception:  # noqa: BLE001 - no or unreadable project file: the global settings decide
        return {}
    settings = project.get("settings") if isinstance(project, dict) else None
    workflow = settings.get("workflow") if isinstance(settings, dict) else None
    entry = workflow.get("ai_review") if isinstance(workflow, dict) else None
    if isinstance(entry, bool):
        return {"enabled": entry}
    if not isinstance(entry, dict):
        return {}
    result: dict[str, Any] = {}
    enabled = parse_flag(entry.get("enabled"))
    if enabled is not None:
        result["enabled"] = enabled
    if str(entry.get("provider") or "").strip():
        result["provider"] = str(entry["provider"]).strip()
    if entry.get("model") is not None:
        result["model"] = str(entry.get("model") or "").strip()
    try:
        from samcloud.assistant.settings import normalize_apply_mode, normalize_effort
    except Exception:  # noqa: BLE001 - assistant package unavailable: only the classic keys
        normalize_apply_mode = normalize_effort = None  # type: ignore[assignment]
    if normalize_effort is not None and entry.get("effort") is not None:
        result["effort"] = normalize_effort(entry["effort"])
    chat_photos = parse_flag(entry.get("chat_photos"))
    if chat_photos is not None:
        result["chat_photos"] = chat_photos
    co_decide = parse_flag(entry.get("co_decide"))
    if co_decide is not None:
        result["co_decide"] = co_decide
    if normalize_apply_mode is not None:
        apply_mode = normalize_apply_mode(entry.get("apply_mode"))
        if apply_mode:
            result["apply_mode"] = apply_mode
    return result


def resolve_settings(
    *,
    ai_review: bool | None = None,
    provider: str | None = None,
    model: str | None = None,
    project_dir: Path | str | None = None,
) -> Any:
    """The user's AI settings with the per-run overrides applied (``None`` when the assistant package is missing).

    Priority for provider / model: the arguments (CLI ``--ai-provider`` / ``--ai-model``), then ``SAMCLOUD_AI_PROVIDER`` /
    ``SAMCLOUD_AI_MODEL``, then the project's ``settings.workflow.ai_review`` (``project_dir``), then the global user
    settings. The project's ``effort`` / ``chat_photos`` / ``apply_mode`` apply regardless of a CLI / env provider or
    model override. Nothing is written. ``ai_review=True`` switches the assistant and the review on for this run.
    """
    try:
        from samcloud.assistant.settings import load_settings
    except Exception:  # noqa: BLE001 - assistant package unavailable
        return None
    settings = load_settings()
    project = project_override(project_dir)
    provider = (provider or os.environ.get(ENV_PROVIDER) or "").strip() or None
    model = model if model is not None else os.environ.get(ENV_MODEL)
    chosen = provider is not None  # --ai-provider / SAMCLOUD_AI_PROVIDER: a deliberate choice, also of a cloud service
    if provider is None and model is None and project.get("provider"):
        provider, model = project["provider"], project.get("model")
    elif model is None and provider is None and "model" in project:
        model = project["model"]
    model = None if model is None else str(model).strip()
    if provider is not None:
        settings = _with(
            settings, provider=provider, model=model if model is not None else "",
            privacy_ack_cloud=True if chosen else None,
        )
    elif model is not None:
        settings = _with(settings, model=model)
    settings = _with(
        settings,
        effort=project.get("effort"),
        chat_photos=project.get("chat_photos"),
        apply_mode=project.get("apply_mode"),
    )
    if ai_review:
        settings = _with(settings, enabled=True, auto_review=True)
    return settings


def pin_run_model(project_dir: Path | str, ai_review: bool | None, provider: str | None,
                  model: str | None) -> tuple[str | None, str | None]:
    """Pass one concrete Claude ID to all workers, storeys and passes of an active run."""
    from samcloud.assistant.settings import AUTO_OPUS, automatic_opus, effective_model

    if model and model != AUTO_OPUS:
        return provider, model
    override = run_override(ai_review, project_dir)
    if override is False:
        return provider, model
    settings = resolve_settings(ai_review=override, provider=provider, model=model, project_dir=project_dir)
    if (settings and automatic_opus(settings.provider, settings.model)
            and check_active(override, settings)[0]):
        return settings.provider, effective_model(settings, network=True)
    return provider, model


def review_timeout(settings: Any) -> float | None:
    """The optional total limit of the review in seconds; None = unlimited (``review_timeout_s`` 0, missing or junk)."""
    try:
        value = float(getattr(settings, "review_timeout_s", 0) or 0)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def run_override(ai_review: bool | None, project_dir: Path | str | None) -> bool | None:
    """On / off for this run: the argument or environment (:func:`effective_override`), else the project's
    ``settings.workflow.ai_review.enabled``, else None (= the user's AI settings)."""
    override = effective_override(ai_review)
    if override is None:
        override = project_override(project_dir).get("enabled")
    return override


def setup_hint(settings: Any, creds: dict[str, Any] | None = None) -> str | None:
    """What the user must install / set up for the chosen provider (``samcloud.assistant.review.setup_hint``), e.g.
    "Modell fehlt: `ollama pull qwen3.5:27b`"; None when nothing is missing or the check is unavailable. Never raises."""
    if settings is None:
        return None
    try:
        from samcloud.assistant import review as review_module

        consent = getattr(review_module, "consent_hint", lambda _settings: "")(settings)
        if consent:
            return consent
        function = getattr(review_module, "setup_hint", None)
        if not callable(function):
            return None
        if creds is None:
            from samcloud.assistant.credentials import load_ai_credentials

            creds = load_ai_credentials()
        hint = function(settings, creds)
    except Exception:  # noqa: BLE001
        return None
    text = str(hint or "").strip()
    return text or None


def announce(project_dir: Path | str | None, logger: Callable[[str], None] = print, *, ai_review: bool | None = None,
             provider: str | None = None, model: str | None = None) -> str:
    """At the start of a long run: say now when the AI review of this project will not run (login missing or expired,
    server down, key missing).  The run goes on without it, never with another provider.  Returns the reason ("" = ready
    or switched off on purpose); never raises."""
    try:
        override = run_override(ai_review, project_dir)
        settings = resolve_settings(ai_review=override, provider=provider, model=model, project_dir=project_dir)
        if override is False or settings is None or not (override or (settings.enabled and settings.auto_review)):
            return ""
        reason = setup_hint(settings)
        if not reason and settings.provider == "claude_code":
            from samcloud.assistant.credentials import load_ai_credentials
            from samcloud.assistant.providers.claude_code import login_problem

            reason = login_problem(settings, load_ai_credentials(), probe=True, warn=logger)
        if reason:
            logger(f"WARNING: AI review not available: {reason} The run goes on without the AI review.")
        return reason or ""
    except Exception as error:  # noqa: BLE001 - a notice never stops a run
        LOGGER.info("AI review notice failed (%s)", type(error).__name__)
        return ""


def check_active(
    ai_review: bool | None = None, settings: Any = None
) -> tuple[bool, str]:
    """(True, "") when the review runs for this run; else (False, reason). Never raises."""
    override = effective_override(ai_review)
    if override is False:
        return False, "switched off for this run (--ai-review 0)"
    try:
        from samcloud.assistant import review as review_module

        review_settings_active = review_module.review_settings_active
        consent_hint = getattr(review_module, "consent_hint", lambda _settings: "")
    except Exception:  # noqa: BLE001 - worker module missing or broken
        return False, UNAVAILABLE_TEXT
    try:
        consent = consent_hint(settings)
        if consent and settings.enabled and settings.auto_review:
            return False, consent
        return (
            review_settings_active(settings)
            if settings is not None
            else review_settings_active()
        )
    except Exception as error:  # noqa: BLE001
        return False, f"{UNAVAILABLE_TEXT}: {type(error).__name__}: {error}"


# --------------------------------------------------------------------------- reports


def empty_report(
    status: str, reason: str, *, scope: str, settings: Any = None, seconds: float = 0.0
) -> dict[str, Any]:
    """A report dict with the ``ReviewReport`` fields for a review that did not run (or could not report)."""
    return {
        "status": status,
        "reason": reason,
        "stop_reason": "",
        "stop_error_kind": "",
        "provider": str(getattr(settings, "provider", "") or ""),
        "model": str(getattr(settings, "model", "") or ""),
        "scope": str(scope),
        "turns": 0,
        "applied_edits": 0,
        "rejected_edits": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cost_usd": None,
        "seconds": round(float(seconds), 3),
        "limit_wait_seconds": 0.0,
        "summary": "",
        "elements_total": 0,
        "elements_checked": 0,
        "elements_unchecked": 0,
        "geometry_fixed": 0,
        "type_changed": 0,
        "deleted": 0,
        "added": 0,
        "photos_used": 0,
    }


def _as_dict(report: Any, scope: str, settings: Any) -> dict[str, Any]:
    if isinstance(report, dict):
        data = dict(report)
    elif hasattr(report, "to_dict"):
        data = dict(report.to_dict())
    else:
        data = dict(getattr(report, "__dict__", {}) or {})
    base = empty_report(
        str(data.get("status") or "failed"),
        str(data.get("reason") or ""),
        scope=scope,
        settings=settings,
    )
    base.update(
        {
            key: value
            for key, value in data.items()
            if value is not None or key == "cost_usd"
        }
    )
    return base


def review_report_path(project_dir: Path | str, scope: str) -> Path:
    return Path(project_dir) / "reports" / f"ai_review_{scope}.json"


def _read_runs(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(data, dict):
        data = data.get("runs", [data])
    return (
        [item for item in data if isinstance(item, dict)]
        if isinstance(data, list)
        else []
    )


def can_continue(report: dict[str, Any] | None) -> bool:
    """True when a review left elements open: a used-up limit, an expired login, the time limit."""
    report = report or {}
    return bool(report.get("open_elements")) or (
        report.get("status") in ("failed", "incomplete") and report.get("stop_error_kind") in ("auth", "rate_limited"))


def latest_review(project_dir: Path | str, scope: str) -> dict[str, Any] | None:
    """Newest entry of ``reports/ai_review_<scope>.json``; None without one."""
    runs = _read_runs(review_report_path(project_dir, scope))
    return runs[-1] if runs else None


def latest_reviews(project_dir: Path | str) -> dict[str, dict[str, Any]]:
    """``{scope: newest report}`` of every ``reports/ai_review_*.json`` of the project (sorted by scope)."""
    reports = Path(project_dir) / "reports"
    result: dict[str, dict[str, Any]] = {}
    if not reports.is_dir():
        return result
    for path in sorted(reports.glob("ai_review_*.json")):
        scope = path.stem[len("ai_review_") :]
        if not scope or scope == "stamp":
            continue
        runs = _read_runs(path)
        if runs:
            result[scope] = runs[-1]
    return result


# --------------------------------------------------------------------------- summary line


def _group(number: int, language: str) -> str:
    text = f"{int(number):,}"
    return text.replace(",", " ") if language == "de" else text


def _language() -> str:
    try:
        from samcloud.app.i18n import current_language

        return "de" if str(current_language()).startswith("de") else "en"
    except Exception:  # noqa: BLE001
        return "en"


def _t(key: str, fallback: str, **params: Any) -> str:
    try:
        from samcloud.app.i18n import has_translation, t

        if has_translation(key):
            return str(t(key, **params))
    except Exception:  # noqa: BLE001 - no i18n (minimal environments): English fallback
        pass
    try:
        return fallback.format(**params)
    except (KeyError, IndexError, ValueError):
        return fallback


def provider_label(provider: str) -> str:
    """Display name of a provider id ("Claude (Abo)" for ``claude_code``)."""
    if provider == "other":
        return _t("assistant.settings.provider.other", "Other")
    fallbacks = {
        "ollama": "Ollama",
        "claude_code": "Claude (Abo)",
        "anthropic": "Claude (API-Key)",
        "openai": "OpenAI",
        "openrouter": "OpenRouter",
    }
    name = str(provider or "")
    return _t(f"ai_review.provider.{name}", fallbacks.get(name, name or "?"))


def token_totals(report: dict[str, Any]) -> tuple[int, int, int, int]:
    """(total, input, output, cache) tokens of a report.

    ``input_tokens`` of the providers counts only the uncached part of the prompt (Claude reports cache reads / writes
    separately), so the context a run really used is total = input + output + cache read + cache write."""

    def number(key: str) -> int:
        try:
            return max(0, int(report.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    inp, out = number("input_tokens"), number("output_tokens")
    cache = number("cache_read_tokens") + number("cache_write_tokens")
    return inp + out + cache, inp, out, cache


def format_tokens(report: dict[str, Any], language: str | None = None) -> str:
    """ "84 312 Tokens (in 79 040 / out 5 272, Cache 61 000)"; cache part only when known."""
    language = language or _language()
    total, inp, out, cache = token_totals(report)
    cache_text = (
        _t("ai_review.line.cache", ", Cache {count}", count=_group(cache, language))
        if cache
        else ""
    )
    return _t(
        "ai_review.line.tokens",
        "{total} tokens (in {inp} / out {out}{cache})",
        total=_group(total, language),
        inp=_group(inp, language),
        out=_group(out, language),
        cache=cache_text,
    )


def format_cost(report: dict[str, Any]) -> str:
    """ "≈ $0.31", "lokal" for Ollama, "Kosten unbekannt" otherwise without a price."""
    cost = report.get("cost_usd")
    if report.get("cost_kind") == "local" or str(report.get("provider") or "") == "ollama":
        return _t("ai_review.line.local", "local")
    if isinstance(cost, (int, float)):
        text = f"≈ ${float(cost):.2f}"
        if (
            str(report.get("cost_kind") or "") == "subscription_equivalent"
        ):  # the subscription is not billed per token
            text += _t(
                "ai_review.line.subscription_equivalent", " (subscription equivalent)"
            )
        return text
    return _t("ai_review.line.cost_unknown", "cost unknown")


def _count(report: dict[str, Any], key: str) -> int:
    try:
        return max(0, int(report.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def format_objects(report: dict[str, Any]) -> str:
    """ "40 Objekte geprüft, 3 Geometrie korrigiert, 2 Typ geändert, 1 gelöscht, 0 ergänzt, 12 Fotos"; "" before the
    systematic per-object pass reported anything (older reports)."""
    if not any(
        _count(report, key)
        for key in (
            "elements_total",
            "elements_checked",
            "geometry_fixed",
            "type_changed",
            "deleted",
            "added",
            "photos_used",
        )
    ):
        return ""
    text = _t(
        "ai_review.line.objects",
        "{checked} objects checked, {geometry} geometry fixed, {types} type changed, {deleted} deleted, {added} added, {photos} photos",
        checked=_count(report, "elements_checked"),
        geometry=_count(report, "geometry_fixed"),
        types=_count(report, "type_changed"),
        deleted=_count(report, "deleted"),
        added=_count(report, "added"),
        photos=_count(report, "photos_used"),
    )
    unchecked = _count(report, "elements_unchecked")
    if unchecked:
        text += _t(
            "ai_review.line.unchecked", " ({count} not checked)", count=unchecked
        )
    return text


def suggestions(report: dict[str, Any] | None) -> list[str]:
    """The review's suggestions it could not carry out itself (``suggestions`` of the report) as display texts."""
    items = (report or {}).get("suggestions")
    if not isinstance(items, list):
        return []
    texts: list[str] = []
    for item in items:
        if isinstance(item, dict):
            where = str(
                item.get("element_id")
                or item.get("id")
                or item.get("element")
                or item.get("location")
                or ""
            ).strip()
            what = str(
                item.get("text")
                or item.get("suggestion")
                or item.get("what")
                or item.get("action")
                or ""
            ).strip()
            if not what:
                what = ", ".join(
                    f"{key}={value}"
                    for key, value in item.items()
                    if key not in ("element_id", "id", "element", "location")
                )
            text = f"{where}: {what}" if where and what else (what or where)
        else:
            text = str(item or "").strip()
        if text:
            texts.append(text)
    return texts


def changed_elements(report: dict[str, Any] | None) -> list[dict[str, str]]:
    """``[{"id", "before", "after", "reason"}]`` of the elements the review changed (per-element list of the report)."""
    if not report:
        return []
    rows: list[dict[str, str]] = []
    for key in ("elements", "element_results", "changes", "changed_elements"):
        items = report.get(key)
        if isinstance(items, list):
            break
    else:
        return rows

    def text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, dict):
            return ", ".join(f"{k}={v}" for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return ", ".join(str(item) for item in value)
        return str(value)

    unchanged = {
        "",
        "ok",
        "unchanged",
        "checked",
        "kept",
        "none",
        "unchecked",
        "skipped",
        "doubtful",
    }
    for item in items:
        if not isinstance(item, dict):
            continue
        action = str(
            item.get("action") or item.get("status") or item.get("result") or ""
        ).lower()
        before, after = item.get("before"), item.get("after")
        if action in unchanged and before == after:
            continue
        if not action and before == after:
            continue
        before_text = text(
            before if before is not None else item.get("type_before") or item.get("old")
        )
        after_text = text(
            after if after is not None else item.get("type_after") or item.get("new")
        )
        if action and (after_text == before_text or not after_text):
            label = _t(f"ai_review.action.{action}", action.replace("_", " "))
            after_text = f"{after_text} ({label})" if after_text else label
        rows.append(
            {
                "id": text(
                    item.get("id")
                    or item.get("element_id")
                    or item.get("element")
                    or "?"
                ),
                "before": before_text,
                "after": after_text,
                "reason": text(item.get("reason") or item.get("note") or ""),
                "action": action,
            }
        )
    return rows


def format_duration(seconds: float) -> str:
    """ "2 h 16 min", "4 min 22 s", "42 s"."""
    total = max(0, int(round(float(seconds or 0))))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min"
    if minutes:
        return f"{minutes} min {secs} s"
    return f"{secs} s"


def time_limit(report: dict[str, Any]) -> float | None:
    """The total limit the review computed (objects × time per object + final turn, or the user's override); None
    when unlimited or unknown."""
    for key in ("time_limit_s", "limit_s", "timeout_s", "review_limit_s"):
        try:
            value = float(report.get(key) or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def format_time(report: dict[str, Any]) -> str:
    """ "4 min 22 s (max. 2 h 16 min für 126 Objekte)": the actual time and, when known, the computed limit."""
    try:
        actual = float(report.get("seconds") or 0.0)
    except (TypeError, ValueError):
        actual = 0.0
    text = format_duration(actual)
    limit = time_limit(report)
    if limit is not None:
        text += _t(
            "ai_review.line.limit",
            " (max. {limit} for {objects} objects)",
            limit=format_duration(limit),
            objects=_count(report, "elements_total"),
        )
    if waited := _count(report, "limit_wait_seconds"):
        text += _t("ai_review.line.limit_wait", " + {time} waiting for the usage limit", time=format_duration(waited))
    return text


def cloud_unreadable(report: dict[str, Any]) -> bool:
    """The review or the auto stage before it could not read the point cloud, so removals were refused."""
    return bool(report.get("cloud_unreadable") or (report.get("auto_stage") or {}).get("cloud_unreadable"))


def format_summary_line(
    report: dict[str, Any] | None, language: str | None = None
) -> str:
    """The one-line summary of a review for logs, run_summary.txt and the DXF page."""
    if not report:
        return ""
    language = language or _language()
    status = str(report.get("status") or "")
    provider = provider_label(str(report.get("provider") or ""))
    model = str(report.get("model") or "") or "?"
    reason = str(report.get("reason") or "")
    cloud = _t("ai_review.line.no_cloud", "Point cloud not readable: the AI removed nothing that it could not check"
               ) if cloud_unreadable(report) else ""
    if status == "skipped":
        return _t(
            "ai_review.line.skipped",
            "AI review skipped: {reason}",
            reason=reason or "-",
        ) + (f" · {cloud}" if cloud else "")
    objects = format_objects(report)  # the duration comes from format_time(report)
    count = len(suggestions(report))
    proposals = (
        _t("ai_review.line.suggestions", "{count} suggestions", count=count)
        if count
        else ""
    )
    tail = " · ".join(
        [
            part
            for part in (
                objects,
                proposals,
                format_tokens(report, language),
                format_cost(report),
                format_time(report),
                _t("ai_review.line.focus", "Focus: {focus}", focus=report["focus"]) if report.get("focus") else "",
                cloud,
            )
            if part
        ]
    )
    if status == "failed":
        return _t(
            "ai_review.line.failed",
            "AI review ({provider}, {model}) failed: {reason} – DXF/IFC without AI changes · {tail}",
            provider=provider,
            model=model,
            reason=reason or "-",
            tail=tail,
        )
    if status == "incomplete":
        return _t(
            "ai_review.line.incomplete",
            "AI review ({provider}, {model}) incomplete: {reason} - applied changes were kept - {tail}",
            provider=provider,
            model=model,
            reason=reason or "-",
            tail=tail,
        )
    counts = _t(
        "ai_review.line.counts",
        "{turns} turns, {applied} changes applied, {rejected} rejected",
        turns=int(report.get("turns") or 0),
        applied=int(report.get("applied_edits") or 0),
        rejected=int(report.get("rejected_edits") or 0),
    )
    return _t(
        "ai_review.line.ok",
        "AI review ({provider}, {model}): {counts} · {tail}",
        provider=provider,
        model=model,
        counts=counts,
        tail=tail,
    )


# --------------------------------------------------------------------------- freshness stamp (indoor)


def _stamp_path(project_dir: Path | str) -> Path:
    return Path(project_dir) / "reports" / STAMP_NAME


def _plan_sha(project_dir: Path | str, scope: str) -> str | None:
    path = (
        Path(project_dir)
        / "products"
        / "dxf"
        / str(scope)
        / "ortho"
        / "plan_model.json"
    )
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def stamp_review(project_dir: Path | str, scope: str, report: dict[str, Any]) -> None:
    """Remember the plan the review left behind (plan hash + provider/model), best effort."""
    target = _stamp_path(project_dir)
    try:
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            data = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            data = {}
        data[str(scope)] = {
            "plan_sha256": _plan_sha(project_dir, scope),
            "provider": report.get("provider"),
            "model": report.get("model"),
            "status": report.get("status"),
            "time": datetime.now(timezone.utc).isoformat(),
        }
        _write_stamps(target, data)
    except OSError as error:
        LOGGER.warning("cannot write %s: %s", target, error)


def _write_stamps(target: Path, data: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(temporary, target)


def keep_review_stamp(project_dir: Path | str, scope: str, before_sha256: str | None) -> None:
    """The plan file was rewritten without a new content (``before_sha256`` = its hash until then): a review of exactly
    that plan still counts, so it does not run again.  Best effort."""
    target = _stamp_path(project_dir)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        entry = data.get(str(scope)) if isinstance(data, dict) else None
        if before_sha256 and isinstance(entry, dict) and entry.get("plan_sha256") == before_sha256:
            entry["plan_sha256"] = _plan_sha(project_dir, scope)
            _write_stamps(target, data)
    except FileNotFoundError:
        return  # never reviewed
    except (OSError, ValueError) as error:
        LOGGER.warning("cannot update %s: %s", target, error)


def review_is_current(
    project_dir: Path | str, scope: str, settings: Any = None
) -> bool:
    """True when the plan is still exactly the one a finished review of the same provider/model left behind."""
    try:
        data = json.loads(_stamp_path(project_dir).read_text(encoding="utf-8"))
        entry = data.get(str(scope)) if isinstance(data, dict) else None
    except (OSError, ValueError):
        return False
    if not isinstance(entry, dict) or entry.get("status") not in ("ok", "no_changes"):
        return False
    current = _plan_sha(project_dir, scope)
    if current is None or entry.get("plan_sha256") != current:
        return False
    if settings is not None:
        if str(entry.get("provider") or "") != str(
            getattr(settings, "provider", "") or ""
        ):
            return False
        wanted = str(getattr(settings, "model", "") or "")
        if wanted and str(entry.get("model") or "") != wanted:
            return False
    return True


# --------------------------------------------------------------------------- the step


def safe_logger(logger: Logger | None) -> Logger:
    """A logger that never raises (a console in a legacy code page cannot print "\u2248": the text is written with
    replacement characters instead)."""
    target = logger or (lambda text: LOGGER.info(text))

    def log(text: str) -> None:
        try:
            target(text)
        except UnicodeEncodeError:
            try:
                target(str(text).encode("ascii", "replace").decode("ascii"))
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001 - logging never breaks the run
            pass

    return log


def _limit_text(settings: Any) -> str:
    """How the review limits itself when no explicit override is set (for the start log line)."""
    try:
        from samcloud.assistant.review import FINAL_TURN_S, seconds_per_object
    except (
        ImportError
    ):  # review worker module unavailable / stubbed: describe the rule without numbers
        return "time limit = objects x per-object seconds (provider default if 0) + final turn"

    explicit = float(getattr(settings, "review_seconds_per_object", 0) or 0) > 0
    per_object = seconds_per_object(settings)
    final = float(getattr(settings, "review_final_turn_s", FINAL_TURN_S) or 0)
    final = FINAL_TURN_S if final <= 0 else final
    default_note = "" if explicit else " (provider default)"
    return f"time limit = objects x {per_object:g} s{default_note} + final turn {final:g} s"


AUTO_TOOL_SOURCE = "auto_tool"  # edits of the auto stage (samcloud.assistant.auto_stage), undone like review edits


def run_auto_tools(project_dir: Path | str, scope: str, kind: str, settings: Any, log: Any = None
                   ) -> dict[str, Any] | None:
    """The auto stage of :mod:`samcloud.assistant.auto_stage` (proven scripts, no LLM) before the AI review;
    None when it is off or failed to import; never raises."""
    if not bool(getattr(settings, "review_auto_tools", True)):
        return None
    try:
        from samcloud.assistant.auto_stage import run_auto_stage

        return run_auto_stage(Path(project_dir), str(scope), str(kind), settings, logger=log)
    except Exception as error:  # noqa: BLE001 - the review step goes on without the auto stage
        LOGGER.warning("AI review: auto stage unavailable (%s)", type(error).__name__)
        return None


def undo_review_edits(
    project_dir: Path | str, scope: str, kind: str, *, logger: Logger | None = None
) -> dict[str, Any]:
    """Undo every earlier edit of the automatic review of ``scope`` through the History (fresh review).

    Only records from the automatic review, script tournament or auto stage that are still active or stale are undone, newest first; chat / user edits (no ``source``) are never touched. ``undo`` only marks a record
    "undone" and rebuilds the plan / scene model from the base snapshot plus the remaining edits, so every undo can be
    reverted in the UI and no file is deleted. Returns ``{"undone": n, "failed": n, "kept_user_edits": n}``; never
    raises."""
    log = safe_logger(logger)
    result = {"undone": 0, "failed": 0, "kept_user_edits": 0}
    try:
        from samcloud.assistant.history import History, HistoryError
        from samcloud.assistant.review import REPORT_SOURCE, _domain

        project = Path(project_dir)
        domain = _domain(project, str(scope), str(kind))
        backend = domain.history_backend() if domain is not None else None
        history = History.load(project, str(scope), backend)
        if not history.exists():
            return result
        from samcloud.assistant.scripts.tournament import SOURCE as tournament_source

        automatic = (REPORT_SOURCE, AUTO_TOOL_SOURCE, tournament_source)
        records = history.edits()
        targets = [
            str(record.get("id"))
            for record in records
            if record.get("source") in automatic
            and record.get("status") in ("active", "stale")
        ]
        result["kept_user_edits"] = sum(
            1
            for record in records
            if record.get("source") not in automatic
            and record.get("status") in ("active", "stale")
        )
        for edit_id in reversed(targets):
            try:
                History.load(project, str(scope), backend).undo(edit_id)
                result["undone"] += 1
            except HistoryError as error:
                result["failed"] += 1
                log(
                    f"fresh review: edit {edit_id} could not be undone ({getattr(error, 'key', '') or error})"
                )
    except Exception as error:  # noqa: BLE001 - a fresh review that cannot undo still reviews the current plan
        result["error"] = f"{type(error).__name__}: {error}"
        log(
            f"fresh review: earlier review edits could not be undone ({type(error).__name__}: {error})"
        )
    return result


def prepare_gpu(settings: Any, logger: Logger | None = None) -> dict[str, Any] | None:
    """Before a local review: hand back the GPU memory this process no longer uses (torch cache of the orthophoto /
    opening refinement steps, SAM predictors kept alive by reference cycles) and log before / after. Returns the
    measurements (``samcloud.core.gpu_memory.release_cuda_memory``) or None when the provider is not Ollama; never raises."""
    from samcloud.assistant.providers.ollama import is_local_url

    provider = getattr(settings, "provider", "")
    if provider != "ollama" and not (provider == "other" and is_local_url(settings.other_base_url)):
        return None
    log = safe_logger(logger)
    try:
        from samcloud.core.gpu_memory import describe_release, release_cuda_memory

        result: dict[str, Any] = release_cuda_memory()
        log(f"GPU before the AI review: {describe_release(result)}")
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            from samcloud.core.gpu_memory import describe_processes, gpu_process_usage

            processes = gpu_process_usage()
            if processes:
                result["processes"] = processes
                log(f"GPU memory by process: {describe_processes(processes)}")
        return result
    except Exception as error:  # noqa: BLE001
        LOGGER.info("GPU release before the AI review failed: %s", error)
        return None


def unload_ollama(settings: Any, model: str, logger: Logger | None = None) -> bool:
    """After a local review: unload the Ollama model (``keep_alive: 0``) so the later steps and other programs get the
    GPU back. True when the server accepted; never raises."""
    if (
        str(getattr(settings, "provider", "") or "") != "ollama"
        or not str(model or "").strip()
    ):
        return False
    if (
        os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get(ENV_TEST_ALLOW_UNLOAD) != "1"
    ):
        # the test suite must never unload a model a real review / the owner is using on the shared Ollama server
        return False
    log = safe_logger(logger)
    try:
        from samcloud.assistant.credentials import load_ai_credentials
        from samcloud.assistant.providers.base import get_provider

        adapter = get_provider("ollama", settings, load_ai_credentials())
        done = bool(adapter.unload(str(model)))
    except Exception as error:  # noqa: BLE001
        LOGGER.info("Ollama unload after the AI review failed: %s", error)
        return False
    if done:
        log(f"Ollama model {model} unloaded (GPU free for the next steps)")
    return done


def rescore_after_export(
    project_dir: Path | str,
    scope: str,
    kind: str,
    review: dict[str, Any] | None = None,
    *,
    logger: Callable[[str], None] | None = None,
) -> float | None:
    """The quality score after the review, measured again AFTER the DXF / IFC export of the same run.

    The review computes its "after" score before the pipeline exports, so the checks that read the exported files
    (indoor ``dxf_labels`` / ``ifc_valid``, outdoor ``labels`` / ``qa_cad``) would still see the old export.  This
    recomputes the scorecard on the fresh files and overwrites the newest run of ``reports/ai_quality_<scope>.json``
    with the final measurements and the comparison against the original baseline. The review report and the
    in-memory review receive the same scores, headlines and failing checks.
    Only after a review that recorded a score; returns the new score or None.  Never raises."""
    log = safe_logger(logger)
    review = review if isinstance(review, dict) else {}
    if (
        review.get("status") not in ("ok", "no_changes", "incomplete")
        or review.get("score_before") is None
    ):
        return None
    project = Path(project_dir)
    try:
        from samcloud.assistant import quality
        from samcloud.assistant.quality.ledger import _write_json, comparison_fields, quality_report_path
        from samcloud.assistant.review import report_path
        from samcloud.assistant.review_learning import MAX_FAILING_REPORTED, check_rows

        card = quality.compute_scorecard(project, scope, kind=kind)
        after = card.to_dict()
        fields = {
            "score_after": after["score"],
            "realism_after": after["realism"],
            "hygiene_after": after["hygiene"],
            "failing_after": check_rows(card)[:MAX_FAILING_REPORTED],
            "score_incomplete": list(card.incomplete),
        }
        runs = quality.read_runs(project, scope)
        if runs:
            run = runs[-1]
            before = quality.Scorecard.from_dict(run["before"])
            comparison = comparison_fields(before, quality.Scorecard.from_dict(after))
            # score and headlines both on the checks evaluated before and after (same set as the score)
            fields.update({key: comparison[key] for key in (
                "score_before", "score_after", "realism_before", "realism_after", "hygiene_before", "hygiene_after")})
            run.update(
                **comparison,
                after=after,
                failing_after=[check.id for check in card.failing()],
                after_export=True,
            )
            _write_json(
                quality_report_path(project, scope),
                {"version": after.get("version"), "runs": runs},
            )
        path = report_path(project, scope)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else []
            if items and isinstance(items[-1], dict):
                items[-1].update(fields)
                temporary = path.with_name(f".{path.name}.tmp")
                temporary.write_text(
                    json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8"
                )
                os.replace(temporary, path)
        old = review.get("score_after")
        review.update(fields)
        log(
            f"quality score after the export: {float(review['score_before']):.1f} -> {review['score_after']:.1f}"
            + (f" (before the export {float(old):.1f})" if old is not None else "")
        )
        return review["score_after"]
    except Exception as error:  # noqa: BLE001 - the export result stands without the new score
        LOGGER.info(
            "AI review: score after the export unavailable (%s)", type(error).__name__
        )
        return None


Exporter = Callable[[Path, str], dict[str, Any]]


def _export_level(project_dir: Path, scope: str, language: str | None = None) -> dict[str, Any]:
    """DXF (clean plan, assistant edits applied) and IFC of one indoor level, in-process like the DXF job; the DXF in
    ``language`` (the run's language, so the review's export and the run's final export write the same texts)."""
    from samcloud.app.dxf_controller import chosen_las_path, project_point_source
    from samcloud.dxf import jobs
    from samcloud.dxf.cancel import CancelToken

    chosen = chosen_las_path(project_dir)
    source = chosen if chosen is not None and chosen.is_file() else project_point_source(project_dir)
    if source is None:
        return {"dxf": False, "ifc": False, "reason": "no point source"}
    jobs.run_export(project_dir, source, scope, lambda *_args: None, CancelToken(), LOGGER, variant="ortho",
                    allow_stale_plan=True, **jobs._language_kwargs(language))
    jobs.run_export_ifc(project_dir, source, scope, lambda *_args: None, CancelToken(), LOGGER)
    return {"dxf": True, "ifc": True}


def _export_site(project_dir: Path, scope: str) -> dict[str, Any]:
    """DXF + IFC of the drone site after AI edits: the drone chain's cad-only path (scene rebuilt, IFC + DXF, publish);
    the AI review step is skipped in that run."""
    from samcloud.drone.run_environment import run_environment

    state = run_environment(project_dir, steps="scene,export", cad_only=True, ai_review=False)
    export = (state.get("steps") or {}).get("export") or {}
    if export.get("status") == "done":
        return {"dxf": True, "ifc": True}
    return {"dxf": False, "ifc": False, "error": str(export.get("error") or export.get("reason") or "export not done")}


def _inside_drone_chain() -> bool:
    """True when the review runs inside the drone chain's review step (that chain exports right after it)."""
    import sys

    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "_step_ai_review" and frame.f_globals.get("__name__") == "samcloud.drone.run_environment":
            return True
        frame = frame.f_back
    return False


def refresh_exports(
    project_dir: Path | str,
    scope: str,
    kind: str,
    review: dict[str, Any] | None,
    *,
    exporter: Exporter | None = None,
    logger: Logger | None = None,
    rescore: bool = True,
    language: str | None = None,
) -> dict[str, Any]:
    """Export DXF + IFC again after a review (indoor or outdoor) that left edits applied (``edit_ids`` /
    ``applied_ops``) and measure the score on the fresh files (:func:`rescore_after_export`); records
    ``review["reexport"]``.  Outdoor inside the drone chain: ``{"skipped": ...}`` (the chain exports next).
    ``language``: DXF text language of the indoor export, the run's language (None = no language, like the run's
    final export without one).

    Returns ``{}`` when nothing was to do, else ``{"dxf", "ifc", "seconds"[, "error"]}``.  Never raises."""
    log = safe_logger(logger)
    review = review if isinstance(review, dict) else {}
    applied = int(review.get("applied_ops") or 0) or len(review.get("edit_ids") or [])
    kind = str(kind)
    if kind not in ("indoor", "outdoor") or review.get("status") not in ("ok", "incomplete") or applied <= 0:
        return {}
    if kind == "outdoor" and exporter is None and _inside_drone_chain():
        skipped = {"skipped": "drone chain: the scene is rebuilt with the edits and exported right after the review"}
        review["reexport"] = dict(skipped)
        log("AI review: DXF/IFC follow in the export step of the drone chain")
        return skipped
    started = time.monotonic()
    result: dict[str, Any] = {"dxf": False, "ifc": False}
    try:
        if exporter is not None:
            result.update(exporter(Path(project_dir), str(scope)) or {})
        elif kind == "outdoor":
            result.update(_export_site(Path(project_dir), str(scope)) or {})
        else:
            result.update(_export_level(Path(project_dir), str(scope), language) or {})
    except Exception as error:  # noqa: BLE001 - the pipeline export after the review still runs
        result["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        LOGGER.info("AI review: export after the edits failed (%s)", type(error).__name__)
    result["seconds"] = round(time.monotonic() - started, 1)
    review["reexport"] = dict(result)
    log("AI review: DXF/IFC exported again after the edits"
        + (f" (failed: {result['error']})" if result.get("error") else f" in {result['seconds']:.0f} s"))
    if rescore and result.get("dxf") and not result.get("error"):
        rescore_after_export(project_dir, scope, kind, review, logger=log)
    if kind == "indoor" and not result.get("error"):
        check_exports_consistent(project_dir, scope, review, logger=log)
    if kind == "outdoor" and not result.get("error"):  # The DXF = IFC check outdoors (files of this export)
        out = Path(project_dir) / "products" / "environment"
        check_outdoor_exports_consistent(project_dir, scope, review, out / "outdoor.dxf", out / "outdoor.ifc", logger=log)
    return result


OUTDOOR_QA_RULE = "22_dxf_ifc_consistency"
OUTDOOR_HARD_CHECK = "export.dxf_ifc"


def _merged_mismatches(model: dict[str, Any] | None, files: dict[str, Any]) -> dict[str, Any]:
    """The deviations of the model check and the file check, each counted once (``mismatches`` = capped examples)."""
    from samcloud.assistant.export_consistency import merge_results

    return merge_results(model, files)


def check_outdoor_exports_consistent(project_dir: Path | str, scope: str, review: dict[str, Any] | None,
                                     dxf_path: Path | str, ifc_path: Path | str, *, logger: Logger | None = None,
                                     settings: Any = None) -> dict[str, Any]:
    """The outdoor DXF and IFC files against each other (``outdoor_files_consistency``: every element on both
    sides, custom elements within 2 cm / 0.5 deg); stored in ``review["dxf_ifc_consistency"]["files"]``.  A deviation
    is the hard finding ``export.dxf_ifc``.  Never raises."""
    log = safe_logger(logger)
    review = review if isinstance(review, dict) else {}
    try:
        from samcloud.assistant.export_consistency import outdoor_files_consistency

        if settings is None:
            from samcloud.assistant.settings import load_settings

            settings = load_settings()
        if not bool(getattr(settings, "review_dxf_ifc_check", True)):
            return {}
        result = outdoor_files_consistency(dxf_path, ifc_path, settings)
    except Exception as error:  # noqa: BLE001 - the export stands; the check is reported as not done
        result = {"ok": False, "mismatches": [], "error": f"{type(error).__name__}: {str(error)[:200]}"}
    block = dict(review.get("dxf_ifc_consistency") or {})
    model = block.get("model") if isinstance(block.get("model"), dict) else None
    block["files"] = result
    block["ok"] = bool(result.get("ok")) and (model is None or bool(model.get("ok", True)))
    block.update(_merged_mismatches(model, result))
    block["hard_check"] = OUTDOOR_HARD_CHECK
    block["checked_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    review["dxf_ifc_consistency"] = block
    log("AI review: DXF = IFC check (outdoor) " + ("ok" if block["ok"] else
                                                    f"found {block['mismatch_count']} deviation(s) (hard finding "
                                                    f"{OUTDOOR_HARD_CHECK})"))
    return result


def outdoor_consistency_qa(result: dict[str, Any]) -> dict[str, Any]:
    """The QA-report row of the outdoor DXF = IFC check (a failed row = an error of the CAD QA)."""
    rows = list(result.get("mismatches") or [])
    offenders = [f"{row.get('element')}: {row.get('what')}" + (f" ({row.get('delta')})" if row.get("delta") is not None
                                                               else "") for row in rows[:30]]
    if result.get("error"):
        offenders.insert(0, f"check failed: {result['error']}")
    value = {"checked": result.get("checked"), "mismatches": int(result.get("mismatch_count") or len(rows)),
             **dict(result.get("counts") or {})}
    return {"rule": OUTDOOR_QA_RULE, "ok": bool(result.get("ok")) and not result.get("error"), "value": value,
            "threshold": "every element in DXF and IFC; custom elements within 2 cm / 0.5 deg", "offenders": offenders,
            "hard_check": OUTDOOR_HARD_CHECK}


def record_outdoor_consistency(project_dir: Path | str, scope: str, dxf_path: Path | str, ifc_path: Path | str, *,
                               logger: Logger | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Drone chain (export / QA step): run the outdoor DXF = IFC check on the files of this export, store it in the
    newest entry of ``reports/ai_review_<scope>.json`` (when the review wrote one) and return ``(result, qa row)``.
    Never raises."""
    review: dict[str, Any] = {}
    path = review_report_path(project_dir, scope)
    runs = _read_runs(path)
    if runs:
        review = runs[-1]
    result = check_outdoor_exports_consistent(project_dir, scope, review, dxf_path, ifc_path, logger=logger)
    if runs and result:
        try:
            temporary = path.with_name(f".{path.name}.tmp")
            temporary.write_text(json.dumps(runs, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            os.replace(temporary, path)
        except OSError as error:
            LOGGER.info("AI review: DXF = IFC result not stored in the review report (%s)", error)
    return result, outdoor_consistency_qa(result) if result else {}


def check_exports_consistent(project_dir: Path | str, scope: str, review: dict[str, Any] | None, *,
                             logger: Logger | None = None, settings: Any = None) -> dict[str, Any]:
    """After the re-export, the DXF and IFC files against the plan model and each other (2 cm / 0.5 deg); stored in
    ``review["dxf_ifc_consistency"]["files"]`` (a hard finding of the report).  Never raises."""
    log = safe_logger(logger)
    review = review if isinstance(review, dict) else {}
    try:
        from samcloud.assistant.export_consistency import files_consistency
        from samcloud.assistant.visual import model_geometry as mg

        if settings is None:
            from samcloud.assistant.settings import load_settings

            settings = load_settings()
        if not bool(getattr(settings, "review_dxf_ifc_check", True)):
            return {}
        plan = mg.load_plan(Path(project_dir), scope)
        if isinstance(plan, dict):
            from samcloud.bim.plan_model import BuildingPlan

            plan = BuildingPlan.from_dict(plan)
        dxf_path = None
        info_path = Path(project_dir) / "products" / "dxf" / "export" / "last_export.json"
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            files = [Path(item) if Path(item).is_absolute() else info_path.parent / item for item in info.get("files") or []]
            files = [item for item in files if item.is_file()]
            dxf_path = next((item for item in files if item.name.endswith("_clean.dxf")), files[0] if files else None)
        except (OSError, ValueError):
            dxf_path = None
        result = files_consistency(Path(project_dir), scope, plan, settings, dxf_path=dxf_path)
    except Exception as error:  # noqa: BLE001 - the export stands; the check is reported as not done
        result = {"ok": False, "mismatches": [], "error": f"{type(error).__name__}: {str(error)[:200]}"}
    block = dict(review.get("dxf_ifc_consistency") or {})
    model = block.get("model") if isinstance(block.get("model"), dict) else None
    block["files"] = result
    block["ok"] = bool(result.get("ok")) and bool(block.get("ok", True))
    block.update(_merged_mismatches(model, result))
    review["dxf_ifc_consistency"] = block
    log("AI review: DXF = IFC check " + ("ok" if block["ok"] else
                                          f"found {block['mismatch_count']} deviation(s) (hard finding)"))
    return result


def run_review_step(
    project_dir: Path | str,
    scope: str,
    kind: str,
    *,
    ai_review: bool | None = None,
    provider: str | None = None,
    model: str | None = None,
    logger: Logger | None = None,
    progress: Progress | None = None,
    cancel_check: Callable[[], bool] | None = None,
    poll_seconds: float = 0.25,
    fresh: bool | str = False,
    reexport: bool | None = None,
    exporter: Exporter | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Run the AI review of one level / the site when it is active; always returns a report dict (never raises, except
    ``samcloud.dxf.cancel.Cancelled`` when ``cancel_check`` says the job was cancelled).

    ``fresh`` (CLI ``--ai-review-fresh 1``) first undoes the earlier automatic-review edits of the scope
    (:func:`undo_review_edits`; user edits stay) and implies ``ai_review`` unless it is explicitly False. ``"open"``
    (CLI ``--ai-review-fresh open``) undoes nothing and checks only what the last review left open. With Ollama the
    step releases this process's unused GPU memory before the review (:func:`prepare_gpu`) and unloads the model after
    it (:func:`unload_ollama`), also after a failure or the hang guard.

    The returned dict has the ``ReviewReport`` fields plus ``line`` (:func:`format_summary_line`) and, when they
    apply, ``undone_edits`` (fresh), ``gpu`` (memory before / after the release), ``ollama_context`` (num_ctx plan)
    and ``ollama_unloaded``.

    ``reexport`` (None = setting ``review_reexport``, default on): after an indoor review that left edits applied,
    DXF and IFC are exported again (:func:`refresh_exports`, ``exporter`` replaces the in-process export in tests) in
    ``language`` (the DXF job's ``--lang``, the language its final export writes; None = none, as in that export).
    """
    from samcloud.assistant import limit_wait
    from samcloud.core import awake

    log = safe_logger(logger)
    started = limit_wait.working_clock()  # waiting for the usage limit counts towards no time limit
    if fresh and ai_review is None:
        ai_review = True
    override = run_override(ai_review, project_dir)
    settings = resolve_settings(
        ai_review=override, provider=provider, model=model, project_dir=project_dir
    )
    active, reason = check_active(override, settings)
    if active:
        from samcloud.assistant.settings import automatic_opus, effective_model

        if automatic_opus(settings.provider, settings.model):
            settings = _with(settings, model=effective_model(settings, network=True))
    extras: dict[str, Any] = {}
    if active and fresh and fresh != "open":  # before the auto stage: a fresh review also runs the auto tools again
        undone = undo_review_edits(project_dir, scope, kind, logger=log)
        extras["undone_edits"] = int(undone.get("undone") or 0)
        log(
            f"fresh review: {undone.get('undone', 0)} earlier AI review edits undone (undoable in the edit history), "
            f"{undone.get('kept_user_edits', 0)} user edits kept, review stamp ignored"
        )
    # the auto stage (proven scripts, no LLM) runs first - also when the AI review is off or not configured
    auto = run_auto_tools(project_dir, scope, kind, settings, log)
    if auto is not None:
        extras["auto_stage"] = auto
        extras["auto_applied_edits"] = int(auto.get("applied_edits") or 0)
    if not active:
        report = empty_report("skipped", reason, scope=scope, settings=settings)
        report.update(extras)
        if override is not False:
            hint = setup_hint(settings)
            if hint:
                report["hint"] = hint
                if hint not in report["reason"]:
                    report["reason"] = (
                        f"{report['reason']} – {hint}" if report["reason"] else hint
                    )
        report["line"] = format_summary_line(report)
        log(report["line"])
        return report
    try:
        from samcloud.assistant.review import run_review
    except Exception as error:  # noqa: BLE001
        report = empty_report(
            "skipped",
            f"{UNAVAILABLE_TEXT}: {type(error).__name__}",
            scope=scope,
            settings=settings,
        )
        report.update(extras)
        report["line"] = format_summary_line(report)
        log(report["line"])
        return report

    # The review enforces its own total limit (objects × review_seconds_per_object + review_final_turn_s, or the optional
    # review_timeout_s override). This watchdog only adds a hang guard, and a grace period beyond an explicit override.
    timeout = review_timeout(settings)
    limit = None if timeout is None else timeout + GRACE_SECONDS
    abandoned = threading.Event()
    box: dict[str, Any] = {}
    # progress = any progress call or log line of the review (the long pre-steps log heartbeats); the last one is
    # named in a hang guard / timeout report so the step that hung is visible.  A sleeping computer is no silence.
    def now() -> float:
        return awake.clock(time.monotonic())

    alive: dict[str, Any] = {"at": now(), "text": ""}

    def guarded_progress(fraction: float, stage: str) -> None:
        alive["at"] = now()
        alive["text"] = str(stage or "")
        if abandoned.is_set():
            raise _Abandoned("AI review abandoned")
        if progress is not None:
            progress(fraction, stage)

    def review_log(text: str) -> None:
        alive["at"] = now()
        alive["text"] = str(text or "")
        log(text)

    def target() -> None:
        try:
            box["report"] = run_review(
                Path(project_dir),
                scope,
                kind=kind,
                settings=settings,
                logger=review_log,
                progress=guarded_progress,
                **({"only_open": True} if fresh == "open" else {}),
            )
        except BaseException as error:  # noqa: BLE001 - reported below, never propagated into the export
            box["error"] = error

    log(
        f"AI review started: scope={scope}, provider={getattr(settings, 'provider', '?')}, "
        f"model={getattr(settings, 'model', '') or '(recommended)'}, "
        f"{_limit_text(settings) if limit is None else f'limit {int(limit)} s'} (hang guard {int(STALL_SECONDS)} s without progress)"
    )
    gpu = prepare_gpu(settings, log)
    if gpu is not None:
        extras["gpu"] = gpu
    thread = threading.Thread(target=target, name=f"ai-review-{scope}", daemon=True)
    # the hang guard watches the review itself: the fresh undo and the GPU release above do not count as silence
    alive["at"] = now()
    thread.start()
    cancelled = False
    stalled = False
    while thread.is_alive():
        thread.join(poll_seconds)
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        if limit is not None and limit_wait.working_clock() - started > limit:
            break
        if now() - alive["at"] > STALL_SECONDS:
            stalled = True
            break
    seconds = limit_wait.working_clock() - started
    if thread.is_alive():
        abandoned.set()
        limit_wait.abort()
        if cancelled:
            from samcloud.dxf.cancel import Cancelled

            raise Cancelled("AI review cancelled")
        reason = (
            f"no progress for {int(STALL_SECONDS)} s (hang guard)"
            if stalled
            else f"timeout after {int(seconds)} s"
        )
        report = empty_report(
            "failed", reason, scope=scope, settings=settings, seconds=seconds
        )
        last = alive["text"].replace("[AI review] ", "", 1).strip()
        if last:
            report["last_activity"] = last[:300]
            report["last_activity_age_s"] = round(now() - alive["at"], 1)
            log(
                f"AI review: last activity {report['last_activity_age_s']:.0f} s before the stop: {report['last_activity']}"
            )
    elif "error" in box:
        error = box["error"]
        if cancelled or (cancel_check is not None and cancel_check()):
            from samcloud.dxf.cancel import Cancelled

            raise Cancelled("AI review cancelled")
        report = empty_report(
            "failed",
            f"{type(error).__name__}: {error}",
            scope=scope,
            settings=settings,
            seconds=seconds,
        )
    else:
        report = _as_dict(box.get("report"), scope, settings)
        if not report.get("seconds"):
            report["seconds"] = round(seconds, 3)
    report.update(extras)
    if str(getattr(settings, "provider", "") or "") == "ollama":
        try:
            from samcloud.assistant.review import last_gpu_plan

            plan = last_gpu_plan(project_dir, scope)
        except Exception:  # noqa: BLE001 - older review module
            plan = None
        if plan:
            report["ollama_context"] = plan
        report["ollama_unloaded"] = unload_ollama(
            settings,
            str(report.get("model") or getattr(settings, "model", "") or ""),
            log,
        )
    if kind == "indoor" and report.get("status") in ("ok", "no_changes", "incomplete"):
        try:
            from samcloud.ortho.vector.wall_cleanup import trim_after_review

            trim_after_review(Path(project_dir), scope, report)
        except Exception as error:  # Keep the reviewed plan and still export it.
            log(f"AI review: skipped final wall trim ({error})")
    wanted = reexport if reexport is not None else bool(getattr(settings, "review_reexport", True))
    if wanted:
        refresh_exports(project_dir, scope, kind, report, exporter=exporter, logger=log, language=language)
    report["line"] = format_summary_line(report)
    log(report["line"])
    return report


# --------------------------------------------------------------------------- run_summary.txt


def record_in_run_summary(project_dir: Path | str, lines: list[str]) -> None:
    """Replace the AI review lines of ``reports/run_summary.txt`` (and the run's timestamped copy); best effort."""
    reports = Path(project_dir) / "reports"
    try:
        run_id = json.loads(
            (reports / "run_metrics.json").read_text(encoding="utf-8")
        ).get("run_id")
    except (OSError, ValueError, AttributeError):
        run_id = None
    names = ["run_summary.txt"] + ([f"run_summary_{run_id}.txt"] if run_id else [])
    for name in names:
        path = reports / name
        if not path.is_file():
            continue
        try:
            kept = [
                line
                for line in path.read_text(encoding="utf-8").splitlines()
                if SUMMARY_MARKER not in line
            ]
            while kept and not kept[-1].strip():
                kept.pop()
            additions = [f"INFO {SUMMARY_MARKER} {line}" for line in lines if line]
            if additions:
                kept += ["", *additions]
            path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        except OSError:
            pass
