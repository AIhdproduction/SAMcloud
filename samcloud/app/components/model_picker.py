# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-project "AI model" dialog shared by the chat header and the DXF AI-review line.

The project file keeps only the project's choice (provider, model, effort, chat photos, apply mode); API keys and the
Claude subscription token are always written globally through :mod:`samcloud.assistant.credentials`, never into the
project. Opening the dialog performs no network request. Claude refreshes when the model list opens.
The "Load models" button refreshes any provider.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import yaml
from nicegui import run, ui

from samcloud.app.components.assistant_settings import (
    choice_options,
    claude_controls,
    mark_blind_models,
    model_sees_images,
    oauth_helpers,
    other_endpoint_fields,
    provider_display,
    provider_options,
    static_choice_provider,
)
from samcloud.app.components.project_focus import FocusField
from samcloud.app.i18n import t, translate_or
from samcloud.core.configuration import load_yaml
from samcloud.assistant import credentials as ai_creds
from samcloud.assistant import focus as project_focus
from samcloud.assistant.credentials import KEY_FIELDS
from samcloud.assistant.providers import ModelInfo, get_provider
from samcloud.assistant.providers.base import ProviderError
from samcloud.assistant.settings import (
    CLOUD_PROVIDERS,
    DEFAULT_PROVIDER,
    PROVIDERS,
    configured_default_model,
    default_model,
    load_settings,
    model_choices,
    normalize_apply_mode,
    normalize_effort,
    provider_default_model,
    save_settings,
)
from samcloud.core.project_manager import PROJECT_FILENAME

LOGGER = logging.getLogger(__name__)

CLAUDE_CODE = "claude_code"
APPLY_MODES: tuple[str, ...] = ("", "yes", "no", "auto")
LIVE_MODEL_TIMEOUT_S = 5.0
"""Upper bound of the live model-list request on a provider change (never blocks the UI: run.io_bound)."""


async def resolve_provider_default(
    provider: str,
    settings: Any,
    creds: dict[str, Any] | None,
    *,
    provider_factory: Callable[..., Any] | None = None,
    timeout: float = LIVE_MODEL_TIMEOUT_S,
) -> str:
    """Model to prefill on a provider change, without inventing ids.

    Claude / Ollama: their static default.  OpenAI / OpenRouter: the newest model that supports tools and images
    from the live list when the provider is configured (``run.io_bound``, at most ``timeout`` seconds), else the
    configured ``default_models`` fallback; "" when there is none (the field then stays empty with a hint)."""
    name = str(provider or "").strip()
    if not name:
        return ""
    static = default_model(name)
    if static:
        return static
    try:
        from samcloud.assistant.settings import live_provider_default

        value = await asyncio.wait_for(
            run.io_bound(
                live_provider_default,
                name,
                settings,
                dict(creds or {}),
                provider_factory,
                timeout=timeout,
            ),
            timeout=timeout,
        )
        return str(value or "")
    except Exception:  # noqa: BLE001 - timeout / provider failure: the configured fallback, never an invented id
        try:
            return configured_default_model(name, settings)
        except Exception:  # noqa: BLE001
            return ""


def provider_notice(
    provider: str, settings: Any = None, creds: dict[str, Any] | None = None
) -> str | None:
    """i18n key when the provider cannot be used yet, else None. Uses is_configured; never raises; no network."""
    try:
        name = str(provider or "").strip()
        base = settings if settings is not None else load_settings()
        candidate = replace(base, provider=name)
        from samcloud.assistant.settings import is_configured

        if creds is None:
            creds = ai_creds.load_ai_credentials()
        if is_configured(candidate, dict(creds)):
            return "assistant.model_picker.consent_missing" if candidate.consent_missing else None
        return "assistant.model_picker.provider_not_configured"
    except Exception:  # noqa: BLE001 - the notice is best effort and never breaks the dialog
        return None


# ----------------------------------------------------------------------------------------------------- project file


def project_ai(project_dir: Path | str | None) -> dict[str, Any]:
    """The project's ``settings.workflow.ai_review`` mapping (``{}`` without one / for a non-mapping). Never raises."""
    if project_dir is None:
        return {}
    try:
        project = load_yaml(Path(project_dir) / PROJECT_FILENAME)
    except Exception:  # noqa: BLE001 - no or unreadable project file: the global settings decide
        return {}
    settings = project.get("settings") if isinstance(project, dict) else None
    workflow = settings.get("workflow") if isinstance(settings, dict) else None
    entry = workflow.get("ai_review") if isinstance(workflow, dict) else None
    return dict(entry) if isinstance(entry, dict) else {}


def _existing_entry(entry: Any) -> dict[str, Any]:
    """The AI-review entry as a mapping; a legacy boolean keeps its value as ``enabled``."""
    if isinstance(entry, dict):
        return dict(entry)
    if isinstance(entry, bool):
        return {"enabled": entry}
    return {}


def save_project_ai(
    project_dir: Path | str,
    *,
    provider: str,
    model: str,
    effort: str,
    chat_photos: bool,
    apply_mode: str,
) -> Path:
    """Write the project's AI choice into ``project.samcloud.yml`` (atomic; the whole file is kept).

    Only provider / model / effort / chat_photos / apply_mode are written, merged over the existing entry (``enabled``
    and any other key stay).  No key or token ever lands in the project file.  Raises ``ValueError`` for an unknown
    provider or apply mode.
    """
    provider = str(provider or "").strip()
    if provider not in PROVIDERS:
        raise ValueError(f"unknown AI provider: {provider}")
    apply_mode = str(apply_mode or "").strip().lower()
    if apply_mode not in APPLY_MODES:
        raise ValueError(f"unknown apply mode: {apply_mode}")
    effort = normalize_effort(effort)

    target = Path(project_dir) / PROJECT_FILENAME
    try:
        project = load_yaml(target)
    except FileNotFoundError:
        project = {}
    if not isinstance(project, dict):
        project = {}
    settings = project.get("settings")
    if not isinstance(settings, dict):
        settings = project["settings"] = {}
    workflow = settings.get("workflow")
    if not isinstance(workflow, dict):
        workflow = settings["workflow"] = {}
    entry = _existing_entry(workflow.get("ai_review"))
    entry.update(
        {
            "provider": provider,
            "model": str(model or "").strip(),
            "effort": effort,
            "chat_photos": bool(chat_photos),
            "apply_mode": apply_mode,
        }
    )
    workflow["ai_review"] = entry
    # ProjectManager.save refreshes the timestamp; keep the project block if it is not a mapping
    project_block = project.get("project")
    if isinstance(project_block, dict):
        from datetime import datetime, timezone

        project_block["updated_at"] = datetime.now(timezone.utc).isoformat()

    handle, temporary = tempfile.mkstemp(
        prefix=f".{PROJECT_FILENAME}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            yaml.safe_dump(project, file, sort_keys=False, allow_unicode=True)
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target


# ----------------------------------------------------------------------------------------------------- effort options


def effort_options(provider: str, model: str, info: Any = None) -> dict[str, str]:
    """``{level: label}`` the model accepts; ``{}`` when it has no effort / thinking choice."""
    provider = str(provider or "")
    model = str(model or "")
    if info is not None:
        levels = tuple(getattr(info, "effort_levels", ()) or ())
    elif provider == "anthropic":
        from samcloud.assistant.providers.base import CLAUDE_EFFORT_LEVELS

        levels = CLAUDE_EFFORT_LEVELS
    elif provider == CLAUDE_CODE:
        try:
            from samcloud.assistant.providers.claude_code import sdk_effort_levels

            levels = sdk_effort_levels()
        except Exception:  # noqa: BLE001 - without the SDK there is no effort choice
            levels = ()
    elif provider == "openai":
        from samcloud.assistant.providers.base import OPENAI_EFFORT_LEVELS
        from samcloud.assistant.providers.openai_compat import openai_reasoning

        levels = OPENAI_EFFORT_LEVELS if openai_reasoning(model) else ()
    elif provider == "openrouter":
        from samcloud.assistant.providers.base import OPENROUTER_EFFORT_LEVELS
        from samcloud.assistant.providers.openai_compat import openrouter_reasoning

        levels = OPENROUTER_EFFORT_LEVELS if openrouter_reasoning(model) else ()
    else:
        levels = ()  # Ollama needs the server's model info
    return {
        level: translate_or(f"assistant.settings.effort_values.{level}", level)
        for level in levels
    }


def bind_effort(select: Any, provider: str, chosen: str) -> Callable[..., bool]:
    """Default to high for cloud providers until the user chooses a level."""
    updating = False

    def remember(event: Any) -> None:
        nonlocal chosen
        if not updating:
            chosen = normalize_effort(event.value)

    def refresh(name: str, model: str, info: Any = None) -> bool:
        nonlocal provider, chosen, updating
        if name != provider:
            provider, chosen = name, ""
        options = effort_options(name, model, info)
        default = "high" if name in CLOUD_PROVIDERS else ""
        value = chosen or default
        updating = True
        try:
            select.set_options(options, value=value if value in options else None)
        finally:
            updating = False
        return bool(options)

    select.on_value_change(remember)
    return refresh


def apply_mode_options() -> dict[str, str]:
    """Select options of the apply mode: yes / no / auto."""
    return {
        "yes": t("assistant.model_picker.apply_yes"),
        "no": t("assistant.model_picker.apply_no"),
        "auto": t("assistant.model_picker.apply_auto"),
    }


def effective_apply_mode(settings: Any, project_apply_mode: Any = "") -> str:
    """Apply mode really in force: stored project/global mode, else ``"yes"`` on full control and ``"no"`` otherwise."""
    from samcloud.assistant.domains.base import TIER_FULL
    from samcloud.assistant.domains.registry import requested_tier

    stored = normalize_apply_mode(project_apply_mode) or normalize_apply_mode(
        getattr(settings, "apply_mode", "")
    )
    if stored:
        return stored
    return "yes" if requested_tier(settings) == TIER_FULL else "no"


# ----------------------------------------------------------------------------------------------------------- dialog


def open_model_picker(
    project_dir: Path | str | None, *, on_saved: Callable[[], None] | None = None
) -> None:
    """Open the "KI-Modell / AI model" dialog for one project (no network on open)."""
    try:
        _build_dialog(project_dir, on_saved=on_saved)
    except Exception as error:  # noqa: BLE001 - a dialog failure never breaks the page
        LOGGER.warning("AI model dialog failed (%s)", type(error).__name__)
        try:
            ui.notify(
                t("assistant.model_picker.failed", detail=ai_creds.redact(error)),
                type="negative",
            )
        except Exception:  # noqa: BLE001 - notification is best effort
            pass


def _class_set(project_dir: Path | str) -> str | None:
    try:
        return load_yaml(Path(project_dir) / PROJECT_FILENAME)["settings"]["classification"]["class_set"]
    except Exception:  # noqa: BLE001 - unknown kind: the focus field offers every preset
        return None


def _build_dialog(
    project_dir: Path | str | None, *, on_saved: Callable[[], None] | None
) -> None:
    saved = load_settings()
    creds = ai_creds.load_ai_credentials()
    project = project_ai(project_dir)

    project_provider = str(project.get("provider") or "").strip()
    provider = (
        project_provider
        if project_provider in PROVIDERS
        else str(saved.provider or DEFAULT_PROVIDER)
    )
    if provider not in PROVIDERS:
        provider = DEFAULT_PROVIDER
    # A project may set only a model (with the global provider) or only a provider; mirror resolve_settings.
    model = str(project.get("model") or "") if project_provider or "model" in project else str(saved.model or "")
    if provider == "other" and "model" not in project:
        model = saved.other_model or (saved.model if saved.provider == "other" else "")
    effort = (
        normalize_effort(project["effort"])
        if "effort" in project
        else normalize_effort(getattr(saved, "effort", ""))
    )
    chat_photos = (
        bool(project["chat_photos"])
        if "chat_photos" in project
        else bool(getattr(saved, "chat_photos", True))
    )
    project_mode = normalize_apply_mode(project.get("apply_mode"))
    global_mode = normalize_apply_mode(getattr(saved, "apply_mode", ""))
    stored_mode = project_mode or global_mode
    try:
        initial_settings = replace(saved, provider=provider, model=model)
    except Exception:  # noqa: BLE001 - odd settings objects still work via saved
        initial_settings = saved
    apply_mode = effective_apply_mode(initial_settings, project_mode)

    state: dict[str, Any] = {
        "settings": saved,
        "creds": dict(creds),
        "vision": {},
        "infos": {},
        "chat_forced_off": False,
        "apply_mode_stored": bool(stored_mode),
        "apply_mode_touched": False,
        "apply_mode_syncing": False,
    }

    def current_provider() -> str:
        return str(provider_select.value or DEFAULT_PROVIDER)

    def current_model() -> str:
        return (
            str(model_text.value or "").strip() or str(model_select.value or "").strip()
        )

    def form_creds() -> dict[str, Any]:
        values = dict(state["creds"])
        if current_provider() == "other" and api_key.value:
            values[KEY_FIELDS["other"]] = str(api_key.value).strip()
        return values

    def form_settings() -> Any:
        base: Any = state["settings"]
        try:
            return replace(base, provider=current_provider(), model=current_model(), **other_values())
        except Exception:  # noqa: BLE001 - odd settings objects still work for the provider
            return base

    def refresh_vision() -> None:
        model_name = current_model()
        info = state["infos"].get(model_name)
        sees = (
            model_sees_images(model_name, state["vision"], info) if model_name else None
        )
        blind = sees is False
        if blind:
            state["chat_forced_off"] = True
            chat_photos_switch.value = False
            chat_photos_switch.set_enabled(False)
            chat_hint.set_text(t("assistant.model_picker.chat_photos_off"))
            chat_hint.set_visibility(True)
        else:
            chat_photos_switch.set_enabled(True)
            if state["chat_forced_off"] and not chat_photos_switch.value:
                chat_photos_switch.value = (
                    True  # back to a model that sees images: default on
                )
            state["chat_forced_off"] = False
            chat_hint.set_visibility(False)

    def refresh_effort() -> None:
        model_name = current_model()
        info = state["infos"].get(model_name)
        effort_box.set_visibility(update_effort(current_provider(), model_name, info))

    def refresh_model_hint() -> None:
        """A cloud provider with no model known stays empty and says so (no id is ever invented)."""
        missing = current_provider() in CLOUD_PROVIDERS and not current_model()
        model_hint.set_text(
            t("assistant.model_picker.model_unknown") if missing else ""
        )
        model_hint.set_visibility(missing)

    def refresh_model_state(*_: Any) -> None:
        update_claude()
        refresh_effort()
        refresh_vision()
        refresh_model_hint()

    def fill_static_choices() -> None:
        name = current_provider()
        if not static_choice_provider(name):
            return
        choices = choice_options(name, form_settings(), state["creds"])
        if not choices:
            return
        options, recommended, vision = choices
        state["vision"] = vision
        keep = model_select.value if model_select.value in options else None
        if keep is None and not str(model_text.value or "").strip():
            keep = recommended
        model_select.set_options(options, value=keep)

    def provider_changed(*_: Any) -> None:
        name = current_provider()
        api_key.value = ""
        state["infos"].clear()
        state["vision"] = {}
        model_select.set_options({})
        model_text.value = ""
        fill_static_choices()
        fallback = ""
        if not static_choice_provider(name):
            # Known default without a request: Ollama's local default or the configured default_models fallback
            # ("" when unknown).  OpenAI / OpenRouter ask their live list below, off the UI thread.
            fallback = provider_default_model(name, form_settings())
            model_text.value = fallback
        refresh_credentials()
        refresh_model_state()
        refresh_apply_mode()
        refresh_notice()
        if name in ("openai", "openrouter"):

            async def _live_default() -> None:
                value = await resolve_provider_default(
                    name,
                    form_settings(),
                    state["creds"],
                    provider_factory=get_provider,
                )
                if current_provider() != name:
                    return  # the user switched again while loading
                if current_model() and current_model() != fallback:
                    return  # the user already typed / chose a model
                if value and value != current_model():
                    model_text.value = value
                    refresh_model_state()
                    refresh_notice()

            ui.timer(0, _live_default, once=True)

    def refresh_auto_note() -> None:
        auto_note.set_visibility(str(apply_mode_select.value or "") == "auto")

    def refresh_apply_mode() -> None:
        if state["apply_mode_stored"] or state["apply_mode_touched"]:
            return
        target = effective_apply_mode(form_settings(), project.get("apply_mode"))
        if apply_mode_select.value != target:
            state["apply_mode_syncing"] = True
            try:
                apply_mode_select.value = target
            finally:
                state["apply_mode_syncing"] = False
            refresh_auto_note()

    def apply_mode_changed(*_: Any) -> None:
        if not state["apply_mode_syncing"]:
            state["apply_mode_touched"] = True
        refresh_auto_note()

    async def load_models() -> None:
        name = current_provider()
        try:
            adapter = get_provider(name, form_settings(), form_creds())
            models = await run.io_bound(adapter.list_models)
        except Exception as error:  # noqa: BLE001 - redacted notification, no stack trace
            ui.notify(
                t("assistant.model_picker.failed", detail=ai_creds.redact(error)),
                type="negative",
            )
            return
        if name != current_provider():
            return
        models = list(models or [])
        update_claude()
        infos = {info.id: info for info in models if getattr(info, "id", "")}
        state["infos"] = infos
        choices = choice_options(name, form_settings(), state["creds"], models)
        if choices is not None and choices[0]:
            options, recommended, vision = choices
        else:
            rows = model_choices(name, form_settings(), state["creds"], models=models)
            options = {
                str(row["id"]): str(row.get("label") or row["id"])
                for row in rows
                if row.get("id")
            }
            recommended = next(
                (str(row["id"]) for row in rows if row.get("recommended")), None
            )
            vision = {}
            for row in rows:
                flag = next(
                    (
                        row[key]
                        for key in ("vision", "supports_images", "images")
                        if key in row
                    ),
                    None,
                )
                if row.get("id"):
                    vision[str(row["id"])] = None if flag is None else bool(flag)
        state["vision"] = vision
        options = mark_blind_models(options, vision, infos)
        keep = model_select.value if model_select.value in options else None
        if keep is None and recommended and not current_model():
            keep = recommended  # nothing chosen yet: preselect the recommendation
        model_select.set_options(options, value=keep)
        if not options:
            ui.notify(t("assistant.model_picker.no_models"), type="warning")
        refresh_model_state()

    async def test_other_connection() -> None:
        try:
            adapter = get_provider("other", form_settings(), form_creds())
            adapter.timeout = LIVE_MODEL_TIMEOUT_S
            result = await run.io_bound(adapter.test_connection, None)
            ui.notify(result.message, type="positive" if result.ok else "negative")
        except (ValueError, ProviderError) as error:
            ui.notify(str(error), type="negative")

    # --------------------------------------------------------------------------------------------- layout
    with (
        ui.dialog().props("persistent") as dialog,
        ui.card().classes("w-[46rem] max-w-full gap-3").mark("model-picker-dialog"),
    ):
        ui.label(t("assistant.model_picker.title")).classes("text-lg font-medium")
        ui.label(t("assistant.model_picker.intro")).classes("text-sm sam-muted")

        provider_select = (
            ui.select(
                provider_options(),
                label=t("assistant.model_picker.provider"),
                value=provider,
            )
            .classes("min-w-[16rem]")
            .mark("model-picker-provider")
        )

        other_box, other_values = other_endpoint_fields(saved)
        with other_box:
            ui.button(t("assistant.settings.test_button"), on_click=test_other_connection).props("outline no-caps").mark("other-test-connection")

        with (
            ui.row()
            .classes(
                "items-center gap-2 w-full no-wrap rounded border border-warning p-2"
            )
            .mark("model-picker-notice") as notice_row
        ):
            ui.icon("build_circle").classes("text-warning")
            notice_text = (
                ui.label("").classes("text-sm").mark("model-picker-notice-text")
            )
            ui.link(t("assistant.model_picker.provider_setup"), "/settings").mark(
                "model-picker-notice-setup"
            )
        notice_row.set_visibility(False)

        with ui.row().classes("items-end gap-2 w-full"):
            model_select = (
                ui.select(
                    {model: model} if model else {},
                    label=t("assistant.model_picker.model"),
                    value=model or None,
                    with_input=True,
                )
                .classes("min-w-[22rem] flex-1")
                .mark("model-picker-model")
            )
            ui.button(
                t("assistant.model_picker.load_models"), on_click=load_models
            ).props("outline no-caps").mark("model-picker-load-models")
        model_text = (
            ui.input(t("assistant.model_picker.model_text"), value="")
            .classes("w-full max-w-[32rem]")
            .mark("model-picker-model-text")
        )
        update_claude = claude_controls(provider_select, model_select, model_text, saved, lambda: state["creds"], refresh_model_state)
        model_hint = (
            ui.label("").classes("text-sm text-warning").mark("model-picker-model-hint")
        )
        model_hint.set_visibility(False)

        with (
            ui.column()
            .classes("w-full gap-1")
            .mark("model-picker-effort-box") as effort_box
        ):
            effort_select = (
                ui.select({}, label=t("assistant.model_picker.effort"))
                .classes("min-w-[16rem]")
                .mark("model-picker-effort")
            )

        with ui.column().classes("w-full gap-1"):
            chat_photos_switch = ui.switch(
                t("assistant.model_picker.chat_photos"), value=chat_photos
            ).mark("model-picker-chat-photos")
            chat_hint = (
                ui.label(t("assistant.model_picker.chat_photos_off"))
                .classes("text-sm text-warning")
                .mark("model-picker-chat-photos-hint")
            )

        with ui.column().classes("w-full gap-1"):
            apply_mode_select = (
                ui.select(
                    apply_mode_options(),
                    label=t("assistant.model_picker.apply_mode"),
                    value=apply_mode,
                )
                .classes("min-w-[16rem]")
                .mark("model-picker-apply-mode")
            )
            auto_note = (
                ui.label(t("assistant.model_picker.apply_auto_note"))
                .classes("text-sm sam-muted")
                .mark("model-picker-apply-auto-note")
            )
        focus_field = FocusField(_class_set(project_dir), project_focus.load(project_dir)) if project_dir is not None else None

        # credentials: written globally, never into the project
        oauth = oauth_helpers()
        with (
            ui.column()
            .classes("w-full gap-1")
            .mark("model-picker-oauth-box") as oauth_box
        ):
            oauth_status = (
                ui.label("").classes("text-sm").mark("model-picker-oauth-status")
            )
            with ui.row().classes("items-center gap-2 w-full"):
                oauth_token = (
                    ui.input(t("assistant.model_picker.oauth_token"))
                    .props("type=password autocomplete=off")
                    .classes("min-w-[24rem]")
                    .mark("model-picker-oauth-token")
                )
                oauth_save_button = (
                    ui.button(t("assistant.model_picker.oauth_save"))
                    .props("outline no-caps")
                    .mark("model-picker-oauth-save")
                )
                oauth_clear_button = (
                    ui.button(t("assistant.model_picker.oauth_clear"))
                    .props("outline color=negative no-caps")
                    .mark("model-picker-oauth-clear")
                )

        with (
            ui.column().classes("w-full gap-1").mark("model-picker-api-box") as api_box
        ):
            api_status = ui.label("").classes("text-sm").mark("model-picker-api-status")
            with ui.row().classes("items-center gap-2 w-full"):
                api_key = (
                    ui.input(
                        t("assistant.model_picker.api_key"),
                        placeholder=t("assistant.model_picker.api_key_hint"),
                    )
                    .props("type=password autocomplete=off")
                    .classes("min-w-[24rem]")
                    .mark("model-picker-api-key")
                )
                api_save_button = (
                    ui.button(t("assistant.model_picker.save"))
                    .props("outline no-caps")
                    .mark("model-picker-api-save")
                )
                api_delete_button = (
                    ui.button(t("assistant.settings.delete_key"))
                    .props("outline color=negative no-caps")
                    .mark("model-picker-api-delete")
                )

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button(t("assistant.model_picker.cancel"), on_click=dialog.close).props(
                "flat"
            ).mark("model-picker-cancel")
            ui.button(t("assistant.model_picker.save"), on_click=lambda: save()).mark(
                "model-picker-save"
            )

    # --------------------------------------------------------------------------------------------- behaviour

    def uses_api_key(name: str) -> bool:
        return name in CLOUD_PROVIDERS and name != CLAUDE_CODE and name in KEY_FIELDS

    def refresh_oauth_status() -> None:
        if oauth is None:
            return
        stored = bool(oauth[2]())
        oauth_status.set_text(
            t("ai_review.settings.oauth_saved")
            if stored
            else t("ai_review.settings.oauth_missing")
        )
        oauth_clear_button.set_enabled(stored)

    def refresh_key_status(name: str) -> None:
        if not uses_api_key(name):
            return
        masked = ai_creds.masked_ai_credentials()[KEY_FIELDS[name]]
        api_status.set_text(
            t("assistant.settings.key_stored", masked=masked)
            if masked
            else t("assistant.settings.key_missing")
        )
        api_delete_button.set_enabled(bool(masked))

    def refresh_credentials() -> None:
        name = current_provider()
        other_box.set_visibility(name == "other")
        oauth_box.set_visibility(name == CLAUDE_CODE and oauth is not None)
        api_box.set_visibility(uses_api_key(name))
        if name == CLAUDE_CODE:
            refresh_oauth_status()
        elif uses_api_key(name):
            refresh_key_status(name)

    def refresh_notice() -> None:
        name = current_provider()
        key = provider_notice(name, form_settings(), state["creds"])
        if not key:
            notice_row.set_visibility(False)
            return
        notice_text.set_text(t(key, provider=provider_display(name)))
        notice_row.set_visibility(True)

    def save_oauth() -> None:
        if oauth is None:
            return
        typed = str(oauth_token.value or "").strip()
        oauth_token.value = ""
        if not typed:
            ui.notify(t("ai_review.settings.oauth_empty"), type="warning")
            return
        try:
            oauth[0](typed)
        except Exception as error:  # noqa: BLE001 - never echo the token
            ui.notify(ai_creds.redact(error, [typed]), type="negative")
            return
        state["creds"] = ai_creds.load_ai_credentials()
        refresh_oauth_status()
        refresh_notice()
        ui.notify(t("ai_review.settings.oauth_saved"), type="positive")

    def clear_oauth() -> None:
        if oauth is None:
            return
        oauth[1]()
        state["creds"] = ai_creds.load_ai_credentials()
        refresh_oauth_status()
        refresh_notice()
        ui.notify(t("ai_review.settings.oauth_cleared"))

    def save_api_key() -> None:
        name = current_provider()
        if not uses_api_key(name):
            return
        typed = str(api_key.value or "").strip()
        if not typed:
            ui.notify(t("assistant.settings.key_missing"), type="warning")
            return
        ai_creds.save_ai_credentials({KEY_FIELDS[name]: typed})
        api_key.value = ""
        state["creds"] = ai_creds.load_ai_credentials()
        refresh_key_status(name)
        refresh_notice()
        ui.notify(
            t(
                "assistant.settings.key_stored",
                masked=ai_creds.masked_ai_credentials()[KEY_FIELDS[name]],
            ),
            type="positive",
        )

    def delete_api_key() -> None:
        name = current_provider()
        if not uses_api_key(name):
            return
        if ai_creds.delete_ai_key(name):
            state["creds"] = ai_creds.load_ai_credentials()
            refresh_key_status(name)
            refresh_notice()
            ui.notify(t("assistant.settings.key_deleted"))

    def save() -> None:
        try:
            name = current_provider()
            model_name = current_model()
            selected_effort = (
                normalize_effort(effort_select.value) if effort_box.visible else ""
            )
            photos = bool(chat_photos_switch.value)
            mode = (
                normalize_apply_mode(apply_mode_select.value)
                if (state["apply_mode_touched"] or bool(project_mode))
                else ""
            )
        except Exception as error:  # noqa: BLE001
            ui.notify(ai_creds.redact(error), type="negative")
            return

        def commit() -> None:
            try:
                if name == "other":
                    global_settings = replace(state["settings"], other_model=model_name, **other_values())
                    save_settings(global_settings)
                    if api_key.value:
                        ai_creds.save_ai_credentials({KEY_FIELDS["other"]: api_key.value})
                save_project_ai(
                    project_dir,
                    provider=name,
                    model=model_name,
                    effort=selected_effort,
                    chat_photos=photos,
                    apply_mode=mode,
                )
                if focus_field is not None:
                    project_focus.save(project_dir, focus_field.value())
            except Exception as error:  # noqa: BLE001 - the dialog stays usable
                ui.notify(ai_creds.redact(error), type="negative")
                return
            ui.notify(t("assistant.model_picker.saved"))
            dialog.close()
            if on_saved is not None:
                try:
                    on_saved()
                except Exception as error:  # noqa: BLE001 - the caller's refresh is best effort
                    LOGGER.warning(
                        "AI model saved but refresh failed (%s)", type(error).__name__
                    )

        if name == "other":
            try:
                get_provider(name, form_settings(), form_creds())
            except (ValueError, ProviderError) as error:
                ui.notify(str(error), type="negative")
                return
        if form_settings().is_cloud and not bool(
            getattr(state["settings"], "privacy_ack_cloud", False)
        ):
            open_privacy(commit)
            return
        commit()

    def open_privacy(commit: Callable[[], None]) -> None:
        with (
            ui.dialog().props("persistent") as privacy,
            ui.card()
            .classes("w-[34rem] max-w-full gap-3")
            .mark("assistant-privacy-dialog"),
        ):
            ui.label(t("assistant.settings.privacy.title")).classes(
                "text-lg font-medium"
            )
            ui.label(t("assistant.settings.privacy.body")).classes("text-sm")

            def confirm() -> None:
                try:
                    state["settings"] = replace(
                        state["settings"], privacy_ack_cloud=True
                    )
                    save_settings(state["settings"])
                except Exception as error:  # noqa: BLE001
                    ui.notify(ai_creds.redact(error), type="negative")
                    return
                privacy.close()
                commit()

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button(
                    t("assistant.settings.privacy.cancel"), on_click=privacy.close
                ).props("flat").mark("assistant-privacy-cancel")
                ui.button(
                    t("assistant.settings.privacy.confirm"), on_click=confirm
                ).mark("assistant-privacy-confirm")
        privacy.open()

    provider_select.on_value_change(provider_changed)
    model_select.on_value_change(refresh_model_state)
    model_text.on_value_change(refresh_model_state)
    update_effort = bind_effort(effort_select, provider, effort)
    apply_mode_select.on_value_change(apply_mode_changed)
    oauth_save_button.on_click(save_oauth)
    oauth_clear_button.on_click(clear_oauth)
    api_save_button.on_click(save_api_key)
    api_delete_button.on_click(delete_api_key)

    fill_static_choices()
    refresh_credentials()
    refresh_model_state()
    refresh_auto_note()
    refresh_notice()
    dialog.open()


__all__ = [
    "PROJECT_FILENAME",
    "apply_mode_options",
    "effective_apply_mode",
    "effort_options",
    "open_model_picker",
    "project_ai",
    "provider_notice",
    "resolve_provider_default",
    "save_project_ai",
]
