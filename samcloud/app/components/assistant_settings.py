# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Settings card of the optional AI assistant: provider, server address / API key, model, cost limits, full control,
connection test.

Full control (``full_control``): the switch shows the effective value; while the user has not chosen, it follows the
provider default (on for Claude / OpenAI / OpenRouter, off for Ollama) and nothing explicit is stored; a click stores the
explicit choice, which a later provider change never overwrites ("Use the default" goes back to the provider default).

Nothing is written when the page is only opened; "Save" writes ``ai_settings.yaml`` and ``ai_credentials.yaml`` in the
user config directory (never a repository file). Stored keys are only ever shown masked.

Automatic AI review (``auto_review``, on by default): the switch "KI-Prüfung bei DXF/IFC-Erstellung" plus turns and time
limit of the review; the DXF/IFC jobs read them from the same user file. Provider "Claude (Abo)" (``claude_code``) has no
API key: an optional subscription token from ``claude setup-token`` (saved / removed with its own buttons, never shown,
only "Token gespeichert"), else the login of the ``claude`` program; the connection test says which one is used. The
model select lists :func:`samcloud.assistant.settings.model_choices` (best first, the recommended one marked).

Self-improving review (``knowledge_enabled``, on by default): the block of
:func:`samcloud.app.components.assistant_knowledge.render_knowledge_box` shows what was learned (lessons, helper
scripts, the score trend), the switch "learn from every run", the button "In Repo übernehmen / Export to repo" and the
list of the user's own chat wishes.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from nicegui import run, ui

from samcloud.app.i18n import has_translation, t
from samcloud.assistant import credentials as ai_creds
from samcloud.assistant.costs import describe_price, price_for
from samcloud.assistant.providers import (
    ConnectionResult,
    ModelInfo,
    ProviderError,
    get_provider,
)
from samcloud.assistant.providers.ollama import (
    model_warnings,
    rank_models,
    recommended_model,
)
from samcloud.assistant.settings import (
    AUTO_OPUS,
    CLAUDE_PROVIDERS,
    CLOUD_PROVIDERS,
    DEFAULT_PROVIDER,
    NO_IMAGES_SUFFIX,
    OLLAMA_DEFAULT_MODEL,
    OLLAMA_NUM_CTX_AUTO,
    PROVIDERS,
    AssistantSettings,
    answer_provider_question,
    effective_full_control,
    newest_opus,
    is_active,
    load_settings,
    provider_question,
    normalize_apply_mode,
    normalize_effort,
    normalize_num_ctx,
    provider_default_model,
    save_settings,
)

LOGGER = logging.getLogger(__name__)

NUM_CTX_CHOICES: tuple[int, ...] = (8192, 16384, 32768, 65536, 131072)


CLAUDE_CODE = "claude_code"
OLLAMA_RECOMMENDED = OLLAMA_DEFAULT_MODEL
"""Recommended local model (sees photos) when the model list names none (smtek/Qwen3.8-27B:Q3_K_XL)."""


def provider_display(name: str) -> str:
    """Display name of a provider ("Claude (Abo)" for ``claude_code``, "Claude (API-Key)" for ``anthropic``)."""
    for key in (f"ai_review.provider.{name}", f"assistant.settings.provider.{name}"):
        if has_translation(key):
            return t(key)
    return name


def provider_options() -> dict[str, str]:
    """Select options in UI order (Ollama first)."""
    return {name: provider_display(name) for name in PROVIDERS}


def oauth_helpers() -> tuple[Any, Any, Any] | None:
    """``(set, clear, has)`` of the Claude subscription token in :mod:`samcloud.assistant.credentials`; None when the
    installed assistant has no such helpers (the token field is then hidden)."""
    setter = getattr(ai_creds, "set_claude_oauth_token", None)
    clearer = getattr(ai_creds, "clear_claude_oauth_token", None)
    checker = getattr(ai_creds, "has_claude_oauth_token", None)
    if not (callable(setter) and callable(clearer) and callable(checker)):
        return None
    return setter, clearer, checker


def choice_options(
    provider_name: str,
    settings: Any,
    creds: dict[str, Any],
    models: list[ModelInfo] | None = None,
) -> tuple[dict[str, str], str | None, dict[str, bool | None]] | None:
    """``({id: label}, recommended id, {id: can see images})`` from :func:`samcloud.assistant.settings.model_choices`
    (best first; the recommended label ends with " (empfohlen)" / " (recommended)"; the image flag is None when
    unknown); None when that function is unavailable or fails."""
    try:
        from samcloud.assistant.settings import model_choices
    except Exception:  # noqa: BLE001 - older assistant: the plain model list is used
        return None
    try:
        rows = (
            model_choices(provider_name, settings, creds, models=models)
            if models is not None
            else model_choices(provider_name, settings, creds)
        )
    except Exception:  # noqa: BLE001
        return None
    options = {
        str(row["id"]): str(row.get("label") or row["id"])
        for row in rows
        if row.get("id")
    }
    recommended = next((str(row["id"]) for row in rows if row.get("recommended")), None)
    vision: dict[str, bool | None] = {}
    for row in rows:
        if not row.get("id"):
            continue
        flag = next(
            (row[key] for key in ("vision", "supports_images", "images") if key in row),
            None,
        )
        vision[str(row["id"])] = None if flag is None else bool(flag)
    return options, recommended, vision


def mark_blind_models(
    options: dict[str, str], vision: dict[str, bool | None], infos: dict[str, ModelInfo]
) -> dict[str, str]:
    """Labels of models that cannot look at photos end with " (ohne Bilder)" / " (no images)" (every provider)."""
    suffix = t("ai_review.settings.no_images_suffix")
    # the model list already says "Bilder: nein (ohne Bildverständnis)" (settings.NO_IMAGES_SUFFIX): never twice
    known = [suffix.strip(), *(text.strip(" ·") for text in NO_IMAGES_SUFFIX.values())]
    marked: dict[str, str] = {}
    for key, label in options.items():
        blind = model_sees_images(key, vision, infos.get(key)) is False
        marked[key] = (
            f"{label}{suffix}"
            if blind and not any(text and text in label for text in known)
            else label
        )
    return marked


def model_sees_images(
    model: str, vision: dict[str, bool | None], info: ModelInfo | None
) -> bool | None:
    """Whether ``model`` can look at photos: the model list's flag, else the provider's model info; None when unknown."""
    flag = vision.get(model)
    if flag is not None:
        return flag
    if info is not None and info.supports_images is not None:
        return bool(info.supports_images)
    return None


def provider_setup_hint(settings: Any, creds: dict[str, Any]) -> str | None:
    """What is missing for the chosen provider / model ("Modell fehlt: `ollama pull qwen3.5:27b`", "claude CLI fehlt",
    "API-Key fehlt"); None when ready or unknown. May ask the local server, so callers run it off the UI thread."""
    from samcloud.dxf.ai_review import setup_hint

    return setup_hint(settings, creds)


def provider_question_card(on_switch: Callable[[AssistantSettings], None]) -> None:
    """Asks a user whose Ollama setting stems from the former default once: switch to the Claude subscription or stay.
    Nothing is drawn when there is nothing to ask.  ``on_switch`` gets the stored settings after a switch."""
    if not provider_question():
        return
    with ui.card().classes("w-full gap-2 border border-warning").mark("provider-question") as card:
        ui.label(t("assistant.settings.provider_question.title")).classes("text-base font-medium")
        ui.label(t("assistant.settings.provider_question.body")).classes("text-sm")

        def store(switch: bool, consent: bool = False) -> None:
            try:
                settings = answer_provider_question(switch, consent=consent)
            except (OSError, ValueError) as error:
                ui.notify(ai_creds.redact(error), type="negative")
                return
            card.set_visibility(False)
            ui.notify(t("assistant.settings.provider_question.switched") if switch else t("assistant.settings.provider_question.stayed"), type="positive")
            if switch:
                on_switch(settings)

        def switch() -> None:
            if load_settings().privacy_ack_cloud:
                store(True)
                return
            with ui.dialog().props("persistent") as dialog, ui.card().classes("w-[34rem] max-w-full gap-3"):
                ui.label(t("assistant.settings.privacy.title")).classes("text-lg font-medium")
                ui.label(t("assistant.settings.privacy.body")).classes("text-sm")
                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button(t("assistant.settings.privacy.cancel"), on_click=dialog.close).props("flat")
                    ui.button(t("assistant.settings.privacy.confirm"),
                              on_click=lambda: (dialog.close(), store(True, consent=True))).mark("provider-question-consent")
            dialog.open()

        with ui.row().classes("gap-2"):
            ui.button(t("assistant.settings.provider_question.switch"), on_click=switch).props("no-caps").mark("provider-question-switch")
            ui.button(t("assistant.settings.provider_question.stay"), on_click=lambda: store(False)).props(
                "outline no-caps").mark("provider-question-stay")


def account_line(settings: Callable[[], Any]) -> Callable[[], Any]:
    """A line with the account the claude program is logged in with, how long that login is valid and how to change it.
    Only on the screen: the account goes into no log, report or shared page.  Returns the coroutine that fills it."""
    with ui.column().classes("w-full gap-0"):
        shown = ui.label("").classes("text-sm").mark("claude-account")
        ui.label(t("assistant.settings.account.change")).classes("text-sm sam-muted").mark("claude-account-change")

    async def refresh() -> None:
        from samcloud.assistant.providers import claude_code

        shown.set_text(t("assistant.settings.account.checking"))
        account = await run.io_bound(claude_code.cli_account, settings())
        if shown.is_deleted:
            return
        if not account:
            shown.set_text(t("assistant.settings.account.unknown"))
        elif not account["logged_in"]:
            shown.set_text(t("assistant.settings.account.none"))
        else:
            who = " · ".join(part for part in (account["email"], account["organisation"], account["plan"]) if part)
            until = account["until"].strftime("%d.%m.%Y %H:%M") if account["until"] else "?"
            shown.set_text(t("assistant.settings.account.signed_in", who=who or "?", until=until))

    return refresh


def static_choice_provider(provider_name: str) -> bool:
    """Providers that can display a full selection before discovery finishes."""
    return provider_name in CLAUDE_PROVIDERS


def claude_controls(provider: Any, select: Any, text: Any, settings: AssistantSettings,
                    stored_creds: Callable[[], dict[str, Any]], refresh: Callable[[], None]) -> Callable[..., str]:
    """Shared automatic selection, migration action and price warning in all three forms."""
    def switch() -> None:
        text.value = ""
        select.value = AUTO_OPUS

    with ui.row().classes("items-center gap-2") as fixed:
        ui.label(t("assistant.model_picker.fixed_claude")).classes("text-sm")
        ui.button(t("assistant.model_picker.switch_auto"), on_click=switch).props("outline no-caps").mark("switch-auto-opus")
    warning = ui.label("").classes("text-sm text-warning").mark("claude-model-warning")
    stale_cli = False

    def update(models: list[ModelInfo] | None = None) -> str:
        nonlocal stale_cli
        name = provider.value
        model = str(text.value or "").strip() or select.value
        auto = name in CLAUDE_PROVIDERS and model == AUTO_OPUS
        fixed.set_visibility(name in CLAUDE_PROVIDERS and bool(model) and not auto)
        if models is not None and name == CLAUDE_CODE:
            stale_cli = not any(getattr(info, "alias", None) == "opus" for info in models)
        resolved = newest_opus(name) if auto else model
        message = ""
        if name == "anthropic" and resolved and price_for(resolved, replace(settings, provider=name)) is None:
            message = t("assistant.model_picker.unknown_cost")
        elif name == CLAUDE_CODE and auto and stale_cli:
            message = t("assistant.model_picker.update_cli")
        warning.set_text(message)
        warning.set_visibility(bool(message))
        return resolved

    async def discover() -> None:
        name = provider.value
        if name not in CLAUDE_PROVIDERS:
            return
        candidate = replace(settings, provider=name, model=select.value or "")
        stored = stored_creds()
        try:
            adapter = get_provider(name, candidate, stored)
            adapter.timeout = 5.0
            models = await run.io_bound(adapter.list_models)
        except Exception:  # The cached selection stays available offline.
            return
        if provider.value != name:
            return
        choices = choice_options(name, replace(candidate, model=select.value or ""), stored, models)
        if choices:
            select.set_options(choices[0], value=select.value)
            update(models)
            refresh()

    select.on("popup-show", discover)
    update()
    return update


def _settings_with(settings: Any, **values: Any) -> Any:
    """``dataclasses.replace`` with the fields the installed settings class knows."""
    from dataclasses import fields as dataclass_fields

    known = {item.name for item in dataclass_fields(settings)}
    return replace(
        settings, **{name: value for name, value in values.items() if name in known}
    )


def num_ctx_options(current: str | None = None) -> dict[str, str]:
    """Options of the Ollama context-window select (``"auto"`` first; a stored custom value is kept)."""
    options = {OLLAMA_NUM_CTX_AUTO: t("assistant.settings.num_ctx_auto")}
    values = list(NUM_CTX_CHOICES)
    custom = normalize_num_ctx(current)
    if custom != OLLAMA_NUM_CTX_AUTO and int(custom) not in values:
        values = sorted([*values, int(custom)])
    for value in values:
        options[str(value)] = t(
            "assistant.settings.num_ctx_value",
            tokens=f"{value:,}".replace(",", "\u2009"),
        )
    return options


def model_label(info: ModelInfo, recommended: str | None = None) -> str:
    """Select label of a model: id, context window, size, cloud / recommended marks."""
    parts = [info.id]
    if info.context_length:
        parts.append(
            t(
                "assistant.settings.model_context",
                k=int(round(info.context_length / 1024)),
            )
        )
    if info.size_bytes and not info.remote:
        parts.append(f"{info.size_bytes / 1e9:.1f} GB")
    if info.remote:
        parts.append(t("assistant.settings.model_remote"))
    if recommended and info.id == recommended:
        parts.append(t("assistant.settings.model_recommended"))
    return " \u00b7 ".join(parts)


def warning_text(info: ModelInfo | None, provider_name: str) -> str:
    """Warnings for the chosen model (no / unknown tool support, small context window, Ollama cloud model)."""
    codes = model_warnings(info)
    if provider_name != "ollama":
        codes = [code for code in codes if code in ("no_tools", "small_context")]
    return " ".join(t(f"assistant.settings.model_warning.{code}") for code in codes)


def _number(value: Any) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def other_endpoint_fields(settings: AssistantSettings):
    """Endpoint settings shared by the global settings card and the project model picker."""
    with ui.column().classes("w-full gap-2").mark("other-endpoint") as box:
        url = ui.input(t("settings.other_endpoint.url"), value=settings.other_base_url).classes("w-full").mark("other-base-url")
        kind = ui.select({"openai": "OpenAI", "anthropic": "Anthropic"}, label=t("settings.other_endpoint.kind"),
                         value=settings.other_api_kind).mark("other-api-kind")
        context = ui.number(t("settings.other_endpoint.context"), value=settings.other_context_window,
                            min=0, step=1, format="%d").classes("w-full").mark("other-context-window")
        ui.label(t("settings.other_endpoint.key_hint")).classes("text-sm sam-muted")

    def values():
        return dict(other_base_url=str(url.value or "").strip(), other_api_kind=kind.value,
                    other_context_window=int(context.value or 0))

    return box, values


def render_assistant_settings_card(project_dir: Path | str | None = None) -> None:
    """The "KI-Assistent / AI assistant" card of the settings page.

    With an active project the provider / model come from the project-effective AI choice (the same source the
    DXF/IFC assistant uses) and "Save" writes that choice into the project; everything else stays global.
    """
    saved = load_settings()
    effective = saved
    if project_dir is not None:
        try:
            from samcloud.dxf import ai_review

            effective = ai_review.resolve_settings(project_dir=project_dir) or saved
        except Exception:  # noqa: BLE001 - fall back to the global settings
            effective = saved
    initial_provider = str(getattr(effective, "provider", "") or saved.provider)
    # With a project active, never fill a missing project model from another provider's global model:
    # resolve_settings already falls back per field, and a project override always carries its own provider.
    initial_model = (
        str(getattr(effective, "model", "") or "")
        if project_dir is not None
        else str(getattr(effective, "model", "") or saved.model)
    )
    if initial_provider == "other" and not initial_model:
        initial_model = saved.other_model
    stored = ai_creds.load_ai_credentials()
    infos: dict[str, ModelInfo] = {}
    form: dict[str, Any] = {"settings": saved, "creds": stored}

    with ui.card().classes("w-full gap-2").mark("assistant-settings-card"):
        ui.label(t("assistant.settings.title")).classes("text-lg font-medium")
        ui.label(t("assistant.settings.intro")).classes("text-sm sam-muted")
        question = ui.column().classes("w-full")
        enabled = ui.switch(t("assistant.settings.enabled"), value=saved.enabled).mark(
            "assistant-enabled"
        )
        has_review = hasattr(saved, "auto_review")
        with (
            ui.column()
            .classes("w-full gap-1")
            .mark("assistant-review-box") as review_box
        ):
            auto_review = ui.switch(
                t("ai_review.settings.auto_review"),
                value=bool(getattr(saved, "auto_review", True)),
            ).mark("assistant-auto-review")
            ui.label(t("ai_review.settings.auto_review_hint")).classes(
                "text-sm sam-muted"
            ).mark("assistant-auto-review-hint")
            co_decide = ui.checkbox(
                t("ai_review.settings.co_decide"),
                value=bool(getattr(saved, "co_decide", True)),
            ).mark("assistant-co-decide")
            co_decide.tooltip(t("ai_review.settings.co_decide_hint"))
            with ui.row().classes("gap-2"):
                review_turns = (
                    ui.number(
                        t("ai_review.settings.max_turns"),
                        value=int(getattr(saved, "review_max_turns", 4) or 4),
                        min=1,
                        max=20,
                        step=1,
                        format="%d",
                    )
                    .classes("w-56")
                    .mark("assistant-review-turns")
                )
                review_timeout = (
                    ui.number(
                        t("ai_review.settings.timeout"),
                        value=int(float(getattr(saved, "review_timeout_s", 0) or 0)),
                        min=0,
                        step=60,
                        format="%d",
                    )
                    .classes("w-64")
                    .mark("assistant-review-timeout")
                )
            ui.label(t("ai_review.settings.timeout_hint")).classes(
                "text-sm sam-muted"
            ).mark("assistant-review-timeout-hint")
            has_per_object = hasattr(saved, "review_seconds_per_object")
            with (
                ui.column()
                .classes("w-full gap-1")
                .mark("assistant-review-per-object-box") as per_object_box
            ):
                review_per_object = (
                    ui.number(
                        t("ai_review.settings.per_object"),
                        value=float(
                            getattr(saved, "review_seconds_per_object", 0) or 0
                        ),
                        min=0,
                        step=5,
                        format="%g",
                    )
                    .classes("w-64")
                    .mark("assistant-review-per-object")
                )
                ui.label(t("ai_review.settings.per_object_hint")).classes(
                    "text-sm sam-muted"
                ).mark("assistant-review-per-object-hint")
            per_object_box.set_visibility(has_per_object)
        review_box.set_visibility(has_review)
        # self-improving review: what was learned, the learning switch, the export into the repository, the user's wishes
        has_knowledge = hasattr(saved, "knowledge_enabled")
        knowledge_switch: Any = None
        if has_knowledge:
            from samcloud.app.components.assistant_knowledge import render_knowledge_box

            knowledge_switch = render_knowledge_box(saved)
        provider = (
            ui.select(
                provider_options(),
                label=t("assistant.settings.provider_label"),
                value=initial_provider,
            )
            .classes("min-w-[16rem]")
            .mark("assistant-provider")
        )

        other_box, other_values = other_endpoint_fields(saved)
        with (
            ui.column()
            .classes("w-full gap-1")
            .mark("assistant-ollama-box") as ollama_box
        ):
            ollama_url = (
                ui.input(t("assistant.settings.ollama_url"), value=stored["ollama_url"])
                .classes("w-full max-w-[32rem]")
                .mark("assistant-ollama-url")
            )
            ui.label(t("assistant.settings.ollama_hint")).classes(
                "text-sm sam-muted"
            ).mark("assistant-ollama-hint")
            ollama_ctx = (
                ui.select(
                    num_ctx_options(saved.ollama_num_ctx),
                    label=t("assistant.settings.num_ctx"),
                    value=normalize_num_ctx(saved.ollama_num_ctx),
                )
                .classes("min-w-[16rem]")
                .mark("assistant-ollama-num-ctx")
            )
            ui.label(t("assistant.settings.num_ctx_hint")).classes(
                "text-sm sam-muted"
            ).mark("assistant-num-ctx-hint")

        oauth = oauth_helpers()
        with (
            ui.column()
            .classes("w-full gap-1")
            .mark("assistant-claude-code-box") as claude_code_box
        ):
            ui.label(t("ai_review.settings.claude_code_hint")).classes(
                "text-sm sam-muted"
            ).mark("assistant-claude-code-hint")
            refresh_account = account_line(lambda: form["settings"])
            with (
                ui.column()
                .classes("w-full gap-1")
                .mark("assistant-oauth-box") as oauth_box
            ):
                oauth_status = (
                    ui.label("").classes("text-sm").mark("assistant-oauth-status")
                )
                with ui.row().classes("items-center gap-2 w-full"):
                    oauth_token = (
                        ui.input(t("ai_review.settings.oauth_token"))
                        .props("type=password autocomplete=off")
                        .classes("min-w-[24rem]")
                        .mark("assistant-oauth-token")
                    )
                    oauth_save = (
                        ui.button(t("ai_review.settings.oauth_save"))
                        .props("outline no-caps")
                        .mark("assistant-oauth-save")
                    )
                    oauth_clear = (
                        ui.button(t("ai_review.settings.oauth_clear"))
                        .props("outline color=negative no-caps")
                        .mark("assistant-oauth-clear")
                    )
                ui.label(t("ai_review.settings.oauth_hint")).classes(
                    "text-sm sam-muted"
                ).mark("assistant-oauth-hint")
            oauth_box.set_visibility(oauth is not None)

        with (
            ui.column().classes("w-full gap-1").mark("assistant-cloud-box") as cloud_box
        ):
            with (
                ui.column().classes("w-full gap-1").mark("assistant-key-box") as key_box
            ):
                key_status = (
                    ui.label("").classes("text-sm").mark("assistant-key-status")
                )
                with ui.row().classes("items-center gap-2 w-full"):
                    api_key = (
                        ui.input(
                            t("assistant.settings.api_key"),
                            placeholder=t("assistant.settings.api_key_hint"),
                        )
                        .props("type=password autocomplete=off")
                        .classes("min-w-[20rem]")
                        .mark("assistant-api-key")
                    )
                    delete_key = (
                        ui.button(t("assistant.settings.delete_key"))
                        .props("outline color=negative no-caps")
                        .mark("assistant-delete-key")
                    )
            with ui.row().classes("gap-2"):
                cost_request = (
                    ui.number(
                        t("assistant.settings.cost_request"),
                        value=saved.cost_limit_request_usd,
                        min=0,
                        step=0.1,
                        format="%.2f",
                    )
                    .classes("w-64")
                    .mark("assistant-cost-request")
                )
                cost_day = (
                    ui.number(
                        t("assistant.settings.cost_day"),
                        value=saved.cost_limit_project_day_usd,
                        min=0,
                        step=0.5,
                        format="%.2f",
                    )
                    .classes("w-64")
                    .mark("assistant-cost-day")
                )
            ui.label(t("assistant.settings.cost_hint")).classes("text-sm sam-muted")

        with ui.row().classes("items-center gap-2 w-full"):
            initial_options = {initial_model: initial_model} if initial_model else {}
            model_select = (
                ui.select(
                    initial_options,
                    label=t("assistant.settings.model_select"),
                    value=initial_model or None,
                    with_input=True,
                )
                .classes("min-w-[20rem]")
                .mark("assistant-model-select")
            )
            load_button = (
                ui.button(t("assistant.settings.load_models"))
                .props("outline no-caps")
                .mark("assistant-load-models")
            )
        model_text = (
            ui.input(t("assistant.settings.model_text"), value="")
            .classes("w-full max-w-[32rem]")
            .mark("assistant-model")
        )
        update_claude = claude_controls(
            provider, model_select, model_text, saved, lambda: form["creds"], lambda: refresh_model_capabilities()
        )
        model_hint = (
            ui.label("").classes("text-sm text-warning").mark("assistant-model-hint")
        )
        model_hint.set_visibility(False)
        models_status = ui.label("").classes("text-sm").mark("assistant-models-status")
        model_warning = (
            ui.label("").classes("text-sm text-warning").mark("assistant-model-warning")
        )
        ui.label(t("ai_review.settings.vision_note")).classes("text-sm sam-muted").mark(
            "assistant-vision-note"
        )
        with (
            ui.row()
            .classes(
                "items-center gap-2 w-full no-wrap rounded border border-warning p-2"
            )
            .mark("assistant-setup-box") as setup_box
        ):
            ui.icon("build_circle").classes("text-warning")
            setup_hint_label = (
                ui.label("").classes("text-sm").mark("assistant-setup-hint")
            )
        setup_box.set_visibility(False)
        with (
            ui.row()
            .classes("items-center gap-2 w-full no-wrap")
            .mark("assistant-vision-box") as vision_box
        ):
            vision_hint = (
                ui.label("")
                .classes("text-sm text-warning")
                .mark("assistant-vision-hint")
            )
            use_recommended = (
                ui.button(t("ai_review.settings.use_recommended"))
                .props("outline dense no-caps")
                .mark("assistant-use-recommended")
            )
        price_label = ui.label("").classes("text-sm sam-muted").mark("assistant-price")
        text_only = ui.switch(
            t("assistant.settings.text_only"), value=saved.text_only
        ).mark("assistant-text-only")
        text_state: dict[str, bool] = {
            "user": bool(saved.text_only),
            "forced": False,
        }  # deliberate choice vs forced on
        text_only_hint = (
            ui.label(t("assistant.settings.text_only_forced"))
            .classes("text-sm sam-muted")
            .mark("assistant-text-only-hint")
        )
        full_state: dict[str, Any] = {"explicit": saved.full_control, "syncing": False}
        with ui.column().classes("w-full gap-1").mark("assistant-full-control-box"):
            full_control = ui.switch(
                t("assistant.settings.full_control"),
                value=effective_full_control(saved),
            ).mark("assistant-full-control")
            ui.label(t("assistant.settings.full_control_hint")).classes(
                "text-sm sam-muted"
            ).mark("assistant-full-control-hint")
            with ui.row().classes("items-center gap-2"):
                full_default = (
                    ui.label("")
                    .classes("text-sm sam-muted")
                    .mark("assistant-full-control-default")
                )
                full_reset = (
                    ui.button(t("assistant.settings.full_control_reset"))
                    .props("flat dense no-caps")
                    .mark("assistant-full-control-reset")
                )
        with ui.row().classes("gap-2"):
            test_button = (
                ui.button(t("assistant.settings.test_button"))
                .props("outline no-caps")
                .mark("assistant-test")
            )
            save_button = (
                ui.button(t("assistant.settings.save"))
                .props("no-caps")
                .mark("assistant-save")
            )
        test_result = ui.label("").classes("text-sm").mark("assistant-test-result")
        save_status = ui.label("").classes("text-sm").mark("assistant-save-status")

        # ------------------------------------------------------------------ helpers

        def current_provider() -> str:
            return str(provider.value or DEFAULT_PROVIDER)

        def effective_model() -> str:
            return (
                str(model_text.value or "").strip()
                or str(model_select.value or "").strip()
            )

        def form_settings() -> AssistantSettings:
            base: AssistantSettings = form["settings"]
            settings = replace(
                base,
                enabled=bool(enabled.value),
                provider=current_provider(),
                model=effective_model(),
                # a deliberate "text only" only: the switch forced on for a blind model is no user choice
                text_only=bool(text_only.value) and bool(text_only.enabled),
                cost_limit_request_usd=_number(cost_request.value),
                cost_limit_project_day_usd=_number(cost_day.value),
                ollama_num_ctx=normalize_num_ctx(ollama_ctx.value),
                full_control=full_state["explicit"],
                other_model=effective_model() if current_provider() == "other" else base.other_model,
                **other_values(),
            )
            if has_review:
                settings = _settings_with(
                    settings,
                    auto_review=bool(auto_review.value),
                    co_decide=bool(co_decide.value),
                    review_max_turns=max(1, int(_number(review_turns.value) or 4)),
                    review_timeout_s=float(_number(review_timeout.value)),
                )  # 0 = no override
                if has_per_object:  # 0 = the provider's default
                    settings = _settings_with(
                        settings,
                        review_seconds_per_object=float(
                            _number(review_per_object.value)
                        ),
                    )
            if knowledge_switch is not None:
                settings = _settings_with(
                    settings, knowledge_enabled=bool(knowledge_switch.value)
                )
            return settings

        def uses_api_key(name: str) -> bool:
            return (
                name in CLOUD_PROVIDERS
                and name != CLAUDE_CODE
                and name in ai_creds.KEY_FIELDS
            )

        def form_creds() -> dict[str, str]:
            data = dict(form["creds"])
            data["ollama_url"] = (
                str(ollama_url.value or "").strip().rstrip("/")
                or ai_creds.DEFAULT_OLLAMA_URL
            )
            name = current_provider()
            typed = str(api_key.value or "").strip()
            if uses_api_key(name) and typed:
                data[ai_creds.KEY_FIELDS[name]] = typed
            return data

        def refresh_oauth_status() -> None:
            if oauth is None:
                return
            stored_token = bool(oauth[2]())
            oauth_status.set_text(
                t("ai_review.settings.oauth_saved")
                if stored_token
                else t("ai_review.settings.oauth_missing")
            )
            oauth_clear.set_enabled(stored_token)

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
            except Exception as error:  # never crash the page; never echo the token
                show(
                    oauth_status,
                    t(
                        "assistant.settings.error.unexpected",
                        detail=ai_creds.redact(error, [typed]),
                    ),
                    "negative",
                )
                return
            form["creds"] = ai_creds.load_ai_credentials()
            refresh_oauth_status()
            ui.notify(t("ai_review.settings.oauth_saved"), type="positive")

        def clear_oauth() -> None:
            if oauth is None:
                return
            if oauth[1]():
                ui.notify(t("ai_review.settings.oauth_cleared"))
            form["creds"] = ai_creds.load_ai_credentials()
            refresh_oauth_status()

        def refresh_key_status() -> None:
            name = current_provider()
            if not uses_api_key(name):
                return
            masked = ai_creds.masked_ai_credentials()[ai_creds.KEY_FIELDS[name]]
            key_status.set_text(
                t("assistant.settings.key_stored", masked=masked)
                if masked
                else t("assistant.settings.key_missing")
            )
            delete_key.set_enabled(bool(masked))

        def refresh_model_capabilities(*_: Any) -> None:
            resolved = update_claude()
            info = infos.get(resolved)
            forced = info is not None and info.supports_images is False
            if forced and not text_state["forced"]:
                text_state["user"] = bool(
                    text_only.value
                )  # the user's own choice, kept while a blind model forces it
                text_only.value = True
            elif not forced and text_state["forced"]:
                text_only.value = bool(
                    text_state["user"]
                )  # back to the user's choice (default off = images)
            text_state["forced"] = forced
            text_only.set_enabled(not forced)
            text_only_hint.set_visibility(forced)
            warning = (
                warning_text(info, current_provider()) if effective_model() else ""
            )
            model_warning.set_text(warning)
            model_warning.set_visibility(bool(warning))
            refresh_vision_hint(info)
            if current_provider() in CLOUD_PROVIDERS and effective_model():
                price_label.set_text(
                    describe_price(
                        price_for(info or resolved, form_settings())
                    )
                )
            else:
                price_label.set_text("")
            missing = current_provider() in CLOUD_PROVIDERS and not effective_model()
            model_hint.set_text(
                t("assistant.model_picker.model_unknown") if missing else ""
            )
            model_hint.set_visibility(missing)

        def refresh_vision_hint(info: ModelInfo | None = None) -> None:
            """Hint + one-click switch when the chosen model cannot look at photos (the review then uses the cloud only)."""
            model = effective_model()
            recommended = recommended_target()
            sees = (
                model_sees_images(
                    model,
                    form.get("vision") or {},
                    info if info is not None else infos.get(model),
                )
                if model
                else None
            )
            blind = sees is False
            if blind:
                vision_hint.set_text(
                    t("ai_review.settings.no_vision", recommended=recommended or "-")
                )
            vision_box.set_visibility(blind)
            use_recommended.set_visibility(
                blind and bool(recommended) and recommended != model
            )

        def recommended_target() -> str | None:
            return form.get("recommended") or (
                OLLAMA_RECOMMENDED if current_provider() == "ollama" else None
            )

        async def refresh_setup_hint(*_: Any) -> None:
            """Show what must be installed / set up for the chosen provider and model (warning box), off the UI thread."""
            token = form["hint_token"] = form.get("hint_token", 0) + 1
            try:
                hint = await run.io_bound(
                    provider_setup_hint, form_settings(), form_creds()
                )
            except Exception:  # noqa: BLE001 - the hint is optional
                hint = None
            if token != form.get("hint_token"):
                return  # a newer check is running
            text = ai_creds.redact(hint) if hint else ""
            setup_hint_label.set_text(text)
            setup_box.set_visibility(bool(text))

        def take_recommended() -> None:
            recommended = recommended_target()
            if not recommended:
                return
            options = (
                dict(model_select.options)
                if isinstance(model_select.options, dict)
                else {}
            )
            if recommended not in options:
                options[recommended] = recommended
                model_select.set_options(options, value=recommended)
            else:
                model_select.value = recommended
            model_text.value = ""
            refresh_model_capabilities()
            ui.timer(0.05, refresh_setup_hint, once=True)

        def refresh_full_control() -> None:
            name = current_provider()
            default = form_settings().is_cloud
            explicit = full_state["explicit"]
            state = t(
                "assistant.settings.full_control_on"
                if default
                else "assistant.settings.full_control_off"
            )
            text = t(
                "assistant.settings.full_control_default",
                provider=t(f"assistant.settings.provider.{name}"),
                state=state,
            )
            if explicit is not None:
                text = f"{text} {t('assistant.settings.full_control_explicit')}"
            full_default.set_text(text)
            full_reset.set_visibility(explicit is not None)
            effective = default if explicit is None else bool(explicit)
            if bool(full_control.value) != effective:
                full_state["syncing"] = True
                try:
                    full_control.value = effective
                finally:
                    full_state["syncing"] = False

        def full_control_changed(*_: Any) -> None:
            if full_state["syncing"]:
                return
            full_state["explicit"] = bool(full_control.value)
            refresh_full_control()

        def reset_full_control() -> None:
            full_state["explicit"] = None
            refresh_full_control()

        def refresh_provider(*_: Any) -> None:
            name = current_provider()
            other_box.set_visibility(name == "other")
            ollama_box.set_visibility(name == "ollama")
            cloud_box.set_visibility(name in CLOUD_PROVIDERS)
            key_box.set_visibility(uses_api_key(name))
            claude_code_box.set_visibility(name == CLAUDE_CODE)
            if name == CLAUDE_CODE:
                ui.timer(0.05, refresh_account, once=True)
            refresh_key_status()
            refresh_oauth_status()
            refresh_model_capabilities()
            refresh_full_control()

        def provider_changed(*_: Any) -> None:
            name = current_provider()
            infos.clear()
            form["choices_loaded"] = False
            form["recommended"], form["vision"] = None, {}
            restore = (
                initial_model if name == initial_provider and initial_model else None
            )
            model_select.set_options(
                {restore: restore} if restore else {}, value=restore
            )
            model_text.value = ""
            api_key.value = ""
            oauth_token.value = ""
            models_status.set_text("")
            test_result.set_text("")
            refresh_provider()
            fill_static_choices()
            fallback = ""
            if not restore and not static_choice_provider(name):
                # Known default without a request: Ollama's local default or the configured default_models fallback.
                fallback = provider_default_model(name, form["settings"])
                model_select.set_options(
                    {fallback: fallback} if fallback else {},
                    value=fallback or None,
                )
                refresh_model_capabilities()
            if not restore and name in ("openai", "openrouter"):

                async def _live_default() -> None:
                    from samcloud.app.components.model_picker import (
                        resolve_provider_default,
                    )

                    value = await resolve_provider_default(
                        name,
                        form_settings(),
                        # stored credentials only: a key typed but not saved yet must not trigger a request
                        dict(form["creds"]),
                        provider_factory=get_provider,
                    )
                    if current_provider() != name:
                        return  # the user switched again while loading
                    current = effective_model()
                    if current and current != fallback:
                        return  # the user already typed / chose a model
                    if value and value != current:
                        model_select.set_options({value: value}, value=value)
                        refresh_model_capabilities()

                ui.timer(0, _live_default, once=True)
            ui.timer(0.05, refresh_setup_hint, once=True)

        def fill_static_choices() -> None:
            """Show cached Claude choices immediately, then refresh when opened."""
            name = current_provider()
            if not static_choice_provider(name):
                return
            choices = choice_options(name, form_settings(), form_creds())
            if not choices or not choices[0]:
                return
            options, recommended, vision = choices
            form["recommended"], form["vision"] = recommended, vision
            keep = model_select.value if model_select.value in options else None
            if keep is None and not str(model_text.value or "").strip():
                keep = recommended
            model_select.set_options(options, value=keep)
            form["choices_loaded"] = True
            refresh_model_capabilities()

        def show(label: ui.label, text: str, tone: str | None = None) -> None:
            label.set_text(text)
            label.classes(replace="text-sm" + (f" text-{tone}" if tone else ""))

        def build_provider() -> Any:
            return get_provider(current_provider(), form_settings(), form_creds())

        # ------------------------------------------------------------------ actions

        async def load_models() -> None:
            name = current_provider()
            show(models_status, t("assistant.settings.loading_models"))
            try:
                adapter = build_provider()
                models = await run.io_bound(adapter.list_models)
            except ProviderError as error:
                show(models_status, str(error), "negative")
                return
            except Exception as error:  # never crash the page
                show(
                    models_status,
                    t(
                        "assistant.settings.error.unexpected",
                        detail=ai_creds.redact(error),
                    ),
                    "negative",
                )
                return
            if current_provider() != name:
                return
            update_claude(models)
            recommended = None
            hidden = 0
            fetched = list(models)
            if current_provider() == "ollama":
                ranked = rank_models(
                    models
                )  # tool-capable models only, most suitable first
                hidden = len(models) - len(ranked)
                models = ranked
                recommended = recommended_model(models)
            infos.clear()
            infos.update({info.id: info for info in models})
            options = {info.id: model_label(info, recommended) for info in models}
            choices = choice_options(
                current_provider(), form_settings(), form_creds(), fetched
            )
            if choices is not None and choices[0]:
                options, recommended, vision = (
                    choices  # best first, the recommended one marked
                )
                form["vision"] = vision
                if current_provider() == "ollama":
                    options = {
                        key: value
                        for key, value in options.items()
                        if key in infos or key == model_select.value
                    }
            form["recommended"] = recommended
            options = mark_blind_models(options, form.get("vision") or {}, infos)
            keep = model_select.value if model_select.value in options else None
            if keep is None and recommended and not effective_model():
                keep = recommended  # nothing chosen yet: preselect the recommendation
            model_select.set_options(options, value=keep)
            form["choices_loaded"] = True
            models = [
                infos[key] for key in options if key in infos
            ]  # installed models (a kept, missing choice is not counted)
            if models:
                text = t("assistant.settings.models_loaded", count=len(models))
                if hidden:
                    text = (
                        f"{text} {t('assistant.settings.models_hidden', count=hidden)}"
                    )
                if recommended:
                    label = options[recommended] if recommended == AUTO_OPUS else recommended
                    text = f"{text} {t('assistant.settings.models_recommended', model=label)}"
                show(models_status, text, "positive")
            elif hidden:
                show(
                    models_status,
                    t("assistant.settings.models_no_tools", count=hidden),
                    "warning",
                )
            else:
                show(models_status, t("assistant.settings.models_none"), "warning")
            refresh_model_capabilities()

        async def test_connection() -> None:
            show(test_result, t("assistant.settings.testing"))
            try:
                adapter = build_provider()
                result: ConnectionResult = await run.io_bound(
                    adapter.test_connection, None if current_provider() == "other" else effective_model() or None
                )
            except ProviderError as error:
                result = ConnectionResult(False, error.kind, str(error))
            except Exception as error:  # never crash the page
                result = ConnectionResult(
                    False,
                    "error",
                    t(
                        "assistant.settings.error.unexpected",
                        detail=ai_creds.redact(error),
                    ),
                )
            if result.model_info is not None:
                infos[result.model_info.id] = result.model_info
                refresh_model_capabilities()
            headline = t(f"assistant.settings.test.kind.{result.kind}")
            show(
                test_result,
                f"{headline}: {ai_creds.redact(result.message)}",
                "positive" if result.ok else "negative",
            )
            await refresh_setup_hint()

        def remove_key() -> None:
            name = current_provider()
            if name in CLOUD_PROVIDERS and ai_creds.delete_ai_key(name):
                form["creds"] = ai_creds.load_ai_credentials()
                ui.notify(t("assistant.settings.key_deleted"))
            refresh_key_status()

        def write() -> None:
            settings = form_settings()
            name = settings.provider
            typed = str(api_key.value or "").strip()
            stored_now = ai_creds.load_ai_credentials()
            url = (
                str(ollama_url.value or "").strip().rstrip("/")
                or ai_creds.DEFAULT_OLLAMA_URL
            )
            changes: dict[str, str] = {}
            if url != stored_now["ollama_url"]:
                changes["ollama_url"] = url
            if (
                name in CLOUD_PROVIDERS
                and typed
                and typed != stored_now[ai_creds.KEY_FIELDS[name]]
            ):
                changes[ai_creds.KEY_FIELDS[name]] = typed
            if changes:
                ai_creds.save_ai_credentials(changes)
            if project_dir is not None:
                try:
                    from samcloud.app.components.model_picker import (
                        project_ai,
                        save_project_ai,
                    )

                    existing = project_ai(project_dir)
                    save_project_ai(
                        project_dir,
                        provider=settings.provider,
                        model=settings.model,
                        effort=existing.get(
                            "effort",
                            normalize_effort(getattr(saved, "effort", "")),
                        ),
                        chat_photos=existing.get(
                            "chat_photos", getattr(saved, "chat_photos", True)
                        ),
                        # "" = no project override (the global apply mode decides), exactly like an absent key
                        apply_mode=existing.get("apply_mode")
                        or normalize_apply_mode(getattr(saved, "apply_mode", "")),
                    )
                except Exception as error:  # noqa: BLE001 - still save the global settings
                    ui.notify(ai_creds.redact(error), type="negative")
                global_settings = replace(
                    settings, provider=saved.provider, model=saved.model
                )
                save_settings(global_settings)
                form["settings"] = global_settings
            else:
                save_settings(settings)
                form["settings"] = settings
            form["creds"] = ai_creds.load_ai_credentials()
            api_key.value = ""
            refresh_key_status()
            active = is_active(settings, form["creds"])
            message = (
                t("assistant.settings.saved")
                if active or not settings.enabled
                else t("assistant.settings.saved_inactive")
            )
            show(
                save_status,
                message,
                "positive" if active or not settings.enabled else "warning",
            )
            ui.notify(
                message,
                type="positive" if active or not settings.enabled else "warning",
            )
            ui.timer(0.05, refresh_setup_hint, once=True)

        def save() -> None:
            settings = form_settings()
            if settings.provider == "other":
                try:
                    get_provider("other", settings, form_creds())
                except (ValueError, ProviderError) as error:
                    ui.notify(str(error), type="negative")
                    return
            if (
                settings.enabled
                and settings.is_cloud
                and not form["settings"].privacy_ack_cloud
            ):
                open_privacy_dialog()
                return
            write()

        def open_privacy_dialog() -> None:
            with (
                ui.dialog().props("persistent") as dialog,
                ui.card()
                .classes("w-[34rem] max-w-full gap-3")
                .mark("assistant-privacy-dialog"),
            ):
                ui.label(t("assistant.settings.privacy.title")).classes(
                    "text-lg font-medium"
                )
                ui.label(t("assistant.settings.privacy.body")).classes("text-sm")

                def confirm() -> None:
                    form["settings"] = replace(form["settings"], privacy_ack_cloud=True)
                    dialog.close()
                    write()

                def cancel() -> None:
                    dialog.close()
                    show(save_status, t("assistant.settings.not_saved"), "warning")

                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button(
                        t("assistant.settings.privacy.cancel"), on_click=cancel
                    ).props("flat").mark("assistant-privacy-cancel")
                    ui.button(
                        t("assistant.settings.privacy.confirm"), on_click=confirm
                    ).mark("assistant-privacy-confirm")
            dialog.open()

        async def load_on_open(*_: Any) -> None:
            """The first opening of the model list loads it (best first), so the recommendation is visible."""
            if not form.get("choices_loaded") and not static_choice_provider(
                current_provider()
            ):
                form["choices_loaded"] = True
                await load_models()

        test_button.on_click(test_connection)
        oauth_save.on_click(save_oauth)
        use_recommended.on_click(take_recommended)
        model_select.on_value_change(
            lambda *_: ui.timer(0.3, refresh_setup_hint, once=True)
        )
        oauth_clear.on_click(clear_oauth)
        model_select.on("popup-show", load_on_open)
        save_button.on_click(save)
        provider.on_value_change(provider_changed)
        model_select.on_value_change(refresh_model_capabilities)
        model_text.on_value_change(refresh_model_capabilities)
        load_button.on_click(load_models)
        delete_key.on_click(remove_key)
        full_control.on_value_change(full_control_changed)
        full_reset.on_click(reset_full_control)
        refresh_provider()
        fill_static_choices()
        ui.timer(0.1, refresh_setup_hint, once=True)

        def switched(settings: AssistantSettings) -> None:
            form["settings"] = settings
            if project_dir is not None:  # the open project follows when it carries the same former default
                from samcloud.app.components.model_picker import project_ai, save_project_ai

                entry = project_ai(project_dir)
                if entry.get("provider") == "ollama":
                    save_project_ai(project_dir, provider=settings.provider, model=settings.model, effort=str(entry.get("effort") or ""),
                                    chat_photos=bool(entry.get("chat_photos", True)), apply_mode=str(entry.get("apply_mode") or ""))
            provider.set_value(settings.provider)
            model_text.value = ""
            model_select.set_value(settings.model)

        with question:
            provider_question_card(switched)
