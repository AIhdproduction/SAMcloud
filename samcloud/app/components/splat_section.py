# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Gaussian splat parts of the pages: the section itself, the switch below the dense cloud and the step of the workflow."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from nicegui import run, ui

from samcloud.acquisition.scan import is_scan
from samcloud.app import splat_jobs
from samcloud.app.i18n import current_language, t, translate_or
from samcloud.share.ui import render_splat_share_button
from samcloud.splat import plan, trainer
from samcloud.splat.licence import licence_of, licence_status
from samcloud.splat.meta import load_splat_meta
from samcloud.splat.settings import QUALITIES, TRAINERS, splat_settings, write_splat_settings

LOGGER = logging.getLogger(__name__)
ACTIVE = ("waiting", "running")
# the same size and frame as .sam-potree / .sam-cloud-viewer
VIEWER_BOX = "display:block; height:calc(100vh - 150px); min-height:480px; border:1px solid #28475b; border-radius:9px; background:#050b12"


def quality_options() -> dict[str, str]:
    return {quality: t(f"splat.quality.{quality}") for quality in QUALITIES}


def span(seconds: float) -> str:
    """Rounded duration: "under 1 min", "35 min" or "1 h 05 min"."""
    minutes = round(seconds / 60)
    if minutes < 1:
        return t("splat.span.short")
    hours, rest = divmod(minutes, 60)
    return t("splat.span.hours", hours=hours, minutes=f"{rest:02d}") if hours else t("splat.span.minutes", minutes=minutes)


def number(value: float, digits: int = 0) -> str:
    text = f"{value:,.{digits}f}"
    return text.replace(",", "’") if current_language() == "de" else text


def size(megabytes: float) -> str:
    return f"{number(megabytes / 1000, 1)} GB" if megabytes >= 1000 else f"{number(megabytes)} MB"


def trainer_options() -> dict[str, str]:
    return {trainer_key: t(f"splat.trainer.option_{trainer_key}") for trainer_key in TRAINERS}


def trainer_note(chosen: str, redraw: Callable[[], Any]) -> bool:
    """Whether the training program is there; explains in the page what is missing when it is not.

    ``redraw`` builds this part of the page again after a test drawing."""
    done = splat_jobs.checks_done()
    available = trainer.usable(chosen)
    if available["ok"] or available["reason_key"] == trainer.CANNOT_DRAW:
        splat_jobs.want_check(chosen)
        ui.timer(1.0, lambda: redraw() if splat_jobs.checks_done() != done else None)

    def check_again() -> None:
        splat_jobs.want_check(chosen, now=True)
        button.disable()
        ui.notify(t("splat.trainer.check_waiting"))

    if not available["ok"]:
        with ui.row().classes("items-start gap-3 no-wrap w-full").mark("splat-no-trainer"):
            ui.icon("info", color="warning").classes("text-xl")
            with ui.column().classes("gap-1"):
                ui.label(t("splat.trainer.unavailable")).classes("text-sm")
                ui.label(splat_jobs.reason_text(available.get("reason_key"))).classes("sam-muted text-sm")
                if available["reason_key"] == trainer.CANNOT_DRAW:
                    button = ui.button(t("splat.trainer.check_again"), icon="refresh", on_click=check_again).props(
                        "outline dense no-caps").mark("splat-check-again")
    return available["ok"]


def licence_note(status: dict[str, Any]) -> None:
    """What the licences of the parts of a splat allow; the only place that says so. A warning only when one forbids commercial use."""
    parts = status["parts"]
    with ui.column().classes("gap-0 max-w-[52rem] w-full").mark("splat-licence"):
        if status["commercial"] is False:
            ui.label(t("splat.licence.title")).classes("text-sm text-amber-4").mark("splat-licence-warning")
            for part in parts:
                if part["commercial"] is False:
                    ui.label(t(f"splat.licence.no_{part['part']}", name=part["name"])).classes("sam-muted text-sm")
        else:
            ui.label(t("splat.licence.open" if status["commercial"] is None else "splat.licence.clean")).classes("sam-muted text-sm")
        with ui.expansion(t("splat.licence.details")).props("dense").classes("w-full sam-muted text-sm"):
            for part in parts:
                ui.label(f"{t(f'splat.licence.part_{part['part']}')}: {part['name']}" + (f" ({part['licence']})" if part["licence"] else "")).classes("text-sm")
            ui.label(t("splat.licence.no_advice")).classes("text-xs")


def _notify_error(error: Exception) -> None:
    ui.notify(str(error), type="negative", multi_line=True)


def _share_button(project_dir: Path) -> None:
    try:
        render_splat_share_button(project_dir)
    except Exception:  # sharing is optional and must never break the page
        logging.getLogger(__name__).exception("share button unavailable")


def _outdated_note(project_dir: Path) -> None:
    """The splat of an earlier point cloud can still be looked at, but not without this note."""
    meta = load_splat_meta(project_dir) or {}
    if meta.get("outdated"):
        ui.label(t("splat.outdated_trainer" if meta["outdated_reason"] == "trainer" else "splat.outdated")).classes("text-sm text-amber-4").mark("splat-outdated")


def render_splat_switch(project_dir: Path | None, project: dict[str, Any]) -> None:
    """Slim card that switches the section on and off; switching off keeps every result."""
    if project_dir is None or is_scan(project):
        return
    current = splat_settings(project)
    enabled = current["enabled"]

    def changed(event: Any) -> None:
        if not event.value and splat_jobs.status(project_dir)["state"] in ACTIVE:
            ui.notify(t("splat.switch.busy"), type="warning")
            switch.set_value(True)
            return
        if event.value == splat_settings(splat_jobs.load_project(project_dir))["enabled"]:
            return
        try:
            write_splat_settings(project_dir, enabled=event.value)
        except (OSError, ValueError) as error:
            _notify_error(error)
            return
        ui.navigate.to("/splat" if event.value else "/dense")

    with ui.card().classes("w-full"):
        with ui.row().classes("items-center justify-between gap-3 w-full"):
            with ui.column().classes("gap-0").style("flex:1 1 220px; min-width:0"):
                switch = ui.switch(t("splat.switch.label"), value=enabled, on_change=changed).mark("splat-switch")
                ui.label(t("splat.switch.on" if enabled else "splat.switch.hint")).classes("sam-muted text-sm")
                if enabled:
                    _outdated_note(project_dir)
                meta = load_splat_meta(project_dir)
                licence_note(licence_of(project_dir, meta) if meta else licence_status(project_dir, current["trainer"]))
            if enabled:
                ui.button(t("splat.switch.open"), icon="blur_on", on_click=lambda: ui.navigate.to("/splat")).props(
                    "outline no-caps no-wrap").classes("sam-button-secondary").mark("splat-open")
            else:
                _share_button(project_dir)  # only with a link made earlier: it stays online after switching off


def render_splat_step(index: int, project_dir: Path) -> None:
    """The splat in the numbered workflow: optional, so an open or failed one never looks like an unfinished project."""
    with ui.element("div") as element:
        element.mark("splat-step-item")
        ui.label(str(index)).classes("sam-step-number")
        ui.label(t("splat.title")).classes("sam-step-label")
        text = ui.label().classes("sam-step-status").style("text-transform:none").mark("splat-step-status")
        ui.button(t("splat.switch.open"), icon="blur_on", on_click=lambda: ui.navigate.to("/splat")).props(
            "flat dense no-caps").classes("text-cyan-4 text-xs q-mt-xs").mark("splat-step-open")
        bar = ui.linear_progress(show_value=False).classes("q-mt-xs").mark("splat-step-bar")

    def update() -> None:
        current = splat_jobs.step(project_dir)
        status = current["status"]
        words = translate_or(f"home.status.{status}", translate_or(f"workflow.status.{status}", status))
        if current_language() == "en":  # like the CSS of the other steps, which would also turn "46 min" into "46 Min"
            words = " ".join(word[:1].upper() + word[1:] for word in words.split(" "))
        if status == "running":
            words += f" · {current['percent']} %"
        elif status == "completed":
            seconds = splat_jobs.computing_seconds(project_dir)
            words += f" · {span(seconds)}" if seconds else ""
        else:
            words = t("splat.step_optional", status=words)
        text.set_text(words)
        bar.set_visibility(status == "running")
        bar.set_value(current["percent"] / 100)
        highlight = {"running": " is-active", "completed": " is-complete"}.get(status, "")
        element.classes(replace="sam-workflow-step" + highlight)

    update()
    ui.timer(2.0, update)


def _percent(current: dict[str, Any]) -> int:
    return round(100 * min(1.0, max(0.0, float(current.get("progress") or 0))))


def render_splat_section(project_dir: Path) -> None:
    """Result, facts and the controls to compute the splat; polls the status file, so any reload shows the live state."""
    # Made for this page only: a refresh must not reload the viewer in other open windows.
    outdated = ui.refreshable(_outdated_note)
    result, attempt, computation = ui.refreshable(_result), ui.refreshable(_last_attempt), ui.refreshable(_computation)
    with ui.column().classes("w-full gap-4"):
        with ui.card().classes("w-full"):
            outdated(project_dir)
            result(project_dir)
            attempt(project_dir)
        with ui.card().classes("w-full"):
            computation(project_dir, lambda: computation.refresh())
    def look() -> tuple[str, Any, Any, bool]:
        current = splat_jobs.status(project_dir)
        return current["state"], current.get("last_attempt"), (load_splat_meta(project_dir) or {}).get("outdated_reason"), splat_jobs.command_line_run(project_dir)

    shown = look()

    def watch() -> None:
        nonlocal shown
        state = look()
        if state == shown:
            return
        shown = state
        # Only a new result reloads the viewer: it holds hundreds of megabytes.
        if state[:2] == ("done", None):
            result.refresh()
        outdated.refresh()
        attempt.refresh()
        computation.refresh()

    ui.timer(2.0, watch)


def _result(project_dir: Path) -> None:
    meta = load_splat_meta(project_dir)
    link = {"base": "/api/splat/files", "lang": current_language()}
    full = f"/splat-viewer/index.html?{urlencode(link)}"
    # Header and viewer box as on the dense and sparse cloud pages.
    with ui.row().classes("items-center gap-3"):
        ui.label(t("splat.title")).classes("text-lg font-medium")
        _share_button(project_dir)  # without a result: a link made earlier can still be seen and deleted
        if meta is not None:
            ui.button(t("splat.open_full"), icon="open_in_full", on_click=lambda: ui.navigate.to(full, new_tab=True)).props(
                "outline dense no-caps").mark("splat-full")
    if meta is None:
        with ui.column().classes("w-full items-center text-center gap-2 q-py-xl").mark("splat-empty"):
            ui.icon("blur_on").classes("text-5xl sam-muted")
            ui.label(t("splat.empty.title")).classes("text-base")
            ui.label(t("splat.empty.text")).classes("sam-muted text-sm max-w-[40rem]")
            ui.label(t("splat.not_survey")).classes("sam-muted text-sm").mark("splat-not-survey")
        return
    ui.element("iframe").props(f'src="{full}&embed=1" allow="fullscreen" title="{t("splat.title")}"').classes("w-full").style(
        VIEWER_BOX).mark("splat-frame")
    ui.label(t("splat.not_survey")).classes("sam-muted text-sm").mark("splat-not-survey")
    _facts(meta)
    licence_note(licence_of(project_dir, meta))


def _last_attempt(project_dir: Path) -> None:
    """A later run that ended without a result, next to the earlier result that stays."""
    attempt = splat_jobs.status(project_dir).get("last_attempt")
    if not attempt:
        return
    if attempt.get("state") == "cancelled":
        text = t("splat.last_attempt.cancelled")
    elif attempt.get("state") == "skipped":
        text = t("splat.skipped", reason=splat_jobs.reason_text(attempt.get("message_key")))
    else:
        reason = splat_jobs.reason_text(attempt.get("message_key")) or str(attempt.get("error") or "").strip()[-300:]
        text = t("splat.last_attempt.failed", reason=(reason or t("splat.error.failed")).rstrip("."))
    ui.label(text).classes("text-sm text-amber-4 q-mt-sm").mark("splat-last-attempt")


def _facts(meta: dict[str, Any]) -> None:
    entry = meta["files"][meta["default_file"]]
    facts = [
        (t("splat.facts.splats"), number(entry.get("splats") or 0)),
        (t("splat.facts.size"), size((entry.get("bytes") or 0) / 1e6)),
        (t("splat.quality.label"), t(f"splat.quality.{meta['quality']}")),
    ]
    photos = (meta.get("metrics") or {}).get("photos_total")
    if photos:
        facts.append((t("splat.facts.photos"), number(photos)))
    if meta.get("total_s"):
        facts.append((t("splat.facts.total"), span(meta["total_s"])))
    created = str(meta.get("created_at") or "")[:10]
    if len(created) == 10:
        facts.append((t("splat.facts.created"), ".".join(reversed(created.split("-"))) if current_language() == "de" else created))
    with ui.row().classes("w-full gap-x-8 gap-y-3 q-mt-sm").mark("splat-facts"):
        for label, value in facts:
            with ui.column().classes("gap-0"):
                ui.label(label).classes("sam-muted text-xs")
                ui.label(value).classes("text-sm")
    timings = {key: value for key, value in (meta.get("timings_s") or {}).items() if isinstance(value, (int, float))}
    program = meta.get("trainer") or {}
    if timings or program.get("name"):
        with ui.expansion(t("splat.facts.details")).classes("w-full").props("dense"):
            if program.get("name"):
                ui.label(t("splat.facts.made_with", name=f"{program['name']} {program.get('version') or ''}".strip())).classes("text-sm")
            for key, value in timings.items():
                with ui.row().classes("w-full max-w-md justify-between text-sm q-py-xs"):
                    ui.label(splat_jobs.step_text(key)).classes("sam-muted")
                    ui.label(span(value))


def _computation(project_dir: Path, redraw: Callable[[], Any]) -> None:
    current = splat_jobs.status(project_dir)
    state = current["state"]
    has_result = load_splat_meta(project_dir) is not None
    project = splat_jobs.load_project(project_dir)
    settings = splat_settings(project)
    ui.label(t("splat.compute.title")).classes("text-lg font-medium")
    if state in ACTIVE:
        _progress(project_dir, state, redraw)
        return
    if state == "failed":
        with ui.column().classes("w-full gap-1").mark("splat-failed"):
            ui.label(t("splat.failed")).classes("text-red-4 font-medium")
            reason = splat_jobs.reason_text(current.get("message_key")) or current.get("error") or ""
            ui.label(reason).classes("text-sm")
            detail = str(current.get("error") or "")
            if detail and detail != reason:
                with ui.expansion(t("splat.error_details")).props("dense").classes("w-full"):
                    ui.label(detail[-3000:]).classes("sam-muted text-xs whitespace-pre-wrap break-all")
    elif state == "cancelled":
        ui.label(t("splat.cancelled")).classes("sam-muted text-sm").mark("splat-cancelled")
    elif state == "skipped":
        ui.label(t("splat.skipped", reason=splat_jobs.reason_text(current.get("message_key")))).classes("sam-muted text-sm")
    ready = splat_jobs.cloud_ready(project, project_dir)
    blocked = splat_jobs.command_line_run(project_dir)
    if blocked:
        ui.label(t("processing.error.job_running")).classes("text-sm").mark("splat-run-active")
    elif not ready:
        ui.label(t("splat.error.no_dense")).classes("text-sm").mark("splat-not-ready")

    quality = ui.select(quality_options(), label=t("splat.quality.label"), value=settings["quality"]).classes(
        "w-full max-w-md").mark("splat-quality")
    program = ui.select(trainer_options(), label=t("splat.trainer.label"), value=settings["trainer"]).classes(
        "w-full max-w-md").mark("splat-trainer")
    licence_note(licence_status(project_dir, settings["trainer"]))
    has_trainer = trainer_note(settings["trainer"], redraw)
    explanation = ui.label().classes("sam-muted text-sm max-w-[52rem]")
    figures = ui.label().classes("text-sm").mark("splat-estimate")
    advice = ui.label().classes("text-sm text-amber-4 max-w-[52rem]").mark("splat-advice")

    async def show_estimate() -> None:
        chosen = quality.value
        explanation.set_text(t(f"splat.quality_hint.{chosen}"))
        figures.set_text(t("splat.estimate.calculating") if ready else "")
        advice.set_text("")
        if not ready:
            return
        try:
            estimate = await run.io_bound(plan.estimate, project_dir, chosen)
        except Exception:  # noqa: BLE001 - an estimate must never block the section
            LOGGER.exception("splat estimate failed")
            estimate = None
        if quality.is_deleted or quality.value != chosen:
            return
        if estimate is None or not estimate["splats"]:
            figures.set_text(splat_jobs.reason_text((estimate or {}).get("reason_key")) or t("splat.estimate.failed"))
            return
        figures.set_text(t("splat.estimate.text", splats=number(round(estimate["splats"], -5)), size=size(estimate["file_mb"]),
                           time=span(estimate["minutes"] * 60)))
        if estimate["recommended"] != chosen:
            advice.set_text(t("splat.estimate.recommended", quality=t(f"splat.quality.{estimate['recommended']}"),
                              reason=splat_jobs.reason_text(estimate.get("reason_key"))).strip())

    async def choose() -> None:
        try:
            write_splat_settings(project_dir, quality=quality.value)
        except (OSError, ValueError) as error:
            _notify_error(error)
        await show_estimate()

    def start() -> None:
        try:
            splat_jobs.request(project_dir, quality.value)
        except (OSError, ValueError) as error:
            _notify_error(error)
            return
        redraw()

    def ask() -> None:
        with ui.dialog() as dialog, ui.card():
            ui.label(t("splat.replace.title")).classes("text-lg font-medium")
            ui.label(t("splat.replace.text")).classes("text-sm")
            with ui.row().classes("justify-end w-full gap-2 q-mt-md"):
                ui.button(t("common.cancel"), on_click=dialog.close).props("flat no-caps")
                ui.button(t("splat.recompute"), on_click=lambda: (dialog.close(), start())).props("no-caps").classes(
                    "sam-button-primary").mark("splat-replace")
        dialog.open()

    def choose_trainer() -> None:
        try:
            write_splat_settings(project_dir, trainer=program.value)
        except (OSError, ValueError) as error:
            _notify_error(error)
        redraw()

    quality.on_value_change(choose)
    program.on_value_change(choose_trainer)
    ui.timer(0.1, show_estimate, once=True)
    button = ui.button(t("splat.recompute" if has_result else "splat.start"), icon="play_arrow",
                       on_click=ask if has_result else start).props("no-caps").classes("sam-button-primary q-mt-sm").mark("splat-start")
    button.set_enabled(has_trainer and ready and not blocked)


def _progress(project_dir: Path, state: str, redraw: Callable[[], Any]) -> None:
    def cancel() -> None:
        try:
            splat_jobs.cancel(project_dir)
        except (OSError, ValueError) as error:
            _notify_error(error)
        redraw()

    with ui.column().classes("w-full gap-2").mark("splat-progress"):
        step = ui.label().classes("text-sm").mark("splat-step")
        bar = ui.linear_progress(show_value=False).props("rounded size=8px" + (" indeterminate" if state == "waiting" else ""))
        hint = ui.label(t("splat.running_hint")).classes("sam-muted text-sm").mark("splat-hint")
        ui.button(t("splat.cancel"), icon="stop", on_click=cancel).props("outline no-caps").classes(
            "sam-button-secondary q-mt-sm").mark("splat-cancel")

    def update() -> None:
        current = splat_jobs.status(project_dir)
        if current["state"] == "waiting":
            step.set_text(t("splat.waiting"))
            hint.set_text(splat_jobs.waiting_hint())
        elif current["state"] == "running":
            step.set_text(f"{splat_jobs.step_text(current.get('step'))} · {_percent(current)} %")
            bar.set_value(_percent(current) / 100)

    update()
    ui.timer(2.0, update)
