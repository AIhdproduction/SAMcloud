# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project-scoped stop control for the dashboard."""

from __future__ import annotations

import logging
from pathlib import Path

from nicegui import run, ui

from samcloud.app.i18n import t
from samcloud.app.state import state
from samcloud.app.stop_run import targets
from samcloud.scan.status import read_json


def stop_button(directory: Path, progress: dict) -> None:
    """Bind the confirmation to the project and process identities visible when it opened."""
    directory = directory.resolve()
    busy = False

    def refresh() -> None:
        active = state.active_project_directory == directory and bool(targets(state.processing, directory))
        button.set_visibility(active)
        if stopped is not None:
            job = progress.get("job")
            current = not job or read_json(directory / "products" / job / "job_status.json").get("state") == "cancelled"
            stopped.set_visibility(not active and current)

    async def confirm() -> None:
        nonlocal busy
        if busy or state.active_project_directory != directory:
            return
        busy = True
        button.disable()
        try:
            expected = await run.io_bound(targets, state.processing, directory)
            if not expected:
                return
            with ui.dialog() as dialog, ui.card().classes("max-w-sm"):
                ui.label(t("home.stop.confirm"))
                with ui.row().classes("w-full justify-end"):
                    ui.button(t("common.cancel"), on_click=lambda: dialog.submit(False)).props("flat no-caps")
                    ui.button(t("home.stop.button"), icon="stop", on_click=lambda: dialog.submit(True)).props(
                        "outline no-caps").mark("confirm-stop-run")
            if await dialog and state.active_project_directory == directory:
                await run.io_bound(state.processing.stop, directory, expected)
                if state.active_project_directory == directory:
                    ui.navigate.reload()
        except Exception:
            logging.getLogger(__name__).exception("Could not stop the project run")
            ui.notify(t("home.stop.error"), type="negative")
        finally:
            busy = False
            button.enable()
            refresh()

    button = ui.button(t("home.stop.button"), icon="stop", on_click=confirm).props(
        "outline dense no-caps").classes("sam-stop-run text-cyan-4 q-px-sm").mark("stop-run")
    stopped = None
    if progress.get("stage") == "Stopped by you":
        stopped = ui.label(t("home.stop.stopped")).classes("sam-muted text-sm q-mt-sm").mark("run-stopped")
    refresh()
    ui.timer(2.0, refresh)
