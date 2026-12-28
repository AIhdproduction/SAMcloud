# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Notice while a run waits for the reset of the Claude usage limit, with the button that ends the waiting."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from nicegui import ui

from samcloud.app.i18n import t
from samcloud.assistant import limit_wait


def limit_wait_notice(project: Callable[[], Path | str | None]) -> None:
    """Shown only while a process of ``project()`` waits (:func:`samcloud.assistant.limit_wait.current`)."""
    with ui.row().classes("items-center w-full gap-3") as row:
        text = ui.label("").classes("text-sm text-warning flex-1").mark("limit-wait")

        def stop() -> None:
            directory = project()
            if directory is None or not limit_wait.request_stop(directory):
                ui.notify(t("ai_review.limit_wait.over"), type="info")
            refresh()

        button = ui.button(t("ai_review.limit_wait.stop"), icon="stop", on_click=stop).props("outline no-caps").classes("sam-limit-wait-stop").mark("limit-wait-stop")

    def refresh() -> None:
        entry = limit_wait.current(project())
        row.set_visibility(entry is not None)
        if entry is not None:
            text.set_text(t("ai_review.limit_wait.stopping") if entry["stopping"] else t(
                "ai_review.limit_wait.notice", time=limit_wait.clock_text(float(entry["resume_at"]))))
            button.set_enabled(not entry["stopping"])

    refresh()
    ui.timer(2.0, refresh)
