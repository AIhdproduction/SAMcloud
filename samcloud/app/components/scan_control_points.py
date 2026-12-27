# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Import of surveyed points in the settings of a laser scan. The scan has no control-point page: its run only compares
the points with the scan (stage "Checkpoints"), roles and photo marks do not matter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import events, ui

from samcloud.app.i18n import t
from samcloud.control_points.repository import read_control_points, write_control_points


def render_scan_control_points(project_directory: Path) -> None:
    folder = Path(project_directory) / "control_points"
    target = folder / "control_points.csv"
    pending: dict[str, Any] = {}

    async def read(event: events.UploadEventArguments) -> None:
        pending.clear()
        folder.mkdir(parents=True, exist_ok=True)
        upload = folder / ".uploaded_control_points"
        try:
            await event.file.save(upload)
            points = read_control_points(upload)
            if points.empty:
                raise ValueError(t("settings.scan.control_points.no_points"))
            pending.update(name=event.file.name, points=points)
        except (OSError, ValueError) as error:
            ui.notify(str(error), type="negative")
        content.refresh()

    def save() -> None:
        try:
            write_control_points(pending["points"], target)
        except (OSError, ValueError) as error:
            ui.notify(str(error), type="negative")
            return
        pending.clear()
        ui.notify(t("settings.scan.control_points.saved"))
        content.refresh()

    @ui.refreshable
    def content() -> None:
        if not target.is_file():
            ui.label(t("control_points.table.empty")).classes("sam-muted text-sm").mark("scan-points-none")
        else:
            try:
                points = read_control_points(target)
                text = t("settings.scan.control_points.present", file=target.name, count=len(points),
                         names=", ".join(map(str, points["name"])))
            except (OSError, ValueError) as error:
                text = f"{target.name}: {error}"
            ui.label(text).classes("text-sm").style("overflow-wrap:anywhere").mark("scan-points-present")
        if pending:
            ui.label(t("settings.scan.control_points.read", file=pending["name"], count=len(pending["points"]))).classes(
                "text-sm").style("overflow-wrap:anywhere").mark("scan-points-read")
            if target.is_file():
                ui.label(t("settings.scan.control_points.replaces")).classes("text-amber-4 text-sm")
            ui.button(t("common.import"), on_click=save).classes("sam-button-primary").mark("scan-points-save")

    ui.separator().classes("q-my-md")
    ui.label(t("settings.scan.control_points.title")).classes("text-base font-medium")
    ui.label(t("settings.scan.control_points.hint")).classes("sam-muted text-sm")
    content()
    ui.upload(on_upload=read, auto_upload=True, label=t("control_points.coordinates.import_upload")).props(
        "accept=.csv,.txt,.dat").classes("q-mt-md").style("max-width:100%").mark("scan-points-upload")
