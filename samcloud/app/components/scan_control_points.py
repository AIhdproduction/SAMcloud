# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Import of surveyed points in the settings of a laser scan. The scan has no control-point page: its run only compares
the points with the scan (stage "Checkpoints"), roles and photo marks do not matter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from nicegui import events, ui

from samcloud.app.control_point_text import control_point_error_text
from samcloud.app.i18n import t
from samcloud.app.processing import classification_engine, reclassification_available
from samcloud.app.state import state
from samcloud.app.workflow_results import run_alive, shown_workflow
from samcloud.control_points.repository import read_control_points, write_control_points


# Swiss LV95 (E, N); LV03, WGS84 and swapped columns lie far outside.
_LV95 = {"x": (2_480_000, 2_840_000), "y": (1_070_000, 1_300_000)}


def _outside_lv95(points: pd.DataFrame) -> list[str]:
    inside = points["x"].between(*_LV95["x"]) & points["y"].between(*_LV95["y"])
    return [str(name) for name in points.loc[~inside, "name"]]


def _run_button(project_directory: Path) -> str | None:
    """Text of the button on the overview that starts the next run of this scan, None when it shows none."""
    project = state.projects.load(project_directory)
    workflow = shown_workflow(project, project_directory)
    if workflow.get("classification") != "completed":
        after_alignment = workflow.get("control_points_mode") == "after_alignment"
        return t("home.workspace.start_after_alignment" if after_alignment else "home.workspace.start_automatic")
    if not reclassification_available(project_directory):
        return None
    engine = classification_engine(project.get("settings", {}).get("classification", {}))
    return t("home.workspace.reclassify", engine="FlurSeg" if engine == "flurseg" else "SAM3")


def render_scan_control_points(project_directory: Path) -> None:
    folder = Path(project_directory) / "control_points"
    target = folder / "control_points.csv"
    pending: dict[str, Any] = {}

    def running() -> bool:
        return state.processing.is_running(folder.parent) or run_alive(folder.parent) is not None

    def refused() -> bool:
        if running():
            ui.notify(t("processing.error.job_running"), type="negative")
            return True
        return False

    async def read(event: events.UploadEventArguments) -> None:
        pending.clear()
        if refused():
            content.refresh()
            return
        folder.mkdir(parents=True, exist_ok=True)
        upload = folder / ".uploaded_control_points"
        try:
            await event.file.save(upload)
            points = read_control_points(upload)
            pending.update(name=event.file.name, points=points)
        except (OSError, ValueError) as error:
            ui.notify(control_point_error_text(error), type="negative")
        content.refresh()

    def save() -> None:
        if refused():
            return
        try:
            write_control_points(pending["points"], target)
        except (OSError, ValueError) as error:
            ui.notify(str(error), type="negative")
            return
        pending.clear()
        button = _run_button(folder.parent)
        ui.notify(t("settings.scan.control_points.saved_button", button=button) if button else t("settings.scan.control_points.saved"))
        content.refresh()

    def warn(points: pd.DataFrame) -> None:
        if names := _outside_lv95(points):
            ui.label(t("settings.scan.control_points.not_lv95", names=", ".join(names))).classes(
                "text-amber-4 text-sm").style("overflow-wrap:anywhere").mark("scan-points-not-lv95")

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
                points, text = None, f"{target.name}: {control_point_error_text(error)}"
            ui.label(text).classes("text-sm").style("overflow-wrap:anywhere").mark("scan-points-present")
            if points is not None and not pending:
                warn(points)
        if pending:
            ui.label(t("settings.scan.control_points.read", file=pending["name"], count=len(pending["points"]))).classes(
                "text-sm").style("overflow-wrap:anywhere").mark("scan-points-read")
            warn(pending["points"])
            if target.is_file():
                ui.label(t("settings.scan.control_points.replaces")).classes("text-amber-4 text-sm")
            ui.button(t("common.import"), on_click=save).classes("sam-button-primary").mark(
                "scan-points-save").set_enabled(not locked["now"])
        if locked["now"]:
            ui.label(t("processing.error.job_running")).classes("text-sm").mark("scan-points-locked")

    def follow() -> None:
        if locked["now"] != running():
            locked["now"] = not locked["now"]
            upload_field.set_enabled(not locked["now"])
            content.refresh()

    locked = {"now": running()}
    ui.separator().classes("q-my-md")
    ui.label(t("settings.scan.control_points.title")).classes("text-base font-medium")
    ui.label(t("settings.scan.control_points.hint")).classes("sam-muted text-sm")
    content()
    upload_field = ui.upload(on_upload=read, auto_upload=True, label=t("control_points.coordinates.import_upload")).props(
        "accept=.csv,.txt,.dat").classes("q-mt-md").style("max-width:100%").mark("scan-points-upload")
    upload_field.set_enabled(not locked["now"])
    ui.timer(2.0, follow)
