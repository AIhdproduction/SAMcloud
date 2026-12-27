# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The list "Aufnahmen" of a project: one row per video or photo folder that is aligned together."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from nicegui import ui

from samcloud.acquisition.preflight import format_count
from samcloud.acquisition.recordings import EQUIRECTANGULAR, PERSPECTIVE, PHOTOS, VIDEO, RecordingError
from samcloud.app.components.native_dialogs import attach_file_button, attach_folder_button
from samcloud.app.i18n import current_language, t

AUTO = "auto"


def recording_error_text(error: Exception) -> str:
    return t(f"projects.recordings.error.{error.key}", **error.params) if isinstance(error, RecordingError) else str(error)


def recordings_summary(recordings: Sequence[Mapping[str, Any]]) -> str:
    """For example "1 Video (420 Bilder) + 85 Fotos"."""
    def count(items: Sequence[Mapping[str, Any]]) -> str:
        return format_count(sum(int(item.get("count") or 0) for item in items), current_language())

    videos = [item for item in recordings if item["type"] == VIDEO]
    photos = [item for item in recordings if item["type"] == PHOTOS]
    parts = []
    if videos:
        key = "summary_video" if len(videos) == 1 else "summary_videos"
        parts.append(t(f"projects.recordings.{key}", videos=len(videos), images=count(videos)))
    if photos:
        parts.append(t("projects.recordings.summary_photos", images=count(photos)))
    return " + ".join(parts)


def report_lines(report: Mapping[str, Any]) -> tuple[list[tuple[bool, str]], list[str]]:
    """((adopted, "Video clip.mp4: 418/420") per recording, messages) of ``reports/capture_sources.json``."""
    from samcloud.colmap.capture_sources import messages

    rows = [(bool(row["adopted"]), t(
        "projects.recordings.report.row",
        name=f"{t('projects.recordings.add_video' if row['type'] == VIDEO else 'projects.recordings.add_photos')} "
             f"{Path(str(row['path'])).name}",
        registered=row["registered"], images=row["images"])) for row in report["sources"]]
    return rows, [t(f"projects.recordings.report.{key}", **params) for key, params in messages(report)]


def render_recordings_report(project_directory: Path) -> None:
    """Images aligned per recording and every message about them; follows a running calculation.

    A new alignment that is not finished or failed is shown above the report of the valid model."""
    from samcloud.colmap.capture_sources import load_report

    box = ui.column().classes("w-full items-center gap-1 q-mt-md").props("role=status aria-live=polite").mark("recordings-report")
    shown: dict[str, Any] = {}

    def refresh() -> None:
        reports = {"title_unpublished": load_report(project_directory, unpublished=True), "title": load_report(project_directory)}
        if reports == shown:
            return
        shown.update(reports)
        box.clear()
        with box:
            for title, report in reports.items():
                if report is not None:
                    show(title, report)

    def show(title: str, report: Mapping[str, Any]) -> None:
        rows, notes = report_lines(report)
        with ui.column().classes("w-full items-center gap-1"):
            ui.label(t(f"projects.recordings.report.{title}")).classes("text-sm font-medium")
            for adopted, text in rows:
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.icon("check_circle" if adopted else "cancel").classes(
                        "text-positive" if adopted else "text-negative").style("font-size: 18px")
                    state = t("projects.recordings.report.adopted" if adopted else "projects.recordings.report.not_adopted")
                    ui.label(f"{text} ({state})").classes("text-sm").style("overflow-wrap: anywhere")
            for text in notes:
                with ui.row().classes("items-start gap-1 no-wrap").style("max-width: 80%"):
                    ui.icon("warning").classes("text-warning").style("font-size: 18px")
                    ui.label(text).classes("text-sm text-left").style("overflow-wrap: anywhere")

    refresh()
    ui.timer(5.0, refresh)


class RecordingsEditor:
    """Editable list with "+ Video" and "+ Fotos"; ``value`` is the list of ``{type, projection, path}``."""

    def __init__(self, value: Sequence[Mapping[str, Any]] = (), *, panorama: Callable[[], bool], enabled: bool = True) -> None:
        self._panorama = panorama
        self._enabled = enabled
        self._items: list[dict[str, Any]] = []
        self._info: list[tuple[dict[str, Any], Any]] = []
        self._handlers: list[Callable[[Any], None]] = []
        with ui.column().classes("w-full gap-2").mark("recordings") as self.root:
            ui.label(t("projects.recordings.title")).classes("text-base font-medium")
            self._list = ui.column().classes("w-full gap-2")
            self._empty = ui.label(t("projects.recordings.empty")).classes("sam-muted text-sm")
            with ui.row().classes("gap-2") as buttons:
                ui.button(t("projects.recordings.add_video"), icon="add", on_click=lambda: self.add(VIDEO)).props(
                    "outline").mark("add-video")
                ui.button(t("projects.recordings.add_photos"), icon="add", on_click=lambda: self.add(PHOTOS)).props(
                    "outline").mark("add-photos")
            buttons.set_visibility(enabled)
            self._summary = ui.label().classes("text-sm font-medium").props("aria-live=polite").mark("recordings-summary")
            self._tip = ui.label(t("projects.recordings.tip")).classes("sam-muted text-sm").mark("recordings-tip")
        self.value = value

    # ------------------------------------------------------------------------------------------- value

    @property
    def value(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._items]

    @value.setter
    def value(self, value: Sequence[Mapping[str, Any]]) -> None:
        self._items = [{"type": item["type"], "projection": item.get("projection") or AUTO, "path": item.get("path") or ""}
                       for item in value or ()]
        self.refresh()
        self._changed()

    @property
    def visible(self) -> bool:
        return self.root.visible

    def set_visibility(self, visible: bool) -> None:
        self.root.set_visibility(visible)

    def on_value_change(self, handler: Callable[[Any], None]) -> None:
        self._handlers.append(handler)

    def add(self, kind: str) -> None:
        self._items.append({"type": kind, "projection": AUTO, "path": ""})
        self.refresh()
        self._changed()

    def _remove(self, item: dict[str, Any]) -> None:
        self._items = [other for other in self._items if other is not item]
        self.refresh()
        self._changed()

    def _set(self, item: dict[str, Any], key: str, value: Any) -> None:
        item[key] = (value or "").strip()
        self._changed()

    def _changed(self) -> None:
        self._summary.set_text("")
        for _item, label in self._info:
            label.set_text("")
        for handler in self._handlers:
            handler(self)

    # ------------------------------------------------------------------------------------------ layout

    def refresh(self) -> None:
        """Draw the rows again, for example after the capture type changed."""
        self._list.clear()
        self._info = []
        with self._list:
            for number, item in enumerate(self._items, start=1):
                self._row(number, item)
        self._empty.set_visibility(not self._items)
        self._tip.set_visibility(bool(self._items))

    def _row(self, number: int, item: dict[str, Any]) -> None:
        video, panorama = item["type"] == VIDEO, self._panorama()
        label = t("projects.recordings.video" if video else "projects.recordings.photos", number=number)
        with ui.column().classes("w-full gap-1"):
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                ui.icon("movie" if video else "photo_library").classes("text-xl gt-xs")
                path = ui.input(
                    label, value=item["path"], placeholder="D:\\data\\clip.mp4" if video else "D:\\data\\photos",
                    on_change=lambda event: self._set(item, "path", event.value),
                ).classes("grow min-w-0").mark(f"recording-path-{number}")
                path.set_enabled(self._enabled)
                if self._enabled:
                    if video:
                        attach_file_button(path, t("projects.create.select_video_file"),
                                           [("Video", "*.mp4" if panorama else "*.mp4 *.mov *.m4v *.avi *.mkv"), ("All files", "*.*")])
                        attach_folder_button(path, t("projects.create.select_video_folder"), "video_library")
                    else:
                        attach_folder_button(path, t("projects.recordings.select_photos"))
            with ui.row().classes("w-full items-center gap-3"):
                if panorama:
                    ui.select(
                        {AUTO: t("projects.recordings.lens_auto"), EQUIRECTANGULAR: t("projects.recordings.lens_360"),
                         PERSPECTIVE: t("projects.recordings.lens_normal")},
                        label=t("projects.recordings.lens"), value=item["projection"],
                        on_change=lambda event: self._set(item, "projection", event.value),
                    ).props("dense").classes("w-56").mark(f"recording-lens-{number}").set_enabled(self._enabled)
                info = ui.label().classes("sam-muted text-sm").mark(f"recording-info-{number}")
                if self._enabled:
                    ui.button(icon="delete", on_click=lambda: self._remove(item)).props("flat round dense").classes("q-ml-auto").props(
                        f"aria-label='{t('projects.recordings.remove', name=label)}'").mark(f"recording-remove-{number}")
        self._info.append((item, info))

    def show_check(self, recordings: Sequence[Mapping[str, Any]]) -> None:
        """Show image count and resolution found by the pre-check; an outdated result (other list) is ignored."""
        filled = [(item, label) for item, label in self._info if item["path"]]
        if [item["path"] for item, _label in filled] != [item["path"] for item in recordings]:
            return
        for (_item, label), found in zip(filled, recordings):
            label.set_text(t(
                "projects.recordings.info_360" if found["projection"] == EQUIRECTANGULAR else "projects.recordings.info",
                images=format_count(int(found["count"] or 0), current_language()), width=found["width"], height=found["height"])
                + (f" – {t('projects.recordings.info_unused', **found['unused'])}" if found.get("unused") else ""))
        self._summary.set_text(recordings_summary(recordings))
