# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Fields of a laser scan project (E57) and the check of its files; used to create a project and in its settings.

The check runs as a separate process (``samcloud.scan.precheck``): reading 30 GB never blocks the page, and
cancelling ends it at once. Station and file names come from the files and are only ever shown as text.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
import json
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import subprocess
import sys
from threading import Thread
from typing import Any, Callable, Mapping, Sequence

from nicegui import background_tasks, run, ui

from samcloud.acquisition import preflight
from samcloud.acquisition.recordings import RecordingError
from samcloud.acquisition.scan import SCAN_DEFAULTS, SCENES, ScanError, check_scan, scan_crs_keys
from samcloud.app.components.native_dialogs import attach_file_button
from samcloud.app.components.recordings_editor import recording_error_text
from samcloud.app.i18n import current_language, t, translate_or
from samcloud.core.configuration import load_export_crs_presets
from samcloud.core.paths import PROJECT_ROOT
from samcloud.engine.eta import scan_time_range

LOGGER = logging.getLogger(__name__)
DEBOUNCE_SECONDS = 0.5
_GRID_DEFAULTS = {"indoor": SCAN_DEFAULTS["grid_indoor_m"], "outdoor": SCAN_DEFAULTS["grid_outdoor_m"]}
_DOUBTFUL = ("unclear", "measured_and_name_disagree")


def scan_error_text(error: Exception) -> str:
    """Display text of an error while a project is created or saved, for scans and recordings."""
    if isinstance(error, ScanError):
        return t(f"projects.scan.error.{error.key}", **error.params)
    return recording_error_text(error) if isinstance(error, RecordingError) else str(error)


def load_scan_inspection(project_directory: Path) -> dict[str, Any] | None:
    """The stored check of a project, or its stations as the import wrote them; ``None``: check the files again."""
    def read(path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    found = read(project_directory / "scan_inspection.json")
    if not {"files", "stations", "errors", "warnings", "mode"} <= found.keys():
        return None
    imported = read(project_directory / "products" / "scan_views.json").get("stations") or []
    if found.get("precheck"):
        scenes = {(s["file"], s["name"]): s["scene"] for s in imported if s.get("scene")}
        for station in found["precheck"]["stations"]:
            scene = scenes.get((station["file"], station["name"]))
            if scene and "scene" not in station:
                station["scene"] = scene
        return found
    origin = read(project_directory / "products" / "scan_origin.json")
    if not imported or not origin:
        return None  # an aborted import leaves neither stations nor a coordinate system
    points = {(s["file"], s["index"]): s["point_count"] for s in found["stations"]}
    found["precheck"] = {"crs": origin.get("detected_crs", origin.get("crs")), "stations": [
        {"index": s["index"], "name": s["name"], "label": s.get("label") or s["name"], "file": s["file"],
         "points": points.get((s["file"], s.get("scan"))), "images": s["images"],
         **({"scene": s["scene"]} if s.get("scene") else {})} for s in imported]}
    return found


def _names_by_place(stations: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int], str]:
    """Station names by file and position in it: a further file can change the names, but not the place."""
    count: Counter = Counter()
    names = {}
    for station in stations:
        names[station["file"], count[station["file"]]] = station["name"]
        count[station["file"]] += 1
    return names


def station_group(label: str) -> str:
    """Name without its running number: "01_Aussen 012" and "01_Aussen 013" form one group."""
    return re.sub(r"[\s_.\-]*\d+$", "", label) or label


def _command(files: Sequence[str], mode: str, scenes: bool) -> list[str]:
    return [sys.executable, "-m", "samcloud.scan.precheck", "--mode", mode, *(["--scenes"] if scenes else []), *files]


class _CheckProcess:
    """The running check; ``events`` receives its JSON lines and ``None`` at the end."""

    def __init__(self, files: Sequence[str], mode: str, scenes: bool) -> None:
        # Below normal priority: the page and running calculations go first.
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
        self.events: SimpleQueue = SimpleQueue()
        self.last_line = ""
        self.process = subprocess.Popen(
            _command(files, mode, scenes), cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=flags)
        Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            try:
                event = json.loads(line)
                event["event"]
            except (ValueError, KeyError, TypeError):
                self.last_line = line.strip() or self.last_line
                continue
            self.events.put(event)
        self.process.wait()
        self.events.put(None)

    def stop(self) -> None:
        if self.process.poll() is None:
            from samcloud.assistant.providers.claude_code import terminate_process_tree

            terminate_process_tree(self.process.pid)


class ScanForm:
    """E57 files, scanner type, indoor/outdoor, grid and coordinate system; ``value`` is ``acquisition.scan``."""

    def __init__(self, value: Mapping[str, Any] | None = None, *, inspection: Mapping[str, Any] | None = None,
                 files_enabled: bool = True, on_estimate: Callable[[preflight.PreflightResult | None], None] | None = None,
                 auto_dxf: Callable[[], bool] = lambda: True,
                 projects_directory: Callable[[], Path | str] | None = None) -> None:
        self._scan = {**SCAN_DEFAULTS, **(value or {})}
        self._files = [str(path) for path in self._scan["files"]] or [""]
        self._overrides: dict[str, str] = dict(self._scan["stations"] or {})
        self._files_enabled = files_enabled
        self._on_estimate = on_estimate
        self._auto_dxf = auto_dxf
        self._projects_directory = projects_directory
        self._handlers: list[Callable[[Any], None]] = []
        self._inspection: dict[str, Any] | None = dict(inspection) if inspection else None
        self._checked_for = self._check_key() if inspection else None
        self._places: tuple[str | None, dict[tuple[str, int], str]] = (None, {})  # of the previous check
        self._free: tuple[int | None, str] = (None, "")
        self._problem = ""
        self._scene_note = ""
        self._check: _CheckProcess | None = None
        self._version = 0
        self._shown: list[dict[str, Any]] = []
        self._build()
        self._draw_files()
        self._render()

    # ------------------------------------------------------------------------------------------- value

    @property
    def value(self) -> dict[str, Any]:
        return {"files": [path for path in self._files if path.strip()], "mode": self._mode.value, "scene": self._scene.value,
                "stations": dict(self._overrides), "crs": self._crs.value,
                **{f"grid_{name}_m": float(control.value or 0) / 1000 for name, control in self._grids.items()}}

    @value.setter
    def value(self, value: Mapping[str, Any]) -> None:
        """Restore unsaved values (settings page after a language change)."""
        self._files = [str(path) for path in value["files"]] or [""]
        self._overrides = dict(value["stations"])
        for control, key in ((self._mode, "mode"), (self._scene, "scene"), (self._crs, "crs")):
            control.value = value[key]
        for name, control in self._grids.items():
            control.value = round(value[f"grid_{name}_m"] * 1000, 3)
        self._draw_files()
        if self._check_key() != self._checked_for:
            self.schedule()
        else:
            self._render()

    @property
    def class_set(self) -> str:
        """Indoor or outdoor for the project as a whole; with "automatic" the majority of the stations."""
        if self._scene.value in SCENES:
            return self._scene.value
        scenes = Counter(self._station_scene(station) for station in self._stations())
        return "outdoor" if scenes["outdoor"] > scenes["indoor"] else "indoor"

    @property
    def scene(self) -> str:
        return self._scene.value

    @property
    def detected_crs(self) -> str | None:
        """Coordinate system the check or the import found in the files."""
        return self._precheck().get("crs")

    @property
    def rechecked(self) -> bool:
        """Whether files or scanner type changed since the form was opened."""
        return self._version > 0

    @property
    def inspection(self) -> dict[str, Any] | None:
        """The answer of the check with the storage estimate, as stored in ``scan_inspection.json``."""
        estimate = self._estimate()
        if estimate is None:
            return self._inspection
        return {**self._inspection, "estimate": {
            "peak_bytes": estimate.peak_typical, "peak_upper_bytes": estimate.peak_upper, "after_bytes": estimate.after,
            "free_bytes": estimate.free}}

    def on_value_change(self, handler: Callable[[Any], None]) -> None:
        self._handlers.append(handler)

    def set_visibility(self, visible: bool) -> None:
        self.root.set_visibility(visible)
        if not visible:
            self.cancel()

    def _check_key(self) -> tuple:
        return tuple(path.strip() for path in self._files if path.strip()), self._scan["mode"]

    # ------------------------------------------------------------------------------------------ layout

    def _build(self) -> None:
        with ui.column().classes("w-full gap-3").mark("scan-form") as self.root:
            ui.label(t("projects.scan.files")).classes("text-base font-medium")
            self._file_list = ui.column().classes("w-full gap-2")
            add = ui.button(t("projects.scan.add_file"), icon="add", on_click=self._add_file).props("outline").mark("scan-add-file")
            add.set_visibility(self._files_enabled)
            ui.label(t("projects.scan.files_hint")).classes("sam-muted text-sm")
            with ui.row().classes("w-full gap-x-6 gap-y-2"):
                self._mode = ui.select(
                    {key: t(f"projects.scan.mode.{key}") for key in ("auto", "static", "slam")},
                    label=t("projects.scan.mode.label"), value=self._scan["mode"], on_change=self._mode_changed,
                ).classes("w-full sm:w-72").mark("scan-mode")
                self._scene = ui.select(
                    {key: t(f"projects.scan.scene.{key}") for key in ("auto", *SCENES)},
                    label=t("projects.scan.scene.label"), value=self._scan["scene"], on_change=self._scene_changed,
                ).classes("w-full sm:w-72").mark("scan-scene")
                self._crs = ui.select(
                    _crs_options(), label=t("projects.scan.crs.label"), value=self._scan["crs"],
                    on_change=self._setting_changed).classes("w-full sm:w-72").mark("scan-crs")
                self._grids = {name: ui.number(
                    t(f"projects.scan.grid_{name}"), value=round(self._scan[f"grid_{name}_m"] * 1000, 3), min=1, max=1000,
                    step=1, suffix="mm", on_change=self._setting_changed,
                ).classes("w-full sm:w-72").mark(f"scan-grid-{name}") for name in SCENES}
            ui.label(t("projects.scan.grid_hint")).classes("sam-muted text-sm")
            with ui.row().classes("w-full items-center gap-x-3 gap-y-1").mark("scan-progress") as self._busy:
                ui.spinner(size="sm")
                self._busy_text = ui.label().classes("text-sm").style("font-variant-numeric: tabular-nums")
                ui.button(t("common.cancel"), icon="close", on_click=self.cancel).props("flat dense").mark("scan-cancel")
                self._bar = ui.linear_progress(0, show_value=False).props(
                    f'aria-label="{t("projects.scan.check.running")}"').classes("w-full")
            self._result = ui.column().classes("w-full gap-1").props("aria-live=polite role=status").mark("scan-result")
            self._build_stations()
        self._busy.set_visibility(False)

    def _build_stations(self) -> None:
        columns = [
            {"name": "label", "label": t("projects.scan.stations.name"), "field": "label", "align": "left",
             "classes": "q-px-xs", "headerClasses": "q-px-xs",
             "style": "white-space: normal; overflow-wrap: anywhere"},  # the only column that may break its text
            {"name": "scene", "label": t("projects.scan.scene.label"), "field": "scene", "align": "left",
             "classes": "q-px-xs", "headerClasses": "q-px-xs", "style": "white-space: pre", "headerStyle": "white-space: normal"},
            {"name": "points", "label": t("projects.scan.stations.points"), "field": "points", "align": "right",
             "classes": "gt-xs", "headerClasses": "gt-xs"},
            {"name": "images", "label": t("projects.scan.stations.images"), "field": "images", "align": "right",
             "classes": "gt-xs", "headerClasses": "gt-xs"},
        ]
        with ui.expansion(icon="place").classes("w-full").mark("scan-stations") as self._station_box:
            ui.label(t("projects.scan.stations.hint")).classes("sam-muted text-sm")
            with ui.row().classes("w-full gap-x-6 gap-y-1"):
                self._search = ui.input(t("projects.scan.stations.search"), on_change=self._filter_stations).props(
                    "clearable debounce=200").classes("w-full sm:w-72").mark("scan-station-search")
                self._group = ui.select([""], value="", label=t("projects.scan.stations.group"),
                                        on_change=self._filter_stations).classes("w-full sm:w-72").mark("scan-station-group")
            with ui.row().classes("w-full items-center gap-2"):
                self._target = ui.label().classes("text-sm").props("aria-live=polite").mark("scan-station-target")
                self._bulk = [ui.button(
                    t(f"projects.scan.stations.set_{scene}"), on_click=lambda scene=scene: self._override(scene),
                ).props("outline dense").classes("q-px-sm").mark(f"scan-set-{scene}") for scene in ("auto", *SCENES)]
            self._table = ui.table(columns=columns, rows=[], row_key="id", selection="multiple", pagination=0,
                                   on_select=lambda _event: self._show_target()).props(
                "virtual-scroll hide-bottom flat dense").classes("w-full").style(
                "max-height: 22rem; background: transparent").mark("scan-station-table")
            all_label = json.dumps(t("projects.scan.stations.select_all")).replace("'", "&#39;")
            self._table.add_slot(
                "header-selection", f"<q-checkbox v-model='props.selected' :aria-label='{all_label}' />")
            self._table.add_slot("body-selection", '<q-checkbox v-model="props.selected" :aria-label="props.row.label" />')

    def _draw_files(self, focus: int | None = None, on_remove: bool = False) -> None:
        """Draw the rows; the keyboard focus goes to file ``focus`` or, with ``on_remove``, to its remove button."""
        self._file_list.clear()
        target = None
        with self._file_list:
            for number, path in enumerate(self._files, start=1):
                label = t("projects.scan.file", number=number)
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    ui.icon("view_in_ar").classes("text-xl gt-xs")
                    field = ui.input(
                        label, value=path, placeholder="D:\\data\\scan.e57",
                        on_change=lambda event, index=number - 1: self._set_file(index, event.value),
                    ).classes("grow min-w-0").mark(f"scan-file-{number}")
                    field.set_enabled(self._files_enabled)
                    if number - 1 == focus:
                        target = field
                    if self._files_enabled:
                        attach_file_button(field, t("projects.scan.select_file"), [("E57", "*.e57")], "folder_open")
                        if len(self._files) > 1:
                            remove = ui.button(icon="delete", on_click=lambda index=number - 1: self._remove_file(index)).props(
                                f"flat round dense aria-label='{t('projects.recordings.remove', name=label)}'").mark(
                                f"scan-remove-{number}")
                            if number - 1 == focus and on_remove:
                                target = remove
        if target is not None:
            _focus(target)

    # ----------------------------------------------------------------------------------------- changes

    def _add_file(self) -> None:
        self._files.append("")
        self._draw_files(focus=len(self._files) - 1)

    def _remove_file(self, index: int) -> None:
        del self._files[index]
        self._draw_files(focus=min(index, len(self._files) - 1), on_remove=True)
        self.schedule()

    def _set_file(self, index: int, value: str | None) -> None:
        self._files[index] = value or ""
        self.schedule()

    def _mode_changed(self, event: Any) -> None:
        self._scan["mode"] = event.value
        self.schedule()

    def _scene_changed(self, _event: Any) -> None:
        if self._scene.value != "auto" and self._inspection:
            self.cancel()
        elif self._scene.value == "auto" and self._inspection and not self._found_scenes() and not self._check:
            self.schedule()
        self._render()
        self._changed()

    def _setting_changed(self, _event: Any) -> None:
        self.show_estimate()
        self._changed()

    def _changed(self) -> None:
        for handler in self._handlers:
            handler(self)

    # ------------------------------------------------------------------------------------------- check

    def schedule(self) -> None:
        """Check the files again; a newer call invalidates every older run."""
        self._version += 1
        if self._stations():
            self._places = self._inspection["mode"], _names_by_place(self._stations())
        self._inspection = self._checked_for = None
        self._problem = self._scene_note = ""
        self._busy.set_visibility(False)
        self._render()
        self._changed()
        if any(path.strip() for path in self._files):
            background_tasks.create(self._run(self._version), name="scan-precheck")

    def cancel(self) -> None:
        """Stop a running check. A finished header check stays valid, only the indoor/outdoor preview is missing."""
        if not self._busy.visible:
            return
        self._version += 1
        self._busy.set_visibility(False)
        if self._inspection:
            self._scene_note = t("projects.scan.scene.not_checked") if self._scene.value == "auto" else ""
        else:
            self._problem = t("projects.scan.check.cancelled")
        self._render()

    async def _run(self, version: int) -> None:
        def outdated() -> bool:
            return version != self._version or self.root.is_deleted

        self._show_busy(t("projects.scan.check.headers"), None)
        await asyncio.sleep(DEBOUNCE_SECONDS)
        if outdated():
            return
        key, check = self._check_key(), None
        try:
            files = (await run.io_bound(check_scan, self.value))["files"]
            if outdated():
                return
            check = self._check = await run.io_bound(_CheckProcess, files, key[1], self._scene.value == "auto")
            while not outdated():
                try:
                    event = check.events.get_nowait()
                except Empty:
                    await asyncio.sleep(.1)
                    continue
                if event is None:
                    if self._inspection is None:
                        LOGGER.warning("scan check failed: %s", check.last_line)
                        self._problem = t("projects.scan.check.failed")
                    elif self._scene.value == "auto" and not self._found_scenes() and not self._scene_note:
                        self._scene_note = t("projects.scan.scene.not_checked")
                    break
                if event["event"] == "inspection":
                    directory = self._projects_directory() if self._projects_directory else None
                    if directory is not None:
                        self._free = await run.io_bound(preflight.free_space, directory)
                        if outdated():
                            return
                    self._checked_for = key
                self._apply(event)
        except ScanError as error:
            if not outdated():
                self._problem = scan_error_text(error)
        except OSError as error:
            LOGGER.warning("scan check could not start: %s", error)
            if not outdated():
                self._problem = t("projects.scan.check.failed")
        finally:
            if check is not None:
                if self._check is check:
                    self._check = None
                background_tasks.create(run.io_bound(check.stop), name="scan-precheck-stop")
            if not outdated():
                self._busy.set_visibility(False)
                self._render()
                self._changed()

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event["event"]
        if kind == "inspection":
            self._inspection = event["result"]
            self._follow_names()
            if self._inspection["importable"] and self._scene.value == "auto":
                self._show_busy(t("projects.scan.scene.running"), None)
            self._render()
            self._changed()
        elif kind == "progress":
            self._show_busy(t("projects.scan.scene.progress", done=event["done"], total=event["total"]),
                            event["done"] / max(event["total"], 1))
        elif kind == "scenes":
            found = {item["index"]: item for item in event["stations"]}
            for station in self._stations():
                station.update({name: value for name, value in found.get(station["index"], {}).items() if name != "index"})
            self._render()
        elif kind == "scenes_unavailable":
            LOGGER.info("no indoor/outdoor preview: %s", event.get("detail"))
            self._scene_note = t("projects.scan.scene.not_checked")

    def _follow_names(self) -> None:
        """Keep the choices per station when another list of files changed the names."""
        mode, before = self._places
        if not self._stations() or self._inspection["mode"] != mode:
            return
        now = _names_by_place(self._stations())
        places = {name: place for place, name in before.items()}
        self._overrides = {now[places[name]] if name in places else name: scene for name, scene in self._overrides.items()
                           if name not in places or places[name] in now}

    def _show_busy(self, text: str, share: float | None) -> None:
        self._busy_text.set_text(text)
        self._bar.set_visibility(share is not None)
        self._bar.set_value(share or 0)
        self._busy.set_visibility(True)

    async def wait_for_headers(self) -> None:
        """Wait until the running header check has an answer; the indoor/outdoor preview may go on."""
        if self._checked_for != self._check_key() and not self._busy.visible:
            self.schedule()
            await asyncio.sleep(0)
        version = self._version
        while version == self._version and self._busy.visible and self._inspection is None and not self.root.is_deleted:
            await asyncio.sleep(.1)

    def require_usable(self) -> None:
        """Raise the reason why no project can be made of these files yet (missing check, errors, no space)."""
        check_scan(self.value)
        if self._inspection is None or self._checked_for != self._check_key():
            raise ScanError("not_checked", "The files were not checked")
        if not self._inspection["importable"]:
            raise ScanError("not_importable", "The scan cannot be imported")
        estimate = self._estimate()
        if estimate is not None and estimate.status == "short":
            lang = current_language()
            raise ScanError("no_space", "Not enough free disk space", needed=preflight.format_gb(estimate.peak_typical, lang),
                            free=preflight.format_gb(estimate.free or 0, lang), drive=estimate.free_drive)

    # -------------------------------------------------------------------------------------- the result

    def _precheck(self) -> dict[str, Any]:
        return (self._inspection or {}).get("precheck") or {}

    def _stations(self) -> list[dict[str, Any]]:
        return self._precheck().get("stations") or []

    def _found_scenes(self) -> bool:
        return any("scene" in station for station in self._stations())

    def _station_scene(self, station: Mapping[str, Any]) -> str | None:
        """Manual choice, then the setting for all stations, then what the check found."""
        if station["name"] in self._overrides:
            return self._overrides[station["name"]]
        return self._scene.value if self._scene.value != "auto" else station.get("scene")

    def _estimate(self) -> preflight.PreflightResult | None:
        found = self._precheck()
        if not found or not self._projects_directory:
            return None
        free, drive = self._free
        estimate = preflight.estimate_scan(
            self._inspection["point_count"], found["images"], found["picture_bytes"], slam=self._inspection["mode"] == "slam",
            grids={name: float(control.value or 0) / 1000 for name, control in self._grids.items()
                   if self._scene.value in ("auto", name)},
            defaults=_GRID_DEFAULTS, free_bytes=free, free_drive=drive)
        return replace(estimate, time_range=scan_time_range(
            self._inspection["point_count"], found["images"], PROJECT_ROOT / "projects" / ".samcloud_stage_rates.json",
            auto_dxf=self._auto_dxf()))

    def show_estimate(self) -> None:
        if self._on_estimate:
            self._on_estimate(self._estimate())

    def _render(self) -> None:
        for name, control in self._grids.items():
            control.set_visibility(self._scene.value in ("auto", name) or name in self._overrides.values())
        self._result.clear()
        with self._result:
            if self._problem:
                _line("error", self._problem)
            if self._inspection:
                self._render_inspection(self._inspection)
        stations = self._stations()
        self._station_box.set_visibility(bool(stations))
        self._station_box.set_text(t("projects.scan.stations.title", count=len(stations)))
        groups = sorted({station_group(station["label"]) for station in stations})
        options = {"": t("projects.scan.stations.all_groups"), **{group: group for group in groups if group}}
        self._group.set_options(options, value=self._group.value if self._group.value in options else "")
        self._group.set_visibility(1 < len(groups) < len(stations))
        self._filter_stations()
        self.show_estimate()

    def _render_inspection(self, found: Mapping[str, Any]) -> None:
        for text in dict.fromkeys(_error_text(error) for error in found["errors"]):
            _line("error", text)
        if found["mode"]:
            manual = found["requested"] != "auto"
            ui.label(t(f"projects.scan.found_{'manual' if manual else 'auto'}", type=t(f"projects.scan.mode.{found['mode']}"),
                       facts=self._facts(found))).classes("text-base font-medium").mark("scan-headline")
            self._render_scenes()
            _render_reasons(found)
        for code, count in Counter(warning["code"] for warning in found["warnings"]
                                   if warning["code"] != "stations_without_image").items():
            _line("warning", t(f"projects.scan.warning.{code}", count=count))
        for warning in found["warnings"]:
            if warning["code"] == "stations_without_image" and found["importable"]:
                _render_missing_images(warning["stations"], many_files=len(found["files"]) > 1)

    def _facts(self, found: Mapping[str, Any]) -> str:
        lang = current_language()
        stations = self._stations()
        parts = [t("projects.scan.fact_virtual" if found["mode"] == "slam" else "projects.scan.fact_stations",
                   count=preflight.format_count(len(stations), lang))] if stations else []
        parts += [t("projects.scan.fact_images", count=preflight.format_count(found["image_count"], lang)),
                  t("projects.scan.fact_points", count=preflight.format_millions(found["point_count"], lang))]
        return ", ".join(parts)

    def _render_scenes(self) -> None:
        stations = self._stations()
        if not stations:
            return
        scenes = Counter(self._station_scene(station) for station in stations)
        if scenes[None] == len(stations):
            if self._scene_note:
                _line("info", self._scene_note)
            return
        kind = "mixed" if scenes["indoor"] and scenes["outdoor"] else "outdoor" if scenes["outdoor"] else "indoor"
        ui.label(t("projects.scan.scene.summary", kind=t(f"projects.scan.scene.kind_{kind}"), indoor=scenes["indoor"],
                   outdoor=scenes["outdoor"])).classes("text-sm").mark("scan-scene-summary")
        doubtful = sum(self._doubtful(station) for station in stations)
        if doubtful:
            _line("info", t("projects.scan.scene.doubtful", count=doubtful))

    def _doubtful(self, station: Mapping[str, Any]) -> bool:
        return (self._scene.value == "auto" and station["name"] not in self._overrides
                and station.get("reason") in _DOUBTFUL)

    # ---------------------------------------------------------------------------------------- stations

    def _filter_stations(self, _event: Any = None) -> None:
        text, group = (self._search.value or "").strip().casefold(), self._group.value or ""
        self._shown = [
            station for station in self._stations()
            if (not group or station_group(station["label"]) == group)
            and text in f"{station['label']} {station['name']}".casefold()]
        lang, many = current_language(), len((self._inspection or {}).get("files", ())) > 1
        same_label = Counter((station["file"], station["label"]) for station in self._stations())
        rows = []
        for station in self._shown:
            label = station["label"]
            if same_label[station["file"], label] > 1 and label != station["name"]:
                label = f"{label} ({station['name']})"
            scene = self._station_scene(station)
            source = "manual" if station["name"] in self._overrides else "doubtful" if self._doubtful(station) else ""
            scene_text = t(f"projects.scan.scene.{scene}") if scene else t("projects.scan.scene.open")
            rows.append({
                "id": station["index"], "label": f"{label} · {Path(station['file']).name}" if many else label,
                "scene": f"{scene_text}\n({t(f'projects.scan.scene.{source}')})" if source else scene_text,
                "points": "–" if station["points"] is None else preflight.format_count(station["points"], lang),
                "images": station["images"]})
        chosen = {row["id"] for row in self._table.selected}  # stay chosen when the indoor/outdoor preview arrives
        self._table.rows = rows
        self._table.selected = [row for row in rows if row["id"] in chosen]
        self._show_target()

    def _targets(self) -> list[dict[str, Any]]:
        chosen = {row["id"] for row in self._table.selected}
        return [station for station in self._shown if station["index"] in chosen] if chosen else self._shown

    def _show_target(self) -> None:
        count = len(self._targets())
        self._target.set_text(t(f"projects.scan.stations.{'selected' if self._table.selected else 'shown'}", count=count))
        for button in self._bulk:
            button.set_enabled(count > 0)

    def _override(self, scene: str) -> None:
        for station in self._targets():
            if scene == "auto":
                self._overrides.pop(station["name"], None)
            else:
                self._overrides[station["name"]] = scene
        self._render()
        self._changed()


def _focus(element: ui.element) -> None:
    """Move the keyboard focus to an element that the page is about to show."""
    element.client.run_javascript(
        f"setTimeout(() => {{const e = getHtmlElement({element.id}); (e?.querySelector('input') ?? e)?.focus()}}, 100)")


def _crs_options() -> dict[str, str]:
    presets = load_export_crs_presets()
    return {key: str(presets[key]["label"]) if key in presets else t(f"projects.scan.crs.{key}") for key in scan_crs_keys()}


def _line(kind: str, text: str) -> None:
    icon, colour = {"error": ("error", "text-negative"), "warning": ("warning", "text-warning"),
                    "info": ("info", "sam-muted")}[kind]
    with ui.row().classes("items-start gap-1 no-wrap"):
        ui.icon(icon).classes(f"text-base {colour}").props("aria-hidden=true").style("margin-top: 2px")
        ui.label(text).classes("text-sm").style("overflow-wrap: anywhere").mark(f"scan-{kind}")


def _error_text(error: Mapping[str, Any]) -> str:
    text = translate_or(f"projects.scan.error.{error['code']}", t("projects.scan.check.failed"))
    return f"{Path(error['file']).name}: {text}" if error.get("file") else text


def _render_reasons(found: Mapping[str, Any]) -> None:
    """Why the files count as static or mobile, one line per rule."""
    with ui.expansion(t("projects.scan.reasons")).props("dense").classes("w-full").mark("scan-reasons"):
        for rule in found["rules"]:
            value = rule["value"]
            params = {
                "a": lambda: {"images": value["valid_images"], "blocks": value["data3d_blocks"]},
                "b": lambda: {"share": round(100 * value["affected_image_share"]),
                              "blocks": round(100 * value["separated_block_share"])},
                "c": lambda: {"count": len(value)},
                "e": lambda: {"missing": len(value["without_scanner_pose"]), "blocks": value["scan_count"]},
            }.get(rule["id"])
            if params is None:
                continue
            text = t(f"projects.scan.rule.{rule['id']}", **params())
            if len(found["files"]) > 1:
                text = f"{Path(rule['file']).name}: {text}"
            verdict = t(f"projects.scan.rule.{'mobile' if rule['hit'] else 'static'}")
            ui.label(f"{text} – {verdict}").classes("text-sm").style("overflow-wrap: anywhere")


def _render_missing_images(stations: Sequence[Mapping[str, Any]], *, many_files: bool) -> None:
    _line("warning", t("projects.scan.warning.stations_without_image", count=len(stations)))
    names = ", ".join(f"{station.get('label') or station['name']}"
                      + (f" ({Path(station['file']).name})" if many_files else "") for station in stations)
    if len(stations) <= 5:
        ui.label(names).classes("text-sm sam-muted q-ml-lg").style("overflow-wrap: anywhere").mark("scan-missing-images")
        return
    with ui.expansion(t("projects.scan.missing_list")).props("dense").classes("w-full"):
        ui.label(names).classes("text-sm").style("overflow-wrap: anywhere").mark("scan-missing-images")
