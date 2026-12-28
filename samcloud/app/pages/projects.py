# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project creation and reopening page."""

import tempfile
from datetime import datetime
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from nicegui import events, run, ui

from samcloud.acquisition.preflight import PreflightResult
from samcloud.acquisition.recordings import RECORDING_CAPTURE_TYPES, is_combined, project_recordings
from samcloud.acquisition.scan import SCAN
from samcloud.app import splat_jobs
from samcloud.app.i18n import catalogue, current_language, t, translate_or
from samcloud.app.components.assistant_settings import (
    account_line,
    choice_options,
    claude_controls,
    provider_options,
    provider_question_card,
)
from samcloud.app.components.project_focus import FocusField
from samcloud.app.components.model_picker import (
    bind_effort,
    provider_notice,
    resolve_provider_default,
    save_project_ai,
)
from samcloud.app.components.native_dialogs import (
    attach_file_button,
    attach_folder_button,
)
from samcloud.app.components.preflight import PreflightPanel
from samcloud.app.components.recordings_editor import RecordingsEditor, recording_error_text, recordings_summary
from samcloud.app.components.splat_section import licence_note, quality_options, trainer_note, trainer_options
from samcloud.app.components.scan_form import ScanForm, scan_error_text
from samcloud.app.control_point_text import control_point_error_text
from samcloud.app.layout import render_page
from samcloud.assistant import credentials as ai_creds
from samcloud.assistant import focus as project_focus
from samcloud.assistant.providers import get_provider
from samcloud.assistant.settings import (
    AUTO_OPUS,
    CLAUDE_PROVIDERS,
    CLOUD_PROVIDERS,
    DEFAULT_PROVIDER,
    AssistantSettings,
    effective_model,
    load_settings,
    normalize_apply_mode,
    normalize_effort,
    provider_default_model,
)
from samcloud.app.pages.control_points import crs_options, local_crs_hint
from samcloud.app.state import state
from samcloud.classification.custom import standard_classes
from samcloud.control_points.repository import read_control_points
from samcloud.core.configuration import load_global_config
from samcloud.core.project_deletion import delete_project
from samcloud.core.project_manager import PROJECT_FILENAME, CoordinateSystemMismatch, default_apriltags, default_splat
from samcloud.core.storage import DEFAULT_STORAGE
from samcloud.share.job import delete_all_shares, online_shares, share_running
from samcloud.share.ui import _format_date as format_share_date
from samcloud.app.workflow_results import job_alive, shown_workflow
from samcloud.splat.licence import licence_status
from samcloud.splat.settings import DEFAULT_QUALITY, DEFAULT_TRAINER, write_splat_settings


class TranslatedOptions(Mapping):
    """Option mapping with fixed values whose labels resolve in the current UI language on every access.

    Keys (the internal option values) never change; only the displayed labels are translated.
    Pass ``dict(options)`` to ``ui.select`` so the labels are resolved at render time.
    """

    def __init__(self, label_keys: Mapping[Any, str]) -> None:
        self.label_keys = dict(label_keys)

    def __getitem__(self, value: Any) -> str:
        return t(self.label_keys[value])

    def __iter__(self) -> Iterator[Any]:
        return iter(self.label_keys)

    def __len__(self) -> int:
        return len(self.label_keys)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({dict(self)!r})"


STORAGE_OPTIONS = TranslatedOptions(
    {
        "keep_control_point_inputs": "projects.storage.keep_control_point_inputs",
        "keep_classification_inputs": "projects.storage.keep_classification_inputs",
        "keep_refinement_inputs": "projects.storage.keep_refinement_inputs",
        "keep_processing_cache": "projects.storage.keep_processing_cache",
    }
)


CREATION_DEPTH_MODELS = TranslatedOptions(
    {
        "moge2": "projects.create.depth_moge2",
        "small": "projects.create.depth_small",
        "large": "projects.create.depth_large",
    }
)


ENGINE_OPTIONS = TranslatedOptions(
    {
        "sam3": "projects.engine.sam3",
        "flurseg": "projects.engine.flurseg",
    }
)
CAPTURE_TYPE_OPTIONS = TranslatedOptions(
    {
        "drone_gps": "projects.capture_type.drone_gps",
        "camera": "projects.capture_type.camera",
        "panorama_360": "projects.capture_type.panorama_360",
        "scan": "projects.capture_type.scan",
    }
)
CLASS_SET_OPTIONS = TranslatedOptions(
    {
        "auto": "projects.class_set.auto",
        "indoor": "projects.class_set.indoor",
        "outdoor": "projects.class_set.outdoor",
        "both": "projects.class_set.both",
    }
)
CONTROL_POINTS_MODE_OPTIONS = TranslatedOptions(
    {
        "auto": "projects.control_points_mode.auto",
        "none": "projects.control_points_mode.none",
        "after_alignment": "projects.control_points_mode.after_alignment",
    }
)


class _ControlPointUpload:
    """Keep the preview and the file supplied to project creation in sync."""

    def __init__(self, capture_type: ui.select, mode: ui.select) -> None:
        self.data: bytes | None = None
        self.problem = ""
        self.revision = 0
        self.pending_revision: int | None = None
        with ui.column().classes("w-full gap-2") as self.fields:
            self.upload = ui.upload(
                label=t("projects.create.points_upload"), auto_upload=True,
                on_begin_upload=self._begin, on_upload=self._receive,
                on_rejected=lambda: self._fail(t("projects.create.points_format")),
            ).props("accept=.csv,.txt,.dat").classes("w-full max-w-md").mark("control-points-upload")
            ui.label(t("projects.create.points_format")).classes("sam-muted text-sm")
            self.crs = ui.select(
                crs_options(), label=t("control_points.coordinates.crs_label"), value="EPSG:2056+5728",
            ).classes("w-full max-w-md").mark("control-points-crs")
            ui.label(local_crs_hint()).classes("sam-muted text-sm").bind_visibility_from(
                self.crs, "value", lambda value: value == "LOCAL")
            with ui.row().classes("items-center gap-2") as self.details:
                self.summary = ui.label().classes("text-sm break-all").mark("control-points-summary")
                ui.button(t("common.remove"), on_click=self.clear).props("outline").mark("control-points-remove")
            self.details.set_visibility(False)

        def update_visibility() -> None:
            visible = capture_type.value != SCAN and mode.value != "none"
            self.fields.set_visibility(visible)
            if not visible:
                self.clear()

        capture_type.on_value_change(update_visibility)
        mode.on_value_change(update_visibility)
        update_visibility()

    def clear(self) -> None:
        self.revision += 1
        self.data = None
        self.problem = ""
        self.details.set_visibility(False)
        self.upload.reset()

    def _begin(self) -> None:
        self.revision += 1
        self.data = None
        self.pending_revision = self.revision
        self.problem = t("projects.create.points_checking")
        self.details.set_visibility(False)

    def _fail(self, message: str) -> None:
        self.clear()
        self.problem = t("projects.create.points_invalid", error=message)
        self.summary.set_text(self.problem)
        self.summary.classes(add="text-red-4")
        self.details.set_visibility(True)
        ui.notify(self.problem, type="negative")

    async def _receive(self, event: events.UploadEventArguments) -> None:
        if self.pending_revision is None:
            self._begin()
        revision, self.pending_revision = self.pending_revision, None
        if revision != self.revision or not self.fields.visible:
            return
        try:
            data = await event.file.read()
            if revision != self.revision:  # removed or switched to a scan during the upload
                return
            points = read_control_points(data)
        except (OSError, ValueError) as error:
            if revision == self.revision:
                self._fail(control_point_error_text(error))
            return
        self.data = data
        self.problem = ""
        names = ", ".join(points["name"].head(5))
        self.summary.set_text(f"{event.file.name} · {t('common.points', count=len(points))} · {names}")
        self.summary.classes(remove="text-red-4")
        self.details.set_visibility(True)
        self.upload.reset()


class _ClassEditor:
    """SAM3 class editor on the create-project card: edit standard prompts, add own classes."""

    def __init__(self) -> None:
        self.class_set = ""
        self.engine = ""
        self.prompt_inputs: dict[str, tuple[ui.input, list[str]]] = {}
        self.added: list[dict] = []
        self.flurseg_note = ui.label(
            t(
                "projects.class_editor.flurseg_note",
                summary=t("projects.class_editor.flurseg_summary"),
            )
        ).classes("text-sm text-slate-400 max-w-[52rem]")
        self.expansion = ui.expansion(
            t("projects.class_editor.title"), icon="tune"
        ).classes("w-full")
        with self.expansion:
            self.hint = ui.label(t("projects.class_editor.hint")).classes("text-sm text-slate-400")
            self.standard_column = ui.column().classes("w-full gap-1")
            ui.label(t("projects.class_editor.custom_classes")).classes(
                "text-base font-medium q-mt-md"
            )
            self.added_column = ui.column().classes("w-full gap-2")
            ui.button(
                t("projects.class_editor.add"), icon="add", on_click=self.add_class
            ).props("outline")

    def update(self, class_set: str, engine: str) -> None:
        sam = class_set == "indoor" or engine == "sam3"
        self.flurseg_note.set_visibility(not sam)
        self.expansion.set_visibility(sam)
        if sam and class_set != self.class_set:
            self.class_set = class_set
            self._render_standard()
            self.added.clear()
            self.added_column.clear()
        self.engine = engine

    def _render_standard(self) -> None:
        self.prompt_inputs.clear()
        self.standard_column.clear()
        with self.standard_column:
            for item in standard_classes(self.class_set):
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    label = translate_or(f"classes.{item['name']}", item["label"])
                    ui.label(f"{label} ({item['name']})").classes(
                        "text-sm w-64 shrink-0"
                    )
                    control = (
                        ui.input(value=", ".join(item["prompts"]))
                        .props("dense")
                        .classes("grow")
                    )
                self.prompt_inputs[item["name"]] = (control, item["prompts"])

    def add_class(self) -> None:
        entry: dict = {}
        with self.added_column:
            with ui.row().classes("w-full items-center gap-2 no-wrap") as row:
                entry["name"] = (
                    ui.input(
                        t("projects.class_editor.name"),
                        placeholder=t("projects.class_editor.name_placeholder"),
                    )
                    .props("dense")
                    .classes("w-44")
                )
                entry["label"] = (
                    ui.input(
                        t("projects.class_editor.label"),
                        placeholder=t("projects.class_editor.label_placeholder"),
                    )
                    .props("dense")
                    .classes("w-44")
                )
                entry["prompts"] = (
                    ui.input(
                        t("projects.class_editor.prompts"),
                        placeholder=t("projects.class_editor.prompts_placeholder"),
                    )
                    .props("dense")
                    .classes("grow")
                )
                entry["color"] = (
                    ui.color_input(t("projects.class_editor.color"), value="#FF00FF")
                    .props("dense")
                    .classes("w-36")
                )
                ui.button(
                    icon="delete", on_click=lambda: self._remove(entry, row)
                ).props("flat round dense")
        self.added.append(entry)

    def _remove(self, entry: dict, row) -> None:
        self.added.remove(entry)
        row.delete()

    def customization(self) -> dict | None:
        """Customisation for create_project; None for FlurSeg or when nothing changed."""
        if self.class_set != "indoor" and self.engine != "sam3":
            return None
        prompts = {}
        for name, (control, default) in self.prompt_inputs.items():
            values = [
                part.strip()
                for part in (control.value or "").split(",")
                if part.strip()
            ]
            if values != default:
                prompts[name] = values
        added = [
            {
                "name": entry["name"].value or "",
                "label": entry["label"].value or "",
                "prompts": entry["prompts"].value or entry["name"].value or "",
                "color": entry["color"].value or "#FF00FF",
            }
            for entry in self.added
        ]
        return {"prompts": prompts, "added": added} if prompts or added else None


def _bind_tag_default(capture_type: Any, class_set: Any, apriltag_switch: Any) -> None:
    tags_changed = False
    updating_tags = False

    def remember_tag_choice() -> None:
        nonlocal tags_changed
        if not updating_tags:
            tags_changed = True

    def update_tag_default() -> None:
        nonlocal updating_tags
        if tags_changed:
            return
        updating_tags = True
        try:
            apriltag_switch.value = default_apriltags(capture_type.value)
        finally:
            updating_tags = False

    apriltag_switch.on_value_change(remember_tag_choice)
    capture_type.on_value_change(update_tag_default)
    class_set.on_value_change(update_tag_default)


def creation_engine_and_auto_dxf(
    class_set: str | None, engine: str | None, auto_dxf: bool = True
) -> tuple[str, bool]:
    """Effective (engine, auto_dxf) for a new project from the dialog values.

    FlurSeg applies to the outdoor class set only; it delivers point clouds, so auto DXF/IFC is forced off.
    With SAM3 the user's choice of the switch counts (default ON)."""
    effective_engine = (engine or "sam3") if class_set == "outdoor" else "sam3"
    return effective_engine, bool(auto_dxf) and effective_engine != "flurseg"


def creation_ai_defaults() -> dict[str, Any]:
    """Default AI choice of a new project: the global settings (provider, model, effort). No network."""
    try:
        saved = load_settings()
        return {
            "provider": str(saved.provider or DEFAULT_PROVIDER),
            "model": (saved.model or AUTO_OPUS) if saved.provider in CLAUDE_PROVIDERS else effective_model(saved),
            "effort": normalize_effort(getattr(saved, "effort", "")),
        }
    except Exception:  # noqa: BLE001 - a broken settings file must not block the page
        return {"provider": DEFAULT_PROVIDER, "model": AUTO_OPUS, "effort": ""}


def create_project_with_ai(
    manager: Any,
    name: str,
    image_directory: str,
    *,
    ai_choice: dict[str, Any] | None = None,
    depth_model: str = "moge2",
    **kwargs: Any,
) -> Path:
    """Create the project with its depth model and optional AI preferences."""
    if depth_model not in CREATION_DEPTH_MODELS:
        raise ValueError(t("settings.errors.unsupported_depth_model"))
    directory = manager.create_project(name, image_directory, **kwargs)
    if kwargs.get("capture_type") != SCAN:  # a scan has measured depths
        project = manager.load(directory)
        refinement = project["settings"].setdefault("refinement", {})
        refinement.update(
            depth_model=depth_model,
            depth_usage="non_commercial" if depth_model == "large" else "commercial",
        )
        manager.save(directory, project)
    if ai_choice:
        try:
            save_project_ai(
                directory,
                provider=str(ai_choice.get("provider") or ""),
                model=str(ai_choice.get("model") or ""),
                effort=str(ai_choice.get("effort") or ""),
                chat_photos=bool(ai_choice.get("chat_photos", True)),
                apply_mode=str(ai_choice.get("apply_mode") or ""),
            )
        except (ValueError, OSError):
            # an invalid AI choice or an unwritable project never blocks project creation
            pass
    return Path(directory)


def render() -> None:
    """Render the persistent project manager."""

    def content() -> None:
        defaults = load_global_config("defaults.yml")
        panorama_defaults = defaults.get("acquisition", {}).get("panorama", {})
        with ui.card().classes("w-full"):
            ui.label(t("projects.create.title")).classes("text-lg font-medium")
            name = ui.input(
                t("projects.create.name"),
                placeholder=t("projects.create.name_placeholder"),
            )
            capture_type = ui.select(
                dict(CAPTURE_TYPE_OPTIONS),
                label=t("projects.create.capture_type"),
                value="drone_gps",
            ).classes("w-full sm:w-72")
            scan_form = ScanForm(
                on_estimate=lambda result: capture_type.value == SCAN
                and preflight_panel.apply(result or PreflightResult("empty")),
                projects_directory=lambda: state.projects.projects_directory,
                auto_dxf=lambda: bool(auto_dxf.value),
            )
            scan_form.set_visibility(False)
            class_set = ui.select(
                dict(CLASS_SET_OPTIONS),
                label=t("projects.create.class_set"),
                value="auto",
            )
            ui.label(t("projects.create.scene_auto_hint")).classes("sam-muted text-sm").mark("scene-auto-hint").bind_visibility_from(
                class_set, "value", lambda value: value == "auto" and capture_type.value != SCAN)
            classification_engine = (
                ui.select(
                    dict(ENGINE_OPTIONS),
                    label=t("projects.create.engine"),
                    value="sam3",
                )
                .classes("min-w-[26rem]")
                .bind_visibility_from(
                    class_set,
                    "value",
                    lambda value: value == "outdoor" and capture_type.value != SCAN,
                )
            )
            apriltag_switch = ui.switch(
                t("projects.create.apriltags"), value=default_apriltags(capture_type.value)
            ).mark("apriltag-switch")
            _bind_tag_default(capture_type, class_set, apriltag_switch)
            camera_outdoor_hint = (
                ui.label(t("projects.create.camera_outdoor_hint"))
                .classes("sam-muted text-sm")
                .mark("camera-outdoor-hint")
            )

            def update_camera_outdoor_hint() -> None:
                """Outdoor camera projects need control points; only indoor levels the floor automatically."""
                camera_outdoor_hint.set_visibility(
                    capture_type.value == "camera" and class_set.value == "outdoor"
                )

            capture_type.on_value_change(lambda _: update_camera_outdoor_hint())
            class_set.on_value_change(lambda _: update_camera_outdoor_hint())
            update_camera_outdoor_hint()
            tag_upload: dict[str, str | None] = {"path": None}
            with ui.column().classes("w-full gap-2") as tag_fields:
                with (
                    ui.column()
                    .classes("w-full gap-2")
                    .bind_visibility_from(apriltag_switch, "value")
                ):

                    async def receive_tag_coordinates(
                        event: events.UploadEventArguments,
                    ) -> None:
                        target = (
                            Path(tempfile.mkdtemp(prefix="samcloud_apriltags_"))
                            / "apriltags_upload.csv"
                        )
                        await event.file.save(target)
                        tag_upload["path"] = str(target)

                    ui.upload(
                        on_upload=receive_tag_coordinates,
                        auto_upload=True,
                        label=t("projects.create.tag_coordinates"),
                    ).props("accept=.csv,.txt").classes("w-full max-w-md").mark(
                        "apriltag-coords-upload"
                    )
                    tag_crs = (
                        ui.select(
                            crs_options(),
                            label=t("projects.create.tag_crs"),
                            value="EPSG:2056+5728",
                        )
                        .classes("w-full max-w-md")
                        .mark("apriltag-crs")
                    )
                    tag_crs_hint = (
                        ui.label(local_crs_hint())
                        .classes("sam-muted text-sm")
                        .mark("apriltag-crs-local-hint")
                    )
                    tag_crs_hint.set_visibility(False)
                    tag_crs.on_value_change(
                        lambda event: tag_crs_hint.set_visibility(
                            event.value == "LOCAL"
                        )
                    )
                    ui.label(t("projects.create.tag_hint")).classes("sam-muted text-sm")
            class_box = ui.column().classes("w-full gap-2")
            with class_box:
                class_editor = _ClassEditor()

            def update_class_editor() -> None:
                """The class lists differ inside and outside: own classes need a chosen scene ("both" uses the inside list)."""
                class_box.set_visibility(class_set.value != "auto")
                class_editor.update(
                    "outdoor" if class_set.value == "outdoor" else "indoor", classification_engine.value or "sam3"
                )

            class_set.on_value_change(lambda _: update_class_editor())
            classification_engine.on_value_change(lambda _: update_class_editor())
            update_class_editor()
            control_points_mode = ui.select(
                dict(CONTROL_POINTS_MODE_OPTIONS),
                label=t("projects.create.control_points"),
                value="auto",
            )
            point_upload = _ControlPointUpload(capture_type, control_points_mode)
            auto_dxf = ui.switch(t("projects.create.auto_dxf"), value=True).mark(
                "auto-dxf-switch"
            )

            def engine_and_auto_dxf() -> tuple[str, bool]:
                # A scan always uses SAM3, even after switching from a FlurSeg photo project.
                engine = "sam3" if capture_type.value == SCAN else classification_engine.value
                return creation_engine_and_auto_dxf(class_set.value, engine, auto_dxf.value)

            depth_model = ui.select(
                dict(CREATION_DEPTH_MODELS),
                label=t("settings.refinement.depth_model"),
                value="moge2",
            ).mark("create-depth-model")

            with ui.column().classes("w-full gap-1") as splat_box:
                splat_choices = {engine: default_splat(capture_type.value, engine, defaults) for engine in ENGINE_OPTIONS}
                splat_switch = ui.switch(t("splat.create.switch"), value=splat_choices["sam3"]).mark("create-splat")
                splat_switch.on_value_change(lambda event: splat_choices.update({engine_and_auto_dxf()[0]: event.value}))
                splat_ready = None
                with ui.column().classes("w-full gap-2 q-pl-md").bind_visibility_from(splat_switch, "value"):
                    splat_quality = ui.select(
                        quality_options(), label=t("splat.quality.label"), value=DEFAULT_QUALITY
                    ).classes("w-full max-w-md").mark("create-splat-quality")
                    ui.label(t("splat.create.hint")).classes("sam-muted text-sm max-w-[52rem]")

                    @ui.refreshable
                    def splat_notes() -> None:
                        nonlocal splat_ready
                        licence_note(licence_status(None, splat_trainer.value))
                        ready = trainer_note(splat_trainer.value, splat_notes.refresh)
                        changed = splat_ready is not None and ready != splat_ready
                        splat_ready = ready
                        if changed:
                            preflight_panel.schedule()

                    splat_trainer = ui.select(
                        trainer_options(), label=t("splat.trainer.label"), value=DEFAULT_TRAINER, on_change=splat_notes.refresh
                    ).classes("w-full max-w-md").mark("create-splat-trainer")
                    splat_notes()

            ai_defaults = creation_ai_defaults()
            try:
                ai_settings: Any = load_settings()
            except Exception:  # noqa: BLE001 - the defaults still let the project be created
                ai_settings = AssistantSettings()
            try:
                ai_credentials = ai_creds.load_ai_credentials()
            except Exception:  # noqa: BLE001
                ai_credentials = {}
            with ui.card().classes("w-full gap-2").mark("create-ai-card") as ai_card:
                ui.label(t("projects.create.ai_title")).classes(
                    "text-base font-medium"
                ).mark("create-ai-title")
                ai_question = ui.column().classes("w-full")
                create_ai_provider = (
                    ui.select(
                        provider_options(),
                        label=t("assistant.model_picker.provider"),
                        value=ai_defaults["provider"],
                    )
                    .classes("min-w-[16rem]")
                    .mark("create-ai-provider")
                )
                claude_select = ui.select({}, label=t("assistant.model_picker.model"), with_input=True).classes(
                    "w-full max-w-[32rem]"
                ).mark("create-claude-model")
                create_ai_model = (
                    ui.input(
                        t("assistant.model_picker.model_text"),
                        value="" if ai_defaults["provider"] in CLAUDE_PROVIDERS else ai_defaults["model"],
                    )
                    .classes("w-full max-w-[32rem]")
                    .mark("create-ai-model")
                )
                def selected_model() -> str:
                    return str(create_ai_model.value or "").strip() or str(claude_select.value or "")

                def fill_claude_select(value: str) -> None:
                    name = create_ai_provider.value
                    claude_select.set_visibility(name in CLAUDE_PROVIDERS)
                    if name in CLAUDE_PROVIDERS:
                        choices = choice_options(name, ai_settings, ai_credentials)
                        if choices:
                            claude_select.set_options(choices[0], value=value or AUTO_OPUS)
                    else:
                        claude_select.set_options({}, value=None)

                fill_claude_select(ai_defaults["model"])
                update_claude = claude_controls(create_ai_provider, claude_select, create_ai_model, ai_settings,
                                                 lambda: ai_credentials, lambda: on_create_ai_change())
                create_ai_model_hint = (
                    ui.label("")
                    .classes("text-sm text-warning")
                    .mark("create-ai-model-hint")
                )
                create_ai_model_hint.set_visibility(False)
                with (
                    ui.column()
                    .classes("w-full gap-1")
                    .mark("create-ai-effort-box") as create_ai_effort_box
                ):
                    create_ai_effort = (
                        ui.select({}, label=t("assistant.model_picker.effort"))
                        .classes("min-w-[16rem]")
                        .mark("create-ai-effort")
                    )
                with (
                    ui.row()
                    .classes(
                        "items-center gap-2 w-full rounded border border-warning p-2"
                    )
                    .mark("create-ai-notice") as create_ai_notice
                ):
                    ui.icon("build_circle").classes("text-warning")
                    create_ai_notice_text = (
                        ui.label("").classes("text-sm").mark("create-ai-notice-text")
                    )
                    ui.link(
                        t("assistant.model_picker.provider_setup"), "/settings"
                    ).mark("create-ai-notice-setup")
                create_ai_notice.set_visibility(False)
                with ui.column().classes("w-full") as create_ai_account:
                    refresh_account = account_line(lambda: ai_settings)

                account_known: list[bool] = []  # asked once, not on every change of the model
                update_effort = bind_effort(create_ai_effort, ai_defaults["provider"], ai_defaults["effort"])

                def refresh_create_ai_effort() -> None:
                    visible = update_effort(create_ai_provider.value, selected_model())
                    create_ai_effort_box.set_visibility(visible)
                    create_ai_effort.set_visibility(visible)

                def refresh_create_ai_hint() -> None:
                    """A cloud provider with no model known stays empty and says so (no id is invented)."""
                    missing = (
                        str(create_ai_provider.value or "") in CLOUD_PROVIDERS
                        and not selected_model()
                    )
                    create_ai_model_hint.set_text(
                        t("assistant.model_picker.model_unknown") if missing else ""
                    )
                    create_ai_model_hint.set_visibility(missing)

                def refresh_create_ai_notice() -> None:
                    provider = str(create_ai_provider.value or "")
                    if provider != "claude_code":
                        create_ai_account.set_visibility(False)
                    elif not create_ai_account.visible or not account_known:
                        account_known.append(True)
                        create_ai_account.set_visibility(True)
                        ui.timer(0.05, refresh_account, once=True)
                    key = provider_notice(provider, ai_settings, ai_credentials)
                    if not key:
                        create_ai_notice.set_visibility(False)
                        return
                    display = provider_options().get(provider, provider)
                    create_ai_notice_text.set_text(t(key, provider=display))
                    create_ai_notice.set_visibility(True)

                def on_create_ai_change(*_: Any) -> None:
                    update_claude()
                    refresh_create_ai_effort()
                    refresh_create_ai_hint()
                    refresh_create_ai_notice()

                def on_create_ai_provider_change(*_: Any) -> None:
                    # Switching the provider must not keep another provider's model name.
                    name = str(create_ai_provider.value or "")
                    create_ai_model.value = ""
                    # Known default without a request (Claude / Ollama / configured default_models fallback).
                    fallback = provider_default_model(name, ai_settings)
                    fill_claude_select(fallback)
                    create_ai_model.value = "" if name in CLAUDE_PROVIDERS else fallback
                    on_create_ai_change()
                    if name in ("openai", "openrouter"):

                        async def _live_default() -> None:
                            value = await resolve_provider_default(
                                name,
                                ai_settings,
                                ai_credentials,
                                provider_factory=get_provider,
                            )
                            if str(create_ai_provider.value or "") != name:
                                return  # the user changed the provider again while loading
                            current = str(create_ai_model.value or "").strip()
                            if current and current != fallback:
                                return  # the user already typed a model
                            if value and value != current:
                                create_ai_model.value = value
                                on_create_ai_change()

                        ui.timer(0, _live_default, once=True)

                create_ai_provider.on_value_change(on_create_ai_provider_change)
                create_ai_model.on_value_change(on_create_ai_change)
                claude_select.on_value_change(on_create_ai_change)
                refresh_create_ai_effort()
                refresh_create_ai_hint()
                refresh_create_ai_notice()

                def on_provider_switched(settings: Any) -> None:
                    nonlocal ai_settings
                    ai_settings = settings
                    create_ai_provider.set_value(settings.provider)
                    fill_claude_select(settings.model)
                    on_create_ai_change()

                with ai_question:
                    provider_question_card(on_provider_switched)

                focus_field = (
                    FocusField({"auto": None, "both": "indoor"}.get(class_set.value, class_set.value))
                    if getattr(ai_settings, "enabled", False)
                    else None
                )
                if focus_field is not None:
                    class_set.on_value_change(
                        lambda event: focus_field.set_class_set({"auto": None, "both": "indoor"}.get(event.value, event.value))
                    )

            def update_creation_options() -> None:
                engine, enabled = engine_and_auto_dxf()
                splat_switch.value = splat_choices[engine]
                auto_dxf.set_visibility(engine != "flurseg")
                ai_card.set_visibility(enabled)

            for control in (capture_type, class_set, classification_engine, auto_dxf):
                control.on_value_change(update_creation_options)
            update_creation_options()

            with ui.card().classes("w-full") as storage_card:
                ui.label(t("projects.create.storage")).classes("text-base font-medium")
                storage_switches = {
                    key: ui.switch(label, value=DEFAULT_STORAGE[key])
                    for key, label in STORAGE_OPTIONS.items()
                }

            video_defaults = defaults.get("acquisition", {}).get("video", {})
            camera_video_filetypes = [
                ("Video", "*.mp4 *.mov *.m4v *.avi *.mkv"),
                ("All files", "*.*"),
            ]

            def add_folder_button(
                field: Any, title_key: str, icon: str = "folder_open"
            ) -> None:
                attach_folder_button(field, t(title_key), icon)

            def add_video_file_button(
                field: Any, title_key: str, filetypes: list[tuple[str, str]]
            ) -> None:
                attach_file_button(field, t(title_key), filetypes)

            with (
                ui.column()
                .classes("w-full gap-3")
                .bind_visibility_from(
                    capture_type,
                    "value",
                    lambda value: value == "drone_gps",
                )
            ):
                drone_source = ui.toggle({
                    "photos": t("projects.create.drone_photos"),
                    "video": t("projects.create.drone_video"),
                }, value="photos")

                def uses_drone_video() -> bool:
                    return capture_type.value == "drone_gps" and drone_source.value == "video"

                image_directory = (
                    ui.input(
                        t("projects.create.image_directory"),
                        placeholder="D:\\data\\camera-images",
                    )
                    .classes("w-full")
                    .mark("image-directory-input")
                )
                add_folder_button(image_directory, "projects.create.select_directory")
                rtk_enabled = ui.switch(t("projects.create.rtk"), value=True)

                def update_rtk_option() -> None:
                    is_rtk_capture = capture_type.value == "drone_gps" and not uses_drone_video()
                    rtk_enabled.set_visibility(is_rtk_capture)
                    rtk_enabled.value = is_rtk_capture

                capture_type.on_value_change(lambda _: update_rtk_option())
                drone_source.on_value_change(lambda _: update_rtk_option())
                update_rtk_option()

                with ui.column().classes("w-full gap-1") as video_fields:
                    video_path = (
                        ui.input(
                            t("projects.create.camera_video"),
                            placeholder="D:\\data\\clip.mp4",
                        )
                        .classes("w-full")
                        .mark("camera-video-input")
                    )
                    add_video_file_button(
                        video_path,
                        "projects.create.select_video_file",
                        camera_video_filetypes,
                    )
                    add_folder_button(
                        video_path,
                        "projects.create.select_video_folder",
                        "video_library",
                    )
                    ui.label(t("projects.create.drone_video_hint")).classes("sam-muted text-sm")

            with (
                ui.column()
                .classes("w-full gap-3")
                .bind_visibility_from(
                    capture_type, "value", lambda value: value in RECORDING_CAPTURE_TYPES
                )
            ):
                source_hint = ui.label().classes("sam-muted text-sm")
                recordings = RecordingsEditor(
                    panorama=lambda: capture_type.value == "panorama_360"
                )

            frame_interval_seconds = (
                ui.number(
                    t("projects.create.frame_interval"),
                    value=video_defaults.get("frame_interval_seconds", 1.0),
                    min=0.1,
                    step=0.1,
                )
                .classes("w-full")
                .mark("frame-interval-input")
            )

            def update_source_fields() -> None:
                drone_video = uses_drone_video()
                drone = capture_type.value == "drone_gps"
                image_directory.set_visibility(drone and not drone_video)
                video_fields.set_visibility(drone_video)
                video_path.set_visibility(drone_video)
                recordings.set_visibility(not drone)
                source_hint.text = t(
                    "projects.create.panorama_hint"
                    if capture_type.value == "panorama_360"
                    else "projects.create.camera_video_hint"
                )
                frame_interval_seconds.set_visibility(
                    drone_video
                    or capture_type.value in RECORDING_CAPTURE_TYPES and any(item["type"] == "video" for item in recordings.value)
                )

            def set_interval_default(event: Any) -> None:
                if event.value == "panorama_360":
                    frame_interval_seconds.value = panorama_defaults.get(
                        "frame_interval_seconds", 1.0
                    )
                elif event.value in {"camera", "drone_gps"}:
                    frame_interval_seconds.value = video_defaults.get(
                        "frame_interval_seconds", 1.0
                    )

            capture_type.on_value_change(set_interval_default)
            capture_type.on_value_change(lambda _: recordings.refresh())
            capture_type.on_value_change(lambda _: update_source_fields())
            drone_source.on_value_change(lambda _: update_source_fields())
            recordings.on_value_change(lambda _: update_source_fields())
            update_source_fields()

            def run_options() -> dict[str, Any]:
                engine, enabled = engine_and_auto_dxf()
                return {"class_set": class_set.value or "auto", "auto_dxf": enabled,
                        "engine": engine, "splat": bool(splat_switch.value and splat_ready and capture_type.value != SCAN)}

            preflight_panel = PreflightPanel(
                capture_type=capture_type,
                image_directory=image_directory,
                recordings=recordings,
                frame_interval=frame_interval_seconds,
                storage_switches=storage_switches,
                projects_directory=lambda: state.projects.projects_directory,
                video_path=video_path,
                run_options=run_options,
                run_controls=(class_set, classification_engine, auto_dxf, splat_switch),
            )
            auto_dxf.on_value_change(lambda _: scan_form.show_estimate() if capture_type.value == SCAN else None)
            drone_source.on_value_change(lambda _: preflight_panel.schedule())

            def update_scan_fields(_: Any = None) -> None:
                """A laser scan needs its files and the classification only; everything about photos disappears."""
                scan = capture_type.value == SCAN
                for element in (class_set, apriltag_switch, tag_fields, control_points_mode, depth_model,
                                splat_box, storage_card):
                    element.set_visibility(not scan)
                classification_engine.set_visibility(not scan and class_set.value == "outdoor")
                # The class lists differ indoors and outdoors: own classes need one scene for the whole scan.
                class_box.set_visibility(scan_form.scene != "auto" if scan else class_set.value != "auto")
                class_editor.hint.set_text(t("projects.class_editor.hint_scan" if scan else "projects.class_editor.hint"))
                if scan and scan_form.scene != "auto":
                    class_set.value = scan_form.scene
                    classification_engine.value = "sam3"

            def switch_scan(event: Any) -> None:
                scan_form.set_visibility(event.value == SCAN)
                update_scan_fields()
                if event.value == SCAN:
                    scan_form.show_estimate()

            capture_type.on_value_change(switch_scan)
            scan_form.on_value_change(update_scan_fields)

            def create_project() -> None:
                scan = capture_type.value == SCAN
                try:
                    if scan:
                        scan_form.require_usable()
                    elif control_points_mode.value != "none" and point_upload.problem:
                        raise ValueError(point_upload.problem)
                    if capture_type.value is None:
                        raise ValueError(t("projects.create.select_capture_type"))
                    if class_set.value is None:
                        raise ValueError(t("projects.create.select_class_set"))
                    engine_value, auto_dxf_value = engine_and_auto_dxf()
                    ai_choice = {
                        "provider": str(create_ai_provider.value or "").strip(),
                        "model": selected_model(),
                        "effort": normalize_effort(create_ai_effort.value)
                        if create_ai_effort_box.visible
                        else "",
                        "chat_photos": bool(getattr(ai_settings, "chat_photos", True)),
                        "apply_mode": normalize_apply_mode(
                            getattr(ai_settings, "apply_mode", "")
                        ),
                    }
                    project_directory = create_project_with_ai(
                        state.projects,
                        name.value,
                        ""
                        if capture_type.value != "drone_gps" or uses_drone_video()
                        else (image_directory.value or ""),
                        ai_choice=ai_choice,
                        depth_model=depth_model.value,
                        capture_type=capture_type.value,
                        class_set=scan_form.class_set if scan else class_set.value,
                        classification_engine=engine_value,
                        custom_classes=class_editor.customization() if class_box.visible else None,
                        recordings=recordings.value
                        if capture_type.value in RECORDING_CAPTURE_TYPES
                        else None,
                        scan=scan_form.value if scan else None,
                        scan_inspection=scan_form.inspection if scan else None,
                        video_path=(video_path.value or "").strip()
                        if uses_drone_video()
                        else "",
                        frame_interval_seconds=float(frame_interval_seconds.value or 0),
                        rtk_enabled=rtk_enabled.value,
                        control_points_mode=control_points_mode.value,
                        control_points_csv=point_upload.data,
                        control_points_crs=point_upload.crs.value if point_upload.data else None,
                        storage={
                            key: bool(control.value)
                            for key, control in storage_switches.items()
                        },
                        auto_dxf=auto_dxf_value,
                        splat_enabled=splat_switch.value,
                        apriltags_enabled=bool(apriltag_switch.value),
                        apriltag_coordinates_csv=tag_upload["path"]
                        if apriltag_switch.value
                        else None,
                        apriltag_crs=tag_crs.value if tag_upload["path"] else None,
                    )
                    scan_form.cancel()
                    if splat_switch.value and not scan:
                        write_splat_settings(project_directory, quality=splat_quality.value, trainer=splat_trainer.value)
                    if focus_field is not None:
                        try:
                            project_focus.save(project_directory, focus_field.value())
                        except (OSError, ValueError):
                            if auto_dxf_value:
                                raise
                    state.open_project(project_directory)
                    ui.notify(t("projects.create.created", name=project_directory.name))
                    ui.navigate.to("/")
                except CoordinateSystemMismatch:
                    ui.notify(t("projects.create.points_crs_mismatch"), type="negative")
                except (FileExistsError, ValueError) as error:
                    ui.notify(scan_error_text(error), type="negative")
                except OSError as error:
                    ui.notify(t("projects.create.save_failed", error=error), type="negative")

            async def check_and_create() -> None:
                """The files of a scan are checked first, without blocking the page."""
                create_button.disable()
                try:
                    await scan_form.wait_for_headers()
                finally:
                    create_button.enable()
                create_project()

            create_button = ui.button(
                t("projects.create.button"),
                on_click=lambda: check_and_create() if capture_type.value == SCAN else create_project(),
            ).mark("create-project")

        ui.label(t("projects.existing.title")).classes("text-lg font-medium")

        @ui.refreshable
        def render_existing_projects() -> None:
            projects = state.projects.discover_projects()
            if not projects:
                ui.label(t("projects.existing.empty"))
                return
            for project_directory in projects:
                project = state.projects.load(project_directory)
                with ui.card().classes("w-full"):
                    with ui.row().classes("items-center justify-between w-full"):
                        with ui.column().classes("gap-0"):
                            ui.label(project["project"]["name"]).classes("font-medium")
                            ui.label(str(project_directory)).classes(
                                "text-xs text-slate-500"
                            )
                            acquisition = project.get("acquisition", {})
                            capture_type_value = acquisition.get("type")
                            capture_label = (
                                CAPTURE_TYPE_OPTIONS[capture_type_value]
                                if capture_type_value in CAPTURE_TYPE_OPTIONS
                                else t("projects.capture_type.legacy")
                            )
                            if is_combined(project):
                                capture_label += f" · {recordings_summary(acquisition['recordings'])}"
                            ui.label(capture_label).classes("text-xs text-slate-500")
                        with ui.row().classes("items-center gap-2"):
                            created_text = format_created(
                                project, project_directory, current_language()
                            )
                            if created_text:
                                ui.label(created_text).classes(
                                    "text-xs text-slate-500 whitespace-nowrap"
                                )
                            ui.button(
                                t("common.open"),
                                on_click=lambda path=project_directory: _open_project(
                                    path
                                ),
                            )
                            if capture_type_value in RECORDING_CAPTURE_TYPES:
                                ui.button(
                                    t("projects.extend.button"),
                                    icon="add",
                                    on_click=lambda path=project_directory: _extend_project(path),
                                ).props("outline")
                            ui.button(
                                t("common.delete"),
                                icon="delete",
                                on_click=lambda path=project_directory: _confirm_delete(
                                    path, render_existing_projects.refresh
                                ),
                            ).props("outline color=negative")

        render_existing_projects()

    render_page(t("nav.projects"), content, current_path="/projects")


def format_created(
    project: Mapping[str, Any], project_directory: Path, language: str | None
) -> str | None:
    """Return the localized creation label for a project, or None if unknown."""
    moment: datetime | None = None
    try:
        raw = project["project"]["created_at"]
        if isinstance(raw, datetime):
            moment = raw
        elif isinstance(raw, str):
            moment = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        moment = None
    if moment is None:
        try:
            moment = datetime.fromtimestamp(
                (Path(project_directory) / PROJECT_FILENAME).stat().st_mtime
            )
        except (OSError, OverflowError, ValueError):
            return None
    try:
        local = moment.astimezone()
    except (OSError, OverflowError, ValueError):
        return None
    pattern = (
        "%d.%m.%Y %H:%M"
        if str(language or "").lower().startswith("de")
        else "%Y-%m-%d %H:%M"
    )
    template = catalogue(str(language or "")).get("projects.existing.created")
    if not template:
        return t("projects.existing.created", date=local.strftime(pattern))
    return template.replace("{date}", local.strftime(pattern))


def _open_project(project_directory: Path) -> None:
    state.open_project(project_directory)
    ui.navigate.to("/")


def _extend_project(project_directory: Path) -> None:
    """Dialog: a new project from this one plus further videos or photos; the existing result stays."""
    project = state.projects.load(project_directory)
    panorama = project["acquisition"].get("type") == "panorama_360"
    with ui.dialog() as dialog, ui.card().classes("w-full"):
        ui.label(t("projects.extend.title", name=project_directory.name)).classes("text-lg font-medium")
        ui.label(t("projects.extend.message")).classes("text-sm")
        for item in project_recordings(project):
            ui.label(item["path"]).classes("sam-muted text-sm").style("overflow-wrap: anywhere")
        name = ui.input(
            t("projects.create.name"), value=t("projects.extend.new_name", name=project_directory.name)
        ).classes("w-full")
        extra = RecordingsEditor(panorama=lambda: panorama)
        with ui.row().classes("justify-end w-full gap-2 q-mt-md"):
            ui.button(t("common.cancel"), on_click=dialog.close).props("flat")

            def create() -> None:
                try:
                    if not extra.value:
                        raise ValueError(t("projects.recordings.error.empty"))
                    created = state.projects.extend_project(project_directory, name.value, extra.value)
                except (OSError, ValueError) as error:
                    ui.notify(recording_error_text(error), type="negative")
                    return
                dialog.close()
                ui.notify(t("projects.create.created", name=created.name))
                _open_project(created)

            ui.button(t("projects.extend.confirm"), on_click=create)
    dialog.open()


def _project_is_processing(project_directory: Path) -> bool:
    """Protect projects with active persisted or in-memory processing jobs."""
    if state.processing.is_running(project_directory) or splat_jobs.status(project_directory)["state"] in {"waiting", "running"}:
        return True
    if splat_jobs.command_line_run(project_directory) or job_alive(project_directory):
        return True
    if share_running(project_directory):  # an upload would put a link online that no project knows
        return True
    project = state.projects.load(project_directory)
    return any(
        status in {"running", "queued"}
        for status in shown_workflow(project, project_directory).values()
        if isinstance(status, str)
    )


def _confirm_delete(project_directory: Path, refresh_projects) -> None:
    """Ask for confirmation before deleting a project, its shared links and all its outputs."""
    if _project_is_processing(project_directory):
        ui.notify(t("projects.delete.busy"), type="warning")
        return
    started = False  # one run only, whatever is clicked how often

    def remove(dialog: ui.dialog) -> None:
        """The last step, without any pause in it. Nothing is deleted once ``dialog`` is closed or something works on the project."""
        if not dialog.value or not project_directory.is_dir():
            return
        dialog.close()
        try:
            if _project_is_processing(project_directory):
                ui.notify(t("projects.delete.busy"), type="warning")
                return
            delete_project(state.projects.projects_directory, project_directory)
        except (OSError, ValueError) as error:
            ui.notify(str(error), type="negative")
            return
        if state.active_project_directory == project_directory.resolve():
            state.active_project_directory = None
        refresh_projects()
        ui.notify(t("projects.delete.done", name=project_directory.name))

    def ask_with_links_online(links: list[dict[str, Any]]) -> None:
        with ui.dialog() as anyway, ui.card().classes("w-full").mark("project-delete-links-online"):
            ui.label(t("projects.delete.links_online_title")).classes("text-lg font-medium")
            ui.label(t("projects.delete.links_online")).classes("text-sm")
            for link in links:
                ui.link(str(link["url"]), str(link["url"]), new_tab=True).classes("break-all text-sm")
                if link.get("expires_at"):
                    ui.label(t("share.valid_until", date=format_share_date(link["expires_at"]))).classes("text-xs sam-muted")
            with ui.row().classes("justify-end w-full gap-2 q-mt-md"):
                ui.button(t("projects.delete.anyway"), icon="delete", on_click=lambda: remove(anyway)).props(
                    "flat color=negative").mark("project-delete-anyway")
                ui.button(t("common.cancel"), on_click=anyway.close).props("autofocus").mark("project-delete-keep")
        anyway.open()

    with ui.dialog() as dialog, ui.card().classes("w-full"):
        ui.label(t("projects.delete.title")).classes("text-lg font-medium")
        ui.label(t("projects.delete.message", name=project_directory.name)).classes(
            "text-sm"
        )
        if online_shares(project_directory):
            ui.label(t("projects.delete.shares")).classes("text-sm text-warning").mark("project-delete-shares")
        with ui.row().classes("justify-end w-full gap-2 q-mt-md"):
            cancel = ui.button(t("common.cancel"), on_click=dialog.close).props("flat").mark("project-delete-cancel")

            async def delete_confirmed() -> None:
                nonlocal started
                if started or not dialog.value:
                    return
                started = True
                dialog.props("persistent")
                cancel.disable()
                confirm.disable()
                confirm.props("loading")
                if not _project_is_processing(project_directory):  # else remove() says so
                    await run.io_bound(delete_all_shares, project_directory)  # nobody could do it after the project is gone
                    if dialog.is_deleted:  # the page was closed meanwhile: the project stays
                        return
                links = online_shares(project_directory) if dialog.value else []
                if links and not _project_is_processing(project_directory):
                    dialog.close()
                    with dialog.parent_slot:  # not inside the closed dialog: a browser would not show it
                        ask_with_links_online(links)
                else:
                    remove(dialog)

            confirm = ui.button(
                t("projects.delete.confirm"), icon="delete", on_click=delete_confirmed
            ).props("color=negative").mark("project-delete-confirm")
    dialog.open()
