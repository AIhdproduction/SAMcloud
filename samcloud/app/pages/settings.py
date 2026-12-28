# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project coordinate and processing settings page."""

import logging
from pathlib import Path
from typing import Any

from nicegui import app, ui

from samcloud.acquisition import (
    CaptureValidationError,
    prepare_project_panorama,
    validate_capture_configuration,
)
from samcloud.acquisition.recordings import apply_recordings, check_recordings, is_combined, project_recordings
from samcloud.acquisition.scan import check_scan, is_scan
from samcloud.acquisition.scan import export_crs as scan_export_crs
from samcloud.app.i18n import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    clear_user_language,
    config_language,
    current_language,
    set_language,
    t,
    user_language,
)
from samcloud.app.components.assistant_settings import render_assistant_settings_card
from samcloud.app.components.native_dialogs import (
    attach_file_button,
    attach_folder_button,
)
from samcloud.app.components.recordings_editor import RecordingsEditor, recording_error_text
from samcloud.app.components.scan_control_points import render_scan_control_points
from samcloud.app.components.scan_form import ScanForm, load_scan_inspection, scan_error_text
from samcloud.app.layout import render_page
from samcloud.app.pages.projects import (
    CAPTURE_TYPE_OPTIONS,
    CLASS_SET_OPTIONS,
    ENGINE_OPTIONS,
    TranslatedOptions,
    creation_engine_and_auto_dxf,
)
from samcloud.app.state import state
from samcloud.share.ui import render_settings_card as render_share_settings_card
from samcloud.colmap.depth_prior import resolve_depth_model
from samcloud.core.configuration import load_export_crs_presets, load_global_config
from samcloud.core.storage import storage_settings
from samcloud.app.pages.projects import STORAGE_OPTIONS
from samcloud.core.storage import DEFAULT_STORAGE

LOGGER = logging.getLogger(__name__)


CONTROL_POINTS_MODE_OPTIONS = TranslatedOptions(
    {
        "auto": "settings.control_points_mode.auto",
        "none": "settings.control_points_mode.none",
        "after_alignment": "settings.control_points_mode.after_alignment",
        "automatic": "settings.control_points_mode.automatic",
    }
)
CLASSIFICATION_MODE_OPTIONS = TranslatedOptions(
    {
        "legacy": "settings.classification.mode_legacy",
        "segearth_ov3": "settings.classification.mode_segearth_ov3",
    }
)
TILE_SIZE_OPTIONS = TranslatedOptions(
    {
        768: "settings.classification.tile_768",
        1008: "settings.classification.tile_1008",
        1280: "settings.classification.tile_1280",
    }
)
DEPTH_USAGE_OPTIONS = TranslatedOptions(
    {
        "commercial": "settings.refinement.commercial",
        "non_commercial": "settings.refinement.non_commercial",
    }
)
FEATURE_ENGINE_OPTIONS = TranslatedOptions(
    {
        "commercial": "settings.processing.feature_commercial",
        "siftgpu": "settings.processing.feature_siftgpu",
    }
)
DEPTH_MODEL_OPTIONS = TranslatedOptions(
    {
        "moge2": "settings.refinement.depth_moge2",
        "small": "settings.refinement.depth_small",
    }
)

# Unsaved form values survive the page reload that applies a new UI language.
DRAFT_STORAGE_KEY = "settings_draft"


def scene_text(project_directory: Path) -> str:
    """What the last run found in the pictures (inside, outside, both) and why; empty before the first run."""
    from samcloud.engine.scene_detect import read_report

    report = read_report(project_directory)
    if report.get("choice") not in ("auto", "both"):
        return ""
    return t("settings.scene_found.text", scene=CLASS_SET_OPTIONS[report["scene"]],
             reason=t(f"settings.scene_found.{report['reason']}", inside=report["inside"], outside=report["outside"], samples=report["samples"]))


def _depth_form_values(config: dict, refinement: dict) -> tuple[str, str, bool]:
    model = refinement.get("depth_model")
    usage = refinement.get("depth_usage")
    # Keep the usage visible when the prior is switched off.
    selected = resolve_depth_model(config, usage, None if model == "off" else model)
    usage = "commercial"
    if selected == ("depth_anything_v2", "large"):
        usage = "non_commercial"
        selected = resolve_depth_model(config, "commercial")
    commercial_model = "moge2" if selected == ("moge2", "large") else "small"
    return usage, commercial_model, model == "off"


def _save_depth_choice(
    refinement: dict, config: dict, usage: str, model: str, off: bool
) -> None:
    if usage not in DEPTH_USAGE_OPTIONS:
        raise ValueError(t("settings.errors.unsupported_depth_usage"))
    if model not in DEPTH_MODEL_OPTIONS:
        raise ValueError(t("settings.errors.unsupported_depth_model"))
    if (usage, model, off) == _depth_form_values(config, refinement):
        return  # Preserve inherited settings and explicit models from older projects.
    refinement["depth_usage"] = usage
    selected = "large" if usage == "non_commercial" else model
    refinement["depth_model"] = "off" if off else selected


def _export_crs_options() -> dict[str, str]:
    """Return settings select options from the central export CRS configuration."""
    return {
        key: str(preset["label"]) for key, preset in load_export_crs_presets().items()
    }


def _snapshot_draft(controls: dict[str, Any]) -> dict[str, Any]:
    """Return the current (possibly unsaved) value of every registered settings control."""
    return {
        key: control.value for key, control in controls.items() if control is not None
    }


def _apply_draft(controls: dict[str, Any], draft: Any, owner: str) -> None:
    """Put snapshot values back into the freshly rendered controls; unknown keys and invalid values are skipped.

    A draft only applies to the project it was taken from (``owner``).
    """
    if (
        not isinstance(draft, dict)
        or draft.get("project") != owner
        or not isinstance(draft.get("values"), dict)
    ):
        return
    for key, value in draft["values"].items():
        control = controls.get(key)
        if control is None:
            continue
        try:
            control.value = value
        except (
            Exception
        ):  # e.g. an option that no longer exists; keep the rendered value
            continue


def _reload_keeping_draft(controls: dict[str, Any], owner: str) -> None:
    """Store the unsaved form values in the tab storage, then reload the page in the new language."""
    try:
        app.storage.tab[DRAFT_STORAGE_KEY] = {
            "project": owner,
            "values": _snapshot_draft(controls),
        }
    except (
        Exception
    ):  # no client connection or tab storage not ready: reload without a draft
        pass
    ui.navigate.reload()


def _render_language_card(controls: dict[str, Any], owner: str) -> None:
    """Language selector: the choice is stored immediately and the page re-renders in the new language."""
    with ui.card().classes("w-full"):
        ui.label(t("settings.language.title")).classes("text-lg font-medium")

        def change_language(event: Any) -> None:
            value = event.value
            if not value or value == current_language():
                return
            try:
                set_language(value)
            except (OSError, ValueError) as error:
                ui.notify(t("settings.language.failed", error=error), type="negative")
                return
            _reload_keeping_draft(controls, owner)

        def reset_language() -> None:
            try:
                clear_user_language()
            except OSError as error:
                ui.notify(t("settings.language.failed", error=error), type="negative")
                return
            _reload_keeping_draft(controls, owner)

        ui.select(
            dict(SUPPORTED_LANGUAGES),
            label=t("settings.language.label"),
            value=current_language(),
            on_change=change_language,
        ).classes("min-w-[16rem]").mark("settings-language")
        default_language = config_language() or DEFAULT_LANGUAGE
        ui.label(
            t(
                "settings.language.config_default",
                language=SUPPORTED_LANGUAGES.get(default_language, default_language),
            )
        ).classes("sam-muted text-sm")
        ui.label(t("settings.language.hint")).classes("sam-muted text-sm")
        reset = ui.button(t("settings.language.reset"), on_click=reset_language).props(
            "flat no-caps"
        )
        reset.mark("settings-language-reset")
        reset.set_enabled(user_language() is not None)


def render() -> None:
    """Render editable coordinate system and workflow settings."""

    def content() -> None:
        draft_controls: dict[str, Any] = {}
        project_directory = state.active_project_directory
        draft_owner = str(project_directory)
        _render_language_card(draft_controls, draft_owner)
        render_share_settings_card()
        render_assistant_settings_card(state.active_project_directory)
        project = state.active_project()
        if project_directory is None or project is None:
            ui.label(t("settings.no_project"))
            return

        settings = project["settings"]
        workflow = settings["workflow"]
        coordinates = settings["coordinate_systems"]
        classification = settings.setdefault("classification", {"class_set": "outdoor"})
        classification.setdefault("geometry_refinement", True)
        classification.setdefault("min_votes", 1)
        classification.setdefault("tile_size", 1008)
        classification.setdefault("tile_min_overlap", 0.2)
        classification.setdefault("mode", "segearth_ov3")
        classification.setdefault("engine", "sam3")
        classification.setdefault("background_threshold", 0.4)
        classification.setdefault("query_threshold", 0.4)
        classification.setdefault("threshold_sweep", [])
        refinement = settings.setdefault("refinement", {})
        depth_config = load_global_config("colmap.yml").get("depth_prior", {})
        usage, commercial_model, off = _depth_form_values(depth_config, refinement)
        refinement.setdefault("depth_fill", True)
        refinement.setdefault("surface_fusion", True)
        storage = settings.setdefault("storage", storage_settings(settings))
        acquisition = project.setdefault(
            "acquisition",
            {
                "type": "drone_gps",
                "locked": False,
                "sources": {
                    "image_directory": project["paths"].get("image_directory", "")
                },
                "panorama": {"frame_interval_seconds": 1.0},
                "georeferencing": {"mode": "gps", "rtk_enabled": False},
            },
        )
        sources = acquisition.setdefault("sources", {})
        panorama = acquisition.setdefault("panorama", {})
        video_settings = acquisition.setdefault(
            "video", {"frame_interval_seconds": 1.0}
        )
        georeferencing = acquisition.setdefault("georeferencing", {})
        capture_type = acquisition.get("type", "drone_gps")
        acquisition_locked = bool(acquisition.get("locked", False))
        capture_label = (
            CAPTURE_TYPE_OPTIONS[capture_type]
            if capture_type in CAPTURE_TYPE_OPTIONS
            else t("common.unknown")
        )
        control_points_mode = project.get("workflow", {}).get(
            "control_points_mode",
            "auto",
        )

        with ui.card().classes("w-full"):
            ui.label(t("settings.capture.title")).classes("text-lg font-medium")
            ui.label(t("settings.capture.type", type=capture_label))
            if acquisition_locked:
                ui.label(t("settings.scan.rerun_hint" if is_scan(project) else "settings.capture.locked")).classes("text-sm")
            scan_form = None
            if is_scan(project):
                recordings = image_directory = rtk_enabled = frame_interval_seconds = video_path = video_interval = None
                ui.label(t("settings.scan.skipped")).classes("sam-muted text-sm").mark("scan-skipped-steps")
                scan_form = ScanForm(
                    acquisition.get("scan"),
                    inspection=load_scan_inspection(project_directory),
                    files_enabled=not acquisition_locked,
                )
                # No usable check (none yet, or the import was aborted): check again, as long as the files are there.
                if scan_form.inspection is None and (not acquisition_locked or all(
                        Path(path).is_file() for path in scan_form.value["files"])):
                    scan_form.schedule()
                render_scan_control_points(project_directory)
            elif capture_type == "drone_gps":
                recordings = None
                image_directory = ui.input(
                    t("settings.capture.image_directory"),
                    value=sources.get("image_directory", ""),
                ).classes("w-full")
                image_directory.set_enabled(not acquisition_locked)
                attach_folder_button(
                    image_directory, t("projects.create.select_directory")
                )
                rtk_enabled = ui.switch(
                    t("settings.capture.rtk"),
                    value=bool(georeferencing.get("rtk_enabled", False)),
                )
                rtk_enabled.set_visibility(not sources.get("video_path"))
                rtk_enabled.set_enabled(not acquisition_locked)
                frame_interval_seconds = None
                video_path = None
                video_interval = None
                if sources.get("video_path"):
                    video_path = (
                        ui.input(
                            t("settings.capture.camera_video"),
                            value=sources.get("video_path", ""),
                        )
                        .classes("w-full")
                        .mark("camera-video-input")
                    )
                    attach_file_button(
                        video_path,
                        t("projects.create.select_video_file"),
                        [
                            ("Video", "*.mp4 *.mov *.m4v *.avi *.mkv"),
                            ("All files", "*.*"),
                        ],
                    )
                    attach_folder_button(
                        video_path,
                        t("projects.create.select_video_folder"),
                        "video_library",
                    )
                    ui.label(t("projects.create.drone_video_hint")).classes(
                        "sam-muted text-sm"
                    )
                    video_interval = (
                        ui.number(
                            t("settings.capture.frame_interval"),
                            value=video_settings.get("frame_interval_seconds", 1.0),
                            min=0.1,
                            step=0.1,
                        )
                        .classes("w-full")
                        .mark("frame-interval-input")
                    )
                    video_interval.bind_visibility_from(
                        video_path, "value", lambda value: bool((value or "").strip())
                    )
                    for element in (video_path, video_interval):
                        element.set_enabled(not acquisition_locked)
            else:
                recordings = RecordingsEditor(
                    project_recordings(project),
                    panorama=lambda: capture_type == "panorama_360",
                    enabled=not acquisition_locked,
                )
                interval_owner = panorama if capture_type == "panorama_360" else video_settings
                frame_interval_seconds = (
                    ui.number(
                        t("settings.capture.frame_interval"),
                        value=interval_owner.get("frame_interval_seconds", 1.0),
                        min=0.1,
                        step=0.1,
                    )
                    .classes("w-full")
                    .mark("frame-interval-input")
                )
                frame_interval_seconds.set_enabled(not acquisition_locked)

                def show_interval(_: Any = None) -> None:
                    frame_interval_seconds.set_visibility(
                        any(item["type"] == "video" for item in recordings.value)
                    )

                recordings.on_value_change(show_interval)
                show_interval()
                if acquisition.get("recordings"):
                    recordings.show_check(acquisition["recordings"])
                image_directory = None
                rtk_enabled = None
                video_path = None
                video_interval = None
        with ui.card().classes("w-full") as coordinates_card:
            ui.label(t("settings.coordinates.title")).classes("text-lg font-medium")
            input_crs = ui.input(
                t("settings.coordinates.input"), value=coordinates["input_crs"]
            )
            working_crs = ui.input(
                t("settings.coordinates.working"), value=coordinates["working_crs"]
            )
            export_crs_options = _export_crs_options()
            export_crs_value = str(coordinates.get("export_crs", "EPSG:2056")).upper()
            if export_crs_value not in export_crs_options:
                export_crs_value = "EPSG:2056"
            export_crs = ui.select(
                export_crs_options,
                label=t("settings.coordinates.export"),
                value=export_crs_value,
            )
            ui.label(t("settings.coordinates.hint")).classes("text-sm")
        with ui.card().classes("w-full"):
            ui.label(t("settings.processing.title")).classes("text-lg font-medium")
            use_gpu = ui.switch(
                t("settings.processing.use_gpu"), value=workflow["use_gpu"]
            )
            feature_engine = (
                ui.select(
                    dict(FEATURE_ENGINE_OPTIONS),
                    label=t("settings.processing.feature_engine"),
                    value="siftgpu" if workflow.get("feature_engine") == "siftgpu" else "commercial",
                )
                .classes("w-full")
                .mark("feature-engine")
            )
            auto_dxf = ui.switch(
                t("settings.processing.auto_dxf"),
                value=bool(workflow.get("auto_dxf", True)),
            ).mark("auto-dxf-switch")
            control_points = ui.select(
                dict(CONTROL_POINTS_MODE_OPTIONS),
                label=t("settings.processing.control_points"),
                value=control_points_mode,
            )
            control_points.set_enabled(not acquisition_locked or bool(
                project.get("processing", {}).get("progress", {}).get("restart")))
        with ui.card().classes("w-full") as storage_card:
            ui.label(t("settings.storage.title")).classes("text-lg font-medium")
            storage_switches = {
                key: ui.switch(
                    label, value=bool(storage.get(key, DEFAULT_STORAGE.get(key, True)))
                )
                for key, label in STORAGE_OPTIONS.items()
            }
        with ui.card().classes("w-full") as classification_card:
            ui.label(t("settings.classification.title")).classes("text-lg font-medium")
            ui.label(t("settings.classification.hint")).classes("text-sm")
            class_set = ui.select(
                dict(CLASS_SET_OPTIONS),
                value=classification.get("scene") or classification["class_set"],
                label=t("settings.classification.class_set"),
            )
            if found := scene_text(project_directory):
                ui.label(found).classes("text-sm").mark("scene-found")
            min_votes = ui.number(
                t("settings.classification.min_votes"),
                value=int(classification["min_votes"]),
                min=1,
                max=20,
                step=1,
            )
            engine = ui.select(
                dict(ENGINE_OPTIONS),
                value=classification["engine"]
                if classification["engine"] in {"sam3", "flurseg"}
                else "sam3",
                label=t("settings.classification.engine"),
            ).classes("w-full")
            engine_hint = ui.label(t("settings.classification.engine_hint")).classes(
                "text-sm"
            )

            def update_engine_visibility() -> None:
                outdoor = class_set.value == "outdoor"
                engine.set_visibility(outdoor)
                engine_hint.set_visibility(not outdoor)
                # DXF/IFC need SAM3: hide the automatic-export switch while FlurSeg is the effective engine.
                effective_engine, _ = creation_engine_and_auto_dxf(
                    class_set.value, engine.value, True
                )
                auto_dxf.set_visibility(effective_engine != "flurseg")

            class_set.on_value_change(lambda _event: update_engine_visibility())
            engine.on_value_change(lambda _event: update_engine_visibility())
            update_engine_visibility()
            classification_mode = ui.select(
                dict(CLASSIFICATION_MODE_OPTIONS),
                value=classification["mode"],
                label=t("settings.classification.mode"),
            )
            background_threshold = ui.number(
                t("settings.classification.background_threshold"),
                value=float(classification["background_threshold"]),
                min=0.0,
                max=1.0,
                step=0.05,
                format="%.2f",
            )
            tile_size = ui.select(
                dict(TILE_SIZE_OPTIONS),
                value=int(classification["tile_size"]),
                label=t("settings.classification.tile_size"),
            )
            tile_min_overlap = ui.number(
                t("settings.classification.tile_overlap"),
                value=float(classification["tile_min_overlap"]),
                min=0.0,
                max=0.8,
                step=0.05,
                format="%.2f",
            )
            geometry_refinement = ui.switch(
                t("settings.classification.geometry_refinement"),
                value=bool(classification["geometry_refinement"]),
            )
            ui.label(t("settings.refinement.title")).classes(
                "text-lg font-medium q-mt-md"
            )
            ui.label(t("settings.refinement.hint")).classes("text-sm")
            depth_usage = (
                ui.select(
                    dict(DEPTH_USAGE_OPTIONS),
                    label=t("settings.refinement.depth_usage"),
                    value=usage,
                )
                .classes("w-full")
                .mark("depth-usage")
            )
            depth_model = (
                ui.select(
                    dict(DEPTH_MODEL_OPTIONS),
                    label=t("settings.refinement.depth_model"),
                    value=commercial_model,
                )
                .classes("w-full")
                .mark("depth-model")
            )
            depth_model.bind_visibility_from(depth_usage, "value", value="commercial")
            depth_off = ui.switch(t("settings.refinement.depth_off"), value=off).mark(
                "depth-off"
            )
            depth_model.bind_enabled_from(
                depth_off, "value", backward=lambda disabled: not disabled
            )
            depth_fill = ui.switch(
                t("settings.refinement.depth_fill"),
                value=bool(refinement.get("depth_fill", True)),
            )
            surface_fusion = ui.switch(
                t("settings.refinement.surface_fusion"),
                value=bool(refinement.get("surface_fusion", True)),
            )

        if scan_form is not None:
            # A scan has its own classification profile and keeps its coordinates; these fields only apply to photos.
            for element in (coordinates_card, control_points, classification_card, storage_card):
                element.set_visibility(False)

        draft_controls.update(
            {
                "scan": scan_form,
                "image_directory": image_directory,
                "rtk_enabled": rtk_enabled,
                "recordings": recordings,
                "frame_interval_seconds": frame_interval_seconds,
                "video_path": video_path,
                "video_interval": video_interval,
                "input_crs": input_crs,
                "working_crs": working_crs,
                "export_crs": export_crs,
                "use_gpu": use_gpu,
                "feature_engine": feature_engine,
                "auto_dxf": auto_dxf,
                "control_points": control_points,
                "class_set": class_set,
                "min_votes": min_votes,
                "engine": engine,
                "classification_mode": classification_mode,
                "background_threshold": background_threshold,
                "tile_size": tile_size,
                "tile_min_overlap": tile_min_overlap,
                "geometry_refinement": geometry_refinement,
                "depth_usage": depth_usage,
                "depth_model": depth_model,
                "depth_off": depth_off,
                "depth_fill": depth_fill,
                "surface_fusion": surface_fusion,
                **{
                    f"storage.{key}": control
                    for key, control in storage_switches.items()
                },
            }
        )  # None entries (controls of the other capture type) are skipped by snapshot and restore

        async def restore_draft() -> None:
            """Re-apply unsaved values kept across a language reload (tab storage needs a connected client)."""
            try:
                await ui.context.client.connected(timeout=10)
                draft = app.storage.tab.pop(DRAFT_STORAGE_KEY, None)
            except (
                Exception
            ):  # no connection or tab storage unavailable: keep the saved values
                return
            _apply_draft(draft_controls, draft, draft_owner)

        ui.timer(0, restore_draft, once=True)

        def save_recordings() -> None:
            interval = float(frame_interval_seconds.value or 0)
            if interval <= 0:
                raise ValueError(t("projects.preflight.note.interval_invalid"))
            before = [(item["type"], item["projection"], item["path"]) for item in project_recordings(project)]
            if [(item["type"], item["projection"], item["path"]) for item in recordings.value] != before:
                apply_recordings(project, check_recordings(capture_type, recordings.value, interval))
            interval_owner["frame_interval_seconds"] = interval

        def save_scan() -> bool:
            """Take over the scan values; returns whether an existing result needs a new run for them."""
            if scan_form.rechecked or not acquisition_locked:
                scan_form.require_usable()
            before = acquisition.get("scan")
            acquisition["scan"] = check_scan(scan_form.value, check_files=not acquisition_locked)
            if scan_form.rechecked and scan_form.inspection:
                from samcloud.scan.inspector import write_inspection

                write_inspection(project_directory, scan_form.inspection)
            if scan_form.scene != "auto":
                class_set.value = scan_form.scene
            if acquisition["scan"]["crs"] != "auto" or scan_form.inspection:  # unknown until the files were checked
                export_crs.value = scan_export_crs(acquisition["scan"]["crs"], scan_form.detected_crs)
            return acquisition_locked and acquisition["scan"] != before

        def save_settings() -> None:
            try:
                rerun_needed = save_scan() if scan_form is not None else False
                if scan_form is None and not acquisition_locked:
                    if recordings is not None:
                        save_recordings()
                    else:
                        sources["image_directory"] = image_directory.value or ""
                        project["paths"]["image_directory"] = sources["image_directory"]
                        georeferencing["rtk_enabled"] = bool(rtk_enabled.value)
                        if video_path is not None:
                            sources["video_path"] = (video_path.value or "").strip()
                            video_settings["frame_interval_seconds"] = float(
                                video_interval.value or 0
                            )
                        validate_capture_configuration(
                            capture_type,
                            image_directory=sources.get("image_directory", ""),
                            frame_interval_seconds=float(
                                video_settings.get("frame_interval_seconds", 1.0)
                            ),
                            video_path=sources.get("video_path", ""),
                        )
                coordinates["input_crs"] = input_crs.value
                coordinates["working_crs"] = working_crs.value
                coordinates["export_crs"] = export_crs.value
                workflow["use_gpu"] = use_gpu.value
                if feature_engine.value not in FEATURE_ENGINE_OPTIONS:
                    raise ValueError(t("settings.errors.unsupported_feature_engine"))
                workflow["feature_engine"] = feature_engine.value
                workflow["auto_dxf"] = creation_engine_and_auto_dxf(
                    class_set.value, engine.value, bool(auto_dxf.value)
                )[1]
                workflow["control_points_enabled"] = control_points.value in {
                    "after_alignment",
                    "automatic",
                    "auto",
                }
                project.setdefault("workflow", {})["control_points_mode"] = (
                    control_points.value
                )
                if class_set.value in ("indoor", "outdoor"):
                    classification["class_set"] = class_set.value
                elif class_set.value == "both":
                    classification["class_set"] = "indoor"
                if scan_form is None:
                    classification["scene"] = class_set.value
                classification["min_votes"] = int(min_votes.value or 0)
                classification["mode"] = classification_mode.value
                classification["engine"] = (
                    engine.value if class_set.value == "outdoor" else "sam3"
                )
                if classification["engine"] not in {"sam3", "flurseg"}:
                    raise ValueError(t("settings.errors.unsupported_engine"))
                classification["background_threshold"] = float(
                    background_threshold.value or 0
                )
                classification["tile_size"] = int(tile_size.value or 0)
                classification["tile_min_overlap"] = float(tile_min_overlap.value or 0)
                classification["geometry_refinement"] = bool(geometry_refinement.value)
                _save_depth_choice(
                    refinement,
                    depth_config,
                    depth_usage.value,
                    depth_model.value,
                    depth_off.value,
                )
                refinement["depth_fill"] = bool(depth_fill.value)
                refinement["surface_fusion"] = bool(surface_fusion.value)
                storage.update(
                    {
                        key: bool(control.value)
                        for key, control in storage_switches.items()
                    }
                )
                if classification["min_votes"] < 1:
                    raise ValueError(t("settings.errors.min_votes"))
                if classification["mode"] not in {"legacy", "segearth_ov3"}:
                    raise ValueError(t("settings.errors.unsupported_mode"))
                if not 0.0 <= classification["background_threshold"] <= 1.0:
                    raise ValueError(t("settings.errors.background_threshold"))
                if classification["tile_size"] not in {768, 1008, 1280}:
                    raise ValueError(t("settings.errors.tile_size"))
                if not 0.0 <= classification["tile_min_overlap"] <= 0.8:
                    raise ValueError(t("settings.errors.tile_overlap"))
                try:
                    current = state.projects.load(project_directory)
                    entry = ((current.get("settings") or {}).get("workflow") or {}).get(
                        "ai_review"
                    )
                    if entry is not None:
                        project.setdefault("settings", {}).setdefault("workflow", {})[
                            "ai_review"
                        ] = entry
                except Exception as error:  # noqa: BLE001 - keep the best effort save usable
                    LOGGER.warning(
                        "settings: could not merge the project AI choice before saving (%s)",
                        type(error).__name__,
                    )
                state.projects.save(project_directory, project)
                ui.notify(t("settings.scan.rerun_needed" if rerun_needed else "settings.saved"))
            except (CaptureValidationError, ValueError) as error:
                ui.notify(scan_error_text(error), type="negative")

        ui.button(t("settings.save"), on_click=save_settings)

        if capture_type == "panorama_360" and not acquisition_locked and not is_combined(project):

            def prepare_inputs() -> None:
                try:
                    save_recordings()
                    if is_combined(project):
                        raise ValueError(t("settings.panorama.combined"))
                    prepared = prepare_project_panorama(project_directory, project)
                    state.projects.save(project_directory, project)
                    ui.notify(
                        t(
                            "settings.panorama.prepared",
                            panoramas=prepared.panorama_count,
                            images=prepared.cubemap_image_count,
                        )
                    )
                    ui.navigate.to("/")
                except (CaptureValidationError, ValueError) as error:
                    ui.notify(recording_error_text(error), type="negative")

            ui.button(t("settings.panorama.prepare"), on_click=prepare_inputs).props(
                "outline"
            )

    render_page(t("nav.settings"), content, current_path="/settings")
