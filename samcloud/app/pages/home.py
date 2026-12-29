# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project dashboard page."""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from nicegui import ui

from samcloud.acquisition.recordings import is_combined
from samcloud.acquisition.scan import is_scan
from samcloud.scan import status as scan_status
from samcloud.app import splat_jobs
from samcloud.assistant import limit_wait
from samcloud.app.continue_run import next_step
from samcloud.app.gcp_review import marks_text, result_notices, too_few_points_text
from samcloud.app.i18n import current_language, t, translate_or
from samcloud.app.components.limit_wait import limit_wait_notice
from samcloud.app.components.protocol_panel import render_protocol_panel
from samcloud.app.components.recordings_editor import recordings_summary, render_recordings_report
from samcloud.app.components.splat_section import render_splat_step, size as format_size_mb
from samcloud.app.components.stop_run import stop_button
from samcloud.app.components.workflow_display import (
    KIND_COMPLETED,
    apriltag_step_display,
    camera_step_display,
)
from samcloud.app.dxf_time import dxf_ifc_created, dxf_ifc_seconds
from samcloud.app.explorer import exported_las_path, is_local_client, show_in_explorer
from samcloud.app.layout import render_page
from samcloud.app.processing import (
    auto_dxf_requested,
    classification_engine,
    display_progress_text,
    reclassification_available,
    settings_use_flurseg,
)
from samcloud.app.state import state
from samcloud.app.workflow_results import (
    PHASE_ORDER as _PHASE_ORDER,
    PHASE_STAGES as _PHASE_STAGES,
    drawings_older_than_cloud,
    job_alive,
    run_alive,
    shown_workflow,
    stopped_after_cloud,
)
from samcloud.colmap.loops import unsolved_places
from samcloud.core.georeferenced import is_georeferenced
from samcloud.core.licence_status import depth_model_failure
from samcloud.core.project_manager import apriltags_enabled
from samcloud.engine import step_times
from samcloud.engine.step_times import DXF
from samcloud.splat.meta import stays
from samcloud.splat.settings import splat_settings
from samcloud.share.ui import render_project_share_button


LOGGER = logging.getLogger(__name__)


_WORKFLOW = (
    ("Acquire imagery", "acquisition"),
    ("Align cameras", "alignment"),
    ("Add control points", "control_points"),
    ("Build dense cloud", "dense_cloud"),
    ("Classify", "classification"),
    ("Improve & filter", "refinement"),
    ("Gaussian splat", "splat"),
    ("Export LAS / PLY", "export"),
    ("DXF/IFC export", "dxf"),
)

_WORKFLOW_INDEX = {key: index for index, (_, key) in enumerate(_WORKFLOW, start=1)}

# Photogrammetry steps a laser scan does not have.
_SCAN_SKIPPED = ("alignment", "control_points", "dense_cloud")
_SCAN_STEP_LABELS = {"acquisition": "scan_import", "refinement": "scan_products"}

_PHASE_RANGES = {
    "acquisition": (0.0, 5.0),
    "alignment": (0.0, 57.0),
    "dense_cloud": (57.0, 84.0),
    "classification": (87.0, 93.0),
    "refinement": (93.0, 98.0),
}

# Display keys of the processing-time groups; the German group names above stay the data keys.
_TIME_GROUP_KEYS = {
    "Bilder vorbereiten": "home.time_group.prepare_images",
    "Scan importieren": "home.time_group.scan_import",
    "Ausrichtung": "home.time_group.alignment",
    "Passpunkte": "home.time_group.control_points",
    "Dichte Punktwolke": "home.time_group.dense_cloud",
    "Gaussian Splat": "nav.splat",
    "Klassifizierung": "home.time_group.classification",
    "Verbessern & filtern": "home.time_group.refinement",
    "Export": "home.time_group.export",
    "DXF/IFC-Export": "home.time_group.dxf_ifc",
    "Übrige Schritte": "home.time_group.other",
}

# Display keys of fixed progress stage texts written by the app (fallbacks, processing controller, estimator).
_STAGE_TEXT_KEYS = {
    "Processing": "home.stage.processing",
    "Preparing images": "home.stage.preparing_images",
    "Extracting features": "home.stage.extracting_features",
    "Matching images": "home.stage.matching_images",
    "Aligning cameras": "home.stage.aligning_cameras",
    "Waiting for control points": "home.stage.waiting_for_control_points",
    "Optimizing control points": "home.stage.optimizing_control_points",
    "Control points optimized": "home.stage.control_points_optimized",
    "Control-point optimization failed": "home.stage.control_point_optimization_failed",
    "Applying control points": "home.stage.applying_control_points",
    "Preparing dense reconstruction": "home.stage.preparing_dense_reconstruction",
    "Building dense cloud": "home.stage.building_dense_cloud",
    "Fusing dense cloud": "home.stage.fusing_dense_cloud",
    "Preparing classification": "home.stage.preparing_classification",
    "Classifying point cloud": "home.stage.classifying_point_cloud",
    "Reclassifying": "home.stage.reclassifying",
    "Improving and filtering": "home.stage.improving_and_filtering",
    "Exporting LAS": "home.stage.exporting_las",
    "Complete": "home.stage.complete",
    "Failed": "home.stage.failed",
    "Stopped by you": "home.stop.stopped",
    "Fertig": "home.stage.finished",
}


def _stage_text(snapshot: dict) -> str:
    """Display text of the current progress stage (estimator key first, then known fixed texts)."""
    stage = str(snapshot.get("stage") or "Processing")
    stage_key = snapshot.get("stage_key")
    fallback = str(display_progress_text(stage))
    if stage_key:
        return translate_or(f"workflow.stage.{stage_key}", fallback)
    key = _STAGE_TEXT_KEYS.get(stage)
    return translate_or(key, fallback) if key else fallback


def _status_text(status: str) -> str:
    """Display text of a workflow status ID (the ID itself stays unchanged in the data)."""
    key = str(status).replace(" ", "_")
    fallback = str(status).replace("_", " ")
    return translate_or(f"home.status.{key}", translate_or(f"workflow.status.{key}", fallback))


def _processing_time_summary(project_directory: Path | None) -> dict | None:
    """Computing time of every step and their sum (see step_times.py), None before the first complete run."""
    summary = step_times.summary(project_directory)
    if summary is None:
        return None
    dxf_missing = DXF not in summary["groups"] and DXF not in summary["running"] and _dxf_ifc_seconds(project_directory) is None
    created = dxf_ifc_created(project_directory)
    pending = dxf_missing and not created
    reused_no_time = dxf_missing and created
    return {**summary, "dxf_pending": pending, "dxf_reused_unrecorded": reused_no_time}


def _dxf_ifc_metrics(project_directory: Path | None) -> dict | None:
    """Timing record of the latest DXF/IFC run_all job (reports/dxf_run_metrics.json), if readable."""
    if project_directory is None:
        return None
    try:
        data = json.loads((project_directory / "reports" / "dxf_run_metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _dxf_ifc_seconds(project_directory: Path | None) -> float | None:
    """Time spent creating the DXF/IFC (indoor job metrics or drone environment steps), or None."""
    return dxf_ifc_seconds(project_directory)


def _dxf_ifc_step(project_directory: Path | None) -> dict:
    """Status of workflow step 8: {"status": ready|running|completed|failed, "percent": 0..100}."""
    if project_directory is None:
        return {"status": "ready", "percent": 0.0}
    job_file = project_directory / "products" / "dxf" / "job_status.json"
    try:
        job = json.loads(job_file.read_text(encoding="utf-8"))
        job_age = datetime.now().timestamp() - job_file.stat().st_mtime
    except (OSError, ValueError):
        job, job_age = {}, 0.0
    # A crashed job would leave "running" behind forever, so only a recently updated status counts.
    if isinstance(job, dict) and job.get("action") == "run_all" and job.get("state") == "running" and (
            job_age < 1800 or limit_wait.current(project_directory)):
        return {"status": "running", "percent": max(0.0, min(100.0, float(job.get("fraction") or 0.0) * 100.0))}
    problems = scan_status.problems(project_directory, "dxf")
    if drawing := problems.get("DXF/IFC"):  # drawings of an earlier run or of the other storeys do not hide it
        return {"status": "partial" if drawing.get("finished") else "failed", "percent": 0.0}
    if not scan_status.stages(project_directory).get("DXF/IFC", {}).get("done", True):  # interrupted, or outdated by the run
        return {"status": "ready", "percent": 0.0}
    metrics = _dxf_ifc_metrics(project_directory)
    if metrics is not None and metrics.get("status") == "failed" and "AI review" not in problems:
        return {"status": "failed", "percent": 0.0}
    has_dxf = any((project_directory / "products" / "dxf" / "export").glob("*_clean.dxf"))
    has_ifc = any((project_directory / "products" / "bim").glob("*/*.ifc"))
    if has_dxf and has_ifc and not drawings_older_than_cloud(project_directory):
        return {"status": "completed", "percent": 100.0}
    return {"status": "ready", "percent": 0.0}


def _dxf_ai_review_enabled(project: dict | None) -> bool:
    """Whether the project's workflow settings enable the AI review (bool or ``{"enabled": ...}``)."""
    settings = project.get("settings") if isinstance(project, dict) else None
    workflow = settings.get("workflow") if isinstance(settings, dict) else None
    entry = workflow.get("ai_review") if isinstance(workflow, dict) else None
    if isinstance(entry, bool):
        return entry
    if isinstance(entry, dict):
        return bool(entry.get("enabled", False))
    return False


def _pipeline_processing_active(project: dict | None, directory: Path | None = None) -> bool:
    """Whether a point-cloud pipeline phase runs/queues (a standalone LAS export is deliberately excluded)."""
    workflow = project.get("workflow") if isinstance(project, dict) else None
    if not isinstance(workflow, dict):
        return False
    if directory is not None:
        workflow = shown_workflow(project, directory)  # without the steps of a run that is gone
    return any(
        workflow.get(phase) in {"running", "queued"}
        for phase in ("alignment", "dense_cloud", "classification", "refinement")
    )


def _dxf_step_display(project: dict | None, project_dir: Path | None, processing_active: bool) -> dict:
    """DXF/IFC step status with the automatic queue state overlaid on a not-yet-started job.

    A running/completed/failed job always takes precedence; the automatic request only turns a
    ``ready`` step into ``queued`` while the point-cloud pipeline is processing.
    """
    step = _dxf_ifc_step(project_dir)
    if wait := limit_wait.current(project_dir):
        return {"status": "running", "percent": step["percent"], "wait": wait}
    if (
        step["status"] == "ready"
        and project is not None
        and processing_active
        and auto_dxf_requested(project.get("settings"))
    ):
        return {"status": "queued", "percent": 0.0, "ai_review": _dxf_ai_review_enabled(project)}
    return step


def _dxf_status_display(step: dict) -> str:
    """Display text of a DXF/IFC step, with the AI-review suffix for the queued state."""
    if wait := step.get("wait"):
        return t("ai_review.limit_wait.stopping") if wait["stopping"] else t(
            "ai_review.progress_waiting", time=limit_wait.clock_text(wait["resume_at"]))
    if step.get("status") == "queued" and step.get("ai_review"):
        return _status_text("queued_ai_review")
    return _status_text(str(step.get("status")))


def _storage_summary(project_directory: Path | None) -> dict | None:
    """Load the completed project's storage totals for the workflow panel."""
    if project_directory is None:
        return None
    try:
        return json.loads((project_directory / "reports" / "storage_summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def render() -> None:
    """Render the active-project dashboard or a practical starting workspace."""
    project = state.active_project()
    title = t("home.title_empty") if project is None else project["project"]["name"].replace("-", " ").title()

    def content() -> None:
        with ui.row().classes("w-full gap-5 items-stretch").style("align-items: stretch"):
            with ui.column().classes("flex-1 gap-0").style("min-width: min(100%, 520px)"):
                _render_project_workspace(project)
            with ui.element("aside").classes("sam-surface sam-workflow").style("width: min(100%, 310px)"):
                _render_workflow(project)
        if is_scan(project) and state.active_project_directory:  # a scan has no control-point page
            render_protocol_panel(state.active_project_directory, project)
        _render_recent_projects()

    render_page(title, content, current_path="/")


def _render_depth_model_failure(project_directory: Path) -> None:
    """Say that the finished result was computed without the depth model, and why."""
    reason = depth_model_failure(project_directory)
    if reason:
        cause = t("home.depth_model_cause.weights" if "weights missing" in reason else
                  "home.depth_model_cause.package" if "not installed" in reason else "home.depth_model_cause.error")
        with ui.row().classes("items-center justify-center gap-1 q-mt-sm no-wrap").mark("depth-model-missing"):
            ui.icon("warning").classes("text-amber-4 text-sm").tooltip(reason)
            ui.label(f"{t('home.depth_model_missing')} {cause}").classes("text-sm text-amber-4")


def _render_no_position(project_directory: Path) -> None:
    """Say that the model has no position because the photos have no usable GPS and no control points placed it."""
    products = project_directory / "products"
    if ((products / "gps_ref_unusable.txt").is_file() and not (products / "gps_ref.txt").is_file()
            and not is_georeferenced(project_directory) and not marks_text(project_directory)):
        with ui.row().classes("items-center justify-center gap-1 q-mt-sm no-wrap").mark("no-position"):
            ui.icon("warning").classes("text-amber-4 text-sm")
            ui.label(t("home.no_position")).classes("text-sm text-amber-4")


def _render_control_point_notices(project_directory: Path) -> None:
    """A file with too few points, a height corrected without help, and points that lie off after the adjustment."""
    few = too_few_points_text(project_directory)
    lines = [few] if few else result_notices(project_directory)
    if not lines:
        return
    with ui.column().classes("items-center gap-1 q-mt-sm").style("max-width: 80%").mark("control-point-notice"):
        for line in lines:
            ui.label(line).classes("text-sm text-amber-4")
        ui.button(t("home.workspace.review_control_points"), icon="my_location", on_click=lambda: ui.navigate.to("/control-points")).props(
            "outline dense no-caps").classes("sam-button-secondary").mark("control-point-notice-open")


def _render_wrong_places(project_directory: Path) -> None:
    """Warn that a part of a 360 degree video may stand at the wrong place in the model."""
    count = unsolved_places(project_directory)
    if count:
        with ui.row().classes("items-center justify-center gap-1 q-mt-sm no-wrap").mark("wrong-places"):
            ui.icon("warning").classes("text-amber-4 text-sm")
            ui.label(t("home.wrong_places", count=count)).classes("text-sm text-amber-4")


def _render_continue(project: dict, directory: Path, note: dict) -> None:
    """A run that stopped after its cloud was finished: continue with what is left, with or without the splat."""
    if job_alive(directory):  # its last job goes on alone
        ui.label(t("processing.error.export_job_running")).classes("text-amber-4 text-sm q-mt-md").style("max-width: 80%").mark("continue-wait")

        def follow() -> None:
            if not job_alive(directory):
                ui.navigate.reload()

        ui.timer(2.0, follow)
        return
    changed = state.processing.settings_changed_since_cloud(directory, note)
    splat = splat_settings(project)
    open_splat = splat["enabled"] and not stays(directory, splat["quality"])
    left = [*([t("splat.title")] if open_splat else []), *(["DXF/IFC"] if auto_dxf_requested(project.get("settings")) else [])]
    hint = "home.workspace.continue_hint_earlier" if note.get("superseded") else "home.workspace.continue_hint"
    ui.label(t(hint, steps=", ".join(left) or t("home.workspace.continue_finish"))).classes(
        "sam-muted text-sm q-mt-md").style("max-width: 80%").mark("continue-hint")
    if changed:
        ui.label(t("home.workspace.continue_settings_changed")).classes("text-amber-4 text-sm q-mt-sm").style("max-width: 80%").mark("continue-changed")
    with ui.row().classes("q-mt-md gap-2 justify-center"):
        label = t("home.workspace.continue_old_cloud" if changed else "home.workspace.continue_processing")
        ui.button(label, icon="play_arrow", on_click=lambda: _continue_after_cloud()).classes("sam-button-primary").mark("continue-run")
        if open_splat:
            ui.button(t("home.workspace.continue_without_splat"), icon="skip_next", on_click=lambda: _continue_after_cloud(without_splat=True)).props(
                "outline").classes("sam-button-secondary").tooltip(t("home.workspace.continue_without_splat_tooltip")).mark("continue-without-splat")


def _show_exported_las_in_explorer(expected_directory: Path) -> None:
    """Open the local file manager with the exported LAS/LAZ resolved strictly from the active project."""
    if not is_local_client():
        return
    current = state.active_project()
    if current is None or state.active_project_directory is None:
        return
    active_directory = state.active_project_directory.resolve()
    if active_directory != expected_directory.resolve():
        return
    workflow = _live_workflow(current)
    target = exported_las_path(active_directory, {**current, "workflow": workflow})
    if target is None:
        ui.notify(t("home.workspace.las_missing"), type="warning")
        return
    try:
        opened = show_in_explorer(target)
    except OSError as error:
        ui.notify(t("home.workspace.open_explorer_failed", error=error), type="negative")
        return
    if not opened:
        ui.notify(t("home.workspace.las_missing"), type="warning")


def _render_las_saved_row(
    text: str,
    *,
    project_directory: Path,
    label_marker: str,
    button_marker: str,
    target_exists: bool,
) -> None:
    """Show the saved LAS/LAZ path and, for local clients while the file exists, a button to reveal it."""
    with ui.row().classes("items-center justify-center gap-2 flex-wrap q-mt-md").style("max-width: 80%"):
        ui.label(text).classes("sam-muted text-sm").style("overflow-wrap: anywhere").mark(label_marker)
        if target_exists and is_local_client():
            expected = project_directory.resolve()
            ui.button(
                t("home.workspace.show_in_explorer"),
                icon="folder_open",
                on_click=lambda directory=expected: _show_exported_las_in_explorer(directory),
            ).props("outline dense no-caps").classes("sam-show-explorer text-cyan-4 text-xs q-px-sm").mark(button_marker)


def _render_project_workspace(project: dict | None) -> None:
    """Render the useful entry action for either an empty or active workspace."""
    with ui.element("div").classes("sam-dropzone column items-center justify-center text-center"):
        ui.icon("photo_library")
        if project is None:
            ui.label(t("home.workspace.drop_title")).classes("sam-dropzone-title")
            ui.label(t("home.workspace.drop_hint")).classes("sam-muted text-sm q-mt-sm")
            with ui.row().classes("q-mt-xl gap-3"):
                ui.button(t("home.workspace.create_project"), icon="add", on_click=lambda: ui.navigate.to("/projects")).classes("sam-button-primary")
                ui.button(t("home.workspace.open_project"), icon="folder_open", on_click=lambda: ui.navigate.to("/projects")).props("outline").classes("sam-button-secondary")
            return

        acquisition = project.get("acquisition", {})
        sources = acquisition.get("sources", project.get("paths", {}))
        capture_type = acquisition.get("type", "drone_gps")
        source = (
            sources.get("panorama_image_directory") or sources.get("panorama_video_path")
            if capture_type == "panorama_360"
            else sources.get("video_path") or sources.get("image_directory", "")
        )
        if is_combined(project):
            source = recordings_summary(acquisition["recordings"])
        if is_scan(project):
            source = ", ".join(Path(path).name for path in (acquisition.get("scan") or {}).get("files") or [])
        ui.icon("folder_open")
        ui.label(t("home.workspace.ready")).classes("sam-dropzone-title")
        ui.label(source or t("home.workspace.no_source")).classes("sam-muted text-sm q-mt-sm").style("max-width: 80%; overflow-wrap: anywhere")
        if is_combined(project) and state.active_project_directory:
            render_recordings_report(state.active_project_directory)
        if state.active_project_directory:
            _render_depth_model_failure(state.active_project_directory)
            _render_wrong_places(state.active_project_directory)
            _render_no_position(state.active_project_directory)
            _render_control_point_notices(state.active_project_directory)
        workflow = _live_workflow(project)
        with ui.row().classes("q-mt-xl gap-3"):
            ui.button(t("home.workspace.review_settings"), icon="tune", on_click=lambda: ui.navigate.to("/settings")).classes("sam-button-primary")
            sparse_ready = workflow.get("alignment") == "completed"
            sparse_button = ui.button(
                t("home.workspace.open_sparse"),
                icon="hub",
                on_click=lambda: ui.navigate.to("/sparse"),
            ).props("outline").classes("sam-button-secondary")
            sparse_button.set_enabled(sparse_ready)
            sparse_button.set_visibility(not is_scan(project))
        processing_active = state.processing.is_running(state.active_project_directory) if state.active_project_directory else False
        if state.active_project_directory and run_alive(state.active_project_directory) is not None:
            processing_active = True  # started from the command line
        limit_wait_notice(lambda: state.active_project_directory)
        mode = workflow.get("control_points_mode", "none")
        if processing_active:
            ui.label(t("home.workspace.processing_running")).classes("sam-muted text-sm q-mt-md")
        active = processing_active or _workflow_is_active(workflow)
        note = None if processing_active or is_scan(project) else stopped_after_cloud(state.active_project_directory)
        if note is not None and note.get("superseded"):  # the state shown is the one of the run after it
            _render_continue(project, state.active_project_directory, note)
        progress = project.get("processing", {}).get("progress", {})
        if state.active_project_directory:
            stop_button(state.active_project_directory, progress)
        if active:
            _render_processing_progress(project)
        elif note is not None and not note.get("superseded"):
            _render_continue(project, state.active_project_directory, note)
        elif workflow.get("control_points") == "waiting" or next_step(project, state.active_project_directory) is not None:
            if isinstance((project.get("processing") or {}).get("continue_at"), dict):
                ui.label(t(f"home.continue_at.{next_step(project, state.active_project_directory)}")).classes(
                    "sam-muted text-sm q-mt-md").style("max-width: 80%").mark("continue-at")
            if missing := marks_text(state.active_project_directory):
                ui.label(missing).classes("text-amber-4 q-mt-md").style("max-width: 80%").mark("marks-needed")
            ui.button(
                t("home.workspace.continue_processing"),
                icon="play_arrow",
                on_click=lambda: _continue_after_control_points(),
            ).classes("sam-button-primary q-mt-md")
            ui.button(
                t("home.workspace.review_control_points"),
                icon="my_location",
                on_click=lambda: ui.navigate.to("/control-points"),
            ).props("outline").classes("sam-button-secondary q-mt-md q-ml-sm")
        elif workflow.get("classification") != "completed" or progress.get("restart"):
            action_label = (
                t("home.workspace.start_after_alignment")
                if mode == "after_alignment"
                else t("home.workspace.start_automatic")
            )
            with ui.row().classes("items-center gap-3 q-mt-md"):
                ui.button(action_label, icon="play_arrow", on_click=lambda: _start_processing()).classes("sam-button-primary")
                if (mode in {"auto", "after_alignment"} and not is_scan(project)
                        and workflow.get("alignment") == "not_started" and not acquisition.get("locked")
                        and not (project.get("processing") or {}).get("started_at")
                        and state.active_project_directory
                        and not (state.active_project_directory / "control_points" / "control_points.csv").is_file()):
                    ui.link(t("home.workspace.no_control_points"), "/control-points").classes("text-sm")
        elif is_scan(project):
            folder, full = scan_status.full_cloud(state.active_project_directory)
            if full.get("state") == "complete":
                _render_las_saved_row(
                    t("home.scan.full_ready", folder=folder),
                    project_directory=state.active_project_directory,
                    label_marker="scan-full-ready",
                    button_marker="show-scan-full-in-explorer",
                    target_exists=exported_las_path(state.active_project_directory, project) is not None,
                )
            elif folder is not None:
                ui.button(t("home.scan.export_full"), icon="file_download", on_click=lambda: _export_las()).classes(
                    "sam-button-primary q-mt-md").tooltip(t("home.scan.export_full_tooltip")).mark("scan-export-full")
        elif workflow.get("export") != "completed":
            ui.button(t("home.workspace.export_las"), icon="file_download", on_click=lambda: _export_las()).classes("sam-button-primary q-mt-md")
        elif state.active_project_directory and workflow.get("export") == "completed":
            output = exported_las_path(state.active_project_directory, {**project, "workflow": workflow})
            if output is not None:
                try:
                    byte_count = output.stat().st_size
                except OSError:
                    byte_count = None
                if byte_count is not None:
                    size = format_size_mb(byte_count / 1_000_000) if byte_count >= 1_000_000 else f"{byte_count} B"
                    _render_las_saved_row(
                        t("home.workspace.las_saved", path=output, size=size),
                        project_directory=state.active_project_directory,
                        label_marker="las-saved-path",
                        button_marker="show-las-in-explorer",
                        target_exists=True,
                    )
        if not processing_active and not _workflow_is_active(workflow) and _cache_available():
            ui.button(
                t("home.workspace.refine_from_cache"),
                icon="refresh",
                on_click=lambda: _refine_from_cache(),
            ).props("outline").classes("sam-button-secondary q-mt-md").tooltip(
                t("home.workspace.refine_from_cache_tooltip")
            )
        if (not processing_active and not _workflow_is_active(workflow)
                and workflow.get("classification") in {"completed", "failed"} and _reclassification_available()):
            engine_name = "FlurSeg" if classification_engine(project.get("settings", {}).get("classification", {})) == "flurseg" else "SAM3"
            ui.button(
                t("home.workspace.reclassify", engine=engine_name),
                icon="auto_awesome",
                on_click=lambda: _reclassify(),
            ).props("outline").classes("sam-button-secondary q-mt-md q-ml-sm").tooltip(
                t("home.workspace.reclassify_tooltip")
            )
        if workflow.get("classification") == "completed":  # an automatic decision the user can change in the settings
            from samcloud.app.pages.settings import scene_text

            if found := scene_text(state.active_project_directory):
                ui.label(found).classes("text-sm sam-muted q-mt-md").mark("scene-found")
        if project.get("processing", {}).get("last_error"):
            ui.label(str(display_progress_text(project["processing"]["last_error"]))).classes("text-red-4 text-sm q-mt-md")


def _dxf_unavailable_reason(project: dict | None) -> str | None:
    """Return why the DXF step cannot be opened yet, or None when it can (file existence checks only)."""
    from samcloud.app.dxf_controller import dxf_unavailable_reason

    return dxf_unavailable_reason(state.active_project_directory if project is not None else None)


def _workflow_steps(project: dict | None) -> tuple[tuple[str, str], ...]:
    """Workflow steps shown in the side panel, numbered in this order.

    FlurSeg projects have no DXF/IFC step, the splat step exists only if switched on, and a laser scan is measured and
    registered already. The stored workflow keeps the entries of all steps."""
    hidden = {"dxf"} if project is not None and settings_use_flurseg(project.get("settings", {})) else set()
    if not splat_settings(project)["enabled"]:
        hidden.add("splat")
    if is_scan(project):
        hidden.update(_SCAN_SKIPPED)
    return tuple(step for step in _WORKFLOW if step[1] not in hidden)


def _workflow_is_active(workflow: dict) -> bool:
    """Return whether any persisted workflow stage still needs processing."""
    return any(
        status in {"running", "queued"}
        for status in workflow.values()
        if isinstance(status, str)
    )


def _auto_without_control_points(project: dict | None, project_directory: Path | None = None) -> bool:
    """Whether the project is in ``auto`` mode but has no ``control_points.csv`` (so the GCP step does not apply)."""
    if project is None:
        return False
    if project.get("workflow", {}).get("control_points_mode", "auto") != "auto":
        return False
    directory = project_directory if project_directory is not None else state.active_project_directory
    if directory is None:
        return True
    return not (Path(directory) / "control_points" / "control_points.csv").is_file()


def _control_points_status_text(project: dict | None, status: str) -> str:
    """Status text of the control-point step; auto mode without control points reads 'skipped (no control points)'."""
    if status in {"skipped", "not_started", "not started"} and _auto_without_control_points(project):
        return t("home.status.skipped_no_control_points")
    return _status_text(status)


def _run_started_epoch(project: dict | None) -> float | None:
    """Start time (epoch seconds) of the run the project's ``processing.started_at`` belongs to."""
    started = ((project or {}).get("processing") or {}).get("started_at")
    if isinstance(started, (int, float)):
        return float(started)
    if isinstance(started, str) and started:
        try:
            parsed = datetime.fromisoformat(started)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _control_points_display(project: dict | None, status: str, progress: dict | None = None) -> tuple[str, str | None]:
    """Status text and display kind (None, "active", "completed", "neutral") of the control-point step.

    Without control points the AprilTag search result replaces "skipped (no control points)"; the
    pipeline, its files and the stored workflow are not touched by this display.
    """
    text = _control_points_status_text(project, status)
    if (
        project is None
        or status not in {"skipped", "not_started", "not started"}
        or not _auto_without_control_points(project)
    ):
        return text, None
    progress = progress or {}
    try:
        percent = float(progress.get("percent") or 0.0)
    except (TypeError, ValueError):
        percent = 0.0
    past_search = percent >= 57.0 or _phase_of_stage(progress.get("stage_key"), progress) in {
        "dense_cloud", "classification", "refinement",
    }
    try:
        found = apriltag_step_display(
            state.active_project_directory,
            enabled=apriltags_enabled(project),
            alignment_running=project.get("workflow", {}).get("alignment") == "running",
            past_search=past_search,
            run_started_at=_run_started_epoch(project),
        )
    except Exception as error:  # display only: never break the page
        LOGGER.warning("AprilTag step status unavailable: %s", error)
        found = None
    return found if found is not None else (text, None)


def _step_class(index: int, key: str | None, status: str, project: dict | None, kind: str | None = None) -> str:
    """CSS classes of one workflow step from its (live) status."""
    step_class = "sam-workflow-step"
    if index == 1 and project is None:
        step_class += " is-active"
    elif kind == KIND_COMPLETED:
        step_class += " is-complete"
    elif kind is not None:
        pass  # neutral display text: no highlight
    elif status == "completed":
        step_class += " is-complete"
    elif status == "running" or (status == "ready" and key != "dxf"):
        step_class += " is-active"
    return step_class


def _live_workflow(project: dict | None, snapshot: dict | None = None) -> dict:
    """Overlay live pipeline progress onto persisted workflow statuses, then skip the idle GCP step in auto mode.

    ``snapshot`` lets a caller pass the progress it already read, so statuses and phase texts
    come from the same snapshot.
    """
    statuses = _overlay_live_progress(project, snapshot)
    if (
        project is not None
        and project.get("workflow", {}).get("control_points") in {"not_started", "skipped"}
        and statuses.get("control_points") in {"not_started", "completed"}
        and _auto_without_control_points(project)
    ):
        statuses["control_points"] = "skipped"
    if is_scan(project):
        statuses.update(dict.fromkeys(_SCAN_SKIPPED, "skipped"))
        directory = state.active_project_directory
        if directory is not None and statuses.get("refinement") == "completed" and scan_status.problems(directory, "refinement"):
            statuses["refinement"] = "partial"
    return statuses


def _scan_problem_text(project: dict | None, key: str | None) -> str:
    """What a finished scan run could not make, for the workflow step ``key``: one line per stage."""
    if not is_scan(project) or state.active_project_directory is None:
        return ""

    def parts(names: list[str]) -> str:
        return ", ".join(translate_or(f"home.scan.part.{name.replace(' ', '_')}", name) for name in names)

    lines = []
    for stage, entry in scan_status.problems(state.active_project_directory, key or "").items():
        text = entry["error"]
        if entry.get("failed"):
            text = t("home.scan.failed_parts", names=parts(entry["failed"]))
            if entry.get("finished"):
                text += " " + t("home.scan.finished_parts", names=parts(entry["finished"]))
        name = re.sub("[^a-z0-9]+", "_", stage.lower())
        lines.append(f"{translate_or(f'home.scan.stage.{name}', stage)}: {text}")
    return "\n".join(lines)


def _set_step_text(label: ui.label, project: dict | None, key: str | None, status: str, text: str) -> None:
    """Show the status text of a step; steps 1 and 2 with the number of cameras when it is known."""
    counted = camera_step_display(project, state.active_project_directory, key or "", status, text)
    label.set_text(counted[0] if counted else text)
    # CSS capitalize would capitalize every word; translated statuses and texts with a number are cased already.
    if counted or current_language() != "en":
        label.style("text-transform:none")
    else:
        label.style(remove="text-transform:none")
    label.classes(add="text-amber-4" if counted and counted[1] else "",
                  remove="" if counted and counted[1] else "text-amber-4")


def _overlay_live_progress(project: dict | None, snapshot: dict | None = None) -> dict:
    """Overlay live pipeline progress onto persisted workflow statuses."""
    if project is None:
        return {}
    statuses = shown_workflow(project, state.active_project_directory)
    if not _workflow_is_active(statuses) or statuses.get("export") == "running":
        return statuses
    if snapshot is None:
        snapshot = _read_progress(project, state.active_project_directory)
    percent = float(snapshot.get("percent", 0))
    stage = str(snapshot.get("stage", ""))
    if stage == "Waiting for control points":
        statuses.update({
            "alignment": "completed",
            "control_points": "waiting",
            "dense_cloud": "not_started",
            "classification": "not_started",
        })
    else:
        running_phase = _phase_of_stage(snapshot.get("stage_key"), snapshot)
        if running_phase is not None:
            position = _PHASE_ORDER.index(running_phase)
            has_prepare = _has_prepare_stage(snapshot)
            for phase in _PHASE_ORDER[:position]:
                if phase == "acquisition" and not has_prepare:
                    continue  # resume runs and older progress files: step 1 stays "ready"
                if statuses.get(phase) not in {"skipped", "waiting"}:
                    statuses[phase] = "completed"
            statuses[running_phase] = "running"
            if running_phase == "acquisition" and statuses.get("alignment") == "running":
                statuses["alignment"] = "queued"  # the highlight moves to step 2 once the images are prepared
            if running_phase == "acquisition" and is_scan(project) and statuses.get("classification") == "running":
                statuses["classification"] = "queued"  # step 2 of a scan
            return statuses
        if _prepare_pending(project, snapshot):
            statuses["acquisition"] = "running"
            if statuses.get("alignment") == "running":
                statuses["alignment"] = "queued"
            return statuses
        if percent >= 57:
            statuses["alignment"] = "completed"
            statuses["dense_cloud"] = "completed" if percent >= 87 else "running"
        if percent >= 87:
            statuses["classification"] = "completed" if percent >= 93 else "running"
        if percent >= 93:
            statuses["refinement"] = "completed" if percent >= 100 else "running"
    return statuses


def _has_prepare_stage(progress: dict) -> bool:
    """Whether the run prepares images or imports a scan (only then step 1 gets a bar)."""
    return any(item.get("key") in _PHASE_STAGES["acquisition"] for item in progress.get("stages", []))


def _prepare_pending(project: dict | None, progress: dict) -> bool:
    """Whether a freshly started full run has not reported its image preparation yet (no progress file so far).

    Resume, reclassify and refine runs and old progress files without a prepare stage never count.
    """
    if project is None or project.get("workflow", {}).get("alignment") != "running":
        return False
    if _has_prepare_stage(progress) or progress.get("stages"):
        return False
    return str(progress.get("stage") or "Preparing images") == "Preparing images"


def _phase_of_stage(stage_key, progress: dict | None = None) -> str | None:
    """Workflow phase that contains an estimator stage key.

    With ``progress``, a key without a fixed phase (e.g. a stage a newer pipeline plans) joins the
    phase of the planned stage before it, so every remaining second belongs to exactly one phase.
    """
    for phase, members in _PHASE_STAGES.items():
        if stage_key in members:
            return phase
    if progress is not None:
        return _stage_phases(progress).get(stage_key)
    return None


def _stage_phases(progress: dict) -> dict:
    """Phase of every stage in an estimator snapshot (unknown keys follow the stage before them)."""
    phases: dict = {}
    previous = None
    for item in progress.get("stages") or []:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        phase = next((name for name, members in _PHASE_STAGES.items() if key in members), None) or previous
        if phase is not None:
            phases[key] = phase
            previous = phase
    return phases


def _phase_items(stage: str, progress: dict) -> list[dict]:
    """Estimator stages of one workflow phase, in plan order."""
    phases = _stage_phases(progress)
    return [item for item in progress.get("stages") or []
            if isinstance(item, dict) and phases.get(item.get("key")) == stage]


def _phase_eta(stage: str, statuses: dict, progress: dict) -> float | None:
    """Remaining seconds of one workflow phase from the estimator snapshot.

    Uses the same numbers as the snapshot's ``eta_seconds`` (running stage: ``stage_eta_seconds``,
    pending stages: ``expected_seconds``), so the phases' remaining times add up to the total ETA.
    """
    if statuses.get(stage) in {"completed", "skipped"}:
        return None
    remaining = 0.0
    found = False
    for item in _phase_items(stage, progress):
        if item.get("status") in {"done", "skipped", "failed"}:
            continue
        found = True
        if item.get("status") == "running" and progress.get("stage_eta_seconds") is not None:
            remaining += float(progress["stage_eta_seconds"])
        else:
            remaining += float(item.get("expected_seconds") or 0.0)
    return remaining if found else None


def _nobreak_parts(text: str) -> str:
    """Display form of a phase text: a value never wraps in the middle, lines break only at the " · " separators."""
    return " · ".join(part.replace(" ", " ") for part in text.split(" · "))


def _phase_text(stage: str, statuses: dict, progress: dict) -> str:
    percent = _phase_percent(stage, statuses, progress)
    # A remaining time only belongs to a phase of a run that is actually going on.
    eta = _phase_eta(stage, statuses, progress) if statuses.get(stage) in {"running", "queued"} else None
    detail = ""
    if (statuses.get(stage) == "running" and progress.get("stage_key") in {"prepare_images", "scan_import", "control_points"}
            and stage == _phase_of_stage(progress["stage_key"])):
        detail = str(display_progress_text(progress.get("detail") or ""))
    parts = [f"{percent:.0f}%"]
    if detail:
        parts.append(detail)
    if eta is not None and percent < 100.0:
        parts.append(_format_span(eta))
    return " · ".join(parts)


# progress.json snapshots by path: (file signature, parsed content).
_PROGRESS_FILE_CACHE: dict[str, tuple[tuple[int, int], dict]] = {}


def _load_progress_file(path: Path) -> dict | None:
    """Parsed progress.json; every reader of an unchanged file gets the same snapshot.

    The main progress bar and the workflow panel refresh on separate timers; reading through this
    cache keeps their stage and total ETAs from one snapshot. A half-written file keeps the last one.
    """
    key = str(path)
    try:
        stat = path.stat()
    except OSError:
        return None
    signature = (stat.st_mtime_ns, stat.st_size)
    cached = _PROGRESS_FILE_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return dict(cached[1])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(cached[1]) if cached is not None else None
    if not isinstance(data, dict):
        return None
    _PROGRESS_FILE_CACHE[key] = (signature, data)
    return dict(data)


def _progress_file_is_stale(file_progress: dict, project: dict) -> bool:
    """Whether a progress file was started before the current run (its tracker starts after the app stores started_at)."""
    run_started = _run_started_epoch(project)
    file_started = file_progress.get("started_at")
    if run_started is None or not isinstance(file_started, (int, float)):
        return False
    return float(file_started) < run_started - 2.0


def _read_progress(project: dict, project_directory: Path | None) -> dict:
    """Read pipeline progress, with a stage-based fallback for older runs."""
    processing = project.get("processing", {})
    progress = dict(processing.get("progress", {}))
    workflow = project.get("workflow", {})
    if workflow.get("export") == "running":
        # Only a separately launched export sets this flag. Its clock starts before the worker loads.
        progress.setdefault("stage", "Exporting LAS")
        started = _run_started_epoch(project)
        if project_directory is not None and not is_scan(project) and started is not None:
            snapshot = _load_progress_file(project_directory / "reports" / "export_progress.json") or {}
            file_started = snapshot.get("started_at")
            if isinstance(file_started, (int, float)) and file_started >= started:
                progress.update(snapshot)
        progress["started_at"] = started
        return progress
    if project_directory is not None:
        file_progress = _load_progress_file(project_directory / "reports" / "progress.json") or {}
        if file_progress.get("stage") == "Stopped by you" or (
                progress.get("stage") == "Preparing images" and _progress_file_is_stale(file_progress, project)):
            file_progress = {}  # left over from an earlier run: the run just started has not written its own yet
        progress.update(file_progress)

    if project_directory is not None and not progress.get("stage"):
        log_path = project_directory / "reports" / "pipeline.log"
        if log_path.exists():
            try:
                log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                last_command = next(
                    (line.lower() for line in reversed(log_lines) if line.startswith(">>>")),
                    "",
                )
                log_stage = (
                    ("patch_match_stereo", 62, "Building dense cloud"),
                    ("stereo_fusion", 78, "Fusing dense cloud"),
                    ("model_converter", 84, "Preparing classification"),
                    ("classify.py", 87, "Classifying point cloud"),
                    ("image_undistorter", 57, "Preparing dense reconstruction"),
                    ("mapper", 32, "Aligning cameras"),
                    ("feature_extractor", 5, "Extracting features"),
                    ("matcher", 18, "Matching images"),
                )
                for marker, percent, stage in log_stage:
                    if marker in last_command:
                        progress.update({"percent": percent, "stage": stage})
                        break
            except OSError:
                pass
    fallback = (
        ("alignment", 32, "Aligning cameras"),
        ("dense_cloud", 62, "Building dense cloud"),
        ("classification", 87, "Classifying point cloud"),
        ("export", 98, "Exporting LAS"),
    )
    if not progress.get("stage"):
        for key, percent, stage in fallback:
            if workflow.get(key) in {"running", "queued"}:
                progress.update({"percent": percent, "stage": stage})
                break

    if not progress:
        progress = {"percent": 0, "stage": "Preparing images", "detail": ""}
    return progress


def _remaining_seconds(snapshot: dict, now: float, waited: float = 0.0) -> float | None:
    """Remaining time of the run. DXF/IFC and AI review have no share to measure, only an expected end; once that has
    passed there is no number (-1) instead of a wrong one. ``waited``: seconds they wait for the AI usage limit on top."""
    if not snapshot.get("export_until"):
        return snapshot.get("eta_seconds")
    left = float(snapshot["export_until"]) + waited - now
    return left if left > 0 else -1.0


def _format_span(seconds: float | None) -> str:
    """Duration as "1h 05m" / "2m 05s" (or the "calculating" text when unknown)."""
    if seconds is None or seconds < 0:
        return t("home.duration.calculating")
    total_seconds = int(seconds)
    minutes, remaining_seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return t("home.duration.hours_minutes", hours=hours, minutes=f"{minutes:02d}")
    return t("home.duration.minutes_seconds", minutes=minutes, seconds=f"{remaining_seconds:02d}")


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return _format_span(seconds)
    return t("common.remaining", time=_format_span(seconds))


def _format_elapsed(seconds: float | None) -> str:
    return _format_span(seconds)


def _render_processing_progress(project: dict) -> None:
    """Render a live progress bar and refresh it while processing runs."""
    exporting = project.get("workflow", {}).get("export") == "running"
    initial = _read_progress(project, state.active_project_directory)
    progress_bar = ui.linear_progress(
        value=float(initial.get("percent", 0)) / 100,
        show_value=False,
    ).classes("w-full q-mt-md")
    stage_label = ui.label().classes("sam-muted text-sm")
    photo_label = ui.label().classes("sam-muted text-sm")
    eta_label = ui.label().classes("sam-muted text-sm")

    def refresh() -> None:
        current_project = state.active_project()
        if current_project is None:
            return
        if exporting and current_project.get("workflow", {}).get("export") in {"completed", "failed"}:
            ui.navigate.reload()
            return
        snapshot = _read_progress(current_project, state.active_project_directory)
        percent = max(0.0, min(100.0, float(snapshot.get("percent", 0))))
        started_at = (
            snapshot.get("started_at")
            or current_project.get("processing", {}).get("started_at")
            or current_project.get("project", {}).get("updated_at")
        )
        elapsed = None
        if isinstance(started_at, (int, float)):
            elapsed = max(0.0, datetime.now(timezone.utc).timestamp() - float(started_at))
        elif isinstance(started_at, str):
            try:
                elapsed = max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(started_at)).total_seconds())
            except ValueError:
                pass
        waited = 0.0
        if snapshot.get("export_until") and state.active_project_directory is not None and isinstance(snapshot.get("started_at"), (int, float)):
            waited = limit_wait.seconds_since(state.active_project_directory, float(snapshot["started_at"]))
        eta = _remaining_seconds(snapshot, datetime.now(timezone.utc).timestamp(), waited)
        if eta is None and not (exporting and is_scan(current_project)):
            eta = elapsed * (100.0 - percent) / percent if elapsed and percent > 0 else None
        progress_bar.set_value(percent / 100.0)
        stage_text = _stage_text(snapshot)
        if snapshot.get("stage_eta_seconds") is not None:
            stage_label.set_text(t(
                "home.progress.stage_with_eta",
                stage=stage_text,
                percent=f"{float(snapshot.get('stage_percent', 0)):.0f}",
                time=_format_span(snapshot["stage_eta_seconds"]),
            ))
        else:
            stage_label.set_text(t("home.progress.stage_percent", stage=stage_text, percent=f"{percent:.0f}"))
        if snapshot.get("detail") and (snapshot.get("stage_key") in {"prepare_images", "control_points"} or is_scan(current_project)):
            stage_label.set_text(f"{stage_label.text} · {display_progress_text(snapshot['detail'])}")
        if snapshot.get("photo_total") and not is_scan(current_project):  # a scan counts tiles, see the detail
            photo_label.set_text(t(
                "home.progress.photos",
                processed=snapshot["photo_processed"],
                total=snapshot["photo_total"],
                percent=f"{snapshot['photo_percent']:.0f}",
            ))
        else:
            photo_label.set_text("")
        eta_label.set_text(t("home.progress.elapsed_eta", elapsed=_format_elapsed(elapsed), eta=_format_duration(eta)))

    refresh()
    ui.timer(1.0, refresh)


def _render_workflow(project: dict | None) -> None:
    ui.add_head_html(
        "<style>"
        ".sam-processing-time { margin-top:14px; padding-top:12px; border-top:1px solid var(--sam-line); }"
        ".sam-workflow-step.is-active { padding-right:8px; }"
        ".sam-processing-total { font-size:15px; font-weight:600; color:var(--sam-text); margin-bottom:6px; }"
        "</style>"
    )
    if is_scan(project):  # few steps of different height: one line from circle to circle, none below the last step
        ui.add_head_html(
            "<style>"
            ".sam-workflow-step:not(:last-child)::before { height:auto; bottom:-7px; }"
            ".sam-workflow-step.is-active:not(:last-child)::before { left:25px; }"
            ".sam-workflow-step:not(:has(+ .sam-workflow-step))::before { display:none; }"
            "</style>"
        )
    ui.label(t("home.workflow.title")).classes("sam-workflow-title")
    progress = _read_progress(project, state.active_project_directory) if project else {}
    statuses = _live_workflow(project, progress)
    phase_bars = {}
    phase_labels = {}
    status_labels = {}
    problem_labels = {}
    step_elements = {}
    dxf_step_element = None
    dxf_reason = _dxf_unavailable_reason(project)
    dxf_step = (
        _dxf_step_display(project, state.active_project_directory, _pipeline_processing_active(project, state.active_project_directory))
        if project is not None else {"status": "ready", "percent": 0.0}
    )
    dxf_bar = None
    dxf_bar_row = None
    dxf_status_label = None
    if project is not None and not is_scan(project):
        shown = splat_settings(project)["enabled"]

        def follow_splat_switch() -> None:
            """Switched on or off in another window: draw the panel with or without the step."""
            if state.active_project_directory is not None and splat_jobs.splat_visible(state.active_project_directory) != shown:
                ui.navigate.reload()

        ui.timer(3.0, follow_splat_switch)
    for index, (label, key) in enumerate(_workflow_steps(project), start=1):
        if key == "splat":
            render_splat_step(index, state.active_project_directory)
            continue
        if key == "dxf" and project is not None:
            status = dxf_step["status"] if dxf_step["status"] != "ready" else ("ready" if dxf_reason is None else dxf_reason)
        else:
            status = (
                statuses.get(key, "ready") if key == "acquisition" and project is not None
                else "ready" if key is None and project is not None
                else statuses.get(key, "not started")
            )
        control_points_kind = None
        control_points_text = ""
        if key == "control_points":
            control_points_text, control_points_kind = _control_points_display(project, status, progress)
        step_class = _step_class(index, key, status, project, control_points_kind)
        if key == "dxf" and project is not None:
            step_class = _step_class(index, "dxf", dxf_step["status"], project)
        with ui.element("div").classes(step_class) as step_element:
            if key != "dxf":
                step_elements[key] = step_element
            else:
                dxf_step_element = step_element
            ui.label(str(index)).classes("sam-step-number")
            step_key = _SCAN_STEP_LABELS.get(key, key) if is_scan(project) else key
            ui.label(translate_or(f"workflow.step.{step_key}", label)).classes("sam-step-label")
            if key == "dxf" and project is not None and dxf_step["status"] == "ready" and dxf_reason is not None:
                status_label = ui.label(status.replace("_", " ")).classes("sam-step-status")
                status_label.style("text-transform:none").mark("home-dxf-status")
                dxf_status_label = status_label
            else:
                status_text = (
                    control_points_text if key == "control_points"
                    else _dxf_status_display(dxf_step) if key == "dxf"
                    else _status_text(status)
                )
                status_label = ui.label().classes("sam-step-status")
                _set_step_text(status_label, project, key, status, status_text)
                status_labels[key] = status_label
                if key == "dxf":
                    status_label.mark("home-dxf-step-status")
                    dxf_status_label = status_label
            if is_scan(project) and key in scan_status.STEPS:
                problem_labels[key] = ui.label(_scan_problem_text(project, key)).classes("text-red-4 text-xs").style(
                    "white-space: pre-line; overflow-wrap: anywhere").mark(f"scan-problem-{key}")
            if key == "dxf" and project is not None:
                if dxf_reason is None:
                    ui.button(t("home.workflow.open_dxf"), icon="architecture", on_click=lambda: ui.navigate.to("/dxf")).props("flat dense no-caps").classes("text-cyan-4 text-xs q-mt-xs").mark("home-open-dxf")
                else:
                    # A disabled q-btn swallows hover events, so the tooltip lives on a wrapping element.
                    with ui.element("div").classes("inline-block q-mt-xs") as dxf_slot:
                        ui.button(t("home.workflow.open_dxf"), icon="architecture").props("flat dense no-caps disable").classes("text-xs").mark("home-open-dxf")
                    dxf_slot.tooltip(dxf_reason)
                if dxf_step["status"] in {"completed", "running", "queued"}:
                    with ui.row().classes("items-center gap-2 w-full q-mt-xs") as dxf_bar_row:
                        dxf_bar = ui.linear_progress(value=dxf_step["percent"] / 100.0, show_value=False).classes("flex-1").mark("home-dxf-bar")
                    dxf_bar_row.set_visibility(dxf_step["status"] != "queued")
            show_bar = key in _PHASE_RANGES and project is not None
            if key == "acquisition" and show_bar:
                show_bar = _has_prepare_stage(progress) or _prepare_pending(project, progress)
            if show_bar:
                phase_percent = _phase_percent(key, statuses, progress)
                with ui.row().classes("items-center gap-2 w-full q-mt-xs"):
                    phase_bar = ui.linear_progress(
                        value=phase_percent / 100.0,
                        show_value=False,
                    ).classes("flex-1")
                    phase_label = ui.label(_nobreak_parts(_phase_text(key, statuses, progress))).classes("text-xs sam-muted").style(
                        "min-width:0; overflow-wrap:anywhere"
                    )
                phase_bars[key] = phase_bar
                phase_labels[key] = phase_label

    if shown_workflow(project, state.active_project_directory).get("classification") == "completed":
        timing = _processing_time_summary(state.active_project_directory)
        if timing is not None:
            with ui.element("div").classes("sam-processing-time"):
                ui.label(t("home.workflow.total_time", time=_format_elapsed(timing["total_seconds"]))).classes("sam-processing-total")
                for name, seconds in timing["groups"].items():
                    with ui.row().classes("items-center justify-between w-full no-wrap"):
                        group_key = _TIME_GROUP_KEYS.get(name)
                        ui.label(translate_or(group_key, name) if group_key else name).classes("text-xs sam-muted")
                        ui.label(_format_elapsed(seconds)).classes("text-xs sam-muted")
                for name in timing["running"]:
                    with ui.row().classes("items-center justify-between w-full no-wrap").mark("time-running"):
                        ui.label(t(_TIME_GROUP_KEYS[name])).classes("text-xs sam-muted")
                        ui.label(_status_text("running")).classes("text-xs text-cyan-4")
                if timing.get("dxf_pending"):
                    with ui.row().classes("items-center justify-between w-full no-wrap"):
                        ui.label(translate_or("home.time_group.dxf_ifc", "DXF/IFC")).classes("text-xs sam-muted")
                        ui.label(t("home.workflow.not_created")).classes("text-xs sam-muted")
                elif timing.get("dxf_reused_unrecorded"):
                    with ui.row().classes("items-center justify-between w-full no-wrap"):
                        ui.label(translate_or("home.time_group.dxf_ifc", "DXF/IFC")).classes("text-xs sam-muted")
                        ui.label(t("home.workflow.reused_no_time")).classes("text-xs sam-muted")
                with ui.row().classes("items-center justify-between w-full no-wrap q-mt-xs"):
                    ui.label(t("home.workflow.total")).classes("text-xs").style("font-weight:600")
                    ui.label(_format_elapsed(timing["total_seconds"])).classes("text-xs").style("font-weight:600").mark("home-total-time")
        storage = _storage_summary(state.active_project_directory)
        if storage is not None:
            after = float(storage.get("after_bytes", 0)) / 1024 ** 3
            ui.label(t("home.workflow.storage", size=f"{after:.1f}")).classes("text-xs sam-muted")

    project_share_slot = None
    previous_dxf_status = dxf_step["status"]
    previous_classification_status = statuses.get("classification")
    if project is not None:
        with ui.column().classes("w-full") as project_share_slot:
            def render_project_share(current_project: dict) -> None:
                try:
                    project_share_slot.clear()
                    with project_share_slot:
                        render_project_share_button(state.active_project_directory, current_project)
                except Exception as error:
                    LOGGER.warning("project share button unavailable: %s", error, exc_info=True)

            render_project_share(project)

    # A manual review can start while this page is open. Active workflows already poll this step below.
    if project is not None and dxf_status_label is not None and not _workflow_is_active(project.get("workflow", {})):
        def refresh_dxf_step() -> None:
            nonlocal previous_dxf_status
            current_project = state.active_project()
            if current_project is None:
                return
            current = _dxf_step_display(
                current_project,
                state.active_project_directory,
                _pipeline_processing_active(current_project, state.active_project_directory),
            )
            current_reason = _dxf_unavailable_reason(current_project)
            if current["status"] == "ready" and current_reason is not None:
                dxf_status_label.set_text(current_reason.replace("_", " "))
            else:
                dxf_status_label.set_text(_dxf_status_display(current))
            if dxf_step_element is not None:
                dxf_step_element.classes(
                    replace=_step_class(_WORKFLOW_INDEX["dxf"], "dxf", current["status"], current_project)
                )
            if dxf_bar is not None:
                dxf_bar.set_value(current["percent"] / 100.0)
            if dxf_bar_row is not None:
                dxf_bar_row.set_visibility(current["status"] in {"running", "completed"})
            if current["status"] == "completed" and previous_dxf_status != "completed" and project_share_slot is not None:
                render_project_share(current_project)
            previous_dxf_status = current["status"]

        ui.timer(2.0, refresh_dxf_step)

    if project is not None and _workflow_is_active(project.get("workflow", {})):
        def refresh_workflow() -> None:
            nonlocal previous_classification_status, previous_dxf_status
            current_project = state.active_project()
            if current_project is None:
                return
            current_progress = _read_progress(current_project, state.active_project_directory)
            current_statuses = _live_workflow(current_project, current_progress)
            for key, problem_label in problem_labels.items():
                problem_label.set_text(_scan_problem_text(current_project, key))
            for stage, bar in phase_bars.items():
                value = _phase_percent(stage, current_statuses, current_progress)
                bar.set_value(value / 100.0)
                phase_labels[stage].set_text(_nobreak_parts(_phase_text(stage, current_statuses, current_progress)))
            for stage, label in status_labels.items():
                if stage in current_statuses:
                    value = str(current_statuses[stage])
                    kind = None
                    if stage == "control_points":
                        text, kind = _control_points_display(current_project, value, current_progress)
                    else:
                        text = _status_text(value)
                    _set_step_text(label, current_project, stage, value, text)
                    if stage in step_elements:
                        step_elements[stage].classes(
                            replace=_step_class(_WORKFLOW_INDEX[stage], stage, value, current_project, kind)
                        )
            current_dxf_step = _dxf_step_display(
                current_project,
                state.active_project_directory,
                _pipeline_processing_active(current_project, state.active_project_directory),
            )
            current_dxf_reason = _dxf_unavailable_reason(current_project)
            if dxf_status_label is not None:
                if current_dxf_step["status"] == "ready" and current_dxf_reason is not None:
                    dxf_status_label.set_text(current_dxf_reason.replace("_", " "))
                else:
                    dxf_status_label.set_text(_dxf_status_display(current_dxf_step))
            if dxf_step_element is not None:
                dxf_step_element.classes(
                    replace=_step_class(_WORKFLOW_INDEX["dxf"], "dxf", current_dxf_step["status"], current_project)
                )
            if dxf_bar is not None:
                dxf_bar.set_value(current_dxf_step["percent"] / 100.0)
            if dxf_bar_row is not None:
                dxf_bar_row.set_visibility(current_dxf_step["status"] in {"running", "completed"})
            project_share_became_available = (
                current_dxf_step["status"] == "completed" and previous_dxf_status != "completed"
            ) or (
                current_statuses.get("classification") == "completed"
                and previous_classification_status != "completed"
            )
            if project_share_became_available and project_share_slot is not None:
                render_project_share(current_project)
            previous_dxf_status = current_dxf_step["status"]
            previous_classification_status = current_statuses.get("classification")

        ui.timer(1.0, refresh_workflow)


def _phase_percent(stage: str, statuses: dict, progress: dict) -> float:
    """Convert global pipeline progress into an independent phase percentage."""
    if statuses.get(stage) == "completed":
        return 100.0
    estimator_stages = _phase_items(stage, progress)
    if estimator_stages:
        # A step that has not started (only pending/skipped stages) stays at 0 %: skipped stages
        # only count as complete once the step runs, so a queued step never shows progress.
        started = any(
            item.get("status") in {"running", "done"}
            or (item.get("status") != "skipped" and float(item.get("percent") or 0.0) > 0.0)
            for item in estimator_stages
        )
        has_pending = any(item.get("status") not in {"done", "skipped"} for item in estimator_stages)
        if not started and has_pending:
            return 0.0
        weights = [max(float(item.get("expected_seconds") or 0.0), 1.0) for item in estimator_stages]
        values = [100.0 if item.get("status") in {"done", "skipped"} else float(item.get("percent") or 0.0) for item in estimator_stages]
        return sum(value * weight for value, weight in zip(values, weights)) / sum(weights)
    if stage not in _PHASE_RANGES:
        return 0.0
    start, end = _PHASE_RANGES[stage]
    if statuses.get(stage) == "completed" or float(progress.get("percent", 0)) >= end:
        return 100.0
    if statuses.get(stage) in {"not_started", "queued"} and float(progress.get("percent", 0)) <= start:
        return 0.0
    global_percent = max(start, min(end, float(progress.get("percent", 0))))
    return (global_percent - start) / (end - start) * 100.0


def _render_recent_projects() -> None:
    from samcloud.app.pages.projects import format_created

    projects = state.projects.discover_projects()
    with ui.element("section").classes("sam-surface sam-recent"):
        with ui.row().classes("sam-recent-head items-center justify-between w-full"):
            ui.label(t("home.recent.title")).classes("sam-section-title")
            ui.button(t("home.recent.view_all"), icon="arrow_forward", on_click=lambda: ui.navigate.to("/projects")).props("flat no-caps").classes("text-cyan-4")
        if not projects:
            ui.label(t("home.recent.empty")).classes("sam-empty-row")
            return
        for project_directory in projects[:5]:
            project = state.projects.load(project_directory)
            with ui.row().classes("sam-project-row w-full items-center no-wrap"):
                ui.icon("folder").classes("text-cyan-4 q-mr-md")
                with ui.column().classes("sam-project-text gap-0 flex-1").style("min-width: 0"):
                    ui.label(project["project"]["name"]).classes("sam-project-name")
                    ui.label(str(project_directory)).classes("sam-project-path")
                created_text = format_created(project, project_directory, current_language())
                if created_text:
                    ui.label(created_text).classes("sam-project-date text-xs text-slate-500 whitespace-nowrap")
                ui.button(t("common.open"), on_click=lambda path=project_directory: _open_project(path)).props("flat no-caps").classes("text-cyan-4")


def _open_project(project_directory: Path) -> None:
    state.open_project(project_directory)
    ui.navigate.to("/")


def _start_processing() -> None:
    if state.active_project_directory is None:
        return
    try:
        state.processing.start_pipeline(state.active_project_directory)
        scan = is_scan(state.projects.load(state.active_project_directory))
        ui.notify(t("home.notify.scan_started" if scan else "home.notify.processing_started"))
        ui.navigate.to("/")
    except (OSError, ValueError) as error:
        ui.notify(str(error), type="negative")


def _continue_after_cloud(without_splat: bool = False) -> None:
    if state.active_project_directory is None:
        return
    try:
        state.processing.continue_after_cloud(state.active_project_directory, without_splat=without_splat)
        ui.notify(t("home.notify.continue_started"))
        ui.navigate.to("/")
    except (OSError, ValueError) as error:
        ui.notify(str(error), type="negative")


def _continue_after_control_points() -> None:
    if state.active_project_directory is None:
        return
    try:
        state.processing.continue_after_control_points(state.active_project_directory)
        ui.notify(t("home.notify.control_points_started"))
        ui.navigate.to("/")
    except (OSError, ValueError) as error:
        ui.notify(str(error), type="negative")


def _cache_available() -> bool:
    from samcloud.engine.processing_cache import load_manifest

    return state.active_project_directory is not None and load_manifest(state.active_project_directory) is not None


def _reclassification_available() -> bool:
    return state.active_project_directory is not None and reclassification_available(state.active_project_directory)


def _reclassify() -> None:
    if state.active_project_directory is None:
        return
    try:
        state.processing.reclassify(state.active_project_directory)
        ui.notify(t("home.notify.reclassify_started"))
        ui.navigate.to("/")
    except (OSError, ValueError) as error:
        ui.notify(str(error), type="negative")


def _refine_from_cache() -> None:
    if state.active_project_directory is None:
        return
    try:
        state.processing.refine_from_cache(state.active_project_directory)
        ui.notify(t("home.notify.refine_started"))
        ui.navigate.to("/")
    except (OSError, ValueError) as error:
        ui.notify(str(error), type="negative")


def _export_las() -> None:
    if state.active_project_directory is None:
        return
    try:
        state.processing.export_las(state.active_project_directory, open_on_finish=is_local_client())
        scan = is_scan(state.projects.load(state.active_project_directory))
        ui.notify(t("home.notify.full_export_started" if scan else "home.notify.las_export_started"))
        ui.navigate.to("/")
    except (OSError, ValueError) as error:
        ui.notify(str(error), type="negative")
