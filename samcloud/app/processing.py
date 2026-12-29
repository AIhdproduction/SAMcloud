# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Background processing jobs started from the NiceGUI application."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any

from samcloud.acquisition.recordings import is_combined, recording_argument
from samcloud.acquisition.scan import is_scan, pye57_missing
from samcloud.acquisition.video import effective_image_directory
from samcloud.app import splat_jobs
from samcloud.app.explorer import exported_las_path, show_in_explorer
from samcloud.app.continue_run import ADJUSTMENT, CLASSIFICATION, next_step
from samcloud.app.control_point_text import control_point_error_text
from samcloud.app.i18n import catalogue, t
from samcloud.app.workflow_results import job_alive, shown_workflow, steps_of_finished_cloud, stopped_after_cloud
from samcloud.classification.custom import project_classes_path
from samcloud.colmap.depth_prior import project_depth_model
from samcloud.core.configuration import load_global_config
from samcloud.core.project_manager import apriltags_enabled
from samcloud.core.storage import ensure_text_model, storage_settings
from samcloud.engine.auto_dxf import auto_dxf_enabled
from samcloud.core.outdated import is_outdated
from samcloud.core.processes import record_run, supersede_finished_cloud
from samcloud.pointcloud.georeference import ensure_project_georeference
from samcloud.scan.status import read_json
from samcloud.scan_cad.project import is_combined as has_inside_and_outside

if TYPE_CHECKING:
    from samcloud.app.state import ApplicationState


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WINDOWS_NO_CONSOLE = 0x08000000
CONTROL_POINTS_FAILED = "The control points did not pass the check."
MATCHING_FAILED = "Camera alignment failed during image matching. See reports/pipeline.log."


def _project_control_points_mode(project: dict[str, Any]) -> str:
    """Return the configured mode, defaulting legacy project files to coordinate-aware auto."""
    mode = project.get("workflow", {}).get("control_points_mode", "auto")
    if mode not in {"none", "after_alignment", "automatic", "auto"}:
        raise ValueError("invalid control-point mode")
    return mode


def _enough_control_points(project_directory: Path) -> bool:
    """Whether an automatic run uses the coordinate file: with fewer than three points it goes on without it."""
    from samcloud.engine.pipeline import _resolve_control_points_mode

    return _resolve_control_points_mode("auto", project_directory / "control_points") == "automatic"


def _require_no_job(project_directory: Path) -> None:
    """Called before every job that changes the cloud or its cameras: nothing else may read or write them meanwhile."""
    splat_jobs.require_no_run(project_directory)
    if job_alive(project_directory):
        raise ValueError(t("processing.error.export_job_running"))


def optimize_control_points(project_directory: Path, project: dict[str, Any]) -> bool:
    """Re-run the automatic GCP adjustment from the preserved pristine model only."""
    from samcloud.engine.pipeline import _rerun_control_points

    project_directory = project_directory.resolve()
    products = project_directory / "products"
    sparse = products / "sparse"
    pristine_model = sparse / "pre_gcp"
    pristine_text = sparse / "pre_gcp_txt"
    if not pristine_model.is_dir():
        raise ValueError("The pristine sparse model required for control-point optimization is unavailable")
    ensure_text_model(pristine_model, pristine_text)
    control_settings = dict(load_global_config("defaults.yml").get("control_points", {}))
    # Only values the user edits in the UI override the global defaults; the rest of the project
    # snapshot may be outdated and must not shadow newer detection/gate defaults.
    project_control = project.get("settings", {}).get("control_points", {})
    for key in ("crs", "min_points", "min_observations_per_point"):
        if key in project_control:
            control_settings[key] = project_control[key]
    configured_images = effective_image_directory(project_directory, project)
    cubemap_directory = project_directory / "inputs" / "cubemap"
    capture_type = project.get("acquisition", {}).get("capture_type") or project.get("acquisition", {}).get("type")
    if capture_type == "panorama_360" and cubemap_directory.is_dir():
        image_directory = cubemap_directory
    else:
        image_directory = configured_images if configured_images else project_directory / "inputs" / "images"
    if not image_directory.is_dir():
        raise ValueError("The original project image directory is unavailable")
    result = _rerun_control_points(
        pristine_model,
        pristine_text,
        image_directory,
        project_directory / "control_points",
        str(control_settings.get("crs", "EPSG:2056+5728")),
        products / "gps_ref.txt",
        control_settings,
        project_directory / "reports" / "control_points_report.json",
        rtk=bool(project.get("acquisition", {}).get("georeferencing", {}).get("rtk_enabled", False)),
    )
    return result is not None


class ProcessingManager:
    """Start the engine without blocking the NiceGUI event loop."""

    def __init__(self, app_state: ApplicationState) -> None:
        self._state = app_state
        self._jobs: dict[Path, subprocess.Popen[str]] = {}
        self._stopping: set[Path] = set()
        self._lock = Lock()
        self._stop_lock = Lock()

    def is_running(self, project_directory: Path) -> bool:
        """Return whether a pipeline or export job is still running."""
        project_directory = project_directory.resolve()
        with self._lock:
            process = self._jobs.get(project_directory)
            return (process is not None and process.poll() is None) or project_directory in self._stopping

    def any_running(self) -> bool:
        """Whether a pipeline, export or control-point job of any project is still running."""
        with self._lock:
            return bool(self._stopping) or any(process.poll() is None for process in self._jobs.values())

    def optimize_control_points(self, project_directory: Path) -> None:
        """Start only the reviewed GCP adjustment, never a new dense pipeline."""
        project_directory = project_directory.resolve()
        if self.is_running(project_directory):
            raise ValueError(t("processing.error.job_running"))
        _require_no_job(project_directory)
        project = self._state.projects.load(project_directory)
        if not (project_directory / "control_points" / "detections.json").is_file():
            raise ValueError(t("processing.error.detections_missing"))
        project.setdefault("workflow", {})["control_points"] = "running"
        project.setdefault("processing", {}).pop("continue_at", None)  # the cameras move: the cloud has to follow
        project["processing"].update({
            "last_error": "",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "progress": {"percent": 56, "stage": "Optimizing control points", "detail": ""},
        })
        self._state.projects.save(project_directory, project)
        command = [sys.executable, "-m", "samcloud.app.processing", "--project", str(project_directory)]
        try:
            process = self._launch(command, project_directory / "reports" / "control_points.log")
        except OSError as error:
            project["workflow"]["control_points"] = "waiting"
            project["processing"]["last_error"] = str(error)
            self._state.projects.save(project_directory, project)
            raise
        self._track(project_directory, "control_points", process)

    def _track(self, directory: Path, mode: str, process: subprocess.Popen, *, open_on_finish: bool = False) -> None:
        """Keep the launcher visible even before the engine writes its own lock, and across app restarts."""
        phase = {"control_points": "control_points", "resume": "dense_cloud", "reclassify": "classification",
                 "refine": "refinement", "export": "splat", "continue": "splat"}.get(mode, "acquisition")
        if getattr(process, "pid", None):
            record_run(directory / "products", phase, process.pid)
        with self._lock:
            self._jobs[directory] = process
        if mode == "export":
            Thread(target=self._watch_export, args=(directory, process, open_on_finish), daemon=True).start()
        else:
            Thread(target=self._watch_pipeline, args=(directory, mode, process), daemon=True).start()

    def current_process(self, directory: Path) -> subprocess.Popen | None:
        with self._lock:
            process = self._jobs.get(directory)
            return process if process is not None and process.poll() is None else None

    def stop(self, directory: Path, expected: tuple) -> bool:
        """Claim the run before terminating it so its watcher cannot publish a failure."""
        from samcloud.app.stop_run import stop_run

        directory = directory.resolve()
        with self._lock:
            if directory in self._stopping:
                return False
            self._stopping.add(directory)
        try:
            with self._stop_lock:
                return stop_run(self, self._state.projects, directory, expected)
        finally:
            with self._lock:
                self._stopping.discard(directory)

    def forget_stopped(self, directory: Path, pids: set[int]) -> None:
        with self._lock:
            if getattr(self._jobs.get(directory), "pid", None) in pids:
                self._jobs.pop(directory)

    def _owns_result(self, directory: Path, process: subprocess.Popen) -> bool:
        with self._stop_lock, self._lock:
            return self._jobs.get(directory) is process

    def start_pipeline(self, project_directory: Path) -> None:
        """Run alignment, dense reconstruction, and SAM3, leaving LAS manual."""
        project_directory = project_directory.resolve()
        if self.is_running(project_directory):
            raise ValueError(t("processing.error.already_running"))
        _require_no_job(project_directory)
        splat_jobs.require_idle()

        project = self._state.projects.load(project_directory)
        workflow = project.setdefault("workflow", {})
        try:
            mode = _project_control_points_mode(project)
        except ValueError:
            raise ValueError(t("processing.error.invalid_control_point_mode"))

        scan = is_scan(project)
        if scan:
            if pye57_missing():
                raise ValueError(t("projects.scan.error.pye57_missing"))
            mode = "scan"
        project.setdefault("processing", {})["previous_workflow"] = shown_workflow(project, project_directory)
        workflow["alignment"] = "skipped" if scan else "running"
        workflow["control_points"] = "not_started" if mode in {"after_alignment", "automatic", "auto"} else "skipped"
        workflow["dense_cloud"] = "skipped" if scan else "queued"
        workflow["classification"] = "running" if scan else "queued"
        workflow["refinement"] = "queued"
        workflow["export"] = "not_started"
        project.setdefault("acquisition", {})["locked"] = True
        project["processing"].pop("continue_at", None)
        project["processing"].update({
            "last_error": "",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": "",
            "progress": {"percent": 0, "stage": "Preparing images", "detail": ""},
        })
        self._state.projects.save(project_directory, project)

        supersede_finished_cloud(project_directory / "products")
        command = self._pipeline_command(project_directory, project, mode)
        log_path = project_directory / "reports" / "pipeline.log"
        try:
            process = self._launch(command, log_path)
        except OSError as error:
            workflow["classification" if scan else "alignment"] = "failed"
            project.setdefault("processing", {})["last_error"] = str(error)
            self._state.projects.save(project_directory, project)
            raise
        self._track(project_directory, mode, process)

    def export_las(self, project_directory: Path, *, open_on_finish: bool = False) -> None:
        """Export the classified PLY to LAS as a separate manual action."""
        project_directory = project_directory.resolve()
        if self.is_running(project_directory):
            raise ValueError(t("processing.error.job_still_running"))
        splat_jobs.require_no_run(project_directory)

        project = self._state.projects.load(project_directory)
        classified = project_directory / "products" / "classified" / "classified.ply"
        if not classified.exists():
            raise ValueError(t("processing.error.classified_missing"))
        if is_outdated(project_directory / "products", "classified"):  # its coordinates are those of the old alignment
            raise ValueError(t("processing.error.classified_outdated"))
        if is_scan(project):  # classified.las comes from the run itself; this adds every point of the source files
            from samcloud.scan.status import full_cloud

            if pye57_missing():
                raise ValueError(t("projects.scan.error.pye57_missing"))
            folder, _state = full_cloud(project_directory)
            if folder is None:
                raise ValueError(t("processing.error.classified_missing"))
            self._start_export(
                project_directory,
                project,
                [
                    sys.executable, "-m", "samcloud.scan.classify", "--project", str(project_directory),
                    "--tiling", folder.parent.name, "--full-only",
                ],
                open_on_finish=open_on_finish,
            )
            return

        settings = project.get("settings", {})
        classification = settings.get("classification", {})
        instance_settings = classification.get("instances", {})
        coordinates = settings.get("coordinate_systems", {})
        class_set = classification.get("class_set", "outdoor")
        engine = classification.get("engine", "sam3")
        output = classified.with_suffix(".las")
        georeference = self._ensure_georeference(project_directory)
        combined = project_directory / "products" / "scan_cad" / "classes.json"
        classes = combined if has_inside_and_outside(project_directory) and combined.is_file() else project_classes_path(project_directory)
        command = [
            sys.executable,
            "-m",
            "samcloud.engine.export_las",
            "--input",
            str(classified),
            "--output",
            str(output),
            "--progress-file",
            str(project_directory / "reports" / "export_progress.json"),
            "--classes-json",
            str(classes),
            "--class-set",
            class_set,
            "--engine",
            engine,
            "--source-crs",
            coordinates.get("working_crs", "LOCAL"),
            "--target-crs",
            coordinates.get("export_crs", "LOCAL"),
        ]
        if georeference is not None:
            command.extend(["--georeference", str(georeference)])
        # outdoor/drone projects with a processing boundary: the LAS product is clipped to it (classified.ply stays raw)
        from samcloud.drone.perimeter import BOUNDARY_GEOJSON, clip_polygon_lv95, clip_polygon_local

        if clip_polygon_lv95(project_directory) is not None or clip_polygon_local(project_directory) is not None:
            command.extend(["--clip-geojson", str(project_directory / BOUNDARY_GEOJSON)])
        self._start_export(project_directory, project, command, open_on_finish=open_on_finish)

    def _start_export(
        self,
        project_directory: Path,
        project: dict,
        command: list[str],
        *,
        open_on_finish: bool = False,
    ) -> None:
        project.setdefault("workflow", {})["export"] = "running"
        project.setdefault("processing", {}).update({
            "last_error": "",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": "",
            "progress": {"percent": 98 if is_scan(project) else 0, "stage": "Exporting LAS", "detail": ""},
        })
        self._state.projects.save(project_directory, project)
        try:
            process = self._launch(command, project_directory / "reports" / "export.log")
        except OSError as error:
            project.setdefault("workflow", {})["export"] = "failed"
            project.setdefault("processing", {})["last_error"] = str(error)
            self._state.projects.save(project_directory, project)
            raise
        self._track(project_directory, "export", process, open_on_finish=open_on_finish)

    def refine_from_cache(self, project_directory: Path) -> None:
        """Re-run only workflow step 6 from the project's processing cache."""
        from samcloud.engine.processing_cache import load_manifest

        project_directory = project_directory.resolve()
        if self.is_running(project_directory):
            raise ValueError(t("processing.error.already_running"))
        _require_no_job(project_directory)
        splat_jobs.require_idle()
        if load_manifest(project_directory) is None:
            raise ValueError(t("processing.error.no_cache"))
        project = self._state.projects.load(project_directory)
        workflow = project.setdefault("workflow", {})
        workflow["refinement"] = "running"
        project.setdefault("processing", {}).update({
            "last_error": "", "started_at": datetime.now(timezone.utc).isoformat(), "completed_at": "",
            "progress": {"percent": 93, "stage": "Improving and filtering", "detail": ""},
        })
        self._state.projects.save(project_directory, project)
        supersede_finished_cloud(project_directory / "products")
        command = [*self._pipeline_command(project_directory, project, "none"), "--refine-from-cache"]
        try:
            process = self._launch(command, project_directory / "reports" / "pipeline.log")
        except OSError as error:
            workflow["refinement"] = "failed"
            project["processing"]["last_error"] = str(error)
            self._state.projects.save(project_directory, project)
            raise
        self._track(project_directory, "refine", process)

    def continue_after_cloud(self, project_directory: Path, *, without_splat: bool = False) -> None:
        """Continue a run that stopped after its cloud was finished: splat, then the exports. Nothing is classified again."""
        from samcloud.splat.settings import write_splat_settings

        project_directory = project_directory.resolve()
        if self.is_running(project_directory):
            raise ValueError(t("processing.error.already_running"))
        _require_no_job(project_directory)
        splat_jobs.require_idle()
        if not stopped_after_cloud(project_directory):
            raise ValueError(t("processing.error.nothing_to_continue"))
        if without_splat:
            write_splat_settings(project_directory, enabled=False)
        project = self._state.projects.load(project_directory)
        workflow = project["workflow"] = {**steps_of_finished_cloud(project.get("workflow") or {}, project_directory), "refinement": "running"}
        project.setdefault("processing", {}).update({
            "last_error": "", "started_at": datetime.now(timezone.utc).isoformat(), "completed_at": "",
            "progress": {"percent": 98, "stage": "Improving and filtering", "detail": ""},
        })
        self._state.projects.save(project_directory, project)
        command = [*self._pipeline_command(project_directory, project, "none"), "--resume-classification"]
        try:
            process = self._launch(command, project_directory / "reports" / "pipeline.log", append=True)
        except OSError as error:
            workflow["refinement"] = "failed"
            project["processing"]["last_error"] = str(error)
            self._state.projects.save(project_directory, project)
            raise
        supersede_finished_cloud(project_directory / "products", False)
        self._track(project_directory, "continue", process)

    def settings_changed_since_cloud(self, project_directory: Path, note: dict[str, Any]) -> bool:
        """Whether the project asks for another classified cloud than the one of the stopped run."""
        from samcloud.engine.pipeline import changed_cloud_options

        project = self._state.projects.load(project_directory)
        return bool(changed_cloud_options(self._pipeline_command(project_directory, project, "none")[3:], note))

    def reclassify(self, project_directory: Path) -> None:
        """Re-run only the classification (and step 6) on the finished dense cloud with the current settings."""
        project_directory = project_directory.resolve()
        if self.is_running(project_directory):
            raise ValueError(t("processing.error.already_running"))
        _require_no_job(project_directory)
        splat_jobs.require_idle()
        if not reclassification_available(project_directory):
            raise ValueError(t("processing.error.dense_not_kept"))
        project = self._state.projects.load(project_directory)
        if is_scan(project):  # the run repeats what depends on the changed classes and settings
            self.start_pipeline(project_directory)
            return
        workflow = project.setdefault("workflow", {})
        workflow["classification"] = "running"
        project.setdefault("processing", {}).update({
            "last_error": "", "started_at": datetime.now(timezone.utc).isoformat(), "completed_at": "",
            "progress": {"percent": 87, "stage": "Reclassifying", "detail": ""},
        })
        self._state.projects.save(project_directory, project)
        supersede_finished_cloud(project_directory / "products")
        command = [*self._pipeline_command(project_directory, project, "none"), "--reclassify"]
        try:
            process = self._launch(command, project_directory / "reports" / "pipeline.log")
        except OSError as error:
            workflow["classification"] = "failed"
            project["processing"]["last_error"] = str(error)
            self._state.projects.save(project_directory, project)
            raise
        self._track(project_directory, "reclassify", process)

    def continue_after_control_points(self, project_directory: Path) -> None:
        """Go on after the alignment: at the control points once enough are marked, or where the user stopped the run."""
        project_directory = project_directory.resolve()
        if self.is_running(project_directory):
            raise ValueError(t("processing.error.already_running"))
        _require_no_job(project_directory)
        splat_jobs.require_idle()
        project = self._state.projects.load(project_directory)
        step = next_step(project, project_directory)
        if step is None:
            raise ValueError(t("processing.error.control_points_not_waiting"))
        searches = step == ADJUSTMENT and not self._require_usable_control_points(project_directory, project)
        workflow = project.setdefault("workflow", {})
        percent, stage = {ADJUSTMENT: (57, "Applying control points"), CLASSIFICATION: (87, "Reclassifying")}.get(step, (62, "Building dense cloud"))
        workflow.update({"control_points": "running" if step == ADJUSTMENT else "completed",
                         "dense_cloud": "completed" if step == CLASSIFICATION else "running",
                         "classification": "running" if step == CLASSIFICATION else "queued", "refinement": "queued"})
        project.setdefault("processing", {}).pop("continue_at", None)
        project["processing"].update({"search_repeated": searches, "last_error": "", "started_at": datetime.now(timezone.utc).isoformat(), "completed_at": "", "progress": {"percent": percent, "stage": stage, "detail": ""}})
        self._state.projects.save(project_directory, project)
        supersede_finished_cloud(project_directory / "products")
        command = self._pipeline_command(project_directory, project, "none", resume_after_control_points=step == ADJUSTMENT)
        if step != ADJUSTMENT:
            command.append("--resume-classification" if step == CLASSIFICATION else "--resume-dense-stereo")
        try:
            process = self._launch(command, project_directory / "reports" / "pipeline.log", append=step != ADJUSTMENT)
        except OSError as error:
            workflow["control_points" if step == ADJUSTMENT else step] = "failed"
            project["processing"]["last_error"] = str(error)
            self._state.projects.save(project_directory, project)
            raise
        self._track(project_directory, "resume", process)

    @staticmethod
    def _require_usable_control_points(project_directory: Path, project: dict[str, Any]) -> bool:
        """Raise when points are missing; False when the run has to look for them itself first."""
        from samcloud.app.gcp_review import marks_ready, marks_text, refresh_marks, search_open
        from samcloud.control_points.repository import load_detections, load_observations, read_control_points

        refresh_marks(project_directory)
        if search_open(project_directory):
            return False
        if (missing := marks_text(project_directory)) and not marks_ready(project_directory):
            raise ValueError(missing)
        settings = project.get("settings", {}).get("control_points", {})
        minimum_points = int(settings.get("min_points", 3))
        minimum_observations = int(settings.get("min_observations_per_point", 2))
        control_points = project_directory / "control_points"
        try:
            points = read_control_points(control_points / "control_points.csv")
        except ValueError as error:
            raise ValueError(control_point_error_text(error)) from error
        detections = load_detections(control_points / "detections.json")
        observations = load_observations(control_points / "observations.json")
        usable = sum(
            len([item for item in detections.get(str(name), {}).get("observations", []) if item.get("enabled", True)]) >= minimum_observations
            if str(name) in detections else len(observations.get(str(name), [])) >= minimum_observations
            for name in points["name"]
        )
        if usable < minimum_points:
            raise ValueError(t("processing.error.control_points_insufficient", points=minimum_points, observations=minimum_observations))
        return True

    @staticmethod
    def _ensure_georeference(project_directory: Path) -> Path | None:
        """Create a reusable GPS georeference for projects processed before this feature."""
        return ensure_project_georeference(project_directory)

    def _pipeline_command(self, project_directory: Path, project: dict, mode: str, *, resume_after_control_points: bool = False) -> list[str]:
        if is_scan(project):
            return [sys.executable, "-m", "samcloud.scan.run", "--project", str(project_directory),
                    "--progress-file", str(project_directory / "reports" / "progress.json")]
        settings = project.get("settings", {})
        workflow_settings = settings.get("workflow", {})
        acquisition = project.get("acquisition", {})
        sources = acquisition.get("sources", {})
        capture_type = acquisition.get("type", "drone_gps")
        products = project_directory / "products"
        classified_output = products / "classified" / "classified.ply"
        classification = settings.get("classification", {})
        instance_settings = classification.get("instances", {})
        command = [
            sys.executable,
            "-m",
            "samcloud.engine.pipeline",
            "--capture-type",
            capture_type,
            "--outdir",
            str(products),
            "--gpu",
            "1" if workflow_settings.get("use_gpu", True) else "0",
            "--classes-json",
            str(project_classes_path(project_directory)),
            "--class-set",
            classification.get("scene") or classification.get("class_set", "outdoor"),
            "--min-votes",
            str(classification.get("min_votes", 1)),
            "--sam-tile-size",
            str(classification.get("tile_size", 1008)),
            "--sam-tile-min-overlap",
            str(classification.get("tile_min_overlap", 0.2)),
            "--classification-mode",
            classification.get("mode", "segearth_ov3"),
            "--classification-engine",
            classification_engine(classification),
            "--background-threshold",
            str(classification.get("background_threshold", 0.4)),
            "--query-threshold",
            str(classification.get("query_threshold", 0.4)),
            "--instances-enabled",
            "1" if instance_settings.get("enabled", True) else "0",
            "--instance-query-threshold",
            str(instance_settings.get("query_threshold", 0.5)),
            "--instance-mask-threshold",
            str(instance_settings.get("mask_threshold", 0.5)),
            "--instance-min-mask-pixels",
            str(instance_settings.get("min_mask_pixels", 12)),
            "--instance-merge-overlap",
            str(instance_settings.get("merge_overlap", 0.5)),
            "--instance-min-shared-points",
            str(instance_settings.get("min_shared_points", 10)),
            "--instance-min-views",
            str(instance_settings.get("min_views", 2)),
            "--instance-min-points",
            str(instance_settings.get("min_points", 100)),
            "--instance-split-radius-m",
            str(instance_settings.get("split_radius_m", 0.05)),
            "--instance-debug-ply",
            "1" if instance_settings.get("debug_ply", False) else "0",
            "--geometry-refinement",
            "1" if classification.get("geometry_refinement", True) else "0",
            "--depth-fill",
            "1" if settings.get("refinement", {}).get("depth_fill", True) else "0",
            "--surface-fusion",
            "1" if settings.get("refinement", {}).get("surface_fusion", True) else "0",
            "--keep-processing-cache",
            "1" if storage_settings(settings).get("keep_processing_cache") else "0",
            "--control-points-mode",
            mode,
            "--skip-export",
            "--classified-output",
            str(classified_output),
            "--source-crs",
            settings.get("coordinate_systems", {}).get("working_crs", "LOCAL"),
            "--export-crs",
            settings.get("coordinate_systems", {}).get("export_crs", "LOCAL"),
            "--progress-file",
            str(project_directory / "reports" / "progress.json"),
            "--auto-dxf",
            "1" if auto_dxf_requested(settings) else "0",
        ]
        if workflow_settings.get("feature_engine"):
            command.extend(["--feature-engine", workflow_settings["feature_engine"]])
        refinement = settings.get("refinement", {})
        model = project_depth_model(refinement.get("depth_model"))
        if model != "auto":
            command.extend(["--depth-model", model])
        if refinement.get("depth_usage"):
            command.extend(["--depth-usage", refinement["depth_usage"]])
        threshold_sweep = classification.get("threshold_sweep", [])
        if threshold_sweep:
            threshold_sweep_value = (
                threshold_sweep
                if isinstance(threshold_sweep, str)
                else ",".join(str(value) for value in threshold_sweep)
            )
            command.extend(["--threshold-sweep", threshold_sweep_value])
        # Optional; only passed when they differ from the pipeline defaults (rasters kept, normal check off).
        if not classification.get("keep_label_rasters", True):
            command.extend(["--keep-label-rasters", "0"])
        if classification.get("depth_check_normals", False):
            command.extend(["--depth-check-normals", "1", "--depth-check-normal-tol",
                            str(float(classification.get("depth_check_normal_tol", 25.0)))])
        combined = is_combined(project)
        if combined:
            for recording in acquisition["recordings"]:
                command.extend(["--recording", recording_argument(recording)])
        if capture_type == "panorama_360":
            if sources.get("panorama_image_directory"):
                command.extend(["--panorama-images", sources["panorama_image_directory"]])
            if sources.get("panorama_video_path"):
                command.extend(["--panorama-video", sources["panorama_video_path"]])
            command.extend(["--panorama-workdir", str(project_directory / "inputs")])
            command.extend([
                "--frame-interval",
                str(acquisition.get("panorama", {}).get("frame_interval_seconds", 1.0)),
                "--cubemap-face-size",
                str(acquisition.get("panorama", {}).get("cubemap_face_size", 0) or 0),
            ])
        else:
            video_source = sources.get("video_path")
            if video_source:
                image_directory = str(effective_image_directory(project_directory, project))
            else:
                image_directory = sources.get("image_directory") or project.get("paths", {}).get("image_directory", "")
            if combined:
                image_directory = str(effective_image_directory(project_directory, project))
            command.extend(["--images", image_directory])
            if combined:
                command.extend([
                    "--panorama-workdir", str(project_directory / "inputs"),
                    "--frame-interval", str(acquisition.get("video", {}).get("frame_interval_seconds", 1.0)),
                ])
            if video_source:
                command.extend([
                    "--video", video_source,
                    "--frame-interval",
                    str(acquisition.get("video", {}).get("frame_interval_seconds", 1.0)),
                ])
            if not video_source and acquisition.get("georeferencing", {}).get("rtk_enabled", False):
                command.append("--rtk")
        if apriltags_enabled(project):
            command.append("--apriltags")
        control_points = settings.get("control_points", {})
        command.extend(["--control-points-crs", str(control_points.get("crs", "EPSG:2056+5728"))])
        if resume_after_control_points:
            command.extend(["--resume-after-control-points", "--control-points-dir", str(project_directory / "control_points")])
        return command

    @staticmethod
    def _launch(command: list[str], log_path: Path, *, append: bool = False) -> subprocess.Popen[str]:
        """``append``: the run continues the one whose log lies there."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a" if append else "w", encoding="utf-8")
        try:
            return subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=_WINDOWS_NO_CONSOLE if sys.platform == "win32" else 0,
            )
        except Exception:
            log_file.close()
            raise

    def _watch_pipeline(self, project_directory: Path, mode: str, process: subprocess.Popen[str]) -> None:
        launched_at = time.time()
        return_code = process.wait()
        if not self._owns_result(project_directory, process):
            return
        try:  # per-run copy of pipeline.log for the processing protocol (never overwrites, never raises)
            from samcloud.report.run_metrics_writer import archive_pipeline_log

            archive_pipeline_log(project_directory, not_before=launched_at - 5)
        except Exception:  # noqa: BLE001
            pass
        project = self._state.projects.load(project_directory)
        workflow = project.setdefault("workflow", {})
        searched = project.setdefault("processing", {}).pop("search_repeated", False)
        if mode == "control_points":
            workflow["control_points"] = "waiting"
            stage = "Control-point optimization failed" if return_code else "Control points optimized"
            detail = ""
            if return_code:
                try:
                    detail = (project_directory / "reports" / "control_points.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1]
                except (OSError, IndexError):
                    detail = stage
            project["processing"].update(completed_at=datetime.now(timezone.utc).isoformat(), last_error=detail,
                                         progress={"percent": 57, "stage": stage, "detail": detail})
        elif return_code == 0 and mode in {"refine", "continue"}:
            workflow["refinement"] = "completed"
            project.setdefault("processing", {}).update({
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "progress": {"percent": 100, "stage": "Complete", "detail": ""},
            })
        elif return_code == 0 and mode == "reclassify":
            workflow["classification"] = "completed"
            workflow["refinement"] = "completed"
            project.setdefault("processing", {}).update({
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "progress": {"percent": 100, "stage": "Complete", "detail": ""},
            })
        elif return_code == 0 and mode == "scan":
            workflow.update(classification="completed", refinement="completed", export="completed")
            project.setdefault("processing", {}).update({
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "progress": {"percent": 100, "stage": "Complete", "detail": ""},
            })
        elif return_code == 0:
            workflow["alignment"] = "completed"
            if mode == "after_alignment":
                workflow["control_points"] = "waiting"
            elif mode == "automatic" or (
                    mode == "auto" and _enough_control_points(project_directory)):
                report_path = project_directory / "reports" / "control_points_report.json"
                try:
                    passed = bool(json.loads(report_path.read_text(encoding="utf-8")).get("gate", {}).get("passed"))
                except (OSError, ValueError, json.JSONDecodeError):
                    passed = True
                if passed:
                    workflow["control_points"] = "completed"
                    workflow["dense_cloud"] = "completed"
                    workflow["classification"] = "completed"
                    workflow["refinement"] = "completed"
                else:
                    workflow["control_points"] = "waiting"
            elif mode == "resume":
                workflow["control_points"] = "completed"
                workflow["dense_cloud"] = "completed"
                workflow["classification"] = "completed"
                workflow["refinement"] = "completed"
            else:
                workflow["control_points"] = "skipped"
                workflow["dense_cloud"] = "completed"
                workflow["classification"] = "completed"
                workflow["refinement"] = "completed"
            project.setdefault("processing", {}).update({
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "progress": {"percent": 100, "stage": "Complete", "detail": ""},
            })
        elif mode == "resume" and self._control_points_failed(project_directory, launched_at):
            workflow["control_points"] = "waiting"  # the marked points are kept and can be corrected
            project.setdefault("processing", {}).update({
                "completed_at": datetime.now(timezone.utc).isoformat(),
                # after an interrupted search was repeated the question to the user is no error
                "last_error": "" if searched else CONTROL_POINTS_FAILED,
                "progress": {"percent": 57, "stage": "Waiting for control points", "detail": ""},
            })
        else:
            current = ("refinement" if mode in {"refine", "continue"} else "classification" if mode in ("reclassify", "scan")
                       else "alignment" if workflow.get("dense_cloud") == "queued" else "dense_cloud")
            workflow[current] = "failed"
            error = f"Pipeline ended with exit code {return_code}. See reports/pipeline.log."
            if current == "alignment":
                progress = read_json(project_directory / "reports" / "progress.json")
                updated = progress.get("updated_at")
                if progress.get("stage_key") == "matching" and isinstance(updated, (int, float)) and updated >= launched_at - 5:
                    error = MATCHING_FAILED
            project["processing"]["last_error"] = error
            project.setdefault("processing", {}).setdefault("progress", {}).update({
                "stage": "Failed",
                "detail": project["processing"]["last_error"],
            })
        project["processing"].pop("previous_workflow", None)
        # A failed run or a pause for control points has no pending workers.
        for key, value in workflow.items():
            if value in ("running", "queued"):
                workflow[key] = "not_started"
        self._state.projects.save(project_directory, project)
        with self._lock:
            self._jobs.pop(project_directory, None)

    @staticmethod
    def _control_points_failed(project_directory: Path, since: float) -> bool:
        """Whether this run ended at the check of the control points."""
        report_path = project_directory / "reports" / "control_points_report.json"
        try:
            return (report_path.stat().st_mtime >= since - 1
                    and json.loads(report_path.read_text(encoding="utf-8"))["gate"]["passed"] is False)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def _watch_export(
        self,
        project_directory: Path,
        process: subprocess.Popen[str],
        open_on_finish: bool = False,
    ) -> None:
        return_code = process.wait()
        if not self._owns_result(project_directory, process):
            return
        project = self._state.projects.load(project_directory)
        workflow = project.setdefault("workflow", {})
        if return_code == 0:
            workflow["export"] = "completed"
            classification = project.setdefault("settings", {}).setdefault("classification", {})
            classification["model_profile"] = (
                "flurseg_v1" if classification.get("engine") == "flurseg" else f"sam3_{classification.get('class_set', 'outdoor')}"
            )
            project.setdefault("processing", {}).update({
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "progress": {"percent": 100, "stage": "Complete", "detail": ""},
            })
        else:
            workflow["export"] = "failed"
            project.setdefault("processing", {})["last_error"] = (
                f"LAS export ended with exit code {return_code}. See reports/export.log."
            )
            project.setdefault("processing", {}).setdefault("progress", {}).update({
                "stage": "Failed",
                "detail": project["processing"]["last_error"],
            })
        self._state.projects.save(project_directory, project)
        if return_code == 0 and open_on_finish:
            output = exported_las_path(project_directory, project)
            if output is not None:
                try:
                    show_in_explorer(output)
                except OSError as error:
                    LOGGER.warning("Could not open Explorer for %s: %s", output, error)
        with self._lock:
            self._jobs.pop(project_directory, None)


CLASSIFICATION_ENGINES = {"sam3", "flurseg"}


def classification_engine(classification: dict) -> str:
    """Engine stored in the project settings; FlurSeg only applies to the outdoor class set."""
    engine = str(classification.get("engine", "sam3") or "sam3")
    if engine not in CLASSIFICATION_ENGINES or classification.get("class_set", "outdoor") != "outdoor":
        return "sam3"
    return engine


def settings_use_flurseg(settings: dict | None) -> bool:
    """True when the project settings select the FlurSeg engine (point clouds only, no DXF/IFC)."""
    classification = (settings or {}).get("classification", {}) if isinstance(settings, dict) else {}
    return isinstance(classification, dict) and classification_engine(classification) == "flurseg"


def dxf_ifc_allowed(settings: dict | None) -> bool:
    """DXF/IFC exist only for SAM3 projects; FlurSeg projects deliver point clouds only."""
    return not settings_use_flurseg(settings)


def auto_dxf_requested(settings: dict | None) -> bool:
    """Whether ``--auto-dxf 1`` is passed: the project setting AND a SAM3 engine."""
    return dxf_ifc_allowed(settings) and auto_dxf_enabled(settings)


def project_uses_flurseg(project_directory: Path | str | None) -> bool:
    """Read the project file of a directory and tell whether it classifies with FlurSeg (False when unreadable)."""
    if project_directory is None:
        return False
    from samcloud.core.configuration import load_yaml
    from samcloud.core.project_manager import PROJECT_FILENAME

    try:
        project = load_yaml(Path(project_directory) / PROJECT_FILENAME)
    except Exception:  # noqa: BLE001 - missing/corrupt project file: do not hide pages because of it
        return False
    return settings_use_flurseg(project.get("settings") if isinstance(project, dict) else None)


def reclassification_available(project_directory: Path) -> bool:
    """Whether the finished dense cloud (fused.ply, visibility, dense cameras) was kept for a reclassification."""
    dense = Path(project_directory) / "products" / "dense"

    def kept(name: str) -> bool:
        return (dense / name).is_file() or (dense / f"{name}.gz").is_file()

    return (kept("fused.ply") and kept("fused.ply.vis") and (dense / "sparse").is_dir()
            and not is_outdated(dense.parent, "dense"))  # the cameras are newer than the cloud: a new run did not finish


# Progress texts persisted by this module (project JSON / progress.json stay English); translated only for display.
_PROGRESS_TEXT_KEYS = {
    "Optimizing control points": "processing.stage.optimizing_control_points",
    "Control points optimized": "processing.stage.control_points_optimized",
    "Control-point optimization failed": "processing.stage.control_point_optimization_failed",
    "Exporting LAS": "processing.stage.exporting_las",
    "Improving and filtering": "processing.stage.improving_and_filtering",
    "Reclassifying": "processing.stage.reclassifying",
    "Thinning the points": "processing.scan.thinning",
    CONTROL_POINTS_FAILED: "processing.error.control_points_failed",
    MATCHING_FAILED: "processing.error.matching_failed",
    "Waiting for control points": "home.stage.waiting_for_control_points",
    "Applying control points": "processing.stage.applying_control_points",
    "Complete": "processing.stage.complete",
    "Failed": "processing.stage.failed",
}
_EXIT_MESSAGES = (
    (re.compile(r"Pipeline ended with exit code (-?\d+)\. See reports/pipeline\.log\."), "processing.error.pipeline_exit"),
    (re.compile(r"LAS export ended with exit code (-?\d+)\. See reports/export\.log\."), "processing.error.export_exit"),
)
_KNOWN_TEXT_PREFIXES = ("workflow.stage.", "workflow.step.")
_SCAN_DETAIL_KEYS = {  # details of samcloud.scan.run: "<label> <done>/<total>"
    "Adjustment round": "processing.adjustment_round",
    "Points checked": "processing.points_checked",
    "Station": "processing.scan.station",
    "Million points read": "processing.scan.points_read",
    "Panorama": "processing.scan.panorama",
    "SAM3 tiles": "processing.scan.sam_tiles",
    "persons and vehicles": "processing.scan.movers",
    "visible cells": "processing.scan.visible",
    "votes, station": "processing.scan.votes",
    "full cloud": "processing.scan.full_cloud",
}
_SCAN_DETAIL_KEYS["Video analysis"] = "processing.video_analysis"  # samcloud.acquisition.video.extract_frames
_SCAN_DETAIL = re.compile(r"(.+) (\d+)/(\d+)")
_AI_REVIEW_DETAIL = re.compile(r"(?:(.+): )?AI review")  # samcloud.engine.auto_dxf.REVIEW_DETAIL
_LIMIT_WAIT_DETAIL = re.compile(r"waiting for the Claude usage limit until (\d\d:\d\d)")  # samcloud.assistant.limit_wait


def display_progress_text(text: object) -> object:
    """Translate a persisted progress stage or error message for the UI; unknown free text is returned unchanged.

    Known texts are the stages/errors written above and the English labels of the ``workflow.stage``/
    ``workflow.step`` keys (estimator stage names written by the engine). The stored value is never changed.
    """
    if not isinstance(text, str) or not text:
        return text
    key = _PROGRESS_TEXT_KEYS.get(text)
    if key is not None:
        return t(key)
    review = _AI_REVIEW_DETAIL.fullmatch(text)
    if review is not None:  # automatic DXF/IFC stage while the AI review of a storey runs
        return t("ai_review.progress_level", level=review.group(1)) if review.group(1) else t("ai_review.progress")
    waiting = _LIMIT_WAIT_DETAIL.fullmatch(text)
    if waiting is not None:
        return t("ai_review.progress_waiting", time=waiting.group(1))
    counted = _SCAN_DETAIL.fullmatch(text)
    if counted is not None and counted.group(1) in _SCAN_DETAIL_KEYS:
        return t(_SCAN_DETAIL_KEYS[counted.group(1)], done=counted.group(2), total=counted.group(3))
    for pattern, message_key in _EXIT_MESSAGES:
        match = pattern.fullmatch(text)
        if match is not None:
            return t(message_key, code=match.group(1))
    english = catalogue("en")
    for catalogue_key, value in english.items():
        if value == text and catalogue_key.startswith(_KNOWN_TEXT_PREFIXES):
            return t(catalogue_key)
    return text


if __name__ == "__main__":
    import argparse

    from samcloud.core.project_manager import ProjectManager

    parser = argparse.ArgumentParser(description="Optimize reviewed control points")
    parser.add_argument("--project", type=Path, required=True)
    directory = parser.parse_args().project.resolve()
    record_run(directory / "products", "control_points")
    optimize_control_points(directory, ProjectManager().load(directory))
