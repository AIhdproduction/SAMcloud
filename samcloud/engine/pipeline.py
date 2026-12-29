# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
import argparse
import contextlib
import copy
import dataclasses
import functools
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Collection, NamedTuple, NoReturn

import numpy as np

from samcloud.acquisition import CaptureValidationError, prepare_panorama_inputs
from samcloud.acquisition.recordings import (
    EQUIRECTANGULAR, MANIFEST_NAME, load_manifest, parse_recording_argument, prepare_recordings,
)
from samcloud.colmap import capture_sources, loops
from samcloud.colmap.alignment import (
    FEATURE_ENGINES,
    adaptive_dense_size,
    extract_features_by_group,
    extraction_threads,
    feature_extractor_command,
    feature_report,
    filter_pass_is_safe,
    mapper_command,
    matching_command,
    pairs_matching_command,
    panorama_matching_command,
    parse_model_analyzer_stats,
    pose_prior_covariance_count,
    pose_prior_count,
    resolve_camera_model,
    select_panorama_matching_strategy,
    select_matching_strategy,
    dense_profile,
    patch_match_arguments,
    stereo_fusion_command,
    tiepoint_pass_commands,
    write_panorama_rig_config,
    write_pose_priors_from_gps_ref,
)
from samcloud.colmap.camera_groups import assign_camera_groups
from samcloud.colmap.matching import cuda_usable
from samcloud.colmap.gravity import align_camera_model, align_sparse_model
from samcloud.colmap.plane_fill import fill_classified_cloud
from samcloud.core.configuration import CONFIG_DIRECTORY, CONFIG_OVERLAY_ENV, effective_config_file, load_global_config, write_config_overlay_report
from samcloud.core.processes import FINISHED_CLOUD, finished_cloud, forget_finished_cloud, note_finished_cloud, supersede_finished_cloud
from samcloud.core.licence_status import FEATURES_RECORD, RESULT_RECORD, copy_features_record, write_result_record
from samcloud.core.project_manager import ProjectManager, default_splat
from samcloud.core.georeferenced import LOCAL_SURVEY_FRAME, can_be_georeferenced, in_local_survey_frame, is_georeferenced
from samcloud.core.outdated import cameras_replaced, cameras_unfinished, clear_outdated, is_outdated, mark_outdated
from samcloud.core.storage import compact_project, ensure_available, ensure_text_model, release_after_fusion, remove_generated, storage_settings, unshare
from samcloud.engine.run_summary import RunSummary
from samcloud.engine.fine_terms import LABELS_NAME, SOURCE_NAME, attach_fine_terms, snapshot_fine_terms
from samcloud.engine.instances import SOURCE_NAME as INSTANCES_SOURCE_NAME, attach_instances, snapshot_instances
from samcloud.engine.extract_gps import dji_rtk_fix_counts, rtk_request_check, spread_m, unusable_gps
from samcloud.control_points.georeference import coordinates_to_ecef, enu_rotation_at_ecef, gcp_georeference_from_ecef, georeference_from_control_points, save_control_point_report
from samcloud.control_points.manual_marks import (
    MARK_FIT_M, MIN_MARKED_PHOTOS, MarksNeeded, drop_contradicting_detections, predict_from_marks, seed_from_marks, unmarked_detections,
)
from samcloud.control_points.target_proposal import (
    active_solution, apply_solution, find_candidates, load_proposals, match_metric_candidates, proposal_key, propose, save_proposals,
)
from samcloud.control_points.model_transform import transform_text_model
from samcloud.control_points.repository import APRILTAG_CSV_NAME, load_detections, load_observations, read_apriltag_coordinates, read_control_points, save_detections, save_observations
from samcloud.control_points.apriltags import (
    GRAVITY_ALIGNED_FRAME,
    MIN_GEOREF_TAGS, WARNING_GEOREF_FAILED, WARNING_GEOREF_UNAVAILABLE, TagGeorefUnavailable, apply_scale, build_tag_report, detect_apriltags,
    load_tag_detections, save_tag_detections, save_tag_report, tag_detection_entries, tag_edge_lengths, tag_scale,
    tags_are_non_collinear, transform_tag_report, triangulate_tags,
)
from samcloud.control_points.auto_detect import _similarity, automatic_detection, estimate_gps_height_offset, populate_undistorted_coordinates, survey_datum_offset, triangulate_observations
from samcloud.control_points.adjustment import apply_initial_transform, helmert_start_usable, robust_helmert, build_control_point_report, camera_intrinsics, leave_one_out_errors, populate_review_projections, pose_priors_in_model_frame, quality_gate, run_gcp_bundle_adjustment
from samcloud.pointcloud.georeference import (
    camera_centres, fit_enu_to_ecef, fit_similarity, format_residuals, gcp_georeference_for_cloud_frame,
    georeference_is_control_point_based, load_georeference, read_gps_ref, save_georeference,
)
from samcloud.engine import alignment_switch, step_times
from samcloud.engine.eta import ProgressEstimator, RateStore, classification_units, mask_units, review_units, stage_units, time_range
from samcloud.core.project_manager import LOCAL_CRS_GPS_MESSAGE


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STEREO_MAP_FOLDERS = ("depth_maps", "normal_maps", "consistency_graphs")


class ProgressTracker:
    """Persist pipeline progress and a stage-based ETA for the local dashboard."""

    def __init__(self, path: Path, estimator: "ProgressEstimator | None" = None) -> None:
        self.path = path
        self.started_at = time.time()
        self.estimator = estimator
        self._last_write = 0.0
        self._stage = "Preparing images"
        self._detail = ""
        self._percent = 0.0

    def update(self, percent: float, stage: str, detail: str = "") -> None:
        self._percent, self._stage, self._detail = float(percent), stage, detail
        self.write(force=True)

    def begin(self, key: str, units: float | None = None) -> None:
        if self.estimator is not None:
            self._detail = ""
            self.estimator.start_stage(key, units)
            self.write(force=True)

    def finish(self) -> None:
        if self.estimator is not None:
            self.estimator.finish_stage()
            try:
                self.estimator.rates.save()
            except OSError:  # only the learned rates of this run are lost
                pass
            self.write(force=True)

    def report_prepare(self, done: int, total: int, detail: str = "") -> None:
        """Progress callback of the image preparation (frame extraction and cubemap faces)."""
        if self.estimator is None:
            return
        self.estimator.update(done, total)
        self._detail = detail
        self.write(force=total > 0 and done >= total)

    def feed_line(self, line: str) -> None:
        if self.estimator is not None and self.estimator.parse_line(line):
            self.write()

    def report_adjustment(self, done: int, total: int, detail: str) -> None:
        if self.estimator is not None:
            self.estimator.update_rounds(done, total)
            self.update(57, "Applying control points", detail)

    def write(self, *, force: bool = False) -> None:
        """Replace the file as a whole. A file that cannot be written (locked, disk full) never stops the run."""
        now = time.time()
        if not force and now - self._last_write < 2.0:
            return
        self._last_write = now
        payload = {
            "percent": round(max(0.0, min(100.0, self._percent)), 1),
            "stage": self._stage,
            "detail": self._detail,
            "started_at": self.started_at,
            "updated_at": now,
        }
        if self.estimator is not None:
            snapshot = self.estimator.snapshot()
            payload.update(snapshot)
            if self._percent >= 100.0:
                payload["percent"] = 100.0
                payload["eta_seconds"] = 0.0
            if snapshot.get("stage_key") is None:
                payload["stage"] = self._stage
            current = next((item for item in snapshot["stages"] if item["status"] == "running"), None)
            if current is not None and current["key"] == "classification" and self.estimator.photos:
                total = self.estimator.photos
                payload["photo_total"] = total
                payload["photo_processed"] = int(round(total * current["percent"] / 100.0))
                payload["photo_percent"] = current["percent"]
        temporary = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        for _ in range(5):  # Windows does not replace a file while another program reads it
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(temporary, self.path)
                return
            except OSError:
                time.sleep(.05)


_ACTIVE_PROGRESS: ProgressTracker | None = None


def run(
    cmd, *, summary: RunSummary | None = None, stage: str | None = None,
    allow_failure: bool = False, on_line=None, **kwargs,
):
    """Run a command; ``on_line`` sees every line of its output."""
    _unshare_outputs(cmd)
    print("\n>>>", " ".join(str(c) for c in cmd))
    started_at = time.perf_counter()
    times = getattr(summary, "times", None) if stage else None
    if times is not None:
        times.begin(stage)
    if (_ACTIVE_PROGRESS is not None or on_line is not None) and not ({"capture_output", "stdout", "stderr"} & set(kwargs)):
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1, **kwargs)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            if _ACTIVE_PROGRESS is not None:
                _ACTIVE_PROGRESS.feed_line(line)
            if on_line is not None:
                on_line(line)
            if times is not None:
                times.beat()
        sys.stdout.flush()
        result = subprocess.CompletedProcess(cmd, process.wait())
    else:
        result = subprocess.run(cmd, **kwargs)
    if summary and stage:
        summary.record_stage(stage, time.perf_counter() - started_at, **({"failed": True} if result.returncode else {}))
    if result.returncode != 0 and not allow_failure:
        _command_failed(cmd, result.returncode)
    return result


def _unshare_outputs(cmd) -> None:
    """COLMAP writes into existing files; those the processing cache shares (hard links) get a new name entry first."""
    action = str(cmd[1]) if len(cmd) > 1 else ""
    if action not in ("image_undistorter", "model_converter", "stereo_fusion") or "--output_path" not in cmd:
        return
    output = Path(cmd[list(cmd).index("--output_path") + 1])
    if action == "stereo_fusion":
        paths = [output, output.with_name(output.name + ".vis")]
    elif action == "model_converter":
        paths = [path for path in output.glob("*") if path.is_file()]
    else:
        paths = [Path(root) / name for folder in ("images", "sparse") for root, _folders, names in os.walk(output / folder) for name in names]
        paths += [path for path in (output / "stereo").glob("*") if path.is_file()]
    for path in paths:
        unshare(path)


def _command_failed(cmd, code: int) -> NoReturn:
    sys.exit(f"Command failed with exit code {code}: {' '.join(str(c) for c in cmd)}")


def _splat_requested(args) -> bool:
    """The optional splat step (project setting ``splat.enabled``; ``args.splat`` before there is a project)."""
    if getattr(args, "splat", None) is not None:
        return bool(args.splat)
    from samcloud.core.project_manager import PROJECT_FILENAME
    from samcloud.splat.settings import read_splat_settings

    project = Path(getattr(args, "outdir", None) or ".").resolve().parent
    return (project / PROJECT_FILENAME).is_file() and read_splat_settings(project)["enabled"]  # the pipeline also runs without a project file


def _note_outdated_splat(args) -> None:
    """A splat made from an earlier dense cloud is marked, also when the step is off. Without a splat nothing happens."""
    outdir = getattr(args, "outdir", None)
    if not outdir or not (Path(outdir) / "splat" / "splat_meta.json").is_file():
        return
    try:
        from samcloud.splat.meta import note_outdated

        note_outdated(Path(outdir).resolve().parent)
    except Exception as error:  # noqa: BLE001 - only a note
        print(f"WARNING: The existing splat could not be checked: {error}")


def _has_current_splat(args) -> bool:
    """A finished splat that a run on the same dense cloud keeps."""
    from samcloud.splat.meta import load_splat_meta

    try:
        shown = load_splat_meta(Path(args.outdir).resolve().parent)
    except (AttributeError, OSError, TypeError):
        return False
    return shown is not None and shown["outdated_reason"] != "source"


def _splat_planned(args, same_cloud: bool) -> bool:
    """Whether the run computes a splat, as far as it can be told before."""
    if not _splat_requested(args):
        return False
    from samcloud.splat.meta import made_with_another_trainer, stays
    from samcloud.splat.settings import read_splat_settings

    try:
        project = Path(args.outdir).resolve().parent
        if made_with_another_trainer(project):
            return False
        return not (same_cloud and stays(project, read_splat_settings(project)["quality"]))
    except (AttributeError, KeyError, OSError, TypeError, ValueError):  # no project file yet
        return True


def _photo_count(outdir: Path) -> int:
    """Photos of the alignment, 0 when the list is not there."""
    try:
        return sum(1 for line in (Path(outdir) / "image_list.txt").read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return 0


def _mask_photo_size(args, fallback: int = 3200, *, resume: bool = True) -> int:
    """Photo long side for privacy masks: original input size when known, else the undistorted photos."""
    size = _expected_input_long_side(args)
    if size is not None:
        return size
    return _photo_size(args, fallback) if resume else fallback


def _privacy_masks_stage(args, outdir: Path, summary: RunSummary, progress: ProgressTracker | None) -> None:
    """Build missing photo privacy masks right after SAM3 classification, as an optional process of its own."""
    if not outdir:
        return
    estimator = progress.estimator if progress else None
    if _classification_engine(args) == "flurseg":
        if estimator is not None:
            estimator.skip_stage("photo_masks")
        return
    total = _photo_count(outdir)
    if total <= 0:
        if estimator is not None:
            estimator.skip_stage("photo_masks")
        return
    project = Path(outdir).resolve().parent
    try:
        from samcloud.assistant.visual.privacy_masks import pending_masks

        pending = int(pending_masks(project))
        if pending <= 0:
            summary.settings["photo_pixelation"] = "kept"
            if estimator is not None:
                estimator.skip_stage("photo_masks")
            return
        planned = estimator is not None and estimator.planned("photo_masks")
        complete_build = pending == total
        units: float | None = None
        if not complete_build or not planned:
            units = mask_units(pending, _mask_photo_size(args), getattr(args, "capture_type", None))
        if planned and units is not None:
            estimator.set_units("photo_masks", units)
            units = None
        if progress:
            progress.begin("photo_masks", units)
            progress.update(90, "Pixelate photos")
        result = run([sys.executable, "-m", "samcloud.assistant.visual.privacy_masks", "--project", str(project)],
                     summary=summary, stage="Photo pixelation", allow_failure=True, cwd=PROJECT_ROOT)
        ok = getattr(result, "returncode", 0) == 0
        summary.settings["photo_pixelation"] = "completed" if ok else "failed"
        if not ok:
            print("WARNING: Photo pixelation failed: some masks could not be built (missing masks are still made when needed).")
            if estimator is not None:
                estimator.fail_stage()
        elif estimator is not None:
            estimator.finish_stage(learn=complete_build)
    except Exception as error:  # noqa: BLE001 - optional step
        print(f"WARNING: Photo pixelation failed: {error}")
        if isinstance(getattr(summary, "settings", None), dict):
            summary.settings["photo_pixelation"] = "failed"
        if estimator is not None and estimator.current is not None and estimator.current.name == "photo_masks":
            estimator.fail_stage()


def _splat_stage(args, summary: RunSummary, progress: ProgressTracker | None, dense_dir: Path | None = None) -> None:
    """Gaussian splat of the finished cloud, before the exports, as a process of its own. Whatever happens there, the run
    goes on. A splat that still fits gets only the eye level and start views of the new classes."""
    if not getattr(args, "outdir", None):
        return
    _note_outdated_splat(args)
    mirrors = Path(dense_dir or "") / "sam_mirror"
    try:
        from samcloud.splat.meta import load_splat_status, made_with_another_trainer

        project = Path(args.outdir).resolve().parent
        requested = _splat_requested(args)
        if requested and made_with_another_trainer(project):
            print("The existing splat stays: it was made with another trainer. Compute it again in the app to replace it.")
            requested = False
        if not requested:
            if progress and progress.estimator is not None:
                progress.estimator.skip_stage("splat")  # switched off since the run began
            _splat_floor_stage(args, summary)
            return
        known = True  # the work of the step, without which its time teaches nothing
        if progress:
            planned = progress.estimator is not None and progress.estimator.planned("splat")
            photos = None if planned else _photo_count(Path(args.outdir)) or None  # switched on since the run began, or made again
            known = planned or photos is not None
            progress.begin("splat", photos)
            progress.update(98, "Creating splat")
        estimator, before = progress.estimator if progress else None, _splat_meta(args).get("created_at")
        result = run([sys.executable, "-m", "samcloud.splat.run", "--project", str(project), "--keep-current",
                      *(["--mirror-masks", str(mirrors)] if mirrors.is_dir() else [])],
                     summary=summary, stage="Splat", allow_failure=True, cwd=PROJECT_ROOT)
        ok, made = result.returncode == 0, _splat_meta(args)
        kept = ok and made.get("created_at") == before
        if kept:
            status = load_splat_status(project) or {}
            if (status.get("last_attempt") or status).get("state") == "skipped":
                summary.settings["splat"] = "skipped"
                if estimator is not None:
                    estimator.skip_stage("splat")
                return
        summary.settings["splat"] = "kept" if kept else "completed" if ok else "failed"
        if not ok:
            print("WARNING: The splat was not created; the point cloud is not affected (see products/splat/splat_status.json).")
            if estimator is not None:
                estimator.fail_stage()
        elif estimator is not None:  # its own time counts the steps an earlier attempt finished; a kept one teaches nothing
            estimator.finish_stage(learn=known and not kept, seconds=made.get("total_s"))
    except Exception as error:  # noqa: BLE001 - optional step
        print(f"WARNING: The splat step could not run: {error}")
        if isinstance(getattr(summary, "settings", None), dict):
            summary.settings["splat"] = "failed"
    finally:  # kept for this step only; those of a processing cache stay with it
        try:
            if mirrors.is_dir() and mirrors.resolve().parent.parent == Path(args.outdir).resolve():
                remove_generated(mirrors, mirrors.parent.parent)
        except (AttributeError, OSError, TypeError, ValueError) as error:
            print(f"WARNING: The mirror masks could not be removed: {error}")


def _splat_floor_stage(args, summary: RunSummary) -> None:
    """A splat that is not computed in this run (step off, other trainer): eye level and start views follow the new classes."""
    try:
        project = Path(args.outdir).resolve().parent
        if not (project / "products" / "splat" / "splat_meta.json").is_file():
            return
        from samcloud.splat.meta import load_splat_meta

        if load_splat_meta(project) is None or not _has_current_splat(args):
            return
        result = run([sys.executable, "-m", "samcloud.splat.run", "--project", str(project), "--start-views"],
                     summary=summary, stage="Splat floor", allow_failure=True, cwd=PROJECT_ROOT)
        if result.returncode:
            print("WARNING: The splat keeps its old eye level and start views; the point cloud is not affected.")
    except Exception as error:  # noqa: BLE001 - optional step
        print(f"WARNING: The eye level of the splat could not be renewed: {error}")


def _splat_meta(args) -> dict:
    """What the finished splat says about itself, empty without one."""
    try:
        stored = json.loads((Path(args.outdir).resolve() / "splat" / "splat_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return stored if isinstance(stored, dict) else {}


def _siftgpu_chosen(args, features_config: dict) -> bool:
    """SiftGPU runs only by explicit choice (project option or config/colmap.yml) and only with GPU use on."""
    engine = getattr(args, "feature_engine", None) or features_config.get("engine", "commercial")
    return getattr(args, "gpu", "1") == "1" and engine == "siftgpu"


def _dense_fusion_units(images: int, size: int, capture_type: str) -> float:
    """Images, more for large cube faces and when the maps must be read from disk (one thread, measured 1.8 x)."""
    import psutil

    from samcloud.acquisition.preflight import PANORAMA_FACE_MAP_FRACTION
    from samcloud.colmap.alignment import fusion_fits_memory

    panorama = capture_type == "panorama_360"
    units = images * (size / 1232) ** 2 if panorama else float(images)  # 360 times were learned with 1232 px faces
    pixels = images * size**2 * (PANORAMA_FACE_MAP_FRACTION if panorama else 0.75)  # photos are 4:3
    return units if fusion_fits_memory(pixels, psutil.virtual_memory().available) else units * 1.8


def _export_plan(args, num_images: int, capture_type: str) -> list[tuple[str, float]]:
    """DXF/IFC and AI review after the run, as far as they are switched on (``auto_dxf_time``: before there is a project)."""
    request = _AUTO_DXF_REQUEST or {}
    if not getattr(args, "auto_dxf_time", request.get("enabled", False)):
        return []
    plan = [("dxf_ifc", float(num_images))]
    try:
        from samcloud.dxf.ai_review import check_active, resolve_settings, run_override

        chosen, project = getattr(args, "ai_review", None), request.get("project_dir")
        override = run_override(None if chosen is None else chosen == "1", project)
        if check_active(override, resolve_settings(ai_review=override, project_dir=project))[0]:
            plan.append(("ai_review", review_units(num_images, capture_type)))
    except Exception as error:  # noqa: BLE001 - only an estimate
        print(f"WARNING: The time of the AI review is not planned: {error}")
    return plan


def expected_run_time(
    capture_type: str, image_count: int, size: int, *, class_set: str = "auto", splat: bool | None = None, auto_dxf: bool = True,
    engine: str = "sam3", **sources,
) -> tuple[float, float]:
    """Shortest and longest expected seconds of a new project, with the same plan and learned rates as its run.
    ``sources``: ``images``/``video``/``recording`` and ``frame_interval`` as on the command line."""
    if class_set == "auto":
        class_set = "outdoor" if capture_type == "drone_gps" else "indoor"
    if splat is None:
        splat = default_splat(capture_type, engine, load_global_config("defaults.yml"))
    args = argparse.Namespace(
        capture_type=capture_type, class_set="indoor" if class_set == "both" else class_set, combined=class_set == "both",
        control_points_mode="none", stop_after_alignment=False, geometry_refinement="1" if capture_type == "drone_gps" else "0",
        splat=splat, auto_dxf_time=auto_dxf and engine != "flurseg", classification_engine=engine,
        **{"images": None, "video": None, "recording": None, "panorama_images": None, "panorama_video": None, **sources})
    estimator = _build_estimator(args, image_count, load_global_config("colmap.yml"), resume=False, dense_max_image_size=size,
                                 prepare_units=_estimate_prepare_work(args)[0])
    spread = {"classification": 2.0} if _classification_engine(args) == "flurseg" else None  # only one measurement
    return time_range([*estimator.plan, *estimator.export], estimator.rates, spread)


def _photo_size(args, size: int) -> int:
    """Long side of the undistorted photos of a continued run, whose depth maps can be smaller; ``size`` without photos."""
    from PIL import Image

    try:
        folder = Path(args.outdir).resolve() / "dense" / "images"
        with Image.open(next(path for path in folder.rglob("*") if path.is_file())) as photo:
            return max(photo.size)
    except (AttributeError, OSError, TypeError, StopIteration):
        return size


def _build_estimator(
    args, num_images: int, colmap_config: dict, *, resume: bool, dense_max_image_size: int | None = None,
    prepare_units: float | None = None,
) -> ProgressEstimator:
    dense = colmap_config.get("dense_reconstruction", {})
    camera = colmap_config.get("camera", {})
    alignment = colmap_config.get("alignment", {})
    tiepoints = colmap_config.get("tiepoint_filter", {})
    configured_size = dense.get("max_image_size", camera.get("max_image_size", 3200))
    size = dense_max_image_size if dense_max_image_size is not None else (
        int(camera.get("max_image_size", 3200)) if configured_size == "auto" else int(configured_size)
    )
    iterations = int(dense.get("num_iterations", 3))
    geometric = bool(dense.get("use_geometric_consistency", True))
    strategy = str(alignment.get("matching_strategy", "auto"))
    capture_type = getattr(args, "capture_type", "drone_gps")
    faces = 1
    if capture_type == "panorama_360":
        from samcloud.colmap.alignment import PANORAMA_FACES_PER_FRAME, PANORAMA_NEIGHBORING_FRAMES, select_panorama_matching_strategy

        faces = PANORAMA_FACES_PER_FRAME
        matching = select_panorama_matching_strategy(max(num_images, 1))
        if (matching == "sequential" and getattr(args, "gpu", "1") == "1" and not getattr(args, "recording", None)
                and not _siftgpu_chosen(args, colmap_config.get("features", {}))):
            matching = "loops"
        overlap = PANORAMA_FACES_PER_FRAME * PANORAMA_NEIGHBORING_FRAMES
    else:
        matching = "exhaustive" if strategy == "exhaustive" or (strategy == "auto" and num_images <= 300) else "spatial"
        overlap = 60
    automatic = args.control_points_mode == "automatic"
    combined = bool(getattr(args, "combined", False))
    plan: list[tuple[str, float]] = []
    if not resume:
        if prepare_units is not None:
            plan.append(("prepare_images", prepare_units))
        plan += [("feature_extraction", num_images),
                 ("matching", stage_units("matching", images=num_images, matching=matching,
                                          spatial_neighbors=int(alignment.get("spatial_max_num_neighbors", 50)),
                                          faces_per_frame=faces, sequential_overlap=overlap)),
                 ("mapping", num_images)]
        if tiepoints.get("enabled", True):
            plan.append(("tiepoint_filtering", num_images))
    point_count = getattr(args, "control_point_count", 0)
    if automatic or (getattr(args, "resume_after_control_points", False) and point_count):
        plan.append(("control_points", stage_units("control_points", images=num_images, points=point_count)))
    plan.append(("undistortion", num_images))
    if not args.stop_after_alignment:
        plan += [("dense_stereo", stage_units("dense_stereo", images=num_images, max_image_size=size,
                                              num_iterations=iterations, geometric_consistency=geometric)),
                 ("dense_fusion", _dense_fusion_units(num_images, size, capture_type))]
        flurseg = _classification_engine(args) == "flurseg"
        plan.append(("classification", num_images if flurseg else
                     classification_units(num_images, _photo_size(args, size) if resume else size, capture_type,
                                          "both" if combined else getattr(args, "class_set", None),
                                          int(getattr(args, "sam_tile_size", 1008)),
                                          float(getattr(args, "sam_tile_min_overlap", 0.2)))))
        if not flurseg:
            plan.append(("photo_masks", mask_units(num_images, _mask_photo_size(args, size, resume=resume), capture_type)))
        if _depth_prior_settings(args) is not None:
            plan.append(("depth_prior", num_images))
        if _depth_fill_settings(args) is not None:
            plan.append(("depth_fill", num_images))
        if _cleaning_settings(args) is not None:
            plan.append(("point_cleaning", num_images))
        if _surface_fusion_settings(args) is not None:
            plan.append(("surface_fusion", num_images))
        if _plane_fill_settings(args) is not None:
            plan.append(("plane_fill", num_images))
        if _superpoint_vote_settings(args) is not None:
            plan.append(("superpoint_vote", num_images))
        if args.geometry_refinement == "1":
            plan.append(("geometry_refinement", num_images))
        if _splat_planned(args, getattr(args, "resume_classification", False) or getattr(args, "reclassify", False)):
            plan.append(("splat", num_images))
    return ProgressEstimator(
        plan, RateStore(PROJECT_ROOT / "projects" / ".samcloud_stage_rates.json", profile=capture_type,
                        classifier=_classification_engine(args),
                        feature_engine="siftgpu" if _siftgpu_chosen(args, colmap_config.get("features", {})) else "commercial",
                        depth_provider=(_depth_prior_settings(args) or {}).get("provider"),
                        video=bool(getattr(args, "video", None)) or any(
                            item["type"] == "video" for item in getattr(args, "recording", None) or [])),
        photos=num_images, passes=2 if combined else 1,
        export=[] if args.stop_after_alignment else _export_plan(args, num_images, capture_type),
    )


def _plan_geometry_refinement(progress: "ProgressTracker | None", georeferenced: bool) -> None:
    """Drop geometric refinement from the ETA as soon as it is known to be skipped (not georeferenced).

    Only the estimate changes; whether refinement runs is still decided at the end of step 6.
    """
    if georeferenced or progress is None or progress.estimator is None:
        return
    progress.estimator.skip_stage("geometry_refinement")
    progress.write(force=True)


def _may_be_georeferenced(outdir: Path) -> bool:
    """Georeference state a resume run starts from (GPS reference to fit, or an AprilTag survey frame)."""
    return can_be_georeferenced(outdir.parent)


def _panorama_source_width(args) -> int | None:
    """Width of the first equirectangular source (photo header or video stream), None when unknown."""
    from samcloud.acquisition.panorama import find_panorama_images

    if getattr(args, "panorama_images", None):
        try:
            photos = find_panorama_images(Path(args.panorama_images))
            if photos:
                from PIL import Image

                with Image.open(photos[0]) as image:
                    return int(image.size[0])
        except Exception:  # noqa: BLE001 - only an estimate
            pass
    if getattr(args, "panorama_video", None):
        try:
            import cv2

            from samcloud.acquisition.video import PANORAMA_VIDEO_EXTENSIONS, find_videos

            first_video = next(iter(find_videos(args.panorama_video, PANORAMA_VIDEO_EXTENSIONS)), None)
            if first_video is None and not Path(args.panorama_video).is_dir():
                first_video = Path(args.panorama_video)
            width = 0
            if first_video is not None:
                capture = cv2.VideoCapture(str(first_video))
                try:
                    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if capture.isOpened() else 0
                finally:
                    capture.release()
            if width > 0:
                return width
        except Exception:  # noqa: BLE001 - only an estimate
            pass
    return None


def _expected_input_long_side(args) -> int | None:
    """Long side of the images COLMAP will see, estimated before the inputs are prepared."""
    if getattr(args, "recording", None):
        from samcloud.acquisition.panorama import native_face_size
        from samcloud.acquisition.recordings import check_recordings

        try:
            return max(native_face_size(item["width"]) if item["projection"] == EQUIRECTANGULAR
                       else max(item["width"], item["height"])
                       for item in check_recordings(args.capture_type, args.recording, args.frame_interval))
        except CaptureValidationError:  # reported with its reason when the inputs are prepared
            return None
    if getattr(args, "capture_type", None) == "panorama_360":
        from samcloud.acquisition.panorama import native_face_size

        requested = int(getattr(args, "cubemap_face_size", 0) or 0)
        width = _panorama_source_width(args)
        if width:
            native = native_face_size(width)
            return native if requested <= 0 else min(requested, native)
        return requested if requested > 0 else None
    if getattr(args, "video", None):
        # the frames folder is empty before extraction: the video header tells the frame size
        try:
            import cv2

            from samcloud.acquisition.video import find_videos, video_extensions

            first_video = next(iter(find_videos(args.video, video_extensions(args.capture_type))), None)
            if first_video is None:
                return None
            capture = cv2.VideoCapture(str(first_video))
            try:
                if not capture.isOpened():
                    return None
                longest = int(max(capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            finally:
                capture.release()
            return longest if longest > 0 else None
        except Exception:  # noqa: BLE001 - only an estimate
            return None
    if not getattr(args, "images", None):
        return None
    try:
        extensions = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
        directory = Path(args.images)
        first = next((path for path in sorted(directory.iterdir())
                      if path.is_file() and path.suffix.lower() in extensions), None)
        if first is None:
            first = next((path for path in sorted(directory.rglob("*"))
                          if path.is_file() and path.suffix.lower() in extensions), None)
        if first is None:
            return None
        from PIL import Image

        with Image.open(first) as image:
            return int(max(image.size))
    except Exception:  # noqa: BLE001 - only an estimate
        return None


def _planned_dense_size(
    dense_config: dict, fallback: int, long_side: int | None, image_count: int, outdir: Path,
    capture_type: str | None = None,
) -> int:
    """Dense max image size for the initial ETA plan, on the same basis as ``_dense_size_from_inputs``.

    The real size is resolved from the prepared images; before that, ``auto`` uses the expected input
    long side (cubemap face size for 360 inputs) so dense stereo is not planned at full camera resolution.
    """
    from samcloud.colmap.alignment import dense_size_settings

    resolved = dense_size_settings({**dense_config, "max_image_size": dense_config.get("max_image_size", fallback)}, capture_type)
    configured = resolved["max_image_size"]
    if configured != "auto":
        return int(configured)
    options = resolved["auto"]
    maximum = int(options.get("maximum", 3200))
    if not long_side:
        return min(int(fallback), maximum)
    try:
        free_bytes = shutil.disk_usage(outdir).free
    except OSError:
        free_bytes = 1 << 62
    size, _reason = adaptive_dense_size(
        int(long_side), max(int(image_count), 1), free_bytes,
        ratio=float(options.get("ratio", 0.55)),
        minimum=int(options.get("minimum", 2000)),
        maximum=maximum,
    )
    return size


def _initial_estimator(args, colmap_config: dict, outdir: Path, fallback_dense_size: int) -> ProgressEstimator:
    """Estimator of a fresh run, built before the input images are prepared (estimated counts and sizes)."""
    prepare_units, estimated_images = _estimate_prepare_work(args)
    dense_size = _planned_dense_size(
        colmap_config.get("dense_reconstruction", {}), fallback_dense_size,
        _expected_input_long_side(args), estimated_images, outdir, getattr(args, "capture_type", None),
    )
    return _build_estimator(
        args, estimated_images, colmap_config, resume=False,
        dense_max_image_size=dense_size, prepare_units=prepare_units,
    )


def _old_maps_bytes(dense_dir: Path) -> int:
    """Disk space that comes free when a new alignment clears the maps (not of files the processing cache shares)."""
    total = 0
    for name in STEREO_MAP_FOLDERS:
        folder = dense_dir / "stereo" / name
        if folder.is_symlink() or folder.is_junction():
            continue
        for root, _folders, files in os.walk(folder):
            for file in files:
                state = os.stat(os.path.join(root, file), follow_symlinks=False)
                total += state.st_size if state.st_nlink == 1 else 0
    return total


def _dense_size_from_inputs(
    dense_config: dict, outdir: Path, images_dir: Path, capture_type: str | None = None, *, clears_maps: bool = False,
) -> tuple[int, str | None]:
    """Resolve numeric or automatic dense resolution from the first project image.

    ``capture_type`` applies an optional ``capture_profiles.<type>.dense_size`` override. ``clears_maps``: the run
    deletes the maps of the older alignment first, so their space counts as free.
    """
    from samcloud.colmap.alignment import dense_size_settings

    resolved = dense_size_settings(dense_config, capture_type)
    configured = resolved["max_image_size"]
    dense_config = {**dense_config, "max_image_size": configured, "auto": resolved["auto"]}
    if configured != "auto":
        return int(configured), None
    image_list = outdir / "image_list.txt"
    names = [line.strip() for line in image_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError("Cannot choose automatic dense resolution without images")
    options = dense_config.get("auto", {})
    free = shutil.disk_usage(outdir).free + (_old_maps_bytes(outdir / "dense") if clears_maps else 0)
    manifest = load_manifest(outdir)
    if manifest is not None:
        # the largest recording decides, so photos are never reduced to video size; smaller images keep their own size
        sides = [max(image["width"], image["height"]) for source in manifest["sources"] for image in source["images"]]
        longest = max(sides)
        return adaptive_dense_size(
            longest, math.ceil(sum((side / longest) ** 2 for side in sides)), free,
            ratio=float(options.get("ratio", 0.55)),
            minimum=int(options.get("minimum", 2000)),
            maximum=int(options.get("maximum", 3200)),
        )
    image_path = images_dir / names[0]
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
    except (ImportError, OSError, ValueError):
        try:
            import cv2

            image = cv2.imread(str(image_path), cv2.IMREAD_REDUCED_COLOR_2)
            if image is None:
                raise ValueError
            height, width = image.shape[:2]
        except (ImportError, ValueError):
            maximum = int(dense_config.get("auto", {}).get("maximum", 3200))
            return maximum, f"Dense size {maximum}px because the first image header could not be read."
    size, reason = adaptive_dense_size(
        max(width, height), len(names), free,
        ratio=float(options.get("ratio", 0.55)),
        minimum=int(options.get("minimum", 2000)),
        maximum=int(options.get("maximum", 3200)),
    )
    return size, reason


def _compact_completed_project(outdir: Path, summary: RunSummary) -> None:
    """Compact only valid project products after successful completion."""
    project_dir = outdir.parent
    if not (project_dir / "project.samcloud.yml").is_file():
        summary.settings["storage"] = {"skipped": "project settings are unavailable"}
        return
    try:
        project = ProjectManager().load(project_dir)
        settings = storage_settings(project.get("settings", {}))
        summary.settings["storage"] = compact_project(outdir, settings)
    except (OSError, ValueError) as error:
        print(f"WARNING: Storage compaction was skipped: {error}")
        summary.settings["storage"] = {"skipped": str(error)}


def _ensure_if_compressed(path: Path) -> None:
    """Restore an optional re-run input only when its compressed copy exists."""
    if path.exists() or path.with_name(path.name + ".gz").exists():
        ensure_available(path)


def _release_fusion_cache(dense_dir: Path, summary: RunSummary, *, keep_geometric_depth: bool = False) -> None:
    products = dense_dir.parent
    freed = release_after_fusion(dense_dir, keep_geometric_depth=keep_geometric_depth) if (products.parent / "project.samcloud.yml").is_file() else 0
    if freed:
        print(f"Released {freed / 1024 ** 3:.2f} GB of dense stereo cache.")
    summary.settings["storage_freed_after_fusion_gb"] = round(
        float(summary.settings.get("storage_freed_after_fusion_gb", 0)) + freed / 1024 ** 3, 3,
    )


def _release_sparse_intermediates(sparse_dir: Path, model0: Path) -> None:
    """Discard superseded sparse filtering models once their successor is selected."""
    products = alignment_switch.products_of(sparse_dir)
    if not (products.parent / "project.samcloud.yml").is_file():
        return
    repaired = (sparse_dir / "0_repaired" / "images.bin").is_file()
    for path in sparse_dir.iterdir() if sparse_dir.is_dir() else ():
        is_intermediate = (
            path.name in {"0", "0_geo", "0_accepted", "0_repaired", "0_without_moved", "0_placed_again"}
            or "_filter_" in path.name
            or "_ba_" in path.name
        )
        if path.name == "0" and repaired:
            continue  # the camera positions before the repair stay until the cleanup at the end of the run
        if path.is_dir() and is_intermediate and path != model0 and path.name not in {"pre_gcp", "gcp_adjusted"}:
            remove_generated(path, products)


def _extraction_threads(image_paths: list[Path], max_image_size: int) -> int:
    """Threads for the CPU feature extraction, limited by free memory and the largest image."""
    import psutil
    from PIL import Image

    pixels = 0
    for path in image_paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
        except OSError:  # COLMAP reports the unreadable image; reserve memory for the largest allowed size
            width = height = max_image_size
        scale = min(1.0, max_image_size / max(width, height))
        pixels = max(pixels, int(width * height * scale * scale))
    threads = extraction_threads(pixels, psutil.virtual_memory().available, os.cpu_count() or 1)
    print(f"Feature extraction on the CPU with {threads} threads (largest image {pixels / 1e6:.1f} MP).")
    return threads


def _prepare_feature_database(db_path: Path, features: dict) -> bool:
    """Continue an interrupted database only when the same extractor filled it. Returns whether there is one to continue.

    COLMAP keeps the features and matches it finds in the database. Features of SiftGPU would otherwise end up in
    a run that is reported as commercially usable.
    """
    marker = db_path.with_name("database_features.json")
    wanted = {"extractor": features["extractor"], "commercial": features["commercial"]}
    try:
        found = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        found = None
    if found != wanted:
        for path in (db_path, *(db_path.with_name(db_path.name + suffix) for suffix in ("-wal", "-shm", "-journal"))):
            if path.is_file():
                print(f"Removing {path.name}: its image features come from another extractor.")
                path.unlink()
    marker.write_text(json.dumps(wanted, indent=2), encoding="utf-8")
    return db_path.is_file()


def _write_final_model(sparse_dir: Path, model0: Path) -> None:
    """Record the sparse model that later processing continues to use."""
    (sparse_dir / "final_model.txt").write_text(model0.name + "\n", encoding="utf-8")


LOCAL_TAGS_FRAME = LOCAL_SURVEY_FRAME


def _is_local_crs(crs: str | None) -> bool:
    """Local (non-geodetic) survey system: coordinates are metres in the target frame itself."""
    return str(crs or "").strip().upper() == "LOCAL"


def _local_tag_georeferenced(outdir: Path) -> bool:
    """True when the passed AprilTag step placed the model into local survey coordinates (no georeference.json)."""
    return in_local_survey_frame(outdir.parent)


def _is_georeferenced(outdir: Path) -> bool:
    return is_georeferenced(outdir.parent)


def _resumed_georeference(outdir: Path, sparse_txt: Path, summary: RunSummary) -> bool:
    """Georeference state of a run that continues with an existing model: placed by control points first, then by GPS."""
    if _local_tag_georeferenced(outdir):
        return True
    georeference_path, gps_ref_path = outdir / "georeference.json", outdir / "gps_ref.txt"
    if not can_be_georeferenced(outdir.parent):
        return False
    if not gps_ref_path.is_file() and not georeference_is_control_point_based(georeference_path):
        return True  # nothing to fit again; the stored one stays
    try:
        georeference = _write_camera_centre_georeference(sparse_txt, gps_ref_path, georeference_path)
        if georeference is not None:
            summary.settings["georeference_residual_m"] = georeference["residual_m"]
    except Exception as error:  # noqa: BLE001 - as in the full run
        print(f"WARNING: Could not create GPS georeference: {error}")
        return False
    return True


def _write_camera_centre_georeference(
    model_dir: Path,
    gps_ref_path: Path,
    georeference_path: Path,
    *,
    automatic_model_used: bool = False,
) -> dict | None:
    """Write a GPS fit, or express a retained GCP solution in the cloud frame."""
    if georeference_is_control_point_based(georeference_path):
        gcp_model = georeference_path.parent / "sparse" / "gcp_adjusted"
        if gcp_model.is_dir():
            georeference = gcp_georeference_for_cloud_frame(
                load_georeference(georeference_path), model_dir, gcp_model,
            )
            save_georeference(georeference_path, georeference)
            return georeference
        print("keeping control-point georeference")
        return None
    if automatic_model_used:
        print("keeping control-point georeference")
        return None
    georeference = fit_enu_to_ecef(model_dir, gps_ref_path, _configured_height_reference())
    save_georeference(georeference_path, georeference)
    return georeference


class TagStepResult(NamedTuple):
    """Outcome of the AprilTag step: model to continue with, report, and georeference state."""

    model: Path
    report: dict
    georeferenced: bool = False
    gate_failed: bool = False


def _apriltag_step(
    model0: Path, sparse_dir: Path, images_dir: Path, control_points_dir: Path, report_dir: Path,
    *, outlier_pct: float, crs: str = "EPSG:2056+5728", settings: dict | None = None,
) -> TagStepResult:
    """Georeference from >=3 surveyed AprilTags, otherwise scale the sparse model from tag sizes."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(model0)
    image_map = _image_path_map(images_dir)
    paths = {
        image.name: image_map[image.name]
        for image in reconstruction.images.values() if image.name in image_map
    }
    detections_path = control_points_dir / "apriltag_detections.json"
    detections = None
    if detections_path.is_file():
        try:
            cached = load_tag_detections(detections_path)
            if set(paths) <= set(cached):
                detections = cached
        except (ValueError, KeyError, OSError):
            detections = None
    if detections is None:
        detections = detect_apriltags(paths)
        save_tag_detections(detections_path, detections)
    geometries = triangulate_tags(reconstruction, detections)
    result = tag_scale(geometries, outlier_pct=outlier_pct)
    report_path = report_dir / "apriltag_report.json"
    gate_failed = False
    if (control_points_dir / APRILTAG_CSV_NAME).is_file():
        if settings is None:
            settings = dict(load_global_config("defaults.yml").get("control_points", {}))
        pristine = sparse_dir / "pre_gcp"
        if not pristine.exists():
            shutil.copytree(model0, pristine)
        try:
            adjusted = _apriltag_control_points(
                pristine, sparse_dir / "pre_gcp_txt", images_dir, control_points_dir, crs, settings,
                report_dir / "control_points_report.json", geometries, detections,
            )
        except TagGeorefUnavailable as error:
            print(f"AprilTags: georeferencing unavailable ({error}); scale only.")
            result = dataclasses.replace(result, warnings=[*result.warnings, WARNING_GEOREF_UNAVAILABLE])
        else:
            if adjusted is not None:
                report = _georef_tag_report(adjusted, result, geometries, detections, report_dir / "control_points_report.json")
                save_tag_report(report_path, report)
                print(f"AprilTags: mode=georef, {len(report['tags'])} tag(s)")
                return TagStepResult(adjusted, report, True, False)
            gate_failed = True
            result = dataclasses.replace(result, warnings=[*result.warnings, WARNING_GEOREF_FAILED])
    if gate_failed or result.scale_factor is None:
        report = build_tag_report(result, geometries, scale_applied=None, mode="none")
        new_model = model0
    else:
        new_model = apply_scale(model0, sparse_dir / "0_tagscale", result.scale_factor)
        report = build_tag_report(result, geometries, scale_applied=result.scale_factor, mode="scale")
    save_tag_report(report_path, report)
    factor = "none" if result.scale_factor is None else f"{result.scale_factor:.4f}"
    print(f"AprilTags: mode={report['mode']}, scale factor {factor}, {len(geometries)} tag(s)"
          + (f", warnings: {'; '.join(result.warnings)}" if result.warnings else ""))
    return TagStepResult(new_model, report, False, gate_failed)


def _georef_tag_report(
    final_model: Path, result, geometries: dict, detections: dict, control_report_path: Path,
) -> dict:
    """Tag report in the final (GCP-local ENU) frame: re-triangulated centres/corners plus 3D errors."""
    import pycolmap

    final_geometries = triangulate_tags(pycolmap.Reconstruction(final_model), detections)
    report = build_tag_report(result, final_geometries, scale_applied=1.0, mode="georef")
    errors: dict[str, float | None] = {}
    try:
        control_report = json.loads(control_report_path.read_text(encoding="utf-8"))
        errors = {str(point["name"]): point.get("error_3d_m") for point in control_report.get("points", [])}
    except (OSError, ValueError):
        pass
    factors = []
    for tag in report["tags"]:
        tag_id = int(tag["id"])
        final_edges = tag_edge_lengths(final_geometries[tag_id].corners_xyz)
        tag["size_mm_after"] = float(final_edges[:4].mean() * 1000.0)
        if tag_id in geometries:
            original_edges = tag_edge_lengths(geometries[tag_id].corners_xyz)
            factors.append(float(np.median(final_edges / original_edges)))
            tag["size_mm_before"] = float(original_edges[:4].mean() * 1000.0)
        error = errors.get(f"TAG{tag_id}")
        tag["error_3d_m"] = None if error is None or not math.isfinite(float(error)) else float(error)
    report["scale_applied"] = float(np.median(factors)) if factors else None
    return report


class _TagSeed(NamedTuple):
    detections: dict
    references: dict
    ecef_by_name: dict
    pass_names: list


def _apriltag_control_points(
    pristine_distorted: Path, pristine_text: Path, images_dir: Path, control_points_dir: Path, crs: str,
    settings: dict, report_path: Path, tag_geometries: dict | None = None, tag_detections: dict | None = None,
) -> Path | None:
    """GCP adjustment from surveyed AprilTag centres; raises TagGeorefUnavailable when <3 usable pass tags.

    With tag_geometries the detections are built from the fresh tag triangulation; without them the
    reviewed control_points/detections.json is re-triangulated on the pristine model (resume/optimise).
    """
    import pycolmap

    csv_path = control_points_dir / APRILTAG_CSV_NAME
    if not csv_path.is_file():
        raise TagGeorefUnavailable("apriltags.csv is missing")
    table = read_apriltag_coordinates(csv_path)
    try:
        existing = load_detections(control_points_dir / "detections.json")
    except (OSError, ValueError):
        existing = {}
    if tag_geometries is not None:
        detections = tag_detection_entries(table, tag_geometries, tag_detections or {})
        for name, entry in detections.items():
            if existing.get(name, {}).get("disabled_by_reviewer"):
                entry["enabled"], entry["status"], entry["disabled_by_reviewer"] = False, "disabled", True
    else:
        ensure_text_model(pristine_distorted, pristine_text)
        reconstruction = pycolmap.Reconstruction(pristine_distorted)
        detections = {}
        for row in table.itertuples(index=False):
            name = f"TAG{int(row.id)}"
            if name not in existing:
                continue
            entry = copy.deepcopy(existing[name])
            entry["role"] = str(row.role)
            active = [item for item in entry.get("observations", []) if item.get("enabled", True)]
            if len(active) >= 2:
                try:
                    entry["triangulated_model_xyz"] = [float(v) for v in triangulate_observations(reconstruction, active)[0]]
                except ValueError:
                    pass
            detections[name] = entry
    seed = _seed_tag_references(table, detections, crs)
    ensure_text_model(pristine_distorted, pristine_text)
    return _finish_control_point_adjustment(
        pristine_distorted, control_points_dir, crs, settings, report_path, seed.detections,
        {"apriltags": len(seed.detections)}, seed.references, seed.ecef_by_name, seed.pass_names,
        rtk=False, use_pose_priors=False, local_frame=_is_local_crs(crs),
    )


def _seed_tag_references(table, detections: dict, crs: str) -> _TagSeed:
    """Model-frame reference positions for every tag, from a similarity fit of the pass tags to local ENU."""
    rows = {f"TAG{int(row.id)}": row for row in table.itertuples(index=False)}
    names = [name for name in detections if name in rows]
    usable = [
        name for name in names
        if detections[name].get("role") == "pass" and not detections[name].get("disabled_by_reviewer")
        and detections[name].get("triangulated_model_xyz") is not None
    ]
    if len(usable) < MIN_GEOREF_TAGS:
        raise TagGeorefUnavailable(f"{len(usable)} surveyed pass tag(s)")
    surveyed = np.asarray([[rows[n].x, rows[n].y, rows[n].z] for n in names], dtype=float)
    if _is_local_crs(crs):
        # Local survey system (metres, z up): the coordinates are already the target frame.
        ecef_by_name = dict(zip(names, surveyed, strict=True))
        enu = dict(ecef_by_name)
    else:
        ecef = coordinates_to_ecef(surveyed, crs)
        ecef_by_name = dict(zip(names, ecef, strict=True))
        centroid = np.mean([ecef_by_name[n] for n in usable], axis=0)
        rotation_enu = enu_rotation_at_ecef(centroid)
        enu = {n: rotation_enu @ (ecef_by_name[n] - centroid) for n in names}
    if not tags_are_non_collinear(np.asarray([enu[n] for n in usable])):
        raise TagGeorefUnavailable("surveyed pass tags are collinear")
    scale, rotation, translation = _similarity(
        np.asarray([detections[n]["triangulated_model_xyz"] for n in usable], dtype=float),
        np.asarray([enu[n] for n in usable], dtype=float),
    )
    references = {n: rotation.T @ (enu[n] - translation) / scale for n in names}
    return _TagSeed(
        {n: detections[n] for n in names}, references, ecef_by_name,
        [n for n in names if detections[n].get("role") == "pass"],
    )


def _rerun_control_points(
    model_path: Path, model_txt: Path, images_dir: Path, control_points_dir: Path, control_points_crs: str,
    gps_ref_path: Path, settings: dict, report_path: Path, *, rtk: bool, summary: RunSummary | None = None,
) -> Path | None:
    """Re-run the reviewed adjustment: AprilTag seeding for tag projects, GPS seeding otherwise."""
    if _is_tag_project(control_points_dir, gps_ref_path):
        try:
            return _apriltag_control_points(
                model_path, model_txt, images_dir, control_points_dir, control_points_crs, settings, report_path,
            )
        except TagGeorefUnavailable as error:
            save_control_point_report(report_path, {
                "gate": {"passed": False, "reasons": [f"AprilTag georeferencing unavailable: {error}"]}, "points": [],
            })
            return None
    return _automatic_control_points(
        model_path, model_txt, images_dir, control_points_dir, control_points_crs, gps_ref_path, settings,
        report_path, rtk=rtk, **({"summary": summary} if summary is not None else {}),
    )


def _is_tag_project(control_points_dir: Path, gps_ref_path: Path) -> bool:
    """Surveyed-AprilTag project: apriltags.csv present and no GPS reference (or detections are all TAG<id>)."""
    if not (control_points_dir / APRILTAG_CSV_NAME).is_file():
        return False
    if not gps_ref_path.is_file():
        return True
    try:
        names = list(load_detections(control_points_dir / "detections.json"))
    except (OSError, ValueError):
        return False
    if not (names and all(re.fullmatch(r"TAG\d+", name) for name in names)):
        return False
    try:
        detections = load_detections(control_points_dir / "detections.json")
    except (OSError, ValueError):
        return False
    for entry in detections.values():
        observations = [obs for obs in entry.get("observations", []) if isinstance(obs, dict)]
        if observations and not all(obs.get("source") == "apriltag" for obs in observations):
            return False
    return True


def _align_panorama_gravity(sparse_dir: Path, model0: Path, report_dir: Path) -> tuple[Path, dict[str, object]]:
    """Write the gravity-aligned panorama model selected for dense reconstruction."""
    aligned_model = sparse_dir / "0_gravity"
    report = align_sparse_model(model0, aligned_model)
    report_path = report_dir / "gravity_alignment.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plane = report.get("largest_horizontal_plane")
    if isinstance(plane, dict) and plane.get("warning"):
        print(
            "WARNING: Sparse horizontal plane differs from gravity-aligned Z by "
            f"{float(plane['angle_to_aligned_z_deg']):.2f} degrees."
        )
    print(
        "Panorama gravity alignment: "
        f"{report['frame_count']} rig frames, "
        f"up-axis spread {float(report['up_spread_deg_rms']):.3f} degrees."
    )
    return aligned_model, report


def _align_camera_gravity(sparse_dir: Path, model0: Path, report_dir: Path) -> tuple[Path, dict[str, object]]:
    """Level an indoor camera model (floor horizontal); same outputs as the panorama gravity step."""
    aligned_model = sparse_dir / "0_gravity"
    report = align_camera_model(model0, aligned_model)
    report_path = report_dir / "gravity_alignment.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for warning in report.get("warnings") or []:
        print(f"WARNING: {warning}")
    print(
        f"Camera gravity alignment ({report['method']}): {report['image_count']} images, "
        f"tilt corrected {float(report['tilt_corrected_deg']):.2f} degrees."
    )
    return aligned_model, report


def _straighten_without_coordinates(
    args, alignment_config: dict, sparse_dir: Path, model0: Path, report_dir: Path,
    gravity_report: dict | None, summary, *, has_coordinates: bool,
) -> Path:
    """Captures without coordinates: walls/facades parallel to X/Y (outdoor also re-levelled). Else unchanged."""
    if has_coordinates or args.capture_type not in ("camera", "panorama_360"):
        return model0
    outdoor = getattr(args, "class_set", None) != "indoor"
    if not bool(alignment_config.get("straighten_outdoor" if outdoor else "yaw_align_walls", True)):
        return model0
    from samcloud.colmap.straighten import straighten_model

    tag_path, gravity_path = report_dir / "apriltag_report.json", report_dir / "gravity_alignment.json"
    before: dict[Path, bytes | None] = {}  # reports that describe model0, put back when a later step fails
    try:
        before = _snapshot_files(tag_path, gravity_path)
        if gravity_report is None and outdoor and args.capture_type == "camera":
            # outdoor camera captures have no gravity step yet: coarse level from the camera ups first
            levelled_model, levelled_report = _align_camera_gravity(sparse_dir, model0, report_dir)
            if not _transform_tag_report_to_gravity(tag_path, levelled_report):
                raise RuntimeError("the AprilTag report could not follow the levelled model")
            before = _snapshot_files(tag_path, gravity_path)
            model0, gravity_report = levelled_model, levelled_report
            summary.settings["gravity_alignment"] = gravity_report
        if gravity_report is None:
            return model0
        straight_model = sparse_dir / "0_straight"
        straight = straighten_model(
            model0, straight_model, "outdoor" if outdoor else "indoor", alignment_config.get("straighten") or {},
        )
        # everything that only computes comes first, then the reports, and the summary (cannot fail) last
        rotation = np.asarray(straight["rotation"], dtype=float)
        combined = dict(gravity_report)
        combined["rotation"] = (rotation @ np.asarray(gravity_report["rotation"], dtype=float)).tolist()
        combined["translation"] = (
            rotation @ np.asarray(gravity_report["translation"], dtype=float) + np.asarray(straight["translation"], dtype=float)
        ).tolist()
        combined["aligned_model"] = str(straight_model)
        combined["straighten"] = {k: v for k, v in straight.items() if k not in ("source_model", "aligned_model")}
        combined_text = json.dumps(combined, indent=2)
        yaw = straight["yaw"]
        message = (
            f"Straightening ({straight['mode']}, {straight.get('level_method', 'levelled')}): "
            f"yaw {'applied' if yaw['applied'] else 'not applied'} {float(yaw['yaw_deg']):.2f} deg, "
            f"confidence {float(yaw['confidence']):.2f}"
            + (f", re-levelled {float(straight['relevel_deg']):.2f} deg" if "relevel_deg" in straight else "")
            + (f" ({yaw['reason']})" if yaw.get("reason") else "") + "."
        )
        _straighten_tag_report(tag_path, straight, combined)
        gravity_path.write_text(combined_text, encoding="utf-8")
        print(message)
    except Exception as error:  # noqa: BLE001 - a levelled but unstraightened model is still usable
        _restore_files(before)
        print(f"WARNING: Straightening failed, the model keeps its orientation: {error}")
        return model0
    summary.settings["gravity_alignment"] = combined
    return straight_model


def _snapshot_files(*paths: Path) -> dict[Path, bytes | None]:
    """Contents of small report files (None = missing) for ``_restore_files``."""
    return {path: path.read_bytes() if path.is_file() else None for path in paths}


def _restore_files(snapshot: dict[Path, bytes | None]) -> None:
    for path, content in snapshot.items():
        try:
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)
        except OSError as error:
            print(f"WARNING: {path.name} could not be restored and may not match the model: {error}")


def _straighten_tag_report(report_path: Path, straight: dict, combined: dict) -> None:
    """Move a scale-only AprilTag report into the straightened frame; raises when that fails."""
    if not report_path.is_file():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("mode") == "georef":
        return
    # transform_tag_report skips reports already marked as levelled, so the marker is dropped for the second rotation;
    # without a marker the levelling never reached the report and the combined transform applies
    step = straight if report.pop("frame", None) == GRAVITY_ALIGNED_FRAME else combined
    report = transform_tag_report(report, step["rotation"], step["translation"])
    report["gravity_transform"] = {"rotation": combined["rotation"], "translation": combined["translation"]}
    save_tag_report(report_path, report)


def _transform_tag_report_to_gravity(report_path: Path, gravity_report: dict[str, object]) -> bool:
    """Bring a scale-only AprilTag report into the gravity-aligned frame of the final model; False when that failed."""
    report_path = Path(report_path)
    rotation = gravity_report.get("rotation") if isinstance(gravity_report, dict) else None
    translation = gravity_report.get("translation") if isinstance(gravity_report, dict) else None
    if not report_path.is_file() or rotation is None or translation is None:
        return True
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or report.get("mode") == "georef":
            return True
        save_tag_report(report_path, transform_tag_report(report, rotation, translation))
        return True
    except Exception as error:
        print(f"WARNING: AprilTag report could not be moved to the gravity frame: {error}")
        return False


def find_colmap_exe(colmap_bin):
    if colmap_bin:
        return colmap_bin
    local = PROJECT_ROOT / "colmap" / "COLMAP.bat"
    if local.exists():
        return str(local)
    found = shutil.which("colmap")
    if found:
        return found
    sys.exit(
        "colmap.exe not found. Either add it to PATH, put a portable COLMAP "
        "release in .\\colmap\\, or pass --colmap-bin explicitly."
    )


def write_image_list(images_dir, out_path, *, include_roots: tuple[str, ...] | None = None):
    """Write image names relative to images_dir for COLMAP's recursive input mode."""
    extensions = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
    image_paths = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    )
    if include_roots is not None:
        allowed = set(include_roots)
        image_paths = [
            path for path in image_paths
            if path.relative_to(images_dir).parts[0] in allowed
        ]
    if not image_paths:
        sys.exit(f"No supported images found in {images_dir}")
    out_path.write_text(
        "\n".join(p.relative_to(images_dir).as_posix() for p in image_paths) + "\n",
        encoding="utf-8",
    )
    return len(image_paths)


def _model_point_count(model_path: Path) -> int | None:
    """Read a COLMAP binary point count without requiring COLMAP bindings."""
    points_path = model_path / "points3D.bin"
    try:
        with points_path.open("rb") as file:
            raw = file.read(8)
        return int.from_bytes(raw, "little") if len(raw) == 8 else None
    except OSError:
        return None


def _model_registered_image_count(model_path: Path) -> int | None:
    """Read the registered-image count from a COLMAP binary model."""
    images_path = model_path / "images.bin"
    try:
        with images_path.open("rb") as file:
            raw = file.read(8)
        return int.from_bytes(raw, "little") if len(raw) == 8 else None
    except OSError:
        return None


def _promote_largest_sparse_model(sparse_dir: Path) -> dict[str, object]:
    """Make the sparse model with the most registered images "sparse/0".

    COLMAP's mapper numbers models in creation order, not by size, so a small
    side model can be "0". The largest model (ties: more points) is swapped
    into "0"; the old "0" takes the largest model's former number.
    """
    models: list[dict[str, object]] = []
    if sparse_dir.is_dir():
        for child in sparse_dir.iterdir():
            if not (child.is_dir() and child.name.isdigit()):
                continue
            registered = _model_registered_image_count(child)
            if registered is None:
                continue
            models.append({
                "index_original": int(child.name),
                "registered_images": registered,
                "points": _model_point_count(child) or 0,
            })
    models.sort(key=lambda m: int(m["index_original"]))
    info: dict[str, object] = {"models": models, "promoted_from": None}
    if len(models) < 2:
        return info
    best = max(models, key=lambda m: (int(m["registered_images"]), int(m["points"]), -int(m["index_original"])))
    counts = ", ".join(str(m["registered_images"]) for m in models)
    best_index = int(best["index_original"])
    if best_index == 0:
        print(f"Sparse models: {len(models)} (registered {counts}); sparse/0 is already the largest.")
        return info
    print(
        f"Sparse models: {len(models)} (registered {counts}); "
        f"using the largest ({best['registered_images']} images) as sparse/0."
    )
    first = sparse_dir / "0"
    other = sparse_dir / str(best_index)
    temp = sparse_dir / f"_swap_{uuid.uuid4().hex[:8]}"
    first.rename(temp)
    other.rename(first)
    temp.rename(other)
    info["promoted_from"] = best_index
    return info


def _require_usable_sparse_model(model_path: Path, input_image_count: int) -> None:
    """Reject a syntactically valid but unusable sparse reconstruction."""
    registered_images = _model_registered_image_count(model_path)
    points = _model_point_count(model_path)
    minimum_registered_images = max(1, math.ceil(input_image_count * 0.30))
    if registered_images is None or points is None:
        sys.exit(
            "COLMAP produced an unreadable sparse reconstruction; expected images.bin and points3D.bin."
        )
    if registered_images < minimum_registered_images or points < 1000:
        sys.exit(
            "COLMAP sparse reconstruction is too small to continue: "
            f"registered {registered_images}/{input_image_count} images and {points} points "
            f"(requires at least {minimum_registered_images} registered images and 1000 points)."
        )


def _analyze_model(colmap: str, model_path: Path, summary: RunSummary) -> dict[str, float]:
    """Collect model_analyzer output, tolerating format changes across COLMAP builds."""
    result = run(
        [colmap, "model_analyzer", "--path", str(model_path)],
        summary=summary,
        stage="Tie point analysis",
        capture_output=True,
        text=True,
        allow_failure=True,
    )
    output = getattr(result, "stdout", "") or ""
    error_output = getattr(result, "stderr", "") or ""
    if output:
        print(output.strip())
    stats = parse_model_analyzer_stats(output + "\n" + error_output)
    if "points" not in stats:
        point_count = _model_point_count(model_path)
        if point_count is not None:
            stats["points"] = float(point_count)
    return stats


# An adjustment corrects the size of a model by percent. Several times larger or smaller: it was pulled together or apart.
MAX_SIZE_CHANGE = 3.0


def _camera_spread(model_path: Path) -> float | None:
    """Extent of the camera positions in model units, None when the model has too few cameras to tell."""
    try:
        centres = list(camera_centres(model_path).values())
    except (OSError, ValueError):
        return None
    return spread_m(centres) if len(centres) >= 3 else None


def _size_changed(before: float | None, after: float | None) -> str | None:
    """Message when an adjustment changed the extent of the cameras several times over."""
    if not before or after is None or 1.0 / MAX_SIZE_CHANGE <= after / before <= MAX_SIZE_CHANGE:
        return None
    return f"camera extent changed from {before:.3f} to {after:.3f}"


def _run_tiepoint_filtering(
    colmap: str,
    model_path: Path,
    settings: dict,
    summary: RunSummary,
    *,
    use_pose_priors: bool = False,
    database_path: Path | None = None,
    prior_std_xy_m: float = 3.0,
    prior_std_z_m: float = 5.0,
    fixed_camera_ids: set[int] | None = None,
    long_recording: bool = False,
) -> tuple[Path, list[dict[str, object]]]:
    """Run guarded filtering and bundle adjustment passes in separate model folders.

    ``fixed_camera_ids``: calibrated 360 cameras of a combined project; only the other cameras are refined.
    """
    if not settings.get("enabled", True):
        return model_path, []
    passes = settings.get("passes", [])
    if not isinstance(passes, list):
        raise ValueError("tiepoint_filter.passes must be a list")
    current_model = model_path
    statistics: list[dict[str, object]] = []
    for index, pass_settings in enumerate(passes, start=1):
        if not isinstance(pass_settings, dict):
            raise ValueError("Every tiepoint_filter pass must be a mapping")
        before = _analyze_model(colmap, current_model, summary)
        filtered_model = current_model.parent / f"{current_model.name}_filter_{index}"
        adjusted_model = current_model.parent / f"{current_model.name}_ba_{index}"
        filtering, adjustment = tiepoint_pass_commands(
            colmap, current_model, filtered_model, adjusted_model, pass_settings, long_recording=long_recording,
        )
        filtered_model.mkdir(parents=True, exist_ok=True)
        run(filtering, summary=summary, stage=f"Tie point filtering pass {index}")
        after = _analyze_model(colmap, filtered_model, summary)
        before_points = int(before["points"]) if "points" in before else None
        after_points = int(after["points"]) if "points" in after else None
        entry: dict[str, object] = {
            "pass": index,
            "thresholds": dict(pass_settings),
            "before": before,
            "after_filter": after,
        }
        if not filter_pass_is_safe(before_points, after_points):
            entry["skipped"] = "removed more than 60 percent of points or left fewer than 1000"
            print(f"WARNING: Tie point filtering pass {index} was skipped because it is too destructive.")
            statistics.append(entry)
            continue
        adjusted_model.mkdir(parents=True, exist_ok=True)
        if use_pose_priors:
            if database_path is None:
                raise ValueError("A COLMAP database is required for pose-prior bundle adjustment")
            started_at = time.perf_counter()
            _run_pose_prior_bundle_adjustment(
                filtered_model, adjusted_model, database_path, prior_std_xy_m, prior_std_z_m,
            )
            summary.record_stage(f"Bundle adjustment pass {index}", time.perf_counter() - started_at)
        elif fixed_camera_ids:
            started_at = time.perf_counter()
            capture_sources.fixed_rig_bundle_adjustment(filtered_model, adjusted_model, fixed_camera_ids)
            summary.record_stage(f"Bundle adjustment pass {index}", time.perf_counter() - started_at)
        else:
            run(adjustment, summary=summary, stage=f"Bundle adjustment pass {index}")
        changed = _size_changed(_camera_spread(filtered_model), _camera_spread(adjusted_model))
        if changed:
            entry["skipped"] = f"adjustment not used: {changed}"
            print(f"WARNING: Bundle adjustment pass {index} was not used: {changed}.")
            statistics.append(entry)
            continue
        current_model = adjusted_model
        entry["skipped"] = False
        statistics.append(entry)
    return current_model, statistics


def _run_pose_prior_bundle_adjustment(
    input_model: Path,
    output_model: Path,
    database_path: Path,
    prior_std_xy_m: float,
    prior_std_z_m: float,
) -> None:
    """Refine a filtered GPS model without discarding its pose priors."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(input_model)
    with pycolmap.Database.open(database_path) as database:
        priors = database.read_all_pose_priors()
    if not priors:
        raise ValueError("Pose-prior bundle adjustment requires pose priors in the COLMAP database")
    priors = pose_priors_in_model_frame(reconstruction, priors, fallback_std_xy_m=float(prior_std_xy_m), fallback_std_z_m=float(prior_std_z_m))
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in reconstruction.reg_image_ids():
        config.add_image(image_id)
    options = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=True,
        refine_principal_point=True,
        refine_extra_params=True,
    )
    options.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    options.ceres.loss_function_scale = 1.0
    prior_options = pycolmap.PosePriorBundleAdjustmentOptions(
        prior_position_fallback_stddev=float(max(prior_std_xy_m, prior_std_z_m)),
    )
    prior_options.ceres.prior_position_loss_function_type = pycolmap.LossFunctionType.CAUCHY
    prior_options.ceres.prior_position_loss_scale = float(max(prior_std_xy_m, prior_std_z_m))
    adjuster = pycolmap.create_pose_prior_bundle_adjuster(
        options, prior_options, config, priors, reconstruction,
    )
    adjuster.solve()
    output_model.mkdir(parents=True, exist_ok=True)
    reconstruction.write(output_model)


def _database_camera_ids(database: Path, folders: tuple[str, ...]) -> set[int]:
    """Cameras of all images stored in ``folders`` of the image root."""
    with contextlib.closing(sqlite3.connect(database)) as connection:
        rows = connection.execute("SELECT name, camera_id FROM images").fetchall()
    return {int(camera_id) for name, camera_id in rows if str(name).split("/")[0] in folders}


def _check_recordings_aligned(sparse_dir: Path, model0: Path, manifest: dict, report_dir: Path) -> tuple[Path, int]:
    """Report how many images of every recording were aligned and take out the recordings that do not fit.

    Returns the model to continue with and the image count of the adopted recordings.
    """
    own = {model0.name, model0.name.removesuffix("_repaired")}  # the model before a repair is no other part
    others = [path for path in sparse_dir.iterdir()
              if path.is_dir() and path.name.isdigit() and path.name not in own and (path / "images.bin").is_file()]
    report = capture_sources.registration_report(manifest, model0, others)
    capture_sources.save_report(report_dir, report)
    capture_sources.print_report(report)
    if not any(row["adopted"] for row in report["sources"]):
        sys.exit("No recording could be aligned: each one has less than "
                 f"{capture_sources.MIN_REGISTERED_SHARE:.0%} of its images in the largest part of the model.")
    names = capture_sources.adopted_image_names(manifest, report)
    if any(row["registered"] and not row["adopted"] for row in report["sources"]):
        accepted_model = sparse_dir / "0_accepted"
        capture_sources.keep_images(model0, accepted_model, names)
        model0 = accepted_model
    return model0, len(names)


def _estimate_prepare_work(args, panorama_count: int | None = None) -> tuple[float, int]:
    """Expected (prepare-stage units, COLMAP image count) before the images are prepared.

    360 degree media count in expected seconds (length and resolution of the videos), ``panorama_count`` is their real number
    once it is known. Other images count one by one.
    """
    sources = 0
    if getattr(args, "recording", None):
        from samcloud.acquisition.recordings import check_recordings

        try:
            checked = check_recordings(args.capture_type, args.recording, args.frame_interval)
        except CaptureValidationError:  # reported with its reason when the inputs are prepared
            return 1, 1
        from samcloud.acquisition.panorama import panorama_prepare_seconds
        from samcloud.acquisition.recordings import VIDEO, recording_files
        from samcloud.acquisition.video import video_frame_total

        spherical = [item for item in checked if item["projection"] == EQUIRECTANGULAR]
        panoramas = sum(item["count"] or 0 for item in spherical)
        sources = max(sum(item["count"] or 0 for item in checked), 1)
        units = sources - panoramas + sum(
            panorama_prepare_seconds(item["width"], video_frame_total(recording_files(item)) if item["type"] == VIDEO else 0,
                                     item["count"] or 0) for item in spherical)
        return max(units, 1), max(sources + 5 * panoramas, 1)
    if args.capture_type == "panorama_360":
        from samcloud.acquisition.panorama import expected_video_frame_count, find_panorama_images, panorama_prepare_seconds
        from samcloud.acquisition.video import PANORAMA_VIDEO_EXTENSIONS, find_videos, video_frame_total

        video_frames = 0
        if args.panorama_images:
            try:
                sources += len(find_panorama_images(Path(args.panorama_images)))
            except (OSError, ValueError, TypeError):
                pass
        if args.panorama_video:
            try:
                if Path(args.panorama_video).is_dir():
                    videos = find_videos(args.panorama_video, PANORAMA_VIDEO_EXTENSIONS)
                    for video in videos:
                        sources += expected_video_frame_count(video, args.frame_interval) or 0
                else:
                    videos = [Path(args.panorama_video)]
                    sources += expected_video_frame_count(videos[0], args.frame_interval) or 0
                video_frames = video_frame_total(videos)
            except (OSError, ValueError, TypeError):
                pass
        sources = max(sources if panorama_count is None else panorama_count, 1)
        return max(panorama_prepare_seconds(_panorama_source_width(args), video_frames, sources), 1), 6 * sources
    if getattr(args, "video", None):
        try:
            from samcloud.acquisition.video import expected_frame_count, find_videos, video_extensions

            sources = expected_frame_count(find_videos(args.video, video_extensions(args.capture_type)), args.frame_interval) or 0
        except (OSError, ValueError, TypeError):
            sources = 0
        sources = max(sources, 1)
        return sources, sources
    try:
        if args.images:
            extensions = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
            sources = sum(1 for p in Path(args.images).rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    except (OSError, ValueError, TypeError):
        pass
    sources = max(sources, 1)
    return sources, sources


def resolve_input_images(
    args, outdir: Path, parser: argparse.ArgumentParser, progress_callback=None,
) -> tuple[Path, bool, int | None]:
    """Resolve normal images or prepare virtual perspective images for 360 media."""
    if getattr(args, "recording", None):
        workdir = Path(args.panorama_workdir).resolve() if args.panorama_workdir else outdir / "inputs"
        try:
            root, manifest = prepare_recordings(
                args.recording, args.capture_type, workdir, outdir / MANIFEST_NAME, args.frame_interval,
                args.cubemap_face_size, progress_callback,
            )
        except CaptureValidationError as error:
            parser.error(str(error))
        for source in manifest["sources"]:
            print(f"Prepared recording {capture_sources.source_label(source)}: {source['count']} "
                  f"{'panoramas' if source['projection'] == EQUIRECTANGULAR else 'images'}, "
                  f"{source['width']}x{source['height']}")
        return root, args.capture_type == "panorama_360", manifest["face_size"]
    if args.capture_type != "panorama_360":
        if not args.images:
            parser.error("--images is required for drone_gps and camera capture types")
        images_dir = Path(args.images).resolve()
        if getattr(args, "video", None):
            from samcloud.acquisition.video import prepare_camera_video_frames

            try:
                prepared_video = prepare_camera_video_frames(
                    args.video, images_dir, args.frame_interval, progress_callback,
                    capture_type=args.capture_type,
                )
            except CaptureValidationError as error:
                parser.error(str(error))
            print(
                f"Prepared video frames: {prepared_video.frame_count} frames "
                f"from {prepared_video.video_count} video(s) in {prepared_video.frames_directory}"
            )
            return prepared_video.frames_directory, False, None
        if not images_dir.is_dir():
            parser.error(f"Image directory was not found: {images_dir}")
        return images_dir, False, None

    try:
        prepared = prepare_panorama_inputs(
            args.panorama_images or "",
            args.panorama_video or "",
            Path(args.panorama_workdir).resolve() if args.panorama_workdir else outdir / "inputs",
            args.frame_interval,
            args.cubemap_face_size,
            progress_callback=progress_callback,
        )
    except CaptureValidationError as error:
        parser.error(str(error))
    print(
        "Prepared 360 degree inputs: "
        f"{prepared.panorama_count} panoramas, {prepared.video_frame_count} video frames, "
        f"{prepared.cubemap_image_count} virtual camera images."
    )
    print(f"Panorama source manifest: {prepared.manifest_path}")
    return prepared.cubemap_directory, True, prepared.face_size


def _configured_height_reference() -> str:
    """Describe the EXIF altitude datum configured in colmap.yml (georeferencing.input_height)."""
    from samcloud.engine.extract_gps import input_height_description

    mode = load_global_config("colmap.yml").get("georeferencing", {}).get("input_height", "ellipsoidal")
    return input_height_description(str(mode))


def _resume_automatic_control_points(
    args, outdir: Path, report_dir: Path, summary: RunSummary, progress: ProgressTracker | None,
    colmap_config: dict, dense_max_image_size: int, dense_num_iterations: int,
    dense_gpu_index: int, classified_output: Path, control_points_dir: Path,
) -> None:
    """Continue reviewed automatic GCP projects exactly like a passed automatic run."""
    cubemap_dir = outdir.parent / "inputs" / "cubemap"
    if getattr(args, "capture_type", None) == "panorama_360" and cubemap_dir.is_dir():
        images_dir = cubemap_dir.resolve()
    elif args.images:
        images_dir = Path(args.images).resolve()
    else:
        raise ValueError("The original image directory (--images) is required to continue automatic control points")
    if progress and progress.estimator is None:
        num_images = _photo_count(outdir) or _model_registered_image_count(outdir / "sparse" / "pre_gcp") or 0
        progress.estimator = _build_estimator(
            args, num_images, colmap_config, resume=True, dense_max_image_size=dense_max_image_size,
        )
        global _ACTIVE_PROGRESS
        _ACTIVE_PROGRESS = progress
    sparse_dir = outdir / "sparse"
    dense_dir = outdir / "dense"
    dense_config = colmap_config.get("dense_reconstruction", {})
    colmap = find_colmap_exe(args.colmap_bin)
    if progress:
        progress.begin("control_points")
        progress.update(57, "Applying control points")
    adjusted_model = _rerun_control_points(
        sparse_dir / "pre_gcp", sparse_dir / "pre_gcp_txt", images_dir, control_points_dir, args.control_points_crs,
        outdir / "gps_ref.txt", dict(load_global_config("defaults.yml").get("control_points", {})),
        report_dir / "control_points_report.json", rtk=bool(args.rtk), summary=summary if args.rtk else None,
    )
    if adjusted_model is None:
        if progress:
            progress.finish()
        sys.exit("Control-point quality gate did not pass. Review the control points and optimise again.")
    _clear_stereo_cache(dense_dir)  # before the undistortion: an interrupted one must not leave old maps beside new images
    _with_times(summary, "start_over", "Dense stereo")
    _with_times(summary, "replaced_from", "dense")
    if progress:
        progress.begin("undistortion")
    run([colmap, "image_undistorter",
         "--image_path", str(images_dir),
         "--image_list_path", str(outdir / "image_list.txt"),
         "--input_path", str(adjusted_model),
         "--output_path", str(dense_dir),
         "--output_type", "COLMAP",
         "--max_image_size", str(dense_max_image_size)], summary=summary, stage="Preparing dense reconstruction")
    cameras_replaced(outdir)
    _prepare_detections_for_resume(
        control_points_dir / "detections.json", control_points_dir / "observations.json", adjusted_model, dense_dir / "sparse",
    )
    if progress:
        progress.begin("dense_stereo")
        progress.update(62, "Building dense cloud")
    _run_dense_stereo(
        colmap, dense_dir, dense_config, dense_gpu_index, dense_num_iterations,
        dense_max_image_size, summary, capture_type=getattr(args, "capture_type", None),
    )
    if progress:
        progress.begin("dense_fusion")
    _fuse_dense(colmap, dense_dir, dense_config, getattr(args, "capture_type", None), summary,
        keep_depth_maps=_needs_depth_maps(args))
    sparse_txt = dense_dir / "sparse_txt"
    sparse_txt.mkdir(parents=True, exist_ok=True)
    run([colmap, "model_converter", "--input_path", str(dense_dir / "sparse"), "--output_path", str(sparse_txt),
         "--output_type", "TXT"], summary=summary, stage="Preparing classification")
    _classify_and_finish(args, outdir, dense_dir, sparse_txt, report_dir, summary, progress, classified_output, True)


def _resume_dense_stereo(
    args, outdir: Path, report_dir: Path, summary: RunSummary, progress: ProgressTracker | None,
    colmap_config: dict, dense_max_image_size: int, dense_num_iterations: int,
    dense_gpu_index: int, classified_output: Path,
) -> None:
    """Continue an existing undistorted workspace without redoing sparse reconstruction."""
    dense_dir = outdir / "dense"
    required = (
        (dense_dir / "images", (dense_dir / "images").is_dir()),
        (dense_dir / "sparse", (dense_dir / "sparse").is_dir()),
        (dense_dir / "stereo" / "patch-match.cfg", (dense_dir / "stereo" / "patch-match.cfg").is_file()),
        (dense_dir / "stereo" / "fusion.cfg", (dense_dir / "stereo" / "fusion.cfg").is_file()),
    )
    missing = [str(path) for path, valid in required if not valid]
    if missing:
        raise ValueError("Cannot resume dense stereo; workspace files are missing: " + ", ".join(missing))
    _require_replaced_cameras(dense_dir)
    if progress and progress.estimator is None:
        image_list_path = outdir / "image_list.txt"
        num_images = len([line for line in image_list_path.read_text(encoding="utf-8").splitlines() if line.strip()]) if image_list_path.is_file() else 0
        progress.estimator = _build_estimator(
            args, num_images, colmap_config, resume=True, dense_max_image_size=dense_max_image_size,
        )
        global _ACTIVE_PROGRESS
        _ACTIVE_PROGRESS = progress
    _plan_geometry_refinement(progress, _may_be_georeferenced(outdir))

    dense_config = colmap_config.get("dense_reconstruction", {})
    colmap = find_colmap_exe(args.colmap_bin)
    if progress:
        progress.begin("dense_stereo")
        progress.update(62, "Building dense cloud")
    summary.settings["dense_stereo_resumed"] = True
    _with_times(summary, "go_on", "Dense stereo")
    if progress and progress.estimator is not None:
        _count_earlier_parts(progress, summary, dense_stereo="Dense stereo")
    summary.settings["dense_stereo_excluded_images"] = _run_dense_stereo(
        colmap, dense_dir, dense_config, dense_gpu_index, dense_num_iterations,
        dense_max_image_size, summary, capture_type=getattr(args, "capture_type", None),
    )
    if progress:
        progress.begin("dense_fusion")
        progress.update(78, "Fusing dense cloud")
    _fuse_dense(colmap, dense_dir, dense_config, getattr(args, "capture_type", None), summary,
        keep_depth_maps=_needs_depth_maps(args))

    sparse_txt = dense_dir / "sparse_txt"
    sparse_txt.mkdir(parents=True, exist_ok=True)
    run([colmap, "model_converter", "--input_path", str(dense_dir / "sparse"), "--output_path", str(sparse_txt),
         "--output_type", "TXT"], summary=summary, stage="Preparing classification")
    georeferenced = _resumed_georeference(outdir, sparse_txt, summary)
    _classify_and_finish(
        args, outdir, dense_dir, sparse_txt, report_dir, summary, progress, classified_output, georeferenced,
    )


def _resume_classification(
    args, outdir: Path, report_dir: Path, summary: RunSummary, progress: ProgressTracker | None,
    colmap_config: dict, dense_max_image_size: int, dense_num_iterations: int,
    dense_gpu_index: int, classified_output: Path,
) -> None:
    """Continue directly at classification using an existing fused dense workspace."""
    dense_dir = outdir / "dense"
    sparse_txt = dense_dir / "sparse_txt"
    required = (
        (dense_dir / "images", (dense_dir / "images").is_dir()),
        (dense_dir / "sparse", (dense_dir / "sparse").is_dir()),
        (dense_dir / "fused.ply", (dense_dir / "fused.ply").is_file()),
        (dense_dir / "fused.ply.vis", (dense_dir / "fused.ply.vis").is_file()),
        (sparse_txt, sparse_txt.is_dir()),
    )
    missing = [str(path) for path, valid in required if not valid]
    if missing:
        raise ValueError("Cannot resume classification; workspace files are missing: " + ", ".join(missing))
    _require_current_cloud(dense_dir)
    if progress and progress.estimator is None:
        image_list_path = outdir / "image_list.txt"
        num_images = len([line for line in image_list_path.read_text(encoding="utf-8").splitlines() if line.strip()]) if image_list_path.is_file() else 0
        progress.estimator = _build_estimator(
            args, num_images, colmap_config, resume=True, dense_max_image_size=dense_max_image_size,
        )
        global _ACTIVE_PROGRESS
        _ACTIVE_PROGRESS = progress
    _plan_geometry_refinement(progress, _may_be_georeferenced(outdir))
    summary.settings["classification_resumed"] = True
    georeferenced = _resumed_georeference(outdir, sparse_txt, summary)
    _classify_and_finish(
        args, outdir, dense_dir, sparse_txt, report_dir, summary, progress, classified_output, georeferenced,
    )


def _resume_after_control_points(
    args, outdir: Path, report_dir: Path, summary: RunSummary, progress: ProgressTracker | None,
    colmap_config: dict, dense_max_image_size: int, dense_num_iterations: int,
    dense_gpu_index: int, classified_output: Path,
) -> None:
    """Run Phase B without repeating feature extraction, mapping, or undistortion."""
    if progress and progress.estimator is None:
        num_images = _photo_count(outdir) or _model_registered_image_count(outdir / "sparse" / "pre_gcp") or 0
        progress.estimator = _build_estimator(
            args, num_images, colmap_config, resume=True, dense_max_image_size=dense_max_image_size,
        )
        global _ACTIVE_PROGRESS
        _ACTIVE_PROGRESS = progress
    dense_dir = outdir / "dense"
    fusion_config = colmap_config.get("dense_reconstruction", {}).get("fusion", {})
    dense_sparse = dense_dir / "sparse"
    sparse_txt = dense_dir / "sparse_txt"
    images_dir = dense_dir / "images"
    control_points_dir = Path(args.control_points_dir).resolve() if args.control_points_dir else outdir.parent / "control_points"
    if (control_points_dir / "detections.json").is_file() and (outdir / "sparse" / "pre_gcp").is_dir():
        _resume_automatic_control_points(
            args, outdir, report_dir, summary, progress, colmap_config, dense_max_image_size,
            dense_num_iterations, dense_gpu_index, classified_output, control_points_dir,
        )
        return
    missing = [str(path) for path in (dense_sparse, sparse_txt, images_dir) if not path.exists()]
    if missing:
        raise ValueError(
            "Cannot resume after control points; Phase A output is missing: " + ", ".join(missing)
        )
    pristine_sparse = dense_dir / "sparse_pre_gcp"
    pristine_sparse_txt = dense_dir / "sparse_txt_pre_gcp"
    _create_pristine_gcp_backups(dense_sparse, sparse_txt, pristine_sparse, pristine_sparse_txt)
    settings = dict(load_global_config("defaults.yml").get("control_points", {}))
    gps_residuals = None
    gps_georeference = outdir / "georeference.json"
    if gps_georeference.exists():
        try:
            gps_residuals = json.loads(gps_georeference.read_text(encoding="utf-8")).get("residual_m")
        except (OSError, json.JSONDecodeError):
            pass
    if _is_local_crs(args.control_points_crs):
        raise ValueError(LOCAL_CRS_GPS_MESSAGE)
    georeference, report, transform = georeference_from_control_points(
        pristine_sparse_txt, control_points_dir / "control_points.csv", control_points_dir / "observations.json",
        args.control_points_crs, settings, gps_residuals=gps_residuals,
    )
    _clear_stereo_cache(dense_dir)
    _with_times(summary, "start_over", "Dense stereo")
    _with_times(summary, "replaced_from", "dense")
    save_georeference(outdir / "georeference.json", georeference)
    save_control_point_report(report_dir / "control_points_report.json", report)
    transformed_txt = dense_dir / "sparse_txt_gcp"
    transform_text_model(pristine_sparse_txt, transformed_txt, *transform)
    transformed_sparse = dense_dir / "sparse_gcp"
    transformed_sparse.mkdir(parents=True, exist_ok=True)
    colmap = find_colmap_exe(args.colmap_bin)
    run([colmap, "model_converter", "--input_path", str(transformed_txt), "--output_path", str(transformed_sparse), "--output_type", "BIN"], summary=summary, stage="Applying control points")
    for path in transformed_sparse.iterdir():
        if path.is_file():
            unshare(dense_sparse / path.name)
            shutil.copy2(path, dense_sparse / path.name)
    cameras_replaced(outdir)
    shutil.rmtree(transformed_sparse)
    shutil.rmtree(transformed_txt)
    if progress:
        progress.begin("dense_stereo")
        progress.update(62, "Building dense cloud")
    _run_dense_stereo(
        colmap, dense_dir, colmap_config.get("dense_reconstruction", {}), dense_gpu_index,
        dense_num_iterations, dense_max_image_size, summary, capture_type=getattr(args, "capture_type", None),
    )
    dense_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        progress.begin("dense_fusion")
    _fuse_dense(colmap, dense_dir, colmap_config.get("dense_reconstruction", {}), getattr(args, "capture_type", None), summary,
        keep_depth_maps=_needs_depth_maps(args))
    shutil.rmtree(sparse_txt)
    sparse_txt.mkdir(parents=True, exist_ok=True)
    run([colmap, "model_converter", "--input_path", str(dense_sparse), "--output_path", str(sparse_txt), "--output_type", "TXT"], summary=summary, stage="Preparing classification")
    _classify_and_finish(args, outdir, dense_dir, sparse_txt, report_dir, summary, progress, classified_output, True)


def _prepare_detections_for_resume(
    detections_path: Path, observations_path: Path, distorted_model: Path | None = None, undistorted_model: Path | None = None,
) -> None:
    """Expose reviewed detections to the legacy dense-coordinate consumer.

    The original-image detections remain authoritative. This compatibility
    projection lets existing control-point editing projects continue while the
    GCP BA reads the same reviewed entries on the next automatic run.
    """
    detections = load_detections(detections_path)
    if distorted_model is not None and undistorted_model is not None and distorted_model.is_dir() and undistorted_model.is_dir():
        import pycolmap
        populate_undistorted_coordinates(
            pycolmap.Reconstruction(distorted_model), pycolmap.Reconstruction(undistorted_model), detections,
        )
        save_detections(detections_path, detections)
    observations = load_observations(observations_path)
    detected = {
        name: [
            {"image": str(item["image"]), "u": float(item["u_undist"]), "v": float(item["v_undist"])}
            for item in entry.get("observations", []) if item.get("enabled", True)
        ]
        for name, entry in detections.items()
    }
    for name, items in detected.items():
        observations.setdefault(name, items)
    if detected:
        save_observations(observations_path, observations)


def _create_pristine_gcp_backups(
    sparse: Path, sparse_txt: Path, pristine_sparse: Path, pristine_sparse_txt: Path
) -> None:
    """Capture Phase-A model inputs once so revised clicks never double-transform them."""
    if not pristine_sparse.exists():
        _require_replaced_cameras(sparse.parent)
        shutil.copytree(sparse, pristine_sparse)
    if not pristine_sparse_txt.exists():
        shutil.copytree(sparse_txt, pristine_sparse_txt)


def _image_path_map(images_dir: Path) -> dict[str, Path]:
    """Map COLMAP image names (relative POSIX paths, incl. sub-folders) to files; unique bare names as fallback."""
    files = [path for path in images_dir.rglob("*") if path.is_file()]
    mapping = {path.relative_to(images_dir).as_posix(): path for path in files}
    counts: dict[str, int] = {}
    for path in files:
        counts[path.name] = counts.get(path.name, 0) + 1
    for path in files:
        if counts[path.name] == 1:
            mapping.setdefault(path.name, path)
    return mapping


def _resolve_control_points_mode(mode: str, control_points_dir: Path) -> str:
    """Resolve the coordinate-aware default without changing explicit user choices."""
    if mode != "auto":
        return mode
    csv_path = control_points_dir / "control_points.csv"
    if not csv_path.is_file():
        return "none"
    try:
        points = read_control_points(csv_path)
    except (OSError, ValueError) as error:
        print(f"WARNING: Automatic control points skipped: cannot read {csv_path.name}: {error}")
        return "none"
    coordinates = points[["x", "y", "z"]].to_numpy(dtype=float)
    if len(points) >= 3 and np.isfinite(coordinates).all():
        return "automatic"
    print("Automatic control points skipped: at least three points with finite coordinates are required.")
    return "none"


def _evaluate_pre_gcp_checkpoints(
    reconstruction, images_dir: Path, points, control_points_crs: str, georef: dict,
    settings: dict, report_dir: Path, *, prediction_shift: np.ndarray | None = None, gps_height_offset_m: float | None = None,
    rtk: bool = True,
) -> dict | None:
    """Write the unadjusted checkpoint baseline; evaluation errors never stop processing.

    Standard GPS models are metres off before the adjustment, so plausibility and the common-offset agreement use
    the standard-GPS height accuracy instead of the RTK limits.
    """
    try:
        from pyproj import Transformer

        from samcloud.drone.checkpoints import evaluate_checkpoints_model, render_markdown

        scale = float(georef["scale"])
        rotation = np.asarray(georef["rotation"], dtype=float)
        translation = np.asarray(georef["translation"], dtype=float)
        survey = {
            str(row.name): np.asarray([row.x, row.y, row.z], dtype=float)
            for row in points.itertuples(index=False)
        }
        to_survey = Transformer.from_crs("EPSG:4978", control_points_crs, always_xy=True)

        def to_model(coordinates: np.ndarray) -> np.ndarray:
            ecef = coordinates_to_ecef(np.asarray(coordinates, dtype=float), control_points_crs)
            model = (rotation.T @ ((ecef - translation) / scale).T).T
            return model if prediction_shift is None else model + prediction_shift

        def from_model(coordinates: np.ndarray) -> np.ndarray:
            ecef = (scale * (rotation @ np.asarray(coordinates, dtype=float).T)).T + translation
            x, y, z = to_survey.transform(ecef[:, 0], ecef[:, 1], ecef[:, 2])
            return np.column_stack((x, y, z))

        result = evaluate_checkpoints_model(
            reconstruction, survey, _image_path_map(images_dir),
            to_model=to_model, from_model=from_model, settings=settings, out_dir=report_dir,
            max_plausible_m=1.0 if rtk else STANDARD_GPS_CHECKPOINT_TOLERANCE_M,
            bias_tolerance_m=0.5 if rtk else STANDARD_GPS_CHECKPOINT_TOLERANCE_M,
        )
        if "height_bias" in result:
            bias = result["height_bias"]
            print(
                f"Checkpoints: common height offset {bias['height_bias_m']:+.3f} m (measured minus survey, median of "
                f"{len(bias['points_used'])} points, MAD {bias['mad_m']:.3f} m); plausibility judged after removing it."
            )
        if gps_height_offset_m is not None:
            result["gps_height_offset_m"] = gps_height_offset_m
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "checkpoints_pre_gcp.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        (report_dir / "checkpoints_pre_gcp.md").write_text(
            render_markdown(result, "pre_gcp"), encoding="utf-8",
        )
        return result
    except Exception as error:  # checkpoint QA is informative and must not block GCP adjustment
        print(f"WARNING: Pre-GCP checkpoint evaluation failed: {error}")
        return None


def _quick_height_correction(checkpoint_report: Path) -> dict | None:
    """Estimate a safe vertical correction from the pre-GCP checkpoint report.

    Without a detected common height offset the spread limit stays 5 cm (RTK accuracy); with one, the points only
    have to agree within the tolerance that confirmed the offset (residual tilt of a standard-GPS model).
    """
    try:
        from samcloud.drone.height_correction import estimate_height_shift

        bias = json.loads(checkpoint_report.read_text(encoding="utf-8")).get("height_bias")
        estimate = estimate_height_shift(
            checkpoint_report, exclude=("not_found", "implausible", "few_views"),
            min_points=3, max_spread_m=max(0.05, 2.0 * float(bias["tolerance_m"])) if bias else 0.05,
        )
    except Exception as error:  # the optional correction must never stop the pipeline
        print(f"WARNING: Quick height correction was skipped: {error}")
        return None
    if estimate is None:
        return None
    if dataclasses.is_dataclass(estimate):
        result = dataclasses.asdict(estimate)
    elif isinstance(estimate, dict):
        result = dict(estimate)
    else:
        result = {"shift_m": float(estimate)}
    for key in ("height_offset_m", "shift_m", "shift", "height_shift_m"):
        if key in result and np.isfinite(float(result[key])):
            result["height_offset_m"] = float(result[key])
            return result
    print("WARNING: Quick height correction was skipped: no finite height shift was returned.")
    return None


def _apply_quick_height_correction(project_dir: Path, correction: dict | None, georeference_path: Path | None = None) -> bool:
    """Apply the checkpoint-derived height shift only after a failed GCP quality gate.

    ``georeference_path``: the file beside the model; a new alignment never changes the one of the finished project."""
    if not correction or "height_offset_m" not in correction:
        return False
    georeference_path = georeference_path or project_dir / "products" / "georeference.json"
    if not georeference_path.is_file():
        print(f"Skipping quick height correction because {georeference_path} does not exist.")
        return False
    try:
        from samcloud.drone.height_correction import apply_height_shift

        apply_height_shift(project_dir, correction, georeference_path)
        return True
    except Exception as error:  # a failed fallback must leave the pipeline reviewable
        print(f"WARNING: Quick height correction could not be applied: {error}")
        return False


# Mean GPS camera residual above which an RTK request is treated as standard GPS (RTK fits stay in centimetres).
RTK_MAX_CAMERA_RESIDUAL_M = 0.5
# Pre-GCP checkpoint plausibility and common-offset agreement for standard GPS (same as its 5 m height prior).
STANDARD_GPS_CHECKPOINT_TOLERANCE_M = 5.0
# Inlier limit of the checkpoint Helmert start for standard GPS (residual deformation of a GPS-only model).
HELMERT_INLIER_M = 1.0
# Camera positions farther off (heights that jump between two flights) would pull the model away from the control points.
GPS_PRIOR_MAX_RESIDUAL_M = 5.0


def _reject_unusable_gps(gps_ref_path: Path) -> dict | None:
    """Set positions that cannot place the photos aside (``gps_ref_unusable.txt``), so that no later step reads them."""
    if not gps_ref_path.is_file():
        return None
    text = gps_ref_path.read_text(encoding="utf-8")
    problem = unusable_gps(list(read_gps_ref(gps_ref_path).values()) if text.strip() else [])
    if problem is None:
        return None
    os.replace(gps_ref_path, gps_ref_path.with_name("gps_ref_unusable.txt"))
    print("WARNING: The photos contain no GPS; they are aligned without it and the model has no position." if problem["reason"] == "missing" else
          f"WARNING: The GPS of the photos is unusable: {problem['images']} photos share {problem['positions']} positions within "
          f"{problem['spread_m']:.1f} m; they are aligned without it and the model has no position.")
    return problem


def _automatic_control_points(
    model_path: Path, model_txt: Path, images_dir: Path, control_points_dir: Path, control_points_crs: str,
    gps_ref_path: Path, settings: dict, report_path: Path, *, rtk: bool, summary: RunSummary | None = None, search: bool = True,
) -> Path | None:
    """Detect, adjust and transform GPS projects into the GCP-local ENU frame; without GPS from points marked by hand."""
    if not gps_ref_path.is_file():
        return _marked_control_points(
            model_path, images_dir, control_points_dir, control_points_crs, settings, report_path, summary=summary, search=search,
        )
    import pycolmap

    ensure_text_model(model_path, model_txt)

    points = read_control_points(control_points_dir / "control_points.csv")
    georef = fit_enu_to_ecef(model_txt, gps_ref_path, _configured_height_reference())
    scale = float(georef["scale"])
    rotation = np.asarray(georef["rotation"], dtype=float)
    translation = np.asarray(georef["translation"], dtype=float)
    try:
        ecef = coordinates_to_ecef(points[["x", "y", "z"]].to_numpy(dtype=float), control_points_crs)
    except Exception:
        if not _is_local_crs(control_points_crs):
            raise
        print(f"WARNING: {LOCAL_CRS_GPS_MESSAGE}.")
        save_control_point_report(report_path, {"gate": {"passed": False, "reasons": [LOCAL_CRS_GPS_MESSAGE]}, "points": []})
        return None
    references = {
        str(row.name): rotation.T @ ((ecef[index] - translation) / scale)
        for index, (_, row) in enumerate(points.set_index("name").iterrows())
    }
    roles = dict(zip(points["name"].astype(str), points["role"].astype(str), strict=True))
    camera_residual_m = float((georef.get("residual_m") or {}).get("mean", 0.0))
    # A NaN residual means the GPS camera fit is unusable, which is no evidence of RTK accuracy either.
    rtk_ignored = rtk and not camera_residual_m <= RTK_MAX_CAMERA_RESIDUAL_M
    if rtk_ignored:
        reason = (
            "the GPS camera fit is unusable" if not np.isfinite(camera_residual_m)
            else f"the GPS camera positions deviate {camera_residual_m:.2f} m on average from the model"
        )
        print(f"WARNING: RTK was requested, but {reason}; control points use standard-GPS accuracy.")
        rtk = False
    reconstruction = pycolmap.Reconstruction(model_path)
    prediction_references = references
    gps_height_offset_m = prediction_shift = None
    model_to_enu = scale * enu_rotation_at_ecef(ecef.mean(axis=0)) @ rotation
    # RTK search windows are a few decimetres, so smaller constant offsets must move the predictions too.
    gps_height_offset_m = estimate_gps_height_offset(reconstruction, references, model_to_enu, min_offset_m=0.5 if rtk else 5.0)
    if gps_height_offset_m is not None:
        prediction_shift = np.linalg.solve(model_to_enu, [0.0, 0.0, gps_height_offset_m])
        prediction_references = {name: xyz + prediction_shift for name, xyz in references.items()}
    checkpoint_result = _evaluate_pre_gcp_checkpoints(
        reconstruction, images_dir, points, control_points_crs, georef, settings, report_path.parent,
        prediction_shift=prediction_shift, gps_height_offset_m=gps_height_offset_m, rtk=rtk,
    )
    quick_correction = _quick_height_correction(report_path.parent / "checkpoints_pre_gcp.json") if checkpoint_result else None
    if summary is not None and quick_correction is not None:
        summary.settings["quick_correction"] = quick_correction
    paths = _image_path_map(images_dir)
    detections, detection_statistics = automatic_detection(
        reconstruction, prediction_references, roles, paths, settings,
        0.03 if rtk else 3.0, 0.05 if rtk else 5.0,
        existing=load_detections(control_points_dir / "detections.json"),
        seed_triangulations={
            point["name"]: np.asarray(point["model_xyz"], dtype=float)
            for point in (checkpoint_result or {}).get("points", [])
            if point.get("status") == "ok" and point.get("model_xyz") is not None
        },
    )
    if gps_height_offset_m is not None:
        detection_statistics["gps_height_offset_m"] = gps_height_offset_m
    initial_translation = None if prediction_shift is None else -prediction_shift
    height_datum = _height_datum(detections, references, model_to_enu, rtk=rtk)
    height_datum.update(
        rtk_requested=rtk or rtk_ignored, rtk_ignored=rtk_ignored,
        camera_residual_m=camera_residual_m if np.isfinite(camera_residual_m) else None,
    )
    start_enu = height_datum.get("start_enu_m")
    # Start the adjustment at a confirmed datum offset unless it is within RTK accuracy (RTK quick corrections
    # from checkpoints still take precedence in the shared adjustment).
    if start_enu is not None and np.linalg.norm(start_enu) > 0.05:
        initial_translation = -np.linalg.solve(model_to_enu, start_enu)
    helmert, use_pose_priors = None, True
    if not rtk:
        # Standard GPS models are shifted, tilted and scaled against the survey; a height-only start leaves the
        # adjustment metres off. A similarity from the plausible checkpoints replaces it (>= 3 points).
        plausible = {
            point["name"]: np.asarray(point["model_xyz"], dtype=float)
            for point in (checkpoint_result or {}).get("points", [])
            if point.get("status") == "ok" and point.get("model_xyz") is not None
        }
        helmert = robust_helmert(plausible, references, inlier_m=HELMERT_INLIER_M / scale)
        inlier_enu = [model_to_enu @ references[name] for name in (helmert or {}).get("inliers", [])]
        usable, reason = helmert_start_usable(helmert, len(plausible), np.asarray(inlier_enu).reshape(-1, 3)[:, :2], unit_m=scale)
        if helmert is not None and not usable:
            print(f"Helmert start not used ({reason}); keeping the height-only start.")
            height_datum["helmert_rejected"] = {**{k: v for k, v in helmert.items() if k != "matrix"}, "reason": reason}
            helmert = None
        if helmert is None:
            # The predicted windows found too little (height or position far off): points marked by hand, else the whole photos.
            helmert = _helmert_from_marks(reconstruction, points, references, control_points_dir, control_points_crs, scale)
            by_hand = helmert is not None
            found = (helmert, {}) if by_hand else _targets_with_gps(reconstruction, points, references, model_to_enu, paths)
            if found is not None:
                helmert, whole_photo = found
                detections = _detections_from_search(
                    reconstruction, helmert, whole_photo, references, roles, paths, settings, scale,
                    load_detections(control_points_dir / "detections.json"),
                )
                if not camera_residual_m <= GPS_PRIOR_MAX_RESIDUAL_M:
                    use_pose_priors = False
                    print(f"The GPS of the photos contradicts itself by {camera_residual_m:.1f} m; only the control points place the model.")
                height_datum = {**_whole_photo_datum(helmert, references, model_to_enu, by_hand=by_hand), "rtk_requested": rtk or rtk_ignored,
                                "rtk_ignored": rtk_ignored, "camera_residual_m": height_datum["camera_residual_m"]}
        if helmert is not None:
            initial_translation = helmert["matrix"]
            if len(helmert["inliers"]) == 3:
                height_datum["no_check"] = True
                height_datum["message"] += " Nur 3 Passpunkte halten das Modell: ohne Kontrolle."
                print("WARNING: Only 3 control points place the model; without a fourth one there is no check.")
            print(
                f"Helmert start: {len(helmert['inliers'])} checkpoints, scale {helmert['scale']:.5f}, rotation "
                f"{helmert['rotation_deg']:.3f} deg, residual RMS {helmert['rms_m'] * scale:.3f} m"
                + (f", outliers {', '.join(helmert['outliers'])}" if helmert["outliers"] else "") + "."
            )
            height_datum["helmert"] = {key: value for key, value in helmert.items() if key != "matrix"}
            height_datum["start_reason"] = "Helmert-Transformation (7 Parameter) aus den " + (
                "von Hand markierten Passpunkten" if height_datum.get("marked_by_hand") else
                "in den ganzen Bildern gefundenen Passpunkten" if height_datum.get("whole_photo_search") else "plausiblen Checkpoints"
            ) + " als Startwert"
    del reconstruction
    if summary is not None:
        summary.settings["height_datum"] = height_datum
    return _finish_control_point_adjustment(
        model_path, control_points_dir, control_points_crs, settings, report_path,
        detections, detection_statistics, references,
        {str(name): ecef[index] for index, name in enumerate(points["name"].astype(str))},
        [str(name) for name in points.loc[points["role"] == "pass", "name"]],
        rtk=rtk, use_pose_priors=use_pose_priors, quick_correction=quick_correction, ecef_to_model_linear=rotation.T / scale,
        initial_translation=initial_translation, height_datum=height_datum,
        summary=summary,
    )


def _helmert_from_marks(
    reconstruction, points, references: dict[str, np.ndarray], control_points_dir: Path, crs: str, scale: float,
) -> dict | None:
    """Similarity model -> survey from at least three points marked by hand, None without them."""
    marks = {name: {**entry, "proposed": False} for name, entry in load_detections(control_points_dir / "detections.json").items()
             if name in references}
    try:
        seed = seed_from_marks(reconstruction, points, marks, crs, local=_is_local_crs(crs))
    except MarksNeeded:
        return None
    return robust_helmert(seed.marked, references, inlier_m=MARK_FIT_M / scale)


def _targets_with_gps(
    reconstruction, points, references: dict[str, np.ndarray], model_to_enu: np.ndarray, paths: dict[str, Path],
) -> tuple[dict, dict[str, list[dict]]] | None:
    """Similarity model -> survey from targets found in the whole photos; the GPS limits scale, direction and position."""
    survey = {name: model_to_enu @ xyz for name, xyz in references.items()}
    if len(survey) < 3:
        return None
    try:
        candidates = find_candidates(reconstruction, paths)
        metric = [item._replace(xyz=model_to_enu @ item.xyz) for item in candidates]
        solutions = match_metric_candidates(reconstruction, metric, survey, model_to_enu)
    except Exception as error:  # noqa: BLE001 - a help for a run that would go on without it
        print(f"WARNING: The search for targets in the photos failed: {type(error).__name__}: {error}")
        return None
    if not solutions or not solutions[0].safe:
        print("Targets in the whole photos: no arrangement fits the control points clearly" + (
            f" (best: {len(solutions[0].pairs)} of {len(survey)} points, not certain)." if solutions else "."))
        return None
    best = solutions[0]
    print(f"Targets in the whole photos: {len(best.pairs)} of {len(survey)} control points found.")
    # The solution is metric; the adjustment starts in model units, survey = A references.
    inverse = np.linalg.inv(model_to_enu)
    linear = inverse @ best.matrix[:, :3] @ model_to_enu
    size = float(np.cbrt(np.linalg.det(model_to_enu)))
    factor = float(np.cbrt(np.linalg.det(linear)))
    turned = float(np.degrees(np.arccos(np.clip((np.trace(linear / factor) - 1.0) / 2.0, -1.0, 1.0))))
    residuals = {name: value / size for name, value in best.residuals.items()}
    shift = inverse @ best.matrix[:, 3]
    return {
        "matrix": np.column_stack((linear, shift)), "scale": factor, "rotation_deg": turned,
        "translation": [float(value) for value in shift], "inlier_m": max(residuals.values()),
        "inliers": sorted(best.pairs), "outliers": [], "residuals_m": residuals,
        "rms_m": float(np.sqrt(np.mean(np.square(list(residuals.values()))))),
    }, {name: candidates[index].observations for name, index in best.pairs.items()}


def _detections_from_search(
    reconstruction, helmert: dict, found: dict[str, list[dict]], references: dict[str, np.ndarray], roles: dict[str, str],
    paths: dict[str, Path], settings: dict, scale: float, existing: dict[str, dict],
) -> dict[str, dict]:
    """Targets of the whole-photo search; the other points are looked for once more where they now have to be."""
    linear, shift = helmert["matrix"][:, :3], helmert["matrix"][:, 3]
    open_points = {name: np.linalg.solve(linear, xyz - shift) for name, xyz in references.items() if name not in found}
    detections = automatic_detection(
        reconstruction, open_points, roles, paths, settings, MARKED_PREDICTION_STD_M / scale, MARKED_PREDICTION_STD_M / scale,
        existing=existing,
    )[0] if open_points else {}
    result = {}
    for name in references:
        if name not in found:
            result[name] = detections[name]
            xyz = result[name].get("triangulated_model_xyz")
            if xyz is not None and np.linalg.norm(np.asarray(xyz) - open_points[name]) * scale > MARK_FIT_M:
                for item in result[name]["observations"]:
                    item["enabled"] = item["source"] == "manual"
            continue
        old = existing.get(name, {})
        manual = [dict(item) for item in old.get("observations", []) if item.get("source") == "manual"]
        clicked, off = {item["image"] for item in manual}, bool(old.get("disabled_by_reviewer", False))
        result[name] = {
            "role": roles[name], "enabled": not off, "status": "disabled" if off else "needs_review", "disabled_by_reviewer": off,
            "triangulated_model_xyz": None,
            "observations": manual + [dict(item) for item in found[name] if item["image"] not in clicked],
        }
    return result


def _whole_photo_datum(
    helmert: dict, references: dict[str, np.ndarray], model_to_enu: np.ndarray, *, by_hand: bool = False,
) -> dict:
    """Report entry like :func:`_height_datum`: how far the GPS model lay from the control points."""
    linear, shift = helmert["matrix"][:, :3], helmert["matrix"][:, 3]
    offsets = np.asarray([
        model_to_enu @ (np.linalg.solve(linear, references[name] - shift) - references[name]) for name in helmert["inliers"]])
    offset = np.median(offsets, axis=0)
    return {
        "offset_enu_m": [float(value) for value in offset], "height_offset_m": float(offset[2]),
        "height_spread_m": float(np.std(offsets[:, 2])), "inlier_count": len(offsets), "outliers": {}, "start_enu_m": None,
        "whole_photo_search": not by_hand, "marked_by_hand": by_hand,
        "message": (f"{len(offsets)} Passpunkte von Hand markiert." if by_hand else
                    f"Passpunkte in den ganzen Bildern gesucht: {len(offsets)} gefunden.") + f" Eingegebene Passpunkt-Höhen und GPS-Höhen "
                   f"der Bilder weichen um {-offset[2]:+.2f} m ab, die Lage um {float(np.hypot(*offset[:2])):.2f} m – korrigiert, "
                   "Modell auf die Passpunkte eingepasst.",
    }


# Search window around a point predicted from the marked ones (the model may be bent by some decimetres).
MARKED_PREDICTION_STD_M = 0.5


def _search_is_open(report_dir: Path) -> bool:
    try:
        report = json.loads((report_dir / "control_points_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool((report.get("manual_marks") or {}).get("search_open"))


def _marked_control_points(
    model_path: Path, images_dir: Path, control_points_dir: Path, crs: str, settings: dict, report_path: Path,
    *, summary: RunSummary | None = None, search: bool = True,
) -> Path | None:
    """Photos without usable GPS: SAMcloud looks for the control points itself and shows what it found.

    After the user has confirmed the proposal or marked points by hand, these place the model and the usual search and
    adjustment follow. Until then every point waits in ``detections.json`` and the report says what is missing
    (``manual_marks``). Without ``search`` the report only notes that the search is still open (``search_open``): the full
    run does it once the alignment is in its place, so that a stop during the search costs no new alignment.
    """
    import pycolmap

    local = _is_local_crs(crs)
    points = read_control_points(control_points_dir / "control_points.csv")
    detections_path = control_points_dir / "detections.json"
    detections = unmarked_detections(points, load_detections(detections_path))
    reconstruction = pycolmap.Reconstruction(model_path)
    marks = {"reason": None, "names": [], "images": sorted(
        str(reconstruction.image(image_id).name) for image_id in reconstruction.reg_image_ids())}
    proposals = load_proposals(control_points_dir)
    if proposals is not None and proposals.get("key") != proposal_key(points, reconstruction):
        proposals = None  # other photos or coordinates
        apply_solution(detections, None)
    try:
        if proposals is not None and active_solution(proposals) is not None and not proposals.get("confirmed"):
            raise MarksNeeded("unconfirmed")
        seed = seed_from_marks(reconstruction, points, detections, crs, local=local)
    except MarksNeeded as needed:
        if needed.reason == "few" and proposals is None and not search:
            marks["search_open"] = True
        elif needed.reason == "few" and proposals is None:
            save_detections(detections_path, detections)  # valid files, should the search be stopped
            save_control_point_report(report_path, {"gate": {"passed": False, "reasons": ["manual seeds needed"]}, "points": [],
                                                    "manual_marks": {**marks, "reason": "few", "search_open": True}})
            try:
                proposals = propose(reconstruction, points, crs, local=local, image_paths=_image_path_map(images_dir))
            except Exception as error:  # noqa: BLE001 - the search is a help; marking by hand still works
                print(f"WARNING: The search for targets in the photos failed: {type(error).__name__}: {error}")
            else:
                save_proposals(control_points_dir, proposals)
                solution = active_solution(proposals)
                apply_solution(detections, solution)
                if solution is not None:
                    needed = MarksNeeded("unconfirmed")
                    try:  # fills in where every point lies in the photos
                        predict_from_marks(reconstruction, seed_from_marks(reconstruction, points, detections, crs, local=local), detections)
                    except MarksNeeded:
                        pass
        save_detections(detections_path, detections)
        marks.update(reason=needed.reason, names=needed.names)
        save_control_point_report(report_path, {
            "gate": {"passed": False, "reasons": ["manual seeds needed"]}, "points": [], "manual_marks": marks})
        if marks.get("search_open"):
            return None
        print("The photos have no usable GPS; the control points found in the photos wait for confirmation."
              if needed.reason == "unconfirmed" else
              f"The photos have no usable GPS; control points have to be marked by hand ({needed}).")
        return None
    metric = pycolmap.Reconstruction(reconstruction)
    metric.transform(pycolmap.Sim3d(seed.matrix))
    roles = dict(zip(points["name"].astype(str), points["role"].astype(str), strict=True))
    # What the search over the whole photos found stays; only the other points are looked for around their prediction.
    open_references = {name: xyz for name, xyz in seed.references.items() if not detections[name].get("proposed")}
    found, statistics = automatic_detection(
        metric, open_references, roles, _image_path_map(images_dir), settings,
        MARKED_PREDICTION_STD_M, MARKED_PREDICTION_STD_M, existing=detections,
    ) if open_references else ({}, {})
    for name, entry in found.items():
        # Nobody has seen this find: off by more than the model can be bent it is another object.
        xyz = entry.get("triangulated_model_xyz")
        if name not in seed.marked and xyz is not None and np.linalg.norm(np.asarray(xyz) - seed.references[name]) > MARK_FIT_M:
            for item in entry["observations"]:
                item["enabled"] = False
    found = {name: found.get(name, detections[name]) for name in seed.references}
    drop_contradicting_detections(reconstruction, seed, found)
    del reconstruction, metric
    result = _finish_control_point_adjustment(
        model_path, control_points_dir, crs, {**settings, "min_manual_projections": MIN_MARKED_PHOTOS}, report_path,
        found, {**statistics, "marked_points": len(seed.marked)}, seed.references, seed.targets,
        [name for name, role in roles.items() if role == "pass"],
        rtk=False, use_pose_priors=False, local_frame=local, initial_translation=seed.matrix, summary=summary,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    save_control_point_report(report_path, {**report, "manual_marks": marks})
    return result


def _height_datum(
    detections: dict[str, dict], references: dict[str, np.ndarray], model_to_enu: np.ndarray, *, rtk: bool,
) -> dict:
    """Constant survey/GPS offset of the first detections; single deviating pass points become outliers.

    The offset becomes the adjustment start value only when at least four targets agree and it clearly exceeds
    their spread; the horizontal part only when the targets also agree horizontally.
    """
    floor = 0.3 if rtk else 2.0
    threshold_text = f"Ausreisser-Schwelle {floor:.1f} m ({'RTK' if rtk else 'Standard-GPS'})"
    datum = survey_datum_offset(detections, references, model_to_enu, min_outlier_m=floor)
    if datum is None:
        return {
            "outlier_floor_m": floor,
            "message": "Kein gemeinsamer Versatz zwischen Passpunkten und GPS bestimmbar (zu wenige Detektionen).",
        }
    datum["outlier_floor_m"] = floor
    for name, deviation in list(datum["outliers"].items()):
        entry = detections[name]
        if any(item.get("source") == "manual" for item in entry.get("observations", [])):
            # Reviewer override: a point the reviewer marked by hand is never dropped automatically.
            datum["outliers"].pop(name)
            continue
        entry["outlier_reason"] = (
            f"Ausreisser: weicht {deviation:.2f} m vom gemeinsamen Versatz der übrigen Passpunkte ab "
            "– Koordinate oder Erkennung prüfen"
        )
        entry["enabled"], entry["status"], entry["reason"] = False, "needs_review", entry["outlier_reason"]
    offset = datum["height_offset_m"]
    vertical = abs(offset) > max(0.05, 3.0 * datum["height_spread_m"])
    horizontal = float(np.hypot(*datum["offset_enu_m"][:2]))
    if datum["inlier_count"] < 4 or not vertical:
        datum["start_enu_m"] = None
        datum["start_reason"] = (
            f"nur {datum['inlier_count']} übereinstimmende Passpunkte (mind. 4)" if datum["inlier_count"] < 4
            else "Versatz nicht deutlich grösser als die Streuung"
        ) + " – nur im Bericht, nicht als Startwert verwendet"
    else:
        horizontal_ok = horizontal > max(0.05, 3.0 * datum["horizontal_spread_m"])
        datum["start_enu_m"] = [*(datum["offset_enu_m"][:2] if horizontal_ok else [0.0, 0.0]), offset]
        datum["start_reason"] = "Höhe und Lage als Startwert" if horizontal_ok else "nur die Höhe als Startwert (Lage uneinheitlich)"
    if vertical:
        datum["message"] = (
            f"Eingegebene Passpunkt-Höhen und GPS-Höhen der Bilder weichen konstant um {-offset:+.2f} m ab "
            "(Passpunkte minus GPS; z. B. anderes Höhensystem oder Drohne ohne RTK) – korrigiert, "
            "Modell auf die Passpunkte eingepasst."
        )
    else:
        datum["message"] = f"Kein konstanter Höhenversatz erkannt ({offset:+.2f} m)."
    if datum["outliers"]:
        datum["message"] += " Ausreisser: " + ", ".join(sorted(datum["outliers"])) + "."
    datum["message"] += f" {threshold_text}; {datum['start_reason']}."
    print(f"Height datum: {datum['message']}")
    return datum


def _finish_control_point_adjustment(
    model_path: Path, control_points_dir: Path, control_points_crs: str, settings: dict, report_path: Path,
    detections: dict[str, dict], detection_statistics: dict, references: dict[str, np.ndarray],
    ecef_by_name: dict[str, np.ndarray], pass_names: list[str], *, rtk: bool, use_pose_priors: bool,
    local_frame: bool = False, quick_correction: dict | None = None, ecef_to_model_linear: np.ndarray | None = None,
    initial_translation: np.ndarray | None = None, height_datum: dict | None = None,
    summary: RunSummary | None = None,
) -> Path | None:
    """Shared GCP adjustment: BA loop, gate, GCP-local ENU transform, leave-one-out, reports, georeference."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(model_path)
    before = camera_intrinsics(reconstruction)
    pose_priors = None
    database_path = alignment_switch.products_of(model_path.parent) / "database.db"
    if use_pose_priors:
        try:
            ensure_available(database_path)
        except FileNotFoundError:
            pass
        if database_path.is_file():
            with pycolmap.Database.open(database_path) as database:
                pose_priors = database.read_all_pose_priors()
    frame_options = {}
    prior_report = {} if height_datum is None else {"height_datum": height_datum}
    offset_m = quick_correction["height_offset_m"] if quick_correction else 0.0
    if rtk and pose_priors and offset_m and ecef_to_model_linear is not None:
        up_ecef = enu_rotation_at_ecef(np.mean(list(ecef_by_name.values()), axis=0))[2]
        initial_translation = (ecef_to_model_linear @ up_ecef) * offset_m
        prior_report["prior_height_offset_m"] = offset_m
        if summary is not None:
            summary.settings.update(prior_report)
    prior_stddev = 0.05 if rtk else 5.0
    if initial_translation is not None:
        # Start cameras, ties and GPS priors in the frame of the original survey constraints.
        frame_options["initial_translation"] = initial_translation
        if pose_priors:
            pose_priors = pose_priors_in_model_frame(
                reconstruction, pose_priors, fallback_std_xy_m=prior_stddev, fallback_std_z_m=prior_stddev,
            )
            if np.shape(initial_translation) == (3, 4) and not rtk:
                # The GCPs drive a standard-GPS adjustment: camera priors only as tight as the GPS really is.
                centres = {image_id: reconstruction.image(image_id).projection_center() for image_id in reconstruction.reg_image_ids()}
                errors = np.asarray([
                    np.linalg.norm(np.asarray(prior.position) - centres[int(prior.corr_data_id.id)]) for prior in pose_priors
                ])
                kept = errors[errors <= 3.0 * np.median(errors)] if len(errors) else errors
                scale_factor = float(np.cbrt(np.linalg.det(np.asarray(initial_translation)[:, :3])))
                camera_rms = float(np.sqrt(np.mean(kept ** 2))) * scale_factor if len(kept) else 0.0
                prior_stddev = max(5.0, camera_rms)
                prior_report["gps_prior_sigma_m"] = prior_stddev
                print(f"GPS camera prior sigma for the GCP adjustment: {prior_stddev:.2f} m (camera residual RMS {camera_rms:.2f} m).")
                for prior in pose_priors:
                    prior.position_covariance = prior_stddev ** 2 * np.eye(3)
            for prior in pose_priors:
                prior.position = apply_initial_transform(prior.position, initial_translation)
    del reconstruction
    size_before = _camera_spread(model_path)
    if size_before and np.shape(initial_translation) == (3, 4):
        size_before *= float(np.cbrt(np.linalg.det(np.asarray(initial_translation)[:, :3])))
    raw_adjusted = model_path.parent / "gcp_adjusted_raw"
    adjustment: dict[str, object] = {}
    gate: tuple[bool, list[str], dict[str, dict[str, float]]] | None = None
    progress = _ACTIVE_PROGRESS
    estimator = progress.estimator if progress else None
    reporting = estimator and estimator.current and estimator.current.name == "control_points"
    if reporting:
        images = _model_registered_image_count(model_path) or estimator.photos or 1
        points = sum(1 for entry in detections.values() if entry.get("role") == "pass" and entry.get("enabled")
                     and sum(obs.get("enabled", True) for obs in entry["observations"]) >= MIN_MARKED_PHOTOS)
        estimator.set_units("control_points", stage_units("control_points", images=images, points=points))

    def report_round(done: int, total: int) -> None:
        rounds = iteration * total
        checks = points if points >= 4 else 0
        if done == total and not checks:
            return  # The quality gate may still call for another round.
        detail = f"Adjustment round {rounds + min(done + 1, total)}/{rounds + total}"
        progress.report_adjustment(rounds + done, rounds + total + checks, detail)

    def report_check(done: int, total: int) -> None:
        rounds = (iteration + 1) * 2
        progress.report_adjustment(rounds + done, rounds + total, f"Points checked {done}/{total}")

    for iteration in range(int(settings.get("max_gate_iterations", 3))):
        iteration_model = raw_adjusted if iteration == 0 else model_path.parent / f"gcp_adjusted_raw_{iteration + 1}"
        adjustment = run_gcp_bundle_adjustment(
            model_path, iteration_model, detections, references, pose_priors=pose_priors,
            prior_stddev=prior_stddev, **frame_options, **({"progress": report_round} if reporting else {}),
        )
        adjusted = pycolmap.Reconstruction(iteration_model)
        gate = quality_gate(adjusted, detections, references, settings)
        changed = _size_changed(size_before, _camera_spread(iteration_model))
        if changed:
            print(f"WARNING: The control point adjustment was not used: {changed}.")
            gate = (False, [f"adjustment not used: {changed}", *gate[1]], gate[2])
            raw_adjusted = iteration_model
            break
        if gate[0] or iteration + 1 >= int(settings.get("max_gate_iterations", 3)):
            raw_adjusted = iteration_model
            break
    assert gate is not None
    adjusted = pycolmap.Reconstruction(raw_adjusted)
    populate_review_projections(adjusted, detections, references)
    save_detections(control_points_dir / "detections.json", detections)
    missing = sorted(name for name, entry in detections.items() if entry.get("status") == "not_found")
    prior_report["not_found"] = {
        "count": len(missing), "total": len(detections), "names": missing,
        "message": f"{len(missing)} von {len(detections)} Passpunkten nicht gefunden" + (f": {', '.join(missing)}" if missing else ""),
    }
    if summary is not None:
        summary.settings["control_points_not_found"] = prior_report["not_found"]["message"]
    if not gate[0]:
        report = build_control_point_report(detections, gate, before, adjustment["intrinsics"])
        report.update(prior_report)
        report["detection_statistics"] = detection_statistics
        if quick_correction is not None:
            quick_correction = {**quick_correction, "applied": _apply_quick_height_correction(
                alignment_switch.products_of(model_path.parent).parent, quick_correction, model_path.parents[1] / "georeference.json")}
            report["quick_correction"] = quick_correction
            if summary is not None:
                summary.settings["quick_correction"] = quick_correction
        save_control_point_report(report_path, report)
        return None
    enabled_pass = [str(name) for name in pass_names if detections.get(str(name), {}).get("enabled")]
    names = enabled_pass
    if local_frame:
        # Local survey coordinates are the target frame: no ECEF/ENU conversion and no centroid shift.
        target_enu = {name: np.asarray(ecef_by_name[name], dtype=float) for name in names}
    else:
        ecef = np.asarray([ecef_by_name[name] for name in names], dtype=float)
        georeference = gcp_georeference_from_ecef(
            ecef, control_points_crs, {"mean": 0.0, "p95": 0.0, "max": 0.0},
        )
        centroid = np.asarray(georeference["translation"], dtype=float)
        enu_rotation = np.asarray(georeference["rotation"], dtype=float).T
        target_enu = dict(zip(names, (enu_rotation @ (ecef - centroid).T).T, strict=True))
    source = np.asarray([references[name] for name in enabled_pass], dtype=float)
    destination = np.asarray([target_enu[name] for name in enabled_pass], dtype=float)
    local_scale, local_rotation, local_translation, residuals = fit_similarity(source, destination)
    if float(residuals["max"]) >= 0.001:
        raise ValueError(f"GCP-local frame change residual is {residuals['max']:.6f} m, expected below 0.001 m")
    print(f"GCP-local frame change residual: {residuals['max']:.6f} m")
    adjusted.transform(pycolmap.Sim3d(np.column_stack((local_scale * local_rotation, local_translation))))
    local_model = model_path.parent / "gcp_adjusted"
    local_model.mkdir(parents=True, exist_ok=True)
    adjusted.write(local_model)
    _write_final_model(model_path.parent, local_model)
    for name, entry in detections.items():
        if entry["triangulated_model_xyz"] is not None:
            entry["triangulated_model_xyz"] = (local_scale * local_rotation @ np.asarray(entry["triangulated_model_xyz"], dtype=float) + local_translation).tolist()
    local_references = {name: local_scale * local_rotation @ reference + local_translation for name, reference in references.items()}
    local_recon = pycolmap.Reconstruction(local_model)
    final_gate = quality_gate(local_recon, detections, local_references, settings)
    populate_review_projections(local_recon, detections, local_references)
    leave_one_out = leave_one_out_errors(
        model_path, model_path.parent / "gcp_leave_one_out", detections, references,
        pose_priors=pose_priors, prior_stddev=prior_stddev, progress=report_check if reporting else None, **frame_options,
    )
    leave_one_out = {name: None if error is None else float(local_scale) * error for name, error in leave_one_out.items()}
    report = build_control_point_report(detections, final_gate, before, adjustment["intrinsics"], leave_one_out=leave_one_out)
    report.update(prior_report)
    report["detection_statistics"] = detection_statistics
    print("Marker | Error [px] | Projections | Status")
    for point in report["points"]:
        error = point["reprojection_rms_px"]
        error_text = "n/a" if error is None or not np.isfinite(error) else f"{error:.3f}"
        print(f"{point['name']} | {error_text} | {point['projections']} | {point['status']}")
    save_detections(control_points_dir / "detections.json", detections)
    report["residual_m"] = residuals
    if quick_correction is not None:
        report["quick_correction"] = {**quick_correction, "applied": False}
        if summary is not None:
            summary.settings["quick_correction"] = report["quick_correction"]
    if local_frame and final_gate[0]:
        report["crs"] = "LOCAL"
        report["source_frame"] = report["method"] = LOCAL_TAGS_FRAME
    save_control_point_report(report_path, report)
    if not final_gate[0]:
        if quick_correction is not None:
            quick_correction = {**quick_correction, "applied": _apply_quick_height_correction(
                alignment_switch.products_of(model_path.parent).parent, quick_correction, model_path.parents[1] / "georeference.json")}
            report["quick_correction"] = quick_correction
            if summary is not None:
                summary.settings["quick_correction"] = quick_correction
            save_control_point_report(report_path, report)
        return None
    if local_frame:
        # The model already is in the target frame; LOCAL -> LOCAL export needs no georeference.json.
        products = alignment_switch.products_of(model_path.parent)
        if (products.parent / "project.samcloud.yml").is_file():
            for path in model_path.parent.glob("gcp_adjusted_raw*"):
                if path != local_model:
                    remove_generated(path, products)
        return local_model
    save_georeference(
        model_path.parents[1] / "georeference.json",
        gcp_georeference_from_ecef(ecef, control_points_crs, residuals),
    )
    products = alignment_switch.products_of(model_path.parent)
    if (products.parent / "project.samcloud.yml").is_file():
        for path in model_path.parent.glob("gcp_adjusted_raw*"):
            if path != local_model:
                remove_generated(path, products)
    return local_model


def _require_own_folder(folder: Path) -> None:
    """Stop when a folder of the products is a link: a new alignment replaces its content and never does so elsewhere."""
    if folder.exists() and Path(os.path.realpath(folder)) != Path(os.path.realpath(folder.parent)) / folder.name:
        sys.exit(f"Der Ordner {folder} zeigt an einen anderen Ort. Alte Zwischenergebnisse dort werden nicht ersetzt; bitte die Verknüpfung entfernen.\n"
                 f"The folder {folder} points to another place. Old intermediate results there are not replaced; please remove the link.")


def _clear_stereo_cache(dense_dir: Path) -> None:
    """Discard depths/normals because COLMAP may otherwise reuse old geometry, and mark what was made from them as outdated.

    COLMAP does not create sub-folders for images stored in sub-directories, so the
    empty cache folders are recreated with the same structure as ``dense/images``.
    A linked folder is only unlinked: nothing outside of this workspace is touched.
    """
    _require_own_folder(dense_dir)
    _require_own_folder(dense_dir / "stereo")
    dense_dir.mkdir(parents=True, exist_ok=True)
    stereo = dense_dir / "stereo"
    mark_outdated(dense_dir.parent)  # until cameras_replaced: no step may continue with this workspace
    from samcloud.engine.processing_cache import mark_reclassified

    mark_reclassified(dense_dir.parent.parent, "realigned_at")
    images = dense_dir / "images"
    for name in STEREO_MAP_FOLDERS:
        cache = stereo / name
        if cache.is_symlink():
            cache.unlink()
        elif cache.is_junction():
            cache.rmdir()  # removes the junction, not its target
        elif cache.exists():
            shutil.rmtree(cache)  # does not follow links either
        cache.mkdir(parents=True, exist_ok=True)
        if images.is_dir():
            for folder in images.rglob("*"):
                if folder.is_dir():
                    (cache / folder.relative_to(images)).mkdir(parents=True, exist_ok=True)


def _require_current_cloud(dense_dir: Path) -> None:
    """Stop before the old dense cloud is classified with the cameras of a newer alignment."""
    if is_outdated(dense_dir.parent, "dense"):
        sys.exit("Die dichte Punktwolke gehört zu einer älteren Ausrichtung. Bitte zuerst die Tiefenkarten fertig rechnen "
                 "(--resume-dense-stereo) oder die Verarbeitung neu starten.\n"
                 "The dense cloud belongs to an older alignment. Please finish the depth maps first "
                 "(--resume-dense-stereo) or start the processing again.")


def _require_replaced_cameras(dense_dir: Path) -> None:
    """Stop when a run was interrupted while it replaced the undistorted images and cameras: they are neither old nor new."""
    if cameras_unfinished(dense_dir.parent):
        raise ValueError("Die entzerrten Bilder und Kameras wurden nicht fertig ersetzt. Bitte die Verarbeitung neu starten. "
                         "The undistorted images and cameras were not replaced completely. Please start the processing again.")


def _stereo_workspace_image_data(sparse_model: Path) -> tuple[set[str], set[str], dict[str, list[str]]]:
    """Return sparse image names, usable names, and ranked usable MVS source images."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(sparse_model)
    names = {image.image_id: image.name for image in reconstruction.images.values()}
    rotations = {
        image.image_id: np.asarray(image.cam_from_world().rotation.matrix(), dtype=np.float32)
        for image in reconstruction.images.values()
    }
    translations = {
        image.image_id: np.asarray(image.cam_from_world().translation, dtype=np.float32)
        for image in reconstruction.images.values()
    }
    usable_image_ids: set[int] = set()
    for point in reconstruction.points3D.values():
        xyz = np.asarray(point.xyz, dtype=np.float32)
        for element in point.track.elements:
            image_id = element.image_id
            depth = np.dot(rotations[image_id][2], xyz) + translations[image_id][2]
            if np.isfinite(depth) and depth > 0:
                usable_image_ids.add(image_id)

    source_scores: dict[int, dict[int, int]] = {image_id: {} for image_id in usable_image_ids}
    for point in reconstruction.points3D.values():
        xyz = np.asarray(point.xyz, dtype=np.float32)
        visible_ids = [
            element.image_id for element in point.track.elements
            if element.image_id in usable_image_ids
            and np.isfinite(np.dot(rotations[element.image_id][2], xyz) + translations[element.image_id][2])
            and np.dot(rotations[element.image_id][2], xyz) + translations[element.image_id][2] > 0
        ]
        for reference_id in visible_ids:
            scores = source_scores[reference_id]
            for source_id in visible_ids:
                if source_id != reference_id:
                    scores[source_id] = scores.get(source_id, 0) + 1

    ranked_sources = {
        names[reference_id]: [names[source_id] for source_id, _ in sorted(
            scores.items(), key=lambda item: (-item[1], names[item[0]]),
        )]
        for reference_id, scores in source_scores.items()
    }
    return set(names.values()), {names[image_id] for image_id in usable_image_ids}, ranked_sources


def _stereo_images_with_depth_ranges(sparse_model: Path) -> set[str]:
    """Return images for which COLMAP's MVS model can derive a positive depth range."""
    _, usable_names, _ = _stereo_workspace_image_data(sparse_model)
    return usable_names


def _parse_stereo_sources(sources: str) -> tuple[str, int | list[str] | None]:
    """Parse one COLMAP PatchMatch source-image line."""
    values = [value.strip() for value in sources.split(",") if value.strip()]
    if not values:
        return "explicit", []
    if values[0] == "__auto__":
        if len(values) != 2:
            raise ValueError(f"Invalid COLMAP automatic source selector: {sources}")
        try:
            source_count = int(values[1])
        except ValueError as exc:
            raise ValueError(f"Invalid COLMAP automatic source selector: {sources}") from exc
        if source_count < 0:
            raise ValueError(f"Invalid COLMAP automatic source selector: {sources}")
        return "auto", source_count
    if values == ["__all__"]:
        return "all", None
    return "explicit", values


def _filtered_stereo_sources(
    sources: str, reference: str, retained_names: set[str], ranked_sources: dict[str, list[str]],
    convert_automatic: bool,
) -> str | None:
    """Remove unavailable sources and expand automatic selectors when required."""
    mode, value = _parse_stereo_sources(sources)
    if mode == "auto" and not convert_automatic:
        return sources.strip()
    if mode == "auto":
        selected = [
            name for name in ranked_sources.get(reference, []) if name in retained_names and name != reference
        ][:int(value)]
    elif mode == "all":
        selected = sorted(retained_names - {reference})
    else:
        selected = []
        for name in value or []:
            if name in retained_names and name != reference and name not in selected:
                selected.append(name)
    return ", ".join(selected) if selected else None


def _filter_fusion_config(
    fusion_config: Path, retained_names: set[str], ranked_sources: dict[str, list[str]],
    convert_automatic: bool,
) -> None:
    """Filter a standard fusion image list or an optional reference/source configuration."""
    lines = [line.strip() for line in fusion_config.read_text(encoding="utf-8").splitlines() if line.strip()]
    has_source_selectors = any(
        "," in line or line == "__all__" or line.startswith("__auto__") for line in lines[1::2]
    )
    if has_source_selectors and len(lines) % 2 == 0:
        entries = list(zip(lines[::2], lines[1::2]))
        retained = []
        for reference, sources in entries:
            if reference not in retained_names:
                continue
            filtered_sources = _filtered_stereo_sources(
                sources, reference, retained_names, ranked_sources, convert_automatic,
            )
            if filtered_sources is not None:
                retained.append((reference, filtered_sources))
        fusion_config.write_text(
            "".join(f"{reference}\n{sources}\n" for reference, sources in retained), encoding="utf-8",
        )
        return
    fusion_config.write_text(
        "".join(f"{name}\n" for name in lines if name in retained_names), encoding="utf-8",
    )


def _filter_stereo_workspace(dense_dir: Path, without: Collection[str] = ()) -> list[str]:
    """Remove unusable stereo references and sources, and the images ``without`` depth maps, from COLMAP configurations."""
    sparse_model = dense_dir / "sparse"
    patch_config = dense_dir / "stereo" / "patch-match.cfg"
    fusion_config = dense_dir / "stereo" / "fusion.cfg"
    missing = [
        path for path, valid in (
            (sparse_model, sparse_model.is_dir()),
            (patch_config, patch_config.is_file()),
            (fusion_config, fusion_config.is_file()),
        ) if not valid
    ]
    if missing:
        print(
            "WARNING: Dense stereo workspace filtering was skipped because files are missing: "
            + ", ".join(map(str, missing))
        )
        return []

    patch_lines = patch_config.read_text(encoding="utf-8").splitlines()
    nonempty_lines = [line.strip() for line in patch_lines if line.strip() and not line.lstrip().startswith("#")]
    if len(nonempty_lines) % 2:
        raise ValueError(f"Invalid COLMAP patch-match configuration: {patch_config}")
    entries = list(zip(nonempty_lines[::2], nonempty_lines[1::2]))
    sparse_names, usable_names, ranked_sources = _stereo_workspace_image_data(sparse_model)
    unusable_names = sparse_names - usable_names
    usable_names = usable_names - set(without)
    excluded = sorted(sparse_names - usable_names)
    retained = [(name, sources) for name, sources in entries if name in usable_names]
    if not retained:
        raise ValueError("Cannot run dense stereo because no image has a usable sparse depth range")

    retained_names = {name for name, _ in retained}
    convert_automatic = bool(excluded)
    dropped_references: list[str] = []
    while True:
        filtered_entries = []
        newly_dropped = []
        for name, sources in retained:
            if name not in retained_names:
                continue
            filtered_sources = _filtered_stereo_sources(
                sources, name, retained_names, ranked_sources, convert_automatic,
            )
            if filtered_sources is None:
                newly_dropped.append(name)
                continue
            filtered_entries.append((name, filtered_sources))
        if not newly_dropped:
            break
        dropped_references.extend(newly_dropped)
        retained_names.difference_update(newly_dropped)
    if not filtered_entries:
        raise ValueError("Cannot run dense stereo because no image has usable source images")

    for config in (patch_config, fusion_config):
        unshare(config)
    patch_config.write_text(
        "".join(f"{name}\n{sources}\n" for name, sources in filtered_entries), encoding="utf-8",
    )
    retained_names = {name for name, _ in filtered_entries}
    _filter_fusion_config(
        fusion_config, retained_names, ranked_sources, convert_automatic,
    )
    if unusable_names:
        print(
            "Dense stereo excluded images without a usable sparse depth range: "
            + ", ".join(sorted(unusable_names))
        )
    if dropped_references:
        print(
            "Dense stereo excluded references without usable source images: "
            + ", ".join(dropped_references)
        )
    return excluded


STEREO_RETRIES = 3
STEREO_RETRY_PAUSE_S = 30.0
STEREO_SIZE_RECORD = "max_image_size.txt"  # beside the maps: the resolution they are computed with


def _record_stereo_size(dense_dir: Path, size: int) -> None:
    path = dense_dir / "stereo" / STEREO_SIZE_RECORD
    unshare(path)
    path.write_text(f"{size}\n", encoding="utf-8")
STEREO_DISK_RESERVE = 1 << 30
STEREO_MAX_MISSING_SHARE = 0.005  # so few views without a depth map do not cost the run
# How COLMAP ends after an error it did not catch (Windows, MSVC abort, POSIX); a stopped process ends with another code.
COLMAP_CRASH_CODES = frozenset({0xC0000409, 0xC0000409 - 2**32, 3, 134, -6})


def _stereo_map_size(path: Path) -> tuple[int, int] | None:
    """Width and height of a COLMAP map; None unless it holds exactly the values its header (``width&height&channels&``) announces."""
    try:
        with open(path, "rb") as handle:
            header = re.match(rb"(\d+)&(\d+)&(\d+)&", handle.read(64))
            size = os.fstat(handle.fileno()).st_size
    except FileNotFoundError:
        return None
    if header is None:
        return None
    width, height, channels = (int(value) for value in header.groups())
    return (width, height) if size == header.end() + 4 * width * height * channels else None


def _stereo_views(dense_dir: Path) -> list[str]:
    """The reference images of ``patch-match.cfg``."""
    config = dense_dir / "stereo" / "patch-match.cfg"
    if not config.is_file():
        return []
    lines = [line.strip() for line in config.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and not line.startswith("#")][::2]


def _stereo_kinds(dense_config: dict) -> tuple[str, ...]:
    """The maps COLMAP writes per view; the last kind is the final one."""
    return ("photometric", "geometric") if dense_config.get("use_geometric_consistency", True) else ("photometric",)


def _resumed_dense_size(
    dense_config: dict, outdir: Path, capture_type: str | None, *, check_space: bool = False,
) -> tuple[int, str | None]:
    """Resolution of the depth maps a run was started with, so that a workspace never mixes two sizes.

    Known from the record beside the maps, else from the maps themselves, else from the undistorted images, which were
    written at that size. With ``check_space`` the run stops when the maps still missing do not fit on the disk.
    """
    from PIL import Image

    from samcloud.acquisition.preflight import format_gb
    from samcloud.colmap.alignment import dense_size_settings

    dense_dir = outdir / "dense"
    views, images = _stereo_views(dense_dir), {}
    for view in views:
        try:
            with Image.open(dense_dir / "images" / view) as image:
                images[view] = image.size
        except (OSError, ValueError):
            continue
    try:
        size = int((dense_dir / "stereo" / STEREO_SIZE_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        size = None
    done: list[tuple[int, int]] = []  # long side of the image and of its map
    missing: list[tuple[str, int]] = []
    for view in views:
        for kind in _stereo_kinds(dense_config):
            for folder, channels in (("depth_maps", 1), ("normal_maps", 3)):
                found = _stereo_map_size(dense_dir / "stereo" / folder / f"{view}.{kind}.bin")
                if found is None:
                    missing.append((view, channels))
                elif view in images:
                    done.append((max(images[view]), max(found)))
    configured = dense_size_settings(dense_config, capture_type)["max_image_size"]
    if not images or (size is None and not done and configured != "auto"):
        return _dense_size_from_inputs(dense_config, outdir, dense_dir / "images", capture_type)

    def fitting(limit: int) -> int:
        return sum(abs(min(image, limit) - side) <= 1 for image, side in done)  # COLMAP only makes larger images smaller

    longest = max(max(image) for image in images.values())
    if size is None:
        size = max({longest, *(side for image, side in done if side < image - 1)}, key=lambda limit: (fitting(limit), limit))
    if odd := len(done) - fitting(size):
        print(f"WARNING: {odd} of {len(done)} depth and normal maps were computed at another size than {size}px. They stay as they are.")
    if check_space and missing:
        needed = STEREO_DISK_RESERVE
        for view, channels in missing:
            width, height = images.get(view, (longest, longest))
            needed += int(4 * channels * width * height * min(1.0, size / max(width, height)) ** 2)
        free = shutil.disk_usage(outdir).free
        if needed > free:
            sys.exit(
                f"Zu wenig Speicherplatz für die fehlenden Tiefenkarten in {size} px: {format_gb(needed, 'de')} nötig, "
                f"{format_gb(free, 'de')} frei auf {outdir.anchor}. Bitte Platz schaffen und erneut fortsetzen. "
                f"Die fertigen Karten bleiben erhalten, die Auflösung wird nicht verkleinert.\n"
                f"Not enough disk space for the missing depth maps at {size} px: {format_gb(needed, 'en')} needed, "
                f"{format_gb(free, 'en')} free on {outdir.anchor}. Please free some space and resume again. "
                f"The finished maps are kept, the resolution is not reduced."
            )
    return size, (f"Dense size {size}px kept from the run that was started "
                  f"({len(views) * len(_stereo_kinds(dense_config)) * 2 - len(missing)} depth and normal maps are there, {len(missing)} are missing).")


def _open_stereo_maps(dense_dir: Path, kinds: tuple[str, ...]) -> tuple[list[tuple[str, str]], int]:
    """``(view, kind)`` of every depth or normal map still to compute, and the number of views.

    COLMAP takes any existing file for a finished map, so a file cut short is deleted here. Only call while COLMAP is not running.
    """
    views = _stereo_views(dense_dir)
    todo = []
    for view in views:
        for kind in kinds:
            for folder in ("depth_maps", "normal_maps"):
                path = dense_dir / "stereo" / folder / f"{view}.{kind}.bin"
                if _stereo_map_size(path) is not None:
                    continue
                if path.is_file():
                    print(f"WARNING: Incomplete map is computed again: {path}")
                    path.unlink()
                todo.append((view, kind))
    return todo, len(views)


def _run_dense_stereo(
    colmap: str, dense_dir: Path, dense_config: dict, dense_gpu_index: int,
    dense_num_iterations: int, dense_max_image_size: int, summary: RunSummary,
    *, capture_type: str | None = None,
) -> list[str]:
    """Run COLMAP PatchMatch after excluding reference images with no depth range.

    When the GPU memory is full for a moment, COLMAP leaves out that view, computes all others and fails at the very end.
    The same command then computes only what is missing, so it is started again.
    """
    excluded = _filter_stereo_workspace(dense_dir)
    patch_match = dense_profile(dense_config, capture_type)["patch_match"]
    summary.settings["dense_patch_match"] = dict(patch_match)
    kinds = _stereo_kinds(dense_config)
    geometric = len(kinds) == 2
    command = [colmap, "patch_match_stereo", "--workspace_path", str(dense_dir),
               "--PatchMatchStereo.geom_consistency", "1" if geometric else "0",
               "--PatchMatchStereo.gpu_index", str(dense_gpu_index),
               "--PatchMatchStereo.num_iterations", str(dense_num_iterations),
               "--PatchMatchStereo.max_image_size", str(dense_max_image_size),
               *patch_match_arguments(patch_match)]
    if (dense_dir / "stereo").is_dir():
        _record_stereo_size(dense_dir, dense_max_image_size)
    todo, views = _open_stereo_maps(dense_dir, kinds)
    at_start = len(todo)
    for attempt in range(STEREO_RETRIES + 1):
        memory_errors: list[str] = []
        result = run(command, summary=summary, stage="Dense stereo", allow_failure=True,
                     on_line=lambda line: memory_errors.append(line) if "out of memory" in line.lower() else None)
        code = 0 if result is None else result.returncode
        todo, _ = _open_stereo_maps(dense_dir, kinds)
        # only a memory error COLMAP itself ended with, after new maps: a stopped run or another error is not repeated
        repeatable = code in COLMAP_CRASH_CODES and bool(memory_errors) and len(todo) < at_start
        if not (repeatable and todo) or attempt == STEREO_RETRIES:
            break
        print(f"WARNING: The GPU memory was full for a moment: {len(todo)} depth and normal maps of "
              f"{len({view for view, _ in todo})} views are missing. Computing only these again in "
              f"{STEREO_RETRY_PAUSE_S:.0f} s (retry {attempt + 1} of {STEREO_RETRIES}).", flush=True)
        if _ACTIVE_PROGRESS is not None and _ACTIVE_PROGRESS.estimator is not None:
            _ACTIVE_PROGRESS.estimator.repeat_stereo(second_pass=geometric and all(kind == "geometric" for _, kind in todo))
        time.sleep(STEREO_RETRY_PAUSE_S)
    missing = sorted({view for view, kind in todo if kind == kinds[-1]})
    few = len(missing) <= STEREO_MAX_MISSING_SHARE * views
    if code != 0 and not (repeatable and few):
        _command_failed(command, code)
    if missing and few:
        print(f"WARNING: {len(missing)} of {views} views have no depth map and are left out of the dense cloud: "
              + ", ".join(missing), flush=True)
        excluded = _filter_stereo_workspace(dense_dir, missing)
    elif missing:
        print(f"WARNING: {len(missing)} of {views} views have no depth map.", flush=True)
    _with_times(summary, "accept", "Dense stereo")
    return excluded


def _with_times(summary: RunSummary, action: str, *names: str) -> None:
    """Tell the record of the real step times what happens to earlier results (see step_times.py)."""
    times = getattr(summary, "times", None)
    if times is not None:
        getattr(times, action)(*names)


def _count_earlier_parts(progress: ProgressTracker, summary: RunSummary, **stages: str) -> None:
    """The estimate learns the whole time of a step that goes on with the finished parts of an earlier run."""
    times = getattr(summary, "times", None)
    for stage, name in stages.items():
        progress.estimator.earlier[stage] = times.open.get(name) if times is not None else None


def _plane_fill_settings(args) -> dict | None:
    """Settings of the class-confirmed plane fill, or None when it does not run.

    The fill needs SAM's floor/ceiling/wall classes and therefore only runs for
    the indoor class set; outdoor and drone projects are never filled.
    """
    if getattr(args, "class_set", None) != "indoor":
        return None
    dense_config = load_global_config("colmap.yml").get("dense_reconstruction", {})
    settings = dense_profile(dense_config, getattr(args, "capture_type", None))["plane_fill"]
    return settings if bool(settings.get("enabled", False)) else None


def _dense_settings(args) -> dict:
    """Dense settings merged with the profile of this capture type."""
    dense_config = load_global_config("colmap.yml").get("dense_reconstruction", {})
    return dense_profile(dense_config, getattr(args, "capture_type", None))


def _cleaning_settings(args) -> dict | None:
    """Free-space point cleaning of workflow step 6 (all capture types).

    Not needed when surface fusion rebuilds the cloud from the fused field:
    every camera's free space is already carved out there.
    """
    if _fusion_rebuilds_cloud(args):
        return None
    fusion = _surface_fusion_settings(args)
    if fusion is not None and bool(fusion.get("visibility_check", True)):
        return None  # the fusion's GPU visibility check does the same test in seconds
    settings = _dense_settings(args)["point_cleaning"]
    return settings if bool(settings.get("enabled", False)) else None


def _outdoor_depth_settings(args) -> dict | None:
    """``dense_reconstruction.outdoor_depth`` of colmap.yml for outdoor class sets, None while it is off (or indoor).

    Its ``depth_fill`` / ``surface_fusion`` keys override the indoor values for drone and 360 outdoor captures.
    """
    if getattr(args, "class_set", None) == "indoor":
        return None
    block = load_global_config("colmap.yml").get("dense_reconstruction", {}).get("outdoor_depth") or {}
    return block if isinstance(block, dict) and bool(block.get("enabled", False)) else None


def _step6_section(args, name: str) -> dict:
    """Profile settings of a step 6 depth section; outdoor class sets add their ``outdoor_depth`` overrides."""
    settings = dict(_dense_settings(args)[name])
    outdoor = _outdoor_depth_settings(args)
    if outdoor is not None:
        settings.update(outdoor.get(name) or {})
    return settings


def _depth_prior_settings(args) -> dict | None:
    """Resolve the step 6 depth model (indoor; outdoor with ``outdoor_depth``) from global and project usage settings."""
    if getattr(args, "class_set", None) != "indoor" and _outdoor_depth_settings(args) is None:
        return None
    if str(getattr(args, "depth_fill", "1")) != "1":  # Depth-Anything switched off in the project settings
        return None
    from samcloud.colmap.depth_prior import DEFAULTS, resolve_depth_model

    configured = load_global_config("colmap.yml").get("depth_prior", {})
    settings = {**DEFAULTS, **(configured if isinstance(configured, dict) else {})}
    choice = resolve_depth_model(settings, getattr(args, "depth_usage", None), getattr(args, "depth_model", None))
    if choice is None:
        return None
    settings["provider"], settings["model"] = choice
    return settings


def _depth_fill_settings(args) -> dict | None:
    """Depth-Anything point fill of step 6: indoor (outdoor with ``outdoor_depth``), with a depth model.

    Replaced by surface fusion in ``extract`` mode, which fills from the same
    priors but only where they agree with COLMAP.
    """
    if _depth_prior_settings(args) is None or _fusion_rebuilds_cloud(args):
        return None
    settings = _step6_section(args, "depth_fill")
    return settings if bool(settings.get("enabled", False)) else None


def _surface_fusion_settings(args) -> dict | None:
    """TSDF surface fusion of step 6 (indoor; outdoor with ``outdoor_depth``): one surface layer from all depth maps.

    Works with COLMAP depth alone; Depth-Anything (when on) adds depth only
    where it agrees with COLMAP. Switchable per project.
    """
    if str(getattr(args, "surface_fusion", "1")) != "1":
        return None
    if getattr(args, "class_set", None) != "indoor" and _outdoor_depth_settings(args) is None:
        return None
    settings = _step6_section(args, "surface_fusion")
    return settings if bool(settings.get("enabled", False)) else None


def _layer_cleanup_settings(args) -> dict | None:
    """Ghost-layer cleanup of step 6 for outdoor class sets (drone, 360 outdoor); indoor stays unchanged."""
    if getattr(args, "class_set", None) == "indoor":
        return None
    settings = _dense_settings(args)["layer_cleanup"]
    return settings if bool(settings.get("enabled", False)) else None


def _outdoor_units_per_metre(dense_dir: Path) -> float | None:
    """Cloud units per metre of an outdoor run: 1.0 when georeferenced, else the measured scale; None when unknown."""
    outdir = dense_dir.parent
    if can_be_georeferenced(outdir.parent):
        return 1.0
    from samcloud.core.metric_scale import metric_scale_decision

    decision = metric_scale_decision(outdir.parent, use_evidence=True)
    if decision.known_scale:
        return 1.0 if decision.units_per_metre is None else float(decision.units_per_metre)
    # shortcut: an unscaled cloud returns None (cleanup skipped); upgrade by returning an estimated scale
    # (samcloud/core/scale_estimate.py, ESTIMATED flag) here once that module is merged
    return None


def _superpoint_vote_settings(args) -> dict | None:
    """Final geometry-aware semantic vote, enabled only for indoor SAM3 clouds."""
    if getattr(args, "class_set", None) != "indoor":
        return None
    settings = _dense_settings(args)["superpoint_vote"]
    return settings if bool(settings.get("enabled", False)) else None


def _fusion_rebuilds_cloud(args) -> bool:
    settings = _surface_fusion_settings(args)
    return settings is not None and str(settings.get("mode", "extract")) == "extract"


def _needs_depth_maps(args) -> bool:
    """Keep COLMAP's depth maps after fusion when step 6 still reads them."""
    return (
        _cleaning_settings(args) is not None
        or _plane_fill_settings(args) is not None
        or _depth_fill_settings(args) is not None
        or _surface_fusion_settings(args) is not None
    )


def _cloud_units_per_metre(dense_dir: Path) -> float:
    """Cloud units per metre for the layer check: known scale, else from the typical viewing distance."""
    from samcloud.core.metric_scale import metric_scale_decision

    decision = metric_scale_decision(dense_dir.parent.parent)
    if decision.known_scale:
        return float(decision.units_per_metre or 1.0)
    import pycolmap

    reconstruction = pycolmap.Reconstruction(dense_dir / "sparse")
    centres = {image_id: reconstruction.image(image_id).projection_center() for image_id in reconstruction.reg_image_ids()}
    distances = [float(np.linalg.norm(point.xyz - centres[element.image_id]))
                 for point in reconstruction.points3D.values() for element in point.track.elements
                 if element.image_id in centres]
    # shortcut: 3 m median viewing distance, only sets patch and bin size; use a measured scale once one exists here
    return float(np.median(distances)) / 3.0 if distances else 1.0


def _fuse_recordings(colmap: str, dense_dir: Path, fusion: dict, summary: RunSummary) -> bool:
    """Combined projects: fuse with and without every further recording and leave out those that double the walls.

    Returns True when ``fused.ply`` was written from all images of the workspace; False = run the normal fusion.
    """
    outdir = dense_dir.parent
    manifest = load_manifest(outdir)
    if manifest is None:
        return False
    # A run killed during a check fusion leaves a shortened fusion.cfg; patch-match.cfg always lists all usable images.
    config = dense_dir / "stereo" / "fusion.cfg"
    lines = [line.strip() for line in (dense_dir / "stereo" / "patch-match.cfg").read_text(encoding="utf-8").splitlines()]
    original = "".join(f"{name}\n" for name in [line for line in lines if line and not line.startswith("#")][::2])
    config.write_text(original, encoding="utf-8")
    report = capture_sources.load_report(outdir.parent)
    if report is None:
        print("WARNING: reports/capture_sources.json is missing; the recordings are not checked for double point layers.")
        return False
    present = {line.strip() for line in original.splitlines()}
    images_of = {source["id"]: [image["name"] for image in source["images"]] for source in manifest["sources"]}
    for row in report["sources"]:  # decided again when a resumed run still holds the images of a rejected recording
        if row["status"] == "layered" and any(name in present for name in images_of[row["id"]]):
            row.update(status="ok" if row["share"] >= capture_sources.COMPLETE_SHARE else "partial", adopted=True)
    clouds: list[Path] = []

    def fuse(names: set[str], label: str) -> Path:
        cloud = dense_dir / f"fused_check_{label}.ply"
        _filter_fusion_config(config, names, {}, False)
        try:
            run(stereo_fusion_command(colmap, dense_dir, cloud, fusion), summary=summary, stage="Dense fusion")
        finally:
            config.write_text(original, encoding="utf-8")
        clouds.append(cloud)
        return cloud

    try:
        accepted = capture_sources.check_layers(manifest, report, _cloud_units_per_metre(dense_dir), fuse)
        capture_sources.save_report(outdir.parent / "reports", report)
        capture_sources.print_report(report)
        rejected = any(row["status"] == "layered" for row in report["sources"])
        if rejected:
            _drop_recordings(outdir, capture_sources.adopted_image_names(manifest, report))
        if accepted is None or rejected:  # the visibility file counts the images of the reduced model
            return False
        for suffix in ("", ".vis"):
            os.replace(f"{accepted}{suffix}", dense_dir / f"fused.ply{suffix}")
        return True
    finally:
        for cloud in clouds:
            for path in (cloud, Path(f"{cloud}.vis")):
                path.unlink(missing_ok=True)


def _drop_recordings(outdir: Path, names: set[str]) -> None:
    """Take rejected recordings out of the dense workspace and of the final sparse model (viewer, plan, photos)."""
    from samcloud.core.sparse_model import resolve_sparse_model

    dense_dir = outdir / "dense"
    for path in (dense_dir / "sparse").glob("*"):
        unshare(path, keep_content=True)
    capture_sources.keep_images(dense_dir / "sparse", dense_dir / "sparse", names)
    final = resolve_sparse_model(outdir / "sparse")
    if final is not None:
        reduced = outdir / "sparse" / "0_accepted_sharp"
        capture_sources.keep_images(final, reduced, names)
        if final.name == "gcp_adjusted":  # always preferred by resolve_sparse_model
            capture_sources.keep_images(final, final, names)
        else:
            _write_final_model(outdir / "sparse", reduced)
    _filter_stereo_workspace(dense_dir)


def _fuse_dense(
    colmap: str, dense_dir: Path, dense_config: dict, capture_type: str | None, summary: RunSummary,
    *, keep_depth_maps: bool = False,
) -> None:
    """Fuse depth maps, then release the stereo cache unless step 6 still needs it."""
    profile = dense_profile(dense_config, capture_type)
    (dense_dir / FEATURES_RECORD).unlink(missing_ok=True)
    if not _fuse_recordings(colmap, dense_dir, profile["fusion"], summary):
        run(stereo_fusion_command(colmap, dense_dir, dense_dir / "fused.ply", profile["fusion"]),
            summary=summary, stage="Dense fusion")
    copy_features_record(dense_dir.parent / "sparse", dense_dir)
    try:  # remembered for reports/processing_metrics.json: fused.ply is compressed away before the run ends
        from samcloud.report.metrics import ply_vertex_count

        fused_points = ply_vertex_count(dense_dir / "fused.ply")
        if fused_points:
            summary.dense_points_fused = fused_points
    except Exception as error:  # noqa: BLE001 - optional protocol metric
        print(f"WARNING: dense point count not recorded: {error}", flush=True)
    if not keep_depth_maps:
        _release_fusion_cache(dense_dir, summary)


def _labels_arguments(args, dense_dir: Path) -> list[str]:
    """Ask classify.py to keep per-view SAM label rasters.

    Always when a fill step uses them (indoor); otherwise when ``keep_label_rasters`` is on (default,
    all class sets) so the processing cache keeps them for later evidence and audit steps. Without a
    processing cache step 6 removes them again (see ``_refine_after_classification``).
    """
    needed = _plane_fill_settings(args) is not None or _depth_fill_settings(args) is not None
    needed = needed or str(getattr(args, "keep_label_rasters", "1")) == "1"
    return ["--labels-dir", str(dense_dir / "sam_labels")] if needed else []


def _capture_arguments(args) -> list[str]:
    """How the photos were taken decides up to which size they are classified in one piece."""
    return ["--capture-type", str(getattr(args, "capture_type", None) or "")]


def _depth_check_arguments(args) -> list[str]:
    """Normal-aware SAM label refinement for classify.py; nothing is passed while it is off (default)."""
    if str(getattr(args, "depth_check_normals", "0")) != "1":
        return []
    return ["--depth-check-normals", "1",
            "--depth-check-normal-tol", str(float(getattr(args, "depth_check_normal_tol", 25.0)))]


def _estimator_progress(progress: "ProgressTracker | None"):
    if progress is None or progress.estimator is None:
        return None

    def report(done: int, total: int) -> None:
        progress.estimator.update(done, total)
        progress.write()

    return report


def _resolve_units_per_metre(args, dense_dir: Path, classified_raw: Path, fill_settings: dict | None,
                             fusion: dict | None, summary: RunSummary):
    """Set ``units_per_metre`` of depth fill and surface fusion (``auto`` = from the storey height).

    Unscaled indoor projects (no georeference) take floor/ceiling heights against a standard storey;
    georeferenced projects keep 1.0. A number in the config overrides.
    """
    wanted = [item for item in (fill_settings, fusion) if item is not None]
    if not wanted:
        return fill_settings, fusion
    setting = next((item.get("units_per_metre", "auto") for item in wanted), "auto")
    if isinstance(setting, str) and setting.lower() == "auto":
        outdir = dense_dir.parent
        info: dict = {"units_per_metre": 1.0, "source": "georeferenced"}
        metric = None
        if not can_be_georeferenced(outdir.parent):
            # Same decision as the indoor plan (samcloud.core.metric_scale): an AprilTag-scaled or explicitly metric
            # cloud keeps 1.0 instead of the storey-height approximation.
            from samcloud.core.metric_scale import metric_scale_decision

            metric = metric_scale_decision(outdir.parent)
            if metric.known_scale:
                unit = 1.0 if metric.units_per_metre is None else float(metric.units_per_metre)
                info = {"units_per_metre": unit, "source": metric.source}
        if not (can_be_georeferenced(outdir.parent) or (metric is not None and metric.known_scale)):
            try:
                from samcloud.colmap.surface_fusion import derive_units_per_metre
                from samcloud.engine.ply_io import read_vertex_array

                names = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))[args.class_set]
                short = [name.split(",", 1)[0].strip().lower() for name in names]
                ids = {name: short.index(name) + 1 for name in ("floor", "ceiling") if name in short}
                vertex = read_vertex_array(classified_raw)
                info = derive_units_per_metre(np.asarray(vertex["z"], dtype=np.float64), np.asarray(vertex["scalar_class"]),
                                              ids, float(wanted[0].get("nominal_storey_height_m", 2.5)))
            except Exception as error:  # noqa: BLE001 - metric units stay valid
                info = {"units_per_metre": 1.0, "source": "error", "error": str(error)}
        print(f"Project scale: {info['units_per_metre']} units per metre ({info.get('source')}).")
    else:
        info = {"units_per_metre": float(setting), "source": "config"}
    summary.settings["units_per_metre"] = info
    unit = float(info["units_per_metre"])
    fill_settings = None if fill_settings is None else {**fill_settings, "units_per_metre": unit}
    fusion = None if fusion is None else {**fusion, "units_per_metre": unit}
    return fill_settings, fusion


def _profile_units_per_metre(*settings: dict | None) -> float:
    """Resolved storey-height scale of step 6 (1.0 when unknown)."""
    for entry in settings:
        try:
            value = float((entry or {}).get("units_per_metre", 1.0))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 1.0


def _overlay_config_file(name: str, report_dir: Path | None) -> Path | None:
    """Merged copy of ``config/<name>`` when the optional config overlay changes that file, else None."""
    path = Path(effective_config_file(name, report_dir))
    return None if path == CONFIG_DIRECTORY / name else path


def _geometry_config_args(report_dir: Path | None) -> list[str]:
    """``--config`` (and, with an overlay section, ``--class-profiles``) for the geometric refinement subprocess."""
    geometry = _overlay_config_file("geometry.yml", report_dir) or PROJECT_ROOT / "config" / "geometry.yml"
    profiles = _overlay_config_file("class_profiles.yml", report_dir)
    return ["--config", str(geometry), *(["--class-profiles", str(profiles)] if profiles is not None else [])]


def _class_profiles_stage(
    args, stage: str, classified_raw: Path, scores_path: Path, summary: RunSummary, report_dir: Path | None,
    units_per_metre: float, superpoint_settings: dict | None = None,
) -> None:
    """Optional class-profile hook of step 6 (config/class_profiles.yml, indoor section; off by default)."""
    if getattr(args, "class_set", None) != "indoor":
        return
    started_at = time.perf_counter()
    try:
        from samcloud.engine.profiles.hooks import run_indoor_stage

        overlay_profiles = _overlay_config_file(
            "class_profiles.yml", report_dir if report_dir is not None else getattr(summary, "report_dir", None))
        report = run_indoor_stage(
            stage, classified_raw, scores_path, classes_json=getattr(args, "classes_json", None),
            profiles_path=overlay_profiles,
            units_per_metre=units_per_metre, superpoint_settings=superpoint_settings,
            report_dir=report_dir if report_dir is not None else getattr(summary, "report_dir", None),
        )
    except Exception as error:  # noqa: BLE001 - the cloud before this stage remains valid
        print(f"WARNING: Class profiles ({stage}) were skipped: {error}")
        summary.settings[f"class_profiles_{stage}"] = {"enabled": True, "error": str(error)}
        return
    if report is None:
        return
    summary.record_stage(f"Class profiles ({stage})", time.perf_counter() - started_at)
    summary.settings[f"class_profiles_{stage}"] = {
        key: report.get(key) for key in ("mode", "changed_points", "deleted_points", "would_change_points",
                                         "would_delete_points", "relabel_matrix", "messages", "seconds")
        if key in report
    }
    changed = report.get("changed_points", 0) or report.get("would_change_points", 0)
    deleted = report.get("deleted_points", 0) or report.get("would_delete_points", 0)
    print(f"Class profiles ({stage}, {report.get('mode')}): {changed:,} points relabelled, {deleted:,} deleted.")


def _refine_after_classification(
    args, dense_dir: Path, classified_raw: Path, scores_path: Path, summary: RunSummary,
    progress: "ProgressTracker | None" = None, *, report_dir: Path | None = None,
    keep_caches: bool = False, reuse_priors: bool = False,
) -> None:
    """Workflow step 6 "Verbessern & filtern" (before the geometric refinement).

    1. indoor (outdoor with ``outdoor_depth``): depth-model depth priors aligned to COLMAP,
    2. same: fill measurement gaps with prior depth confirmed by several views,
    3. all capture types: remove points that any camera proves to float in free
       space (after the fill, so it also checks every filled point against all
       cameras, not only the fill's neighbouring views),
    4. optional plane grid fill (off by default),
    5. outdoor: remove weak ghost layers stacked parallel to a surface (layer_cleanup.py).
    Afterwards the depth caches, SAM label rasters and priors are released; the geometric depth maps follow after the
    window filter (``_window_filter_stage``).
    """
    from samcloud.colmap.depth_prior import availability, compute_depth_priors, prior_cache_matches, prior_reader
    from samcloud.colmap.plane_fill import load_views
    from samcloud.colmap.point_cleaning import clean_classified_cloud

    if progress:
        progress.update(93, "Improving and filtering")
    try:  # step 6 keeps the score file row-aligned; the fine terms wait in a snapshot (see fine_terms.py)
        args.fine_terms_current = snapshot_fine_terms(classified_raw, scores_path)
    except Exception as error:  # noqa: BLE001 - the classification itself stays valid without fine terms
        args.fine_terms_current = False
        print(f"WARNING: Fine terms could not be set aside for step 6: {error}")
    # full runs and --refine-from-cache already hold the step-5 snapshot; re-snapshotting here would pair the
    # step-5 IDs with whatever instances.json lies next to the cloud (the renumbered final one of an earlier run)
    instance_source = classified_raw.with_name(INSTANCES_SOURCE_NAME)
    if not instance_source.is_file():
        try:
            snapshot_instances(classified_raw, instance_source, class_names=_instance_class_names(args))
        except Exception as error:  # noqa: BLE001 - classifications remain usable without instances
            print(f"WARNING: Instances could not be set aside for step 6: {error}")
    scores = scores_path if scores_path.is_file() else None
    has_depth = (dense_dir / "stereo" / "depth_maps").is_dir()
    views = None
    if has_depth and (dense_dir / "sparse").is_dir():
        try:
            views = load_views(dense_dir / "sparse")
        except Exception as error:  # noqa: BLE001
            print(f"WARNING: Dense views could not be loaded for step 6: {error}")
    priors = None
    prior_settings = _depth_prior_settings(args)
    if prior_settings is not None and views is not None and reuse_priors and prior_cache_matches(dense_dir, prior_settings):
        label = f"{prior_settings.get('provider', 'depth_anything_v2')} ({prior_settings.get('model')})"
        print(f"Reusing the cached {label} depth priors.")
        summary.settings["depth_prior"] = {
            "reused": True,
            "provider": prior_settings.get("provider"),
            "model": prior_settings.get("model"),
            "normals": bool(prior_settings.get("normals", False)),
        }
        priors = prior_reader(dense_dir)
    elif prior_settings is not None and views is not None:
        reason = availability(prior_settings)
        if reason:
            print(f"Depth prior skipped: {reason}")
            summary.settings["depth_prior"] = {
                "skipped": reason,
                "provider": prior_settings.get("provider"),
                "model": prior_settings.get("model"),
            }
        else:
            if progress:
                progress.begin("depth_prior", len(views))
            started_at = time.perf_counter()
            try:
                report = compute_depth_priors(dense_dir, views, prior_settings, progress=_estimator_progress(progress))
            except Exception as error:  # noqa: BLE001 - the run continues without priors
                print(f"WARNING: Depth prior failed: {error}")
                summary.settings["depth_prior"] = {"error": str(error)}
            else:
                summary.record_stage("Depth prior", time.perf_counter() - started_at)
                summary.settings["depth_prior"] = report
                print(f"{report.get('provider', 'depth_anything_v2')} ({report['model']}) aligned "
                      f"{report['aligned_views']} + {report['global_fit_views']} views to COLMAP.")
                priors = prior_reader(dense_dir)
                if not keep_caches and str(getattr(args, "keep_processing_cache", "0")) == "1":
                    from samcloud.engine.processing_cache import save_depth_priors

                    try:
                        save_depth_priors(dense_dir.parent.parent, dense_dir)
                    except (OSError, ValueError) as error:
                        print(f"WARNING: The depth prior cache was not saved: {error}")
    from samcloud.core.gpu_memory import release_cuda_memory

    release_cuda_memory()  # the depth model's cache; with a full GPU Windows pages and the next steps crawl
    labels_dir = dense_dir / "sam_labels"
    fill_settings = _depth_fill_settings(args)
    fusion = _surface_fusion_settings(args)
    fill_settings, fusion = _resolve_units_per_metre(args, dense_dir, classified_raw, fill_settings, fusion, summary)
    mirrors = []
    if views is not None and (fill_settings is not None or fusion is not None):
        from samcloud.colmap.mirror_filter import detect_mirrors
        from samcloud.colmap.surface_fusion import DEFAULTS as FUSION_DEFAULTS

        active_fusion = fusion or FUSION_DEFAULTS
        mirror_settings = {**active_fusion.get("mirror_filter", {}),
                           "depth_edge_filter": active_fusion.get("depth_edge_filter", {}),
                           "units_per_metre": active_fusion.get("units_per_metre", 1.0)}
        # mirrors are an indoor phenomenon (the ring label ids are indoor classes)
        if bool(mirror_settings.get("enabled", True)) and getattr(args, "class_set", None) == "indoor":
            started_at = time.perf_counter()
            try:
                mirrors = detect_mirrors(views, dense_dir / "stereo", dense_dir / "sam_mirror", mirror_settings, labels_dir)
            except Exception as error:  # noqa: BLE001 - depth fill remains available without masks
                print(f"WARNING: Mirror detection was skipped: {error}")
                mirrors = []
            else:
                summary.record_stage("Mirror detection", time.perf_counter() - started_at)
        if fill_settings is not None:
            fill_settings = {**fill_settings, "depth_edge_filter": active_fusion.get("depth_edge_filter", {})}
    _count_points(summary, "classification", classified_raw)
    if fill_settings is not None and views is not None and priors is not None:
        from samcloud.colmap.depth_fill import fill_classified_from_prior

        if progress:
            progress.begin("depth_fill", len(views))
        started_at = time.perf_counter()
        try:
            class_names = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))[args.class_set]
            report = fill_classified_from_prior(
                dense_dir, classified_raw, views, priors, fill_settings, scores_path=scores,
                labels_dir=labels_dir, progress=_estimator_progress(progress), class_names=class_names, mirrors=mirrors,
            )
        except Exception as error:  # noqa: BLE001 - the unfilled classification stays valid
            print(f"WARNING: Depth-Anything fill was skipped: {error}")
            report = {"enabled": True, "added_points": 0, "error": str(error)}
        else:
            summary.record_stage("Depth fill", time.perf_counter() - started_at)
            print(f"Depth-Anything fill added {report.get('added_points', 0):,} points confirmed by several views.")
        summary.settings["depth_fill"] = report
        _count_points(summary, "depth_fill", classified_raw)
    cleaning = _cleaning_settings(args)
    if cleaning is not None and views is not None:
        if progress:
            progress.begin("point_cleaning")
        started_at = time.perf_counter()
        try:
            report = clean_classified_cloud(dense_dir, classified_raw, cleaning, scores_path=scores,
                                            views=views, prior_reader=priors)
        except Exception as error:  # noqa: BLE001 - the uncleaned cloud stays valid
            print(f"WARNING: Point cleaning was skipped: {error}")
            report = {"enabled": True, "removed_points": 0, "error": str(error)}
        else:
            summary.record_stage("Point cleaning", time.perf_counter() - started_at)
            print(f"Point cleaning removed {report.get('removed_points', 0):,} floating points.")
        summary.settings["point_cleaning"] = report
        _count_points(summary, "point_cleaning", classified_raw)
    if fusion is not None and views is not None:
        from samcloud.colmap.surface_fusion import consolidate_classified_cloud

        if progress:
            progress.begin("surface_fusion", len(views))
        started_at = time.perf_counter()
        try:
            class_names = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))[args.class_set]
            report = consolidate_classified_cloud(
                dense_dir, classified_raw, views, priors, fusion, scores_path=scores,
                labels_dir=labels_dir, class_names=class_names, progress=_estimator_progress(progress), mirrors=mirrors,
                evidence_dir=report_dir if report_dir is not None else getattr(summary, "report_dir", None),
            )
        except Exception as error:  # noqa: BLE001 - the unfused cloud stays valid
            print(f"WARNING: Surface fusion was skipped: {error}")
            report = {"enabled": True, "error": str(error)}
        else:
            summary.record_stage("Surface fusion", time.perf_counter() - started_at)
            print(f"Surface fusion moved {report.get('snapped', 0):,} points onto the fused surface, "
                  f"{report.get('final_points', 0):,} points remain.")
        summary.settings["surface_fusion"] = report
        _count_points(summary, "surface_fusion", classified_raw)
    settings = _plane_fill_settings(args)
    if settings is not None and views is not None:
        if progress:
            progress.begin("plane_fill")
        started_at = time.perf_counter()
        try:
            class_names = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))[args.class_set]
            report = fill_classified_cloud(
                dense_dir, classified_raw, labels_dir, class_names, settings,
                scores_path=scores, views=views, prior_reader=priors,
            )
        except Exception as error:  # noqa: BLE001 - the unfilled classification stays valid
            print(f"WARNING: Plane filling was skipped: {error}")
            report = {"enabled": True, "added_points": 0, "error": str(error)}
        else:
            summary.record_stage("Plane filling", time.perf_counter() - started_at)
            print(f"Plane filling added {report.get('added_points', 0):,} points (SAM + plane + free space).")
        summary.settings["plane_fill"] = report
        _count_points(summary, "plane_fill", classified_raw)
    layers = _layer_cleanup_settings(args)
    if layers is not None and Path(classified_raw).is_file():
        from samcloud.colmap.layer_cleanup import clean_layers_classified_cloud

        started_at = time.perf_counter()
        try:
            unit = _outdoor_units_per_metre(dense_dir)
            if unit is None:  # metric gaps (0.12-1 m) mean nothing in an unscaled cloud
                report = {"enabled": True, "removed_points": 0, "skipped": "scale unknown (no georeference, GPS or metric scale)"}
                (dense_dir / "layer_cleanup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            else:
                class_names = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))[args.class_set]
                report = clean_layers_classified_cloud(
                    classified_raw, {**layers, "units_per_metre": unit},
                    scores_path=scores, class_names=class_names, report_path=dense_dir / "layer_cleanup.json",
                )
        except Exception as error:  # noqa: BLE001 - the uncleaned cloud stays valid
            print(f"WARNING: Ghost-layer cleanup was skipped: {error}")
            report = {"enabled": True, "removed_points": 0, "error": str(error)}
        else:
            summary.record_stage("Ghost-layer cleanup", time.perf_counter() - started_at)
            print(f"Ghost-layer cleanup removed {report.get('removed_points', 0):,} points of weak stacked layers.")
        summary.settings["layer_cleanup"] = report
        _count_points(summary, "layer_cleanup", classified_raw)
    superpoint = _superpoint_vote_settings(args)
    profile_units = _profile_units_per_metre(fusion, fill_settings)
    _class_profiles_stage(args, "before_superpoint", classified_raw, scores_path, summary, report_dir,
                          profile_units, superpoint)
    if superpoint is not None:
        from samcloud.colmap.superpoint_vote import vote_classified_cloud

        if progress:
            progress.begin("superpoint_vote")
        started_at = time.perf_counter()
        try:
            class_names = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))[args.class_set]
            report = vote_classified_cloud(
                classified_raw, superpoint, class_names, scores_path=scores,
                report_dir=report_dir or summary.report_dir, progress=print,
            )
        except Exception as error:  # noqa: BLE001 - the pre-vote cloud remains valid
            print(f"WARNING: Superpoint voting was skipped: {error}")
            report = {"enabled": True, "error": str(error)}
        else:
            summary.record_stage("Superpoint voting", time.perf_counter() - started_at)
            print(f"Superpoint voting changed {report.get('changed_points', {}).get('count', 0):,} points.")
        summary.settings["superpoint_vote"] = report
        _count_points(summary, "superpoint_vote", classified_raw)
    _class_profiles_stage(args, "after_superpoint", classified_raw, scores_path, summary, report_dir,
                          profile_units, superpoint)
    # The depth maps and SAM rasters are released immediately below.  Preserve
    # their fused BIM evidence first, independently of keep_processing_cache.
    if getattr(args, "class_set", None) == "indoor":
        started_at = time.perf_counter()
        try:
            from samcloud.bim.depth_evidence import build_depth_product

            if progress:
                progress.update(96, "Writing compact depth evidence")
            report = build_depth_product(dense_dir.parent.parent, dense_dir=dense_dir, classified_path=classified_raw)
        except Exception as error:  # noqa: BLE001 - evidence must never fail the processing run
            print(f"WARNING: Compact depth evidence was skipped: {error}")
            report = {"enabled": True, "written": False, "error": str(error)}
        else:
            summary.record_stage("Depth evidence", time.perf_counter() - started_at)
            if report.get("written"):
                print(f"Compact depth evidence wrote {report.get('points', 0):,} points from {report.get('views_used', 0)} views.")
        summary.settings["depth_evidence"] = report
    if keep_caches:  # running on the processing cache itself: never delete it
        return
    if (dense_dir.parent.parent / "project.samcloud.yml").is_file():
        for generated in (labels_dir, dense_dir / "depth_prior", dense_dir / "depth_normals",
                          *(() if _splat_requested(args) else (dense_dir / "sam_mirror",))):  # else _splat_stage removes it
            if generated.exists():
                remove_generated(generated, dense_dir.parent)
    if _window_filter_settings(args, summary, report_dir) is None:
        _release_fusion_cache(dense_dir, summary)
    else:  # the window filter at the end of step 6 reads the geometric depth maps and releases them
        _release_fusion_cache(dense_dir, summary, keep_geometric_depth=True)
        summary.window_filter_depth = dense_dir


def _attach_fine_terms(args, classified_scores: Path, classified_output: Path, summary: RunSummary) -> None:
    """Write the per-point fine SAM term into the product PLY (property ``fine_term``) and fine_labels.json."""
    source = Path(classified_scores).with_name(SOURCE_NAME)
    if not source.is_file() or not Path(classified_output).is_file():
        return
    if not getattr(args, "fine_terms_current", True):
        return  # left by an earlier run, this classification has no fine terms
    try:
        report = attach_fine_terms(source, classified_output, Path(args.classes_json), args.class_set)
    except Exception as error:  # noqa: BLE001 - the classified cloud stays valid without fine terms
        print(f"WARNING: Fine terms were not written: {error}")
        summary.settings["fine_terms"] = {"enabled": True, "error": str(error)}
        return
    summary.settings["fine_terms"] = {key: value for key, value in report.items() if key != "labels"}
    print(f"Fine terms: {report['labelled_points']:,} of {report['points']:,} points carry a fine term "
          f"({len(report['labels'])} labels, {LABELS_NAME} written next to the PLY).")


def _instance_params(args) -> dict:
    return {
        "min_points": int(args.instance_min_points),
        "attach_radius_m": float(args.instance_attach_radius_m),
    }


def _instance_class_names(args) -> list | None:
    """Class names for instance labels; None when the class list is not available."""
    try:
        names = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))[args.class_set]
    except Exception:  # noqa: BLE001 - labels then fall back to names already in the metadata
        return None
    return list(names) if isinstance(names, list) else None


def _instances_active(args) -> bool:
    """Instance IDs are produced only when enabled and not switched off."""
    return getattr(args, "instances_enabled", "0") == "1" and not bool(getattr(args, "no_instances", False))


def _discard_stale_instances(classified_raw: Path) -> None:
    """A fresh classification invalidates any instance snapshot and result record left by an earlier run."""
    Path(classified_raw).with_name(RESULT_RECORD).unlink(missing_ok=True)
    stale = Path(classified_raw).with_name(INSTANCES_SOURCE_NAME)
    try:
        stale.unlink(missing_ok=True)
    except OSError as error:
        print(f"WARNING: Stale instance snapshot could not be removed: {error}")


def _snapshot_instances_safely(args, classified_raw: Path) -> None:
    """Set the instance IDs aside for step 6; a failure must never abort the classification."""
    if not _instances_active(args):
        return
    try:
        snapshot_instances(classified_raw, Path(classified_raw).with_name(INSTANCES_SOURCE_NAME),
                           class_names=_instance_class_names(args))
    except Exception as error:  # noqa: BLE001 - classifications remain usable without instances
        print(f"WARNING: Instances could not be set aside for step 6: {error}")


def _attach_instances(args, classified_scores: Path, classified_output: Path, summary: RunSummary) -> None:
    """Restore the per-point IDs after step 6 has produced its final point set."""
    if not _instances_active(args):
        return
    source = Path(classified_scores).with_name(INSTANCES_SOURCE_NAME)
    if not source.is_file() or not Path(classified_output).is_file():
        return
    try:
        report = attach_instances(source, classified_output, _instance_params(args))
    except Exception as error:  # noqa: BLE001 - product PLY remains valid without an instance field
        print(f"WARNING: Instances were not written: {error}")
        summary.settings["instances"] = {"enabled": True, "error": str(error)}
        return
    summary.settings["instances"] = {key: value for key, value in report.items() if key != "instances"}
    print(f"Instances: {report.get('count', 0):,} objects, {report.get('points', 0):,} points carry an instance ID.")


def _indoor_cleanup_stage(args, classified_scores: Path, classified_output: Path, summary: RunSummary,
                          report_dir: Path | None) -> None:
    """Optional indoor cleanup chain (stage after_instances; config/class_profiles.yml section indoor_cleanup, on by
    default). Rewrites the product PLY, the score NPZ and instances.json in place; a failure keeps them as they are."""
    if getattr(args, "class_set", None) != "indoor" or not Path(classified_output).is_file():
        return
    started_at = time.perf_counter()
    report_dir = report_dir if report_dir is not None else getattr(summary, "report_dir", None)
    try:
        from samcloud.engine.indoor_cleanup import planes_with_mirrors, run_stage

        units = summary.settings.get("units_per_metre")
        units = float(units.get("units_per_metre", 1.0)) if isinstance(units, dict) else float(units or 1.0)
        scores = Path(classified_scores) if Path(classified_scores).is_file() else None
        instances = Path(classified_output).with_name("instances.json")
        report = run_stage(
            classified_output, scores, instances if instances.is_file() else None,
            planes_with_mirrors(summary.settings.get("surface_fusion")),
            _overlay_config_file("class_profiles.yml", report_dir), report_dir,
            units_per_metre=units, classes_json=getattr(args, "classes_json", None),
            project_dir=_cleanup_project_dir(Path(classified_output)),
        )
    except Exception as error:  # noqa: BLE001 - the product before this stage remains valid
        print(f"WARNING: Indoor cleanup was skipped: {error}")
        summary.settings["indoor_cleanup"] = {"enabled": True, "error": str(error)}
        return
    if report is None:
        return
    summary.record_stage("Indoor cleanup", time.perf_counter() - started_at)
    summary.settings["indoor_cleanup"] = {
        key: report.get(key) for key in ("mode", "changed_points", "deleted_points", "would_change_points",
                                         "would_delete_points", "instances_changed", "relabel_matrix", "levels",
                                         "seconds")
        if key in report
    }
    summary.settings["indoor_cleanup"]["steps"] = [
        {key: entry.get(key) for key in ("step", "enabled", "changed_points", "deleted_points", "seconds", "skipped",
                                         "error") if key in entry}
        for entry in report.get("steps", [])
    ]
    changed = report.get("changed_points", 0) or report.get("would_change_points", 0)
    deleted = report.get("deleted_points", 0) or report.get("would_delete_points", 0)
    print(f"Indoor cleanup ({report.get('mode')}): {changed:,} points relabelled, {deleted:,} deleted.")


def _cleanup_project_dir(classified_output: Path) -> Path | None:
    """The project folder of <project>/products/classified/classified.ply (photo evidence of the instance repair)."""
    for parent in list(Path(classified_output).resolve().parents)[:4]:
        if (parent / "project.samcloud.yml").is_file():
            return parent
    return None


def _lines3d_project_dir(outdir: Path) -> Path:
    """The project folder of a run: the nearest folder (outdir's parent first) with project.samcloud.yml, else the
    parent of a ``products`` output folder, else ``outdir`` itself."""
    outdir = Path(outdir).resolve()
    for candidate in (outdir.parent, outdir, *outdir.parents[1:]):
        if (candidate / "project.samcloud.yml").is_file():
            return candidate
    return outdir.parent if outdir.name.lower() == "products" else outdir


def _lines3d_stage(args, outdir: Path, summary: RunSummary, report_dir: Path | None,
                   classified_output: Path | None = None) -> None:
    """Optional 3D line mapping (config/lines3d.yml, on by default) into <project>/lines3d; a failure only warns."""
    try:
        from samcloud.lines3d.config import load_lines3d_config

        settings = load_lines3d_config(_overlay_config_file("lines3d.yml", report_dir))
    except Exception as error:  # noqa: BLE001 - an unreadable optional config must not stop the run
        print(f"WARNING: 3D line settings could not be read: {error}")
        return
    if not settings.get("enabled"):
        return
    started_at = time.perf_counter()
    try:
        from samcloud.lines3d.cameras import find_dense_workspace
        from samcloud.lines3d.run import run_lines3d

        project_dir = _lines3d_project_dir(outdir)
        dense_dir = None
        for candidate in (Path(outdir) / "dense", project_dir / "processing_cache" / "dense", project_dir / "products" / "dense"):
            try:
                dense_dir = find_dense_workspace(project_dir, candidate)
                break
            except FileNotFoundError:
                continue
        if dense_dir is None:
            raise FileNotFoundError(f"no undistorted dense workspace below {project_dir} or {outdir}")
        cloud = Path(classified_output) if classified_output is not None and Path(classified_output).is_file() else None
        device = "cuda" if str(getattr(args, "gpu", "1")) == "1" else "cpu"
        meta = run_lines3d(project_dir, out_dir=project_dir / "lines3d", config=settings, device=device,
                           dense_dir=dense_dir, cloud_path=cloud)
    except Exception as error:  # noqa: BLE001 - the classified products stay valid
        print(f"WARNING: 3D line mapping was skipped: {error}")
        summary.settings["lines3d"] = {"enabled": True, "error": str(error)}
        return
    summary.record_stage("3D lines", time.perf_counter() - started_at)
    summary.settings["lines3d"] = {"lines": meta.get("counts", {}).get("final"),
                                   "detector": meta.get("detector", {}).get("detector"), "frame_kind": meta.get("frame_kind")}


def _count_points(summary: RunSummary, step: str, cloud: Path) -> None:
    """Points in total and per class after one step of step 6 (``settings.point_counts`` of run_metrics.json): shows in
    which step points vanish without keeping any cloud. A failure never matters."""
    try:
        from samcloud.engine.ply_io import read_vertex_array

        labels = np.asarray(read_vertex_array(cloud)["scalar_class"]).astype(np.int64)
        counts = np.bincount(labels, minlength=1)
        summary.settings.setdefault("point_counts", []).append({
            "step": step, "points": int(len(labels)), "per_class": {str(k): int(counts[k]) for k in np.flatnonzero(counts)}})
    except Exception as error:  # noqa: BLE001 - a counter only
        print(f"Point count after {step} not recorded: {error}")


def _level_fill_stage(args, classified_scores: Path, classified_output: Path, summary: RunSummary,
                      report_dir: Path | None, outdir: Path, dense_dir: Path) -> None:
    """Close holes of the floor and ceiling levels with the depth evidence of this run (config/class_profiles.yml
    section level_fill; indoor). After the indoor cleanup and before the window filter, whose footprint guard rests on
    floor and ceiling points. Cloud and scores change together or not at all; the message says which."""
    if getattr(args, "class_set", None) != "indoor" or not Path(classified_output).is_file():
        return
    evidence = summary.settings.get("depth_evidence")
    if not isinstance(evidence, dict) or not evidence.get("written"):
        return  # evidence of an earlier run may belong to other cameras
    started_at = time.perf_counter()
    report_dir = report_dir if report_dir is not None else getattr(summary, "report_dir", None)
    try:
        from samcloud.engine.level_fill import load_settings, run_stage

        settings = load_settings(_overlay_config_file("class_profiles.yml", report_dir))
        if not settings["enabled"]:
            return
        units = summary.settings.get("units_per_metre")
        units = float(units.get("units_per_metre", 1.0)) if isinstance(units, dict) else float(units or 1.0)
        report = run_stage(classified_output, Path(classified_scores), Path(outdir) / "depth",
                           (summary.settings.get("surface_fusion") or {}).get("planes"), Path(dense_dir) / "sparse",
                           settings, units_per_metre=units, classes_json=getattr(args, "classes_json", None),
                           report_dir=report_dir)
    except Exception as error:  # noqa: BLE001 - optional step
        print(f"WARNING: Level fill failed: {error}")
        summary.settings["level_fill"] = {"enabled": True, "error": str(error)}
        return
    summary.record_stage("Level fill", time.perf_counter() - started_at)
    summary.settings["level_fill"] = {key: report[key] for key in ("mode", "points", "added_points", "would_add_points",
                                                                   "final_points", "levels", "skipped", "seconds")
                                      if key in report}


def _window_filter_stage(args, classified_scores: Path, classified_output: Path, summary: RunSummary,
                         report_dir: Path | None, outdir: Path, dense_dir: Path | None = None) -> None:
    """Optional removal of points seen through windows (config/class_profiles.yml section window_filter, on by
    default; after the indoor cleanup). Rewrites the product PLY and the score NPZ in place; a failure keeps them.
    Afterwards the depth maps step 6 kept for it are released, whatever happened here."""
    try:
        _run_window_filter(args, classified_scores, classified_output, summary, report_dir, outdir, dense_dir)
    finally:
        kept = getattr(summary, "window_filter_depth", None)
        if kept is not None:
            summary.window_filter_depth = None
            _release_fusion_cache(kept, summary)


def _window_filter_settings(args, summary: RunSummary, report_dir: Path | None) -> dict | None:
    """Settings when the window filter will run in this project, else None."""
    if getattr(args, "class_set", None) != "indoor":
        return None
    from samcloud.colmap.window_filter import load_settings

    report_dir = report_dir if report_dir is not None else getattr(summary, "report_dir", None)
    try:
        settings = load_settings(_overlay_config_file("class_profiles.yml", report_dir))
    except Exception:  # noqa: BLE001 - reported by the stage itself, which cannot run then
        return None
    return settings if settings["enabled"] else None


def _run_window_filter(args, classified_scores: Path, classified_output: Path, summary: RunSummary,
                       report_dir: Path | None, outdir: Path, dense_dir: Path | None) -> None:
    if getattr(args, "class_set", None) != "indoor" or not Path(classified_output).is_file():
        return
    started_at = time.perf_counter()
    report_dir = report_dir if report_dir is not None else getattr(summary, "report_dir", None)
    try:
        from samcloud.colmap.window_filter import find_dense_workspace, load_settings, run_stage

        settings = load_settings(_overlay_config_file("class_profiles.yml", report_dir))
        if not settings["enabled"]:
            return
        units = summary.settings.get("units_per_metre")
        units = float(units.get("units_per_metre", 1.0)) if isinstance(units, dict) else float(units or 1.0)
        outdir = Path(outdir)
        dense_dir = find_dense_workspace([dense_dir, outdir / "dense", outdir.parent / "processing_cache" / "dense"])
        report = run_stage(classified_output, Path(classified_scores), dense_dir, settings, units_per_metre=units,
                           classes_json=getattr(args, "classes_json", None), report_dir=report_dir)
    except Exception as error:  # noqa: BLE001 - the product before this stage remains valid
        print(f"WARNING: Window filter was skipped: {error}")
        summary.settings["window_filter"] = {"enabled": True, "error": str(error)}
        return
    if report is None:
        return
    summary.record_stage("Window filter", time.perf_counter() - started_at)
    summary.settings["window_filter"] = {
        key: report.get(key) for key in ("mode", "removed_points", "would_remove_points", "openings", "views_used",
                                         "guarded_points", "points_without_observer", "skipped", "seconds")
        if key in report
    }
    removed = report.get("removed_points", 0) or report.get("would_remove_points", 0)
    extra = f" ({report['skipped']})" if report.get("skipped") else ""
    print(f"Window filter ({report.get('mode')}): {removed:,} points seen through windows removed{extra}.")


def _levelled_local_scale(report_dir: Path | None, classified: Path | None = None) -> tuple[bool, float | None]:
    """(z is up, units per metre or None when the cloud scale is unknown) of an unreferenced model.

    z is up when the panorama model was levelled to gravity (``reports/gravity_alignment.json``). The scale is known with an
    explicit project setting, metric evidence (``samcloud.core.metric_scale``; AprilTag, DXF scale) or, last, an ESTIMATE
    from camera height and object sizes (``samcloud.core.scale_estimate``, written to ``reports/scale_estimate.json``)."""
    if report_dir is None or not (Path(report_dir) / "gravity_alignment.json").is_file():
        return False, None
    from samcloud.core.metric_scale import metric_scale_decision
    from samcloud.core.scale_estimate import ensure_estimate

    project = Path(report_dir).parent
    ensure_estimate(project, classified=classified)
    decision = metric_scale_decision(project, use_evidence=True, with_estimate=True)
    if not decision.known_scale:
        return True, None
    return True, 1.0 if decision.units_per_metre is None else float(decision.units_per_metre)


def _geometry_refinement_possible(report_dir: Path | None, georeferenced: bool, classified: Path | None = None,
                                  class_set: str | None = "outdoor") -> float | None:
    """Units per metre for the geometric refinement (``geometry.yml``, thresholds in metres; the refinement converts with
    ``--units-per-metre``): 1.0 when georeferenced, the known / estimated scale of a gravity-levelled model, else ``None``
    (no refinement: the thresholds would be applied to an unknown unit). An unreferenced model is refined for the
    ``outdoor`` class set only; indoor projects keep skipping it (no new behaviour)."""
    if georeferenced:
        return 1.0
    if class_set != "outdoor":
        return None
    if classified is not None:
        _ensure_if_compressed(classified)  # the refinement needs it anyway; the scale estimate reads its labels
    levelled, units = _levelled_local_scale(report_dir, classified)
    return units if levelled else None


def _class_refine_stage(args, classified_scores: Path, classified_output: Path, summary: RunSummary,
                        report_dir: Path | None, georeferenced: bool = True) -> None:
    """Optional class refinement rules (config/class_refine.yml; samcloud/engine/class_refine): relabel-only rules
    for vegetation, ground, roofs, facades, spikes and islands (outdoor) or floor objects, orientation and islands
    (indoor). Runs last on the final product; a failure keeps the product as it is. Outdoor runs all rules with a z-up
    cloud of known or estimated scale (georeferenced or gravity-levelled panorama); an unreferenced model without a known
    vertical or scale runs only the road paint rule (it fits its own ground plane)."""
    class_set = getattr(args, "class_set", None)
    if class_set not in ("outdoor", "indoor") or not Path(classified_output).is_file():
        return
    report_dir = report_dir if report_dir is not None else getattr(summary, "report_dir", None)
    local_outdoor = class_set == "outdoor" and not georeferenced
    # z is up when georeferenced or when the panorama model was levelled to gravity (reports/gravity_alignment.json)
    levelled, local_units = _levelled_local_scale(report_dir, classified_output) if local_outdoor else (False, None)
    paint_only = local_outdoor and local_units is None
    started_at = time.perf_counter()
    try:
        from samcloud.engine.class_refine import load_settings, run_stage

        settings = _overlay_config_file("class_refine.yml", report_dir)
        if paint_only:
            # Height rules need a known vertical and metres. Only the paint rule can estimate its own ground plane.
            settings = load_settings(settings)
            outdoor = settings["outdoor"]
            paint = outdoor["rules"].get("road_markings", {})
            outdoor["rules"] = {"road_markings": {**paint, "local_frame": True}}
        if class_set == "indoor" or paint_only:
            units = summary.settings.get("units_per_metre")
        else:
            units = None if georeferenced else local_units
        units = float(units.get("units_per_metre", 1.0)) if isinstance(units, dict) else float(units or 1.0)
        report = run_stage(classified_output, Path(classified_scores), class_set,
                           settings, report_dir, units_per_metre=units,
                           classes_json=getattr(args, "classes_json", None), engine=_classification_engine(args))
    except Exception as error:  # noqa: BLE001 - the product before this stage remains valid
        print(f"WARNING: Class refinement was skipped: {error}")
        summary.settings["class_refine"] = {"enabled": True, "error": str(error)}
        return
    if report is None:
        return
    if paint_only and not (report.get("changed_points") or report.get("would_change_points")):
        summary.settings["class_refine"] = {"skipped": "scale unknown" if levelled else "not georeferenced",
                                            "rules": report["rules"]}
        return
    summary.record_stage("Class refinement", time.perf_counter() - started_at)
    summary.settings["class_refine"] = {
        "mode": report.get("mode"), "changed_points": report.get("changed_points"),
        "would_change_points": report.get("would_change_points"), "seconds": report.get("seconds"),
        "rules": [{key: entry.get(key) for key in ("rule", "enabled", "changed_points", "skipped", "error", "seconds")
                   if key in entry} for entry in report.get("rules", [])],
    }
    changed = report.get("changed_points", 0) or report.get("would_change_points", 0)
    print(f"Class refinement ({report.get('mode')}): {changed:,} points relabelled.")


def _cache_after_sam(args, dense_dir: Path, classified_raw: Path, classified_scores: Path) -> None:
    """Keep the SAM result and dense workspace when the project wants a processing cache."""
    if str(getattr(args, "keep_processing_cache", "0")) != "1":
        return
    from samcloud.engine.processing_cache import save_after_sam

    try:
        manifest = save_after_sam(
            dense_dir.parent.parent, dense_dir, classified_raw, classified_scores,
            class_set=args.class_set, capture_type=getattr(args, "capture_type", None),
        )
    except OSError as error:
        print(f"WARNING: Processing cache was not saved: {error}")
    else:
        print(f"Processing cache saved for step 6 re-runs: {manifest['files']}")


def _refine_from_cache(
    args, outdir: Path, report_dir: Path, summary: RunSummary, progress: "ProgressTracker | None",
    classified_output: Path,
) -> None:
    """Re-run workflow step 6 from the processing cache (no COLMAP, no SAM)."""
    from samcloud.engine.processing_cache import (
        INSTANCES_SOURCE, SAM_CLOUD, SAM_SCORES, cache_directory, load_manifest, stale_cache_reason,
    )

    project_directory = outdir.parent
    manifest = load_manifest(project_directory)
    if manifest is None:
        sys.exit("No usable processing cache: enable 'Allow fast re-runs of improve & filter later' and process the project once.")
    if manifest.get("class_set") != args.class_set:
        sys.exit(f"The processing cache was made with class set {manifest.get('class_set')}, not {args.class_set}.")
    stale = stale_cache_reason(project_directory)
    if stale:
        sys.exit(stale)
    cache = cache_directory(project_directory)
    dense_dir = cache / "dense"
    geometry_enabled = args.geometry_refinement == "1"
    classified_raw = classified_output.with_name("classified_raw.ply") if geometry_enabled else classified_output
    classified_scores = classified_output.parent / "classified_scores.npz"
    classified_output.parent.mkdir(parents=True, exist_ok=True)
    classified_output.with_name(RESULT_RECORD).unlink(missing_ok=True)
    forget_finished_cloud(outdir)
    shutil.copy2(cache / SAM_CLOUD, classified_raw)
    if (cache / SAM_SCORES).is_file():
        shutil.copy2(cache / SAM_SCORES, classified_scores)
    elif classified_scores.exists():
        classified_scores.unlink()
    if (cache / INSTANCES_SOURCE).is_file():
        shutil.copy2(cache / INSTANCES_SOURCE, classified_scores.with_name(INSTANCES_SOURCE))
    else:  # a snapshot left by an earlier run belongs to another point set
        classified_scores.with_name(INSTANCES_SOURCE).unlink(missing_ok=True)
    views = int(manifest.get("files", {}).get("images", 0)) or 1
    if progress:
        plan = []
        if _depth_prior_settings(args) is not None and not manifest.get("depth_prior"):
            plan.append(("depth_prior", views))
        if _depth_fill_settings(args) is not None:
            plan.append(("depth_fill", views))
        if _cleaning_settings(args) is not None:
            plan.append(("point_cleaning", views))
        if _surface_fusion_settings(args) is not None:
            plan.append(("surface_fusion", views))
        if _plane_fill_settings(args) is not None:
            plan.append(("plane_fill", views))
        if _superpoint_vote_settings(args) is not None:
            plan.append(("superpoint_vote", views))
        if geometry_enabled:
            plan.append(("geometry_refinement", views))
        if _splat_planned(args, same_cloud=True):
            plan.append(("splat", _photo_count(outdir) or views))
        progress.estimator = ProgressEstimator(
            plan, RateStore(PROJECT_ROOT / "projects" / ".samcloud_stage_rates.json",
                            profile=getattr(args, "capture_type", None),
                            depth_provider=(_depth_prior_settings(args) or {}).get("provider")),
        )
        global _ACTIVE_PROGRESS
        _ACTIVE_PROGRESS = progress
    _plan_geometry_refinement(progress, _is_georeferenced(outdir))
    summary.settings["refined_from_cache"] = manifest.get("created_at")
    _with_times(summary, "replaced_from", "refinement")
    print(f"Re-running step 6 from the processing cache of {manifest.get('created_at')}.")
    _refine_after_classification(args, dense_dir, classified_raw, classified_scores, summary, progress,
                                 report_dir=report_dir, keep_caches=True, reuse_priors=True)
    georeferenced = _is_georeferenced(outdir)
    _finish_classification(args, outdir, report_dir, summary, progress, classified_raw, classified_scores,
                           classified_output, georeferenced, dense_dir=dense_dir)


def _classification_engine(args) -> str:
    """2D model for classify.py: FlurSeg only for the outdoor class set, SAM3 otherwise."""
    engine = getattr(args, "classification_engine", "sam3") or "sam3"
    return engine if engine == "flurseg" and getattr(args, "class_set", None) == "outdoor" else "sam3"


def _writes_scores(args) -> bool:
    """Whether classify.py writes weighted-vote confidence scores (SegEarth-OV3 voting or FlurSeg)."""
    return args.classification_mode == "segearth_ov3" or _classification_engine(args) == "flurseg"


def _instance_arguments(args) -> list[str]:
    """Forward the instance configuration to the standalone classifier CLI."""
    values = [
        "--instances-enabled", "0" if args.no_instances else "1" if args.instances_enabled == "1" else "0",
        "--instance-query-threshold", str(args.instance_query_threshold),
        "--instance-mask-threshold", str(args.instance_mask_threshold),
        "--instance-min-mask-pixels", str(args.instance_min_mask_pixels),
        "--instance-merge-overlap", str(args.instance_merge_overlap),
        "--instance-min-shared-points", str(args.instance_min_shared_points),
        "--instance-min-views", str(args.instance_min_views),
        "--instance-min-points", str(args.instance_min_points),
        "--instance-split-radius-m", str(args.instance_split_radius_m),
        "--instance-debug-ply", "1" if args.instance_debug_ply == "1" else "0",
    ]
    return [*values, *( ["--no-instances"] if args.no_instances else [])]


RECLASSIFY_RESERVE_BYTES = 5 * 1024 ** 3  # working space for SAM rasters and depth priors next to copied inputs


def _reclassify_project(
    args, outdir: Path, report_dir: Path, summary: RunSummary, progress: "ProgressTracker | None",
    classified_output: Path,
) -> None:
    """Re-run only classification and step 6 on the project's finished dense cloud.

    Uses the kept classification inputs (fused.ply, fused.ply.vis, dense/sparse;
    zstd-compressed after compaction). When the undistorted images were released,
    they are recreated from the input photos with COLMAP's image_undistorter at
    the resolution of the dense cameras, so every engine sees exactly the same
    views and points. Depth maps are not recomputed: the per-view depth check and
    the indoor depth steps are skipped when they are gone.
    """
    import pycolmap

    from samcloud.core.sparse_model import resolve_sparse_model

    dense_dir = outdir / "dense"
    cache_dense = outdir.parent / "processing_cache" / "dense"
    _require_current_cloud(dense_dir)
    staged = not (dense_dir / "fused.ply").exists() and (cache_dense / "fused.ply").is_file()
    if staged:
        from samcloud.engine.processing_cache import cache_realigned, stale_cache_reason

        if cache_realigned(outdir.parent):
            sys.exit(stale_cache_reason(outdir.parent))
        dense_dir = _stage_reclassify_cache(cache_dense)
        copy_features_record(cache_dense, dense_dir)
        print(f"Reclassifying from the processing cache; staging folder: {dense_dir.parent}")
    for name in ("fused.ply", "fused.ply.vis"):
        _ensure_if_compressed(dense_dir / name)
    missing = [str(path) for path in (dense_dir / "fused.ply", dense_dir / "fused.ply.vis", dense_dir / "sparse")
               if not path.exists()]
    if missing:
        raise ValueError("Cannot reclassify; the dense cloud was not kept (storage option "
                         "keep_classification_inputs): " + ", ".join(missing))
    if progress:
        progress.update(87, "Preparing images for reclassification")
    images_dir = dense_dir / "images"
    if not images_dir.is_dir() or not any(images_dir.iterdir()):
        source_images = Path(args.images).resolve() if args.images else (
            Path(args.panorama_workdir).resolve() / "cubemap" if args.panorama_workdir else None)
        if source_images is None or not source_images.is_dir():
            raise ValueError(f"Cannot reclassify; the input image folder is missing: {source_images}")
        input_model = resolve_sparse_model(outdir / "sparse")
        if input_model is None:
            raise ValueError(f"Cannot reclassify; no sparse model found in {outdir / 'sparse'}")
        dense_cameras = pycolmap.Reconstruction(str(dense_dir / "sparse")).cameras
        max_size = max(max(int(camera.width), int(camera.height)) for camera in dense_cameras.values())
        workspace = dense_dir / "_reclassify_undistort"
        if workspace.exists():
            remove_generated(workspace, outdir)
        command = [find_colmap_exe(args.colmap_bin), "image_undistorter", "--image_path", str(source_images),
                   "--input_path", str(input_model), "--output_path", str(workspace), "--output_type", "COLMAP",
                   "--max_image_size", str(max_size)]
        if (outdir / "image_list.txt").is_file():
            command.extend(["--image_list_path", str(outdir / "image_list.txt")])
        run(command, summary=summary, stage="Preparing images for reclassification")
        new_cameras = pycolmap.Reconstruction(str(workspace / "sparse")).cameras
        for camera_id, camera in dense_cameras.items():
            other = new_cameras[camera_id] if camera_id in new_cameras else None
            if other is None or (other.width, other.height) != (camera.width, camera.height) or not np.allclose(
                    np.asarray(other.params), np.asarray(camera.params), rtol=1e-4, atol=1e-3):
                raise ValueError(f"Recreated undistorted camera {camera_id} does not match the dense cloud camera; "
                                 "the photos or the sparse model changed since the dense cloud was built")
        if images_dir.exists():
            remove_generated(images_dir, outdir)
        shutil.move(str(workspace / "images"), str(images_dir))
        remove_generated(workspace, outdir)
    sparse_txt = ensure_text_model(dense_dir / "sparse", dense_dir / "sparse_txt")
    georeferenced = _is_georeferenced(outdir)
    if not georeferenced and (outdir / "gps_ref.txt").is_file():
        try:
            _write_camera_centre_georeference(sparse_txt, outdir / "gps_ref.txt", outdir / "georeference.json")
            georeferenced = True
        except Exception as error:  # noqa: BLE001
            print(f"WARNING: Could not create GPS georeference: {error}")
    summary.settings["reclassified"] = True
    _classify_and_finish(
        args, outdir, dense_dir, sparse_txt, report_dir, summary, progress, classified_output, georeferenced,
        cache_after_sam=False, keep_caches=staged,
    )


def _stage_reclassify_cache(cache_dense: Path) -> Path:
    """Create a disposable read-only-input staging workspace from a processing cache.

    The workspace is a sibling of ``processing_cache`` in the project. It is thus on the volume of the cache, where
    hard links work, and step 6 finds the project (metric scale, depth product) two levels above it exactly as when it
    runs on the cache. The cached files are only linked as inputs. Files step 6 may produce are deliberately omitted,
    so SAM and refinement never modify the cache copy. When a link is impossible the file is copied, but only after a
    check that all copies and the step 6 output fit.
    """
    cache_dense = Path(cache_dense)
    staging_base = cache_dense.parent.parent
    # ``tempfile.mkdtemp`` can create an ACL-isolated directory under the
    # Windows service account. Make the unique directory directly instead.
    staging_root = staging_base / f"reclassify_staging_{uuid.uuid4().hex}"
    staging_root.mkdir()
    staging = staging_root / "dense"
    mutable_trees = {"sam_labels", "sam_mirror", "depth_prior", "depth_normals"}
    # Step 6 writes reports beside the read-only dense inputs. Do not stage
    # report files as hard links: replacing or truncating one must never alter
    # the cache inode.
    mutable_files = {"surface_fusion.json", "depth_prior.json", "depth_fill.json", "point_cleaning.json", "plane_fill.json",
                     "layer_cleanup.json"}
    unlinked: list[tuple[Path, Path]] = []
    for source in cache_dense.rglob("*"):
        relative = source.relative_to(cache_dense)
        if relative.parts and relative.parts[0] in mutable_trees:
            continue
        if source.is_file() and source.name not in mutable_files and source.suffix.lower() != ".json":
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                unlinked.append((source, target))
    if unlinked:
        needed = sum(source.stat().st_size for source, _target in unlinked) + RECLASSIFY_RESERVE_BYTES
        free = shutil.disk_usage(staging_base).free
        if needed > free:
            raise ValueError(
                f"Cannot reclassify; {len(unlinked)} cached files cannot be hard-linked into {staging_root} and "
                f"copying them needs {needed / 1024 ** 3:.1f} GB (including working space), but only "
                f"{free / 1024 ** 3:.1f} GB are free. Free some space on that drive or keep the processing cache "
                "on the drive of the project."
            )
        for source, target in unlinked:
            shutil.copy2(source, target)
    return staging


def _classify_and_finish(
    args, outdir: Path, dense_dir: Path, dense_sparse_txt: Path, report_dir: Path,
    summary: RunSummary, progress: ProgressTracker | None, classified_output: Path, georeferenced: bool,
    *, cache_after_sam: bool = True, keep_caches: bool = False,
) -> None:
    """Run the unchanged classification, refinement, and optional export tail."""
    forget_finished_cloud(outdir)
    _with_times(summary, "replaced_from", "classification")
    clear_outdated(outdir, "dense")  # cloud and text cameras are both there now
    _plan_geometry_refinement(progress, georeferenced)
    classify_script = Path(__file__).resolve().parent / "classify.py"
    geometry_enabled = args.geometry_refinement == "1"
    classified_raw = classified_output.with_name("classified_raw.ply") if geometry_enabled else classified_output
    classified_scores = classified_output.parent / "classified_scores.npz"
    classified_output.parent.mkdir(parents=True, exist_ok=True)
    _ensure_if_compressed(dense_dir / "fused.ply")
    _ensure_if_compressed(dense_dir / "fused.ply.vis")
    if progress:
        progress.begin("classification")
    classify_command = [sys.executable, str(classify_script), "--dense-dir", str(dense_dir),
        "--images-dir", str(dense_dir / "images"), "--model-dir", str(dense_sparse_txt),
        "--classes-json", str(args.classes_json), "--class-set", args.class_set,
        "--min-votes", str(args.min_votes), "--tile-size", str(args.sam_tile_size),
        "--tile-min-overlap", str(args.sam_tile_min_overlap), "--mode", args.classification_mode,
        "--engine", _classification_engine(args),
        "--background-threshold", str(args.background_threshold), "--query-threshold", str(args.query_threshold),
        "--summary-file", str(report_dir / "classification_summary.json"), "--out", str(classified_raw),
        *_labels_arguments(args, dense_dir), *_instance_arguments(args), *_depth_check_arguments(args), *_capture_arguments(args)]
    if args.threshold_sweep:
        classify_command.extend(["--threshold-sweep", args.threshold_sweep])
    if _writes_scores(args):
        classify_command.extend(["--scores-out", str(classified_scores)])
    if args.progress_file:
        classify_command.extend(["--progress-file", str(Path(args.progress_file).with_name("classification_progress.json"))])
    _discard_stale_instances(classified_raw)
    if not _writes_scores(args) and classified_scores.is_file():  # of an earlier run, its rows are other points
        os.replace(classified_scores, classified_scores.with_name("classified_scores_previous.npz"))
    run(classify_command, summary=summary, stage="SAM3 classification")
    _classify_outside(args, dense_dir, dense_sparse_txt, classified_output, summary)
    _snapshot_instances_safely(args, classified_raw)
    if cache_after_sam:
        _cache_after_sam(args, dense_dir, classified_raw, classified_scores)
    else:  # a reclassification: the cached SAM result is the old one from here on
        from samcloud.engine.processing_cache import mark_reclassified

        if mark_reclassified(outdir.parent):
            print("The processing cache still holds the previous classes; step 6 cannot be recomputed from it any more.")
    _privacy_masks_stage(args, outdir, summary, progress)
    _refine_after_classification(args, dense_dir, classified_raw, classified_scores, summary, progress,
                                 report_dir=report_dir, keep_caches=keep_caches)
    _finish_classification(args, outdir, report_dir, summary, progress, classified_raw, classified_scores,
                           classified_output, georeferenced, dense_dir=dense_dir)


OUTSIDE_CLOUD = "classified_outside.ply"  # the outdoor classes of a capture with inside and outside


def _use_scene(args, project: Path, summary: RunSummary | None = None, images_dir: Path | None = None, image_list: Path | None = None) -> None:
    """Settle ``--class-set auto|both`` once the pictures are there; later steps of a project reuse the decision.

    A capture with both sides is processed with the indoor classes, its outside gets the outdoor classes on top."""
    from samcloud.engine.scene_detect import is_current, read_report, resolve_scene

    choice, fallback = args.class_set, "outdoor" if args.capture_type == "drone_gps" else "indoor"
    look = choice == "both" or choice == "auto" and fallback == "indoor"  # a drone flies outside
    if look and images_dir is None and not (
            "samples" in read_report(project) if args.refine_from_cache else is_current(project)):  # cached scores keep their classes
        # classified again after the setting or the rules changed: look at the pictures of the finished model
        image_list = Path(args.outdir).resolve() / "image_list.txt"
        images_dir = next((folder for folder in (Path(args.images) if args.images else None, Path(args.panorama_workdir) / "cubemap" if args.panorama_workdir else None)
                           if folder is not None and folder.is_dir()), None) if image_list.is_file() else None
    if look and images_dir is not None:  # in its own process: SAM3 leaves the graphics card before COLMAP
        run([sys.executable, "-m", "samcloud.engine.scene_detect", "--project", str(project), "--choice", choice, "--fallback", fallback,
             "--images", str(images_dir), "--image-list", str(image_list)], summary=summary, stage="Inside or outside")
    scene = resolve_scene(project, choice, None, (), fallback)
    args.class_set, args.combined = ("indoor", True) if scene == "both" else (scene, False)
    if getattr(args, "classification_engine", None) == "flurseg" and args.class_set != "outdoor":  # only now "auto" is settled
        print("FlurSeg is outdoor only; the indoor class set is classified with SAM3.")
    if choice in ("indoor", "outdoor"):
        return
    print(f"Capture shows: {scene} (setting: {choice}; reports/scene_detection.json)")
    _store_class_set(project, args.class_set)
    if _AUTO_DXF_REQUEST:
        _AUTO_DXF_REQUEST.update(class_set=args.class_set, scene=scene)


def _store_class_set(project: Path, class_set: str) -> None:
    """The class set every later step of the project reads."""
    from samcloud.core.project_manager import ProjectManager

    if not (project / "project.samcloud.yml").is_file():
        return
    manager = ProjectManager(project.parent)
    config = manager.load(project)
    classification = config.setdefault("settings", {}).setdefault("classification", {})
    if classification.get("class_set") != class_set:
        classification["class_set"] = class_set
        manager.save(project, config)


def _classify_outside(args, dense_dir: Path, sparse: Path, classified_output: Path, summary: RunSummary) -> None:
    """Classify the same dense cloud with the outdoor classes (capture with inside and outside)."""
    if not getattr(args, "combined", False):
        return
    run([sys.executable, str(Path(__file__).resolve().parent / "classify.py"), "--dense-dir", str(dense_dir),
         "--images-dir", str(dense_dir / "images"), "--model-dir", str(sparse), "--classes-json", str(args.classes_json),
         "--class-set", "outdoor", "--min-votes", str(args.min_votes), "--tile-size", str(args.sam_tile_size),
         "--tile-min-overlap", str(args.sam_tile_min_overlap), "--mode", args.classification_mode, "--engine", "sam3",
         "--background-threshold", str(args.background_threshold), "--query-threshold", str(args.query_threshold),
         "--out", str(classified_output.with_name(OUTSIDE_CLOUD)), *_depth_check_arguments(args), *_capture_arguments(args)],
        summary=summary, stage="SAM3 classification (outside)")


def _join_outside(args, outdir: Path, classified_output: Path, summary: RunSummary) -> str:
    """Join inside and outside in the classified cloud; returns the class list its ids belong to."""
    from samcloud.engine.scene_detect import read_camera_sides
    from samcloud.engine.scene_zones import forget_zones, join_zones

    project = outdir.parent
    if not getattr(args, "combined", False):
        forget_zones(project)
        return str(args.classes_json)
    from samcloud.classification.custom import cloud_classes
    from samcloud.core.sparse_model import resolve_sparse_model
    from samcloud.drone.frames import unreferenced_frame

    started_at = time.perf_counter()
    model = next((path for path in (outdir / "dense" / "sparse", outdir.parent / "processing_cache" / "dense" / "sparse")
                  if path.is_dir()), None) or resolve_sparse_model(outdir / "sparse")
    outside = classified_output.with_name(OUTSIDE_CLOUD)
    if model is None or not outside.is_file():
        raise ValueError("Inside and outside cannot be joined: the camera model or the outdoor classes are missing. "
                         "Start the classification again.")
    units = 1.0 if _is_georeferenced(outdir) else unreferenced_frame(project).units_per_metre
    counts = join_zones(project, classified_output, outside, model, read_camera_sides(project), units)
    summary.settings["scene"] = {"scene": "both", **counts}
    summary.record_stage("Inside and outside", time.perf_counter() - started_at)
    print(f"Inside and outside joined: {counts}")
    classes = project / "products" / "scan_cad" / "classes.json"
    classes.write_text(json.dumps(cloud_classes(project), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(classes)


def _finish_classification(
    args, outdir: Path, report_dir: Path, summary: RunSummary, progress: "ProgressTracker | None",
    classified_raw: Path, classified_scores: Path, classified_output: Path, georeferenced: bool, *, dense_dir: Path,
) -> None:
    """Geometric refinement (end of step 6), optional LAS export, compaction and summary."""
    geometry_enabled = args.geometry_refinement == "1"
    geometry_units = _geometry_refinement_possible(report_dir, georeferenced, classified_raw, getattr(args, "class_set", None)) if geometry_enabled else None
    if geometry_enabled and geometry_units is not None:
        refine_script = Path(__file__).resolve().parent / "geometry" / "refine.py"
        _ensure_if_compressed(classified_raw)
        with_scores = _writes_scores(args) and (
            classified_scores.is_file() or Path(f"{classified_scores}.zst").is_file())
        if with_scores:
            _ensure_if_compressed(classified_scores)
        if progress:
            progress.begin("geometry_refinement")
        run([sys.executable, str(refine_script), "--input", str(classified_raw), "--output", str(classified_output),
            "--classes-json", str(args.classes_json), "--class-set", args.class_set, "--engine", _classification_engine(args),
            *_geometry_config_args(report_dir), "--summary-file", str(report_dir / "geometry_summary.json"),
            *(["--units-per-metre", str(geometry_units)] if geometry_units != 1.0 else []),
            *(["--scores", str(classified_scores)] if with_scores else [])], summary=summary, stage="Geometric refinement")
    elif geometry_enabled:
        if progress and progress.estimator is not None:
            progress.estimator.skip_stage("geometry_refinement")
        shutil.copy2(classified_raw, classified_output)
    _attach_fine_terms(args, classified_scores, classified_output, summary)
    _attach_instances(args, classified_scores, classified_output, summary)
    _count_points(summary, "geometric_refinement", classified_output)
    _indoor_cleanup_stage(args, classified_scores, classified_output, summary, report_dir)
    _count_points(summary, "indoor_cleanup", classified_output)
    _level_fill_stage(args, classified_scores, classified_output, summary, report_dir, outdir, dense_dir)
    _count_points(summary, "level_fill", classified_output)
    _window_filter_stage(args, classified_scores, classified_output, summary, report_dir, outdir, dense_dir)
    _count_points(summary, "window_filter", classified_output)
    _class_refine_stage(args, classified_scores, classified_output, summary, report_dir, georeferenced)
    _count_points(summary, "class_refine", classified_output)
    _lines3d_stage(args, outdir, summary, report_dir, classified_output)
    export_classes = _join_outside(args, outdir, classified_output, summary)
    write_result_record(classified_output, dense_dir, summary.settings.get("depth_prior"))
    clear_outdated(outdir, "classified")
    _finish_run(args, outdir, summary, progress, dense_dir, classified_output, export_classes)


# What the user chooses for the classified and filtered cloud.
CLOUD_OPTIONS = (
    "class_set", "min_votes", "sam_tile_size", "sam_tile_min_overlap", "classification_mode", "classification_engine",
    "background_threshold", "query_threshold", "threshold_sweep", "instances_enabled", "no_instances", "instance_query_threshold",
    "instance_mask_threshold", "instance_min_mask_pixels", "instance_merge_overlap", "instance_min_shared_points", "instance_min_views",
    "instance_min_points", "instance_split_radius_m", "instance_attach_radius_m", "depth_check_normals", "depth_check_normal_tol",
    "depth_fill", "surface_fusion", "depth_model", "depth_usage", "geometry_refinement")


def _cloud_options(args) -> dict:
    options = {name: getattr(args, name, None) for name in CLOUD_OPTIONS}
    options["depth_usage"] = options["depth_usage"] or load_global_config("colmap.yml").get("depth_prior", {}).get("usage")
    try:
        classes = json.loads(Path(args.classes_json).read_text(encoding="utf-8"))
        options["classes"] = hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()
    except (AttributeError, OSError, TypeError, ValueError):
        options["classes"] = None
    return options


def changed_cloud_options(arguments: list[str], finished: dict, *, given_only: bool = False) -> list[str]:
    """Options of the command line ``arguments`` the finished cloud was not made with; ``given_only``: without those that
    have their default, because whoever continues a run by hand does not repeat all of them."""
    parser = _argument_parser()
    args, made = parser.parse_args(arguments), finished.get("options") or {}
    now = _cloud_options(args)
    if made.get("class_set") == "auto" and now["class_set"] == finished.get("scene"):  # decided from the pictures, now fixed
        now["class_set"] = "auto"
    standard = _cloud_options(parser.parse_args(["--outdir", args.outdir]))
    return [name for name, value in now.items()
            if name in made and value != made[name] and not (given_only and value == standard[name])]


def _finish_run(
    args, outdir: Path, summary: RunSummary, progress: "ProgressTracker | None", dense_dir: Path, classified_output: Path,
    export_classes: str,
) -> None:
    """Splat, optional LAS export, compaction and report. The cloud is finished: a run that stops from here on continues here."""
    def note() -> None:
        """What the rest of the run and its report need, for a run that has to continue."""
        if classified_output.is_relative_to(outdir):
            note_finished_cloud(outdir, {
                "cloud": classified_output.relative_to(outdir).as_posix(), "dense_dir": str(dense_dir), "class_set": args.class_set,
                "export_classes": str(export_classes), "options": getattr(args, "cloud_options", None),
                "scene": "both" if getattr(args, "combined", False) else args.class_set, "run_id": summary.started_at.strftime("%Y%m%d_%H%M%SZ"),
                "dense_points_fused": getattr(summary, "dense_points_fused", None), "settings": summary.settings})

    note()
    _splat_stage(args, summary, progress, dense_dir)
    if not args.skip_export:  # a standards-compliant LAS file with RGB and class IDs
        if progress:
            progress.update(98, "Exporting LAS")
        georeference = outdir / "georeference.json"
        run([sys.executable, str(Path(__file__).resolve().parent / "export_las.py"), "--input", str(classified_output),
             "--output", str(outdir / "classified.las"), "--classes-json", str(export_classes), "--class-set", args.class_set,
             "--engine", _classification_engine(args), "--source-crs", args.source_crs, "--target-crs", args.export_crs,
             *(["--georeference", str(georeference)] if georeference.is_file() else [])], summary=summary, stage="LAS export")
    if progress:
        progress.finish()
        progress.update(100, "Complete")
    if "storage" not in summary.settings:  # else the run before this one has done it
        _compact_completed_project(outdir, summary)
        note()
    summary.write("Completed")
    print(f"\nFinished. Classified point cloud: {classified_output}")
    if not args.skip_export:
        print(f"LAS with class IDs: {outdir / 'classified.las'}")


def _continue_after_cloud(args, outdir: Path, summary: RunSummary, progress: "ProgressTracker | None", finished: dict) -> None:
    """Continue a run that stopped after its cloud was classified and filtered: nothing before the splat is computed again."""
    print(f"The classified and filtered cloud of run {finished.get('run_id')} is finished; the run continues with the splat and the "
          "exports. Use --reclassify to classify again.")
    summary.settings = {**(finished.get("settings") or {}), "cloud_taken_over": finished.get("run_id")}
    if finished.get("dense_points_fused") is not None:
        summary.dense_points_fused = finished["dense_points_fused"]
    summary.settings["classified_output"] = str(outdir / finished["cloud"])
    changed = changed_cloud_options(sys.argv[1:], finished, given_only=True)
    if changed:
        print("WARNING: These settings changed since the cloud was made and do not apply to it; use --reclassify for them: "
              + ", ".join(changed))
    for name, value in (finished.get("options") or {}).items():
        if name in CLOUD_OPTIONS and name != "class_set":
            setattr(args, name, value)  # what the cloud was made with
    args.cloud_options, args.combined = finished.get("options"), finished.get("scene") == "both"
    _with_times(summary, "take_over_cloud")
    if progress:
        images, capture_type = _photo_count(outdir), getattr(args, "capture_type", None)
        progress.estimator = ProgressEstimator(
            [("splat", images)] if images and _splat_planned(args, same_cloud=True) else [],
            RateStore(PROJECT_ROOT / "projects" / ".samcloud_stage_rates.json", profile=capture_type),
            photos=images or None, export=_export_plan(args, images, capture_type))
        global _ACTIVE_PROGRESS
        _ACTIVE_PROGRESS = progress
    _finish_run(args, outdir, summary, progress, Path(finished.get("dense_dir") or outdir / "dense"), outdir / finished["cloud"],
                finished.get("export_classes") or str(args.classes_json))


def _argument_parser() -> argparse.ArgumentParser:
    from samcloud.colmap.depth_prior import DEPTH_USAGES, PROJECT_MODELS

    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-type", choices=("drone_gps", "camera", "panorama_360"), default="drone_gps")
    ap.add_argument("--images", help="folder with normal drone or camera photos")
    ap.add_argument("--panorama-images", help="folder with exported 2:1 JPG panoramas")
    ap.add_argument("--video", help="camera video or DJI MP4 with SRT, or a folder of videos to extract into --images")
    ap.add_argument("--panorama-video", help="2:1 MP4 panorama video or folder of such videos")
    ap.add_argument("--recording", action="append", type=parse_recording_argument, metavar="TYPE:PROJECTION:PATH",
                    help="recording of a combined project, repeatable: video|photos : perspective|equirectangular : path")
    ap.add_argument("--panorama-workdir", help="project-owned directory for frames, cubemaps, and manifest")
    ap.add_argument("--frame-interval", type=float, default=1.0,
                    help="video frame interval in seconds")
    ap.add_argument("--cubemap-face-size", type=int, default=0,
                    help="side length in pixels for generated cubemap faces; 0 = native (panorama width / 4)")
    ap.add_argument("--outdir", required=True, help="project/output folder")
    ap.add_argument("--min-votes", type=int, default=1,
                    help="minimum agreeing images per point; default 1 keeps single-view classifications")
    ap.add_argument("--sam-tile-size", type=int, default=1008,
                    help="SAM3 input tile size in pixels")
    ap.add_argument("--sam-tile-min-overlap", type=float, default=0.2,
                    help="SAM3 tile overlap fraction")
    ap.add_argument("--classification-mode", choices=("legacy", "segearth_ov3"), default="segearth_ov3",
                    help="SAM3 classification path (default: segearth_ov3; legacy remains available for comparison)")
    ap.add_argument("--classification-engine", choices=("sam3", "flurseg"), default="sam3",
                    help="2D model for the outdoor class set: sam3 (default) or flurseg (own EoMT model); "
                         "indoor always uses sam3")
    ap.add_argument("--reclassify", action="store_true",
                    help="only re-run classification and step 6 on the project's finished dense cloud")
    ap.add_argument("--background-threshold", type=float, default=0.4,
                    help="SegEarth-OV3 background threshold")
    ap.add_argument("--query-threshold", type=float, default=0.4,
                    help="SegEarth-OV3 decoder query threshold")
    ap.add_argument("--instances-enabled", choices=("0", "1"), default="0")
    ap.add_argument("--no-instances", action="store_true", help="disable SAM object instance IDs")
    ap.add_argument("--instance-query-threshold", type=float, default=0.5)
    ap.add_argument("--instance-mask-threshold", type=float, default=0.5)
    ap.add_argument("--instance-min-mask-pixels", type=int, default=12)
    ap.add_argument("--instance-merge-overlap", type=float, default=0.5)
    ap.add_argument("--instance-min-shared-points", type=int, default=10)
    ap.add_argument("--instance-min-views", type=int, default=2)
    ap.add_argument("--instance-min-points", type=int, default=100)
    ap.add_argument("--instance-split-radius-m", type=float, default=0.05)
    ap.add_argument("--instance-attach-radius-m", type=float, default=0.05)
    ap.add_argument("--instance-debug-ply", choices=("0", "1"), default="0")
    ap.add_argument("--threshold-sweep", default="",
                    help="optional comma-separated SegEarth-OV3 background thresholds")
    ap.add_argument("--classes-json", default=str(PROJECT_ROOT / "config" / "classes.json"),
                    help="class configuration (a project's own config/classes.json when its classes are customised)")
    ap.add_argument("--class-set", choices=("outdoor", "indoor", "both", "auto"), default="outdoor",
                    help="semantic class set used for SAM3 classification; auto = decided from the pictures, "
                         "both = inside and outside in one model")
    ap.add_argument("--keep-processing-cache", choices=("0", "1"), default="0",
                    help="keep SAM result and dense workspace so step 6 can be re-run quickly")
    ap.add_argument("--keep-label-rasters", choices=("0", "1"), default="1",
                    help="1 = classify.py writes per-view SAM label rasters for every class set (kept in the "
                         "processing cache); 0 = only when an indoor fill step needs them")
    ap.add_argument("--depth-check-normals", choices=("0", "1"), default="0",
                    help="1 = SAM label refinement also requires matching depth-map normals (same surface)")
    ap.add_argument("--depth-check-normal-tol", type=float, default=25.0,
                    help="normal angle tolerance in degrees for --depth-check-normals")
    ap.add_argument("--refine-from-cache", action="store_true",
                    help="only re-run step 6 (improve & filter) from the project's processing cache")
    ap.add_argument("--depth-fill", choices=("0", "1"), default="1",
                    help="step 6 (indoor; outdoor with outdoor_depth): 1 = use the selected depth model to fill textureless gaps (only where it agrees with COLMAP)")
    ap.add_argument("--surface-fusion", choices=("0", "1"), default="1",
                    help="step 6 (indoor; outdoor with outdoor_depth): 1 = merge all depth maps into one surface layer (TSDF)")
    ap.add_argument("--depth-model", choices=PROJECT_MODELS, default=None,
                    help="indoor depth prior override (large is non-commercial only, off disables the prior)")
    ap.add_argument("--depth-usage", choices=DEPTH_USAGES, default=None,
                    help="depth model usage for this project (default from config/colmap.yml)")
    ap.add_argument("--geometry-refinement", choices=("0", "1"), default="1",
                    help="1 = apply post-classification height and flatness checks to georeferenced outdoor clouds (default on; skipped for non-georeferenced projects)")
    ap.add_argument("--colmap-bin", default=None)
    ap.add_argument("--gpu", default="1", help="1 = use GPU for colmap steps, 0 = CPU only")
    ap.add_argument("--feature-engine", choices=FEATURE_ENGINES, default=None,
                    help="commercial = CPU SIFT and own GPU matcher; siftgpu = SiftGPU, non-commercial use only "
                         "(default from config/colmap.yml)")
    ap.add_argument("--rtk", action="store_true",
                     help="photos were flown with RTK, GPS EXIF is cm-accurate. "
                          "Without this flag, standard consumer GPS accuracy (~meters) is assumed.")
    ap.add_argument("--gps-max-error", type=float, default=None,
                    help="maximum GPS alignment error in meters. Defaults to 0.1 for --rtk "
                         "and 3.0 for standard GPS.")
    ap.add_argument("--source-crs", default="LOCAL",
                    help="CRS of the reconstructed point cloud before LAS export")
    ap.add_argument("--export-crs", default="LOCAL",
                    help="target CRS of the exported LAS file")
    ap.add_argument(
        "--control-points-mode",
        choices=("none", "after_alignment", "automatic", "auto"),
        default="auto",
        help="use surveyed points automatically when available, or select an explicit control-point workflow",
    )
    ap.add_argument(
        "--stop-after-alignment",
        action="store_true",
        help="finish after sparse alignment so control points can be added",
    )
    ap.add_argument(
        "--skip-export",
        action="store_true",
        help="leave classified.ply ready for the manual LAS export step",
    )
    ap.add_argument(
        "--classified-output",
        default=None,
        help="path for the classified PLY (defaults to <outdir>/classified.ply)",
    )
    ap.add_argument(
        "--resume-after-control-points",
        action="store_true",
        help="reuse the undistorted dense workspace and continue from marked control points",
    )
    ap.add_argument(
        "--resume-dense-stereo",
        action="store_true",
        help="reuse the undistorted dense workspace and continue from dense stereo",
    )
    ap.add_argument(
        "--resume-classification",
        action="store_true",
        help="reuse the fused dense workspace and continue directly at SAM classification; a run that stopped after its "
             "cloud was finished continues with the splat and the exports instead",
    )
    ap.add_argument("--control-points-dir", default=None, help="project control_points directory")
    ap.add_argument("--control-points-crs", default="EPSG:2056+5728")
    ap.add_argument("--apriltags", action="store_true", help="search AprilTags and scale the sparse model from their size")
    ap.add_argument(
        "--progress-file",
        default=None,
        help="path for the dashboard progress JSON file",
    )
    ap.add_argument(
        "--config-overlay", default=None,
        help="experiment overlay YAML (top-level keys colmap/geometry/class_profiles, deep-merged into those "
             "config files; same as the SAMCLOUD_CONFIG_OVERLAY environment variable)",
    )
    ap.add_argument(
        "--auto-dxf", choices=("0", "1"), default="0",
        help="after a successful run, create the DXF/IFC export as a separate final stage",
    )
    ap.add_argument("--ai-review", choices=("0", "1"), default=None,
                    help="automatic AI review of the DXF/IFC stage off (0) / on (1) for this run (default: AI settings)")
    ap.add_argument("--ai-provider", default=None, help="AI provider of the review for this run only (e.g. ollama, claude_code)")
    ap.add_argument("--ai-model", default=None, help="AI model of the review for this run only (empty = recommended)")
    return ap


def main():
    ap = _argument_parser()
    args = ap.parse_args()
    if args.config_overlay:
        overlay_path = Path(args.config_overlay).resolve()
        if not overlay_path.is_file():
            ap.error(f"--config-overlay file not found: {overlay_path}")
        os.environ[CONFIG_OVERLAY_ENV] = str(overlay_path)  # subprocesses (classification, geometry) inherit it
    if args.video and args.capture_type == "panorama_360":
        ap.error("use --panorama-video with --capture-type panorama_360")
    if args.recording and args.capture_type == "drone_gps":
        ap.error("--recording cannot be used with --capture-type drone_gps")
    _request_auto_dxf(args)
    if _AUTO_DXF_REQUEST["enabled"]:  # hours before the review: say now when it cannot run
        from samcloud.dxf.ai_review import announce

        choice = getattr(args, "ai_review", None)
        announce(_AUTO_DXF_REQUEST["project_dir"], lambda text: print(text, flush=True), provider=getattr(args, "ai_provider", None),
                 model=getattr(args, "ai_model", None), ai_review=None if choice is None else choice == "1")

    if args.control_points_mode == "after_alignment":
        args.stop_after_alignment = True
    if args.resume_after_control_points and args.stop_after_alignment:
        ap.error("--resume-after-control-points cannot be combined with --stop-after-alignment")
    if args.resume_dense_stereo and args.stop_after_alignment:
        ap.error("--resume-dense-stereo cannot be combined with --stop-after-alignment")
    if args.resume_dense_stereo and args.resume_after_control_points:
        ap.error("--resume-dense-stereo cannot be combined with --resume-after-control-points")
    if args.resume_classification and args.stop_after_alignment:
        ap.error("--resume-classification cannot be combined with --stop-after-alignment")
    if args.resume_classification and args.resume_after_control_points:
        ap.error("--resume-classification cannot be combined with --resume-after-control-points")
    if args.resume_classification and args.resume_dense_stereo:
        ap.error("--resume-classification cannot be combined with --resume-dense-stereo")
    args.cloud_options = _cloud_options(args)
    finished = finished_cloud(Path(args.outdir).resolve()) if args.resume_classification else None
    if args.resume_classification and finished is None and (Path(args.outdir) / FINISHED_CLOUD).is_file():
        print("The noted cloud of the earlier run is not complete or belongs to other cameras; it is classified again.")
    if finished is not None:  # only the splat and the exports are left
        args.class_set = finished.get("class_set") or args.class_set
        _AUTO_DXF_REQUEST.update(class_set=args.class_set)
    elif args.reclassify or args.refine_from_cache or args.resume_after_control_points or args.resume_classification or args.resume_dense_stereo:
        _use_scene(args, Path(args.outdir).resolve().parent)

    progress = ProgressTracker(Path(args.progress_file)) if args.progress_file else None
    if progress:
        progress.update(0, "Preparing images")

    if args.gps_max_error is not None and args.gps_max_error <= 0:
        ap.error("--gps-max-error must be greater than zero")
    if args.frame_interval <= 0:
        ap.error("--frame-interval must be greater than zero")
    if args.cubemap_face_size < 0:
        ap.error("--cubemap-face-size must be 0 (native) or greater")
    if args.sam_tile_size not in {768, 1008, 1280}:
        ap.error("--sam-tile-size must be 768, 1008, or 1280")
    if not 0.0 <= args.sam_tile_min_overlap <= 0.8:
        ap.error("--sam-tile-min-overlap must be between 0.00 and 0.80")
    if not 0.0 <= args.background_threshold <= 1.0:
        ap.error("--background-threshold must be between 0 and 1")
    if not 0.0 <= args.query_threshold <= 1.0:
        ap.error("--query-threshold must be between 0 and 1")
    try:
        threshold_sweep = [float(item.strip()) for item in args.threshold_sweep.split(",") if item.strip()]
    except ValueError:
        ap.error("--threshold-sweep must be comma-separated floats")
    if any(not 0.0 <= threshold <= 1.0 for threshold in threshold_sweep):
        ap.error("--threshold-sweep values must be between 0 and 1")
    gps_alignment_max_error = args.gps_max_error if args.gps_max_error is not None else (0.1 if args.rtk else 3.0)
    colmap_config = load_global_config("colmap.yml")
    camera_config = colmap_config.get("camera", {})
    features_config = colmap_config.get("features", {})
    alignment_config = colmap_config.get("alignment", {})
    tiepoint_config = colmap_config.get("tiepoint_filter", {})
    georeferencing_config = colmap_config.get("georeferencing", {})
    dense_config = colmap_config.get("dense_reconstruction", {})
    max_image_size = int(camera_config.get("max_image_size", 4000))
    configured_dense_size = dense_config.get("max_image_size", max_image_size)
    dense_max_image_size = max_image_size if configured_dense_size == "auto" else int(configured_dense_size)
    dense_num_iterations = int(dense_config.get("num_iterations", 3))
    dense_gpu_index = int(dense_config.get("gpu_index", 0))

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    control_points_dir = Path(args.control_points_dir).resolve() if args.control_points_dir else outdir.parent / "control_points"
    args.control_points_mode = _resolve_control_points_mode(args.control_points_mode, control_points_dir)
    if args.control_points_mode == "automatic" and not (control_points_dir / "control_points.csv").is_file():
        print("Automatic control points skipped: control_points/control_points.csv is missing.")
        args.control_points_mode = "none"
    if args.control_points_mode == "automatic":  # an unusable file stops the run now, not after the alignment
        try:
            args.control_point_count = len(read_control_points(control_points_dir / "control_points.csv"))
        except ValueError as error:
            raise SystemExit(f"control_points/control_points.csv: {error}") from error
    elif args.resume_after_control_points and (control_points_dir / "detections.json").is_file():
        args.control_point_count = len(load_detections(control_points_dir / "detections.json"))
    classified_output = (
        Path(args.classified_output).resolve()
        if args.classified_output
        else outdir / "classified.ply"
    )
    report_dir = outdir.parent / "reports"
    exchanged = False
    if alignment_switch.finish(outdir):
        print("The exchange of the alignment that an earlier run began is complete now.")
        exchanged = True
    overlay_report = write_config_overlay_report(report_dir)
    if overlay_report is not None:
        print(f"Config overlay applied: {os.environ.get(CONFIG_OVERLAY_ENV)} (recorded in {overlay_report})")
    summary = RunSummary(outdir, {
        "image_count": None,
        "capture_type": args.capture_type,
        "gps_mode": "RTK" if args.rtk else "Standard GPS" if args.capture_type == "drone_gps" else "Not used",
        "gps_max_error_m": gps_alignment_max_error if args.capture_type == "drone_gps" else "Not used",
        "gpu": args.gpu == "1",
        "dense_max_image_size": dense_max_image_size,
        "dense_num_iterations": dense_num_iterations,
        "alignment_quality": {
            "camera_grouping": camera_config.get("grouping", "sequence_number"),
            "camera_model": None,
            "matching_strategy": None,
            "mapper": None,
            "tiepoint_filter": {"enabled": bool(tiepoint_config.get("enabled", True)), "passes": []},
        },
        "class_set": args.class_set,
        "min_votes": args.min_votes,
        "sam_tile_size": args.sam_tile_size,
        "sam_tile_min_overlap": args.sam_tile_min_overlap,
        "classification_mode": args.classification_mode,
        "classification_engine": _classification_engine(args),
        "background_threshold": args.background_threshold,
        "query_threshold": args.query_threshold,
        "instances_enabled": args.instances_enabled == "1" and not args.no_instances,
        "geometry_refinement": args.geometry_refinement == "1",
        "source_crs": args.source_crs,
        "export_crs": args.export_crs,
        "classified_output": str(classified_output),
        "classification_summary": str(report_dir / "classification_summary.json"),
    })
    summary.times = step_times.load(outdir.parent, summary.started_at.isoformat())
    if exchanged:
        summary.times.publish()
    if finished is not None:
        _continue_after_cloud(args, outdir, summary, progress, finished)
        return
    if not (args.reclassify or args.refine_from_cache):  # those forget it when they start to change the cloud
        forget_finished_cloud(outdir)
    if args.refine_from_cache:
        _refine_from_cache(args, outdir, report_dir, summary, progress, classified_output)
        return
    if args.reclassify:
        _reclassify_project(args, outdir, report_dir, summary, progress, classified_output)
        return
    if args.resume_after_control_points:
        resume_images = Path(args.images).resolve() if args.images else outdir / "dense" / "images"
        dense_max_image_size, dense_reason = _dense_size_from_inputs(dense_config, outdir, resume_images, getattr(args, "capture_type", None), clears_maps=True)
        if dense_reason:
            print(dense_reason)
        summary.settings["dense_max_image_size"] = dense_max_image_size
        summary.settings["dense_size_reason"] = dense_reason
        _resume_after_control_points(
            args, outdir, report_dir, summary, progress, colmap_config, dense_max_image_size,
            dense_num_iterations, dense_gpu_index, classified_output,
        )
        return
    if args.resume_classification:
        dense_max_image_size, dense_reason = _resumed_dense_size(dense_config, outdir, getattr(args, "capture_type", None))
        if dense_reason:
            print(dense_reason)
        summary.settings["dense_max_image_size"] = dense_max_image_size
        summary.settings["dense_size_reason"] = dense_reason
        _resume_classification(
            args, outdir, report_dir, summary, progress, colmap_config, dense_max_image_size,
            dense_num_iterations, dense_gpu_index, classified_output,
        )
        return
    if args.resume_dense_stereo:
        dense_max_image_size, dense_reason = _resumed_dense_size(dense_config, outdir, getattr(args, "capture_type", None), check_space=True)
        if dense_reason:
            print(dense_reason)
        summary.settings["dense_max_image_size"] = dense_max_image_size
        summary.settings["dense_size_reason"] = dense_reason
        _resume_dense_stereo(
            args, outdir, report_dir, summary, progress, colmap_config, dense_max_image_size,
            dense_num_iterations, dense_gpu_index, classified_output,
        )
        return
    if progress:
        progress.estimator = _initial_estimator(args, colmap_config, outdir, dense_max_image_size)
        progress.begin("prepare_images")
    summary.times.start_alignment()
    prepare_started_at = time.perf_counter()
    images_dir, is_panorama, cubemap_face_size = resolve_input_images(
        args, outdir, ap, progress.report_prepare if progress else None,
    )
    summary.record_stage("Preparing images", time.perf_counter() - prepare_started_at)

    db_path = outdir / "database.db"
    sparse_dir = outdir / "sparse"
    dense_dir = outdir / "dense"
    for folder in (sparse_dir, dense_dir, dense_dir / "stereo"):
        _require_own_folder(folder)  # now, not after hours of matching
    sparse_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)
    image_list_path = outdir / "image_list.txt"
    panorama_face_roots = ("front", "right", "back", "left", "up", "down") if is_panorama else None
    manifest = load_manifest(outdir) if args.recording else None
    face_list_path = image_list_path
    if manifest is None:
        num_images = write_image_list(images_dir, image_list_path, include_roots=panorama_face_roots)
    else:
        names = sorted(image["name"] for source in manifest["sources"] for image in source["images"])
        image_list_path.write_text("\n".join(names) + "\n", encoding="utf-8")
        num_images = len(names)
        if is_panorama:
            face_list_path = outdir / "image_list_faces.txt"
            faces = [name for name in names if name.split("/")[0] in panorama_face_roots]
            face_list_path.write_text("\n".join(faces) + "\n", encoding="utf-8")
    dense_max_image_size, dense_reason = _dense_size_from_inputs(dense_config, outdir, images_dir, getattr(args, "capture_type", None), clears_maps=True)
    if dense_reason:
        print(dense_reason)
    summary.settings["dense_max_image_size"] = dense_max_image_size
    summary.settings["dense_size_reason"] = dense_reason
    summary.settings["image_count"] = num_images
    print(f"Using {num_images} supported images from {images_dir}")
    _use_scene(args, outdir.parent, summary, images_dir, image_list_path)
    summary.settings.update(class_set=args.class_set, classification_engine=_classification_engine(args))
    if progress:
        if progress.estimator is not None and progress.estimator.current is not None:
            # Learn the preparation rate from the real source count, then plan the rest with real image counts.
            progress.estimator.set_units("prepare_images", _estimate_prepare_work(args, num_images // 6)[0]
                                         if is_panorama else sum(source["count"] for source in manifest["sources"])
                                         if manifest is not None else num_images)
            progress.finish()
            real = _build_estimator(args, num_images, colmap_config, resume=False, dense_max_image_size=dense_max_image_size)
            progress.estimator.replan(real.plan, num_images)
            progress.estimator.export, progress.estimator.passes = real.export, real.passes
        else:
            progress.estimator = _build_estimator(
                args, num_images, colmap_config, resume=False, dense_max_image_size=dense_max_image_size,
            )
        global _ACTIVE_PROGRESS
        _ACTIVE_PROGRESS = progress
    image_paths = [images_dir / name for name in image_list_path.read_text(encoding="utf-8").splitlines()]
    dji_count, fixed_count = dji_rtk_fix_counts(image_paths) if args.capture_type == "drone_gps" else (0, 0)
    effective_rtk, rtk_message = rtk_request_check(bool(args.rtk), len(image_paths), dji_count, fixed_count)
    auto_rtk = effective_rtk and not args.rtk
    if rtk_message:
        print(rtk_message)
        summary.settings["rtk_check"] = rtk_message
    if args.gps_max_error is None:
        gps_alignment_max_error = 0.1 if effective_rtk else 3.0
    summary.settings["gps_mode"] = "RTK" if effective_rtk else "Standard GPS" if args.capture_type == "drone_gps" else "Not used"
    summary.settings["gps_max_error_m"] = gps_alignment_max_error if args.capture_type == "drone_gps" else "Not used"
    summary.settings["auto_rtk"] = auto_rtk
    if progress:
        progress.update(5, "Preparing images", f"Found {num_images} supported images")

    colmap = find_colmap_exe(args.colmap_bin)
    gps_ref_path = outdir / "gps_ref.txt"
    use_gps = args.capture_type == "drone_gps"
    if use_gps:
        gps_script = Path(__file__).resolve().parent / "extract_gps.py"
        run([sys.executable, str(gps_script),
             "--images-dir", str(images_dir),
             "--out", str(gps_ref_path),
             "--input-height", str(georeferencing_config.get("input_height", "ellipsoidal")),
             "--allow-none", "--require-all"], summary=summary, stage="Preparing GPS references")
        gps_problem = _reject_unusable_gps(gps_ref_path)
        if gps_problem:
            use_gps = effective_rtk = False
            summary.settings.update(gps_mode="Not used", gps_max_error_m="Not used", auto_rtk=False, gps_problem=gps_problem)

    # 1) Feature extraction
    if progress:
        progress.begin("feature_extraction")
        progress.update(5, "Extracting features")
    siftgpu = _siftgpu_chosen(args, features_config)
    if siftgpu:
        print("WARNING: SiftGPU was chosen. Its licence allows education, research and non-profit use only.")
    features = feature_report(gpu=args.gpu == "1", siftgpu=siftgpu, cuda=cuda_usable())
    summary.settings["alignment_quality"]["features"] = features
    continued = _prepare_feature_database(db_path, features)
    summary.times.continues_database(continued)
    if continued and progress and progress.estimator is not None:
        _count_earlier_parts(progress, summary, feature_extraction="Feature extraction", matching="Image matching")
    threads = -1 if siftgpu else _extraction_threads(image_paths, max_image_size)
    camera_model = resolve_camera_model(camera_config.get("camera_model"), is_panorama)
    summary.settings["alignment_quality"]["camera_model"] = camera_model
    if is_panorama:
        if cubemap_face_size is None:
            raise RuntimeError("Panorama cubemap face size is missing")
        cubemap_focal_length = cubemap_face_size / 2
        feature_command = feature_extractor_command(
            colmap, db_path, images_dir, face_list_path,
            siftgpu=siftgpu,
            num_threads=threads,
            camera_model=camera_model,
            max_image_size=max_image_size,
            max_num_features=int(features_config.get("max_num_features", 16384)),
            estimate_affine_shape=bool(features_config.get("estimate_affine_shape", False)),
            domain_size_pooling=bool(features_config.get("domain_size_pooling", True)),
            capture_type=getattr(args, "capture_type", None),
            panorama_peak_threshold=float(features_config.get("panorama_peak_threshold", 0.003)),
            panorama_edge_threshold=int(features_config.get("panorama_edge_threshold", 20)),
            single_camera=False,
            single_camera_per_folder=True,
            camera_params=(
                f"{cubemap_focal_length:g},{cubemap_focal_length:g},"
                f"{cubemap_focal_length:g},{cubemap_focal_length:g}"
            ),
        )
        feature_result = run(
            feature_command, summary=summary, stage="Feature extraction",
            allow_failure=bool(features_config.get("domain_size_pooling", True)),
        )
        if getattr(feature_result, "returncode", 0) and bool(features_config.get("domain_size_pooling", True)):
            print("WARNING: COLMAP rejected domain-size pooling; retrying feature extraction without it.")
            feature_command[feature_command.index("--SiftExtraction.domain_size_pooling") + 1] = "0"
            run(feature_command, summary=summary, stage="Feature extraction")
        rig_config_path = write_panorama_rig_config(outdir / "rig_config.json", cubemap_face_size)
        run(
            [colmap, "rig_configurator", "--database_path", str(db_path),
             "--rig_config_path", str(rig_config_path)],
            summary=summary, stage="Configuring panorama rig",
        )
    if not is_panorama or manifest is not None:
        grouping = str(camera_config.get("grouping", "sequence_number"))
        names = [line.strip() for line in image_list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        groups = (
            capture_sources.recording_camera_groups(manifest, images_dir) if manifest is not None
            else assign_camera_groups(names, grouping)
        )
        group_counts = extract_features_by_group(
            lambda command: run(command, summary=summary, stage="Feature extraction"),
            colmap,
            db_path,
            images_dir,
            names,
            groups,
            outdir,
            siftgpu=siftgpu,
            num_threads=threads,
            camera_model=resolve_camera_model(camera_config.get("camera_model"), False),
            max_image_size=max_image_size,
            max_num_features=int(features_config.get("max_num_features", 16384)),
            estimate_affine_shape=bool(features_config.get("estimate_affine_shape", False)),
            domain_size_pooling=bool(features_config.get("domain_size_pooling", True)),
            capture_type=args.capture_type,
            camera_peak_threshold=float(features_config.get("camera_peak_threshold", 0.004)),
        )
        for group, count in sorted(group_counts.items()):
            print(f"Camera group {group + 1:02d}: {count} images")
        summary.settings["alignment_quality"]["camera_groups"] = group_counts

    has_pose_priors = False
    if use_gps:
        prior_count = write_pose_priors_from_gps_ref(
            db_path, gps_ref_path, images_dir,
            standard_gps_std_xy_m=float(georeferencing_config.get("standard_gps_prior_std_xy_m", 3.0)),
            standard_gps_std_z_m=float(georeferencing_config.get("standard_gps_prior_std_z_m", 5.0)),
        )
        print(f"Wrote {prior_count} GPS pose priors to the COLMAP database.")
        prior_count = pose_prior_count(db_path)
        has_pose_priors = prior_count == num_images
        if not has_pose_priors:
            print("WARNING: GPS pose priors are incomplete; using the incremental mapper.")
    if progress:
        progress.update(18, "Extracting features")

    # 2) Cubemap faces need matching across multiple neighbouring panoramas.
    if progress:
        progress.begin("matching")
    panorama_strategy = None
    if manifest is not None and num_images > capture_sources.EXHAUSTIVE_MAX_IMAGES:
        if progress:
            progress.update(18, "Matching images")
        pairs = capture_sources.matching_pairs(manifest["sources"])
        pairs_path = outdir / "match_pairs.txt"
        pairs_path.write_text("".join(f"{first} {second}\n" for first, second in pairs), encoding="utf-8")
        summary.settings["alignment_quality"]["matching_strategy"] = "recordings_pairs"
        run(pairs_matching_command(
            colmap, db_path, pairs_path, gpu=args.gpu == "1", siftgpu=siftgpu, rig=is_panorama,
        ), summary=summary, stage="Image matching", cwd=PROJECT_ROOT)
        if progress:
            progress.update(32, "Matching images")
    elif is_panorama:
        if progress:
            progress.update(18, "Matching images")
        panorama_strategy = select_panorama_matching_strategy(num_images)
        summary.settings["alignment_quality"]["matching_strategy"] = f"panorama_{panorama_strategy}"
        run(
            panorama_matching_command(colmap, db_path, gpu=args.gpu == "1", siftgpu=siftgpu, image_count=num_images),
            summary=summary, stage="Image matching", cwd=PROJECT_ROOT,
        )
        if progress:
            progress.update(32, "Matching images")
    else:
        if progress:
            progress.update(18, "Matching images")
        matching_strategy = select_matching_strategy(
            str(alignment_config.get("matching_strategy", "auto")), num_images, has_pose_priors,
        ) if args.capture_type == "drone_gps" else "exhaustive"
        summary.settings["alignment_quality"]["matching_strategy"] = matching_strategy
        run(matching_command(
            colmap, db_path, gpu=args.gpu == "1", siftgpu=siftgpu, strategy=matching_strategy,
            max_num_neighbors=int(alignment_config.get("spatial_max_num_neighbors", 50)),
            max_distance=float(alignment_config.get("spatial_max_distance_m", 200)),
        ), summary=summary, stage="Image matching", cwd=PROJECT_ROOT)
        if progress:
            progress.update(32, "Matching images")

    # 3) Sparse reconstruction (SfM)
    if progress:
        progress.begin("mapping")
        progress.update(32, "Aligning cameras")
    use_pose_priors = (
        use_gps
        and str(alignment_config.get("mapper", "pose_prior")) == "pose_prior"
        and has_pose_priors
    )
    if use_gps and not use_pose_priors:
        print("GPS pose-prior mapper is unavailable; falling back to the incremental mapper.")
    summary.settings["alignment_quality"]["mapper"] = "pose_prior" if use_pose_priors else "incremental"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    # 360 faces next to normal images: only the calibrated faces keep their intrinsics
    fixed_camera_ids = (
        _database_camera_ids(db_path, panorama_face_roots)
        if is_panorama and manifest is not None and any(s["projection"] != EQUIRECTANGULAR for s in manifest["sources"])
        else set()
    )
    constant_cameras = None
    if fixed_camera_ids:
        constant_cameras = outdir / "constant_cameras.txt"
        constant_cameras.write_text("".join(f"{item}\n" for item in sorted(fixed_camera_ids)), encoding="utf-8")
    long_recording = panorama_strategy == "sequential" and manifest is None
    mapper = functools.partial(
        mapper_command, colmap, images=images_dir,
        use_pose_priors=use_pose_priors,
        rtk=effective_rtk,
        georeferencing={
            "rtk_prior_std_xy_m": float(georeferencing_config.get("rtk_prior_std_xy_m", 0.03)),
            "rtk_prior_std_z_m": float(georeferencing_config.get("rtk_prior_std_z_m", 0.05)),
            "standard_gps_prior_std_xy_m": float(georeferencing_config.get("standard_gps_prior_std_xy_m", 3.0)),
            "standard_gps_prior_std_z_m": float(georeferencing_config.get("standard_gps_prior_std_z_m", 5.0)),
        },
        per_image_covariances=pose_prior_covariance_count(db_path) == num_images,
        fixed_intrinsics=is_panorama and not fixed_camera_ids,
        fixed_rig_sensors=is_panorama,
        init_min_num_inliers=30 if is_panorama else None,
        constant_cameras=constant_cameras,
        long_recording=long_recording,
    )
    # The finished project stays usable until the new model is valid: everything up to the exchange below works beside it.
    staging = alignment_switch.start(outdir)
    final_sparse_dir, final_report_dir = sparse_dir, report_dir
    sparse_dir, report_dir = staging / "sparse", staging / "reports"
    run(mapper(database=db_path, output=sparse_dir), summary=summary, stage="Sparse reconstruction")
    if progress:
        progress.update(52, "Aligning cameras")

    sparse_models_info = _promote_largest_sparse_model(sparse_dir)
    summary.settings["sparse_models"] = sparse_models_info["models"]
    model0 = sparse_dir / "0"
    if not model0.exists():
        sys.exit("colmap mapper did not produce a reconstruction (sparse/0 missing). Check image overlap/quality.")
    if is_panorama:
        model0, wrong_places = loops.repair(
            model0, db_path, loops.video_tracks(images_dir.parent / "panorama_manifest.json"),
            lambda database, start, result: run(
                [*mapper(database=database, output=result), "--input_path", str(start)],
                summary=summary, stage="Sparse reconstruction", allow_failure=True))
        summary.settings["alignment_quality"]["wrong_places"] = wrong_places
        (sparse_dir / loops.WRONG_PLACES_RECORD).write_text(json.dumps(wrong_places), encoding="utf-8")
    usable_images = num_images
    if manifest is not None:
        model0, usable_images = _check_recordings_aligned(sparse_dir, model0, manifest, report_dir)
    _require_usable_sparse_model(model0, usable_images)

    # Keep GPS priors active during every filtering-pass adjustment. Otherwise
    # ordinary BA can reintroduce the drift that the pose-prior mapper removed.
    if use_pose_priors:
        if progress:
            progress.begin("tiepoint_filtering")
        model0, tiepoint_statistics = _run_tiepoint_filtering(
            colmap, model0, tiepoint_config, summary,
            use_pose_priors=True,
            database_path=db_path,
            prior_std_xy_m=float(georeferencing_config.get(
                "rtk_prior_std_xy_m" if effective_rtk else "standard_gps_prior_std_xy_m", 0.03 if effective_rtk else 3.0,
            )),
            prior_std_z_m=float(georeferencing_config.get(
                "rtk_prior_std_z_m" if effective_rtk else "standard_gps_prior_std_z_m", 0.05 if effective_rtk else 5.0,
            )),
        )
        summary.settings["alignment_quality"]["tiepoint_filter"]["passes"].extend(tiepoint_statistics)

    # 3b) GPS alignment only applies to drone images. Other capture types retain
    # a local frame until control points or another georeferencing step is used.
    georeferenced = False
    if use_gps:
        if progress:
            progress.update(55, "Applying GPS alignment")

        print(
            "Using GPS alignment maximum error: "
            f"{gps_alignment_max_error:.3f} m "
            f"({'RTK' if effective_rtk else 'standard GPS'})"
        )

        model0_geo = sparse_dir / "0_geo"
        model0_geo.mkdir(parents=True, exist_ok=True)
        print("COLMAP model_aligner will log the ENU similarity transform it applies below.")
        run([colmap, "model_aligner",
             "--input_path", str(model0),
             "--output_path", str(model0_geo),
             "--ref_images_path", str(gps_ref_path),
             "--ref_is_gps", "1",
             "--alignment_type", "enu",
             "--alignment_max_error", str(gps_alignment_max_error)], summary=summary, stage="GPS alignment")
        if progress:
            progress.update(57, "Applying GPS alignment")

        if not model0_geo.exists() or not any(model0_geo.iterdir()):
            sys.exit(
                "model_aligner produced no output. Check the gps_ref.txt and the "
                "colmap model_aligner flags for your installed COLMAP version."
            )
        model0 = model0_geo
        georeferenced = True
    else:
        print("GPS alignment skipped. The reconstruction remains in LOCAL coordinates.")

    if not use_pose_priors:
        if progress:
            progress.begin("tiepoint_filtering")
        model0, tiepoint_statistics = _run_tiepoint_filtering(
            colmap, model0, tiepoint_config, summary, long_recording=long_recording,
            **({"fixed_camera_ids": fixed_camera_ids} if fixed_camera_ids else {})
        )
        summary.settings["alignment_quality"]["tiepoint_filter"]["passes"].extend(tiepoint_statistics)

    # Preserve the distorted sparse model before target observations or GCP BA.
    # A review re-run starts from exactly this Phase-A reconstruction.
    automatic_model_used = False
    if args.control_points_mode == "automatic":
        pristine_distorted = sparse_dir / "pre_gcp"
        if not pristine_distorted.exists():
            shutil.copytree(model0, pristine_distorted)
        pristine_text = sparse_dir / "pre_gcp_txt"
        pristine_text.mkdir(parents=True, exist_ok=True)
        run([colmap, "model_converter", "--input_path", str(model0), "--output_path", str(pristine_text), "--output_type", "TXT"], summary=summary, stage="Preparing automatic control points")
        if progress:
            progress.begin("control_points")
        if _is_tag_project(control_points_dir, gps_ref_path):
            automatic_model = _rerun_control_points(
                pristine_distorted, pristine_text, images_dir, control_points_dir, args.control_points_crs,
                gps_ref_path, dict(load_global_config("defaults.yml").get("control_points", {})),
                report_dir / "control_points_report.json", rtk=effective_rtk,
            )
        else:
            automatic_model = _automatic_control_points(
                pristine_distorted, pristine_text, images_dir, control_points_dir, args.control_points_crs,
                gps_ref_path, dict(load_global_config("defaults.yml").get("control_points", {})),
                report_dir / "control_points_report.json", rtk=effective_rtk, summary=summary, search=False,
            )
        if automatic_model is None:
            args.stop_after_alignment = True
            print("Automatic control-point quality gate did not pass. Waiting for control-point review.")
        else:
            model0 = automatic_model
            automatic_model_used = True
            # without GPS the control points are what places the model
            georeferenced = georeferenced or (
                not _is_tag_project(control_points_dir, gps_ref_path) and (
                    (sparse_dir.parent / "georeference.json").is_file() or _is_local_crs(args.control_points_crs)))

    tag_georeferenced = tag_gate_failed = False
    if args.apriltags and not georeferenced and not automatic_model_used and args.control_points_mode != "automatic":
        tags_started_at = time.perf_counter()
        try:
            if progress:
                progress.update(56, "Searching AprilTags")
            tag_result = _apriltag_step(
                model0, sparse_dir, images_dir, control_points_dir, report_dir,
                outlier_pct=float(load_global_config("defaults.yml").get("apriltags", {}).get("outlier_pct", 3.0)),
                crs=args.control_points_crs,
            )
            model0, tag_report = tag_result.model, tag_result.report
            summary.settings["apriltags"] = tag_report
            if tag_result.georeferenced:
                georeferenced = tag_georeferenced = True
            elif tag_result.gate_failed:
                tag_gate_failed = True
                args.stop_after_alignment = True
                print("AprilTag control-point quality gate did not pass. Waiting for control-point review.")
        except Exception as error:
            print(f"WARNING: AprilTag scaling failed, model stays unscaled: {error}")
        summary.record_stage("AprilTags", time.perf_counter() - tags_started_at)
    # The georeference state is final here; a skipped geometric refinement leaves the ETA now.
    _plan_geometry_refinement(progress, georeferenced)

    levelling_started_at = time.perf_counter()
    _release_sparse_intermediates(sparse_dir, model0)
    gravity_report = None
    if args.capture_type == "panorama_360" and bool(alignment_config.get("gravity_align_panorama", True)) and not tag_georeferenced:
        model0, gravity_report = _align_panorama_gravity(sparse_dir, model0, report_dir)
        summary.settings["gravity_alignment"] = gravity_report
        _transform_tag_report_to_gravity(report_dir / "apriltag_report.json", gravity_report)
    elif (
        args.capture_type == "camera" and getattr(args, "class_set", None) == "indoor"
        and bool(alignment_config.get("gravity_align_camera_indoor", True))
        and not tag_georeferenced and not georeferenced and not automatic_model_used
    ):
        try:
            model0, gravity_report = _align_camera_gravity(sparse_dir, model0, report_dir)
            summary.settings["gravity_alignment"] = gravity_report
            _transform_tag_report_to_gravity(report_dir / "apriltag_report.json", gravity_report)
        except Exception as error:  # noqa: BLE001 - an unlevelled model is still usable
            print(f"WARNING: Camera gravity alignment failed, the model keeps its orientation: {error}")
    model0 = _straighten_without_coordinates(
        args, alignment_config, sparse_dir, model0, report_dir, gravity_report, summary,
        # supplied control points count even when their gate failed or they come later: that step needs this frame
        has_coordinates=georeferenced or tag_gate_failed or args.control_points_mode != "none",
    )
    _write_final_model(sparse_dir, model0)
    summary.record_stage("Gravity alignment", time.perf_counter() - levelling_started_at)
    alignment_switch.publish(outdir)
    summary.times.publish()
    sparse_dir, report_dir = final_sparse_dir, final_report_dir
    model0 = sparse_dir / model0.name

    # 4) Undistort for dense stereo, this also writes a PINHOLE sparse model
    #    we can read as plain text for the camera poses.
    if progress:
        progress.begin("undistortion")
        progress.update(57, "Preparing dense reconstruction")
    _clear_stereo_cache(dense_dir)
    summary.times.start_over("Dense stereo")
    run([colmap, "image_undistorter",
         "--image_path", str(images_dir),
         "--image_list_path", str(image_list_path),
         "--input_path", str(model0),
         "--output_path", str(dense_dir),
         "--output_type", "COLMAP",
         "--max_image_size", str(dense_max_image_size)], summary=summary, stage="Preparing dense reconstruction")
    # a record of an earlier run would make --resume-dense-stereo compute the maps at that size
    _record_stereo_size(dense_dir, dense_max_image_size)
    cameras_replaced(outdir)
    # after the undistortion: the dense workspace now belongs to this alignment too
    (sparse_dir / FEATURES_RECORD).write_text(json.dumps(features, indent=2), encoding="utf-8")
    if args.control_points_mode == "automatic" and not automatic_model_used and _search_is_open(report_dir):
        if progress:
            progress.update(57, "Applying control points")
        searched_at = time.perf_counter()
        _automatic_control_points(
            sparse_dir / "pre_gcp", sparse_dir / "pre_gcp_txt", images_dir, control_points_dir, args.control_points_crs,
            gps_ref_path, dict(load_global_config("defaults.yml").get("control_points", {})),
            report_dir / "control_points_report.json", rtk=False, summary=summary,
        )
        summary.record_stage("Preparing automatic control points", time.perf_counter() - searched_at)
    if args.control_points_mode == "automatic":
        detections_path = control_points_dir / "detections.json"
        if detections_path.exists():
            _prepare_detections_for_resume(detections_path, control_points_dir / "observations.json", model0, dense_dir / "sparse")
    if progress:
        progress.update(62, "Preparing dense reconstruction")

    # Phase A makes the actual marker workspace available: undistorted images
    # and a PINHOLE TEXT model. It intentionally stops before dense stereo.
    if args.stop_after_alignment:
        dense_sparse_txt = dense_dir / "sparse_txt"
        dense_sparse_txt.mkdir(parents=True, exist_ok=True)
        run([colmap, "model_converter",
             "--input_path", str(dense_dir / "sparse"),
             "--output_path", str(dense_sparse_txt),
             "--output_type", "TXT"], summary=summary, stage="Preparing control points")
        if georeferenced and not tag_georeferenced:
            try:
                _write_camera_centre_georeference(
                    dense_sparse_txt, gps_ref_path, outdir / "georeference.json",
                    automatic_model_used=automatic_model_used,
                )
            except Exception as error:
                print(f"WARNING: Could not create GPS georeference: {error}")
        if progress:
            progress.finish()
            progress.update(100, "Waiting for control points")
        print("Undistortion finished. Waiting for control points before dense reconstruction.")
        summary.write("Waiting for control points")
        return

    # 5) Dense stereo
    if progress:
        progress.begin("dense_stereo")
        progress.update(62, "Building dense cloud")
    excluded_stereo_images = _run_dense_stereo(
        colmap, dense_dir, dense_config, dense_gpu_index, dense_num_iterations,
        dense_max_image_size, summary, capture_type=getattr(args, "capture_type", None),
    )
    summary.settings["dense_stereo_excluded_images"] = excluded_stereo_images
    if progress:
        progress.update(78, "Building dense cloud")

    # 6) Fusion -> fused.ply + fused.ply.vis
    if progress:
        progress.begin("dense_fusion")
        progress.update(78, "Fusing dense cloud")
    dense_dir.mkdir(parents=True, exist_ok=True)
    _fuse_dense(colmap, dense_dir, dense_config, getattr(args, "capture_type", None), summary,
        keep_depth_maps=_needs_depth_maps(args))
    if progress:
        progress.update(84, "Fusing dense cloud")

    # 7) Export the dense/sparse model as TEXT so classify.py can read poses
    #    without any COLMAP python bindings.
    dense_sparse_txt = dense_dir / "sparse_txt"
    dense_sparse_txt.mkdir(parents=True, exist_ok=True)
    if progress:
        progress.update(84, "Preparing classification")
    run([colmap, "model_converter",
         "--input_path", str(dense_dir / "sparse"),
         "--output_path", str(dense_sparse_txt),
         "--output_type", "TXT"], summary=summary, stage="Preparing classification")
    georeference_path = outdir / "georeference.json"
    if georeferenced and not tag_georeferenced:
        started_at = time.perf_counter()
        try:
            georeference = _write_camera_centre_georeference(
                dense_sparse_txt, gps_ref_path, georeference_path,
                automatic_model_used=automatic_model_used,
            )
        except Exception as error:
            print(f"WARNING: Could not create GPS georeference: {error}")
        else:
            if georeference is not None:
                summary.record_stage("Georeference", time.perf_counter() - started_at)
                summary.settings["georeference_residual_m"] = georeference["residual_m"]
                print(f"Georeference residuals: {format_residuals(georeference)}")
    if progress:
        progress.update(87, "Preparing classification")

    clear_outdated(outdir, "dense")  # cloud and text cameras are both there now
    # 8) SAM3 classification + multi-view voting
    classify_script = Path(__file__).resolve().parent / "classify.py"
    geometry_enabled = args.geometry_refinement == "1"
    classified_raw = classified_output.with_name("classified_raw.ply") if geometry_enabled else classified_output
    classified_scores = classified_output.parent / "classified_scores.npz"
    classified_output.parent.mkdir(parents=True, exist_ok=True)
    _ensure_if_compressed(dense_dir / "fused.ply")
    _ensure_if_compressed(dense_dir / "fused.ply.vis")
    if progress:
        progress.begin("classification")
        progress.update(87, "Classifying point cloud")
    classify_command = [sys.executable, str(classify_script),
         "--dense-dir", str(dense_dir),
         "--images-dir", str(dense_dir / "images"),
         "--model-dir", str(dense_sparse_txt),
         "--classes-json", str(args.classes_json),
         "--class-set", args.class_set,
         "--min-votes", str(args.min_votes),
         "--tile-size", str(args.sam_tile_size),
         "--tile-min-overlap", str(args.sam_tile_min_overlap),
         "--mode", args.classification_mode,
         "--engine", _classification_engine(args),
         "--background-threshold", str(args.background_threshold),
         "--query-threshold", str(args.query_threshold),
         "--summary-file", str(report_dir / "classification_summary.json"),
         "--out", str(classified_raw),
         *_labels_arguments(args, dense_dir), *_instance_arguments(args), *_depth_check_arguments(args), *_capture_arguments(args)]
    if args.threshold_sweep:
        classify_command.extend(["--threshold-sweep", args.threshold_sweep])
    if _writes_scores(args):
        classify_command.extend(["--scores-out", str(classified_scores)])
    if args.progress_file:
        classify_command.extend(["--progress-file", str(Path(args.progress_file).with_name("classification_progress.json"))])
    _discard_stale_instances(classified_raw)
    if not _writes_scores(args) and classified_scores.is_file():  # of an earlier run, its rows are other points
        os.replace(classified_scores, classified_scores.with_name("classified_scores_previous.npz"))
    run(classify_command, summary=summary, stage="SAM3 classification")
    _classify_outside(args, dense_dir, dense_sparse_txt, classified_output, summary)
    _snapshot_instances_safely(args, classified_raw)
    _cache_after_sam(args, dense_dir, classified_raw, classified_scores)
    _privacy_masks_stage(args, outdir, summary, progress)
    _refine_after_classification(args, dense_dir, classified_raw, classified_scores, summary, progress,
                                 report_dir=report_dir)
    if progress:
        progress.update(97, "Improving and filtering")

    if geometry_enabled:
        geometry_summary = report_dir / "geometry_summary.json"
        geometry_units = _geometry_refinement_possible(report_dir, georeferenced, classified_raw, getattr(args, "class_set", None))
        if geometry_units is not None:
            refine_script = Path(__file__).resolve().parent / "geometry" / "refine.py"
            _ensure_if_compressed(classified_raw)
            if _writes_scores(args):
                _ensure_if_compressed(classified_scores)
            if progress:
                progress.begin("geometry_refinement")
                progress.update(98, "Geometric refinement")
            run([
                sys.executable, str(refine_script),
                "--input", str(classified_raw),
                "--output", str(classified_output),
                "--classes-json", str(args.classes_json),
                "--class-set", args.class_set,
                "--engine", _classification_engine(args),
                *_geometry_config_args(report_dir),
                "--summary-file", str(geometry_summary),
                *(["--units-per-metre", str(geometry_units)] if geometry_units != 1.0 else []),
                *(["--scores", str(classified_scores)]
                  if _writes_scores(args) else []),
                *(["--progress-file", str(Path(args.progress_file).with_name("geometry_progress.json"))] if args.progress_file else []),
            ], summary=summary, stage="Geometric refinement")
        else:
            print("Geometric refinement skipped: reconstruction is not georeferenced and its scale is not known to be metric.")
            if progress and progress.estimator is not None:
                progress.estimator.skip_stage("geometry_refinement")
            shutil.copy2(classified_raw, classified_output)
            geometry_summary.parent.mkdir(parents=True, exist_ok=True)
            geometry_summary.write_text(json.dumps({"skipped": "not georeferenced"}, indent=2), encoding="utf-8")

    _attach_fine_terms(args, classified_scores, classified_output, summary)
    _attach_instances(args, classified_scores, classified_output, summary)
    _count_points(summary, "geometric_refinement", classified_output)
    _indoor_cleanup_stage(args, classified_scores, classified_output, summary, report_dir)
    _count_points(summary, "indoor_cleanup", classified_output)
    _level_fill_stage(args, classified_scores, classified_output, summary, report_dir, outdir, dense_dir)
    _count_points(summary, "level_fill", classified_output)
    _window_filter_stage(args, classified_scores, classified_output, summary, report_dir, outdir, dense_dir)
    _count_points(summary, "window_filter", classified_output)
    _class_refine_stage(args, classified_scores, classified_output, summary, report_dir, georeferenced)
    _count_points(summary, "class_refine", classified_output)
    _lines3d_stage(args, outdir, summary, report_dir, classified_output)
    export_classes = _join_outside(args, outdir, classified_output, summary)
    write_result_record(classified_output, dense_dir, summary.settings.get("depth_prior"))
    clear_outdated(outdir, "classified")
    _finish_run(args, outdir, summary, progress, dense_dir, classified_output, export_classes)


_AUTO_DXF_REQUEST: dict | None = None


def _request_auto_dxf(args) -> None:
    """Remember whether the final export stage was requested (``--auto-dxf 1``) for this process."""
    global _AUTO_DXF_REQUEST
    requested = getattr(args, "auto_dxf", "0") == "1"
    flurseg = (getattr(args, "classification_engine", "sam3") or "sam3") == "flurseg"
    _AUTO_DXF_REQUEST = {
        "enabled": requested and not flurseg,
        "flurseg": requested and flurseg,
        "project_dir": Path(args.outdir).resolve().parent,
        "progress_file": args.progress_file,
        "started": time.time(),
        "capture_type": getattr(args, "capture_type", ""),
        "class_set": getattr(args, "class_set", ""),
        "ai_review": {"SAMCLOUD_AI_REVIEW": getattr(args, "ai_review", None), "SAMCLOUD_AI_PROVIDER": getattr(args, "ai_provider", None),
                      "SAMCLOUD_AI_MODEL": getattr(args, "ai_model", None)},
    }


def _record_environment_stage(project_dir: Path, progress_file, result: dict | None, elapsed: float, error: Exception | None = None) -> None:
    """Add the final outdoor stage to reports without changing the completed pipeline run."""
    reports = project_dir / "reports"
    result = result if isinstance(result, dict) else {}
    steps = result.get("steps") if isinstance(result.get("steps"), dict) else {}
    statuses = {
        str(name): str(value.get("status", "unknown")) if isinstance(value, dict) else "unknown"
        for name, value in steps.items()
    }
    failures = [
        f"{name}: {value.get('error') or value.get('reason') or 'failed'}"
        for name, value in steps.items()
        if isinstance(value, dict) and value.get("status") == "failed"
    ]
    if error is not None:
        failures.append(str(error))
    status = "failed" if failures else "completed"
    report_path = Path(result.get("out_dir") or project_dir / "products" / "environment") / "environment_report.md"
    stage = {
        "status": status,
        "total_seconds": round(elapsed, 3),
        "steps": statuses,
        "report": str(report_path),
    }

    try:
        metrics_path = reports / "run_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        run_id = metrics.get("run_id") if isinstance(metrics, dict) else None
        metric_paths = [metrics_path]
        if run_id:
            metric_paths.append(reports / f"run_metrics_{run_id}.json")
        for path in metric_paths:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            data.setdefault("stage_seconds", {})["Umgebungsmodell"] = round(elapsed, 3)
            data.setdefault("settings", {})["environment_model"] = stage
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        pass

    lines = ["", "Umgebungsmodell", "-" * 16, f"Status: {status}", f"Bericht: {report_path}"]
    load_info = (steps.get("load") or {}).get("outputs") or {}
    if load_info.get("coordinates") == "LOCAL":
        lines.extend([load_info["note"], load_info["scale_source"]])
    lines.extend(f"{name}: {value}" for name, value in statuses.items())
    if failures:
        lines.append(f"WARNING [Umgebungsmodell] {'; '.join(failures)}")
    try:
        metrics = json.loads((reports / "run_metrics.json").read_text(encoding="utf-8"))
        run_id = metrics.get("run_id") if isinstance(metrics, dict) else None
        summary_paths = [reports / "run_summary.txt"]
        if run_id:
            summary_paths.append(reports / f"run_summary_{run_id}.txt")
        for path in summary_paths:
            if path.is_file():
                path.write_text(path.read_text(encoding="utf-8").rstrip() + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError):
        pass

    if progress_file:
        progress_path = Path(progress_file)
        try:
            payload = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.is_file() else {}
            if not isinstance(payload, dict):
                payload = {}
            payload.update({
                "percent": 100.0, "stage": "Umgebungsmodell", "detail": status,
                "stage_key": None, "updated_at": time.time(), "environment_model": stage, "export_until": None, "eta_seconds": 0.0,
            })
            progress_path.parent.mkdir(parents=True, exist_ok=True)
            progress_path.write_text(json.dumps(payload), encoding="utf-8")
        except (OSError, ValueError, TypeError):
            pass


def _learn_export(total: float, reviews: list[dict]) -> None:
    """Keep the times of the finished DXF/IFC and of its complete AI reviews for the next estimate."""
    if _ACTIVE_PROGRESS is None or _ACTIVE_PROGRESS.estimator is None:
        return
    seconds = sum(float(review.get("seconds") or 0) for review in reviews)
    complete = all(review.get("status") in ("ok", "no_changes") for review in reviews)
    _ACTIVE_PROGRESS.estimator.learn_export({"dxf_ifc": total - seconds, "ai_review": seconds if complete else 0.0})


def _environment_inputs(project_dir: Path) -> tuple[str, Path]:
    """Digest of what the environment model is made from, and where the digest of its last complete run is kept."""
    from samcloud.drone.project_settings import apply_overrides
    from samcloud.drone.contracts import load_drone_config

    products = Path(project_dir) / "products"
    digest = hashlib.sha256(json.dumps(apply_overrides(load_drone_config(), project_dir), sort_keys=True, default=str).encode())
    for path in (products / "classified" / "classified.ply", products / "georeference.json"):
        digest.update(path.name.encode())
        if path.is_file():
            with path.open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest(), products / "environment" / "made_from.txt"


def run_auto_dxf_stage() -> None:
    """Final stage after ``main()``: DXF/IFC or outdoor environment export, when requested and completed.

    run_metrics*.json and run_summary.txt are final at this point, so the pipeline's total time never
    contains the DXF/IFC time (the home page adds dxf_run_metrics.json separately). Never raises."""
    request = _AUTO_DXF_REQUEST
    if request and request.get("flurseg"):
        print("DXF/IFC export skipped: FlurSeg projects deliver point clouds only (DXF/IFC need SAM3).", flush=True)
        return
    if not request or not request["enabled"]:
        return
    for name, value in (request.get("ai_review") or {}).items():  # per-run AI choice, inherited by the DXF job processes
        if value is not None:
            os.environ[name] = str(value)
    if request.get("capture_type") == "drone_gps" or request.get("class_set") == "outdoor":
        from samcloud.assistant.limit_wait import working_clock  # waiting for the AI usage limit is no computing time

        started = working_clock()
        result = None
        error = None
        try:
            from samcloud.engine.auto_dxf import REVIEW_DETAIL, STAGE_TEXT, _write_progress, pipeline_run_completed
            if not pipeline_run_completed(request["project_dir"], request["started"]):
                return
            from samcloud.drone.run_environment import run_environment
            # finished steps count only for the same cloud, coordinates and settings (the AI review costs quota)
            inputs, record = _environment_inputs(request["project_dir"])
            progress_file = request["progress_file"] and Path(request["progress_file"])
            _write_progress(progress_file, STAGE_TEXT)
            same = record.is_file() and record.read_text(encoding="utf-8").strip() == inputs
            result = run_environment(request["project_dir"], steps=None, resume=same,
                                     progress=lambda _fraction, text: _write_progress(progress_file, STAGE_TEXT, REVIEW_DETAIL if text else ""))
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(inputs, encoding="utf-8")
            if not same:
                steps = result.get("steps") or {}
                if all(step.get("status") != "failed" for step in steps.values()):
                    review = steps.get("ai_review") or {}
                    _learn_export(working_clock() - started, [{**(review.get("outputs") or {}), "seconds": review.get("seconds")}])
        except Exception as caught:  # noqa: BLE001 - the classified cloud remains a valid successful result
            error = caught
            print(f"WARNING: Umgebungsmodell konnte nicht erstellt werden: {caught}", flush=True)
        finally:
            if result is not None or error is not None:
                _record_environment_stage(request["project_dir"], request["progress_file"], result, working_clock() - started, error)
                report_path = request["project_dir"] / "products" / "environment" / "environment_report.md"
                print(f"Umgebungsmodell-Bericht: {report_path}", flush=True)
        return
    try:
        from samcloud.engine.auto_dxf import run_after_pipeline
        result = run_after_pipeline(request["project_dir"], progress_file=request["progress_file"], not_before=request["started"])
        if result and result["status"] == "completed":
            _learn_export(result["total_seconds"], result.get("ai_review") or [])
    except Exception as error:
        print(f"DXF/IFC export (automatic) could not run: {error}", flush=True)


RUN_LOCK = "pipeline_run.lock"  # in products


@contextlib.contextmanager
def _only_complete_run(args):
    """One complete run per project: a second one would empty the working folder of the first.

    The system releases the lock when its process ends, also by a crash. Continuing a run never asks for it, it only
    records its process for the app.
    """
    from samcloud.core.processes import pid_reused, record_run

    if (args.reclassify or args.refine_from_cache or args.resume_after_control_points or args.resume_classification
            or args.resume_dense_stereo):
        record_run(Path(args.outdir), "refinement" if args.refine_from_cache else "splat"
                   if args.resume_classification and finished_cloud(Path(args.outdir).resolve()) else "classification"
                   if args.reclassify or args.resume_classification else "dense_cloud")
        yield
        return
    from samcloud.assistant.history import _try_lock, _unlock
    from samcloud.dxf.job_runner import is_process_alive

    path = Path(args.outdir).resolve() / RUN_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b", buffering=0) as handle:
        locked = _try_lock(handle)
        if not locked:  # held by another run, or a drive without locks: then the recorded process decides
            handle.seek(1)  # Windows does not let others read the locked first byte
            pid, _, started = handle.read().decode(errors="replace").strip().partition(" ")
            if pid.isdigit() and is_process_alive(int(pid)) and not pid_reused(int(pid), started):
                sys.exit(f"Dieses Projekt wird bereits verarbeitet (Prozess {pid}). Bitte warten, bis dieser Lauf fertig ist, oder ihn zuerst abbrechen.\n"
                         f"This project is already being processed (process {pid}). Please wait until that run is finished, or cancel it first.")
        try:
            handle.truncate(0)
            handle.write(f" {os.getpid()} {datetime.now().isoformat(timespec='seconds')}\n".encode())
            yield
        finally:
            if locked:
                _unlock(handle)


def run_cli() -> None:
    args = _argument_parser().parse_args()
    products = Path(args.outdir).resolve()
    with _only_complete_run(args):
        supersede_finished_cloud(products, not (args.resume_classification and finished_cloud(products)))
        main()
        run_auto_dxf_stage()
        forget_finished_cloud(products)  # nothing is left to continue


if __name__ == "__main__":
    run_cli()
