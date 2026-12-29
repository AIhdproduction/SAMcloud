# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Subprocess CLI jobs for DXF preview, alignment, level detection, generation, export, and orthophoto."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile

import numpy as np

from samcloud.bim.jobs import ifc_export_status, run_ifc_export
from samcloud.core.processes import process_started
from samcloud.dxf.alignment import estimate_alignment
from samcloud.dxf.assistant_hooks import apply_to_result_safely, edits_newer_than, ensure_applied_safely, level_key_of, levels_with_edits, reported_errors
from samcloud.dxf.cancel import CancelToken, Cancelled, ProgressCallback
from samcloud.dxf.config import LevelsConfig, load_dxf_config
from samcloud.dxf.las_source import Frame, plausibility_warnings, read_las_info
from samcloud.dxf.levels import LEVELS_DETECTOR_VERSION, Level, detect_levels
from samcloud.dxf.pipeline import cache_directory, generate_plan, is_stale, load_cached_result, save_cached_result
from samcloud.dxf.preview import create_preview
from samcloud.dxf.state import (
    LEVELS_DETECTED,
    LEVELS_USER,
    DxfProjectState,
    cloud_stamp,
    keep_previous_levels,
    load_state,
    mark_levels_detected,
    ortho_config_for,
    plan_settings_for,
    resolve_frame_origin,
    save_state,
)
from samcloud.dxf.text_language import current_dxf_language, dxf_file_language, export_plan_localized, normalize_dxf_language
from samcloud.dxf.writer import sanitize_dxf_name

if TYPE_CHECKING:
    from samcloud.ortho.build import OrthoResult


def build_orthophoto(*args: Any, **kwargs: Any) -> Any:
    """Module-level wrapper that lazily delegates to samcloud.ortho.build.build_orthophoto."""
    import samcloud.ortho.build

    return samcloud.ortho.build.build_orthophoto(*args, **kwargs)


def generate_clean_plan(*args: Any, **kwargs: Any) -> Any:
    """Lazily delegate to the orthophoto clean-plan generator for monkeypatchable jobs."""
    from samcloud.ortho.plan import generate_clean_plan as implementation

    return implementation(*args, **kwargs)


def segment_ortho(*args: Any, **kwargs: Any) -> Any:
    """Lazily delegate to orthophoto segmentation for monkeypatchable jobs."""
    from samcloud.ortho.segment import segment_ortho as implementation

    return implementation(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "OrthoError":
        from samcloud.ortho.build import OrthoError

        return OrthoError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class JobCancelToken(CancelToken):
    """CancelToken that cooperatively checks a cancel.flag file on disk."""

    def __init__(self, flag_path: Path) -> None:
        super().__init__()
        self._flag_path = flag_path

    def is_cancelled(self) -> bool:
        if super().is_cancelled():
            return True
        if self._flag_path.is_file():
            self.cancel()
            return True
        return False


def setup_job_logging(log_path: Path) -> logging.Logger:
    """Configure logging to products/dxf/job.log and console."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("samcloud.dxf.jobs")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def replace_with_retry(source: str | Path, target: Path, attempts: int = 50, delay: float = 0.02) -> None:
    """os.replace that tolerates a reader briefly holding the target open (Windows sharing violation)."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def write_job_status(
    status_file: Path,
    action: str,
    state: str,
    fraction: float,
    stage: str,
    message: str = "",
    started: str = "",
    finished: str | None = None,
    pid: int | None = None,
) -> None:
    """Write job status JSON atomically."""
    status_file.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "action": action,
        "state": state,
        "fraction": max(0.0, min(1.0, float(fraction))),
        "stage": stage,
        "message": message,
        "started": started,
        "finished": finished,
        "pid": pid if pid is not None else os.getpid(),
    }
    if state == "running":
        data["pid_started_at"] = process_started(data["pid"])
    payload = json.dumps(data, indent=2).encode("utf-8")
    descriptor, temp_path = tempfile.mkstemp(prefix=".status.", suffix=".tmp", dir=status_file.parent)
    try:
        with open(descriptor, "wb") as file:
            file.write(payload)
        replace_with_retry(temp_path, status_file)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


class _ProgressTracker:
    """Tracks the last reported progress fraction for cancellation recording."""

    def __init__(self) -> None:
        self.fraction: float = 0.0


def make_progress_callback(
    status_file: Path,
    cancel_flag: Path,
    action: str,
    started_iso: str,
    logger: logging.Logger,
    tracker: _ProgressTracker | None = None,
) -> ProgressCallback:
    """Build a ProgressCallback that polls cancel.flag and writes job_status.json."""
    def callback(fraction: float, stage: str) -> None:
        if tracker is not None:
            tracker.fraction = float(fraction)
        if cancel_flag.is_file():
            raise Cancelled(f"Job '{action}' cancelled via cancel.flag")
        logger.info(f"[{int(fraction * 100):3d}%] {stage}")
        write_job_status(
            status_file,
            action=action,
            state="running",
            fraction=fraction,
            stage=stage,
            started=started_iso,
            pid=os.getpid(),
        )
    return callback


def run_preview(
    project_dir: Path,
    las_path: Path,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
) -> None:
    """Generate voxel preview and LAS metadata with plausibility warnings."""
    dxf_dir = project_dir / "products" / "dxf"
    dxf_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(project_dir)

    logger.info("Reading LAS info...")
    info = read_las_info(las_path, progress=progress, cancel=cancel)

    factor = float(state.scale.get("factor", 1.0))
    # The frame origin is pinned in the state the first time it is chosen: stored alignment and levels stay valid when the
    # cloud is processed again and its rounded bounding-box minimum moves (resolve_frame_origin).
    origin = resolve_frame_origin(state, project_dir, info.frame.origin)
    if state.frame_origin is None or not np.allclose(state.frame_origin, origin):
        state.frame_origin = [float(value) for value in origin]
        save_state(project_dir, state)
    # Preview stores points in UNROTATED local frame (origin + scale only, rotation = identity)
    frame = Frame(origin=origin, scale_factor=factor)

    logger.info("Creating voxel preview...")
    preview = create_preview(las_path, frame, info=info, progress=progress, cancel=cancel)
    warnings = plausibility_warnings(info)

    # Save preview.npz atomically including used frame (origin, scale_factor)
    temp_npz = dxf_dir / ".preview.tmp.npz"
    arrays: dict[str, Any] = {
        "xyz": preview.xyz,
        "cls": preview.cls,
        "voxel_size": np.array(preview.voxel_size),
        "origin": np.asarray(frame.origin, dtype=np.float64),
        "scale_factor": np.float64(factor),
    }
    if preview.rgb is not None:
        arrays["rgb"] = preview.rgb
    np.savez_compressed(temp_npz, **arrays)
    os.replace(temp_npz, dxf_dir / "preview.npz")

    # Save las_info.json atomically
    las_info_dict = {
        "las_path": str(Path(las_path).resolve()),
        "point_count": info.point_count,
        "bounds_min": info.bounds_min.tolist(),
        "bounds_max": info.bounds_max.tolist(),
        "has_rgb": info.has_rgb,
        "class_histogram": {int(k): int(v) for k, v in info.class_histogram.items()},
        "profile": info.profile.profile_name if info.profile else None,
        "mode": info.mode,
        "warnings": warnings,
    }
    temp_json = dxf_dir / ".las_info.tmp.json"
    temp_json.write_text(json.dumps(las_info_dict, indent=2), encoding="utf-8")
    os.replace(temp_json, dxf_dir / "las_info.json")

    logger.info("Preview and LAS info written successfully.")


def _read_analysis_preview(path: Path, current_scale: float, logger: logging.Logger) -> tuple[np.ndarray, np.ndarray]:
    """Read the saved local points at the project scale."""
    with np.load(path) as data:
        xyz = data["xyz"]
        cls = data["cls"]
        stored_scale = float(data["scale_factor"]) if "scale_factor" in data else None
    if stored_scale is None:
        if not np.isclose(current_scale, 1.0, atol=1e-6):
            raise RuntimeError("Preview is stale, run Create preview again")
    elif not np.isclose(stored_scale, current_scale, atol=1e-6):
        if stored_scale <= 0:
            raise RuntimeError("Preview is stale, run Create preview again")
        logger.info(f"Rescaling preview points from factor {stored_scale} to {current_scale}")
        xyz = xyz * (current_scale / stored_scale)
    return xyz, cls


def _load_points_for_analysis(
    project_dir: Path,
    las_path: Path,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray]:
    """Load unrotated XYZ and classification points from preview.npz or generate preview."""
    state = load_state(project_dir)
    current_scale = float(state.scale.get("factor", 1.0))
    dxf_dir = project_dir / "products" / "dxf"
    preview_file = dxf_dir / "preview.npz"
    if preview_file.is_file():
        logger.info("Loading points from preview.npz...")
        return _read_analysis_preview(preview_file, current_scale, logger)

    logger.info("preview.npz not found; reading LAS directly...")
    info = read_las_info(las_path, cancel=cancel)
    frame = Frame(origin=resolve_frame_origin(state, project_dir, info.frame.origin), scale_factor=current_scale)
    preview = create_preview(las_path, frame, info=info, progress=progress, cancel=cancel)
    return preview.xyz, preview.cls


def run_align(
    project_dir: Path,
    las_path: Path,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
) -> None:
    """Estimate gravity alignment on unrotated points and persist to project state."""
    xyz, cls = _load_points_for_analysis(project_dir, las_path, progress, cancel, logger)
    from samcloud.scan_cad.project import is_scan_project

    if is_scan_project(project_dir):  # the scanner is levelled: only the plan rotation is estimated
        from samcloud.dxf.alignment import AlignmentResult, _rotation_z
        from samcloud.scan_cad.levels import wall_yaw

        yaw = wall_yaw(xyz[cls == 100, :2])
        alignment_result = AlignmentResult(_rotation_z(yaw), 0.0, float(np.degrees(yaw)), "scan_levelled", 0)
    else:
        logger.info("Estimating gravity alignment...")
        alignment_result = estimate_alignment(xyz, cls, progress=progress, cancel=cancel)

    state = load_state(project_dir)
    state.alignment = alignment_result.to_dict()
    save_state(project_dir, state)
    logger.info(f"Alignment complete: tilt={alignment_result.tilt_degrees:.2f} deg, yaw={alignment_result.yaw_degrees:.2f} deg.")


def run_levels(
    project_dir: Path,
    las_path: Path,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
) -> None:
    """Detect storeys and persist to project state."""
    xyz, cls = _load_points_for_analysis(project_dir, las_path, progress, cancel, logger)
    state = load_state(project_dir)
    before, meta = [dict(level) for level in state.levels], state.levels_meta

    logger.info("Detecting levels...")
    from samcloud.scan_cad.project import is_combined, is_scan_project

    if is_scan_project(project_dir) or is_combined(project_dir):  # stairs and yards around a house are no storeys
        from samcloud.scan_cad.levels import detect_scan_levels

        state.levels = detect_scan_levels(project_dir, state, xyz, cls, progress=progress, cancel=cancel)
    else:
        state.levels = _detect_state_levels(state, xyz, cls, cameras=_local_cameras(project_dir, state), progress=progress, cancel=cancel)
    from samcloud.dxf.storey_files import finish_replaced_storeys, keep_replaced_storeys, keep_storey_ids, set_storeys_aside

    if not is_scan_project(project_dir):  # a scan run sorts the files of its storeys itself
        state.levels = keep_storey_ids(before, state.levels)
    mark_levels_detected(state, las_path)
    if folder := keep_replaced_storeys(project_dir, before, meta, state.levels):
        logger.info(f"The storeys so far and their files are kept in {folder.relative_to(project_dir).as_posix()}.")
    from samcloud.assistant.storeys import save_storeys

    if aside := save_storeys(project_dir, state, before):
        logger.warning(f"Other storeys than before: the AI edits, requests and chat of {', '.join(aside.values())} no longer apply; "
                       "they are kept in products/assistant/deleted.")
        state.levels_meta["set_aside"] = aside  # the page tells the user
        save_state(project_dir, state)
    try:
        if not is_scan_project(project_dir):
            set_storeys_aside(project_dir, before, state.levels, folder)
        if folder:
            finish_replaced_storeys(folder)
    except OSError as error:  # opened in another program since the check: hidden, and the next job moves it first
        logger.warning(f"Files of a storey that is gone could not be put aside: {error}")
    logger.info(f"Detected {len(state.levels)} levels.")


def _local_cameras(project_dir: Path, state: DxfProjectState) -> np.ndarray | None:
    """Camera centres in the frame of the preview points (before the alignment), None when the project has no camera model."""
    from samcloud.core.scale_estimate import camera_centres

    centres = camera_centres(project_dir)
    origin = resolve_frame_origin(state, project_dir, None) if len(centres) else None
    return None if origin is None else (centres - origin) * float(state.scale.get("factor", 1.0))


def _detect_state_levels(
    state: DxfProjectState, xyz: np.ndarray, cls: np.ndarray, *, config: LevelsConfig | None = None, cameras: np.ndarray | None = None,
    progress: ProgressCallback | None = None, cancel: CancelToken | None = None,
) -> list[dict[str, Any]]:
    """Detect storeys in the aligned project frame and return their persisted representation."""
    if state.alignment and "rotation" in state.alignment:
        rot = np.asarray(state.alignment["rotation"], dtype=np.float64)
        xyz = xyz @ rot.T
        cameras = None if cameras is None else cameras @ rot.T

    detected = detect_levels(xyz, cls, config=config, cameras=cameras, progress=progress, cancel=cancel)
    return [
        {
            "id": lvl.id,
            "name": lvl.name,
            "floor_z": float(lvl.floor_z),
            "ceiling_z": float(lvl.ceiling_z) if lvl.ceiling_z is not None else None,
            "checked": True,
        }
        for lvl in detected
    ]


def _level_from_dict(item: dict[str, Any]) -> Level:
    """Rebuild a Level dataclass from a state dict."""
    return Level(
        id=item["id"],
        name=item["name"],
        floor_z=float(item["floor_z"]),
        ceiling_z=float(item["ceiling_z"]) if item.get("ceiling_z") is not None else None,
        point_count=0,
        confidence=1.0,
        low_confidence=False,
    )


def run_generate(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    mode: str | None = None,
) -> None:
    """Generate DXF vector plan for level or outdoor site and cache result."""
    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    mode = _effective_mode(mode, state.mode_override, info.mode)

    level_obj: Level | None = None
    if mode == "indoor":
        if not level_id:
            raise ValueError("Indoor plan generation requires an explicit level ID (--level <id>)")
        matched = next((lvl for lvl in state.levels if lvl["id"] == level_id), None)
        if matched is None:
            raise ValueError(f"Level '{level_id}' not found in state levels")
        level_obj = _level_from_dict(matched)

    settings = plan_settings_for(state, level_obj, base_frame=info.frame, project_directory=project_dir)
    target_cache_dir = cache_directory(las_path, level_obj, settings)

    logger.info(f"Generating plan: mode={mode}, level={level_obj.name if level_obj else 'site'}...")
    result = generate_plan(las_path, mode, level_obj, settings=settings, progress=progress, cancel=cancel)

    save_cached_result(result, target_cache_dir)
    logger.info(f"Cached result saved to {target_cache_dir}")


def _storey_source(project_dir: Path, las_path: Path, level_id: str | None) -> Path:
    """The storey's own cloud of a scan split into storeys (again, when an older version split it), else ``las_path``."""
    from samcloud.scan_cad.project import is_scan_project, storey_cloud
    from samcloud.scan_cad.run import PART_OF_RUN_ENV, refresh_storey_clouds

    if level_id and is_scan_project(project_dir) and not os.environ.get(PART_OF_RUN_ENV):  # a scan run did it before its storeys
        refresh_storey_clouds(project_dir, las_path)
    return storey_cloud(project_dir, level_id) or las_path


def _resolve_job_level(state: Any, mode: str, level_id: str | None, action: str) -> Level | None:
    if mode != "indoor":
        return None
    if not level_id:
        raise ValueError(f"Indoor {action} requires an explicit level ID (--level <id>)")
    matched = next((lvl for lvl in state.levels if lvl["id"] == level_id), None)
    if matched is None:
        raise ValueError(f"Level '{level_id}' not found in state levels")
    return _level_from_dict(matched)


def run_segment(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    mode: str | None = None,
    source: str = "combined",
) -> None:
    """Create cached orthophoto segmentation using the requested source."""
    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    effective_mode = _effective_mode(mode, state.mode_override, info.mode)
    level = _resolve_job_level(state, effective_mode, level_id, "segmentation")
    source = str(source or getattr(state, "segment_source", "combined"))
    logger.info(f"Segmenting orthophoto: source={source}, level={level.name if level else 'site'}...")
    result = segment_ortho(project_dir, level=level, source=source, progress=progress, cancel=cancel)
    logger.info(f"Orthophoto segmentation cached at {result.output_dir}")


def run_clean_plan(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    mode: str | None = None,
    source: str | None = None,
) -> None:
    """Generate the cached orthophoto-derived DXF clean plan."""
    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    effective_mode = _effective_mode(mode, state.mode_override, info.mode)
    level = _resolve_job_level(state, effective_mode, level_id, "clean-plan generation")
    logger.info(f"Generating orthophoto clean plan: mode={effective_mode}, level={level.name if level else 'site'}...")
    if source:
        from samcloud.ortho.plan import CleanPlanSettings, load_clean_plan_settings

        settings = replace(load_clean_plan_settings(), segment_source=str(source))
    else:
        settings = None
    result = generate_clean_plan(project_dir, level=level, mode=effective_mode, settings=settings, progress=progress, cancel=cancel, point_source=las_path)
    logger.info(f"Orthophoto clean plan cached at {result.project_name}")
    # plan_model.json was rewritten: re-apply the assistant's accepted edits (no-op without edits.json, never raises)
    ensure_applied_safely(project_dir, level_key_of(level), "clean_plan", logger)


def refine_openings_status(project_dir: Path, level_id: str | None) -> str:
    """'fresh' when openings_3d.json matches the plan walls AND the plan already contains it, else 'stale'/'missing'."""
    from samcloud.bim.openings3d import plan_has_current_openings, refine_status
    from samcloud.bim.openings3d.storeywindows import storey_windows_current

    status = refine_status(project_dir, level_id or "")
    if status == "fresh" and not (plan_has_current_openings(project_dir, level_id or "") and storey_windows_current(project_dir, level_id or "")):
        return "stale"
    return status


def _release_gpu(logger: logging.Logger, when: str) -> None:
    """Hand the GPU memory this job process no longer uses back (torch cache of the orthophoto / SAM3 scoring / photo
    voting; see samcloud.core.gpu_memory) so the AI review, the owner's other programs and later steps can use it.
    Only logs when something was released; never raises."""
    try:
        from samcloud.core.gpu_memory import describe_release, release_cuda_memory

        result = release_cuda_memory()
        if float(result.get("released_gb") or 0.0) >= 0.05:
            logger.info(f"GPU memory {when}: {describe_release(result)}")
    except Exception as exc:  # noqa: BLE001 - releasing memory is an optimisation
        logger.debug(f"GPU release {when} failed: {exc}")


def run_refine_openings(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    mode: str | None = None,
    source: str | None = None,
    force: bool = False,
) -> None:
    """Measure windows/doors on the wall planes (openings_3d.json); regenerate the clean plan once if the openings changed.

    The refinement fingerprint only contains the wall set, so the plan pass that applies the refined openings
    never triggers another refinement (no loop). Any refinement failure keeps the 2D openings.
    """
    from samcloud.bim.openings3d import plan_has_current_openings, refine_level_openings

    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    effective_mode = _effective_mode(mode, state.mode_override, info.mode)
    if effective_mode != "indoor":
        raise ValueError("Refine openings: indoor only")
    level = _resolve_job_level(state, effective_mode, level_id, "opening refinement")
    assert level is not None

    def inner(start: float, end: float) -> ProgressCallback:
        def callback(fraction: float, stage: str) -> None:
            if cancel.is_cancelled():
                raise Cancelled("Opening refinement cancelled")
            progress(start + (end - start) * max(0.0, min(1.0, float(fraction))), stage)

        return callback

    logger.info(f"Refining openings for level '{level.name}'...")
    # The refinement only writes openings_3d.json; plan_model.json is rewritten solely by run_clean_plan below, whose
    # assistant hook re-applies the edits. The early returns leave plan_model.json untouched (no hook needed there).
    outcome = refine_level_openings(project_dir, level.id, point_source=las_path, progress=inner(0.0, 0.6), cancel=cancel.is_cancelled, force=force)
    logger.info(f"Opening refinement: {outcome.status} (mode {outcome.mode or '-'}, {outcome.openings} openings, changed={outcome.changed}, {outcome.seconds:.1f} s) {outcome.message}".rstrip())
    _release_gpu(logger, "after the opening refinement")
    if outcome.status == "failed":
        logger.warning("Opening refinement failed; the plan keeps the 2D openings")
        return
    from samcloud.bim.openings3d.storeywindows import apply_storey_windows

    storey_windows = apply_storey_windows(project_dir, level.id)
    if storey_windows:
        logger.info(f"Opening refinement: {storey_windows} window(s) confirmed by the adjacent storey")
    if plan_has_current_openings(project_dir, level.id):
        progress(1.0, "Plan already contains the refined openings")
        return
    logger.info("Regenerating the clean plan with the refined openings...")
    run_clean_plan(project_dir, las_path, level_id, inner(0.6, 1.0), cancel, logger, mode=effective_mode, source=source)
    from samcloud.bim.openings3d.pipeline import refined_openings_applied

    applied, reason = refined_openings_applied(project_dir, level.id)
    if not applied:
        # The plan silently stays the unrefined pass 1 (2D openings) otherwise; say so loudly (a code or config change during
        # the run makes the pass-1 snapshot stale, then the refined openings are not applied).
        logger.warning(f"REFINED OPENINGS NOT APPLIED for level '{level.name}': the plan keeps the unrefined pass-1 openings ({reason})")


def run_export(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    mode: str | None = None,
    variant: str = "pointcloud",
    language: str | None = None,
    allow_stale_plan: bool = False,
    out_dir: Path | None = None,
) -> None:
    """Export DXF files from cached results into products/dxf/export/.

    ``out_dir`` writes the files there instead and leaves the project's export and its manifest as they are (project share:
    the drawing in the second language).

    ``language`` ("de" / "en") writes every DXF text in that language (``samcloud.dxf.text_language``; the cached
    result stays unchanged) and records it in ``last_export.json``. ``None`` is the language of the app: the cached labels mix
    both languages.

    ``allow_stale_plan`` (only the AI assistant's export after accept / undo, CLI ``--assistant``): a cached result
    whose settings / code fingerprint no longer matches is exported anyway (outlines -> assistant edits -> language ->
    DXF as usual) instead of failing; ``last_export.json`` then records ``plan_stale``. A missing cache still fails.
    The default keeps the normal export exactly as before.
    """
    requested_language = normalize_dxf_language(language)
    if language is not None and requested_language is None:
        raise ValueError(f"Unsupported DXF text language: {language!r}")
    requested_language = requested_language or current_dxf_language() or "de"
    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    mode = _effective_mode(mode, state.mode_override, info.mode)
    dxf_dir = project_dir / "products" / "dxf"
    export_dir = dxf_dir / "export"
    coordinates = state.view.get("coordinates", "local")

    levels_to_export: list[Level | None] = []
    if mode == "indoor":
        if level_id:
            matched = next((lvl for lvl in state.levels if lvl["id"] == level_id), None)
            if matched is None:
                raise ValueError(f"Level '{level_id}' not found in state levels")
            levels_to_export.append(_level_from_dict(matched))
        else:
            checked = [lvl for lvl in state.levels if lvl.get("checked", True)]
            if not checked:
                checked = state.levels
            for item in checked:
                levels_to_export.append(_level_from_dict(item))
            if not levels_to_export:
                raise RuntimeError("No indoor levels defined in state to export")
    else:
        levels_to_export.append(None)

    if variant not in {"pointcloud", "ortho"}:
        raise ValueError("variant must be 'pointcloud' or 'ortho'")

    # First verify every checked level has a cache and is not stale; fail before writing anything
    plan_stale = False
    for lvl in levels_to_export:
        if cancel.is_cancelled():
            raise Cancelled("Job 'export' cancelled")
        settings = plan_settings_for(state, lvl, base_frame=info.frame, project_directory=project_dir)
        if variant == "ortho":
            from samcloud.ortho.plan import clean_plan_cache_dir, clean_plan_fingerprint

            cache_dir = clean_plan_cache_dir(project_dir, lvl)
        else:
            cache_dir = cache_directory(las_path, lvl, settings)
        level_label = lvl.name if lvl else "site"
        result_path = cache_dir / "result.json"
        if not result_path.is_file():
            raise RuntimeError(f"No cached result found for level '{level_label}' in {cache_dir}. Run generate first.")
        cached_result = load_cached_result(cache_dir)
        # Generation records the LAS provenance profile, so compare against that (profile_name=None);
        # a profile chosen manually for a LAS without provenance must not make every cache stale.
        if allow_stale_plan:
            if _cached_plan_is_stale(project_dir, state, lvl, variant, cached_result, settings):
                plan_stale = True
                logger.warning(f"Cached plan for level '{level_label}' is stale; the assistant export uses it as it is.")
        elif variant == "ortho":
            from samcloud.ortho.plan import load_clean_plan_settings
            from samcloud.ortho.segment import load_segment_result

            clean_settings = replace(load_clean_plan_settings(), segment_source=state.segment_source)
            if load_segment_result(project_dir, lvl, state.segment_source) is None:
                clean_settings = None
            if cached_result.settings_fingerprint != clean_plan_fingerprint(project_dir, lvl, clean_settings):
                raise RuntimeError(f"Cached clean plan for level '{level_label}' is stale. Run clean_plan first.")
        elif is_stale(cached_result, settings, level=lvl, profile_name=None):
            raise RuntimeError(f"Cached result for level '{level_label}' in {cache_dir} is stale. Run generate first.")

    from samcloud.pointcloud.georeference import local_scan_origin

    scan_origin = local_scan_origin(project_dir)
    # Export into a temp dir and move DXF files into products/dxf/export/ only when all succeeded
    with tempfile.TemporaryDirectory(prefix=".export.", dir=out_dir or dxf_dir) as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        exported_files: list[Path] = []
        untranslated: list[str] = []
        assistant_reports: list[dict[str, Any]] = []
        plan_sync_reports: list[dict[str, Any]] = []
        total = len(levels_to_export)

        for idx, lvl in enumerate(levels_to_export):
            # Check cancel before each level
            if cancel.is_cancelled():
                raise Cancelled("Job 'export' cancelled")

            settings = plan_settings_for(state, lvl, base_frame=info.frame, project_directory=project_dir)
            if variant == "ortho":
                from samcloud.ortho.plan import clean_plan_cache_dir

                cache_dir = clean_plan_cache_dir(project_dir, lvl)
            else:
                cache_dir = cache_directory(las_path, lvl, settings)
            logger.info(f"Loading cached result from {cache_dir}...")
            cached_result = replace(load_cached_result(cache_dir), project_name=project_dir.name)
            if variant == "ortho":  # furniture outlines = plan projection of the 3D reconstruction (plan_model.json beside the result)
                from samcloud.bim.furniture_recon.dxf_outline import apply_reconstructed_outlines

                cached_result = apply_reconstructed_outlines(cached_result, cache_dir)
                # then the assistant's accepted edits (texts stay pipeline German; the translation below covers them)
                cached_result, assistant_report = apply_to_result_safely(cached_result, project_dir, level_key_of(lvl), logger)
                if assistant_report is not None:
                    assistant_reports.append(assistant_report)
                # DXF = IFC: walls, openings, rooms and furniture drawn from plan_model.json via the IFC scene, element ids as
                # XDATA (samcloud.dxf.plan_sync; config plan_sync.enabled; never raises, falls back to the cached drawing)
                from samcloud.dxf.plan_sync import plan_and_scene, plan_synced_result, sync_summary

                cached_result, sync_report = plan_synced_result(cached_result, cache_dir, logger)
                if sync_report is not None:
                    plan_sync_reports.append(sync_summary(sync_report, level_key_of(lvl)))
                    loaded = None if sync_report.get("error") else plan_and_scene(cache_dir / "plan_model.json")
                    if loaded is not None:  # where the drawing (= the IFC) departs from the plan
                        from samcloud.bim.as_built import export_deviations

                        texts = export_deviations(project_dir, level_key_of(lvl), *loaded)["texts"]
                        plan_sync_reports[-1]["deviations"] = texts
                        for text in texts:
                            logger.warning(f"Level '{level_key_of(lvl)}' is not drawn as in the plan: {text}")
                    logger.info(f"DXF drawn from the plan model: {plan_sync_reports[-1]}")
            if scan_origin is not None:  # laser scan in a local system: original coordinates = those of the scan file
                frame = cached_result.frame
                cached_result = replace(cached_result, frame=replace(frame, origin=frame.origin + scan_origin))
            dest, missing = export_plan_localized(cached_result, temp_dir, requested_language, coordinates=coordinates)
            untranslated.extend(text for text in missing if text not in untranslated)
            if missing:
                logger.warning(f"{len(missing)} DXF text(s) without a '{requested_language}' translation kept as they are: {missing[:10]}")
            if variant == "ortho":
                clean_dest = dest.with_name(f"{dest.stem}_clean{dest.suffix}")
                os.replace(dest, clean_dest)
                dest = clean_dest
            exported_files.append(dest)
            logger.info(f"Rendered temporary DXF to {dest}")
            progress((idx + 0.9) / total, f"Rendered {dest.name}")

        if cancel.is_cancelled():
            raise Cancelled("Job 'export' cancelled")

        if out_dir is not None:
            for temp_file in exported_files:
                replace_with_retry(temp_file, out_dir / temp_file.name)
            return
        export_dir.mkdir(parents=True, exist_ok=True)
        final_files: list[Path] = []
        for temp_file in exported_files:
            target = export_dir / temp_file.name
            replace_with_retry(temp_file, target)
            if not target.is_file():
                raise RuntimeError(f"DXF export did not reach the export folder: {target}")
            final_files.append(target)
            logger.info(f"Moved exported DXF to {target}")
        assistant_kwargs: dict[str, Any] = {"assistant": assistant_reports} if assistant_reports else {}
        if plan_sync_reports:
            assistant_kwargs["plan_sync"] = plan_sync_reports
        if allow_stale_plan:
            assistant_kwargs["plan_stale"] = plan_stale
        write_export_manifest(export_dir, final_files, coordinates, language=requested_language, untranslated=untranslated,
                              variant=variant, level=level_id, **assistant_kwargs)
        if variant == "ortho" and not os.environ.get("SAMCLOUD_SCAN_RUN"):
            from samcloud.scan_cad.drawing import write_site_drawings

            try:  # a plan drawn again has lost its surroundings
                write_site_drawings(project_dir)
            except Exception as error:  # noqa: BLE001 - the storey plan itself is exported
                logger.warning(f"The surroundings could not be added to the plans: {type(error).__name__}: {error}")

        progress(1.0, f"Exported {len(exported_files)} DXF file(s)")


def _cached_plan_is_stale(project_dir: Path, state: Any, level: Level | None, variant: str, cached_result: Any, settings: Any) -> bool:
    """Freshness check of ``run_export`` that never raises (assistant exports): True when the cached plan counts as
    stale or its inputs (orthophoto / segmentation) can no longer be fingerprinted."""
    try:
        if variant == "ortho":
            from samcloud.ortho.plan import clean_plan_fingerprint, load_clean_plan_settings
            from samcloud.ortho.segment import load_segment_result

            clean_settings = replace(load_clean_plan_settings(), segment_source=state.segment_source)
            if load_segment_result(project_dir, level, state.segment_source) is None:
                clean_settings = None
            return cached_result.settings_fingerprint != clean_plan_fingerprint(project_dir, level, clean_settings)
        return bool(is_stale(cached_result, settings, level=level, profile_name=None))
    except Exception:  # noqa: BLE001 - e.g. the segmentation is gone: the cached plan itself is still exportable
        return True


def run_export_ifc(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    mode: str | None = None,
) -> None:
    """Export the level's IFC model and viewer assets into products/bim/<level>/."""
    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    effective_mode = _effective_mode(mode, state.mode_override, info.mode)
    if effective_mode != "indoor":
        raise ValueError("IFC export: indoor only for now")
    level = _resolve_job_level(state, effective_mode, level_id, "IFC export")
    assert level is not None
    logger.info(f"Exporting IFC for level '{level.name}'...")
    manifest = run_ifc_export(project_dir, level.id, progress, cancel.is_cancelled)
    logger.info(f"IFC export finished: {manifest['ifc']} (IDS failures: {manifest['ids_failures']})")
    from samcloud.dxf.writer3d import export_level_3d_dxf

    export_level_3d_dxf(project_dir, level.id, level.name, logger)  # 3D DXF of the IFC; logs a warning on failure, never raises
    if os.environ.get("SAMCLOUD_SCAN_RUN"):  # samcloud.scan_cad.run writes it once after all storeys
        return
    for other_level in levels_with_edits(project_dir):  # the combined IFC reads every level's plan_model.json
        if other_level != level.id:
            ensure_applied_safely(project_dir, other_level, "building_ifc", logger)
    if _site_built(project_dir, progress, logger):
        return
    try:  # combined multi-storey IFC, only when the project has more than one level (never fatal)
        from samcloud.bim.building_export import export_building_ifc

        building = export_building_ifc(project_dir)
        if building is not None:
            logger.info(f"Building IFC: {building.get('ifc') or 'not written'} ({building.get('reason') or ', '.join(building.get('levels', []))})")
    except Exception:  # noqa: BLE001 - the per-level IFC is complete without the combined file
        logger.warning("combined building IFC could not be written", exc_info=True)


def _site_built(project_dir: Path, progress: ProgressCallback, logger: logging.Logger) -> bool:
    """Storeys computed by hand of a capture with inside and outside: make the missing or outdated surroundings with their
    IFC and drawings.  False when there is nothing to make (the caller then writes the building IFC)."""
    from samcloud.bim.building_export import level_plan_models
    from samcloud.engine.auto_dxf import SITE_LATER_ENV
    from samcloud.scan_cad.outdoor import build_site, site_wanted

    try:
        if os.environ.get(SITE_LATER_ENV) or not site_wanted(project_dir, level_plan_models(project_dir)):
            return False
        progress(0.9, "Surroundings of the building")
        result = build_site(project_dir, {"ai_review": False})  # an export never starts a review of its own
    except Exception:  # noqa: BLE001 - the per-level IFC is complete without the surroundings
        logger.warning("the surroundings could not be made", exc_info=True)
        return False
    logger.info(f"Surroundings: {result['status']} ({result.get('reason') or 'complete'})")
    return True


def run_ortho(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    mode: str | None = None,
) -> None:
    """Create true orthophoto for level or outdoor site and cache result."""
    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    mode = _effective_mode(mode, state.mode_override, info.mode)

    level_obj: Level | None = None
    if mode == "indoor":
        if not level_id:
            raise ValueError("Indoor orthophoto generation requires an explicit level ID (--level <id>)")
        matched = next((lvl for lvl in state.levels if lvl["id"] == level_id), None)
        if matched is None:
            raise ValueError(f"Level '{level_id}' not found in state levels")
        level_obj = _level_from_dict(matched)

    config = ortho_config_for(state)
    level_label = level_obj.name if level_obj else "site"
    logger.info(f"Building orthophoto: mode={mode}, level={level_label}...")
    result = build_orthophoto(project_dir, level=level_obj, config=config, progress=progress, cancel=cancel)
    logger.info(f"Orthophoto successfully built in {result.output_dir}")


def preview_status(project_dir: Path, las_path: Path) -> str:
    """Return whether the cached preview belongs to the current point source."""
    preview_file = project_dir / "products" / "dxf" / "preview.npz"
    info_file = project_dir / "products" / "dxf" / "las_info.json"
    if not preview_file.is_file() or not info_file.is_file():
        return "missing"
    try:
        info = json.loads(info_file.read_text(encoding="utf-8"))
        stored_path = Path(str(info.get("las_path", ""))).resolve()
        if stored_path != las_path.resolve() or preview_file.stat().st_mtime_ns < las_path.stat().st_mtime_ns:
            return "stale"
    except (OSError, ValueError, TypeError):
        return "stale"
    return "ok"


NO_LEVELS_STORED = "no storeys stored"
LEVEL_KEEP_TOLERANCE_M = 0.05  # the same storey: a smaller height change moves no wall / opening an assistant edit refers to
LEVEL_RENUMBERED_M = 1.0  # storeys are at least 2 m apart: an id whose floor moved farther now names another storey


def levels_redetect_reason(project_dir: Path, las_path: Path) -> str | None:
    """Why the stored storeys must be detected again before an automatic export, or None to keep them.

    Storeys are detected from the classified cloud (floor / ceiling peaks of the class histogram), so a re-classified cloud
    (new labels, a removed fake floor) makes automatically detected storeys stale, and so does a newer detector
    (``LEVELS_DETECTOR_VERSION``); a newer detector alone keeps storeys with assistant edits unless it only adds storeys.
    They are never replaced when the user edited them on the DXF/IFC page. In legacy projects the saved preview can verify
    the original detection; otherwise the storeys are kept and a detection that finds more of them is only logged.
    """
    state = load_state(project_dir)
    meta = state.levels_meta
    if meta is not None and meta.get("source") == LEVELS_USER:
        return None
    if not state.levels:
        return NO_LEVELS_STORED
    if meta is not None:
        stored = meta.get("cloud")
        current = cloud_stamp(las_path)
        if meta.get("source") == LEVELS_DETECTED and stored is not None and current is not None and list(stored) != current:
            return "the point cloud changed since the storeys were detected"
        if meta.get("source") == LEVELS_DETECTED and _detector_version(meta) < LEVELS_DETECTOR_VERSION and (
            not levels_with_edits(project_dir) or _detection_only_adds_levels(project_dir, las_path, state)
        ):
            return f"the storey detection was improved (version {_detector_version(meta)} -> {LEVELS_DETECTOR_VERSION})"
        return None

    reason = _legacy_redetect_reason(project_dir, state)
    if reason is None:
        _log_missing_legacy_levels(project_dir, state)
    return reason


def _log_missing_legacy_levels(project_dir: Path, state: DxfProjectState) -> None:
    """Tell the user when the kept storeys of a legacy project are fewer than the detection finds (deleted by the user, or
    never found by the old detector: the state cannot tell)."""
    try:
        xyz, cls = _read_analysis_preview(project_dir / "products" / "dxf" / "preview.npz", float(state.scale.get("factor", 1.0)),
                                          logging.getLogger(__name__))
        found = len(_detect_state_levels(state, xyz, cls, cameras=_local_cameras(project_dir, state)))
    except (OSError, EOFError, BadZipFile, KeyError, IndexError, TypeError, ValueError, RuntimeError):
        return
    if found > len(state.levels):
        logging.getLogger("samcloud.dxf.jobs").warning(  # the job logger: this module runs as __main__ in a job
            f"The detection finds {found} storeys, stored are {len(state.levels)}. The stored storeys are kept (it is unknown "
            "whether storeys were deleted); use \"Detect storeys again\" on the DXF/IFC page to get all of them.")


def _legacy_redetect_reason(project_dir: Path, state: DxfProjectState) -> str | None:
    """Reason to replace storeys stored before ``levels_meta`` existed: only when they are exactly the old detector's output."""
    if levels_with_edits(project_dir):
        return None
    for index, level in enumerate(state.levels, 1):
        if level.get("id") != f"level_{index}" or level.get("name") != str(index) or not level.get("checked", True):
            return None

    # The old detector kept peaks on the ceiling. Reproduce its output to distinguish height edits and deleted storeys.
    preview = project_dir / "products" / "dxf" / "preview.npz"
    legacy = replace(load_dxf_config().levels, fake_floor_below_ceiling_m=0.0, fake_floor_above_ceiling_m=0.0)
    try:
        xyz, cls = _read_analysis_preview(preview, float(state.scale.get("factor", 1.0)), logging.getLogger(__name__))
        original = _detect_state_levels(state, xyz, cls, config=legacy)
    except (OSError, EOFError, BadZipFile, KeyError, IndexError, TypeError, ValueError, RuntimeError):
        return None  # The original heights cannot be verified.
    if state.levels == original:
        return "legacy storeys match the original automatic detection"
    return None


def _detector_version(meta: dict[str, Any]) -> int:
    """Detector version that found the stored storeys; 0 when it was not recorded (or is unreadable)."""
    value = meta.get("detector")
    return value if isinstance(value, int) else 0


def _detection_only_adds_levels(project_dir: Path, las_path: Path, state: DxfProjectState) -> bool:
    """True when detecting again on the current preview adds storeys and leaves every stored one (id, floor, ceiling) and the
    plan alignment as they are: assistant edits are keyed by level id and measured in the aligned plan frame."""
    if preview_status(project_dir, las_path) != "ok":
        return False  # another preview than the storeys were detected from: the result cannot be predicted
    logger = logging.getLogger(__name__)
    try:
        xyz, cls = _read_analysis_preview(project_dir / "products" / "dxf" / "preview.npz", float(state.scale.get("factor", 1.0)), logger)
        alignment = estimate_alignment(xyz, cls).to_dict()
        if not np.allclose((state.alignment or {}).get("rotation", np.eye(3)), alignment["rotation"], atol=1e-4):
            return False
        found = {level["id"]: level for level in _detect_state_levels(
            replace(state, alignment=alignment), xyz, cls, cameras=_local_cameras(project_dir, state))}
        return len(found) > len(state.levels) and all(
            level["id"] in found and all(_same_height(level.get(key), found[level["id"]][key]) for key in ("floor_z", "ceiling_z"))
            for level in state.levels
        )
    except (OSError, EOFError, BadZipFile, KeyError, IndexError, TypeError, ValueError, RuntimeError):
        return False


def _same_height(first: float | None, second: float | None) -> bool:
    if first is None or second is None:
        return first is second
    return abs(float(first) - float(second)) <= LEVEL_KEEP_TOLERANCE_M


def refresh_stale_levels(
    project_dir: Path, las_path: Path, level_id: str | None, progress: ProgressCallback, cancel: CancelToken, logger: logging.Logger,
    *, mode: str | None = None,
) -> None:
    """Detect stale storeys again before the page computes ``level_id``, by the rule of the automatic export
    (:func:`levels_redetect_reason`). A failed detection is logged and the stored storeys are used; ValueError when
    ``level_id`` names another storey afterwards."""
    selected = next((level for level in load_state(project_dir).levels if level["id"] == level_id), None)
    reason = levels_redetect_reason(project_dir, las_path) if selected is not None else None
    if reason is None:
        return
    logger.info(f"Detecting storeys again: {reason}.")
    keep_previous_levels(project_dir, reason)
    try:
        run_prepare_levels(project_dir, las_path, lambda _fraction, stage: progress(0.0, stage), cancel, logger, mode=mode, force=True)
    except Cancelled:
        raise
    except Exception:  # noqa: BLE001 - the stored storeys still give a valid export
        logger.warning("Storeys could not be detected again; the stored storeys are used.", exc_info=True)
        return
    current = next((level for level in load_state(project_dir).levels if level["id"] == level_id), None)
    if current is None or abs(float(current["floor_z"]) - float(selected["floor_z"])) > LEVEL_RENUMBERED_M:
        raise ValueError("The storeys were detected again and changed; choose the storey and start again.")


def workflow_step_status(project_dir: Path, level_id: str | None, source: str) -> dict[str, str]:
    """Read the controller's cache freshness decisions without starting any work.

    The simple workflow must agree with the status chips, so this deliberately
    uses their controller methods instead of reimplementing fingerprint logic.
    """
    from samcloud.app.dxf_controller import DxfPageController

    controller = DxfPageController(project_dir)
    return {
        "ortho": controller.ortho_status(level_id),
        "segment": controller.segment_status(level_id, source),
        "clean_plan": controller.plan_status(level_id, "ortho"),
    }


def _step_progress(
    progress: ProgressCallback,
    cancel: CancelToken,
    index: int,
    total: int,
    name: str,
) -> ProgressCallback:
    """Map one inner job's 0..1 progress into the combined workflow range."""
    start = (index - 1) / total
    span = 1.0 / total

    def callback(fraction: float, stage: str) -> None:
        if cancel.is_cancelled():
            raise Cancelled("Combined job cancelled")
        bounded = max(0.0, min(1.0, float(fraction)))
        progress(start + bounded * span, f"Step {index}/{total}: {name} – {stage}")

    return callback


def _run_workflow_steps(
    steps: list[tuple[str, Any, bool | Any]],
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    timings: dict[str, float] | None = None,
    reused: list[str] | None = None,
) -> None:
    """Run or skip ordered workflow steps while keeping overall progress monotonic.

    When ``timings`` is given, each step's wall seconds are stored in it as soon as the step ends
    (skipped steps count 0; waiting for the AI usage limit does not count), so a caller still has them after a failure or
    cancel."""
    from samcloud.assistant.limit_wait import working_clock

    total = len(steps)
    for index, (name, operation, skip_when) in enumerate(steps, start=1):
        if cancel.is_cancelled():
            raise Cancelled("Combined job cancelled")
        report = _step_progress(progress, cancel, index, total, name)
        if bool(skip_when() if callable(skip_when) else skip_when):
            logger.info(f"{name}: skipped (up to date)")
            report(1.0, "skipped (up to date)")
            if timings is not None:
                timings[name] = 0.0
            if reused is not None:
                reused.append(name)
            continue
        report(0.0, "starting")
        step_started = working_clock()
        try:
            operation(report)
        finally:
            if timings is not None:
                timings[name] = round(working_clock() - step_started, 3)
        if cancel.is_cancelled():
            raise Cancelled("Combined job cancelled")
        report(1.0, "complete")


def run_prepare_levels(
    project_dir: Path,
    las_path: Path,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    *,
    mode: str | None = None,
    force: bool = False,
) -> None:
    """Create an indoor preview, alignment, and storey list in one job."""
    state = load_state(project_dir)
    # Automatic export enters this job with an empty selection after every storey was unchecked or deleted.
    if not any(level.get("checked", True) for level in state.levels) and (
        state.levels or (getattr(state, "levels_meta", None) or {}).get("source") == LEVELS_USER or levels_with_edits(project_dir)
    ):
        logger.info("Keeping the empty storey selection.")
        return
    info = read_las_info(las_path, cancel=cancel)
    if _effective_mode(mode, state.mode_override, info.mode) != "indoor":
        raise ValueError("Detect storeys is only available for indoor projects")
    _run_workflow_steps(
        [
            ("Create preview", lambda report: run_preview(project_dir, las_path, report, cancel, logger), not force and preview_status(project_dir, las_path) == "ok"),
            ("Align to gravity", lambda report: run_align(project_dir, las_path, report, cancel, logger), False),
            ("Detect storeys", lambda report: run_levels(project_dir, las_path, report, cancel, logger), False),
        ],
        progress,
        cancel,
        logger,
    )


def dxf_run_metrics_path(project_dir: Path) -> Path:
    """Location of the durable timing record of the latest run_all job."""
    return Path(project_dir) / "reports" / "dxf_run_metrics.json"


def write_dxf_run_metrics(project_dir: Path, metrics: dict[str, Any]) -> Path:
    """Write the run_all timing record atomically (temp file + replace)."""
    from samcloud.engine.step_times import merge_dxf_metrics

    target = dxf_run_metrics_path(project_dir)
    merged = merge_dxf_metrics(project_dir, metrics, _read_manifest(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(".dxf_run_metrics.tmp.json")
    temporary.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    os.replace(temporary, target)
    return target


def run_all(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    *,
    mode: str | None = None,
    source: str = "combined",
    force: bool = False,
    language: str | None = None,
    ai_review: bool | None = None,
    ai_provider: str | None = None,
    ai_model: str | None = None,
    ai_review_fresh: bool | str = False,
    refresh_levels: bool = False,
    ai_second_pass: str | None = None,
) -> None:
    """Build the selected target's orthophoto, clean plan, and DXF export (+ IFC when indoor).

    ``language`` is the DXF text language (see ``run_export``); an export in another language is not fresh.

    Indoor runs include the automatic AI review (``samcloud.dxf.ai_review``) between the opening refinement and the DXF
    export when the user's AI settings switch it on; ``ai_review`` (CLI ``--ai-review 0|1``) overrides that for this
    run, ``ai_provider`` / ``ai_model`` replace the stored provider / model for this run only. ``ai_review_fresh`` (CLI
    ``--ai-review-fresh 1``) runs a fresh review: the review stamp is ignored and the earlier automatic-review edits are
    undone through the History first (user edits stay); it implies ``ai_review`` unless that is False. The review never
    fails the job; its one-line token summary ends the job log.

    ``refresh_levels`` (CLI ``--refresh-levels``, the DXF page) detects stale storeys again first
    (:func:`refresh_stale_levels`); the automatic export does that itself, once before its first storey.

    ``ai_second_pass`` (CLI ``--ai-second-pass``, the automatic export's extra pass of a level) keeps the AI co-decision
    as configured but reuses its answers of the first pass; ``"reviewed"`` also skips the AI review (done in that pass).

    The wall time and per-step seconds are recorded in reports/dxf_run_metrics.json, also on failure (with the review
    report as ``ai_review``)."""
    started_at = datetime.now(timezone.utc).isoformat()
    from samcloud.assistant import limit_wait

    started_clock, waited_before = limit_wait.working_clock(), limit_wait.waited()
    shown: dict[str, Any] = {"fraction": 0.0, "stage": "Starting"}

    def report(fraction: float, stage: str) -> None:
        shown.update(fraction=fraction, stage=stage)
        progress(fraction, stage)

    def waiting(text: str) -> None:
        """The co-decision waits for the usage limit: keep the step, show ``text`` ("" = it goes on)."""
        step, dash, _ = str(shown["stage"]).partition(" – ")
        progress(shown["fraction"], (f"{step}{dash}{text}" if dash else text) if text else shown["stage"])

    step_seconds: dict[str, float] = {}
    reused_steps: list[str] = []
    review: dict[str, Any] = {}
    status = "failed"
    try:
        from samcloud.assistant.advisor import codecide_run

        from samcloud.dxf.ai_review import pin_run_model

        ai_provider, ai_model = pin_run_model(project_dir, True if ai_review_fresh and ai_review is None else ai_review,
                                              ai_provider, ai_model)
        # AI co-decision inside the geometry scripts of this run (on with the AI review; the scripts' rules are the fallback)
        with codecide_run(project_dir, str(level_id or "site"), ai_review=True if ai_review_fresh and ai_review is None else ai_review,
                          provider=ai_provider, model=ai_model, log=logger.info, cancel_check=cancel.is_cancelled,
                          tick=waiting) as advisor:
            if ai_second_pass:
                _load_advisor_answers(project_dir, advisor, logger)
            _run_all_steps(project_dir, las_path, level_id, report, cancel, logger, mode=mode, source=source, force=force, timings=step_seconds,
                           reused=reused_steps, language=language, ai_review=False if ai_second_pass == "reviewed" else ai_review, ai_provider=ai_provider, ai_model=ai_model, review=review,
                           ai_review_fresh=ai_review_fresh, refresh_levels=refresh_levels)
            _save_advisor_answers(project_dir, advisor, logger)
        status = "completed"
    except Cancelled:
        status = "cancelled"
        raise
    finally:
        waited = limit_wait.waited() - waited_before
        metrics: dict[str, Any] = {
            "action": "run_all",
            "level": level_id,
            "status": status,
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "total_seconds": round(limit_wait.working_clock() - started_clock, 3),
            **({"limit_wait_seconds": round(waited, 1)} if waited else {}),
            "step_seconds": step_seconds,
            **({"reused_steps": reused_steps} if reused_steps else {}),
        }
        if review:
            metrics["ai_review"] = dict(review)
            if review.get("line"):
                logger.info(review["line"])  # the token summary is the last line of the run
        try:
            write_dxf_run_metrics(project_dir, metrics)
        except OSError as exc:
            logger.warning(f"Could not write DXF/IFC run metrics: {exc}")


def _advisor_answers_path(project_dir: Path, advisor: Any) -> Path:
    return Path(project_dir) / "reports" / f"ai_advisor_answers_{sanitize_dxf_name(advisor.scope)}.json"


def _save_advisor_answers(project_dir: Path, advisor: Any, logger: logging.Logger) -> None:
    """Keep the run's co-decision answers for a second pass of the level, which runs in its own process (also an empty
    set: answers of an older run must not come back)."""
    if advisor is None:
        return
    data = {"provider": getattr(advisor.provider, "name", None), "model": advisor.model, "entries": advisor.entries,
            "answers": [[*key, choice] for key, choice in advisor._cache.items()], "seconds": advisor.spent_s, "cost_usd": advisor.cost_usd}
    try:
        path = _advisor_answers_path(project_dir, advisor)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    except OSError as exc:
        logger.warning(f"AI co-decision answers not kept for a second pass: {exc}")


def _load_advisor_answers(project_dir: Path, advisor: Any, logger: logging.Logger) -> None:
    """Continue the first pass: its answers are not asked (and paid) again; its questions, time and cost count towards
    the budgets and stay in the advisor report. Without readable answers of the same model every question is asked."""
    if advisor is None:
        return
    try:
        data = json.loads(_advisor_answers_path(project_dir, advisor).read_text(encoding="utf-8"))
        if (data["provider"], data["model"]) != (getattr(advisor.provider, "name", None), advisor.model):
            return
        cache = {(topic, question, tuple(options), context): choice for topic, question, options, context, choice in data["answers"]}
        entries = [dict(entry) for entry in data["entries"]]
        seconds, cost = float(data["seconds"]), None if data["cost_usd"] is None else float(data["cost_usd"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning(f"AI co-decision answers of the first pass not readable: {type(exc).__name__}")
        return
    advisor._cache, advisor.entries, advisor.spent_s, advisor.cost_usd = cache, entries, seconds, cost


def _run_all_steps(
    project_dir: Path,
    las_path: Path,
    level_id: str | None,
    progress: ProgressCallback,
    cancel: CancelToken,
    logger: logging.Logger,
    *,
    mode: str | None,
    source: str,
    force: bool,
    timings: dict[str, float],
    reused: list[str] | None = None,
    language: str | None = None,
    ai_review: bool | None = None,
    ai_provider: str | None = None,
    ai_model: str | None = None,
    review: dict[str, Any] | None = None,
    ai_review_fresh: bool | str = False,
    refresh_levels: bool = False,
) -> None:
    state = load_state(project_dir)
    info = read_las_info(las_path, cancel=cancel)
    effective_mode = _effective_mode(mode, state.mode_override, info.mode)
    if refresh_levels and effective_mode == "indoor":
        refresh_stale_levels(project_dir, las_path, level_id, progress, cancel, logger, mode=effective_mode)
        state = load_state(project_dir)
    las_path = _storey_source(project_dir, las_path, level_id)
    _resolve_job_level(state, effective_mode, level_id, "Compute everything")
    selected_source = str(source or state.segment_source or "combined")

    steps: list[tuple[str, Any, bool | Any]] = []
    if effective_mode == "outdoor" and preview_status(project_dir, las_path) == "missing":
        steps.append(("Create preview", lambda report: run_preview(project_dir, las_path, report, cancel, logger), False))

    def is_fresh(name: str) -> bool:
        return not force and workflow_step_status(project_dir, level_id, selected_source)[name] == "ok"

    def last_step_failed(step: str, level: Any) -> bool:
        return any(info.get("step") == step and info.get("level") == level_key_of(level) for info in reported_errors(project_dir))

    def export_is_fresh() -> bool:
        if force or not is_fresh("clean_plan"):
            return False
        level = _resolve_job_level(state, effective_mode, level_id, "DXF export")
        suffix = "site" if level is None else sanitize_dxf_name(level.name)
        exported = project_dir / "products" / "dxf" / "export" / f"{sanitize_dxf_name(project_dir.name)}_{suffix}_clean.dxf"
        clean_result = project_dir / "products" / "dxf" / ("site" if level is None else level.id) / "ortho" / "result.json"
        if not (exported.is_file() and clean_result.is_file() and exported.stat().st_mtime_ns >= clean_result.stat().st_mtime_ns):
            return False
        if edits_newer_than(project_dir, level_key_of(level), exported):
            return False  # an assistant edit was accepted / undone / re-applied after this export
        if last_step_failed("dxf_export", level):
            return False  # the last export could not draw the assistant's edits: try again
        return language is None or exported_file_language(project_dir, exported) == normalize_dxf_language(language)

    def refine_is_fresh() -> bool:
        return not force and refine_openings_status(project_dir, level_id) == "fresh"

    def ifc_is_fresh() -> bool:
        if force or ifc_export_status(project_dir, level_id or "") != "fresh":
            return False
        try:  # the IFC step also writes the 3D DXF: rerun it when that file is missing or older than the IFC
            from samcloud.dxf.writer3d import dxf3d_is_current

            level = _resolve_job_level(state, effective_mode, level_id, "IFC export")
            if last_step_failed("ifc_export", level):
                return False  # the last export could not apply the assistant's edits: try again
            return level is None or dxf3d_is_current(project_dir, level.id, level.name)
        except Exception:  # noqa: BLE001 - freshness of the extra product never blocks the workflow
            return True

    review_box: dict[str, Any] = review if review is not None else {}

    def run_ai_review(report: ProgressCallback) -> None:
        """The automatic AI review of the level (applies its edits to plan_model.json + edits.json; never raises)."""
        from samcloud.dxf.ai_review import run_review_step, stamp_review

        level = _resolve_job_level(state, effective_mode, level_id, "AI review")
        assert level is not None
        result = run_review_step(project_dir, level.id, "indoor", ai_review=ai_review, provider=ai_provider, model=ai_model,
                                 logger=logger.info, progress=report, cancel_check=cancel.is_cancelled,
                                 fresh=ai_review_fresh, language=language)
        review_box.clear()
        review_box.update(result)
        if result.get("status") in ("ok", "no_changes"):
            stamp_review(project_dir, level.id, result)

    def review_is_fresh() -> bool:
        """Skip a second review of exactly the plan a finished review of the same provider/model left behind."""
        from samcloud.dxf.ai_review import effective_override, resolve_settings, review_is_current

        if force or ai_review_fresh or effective_override(ai_review) is not None or not level_id:
            return False
        try:
            settings = resolve_settings(provider=ai_provider, model=ai_model, project_dir=project_dir)
            return review_is_current(project_dir, level_id, settings)
        except Exception:  # noqa: BLE001 - when in doubt, review
            return False

    steps.extend(
        [
            ("Build orthophoto", lambda report: run_ortho(project_dir, las_path, level_id, report, cancel, logger, mode=effective_mode), lambda: is_fresh("ortho")),
            ("Segment orthophoto", lambda report: run_segment(project_dir, las_path, level_id, report, cancel, logger, mode=effective_mode, source=selected_source), lambda: is_fresh("segment")),
            ("Generate clean plan", lambda report: run_clean_plan(project_dir, las_path, level_id, report, cancel, logger, mode=effective_mode, source=selected_source), lambda: is_fresh("clean_plan")),
            *(
                [("Refine openings", lambda report: run_refine_openings(project_dir, las_path, level_id, report, cancel, logger, mode=effective_mode, source=selected_source, force=force), refine_is_fresh)]
                if effective_mode == "indoor"
                else []
            ),
            *([("AI review", run_ai_review, review_is_fresh)] if effective_mode == "indoor" else []),
            ("Export DXF", lambda report: run_export(project_dir, las_path, level_id, report, cancel, logger, mode=effective_mode, variant="ortho", **_language_kwargs(language)), export_is_fresh),
        ]
    )
    if effective_mode == "indoor":
        steps.append(("Export IFC", lambda report: run_export_ifc(project_dir, las_path, level_id, report, cancel, logger, mode=effective_mode), ifc_is_fresh))
    else:
        logger.info("IFC export: indoor only for now")
    _run_workflow_steps(steps, progress, cancel, logger, timings, reused)
    if effective_mode == "indoor" and review_box.get("score_before") is not None:
        from samcloud.dxf.ai_review import rescore_after_export

        # the export checks of the quality score read the files just written: score after = after the export
        rescore_after_export(project_dir, str(review_box.get("scope") or level_id), "indoor", review_box, logger=logger.info)
    if effective_mode == "indoor" and not review_box:
        from samcloud.dxf.ai_review import empty_report, format_summary_line

        skipped = empty_report("skipped", "plan unchanged since the last AI review", scope=str(level_id))
        skipped["line"] = format_summary_line(skipped)
        review_box.update(skipped)


def _effective_mode(requested: str | None, override: str | None, detected: str) -> str:
    """Pick the project mode: explicit CLI mode, then the stored override, then LAS detection."""
    for candidate in (requested, override):
        if candidate in ("indoor", "outdoor"):
            return str(candidate)
    return detected


def export_manifest_path(project_dir: Path) -> Path:
    """Location of the summary written by the last successful export job."""
    return Path(project_dir) / "products" / "dxf" / "export" / "last_export.json"


def _language_kwargs(language: str | None) -> dict[str, str]:
    """``{"language": ...}`` only when a language is requested (calls without one stay exactly as before)."""
    return {} if language is None else {"language": language}


def _cli_review_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """``run_all`` keyword arguments of the CLI flags ``--ai-review`` / ``--ai-provider`` / ``--ai-model`` (only given ones)."""
    values: dict[str, Any] = {}
    if getattr(args, "ai_review", None) is not None:
        values["ai_review"] = args.ai_review == "1"
    if getattr(args, "ai_provider", None):
        values["ai_provider"] = str(args.ai_provider)
    if getattr(args, "ai_model", None) is not None:
        values["ai_model"] = str(args.ai_model)
    if getattr(args, "ai_review_fresh", None) in ("1", "open"):
        values["ai_review_fresh"] = True if args.ai_review_fresh == "1" else "open"
    if getattr(args, "ai_second_pass", None):
        values["ai_second_pass"] = args.ai_second_pass
    return values


def write_export_manifest(
    export_dir: Path,
    files: list[Path],
    coordinates: str,
    *,
    language: str | None = None,
    untranslated: list[str] | None = None,
    variant: str | None = None,
    level: str | None = None,
    assistant: list[dict[str, Any]] | None = None,
    plan_stale: bool | None = None,
    plan_sync: list[dict[str, Any]] | None = None,
) -> Path:
    """Record exported files and their audit result; export_plan already re-read and audited each file.

    ``plan_sync`` (indoor ortho exports drawn from the plan model, ``samcloud.dxf.plan_sync``): one summary per level (element
    counts, warnings, error text when the sync fell back to the cached drawing).

    ``assistant`` (only when a level has assistant edits): one report per level (``samcloud.dxf.assistant_hooks``) with
    the applied and stale edit ids and an error text when the edits could not be drawn.
    ``plan_stale`` (only exports of the AI assistant, ``run_export(allow_stale_plan=True)``): True when the exported
    cached plan itself no longer matches its inputs / code ("Compute everything" brings it up to date).

    With a ``language`` the manifest also holds ``language`` (DXF text language of this export), ``untranslated``
    (texts that matched no translation rule and were kept as they are), ``variant``, ``level`` (None = all checked
    levels / the site) and ``file_languages`` (file name -> language, merged with the previous manifest so the
    language of files exported by earlier runs stays known). Without a language (exports made before the DXF
    language feature, or callers that do not ask for one) these fields are absent: the language is unknown.
    """
    manifest: dict[str, Any] = {
        "finished": datetime.now(timezone.utc).isoformat(),
        "coordinates": coordinates,
        "files": [str(path.resolve()) for path in files],
        "audit": "passed",
        "audit_detail": "Every file was re-read with ezdxf and audited without errors before it was moved into place.",
    }
    target = export_dir / "last_export.json"
    if language is not None:
        file_languages = dict(_read_manifest(target).get("file_languages") or {})
        file_languages.update({path.name: language for path in files})
        manifest.update({"language": language, "untranslated": list(untranslated or []), "variant": variant, "level": level,
                         "file_languages": file_languages})
    if assistant:
        manifest["assistant"] = list(assistant)
    if plan_stale is not None:
        manifest["plan_stale"] = bool(plan_stale)
    if plan_sync:
        manifest["plan_sync"] = list(plan_sync)
    temporary = export_dir / ".last_export.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, target)
    return target


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def exported_file_language(project_dir: Path, file: Path | str) -> str | None:
    """DXF text language of an exported file; None when unknown.

    A ``<file>.lang.json`` sidecar written by ``relabel_dxf_file`` wins while it still matches the file (same mtime and
    size); otherwise ``last_export.json`` decides.
    """
    relabelled = dxf_file_language(file)
    if relabelled is not None:
        return relabelled
    manifest = _read_manifest(export_manifest_path(project_dir))
    name = Path(file).name
    recorded = (manifest.get("file_languages") or {}).get(name)
    if recorded is None and name in {Path(str(item)).name for item in manifest.get("files") or []}:
        recorded = manifest.get("language")
    return normalize_dxf_language(recorded)


def _assistant_problems(project_dir: Path, since: str) -> str:
    """What the user must know although the job is done: missing surroundings, AI edits that a step of this job could not
    carry over ("" = none)."""
    from samcloud.dxf.ai_review import _t
    from samcloud.engine.auto_dxf import SITE_LATER_ENV
    from samcloud.scan_cad.project import site_problem

    problem = "" if os.environ.get(SITE_LATER_ENV) else site_problem(project_dir)  # the running calculation renews it afterwards
    lines = [_t("dxf.job.site_problem", "The surroundings of the building are missing or incomplete: {error}", error=problem)] if problem else []
    errors = reported_errors(project_dir, since)
    names = {str(level.get("id")): str(level.get("name")) for level in load_state(project_dir).levels}
    return " ".join([*lines, *(_t("dxf.job.assistant_error", "AI changes of {level} were not fully carried over (step {step}): {error}",
                       level=names.get(str(info.get("level")), str(info.get("level"))), step=info.get("step"), error=info["error"]) for info in errors)])


def main() -> None:
    """Entry point for CLI module."""
    parser = argparse.ArgumentParser(description="SAMcloud DXF background jobs CLI")
    parser.add_argument("action", choices=["preview", "align", "levels", "generate", "export", "export_ifc", "refine_openings", "ortho", "segment", "clean_plan", "prepare_levels", "run_all"], help="Job action to perform")
    parser.add_argument("--project", required=True, type=Path, help="Path to project directory")
    parser.add_argument("--las", required=True, type=Path, help="Path to LAS file")
    parser.add_argument("--level", required=False, default=None, type=str, help="Optional level ID")
    parser.add_argument("--mode", required=False, default=None, choices=["indoor", "outdoor"], help="Project mode chosen in the GUI")
    parser.add_argument("--source", required=False, default="combined", help="Orthophoto segmentation source")
    parser.add_argument("--variant", required=False, default="pointcloud", choices=["pointcloud", "ortho"], help="DXF export cache variant")
    parser.add_argument("--force", action="store_true", help="Recompute workflow steps even when caches are current")
    parser.add_argument("--launched", required=False, default=None, type=float, help="Epoch seconds when the runner launched this job")
    parser.add_argument("--lang", required=False, default=None, choices=["de", "en"], help="Language of the DXF texts (export and run_all; default: app language)")
    parser.add_argument("--assistant", action="store_true", help="Export started by the AI assistant: a stale cached plan is exported as it is")
    parser.add_argument("--ai-review", required=False, default=None, choices=["0", "1"], help="run_all: switch the automatic AI review off (0) or on (1) for this run (default: AI settings)")
    parser.add_argument("--ai-provider", required=False, default=None, help="run_all: AI provider of the review for this run only (e.g. ollama, claude_code)")
    parser.add_argument("--ai-model", required=False, default=None, help="run_all: AI model of the review for this run only (empty = recommended)")
    parser.add_argument("--ai-review-fresh", required=False, default=None, choices=["0", "1", "open"], help="run_all: 1 = fresh AI review: undo the earlier automatic-review edits (undoable, user edits stay) and ignore the review stamp; open = continue the last review with the elements it left open")
    parser.add_argument("--ai-second-pass", required=False, default=None, choices=["reviewed", "open"], help="run_all: extra pass of a level in the same run: reuse the AI co-decision answers; reviewed = the AI review is done")
    parser.add_argument("--refresh-levels", action="store_true", help="run_all: detect stale storeys again first (improved detection, changed point cloud)")
    args = parser.parse_args()
    project_dir = Path(args.project).resolve()
    las_path = Path(args.las).resolve()
    action = args.action
    level_id = args.level
    from samcloud.scan_cad.project import activate_scan_profile

    activate_scan_profile(project_dir)
    mode = args.mode
    source = args.source
    variant = args.variant
    force = bool(args.force)
    language = args.lang
    assistant_export = bool(args.assistant)

    dxf_dir = project_dir / "products" / "dxf"
    dxf_dir.mkdir(parents=True, exist_ok=True)
    status_file = dxf_dir / "job_status.json"
    cancel_flag = dxf_dir / "cancel.flag"
    log_file = dxf_dir / "job.log"

    logger = setup_job_logging(log_file)
    started_iso = datetime.now(timezone.utc).isoformat()
    # A cancel.flag written after the runner launched this process is a real request (for example a
    # cancel during interpreter start-up); only flags older than the launch are stale leftovers.
    job_start_ts = float(args.launched) if args.launched is not None else time.time()
    logger.info(f"Starting job '{action}' for project '{project_dir.name}', LAS='{las_path.name}', level='{level_id}'")

    write_job_status(status_file, action, "running", 0.0, "Starting", started=started_iso, pid=os.getpid())

    # Remove pre-existing cancel.flag if mtime is older than job start
    if cancel_flag.is_file():
        try:
            if cancel_flag.stat().st_mtime <= job_start_ts:
                cancel_flag.unlink(missing_ok=True)
                logger.info("Removed stale cancel.flag from an earlier run.")
        except OSError:
            pass

    tracker = _ProgressTracker()
    token = JobCancelToken(cancel_flag)
    progress = make_progress_callback(status_file, cancel_flag, action, started_iso, logger, tracker=tracker)

    try:
        from samcloud.ortho.build import OrthoError
    except ImportError:
        class OrthoError(RuntimeError):  # type: ignore[no-redef]
            pass

    try:
        from samcloud.dxf.storey_files import repair_storeys
        from samcloud.engine.scene_zones import refresh_zones

        repair_storeys(project_dir)

        if refresh_zones(project_dir):
            logger.info("The classified cloud was rewritten: split into inside and outside again.")
        if action != "run_all":  # run_all may detect the storeys again first and picks the storey cloud itself
            las_path = _storey_source(project_dir, las_path, level_id)
        if action == "preview":
            run_preview(project_dir, las_path, progress, token, logger)
        elif action == "align":
            run_align(project_dir, las_path, progress, token, logger)
        elif action == "levels":
            run_levels(project_dir, las_path, progress, token, logger)
        elif action == "generate":
            run_generate(project_dir, las_path, level_id, progress, token, logger, mode=mode)
        elif action == "export":
            run_export(project_dir, las_path, level_id, progress, token, logger, mode=mode, variant=variant, **_language_kwargs(language),
                       **({"allow_stale_plan": True} if assistant_export else {}))
        elif action == "export_ifc":
            run_export_ifc(project_dir, las_path, level_id, progress, token, logger, mode=mode)
        elif action == "refine_openings":
            run_refine_openings(project_dir, las_path, level_id, progress, token, logger, mode=mode, source=source, force=force)
        elif action == "ortho":
            run_ortho(project_dir, las_path, level_id, progress, token, logger, mode=mode)
        elif action == "segment":
            run_segment(project_dir, las_path, level_id, progress, token, logger, mode=mode, source=source)
        elif action == "clean_plan":
            run_clean_plan(project_dir, las_path, level_id, progress, token, logger, mode=mode, source=source)
        elif action == "prepare_levels":
            run_prepare_levels(project_dir, las_path, progress, token, logger, mode=mode, force=force)
        elif action == "run_all":
            run_all(project_dir, las_path, level_id, progress, token, logger, mode=mode, source=source, force=force, **_language_kwargs(language),
                    **_cli_review_kwargs(args), **({"refresh_levels": True} if args.refresh_levels else {}))

        finished_iso = datetime.now(timezone.utc).isoformat()
        problems = _assistant_problems(project_dir, started_iso)
        write_job_status(status_file, action, "done", 1.0, "Complete", message=problems, started=started_iso, finished=finished_iso, pid=os.getpid())
        if problems:
            logger.warning(f"Job '{action}' finished with problems: {problems}")
        else:
            logger.info(f"Job '{action}' finished successfully.")
    except Cancelled as exc:
        finished_iso = datetime.now(timezone.utc).isoformat()
        logger.warning(f"Job '{action}' was cancelled: {exc}")
        write_job_status(status_file, action, "cancelled", tracker.fraction, "Cancelled", message=str(exc), started=started_iso, finished=finished_iso, pid=os.getpid())
        sys.exit(2)
    except OrthoError as exc:
        finished_iso = datetime.now(timezone.utc).isoformat()
        logger.error(f"Job '{action}' failed: {exc}")
        write_job_status(status_file, action, "failed", 0.0, "Failed", message=str(exc), started=started_iso, finished=finished_iso, pid=os.getpid())
        sys.exit(1)
    except Exception as exc:
        finished_iso = datetime.now(timezone.utc).isoformat()
        logger.exception(f"Job '{action}' failed: {exc}")
        write_job_status(status_file, action, "failed", 0.0, "Failed", message=str(exc), started=started_iso, finished=finished_iso, pid=os.getpid())
        sys.exit(1)


if __name__ == "__main__":
    main()
