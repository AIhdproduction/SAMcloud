# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Which workflow steps have a valid result although the project file still says ``not_started``.

A run started from the command line does not write the workflow of the project file. The app only looks at what lies in
the project; nothing is written. A step counts as completed when its result is complete, belongs to the present
alignment and the last run got past it. In doubt it stays ``not_started``.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from samcloud.acquisition.scan import is_scan
from samcloud.core.complete_file import complete as _complete
from samcloud.core.outdated import is_outdated
from samcloud.core.processes import RUN_RECORD, finished_cloud, pid_reused, recorded_run
from samcloud.core.sparse_model import resolve_sparse_model
from samcloud.scan import status as scan_status

# Estimator stages of each workflow phase.
PHASE_STAGES = {
    "acquisition": ("prepare_images", "scan_import"),
    "alignment": ("feature_extraction", "matching", "mapping", "tiepoint_filtering"),
    "control_points": ("control_points",),
    "dense_cloud": ("undistortion", "dense_stereo", "dense_fusion"),
    "classification": ("classification", "photo_masks"),
    "refinement": ("depth_prior", "point_cleaning", "depth_fill", "surface_fusion", "plane_fill",
                   "superpoint_vote", "geometry_refinement", "scan_cloud", "scan_images", "scan_full"),
    "splat": ("splat",),
}

# Order of the processing phases; the live status follows the estimator's running stage.
PHASE_ORDER = ("acquisition", "alignment", "control_points", "dense_cloud", "classification", "refinement", "splat")

_ACTIVE = {"running", "queued", "waiting", "failed"}
_WAITING = "Waiting for control points"
_CLOCK_SECONDS = 60.0  # between the last file of a run and the time its report names


def _modified(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _epoch(value: Any) -> float:
    try:
        return float(value) if isinstance(value, (int, float)) else datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return 0.0


def locked_run(directory: Path) -> tuple[int, str] | None:
    """The live process of a full photo run and the time it took the lock."""
    from samcloud.engine.pipeline import RUN_LOCK

    path = Path(directory) / "products" / RUN_LOCK
    try:
        with path.open("rb", buffering=0) as file:
            file.seek(1)  # Windows does not let others read the locked first byte
            pid, _, started = file.read().decode(errors="replace").strip().partition(" ")
        import psutil  # here, so that the app opens without it

        if pid.isdigit() and psutil.pid_exists(int(pid)) and not pid_reused(int(pid), started):
            return int(pid), started
    except (OSError, ImportError):
        pass
    return None


def _alive(directory: Path) -> tuple[float, int] | None:
    """Start time of the run and the number of phases it left untouched, else None."""
    if locked := locked_run(directory):
        return _epoch(locked[1]), 0
    record = recorded_run(Path(directory) / "products")  # a continued run or a scan: no lock
    return None if record is None else (float(record["started_at"]), PHASE_ORDER.index(record["phase"]))


def run_alive(directory: Path) -> float | None:
    """Start time of a run that works on this project now (also a continued one, whoever started it), else None."""
    alive = _alive(directory)
    return None if alive is None else alive[0]


def _reached(directory: Path, metrics: dict) -> int:
    """Number of phases of :data:`PHASE_ORDER` the last run left behind; 0 when nothing is known about it."""
    progress_file = directory / "reports" / "progress.json"
    progress = scan_status.read_json(progress_file)
    finished = _epoch(metrics.get("finished_at")) if metrics.get("status") == "Completed" else 0.0
    alive = _alive(directory)
    if alive is not None and max(finished, _epoch(progress.get("started_at") or 0)) < alive[0] - 2:
        return alive[1]  # works without a progress file, or has not written it yet
    waiting = PHASE_ORDER.index("dense_cloud")
    if not progress_file.is_file():
        return len(PHASE_ORDER) if finished else waiting if metrics.get("status") == _WAITING else 0
    if progress.get("stage") == _WAITING:
        return waiting
    if float(progress.get("percent") or 0) >= 100 or finished > _epoch(progress.get("updated_at") or 0) > 0:
        return len(PHASE_ORDER)
    # Running, interrupted or failed: the stage it was at and everything behind it is open.
    return next((PHASE_ORDER.index(phase) for phase, stages in PHASE_STAGES.items() if progress.get("stage_key") in stages), 0)


def _found(project: Mapping[str, Any], directory: Path, *, before: float | None = None) -> set[str]:
    """Steps with a valid result, whatever the project file says."""
    products = directory / "products"
    metrics = scan_status.read_json(directory / "reports" / "run_metrics.json")
    # A CLI run can replace the progress file before touching any of the old results.
    earlier = before is not None and metrics.get("status") == "Completed" and 0 < _epoch(metrics.get("finished_at")) < before
    reached = len(PHASE_ORDER) if earlier else _reached(directory, metrics)
    done = {phase for phase in PHASE_ORDER[:reached]}
    found: set[str] = set()
    classified, dense = products / "classified" / "classified.ply", products / "dense"
    las = [path for path in (classified.with_suffix(".las"), products / "classified.las") if _complete(path)]
    # Every step after the classification is written before the report of the run; a later raw cloud has no such report.
    raw = max((_modified(classified.with_name(name)) or 0.0 for name in ("classified_raw.ply", "classified_raw.ply.gz")))
    raw = raw or _modified(classified) or 0.0  # removed to save space: the cloud itself must not be younger either
    reported = metrics.get("status") == "Completed" and raw <= _epoch(metrics.get("finished_at")) + _CLOCK_SECONDS
    reported = reported or reached == PHASE_ORDER.index("splat")  # the run got to the splat, so the cloud before it is finished

    if is_scan(project):
        stages = scan_status.stages(directory)
        if ("classification" in done and _complete(classified)
                and all(stages.get(name, {}).get("done") for name in ("Scan classification", "Classified cloud"))):
            found.add("classification")
            if "refinement" in done and reported:
                found.add("refinement")
                if classified.with_suffix(".las") in las:
                    found.add("export")
        return found

    model = resolve_sparse_model(products / "sparse")
    aligned = _modified(model / "points3D.bin") if model is not None else None
    listed = _modified(products / "image_list.txt")
    # A new alignment works in its own folder; an image list younger than the model belongs to one that did not finish.
    unfinished = (products / "alignment_new").exists() or (listed is not None and aligned is not None and listed > aligned)
    if "alignment" not in done or aligned is None or (unfinished and not earlier):
        return found
    found.add("alignment")
    report = scan_status.read_json(directory / "reports" / "control_points_report.json")
    if "control_points" in done and (report.get("gate") or {}).get("passed") is True:
        found.add("control_points")
    fused = dense / "fused.ply"
    compressed = _modified(fused.with_name("fused.ply.gz"))  # written under another name first, so never a part of it
    made = _modified(fused) if _complete(fused) else None if fused.is_file() else compressed
    if "dense_cloud" not in done or made is None or made < aligned or is_outdated(products, "dense"):
        return found
    found.add("dense_cloud")
    if (not {"classification", "refinement"} <= done or not reported or not _complete(classified)
            or (_modified(classified) or 0.0) < aligned or is_outdated(products, "classified")):
        return found
    found.update(("classification", "refinement"))
    if any((_modified(path) or 0.0) >= (_modified(classified) or 0.0) for path in las):
        found.add("export")
    return found


def job_alive(directory: Path | str) -> bool:
    """Whether a DXF/IFC, surroundings or splat job still writes into this project, also one whose pipeline is gone."""
    from samcloud.splat.meta import load_splat_status

    products = Path(directory) / "products"
    for folder, started in (("dxf", "started"), ("environment", "started_at")):
        record = scan_status.read_json(products / folder / "job_status.json")
        try:
            import psutil  # here, so that the app opens without it

            pid = int(record.get("pid") or 0)
            if record.get("state") == "running" and pid > 0 and psutil.pid_exists(pid) and not pid_reused(pid, record.get(started), record.get("pid_started_at")):
                return True
        except (ImportError, TypeError, ValueError):
            pass
    return (load_splat_status(directory) or {}).get("state") == "running"


def stopped_after_cloud(directory: Path | str) -> dict[str, Any] | None:
    """The note of a run that stopped after its cloud was classified and filtered: it continues with the splat and the exports.
    ``superseded`` in it: another run started since, but ended before it changed the cloud."""
    note = finished_cloud(Path(directory) / "products")
    return note if note is not None and run_alive(Path(directory)) is None else None


def steps_of_finished_cloud(stored: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """The workflow once the cloud is classified and filtered."""
    report = scan_status.read_json(Path(directory) / "reports" / "control_points_report.json")
    used = stored.get("control_points") in ("running", "completed") or (report.get("gate") or {}).get("passed") is True
    return {**stored, **dict.fromkeys(("alignment", "dense_cloud", "classification", "refinement"), "completed"),
            "control_points": "completed" if used else "skipped"}


def _without_dead_run(project: Mapping[str, Any], stored: dict[str, Any], directory: Path) -> dict[str, Any]:
    """The stored steps of a run that is gone (crash, restart of the computer or of the app) but finished the cloud."""
    working = [phase for phase in PHASE_ORDER if stored.get(phase) in _ACTIVE]
    exporting = stored.get("export") == "running" and (directory / "products" / RUN_RECORD).is_file()  # the export left its record
    if is_scan(project) or not (working or exporting):
        return stored
    note = stopped_after_cloud(directory) if working else None
    if working and (note is None or note.get("superseded")):
        # or it came to its end while nobody watched it
        metrics = scan_status.read_json(directory / "reports" / "run_metrics.json")
        started = _epoch((project.get("processing") or {}).get("started_at") or 0)
        products = directory / "products"
        if not (metrics.get("status") == "Completed" and 0 < started <= _epoch(metrics.get("finished_at"))
                and _complete(products / "classified" / "classified.ply") and not is_outdated(products, "classified")):
            return stored
    if run_alive(directory) is not None:
        return stored
    shown = steps_of_finished_cloud(stored, directory) if working else dict(stored)
    if exporting:
        shown["export"] = "not_started"
    return shown


def shown_workflow(project: Mapping[str, Any] | None, directory: Path | str | None) -> dict[str, Any]:
    """The stored workflow; a step that is ``not_started`` there but has a valid result is ``completed``.

    What the app stored has priority: from the first step on that runs, waits or failed, nothing is derived. Only the steps
    of a run that is gone and had finished its cloud are not left as running or failed.
    """
    stored = dict((project or {}).get("workflow") or {})
    if directory is not None:
        stored = _without_dead_run(project or {}, stored, Path(directory))
    phases = [phase for phase in PHASE_ORDER if phase in stored]
    busy = next((index for index, phase in enumerate(phases) if stored[phase] in _ACTIVE), len(phases))
    open_steps = {phase for phase in phases[:busy] if stored[phase] == "not_started"}
    if busy == len(phases) and stored.get("export") == "not_started":
        open_steps.add("export")
    if directory is None or not open_steps:
        return stored
    return {**stored, **dict.fromkeys(open_steps & _found(project or {}, Path(directory)), "completed")}


def drawings_older_than_cloud(directory: Path) -> bool:
    """Whether the DXF or IFC files were made before the classified cloud, or that cloud belongs to an old alignment."""
    products = Path(directory) / "products"
    cloud = _modified(products / "classified" / "classified.ply")
    if is_outdated(products, "classified"):
        return True
    newest = [max((_modified(path) or 0.0 for path in (products / folder).glob(pattern)), default=0.0)
              for folder, pattern in (("dxf/export", "*_clean.dxf"), ("bim", "*/*.ifc"))]
    return cloud is not None and min(newest) < cloud
