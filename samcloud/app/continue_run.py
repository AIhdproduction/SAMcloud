# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Where a run that the user stopped after the alignment goes on: nothing that is finished is computed again.

The step is noted in the project (``processing.continue_at``) together with a fingerprint of the control points. Changed
clicks or coordinates move the cameras, so then the run starts again at the adjustment (never at the alignment).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from samcloud.core.complete_file import complete
from samcloud.core.outdated import cameras_unfinished, is_outdated
from samcloud.scan.status import read_json

ADJUSTMENT, DENSE, CLASSIFICATION = "control_points", "dense_cloud", "classification"
_BEFORE_DENSE = {None, "prepare_images", "control_points", "undistortion"}
_DENSE_STAGES = {"dense_stereo", "dense_fusion"}


def waits_for_control_points(directory: Path, since: float) -> bool:
    """Whether the run begun at ``since`` finished its alignment and waits for (or still searches) the control points."""
    directory = Path(directory)
    report = directory / "reports" / "control_points_report.json"
    products = directory / "products"
    try:
        written = report.stat().st_mtime >= since
    except OSError:
        return False
    gate = read_json(report).get("gate") or {}
    return (written and gate.get("passed") is False and "manual seeds needed" in (gate.get("reasons") or [])
            and (products / "sparse" / "pre_gcp" / "images.bin").is_file() and not (products / "alignment_new").exists())


def _fingerprint(project: Mapping[str, Any], directory: Path) -> str:
    digest = hashlib.sha256(str(((project.get("settings") or {}).get("control_points") or {}).get("crs")).encode())
    for name in ("control_points.csv", "detections.json"):
        path = Path(directory) / "control_points" / name
        digest.update(path.read_bytes() if path.is_file() else b"-")
    return digest.hexdigest()


def stopped_at(project: Mapping[str, Any], directory: Path, since: float) -> dict[str, str]:
    """The note for a run continued after the control points and stopped now."""
    products, dense = Path(directory) / "products", Path(directory) / "products" / "dense"
    progress_file = Path(directory) / "reports" / "progress.json"
    stage = read_json(progress_file).get("stage_key") if progress_file.is_file() and progress_file.stat().st_mtime >= since else None
    step = ADJUSTMENT
    if stage not in _BEFORE_DENSE and not cameras_unfinished(products):
        if (stage not in _DENSE_STAGES and not is_outdated(products, "dense") and complete(dense / "fused.ply")
                and (dense / "fused.ply.vis").is_file() and (dense / "sparse_txt").is_dir()):
            step = CLASSIFICATION
        elif all((dense / "stereo" / name).is_file() for name in ("patch-match.cfg", "fusion.cfg")):
            step = DENSE
    return {"step": step, "control_points": _fingerprint(project, directory)}


def next_step(project: Mapping[str, Any], directory: Path) -> str | None:
    """Step at which "continue" starts; None when no run was stopped after its alignment."""
    note = (project.get("processing") or {}).get("continue_at")
    if not isinstance(note, dict):
        return ADJUSTMENT if (project.get("workflow") or {}).get("control_points") == "waiting" else None
    return str(note.get("step")) if note.get("control_points") == _fingerprint(project, directory) else ADJUSTMENT
