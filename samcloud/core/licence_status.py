# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whether the parts that produced a project may be used commercially, and which part stands against it.

Read from what the run recorded, else (not computed yet) from the project settings. The record travels with the
data: alignment -> ``sparse/features.json``, fused cloud -> ``dense/features.json``, finished result ->
``classified/provenance.json``. A new alignment that waits for control points therefore never speaks for the older
result that is still shown. Copyleft licences such as AGPL
allow commercial use and never make a project "not commercial"; docs/licences.md lists every part.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from samcloud.colmap.depth_prior import DEFAULTS, resolve_depth_model
from samcloud.core.configuration import load_global_config

# Reasons (keys of the translations ``home.licence.reason.*``).
SIFTGPU = "siftgpu"
FEATURES_UNRECORDED = "features_unrecorded"
DEPTH_LARGE = "depth_large"
SPLAT = "splat"

FEATURES_RECORD = "features.json"
RESULT_RECORD = "provenance.json"


def copy_features_record(source: Path, target: Path) -> None:
    """Let ``target`` (computed from ``source``) state the same image features; no record when ``source`` has none."""
    (target / FEATURES_RECORD).unlink(missing_ok=True)  # may be a hard link into the processing cache
    if (source / FEATURES_RECORD).is_file():
        shutil.copy2(source / FEATURES_RECORD, target / FEATURES_RECORD)


def write_result_record(classified: Path, dense_dir: Path, depth_prior: dict[str, Any] | None) -> None:
    """Note beside a finished cloud which image features and depth model it was computed with."""
    prior = {key: depth_prior[key] for key in ("provider", "model", "skipped", "error") if key in depth_prior} \
        if depth_prior else None
    record = {"features": _read(Path(dense_dir) / FEATURES_RECORD), "depth_prior": prior}
    Path(classified).with_name(RESULT_RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")


def depth_model_failure(project_directory: Path) -> str | None:
    """Why the finished result was computed without the wanted depth model (missing package, weights or an error)."""
    record = _read(Path(project_directory) / "products" / "classified" / RESULT_RECORD) or {}
    prior = record.get("depth_prior") or {}
    return prior.get("skipped") or prior.get("error")


def _read(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def licence_status(project_directory: Path, project: dict[str, Any]) -> dict[str, Any]:
    """``{"commercial": bool, "reasons": [...]}``; ``reasons`` is empty when the whole chain allows commercial use."""
    products = Path(project_directory) / "products"
    settings = project.get("settings") or {}
    colmap = load_global_config("colmap.yml")
    reasons: list[str] = []
    if (project.get("acquisition") or {}).get("type") != "scan":  # a laser scan has no image alignment
        result = _read(products / "classified" / RESULT_RECORD)
        if any((products / "classified").glob("classified.ply*")):
            features = (result or {}).get("features")
        elif any((products / "dense").glob("fused.ply*")):
            features = _read(products / "dense" / FEATURES_RECORD)
        else:
            features = _read(products / "sparse" / FEATURES_RECORD)
        if features is not None:
            if features.get("commercial") is not True:
                reasons.append(SIFTGPU)
        elif any(any((products / name).glob("*")) for name in ("sparse", "dense", "classified", "viewer")):
            reasons.append(FEATURES_UNRECORDED)  # before 2026-12-26 SiftGPU was the only GPU extractor; or interrupted
        else:
            workflow = settings.get("workflow") or {}
            engine = workflow.get("feature_engine") or (colmap.get("features") or {}).get("engine", "commercial")
            if engine == "siftgpu" and workflow.get("use_gpu", True):
                reasons.append(SIFTGPU)
        if _depth_model(products, settings, colmap, result) == ("depth_anything_v2", "large"):
            reasons.append(DEPTH_LARGE)
    splat = _read(products / "splat" / "splat_meta.json")
    if splat is not None:
        licence = splat.get("licence")
        if not isinstance(licence, dict) or licence.get("commercial") is not True:  # older results state nothing
            reasons.append(SPLAT)
    return {"commercial": not reasons, "reasons": reasons}


def _depth_model(
    products: Path, settings: dict[str, Any], colmap: dict[str, Any], result: dict[str, Any] | None,
) -> tuple[str, str] | None:
    if result is not None:
        prior = result.get("depth_prior") or {}
        failed = prior.get("skipped") or prior.get("error")
        return None if failed or not prior.get("model") else (str(prior.get("provider") or "depth_anything_v2"), str(prior["model"]))
    report = _read(products / "dense" / "depth_prior.json")
    if report is not None and report.get("model"):  # reports without provider are older than the choice of providers
        return str(report.get("provider") or "depth_anything_v2"), str(report["model"])
    outdoor = ((colmap.get("dense_reconstruction") or {}).get("outdoor_depth") or {}).get("enabled", False)
    if (products / "dense" / "fused.ply.gz").is_file() or (products / "dense" / "fused.ply").is_file():
        return None  # computed without a depth model
    if (settings.get("classification") or {}).get("class_set") != "indoor" and not outdoor:
        return None
    refinement = settings.get("refinement") or {}
    if not refinement.get("depth_fill", True):
        return None
    config = {**DEFAULTS, **(colmap.get("depth_prior") or {})}
    return resolve_depth_model(config, refinement.get("depth_usage"), refinement.get("depth_model"))
