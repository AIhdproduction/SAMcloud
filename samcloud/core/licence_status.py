# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whether the parts that produced a project may be used commercially, and which part stands against it.

Read from what the run recorded, else (not computed yet) from the project settings. Copyleft licences such as AGPL
allow commercial use and never make a project "not commercial"; docs/licences.md lists every part.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from samcloud.colmap.depth_prior import DEFAULTS, resolve_depth_model
from samcloud.core.configuration import load_global_config

# Reasons (keys of the translations ``home.licence.reason.*``).
SIFTGPU = "siftgpu"
FEATURES_UNRECORDED = "features_unrecorded"
DEPTH_LARGE = "depth_large"
SPLAT = "splat"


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
        features = _read(products / "sparse" / "features.json")
        if features is not None:
            if features.get("commercial") is not True:
                reasons.append(SIFTGPU)
        elif any(any((products / name).glob("*")) for name in ("sparse", "dense", "classified", "viewer")):
            reasons.append(FEATURES_UNRECORDED)  # aligned before 2026-12-26: SiftGPU was the only GPU extractor then
        else:
            workflow = settings.get("workflow") or {}
            engine = workflow.get("feature_engine") or (colmap.get("features") or {}).get("engine", "commercial")
            if engine == "siftgpu" and workflow.get("use_gpu", True):
                reasons.append(SIFTGPU)
        if _depth_model(products, settings, colmap) == ("depth_anything_v2", "large"):
            reasons.append(DEPTH_LARGE)
    splat = _read(products / "splat" / "splat_meta.json")
    if splat is not None:
        licence = splat.get("licence")
        if not isinstance(licence, dict) or licence.get("commercial") is not True:  # older results state nothing
            reasons.append(SPLAT)
    return {"commercial": not reasons, "reasons": reasons}


def _depth_model(products: Path, settings: dict[str, Any], colmap: dict[str, Any]) -> tuple[str, str] | None:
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
