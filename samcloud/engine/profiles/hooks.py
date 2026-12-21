# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pipeline hooks for class profiles (indoor step 6 and outdoor geometry refinement).

Both hooks do nothing unless ``config/class_profiles.yml`` switches the section and the stage on.
A failure inside a hook is reported and never breaks the processing run (callers wrap it).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.engine.profiles.schema import SectionProfiles, load_section

INSTANCES_SOURCE_NAME = "instances_source.npz"
FINE_SOURCE_NAME = "fine_terms_source.npz"


def load_section_safely(class_set: str, path: Path | str | None = None,
                        classes_json: Path | str | None = None) -> SectionProfiles | None:
    """The section, or None (with a warning) when the file is invalid."""
    try:
        return load_section(class_set, path, classes_json)
    except Exception as error:  # noqa: BLE001 - an invalid profile file must not break a run
        print(f"WARNING: Class profiles ignored ({error})")
        return None


def _needs(section: SectionProfiles, source: str) -> bool:
    if section.settings.get("segment_source") == source:
        return True
    return any(profile.active and profile.segment_source == source for profile in section.classes.values())


def _needs_fine_terms(section: SectionProfiles) -> bool:
    return any(profile.active and profile.fine_terms for profile in section.classes.values())


def write_report(report: dict[str, Any], destination: Path | str | None) -> None:
    if destination is None:
        return
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def run_indoor_stage(
    stage: str, classified_ply: Path | str, scores_path: Path | str | None, *,
    section: SectionProfiles | None = None, profiles_path: Path | str | None = None,
    classes_json: Path | str | None = None, units_per_metre: float = 1.0,
    report_dir: Path | str | None = None, superpoint_settings: dict | None = None,
) -> dict[str, Any] | None:
    """Apply the indoor section to the step-6 cloud in place (PLY + row-aligned score NPZ).

    ``stage`` is ``before_superpoint`` or ``after_superpoint``. Returns None when the stage is off.
    """
    from samcloud.engine.profiles.cloud_io import (
        cloud_arrays, fine_terms_for, instance_ids_for, per_point_scores, read_cloud, read_npz, write_cloud,
        write_npz,
    )
    from samcloud.engine.profiles.engine import apply_profiles, filter_rows
    from samcloud.engine.profiles.segments import compute_superpoints

    section = section if section is not None else load_section_safely("indoor", profiles_path, classes_json)
    if section is None or not section.stage_enabled(stage):
        return None
    started = time.perf_counter()
    classified_ply = Path(classified_ply)
    vertex = read_cloud(classified_ply)
    xyz, rgb, labels = cloud_arrays(vertex)
    scores_file = Path(scores_path) if scores_path is not None and Path(scores_path).is_file() else None
    all_scores = read_npz(scores_file) if scores_file is not None else None
    scores = per_point_scores(all_scores, len(labels)) if all_scores is not None else None
    if all_scores is not None and any(np.ndim(v) == 1 and len(v) != len(labels) for v in all_scores.values()):
        print("WARNING: Class profiles: score file is not row-aligned with the cloud; scores ignored.")
        scores, all_scores = None, None
    instances = None
    if _needs(section, "instance"):
        instances = instance_ids_for(vertex, xyz, labels, classified_ply.with_name(INSTANCES_SOURCE_NAME),
                                     float(section.settings["instance_attach_m"]))
    superpoints = None
    if _needs(section, "superpoint") and len(xyz) >= 4:
        superpoints = compute_superpoints(xyz, rgb, superpoint_settings)
    fine_terms, fine_labels = (None, [])
    if _needs_fine_terms(section) and scores_file is not None:
        fine_terms, fine_labels = fine_terms_for(vertex, xyz, source=scores_file.with_name(FINE_SOURCE_NAME))
    result = apply_profiles(
        xyz, labels, scores, instances, section, "indoor", rgb=rgb, superpoints=superpoints,
        fine_terms=fine_terms, fine_labels=fine_labels, units_per_metre=units_per_metre, stage=stage,
        log=lambda message: print(f"Class profiles: {message}"),
    )
    report = result.report
    if section.mode == "apply" and (report.get("changed_points") or report.get("deleted_points")):
        keep = result.keep
        vertex["scalar_class"] = result.labels.astype(vertex.dtype["scalar_class"])
        write_cloud(classified_ply, vertex[keep])
        if all_scores is not None and scores_file is not None:
            merged = {**all_scores, **(result.scores or {})}
            write_npz(scores_file, filter_rows(merged, keep))
            report["scores_updated"] = True
    report["seconds_total_with_io"] = round(time.perf_counter() - started, 3)
    write_report(report, None if report_dir is None else Path(report_dir) / f"class_profiles_{stage}.json")
    return report


def run_outdoor_stage(
    stage: str, section: SectionProfiles | None, xyz: np.ndarray, labels: np.ndarray, *,
    rgb: np.ndarray | None = None, scores: dict[str, np.ndarray] | None = None,
    hag: np.ndarray | None = None, hls: np.ndarray | None = None, frozen: np.ndarray | None = None,
    instances_source: Path | str | None = None, geometry_config: dict | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Apply the outdoor section in memory (refine.py). The point count never changes: deletions
    become Unknown. Returns the (possibly) new labels and the report (None when off)."""
    from samcloud.engine.profiles.engine import apply_profiles

    if section is None or not section.stage_enabled(stage):
        return labels, None
    instances = None
    if _needs(section, "instance") and instances_source is not None and Path(instances_source).is_file():
        from samcloud.engine.profiles.cloud_io import read_npz
        from samcloud.engine.profiles.segments import map_ids_by_nearest

        snapshot = read_npz(instances_source)
        instances = map_ids_by_nearest(snapshot["xyz"], snapshot["instance_id"], xyz,
                                       float(section.settings["instance_attach_m"]),
                                       snapshot.get("scalar_class"), labels)
    superpoints = None
    if _needs(section, "superpoint"):
        print("Class profiles: superpoints are not built for outdoor clouds; fallback segments used.")
    height_refs = {}
    if hag is not None:
        height_refs["ground"] = hag
    if hls is not None:
        height_refs["support"] = hls
    result = apply_profiles(
        xyz, labels, scores, instances, section, "outdoor", rgb=rgb, superpoints=superpoints,
        height_refs=height_refs, frozen=frozen, allow_delete=False, stage=stage, geometry_config=geometry_config,
        log=lambda message: print(f"Class profiles: {message}"),
    )
    return result.labels.astype(labels.dtype, copy=False), result.report
