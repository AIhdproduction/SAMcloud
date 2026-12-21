# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Product-level entry point of the class refinement (pipeline stage and CLI)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.context import RefineContext
from samcloud.engine.class_refine.rules import run_rules

REPORT_NAME = "class_refine_report.json"


def class_names(class_set: str, classes_json: Path | str | None = None, engine: str = "sam3") -> list[str]:
    """Class id -> name list of the class set (index 0 = 'unknown')."""
    from samcloud.engine.geometry.refine import class_name_mapping

    path = Path(classes_json) if classes_json else CONFIG_DIRECTORY / "classes.json"
    id_to_name, _ = class_name_mapping(path, class_set, engine)
    names = ["unknown"] * (max(id_to_name) + 1 if id_to_name else 1)
    for index, name in id_to_name.items():
        names[index] = name
    return names


def _temporary(path: Path) -> Path:
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}.refine_", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    return Path(name)


def _replace_all(staged: list[tuple[Path, Path]]) -> str | None:
    """Move every (temporary -> destination) in order, all or nothing: each old destination is set aside first and
    put back when a later replace fails (Windows: a viewer holds a file open), so the PLY and its scores never
    disagree. None on success, else the error (the old files are back where possible, temporaries removed)."""
    done: list[tuple[Path, Path | None]] = []
    error = None
    for temporary, destination in staged:
        backup = moved = None
        try:
            if destination.exists():
                backup = _temporary(destination)
                os.replace(destination, backup)
                moved = backup
            os.replace(temporary, destination)
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
            if moved is not None:
                done.append((destination, moved))  # the old file was set aside, the new one did not arrive: put it back
            elif backup is not None:
                backup.unlink(missing_ok=True)  # the empty placeholder; the old file never moved
            break
        done.append((destination, moved))
    if error is None:
        for _, backup in done:
            if backup is not None:
                backup.unlink(missing_ok=True)
        return None
    failed: list[str] = []
    for destination, backup in reversed(done):  # roll back to the old pair
        try:
            if backup is not None:
                os.replace(backup, destination)
            else:
                destination.unlink(missing_ok=True)
        except OSError as exc:
            failed.append(f"{destination.name}: {exc}")
    for temporary, _ in staged:
        temporary.unlink(missing_ok=True)
    if failed:
        error += "; rollback failed for " + ", ".join(failed) + " (the files may disagree)"
    return error


def refine_arrays(xyz: np.ndarray, rgb: np.ndarray | None, labels: np.ndarray, names: list[str], class_set: str,
                  section: dict, scores: dict | None = None, rules: list[str] | None = None,
                  log: Callable[[str], None] | None = None) -> tuple[np.ndarray, list[dict], RefineContext]:
    """Run the rules on arrays (metres, z up): (new labels, per-rule reports, context)."""
    ctx = RefineContext(xyz, rgb, labels, names, scores, section, class_set)
    final, reports = run_rules(ctx, rules, log)
    return final, reports, ctx


def run_stage(classified_ply: Path | str, scores_path: Path | str | None, class_set: str,
              config: Path | str | dict | None = None, report_dir: Path | str | None = None, *,
              units_per_metre: float = 1.0, classes_json: Path | str | None = None, engine: str = "sam3",
              mode: str | None = None, out_path: Path | str | None = None, rules: list[str] | None = None,
              log: Callable[[str], None] | None = print) -> dict[str, Any] | None:
    """Refine the classes of a product PLY.

    In the pipeline (``out_path`` None) the PLY is rewritten in place (only when something changed) and the
    ``top1_class`` of a plain score NPZ follows the new labels. With ``out_path`` the refined PLY is written there and
    the inputs stay untouched. Returns None when the class set's section is disabled."""
    from samcloud.engine.profiles.cloud_io import cloud_arrays, per_point_scores, read_cloud, read_npz, write_cloud, write_npz

    settings = config if isinstance(config, dict) else load_settings(config)
    section = section_for(settings, class_set)
    if not section["enabled"] and rules is None:
        return None
    mode = mode or section["mode"]
    started = time.perf_counter()
    classified_ply = Path(classified_ply)
    vertex = read_cloud(classified_ply)
    xyz, rgb, labels = cloud_arrays(vertex)
    unit = float(units_per_metre) if units_per_metre and units_per_metre > 0 else 1.0
    xyz = xyz.astype(np.float64) / unit
    scores_file = Path(scores_path) if scores_path is not None and Path(scores_path).is_file() else None
    all_scores = read_npz(scores_file) if scores_file is not None else None
    scores = per_point_scores(all_scores, len(labels)) if all_scores is not None else None
    if scores is not None and not scores:
        scores = None
    names = class_names(class_set, classes_json, engine)
    final, reports, _ctx = refine_arrays(xyz, rgb, labels, names, class_set, section, scores, rules, log)
    changed = final != labels
    report: dict[str, Any] = {
        "enabled": True, "mode": mode, "class_set": class_set, "units_per_metre": unit,
        "points": int(len(labels)), "rules": reports, "scores_available": scores is not None,
        "inputs": {"cloud": str(classified_ply), "scores": None if scores_file is None else str(scores_file)},
    }
    key = "changed_points" if mode == "apply" else "would_change_points"
    report[key] = int(changed.sum())
    if mode == "apply" and (changed.any() or out_path is not None):
        target = Path(out_path) if out_path is not None else classified_ply
        new_vertex = vertex.copy()
        new_vertex["scalar_class"] = final.astype(vertex.dtype["scalar_class"])
        staged: list[tuple[Path, Path]] = []
        try:
            staged.append((_temporary(target), target))
            write_cloud(staged[-1][0], new_vertex)
            if out_path is None and all_scores is not None and scores_file.suffix == ".npz":
                top1 = all_scores.get("top1_class")
                if top1 is not None and np.ndim(top1) == 1 and len(top1) == len(labels):
                    merged = dict(all_scores)
                    top1 = np.asarray(top1).copy()
                    top1[changed] = final[changed].astype(top1.dtype)
                    merged["top1_class"] = top1
                    staged.append((_temporary(scores_file), scores_file))
                    write_npz(staged[-1][0], merged)
        except BaseException:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            raise
        # The scores first, the PLY last (the PLY is what later stages read); all or nothing
        staged.reverse()
        error = _replace_all(staged)
        if error is None:
            report["outputs"] = [str(destination) for _, destination in staged]
        else:
            report["outputs"] = []
            report["applied"] = False
            report.setdefault("warnings", []).append(
                f"class_refine: refined files not written ({error}); the previous PLY / scores pair is kept unchanged")
            if log:
                log(report["warnings"][-1])
    report["seconds"] = round(time.perf_counter() - started, 2)
    if report_dir is not None:
        Path(report_dir).mkdir(parents=True, exist_ok=True)
        (Path(report_dir) / REPORT_NAME).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
