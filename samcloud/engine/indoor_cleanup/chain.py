# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Chain runner and file stage of the indoor cleanup.

The order of the steps is fixed here (decision round 1, section 2). Each step sees the labels and instances
left by the previous one; deletions are collected and applied once at the end, so all arrays stay row
aligned while the chain runs. Guards: vertical unknown points on a wall plane (curtains) never change except in
the level step (which only touches horizontal points); fallbacks of the gate / stray / veto steps only assign
the recipient classes; points on a mirror plane are reported and, with the mirror guard, never change.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from samcloud.engine.indoor_cleanup.ceiling_attached import run_ceiling_attached
from samcloud.engine.indoor_cleanup.common import (
    CleanupError, Context, StepResult, levels_from_planes, pillar_mask, transitions,
)
from samcloud.engine.indoor_cleanup.config import CleanupConfig, load_cleanup_config
from samcloud.engine.indoor_cleanup.floor_veto import run_floor_veto
from samcloud.engine.indoor_cleanup.instance_repair import run_instance_repair
from samcloud.engine.indoor_cleanup.instance_sanity import run_instance_compactness, run_instance_sanity
from samcloud.engine.indoor_cleanup.kitchen import run_kitchen
from samcloud.engine.indoor_cleanup.levels import run_ceiling_wall_plane, run_levels
from samcloud.engine.indoor_cleanup.openings import run_mixed_openings, run_window_offplane
from samcloud.engine.indoor_cleanup.profile_gates import run_profile_section
from samcloud.engine.indoor_cleanup.sanitary import run_sanitary_fill, run_sanitary_stray
from samcloud.engine.indoor_cleanup.washbasin import run_washbasin

REPORT_NAME = "indoor_cleanup.json"
INDOOR_PROFILES_STEP = "indoor_profiles"  # generic indoor class profiles with indoor.after_instances: true

# (name, function, needs fitted levels)
STEPS: list[tuple[str, Callable[..., StepResult], bool]] = [
    ("instance_sanity", run_instance_sanity, True),
    ("instance_compactness", run_instance_compactness, False),
    ("instance_repair", run_instance_repair, False),
    ("structure_gates", None, False),
    ("service_gates", None, False),
    (INDOOR_PROFILES_STEP, None, False),
    ("levels", run_levels, True),
    ("ceiling_attached", run_ceiling_attached, True),
    ("kitchen", run_kitchen, True),
    ("washbasin", run_washbasin, True),
    ("sanitary_fill", run_sanitary_fill, True),
    ("sanitary_stray", run_sanitary_stray, False),
    ("floor_veto", run_floor_veto, True),
    ("ceiling_wall_plane", run_ceiling_wall_plane, True),
    ("window_offplane", run_window_offplane, True),
    ("mixed_openings", run_mixed_openings, True),
]
STEP_ORDER = [name for name, _, _ in STEPS]
CURTAIN_EXEMPT = {"levels"}


def _step_call(name: str, function, ctx: Context, step, indoor_section) -> StepResult:
    if name in ("structure_gates", "service_gates"):
        return run_profile_section(ctx, step.section)
    if name == INDOOR_PROFILES_STEP:
        return run_profile_section(ctx, indoor_section)
    return function(ctx, step.params)


def run_chain(ctx: Context, config: CleanupConfig, steps: list[str] | None = None, *, indoor_section=None,
              log: Callable[[str], None] | None = None,
              on_step: Callable[[str, np.ndarray, np.ndarray], None] | None = None,
              ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run the enabled steps (or exactly ``steps``) in the fixed order on ``ctx`` (changed in place).

    Returns (final labels, keep mask, report). Labels of deleted points are kept in the array; ``keep`` marks
    the rows that survive.
    """
    log = log or (lambda message: None)
    started = time.perf_counter()
    if steps is not None:
        unknown = sorted(set(steps) - set(STEP_ORDER))
        if unknown:
            raise CleanupError(f"unknown step(s) {', '.join(unknown)} (known: {', '.join(STEP_ORDER)})")
    labels0 = ctx.labels.copy()
    delete_all = np.zeros(ctx.N, dtype=bool)
    guards = config.guards
    band = np.zeros(ctx.N, dtype=bool)
    if ctx.has_levels:  # points on a mirror plane: always reported, frozen only with the mirror guard
        band = ctx.mirror_band(float(guards["mirror"]["band_m"]), float(guards["mirror"]["margin_m"]))
    frozen = band if guards["mirror"]["enabled"] else np.zeros(ctx.N, dtype=bool)
    pillar = np.zeros(ctx.N, dtype=bool)
    pillar_records: list[dict] = []
    if guards["pillar"]["enabled"]:  # real pillars keep their class in the listed steps
        pillar, pillar_records = pillar_mask(ctx, labels0, guards["pillar"])
    pillar_steps = set(guards["pillar"]["steps"] or [])
    curtain = None
    recipients = None
    if guards["recipients"]["enabled"]:
        recipients = np.zeros(len(ctx.class_names), dtype=bool)
        recipients[ctx.cids(guards["recipients"]["classes"])] = True
    recipient_steps = set(guards["recipients"]["steps"] or [])
    report_steps = []
    instances_changed = False
    for name, function, needs_levels in STEPS:
        if name == INDOOR_PROFILES_STEP:
            enabled = indoor_section is not None and (steps is None or name in steps)
            step = None
        else:
            step = config.steps[name]
            enabled = (name in steps) if steps is not None else step.enabled
        entry: dict[str, Any] = {"step": name, "enabled": bool(enabled)}
        report_steps.append(entry)
        if not enabled:
            continue
        if needs_levels and not ctx.has_levels:
            entry["skipped"] = "no fitted floor/ceiling levels"
            continue
        clock = time.perf_counter()
        before = ctx.labels.copy()
        ctx.recipients = recipients if name in recipient_steps else None
        try:
            result = _step_call(name, function, ctx, step, indoor_section)
        except CleanupError:
            raise
        except Exception as error:  # noqa: BLE001 - one failing step must not lose the others
            entry.update(error=f"{type(error).__name__}: {error}", seconds=round(time.perf_counter() - clock, 3))
            log(f"Indoor cleanup: step {name} failed ({error}); labels of this step discarded.")
            continue
        finally:
            ctx.recipients = None
        if result.skipped:
            entry.update(skipped=result.skipped, seconds=round(time.perf_counter() - clock, 3))
            continue
        new = before if result.labels is None else np.asarray(result.labels).astype(before.dtype, copy=False)
        recipient_reverted = 0
        if recipients is not None and name in recipient_steps:
            # central whitelist (the steps also restrict their own fallbacks): a recipient step may only assign the
            # recipient classes; anything else is reverted to the label before the step (host-plane returns exempt)
            allowed = np.zeros(max(256, len(recipients)), dtype=bool)
            allowed[:len(recipients)] = recipients
            forbidden = (new != before) & ~allowed[new.astype(np.int64)]
            if result.recipient_exempt is not None:
                forbidden &= ~np.asarray(result.recipient_exempt, dtype=bool)
            if forbidden.any():
                new = new.copy()
                new[forbidden] = before[forbidden]
                recipient_reverted = int(forbidden.sum())
        changed = new != before
        guarded = frozen.copy()
        if name in pillar_steps:
            guarded |= pillar
        if guards["curtain"]["enabled"] and name not in CURTAIN_EXEMPT and ctx.has_levels:
            if curtain is None:
                curtain = ctx.vert & (ctx.dwall <= float(guards["curtain"]["wall_plane_m"]))
            guarded |= curtain & (before == ctx.cid("unknown"))
        reverted = changed & guarded
        if reverted.any():
            new = new.copy()
            new[reverted] = before[reverted]
        delete = np.zeros(ctx.N, dtype=bool) if result.delete is None else np.asarray(result.delete, dtype=bool) & ~guarded
        delete &= ~delete_all
        ctx.labels = new
        if result.instance_id is not None or result.instances is not None:
            ctx.set_instances(result.instance_id, result.instances)
            instances_changed = True
        delete_all |= delete
        if on_step is not None:
            on_step(name, before, new)
        entry.update(seconds=round(time.perf_counter() - clock, 3), changed_points=int((new != before).sum()),
                     deleted_points=int(delete.sum()), guarded_points=int(reverted.sum()),
                     recipient_reverted_points=recipient_reverted,
                     transitions=transitions(before, new, ctx.class_names, top=15), stats=result.stats)
        log(f"Indoor cleanup: {name}: {entry['changed_points']:,} relabelled, {entry['deleted_points']:,} deleted "
            f"({entry['seconds']:.1f} s).")
    keep = ~delete_all
    report = {
        "points": int(ctx.N), "changed_points": int(((ctx.labels != labels0) & keep).sum()),
        "deleted_points": int(delete_all.sum()), "instances_changed": instances_changed,
        "recipient_reverted_points": int(sum(e.get("recipient_reverted_points", 0) for e in report_steps)),
        "frozen_mirror_points": int(frozen.sum()), "mirror_band_points": int(band.sum()),
        "pillar_points": int(pillar.sum()), "pillar_clusters": pillar_records[:20],
        "mirror_band_changed_points": int((band & ((ctx.labels != labels0) | ~keep)).sum()),
        "mirror_band_matrix": transitions(labels0[band], ctx.labels[band], ctx.class_names, keep[band], top=10),
        "relabel_matrix": transitions(labels0, ctx.labels, ctx.class_names, keep),
        "steps": report_steps, "levels": _levels_summary(ctx.levels),
        "seconds": round(time.perf_counter() - started, 3),
    }
    return ctx.labels, keep, report


def _levels_summary(levels: dict | None) -> dict | None:
    if levels is None:
        return None
    return {"floor_z": round(levels["floor_z"], 4), "ceil_z": round(levels["ceil_z"], 4), "Hc": round(levels["Hc"], 4),
            "walls": len(levels["walls"]), "mirrors": len(levels.get("mirrors") or []),
            "floor_levels": levels.get("floor_levels"), "ceiling_levels": levels.get("ceiling_levels"),
            "floor_choice": levels.get("floor_choice"), "ceiling_choice": levels.get("ceiling_choice"),
            "wall_planes": [{"normal": w["normal"], "offset": round(w["offset"], 4), "extent": w["extent"]}
                            for w in levels["walls"]]}


# --------------------------------------------------------------------------- files


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}.cleanup_", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    try:
        Path(name).write_text(text, encoding="utf-8")
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _temporary(target: Path) -> Path:
    """An empty temporary file next to ``target`` (same folder, so os.replace stays atomic)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{target.stem}.cleanup_", suffix=target.suffix, dir=target.parent)
    os.close(handle)
    return Path(name)


def _scale_instances(instances: list[dict], factor: float) -> list[dict]:
    if factor == 1.0:
        return copy.deepcopy(instances)
    out = copy.deepcopy(instances)
    for inst in out:
        for key in ("bbox_min", "bbox_max", "centroid"):
            if inst.get(key) is not None:
                inst[key] = [float(v) * factor for v in inst[key]]
    return out


def _read_instances(path: Path | None) -> tuple[dict | None, list[dict]]:
    if path is None or not Path(path).is_file():
        return None, []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data, list(data.get("instances") or [])


def run_stage(
    classified_ply: Path | str, scores_path: Path | str | None, instances_json: Path | str | None,
    planes: dict | None, config: CleanupConfig | Path | str | None = None, report_dir: Path | str | None = None, *,
    units_per_metre: float = 1.0, classes_json: Path | str | None = None, steps: list[str] | None = None,
    mode: str | None = None, out_dir: Path | str | None = None, force: bool = False,
    log: Callable[[str], None] | None = print, project_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Run the chain on product files.

    In the pipeline (``out_dir`` None) the PLY, the score NPZ and ``instances.json`` are rewritten in place,
    only when something changed. With ``out_dir`` (CLI) the three outputs are written there (inputs untouched).
    Returns None without touching any file when the section is disabled and ``force`` is False.
    ``planes`` = ``surface_fusion["planes"]`` (+ optional ``mirrors``) in cloud units.
    ``project_dir`` (optional) gives the instance repair its photo evidence (person check of the instances).
    """
    from samcloud.engine.profiles.cloud_io import cloud_arrays, per_point_scores, read_cloud, read_npz, write_cloud, write_npz
    from samcloud.engine.profiles.engine import filter_rows
    from samcloud.engine.profiles.schema import class_entries

    if not isinstance(config, CleanupConfig):
        config = load_cleanup_config(config, classes_json)
    if not config.enabled and not force:
        return None
    started = time.perf_counter()
    log = log or (lambda message: None)
    mode = mode or config.mode
    if mode not in ("apply", "audit"):
        raise CleanupError("mode must be 'apply' or 'audit'")
    classified_ply = Path(classified_ply)
    vertex = read_cloud(classified_ply)
    xyz, rgb, labels = cloud_arrays(vertex)
    unit = float(units_per_metre) if units_per_metre and units_per_metre > 0 else 1.0
    if unit != 1.0:
        xyz = (xyz.astype(np.float64) / unit).astype(np.float32)
    scores_file = Path(scores_path) if scores_path is not None and Path(scores_path).is_file() else None
    all_scores = read_npz(scores_file) if scores_file is not None else None
    scores = per_point_scores(all_scores, len(labels)) if all_scores is not None else None
    reference = None if all_scores is None else all_scores.get("top1_class")
    if all_scores is not None and (not scores or (reference is not None and len(reference) != len(labels))):
        log("WARNING: Indoor cleanup: score file is not row-aligned with the cloud; scores ignored.")
        scores, all_scores = None, None
    names = vertex.dtype.names or ()
    instance_id = np.asarray(vertex["instance_id"]).astype(np.int64) if "instance_id" in names else None
    instances_path = Path(instances_json) if instances_json is not None else None
    instances_data, instances = _read_instances(instances_path)
    resolver_names = ["unknown", *[entry.split(",", 1)[0].strip().lower() for entry in class_entries("indoor", classes_json)]]
    levels = levels_from_planes(planes, unit)
    ctx = Context(xyz, labels, resolver_names, scores=scores, instance_id=instance_id,
                  instances=_scale_instances(instances, 1.0 / unit), levels=levels, rgb=rgb, geometry=config.geometry)
    if "fine_term" in names:
        labels_json = classified_ply.with_name("fine_labels.json")
        if labels_json.is_file():
            data = json.loads(labels_json.read_text(encoding="utf-8"))
            ctx.shared["fine_terms"] = np.asarray(vertex["fine_term"]).astype(np.int64)
            ctx.shared["fine_labels"] = [str(label) for label in data.get("labels", [])]
    repair = config.steps.get("instance_repair")
    if (project_dir is not None and instance_id is not None and repair is not None and repair.params.get("person_check")
            and ((steps is None and repair.enabled) or (steps is not None and "instance_repair" in steps))):
        try:
            from samcloud.engine.indoor_cleanup.transient import person_shares

            ctx.shared["person_share"] = person_shares(project_dir, xyz.astype(np.float64) * unit, instance_id, instances,
                                                       classes=tuple(repair.params["classes"]), log=log)
        except Exception as error:  # noqa: BLE001 - the person check is optional evidence
            log(f"Instance repair: person check failed ({type(error).__name__}: {error})")
    indoor_section = None
    try:
        from samcloud.engine.profiles.hooks import load_section_safely

        source = None if config.source is None else Path(config.source)
        section = load_section_safely("indoor", source if source is not None and source.is_file() else None, classes_json)
        if section is not None and section.stage_enabled("after_instances"):
            indoor_section = section
    except Exception:  # noqa: BLE001 - the generic profiles are optional here
        indoor_section = None
    final, keep, report = run_chain(ctx, config, steps, indoor_section=indoor_section, log=log)
    report.update({"enabled": True, "mode": mode, "units_per_metre": unit,
                   "inputs": {"cloud": str(classified_ply), "scores": None if scores_file is None else str(scores_file),
                              "instances": None if instances_path is None else str(instances_path),
                              "config": config.source},
                   "steps_requested": steps, "planes_available": levels is not None,
                   "instances_available": instance_id is not None, "scores_available": scores is not None})
    if levels is None:
        log("WARNING: Indoor cleanup: no fitted floor/ceiling levels; level-based steps skipped.")
    changed = report["changed_points"] > 0 or report["deleted_points"] > 0 or report["instances_changed"]
    outputs = {}
    if mode == "apply" and (changed or out_dir is not None):
        target_dir = Path(out_dir) if out_dir is not None else classified_ply.parent
        ply_out = target_dir / classified_ply.name if out_dir is not None else classified_ply
        new_vertex = vertex.copy()
        new_vertex["scalar_class"] = final.astype(vertex.dtype["scalar_class"])
        if instance_id is not None:
            new_vertex["instance_id"] = ctx.instance_id.astype(vertex.dtype["instance_id"])
        # every output is written to a temporary file first and only then swapped in, so a failure never leaves
        # the PLY and the score NPZ with different row counts
        staged: list[tuple[str, Path, Path]] = []  # (output, temporary, target)
        try:
            staged.append(("cloud", _temporary(ply_out), ply_out))
            write_cloud(staged[-1][1], new_vertex[keep])
            if all_scores is not None:
                merged = dict(all_scores)
                moved = (final != labels) & keep
                top1 = merged.get("top1_class")
                if top1 is not None and np.ndim(top1) == 1 and len(top1) == len(labels):
                    top1 = np.asarray(top1).copy()
                    top1[moved] = final[moved].astype(top1.dtype)
                    merged["top1_class"] = top1
                name = scores_file.name[:-3] if scores_file.name.endswith(".gz") else scores_file.name
                scores_out = target_dir / name if out_dir is not None else scores_file
                if scores_out.suffix == ".gz":
                    scores_out = scores_out.with_suffix("")
                staged.append(("scores", _temporary(scores_out), scores_out))
                write_npz(staged[-1][1], filter_rows(merged, keep))
            if instances_data is not None and (report["instances_changed"] or out_dir is not None):
                data = dict(instances_data)
                data["instances"] = _scale_instances(ctx.instances, unit)
                instances_out = target_dir / instances_path.name if out_dir is not None else instances_path
                staged.append(("instances", _temporary(instances_out), instances_out))
                staged[-1][1].write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except BaseException:
            for _, temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            raise
        for _, temporary, target in staged:  # every output is complete on disk; swap them in one after the other
            os.replace(temporary, target)
        outputs = {key: str(target) for key, _, target in staged}
    if mode == "audit":
        report["would_change_points"] = report.pop("changed_points")
        report["would_delete_points"] = report.pop("deleted_points")
        report["changed_points"], report["deleted_points"] = 0, 0
    report["outputs"] = outputs
    report["seconds_total_with_io"] = round(time.perf_counter() - started, 3)
    for directory in {d for d in (report_dir, out_dir) if d is not None}:
        _atomic_write_text(Path(directory) / REPORT_NAME, json.dumps(report, indent=2, default=_json_default))
    return report


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
