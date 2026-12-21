# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Apply class profiles to a classified cloud: segment, check, reassign, report.

Order of work (deterministic, single pass on the input labelling):

1. segments are built per class (instance / superpoint / component / point, see ``segments.py``),
2. ``conflicts`` (specific over generic) relabel generic segments whose evidence names the specific
   class often enough and that pass the specific class profile,
3. every remaining segment of a class with an active profile is checked; a failing segment walks
   its ``on_fail`` list until one action succeeds. A reassignment target must itself pass its class
   profile (classes without an active profile accept everything, like ``refine.neighbour_reassign``),
4. ``mode='apply'`` returns the new labels, the keep mask (deleted points False) and an updated
   ``top1_class``; ``mode='audit'`` returns the input unchanged with the same report.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from samcloud.engine.profiles.checks import run_check
from samcloud.engine.profiles.features import FEATURE_NAMES, FeatureContext, SegmentFeatures
from samcloud.engine.profiles.schema import ActionSpec, ClassProfile, SectionProfiles
from samcloud.engine.profiles.segments import SOURCE_CODES, build_segments

KEEP, UNKNOWN = -1, 0


@dataclass
class ProfileResult:
    labels: np.ndarray
    keep: np.ndarray
    report: dict[str, Any]
    scores: dict[str, np.ndarray] | None
    segments: dict[str, dict[str, np.ndarray]] | None = None


def filter_rows(arrays: dict[str, np.ndarray], keep: np.ndarray) -> dict[str, np.ndarray]:
    """Drop deleted rows from every 1-D per-point array; other arrays pass through unchanged."""
    keep = np.asarray(keep, dtype=bool)
    return {name: (values[keep] if np.ndim(values) == 1 and len(values) == len(keep) else values)
            for name, values in arrays.items()}


class _Evaluator:
    """Caches check results per (segment set, judged class)."""

    def __init__(self, profiles: SectionProfiles, ctx: FeatureContext):
        self.profiles, self.ctx = profiles, ctx
        self.cache: dict[tuple, tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]] = {}

    def _run(self, sf: SegmentFeatures, cls: int, checks, require: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        failures: dict[str, np.ndarray] = {}
        verdicts = []
        for check in checks:
            if not check.enabled:
                continue
            result = run_check(check.name, sf, cls, check.params)
            verdicts.append(result.passed)
            failures[check.id] = ~result.passed
        if not verdicts:
            return np.ones(sf.S, dtype=bool), failures
        stacked = np.vstack(verdicts)
        return (stacked.all(axis=0) if require == "all" else stacked.any(axis=0)), failures

    def evaluate(self, sf: SegmentFeatures, profile: ClassProfile) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """Pass mask, failure masks per reason and the fine-term sub-profile index (-1 = base) per segment."""
        key = (sf.class_id, profile.class_id)
        if key in self.cache:
            return self.cache[key]
        passed, failures = self._run(sf, profile.class_id, profile.checks, profile.require)
        sub_index = np.full(sf.S, -1, dtype=np.int64)
        if profile.fine_terms:
            if self.ctx.fine_terms is None or not self.ctx.fine_labels:
                self.ctx.note("fine terms unavailable: fine_term sub-profiles skipped")
            else:
                dominant = sf.get("fine_dominant")
                for position, (label, sub) in enumerate(profile.fine_terms.items()):
                    if label not in self.ctx.fine_labels:
                        continue
                    members = dominant == self.ctx.fine_labels.index(label) + 1
                    if not members.any():
                        continue
                    sub_passed, sub_failures = self._run(sf, profile.class_id, sub.checks, profile.require)
                    if sub.mode == "replace":
                        passed = np.where(members, sub_passed, passed)
                        failures = {name: mask & ~members for name, mask in failures.items()}
                    else:
                        passed = np.where(members, passed & sub_passed, passed)
                    for name, mask in sub_failures.items():
                        failures[f"fine:{label}:{name}"] = mask & members
                    sub_index[members] = position
        self.cache[key] = (passed, failures, sub_index)
        return self.cache[key]

    def candidate_ok(self, sf: SegmentFeatures, candidates: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Whether each segment in ``rows`` passes the profile of its candidate class."""
        ok = np.ones(len(rows), dtype=bool)
        for cls in np.unique(candidates):
            if cls <= 0:
                ok[candidates == cls] = cls == 0
                continue
            profile = self.profiles.profile(int(cls))
            if profile is None:
                continue
            passed = self.evaluate(sf, profile)[0]
            members = candidates == cls
            ok[members] = passed[rows[members]]
        return ok


def _isolated(ctx: FeatureContext, sf: SegmentFeatures, rows: np.ndarray, radius_m: float) -> np.ndarray:
    """True for segments (``rows``) with no foreign point within ``radius_m`` of any of their points."""
    from scipy.spatial import cKDTree

    if not len(rows):
        return np.zeros(0, dtype=bool)
    if not hasattr(ctx, "_kdtree"):
        ctx._kdtree = cKDTree(np.asarray(ctx.xyz, dtype=np.float64))
    tree = ctx._kdtree
    member = np.isin(sf.segments.segment_id, rows)
    points = sf.segments.point_index[member]
    owner = sf.segments.segment_id[member]
    order = np.argsort(points, kind="stable")
    sorted_points, sorted_owner = points[order], owner[order]
    k = int(sf.segments.counts[rows].max()) + 1
    _, neighbours = tree.query(np.asarray(ctx.xyz[points], dtype=np.float64), k=min(k, tree.n),
                               distance_upper_bound=float(radius_m) * ctx.unit, workers=-1)
    neighbours = neighbours.reshape(len(points), -1)
    found = neighbours < tree.n
    position = np.clip(np.searchsorted(sorted_points, np.where(found, neighbours, 0)), 0, len(sorted_points) - 1)
    same = (sorted_points[position] == neighbours) & (sorted_owner[position] == owner[:, None])
    foreign_point = (found & ~same).any(axis=1)
    foreign_segment = np.zeros(sf.S, dtype=bool)
    foreign_segment[owner[foreign_point]] = True
    return ~foreign_segment[rows]


def _resolve(evaluator: _Evaluator, sf: SegmentFeatures, rows: np.ndarray, actions: list[ActionSpec],
             allow_delete: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Walk ``actions`` for the failing segments ``rows``: target class (-1 keep), delete flag, action name."""
    ctx = evaluator.ctx
    target = np.full(len(rows), KEEP, dtype=np.int64)
    delete = np.zeros(len(rows), dtype=bool)
    action_name = np.array(["unresolved"] * len(rows), dtype=object)
    pending = np.ones(len(rows), dtype=bool)
    for spec in actions:
        if not pending.any():
            break
        todo = np.flatnonzero(pending)
        seg_rows = rows[todo]
        params = spec.params
        if spec.action in ("host", "neighbour"):
            hist = sf.foreign_hist("neighbour_hist", sf.class_id)[seg_rows].astype(np.float64)
            if params.get("classes"):
                allowed = np.zeros(hist.shape[1], dtype=bool)
                allowed[ctx.resolve_ids(params["classes"])] = True
                hist[:, ~allowed] = 0
            total = hist.sum(axis=1)
            ranks = np.argsort(-hist, axis=1, kind="stable")
            max_rank = 1 if spec.action == "host" else hist.shape[1]
            assigned = np.zeros(len(todo), dtype=bool)
            for rank in range(max_rank):
                candidates = ranks[:, rank]
                support = hist[np.arange(len(todo)), candidates]
                eligible = ~assigned & (support > 0) & (support >= total * float(params.get("min_share", 0.0)))
                if not eligible.any():
                    continue
                idx = np.flatnonzero(eligible)
                ok = evaluator.candidate_ok(sf, candidates[idx], seg_rows[idx])
                accepted = idx[ok]
                target[todo[accepted]] = candidates[accepted]
                action_name[todo[accepted]] = spec.action
                assigned[accepted] = True
            pending[todo[assigned]] = False
        elif spec.action in ("top2", "win2"):
            column = "top2_class" if spec.action == "top2" else "win2_class"
            classes, share = sf.majority(column)
            candidates, share = classes[seg_rows], share[seg_rows]
            eligible = (candidates > 0) & (share >= float(params["min_share"]))
            idx = np.flatnonzero(eligible)
            if len(idx):
                ok = evaluator.candidate_ok(sf, candidates[idx], seg_rows[idx])
                accepted = idx[ok]
                target[todo[accepted]] = candidates[accepted]
                action_name[todo[accepted]] = spec.action
                pending[todo[accepted]] = False
        elif spec.action == "unknown":
            target[todo] = UNKNOWN
            action_name[todo] = "unknown"
            pending[todo] = False
        elif spec.action == "delete_if_isolated":
            small = sf.segments.counts[seg_rows] <= int(params["max_points"])
            idx = np.flatnonzero(small)
            if len(idx):
                lonely = idx[_isolated(ctx, sf, seg_rows[idx], float(params["radius_m"]))]
                if allow_delete:
                    delete[todo[lonely]] = True
                    action_name[todo[lonely]] = "delete"
                else:
                    target[todo[lonely]] = UNKNOWN
                    action_name[todo[lonely]] = "delete_as_unknown"
                pending[todo[lonely]] = False
        elif spec.action == "keep":
            action_name[todo] = "kept"
            pending[todo] = False
    return target, delete, list(action_name)


def _count(mask: np.ndarray, counts: np.ndarray) -> dict[str, int]:
    return {"segments": int(np.count_nonzero(mask)), "points": int(counts[mask].sum())}


def _scalar_table(sf: SegmentFeatures) -> dict[str, np.ndarray]:
    table: dict[str, np.ndarray] = {"segment": np.arange(sf.S), "source": sf.segments.source.copy()}
    for name, value in sf._cache.items():
        if name.startswith("_"):
            continue
        value = np.asarray(value)
        if value.ndim == 1 and len(value) == sf.S:
            table[name] = value
        elif value.ndim == 2 and len(value) == sf.S and value.shape[1] == 3:
            for axis in range(3):
                table[f"{name}_{axis}"] = value[:, axis]
    return table


def apply_profiles(
    xyz: np.ndarray,
    labels: np.ndarray,
    scores: dict[str, np.ndarray] | None,
    instances: np.ndarray | None,
    profiles: SectionProfiles,
    class_set: str | None = None,
    mode: str | None = None,
    *,
    rgb: np.ndarray | None = None,
    superpoints: np.ndarray | None = None,
    fine_terms: np.ndarray | None = None,
    fine_labels: list[str] | None = None,
    height_refs: dict[str, np.ndarray] | None = None,
    units_per_metre: float = 1.0,
    frozen: np.ndarray | None = None,
    allow_delete: bool = True,
    stage: str | None = None,
    geometry_config: dict | None = None,
    return_segments: bool = False,
    compute_all_features: bool = False,
    log: Callable[[str], None] | None = None,
) -> ProfileResult:
    """Check every segment against its class profile and reassign failures (see module docstring).

    ``labels`` are 1-based class ids (0 unknown, 255 never classified); ``scores`` are the 1-D arrays of
    ``classified_scores.npz``. ``frozen`` points are never segmented or changed but still count as
    neighbours. With ``allow_delete=False`` deletions become Unknown (for callers that must keep the
    point count).
    """
    started = time.perf_counter()
    labels = np.asarray(labels)
    if class_set is not None and class_set != profiles.class_set:
        raise ValueError(f"Profiles are for {profiles.class_set!r}, not {class_set!r}")
    mode = mode or profiles.mode
    if mode not in ("apply", "audit"):
        raise ValueError("mode must be 'apply' or 'audit'")
    point_count = len(labels)
    report: dict[str, Any] = {"enabled": profiles.enabled, "class_set": profiles.class_set, "mode": mode,
                              "stage": stage, "points": int(point_count)}
    if not (profiles.has_work or compute_all_features) or not point_count:
        report.update({"skipped": "no active class profile or conflict" if point_count else "empty cloud",
                       "changed_points": 0, "deleted_points": 0,
                       "seconds": {"total": round(time.perf_counter() - started, 3)}})
        return ProfileResult(labels.copy(), np.ones(point_count, dtype=bool), report,
                             None if scores is None else dict(scores))
    ctx = FeatureContext(xyz, labels, profiles.class_names, rgb=rgb, scores=scores, instances=instances,
                         superpoints=superpoints, fine_terms=fine_terms, fine_labels=fine_labels,
                         height_refs=height_refs, units_per_metre=units_per_metre, settings=profiles.settings,
                         class_set=profiles.class_set, geometry_config=geometry_config, note=log)
    settings = profiles.settings
    eligible = (labels.astype(np.int64) >= 1) & (labels.astype(np.int64) <= ctx.n_classes)
    if frozen is not None:
        eligible &= ~np.asarray(frozen, dtype=bool)
    active = {cid for cid, profile in profiles.classes.items() if profile.active}
    active |= {conflict.generic_id for conflict in profiles.conflicts if conflict.enabled}
    if compute_all_features:
        active |= set(np.unique(labels[eligible]).astype(int).tolist())

    def priority(class_id: int) -> int:
        profile = profiles.classes.get(class_id)
        return profile.priority if profile else 0

    timings: dict[str, float] = {}
    seg_features: dict[int, SegmentFeatures] = {}
    clock = time.perf_counter()
    for class_id in sorted(active, key=lambda cid: (-priority(cid), cid)):
        indices = np.flatnonzero(eligible & (labels == class_id))
        if not len(indices):
            continue
        segments = build_segments(
            profiles.source_for(class_id), indices, ctx.xyz, instances=instances, superpoints=superpoints,
            fallback=str(settings["fallback_source"]), voxel=float(settings["component_voxel_m"]) * ctx.unit,
            connectivity=int(settings["component_connectivity"]), note=ctx.note,
        )
        seg_features[class_id] = SegmentFeatures(ctx, segments, class_id)
    timings["segments"] = round(time.perf_counter() - clock, 3)
    evaluator = _Evaluator(profiles, ctx)
    new_labels = labels.copy()
    keep = np.ones(point_count, dtype=bool)
    per_class: dict[str, Any] = {}
    clock = time.perf_counter()
    decided: dict[int, np.ndarray] = {cid: np.zeros(sf.S, dtype=bool) for cid, sf in seg_features.items()}
    conflict_reports = []
    for conflict in sorted((c for c in profiles.conflicts if c.enabled), key=lambda c: -priority(c.specific_id)):
        sf = seg_features.get(conflict.generic_id)
        entry = {"specific": conflict.specific, "generic": conflict.generic, "segments": 0, "points": 0}
        conflict_reports.append(entry)
        if sf is None or not sf.S:
            continue
        share = sf.evidence_share(conflict.specific_id, conflict.evidence)
        hit = ~decided[conflict.generic_id] & (share >= conflict.ratio) & (sf.segments.counts >= conflict.min_points)
        specific_profile = profiles.profile(conflict.specific_id)
        if conflict.require_profile and specific_profile is not None and hit.any():
            hit &= evaluator.evaluate(sf, specific_profile)[0]
        decided[conflict.generic_id] |= hit
        entry.update(_count(hit, sf.segments.counts))
        rows = np.flatnonzero(hit)
        members = np.isin(sf.segments.segment_id, rows)
        new_labels[sf.segments.point_index[members]] = conflict.specific_id
        sf._cache["_decision"] = sf._cache.get("_decision", np.full(sf.S, "", dtype=object))
        sf._cache["_decision"][rows] = f"conflict:{conflict.specific}"
    timings["conflicts"] = round(time.perf_counter() - clock, 3)
    clock = time.perf_counter()
    for class_id, sf in seg_features.items():
        name = ctx.resolver.name(class_id)
        counts = sf.segments.counts
        decision = sf._cache.get("_decision", np.full(sf.S, "", dtype=object))
        sf._cache["_decision"] = decision
        entry: dict[str, Any] = {"class_id": int(class_id), "segments": int(sf.S), "points": int(counts.sum()),
                                 "segment_source": profiles.source_for(class_id),
                                 "conflict_relabelled": _count(decided[class_id], counts)}
        profile = profiles.profile(class_id)
        if profile is None:
            per_class[name] = entry
            continue
        passed, failures, sub_index = evaluator.evaluate(sf, profile)
        failing = ~passed & ~decided[class_id]
        entry["segments_failed"] = int(failing.sum())
        entry["points_failed"] = int(counts[failing].sum())
        entry["fail_reasons"] = {reason: _count(mask & failing, counts) for reason, mask in failures.items()
                                 if (mask & failing).any()}
        actions_report: dict[str, dict[str, int]] = {}
        rows_all = np.flatnonzero(failing)
        for position in np.unique(sub_index[rows_all]) if len(rows_all) else []:
            rows = rows_all[sub_index[rows_all] == position]
            actions = profile.on_fail
            if position >= 0:
                sub = list(profile.fine_terms.values())[int(position)]
                actions = sub.on_fail if sub.on_fail is not None else profile.on_fail
            target, delete, action_names = _resolve(evaluator, sf, rows, actions, allow_delete)
            for row, cls, gone, action in zip(rows, target, delete, action_names):
                if gone or cls == KEEP or action == "delete_as_unknown":
                    label = "delete" if gone else action
                else:
                    label = "unknown" if cls == 0 else f"{action}:{ctx.resolver.name(int(cls))}"
                decision[row] = label
                bucket = actions_report.setdefault(label, {"segments": 0, "points": 0})
                bucket["segments"] += 1
                bucket["points"] += int(counts[row])
            change_rows = rows[(target != KEEP) & ~delete]
            change_targets = target[(target != KEEP) & ~delete]
            if len(change_rows):
                lookup = np.full(sf.S, -1, dtype=np.int64)
                lookup[change_rows] = change_targets
                entry_targets = lookup[sf.segments.segment_id]
                hit = entry_targets >= 0
                new_labels[sf.segments.point_index[hit]] = entry_targets[hit]
            if delete.any():
                members = np.isin(sf.segments.segment_id, rows[delete])
                keep[sf.segments.point_index[members]] = False
        entry["actions"] = dict(sorted(actions_report.items()))
        per_class[name] = entry
    timings["checks"] = round(time.perf_counter() - clock, 3)
    if compute_all_features:
        clock = time.perf_counter()
        feature_seconds: dict[str, float] = {}
        for sf in seg_features.values():
            sf.compute_all(feature_seconds)
        timings["all_features"] = round(time.perf_counter() - clock, 3)
        report["feature_seconds"] = dict(sorted(feature_seconds.items(), key=lambda item: -item[1]))
    changed = (new_labels != labels) & keep
    pairs = labels[changed].astype(np.int64) * 256 + new_labels[changed].astype(np.int64)
    values, value_counts = np.unique(pairs, return_counts=True)
    matrix = [{"from": ctx.resolver.name(int(v // 256)), "to": ctx.resolver.name(int(v % 256)), "points": int(c)}
              for v, c in zip(values, value_counts)]
    deleted_values, deleted_counts = np.unique(labels[~keep], return_counts=True)
    matrix += [{"from": ctx.resolver.name(int(v)), "to": "deleted", "points": int(c)}
               for v, c in zip(deleted_values, deleted_counts)]
    matrix.sort(key=lambda row: (-row["points"], row["from"], row["to"]))
    timings["total"] = round(time.perf_counter() - started, 3)
    report.update({
        "changed_points": int(changed.sum()), "deleted_points": int((~keep).sum()),
        "evaluated_points": int(sum(int(sf.segments.counts.sum()) for sf in seg_features.values())),
        "per_class": per_class, "conflicts": conflict_reports, "relabel_matrix": matrix,
        "messages": list(ctx.messages), "seconds": timings,
        "settings": {key: value for key, value in settings.items()},
    })
    segments_out = None
    if return_segments:
        segments_out = {}
        for class_id, sf in seg_features.items():
            table = _scalar_table(sf)
            table["decision"] = np.asarray(sf._cache.get("_decision", np.full(sf.S, "", dtype=object))).astype(str)
            segments_out[ctx.resolver.name(class_id)] = table
    out_scores = None if scores is None else dict(scores)
    if mode == "audit":
        report["would_change_points"] = report.pop("changed_points")
        report["would_delete_points"] = report.pop("deleted_points")
        report["changed_points"], report["deleted_points"] = 0, 0
        return ProfileResult(labels.copy(), np.ones(point_count, dtype=bool), report, out_scores, segments_out)
    if out_scores is not None and "top1_class" in out_scores and len(out_scores["top1_class"]) == point_count:
        top1 = np.asarray(out_scores["top1_class"]).copy()
        top1[changed] = new_labels[changed].astype(top1.dtype)
        out_scores["top1_class"] = top1
    return ProfileResult(new_labels, keep, report, out_scores, segments_out)


__all__ = ["ProfileResult", "apply_profiles", "filter_rows", "FEATURE_NAMES", "SOURCE_CODES"]
