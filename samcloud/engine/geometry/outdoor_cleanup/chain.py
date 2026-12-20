# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Chain runner of the outdoor cleanup inside ``refine.refine_classification``.

Stages (positions inside the refinement) and the fixed step order::

    surface          1   lawn_segments      (replaces surface.apply_surface_rule)
    flat roof        2   flat_roof          (configuration only: effective_geometry_config)
    after_flat_roof  3a  raised_manhole, 3b curb_pave_rel (features['pave_rel']), snapshot of the labels
    rules            4   fence_carpet, curb_pave_rel (rule keys), 4w reassign_whitelist (recipient table)
    before_majority  4w  reassign_whitelist (unknown pass), 4w2 unknown_all, 6a ground_window, 6b terrain_manhole,
                     6c pole_gate, 6d fence_corridor, 6d2 carpet_strip, 6e power_line_gate
    majority         7a  wall_protect (per-point locks for refine's neighbourhood majority)
    after_majority   8   reassign_whitelist (majority guard), 9 terrace_fill, 10 paving_unify

Every step gets its own copy of the labels; never-classified points are restored after each step; a step that
raises is logged and its labels are discarded (the refinement goes on with the labels before the step).
"""

from __future__ import annotations

import time
import traceback
from collections import Counter
from typing import Any, Callable

import numpy as np

from samcloud.engine.geometry.outdoor_cleanup.common import StepContext
from samcloud.engine.geometry.outdoor_cleanup.config import (
    CleanupConfig, cleanup_from_geometry, effective_geometry_config, validate_classes,
)
from samcloud.engine.geometry.outdoor_cleanup.fences import run_carpet_strip, run_fence_corridor
from samcloud.engine.geometry.outdoor_cleanup.lawn import run_lawn_segments
from samcloud.engine.geometry.outdoor_cleanup.manhole import run_raised_manhole, run_terrain_manhole
from samcloud.engine.geometry.outdoor_cleanup.objects import run_ground_window, run_pole_gate, run_power_line_gate
from samcloud.engine.geometry.outdoor_cleanup.paving import run_paving_unify
from samcloud.engine.geometry.outdoor_cleanup.reassign import (
    run_majority_guard, run_reassign_unknown_pass, run_unknown_all, whitelist_table,
)
from samcloud.engine.geometry.outdoor_cleanup.terrain import run_curb_pave_rel, run_terrace_fill
from samcloud.engine.geometry.outdoor_cleanup.walls import wall_locks

STEP_ORDER = [
    "lawn_segments", "flat_roof", "raised_manhole", "curb_pave_rel", "fence_carpet", "reassign_whitelist",
    "unknown_all", "ground_window", "terrain_manhole", "pole_gate", "fence_corridor", "carpet_strip",
    "power_line_gate", "wall_protect", "terrace_fill", "paving_unify",
]


class OutdoorCleanup:
    """State of one refinement run with the chain switched on."""

    def __init__(self, cleanup: CleanupConfig, config: dict, *, xyz: np.ndarray, rgb: np.ndarray | None,
                 input_labels: np.ndarray, frozen: np.ndarray, id_to_name: dict[int, str], name_to_id: dict[str, int],
                 scores: dict[str, np.ndarray] | None, log: Callable[[str], None] | None = None):
        self.cleanup = cleanup
        self.config = effective_geometry_config(config, cleanup)
        self.xyz, self.rgb = xyz, rgb
        self.input_labels = input_labels
        self.frozen = frozen
        self.id_to_name, self.name_to_id = id_to_name, name_to_id
        self.scores = scores
        self.snapshots: dict[str, np.ndarray] = {}
        self.steps: list[dict[str, Any]] = []
        self.log = log or print
        self.started = time.perf_counter()
        n_ids = max(max(id_to_name, default=0), 0) + 1
        lists = cleanup.recipients["reassign"]
        self.allowed_targets = whitelist_table(lists, name_to_id, n_ids) if cleanup.on("reassign_whitelist") else None
        self.missing_classes = validate_classes(cleanup, name_to_id)

    # ------------------------------------------------------------------ plumbing
    def _context(self, labels: np.ndarray, features: dict[str, np.ndarray]) -> StepContext:
        return StepContext(xyz=self.xyz, rgb=self.rgb, labels=labels.copy(), input_labels=self.input_labels,
                           features=features, scores=self.scores, id_to_name=self.id_to_name,
                           name_to_id=self.name_to_id, config=self.config, frozen=self.frozen,
                           snapshots=self.snapshots)

    def _record(self, name: str, stage: str, before: np.ndarray, after: np.ndarray, seconds: float,
                report: dict | None = None, error: str | None = None) -> None:
        changed = np.flatnonzero(before != after)
        pairs = Counter(zip(before[changed].tolist(), after[changed].tolist()))
        entry: dict[str, Any] = {
            "step": name, "stage": stage, "changed_points": int(len(changed)), "seconds": round(seconds, 2),
            "transitions": [{"from": self.id_to_name.get(a, "unknown"), "to": self.id_to_name.get(b, "unknown"),
                             "count": int(c)} for (a, b), c in pairs.most_common(10)],
        }
        if report:
            entry["report"] = {k: v for k, v in report.items() if isinstance(v, (int, float, str, bool, list, dict, type(None)))}
        if error:
            entry["error"] = error
        self.steps.append(entry)
        self.log(f"Outdoor cleanup: {name:<26s} {len(changed):>10,} points {seconds:7.1f} s" + (f"  ERROR {error}" if error else ""))

    def _run(self, name: str, stage: str, labels: np.ndarray, features: dict[str, np.ndarray],
             function: Callable[[StepContext], np.ndarray], recipients: list[str] | None = None) -> np.ndarray:
        """Runs one step on a label copy. With ``recipients`` every changed point must go from one of these classes to
        another of them; otherwise the step counts as failed and its labels are discarded."""
        ctx = self._context(labels, features)
        clock = time.perf_counter()
        try:
            new = np.asarray(function(ctx))
            if new.shape != labels.shape:
                raise ValueError(f"step returned shape {new.shape}, expected {labels.shape}")
            new = new.astype(labels.dtype, copy=True)
            new[self.frozen] = labels[self.frozen]
            if recipients is not None:
                allowed = np.array(sorted({self.name_to_id[r] for r in recipients if r in self.name_to_id}),
                                   dtype=labels.dtype)
                changed = new != labels
                if not (np.isin(labels[changed], allowed).all() and np.isin(new[changed], allowed).all()):
                    raise ValueError(f"step changed points outside its recipients {list(recipients)}")
        except Exception as error:  # noqa: BLE001 - one failing step must not stop the refinement
            self._record(name, stage, labels, labels, time.perf_counter() - clock, ctx.report,
                         f"{type(error).__name__}: {error}")
            self.log(traceback.format_exc(limit=3))
            return labels
        self._record(name, stage, labels, new, time.perf_counter() - clock, ctx.report)
        return new

    # ------------------------------------------------------------------ stages
    def surface_rule(self, class_ids: np.ndarray, hag: np.ndarray, surface_config: dict,
                     fallback: Callable[[], tuple[np.ndarray, dict]]) -> tuple[np.ndarray, dict]:
        """Step 1 instead of the repo surface rule (which still runs when the step is off)."""
        if not self.cleanup.on("lawn_segments") or self.rgb is None:
            return fallback()
        clock = time.perf_counter()
        try:
            out, report = run_lawn_segments(class_ids, self.xyz, self.rgb, hag, self.name_to_id, surface_config,
                                            self.cleanup.params("lawn_segments"))
        except Exception as error:  # noqa: BLE001
            self._record("lawn_segments", "surface", class_ids, class_ids, time.perf_counter() - clock, None,
                         f"{type(error).__name__}: {error}")
            return fallback()
        out = np.asarray(out).astype(class_ids.dtype)
        out[self.frozen] = class_ids[self.frozen]
        self._record("lawn_segments", "surface", class_ids, out, time.perf_counter() - clock, report)
        return out, {"outdoor_cleanup_lawn_segments": report.get("forced_ground_points", 0)}

    def after_flat_roof(self, labels: np.ndarray, features: dict[str, np.ndarray]) -> np.ndarray:
        if self.cleanup.on("raised_manhole"):
            labels = self._run("raised_manhole", "after_flat_roof", labels, features,
                               lambda ctx: run_raised_manhole(ctx, self.cleanup.params("raised_manhole")))
        if self.cleanup.on("curb_pave_rel"):
            labels = self._run("curb_pave_rel", "after_flat_roof", labels, features,
                               lambda ctx: run_curb_pave_rel(ctx, self.cleanup.params("curb_pave_rel")))
        self.snapshots["after_flat_roof"] = labels.copy()
        return labels

    def before_majority(self, labels: np.ndarray, features: dict[str, np.ndarray]) -> np.ndarray:
        c, r = self.cleanup, self.cleanup.recipients
        if c.on("reassign_whitelist") and c.params("reassign_whitelist")["unknown_pass"]:
            labels = self._run("reassign_unknown_pass", "before_majority", labels, features,
                               lambda ctx: run_reassign_unknown_pass(ctx, c.params("reassign_whitelist"), r["reassign"]))
        steps: list[tuple[str, Callable[[StepContext], np.ndarray]]] = [
            ("unknown_all", lambda ctx: run_unknown_all(ctx, c.params("unknown_all"), r["unknown_all"])),
            ("ground_window", lambda ctx: run_ground_window(ctx, c.params("ground_window"), r["ground_window"])),
            ("terrain_manhole", lambda ctx: run_terrain_manhole(ctx, c.params("terrain_manhole"), r["terrain_manhole"])),
            ("pole_gate", lambda ctx: run_pole_gate(ctx, c.params("pole_gate"), r["pole_gate"])),
            ("fence_corridor", lambda ctx: run_fence_corridor(ctx, c.params("fence_corridor"))),
            ("carpet_strip", lambda ctx: run_carpet_strip(ctx, c.params("carpet_strip"))),
            ("power_line_gate", lambda ctx: run_power_line_gate(ctx, c.params("power_line_gate"))),
        ]
        for name, function in steps:
            if c.on(name):
                labels = self._run(name, "before_majority", labels, features, function)
        self.snapshots["before_majority_end"] = labels.copy()
        return labels

    def majority_locks(self, labels: np.ndarray, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Keyword arguments for ``neighbourhood_majority``: per-point locks of step 7a (empty when off/failed)."""
        if not self.cleanup.on("wall_protect"):
            return {}
        ctx = self._context(labels, features)
        clock = time.perf_counter()
        try:
            locked = wall_locks(ctx, self.cleanup.params("wall_protect"))
        except Exception as error:  # noqa: BLE001
            self._record("wall_protect", "majority", labels, labels, time.perf_counter() - clock, ctx.report,
                         f"{type(error).__name__}: {error}")
            return {}
        self._record("wall_protect", "majority", labels, labels, time.perf_counter() - clock, ctx.report)
        return {"locked": locked}

    def after_majority(self, labels: np.ndarray, features: dict[str, np.ndarray]) -> np.ndarray:
        c = self.cleanup
        if "before_majority_end" in self.snapshots:
            self._record("neighbourhood_majority", "majority (refine)", self.snapshots["before_majority_end"], labels, 0.0)
        if c.on("reassign_whitelist") and c.params("reassign_whitelist")["majority_guard"] and "before_majority_end" in self.snapshots:
            labels = self._run("reassign_majority_guard", "after_majority", labels, features,
                               lambda ctx: run_majority_guard(ctx, c.recipients["reassign"]))
        if c.on("terrace_fill"):
            labels = self._run("terrace_fill", "after_majority", labels, features,
                               lambda ctx: run_terrace_fill(ctx, c.params("terrace_fill")))
        if c.on("paving_unify"):
            labels = self._run("paving_unify", "after_majority", labels, features,
                               lambda ctx: run_paving_unify(ctx, c.params("paving_unify"), c.recipients["paving"]),
                               recipients=c.recipients["paving"])
        return labels

    def report(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "steps_enabled": {name: self.cleanup.on(name) for name in STEP_ORDER},
            "missing_classes": self.missing_classes,
            "steps": self.steps,
            "seconds": round(time.perf_counter() - self.started, 1),
        }


def outdoor_cleanup_for(config: dict, *, force_enabled: bool | None = None, **state) -> OutdoorCleanup | None:
    """The chain for this refinement, or None when ``outdoor_cleanup.enabled`` is false (the default)."""
    from samcloud.engine.geometry.outdoor_cleanup.config import SECTION

    section = config.get(SECTION)
    if force_enabled is None and not (isinstance(section, dict) and section.get("enabled")):
        return None  # off: the section is not even parsed
    cleanup = cleanup_from_geometry(config, force_enabled=force_enabled)
    if not cleanup.enabled:
        return None
    if state.get("input_labels") is not None:
        state["input_labels"] = state["input_labels"].copy()  # copied only now that the chain is enabled
    return OutdoorCleanup(cleanup, config, **state)
