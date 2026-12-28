# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The expert-script tournament (P3): every run tests all versions per task slot and keeps the best result.

Flow of one review (``samcloud/assistant/review.py``, switch ``scripts_tournament``, default on):

1. :class:`OpsScorer` scores the current plan / scene (v0 = the built-in pipeline, unchanged).
2. :func:`samcloud.assistant.scripts.slot_evidence.build_slot_evidence` builds the evidence package of every ``ops``
   slot that has focus elements in this model; the package is cached per project (hold-out fast path).
3. :func:`run_slot_tournament` runs v0 and every active version of the slot in the sandbox, applies each result to a
   COPY (``domain.new_proposal``), runs the QA gate and the quality scorecard (realism + hygiene; the quality package
   re-measures the photo realism incrementally) and picks the best one: it must pass the score guard against v0 on the
   total, realism AND hygiene and gain >= ``scripts_tournament_min_gain`` points.  Ties: fewer ops, then more past wins,
   then the older version.  Versions whose ops touch elements the winner left alone are merged greedily ("best per
   element / area") while every merge passes the same guard.  Slots run one after the other on top of each other.
4. The combined winning ops are stored through the edit history (``source = "scripts_tournament"``): undoable, and
   re-applied after recomputes like every AI edit.  Every version's run is a line in ``<slot>/ledger.jsonl``.
5. The retire rule runs (:func:`samcloud.assistant.scripts.library.retire`), pending versions are promoted when a
   place is free.
6. The AI gets the result, the measures and the code of the best version per slot (:func:`prompt_block`) and may write
   an improved version with ``improve_slot_script`` (:func:`propose_version`): static check, run on this project's
   evidence, duplicate rejection by canonical AST hash and by behaviour hash (same output as v0 or an active version on
   the same evidence), lineage = the best version it improves, then the hold-out gate (:func:`holdout_gate`).

Plugin slots (outdoor reconstruction steps) are in :mod:`samcloud.assistant.scripts.plugins`.  Nothing here raises
into a review: every failure becomes a logged result.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from samcloud.assistant.scripts import library
from samcloud.assistant.scripts.api import validate_edits
from samcloud.assistant.scripts.checker import check_code
from samcloud.assistant.scripts.config import ScriptSettings, load_script_settings
from samcloud.assistant.scripts.sandbox import SandboxLimits, run_sandboxed
from samcloud.assistant.scripts.slots import (
    OPS,
    PLUGIN,
    SLOTS,
    TEMPLATE_OPS,
    TEMPLATE_PLUGIN,
    V0,
    V0_CODE,
    PluginResult,
    Slot,
    ops_evidence_score,
    plugin_evidence_score,
    slots_for,
)

LOGGER = logging.getLogger(__name__)

SOURCE = "scripts_tournament"
IMPROVE_TOOL = "improve_slot_script"
PROMPT_CODE_CHARS = 2500
PROMPT_TOTAL_CHARS = 9000
EPS = 1e-6

# appended (trusted) after the version's statically checked code: adapts run(evidence) to the sandbox runner's
# run(data, params) -> {"result", "edits"} contract
_WRAPPER = '''

samcloud_slot_entry = run


def run(data, params):
    output = samcloud_slot_entry(data)
    if output is None:
        output = []
    if isinstance(output, dict):
        ops = output.get("ops")
        return {"result": output, "edits": list(ops) if isinstance(ops, (list, tuple)) else []}
    return {"result": None, "edits": list(output)}
'''


# ------------------------------------------------------------------------------------------------------- runs
@dataclass
class VersionRun:
    """One version on one evidence package (and, for ops slots, on a copy of the model)."""

    version: str
    parent: str | None = None
    ok: bool = True
    error: str = ""
    error_kind: str = ""
    ops: list[dict[str, Any]] = field(default_factory=list)
    plugin: PluginResult | None = None
    warnings: list[str] = field(default_factory=list)
    behaviour: str = ""
    seconds: float = 0.0
    qa_ok: bool | None = None
    rejected: int = 0
    card: Any = None
    deltas: dict[str, float | None] = field(default_factory=dict)
    evaluation: dict[str, float] = field(default_factory=dict)
    win: bool = False
    better: bool = False

    @property
    def delta_total(self) -> float:
        value = self.deltas.get("total")
        return float(value) if value is not None else 0.0

    def output(self) -> Any:
        if self.plugin is not None:
            return {"replace": self.plugin.replace}
        return self.ops

    def summary(self) -> dict[str, Any]:
        return {"version": self.version, "parent": self.parent, "ok": self.ok, "error": self.error[:200],
                "ops": len(self.ops), "replace": len(self.plugin.replace) if self.plugin else None, "qa_ok": self.qa_ok,
                "rejected": self.rejected, "deltas": self.deltas, "evaluation": self.evaluation, "win": self.win,
                "seconds": round(self.seconds, 2)}


def run_version(slot: Slot, code: str, evidence: dict[str, Any], settings: ScriptSettings | None = None, *,
                version: str = "new", parent: str | None = None) -> VersionRun:
    """Run one version in the sandbox on ``evidence``; ops are validated (op names of the slot, parameters of the
    edit tools), plugin results by :class:`PluginResult`.  Never raises."""
    settings = settings or load_script_settings()
    run = VersionRun(version=version, parent=parent)
    if version == V0 or code.strip() == V0_CODE.strip():
        run.plugin = PluginResult() if slot.output == PLUGIN else None
        run.behaviour = library.behaviour_hash(run.output())
        return run
    check = check_code(code, max_chars=max(settings.scripts_max_code_chars, len(code)), run_args=1)
    if not check.ok:
        run.ok, run.error, run.error_kind = False, check.message(), "static"
        return run
    limits = SandboxLimits(timeout_s=settings.scripts_tournament_timeout_s, memory_mb=settings.scripts_memory_mb,
                           max_output_bytes=settings.scripts_max_output_kb * 1024,
                           max_input_bytes=settings.scripts_max_input_mb * 1024 * 1024)
    outcome = run_sandboxed(check.normalized + _WRAPPER, evidence, {}, limits=limits)
    run.seconds = outcome.seconds
    if not outcome.ok:
        run.ok, run.error, run.error_kind = False, outcome.error, outcome.error_kind or "error"
        return run
    if slot.output == PLUGIN:
        run.plugin, run.warnings = PluginResult.from_json(outcome.result if outcome.result is not None else outcome.edits,
                                                          slot.name)
    else:
        edits, warnings = validate_edits(outcome.edits, slot.kind, max_edits=settings.scripts_max_edits,
                                         default_reason=f"slot script {slot.name} {version}")
        kept = []
        for edit in edits:
            if slot.allows(edit["op"]):
                kept.append(edit)
            else:
                warnings.append(f"op {edit['op']} is not an op of slot {slot.name}")
        run.ops, run.warnings = kept, warnings[:20]
    run.behaviour = library.behaviour_hash(run.output())
    return run


# ------------------------------------------------------------------------------------------------ the scorer
def _quality() -> Any:
    from samcloud.assistant import review_learning

    return review_learning._quality()


def score_deltas(before: Any, after: Any) -> dict[str, float | None]:
    """``{"total", "realism", "hygiene"}`` points (0..100) after - before over the checks judged in both cards."""
    from samcloud.assistant.score_guard import paired_scores

    out: dict[str, float | None] = {}
    for name, group in (("total", None), ("realism", "realism"), ("hygiene", "hygiene")):
        pair = paired_scores(before, after, group) if before is not None and after is not None else None
        out[name] = None if pair is None else round(pair[1] - pair[0], 4)
    return out


def better_than(before: Any, after: Any, min_gain: float) -> bool:
    """The guard of the tournament: no drop of the total, realism or hygiene, and a total gain of >= ``min_gain``."""
    from samcloud.assistant.score_guard import gate_ok, net_gain, paired_summary, regressions

    if before is None or after is None or not gate_ok(before, after):
        return False
    losses = regressions(before, after)
    if paired_summary(before, after)["dropped"] or (losses and not net_gain(before, after, losses)):
        return False
    delta = score_deltas(before, after).get("total")
    return delta is not None and delta >= float(min_gain) - EPS


@dataclass
class ScoreOutcome:
    card: Any
    qa_ok: bool
    applied: list[dict[str, Any]]
    rejected: int
    proposal: Any = None


class OpsScorer:
    """Applies ops to a COPY of the model (``domain.new_proposal``), runs the QA gate and the scorecard."""

    def __init__(self, project: Path, scope: str, kind: str, domain: Any, base: Any, *, quality: Any = None,
                 log: Callable[[str], None] | None = None) -> None:
        self.project, self.scope, self.kind = Path(project), str(scope), str(kind)
        self.domain, self.base = domain, base
        self.quality = quality if quality is not None else _quality()
        self.log = log or (lambda _text: None)
        self._cloud: Any = None
        self._cloud_loaded = False
        self._v0: Any = None
        self.calls = 0

    def cloud(self) -> Any:
        if not self._cloud_loaded:
            self._cloud_loaded = True
            try:
                loader = self.domain.cloud_loader(self.base)
                self._cloud = loader() if loader is not None else None
            except Exception as error:  # noqa: BLE001 - ops that need points then fail on their own
                LOGGER.info("tournament: no cloud (%s)", type(error).__name__)
        return self._cloud

    def card(self, plan: Any) -> Any:
        if self.quality is None:
            return None
        self.calls += 1
        try:
            return self.quality.compute_scorecard(self.project, self.scope, kind=self.kind, plan=plan)
        except Exception as error:  # noqa: BLE001
            LOGGER.info("tournament: scorecard failed (%s)", type(error).__name__)
            return None

    def baseline(self) -> Any:
        if self._v0 is None:
            self._v0 = self.card(self.base)
        return self._v0

    def proposal(self, ops: list[dict[str, Any]]) -> tuple[Any, list[dict[str, Any]], int]:
        proposal = self.domain.new_proposal(self.base)
        applied, rejected = [], 0
        for op in ops:
            try:
                proposal.apply({"op": op["op"], "target": op.get("target"), "params": dict(op.get("params") or {})},
                               cloud=self.cloud())
                applied.append(op)
            except Exception as error:  # noqa: BLE001 - EditError and friends: the op is refused
                rejected += 1
                LOGGER.debug("tournament: op %s refused (%s)", op.get("op"), error)
        return proposal, applied, rejected

    def score(self, ops: list[dict[str, Any]]) -> ScoreOutcome:
        if not ops:
            return ScoreOutcome(self.baseline(), True, [], 0)
        proposal, applied, rejected = self.proposal(ops)
        if not applied:
            return ScoreOutcome(self.baseline(), True, [], rejected, proposal)
        qa_ok = True
        plan, qa_missed = proposal.plan, False
        try:
            from samcloud.assistant.agent import _domain_qa
            from samcloud.bim.plan_model import as_built_plan

            if self.kind == "indoor" and as_built_plan(plan):  # judged as it is stored (samcloud.assistant.history)
                from samcloud.bim.as_built import as_built, not_built

                plan = as_built(plan)[0]
                qa_missed = bool(not_built(self.base, proposal.plan, plan, {change.element_id for change in proposal.changes}))

            with tempfile.TemporaryDirectory(prefix="samcloud_tournament_qa_", ignore_cleanup_errors=True) as work:
                qa = _domain_qa(self.domain, proposal, self.base, Path(work))
            qa_ok = bool(getattr(qa, "ok", False))
            if qa_ok:
                from samcloud.assistant.export_consistency import mismatch_keys, model_consistency, outdoor_model_consistency

                consistency = model_consistency if self.kind == "indoor" else outdoor_model_consistency
                qa_ok = not qa_missed and not (mismatch_keys(consistency(plan)) - mismatch_keys(consistency(self.base)))
        except Exception as error:  # noqa: BLE001 - a QA that cannot run refuses the result
            LOGGER.info("tournament: QA failed (%s)", type(error).__name__)
            qa_ok = False
        card = self.card(plan) if qa_ok else None
        return ScoreOutcome(card, qa_ok, applied, rejected, proposal)


# ------------------------------------------------------------------------------------------- slot tournament
@dataclass
class SlotOutcome:
    slot: str
    runs: list[VersionRun]
    winner: str
    ops: list[dict[str, Any]]
    v0_card: Any
    card: Any
    merged: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {"slot": self.slot, "winner": self.winner, "merged": self.merged, "ops": len(self.ops),
                "deltas": score_deltas(self.v0_card, self.card), "runs": [run.summary() for run in self.runs]}


def _targets(ops: list[dict[str, Any]]) -> set[str]:
    return {str(op["target"]) for op in ops if op.get("target") not in (None, "")}


def _tie_key(run: VersionRun, stats: dict[str, dict[str, Any]]) -> tuple:
    entry = stats.get(run.version) or {}
    return (-round(run.delta_total, 4), len(run.ops), -int(entry.get("wins") or 0), library.version_number(run.version))


def run_slot_tournament(slot: Slot, evidence: dict[str, Any], scorer: Any, *, base_ops: list[dict[str, Any]] | None = None,
                        versions: list[tuple[str, str | None, str]] | None = None, settings: ScriptSettings | None = None,
                        log: Callable[[str], None] | None = None) -> SlotOutcome:
    """Run v0 and every active version (``versions`` = ``[(id, parent, code)]`` overrides the library) on the
    evidence, score each on top of ``base_ops`` and pick the best (see the module doc).  ``scorer.score(ops)``
    returns a :class:`ScoreOutcome`."""
    settings = settings or load_script_settings()
    log = log or (lambda _text: None)
    base_ops = list(base_ops or [])
    if versions is None:
        versions = [(V0, None, V0_CODE)]
        for meta in library.active_versions(slot.name):
            _meta, code = library.load_version(slot.name, str(meta["id"]))
            if code:
                versions.append((str(meta["id"]), meta.get("parent"), code))
    v0_outcome = scorer.score(base_ops)
    v0_card = v0_outcome.card
    runs: list[VersionRun] = []
    for version, parent, code in versions:
        run = run_version(slot, code, evidence, settings, version=version, parent=parent)
        if run.ok and run.ops:
            outcome = scorer.score(base_ops + run.ops)
            run.qa_ok, run.rejected, run.card = outcome.qa_ok, outcome.rejected, outcome.card
            if outcome.rejected:  # ops the edit layer refused are dropped; the rest is what was scored (and stored)
                applied = [op for op in outcome.applied if op not in base_ops]
                run.warnings.append(f"{outcome.rejected} ops refused by the edit layer and dropped")
                run.ops = applied
            run.deltas = score_deltas(v0_card, outcome.card)
            run.better = bool(outcome.qa_ok and run.ops and better_than(v0_card, outcome.card,
                                                                        settings.scripts_tournament_min_gain))
        elif run.ok:
            run.qa_ok, run.card, run.deltas = True, v0_card, {"total": 0.0, "realism": 0.0, "hygiene": 0.0}
        run.evaluation = ops_evidence_score(evidence, run.ops) if run.ok else {}
        runs.append(run)
    stats = library.version_stats(slot.name)
    candidates = sorted((run for run in runs if run.better), key=lambda run: _tie_key(run, stats))
    chosen: list[dict[str, Any]] = []
    card, winner, merged = v0_card, V0, []
    if candidates:
        best = candidates[0]
        best.win, winner, chosen, card = True, best.version, list(best.ops), best.card
        for other in candidates[1: 1 + max(0, int(settings.scripts_tournament_max_merge))]:
            touched = _targets(chosen)
            extra = [op for op in other.ops if op.get("target") not in (None, "") and str(op["target"]) not in touched]
            if not extra:
                continue
            outcome = scorer.score(base_ops + chosen + extra)
            if outcome.qa_ok and not outcome.rejected and better_than(card, outcome.card, settings.scripts_tournament_min_gain):  # merges stay strict
                chosen.extend(extra)
                card = outcome.card
                other.win = True
                merged.append(other.version)
    else:
        next(run for run in runs if run.version == V0).win = True
    log(f"slot tournament {slot.name}: {len(runs)} versions, winner {winner}"
        + (f" (+ {', '.join(merged)})" if merged else "") + f", {len(chosen)} ops")
    return SlotOutcome(slot.name, runs, winner, chosen, v0_card, card, merged)


def ledger_rows(outcome: SlotOutcome, *, run_id: str, project_hash: str, kind: str, applied: bool) -> list[dict[str, Any]]:
    at = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    rows = []
    for run in outcome.runs:
        rows.append({"run": run_id, "at": at, "project": project_hash, "kind": kind, "slot": outcome.slot,
                     "version": run.version, "parent": run.parent, "ok": run.ok, "error_kind": run.error_kind,
                     "ops": len(run.ops) if run.plugin is None else len(run.plugin.replace), "qa_ok": run.qa_ok,
                     "rejected": run.rejected, "delta_total": run.deltas.get("total"),
                     "delta_realism": run.deltas.get("realism"), "delta_hygiene": run.deltas.get("hygiene"),
                     "evaluation": run.evaluation or None, "win": bool(run.win), "applied": bool(applied and run.win),
                     "seconds": round(run.seconds, 3)})
    return rows


# ------------------------------------------------------------------------------------------ the review step
@dataclass
class TournamentResult:
    run_id: str
    kind: str
    scope: str
    project_hash: str
    slots: list[SlotOutcome] = field(default_factory=list)
    evidence: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    v0_card: Any = None
    card: Any = None
    ops: list[dict[str, Any]] = field(default_factory=list)
    edit_id: str | None = None
    applied_changes: int = 0
    retired: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    promoted: dict[str, list[str]] = field(default_factory=dict)
    seconds: float = 0.0
    error: str = ""
    new_versions: list[dict[str, Any]] = field(default_factory=list)

    def headlines(self) -> dict[str, Any]:
        def head(card: Any) -> dict[str, Any]:
            if card is None:
                return {}
            return {key: (None if getattr(card, key, None) is None else round(float(getattr(card, key)), 2))
                    for key in ("score", "realism", "hygiene")}

        return {"v0": head(self.v0_card), "scripts": head(self.card)}

    def summary(self) -> dict[str, Any]:
        return {"run": self.run_id, "kind": self.kind, "scope": self.scope, "project": self.project_hash,
                "slots": [outcome.summary() for outcome in self.slots],
                "no_focus": sorted(name for name, evidence in self.evidence.items() if evidence is None),
                "headlines": self.headlines(), "deltas": score_deltas(self.v0_card, self.card), "ops": len(self.ops),
                "edit_id": self.edit_id, "retired": self.retired, "promoted": self.promoted,
                "new_versions": self.new_versions, "seconds": round(self.seconds, 1), "error": self.error}


def holdout_names(settings: ScriptSettings) -> list[str]:
    return [str(name) for name in settings.scripts_holdout_projects or [] if str(name).strip()]


def run_tournament(project: Path, scope: str, kind: str, domain: Any, base: Any, *, settings: ScriptSettings | None = None,
                   log: Callable[[str], None] | None = None, apply: bool = True, scorer: Any = None,
                   holdout: bool | None = None) -> TournamentResult:
    """The whole tournament of one review (see the module doc).  ``apply`` = store the winning ops through the edit
    history; ``holdout`` marks the cached evidence as hold-out evidence (default: the project name is a configured
    hold-out).  Never raises."""
    settings = settings or load_script_settings()
    log = log or (lambda _text: None)
    started = time.monotonic()
    project = Path(project)
    try:
        from samcloud.assistant.knowledge.paths import project_hash

        phash = project_hash(project)
    except Exception:  # noqa: BLE001
        phash = "unknown"
    result = TournamentResult(run_id=time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6], kind=kind, scope=str(scope),
                              project_hash=phash)
    try:
        scorer = scorer or OpsScorer(project, scope, kind, domain, base, log=log)
        result.v0_card = scorer.baseline()
        from samcloud.assistant.scripts.slot_evidence import build_slot_evidence

        result.evidence = build_slot_evidence(project, scope, kind, domain, base, card=result.v0_card,
                                              max_kb=settings.scripts_evidence_max_kb,
                                              cloud_loader=getattr(scorer, "cloud", None) and (lambda: scorer.cloud()))
        is_holdout = project.name in holdout_names(settings) if holdout is None else bool(holdout)
        for name, evidence in result.evidence.items():
            library.save_evidence(name, phash, evidence, holdout=is_holdout)
        cumulative: list[dict[str, Any]] = []
        card = result.v0_card
        for slot in slots_for(kind, OPS):
            evidence = result.evidence.get(slot.name)
            if evidence is None:
                continue
            outcome = run_slot_tournament(slot, evidence, scorer, base_ops=cumulative, settings=settings, log=log)
            result.slots.append(outcome)
            if outcome.ops:
                cumulative = cumulative + outcome.ops
                card = outcome.card
        result.ops, result.card = cumulative, card
        if apply and cumulative:
            result.edit_id, result.applied_changes = _store(project, scope, domain, base, cumulative, log)
        for outcome in result.slots:
            library.append_ledger(outcome.slot, ledger_rows(outcome, run_id=result.run_id, project_hash=phash, kind=kind,
                                                            applied=bool(result.edit_id) or not apply))
            result.retired[outcome.slot] = library.retire(outcome.slot, settings=settings)
            result.promoted[outcome.slot] = promote_pending(outcome.slot, settings)
    except Exception as error:  # noqa: BLE001 - the review runs on without the tournament
        LOGGER.warning("scripts tournament failed (%s: %s)", type(error).__name__, error)
        result.error = f"{type(error).__name__}: {error}"
    result.seconds = time.monotonic() - started
    deltas = score_deltas(result.v0_card, result.card)
    log(f"scripts tournament: {len(result.slots)} slots with focus, {len(result.ops)} ops applied"
        + (f" (edit {result.edit_id})" if result.edit_id else "")
        + (f", total {deltas['total']:+.2f}" if deltas.get("total") is not None else "") + f", {result.seconds:.0f} s"
        + (f", error {result.error}" if result.error else ""))
    write_report(project, result)
    return result


def _store(project: Path, scope: str, domain: Any, base: Any, ops: list[dict[str, Any]], log: Callable[[str], None]) -> tuple[str | None, int]:
    """Store the winning ops as one undoable history edit (QA passed in the tournament already)."""
    from samcloud.assistant.history import History

    try:
        proposal = domain.new_proposal(base)
        cloud = None
        try:
            loader = domain.cloud_loader(base)
            cloud = loader() if loader is not None else None
        except Exception:  # noqa: BLE001
            cloud = None
        for op in ops:
            proposal.apply({"op": op["op"], "target": op.get("target"), "params": dict(op.get("params") or {})}, cloud=cloud)
        accepted = History.load(project, scope, domain.history_backend()).accept_with_report(
            proposal, prompt="scripts tournament: " + ", ".join(sorted({str(op["op"]) for op in ops}))[:1900],
            provider="scripts", model="tournament", source=SOURCE)
        return str(accepted.edit_id), len(proposal.summary())
    except Exception as error:  # noqa: BLE001
        log(f"scripts tournament: the winning ops were not stored ({type(error).__name__}: {error})")
        return None, 0


def report_path(project: Path, scope: str) -> Path:
    return Path(project) / "reports" / "ai_tournament" / f"{scope}.jsonl"


def write_report(project: Path, result: TournamentResult) -> None:
    try:
        path = report_path(project, result.scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result.summary(), ensure_ascii=False, default=str) + "\n")
    except OSError as error:
        LOGGER.info("tournament report not written (%s)", error)


def last_report(project: Path, scope: str) -> dict[str, Any] | None:
    try:
        lines = report_path(project, scope).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------------------------- hold-out gate
def _holdout_index_path() -> Path:
    from samcloud.assistant.scripts.store import scripts_dir

    return scripts_dir() / "holdouts.json"


def read_holdout_index() -> dict[str, Any]:
    try:
        data = json.loads(_holdout_index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_holdout_index(index: dict[str, Any]) -> None:
    from samcloud.assistant.scripts import store

    store._write_text(_holdout_index_path(), json.dumps(index, ensure_ascii=False, indent=2) + "\n")


def project_kind_of(project: Path) -> str | None:
    """``indoor`` (a ``products/dxf/level_*`` folder) or ``outdoor`` (``products/environment``), else None."""
    project = Path(project)
    if any((project / "products" / "dxf").glob("level_*")):
        return "indoor"
    if (project / "products" / "environment").is_dir():
        return "outdoor"
    return None


def evidence_key(project: Path, scope: str) -> str:
    from samcloud.assistant.knowledge.paths import project_hash

    return project_hash(Path(project) / str(scope))


def _domain_for(project: Path, scope: str, kind: str) -> Any:
    from samcloud.assistant.review import _domain

    return _domain(project, scope, kind)


def refresh_holdouts(projects: list[Path], *, settings: ScriptSettings | None = None, score: bool = True,
                     log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Build (read-only) and cache the evidence of every ops slot on the hold-out projects; updates the index
    ``<scripts>/holdouts.json`` (``{name: {"kind", "keys", "at"}}``).  ``score`` adds the scorecard hotspots
    (slower).  Never writes into the projects.  Returns the index entries refreshed."""
    settings = settings or load_script_settings()
    log = log or (lambda _text: None)
    index = read_holdout_index()
    done: dict[str, Any] = {}
    for project in projects:
        project = Path(project)
        kind = project_kind_of(project)
        if kind is None:
            log(f"hold-out {project.name}: unknown project kind, skipped")
            continue
        scopes = (sorted(path.name for path in (project / "products" / "dxf").glob("level_*") if path.is_dir())
                  if kind == "indoor" else ["site"])
        keys = []
        for scope in scopes:
            try:
                domain = _domain_for(project, scope, kind)
                available, _why = domain.availability()
                if not available:
                    log(f"hold-out {project.name}/{scope}: no model, skipped")
                    continue
                base = domain.load_base()
                quality = _quality() if score else None
                card = None
                if quality is not None:
                    try:
                        card = quality.compute_scorecard(project, scope, kind=kind, plan=base)
                    except Exception:  # noqa: BLE001
                        card = None
                from samcloud.assistant.scripts.slot_evidence import build_slot_evidence

                evidence = build_slot_evidence(project, scope, kind, domain, base, card=card,
                                               max_kb=settings.scripts_evidence_max_kb)
                key = evidence_key(project, scope)
                for name, item in evidence.items():
                    library.save_evidence(name, key, item, holdout=True)
                keys.append(key)
                log(f"hold-out {project.name}/{scope}: evidence of {sum(1 for v in evidence.values() if v)} / "
                    f"{len(evidence)} slots cached")
            except Exception as error:  # noqa: BLE001 - one hold-out failing never stops the others
                log(f"hold-out {project.name}/{scope}: evidence failed ({type(error).__name__}: {error})")
        if keys:
            index[project.name] = {"kind": kind, "keys": keys, "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())}
            done[project.name] = index[project.name]
    _write_holdout_index(index)
    return done


def holdout_gate(slot: Slot, code: str, parent: str | None, *, settings: ScriptSettings | None = None,
                 parent_code: str | None = None) -> dict[str, Any]:
    """Scripts-only check of a new version on the cached hold-out evidence (fast path, no project needed).

    For every configured hold-out of the slot's kind in the index: run the parent (lineage; v0 = no-op) and the new
    version on the cached evidence and compare the slot's evaluator; a crash, a lower score or more invalid ops than
    the parent is a regression.  ``ok``: True = no regression on every hold-out (one without focus elements counts as
    passed), False = blocked, None = a hold-out has no cached evidence yet (the version waits as ``pending``)."""
    settings = settings or load_script_settings()
    index = read_holdout_index()
    checked: list[dict[str, Any]] = []
    missing: list[str] = []
    if parent_code is None:
        _meta, parent_code = library.load_version(slot.name, parent or V0)
    parent_code = parent_code or V0_CODE
    for name in holdout_names(settings):
        entry = index.get(name)
        if entry is None:
            missing.append(name)
            continue
        if entry.get("kind") != slot.kind:
            continue
        for key in entry.get("keys") or []:
            record = library.load_evidence(slot.name, str(key))
            if record is None:
                missing.append(name)
                continue
            evidence = record.get("evidence")
            if evidence is None:
                checked.append({"holdout": name, "applicable": False})
                continue
            new = run_version(slot, code, evidence, settings, version="new")
            old = run_version(slot, parent_code, evidence, settings, version=parent or V0)
            new_eval = _evaluate(slot, evidence, new)
            old_eval = _evaluate(slot, evidence, old)
            regression = ""
            if not new.ok and old.ok:
                regression = f"crashed: {new.error[:120]}"
            elif new.ok and old.ok:
                if new_eval.get("score", 0.0) < old_eval.get("score", 0.0) - EPS:
                    regression = f"score {new_eval.get('score')} < parent {old_eval.get('score')}"
                elif new_eval.get("invalid", 0.0) > old_eval.get("invalid", 0.0) + EPS:
                    regression = f"{new_eval.get('invalid'):.0f} invalid ops (parent {old_eval.get('invalid'):.0f})"
            checked.append({"holdout": name, "applicable": True, "new": new_eval, "parent": old_eval,
                            "regression": regression})
    regressions = [item for item in checked if item.get("regression")]
    if regressions:
        return {"ok": False, "checked": checked, "missing": missing,
                "reason": "; ".join(f"{item['holdout']}: {item['regression']}" for item in regressions)[:400]}
    if missing:
        return {"ok": None, "checked": checked, "missing": sorted(set(missing)),
                "reason": "no cached hold-out evidence yet for " + ", ".join(sorted(set(missing)))}
    return {"ok": True, "checked": checked, "missing": [], "reason": "no regression on the hold-outs"}


def _evaluate(slot: Slot, evidence: dict[str, Any], run: VersionRun) -> dict[str, float]:
    if not run.ok:
        return {"score": float("-inf"), "invalid": 0.0}
    if slot.output == PLUGIN:
        return plugin_evidence_score(evidence, run.plugin or PluginResult(), slot.name)
    return ops_evidence_score(evidence, run.ops)


def promote_pending(slot_name: str, settings: ScriptSettings | None = None) -> list[str]:
    """Activate pending versions whose hold-out gate passes (re-checked now) while the slot has a free active place;
    a version blocked by the gate becomes ``rejected``.  Returns the activated ids."""
    settings = settings or load_script_settings()
    slot = SLOTS[slot_name]
    promoted = []
    for meta in library.pending_versions(slot_name):
        if len(library.active_versions(slot_name)) >= max(1, int(settings.scripts_slot_max_active)):
            break
        _meta, code = library.load_version(slot_name, str(meta["id"]))
        if not code:
            continue
        gate = holdout_gate(slot, code, meta.get("parent"), settings=settings)
        if gate["ok"] is True:
            library.update_version(slot_name, str(meta["id"]), status=library.ACTIVE, gate=gate, activated=library.store.now_iso())
            promoted.append(str(meta["id"]))
        elif gate["ok"] is False:
            library.update_version(slot_name, str(meta["id"]), status=library.REJECTED, gate=gate)
        else:
            library.update_version(slot_name, str(meta["id"]), gate=gate)
    return promoted


# ------------------------------------------------------------------------------------------- new versions
def propose_version(slot_name: str, code: str, rationale: str, *, evidence: dict[str, Any] | None,
                    parent: str | None = None, known_behaviour: dict[str, str] | None = None, scorer: Any = None,
                    settings: ScriptSettings | None = None, source: str = "ai") -> dict[str, Any]:
    """Store an improved version of a slot (see the module doc).  ``known_behaviour`` = ``{version: behaviour hash}``
    of v0 and the active versions on ``evidence`` (from this run's tournament).  Returns ``{"ok", "version",
    "parent", "status", "reason", "gate", "deltas"}``; never raises."""
    settings = settings or load_script_settings()
    slot = SLOTS.get(str(slot_name or ""))
    if slot is None:
        return {"ok": False, "reason": f"unknown slot {slot_name!r}; slots: {', '.join(SLOTS)}"}
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "reason": "send the full Python source defining run(evidence)"}
    check = check_code(code, max_chars=settings.scripts_max_code_chars, run_args=1)
    if not check.ok:
        return {"ok": False, "reason": check.message()}
    parent = parent or library.best_version(slot.name)
    code_hash = library.ast_hash(code)
    twin = library.find_duplicate(slot.name, code_hash)
    if twin is not None:
        return {"ok": False, "reason": f"duplicate: the same code (up to names / comments) is already version {twin['id']} "
                                       f"({twin.get('status')})", "duplicate_of": twin["id"]}
    behaviour: dict[str, str] = {}
    deltas: dict[str, Any] = {}
    if evidence is not None:
        run = run_version(slot, code, evidence, settings, version="new", parent=parent)
        if not run.ok:
            return {"ok": False, "reason": f"the version failed on this project's evidence: {run.error[:500]}",
                    "error_kind": run.error_kind}
        known = dict(known_behaviour or {})
        known.setdefault(V0, run_version(slot, V0_CODE, evidence, settings, version=V0).behaviour)
        for version, digest in known.items():
            if digest == run.behaviour:
                return {"ok": False, "reason": f"duplicate behaviour: on this project's evidence it returns exactly what "
                                               f"{version} returns" + (" (nothing)" if version == V0 else ""),
                        "duplicate_of": version}
        evidence_digest = library.behaviour_hash(evidence)[:16]
        behaviour[evidence_digest] = run.behaviour
        if scorer is not None and run.ops:
            outcome = scorer.score(run.ops)
            deltas = {"qa_ok": outcome.qa_ok, "rejected": outcome.rejected,
                      **score_deltas(scorer.baseline(), outcome.card)}
    meta = library.add_version(slot.name, code, parent=parent, rationale=rationale, source=source, status=library.PENDING,
                               behaviour=behaviour, extra={"first_deltas": deltas} if deltas else None)
    gate = holdout_gate(slot, code, parent, settings=settings)
    status, reason = library.PENDING, gate["reason"]
    if gate["ok"] is True:
        if len(library.active_versions(slot.name)) < max(1, int(settings.scripts_slot_max_active)):
            status = library.ACTIVE
        else:
            reason = "passed the hold-outs; waits for a free active place (the worst proven version retires first)"
    elif gate["ok"] is False:
        status = library.REJECTED
    library.update_version(slot.name, str(meta["id"]), status=status, gate=gate)
    return {"ok": True, "version": meta["id"], "parent": parent, "status": status, "reason": reason, "gate": gate,
            "deltas": deltas}


# ---------------------------------------------------------------------------------------------- the AI side
def prompt_block(result: TournamentResult | None, *, max_chars: int = PROMPT_TOTAL_CHARS) -> str:
    """The tournament result for the review's system prompt: per slot with focus the winner, the measures, the code
    of the best version and how to send an improved one."""
    if result is None or not result.slots:
        return ""
    lines = ["EXPERT SCRIPTS (tournament of this run, applied before the batches):"]
    deltas = score_deltas(result.v0_card, result.card)
    if deltas.get("total") is not None:
        lines.append(f"Scripts changed the score by {deltas['total']:+.2f} (realism {deltas.get('realism') or 0:+.2f}, "
                     f"hygiene {deltas.get('hygiene') or 0:+.2f}).")
    used = sum(len(line) for line in lines)
    for outcome in result.slots:
        slot = SLOTS[outcome.slot]
        stats = library.version_stats(slot.name)
        best = library.best_version(slot.name, stats)
        _meta, code = library.load_version(slot.name, best)
        winner_run = next((run for run in outcome.runs if run.version == outcome.winner), None)
        measures = ", ".join(f"{key} {value:+.2f}" for key, value in (winner_run.deltas if winner_run else {}).items()
                             if isinstance(value, (int, float)))
        focus = len((result.evidence.get(slot.name) or {}).get("focus") or [])
        entry = stats.get(best) or {}
        text = (f"- slot {slot.name} ({slot.title}, {focus} focus elements): {slot.task} Winner now: {outcome.winner}"
                + (f" ({measures})" if measures else "") + f"; best version overall: {best} ({entry.get('wins', 0)} wins in "
                f"{entry.get('runs', 0)} runs). Allowed ops: {', '.join(slot.ops)}.")
        shown = code if best != V0 else (TEMPLATE_PLUGIN if slot.output == PLUGIN else TEMPLATE_OPS)
        shown = (shown or "")[:PROMPT_CODE_CHARS]
        text += f"\n  code of {best if best != V0 else 'a template (v0 = the built-in pipeline does nothing)'}:\n" + \
            "\n".join("    " + line for line in shown.splitlines())
        if used + len(text) > max_chars:
            lines.append(f"- slot {slot.name}: winner {outcome.winner} (code left out: prompt size)")
            continue
        used += len(text)
        lines.append(text)
    lines.append(f"If you see how one of these scripts would do better on THIS kind of case, call {IMPROVE_TOOL} with the "
                 "slot, the complete improved code (def run(evidence) returning a list of op dicts {op, target, params, "
                 "reason}; evidence keys: focus [id, type, outline, z, points x/y/z/class/instance, lines, hotspots], "
                 "neighbours, clusters, measures, params) and a one-line rationale. It runs in the sandbox, duplicates "
                 "are rejected, it competes with the others from the next run on; write generic code (no ids or "
                 "coordinates of this project).")
    return "\n".join(lines)[: max_chars + 600]


IMPROVE_SPEC = {
    "name": IMPROVE_TOOL,
    "description": ("Add an improved version of an expert script of one task slot (see EXPERT SCRIPTS in the goal). The "
                    "code must define run(evidence) and return a list of op dicts {op, target, params, reason} with the "
                    "slot's ops. It is checked, run on this project's evidence, rejected as a duplicate when its code or "
                    "its output equals an existing version, then gated on the hold-out projects. It is NOT applied in "
                    "this review; it competes in the tournament of the next runs."),
    "parameters": {
        "type": "object",
        "properties": {
            "slot": {"type": "string", "description": "Slot name, e.g. kitchen_run, wall_behind_occluder, facade_windows."},
            "code": {"type": "string", "description": "Complete Python source defining run(evidence)."},
            "rationale": {"type": "string", "description": "One generic sentence: what the new version does better."},
        },
        "required": ["slot", "code", "rationale"],
        "additionalProperties": False,
    },
}


class ImproveTool:
    """The ``improve_slot_script`` tool of one review run (handler for ``review.py``'s extra tools)."""

    def __init__(self, result: TournamentResult, *, scorer: Any = None, settings: ScriptSettings | None = None) -> None:
        self.result = result
        self.scorer = scorer
        self.settings = settings or load_script_settings()
        self.added = 0

    def handle(self, arguments: dict[str, Any]) -> dict[str, Any]:
        slot_name = str(arguments.get("slot") or "")
        if self.added >= max(0, int(self.settings.scripts_tournament_max_new_per_run)):
            return {"ok": False, "reason": "limit of new slot versions for this review reached"}
        outcome = next((item for item in self.result.slots if item.slot == slot_name), None)
        known = {run.version: run.behaviour for run in outcome.runs if run.ok and run.behaviour} if outcome else {}
        answer = propose_version(slot_name, str(arguments.get("code") or ""), str(arguments.get("rationale") or ""),
                                 evidence=self.result.evidence.get(slot_name), known_behaviour=known, scorer=self.scorer,
                                 settings=self.settings)
        if answer.get("ok"):
            self.added += 1
            self.result.new_versions.append({key: answer.get(key) for key in ("version", "parent", "status", "reason")}
                                            | {"slot": slot_name})
            try:
                write_report_new_version(self.result, slot_name, answer)
            except Exception:  # noqa: BLE001
                pass
        return answer

    def extra_tool(self) -> Any:
        from samcloud.assistant.providers.base import ToolSpec
        from samcloud.assistant.review_learning import ExtraTool

        def handler(_ctx: Any, call: Any) -> Any:
            from samcloud.assistant.tools import ToolResult

            arguments = call.arguments if isinstance(call.arguments, dict) else {}
            answer = self.handle(arguments)
            text = json.dumps({key: value for key, value in answer.items() if key != "gate"} |
                              {"gate": (answer.get("gate") or {}).get("reason")}, ensure_ascii=False, default=str)[:4000]
            return ToolResult(text, [], not bool(answer.get("ok")), None if answer.get("ok") else "assistant.agent.tool_failed")

        return ExtraTool(ToolSpec(IMPROVE_SPEC["name"], IMPROVE_SPEC["description"], dict(IMPROVE_SPEC["parameters"])), handler)


def write_report_new_version(result: TournamentResult, slot_name: str, answer: dict[str, Any]) -> None:
    LOGGER.info("new slot version %s/%s: %s (%s)", slot_name, answer.get("version"), answer.get("status"), answer.get("reason"))


__all__ = ["IMPROVE_TOOL", "ImproveTool", "OpsScorer", "ScoreOutcome", "SlotOutcome", "TournamentResult", "VersionRun",
           "better_than", "holdout_gate", "ledger_rows", "project_kind_of", "promote_pending", "prompt_block",
           "propose_version", "read_holdout_index", "refresh_holdouts", "run_slot_tournament", "run_tournament",
           "run_version", "score_deltas"]


# ---------------------------------------------------------------------------------------------- review hook
def review_hook(project: Path, scope: str, kind: str, domain: Any, base: Any, *, log: Callable[[str], None],
                report: Any = None) -> tuple[TournamentResult, Any] | None:
    """The guarded tournament step of ``review.py`` (before the object batches): None when ``scripts_tournament`` (or
    ``scripts_enabled``) is off, else ``(result, scorer)``.  Never raises."""
    try:
        settings = load_script_settings()
        if not (settings.scripts_tournament and settings.scripts_enabled):
            return None
        scorer = OpsScorer(Path(project), scope, kind, domain, base, log=log)
        result = run_tournament(Path(project), scope, kind, domain, base, settings=settings, log=log, scorer=scorer)
        if report is not None and hasattr(report, "notes"):
            deltas = score_deltas(result.v0_card, result.card)
            report.notes.append(f"scripts tournament {result.run_id}: {len(result.slots)} slots, {len(result.ops)} ops"
                                + (f", total {deltas['total']:+.2f}" if deltas.get("total") is not None else "")
                                + (f", edit {result.edit_id}" if result.edit_id else ""))
        return result, scorer
    except Exception as error:  # noqa: BLE001 - the review runs without the tournament
        LOGGER.warning("scripts tournament hook failed (%s: %s)", type(error).__name__, error)
        return None


def attach_to_review(hooked: tuple[TournamentResult, Any] | None, learning: Any, extra_tools: list[Any]) -> list[Any]:
    """Add the tournament result to the review's goal block and the ``improve_slot_script`` tool to its extra tools
    (unchanged when the hook did not run).  Never raises."""
    if hooked is None:
        return extra_tools
    result, scorer = hooked
    try:
        block = prompt_block(result)
        if block and learning is not None:
            learning.goal = (str(getattr(learning, "goal", "") or "") + "\n\n" + block).strip()
        if result.slots:
            return [*list(extra_tools or []), ImproveTool(result, scorer=scorer).extra_tool()]
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("scripts tournament: not attached to the review (%s)", type(error).__name__)
    return extra_tools
