# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Quality score ("Pruefsumme") of an indoor storey or an outdoor site, the Definition of Done for the AI review and the
score history.

* :func:`compute_scorecard` measures a plan (indoor ``BuildingPlan``) or a site (outdoor ``Scene``) with fast, generic,
  read-only checks and returns a :class:`Scorecard` (0..100, weighted) with the two headline values ``realism`` (point
  cloud + photos) and ``hygiene`` (formal checks).  It never raises.
* :func:`goal_spec` is the English Definition of Done for the prompt: one line per check, the same rules the score uses.
* :func:`record_scorecards` keeps the before / after scores of a review in ``<project>/reports/ai_quality_<scope>.json``
  and one anonymous line per review in ``knowledge_dir()/quality_ledger.jsonl``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from samcloud.assistant.quality.common import budget_for, knowledge_dir, project_hash, run_checks
from samcloud.assistant.quality.goal import goal_spec
from samcloud.assistant.quality.ledger import ledger_path, read_runs, record_scorecards
from samcloud.assistant.quality.model import SCORECARD_VERSION, Check, Scorecard, headline_scores, weighted_score
from samcloud.assistant.quality.specs import HYGIENE, INDOOR_SPECS, OUTDOOR_SPECS, REALISM, group_of, specs_for

LOGGER = logging.getLogger(__name__)


def _kind(kind: str) -> str:
    return "outdoor" if str(kind or "").strip().lower() == "outdoor" else "indoor"


def compute_scorecard(project_dir: Path | str | None, scope: str, *, kind: str, plan: object | None = None,
                      budget_s: float | None = None, photos: bool | None = None) -> Scorecard:
    """Score one level (indoor, ``plan`` = ``BuildingPlan`` / its dict, default ``plan_model.json``) or the site
    (outdoor, ``plan`` = ``Scene``, default the current scene of the project).  Read-only, bounded by ``budget_s``
    (default: by the number of objects, without the loading time; checks it cuts off make the card ``incomplete``),
    never raises: a broken check scores 0 with details ``"error: ..."``; a missing model gives score 0 and one note.

    ``photos``: the photo realism checks use the in-memory realism state of the project (re-measured incrementally
    for this model) or a stored ``visual_mismatch.json`` of exactly this model; ``True`` also runs a full photo
    measurement when neither exists (tens of seconds), ``False`` never touches photos."""
    started = time.monotonic()
    kind = _kind(kind)
    project = None if project_dir is None else Path(project_dir)
    specs = specs_for(kind)
    ids = [item.id for item in specs]
    notes: list[str] = []
    try:
        if kind == "indoor":
            from samcloud.assistant.quality import indoor as module

            model, model_file = module.load_plan(project, scope, plan)
            ctx: Any = module.IndoorContext(plan=model, project=project, scope=str(scope), plan_file=model_file,
                                            photos=photos)
        else:
            from samcloud.assistant.quality import outdoor as module

            model, model_file = module.load_scene(project, scope, plan)
            ctx = module.OutdoorContext(scene=model, project=project, scope=str(scope), scene_file=model_file,
                                        photos=photos)
        if budget_s is None:
            checks = run_checks(ids, module.FUNCTIONS, ctx, budget_s=budget_for(model))
        else:
            checks = run_checks(ids, module.FUNCTIONS, ctx, budget_s=budget_s, started=started)
        notes.extend(ctx.notes)
        cut = [item.id for item in checks if item.metrics.get("unfinished")]
        if cut:
            notes.append(f"incomplete: {len(cut)} of {len(checks)} checks not evaluated (time): {', '.join(cut)}")
    except Exception as error:  # noqa: BLE001 - never raise: an unreadable model is a zero score with a reason
        LOGGER.debug("scorecard failed", exc_info=True)
        from samcloud.assistant.quality.common import result

        reason = f"error: model not readable ({type(error).__name__}: {str(error)[:160]})"
        checks = [result(item.id, 0.0, False, reason) for item in specs]
        notes.append(reason)
    heads = headline_scores(checks)
    return Scorecard(kind=kind, scope=str(scope), score=weighted_score(checks), checks=checks,
                     seconds=time.monotonic() - started, version=SCORECARD_VERSION, notes=_unique(notes),
                     realism=heads["realism"], hygiene=heads["hygiene"])


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


__all__ = ["Check", "HYGIENE", "INDOOR_SPECS", "OUTDOOR_SPECS", "REALISM", "SCORECARD_VERSION", "Scorecard",
           "compute_scorecard", "goal_spec", "group_of", "headline_scores", "knowledge_dir", "ledger_path", "project_hash",
           "read_runs", "record_scorecards", "specs_for"]
