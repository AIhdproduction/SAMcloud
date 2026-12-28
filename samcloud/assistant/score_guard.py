# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Score guard of the automatic AI review: the review works against the quality score and may not lower it.

:class:`ScoreGuard` is driven by :class:`samcloud.assistant.review_learning.ReviewLearning` (setting ``score_guard``,
default on) and works the same way for every provider (Ollama, Claude subscription, Claude / OpenAI / OpenRouter with a
key) and for indoor plans and outdoor sites:

1. **After every turn that stored an edit** the quality scorecard of the current model is computed again (the whole
   scorecard: 0.2-4 s indoors, 3-8 s outdoors) and compared check by check with the state before that turn.
2. **A check that got worse** (by more than :data:`MIN_DROP`) is handled at once. Small soft losses can stay
   with a measured net gain on unchanged evidence (:func:`net_gain`). Otherwise:

   a. when the elements the check now blames were changed by this turn, the ops of the turn that touched them are taken
      back (the turn's history edit is undone and its other ops are stored again; when they no longer apply on their
      own, the whole turn stays undone);
   b. otherwise the regression becomes a mandatory task: every following batch prompt and the final turn start with
      "check X fell from a to b in turn n because ... fix this first".
3. **At the end** (after the final turn, also after a stopped review) every regression that is still open is taken back
   by undoing the turn that caused it, and the score may not end below the start: while it does, the turn with the
   largest loss is undone.  The gate (P1c, 2026-12-02) holds for both headline values of the scorecard separately:
   neither ``realism`` (point cloud + photos) nor ``hygiene`` (formal checks) may end below its start, so a review can
   never buy a cleaner drawing with a less realistic model (or the other way round), and the total stays guarded too.

4. **Check loop** (P1e visual flow, :meth:`ScoreGuard.attach_realism`): after every turn that stored an edit the
   photo realism of the elements the turn touched is measured again (incremental: only the photos that see them,
   :class:`samcloud.assistant.review_visual.RealismCheck`).  An element whose realism (0..1) fell by more than
   ``drop`` (setting ``review_realism_drop``) loses the ops of the turn that touched it, exactly like a check
   regression (the other ops stay when they still apply and lower nothing).  It extends the check rules above, it does
   not replace them; it also runs when no quality score is available.

5. **Acceptance by the photos** (:meth:`ScoreGuard._accept_by_photos`): an edit op that rests on photos
   (``evidence`` ``photo`` / ``mixed`` measured by a photo TOOL, ``evidence_source: tool``, with at least
   ``photo_min_views`` consistent views; a label the model only declared never counts, see
   :mod:`samcloud.assistant.edit_evidence`) is accepted when the image-based check of its element got better (the
   element's photo realism = photo depth / silhouette / edges / seen-empty of the photos that see it, the
   ``rerender_check`` measure; without the realism state the scorecard's photo checks) and the cloud is thin there
   (:func:`samcloud.assistant.cloud_quality.element_quality`; without a quality map: indoor = setting
   ``review_photo_unknown_cloud``, default thin; outdoor = thin only with >= ``photo_min_views`` tool-measured views).  A point-based check that
   then disagrees cannot take it back (neither during the review nor in the end rules).  The hard geometry limits
   stay a veto (:data:`HARD_CHECKS`: overlaps furniture-wall / furniture-furniture, walls closed, rooms enclosed, no
   duplicate wall, openings in walls, windows in exterior walls, plausible heights; plus the window coverage of the
   model may not drop and photo furniture of a standing kind must stand on the floor).  An edit whose photo check got
   worse is taken back as before (check loop).
6. **New elements** (an add of this turn): a point-based mean check (furniture fit, face fit ...) that loses at most
   ``added_soft_drop`` only because a new element is not yet perfect does not take the add back; hard checks and photo
   checks still do.  Only the ops of the blamed elements are taken back, the other adds of the turn stay.
7. **Corrections** (live runs 2026-12-06, docs/ai_review.md):

   a. attribution per regression: the regressions whose blamed elements this turn changed take back those ops at once,
      the others become the mandatory task (before these corrections one regression that blamed another element made EVERY regression
      of the turn an open task, and at the end the whole turn was undone);
   b. the end rule for an open regression keeps the photo-accepted ops of the turn (only the rest is undone) unless the
      check is a hard limit;
   c. the end gate undoes turns that lowered the failing value; when none did (the deficit comes from how the turns
      interact) it tries undoing the remaining turns one by one (at most ``review_gate_trials`` scorecards) and keeps an
      undo only when it raises the value, else the turn is applied again.  Only when no trial helps it falls back to the
      old order (worst recorded change first), so the score still never ends below the start;
   d. photo ledger (:attr:`ScoreGuard.photo_rows`): every op with ``evidence`` photo / mixed gets a row with its result
      ``accepted`` | ``vetoed`` (with the name of the check) | ``not_checked`` (with the reason), in the report as
      ``photo_accepted`` / ``photo_vetoed`` / ``photo_not_checked`` (all rows: ``photo_review``).

      Every end take-back first tries the turn's elements one group at a time on the model without the turn: a group
      that costs no check and no guarded value stays, only the bad ones are undone, each with its reason in the log;
   e. rescue: the regressions blame more elements than the real cause, so after a take-back the taken-back ops are
      tried again one element at a time on top of the kept state (at most ``review_rescue_trials`` scorecards per
      turn); a group stays when it adds no regression, the log says how many ops were rescued;

8. **Gate repair** (:mod:`samcloud.assistant.gate_repair`): before the end rules run, :meth:`ScoreGuard.gate_findings`
   lists what they would take back (check, before / after, turns, edits, elements, planned take-back) and the review
   asks the model in a repair turn (``G1 fix`` / ``G1 undo`` / ``G1 keep: <reason>``).  A keep answer protects a turn
   only when :meth:`ScoreGuard.keep_support` measures it (image check better since the start in a thin cloud, nothing
   worse, no hard limit); :data:`GATE_HARD` is never negotiable.  Every end-rule take-back is listed in
   :attr:`ScoreGuard.end_gate_undone` (report ``end_gate_undone``) and its reason stored on the edit (``end_gate_reason``).

Checks that read an export file (DXF labels, IFC validation, outdoor DXF labels, CAD QA report) are not judged: those
files are only rebuilt after the review, so during the review they compare the new model with the old export (a room
the review added has no label in the old DXF yet).  Everything is logged with the prefix ``score guard:``.  Nothing in
this module raises into the review.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

# checks that read an export file (rebuilt only after the review): not judged by the guard
# outdoor.export_attributes_complete compares the scene with outdoor.ifc / outdoor.dxf ON DISK; during the turns those
# are the exports of the start, so every element a turn adds (the openings a rebuild carries over) counted as missing
FILE_CHECKS = frozenset({"indoor.dxf_labels", "indoor.ifc_valid", "outdoor.labels", "outdoor.qa_cad", "indoor.dxf_ifc_match",
                         "outdoor.export_attributes_complete"})
MIN_DROP = 0.005  # a check counts as worse when its score (0..1) falls by more than this
MIN_TOTAL_DROP = 0.01  # end rule: points (0..100) the guard score may fall below the start before turns are undone
HEADLINES = ("realism", "hygiene")
MAX_TASKS_IN_PROMPT = 4
MAX_IDS = 6
REPORT_SOURCE = "ai_review"
# hard geometry limits: a veto also for an edit the photos confirm
HARD_CHECKS = frozenset({
    "indoor.furniture_overlap", "indoor.furniture_clear_of_walls", "indoor.walls_closed_3d", "indoor.rooms_enclosed",
    "indoor.walls_no_duplicates", "indoor.openings_in_walls", "indoor.windows_exterior", "indoor.furniture_heights",
    "indoor.extent", "outdoor.no_duplicates", "outdoor.no_degenerate", "outdoor.building_closed_bottom",
})
# image-based checks: they judge an edit the photos confirm (a drop that blames the element is a "worse")
PHOTO_CHECKS = frozenset({
    "indoor.photo_depth", "indoor.photo_silhouette", "indoor.photo_edges", "indoor.seen_empty",
    "outdoor.photo_depth", "outdoor.photo_silhouette", "outdoor.photo_edges", "outdoor.seen_empty",
})
PHOTO_MIN_VIEWS = 2  # consistent photo views an edit needs to be accepted by its photos
PHOTO_MIN_GAIN = 0.005  # element photo realism (0..1) must rise by more than this
PHOTO_ADDED_MIN = 0.5  # photo realism a NEW element needs to count as confirmed by the photos
PHOTO_UNKNOWN_CLOUD = "thin"  # indoor without a cloud quality map: "thin" (photos may decide) or "dense"
ADDED_SOFT_DROP = 0.05  # a point-based mean check may lose this much because a new element is not perfect yet
WINDOW_COVERAGE_TOLERANCE_M = 0.05  # total window width (m) the photo-accepted edits may not lose
FLOOR_TOLERANCE_M = 0.15  # photo furniture of a standing kind: its bottom at most this far above the floor
HANGING_LAYERS = ("A-OBEN",)
GATE_TRIALS = 8  # End gate: scorecards spent on trial undos when no turn lowered the failing value on its own
RESCUE_TRIALS = 24  # Take-back: scorecards spent per turn on re-applying taken-back ops one element group at a time
GATE_EPS = 0.05  # End gate: a turn lowered a value when its recorded change is below -GATE_EPS points
# Gate repair: checks a "keep" answer can never overrule (the hard limits, DXF = IFC, window coverage / floor contact)
GATE_HARD = HARD_CHECKS | frozenset({"export.dxf_ifc", "photo.hard_limit"})
MAX_FINDING_IDS = 12


@dataclass
class Regression:
    """A check that got worse in one turn and is still open (the mandatory task of the following turns)."""

    check_id: str
    title: str
    before: float
    after: float
    turn: int
    label: str
    details: str = ""
    element_ids: list[str] = field(default_factory=list)

    def text(self) -> str:
        ids = ", ".join(self.element_ids[:MAX_IDS])
        reason = self.details.strip()
        return (f"{self.check_id} ({self.title}) fell from {self.before:.2f} to {self.after:.2f} in {self.label}"
                + (f" because: {reason[:180]}" if reason else "") + (f" [{ids}]" if ids else "")
                + f" -- would pass: {would_pass(self.check_id, reason, self.before)}")


def would_pass(check_id: str, why: str = "", before: float | None = None) -> str:
    """What a guard veto would let pass (the style of :func:`samcloud.assistant.rejections.qa_feedback`): the
    measurement that blocked the edit and the edit that would get through."""
    text = f"{check_id} {why}".lower()
    if "deleted although depth" in text:
        return "keep the element (the depth maps confirm it in several views); delete only what no view shows"
    if "depth" in text:
        return "a geometry whose depth agreement does not drop (move the face onto the measured depth surface, not away from it)"
    if "realism" in text or check_id.startswith("photo"):
        return f"an edit that does not lower the element's photo realism by more than the check-loop limit (0.03 by default)"
    if "dxf" in text and "ifc" in text:
        return "DXF and IFC drawn from the same element (no edit that only one export follows)"
    try:
        from samcloud.assistant.rejections import qa_hint

        hint = qa_hint(check_id)
    except Exception:  # noqa: BLE001 - the generic rule below
        hint = ""
    level = f" at {before:.2f} or better" if before is not None else ""
    return (f"an edit that keeps {check_id}{level}" + (f"; {hint}" if hint else "")).strip()


@dataclass
class TurnRecord:
    """A turn whose edit is (still) applied: its history edit ids, the guard score change and the changed elements."""

    turn: int
    label: str
    edit_ids: list[str]
    delta: float
    changes: int
    element_ids: set[str] = field(default_factory=set)
    active: bool = True
    deltas: dict[str, float] = field(default_factory=dict)  # change of "realism" / "hygiene" in this turn
    photo_accepted: set[str] = field(default_factory=set)  # elements accepted by their photos (end rules keep them)
    sorted_out: bool = False  # the end rules already kept its good element groups: the next take-back is the whole rest


def _checks(card: Any) -> dict[str, Any]:
    """{check id: check} of the checks the guard judges (evaluated, not read from an export file)."""
    if card is None:
        return {}
    result = {}
    for check in list(getattr(card, "checks", None) or []):
        check_id = str(getattr(check, "id", ""))
        if not check_id or check_id in FILE_CHECKS or bool(getattr(check, "skipped", False)):
            continue
        result[check_id] = check
    return result


def _unfinished(card: Any, check_id: str | None = None) -> bool:
    """The time limit cut this check (or any) off: unknown, so neither fixed nor a loss."""
    cut = getattr(card, "incomplete", None) or []
    return bool(cut) if check_id is None else check_id in cut


def _cut_hard(card: Any) -> set[str]:
    """The hard checks the time limit cut off."""
    return {str(item) for item in getattr(card, "incomplete", None) or []} & HARD_CHECKS


def _score_of(check: Any) -> float:
    try:
        return min(1.0, max(0.0, float(getattr(check, "score", 0.0) or 0.0)))
    except (TypeError, ValueError):
        return 0.0


def guard_score(card: Any) -> float | None:
    """0..100 over the judged checks (weighted like the quality score); the card's score when it has none."""
    if card is None:
        return None
    checks = list(_checks(card).values())
    total = sum(max(float(getattr(item, "weight", 0.0) or 0.0), 0.0) for item in checks)
    if total <= 0.0:
        try:
            return float(card.score)
        except (TypeError, ValueError, AttributeError):
            return None
    value = sum(max(float(getattr(item, "weight", 0.0) or 0.0), 0.0) * _score_of(item) for item in checks)
    return 100.0 * value / total


def guard_headlines(card: Any) -> dict[str, float | None]:
    """``{"realism": .., "hygiene": ..}`` 0..100 over the judged checks of each headline group (None: none judged)."""
    from samcloud.assistant.quality.specs import group_of

    out: dict[str, float | None] = {}
    checks = list(_checks(card).values())
    for group in HEADLINES:
        members = [item for item in checks if group_of(str(getattr(item, "id", ""))) == group]
        total = sum(max(float(getattr(item, "weight", 0.0) or 0.0), 0.0) for item in members)
        out[group] = (None if total <= 0.0 else
                      100.0 * sum(max(float(getattr(item, "weight", 0.0) or 0.0), 0.0) * _score_of(item) for item in members) / total)
    return out


def paired_scores(before: Any, after: Any, group: str | None = None) -> tuple[float, float] | None:
    """(before, after) 0..100 over the checks judged in BOTH scorecards (``group``: only that headline group).

    A check that only one side could evaluate (e.g. the fence check after the last fence was deleted) would shift the
    weighted mean without anything getting worse, so the gate compares like with like."""
    from samcloud.assistant.quality.specs import group_of

    old, new = _checks(before), _checks(after)
    common = [key for key in new if key in old and (group is None or group_of(key) == group)]
    weights = {key: max(float(getattr(new[key], "weight", 0.0) or 0.0), 0.0) for key in common}
    total = sum(weights.values())
    if total <= 0.0:
        return None
    a = 100.0 * sum(weights[key] * _score_of(old[key]) for key in common) / total
    b = 100.0 * sum(weights[key] * _score_of(new[key]) for key in common) / total
    return a, b


def paired_summary(before: Any, after: Any) -> dict[str, Any]:
    """The start / end comparison over the checks judged in BOTH cards (the value the gate uses) plus the checks
    that dropped out of / were added to the judged set (they shift an unpaired mean without any real change)."""
    old, new = _checks(before), _checks(after)
    pair = paired_scores(before, after)
    shared = [key for key in new if key in old]
    return {"start": None if pair is None else round(pair[0], 1), "end": None if pair is None else round(pair[1], 1),
            "shared": len(shared), "dropped": sorted(key for key in old if key not in new),
            "added": sorted(key for key in new if key not in old)}


def paired_text(before: Any, after: Any) -> str:
    """``"start X -> end Y (shared checks: N); dropped out: ..; added: .."`` (the guard log compares like with like)."""
    row = paired_summary(before, after)
    if row["start"] is None:
        return f"no shared checks (dropped out: {', '.join(row['dropped']) or '-'}; added: {', '.join(row['added']) or '-'})"
    text = f"start {row['start']:.1f} -> end {row['end']:.1f} (shared checks: {row['shared']})"
    if row["dropped"]:
        text += "; dropped out: " + ", ".join(row["dropped"][:MAX_IDS * 2])
    if row["added"]:
        text += "; added: " + ", ".join(row["added"][:MAX_IDS * 2])
    return text


def gate_failures(before: Any, after: Any, *, tolerance: float = MIN_TOTAL_DROP) -> list[tuple[str, float, float]]:
    """``(name, after, before)`` of every guarded value that fell by more than ``tolerance`` points: the total
    (``"end score"``) and each headline group (``"realism"``, ``"hygiene"``), each over the checks judged in both."""
    if before is None or after is None:
        return []
    failures: list[tuple[str, float, float]] = []
    for name, group in (("end score", None), *((item, item) for item in HEADLINES)):
        pair = paired_scores(before, after, group)
        if pair is not None and pair[1] < pair[0] - tolerance:
            failures.append((name, pair[1], pair[0]))
    return failures


def gate_ok(before: Any, after: Any) -> bool:
    """No regression of the total, of ``realism`` or of ``hygiene`` (each judged on its own)."""
    return not gate_failures(before, after)


def regressions(before: Any, after: Any, *, turn: int = 0, label: str = "") -> list[Regression]:
    """The judged checks that are worse in ``after`` than in ``before`` (by more than :data:`MIN_DROP`)."""
    old, new = _checks(before), _checks(after)
    found = []
    for check_id, check in new.items():
        previous = old.get(check_id)
        if previous is None:
            continue
        a, b = _score_of(previous), _score_of(check)
        if a - b > MIN_DROP:
            blamed = [str(item) for item in (getattr(check, "element_ids", None) or [])]
            known = {str(item) for item in (getattr(previous, "element_ids", None) or [])}
            fresh = [item for item in blamed if item not in known]
            found.append(Regression(check_id, str(getattr(check, "title_en", "") or check_id), a, b, turn, label,
                                    str(getattr(check, "details", "") or ""), fresh or blamed))
    return found


def _structure(model: Any) -> set[tuple[str, str]]:
    """An average fit can improve simply because a poorly fitting wall or opening disappeared."""
    if hasattr(model, "elements"):
        from samcloud.assistant.domains.outdoor_edits import kind_of

        return {(kind_of(item), str(item.id)) for item in model.elements.values()
                if kind_of(item) in {"building", "site_wall", "wall", "opening", "door", "window"}}
    return {("wall", str(wall.id)) for wall in getattr(model, "walls", ())} | {
        (str(opening.kind), str(opening.id)) for opening in getattr(model, "openings", ())
        if opening.width_m > 0 and opening.head_m > opening.sill_m}


def net_gain(before: Any, after: Any, found: list[Regression], *,
             before_model: Any = None, after_model: Any = None) -> bool:
    """Trade small soft losses only for measurable improvement on the same evidence."""
    protected = GATE_HARD | PHOTO_CHECKS | {"outdoor.no_phantoms", "outdoor.coplanar_duplicates"}
    if not found or any(item.check_id in protected or item.before - item.after > ADDED_SOFT_DROP + 1e-9
                        for item in found):
        return False
    old, new = _checks(before), _checks(after)
    if old.keys() - new.keys() or not gate_ok(before, after):
        return False
    if _structure(before_model) - _structure(after_model):
        return False
    if any(not math.isfinite(check.score) or not math.isfinite(check.weight)
           for check in (*old.values(), *new.values())):
        return False
    # Do not let an unverified photo increase inflate either weighted mean, even alongside a point gain.
    for key in PHOTO_CHECKS.intersection(old):
        if _score_of(new[key]) > _score_of(old[key]):
            digest = getattr(old[key], "metrics", {}).get("sharp_views_digest")
            if not digest or digest != getattr(new[key], "metrics", {}).get("sharp_views_digest"):
                return False
    # Formal improvements and extra checks cannot stand in for newly measured support.
    if not any((key in PHOTO_CHECKS or key.endswith(("_fit", "_fit_strict", ".cloud_coverage")))
               and _score_of(new[key]) > _score_of(old[key]) for key in old):
        return False
    total = paired_scores(before, after)
    realism = paired_scores(before, after, "realism")
    return all(pair is not None and pair[1] - pair[0] >= 0.05 for pair in (total, realism))


def _ids_of_changes(changes: Any) -> set[str]:
    ids = set()
    for change in changes or []:
        element_id = change.get("element_id") if isinstance(change, dict) else getattr(change, "element_id", None)
        if element_id not in (None, ""):
            ids.add(str(element_id))
    return ids


def turn_element_ids(result: Any) -> set[str]:
    """The elements a turn's proposal touched: op targets, changed / added / removed elements."""
    proposal = getattr(result, "proposal", None)
    if proposal is None:
        return set()
    ids = _ids_of_changes(getattr(proposal, "changes", None))
    for op in getattr(proposal, "ops", None) or []:
        target = getattr(op, "target", None)
        if target not in (None, ""):
            ids.add(str(target))
    return ids


def _regression_reason(item: Regression) -> str:
    """The reason an end-gate take-back of an open regression carries (report, edits.json)."""
    return f"end gate: {item.check_id} {item.before:.2f} -> {item.after:.2f}"


def _op_target(op: Any) -> set[str]:
    """The elements a stored op names (its target, or the ids in its parameters)."""
    from samcloud.assistant.edit_evidence import op_elements

    try:
        return {str(item) for item in op_elements(op)}
    except Exception:  # noqa: BLE001 - an op of an unknown shape is its own group
        return set()


class ScoreGuard:
    """See the module doc.  ``score(model)`` computes the scorecard of a model (or returns None)."""

    def __init__(self, *, project: Path, scope: str, kind: str, domain: Any, score: Callable[[Any], Any],
                 log: Callable[[str], None], enabled: bool = True, provider: str = "", model: str = "") -> None:
        self.project = Path(project)
        self.scope = str(scope)
        self.kind = str(kind)
        self.domain = domain
        self.score = score
        self.log = log
        self.enabled = bool(enabled)
        self.provider = str(provider or "")
        self.model_name = str(model or "")
        self.start_card: Any = None
        self.current: Any = None  # scorecard of the model as it is now (None: unknown, compute again)
        self.turn = 0
        self.turns: list[TurnRecord] = []
        self.pending: list[Regression] = []
        self.resolved: list[Regression] = []
        self.reverted_edits: list[str] = []  # history edits the guard undid
        self.added_edits: list[str] = []  # history edits the guard stored (the kept ops of a partly undone turn)
        self.reverted_changes = 0  # element changes taken back (for the report counters)
        self.reverted_elements: set[str] = set()
        self.events: list[str] = []  # the "score guard: ..." lines (also in the report notes)
        self.seconds = 0.0  # time spent computing scorecards
        self._known: set[str] = set()
        self._model: Any = None  # the model before the next turn (to replay a turn's ops one by one)
        self._final_next = False
        # check loop (P1e): per-element photo realism of the model before the next turn
        self.realism: Any = None  # object with scores(model) -> {element id: 0..1} (None: no check loop)
        # Depth evidence (samcloud.assistant.review_depth.DepthJudge; None / unavailable: image check only)
        self.depth: Any = None
        # DXF = IFC = plan (samcloud.assistant.export_consistency): an edit that creates a new deviation is taken back
        self.consistency = True
        self.consistency_settings: Any = None
        self._consistency_keys: set[tuple[str, str]] | None = None
        self.consistency_rows: list[dict[str, Any]] = []
        self._turn_records: list[dict[str, Any]] = []
        self.realism_drop = 0.03
        self._realism_scores: dict[str, float] = {}
        self.check_loop: list[dict[str, Any]] = []  # {turn, label, element, before, after} of every element taken back
        self.check_loop_edits: list[str] = []  # history edits the check loop undid
        self.check_loop_changes = 0
        # Acceptance by the photos and the tolerance for new elements (see the module doc, configure())
        self.photo_accept = True
        self.photo_min_views = PHOTO_MIN_VIEWS
        self.photo_min_gain = PHOTO_MIN_GAIN
        self.photo_added_min = PHOTO_ADDED_MIN
        self.photo_require_thin = True
        self.photo_unknown_cloud = PHOTO_UNKNOWN_CLOUD
        self.added_soft_drop = ADDED_SOFT_DROP
        self.thin_judge: Callable[[str, Any, Any], bool | None] | None = None  # (element, model, cloud) -> thin?
        self.photo_accepted: list[dict[str, Any]] = []  # {turn, label, element, why} of every element kept by photos
        self.vetoed: list[dict[str, Any]] = []  # {turn, label, element, why} of photo edits a hard limit vetoed
        self._turn_accepted: dict[str, str] = {}
        self._turn_added: set[str] = set()
        self._turn_touched: set[str] = set()
        # The photo ledger (one row per element of every photo / mixed op), the label of the next turn (a system
        # turn of the photo phase names itself), the trial undos of the end gate and the history edits they re-applied
        self.photo_rows: list[dict[str, Any]] = []
        self.next_label = ""
        self.gate_trials = GATE_TRIALS
        self.rescue_trials = RESCUE_TRIALS
        self.redone_edits: list[str] = []
        # The model before the review (keep answers are measured against it), the per-element photo realism at the
        # start, the turns a supported "keep" answer protects, every end-gate take-back and the gate repair rounds
        self.start_model: Any = None
        self._start_ids: set[str] = set()  # the history edits before the review
        self._start_realism: dict[str, float] = {}
        self._cloud: Any = None
        self._last_depth_views: dict[str, int] = {}
        self.kept_turns: dict[int, str] = {}
        self.end_gate_undone: list[dict[str, Any]] = []
        self.end_summary: dict[str, Any] = {}  # Paired start / end of the last _finalize (paired_summary)
        self.gate_repair: dict[str, Any] | None = None

    # -------------------------------------------------------------------------------------------------- helpers
    def _say(self, text: str) -> None:
        line = f"score guard: {text}"
        self.events.append(line)
        try:
            self.log(line)
        except Exception:  # noqa: BLE001 - logging never breaks the review
            LOGGER.info(line)

    def _history(self) -> Any:
        from samcloud.assistant.history import History

        return History.load(self.project, self.scope, self.domain.history_backend())

    def _load(self) -> Any:
        return self.domain.load_base()

    def _rescore(self) -> Any:
        import time

        started = time.monotonic()
        try:
            return self.score(self._load())
        except Exception as error:  # noqa: BLE001 - no score: the guard waits for the next turn
            LOGGER.info("score guard: scorecard failed (%s)", type(error).__name__)
            return None
        finally:
            self.seconds += time.monotonic() - started

    def _all_ids(self) -> set[str]:
        try:
            return {str(item.get("id")) for item in self._history().edits()}
        except Exception:  # noqa: BLE001 - no history yet
            return set()

    @property
    def active(self) -> bool:
        return self.enabled and self.start_card is not None

    @property
    def checking_realism(self) -> bool:
        return self.enabled and self.realism is not None

    def attach_realism(self, check: Any, model: Any = None, drop: float | None = None) -> None:
        """Switch the check loop on: ``check.scores(model)`` gives the per-element photo realism (0..1) of a model."""
        self.realism = check
        if drop is not None:
            self.realism_drop = max(0.0, float(drop))
        try:
            self._realism_scores = dict(check.scores(model if model is not None else self._load()) or {})
        except Exception as error:  # noqa: BLE001 - no realism: no check loop
            LOGGER.info("score guard: realism unavailable (%s)", type(error).__name__)
            self.realism = None
            return
        if self._model is None and model is not None:
            self._model = model
        if not self._start_realism:
            self._start_realism = dict(self._realism_scores)
        self._known = self._known or self._all_ids()
        self._say(f"check loop on: photo realism of {len(self._realism_scores)} elements, an edit that lowers an "
                  f"element by more than {self.realism_drop:.2f} is taken back")

    def attach_depth(self, judge: Any) -> None:
        """Judge photo / depth edits also by the metric depth maps (``judge.compare(before, after, id)``)."""
        self.depth = judge
        if not self.enabled:
            return
        if judge is not None and getattr(judge, "available", False):
            self._say(f"depth evidence on ({judge.status.get('source')}, {judge.status.get('views', '?')} views): a "
                      "photo edit whose depth evidence gets worse is taken back, a better one counts as image check")
        elif judge is not None:
            from samcloud.assistant.review_depth import status_text

            self._say(status_text(judge.status) + " - photo acceptance as before")

    def depth_report(self) -> dict[str, Any]:
        """The ``depth_evidence`` block: availability, views, and the photo edits the depth maps supported."""
        if self.depth is None:
            return {"available": False, "reason": "no depth source", "views_used": 0, "edits_supported": 0}
        out = dict(self.depth.summary())
        out["edits_supported"] = sum(1 for row in self.photo_rows if row.get("result") == "accepted"
                                     and (row.get("depth") or {}).get("verdict") == "better")
        out["edits_contradicted"] = sum(1 for row in self.photo_rows
                                        if (row.get("depth") or {}).get("verdict") == "worse")
        return out

    def configure(self, settings: Any) -> None:
        """Thresholds of the acceptance by the photos from the settings (code defaults for missing keys)."""
        def number(name: str, default: float) -> float:
            try:
                value = float(getattr(settings, name, default))
            except (TypeError, ValueError):
                return default
            return value if value >= 0 else default

        self.photo_accept = bool(getattr(settings, "review_photo_accept", True))
        self.photo_min_views = max(1, int(number("review_photo_min_views", PHOTO_MIN_VIEWS)))
        self.photo_min_gain = number("review_photo_min_gain", PHOTO_MIN_GAIN)
        self.photo_added_min = number("review_photo_added_min", PHOTO_ADDED_MIN)
        self.photo_require_thin = bool(getattr(settings, "review_photo_require_thin", True))
        unknown = str(getattr(settings, "review_photo_unknown_cloud", PHOTO_UNKNOWN_CLOUD) or "").strip().lower()
        self.photo_unknown_cloud = unknown if unknown in ("thin", "dense") else PHOTO_UNKNOWN_CLOUD
        self.added_soft_drop = number("review_added_soft_drop", ADDED_SOFT_DROP)
        self.gate_trials = max(0, int(number("review_gate_trials", GATE_TRIALS)))
        self.rescue_trials = max(0, int(number("review_rescue_trials", RESCUE_TRIALS)))
        self.consistency = bool(getattr(settings, "review_dxf_ifc_check", True))
        self.consistency_settings = settings

    def last_turn_progress(self) -> bool:
        """True when the last judged turn kept edits that raised the guard score (the next turn gets a budget bonus)."""
        record = self.turns[-1] if self.turns else None
        return bool(record is not None and record.active and record.turn == self.turn and record.delta > 0.0)

    # ------------------------------------------------------------------------------------- acceptance by photos
    def _thin(self, element_id: str, model: Any, cloud: Any) -> bool | None:
        """Thin cloud at the element (cloud quality map, indoor only); None = unknown (see :meth:`_thin_or_unknown`)."""
        if self.thin_judge is not None:
            return self.thin_judge(element_id, model, cloud)
        if self.kind == "outdoor" or cloud is None or model is None:
            return None
        try:
            from samcloud.assistant.cloud_quality import element_quality

            row = element_quality(cloud, model, element_id)
        except Exception as error:  # noqa: BLE001 - unknown cloud quality
            LOGGER.info("score guard: cloud quality of %s unavailable (%s)", element_id, type(error).__name__)
            return None
        return None if not row else bool(row.get("thin"))

    def _thin_or_unknown(self, element_id: str, model: Any, cloud: Any, views: int) -> tuple[bool, str]:
        """(thin, text) for the acceptance by the photos.  Measured by the cloud quality map where it exists; without
        one: indoor = setting ``review_photo_unknown_cloud`` (default ``thin``, as before); outdoor (no quality map for
        the site) = thin only when the element has at least ``photo_min_views`` consistent views of a photo TOOL
        measurement (declared evidence never counts)."""
        thin = self._thin(element_id, model, cloud)
        if thin is not None:
            return bool(thin), "cloud thin there" if thin else "cloud dense there"
        if self.kind == "outdoor":
            ok = int(views) >= self.photo_min_views
            return ok, (f"no cloud quality map outdoors, {int(views)} consistent photo views" if ok else
                        f"no cloud quality map outdoors and only {int(views)} photo views")
        ok = self.photo_unknown_cloud == "thin"
        return ok, "cloud quality unknown (counted as thin)" if ok else "cloud quality unknown (counted as dense)"

    def _photo_verdict(self, element_id: str, after: dict[str, float], before_card: Any, card: Any) -> tuple[str, str]:
        """(``better`` | ``worse`` | ``same`` | ``unmeasured``, why) of the image-based checks of one element."""
        old, new = self._realism_scores.get(element_id), after.get(element_id)
        if old is not None and new is not None:
            if new - old > self.photo_min_gain:
                return "better", f"photo realism {old:.2f} -> {new:.2f}"
            if old - new > self.realism_drop:
                return "worse", f"photo realism {old:.2f} -> {new:.2f}"
            return "same", f"photo realism {old:.2f} -> {new:.2f}"
        if new is not None:  # a new element: the photos that see it agree with it
            return ("better" if new >= self.photo_added_min else "same"), f"photo realism of the new element {new:.2f}"
        old_checks, new_checks = _checks(before_card), _checks(card)
        common = [check_id for check_id in PHOTO_CHECKS if check_id in old_checks and check_id in new_checks]
        if not common:
            return "unmeasured", ("no image measurement of the element before / after (no photo realism of it and no "
                                  "photo check in both scorecards)")
        gain, blamed = 0.0, []
        for check_id in common:
            delta = _score_of(new_checks[check_id]) - _score_of(old_checks[check_id])
            gain += delta
            ids = {str(item) for item in (getattr(new_checks[check_id], "element_ids", None) or [])}
            if delta < -MIN_DROP and element_id in ids:
                blamed.append(check_id)
        if blamed:
            return "worse", "photo checks fell: " + ", ".join(sorted(blamed))
        if gain > MIN_DROP:
            return "better", f"photo checks +{gain:.3f}"
        return "same", "photo checks unchanged"

    # ------------------------------------------------------------------------------------------- photo ledger
    def _row(self, element_id: str, info: dict[str, Any], label: str, result: str, check: str, why: str) -> dict[str, Any]:
        row = {"turn": self.turn, "label": label, "element": element_id, "ops": list(info.get("ops") or []),
               "evidence": str(info.get("evidence") or ""), "source": str(info.get("source") or ""),
               "views": int(info.get("views") or 0), "result": result, "check": check, "why": why,
               "taken_back": False}
        self.photo_rows.append(row)
        return row

    def _turn_row(self, element_id: str) -> dict[str, Any] | None:
        return next((row for row in reversed(self.photo_rows)
                     if row["turn"] == self.turn and row["element"] == element_id), None)

    def _mark_taken_back(self, element_ids: set[str], checks: dict[str, list[str]], why: str,
                         turn: int | None = None) -> None:
        """Rows of ``turn`` (default: this turn) whose element was taken back: an accepted one becomes a veto with the
        check that took it back; the others keep their result and say what took them back."""
        turn = self.turn if turn is None else int(turn)
        for row in self.photo_rows:
            if row["turn"] != turn or row["element"] not in element_ids:
                continue
            names = checks.get(row["element"]) or []
            name = ", ".join(names) if names else why.split(":", 1)[0][:80]
            row["taken_back"] = True
            if row["result"] == "accepted":
                row["result"] = "vetoed"
                row["check"] = name
                row["why"] = f"taken back by {name}: {why}"[:300]
            else:
                row["why"] = f"{row['why']}; taken back by {name}"[:300]

    def _note_unjudged(self, reason: str) -> None:
        """The photo ops of a stored turn the guard does not judge (guard off / no score): 'not checked' rows."""
        try:
            from samcloud.assistant.edit_evidence import photo_op_elements

            history = self._history()
            new_ids = [str(item["id"]) for item in history.active_edits() if str(item.get("id")) not in self._known]
            self._known |= {str(item.get("id")) for item in history.edits()}
            label = f"turn {self.turn}"
            for element_id, info in sorted(photo_op_elements([history.edit(edit_id) for edit_id in new_ids]).items()):
                self._row(element_id, info, label, "not_checked", "", reason)
        except Exception as error:  # noqa: BLE001 - the ledger is a report, never a reason to fail
            LOGGER.info("score guard: photo ledger of an unjudged turn failed (%s)", type(error).__name__)

    def _accept_by_photos(self, records: list[dict[str, Any]], before_card: Any, card: Any, cloud: Any,
                          label: str) -> dict[str, str]:
        """{element id: why} of the photo-backed elements of this turn whose image-based checks got better.  Every
        element of a photo / mixed op of the turn gets its ledger row (accepted / vetoed with the check / not checked
        with the reason)."""
        from samcloud.assistant.edit_evidence import photo_op_elements

        infos = photo_op_elements(records)
        candidates: dict[str, int] = {}
        for element_id, info in sorted(infos.items()):
            views = int(info.get("views") or 0)
            if not self.photo_accept:
                self._row(element_id, info, label, "not_checked", "", "the acceptance by the photos is off "
                          "(review_photo_accept)")
            elif info.get("source") != "tool":
                self._row(element_id, info, label, "not_checked", "",
                          f"evidence '{info.get('evidence')}' only declared by the model: no photo tool measurement of "
                          f"{element_id} (photo_evidence / fit_furniture_from_photos / refit_wall_from_photos)")
            elif views < self.photo_min_views:
                self._row(element_id, info, label, "not_checked", "",
                          f"only {views} consistent photo view(s), {self.photo_min_views} needed")
            else:
                candidates[element_id] = views
        if not candidates:
            return {}
        model = self._load()
        after: dict[str, float] = {}
        if self.realism is not None:
            try:
                after = dict(self.realism.scores(model) or {})
            except Exception as error:  # noqa: BLE001 - judged by the scorecard's photo checks
                LOGGER.info("score guard: realism for the photo acceptance unavailable (%s)", type(error).__name__)
        accepted: dict[str, str] = {}
        depth_on = self.depth is not None and bool(getattr(self.depth, "available", False))
        for element_id in sorted(candidates):
            info = infos[element_id]
            verdict, why = self._photo_verdict(element_id, after, before_card, card)
            depth = None
            if depth_on:  # The depth maps are an image check of their own (>= 2 consistent views)
                try:
                    depth = self.depth.compare(self._model, model, element_id)
                except Exception as error:  # noqa: BLE001 - judged without the depth maps
                    LOGGER.info("score guard: depth evidence of %s failed (%s)", element_id, type(error).__name__)
                    depth = None
            if depth is not None and depth.get("verdict") == "worse":
                row = self._row(element_id, info, label, "vetoed", "depth_evidence (got worse)",
                                f"{depth.get('why')}; {why}")
                row["depth"] = depth
                self.vetoed.append({"turn": self.turn, "label": label, "element": element_id,
                                    "why": f"depth evidence got worse: {depth.get('why')}"})
                continue
            if depth is not None and depth.get("verdict") == "better" and verdict in ("unmeasured", "same"):
                verdict, why = "better", f"{depth.get('why')} ({why})"
            elif depth is not None and depth.get("verdict") in ("better", "same"):
                why = f"{why}; {depth.get('why')}"
            if verdict == "unmeasured":
                self._row(element_id, info, label, "not_checked", "", why)
                continue
            if verdict == "worse":
                self._row(element_id, info, label, "vetoed", "photo realism (image check got worse)", why)
                continue
            if verdict != "better":
                self._row(element_id, info, label, "vetoed", "photo acceptance (image check not better)", why)
                continue
            thin, how = self._thin_or_unknown(element_id, model, cloud, candidates.get(element_id, 0))
            if self.photo_require_thin and not thin:
                self._row(element_id, info, label, "vetoed", "cloud_quality (the points decide here)", f"{why}, {how}")
                continue
            accepted[element_id] = f"{why}, {how}"
            self._row(element_id, info, label, "accepted", "", accepted[element_id])
        for row in self.photo_rows:  # The depth numbers of every judged row of this turn (report: photo_review)
            if row["turn"] == self.turn and "depth" not in row and depth_on:
                try:
                    row["depth"] = self.depth.compare(self._model, model, row["element"])
                except Exception:  # noqa: BLE001 - the row stays without depth numbers
                    row["depth"] = {"verdict": "unmeasured", "why": "depth measurement failed"}
        for element_id, why in self._hard_vetoes(set(accepted), self._model, model).items():
            accepted.pop(element_id, None)
            self.vetoed.append({"turn": self.turn, "label": label, "element": element_id, "why": why})
            row = self._turn_row(element_id)
            if row is not None and row.get("check") != "depth_evidence (got worse)":
                row.update(result="vetoed", why=why,
                           check="photo.window_coverage" if why.startswith("window coverage") else "photo.floor_contact")
        return accepted

    def _consistency_result(self, model: Any) -> dict[str, Any] | None:
        """The in-memory DXF = IFC check of a model: indoor plan vs its IFC scene, outdoor the site scene (= the IFC
        products) vs the DXF builders; None when it does not apply."""
        if not self.consistency or model is None:
            return None
        from samcloud.assistant.export_consistency import model_consistency, outdoor_model_consistency

        if self.kind == "indoor" and hasattr(model, "walls"):
            return model_consistency(model, self.consistency_settings)
        if self.kind == "outdoor" and isinstance(getattr(model, "elements", None), dict):
            return outdoor_model_consistency(model, self.consistency_settings)
        return None

    def _consistency_now(self, model: Any) -> set[tuple[str, str]] | None:
        if not self.consistency or model is None:
            return None
        try:
            from samcloud.assistant.export_consistency import mismatch_keys

            result = self._consistency_result(model)
            if result is None:
                return None
        except Exception as error:  # noqa: BLE001 - not judged
            LOGGER.info("score guard: DXF/IFC consistency unavailable (%s)", type(error).__name__)
            return None
        self._consistency_last = result
        return mismatch_keys(result)

    def _consistency_regressions(self, touched: set[str], label: str) -> list[Regression]:
        """The export of the model after this turn deviates from the plan where it did not before, at an element
        this turn changed: a hard regression (the ops are taken back).  Indoor and outdoor."""
        if not self.consistency or self.kind not in ("indoor", "outdoor"):
            return []
        if self._consistency_keys is None:
            self._consistency_keys = self._consistency_now(self._model) or set()
        after = self._consistency_now(self._load())
        if after is None:
            return []
        # an edit of a plan that is as built takes over what the export makes of it: one the export undid is no better
        missed = [row for record in self._turn_records for row in record.get("not_built") or []]
        new = sorted({key for key in after - self._consistency_keys if key[0] in touched}
                     | {(str(row["element"]), str(row["what"])) for row in missed})
        if not new:
            self._consistency_keys = after
            return []
        rows = [row for row in (getattr(self, "_consistency_last", {}) or {}).get("mismatches") or []
                if (str(row.get("element")), str(row.get("what"))) in set(new)] + missed
        self.consistency_rows.extend({**row, "turn": self.turn, "label": label} for row in rows)
        details = "; ".join(f"{element}: {what}" for element, what in new[:MAX_IDS])
        self._say(f"{label}: the export would deviate from the plan (DXF = IFC check): {details}")
        return [Regression("export.dxf_ifc", "DXF = IFC = plan", 1.0, 0.0, self.turn, label, details,
                           sorted({element for element, _what in new}))]

    def _hard_vetoes(self, ids: set[str], before: Any, after: Any) -> dict[str, str]:
        """Hard geometry limits the checks do not cover: window coverage, photo furniture standing on the floor."""
        vetoes: dict[str, str] = {}
        if not ids or after is None or not hasattr(after, "furniture"):
            return vetoes
        upm = float(getattr(after, "units_per_metre", 1.0) or 1.0)
        if before is not None and hasattr(before, "openings"):
            def coverage(plan: Any) -> float:
                return sum(float(getattr(item, "width_m", 0.0) or 0.0) for item in getattr(plan, "openings", None) or []
                           if str(getattr(item, "kind", "")) == "window" or bool(getattr(item, "glazed", False)))

            lost = coverage(before) - coverage(after)
            if lost > WINDOW_COVERAGE_TOLERANCE_M:
                walls = {str(getattr(item, "id", "")) for item in getattr(after, "walls", None) or []}
                openings = {str(getattr(item, "id", "")) for item in getattr(before, "openings", None) or []}
                for element_id in ids & (walls | openings):
                    vetoes[element_id] = f"window coverage fell by {lost:.2f} m"
        floor = float(getattr(after, "floor_z", 0.0) or 0.0)
        for item in getattr(after, "furniture", None) or []:
            element_id = str(getattr(item, "id", ""))
            if element_id not in ids or getattr(item, "z_min", None) is None:
                continue
            if str(getattr(item, "mounting", "") or "") in ("wall", "resting") or str(getattr(item, "layer", "")) in HANGING_LAYERS:
                continue
            if getattr(item, "default_z_m", None):
                continue  # a hanging kind
            height = (float(item.z_min) - floor) / upm
            if height > FLOOR_TOLERANCE_M:
                vetoes[element_id] = f"standing furniture {height:.2f} m above the floor"
        return vetoes

    def _filter(self, found: list[Regression], touched: set[str]) -> tuple[list[Regression], list[str]]:
        """The regressions that still count after the acceptance by the photos and the tolerance for new elements;
        returns them and the log texts of the ones that were set aside."""
        kept: list[Regression] = []
        notes: list[str] = []
        for item in found:
            if item.check_id in HARD_CHECKS:
                kept.append(item)
                continue
            hit = set(item.element_ids) & touched
            soft = {element_id for element_id in hit if element_id in self._turn_accepted}
            if item.check_id not in PHOTO_CHECKS and item.before - item.after <= self.added_soft_drop:
                soft |= hit & self._turn_added
            if not hit or not soft:
                kept.append(item)
                continue
            rest = [element_id for element_id in item.element_ids if element_id not in soft]
            if hit - soft:
                kept.append(Regression(item.check_id, item.title, item.before, item.after, item.turn, item.label,
                                       item.details, rest))
            reasons = ", ".join(f"{element_id} ({self._turn_accepted.get(element_id) or 'new element, small drop'})"
                                for element_id in sorted(soft)[:MAX_IDS])
            notes.append(f"{item.check_id} fell from {item.before:.2f} to {item.after:.2f} in {item.label}, kept "
                         f"{reasons}: confirmed by the photos or a new element; point checks do not take it back")
        return kept, notes

    def _realism_drops(self, after: dict[str, float], ids: set[str]) -> dict[str, tuple[float, float]]:
        drops = {}
        for element_id in sorted(ids):
            old, new = self._realism_scores.get(element_id), after.get(element_id)
            if old is None or new is None:
                continue  # deleted / newly added / hidden: judged by the checks
            if old - new > self.realism_drop:
                drops[element_id] = (float(old), float(new))
        return drops

    # ---------------------------------------------------------------------------------------------------- start
    def start(self, card: Any, model: Any = None) -> None:
        """The scorecard before the review (None: no quality score, the guard stays off) and the model it measured."""
        self.start_card = card
        self.current = card
        self._model = model
        self.start_model = model
        self._known = self._all_ids()
        self._start_ids = set(self._known)
        if not self.enabled:
            return
        if card is None:
            self._say("off for this run (no quality score)")
            return
        skipped = sorted(FILE_CHECKS & {str(getattr(check, "id", "")) for check in getattr(card, "checks", None) or []})
        heads = guard_headlines(card)
        parts = ", ".join(f"{name} {value:.1f}" for name, value in heads.items() if value is not None)
        self._say(f"on, start {guard_score(card):.1f}/100 over {len(_checks(card))} checks"
                  + (f" ({parts})" if parts else "")
                  + (f" (read from the exports, judged only after the export: {', '.join(skipped)})" if skipped else ""))

    def card_now(self) -> Any:
        """The scorecard the guard measured after the last turn that changed the model (None: compute it)."""
        return self.current if self.active and self.current is not self.start_card else None

    def expect_final(self) -> None:
        """The next turn is the open final turn (for the log lines)."""
        self._final_next = True

    # ------------------------------------------------------------------------------------------------ per turn
    def after_turn(self, result: Any, stored: bool) -> None:
        """Judge one finished turn (``stored``: its proposal passed the QA and is in the history)."""
        self.turn += 1
        label = self.next_label or ("the final turn" if self._final_next else f"turn {self.turn}")
        self.next_label = ""
        self._final_next = False
        if not stored:
            return
        if not (self.active or self.checking_realism):
            self._note_unjudged("the score guard does not judge this run (setting score_guard off or no quality "
                                "score, no photo realism)")
            return
        try:
            self._judge(result, label)
        except Exception as error:  # noqa: BLE001 - the guard never breaks the review
            LOGGER.warning("score guard: turn not judged (%s)", type(error).__name__, exc_info=True)
            self.current = None
            self._model = None

    def _judge(self, result: Any, label: str) -> None:
        history = self._history()
        new_ids = [str(item["id"]) for item in history.active_edits() if str(item.get("id")) not in self._known]
        self._known |= {str(item.get("id")) for item in history.edits()}
        if not new_ids:
            return
        before = self.current
        cloud = getattr(result, "cloud", None)
        if cloud is not None:
            self._cloud = cloud
        changes = len(getattr(result, "summary", None) or [])
        touched = turn_element_ids(result)
        card = self._rescore() if self.active else None
        from samcloud.assistant.edit_evidence import added_elements

        records = [history.edit(edit_id) for edit_id in new_ids]
        self._turn_touched = set(touched)
        self._turn_records = records
        self._turn_added = added_elements(records)
        self._turn_accepted = {}
        try:
            self._turn_accepted = self._accept_by_photos(records, before, card, cloud, label)
        except Exception as error:  # noqa: BLE001 - the turn is judged without the acceptance by photos
            LOGGER.info("score guard: acceptance by photos failed (%s)", type(error).__name__)
        for element_id, why in sorted(self._turn_accepted.items()):
            self.photo_accepted.append({"turn": self.turn, "label": label, "element": element_id, "why": why})
            self._say(f"{label}: {element_id} accepted by its photos ({why})")
        for row in [row for row in self.vetoed if row["turn"] == self.turn]:
            self._say(f"{label}: {row['element']} not accepted by its photos - hard limit: {row['why']} -- would pass: "
                      f"{would_pass('photo.hard_limit', str(row['why']), 1.0)}")
        if card is None or before is None:
            if self.checking_realism:  # the check loop also runs without a quality score
                card, new_ids, changes = self._realism_step(new_ids, touched, before, card, cloud, label, changes)
                self._model = None if self.active else self._load()
            else:
                self._model = None
            self.current = card
            return
        losses = regressions(before, card, turn=self.turn, label=label)
        found, notes = self._filter(losses, touched)
        for note in notes:
            self._say(note)
        found.extend(self._consistency_regressions(touched, label))  # DXF = IFC = plan (a hard check)
        vetoed = [row for row in self.vetoed if row["turn"] == self.turn and row["element"] in touched]
        if vetoed:  # a hard limit outside the scorecard (window coverage, furniture on the floor): taken back
            found.append(Regression("photo.hard_limit", "Hard geometry limit", 1.0, 0.0, self.turn, label,
                                    "; ".join(f"{row['element']}: {row['why']}" for row in vetoed),
                                    [row["element"] for row in vetoed]))
        if (found and not self._turn_has_veto() and all(item.check_id not in GATE_HARD for item in found)
                and net_gain(before, card, losses, before_model=self._model, after_model=self._load())):
            self._say(f"{label}: measured net gain, {paired_text(before, card)}. Small losses: "
                      + ", ".join(item.text() for item in found))
            found = []
        if found:
            # Attribution per regression (before: one regression blaming another element made every regression of
            # the turn an open task, and the end rules then undid the whole turn)
            own = [item for item in found if set(item.element_ids) & touched]
            foreign = [item for item in found if not set(item.element_ids) & touched]
            # the foreign ones are open tasks first, so the kept part of a partly undone turn is not refused for them
            self.pending.extend(foreign)
            if own:
                culprits: set[str] = set()
                for item in own:
                    culprits |= set(item.element_ids) & touched
                card, new_ids, changes = self._take_back(new_ids, culprits, before, card, cloud, label, own, changes)
            still = None
            if own and card is not None:
                still = {item.check_id for item in regressions(before, card)}
            for item in foreign:
                if still is not None and item.check_id not in still:
                    self.pending.remove(item)
                    self._say(f"{item.check_id} is back at the start of {label} (repaired by taking back the blamed ops)")
                    continue
                self._say(f"{item.text()} - not an element this turn changed, so it is the first task of the next "
                          "turn")
        if self.checking_realism and new_ids and card is not None:
            card, new_ids, changes = self._realism_step(new_ids, touched, before, card, cloud, label, changes)
        if card is None:
            self.current, self._model = None, None
            return
        pair = paired_scores(before, card)
        delta = (pair[1] - pair[0]) if pair is not None else 0.0 if _unfinished(card) or _unfinished(before) else (
            (guard_score(card) or 0.0) - (guard_score(before) or 0.0))
        deltas = {}
        for name in HEADLINES:
            pair = paired_scores(before, card, name)
            if pair is not None:
                deltas[name] = pair[1] - pair[0]
        if new_ids:
            self.turns.append(TurnRecord(self.turn, label, list(new_ids), delta, changes, set(touched), deltas=deltas,
                                         photo_accepted=set(self._turn_accepted)))
        self.current = card
        self._model = self._load()
        self._resolve()

    def _resolve(self, *, by_guard: bool = False) -> None:
        checks = _checks(self.current)
        still = []
        for item in self.pending:
            check = checks.get(item.check_id)
            if check is not None and _score_of(check) >= item.before - MIN_DROP:
                if by_guard:
                    self._say(f"{item.check_id} is back at {_score_of(check):.2f} ({item.label} taken back)")
                else:
                    self.resolved.append(item)
                    self._say(f"{item.check_id} is back at {_score_of(check):.2f} (the AI fixed the regression of "
                              f"{item.label})")
            else:
                still.append(item)
        self.pending = still

    def _op_touches(self, ops: list[dict[str, Any]], base: Any, cloud: Any) -> list[set[str]] | None:
        """The elements each op of a stored edit touches, by replaying the ops one by one on ``base``."""
        from samcloud.assistant.visible_guard import bundles

        if base is None:
            return None
        try:
            proposal = self.domain.new_proposal(base)
            touches = []
            for op in ops:
                changes = proposal.apply(copy.deepcopy(op), cloud=cloud, replay=True)
                ids = _ids_of_changes(changes)
                target = op.get("target") if isinstance(op, dict) else None
                if target not in (None, ""):
                    ids.add(str(target))
                touches.append(ids)
            # An edit that was only allowed for another one shares its fate (a deletion and its replacement)
            for bundle in bundles(ops, getattr(proposal, "visible_links", None)):
                together = set().union(*(touches[index] for index in bundle))
                for index in bundle:
                    touches[index] = together
            return touches
        except Exception as error:  # noqa: BLE001 - not replayable op by op: the whole turn is the unit
            LOGGER.info("score guard: ops not replayable one by one (%s)", type(error).__name__)
            return None

    def _undo(self, edit_ids: list[str], cloud: Any) -> None:
        for edit_id in reversed(edit_ids):
            try:
                self._history().undo(edit_id, cloud=cloud)
                self.reverted_edits.append(edit_id)
            except Exception as error:  # noqa: BLE001 - an edit that is no longer active
                LOGGER.info("score guard: edit %s not undone (%s)", edit_id, type(error).__name__)

    def _realism_step(self, new_ids: list[str], touched: set[str], before: Any, card: Any, cloud: Any, label: str,
                      changes: int) -> tuple[Any, list[str], int]:
        """The check loop of one stored turn: elements whose photo realism fell lose the ops that touched them."""
        try:
            after = dict(self.realism.scores(self._load()) or {})
        except Exception as error:  # noqa: BLE001 - no realism this turn
            LOGGER.info("score guard: realism of the turn unavailable (%s)", type(error).__name__)
            return card, new_ids, changes
        drops = self._realism_drops(after, touched)
        if drops:
            culprits = set(drops)
            why = "; ".join(f"photo realism of {key} fell from {old:.2f} to {new:.2f}" for key, (old, new) in
                            sorted(drops.items())[:MAX_IDS])
            reverted_before = len(self.reverted_edits)
            changes_before = self.reverted_changes
            card, new_ids, changes = self._take_back(new_ids, culprits, before, card, cloud, label, [], changes,
                                                     why=f"check loop: {why}", realism_ids=touched - culprits)
            self.check_loop_edits.extend(self.reverted_edits[reverted_before:])
            self.check_loop_changes += self.reverted_changes - changes_before
            for key, (old, new) in sorted(drops.items()):
                self.check_loop.append({"turn": self.turn, "label": label, "element": key, "before": round(old, 3),
                                        "after": round(new, 3)})
            after = dict(self.realism.scores(self._load()) or {})
            if card is not None and self.pending:  # regressions this take-back repaired are not the AI's fixes
                self.current = card
                self._resolve(by_guard=True)
        self._realism_scores = after
        return card, new_ids, changes

    def _take_back(self, edit_ids: list[str], culprits: set[str], before: Any, card: Any, cloud: Any, label: str,
                   found: list[Regression], changes: int, *, why: str | None = None,
                   realism_ids: set[str] | None = None) -> tuple[Any, list[str], int]:
        """Undo the ops of this turn that touched ``culprits``; the other ops are stored again.  Returns the new
        scorecard, the history edits that stay and their number of element changes.  ``realism_ids``: the kept part
        must not lower the photo realism of these elements either (check loop)."""
        history = self._history()
        records = [history.edit(edit_id) for edit_id in edit_ids]
        ops = [op for record in records for op in (record.get("ops") or [])]
        touches = self._op_touches(ops, self._model, cloud)
        keep = [] if touches is None else [op for op, ids in zip(ops, touches) if not ids & culprits]
        prompt = str(records[0].get("prompt") or "") if records else ""
        why = why if why is not None else "; ".join(item.text() for item in found)
        self._undo(edit_ids, cloud)
        kept_ids: list[str] = []
        kept_changes = 0
        keep_failed = False
        if keep:
            try:
                done = self._store_trial(keep, prompt + " [score guard: kept part of the turn]", culprits, before, cloud,
                                         realism_ids)
                if done is not None:
                    kept_ids, card, kept_changes = [done[0]], done[1], min(changes, done[2])
                    self.added_edits.append(done[0])
                else:
                    keep_failed = True
            except Exception as error:  # noqa: BLE001 - the rest does not apply alone: the whole turn stays undone
                keep_failed = True
                LOGGER.info("score guard: kept ops not re-applied (%s)", type(error).__name__)
        # Rescue: the culprits are the elements of every regression, often more than the real cause.  Each taken-back
        # element (its ops together) is tried again on top of the kept state and stays when it adds no regression.
        groups: dict[str, list[tuple[dict[str, Any], set[str]]]] = {}
        # Ops that cannot be told apart, or a kept part that fails as a whole: every element of the turn is tried alone.
        for op, ids in zip(ops, touches if touches is not None else [_op_target(op) for op in ops]):
            if touches is None or keep_failed or ids & culprits:
                target = op.get("target") if isinstance(op, dict) else None
                key = str(target) if target not in (None, "") else ",".join(sorted(ids)) or f"op {len(groups) + 1}"
                key = next((name for name, group in groups.items() if any(ids and ids is other for _op, other in group)), key)
                groups.setdefault(key, []).append((op, ids))
        rescued_keys: set[str] = set()
        tried = 0
        if len(groups) > 1:  # one group is the blamed element itself: nothing to separate
            for key, group in list(groups.items())[:self.rescue_trials]:
                tried += 1
                group_ids = set().union(*(ids for _op, ids in group))
                if any(item.check_id in ("export.dxf_ifc", "photo.hard_limit")
                       and group_ids.intersection(item.element_ids) for item in found):
                    continue  # A scorecard alone cannot clear an export or depth veto.
                try:
                    done = self._store_trial([op for op, _ids in group], prompt + " [score guard: rescued part]",
                                             culprits - group_ids, before, cloud,
                                             None if realism_ids is None else realism_ids | group_ids)
                except Exception as error:  # noqa: BLE001 - this group does not apply on the kept state: stays undone
                    LOGGER.info("score guard: group %s not re-applied (%s)", key, type(error).__name__)
                    continue
                if done is not None:
                    kept_ids.append(done[0])
                    card, kept_changes = done[1], min(changes, kept_changes + done[2])
                    self.added_edits.append(done[0])
                    rescued_keys.add(key)
        if not kept_ids:
            card = self._rescore() if self.active else None
        self.reverted_changes += max(0, changes - kept_changes)
        rescued_ops = sum(len(groups[key]) for key in rescued_keys)
        left_ids = set().union(*(ids for key, group in groups.items() if key not in rescued_keys for _op, ids in group))
        rescued_ids = set().union(*(ids for key in rescued_keys for _op, ids in groups[key]))
        removed = (culprits - (rescued_ids - left_ids)) if kept_ids else (culprits | self._touched_of(records))
        self.reverted_elements |= removed
        blamed: dict[str, list[str]] = {}
        for item in found:
            for element_id in item.element_ids:
                blamed.setdefault(str(element_id), []).append(item.check_id)
        self._mark_taken_back(removed, blamed, why)
        if kept_ids:
            kept_ops = rescued_ops + (0 if keep_failed else len(keep))
            self._say(f"{label}: took back {len(ops) - kept_ops} of {len(ops)} edit operations (they "
                      f"changed {', '.join(sorted(removed)[:MAX_IDS])}) and kept the rest - {why}")
        else:
            self._say(f"{label}: took back the edits of the turn ({len(ops)} operations) - {why}")
        if tried:
            self._say(f"{label}: rescue tried {tried} of {len(groups)} taken-back element groups, kept "
                      f"{len(rescued_keys)} ({rescued_ops} of {sum(len(group) for group in groups.values())} ops)")
        return card, kept_ids, kept_changes

    def _store_trial(self, ops: list[dict[str, Any]], prompt: str, own: set[str], before: Any, cloud: Any,
                     realism_ids: set[str] | None) -> tuple[str, Any, int] | None:
        """Store ``ops`` on the current model as one history edit and score it.  The edit stays when it adds no
        regression (the elements in ``own`` are not counted as changed by it) and lowers no photo realism of
        ``realism_ids``; else it is undone again.  Returns (edit id, scorecard, number of changes) or None."""
        proposal = self.domain.new_proposal(self._load())
        for op in ops:
            proposal.apply(copy.deepcopy(op), cloud=cloud, replay=True)
        accepted = self._history().accept_with_report(proposal, prompt=prompt[:2000], provider=self.provider,
                                                      model=self.model_name, source=REPORT_SOURCE)
        self._known.add(accepted.edit_id)
        ok = False
        try:
            trial = self._rescore() if self.active else None
            ok = (trial is not None and before is not None
                  and not self._trial_regressions(before, trial, own, proposal.plan)) if self.active else True
            if ok and realism_ids is not None and self.realism is not None:
                ok = not self._realism_drops(dict(self.realism.scores(self._load()) or {}), realism_ids)
        finally:
            if not ok:
                self._undo([accepted.edit_id], cloud)
                if accepted.edit_id in self.reverted_edits:  # never reported: it only lived inside the guard
                    self.reverted_edits.remove(accepted.edit_id)
        if not ok:
            return None
        summary = proposal.summary() if callable(getattr(proposal, "summary", None)) else ops
        return accepted.edit_id, trial, len(summary)

    def _turn_has_veto(self) -> bool:
        return any(row["turn"] == self.turn and row["result"] == "vetoed" for row in self.photo_rows)

    def _trial_regressions(self, before: Any, trial: Any, culprits: set[str], model: Any = None) -> list[Regression]:
        """Regressions of the kept part of a turn: after the acceptance by the photos / the new-element tolerance, and
        without the regressions of this turn that are already open tasks (not worse than when they were noted) - they
        would have stayed with the whole turn too, so they do not cost the kept ops."""
        losses = regressions(before, trial)
        if not self._turn_has_veto() and net_gain(before, trial, losses, before_model=self._model, after_model=model):
            return []
        found = self._filter(losses, self._turn_touched - culprits)[0]
        open_now = {item.check_id: item.after for item in self.pending if item.turn == self.turn}
        return [item for item in found
                if not (item.check_id in open_now and item.after >= open_now[item.check_id] - MIN_DROP)]

    def _still_applied(self, edit_ids: list[str]) -> set[str]:
        """The elements the still active history edits ``edit_ids`` change."""
        try:
            history = self._history()
            records = [history.edit(edit_id) for edit_id in edit_ids]
        except Exception:  # noqa: BLE001 - no history: nothing known to be applied
            return set()
        return self._touched_of([record for record in records if record.get("status") == "active"])

    @staticmethod
    def _touched_of(records: list[dict[str, Any]]) -> set[str]:
        ids = set()
        for record in records:
            ids |= _ids_of_changes(record.get("changes"))
            for op in record.get("ops") or []:
                if isinstance(op, dict) and op.get("target") not in (None, ""):
                    ids.add(str(op["target"]))
        return ids

    # ---------------------------------------------------------------------------------------------- prompts
    def task_text(self) -> str:
        """The mandatory task line for the next turn ("" when no regression is open)."""
        if not self.active or not self.pending:
            return ""
        items = self.pending[:MAX_TASKS_IN_PROMPT]
        more = f" (+{len(self.pending) - len(items)} more)" if len(self.pending) > len(items) else ""
        return ("SCORE GUARD - fix this first, before anything else in this batch: "
                + "; ".join(item.text() for item in items) + more
                + ". Repair it with the tools; a regression still open at the end of the review is taken back together "
                  "with the turn that caused it.")

    def final_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The failing-check rows of the final turn with the open regressions marked as the first task."""
        if not self.active or not self.pending:
            return rows
        result = [dict(row) for row in rows]
        by_id = {row.get("id"): row for row in result}
        for item in self.pending:
            note = (f"REGRESSION in this review (it was {item.before:.2f} before {item.label}; fix this first or that "
                    "turn is taken back): ")
            row = by_id.get(item.check_id)
            if row is None:
                row = {"id": item.check_id, "title_en": item.title, "weight": 1.0, "score": item.after,
                       "details": item.details, "element_ids": list(item.element_ids)}
                result.insert(0, row)
                by_id[item.check_id] = row
            row["details"] = note + str(row.get("details") or "")
        return result

    # ------------------------------------------------------------------------------------------- gate repair
    def _protected(self, record: TurnRecord) -> bool:
        """A turn the end gate does not take back for a guarded value: photo-accepted, or kept by a supported answer."""
        return bool(record.photo_accepted) or record.turn in self.kept_turns

    def gate_findings(self) -> list[dict[str, Any]]:
        """What the end gate would take back now, without changing the model.  One row per open regression (the
        turn that caused it) and per guarded value below the start (the turn(s) the gate would undo or try):
        ``{id, key, kind, check, title, before, after, turns, labels, edits, elements, blamed, details, planned, hard}``.
        Empty when the guard is off or nothing would be taken back."""
        if not self.active:
            return []
        if self.current is None:
            self.current = self._rescore()
        rows: list[dict[str, Any]] = []
        for item in self.pending:
            record = next((turn for turn in self.turns if turn.turn == item.turn and turn.active), None)
            if record is None:
                continue
            hard = item.check_id in GATE_HARD
            if record.turn in self.kept_turns and not hard:
                continue
            if record.photo_accepted and item.check_id not in HARD_CHECKS:
                planned = (f"undo {record.label}, only its photo-accepted part "
                           f"({', '.join(sorted(record.photo_accepted)[:MAX_IDS])}) stays")
            else:
                planned = f"undo {record.label}"
            rows.append({"key": f"regression:{item.check_id}:{item.turn}", "kind": "regression",
                         "check": item.check_id, "title": item.title, "before": round(item.before, 3),
                         "after": round(item.after, 3), "turns": [record.turn], "labels": [record.label],
                         "edits": list(record.edit_ids), "blamed": list(item.element_ids)[:MAX_FINDING_IDS],
                         "elements": sorted(set(item.element_ids) | set(record.element_ids))[:MAX_FINDING_IDS],
                         "details": str(item.details or "")[:200], "planned": planned, "hard": hard})
        for name, value, initial in gate_failures(self.start_card, self.current) if self.current is not None else []:
            key = "total" if name == "end score" else name

            def change(turn: TurnRecord, _key: str = key) -> float:
                return turn.delta if _key == "total" else float(turn.deltas.get(_key, 0.0))

            candidates = sorted((turn for turn in self.turns if turn.active and not self._protected(turn)), key=change)
            if not candidates:
                continue
            lowering = [turn for turn in candidates if change(turn) < -GATE_EPS]
            if lowering:
                chosen = [lowering[0]]
                planned = f"undo {chosen[0].label} (it changed the {name} by {change(chosen[0]):+.1f})"
            else:
                chosen = candidates[:max(1, self.gate_trials)]
                planned = ("trial undos of " + ", ".join(turn.label for turn in chosen[:MAX_IDS])
                           + " (an undo that raises the value is kept)")
            elements: set[str] = set()
            for turn in chosen:
                elements |= turn.element_ids
            rows.append({"key": f"gate:{name}", "kind": "gate", "check": name, "title": f"{name} below the start",
                         "before": round(initial, 2), "after": round(value, 2), "turns": [turn.turn for turn in chosen],
                         "labels": [turn.label for turn in chosen],
                         "edits": [edit_id for turn in chosen for edit_id in turn.edit_ids],
                         "blamed": [], "elements": sorted(elements)[:MAX_FINDING_IDS],
                         "details": f"the {name} may not end below its start", "planned": planned, "hard": False})
        for index, row in enumerate(rows, start=1):
            row["id"] = f"G{index}"
        return rows

    def keep_support(self, finding: dict[str, Any]) -> tuple[bool, str, list[int]]:
        """Does the system measurement support keeping the turn(s) of ``finding``?  Like the acceptance by the
        photos: the image check of the turn's elements (photo realism since the start and / or the depth maps) got
        better and the cloud is thin there; nothing measured got worse and no hard limit is hit.  A hard check is never
        negotiable.  Returns (supported, why, the turns the measurement supports)."""
        if finding.get("hard") or str(finding.get("check")) in GATE_HARD:
            return False, f"{finding.get('check')} is a hard limit (not negotiable)", []
        model = self._load()
        base = self.start_model
        now_realism: dict[str, float] = {}
        if self.realism is not None:
            try:
                now_realism = dict(self.realism.scores(model) or {})
            except Exception as error:  # noqa: BLE001 - measured by the depth maps only
                LOGGER.info("score guard: realism for a keep answer unavailable (%s)", type(error).__name__)
        depth_on = self.depth is not None and bool(getattr(self.depth, "available", False))
        wanted = {str(item) for item in finding.get("elements") or []}
        supported_turns: list[int] = []
        texts: list[str] = []
        for record in self.turns:
            if record.turn not in (finding.get("turns") or []) or not record.active:
                continue
            ids = sorted((record.element_ids & wanted) or record.element_ids)[:MAX_IDS]
            good: list[str] = []
            bad: list[str] = []
            for element_id in ids:
                verdict, why = self._keep_verdict(element_id, now_realism, base, model, depth_on)
                if verdict == "worse":
                    bad.append(f"{element_id}: {why}")
                    continue
                if verdict != "better":
                    texts.append(f"{element_id}: {why}")
                    continue
                views = max([int(row.get("views") or 0) for row in self.photo_rows if row.get("element") == element_id]
                            + [int(self._last_depth_views.get(element_id, 0))])
                thin, how = self._thin_or_unknown(element_id, model, self._cloud, views)
                if self.photo_require_thin and not thin:
                    texts.append(f"{element_id}: {why}, but {how} (the points decide there)")
                    continue
                good.append(f"{element_id}: {why}, {how}")
            vetoes = self._hard_vetoes(set(ids), base, model) if ids else {}
            if bad or vetoes:
                texts.extend(bad + [f"{key}: {value}" for key, value in sorted(vetoes.items())])
                continue
            if good:
                supported_turns.append(record.turn)
                texts = good + texts
        if not supported_turns:
            return False, "; ".join(texts[:MAX_IDS]) or "no system measurement of the turn's elements", []
        return True, "; ".join(texts[:MAX_IDS]), supported_turns

    def _keep_verdict(self, element_id: str, now_realism: dict[str, float], base: Any, model: Any,
                      depth_on: bool) -> tuple[str, str]:
        """(better | worse | same | unmeasured, why) of one element between the start and now (photo realism, depth)."""
        verdict, why = "unmeasured", "no photo / depth measurement of it"
        old, new = self._start_realism.get(element_id), now_realism.get(element_id)
        if old is not None and new is not None:
            if new - old > self.photo_min_gain:
                verdict, why = "better", f"photo realism {old:.2f} -> {new:.2f}"
            elif old - new > self.realism_drop:
                return "worse", f"photo realism {old:.2f} -> {new:.2f}"
            else:
                verdict, why = "same", f"photo realism {old:.2f} -> {new:.2f}"
        elif new is not None:
            verdict = "better" if new >= self.photo_added_min else "same"
            why = f"photo realism of the new element {new:.2f}"
        if depth_on:
            try:
                depth = self.depth.compare(base, model, element_id)
            except Exception as error:  # noqa: BLE001 - judged without the depth maps
                LOGGER.info("score guard: depth for a keep answer failed (%s)", type(error).__name__)
                depth = None
            if depth is not None:
                self._last_depth_views[element_id] = int(depth.get("views") or 0)
                if depth.get("verdict") == "worse":
                    return "worse", f"{depth.get('why')}; {why}"
                if depth.get("verdict") == "better":
                    verdict, why = "better", f"{depth.get('why')} ({why})"
        return verdict, why

    def keep(self, turns: list[int], reason: str, measured: str) -> None:
        """The end gate keeps these turns (a keep answer the system measurement supports)."""
        for turn in turns:
            self.kept_turns[int(turn)] = f"{reason[:160]} | measured: {measured[:200]}"
        labels = [record.label for record in self.turns if record.turn in turns]
        self._say(f"gate repair: {', '.join(labels) or turns} kept - the model's reason ({reason[:120]}) is supported "
                  f"by the measurement ({measured[:200]})")

    def gate_repair_report(self) -> dict[str, Any]:
        """The ``gate_repair`` block of the report, with the final outcome of every finding after the end rules
        (``fixed`` | ``kept`` | ``undone`` | ``stays``) and its counters."""
        state = self.gate_repair
        if not isinstance(state, dict):
            return {}
        out = {key: value for key, value in state.items() if key != "findings"}
        rows = []
        active = {record.turn for record in self.turns if record.active}
        for row in state.get("findings") or []:
            row = dict(row)
            if row.get("outcome") not in ("fixed", "kept"):
                row["note"] = row.get("outcome", "")
                turns = list(row.get("turns") or [])
                row["outcome"] = "undone" if any(turn not in active for turn in turns) else "stays"
            rows.append(row)
        out["findings"] = rows
        for name in ("fixed", "kept", "undone"):
            out[name] = sum(1 for row in rows if row["outcome"] == name)
        return out

    # ------------------------------------------------------------------------------------------------ finish
    def finalize(self) -> None:
        """End rules: open regressions are taken back, and the score may not end below the start."""
        for step in ((self._finalize,) if self.active else ()) + (self._recheck_visible,):
            try:
                step()
            except Exception as error:  # noqa: BLE001 - the guard never breaks the review
                LOGGER.warning("score guard: end rules not applied (%s)", type(error).__name__, exc_info=True)

    def _undo_turn(self, record: TurnRecord, why: str, reason: str = "", *, blamed: set[str] | None = None,
                   sort_out: bool = True) -> None:
        """Take one turn back; its element groups that cost nothing on their own are applied again (once per turn)."""
        ops: list[dict[str, Any]] = []
        if sort_out and not record.sorted_out and self.rescue_trials > 0:
            try:
                ops, prompt = self._record_ops(record)
            except Exception as error:  # noqa: BLE001 - no history record: the turn is undone as a whole
                LOGGER.info("score guard: ops of %s unreadable (%s)", record.label, type(error).__name__)
        first = len(self.reverted_edits)
        self._undo(record.edit_ids, None)
        record.active = False
        self.reverted_changes += record.changes
        self.reverted_elements |= record.element_ids
        self._mark_taken_back(set(record.element_ids) | set(record.photo_accepted), {}, f"end rule: {why}",
                              turn=record.turn)
        self._note_end_undo(record, self.reverted_edits[first:], reason or f"end gate: {why}")
        self._say(f"{record.label} taken back at the end ({why})")
        if ops:
            self._keep_good_groups(record, ops, prompt, blamed or set())

    def _keep_good_groups(self, record: TurnRecord, ops: list[dict[str, Any]], prompt: str, blamed: set[str]) -> None:
        """After an end take-back: try the turn's element groups again (halving a failing set) and keep every one that
        costs no check and no guarded value against the model without the turn."""
        record.sorted_out = True
        all_changes = max(len(ops), record.changes)
        groups: dict[str, list[dict[str, Any]]] = {}
        names = [",".join(sorted(_op_target(op))) or f"op {index + 1}" for index, op in enumerate(ops)]
        for bundle in self._bundles(ops, names):
            key = next((names[index] for index in bundle if names[index] in blamed), names[bundle[0]])
            groups[key] = [ops[index] for index in bundle]
        clean = self._rescore()
        photo_part = record.active  # the photo-accepted ops are already applied again: these are the others
        if clean is None or len(groups) < (1 if photo_part else 2):  # a single group is the cause itself
            return
        good, bad, runs = [], {key: "blamed by the check" for key in groups if key in blamed}, 0
        edits, changes, card = [], 0, clean

        def try_out(keys: list[str]) -> None:
            nonlocal runs, changes, card
            if not keys:
                return
            if runs >= self.rescue_trials:
                bad.update((key, "not tried any more (scorecard budget)") for key in keys)
                return
            runs += 1
            edit_id = self._reapply([op for key in keys for op in groups[key]], prompt, "good part of the turn")
            why = "does not apply on its own"
            if edit_id is not None:
                trial = self._rescore()
                lost = [] if trial is None else regressions(clean, trial)
                lower = [] if trial is None else gate_failures(clean, trial, tolerance=GATE_EPS)
                cut = _cut_hard(trial) - _cut_hard(clean)
                if trial is not None and not lost and not lower and not cut:
                    good.extend(keys)
                    edits.append(edit_id)
                    card = trial
                    return
                why = ("; ".join(item.text() for item in lost[:2])
                       or "; ".join(f"{name} {before:.1f} -> {after:.1f}" for name, after, before in lower)
                       or (f"not evaluated (time limit): {', '.join(sorted(cut))}" if cut else "no score"))
                self._undo([edit_id], None)
                if edit_id in self.reverted_edits:  # never reported: it only lived inside the guard
                    self.added_edits.remove(edit_id)
                    self.reverted_edits.remove(edit_id)
            if len(keys) == 1:
                bad[keys[0]] = why
                return
            half = len(keys) // 2
            try_out(keys[:half])
            try_out(keys[half:])

        try_out([key for key in groups if key not in bad])
        if edits:
            kept = set().union(*(_op_target(op) for key in good for op in groups[key]))
            share = max(1, round(all_changes * sum(len(groups[key]) for key in good) / len(ops)))
            pairs = {name: paired_scores(clean, card, name) for name in HEADLINES}
            total = paired_scores(clean, card)
            before = (record.edit_ids, record.element_ids, record.changes) if photo_part else ([], set(), 0)
            record.edit_ids, record.element_ids, record.active = [*before[0], *edits], before[1] | kept, True
            record.changes = before[2] + share
            record.delta = 0.0 if total is None else total[1] - total[0]
            record.deltas = {name: pair[1] - pair[0] for name, pair in pairs.items() if pair is not None}
            record.photo_accepted &= record.element_ids
            self.reverted_changes = max(0, self.reverted_changes - share)
            for row in self.photo_rows:
                if row["turn"] == record.turn and row["element"] in kept:
                    row["taken_back"] = False
        self._say(f"{record.label}: element by element - kept {', '.join(good) or 'nothing'}; taken back "
                  + ("; ".join(f"{key} ({why})" for key, why in bad.items()) or "nothing"))

    def _note_end_undo(self, record: TurnRecord, edit_ids: list[str], reason: str) -> None:
        """One ``end_gate_undone`` row per history edit the end rules took back; the reason is also stored on the
        edit record in edits.json (``end_gate_reason``), so the state before the end gate can be rebuilt."""
        history = None
        try:
            history = self._history()
        except Exception as error:  # noqa: BLE001 - the report row stands without the annotation
            LOGGER.info("score guard: history for the end-gate reason unavailable (%s)", type(error).__name__)
        for edit_id in edit_ids:
            self.end_gate_undone.append({"edit_id": str(edit_id), "turn": int(record.turn), "label": record.label,
                                         "elements": sorted(record.element_ids)[:40], "reason": reason[:300]})
            if history is None:
                continue
            try:
                history.annotate(str(edit_id), end_gate_reason=reason[:300])
            except Exception as error:  # noqa: BLE001 - the report row stands without the annotation
                LOGGER.info("score guard: end-gate reason of %s not stored (%s)", edit_id, type(error).__name__)

    def _record_ops(self, record: TurnRecord) -> tuple[list[dict[str, Any]], str]:
        """The ops of a turn's still active history edits and the prompt of its first edit."""
        history = self._history()
        records = [history.edit(edit_id) for edit_id in record.edit_ids]
        records = [item for item in records if item.get("status") == "active"]
        ops = [op for item in records for op in (item.get("ops") or [])]
        return ops, (str(records[0].get("prompt") or "") if records else "")

    def _reapply(self, ops: list[dict[str, Any]], prompt: str, note: str) -> str | None:
        """Store ``ops`` again on the current model as one history edit (None when they no longer apply)."""
        if not ops:
            return None
        try:
            proposal = self.domain.new_proposal(self._load())
            for op in ops:
                proposal.apply(copy.deepcopy(op), cloud=None, replay=True)
            if callable(getattr(proposal, "summary", None)) and not proposal.summary():
                return None
            accepted = self._history().accept_with_report(
                proposal, prompt=(prompt + f" [score guard: {note}]")[:2000], provider=self.provider,
                model=self.model_name, source=REPORT_SOURCE)
        except Exception as error:  # noqa: BLE001 - the ops do not apply on the model as it is now
            LOGGER.info("score guard: ops not re-applied (%s)", type(error).__name__)
            return None
        self._known.add(accepted.edit_id)
        self.added_edits.append(accepted.edit_id)
        return accepted.edit_id

    def _bundles(self, ops: list[dict[str, Any]], names: list[str] | None = None) -> list[list[int]]:
        """The ops that only stand together (a deletion and the element that replaces it); the same ``names`` join too."""
        from samcloud.assistant.visible_guard import bundles

        links = None
        if getattr(self.domain, "protect_visible", False):
            proposal = self.domain.new_proposal(self._load())
            try:
                for op in ops:
                    proposal.apply(copy.deepcopy(op), cloud=self._cloud, replay=True)
            except Exception as error:  # noqa: BLE001 - the later ops are refused on their own when they do not apply
                LOGGER.info("score guard: ops not replayable for their links (%s)", type(error).__name__)
            links = getattr(proposal, "visible_links", None)
        return bundles(ops, links, names)

    def _recheck_visible(self) -> None:
        """A deletion that was allowed for its replacement goes back when the replacement was taken back."""
        from samcloud.assistant.visible_guard import unexplained_edits

        if not self.reverted_edits or self.start_model is None or not getattr(self.domain, "protect_visible", False):
            return
        for _round in range(len(self.turns) + 1):
            records = [row for row in self._history().edits()  # the history has set such an edit aside (stale) already
                       if row.get("status") in ("active", "stale") and str(row.get("id")) not in self._start_ids]
            bad = unexplained_edits(self.domain.new_proposal(self.start_model), records)
            if not bad:
                return
            for edit_id in reversed(bad):
                why = "it takes away what the scan shows, and its replacement was taken back"
                record = next((turn for turn in self.turns if turn.active and edit_id in turn.edit_ids), None)
                if record is not None:
                    self._undo_turn(record, why, f"visible in the scan: {why}")
                else:
                    self._undo([edit_id], None)
                    self._say(f"edit {edit_id} taken back at the end ({why})")
            self.current = self._rescore()

    def _undo_turn_keep_photos(self, record: TurnRecord, item: Regression) -> bool:
        """End rule for an open regression of a turn with photo-accepted elements: the turn is undone and only
        the ops of the photo-accepted elements are applied again (a point check never takes them back, see the module
        doc).  True when the photo part stays."""
        ops, prompt = self._record_ops(record)
        from samcloud.assistant.edit_evidence import op_elements

        good = [bool(op_elements(op)) and op_elements(op) <= set(record.photo_accepted) for op in ops]
        keep = [ops[index] for bundle in self._bundles(ops) if all(good[index] for index in bundle) for index in bundle]
        self._undo_turn(record, f"open regression: {item.text()}", _regression_reason(item), sort_out=False)
        edit_id = self._reapply(keep, prompt, "the photo-accepted part of the turn")
        if edit_id is None:
            return False
        record.edit_ids = [edit_id]
        record.element_ids = set(record.photo_accepted)
        record.active = True
        kept = min(record.changes, len(record.photo_accepted))
        self.reverted_changes = max(0, self.reverted_changes - kept)
        record.changes = kept
        for row in self.photo_rows:
            if row["turn"] == record.turn and row["element"] in record.photo_accepted:
                row["taken_back"] = False
                row["result"], row["check"] = "accepted", ""
        self._say(f"{record.label}: the photo-accepted part ({', '.join(sorted(record.photo_accepted)[:MAX_IDS])}) "
                  f"stays, the rest of the turn is taken back ({item.check_id} is a point check)")
        rest = [op for op in ops if op not in keep]
        if rest and not record.sorted_out and self.rescue_trials > 0:
            self._keep_good_groups(record, rest, prompt, set(item.element_ids))
        return True

    def _value(self, card: Any, name: str) -> float | None:
        pair = paired_scores(self.start_card, card, None if name == "end score" else name)
        return None if pair is None else float(pair[1])

    def _trial_undo(self, record: TurnRecord, name: str, value: float, initial: float | None = None) -> bool:
        """Undo one turn and keep the undo only when it raises the gate value ``name``; else store its ops again.
        True when the model changed (the turn stays undone)."""
        ops, prompt = self._record_ops(record)
        first = len(self.reverted_edits)
        self._undo(record.edit_ids, None)
        undone_now = list(self.reverted_edits[first:])
        start_text = "" if initial is None else f"{initial:.1f} -> "
        trial = self._rescore()
        now = None if trial is None else self._value(trial, name)
        if now is not None and now > value + 1e-6:
            record.active = False
            self.reverted_changes += record.changes
            self.reverted_elements |= record.element_ids
            self._mark_taken_back(set(record.element_ids) | set(record.photo_accepted), {},
                                  f"end gate: {name} {value:.1f} -> {now:.1f} without it", turn=record.turn)
            self._note_end_undo(record, undone_now, f"end gate: {name} {start_text}{value:.1f} (trial undo: "
                                                    f"{now:.1f} without it)")
            self._say(f"{record.label} taken back at the end ({name} {value:.1f} below the start; without this turn "
                      f"it is {now:.1f})")
            self.current = trial
            return True
        undone = list(record.edit_ids)
        edit_id = self._reapply(ops, prompt, "applied again: undoing it does not raise the score")
        if edit_id is None:
            record.active = False
            self.reverted_changes += record.changes
            self.reverted_elements |= record.element_ids
            self._mark_taken_back(set(record.element_ids), {}, "end gate: no longer applies", turn=record.turn)
            self._note_end_undo(record, undone_now, f"end gate: {name} {start_text}{value:.1f} (the turn's ops no "
                                                    "longer apply on their own)")
            self._say(f"{record.label} taken back at the end (trial undo; its ops no longer apply on their own)")
            self.current = trial
            return True
        self.redone_edits.extend(undone)
        record.edit_ids = [edit_id]
        self.current = self._rescore()
        self._say(f"{record.label} stays: undoing it would not raise the {name} ({value:.1f} -> "
                  f"{'?' if now is None else f'{now:.1f}'})")
        return False

    def _finalize(self) -> None:
        if self.current is None:
            self.current = self._rescore()
        for item in list(self.pending):
            if item not in self.pending:
                continue  # fixed by taking back an earlier regression's turn
            record = next((turn for turn in self.turns if turn.turn == item.turn and turn.active), None)
            unknown = _unfinished(self.current, item.check_id)
            if unknown:
                self._say(f"{item.check_id}: not evaluated at the end (time limit), so nothing disproves the regression of {item.label}")
            if record is None:
                self._say(f"{item.check_id}: the regression of {item.label} stays open (that turn is no longer applied)")
                continue
            if record.turn in self.kept_turns and item.check_id not in GATE_HARD:  # A supported keep answer
                self._say(f"{item.check_id}: {item.label} stays (kept in the gate repair: "
                          f"{self.kept_turns[record.turn][:160]})")
                continue
            record.sorted_out = record.sorted_out or unknown  # the check could not tell the good groups from the bad one
            if record.photo_accepted and item.check_id not in HARD_CHECKS:
                self._undo_turn_keep_photos(record, item)
            else:
                # an export mismatch is not in the scorecard: nothing could tell the good groups from the bad one
                self._undo_turn(record, f"open regression: {item.text()}", _regression_reason(item),
                                blamed=set(item.element_ids), sort_out=item.check_id != "export.dxf_ifc")
            self.current = self._rescore()
            self._resolve(by_guard=True)
        start = guard_score(self.start_card)
        now = guard_score(self.current)
        if start is None or now is None:
            return
        failures = gate_failures(self.start_card, self.current)
        trials = self.gate_trials
        tried: set[int] = set()
        while failures:
            name, value, initial = failures[0]
            key = "total" if name == "end score" else name

            def change(turn: TurnRecord) -> float:
                return turn.delta if key == "total" else float(turn.deltas.get(key, 0.0))

            protected = [turn for turn in self.turns if turn.active and self._protected(turn)]
            candidates = sorted((turn for turn in self.turns if turn.active and not self._protected(turn)), key=change)
            if not candidates and protected:
                self._say(f"the {name} {value:.1f} is below the start {initial:.1f}; the turns left are confirmed by "
                          "their photos or kept by a measured gate-repair answer ("
                          + ", ".join(turn.label for turn in protected[:MAX_IDS]) + ") and stay")
                break
            if not candidates:
                self._say(f"the {name} {value:.1f} is below the start {initial:.1f}, but no turn of this review is left "
                          "to take back")
                break
            lowering = [turn for turn in candidates if change(turn) < -GATE_EPS]
            if lowering:
                worst = lowering[0]
                self._undo_turn(worst, f"{name} {value:.1f} below the start {initial:.1f}; this turn changed it by "
                                       f"{change(worst):+.1f}", f"end gate: {name} {initial:.1f} -> {value:.1f}")
                self.current = self._rescore()
            else:
                # No turn lowered it on its own (how the turns interact): undo one at a time, keep only an undo
                # that raises the value (before: every remaining turn was undone, also the ones that raised it)
                changed = False
                for turn in candidates:
                    if trials <= 0:
                        break
                    if id(turn) in tried:
                        continue
                    tried.add(id(turn))
                    trials -= 1
                    if self._trial_undo(turn, name, value, initial):
                        changed = True
                        break
                if not changed:  # no trial helped: as before (the score never ends below the start)
                    worst = next((turn for turn in candidates if turn.active), None)
                    if worst is None:
                        break
                    self._undo_turn(worst, f"{name} {value:.1f} below the start {initial:.1f}; this turn changed it by "
                                           f"{change(worst):+.1f}", f"end gate: {name} {initial:.1f} -> {value:.1f}")
                    self.current = self._rescore()
            if self.current is None:
                break
            failures = gate_failures(self.start_card, self.current)
        now = guard_score(self.current) if self.current is not None else now
        now = 0.0 if now is None else now
        if self.pending:
            self._say("still open at the end: " + "; ".join(item.text() for item in self.pending))
        replaced = f" ({len(self.added_edits)} replaced by their kept part)" if self.added_edits else ""
        # Paired values (checks judged at the start AND at the end), the same numbers the end gate decides on
        pairs = {name: paired_scores(self.start_card, self.current, name) for name in HEADLINES}
        heads = ", ".join(f"{name} {pair[0]:.1f} -> {pair[1]:.1f}" for name, pair in pairs.items() if pair is not None)
        taken = len([item for item in self.reverted_edits if item not in self.redone_edits])
        self.end_summary = paired_summary(self.start_card, self.current)
        cut = sorted({*(getattr(self.start_card, "incomplete", None) or []), *(getattr(self.current, "incomplete", None) or [])})
        if cut:
            self._say(f"score incomplete (time limit), not compared: {', '.join(cut)}")
        self._say(f"end score: {paired_text(self.start_card, self.current)}; unpaired end {now:.1f} (start {start:.1f}); "
                  f"{taken} history edits taken back{replaced}, {len(self.resolved)} regressions fixed by the AI, "
                  f"scorecards {self.seconds:.1f} s" + (f"; {heads}" if heads else ""))

    def apply_to_report(self, report: Any) -> None:
        """Counters of the review report after the guard took edits back (and the guard lines in its notes)."""
        if hasattr(report, "check_loop_rollbacks"):
            report.check_loop_rollbacks = len(self.check_loop_edits)
            report.check_loop = list(self.check_loop)
        if hasattr(report, "score_incomplete"):
            report.score_incomplete = sorted({str(item) for card in (self.start_card, self.current)
                                              for item in getattr(card, "incomplete", None) or []})
        if hasattr(report, "photo_accepted"):
            rows = [dict(row) for row in self.photo_rows]
            report.photo_accepted = [row for row in rows if row["result"] == "accepted"]
            report.photo_vetoed = [row for row in rows if row["result"] == "vetoed"]
            if hasattr(report, "photo_not_checked"):
                report.photo_not_checked = [row for row in rows if row["result"] == "not_checked"]
            if hasattr(report, "photo_review"):
                report.photo_review = rows
        if hasattr(report, "depth_evidence"):
            report.depth_evidence = self.depth_report()
        if hasattr(report, "end_gate_undone"):  # Every end-gate take-back (to rebuild the state before the gate)
            report.end_gate_undone = [dict(row) for row in self.end_gate_undone]
        if hasattr(report, "gate_repair"):  # The repair rounds before the end gate
            report.gate_repair = self.gate_repair_report()
        if hasattr(report, "dxf_ifc_consistency") and self.consistency and self.kind in ("indoor", "outdoor"):
            try:  # The export of the final model against the plan (in memory; the files follow the re-export)
                from samcloud.assistant.export_consistency import EXPORTER_NOTES

                final = self._consistency_result(self._load())
                if final is None:
                    raise ValueError("no model")
                final["taken_back"] = list(self.consistency_rows)
                if final["mismatches"]:
                    final["exporter_notes"] = {key: value for key, value in EXPORTER_NOTES.items()
                                               if any(key.endswith(str(row.get("what"))) for row in final["mismatches"])}
                report.dxf_ifc_consistency = {"ok": final["ok"], "model": final, "mismatches": final["mismatches"]}
            except Exception as error:  # noqa: BLE001 - the report stands without it
                LOGGER.info("score guard: DXF/IFC consistency of the final model failed (%s)", type(error).__name__)
        if not self.active and not self.checking_realism:
            return
        try:
            notes = list(getattr(report, "notes", None) or [])
            notes.extend(line for line in self.events if line not in notes)
            report.notes = notes
            if not self.reverted_edits and not self.added_edits:
                return
            reverted = set(self.reverted_edits)
            ids = [item for item in (getattr(report, "edit_ids", None) or []) if item not in reverted]
            report.edit_ids = ids + [item for item in self.added_edits if item not in ids and item not in reverted]
            report.applied_edits = max(0, int(report.applied_edits or 0) - int(self.reverted_changes))
            counters = {"geometry_fixed": 0, "type_changed": 0, "deleted": 0, "added": 0, "doubtful": 0}
            # an element a later (or kept) edit of this review still changes is not "taken back" (e.g. a wall moved
            # with a turn that was undone and deleted by a turn that stays)
            still = self._still_applied(report.edit_ids)
            for entry in getattr(report, "elements", None) or []:
                if entry.get("id") in self.reverted_elements and entry.get("id") not in still and entry.get("action") in (
                        "geometry_fixed", "type_changed", "deleted", "added"):
                    entry["action"] = "checked"
                    entry["type_after"] = entry.get("type_before", "")
                    entry["reason"] = ("score guard: change taken back - " + str(entry.get("reason") or ""))[:240]
                if entry.get("action") in counters:
                    counters[entry["action"]] += 1
            if getattr(report, "elements", None):
                for key, value in counters.items():
                    setattr(report, key, value)
            if report.status == "ok" and report.applied_edits == 0 and not report.reason:
                report.status = "no_changes"
        except Exception as error:  # noqa: BLE001 - the report stands without the correction
            LOGGER.warning("score guard: report not corrected (%s)", type(error).__name__)


__all__ = ["paired_summary", "paired_text", "FILE_CHECKS", "GATE_HARD", "HARD_CHECKS", "HEADLINES", "MIN_DROP", "PHOTO_CHECKS", "Regression", "ScoreGuard", "TurnRecord", "gate_failures", "gate_ok",
           "guard_headlines", "guard_score", "paired_scores", "regressions", "turn_element_ids"]
