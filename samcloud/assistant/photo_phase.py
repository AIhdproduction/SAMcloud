# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""System-led photo phase of the indoor AI review: SAMcloud proposes the photo edits itself.

The live runs of 2026-12-06 (local 27B model) showed that a model does not pick the photo edit tools on its own
(``refit_wall_from_photos`` / ``add_opening`` / ``cloud_quality`` never called, ``fit_furniture_from_photos`` once), so
the acceptance by the photos of the score guard never got an edit to judge.  This phase does not rely on the model's
choice of tools:

1. **Candidates** (system calls, never counted against a turn's tool budget, :attr:`PhotoPhase.system_calls`):

   * every item of the ``indoor.missing_furniture`` work list: the photo measurement of its kind in its box
     (:func:`samcloud.assistant.review_tools_photo.photo_evidence_for`, the code of the ``photo_evidence`` tool) ->
     a ``fit_furniture_from_photos`` op with the measured ``evidence_id`` and views;
   * walls where the cloud is thin (:func:`samcloud.assistant.cloud_quality.wall_quality`) or whose photo realism is
     below ``review_photo_phase_wall_realism``: the photo-edge consensus of the wall -> a ``refit_wall_from_photos`` op.

2. **Image check before / after** of every candidate (the element's photo realism, the measure of ``rerender_check``
   and of the score guard's acceptance): the op is applied on a copy of the model, measured, and the measured state is
   put back.  An op its own limits refuse (dense cloud, window coverage ...) is dropped here already.
3. **The model decides**: the candidates go on top of the inventory turn as a short list with one answer line each
   (``P1 yes`` / ``P1 no: why`` / ``P1 adjust`` = make the edit yourself with the evidence id).
4. **Applied through the same gates**: a ``yes`` and (setting ``review_photo_phase_auto``, default on) an unanswered
   candidate is applied as its own system turn: the same proposal, QA gate, edit history and score guard (photo
   acceptance, hard vetoes, check loop) as any edit of the model.  A candidate the model rejected, made itself, or that
   is no longer missing after the model's turn is not applied.

Pure orchestration with injected functions (measurement, cloud quality, realism, trial apply): no I/O of its own.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

LOGGER = logging.getLogger(__name__)

MAX_FURNITURE = 8
MAX_WALLS = 4
WALL_REALISM_POOR = 0.6
BOX_MARGIN_M = 0.15
WALL_ATTEMPTS_FACTOR = 3  # walls measured at most per wall candidate wanted
ANSWERS = {"yes": "yes", "ja": "yes", "ok": "yes", "accept": "yes", "no": "no", "nein": "no", "reject": "no",
           "adjust": "adjust", "anpassen": "adjust"}
_ANSWER = re.compile(r"^[ \t>*\-]*\**(P\d+)\**[ \t]*[:=.)\-]?[ \t]*(yes|ja|ok|accept|no|nein|reject|adjust|anpassen)\b"
                     r"[ \t:,\-]*(.*)$", re.IGNORECASE | re.MULTILINE)


@dataclass
class Candidate:
    """One photo edit SAMcloud measured (``op`` is a stored-op dict: ``{"op", "target", "params"}``)."""

    cid: str
    kind: str  # furniture | wall
    element: str  # the missing instance (instance-78) or the wall (W012)
    label: str
    op: dict[str, Any]
    evidence_id: str
    views: int
    cloud: str  # thin | dense | unknown
    geometry: dict[str, Any] = field(default_factory=dict)
    before: float | None = None  # image check of the element before (None: a new element)
    after: float | None = None  # image check after (on a copy of the model)
    answer: str = ""  # yes | no | adjust | "" (no answer)
    status: str = "proposed"  # proposed | applied | refused | rejected | handled | skipped
    note: str = ""
    guard: dict[str, Any] = field(default_factory=dict)  # the score guard's ledger row after the system turn
    # Depth evidence of the element before / after on the copy (samcloud.assistant.review_depth.compare) and the
    # depth refinement of a photo furniture box ({"shift_m", "top_delta_m", "before", "after", "views"})
    depth: dict[str, Any] = field(default_factory=dict)
    depth_refined: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        """The compact prompt line of the candidate."""
        check = ("image check " + ("-" if self.before is None else f"{self.before:.2f}") + " -> "
                 + ("-" if self.after is None else f"{self.after:.2f}"))
        if self.kind == "furniture":
            centre = self.geometry.get("center_m") or ["?", "?"]
            size = self.geometry.get("size_m") or ["?", "?"]
            z = self.geometry.get("z_m") or ["?", "?"]
            where = f"{_num(size[0])}x{_num(size[1])} m, h {_num(z[0])}-{_num(z[1])} m at ({_num(centre[0])}, {_num(centre[1])})"
            what = f"add {self.label} ({self.element}) {where}"
        elif self.kind == "outdoor":
            what = (f"{self.op.get('op')} {self.element} " + ", ".join(
                f"{key} {_num(value)}" for key, value in sorted((self.op.get("params") or {}).items()))
                    + f" ({self.geometry.get('measure', 'photo')} offset {_num(self.geometry.get('magnitude_m'))} m)")
        else:
            what = f"move wall {self.element} {float(self.geometry.get('offset_m') or 0.0):+.2f} m onto the photo edges"
        return (f"{self.cid} {what}; {self.views} photo views; cloud {self.cloud}; {check}; {self.depth_text()}; "
                f"evidence {self.evidence_id}")

    def depth_text(self) -> str:
        """``depth 0.42 -> 0.81 (3 views)`` / ``depth unavailable`` (the depth evidence as numbers)."""
        row = self.depth or {}
        if not row or row.get("verdict") in ("unavailable", None):
            return "depth unavailable"
        if row.get("verdict") == "unmeasured" and row.get("after") is None:
            return "depth not measured"
        old, new = row.get("before"), row.get("after")
        text = ("depth " + ("-" if old is None else f"{float(old):.2f}") + " -> "
                + ("-" if new is None else f"{float(new):.2f}") + f" ({int(row.get('views') or 0)} views)")
        if self.depth_refined:
            dx, dy = self.depth_refined.get("shift_m") or [0.0, 0.0]
            text += f", box refined {float(dx):+.2f}/{float(dy):+.2f} m"
        return text

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["line"] = self.line()
        return data


def _num(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _int(value: Any, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number >= 0 else default


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_answers(reply: str) -> dict[str, tuple[str, str]]:
    """``{"P1": ("yes" | "no" | "adjust", note)}`` of the answer lines in the model's reply (the last answer wins)."""
    found: dict[str, tuple[str, str]] = {}
    for match in _ANSWER.finditer(str(reply or "")):
        cid = match.group(1).upper()
        found[cid] = (ANSWERS[match.group(2).lower()], match.group(3).strip()[:200])
    return found


class PhotoPhase:
    """The candidates of one review (see the module doc).

    ``measure(arguments)`` -> a ``photo_evidence`` measurement (``{"ok", "id", "views", "cloud", ...}``);
    ``wall_thin(plan, wall_id)`` -> thin cloud at the wall (None = unknown); ``realism.scores(plan)`` -> per-element
    photo realism (it also sets the measured state to ``plan``); ``apply_trial(plan, op)`` -> ``(plan after, new element
    ids)``, raises when the op does not apply."""

    def __init__(self, plan: Any, *, measure: Callable[[dict[str, Any]], dict[str, Any]],
                 wall_thin: Callable[[Any, str], bool | None] | None = None, realism: Any = None,
                 apply_trial: Callable[[Any, dict[str, Any]], tuple[Any, list[str]]] | None = None,
                 settings: Any = None, depth: Any = None) -> None:
        self.plan = plan
        self.depth = depth  # samcloud.assistant.review_depth.DepthJudge (None / unavailable: image check only)
        self.depth_refine = bool(getattr(settings, "review_depth_refine", True))
        self.measure = measure
        self.wall_thin = wall_thin
        self.realism = realism
        self.apply_trial = apply_trial
        self.auto = bool(getattr(settings, "review_photo_phase_auto", True))
        self.max_furniture = _int(getattr(settings, "review_photo_phase_max_furniture", MAX_FURNITURE), MAX_FURNITURE)
        self.max_walls = _int(getattr(settings, "review_photo_phase_max_walls", MAX_WALLS), MAX_WALLS)
        self.wall_realism = _float(getattr(settings, "review_photo_phase_wall_realism", WALL_REALISM_POOR),
                                   WALL_REALISM_POOR)
        self.candidates: list[Candidate] = []
        self.skipped: list[dict[str, Any]] = []  # measured, but no candidate (with the reason)
        self.system_calls = {"photo_evidence": 0, "image_check": 0, "cloud_quality": 0, "depth_check": 0}
        self._before: dict[str, float] = {}

    # ------------------------------------------------------------------------------------------------ helpers
    def _scores(self, plan: Any) -> dict[str, float]:
        if self.realism is None:
            return {}
        self.system_calls["image_check"] += 1
        try:
            return dict(self.realism.scores(plan) or {})
        except Exception as error:  # noqa: BLE001 - no image check: the candidate goes without it
            LOGGER.info("photo phase: image check failed (%s)", type(error).__name__)
            return {}

    def _measure(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.system_calls["photo_evidence"] += 1
        try:
            return dict(self.measure(dict(arguments)) or {})
        except Exception as error:  # noqa: BLE001 - one measurement never stops the phase
            return {"ok": False, "reason": f"measurement failed ({type(error).__name__})"}

    def _next_id(self) -> str:
        return f"P{len(self.candidates) + 1}"

    @staticmethod
    def _cloud(evidence: dict[str, Any]) -> str:
        quality = evidence.get("cloud")
        if isinstance(quality, dict) and "thin" in quality:
            return "thin" if quality.get("thin") else "dense"
        return "unknown"

    # ---------------------------------------------------------------------------------------------- candidates
    def furniture_candidates(self, missing: Iterable[dict[str, Any]]) -> list[Candidate]:
        """A ``fit_furniture_from_photos`` candidate for every missing furniture instance the photos show."""
        from samcloud.assistant.evidence import resolve_kind

        found: list[Candidate] = []
        for item in list(missing or []):
            if len(found) >= self.max_furniture:
                break
            element = str(item.get("id") or "")
            label = str(item.get("label") or "object")
            spec = resolve_kind(label)
            box = item.get("bbox") if isinstance(item.get("bbox"), dict) else None
            if spec is None or box is None or not box.get("x") or not box.get("y"):
                self.skipped.append({"element": element, "label": label,
                                     "why": "unknown furniture kind" if spec is None else "no box"})
                continue
            z = list(box.get("z") or [0.0, 2.0])
            search = {"x": [float(box["x"][0]) - BOX_MARGIN_M, float(box["x"][1]) + BOX_MARGIN_M],
                      "y": [float(box["y"][0]) - BOX_MARGIN_M, float(box["y"][1]) + BOX_MARGIN_M],
                      "z": [max(0.0, float(z[0]) - BOX_MARGIN_M), float(z[1]) + BOX_MARGIN_M]}
            evidence = self._measure({"kind": spec.key, "box": search})
            if not evidence.get("ok") or not evidence.get("id"):
                self.skipped.append({"element": element, "label": label,
                                     "why": str(evidence.get("reason") or evidence.get("error") or "not measured")[:200]})
                continue
            views = evidence.get("views")
            count = len(views) if isinstance(views, (list, tuple)) else _int(views, 0)
            candidate = Candidate(
                self._next_id(), "furniture", element, spec.key,
                {"op": "fit_furniture_from_photos", "target": None,
                 "params": {"evidence_id": str(evidence["id"]), "kind": spec.key}},
                str(evidence["id"]), count, self._cloud(evidence),
                {key: evidence.get(key) for key in ("center_m", "size_m", "z_m") if evidence.get(key) is not None})
            self.candidates.append(candidate)
            found.append(candidate)
        return found

    def wall_candidates(self) -> list[Candidate]:
        """A ``refit_wall_from_photos`` candidate for walls in a thin cloud or with a poor image check whose photo
        edges agree on another position."""
        rows: list[tuple[int, float, str]] = []
        for wall in list(getattr(self.plan, "walls", None) or []):
            wall_id = str(getattr(wall, "id", ""))
            thin = None
            if self.wall_thin is not None:
                self.system_calls["cloud_quality"] += 1
                try:
                    thin = self.wall_thin(self.plan, wall_id)
                except Exception as error:  # noqa: BLE001 - unknown cloud quality
                    LOGGER.info("photo phase: cloud quality of %s failed (%s)", wall_id, type(error).__name__)
            realism = self._before.get(wall_id)
            poor = realism is not None and realism < self.wall_realism
            if thin or poor:
                rows.append((0 if thin else 1, realism if realism is not None else 1.0, wall_id))
        found: list[Candidate] = []
        for _rank, _realism, wall_id in sorted(rows)[: max(0, self.max_walls) * WALL_ATTEMPTS_FACTOR]:
            if len(found) >= self.max_walls:
                break
            evidence = self._measure({"kind": "wall", "target": wall_id})
            if not evidence.get("ok") or not evidence.get("id"):
                self.skipped.append({"element": wall_id, "label": "wall",
                                     "why": str(evidence.get("reason") or evidence.get("error") or "not measured")[:200]})
                continue
            candidate = Candidate(
                self._next_id(), "wall", wall_id, "wall",
                {"op": "refit_wall_from_photos", "target": wall_id, "params": {"evidence_id": str(evidence["id"])}},
                str(evidence["id"]), _int(evidence.get("views"), 0), self._cloud(evidence),
                {"offset_m": evidence.get("offset_m"), "source": evidence.get("source")})
            self.candidates.append(candidate)
            found.append(candidate)
        return found

    def _depth_ok(self) -> bool:
        return self.depth is not None and bool(getattr(self.depth, "available", False))

    def _refine(self, candidate: Candidate) -> None:
        """The photo box of a furniture candidate moved / raised to fit the depth maps (a new registered
        measurement; the op uses it).  Nothing changes when the depth maps do not improve the box in >= 2 views."""
        if candidate.kind != "furniture" or not self.depth_refine or not self._depth_ok():
            return
        from samcloud.assistant import photo_evidence
        from samcloud.assistant.review_depth import refine_box, refined_evidence

        evidence = photo_evidence.lookup(candidate.evidence_id)
        if not evidence:
            return
        self.system_calls["depth_check"] += 1
        try:
            refined = refine_box(self.depth.source, self.plan, evidence)
        except Exception as error:  # noqa: BLE001 - the photo box stays
            LOGGER.info("photo phase: depth refinement failed (%s)", type(error).__name__)
            return
        if refined is None:
            return
        identifier = photo_evidence.register(refined_evidence(evidence, refined))
        candidate.op["params"]["evidence_id"] = identifier
        candidate.evidence_id = identifier
        candidate.geometry.update(center_m=refined["center_m"], z_m=refined["z_m"])
        candidate.depth_refined = {key: refined[key] for key in ("shift_m", "top_delta_m", "before", "after", "views")}

    def measure_effect(self, candidate: Candidate) -> None:
        """Image check (and depth evidence) before / after the candidate on a copy of the model (the measured
        state is put back); an op its own limits refuse, or whose depth evidence gets worse, is marked ``refused``."""
        candidate.before = self._before.get(candidate.element) if candidate.kind == "wall" else None
        self._refine(candidate)
        if not self._depth_ok():
            reason = "no depth source" if self.depth is None else str(getattr(self.depth, "status", {}).get("reason"))
            candidate.depth = {"verdict": "unavailable", "why": reason}
        if self.apply_trial is None:
            return
        try:
            trial, new_ids = self.apply_trial(self.plan, candidate.op)
        except Exception as error:  # noqa: BLE001 - EditError of the op's own limits, or a broken op
            candidate.status = "refused"
            candidate.note = str(getattr(error, "message", "") or error)[:240]
            return
        key = candidate.element if candidate.kind == "wall" else next(iter(new_ids or []), None)
        if self._depth_ok() and key is not None:
            self.system_calls["depth_check"] += 1
            before_model = self.plan if candidate.kind == "wall" else None
            candidate.depth = self.depth.compare(before_model, trial, str(key))
            if candidate.depth.get("verdict") == "worse":
                candidate.status = "refused"
                candidate.note = f"depth evidence got worse: {candidate.depth.get('why')}"[:240]
        if self.realism is None:
            return
        after = self._scores(trial)
        self._scores(self.plan)  # the measured state follows the real model again
        candidate.after = after.get(str(key)) if key is not None else None

    def build(self, missing: Iterable[dict[str, Any]]) -> list[Candidate]:
        """All candidates of the phase with their image check (the ones still proposed)."""
        self._before = self._scores(self.plan)
        self.furniture_candidates(missing)
        self.wall_candidates()
        for candidate in self.candidates:
            self.measure_effect(candidate)
        return self.proposed()

    def proposed(self) -> list[Candidate]:
        return [candidate for candidate in self.candidates if candidate.status == "proposed"]

    # --------------------------------------------------------------------------------------------- the model
    def prompt_block(self) -> str:
        """The candidate list for the top of the turn ("" without candidates); short and fixed for a small model."""
        rows = self.proposed()
        if not rows:
            return ""
        tail = ("Without an answer a candidate is applied and judged by the score guard." if self.auto else
                "Without an answer a candidate is dropped.")
        return "\n".join([
            "PHOTO CANDIDATES - SAMcloud measured these in the photos. Answer them FIRST, one line each: "
            "'P1 yes', 'P1 no: <reason>' or 'P1 adjust' (then make the edit yourself with its evidence id). " + tail,
            *(candidate.line() for candidate in rows),
        ])

    def settle(self, reply: str, *, handled_evidence: Iterable[str] = (), handled_targets: Iterable[str] = (),
               still_missing: Iterable[str] | None = None) -> list[Candidate]:
        """Read the model's answers and return the candidates to apply now (``yes``; unanswered / ``adjust`` without an
        own edit when ``auto``).  ``handled_*``: evidence ids / element ids the model's own edits used;
        ``still_missing``: the missing instances after the model's turn (None = unknown)."""
        answers = read_answers(reply)
        evidence_used = {str(item) for item in handled_evidence}
        targets_used = {str(item) for item in handled_targets}
        missing_now = None if still_missing is None else {str(item) for item in still_missing}
        apply: list[Candidate] = []
        for candidate in self.proposed():
            answer, note = answers.get(candidate.cid, ("", ""))
            candidate.answer = answer
            if (candidate.evidence_id and candidate.evidence_id in evidence_used) or (
                    candidate.kind in ("wall", "outdoor") and candidate.element in targets_used):
                candidate.status, candidate.note = "handled", "the model made this edit itself"
            elif candidate.kind == "furniture" and missing_now is not None and candidate.element not in missing_now:
                candidate.status, candidate.note = "handled", "no longer missing after the model's turn"
            elif answer == "no":
                candidate.status, candidate.note = "rejected", note or "rejected by the model"
            elif answer == "yes":
                candidate.note = "accepted by the model"
                apply.append(candidate)
            elif self.auto:
                candidate.note = ("adjust without an own edit: applied as measured" if answer == "adjust" else
                                  "no answer: applied for the score guard")
                apply.append(candidate)
            else:
                candidate.status, candidate.note = "skipped", "no answer (review_photo_phase_auto off)"
        return apply

    # ------------------------------------------------------------------------------------------------- report
    def report(self) -> dict[str, Any]:
        """The ``photo_phase`` block of the review report."""
        counts: dict[str, int] = {}
        for candidate in self.candidates:
            counts[candidate.status] = counts.get(candidate.status, 0) + 1
        guard: dict[str, int] = {}
        for candidate in self.candidates:
            result = str((candidate.guard or {}).get("result") or "")
            if result:
                guard[result] = guard.get(result, 0) + 1
        depth = (self.depth.summary() if self.depth is not None else {"available": False, "reason": "no depth source"})
        return {"candidates": len(self.candidates), "by_status": counts, "by_guard_result": guard, "depth": depth,
                "system_calls": dict(self.system_calls), "rows": [candidate.to_dict() for candidate in self.candidates],
                "skipped": list(self.skipped[:20])}


# ------------------------------------------------------------------------------------------------------ outdoor
MAX_OUTDOOR = 6
OUTDOOR_MIN_OFFSET_M = 0.05
OUTDOOR_MAX_OFFSET_M = 1.5
# outdoor element kind -> how a measured photo offset becomes an edit op (line elements: offset along the left normal
# of the axis, point elements: move by dx / dy)
OUTDOOR_LINE_OPS = {"site_wall": "offset_site_wall", "fence": "offset_fence", "curb": "offset_curb"}
OUTDOOR_POINT_OPS = {"tree": "move_tree", "manhole": "move_manhole"}


class OutdoorPhotoPhase(PhotoPhase):
    """The system-led photo phase of the outdoor review.  Candidates are the site elements whose faces / edges the
    photos measure off the model with a multi-view consensus (``outdoor.photo_depth`` "face 22 cm behind the measured
    surface", ``outdoor.photo_edges`` "edge 57 cm off the photo edge"): walls, fences and curbs get an ``offset_*`` op
    along their axis normal, trees / manholes a ``move_*`` op.  The sign of the photo offset is not trusted: both
    directions are measured on a copy (depth evidence + image check before / after) and only the better one, when it
    improves, becomes a candidate.  ``offsets(model)`` -> ``{element id: {"depth_offset" | "edge_offset":
    {"vector_m", "magnitude_m", "consensus", "agree_views"}}}`` (the photo realism of the model)."""

    def __init__(self, plan: Any, *, offsets: Callable[[Any], dict[str, dict[str, Any]]], realism: Any = None,
                 apply_trial: Callable[[Any, dict[str, Any]], tuple[Any, list[str]]] | None = None,
                 settings: Any = None, depth: Any = None) -> None:
        super().__init__(plan, measure=lambda _arguments: {"ok": False, "reason": "outdoor: offsets only"},
                         realism=realism, apply_trial=apply_trial, settings=settings, depth=depth)
        self.offsets = offsets
        self.max_outdoor = _int(getattr(settings, "review_photo_phase_max_outdoor", MAX_OUTDOOR), MAX_OUTDOOR)

    @staticmethod
    def _kind(element: Any) -> str:
        kind = getattr(element, "kind", "")
        return str(getattr(kind, "value", kind))

    def _ops(self, element: Any, vector: list[float]) -> list[dict[str, Any]]:
        """Both directions of the edit that moves ``element`` by the horizontal part of ``vector``."""
        import numpy as np

        kind = self._kind(element)
        dx, dy = float(vector[0]), float(vector[1])
        if kind in OUTDOOR_LINE_OPS:
            axis = np.asarray(getattr(element.params, "axis", None) or [], dtype=float)
            if axis.ndim != 2 or len(axis) < 2:
                return []
            direction = axis[-1, :2] - axis[0, :2]
            length = float(np.hypot(*direction))
            if length < 1e-6:
                return []
            normal = np.array([-direction[1], direction[0]]) / length
            distance = round(float(np.array([dx, dy]) @ normal), 3)
            if abs(distance) < OUTDOOR_MIN_OFFSET_M:
                return []
            return [{"op": OUTDOOR_LINE_OPS[kind], "target": str(element.id), "params": {"distance_m": sign * distance}}
                    for sign in (1.0, -1.0)]
        if kind in OUTDOOR_POINT_OPS:
            if math.hypot(dx, dy) < OUTDOOR_MIN_OFFSET_M:
                return []
            return [{"op": OUTDOOR_POINT_OPS[kind], "target": str(element.id),
                     "params": {"dx_m": round(sign * dx, 3), "dy_m": round(sign * dy, 3)}} for sign in (1.0, -1.0)]
        return []

    def _trial_value(self, op: dict[str, Any], element_id: str) -> tuple[float, dict[str, Any], float | None] | None:
        """(gain, depth row, realism after) of one op on a copy (None: the op does not apply)."""
        if self.apply_trial is None:
            return None
        try:
            trial, _new = self.apply_trial(self.plan, op)
        except Exception as error:  # noqa: BLE001 - the op's own limits refuse this direction
            LOGGER.info("photo phase: outdoor trial of %s refused (%s)", element_id, type(error).__name__)
            return None
        depth: dict[str, Any] = {}
        gain = 0.0
        if self._depth_ok():
            self.system_calls["depth_check"] += 1
            depth = self.depth.compare(self.plan, trial, element_id)
            if depth.get("after") is not None and depth.get("before") is not None:
                gain += float(depth["after"]) - float(depth["before"])
            if depth.get("verdict") == "worse":
                gain -= 1.0
        after = None
        if self.realism is not None:
            scores = self._scores(trial)
            self._scores(self.plan)  # the measured state follows the real model again
            after = scores.get(element_id)
            before = self._before.get(element_id)
            if after is not None and before is not None:
                gain += float(after) - float(before)
        return gain, depth, after

    def outdoor_candidates(self) -> list[Candidate]:
        """The measured photo offsets of the site elements as candidates (see the class doc)."""
        try:
            measured = dict(self.offsets(self.plan) or {})
        except Exception as error:  # noqa: BLE001 - no photo offsets: no candidates
            LOGGER.info("photo phase: outdoor photo offsets unavailable (%s)", type(error).__name__)
            return []
        rows: list[tuple[float, str, str, dict[str, Any]]] = []
        elements = getattr(self.plan, "elements", {}) or {}
        for element_id, row in measured.items():
            element = elements.get(str(element_id))
            if element is None:
                continue
            for measure in ("depth_offset", "edge_offset"):
                offset = row.get(measure) if isinstance(row, dict) else None
                if not isinstance(offset, dict) or not offset.get("consensus"):
                    continue
                magnitude = float(offset.get("magnitude_m") or 0.0)
                if OUTDOOR_MIN_OFFSET_M <= magnitude <= OUTDOOR_MAX_OFFSET_M:
                    rows.append((-magnitude, str(element_id), measure, offset))
                    break
        found: list[Candidate] = []
        for _neg, element_id, measure, offset in sorted(rows):
            if len(found) >= self.max_outdoor:
                break
            element = elements[element_id]
            ops = self._ops(element, list(offset.get("vector_m") or [0.0, 0.0, 0.0]))
            if not ops:
                self.skipped.append({"element": element_id, "label": self._kind(element),
                                     "why": f"no edit op for a {measure.split('_')[0]} offset of a {self._kind(element)}"})
                continue
            tried = [(self._trial_value(op, element_id), op) for op in ops]
            tried = [(value, op) for value, op in tried if value is not None]
            if not tried:
                self.skipped.append({"element": element_id, "label": self._kind(element),
                                     "why": "the op's own limits refuse both directions"})
                continue
            (gain, depth, after), op = max(tried, key=lambda item: item[0][0])
            if gain <= 0.0:
                self.skipped.append({"element": element_id, "label": self._kind(element),
                                     "why": f"neither direction improves the photo / depth measurement ({gain:+.3f})"})
                continue
            candidate = Candidate(
                self._next_id(), "outdoor", element_id, self._kind(element), op, "", int(offset.get("agree_views") or 0),
                "unknown", {"measure": measure.split("_")[0], "magnitude_m": round(float(offset["magnitude_m"]), 3),
                            "vector_m": [round(float(v), 3) for v in offset.get("vector_m") or []], "gain": round(gain, 3)})
            self.candidates.append(candidate)
            found.append(candidate)
        return found

    def measure_effect(self, candidate: Candidate) -> None:
        """Image check and depth evidence before / after (the element's own key) of an outdoor candidate."""
        if candidate.kind != "outdoor":
            super().measure_effect(candidate)
            return
        candidate.before = self._before.get(candidate.element)
        if not self._depth_ok():
            reason = "no depth source" if self.depth is None else str(getattr(self.depth, "status", {}).get("reason"))
            candidate.depth = {"verdict": "unavailable", "why": reason}
        value = self._trial_value(candidate.op, candidate.element)
        if value is None:
            candidate.status, candidate.note = "refused", "the op does not apply any more"
            return
        _gain, depth, after = value
        if depth:
            candidate.depth = depth
            if depth.get("verdict") == "worse":
                candidate.status = "refused"
                candidate.note = f"depth evidence got worse: {depth.get('why')}"[:240]
        candidate.after = after

    def build(self, missing: Iterable[dict[str, Any]] = ()) -> list[Candidate]:
        self._before = self._scores(self.plan)
        self.outdoor_candidates()
        for candidate in self.candidates:
            self.measure_effect(candidate)
        return self.proposed()


def photo_phase_enabled(settings: Any, kind: str, photos: bool) -> bool:
    """The phase runs for indoor and outdoor reviews with photos (setting ``review_photo_phase``, default on)."""
    return str(kind) in ("indoor", "outdoor") and bool(photos) and bool(getattr(settings, "review_photo_phase", True))


def handled_by(proposal: Any) -> tuple[set[str], set[str]]:
    """(evidence ids, element ids) the ops of a model turn's proposal used (None proposal: empty sets)."""
    evidence: set[str] = set()
    targets: set[str] = set()
    for op in list(getattr(proposal, "ops", None) or []):
        params = dict(getattr(op, "params", None) or {})
        identifier = params.get("evidence_id")
        stored = params.get("_evidence")
        if not identifier and isinstance(stored, dict):
            identifier = stored.get("id")
        if identifier:
            evidence.add(str(identifier))
        if getattr(op, "target", None) not in (None, ""):
            targets.add(str(op.target))
    return evidence, targets


__all__ = ["Candidate", "OutdoorPhotoPhase", "PhotoPhase", "handled_by", "photo_phase_enabled", "read_answers"]
