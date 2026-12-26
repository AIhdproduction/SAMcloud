# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The self-improving part of one automatic AI review: goal, quality score, lessons and helper scripts.

:class:`ReviewLearning` is created by :func:`samcloud.assistant.review.run_review` for one run and does five things,
the same way for every provider (Ollama, Claude subscription, Claude / OpenAI / OpenRouter with a key):

1. **Score before** (:func:`samcloud.assistant.quality.compute_scorecard`) and the goal block of the system prompt
   (:func:`samcloud.assistant.prompts_review.goal_block`): the goal, the definition of done, the failing checks with
   their element ids, the relevant lessons, the script note; sized for the model's context window.
2. **Script tools** (:mod:`samcloud.assistant.scripts`): ``run_script`` and the adopted scripts as extra tools of every
   turn.  A script only gets a bounded JSON snapshot of the plan / scene (:func:`build_snapshot`); the edits it
   proposes are applied through the normal edit tools on the turn's proposal, so they pass the same QA gate (and the
   same edit-by-edit salvage) as the model's own edits.
3. **Final turn**: the scorecard as it is now ("these checks still fail") and the request for 0-5 generic lessons.
4. **Score guard** (:mod:`samcloud.assistant.score_guard`, setting ``score_guard``): after every turn that stored an
   edit the scorecard is computed again; a check that got worse is taken back (the ops of the turn that touched the
   blamed elements) or becomes the first task of the next batch / the final turn; at the end open regressions are taken
   back and the score may not end below the start.
5. **After the review**: score after, :func:`~samcloud.assistant.quality.record_scorecards`,
   :func:`~samcloud.assistant.scripts.record_run_outcome`, the new lessons (``source="review"``) and the outcome of
   every lesson that was in the prompt (:func:`samcloud.assistant.knowledge.update_lesson_outcomes`).

The quality and the script package are optional: without them the review runs with the goal and the lessons only.
With learning switched off (setting ``knowledge_enabled``) only the shipped lessons are read and nothing is stored in
the knowledge folder.  Nothing in this module raises into the review.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

SNAPSHOT_MAX_CHARS = 1_500_000  # JSON size of the snapshot a script gets
SNAPSHOT_MAX_ELEMENTS = 600
SNAPSHOT_POINT_ELEMENTS = 250  # elements that get a point sample
SNAPSHOT_POINTS = 40  # points per element
SNAPSHOT_RING_POINTS = 48
SNAPSHOT_MARGIN_M = 0.15
SCRIPT_RESULT_CHARS = 6000  # what the model gets back from one script call
LEAN_MAX_SCRIPT_TOOLS = 4  # adopted scripts offered to a model with a small context window
MAX_FAILING_REPORTED = 8


@dataclass
class ExtraTool:
    """A tool of one run that is not part of the domain: its spec and ``handler(ctx, call) -> ToolResult``."""

    spec: Any
    handler: Callable[[Any, Any], Any]


def _quality() -> Any:
    try:
        from samcloud.assistant import quality

        return quality if callable(getattr(quality, "compute_scorecard", None)) else None
    except Exception as error:  # noqa: BLE001 - optional package
        LOGGER.info("assistant review: quality score unavailable (%s)", type(error).__name__)
        return None


def _scripts() -> Any:
    try:
        from samcloud.assistant import scripts

        return scripts if callable(getattr(scripts, "handle_script_call", None)) else None
    except Exception as error:  # noqa: BLE001 - optional package
        LOGGER.info("assistant review: script tools unavailable (%s)", type(error).__name__)
        return None


def check_rows(card: Any, *, failing_only: bool = True) -> list[dict[str, Any]]:
    """The (failing) checks of a scorecard as plain dicts ``{"id", "title_de", "title_en", "weight", "score",
    "details", "element_ids"}``, the costliest first."""
    if card is None:
        return []
    try:
        checks = list(card.failing()) if failing_only else list(card.checks)
    except Exception:  # noqa: BLE001 - an odd scorecard counts as "no checks"
        return []
    rows = []
    for check in checks:
        rows.append({"id": str(getattr(check, "id", "")), "title_de": str(getattr(check, "title_de", "")),
                     "title_en": str(getattr(check, "title_en", "")), "weight": float(getattr(check, "weight", 0.0) or 0.0),
                     "score": float(getattr(check, "score", 0.0) or 0.0), "details": str(getattr(check, "details", "")),
                     "element_ids": [str(item) for item in (getattr(check, "element_ids", None) or [])]})
    return rows


# ------------------------------------------------------------------------------------------------------- snapshot

def _round_ring(ring: Any, digits: int = 3) -> list[list[float]]:
    points = []
    for point in list(ring or []):
        try:
            points.append([round(float(point[0]), digits), round(float(point[1]), digits)])
        except (TypeError, ValueError, IndexError):
            continue
    if len(points) > SNAPSHOT_RING_POINTS:
        step = len(points) / float(SNAPSHOT_RING_POINTS)
        points = [points[int(index * step)] for index in range(SNAPSHOT_RING_POINTS)]
    return points


def _sample_points(cloud: Any, ring: list[list[float]], kind: str) -> list[list[float]]:
    """Up to :data:`SNAPSHOT_POINTS` cloud points in the bounding box of an outline (+ margin), evenly thinned."""
    if cloud is None or len(ring) < 2:
        return []
    import numpy as np

    xs, ys = [point[0] for point in ring], [point[1] for point in ring]
    x0, x1 = min(xs) - SNAPSHOT_MARGIN_M, max(xs) + SNAPSHOT_MARGIN_M
    y0, y1 = min(ys) - SNAPSHOT_MARGIN_M, max(ys) + SNAPSHOT_MARGIN_M
    if kind == "outdoor":
        from samcloud.assistant.domains.outdoor_cloud import Region

        xyz = np.asarray(cloud.select(Region(box=(x0, x1, y0, y1)))[0])
    else:
        xyz = np.asarray(cloud.xyz_m(cloud.select({"x": [x0, x1], "y": [y0, y1]})))
    if len(xyz) == 0:
        return []
    if len(xyz) > SNAPSHOT_POINTS:
        xyz = xyz[np.linspace(0, len(xyz) - 1, SNAPSHOT_POINTS).astype(int)]
    return [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in xyz[:, :3]]


def build_snapshot(domain: Any, model: Any, kind: str, scope: str, *, cloud: Any = None,
                   point_cache: dict[str, list[list[float]]] | None = None) -> dict[str, Any]:
    """The JSON snapshot a script works on: ``{"kind", "scope", "units", "frame", "elements", "rooms"}``.

    Every element is its compact row (id, type, label, main dimensions, position) plus ``outline`` (closed 2D ring)
    and ``points`` (a small sample of the cloud points in its box, ``[x, y, z]``).  ``rooms`` lists the rooms
    (indoor).  Bounded: at most :data:`SNAPSHOT_MAX_ELEMENTS` elements, point samples for the first
    :data:`SNAPSHOT_POINT_ELEMENTS`; when the JSON is still larger than :data:`SNAPSHOT_MAX_CHARS` the point samples
    are dropped, then the outlines.  No file paths, no project name."""
    from samcloud.assistant.tools import compact

    rows = [dict(row) for row in domain.element_list(model=model) if isinstance(row, dict) and row.get("id") is not None]
    cache = point_cache if point_cache is not None else {}
    elements: list[dict[str, Any]] = []
    for index, row in enumerate(rows[:SNAPSHOT_MAX_ELEMENTS]):
        element_id = str(row["id"])
        item = compact({key: value for key, value in row.items() if key not in ("mesh", "evidence")}, digits=3, max_list=12)
        element_type = str(row.get("type") or row.get("kind") or "")
        base_kind = "opening" if element_type in ("door", "window", "passage") else element_type
        try:
            rings = domain.outline({"type": "element", "id": element_id, "kind": base_kind}, model)
        except Exception:  # noqa: BLE001 - an element without an outline is still listed
            rings = []
        ring = _round_ring(rings[0]) if rings else []
        if ring:
            item["outline"] = ring
        if cloud is not None and ring and index < SNAPSHOT_POINT_ELEMENTS and element_type != "room":
            if element_id not in cache:
                try:
                    cache[element_id] = _sample_points(cloud, ring, kind)
                except Exception as error:  # noqa: BLE001 - no sample for this element
                    LOGGER.debug("assistant review: no point sample for %s (%s)", element_id, type(error).__name__)
                    cache[element_id] = []
            if cache[element_id]:
                item["points"] = cache[element_id]
        elements.append(item)
    snapshot: dict[str, Any] = {
        "kind": kind, "scope": str(scope), "units": "metres",
        "frame": ("x / y local metres, z absolute local metres" if kind == "outdoor"
                  else "x / y plan metres, z = height above the storey floor"),
        "elements": elements,
        "rooms": [{"id": item["id"], "name": item.get("label"), "area_m2": item.get("area_m2"), "outline": item.get("outline")}
                  for item in elements if str(item.get("type")) == "room"],
    }
    if len(rows) > SNAPSHOT_MAX_ELEMENTS:
        snapshot["truncated"] = len(rows) - SNAPSHOT_MAX_ELEMENTS

    def size() -> int:
        return len(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")))

    if size() > SNAPSHOT_MAX_CHARS:
        for item in elements:
            item.pop("points", None)
        snapshot["note"] = "point samples left out (snapshot size limit)"
    if size() > SNAPSHOT_MAX_CHARS:
        for item in elements:
            item.pop("outline", None)
        for room in snapshot["rooms"]:
            room.pop("outline", None)
        snapshot["note"] = "point samples and outlines left out (snapshot size limit)"
    return snapshot


# ---------------------------------------------------------------------------------------------------------- the run

def _set_headlines(report: Any, card: Any, when: str) -> None:
    """``realism_<when>`` / ``hygiene_<when>`` of the review report from a scorecard (missing values stay None)."""
    for name in ("realism", "hygiene"):
        value = getattr(card, name, None)
        if value is None or not hasattr(report, f"{name}_{when}"):
            continue
        try:
            setattr(report, f"{name}_{when}", round(float(value), 2))
        except (TypeError, ValueError):
            continue


STALE_EXPORT_HINTS = ("older than plan_model", "another plan_model")
KNOWN_PREFIX = "known before the review: "


def mark_known_export_notes(card: Any) -> int:
    """The "export older than / made from another plan_model.json" notes of the scorecard BEFORE the
    review are a known state, not a defect of the model: the review exports DXF + IFC again afterwards
    (``review_reexport``) and the checks that read the exports are judged after that export (the score guard never
    judges them).  The notes are marked as known; the score is unchanged (notes never enter it).  Returns how many."""
    notes = list(getattr(card, "notes", None) or [])
    marked = 0
    for index, note in enumerate(notes):
        text = str(note)
        if text.startswith(KNOWN_PREFIX) or not any(hint in text for hint in STALE_EXPORT_HINTS):
            continue
        notes[index] = (f"{KNOWN_PREFIX}{text} (DXF + IFC are exported again after the review; the export checks are "
                        "judged after that export)")
        marked += 1
    if marked:
        try:
            card.notes = notes
        except AttributeError:
            return 0
    return marked


class ReviewLearning:
    """Goal, score, lessons and scripts of one review run (see the module doc)."""

    def __init__(self, project: Path, scope: str, kind: str, settings: Any, log: Callable[[str], None]) -> None:
        self.project = Path(project)
        self.scope = str(scope)
        self.kind = str(kind)
        self.settings = settings
        self.log = log
        self.enabled = bool(getattr(settings, "knowledge_enabled", True))  # learning on / off
        from datetime import datetime, timezone

        self._started_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        self.before: Any = None
        self.after: Any = None
        self.failing: list[dict[str, Any]] = []
        self.lessons: list[Any] = []  # the lessons that are in the prompt
        self.goal = ""
        self.window = 0
        self.new_lessons: list[str] = []  # rule texts the model wrote
        self._script_ctx: Any = None
        self._script_names: dict[str, str] = {}  # script id -> name shown in the report
        self._turn_ops: list[tuple[str, str, str | None]] = []  # (script id, op, target) applied in the running turn
        self._turn_results: set[str] = set()  # scripts that returned a measurement in the running turn
        self._point_cache: dict[str, list[list[float]]] = {}
        self._domain: Any = None
        self.script_mode = ""
        self.guard: Any = None  # samcloud.assistant.score_guard.ScoreGuard of this run (None before start)
        self.learned: Any = None  # samcloud.assistant.learned_tools.LearnedTools (object types) of this run
        self.attempts: Any = None  # samcloud.assistant.attempts.Attempts (variants per target) of this run
        self.scale: dict[str, Any] = {}  # The scale check of the base model
        self.rules_used: list[str] = []  # The rule ids in the goal block
        self.probe: Any = None  # samcloud.assistant.probe_mismatch.ProbeTool of this run
        self.check_edit: Any = None  # samcloud.assistant.check_edit.CheckEditTool of this run

    # ------------------------------------------------------------------------------------------------- start
    def project_hash(self) -> str:
        from samcloud.assistant.knowledge.paths import project_hash

        return project_hash(self.project)

    def _scorecard(self, plan: Any) -> Any:
        quality = _quality()
        if quality is None:
            return None
        try:
            return quality.compute_scorecard(self.project, self.scope, kind=self.kind, plan=plan)
        except Exception as error:  # noqa: BLE001 - the score is optional (the interface says it never raises)
            LOGGER.info("assistant review: scorecard failed (%s)", type(error).__name__)
            return None

    def _goal_spec(self) -> str:
        quality = _quality()
        if quality is None or not callable(getattr(quality, "goal_spec", None)):
            return ""
        try:  # compact for a small context window, full for a large one
            from samcloud.assistant.prompts_review import compact_goal_spec

            return str(quality.goal_spec(self.kind, compact=compact_goal_spec(self.window)) or "")
        except TypeError:  # an older quality module without the compact form
            return str(quality.goal_spec(self.kind) or "")
        except Exception as error:  # noqa: BLE001
            LOGGER.info("assistant review: goal spec unavailable (%s)", type(error).__name__)
            return ""

    def start(self, domain: Any, base: Any, rows: list[dict[str, Any]], window_tokens: int, lang: str | None = None,
              *, lean: bool = False, baseline: Any = None) -> None:
        """Score before, lessons and the goal block for a model with ``window_tokens`` of context."""
        from samcloud.assistant import prompts_review
        from samcloud.assistant.knowledge import relevant_lessons

        self._domain = domain
        self.window = int(window_tokens or 0)
        self.before = baseline if baseline is not None else self._scorecard(base)
        mark_known_export_notes(self.before)
        self.failing = check_rows(self.before)
        self._start_guard(domain, base)
        budget = prompts_review.knowledge_budget(self.window)
        types = sorted({str(row.get("type") or row.get("kind") or "") for row in rows})
        context = " ".join([*types, *(f"{row['id']} {row['title_en']} {row['details']}" for row in self.failing)])
        limit = min(int(budget["lessons"]), max(0, int(getattr(self.settings, "knowledge_max_lessons", 20) or 0)))
        candidates = relevant_lessons(self.kind, context=context, limit=limit, local=self.enabled) if limit else []
        self.script_mode = self._script_mode(lean)
        self.goal = prompts_review.goal_block(
            self.kind, lang, goal_spec=self._goal_spec(), score=None if self.before is None else float(self.before.score),
            failing=self.failing, lessons=candidates, scripts=self.script_mode, window_tokens=self.window)
        self.lessons = prompts_review.lessons_in_block(candidates, self.goal)
        self.goal = self._k8_goal(base, self.goal)
        if self.before is not None:
            from samcloud.assistant.score_guard import _checks, guard_score

            comparable = guard_score(self.before)  # The value the guard compares (judged checks, no export checks)
            self.log(f"quality score before: {float(self.before.score):.1f}/100, {len(self.failing)} failing checks"
                     + ("" if comparable is None else f"; comparable (judged checks without export checks, "
                        f"{len(_checks(self.before))}): {comparable:.1f}"))
        self.log(f"goal block: {len(self.goal)} characters, {len(self.lessons)} lessons"
                 + ("" if self.enabled else " (learning is off: shipped lessons only)"))

    def _k8_goal(self, base: Any, goal: str) -> str:
        """The scale check of the base model, the general rules and the rejection rules of the last
        run of this project (avoid X because Y) appended to the goal block (the same for every provider)."""
        parts = [goal] if goal else []
        try:
            from samcloud.assistant.scale_check import scale_check

            self.scale = scale_check(base, kind=self.kind, warn=float(getattr(self.settings, "review_scale_warn", 0.03)
                                                                      or 0.03))
            if self.scale.get("warn"):
                parts.append("SCALE WARNING: " + str(self.scale.get("text") or ""))
        except Exception as error:  # noqa: BLE001 - the review runs without the scale check
            LOGGER.info("assistant review: scale check unavailable (%s)", type(error).__name__)
        try:
            from samcloud.assistant.knowledge.rules import rules_block, rules_for

            extra = self._rejection_rules()
            block = rules_block(self.kind, window_tokens=self.window, extra=extra)
            if block:
                parts.append(block)
                self.rules_used = [str(row["id"]) for row in rules_for(self.kind, extra)]
        except Exception as error:  # noqa: BLE001 - the review runs without the rules
            LOGGER.info("assistant review: rules unavailable (%s)", type(error).__name__)
        return "\n\n".join(part for part in parts if part)

    def _rejection_rules(self) -> list[dict[str, Any]]:
        """The frequent rejection reasons of the last review of this project as rules (none without a report)."""
        try:
            from samcloud.assistant.rejections import analyze, prompt_rules
            from samcloud.assistant.review import report_path

            path = report_path(self.project, self.scope)
            if not path.is_file():
                return []
            data = json.loads(path.read_text(encoding="utf-8"))
            last = data[-1] if isinstance(data, list) and data else data if isinstance(data, dict) else None
            if not isinstance(last, dict):
                return []
            return prompt_rules(analyze(report=last))
        except Exception as error:  # noqa: BLE001
            LOGGER.info("assistant review: rejection rules unavailable (%s)", type(error).__name__)
            return []

    def k8_report(self) -> dict[str, Any]:
        """Counters of the review tools (probe, dry run, scale, rules) for the report."""
        out: dict[str, Any] = {}
        if self.probe is not None:
            out["probe_mismatch"] = {"calls": int(self.probe.calls)}
        if self.check_edit is not None:
            out["check_edit"] = {"calls": int(self.check_edit.calls), "verdicts": dict(self.check_edit.verdicts)}
        return out

    def _start_guard(self, domain: Any, base: Any) -> None:
        """The score guard of this run (off with the setting ``score_guard`` false or without a quality score)."""
        from samcloud.assistant.score_guard import ScoreGuard

        try:
            self.guard = ScoreGuard(project=self.project, scope=self.scope, kind=self.kind, domain=domain,
                                    score=self._scorecard, log=self.log,
                                    enabled=bool(getattr(self.settings, "score_guard", True)),
                                    provider=str(getattr(self.settings, "provider", "") or ""),
                                    model=str(getattr(self.settings, "model", "") or ""))
            self.guard.configure(self.settings)  # acceptance by the photos, tolerance for new elements
            self.guard.start(self.before, base)
        except Exception as error:  # noqa: BLE001 - the review runs without the guard
            LOGGER.warning("assistant review: score guard unavailable (%s)", type(error).__name__)
            self.guard = None

    # ------------------------------------------------------------------------------------------------ prompts
    def batch_hint(self, batch_ids: list[str]) -> str:
        """The batch line: an open score-guard regression first (mandatory), then the failing checks of the batch."""
        from samcloud.assistant.prompts_review import batch_score_hint

        task = self.guard.task_text() if self.guard is not None else ""
        hint = batch_score_hint(self.failing, batch_ids)
        return " ".join(part for part in (task, hint) if part)

    def final_context(self) -> dict[str, Any]:
        """Context keys of the final turn: the scorecard as it is now and the request for lessons."""
        context: dict[str, Any] = {"lessons": True, "window_tokens": self.window}
        if self.guard is not None:
            self.guard.expect_final()
        if self.before is None:
            return context
        current = self.guard.card_now() if self.guard is not None else None  # the guard scored the model as it is now
        if current is None:
            try:
                current = self._scorecard(self._domain.load_base())
            except Exception as error:  # noqa: BLE001 - the final turn runs without the fresh score
                LOGGER.info("assistant review: score for the final turn unavailable (%s)", type(error).__name__)
        if current is not None:
            rows = check_rows(current)
            if self.guard is not None:
                rows = self.guard.final_rows(rows)  # open regressions first: fix or they are taken back
            from samcloud.assistant.quality.ledger import comparison_scores

            before, after = comparison_scores(self.before, current)
            context["score"] = {"score": after, "before": before, "failing": rows}
        return context

    # ------------------------------------------------------------------------------------------------ scripts
    def _script_mode(self, lean: bool) -> str:
        package = _scripts()
        if package is None:
            return ""
        try:
            specs = package.script_tool_specs(self.kind)
        except Exception:  # noqa: BLE001
            return ""
        if not specs:
            return ""
        names = [str(spec.get("name") or "") for spec in specs if isinstance(spec, dict)]
        if lean:
            return "adopted" if any(name != "run_script" for name in names) else ""
        return "full" if "run_script" in names else "adopted"

    def learned_tools(self) -> Any:
        """The object types of this run (created lazily; None when switched off or broken)."""
        if self.learned is None and bool(getattr(self.settings, "review_learned_tools", True)):
            try:
                from samcloud.assistant.learned_tools import LearnedTools

                self.learned = LearnedTools(self.project, self.scope, self.kind, self.settings,
                                            project_hash=self.project_hash(),
                                            model=str(getattr(self.settings, "model", "") or ""))
                self.learned.failing_checks = [str(row.get("id")) for row in self.failing if row.get("id")]
            except Exception as error:  # noqa: BLE001 - the review runs without object types
                LOGGER.info("assistant review: learned tools unavailable (%s)", type(error).__name__)
        return self.learned

    def _k4_tools(self, lean: bool = False) -> list[ExtraTool]:
        """Tools of every provider (local and cloud alike): object types, the attempt loop (compact schemas for a
        small context window: same tools, fewer tokens)."""
        from samcloud.assistant.providers.base import ToolSpec
        from samcloud.assistant.tools import lean_schema

        tools: list[ExtraTool] = []
        learned = self.learned_tools()
        if learned is not None:
            for spec in learned.tool_specs(lean=lean):
                tools.append(ExtraTool(ToolSpec(spec["name"], spec["description"],
                                                lean_schema(spec["parameters"]) if lean else spec["parameters"]),
                                       learned.handler))
        if self.attempts is not None:
            spec = self.attempts.tool_spec(lean=lean)
            spec["parameters"] = lean_schema(spec["parameters"]) if lean else spec["parameters"]
            tools.append(ExtraTool(ToolSpec(spec["name"], spec["description"], spec["parameters"]),
                                   self.attempts.handler))
        tools.extend(self._k8_tools(lean=lean))
        return tools

    def _k8_tools(self, lean: bool = False) -> list[ExtraTool]:
        """``probe_mismatch`` (root cause of a mismatch) and ``check_edit`` (dry run of edits), the same
        schema for every provider (compact for a small context window)."""
        from samcloud.assistant.check_edit import CheckEditTool
        from samcloud.assistant.knowledge.rules import TINY_WINDOW
        from samcloud.assistant.probe_mismatch import ProbeTool
        from samcloud.assistant.providers.base import ToolSpec
        from samcloud.assistant.tools import lean_schema

        if 0 < int(self.window or 0) < TINY_WINDOW:  # a 16k local model: no room for more tools (like the lean drop)
            return []

        if self.probe is None:
            self.probe = ProbeTool(self.failing, depth=lambda: getattr(self.guard, "depth", None))
        if self.check_edit is None:
            self.check_edit = CheckEditTool(self.attempts)
        elif self.check_edit.attempts is None:
            self.check_edit.attempts = self.attempts
        tools = []
        for tool in (self.probe, self.check_edit):
            spec = tool.spec(lean=lean)
            tools.append(ExtraTool(ToolSpec(spec["name"], spec["description"],
                                            lean_schema(spec["parameters"]) if lean else spec["parameters"]),
                                   tool.handler))
        return tools

    def extra_tools(self, *, lean: bool = False) -> list[ExtraTool]:
        """``run_script`` and the adopted scripts as tools of a turn.  A small context window (``lean``) gets only the
        adopted scripts (at most :data:`LEAN_MAX_SCRIPT_TOOLS`, short descriptions), not ``run_script``.  Plus the
        object-type tools and the attempt tool (for every provider)."""
        try:
            k4 = self._k4_tools(lean=lean)
        except Exception as error:  # noqa: BLE001 - the review runs without the object-type / attempt tools
            LOGGER.info("assistant review: object-type / attempt tools unavailable (%s)", type(error).__name__)
            k4 = []
        return self._script_tools(lean=lean) + k4

    def _script_tools(self, *, lean: bool = False) -> list[ExtraTool]:
        package = _scripts()
        if package is None:
            return []
        from samcloud.assistant.providers.base import ToolSpec

        try:
            try:
                specs = package.script_tool_specs(self.kind, compact=lean)
            except TypeError:
                specs = package.script_tool_specs(self.kind)
        except Exception as error:  # noqa: BLE001 - no script tools in this run
            LOGGER.info("assistant review: script tools unavailable (%s)", type(error).__name__)
            return []
        tools: list[ExtraTool] = []
        for spec in specs or []:
            if not isinstance(spec, dict):
                continue
            function = spec.get("function") if isinstance(spec.get("function"), dict) else spec
            name = str(function.get("name") or "")
            if not name or (lean and name == "run_script"):
                continue
            parameters = function.get("parameters") or function.get("input_schema") or {"type": "object", "properties": {}}
            tools.append(ExtraTool(ToolSpec(name, str(function.get("description") or ""), dict(parameters)), self._script_handler))
        if lean:
            tools = tools[:LEAN_MAX_SCRIPT_TOOLS]
        return tools

    def _context(self) -> Any:
        if self._script_ctx is None:
            package = _scripts()
            self._script_ctx = package.ScriptContext(kind=self.kind, scope=self.scope, project_hash=self.project_hash(), data={})
        return self._script_ctx

    def _script_handler(self, ctx: Any, call: Any) -> Any:
        """One script call: run it in the sandbox on a fresh snapshot, then apply the edits it proposes through the
        normal edit tools on the turn's proposal (so the QA of the turn judges them)."""
        from samcloud.assistant.providers.base import ToolCall
        from samcloud.assistant.tools import ToolResult, compact, dispatch

        package = _scripts()
        if package is None:
            return ToolResult(json.dumps({"error": "script tools are not available"}), [], True, "assistant.agent.tool_failed")
        script_ctx = self._context()
        try:
            cloud = ctx.cloud_or_none()
            script_ctx.data = build_snapshot(ctx.domain or self._domain, ctx.proposal.plan, self.kind, self.scope,
                                             cloud=cloud, point_cache=self._point_cache)
            try:  # read-only plan model, cameras / mask contours and cloud quality (indoor)
                from samcloud.assistant.scripts.photo_data import script_extras

                script_ctx.data.update(script_extras(getattr(ctx, "project", None) or self.project,
                                                     getattr(ctx, "level_id", None) or self.scope,
                                                     ctx.proposal.plan, cloud, self.kind))
            except Exception as error:  # noqa: BLE001 - the script still gets the basic snapshot
                LOGGER.info("assistant review: script photo data left out (%s)", type(error).__name__)
        except Exception as error:  # noqa: BLE001 - a script without data makes no sense
            LOGGER.warning("assistant review: script snapshot failed (%s)", type(error).__name__)
            return ToolResult(json.dumps({"error": f"the plan snapshot could not be built ({type(error).__name__})"}), [],
                              True, "assistant.agent.tool_failed")
        arguments = call.arguments if isinstance(call.arguments, dict) else {}
        outcome = package.handle_script_call(str(call.name), dict(arguments), script_ctx)
        if not isinstance(outcome, dict):
            outcome = {"ok": False, "result": None, "edits": [], "error": "the script tool returned no result"}
        script_id = str(outcome.get("script_id") or "")
        shown = str(arguments.get("name") or call.name)
        if script_id:
            self._script_names.setdefault(script_id, shown)
        applied: list[dict[str, Any]] = []
        refused: list[dict[str, Any]] = []
        for index, edit in enumerate(outcome.get("edits") or []):
            if not isinstance(edit, dict) or not edit.get("op"):
                continue
            params = dict(edit.get("params") or {}) if isinstance(edit.get("params"), dict) else {}
            if edit.get("target") not in (None, ""):
                params["target"] = str(edit["target"])
            params["reason"] = str(edit.get("reason") or f"script {shown}")[:300]
            if str(edit.get("evidence") or "") in ("photo", "points", "mixed"):
                params["evidence"] = str(edit["evidence"])  # a modelling script may say what its edit rests on
            result = dispatch(ctx, ToolCall(f"{call.id}-s{index}", str(edit["op"]), params))
            target = None if edit.get("target") in (None, "") else str(edit["target"])
            if result.error:
                try:
                    message = str(json.loads(result.content).get("error") or "")[:200]
                except (ValueError, AttributeError):
                    message = str(result.content)[:200]
                refused.append({"op": edit["op"], "target": target, "error": message})
                if script_id:
                    package.note_qa_outcome(script_ctx, script_id, 0, 1)
            else:
                applied.append({"op": edit["op"], "target": target})
                if script_id:
                    self._turn_ops.append((script_id, str(edit["op"]), target))
        if script_id and outcome.get("ok") and outcome.get("result") not in (None, {}, [], ""):
            self._turn_results.add(script_id)
        payload: dict[str, Any] = {"ok": bool(outcome.get("ok")), "result": outcome.get("result")}
        for key in ("error", "error_kind", "hint", "log", "warnings", "status"):
            if outcome.get(key):
                payload[key] = outcome[key]
        if not payload["ok"] and not payload.get("hint"):
            fields = ", ".join(sorted(script_ctx.data))
            payload["hint"] = (f"Snapshot fields: {fields}. Iterate data['elements'] as a list. "
                               "Skip missing or empty row.get('points') and row.get('outline') before indexing. "
                               "Reduce the sample and return only a compact JSON summary.")
        if applied or refused:
            payload["edits_applied"] = applied
            payload["edits_refused"] = refused
            payload["note"] = ("The applied edits are part of this turn's changes and pass the QA at the end of the turn; "
                               "the refused ones were not applied.")
        text = json.dumps(compact(payload, digits=3, max_list=40), ensure_ascii=False, separators=(",", ":"))
        if len(text) > SCRIPT_RESULT_CHARS:
            payload["result"] = {"truncated": True, "preview": json.dumps(compact(outcome.get("result"), digits=2, max_list=8),
                                                                           ensure_ascii=False)[: SCRIPT_RESULT_CHARS // 2]}
            text = json.dumps(compact(payload, digits=3, max_list=20), ensure_ascii=False, separators=(",", ":"))
        return ToolResult(text, [], not bool(outcome.get("ok")), None if outcome.get("ok") else "assistant.agent.tool_failed")

    # -------------------------------------------------------------------------------------------- per turn
    def note_turn(self, result: Any, accepted: bool) -> None:
        """After a turn: the lessons of its answer, and the QA outcome of the edits the scripts proposed in it
        (``accepted`` = the turn's proposal passed the QA and was stored in the history).  The score guard judges the
        turn first (it may take back edits of the turn)."""
        if self.guard is not None:
            self.guard.after_turn(result, accepted)
        try:
            from samcloud.assistant.prompts import parse_review_lessons

            for text in parse_review_lessons(getattr(result, "reply", "") or ""):
                if text not in self.new_lessons and len(self.new_lessons) < 5:
                    self.new_lessons.append(text)
        except Exception as error:  # noqa: BLE001 - lessons are optional
            LOGGER.info("assistant review: lessons of the answer unreadable (%s)", type(error).__name__)
        package = _scripts()
        if package is None or self._script_ctx is None:
            self._turn_ops, self._turn_results = [], set()
            return
        try:
            kept: list[tuple[str, str | None]] = []
            if accepted and getattr(result, "proposal", None) is not None:
                kept = [(str(getattr(op, "op", "")), None if getattr(op, "target", None) is None else str(op.target))
                        for op in (getattr(result.proposal, "ops", None) or [])]
            counts: dict[str, list[int]] = {}
            learned = self.learned
            for script_id, op, target in self._turn_ops:
                if learned is not None and hasattr(learned, "script_ops"):  # The element types of its edits
                    learned.script_ops.setdefault(str(script_id), []).append(str(op))
                entry = counts.setdefault(script_id, [0, 0])
                if (op, target) in kept:
                    kept.remove((op, target))
                    entry[0] += 1
                else:
                    entry[1] += 1
            for script_id, (good, bad) in counts.items():
                package.note_qa_outcome(self._script_ctx, script_id, good, bad, used=True if good else None)
            turn_changed = accepted and bool(getattr(result, "summary", None))
            for script_id in self._turn_results:
                if script_id not in counts and turn_changed:  # a measurement the agent acted on in the same turn
                    package.note_qa_outcome(self._script_ctx, script_id, 0, 0, used=True)
        except Exception as error:  # noqa: BLE001 - statistics only
            LOGGER.info("assistant review: script outcome of the turn not noted (%s)", type(error).__name__)
        self._turn_ops, self._turn_results = [], set()

    # ------------------------------------------------------------------------------------------------ finish
    def scripts_used(self) -> dict[str, dict[str, Any]]:
        """``{script name: counters}`` of the scripts the agent ran in this review (for the report)."""
        usage = getattr(self._script_ctx, "usage", None) or {}
        result: dict[str, dict[str, Any]] = {}
        for script_id, counters in usage.items():
            name = self._script_names.get(str(script_id), str(script_id))
            entry = {key: counters.get(key) for key in ("calls", "ok_calls", "errors", "timeouts", "proposed", "accepted",
                                                        "rejected") if counters.get(key) is not None}
            entry["id"] = str(script_id)
            result[name if name not in result else f"{name} ({script_id})"] = entry
        return result

    def finish(self, report: Any) -> None:
        """Score after, the records (project report, ledger, script outcomes), the new lessons and the lesson
        outcomes; fills ``score_before`` / ``score_after`` / ``lessons_added`` / ``scripts_used`` /
        ``scripts_adopted`` (and ``failing_before`` / ``failing_after`` / ``lessons_used``) of ``report``."""
        ran = int(getattr(report, "turns", 0) or 0) > 0
        report.lessons_used = len(self.lessons)
        report.scripts_used = self.scripts_used()
        if self.before is not None:
            report.score_before = round(float(self.before.score), 2)
            report.failing_before = self.failing[:MAX_FAILING_REPORTED]
            _set_headlines(report, self.before, "before")
        if not ran:  # skipped / failed before the first turn: nothing to compare, nothing to learn
            return
        if self.guard is not None:  # open regressions taken back, the end score not below the start
            self.guard.finalize()
            self.guard.apply_to_report(report)
        if self.before is not None:
            try:
                self.after = self._scorecard(self._domain.load_base())
            except Exception as error:  # noqa: BLE001
                LOGGER.info("assistant review: score after unavailable (%s)", type(error).__name__)
        delta = None
        if self.before is not None and self.after is not None:
            from samcloud.assistant.quality.ledger import comparison_headlines, comparison_scores

            before, after = comparison_scores(self.before, self.after)
            report.score_before, report.score_after = round(before, 2), round(after, 2)
            report.failing_after = check_rows(self.after)[:MAX_FAILING_REPORTED]
            cut = sorted({*(getattr(self.before, "incomplete", None) or []), *(getattr(self.after, "incomplete", None) or [])})
            report.score_incomplete = cut
            _set_headlines(report, self.after, "after")
            # realism / hygiene before + after on the same shared checks as the score (a check skipped in one run
            # counts in neither); a headline without shared checks keeps the scorecard value
            for key, value in comparison_headlines(self.before, self.after).items():
                if value is not None and hasattr(report, key):
                    setattr(report, key, value)
            delta = after - before
            self.log(f"quality score: {before:.1f} -> {after:.1f} "
                     f"({delta:+.1f}), {len(check_rows(self.after))} checks still fail"
                     + (f"; incomplete: {len(cut)} checks not evaluated in time" if cut else ""))
            quality = _quality()
            if quality is not None and callable(getattr(quality, "record_scorecards", None)):
                try:
                    quality.record_scorecards(self.project, self.scope, kind=self.kind, before=self.before, after=self.after,
                                              provider=str(report.provider), model=str(report.model),
                                              extra={"applied_edits": int(report.applied_edits),
                                                     "lessons_used": len(self.lessons), "learning": self.enabled})
                except Exception as error:  # noqa: BLE001 - the review result stands without the record
                    LOGGER.warning("assistant review: scorecards not recorded (%s)", type(error).__name__)
        if not self.enabled:
            self._learned_report(report)
            return
        package = _scripts()
        if package is not None and self._script_ctx is not None and getattr(self._script_ctx, "usage", None):
            try:
                adopted = package.record_run_outcome(self.project_hash(), self.kind, self._script_ctx.usage,
                                                     report.score_before, report.score_after)
                report.scripts_adopted = [self._script_names.get(str(item), str(item)) for item in (adopted or [])]
                if report.scripts_adopted:
                    self.log("scripts adopted as permanent tools: " + ", ".join(report.scripts_adopted))
            except Exception as error:  # noqa: BLE001
                LOGGER.warning("assistant review: script outcomes not recorded (%s)", type(error).__name__)
        from samcloud.assistant.knowledge import add_lesson, update_lesson_outcomes

        added = []
        for text in self.new_lessons:
            try:
                lesson = add_lesson(self.kind, text, source="review", evidence={"forbidden": [self.project.name]})
                added.append(lesson)
            except ValueError:
                continue  # not a usable rule after scrubbing
            except Exception as error:  # noqa: BLE001 - one lesson failing does not lose the others
                LOGGER.info("assistant review: lesson not stored (%s)", type(error).__name__)
        report.lessons_added = [{"id": lesson.id, "text": lesson.text} for lesson in added]
        if added:
            self.log(f"{len(added)} lessons stored for the next reviews")
        if delta is not None:
            ids = list(dict.fromkeys([*(str(lesson.id) for lesson in self.lessons), *(lesson.id for lesson in added)]))
            update_lesson_outcomes(self.kind, ids, delta)
        self._learned_report(report)

    def _script_counts(self, report: Any) -> dict[str, int]:
        """The script part of ``learned_tools``: new candidates, adopted scripts called, adopted / retired now."""
        counts = {"created": 0, "used_from_library": 0, "promoted": len(getattr(report, "scripts_adopted", None) or []),
                  "retired": 0}
        ctx = self._script_ctx
        if ctx is None:
            return counts
        counts["created"] = int(getattr(ctx, "new_candidates", 0) or 0)
        try:
            from samcloud.assistant.scripts import store

            adopted_called = 0
            for script_id, usage in (getattr(ctx, "usage", None) or {}).items():
                meta = store.load_meta(str(script_id)) or {}
                called = int((usage or {}).get("calls") or 0) > 0
                if called and (meta.get("status") == store.STATUS_ADOPTED or meta.get("source") == "library"):
                    adopted_called += 1
                if meta.get("status") == store.STATUS_RETIRED and str(meta.get("retired_at") or "") >= self._started_iso:
                    counts["retired"] += 1
            counts["used_from_library"] = max(0, adopted_called - counts["promoted"])  # adopted before this run
        except Exception as error:  # noqa: BLE001 - counts stay partial
            LOGGER.info("assistant review: script counts unavailable (%s)", type(error).__name__)
        return counts

    def _learned_report(self, report: Any) -> None:
        """Prove / store the object types of this run and fill ``report.learned_tools``."""
        learned = self.learned
        if learned is None and getattr(self._script_ctx, "usage", None):
            learned = self.learned_tools()  # Scripts of this run go to the library even without object types
        try:
            counts = self._script_counts(report)
            if learned is None:
                if hasattr(report, "learned_tools"):
                    report.learned_tools = {"created": counts["created"], "used_from_library": counts["used_from_library"],
                                            "promoted": counts["promoted"], "retired": counts["retired"], "types": [],
                                            "scripts": counts}
                return
            model = self._domain.load_base() if self._domain is not None else None
            block = learned.finish(model, score_before=getattr(report, "score_before", None),
                                   score_after=getattr(report, "score_after", None),
                                   photo_rows=list(getattr(self.guard, "photo_rows", None) or []), script_counts=counts,
                                   script_usage=dict(getattr(self._script_ctx, "usage", None) or {}),
                                   script_names=dict(self._script_names))
            if hasattr(report, "learned_tools"):
                report.learned_tools = block
            if block.get("stored") or block.get("promoted") or block.get("retired"):
                self.log(f"learned tools: {block['stored']} object types / scripts stored, {block['promoted']} promoted, "
                         f"{block['retired']} retired (library {block.get('library')})")
        except Exception as error:  # noqa: BLE001 - learning never changes the outcome of a review
            LOGGER.warning("assistant review: learned tools not recorded (%s)", type(error).__name__)


__all__ = ["ExtraTool", "ReviewLearning", "build_snapshot", "check_rows"]
