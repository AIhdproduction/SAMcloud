#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""P3 optimisation loop: N AI review runs per bench project with the expert-script tournament ON.

Example (real provider; costs the subscription / API budget, so start with ``--runs 3`` and look at the run time of
run 1 before going further)::

    python -m samcloud.bench.optimize_loop --projects my_project_bench --runs 3 --provider claude_code

What one loop does:

1. **Workspace** (``--workspace light``, default): a light work copy of every bench project below ``--work-root``
   (default ``<drive>:/SAMcloud_optimize/<project>_opt``): the plan / DXF products and reports are copied, the
   classified cloud (and with ``--photos`` the dense photo model) is hard-linked.  The bench shadow itself is never
   written, so bench runs of other workers stay untouched.  ``--workspace inplace`` works on the project directly.
2. **Overlay**: ``SAMCLOUD_CONFIG_OVERLAY`` with ``ai_assistant: {scripts_tournament: true}`` (plus an optional
   ``--overlay`` file merged in) for this process only; the repository config stays off.
3. **Hold-outs**: the cached scripts-only evidence of the hold-out benches is refreshed first (read-only; the gate
   of new versions needs it), unless ``--no-holdout-refresh``.
4. **Runs**: per run and project, ``samcloud.assistant.review.run_review`` (tournament before the batches, the AI may
   add improved versions with ``improve_slot_script``), then the harvest report ``<report-dir>/<loop>_run<N>.json``:
   the tournament winners and new versions, the review's AI corrections by op type and by slot (recurring over the
   runs -> which slot is still systematically wrong), and the curve "pipeline (v0)" / "scripts only" / "scripts + AI"
   (realism / hygiene / total) over the runs.  Between runs the run's edits are undone (``--keep-edits`` keeps them),
   so every run starts from the pipeline result and only the script library carries over.
5. ``<report-dir>/<loop>_summary.json``: the curve, the per-slot library state (versions, wins, lineage) and the run
   times.

``--provider fake`` runs the whole loop with a deterministic in-process provider (no network, no cost): it answers
every batch, makes one AI correction per run (a room ceiling from the points) and sends one improved slot version per
run.  Use it to test the machinery; it is what the tests use.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECTS = ("test_home_v13_bench",)
LIGHT_COPY = ("project.samcloud.yml", "products/dxf", "products/assistant", "products/bim", "products/georeference.json",
              "lines3d")
LIGHT_LINK = ("products/classified",)
OUTDOOR_COPY = ("products/environment",)
PHOTO_LINK = ("products/dense", "processing_cache/dense/sparse", "processing_cache/dense/images")
FAKE_CREDS = {"openai_api_key": "sk-fake-optimize-loop-0000"}  # placeholder for the in-process fake provider only


# --------------------------------------------------------------------------------------------------- workspace
def _projects_root() -> Path:
    from samcloud.core.paths import PROJECTS_DIRECTORY

    return Path(PROJECTS_DIRECTORY)


def resolve_project(raw: str) -> Path:
    path = Path(raw)
    if path.is_dir():
        return path.resolve()
    candidate = _projects_root() / raw
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(f"project not found: {raw}")


def default_work_root(source: Path) -> Path:
    anchor = Path(source.resolve().anchor or "/")
    return anchor / "SAMcloud_optimize"


def _link_or_copy(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return "present"
    try:
        os.link(source, target)
        return "linked"
    except OSError:
        shutil.copy2(source, target)
        return "copied"


def _copy_tree(source: Path, target: Path) -> int:
    count = 0
    for path in source.rglob("*"):
        if path.is_file():
            out = target / path.relative_to(source)
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                shutil.copy2(path, out)
                count += 1
    return count


def prepare_workspace(source: Path, work_root: Path | None = None, *, photos: bool = False,
                      log: Callable[[str], None] = print) -> Path:
    """A light work copy of ``source`` (see the module doc); an existing one is reused (files present are kept, so
    the script library and the history of earlier loops on it stay).  Never writes into ``source``."""
    from samcloud.assistant.scripts.tournament import project_kind_of

    source = Path(source).resolve()
    work_root = Path(work_root) if work_root is not None else default_work_root(source)
    target = (work_root / f"{source.name}_opt").resolve()
    if target == source or source in target.parents:
        raise ValueError("the workspace must not be inside the source project")
    target.mkdir(parents=True, exist_ok=True)
    kind = project_kind_of(source)
    copies = list(LIGHT_COPY) + (list(OUTDOOR_COPY) if kind == "outdoor" else [])
    links = list(LIGHT_LINK) + (list(PHOTO_LINK) if photos else [])
    stats = {"copied": 0, "linked": 0}
    for relative in copies:
        path = source / relative
        if path.is_dir():
            stats["copied"] += _copy_tree(path, target / relative)
        elif path.is_file() and not (target / relative).exists():
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / relative)
            stats["copied"] += 1
    for relative in links:
        path = source / relative
        files = [path] if path.is_file() else (list(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [])
        for item in files:
            state = _link_or_copy(item, target / item.relative_to(source))
            stats["linked" if state == "linked" else "copied"] += 1 if state != "present" else 0
    reports = source / "reports"
    if reports.is_dir():  # top-level report files + the bench frame offset (small)
        for item in list(reports.glob("*.json")) + list((reports / "bench").glob("frame_offset*.json")):
            out = target / item.relative_to(source)
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, out)
                stats["copied"] += 1
    info = {"source": str(source), "workspace": str(target), "kind": kind, "photos": photos, **stats,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (target / "optimize_workspace.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"workspace {target}: {stats['copied']} files copied, {stats['linked']} hard-linked")
    return target


def scopes_of(project: Path, kind: str) -> list[str]:
    if kind == "outdoor":
        return ["site"]
    return sorted(path.name for path in (project / "products" / "dxf").glob("level_*") if path.is_dir()) or ["level_1"]


# ----------------------------------------------------------------------------------------------- overlay
@contextlib.contextmanager
def tournament_overlay(extra: Path | None, out_dir: Path, settings: dict[str, Any] | None = None) -> Iterator[Path]:
    """``SAMCLOUD_CONFIG_OVERLAY`` for this process: ``ai_assistant.scripts_tournament: true`` (+ ``settings`` in the
    ``ai_assistant`` section, + the ``extra`` overlay file)."""
    from samcloud.core.configuration import CONFIG_OVERLAY_ENV, deep_merge, load_yaml
    import yaml

    data: dict[str, Any] = {}
    if extra is not None:
        data = load_yaml(Path(extra))
    data = deep_merge(data, {"ai_assistant": {**dict(settings or {}), "scripts_tournament": True}})
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "optimize_overlay.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    previous = os.environ.get(CONFIG_OVERLAY_ENV)
    os.environ[CONFIG_OVERLAY_ENV] = str(path)
    try:
        yield path
    finally:
        if previous is None:
            os.environ.pop(CONFIG_OVERLAY_ENV, None)
        else:
            os.environ[CONFIG_OVERLAY_ENV] = previous


# --------------------------------------------------------------------------------------------- fake provider
class FakeReviewProvider:
    """Deterministic in-process provider for the loop's machinery test (no network, no cost).

    Per run (``start_run(n)``): answers every batch with an empty REVIEW line; in the first batch that lists a room it
    makes one correction (``set_room_heights ceiling_from_points``); on the first request that offers
    ``improve_slot_script`` it sends one improved version of the first slot of the EXPERT SCRIPTS block (a different
    generic variant per run)."""

    name = "fake"

    def __init__(self) -> None:
        self.run = 0
        self.improved = False
        self.corrected = False
        self.requests = 0
        self.calls: list[dict[str, Any]] = []
        self.correction_params: dict[str, Any] = {"ceiling_from_points": True}

    def start_run(self, number: int) -> None:
        self.run, self.improved, self.corrected = int(number), False, False

    def list_models(self) -> list[Any]:
        return [self.model_info("fake-model")]

    def model_info(self, model: str) -> Any:
        from samcloud.assistant.providers.base import ModelInfo

        return ModelInfo(model, True, False, 0.0, 0.0, context_length=131072)

    def test_connection(self, model: str | None) -> Any:  # pragma: no cover - protocol completeness
        return True

    @staticmethod
    def variant_code(slot_name: str, run: int) -> str:
        """A generic improved version per slot and run (different code and behaviour per run)."""
        threshold = 10 + 10 * int(run)
        if slot_name == "ceiling":
            flat = "True" if run % 2 == 0 else "False"
            return (
                "def run(evidence):\n"
                "    ops = []\n"
                f"    need = max(evidence['params'].get('min_points', 50), {threshold})\n"
                "    for room in evidence.get('focus', []):\n"
                "        points = room.get('points') or []\n"
                "        ceiling = [p for p in points if len(p) > 3 and p[3] in (3, 4, 5, 6)]\n"
                "        if room.get('point_count', len(points)) >= need:\n"
                "            params = {'ceiling_from_points': True}\n"
                f"            if {flat}:\n"
                "                params['flat'] = True\n"
                "            ops.append({'op': 'set_room_heights', 'target': room['id'], 'params': params,\n"
                "                        'reason': 'ceiling measured from %d ceiling points' % len(ceiling)})\n"
                "    return ops\n")
        return (
            "def run(evidence):\n"
            "    ops = []\n"
            f"    need = {threshold}\n"
            "    for element in evidence.get('focus', []):\n"
            "        if element.get('point_count', 0) >= need and element.get('hotspots'):\n"
            "            ops.append({'op': evidence['ops'][0], 'target': element['id'], 'params': {}, 'reason': 'hotspot'})\n"
            "    return ops[:3]\n")

    def chat(self, messages: list[Any], tools: list[Any], *, model: str, max_tokens: int, timeout: float) -> Any:
        from samcloud.assistant.providers.base import ChatMessage, ChatResponse, ToolCall, Usage

        self.requests += 1
        names = [getattr(spec, "name", "") for spec in tools]
        last = messages[-1] if messages else None
        usage = Usage(800, 120)

        def reply(message: Any) -> Any:
            return ChatResponse(message, usage, "tool_use" if message.tool_calls else "end_turn", model)

        if last is not None and getattr(last, "role", "") == "tool":  # answer after our own tool call
            return reply(ChatMessage("assistant", "Done.\nREVIEW " + json.dumps({"elements": [], "suggestions": []})))
        system = str(getattr(messages[0], "content", "") or "") if messages else ""
        if not self.improved and "improve_slot_script" in names:
            listed = re.findall(r"- slot ([a-z_]+) \(", system)
            if listed:
                self.improved = True
                slot_name = "ceiling" if "ceiling" in listed else listed[0]  # the slot it has a real variant for
                arguments = {"slot": slot_name, "code": self.variant_code(slot_name, self.run),
                             "rationale": f"generic variant {self.run}: use the measured points before changing the element"}
                self.calls.append({"run": self.run, "tool": "improve_slot_script", "slot": slot_name})
                return reply(ChatMessage("assistant", "", [ToolCall(f"fake_{self.requests}", "improve_slot_script", arguments)]))
        prompt = str(getattr(last, "content", "") or "")
        rooms = re.findall(r'"id"\s*:\s*"(R\d{3})"', prompt)
        if not self.corrected and rooms and "set_room_heights" in names:
            self.corrected = True
            self.calls.append({"run": self.run, "tool": "set_room_heights", "target": rooms[0]})
            arguments = {"target": rooms[0], **self.correction_params, "reason": "ceiling height measured from the points"}
            return reply(ChatMessage("assistant", "", [ToolCall(f"fake_{self.requests}", "set_room_heights", arguments)]))
        return reply(ChatMessage("assistant", "Done.\nREVIEW " + json.dumps({"elements": [], "suggestions": [], "lessons": []})))


@contextlib.contextmanager
def provider_patch(provider: Any) -> Iterator[None]:
    """Route ``get_provider`` of the review to ``provider`` (fake runs only)."""
    from samcloud.assistant.providers import base

    original = base.get_provider
    base.get_provider = lambda name, settings, creds: provider  # type: ignore[assignment]
    try:
        yield
    finally:
        base.get_provider = original  # type: ignore[assignment]


def review_settings(provider: str, model: str | None) -> tuple[Any, dict[str, Any]]:
    from dataclasses import replace

    from samcloud.assistant.credentials import load_ai_credentials
    from samcloud.assistant.settings import load_settings

    settings = load_settings()
    if provider == "fake":
        settings = replace(settings, enabled=True, auto_review=True, provider="openai", model=model or "fake-model",
                           cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0, review_photos=False)
        return settings, dict(FAKE_CREDS)
    from samcloud.bench.settings import fixed_benchmark_model

    chosen = model if model is not None else settings.model if settings.provider == provider else ""
    _, chosen = fixed_benchmark_model(provider, chosen)
    settings = replace(settings, enabled=True, auto_review=True, provider=provider, model=chosen)
    return settings, load_ai_credentials()


# --------------------------------------------------------------------------------------------------- harvest
def classify_op(op: dict[str, Any], rows: dict[str, dict[str, Any]], kind: str) -> str:
    """The slot an AI correction belongs to: a slot whose ops contain the op and whose focus selects the target
    element (else the first slot with the op, else ``"none"``)."""
    from samcloud.assistant.scripts.slots import OPS, slots_for

    name = str(op.get("op") or "")
    row = rows.get(str(op.get("target") or ""))
    fallback = None
    for slot in slots_for(kind, OPS):
        if not slot.allows(name) or not slot.ops:
            continue
        if row is not None and slot.selects(row):
            return slot.name
        fallback = fallback or slot.name
    return fallback or "none"


def ai_corrections(project: Path, scope: str, kind: str, edit_ids: list[str]) -> list[dict[str, Any]]:
    """The ops of the review's own edits (``source = ai_review``) with their slot."""
    from samcloud.assistant.review import _domain
    from samcloud.assistant.history import History

    domain = _domain(project, scope, kind)
    try:
        rows = {str(row["id"]): dict(row) for row in domain.element_list(model=domain.load_base()) if row.get("id")}
    except Exception:  # noqa: BLE001
        rows = {}
    history = History.load(project, scope, domain.history_backend())
    out = []
    for record in history.data.get("edits") or []:
        if str(record.get("id")) not in set(edit_ids) or record.get("source") != "ai_review":
            continue
        for op in record.get("ops") or []:
            out.append({"edit": record.get("id"), "op": op.get("op"), "target": op.get("target"),
                        "slot": classify_op(op, rows, kind)})
    return out


def harvest(corrections_by_run: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Counts by op type and slot, the recurring ones (seen in >= 2 runs) and the slots ranked by corrections."""
    by_op: dict[str, int] = {}
    by_slot: dict[str, int] = {}
    runs_of: dict[str, set[int]] = {}
    for index, corrections in enumerate(corrections_by_run, start=1):
        for item in corrections:
            key = f"{item['slot']}:{item['op']}"
            by_op[str(item["op"])] = by_op.get(str(item["op"]), 0) + 1
            by_slot[str(item["slot"])] = by_slot.get(str(item["slot"]), 0) + 1
            runs_of.setdefault(key, set()).add(index)
    recurring = sorted(({"slot": key.split(":")[0], "op": key.split(":")[1], "runs": sorted(runs)}
                        for key, runs in runs_of.items() if len(runs) >= 2), key=lambda row: (-len(row["runs"]), row["slot"]))
    systematic = [{"slot": slot, "corrections": count} for slot, count in sorted(by_slot.items(), key=lambda kv: -kv[1])
                  if slot != "none"]
    return {"by_op": by_op, "by_slot": by_slot, "recurring": recurring, "systematically_wrong": systematic}


def _head(values: dict[str, Any] | None) -> dict[str, Any]:
    values = values or {}
    return {"total": values.get("score"), "realism": values.get("realism"), "hygiene": values.get("hygiene")}


def curve_point(run: int, project: str, tournament: dict[str, Any] | None, report: Any) -> dict[str, Any]:
    heads = (tournament or {}).get("headlines") or {}
    return {"run": run, "project": project,
            "pipeline_v0": _head(heads.get("v0")),
            "scripts_only": _head(heads.get("scripts")) if heads.get("scripts") else _head(heads.get("v0")),
            "scripts_ai": {"total": getattr(report, "score_after", None), "realism": getattr(report, "realism_after", None),
                           "hygiene": getattr(report, "hygiene_after", None)}}


def undo_run(project: Path, scope: str, kind: str, edit_ids: list[str], log: Callable[[str], None]) -> int:
    from samcloud.assistant.history import History
    from samcloud.assistant.review import _domain

    domain = _domain(project, scope, kind)
    undone = 0
    for edit_id in reversed([item for item in edit_ids if item]):
        try:
            History.load(project, scope, domain.history_backend()).undo(edit_id)
            undone += 1
        except Exception as error:  # noqa: BLE001 - an edit already gone stays gone
            log(f"undo {edit_id}: {type(error).__name__}: {error}")
    return undone


# ------------------------------------------------------------------------------------------------------ loop
def run_loop(projects: list[str], *, runs: int = 3, provider: str = "fake", model: str | None = None,
             workspace: str = "light", work_root: Path | None = None, report_dir: Path | None = None,
             holdouts: list[str] | None = None, holdout_refresh: bool = True, holdout_score: bool = False,
             overlay: Path | None = None, photos: bool = False, keep_edits: bool = False,
             log: Callable[[str], None] = print, fake: FakeReviewProvider | None = None) -> dict[str, Any]:
    """The loop of the module doc; returns the summary (also written to ``<report-dir>/<loop>_summary.json``)."""
    from samcloud.assistant import review
    from samcloud.assistant.scripts import library, tournament
    from samcloud.assistant.scripts.config import load_script_settings
    from samcloud.assistant.scripts.slots import SLOTS

    loop_id = time.strftime("%Y%m%d_%H%M%S")
    report_dir = Path(report_dir) if report_dir is not None else REPO_ROOT / "reports" / "ai_harvest"
    report_dir.mkdir(parents=True, exist_ok=True)
    sources = [resolve_project(name) for name in projects]
    targets = []
    for source in sources:
        if workspace == "inplace":
            targets.append(source)
        else:
            targets.append(prepare_workspace(source, work_root, photos=photos, log=log))
    curve: list[dict[str, Any]] = []
    corrections_by_run: list[list[dict[str, Any]]] = []
    timings: list[dict[str, Any]] = []
    files: list[str] = []
    hold_paths: list[Path] = []
    for name in holdouts or []:
        try:
            hold_paths.append(resolve_project(name))
        except FileNotFoundError:
            log(f"hold-out {name}: not found, skipped")
    extra_settings = {"scripts_holdout_projects": [path.name for path in hold_paths]} if holdouts is not None else {}
    with tournament_overlay(overlay, report_dir / f"{loop_id}_work", extra_settings):
        settings_scripts = load_script_settings()
        if not settings_scripts.scripts_tournament:
            raise RuntimeError("the tournament overlay did not switch scripts_tournament on")
        if holdout_refresh:
            paths = list(hold_paths)
            if holdouts is None:
                for name in tournament.holdout_names(settings_scripts):
                    try:
                        paths.append(resolve_project(name))
                    except FileNotFoundError:
                        log(f"hold-out {name}: not found, skipped")
            refreshed = tournament.refresh_holdouts(paths, settings=settings_scripts, score=holdout_score, log=log)
            log(f"hold-out evidence cached for {', '.join(refreshed) or 'none'}")
        settings, creds = review_settings(provider, model)
        model = settings.model
        fake_provider = fake or (FakeReviewProvider() if provider == "fake" else None)
        for number in range(1, max(1, int(runs)) + 1):
            if fake_provider is not None:
                fake_provider.start_run(number)
            run_corrections: list[dict[str, Any]] = []
            run_points: list[dict[str, Any]] = []
            run_tournaments: list[dict[str, Any]] = []
            started = time.monotonic()
            for target in targets:
                kind = tournament.project_kind_of(target) or "indoor"
                for scope in scopes_of(target, kind):
                    before = tournament.last_report(target, scope)
                    context = provider_patch(fake_provider) if fake_provider is not None else contextlib.nullcontext()
                    with context:
                        report = review.run_review(target, scope, kind=kind, settings=settings, creds=creds,
                                                   logger=lambda text: log(str(text)))
                    after = tournament.last_report(target, scope)
                    summary = after if after is not None and after != before else None
                    corrections = ai_corrections(target, scope, kind, list(report.edit_ids))
                    run_corrections.extend({**item, "project": target.name, "scope": scope} for item in corrections)
                    point = curve_point(number, f"{target.name}/{scope}", summary, report)
                    run_points.append(point)
                    run_tournaments.append({"project": target.name, "scope": scope, "review_status": report.status,
                                            "applied_edits": report.applied_edits, "tournament": summary})
                    if not keep_edits:
                        edits = list(report.edit_ids) + ([summary["edit_id"]] if summary and summary.get("edit_id") else [])
                        undone = undo_run(target, scope, kind, edits, log)
                        log(f"run {number} {target.name}/{scope}: {undone} edits undone (next run starts from v0)")
            seconds = round(time.monotonic() - started, 1)
            corrections_by_run.append(run_corrections)
            curve.extend(run_points)
            timings.append({"run": number, "seconds": seconds})
            payload = {"loop": loop_id, "run": number, "provider": provider, "model": model, "seconds": seconds,
                       "projects": [target.name for target in targets], "reviews": run_tournaments,
                       "corrections": run_corrections, "harvest": harvest(corrections_by_run), "curve": curve,
                       "fake_calls": [call for call in (fake_provider.calls if fake_provider else []) if call["run"] == number],
                       "library": {name: library.slot_summary(name) for name in SLOTS}}
            path = report_dir / f"{loop_id}_run{number}.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            files.append(str(path))
            log(f"run {number}/{runs}: {seconds:.0f} s, harvest {path}")
            if number == 1 and runs > 1:
                log(f"estimated time for the remaining {runs - 1} runs: {seconds * (runs - 1) / 60:.0f} min")
        library_state = {name: library.slot_summary(name) for name in SLOTS}
    summary = {"loop": loop_id, "runs": runs, "provider": provider, "projects": [str(target) for target in targets],
               "curve": curve, "timings": timings, "harvest": harvest(corrections_by_run), "library": library_state,
               "reports": files}
    path = report_dir / f"{loop_id}_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    summary["summary_path"] = str(path)
    log(f"optimisation loop {loop_id} done: {path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P3 optimisation loop: AI review runs with the expert-script tournament")
    parser.add_argument("--projects", nargs="+", default=list(DEFAULT_PROJECTS), help="bench projects (names or paths)")
    parser.add_argument("--runs", type=int, default=3, help="review runs per project (start with 3)")
    parser.add_argument("--provider", default="fake",
                        help="fake (in-process, no cost) | ollama | claude_code | anthropic | openai | openrouter")
    parser.add_argument("--model", default=None, help="model id (default: the provider's configured model)")
    parser.add_argument("--workspace", choices=("light", "inplace"), default="light")
    parser.add_argument("--work-root", type=Path, default=None, help="where the light work copies go")
    parser.add_argument("--report-dir", type=Path, default=None, help="default: reports/ai_harvest")
    parser.add_argument("--knowledge-dir", type=Path, default=None,
                        help="separate knowledge store (script library, lessons) for this loop (SAMCLOUD_AI_KNOWLEDGE_DIR)")
    parser.add_argument("--holdouts", nargs="*", default=None, help="hold-out projects (default: config)")
    parser.add_argument("--no-holdout-refresh", action="store_true")
    parser.add_argument("--holdout-score", action="store_true", help="add scorecard hotspots to the hold-out evidence")
    parser.add_argument("--overlay", type=Path, default=None, help="extra config overlay merged into the loop overlay")
    parser.add_argument("--photos", action="store_true", help="hard-link the dense photo model into the workspace")
    parser.add_argument("--keep-edits", action="store_true", help="do not undo a run's edits before the next run")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.knowledge_dir is not None:
        os.environ["SAMCLOUD_AI_KNOWLEDGE_DIR"] = str(Path(args.knowledge_dir).resolve())
    summary = run_loop(args.projects, runs=args.runs, provider=args.provider, model=args.model, workspace=args.workspace,
                       work_root=args.work_root, report_dir=args.report_dir, holdouts=args.holdouts,
                       holdout_refresh=not args.no_holdout_refresh, holdout_score=args.holdout_score,
                       overlay=args.overlay, photos=args.photos, keep_edits=args.keep_edits)
    print(json.dumps({key: summary[key] for key in ("loop", "summary_path", "timings")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
