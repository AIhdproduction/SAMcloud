# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic final stage "DXF/IFC export" (workflow step 8) after a successful processing run.

The stage runs the same background jobs the DXF/IFC page starts (``samcloud.dxf.jobs``): indoor projects detect
their storeys first when none are stored or when the stored, automatically detected ones belong to an older cloud
(a re-classify; storeys edited on the page are kept), then ``run_all`` runs once per storey; outdoor projects run
``run_all`` once for the site. Every problem is recorded (``reports/auto_dxf.json``, a WARNING in ``reports/run_summary.txt``,
``reports/dxf_run_metrics.json`` written by the jobs) and never marks the processing run failed.

AI review: each indoor ``run_all`` job includes the automatic AI review of the user's AI settings
(``samcloud.dxf.ai_review``). Its one-line token summary per storey is collected as ``ai_review`` / ``ai_review_lines``
in ``reports/auto_dxf.json``, written into ``reports/run_summary.txt`` (``INFO [AI review] ...``) and printed to the
pipeline log; while a review runs, the progress detail says so (``"<storey> (1/2): AI review"``).

Time accounting: the pipeline finalises ``run_metrics*.json`` before this stage starts, so its ``total_seconds``
never contains the DXF/IFC time; the home page adds ``dxf_run_metrics.json`` on top.

Standalone, for a finished project::

    python -m samcloud.engine.auto_dxf --project <project directory>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from samcloud.assistant import limit_wait
from samcloud.drone.env_job import follow_ai

STAGE_TEXT = "DXF/IFC export"
REVIEW_DETAIL = "AI review"
"""Progress detail suffix while the AI review of a storey runs (translated via ``ai_review.progress_level``)."""
"""English progress text of the stage (translated for display through ``workflow.stage.dxf_ifc``)."""

WARNING_MARKER = "[auto DXF/IFC]"
REPORT_NAME = "auto_dxf.json"
SITE_LATER_ENV = "SAMCLOUD_SITE_LATER"


def auto_dxf_enabled(settings: dict[str, Any] | None) -> bool:
    """Project setting ``workflow.auto_dxf``; a missing key (older projects) means ON."""
    workflow = (settings or {}).get("workflow", {}) if isinstance(settings, dict) else {}
    value = workflow.get("auto_dxf", True) if isinstance(workflow, dict) else True
    return bool(value)


def pipeline_run_completed(project_dir: Path, not_before: float | None = None) -> bool:
    """True when reports/run_metrics.json says "Completed" (and, with ``not_before``, was written by this run)."""
    try:
        data = json.loads((Path(project_dir) / "reports" / "run_metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("status") != "Completed":
        return False
    if not_before is None:
        return True
    try:
        started = datetime.fromisoformat(str(data.get("started_at"))).timestamp()
    except ValueError:
        return False
    return started >= not_before - 1.0


def select_levels(controller: Any) -> list[str | None]:
    """Run targets: the checked storeys for indoor projects (as the review page offers them), ``[None]`` outdoors."""
    if controller.mode == "indoor":
        return [str(level["id"]) for level in controller.checked_levels()]
    return [None]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_progress(progress_file: Path | None, stage: str, detail: str = "") -> None:
    """Update progress.json in place: steps 1-6 stay complete (100 %), only stage text and detail change."""
    if progress_file is None:
        return
    payload = _read_json(progress_file)
    payload.update({"percent": 100.0, "stage": stage, "detail": detail, "stage_key": None, "updated_at": time.time()})
    payload.setdefault("started_at", time.time())
    if stage != STAGE_TEXT:
        payload.update(export_until=None, eta_seconds=0.0)
    elif not payload.get("export_until") and payload.get("export_seconds"):  # expected end, planned with the run
        payload["export_until"] = time.time() + sum(payload["export_seconds"].values())
    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def _add_warning(project_dir: Path, message: str) -> None:
    """Replace the automatic-stage warning in run_summary.txt (and the run's timestamped copy)."""
    reports = Path(project_dir) / "reports"
    run_id = _read_json(reports / "run_metrics.json").get("run_id")
    names = ["run_summary.txt"] + ([f"run_summary_{run_id}.txt"] if run_id else [])
    for name in names:
        path = reports / name
        if not path.is_file():
            continue
        try:
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if WARNING_MARKER not in line]
            while lines and not lines[-1].strip():
                lines.pop()
            if message:
                lines += ["", f"WARNING {WARNING_MARKER} {message}"]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass


def _combine_metrics(project_dir: Path, runs: list[dict[str, Any]], levels: list[str | None]) -> None:
    """Several storeys overwrite dxf_run_metrics.json one after another; leave one record covering all of them."""
    if len(runs) < 2:
        return
    from samcloud.dxf.jobs import write_dxf_run_metrics

    steps: dict[str, float] = {}
    seen_levels: set[str | None] = set()
    ran_steps: set[str] = set()
    reused_steps: set[str] = set()
    for run in runs:
        run_level = run.get("level")
        repeat = run_level in seen_levels
        seen_levels.add(run_level)
        run_reused = set(run.get("reused_steps") or ())
        for name, seconds in (run.get("step_seconds") or {}).items():
            secs = float(seconds)
            if repeat and name in run_reused and secs > 0:
                continue  # already counted for this storey earlier in the same batch
            steps[name] = round(steps.get(name, 0.0) + secs, 3)
            if secs > 0:
                ran_steps.add(name)
            elif name in run_reused:
                reused_steps.add(name)
    reused_only = sorted(reused_steps - ran_steps)
    waited = sum(float(run.get("limit_wait_seconds") or 0.0) for run in runs)
    all_done = all(run.get("status") == "completed" for run in runs) and len(runs) == len(levels)
    reviews = [{"level": run.get("level"), **run["ai_review"]} for run in runs if isinstance(run.get("ai_review"), dict)]
    write_dxf_run_metrics(project_dir, {
        **({"ai_review": reviews} if reviews else {}),
        "action": "run_all",
        "level": None,
        "levels": [run.get("level") for run in runs],
        "status": "completed" if all_done else "failed",
        "started_at": runs[0].get("started_at"),
        "finished_at": runs[-1].get("finished_at"),
        "total_seconds": round(sum(float(run.get("total_seconds") or 0.0) for run in runs), 3),
        **({"limit_wait_seconds": round(waited, 1)} if waited else {}),
        "step_seconds": steps,
        **({"reused_steps": reused_only} if reused_only else {}),
    })


def _stale_levels_reason(project_dir: Path, las: Path) -> str | None:
    """Reason to detect the stored storeys again (see samcloud.dxf.jobs.levels_redetect_reason), None to keep them."""
    from samcloud.dxf.jobs import NO_LEVELS_STORED, levels_redetect_reason

    reason = levels_redetect_reason(project_dir, las)
    return None if reason == NO_LEVELS_STORED else reason


def _run_job(runner: Any, action: str, las: Path, mode: str, source: str, level: str | None,
             on_tick: Any = None, review: dict[str, Any] | None = None, force: bool = True) -> int:
    """Start one DXF job exactly like the page (DxfJobRunner) and wait for it; returns the exit code.

    ``on_tick(stage)`` is called about every two seconds with the job's current stage text while it runs. ``review``
    (``ai_review`` / ``ai_provider`` / ``ai_model`` / ``ai_review_fresh`` / ``ai_second_pass``, only the given ones) fixes the AI review of a
    run_all job."""
    options: dict[str, Any] = {"source": source, "variant": "ortho"} if action == "run_all" else {}
    if action == "run_all" and review:
        options.update({key: value for key, value in review.items() if value is not None})
    os.environ[SITE_LATER_ENV] = "1"  # the surroundings follow once after all storeys, not with each of them
    try:
        process = runner.start(action, las=las, level=level, mode=mode, force=force, **options)
    finally:
        os.environ.pop(SITE_LATER_ENV, None)
    if on_tick is None:
        return int(process.wait())
    while True:
        try:
            return int(process.wait(timeout=2.0))
        except subprocess.TimeoutExpired:
            try:
                on_tick(str((runner.status() or {}).get("stage") or ""))
            except Exception:  # noqa: BLE001 - progress display only
                pass
        except TypeError:  # a process object without the timeout argument
            return int(process.wait())


def _needs_adjacent_storeys(project_dir: Path, level: str | None) -> bool:
    """True when the storeys computed after ``level`` confirm windows its plan does not have yet (or no longer confirm them)."""
    from samcloud.bim.openings3d.storeywindows import storey_windows_current

    return level is not None and not storey_windows_current(project_dir, level)


def _review_ticker(progress_path: Path | None, detail: str) -> Any:
    """``on_tick`` that shows "<detail>: AI review" in progress.json while the job's AI review step runs."""
    shown = {"detail": detail}

    def tick(stage: str) -> None:
        from samcloud.dxf.ai_review import STEP_NAME

        wanted = f"{detail}: {REVIEW_DETAIL}" if f": {STEP_NAME} " in f"{stage} " or stage.startswith(STEP_NAME) else detail
        if wanted != shown["detail"]:
            shown["detail"] = wanted
            _write_progress(progress_path, STAGE_TEXT, wanted)

    return tick


def outdoor_detail(text: str, usual: str = "") -> str:
    """Detail in progress.json for what the AI of the outdoor chain reports: its wait for the usage limit word by word,
    otherwise only that it works; ``usual`` while it does nothing."""
    return text if text.startswith("waiting for the Claude usage limit") else REVIEW_DETAIL if text else usual


def _outside(project_dir: Path, review: dict[str, Any]) -> dict[str, Any] | None:
    """The surroundings of a capture with both sides (:func:`samcloud.scan_cad.outdoor.build_site`); None for every other project."""
    from samcloud.scan_cad.project import is_combined

    if not is_combined(project_dir):
        return None
    from samcloud.scan_cad.outdoor import build_site

    return build_site(project_dir, review)


def _collect_reviews(result: dict[str, Any], runs: list[dict[str, Any]], project_dir: Path) -> None:
    """Copy the AI review report of every run into the result and run_summary.txt (one line per storey)."""
    reviews: list[dict[str, Any]] = []
    for run in runs:
        review = run.get("ai_review") if isinstance(run, dict) else None
        if isinstance(review, dict) and review:
            reviews.append({"level": run.get("level"), **review})
    from samcloud.dxf.ai_review import record_in_run_summary

    if not reviews:
        record_in_run_summary(project_dir, [])  # no stale review line of an earlier run
        return
    lines = [str(item.get("line") or "") for item in reviews if item.get("line")]
    result["ai_review"] = reviews
    result["ai_review_lines"] = lines
    incomplete = [item for item in reviews if item.get("status") == "incomplete"]
    if incomplete:
        result["ai_review_incomplete"] = [item.get("level") for item in incomplete]
        result["ai_review_incomplete_reason"] = "; ".join(
            f"{item.get('level')}: {item.get('reason') or item.get('stop_reason') or '-'}" for item in incomplete)
    record_in_run_summary(project_dir, lines)


@limit_wait.one_run()
def run_auto_dxf(project_dir: Path | str, *, progress_file: Path | str | None = None, ai_review: bool | None = None,
                 ai_provider: str | None = None, ai_model: str | None = None, ai_review_fresh: bool | str = False) -> dict[str, Any]:
    """Run the final DXF/IFC stage for a finished project and return the recorded result (never raises).

    ``ai_review`` / ``ai_provider`` / ``ai_model`` fix the AI review of every run_all job (CLI ``--ai-review 0|1``,
    ``--ai-provider``, ``--ai-model``); without them each job reads the project's ``settings.workflow.ai_review`` and
    the global AI settings itself. ``ai_review_fresh`` (CLI ``--ai-review-fresh 1``) makes every run_all job review
    afresh: earlier automatic-review edits are undone through the History first (user edits stay), the review stamp
    is ignored."""
    review = {"ai_review": ai_review, "ai_provider": ai_provider, "ai_model": ai_model,
              "ai_review_fresh": ai_review_fresh or None}
    project_dir = Path(project_dir).resolve()
    progress_path = Path(progress_file) if progress_file else project_dir / "reports" / "progress.json"
    started, waited_before = time.monotonic(), limit_wait.run_waited(project_dir)
    result: dict[str, Any] = {
        "status": "failed", "reason": "", "mode": None, "levels": [], "failed_levels": [],
        "started_at": datetime.now(timezone.utc).isoformat(), "total_seconds": 0.0,
    }
    runs: list[dict[str, Any]] = []
    levels: list[str | None] = []
    try:
        from samcloud.app.dxf_controller import DxfPageController
        from samcloud.dxf.jobs import dxf_run_metrics_path
        from samcloud.dxf.state import keep_previous_levels

        controller = DxfPageController(project_dir)
        las = controller.las_path
        result["mode"] = controller.mode
        if las is None or not Path(las).is_file():
            result.update(status="skipped", reason="no classified point cloud found")
        elif controller.blocked_message is not None:
            result.update(status="skipped", reason=controller.blocked_message)
        elif controller.profile_required:
            result.update(status="skipped", reason="the model profile of the point cloud is unknown (choose it on the DXF/IFC page)")
        else:
            mode, source, runner = controller.mode, controller.state.segment_source, controller.runner
            _write_progress(progress_path, STAGE_TEXT, "")
            levels = select_levels(controller)
            if mode == "indoor" and levels:
                stale = _stale_levels_reason(project_dir, Path(las))
                if stale:
                    # Re-classified cloud or improved detector: detected storeys are stale (user-edited ones are never replaced).
                    keep_previous_levels(project_dir, stale)
                    result["levels_redetected"] = stale
                    levels = []
            if mode == "indoor" and not levels:
                _write_progress(progress_path, STAGE_TEXT, "storeys")
                code = _run_job(runner, "prepare_levels", las, mode, source, None)
                controller.refresh_state()
                levels = select_levels(controller)
                if code != 0 or not levels:
                    result["reason"] = "detecting storeys failed" if code != 0 else "no storeys detected"
            if levels:
                from samcloud.dxf.ai_review import pin_run_model

                review["ai_provider"], review["ai_model"] = pin_run_model(
                    project_dir, True if ai_review_fresh and ai_review is None else ai_review, ai_provider, ai_model
                )
                for index, level in enumerate(levels, start=1):
                    label = level if level is not None else "site"
                    detail = f"{label} ({index}/{len(levels)})"
                    _write_progress(progress_path, STAGE_TEXT, detail)
                    code = _run_job(runner, "run_all", las, mode, source, level, on_tick=_review_ticker(progress_path, detail),
                                    review=review)
                    runs.append(_read_json(dxf_run_metrics_path(project_dir)))
                    result["levels"].append(label)
                    if code != 0:
                        result["failed_levels"].append(label)
                reruns = [level for level in levels if level not in result["failed_levels"] and _needs_adjacent_storeys(project_dir, level)] if len(levels) > 1 else []
                for level in reruns:
                    # Computed before the storey that confirms one of its windows: only the outdated steps run again.
                    detail = f"{level}: adjacent storeys"
                    _write_progress(progress_path, STAGE_TEXT, detail)
                    # A level the AI has reviewed in this run is not reviewed (and paid) again; its accepted edits are applied to the new plan.
                    # The AI co-decision stays on (the plan is drawn again, e.g. its room types) and reuses its answers.
                    reviewed = any(run.get("level") == level and (run.get("ai_review") or {}).get("status", "skipped") != "skipped" for run in runs)
                    code = _run_job(runner, "run_all", las, mode, source, level, on_tick=_review_ticker(progress_path, detail),
                                    review={**review, **({"ai_review": True if ai_review_fresh and ai_review is None else ai_review, "ai_review_fresh": None} if reviewed else {}),
                                            "ai_second_pass": "reviewed" if reviewed else "open"}, force=False)
                    rerun = _read_json(dxf_run_metrics_path(project_dir))
                    if reviewed:
                        rerun.pop("ai_review", None)  # "switched off" is no result: the review above counts
                    runs.append(rerun)
                    if code != 0:
                        result["failed_levels"].append(level)
                if reruns:
                    result["levels_updated"] = reruns
                _write_progress(progress_path, STAGE_TEXT, "outside")
                with follow_ai(project_dir / "products" / "scan_cad" / "outdoor",
                               lambda text: _write_progress(progress_path, STAGE_TEXT, outdoor_detail(text, "outside"))):
                    outside = _outside(project_dir, review)
                if outside is not None:
                    result["outside"] = {key: outside.get(key) for key in ("status", "reason", "total_seconds")}
                    result["warnings"] = outside["warnings"]
                    runs.append(outside)
                    if outside["status"] == "failed":
                        result["failed_levels"].append("site")
                _combine_metrics(project_dir, runs, [*levels, *reruns, *(["site"] if outside is not None else [])])
                try:
                    _collect_reviews(result, runs, project_dir)
                except Exception as error:  # noqa: BLE001 - the summary never fails the stage
                    result["ai_review_error"] = f"{type(error).__name__}: {error}"
                if result["failed_levels"]:
                    result["reason"] = "DXF/IFC export failed for: " + ", ".join(result["failed_levels"])
                else:
                    result["status"] = "completed"
    except Exception as error:  # the stage must never fail the processing run
        result.update(status="failed", reason=f"{type(error).__name__}: {error}")
    waited = limit_wait.run_waited(project_dir) - waited_before
    result["total_seconds"] = round(time.monotonic() - started - waited, 3)
    if waited:
        result["limit_wait_seconds"] = round(waited, 1)
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    try:
        (project_dir / "reports").mkdir(parents=True, exist_ok=True)
        (project_dir / "reports" / REPORT_NAME).write_text(json.dumps(result, indent=2), encoding="utf-8")
    except OSError:
        pass
    if result["status"] == "completed":
        _add_warning(project_dir, "; ".join(result.get("warnings") or []))
    else:
        verb = "skipped" if result["status"] == "skipped" else "failed"
        _add_warning(project_dir, f"DXF/IFC export {verb}: {result['reason']}. See products/dxf/job.log.")
    _write_progress(progress_path, "Complete", "")
    return result


def run_after_pipeline(project_dir: Path | str, *, progress_file: Path | str | None = None,
                       not_before: float | None = None) -> dict[str, Any] | None:
    """Pipeline hook: run the stage only when this run finished with status "Completed"."""
    if not pipeline_run_completed(Path(project_dir), not_before):
        return None
    print(f"\n{STAGE_TEXT} (automatic): started", flush=True)
    result = run_auto_dxf(project_dir, progress_file=progress_file)
    print(f"{STAGE_TEXT} (automatic): {result['status']} in {result['total_seconds']:.0f} s"
          + (f" - {result['reason']}" if result["reason"] else ""), flush=True)
    for line in result.get("ai_review_lines") or []:
        try:
            print(line, flush=True)
        except UnicodeEncodeError:  # pipeline log in a legacy code page
            print(str(line).encode("ascii", "replace").decode("ascii"), flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the automatic DXF/IFC export stage for a finished project")
    parser.add_argument("--project", required=True, type=Path, help="project directory")
    parser.add_argument("--ai-review", choices=["0", "1"], default=None, help="automatic AI review off (0) / on (1) for this run")
    parser.add_argument("--ai-provider", default=None, help="AI provider of the review for this run only (e.g. ollama, claude_code)")
    parser.add_argument("--ai-model", default=None, help="AI model of the review for this run only (empty = recommended)")
    parser.add_argument("--ai-review-fresh", choices=["0", "1", "open"], default=None,
                        help="1 = fresh AI review: undo the earlier automatic-review edits (undoable, user edits stay) and "
                             "ignore the review stamp; open = continue the last reviews with the elements they left open")
    args = parser.parse_args(argv)
    from samcloud.core.processes import record_run

    record_run(args.project / "products", "splat")
    result = run_auto_dxf(args.project, ai_review=None if args.ai_review is None else args.ai_review == "1",
                          ai_provider=args.ai_provider, ai_model=args.ai_model, ai_review_fresh="open" if args.ai_review_fresh == "open" else args.ai_review_fresh == "1")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"completed", "skipped"} else 1


if __name__ == "__main__":
    sys.exit(main())
