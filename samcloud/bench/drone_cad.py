# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""P09c benchmark runner for the outdoor DRONE environment CAD-only path.

The P09c benchmark needs the drone/outdoor CAD variant, because its variants (``cad_snap``, the
``drone_outdoor`` config and the outdoor model builders) live in the environment chain.  The generic
``samcloud.engine.auto_dxf`` entry point runs the ortho indoor plan path and would ignore the drone and
``cad_snap`` configuration.  This module therefore drives ``samcloud.drone.run_environment`` directly with
the effective, overlay-aware drone config and a small step set, exporting only IFC + DXF for
``--mode scripts`` (``cad_only``) and optionally enabling the AI review for ``--mode ai``.

Heavy imports are lazy so ``python -m samcloud.bench.drone_cad --help`` stays fast.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

#: Steps the benchmark re-runs: buildings feed the scene, which the export and QA read.  The closure over
#: ``samcloud.drone.run_environment.DEPENDENCIES`` adds nothing else for these names.
DRONE_STEPS = "buildings,scene,ai_review,export,qa"

#: Exact prefix of the machine-readable result line scanned by ``samcloud.bench.measure``.
RESULT_PREFIX = "BENCH_DRONE_CAD_RESULT="


def load_bench_drone_config(project: Path | str) -> dict[str, Any]:
    """Effective ``drone_outdoor`` config for a benchmark run.

    ``samcloud.drone.contracts.load_drone_config`` reads the YAML directly and ignores
    ``SAMCLOUD_CONFIG_OVERLAY``, so the overlay is applied here (``drone_outdoor`` section), followed by the
    project's own settings (``products/environment/settings.json``).  This mirrors what
    ``run_environment`` does for its default config, plus the benchmark overlay.
    """
    from samcloud.core.configuration import apply_config_overlay
    from samcloud.drone.contracts import load_drone_config
    from samcloud.drone.project_settings import apply_overrides

    config = load_drone_config()
    config = apply_config_overlay("drone_outdoor.yaml", config)
    return apply_overrides(config, project)


def _step_view(raw_steps: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Reduce the run state's step entries to JSON-safe ``status``/``seconds``/``error`` records."""
    steps: dict[str, dict[str, Any]] = {}
    for name, entry in raw_steps.items():
        if not isinstance(entry, dict):
            continue
        steps[str(name)] = {
            "status": entry.get("status"),
            "seconds": entry.get("seconds"),
            "error": entry.get("error"),
        }
    return steps


def _active_steps(steps: str | list[str] | tuple[str, ...]) -> list[str]:
    """Requested environment steps plus their descendants, using the pipeline's own dependency graph.

    Mirrors ``samcloud.drone.run_environment``: repeatedly add step ``Y`` when any of
    ``DEPENDENCIES[Y]`` is active, so a run that also re-exports (``export``/``qa``) is judged on
    every step the pipeline actually executes for that request.  The import is lazy to keep
    ``--help`` fast.
    """
    from samcloud.drone.run_environment import DEPENDENCIES, STEPS

    if isinstance(steps, str):
        requested = [part.strip() for part in steps.split(",") if part.strip()]
    else:
        requested = [str(part) for part in steps]
    active = {name for name in requested if name in STEPS}
    changed = True
    while changed:
        changed = False
        for name, dependencies in DEPENDENCIES.items():
            if name not in active and any(item in active for item in dependencies):
                active.add(name)
                changed = True
    return sorted(active)


def _json_safe_paths(values: Any) -> Any:
    """Stringify path-like mapping values so the summary is JSON-safe (``published`` holds ``Path`` objects)."""
    if not isinstance(values, dict):
        return values
    return {str(key): str(value) for key, value in values.items()}


def _review_view(raw_steps: dict[str, Any]) -> dict[str, Any]:
    """Subset of the ``ai_review`` step outputs recorded in the benchmark summary."""
    entry = raw_steps.get("ai_review")
    outputs = entry.get("outputs") if isinstance(entry, dict) else None
    if not isinstance(outputs, dict):
        return {}
    keys = (
        "status",
        "reason",
        "provider",
        "model",
        "applied_edits",
        "rejected_edits",
        "cost_usd",
        "seconds",
    )
    return {key: outputs.get(key) for key in keys if key in outputs}


def run_drone_cad(
    project: Path | str,
    *,
    steps: str | list[str] | tuple[str, ...] = DRONE_STEPS,
    cad_only: bool = True,
    ai_review: bool = False,
    ai_provider: str | None = None,
    ai_model: str | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run the environment CAD path for a drone benchmark project and return a JSON-safe summary.

    ``completed`` is true only when every step active for this invocation (the requested steps plus
    their ``run_environment`` descendants) is ``done`` and the export actually published a DXF file
    (``export.outputs.published["dxf"]`` exists on disk and ``export.outputs.publish_error`` is
    absent).  Stale ``failed`` statuses of steps that were not part of this run never fail it.  When
    ``ai_review`` is true, the review report must also be ``ok`` or ``no_changes``; a review that was
    skipped by a cad-only/scripts run does not fail completion.  Each step is reported as ``status``
    / ``seconds`` / ``error``; the active failed and not-done steps are listed in ``failed_steps`` /
    ``incomplete_steps``.  The heavy ``run_environment`` import happens here, not at module import
    time.
    """
    from samcloud.drone.run_environment import run_environment

    project = Path(project)
    if ai_review:
        from samcloud.bench.settings import fixed_benchmark_model

        ai_provider, ai_model = fixed_benchmark_model(ai_provider, ai_model, project)
    config = load_bench_drone_config(project)
    result = run_environment(
        project,
        config=config,
        steps=steps,
        resume=resume,
        cad_only=cad_only,
        ai_review=ai_review,
        ai_provider=ai_provider,
        ai_model=ai_model,
    )
    raw_steps = result.get("steps") or {}
    if not isinstance(raw_steps, dict):
        raw_steps = {}
    step_entries = _step_view(raw_steps)
    active_steps = _active_steps(steps)
    active_set = set(active_steps)

    failed_steps = [
        name
        for name in active_steps
        if step_entries.get(name, {}).get("status") == "failed"
    ]
    incomplete_steps = [
        name
        for name in active_steps
        if step_entries.get(name, {}).get("status") != "done"
    ]
    errors = {
        name: str(step_entries[name].get("error") or "step failed")
        for name in failed_steps
    }

    export_entry = raw_steps.get("export")
    export_outputs = (
        export_entry.get("outputs") if isinstance(export_entry, dict) else None
    )
    if not isinstance(export_outputs, dict):
        export_outputs = {}
    published_raw = export_outputs.get("published")
    published = (
        _json_safe_paths(published_raw) if isinstance(published_raw, dict) else {}
    )
    publish_error = export_outputs.get("publish_error")
    published_dxf = published.get("dxf")
    dxf_published = bool(published_dxf) and Path(str(published_dxf)).is_file()

    review = _review_view(raw_steps)

    completed = not incomplete_steps and dxf_published and publish_error is None
    if ai_review:
        completed = completed and review.get("status") in ("ok", "no_changes")

    return {
        "completed": completed,
        "steps": step_entries,
        "active_steps": active_steps,
        "out_dir": result.get("out_dir"),
        "failed_steps": failed_steps,
        "incomplete_steps": incomplete_steps,
        "errors": errors,
        "published": published,
        "publish_error": publish_error,
        "review": review,
        "config_overlay": os.environ.get("SAMCLOUD_CONFIG_OVERLAY") or None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the drone environment CAD-only path for a benchmark project."
    )
    parser.add_argument(
        "--project", required=True, help="path of the benchmark project"
    )
    parser.add_argument(
        "--steps", default=DRONE_STEPS, help="comma separated environment steps to run"
    )
    parser.add_argument(
        "--cad-only",
        action="store_true",
        help="export step writes only IFC + DXF and publishes them",
    )
    parser.add_argument(
        "--ai-review",
        choices=("0", "1"),
        default="0",
        help="automatic AI review off (0) / on (1) for this run",
    )
    parser.add_argument(
        "--ai-provider", default=None, help="AI provider for this run only"
    )
    parser.add_argument("--ai-model", default=None, help="AI model for this run only")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore completed checkpoints and start the requested steps again",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: print the machine-readable result line and the human JSON, return 0 on completion."""
    args = build_parser().parse_args(argv)
    result = run_drone_cad(
        args.project,
        steps=args.steps,
        cad_only=bool(args.cad_only),
        ai_review=args.ai_review == "1",
        ai_provider=args.ai_provider,
        ai_model=args.ai_model,
        resume=not args.no_resume,
    )
    # The sentinel is parsed by the parent process from the child pipe: keep it pure ASCII so a
    # non-ASCII console code page or configured path can never corrupt/abort it.
    print(RESULT_PREFIX + json.dumps(result, ensure_ascii=True, default=str))
    try:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except UnicodeEncodeError:
        print(json.dumps(result, ensure_ascii=True, indent=2, default=str))
    return 0 if result.get("completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
