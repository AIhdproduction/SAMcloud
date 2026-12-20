#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""P0.9 benchmark harness CLI: measure a ``*_bench`` project and compare labels.

Examples::

    python -m samcloud.bench --setup
    python -m samcloud.bench --setup --source my_project_tag --name my_project_bench
    python -m samcloud.bench --project my_project_bench --mode measure --label baseline_measure
    python -m samcloud.bench --project my_project_bench --compare baseline_measure candidate
    python -m samcloud.bench --project my_project_bench --remeasure baseline_measure candidate
    python -m samcloud.bench --project my_project_bench --mode scripts --label trial \
        --set ortho_plan.walls.weak_pairs_exterior=true --refit-offset

``--setup`` alone creates the two fixed shadows; add ``--source``/``--name`` to create one arbitrary
shadow.  ``--mode scripts`` regenerates DXF/IFC without AI, ``--mode ai`` with the project's AI
override.  Reports are written to ``projects/<bench>/reports/bench/<label>.json`` and appended to
``reports/bench/ledger.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    """The benchmark command line parser (shared by ``python -m samcloud.bench`` and the wrapper)."""
    parser = argparse.ArgumentParser(
        description="Measure a benchmark shadow and judge candidates against a reference"
    )
    parser.add_argument(
        "--project", help="benchmark project name below projects/ or a project path"
    )
    parser.add_argument(
        "--mode",
        choices=("scripts", "ai", "measure"),
        help="regenerate (scripts/ai) or only measure",
    )
    parser.add_argument(
        "--label", help="report label (writes reports/bench/<label>.json)"
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help=(
            "create the fixed indoor and drone bench shadow projects, "
            "or one --source/--name shadow"
        ),
    )
    parser.add_argument(
        "--degrade",
        action="store_true",
        help=(
            "create a degraded *_degraded shadow from --source/--name "
            "(stratified subsample + targeted wall loss; source is never touched)"
        ),
    )
    parser.add_argument(
        "--degrade-keep",
        type=float,
        default=0.25,
        help="degraded cloud: share of points kept per class (default 0.25, e.g. 0.10)",
    )
    parser.add_argument(
        "--degrade-wall-drop",
        type=float,
        default=0.60,
        help="degraded cloud: share of wall points dropped in the 0.3-2.0 m band (default 0.60)",
    )
    parser.add_argument(
        "--degrade-seed",
        type=int,
        default=17,
        help="degraded cloud: random seed (default 17)",
    )
    parser.add_argument(
        "--ab-root",
        help="root folder for the new shadow (default: the repository projects folder)",
    )
    parser.add_argument(
        "--source",
        help=(
            "source project to shadow: a folder name below projects/ or a project path; "
            "use with --setup --name or --degrade --name"
        ),
    )
    parser.add_argument(
        "--name",
        help="new bench shadow name ending with '_bench' (or '_degraded' with --degrade)",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("LABEL_A", "LABEL_B"),
        help="compare two report labels of one project",
    )
    parser.add_argument(
        "--budget-s", type=float, default=90.0, help="scorecard time budget in seconds"
    )
    parser.add_argument(
        "--no-photos",
        action="store_true",
        help="skip the photo realism measurement of the scorecard (point-cloud realism and hygiene only)",
    )
    parser.add_argument(
        "--overlay",
        metavar="YAML",
        help="path to a config overlay file (top-level keys are config file stems)",
    )
    parser.add_argument(
        "--refit-offset",
        action="store_true",
        help=(
            "recompute the stored cloud-to-plan frame offset "
            "(reports/bench/frame_offset.json) instead of reusing it"
        ),
    )
    parser.add_argument(
        "--remeasure",
        nargs="+",
        action="append",
        default=[],
        metavar="LABEL",
        help=(
            "re-measure stored indoor label(s) with the fixed frame offset; "
            "labels without a stored snapshot/outputs are skipped"
        ),
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_values",
        metavar="KEY=VALUE",
        help=(
            "dotted config override, repeatable; the first path component is the config stem, "
            "e.g. --set ortho_plan.walls.weak_pairs_exterior=true or "
            "--set bim_openings.classify.weak_door_needs_wall=true"
        ),
    )
    return parser


def _find_compare_reports(
    labels: tuple[str, str], project: str | None
) -> tuple[Path, Path]:
    from samcloud.bench.measure import project_dir, report_path

    if project:
        root = project_dir(project)
        return report_path(root, labels[0]), report_path(root, labels[1])
    matches: list[tuple[Path, Path]] = []
    for folder in (REPO_ROOT / "projects").glob("*_bench"):
        first, second = report_path(folder, labels[0]), report_path(folder, labels[1])
        if first.is_file() and second.is_file():
            matches.append((first, second))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(
            f"no *_bench project has both labels {labels[0]!r} and {labels[1]!r}; pass --project"
        )
    raise SystemExit(
        "labels exist in several bench projects; pass --project to choose one"
    )


def _run_compare(args: argparse.Namespace) -> int:
    from samcloud.bench.compare import compare_paths, format_table, verdict_line

    first, second = _find_compare_reports(tuple(args.compare), args.project)
    comparison = compare_paths(first, second)
    print(format_table(comparison))
    print()
    print(verdict_line(comparison))
    return 0


def _run_setup() -> int:
    from samcloud.bench.setup import setup_bench_shadows

    results = setup_bench_shadows(REPO_ROOT / "projects")
    print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    return (
        0
        if all(item.get("status") in ("created", "present") for item in results)
        else 1
    )


def _resolve_source(raw: str) -> Path:
    """Resolve ``--source``: a path when absolute or containing a separator, else below projects/."""
    text = str(raw)
    path = Path(text)
    if path.is_absolute() or "/" in text or "\\" in text:
        return path.resolve()
    return (REPO_ROOT / "projects" / text).resolve()


def _run_setup_one(source: str | None, name: str | None) -> int:
    from samcloud.bench.setup import setup_shadow, validate_bench_name

    if source is None or name is None:
        print(
            "--source and --name must be used together with --setup",
            file=sys.stderr,
        )
        return 2
    try:
        validated = validate_bench_name(name)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    source_path = _resolve_source(source)
    projects_root = REPO_ROOT / "projects"
    if not source_path.is_dir():
        print(
            json.dumps(
                {
                    "status": "source_missing",
                    "source": str(source_path),
                    "shadow": str(projects_root / validated),
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )
        return 1
    try:
        info = setup_shadow(source_path, validated, ab_root=projects_root)
    except FileNotFoundError as error:
        print(
            json.dumps(
                {
                    "status": "source_missing",
                    "source": str(source_path),
                    "shadow": str(projects_root / validated),
                    "error": str(error),
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )
        return 1
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    return 0 if info.get("status") in ("created", "present") else 1


def _run_degrade(args: argparse.Namespace) -> int:
    from samcloud.bench.degrade import create_degraded_shadow

    if not args.source or not args.name:
        print("--degrade requires --source and --name", file=sys.stderr)
        return 2
    source = _resolve_source(args.source)
    ab_root = (
        Path(args.ab_root).resolve()
        if getattr(args, "ab_root", None)
        else (REPO_ROOT / "projects")
    )
    try:
        info = create_degraded_shadow(
            source,
            args.name,
            ab_root=ab_root,
            keep=float(getattr(args, "degrade_keep", 0.25)),
            wall_drop=float(getattr(args, "degrade_wall_drop", 0.60)),
            seed=int(getattr(args, "degrade_seed", 17)),
        )
    except (FileNotFoundError, FileExistsError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    return 0 if info.get("status") == "created" else 1


def _run_measure(args: argparse.Namespace) -> int:
    from samcloud.bench.measure import measure_project, summarize

    if not args.project or not args.mode or not args.label:
        raise SystemExit(
            "--project, --mode and --label are required (or use --setup / --compare)"
        )
    payload = measure_project(
        args.project,
        label=args.label,
        mode=args.mode,
        budget_s=args.budget_s,
        overlay=args.overlay,
        sets=args.set_values,
        photos=not getattr(args, "no_photos", False),
        refit_offset=bool(getattr(args, "refit_offset", False)),
    )
    print(summarize(payload))
    if args.mode in ("scripts", "ai"):
        regeneration = payload.get("regeneration") or {}
        returncode = regeneration.get("returncode")
        auto_dxf = regeneration.get("auto_dxf")
        status = auto_dxf.get("status") if isinstance(auto_dxf, dict) else None
        if returncode or auto_dxf is None or status != "completed":
            if returncode:
                reason = f"auto_dxf returned {returncode}"
            elif auto_dxf is None:
                reason = "auto_dxf report is missing"
            else:
                reason = f"auto_dxf status is {status!r}"
            print(f"WARNING: regeneration did not complete: {reason}", file=sys.stderr)
            return 1
    return 0


def _run_remeasure(args: argparse.Namespace) -> int:
    from samcloud.bench.measure import remeasure_labels

    if not args.project:
        print("--project is required with --remeasure", file=sys.stderr)
        return 2
    labels = [label for group in args.remeasure for label in group]
    try:
        results = remeasure_labels(
            args.project,
            labels,
            refit_offset=bool(getattr(args, "refit_offset", False)),
        )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    for result in results:
        label = result.get("label")
        if result.get("status") == "measured":
            metrics = result.get("metrics") or {}
            offset = (result.get("frame_offset") or {}).get("offset")
            print(
                f"remeasure {label}: wall_face_within10cm="
                f"{float(metrics.get('wall_face_within10cm', 0.0)):.4f} "
                f"wall_face_within20cm="
                f"{float(metrics.get('wall_face_within20cm', 0.0)):.4f} "
                f"offset={offset} source={result.get('output_source')}"
            )
            if result.get("report"):
                print(f"  report: {result['report']}")
        else:
            print(
                f"remeasure {label}: {result.get('status', 'skipped')} - "
                f"{result.get('reason', 'no reason recorded')}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "degrade", False):
        if (
            args.setup
            or args.compare
            or args.remeasure
            or args.project
            or args.mode
            or args.label
            or args.overlay
            or args.set_values
        ):
            print(
                "--degrade cannot be combined with --setup/--compare/--remeasure/"
                "--project/--mode/--label/--overlay/--set",
                file=sys.stderr,
            )
            return 2
        return _run_degrade(args)
    if args.remeasure and (
        args.setup or args.compare or args.source is not None or args.name is not None
    ):
        print(
            "--remeasure cannot be combined with --setup/--compare/--source/--name",
            file=sys.stderr,
        )
        return 2
    if args.remeasure and (args.overlay or args.set_values or args.no_photos):
        print(
            "--remeasure does not use --overlay, --set or --no-photos",
            file=sys.stderr,
        )
        return 2
    if args.source is not None or args.name is not None:
        if not args.setup:
            print("--source/--name require --setup", file=sys.stderr)
            return 2
        return _run_setup_one(args.source, args.name)
    if args.setup:
        return _run_setup()
    if args.compare:
        return _run_compare(args)
    if args.remeasure:
        if args.mode or args.label:
            print(
                "--remeasure cannot be combined with --mode or --label",
                file=sys.stderr,
            )
            return 2
        return _run_remeasure(args)
    return _run_measure(args)


if __name__ == "__main__":
    raise SystemExit(main())
