# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Command line: run the indoor cleanup chain on finished products (hold-outs, new projects).

    python -m samcloud.engine.indoor_cleanup --cloud <project>/products/classified/classified.ply \
        --scores <project>/products/classified/classified_scores.npz.gz \
        --instances <project>/products/classified/instances.json --out-dir <dir> \
        [--run-metrics <project>/reports/run_metrics.json] [--config class_profiles.yml] [--steps levels kitchen] \
        [--mode audit] [--units-per-metre 1.0]

The inputs are never modified. ``--out-dir`` receives the cloud (every PLY property kept), the score NPZ (row
filtered), ``instances.json`` and the report ``indoor_cleanup.json``. Floor/ceiling levels, wall planes and
mirrors come from ``run_metrics.json`` (``settings.surface_fusion``); by default it is looked up in the project's
``reports`` folder next to ``products``. The section's master switch is ignored here: the steps run as their
``enabled`` flags (or ``--steps``) say.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _find_run_metrics(cloud: Path) -> Path | None:
    for parent in list(cloud.resolve().parents)[:4]:
        candidate = parent / "reports" / "run_metrics.json"
        if candidate.is_file():
            return candidate
    return None


def load_run_metrics(path: Path | None) -> tuple[dict | None, float]:
    """(planes with mirrors, units per metre) from a run_metrics.json."""
    from samcloud.engine.indoor_cleanup.common import planes_with_mirrors

    if path is None or not Path(path).is_file():
        return None, 1.0
    settings = json.loads(Path(path).read_text(encoding="utf-8")).get("settings", {})
    unit = settings.get("units_per_metre")
    unit = float(unit.get("units_per_metre", 1.0)) if isinstance(unit, dict) else float(unit or 1.0)
    return planes_with_mirrors(settings.get("surface_fusion")), unit


def build_parser() -> argparse.ArgumentParser:
    from samcloud.engine.indoor_cleanup.chain import STEP_ORDER

    parser = argparse.ArgumentParser(prog="python -m samcloud.engine.indoor_cleanup", description=__doc__.split("\n")[0])
    parser.add_argument("--cloud", type=Path, required=True, help="classified.ply (product, with instance_id)")
    parser.add_argument("--scores", type=Path, help="classified_scores.npz or .npz.gz (row aligned with the cloud)")
    parser.add_argument("--instances", type=Path, help="instances.json (default: next to the cloud)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-metrics", type=Path, help="run_metrics.json with settings.surface_fusion.planes")
    parser.add_argument("--config", type=Path, help="class_profiles.yml (default: config/class_profiles.yml + overlay)")
    parser.add_argument("--classes-json", type=Path)
    parser.add_argument("--steps", nargs="+", choices=STEP_ORDER, help="run exactly these steps (fixed order)")
    parser.add_argument("--mode", choices=("apply", "audit"))
    parser.add_argument("--units-per-metre", type=float, help="default: from run_metrics.json, else 1.0")
    parser.add_argument("--project", type=Path, help="project folder: photo evidence for instance_repair (person check)")
    return parser


def main(argv: list[str] | None = None) -> int:
    from samcloud.engine.indoor_cleanup.chain import run_stage

    args = build_parser().parse_args(argv)
    if args.out_dir.resolve() == args.cloud.resolve().parent:
        raise SystemExit("--out-dir must differ from the input folder (inputs are never overwritten)")
    run_metrics = args.run_metrics or _find_run_metrics(args.cloud)
    planes, unit = load_run_metrics(run_metrics)
    instances = args.instances or args.cloud.with_name("instances.json")
    report = run_stage(args.cloud, args.scores, instances if instances.is_file() else None, planes, args.config,
                       None, units_per_metre=args.units_per_metre or unit, classes_json=args.classes_json,
                       steps=args.steps, mode=args.mode, out_dir=args.out_dir, force=True,
                       project_dir=args.project)
    report["inputs"]["run_metrics"] = None if run_metrics is None else str(run_metrics)
    (args.out_dir / "indoor_cleanup.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    changed = report.get("changed_points", 0) or report.get("would_change_points", 0)
    deleted = report.get("deleted_points", 0) or report.get("would_delete_points", 0)
    print(f"Indoor cleanup ({report['mode']}): {report['points']:,} points, {changed:,} relabelled, {deleted:,} deleted, "
          f"{report['seconds_total_with_io']:.1f} s -> {args.out_dir}")
    for entry in report["steps"]:
        if entry.get("enabled"):
            extra = entry.get("skipped") or entry.get("error") or ""
            print(f"  {entry['step']:<22} {entry.get('changed_points', 0):>9,} changed {entry.get('deleted_points', 0):>6,} "
                  f"deleted {entry.get('seconds', 0):>7.2f} s {extra}")
    return 0
