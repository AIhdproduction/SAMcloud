# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Command line for class profiles on finished products (hold-out testing, experiments).

    python -m samcloud.engine.profiles apply --cloud classified.ply --scores classified_scores.npz[.gz] \\
        --class-set indoor --profiles config/class_profiles.yml --out out.ply --report report.json [--mode audit]
    python -m samcloud.engine.profiles features --cloud ... --class-set outdoor --out segments.npz
    python -m samcloud.engine.profiles validate --profiles my_profiles.yml
    python -m samcloud.engine.profiles checks

``apply`` keeps every PLY vertex property (scalar_class, fine_term, instance_id, colours, normals ...),
drops deleted rows and writes the score arrays next to the output (``<out stem>_scores.npz``).
The input files are never modified.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _load(args, section_override: dict | None = None):
    from samcloud.engine.profiles.schema import load_section, parse_section, class_entries

    if section_override is not None:
        return parse_section(args.class_set, section_override, class_entries(args.class_set, args.classes_json))
    return load_section(args.class_set, args.profiles, args.classes_json)


def _inputs(args, section):
    from samcloud.engine.profiles.cloud_io import (
        cloud_arrays, fine_terms_for, instance_ids_for, per_point_scores, read_cloud, read_npz,
    )

    started = time.perf_counter()
    vertex = read_cloud(args.cloud)
    xyz, rgb, labels = cloud_arrays(vertex)
    all_scores = read_npz(args.scores) if args.scores else None
    scores = per_point_scores(all_scores, len(labels)) if all_scores is not None else None
    if all_scores is not None and not scores:
        print("WARNING: no score array matches the cloud's point count; scores ignored.")
    instances = instance_ids_for(vertex, xyz, labels, args.instances, float(section.settings["instance_attach_m"]))
    superpoints = None
    if args.superpoints:
        superpoints = read_npz(args.superpoints)["superpoint_id"].astype(np.int64)
    labels_json = Path(args.fine_labels) if args.fine_labels else Path(args.cloud).with_name("fine_labels.json")
    fine_terms, fine_labels = fine_terms_for(vertex, xyz, labels_json=labels_json)
    return vertex, xyz, rgb, labels, all_scores, scores, instances, superpoints, fine_terms, fine_labels, \
        round(time.perf_counter() - started, 3)


def _run(args, compute_all: bool):
    from samcloud.engine.profiles.engine import apply_profiles

    section = _load(args)
    if args.force_enable:
        section.settings["enabled"] = True
    vertex, xyz, rgb, labels, all_scores, scores, instances, superpoints, fine_terms, fine_labels, read_s = \
        _inputs(args, section)
    if superpoints is None and any(p.active and (p.segment_source or section.settings["segment_source"]) == "superpoint"
                                   for p in section.classes.values()) and len(xyz) <= 5_000_000:
        from samcloud.engine.profiles.segments import compute_superpoints

        superpoints = compute_superpoints(xyz, rgb)
    result = apply_profiles(
        xyz, labels, scores, instances, section, args.class_set, args.mode, rgb=rgb, superpoints=superpoints,
        fine_terms=fine_terms, fine_labels=fine_labels, units_per_metre=args.units_per_metre,
        stage="cli", return_segments=compute_all or bool(getattr(args, "segments_out", None)),
        compute_all_features=compute_all, log=lambda message: print(f"Class profiles: {message}"),
    )
    result.report["seconds"]["read"] = read_s
    return vertex, all_scores, result


def cmd_apply(args) -> int:
    from samcloud.engine.profiles.cloud_io import write_cloud, write_npz
    from samcloud.engine.profiles.engine import filter_rows

    started = time.perf_counter()
    vertex, all_scores, result = _run(args, args.all_features)
    report = result.report
    report["inputs"] = {"cloud": str(args.cloud), "scores": str(args.scores) if args.scores else None,
                        "instances": str(args.instances) if args.instances else None,
                        "profiles": str(args.profiles) if args.profiles else None}
    if args.out:
        clock = time.perf_counter()
        out = Path(args.out)
        vertex["scalar_class"] = result.labels.astype(vertex.dtype["scalar_class"])
        write_cloud(out, vertex[result.keep])
        if all_scores is not None:
            write_npz(out.with_name(f"{out.stem}_scores.npz"), filter_rows({**all_scores, **(result.scores or {})},
                                                                         result.keep))
        report["seconds"]["write"] = round(time.perf_counter() - clock, 3)
    if args.segments_out and result.segments is not None:
        _write_segments(Path(args.segments_out), result.segments)
    report["seconds"]["cli_total"] = round(time.perf_counter() - started, 3)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    changed = report.get("changed_points", 0) or report.get("would_change_points", 0)
    deleted = report.get("deleted_points", 0) or report.get("would_delete_points", 0)
    verb = "would be " if report["mode"] == "audit" else ""
    print(f"Class profiles ({report['mode']}): {report['points']:,} points, {changed:,} {verb}relabelled, "
          f"{deleted:,} {verb}deleted, {report['seconds'].get('cli_total', 0):.1f} s")
    return 0


def _write_segments(path: Path, segments: dict[str, dict[str, np.ndarray]]) -> None:
    flat = {}
    for class_name, table in segments.items():
        for column, values in table.items():
            flat[f"{class_name}/{column}"] = np.asarray(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)


def cmd_features(args) -> int:
    started = time.perf_counter()
    args.mode = "audit"
    args.force_enable = True
    _, _, result = _run(args, True)
    if result.segments is not None:
        _write_segments(Path(args.out), result.segments)
    report = result.report
    report["seconds"]["cli_total"] = round(time.perf_counter() - started, 3)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Segment features of {report['points']:,} points: {json.dumps(report['seconds'])}")
    return 0


def cmd_validate(args) -> int:
    from samcloud.engine.profiles.schema import load_profiles

    sections = load_profiles(args.profiles, args.classes_json)
    for name, section in sections.items():
        active = [p.name for p in section.classes.values() if p.active]
        print(f"{name}: enabled={section.enabled} mode={section.mode} classes={len(section.classes)} "
              f"active={active} conflicts={len(section.conflicts)}")
    return 0


def cmd_checks(args) -> int:
    from samcloud.engine.profiles.checks import describe_checks
    from samcloud.engine.profiles.schema import ACTIONS

    for check in describe_checks():
        params = ", ".join(f"{key}={value!r}" for key, value in check["params"].items())
        print(f"{check['name']}({params})\n    {check['doc'].splitlines()[0] if check['doc'] else ''}")
    print("on_fail actions: " + ", ".join(f"{name}{dict(params) if params else ''}" for name, params in ACTIONS.items()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m samcloud.engine.profiles", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def cloud_arguments(command):
        command.add_argument("--cloud", required=True, type=Path, help="classified PLY (scalar_class)")
        command.add_argument("--scores", type=Path, help="classified_scores.npz (or .npz.gz) row-aligned with the cloud")
        command.add_argument("--instances", type=Path, help="instances_source.npz (default: instance_id property)")
        command.add_argument("--superpoints", type=Path, help="npz with superpoint_id per point")
        command.add_argument("--fine-labels", type=Path, help="fine_labels.json (default: next to the cloud)")
        command.add_argument("--class-set", required=True, choices=("indoor", "outdoor"))
        command.add_argument("--profiles", type=Path, help="class_profiles.yml (default: config/class_profiles.yml)")
        command.add_argument("--classes-json", type=Path)
        command.add_argument("--units-per-metre", type=float, default=1.0)
        command.add_argument("--report", type=Path)

    apply = sub.add_parser("apply", help="check and reassign segments")
    cloud_arguments(apply)
    apply.add_argument("--out", type=Path, help="output PLY (scores go to <stem>_scores.npz)")
    apply.add_argument("--mode", choices=("apply", "audit"), default=None, help="default: the section's mode")
    apply.add_argument("--force-enable", action="store_true", help="run even if the section is disabled")
    apply.add_argument("--all-features", action="store_true", help="compute every segment feature (timing)")
    apply.add_argument("--segments-out", type=Path, help="per-segment feature/decision table (npz)")
    apply.set_defaults(func=cmd_apply)

    features = sub.add_parser("features", help="per-segment feature table of every class (npz)")
    cloud_arguments(features)
    features.add_argument("--out", required=True, type=Path)
    features.set_defaults(func=cmd_features, segments_out=None, all_features=True)

    validate = sub.add_parser("validate", help="validate a profile file")
    validate.add_argument("--profiles", type=Path)
    validate.add_argument("--classes-json", type=Path)
    validate.set_defaults(func=cmd_validate)

    checks = sub.add_parser("checks", help="list the registered checks")
    checks.set_defaults(func=cmd_checks)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
