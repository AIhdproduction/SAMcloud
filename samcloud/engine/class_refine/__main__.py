# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CLI: refine a classified PLY into a new file and/or measure the class quality before and after.

    python -m samcloud.engine.class_refine --input classified.ply --class-set outdoor \
        [--scores classified_scores.npz.gz] [--output refined.ply] [--metrics metrics.json] \
        [--overrides '{"outdoor": {"rules": {"roof": {"enabled": false}}}}'] [--rules roof,islands] \
        [--superpoints] [--units-per-metre 1.0]

The input files are never modified.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m samcloud.engine.class_refine", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--class-set", required=True, choices=["outdoor", "indoor"])
    parser.add_argument("--scores")
    parser.add_argument("--output")
    parser.add_argument("--metrics", help="write before/after quality metrics (JSON) here")
    parser.add_argument("--config", help="class_refine.yml to use (default: config/class_refine.yml)")
    parser.add_argument("--overrides", help="JSON deep-merged into the settings")
    parser.add_argument("--rules", help="comma-separated rule names to run (default: the enabled ones)")
    parser.add_argument("--superpoints", action="store_true", help="also measure superpoint purity (slower)")
    parser.add_argument("--units-per-metre", type=float, default=1.0)
    parser.add_argument("--classes-json")
    args = parser.parse_args(argv)

    from samcloud.engine.class_refine.config import load_settings, section_for
    from samcloud.engine.class_refine.metrics import compare, quality_metrics, reference_geometry, superpoint_ids
    from samcloud.engine.class_refine.stage import class_names, refine_arrays
    from samcloud.engine.profiles.cloud_io import cloud_arrays, per_point_scores, read_cloud, read_npz, write_cloud

    started = time.perf_counter()
    settings = load_settings(args.config, json.loads(args.overrides) if args.overrides else None)
    section = section_for(settings, args.class_set)
    rules = [name.strip() for name in args.rules.split(",") if name.strip()] if args.rules else None
    vertex = read_cloud(args.input)
    xyz, rgb, labels = cloud_arrays(vertex)
    xyz = xyz.astype(np.float64) / (args.units_per_metre or 1.0)
    scores = None
    if args.scores and Path(args.scores).is_file():
        scores = per_point_scores(read_npz(args.scores), len(labels)) or None
    names = class_names(args.class_set, args.classes_json)
    print(f"Loaded {len(labels):,} points in {time.perf_counter() - started:.1f} s", flush=True)
    final, reports, ctx = refine_arrays(xyz, rgb, labels, names, args.class_set, section, scores, rules,
                                        log=lambda message: print(message, flush=True))
    print(f"Rules done after {time.perf_counter() - started:.1f} s; changed {int((final != labels).sum()):,}", flush=True)
    if args.output:
        new_vertex = vertex.copy()
        new_vertex["scalar_class"] = final.astype(vertex.dtype["scalar_class"])
        write_cloud(args.output, new_vertex)
    if args.metrics:
        reference = reference_geometry(ctx)
        superpoints = superpoint_ids(xyz, rgb) if args.superpoints else None
        before = quality_metrics(xyz, labels, names, args.class_set, reference, scores, superpoints)
        after = quality_metrics(xyz, final, names, args.class_set, reference, scores, superpoints)
        result = {"input": args.input, "class_set": args.class_set, "rules": reports, "before": before,
                  "after": after, "delta": compare(before, after), "changed_points": int((final != labels).sum()),
                  "seconds": round(time.perf_counter() - started, 1)}
        Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(result["delta"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
