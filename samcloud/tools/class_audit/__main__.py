# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CLI: ``python -m samcloud.tools.class_audit <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import Timer, guess_class_set, load_class_table, project_of, read_cloud


def _project_for(cloud_path: str, explicit: str | None) -> Path:
    project = Path(explicit).resolve() if explicit else project_of(cloud_path)
    if project is None:
        sys.exit(f"Cannot find the project of {cloud_path}; pass --project")
    return project


def _table(args, cloud=None, project=None):
    class_set = getattr(args, "class_set", None) or guess_class_set(project, cloud)
    return load_class_table(class_set, project)


def cmd_shadow(args):
    from .shadow import AB_ROOT, create_shadow

    create_shadow(Path(args.project), args.name, ab_root=Path(args.ab_root) if args.ab_root else AB_ROOT)


def cmd_shadow_check(args):
    from .shadow import check_manifest

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    result = check_manifest(Path(args.project), manifest)
    print(json.dumps({**result, "missing": result["missing"][:20], "added": result["added"][:20],
                      "changed": result["changed"][:20]}, indent=2))
    if not result["ok"]:
        sys.exit(1)


def cmd_evidence(args):
    from .evidence import build_evidence

    build_evidence(Path(args.project), Path(args.cloud) if args.cloud else None, Path(args.out) if args.out else None,
                   max_views=args.max_views, direct=True if args.direct else None)


def cmd_metrics(args):
    from .metrics import compute_metrics, write_metrics

    settings = {key: value for key, value in (("cc_voxel", args.cc_voxel), ("entropy_voxel", args.entropy_voxel),
                                              ("sp_voxel", args.sp_voxel), ("min_points", args.min_points),
                                              ("evidence_tol", args.evidence_tol))
                if value is not None}
    with Timer() as t:
        result = compute_metrics(Path(args.cloud), args.class_set, scores=args.scores, evidence=args.evidence,
                                 spots=args.spots, settings=settings)
    result["runtime_s"]["total"] = round(t.seconds, 2)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.cloud).parent
    if project_of(out_dir) is not None and "_ab" not in out_dir.resolve().parts:
        sys.exit(f"Refusing to write into an original project folder: {out_dir}; pass --out-dir")
    json_path, md_path = write_metrics(result, out_dir, args.stem)
    print(f"metrics -> {json_path} / {md_path} ({t.seconds:.1f}s)")


def cmd_compare(args):
    from .metrics import compare_markdown, load_metrics

    text = compare_markdown(load_metrics(args.a), load_metrics(args.b), args.label_a, args.label_b)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"compare -> {args.out}")
    else:
        print(text)


def _clouds(args):
    clouds = [read_cloud(args.cloud)]
    labels = [args.label_a]
    if args.cloud_b:
        clouds.append(read_cloud(args.cloud_b))
        labels.append(args.label_b)
    return clouds, labels


def cmd_backproject(args):
    from .backproject import BackProjector, sheet_name
    from .spots import select_spots

    project = _project_for(args.cloud, args.project)
    clouds, labels = _clouds(args)
    table = _table(args, clouds[0], project)
    jobs = []
    if ".yml" in args.images or ".yaml" in args.images:
        _data, spots = select_spots(args.images)
        for spot in spots:
            for name in spot.get("images", [])[: args.max_per_spot]:
                jobs.append((spot, name))
    else:
        jobs = [(None, name.strip()) for name in args.images.split(",") if name.strip()]
    projector = BackProjector(project, clouds, table, labels)
    out = Path(args.out)
    for spot, name in jobs:
        with Timer() as t:
            info = projector.sheet(name, out / sheet_name(spot, name), spot=spot)
        print(f"backproject {name}: {info['clouds']} -> {info['png']} ({t.seconds:.1f}s)")


def cmd_render(args):
    from .render import render_spot
    from .spots import select_spots

    clouds, labels = _clouds(args)
    project = project_of(args.cloud)
    table = _table(args, clouds[0], project)
    _data, spots = select_spots(args.spot)
    class_filter = [table.id_of(name) for name in args.classes.split(",")] if args.classes else None
    for spot in spots:
        with Timer() as t:
            path = render_spot(clouds, spot, table, Path(args.out) / f"render_{spot['id']}.png",
                               class_filter=class_filter, rgb_row=not args.no_rgb, labels=labels)
        print(f"render {spot['id']} -> {path} ({t.seconds:.1f}s)")


def cmd_spots(args):
    from .spots import load_spots, make_spot, save_spots, seed_spots

    if args.spots_cmd == "seed":
        cloud = read_cloud(args.cloud)
        project = _project_for(args.cloud, args.project)
        table = _table(args, cloud, project)
        manual = []
        if Path(args.out).is_file():
            manual = [spot for spot in load_spots(args.out)["spots"] if spot.get("kind") == "manual"]
        with Timer() as t:
            seed_spots(cloud, table, project, Path(args.out), args.max_per_kind, existing_manual=manual)
        print(f"spots seed ({t.seconds:.1f}s)")
    elif args.spots_cmd == "add":
        from .cameras import load_dense_views
        from .common import project_layout

        data = load_spots(args.spots) if Path(args.spots).is_file() else {"spots": []}
        project = Path(args.project or data.get("project"))
        cloud = read_cloud(args.cloud or data["cloud"])
        table = _table(args, cloud, project)
        cloud.extra["table"] = table
        layout = project_layout(project)
        views = load_dense_views(layout.sparse_dir) if layout.sparse_dir else []
        box = [float(value) for value in args.box]
        spot = make_spot(args.id, "manual", box[:3], box[3:], cloud=cloud, views=views, layout=layout,
                         margin=args.margin, class_name=args.class_name, note=args.note or "")
        data["spots"] = [s for s in data["spots"] if s["id"] != args.id] + [spot]
        data.setdefault("project", str(project))
        data.setdefault("cloud", str(cloud.path))
        data.setdefault("class_set", table.class_set)
        save_spots(args.spots, data)
        print(f"spot {args.id} added to {args.spots}: images {spot['images']}")


def _card_context(args):
    from .cards import CardContext

    cloud = read_cloud(args.cloud)
    project = _project_for(args.cloud, args.project)
    table = _table(args, cloud, project)
    return CardContext(cloud, table, project)


def cmd_class_card(args):
    from .cards import class_card

    ctx = _card_context(args)
    summary = class_card(ctx, args.class_name, Path(args.out), args.top_k, not args.no_backproject)
    print(f"class card -> {summary['dir']}")


def cmd_class_cards_all(args):
    from .cards import class_cards_all

    with Timer() as t:
        ctx = _card_context(args)
        index = class_cards_all(ctx, Path(args.out), args.top_k,
                                [c.strip() for c in args.classes.split(",")] if args.classes else None,
                                not args.no_backproject)
    print(f"class cards -> {index} ({t.seconds:.0f}s)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m samcloud.tools.class_audit", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("shadow", help="throwaway project copy under projects/_ab for pipeline A/B runs")
    p.add_argument("project")
    p.add_argument("name")
    p.add_argument("--ab-root", default=None)
    p.set_defaults(func=cmd_shadow)

    p = sub.add_parser("shadow-check", help="verify a project against a manifest written by 'shadow'")
    p.add_argument("project")
    p.add_argument("manifest")
    p.set_defaults(func=cmd_shadow_check)

    p = sub.add_parser("evidence", help="per-point SAM view evidence from cached sam_labels rasters")
    p.add_argument("project")
    p.add_argument("--cloud", default=None, help="SAM-stage cloud (default processing_cache/classified_after_sam.ply)")
    p.add_argument("--out", default=None)
    p.add_argument("--max-views", type=int, default=None)
    p.add_argument("--direct", action="store_true",
                   help="project every point into every labelled view with depth (automatic for non-fused clouds)")
    p.set_defaults(func=cmd_evidence)

    p = sub.add_parser("metrics", help="per-class metrics.json + metrics.md")
    p.add_argument("cloud")
    p.add_argument("--scores", default=None)
    p.add_argument("--evidence", default=None)
    p.add_argument("--class-set", choices=("indoor", "outdoor"), default=None)
    p.add_argument("--spots", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--stem", default="metrics")
    p.add_argument("--cc-voxel", type=float, default=None)
    p.add_argument("--entropy-voxel", type=float, default=None)
    p.add_argument("--sp-voxel", type=float, default=None)
    p.add_argument("--min-points", type=int, default=None)
    p.add_argument("--evidence-tol", type=float, default=None,
                   help="nearest-neighbour tolerance when the evidence was built for another cloud")
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser("compare", help="markdown diff of two metrics.json")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", default=None)
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.set_defaults(func=cmd_compare)

    def two_clouds(p):
        p.add_argument("--cloud-b", default=None)
        p.add_argument("--label-a", default="A")
        p.add_argument("--label-b", default="B")
        p.add_argument("--class-set", choices=("indoor", "outdoor"), default=None)

    p = sub.add_parser("backproject", help="photo | SAM | overlay A | overlay B | changed sheets")
    p.add_argument("cloud")
    p.add_argument("--project", default=None)
    p.add_argument("--images", required=True, help="view names (comma separated) or spots.yml[#id1,id2]")
    p.add_argument("--max-per-spot", type=int, default=3)
    p.add_argument("--out", required=True)
    two_clouds(p)
    p.set_defaults(func=cmd_backproject)

    p = sub.add_parser("render", help="3 oblique + 1 top headless renders of spots (fixed cameras)")
    p.add_argument("cloud")
    p.add_argument("--spot", required=True, help="spots.yml or spots.yml#id1,id2")
    p.add_argument("--out", required=True)
    p.add_argument("--classes", default=None, help="only these classes (comma separated names)")
    p.add_argument("--no-rgb", action="store_true")
    two_clouds(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("spots", help="problem spot files")
    spots_sub = p.add_subparsers(dest="spots_cmd", required=True)
    q = spots_sub.add_parser("seed", help="auto-seed problem spots")
    q.add_argument("cloud")
    q.add_argument("--project", default=None)
    q.add_argument("--class-set", choices=("indoor", "outdoor"), default=None)
    q.add_argument("--out", required=True)
    q.add_argument("--max-per-kind", type=int, default=4)
    q = spots_sub.add_parser("add", help="add a manual spot")
    q.add_argument("spots")
    q.add_argument("--id", required=True)
    q.add_argument("--box", nargs=6, required=True, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    q.add_argument("--project", default=None)
    q.add_argument("--cloud", default=None)
    q.add_argument("--class", dest="class_name", default=None)
    q.add_argument("--class-set", choices=("indoor", "outdoor"), default=None)
    q.add_argument("--margin", type=float, default=0.3)
    q.add_argument("--note", default=None)
    p.set_defaults(func=cmd_spots)

    for name, func, help_text in (("class-card", cmd_class_card, "top-k worst components of one class"),
                                  ("class-cards-all", cmd_class_cards_all, "class cards for every class + index.md")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("cloud")
        if name == "class-card":
            p.add_argument("class_name")
        else:
            p.add_argument("--classes", default=None)
        p.add_argument("--project", default=None)
        p.add_argument("--class-set", choices=("indoor", "outdoor"), default=None)
        p.add_argument("--out", required=True)
        p.add_argument("--top-k", type=int, default=5)
        p.add_argument("--no-backproject", action="store_true")
        p.set_defaults(func=func)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
