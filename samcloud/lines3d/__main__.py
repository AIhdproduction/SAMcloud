# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CLI: ``python -m samcloud.lines3d --project <dir> [--config-overlay FILE] [--images N] [--device cpu|cuda]``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m samcloud.lines3d",
                                     description="Map 3D line segments from the project photos and COLMAP poses.")
    parser.add_argument("--project", required=True, help="project folder (with processing_cache/dense or products/dense)")
    parser.add_argument("--out", default=None,
                        help="output folder; the files are written directly into it (default <project>/lines3d)")
    parser.add_argument("--config-overlay", default=None,
                        help="YAML overlay (top-level key 'lines3d') merged over config/lines3d.yml")
    parser.add_argument("--config", default=None, help="full lines3d YAML file instead of config/lines3d.yml")
    parser.add_argument("--images", type=int, default=0, help="use N images (even subsample, or nearest to --seed-image)")
    parser.add_argument("--seed-image", default=None, help="image name: take the --images views nearest to it")
    parser.add_argument("--image-list", default=None, help="text file with one image name per line")
    parser.add_argument("--dense-dir", default=None, help="explicit undistorted dense workspace")
    parser.add_argument("--detector", choices=("auto", "opencv_lsd", "deeplsd"), default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None, help="device for deeplsd")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config_overlay:
        overlay = Path(args.config_overlay).resolve()
        if not overlay.is_file():
            print(f"Config overlay not found: {overlay}", file=sys.stderr)
            return 2
        os.environ["SAMCLOUD_CONFIG_OVERLAY"] = str(overlay)
    if args.device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from samcloud.lines3d.run import run_lines3d

    names = None
    if args.image_list:
        names = [line.strip() for line in Path(args.image_list).read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
    meta = run_lines3d(args.project, out_dir=args.out, config_path=args.config, images=args.images,
                       seed_image=args.seed_image, image_list=names, device=args.device, dense_dir=args.dense_dir,
                       detector=args.detector)
    print(json.dumps({"count": meta.get("counts", {}).get("final"), "timings_s": meta.get("timings_s")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
