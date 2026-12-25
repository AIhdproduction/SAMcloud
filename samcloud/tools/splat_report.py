# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``products/splat/report.html`` of the PERF-GS runs of a project (experiment). The page holds private photos: local only.

``python -m samcloud.tools.splat_report PROJECT``
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
from pathlib import Path
from typing import NamedTuple

PAIRS = 8
WORST = 3


HEADS = ("Run", "Resolution", "Train / held-out images", "Steps (per train image)", "Start points: staged + stereo",
         "Staging s", "Training s", "Total s", "Peak VRAM GiB", "VRAM at end GiB", "Splats", "PLY MB", "PSNR dB", "SSIM")


class Run(NamedTuple):
    name: str
    preset: str
    downsample: int
    label: str
    timeout_s: int = 3 * 3600


RUNS = (
    Run("balanced_ds2", "balanced", 2, "balanced, half resolution"),
    Run("quality_ds2", "quality", 2, "quality, half resolution"),
    Run("quality_ds1", "quality", 1, "quality, full resolution"),
    Run("qualityplus_ds2", "quality+", 2, "additional, longer training (quality+, half resolution)", 6 * 3600),
)


def choose_views(per_view: list[dict]) -> list[tuple[str, dict]]:
    """The three views with the lowest PSNR, then further views spread evenly over the held-out list."""
    worst = sorted(per_view, key=lambda view: view["psnr_srgb"])[:WORST]
    rest = [view for view in per_view if view not in worst]
    count = min(PAIRS - WORST, len(rest))
    spread = [rest[i * len(rest) // count] for i in range(count)]
    return [(f"worst view {i}", view) for i, view in enumerate(worst, 1)] + [("spread sample", view) for view in spread]


def _picture(path: Path, size: tuple[int, int]) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    with Image.open(path) as image:
        image.convert("RGB").resize(size, Image.Resampling.BOX).save(buffer, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def write_report(project: Path) -> Path:
    splat = Path(project) / "products" / "splat"
    meta = json.loads((splat / "splat_meta.json").read_text(encoding="utf-8"))
    rows, sections = [], []
    for plan in RUNS:
        run = splat / "outputs" / "train" / plan.name
        result_path = run / "splat_run.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {
            "ok": False, "not_run": "never started"}
        if not result["ok"]:
            states = [f"FAILED (exit {result['exit_code']}), see {plan.name}/train.log"] if "exit_code" in result else []
            states += [f"not run: {result['not_run']}"] if "not_run" in result else []
            rows.append(f"<tr><td>{html.escape(plan.label)}</td>"
                        f"<td colspan={len(HEADS) - 1}>{html.escape('; retry '.join(states))}</td></tr>")
            continue
        report = json.loads((run / "run_report.json").read_text(encoding="utf-8"))
        quality, scene, memory = report["quality"], report["scene"], report["memory"]
        end_vram = memory.get("vram_usage_bytes")
        steps, stereo = report["iters_completed"], scene["n_init_points"] - meta["initial_points"]
        cells = [plan.label, f"{scene['width']}x{scene['height']}", f"{scene['n_train']} / {scene['n_test']}",
                 f"{steps:,} ({steps / scene['n_train']:.1f})", f"{meta['initial_points']:,} + {stereo:,}",
                 f"{meta['staging_seconds']:.1f}", f"{report['timing']['train_wall_s']:.1f}",
                 f"{meta['staging_seconds'] + result['process_seconds']:.1f}",
                 f"{result['peak_vram_mib'] / 1024:.2f}", f"{end_vram / 2**30:.2f}" if end_vram else "n/a",
                 f"{report['model']['n_gaussians']:,} (cap {memory['max_splats']:,})",
                 f"{(run / 'output.ply').stat().st_size / 1e6:.0f}",
                 f"{quality['psnr_srgb']:.2f}", f"{quality['ssim_srgb']:.4f}"]
        rows.append("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells) + "</tr>")
        pairs = []
        for label, view in choose_views(quality["per_view"]):
            size, name = (view["width"], view["height"]), html.escape(view["image_name"])
            pairs.append(f"<figure><figcaption><b>{label}</b>: {name}, PSNR {view['psnr_srgb']:.2f} dB, "
                         f"SSIM {view['ssim_srgb']:.4f}</figcaption>"
                         f"<img alt='photo {name}' src='{_picture(splat / 'scene' / 'images' / view['image_name'], size)}'>"
                         f"<img alt='render {name}' src='{_picture(run / 'test_renders' / view['render_png'], size)}'></figure>")
        sections.append(f"<h2>{html.escape(plan.label)}: held-out photo (left), render (right)</h2>{''.join(pairs)}")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Gaussian splat report</title><style>
body{{font:15px system-ui,sans-serif;margin:24px;max-width:1400px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #bbb;padding:5px 9px;text-align:right}}figure{{margin:18px 0}}img{{width:49%;margin-right:.5%}}
</style></head><body><h1>Gaussian splat report: {html.escape(Path(project).name)}</h1>
<p>Private photos of a home: do not upload or share this page.</p>
<table><tr>{''.join(f'<th>{head}</th>' for head in HEADS)}</tr>{''.join(rows)}</table>
<p>Total = staging + PERF-GS process from launch to exit (load, training, scoring, export). Peak VRAM = highest total GPU
memory (nvidia-smi, 0.2 s sampling) minus the level before the start; VRAM at end = PERF-GS's own figure. Every 8th image
by name is held out. "Worst view" means lowest held-out PSNR. In video captures the neighbouring frames of a held-out
image are training images, so the scores are optimistic and describe views near the capture path. A visible operator moves
with the camera and lowers the scores of the views concerned. Start points: staged from the project, plus the stereo
seeds PERF-GS adds itself.</p>
<p>Staging: {html.escape(json.dumps(meta))}</p>{''.join(sections)}</body></html>"""
    target = splat / "report.html"
    target.write_text(page, encoding="utf-8")
    return target


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1])))
