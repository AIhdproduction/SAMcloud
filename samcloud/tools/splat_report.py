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

PAIRS = 8
WORST = 3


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
    for result_path in sorted((splat / "outputs" / "train").glob("*/splat_run.json")):
        run, result = result_path.parent, json.loads(result_path.read_text(encoding="utf-8"))
        if not result["ok"]:
            rows.append(f"<tr><td>{html.escape(run.name)}</td><td colspan=11>FAILED (exit {result['exit_code']}), "
                        f"see {html.escape(run.name)}/train.log</td></tr>")
            continue
        report = json.loads((run / "run_report.json").read_text(encoding="utf-8"))
        quality, scene, memory = report["quality"], report["scene"], report["memory"]
        end_vram = memory.get("vram_usage_bytes")
        cells = [run.name, f"{scene['width']}x{scene['height']}", f"{scene['n_train']} / {scene['n_test']}",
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
        sections.append(f"<h2>{html.escape(run.name)}: held-out photo (left), render (right)</h2>{''.join(pairs)}")
    heads = ("Run", "Resolution", "Train / held-out", "Staging s", "Training s", "Total s", "Peak VRAM GiB",
             "VRAM at end GiB", "Splats", "PLY MB", "PSNR dB", "SSIM")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Gaussian splat report</title><style>
body{{font:15px system-ui,sans-serif;margin:24px;max-width:1400px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #bbb;padding:5px 9px;text-align:right}}figure{{margin:18px 0}}img{{width:49%;margin-right:.5%}}
</style></head><body><h1>Gaussian splat report: {html.escape(Path(project).name)}</h1>
<p>Private photos of a home: do not upload or share this page.</p>
<table><tr>{''.join(f'<th>{head}</th>' for head in heads)}</tr>{''.join(rows)}</table>
<p>Total = staging + PERF-GS process from launch to exit (load, training, scoring, export). Peak VRAM = highest total GPU
memory (nvidia-smi, 0.2 s sampling) minus the level before the start; VRAM at end = PERF-GS's own figure. Every 8th image
by name is held out. Its neighbours in time are training images, so the scores describe views near the capture path.</p>
<p>Staging: {html.escape(json.dumps(meta))}</p>{''.join(sections)}</body></html>"""
    target = splat / "report.html"
    target.write_text(page, encoding="utf-8")
    return target


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1])))
