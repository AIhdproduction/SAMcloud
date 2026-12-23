# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Resumable PERF-GS runs of staged projects (experiment); needs the GPU for itself.

``python -m samcloud.tools.splat_runs --perf-gs DIR PROJECT [PROJECT ...] [--exclude-face PROJECT_NAME/left]``

Per project: balanced and quality at downsample 2, then quality at downsample 1. Finished runs are skipped, so the
same command continues after an interruption. ``--check`` only tests the GPU, ``--dry-run`` only prints the commands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from samcloud.core.gpu_memory import nvidia_smi
from samcloud.tools.splat_report import write_report
from samcloud.tools.splat_staging import stage_project

RUNS = (("balanced", 2), ("quality", 2), ("quality", 1))
SEED = 42
BUSY_MEMORY_MIB = 4000
BUSY_UTILISATION = 25
TIMEOUT_S = 3 * 3600
# nvidia-smi reports per-process memory as [N/A] on Windows, so other jobs are recognised by their command line.
_JOB = re.compile(r"-m samcloud\.(?!tools\.splat_)|run_all\.py|colmap(\.exe)?\b.*(patch_match|mapper|feature|matcher)|"
                  r"trainer\.frontend\.app|ollama\S* runner|llama-server", re.IGNORECASE)


def gpu_jobs() -> list[str]:
    """Reasons why the GPU is not free; empty when it is."""
    reasons = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        command = " ".join(process.info["cmdline"] or [])
        if process.info["pid"] != psutil.Process().pid and _JOB.search(command):
            reasons.append(f"process {process.info['pid']}: {command[:160]}")
    samples = []
    for _ in range(10):
        rows = nvidia_smi("memory.used,utilization.gpu")
        if rows is None:
            return [*reasons, "nvidia-smi gives no answer"]
        samples.append(rows[0])
        time.sleep(0.5)
    memory, load = (statistics.median(column) for column in zip(*samples))
    if memory > BUSY_MEMORY_MIB:
        reasons.append(f"{memory:.0f} MiB GPU memory in use")
    if load > BUSY_UTILISATION:
        reasons.append(f"GPU utilisation {load:.0f} %")
    return reasons


def run_command(perf_gs: Path, scene: Path, preset: str, downsample: int) -> list[str]:
    return [str(perf_gs / ".venv" / "Scripts" / "python.exe"), "-m", "trainer.frontend.app", "--scene", str(scene),
            "--preset", preset, "--downsample", str(downsample), "--lens-strength", "0", "--seed", str(SEED),
            "--eval-holdout-stride", "8", "--no-viewer", "--save-ply", "--run-report", "--save-test-renders",
            "--run-name", f"{preset}_ds{downsample}"]


def _train(command: list[str], cwd: Path, log: Path) -> dict:
    """Run one training and sample the total GPU memory; peak = highest sample minus the median before the start."""
    baseline = statistics.median(nvidia_smi("memory.used")[0][0] for _ in range(5))
    peak, stop = [baseline], threading.Event()

    def sample() -> None:
        while not stop.wait(0.2):
            rows = nvidia_smi("memory.used")
            if rows:
                peak[0] = max(peak[0], rows[0][0])

    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()
    started = time.perf_counter()
    try:
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.Popen(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONUTF8": "1"})
            try:
                code = process.wait(timeout=TIMEOUT_S)
            except BaseException as error:  # the venv python.exe is a launcher: stop the real child too
                for child in psutil.Process(process.pid).children(recursive=True):
                    child.kill()
                process.kill()
                if not isinstance(error, subprocess.TimeoutExpired):
                    raise
                code = "timeout"
    finally:
        stop.set()
        watcher.join()
    return {"exit_code": code, "process_seconds": round(time.perf_counter() - started, 2),
            "baseline_mib": baseline, "peak_total_mib": peak[0], "peak_vram_mib": peak[0] - baseline}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("projects", type=Path, nargs="*")
    parser.add_argument("--perf-gs", type=Path, required=True)
    parser.add_argument("--exclude-face", action="append", default=[], metavar="PROJECT_NAME/FACE")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.check:
        reasons = gpu_jobs()
        print("\n".join(reasons) or "GPU is free")
        return 3 if reasons else 0

    failed = False
    for project in (path.resolve() for path in args.projects):
        splat = project / "products" / "splat"
        if args.dry_run:
            for preset, downsample in RUNS:
                print(f"(cwd {splat})", subprocess.list2cmdline(run_command(args.perf_gs, splat / "scene", preset, downsample)))
            continue
        faces = tuple(item.split("/")[1] for item in args.exclude_face if item.split("/")[0] == project.name)
        meta = stage_project(project, exclude_faces=faces)
        for preset, downsample in RUNS:
            run_dir = splat / "outputs" / "train" / f"{preset}_ds{downsample}"  # PERF-GS writes below its cwd
            result_path = run_dir / "splat_run.json"
            if result_path.is_file() and json.loads(result_path.read_text(encoding="utf-8"))["ok"]:
                print(f"skip {project.name} {run_dir.name}: done")
                continue
            reasons = gpu_jobs()
            if reasons:
                print("GPU is not free, stopped:", *reasons, sep="\n  ")
                return 3
            width, height = meta["image_size"]
            # PERF-GS keeps every image as float32 RGB plus one packed RGBA8 copy in RAM.
            needed = meta["images"] * width * height * 16 / downsample ** 2
            if psutil.virtual_memory().available < needed * 1.2:
                print(f"{run_dir.name}: needs {needed / 2**30:.0f} GiB RAM plus reserve, not enough free")
                failed = True
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"start {project.name} {run_dir.name}", flush=True)
            result = _train(run_command(args.perf_gs, splat / "scene", preset, downsample), splat, run_dir / "train.log")
            result["ok"] = (result["exit_code"] == 0 and (run_dir / "run_report.json").is_file()
                            and (run_dir / "output.ply").is_file())
            result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(run_dir.name, json.dumps(result), flush=True)
            failed |= not result["ok"]
            write_report(project)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
