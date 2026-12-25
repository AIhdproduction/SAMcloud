# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Resumable PERF-GS runs of staged projects (experiment); needs the GPU for itself.

``python -m samcloud.tools.splat_runs --perf-gs DIR PROJECT [PROJECT ...] [--exclude-face PROJECT_NAME/left]``

Runs every entry of ``splat_report.RUNS`` per project. Finished runs are skipped and failed ones retried, so the same
command continues after an interruption. ``--check`` only tests the GPU, ``--dry-run`` only prints the commands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

from samcloud.assistant.history import _try_lock
from samcloud.core.gpu_memory import nvidia_smi
from samcloud.tools.splat_report import RUNS, Run, write_report
from samcloud.tools.splat_staging import stage_project

SEED = 42
BUSY_MEMORY_MIB = 4000
BUSY_UTILISATION = 25
LOCK_FILE = Path(tempfile.gettempdir()) / "samcloud_splat_runs.lock"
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


def run_command(perf_gs: Path, scene: Path, run: Run) -> list[str]:
    return [str(perf_gs / ".venv" / "Scripts" / "python.exe"), "-m", "trainer.frontend.app", "--scene", str(scene),
            "--preset", run.preset, "--downsample", str(run.downsample), "--lens-strength", "0", "--seed", str(SEED),
            "--eval-holdout-stride", "8", "--no-viewer", "--save-ply", "--run-report", "--save-test-renders",
            "--run-name", run.name]


def _train(command: list[str], cwd: Path, log: Path, timeout: float) -> dict:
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
                code = process.wait(timeout=timeout)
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


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def run_project(project: Path, perf_gs: Path, faces: tuple[str, ...]) -> bool:
    """Do the open runs of one project; True when all are finished. Every skipped run is recorded with its reason."""
    splat = project / "products" / "splat"
    if not (splat / "splat_meta.json").is_file():
        reasons = gpu_jobs()  # another job may still be writing this project: do not touch it before the GPU is free
        if reasons:
            print(f"{project.name}: not staged, no run started. GPU is not free:", *reasons, sep="\n  ")
            return False
    meta = stage_project(project, exclude_faces=faces)
    done = True
    for run in RUNS:
        run_dir = splat / "outputs" / "train" / run.name  # PERF-GS writes below its cwd
        result_path = run_dir / "splat_run.json"
        previous = _read(result_path)
        if previous.get("ok"):
            print(f"{project.name} {run.name}: already finished")
            continue
        width, height = meta["image_size"]
        # PERF-GS keeps every image as float32 RGB plus one packed RGBA8 copy in RAM; 20 % reserve.
        needed = meta["images"] * width * height * 16 / run.downsample ** 2 * 1.2
        free = psutil.virtual_memory().available
        reasons = gpu_jobs()
        reason = ("GPU not free: " + "; ".join(reasons) if reasons else
                  f"needs {needed / 2**30:.0f} GiB free RAM, only {free / 2**30:.0f} GiB free" if free < needed else "")
        if reason:
            print(f"{project.name} {run.name}: not run, {reason}")
            _write(result_path, {**previous, "ok": False, "not_run": reason})
            done = False
            continue
        print(f"{project.name} {run.name}: start", flush=True)
        _write(result_path, {"ok": False, "exit_code": "interrupted"})  # replaced below unless this process dies
        result = _train(run_command(perf_gs, splat / "scene", run), splat, run_dir / "train.log", run.timeout_s)
        result["ok"] = (result["exit_code"] == 0 and (run_dir / "run_report.json").is_file()
                        and (run_dir / "output.ply").is_file())
        _write(result_path, result)
        print(f"{project.name} {run.name}: {json.dumps(result)}", flush=True)
        done &= result["ok"]
        write_report(project)
    write_report(project)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("projects", type=Path, nargs="*")
    parser.add_argument("--perf-gs", type=Path, required=True)
    parser.add_argument("--exclude-face", action="append", default=[], metavar="PROJECT_NAME/FACE")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        reasons = gpu_jobs()
        print("\n".join(reasons) or "GPU is free")
        return 3 if reasons else 0
    projects = [path.resolve() for path in args.projects]
    if args.dry_run:
        for project in projects:
            splat = project / "products" / "splat"
            for run in RUNS:
                print(f"(cwd {splat})", subprocess.list2cmdline(run_command(args.perf_gs, splat / "scene", run)))
        return 0

    with LOCK_FILE.open("a+b") as lock:  # the operating system releases the lock when this process ends or dies
        if not _try_lock(lock):
            print("Another splat_runs is active, not started")
            return 4
        finished = []
        for project in projects:
            faces = tuple(item.split("/")[1] for item in args.exclude_face if item.split("/")[0] == project.name)
            try:
                finished.append(run_project(project, args.perf_gs, faces))
            except (OSError, ValueError) as error:  # one unusable project must not stop the others
                print(f"{project.name}: FAILED, {error}")
                finished.append(False)
    return 0 if all(finished) else 1


if __name__ == "__main__":
    sys.exit(main())
