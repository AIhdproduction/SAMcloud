# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The two splat trainers: find them, run one training or one comparison in their own Python.

``gsplat`` (default, Apache-2.0) is a package with a Python environment of its own, because its Windows build needs
another PyTorch than SAMcloud; the training around it is SAMcloud's own code (gsplat_trainer.py).

``perf_gs`` (optional): PERF-GS (https://github.com/electronicarts/perf-gs) is not part of SAMcloud. Its NOTICE names parts under the
Inria licence, which allows research and evaluation only: a splat made with it is for non-commercial use.
The user's installation is never changed. A copy next to it gets short additions (masks, photos from disk instead of
RAM, start from given points); they fit exactly one version, which is checked by the hashes of the touched files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from samcloud.core.configuration import load_global_config
from samcloud.core.gpu_memory import nvidia_smi
from samcloud.core.paths import PROJECT_ROOT
from samcloud.splat.meta import read_json, write_json
from samcloud.splat.settings import DEFAULT_TRAINER
from samcloud.splat.source import SplatError

VERSIONS = {"gsplat": ("gsplat", "1.5.3"), "perf_gs": ("PERF-GS", "57daed2")}  # name, version or upstream commit
ENVIRONMENT = "SAMCLOUD_PERF_GS"
GSPLAT_ENVIRONMENT = "SAMCLOUD_GSPLAT"
WORKER = Path(__file__).with_name("trainer_worker.py")
MIN_FREE_GPU_GB = 3.0
MIN_FREE_RAM_GB = 8.0
CHECK_FILE = PROJECT_ROOT / "projects" / ".samcloud_splat_check.json"  # last test drawing of gsplat
CANNOT_DRAW = "splat.trainer.gsplat_broken"
CHECK_FAILED = "splat.trainer.gsplat_check_failed"  # this time; says nothing about the installation
_BROKEN = re.compile(r"No module named|cannot import name|DLL load failed|WinError (?:126|127|193)\b|undefined symbol"
                     r"|not compiled with CUDA|no kernel image|driver on your system is too old", re.IGNORECASE)
_PASSING = re.compile(r"WinError 1455|paging file|Auslagerungsdatei", re.IGNORECASE)  # too little memory to load a DLL
CARD_SECONDS = 30.0  # the pages ask on every build, a query takes 65 ms and up to 8 s when the driver hangs
_card_answers: dict[Any, tuple[float, Any]] = {}
CUDA_OWN_GB = 0.8  # what CUDA itself takes beside the memory PyTorch counts

_SSIM, _L1 = "shaders/losses/ssim_loss.slang", "shaders/losses/l1_l2_loss.slang"
_TARGETS, _APP, _CONFIG = "src/trainer/data/targets.py", "src/trainer/frontend/app.py", "src/trainer/config/config.py"
_HASHES = {  # of the untouched files with LF line ends
    _SSIM: "07ac38e5722a48f6bda679f0beed3afd1ad9d738a4b214de123f7ba00ee974a5",
    _L1: "3270dba663a0e0b102e12f670326a1e895b96400d18da246c0cfeacc5872915b",
    _TARGETS: "19c141ab8af8f61bf5b81f5e3cc7923e4012b12689ebef2aa43081f67d56a3d4",
    _APP: "84ec21fd5015017d47dcbbaa8dade141b226dffebfd2d2c49f64118b6f3d66b6",
    _CONFIG: "2964038e54709f0b6aa3e7c759be3dc0b6697ecbcbbbf6365a34dd84930a49ac",
}
_IGNORED = "if (target.a < 0.5) { dL_dC[p] = float4(0.0); return; }   // masked pixel: no gradient\n    "
_HELPER = "__import__('trainer.samcloud_hooks', fromlist=['x'])"
_PATCH = (  # (file, anchor, replacement); every anchor occurs exactly once
    (_SSIM, "y = target_image[uint2(q)].rgb;",
     "float4 seen = target_image[uint2(q)]; y = seen.a < 0.5 ? x : seen.rgb;   // masked pixel: looks perfect"),
    (_SSIM, "float3 y = target.rgb;", _IGNORED + "float3 y = target.rgb;"),
    (_L1, "float3 T = target.rgb;", _IGNORED + "float3 T = target.rgb;"),
    (_TARGETS, "self._use_alpha = use_alpha\n",
     f"self._use_alpha = use_alpha\n        self._linear_cache = {{}}\n"
     f"        self._srgb = {_HELPER}.PhotosOnDemand(scene, width, height, use_alpha)\n        return\n"),
    (_TARGETS, "sum(image.nbytes for image in self._srgb)", "0"),
    (_APP, "pipeline.targets.pack, [targets[i] for i in indices])",
     "lambda i: pipeline.targets.pack(targets.with_mask(i)), indices)"),
    (_APP, "initial_state=scene.colmapScene.initial_points,", f"initial_state={_HELPER}.start(scene.colmapScene.initial_points),"),
    (_CONFIG, "mean: float = 1.6e-4", "mean: float = float(__import__('os').environ.get('SAMCLOUD_SPLAT_MEAN_LR', '1.6e-4'))"),
)
_HOOKS = '''"""Added by SAMcloud: photos and masks from disk, start from given points or splats."""
import os
from pathlib import Path

import numpy as np

from trainer.data.colmap import load_colmap_image


class PhotosOnDemand:
    """Decodes a photo when it is asked for: float copies of all photos do not fit into RAM."""

    def __init__(self, scene, width, height, use_alpha):
        self.scene, self.size, self.use_alpha = scene, (width, height), use_alpha

    def __len__(self):
        return len(self.scene.images)

    def __getitem__(self, index):
        return load_colmap_image(self.scene.images[index], self.scene.image_dir, *self.size, load_alpha=self.use_alpha)

    def with_mask(self, index):
        """RGB plus alpha 0 where masks/<photo>.png is black."""
        import cv2

        photo = self[index][..., :3]
        path = Path(self.scene.image_dir).parent / "masks" / Path(self.scene.images[index].image_name).with_suffix(".png")
        if not path.is_file():
            return np.dstack([photo, np.ones(photo.shape[:2], np.float32)])
        mask = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_AREA)
        return np.dstack([photo, (mask > 254).astype(np.float32)])


def start(fallback):
    path = os.environ.get("SAMCLOUD_SPLAT_START", "")
    if path.endswith(".ply"):
        from trainer.data.ply import load_ply

        return load_ply(path)
    if not path:
        return fallback
    from scipy.spatial import cKDTree

    with np.load(path) as stored:
        xyz, rgb = stored["xyz"].astype(np.float32), stored["rgb"].astype(np.float32) / 255
    apart = cKDTree(xyz).query(xyz, k=4, workers=-1)[0][:, 1:]
    size = np.log(np.sqrt(np.maximum((apart ** 2).mean(axis=1), 1e-7))).astype(np.float32)
    turn = np.zeros((len(xyz), 4), np.float32)
    turn[:, 0] = 1
    return {"means": xyz, "log_scales": np.repeat(size[:, None], 3, axis=1), "rot_quats": turn,
            "opacities": np.full(len(xyz), 0.1, np.float32), "color_logits": (rgb - 0.5) / np.float32(0.28209479)}
'''


def trainer_directory(trainer: str = "perf_gs") -> Path:
    variable, setting, folder = (GSPLAT_ENVIRONMENT, "gsplat_directory", "gsplat") if trainer == "gsplat" else (
        ENVIRONMENT, "trainer_directory", "perf-gs")
    configured = os.environ.get(variable, "").strip().strip('"')
    if not configured:
        configured = str(load_global_config("splat.yaml").get(setting) or "").strip()
    return Path(configured) if configured else PROJECT_ROOT / "tools" / folder


def _python(root: Path) -> Path:
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _source(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _gsplat_version(root: Path) -> str | None:
    """Version of the installed package, read from its folder name: starting its Python would take seconds."""
    for folder in (root / ".venv").glob("[Ll]ib/**/site-packages/gsplat-*.dist-info"):
        return folder.name.removeprefix("gsplat-").removesuffix(".dist-info").split("+")[0]
    return None


def availability(trainer: str = DEFAULT_TRAINER) -> dict[str, object]:
    """``{"ok", "reason_key", "path"}``: installed, in the supported version, with its own Python and an NVIDIA GPU."""
    root = trainer_directory(trainer)

    def answer(key: str = "") -> dict[str, object]:
        return {"ok": not key, "reason_key": key, "path": str(root)}

    def check_card() -> dict[str, object]:
        from samcloud.splat import plan

        # Even an idle card must have room for the smallest training. Check free memory again at run time.
        cards = _card("memory.total")
        if not cards or plan.capacity(cards[0][0] / 1024, trainer) < plan.MIN_CAPACITY:
            return answer("splat.trainer.no_gpu")
        return answer()

    if trainer == "gsplat":
        version = _gsplat_version(root) if _python(root).is_file() else None
        if version != VERSIONS["gsplat"][1]:
            return answer("splat.trainer.gsplat_version" if version else "splat.trainer.gsplat_missing")
        return check_card()
    if not (root / "src" / "trainer").is_dir():
        return answer("splat.trainer.missing")
    if not _python(root).is_file():
        return answer("splat.trainer.no_environment")
    try:
        same = all(hashlib.sha256(_source(root / name).encode("utf-8")).hexdigest() == wanted for name, wanted in _HASHES.items())
    except (OSError, UnicodeDecodeError):
        same = False
    if not same:
        return answer("splat.trainer.wrong_version")
    return check_card()


def _card(field: str) -> list[list[float]] | None:
    """A fact of the graphics card that hardly changes, asked at most every ``CARD_SECONDS``."""
    asked, answer = _card_answers.get((nvidia_smi, field), (0.0, None))
    if not asked or time.monotonic() - asked > CARD_SECONDS:
        answer = nvidia_smi(field)
        _card_answers[nvidia_smi, field] = time.monotonic(), answer
    return answer


def _contents(folder: Path) -> list[Any]:
    """Names in a folder, of files and installed packages with their time; not of other folders, Python fills them while it runs."""
    try:
        with os.scandir(folder) as entries:
            return sorted([entry.name, *((entry.stat().st_size, entry.stat().st_mtime_ns) if entry.is_file() else (entry.stat().st_mtime_ns,) if entry.name.endswith(".dist-info") else ())]
                          for entry in entries if entry.name != "__pycache__")
    except OSError:
        return []


def environment(root: Path | None = None) -> list[Any]:
    """What a test drawing of gsplat depends on: the folder, what is installed in it and the graphics driver."""
    root = root or trainer_directory("gsplat")
    places = ("Lib/site-packages", "lib/python3*/site-packages")  # Windows, Linux
    packages = [folder for place in places for folder in sorted((root / ".venv").glob(place))]
    contents = [_contents(folder / name) for folder in packages for name in (".", "gsplat", "torch/lib")]
    return [str(root), hashlib.sha256(json.dumps(contents).encode("utf-8")).hexdigest()[:16], _card("driver_version")]


def last_check(now: list[Any] | None = None) -> dict[str, Any] | None:
    """``{"environment", "error"}`` of the test drawing in the present environment, "" = it can draw; None = not tested."""
    stored = read_json(CHECK_FILE)
    return stored if stored and stored.get("environment") == (now or environment()) else None


def usable(trainer: str = DEFAULT_TRAINER) -> dict[str, object]:
    """:func:`availability` and, for gsplat, the last test drawing. Starts nothing."""
    available = availability(trainer)
    if available["ok"] and trainer == "gsplat" and (last_check() or {}).get("error"):
        return {**available, "ok": False, "reason_key": CANNOT_DRAW}
    return available


def check_drawing(log: Path, *, cwd: Path) -> None:
    """Let gsplat draw a small picture (some seconds); the result is kept for :func:`usable`.

    Raises :class:`SplatError`. Only a broken installation is kept: too little memory, a busy or hidden card pass."""
    tested, error = environment(), None
    try:
        run_worker(["check"], log, cwd=cwd, timeout_s=900, trainer="gsplat")
    except SplatError as failed:
        if failed.key != "splat.error.training":
            raise
        if "out of memory" in str(failed).lower():
            raise SplatError("splat.error.gpu_memory", str(failed)) from failed
        if not _BROKEN.search(str(failed)) or _PASSING.search(str(failed)):
            raise SplatError(CHECK_FAILED, f"gsplat could not draw a test picture. {failed}") from failed
        error = failed
    try:
        write_json(CHECK_FILE, {"environment": tested, "error": str(error or "")})
    except OSError as problem:  # only remembered for the app
        print(f"WARNING: The result of the splat trainer check was not saved: {problem}", flush=True)
    if error is not None:
        raise SplatError(CANNOT_DRAW, f"gsplat cannot draw, run setup_gsplat.bat again. {error}") from error


def patched_copy(root: Path) -> Path:
    """The copy with SAMcloud's additions; made once per version of trainer and patch, the original stays as it is."""
    tag = hashlib.sha256(json.dumps([_HASHES, _PATCH, _HOOKS]).encode("utf-8")).hexdigest()[:10]
    target = root.with_name(f"{root.name}-samcloud-{tag}")
    if target.is_dir():
        return target
    building = root.with_name(f"{target.name}.{os.getpid()}.tmp")
    for folder in ("src", "shaders"):
        shutil.copytree(root / folder, building / folder, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for name in ("LICENSE", "NOTICE.md"):
        shutil.copy2(root / name, building / name)
    for name, anchor, replacement in _PATCH:
        text = _source(building / name)
        if text.count(anchor) != 1:
            raise SplatError("splat.trainer.wrong_version", f"{name}: the place to change was found {text.count(anchor)} times")
        (building / name).write_text(text.replace(anchor, replacement), encoding="utf-8", newline="\n")
    (building / "src" / "trainer" / "samcloud_hooks.py").write_text(_HOOKS, encoding="utf-8", newline="\n")
    try:
        os.rename(building, target)
    except OSError:
        if not target.is_dir():  # otherwise another run was faster
            raise
    return target


_PLACE = re.compile(r'\s*File "(.+)", line (\d+), in (.+)')
_ERROR = re.compile(r"(?:\w+\.)*\w*(?:Error|Exception)(?::|$)")
_ASSERTION = re.compile(r"([^\\/]+:\d+): .*?(Assertion .*failed)")


def _cause(log: Path) -> str:
    """What broke a trainer: first failed assertion of the graphics card, first error with its place; else the last lines.

    CUDA reports a failed assertion late and ends with general advice, so neither the end of the log nor the place alone helps."""
    lines = [line.rstrip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    found = [f"{match[1]}: {match[2]}" for match in map(_ASSERTION.search, lines) if match][:1]
    places: list[tuple[str, str]] = []
    for line in lines:
        if match := _PLACE.match(line):
            places.append((match[1], f"{re.split(r'[\\/]', match[1])[-1]}:{match[2]} in {match[3]}"))
        elif _ERROR.match(line):
            own = [place for path, place in places if "samcloud" in re.split(r"[\\/]", path)]  # not inside a library
            place = (own or [place for _, place in places] or [""])[-1]
            found.append(line[:400] + (f" ({place})" if place else ""))
            break
    return " | ".join(found or lines[-4:]) or "it wrote no message, something outside ended it or it could not start"


def run_worker(arguments: list[str], log: Path, *, cwd: Path, environment: dict[str, str] | None = None,
               on_line: Callable[[str], None] | None = None, timeout_s: float = 12 * 3600, trainer: str = DEFAULT_TRAINER) -> dict:
    """Run ``trainer_worker.py`` with the trainer's Python; it ends when this process ends.

    Returns seconds and memory figures; raises :class:`SplatError` on failure or when the machine runs out of memory."""
    import psutil  # here, so that the app opens without it

    root = trainer_directory(trainer)
    modules = PROJECT_ROOT if trainer == "gsplat" else patched_copy(root) / "src"
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(modules), "SAMCLOUD_SPLAT_TRAINER": trainer,
           **(environment or {})}
    before = nvidia_smi("memory.used")
    figures = {"baseline_mib": before[0][0] if before else 0.0, "peak_mib": 0.0, "min_free_ram_gb": 1e9}
    stop, reason = threading.Event(), []
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    process = subprocess.Popen([str(_python(root)), str(WORKER), str(os.getpid()), *arguments], cwd=cwd, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                               creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)

    def kill() -> None:  # the venv python.exe is only a launcher
        try:
            for child in psutil.Process(process.pid).children(recursive=True):
                child.kill()
        except psutil.Error:
            pass
        process.kill()

    def guard() -> None:
        low = 0
        while not stop.wait(1.0):
            ram = psutil.virtual_memory().available / 2**30
            figures["min_free_ram_gb"] = min(figures["min_free_ram_gb"], round(ram, 1))
            rows = nvidia_smi("memory.used,memory.total")
            free = (rows[0][1] - rows[0][0]) / 1024 if rows else 99.0
            if rows:
                figures["peak_mib"] = max(figures["peak_mib"], rows[0][0] - figures["baseline_mib"])
            low = low + 1 if ram < MIN_FREE_RAM_GB or free < MIN_FREE_GPU_GB else 0
            if low >= 3 or time.perf_counter() - started > timeout_s:
                key = "splat.error.timeout" if low < 3 else "splat.error.memory" if ram < MIN_FREE_RAM_GB else "splat.error.gpu_memory"
                reason[:] = [key, f"{ram:.1f} GB main memory and {free:.1f} GB graphics memory were free"]
                kill()
                return

    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    try:
        with log.open("w", encoding="utf-8", buffering=1) as output:
            for line in process.stdout:
                output.write(line)
                if on_line is not None:
                    on_line(line)
        code = process.wait()
    except BaseException:
        kill()
        raise
    finally:
        stop.set()
        watcher.join()
    if reason:
        raise SplatError(reason[0], f"Stopped, {reason[1]}; see {log}")
    if code != 0:
        raise SplatError("splat.error.training", f"The trainer ended with code {code}: {_cause(log)}; see {log}")
    return {"seconds": round(time.perf_counter() - started, 1), **figures}


_STEP = re.compile(r"iter (\d+): train step")


def train(scene: Path, start: Path, name: str, *, cwd: Path, steps: int, splats: int, downsample: int,
          free_gb: float | None, on_progress: Callable[[float], None] | None = None, exposure: bool = False,
          fine_tune: bool = False, trainer: str = DEFAULT_TRAINER) -> tuple[Path, dict]:
    """One training without densification: the start points decide where splats are. Returns (output.ply, figures)."""
    output = cwd / "outputs" / "train" / name / "output.ply"
    budget = None if free_gb is None else free_gb - MIN_FREE_GPU_GB
    if trainer == "gsplat":
        command = ["train", "--scene", str(scene), "--start", str(start), "--output", str(output), "--iters", str(steps),
                   "--downsample", str(downsample), *(["--exposure"] if exposure else []), *(["--fine-tune"] if fine_tune else [])]
        if budget is not None:
            command += ["--vram-budget-gib", f"{max(1.0, budget - CUDA_OWN_GB):.1f}"]
        environment = {}
    else:
        command, environment = _perf_gs_command(scene, start, name, steps, splats, downsample, budget, exposure, fine_tune)

    def line(text: str) -> None:
        found = _STEP.search(text)
        if found and on_progress is not None:
            on_progress(int(found[1]) / steps)

    figures = run_worker(command, cwd / "logs" / f"{name}.log", cwd=cwd, environment=environment, on_line=line, trainer=trainer)
    if not output.is_file():
        raise SplatError("splat.error.training", f"The trainer wrote no result for {name}")
    return output, figures


def _perf_gs_command(scene: Path, start: Path, name: str, steps: int, splats: int, downsample: int, budget: float | None,
                     exposure: bool, fine_tune: bool) -> tuple[list[str], dict[str, str]]:
    command = ["train", "--scene", str(scene), "--preset", "quality", "--no-stereo-init", "--densify-mode", "none",
               "--downsample", str(downsample), "--iters", str(steps), "--max-splats", str(splats), "--lens-strength", "0",
               "--seed", "42", "--eval", "0", "--no-evaluation", "--no-viewer", "--save-ply", "--run-name", name]
    if budget is not None:
        command += ["--vram-budget-gib", f"{max(1.0, budget):.1f}"]
    if exposure:
        command.append("--ppisp")
    environment = {"SAMCLOUD_SPLAT_START": str(start)}
    if fine_tune:  # gentle: the places are already right
        command += ["--sh-band-interval", "1"]
        environment["SAMCLOUD_SPLAT_MEAN_LR"] = "1.6e-5"
    return command, environment
