# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Splat training of large projects: points on the picture edge, photos without points, readable errors, going on after one."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch.overrides import TorchFunctionMode

from samcloud.splat import depth_points, meta, plan, run, scene, source, trainer, views
from stairwell import WALK, treads
from test_splat_staging import _facts, _keep_work, fake_run  # noqa: F401 - fixture


class CardDivision(TorchFunctionMode):
    """CUDA divides a tensor by a number as a product with the rounded inverse; the processor divides exactly."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.Tensor.div, torch.Tensor.__truediv__, torch.true_divide) and isinstance(args[1], (int, float)):
            return args[0] * float(np.float32(1) / np.float32(args[1]))
        return func(*args, **(kwargs or {}))


@pytest.fixture
def gsplat_trainer(monkeypatch):
    """The training module on the processor; gsplat itself is only installed in the Python of the trainer."""
    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(rasterization=None))
    monkeypatch.delitem(sys.modules, "samcloud.splat.gsplat_trainer", raising=False)
    module = importlib.import_module("samcloud.splat.gsplat_trainer")
    monkeypatch.setattr(module, "DEVICE", "cpu")
    yield module
    sys.modules.pop("samcloud.splat.gsplat_trainer", None)


def _edge(size):
    return float(np.nextafter(np.float32(size), np.float32(0)))


# ---- points on the picture edge ----


@pytest.mark.parametrize("width, height", [(1920, 1920), (480, 480), (1232, 1232), (4000, 3000), (3000, 4000)])
def test_points_on_the_last_pixel_stay_in_the_last_cell(gsplat_trainer, width, height):
    camera, view = (width, height, 1.0, 1.0, 0.0, 0.0), torch.eye(4)
    lines = round(gsplat_trainer.DEPTH_CELLS * height / width)
    for u, v, line, column in ((_edge(width), 0.5, 0, -1), (0.5, _edge(height), lines - 1, 0), (_edge(width), _edge(height), lines - 1, -1)):
        with CardDivision():
            image = gsplat_trainer.nearest_surface(torch.tensor([[u, v, 1.0]]), view, camera)
        assert image.shape == (lines, gsplat_trainer.DEPTH_CELLS) and image[line, column] == 1.0
        assert int(torch.isfinite(image).sum()) == 4  # the corner cell and its neighbours, nothing on the other side


def test_other_points_keep_their_cell(gsplat_trainer):
    rng = np.random.default_rng(0)
    xyz = torch.tensor(np.c_[rng.uniform(0, 480, (5000, 2)), np.ones(5000)] * rng.uniform(1, 130, (5000, 1)), dtype=torch.float32)
    image = gsplat_trainer.nearest_surface(xyz, torch.eye(4), (480, 480, 1.0, 1.0, 0.0, 0.0))
    u, v = xyz[:, 0] / xyz[:, 2], xyz[:, 1] / xyz[:, 2]
    wanted = np.full((207, 207), np.inf)
    for line, column, depth in zip((v * 205 / 480).long().tolist(), (u * 205 / 480).long().tolist(), xyz[:, 2].tolist()):
        part = wanted[line:line + 3, column:column + 3]
        np.minimum(part, depth, out=part)
    assert np.array_equal(image.numpy(), wanted[1:-1, 1:-1].astype(np.float32))


@pytest.mark.parametrize("lines, columns", [(616, 616), (510, 616), (616, 509), (462, 616)])
def test_own_depth_points_on_the_edge_stay_in_the_image(lines, columns):
    grid = (round(154 * lines / 616), round(154 * columns / 616))
    one = SimpleNamespace(turn=torch.eye(3)[None], shift=torch.zeros(1, 3), lens=torch.tensor([[1.0, 1.0, 0.0, 0.0]]), shape=(lines, columns))
    for shape in (grid, (lines, columns)):
        with CardDivision():
            rows, v, u, _ = depth_points._Agreement.project(one, 0, torch.tensor([[_edge(columns), _edge(lines), 1.0]]), shape)
        assert (rows.tolist(), v.tolist(), u.tolist()) == ([0], [shape[0] - 1], [shape[1] - 1])


@pytest.mark.parametrize("size", [480, 1232, 1920, 3000, 4000])
def test_mask_and_colour_lookup_stay_in_the_photo(size):
    """``scene._View`` keeps 0..1 and multiplies only: the largest number below 1 never reaches the size."""
    photo = SimpleNamespace(pose=np.eye(4)[:3])
    view = scene._View(torch.tensor([[_edge(1), _edge(1), 1.0]]), photo, (1, 1, 1.0, 1.0, 0.0, 0.0), 1.0)
    _, u, v = view.visible((size, size))
    assert u.tolist() == v.tolist() == [size - 1]


def test_start_view_score_survives_a_point_on_the_edge():
    edge = np.nextafter(1.0, 0)  # 1 + edge is rounded to 2
    cloud = np.array([[1.0, -edge, 0.57699999]] * 40)
    score, _ = views.view_score(np.zeros(3), 0.0, 0.0, cloud)
    assert score == 0.0  # one cell only


# ---- photos without points, far points, huge splats ----


def test_photo_without_points_has_no_surface(gsplat_trainer):
    camera = (480, 480, 240.0, 240.0, 240.0, 240.0)
    for xyz in (torch.empty(0, 3), torch.tensor([[0.0, 0.0, -5.0]]), torch.tensor([[1e6, 0.0, 1.0]])):
        image = gsplat_trainer.nearest_surface(xyz, torch.eye(4), camera)
        assert image.shape == (205, 205) and torch.isinf(image).all()


def _state(xyz, sigma, columns=14):
    table = torch.zeros(len(xyz), columns)
    table[:, :3], table[:, 3:6], table[:, 6], table[:, 10] = torch.tensor(xyz), float(np.log(sigma)), 1, 1
    return {"table": table, "mean": torch.zeros_like(table, dtype=torch.bfloat16), "square": torch.zeros_like(table),
            "count": torch.zeros(len(table)), "floor": torch.full((len(table),), 0.01), "largest": torch.full((len(table),), float(np.log(8 * sigma))),
            "step": torch.full((len(table),), 0.001)}


@pytest.mark.parametrize("xyz, seen", [([[0.0, 0.0, -500.0]], 0), ([[0.0, 0.0, 130.0], [3.0, 1.0, 0.5]], 2)])
def test_training_step_without_splats_with_far_and_with_huge_ones(gsplat_trainer, monkeypatch, xyz, seen):
    drawn = []

    def rasterization(place, turn, size, opacity, colour, view, matrix, width, height, **options):
        drawn.append(len(place))
        value = (colour[:, 0].mean(0) + size.mean() + opacity.mean() + turn.mean() + place[:, :2].mean()) / 100
        return torch.cat([value.expand(1, height, width, 3), place[:, 2].mean().expand(1, height, width, 1)], 3), torch.ones(1, height, width, 1), {}

    monkeypatch.setattr(gsplat_trainer, "rasterization", rasterization)
    state, camera = _state(xyz, 24.0), (64, 64, 32.0, 32.0, 32.0, 32.0)
    options = SimpleNamespace(fine_tune=False, iters=100, sh_degree=0, clip=0.02, exposure=True, ssim=0.3, depth_until=0.4, move_until=0.6)
    surface = gsplat_trainer.nearest_surface(torch.empty(0, 3), torch.eye(4), camera).half()
    before = state["table"].clone()
    loss, picture = gsplat_trainer._step(state, torch.zeros(len(xyz)), torch.eye(4), camera, torch.full((3, 64, 64), 0.5),
                                         torch.ones(1, 64, 64, dtype=torch.bool), torch.zeros(3), gsplat_trainer.Similarity(), options,
                                         torch.full((14,), 1e-3), 0.1, surface, 10)
    assert drawn == ([seen] if seen else []) and picture.shape == (3, 64, 64)
    assert torch.isfinite(loss) and torch.isfinite(state["table"]).all() and torch.equal(state["table"], before) == (not seen)


# ---- readable errors ----

_LOG = r"""C:\runner\_work\pytorch\aten\src\ATen\native\cuda\ScatterGatherKernel.cu:145: block: [20,0,0], thread: [123,0,0] Assertion `idx_dim >= 0 && idx_dim < index_size && "index out of bounds"` failed.
C:\runner\_work\pytorch\aten\src\ATen\native\cuda\ScatterGatherKernel.cu:145: block: [21,0,0], thread: [1,0,0] Assertion `second` failed.
Traceback (most recent call last):
  File "D:\app\samcloud\splat\trainer_worker.py", line 184, in main
    train(sys.argv[3:])
  File "D:\app\samcloud\splat\gsplat_trainer.py", line 141, in nearest_surface
    local = local[local[:, 2] > 1e-6]
  File "D:\app\tools\gsplat\Lib\site-packages\torch\functional.py", line 9, in inner
    return run()
RuntimeError: CUDA error: device-side assert triggered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

"""


def _failing_worker(tmp_path, monkeypatch, text):
    script = tmp_path / "worker.py"
    script.write_text(f"import sys\nsys.stdout.reconfigure(encoding='utf-8')\nprint({text!r}, end='')\nsys.exit(1)\n", encoding="utf-8")
    monkeypatch.setattr(trainer, "trainer_directory", lambda kind: tmp_path)
    monkeypatch.setattr(trainer, "_python", lambda root: sys.executable)
    monkeypatch.setattr(trainer, "WORKER", script)
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: [])
    monkeypatch.setattr(trainer, "MIN_FREE_RAM_GB", 0.0)
    with pytest.raises(source.SplatError) as error:
        trainer.run_worker([], tmp_path / "worker.log", cwd=tmp_path)
    assert error.value.key == "splat.error.training" and "worker.log" in str(error.value)
    return str(error.value)


def test_error_names_the_first_cause_and_its_place(tmp_path, monkeypatch):
    text = _failing_worker(tmp_path, monkeypatch, "4000 photos, ready\n" + _LOG)
    assert "ScatterGatherKernel.cu:145" in text and "index out of bounds" in text and "`second`" not in text
    assert "RuntimeError: CUDA error: device-side assert triggered" in text and "gsplat_trainer.py:141 in nearest_surface" in text
    assert "CUDA_LAUNCH_BLOCKING" not in text and "TORCH_USE_CUDA_DSA" not in text


def test_error_of_a_plain_exception_and_of_a_silent_end(tmp_path, monkeypatch):
    chained = _LOG[_LOG.index("Traceback"):].replace("RuntimeError: CUDA error: device-side assert triggered", "OSError: Unreadable: x.png")
    text = _failing_worker(tmp_path, monkeypatch, chained + "During handling of the above exception, another exception occurred:\nValueError: later\n")
    assert "OSError: Unreadable: x.png" in text and "later" not in text
    assert "last words" in _failing_worker(tmp_path, monkeypatch, "iter 100: train step\nlast words\n")


# ---- going on after an error, time of the masks ----


def test_masks_and_points_are_kept_after_a_failed_reference(fake_run, monkeypatch):  # noqa: F811
    project, state = fake_run
    _keep_work(project)
    state["stop"], state["error"] = "reference", source.SplatError("splat.error.training", "broken")
    assert run.run_splat(project, "fine") == 1
    record = meta.read_json(project / "products/splat/work/steps.json")
    assert set(record) == {"masks", "points"}
    # as in the runs made so far: another value would find the persons of thousands of photos again
    facts = meta.read_json(project / "products/splat/work/survey.json")
    identity = run._photo_identity(run.Run(project), source.load_project(project), source.read_cameras(source.dense_model(project)))[1]
    first = json.dumps([1, facts["signature"], facts["units_per_metre"], identity, "gsplat", 1])
    assert record["masks"]["signature"] == hashlib.sha256(json.dumps([first, "masks", {"indoor": True}], sort_keys=True).encode()).hexdigest()[:16]

    def again(*args, **options):
        raise AssertionError("a finished step ran again")

    monkeypatch.setattr(scene, "label_photos", again)
    monkeypatch.setattr(scene, "write_masks", again)
    state["stop"] = None
    assert run.run_splat(project, "fine") == 0
    after = meta.read_json(project / "products/splat/work/steps.json")
    assert after["masks"] == record["masks"] and after["points"] == record["points"]


def test_time_of_the_masks_follows_the_photo_size(fake_run, monkeypatch):  # noqa: F811
    assert 2550 * plan.mask_seconds(1232, 1232) == pytest.approx(776, rel=0.03)  # measured, one tile
    assert 4560 * plan.mask_seconds(1920, 1920) == pytest.approx(7391, rel=0.03)  # nine tiles
    assert plan.mask_seconds(1500, 1000) == 0.3 and plan.mask_seconds(1920, 1080) == pytest.approx(6 * 0.18)  # tiles, not area
    assert plan.mask_seconds(4000, 3000) == pytest.approx(20 * 0.18)

    def minutes(side):
        facts = _facts(4560, width=side, height=side)
        return plan.minutes_for(facts, {"compact": plan.Size(0.03, 1, 1, 1)}, "compact")

    assert minutes(1920) - minutes(1232) == pytest.approx(4560 * (1.62 - 0.3) / 60, rel=0.05)
    project, state = fake_run
    seen, step = [], run.Run.step
    monkeypatch.setattr(run.Run, "step", lambda self, name, *args, **options: (seen.append((name, self.weights.get("masks"))),
                                                                               step(self, name, *args, **options))[1])
    state["stop"] = "reference"
    run.run_splat(project, "fine")
    assert dict(seen)["masks"] == pytest.approx(48 * plan.mask_seconds(64, 48))


# ---- can the trainer draw? ----


def _environment(tmp_path, monkeypatch, output, code):
    """A gsplat environment whose worker prints ``output`` and ends with ``code``."""
    packages = tmp_path / "gsplat/.venv/Lib/site-packages"
    (packages / "gsplat-1.5.3+pt24cu124.dist-info").mkdir(parents=True)
    python = trainer._python(tmp_path / "gsplat")
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("x", encoding="utf-8")
    script = tmp_path / "check_worker.py"
    script.write_text(f"import sys\nassert sys.argv[2:] == ['check']\nprint({output!r})\nsys.exit({code})\n", encoding="utf-8")
    monkeypatch.setenv(trainer.GSPLAT_ENVIRONMENT, str(tmp_path / "gsplat"))
    monkeypatch.setattr(trainer, "CHECK_FILE", tmp_path / "check.json")
    monkeypatch.setattr(trainer, "WORKER", script)
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: [[24000.0, 48000.0]] if "memory" in query else [[610.88]])
    monkeypatch.setattr(trainer, "MIN_FREE_RAM_GB", 0.0)
    monkeypatch.setattr(trainer, "_python", lambda root: Path(sys.executable))
    return packages


_NO_PACKAGING = """Traceback (most recent call last):
  File "D:\\app\\tools\\gsplat\\Lib\\site-packages\\gsplat\\cuda\\_backend.py", line 15, in <module>
    from packaging import version
ModuleNotFoundError: No module named 'packaging'"""


def test_missing_package_is_found_and_remembered_for_this_environment(tmp_path, monkeypatch):
    packages = _environment(tmp_path, monkeypatch, _NO_PACKAGING, 1)
    assert trainer.usable()["ok"] and trainer.last_check() is None  # not tested yet
    with pytest.raises(source.SplatError, match="setup_gsplat.bat.*No module named 'packaging'.*_backend.py:15") as error:
        trainer.check_drawing(tmp_path / "check.log", cwd=tmp_path)
    assert error.value.key == "splat.trainer.gsplat_broken" == trainer.usable()["reason_key"] and not trainer.usable()["ok"]
    assert trainer.availability()["ok"]  # the files are there, that alone says nothing
    (packages / "packaging-26.4.dist-info").mkdir()  # the setup ran again
    assert trainer.usable()["ok"] and trainer.last_check() is None


def test_successful_check_is_remembered_and_little_memory_is_not(tmp_path, monkeypatch):
    _environment(tmp_path, monkeypatch, "torch.OutOfMemoryError: CUDA out of memory.", 1)
    with pytest.raises(source.SplatError) as error:
        trainer.check_drawing(tmp_path / "check.log", cwd=tmp_path)
    assert error.value.key == "splat.error.gpu_memory" and trainer.last_check() is None and trainer.usable()["ok"]
    trainer.WORKER.write_text("print('Drawing works')\n", encoding="utf-8")
    trainer.check_drawing(tmp_path / "check.log", cwd=tmp_path)
    assert trainer.last_check()["error"] == "" and trainer.usable()["ok"]


def test_run_tests_the_drawing_before_the_masks(fake_run, monkeypatch):  # noqa: F811
    project, state = fake_run

    def broken(log, *, cwd):
        raise source.SplatError(trainer.CANNOT_DRAW, "No module named 'packaging'")

    labelled = []
    label = scene.label_photos
    monkeypatch.setattr(scene, "label_photos", lambda *args: (labelled.append(1), label(*args)))
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "check_drawing", broken)
        assert run.run_splat(project, "fine") == 1
    status = meta.load_splat_status(project)
    assert status["message_key"] == "splat.trainer.gsplat_broken" and "packaging" in status["error"]
    assert not labelled and not state["trained"]
    assert run.run_splat(project, "fine") == 0 and labelled and len(state["checks"]) == 1
    assert run.run_splat(project, "fine") == 0 and len(state["checks"]) == 1  # finished: nothing to test


def test_perf_gs_is_not_tested_with_gsplat(fake_run):  # noqa: F811
    from samcloud.splat import settings

    project, state = fake_run
    settings.write_splat_settings(project, trainer="perf_gs")
    assert run.run_splat(project, "fine") == 0 and "checks" not in state


def test_test_picture_needs_drawing_and_gradients(gsplat_trainer, monkeypatch, capsys):
    def rasterization(place, turn, size, opacity, colour, view, matrix, width, height, **options):
        value = place.sum() + colour.sum() + size.sum() + opacity.sum() + turn.sum()
        return value.expand(1, height, width, 4), torch.ones(1, height, width, 1), {}

    with pytest.raises(TypeError):  # nothing there to draw with
        gsplat_trainer.check()
    monkeypatch.setattr(gsplat_trainer, "rasterization", rasterization)
    gsplat_trainer.check()
    assert "Drawing works" in capsys.readouterr().out
    monkeypatch.setattr(gsplat_trainer, "rasterization", lambda *a, **k: (rasterization(*a, **k)[0] * float("nan"), torch.ones(1, 480, 480, 1), {}))
    with pytest.raises(RuntimeError, match="empty or broken"):
        gsplat_trainer.check()


def test_setup_installs_packaging_and_draws():
    from samcloud.core.paths import PROJECT_ROOT

    assert "packaging==" in (PROJECT_ROOT / "requirements-gsplat.txt").read_text(encoding="utf-8")
    setup = (PROJECT_ROOT / "setup_gsplat.bat").read_text(encoding="utf-8")
    assert setup.index("pip install") < setup.index("gsplat_trainer import check; check()") < setup.index("is ready")


def test_app_checks_once_in_the_background_and_only_when_the_card_is_free(tmp_path, monkeypatch):
    from samcloud.app import splat_jobs

    _environment(tmp_path, monkeypatch, _NO_PACKAGING, 1)
    monkeypatch.setattr(trainer, "_python", lambda root: tmp_path / "check_worker.py")  # a file that exists
    started, state = [], {"busy": True}
    monkeypatch.setattr(splat_jobs, "Thread", lambda target, **options: SimpleNamespace(start=lambda: started.append(target), is_alive=lambda: False))
    monkeypatch.setattr(splat_jobs, "busy", lambda: state["busy"])
    monkeypatch.setattr(splat_jobs, "_checked", {})
    monkeypatch.setattr(splat_jobs, "_check_thread", None, raising=False)
    monkeypatch.setattr(splat_jobs, "_check_wanted", False)
    splat_jobs.want_check("gsplat")
    splat_jobs.tick()
    assert started == []  # switched off in the tests
    monkeypatch.delenv("SAMCLOUD_SPLAT_CHECK")
    splat_jobs.want_check("perf_gs")
    splat_jobs.want_check("gsplat")
    splat_jobs.tick()
    assert started == []  # another job uses the card
    state["busy"] = False
    for _ in range(3):
        splat_jobs.want_check("gsplat")
        splat_jobs.tick()
    assert started == [splat_jobs._check_trainer]
    for language in ("de", "en"):
        text = json.loads((splat_jobs.PROJECT_ROOT / f"samcloud/app/locales/{language}/splat.json").read_text(encoding="utf-8"))
        assert "setup_gsplat.bat" in text["trainer"]["gsplat_broken"]


@pytest.mark.parametrize("message", [
    "RuntimeError: CUDA error: GPU busy or unavailable", "RuntimeError: No CUDA GPUs are available",
    "OSError: [WinError 1455] Die Auslagerungsdatei ist zu klein. Error loading torch_cpu.dll", "RuntimeError: cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
    "ImportError: DLL load failed while importing csrc: Die Auslagerungsdatei ist zu klein", ""])
def test_passing_trouble_is_not_remembered(tmp_path, monkeypatch, message):
    _environment(tmp_path, monkeypatch, message, 1)
    with pytest.raises(source.SplatError) as error:
        trainer.check_drawing(tmp_path / "check.log", cwd=tmp_path)
    assert error.value.key == "splat.trainer.gsplat_check_failed" and trainer.usable()["ok"] and not trainer.CHECK_FILE.exists()


@pytest.mark.parametrize("message", ["OSError: [WinError 126] module not found. Error loading c10.dll", "ImportError: DLL load failed while importing csrc: not found",
                                     "AssertionError: Torch not compiled with CUDA enabled"])
def test_broken_installation_is_remembered_until_its_files_change(tmp_path, monkeypatch, message):
    packages = _environment(tmp_path, monkeypatch, message, 1)
    with pytest.raises(source.SplatError):
        trainer.check_drawing(tmp_path / "check.log", cwd=tmp_path)
    assert trainer.usable()["reason_key"] == trainer.CANNOT_DRAW
    (packages / "__pycache__").mkdir()
    assert not trainer.usable()["ok"]  # Python itself made that
    (packages / "torch/lib").mkdir(parents=True)
    (packages / "torch/lib/c10.dll").write_bytes(b"repaired")
    assert trainer.usable()["ok"]


def test_trainer_without_a_message_gets_a_readable_one(tmp_path, monkeypatch):
    _environment(tmp_path, monkeypatch, "", 3)
    with pytest.raises(source.SplatError, match="code 3: it wrote no message, something outside ended it"):
        trainer.run_worker(["check"], tmp_path / "check.log", cwd=tmp_path)


def test_pages_do_not_ask_the_graphics_card_every_time(tmp_path, monkeypatch):
    _environment(tmp_path, monkeypatch, "", 0)
    asked, now = [], [100.0]
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: (asked.append(query), [[24000.0]])[1])
    monkeypatch.setattr(trainer.time, "monotonic", lambda: now[0])
    for _ in range(5):
        assert trainer.usable()["ok"]
        trainer.environment()
    assert sorted(asked) == ["driver_version", "memory.total"]
    now[0] += 60
    trainer.usable()
    assert len(asked) == 3


@pytest.mark.parametrize("cards", [[], [[4096.0]]])
def test_gsplat_needs_a_card_that_can_fit_the_smallest_training(tmp_path, monkeypatch, cards):
    _environment(tmp_path, monkeypatch, "", 0)
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: cards)
    assert trainer.usable()["reason_key"] == "splat.trainer.no_gpu"


def test_app_tests_a_broken_trainer_again_without_a_restart(tmp_path, monkeypatch):
    from samcloud.app import splat_jobs

    _environment(tmp_path, monkeypatch, _NO_PACKAGING, 1)
    with pytest.raises(source.SplatError):
        trainer.check_drawing(tmp_path / "check.log", cwd=tmp_path)
    monkeypatch.delenv("SAMCLOUD_SPLAT_CHECK", raising=False)
    now = [1000.0]
    monkeypatch.setattr(splat_jobs.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(splat_jobs, "Thread", lambda target, **options: SimpleNamespace(start=target, is_alive=lambda: False))
    monkeypatch.setattr(splat_jobs, "busy", lambda: False)
    monkeypatch.setattr(splat_jobs, "_checked", {})
    monkeypatch.setattr(splat_jobs, "_check_thread", None)

    def checks(**options):
        before = splat_jobs.checks_done()
        splat_jobs.want_check("gsplat", **options)
        splat_jobs.tick()
        return splat_jobs.checks_done() - before

    assert checks() == 1 and checks() == 0 and not trainer.usable()["ok"]  # after a start of the app, then not on every page
    now[0] += splat_jobs.CHECK_AGAIN_S + 1
    assert checks() == 1
    trainer.WORKER.write_text("print('Drawing works')\n", encoding="utf-8")  # repaired outside the folder
    assert checks() == 0 and checks(now=True) == 1 and trainer.usable()["ok"]


def test_setup_forgets_the_last_check():
    from samcloud.core.paths import PROJECT_ROOT

    setup = (PROJECT_ROOT / "setup_gsplat.bat").read_text(encoding="utf-8")
    assert setup.index("pip install") < setup.index(f'del /q "projects\\{trainer.PROJECT_ROOT and ".samcloud_splat_check.json"}"') < setup.index("import check")


# ---- start views: what the visitor sees ----


def _surface(rng, count, low, high, colour=None, size=0.05, opacity=0.9):
    """Flat splats spread over a box face; ``colour`` None paints patches of half a metre."""
    xyz = rng.uniform(low, high, (count, 3))
    patches = np.floor(xyz * 2).astype(int) @ [7, 13, 29] % 5 / 5
    rgb = np.repeat(patches[:, None], 3, 1) if colour is None else np.full((count, 3), colour)
    flat = np.argmin(np.subtract(high, low))
    log_scale = np.full((count, 3), np.log(size))
    log_scale[:, flat] = np.log(0.005)
    return {"xyz": xyz.astype(np.float32), "log_scale": log_scale, "rotation": np.tile([1.0, 0, 0, 0], (count, 1)),
            "opacity": np.full(count, opacity), "colour": ((rgb - 0.5) / 0.28209479)[:, None]}


def _flat(*, hidden_wall):
    """Room of 8 x 6 m, painted; with a plain wall 1 m in front of the place at x = 6 that the cloud does not know."""
    rng = np.random.default_rng(0)
    faces = [((0, 0, 0), (8, 6, 0)), ((0, 0, 2.5), (8, 6, 2.5)), ((0, 0, 0), (0, 6, 2.5)), ((8, 0, 0), (8, 6, 2.5)),
             ((0, 0, 0), (8, 0, 2.5)), ((0, 6, 0), (8, 6, 2.5))]
    parts = [_surface(rng, 9000, low, high) for low, high in faces]
    cloud = np.concatenate([part["xyz"] for part in parts])
    if hidden_wall:  # a plain box around the second place, open nowhere
        for low, high in (((5, 2, 0), (5, 4, 2.5)), ((7, 2, 0), (7, 4, 2.5)), ((5, 2, 0), (7, 2, 2.5)), ((5, 4, 0), (7, 4, 2.5))):
            parts.append(_surface(rng, 6000, low, high, colour=0.8))
    return cloud, {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


_PLACES = np.array([[2.0, 3.0, 1.5], [6.0, 3.0, 1.5]])


def test_a_wall_the_cloud_does_not_know_is_no_start_view():
    looks = np.tile([1.0, 0, 0], (2, 1))
    cloud, splat = _flat(hidden_wall=True)
    assert len(views.describe(_PLACES, looks, cloud, indoor=True)["start_views"]) == 2  # the cloud alone sees no wall
    found = views.describe(_PLACES, looks, cloud, indoor=True, splat=splat)["start_views"]
    assert [view["position"][0] for view in found] == [2.0]
    assert np.linalg.norm(np.subtract(found[0]["look_at"], found[0]["position"])) > views.FREE_M
    cloud, splat = _flat(hidden_wall=False)
    assert len(views.describe(_PLACES, looks, cloud, indoor=True, splat=splat)["start_views"]) == 2


def test_one_start_view_is_left_when_no_place_is_good():
    cloud, splat = _flat(hidden_wall=True)
    found = views.describe(_PLACES[1:], np.array([[1.0, 0, 0]]), cloud, indoor=True, splat=splat)["start_views"]
    assert len(found) == 1 and np.isfinite(found[0]["look_at"]).all()


def test_look_around_measures_distance_and_colour():
    rng = np.random.default_rng(1)
    for size, count in ((0.03, 60_000), (0.6, 400)):  # small splats by their shadow, large ones exactly
        around = views.Around(_surface(rng, count, (3, -6, -4), (3, 6, 4), colour=(0.9, 0.5, 0.1), size=size))
        distance, colour = around(np.zeros(3))
        assert distance[7, 0] == pytest.approx(3, rel=0.15) and np.isinf(distance[:, 36]).all()
        assert colour[7, 0] == pytest.approx([0.9, 0.5, 0.1], abs=0.08) and colour[7, 36].max() == 0


def test_a_plain_wall_and_the_street_outside_score_low():
    shape = (views._HIGH, views._AROUND)
    pattern = np.repeat(np.indices(shape).sum(0)[..., None] % 2 * 0.5, 3, 2)
    metres = np.full(shape, 4.0)
    assert views.best_look(metres, pattern, True)[1] and not views.best_look(metres, np.full((*shape, 3), 0.8), True)[1]
    assert not views.best_look(np.full(shape, 1.0), pattern, True)[1]
    outside = np.where(np.arange(shape[1]) < 36, 60.0, 4.0) * np.ones(shape)
    assert np.degrees(views.best_look(outside, pattern, True)[2]) > 180  # indoors: not out of the window
    assert views.best_look(outside, pattern, False)[3] == 30
    assert views.best_look(np.full(shape, np.inf), pattern, False)[1]  # open sky in the middle is free sight


def test_pictures_leave_out_what_the_browser_leaves_out(gsplat_trainer):
    view, camera = torch.eye(4), (640, 400, 320.0, 320.0, 320.0, 200.0)
    xyz = torch.tensor([[0.0, 0, 2], [2.7, 0, 2], [2.9, 0, 2], [0.5, 0, 0.02], [0, 0, -1.0], [0, 1.7, 2], [0, 1.8, 2]])
    assert gsplat_trainer.in_browser(torch.arange(7), xyz, view, camera).tolist() == [0, 1, 5]


def test_start_views_can_be_chosen_again_without_a_training(fake_run, monkeypatch, capsys):  # noqa: F811
    project, state = fake_run
    assert run.renew_start_views(project) == 1 and "No splat" in capsys.readouterr().err
    assert run.run_splat(project, "fine") == 0
    path, trained = project / "products/splat/splat_meta.json", len(state["trained"])
    before = json.loads(path.read_text(encoding="utf-8"))
    new = [{"position": [1.0, 2.0, 3.0], "look_at": [2.0, 2.0, 3.0], "label_de": "Standort 1", "label_en": "Viewpoint 1"}]
    seen = {}
    monkeypatch.setattr(views, "describe", lambda *args, **options: seen.update(options) or {"start_views": new, "floors": [], "ground": [[0, 0, 1.5, 0.0]], "bounds": None})
    monkeypatch.setattr("sys.argv", ["run", "--project", str(project), "--start-views"])
    assert run.main() == 0 and len(state["trained"]) == trained and len(seen["splat"]["xyz"])
    assert json.loads(path.read_text(encoding="utf-8")) == {**before, "start_views": new, "floors": [], "ground": [[0, 0, 1.5, 0.0]]}
    assert run.run_splat(project, "fine") == 0 and len(state["trained"]) == trained  # an unchanged run keeps them
    assert meta.load_splat_meta(project)["start_views"] == new


def _box(rng, low, high, contrast, faces="xXyYzZ", count=9000):
    """Painted room of the given faces (lower case: the low side)."""
    parts = []
    for face in faces:
        axis, start, end = "xyz".index(face.lower()), np.array(low, float), np.array(high, float)
        start[axis] = end[axis] = end[axis] if face.isupper() else start[axis]
        parts.append(_surface(rng, count, start, end))
        parts[-1]["colour"] *= contrast
    return parts


def _home():
    """Living room 8 x 6 m, a pale bedroom behind its wall and a colourful balcony that looks in through an open door."""
    rng = np.random.default_rng(2)
    parts = _box(rng, (0, 0, 0), (8, 6, 2.5), 0.7, "xyYzZ") + _box(rng, (0, 6.2, 0), (4, 10, 2.5), 0.45)
    house = _surface(rng, 14000, (8, 0, 0), (8, 6, 2.5))
    door = (house["xyz"][:, 1] > 2.4) & (house["xyz"][:, 1] < 3.6)
    parts += [{key: value[~door] for key, value in house.items()}] + _box(rng, (8, 0, 0), (12, 6, 2.5), 1.0, "yYzZ")
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def test_a_flat_starts_in_a_room_and_shows_the_other_rooms():
    splat = _home()
    places = np.array([[11.0, 1.5, 1.5], [3.0, 3.0, 1.5], [2.0, 8.0, 1.5]])  # balcony, living room, bedroom
    looks, around = np.tile([1.0, 0, 0], (3, 1)), views.Around(splat)
    balcony, living, bedroom = (views.best_look(*around(place), True) for place in places)
    assert balcony[1] and living[1] and bedroom[1] and balcony[0] > living[0] and bedroom[0] < views.WORTH * living[0]
    found = views.describe(places, looks, splat["xyz"], indoor=True, splat=splat)["start_views"]
    assert [view["position"][0] for view in found] == [3.0, 2.0, 11.0]
    assert [view["label_en"] for view in found] == ["Viewpoint 1", "Viewpoint 2", "Viewpoint 3"]
    outdoors = views.describe(places, looks, splat["xyz"], indoor=False, splat=splat)["start_views"]
    assert outdoors[0]["position"][0] == 11.0  # outside the best view stays the first


def _rooms(count, size=4.0):
    """Eyes in the middle of closed round rooms in a row, and what is seen from them."""
    eyes = np.array([[10.0 * i, 0, 1.6] for i in range(count)])
    return eyes, np.full((count, views._HIGH, views._AROUND), size)


def test_every_area_has_a_view_before_a_second_one_and_never_more_than_eight():
    eyes, distances = _rooms(3)
    eyes = np.r_[eyes, [[3.0, 0, 1.6]]]  # the second place of the first room scores high
    distances = np.r_[distances, distances[:1]]
    scores, good = np.array([1.0, 0.3, 0.05, 0.9]), np.array([True, True, True, True])
    assert views.choose(eyes, distances, scores, good, 2.0, indoor=True) == [0, 1, 2, 3]
    assert views.choose(eyes, distances, scores, good & (scores > 0.1), 2.0, indoor=True) == [0, 1, 3]  # below the rules: left out
    eyes, distances = _rooms(12)
    assert len(views.choose(eyes, distances, np.linspace(1, 0.2, 12), np.ones(12, bool), 2.0, indoor=True)) == views.PLACES


def test_the_first_view_has_the_most_free_sight_of_the_rooms():
    eyes, distances = _rooms(3)
    distances[1] = 6.0
    assert views.choose(eyes, distances, np.array([1.0, 0.8, 0.9]), np.ones(3, bool), 2.0, indoor=True)[0] == 1
    assert views.choose(eyes, distances, np.array([1.0, 0.5, 0.9]), np.ones(3, bool), 2.0, indoor=True)[0] == 0  # too little to see
    assert views.choose(eyes, distances, np.array([1.0, 0.8, 0.9]), np.zeros(3, bool), 2.0, indoor=True) == [0]
    distances[:] = np.inf  # nothing around anywhere: by the score
    assert views.choose(eyes, distances, np.array([0.8, 1.0, 0.9]), np.ones(3, bool), 2.0, indoor=True)[0] == 1


def test_photos_are_drawn_with_every_splat_and_free_views_without_the_veil(gsplat_trainer, monkeypatch):
    rng = np.random.default_rng(3)
    xyz = np.r_[rng.uniform(-4, 4, (3000, 3)), [[0.5, 0, 0.02]]].astype(np.float32)
    splat = {"xyz": xyz, "log_scale": np.full((3001, 3), -2.0), "rotation": np.tile([1.0, 0, 0, 0], (3001, 1)),
             "opacity": np.full(3001, 0.9), "colour": rng.normal(size=(3001, 4, 3))}
    drawn = []

    def rasterization(*values, **options):
        drawn.append((*values, options))
        return torch.zeros(1, values[8], values[7], 3), None

    monkeypatch.setattr(gsplat_trainer, "load", lambda path: splat)
    monkeypatch.setattr(gsplat_trainer, "rasterization", rasterization)
    render = gsplat_trainer.Renderer("any.ply", 320, 200)
    free = {"camera": [640, 400, 320.0, 320.0, 320.0, 200.0], "pose": np.eye(4)[:3].tolist()}
    render({**free, "path": "photo.jpg"})
    render(free)
    camera = (320, 200, 160.0, 160.0, 160.0, 100.0)
    rows = gsplat_trainer.in_view(render.splats[0], 3 * render.splats[2].amax(1), torch.eye(4), camera)
    photo, view = drawn
    assert all(torch.equal(value, whole[rows]) for value, whole in zip(photo[:5], render.splats))  # bit for bit, same order
    assert photo[7:] == view[7:] == (320, 200, {"sh_degree": 1}) and 3000 in rows
    assert len(view[0]) < len(photo[0]) and view[0][:, 2].min() > 0 and not (view[0] == torch.tensor(xyz[3000])).all(1).any()


def test_a_cut_off_browser_file_leaves_the_start_views(fake_run, capsys):  # noqa: F811
    project, _ = fake_run
    assert run.run_splat(project, "fine") == 0
    path = project / "products/splat/splat_meta.json"
    before, web = path.read_bytes(), project / "products/splat/web/fine.spz"
    whole = web.read_bytes()
    for broken in (whole[:len(whole) // 2], whole[:5], whole[:40] + bytes(40) + whole[80:], b"not a splat file"):
        web.write_bytes(broken)
        assert run.renew_start_views(project) == 1
        message = capsys.readouterr().err
        assert "The start views were not changed" in message and "fine.spz is damaged or cut off" in message
        assert path.read_bytes() == before


# ---- the floor a visitor walks on ----


def _plate(low, high, z, step=0.05, noise=0.004):
    x, y = (axis.ravel() for axis in np.meshgrid(np.arange(low[0], high[0], step), np.arange(low[1], high[1], step)))
    return np.c_[x, y, z(x, y) if callable(z) else np.full(len(x), z)] + np.random.default_rng(len(x)).normal(0, noise, (len(x), 3))


def _grid(low, high, z, step=0.8):
    return _plate(low, high, z, step, 0)


def _house():
    """Two storeys of 8 x 6 m with a flight of stairs, a bed, a table, a carpet and a balcony 30 cm lower.
    Returns stations and the true floor under them, floor points, stairs points, furniture points."""
    stairs = _plate((2, 5), (6, 6), lambda x, y: np.ceil((x - 2) / 4 * 16) * 2.8 / 16)
    floor = np.concatenate([_plate((0, 0), (8, 5), 0.0), _plate((5, 2), (7, 4), 0.02), _plate((0, 0), (8, 5), 2.8), _plate((6, 5), (8, 6), 2.8),
                            _plate((8.1, 0), (11, 5), -0.3)])
    under = ((np.abs(floor[:, 0] - 1.2) < 1.2) & (np.abs(floor[:, 1] - 1.2) < 1.2) & (floor[:, 2] < 1))  # nobody saw the floor under the bed
    furniture = np.concatenate([_plate((0, 0), (2.4, 2.4), 0.55), _plate((3, 1), (5, 2), 0.75), _plate((3, 1), (5, 2), 3.55)])
    rng = np.random.default_rng(5)
    places = [(_grid((0.4, 0.4), (7.8, 4.8), 0.0), 0.0), (_grid((0.4, 0.4), (7.8, 4.8), 2.8), 2.8), (_grid((8.6, 0.4), (10.8, 4.8), -0.3), -0.3)]
    ground = np.concatenate([at for at, _ in places])
    walked = np.arange(2.1, 6, 0.3)
    ground = np.r_[ground, np.c_[walked, np.full(len(walked), 5.5), (walked - 2) / 4 * 2.8]]
    stations = ground + np.c_[np.zeros((len(ground), 2)), rng.uniform(1.0, 2.0, len(ground))]  # held at any height
    return stations, ground[:, 2], np.r_[floor[~under], stairs], stairs, furniture


def test_beds_tables_and_carpets_do_not_lift_the_floor():
    stations, truth, floor, stairs, furniture = _house()
    found = views.walk_floor(stations, np.r_[floor, furniture], 1.0, True, floor, stairs)
    even = np.isin(truth, (0.0, 2.8, -0.3))
    assert np.abs(found[even] - truth[even]).max() < 0.02
    assert len(np.unique(found[even])) == 3  # one exact height for every even floor
    climb = found[~even]
    assert np.abs(climb - truth[~even]).max() < 0.22 and (np.diff(climb) >= 0).all()  # the stairs are followed
    small = views.walk_floor(stations * 0.4, np.r_[floor, furniture] * 0.4, 0.4, True, floor * 0.4, stairs * 0.4)
    assert small / 0.4 == pytest.approx(found, abs=0.02)
    assert [round(z, 1) for z in views.storeys(found)] == [0.0, 2.8]


def test_the_floor_is_even_without_a_classification_too():
    stations, truth, floor, _, furniture = _house()
    found = views.walk_floor(stations, np.r_[floor, furniture], 1.0, True)
    flat = np.isin(truth, (0.0, 2.8))
    assert np.abs(found[flat] - truth[flat]).max() < 0.02 and len(np.unique(found[flat])) == 2
    assert np.abs(found - truth).max() < 0.45


@pytest.mark.parametrize("known", ["classes", "cloud", "gaps"])
def test_the_floor_in_a_stairwell_is_the_one_right_below(known):
    cloud = treads()
    if known == "gaps":  # two landings nobody saw, the lowest floor below them is there
        for place in WALK[[len(WALK) // 3, 2 * len(WALK) // 3]]:
            cloud = cloud[(np.linalg.norm(cloud - place[[0, 1, 3]], axis=1) > 0.7) | (cloud[:, 2] < 0.05)]
    classes = (cloud, cloud[cloud[:, 2] > 0.05]) if known == "classes" else (None, None)
    error = np.abs(views.walk_floor(WALK[:, :3], cloud, 1.0, True, *classes) - WALK[:, 3])
    rising = np.gradient(WALK[:, 3])
    assert (WALK[:, 2] - WALK[:, 3] + error).max() < 3
    assert max(np.median(error[rising > 0.02]), np.median(error[rising < -0.02])) < 0.1 and error.max() < 0.6


def test_a_lifted_camera_is_no_second_storey():
    room = np.r_[_plate((0, 0), (8, 5), 0.0), _plate((3, 1), (5, 2), 0.75)]
    stations = _grid((0.5, 0.5), (7.5, 4.5), 0.9)
    stations[len(stations) // 2:, 2] = 3.6  # on a long pole through a high hall
    assert np.ptp(views.walk_floor(stations, room, 1.0, True)) == 0


def test_slopes_outside_are_followed():
    cloud = _plate((0, 0), (20, 8), lambda x, y: 0.15 * x)
    stations = _grid((1, 1), (19, 7), lambda x, y: 0.15 * x) + [0, 0, 1.7]
    truth = 0.15 * stations[:, 0]
    for indoor in (False,):
        assert np.abs(views.walk_floor(stations, cloud, 1.0, indoor, cloud, cloud[:0]) - truth).max() < 0.15


def _classify(project, floor_z):
    """A classified cloud with a floor at ``floor_z`` under all captures."""
    centres = run.source.read_cameras(run.source.dense_model(project)).centres
    points = _plate(centres[:, :2].min(0) - 1, centres[:, :2].max(0) + 1, floor_z)
    rows = np.zeros(len(points), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("scalar_class", "u1")])
    for axis, key in enumerate("xyz"):
        rows[key] = points[:, axis]
    rows["scalar_class"] = 4  # floor
    path = project / "products/classified/classified.ply"
    path.parent.mkdir(parents=True, exist_ok=True)
    names = "".join(f"property {'float' if key in 'xyz' else 'uchar'} {key}\n" for key in rows.dtype.names)
    path.write_bytes(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n{names}end_header\n".encode() + rows.tobytes())


def test_the_classified_floor_reaches_a_finished_splat_and_stays(fake_run):  # noqa: F811
    project, state = fake_run
    settings = project / "project.samcloud.yml"
    data = yaml.safe_load(settings.read_text(encoding="utf-8"))
    data.setdefault("settings", {}).setdefault("classification", {})["class_set"] = "indoor"
    settings.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert run.run_splat(project, "fine") == 0
    path, trained = project / "products/splat/splat_meta.json", len(state["trained"])
    before = json.loads(path.read_text(encoding="utf-8"))
    lowest = min(row[2] for row in before["ground"])
    _classify(project, lowest - 1.25)
    assert run.renew_start_views(project) == 0
    after = json.loads(path.read_text(encoding="utf-8"))
    assert {row[3] for row in after["ground"]} == {after["ground"][0][3]} and after["ground"][0][3] == pytest.approx(lowest - 1.25, abs=0.01)
    assert after["floors"][0]["z"] == after["ground"][0][3]
    assert after["start_views"][0]["position"][2] == pytest.approx(after["ground"][0][3] + after["eye_height_m"], abs=1e-3)
    assert {key for key in after if after[key] != before.get(key)} <= {"ground", "floors", "start_views"}
    assert run.run_splat(project, "fine", keep_current=True) == 0 and len(state["trained"]) == trained
    assert meta.load_splat_meta(project)["ground"] == after["ground"]
    # points of an older alignment, or of a depth model the splat must not use, say nothing
    assert run.source.read_floor(project, True) is None
    (project / "products/classified/outdated.txt").write_text("old", encoding="utf-8")
    assert run.source.read_floor(project, False) is None


def test_the_pipeline_renews_the_floor_after_the_classification(tmp_path, monkeypatch):
    from samcloud.engine import pipeline

    calls, args = [], SimpleNamespace(outdir=str(tmp_path / "products"))
    monkeypatch.setattr(pipeline, "run", lambda command, **options: calls.append((command, options)) or SimpleNamespace(returncode=0))
    pipeline._splat_floor_stage(args, SimpleNamespace(settings={}))
    assert not calls  # no splat
    (tmp_path / "products/splat").mkdir(parents=True)
    (tmp_path / "products/splat/splat_meta.json").write_text("{}", encoding="utf-8")
    for reason, count in (("source", 0), ("trainer", 1), ("", 2)):
        monkeypatch.setattr(meta, "load_splat_meta", lambda project, reason=reason: {"outdated_reason": reason})
        pipeline._splat_floor_stage(args, SimpleNamespace(settings={}))
        assert len(calls) == count
    assert calls[0][0][-1] == "--start-views" and calls[0][1]["allow_failure"]
