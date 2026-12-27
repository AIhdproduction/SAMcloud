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
from torch.overrides import TorchFunctionMode

from samcloud.splat import depth_points, meta, plan, run, scene, source, trainer, views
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
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: (asked.append(query), [[1.0]])[1])
    monkeypatch.setattr(trainer.time, "monotonic", lambda: now[0])
    for _ in range(5):
        assert trainer.usable()["ok"]
        trainer.environment()
    assert sorted(asked) == ["driver_version", "memory.total"]
    now[0] += 60
    trainer.usable()
    assert len(asked) == 3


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
