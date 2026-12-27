# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Dense stereo workspace safety tests."""

import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from samcloud.colmap.plane_fill import write_colmap_array
from samcloud.engine import pipeline
from samcloud.engine.eta import ProgressEstimator, RateStore


class _Pose:
    def __init__(self, translation: list[float]) -> None:
        self.rotation = SimpleNamespace(matrix=lambda: np.eye(3))
        self.translation = np.asarray(translation)


class _Image:
    def __init__(self, image_id: int, name: str, translation: list[float]) -> None:
        self.image_id = image_id
        self.name = name
        self._pose = _Pose(translation)

    def cam_from_world(self) -> _Pose:
        return self._pose


def test_filter_stereo_workspace_excludes_images_without_depth_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense = tmp_path / "dense"
    (dense / "sparse").mkdir(parents=True)
    stereo = dense / "stereo"
    stereo.mkdir()
    (stereo / "patch-match.cfg").write_text(
        "valid_a.jpg\n__auto__, 20\nvalid_b.jpg\n__auto__, 20\nsky.jpg\n__auto__, 20\n",
        encoding="utf-8",
    )
    (stereo / "fusion.cfg").write_text("valid_a.jpg\nvalid_b.jpg\nsky.jpg\n", encoding="utf-8")

    images = {
        1: _Image(1, "valid_a.jpg", [0.0, 0.0, 0.0]),
        2: _Image(2, "valid_b.jpg", [0.0, 0.0, 0.0]),
        3: _Image(3, "sky.jpg", [0.0, 0.0, -1.0]),
    }
    track = SimpleNamespace(elements=[SimpleNamespace(image_id=1), SimpleNamespace(image_id=2), SimpleNamespace(image_id=3)])
    points = {1: SimpleNamespace(xyz=np.asarray([0.0, 0.0, 1.0]), track=track)}
    reconstruction = SimpleNamespace(images=images, points3D=points)
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: reconstruction))

    excluded = pipeline._filter_stereo_workspace(dense)

    assert excluded == ["sky.jpg"]
    assert (stereo / "patch-match.cfg").read_text(encoding="utf-8") == (
        "valid_a.jpg\nvalid_b.jpg\nvalid_b.jpg\nvalid_a.jpg\n"
    )
    assert (stereo / "fusion.cfg").read_text(encoding="utf-8") == "valid_a.jpg\nvalid_b.jpg\n"


def test_filter_stereo_workspace_keeps_828_of_831_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense = tmp_path / "dense"
    (dense / "sparse").mkdir(parents=True)
    stereo = dense / "stereo"
    stereo.mkdir()
    names = [f"image_{index:04d}.jpg" for index in range(831)]
    invalid_names = set(names[-3:])
    (stereo / "patch-match.cfg").write_text(
        "".join(f"{name}\n__auto__, 20\n" for name in names), encoding="utf-8",
    )
    (stereo / "fusion.cfg").write_text("".join(f"{name}\n" for name in names), encoding="utf-8")

    images = {
        index: _Image(index, name, [0.0, 0.0, -1.0 if name in invalid_names else 0.0])
        for index, name in enumerate(names, start=1)
    }
    track = SimpleNamespace(elements=[SimpleNamespace(image_id=index) for index in images])
    reconstruction = SimpleNamespace(
        images=images,
        points3D={1: SimpleNamespace(xyz=np.asarray([0.0, 0.0, 1.0]), track=track)},
    )
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: reconstruction))

    excluded = pipeline._filter_stereo_workspace(dense)

    patch_lines = (stereo / "patch-match.cfg").read_text(encoding="utf-8").splitlines()
    retained = patch_lines[::2]
    assert excluded == sorted(invalid_names)
    assert len(retained) == 828
    assert not invalid_names.intersection(patch_lines)


def test_filter_stereo_workspace_strips_excluded_explicit_all_and_fusion_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense = tmp_path / "dense"
    (dense / "sparse").mkdir(parents=True)
    stereo = dense / "stereo"
    stereo.mkdir()
    patch_config = stereo / "patch-match.cfg"
    fusion_config = stereo / "fusion.cfg"
    config = (
        "alpha.jpg\nbeta.jpg, invalid.jpg\n"
        "beta.jpg\n__all__\n"
        "gamma.jpg\n__auto__, 2\n"
        "invalid.jpg\nalpha.jpg\n"
    )
    patch_config.write_text(config, encoding="utf-8")
    fusion_config.write_text(config, encoding="utf-8")

    images = {
        1: _Image(1, "alpha.jpg", [0.0, 0.0, 0.0]),
        2: _Image(2, "beta.jpg", [0.0, 0.0, 0.0]),
        3: _Image(3, "gamma.jpg", [0.0, 0.0, 0.0]),
        4: _Image(4, "invalid.jpg", [0.0, 0.0, -1.0]),
    }
    track = SimpleNamespace(elements=[SimpleNamespace(image_id=index) for index in images])
    reconstruction = SimpleNamespace(
        images=images,
        points3D={1: SimpleNamespace(xyz=np.asarray([0.0, 0.0, 1.0]), track=track)},
    )
    monkeypatch.setitem(sys.modules, "pycolmap", SimpleNamespace(Reconstruction=lambda _: reconstruction))

    assert pipeline._filter_stereo_workspace(dense) == ["invalid.jpg"]
    expected = (
        "alpha.jpg\nbeta.jpg\n"
        "beta.jpg\nalpha.jpg, gamma.jpg\n"
        "gamma.jpg\nalpha.jpg, beta.jpg\n"
    )
    assert patch_config.read_text(encoding="utf-8") == expected
    assert fusion_config.read_text(encoding="utf-8") == expected

    assert pipeline._filter_stereo_workspace(dense) == ["invalid.jpg"]
    assert patch_config.read_text(encoding="utf-8") == expected
    assert fusion_config.read_text(encoding="utf-8") == expected


def test_filter_stereo_workspace_skips_missing_mock_workspace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert pipeline._filter_stereo_workspace(tmp_path / "dense") == []
    assert "workspace filtering was skipped" in capsys.readouterr().out


def test_resume_dense_stereo_rejects_missing_workspace(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="workspace files are missing"):
        pipeline._resume_dense_stereo(
            SimpleNamespace(), tmp_path / "products", tmp_path / "reports",
            pipeline.RunSummary(tmp_path / "products", {}), None, {}, 10, 1, 0,
            tmp_path / "products" / "classified.ply",
        )


def test_resume_classification_rejects_missing_workspace(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Cannot resume classification") as error:
        pipeline._resume_classification(
            SimpleNamespace(), tmp_path / "products", tmp_path / "reports",
            pipeline.RunSummary(tmp_path / "products", {}), None, {}, 10, 1, 0,
            tmp_path / "products" / "classified.ply",
        )
    assert "fused.ply.vis" in str(error.value)
    assert "sparse_txt" in str(error.value)


@pytest.mark.parametrize("other", ["--stop-after-alignment", "--resume-after-control-points", "--resume-dense-stereo"])
def test_resume_classification_flag_is_mutually_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: str,
) -> None:
    monkeypatch.setattr(sys, "argv", [
        "pipeline", "--outdir", str(tmp_path / "products"), "--resume-classification", other,
    ])
    with pytest.raises(SystemExit) as exit_info:
        pipeline.main()
    assert exit_info.value.code == 2


# --- a full GPU memory for one view must not cost the run ---------------------------------------------------------------

_FAKE_COLMAP = """
import json, os, sys
from pathlib import Path

here = Path(__file__).parent
plan = json.loads((here / "plan.json").read_text())
calls = here / "calls.txt"
number = len(calls.read_text().splitlines()) if calls.exists() else 0
with calls.open("a") as handle:
    handle.write(" ".join(sys.argv[1:]) + chr(10))
step = plan[min(number, len(plan) - 1)]
stereo = Path(sys.argv[sys.argv.index("--workspace_path") + 1]) / "stereo"
views = (stereo / "patch-match.cfg").read_text().splitlines()[::2]
failed = False
for kind in ("photometric", "geometric"):
    for index, view in enumerate(views, 1):
        maps = [stereo / folder / f"{view}.{kind}.bin" for folder in ("depth_maps", "normal_maps")]
        if all(path.exists() for path in maps):
            continue
        print(f"=== Processing view {index} / {len(views)} for {view} ===", flush=True)
        if kind == "geometric" and view in step.get("oom", []):
            print("CUDA error at gpu_mat.h:186 - out of memory", flush=True)
            failed = True
            continue
        if kind == "geometric" and view in step.get("silent", []):
            continue
        for path, channels in zip(maps, (1, 3)):
            path.write_bytes(b"2&2&%d&" % channels + bytes(16 * channels))
        if kind == "geometric" and view in step.get("half", []):
            maps[0].write_bytes(b"2&2&1&" + bytes(7))
            failed = True
if step.get("message"):
    print(step["message"], flush=True)
os._exit(step.get("code", -1073740791 if failed else 0))
"""


class _StereoRun:
    """A dense workspace of ``count`` views and a COLMAP whose calls behave as listed in ``plan``."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch, plan: list[dict], count: int = 400) -> None:
        self.folder, self.dense = folder, folder / "dense"
        self.views = [f"v{index:03d}.jpg" for index in range(count)]
        self.stereo = self.dense / "stereo"
        for name in ("depth_maps", "normal_maps"):
            (self.stereo / name).mkdir(parents=True)
        (self.dense / "sparse").mkdir()
        (self.stereo / "patch-match.cfg").write_text("".join(f"{name}\n__auto__, 20\n" for name in self.views), encoding="utf-8")
        (self.stereo / "fusion.cfg").write_text("".join(f"{name}\n" for name in self.views), encoding="utf-8")
        (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        (folder / "fake.py").write_text(_FAKE_COLMAP, encoding="utf-8")
        if os.name == "nt":  # like the real COLMAP.bat
            self.colmap = folder / "COLMAP.bat"
            self.colmap.write_text(f'@echo off\n"{sys.executable}" "{folder / "fake.py"}" %*\n', encoding="utf-8")
        else:
            self.colmap = folder / "colmap"
            self.colmap.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{folder / "fake.py"}" "$@"\n', encoding="utf-8")
            self.colmap.chmod(0o755)
        ranked = {name: [other for other in self.views[:30] if other != name] for name in self.views}
        monkeypatch.setattr(pipeline, "_stereo_workspace_image_data", lambda _: (set(self.views), set(self.views), ranked))
        self.pauses: list[float] = []
        monkeypatch.setattr(pipeline.time, "sleep", self.pauses.append)

    def start(self) -> list[str]:
        return pipeline._run_dense_stereo(str(self.colmap), self.dense, {}, 0, 3, 1000, pipeline.RunSummary(self.folder / "products", {}))

    @property
    def calls(self) -> list[str]:
        return (self.folder / "calls.txt").read_text(encoding="utf-8").splitlines()

    def fused_views(self) -> list[str]:
        return (self.stereo / "fusion.cfg").read_text(encoding="utf-8").splitlines()


def test_a_full_gpu_memory_is_repeated_with_the_same_command(tmp_path: Path, monkeypatch, capsys) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{"oom": ["v003.jpg"]}, {}])
    finished = run.stereo / "depth_maps" / "v000.jpg.geometric.bin"
    assert run.start() == []
    assert len(run.calls) == 2 and run.calls[0] == run.calls[1]
    assert run.pauses == [pipeline.STEREO_RETRY_PAUSE_S]
    assert "2 depth and normal maps of 1 views are missing" in capsys.readouterr().out
    assert finished.is_file() and run.fused_views() == run.views


def test_a_view_that_never_fits_is_left_out_after_three_retries(tmp_path: Path, monkeypatch, capsys) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{"oom": ["v003.jpg", "v200.jpg"]}])  # 2 of 400: exactly 0.5 %
    assert run.start() == ["v003.jpg", "v200.jpg"]
    assert len(run.calls) == 1 + pipeline.STEREO_RETRIES
    assert run.fused_views() == [name for name in run.views if name not in ("v003.jpg", "v200.jpg")]
    assert "v003.jpg" not in (run.stereo / "patch-match.cfg").read_text(encoding="utf-8")
    assert "2 of 400 views have no depth map and are left out" in capsys.readouterr().out


def test_too_many_missing_views_still_fail(tmp_path: Path, monkeypatch) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{"oom": ["v003.jpg", "v200.jpg", "v201.jpg"]}])
    with pytest.raises(SystemExit, match="Command failed with exit code"):
        run.start()
    assert len(run.calls) == 1 + pipeline.STEREO_RETRIES and run.fused_views() == run.views


@pytest.mark.parametrize("step", [
    {"oom": ["v003.jpg"], "code": 1},  # stopped by the user after a memory error: taskkill
    {"oom": ["v003.jpg"], "code": 15},  # ... or psutil
    {"silent": ["v003.jpg"], "code": 1},
    {"silent": ["v003.jpg"], "code": -1073740791, "message": "Check failed: file.is_open()"},  # another error
    {"oom": [f"v{index:03d}.jpg" for index in range(400)]},  # finished maps exist, no new one
], ids=["killed-after-oom", "terminated-after-oom", "killed", "other-error", "no-progress"])
def test_a_stopped_run_or_another_error_fails_at_once(tmp_path: Path, monkeypatch, step: dict) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [step])
    if len(step.get("oom", [])) == 400:
        for name in run.views:
            write_colmap_array(run.stereo / "depth_maps" / f"{name}.photometric.bin", np.ones((2, 2)))
            write_colmap_array(run.stereo / "normal_maps" / f"{name}.photometric.bin", np.ones((2, 2, 3)))
    with pytest.raises(SystemExit, match="Command failed with exit code"):
        run.start()
    assert len(run.calls) == 1 and not run.pauses and run.fused_views() == run.views


def test_ctrl_c_is_not_repeated(tmp_path: Path, monkeypatch) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{}])
    calls = []

    def interrupted(command, **_kwargs):
        calls.append(command)
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run.start()
    assert len(calls) == 1


def test_a_half_written_map_is_computed_again_and_finished_maps_stay(tmp_path: Path, monkeypatch) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{"half": ["v005.jpg"], "message": "out of memory"}, {}])
    ready, cut = (run.stereo / "depth_maps" / f"{name}.geometric.bin" for name in ("v000.jpg", "v001.jpg"))
    write_colmap_array(ready, np.full((2, 2), 7.0))  # from an earlier run
    write_colmap_array(run.stereo / "normal_maps" / "v000.jpg.geometric.bin", np.ones((2, 2, 3)))
    cut.write_bytes(ready.read_bytes()[:-1])
    before = ready.read_bytes()
    assert run.start() == [] and len(run.calls) == 2
    assert ready.read_bytes() == before
    for name in ("v001.jpg", "v005.jpg"):
        assert pipeline._stereo_map_size(run.stereo / "depth_maps" / f"{name}.geometric.bin") == (2, 2)


def test_views_missing_without_an_error_are_left_out(tmp_path: Path, monkeypatch, capsys) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{"silent": ["v007.jpg"]}])
    assert run.start() == ["v007.jpg"] and len(run.calls) == 1
    assert "v007.jpg" not in run.fused_views() and len(run.fused_views()) == 399
    assert "WARNING: 1 of 400 views have no depth map" in capsys.readouterr().out


def test_progress_and_remaining_time_do_not_jump_on_a_retry(tmp_path: Path, monkeypatch) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{"oom": ["v003.jpg"]}, {}])
    clock = [0.0]

    def now() -> float:
        clock[0] += 1.0
        return clock[0]

    estimator = ProgressEstimator(plan=[("dense_stereo", 800.0), ("dense_fusion", 400.0)], rates=RateStore(path=None), clock=now)
    estimator.start_stage("dense_stereo")
    seen: list[tuple[float, float]] = []

    class Tracker:
        def __init__(self) -> None:
            self.estimator = estimator

        def feed_line(self, line: str) -> None:
            if estimator.parse_line(line):
                snapshot = estimator.snapshot()
                seen.append((snapshot["stage_percent"], snapshot["stage_eta_seconds"]))

    monkeypatch.setattr(pipeline, "_ACTIVE_PROGRESS", Tracker())
    run.start()
    assert len(seen) == 801  # both passes and the one view again
    percents = [percent for percent, _ in seen]
    assert percents == sorted(percents) and percents[-1] > 99.0
    assert seen[-1][1] <= seen[-2][1] + 1.0


def test_a_retry_in_the_first_pass_goes_on_where_it_was() -> None:
    estimator = ProgressEstimator(plan=[("dense_stereo", 200.0)], rates=RateStore(path=None))
    estimator.start_stage("dense_stereo")
    for view in [*range(1, 101), *range(1, 21)]:
        estimator.parse_line(f"Processing view {view} / 100")
    assert estimator.current.done_fraction == pytest.approx(0.595)
    estimator.repeat_stereo(second_pass=False)
    for view in [50, *range(21, 41)]:  # one photometric map, then the rest of the second pass
        estimator.parse_line(f"Processing view {view} / 100")
    assert estimator.current.done_fraction == pytest.approx(0.695)


# --- a resumed run keeps the resolution it was started with ---------------------------------------------------------------

def _workspace(tmp_path: Path, images: dict[str, tuple[int, int]], maps: dict[str, tuple[int, int]]) -> Path:
    """Undistorted images (narrow, only the long side counts) and, for some of them, the four finished maps of a run that ended early."""
    outdir = tmp_path / "project" / "products"
    stereo = outdir / "dense" / "stereo"
    for folder in (stereo / "depth_maps", stereo / "normal_maps", outdir / "dense" / "images", outdir / "dense" / "sparse"):
        folder.mkdir(parents=True)
    (outdir / "image_list.txt").write_text("".join(f"{name}\n" for name in images), encoding="utf-8")
    (stereo / "patch-match.cfg").write_text("".join(f"{name}\n__auto__, 20\n" for name in images), encoding="utf-8")
    (stereo / "fusion.cfg").write_text("".join(f"{name}\n" for name in images), encoding="utf-8")
    for name, size in images.items():
        Image.new("L", size).save(outdir / "dense" / "images" / name)
    for name, (width, height) in maps.items():
        for kind in ("photometric", "geometric"):
            for folder, channels in (("depth_maps", 1), ("normal_maps", 3)):
                header = f"{width}&{height}&{channels}&".encode()
                with open(stereo / folder / f"{name}.{kind}.bin", "wb") as handle:
                    handle.write(header)
                    handle.truncate(len(header) + 4 * width * height * channels)
    return outdir


def _resumed_size(outdir: Path, monkeypatch, free: int, flag: str = "--resume-dense-stereo") -> int:
    sizes: list[int] = []
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda _: SimpleNamespace(total=1 << 50, used=0, free=free))
    for name in ("_resume_dense_stereo", "_resume_classification"):
        monkeypatch.setattr(pipeline, name, lambda *args: sizes.append(args[6]))
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "camera", "--outdir", str(outdir), flag])
    pipeline.main()
    return sizes[0]


_GB = 1 << 30


def test_finished_maps_need_no_space_and_keep_the_size(tmp_path: Path, monkeypatch) -> None:
    images = {f"v{index:02d}.png": (1920, 8) for index in range(60)}
    outdir = _workspace(tmp_path, images, {name: (1920, 8) for name in list(images)[:59]})
    assert _resumed_size(outdir, monkeypatch, 2 * _GB) == 1920  # all 60 would need about 6 GB


def test_a_run_started_smaller_stays_smaller(tmp_path: Path, monkeypatch) -> None:
    images = {"a.png": (2000, 20), "b.png": (2000, 20), "c.png": (1500, 10), "d.png": (2000, 20)}
    outdir = _workspace(tmp_path, images, {"a.png": (1700, 17), "b.png": (1700, 17), "c.png": (1500, 10)})
    assert _resumed_size(outdir, monkeypatch, 1 << 50) == 1700


def test_photos_are_not_reduced_a_second_time(tmp_path: Path, monkeypatch) -> None:
    images = {"a.png": (2900, 20), "b.png": (2900, 20)}  # written at 2900 px from 5280 px photos
    outdir = _workspace(tmp_path, images, {"a.png": (2900, 20)})
    assert _resumed_size(outdir, monkeypatch, 1 << 50) == 2900


def test_the_recorded_size_decides_when_the_finished_maps_leave_it_open(tmp_path: Path, monkeypatch) -> None:
    outdir = _workspace(tmp_path, {"small.png": (1500, 10), "large.png": (2900, 20)}, {"small.png": (1500, 10)})
    (outdir / "dense" / "stereo" / "max_image_size.txt").write_text("2100\n", encoding="utf-8")
    assert _resumed_size(outdir, monkeypatch, 1 << 50) == 2100


def test_a_few_maps_of_another_size_do_not_decide_and_stay(tmp_path: Path, monkeypatch, capsys) -> None:
    images = {name: (1920, 8) for name in ("a.png", "b.png", "c.png", "d.png")}
    outdir = _workspace(tmp_path, images, {"a.png": (1920, 8), "b.png": (1920, 8), "c.png": (1520, 6)})
    assert _resumed_size(outdir, monkeypatch, 1 << 50) == 1920
    assert "4 of 12 depth and normal maps were computed at another size" in capsys.readouterr().out
    assert (outdir / "dense" / "stereo" / "depth_maps" / "c.png.geometric.bin").is_file()


def test_too_little_space_stops_with_a_message_in_both_languages(tmp_path: Path, monkeypatch) -> None:
    images = {name: (1920, 8) for name in ("a.png", "b.png")}
    outdir = _workspace(tmp_path, images, {"a.png": (1920, 8)})
    needed = _GB + 32 * 1920 * 8  # the four maps of one view and the reserve
    with pytest.raises(SystemExit) as stopped:
        _resumed_size(outdir, monkeypatch, needed - 1)
    assert "Zu wenig Speicherplatz" in str(stopped.value) and "Not enough disk space" in str(stopped.value)
    assert "1920 px" in str(stopped.value)
    assert _resumed_size(outdir, monkeypatch, needed) == 1920


def test_nothing_missing_never_stops_and_classification_reports_the_real_size(tmp_path: Path, monkeypatch) -> None:
    outdir = _workspace(tmp_path, {"a.png": (1920, 8)}, {"a.png": (1920, 8)})
    assert _resumed_size(outdir, monkeypatch, 0) == 1920
    assert _resumed_size(outdir, monkeypatch, 0, "--resume-classification") == 1920


def test_a_started_run_records_its_size(tmp_path: Path, monkeypatch) -> None:
    run = _StereoRun(tmp_path, monkeypatch, [{}], count=3)
    run.start()
    assert (run.stereo / pipeline.STEREO_SIZE_RECORD).read_text(encoding="utf-8").strip() == "1000"
