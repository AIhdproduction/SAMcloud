# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The trainer gsplat around its own Python: licence of the parts, own depth points, switching trainers, pictures of a splat."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from samcloud.core.paths import PROJECT_ROOT
from samcloud.engine import pipeline
from samcloud.splat import depth_points, export, licence, meta, plan, render_views, run, settings, source, trainer
from test_splat_staging import _project, fake_run  # noqa: F401 - fixture


def _depth(project, **made):
    meta.write_json(project / "products/dense/depth_prior.json", made)


def _features(project, commercial, stage="dense"):
    meta.write_json(project / f"products/{stage}/features.json", {"extractor": "a", "matcher": "b", "commercial": commercial})


def test_the_alignment_record_counts_for_the_cloud_it_made(tmp_path):
    cameras = lambda: next(part["commercial"] for part in licence.licence_status(tmp_path, "gsplat")["parts"] if part["part"] == "cameras")  # noqa: E731
    (tmp_path / "products/dense/sparse").mkdir(parents=True)
    _features(tmp_path, True, "sparse")
    assert cameras() is True  # aligned, no dense cloud yet
    (tmp_path / "products/dense/fused.ply.gz").write_bytes(b"")
    assert cameras() is False  # the cloud is older than the new alignment and has no record
    _features(tmp_path, True)
    _features(tmp_path, False, "sparse")
    assert cameras() is True


def test_a_splat_is_commercial_only_when_every_part_is(tmp_path):
    project = _project(tmp_path)

    def bad(kind):
        status = licence.licence_status(project, kind)
        assert status["commercial"] is not any(part["commercial"] is False for part in status["parts"])
        return {part["part"] for part in status["parts"] if part["commercial"] is False}

    assert bad("gsplat") == {"cameras"} and bad("perf_gs") == {"trainer", "cameras"}  # no features.json: SiftGPU
    _features(project, False)
    assert bad("gsplat") == {"cameras"}
    _features(project, "yes")  # only a real true counts
    assert bad("gsplat") == {"cameras"}
    _features(project, True)
    assert bad("gsplat") == set() and licence.licence_status(project, "gsplat")["commercial"] is True
    _depth(project, model="large")
    assert bad("gsplat") == set() and bad("perf_gs") == {"trainer", "depth"}  # gsplat makes its own depth points
    _depth(project, provider="moge2", model="large")
    assert bad("perf_gs") == {"trainer"} and not source.own_depth(project, "gsplat")
    assert licence.licence_status(None, "gsplat")["commercial"] is None and licence.licence_status(None, "perf_gs")["commercial"] is False


def test_an_old_result_counts_as_perf_gs_and_a_new_one_keeps_what_was_noted(tmp_path):
    project = _project(tmp_path)
    _features(project, True)
    assert licence.licence_of(project, {"trainer": {"name": "PERF-GS"}})["commercial"] is False
    noted = licence.licence_status(project, "gsplat")
    _features(project, False)
    assert licence.licence_of(project, {"trainer": {"name": "gsplat"}, "licence": noted}) == noted


def test_depth_of_unknown_origin_is_not_used(tmp_path):
    project = _project(tmp_path)
    assert source.depth_model(project) == "" and not source.own_depth(project, "gsplat")
    (project / "products/depth").mkdir()
    (project / "products/depth/depth_points.npz").write_bytes(b"x")
    assert source.depth_model(project) == "unknown" and source.own_depth(project, "gsplat") and not source.own_depth(project, "perf_gs")


def test_run_makes_its_own_depth_points_once_and_never_reads_the_forbidden_ones(fake_run, monkeypatch):  # noqa: F811
    project, state = fake_run
    _depth(project, model="large")
    calls = []

    def points(photos, cloud, unit, spacing, progress):
        calls.append(len(cloud))
        return np.random.default_rng(0).uniform(-1, 1, (3000, 3)).astype(np.float32)

    def forbidden(project_dir):
        raise AssertionError("the points of the project's depth step were read")

    monkeypatch.setattr(depth_points, "available", lambda: None)
    monkeypatch.setattr(depth_points, "depth_points", points)
    monkeypatch.setattr(source, "read_dense_points", forbidden)
    assert run.run_splat(project, "fine") == 0
    data, trained = meta.load_splat_meta(project), len(state["trained"])
    assert len(calls) == 1 and "depth" in data["timings_s"] and data["trainer"] == {"name": "gsplat", "version": "1.5.3"}
    assert data["licence"]["parts"][2]["name"] == "MoGe-2" and any("MoGe-2" in note for note in data["notes"])
    assert run.run_splat(project, "fine") == 0 and len(calls) == 1 and len(state["trained"]) == trained  # its files are gone, the result is not


def test_without_moge2_the_result_does_not_name_it(fake_run, monkeypatch):  # noqa: F811
    project, _ = fake_run
    _depth(project, model="large")
    monkeypatch.setattr(depth_points, "available", lambda: None)
    assert licence.licence_status(project, "gsplat")["parts"][2]["name"] == "MoGe-2"
    monkeypatch.setattr(depth_points, "available", lambda: "no weights")
    assert licence.licence_status(project, "gsplat")["parts"][2]["name"] == "COLMAP"
    assert run.run_splat(project, "compact") == 0
    data = meta.load_splat_meta(project)
    assert data["licence"]["parts"][2]["name"] == "COLMAP" and any("COLMAP alone" in note for note in data["notes"])
    monkeypatch.setattr(depth_points, "available", lambda: None)  # installed later: the finished splat stays what it is
    assert licence.licence_of(project, data)["parts"][2]["name"] == "COLMAP"


def test_changing_the_trainer_makes_a_new_result_and_does_not_mix_files(fake_run, monkeypatch, capsys):  # noqa: F811
    project, state = fake_run
    settings.write_splat_settings(project, enabled=True, trainer="perf_gs")
    assert run.run_splat(project, "fine") == 0
    data = meta.load_splat_meta(project)
    assert data["trainer"]["name"] == "PERF-GS" and not data["outdated"] and data["licence"]["commercial"] is False
    settings.write_splat_settings(project, trainer="gsplat")
    data, trained = meta.load_splat_meta(project), len(state["trained"])
    assert data["outdated"] and data["outdated_reason"] == "trainer"
    meta.note_outdated(project)
    assert not json.loads((project / "products/splat/splat_meta.json").read_text(encoding="utf-8")).get("outdated")

    # a new processing of the project does not replace it on its own
    calls = []
    monkeypatch.setattr(pipeline, "run", lambda command, **k: calls.append(command[-1]) or SimpleNamespace(returncode=0))
    pipeline._splat_stage(SimpleNamespace(outdir=str(project / "products")), SimpleNamespace(settings={}), None)
    assert calls == ["--start-views"]  # only the eye level of the new classes
    assert "another trainer" in capsys.readouterr().out

    assert run.run_splat(project, "compact") == 0 and len(state["trained"]) > trained
    data = meta.load_splat_meta(project)
    assert set(data["files"]) == {"compact"} and data["trainer"]["name"] == "gsplat" and not data["outdated"]
    settings.write_splat_settings(project, trainer="perf_gs")
    assert meta.load_splat_meta(project)["outdated_reason"] == "trainer"


def test_an_old_project_without_a_choice_keeps_its_result(fake_run, monkeypatch):  # noqa: F811
    project, _ = fake_run
    settings.write_splat_settings(project, enabled=True, trainer="perf_gs")
    assert run.run_splat(project, "compact") == 0
    path = project / "project.samcloud.yml"
    path.write_text(path.read_text(encoding="utf-8").replace("trainer: perf_gs", ""), encoding="utf-8")
    assert settings.read_splat_settings(project)["trainer"] == "gsplat" and not meta.load_splat_meta(project)["outdated"]
    assert meta.made_with_another_trainer(project)


def test_gsplat_is_called_with_what_it_understands(tmp_path, monkeypatch):
    seen = {}

    def worker(arguments, log, **options):
        seen.update(arguments=arguments, **options)
        path = tmp_path / "outputs/train/fine/output.ply"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
        return {}

    monkeypatch.setattr(trainer, "run_worker", worker)
    trainer.train(tmp_path / "scene", tmp_path / "start.npz", "fine", cwd=tmp_path, steps=100, splats=5, downsample=2, free_gb=20.0, exposure=True)
    text = " ".join(seen["arguments"])
    assert seen["trainer"] == "gsplat" and "--exposure" in text and "--iters 100" in text and "--fine-tune" not in text
    assert float(seen["arguments"][seen["arguments"].index("--vram-budget-gib") + 1]) < 20 - trainer.MIN_FREE_GPU_GB


# ---- pictures of a finished splat ----


def _splat_rows(count=50):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *(f"f_rest_{i}" for i in range(9)), "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    rng = np.random.default_rng(1)
    rows = np.zeros(count, [(name, "<f4") for name in names])
    for name in names:
        rows[name] = rng.uniform(-0.5, 0.5, count)
    for axis in range(3):
        rows[f"scale_{axis}"] -= 4
    return rows


def test_browser_file_can_be_read_again(tmp_path):
    rows, path = _splat_rows(), tmp_path / "a.spz"
    ply = tmp_path / "a.ply"
    ply.write_bytes(("ply\nformat binary_little_endian 1.0\nelement vertex 50\n" + "".join(f"property float {n}\n" for n in rows.dtype.names)
                     + "end_header\n").encode() + rows.tobytes())
    rows = export.read_splats(ply)[1]
    log_scale, opacity = export.bake_filter(rows)
    export.write_spz(ply, path)
    data = export.read_spz(path)
    order = cKDTree(data["xyz"]).query(np.stack([rows[k] for k in "xyz"], 1))[1]  # the file has an order of its own
    data = {key: value[order] for key, value in data.items()}
    assert np.abs(data["xyz"] - np.stack([rows[k] for k in "xyz"], 1)).max() < 1e-3
    assert np.abs(data["log_scale"] - log_scale).max() < 0.04 and np.abs(data["opacity"] - opacity).max() < 0.003
    turn = np.stack([rows[f"rot_{k}"] for k in range(4)], 1)
    turn = turn / np.linalg.norm(turn, axis=1, keepdims=True)
    assert np.abs((turn * data["rotation"]).sum(1)).min() > 0.999
    assert np.abs(data["colour"][:, 0] - np.stack([rows[f"f_dc_{k}"] for k in range(3)], 1)).max() < 0.02
    assert np.abs(data["colour"][:, 1:, 0] - np.stack([rows[f"f_rest_{k}"] for k in range(3)], 1)).max() < 0.05
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises((ValueError, EOFError, OSError)):
        export.read_spz(path)


CAMERA = {"name": "a", "camera": [64, 48, 40, 40, 32, 24], "pose": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 2]]}


def test_pictures_need_a_current_splat(fake_run, tmp_path, monkeypatch, caplog):  # noqa: F811
    project, _ = fake_run
    out = tmp_path / "pictures"
    assert render_views.render_views(project, [CAMERA], out) == [] and not out.exists()
    assert run.run_splat(project, "compact") == 0
    jobs = []

    def worker(arguments, log, **options):
        jobs.append(json.loads(open(arguments[1], encoding="utf-8").read()))

    monkeypatch.setattr(trainer, "run_worker", worker)
    found = render_views.render_views(project, [CAMERA, {**CAMERA, "name": "A"}, {**CAMERA, "name": "../b c"}], out)
    assert [path.name for path in found] == ["a.png", "A_2.png", "b_c.png"] and jobs[0]["splat"].endswith("compact.spz")
    assert render_views.render_views(project, [], out) == []
    for wrong in ({"camera": [64, 48, 0, 40, 32, 24]}, {"camera": [1]}, {"pose": [[1, 0, 0, float("nan")]] * 3}, {"camera": [1e6, 48, 40, 40, 32, 24]},
                  {"camera": None}, {"pose": None}, {"pose": [1, 2, 3]}, {"camera": "abc"}):
        with pytest.raises(ValueError, match="Camera 1"):
            render_views.render_views(project, [{**CAMERA, **wrong}], out)
    for wrong in ([{"name": "a"}], ["a"], [None], {"a": CAMERA}):
        with pytest.raises(ValueError):
            render_views.render_views(project, wrong, out)
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "availability", lambda kind="gsplat": {"ok": False, "reason_key": "splat.trainer.gsplat_missing", "path": "X"})
        assert render_views.render_views(project, [CAMERA], out) == [] and "splat.trainer.gsplat_missing" in caplog.text
    settings.write_splat_settings(project, trainer="perf_gs")
    assert render_views.finished_splat(project)  # another trainer chosen: the splat still fits
    with (project / "products/dense/sparse/images.bin").open("ab") as file:
        file.write(b"new")
    assert render_views.render_views(project, [CAMERA], out) == []


def test_command_without_a_splat_draws_nothing(tmp_path, monkeypatch, capsys):
    cameras = tmp_path / "cameras.json"
    cameras.write_text(json.dumps([CAMERA]), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["render_views.py", "--project", str(tmp_path), "--cameras", str(cameras), "--out", str(tmp_path / "out")])
    assert render_views.main() == 0 and "nothing was drawn" in capsys.readouterr().out and not (tmp_path / "out").exists()


@pytest.mark.parametrize("content", [None, "no json", '{"a": 1}', '[{"name": "a"}]'])
def test_command_with_unusable_cameras_says_so(tmp_path, monkeypatch, capsys, content):
    cameras = tmp_path / "cameras.json"
    if content is not None:
        cameras.write_text(content, encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["render_views.py", "--project", str(tmp_path), "--cameras", str(cameras), "--out", str(tmp_path / "out")])
    assert render_views.main() == 1 and "Nothing was drawn" in capsys.readouterr().err


def test_setup_does_not_wait_for_an_answer():
    lines = (PROJECT_ROOT / "setup.bat").read_text(encoding="utf-8").splitlines()
    [question] = [line for line in lines if "splat trainer now?" in line]
    assert question.startswith("choice ") and " /t " in question and " /d N " in question


def test_time_and_memory_of_each_trainer():
    assert plan.capacity(20.0, "gsplat") > 0 and plan.training_seconds(2e6, 4e5, 30_000) > 60
