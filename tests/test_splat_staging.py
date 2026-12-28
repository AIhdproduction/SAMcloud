# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The splat step without a graphics card: size, settings, meta and status, start views, browser file, trainer, run."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import time

import cv2
import numpy as np
import psutil
import pycolmap
import pytest
import yaml

from samcloud.splat import cleanup, export, meta, plan, run, scene, settings, source, trainer, views


def _facts(photos=2550, scale=1.0, **changes):
    counts = {str(factor): round(9_600_000 * scale / factor**2) for factor in plan.LADDER}
    return {"photos": photos, "width": 1232, "height": 1232, "focal": 615.0, "indoor": True, "units_per_metre": 1.0,
            "counts": counts, **changes}


# ---- size ----


def test_steps_follow_the_photos_and_splats_the_surface():
    flat, small = plan.size_for(_facts(), "fine", 20.0), plan.size_for(_facts(300, 0.2), "fine", 20.0)
    assert flat["fine"].spacing == pytest.approx(0.012) and flat["pieces"] == 1 and flat["recommended"] == "fine"
    assert flat["fine"].steps == pytest.approx(100_000, rel=0.01)
    assert small["fine"].splats == pytest.approx(0.2 * flat["fine"].splats, rel=0.01) and small["fine"].steps == 30_000
    assert flat["compact"].splats <= plan.MAX_COMPACT and flat["compact"].downsample == 2


def test_spacing_uses_the_scale_of_the_cloud():
    assert plan.size_for(_facts(units_per_metre=0.4), "fine", 20.0)["fine"].spacing == pytest.approx(0.0048)


def test_too_large_for_the_card_recommends_rooms():
    sizes = plan.size_for(_facts(scale=4), "fine", 20.0)
    assert sizes["recommended"] == "rooms" and sizes["fine"].splats <= plan.capacity(20.0)
    rooms = plan.size_for(_facts(scale=4), "rooms", 20.0)
    assert rooms["pieces"] >= 2 and sizes["fine"].splats < rooms["rooms"].splats <= plan.MAX_TOTAL
    assert 1.33 * rooms["rooms"].splats / rooms["pieces"] <= 1.01 * plan.capacity(20.0)


def test_little_graphics_memory():
    for kind, free in (("perf_gs", 8.6), ("gsplat", 6.9)):  # gsplat needs less
        sizes = plan.size_for(_facts(), "fine", free, trainer=kind)
        assert sizes["recommended"] == "compact" and sizes["fine"].splats <= plan.capacity(free, kind)
        with pytest.raises(source.SplatError) as error:
            plan.size_for(_facts(), "fine", 5.0, trainer=kind)
        assert error.value.key == "splat.error.gpu_memory"


def test_large_photos_are_trained_smaller():
    drone = _facts(width=5280, height=3956)
    assert plan.downsample_for(drone, 64) == 3 and plan.downsample_for(_facts(), 64) == 1
    assert plan.downsample_for(_facts(), 8) > 1  # little RAM


def test_far_surfaces_get_coarser_points():
    spacing = plan.local_spacing(np.array([0.5, 2.0, 40.0]), 615.0, 0.012)
    assert spacing[0] == spacing[1] == 0.012 and 0.1 < spacing[2] <= 3.3 * 40 / 615
    xyz = np.random.default_rng(0).uniform(0, 1, (20_000, 3))
    index = plan.voxel_first(xyz, np.where(xyz[:, 0] < 0.5, 0.05, 0.2))
    assert (xyz[index, 0] < 0.5).sum() > 20 * (xyz[index, 0] >= 0.5).sum()


# ---- project ----


def _project(root, *, scan=False, photos=48):
    """A room of 4 x 4 x 2.5 m with cameras on a circle; photos are plain pictures."""
    dense = root / "products" / "dense"
    (dense / "sparse").mkdir(parents=True)
    data = {"project": {"name": "test"}, "acquisition": {"capture_type": "laser_scan" if scan else "camera"}, "settings": {"classification": {"class_set": "indoor"},
            "scale": {"cloud_units": "metric"}}}
    (root / "project.samcloud.yml").write_text(yaml.safe_dump(data), encoding="utf-8")
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(model="PINHOLE", width=64, height=48, params=[40, 40, 32, 24], camera_id=1))
    rng = np.random.default_rng(3)
    for index in range(1, photos + 1):
        turn = 2 * np.pi * index / photos
        eye = np.array([1.0 * np.cos(turn), 1.0 * np.sin(turn), 1.5])
        pose = np.array(run._look(eye.tolist(), (eye * [3, 3, 1]).tolist()))
        model.add_image_with_trivial_frame(pycolmap.Image(name=f"front/a {index:03d}.jpg", camera_id=1, image_id=index),
                                           pycolmap.Rigid3d(pycolmap.Rotation3d(pose[:, :3]), pose[:, 3]))
        path = dense / "images" / "front" / f"a {index:03d}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), rng.integers(60, 200, (48, 64, 3), np.uint8))
    model.write(dense / "sparse")
    side = rng.uniform(-2, 2, (60_000, 3))
    side[:, 2] = rng.uniform(0, 2.5, 60_000)
    face = rng.integers(0, 6, 60_000)
    for n, (axis, value) in enumerate([(0, -2), (0, 2), (1, -2), (1, 2), (2, 0), (2, 2.5)]):
        side[face == n, axis] = value
    cloud = np.zeros(60_000, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for n, name in enumerate("xyz"):
        cloud[name] = side[:, n]
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 60000\n" + "".join(
        f"property {'float' if name in 'xyz' else 'uchar'} {name}\n" for name in cloud.dtype.names) + "end_header\n"
    (dense / "fused.ply").write_bytes(header.encode() + cloud.tobytes())
    return root


def test_old_projects_without_a_splat_setting_stay_off_until_enabled(tmp_path):
    project = _project(tmp_path / "photo")
    assert settings.read_splat_settings(project) == {"enabled": False, "quality": "fine", "trainer": "gsplat"}
    assert settings.write_splat_settings(project, enabled=True, quality="rooms") == {"enabled": True, "quality": "rooms", "trainer": "gsplat"}
    data = yaml.safe_load((project / "project.samcloud.yml").read_text(encoding="utf-8"))
    assert data["settings"]["splat"] == {"enabled": True, "quality": "rooms"}  # the trainer only once somebody picks one
    assert settings.chosen_trainer(data) is None
    assert settings.write_splat_settings(project, trainer="perf_gs")["trainer"] == "perf_gs"
    assert settings.write_splat_settings(project, quality="fine")["trainer"] == "perf_gs" == settings.read_splat_settings(project)["trainer"]
    with pytest.raises(ValueError):
        settings.write_splat_settings(project, trainer="other")
    with pytest.raises(ValueError):
        settings.write_splat_settings(project, quality="best")


def test_scan_projects_are_refused(tmp_path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.setattr(source, "is_scan", lambda data: True)
    monkeypatch.setattr(settings, "is_scan", lambda data: True)
    with pytest.raises(ValueError):
        settings.write_splat_settings(project, enabled=True)
    assert plan.estimate(project, "fine")["reason_key"] == "splat.error.scan"
    assert run.run_splat(project, "fine") == 1
    assert meta.load_splat_status(project)["message_key"] == "splat.error.scan"


def test_estimate_without_a_dense_cloud(tmp_path):
    (tmp_path / "project.samcloud.yml").write_text("{}", encoding="utf-8")
    assert plan.estimate(tmp_path, "fine")["reason_key"] == "splat.error.no_dense"


# ---- meta and status ----


def _meta(folder):
    (folder / "web").mkdir(parents=True, exist_ok=True)
    (folder / "web" / "fine.spz").write_bytes(b"x")
    return {"schema": 1, "quality": "fine", "files": {"fine": {"path": "web/fine.spz", "bytes": 1, "splats": 1, "sh_degree": 1}},
            "default_file": "fine", "start_views": [{"position": [0, 0, 1.6], "look_at": [1, 0, 1.6]}],
            "bounds": {"min": [0, 0, 0], "max": [1, 1, 1]}}


def test_meta_is_only_accepted_when_complete_and_inside_the_folder(tmp_path):
    folder = meta.splat_directory(tmp_path)
    good = _meta(folder)
    meta.write_json(folder / "splat_meta.json", good)
    assert meta.load_splat_meta(tmp_path)["quality"] == "fine"
    (tmp_path / "secret.spz").write_bytes(b"x")
    for change in ({"files": {"fine": {"path": "../../secret.spz"}}}, {"files": {"fine": {"path": str(tmp_path / "secret.spz")}}},
                   {"files": {"fine": {"path": "web/none.spz"}}}, {"start_views": []}, {"schema": 2}, {"default_file": "rooms"},
                   {"bounds": {"min": [0, 0], "max": [1, 1, 1]}}, {"files": {}}):
        assert not meta.valid_meta({**good, **change}, folder), change
    (folder / "splat_meta.json").write_text("{", encoding="utf-8")
    assert meta.load_splat_meta(tmp_path) is None


def test_status_of_a_dead_or_reused_process_is_failed(tmp_path):
    assert meta.load_splat_status(tmp_path) is None
    meta.write_status(tmp_path, "running", "train", 0.5, started_at=meta.now())
    path = meta.splat_directory(tmp_path) / "splat_status.json"
    status = meta.load_splat_status(tmp_path)
    assert status["state"] == "running" and status["pid"] == os.getpid()
    meta.write_json(path, {**status, "pid_started_at": status["pid_started_at"] - 100})
    assert meta.load_splat_status(tmp_path)["message_key"] == "splat.error.interrupted"
    assert meta.cancel_run(tmp_path) is False  # the pid belongs to somebody else


def test_cancel_stops_the_run_and_its_children(tmp_path):
    code = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
    process = subprocess.Popen([sys.executable, "-c", code])
    try:
        # the venv python.exe is a launcher: the process that works is its child
        own, end = psutil.Process(process.pid), time.time() + 20
        while len(own.children(recursive=True)) < (3 if sys.prefix != sys.base_prefix else 1) and time.time() < end:
            time.sleep(0.1)
        family = [own, *own.children(recursive=True)]
        assert len(family) > 1
        meta.write_json(meta.splat_directory(tmp_path) / "splat_status.json", {
            "state": "running", "step": "train", "progress": 0.4, "pid": own.pid, "pid_started_at": own.create_time()})
        assert meta.cancel_run(tmp_path) is True
        assert not psutil.wait_procs(family, timeout=10)[1]
        assert meta.load_splat_status(tmp_path)["state"] == "cancelled"
    finally:
        if process.poll() is None:
            process.kill()


# ---- start views ----


def test_start_view_has_free_space_and_looks_along_the_room():
    rng = np.random.default_rng(0)
    cloud = rng.uniform([0, 0, 0], [8, 3, 2.5], (200_000, 3))
    wall = rng.integers(0, 6, len(cloud))
    for n, (axis, value) in enumerate([(0, 0), (0, 8), (1, 0), (1, 3), (2, 0), (2, 2.5)]):
        cloud[wall == n, axis] = value
    centres = np.array([[0.2, 0.2, 1.4], [1.5, 1.5, 1.4], [4, 1.5, 1.4], [7.8, 1.5, 1.4]])
    about = views.describe(centres, np.tile([1.0, 0, 0], (4, 1)), cloud, indoor=True)
    first = about["start_views"][0]
    look = np.array(first["look_at"]) - first["position"]
    assert first["position"][:2] in ([1.5, 1.5], [4, 1.5]) and first["position"][2] == pytest.approx(1.6, abs=0.05)
    assert abs(look[0]) > 5 * abs(look[1]) and look[2] == 0
    assert [floor["z"] for floor in about["floors"]] == [pytest.approx(0, abs=0.05)]
    scaled = views.describe(centres * 0.4, np.tile([1.0, 0, 0], (4, 1)), cloud * 0.4, unit=0.4, indoor=False)
    assert scaled["eye_height_m"] == pytest.approx(0.64) and scaled["floors"] == []
    assert scaled["start_views"][0]["position"][2] == pytest.approx(0.64, abs=0.03)


def test_storeys_leave_the_stairs_out():
    floors = np.concatenate([np.zeros(50), np.linspace(0.2, 2.6, 12), np.full(40, 2.8)])
    assert views.storeys(floors) == [pytest.approx(0, abs=0.1), pytest.approx(2.8, abs=0.1)]


# ---- browser file ----


def test_browser_file_keeps_place_colour_and_size(tmp_path):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *(f"f_rest_{n}" for n in range(9)), "opacity", "scale_0", "scale_1",
             "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "filter_3D"]
    data = np.zeros(3, [(name, "<f4") for name in names])
    data["x"], data["y"], data["f_dc_1"], data["f_rest_3"] = [1.5, -2.25, 9000], [0, 0.5, 0], [0.5, -1, 0], [0.25, -0.5, 0]
    data["opacity"], data["rot_0"] = 2.0, [-1, 1, 1]
    for n in range(3):
        data[f"scale_{n}"] = np.log(0.01)
    data["filter_3D"] = [0, 0.02, 0]
    (tmp_path / "in.ply").write_bytes(("ply\nformat binary_little_endian 1.0\nelement vertex 3\n" + "".join(
        f"property float {name}\n" for name in names) + "end_header\n").encode() + data.tobytes())
    info = export.write_spz(tmp_path / "in.ply", tmp_path / "web" / "out.spz")
    raw = gzip.decompress((tmp_path / "web" / "out.spz").read_bytes())
    magic, version, count, degree, bits = struct.unpack("<IIIBB", raw[:14])
    assert (magic, version, count, degree) == (0x5053474E, 2, 2, 1) and info["splats"] == 2  # the far one cannot be stored
    assert len(raw) == 16 + 2 * 28
    whole = np.frombuffer(raw, np.uint8, 18, 16).reshape(2, 3, 3).astype(int)
    fixed = whole[..., 0] | whole[..., 1] << 8 | whole[..., 2] << 16
    x = np.where(fixed >= 1 << 23, fixed - (1 << 24), fixed) / (1 << bits)
    first = int(np.argmax(x[:, 0]))
    assert x[first].tolist() == [1.5, 0, 0] and x[1 - first].tolist() == [-2.25, 0.5, 0]
    alpha = np.frombuffer(raw, np.uint8, 2, 34)
    size = np.exp(np.frombuffer(raw, np.uint8, 6, 42).reshape(2, 3) / 16 - 10)
    assert alpha[first] == round(255 / (1 + np.exp(-2))) and alpha[1 - first] < alpha[first] / 5
    assert size[first] == pytest.approx(0.01, rel=0.04) and size[1 - first] == pytest.approx(np.hypot(0.01, 0.02), rel=0.04)
    sh = (np.frombuffer(raw, np.uint8, 18, 54).reshape(2, 3, 3).astype(float) - 128) / 128  # splat, coefficient, channel
    assert sh[first, 0, 1] == 0.25 and sh[1 - first, 0, 1] == -0.5 and np.count_nonzero(sh) == 2


# ---- trainer ----


def test_missing_trainer_is_reported_and_does_not_crash(tmp_path, monkeypatch):
    project = _project(tmp_path / "project")
    for kind, variable, key in (("perf_gs", trainer.ENVIRONMENT, "missing"), ("gsplat", trainer.GSPLAT_ENVIRONMENT, "gsplat_missing")):
        monkeypatch.setenv(variable, str(tmp_path / "nothing"))
        assert trainer.availability(kind) == {"ok": False, "reason_key": f"splat.trainer.{key}", "path": str(tmp_path / "nothing")}
        settings.write_splat_settings(project, trainer=kind)
        assert run.run_splat(project, "fine") == 1
        status = meta.load_splat_status(project)
        assert status["state"] == "failed" and status["message_key"] == f"splat.trainer.{key}"
        assert meta.load_splat_meta(project) is None
    assert trainer.availability()["reason_key"] == "splat.trainer.gsplat_missing"  # the default


def test_gsplat_needs_its_python_the_known_version_and_a_graphics_card(tmp_path, monkeypatch):
    monkeypatch.setenv(trainer.GSPLAT_ENVIRONMENT, str(tmp_path))
    cards = [[[24000.0]], []]
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: cards[0])
    package = tmp_path / ".venv/Lib/site-packages/gsplat-1.5.3+pt24cu124.dist-info"
    package.mkdir(parents=True)
    assert trainer.availability()["reason_key"] == "splat.trainer.gsplat_missing"  # no Python
    python = trainer._python(tmp_path)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("x", encoding="utf-8")
    assert trainer.availability()["ok"]
    cards.reverse()
    trainer._card_answers.clear()  # kept for some seconds
    assert trainer.availability()["reason_key"] == "splat.trainer.no_gpu"
    package.rename(package.with_name("gsplat-2.0.0.dist-info"))
    assert trainer.availability()["reason_key"] == "splat.trainer.gsplat_version"


def _fake_trainer(root, monkeypatch):
    monkeypatch.setenv(trainer.ENVIRONMENT, str(root))
    python = trainer._python(root)
    for path in (python, root / "src" / "trainer" / "x.py", root / "LICENSE", root / "NOTICE.md"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    hashes = {}
    for name in trainer._HASHES:
        text = "".join(f"{anchor}\n" for file, anchor, _ in trainer._PATCH if file == name)
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(text.replace("\n", "\r\n").encode())
        hashes[name] = trainer.hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(trainer, "_HASHES", hashes)
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: [[24000.0]])


def test_patch_goes_into_a_copy_and_only_fits_the_known_version(tmp_path, monkeypatch):
    root = tmp_path / "perf-gs"
    _fake_trainer(root, monkeypatch)
    before = {name: (root / name).read_bytes() for name in trainer._HASHES}
    assert trainer.availability("perf_gs")["ok"]
    copy = trainer.patched_copy(root)
    assert copy != root and copy == trainer.patched_copy(root)
    assert "samcloud_hooks" in (copy / trainer._APP).read_text(encoding="utf-8")
    assert {name: (root / name).read_bytes() for name in trainer._HASHES} == before
    (root / trainer._APP).write_text("another version", encoding="utf-8")
    assert trainer.availability("perf_gs")["reason_key"] == "splat.trainer.wrong_version"


# ---- run ----


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """The real run with a trainer, SAM and a graphics card that only pretend; ``state["stop"]`` names a training to break."""
    project = _project(tmp_path / "project")
    state = {"stop": None, "error": KeyboardInterrupt, "trained": []}
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]

    def train(folder, start, name, *, cwd, splats, on_progress, **options):
        state["trained"].append(name)
        if state["stop"] == name:
            raise state["error"]
        if str(start).endswith(".npz"):
            with np.load(start) as stored:
                xyz = stored["xyz"]
        else:
            data = export.read_splats(start)[1]
            xyz = np.column_stack([data[k] for k in "xyz"])
        data = np.zeros(len(xyz), [(key, "<f4") for key in names])
        for n, key in enumerate("xyz"):
            data[key] = xyz[:, n]
        data["rot_0"], data["opacity"] = 1, 3
        data["scale_0"] = data["scale_1"] = data["scale_2"] = -4  # 2 cm
        output = cwd / "outputs" / "train" / name / "output.ply"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n" + "".join(
            f"property float {key}\n" for key in names) + "end_header\n").encode() + data.tobytes())
        on_progress(1.0)
        return output, {"seconds": 1.0}

    def labels(photos, indoor, progress):
        for i in range(len(photos.items)):
            label = np.zeros((48, 64), np.uint8)
            label[10:30, 10:20] = scene.PERSON if i == 5 else 0
            scene.write_image(photos.label(i), label)

    def worker(arguments, log, *, cwd, on_line=None, **options):
        if arguments == ["check"]:
            state.setdefault("checks", []).append(log)
            return
        job = json.loads(open(arguments[1], encoding="utf-8").read())
        part = {"psnr": 25.0, "ssim": 0.8}
        result = {str(photo["index"]): [1.0, 1.1, 0.9] if arguments[0] == "gains" else
                  {"all": part, "no_persons": part, "even": {"no_persons": part}} if "path" in photo else {} for photo in job["photos"]}
        open(job["out"], "w", encoding="utf-8").write(json.dumps(result))

    monkeypatch.setattr(trainer, "availability", lambda kind="gsplat": {"ok": True, "reason_key": "", "path": "x"})
    monkeypatch.setattr(trainer, "train", train)
    monkeypatch.setattr(trainer, "run_worker", worker)
    monkeypatch.setattr(scene, "label_photos", labels)
    monkeypatch.setattr(plan, "free_memory_gb", lambda: 20.0)
    monkeypatch.setattr(plan, "SPACING_M", 0.05)
    return project, state


def _keep_work(project, keep=True):
    path = project / "project.samcloud.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["settings"]["storage"] = {"keep_processing_cache": keep}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def _files(folder):
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("quality", ["compact", "fine", "rooms"])
def test_run_writes_the_contract_files(fake_run, quality):
    project, state = fake_run
    _keep_work(project)
    assert run.run_splat(project, quality) == 0
    data = meta.load_splat_meta(project)
    assert data["default_file"] == quality and set(data["files"]) == {quality, "compact"} and data["environment"] == "indoor"
    assert data["metrics"]["photos_held_out"] == 6 and data["metrics"]["psnr"] == 25.0
    assert data["total_s"] == pytest.approx(sum(data["timings_s"].values()), abs=0.2)
    assert meta.load_splat_status(project)["state"] == "done"
    assert any("1 photos" in note for note in data["notes"])
    scene_names = (project / "products/splat/work/scene/sparse/0/images.txt").read_text().splitlines()
    assert len(scene_names) == 2 * 42 and " " not in scene_names[0].split(maxsplit=9)[9]
    trained = len(state["trained"])
    assert run.run_splat(project, quality) == 0 and len(state["trained"]) == trained  # nothing is made twice


def test_stopped_run_goes_on_where_it_was(fake_run):
    project, state = fake_run
    state["stop"] = "fine"
    assert run.run_splat(project, "fine") == 130
    assert meta.load_splat_status(project)["state"] == "cancelled" and meta.load_splat_meta(project) is None
    state["error"] = source.SplatError("splat.error.memory", "full")
    assert run.run_splat(project, "fine") == 1
    assert meta.load_splat_status(project)["message_key"] == "splat.error.memory"
    state["stop"] = None
    assert run.run_splat(project, "fine") == 0
    assert state["trained"] == ["reference", "compact", "fine", "fine", "fine"]


def test_changing_the_quality_back_repeats_nothing(fake_run):
    project, state = fake_run
    assert run.run_splat(project, "fine") == 0 and run.run_splat(project, "rooms") == 0
    data, trained = meta.load_splat_meta(project), len(state["trained"])
    assert set(data["files"]) == {"compact", "fine", "rooms"} and data["default_file"] == "rooms"
    assert run.run_splat(project, "fine") == 0 and len(state["trained"]) == trained
    data = meta.load_splat_meta(project)
    assert data["default_file"] == "fine" and "train" in data["timings_s"] and "train_1" not in data["timings_s"]


def test_failed_second_quality_does_not_hide_the_first_result(fake_run, monkeypatch):
    project, state = fake_run
    assert run.run_splat(project, "fine") == 0
    before = meta.load_splat_meta(project)
    monkeypatch.setattr(plan, "free_memory_gb", lambda: 2.0)  # another program took the graphics card
    assert run.run_splat(project, "rooms") == 1
    status = meta.load_splat_status(project)
    assert status["state"] == "done" and status["error"] == "" and meta.load_splat_meta(project) == before
    assert status["last_attempt"]["state"] == "failed" and status["last_attempt"]["message_key"] == "splat.error.gpu_memory"
    monkeypatch.setattr(plan, "free_memory_gb", lambda: 20.0)
    state["stop"] = "area_2"
    assert run.run_splat(project, "rooms") == 130
    status = meta.load_splat_status(project)
    assert status["state"] == "done" and status["last_attempt"]["state"] == "cancelled" and status["last_attempt"]["step"] == "train_2"
    path = meta.splat_directory(project) / "splat_status.json"
    meta.write_json(path, {"state": "running", "step": "train_1", "pid": os.getpid(), "pid_started_at": 1.0})  # the computer was restarted
    status = meta.load_splat_status(project)
    assert status["state"] == "done" and status["last_attempt"]["message_key"] == "splat.error.interrupted"
    state["stop"] = None
    assert run.run_splat(project, "rooms") == 0 and "last_attempt" not in meta.load_splat_status(project)


@pytest.mark.parametrize("quality", ["compact", "fine", "rooms"])
def test_finished_run_removes_its_intermediate_files_only(fake_run, quality):
    project, _ = fake_run
    folder = meta.splat_directory(project)
    foreign = [folder / name for name in ("work/notes.txt", "work/free_a/1.jpg", "work/scene/my.txt", "work/even/plan.jpg",
                                          "attempt_rooms/web/rooms.spz", "attempt_rooms/work/merged.ply", "outputs/train/fine/output.ply")]
    for path in foreign:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mine")
    photos = {path: path.read_bytes() for path in (project / "products/dense/images").rglob("*.jpg")}
    assert run.run_splat(project, quality) == 0
    assert all(path.read_bytes() == b"mine" for path in foreign)
    assert all(path.read_bytes() == content for path, content in photos.items())  # hard links in work point at them
    left = {name for name in _files(folder / "work") if not name.startswith(("labels/", "logs/")) and name != "run.lock"}
    small = {"steps.json", "survey.json", f"plan_{quality}.json", "gains.json", "gains_result.json", "score.json", "score_result.json"}
    assert left == small | {"notes.txt", "free_a/1.jpg", "scene/my.txt", "even/plan.jpg"}
    assert set(meta.load_splat_meta(project)["files"]) == {"compact", quality} and cleanup.intermediate_files(project) == []


def test_removed_files_are_not_needed_afterwards(fake_run, monkeypatch):
    project, state = fake_run
    work = meta.splat_directory(project) / "work"
    assert run.run_splat(project, "fine") == 0
    first = meta.load_splat_meta(project)
    trained = len(state["trained"])
    with monkeypatch.context() as patch:  # the app's estimate and the same quality again: no cloud, no graphics card
        patch.setattr(source, "read_dense_points", lambda path: pytest.fail("the cloud was read"))
        assert plan.estimate(project, "rooms")["splats"] > 0
        patch.setattr(plan, "free_memory_gb", lambda: 0.0)
        assert run.run_splat(project, "fine") == 0 and len(state["trained"]) == trained
    assert meta.load_splat_meta(project) == first
    state["stop"] = "area_2"  # another quality, stopped: everything stays, and it goes on where it was
    assert run.run_splat(project, "rooms") == 130
    assert (work / "outputs/train/area_1/output.ply").is_file() and (work / "even").is_dir()
    state.update(stop=None, trained=[])
    assert run.run_splat(project, "rooms") == 0
    assert "area_1" not in state["trained"] and "reference" not in state["trained"] and cleanup.intermediate_files(project) == []
    state["trained"] = []
    assert run.run_splat(project, "fine") == 0 and state["trained"] == []
    data = meta.load_splat_meta(project)
    assert data["default_file"] == "fine" and set(data["files"]) == {"compact", "fine", "rooms"}
    (meta.splat_directory(project) / "web" / "fine.spz").unlink()  # the browser file is lost: made again
    assert run.run_splat(project, "fine") == 0 and "fine" in state["trained"]
    state["trained"] = []
    assert run.run_splat(project, "rooms") == 0 and state["trained"] == []
    assert set(meta.load_splat_meta(project)["files"]) == {"compact", "fine", "rooms"}


def test_half_removed_files_do_not_count_as_finished_steps(fake_run, monkeypatch):
    project, state = fake_run
    real, count = cleanup.remove_generated, []

    def locked(path, products):
        count.append(path)
        if len(count) > 5:
            raise PermissionError("in use")
        return real(path, products)

    monkeypatch.setattr(cleanup, "remove_generated", locked)
    assert run.run_splat(project, "fine") == 0 and meta.load_splat_status(project)["state"] == "done"
    assert set(meta.read_json(meta.splat_directory(project) / "work" / "steps.json")) == {"masks", "done_fine"}
    monkeypatch.setattr(cleanup, "remove_generated", real)
    assert run.run_splat(project, "rooms") == 0 and "reference" in state["trained"][3:]


def _junction(link, target):
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def test_cleaning_never_follows_links_and_respects_the_setting(tmp_path):
    project, outside = tmp_path / "project", tmp_path / "outside"
    work = project / "products/splat/work"
    names = ["outputs/train/fine/output.ply", "images/00001.jpg", "00001.jpg", "merged.ply"]
    for name in names:
        (outside / name).parent.mkdir(parents=True, exist_ok=True)
        (outside / name).write_bytes(b"other")
    work.mkdir(parents=True)
    (project / "project.samcloud.yml").write_text("{}", encoding="utf-8")
    _junction(work / "outputs", outside / "outputs")
    _junction(work / "even", outside)
    (work / "scene").mkdir()
    _junction(work / "scene" / "images", outside / "images")
    (work / "merged.ply").write_bytes(b"own")
    assert cleanup.clean_work(project, {"settings": {"storage": {"keep_processing_cache": True}}}) == 0
    assert (work / "merged.ply").is_file()
    assert cleanup.clean_work(project, {}) == 3 and not (work / "merged.ply").exists()
    assert all((outside / name).read_bytes() == b"other" for name in names)
    assert (work / "outputs").exists() and (work / "even").exists() and (work / "scene" / "images").exists()
    linked = tmp_path / "linked"  # the whole work folder is a link
    (linked / "products/splat").mkdir(parents=True)
    (linked / "project.samcloud.yml").write_text("{}", encoding="utf-8")
    _junction(linked / "products/splat/work", outside)
    assert cleanup.clean_work(linked, {}) == 0 and (outside / "merged.ply").is_file()


def test_person_masks_leave_out_the_person_only(fake_run):
    project, _ = fake_run
    _keep_work(project)
    assert run.run_splat(project, "compact") == 0
    masks = project / "products/splat/work/masks"
    assert (cv2.imread(str(masks / "00004.png"), 0) == 255).all()
    mask = cv2.imread(str(masks / "00005.png"), 0)
    assert mask[20, 15] == 0 and mask[20, 40] == 255


# ---- pipeline ----


def test_pipeline_step_exists_only_when_switched_on_and_never_fails_the_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from samcloud.engine import pipeline
    from samcloud.engine.eta import ProgressEstimator, RateStore

    project = _project(tmp_path)
    args = SimpleNamespace(outdir=str(project / "products"))
    summary = SimpleNamespace(settings={}, record_stage=lambda *a: None)
    calls = []
    monkeypatch.setattr(pipeline, "run", lambda command, **options: calls.append(command) or SimpleNamespace(returncode=1))
    pipeline._splat_stage(args, summary, None)
    assert calls == [] and summary.settings == {}
    settings.write_splat_settings(project, enabled=True)
    tracker = pipeline.ProgressTracker(tmp_path / "progress.json", ProgressEstimator([("splat", 48), ("classification", 48)], RateStore(None)))
    pipeline._splat_stage(args, summary, tracker)
    assert calls[0][1:3] == ["-m", "samcloud.splat.run"] and summary.settings["splat"] == "failed"
    tracker.begin("classification")
    stages = json.loads((tmp_path / "progress.json").read_text())["stages"]
    assert [stage["status"] for stage in stages] == ["failed", "running"]
    estimator = ProgressEstimator([("splat", 48)], RateStore(None))
    estimator.start_stage("splat")
    assert estimator.parse_line("[splat] train_1 250/1000\n") and estimator.snapshot()["stage_percent"] == 25.0


def test_worker_stops_and_says_which_memory_ran_short(tmp_path, monkeypatch):
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(trainer, "trainer_directory", lambda kind: tmp_path)
    monkeypatch.setattr(trainer, "patched_copy", lambda root: tmp_path)
    monkeypatch.setattr(trainer, "_python", lambda root: sys.executable)
    monkeypatch.setattr(trainer, "WORKER", sleeper)
    monkeypatch.setattr(trainer, "MIN_FREE_RAM_GB", 0.0)
    monkeypatch.setattr(trainer, "nvidia_smi", lambda query: [[23000.0, 24000.0]])  # another program fills the card
    with pytest.raises(source.SplatError, match="1.0 GB graphics memory were free") as error:
        trainer.run_worker([], tmp_path / "worker.log", cwd=tmp_path)
    assert error.value.key == "splat.error.gpu_memory"


def test_app_modules_open_without_psutil():
    code = "import sys; sys.modules['psutil'] = None; from samcloud.splat import meta, plan, settings, trainer"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=os.path.dirname(os.path.dirname(__file__)))


# ---- another dense cloud, two runs at once ----


def _realign(project):
    """Another alignment: the same photos with other poses."""
    path = project / "products" / "dense" / "sparse"
    model = pycolmap.Reconstruction(str(path))
    for frame in model.frames.values():
        pose = frame.rig_from_world
        frame.rig_from_world = pycolmap.Rigid3d(pose.rotation, pose.translation + [0.05, 0, 0])
    model.write(path)


def test_labels_belong_to_the_photo_and_not_to_its_number(tmp_path, monkeypatch):
    from types import ModuleType

    project, sizes = _project(tmp_path / "project", photos=4), []

    class Labeler:
        def __init__(self, names, prompts):
            pass

        def label_image_scores(self, image):
            sizes.append(image.shape[:2])
            return np.full(image.shape[:2], int(image[0, 0, 0]) % 4), None

    fake = ModuleType("samcloud.engine.sam_labeler")
    fake.SemanticLabeler = Labeler
    monkeypatch.setitem(sys.modules, "samcloud.engine.sam_labeler", fake)
    cameras, folder = source.read_cameras(project / "products/dense/sparse"), project / "products/dense/images"
    work = tmp_path / "work"

    def label(indoor=True):
        photos = scene.Photos(cameras, folder, work, indoor)
        scene.label_photos(photos, indoor, lambda p: None)
        for i in range(4):
            image = scene.read_image(photos.original(i))
            found = scene.read_image(photos.label(i), 0)
            assert found.shape == image.shape[:2] and (found == int(image[0, 0, 2]) % 4).all()
        return photos.identity

    first = label()
    assert label() == first and len(sizes) == 4
    names = [folder / photo.name for photo in cameras.photos]
    contents = [path.read_bytes() for path in names]
    for path, content in zip(names, contents[1:] + contents[:1]):  # the same photos under other numbers
        path.write_bytes(content)
    assert label() != first and len(sizes) == 4
    cv2.imwrite(str(names[0]), np.full((96, 128, 3), 77, np.uint8))  # another photo, another size
    label()
    assert len(sizes) == 5 and sizes[-1] == (96, 128)
    label(indoor=False)  # outdoors the sky is labelled, too
    assert len(sizes) == 9


def test_persons_of_a_new_photo_set_are_masked_and_the_trainer_sees_the_new_photos(fake_run):
    project, state = fake_run
    state["stop"] = "compact"  # stopped: nothing of the first run is cleaned up
    assert run.run_splat(project, "compact") == 130
    work, folder = meta.splat_directory(project) / "work", project / "products/dense/images/front"
    old = (work / "scene/images/00001.jpg").read_bytes()
    for path in folder.glob("*.jpg"):
        cv2.imwrite(str(path), cv2.imread(str(path))[::-1])
    _realign(project)
    state["stop"] = None
    _keep_work(project)
    assert run.run_splat(project, "compact") == 0
    assert (work / "scene/images/00001.jpg").read_bytes() != old
    for i in (1, 7):
        assert os.path.samefile(work / f"scene/images/{i:05d}.jpg", work / f"even/{i:05d}.jpg")
        assert os.path.samefile(work / f"scene_plain/images/{i:05d}.jpg", folder / f"a {i + 1:03d}.jpg")
    assert cv2.imread(str(work / "scene/masks/00005.png"), 0)[20, 15] == 0


def _originals(project, monkeypatch):
    """The photos the dense ones were made from, on their own disk, and a COLMAP that only copies them."""
    folder = project.parent / "photos"
    shutil.copytree(project / "products/dense/images", folder)
    path = project / "project.samcloud.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["acquisition"]["sources"] = {"image_directory": str(folder)}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    def undistort(project_dir, data, cameras, work):
        assert not list((work / "undistorted").rglob("*.*")), "nothing of an earlier run is left"
        shutil.copytree(folder, work / "undistorted/images", dirs_exist_ok=True)

    monkeypatch.setattr(run, "_undistort", undistort)
    return folder


def _blacken(photo, size=None):
    """Replace a photo by a black one that is older than everything else; ``size`` pads the file to that length."""
    cv2.imwrite(str(photo), np.zeros((48, 64, 3), np.uint8))
    if size:
        photo.write_bytes(photo.read_bytes().ljust(size, b"\0"))
        assert photo.stat().st_size == size
    os.utime(photo, (1e9, 1e9))


def _trained_picture(project):
    return cv2.imread(str(meta.splat_directory(project) / "work/scene_plain/images/00007.jpg"))


@pytest.mark.parametrize("originals", [False, True])
def test_a_replaced_photo_is_trained_again_after_a_finished_run(fake_run, monkeypatch, originals):
    """Somebody makes a person unrecognisable in one photo; the dense cloud stays the same."""
    project, state = fake_run
    folder = _originals(project, monkeypatch) if originals else project / "products/dense/images"
    assert run.run_splat(project, "fine") == 0 and run.run_splat(project, "rooms") == 0
    photo, trained = folder / "front/a 008.jpg", len(state["trained"])
    before = photo.read_bytes()
    os.utime(photo)
    assert run.run_splat(project, "rooms") == 0 and len(state["trained"]) == trained  # only the time changed
    _blacken(photo)
    _keep_work(project)
    state["stop"], state["error"] = "compact", source.SplatError("splat.error.memory", "full")
    assert run.run_splat(project, "rooms") == 1
    status = meta.load_splat_status(project)  # the old result still shows the person: not offered as current
    assert status["state"] == "failed" and status["outdated"] is True
    state["stop"], state["trained"] = None, []
    assert run.run_splat(project, "rooms") == 0 and "area_1" in state["trained"]
    data = meta.load_splat_meta(project)
    assert data["outdated"] is False and set(data["files"]) == {"compact", "rooms"}  # not the old fine one
    assert _trained_picture(project).max() == 0  # and not the old picture, although the copy is older than the dense ones
    state["trained"] = []
    assert run.run_splat(project, "fine") == 0 and "fine" in state["trained"]
    photo.write_bytes(before)
    state["trained"] = []
    assert run.run_splat(project, "fine") == 0 and "fine" in state["trained"]
    assert _trained_picture(project).max() > 0


def test_a_replaced_photo_of_the_same_size_and_time_is_noticed(fake_run, monkeypatch):
    project, state = fake_run
    photo = _originals(project, monkeypatch) / "front/a 008.jpg"
    os.utime(photo, (1e9, 1e9))
    _keep_work(project)
    assert run.run_splat(project, "fine") == 0 and _trained_picture(project).max() > 0
    _blacken(photo, photo.stat().st_size)
    state["trained"] = []
    assert run.run_splat(project, "fine") == 0 and "fine" in state["trained"] and _trained_picture(project).max() == 0


def test_photos_replaced_while_their_disk_was_away_are_noticed(fake_run, monkeypatch):
    """The first run only had the copies of the dense step: that says nothing about the real photos."""
    project, state = fake_run
    folder, away = _originals(project, monkeypatch), project.parent / "away"
    folder.rename(away)
    _keep_work(project)
    assert run.run_splat(project, "fine") == 0 and meta.load_splat_meta(project)["photos"][0] == "dense"
    state["trained"] = []
    assert run.run_splat(project, "fine") == 0 and state["trained"] == []  # still away, same copies
    _blacken(away / "front/a 008.jpg")
    away.rename(folder)
    assert meta.load_splat_meta(project)["outdated"] is False  # can be viewed until somebody makes it again
    assert run.run_splat(project, "fine") == 0 and "fine" in state["trained"] and _trained_picture(project).max() == 0
    assert meta.load_splat_meta(project)["photos"][0] == "source"
    folder.rename(away)  # away again: the dense copies show the old picture and are not used
    state["trained"] = []
    assert run.run_splat(project, "fine") == 1 and state["trained"] == []
    status = meta.load_splat_status(project)
    assert status["state"] == "done" and status["last_attempt"]["message_key"] == "splat.error.no_photos"


def test_a_result_that_does_not_know_its_photos_stays_visible_and_is_made_again(fake_run):
    project, state = fake_run
    assert run.run_splat(project, "fine") == 0
    folder = meta.splat_directory(project)
    for path in folder / "splat_meta.json", folder / "work/steps.json":
        data = meta.read_json(path)
        (data if "photos" in data else data["done_fine"]["meta"]).pop("photos")
        meta.write_json(path, data)
    assert meta.load_splat_meta(project)["outdated"] is False
    state["trained"] = []
    assert run.run_splat(project, "fine") == 0 and "fine" in state["trained"]


def test_link_replaces_the_picture_of_another_source(tmp_path, monkeypatch):
    first, second, target = tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "scene" / "1.jpg"
    first.write_bytes(b"old")
    second.write_bytes(b"new")
    scene.link(first, target)
    scene.link(first, target)
    scene.link(second, target)
    assert target.read_bytes() == b"new" and os.path.samefile(second, target) and first.read_bytes() == b"old"
    monkeypatch.setattr(os, "link", lambda *a: (_ for _ in ()).throw(OSError("another disk")))
    scene.link(first, target)
    assert target.read_bytes() == b"old"


def test_own_undistorted_photos_only_count_for_the_same_dense_cloud_and_photos(tmp_path, monkeypatch):
    project = _project(tmp_path / "project", photos=2)
    photos = _originals(project, monkeypatch)
    data = source.load_project(project)
    cameras, work, calls = source.read_cameras(project / "products/dense/sparse"), project / "products/splat/work", []
    copy = run._undistort
    monkeypatch.setattr(run, "_undistort", lambda *a: calls.append(1) or copy(*a))
    own = work / "undistorted/images"
    shutil.copytree(photos, own)  # left by a stopped run, without a note
    (own / "front/gone.jpg").write_bytes(b"old")
    for dense, identity, expected in ([4], ["source", "a"], 1), ([4], ["source", "a"], 1), ([5], ["source", "a"], 2), ([5], ["source", "b"], 3):
        assert run._photo_folder(project, data, cameras, work, dense, identity) == own
        assert len(calls) == expected and not (own / "front/gone.jpg").exists()
    monkeypatch.setattr(run, "_undistort", lambda *a: (_ for _ in ()).throw(source.SplatError("splat.error.no_photos", "stopped")))
    with pytest.raises(source.SplatError):
        run._photo_folder(project, data, cameras, work, [5], ["source", "c"])
    assert not (work / "undistorted/source.json").exists()  # nothing half made can count later


def test_undistorted_photos_behind_a_link_are_not_used(tmp_path, monkeypatch):
    project = _project(tmp_path / "project", photos=2)
    photos = _originals(project, monkeypatch)
    cameras, work = source.read_cameras(project / "products/dense/sparse"), project / "products/splat/work"
    (work / "undistorted").mkdir(parents=True)
    _junction(work / "undistorted/images", photos)
    before = _files(photos)
    with pytest.raises(OSError):
        run._photo_folder(project, source.load_project(project), cameras, work, [4], ["source", "a"])
    assert _files(photos) == before


def test_splat_of_another_dense_cloud_is_outdated(fake_run):
    project, state = fake_run
    assert run.run_splat(project, "fine") == 0
    assert meta.load_splat_meta(project)["outdated"] is False and meta.load_splat_status(project)["outdated"] is False
    _realign(project)
    assert meta.load_splat_meta(project)["outdated"] is True
    status = meta.load_splat_status(project)
    assert status["state"] == "done" and status["outdated"] is True
    state["stop"], state["error"] = "compact", source.SplatError("splat.error.memory", "full")
    assert run.run_splat(project, "fine") == 1  # the old result does not count as the result of this run
    status = meta.load_splat_status(project)
    assert status["state"] == "failed" and status["outdated"] is True and "last_attempt" not in status
    meta.note_outdated(project)
    model = project / "products/dense/sparse/images.bin"
    content = model.read_bytes()
    model.unlink()  # storage compaction can remove the cameras
    assert meta.load_splat_meta(project)["outdated"] is True
    model.write_bytes(content)
    state["stop"] = None
    assert run.run_splat(project, "fine") == 0
    assert meta.load_splat_meta(project)["outdated"] is False and meta.load_splat_status(project)["state"] == "done"
    assert "outdated" not in meta.read_json(meta.splat_directory(project) / "splat_meta.json")


def test_pipeline_notes_an_outdated_splat_even_when_switched_off(fake_run):
    from types import SimpleNamespace

    from samcloud.engine import pipeline

    project, _ = fake_run
    assert run.run_splat(project, "compact") == 0
    _realign(project)
    pipeline._splat_stage(SimpleNamespace(outdir=str(project / "products")), SimpleNamespace(settings={}), None)
    assert meta.read_json(meta.splat_directory(project) / "splat_meta.json")["outdated"] is True


def test_pipeline_leaves_a_project_without_a_splat_untouched_when_switched_off(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from samcloud.engine import pipeline

    project = _project(tmp_path, photos=2)
    monkeypatch.setattr(meta, "note_outdated", lambda path: pytest.fail("there is no splat to check"))
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: pytest.fail("the step is off"))
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    summary = SimpleNamespace(settings={})
    pipeline._splat_stage(SimpleNamespace(outdir=str(project / "products")), summary, None)
    pipeline._splat_stage(SimpleNamespace(), SimpleNamespace(), None)
    assert summary.settings == {} and {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")} == before
    assert capsys.readouterr().out == ""


def test_pipeline_splat_step_never_raises(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from samcloud.engine import pipeline

    def broken(*_args, **_kwargs):
        raise OSError("disk gone")

    folder = meta.splat_directory(tmp_path)
    meta.write_json(folder / "splat_meta.json", _meta(folder))
    monkeypatch.setattr(meta, "note_outdated", broken)
    monkeypatch.setattr(pipeline, "_splat_requested", lambda args: False)
    args, summary = SimpleNamespace(outdir=str(tmp_path / "products")), SimpleNamespace(settings={})
    pipeline._splat_stage(args, summary, None)
    assert summary.settings == {} and "could not be checked" in capsys.readouterr().out  # off: not a failed splat
    monkeypatch.setattr(pipeline, "_splat_requested", broken)
    pipeline._splat_stage(args, SimpleNamespace(), None)
    pipeline._splat_stage(args, summary, None)
    assert summary.settings == {"splat": "failed"}


def test_complete_splat_without_a_status_file_is_done(tmp_path):
    project = _project(tmp_path, photos=2)
    folder, model = meta.splat_directory(project), project / "products/dense/sparse/images.bin"
    assert meta.load_splat_status(project) is None
    meta.write_json(folder / "splat_meta.json", {**_meta(folder), "created_at": meta.now()})  # an early one without its source
    os.utime(model, (1e9, 1e9))
    status = meta.load_splat_status(project)
    assert status["state"] == "done" and status["progress"] == 1.0 and status["outdated"] is False
    os.utime(model, (time.time() + 100,) * 2)  # a newer dense cloud
    assert meta.load_splat_status(project) is None and meta.load_splat_meta(project)["outdated"] is True


def test_only_one_of_several_runs_started_together_works(tmp_path):
    project = _project(tmp_path / "project", photos=2)
    code = ("import sys, time; from pathlib import Path; from samcloud.splat import run\n"
            "def work(project, quality):\n    print('works', flush=True); time.sleep(60)\n"
            "run.make_splat = work\nPath(sys.argv[2]).touch()\n"
            "while not Path(sys.argv[3]).exists(): time.sleep(0.005)\n"
            "sys.exit(run.run_splat(sys.argv[1], 'fine'))")
    root = os.path.dirname(os.path.dirname(__file__))

    def start(name):
        return subprocess.Popen([sys.executable, "-c", code, str(project), str(tmp_path / name), str(tmp_path / "go")], cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def stop(process):
        for member in [*psutil.Process(process.pid).children(recursive=True), process]:  # the venv python.exe is a launcher
            member.kill()
        process.wait()

    runs = [start(f"ready{n}") for n in range(5)]
    last = None
    try:
        end = time.time() + 90
        while len(list(tmp_path.glob("ready*"))) < 5 and time.time() < end:
            time.sleep(0.05)
        (tmp_path / "go").touch()
        while sum(process.poll() is None for process in runs) > 1 and time.time() < end:
            time.sleep(0.05)
        working = [process for process in runs if process.poll() is None]
        assert len(working) == 1 and all(process.returncode == 1 for process in runs if process not in working)
        stop(working[0])  # killed: its lock must not block the next run
        last = start("ready5")
        assert last.stdout.readline().strip() == "works"
    finally:
        for process in [*runs, *([last] if last else [])]:
            if process.poll() is None:
                stop(process)


def test_survey_is_made_again_when_cloud_scale_or_class_set_change(tmp_path):
    from samcloud.core.storage import compress_file

    project = _project(tmp_path, photos=4)
    path = project / "project.samcloud.yml"
    first = plan.survey(project)
    cloud = project / "products/dense/fused.ply"
    compress_file(cloud)  # packed by the pipeline: the same cloud
    assert not cloud.exists() and plan.survey(project)["signature"] == first["signature"]
    signatures = [first["signature"]]
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["settings"]["classification"]["class_set"] = "outdoor"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    facts = plan.survey(project)
    assert facts["indoor"] is False
    signatures.append(facts["signature"])
    data["settings"]["scale"] = {"units_per_metre": 0.5}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    facts = plan.survey(project)
    assert facts["units_per_metre"] == 0.5
    signatures.append(facts["signature"])
    raw = bytearray(gzip.decompress((cloud.parent / "fused.ply.gz").read_bytes()))
    raw[-15 * 20_000:] = raw[-15 * 40_000:-15 * 20_000]
    (cloud.parent / "fused.ply.gz").write_bytes(gzip.compress(bytes(raw)))
    signatures.append(plan.survey(project)["signature"])
    assert len({json.dumps(signature) for signature in signatures}) == 4
    assert all(signature[:2] == first["source"] for signature in signatures)  # the same cameras: not outdated
