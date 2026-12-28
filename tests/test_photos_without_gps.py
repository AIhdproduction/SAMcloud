# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Drone photos without usable GPS: recognised before the alignment, placed by control points marked by hand."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pycolmap
import pytest
import yaml
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from samcloud.app import application, gcp_review, processing
from samcloud.app.pages import control_points as control_points_page
from samcloud.app.pages import home as home_page
from samcloud.app.state import state
from samcloud.control_points.auto_detect import triangulate_observations
from samcloud.control_points.manual_marks import MarksNeeded, seed_from_marks, unmarked_detections
from samcloud.control_points.repository import load_detections, read_control_points, save_detections, write_control_points
from samcloud.engine import extract_gps, pipeline
from samcloud.engine.extract_gps import unusable_gps
from samcloud.engine.run_summary import RunSummary
from samcloud.pointcloud.georeference import enu_to_target, georeference_is_control_point_based, load_georeference
from samcloud.report import log_messages
from synthetic_scene import _camera, _camera_centres, _inside, _pose, make_scene

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ORIGIN = np.array([2_600_000.0, 1_200_000.0, 500.0])
CRS = "EPSG:2056+5728"
SETTINGS = {"max_marker_reprojection_px": 1.5, "min_projections": 3, "min_points": 3, "min_observations_per_point": 2,
            "observation_outlier_factor": 3.0, "max_residual_warning_m": 0.1, "max_gate_iterations": 3}
TARGETS = {f"T{index}": np.array(xyz) for index, xyz in enumerate((
    (-47.3, -27.7, -0.8), (43.6, -24.2, 1.4), (-35.1, 25.8, -1.7), (38.4, 29.3, 2.2), (-4.7, -1.9, 0.4), (17.2, 11.6, -2.1),
    (-20.0, 5.0, 1.0), (25.0, -5.0, 0.5), (-10.0, -22.0, 1.8), (8.0, 24.0, -1.0), (-30.0, -8.0, 0.0), (30.0, 12.0, 1.1),
    (0.0, 10.0, -0.6)), start=1)}
MARKED = ("T1", "T2", "T3", "T4")
LINE = {"T1": (-40.0, 0.0, 0.0), "T2": (0.0, 0.5, 0.0), "T3": (40.0, 0.0, 0.3)}


# ------------------------------------------------------------------------------------------------ 1: which GPS is usable

def _gps(metres: np.ndarray, height: bool = True) -> np.ndarray:
    metres = np.asarray(metres, dtype=float)
    return np.column_stack((47.0 + metres[:, 0] / 111_320.0, 8.0 + metres[:, 1] / (111_320.0 * np.cos(np.radians(47.0))),
                            500.0 + metres[:, 2] if height else np.zeros(len(metres))))


def _noise(count: int, sigma: float) -> np.ndarray:
    return np.random.default_rng(5).normal(0.0, sigma, (count, 3))


def _grid(columns: int, rows: int, step: float) -> np.ndarray:
    return np.array([(x * step, y * step, 0.0) for y in range(rows) for x in range(columns)])


_ANGLE = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
_FACADE = np.array([(x * 3.0, 0.0, z * 2.0) for x in range(3) for z in range(8)])
REAL = {
    "small flight": (_grid(4, 3, 2.0), True), "three photos": (_grid(3, 1, 3.0), True),
    "small circle": (np.column_stack((2 * np.cos(_ANGLE), 2 * np.sin(_ANGLE), 0 * _ANGLE)), True),
    "facade": (_FACADE, True), "facade without height": (_FACADE + _noise(24, 0.03), False),
    "one column up a facade": (np.column_stack((np.zeros(12), np.zeros(12), np.arange(12) * 1.5)), True),
    "flight without height": (_grid(8, 5, 12.0), False),
    "mostly hovering": (np.vstack((np.zeros((80, 3)), _grid(5, 4, 8.0))), True),
    "panoramas at eight places": (np.repeat(_grid(4, 2, 30.0), 25, axis=0), True),
}
FALSE = {
    "seven positions within a metre": (np.repeat([(0, 0, 0), (.001, 0, 0), (.002, 0, 0), (.003, 0, 0), (.004, .001, 0), (.005, .001, 0), (.57, .83, 0)],
                                                 [40, 40, 30, 20, 20, 20, 62], axis=0), False),
    "one position": (np.zeros((30, 3)), True), "standing receiver": (_noise(200, 0.3), True),
    "a few drifting positions": (np.repeat(_grid(3, 2, 2.0), 30, axis=0), True),
    "one wrong fix": (np.vstack((np.zeros((60, 3)), [(900.0, 0.0, 0.0)])), True),
    "two places": (np.repeat(_grid(2, 1, 100.0), 20, axis=0), True),
}


@pytest.mark.parametrize("name", REAL)
def test_real_flights_keep_their_gps(name: str) -> None:
    metres, height = REAL[name]
    assert unusable_gps(_gps(metres, height)) is None


@pytest.mark.parametrize("name", FALSE)
def test_false_gps_is_recognised(name: str) -> None:
    metres, height = FALSE[name]
    assert unusable_gps(_gps(metres, height))["reason"] == "same_place"


def test_photos_without_gps_are_no_error_but_a_partly_missing_gps_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images, out = tmp_path / "images", tmp_path / "gps_ref.txt"
    images.mkdir()
    for name in ("a.jpg", "b.jpg"):
        (images / name).write_bytes(b"photo")
    monkeypatch.setattr(sys, "argv", ["extract_gps", "--images-dir", str(images), "--out", str(out), "--require-all", "--allow-none"])
    monkeypatch.setattr(extract_gps, "read_gps", lambda _path: None)
    extract_gps.main()
    assert out.read_text(encoding="utf-8") == ""
    assert pipeline._reject_unusable_gps(out)["reason"] == "missing" and not out.exists()
    monkeypatch.setattr(extract_gps, "read_gps", lambda path: (47.0, 8.0, 500.0) if path.name == "a.jpg" else None)
    with pytest.raises(SystemExit, match="1 supported images have no readable GPS"):
        extract_gps.main()


# ------------------------------------------------------------------------------------------------ synthetic project

def _similarity() -> pycolmap.Sim3d:
    rotation = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    rotation *= np.sign(np.linalg.det(rotation))
    return pycolmap.Sim3d(0.0137, pycolmap.Rotation3d(rotation), np.array([3.0, -7.0, 11.0]))


def _clicks(xyz: np.ndarray, seed: int, noise: float = 0.3) -> list[dict]:
    """Where a target really is in the photos, with the error of a click."""
    rng, found = np.random.default_rng(seed), []
    for image_id, centre in enumerate(_camera_centres(), start=1):
        uv = _camera(1, -0.055 if image_id % 2 else -0.080).img_from_cam(_pose(centre, image_id > 12) * np.asarray(xyz, dtype=float))
        if uv is not None and _inside(uv):
            u, v = np.asarray(uv) + rng.normal(0.0, noise, 2)
            found.append({"image": f"image_{image_id:02d}.jpg", "u": float(u), "v": float(v)})
    return found


def _model(directory: Path) -> Path:
    """The synthetic flight as an alignment without GPS leaves it: any scale, any orientation."""
    reconstruction = pycolmap.Reconstruction(make_scene(directory.parent / "scene").model_dir)
    reconstruction.transform(_similarity())
    directory.mkdir(parents=True, exist_ok=True)
    reconstruction.write(directory)
    return directory


def _project(root: Path, targets: dict | None = None) -> Path:
    """A drone project whose coordinate file holds the targets."""
    for name in ("control_points", "reports", "inputs/images", "products/sparse"):
        (root / name).mkdir(parents=True)
    rows = [dict(zip(("name", "x", "y", "z", "role"), (name, *(np.asarray(xyz) + ORIGIN), "pass"))) for name, xyz in (targets or TARGETS).items()]
    write_control_points(pd.DataFrame(rows), root / "control_points" / "control_points.csv")
    (root / "project.samcloud.yml").write_text(yaml.safe_dump({
        "project": {"name": "flight", "updated_at": "2026-01-01T00:00:00+00:00"},
        "acquisition": {"type": "drone_gps", "sources": {"image_directory": str(root / "inputs" / "images")},
                        "georeferencing": {"mode": "gps", "rtk_enabled": True}},
        "settings": {"control_points": {"crs": CRS, "min_points": 3, "min_observations_per_point": 2}},
        "workflow": {"control_points_mode": "auto", "alignment": "completed", "control_points": "waiting", "dense_cloud": "not_started",
                     "classification": "not_started", "refinement": "not_started", "export": "not_started"},
        "processing": {}}), encoding="utf-8")
    return root


def _adjust(project: Path, model: Path, *, crs: str = CRS, **options) -> Path | None:
    return pipeline._automatic_control_points(
        model, model.parent / "pre_gcp_txt", project / "inputs" / "images", project / "control_points", crs,
        project / "products" / "gps_ref.txt", SETTINGS, project / "reports" / "control_points_report.json", rtk=False, **options)


def _report(project: Path) -> dict:
    return json.loads((project / "reports" / "control_points_report.json").read_text(encoding="utf-8"))


def _mark(project: Path, name: str, clicks: list[dict]) -> None:
    for click in clicks:
        response = application.move_control_point_observation({"name": name, **click})
        assert response.status_code == 200, response.body


@pytest.fixture
def waiting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The run stopped after the alignment and waits for the first marks."""
    project = _project(tmp_path / "flight")
    assert _adjust(project, _model(project / "products" / "sparse" / "pre_gcp")) is None
    monkeypatch.setattr(state, "active_project_directory", project)
    gcp_review._marking_model.cache_clear()
    return project


# ------------------------------------------------------------------------------------------------ 3 and 4: marking, going on

def test_the_run_waits_with_every_point_and_every_photo(waiting: Path) -> None:
    detections = load_detections(waiting / "control_points" / "detections.json")
    assert list(detections) == list(TARGETS) and all(entry["enabled"] and not entry["observations"] for entry in detections.values())
    payload = json.loads(application.control_point_markers().body)
    assert len(payload["markers"]) == 13 and len(payload["images"]) == 14 and payload["marks_ready"] is False
    assert "at least 3 control points in at least 2 photos" in payload["message"] and "0 of 3" in payload["message"]


def test_four_marked_points_place_the_model(waiting: Path) -> None:
    _mark(waiting, "T1", _clicks(TARGETS["T1"], 1)[:1])
    assert "1 more photo is needed for: T1" in gcp_review.marks_text(waiting)
    for index, name in enumerate(MARKED, start=1):
        _mark(waiting, name, _clicks(TARGETS[name], index)[:3])
        if name == "T2":
            assert not any(entry.get("predictions") for entry in load_detections(waiting / "control_points" / "detections.json").values())
    assert gcp_review.marks_ready(waiting)
    suggested = load_detections(waiting / "control_points" / "detections.json")["T9"]["predictions"]
    truth = {click["image"]: click for click in _clicks(TARGETS["T9"], 9, noise=0.0)}
    errors = [np.hypot(item["u"] - truth[item["image"]]["u"], item["v"] - truth[item["image"]]["v"]) for item in suggested if item["image"] in truth]
    assert len(errors) == len(truth) and max(errors) < 10.0

    model = _adjust(waiting, waiting / "products" / "sparse" / "pre_gcp")
    report = _report(waiting)
    assert model is not None and report["gate"]["passed"], report["gate"]
    assert [point["name"] for point in report["points"] if point["enabled"]] == list(MARKED)
    reconstruction, georeference = pycolmap.Reconstruction(model), load_georeference(waiting / "products" / "georeference.json")
    errors = []
    for index, (name, xyz) in enumerate(TARGETS.items(), start=20):
        if name not in MARKED:  # nine points nobody marked
            placed, _ = triangulate_observations(reconstruction, _clicks(xyz, index))
            errors.append(float(np.linalg.norm(enu_to_target(placed[None], georeference, "EPSG:2056")[0] - xyz - ORIGIN)))
    print("errors of the nine points that were not marked [m]:", np.round(errors, 3))
    assert max(errors) < 0.10


def test_three_points_in_two_photos_are_enough(waiting: Path) -> None:
    for index, name in enumerate(("T1", "T2", "T3"), start=1):
        clicks = _clicks(TARGETS[name], index)
        _mark(waiting, name, [clicks[0], clicks[-1]])
    assert _adjust(waiting, waiting / "products" / "sparse" / "pre_gcp") is not None


def test_the_other_points_are_found_in_the_photos(waiting: Path) -> None:
    for image_id in range(1, 15):
        cv2.imwrite(str(waiting / "inputs" / "images" / f"image_{image_id:02d}.jpg"), np.zeros((1500, 2000, 3), np.uint8))
    truth = {name: {item["image"]: item for item in _clicks(xyz, 40 + index)} for index, (name, xyz) in enumerate(TARGETS.items())}
    current = {}

    def read(path, *_args):
        current["image"] = Path(path).name
        return np.zeros((1, 1, 3), np.uint8)

    def detect(_image, uv, radius, *_args, **_kwargs):
        for rows in truth.values():
            item = rows.get(current["image"])
            if item and np.hypot(item["u"] - uv[0], item["v"] - uv[1]) <= radius:
                return SimpleNamespace(u=item["u"], v=item["v"], score=0.9)
        return None

    for index, name in enumerate(MARKED, start=1):
        _mark(waiting, name, _clicks(TARGETS[name], index)[:2])
    with pytest.MonkeyPatch.context() as patch:
        from samcloud.control_points import auto_detect

        patch.setattr(auto_detect, "cv2", SimpleNamespace(imread=read, IMREAD_UNCHANGED=-1))
        patch.setattr(auto_detect, "detect_target", detect)
        assert _adjust(waiting, waiting / "products" / "sparse" / "pre_gcp") is not None
    points = _report(waiting)["points"]
    assert sum(point["enabled"] for point in points) == 13 and max(point["error_3d_m"] for point in points) < 0.05


@pytest.mark.parametrize("case, reason", [("two points", "few"), ("line", "collinear"), ("wrong name", "mismatch"), ("wrong place", "inconsistent")])
def test_marks_that_do_not_place_the_model_are_explained_and_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, reason: str) -> None:
    targets = {**TARGETS, **LINE} if case == "line" else TARGETS
    project = _project(tmp_path / "flight", targets)
    model = _model(project / "products" / "sparse" / "pre_gcp")
    monkeypatch.setattr(state, "active_project_directory", project)
    gcp_review._marking_model.cache_clear()
    assert _adjust(project, model) is None
    names = {"two points": ("T1", "T2"), "wrong name": MARKED}.get(case, ("T1", "T2", "T3"))
    for index, name in enumerate(names, start=1):
        clicks = _clicks(targets["T7" if case == "wrong name" and name == "T4" else name], index)[:3]
        if case == "wrong place" and name == "T3":
            clicks = [{**click, "u": 300.0 + 500.0 * number, "v": 1200.0 - 450.0 * number} for number, click in enumerate(clicks)]
        _mark(project, name, clicks)
    before = load_detections(project / "control_points" / "detections.json")
    marks = _report(project)["manual_marks"]
    assert marks["reason"] == reason and not gcp_review.marks_ready(project)
    assert {"wrong name": ["T4"], "wrong place": ["T3"]}.get(case, marks["names"]) == marks["names"]
    text = gcp_review.marks_text(project)
    assert {"few": "2 of 3", "collinear": "almost on one line", "mismatch": "do not match the coordinates: T4",
            "inconsistent": "do not agree between the photos: T3"}[reason] in text
    monkeypatch.setattr(processing.splat_jobs, "require_idle", lambda: None)
    with pytest.raises(ValueError) as refused:
        state.processing.continue_after_control_points(project)
    assert str(refused.value) == text
    assert _adjust(project, model) is None and _report(project)["manual_marks"]["reason"] == reason
    after = load_detections(project / "control_points" / "detections.json")
    assert {name: entry["observations"] for name, entry in after.items()} == {name: entry["observations"] for name, entry in before.items()}


def test_local_coordinates_place_the_model_too(waiting: Path) -> None:
    points = read_control_points(waiting / "control_points" / "control_points.csv")
    detections = unmarked_detections(points, {})
    with pytest.raises(MarksNeeded, match="few"):
        seed_from_marks(None, points, detections, "LOCAL", local=True)
    for index, name in enumerate(MARKED, start=1):
        detections[name]["observations"] = [{**click, "source": "manual", "enabled": True} for click in _clicks(TARGETS[name], index)]
    seed = seed_from_marks(pycolmap.Reconstruction(waiting / "products" / "sparse" / "pre_gcp"), points, detections, "LOCAL", local=True)
    assert np.cbrt(np.linalg.det(seed.matrix[:, :3])) == pytest.approx(1 / 0.0137, rel=1e-3)


# ------------------------------------------------------------------------------------------------ 5: safety net

def test_an_adjustment_that_collapses_the_cameras_is_not_used(waiting: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index, name in enumerate(MARKED, start=1):
        _mark(waiting, name, _clicks(TARGETS[name], index)[:3])
    normal = pipeline.run_gcp_bundle_adjustment

    def collapsing(model, output, *args, **kwargs):
        result = normal(model, output, *args, **kwargs)
        reconstruction = pycolmap.Reconstruction(output)
        reconstruction.transform(pycolmap.Sim3d(0.01, pycolmap.Rotation3d(), np.zeros(3)))
        reconstruction.write(output)
        return result

    monkeypatch.setattr(pipeline, "run_gcp_bundle_adjustment", collapsing)
    assert _adjust(waiting, waiting / "products" / "sparse" / "pre_gcp") is None
    reason = _report(waiting)["gate"]["reasons"][0]
    assert log_messages.match(reason)[0] == "adjustment_not_used"
    assert not (waiting / "products" / "georeference.json").exists()
    assert len(load_detections(waiting / "control_points" / "detections.json")["T1"]["observations"]) == 3


@pytest.mark.parametrize("factor, used", [(0.01, False), (1.3, True), (20.0, False)])
def test_a_tie_point_pass_that_changes_the_size_is_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, factor: float, used: bool) -> None:
    start = _model(tmp_path / "sparse" / "0")

    def run(command, **_kwargs):
        source, target = (Path(command[command.index(name) + 1]) for name in ("--input_path", "--output_path"))
        reconstruction = pycolmap.Reconstruction(source)
        if command[1] == "bundle_adjuster":
            reconstruction.transform(pycolmap.Sim3d(factor, pycolmap.Rotation3d(), np.zeros(3)))
        reconstruction.write(target)

    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(pipeline, "_analyze_model", lambda *_args, **_kwargs: {"points": 5000.0})
    model, statistics = pipeline._run_tiepoint_filtering(
        "colmap", start, {"passes": [{"max_reproj_error": 1.0, "min_tri_angle": 2.0, "min_track_len": 3}]}, RunSummary(tmp_path / "out", {}))
    assert (model != start) is used and (statistics[0]["skipped"] is False) is used
    warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARNING: Bundle")]
    assert [log_messages.match(line)[0] for line in warnings] == ([] if used else ["tie_pass_not_used"])


# ------------------------------------------------------------------------------------------------ the whole way

def _fake_colmap(scene: Path, gps: list[str], commands: list[str]):
    """COLMAP and the GPS reader without computing; the mapper returns the synthetic flight."""
    def run(command, **_kwargs):
        action = command[1]
        commands.append(Path(action).stem)
        if "extract_gps" in action:
            Path(command[command.index("--out") + 1]).write_text("".join(line + "\n" for line in gps), encoding="utf-8")
            return
        output = Path(command[command.index("--output_path") + 1]) if "--output_path" in command else None
        if action in ("mapper", "pose_prior_mapper"):
            shutil.copytree(scene, output / "0")
        elif action in ("point_filtering", "bundle_adjuster", "model_aligner"):
            shutil.copytree(command[command.index("--input_path") + 1], output, dirs_exist_ok=True)
        elif action == "image_undistorter":
            (output / "images").mkdir(parents=True, exist_ok=True)
            shutil.copytree(command[command.index("--input_path") + 1], output / "sparse", dirs_exist_ok=True)
        elif action == "model_converter":
            pycolmap.Reconstruction(command[command.index("--input_path") + 1]).write_text(output)
        elif action == "stereo_fusion":
            output.write_bytes(b"ply")
    return run


def _run_alignment(project: Path, monkeypatch: pytest.MonkeyPatch, gps: list[str], *extra: str) -> list[str]:
    commands: list[str] = []
    for name in ("_ACTIVE_PROGRESS", "_AUTO_DXF_REQUEST"):  # set by main(), put back after the test
        monkeypatch.setattr(pipeline, name, None)
    monkeypatch.setattr(pipeline, "run", _fake_colmap(_model(project / "aligned"), gps, commands))
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    monkeypatch.setattr(pipeline, "_analyze_model", lambda *_args, **_kwargs: {"points": 5000.0})
    monkeypatch.setattr(pipeline, "_run_pose_prior_bundle_adjustment", lambda source, target, *_args: shutil.copytree(source, target, dirs_exist_ok=True))
    monkeypatch.setattr(pipeline, "_require_usable_sparse_model", lambda *_args: None)
    monkeypatch.setattr(pipeline, "write_pose_priors_from_gps_ref", lambda *_args, **_kwargs: commands.append("priors") or 14)
    monkeypatch.setattr(pipeline, "pose_prior_count", lambda *_args: 14)
    monkeypatch.setattr(pipeline, "pose_prior_covariance_count", lambda *_args: 14)
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "drone_gps", "--images", str(project / "inputs" / "images"),
                                      "--outdir", str(project / "products"), "--control-points-crs", CRS, "--rtk", "--skip-export", *extra])
    pipeline.main()
    return commands


def _photos(project: Path) -> None:
    for image_id in range(1, 15):
        cv2.imwrite(str(project / "inputs" / "images" / f"image_{image_id:02d}.jpg"), np.full((1500, 2000, 3), 90, np.uint8))


SAME_PLACE = [f"image_{index:02d}.jpg 47.41129555 8.31373069 0.000" for index in range(1, 15)]


@pytest.mark.parametrize("gps, message", [(SAME_PLACE, "gps_unusable"), ([], "gps_missing")])
def test_a_drone_run_without_usable_gps_stops_for_marks_and_goes_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, gps: list[str], message: str) -> None:
    project = _project(tmp_path / "flight")
    _photos(project)
    (project / "products" / "gps_ref.txt").write_text("left by an earlier run\n", encoding="utf-8")
    commands = _run_alignment(project, monkeypatch, gps, "--control-points-mode", "auto")
    assert "mapper" in commands and not {"pose_prior_mapper", "model_aligner", "priors", "patch_match_stereo"} & set(commands)
    assert not (project / "products" / "gps_ref.txt").exists() and not (project / "products" / "georeference.json").exists()
    assert message in {(log_messages.match(line) or ("",))[0] for line in capsys.readouterr().out.splitlines()}
    metrics = json.loads((project / "reports" / "run_metrics.json").read_text(encoding="utf-8"))
    assert metrics["settings"]["gps_mode"] == "Not used" and metrics["settings"]["gps_problem"]["images"] == len(gps)

    manager = state.processing
    monkeypatch.setattr(state, "active_project_directory", project)
    monkeypatch.setattr(manager, "_owns_result", lambda *_args: True)
    manager._watch_pipeline(project, "auto", SimpleNamespace(wait=lambda: 0))
    assert state.projects.load(project)["workflow"]["control_points"] == "waiting"
    for index, name in enumerate(MARKED, start=1):
        _mark(project, name, _clicks(TARGETS[name], index)[:3])

    launched: list[list[str]] = []
    monkeypatch.setattr(processing.splat_jobs, "require_idle", lambda: None)
    monkeypatch.setattr(manager, "_launch", lambda command, *_args, **_kwargs: launched.append(command) or SimpleNamespace())
    monkeypatch.setattr(manager, "_track", lambda *_args: None)
    manager.continue_after_control_points(project)
    assert "--resume-after-control-points" in launched[0]
    finished: list[bool] = []
    monkeypatch.setattr(pipeline, "_classify_and_finish", lambda *args: finished.append(args[-1]))
    monkeypatch.setattr(pipeline, "_run_dense_stereo", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(sys, "argv", ["pipeline", *launched[0][3:]])
    pipeline.main()
    assert finished == [True] and _report(project)["gate"]["passed"]
    assert load_georeference(project / "products" / "georeference.json")["source_frame"] == "gcp_local_enu"


def test_points_marked_earlier_are_used_by_a_new_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path / "flight")
    _photos(project)
    detections = unmarked_detections(read_control_points(project / "control_points" / "control_points.csv"), {})
    for index, name in enumerate(MARKED, start=1):
        detections[name]["observations"] = [{**click, "source": "manual"} for click in _clicks(TARGETS[name], index)[:3]]
    save_detections(project / "control_points" / "detections.json", detections)
    commands = _run_alignment(project, monkeypatch, SAME_PLACE, "--control-points-mode", "auto", "--stop-after-alignment")
    assert "mapper" in commands and _report(project)["gate"]["passed"]
    assert georeference_is_control_point_based(project / "products" / "georeference.json")


def test_without_control_points_the_model_stays_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path / "flight")
    _photos(project)
    commands = _run_alignment(project, monkeypatch, [], "--control-points-mode", "none", "--stop-after-alignment")
    assert "mapper" in commands and "model_aligner" not in commands
    assert not (project / "products" / "georeference.json").exists()


def test_a_drone_run_with_real_gps_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path / "flight")
    _photos(project)
    gps = [f"image_{index:02d}.jpg {lat:.8f} {lon:.8f} {alt:.3f}"
           for index, (lat, lon, alt) in enumerate(_gps(np.asarray(_camera_centres())), start=1)]
    commands = _run_alignment(project, monkeypatch, gps, "--control-points-mode", "none", "--stop-after-alignment")
    assert {"priors", "pose_prior_mapper", "model_aligner"} <= set(commands) and "mapper" not in commands
    assert (project / "products" / "gps_ref.txt").is_file()


def test_marks_that_fail_the_check_can_be_corrected(waiting: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run after "continue" ends at the check: the project waits again instead of counting as failed."""
    manager = state.processing
    monkeypatch.setattr(manager, "_owns_result", lambda *_args: True)
    project = state.projects.load(waiting)
    project["workflow"].update(control_points="running", dense_cloud="running")
    state.projects.save(waiting, project)
    manager._watch_pipeline(waiting, "resume", SimpleNamespace(wait=lambda: 1))
    after = state.projects.load(waiting)
    assert after["workflow"]["control_points"] == "waiting" and "failed" not in after["workflow"].values()
    assert "Your marks are saved" in processing.display_progress_text(after["processing"]["last_error"])


# ------------------------------------------------------------------------------------------------ pages

def _control_points_route() -> None:
    control_points_page.render()


def _home_route() -> None:
    home_page.render()


# NiceGUI's test reset drops sys.modules entries of page modules outside "tests."; keep samcloud loaded.
_control_points_route.__module__ = _home_route.__module__ = "tests.photos_without_gps_route"


@pytest.mark.anyio
@pytest.mark.parametrize("language", ["en", "de"])
async def test_both_pages_say_what_to_do(waiting: Path, monkeypatch: pytest.MonkeyPatch, language: str) -> None:
    from conftest import use_language

    use_language(monkeypatch, language)
    text = {"en": "The photos have no usable GPS. Mark at least 3 control points",
            "de": "Die Bilder haben kein brauchbares GPS. Markiere mindestens 3 Passpunkte"}[language]
    async with user_simulation(root=lambda: None) as user:
        ui.page("/control-points")(_control_points_route)
        ui.page("/")(_home_route)
        await user.open("/control-points")
        await user.should_see(marker="marks-steps")
        await user.should_see(text)
        await user.open("/")
        await user.should_see(marker="marks-needed")
        await user.should_see(text)


def test_the_whole_photo_is_served_for_a_point_nobody_marked(waiting: Path) -> None:
    pixels = np.zeros((1500, 2000, 3), np.uint8)
    pixels[1100:1140, 1500:1540] = 255
    cv2.imwrite(str(waiting / "inputs" / "images" / "image_01.jpg"), pixels)
    for size in (240, 1600):
        response = application.control_point_overview("image_01.jpg", str(size))
        assert response.status_code == 200 and response.headers["X-Crop-Size"] == "2000"
        shown = cv2.imdecode(np.frombuffer(response.body, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert shown.shape == (size, size)
        rows, columns = np.nonzero(shown > 128)
        assert (columns.mean() * 2000 / size, rows.mean() * 2000 / size) == pytest.approx((1520, 1120), abs=2000 / size)
    assert application.control_point_overview("../project.samcloud.yml").status_code == 400
    assert application.control_point_overview("missing.jpg").status_code == 404
