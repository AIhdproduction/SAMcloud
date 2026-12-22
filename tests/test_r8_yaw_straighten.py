# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.colmap.straighten import local_normals, straighten_rotation, straighten_transform
from samcloud.engine import pipeline


def _rot(yaw_deg=0.0, tilt_deg=0.0):
    y, t = math.radians(yaw_deg), math.radians(tilt_deg)
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    return rx @ rz


def _plane(rng, origin, u, v, n=1500):
    a, b = rng.uniform(0, 1, (2, n))
    return np.asarray(origin) + np.outer(a, u) + np.outer(b, v) + rng.normal(0, 0.003, (n, 3))


def _room(rng):
    return np.concatenate([
        _plane(rng, [0, 0, 0], [5, 0, 0], [0, 4, 0]),
        _plane(rng, [0, 0, 0], [5, 0, 0], [0, 0, 2.5]), _plane(rng, [0, 4, 0], [5, 0, 0], [0, 0, 2.5]),
        _plane(rng, [0, 0, 0], [0, 4, 0], [0, 0, 2.5]), _plane(rng, [5, 0, 0], [0, 4, 0], [0, 0, 2.5]),
    ])


def _off_axis_deg(points):
    """Largest angle (mod 90) of the wall normals to the X/Y axes, and the floor tilt."""
    normals = local_normals(points)
    walls = normals[np.abs(normals[:, 2]) < 0.2]
    angles = np.degrees(np.arctan2(walls[:, 1], walls[:, 0])) % 90.0
    off = np.minimum(angles, 90.0 - angles)
    floors = normals[np.abs(normals[:, 2]) > 0.95]
    tilt = np.degrees(np.arccos(np.median(np.abs(floors[:, 2]))))
    return float(np.median(off)), float(tilt)


def test_indoor_room_yaw_aligned():
    rng = np.random.default_rng(1)
    # levelling already done upstream, small residual tilt must survive untouched (yaw only)
    points = _room(rng) @ _rot(23.0).T
    rotation, report = straighten_rotation(points, "indoor")
    assert report["yaw"]["applied"] and report["yaw"]["confidence"] > 0.8
    off, tilt = _off_axis_deg(points @ rotation.T)
    assert off < 0.5 and tilt < 0.5
    np.testing.assert_allclose(rotation[2], [0, 0, 1], atol=1e-9)  # rotation about up only


def test_outdoor_tilted_facades_levelled_and_aligned():
    rng = np.random.default_rng(2)
    ground = _plane(rng, [-10, -10, 0], [30, 0, 0], [0, 30, 0], 3000)
    building = np.concatenate([
        _plane(rng, [0, 0, 0], [8, 0, 0], [0, 0, 6]), _plane(rng, [0, 0, 0], [0, 6, 0], [0, 0, 6]),
        _plane(rng, [8, 0, 0], [0, 6, 0], [0, 0, 6]),
    ])
    # coarse levelling left a 4 deg tilt; the ground sits at z=5 under the scene centre
    points = np.concatenate([ground, building]) @ _rot(31.0, 4.0).T + [3.0, 2.0, 5.0]
    centre_ground = np.median(points[: len(ground)], axis=0)
    rotation, translation, report = straighten_transform(points, "outdoor")
    assert report["level_method"] == "facades_and_ground" and report["yaw"]["applied"]
    moved = points @ rotation.T + translation
    off, tilt = _off_axis_deg(moved)
    assert off < 0.5 and tilt < 0.5
    assert abs(float(np.median(moved[: len(ground), 2])) - float(centre_ground[2])) < 0.01


def test_outdoor_without_facades_ground_only():
    rng = np.random.default_rng(3)
    ground = _plane(rng, [-10, -10, 0], [30, 0, 0], [0, 30, 0], 4000)
    clutter = rng.uniform(-10, 20, (300, 3)) * [1, 1, 0.1] + [0, 0, 1]
    points = np.concatenate([ground, clutter]) @ _rot(17.0, 5.0).T
    rotation, report = straighten_rotation(points, "outdoor")
    assert report["level_method"] == "ground_only" and not report["yaw"]["applied"]
    _off, tilt = _off_axis_deg(points @ rotation.T)
    assert tilt < 0.5


def test_ambiguous_walls_no_yaw():
    rng = np.random.default_rng(4)
    # vertical planes at 0/22.5/45/67.5 deg: the mod-90 resultant cancels, no clear peak
    walls = [_plane(rng, [0, 0, 0], [5 * math.cos(math.radians(a)), 5 * math.sin(math.radians(a)), 0], [0, 0, 2.5])
             + [3 * i, 0, 0] for i, a in enumerate((0, 22.5, 45, 67.5))]
    rotation, report = straighten_rotation(np.concatenate(walls), "indoor")
    assert not report["yaw"]["applied"] and report["yaw"]["reason"]
    np.testing.assert_allclose(rotation, np.eye(3))


def test_pipeline_guard_skips_with_coordinates(tmp_path: Path, monkeypatch):
    called = []
    monkeypatch.setattr("samcloud.colmap.straighten.straighten_model", lambda *a, **k: called.append(1))
    args = SimpleNamespace(capture_type="camera", class_set="indoor")
    model = tmp_path / "0"
    result = pipeline._straighten_without_coordinates(
        args, {}, tmp_path, model, tmp_path, {"rotation": np.eye(3).tolist(), "translation": [0, 0, 0]},
        SimpleNamespace(settings={}), has_coordinates=True,
    )
    assert result == model and not called


# ------------------------------------------------------------------------ pipeline helper: failures and frames

R1, T1 = _rot(20.0, 7.0), np.array([1.0, -2.0, 0.5])
R2, T2 = _rot(-33.0, 3.0), np.array([0.3, 4.0, -1.5])
POINT = np.array([1.2, -0.7, 2.4])


def _levelling():
    return {"rotation": R1.tolist(), "translation": T1.tolist(), "aligned_model": "0_gravity"}


def _fake_straighten(source, destination, mode, settings=None):
    return {"mode": mode, "rotation": R2.tolist(), "translation": T2.tolist(), "source_model": str(source),
            "aligned_model": str(destination), "yaw": {"applied": True, "yaw_deg": 33.0, "confidence": 0.9}}


def _boom(*_args, **_kwargs):
    raise RuntimeError("boom")


def _frame_files(tmp_path: Path) -> list[Path]:
    return [tmp_path / "gravity_alignment.json", tmp_path / "apriltag_report.json"]


def _levelled_project(tmp_path: Path) -> SimpleNamespace:
    """Reports and summary as the indoor levelling step leaves them: everything in the 0_gravity frame."""
    gravity, tags = _frame_files(tmp_path)
    gravity.write_text(json.dumps(_levelling()), encoding="utf-8")
    pipeline.save_tag_report(tags, {"mode": "scale", "tags": [{"id": 1, "center_xyz": POINT.tolist()}]})
    assert pipeline._transform_tag_report_to_gravity(tags, _levelling()) is True
    return SimpleNamespace(settings={"gravity_alignment": _levelling()})


def _straighten(tmp_path: Path, summary, class_set="indoor", gravity_report=None) -> Path:
    return pipeline._straighten_without_coordinates(
        SimpleNamespace(capture_type="camera", class_set=class_set), {}, tmp_path, tmp_path / "0_gravity", tmp_path,
        gravity_report, summary, has_coordinates=False,
    )


def test_straightened_model_and_all_reports_share_one_frame(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("samcloud.colmap.straighten.straighten_model", _fake_straighten)
    summary = _levelled_project(tmp_path)
    assert _straighten(tmp_path, summary, gravity_report=_levelling()) == tmp_path / "0_straight"

    expected = R2 @ (R1 @ POINT + T1) + T2
    gravity, tags = (json.loads(path.read_text(encoding="utf-8")) for path in _frame_files(tmp_path))
    assert summary.settings["gravity_alignment"] == gravity
    np.testing.assert_allclose(np.asarray(gravity["rotation"]) @ POINT + gravity["translation"], expected)
    np.testing.assert_allclose(tags["tags"][0]["center_xyz"], expected)  # rotated twice, not only levelled
    transform = tags["gravity_transform"]
    np.testing.assert_allclose(np.asarray(transform["rotation"]) @ POINT + transform["translation"], expected)


def test_tag_report_that_missed_the_levelling_gets_the_combined_transform(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("samcloud.colmap.straighten.straighten_model", _fake_straighten)
    summary = _levelled_project(tmp_path)
    tags = _frame_files(tmp_path)[1]
    pipeline.save_tag_report(tags, {"mode": "scale", "tags": [{"id": 1, "center_xyz": POINT.tolist()}]})
    _straighten(tmp_path, summary, gravity_report=_levelling())
    np.testing.assert_allclose(
        json.loads(tags.read_text(encoding="utf-8"))["tags"][0]["center_xyz"], R2 @ (R1 @ POINT + T1) + T2)


def _break_gravity_write(monkeypatch):
    real = Path.write_text

    def write_text(self, *args, **kwargs):
        if self.name == "gravity_alignment.json":
            real(self, "{ half", encoding="utf-8")  # a full disk leaves a truncated file behind
            raise OSError("disk full")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)


@pytest.mark.parametrize("failure", ["straighten_model", "incomplete_result", "tag_report", "gravity_report"])
def test_failure_keeps_the_previous_model_and_its_reports(tmp_path: Path, monkeypatch, capsys, failure):
    summary = _levelled_project(tmp_path)
    before = [path.read_bytes() for path in _frame_files(tmp_path)]
    monkeypatch.setattr("samcloud.colmap.straighten.straighten_model", {
        "straighten_model": _boom, "incomplete_result": lambda *_a, **_k: {"rotation": R2.tolist()},
    }.get(failure, _fake_straighten))
    if failure == "tag_report":
        monkeypatch.setattr(pipeline, "save_tag_report", _boom)
    if failure == "gravity_report":
        _break_gravity_write(monkeypatch)
    capsys.readouterr()

    assert _straighten(tmp_path, summary, gravity_report=_levelling()) == tmp_path / "0_gravity"

    assert "WARNING: Straightening failed" in capsys.readouterr().out
    assert [path.read_bytes() for path in _frame_files(tmp_path)] == before
    assert summary.settings["gravity_alignment"] == _levelling()


def _stub_camera_levelling(tmp_path: Path, monkeypatch) -> dict:
    report = {**_levelling(), "method": "camera_up_plane", "image_count": 5, "tilt_corrected_deg": 7.0}
    monkeypatch.setattr(pipeline, "align_camera_model", lambda *_a, **_k: dict(report))
    return report


def test_outdoor_fallback_reports_the_levelled_model(tmp_path: Path, monkeypatch, capsys):
    report = _stub_camera_levelling(tmp_path, monkeypatch)
    monkeypatch.setattr("samcloud.colmap.straighten.straighten_model", _boom)
    summary = SimpleNamespace(settings={})
    tags = _frame_files(tmp_path)[1]
    pipeline.save_tag_report(tags, {"mode": "scale", "tags": [{"id": 1, "center_xyz": POINT.tolist()}]})

    assert _straighten(tmp_path, summary, "outdoor") == tmp_path / "0_gravity"

    assert "WARNING: Straightening failed" in capsys.readouterr().out
    assert summary.settings["gravity_alignment"] == report
    assert json.loads((tmp_path / "gravity_alignment.json").read_text(encoding="utf-8")) == report
    np.testing.assert_allclose(
        json.loads(tags.read_text(encoding="utf-8"))["tags"][0]["center_xyz"], R1 @ POINT + T1)


@pytest.mark.parametrize("failure", ["gravity_report", "tag_report"])
def test_outdoor_levelling_that_cannot_be_reported_is_not_used(tmp_path: Path, monkeypatch, capsys, failure):
    _stub_camera_levelling(tmp_path, monkeypatch)
    monkeypatch.setattr("samcloud.colmap.straighten.straighten_model", _fake_straighten)
    summary = SimpleNamespace(settings={})
    gravity, tags = _frame_files(tmp_path)
    pipeline.save_tag_report(tags, {"mode": "scale", "tags": []})
    before = tags.read_bytes()
    if failure == "gravity_report":
        _break_gravity_write(monkeypatch)
    else:
        monkeypatch.setattr(pipeline, "save_tag_report", _boom)
    original = tmp_path / "0"
    result = pipeline._straighten_without_coordinates(
        SimpleNamespace(capture_type="camera", class_set="outdoor"), {}, tmp_path, original, tmp_path, None, summary,
        has_coordinates=False,
    )
    assert result == original and "WARNING" in capsys.readouterr().out
    assert not gravity.exists() and tags.read_bytes() == before and summary.settings == {}


# ------------------------------------------------------------------------------- pipeline.main(): the call site


@pytest.mark.parametrize("class_set", ["indoor", "outdoor"])
@pytest.mark.parametrize(("mode", "points", "tag_gate_failed", "straightened"), [
    ("none", 0, False, True),
    ("auto", 0, False, True),
    ("automatic", 0, False, True),  # no control_points.csv: resolves to none
    ("auto", 3, False, False),
    ("automatic", 3, False, False),
    ("after_alignment", 0, False, False),
    ("none", 0, True, False),  # surveyed AprilTags are control points too
])
def test_main_straightens_only_without_control_points(
    tmp_path: Path, monkeypatch, class_set, mode, points, tag_gate_failed, straightened,
):
    from test_apriltag_pipeline import _stub_colmap

    images, control_points = tmp_path / "images", tmp_path / "control_points"
    images.mkdir()
    control_points.mkdir()
    (images / "image.jpg").write_bytes(b"image")
    if points:
        rows = "".join(f"P{i},{i},{i * i},0,pass\n" for i in range(points))
        (control_points / "control_points.csv").write_text("name,x,y,z,role\n" + rows, encoding="utf-8")
    calls, gates = [], []
    _stub_colmap(monkeypatch)
    monkeypatch.setattr(pipeline, "_automatic_control_points", lambda *_a, **_k: gates.append(1))  # None: gate failed
    monkeypatch.setattr(pipeline, "_apriltag_step", lambda model0, *_a, **_k: pipeline.TagStepResult(
        model0, {"mode": "none"}, False, tag_gate_failed))
    _stub_camera_levelling(tmp_path, monkeypatch)
    monkeypatch.setattr("samcloud.colmap.straighten.straighten_model",
                        lambda *a, **k: calls.append(1) or _fake_straighten(*a, **k))
    monkeypatch.setattr(sys, "argv", [
        "pipeline", "--capture-type", "camera", "--class-set", class_set, "--images", str(images),
        "--outdir", str(tmp_path / "products"), "--control-points-dir", str(control_points), "--apriltags",
        "--control-points-mode", mode, "--stop-after-alignment", "--geometry-refinement", "0", "--skip-export",
    ])
    pipeline.main()

    assert len(gates) == (1 if points else 0)
    assert len(calls) == int(straightened)
    final = (tmp_path / "products" / "sparse" / "final_model.txt").read_text(encoding="utf-8").strip()
    assert (final == "0_straight") is straightened
