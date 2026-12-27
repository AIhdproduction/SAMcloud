# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Workflow panel: number of cameras in step 1 and of aligned cameras in step 2. All projects are synthetic."""

from __future__ import annotations

import os
import struct
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from nicegui.testing.user_simulation import user_simulation

from samcloud.app import i18n
from samcloud.app.components import workflow_display
from conftest import use_language
from test_workflow_live_steps import (  # noqa: F401 - panel is a fixture
    _CLIENT, _FINISHED, _RUNNING, _fresh_run, _prepare_progress, _project, _refresh, _save, _show, _steps, _write_json, panel,
)

FACES = ("front", "right", "back", "left", "up", "down")
NEW = {**_FINISHED, "alignment": "not_started", "dense_cloud": "not_started", "classification": "not_started",
       "refinement": "not_started"}


@pytest.fixture(autouse=True)
def _empty_caches() -> None:
    workflow_display._COUNT_CACHE.clear()
    workflow_display._SOURCE_CACHE.clear()


def _with_sources(directory: Path, document: dict, capture_type: str, *recordings: tuple[str, str, Path]) -> None:
    document["acquisition"] = {
        "type": capture_type,
        "video": {"frame_interval_seconds": 1.0}, "panorama": {"frame_interval_seconds": 0.5},
        "recordings": [{"type": kind, "projection": projection, "path": str(path), "id": f"{kind}_{index:02d}"}
                       for index, (kind, projection, path) in enumerate(recordings, start=1)],
    }
    _save(directory, document)


def _photos(folder: Path, count: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (folder / f"IMG_{index:04d}.jpg").write_bytes(b"x")
    return folder


def _video(path: Path, seconds: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 32))
    for _ in range(seconds * 10):
        writer.write(np.zeros((32, 64, 3), np.uint8))
    writer.release()
    return path


def _image_list(directory: Path, names: list[str], *, age: float = 100.0) -> None:
    path = directory / "products" / "image_list.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(names) + "\n", encoding="utf-8")
    os.utime(path, (time.time() - age,) * 2)


def _faces(count: int) -> list[str]:
    return [f"{face}/panorama_{index:06d}.jpg" for face in FACES for index in range(count)]


def _model(directory: Path, frames: int | None, images: int, *, age: float = 0.0) -> Path:
    model = directory / "products" / "sparse" / "0"
    model.mkdir(parents=True, exist_ok=True)
    (model / "points3D.bin").write_bytes(b"points")
    for name, count in (("images.bin", images), ("frames.bin", frames)):
        if count is not None:
            (model / name).write_bytes(struct.pack("<Q", count) + b"rest")
            os.utime(model / name, (time.time() - age,) * 2)
    return model


def _texts() -> tuple[str, str]:
    first, second = _steps()[:2]
    return first["status"], second["status"]


def _status_label(step: int) -> Any:
    elements = [e for e in _CLIENT["client"].elements.values() if "sam-workflow-step" in e.classes]
    return next(c for c in elements[step - 1].default_slot.children if "sam-step-status" in c.classes)


async def _rendered(directory: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        return _texts()


@pytest.mark.anyio
@pytest.mark.parametrize("language, expected", [
    ("en", ("Ready · 771 cameras", "760/771 completed")),
    ("de", ("Bereit · 771 Kameras", "760/771 abgeschlossen")),
])
async def test_a_panorama_is_one_camera(panel: Path, monkeypatch, language: str, expected: tuple[str, str]) -> None:
    use_language(monkeypatch, language)
    directory, document = _project(panel, _FINISHED)
    _with_sources(directory, document, "panorama_360", ("video", "equirectangular", panel / "gone.mp4"))
    _image_list(directory, _faces(771))
    _model(directory, 760, 4541)  # some panoramas are aligned with only a part of their faces
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        assert _texts() == expected
        assert _steps()[1]["bar"] == (1.0, "100%") and _steps()[1]["complete"]
        assert _status_label(1)._style.get("text-transform") == "none"  # not "771 Cameras"
        assert "text-amber-4" not in _status_label(2).classes


@pytest.mark.anyio
async def test_photos_are_counted_at_once_and_again_when_some_are_added(panel: Path, monkeypatch) -> None:
    folder = _photos(panel / "photos", 3)
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    directory, document = _project(panel, NEW)
    _with_sources(directory, document, "camera", ("photos", "perspective", folder))
    assert await _rendered(directory, monkeypatch) == ("Ready · 3 cameras", "not started")
    _photos(folder, 4)
    os.utime(folder, (time.time() + 5,) * 2)
    assert (await _rendered(directory, monkeypatch))[0] == "Ready · 4 cameras"


@pytest.mark.anyio
@pytest.mark.parametrize("language, expected", [("en", "Ready · 1 camera"), ("de", "Bereit · 1 Kamera")])
async def test_drone_photos_of_a_project_without_recordings(panel: Path, monkeypatch, language: str, expected: str) -> None:
    use_language(monkeypatch, language)
    directory, document = _project(panel, NEW)
    document["acquisition"] = {"type": "drone_gps", "sources": {"image_directory": str(_photos(panel / "one", 1))}}
    _save(directory, document)
    assert (await _rendered(directory, monkeypatch))[0] == expected


@pytest.mark.anyio
@pytest.mark.parametrize("language, before, after", [
    ("en", "Ready · approx. 3 cameras", "Ready · 5 cameras"), ("de", "Bereit · ca. 3 Kameras", "Bereit · 5 Kameras")])
async def test_video_is_an_estimate_until_it_is_prepared(panel: Path, monkeypatch, language, before, after) -> None:
    use_language(monkeypatch, language)
    directory, document = _project(panel, NEW)
    _with_sources(directory, document, "camera", ("video", "perspective", _video(panel / "clip.mp4", 3)))
    assert (await _rendered(directory, monkeypatch))[0] == before
    _image_list(directory, [f"frame_{index:06d}.jpg" for index in range(5)])
    assert (await _rendered(directory, monkeypatch))[0] == after


@pytest.mark.anyio
async def test_several_recordings_are_added_up(panel: Path, monkeypatch) -> None:
    directory, document = _project(panel, NEW)
    _with_sources(directory, document, "panorama_360", ("video", "equirectangular", _video(panel / "clip.mp4", 3)),
                  ("photos", "perspective", _photos(panel / "photos", 4)))
    assert (await _rendered(directory, monkeypatch))[0] == "Ready · approx. 10 cameras"  # 6 at 0.5 s + 4

    _save(directory, {**document, "workflow": dict(_FINISHED)})
    _image_list(directory, [f"{face}/video_01_{index:06d}.jpg" for face in FACES for index in range(7)]
                + [f"photos_02/photos_02_IMG_{index:04d}.jpg" for index in range(4)])
    _model(directory, 10, 45)
    assert await _rendered(directory, monkeypatch) == ("Ready · 11 cameras", "10/11 completed")


@pytest.mark.anyio
async def test_an_unreadable_source_gives_no_number(panel: Path, monkeypatch) -> None:
    directory, document = _project(panel, NEW)
    _with_sources(directory, document, "camera", ("photos", "perspective", _photos(panel / "photos", 4)),
                  ("video", "perspective", panel / "gone.mp4"))
    assert await _rendered(directory, monkeypatch) == ("ready", "not started")


@pytest.mark.anyio
@pytest.mark.parametrize("language, aligned, text", [
    ("en", 799, "799/1,000 completed"), ("de", 799, "799/1’000 abgeschlossen"), ("en", 800, "800/1,000 completed")])
async def test_far_fewer_aligned_cameras_are_marked(panel: Path, monkeypatch, language, aligned: int, text: str) -> None:
    use_language(monkeypatch, language)
    directory, document = _project(panel, _FINISHED)
    _with_sources(directory, document, "camera", ("photos", "perspective", panel / "gone"))
    _image_list(directory, [f"{index}.jpg" for index in range(1000)])
    _model(directory, None, aligned)  # model of an older COLMAP without frames
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        assert _texts()[1] == text
        assert ("text-amber-4" in _status_label(2).classes) == (aligned < 800)


@pytest.mark.anyio
@pytest.mark.parametrize("language, mode, stations, expected", [
    ("en", "static", 12, "Ready · 12 stations"), ("de", "static", 12, "Bereit · 12 Stationen"),
    ("en", "static", 1, "Ready · 1 station"), ("de", "static", 1, "Bereit · 1 Station"),
    ("en", "slam", 1, "ready"), ("en", None, 0, "ready")])
async def test_scan_shows_stations_and_never_cameras(panel: Path, monkeypatch, language, mode, stations, expected) -> None:
    use_language(monkeypatch, language)
    directory, document = _project(panel, {**_FINISHED, "alignment": "skipped", "dense_cloud": "skipped"})
    document["acquisition"] = {"type": "scan", "scan": {"files": ["scan.e57"]}}
    _save(directory, document)
    if mode:
        _write_json(directory / "scan_inspection.json", {"mode": mode, "stations": [{"index": i} for i in range(stations)]})
    _image_list(directory, _faces(9))  # virtual views of the scan
    assert await _rendered(directory, monkeypatch) == (expected, i18n.t("home.status.completed"))  # classification


@pytest.mark.anyio
async def test_old_projects_without_the_numbers_look_as_before(panel: Path, monkeypatch) -> None:
    directory, document = _project(panel, _FINISHED)
    _with_sources(directory, document, "panorama_360", ("photos", "equirectangular", _photos(panel / "photos", 4)))
    assert await _rendered(directory, monkeypatch) == ("ready", "completed")
    _image_list(directory, [])
    model = _model(directory, None, 24)  # faces, not cameras
    assert await _rendered(directory, monkeypatch) == ("ready", "completed")
    _image_list(directory, _faces(4))
    assert (await _rendered(directory, monkeypatch))[1] == "completed"
    (model / "frames.bin").write_bytes(b"cut")
    assert (await _rendered(directory, monkeypatch))[1] == "completed"


@pytest.mark.anyio
async def test_a_new_run_never_shows_the_numbers_of_the_old_one(panel: Path, monkeypatch) -> None:
    directory, document = _project(panel, _RUNNING, processing=_fresh_run())
    _with_sources(directory, document, "camera", ("video", "perspective", _video(panel / "clip.mp4", 3)))
    _image_list(directory, ["a.jpg", "b.jpg"], age=1000)
    _model(directory, 2, 2, age=900)
    progress = directory / "reports" / "progress.json"
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        assert _texts() == ("Running · approx. 3 cameras", "queued")

        _image_list(directory, ["a.jpg", "b.jpg", "c.jpg", "d.jpg"], age=500)
        _write_json(progress, _prepare_progress("done", 100))
        _refresh()
        assert _texts() == ("Completed · 4 cameras", "running")

        # The search for control points runs before the new model replaces the old one.
        control = _prepare_progress("done", 100)
        control["stage_key"] = "control_points"
        control["stages"].append({"key": "control_points", "status": "running", "percent": 1.0, "expected_seconds": 9})
        _write_json(progress, control)
        _write_json(directory / "products" / "alignment_new" / "started", "")
        _refresh()
        assert _steps()[1]["complete"] and _texts() == ("Completed · 4 cameras", "completed")

        _model(directory, 3, 3, age=100)  # published
        _refresh()
        assert _texts() == ("Completed · 4 cameras", "3/4 completed")


def test_large_files_are_read_only_when_they_change(tmp_path: Path, monkeypatch) -> None:
    project = {"acquisition": {"type": "camera"}}
    _image_list(tmp_path, ["a.jpg", "b.jpg"])
    _model(tmp_path, 1, 1, age=50)
    reads = []
    original = workflow_display._first_number
    monkeypatch.setattr(workflow_display, "_first_number", lambda path: reads.append(path) or original(path))
    assert [workflow_display.aligned_cameras(project, tmp_path) for _ in range(3)] == [(1, 2)] * 3
    assert len(reads) == 1
    _model(tmp_path, 2, 2)
    assert workflow_display.aligned_cameras(project, tmp_path) == (2, 2) and len(reads) == 2
