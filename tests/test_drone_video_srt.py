# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DJI telemetry import, from source selection to the GPS reader used by COLMAP."""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

import pytest
from PIL import ExifTags, Image

from samcloud.acquisition.panorama import validate_capture_configuration
from samcloud.acquisition.preflight import probe_sources
from samcloud.acquisition.video import (
    CaptureValidationError, effective_image_directory, parse_dji_srt,
    prepare_camera_video_frames, srt_record_for_time, write_gps_exif,
)
from samcloud.core.project_manager import ProjectManager
from samcloud.engine import pipeline
from samcloud.engine.extract_gps import read_gps
from test_video_import import write_video


def cue(index: int, start_ms: int, end_ms: int, fields: str) -> str:
    def stamp(ms: int) -> str:
        return f"00:00:{ms // 1000:02},{ms % 1000:03}"

    return (f'{index}\n{stamp(start_ms)} --> {stamp(end_ms)}\n<font size="28">FrameCnt: {index}, DiffTime: 20ms\n'
            f'2026-11-29 11:23:24.734\n{fields}</font>\n\n')


def test_parse_and_match_only_valid_fixes(tmp_path: Path) -> None:
    sidecar = tmp_path / "clip.SRT"
    sidecar.write_text(
        cue(1, 0, 20, "[focal_len: 24] [latitude: 47.125] [longitude: 8] [rel_alt: 6.5 abs_alt: 306.985]")
        + cue(2, 20, 40, "[LATITUDE: -47] [LONGITUDE: -8.9] [altitude: -4.5]")
        + cue(3, 40, 60, "[latitude: 0.0] [longitude: 0.0] [altitude: 500]")
        + cue(4, 60, 80, "GPS( -9.2, 48.1, 110 )")
        + cue(5, 80, 100, "[rel_alt: 4.5]"), encoding="utf-8-sig",
    )
    records = parse_dji_srt(sidecar)
    assert [r.frame_count for r in records] == [1, 2, 4]
    assert records[0].datetime == datetime(2026, 11, 29, 11, 23, 24, 734000)
    assert (records[0].abs_alt, records[0].rel_alt, records[0].focal_len) == pytest.approx((306.985, 6.5, 24))
    assert records[1].abs_alt == pytest.approx(-4.5)
    assert (records[2].lat, records[2].lon, records[2].abs_alt) == pytest.approx((48.1, -9.2, 110))
    assert srt_record_for_time(records, 0.016) == records[1]
    assert srt_record_for_time(records, 0.04) is None
    assert srt_record_for_time(records, 0.061) == records[2]
    assert srt_record_for_time(records, 1.0) is None


@pytest.mark.parametrize("lat,lon,alt", [(47.199939, 8.941976, 306.985), (-47.199939, -8.941976, -12.345)])
def test_gps_round_trip(tmp_path: Path, lat: float, lon: float, alt: float) -> None:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (32, 24)).save(path)
    write_gps_exif(path, lat, lon, alt, datetime(2026, 11, 29, 11, 23, 24), focal_len=24)
    result = read_gps(path)
    assert result[:2] == pytest.approx((lat, lon), abs=1e-6)
    assert result[2] == pytest.approx(alt, abs=0.01)
    with Image.open(path) as image:
        exif = image.getexif()
        assert exif[ExifTags.Base.Make] == "DJI"
        details = exif.get_ifd(ExifTags.IFD.Exif)
        assert details[ExifTags.Base.DateTimeOriginal] == "2026:11:29 11:23:24"
        assert float(details[ExifTags.Base.FocalLength]) == pytest.approx(24)
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        assert gps[ExifTags.GPS.GPSAltitudeRef] == bytes([int(alt < 0)])


@pytest.mark.parametrize("multiple", [False, True])
def test_drone_project_prepares_its_gps_frames(tmp_path: Path, multiple: bool, capsys: pytest.CaptureFixture) -> None:
    folder = tmp_path / "flights"
    clips = [write_video(folder / "first.MP4", 20, sharp=(3, 15))]
    if multiple:
        clips.append(write_video(folder / "second.mp4", 20, sharp=(3, 15)))
    (folder / "first.LRF").write_bytes(b"unused proxy")
    for index, clip in enumerate(clips):
        clip.with_suffix(".SrT").write_text(
            cue(1, 0, 300, f"GPS(8,47,{310 + 0.01 * index})")
            + cue(2, 300, 1000, f"GPS(8,{48 + index},310)")
            + cue(3, 1000, 2000, "GPS(0,0,310)"), encoding="utf-8",
        )
    source = str(folder if multiple else clips[0])
    assert not probe_sources("drone_gps", video_path=source).invalid_srt_video
    validate_capture_configuration("drone_gps", video_path=source, check_paths=True)
    manager = ProjectManager(tmp_path / "projects")
    project_dir = manager.create_project("Flight", capture_type="drone_gps", video_path=source)
    project = manager.load(project_dir)
    frames = effective_image_directory(project_dir, project)
    interval = project["acquisition"]["video"]["frame_interval_seconds"]
    assert interval == pytest.approx(1)
    args = argparse.Namespace(images=str(frames), capture_type="drone_gps", video=source, frame_interval=interval)
    assert pipeline.resolve_input_images(args, project_dir / "products", argparse.ArgumentParser()) == (
        frames, False, None,
    )
    manifest = json.loads((frames.parent / "video_frames_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dropped_no_gps_count"] == len(clips)
    assert len(manifest["frames"]) == len(list(frames.glob("*.jpg"))) == len(clips)
    assert len({entry["frame"] for entry in manifest["frames"]}) == len(clips)
    for index, (entry, stats) in enumerate(zip(manifest["frames"], manifest["altitude_ranges"], strict=True)):
        assert Path(entry["source_path"]) == Path(stats["source_path"]) == clips[index]
        assert entry["time_seconds"] == pytest.approx(0.3, abs=0.01)
        assert read_gps(frames / entry["frame"]) == pytest.approx((48 + index, 8, 310))
        assert stats["min_altitude_m"] == pytest.approx(310)
        assert stats["max_altitude_m"] == pytest.approx(310 + 0.01 * index)
        assert stats["warning"] == ("SRT-Höhe konstant, Höhe nur grob" if index == 0 else "")
    assert capsys.readouterr().out.count("SRT-Höhe konstant, Höhe nur grob") == 1


def test_all_sidecars_checked_before_extraction(tmp_path: Path) -> None:
    folder = tmp_path / "clips"
    good = write_video(folder / "a.mp4", 20)
    bad = write_video(folder / "b.mp4", 20)
    good.with_suffix(".srt").write_text(cue(1, 0, 2000, "GPS(8,47,310)"))
    frames = tmp_path / "frames"
    for fields, error in [(None, "SRT-Datei fehlt"), ("GPS(0,0,0)", "Keine gültigen GPS-Daten"),
                          ("[latitude: 47] [longitude: 8] [rel_alt: 10]", "Keine gültigen GPS-Daten")]:
        if fields:
            bad.with_suffix(".srt").write_text(cue(1, 0, 2000, fields))
        with pytest.raises(CaptureValidationError, match=error):
            prepare_camera_video_frames(str(folder), frames, 1, capture_type="drone_gps")
        assert not frames.exists()
        assert probe_sources("drone_gps", video_path=str(folder)).invalid_srt_video == bad.name


def test_no_sampled_fix_writes_count_and_stops(tmp_path: Path) -> None:
    clip = write_video(tmp_path / "clip.mp4", 20, sharp=(3, 15))
    clip.with_suffix(".srt").write_text(cue(1, 0, 20, "GPS(8,47,310)"))
    frames = tmp_path / "frames"
    with pytest.raises(CaptureValidationError, match="Keine Videobilder"):
        prepare_camera_video_frames(str(clip), frames, 1, capture_type="drone_gps")
    manifest = json.loads((tmp_path / "video_frames_manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames"] == [] and manifest["dropped_no_gps_count"] == 2
    assert list(frames.glob("*.jpg")) == []


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_create_form_uses_only_selected_drone_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nicegui import ui
    from nicegui.testing.user_interaction import UserInteraction
    from samcloud.app.components import preflight
    from samcloud.app.state import state
    from test_apriltag_gui import _element, _page_user, _projects_route

    monkeypatch.setattr(preflight, "DEBOUNCE_SECONDS", 0.05)
    clip = write_video(tmp_path / "flight.mp4", 20)
    clip.with_suffix(".srt").write_text(cue(1, 0, 2000, "GPS(8,47,310)"))
    created = {}

    def capture_project(self, name, image_directory, **kwargs):
        created.update(image_directory=image_directory, **kwargs)
        raise ValueError("Captured project settings")

    monkeypatch.setattr(type(state.projects), "create_project", capture_project)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        with user:
            _element(user, "image-directory-input").value = str(tmp_path)
            mode = next(e for e in user.find(kind=ui.toggle).elements if "photos" in e.options)
            mode.value = "video"
        await user.should_see(marker="frame-interval-input")
        await user.should_not_see(marker="image-directory-input")
        with user:
            _element(user, "camera-video-input").value = str(clip)
            _element(user, "frame-interval-input").value = 0.5
        await user.should_see("4 images, about ", retries=20)
        with user:
            create = max(user.find("Create project", kind=ui.button).elements, key=lambda e: e.id)
        UserInteraction(user, {create}, "Create project").click()
        await asyncio.sleep(0.1)
        assert created["capture_type"] == "drone_gps" and not created["rtk_enabled"]
        assert created["video_path"] == str(clip) and created["image_directory"] == ""
        assert created["frame_interval_seconds"] == pytest.approx(0.5)
        with user:
            mode.value = "photos"
        await user.should_not_see(marker="camera-video-input")
        await user.should_not_see(marker="frame-interval-input")
        assert _element(user, "image-directory-input").value == str(tmp_path)
