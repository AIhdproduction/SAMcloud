# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Several videos and photo folders in one project: list, preparation, matching, checks and form."""

from __future__ import annotations

import asyncio
import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest
from PIL import Image

from samcloud.acquisition import recordings as rec
from samcloud.acquisition.video import effective_image_directory
from samcloud.app.components import preflight as panel
from samcloud.app.processing import ProcessingManager
from samcloud.app.state import state as app_state
from samcloud.classification.custom import PROJECT_CLASSES_RELATIVE
from samcloud.colmap import capture_sources as cs
from samcloud.colmap.alignment import mapper_command
from samcloud.colmap.gravity import _frame_pose_arrays, align_sparse_model
from samcloud.core.project_manager import ProjectManager
from samcloud.engine import pipeline
from samcloud.viewer import cameras as viewer_cameras
from test_apriltag_gui import _element, _page_user, _projects_route
from test_video_import import write_video


def _photo(path: Path, width: int = 64, height: int = 48, focal: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if focal:
        exif.get_ifd(0x8769)[0x920A] = focal
    Image.new("RGB", (width, height), (90, 120, 60)).save(path, exif=exif)
    return path


def _item(kind: str, path: Path, projection: str = "auto") -> dict:
    return {"type": kind, "path": str(path), "projection": projection}


@pytest.fixture
def mixed(tmp_path: Path) -> list[dict]:
    """One video (3 frames at 1 s) and one photo folder with repeating names and another resolution."""
    clip = write_video(tmp_path / "clip.mp4", 25, width=64, height=48)
    _photo(tmp_path / "photos" / "IMG_1.jpg", 120, 90)
    _photo(tmp_path / "photos" / "day2" / "IMG_1.jpg", 120, 90)
    _photo(tmp_path / "photos" / "IMG_1.png", 90, 120)
    return [_item("video", clip), _item("photos", tmp_path / "photos")]


# ------------------------------------------------------------------------------- list and project data


def test_source_list_is_completed_with_count_and_resolution(mixed: list[dict]) -> None:
    video, photos = rec.check_recordings("camera", mixed, 1.0)
    assert (video["id"], video["count"], video["width"], video["height"], video["projection"]) == ("video_01", 3, 64, 48, "perspective")
    assert (photos["id"], photos["type"], photos["count"]) == ("photos_02", "photos", 3)


def test_source_list_validation_names_the_problem(tmp_path: Path, mixed: list[dict]) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "x.jpg").write_bytes(b"no image")
    video = mixed[0]
    for capture, items, key in (
        ("camera", [], "empty"),
        ("drone_gps", mixed, "drone"),
        ("camera", [video, _item("photos", Path(""))], "not_found"),
        ("camera", [video, {"type": "photos", "path": " "}], "path_missing"),
        ("camera", [video, {"type": "scan", "path": "x"}], "type"),
        ("camera", [video, video], "duplicate"),
        ("camera", [video, _item("photos", tmp_path / "nowhere")], "not_found"),
        ("camera", [video, _item("photos", empty)], "no_files"),
        ("camera", [video, _item("photos", tmp_path / "bad")], "unreadable"),
        ("panorama_360", mixed, "no_panorama"),
        ("panorama_360", [{**video, "projection": "equirectangular"}], "not_2to1"),
    ):
        if key == "not_found" and items[1]["path"] == ".":
            continue
        with pytest.raises(rec.RecordingError) as error:
            rec.check_recordings(capture, items, 1.0)
        assert error.value.key == key
    with pytest.raises(rec.RecordingError, match="interval"):
        rec.check_recordings("camera", mixed, 0)


def test_360_project_detects_normal_and_panorama_sources(tmp_path: Path, mixed: list[dict]) -> None:
    _photo(tmp_path / "pano" / "p.jpg", 128, 64)
    checked = rec.check_recordings("panorama_360", [*mixed, _item("photos", tmp_path / "pano")], 1.0)
    assert [item["projection"] for item in checked] == ["perspective", "perspective", "equirectangular"]
    phone = rec.check_recordings(
        "panorama_360", [_item("photos", tmp_path / "pano"), _item("video", Path(mixed[0]["path"]), "perspective")], 1.0)
    assert phone[1]["projection"] == "perspective"


@pytest.mark.parametrize("projection", ["auto", "equirectangular"])
def test_360_folder_with_other_files_is_named(tmp_path: Path, projection: str) -> None:
    folder = tmp_path / "pano"
    _photo(folder / "a.jpg", 128, 64)
    _photo(folder / "b.jpg", 256, 128)
    item = _item("photos", folder, projection)
    assert rec.check_recordings("panorama_360", [item], 1.0)[0]["width"] == 256  # full resolution of the largest one
    _photo(folder / "plan.png", 64, 48)  # not read by the 360 preparation: named, does not block
    found = rec.check_recordings("panorama_360", [item], 1.0)[0]
    assert (found["projection"], found["count"]) == ("equirectangular", 2)
    assert found["unused"] == {"count": 1, "example": "plan.png"}
    row = {**found, "registered": 2, "images": 2, "elsewhere": 0, "status": "ok", "adopted": True}
    assert cs.messages({"sources": [row], "parts": 1}) == [("unused", {"name": "pano", "count": 1, "example": "plan.png"})]
    _photo(folder / "d.jpg", 64, 48)
    with pytest.raises(rec.RecordingError, match="2 files are 360 degree .* 1 are not, for example d.jpg") as error:
        rec.check_recordings("panorama_360", [item], 1.0)
    assert error.value.key == "mixed"


def test_360_video_folder_ignores_other_containers_and_png_only_is_refused(tmp_path: Path) -> None:
    write_video(tmp_path / "tour" / "a.mp4", 25, width=128, height=64)
    (tmp_path / "tour" / "b.avi").write_bytes(b"other container")
    found = rec.check_recordings("panorama_360", [_item("video", tmp_path / "tour")], 1.0)[0]
    assert (found["projection"], found["count"], found["unused"]["example"]) == ("equirectangular", 3, "b.avi")
    _photo(tmp_path / "png" / "a.png", 128, 64)
    with pytest.raises(rec.RecordingError) as error:
        rec.check_recordings("panorama_360", [_item("photos", tmp_path / "png")], 1.0)
    assert error.value.key == "panorama_format"


@pytest.mark.parametrize(("acquisition", "expected"), [
    ({"type": "camera", "sources": {"image_directory": "a"}}, [("photos", "perspective", "a")]),
    ({"type": "camera", "sources": {"video_path": "a.mp4"}}, [("video", "perspective", "a.mp4")]),
    ({"type": "drone_gps", "sources": {"image_directory": "a"}}, [("photos", "perspective", "a")]),
    ({"type": "panorama_360", "sources": {"panorama_video_path": "v.mp4", "panorama_image_directory": "p"}},
     [("photos", "equirectangular", "p"), ("video", "equirectangular", "v.mp4")]),
])
def test_old_projects_load_as_a_list_and_stay_single(acquisition: dict, expected: list) -> None:
    project = {"acquisition": acquisition, "paths": {}}
    before = copy.deepcopy(project)
    assert [(i["type"], i["projection"], i["path"]) for i in rec.project_recordings(project)] == expected
    assert not rec.is_combined(project) and project == before


# --------------------------------------------------------------------------------- preparation, features


def test_image_names_of_two_sources_do_not_collide(tmp_path: Path, mixed: list[dict]) -> None:
    second = _photo(tmp_path / "more" / "IMG_1.jpg", 120, 90).parent
    root, manifest = rec.prepare_recordings(
        [*mixed, _item("photos", second)], "camera", tmp_path / "inputs", tmp_path / "products" / rec.MANIFEST_NAME, 1.0)
    names = [image["name"] for source in manifest["sources"] for image in source["images"]]
    stems = [Path(name).stem.casefold() for name in names]
    assert len(names) == 3 + 3 + 1 and len(set(stems)) == len(stems)
    assert all((root / name).is_file() for name in names)
    assert {name.split("/")[0] for name in names} == {"video_01", "photos_02", "photos_03"}
    # full resolution of every source, originals untouched
    assert {(i["width"], i["height"]) for i in manifest["sources"][1]["images"]} == {(120, 90), (90, 120)}
    assert (tmp_path / "photos" / "IMG_1.jpg").is_file()
    assert rec.load_manifest(tmp_path / "products") == manifest


def test_each_source_resolution_and_lens_has_its_own_camera_group(tmp_path: Path, mixed: list[dict]) -> None:
    _photo(tmp_path / "photos" / "tele.jpg", 120, 90, focal=9.0)
    root, manifest = rec.prepare_recordings(mixed, "camera", tmp_path / "inputs", tmp_path / rec.MANIFEST_NAME, 1.0)
    groups = cs.recording_camera_groups(manifest, root)
    video = {groups[i["name"]] for i in manifest["sources"][0]["images"]}
    photos = {(i["width"], "tele" in i["name"]): groups[i["name"]] for i in manifest["sources"][1]["images"]}
    assert len(video) == 1
    assert len(set(photos.values())) == 3 and not video & set(photos.values())  # landscape, portrait, tele lens


def test_360_faces_and_normal_photos_share_one_image_root(tmp_path: Path) -> None:
    for name in ("a", "b"):
        _photo(tmp_path / "pano" / f"{name}.jpg", 128, 64)
    _photo(tmp_path / "wide" / "c.jpg", 256, 128)
    _photo(tmp_path / "photos" / "x.jpg")
    items = [_item("photos", tmp_path / "pano"), _item("photos", tmp_path / "photos"), _item("photos", tmp_path / "wide")]
    root, manifest = rec.prepare_recordings(items, "panorama_360", tmp_path / "inputs", tmp_path / rec.MANIFEST_NAME, 1.0)
    pano, photos, wide = manifest["sources"]
    assert root.name == "cubemap" and manifest["face_size"] == 64  # native for the widest panorama
    assert len(pano["images"]) == 12 and len(wide["images"]) == 6 and len(rec.image_units(pano)) == 2
    assert photos["images"][0]["name"] == "photos_02/photos_02_x.jpg"
    assert all((root / i["name"]).is_file() for s in manifest["sources"] for i in s["images"])
    assert set(cs.recording_camera_groups(manifest, root)) == {"photos_02/photos_02_x.jpg"}  # faces keep the rig cameras


def test_combined_360_video_reports_its_analysis_and_names_the_video_of_every_panorama(tmp_path: Path) -> None:
    from samcloud.colmap import loops

    clip = write_video(tmp_path / "tour.mp4", 25, width=128, height=64)
    _photo(tmp_path / "stations" / "a.jpg", 128, 64)
    calls: list[tuple[float, int, str]] = []
    rec.prepare_recordings([_item("video", clip), _item("photos", tmp_path / "stations")], "panorama_360", tmp_path / "inputs",
                           tmp_path / rec.MANIFEST_NAME, 1.0, progress_callback=lambda *call: calls.append(call))
    done = [call[0] for call in calls]
    assert calls[0][2].startswith("Video analysis") and done == sorted(done) and done[-1] == calls[-1][1]
    analysis = [call for call in calls if call[2].startswith("Video analysis")]
    assert calls[-1][1] == 3 * 5 + 2 and analysis[-1][0] == 3 * 2
    tracks = loops.video_tracks(tmp_path / "inputs" / "panorama_manifest.json")
    assert len(tracks) == 1 and len(tracks[0]) >= 3  # the photo station belongs to no video


def test_matching_pairs_link_neighbours_and_all_sources() -> None:
    sources = [{"images": [{"name": f"{s}/{i:04d}.jpg"} for i in range(n)]} for s, n in (("video", 3000), ("photos", 400))]
    pairs = cs.matching_pairs(sources)
    assert len(pairs) == len(set(pairs)) and all(a < b for a, b in pairs)
    assert len(pairs) < 2000 * 2000 // 2 * 1.2
    assert {("video/0100.jpg", f"video/{100 + k:04d}.jpg") for k in range(1, 11)} <= set(pairs)
    linked = {name for pair in pairs if pair[0][0] != pair[1][0] for name in pair}
    assert linked == {i["name"] for s in sources for i in s["images"]}  # every image has a partner in the other source


# --------------------------------------------------------------------------------------- pipeline command


def _command(project: dict, directory: Path) -> list[str]:
    return ProcessingManager.__new__(ProcessingManager)._pipeline_command(directory, project, "none")


def test_only_combined_projects_get_recording_arguments(tmp_path: Path, mixed: list[dict]) -> None:
    manager = ProjectManager(tmp_path / "projects")
    single = manager.create_project("single", capture_type="camera", recordings=mixed[:1], frame_interval_seconds=1.0)
    legacy = manager.create_project("legacy", capture_type="camera", video_path=mixed[0]["path"], frame_interval_seconds=1.0)
    first, second = (_command(manager.load(path), path) for path in (single, legacy))
    assert "--recording" not in first
    assert [a.replace("single", "legacy") for a in first] == second

    both = manager.create_project("both", capture_type="camera", recordings=mixed, frame_interval_seconds=1.0)
    project = manager.load(both)
    command = _command(project, both)
    values = [command[i + 1] for i, value in enumerate(command) if value == "--recording"]
    assert [rec.parse_recording_argument(value)["path"] for value in values] == [item["path"] for item in mixed]
    assert "--video" not in command
    assert command[command.index("--images") + 1] == str(both / "inputs" / "combined") == str(effective_image_directory(both, project))


def test_dense_size_follows_the_largest_source(tmp_path: Path) -> None:
    images = lambda n, w, h: [{"name": str(i), "width": w, "height": h} for i in range(n)]  # noqa: E731
    (tmp_path / rec.MANIFEST_NAME).write_text(json.dumps({"sources": [
        {"images": images(3, 1920, 1080)}, {"images": images(2, 5000, 3750)}]}), encoding="utf-8")
    (tmp_path / "image_list.txt").write_text("0\n", encoding="utf-8")
    size, _reason = pipeline._dense_size_from_inputs({"max_image_size": "auto"}, tmp_path, tmp_path)
    assert size == 2800  # 0.55 x 5000, rounded, not 2000 for the video


def test_large_combined_projects_match_selected_pairs(
    tmp_path: Path, mixed: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ProjectManager(tmp_path / "projects")
    directory = manager.create_project("both", capture_type="camera", recordings=mixed, frame_interval_seconds=1.0)
    command = ProcessingManager.__new__(ProcessingManager)._pipeline_command(directory, manager.load(directory), "none")
    found: list[list[str]] = []

    def run(arguments, **_kwargs):
        if "matches_importer" in arguments:
            found.append([str(value) for value in arguments])
            raise SystemExit("stop")

    monkeypatch.setattr(cs, "EXHAUSTIVE_MAX_IMAGES", 5)  # the project has 6 images
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _value: "colmap")
    monkeypatch.setattr(pipeline, "extract_features_by_group", lambda *_args, **_kwargs: {0: 3, 1: 3})
    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr("sys.argv", [str(value) for value in command[command.index("-m") + 1:]]
                        if "-m" in command else [str(value) for value in command[2:]])
    with pytest.raises(SystemExit, match="stop"):
        pipeline.main()
    arguments, = found
    assert arguments[arguments.index("--match_type") + 1] == "pairs" and "--FeatureMatching.rig_verification" not in arguments
    pairs = [line.split() for line in Path(arguments[arguments.index("--match_list_path") + 1]).read_text().splitlines()]
    names = set((directory / "products" / "image_list.txt").read_text(encoding="utf-8").split())
    assert len(names) == 6 and {name for pair in pairs for name in pair} == names


# ----------------------------------------------------------------------------------- check of the result


def _model(path: Path, images: list[str], points: int = 40) -> Path:
    """Small valid COLMAP model that sees every point in every image."""
    synthetic = pycolmap.SyntheticDatasetOptions()
    synthetic.num_rigs, synthetic.num_cameras_per_rig = len(images), 1
    synthetic.num_frames_per_rig, synthetic.num_points3D = 1, points
    model = pycolmap.synthesize_dataset(synthetic)
    for image_id, name in zip(sorted(model.images), images):
        model.images[image_id].name = name
    path.mkdir(parents=True)
    model.write(path)
    return path


def _manifest(video: int, photos: int) -> dict:
    return {"sources": [
        {"id": "video_01", "type": "video", "projection": "perspective", "path": "D:/x/clip.mp4", "width": 64, "height": 48,
         "images": [{"name": f"video_01/v{i}.jpg", "width": 64, "height": 48} for i in range(video)]},
        {"id": "photos_02", "type": "photos", "projection": "perspective", "path": "D:/x/photos", "width": 64, "height": 48,
         "images": [{"name": f"photos_02/p{i}.jpg", "width": 64, "height": 48} for i in range(photos)]}]}


def test_source_that_is_not_aligned_is_named_and_taken_out(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    sparse = tmp_path / "sparse"
    _model(sparse / "0", [f"video_01/v{i}.jpg" for i in range(6)] + ["photos_02/p0.jpg"])
    _model(sparse / "1", [f"photos_02/p{i}.jpg" for i in range(1, 5)])
    model, usable = pipeline._check_recordings_aligned(sparse, sparse / "0", _manifest(6, 8), tmp_path / "reports")
    report = cs.load_report(tmp_path)
    video, photos = report["sources"]
    assert (video["registered"], video["images"], video["status"]) == (6, 6, "ok")
    assert (photos["registered"], photos["images"], photos["elsewhere"], photos["adopted"]) == (1, 8, 4, False)
    assert model.name == "0_accepted" and usable == 6
    kept = pycolmap.Reconstruction(model)
    assert {kept.image(i).name.split("/")[0] for i in kept.reg_image_ids()} == {"video_01"}
    output = capsys.readouterr().out
    assert "Recording 'photos' does not fit the others: only 1 of 8 images" in output and "NOT part of the point cloud" in output
    assert "2 separate parts" in output


def test_complete_sources_keep_the_model_and_partial_ones_are_reported(tmp_path: Path) -> None:
    sparse = tmp_path / "sparse"
    _model(sparse / "0", [f"video_01/v{i}.jpg" for i in range(6)] + [f"photos_02/p{i}.jpg" for i in range(4)])
    model, usable = pipeline._check_recordings_aligned(sparse, sparse / "0", _manifest(6, 8), tmp_path / "reports")
    report = cs.load_report(tmp_path)
    assert model == sparse / "0" and usable == 14
    assert cs.messages(report) == [("partial", {"name": "photos", "registered": 4, "images": 8})]


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_the_reason_of_a_failed_alignment_is_shown_beside_the_valid_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.app.components import recordings_editor
    from samcloud.engine import alignment_switch

    names = [f"video_01/v{i}.jpg" for i in range(6)] + [f"photos_02/p{i}.jpg" for i in range(8)]
    _model(tmp_path / "valid" / "0", names)
    pipeline._check_recordings_aligned(tmp_path / "valid", tmp_path / "valid" / "0", _manifest(6, 8), tmp_path / "reports")
    valid = (tmp_path / "reports" / "capture_sources.json").read_bytes()
    staging = alignment_switch.start(tmp_path / "products")
    _model(staging / "sparse" / "0", ["video_01/v0.jpg", "photos_02/p0.jpg"])
    with pytest.raises(SystemExit):
        pipeline._check_recordings_aligned(staging / "sparse", staging / "sparse" / "0", _manifest(6, 8), staging / "reports")
    assert (tmp_path / "reports" / "capture_sources.json").read_bytes() == valid
    async with _page_user("/report", lambda: recordings_editor.render_recordings_report(tmp_path), None, monkeypatch) as user:
        await user.should_see("New alignment (not finished or failed, not in use yet)")
        await user.should_see("1/6 (")
        await user.should_see("does not fit")
        await user.should_see("Aligned recordings")
        await user.should_see("6/6 (")


def test_the_model_before_a_repair_is_no_other_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.engine import pipeline

    for name in ("0", "0_repaired", "1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "images.bin").write_bytes(b"x")
    others = []

    class Stop(Exception):
        pass

    def report(_manifest, _model, found):
        others.append([path.name for path in found])
        raise Stop

    monkeypatch.setattr(pipeline.capture_sources, "registration_report", report)
    for model in ("0_repaired", "0"):
        with pytest.raises(Stop):
            pipeline._check_recordings_aligned(tmp_path, tmp_path / model, {}, tmp_path)
    assert others == [["1"], ["1"]]


def test_run_stops_when_no_source_is_aligned(tmp_path: Path) -> None:
    _model(tmp_path / "sparse" / "0", ["video_01/v0.jpg", "photos_02/p0.jpg"])
    with pytest.raises(SystemExit, match="No recording could be aligned"):
        pipeline._check_recordings_aligned(tmp_path / "sparse", tmp_path / "sparse" / "0", _manifest(9, 9), tmp_path / "reports")


def test_every_message_has_a_translation(german_ui: None) -> None:
    from samcloud.app.components.recordings_editor import report_lines

    rows = [{"id": "a", "type": "photos", "path": "D:/x/photos", "registered": 1, "images": 8, "elsewhere": e, "status": s,
             "adopted": s in ("ok", "partial")} for s, e in
            (("not_aligned", 0), ("not_aligned", 3), ("layered", 0), ("partial", 0), ("ok", 0), ("ok", 0))]
    rows[-2]["unused"] = {"count": 1, "example": "plan.png"}
    rows[-1]["sharpness"] = {"measured": False, "layered": False, "patches": 4}
    lines, notes = report_lines({"sources": rows, "parts": 2})
    assert lines[0] == (False, "Fotos photos: 1/8") and len(notes) == 7
    assert "passt nicht zu den anderen Aufnahmen" in notes[0] and "mehrere Punktlagen" in notes[2]
    assert "nicht auf doppelte Punktlagen geprüft" in notes[5]
    for language in ("de", "en"):
        protocol = (Path(cs.__file__).parents[1] / "app" / "locales" / language / "protocol.json").read_text(encoding="utf-8")
        assert all(f'"recording_note_{key}"' in protocol for key in cs.LOG_TEXT)
    assert set(cs.LOG_TEXT) == {key for key, _ in cs.messages({"sources": rows, "parts": 2})}


def _wall_cloud(path: Path, offset: float, share: float = 0.5) -> Path:
    """Four 5 x 3 m walls (4 mm noise); ``share`` of the points lies ``offset`` metres in front of the wall."""
    random = np.random.default_rng(1)
    parts = []
    for axis, position in ((0, 0.0), (0, 5.0), (1, 0.0), (1, 5.0)):
        count = 60_000
        points = np.empty((count, 3))
        points[:, axis] = position + random.normal(0, 0.002, count) + np.where(random.random(count) < share, offset, 0.0)
        points[:, 1 - axis], points[:, 2] = random.uniform(0, 5, count), random.uniform(0, 3, count)
        normals = np.zeros((count, 3))
        normals[:, axis] = 1.0
        parts.append(np.hstack([points, normals]))
    data = np.vstack(parts).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(data) + "".join(
        f"property float {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz")) + "end_header\n"
    path.write_bytes(header.encode() + data.tobytes())
    return path


@pytest.mark.parametrize("off, spread, layered", [
    (0.022, 0.0229, False),  # good photos of a real room: twice the points, walls as thin as before
    (0.022, 0.0256, True),  # the same photos moved by 2 cm
    (0.002, 0.0400, True),  # walls thicker without separate layers
])
def test_layer_verdict_needs_wider_walls(
    monkeypatch: pytest.MonkeyPatch, off: float, spread: float, layered: bool
) -> None:
    results = iter([{"multilayer_share": 0.2, "offlayer_share": 0.2, "spread_p50_m": 0.0233},
                    {"multilayer_share": 0.2, "offlayer_share": 0.2 + off, "spread_p50_m": spread}])
    monkeypatch.setattr(cs, "_read_cloud", lambda _path: (None, None))
    monkeypatch.setattr(cs, "surface_patches", lambda *_args: [None] * 18)
    monkeypatch.setattr(cs, "surface_sharpness", lambda *_args: next(results))
    assert cs.compare_sharpness(Path("a"), Path("b"), 1.0)["layered"] is layered


@pytest.mark.parametrize("pieces, layered", [(12, False), (60, True)])
def test_a_single_flat_piece_does_not_reject_a_source(monkeypatch: pytest.MonkeyPatch, pieces: int, layered: bool) -> None:
    """12 pieces: one more with several layers is chance; 60 pieces: five more are not (both 8 %)."""
    shares = iter([0.0, 1 / 12])
    monkeypatch.setattr(cs, "_read_cloud", lambda _path: (None, None))
    monkeypatch.setattr(cs, "surface_patches", lambda *_args: [None] * pieces)
    monkeypatch.setattr(cs, "surface_sharpness", lambda *_args: {"multilayer_share": next(shares), "offlayer_share": 0.0,
                                                                    "spread_p50_m": 0.02})
    assert cs.compare_sharpness(Path("a"), Path("b"), 1.0)["layered"] is layered


def test_source_with_double_point_layers_is_not_adopted(tmp_path: Path) -> None:
    clean, good, bad = (_wall_cloud(tmp_path / f"{n}.ply", offset) for n, offset in (("clean", 0), ("good", 0.001), ("bad", 0.05)))
    manifest = _manifest(6, 4)

    def check(candidate: Path) -> tuple[dict, Path | None, list[set[str]]]:
        report = {"parts": 1, "sources": [{"id": s["id"], "path": s["path"], "status": "ok", "adopted": True, "share": 1.0,
                                           "registered": 4, "images": 4, "elsewhere": 0} for s in manifest["sources"]]}
        calls: list[set[str]] = []
        clouds = iter((clean, candidate))
        cloud = cs.check_layers(manifest, report, 1.0, lambda names, _label: calls.append(names) or next(clouds))
        return report, cloud, calls

    report, cloud, calls = check(good)
    assert cloud == good and all(row["adopted"] for row in report["sources"])
    assert len(calls[0]) == 6 and len(calls[1]) == 10
    report, cloud, _calls = check(bad)
    photos = report["sources"][1]
    assert cloud == clean and photos["status"] == "layered" and not photos["adopted"]
    assert photos["sharpness"]["with"]["multilayer_share"] > photos["sharpness"]["without"]["multilayer_share"] + 0.5
    assert [key for key, _ in cs.messages(report)] == ["layered"]


VIDEO_NAMES = [f"video_01/v{i}.jpg" for i in range(6)]
PHOTO_NAMES = [f"photos_02/p{i}.jpg" for i in range(4)]


def _dense_project(project: Path) -> Path:
    """Finished depth maps of both recordings, right before the fusion."""
    products, names = project / "products", VIDEO_NAMES + PHOTO_NAMES
    _model(products / "sparse" / "0_gravity", names)
    pipeline._write_final_model(products / "sparse", products / "sparse" / "0_gravity")
    dense = products / "dense"
    shutil.copytree(products / "sparse" / "0_gravity", dense / "sparse")
    (dense / "stereo").mkdir()
    (dense / "stereo" / "patch-match.cfg").write_text("".join(f"{n}\n__auto__, 20\n" for n in names), encoding="utf-8")
    (dense / "stereo" / "fusion.cfg").write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    (products / rec.MANIFEST_NAME).write_text(json.dumps(_manifest(6, 4)), encoding="utf-8")
    cs.save_report(project / "reports", cs.registration_report(_manifest(6, 4), dense / "sparse"))
    return dense


def _fake_fusion(monkeypatch: pytest.MonkeyPatch, layered: bool, seen: list[list[str]], on_call=lambda: None) -> None:
    def run(command, **_kwargs):
        dense, cloud = (Path(command[command.index(key) + 1]) for key in ("--workspace_path", "--output_path"))
        seen.append((dense / "stereo" / "fusion.cfg").read_text(encoding="utf-8").split())
        cloud.write_text(str(len(seen[-1])), encoding="utf-8")
        Path(f"{cloud}.vis").write_text("vis", encoding="utf-8")
        on_call()

    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(cs, "compare_sharpness", lambda *_args: {"measured": True, "layered": layered})


def test_check_fusion_adopts_the_cloud_of_all_recordings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dense, seen = _dense_project(tmp_path / "p"), []
    _fake_fusion(monkeypatch, False, seen)
    assert pipeline._fuse_recordings("colmap", dense, {}, None) is True
    assert [len(names) for names in seen] == [6, 10]
    assert (dense / "fused.ply").read_text() == "10" and (dense / "fused.ply.vis").is_file()
    assert not list(dense.glob("fused_check_*"))
    assert (dense / "stereo" / "fusion.cfg").read_text().split() == VIDEO_NAMES + PHOTO_NAMES


def test_rejected_recording_leaves_the_workspace_and_the_final_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.core.sparse_model import resolve_sparse_model

    dense = _dense_project(tmp_path / "p")
    _fake_fusion(monkeypatch, True, [])
    assert pipeline._fuse_recordings("colmap", dense, {}, None) is False  # the normal fusion follows, video only
    assert (dense / "stereo" / "fusion.cfg").read_text().split() == VIDEO_NAMES
    assert "photos_02" not in (dense / "stereo" / "patch-match.cfg").read_text()
    final = resolve_sparse_model(tmp_path / "p" / "products" / "sparse")
    assert final.name == "0_accepted_sharp"
    for path in (final, dense / "sparse"):
        model = pycolmap.Reconstruction(path)
        assert sorted(model.image(i).name for i in model.reg_image_ids()) == VIDEO_NAMES
    assert not cs.load_report(tmp_path / "p")["sources"][1]["adopted"]


@pytest.mark.parametrize("report_left", [True, False])
def test_run_killed_during_a_check_fusion_keeps_every_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report_left: bool
) -> None:
    dense, seen, killed = _dense_project(tmp_path / "p"), [], tmp_path / "killed"
    # the state on disk while the first check fusion runs is what a hard kill leaves behind
    _fake_fusion(monkeypatch, False, seen, lambda: killed.exists() or shutil.copytree(tmp_path / "p", killed))
    pipeline._fuse_recordings("colmap", dense, {}, None)
    dense = killed / "products" / "dense"
    assert (dense / "stereo" / "fusion.cfg").read_text().split() == VIDEO_NAMES
    if not report_left:
        (killed / "reports" / cs.REPORT_NAME).write_text("{", encoding="utf-8")
    seen.clear()
    assert pipeline._fuse_recordings("colmap", dense, {}, None) is report_left
    assert (dense / "stereo" / "fusion.cfg").read_text().split() == VIDEO_NAMES + PHOTO_NAMES
    if report_left:
        assert [len(names) for names in seen] == [6, 10] and (dense / "fused.ply").read_text() == "10"


# ------------------------------------------------------------------------------- 360 rig and normal cameras


def test_gravity_uses_only_the_360_rig_next_to_normal_cameras() -> None:
    pose = lambda x: SimpleNamespace(rotation=SimpleNamespace(matrix=lambda: np.eye(3)), translation=np.array([x, 0.0, 0.0]))  # noqa: E731
    frame = lambda rig, x: SimpleNamespace(rig_id=rig, rig_from_world=pose(x), has_pose=lambda: True)  # noqa: E731
    model = SimpleNamespace(rigs={1: SimpleNamespace(num_sensors=lambda: 6), 2: SimpleNamespace(num_sensors=lambda: 1)},
                            frames={1: frame(1, 0.0), 2: frame(2, 5.0)})
    rotations, centres = _frame_pose_arrays(model)
    assert len(rotations) == 1 and centres[0][0] == 0.0


def test_model_without_a_remaining_360_recording_is_levelled_by_its_normal_cameras(tmp_path: Path) -> None:
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs, options.num_cameras_per_rig, options.num_frames_per_rig, options.num_points3D = 2, 2, 5, 200
    model = pycolmap.synthesize_dataset(options)
    normal = pycolmap.Rig(rig_id=9)  # the same frames once more, as single cameras
    camera = pycolmap.Camera(camera_id=9, model="SIMPLE_PINHOLE", width=20, height=10, params=[10.0, 10.0, 5.0])
    model.add_camera(camera)
    normal.add_ref_sensor(camera.sensor_id)
    model.add_rig(normal)
    names = set()
    for number, source in enumerate(list(model.frames.values())[:4]):
        frame = pycolmap.Frame(frame_id=100 + number, rig_id=9, rig_from_world=source.rig_from_world)
        frame.add_data_id(pycolmap.data_t(camera.sensor_id, 100 + number))
        frame.finalize_data_ids()
        model.add_frame(frame)
        names.add(f"photos_02/p{number}.jpg")
        model.add_image(pycolmap.Image(name=f"photos_02/p{number}.jpg", camera_id=9, image_id=100 + number,
                                       frame_id=100 + number))
        model.register_frame(100 + number)
    (tmp_path / "all").mkdir()
    model.write(tmp_path / "all")
    assert cs.keep_images(tmp_path / "all", tmp_path / "kept", names) == 4
    assert any(rig.num_sensors() > 1 for rig in pycolmap.Reconstruction(tmp_path / "kept").rigs.values())
    assert align_sparse_model(tmp_path / "kept", tmp_path / "level")["frame_count"] == 4


def test_viewer_finds_external_panoramas_and_keeps_the_capture_order(tmp_path: Path) -> None:
    pano = _photo(tmp_path / "pano" / "p.jpg", 128, 64)
    project = tmp_path / "project"
    (project / "inputs").mkdir(parents=True)
    data = {"acquisition": {"type": "panorama_360"}}
    rec.apply_recordings(data, [
        {"type": "photos", "projection": "equirectangular", "path": str(pano.parent)},
        {"type": "photos", "projection": "perspective", "path": str(tmp_path / "photos")}])
    (project / "project.samcloud.yml").write_text(json.dumps(data), encoding="utf-8")
    (project / "inputs" / "panorama_manifest.json").write_text(json.dumps(
        {"panoramas": [{"source_id": "panorama_000000", "source_path": str(pano)},
                       {"source_id": "panorama_000001", "source_path": str(_photo(tmp_path / "other" / "x.jpg"))}]}), encoding="utf-8")
    sources = viewer_cameras._panorama_sources(project)
    assert sources["panorama_000000"].path == pano.resolve()
    assert sources["panorama_000001"].path is None  # only folders of the project's own recordings

    for path in ("", "relative", None):
        data["acquisition"]["recordings"] = [{"type": "photos", "path": path}, {"type": "photos", "path": str(pano.parent)}]
        (project / "project.samcloud.yml").write_text(json.dumps(data), encoding="utf-8")
        roots = viewer_cameras._source_roots(project)
        assert Path.cwd().resolve() not in roots and pano.parent.resolve() in roots

    paths = ["inputs/combined/photos_03/photos_03_IMG_1.jpg", "inputs/combined/video_02/video_02_frame_000000.jpg",
             "inputs/combined/video_01/video_01_frame_000010.jpg", "inputs/combined/video_01/video_01_frame_000002.jpg"]
    records = [{"image_path": path, "image_name": path, "frame_id": index, "id": path} for index, path in enumerate(paths)]
    assert viewer_cameras._has_capture_order(project, records[1:])
    records.sort(key=lambda record: viewer_cameras._record_sort_key(record, True))
    assert [record["frame_id"] for record in records] == [3, 2, 1, 0]
    assert viewer_cameras._panorama_order_from_path("frame_000007.jpg") == (0, 7)
    assert viewer_cameras._panorama_order_from_path("IMG_0007.jpg") is None


def test_bundle_adjustment_keeps_360_cameras_and_frees_the_others(tmp_path: Path) -> None:
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs, options.num_cameras_per_rig, options.num_frames_per_rig, options.num_points3D = 2, 2, 6, 200
    model = pycolmap.synthesize_dataset(options)
    fixed, free = set(model.rigs[1].sensor_ids() and [s.id for s in model.rigs[1].sensor_ids()]), set()
    free = set(model.cameras) - fixed
    for camera in model.cameras.values():
        camera.params = [camera.params[0] * 1.02, *camera.params[1:]]
    before = {i: list(c.params) for i, c in model.cameras.items()}
    (tmp_path / "in").mkdir()
    model.write(tmp_path / "in")
    cs.fixed_rig_bundle_adjustment(tmp_path / "in", tmp_path / "out", fixed)
    after = pycolmap.Reconstruction(tmp_path / "out")
    assert fixed and free
    assert all(list(after.camera(i).params) == before[i] for i in fixed)
    assert all(abs(after.camera(i).params[0] - before[i][0]) > 1.0 for i in free)


def test_mapper_fixes_only_the_listed_cameras(tmp_path: Path) -> None:
    common = dict(use_pose_priors=False, rtk=False, georeferencing={})
    command = mapper_command("colmap", tmp_path / "db", tmp_path, tmp_path, fixed_rig_sensors=True,
                             constant_cameras=tmp_path / "constant_cameras.txt", **common)
    assert command[command.index("--Mapper.constant_camera_list_path") + 1] == str(tmp_path / "constant_cameras.txt")
    assert "--Mapper.constant_camera_list_path" not in mapper_command(
        "colmap", tmp_path / "db", tmp_path, tmp_path, **common)


def test_protocol_lists_every_recording(tmp_path: Path, mixed: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.report import collect, pdf

    directory = ProjectManager(tmp_path / "projects").create_project(
        "both", capture_type="camera", recordings=mixed, frame_interval_seconds=0.5)
    rec.prepare_recordings(mixed, "camera", directory / "inputs", directory / "products" / rec.MANIFEST_NAME, 0.5)
    rows = [{"id": "video_01", "type": "video", "path": "D:/x/clip.mp4", "registered": 5, "images": 5, "elsewhere": 0,
             "status": "ok", "adopted": True, "reprojection_error_px": 0.6},
            {"id": "photos_02", "type": "photos", "path": "D:/x/photos", "registered": 0, "images": 3, "elsewhere": 0,
             "status": "not_aligned", "adopted": False, "reprojection_error_px": None}]
    cs.save_report(directory / "reports", {"version": 1, "parts": 1, "sources": rows})
    _model(directory / "products" / "sparse" / "0", [f"video_01/video_01_frame_{i:06d}.jpg" for i in range(5)])
    data = collect.collect_protocol_data(directory, "en")
    assert data.sections["import_"].data["source"] == "combined" and data.sections["import_"].data["frame_count"] == 5
    assert data.sections["import_"].data["frame_interval_s"] == 0.5
    assert data.sections["alignment"].data["recordings"]["sources"] == rows
    blocks: dict[str, list] = {}
    monkeypatch.setattr(pdf, "_safe_block", lambda _ctx, name, build: blocks.setdefault(name, build()))
    pdf.build_protocol_pdf(data, tmp_path / "protocol.pdf", language="en")
    title, _table, note = blocks["alignment.recordings"]
    assert title.getPlainText() == "Recordings"
    assert "“photos” does not fit the other recordings: only 0 of 3 images" in note.getPlainText()


# --------------------------------------------------------------------------------- adding photos later


def test_adding_recordings_creates_a_new_project_and_keeps_the_old_one(tmp_path: Path, mixed: list[dict]) -> None:
    manager = ProjectManager(tmp_path / "projects")
    old = manager.create_project("flat", capture_type="camera", class_set="indoor", video_path=mixed[0]["path"],
                                 frame_interval_seconds=0.5)
    project = manager.load(old)
    project["acquisition"]["locked"] = True
    project["workflow"]["alignment"] = "completed"
    project["settings"]["classification"]["min_votes"] = 3
    manager.save(old, project)
    (old / "control_points" / "tags.csv").write_text("x", encoding="utf-8")
    (old / PROJECT_CLASSES_RELATIVE).parent.mkdir(exist_ok=True)
    (old / PROJECT_CLASSES_RELATIVE).write_text("[]", encoding="utf-8")
    (old / "products" / "result.txt").write_text("x", encoding="utf-8")
    before = (old / "project.samcloud.yml").read_bytes()

    new = manager.extend_project(old, "flat_2", mixed[1:])
    extended = manager.load(new)
    assert [i["path"] for i in extended["acquisition"]["recordings"]] == [i["path"] for i in mixed]
    assert rec.is_combined(extended) and not extended["acquisition"]["locked"]
    assert extended["workflow"]["alignment"] == "not_started" and extended["project"]["name"] == "flat_2"
    assert extended["settings"]["classification"]["min_votes"] == 3
    assert extended["acquisition"]["video"]["frame_interval_seconds"] == 0.5
    assert (new / "control_points" / "tags.csv").is_file() and not (new / "products" / "result.txt").exists()
    assert (new / PROJECT_CLASSES_RELATIVE).read_bytes() == (old / PROJECT_CLASSES_RELATIVE).read_bytes()
    assert (old / "project.samcloud.yml").read_bytes() == before
    with pytest.raises(FileExistsError):
        manager.extend_project(old, "flat_2", mixed[1:])


# ------------------------------------------------------------------------------------------------- form


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_form_lists_recordings_and_shows_the_summary(mixed: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    from nicegui import ui

    monkeypatch.setattr(panel, "DEBOUNCE_SECONDS", 0.05)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        await user.should_not_see(marker="add-video")  # drone form: one source as before
        with user:
            next(e for e in user.find(kind=ui.select).elements if e.props.get("label") == "Capture type").value = "camera"
        user.find(marker="add-video").click()
        user.find(marker="add-photos").click()
        await asyncio.sleep(0.2)
        _element(user, "recording-path-1").value = mixed[0]["path"]
        _element(user, "recording-path-2").value = mixed[1]["path"]
        await asyncio.sleep(1.0)
        assert _element(user, "recordings-summary").text == "1 video (3 images) + 3 photos"
        assert _element(user, "recording-info-1").text == "3 images, 64×48"
        assert _element(user, "preflight-headline").text.startswith("6 images, about ")
        await user.should_see(marker="recordings-tip")
        _element(user, "recording-path-2").value = "D:/does/not/exist"
        await asyncio.sleep(1.0)
        assert _element(user, "recordings-summary").text == ""
        await user.should_see("This recording was not found")
        user.find(marker="recording-remove-2").click()
        await asyncio.sleep(1.0)
        assert _element(user, "recordings-summary").text == "1 video (3 images)"


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_settings_save_the_changed_list(tmp_path: Path, mixed: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.app.pages import settings as settings_page

    def route() -> None:
        settings_page.render()

    route.__module__ = "tests.recordings_route"
    manager = ProjectManager(tmp_path / "projects")
    directory = manager.create_project("flat", capture_type="camera", recordings=mixed[:1], frame_interval_seconds=1.0)
    monkeypatch.setattr(app_state, "projects", manager)
    async with _page_user("/settings", route, directory, monkeypatch) as user:
        await asyncio.sleep(0.3)
        user.find(marker="add-photos").click()
        await asyncio.sleep(0.2)
        _element(user, "recording-path-2").value = "D:/does/not/exist"
        before = (directory / "project.samcloud.yml").read_bytes()
        user.find("Save settings").click()
        await user.should_see("This recording was not found")
        assert (directory / "project.samcloud.yml").read_bytes() == before
        _element(user, "recording-path-2").value = mixed[1]["path"]
        _element(user, "frame-interval-input").value = 0.5
        user.find("Save settings").click()
        await asyncio.sleep(0.5)
    saved = manager.load(directory)
    assert [(i["id"], i["count"]) for i in saved["acquisition"]["recordings"]] == [("video_01", 5), ("photos_02", 3)]
    assert rec.is_combined(saved) and saved["paths"]["image_directory"] == "inputs/combined"
    assert saved["acquisition"]["video"]["frame_interval_seconds"] == 0.5


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_extend_dialog_creates_the_new_project(tmp_path: Path, mixed: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    from nicegui import ui

    from samcloud.app.pages import projects as projects_page

    manager = ProjectManager(tmp_path / "projects")
    directory = manager.create_project("flat", capture_type="camera", recordings=mixed[:1], frame_interval_seconds=1.0)
    monkeypatch.setattr(app_state, "projects", manager)
    opened: list[Path] = []
    monkeypatch.setattr(projects_page, "_open_project", opened.append)

    def route() -> None:
        ui.button("open", on_click=lambda: projects_page._extend_project(directory))

    route.__module__ = "tests.recordings_route"
    async with _page_user("/extend", route, None, monkeypatch) as user:
        user.find("open").click()
        await user.should_see(mixed[0]["path"])
        user.find("Create new project").click()
        await user.should_see("Add at least one video or photo folder")
        assert not opened
        user.find(marker="add-photos").click()
        await asyncio.sleep(0.2)
        _element(user, "recording-path-1").value = mixed[1]["path"]
        user.find("Create new project").click()
        await asyncio.sleep(0.5)
    created, = opened
    assert created != directory
    assert [i["path"] for i in manager.load(created)["acquisition"]["recordings"]] == [i["path"] for i in mixed]
    assert len(manager.load(directory)["acquisition"]["recordings"]) == 1
