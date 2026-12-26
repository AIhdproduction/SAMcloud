# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Long 360 degree recordings: which panoramas are matched, and which moved parts are placed again."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.colmap import alignment, loops, matching


def test_only_recordings_above_the_limit_use_the_loop_matching() -> None:
    limit = alignment.PANORAMA_EXHAUSTIVE_MAX_IMAGES
    database = Path("database.db")
    short = alignment.panorama_matching_command("colmap", database, gpu=True, image_count=limit)
    assert short[2] == "samcloud.colmap.matching" and "exhaustive_matcher" in short
    long = alignment.panorama_matching_command("colmap", database, gpu=True, image_count=limit + 1)
    assert long == [sys.executable, "-m", "samcloud.colmap.loops", "colmap", "database.db"]
    for options in ({"gpu": False}, {"gpu": True, "siftgpu": True}):
        assert alignment.panorama_matching_command("colmap", database, image_count=limit + 1, **options)[1] == "sequential_matcher"


def test_long_recordings_adjust_less_often_and_with_the_direct_solver() -> None:
    folder = Path("x")
    options = {"use_pose_priors": False, "rtk": False, "georeferencing": {}}
    usual = alignment.mapper_command("colmap", folder, folder, folder, **options)
    long = alignment.mapper_command("colmap", folder, folder, folder, **options, long_recording=True)
    assert long[:len(usual)] == usual and "--Mapper.ba_global_frames_ratio" in long and "--Mapper.ba_global_frames_ratio" not in usual
    limits = {"min_track_len": 2, "max_reproj_error": 2.0, "min_tri_angle": 1.5}
    usual = alignment.tiepoint_pass_commands("colmap", folder, folder, folder, limits)
    long = alignment.tiepoint_pass_commands("colmap", folder, folder, folder, limits, long_recording=True)
    assert long[0] == usual[0] and long[1][-2:] == ["--BundleAdjustmentCeres.max_num_images_direct_sparse_cpu_solver", "20000"]
    assert long[1][:-2] == usual[1]


def test_panoramas_follow_the_recording_not_the_image_ids() -> None:
    images = [SimpleNamespace(image_id=number, frame_id=frame, name=name) for number, frame, name in (
        (1, 7, "back/panorama_000002.jpg"), (2, 5, "back/panorama_000001.jpg"),
        (3, 7, "front/panorama_000002.jpg"), (4, 5, "front/panorama_000001.jpg"))]
    assert loops.panoramas(images) == [[2, 4], [1, 3]]


def test_candidates_are_the_most_similar_distant_panoramas(monkeypatch) -> None:
    monkeypatch.setattr(loops, "CANDIDATES", 2)
    scores = np.zeros((60, 60), dtype=int)
    for first, second, score in ((0, 40, 90), (0, 41, 80), (0, 42, 70), (5, 50, loops.MIN_COARSE_MATCHES - 1)):
        scores[first, second] = scores[second, first] = score
    assert loops.loop_candidates(scores) == [(0, 40), (0, 41), (0, 42)]  # 42 has no better partner than 0
    scores[42, 20:22] = scores[20:22, 42] = 75
    assert (0, 42) not in loops.loop_candidates(scores)


def test_a_run_matches_neighbours_and_similar_places_in_one_pass(tmp_path, monkeypatch, capsys) -> None:
    import pycolmap

    path = tmp_path / "database.db"
    with pycolmap.Database.open(path) as database:
        camera_id = database.write_camera(pycolmap.Camera.create_from_model_name(1, "PINHOLE", 300, 600, 600))
        for number in range(30):
            data = np.random.default_rng(number % 25).gamma(.6, 1, (40, 128))  # 25-29 show the places 0-4 again
            data = np.minimum(np.rint(data / np.linalg.norm(data, axis=1, keepdims=True) * 512), 255).astype(np.uint8)
            image_id = database.write_image(pycolmap.Image(name=f"front/{number:03d}.jpg", camera_id=camera_id))
            database.write_keypoints(image_id, np.random.default_rng(number).uniform(0, 600, (40, 4)).astype(np.float32))
            database.write_descriptors(image_id, pycolmap.FeatureDescriptors(pycolmap.FeatureExtractorType.SIFT, data))
    scores = loops.coarse_scores
    monkeypatch.setattr(loops, "coarse_scores", lambda database, frames: scores(database, frames, "cpu"))
    monkeypatch.setattr(loops, "panoramas", lambda images: [[image.image_id] for image in sorted(images, key=lambda i: i.name)])
    monkeypatch.setattr(matching, "cuda_usable", lambda: True)
    calls = []
    monkeypatch.setattr(loops.subprocess, "run", lambda command: calls.append(command) or SimpleNamespace(returncode=0))
    assert loops.run("colmap", str(path)) == 0
    assert calls[0][:3] == [sys.executable, "-m", "samcloud.colmap.matching"] and "matches_importer" in calls[0]
    pairs = [tuple(int(name[6:9]) for name in line.split()) for line in (tmp_path / "loop_pairs.txt").read_text().splitlines()]
    assert set(pairs) == {(a, b) for a in range(30) for b in range(a + 1, min(a + 11, 30))} | {(a, a + 25) for a in range(5)}
    assert "and 5 similar panorama pairs" in capsys.readouterr().out
    monkeypatch.setattr(loops.subprocess, "run", lambda command: SimpleNamespace(returncode=3))
    assert loops.run("colmap", str(path)) == 3  # nothing is accepted without the verification


def test_without_cuda_the_neighbours_are_matched_on_the_cpu(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(matching, "cuda_usable", lambda: False)
    monkeypatch.setattr(loops.subprocess, "run", lambda command: calls.append(command) or SimpleNamespace(returncode=0))
    assert loops.run("colmap", "database.db") == 0
    assert calls[0][:2] == ["colmap", "sequential_matcher"]


def _path(shift: dict[int, float] | None = None, count: int = 40) -> dict[int, np.ndarray]:
    """A walk with steps of 0.4 m; ``shift`` lifts single panoramas."""
    return {number: np.array([0.4 * number, (shift or {}).get(number, 0.0), 0.0]) for number in range(count)}


def test_parts_moved_to_another_storey_are_found() -> None:
    assert loops.folded(_path()) == set()
    assert loops.folded(_path({20: 3.2})) == {20}
    assert loops.folded(_path({number: 3.2 for number in range(20, 27)})) == set(range(20, 27))
    assert loops.folded(_path({number: 3.2 for number in range(30, 40)})) == set(range(30, 40))  # at the end
    assert loops.folded(_path({number: 3.2 for number in range(8)})) == set(range(8))  # at the start
    two = {**{number: 3.2 for number in range(10, 14)}, **{number: -3.2 for number in range(25, 28)}}
    assert loops.folded(_path(two)) == set(two)


def test_gaps_and_uneven_walking_are_no_jumps() -> None:
    path = _path()
    for number in (10, 11, 12):  # not registered
        del path[number]
    assert loops.folded(path) == set()
    fast = {number: position * (1 if number < 20 else 1.5) for number, position in _path().items()}
    fast = {number: position - (np.array([4.0, 0, 0]) if number >= 20 else 0) for number, position in fast.items()}
    assert loops.folded(fast) == set()
    assert loops.folded({}) == loops.folded({1: np.zeros(3), 2: np.ones(3)}) == set()


def test_standing_still_is_not_mistaken_for_the_usual_step() -> None:
    noise = np.random.default_rng(1)
    for still in (60, 90):  # percent of the panoramas in which the camera stands
        path, moved, at = {}, set(), 0
        for number, position in _path({number: 3.2 for number in range(150, 160)}, 200).items():
            for _ in range(1 + round(still / (100 - still)) * 10 * (number % 10 == 0)):
                path[at] = position + noise.normal(0, 0.004, 3)
                moved |= {at} if 150 <= number < 160 else set()
                at += 1
        assert loops.folded(path) == moved


def test_trembling_while_standing_still_is_no_movement() -> None:
    noise = np.random.default_rng(2)
    for still, tremble in ((85, 0.07), (90, 0.04), (90, 0.1), (95, 0.07)):  # percent, share of a walking step (0.4 m)
        path, moved, at = {}, set(), 0
        for number, position in _path({number: 3.2 for number in range(150, 160)}, 200).items():
            for _ in range(1 + round(still / (100 - still)) * 10 * (number % 10 == 0)):
                path[at] = position + noise.normal(0, 0.4 * tremble, 3)
                moved |= {at} if 150 <= number < 160 else set()
                at += 1
        assert loops.folded(path) == moved, (still, tremble)


@pytest.mark.parametrize("length", [10, 15, 20, 40])
def test_moved_part_of_a_short_video_is_found(length) -> None:
    moved = set(range(length // 2, length // 2 + max(1, length // 5)))
    assert loops.folded(_path({number: 3.2 for number in moved}, length)) == moved
    assert loops.folded(_path({}, length)) == set()


def test_a_single_wild_position_does_not_hide_a_moved_part() -> None:
    path = _path({number: 3.2 for number in range(50, 56)}, 120)
    path[100] = np.array([1e6, 0, 0])
    assert loops.folded(path) == {*range(50, 56), 100}


def test_only_the_path_within_one_video_is_checked(tmp_path) -> None:
    entries = [{"source_id": f"panorama_{number:06d}", "source_kind": "photo"} for number in range(3)]
    entries += [{"source_id": f"panorama_{number:06d}", "source_kind": "video_frame", "video": "a.mp4" if number < 23 else "b.mp4"}
                for number in range(3, 43)]
    manifest = tmp_path / "panorama_manifest.json"
    manifest.write_text(json.dumps({"panoramas": entries}), encoding="utf-8")
    tracks = loops.video_tracks(manifest)
    assert tracks == [list(range(3, 23)), list(range(23, 43))]
    path = _path({number: 30.0 for number in range(23, 43)}, 43)  # the second video on another storey
    path.update({number: np.array([90.0 * number, 0, 0]) for number in range(3)})
    assert loops.moved_parts(path, tracks) == (set(), set())
    path[30] = path[30] + np.array([0, 3.2, 0])
    assert loops.moved_parts(path, tracks) == ({30}, set())
    path.update({number: path[number] + np.array([0, 3.2, 0]) for number in range(13, 23)})
    moved, unclear = loops.moved_parts(path, tracks)
    assert moved == {30} and len(unclear) == 10  # half of the video: the check itself is in doubt
    assert loops.video_tracks(tmp_path / "missing.json") == []
    assert loops.repair(tmp_path / "0", tmp_path / "x.db", [], None)[0] == tmp_path / "0"  # photos: no model is read


@pytest.fixture
def folded_project(tmp_path):
    """A walk of 30 panoramas; in ``sparse/0`` three of them lie one storey higher."""
    import pycolmap

    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs, options.num_cameras_per_rig, options.num_frames_per_rig, options.num_points3D = 1, 2, 30, 40
    with pycolmap.Database.open(tmp_path / "database.db") as database:
        good = pycolmap.synthesize_dataset(options, database)
        frames = sorted(good.frames)
        for image in database.read_all_images():
            image.name = f"face{image.camera_id}/panorama_{frames.index(image.frame_id):06d}.jpg"
            database.update_image(image)
    moved = pycolmap.Reconstruction()
    for model, wrong in ((good, ()), (moved, range(12, 15))):
        if model is moved:
            good.write(tmp_path)
            moved.read(tmp_path)
        for image in model.images.values():
            image.name = f"face{image.camera_id}/panorama_{frames.index(image.frame_id):06d}.jpg"
        for index, frame_id in enumerate(frames):
            place = np.array([0.4 * index, 3.2 if index in wrong else 0.0, 0.0])
            model.frame(frame_id).rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(), -place)
        noise = np.random.default_rng(0)
        for point in model.points3D.values():
            point.xyz = point.xyz + (0, 0, 20)  # in front of every camera
            for element in point.track.elements:
                image = model.image(element.image_id)
                image.points2D[element.point2D_idx].xy = image.project_point(point.xyz) + noise.normal(0, 0.5, 2)
    (tmp_path / "0").mkdir()
    moved.write(tmp_path / "0")
    return tmp_path, good, moved


def _contents(folder: Path) -> list[bytes]:
    return [(folder / "database.db").read_bytes(), *(path.read_bytes() for path in sorted((folder / "0").iterdir()))]


@pytest.mark.parametrize("outcome", ["placed", "in place", "in place after a large jump", "partly", "elsewhere", "lost", "worse", "failed", "interrupted"])
def test_moved_panoramas_are_placed_again_only_if_the_model_gets_better(folded_project, monkeypatch, outcome) -> None:
    import pycolmap

    folder, good, moved = folded_project
    if outcome == "in place":  # fast steps elsewhere: the jump is not out of the ordinary
        monkeypatch.setattr(loops, "REAL_JUMP", 1000.0)
    if outcome == "partly":
        monkeypatch.setattr(loops, "_error", lambda _model: 1.0)  # the poses are moved by hand
    before = _contents(folder)
    seen = {}

    def continue_mapper(database: Path, start: Path, result: Path) -> None:
        seen["without"] = set(range(30)) - set(loops._positions(pycolmap.Reconstruction(start)))
        with pycolmap.Database.open(database) as reduced:
            number = {image.image_id: int(image.name[-10:-4]) for image in reduced.read_all_images()}
            seen["pairs"] = {tuple(sorted(number[i] for i in pycolmap.pair_id_to_image_pair(pair)))
                             for pair in reduced.read_two_view_geometry_num_inliers()[0]}
        if outcome == "interrupted":
            raise KeyboardInterrupt
        if outcome == "partly":  # 12 is corrected, 13 and 14 come back to the wrong storey
            good.frame(sorted(good.frames)[13]).rig_from_world = moved.frame(sorted(moved.frames)[13]).rig_from_world
            good.frame(sorted(good.frames)[14]).rig_from_world = moved.frame(sorted(moved.frames)[14]).rig_from_world
        if outcome == "elsewhere":  # not where it was, and still a jump
            for frame_id in sorted(moved.frames)[12:15]:
                place = moved.frame(frame_id).rig_from_world
                moved.frame(frame_id).rig_from_world = pycolmap.Rigid3d(place.rotation, place.translation + (0, 0, 3.2))
        if outcome == "lost":
            pycolmap.Reconstruction(start).write(result)
        elif outcome == "worse":
            model = pycolmap.Reconstruction(good)
            for point in model.points3D.values():
                point.xyz = point.xyz + 0.5
            model.write(result)
        elif outcome != "failed":
            (good if outcome in ("placed", "partly") else moved).write(result)

    def repair():
        return loops.repair(folder / "0", folder / "database.db", [list(range(30))], continue_mapper)

    if outcome == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            repair()
        assert _contents(folder) == before
        outcome = "placed"  # the next run finds everything as it was
    model, record = repair()
    assert _contents(folder) == before and not (folder / "wrong_places.db").exists()
    assert seen["without"] == {12, 13, 14}
    assert (0, 13) not in seen["pairs"] and (12, 28) not in seen["pairs"]  # their distant pairs are gone
    assert {(0, 25), (10, 13), (13, 20)} <= seen["pairs"]
    if outcome == "placed":
        assert model == folder / "0_repaired" and record == {"moved": 3, "placed_again": 3, "unclear": 0}
        positions = loops._positions(pycolmap.Reconstruction(model))
        assert len(positions) == 30 and loops.folded(positions) == set()
    elif outcome == "partly":  # the part that still jumps is reported
        assert model == folder / "0_repaired" and record == {"moved": 3, "placed_again": 1, "unclear": 0}
    elif outcome == "in place after a large jump":  # maybe a lift, maybe wrong: nothing changes, but somebody should look
        assert model == folder / "0" and record == {"moved": 3, "placed_again": 0, "unclear": 0, "in_place": 0}
    elif outcome == "in place":  # a false alarm: nothing changes and nobody is warned
        assert model == folder / "0" and record == {"moved": 0, "placed_again": 0, "unclear": 0, "in_place": 3}
    else:
        assert model == folder / "0" and record == {"moved": 3, "placed_again": 0, "unclear": 0}


def test_large_jumps_are_told_from_trembling() -> None:
    walk = {number: np.array([sum(0.2 + 0.2 * (i % 3) for i in range(number)), 0.0, 0.0]) for number in range(200)}  # 0.2 to 0.6 m
    part = {number: position + np.array([0, 3.2 * (150 <= number < 160), 0]) for number, position in walk.items()}
    assert loops._real_jumps(part, [list(range(200))], {20, 21, *range(150, 160)}) == set(range(150, 160))
    assert loops._real_jumps(walk, [list(range(200))], set(range(150, 160))) == set()


def test_no_panorama_that_was_right_gets_lost(folded_project, monkeypatch) -> None:
    import pycolmap

    folder, good, _ = folded_project
    monkeypatch.setattr(loops, "folded", lambda positions: {12, 13, 14, *range(20, 26)} if positions[13][1] > 1 else set())
    monkeypatch.setattr(loops, "MAX_MOVED_SHARE", 0.5)

    def continue_mapper(lost: int):
        def run(_database, _start, result) -> None:
            model = pycolmap.Reconstruction(good)
            for frame_id in sorted(model.frames)[20:20 + lost]:
                model.deregister_frame(frame_id)
            model.write(result)
        return run

    for lost, name in ((1, "0"), (0, "0_repaired")):
        model, _record = loops.repair(folder / "0", folder / "database.db", [list(range(30))], continue_mapper(lost))
        assert model.name == name


def test_a_model_without_jumps_stays_untouched(folded_project) -> None:
    folder, good, _ = folded_project
    good.write(folder / "0")
    before = _contents(folder)
    model, record = loops.repair(folder / "0", folder / "database.db", [list(range(30))], None)
    assert model == folder / "0" and not any(record.values()) and _contents(folder) == before
    assert {path.name for path in folder.iterdir() if path.is_dir()} == {"0"}


def test_a_short_360_video_is_checked_with_the_mapper_of_the_run(tmp_path, monkeypatch) -> None:
    from samcloud.engine import pipeline
    from test_control_point_pipeline import _fake_run
    from test_video_import import write_video

    class Stop(Exception):
        pass

    commands, seen = [], {}

    def repair(model, database, tracks, continue_mapper):
        seen["mapper"] = commands[-1]
        continue_mapper(tmp_path / "small.db", tmp_path / "start", tmp_path / "result")
        seen.update(model=model, tracks=tracks, repair=commands[-1])
        raise Stop

    video = write_video(tmp_path / "tour.mp4", 25, width=128, height=64)
    monkeypatch.setattr(pipeline, "run", _fake_run(commands))
    monkeypatch.setattr(pipeline, "find_colmap_exe", lambda _: "colmap")
    monkeypatch.setattr(loops, "repair", repair)
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "panorama_360", "--panorama-video", str(video), "--outdir",
                                      str(tmp_path / "products"), "--panorama-workdir", str(tmp_path / "inputs"), "--control-points-mode", "none", "--skip-export"])
    with pytest.raises(Stop):
        pipeline.main()
    assert seen["model"].name == "0" and len(seen["tracks"]) == 1
    changed = {"--database_path", "--output_path"}
    kept = [value for at, value in enumerate(seen["mapper"]) if seen["mapper"][at - 1] not in changed]
    again = [value for at, value in enumerate(seen["repair"]) if seen["repair"][at - 1] not in changed]
    assert again == [*kept, "--input_path", str(tmp_path / "start")]
    assert str(tmp_path / "small.db") in seen["repair"] and str(tmp_path / "result") in seen["repair"]


@pytest.mark.anyio
@pytest.mark.parametrize("language, text", [("de", "7 Panoramen des Videos passen nicht"), ("en", "7 panoramas of the video do not fit")])
async def test_project_page_warns_about_places_that_could_not_be_corrected(tmp_path, monkeypatch, language, text) -> None:
    from nicegui.testing.user_simulation import user_simulation

    from samcloud.app.pages import home

    assert loops.unsolved_places(tmp_path) == 0
    record = tmp_path / "products" / "sparse" / loops.WRONG_PLACES_RECORD
    record.parent.mkdir(parents=True)
    record.write_text('{"moved": 8, "placed_again": 8, "unclear": 0}', encoding="utf-8")
    assert loops.unsolved_places(tmp_path) == 0
    record.write_text('{"moved": 3, "placed_again": 0, "unclear": 4}', encoding="utf-8")
    monkeypatch.setattr("samcloud.app.i18n.current_language", lambda: language)
    async with user_simulation(root=lambda: home._render_wrong_places(tmp_path)) as user:
        await user.open("/")
        await user.should_see(text)
