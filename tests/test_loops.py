# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Long 360 degree recordings: which panoramas are matched, and which moved parts are placed again."""

from __future__ import annotations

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


@pytest.mark.parametrize("placed_again", [True, False])
def test_moved_panoramas_are_placed_again_without_their_loops(tmp_path, placed_again) -> None:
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
    (tmp_path / "0").mkdir()
    moved.write(tmp_path / "0")
    seen = []

    def continue_mapper(start: Path, result: Path) -> None:
        seen.append(set(range(30)) - set(loops._positions(pycolmap.Reconstruction(start))))
        (good if placed_again else moved).write(result)

    counts = loops.repair(tmp_path / "0", tmp_path / "database.db", continue_mapper)
    assert seen == [{12, 13, 14}]
    assert counts == {"moved": 3, "left_out": 0 if placed_again else 3}
    positions = loops._positions(pycolmap.Reconstruction(tmp_path / "0"))
    assert loops.folded(positions) == set() and len(positions) == (30 if placed_again else 27)
    with pycolmap.Database.open(tmp_path / "database.db") as database:
        number = {image.image_id: int(image.name[-10:-4]) for image in database.read_all_images()}
        left = {tuple(sorted(number[i] for i in pycolmap.pair_id_to_image_pair(pair)))
                for pair, count in zip(*database.read_two_view_geometry_num_inliers()) if count}
    assert (0, 13) not in left and (12, 28) not in left  # their distant pairs are gone
    assert {(0, 25), (10, 13), (13, 20)} <= left
    assert loops.repair(tmp_path / "0", tmp_path / "database.db", None) == {"moved": 0, "left_out": 0}
