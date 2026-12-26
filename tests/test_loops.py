# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Long 360 degree recordings: which panoramas are matched, and which recognised places are believed."""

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


@pytest.mark.parametrize("inliers, faces, cells, safe", [
    (100, (3, 3), (30, 30), True),
    (99, (6, 6), (60, 60), False),
    (400, (2, 5), (60, 60), False),  # one door seen from one side
    (162, (4, 4), (29, 40), False),  # the same stairs one storey higher
])
def test_a_place_needs_matches_spread_over_both_panoramas(inliers, faces, cells, safe) -> None:
    assert loops.is_safe(inliers, faces, cells) is safe


def _database(path: Path, count: int = 4) -> list[list[int]]:
    """Two panoramas with ``count`` faces each; 100 keypoints per face on a 10 x 10 grid."""
    import pycolmap

    grid = np.array([(x * 60 + 30, y * 60 + 30) for x in range(10) for y in range(10)], dtype=np.float32)
    with pycolmap.Database.open(path) as database:
        camera_id = database.write_camera(pycolmap.Camera.create_from_model_name(1, "PINHOLE", 300, 600, 600))
        frames = [[database.write_image(pycolmap.Image(name=f"{face}/{number}.jpg", camera_id=camera_id))
                   for face in range(count)] for number in range(2)]
        for image_id in frames[0] + frames[1]:
            database.write_keypoints(image_id, grid)
    return frames


@pytest.mark.parametrize("rows, safe", [(range(0, 100, 3), True), ([0, 1, 10, 11] * 9, False)])
def test_doubtful_places_lose_their_verified_matches(tmp_path, rows, safe) -> None:
    import pycolmap

    path = tmp_path / "database.db"
    frames = _database(path)
    matches = np.array([(row, row) for row in rows], dtype=np.uint32)
    with pycolmap.Database.open(path) as database:
        for first, second in zip(*frames):
            geometry = pycolmap.TwoViewGeometry()
            geometry.config, geometry.inlier_matches = pycolmap.TwoViewGeometryConfiguration.CALIBRATED, matches
            database.write_two_view_geometry(first, second, geometry)
        assert loops.reject_doubtful(database, frames, [(0, 1)]) == ([(0, 1)] if safe else [])
        kept = [len(database.read_two_view_geometry(first, second).inlier_matches) for first, second in zip(*frames)]
        assert kept == [len(matches) if safe else 0] * 4
        assert loops.reject_doubtful(database, frames, [(0, 1)]) == ([(0, 1)] if safe else [])  # a repeated run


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
    assert "0 safe panorama pairs of 5" in capsys.readouterr().out
    monkeypatch.setattr(loops.subprocess, "run", lambda command: SimpleNamespace(returncode=3))
    assert loops.run("colmap", str(path)) == 3  # nothing is accepted without the verification


def test_without_cuda_the_neighbours_are_matched_on_the_cpu(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(matching, "cuda_usable", lambda: False)
    monkeypatch.setattr(loops.subprocess, "run", lambda command: calls.append(command) or SimpleNamespace(returncode=0))
    assert loops.run("colmap", "database.db") == 0
    assert calls[0][:2] == ["colmap", "sequential_matcher"]
