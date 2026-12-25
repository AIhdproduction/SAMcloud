# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Rooms and areas of a splat: which points and photos a piece gets, and how the pieces are joined."""

from __future__ import annotations

import numpy as np
import pytest

from samcloud.splat.areas import Piece, balanced_areas, choose_photos, merge_pieces, merge_small, owner_of, training_points

ROOMS = [Piece(np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)), Piece(np.array([[2.2, 0], [4, 0], [4, 2], [2.2, 2]], float))]


def _ply(path, xyz, value, comment=b"comment mip_kernel_size 0.1\n"):
    data = np.column_stack([xyz, np.full(len(xyz), value)]).astype("<f4")
    names = b"".join(b"property float %s\n" % name for name in (b"x", b"y", b"z", b"opacity"))
    path.write_bytes(b"ply\nformat binary_little_endian 1.0\n" + comment + b"element vertex %d\n" % len(xyz) + names + b"end_header\n" + data.tobytes())


def test_every_point_has_one_core_and_training_points_overlap():
    xy = np.random.default_rng(0).uniform(-3, 7, (500, 2))
    masks = [training_points(xy, ROOMS, n, 0.5) for n in range(2)]
    assert np.all(masks[0] | masks[1])
    assert list(owner_of(np.array([[1, 1], [3, 1], [2.05, 1], [2.15, 1], [9, 9]]), ROOMS)) == [0, 1, 0, 1, 1]
    assert training_points(np.array([[2.6, 1.0], [2.8, 1.0]]), ROOMS, 0, 0.7).tolist() == [True, False]


def test_storeys_with_the_same_outline_are_separate():
    floors = [ROOMS[0]._replace(low=0.0, high=2.5), ROOMS[0]._replace(low=2.8, high=5.3)]
    assert list(owner_of(np.array([[1, 1, 1.0], [1, 1, 4.0], [1, 1, 2.6]]), floors)) == [0, 1, 0]


def test_photos_are_chosen_by_what_they_see():
    visible = np.array([[1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], bool)
    assert choose_photos(visible, np.array([True, True, False, False]), 0.3).tolist() == [True, True, False, False]


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_areas_without_a_plan_are_balanced(count):
    xy = np.random.default_rng(1).normal(size=(20_000, 2)) * [10, 3]
    pieces = balanced_areas(xy, count)
    counts = np.bincount(owner_of(xy, pieces), minlength=count)
    assert len(pieces) == count and counts.min() > 0.7 * len(xy) / count


def test_small_rooms_join_a_neighbour():
    closet = Piece(np.array([[4.1, 0], [4.5, 0], [4.5, 0.5], [4.1, 0.5]], float))
    points = np.concatenate([np.random.default_rng(0).uniform([0, 0], [4, 2], (2000, 2)), np.full((20, 2), 4.3) * [1, 0.05]])
    joined = merge_small([*ROOMS, closet], points, limit=5000)
    assert len(joined) == 2 and owner_of(np.array([[4.3, 0.2]]), joined)[0] == owner_of(np.array([[3.5, 1]]), joined)[0]


def test_merge_keeps_each_place_once(tmp_path):
    xyz = np.array([[x, 1.0, 0.0] for x in np.arange(0.05, 4.0, 0.1)])
    paths = [tmp_path / "a.ply", tmp_path / "b.ply"]
    for value, path in enumerate(paths):
        _ply(path, xyz, value)
    counts = merge_pieces(paths, ROOMS, tmp_path / "out.ply")
    head, body = (tmp_path / "out.ply").read_bytes().split(b"end_header\n", 1)
    data = np.frombuffer(body, "<f4").reshape(-1, 4)
    assert sum(counts) == len(data) == len(xyz) and b"element vertex %d\n" % len(xyz) in head and b"mip_kernel_size" in head
    assert np.allclose(np.sort(data[:, 0]), xyz[:, 0]) and np.array_equal(data[:, 3], owner_of(data[:, :2], ROOMS))


def test_merge_rejects_pieces_of_another_format(tmp_path):
    _ply(tmp_path / "a.ply", np.zeros((2, 3)), 0)
    _ply(tmp_path / "b.ply", np.zeros((2, 3)), 0, comment=b"")
    with pytest.raises(ValueError, match="another splat format"):
        merge_pieces([tmp_path / "a.ply", tmp_path / "b.ply"], ROOMS, tmp_path / "out.ply")
