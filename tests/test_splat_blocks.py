# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CPU tests of the block split and merge of the Gaussian splat experiment."""

from __future__ import annotations

import numpy as np
import pytest

from samcloud.tools.splat_blocks import block_of, block_seeds, choose_images, merge_blocks

ROOMS = [np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float), np.array([[2.2, 0], [4, 0], [4, 2], [2.2, 2]], float)]


def _ply(path, xyz, value, comment=b"comment mip_kernel_size 0.1\n"):
    data = np.column_stack([xyz, np.full(len(xyz), value)]).astype("<f4")
    names = b"".join(b"property float %s\n" % name for name in (b"x", b"y", b"z", b"opacity"))
    path.write_bytes(b"ply\nformat binary_little_endian 1.0\n" + comment + b"element vertex %d\n" % len(xyz) + names + b"end_header\n" + data.tobytes())


def test_every_point_has_one_core_and_seeds_overlap():
    xy = np.random.default_rng(0).uniform(-3, 7, (500, 2))
    masks = [block_seeds(xy, ROOMS, b, 0.5) for b in range(2)]
    assert np.all(masks[0] | masks[1])
    assert list(block_of(np.array([[1, 1], [3, 1], [2.05, 1], [2.15, 1], [9, 9]]), ROOMS)) == [0, 1, 0, 1, 1]
    assert block_seeds(np.array([[2.6, 1.0], [2.8, 1.0]]), ROOMS, 0, 0.7).tolist() == [True, False]


def test_images_are_chosen_by_what_they_see():
    visible = np.array([[1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], bool)
    assert choose_images(visible, np.array([True, True, False, False]), 0.3).tolist() == [True, True, False, False]


def test_merge_keeps_each_place_once(tmp_path):
    xyz = np.array([[x, 1.0, 0.0] for x in np.arange(0.05, 4.0, 0.1)])
    paths = [tmp_path / "a.ply", tmp_path / "b.ply"]
    for value, path in enumerate(paths):
        _ply(path, xyz, value)
    counts = merge_blocks(paths, ROOMS, tmp_path / "out.ply")
    raw = (tmp_path / "out.ply").read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    data = np.frombuffer(body, "<f4").reshape(-1, 4)
    assert sum(counts) == len(data) == len(xyz) and b"element vertex %d\n" % len(xyz) in head and b"mip_kernel_size" in head
    assert np.allclose(np.sort(data[:, 0]), xyz[:, 0]) and np.array_equal(data[:, 3], block_of(data[:, :2], ROOMS))
    with pytest.raises(FileExistsError):
        merge_blocks(paths, ROOMS, tmp_path / "out.ply")


def test_merge_rejects_blocks_of_another_format(tmp_path):
    _ply(tmp_path / "a.ply", np.zeros((2, 3)), 0)
    _ply(tmp_path / "b.ply", np.zeros((2, 3)), 0, comment=b"")
    with pytest.raises(ValueError, match="another splat format"):
        merge_blocks([tmp_path / "a.ply", tmp_path / "b.ply"], ROOMS, tmp_path / "out.ply")
