# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Splat started from the finished cloud: what comes back from the dense cloud, and a comparison with the same sizes and masks."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import yaml

from samcloud.splat import finished_cloud, meta, run, scene, source
from test_splat_staging import _project, fake_run  # noqa: F401 - fixture

GREY, RED = (128, 128, 128), (250, 20, 20)
GROUPS = {"outside": GREY, "behind_wall": GREY, "floating": RED, "layer": GREY, "thin": GREY, "mirrored": GREY, "person": GREY}


def _cloud(path, parts):
    """``parts``: (xyz, colour, class)."""
    count = sum(len(part[0]) for part in parts)
    data = np.zeros(count, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("scalar_class", "u1")])
    xyz = np.concatenate([part[0] for part in parts])
    for n, name in enumerate("xyz"):
        data[name] = xyz[:, n]
    for n, name in enumerate(("red", "green", "blue")):
        data[name] = np.concatenate([np.full(len(points), colour[n]) for points, colour, _ in parts])
    data["scalar_class"] = np.concatenate([np.full(len(points), number) for points, _, number in parts])
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n" + "".join(
        f"property {'float' if name in 'xyz' else 'uchar'} {name}\n" for name in data.dtype.names) + "end_header\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header.encode() + data.tobytes())


def _box(low, high, count=300):
    return np.random.default_rng(1).uniform(low, high, (count, 3)).astype(np.float32)


def _walls():
    """The six sides of the room, a point every 2 cm: a coarser wall has gaps the photos see through."""
    across, up = np.arange(-2, 2.01, 0.02), np.arange(0, 2.51, 0.02)
    parts = [np.stack(np.meshgrid(across, across, [height]), -1).reshape(-1, 3) for height in (0, 2.5)]
    parts += [np.stack(np.meshgrid([side], across, up), -1).reshape(-1, 3) for side in (-2, 2)]
    parts += [np.stack(np.meshgrid(across, [side], up), -1).reshape(-1, 3) for side in (-2, 2)]
    return np.concatenate(parts).astype(np.float32)


@pytest.fixture
def room(tmp_path):
    """The room of the staging test with grey photos: a window (class 6) to the east, an empty mirror to the west."""
    project = _project(tmp_path / "project")
    names = finished_cloud._classes(project)
    walls = _walls()
    pane = (walls[:, 0] > 1.99) & (abs(walls[:, 1]) < 0.8) & (abs(walls[:, 2] - 1.4) < 0.7)
    mirror = (walls[:, 0] < -1.99) & (abs(walls[:, 1]) < 0.6) & (abs(walls[:, 2] - 1.5) < 0.5)
    groups = {"outside": _box([6, -0.6, 1.3], [6.1, 0.6, 1.9]), "behind_wall": _box([-0.5, 5, 1.2], [0.5, 5.1, 1.9]),
              "floating": _box([1.3, 0.9, 1.0], [1.5, 1.1, 1.4]), "layer": _box([-0.5, 1.88, 1], [0.5, 1.9, 1.8]),
              "thin": _box([0.5, -1.86, 1], [0.52, -1.84, 1.8]), "mirrored": _box([-4, -0.3, 1.4], [-3.9, 0.3, 1.7]),
              "person": _box([-1.5, 1.2, 1.2], [-1.4, 1.3, 1.7])}
    shade = np.where((walls[:, 1] < -1.99)[:, None], (230, 230, 230), GREY)
    solid = ~pane & ~mirror
    south = solid & (shade[:, 0] == 230)
    _cloud(project / "products/classified/classified.ply", [(walls[solid & ~south], GREY, names.index("wall")),
                                                            (walls[south], (230, 230, 230), names.index("wall")),
                                                            (walls[pane], GREY, names.index("window"))])
    _cloud(project / "products/dense/fused.ply", [(walls, GREY, 0), *((points, GROUPS[name], 0) for name, points in groups.items())])
    cameras = source.read_cameras(source.dense_model(project))
    for i, photo in enumerate(cameras.photos):
        picture = np.full((48, 64, 3), 128, np.uint8)
        picture[:8, :8] = 5 * i  # labels are named by the content of the photo
        scene.write_image(project / "products/dense/images" / photo.name, picture)
    photos = _photos(project)

    def shows(i, points):
        mask = np.zeros((48, 64), np.uint8)
        local = points @ photos.items[i].pose[:, :3].T + photos.items[i].pose[:, 3]
        local = local[local[:, 2] > 0.1]
        u, v = local[:, 0] / local[:, 2] * 40 + 32, local[:, 1] / local[:, 2] * 40 + 24
        inside = (u >= 0) & (u < 64) & (v >= 0) & (v < 48)
        mask[v[inside].astype(int), u[inside].astype(int)] = 1
        return cv2.dilate(mask, np.ones((3, 3), np.uint8))

    for i in range(len(photos.items)):
        scene.write_image(photos.label(i), shows(i, groups["person"]) * scene.PERSON)
        scene.write_image(project / "products/dense/sam_mirror" / f"{photos.items[i].name}.png", shows(i, walls[mirror]) * 255)
    return project, groups


def _photos(project):
    return scene.Photos(source.read_cameras(source.dense_model(project)), project / "products/dense/images", project / "products/splat/work", True)


def _share(cloud, points):
    known = set(map(tuple, cloud.tolist()))
    return np.mean([tuple(point) in known for point in points.tolist()])


def test_only_proven_points_of_the_dense_cloud_come_back(room):
    project, groups = room
    xyz, report = finished_cloud.finished_cloud(project, _photos(project), 1.0, lambda p: None)
    found = {name: _share(xyz, points) for name, points in groups.items()}
    assert found["outside"] > 0.9 and found["thin"] > 0.9
    assert max(found[name] for name in ("behind_wall", "floating", "layer", "mirrored", "person")) < 0.05, found
    assert report["brought_back"] < 700 and report["mirror_masks"] and not report["depth_points"]


def test_depth_points_only_fill_what_is_empty(room):
    project, _ = room
    ahead, free = _box([1.0, -0.2, 1.3], [1.2, 0.2, 1.7]), _box([7, -0.6, 1.3], [7.1, 0.6, 1.9])
    (project / "products/depth").mkdir()
    np.savez(project / "products/depth/depth_points.npz", xyz=np.concatenate([ahead, free, free + 0.01]),
             n_views=np.repeat([5, 5, 2], len(free)))
    vertex = np.concatenate([ahead, free])
    names = finished_cloud._classes(project)
    walls = source.read_xyz(project / "products/classified/classified.ply")
    _cloud(project / "products/classified/classified.ply", [(walls, GREY, names.index("wall"))])
    closed, _ = finished_cloud.finished_cloud(project, _photos(project), 1.0, lambda p: None)
    assert _share(closed, vertex) < 0.05  # before a wall, behind a wall
    open_ = walls[~((walls[:, 0] > 1.99) & (abs(walls[:, 1]) < 0.8) & (abs(walls[:, 2] - 1.4) < 0.7))]
    _cloud(project / "products/classified/classified.ply", [(open_, GREY, names.index("wall"))])
    filled, _ = finished_cloud.finished_cloud(project, _photos(project), 1.0, lambda p: None)
    assert _share(filled, free) > 0.9 and _share(filled, free + 0.01) < 0.05  # seen by two photos only


def test_comparison_keeps_sizes_and_masks(fake_run, monkeypatch):  # noqa: F811
    project, state = fake_run
    seen = []
    masks = scene.write_masks
    monkeypatch.setattr(scene, "write_masks", lambda photos, xyz, *rest: seen.append(np.array(xyz)) or masks(photos, xyz, *rest))
    path = project / "project.samcloud.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["settings"]["storage"] = {"keep_processing_cache": True}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert run.run_splat(project, "fine") == 0
    first = meta.load_splat_meta(project)
    walls = source.read_xyz(project / "products/dense/fused.ply")
    data["settings"]["splat"] = {"start_cloud": "finished", "sizes": {name: {**size, "splats": 5000} for name, size in first["size"].items()}}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert run.run_splat(project, "fine") in (0, 1)
    assert meta.load_splat_meta(project)["created_at"] == first["created_at"]  # no refined cloud: the old result stays
    _cloud(project / "products/classified/classified.ply", [(walls + np.float32([0, 0, 0.004]), GREY, 2)])
    steps = meta.read_json(project / "products/splat/work/steps.json")
    meta.write_json(project / "products/splat/work/steps.json", {key: value for key, value in steps.items() if not key.startswith("done_")})
    assert run.run_splat(project, "fine") == 0
    second = meta.load_splat_meta(project)
    assert second["size"]["fine"]["splats"] == 5000 and second["size"]["fine"]["steps"] == first["size"]["fine"]["steps"]
    assert np.array_equal(seen[0], seen[-1]) and len(seen) == 2
    with np.load(project / "products/splat/work/start_fine.npz") as stored:
        assert np.isin(stored["xyz"][:, 2], walls[:, 2] + np.float32(0.004)).mean() > 0.95


def test_depth_of_a_non_commercial_model_is_refused(fake_run):  # noqa: F811
    project, _ = fake_run
    (project / "products/dense/depth_prior.json").write_text('{"model": "large"}', encoding="utf-8")
    path = project / "project.samcloud.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["settings"]["splat"] = {"start_cloud": "finished"}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert run.run_splat(project, "fine") == 1
    assert "commercial" in str(meta.load_splat_status(project))
