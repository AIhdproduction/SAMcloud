# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""AI assistant point-cloud measuring tools on a synthetic classified cloud (plan metres, floor-relative z)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from assistant_synthetic import CHAIR_BOX, EMPTY_BOX, LEVEL_ID, TABLE_BOX, TABLE_TOP_M, make_plan, make_project
from samcloud.assistant.pointcloud import CloudUnavailable, ProjectCloud, parse_box


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory):
    return make_project(tmp_path_factory.mktemp("assistant_cloud"))


@pytest.fixture(scope="module")
def cloud(project):
    return ProjectCloud.load(project, LEVEL_ID)


def test_load_is_cached_and_needs_a_cloud(project, cloud, tmp_path) -> None:
    assert ProjectCloud.load(project, LEVEL_ID) is cloud
    assert len(cloud) > 10000
    bare = make_project(tmp_path, with_cloud=False)
    with pytest.raises(CloudUnavailable):
        ProjectCloud.load(bare, LEVEL_ID, plan=make_plan())


def test_points_in_box_reports_classes_heights_and_instances(cloud) -> None:
    x0, x1, y0, y1 = CHAIR_BOX
    report = cloud.points_in_box({"x": [x0 - 0.05, x1 + 0.05], "y": [y0 - 0.05, y1 + 0.05]})
    json.dumps(report)
    assert report["count"] > 500
    assert report["classes"][0]["name"] == "furniture"
    chair = next(item for item in report["instances"] if item["id"] == 9)
    assert chair["label"] == "chair"
    assert chair["bbox"]["z"][1] == pytest.approx(0.92, abs=0.03)
    assert any(abs(b["z0"] - 0.4) < 1e-6 and b["count"] > 100 for b in report["z_histogram"])  # the seat at 0.46 m
    empty = cloud.points_in_box({**EMPTY_BOX, "z": [0.05, 2.0]})
    assert empty["count"] == 0 and empty["instances"] == []


def test_section_and_png(cloud) -> None:
    section = cloud.section(1.0, {"x": [3.5, 4.5], "y": [0.5, 2.0]}, cell_m=0.05)
    json.dumps(section)
    assert section["points"] > 50 and section["outlines"]
    assert section["classes"][0]["name"] == "wall"
    png = cloud.section_png(1.0, {"x": [3.5, 4.5], "y": [0.5, 2.0]})
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 60


def test_fit_surface_table_and_wall(cloud) -> None:
    x0, x1, y0, y1 = TABLE_BOX
    table = cloud.fit_surface({"x": [x0 - 0.1, x1 + 0.1], "y": [y0 - 0.1, y1 + 0.1]}, "table")
    assert table["ok"] and table["height_m"] == pytest.approx(TABLE_TOP_M, abs=0.01)
    assert table["top_size_m"] == pytest.approx([1.2, 0.8], abs=0.03)
    wall = cloud.fit_surface({"x": [3.7, 4.3], "y": [0.5, 2.0]}, "wall")
    assert wall["ok"] and wall["thickness_m"] == pytest.approx(0.20, abs=0.01)
    assert wall["centreline"][0][0] == pytest.approx(4.0, abs=0.01)
    floor = cloud.fit_surface({"x": [0.5, 3.5], "y": [2.5, 4.5]}, "floor")
    assert floor["ok"] and floor["height_m"] == pytest.approx(0.0, abs=0.01)
    with pytest.raises(ValueError):
        cloud.fit_surface(EMPTY_BOX, "roof")


@pytest.mark.parametrize("box", [None, {"x": [1, 2]}, {"x": [1, 1], "y": [0, 1]}, {"x": ["a", 2], "y": [0, 1]}, {"x": [0, float("inf")], "y": [0, 1]}])
def test_parse_box_rejects_malformed_boxes(box) -> None:
    with pytest.raises(ValueError):
        parse_box(box)


def _scan_all(cloud, box, min_height_m=None, classes=None):
    """The plain search through every point that ``select`` must agree with."""
    mask = np.ones(len(cloud), bool)
    if box is not None:
        x0, x1, y0, y1, z0, z1 = parse_box(box)
        x, y, z = cloud.xyz_m(np.arange(len(cloud))).T
        mask &= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if z0 is not None:
            mask &= (z >= z0) & (z <= z1)
    if min_height_m is not None:
        mask &= cloud.height_m(np.arange(len(cloud))) >= min_height_m
    if classes is not None:
        mask &= np.isin(cloud.cls, classes)
    return np.flatnonzero(mask)


def test_select_finds_exactly_the_points_of_the_plain_search() -> None:
    rng = np.random.default_rng(3)
    xyz = np.vstack((rng.uniform((-3, 2, 0), (9, 14, 3), (40_000, 3)),
                     np.round(rng.uniform((-3, 2, 0), (9, 14, 3), (20_000, 3)), 1),  # exactly on box edges
                     rng.normal(0, 400, (50, 3)),  # stray points far away
                     [[np.nan, 5, 1], [2, np.nan, 1], [np.inf, 5, 1], [2, -np.inf, 1]]))
    cloud = ProjectCloud(xyz[rng.permutation(len(xyz))], rng.integers(0, 6, len(xyz)), units_per_metre=1.7, floor_z=0.4, ceiling_z=3.0)
    boxes = [{"x": [-1e6, 1e6], "y": [-1e6, 1e6]}, {"x": [50, 60], "y": [50, 60]}, {"x": [-900, -20], "y": [-900, 900]}, None]
    for _ in range(300):
        low, size = rng.uniform((-3, 0, -0.5), (6, 9, 2)), rng.choice([0.03, 0.4, 2.0, 7.0], 3)
        ends = np.round(np.stack((low, low + size)), int(rng.integers(1, 4)))
        if (ends[1, :2] > ends[0, :2]).all():
            boxes.append({"x": ends[:, 0].tolist(), "y": ends[:, 1].tolist(), **({"z": ends[:, 2].tolist()} if rng.random() < 0.6 else {})})
    hits = 0
    for number, box in enumerate(boxes):
        extra = ({}, {"min_height_m": 0.7}, {"classes": (1, 4)})[number % 3]
        found, wanted = cloud.select(box, **extra), _scan_all(cloud, box, **extra)
        assert found.dtype == wanted.dtype and np.array_equal(found, wanted), (box, extra)
        hits += 0 < len(wanted) < len(cloud) // 5
    assert hits > 150 and len(boxes) > 250


@pytest.mark.parametrize("points", [np.zeros((0, 3)), np.array([[1.0, 1.0, 1.0]]), np.ones((500, 3))])
def test_select_copes_with_clouds_without_extent(points) -> None:
    cloud = ProjectCloud(points, np.zeros(len(points)), units_per_metre=1.0, floor_z=0.0, ceiling_z=None)
    assert len(cloud.select({"x": [0, 1], "y": [1, 2]})) == len(points)
    assert not len(cloud.select({"x": [1.01, 2], "y": [0, 2]}))


def test_a_small_box_reads_only_its_surroundings() -> None:
    xyz = np.random.default_rng(1).uniform((0, 0, 0), (12, 12, 3), (200_000, 3))
    cloud = ProjectCloud(xyz, np.zeros(len(xyz)), units_per_metre=1.0, floor_z=0.0, ceiling_z=None)
    found = cloud.select({"x": [3, 4], "y": [5, 6]})
    assert len(found) <= len(cloud._index.near(3, 4, 5, 6)) < 1.3 * len(found)
