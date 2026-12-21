# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tests of the degraded benchmark shadow helper (synthetic, no pipeline / GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from samcloud.bench.degrade import (
    create_degraded_shadow,
    degrade_array,
    degrade_classified_cloud,
    validate_shadow_path,
)
from samcloud.engine.profiles.cloud_io import read_cloud, write_cloud

PROPERTIES = (
    "x",
    "y",
    "z",
    "red",
    "green",
    "blue",
    "scalar_class",
    "instance_id",
    "fine_term",
)


def _cloud() -> np.ndarray:
    """200 wall points (100 inside the 0.3 < z < 2.0 band), 100 furniture, 100 floor."""
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("scalar_class", "u1"),
        ("instance_id", "u4"),
        ("fine_term", "u2"),
    ]
    vertex = np.zeros(400, dtype=dtype)
    order = np.arange(400, dtype=np.float32)

    vertex["x"] = order % 20
    vertex["y"] = order // 20
    vertex["z"] = 0.0
    vertex["red"] = order % 251
    vertex["green"] = (order * 3) % 251
    vertex["blue"] = (order * 7) % 251
    vertex["instance_id"] = order.astype(np.uint32) // 10
    vertex["fine_term"] = order.astype(np.uint16) % 7

    vertex["scalar_class"][:200] = 2  # wall
    vertex["scalar_class"][200:300] = 17  # furniture
    vertex["scalar_class"][300:] = 4  # floor

    # wall: the first 100 points are inside the dropped band, the rest at its edges
    vertex["z"][:100] = np.linspace(0.5, 1.5, 100, dtype=np.float32)
    vertex["z"][100:150] = 0.0
    vertex["z"][150:200] = 2.5
    vertex["z"][200:300] = 0.4
    return vertex


def _make_project(
    root: Path, name: str, *, with_yaml: bool = True
) -> tuple[Path, np.ndarray]:
    project = root / name
    classified = project / "products" / "classified"
    classified.mkdir(parents=True)
    vertex = _cloud()
    write_cloud(classified / "classified.ply", vertex)
    (classified / "instances.json").write_text(
        json.dumps({"schema_version": 1, "instances": []}), encoding="utf-8"
    )
    (classified / "fine_labels.json").write_text(
        json.dumps({"labels": ["towel"]}), encoding="utf-8"
    )
    if with_yaml:
        (project / "project.samcloud.yml").write_text(
            "settings:\n  classification:\n    class_set: indoor\n", encoding="utf-8"
        )
    return project, vertex


def _wall_band_count(vertex: np.ndarray) -> int:
    return int(
        np.count_nonzero(
            (vertex["scalar_class"] == 2) & (vertex["z"] > 0.3) & (vertex["z"] < 2.0)
        )
    )


def _assert_same_rows(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype.names == expected.dtype.names
    assert len(actual) == len(expected)
    for name in expected.dtype.names:
        assert np.array_equal(actual[name], expected[name]), name


def test_degrade_classified_cloud_writes_degraded_copy(tmp_path: Path) -> None:
    source, _ = _make_project(tmp_path, "tiny_bench")
    target = tmp_path / "tiny_degraded"
    source_cloud = source / "products" / "classified" / "classified.ply"
    source_bytes = source_cloud.read_bytes()

    manifest = degrade_classified_cloud(
        source, target, keep=0.25, wall_drop=0.6, seed=1
    )

    target_cloud = target / "products" / "classified" / "classified.ply"
    assert target_cloud.is_file()
    before = read_cloud(source_cloud)
    after = read_cloud(target_cloud)

    assert len(after) < len(before)
    assert set(PROPERTIES) <= set(after.dtype.names)

    # exactly the deterministic subset, all properties preserved and row-aligned
    expected = degrade_array(before, keep=0.25, wall_drop=0.6, seed=1)
    _assert_same_rows(after, expected)
    assert set(after["instance_id"].tolist()) <= set(before["instance_id"].tolist())
    assert set(after["fine_term"].tolist()) <= set(before["fine_term"].tolist())
    assert np.array_equal(after["red"], expected["red"])
    assert np.array_equal(after["green"], expected["green"])
    assert np.array_equal(after["blue"], expected["blue"])

    assert _wall_band_count(after) < _wall_band_count(before)

    # sidecars are copied, the source cloud bytes never change
    for name in ("instances.json", "fine_labels.json"):
        assert (target / "products" / "classified" / name).is_file()
    assert source_cloud.read_bytes() == source_bytes

    manifest_path = target / "reports" / "bench" / "degraded.json"
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert manifest["source_points"] == len(before)
    assert manifest["target_points"] == len(after)
    assert manifest["wall_band_after"] < manifest["wall_band_before"]
    assert manifest["keep"] == 0.25
    assert manifest["wall_drop"] == 0.6
    assert manifest["seed"] == 1


def test_path_guard_refuses_invalid_targets(tmp_path: Path) -> None:
    source, _ = _make_project(tmp_path, "tiny_bench")

    with pytest.raises(ValueError):
        validate_shadow_path(tmp_path / "plain", role="target")
    with pytest.raises(ValueError):
        validate_shadow_path(tmp_path / "plain", role="source")
    # *_degraded is only a target suffix, and can be disabled
    with pytest.raises(ValueError):
        validate_shadow_path(
            tmp_path / "tiny_degraded", role="target", allow_degraded=False
        )
    # the live install is a forbidden write target even with a valid suffix
    with pytest.raises(ValueError):
        validate_shadow_path(Path("D:/SAMcloud/projects/live_degraded"), role="target")

    # target == source
    with pytest.raises(ValueError):
        degrade_classified_cloud(source, source, keep=0.25, wall_drop=0.6, seed=1)
    # target inside source
    with pytest.raises(ValueError):
        degrade_classified_cloud(
            source, source / "nested_degraded", keep=0.25, wall_drop=0.6, seed=1
        )
    # a source without a *_bench suffix
    plain, _ = _make_project(tmp_path, "plain")
    with pytest.raises(ValueError):
        degrade_classified_cloud(
            plain, tmp_path / "x_degraded", keep=0.25, wall_drop=0.6, seed=1
        )


def test_create_degraded_shadow_degrades_copy(tmp_path: Path) -> None:
    source, _ = _make_project(tmp_path, "tiny_bench")
    source_cloud = source / "products" / "classified" / "classified.ply"
    source_bytes = source_cloud.read_bytes()

    info = create_degraded_shadow(
        source,
        "copy_degraded_bench",
        ab_root=tmp_path,
        keep=0.25,
        wall_drop=0.6,
        seed=2,
        log=lambda *args, **kwargs: None,
    )

    target = tmp_path / "copy_degraded_bench"
    target_cloud = target / "products" / "classified" / "classified.ply"
    assert target.is_dir()
    assert target_cloud.is_file()
    assert info["status"] == "created"
    assert info["shadow"] == str(target.resolve())
    assert info["setup"]["shadow"] == str(target.resolve())
    assert len(read_cloud(target_cloud)) < len(read_cloud(source_cloud))
    # the source shadow is byte-identical after creating and degrading the copy
    assert source_cloud.read_bytes() == source_bytes

    manifest_path = target / "reports" / "bench" / "degraded.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "created"
    assert manifest["shadow"] == str(target.resolve())
    assert manifest["source_points"] > manifest["target_points"]
    assert manifest["wall_band_after"] < manifest["wall_band_before"]


def test_degrade_accepts_ply_paths_and_degraded_name(tmp_path: Path) -> None:
    source, _ = _make_project(tmp_path, "tiny_bench")
    source_ply = source / "products" / "classified" / "classified.ply"
    target_dir = tmp_path / "ply_degraded"
    target_ply = target_dir / "products" / "classified" / "custom.ply"

    manifest = degrade_classified_cloud(
        source_ply, target_ply, keep=0.25, wall_drop=0.6, seed=4
    )
    assert target_ply.is_file()
    assert len(read_cloud(target_ply)) < len(read_cloud(source_ply))
    assert (target_dir / "reports" / "bench" / "degraded.json").is_file()
    assert manifest["target_points"] == len(read_cloud(target_ply))

    # create_degraded_shadow accepts a *_degraded name as well as *_bench
    info = create_degraded_shadow(
        source,
        "second_degraded",
        ab_root=tmp_path,
        keep=0.25,
        wall_drop=0.6,
        seed=5,
        log=lambda *args, **kwargs: None,
    )
    assert info["status"] == "created"
    target_cloud = (
        tmp_path / "second_degraded" / "products" / "classified" / "classified.ply"
    )
    assert target_cloud.is_file()
    assert len(read_cloud(target_cloud)) < len(read_cloud(source_ply))


def test_degrade_array_is_deterministic_and_nonempty() -> None:
    vertex = _cloud()
    original = vertex.copy()

    half = degrade_array(vertex, keep=0.10, wall_drop=0.5, seed=3)
    again = degrade_array(vertex, keep=0.10, wall_drop=0.5, seed=3)
    most = degrade_array(vertex, keep=0.10, wall_drop=0.7, seed=3)

    assert len(half) > 0
    assert len(most) > 0
    _assert_same_rows(half, again)
    assert half.dtype.names == vertex.dtype.names
    # every class still has at least one point
    assert set(np.unique(half["scalar_class"]).tolist()) == {2, 4, 17}
    # the input array is never mutated (and the return is a copy)
    assert np.array_equal(vertex, original)
    assert half is not vertex and half.base is None

    with pytest.raises(ValueError):
        degrade_array(vertex, wall_drop=1.5)
    with pytest.raises(ValueError):
        degrade_array(vertex, keep=-0.1)
