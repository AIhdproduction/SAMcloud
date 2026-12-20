# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic tests of the benchmark completeness metrics (no project folder, no GPU)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from samcloud.bench.metrics_completeness import (
    SPECS,
    completeness_metrics,
    completeness_metrics_group,
)
from samcloud.bench.settings import DEFAULTS, load_bench_settings, settings_for


def _plan(furniture: bool = True) -> dict:
    plan: dict = {
        "units_per_metre": 1.0,
        "walls": [
            {
                "id": "W1",
                "kind": "exterior",
                "centreline": [[0.0, 0.0], [4.0, 0.0]],
                "thickness_m": 0.2,
                "face_a": [[0.0, 0.1], [4.0, 0.1]],
                "face_b": [[0.0, -0.1], [4.0, -0.1]],
            }
        ],
        "openings": [
            {
                "id": "D1",
                "kind": "door",
                "center": [1.0, 0.0],
                "width_m": 0.9,
                "axis_angle": 0.0,
                "wall_thickness_m": 0.2,
                "sill_m": 0.0,
                "head_m": 2.1,
            },
            {
                "id": "N1",
                "kind": "window",
                "center": [3.0, 0.0],
                "width_m": 1.0,
                "axis_angle": 0.0,
                "wall_thickness_m": 0.2,
                "sill_m": 0.9,
                "head_m": 2.1,
            },
        ],
        "rooms": [
            {
                "id": "R1",
                "name": "Living",
                "polygon": {
                    "exterior": [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]],
                    "holes": [],
                },
                "area_m2": 12.0,
            },
            {
                "id": "R2",
                "name": "Empty",
                "polygon": {
                    "exterior": [[4.0, 0.0], [6.0, 0.0], [6.0, 3.0], [4.0, 3.0]],
                    "holes": [],
                },
                "area_m2": 6.0,
            },
        ],
        "furniture": [],
    }
    if furniture:
        plan["furniture"] = [
            {
                "id": "F1",
                "instance_id": 7,
                "label": "Sofa",
                "semantic_label": "sofa",
                "footprint": [[1.5, 1.0], [2.5, 1.0], [2.5, 2.0], [1.5, 2.0]],
            }
        ]
    return plan


def _scene_points() -> tuple[np.ndarray, np.ndarray]:
    points: list[list[float]] = []
    classes: list[int] = []
    for x in (0.2, 0.8, 1.6, 2.4, 3.2, 3.8):
        points.append([x, 0.1])
        classes.append(2)
        points.append([x, -0.1])
        classes.append(2)
    for point in ([1.0, 0.0], [1.1, 0.05], [0.9, -0.05]):
        points.append(point)
        classes.append(5)
    for point in ([3.0, 0.0], [3.1, 0.05]):
        points.append(point)
        classes.append(6)
    for point in ([1.8, 1.2], [2.0, 1.5], [2.2, 1.8]):
        points.append(point)
        classes.append(17)
    # floor point far away: ignored by coverage_all
    points.append([10.0, 10.0])
    classes.append(4)
    return np.asarray(points, dtype=float), np.asarray(classes, dtype=int)


def test_coverage_high_and_level_counts() -> None:
    plan = _plan()
    points, classes = _scene_points()
    result = completeness_metrics(plan, points, classes, point_stride=1)
    level = result["level"]

    assert level["coverage_all"] > 0.8
    assert level["coverage_wall"] > 0.8
    assert level["coverage_door"] > 0.8
    assert level["coverage_window"] > 0.8
    assert level["coverage_furniture"] > 0.8
    assert level["walls_total"] == 1
    assert level["rooms_total"] == 2
    assert level["openings_total"] == 2
    assert level["furniture_total"] == 1
    assert level["sam3_instances_total"] == 0
    assert level["sam3_instance_match_share"] == 0.0


def test_coverage_rises_when_furniture_model_is_added() -> None:
    points = np.asarray([[1.8, 1.2], [2.0, 1.5], [2.2, 1.8]], dtype=float)
    classes = np.asarray([17, 17, 17], dtype=int)

    without = completeness_metrics(
        _plan(furniture=False), points, classes, point_stride=1
    )
    with_model = completeness_metrics(
        _plan(furniture=True), points, classes, point_stride=1
    )

    assert without["level"]["coverage_furniture"] == 0.0
    assert with_model["level"]["coverage_furniture"] > 0.9


def test_sam3_instance_matching() -> None:
    plan = _plan()
    points = np.asarray([[1.8, 1.2], [2.0, 1.5], [8.0, 8.0], [8.2, 8.2]], dtype=float)
    classes = np.asarray([17, 17, 17, 17], dtype=int)
    instance_ids = np.asarray([7, 7, 8, 8], dtype=int)
    labels = {7: "sofa", 8: "chair"}

    result = completeness_metrics(
        plan,
        points,
        classes,
        instance_ids,
        labels,
        point_stride=1,
        min_instance_share=0.5,
    )
    level = result["level"]
    assert level["sam3_instances_total"] == 2
    assert level["sam3_instances_matched"] == 1
    assert level["sam3_instance_match_share"] == 0.5

    rows = {row["instance_id"]: row for row in result["instance_rows"]}
    assert rows[7]["matched"] is True
    assert rows[7]["label"] == "sofa"
    assert rows[8]["matched"] is False
    assert rows[8]["label"] == "chair"


def test_per_room_output_and_empty_room() -> None:
    plan = _plan()
    points, classes = _scene_points()
    result = completeness_metrics(
        plan, points, classes, np.zeros(len(classes), dtype=int), point_stride=1
    )

    per_room = result["per_room"]
    assert set(per_room) == {"R1", "R2"}
    living = per_room["R1"]
    empty = per_room["R2"]
    assert living["name"] == "Living"
    assert living["coverage_wall"] > 0.8
    assert living["walls_total"] == 1
    assert living["openings_total"] == 2
    assert living["furniture_total"] == 1
    assert empty["name"] == "Empty"
    assert empty["coverage_all"] == 0.0
    assert empty["walls_total"] == 0
    assert empty["openings_total"] == 0


def test_group_gating_and_prefixed_metrics() -> None:
    plan = _plan()
    points, classes = _scene_points()
    ctx = SimpleNamespace(
        kind="indoor",
        plan=plan,
        points=points,
        classes=classes,
        offset=(0.0, 0.0),
        instance_ids=np.zeros(len(classes), dtype=int),
        instance_labels={},
        bench_settings={"completeness": {"enabled": False}},
    )
    assert completeness_metrics_group(ctx) == {}

    ctx.bench_settings = {
        "completeness": {
            "enabled": True,
            "tolerance_m": 0.10,
            "min_instance_share": 0.50,
            "point_stride": 1,
        }
    }
    values = completeness_metrics_group(ctx)
    assert values
    assert all(name.startswith("completeness.") for name in values)
    assert values["completeness.coverage_all"] > 0.8
    assert (
        ctx.completeness_result["level"]["coverage_all"]
        == values["completeness.coverage_all"]
    )


def test_specs_have_names_and_directions() -> None:
    specs = {spec.name: spec for spec in SPECS}
    assert set(specs) == {
        "completeness.coverage_all",
        "completeness.coverage_wall",
        "completeness.coverage_door",
        "completeness.coverage_window",
        "completeness.coverage_furniture",
        "completeness.sam3_instances_total",
        "completeness.sam3_instances_matched",
        "completeness.sam3_instance_match_share",
        "completeness.walls_total",
        "completeness.rooms_total",
        "completeness.openings_total",
        "completeness.furniture_total",
    }
    assert all(spec.direction == "higher" for spec in specs.values())
    assert specs["completeness.coverage_all"].guard is True
    assert specs["completeness.coverage_door"].guard is False


def test_settings_defaults_and_context_override() -> None:
    assert DEFAULTS["completeness"]["enabled"] is False
    loaded = load_bench_settings()
    assert loaded["completeness"]["enabled"] is False
    assert loaded["completeness"]["tolerance_m"] == 0.10

    override = {"completeness": {"enabled": True}}
    ctx = SimpleNamespace(bench_settings=override)
    assert settings_for(ctx) is override


def test_tiny_cloud_default_stride_keeps_classes_and_instances() -> None:
    # 9 points with the default point_stride=4: a naive xy[::4] subsample would keep only the
    # rows 0/4/8 and silently drop furniture instance 7 (rows 5-6); the tiny-cloud guard must
    # fall back to stride 1 so every class and instance stays represented.
    plan = _plan()
    points = np.asarray(
        [
            [0.5, 0.1],
            [1.5, 0.1],
            [2.5, 0.1],  # wall points on face_a of W1
            [2.8, 0.0],
            [3.2, 0.05],  # window points inside opening N1
            [1.8, 1.2],
            [2.2, 1.8],  # furniture instance 7 (inside footprint F1)
            [8.0, 8.0],
            [8.5, 8.5],  # furniture instance 8 (far from every element)
        ],
        dtype=float,
    )
    classes = np.asarray([2, 2, 2, 6, 6, 17, 17, 17, 17], dtype=int)
    instance_ids = np.asarray([0, 0, 0, 0, 0, 7, 7, 8, 8], dtype=int)
    labels = {7: "sofa", 8: "chair"}

    result = completeness_metrics(plan, points, classes, instance_ids, labels)
    explicit = completeness_metrics(
        plan, points, classes, instance_ids, labels, point_stride=1
    )
    assert result["level"] == explicit["level"]

    level = result["level"]
    assert level["coverage_wall"] == 1.0
    assert level["coverage_window"] == 1.0
    assert level["coverage_furniture"] == 0.5
    assert level["sam3_instances_total"] == 2
    assert level["sam3_instances_matched"] == 1
    assert level["sam3_instance_match_share"] == 0.5
    assert {row["instance_id"] for row in result["instance_rows"]} == {7, 8}


def test_broken_or_missing_bench_file_falls_back_to_defaults(monkeypatch) -> None:
    workdir = Path(tempfile.mkdtemp(prefix="bench_completeness_"))
    import samcloud.core.configuration as configuration

    monkeypatch.setattr(configuration, "CONFIG_DIRECTORY", workdir)
    (workdir / "bench.yml").write_text("completeness: [broken", encoding="utf-8")

    root = workdir / "repo"
    (root / "config").mkdir(parents=True)
    (root / "config" / "bench.yml").write_text(
        "completeness: {enabled: true}", encoding="utf-8"
    )

    assert load_bench_settings(root) == DEFAULTS

    missing_root = workdir / "missing_repo"
    assert load_bench_settings(missing_root) == DEFAULTS
