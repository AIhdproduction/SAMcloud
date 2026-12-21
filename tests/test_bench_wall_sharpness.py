# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Synthetic tests of the wall sharpness bench metrics (no project folder, no GPU)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from samcloud.bench.compare import compare_reports
from samcloud.bench.metrics_wall_sharpness import (
    SPECS,
    wall_sharpness_metrics,
    wall_sharpness_metrics_group,
)

WALL = 2


def _wall(wall_id: str, y: float, length: float = 6.0) -> dict:
    return {
        "id": wall_id,
        "kind": "interior",
        "centreline": [[0.0, y], [length, y]],
        "thickness_m": 0.2,
        "face_a": [[0.0, y + 0.1], [length, y + 0.1]],
        "face_b": [[0.0, y - 0.1], [length, y - 0.1]],
    }


def _plan(walls: list[dict] | None = None, openings: list[dict] | None = None) -> dict:
    return {
        "units_per_metre": 1.0,
        "walls": walls if walls is not None else [_wall("W1", 0.0)],
        "openings": openings or [],
    }


def _face_points(
    rng: np.random.Generator,
    count: int,
    y: float,
    *,
    x_range: tuple[float, float] = (0.4, 5.6),
    sigma: float = 0.008,
    z_range: tuple[float, float] = (0.3, 2.2),
) -> np.ndarray:
    x = rng.uniform(*x_range, count)
    z = rng.uniform(*z_range, count)
    return np.column_stack((x, y + rng.normal(0.0, sigma, count), z))


def _sharp(rng: np.random.Generator, count: int = 6000) -> np.ndarray:
    return _face_points(rng, count, 0.1)


def _ghost(rng: np.random.Generator, count: int = 6000) -> np.ndarray:
    ghost_count = int(count * 0.30)
    return np.vstack(
        (
            _face_points(rng, count - ghost_count, 0.1),
            _face_points(rng, ghost_count, 0.04),  # 6 cm behind the face
        )
    )


def _measure(points: np.ndarray, plan: dict | None = None, **kwargs) -> dict:
    classes = np.full(len(points), WALL, dtype=np.uint8)
    return wall_sharpness_metrics(plan or _plan(), points, classes, **kwargs)


def test_sharp_wall_has_one_layer_and_small_spread() -> None:
    result = _measure(_sharp(np.random.default_rng(1)))
    level = result["level"]
    assert level["wall_faces_measured"] == 1.0
    assert level["wall_layers_mean"] == 1.0
    assert level["faces_multilayer_share"] == 0.0
    assert level["wall_spread_p50_m"] < 0.03
    assert level["wall_offlayer_share"] < 0.02
    assert result["faces"][0]["id"] == "W1:a"
    assert result["provenance"] == "absent"
    assert "wall_offlayer_prior_share" not in level


def test_ghost_layer_is_detected() -> None:
    sharp = _measure(_sharp(np.random.default_rng(2)))["level"]
    ghost = _measure(_ghost(np.random.default_rng(3)))
    level = ghost["level"]
    assert level["wall_layers_mean"] == 2.0
    assert level["faces_multilayer_share"] == 1.0
    assert level["wall_spread_p50_m"] > sharp["wall_spread_p50_m"] + 0.03
    assert level["wall_offlayer_share"] > 0.2
    assert ghost["faces"][0]["layers"] == 2


def test_corners_openings_and_floor_points_are_excluded() -> None:
    rng = np.random.default_rng(4)
    clean = np.vstack(
        (
            _face_points(rng, 3000, 0.1, x_range=(0.4, 2.3)),
            _face_points(rng, 3000, 0.1, x_range=(3.7, 5.6)),
        )
    )
    corners = np.vstack(
        (
            _face_points(rng, 150, 0.3, x_range=(0.0, 0.1)),
            _face_points(rng, 150, 0.3, x_range=(5.9, 6.0)),
        )
    )
    in_opening = _face_points(rng, 300, 0.14, x_range=(2.6, 3.4))
    near_floor = _face_points(rng, 20, 0.3, z_range=(0.0, 0.05))
    opening = {
        "id": "D1",
        "kind": "door",
        "center": [3.0, 0.0],
        "width_m": 1.0,
        "axis_angle": 0.0,
        "wall_thickness_m": 0.2,
    }
    points = np.vstack((clean, corners, in_opening, near_floor))
    result = _measure(points, _plan(openings=[opening]))
    assert result["faces"][0]["points"] <= len(clean)
    assert result["faces"][0]["points"] > 0.7 * len(clean)
    level = result["level"]
    assert level["wall_layers_mean"] == 1.0
    assert level["wall_offlayer_share"] < 0.01
    # without the exclusions the same outliers would show up: sanity check of the test data
    assert np.abs(corners[:, 1] - 0.1).min() > 0.1


def test_face_with_too_few_points_is_skipped_and_counted() -> None:
    rng = np.random.default_rng(5)
    plan = _plan([_wall("W1", 0.0), _wall("W2", 3.0)])
    points = np.vstack((_sharp(rng), _face_points(rng, 150, 3.1)))
    result = _measure(points, plan)
    assert result["level"]["wall_faces_measured"] == 1.0
    assert result["skipped_faces"] == 3  # W1:b, W2:a (150 points), W2:b
    assert result["level"]["wall_faces_skipped"] == 3.0
    assert [row["id"] for row in result["faces"]] == ["W1:a"]


def test_no_wall_points_gives_no_aggregates() -> None:
    result = wall_sharpness_metrics(
        _plan(), np.zeros((10, 3)), np.zeros(10, dtype=np.uint8)
    )
    assert result["level"] == {"wall_faces_measured": 0.0, "wall_faces_skipped": 2.0}


def test_perpendicular_wall_is_not_counted_as_layer() -> None:
    rng = np.random.default_rng(6)
    side = {
        "id": "W2",
        "kind": "interior",
        "centreline": [[3.0, 0.0], [3.0, 3.0]],
        "thickness_m": 0.2,
        "face_a": [[3.1, 0.1], [3.1, 3.0]],
        "face_b": [[2.9, 0.1], [2.9, 3.0]],
    }
    other = np.column_stack(
        (
            3.1 + rng.normal(0, 0.008, 3000),
            rng.uniform(0.5, 2.8, 3000),
            rng.uniform(0.3, 2.2, 3000),
        )
    )
    result = _measure(np.vstack((_sharp(rng), other)), _plan([_wall("W1", 0.0), side]))
    rows = {row["id"]: row for row in result["faces"]}
    assert rows["W1:a"]["layers"] == 1
    assert rows["W2:a"]["layers"] == 1


def test_provenance_prior_share_among_offlayer_points() -> None:
    rng = np.random.default_rng(7)
    main = _face_points(rng, 4200, 0.1)
    ghost = _face_points(rng, 1800, 0.04)
    points = np.vstack((main, ghost))
    flags = np.concatenate((np.zeros(len(main), bool), np.ones(len(ghost), bool)))
    result = _measure(points, prior_flags=flags)
    assert result["provenance"] == "present"
    assert result["level"]["wall_offlayer_prior_share"] > 0.95
    # integer source codes (2 = depth prior) work too
    codes = np.where(flags, 2, 1).astype(np.uint8)
    again = _measure(points, prior_flags=codes)
    assert again["level"]["wall_offlayer_prior_share"] > 0.95
    # wrong length: provenance is absent, nothing fails
    assert _measure(points, prior_flags=flags[:10])["provenance"] == "absent"


def test_group_registered_with_directions() -> None:
    specs = {spec.name: spec for spec in SPECS}
    assert all(
        spec.direction == "lower"
        for name, spec in specs.items()
        if name != "wall_faces_measured"
    )
    assert specs["wall_faces_measured"].direction == "higher"

    points = _ghost(np.random.default_rng(8))
    ctx = SimpleNamespace(
        kind="indoor",
        plan=_plan(),
        points=points,
        classes=np.full(len(points), WALL, dtype=np.uint8),
        offset=(0.0, 0.0),
        level="level_1",
        project=None,
        bench_settings={"wall_sharpness": {"enabled": True}},
    )
    values = wall_sharpness_metrics_group(ctx)
    assert values["faces_multilayer_share"] == 1.0
    assert ctx.wall_sharpness_result["level_id"] == "level_1"
    ctx.bench_settings = {"wall_sharpness": {"enabled": False}}
    assert wall_sharpness_metrics_group(ctx) == {}


def test_offset_is_applied() -> None:
    points = _sharp(np.random.default_rng(9))
    shifted = points.copy()
    shifted[:, 1] -= 5.0
    result = _measure(shifted, offset=(0.0, 5.0))
    assert result["level"]["wall_layers_mean"] == 1.0
    assert result["level"]["wall_faces_measured"] == 1.0


def test_compare_marks_more_layers_as_worse() -> None:
    sharp = _measure(_sharp(np.random.default_rng(10)))["level"]
    ghost = _measure(_ghost(np.random.default_rng(11)))["level"]
    comparison = compare_reports({"metrics": sharp}, {"metrics": ghost})
    rows = {row.name: row for row in comparison.rows}
    assert rows["wall_layers_mean"].status == "worse"
    assert rows["wall_spread_p50_m"].status == "worse"
    assert rows["faces_multilayer_share"].status == "worse"
    assert comparison.verdict == "WORSE"
    assert {row.name for row in comparison.regressions} >= {
        "faces_multilayer_share",
        "wall_offlayer_share",
    }
    better = compare_reports({"metrics": ghost}, {"metrics": sharp})
    assert better.verdict == "BETTER"


# ----------------------------------------------------------------------------------------- prior_only provenance


def _write_ply(path, count: int) -> None:
    from plyfile import PlyData, PlyElement

    vertex = np.zeros(
        count,
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("scalar_class", "u1"),
        ],
    )
    vertex["x"] = np.arange(count, dtype=np.float32)
    vertex["scalar_class"] = WALL
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(path))


def test_prior_only_written_by_depth_fill_and_survives_thin_and_append(
    tmp_path, monkeypatch
) -> None:
    import samcloud.colmap.depth_fill as depth_fill
    from samcloud.bench.metrics_wall_sharpness import load_prior_flags
    from samcloud.colmap.plane_fill import _extend_scores
    from samcloud.engine.profiles.engine import filter_rows

    original, added = 40, 15
    dense = tmp_path / "dense"
    (dense / "stereo" / "depth_maps").mkdir(parents=True)
    ply = tmp_path / "classified.ply"
    scores = tmp_path / "classified_scores.npz"
    _write_ply(ply, original)
    np.savez(
        scores,
        top1_class=np.full(original, WALL, np.uint8),
        top1_conf=np.ones(original, np.float16),
        top2_class=np.zeros(original, np.uint8),
        top2_conf=np.zeros(original, np.float16),
        view_count=np.ones(original, np.uint16),
    )

    def fake_fill(*_args, **_kwargs):
        xyz = np.column_stack(
            (np.arange(added) + 100.0, np.zeros(added), np.zeros(added))
        )
        rgb = np.zeros((added, 3), np.uint8)
        cls = np.full(added, WALL, np.uint8)
        return xyz, rgb, cls, np.ones(added, np.int64), {}

    monkeypatch.setattr(depth_fill, "fill_from_depth_prior", fake_fill)
    report = depth_fill.fill_classified_from_prior(
        dense, ply, [], lambda _name: None, None, scores_path=scores
    )
    assert report["scores_extended"] is True
    with np.load(scores) as archive:
        flags = archive["prior_only"]
        assert len(archive["top1_class"]) == original + added
    assert flags.dtype == bool and len(flags) == original + added
    assert not flags[:original].any() and flags[original:].all()

    # append step of the plane fill: new points are not depth-prior points
    plane = SimpleNamespace(
        xyz=np.zeros((5, 3)),
        classes=np.full(5, WALL, np.uint8),
        visibility=[[1, 2]] * 5,
    )
    assert _extend_scores(scores, original + added, plane) is True
    with np.load(scores) as archive:
        flags = archive["prior_only"]
    assert len(flags) == original + added + 5
    assert flags[original : original + added].all() and not flags[-5:].any()

    # thinning step (point cleaning / fusion / cleanup use this row mask for every per-point array)
    keep = np.ones(len(flags), dtype=bool)
    keep[::3] = False
    with np.load(scores) as archive:
        thinned = filter_rows({name: archive[name] for name in archive.files}, keep)
    assert np.array_equal(thinned["prior_only"], flags[keep])
    assert len(thinned["prior_only"]) == len(thinned["top1_class"])

    # the bench reads it back
    np.savez(scores, **thinned)
    project = tmp_path / "project"
    (project / "products" / "classified").mkdir(parents=True)
    np.savez(project / "products" / "classified" / "classified_scores.npz", **thinned)
    loaded = load_prior_flags(project, len(flags[keep]))
    assert loaded is not None and loaded.dtype == bool
    assert np.array_equal(loaded, flags[keep])
    assert load_prior_flags(project, 3) is None


def test_group_reads_prior_only_from_project(tmp_path) -> None:
    rng = np.random.default_rng(12)
    points = np.vstack((_face_points(rng, 4200, 0.1), _face_points(rng, 1800, 0.04)))
    flags = np.concatenate((np.zeros(4200, bool), np.ones(1800, bool)))
    folder = tmp_path / "products" / "classified"
    folder.mkdir(parents=True)
    np.savez(folder / "classified_scores.npz", prior_only=flags)
    ctx = SimpleNamespace(
        kind="indoor",
        plan=_plan(),
        points=points,
        classes=np.full(len(points), WALL, dtype=np.uint8),
        offset=(0.0, 0.0),
        level="level_1",
        project=tmp_path,
        bench_settings={},
    )
    values = wall_sharpness_metrics_group(ctx)
    assert values["wall_offlayer_prior_share"] > 0.95
    assert ctx.wall_sharpness_result["provenance"] == "present"
