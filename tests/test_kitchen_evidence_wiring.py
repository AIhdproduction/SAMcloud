# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Kitchen point evidence is loaded only for the opt-in post-plan corrections."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from plyfile import PlyData, PlyElement
from shapely.geometry import box

from samcloud.bim.plan_model import build_plan_model
from samcloud.core import paths
from samcloud.dxf.las_source import Frame
from samcloud.dxf.levels import Level


def _ring(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _write_instances(path: Path, ranges: list[tuple[int, tuple[float, float, float], tuple[float, float, float]]]) -> None:
    path.write_text(json.dumps({"schema_version": 1, "instances": [
        {"id": identifier, "bbox_min": low, "bbox_max": high, "confidence": 0.9}
        for identifier, low, high in ranges
    ]}), encoding="utf-8")


def _write_cloud(path: Path, points: list[tuple[float, float, float]]) -> None:
    vertices = np.zeros(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("scalar_class", "u1")])
    vertices["x"], vertices["y"], vertices["z"] = np.asarray(points, dtype=float).T
    vertices["scalar_class"] = 1
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(str(path))


def _settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, depth: bool = False, bar: bool = False) -> None:
    monkeypatch.setattr(paths, "CONFIG_DIRECTORY", tmp_path)
    (tmp_path / "ortho_plan.yaml").write_text(yaml.safe_dump({
        "indoor_kitchen_front_depth": {"enabled": depth},
        "indoor_kitchen_open_bar": {"enabled": bar},
    }), encoding="utf-8")


def _build(tmp_path: Path, layers: dict, instances: Path, wall_bodies=None):
    return build_plan_model(
        project_name="kitchen", level=Level("level_1", "1", 0.0, 2.6, 0, 1.0, False),
        frame=Frame(np.zeros(3), 1.0, np.eye(3)), units_per_metre=1.0, layers=layers,
        openings=[], rooms=[], instances_path=instances, wall_pieces=[] if wall_bodies else None, wall_bodies=wall_bodies,
    )


def _counter_layers() -> dict:
    return {"A-EINB": [
        {"type": "polyline", "points": _ring(0.0, 0.0, 3.0, 0.85), "closed": True, "holes": [],
         "_einb_kind": "kitchen_base", "_label": "Unterschrank", "_instance_id": 1},
        {"type": "polyline", "points": _ring(0.0, 0.0, 3.0, 0.85), "closed": True, "holes": [],
         "_einb_kind": "worktop", "_label": "Arbeitsplatte", "_instance_id": 2},
    ]}


def test_plan_model_wires_noisy_front_points_and_clips_at_the_wall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _settings(tmp_path, monkeypatch, depth=True)
    instances = tmp_path / "instances.json"
    _write_instances(instances, [(1, (0.0, 0.0, 0.0), (3.0, 0.85, 0.88)), (2, (0.0, 0.0, 0.88), (3.0, 0.85, 0.92))])
    noise = [-0.008, 0.005, -0.003, 0.006, -0.004, 0.002] * 3
    _write_cloud(instances.with_name("classified.ply"), [(x, 0.70 + delta, 0.45) for x, delta in zip(np.linspace(0.08, 2.92, 18), noise, strict=True)])

    plan = _build(tmp_path, _counter_layers(), instances, [box(-1.0, -1.0, 4.0, 0.07)])

    assert len(plan.furniture) == 2
    for item in plan.furniture:
        ys = [point[1] for point in item.footprint]
        assert min(ys) == pytest.approx(0.07, abs=1e-8)
        assert max(ys) - min(ys) == pytest.approx(0.63, abs=0.03)
    assert {entry["id"] for entry in plan.source["furniture_tidy"]["kitchen_depth_from_front_points"]} == {"F001", "F002"}


def test_plan_model_wires_an_open_bar_with_only_a_measured_leg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _settings(tmp_path, monkeypatch, bar=True)
    instances = tmp_path / "instances.json"
    _write_instances(instances, [(1, (0.0, 0.0, 0.0), (1.6, 0.8, 1.08)), (2, (0.0, 0.0, 1.08), (1.6, 0.8, 1.12))])
    _write_cloud(instances.with_name("classified.ply"), [(1.48, 0.12, z) for z in (0.03, 0.31, 0.67, 1.05)])
    layers = {"A-EINB": [
        {"type": "polyline", "points": _ring(0.0, 0.0, 1.6, 0.8), "closed": True, "holes": [],
         "_einb_kind": "kitchen_base", "_label": "Unterschrank", "_instance_id": 1},
        {"type": "polyline", "points": _ring(0.0, 0.0, 1.6, 0.8), "closed": True, "holes": [],
         "_einb_kind": "bar_top", "_label": "Theke", "_instance_id": 2},
    ]}

    plan = _build(tmp_path, layers, instances)

    assert [item.id for item in plan.furniture] == ["F002"]
    bar = plan.furniture[0]
    assert {solid["role"] for solid in bar.solids} == {"top", "leg"}
    leg = next(solid for solid in bar.solids if solid["role"] == "leg")
    assert leg["z_min"] == pytest.approx(0.0) and leg["z_max"] == pytest.approx(1.08)
    assert plan.source["furniture_tidy"]["kitchen_open_bars"] == [{"bar": "F002", "base": "F001", "legs": 1}]


def test_plan_model_does_not_load_points_when_switches_are_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _settings(tmp_path, monkeypatch)
    instances = tmp_path / "instances.json"
    _write_instances(instances, [(1, (0.0, 0.0, 0.0), (3.0, 0.85, 0.88)), (2, (0.0, 0.0, 0.88), (3.0, 0.85, 0.92))])
    noise = [-0.008, 0.005, -0.003, 0.006, -0.004, 0.002] * 3
    _write_cloud(instances.with_name("classified.ply"), [(x, 0.70 + delta, 0.45) for x, delta in zip(np.linspace(0.08, 2.92, 18), noise, strict=True)])
    baseline = _build(tmp_path, _counter_layers(), instances, [box(-1.0, -1.0, 4.0, 0.07)])

    import samcloud.ortho.vector.kitchen_fronts as kitchen_fronts

    real_loader = kitchen_fronts.load_kitchen_points
    monkeypatch.setattr(kitchen_fronts, "load_kitchen_points", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("point loader called")))
    plan = _build(tmp_path, _counter_layers(), instances, [box(-1.0, -1.0, 4.0, 0.07)])

    assert [item.footprint for item in plan.furniture] == [item.footprint for item in baseline.furniture]
    assert plan.source.get("furniture_tidy") == baseline.source.get("furniture_tidy")
    assert "kitchen_point_evidence_unavailable" not in plan.source.get("furniture_tidy", {})

    calls = 0

    def counting_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(kitchen_fronts, "load_kitchen_points", counting_loader)
    _settings(tmp_path, monkeypatch, depth=True)
    _build(tmp_path, _counter_layers(), instances, [box(-1.0, -1.0, 4.0, 0.07)])

    assert calls == 1


def test_plan_model_reports_missing_cloud_without_changing_the_counter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _settings(tmp_path, monkeypatch)
    instances = tmp_path / "instances.json"
    _write_instances(instances, [(1, (0.0, 0.0, 0.0), (3.0, 0.85, 0.88)), (2, (0.0, 0.0, 0.88), (3.0, 0.85, 0.92))])
    baseline = _build(tmp_path, _counter_layers(), instances, [box(-1.0, -1.0, 4.0, 0.07)])
    _settings(tmp_path, monkeypatch, depth=True)

    plan = _build(tmp_path, _counter_layers(), instances, [box(-1.0, -1.0, 4.0, 0.07)])

    assert [item.footprint for item in plan.furniture] == [item.footprint for item in baseline.furniture]
    assert plan.source["furniture_tidy"]["kitchen_point_evidence_unavailable"] == "cloud_file_missing"
