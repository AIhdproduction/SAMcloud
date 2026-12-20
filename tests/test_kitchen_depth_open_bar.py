# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Opt-in kitchen corrections: measured counter fronts and open bar supports."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml
from shapely.geometry import box

from samcloud.bim.plan_model import PlanFurniture
from samcloud.core import paths
from samcloud.ortho.vector import plan_furniture_tidy
from samcloud.ortho.vector.plan_furniture_tidy import FurnitureTidySettings, tidy_plan_furniture


def _ring(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _counter(identifier: str, kind: str, *, fit: dict | None = None) -> PlanFurniture:
    outline = _ring(0.0, 0.0, 3.0, 0.85)
    return PlanFurniture(
        identifier, None, "Unterschrank" if kind == "kitchen_base" else "Arbeitsplatte", kind, kind, "A-EINB", outline,
        z_min=0.0, z_max=0.88 if kind == "kitchen_base" else 0.92, z_source="points", fit=fit,
        solids=[{"type": "extrusion", "role": "base" if kind == "kitchen_base" else "top", "part_source": "measured",
                 "outline": outline, "z_min": 0.0 if kind == "kitchen_base" else 0.88,
                 "z_max": 0.88 if kind == "kitchen_base" else 0.92}],
    )


def _noisy_front_points() -> list[list[float]]:
    xs = np.linspace(0.1, 2.9, 18)
    noise = np.asarray([0.008, -0.006, 0.003, -0.004, 0.005, -0.002] * 3)
    return [[float(x), float(0.70 + offset), 0.88] for x, offset in zip(xs, noise, strict=True)]


def test_counter_depth_uses_noisy_front_points_and_clips_at_wall_face() -> None:
    base = _counter("F027", "kitchen_base", fit={"front_face_points": _noisy_front_points()})
    worktop = _counter("F028", "worktop")
    wall = box(-1.0, -1.0, 4.0, 0.07)
    settings = FurnitureTidySettings(kitchen_front_depth_enabled=True)

    items, report = tidy_plan_furniture([base, worktop], [], wall, 0.0, 1.0, settings)

    for item in items:
        ys = [point[1] for point in item.footprint]
        assert min(ys) == pytest.approx(0.07, abs=1e-8)
        assert max(ys) == pytest.approx(0.70, abs=0.015)
        assert max(ys) - min(ys) == pytest.approx(0.63, abs=0.02)
        assert min(point[1] for solid in item.solids for point in solid["outline"]) == pytest.approx(0.07, abs=1e-8)
    assert {entry["id"] for entry in report["kitchen_depth_from_front_points"]} == {"F027", "F028"}
    assert all(entry["wall_clip_m2"] == pytest.approx(0.0) for entry in report["kitchen_depth_from_front_points"])


def test_open_bar_part_is_a_slab_and_leg_not_a_full_base() -> None:
    base_outline = _ring(0.0, 0.0, 1.6, 0.8)
    base = PlanFurniture(
        "F029", None, "Unterschrank", "kitchen counter", "kitchen_base", "A-EINB", base_outline, z_min=0.0, z_max=1.08,
        z_source="points", fit={
            "front_face_points": [[0.1, 0.8, 1.08], [0.7, 0.8, 1.08], [1.1, 0.8, 1.08], [1.5, 0.8, 1.08]],
            "leg_points": [[1.52, 0.10, 0.02], [1.53, 0.10, 0.35], [1.52, 0.11, 0.72], [1.53, 0.10, 1.06]],
        },
        solids=[{"type": "extrusion", "role": "base", "part_source": "measured", "outline": base_outline, "z_min": 0.0, "z_max": 1.08}],
    )
    top = PlanFurniture(
        "F033", None, "Theke", "bar top", "bar_top", "A-EINB", base_outline, z_min=1.08, z_max=1.12, z_source="points",
        solids=[{"type": "extrusion", "role": "top", "part_source": "measured", "outline": base_outline, "z_min": 1.08, "z_max": 1.12}],
    )

    items, report = tidy_plan_furniture([base, top], [], None, 0.0, 1.0, FurnitureTidySettings(kitchen_open_bar_enabled=True))

    assert [item.id for item in items] == ["F033"]
    bar = items[0]
    assert bar.shape_source == "parametric" and bar.z_min == pytest.approx(0.0)
    assert [solid["role"] for solid in bar.solids].count("top") == 1
    leg = next(solid for solid in bar.solids if solid["role"] == "leg")
    assert leg["type"] == "cylinder" and leg["z_min"] == pytest.approx(0.0) and leg["z_max"] == pytest.approx(1.08)
    assert report["kitchen_open_bars"] == [{"bar": "F033", "base": "F029", "legs": 1}]


def test_new_kitchen_switches_off_keep_existing_output() -> None:
    base = _counter("F027", "kitchen_base", fit={"front_face_points": _noisy_front_points()})
    worktop = _counter("F028", "worktop")
    wall = box(-1.0, -1.0, 4.0, 0.07)
    expected, expected_report = tidy_plan_furniture(copy.deepcopy([base, worktop]), [], wall, 0.0, 1.0)

    actual, report = tidy_plan_furniture(
        [base, worktop], [], wall, 0.0, 1.0,
        FurnitureTidySettings(kitchen_front_depth_enabled=False, kitchen_open_bar_enabled=False),
    )

    assert [item.footprint for item in actual] == [item.footprint for item in expected]
    assert report == expected_report and "kitchen_depth_from_front_points" not in report

    outline = _ring(0.0, 0.0, 1.6, 0.8)
    open_base = PlanFurniture(
        "F029", None, "Unterschrank", "kitchen counter", "kitchen_base", "A-EINB", outline, z_min=0.0, z_max=1.08,
        fit={"front_face_points": [[0.1, 0.8, 1.08], [0.7, 0.8, 1.08], [1.1, 0.8, 1.08], [1.5, 0.8, 1.08]],
             "leg_points": [[1.5, 0.1, 0.02], [1.5, 0.1, 0.35], [1.5, 0.1, 0.72], [1.5, 0.1, 1.06]]},
        solids=[{"type": "extrusion", "role": "base", "part_source": "measured", "outline": outline, "z_min": 0.0, "z_max": 1.08}],
    )
    open_top = PlanFurniture("F033", None, "Theke", "bar top", "bar_top", "A-EINB", outline, z_min=1.08, z_max=1.12,
                             solids=[{"type": "extrusion", "role": "top", "part_source": "measured", "outline": outline,
                                      "z_min": 1.08, "z_max": 1.12}])
    default_bar, _ = tidy_plan_furniture(copy.deepcopy([open_base, open_top]), [], None, 0.0, 1.0)
    disabled_bar, disabled_report = tidy_plan_furniture(
        [open_base, open_top], [], None, 0.0, 1.0,
        FurnitureTidySettings(kitchen_front_depth_enabled=False, kitchen_open_bar_enabled=False),
    )
    assert [item.id for item in disabled_bar] == [item.id for item in default_bar] == ["F029", "F033"]
    assert "kitchen_open_bars" not in disabled_report


def test_kitchen_settings_read_every_yaml_key_and_default_when_sections_are_missing(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setattr(paths, "CONFIG_DIRECTORY", tmp_path)
    front = {
        "enabled": True, "min_depth_m": 0.51, "max_depth_m": 0.71, "min_points": 9,
        "line_tolerance_m": 0.031, "min_span_share": 0.47, "angle_deg": 17.0, "min_reduction_m": 0.11,
        "unexpected": "ignored",
    }
    bar = {"enabled": True, "min_leg_points": 7, "leg_radius_m": 0.037, "slab_m": 0.051, "panel_clearance_m": 0.13}
    (tmp_path / "ortho_plan.yaml").write_text(yaml.safe_dump({"indoor_kitchen_front_depth": front, "indoor_kitchen_open_bar": bar}), encoding="utf-8")

    with caplog.at_level("WARNING", logger=plan_furniture_tidy.__name__):
        settings = plan_furniture_tidy._configured_settings()

    assert settings.kitchen_front_depth_enabled is True
    assert settings.kitchen_front_depth_min_m == pytest.approx(0.51)
    assert settings.kitchen_front_depth_max_m == pytest.approx(0.71)
    assert settings.kitchen_front_min_points == 9
    assert settings.kitchen_front_line_tolerance_m == pytest.approx(0.031)
    assert settings.kitchen_front_min_span_share == pytest.approx(0.47)
    assert settings.kitchen_front_angle_deg == pytest.approx(17.0)
    assert settings.kitchen_front_min_reduction_m == pytest.approx(0.11)
    assert settings.kitchen_open_bar_enabled is True
    assert settings.kitchen_open_bar_min_leg_points == 7
    assert settings.kitchen_open_bar_leg_radius_m == pytest.approx(0.037)
    assert settings.kitchen_open_bar_slab_m == pytest.approx(0.051)
    assert settings.kitchen_open_bar_panel_clearance_m == pytest.approx(0.13)
    assert any("indoor_kitchen_front_depth.unexpected" in record.getMessage() for record in caplog.records)

    (tmp_path / "ortho_plan.yaml").write_text("{}\n", encoding="utf-8")
    defaults = plan_furniture_tidy._configured_settings()
    assert defaults.kitchen_front_depth_enabled is False and defaults.kitchen_open_bar_enabled is False
