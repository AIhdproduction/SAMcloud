# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Optional experiment overlay (SAMCLOUD_CONFIG_OVERLAY) over the global config files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from samcloud.core import configuration
from samcloud.core.configuration import (
    CONFIG_OVERLAY_ENV,
    deep_merge,
    effective_config_file,
    load_global_config,
    load_yaml,
    write_config_overlay_report,
)


def _overlay(tmp_path: Path, content: dict, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "overlay.yml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    monkeypatch.setenv(CONFIG_OVERLAY_ENV, str(path))
    return path


def test_deep_merge_merges_mappings_and_replaces_the_rest() -> None:
    base = {"a": {"b": 1, "c": {"d": 2, "e": 3}}, "f": [1, 2], "g": 4}
    merged = deep_merge(base, {"a": {"c": {"e": 30, "x": 5}}, "f": [9], "h": {"i": 1}})

    assert merged == {
        "a": {"b": 1, "c": {"d": 2, "e": 30, "x": 5}},
        "f": [9],
        "g": 4,
        "h": {"i": 1},
    }
    assert base == {
        "a": {"b": 1, "c": {"d": 2, "e": 3}},
        "f": [1, 2],
        "g": 4,
    }  # input untouched


def test_without_overlay_files_load_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)

    assert load_global_config("colmap.yml") == load_yaml(
        configuration.CONFIG_DIRECTORY / "colmap.yml"
    )
    assert (
        effective_config_file("geometry.yml", tmp_path)
        == configuration.CONFIG_DIRECTORY / "geometry.yml"
    )
    assert write_config_overlay_report(tmp_path) is None and not list(
        tmp_path.iterdir()
    )


def test_overlay_deep_merges_into_colmap_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)
    original = load_global_config("colmap.yml")
    _overlay(
        tmp_path,
        {
            "colmap": {
                "dense_reconstruction": {
                    "surface_fusion": {
                        "debug_stage_masks": True,
                        "mirror_filter": {"fill_plane": True, "protect_band_m": 0.15},
                    }
                }
            }
        },
        monkeypatch,
    )

    merged = load_global_config("colmap.yml")
    fusion = merged["dense_reconstruction"]["surface_fusion"]
    before = original["dense_reconstruction"]["surface_fusion"]
    assert fusion["debug_stage_masks"] is True
    assert (
        fusion["mirror_filter"]["fill_plane"] is True
        and fusion["mirror_filter"]["protect_band_m"] == 0.15
    )
    # untouched keys of the nested mapping survive
    assert (
        fusion["mirror_filter"]["through_share"]
        == before["mirror_filter"]["through_share"]
    )
    assert fusion["voxel_m"] == before["voxel_m"]
    assert merged["features"] == original["features"]
    # other files without a section load unchanged
    assert load_global_config("geometry.yml") == load_yaml(
        configuration.CONFIG_DIRECTORY / "geometry.yml"
    )


def test_overlay_writes_merged_copies_for_subprocess_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.engine import pipeline

    overlay = _overlay(
        tmp_path,
        {
            "geometry": {"experiment_marker": 7},
            "class_profiles": {"indoor": {"enabled": False}},
        },
        monkeypatch,
    )
    reports = tmp_path / "reports"

    geometry = effective_config_file("geometry.yml", reports)
    assert geometry == reports / "config_overlay_geometry.yml"
    data = load_yaml(geometry)
    assert data["experiment_marker"] == 7
    assert (
        data["enabled_class_sets"]
        == load_yaml(configuration.CONFIG_DIRECTORY / "geometry.yml")[
            "enabled_class_sets"
        ]
    )
    arguments = pipeline._geometry_config_args(reports)
    assert arguments[:2] == ["--config", str(reports / "config_overlay_geometry.yml")]
    assert arguments[2:] == [
        "--class-profiles",
        str(reports / "config_overlay_class_profiles.yml"),
    ]

    report = write_config_overlay_report(reports)
    content = json.loads(report.read_text(encoding="utf-8"))
    assert Path(content["path"]) == overlay.resolve() and content["content"][
        "geometry"
    ] == {"experiment_marker": 7}


def test_pipeline_geometry_arguments_without_overlay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from samcloud.engine import pipeline

    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)
    assert pipeline._geometry_config_args(tmp_path) == [
        "--config",
        str(pipeline.PROJECT_ROOT / "config" / "geometry.yml"),
    ]
    assert pipeline._overlay_config_file("class_profiles.yml", tmp_path) is None


def test_missing_overlay_file_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CONFIG_OVERLAY_ENV, str(tmp_path / "missing.yml"))
    with pytest.raises(FileNotFoundError):
        load_global_config("colmap.yml")


def test_overlay_section_must_be_a_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _overlay(tmp_path, {"colmap": [1, 2]}, monkeypatch)
    with pytest.raises(ValueError, match="mapping"):
        load_global_config("colmap.yml")


def test_ortho_and_clean_plan_settings_honour_the_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.ortho.config import load_ortho_config
    from samcloud.ortho.plan import load_clean_plan_settings

    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)
    ortho, plan = load_ortho_config(), load_clean_plan_settings()
    _overlay(
        tmp_path,
        {
            "ortho": {"grid_align_m": 0.12},
            "ortho_plan": {
                "walls": {
                    "weak_pairs_exterior": not plan.walls.weak_pairs_exterior,
                    "glazed_partition_min_posts": 5,
                }
            },
        },
        monkeypatch,
    )

    merged_ortho, merged_plan = load_ortho_config(), load_clean_plan_settings()
    assert merged_ortho.grid_align_m == pytest.approx(0.12)
    assert (
        merged_ortho.pixel_size_indoor == ortho.pixel_size_indoor
    )  # untouched keys survive
    assert merged_plan.walls.weak_pairs_exterior is (not plan.walls.weak_pairs_exterior)
    assert merged_plan.walls.glazed_partition_min_posts == 5
    assert merged_plan.walls.glazed_partitions == plan.walls.glazed_partitions
    assert merged_plan.indoor_kitchen_run == plan.indoor_kitchen_run
    # an explicit file is read as it is (no overlay)
    explicit = tmp_path / "ortho.yaml"
    explicit.write_text("grid_align_m: 0.0\n", encoding="utf-8")
    assert load_ortho_config(explicit).grid_align_m == 0.0
    explicit_plan = tmp_path / "ortho_plan.yaml"
    explicit_plan.write_text(
        "clean_plan: {}\nwalls: {weak_pairs_exterior: true}\n", encoding="utf-8"
    )
    assert load_clean_plan_settings(explicit_plan).walls.weak_pairs_exterior is True


_BIM_OVERLAY = {
    "bim_openings": {"classify": {"weak_door_needs_wall": True}},
    "bim_export": {"defaults": {"door_head_m": 2.05}},
    "bim_scene": {"walls": {"dedup": {"chain_gap_m": 0.06}}},
    "ortho_plan": {
        "walls": {"room_edge_flucht_m": 0},
        "indoor_builtin_fronts": {"stub_bridge_m": 0},
        "plan_furniture_tidy": {"enabled": False},
    },
}


def test_bim_and_plan_loaders_honour_the_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.bim.openings3d.config import config_hash, load_openings_config
    from samcloud.bim.plan_model import load_bim_export_config
    from samcloud.bim.scene_builder import load_scene_config
    from samcloud.ortho.plan import load_clean_plan_settings
    from samcloud.ortho.vector.plan_furniture_tidy import _configured_settings

    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)
    base_hash = config_hash(load_openings_config())
    raw_export = load_yaml(configuration.CONFIG_DIRECTORY / "bim_export.yaml")
    raw_scene = load_yaml(configuration.CONFIG_DIRECTORY / "bim_scene.yaml")

    _overlay(tmp_path, _BIM_OVERLAY, monkeypatch)

    openings = load_openings_config()
    assert openings.classify.weak_door_needs_wall is True
    assert config_hash(openings) != base_hash  # the fingerprint follows the overlay

    exported = load_bim_export_config()
    assert exported["defaults"]["door_head_m"] == pytest.approx(2.05)
    assert (
        exported["defaults"]["window_sill_m"] == raw_export["defaults"]["window_sill_m"]
    )  # untouched key survives

    scene = load_scene_config()
    assert scene["walls"]["dedup"]["chain_gap_m"] == pytest.approx(0.06)
    assert (
        scene["walls"]["dedup"]["max_angle_deg"]
        == raw_scene["walls"]["dedup"]["max_angle_deg"]
    )

    assert _configured_settings().enabled is False
    plan = load_clean_plan_settings()
    assert plan.indoor_builtin_fronts.stub_bridge_m == 0
    assert plan.walls.room_edge_flucht_m == 0

    # explicit files are read as they are (no overlay)
    explicit_openings = tmp_path / "bim_openings_explicit.yaml"
    explicit_openings.write_text(
        yaml.safe_dump({"classify": {"weak_door_needs_wall": False}}), encoding="utf-8"
    )
    assert (
        load_openings_config(explicit_openings).classify.weak_door_needs_wall is False
    )
    explicit_export = tmp_path / "bim_export_explicit.yaml"
    explicit_export.write_text(
        yaml.safe_dump({"defaults": {"door_head_m": 1.5}}), encoding="utf-8"
    )
    assert load_bim_export_config(explicit_export)["defaults"][
        "door_head_m"
    ] == pytest.approx(1.5)


def test_bim_and_plan_loaders_without_overlay_match_the_raw_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.plan_model import load_bim_export_config
    from samcloud.bim.scene_builder import load_scene_config
    from samcloud.ortho.plan import load_clean_plan_settings
    from samcloud.ortho.vector.plan_furniture_tidy import _configured_settings

    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)

    raw_openings = load_yaml(configuration.CONFIG_DIRECTORY / "bim_openings.yaml")
    assert load_openings_config().to_dict() == raw_openings

    raw_export = load_yaml(configuration.CONFIG_DIRECTORY / "bim_export.yaml")
    assert (
        load_bim_export_config()["defaults"]["door_head_m"]
        == raw_export["defaults"]["door_head_m"]
    )

    raw_scene = load_yaml(configuration.CONFIG_DIRECTORY / "bim_scene.yaml")
    assert load_scene_config()["walls"]["dedup"] == raw_scene["walls"]["dedup"]

    raw_plan = load_yaml(configuration.CONFIG_DIRECTORY / "ortho_plan.yaml")
    plan = load_clean_plan_settings()
    assert plan.indoor_builtin_fronts.stub_bridge_m == float(
        raw_plan["indoor_builtin_fronts"]["stub_bridge_m"]
    )
    expected_enabled = bool(
        (raw_plan.get("plan_furniture_tidy") or {}).get("enabled", True)
    )
    assert _configured_settings().enabled is expected_enabled


def test_dxf_loaders_honour_the_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    from samcloud.dxf.config import load_dxf_config
    from samcloud.dxf.layers import load_layer_config

    monkeypatch.delenv(CONFIG_OVERLAY_ENV, raising=False)
    base_sync = load_dxf_config().plan_sync.enabled
    raw_layers = load_yaml(configuration.CONFIG_DIRECTORY / "dxf_layers.yaml")
    layers = copy.deepcopy(raw_layers["layers"])
    next(entry for entry in layers if entry["name"] == "A-WALL")["color"] = 200

    _overlay(
        tmp_path,
        {
            "dxf_export": {"plan_sync": {"enabled": not base_sync}},
            "dxf_layers": {"layers": layers},
        },
        monkeypatch,
    )

    assert load_dxf_config().plan_sync.enabled is (not base_sync)
    assert load_layer_config().by_name("A-WALL").color == 200

    # an explicit file is read as it is (no overlay)
    explicit = tmp_path / "dxf_export_explicit.yaml"
    explicit.write_text(
        yaml.safe_dump({"plan_sync": {"enabled": base_sync}}), encoding="utf-8"
    )
    assert load_dxf_config(explicit).plan_sync.enabled is base_sync
