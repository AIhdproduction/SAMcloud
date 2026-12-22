# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Viewer assets (model.glb + props.json) of the combined building IFC and the IFC viewer's default source."""

from __future__ import annotations

import json
from pathlib import Path

from samcloud.bim import ui_data
from samcloud.bim.building_export import ensure_building_viewer, export_building_ifc, main

from test_structure_building import _store_levels, _write_levels


def _building(root: Path) -> Path:
    return root / "products" / "bim" / "building"


def test_building_export_writes_glb_and_props_with_storeys(tmp_path: Path) -> None:
    _write_levels(tmp_path, 2)
    summary = export_building_ifc(tmp_path)
    assert summary is not None and summary["written"], summary
    assert (_building(tmp_path) / "model.glb").stat().st_size > 0
    props = json.loads((_building(tmp_path) / "props.json").read_text(encoding="utf-8"))
    storeys = {info.get("storey") for info in props["elements"].values()}
    assert len(storeys - {None}) == 2
    assert len(summary["viewer"]["storeys"]) == 2
    assert ui_data.has_building_viewer(tmp_path)
    _by_node, storey_list = ui_data.storey_index(props)
    assert len(storey_list) == 2


def test_ensure_building_viewer_rebuilds_from_existing_ifc(tmp_path: Path, capsys) -> None:
    _write_levels(tmp_path, 2)
    export_building_ifc(tmp_path)
    (_building(tmp_path) / "model.glb").unlink()
    assert main(["--project", str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["written"] and result["elements"] > 0 and len(result["storeys"]) == 2
    assert (_building(tmp_path) / "model.glb").is_file()


def _write_level_ifc(root: Path, key: str) -> Path:
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.scene_builder import build_scene
    from test_structure_ifc import make_plan

    path = root / "products" / "bim" / key / f"{root.name}_{key}.ifc"
    write_ifc(build_scene(make_plan()), path)
    return path


def test_single_level_project_gets_a_building_view(tmp_path: Path) -> None:
    import ifcopenshell

    _write_level_ifc(tmp_path, "level_1")
    result = ensure_building_viewer(tmp_path)
    assert result["written"] and result["levels"] == ["level_1"] and result["elements"] > 0
    assert len(result["storeys"]) == 1
    model = ifcopenshell.open(str(_building(tmp_path) / f"{tmp_path.name}.ifc"))
    assert len(model.by_type("IfcBuildingStorey")) == 1
    assert ui_data.has_building_viewer(tmp_path)
    assert len(ui_data.storey_index(ui_data.props(tmp_path, "building"))[1]) == 1  # storey panel stays hidden


def test_site_only_project_gets_a_building_view(tmp_path: Path) -> None:
    _write_level_ifc(tmp_path, "site")
    result = ensure_building_viewer(tmp_path)
    assert result["written"] and result["levels"] == ["site"]
    assert (_building(tmp_path) / "model.glb").is_file()


def test_project_without_level_ifc_writes_nothing(tmp_path: Path) -> None:
    _write_levels(tmp_path, 1)
    result = ensure_building_viewer(tmp_path)
    assert result["written"] is False
    assert not _building(tmp_path).exists()


def test_default_key_prefers_building_when_present(tmp_path: Path) -> None:
    folder = _building(tmp_path)
    folder.mkdir(parents=True)
    (folder / "model.glb").write_bytes(b"glb")
    (folder / "props.json").write_text(json.dumps({"elements": {"a": {"ifc_class": "IfcWall"}}}), encoding="utf-8")
    assert ui_data.default_ifc_key(tmp_path, "level_1") == "building"
    assert ui_data.default_ifc_key(tmp_path, None) == "building"
    assert ui_data.default_ifc_key(tmp_path, "level_1", choice="level_1") == "level_1"
    assert ui_data.default_ifc_key(tmp_path, "level_1", choice="building") == "building"


def test_default_key_falls_back_to_level_without_building(tmp_path: Path) -> None:
    assert not ui_data.has_building_viewer(tmp_path)
    assert ui_data.default_ifc_key(tmp_path, "level_1") == "level_1"
    assert ui_data.default_ifc_key(tmp_path, "level_1", choice="building") == "level_1"
    assert ui_data.default_ifc_key(tmp_path, None) is None


def _two_level_building(root: Path) -> dict[str, float]:
    """Two storeys with plans, level IFCs and the combined building; returns the stored floor heights."""
    from samcloud.bim.building_export import level_plan_models
    from samcloud.bim.export import export_level

    _write_levels(root, 2)
    floors = {plan.level_id: plan.floor_z for plan in level_plan_models(root)}
    _store_levels(root, floors)
    for key in floors:
        export_level(root, key)
    assert export_building_ifc(root)["levels"] == ["level_1", "level_2"]
    return floors


def _summary(root: Path) -> dict:
    return json.loads((_building(root) / "building.json").read_text(encoding="utf-8"))


def test_single_left_over_level_ifc_does_not_become_the_building(tmp_path: Path) -> None:
    _write_level_ifc(tmp_path, "level_2")
    _store_levels(tmp_path, {"level_1": 0.0})  # the valid storey has no IFC yet
    assert export_building_ifc(tmp_path) is None
    assert ensure_building_viewer(tmp_path)["written"] is False and not _building(tmp_path).exists()


def test_building_with_replaced_storeys_is_marked_until_the_next_export(tmp_path: Path, caplog) -> None:
    from samcloud.app.ifc_viewer import load_ifc_assets

    floors = _two_level_building(tmp_path)
    assert not ui_data.building_outdated(tmp_path) and not load_ifc_assets(tmp_path, "level_1", None, None).stale
    before = {path.name: path.read_bytes() for path in _building(tmp_path).iterdir() if path.name != "building.json"}
    # both storeys moved: no level IFC is valid any more
    _store_levels(tmp_path, {key: floor + 5.0 * 1000 for key, floor in floors.items()})
    caplog.clear()
    assert export_building_ifc(tmp_path) is None
    assert "level_1" in _summary(tmp_path)["outdated"] and _summary(tmp_path)["ifc"] == f"{tmp_path.name}.ifc"
    assert sum("building IFC is outdated" in record.getMessage() for record in caplog.records) == 1
    assert ui_data.building_outdated(tmp_path) and load_ifc_assets(tmp_path, "level_1", None, None).stale  # the card's warning
    result = ensure_building_viewer(tmp_path)
    assert result["written"] is False and "outdated" in result["reason"]
    assert {path.name: path.read_bytes() for path in _building(tmp_path).iterdir() if path.name != "building.json"} == before
    _store_levels(tmp_path, floors)
    assert export_building_ifc(tmp_path)["written"]
    assert "outdated" not in _summary(tmp_path) and not ui_data.building_outdated(tmp_path)


def test_building_is_not_marked_without_replaced_storeys(tmp_path: Path) -> None:
    """Two level IFCs without plan models: nothing to build, but the existing building model is still right."""
    floors = _two_level_building(tmp_path)
    for key in floors:
        (tmp_path / "products" / "dxf" / key / "ortho" / "plan_model.json").write_text("{}", encoding="utf-8")
    assert export_building_ifc(tmp_path) is None
    assert "outdated" not in _summary(tmp_path) and ensure_building_viewer(tmp_path)["written"]


def test_incompatible_plans_mark_the_existing_building_until_the_next_export(tmp_path: Path) -> None:
    from samcloud.app.ifc_viewer import load_ifc_assets
    from samcloud.bim.building_export import load_level_plan
    from samcloud.bim.plan_model import save_plan_model

    _two_level_building(tmp_path)
    folder = tmp_path / "products" / "dxf" / "level_2" / "ortho"
    plan = load_level_plan(tmp_path, "level_2")
    origin = plan.frame["origin"]
    plan.frame["origin"] = [value + 1.0 for value in origin]
    save_plan_model(plan, folder)
    for _run in range(2):  # a repeated failure keeps the mark
        result = export_building_ifc(tmp_path)
        assert result["written"] is False and "ifc" not in result and "different plan frame" in result["reason"]
        summary = _summary(tmp_path)
        assert summary["ifc"] == f"{tmp_path.name}.ifc" and summary["levels"] == ["level_1", "level_2"]
        assert summary["written"] is False and summary["outdated"] == result["reason"]
        assert load_ifc_assets(tmp_path, "level_1", None, None).stale  # the card's warning
    plan.frame["origin"] = origin
    save_plan_model(plan, folder)
    assert export_building_ifc(tmp_path)["written"]
    assert "outdated" not in _summary(tmp_path) and not load_ifc_assets(tmp_path, "level_1", None, None).stale


def test_incompatible_plans_without_a_building_are_not_marked(tmp_path: Path) -> None:
    from samcloud.bim.building_export import load_level_plan
    from samcloud.bim.plan_model import save_plan_model

    _write_levels(tmp_path, 2)
    plan = load_level_plan(tmp_path, "level_2")
    plan.frame["origin"] = [value + 1.0 for value in plan.frame["origin"]]
    save_plan_model(plan, tmp_path / "products" / "dxf" / "level_2" / "ortho")
    assert export_building_ifc(tmp_path)["written"] is False
    assert _summary(tmp_path)["levels"] == ["level_1", "level_2"] and not {"outdated", "ifc"} & set(_summary(tmp_path))
