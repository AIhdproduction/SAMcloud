# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Viewer assets (model.glb + props.json) of the combined building IFC and the IFC viewer's default source."""

from __future__ import annotations

import json
from pathlib import Path

from samcloud.bim import ui_data
from samcloud.bim.building_export import ensure_building_viewer, export_building_ifc, main

from test_structure_building import _write_levels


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
