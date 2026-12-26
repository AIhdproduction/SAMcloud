# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""IFC overlay in the dense point cloud viewer: model choice, IFC frame -> cloud transform, class list, i18n, page HTML/JS."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import trimesh

from samcloud.app import i18n, ifc_overlay, potree_viewer
from samcloud.app.state import state

ROTATION = [[0.9861033173403406, 0.1661331577067722, 0.0001464266104326165],
            [-0.16613320378429478, 0.9861032401994729, 0.00039782969560247757],
            [-7.829905143906548e-05, -0.0004166275044805465, 0.9999999101453866]]

INDOOR_IFC = """ISO-10303-21;
DATA;
#5=IFCPROPERTYSINGLEVALUE('Origin',$,IFCLABEL('[9.0,9.0,9.0]'),$);
#6=IFCPROPERTYSET('0aaa',$,'Pset_Other',$,(#5));
#21=IFCPROPERTYSINGLEVALUE('UnitsPerMetre',$,IFCREAL(2.),$);
#22=IFCPROPERTYSINGLEVALUE('ScaleFactor',$,IFCREAL(0.5),$);
#23=IFCPROPERTYSINGLEVALUE('Origin',$,IFCLABEL('[-7.0,-9.0,-0.0]'),$);
#24=IFCPROPERTYSINGLEVALUE('Rotation',$,IFCLABEL('ROT'),$);
#25=IFCPROPERTYSINGLEVALUE('Georeferenced',$,IFCLABEL('no'),$);
#29=IFCPROPERTYSET('2LYB',$,'SAMcloud_Frame',$,(#21,#22,#23,#24,#25));
ENDSEC;
END-ISO-10303-21;
""".replace("ROT", json.dumps(ROTATION, separators=(",", ":")))

OUTDOOR_IFC = """ISO-10303-21;
DATA;
#20=IFCMAPCONVERSION(#11,#19,2709100.,1228000.,422.,0.8,0.6,1.);
ENDSEC;
END-ISO-10303-21;
"""


def _write_model(project: Path, key: str, ifc_text: str, elements: dict, size: float = 1.0) -> Path:
    folder = project / "products" / "bim" / key
    folder.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for index, guid in enumerate(elements):
        box = trimesh.creation.box(extents=(size + index * 0.1, 0.4, 0.7))
        scene.add_geometry(box, node_name=guid, geom_name=guid)
    (folder / "model.glb").write_bytes(scene.export(file_type="glb"))
    (folder / f"p_{key}.ifc").write_text(ifc_text, encoding="utf-8")
    (folder / "props.json").write_text(json.dumps({"ifc_file": f"p_{key}.ifc", "origin_offset_yup": [0.0, 0.0, 0.0],
                                                   "elements": elements}), encoding="utf-8")
    return folder


INDOOR_ELEMENTS = {
    "W1": {"ifc_class": "IfcWall", "storey": "1"}, "W2": {"ifc_class": "IfcWall", "storey": "1"},
    "D1": {"ifc_class": "IfcDoor", "storey": "1"}, "S1": {"ifc_class": "IfcSpace", "storey": "1"},
    "F1": {"ifc_class": "IfcFurniture", "storey": "1"},
}
OUTDOOR_ELEMENTS = {
    "R1": {"ifc_class": "IfcRoof"}, "T1": {"ifc_class": "IfcGeographicElement", "name": "Baum 1"},
    "Z1": {"ifc_class": "IfcRailing", "name": "Zaun"}, "B1": {"ifc_class": "IfcWall", "name": "Fassade"},
}


@pytest.fixture
def language(monkeypatch):
    def use(value: str) -> None:
        monkeypatch.setattr(i18n, "_read_config_language", lambda: value)
        monkeypatch.setattr(i18n, "PREFERENCES_PATH", Path("does-not-exist") / "prefs.json", raising=False)
        i18n.reload_translations()
    yield use
    i18n.reload_translations()


def test_models_and_availability(tmp_path: Path) -> None:
    assert ifc_overlay.overlay_models(tmp_path) == [] and not ifc_overlay.overlay_available(tmp_path)
    assert ifc_overlay.overlay_config(tmp_path) is None and ifc_overlay.overlay_models(None) == []
    _write_model(tmp_path, "level_1", INDOOR_IFC, INDOOR_ELEMENTS)
    _write_model(tmp_path, "level_2", INDOOR_IFC, INDOOR_ELEMENTS, size=2.0)
    _write_model(tmp_path, "building", INDOOR_IFC, INDOOR_ELEMENTS, size=3.0)
    (tmp_path / "products" / "bim" / "openings_cache").mkdir()
    assert ifc_overlay.overlay_models(tmp_path) == ["building", "level_1", "level_2"]
    assert ifc_overlay.overlay_config(tmp_path)["endpoint"] == ifc_overlay.OVERLAY_ENDPOINT


def test_single_storey_building_copy_is_listed_once(tmp_path: Path) -> None:
    _write_model(tmp_path, "level_1", INDOOR_IFC, INDOOR_ELEMENTS)
    _write_model(tmp_path, "building", INDOOR_IFC, INDOOR_ELEMENTS)
    assert ifc_overlay.overlay_models(tmp_path) == ["building"]


def test_indoor_frame_is_read_from_the_samcloud_frame_pset_only(tmp_path: Path) -> None:
    path = tmp_path / "a.ifc"
    path.write_text(INDOOR_IFC, encoding="utf-8")
    frame = ifc_overlay.read_ifc_frame(path)["samcloud_frame"]
    assert frame["origin"] == [-7.0, -9.0, -0.0]  # not the 'Origin' of the other property set
    assert frame["scale"] == 0.5 and frame["units_per_metre"] == 2.0
    assert np.allclose(frame["rotation"], ROTATION)
    assert ifc_overlay.read_ifc_frame(path)["map_conversion"] is None
    assert ifc_overlay.read_ifc_frame(tmp_path / "missing.ifc") == {"map_conversion": None, "samcloud_frame": None}


def test_local_frame_matrix_inverts_the_plan_frame() -> None:
    from samcloud.dxf.las_source import Frame

    plan_frame = Frame(np.array([-7.0, -9.0, 0.3]), 0.5, np.array(ROTATION))
    cloud = np.array([[1.237, -3.41, 0.62], [-6.9, 4.4, 2.31], [0.01, 0.02, -0.15]])
    upm = 2.0
    ifc_metres = plan_frame.to_local(cloud) / upm
    matrix = ifc_overlay.local_frame_matrix({"origin": [-7.0, -9.0, 0.3], "rotation": ROTATION, "scale": 0.5, "units_per_metre": upm})
    back = (matrix[:3, :3] @ ifc_metres.T).T + matrix[:3, 3]
    assert np.allclose(back, cloud, atol=1e-9)


def test_glb_to_ifc_matrix_undoes_the_yup_conversion() -> None:
    ifc = np.array([12.3, -4.5, 2.7])
    offset = np.array([10.0, 2.0, 4.0])
    glb = np.array([ifc[0], ifc[2], -ifc[1]]) - offset
    matrix = ifc_overlay.glb_to_ifc_matrix(offset.tolist())
    assert np.allclose(matrix[:3, :3] @ glb + matrix[:3, 3], ifc)


def test_outdoor_frame_goes_through_map_conversion_and_georeference(tmp_path: Path, monkeypatch) -> None:
    _write_model(tmp_path, "site", OUTDOOR_IFC, OUTDOOR_ELEMENTS)
    seen = {}

    def fake_local_to_viewer(project, origin):
        seen["origin"] = list(origin)
        matrix = np.eye(4)
        matrix[:3, 3] = [100.0, 200.0, -400.0]
        return matrix.reshape(-1).tolist()

    monkeypatch.setattr(potree_viewer, "local_to_viewer_matrix", fake_local_to_viewer)
    matrix, kind = ifc_overlay.glb_to_cloud_matrix(tmp_path, "site")
    assert kind == "lv95" and seen["origin"] == [2709100.0, 1228000.0, 422.0]
    ifc = np.array([3.0, 4.0, 1.5])
    glb = np.array([ifc[0], ifc[2], -ifc[1]])
    out = matrix[:3, :3] @ glb + matrix[:3, 3]
    # IfcMapConversion with X axis (0.8, 0.6): E = 0.8 x - 0.6 y, N = 0.6 x + 0.8 y
    assert np.allclose(out, [0.8 * 3 - 0.6 * 4 + 100.0, 0.6 * 3 + 0.8 * 4 + 200.0, 1.5 - 400.0])


@pytest.mark.parametrize("crs", ["LOCAL", "EPSG:2056"])
def test_scan_ifc_is_moved_into_the_reduced_cloud(tmp_path: Path, crs: str) -> None:
    _write_model(tmp_path, "level_1", INDOOR_IFC, INDOOR_ELEMENTS)
    before = ifc_overlay.glb_to_cloud_matrix(tmp_path, "level_1")[0]
    shift = [2693980.0, 1272950.0, 380.0]
    (tmp_path / "products" / "georeference.json").write_text(json.dumps(
        {"method": "scan_translation", "crs": crs, "translation": shift}), encoding="utf-8")
    after = ifc_overlay.glb_to_cloud_matrix(tmp_path, "level_1")[0]
    assert np.allclose(before[:3, 3] - after[:3, 3], shift) and np.allclose(before[:3, :3], after[:3, :3])


def test_no_frame_and_no_georeference_fall_back_to_identity(tmp_path: Path) -> None:
    _write_model(tmp_path, "site", OUTDOOR_IFC, OUTDOOR_ELEMENTS)  # georeferenced IFC, project without georeference
    assert ifc_overlay.glb_to_cloud_matrix(tmp_path, "site")[1] == "identity"
    _write_model(tmp_path, "level_1", "ISO-10303-21;\nDATA;\nENDSEC;\n", INDOOR_ELEMENTS)
    assert ifc_overlay.glb_to_cloud_matrix(tmp_path, "level_1")[1] == "identity"


def test_indoor_class_list_counts_colours_and_languages(tmp_path: Path, language) -> None:
    _write_model(tmp_path, "level_1", INDOOR_IFC, INDOOR_ELEMENTS)
    language("de")
    payload = ifc_overlay.overlay_payload(tmp_path)
    assert payload["available"] and payload["key"] == "level_1" and payload["frame"] == "local"
    assert payload["glb_url"].startswith("/api/bim/level_1/model.glb?v=")
    assert len(payload["matrix"]) == 16 and payload["outdoor"] is False
    rows = {item["key"]: item for item in payload["categories"]}
    assert [item["key"] for item in payload["categories"]] == ["walls", "doors", "furniture", "spaces"]
    assert rows["walls"]["count"] == 2 and rows["walls"]["label"] == "Wände" and rows["walls"]["visible"] is True
    assert rows["spaces"]["visible"] is False  # hidden by default, as in the IFC viewer
    assert all(item["color"].startswith("#") for item in payload["categories"])
    assert payload["by_node"]["D1"] == "doors"
    language("en")
    rows = {item["key"]: item["label"] for item in ifc_overlay.overlay_payload(tmp_path)["categories"]}
    assert rows == {"walls": "Walls", "doors": "Doors", "furniture": "Furniture", "spaces": "Spaces"}


def test_outdoor_class_list_uses_outdoor_names(tmp_path: Path, language) -> None:
    _write_model(tmp_path, "site", OUTDOOR_IFC, OUTDOOR_ELEMENTS)
    language("en")
    payload = ifc_overlay.overlay_payload(tmp_path)
    labels = {item["key"]: item["label"] for item in payload["categories"]}
    assert payload["outdoor"] is True
    assert labels["roofs"] == "Roofs" and labels["fences"] == "Fences" and labels["trees"] == "Trees"
    assert all(item["visible"] for item in payload["categories"])
    assert payload["models"][0]["label"] == "Site (outdoor)"
    language("de")
    labels = {item["key"]: item["label"] for item in ifc_overlay.overlay_payload(tmp_path)["categories"]}
    assert labels["fences"] == "Zäune" and labels["trees"] == "Bäume"


def test_overlay_texts_exist_in_both_languages() -> None:
    keys = ("button", "tooltip", "classes", "model", "opacity", "all", "none", "loading", "failed", "unaligned", "site", "storey")
    for lang in ("de", "en"):
        catalogue = i18n.catalogue(lang)
        for key in keys:
            assert catalogue.get(f"viewer.ifc.{key}"), (lang, key)
    assert i18n.catalogue("de")["viewer.ifc.classes"] == "IFC-Klassen"
    assert i18n.catalogue("en")["viewer.ifc.classes"] == "IFC classes"


def test_button_and_script_only_with_an_ifc_model() -> None:
    plain = potree_viewer._viewer_config("dense", "t", [[1, 2, 3]])
    assert plain["show_ifc"] is False and plain["ifc_overlay"] is None
    assert 'data-action="ifc"' not in potree_viewer._html("x")
    script = potree_viewer._script(plain)
    assert "GLTFLoader" not in script and "__IFC_OVERLAY__" not in script
    overlay = {"endpoint": ifc_overlay.OVERLAY_ENDPOINT, "loader_url": ifc_overlay.GLTF_LOADER_URL, "opacity": 0.6}
    config = potree_viewer._viewer_config("dense", "t", [[1, 2, 3]], ifc_overlay=overlay)
    assert config["show_ifc"] is True
    html_text = potree_viewer._html("x", show_ifc=True)
    assert 'data-action="ifc"' in html_text and 'class="sam-potree-ifc"' in html_text
    script = potree_viewer._script(config)
    assert "render.pass.scene" in script and "loaderModule = await import(ifcConfig.loader_url)" in script
    # lazy: the model is only requested from the IFC button handler, never at start
    assert script.index("ifcButton.addEventListener") < script.index("loadModel(null)")
    assert "__IFC_OVERLAY__" not in script
    # sparse viewers never get the overlay
    assert potree_viewer._viewer_config("sparse", "t", [], ifc_overlay=overlay)["show_ifc"] is False


def test_render_shows_button_for_projects_with_ifc(monkeypatch, tmp_path: Path) -> None:
    html_calls: list[str] = []
    body_calls: list[str] = []

    class _Element:
        def classes(self, *_args, **_kwargs):
            return self

    fake = MagicMock()
    fake.html.side_effect = lambda content, sanitize=False: (html_calls.append(content), _Element())[1]
    fake.add_body_html.side_effect = body_calls.append
    monkeypatch.setattr(potree_viewer, "ui", fake)
    monkeypatch.setattr(ifc_overlay, "register_overlay_routes", lambda: None)
    monkeypatch.setattr(state, "active_project_directory", tmp_path, raising=False)
    potree_viewer.render_potree_viewer("dense", title="t", class_colors=[[1, 2, 3]])
    assert 'data-action="ifc"' not in html_calls[-1] and "GLTFLoader" not in body_calls[-1]
    _write_model(tmp_path, "level_1", INDOOR_IFC, INDOOR_ELEMENTS)
    potree_viewer.render_potree_viewer("dense", title="t", class_colors=[[1, 2, 3]])
    assert 'data-action="ifc"' in html_calls[-1] and ifc_overlay.OVERLAY_ENDPOINT in body_calls[-1]
    potree_viewer.render_potree_viewer("sparse", title="t", class_colors=[[1, 2, 3]])
    assert 'data-action="ifc"' not in html_calls[-1]


def test_models_of_replaced_storeys_are_not_listed(tmp_path: Path) -> None:
    from samcloud.bim.building_export import level_plan_models
    from test_structure_building import _store_levels, _write_levels

    _write_levels(tmp_path, 2)
    floors = {plan.level_id: plan.floor_z for plan in level_plan_models(tmp_path)}
    for index, key in enumerate(("building", "site", "level_1", "level_2", "level_3"), 1):
        _write_model(tmp_path, key, INDOOR_IFC, INDOOR_ELEMENTS, size=float(index))
    everything = ["building", "site", "level_1", "level_2", "level_3"]
    assert ifc_overlay.overlay_models(tmp_path) == everything  # no stored storeys: as before
    _store_levels(tmp_path, {**floors, "level_3": None})  # stored, without a plan
    assert ifc_overlay.overlay_models(tmp_path) == everything
    _store_levels(tmp_path, floors)  # level_3 has no plan and is not stored any more
    assert ifc_overlay.overlay_models(tmp_path) == everything[:4]
    _store_levels(tmp_path, {**floors, "level_2": floors["level_2"] + 5000.0})
    assert ifc_overlay.overlay_models(tmp_path) == everything[:3]
    assert ifc_overlay.overlay_payload(tmp_path, "level_2")["key"] == "building"


@pytest.mark.parametrize("levels", ["[1]", '[1, {"id": "level_1", "floor_z": 0.0}]'])
def test_malformed_plan_and_state_files_do_not_break_overlay_and_share(tmp_path: Path, levels: str) -> None:
    from samcloud.bim.building_export import level_plan_models
    from samcloud.share.project import find_project_outputs

    _write_model(tmp_path, "level_1", INDOOR_IFC, INDOOR_ELEMENTS)
    folder = tmp_path / "products" / "dxf" / "level_1" / "ortho"
    folder.mkdir(parents=True)
    (tmp_path / "products" / "dxf" / "state.json").write_text(f'{{"levels": {levels}}}', encoding="utf-8")
    for content in ("[]", "1", '{"schema_version": []}'):
        (folder / "plan_model.json").write_text(content, encoding="utf-8")
        assert level_plan_models(tmp_path) == []
        assert ifc_overlay.overlay_models(tmp_path) == ["level_1"] and ifc_overlay.overlay_available(tmp_path)
        assert [level.key for level in find_project_outputs(tmp_path)] == ["level_1"]
