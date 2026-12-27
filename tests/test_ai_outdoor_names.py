# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``rename_element`` on a site: the given name reaches the DXF, the IFC and the viewer, also after a recompute."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import ezdxf
import ifcopenshell
import ifcopenshell.util.element
import pytest

from assistant_outdoor_synthetic import TREE_1, copy_project, renumbered_recompute, run_scene_step
from samcloud.assistant.domains.outdoor import OutdoorDomain
from samcloud.assistant.domains.outdoor_scene import origin_offset
from samcloud.assistant.edits import EditError, EditOp
from samcloud.assistant.history import History
from samcloud.drone import run_environment as env
from samcloud.drone.contracts import load_drone_config

NAMES = {TREE_1["id"]: ("Dorflinde", "Village lime"), "fence-0": ("Weidezaun", "Pasture fence"),
         "site-wall-0": ("Stützmauer Süd", "South wall"), "building-1": ("Scheune", "Barn"),
         "manhole-0": ("Regenschacht", "Storm drain")}


def _exports(project: Path, folder: Path):
    from samcloud.assistant.domains.outdoor_qa import frame_of

    with (project / "products" / "environment" / "cache" / "scene.pkl").open("rb") as handle:
        data = pickle.load(handle)
    folder.mkdir()
    env.write_cad_exports(data["scene"], data["dxf"], frame_of(data["scene"]), load_drone_config(), folder / "o.ifc", folder / "o.dxf")
    texts = [entity.dxf.text for entity in ezdxf.readfile(folder / "o.dxf").modelspace().query("TEXT")]
    return data["scene"], texts, ifcopenshell.open(str(folder / "o.ifc"))


def _ids(scene) -> dict[str, str]:
    """{kind: id} of one element per named kind."""
    first: dict[str, str] = {}
    for element in scene.elements.values():
        first.setdefault(element.kind.value, element.id)
    return first


def test_names_reach_dxf_ifc_and_viewer_and_survive_a_recompute(tmp_path: Path) -> None:
    from samcloud.app.ifc_viewer import element_display_name

    project = copy_project(tmp_path)
    domain = OutdoorDomain(project, "site", mode="outdoor")
    assert domain.protect_visible  # a new name is no change of a visible object
    base = domain.load_base()
    ids = _ids(base)
    names = {"tree": NAMES[TREE_1["id"]], "fence": NAMES["fence-0"], "site_wall": NAMES["site-wall-0"],
             "building": NAMES["building-1"], "manhole": NAMES["manhole-0"]}
    ids["tree"] = TREE_1["id"]
    assert set(names) <= set(ids)
    before = {kind: base.elements[ids[kind]].params.model_dump_json() for kind in names}
    proposal = domain.new_proposal(base)
    for kind, (german, english) in names.items():
        proposal.apply(EditOp("rename_element", ids[kind], {"name_de": german, "name_en": english}), cloud=None)
    for kind, pair in names.items():  # nothing but the name
        assert proposal.scene.elements[ids[kind]].params.model_dump_json() == before[kind]
    assert any("Dorflinde" in json.dumps(row, ensure_ascii=False, default=str) for row in proposal.summary())
    History.load(project, "site", domain.history_backend()).accept(proposal, prompt="synthetic", provider="fake", model="fake")

    run_scene_step(project)
    for folder, recompute in (("a", False), ("b", True)):  # the recompute gives other ids
        if recompute:
            renumbered_recompute(project)
        scene, texts, ifc = _exports(project, tmp_path / folder)
        products = {product.Name: product for product in ifc.by_type("IfcProduct") if product.Name}
        for kind, (german, english) in names.items():
            assert any(german in text or english in text for text in texts), (folder, kind, texts)
            assert german in products, (folder, kind, sorted(products))
            flat = {key: value for pset in ifcopenshell.util.element.get_psets(products[german]).values() for key, value in pset.items()}
            assert (flat["NameDE"], flat["NameEN"]) == (german, english)
            info = {"name": german, "properties": {}, "psets": ifcopenshell.util.element.get_psets(products[german])}
            assert element_display_name(info, "de") == german and element_display_name(info, "en") == english
        roof = next(product for product in ifc.by_type("IfcRoof") if product.Name.startswith("Scheune"))
        info = {"name": roof.Name, "psets": ifcopenshell.util.element.get_psets(roof)}
        assert (element_display_name(info, "de"), element_display_name(info, "en")) == ("Scheune Dach", "Barn roof")
        if recompute:
            assert TREE_1["id"] not in scene.elements


def test_english_drawing_shows_the_english_name(tmp_path: Path) -> None:
    from samcloud.dxf.text_language import element_names
    from samcloud.outdoor_model.labels import label_entities

    project = copy_project(tmp_path)
    domain = OutdoorDomain(project, "site", mode="outdoor")
    base = domain.load_base()
    ids = _ids(base)
    from samcloud.assistant.domains.outdoor_qa import frame_of

    plain = [entity for rows in label_entities(base.elements.values(), frame_of(base)).values() for entity in rows]
    assert not [entity for entity in plain if "_names" in entity]  # automatic labels keep their rule
    proposal = domain.new_proposal(base)
    proposal.apply(EditOp("rename_element", ids["building"], {"name_de": "Scheune", "name_en": "Barn"}), cloud=None)
    proposal.apply(EditOp("rename_element", ids["tree"], {"name_de": "Linde", "name_en": "Lime"}), cloud=None)
    entities = [entity for rows in label_entities(proposal.scene.elements.values(), frame_of(base)).values() for entity in rows]
    given = {entity["text"]: entity["_names"] for entity in entities if "_names" in entity}
    assert given == {"Scheune": element_names("Scheune", "Barn"), "Linde": element_names("Linde", "Lime")}
    assert len(entities) == len(plain) + 1  # the tree had no text, the building keeps its number of lines


def test_bad_names_and_targets_are_refused(tmp_path: Path) -> None:
    domain = OutdoorDomain(copy_project(tmp_path), "site", mode="outdoor")
    base = domain.load_base()
    ids = _ids(base)
    proposal = domain.new_proposal(base)
    assert origin_offset(proposal.scene) is not None
    good = {"name_de": "Linde", "name_en": "Lime"}
    for target, params in ((ids["terrain"], good), ("gone", good), (ids["tree"], {"name_de": "", "name_en": "Lime"}),
                           (ids["tree"], {"name_de": "L" * 60, "name_en": "Lime"})):
        with pytest.raises(EditError):
            proposal.apply(EditOp("rename_element", target, params), cloud=None)
    proposal.apply(EditOp("rename_element", ids["tree"], good), cloud=None)
    with pytest.raises(EditError):  # the same name again
        proposal.apply(EditOp("rename_element", ids["tree"], good), cloud=None)
