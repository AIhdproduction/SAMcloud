# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Visible block labels in the dossier's DXF view (a) and no foreign IFC props for a site wall (b)."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import numpy as np

from samcloud.assistant.dossier import adapters
from samcloud.assistant.dossier.dxfsrc import load_linework


def test_visible_block_attributes_are_texts_of_the_dossier_dxf_view(tmp_path: Path) -> None:
    """Tree labels (KRONE / STAMM / HOEHE) and manhole levels are ATTRIBs of an INSERT: the dossier saw no label for them."""
    document = ezdxf.new("R2010")
    block = document.blocks.new("TREE")
    block.add_circle((0, 0), 1.0)
    block.add_attdef("KRONE", (0, 0), height=0.2)
    block.add_attdef("SECRET", (0, 0), height=0.2)
    insert = document.modelspace().add_blockref("TREE", (10.0, 20.0), dxfattribs={"layer": "S-TREE"})
    insert.add_attrib("KRONE", "CROWN=2.72 m", (12.0, 20.0))
    insert.add_attrib("SECRET", "hidden", (12.0, 21.0), dxfattribs={"flags": 1})  # invisible attribute = data, not a label
    path = tmp_path / "tree.dxf"
    document.saveas(path)

    texts = load_linework(path).texts

    assert [(round(x, 1), round(y, 1), text, layer) for x, y, text, layer in texts] == [(12.0, 20.0, "CROWN=2.72 m", "S-TREE")]


def test_a_site_wall_never_gets_the_ifc_props_of_another_element() -> None:
    """A GlobalId whose entry belongs to another element (stale / shared export) is not used for the wall."""
    own = {"ifc_class": "IfcWall", "name": "Mauer", "psets": {"SAMcloud_SiteWall": {"LV95_E": 1.0}, "Raumlot_Quality": {"ElementId": "site-wall-10"}}}
    foreign = {"ifc_class": "IfcWall", "name": "Mauer", "psets": {"SAMcloud_SiteWall": {"LV95_E": 99.0}, "Raumlot_Quality": {"ElementId": "site-wall-0"}}}
    adapter = adapters.OutdoorAdapter.__new__(adapters.OutdoorAdapter)
    adapter._props = {adapters_gid("site-wall-10"): foreign, "OTHER": own}
    item = adapters.Item(id="site-wall-10", kind="site_wall", type="site_wall", label="M1", ring=np.zeros((0, 2)), z=None,
                         extra={"name": "Mauer"})

    result = adapter.ifc(item)

    assert result["global_id"] == "OTHER"
    assert result["properties"]["SAMcloud_SiteWall.LV95_E"] == 1.0


def adapters_gid(element_id: str) -> str:
    from samcloud.assistant.domains.outdoor_selection import global_id_of

    return global_id_of(element_id)
