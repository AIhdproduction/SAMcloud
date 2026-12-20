# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Regression coverage for visible, readable indoor opening labels."""

from __future__ import annotations

import numpy as np
import pytest

from samcloud.dxf.las_source import Frame
from samcloud.dxf.result import BackgroundImage, DxfPlanResult, LayerStatus
from samcloud.dxf.writer import OPENING_LABEL_TEXT_HEIGHT_M, build_dxf_document


def _result(layers: dict[str, list[dict]]) -> DxfPlanResult:
    frame = Frame(np.zeros(3, dtype=np.float64), 1.0, np.eye(3, dtype=np.float64))
    return DxfPlanResult(
        project_name="Openings", level_name="EG", mode="indoor", profile_name="test", scale_factor=1.0, frame=frame,
        settings_fingerprint="x", layers=layers, statuses={name: LayerStatus(name, "ok", None, len(items)) for name, items in layers.items()},
        layer_colors={name: 7 for name in layers}, background=BackgroundImage(None, None, (0.0, 0.0, 20.0, 20.0)),
        fingerprint_inputs={"units_per_metre": 1.0}, blocks=["DOOR", "WINDOW"], variant="ortho",
    )


def _insert(document, name: str):
    return next(entity for entity in document.modelspace().query("INSERT") if entity.dxf.name.startswith(name))


def _attrib(insert, tag: str):
    return next(attrib for attrib in insert.attribs if attrib.dxf.tag == tag)


def _attdef(document, block_name: str, tag: str):
    return next(attdef for attdef in document.blocks[block_name].query("ATTDEF") if attdef.dxf.tag == tag)


def test_door_label_attdef_and_attrib_are_visible_on_the_door_layer() -> None:
    document = build_dxf_document(_result({"A-DOOR": [{
        "type": "insert", "name": "DOOR", "point": [2.0, 3.0], "rotation": 0.0, "xscale": 0.9, "yscale": 0.9,
        "attributes": {"LABEL": "Door 0.90 m", "H": "2.05", "GLAZED": "1"},
    }]}))

    insert = _insert(document, "DOOR")
    label = _attrib(insert, "LABEL")
    assert not _attdef(document, insert.dxf.name, "LABEL").is_invisible
    assert not label.is_invisible and label.dxf.text == "Door 0.90 m"
    assert label.dxf.layer == insert.dxf.layer == "A-DOOR"
    assert label.dxf.height == pytest.approx(OPENING_LABEL_TEXT_HEIGHT_M)


def test_window_label_attdef_and_attrib_are_visible_on_the_window_layer() -> None:
    document = build_dxf_document(_result({"A-WIND": [{
        "type": "insert", "name": "WINDOW", "point": [6.0, 3.0], "rotation": 0.0, "xscale": 1.2, "yscale": -0.25,
        "attributes": {"LABEL": "Window 1.20 m", "BRH": "0.90", "STH": "2.10", "MULLIONS": "1"},
    }]}))

    insert = _insert(document, "WINDOW")
    label = _attrib(insert, "LABEL")
    assert not _attdef(document, "WINDOW", "LABEL").is_invisible
    assert not label.is_invisible and label.dxf.text == "Window 1.20 m"
    assert label.dxf.layer == insert.dxf.layer == "A-WIND"
    assert label.dxf.height == pytest.approx(OPENING_LABEL_TEXT_HEIGHT_M)


def test_opening_metadata_attributes_remain_invisible() -> None:
    document = build_dxf_document(_result({
        "A-DOOR": [{"type": "insert", "name": "DOOR", "point": [2.0, 3.0], "rotation": 0.0, "xscale": 0.9, "yscale": 0.9,
                    "attributes": {"LABEL": "Door 0.90 m", "H": "2.05", "GLAZED": "1"}}],
        "A-WIND": [{"type": "insert", "name": "WINDOW", "point": [6.0, 3.0], "rotation": 0.0, "xscale": 1.2, "yscale": 0.25,
                    "attributes": {"LABEL": "Window 1.20 m", "BRH": "0.90", "STH": "2.10", "MULLIONS": "1"}}],
    }))

    for block_prefix, hidden_tags in (("DOOR", {"H", "GLAZED"}), ("WINDOW", {"BRH", "STH", "MULLIONS"})):
        insert = _insert(document, block_prefix)
        assert all(_attdef(document, insert.dxf.name, tag).is_invisible for tag in hidden_tags)
        assert all(_attrib(insert, tag).is_invisible for tag in hidden_tags)


def test_door_label_bounding_box_does_not_overlap_the_leaf_rectangle() -> None:
    document = build_dxf_document(_result({"A-DOOR": [{
        "type": "insert", "name": "DOOR", "point": [0.0, 0.0], "rotation": 0.0, "xscale": 0.9, "yscale": 0.9,
        "attributes": {"LABEL": "Door 0.90 m", "H": "2.05"},
    }]}))

    insert = _insert(document, "DOOR")
    leaf = next(entity for entity in insert.virtual_entities() if entity.dxftype() == "LWPOLYLINE")
    leaf_points = np.asarray([(point[0], point[1]) for point in leaf.get_points("xy")])
    leaf_box = (leaf_points[:, 0].min(), leaf_points[:, 1].min(), leaf_points[:, 0].max(), leaf_points[:, 1].max())
    label = _attrib(insert, "LABEL")
    # This deliberately overestimates the text width, so separation proves the actual text cannot cover the leaf.
    label_box = (label.dxf.insert.x, label.dxf.insert.y, label.dxf.insert.x + len(label.dxf.text) * label.dxf.height,
                 label.dxf.insert.y + label.dxf.height)

    assert label_box[3] < leaf_box[1] or label_box[1] > leaf_box[3] or label_box[2] < leaf_box[0] or label_box[0] > leaf_box[2]
