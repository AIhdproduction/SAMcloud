# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Door plan symbol: thin true swing ARC plus a leaf drawn as a closed rectangle of real thickness."""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.dxf.config import load_dxf_config
from samcloud.dxf.las_source import Frame
from samcloud.dxf.result import BackgroundImage, DxfPlanResult, LayerStatus, expand_insert, vector_payload
from samcloud.dxf.writer import build_dxf_document
from samcloud.ortho.vector.indoor import Opening, opening_entities
from samcloud.ortho.vector.symbols import SYMBOLS, door_block_name, door_leaf_ratio, door_leaf_thickness_m, door_symbol, ensure_door_block

THICKNESS = 0.04


def _result(layers: dict[str, list[dict]], *, upm: float = 1.0) -> DxfPlanResult:
    frame = Frame(np.zeros(3, dtype=np.float64), 1.0, np.eye(3, dtype=np.float64))
    return DxfPlanResult(
        project_name="Door", level_name="EG", mode="indoor", profile_name="test", scale_factor=1.0, frame=frame,
        settings_fingerprint="x", layers=layers, statuses={name: LayerStatus(name, "ok", None, len(items)) for name, items in layers.items()},
        layer_colors={name: 7 for name in layers}, background=BackgroundImage(None, None, (0.0, 0.0, 20.0, 20.0)),
        fingerprint_inputs={"units_per_metre": upm}, blocks=sorted({str(e["name"]) for items in layers.values() for e in items if e.get("type") == "insert"}),
        variant="ortho",
    )


def _door(point: tuple[float, float], rotation: float, width: float, yscale_sign: float = 1.0) -> dict:
    return {"type": "insert", "name": "DOOR", "point": list(point), "rotation": rotation, "xscale": width, "yscale": yscale_sign * width,
            "attributes": {"LABEL": "Door"}, "_opening_center": [point[0], point[1]]}


def _leaf_thickness(points: list) -> float:
    """Short side of the (rotated) leaf rectangle."""
    rectangle = Polygon([(float(p[0]), float(p[1])) for p in points]).minimum_rotated_rectangle
    xs, ys = rectangle.exterior.coords.xy
    sides = [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(4)]
    return min(sides)


def _angle_mod(value: float) -> float:
    return value % 360.0


def test_config_ships_leaf_thickness_and_validates(tmp_path: Path) -> None:
    assert load_dxf_config().symbols.door_leaf_thickness_m == pytest.approx(THICKNESS)
    assert door_leaf_thickness_m() == pytest.approx(THICKNESS)
    bad = tmp_path / "dxf_export.yaml"
    bad.write_text("symbols:\n  door_leaf_thickness_m: -0.01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="door_leaf_thickness_m"):
        load_dxf_config(bad)


def test_door_block_geometry_is_true_arc_and_closed_leaf_rectangle() -> None:
    ratio = door_leaf_ratio(0.9, thickness_m=THICKNESS)
    assert ratio == pytest.approx(0.044)
    assert door_block_name(ratio) == "DOOR_T044"
    leaf, arc = door_symbol(ratio).entities
    assert arc == {"type": "arc", "center": [0.0, 0.0], "radius": 1.0, "start_angle": 0.0, "end_angle": 90.0}
    assert leaf["type"] == "polyline" and leaf["closed"] is True
    assert np.asarray(leaf["points"]).ravel() == pytest.approx([0.0, 0.0, 0.044, 0.0, 0.044, 1.0, 0.0, 1.0])
    # the static block (no width known) uses the same symbol for a 0.90 m door
    assert [entity["type"] for entity in SYMBOLS["DOOR"].entities] == ["polyline", "arc"]


def test_zero_thickness_falls_back_to_the_single_leaf_line() -> None:
    assert door_leaf_ratio(0.9, thickness_m=0.0) == 0.0 and door_block_name(0.0) == "DOOR"
    document = ezdxf.new("R2018")
    name = ensure_door_block(document, 0.9, thickness_m=0.0)
    assert name == "DOOR"
    assert [entity.dxftype() for entity in document.blocks[name] if entity.dxftype() != "ATTDEF"] == ["LINE", "ARC"]


@pytest.mark.parametrize(("rotation", "sign"), [(0.0, 1.0), (37.0, 1.0), (-179.35, 1.0), (90.0, -1.0), (215.0, -1.0)])
def test_dxf_door_is_arc_at_hinge_with_leaf_length_radius_and_thick_leaf(rotation: float, sign: float) -> None:
    width, hinge = 0.85, (3.0, 4.0)
    document = build_dxf_document(_result({"A-DOOR": [_door(hinge, rotation, width, sign)]}))
    inserts = [entity for entity in document.modelspace() if entity.dxftype() == "INSERT"]
    assert len(inserts) == 1 and inserts[0].dxf.layer == "A-DOOR"
    insert = inserts[0]
    assert insert.dxf.name == door_block_name(door_leaf_ratio(width)) and insert.dxf.name in document.blocks
    assert "DOOR" not in document.blocks  # only the variant that is used
    block = [entity.dxftype() for entity in document.blocks[insert.dxf.name] if entity.dxftype() != "ATTDEF"]
    assert block == ["LWPOLYLINE", "ARC"]
    assert {tag.dxf.tag for tag in document.blocks[insert.dxf.name].query("ATTDEF")} == {"LABEL", "H", "GLAZED"}
    parts = list(insert.virtual_entities())
    arcs = [entity for entity in parts if entity.dxftype() == "ARC"]
    leaves = [entity for entity in parts if entity.dxftype() == "LWPOLYLINE"]
    assert len(arcs) == 1 and len(leaves) == 1
    arc = arcs[0]
    centre = arc.ocs().to_wcs(arc.dxf.center)  # a mirrored insert gives an ARC with extrusion -Z (OCS)
    assert (centre.x, centre.y) == pytest.approx(hinge)  # centre = hinge
    assert arc.dxf.radius == pytest.approx(width)  # radius = leaf length
    assert arc.dxf.end_angle - arc.dxf.start_angle == pytest.approx(90.0)
    if sign > 0:
        assert (_angle_mod(arc.dxf.start_angle), _angle_mod(arc.dxf.end_angle)) == pytest.approx((_angle_mod(rotation), _angle_mod(rotation + 90.0)), abs=1e-6)
    # closed leaf along the insert x axis, open leaf along +-y: the swing runs from the one to the other (WCS)
    closed_dir, open_dir = rotation, rotation + 90.0 * sign

    def at(angle: float) -> np.ndarray:
        return np.asarray(hinge) + width * np.asarray((math.cos(math.radians(angle)), math.sin(math.radians(angle))))

    swing = [np.asarray((p.x, p.y)) for p in arc.flattening(0.0005)]
    assert all(float(np.linalg.norm(p - np.asarray(hinge))) == pytest.approx(width, abs=1e-6) for p in swing)
    assert {tuple(np.round(swing[0], 6)), tuple(np.round(swing[-1], 6))} == {tuple(np.round(at(closed_dir), 6)), tuple(np.round(at(open_dir), 6))}
    bisector = (at((closed_dir + open_dir) / 2.0) - np.asarray(hinge)) / width
    assert all(float((p - np.asarray(hinge)) @ bisector) >= width * math.cos(math.radians(45.0)) - 1e-6 for p in swing)  # the 90-degree sector
    leaf = leaves[0]
    assert leaf.closed
    points = [(v.x, v.y) for v in leaf.vertices_in_wcs()]  # OCS -> WCS (mirrored inserts)
    assert len(points) == 4
    assert _leaf_thickness(points) == pytest.approx(THICKNESS, abs=6e-4)
    tip = np.asarray(hinge) + width * np.asarray((math.cos(math.radians(open_dir)), math.sin(math.radians(open_dir))))
    assert min(math.dist(point, tip) for point in points) == pytest.approx(0.0, abs=1e-9)  # arc ends at the leaf tip


def test_leaf_thickness_uses_plan_units_per_metre() -> None:
    upm = 2.0
    document = build_dxf_document(_result({"A-DOOR": [_door((2.0, 2.0), 0.0, 0.9 * upm)]}, upm=upm))
    insert = next(entity for entity in document.modelspace() if entity.dxftype() == "INSERT")
    leaf = next(entity for entity in insert.virtual_entities() if entity.dxftype() == "LWPOLYLINE")
    assert _leaf_thickness([(p[0], p[1]) for p in leaf.get_points("xy")]) == pytest.approx(THICKNESS * upm, abs=2e-3)


def test_doors_of_different_width_get_their_own_leaf_variant() -> None:
    document = build_dxf_document(_result({"A-DOOR": [_door((0.0, 0.0), 0.0, 0.8), _door((5.0, 0.0), 0.0, 1.0), _door((9.0, 0.0), 0.0, 0.8)]}))
    names = [entity.dxf.name for entity in document.modelspace() if entity.dxftype() == "INSERT"]
    assert names == ["DOOR_T050", "DOOR_T040", "DOOR_T050"]


def test_viewer_payload_draws_the_door_as_arc_and_closed_rectangle() -> None:
    width, hinge = 0.9, (4.0, 1.0)
    payload = vector_payload(_result({"A-DOOR": [_door(hinge, 90.0, width)]}))
    layer = payload["layers"]["A-DOOR"]
    kinds = [entity["type"] for entity in layer["entities"]]
    assert kinds == ["polyline", "arc"]
    leaf, arc = layer["entities"]
    assert arc["center"] == pytest.approx(list(hinge)) and arc["radius"] == pytest.approx(width)
    assert (arc["start_angle"], arc["end_angle"]) == pytest.approx((90.0, 180.0))
    assert leaf["closed"] and _leaf_thickness(leaf["points"]) == pytest.approx(THICKNESS, abs=6e-4)
    # culling bounds contain the whole swing, not only the arc centre
    left, bottom, right, top = layer["bounds"]
    assert left <= hinge[0] - width + 1e-9 and top >= hinge[1] + width - 1e-9


def test_viewer_falls_back_to_a_fine_polyline_under_non_uniform_scale() -> None:
    entities = expand_insert({"type": "insert", "name": "DOOR", "point": [0.0, 0.0], "rotation": 0.0, "xscale": 1.0, "yscale": 2.0})
    swing = entities[1]
    assert swing["type"] == "polyline" and not swing["closed"]
    assert len(swing["points"]) >= 31  # at most 3 degrees per segment, not the old 2-segment polygon
    assert swing["points"][0] == pytest.approx([1.0, 0.0]) and swing["points"][-1] == pytest.approx([0.0, 2.0])


def test_overlay_does_not_pull_an_off_view_swing_to_the_border() -> None:
    from samcloud.dxf.overlay import render_dxf_rgba

    far = render_dxf_rgba(_result({"A-DOOR": [_door((-30.0, 25.0), 0.0, 0.9)]}), bounds=(0.0, 0.0, 4.0, 4.0), size=(200, 200))
    # the arc centre lies far outside: no arc is drawn (a clamped centre drew a full quarter circle at the corner); only the
    # clamped leaf polyline may leave a corner pixel, as every off-view polyline does
    assert int((far[..., 3] > 0).sum()) < 10
    near = render_dxf_rgba(_result({"A-DOOR": [_door((1.0, 1.0), 0.0, 0.9)]}), bounds=(0.0, 0.0, 4.0, 4.0), size=(200, 200))
    assert int((near[..., 3] > 0).sum()) > 50


@pytest.mark.parametrize(("hinge_side", "swing_side"), [("left", 1), ("left", -1), ("right", 1), ("right", -1)])
def test_indoor_door_swing_keeps_hinge_and_swing_side(hinge_side: str, swing_side: int) -> None:
    axis_angle = math.radians(30.0)
    axis = np.asarray((math.cos(axis_angle), math.sin(axis_angle)))
    normal = np.asarray((-axis[1], axis[0]))
    centre, width = np.asarray((5.0, 3.0)), 0.9
    opening = Opening("DOOR", (float(centre[0]), float(centre[1])), width, axis_angle, 0.2, leaf_detected=True, hinge_side=hinge_side, swing_side=swing_side)
    insert = next(entity for entity in opening_entities([opening]) if entity.get("type") == "insert")
    leaf, arc = expand_insert(insert)
    hinge = centre - axis * width / 2.0 if hinge_side == "left" else centre + axis * width / 2.0
    other_jamb = centre + axis * width / 2.0 if hinge_side == "left" else centre - axis * width / 2.0
    assert arc["type"] == "arc" and arc["center"] == pytest.approx(hinge.tolist()) and arc["radius"] == pytest.approx(width)
    ends = [np.asarray(arc["center"]) + width * np.asarray((math.cos(math.radians(a)), math.sin(math.radians(a)))) for a in (arc["start_angle"], arc["end_angle"])]
    open_tip = hinge + normal * swing_side * width
    assert sorted([float(np.linalg.norm(ends[0] - other_jamb)), float(np.linalg.norm(ends[1] - other_jamb))])[0] == pytest.approx(0.0, abs=1e-9)
    assert sorted([float(np.linalg.norm(ends[0] - open_tip)), float(np.linalg.norm(ends[1] - open_tip))])[0] == pytest.approx(0.0, abs=1e-9)
    # the leaf rectangle stands on the swing side, inside the opening, and reaches the open tip
    points = np.asarray(leaf["points"])
    assert leaf["closed"] and np.all((points - hinge) @ (normal * swing_side) >= -1e-9)
    assert np.all((points - hinge) @ (other_jamb - hinge) >= -1e-9)
    assert min(float(np.linalg.norm(point - open_tip)) for point in points) == pytest.approx(0.0, abs=1e-9)


def test_pointcloud_variant_swing_gets_arc_and_leaf_rectangle() -> None:
    from samcloud.dxf.geometry import opening_entities as pointcloud_openings

    spec = {"kind": "door", "start": [1.0, 0.0], "end": [1.9, 0.0], "direction": [1.0, 0.0], "width": 0.9, "center": [1.45, 0.0]}
    entities = pointcloud_openings([spec], swing_arc=True, leaf_thickness=THICKNESS)
    arcs = [entity for entity in entities if entity["type"] == "arc"]
    leaves = [entity for entity in entities if entity["type"] == "polyline"]
    assert len(arcs) == 1 and arcs[0]["center"] == pytest.approx([1.0, 0.0]) and arcs[0]["radius"] == pytest.approx(0.9)
    assert (arcs[0]["start_angle"], arcs[0]["end_angle"]) == pytest.approx((0.0, 90.0))
    assert len(leaves) == 1 and leaves[0]["closed"] and _leaf_thickness(leaves[0]["points"]) == pytest.approx(THICKNESS)
    assert not [entity for entity in pointcloud_openings([spec], swing_arc=False) if entity["type"] in ("arc", "polyline")]
    line_leaf = pointcloud_openings([spec], swing_arc=True, leaf_thickness=0.0)
    assert [entity["type"] for entity in line_leaf].count("line") == 3  # two jambs + the leaf line


def test_attributes_of_a_mirrored_door_lie_at_the_door() -> None:
    doors = [_door((60.0, 30.0), 20.0, 0.9, -1.0), _door((60.0, 40.0), 20.0, 0.9)]
    for door in doors:
        door["attributes"]["H"] = "2.05"
    document = build_dxf_document(_result({"A-DOOR": doors}))
    for insert in document.modelspace().query("INSERT"):
        assert insert.attribs
        for attrib in insert.attribs:
            assert attrib.dxf.extrusion.isclose((0, 0, 1))
            for name in ("insert", "align_point"):
                if attrib.dxf.hasattr(name):
                    assert (attrib.dxf.get(name) - insert.dxf.insert).magnitude < 2.0


def test_label_letters_keep_their_width_in_a_thin_wall() -> None:
    window = {"type": "insert", "name": "WINDOW", "point": [2.0, 1.0], "rotation": 0.0, "xscale": 1.8, "yscale": 0.05, "attributes": {"LABEL": "Window 1.80 m"}}
    document = build_dxf_document(_result({"A-GLAZ": [window], "A-DOOR": [_door((4.0, 1.0), 90.0, 0.9)]}))
    widths = [attrib.dxf.width for insert in document.modelspace().query("INSERT") for attrib in insert.attribs]
    assert len(widths) >= 2 and set(widths) == {1.0}
