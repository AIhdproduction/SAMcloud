# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Round 7 civil package: road paint as class 82 (colour filter), yellow paint surfaces in DXF/IFC, curb OK/UK lines.

All scenes are synthetic: an asphalt plane with painted stripes, a TIN-draped IFC marking, a curb with 3D edge lines."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import ifcopenshell
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.model import CurbElement, CurbParams, MarkingElement, MarkingParams, Scene, TerrainElement, TerrainParams
from samcloud.classification.custom import global_classes_path, upgrade_classes_config
from samcloud.drone import contracts as c
from samcloud.drone import run_environment as run_env
from samcloud.dxf.las_source import Frame
from samcloud.dxf.result import BackgroundImage, DxfPlanResult
from samcloud.dxf.writer import build_dxf_document
from samcloud.engine.class_refine.context import RefineContext
from samcloud.engine.class_refine.rules import run_rules
from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.stage import class_names
from samcloud.environment.curb_edges import replace_curb_axes
from samcloud.environment.ortho_markings import paint_mask
from samcloud.environment.road_paint import paint_indices, paint_tones
from samcloud.terrain.tin import tin_sampler
from samcloud.outdoor_model import civil

E0, N0, H0 = 2_600_000.0, 1_200_000.0, 430.0
FRAME = c.LocalFrame(origin_lv95=(E0, N0, H0))
CFG = c.load_drone_config()
CONFIG = Path(__file__).resolve().parents[1] / "config"
OUT = class_names("outdoor")


# --------------------------------------------------------------------------- colour filter (paint evidence in the cloud)
def _road(seed=1, size=(12.0, 8.0), step=0.025):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(0, size[0], step), np.arange(0, size[1], step))
    xyz = np.column_stack([xs.ravel(), ys.ravel(), rng.normal(0, 0.004, xs.size)])
    rgb = np.tile(np.array([85.0, 85.0, 90.0]), (len(xyz), 1)) + rng.normal(0, 5, (len(xyz), 3))
    return xyz, rgb


def _where(xyz, x0, x1, y0, y1):
    return (xyz[:, 0] >= x0) & (xyz[:, 0] < x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y1)


def _painted_road():
    xyz, rgb = _road()
    zones = {
        "white": _where(xyz, 1, 9, 3.0, 3.12), "yellow": _where(xyz, 1, 9, 5.0, 5.12),
        "blue": _where(xyz, 1, 6, 6.5, 6.62), "red": _where(xyz, 7, 11, 6.5, 6.62),
        "slab": _where(xyz, 2, 5, 0.5, 2.5),      # large light concrete area: no paint
        "shadow": _where(xyz, 7, 9, 0.5, 2.5),    # dark patch: no paint
    }
    rgb[zones["white"]] = [235, 235, 230]
    rgb[zones["yellow"]] = [240, 200, 30]
    rgb[zones["blue"]] = [30, 70, 200]
    rgb[zones["red"]] = [200, 40, 40]
    rgb[zones["slab"]] = [190, 190, 190]
    rgb[zones["shadow"]] = [40, 40, 45]
    return xyz, np.clip(rgb, 0, 255).astype(np.uint8), zones


def test_paint_tones_names_white_yellow_blue_red_and_leaves_asphalt_and_grass():
    colours = np.array([[[235, 235, 230], [240, 200, 30], [30, 70, 200], [200, 40, 40], [85, 85, 90], [60, 140, 50]]], np.uint8)
    assert paint_tones(colours)[0].tolist() == [1, 2, 3, 4, 0, 0]


def test_paint_indices_find_all_four_paint_colours_but_not_concrete_slab_or_shadow():
    xyz, rgb, zones = _painted_road()
    found = np.zeros(len(xyz), bool)
    found[paint_indices(xyz, rgb, np.ones(len(xyz), bool))] = True
    for name in ("white", "yellow", "blue", "red"):
        assert found[zones[name]].mean() > 0.95, name
    assert not found[zones["slab"]].any() and not found[zones["shadow"]].any()
    assert not found[~np.any([zones[n] for n in zones], axis=0)].any()   # nothing on plain asphalt


def test_pale_strip_beside_an_unscanned_void_is_no_paint_but_the_same_stripe_inside_is():
    xyz, rgb, zones = _painted_road()
    edge = _where(xyz, 1, 9, 7.2, 7.5)                          # a pale 0.3 m strip with the unscanned void right behind it
    rgb[edge] = [235, 235, 230]
    keep = ~_where(xyz, 0, 12, 7.5, 8.0)
    found = np.zeros(len(xyz), bool)
    found[np.flatnonzero(keep)[paint_indices(xyz[keep], rgb[keep], np.ones(int(keep.sum()), bool))]] = True
    assert not found[edge].any() and found[zones["white"]].mean() > 0.95


def test_pale_strip_at_the_edge_of_the_scan_is_no_paint_but_the_same_stripe_inside_is():
    xyz, rgb, zones = _painted_road()
    edge = _where(xyz, 1, 9, 7.4, 7.5)                          # a pale strip, with the unscanned void right behind it
    rgb[edge] = [235, 235, 230]
    void = _where(xyz, 0, 12, 7.5, 8.0)
    keep = ~void
    found = np.zeros(len(xyz), bool)
    found[np.flatnonzero(keep)[paint_indices(xyz[keep], rgb[keep], np.ones(keep.sum(), bool))]] = True
    assert not found[edge].any() and found[zones["white"]].mean() > 0.95


def test_paint_indices_respect_the_eligible_surface_and_an_empty_selection():
    xyz, rgb, zones = _painted_road()
    eligible = ~zones["white"]                  # the white stripe lies on a class that may not carry paint
    found = np.zeros(len(xyz), bool)
    found[paint_indices(xyz, rgb, eligible)] = True
    assert not found[zones["white"]].any() and found[zones["yellow"]].mean() > 0.95
    assert len(paint_indices(xyz, rgb, np.zeros(len(xyz), bool))) == 0
    with pytest.raises(ValueError):
        paint_indices(xyz, rgb, eligible, {"cell_m": 0.5})


def _refine(xyz, rgb, labels, **params):
    sec = section_for(load_settings(), "outdoor")
    for name in sec["rules"]:
        sec["rules"][name] = {**sec["rules"][name], "enabled": name == "road_markings"}
    sec["rules"]["road_markings"].update(params)
    final, reports = run_rules(RefineContext(xyz, rgb, labels, OUT, None, sec, "outdoor"))
    return final, {r["rule"]: r for r in reports}


def test_road_markings_rule_labels_paint_on_hard_surfaces_only():
    xyz, rgb, zones = _painted_road()
    labels = np.full(len(xyz), OUT.index("road"), np.uint8)
    labels[zones["yellow"]] = OUT.index("vehicle")              # yellow bodywork is never road paint
    final, report = _refine(xyz, rgb, labels)
    marking = OUT.index("road marking")
    assert (final[zones["white"]] == marking).mean() > 0.95
    assert (final[zones["blue"]] == marking).mean() > 0.95
    assert not (final[zones["yellow"]] == marking).any()
    assert not (final[zones["slab"]] == marking).any()
    assert (final[~(zones["white"] | zones["blue"] | zones["red"] | zones["yellow"])] != marking).all()
    assert report["road_markings"]["changed_points"] == int((final == marking).sum())


def test_road_markings_rule_in_a_tilted_local_frame_estimates_its_own_ground_plane():
    xyz, rgb, zones = _painted_road()
    xyz = xyz[:, [0, 2, 1]]                                      # the vertical is not z: a capture without georeference
    labels = np.full(len(xyz), OUT.index("road"), np.uint8)
    marking = OUT.index("road marking")
    final, _ = _refine(xyz, rgb, labels, local_frame=True)
    assert (final[zones["white"]] == marking).mean() > 0.95
    assert not (final[zones["slab"]] == marking).any()


# --------------------------------------------------------------------------- class list (index = id, lists stay aligned)
def test_global_outdoor_class_lists_are_aligned_and_road_marking_is_last_with_code_82():
    config = json.loads(global_classes_path().read_text(encoding="utf-8"))
    count = len(config["outdoor"])
    assert config["outdoor"][-1].startswith("road marking")
    assert len(config["prompts"]["outdoor"]) == count
    for key in ("las_codes", "colors", "labels_de"):
        assert len(config[key]["outdoor"]) == count + 1, key     # entry 0 = unknown
    assert config["las_codes"]["outdoor"][-1] == 82
    assert config["colors"]["outdoor"][-1].upper() == "#FFEC00"   # visible yellow in the viewer
    assert len(set(config["las_codes"]["outdoor"])) == count + 1  # no code is used twice


def test_older_project_class_lists_get_road_marking_appended_without_moving_other_ids():
    reference = json.loads(global_classes_path().read_text(encoding="utf-8"))
    old = json.loads(json.dumps(reference))
    old["classes_revision"] = 2
    for key in ("las_codes", "colors", "labels_de"):
        old[key]["outdoor"].pop()
    old["outdoor"].pop()
    old["prompts"]["outdoor"].pop()
    upgraded = upgrade_classes_config(old, reference)
    assert upgraded["outdoor"] == reference["outdoor"]
    for key in ("las_codes", "colors", "labels_de"):
        assert upgraded[key]["outdoor"] == reference[key]["outdoor"], key
    assert upgraded["classes_revision"] == reference["classes_revision"]
    assert upgrade_classes_config(json.loads(json.dumps(upgraded)), reference)["outdoor"] == reference["outdoor"]  # idempotent


# --------------------------------------------------------------------------- yellow paint surfaces
def _marking_feature(footprint: Polygon, z=1.0, kind="polygon") -> civil.MarkingFeature:
    ring = np.asarray(footprint.exterior.coords)[:-1]
    return civil.MarkingFeature(0, kind, np.column_stack([ring, np.full(len(ring), z)]), True, footprint=footprint,
                                evidence=c.Evidence(points=500))


def _build(footprint: Polygon):
    elements, qa = civil.build_civil_elements([], [_marking_feature(footprint)], [], config=CFG)
    return [e for e in elements if isinstance(e, MarkingElement)], qa


def test_straight_stroke_becomes_its_minimum_rectangle():
    stroke = Polygon([(0, 0), (4.0, 0.004), (4.0, 0.13), (0.0, 0.126), (-0.003, 0.06)])  # slightly ragged measured edge
    fitted = civil._fit_paint(stroke)
    assert len(fitted.exterior.coords) == 5 and fitted.area == pytest.approx(4.0 * 0.127, rel=0.05)


def test_l_shaped_paint_keeps_its_measured_corner_instead_of_a_rectangle():
    shape = Polygon([(0, 0), (3, 0), (3, 0.12), (0.12, 0.12), (0.12, 2.0), (0, 2.0)])
    fitted = civil._fit_paint(shape)
    assert fitted.area == pytest.approx(shape.area, rel=0.05)
    assert fitted.hausdorff_distance(shape) <= 0.031


def test_paint_with_a_hole_keeps_the_hole_as_second_ring_in_element_and_dxf():
    footprint = Polygon(box(0, 0, 1.2, 1.0).exterior.coords, [box(0.4, 0.3, 0.8, 0.7).exterior.coords])  # ring of paint
    (element,), _ = _build(footprint)
    assert element.params.closed and len(element.params.holes) == 1
    layers = civil.to_dxf_entities([element], FRAME, config=CFG)
    rings = layers[civil.MARK_LAYER]
    assert len(rings) == 2 and all(r["type"] == "polyline3d" and r["closed"] for r in rings)
    result = DxfPlanResult("t", "site", "outdoor", None, 1.0, Frame(np.zeros(3)), "t", layers, {},
                           dict.fromkeys(layers, 7), BackgroundImage(None, None, (E0, N0, E0 + 10, N0 + 10)))
    doc = build_dxf_document(result)
    marks = doc.modelspace().query(f"*[layer=='{civil.MARK_LAYER}']")
    assert len(marks) == 2 and all(m.is_closed for m in marks)


def test_marking_layer_is_yellow_in_dxf_and_ifc_style():
    from samcloud.dxf.layers import load_layer_config
    assert load_layer_config().by_name("S-MARK").color == 2
    assert {"S-CURB-OK", "S-CURB-UK"} <= {layer["name"] for layer in
                                          __import__("yaml").safe_load((CONFIG / "dxf_layers.yaml").read_text(encoding="utf-8"))["outdoor_extra_layers"]}
    style = __import__("yaml").safe_load((CONFIG / "outdoor_style.yaml").read_text(encoding="utf-8"))["categories"]["marking"]
    assert style["rgb"] == [255, 255, 0] and style["aci"] == 2


def test_marking_features_of_class_82_points_give_a_closed_surface_with_hole():
    rng = np.random.default_rng(3)
    xs, ys = np.meshgrid(np.arange(0, 1.6, 0.02), np.arange(0, 1.4, 0.02))
    ring = ~((xs > 0.5) & (xs < 1.1) & (ys > 0.4) & (ys < 1.0))     # 0.36 m2 hole: above the 0.15 m2 that is filled
    xyz = np.column_stack([xs[ring], ys[ring], 1.0 + rng.normal(0, 0.002, ring.sum())])
    ps = c.PointSet(xyz=xyz, classes=np.full(len(xyz), c.ROAD_MARKING, np.uint16))
    (feature,) = [m for m in civil.marking_features(ps) if m.status == "ok"]
    assert feature.footprint is not None and len(feature.footprint.interiors) == 1
    assert feature.footprint.area == pytest.approx(1.6 * 1.4 - 0.6 * 0.6, rel=0.1)


# --------------------------------------------------------------------------- IFC surface above the TIN
def _tilted_tin():
    vertices = [(0.0, 0.0, 0.0), (6.0, 0.0, 0.6), (6.0, 6.0, 0.6), (0.0, 6.0, 0.0)]    # 10 % slope along x
    return vertices, [(0, 1, 2), (0, 2, 3)]


def test_ifc_marking_is_a_surface_with_hole_7mm_above_a_sloped_tin(tmp_path: Path) -> None:
    vertices, triangles = _tilted_tin()
    footprint = Polygon(box(1, 1, 5, 2).exterior.coords, [box(2, 1.3, 3, 1.7).exterior.coords])
    tin = c.LabeledTin(np.asarray(vertices), np.asarray(triangles), np.zeros(2, np.uint8))
    elements, _ = civil.build_civil_elements([], [_marking_feature(footprint, z=0.2)], [], config=CFG, surface=tin_sampler(tin))
    (marking,) = [e for e in elements if isinstance(e, MarkingElement)]
    scene = Scene()
    scene.add(TerrainElement(params=TerrainParams(vertices=vertices, triangles=triangles)))
    scene.add(marking)
    path = tmp_path / "paint.ifc"
    write_ifc(scene, path)
    file = ifcopenshell.open(str(path))
    (annotation,) = file.by_type("IfcAnnotation")
    assert annotation.ObjectType.startswith("Markierung")
    item = annotation.Representation.Representations[0].Items[0]
    assert item.is_a("IfcTriangulatedFaceSet")
    verts = np.asarray(item.Coordinates.CoordList, float)
    tri = verts[np.asarray(item.CoordIndex, int) - 1]
    area = 0.5 * np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                        - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1])).sum()
    assert area == pytest.approx(footprint.area, rel=0.02)                       # the hole stays open
    above = verts[:, 2] - 0.1 * verts[:, 0]                                       # the TIN rises 10 % along x
    assert above.min() == pytest.approx(civil.MARKING_LIFT_M, abs=0.002) and above.max() == pytest.approx(civil.MARKING_LIFT_M, abs=0.002)


# --------------------------------------------------------------------------- boundary clip and class transfer
def test_boundary_clip_keeps_the_hole_of_a_closed_marking_and_drops_outside_ones():
    footprint = Polygon(box(0, 0, 4, 1).exterior.coords, [box(1, 0.3, 1.5, 0.7).exterior.coords])
    (element,), _ = _build(footprint)
    counts = defaultdict(int)
    kept = run_env._clip_elements([element], box(-1, -1, 10, 10), counts)
    assert kept == [element] and not counts
    clipped = run_env._clip_elements([element], box(0.5, -1, 10, 2), counts)       # the cut passes through the hole
    (part,) = clipped
    shape = Polygon(part.params.points, part.params.holes)
    assert shape.area == pytest.approx(footprint.intersection(box(0.5, -1, 10, 2)).area, rel=0.02) and len(shape.interiors) == 1
    assert counts["markings_clipped"] == 1
    assert run_env._clip_elements([element], box(20, 20, 30, 30), counts) == [] and counts["markings_dropped"] == 1


def test_thinned_class_transfer_keeps_a_narrow_stripe_and_does_not_widen_it():
    rng = np.random.default_rng(4)
    xs, ys = np.meshgrid(np.arange(0, 2, 0.01), np.arange(0, 1, 0.01))
    xyz = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    classes = np.full(len(xyz), c.ROAD, np.uint16)
    stripe = (ys.ravel() > 0.49) & (ys.ravel() < 0.51)           # 2 cm wide
    classes[stripe] = c.ROAD_MARKING
    full = c.PointSet(xyz=xyz, classes=classes)
    keep = np.flatnonzero(rng.random(len(xyz)) < 0.05)           # a sparse working cloud misses most of the stripe
    keep = keep[~stripe[keep]]
    working = full.subset(keep)
    result = run_env._transfer_classes_nearest(full, working)
    assert np.array_equal(result.classes[stripe], classes[stripe])
    assert np.array_equal(result.classes[~stripe], classes[~stripe])


# --------------------------------------------------------------------------- ortho paint colours
def test_ortho_paint_mask_also_finds_blue_and_red_stripes():
    cell = 0.04
    n = 200
    rgb = np.full((n, n, 3), (85, 85, 90), np.uint8)
    rgb[95:105, 20:180] = (30, 70, 200)      # 0.4 m wide, 6.4 m long blue
    rgb[40:48, 20:180] = (200, 40, 40)
    valid = np.ones((n, n), bool)
    mask, colour = paint_mask(rgb, valid, valid, cell)
    assert mask[95:105, 30:170].mean() >= 0.85 and mask[40:48, 30:170].mean() >= 0.85
    assert (colour[95:105, 30:170][mask[95:105, 30:170]] == 3).mean() > 0.9      # blue
    assert (colour[40:48, 30:170][mask[40:48, 30:170]] == 4).mean() > 0.9       # red
    assert not mask[0:30].any()


# --------------------------------------------------------------------------- curb OK / UK
def _curb(length=10.0, top=0.15):
    axis = [(x, 0.0, top) for x in np.linspace(0, length, 11)]
    element = CurbElement(id="curb-1", params=CurbParams(axis=axis, foot_z=[0.0] * len(axis), road_side=1, width=0.12, height=top))
    layers = civil.to_dxf_entities([element], FRAME, config=CFG)
    return element, layers


def _edge(x0, x1, y, z):
    return [[(x0, y, z), (x1, y, z)]]


def test_slanted_curb_gets_ok_and_uk_lines_from_3d_edges_instead_of_a_centre_line():
    element, layers = _curb()
    assert len(layers["S-CURB"]) == 1
    lines = np.asarray([*[seg for x in range(10) for seg in _edge(x, x + 1, 0.0, 0.15)],       # top edge (OK)
                        *[seg for x in range(10) for seg in _edge(x, x + 1, 0.08, 0.0)]])     # foot edge on the road side (UK)
    replace_curb_axes(layers, [element], FRAME, lines, None, CFG)
    assert layers["S-CURB"] == []
    (ok,), (uk,) = layers["S-CURB-OK"], layers["S-CURB-UK"]
    ok_local, uk_local = (np.asarray(e["points"]) - [E0, N0, H0] for e in (ok, uk))
    assert np.abs(ok_local[:, 1]).max() < 0.01 and np.allclose(ok_local[:, 2], 0.15, atol=0.01)
    assert np.allclose(uk_local[:, 1], 0.08, atol=0.01) and np.allclose(uk_local[:, 2], 0.0, atol=0.01)
    assert np.ptp(ok_local[:, 0]) > 9.5 and ok["_element_id"] == uk["_element_id"] == "curb-1"
    assert all(not e["closed"] and e["type"] == "polyline3d" for e in (ok, uk))


def test_curb_without_matching_3d_edges_keeps_its_axis_and_gets_no_ok_uk():
    element, layers = _curb()
    original = [dict(e) for e in layers["S-CURB"]]
    replace_curb_axes(layers, [element], FRAME, np.empty((0, 2, 3)), None, CFG)
    assert layers["S-CURB"] == original and "S-CURB-OK" not in layers and "S-CURB-UK" not in layers
    far = np.asarray(_edge(0, 10, 3.0, 0.15) + _edge(0, 10, 3.1, 0.0))                      # edges 3 m away belong to something else
    replace_curb_axes(layers, [element], FRAME, far, None, CFG)
    assert layers["S-CURB"] == original and "S-CURB-OK" not in layers


def test_curb_gap_without_edges_stays_a_centre_line_between_two_ok_uk_runs():
    element, layers = _curb()
    segments = [s for x in (0, 1, 2, 3, 7, 8, 9) for s in (_edge(x, x + 1, 0.0, 0.15) + _edge(x, x + 1, 0.08, 0.0))]
    replace_curb_axes(layers, [element], FRAME, np.asarray(segments), None, CFG)
    assert len(layers["S-CURB-OK"]) == 2 and len(layers["S-CURB-UK"]) == 2
    (gap,) = layers["S-CURB"]
    gap_x = np.asarray(gap["points"])[:, 0] - E0
    assert gap_x.min() == pytest.approx(4.0, abs=0.2) and gap_x.max() == pytest.approx(7.0, abs=0.2)


def test_short_curb_gap_is_bridged_and_a_short_run_stays_an_axis():
    element, layers = _curb()
    edges = lambda x: _edge(x, x + 1, 0.0, 0.15) + _edge(x, x + 1, 0.08, 0.0)       # noqa: E731
    segments = [s for x in (0, 1, 2, 4, 5, 6) for s in edges(x)]                      # one 1 m hole at x = 3..4
    replace_curb_axes(layers, [element], FRAME, np.asarray(segments), None, CFG)
    assert len(layers["S-CURB-OK"]) == 1 and len(layers["S-CURB-UK"]) == 1
    ok = np.asarray(layers["S-CURB-OK"][0]["points"]) - [E0, N0, H0]
    assert np.ptp(ok[:, 0]) > 6.0 and np.abs(ok[:, 1]).max() < 0.01                  # continuous through the hole
    element, layers = _curb()
    replace_curb_axes(layers, [element], FRAME, np.asarray(_edge(0, 0.4, 0.0, 0.15) + _edge(0, 0.4, 0.08, 0.0)), None, CFG)  # 0.4 m is too little
    assert "S-CURB-OK" not in layers and len(layers["S-CURB"]) == 1


def test_a_short_run_of_stations_on_another_edge_does_not_cut_the_curb_line():
    element, layers = _curb()
    def both(x0, x1, shift=0.0):                      # OK (top) and UK (road side foot) edge between x0 and x1
        return _edge(x0, x1, shift, 0.15) + _edge(x0, x1, 0.08 + shift, 0.0)
    segments = [s for x0, x1 in ((0, 4), (4.3, 10)) for s in both(x0, x1)] + both(4.0, 4.3, 0.10)   # 0.3 m jump by 10 cm
    replace_curb_axes(layers, [element], FRAME, np.asarray(segments), None, CFG)
    assert len(layers["S-CURB-OK"]) == 1 and len(layers["S-CURB-UK"]) == 1 and layers["S-CURB"] == []


def _kerb_cloud(step=0.15, face=0.08, seed=7):
    """Class points of a slanted kerb along +x: back pavement and kerb top at z = step (y < 0), slanted face to y = face, road at z = 0."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(0, 10, 0.03), np.arange(-0.7, 0.7, 0.03))
    x, y = x.ravel(), y.ravel()
    z = np.where(y < 0, step, np.where(y < face, step * (1 - y / face), 0.0)) + rng.normal(0, 0.002, len(x))
    codes = np.where(y < -0.12, c.SIDEWALK, np.where(y < face, c.CURB, c.ROAD))
    spikes = rng.choice(len(x), 60, replace=False)
    z[spikes] += rng.uniform(0.1, 0.4, len(spikes))                           # clutter above the kerb
    return c.PointSet(xyz=np.column_stack([x, y, z]), classes=codes.astype(np.uint16))


def test_slanted_kerb_without_3d_edges_gets_ok_and_uk_from_the_point_cross_section():
    element, layers = _curb()
    replace_curb_axes(layers, [element], FRAME, None, None, CFG, points=_kerb_cloud())
    assert layers["S-CURB"] == []
    (ok,), (uk,) = layers["S-CURB-OK"], layers["S-CURB-UK"]
    ok_local, uk_local = (np.asarray(e["points"]) - [E0, N0, H0] for e in (ok, uk))
    assert np.abs(ok_local[:, 1]).max() < 0.04 and np.allclose(ok_local[:, 2], 0.15, atol=0.02)         # upper edge
    assert np.allclose(uk_local[:, 1], 0.08, atol=0.04) and np.allclose(uk_local[:, 2], 0.0, atol=0.02)  # lower edge on the road
    assert np.ptp(ok_local[:, 0]) > 9.0


def test_cross_section_finds_the_road_side_itself_and_flat_ground_gives_no_edges():
    element, layers = _curb()
    free = element.model_copy(update={"params": element.params.model_copy(update={"road_side": 0})})
    replace_curb_axes(layers, [free], FRAME, None, None, CFG, points=_kerb_cloud())
    assert len(layers["S-CURB-OK"]) == 1 and np.asarray(layers["S-CURB-UK"][0]["points"])[:, 1].mean() - N0 > 0.04
    element, layers = _curb()
    flat = _kerb_cloud(step=0.0)
    flat.xyz[:, 2] = np.random.default_rng(1).normal(0, 0.002, len(flat.xyz))
    original = [dict(e) for e in layers["S-CURB"]]
    replace_curb_axes(layers, [element], FRAME, None, None, CFG, points=flat)
    assert layers["S-CURB"] == original and "S-CURB-OK" not in layers


def _stripe_on(base, noise, seed=2):
    """A road of mean brightness ``base`` with a 12 cm stripe 30 grey levels brighter (less than the old fixed gain)."""
    rng = np.random.default_rng(seed)
    xyz, _ = _road(seed)
    rgb = np.repeat((base + rng.normal(0, noise, (len(xyz), 1))), 3, axis=1)
    stripe = _where(xyz, 1, 9, 3.0, 3.12)
    rgb[stripe] = base + 30
    return xyz, np.clip(rgb, 0, 255).astype(np.uint8), stripe


def test_white_gain_follows_the_local_brightness_spread_of_the_road():
    xyz, rgb, stripe = _stripe_on(175, 3)                          # worn, light and even road: a weak stripe is paint
    found = np.zeros(len(xyz), bool)
    found[paint_indices(xyz, rgb, np.ones(len(xyz), bool))] = True
    assert found[stripe].mean() > 0.9 and found[~stripe].sum() < 0.02 * stripe.sum()
    xyz, rgb, stripe = _stripe_on(175, 45)                         # mottled road: the same stripe vanishes in the spread
    found = np.zeros(len(xyz), bool)
    found[paint_indices(xyz, rgb, np.ones(len(xyz), bool))] = True
    assert found[stripe].sum() < 0.1 * stripe.sum()


def test_ragged_pale_patch_on_paving_is_no_marking_but_a_clean_painted_area_is():
    rng = np.random.default_rng(5)
    xyz, rgb = _road(5, size=(14.0, 8.0))
    paving = _where(xyz, 7, 13, 1, 7)
    blocks = rng.uniform(95, 190, (200, 200))                       # cobble-like cell-to-cell brightness
    ix, iy = (xyz[:, 0] / 0.12).astype(int), (xyz[:, 1] / 0.12).astype(int)
    rgb[paving] = blocks[iy[paving] % 200, ix[paving] % 200][:, None]
    patch = paving & (((xyz[:, 0] - 10) / 0.7) ** 2 + ((xyz[:, 1] - 4) / 0.35) ** 2 < 1 + 0.5 * rng.random(len(xyz)))
    rgb[patch] = 252
    area = _where(xyz, 1, 2.6, 2, 2.5)                              # a clean 1.6 x 0.5 m painted bar on asphalt
    rgb[area] = 235
    found = np.zeros(len(xyz), bool)
    found[paint_indices(xyz, np.clip(rgb, 0, 255).astype(np.uint8), np.ones(len(xyz), bool))] = True
    assert found[area].mean() > 0.9
    assert found[patch].sum() < 0.05 * patch.sum()


def test_sparse_cloud_gets_coarser_cells_so_a_dash_does_not_break_into_specks():
    rng = np.random.default_rng(8)
    xyz, rgb = _road(8, size=(12.0, 6.0), step=0.065)                  # ~240 points per m2
    dash = _where(xyz, 2, 8, 3.0, 3.2)
    rgb[dash] = 232
    rgb += rng.normal(0, 3, rgb.shape)
    found = np.zeros(len(xyz), bool)
    found[paint_indices(xyz, np.clip(rgb, 0, 255).astype(np.uint8), np.ones(len(xyz), bool))] = True
    assert found[dash].mean() > 0.8 and found[~dash].sum() < 0.05 * dash.sum()


def test_full_cloud_is_read_only_when_the_working_cloud_has_paint_points(tmp_path):
    import pickle

    xyz = np.zeros((3, 3))
    plain = c.PointSet(xyz=xyz, classes=np.array([c.ROAD, c.ROAD, c.GROUND], np.uint16))
    painted = c.PointSet(xyz=xyz, classes=np.array([c.ROAD, c.ROAD_MARKING, c.GROUND], np.uint16))
    full = c.PointSet(xyz=np.zeros((5, 3)), classes=np.full(5, c.ROAD_MARKING, np.uint16))
    (tmp_path / "load_full.pkl").write_bytes(b"not a pickle")                  # reading it would raise
    assert run_env._marking_source(plain, tmp_path) is plain
    with open(tmp_path / "load_full.pkl", "wb") as handle:
        pickle.dump((full, None), handle)
    assert run_env._marking_source(painted, tmp_path) is not painted and len(run_env._marking_source(painted, tmp_path)) == 5
    assert run_env._marking_source(plain, tmp_path) is plain
    assert run_env._marking_source(painted, tmp_path / "missing") is painted    # no full cloud: the working one
