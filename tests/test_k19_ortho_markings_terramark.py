# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Road markings from the ground ortho typed and vectorised with the TerraMark rules (samcloud/environment/ortho_markings.py):
dashed line, zebra crossing (with a worn stripe), arrow, parking row, line corner, triangle row; no marking on vehicles
or along a shadow edge; the type reaches the DXF attributes and the IFC annotation."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box

from samcloud.drone.contracts import PavementPolygon
from samcloud.environment.ortho_markings import ortho_marking_features
from samcloud.environment.ortho_rgb import OrthoRGB

CELL = 0.03
ANGLE = math.radians(15.0)  # the road runs at 15 deg
WHITE, YELLOW = (238, 238, 232), (225, 190, 40)


def _rotate(xy):
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    xy = np.asarray(xy, float)
    return np.column_stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]))


class Road:
    """A 40 x 10 m asphalt road (road frame u along, v across, rotated by ANGLE) to paint on."""

    def __init__(self, length: float = 40.0, half_width: float = 5.0):
        self.polygon = Polygon(_rotate(np.asarray(box(0.0, -half_width, length, half_width).exterior.coords)))
        xmin, ymin, xmax, ymax = self.polygon.buffer(1.0).bounds
        self.xmin, self.ymax = xmin, ymax
        w, h = int((xmax - xmin) / CELL), int((ymax - ymin) / CELL)
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        x, y = xmin + (cols + 0.5) * CELL, ymax - (rows + 0.5) * CELL
        c, s = math.cos(-ANGLE), math.sin(-ANGLE)
        self.u, self.v = c * x - s * y, s * x + c * y
        rng = np.random.default_rng(7)
        self.rgb = np.clip(np.full((h, w, 3), 95) + rng.integers(-8, 9, size=(h, w, 3)), 0, 255).astype(np.uint8)
        self.z = np.zeros((h, w), dtype=np.float32)

    def paint(self, cells, colour=WHITE):
        self.rgb[cells] = colour

    def rect(self, u0, u1, v0, v1, colour=WHITE):
        self.paint((self.u >= u0) & (self.u <= u1) & (self.v >= v0) & (self.v <= v1), colour)

    def features(self, settings=None, **kwargs):
        ortho = OrthoRGB(rgb=self.rgb, valid=np.ones(self.rgb.shape[:2], bool), xmin=self.xmin, ymax=self.ymax, cell=CELL, height=self.z)
        report: dict = {}
        found = ortho_marking_features(ortho, [PavementPolygon(pavement_id="road-1", kind="road", polygon=self.polygon)], settings or {},
                                       report=report, **kwargs)
        return found, report


def _types(features):
    return sorted(f.evidence.notes["type"] for f in features)


def _uv(points):
    c, s = math.cos(-ANGLE), math.sin(-ANGLE)
    xy = np.asarray(points, float)[:, :2]
    return np.column_stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]))


def test_dashed_line_gives_dashes_parallel_to_the_road():
    road = Road()
    for u0 in (1.0, 10.0, 19.0, 28.0):  # 3 m dashes, 6 m gaps
        road.rect(u0, u0 + 3.0, -0.07, 0.07)
    found, report = road.features()
    assert _types(found) == ["dash"] * 4 and report["types"]["dash"]["count"] == 4
    for f in found:
        assert f.kind == "line" and len(f.points) == 2 and f.evidence.notes["terramark_class"] == "Straight"
        assert f.width == pytest.approx(0.15, abs=0.04) and f.evidence.notes["orientation"] == "parallel"
        assert float(np.linalg.norm(f.points[1, :2] - f.points[0, :2])) == pytest.approx(3.0, abs=0.1)
        direction = math.atan2(*(f.points[1, :2] - f.points[0, :2])[::-1]) % math.pi
        assert direction == pytest.approx(ANGLE, abs=1e-6)  # exactly parallel to the road edge
    assert report["types"]["dash"]["length_m"] == pytest.approx(12.0, abs=0.4)


def test_zebra_crossing_with_a_worn_stripe_gives_equal_rectangles():
    road = Road()
    for k in range(5):  # stripes 0.5 m wide, 4 m long across the road, 1 m pitch; stripe 2 is worn into pieces
        u0 = 10.0 + k
        if k == 2:
            for v0, v1 in ((-2.0, -1.2), (-0.7, 0.2), (0.8, 1.5)):
                road.rect(u0, u0 + 0.5, v0, v1, YELLOW)
        else:
            road.rect(u0, u0 + 0.5, -2.0, 2.0, YELLOW)
    found, report = road.features()
    assert _types(found) == ["zebra"] * 5 and report["zebra_crossings"] == 1 and report["zebra_rebuilt"] >= 1
    for f in found:
        assert f.kind == "polygon" and len(f.points) == 4 and f.evidence.notes["colour"] == "yellow"
        uv = _uv(f.points)
        assert np.ptp(uv[:, 1]) == pytest.approx(4.0, abs=0.15) and np.ptp(uv[:, 0]) == pytest.approx(0.5, abs=0.08)
    centres = sorted(float(_uv(f.points)[:, 0].mean()) for f in found)
    assert np.diff(centres) == pytest.approx(np.ones(4), abs=0.08)  # the rebuilt stripe sits in its slot


def test_arrow_is_one_clean_outline():
    road = Road()
    road.rect(5.0, 8.5, -0.075, 0.075)  # shaft 3.5 m
    head = (road.u >= 8.5) & (road.u <= 10.0) & (np.abs(road.v) <= 0.45 * (10.0 - road.u) / 1.5)  # head 1.5 m, base 0.9 m
    road.paint(head)
    found, report = road.features()
    assert _types(found) == ["arrow"] and report["types"]["arrow"]["count"] == 1
    arrow = found[0]
    assert arrow.closed and 5 <= len(arrow.points) <= 64 and arrow.evidence.notes["terramark_class"] == "Arrow"
    shape = Polygon(arrow.points[:, :2])
    assert shape.is_valid and shape.area == pytest.approx(3.5 * 0.15 + 0.5 * 1.5 * 0.9, rel=0.25)


def test_parking_row_and_a_corner_become_straight_lines():
    road = Road()
    for k in range(4):  # 4 stall lines across the road, 2.5 m apart: 3 stalls
        u0 = 5.0 + 2.5 * k
        road.rect(u0, u0 + 0.12, -4.5, 0.5)
    road.rect(25.0, 28.0, 2.0, 2.12)  # an L corner: 3 m along + 2 m across
    road.rect(25.0, 25.12, 0.0, 2.12)
    found, report = road.features()
    parking = [f for f in found if f.evidence.notes["type"] == "parking"]
    assert len(parking) == 4 and report["parking_spaces"] == 3 and report["parking_rows"] == 1
    assert all(f.kind == "line" and len(f.points) == 2 and f.evidence.notes["orientation"] == "perpendicular" for f in parking)
    corner = [f for f in found if f.evidence.notes["type"] != "parking"]
    assert len(corner) == 1 and corner[0].kind == "line" and len(corner[0].points) == 3  # one polyline, no outline of the L
    a, b, c = (np.asarray(p[:2]) for p in corner[0].points)
    turn = math.degrees(math.acos(float((a - b) @ (c - b)) / (np.linalg.norm(a - b) * np.linalg.norm(c - b))))
    assert turn == pytest.approx(90.0, abs=5.0) and corner[0].evidence.notes["length_m"] == pytest.approx(5.0, abs=0.2)


def test_triangle_row_keeps_three_points_and_a_common_base():
    road = Road()
    for k in range(4):  # give-way triangles: base 0.5 m on v = 3, apex 0.6 m towards the centre, 1 m pitch
        uc = 10.0 + k
        jitter = 0.03 * (-1) ** k
        tri = (road.v <= 3.0 + jitter) & (road.v >= 2.4 + jitter) & (np.abs(road.u - uc) <= 0.25 * (road.v - 2.4 - jitter) / 0.6)
        road.paint(tri)
    found, report = road.features()
    assert _types(found) == ["triangle"] * 4
    bases = []
    for f in found:
        assert f.closed and len(f.points) == 3
        uv = _uv(f.points)
        bases.append(np.sort(uv[:, 1])[-2:])  # the two base corners (largest v)
    bases = np.concatenate(bases)
    assert np.ptp(bases) <= 0.05 and report["triangles_aligned"] >= 3


def test_no_marking_on_vehicles_or_along_a_shadow_edge():
    road = Road()
    road.rect(2.0, 14.0, -3.0, -2.88)  # a real line in the sun
    road.rect(20.0, 24.5, -1.0, 0.8)  # a white car roof, flat in the ortho height (no height evidence) ...
    car = Polygon(_rotate(np.asarray(box(19.8, -1.2, 24.7, 1.0).exterior.coords)))  # ... but a vehicle footprint
    road.rect(30.0, 34.5, -1.0, 0.8)  # a white van without footprint, 1.6 m above the ground
    road.z[(road.u >= 30.0) & (road.u <= 34.5) & (road.v >= -1.0) & (road.v <= 0.8)] = 1.6
    shade = road.v >= 2.0  # a building shadow over the far lane: the lit asphalt along its edge is no paint
    road.rgb[shade] = (road.rgb[shade] * 0.45).astype(np.uint8)
    found, report = road.features(height=lambda xy: np.zeros(len(xy)), objects=[car])
    assert len(found) == 1 and found[0].evidence.notes["type"] == "line" and report["ground_reference"]
    assert LineString(found[0].points[:, :2]).distance(car) > 1.0


def test_type_reaches_dxf_attributes_and_ifc(tmp_path):
    import ifcopenshell
    import ifcopenshell.util.element as element_util

    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.core.model import Scene
    from samcloud.outdoor_model.attributes import dxf_attributes
    from samcloud.outdoor_model.civil import build_civil_elements

    road = Road()
    for u0 in (1.0, 10.0, 19.0):
        road.rect(u0, u0 + 3.0, -0.07, 0.07)
    found, _report = road.features(height=lambda xy: np.full(len(xy), 400.0))
    elements, qa = build_civil_elements([], found, [], config={}, surface=lambda xy: np.full(len(np.asarray(xy).reshape(-1, 2)), 400.0))
    assert not qa and len(elements) == 3
    assert all(e.evidence["marking_type"] == "dash" and dxf_attributes(e)["Typ"] == "Leitlinie" for e in elements)
    scene = Scene()
    scene.settings.origin_offset = (2_600_000.0, 1_200_000.0, 0.0)
    for element in elements:
        scene.add(element)
    path = tmp_path / "markings.ifc"
    write_ifc(scene, path)
    model = ifcopenshell.open(str(path))  # keep the file alive while its entities are read
    annotations = model.by_type("IfcAnnotation")
    assert len(annotations) == 3
    for product in annotations:
        assert product.ObjectType == "Markierung Leitlinie"
        assert element_util.get_psets(product)["SAMcloud_Marking"]["Typ"] == "Leitlinie"


def test_leaf_shadow_pattern_and_asphalt_patch_give_no_marking_but_a_yellow_symbol_stays():
    road = Road()
    shade = (road.u >= 20.0) & (road.u <= 32.0) & (road.v >= -4.5) & (road.v <= 4.5)  # a tree shadow ...
    rng = np.random.default_rng(3)
    lit = np.zeros_like(shade)
    for _ in range(25):  # ... with sun gaps between the branches: crossing ellipses, irregular
        uc, vc = rng.uniform(21.0, 31.0), rng.uniform(-3.5, 3.5)
        a, b, turn = rng.uniform(0.4, 0.9), rng.uniform(0.2, 0.35), rng.uniform(0.0, math.pi)
        du, dv = road.u - uc, road.v - vc
        lit |= ((du * math.cos(turn) + dv * math.sin(turn)) / a) ** 2 + ((-du * math.sin(turn) + dv * math.cos(turn)) / b) ** 2 <= 1.0
    dark = shade & ~lit
    road.rgb[dark] = (road.rgb[dark] * 0.4).astype(np.uint8)
    road.rect(4.0, 7.0, -3.0, -1.0, (150, 150, 148))  # a lighter grey asphalt patch (no paint colour)
    cross = (np.abs(np.abs(road.u - 12.0) - np.abs(road.v - 2.0)) <= 0.1) & (np.abs(road.u - 12.0) <= 0.6) & (np.abs(road.v - 2.0) <= 0.6)
    road.paint(cross, YELLOW)  # a yellow cross (real marking, irregular part)
    found, _report = road.features(height=lambda xy: np.zeros(len(xy)))
    assert found and all(f.evidence.notes["colour"] == "yellow" for f in found)
    assert all(abs(float(np.asarray(f.points)[:, :2].mean(axis=0) @ np.array((math.cos(ANGLE), math.sin(ANGLE)))) - 12.0) < 1.0 for f in found)
