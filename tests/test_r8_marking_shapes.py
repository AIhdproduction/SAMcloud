# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""R8 S3: road markings become fixed shapes (rectangle, circle, triangle, straight stroke) instead of edge-following
polygons (samcloud.outdoor_model.civil)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from samcloud.bim.core.model import MarkingElement
from samcloud.drone import contracts as c
from samcloud.outdoor_model import civil

CFG = c.load_drone_config()


def _ragged(poly: Polygon, amp=0.03, step=0.04, seed=2) -> Polygon:
    """``poly`` with a raster-stepped / worn edge: boundary samples pushed in and out by up to ``amp``."""
    rng = np.random.default_rng(seed)
    ring = poly.exterior
    d = np.arange(0.0, ring.length, step)
    pts = np.array([ring.interpolate(x).coords[0] for x in d])
    centre = np.array(poly.centroid.coords[0])
    out = centre + (pts - centre) * (1.0 + rng.uniform(-amp, amp, (len(pts), 1)) / np.maximum(np.linalg.norm(pts - centre, axis=1, keepdims=True), 1e-9))
    return Polygon(out).buffer(0)


def _build(feature: civil.MarkingFeature) -> MarkingElement:
    elements, _qa = civil.build_civil_elements([], [feature], [], config=CFG)
    (element,) = [e for e in elements if isinstance(e, MarkingElement)]
    return element


def _area_feature(poly: Polygon) -> civil.MarkingFeature:
    ring = np.asarray(poly.exterior.coords)[:-1]
    return civil.MarkingFeature(0, "polygon", np.column_stack([ring, np.zeros(len(ring))]), True, footprint=poly,
                                evidence=c.Evidence(points=500))


@pytest.mark.parametrize("truth,shape,max_vertices", [
    (box(0, 0, 3.0, 0.15), "rectangle", 5),                                              # dash
    (Point(5, 5).buffer(0.6, quad_segs=32), "circle", 40),                                  # painted dot
    (Polygon([(0, 0), (1.2, 0), (0.6, 1.0)]), "triangle", 4),                               # give-way triangle
])
def test_ragged_paint_area_becomes_its_fixed_shape(truth, shape, max_vertices):
    element = _build(_area_feature(_ragged(truth)))
    assert element.evidence["shape"] == shape
    outline = Polygon(np.asarray(element.params.points)[:, :2])
    assert len(element.params.points) <= max_vertices
    assert outline.intersection(truth).area / outline.union(truth).area > 0.85


def test_l_shaped_paint_stays_a_measured_polygon():
    corner = Polygon([(0, 0), (3, 0), (3, 0.12), (0.12, 0.12), (0.12, 2.0), (0, 2.0)])
    element = _build(_area_feature(corner))
    assert element.evidence["shape"] == "polygon"
    assert Polygon(np.asarray(element.params.points)[:, :2]).area == pytest.approx(corner.area, rel=0.06)


def test_painted_line_becomes_a_clean_band_of_constant_width():
    x = np.arange(0.0, 8.0, 0.1)
    axis = np.column_stack([x, 0.01 * np.sin(x * 7.0), np.zeros(len(x))])   # 1 cm wobble of the traced centre line
    footprint = _ragged(box(0.0, -0.06, 7.9, 0.06), amp=0.02)
    element = _build(civil.MarkingFeature(0, "line", axis, False, 0.12, c.Evidence(points=800), footprint=footprint))
    assert element.evidence["shape"] == "line"
    outline = Polygon(np.asarray(element.params.points)[:, :2])
    assert len(element.params.points) == 4                                  # straight stroke: one rectangle
    assert outline.area == pytest.approx(7.9 * 0.12, rel=0.05)
    assert math.isclose(outline.bounds[1], -0.06, abs_tol=0.015)
