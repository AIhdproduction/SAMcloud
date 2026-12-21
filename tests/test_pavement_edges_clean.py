# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Regression tests for conservative road, terrain and path boundary cleanup."""
from __future__ import annotations

import numpy as np
import yaml
from shapely.geometry import LineString, Point, Polygon, box

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.drone import contracts as c
from samcloud.environment.pavement_edges import clean_pavement_edges
from samcloud.environment.topology import gap_overlap_report


def _item(kind: str, polygon: Polygon, identifier: int) -> c.PavementPolygon:
    return c.PavementPolygon(identifier, kind, polygon, c.Evidence(points=100), status="ok")


def _config(**edge_clean) -> dict:
    return {"pavement": {"edge_clean": edge_clean}}


def _by_kind(items):
    return {item.kind: item.polygon for item in items}


def test_sliver_along_road_edge_is_removed():
    road = Polygon([(0.13, 0.17), (9.91, 0.15), (9.94, 4.87), (4.46, 4.89),
                    (4.42, 5.23), (4.31, 5.25), (4.27, 4.88), (0.15, 4.91)])
    out = clean_pavement_edges([_item("road", road, 1)], config=_config(sliver_width_m=0.18, line_tolerance_m=0.04))
    cleaned = out[0].polygon
    assert not cleaned.covers(Point(4.36, 5.16))
    assert cleaned.area < road.area and cleaned.is_valid


def test_small_road_island_is_merged_but_curb_bounded_traffic_island_stays():
    outer = [(0.11, 0.09), (10.14, 0.12), (10.09, 8.16), (0.08, 8.11)]
    small_hole = [(2.19, 2.13), (2.81, 2.17), (2.76, 2.72), (2.16, 2.69)]
    traffic_hole = [(6.14, 2.08), (7.29, 2.13), (7.24, 3.16), (6.12, 3.11)]
    road = Polygon(outer, [small_hole, traffic_hole])
    small = Polygon(small_hole)
    traffic = Polygon(traffic_hole)
    curb = LineString(traffic_hole + [traffic_hole[0]])
    out = clean_pavement_edges([_item("road", road, 1), _item("sidewalk", small, 2), _item("sidewalk", traffic, 3)],
                               config=_config(island_max_area_m2=1.0, curb_bound_m=0.08, sliver_width_m=0.0), curbs=[curb])
    kinds = _by_kind(out)
    assert kinds["road"].covers(Point(2.47, 2.41))
    assert kinds["sidewalk"].covers(Point(6.71, 2.61))
    assert not kinds["road"].covers(Point(6.71, 2.61))


def test_noisy_straight_edge_is_regularised_and_snaps_to_curb_within_limit():
    road = Polygon([(0.17, 0.071), (2.31, 0.089), (4.63, 0.054), (7.08, 0.083), (9.77, 0.069),
                    (9.74, 3.14), (0.16, 3.10)])
    curb = LineString([(0.03, 0.0), (10.02, 0.0)])
    out = clean_pavement_edges([_item("road", road, 1)], curbs=[curb],
                               config=_config(curb_snap_m=0.12, line_tolerance_m=0.06, sliver_width_m=0.0,
                                              max_boundary_shift_m=0.15))
    coords = np.asarray(out[0].polygon.exterior.coords)
    lower = coords[coords[:, 1] < 0.20]
    assert len(lower) >= 2 and np.abs(lower[:, 1]).max() < 1e-9
    assert road.boundary.hausdorff_distance(out[0].polygon.boundary) <= 0.15 + 1e-9


def test_curved_edge_remains_smooth_and_within_deviation_limit():
    centre = Point(4.17, 3.09)
    radius = 3.73
    curve = centre.buffer(radius, quad_segs=28)
    out = clean_pavement_edges([_item("path", curve, 1)], config=_config(sliver_width_m=0.0, line_tolerance_m=0.055,
                                                                              max_boundary_shift_m=0.08))
    coords = np.asarray(out[0].polygon.exterior.coords[:-1])
    radii = np.hypot(coords[:, 0] - centre.x, coords[:, 1] - centre.y)
    assert len(coords) > 12
    assert np.max(np.abs(radii - radius)) <= 0.06


def test_sidewalk_narrower_than_minimum_is_widened():
    road = box(0.13, -2.91, 8.18, 0.11)
    sidewalk = box(0.16, 0.11, 8.13, 0.72)
    out = clean_pavement_edges([_item("road", road, 1), _item("sidewalk", sidewalk, 2)],
                               config=_config(min_width_m={"sidewalk": 1.0, "path": 0.8}, max_boundary_shift_m=0.22,
                                              sliver_width_m=0.0, gap_tolerance_m=0.0))
    widened = _by_kind(out)["sidewalk"]
    assert min(np.hypot(*(np.diff(np.asarray(widened.minimum_rotated_rectangle.exterior.coords), axis=0).T))) >= 0.99


def test_neighbouring_road_and_sidewalk_have_no_gap_or_overlap_after_cleaning():
    road = box(0.11, 0.13, 9.86, 4.92)
    sidewalk = box(0.14, 4.99, 9.83, 6.34)
    out = clean_pavement_edges([_item("road", road, 1), _item("sidewalk", sidewalk, 2)],
                               config=_config(sliver_width_m=0.0, gap_tolerance_m=0.10))
    kinds = _by_kind(out)
    report = gap_overlap_report([kinds["road"]], [kinds["sidewalk"]], tolerance=0.10)
    assert report["overlap_m2"] < 1e-9 and report["gap_m2"] < 1e-9
    assert kinds["road"].distance(kinds["sidewalk"]) < 1e-9


def test_pavement_edge_clean_config_matches_contract_defaults():
    with open(CONFIG_DIRECTORY / "drone_outdoor.yaml", encoding="utf-8") as handle:
        yaml_config = yaml.safe_load(handle)
    assert yaml_config["pavement"]["edge_clean"] == c._DEFAULT_CONFIG["pavement"]["edge_clean"]
