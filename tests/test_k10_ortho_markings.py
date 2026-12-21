# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""F3: road markings from the ground ortho (samcloud/environment/ortho_markings.py) -> civil MarkingElement 7 mm above the
road, DXF S-MARK; F4: the wall-foot settle of the TIN (samcloud/outdoor_model/terrain.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.drone.contracts import PavementPolygon
from samcloud.environment.ortho_markings import marking_checks, ortho_marking_features
from samcloud.environment.ortho_rgb import OrthoRGB

CELL = 0.03
ANGLE = math.radians(20.0)  # the road runs at 20 deg


def _rotate(xy):
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    xy = np.asarray(xy, float)
    return np.column_stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]))


def _scene():
    """A 30 x 7 m asphalt road (rotated 20 deg) with a white 0.12 m centre line (u 2..14 m, drawn 1.5 deg off the road axis),
    a yellow 0.5 x 3 m stripe across it and a white 0.6 m box standing 0.5 m high (no marking)."""
    road_local = box(0.0, -3.5, 30.0, 3.5)
    road = Polygon(_rotate(np.asarray(road_local.exterior.coords)))
    xmin, ymin, xmax, ymax = road.buffer(1.0).bounds
    width, height = int((xmax - xmin) / CELL), int((ymax - ymin) / CELL)
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    x, y = xmin + (cols + 0.5) * CELL, ymax - (rows + 0.5) * CELL
    c, s = math.cos(-ANGLE), math.sin(-ANGLE)
    u, v = c * x - s * y, s * x + c * y  # road frame
    rng = np.random.default_rng(5)
    rgb = np.clip(np.full((height, width, 3), 95) + rng.integers(-8, 9, size=(height, width, 3)), 0, 255).astype(np.uint8)
    z = np.zeros((height, width), dtype=np.float32)
    tilt = math.radians(1.5)
    line = (u >= 2.0) & (u <= 14.0) & (np.abs(v - (u - 2.0) * math.tan(tilt) - 0.5) <= 0.06)
    rgb[line] = (238, 238, 232)
    stripe = (u >= 20.0) & (u <= 20.5) & (np.abs(v) <= 1.5)
    rgb[stripe] = (225, 190, 40)
    obstacle = (u >= 25.0) & (u <= 25.6) & (np.abs(v + 2.0) <= 0.3)
    rgb[obstacle] = (245, 245, 245)
    z[obstacle] = 0.5
    ortho = OrthoRGB(rgb=rgb, valid=np.ones((height, width), bool), xmin=xmin, ymax=ymax, cell=CELL, height=z)
    pavement = [PavementPolygon(pavement_id="road-1", kind="road", polygon=road)]
    return ortho, pavement, road


def test_a_line_on_the_ortho_becomes_a_marking_parallel_to_the_road():
    ortho, pavement, road = _scene()
    report = {}
    features = ortho_marking_features(ortho, pavement, {}, height=lambda xy: np.full(len(xy), 400.0), report=report)
    lines = [f for f in features if f.kind == "line"]
    polygons = [f for f in features if f.kind == "polygon"]
    assert len(lines) == 1 and len(polygons) == 1 and report["markings"] == 2  # the raised white box is no marking
    line = lines[0]
    assert line.width == pytest.approx(0.12, abs=0.04) and line.evidence.notes["colour"] == "white"
    length = float(np.linalg.norm(line.points[-1, :2] - line.points[0, :2]))
    assert length == pytest.approx(12.0, abs=0.25) and report["length_m"] == pytest.approx(12.0, abs=0.25)
    direction = math.atan2(*(line.points[-1, :2] - line.points[0, :2])[::-1]) % math.pi
    assert line.evidence.notes["orientation"] == "parallel" and direction == pytest.approx(ANGLE, abs=1e-6)  # snapped onto the road
    stripe = polygons[0]
    assert stripe.closed and len(stripe.points) == 4 and stripe.evidence.notes["colour"] == "yellow"
    assert stripe.evidence.notes["orientation"] in ("parallel", "perpendicular")
    assert Polygon(stripe.points[:, :2]).area == pytest.approx(1.5, rel=0.2)
    from shapely.geometry import LineString

    assert all(road.covers(Polygon(f.points[:, :2]) if f.closed else LineString(f.points[:, :2])) for f in features)  # only on the road


def test_markings_are_built_above_the_road_and_exported_to_dxf():
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.civil import MARKING_LIFT_M, build_civil_elements, to_dxf_entities

    ortho, pavement, road = _scene()
    surface = lambda xy: 400.0 + 0.01 * np.asarray(xy, float).reshape(-1, 2)[:, 0]  # noqa: E731 - a gently sloping road
    features = ortho_marking_features(ortho, pavement, {}, height=lambda xy: np.zeros(len(xy)))
    elements, qa = build_civil_elements([], features, [], config={}, surface=surface)
    markings = [e for e in elements if type(e).__name__ == "MarkingElement"]
    assert len(markings) == 2 and not qa
    for element in markings:
        pts = np.asarray(element.params.points, float)
        assert pts[:, 2] - surface(pts[:, :2]) == pytest.approx(np.full(len(pts), MARKING_LIFT_M), abs=1e-9)
    checks = marking_checks(elements, surface, road)
    assert checks == {"markings": 2, "below_road": 0, "outside_pavement": 0, "min_lift_m": pytest.approx(MARKING_LIFT_M, abs=1e-4)}
    frame = LocalFrame(origin_lv95=np.array([2_600_000.0, 1_200_000.0, 0.0]))
    entities = to_dxf_entities(elements, frame, config={})
    assert sum(len(v) for k, v in entities.items() if k.startswith("S-MARK")) >= 2
    # a marking off the pavement / below the road is reported
    sunk = markings[0].model_copy(update={"params": markings[0].params.model_copy(update={"points": [(p[0] + 50.0, p[1], 0.0) for p in markings[0].params.points]})})
    bad = marking_checks([sunk], surface, road)
    assert bad["below_road"] == 1 and bad["outside_pavement"] == 1


def test_point_markings_win_and_no_pavement_gives_nothing():
    from samcloud.outdoor_model.civil import MarkingFeature

    ortho, pavement, _road = _scene()
    found = ortho_marking_features(ortho, pavement, {})
    line = next(f for f in found if f.kind == "line")
    existing = [MarkingFeature(0, "line", line.points.copy(), False, width=0.12)]
    report = {}
    again = ortho_marking_features(ortho, pavement, {}, existing=existing, report=report)
    assert report["duplicates_of_points"] == 1 and len(again) == len(found) - 1
    assert ortho_marking_features(ortho, [], {}) == [] and ortho_marking_features(None, pavement, {}) == []
    sidewalk_only = [PavementPolygon(pavement_id="s", kind="sidewalk", polygon=pavement[0].polygon)]
    assert ortho_marking_features(ortho, sidewalk_only, {}) == []  # default kinds: road


# ----------------------------------------------------------------------------------------------- F4 wall-foot settle
def _grid_tin(raise_fn, footprint):
    from samcloud.drone.contracts import LabeledTin
    from scipy.spatial import Delaunay

    xs, ys = np.meshgrid(np.arange(-4.0, 14.01, 0.25), np.arange(-4.0, 14.01, 0.25))
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    z = np.array([raise_fn(x, y) for x, y in xy])
    tri = Delaunay(xy).simplices
    return LabeledTin(vertices=np.column_stack((xy, z)), triangles=tri, labels=np.zeros(len(tri), dtype=np.uint8))


def test_wall_foot_strip_is_settled_but_a_terrace_and_pavement_stay():
    from samcloud.drone.contracts import TIN_LABELS
    from samcloud.outdoor_model.terrain import settle_tin_at_walls

    footprint = box(0.0, 0.0, 10.0, 10.0)
    near = footprint.buffer(0.4, join_style=2)
    # flat ground at 400 m with a 0.6 m raised strip 0.4 m wide along the walls (wall-foot cells) ...
    tin = _grid_tin(lambda x, y: 400.6 if near.covers(Polygon([(x, y), (x + 1e-6, y), (x, y + 1e-6)])) and not footprint.buffer(-0.6).contains(
        Polygon([(x, y), (x + 1e-6, y), (x, y + 1e-6)])) else 400.0, footprint)
    # ... except along the east wall (x = 10), where a 3 m wide terrace stands 0.6 m high (real ground: kept)
    v = tin.vertices
    terrace = (v[:, 0] > 10.0) & (v[:, 0] <= 13.0) & (v[:, 1] > 2.0) & (v[:, 1] < 8.0)
    v[terrace, 2] = 400.6
    # a pavement triangle touching the south wall keeps its vertices
    south = np.flatnonzero((np.abs(v[:, 1] + 0.25) < 1e-9) & (np.abs(v[:, 0] - 5.0) < 0.3))
    paved = np.flatnonzero(np.isin(tin.triangles, south).any(axis=1))
    tin.labels[paved] = TIN_LABELS["road"]
    # under the building the DTM is raised 2 m (interpolated green roof / wall-foot cells): the wall edge interpolates it
    inside = (v[:, 0] > 3.0) & (v[:, 0] < 7.0) & (v[:, 1] > 3.0) & (v[:, 1] < 7.0)
    v[inside, 2] = 402.0
    before = v.copy()
    tin, report = settle_tin_at_walls(tin, [footprint], {"band_m": 0.5, "spike_m": 0.3, "radius_m": 2.5})
    after = np.asarray(tin.vertices)
    assert report["lowered"] > 20 and report["max_drop_m"] == pytest.approx(2.0, abs=1e-6)  # the raised interior
    west_band = (np.abs(before[:, 0] + 0.25) < 1e-9) & (before[:, 1] > 1.0) & (before[:, 1] < 9.0)
    assert np.allclose(after[west_band, 2], 400.0)                     # the strip along the west wall is settled
    east_band = (np.abs(before[:, 0] - 10.25) < 1e-9) & (before[:, 1] > 3.0) & (before[:, 1] < 7.0)
    assert np.allclose(after[east_band, 2], 400.6)                     # the terrace stays
    assert np.allclose(after[inside, 2], 400.0, atol=0.61)             # under the building: down to the ground around
    kept = np.unique(tin.triangles[paved])
    assert np.allclose(after[kept, 2], before[kept, 2])                # pavement vertices stay (shared with the road)
    again, second = settle_tin_at_walls(tin, [footprint], {"band_m": 0.5, "spike_m": 0.3, "radius_m": 2.5})
    assert second["lowered"] == 0  # idempotent on a rerun
