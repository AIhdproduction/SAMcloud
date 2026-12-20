# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Building geometry: hedge bodies, windows off building corners, hole windows, chimneys (IfcChimney + DXF)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import ifcopenshell
import numpy as np
from shapely.geometry import Polygon, box

from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.ifc.shapes import shrub_mesh
from samcloud.bim.core.model import Scene
from samcloud.buildings.chimneys import detect_roof_chimneys
from samcloud.buildings.openings import DEFAULT_GRID, _hole_windows, keep_off_corners
from samcloud.outdoor_model.buildings import _chimney_elements, chimney_plan_entity
from samcloud.outdoor_model.element_ids import ifc_class_of


def _closed(triangles) -> bool:
    edges = Counter()
    for a, b, c in triangles:
        for x, y in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted((x, y)))] += 1
    return all(count == 2 for count in edges.values())


# ------------------------------------------------------------------------------------------------------- hedges
def test_hedge_keeps_its_plan_shape_with_vertical_sides() -> None:
    outline = [(0, 0), (8, 0), (8, 1.2), (0, 1.2)]
    vertices, triangles = shrub_mesh(outline, 1.0, 1.8)
    v = np.asarray(vertices)
    assert _closed(triangles)
    assert v[:, 2].min() == 1.0 and abs(v[:, 2].max() - 2.8) < 1e-9
    assert abs(np.ptp(v[:, 0]) - 8.0) < 0.02 and abs(np.ptp(v[:, 1]) - 1.2) < 0.02
    # vertical sides: the footprint ring is repeated unchanged up to the shoulder (not an ellipsoid)
    bottom = v[np.isclose(v[:, 2], 1.0)][:, :2]
    shoulder_z = sorted(set(np.round(v[:, 2], 6)))[1]
    assert shoulder_z > 1.0 + 0.5 * 1.8
    assert np.allclose(np.sort(bottom, axis=0), np.sort(v[np.isclose(v[:, 2], shoulder_z)][:, :2], axis=0))
    volume = sum(np.dot(v[a], np.cross(v[b], v[c])) for a, b, c in triangles) / 6.0
    assert 0.8 * 8 * 1.2 * 1.8 < volume <= 8 * 1.2 * 1.8  # rounded ends / shoulder only, outward facing


def test_compact_shrub_stays_an_ellipsoid() -> None:
    vertices, _ = shrub_mesh([(0, 0), (2, 0), (2, 2), (0, 2)], 0.0, 1.5)
    z = np.round(np.asarray(vertices)[:, 2], 6)
    assert len(set(z)) > 4  # lathe rings, not a prism with a shoulder


# ------------------------------------------------------------------------------------------- windows off corners
def _surface(index: int, origin, direction, length: float):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return SimpleNamespace(facade_index=index, origin_xy=np.asarray(origin, float), direction_xy=d, length=length, z_min=0.0, z_max=6.0)


def _window(u0, u1, z0=1.0, z1=2.2):
    return {"kind": "window", "u0": u0, "u1": u1, "z0": z0, "z1": z1, "score": 20.0, "points": 20, "views": 5}


def test_window_at_a_corner_is_cut_back_or_dropped() -> None:
    a = _surface(0, (0, 0), (1, 0), 10.0)    # corner with b at (10, 0)
    b = _surface(1, (10, 0), (0, 1), 8.0)
    wide, narrow = _window(9.0, 10.0), _window(0.0, 0.5)  # the narrow one at the free end (0, 0) is dropped
    per_surface = [(a, [wide, narrow], None), (b, [_window(3.0, 4.0)], None)]
    qa: list = []
    changed = keep_off_corners(per_surface, 0.35, qa, 7)
    assert changed == 2
    assert per_surface[0][1] == [wide] and abs(wide["u1"] - 9.65) < 1e-9
    assert len(qa) == 1 and "corner" in qa[0].reason


def test_corner_window_and_collinear_continuation_stay() -> None:
    a = _surface(0, (0, 0), (1, 0), 10.0)
    b = _surface(1, (10, 0), (0, 1), 8.0)
    c = _surface(2, (-6, 0), (1, 0), 6.0)    # same wall continued: (0, 0) is no edge of a
    glass_a, glass_b, at_join = _window(9.2, 10.0), _window(0.0, 0.9), _window(0.0, 1.2)
    per_surface = [(a, [glass_a, at_join], None), (b, [glass_b], None), (c, [], None)]
    assert keep_off_corners(per_surface, 0.35, [], 7) == 0
    assert glass_a["u1"] == 10.0 and glass_b["u0"] == 0.0 and at_join["u0"] == 0.0


# --------------------------------------------------------------------------------------------------- hole windows
def test_enclosed_rectangular_hole_is_a_window_but_a_border_hole_is_not() -> None:
    shape = (40, 60)  # 4 m x 6 m facade, 10 cm cells
    wall = np.ones(shape, dtype=bool)
    hole = np.zeros(shape, dtype=bool)
    hole[10:24, 10:22] = True      # 1.4 m x 1.2 m window hole
    hole[0:8, 40:52] = True        # hole at the facade bottom (vegetation / occlusion)
    wall &= ~hole
    inside = np.ones(shape, dtype=bool)
    found = _hole_windows(hole, wall, inside, 0.1, DEFAULT_GRID)
    assert found[15, 15] and not found[3, 45]
    irregular = np.zeros(shape, dtype=bool)
    irregular[10:30, 30:32] = True
    irregular[28:30, 30:50] = True  # an L-shaped gap is no window
    assert not _hole_windows(irregular, ~irregular, inside, 0.1, DEFAULT_GRID).any()


# ------------------------------------------------------------------------------------------------------- chimneys
def _roof_dsm(res: float = 0.1) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(0.05, 12.0, res), np.arange(0.05, 8.0, res))
    z = np.full(xs.shape, 6.0)
    z[(np.abs(xs - 4.0) <= 0.3) & (np.abs(ys - 4.0) <= 0.3)] = 7.3       # chimney 0.6 x 0.6 m, 1.3 m high
    z[(np.abs(ys - 2.0) <= 0.2) & (xs > 6.0) & (xs < 11.0)] = 6.6       # a long low strip (beam / parapet): no chimney
    z[(np.abs(xs - 9.0) <= 1.0) & (np.abs(ys - 6.0) <= 0.8)] = 6.8      # HVAC box 2.0 x 1.6 m, 0.8 m: too low for its size
    return np.column_stack([xs.ravel(), ys.ravel(), z.ravel()])


def test_chimney_found_and_the_dsm_left_as_measured() -> None:
    xyz = _roof_dsm()
    footprint = box(0.0, 0.0, 12.0, 8.0)
    chimneys, flat, report = detect_roof_chimneys(xyz, footprint, lambda xy: np.zeros(len(xy)), resolution=0.1)
    assert len(chimneys) == 1, report
    item = chimneys[0]
    assert abs(item["center"][0] - 4.0) < 0.1 and abs(item["center"][1] - 4.0) < 0.1
    assert item["profile"] == "rect" and 0.5 <= item["width"] <= 0.8
    assert abs(item["top_z"] - 7.3) < 0.05 and abs(item["base_z"] - 6.0) < 0.05
    assert np.array_equal(flat, xyz)


def test_raised_bodies_at_the_roof_edge_and_clutter_beyond_the_count_are_no_chimneys() -> None:
    xyz = _roof_dsm()
    edge = (xyz[:, 0] > 11.75) & (np.abs(xyz[:, 1] - 3.0) <= 0.3)    # 0.6 m body standing on the roof edge (gutter / attachment)
    xyz[edge, 2] = 7.3
    for k in range(6):                                                 # six more chimney-like bodies: only the highest four stay
        near = (np.abs(xyz[:, 0] - (1.5 + 1.5 * k)) <= 0.2) & (np.abs(xyz[:, 1] - 6.8) <= 0.2)
        xyz[near, 2] = 6.0 + 1.0 + 0.1 * k
    chimneys, _, report = detect_roof_chimneys(xyz, box(0.0, 0.0, 12.0, 8.0), lambda xy: np.zeros(len(xy)), resolution=0.1)
    assert len(chimneys) == 4 and report["dropped"].get("over_count", 0) >= 2
    assert all(c["center"][0] < 11.0 for c in chimneys)  # nothing on the roof edge
    assert any(abs(c["center"][0] - 4.0) < 0.1 and abs(c["center"][1] - 4.0) < 0.1 for c in chimneys)  # the 1.3 m chimney stays


def test_chimney_element_is_ifc_chimney_in_ifc_and_dxf(tmp_path: Path) -> None:
    item = {"center": [4.0, 4.0], "profile": "rect", "width": 0.6, "depth": 0.6, "rotation": 0.0, "base_z": 6.0, "top_z": 7.3, "height": 1.3}
    model = SimpleNamespace(building_id=3, heights={"chimneys": [item]})
    (chimney,) = _chimney_elements(model, "building-3", [])
    assert ifc_class_of(chimney) == "IfcChimney"
    scene = Scene()
    scene.add(chimney)
    write_ifc(scene, tmp_path / "chimney.ifc")
    file = ifcopenshell.open(str(tmp_path / "chimney.ifc"))
    assert len(file.by_type("IfcChimney")) == 1 and not file.by_type("IfcColumn")
    frame = SimpleNamespace(to_lv95=lambda p: np.asarray(p, float))
    entity = chimney_plan_entity(chimney, frame)
    assert entity["type"] == "lwpolyline" and abs(entity["elevation"] - 7.3) < 1e-9
    assert Polygon([p[:2] for p in entity["points"]]).area == pytest_approx(0.36)


def pytest_approx(value: float):
    import pytest

    return pytest.approx(value, abs=1e-6)


# ------------------------------------------------------------------------------------------------- roof rim round
def test_parapet_gap_closed_to_the_corner_where_the_rim_turns() -> None:
    from samcloud.buildings.eaves import close_parapet_gaps

    ring = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])
    base = {"roof_z": 10.0, "top_z": 10.7, "width": 0.3, "evidence": "measured"}
    parapets = [{**base, "facade_edge": 0, "start": [0, 0], "end": [50, 0]},
                {**base, "facade_edge": 1, "start": [50, 0], "end": [50, 20]},
                {**base, "facade_edge": 2, "start": [50, 20], "end": [15, 20]},   # rim stops 15 m short of the corner
                {**base, "facade_edge": 3, "start": [0, 20], "end": [0, 0]}]
    out = close_parapet_gaps(parapets, ring)
    top = [p for p in out if p["facade_edge"] == 2][0]
    assert top["end"] == [0.0, 20.0] and top["continued"]
    alone = close_parapet_gaps([{**base, "facade_edge": 2, "start": [50, 20], "end": [40, 20]}], ring)
    assert alone[0]["end"] == [40, 20]  # 20 % of an edge without neighbours: stays as measured


def test_parapet_continues_over_a_collinear_split_of_the_facade() -> None:
    from samcloud.buildings.eaves import close_parapet_gaps

    # the north facade is split at (35, 20) into two outline edges; the rim was measured only on the eastern part
    ring = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [35.0, 20.05], [0.0, 20.0]])
    base = {"roof_z": 10.0, "top_z": 10.7, "width": 0.3, "evidence": "measured"}
    parapets = [{**base, "facade_edge": 0, "start": [0, 0], "end": [50, 0]},
                {**base, "facade_edge": 1, "start": [50, 0], "end": [50, 20]},
                {**base, "facade_edge": 2, "start": [50, 20], "end": [35, 20.05]}]
    out = close_parapet_gaps(parapets, ring)
    west = [p for p in out if p["facade_edge"] == 3]
    assert len(west) == 1 and west[0]["continued"] and west[0]["end"] == [0.0, 20.0]
    assert not [p for p in out if p["facade_edge"] == 4]  # the west facade turns 90 deg: no rim invented there


# ------------------------------------------------------------------------------------------- Round 2
def _flat_roof_model(z: float = 6.0, slope_y: float = 0.0):
    """A 12 x 8 m box whose roof (role 2) is z = z + slope_y * y."""
    v = np.array([[0, 0, z], [12, 0, z], [12, 8, z + 8 * slope_y], [0, 8, z + 8 * slope_y]], float)
    return SimpleNamespace(building_id=3, vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]]), face_roles=np.array([2, 2]), heights={})


def test_chimney_stands_on_the_modelled_roof_or_is_dropped() -> None:
    model = _flat_roof_model()
    base = {"profile": "rect", "width": 0.6, "depth": 0.6, "rotation": 0.0}
    model.heights["chimneys"] = [
        {**base, "center": [4.0, 4.0], "base_z": 7.0, "top_z": 7.3, "height": 0.3},   # floating on a DSM roof 1 m too high
        {**base, "center": [20.0, 4.0], "base_z": 6.0, "top_z": 7.3, "height": 1.3},  # not over this roof
        {**base, "center": [8.0, 4.0], "base_z": 6.0, "top_z": 6.3, "height": 0.3},   # hidden in the roof (roof step)
    ]
    (chimney,) = _chimney_elements(model, "building-3", [])
    assert abs(chimney.params.base_z - 6.0) < 1e-9 and abs(chimney.params.height - 1.3) < 1e-9
    assert chimney.id == "building-3-chimney-1"


def test_strongly_evidenced_corner_window_stays_without_a_partner() -> None:
    a = _surface(0, (0, 0), (1, 0), 10.0)
    b = _surface(1, (10, 0), (0, 1), 8.0)
    strong, weak = {**_window(9.6, 10.0), "coverage": 0.8}, {**_window(0.0, 0.3), "coverage": 0.5}
    per_surface = [(a, [strong, weak], None), (b, [], None)]
    keep_off_corners(per_surface, 0.35, [], 7)
    assert per_surface[0][1] == [strong] and strong["u1"] == 10.0


def _roof_window_points():
    """Roof z = 5 + 0.5 y over 10 x 8 m; a 1.0 x 1.2 m (plan) roof window of window points at (4, 4)."""
    rng = np.random.default_rng(1)
    xy = np.column_stack([rng.uniform(3.5, 4.5, 1500), rng.uniform(3.4, 4.6, 1500)])
    roof = np.column_stack([xy, 5.0 + 0.5 * xy[:, 1]])
    normal = np.array([0.0, -0.5, 1.0]) / np.linalg.norm([0.0, -0.5, 1.0])
    facade = np.column_stack([rng.uniform(2, 3, 300), np.zeros(300), rng.uniform(1, 2, 300)])  # upright facade glass
    ground = np.column_stack([rng.uniform(6, 7, 300), rng.uniform(1, 2, 300), np.full(300, 0.3)])  # glass on the ground
    xyz = np.vstack([roof, facade, ground])
    normals = np.vstack([np.tile(normal, (1500, 1)), np.tile([0.0, -1.0, 0.0], (300, 1)), np.tile([0.0, 0.0, 1.0], (300, 1))])
    return xyz, normals, np.full(len(xyz), 104)


def test_roof_window_found_in_the_roof_plane() -> None:
    from samcloud.buildings.skylights import detect_roof_windows

    xyz, normals, classes = _roof_window_points()
    found, report = detect_roof_windows(xyz, normals, classes, box(0, 0, 10, 8), lambda xy: np.zeros(len(xy)))
    assert len(found) == 1, report
    item = found[0]
    assert abs(item["center"][0] - 4.0) < 0.1 and abs(item["center"][1] - 4.0) < 0.1
    assert abs(item["width"] - 1.0) < 0.15 and abs(item["depth"] - 1.2) < 0.15  # width along the level line (x)
    assert item["normal"][2] > 0.85 and item["normal"][1] < -0.3


def test_roof_window_is_an_ifc_skylight_in_the_roof_and_in_the_dxf(tmp_path: Path) -> None:
    from samcloud.outdoor_model.buildings import _skylight_elements, skylight_plan_entity

    model = _flat_roof_model(5.0, 0.5)
    model.heights["roof_windows"] = [{"center": [4.0, 4.0], "width": 1.0, "depth": 1.2, "rotation": 0.0, "z": 7.0, "points": 900},
                                     {"center": [4.0, 4.0], "width": 1.0, "depth": 1.2, "rotation": 0.0, "z": 2.0, "points": 900}]
    qa: list = []
    (window,) = _skylight_elements(model, "building-3", qa)  # the second one lies 5 m under the roof: left out
    assert len(qa) == 1 and abs(window.params.base_z - 7.0) < 1e-9 and ifc_class_of(window) == "IfcWindow"
    assert window.evidence["normal"][1] < -0.3
    scene = Scene()
    scene.add(window)
    write_ifc(scene, tmp_path / "roof_window.ifc")
    file = ifcopenshell.open(str(tmp_path / "roof_window.ifc"))
    (product,) = file.by_type("IfcWindow")
    assert product.PredefinedType == "SKYLIGHT" and not file.by_type("IfcColumn")
    assert abs(product.OverallHeight - 1.2 / (1 / np.sqrt(1.25))) < 0.01  # true depth in the 26.6 deg roof
    entity = skylight_plan_entity(window, SimpleNamespace(to_lv95=lambda p: np.asarray(p, float)))
    assert Polygon([p[:2] for p in entity["points"]]).area == pytest_approx(1.2)


def test_dsm_parapet_found_off_the_facade_line() -> None:
    from samcloud.buildings.eaves import DEFAULT_EAVES, _dsm_fallback

    xs, ys = np.meshgrid(np.arange(0.05, 10.0, 0.1), np.arange(-0.45, 3.0, 0.1))
    z = np.full(xs.shape, 9.0)
    z[np.isclose(ys, 0.25)] = 9.3   # a 10 cm parapet 25 cm behind the facade line, 0.3 m high
    dsm = np.column_stack([xs.ravel(), ys.ravel(), z.ravel()])
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 3.0], [0.0, 3.0]])
    report: dict = {}
    _dsm_fallback(report, dsm, ring, ring, 0, 9.0, DEFAULT_EAVES, [])
    assert report.get("status") == "raised" and abs(report["wall_top_z"] - 9.3) < 1e-6


def test_glass_gap_in_the_roof_dsm_is_a_roof_window_but_an_edge_gap_is_not() -> None:
    from samcloud.buildings.skylights import detect_roof_window_holes

    xs, ys = np.meshgrid(np.arange(0.05, 10.0, 0.1), np.arange(0.05, 8.0, 0.1))
    z = 5.0 + 0.3 * ys
    keep = ~((np.abs(xs - 5.0) < 0.6) & (np.abs(ys - 4.0) < 0.45))   # 1.2 x 0.9 m glass, no points
    keep &= ~((xs > 9.0) & (np.abs(ys - 2.0) < 0.5))                  # gap reaching the roof edge (occlusion)
    dsm = np.column_stack([xs[keep], ys[keep], z[keep]])
    found, report = detect_roof_window_holes(dsm, box(0, 0, 10, 8), resolution=0.1)
    assert len(found) == 1, report
    item = found[0]
    assert abs(item["center"][0] - 5.0) < 0.1 and abs(item["center"][1] - 4.0) < 0.1
    assert abs(item["width"] - 1.2) < 0.15 and abs(item["z"] - 6.2) < 0.05 and item["source"] == "dsm_gap"


def test_flue_pipe_beside_a_facade_is_found_but_wall_and_piers_are_not() -> None:
    from samcloud.buildings.chimneys import detect_facade_pipes

    rng = np.random.default_rng(3)
    wall = np.column_stack([rng.uniform(0, 10, 20000), rng.uniform(-0.05, 0.05, 20000), rng.uniform(0, 6.2, 20000)])
    angle = rng.uniform(0, 2 * np.pi, 3000)
    pipe = np.column_stack([5.0 + 0.1 * np.cos(angle), -0.35 + 0.1 * np.sin(angle), rng.uniform(0.3, 7.8, 3000)])
    pier = np.column_stack([rng.uniform(8.0, 8.2, 1500), rng.uniform(-0.45, -0.3, 1500), rng.uniform(0.3, 6.4, 1500)])
    xyz = np.vstack([wall, pipe, pier])
    xs, ys = np.meshgrid(np.arange(0.05, 10.0, 0.1), np.arange(0.05, 6.0, 0.1))
    dsm = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 6.0)])
    pipes, report = detect_facade_pipes(xyz, np.full(len(xyz), 6), box(0, 0, 10, 6), lambda xy: np.zeros(len(xy)), dsm)
    assert len(pipes) == 1, report
    item = pipes[0]
    assert abs(item["center"][0] - 5.0) < 0.1 and abs(item["center"][1] + 0.35) < 0.1
    assert item["profile"] == "circle" and item["width"] <= 0.45 and item["top_z"] >= 7.5


def test_roof_cell_off_its_points_gets_the_plane_of_its_points() -> None:
    from samcloud.buildings.partition import Partition
    from samcloud.buildings.reconstruct import refit_off_cells
    from samcloud.drone.contracts import RoofPlane

    cells = [box(0, 0, 10, 10), box(10, 0, 16, 10), box(16, 0, 26, 10)]
    flat8 = RoofPlane(np.array([0.0, 0.0, 1.0]), -8.0, np.zeros(0, int), 0.01)
    flat65 = RoofPlane(np.array([0.0, 0.0, 1.0]), -6.5, np.zeros(0, int), 0.01)
    xs, ys = np.meshgrid(np.arange(0.25, 26.0, 0.5), np.arange(0.25, 10.0, 0.5))
    z = np.where(xs < 10, 8.0, np.where(xs < 16, 8.0 - 0.25 * (xs - 10), 6.5))   # middle: sloped glass roof 8.0 -> 6.5
    xyz = np.column_stack([xs.ravel(), ys.ravel(), z.ravel()])
    labels, planes = refit_off_cells(Partition(cells, []), np.array([1, 2, 2]), [flat8, flat65], xyz, {})
    assert labels[0] == 1 and labels[2] == 2 and labels[1] == 3 and len(planes) == 3
    n = np.asarray(planes[2].normal)
    assert abs(planes[2].slope_deg - np.degrees(np.arctan(0.25))) < 0.5 and n[0] > 0  # one sloped plane, no steps


def test_steep_dsm_planes_dropped_only_without_losing_roof(monkeypatch) -> None:
    import samcloud.buildings.reconstruct as rc
    from samcloud.drone.contracts import RoofPlane

    steep = np.array([np.sin(np.radians(70)), 0.0, np.cos(np.radians(70))])
    planes = [RoofPlane(np.array([0.0, 0.0, 1.0]), -8.0, np.arange(5), 0.01), RoofPlane(steep, -1.0, np.arange(5), 0.01),
              RoofPlane(np.array([0.0, -np.sin(np.radians(58)), np.cos(np.radians(58))]), -2.0, np.arange(5), 0.01)]

    def mesh(flat_m2: float, steep_m2: float):
        """Roof faces: a flat square of flat_m2 plus a 70 deg band of steep_m2 plan area (role 2)."""
        a = np.sqrt(flat_m2)
        v = np.array([[0, 0, 5], [a, 0, 5], [a, a, 5], [0, a, 5], [a, 0, 5], [a + steep_m2 / a, 0, 0], [a + steep_m2 / a, a, 0], [a, a, 5]], float)
        f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])[: 4 if steep_m2 else 2]
        return (SimpleNamespace(footprint=None), None, None, None, v[: 8 if steep_m2 else 4], f, np.full(len(f), 2), {"status": "ok"})

    seen = []

    def fake(points, footprint, used, settings, **kwargs):
        seen.append(len(used))
        return mesh(100.0, 5.0) if len(used) == 3 else mesh(state["steep_free_m2"], 0.0)

    monkeypatch.setattr(rc, "_lod2_candidate_planes", fake)
    state = {"steep_free_m2": 99.0}   # only the steep band's own plan area became the vertical step
    chosen = rc._lod2_candidate(None, box(0, 0, 10, 10), planes, {"roof": {}})
    assert seen == [3, 2] and len(chosen[4]) == 4 and np.ptp(chosen[4][:, 2]) == 0
    state["steep_free_m2"] = 80.0     # a real roof part went missing: the steep face stays
    chosen = rc._lod2_candidate(None, box(0, 0, 10, 10), planes, {"roof": {}})
    assert np.ptp(chosen[4][:, 2]) == 5.0
