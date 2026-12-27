# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""N1 roofs: facade window hosts, the choice between two roof models, roofs drawn with lines (every roof form, with noise)."""
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from samcloud.buildings import roof_choice
from samcloud.buildings.facades import facade_surfaces, numbering_surfaces
from samcloud.buildings.openings import carry_openings, facade_grid_candidates, grid_settings, opening_records
from samcloud.buildings.reconstruct import _partition_options
from samcloud.buildings.roof_plan import _tidy, plan_partition, without_slivers
from samcloud.buildings.roof_planes import detect_raster_roof_planes
from samcloud.buildings.straighten import _plane_heights
from samcloud.drone.contracts import BUILDING, WINDOW, Evidence, Opening, load_drone_config
from samcloud.outdoor_model.buildings import _wall_elements


def _walls(*segments, z=6.0):
    vertices, faces = [], []
    for a, b in segments:
        n = len(vertices)
        vertices += [(*a, 0.0), (*b, 0.0), (*b, z), (*a, z)]
        faces += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return SimpleNamespace(building_id=1, status="ok", vertices=np.array(vertices), faces=np.array(faces), face_roles=np.ones(len(faces), int))


def test_walls_far_from_the_origin_are_hosts_only_on_their_own_plane():
    # 2 degrees apart, plane offsets equal at the frame origin, 2.4 m apart 70 m away
    a = np.array([70.0, 0.0])
    t = np.radians(2.0)
    far = np.array([70.0 * np.cos(t), 70.0 * np.sin(t)])
    step = np.array([np.cos(t), np.sin(t)]) * 10
    model = _walls((tuple(a), tuple(a + [10, 0])), (tuple(far), tuple(far + step)))
    surfaces = facade_surfaces(model, [])
    assert len(surfaces) == 2
    for s in surfaces:
        normal = np.array([-s.direction_xy[1], s.direction_xy[0]])
        assert np.abs((model.vertices[model.faces[list(s.face_indices)].ravel(), :2] - s.origin_xy) @ normal).max() < 0.1


def test_coplanar_wall_pieces_stay_one_host():
    model = _walls(((70.0, 5.0), (76.0, 5.0)), ((76.0, 5.02), (82.0, 5.02)))
    assert len(facade_surfaces(model, [])) == 1


def test_two_wings_in_one_plane_are_two_facades():
    # the wall is interrupted by a set-back part; the shorter piece keeps its windows
    model = _walls(((70.0, 5.0), (78.0, 5.0)), ((78.0, 8.0), (83.0, 8.0)), ((83.0, 5.0), (88.0, 5.0)))
    surfaces = facade_surfaces(model, [])
    assert sorted(round(surface.length, 3) for surface in surfaces) == [5.0, 5.0, 8.0]
    assert sorted(index for surface in surfaces for index in surface.face_indices) == list(range(6))
    assert all(abs(surface.polygon.bounds[2] - surface.length) < 1e-6 and surface.polygon.bounds[0] == pytest.approx(0.0, abs=1e-6) for surface in surfaces)


def test_walls_keep_their_ids_when_facades_are_grouped_differently():
    # stored edits name a wall by its id: a detached part is appended, a wall joined to another one leaves its number free
    front, back, side, wing = ((70.0, 5.0), (78.0, 5.0)), ((78.0, 8.0), (83.0, 8.0)), ((78.0, 5.0), (78.0, 8.0)), ((83.0, 5.0), (88.0, 5.0))
    walls, _ = _wall_elements(_walls(front, wing, side, back), [])
    assert {wall.id[-1]: round(float(np.hypot(*np.subtract(wall.params.end, wall.params.start))), 3) for wall in walls} == {"0": 8.0, "1": 3.0, "2": 5.0, "3": 5.0}
    slope = np.radians(1.0)  # 70 m from the origin a direction 1 degree off has another plane offset: two numbers, one wall
    bent = (76.0 + 5 * np.cos(slope), 5.0 + 5 * np.sin(slope))
    walls, _ = _wall_elements(_walls(((70.0, 5.0), (76.0, 5.0)), ((76.0, 5.0), bent), side), [])
    assert [wall.id[-1] for wall in walls] == ["0", "2"]


def _roof(*polygons):
    """A flat model whose roof faces are fans of the given plan polygons at their heights."""
    vertices, faces = [], []
    for ring, z in polygons:
        n = len(vertices)
        vertices += [(x, y, z) for x, y in ring]
        faces += [(n, n + i, n + i + 1) for i in range(1, len(ring) - 1)]
    return SimpleNamespace(vertices=np.array(vertices, float), faces=np.array(faces), face_roles=np.full(len(faces), 2))


def _dsm(z=6.0):
    x, y = np.meshgrid(np.arange(0.05, 10, 0.1), np.arange(0.05, 6, 0.1))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])


def test_difficult_roof_takes_the_calmer_model_only_when_it_is_not_worse():
    settings = roof_choice.settings_of(None)
    teeth = [(0, 0), (10, 0), (10, 6)] + [(10 - 0.4 * i, 6.0 - 0.3 * (i % 2)) for i in range(1, 25)] + [(0, 6)]
    jagged, straight = _roof((teeth, 6.0)), _roof(([(0, 0), (10, 0), (10, 6), (0, 6)], 6.0))
    region = box(0, 0, 10, 6)
    a, b = roof_choice.measure(jagged, _dsm(), region), roof_choice.measure(straight, _dsm(), region)
    assert roof_choice.difficult(a, settings) and not roof_choice.difficult(b, settings)
    assert roof_choice.second_is_better(a, b, settings) and not roof_choice.second_is_better(b, a, settings)
    # calm but half a metre high, or half as large: rejected
    high = roof_choice.measure(_roof(([(0, 0), (10, 0), (10, 6), (0, 6)], 6.5)), _dsm(), region)
    half = roof_choice.measure(_roof(([(0, 0), (5, 0), (5, 6), (0, 6)], 6.0)), _dsm(), region)
    assert not roof_choice.second_is_better(a, high, settings) and not roof_choice.second_is_better(a, half, settings)
    # calm but reaching 3 m over nothing: rejected
    wide = roof_choice.measure(_roof(([(0, 0), (13, 0), (13, 6), (0, 6)], 6.0)), _dsm(), box(0, 0, 13, 6))
    assert not roof_choice.second_is_better(a, wide, settings)


def test_the_roof_choice_needs_a_clear_gain():
    settings = roof_choice.settings_of(None)
    first = {"median_m": 0.037, "p90_m": 0.085, "coverage": 0.999, "unsupported": 0.01, "roof_m2": 60.0, "zigzag": 1.6}
    better = lambda **change: roof_choice.second_is_better(first, {**first, **change}, settings)
    assert not better(zigzag=1.0) and not better(zigzag=1.6, median_m=0.03)  # a little calmer or closer: noise turns it round
    assert better(zigzag=0.5) and better(zigzag=1.2, median_m=0.028)
    assert better(zigzag=1.75, median_m=0.024, roof_m2=63.5)  # clearly closer over more roof, a trifle rougher
    # a third of the roof over nothing measured: nothing to judge the two by
    assert not roof_choice.second_is_better({**first, "unsupported": 0.35}, {**first, "unsupported": 0.35, "zigzag": 0.2}, settings)


def test_a_cut_off_wing_is_a_lost_patch_a_narrower_rim_is_not():
    whole = _roof(([(0, 0), (10, 0), (10, 6), (0, 6)], 6.0))
    points = _dsm()
    cell = 60.0 / len(points)
    assert roof_choice.lost_patch(whole, _roof(([(0, 0), (8, 0), (8, 6), (0, 6)], 6.0)), points, cell) == pytest.approx(12.0, abs=1.0)
    assert roof_choice.lost_patch(whole, _roof(([(0.2, 0.2), (9.8, 0.2), (9.8, 5.8), (0.2, 5.8)], 6.0)), points, cell) == 0.0


# ---- roofs drawn with lines: DSM of a known roof with the errors photogrammetry has

def _surface(height, plan, *, noise=0.02, wave=0.04, seed=5):
    x, y = np.meshgrid(np.arange(plan.bounds[0] + 0.05, plan.bounds[2], 0.1), np.arange(plan.bounds[1] + 0.05, plan.bounds[3], 0.1))
    x, y = x.ravel(), y.ravel()
    edge = 0.12 * np.sin(5.0 * x) + 0.12 * np.sin(4.0 * y)  # the photographed edge wanders by a cell or two
    inside = shapely.distance(plan, shapely.points(x, y)) <= 0
    inside &= shapely.distance(plan.exterior, shapely.points(x, y)) > np.maximum(edge, 0.0)
    x, y = x[inside], y[inside]
    z = height(x, y) + wave * np.sin(x / 1.1) * np.cos(y / 0.9) + np.random.default_rng(seed).normal(0, noise, len(x))
    return np.column_stack((x, y, z))


def _draw(height, plan, *, own_bodies=(), **errors):
    xyz = _surface(height, plan, **errors)
    settings = roof_choice.variant_config(load_drone_config(), roof_choice.settings_of(None), None)["buildings"]
    planes = detect_raster_roof_planes(xyz, min_plane_area_m2=2.0, inlier_tolerance_m=0.08, cell_area_m2=0.01, max_planes=40, merge_offset_m=settings["roof"]["merge_offset_m"])
    partition, labels, planes = plan_partition(plan, xyz, planes, resolution=0.1, own_bodies=own_bodies, options=_partition_options(settings))
    cells = partition.cells
    # neighbours share their edges exactly: no gap, no overlap
    whole = unary_union(cells)
    assert whole.geom_type == "Polygon" and not whole.interiors
    assert sum(cell.area for cell in cells) == pytest.approx(whole.area, abs=1e-3)
    assert whole.symmetric_difference(plan).area < 0.03 * plan.area
    error = []
    for cell, label in zip(cells, labels, strict=True):
        mine = shapely.contains_xy(cell, xyz[:, 0], xyz[:, 1])
        error.append(np.abs(xyz[mine, 2] - _plane_heights(planes[label - 1], xyz[mine, :2])))
    assert np.median(np.concatenate(error)) < 0.05
    short = [length for cell in cells for length in np.linalg.norm(np.diff(np.asarray(cell.exterior.coords), axis=0), axis=1) if length < 0.3]
    assert not short
    return cells, [planes[label - 1] for label in labels]


def _pitched(x, y, width=8.0, slope=0.6, eave=5.0):
    return eave + slope * np.minimum(y, width - y)


HOUSE = box(0, 0, 12, 8)
FORMS = {
    "flat": (lambda x, y: np.full_like(x, 6.0), HOUSE, 1),
    "mono_pitch": (lambda x, y: 5.0 + 0.3 * y, HOUSE, 1),
    "gable": (_pitched, HOUSE, 2),
    "hip": (lambda x, y: 5.0 + 0.6 * np.minimum(np.minimum(y, 8 - y), np.minimum(x, 12 - x)), HOUSE, 4),
    "mansard": (lambda x, y: 5.0 + np.minimum(1.6 * np.minimum(y, 8 - y), 2.4 + 0.3 * (np.minimum(y, 8 - y) - 1.5)), HOUSE, 4),
    "shed_rows": (lambda x, y: 5.0 + 0.5 * np.mod(x, 4.0), HOUSE, 3),
    "stepped": (lambda x, y: np.where(x < 5.0, 6.0, 8.5), HOUSE, 2),
    "l_plan": (lambda x, y: np.where((y < 6) | (x > 6), 6.0, 6.0), Polygon([(0, 0), (12, 0), (12, 11), (6, 11), (6, 6), (0, 6)]), 1),
    "l_plan_two_heights": (lambda x, y: np.where(y < 6, 6.0, 9.0), Polygon([(0, 0), (12, 0), (12, 11), (6, 11), (6, 6), (0, 6)]), 2),
}


@pytest.mark.parametrize("form", FORMS)
def test_every_roof_form_is_drawn_with_few_straight_faces(form):
    height, plan, faces = FORMS[form]
    cells, _planes = _draw(height, plan)
    assert len(cells) == faces
    assert sum(len(cell.exterior.coords) - 1 for cell in cells) <= 6 * faces + 2


def test_skewed_plan_and_rotated_house_keep_their_directions():
    skew = Polygon([(0, 0), (12, 0), (14, 8), (0, 8)])
    (cell,), _planes = _draw(lambda x, y: np.full_like(x, 6.0), skew)
    assert max(Point(corner).distance(cell.exterior) for corner in skew.exterior.coords) < 0.3
    turn = np.radians(27.0)
    house = rotate(HOUSE, 27.0, origin=(0, 0))
    cells, _planes = _draw(lambda x, y: _pitched(x, -x * np.sin(turn) + y * np.cos(turn)), house)
    assert len(cells) == 2
    ridge = cells[0].intersection(cells[1])
    truth = rotate(LineString([(0, 4), (12, 4)]), 27.0, origin=(0, 0))
    assert ridge.length > 11.0 and ridge.hausdorff_distance(truth) < 0.4


def test_noise_step_vanishes_and_real_small_step_stays():
    low, _planes = _draw(lambda x, y: np.where(x < 5.0, 6.0, 6.05), HOUSE, wave=0.0)
    assert len(low) == 1
    # a raised roof edge of 15 cm along one side (parapet with coping, 1 m wide)
    high, planes = _draw(lambda x, y: np.where(y < 1.0, 6.15, 6.0), HOUSE, wave=0.0)
    assert len(high) == 2
    areas = sorted((cell.area, float(_plane_heights(plane, np.asarray(cell.centroid.coords))[0])) for cell, plane in zip(high, planes, strict=True))
    assert areas[0][0] == pytest.approx(12.0, abs=1.5) and areas[0][1] - areas[1][1] == pytest.approx(0.15, abs=0.03)


def test_rolling_flat_roof_has_no_islands():
    cells, _planes = _draw(lambda x, y: 6.0 + 0.09 * np.sin(x / 1.3) * np.sin(y / 1.2), box(0, 0, 16, 12), wave=0.0)
    assert len(cells) == 1 and len(cells[0].exterior.coords) == 5


def test_large_dormer_and_stair_head_stay():
    def height(x, y):
        return np.where((x > 4) & (x < 8) & (y > 1) & (y < 3.5), 8.2, _pitched(x, y))

    cells, planes = _draw(height, HOUSE)
    dormer = max(range(len(cells)), key=lambda index: cells[index].intersection(box(4, 1, 8, 3.5)).area / cells[index].union(box(4, 1, 8, 3.5)).area)
    assert cells[dormer].symmetric_difference(box(4, 1, 8, 3.5)).area < 1.5
    assert planes[dormer].slope_deg < 3.0


def test_round_building_and_round_drum_stay_round():
    circle = Point(8, 8).buffer(6.0, quad_segs=16)
    (cell,), _planes = _draw(lambda x, y: np.full_like(x, 6.0), circle)
    assert cell.symmetric_difference(circle).area < 0.03 * circle.area and len(cell.exterior.coords) > 16
    drum = Point(8, 8).buffer(3.0, quad_segs=16)
    cells, planes = _draw(lambda x, y: np.where(np.hypot(x - 8, y - 8) < 3.0, 8.0, 6.0), box(0, 0, 16, 16))
    top = unary_union([cell for cell, plane in zip(cells, planes, strict=True) if _plane_heights(plane, np.asarray(cell.centroid.coords))[0] > 7.0])
    assert top.symmetric_difference(drum).area < 0.05 * drum.area


def test_short_edges_become_corners_and_a_real_offset_stays():
    # cut-off corner and an 0.2 m jog go, the 1 m offset stays; both faces keep their common edge
    left = Polygon([(0, 0), (6, 0), (6, 8), (0.3, 8), (0, 7.7)])
    right = Polygon([(6, 0), (12, 0), (12, 3), (12.2, 3), (12.2, 7), (9, 7), (9, 8), (6, 8)])
    a, b = _tidy([left, right])
    assert len(a.exterior.coords) == 5 and a.equals(box(0, 0, 6, 8))
    assert {(9.0, 7.0), (9.0, 8.0)} <= {tuple(np.round(point, 6)) for point in b.exterior.coords}
    assert min(np.linalg.norm(np.diff(np.asarray(b.exterior.coords), axis=0), axis=1)) > 0.6
    assert a.intersection(b).length == pytest.approx(8.0)


def test_straight_edges_cut_by_the_mesh_are_no_zigzag():
    ring = [(0, 0), (0.4, 0), (0.8, 0), (5, 0), (10, 0), (10, 6), (0, 6)]
    assert roof_choice.zigzag(_roof((ring, 6.0))) == 0.0
    # a steep roof with its overhang strip as an own mesh piece: the seam inside the roof surface is no edge either
    parts = [_roof((part, 0.0)) for part in ([(0, 0), (10, 0), (10, 6), (0, 6)], [(10.4, 0), (10.4, 6), (10, 6), (10, 3), (10, 0)])]
    model = SimpleNamespace(vertices=np.vstack([part.vertices for part in parts]), faces=np.vstack((parts[0].faces, parts[1].faces + 4)), face_roles=np.full(5, 2))
    model.vertices[:, 2] = 5.0 + 0.8 * model.vertices[:, 0]
    assert roof_choice.zigzag(model) == 0.0
    step = [(0, 0), (10, 0), (10, 6), (6, 6), (5.7, 6.4), (5.3, 6.4), (5, 6.2), (0, 6.2)]
    assert roof_choice.zigzag(_roof((step, 6.0))) > 1.0


def test_window_at_a_wall_corner_survives_a_few_centimetres_of_wall():
    # the window starts 0.2 m before the end of the measured wall piece (jagged corner)
    rng = np.random.default_rng(2)
    u, z = rng.uniform(-0.3, 6, 6000), rng.uniform(0, 5, 6000)
    window = (u > -0.2) & (u < 1.4) & (z > 2) & (z < 4)
    points = np.column_stack((70 + u, np.full(len(u), 5.0) + rng.normal(0, 0.01, len(u)), z))
    labels = np.where(window, WINDOW, BUILDING)
    for start, found in ((0.0, True), (1.0, False)):  # 1 m past the wall is another facade's window
        (surface,) = facade_surfaces(_walls(((70 + start, 5.0), (76.0, 5.0)), z=5.0), [])
        items = [item for item in facade_grid_candidates(points, labels, None, surface, grid_settings({})) if item["points"] > 100]
        assert items and all(item["inside"] == found for item in items)


def test_roof_edge_without_overhang_stands_on_the_wall():
    from samcloud.buildings.roof_plan import edges_on_walls

    cells = [Polygon([(0, 0), (5, 0.08), (5, 6), (-0.06, 6.05)]), Polygon([(5, 0.08), (10.05, 0.1), (10.4, 6), (5, 6)])]
    wall = Polygon([(0, 0), (10, 0), (10, 6), (0, 6)])
    left, right = edges_on_walls(cells, wall)
    assert left.equals_exact(Polygon([(0, 0), (5, 0), (5, 6), (0, 6)]), 1e-6)
    assert right.equals_exact(Polygon([(5, 0), (10, 0), (10.4, 6), (5, 6)]), 1e-6)  # the 40 cm overhang stays
    assert edges_on_walls([wall.buffer(0.3, join_style=2)], wall) is None


def test_tree_crown_over_the_roof_does_not_judge_the_models():
    from samcloud.drone.contracts import LOW_VEGETATION, ROOF_FLAT, TREE

    dsm = _dsm()
    crown, green = dsm[:, 0] > 8.0, dsm[:, 0] < 2.0
    dsm[crown, 2] = 9.0
    classes = np.where(crown, TREE, np.where(green, LOW_VEGETATION, ROOF_FLAT))
    kept, is_roof = roof_choice.measured_roof(dsm, dsm, classes)
    assert len(kept) == np.count_nonzero(~crown) and kept[:, 2].max() == 6.0  # the green roof stays
    assert np.array_equal(is_roof, kept[:, 0] >= 2.0)
    assert len(roof_choice.measured_roof(dsm, dsm + (0, 0, 5), classes)[0]) == len(dsm)  # no cloud point near: kept


def _raised(cells, planes, spot, below):
    """The cell over ``spot`` when its plane lies more than 30 cm above ``below``."""
    for cell, plane in zip(cells, planes, strict=True):
        if cell.contains(Point(spot)) and _plane_heights(plane, np.array([spot]))[0] > below + 0.3:
            return cell
    return None


@pytest.mark.parametrize("roof", [lambda x, y: np.full_like(x, 6.0), _pitched], ids=["flat", "gable"])
def test_small_box_on_the_roof_stays(roof):
    # a lift head / ventilation unit of 1.4 x 1.3 m: too small for a roof plane of its own
    body = box(3.0, 1.2, 4.4, 2.5)
    top = float(roof(np.array([3.7]), np.array([1.85]))[0]) + 1.0
    height = lambda x, y: np.where(shapely.contains_xy(body, x, y), top, roof(x, y))
    cells, planes = _draw(height, HOUSE)
    cell = _raised(cells, planes, (3.7, 1.85), float(roof(np.array([3.7]), np.array([1.85]))[0]))
    assert cell is not None and cell.symmetric_difference(body).area < 0.6


def test_chimney_element_bush_and_low_bump_are_no_roof_box():
    body = box(3.0, 1.2, 4.4, 2.5)
    flat = lambda x, y: np.where(shapely.contains_xy(body, x, y), 7.0, 6.0)
    cells, _planes = _draw(flat, HOUSE, own_bodies=[(3.7, 1.85, 7.0)])
    assert len(cells) == 1  # modelled as a chimney already
    bush = lambda x, y: np.where(shapely.contains_xy(body, x, y), 6.8 + 0.6 * np.sin(9 * x) * np.cos(8 * y), 6.0)
    assert len(_draw(bush, HOUSE)[0]) == 1
    low = lambda x, y: np.where(shapely.contains_xy(body, x, y), 6.25, 6.0)
    assert len(_draw(low, HOUSE)[0]) == 1


def test_body_at_the_ridge_and_a_bay_of_a_higher_roof():
    # the body on one roof side has the height of the other side's plane: a face of its own all the same
    body = box(5.0, 4.2, 6.4, 5.6)
    height = lambda x, y: np.where(shapely.contains_xy(body, x, y), 5.0 + 0.6 * y, _pitched(x, y))
    cells, planes = _draw(height, HOUSE)
    cell = _raised(cells, planes, (5.7, 5.3), float(_pitched(np.array([5.7]), np.array([5.3]))[0]))
    assert cell is not None and cell.symmetric_difference(body).area < 0.8
    # a 1.5 m bay of the higher roof belongs to that roof
    bay = Polygon([(0, 0), (5, 0), (5, 3), (6.5, 3), (6.5, 5), (5, 5), (5, 8), (0, 8)])
    cells, _planes = _draw(lambda x, y: np.where(shapely.contains_xy(bay, x, y), 8.5, 6.0), HOUSE)
    assert len(cells) == 2


def test_tips_of_an_oblong_storey_are_no_boxes():
    storey = rotate(box(3, 5.2, 13, 8.2), 35.0)
    cells, planes = _draw(lambda x, y: np.where(shapely.contains_xy(storey, x, y), 8.5, 6.0), box(0, 0, 16, 14))
    top = [cell for cell, plane in zip(cells, planes, strict=True) if _plane_heights(plane, np.asarray(cell.centroid.coords))[0] > 7.0]
    assert len(top) == 1 and top[0].symmetric_difference(storey).area < 0.08 * storey.area


def test_regular_outline_may_take_jags_but_no_strip():
    from samcloud.buildings.roof_plan import cuts_deep

    jagged = Polygon([(0, 0), (4, 0), (4, -0.4), (6, -0.4), (6, 0), (12, 0), (12, 8), (0, 8)])
    assert not cuts_deep(jagged, HOUSE)
    assert cuts_deep(jagged, box(0, 2, 12, 8))


def test_open_parts_come_from_the_first_build(monkeypatch):
    """Falling back means the building as it was: the kept roof must not decide which points are cut off."""
    from samcloud.buildings import canopies, reconstruct
    from samcloud.drone.contracts import BuildingModel, PointSet

    def model(tag, *_args, **_kwargs):
        return BuildingModel(1, "2.2", np.empty((0, 3)), np.empty((0, 3), dtype=int), np.empty(0, dtype=np.uint8), "ok", tag, heights={})

    seen = []
    monkeypatch.setattr(reconstruct, "_building_mesh", lambda *a, **k: None)
    monkeypatch.setattr(reconstruct, "_closed_best", lambda *a, **k: model("first"))
    monkeypatch.setattr(reconstruct, "_best_roof", lambda first, *a, **k: model("second of " + first.reason))
    monkeypatch.setattr(canopies, "open_parts", lambda built, *a, **k: seen.append(built.reason) or [])
    points = PointSet(xyz=np.zeros((3, 3)), classes=np.zeros(3, dtype=int))
    result = reconstruct.reconstruct_building(points, 1, config={"buildings": {}}, context_points=points, dtm_sampler=lambda x, y: 0.0)
    assert seen == ["first"] and result.reason == "second of first"


def _drawn_edges(vertices, faces):
    """Lengths of the edges between two faces more than 3 degrees apart."""
    corners = vertices[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    sides = {}
    for index, face in enumerate(faces.tolist()):
        for a, b in zip(face, face[1:] + face[:1]):
            sides.setdefault(frozenset((a, b)), []).append(index)
    return [float(np.linalg.norm(np.subtract(*vertices[list(edge)]))) for edge, on in sides.items()
            if len(on) == 2 and normal[on[0]] @ normal[on[1]] < np.cos(np.radians(3.0))]


def test_a_double_corner_draws_no_edge_across_the_roof():
    # pitched roof, eave corner doubled 15 mm apart at one height: the needle between the two lies level in a 27 degree roof
    vertices = np.array([(0, 0, 0), (9.99, -0.012, 0), (10, 0, 0), (10, 5, 2.5), (5, 0.6, 0.3), (0, 5, 2.5)], float)
    faces = np.array([(0, 1, 2), (0, 2, 4), (2, 3, 4), (3, 5, 4), (5, 0, 4)])
    result = without_slivers(vertices, faces, np.full(len(faces), 2))
    assert max(_drawn_edges(vertices, faces)) == pytest.approx(10.0)
    assert max(_drawn_edges(vertices, result)) < 6.0
    area = lambda rows: np.cross(vertices[rows][:, 1, :2] - vertices[rows][:, 0, :2], vertices[rows][:, 2, :2] - vertices[rows][:, 0, :2])
    assert (area(result) > 0).all() and area(result).sum() == pytest.approx(area(faces).sum())


def test_a_real_narrow_roof_strip_stays():
    # a 4 cm wide strip falling 20 cm (a step drawn as a steep face) is no needle of the roof beside it
    vertices = np.array([(0, 0, 0), (10, 0, 0), (10, 0.04, 0.2), (0, 0.04, 0.2), (10, 5, 0.2), (0, 5, 0.2)], float)
    faces = np.array([(0, 1, 2), (0, 2, 3), (3, 2, 4), (3, 4, 5)])
    assert np.array_equal(without_slivers(vertices, faces, np.full(len(faces), 2)), faces)


def _window(facade_index, u0, u1, z0=1.0, z1=2.0):
    return Opening(building_id=1, facade_index=facade_index, kind="window", u0=u0, u1=u1, z0=z0, z1=z1, evidence=Evidence(views=3, points=50))


def test_windows_of_the_first_roof_move_onto_the_straightened_wall():
    first = facade_surfaces(_walls(((0.0, 0.0), (10.0, 0.0))), [])
    records = opening_records([_window(0, 1.0, 2.0), _window(0, 5.0, 6.0), _window(0, 9.0, 9.9)], first)
    # the new wall stands 0.7 m further back and ends 0.4 m earlier; the detector found the first window on it again
    second = facade_surfaces(_walls(((0.0, 0.7), (9.6, 0.7)), ((9.6, 0.7), (9.6, 8.0))), [])
    host = next(surface for surface in second if abs(surface.direction_xy[0]) > 0.9)
    carried, lost = carry_openings(records, [_window(host.facade_index, 1.1, 2.1)], second)
    assert lost == [] and [(item.facade_index, round(item.u0, 2), round(item.u1, 2), item.status) for item in carried] == [
        (host.facade_index, 5.0, 6.0, "warning"), (host.facade_index, 8.65, 9.55, "warning")]
    assert len(carry_openings(records + records, [], second)[0]) == 3  # measured twice on the first roof, placed once
    # no wall of this direction within reach, or none this high: the window is lost
    for walls in (_walls(((0.0, 1.5), (10.0, 1.5))), _walls(((5.0, 0.0), (5.0, 8.0))), _walls(((0.0, 0.0), (10.0, 0.0)), z=1.5)):
        assert len(carry_openings(records, [], facade_surfaces(walls, []))[1]) == 3


def test_the_first_roof_is_searched_for_windows_on_the_walls_as_numbered_too():
    model = _walls(((0.0, 0.0), (6.0, 0.0)), ((6.0, 0.0), (6.0, 8.0)))
    walls = facade_surfaces(model, [], as_numbered=True)
    assert [wall.face_indices for wall in walls] == [group.face_indices for group in numbering_surfaces(model)]
    assert [round(wall.length, 3) for wall in walls] == [6.0, 8.0]
