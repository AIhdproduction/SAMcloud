# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor buildings: welded ridges, planar roof facets, facade window grid, window plan symbols, base slab."""

import numpy as np
from shapely.geometry import Polygon

from samcloud.bim.core.ifc.writer import write_ifc
from samcloud.buildings.extrude import extrude_lod22
from samcloud.buildings.openings import detect_building_openings
from samcloud.buildings.partition import Partition, _adjacency
from samcloud.drone.contracts import BUILDING, WINDOW, BuildingModel, LocalFrame, Opening, PointSet, RoofPlane
from samcloud.outdoor_model.buildings import build_building_elements, roof_line_sets, to_dxf_entities
from samcloud.outdoor_model.scene import assemble_scene

FRAME = LocalFrame((2600000.0, 1200000.0, 400.0))


def _plane(slope_y: float, z0: float) -> RoofPlane:
    """z = z0 + slope_y * y."""
    normal = np.array([0.0, -slope_y, 1.0])
    k = float(np.linalg.norm(normal))
    return RoofPlane(normal / k, -z0 / k, np.arange(10), 0.01)


def _gable(end_offset: float):
    """Gable 10 x 6 m, ridge on y = 3; the west ridge end is `end_offset` off the plane intersection."""
    south = Polygon([(0, 0), (10, 0), (10, 3.0), (0, 3.0 + end_offset)])
    north = Polygon([(0, 3.0 + end_offset), (10, 3.0), (10, 6), (0, 6)])
    cells = [south, north]
    planes = [_plane(0.3, 3.0), _plane(-0.3, 4.8)]  # both 3.9 m on y = 3
    return Partition(cells, _adjacency(cells)), np.array([1, 2]), planes, Polygon([(0, 0), (10, 0), (10, 6), (0, 6)])


def _lines(vertices, faces, roles):
    return roof_line_sets(vertices, faces[roles == 2])


def test_ridge_end_off_the_intersection_is_welded_into_one_ridge_line():
    partition, labels, planes, footprint = _gable(0.15)  # 4.5 cm height gap at the west end
    welded = extrude_lod22(partition, labels, planes, footprint, 0.0)
    raw = extrude_lod22(partition, labels, planes, footprint, 0.0, ridge_weld_m=0.0)
    _outline, inner = _lines(*welded)
    assert len(inner) == 1 and len(inner[0]) == 2  # the ridge is one straight inner line
    raw_outline, raw_inner = _lines(*raw)
    assert not raw_inner  # without welding the ridge is a sliver step wall (outline on both sides)
    walls = welded[1][welded[2] == 1]
    heights = np.ptp(welded[0][walls][:, :, 2], axis=1)
    assert heights.min() > 0.5  # no sliver step wall left


def test_a_real_step_between_parallel_planes_is_not_welded():
    cells = [Polygon([(0, 0), (10, 0), (10, 3), (0, 3)]), Polygon([(0, 3), (10, 3), (10, 6), (0, 6)])]
    planes = [_plane(0.0, 4.0), _plane(0.0, 4.1)]  # flat roofs 10 cm apart
    vertices, faces, roles = extrude_lod22(Partition(cells, _adjacency(cells)), np.array([1, 2]), planes, Polygon([(0, 0), (10, 0), (10, 6), (0, 6)]), 0.0)
    roof_z = np.unique(np.round(vertices[np.unique(faces[roles == 2])][:, 2], 3))
    assert set(roof_z) == {4.0, 4.1}


def test_triangle_seams_of_a_slightly_warped_face_are_no_roof_lines():
    # a fan of thin triangles whose apex is 2 cm off the plane: one facet, only the outline is drawn
    ring = [(0, 0, 3.0), (8, 0, 3.0), (8, 1, 3.0), (6, 1, 3.0), (4, 1, 3.0), (2, 1, 3.0), (0, 1, 3.02)]
    vertices = np.array(ring, float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 6]])
    outline, inner = roof_line_sets(vertices, faces)
    assert not inner and outline


def _facade_cloud(rng):
    """Wall points on the y = 0 facade (10 x 3 m) with two window holes; window points only on the frames."""
    u, z = np.meshgrid(np.arange(0.02, 10.0, 0.05), np.arange(0.02, 3.0, 0.05))
    u, z = u.ravel() + rng.normal(0, 0.01, u.size), z.ravel() + rng.normal(0, 0.01, u.size)
    holes = [(2.0, 3.2, 1.0, 2.2), (3.6, 4.8, 1.0, 2.2)]  # 0.4 m pier between them
    in_hole = np.zeros(u.size, bool)
    for u0, u1, z0, z1 in holes:
        in_hole |= (u > u0) & (u < u1) & (z > z0) & (z < z1)
    wall = np.column_stack([u[~in_hole], rng.normal(0, 0.01, (~in_hole).sum()), z[~in_hole]])
    frames = []
    for u0, u1, z0, z1 in holes:  # frame points along the left and right jambs only
        for edge in (u0 + 0.05, u1 - 0.05):
            zz = np.arange(z0 + 0.05, z1 - 0.05, 0.03)
            frames.append(np.column_stack([np.full(zz.size, edge) + rng.normal(0, 0.01, zz.size), rng.normal(0.08, 0.01, zz.size), zz]))
    windows = np.vstack(frames)
    return wall, windows, holes


def _box_model():
    vertices = np.array([[0, 0, 0], [10, 0, 0], [10, 6, 0], [0, 6, 0], [0, 0, 3], [10, 0, 3], [10, 6, 3], [0, 6, 3]], float)
    faces = np.array([[0, 1, 4], [1, 5, 4], [1, 2, 5], [2, 6, 5], [2, 3, 6], [3, 7, 6], [3, 0, 7], [0, 4, 7]])
    return BuildingModel(5, "2.2", vertices, faces, np.ones(len(faces), np.uint8), "ok")


def test_window_grid_uses_context_window_points_and_facade_holes():
    rng = np.random.default_rng(4)
    wall, windows, holes = _facade_cloud(rng)
    building = PointSet(wall, np.full(len(wall), BUILDING, np.uint16), view_count=np.full(len(wall), 6, np.uint16))
    context = PointSet(np.vstack([wall, windows]), np.concatenate([np.full(len(wall), BUILDING), np.full(len(windows), WINDOW)]).astype(np.uint16),
                       view_count=np.full(len(wall) + len(windows), 6, np.uint16))
    alone, _qa = detect_building_openings(building, _box_model(), [], dtm_sampler=lambda x, y: 0.0)
    assert not alone  # the building instance holds no window-class points
    openings, _qa = detect_building_openings(building, _box_model(), [], dtm_sampler=lambda x, y: 0.0, context_points=context)
    found = sorted((o for o in openings if o.facade_index >= 0 and o.kind == "window"), key=lambda o: o.u0)
    assert len(found) == 2  # the pier splits the two windows
    for opening, (u0, u1, z0, z1) in zip(found, holes):
        assert abs(opening.u0 - u0) <= 0.15 and abs(opening.u1 - u1) <= 0.15  # as wide as the hole, not only the frames
        assert abs(opening.z0 - z0) <= 0.15 and abs(opening.z1 - z1) <= 0.15
    assert abs(found[0].z0 - found[1].z0) < 1e-9  # one window row


def _gable_model():
    vertices = np.array([[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0], [0, 0, 2], [4, 0, 2], [4, 3, 2], [0, 3, 2], [2, 0, 3], [2, 3, 3]], float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 8], [4, 8, 9], [5, 6, 8], [6, 9, 8], [6, 7, 9], [7, 4, 9]])
    roles = np.array([0, 0] + [1] * 8 + [2] * 6)
    return BuildingModel(7, "2.2", vertices, faces, roles, "ok")


def test_window_plan_symbol_is_a_rectangle_on_the_facade_line_inside_the_building():
    elements, _qa = build_building_elements([_gable_model()], {7: [Opening(7, 0, "window", 0.5, 1.5, 0.7, 1.6)]}, {})
    dxf = to_dxf_entities(elements, FRAME)
    rectangles = [e for e in dxf["S-BLDG-WIND"] if e["type"] == "lwpolyline"]
    assert len(rectangles) == 1 and rectangles[0]["closed"]
    corners = np.asarray(rectangles[0]["points"], float) - np.asarray(FRAME.origin_lv95)
    outline = Polygon([(0, 0), (4, 0), (4, 3), (0, 3)])
    assert outline.buffer(1e-6).covers(Polygon(corners[:, :2]))  # into the building, not outside the facade
    assert np.allclose(corners[:, 2], 0.7, atol=1e-6)  # at the sill height (absolute)
    widths = sorted({round(float(np.ptp(corners[:, 0])), 3), round(float(np.ptp(corners[:, 1])), 3)})
    assert widths[1] == 1.0  # window width along the facade
    assert len(dxf["S-BLDG-WIND"]) == 1  # one entity per window: DXF count = IFC count (QA rule 15)


def test_ifc_window_lies_where_the_opening_was_measured(tmp_path):
    import ifcopenshell
    import ifcopenshell.geom

    elements, _qa = build_building_elements([_gable_model()], {7: [Opening(7, 0, "window", 0.5, 1.5, 0.7, 1.6)]}, {})
    path = tmp_path / "out.ifc"
    write_ifc(assemble_scene(elements, frame=FRAME), path)
    model = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    window = model.by_type("IfcWindow")[0]
    vertices = np.asarray(ifcopenshell.geom.create_shape(settings, window).geometry.verts, float).reshape(-1, 3)
    host = next(e for e in elements if getattr(e, "id", "") .endswith("-facade-0"))
    a, b = np.asarray(host.params.start), np.asarray(host.params.end)
    direction = (b - a) / np.linalg.norm(b - a)
    u = (vertices[:, :2] - a) @ direction
    assert abs(u.min() - 0.5) < 0.02 and abs(u.max() - 1.5) < 0.02  # u0 .. u1 along the facade, not shifted by half the width
    assert abs(vertices[:, 2].min() - 0.7) < 0.02 and abs(vertices[:, 2].max() - 1.6) < 0.02


def test_ifc_building_is_closed_at_the_bottom_with_a_base_slab(tmp_path):
    import ifcopenshell

    elements, _qa = build_building_elements([_gable_model()], {}, {})
    path = tmp_path / "out.ifc"
    write_ifc(assemble_scene(elements, frame=FRAME), path)
    model = ifcopenshell.open(str(path))
    slabs = [s for s in model.by_type("IfcSlab") if s.PredefinedType == "BASESLAB"]
    assert len(slabs) == 1
    assert slabs[0].ContainedInStructure[0].RelatingStructure.is_a("IfcBuilding")
    item = slabs[0].Representation.Representations[0].Items[0]
    assert item.is_a("IfcTriangulatedFaceSet") and len(item.CoordIndex) == 2
    # walls + roof + base slab together form a closed shell (every edge used twice)
    from collections import Counter

    edges = Counter()
    for product in [*model.by_type("IfcWall"), *model.by_type("IfcRoof"), *slabs]:
        face_set = product.Representation.Representations[0].Items[0]
        points = [tuple(round(c, 6) for c in p) for p in face_set.Coordinates.CoordList]
        for a, b, c in face_set.CoordIndex:
            for p, q in ((a, b), (b, c), (c, a)):
                edges[tuple(sorted((points[p - 1], points[q - 1])))] += 1
    assert edges and set(edges.values()) == {2}
