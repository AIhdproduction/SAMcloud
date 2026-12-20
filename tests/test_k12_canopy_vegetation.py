# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Canopies and vegetation: synthetic regression tests for the open-below canopy conversion, the shrub body fill,
the crown rejection and the vegetation shape-fit check.

Synthetic data only (no project fixtures), so the module stays fast (< 20 s).  Every model is built from
``extrude_lod1``; the terrain is flat at 0.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon

from samcloud.assistant.quality.outdoor_geometry import check_vegetation_shape_fit
from samcloud.bim.core.ifc.shapes import shrub_mesh
from samcloud.buildings.canopies import convert_open_buildings, open_below
from samcloud.buildings.extrude import extrude_lod1
from samcloud.drone.contracts import ShrubInstance, TreeInstance
from samcloud.environment.vegetation import shrub_body_fill, shrubs_beside_trees

# Flat terrain: the samplers are called with an (N, 2) array of plan positions.
GROUND_SAMPLER = lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2)))  # noqa: E731


def _grid(
    x0: float, x1: float, y0: float, y1: float, step: float
) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = np.meshgrid(
        np.arange(x0 + step / 2.0, x1, step), np.arange(y0 + step / 2.0, y1, step)
    )
    return gx.ravel(), gy.ravel()


def _model(poly: Polygon, top_z: float, building_id: int) -> SimpleNamespace:
    """A reconstructed building model as the pipeline hands it to the canopy code.

    ``building_id`` is set first: SimpleNamespace equality compares its attributes in insertion order, and models of one
    scene have distinct ids (production compares unique BuildingModel ids the same way).
    """
    vertices, faces, roles = extrude_lod1(poly, top_z, 0.0)
    return SimpleNamespace(
        building_id=building_id,
        vertices=vertices,
        faces=faces,
        face_roles=roles,
        heights={},
        status="ok",
    )


def _roof_and_ground(
    poly: Polygon, top_z: float = 3.0, step: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Roof points (class 6) at ``top_z`` and ``top_z - 0.2`` plus ground points (class 2) at 0 on a plan grid."""
    x0, y0, x1, y1 = poly.bounds
    gx, gy = _grid(x0, x1, y0, y1, step)
    roof_top = np.column_stack([gx, gy, np.full(len(gx), top_z)])
    roof_low = np.column_stack([gx, gy, np.full(len(gx), top_z - 0.2)])
    ground = np.column_stack([gx, gy, np.zeros(len(gx))])
    xyz = np.vstack([roof_top, roof_low, ground])
    classes = np.concatenate(
        [np.full(len(roof_top), 6), np.full(len(roof_low), 6), np.full(len(ground), 2)]
    )
    return xyz, classes


def _wall_points(
    poly: Polygon, z0: float = 0.3, z1: float = 2.5, step: float = 0.2, dz: float = 0.1
) -> np.ndarray:
    """Wall-class points (6) along all four outline sides, every ``step`` m in plan and every ``dz`` m in height."""
    ring = list(poly.exterior.coords)[:-1]
    out = []
    for a, b in zip(ring, ring[1:] + [ring[0]]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = float(np.linalg.norm(b - a))
        for d in np.arange(step / 2.0, length, step):
            point = a + (b - a) * (d / length)
            for z in np.arange(z0, z1 + 1e-9, dz):
                out.append((point[0], point[1], float(z)))
    return np.asarray(out, float)


def _sorted_cloud(xyz: np.ndarray, classes: np.ndarray) -> SimpleNamespace:
    """A working cloud sorted by x (the quality check uses ``searchsorted`` on the x column)."""
    xyz = np.asarray(xyz, float)
    classes = np.asarray(classes)
    order = np.argsort(xyz[:, 0], kind="mergesort")
    return SimpleNamespace(xyz=xyz[order], classes=classes[order])


# ---------------------------------------------------------------------------------------------- A. open_below


def test_canopy_between_two_buildings_stays_open_underneath() -> None:
    poly = Polygon([(0, 0), (10, 0), (10, 3), (0, 3)])
    model = _model(poly, 3.0, 5)
    xyz, classes = _roof_and_ground(poly, 3.0, step=0.2)

    record = open_below(model, xyz, classes, GROUND_SAMPLER)

    assert isinstance(record, dict)
    assert record["status"] == "ok"
    assert abs(record["top_z"] - 3.0) < 0.05
    assert 0.2 <= record["thickness"] <= 1.5
    assert record["outline"] and len(record["outline"]) >= 4
    assert isinstance(record["columns"], list)


def test_normal_building_with_wall_points_stays_closed() -> None:
    poly = Polygon([(0, 0), (10, 0), (10, 3), (0, 3)])
    model = _model(poly, 3.0, 5)
    xyz, classes = _roof_and_ground(poly, 3.0, step=0.2)
    walls = _wall_points(poly, 0.3, 2.5, step=0.2, dz=0.1)
    xyz = np.vstack([xyz, walls])
    classes = np.concatenate([classes, np.full(len(walls), 6)])

    assert open_below(model, xyz, classes, GROUND_SAMPLER) is None


def test_column_below_the_canopy_is_measured() -> None:
    poly = Polygon([(0, 0), (10, 0), (10, 3), (0, 3)])
    model = _model(poly, 3.0, 5)
    xyz, classes = _roof_and_ground(poly, 3.0, step=0.2)
    cx, cy = 5.0, 1.5
    xs = np.arange(cx - 0.15, cx + 0.15 + 1e-9, 0.05)
    ys = np.arange(cy - 0.15, cy + 0.15 + 1e-9, 0.05)
    zs = np.arange(0.5, 2.45, 0.1)
    column = np.asarray([(x, y, z) for x in xs for y in ys for z in zs], float)
    assert len(column) >= 40
    xyz = np.vstack([xyz, column])
    classes = np.concatenate([classes, np.full(len(column), 108)])

    record = open_below(model, xyz, classes, GROUND_SAMPLER)

    assert record is not None
    assert len(record["columns"]) == 1
    assert record["columns"][0]["points"] >= 40


# ------------------------------------------------------------------------------------- B. convert_open_buildings


def test_convert_open_buildings_attaches_the_open_roof_to_its_host() -> None:
    open_poly = Polygon([(0, 0), (10, 0), (10, 3), (0, 3)])
    host_poly = Polygon([(10, 0), (20, 0), (20, 10), (10, 10)])
    open_model = _model(open_poly, 3.0, 5)
    host_model = _model(host_poly, 3.0, 1)

    open_xyz, open_classes = _roof_and_ground(open_poly, 3.0, step=0.2)
    walls = _wall_points(host_poly, 0.3, 2.5, step=0.2, dz=0.1)
    hx, hy = _grid(10, 20, 0, 10, 0.2)
    host_ground = np.column_stack([hx, hy, np.zeros(len(hx))])
    xyz = np.vstack([open_xyz, walls, host_ground])
    classes = np.concatenate(
        [open_classes, np.full(len(walls), 6), np.full(len(host_ground), 2)]
    )
    cloud = SimpleNamespace(xyz=xyz, classes=classes)

    returned, report = convert_open_buildings(
        [host_model, open_model],
        cloud,
        GROUND_SAMPLER,
        {"buildings": {"canopies": {"enabled": True}}},
    )

    assert all(model is not open_model for model in returned)
    assert [model.building_id for model in returned] == [1]
    assert len(report["converted"]) == 1
    assert report["converted"][0]["building"] == 5

    canopies = host_model.heights["canopies"]
    assert len(canopies) == 1
    assert canopies[0]["id"] == "building-1-canopy-1"
    assert canopies[0]["status"] == "ok"
    assert canopies[0]["top_z"] == 3.0


def test_free_standing_open_building_keeps_its_measured_roof_shape() -> None:
    """Without a host the open building becomes a slab from its measured underside, but its roof keeps the modelled
    shape (levels / slopes): only the walls end at the underside (it was a flat box at the mean roof height)."""
    import trimesh

    poly = Polygon([(0, 0), (10, 0), (10, 6), (0, 6)])
    model = _model(poly, 3.0, 7)
    roof_vertices = np.unique(model.faces[model.face_roles == 2])
    model.vertices[roof_vertices, 2] += 0.05 * model.vertices[roof_vertices, 0]  # roof rising 3.0 -> 3.5 m
    xyz, classes = _roof_and_ground(poly, 3.0, step=0.2)
    faces_before = model.faces.copy()
    kept, report = convert_open_buildings([model], SimpleNamespace(xyz=xyz, classes=classes), GROUND_SAMPLER,
                                          {"buildings": {"canopies": {"enabled": True}}})
    assert kept == [model] and len(report["slabs"]) == 1
    underside = report["slabs"][0]["underside_z"]
    roof_z = model.vertices[np.unique(model.faces[model.face_roles == 2])][:, 2]
    assert abs(float(roof_z.max()) - 3.5) < 1e-6 and abs(float(roof_z.min()) - 3.0) < 1e-6
    assert abs(float(model.vertices[:, 2].min()) - underside) < 1e-6 and underside > 2.0
    assert np.array_equal(model.faces, faces_before)
    assert trimesh.Trimesh(model.vertices, model.faces, process=False).is_watertight


# ------------------------------------------------------------------------ C. shrub_body_fill / shrubs_beside_trees


def _shrub_outline() -> Polygon:
    return Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])


def test_shrub_body_fill_full_and_top_only() -> None:
    outline = _shrub_outline()
    xs = np.arange(0.05, 2.0, 0.1)
    ys = np.arange(0.05, 2.0, 0.1)

    zs_full = np.arange(0.5, 2.01, 0.25)
    filled = np.asarray([(x, y, z) for x in xs for y in ys for z in zs_full], float)
    assert shrub_body_fill(filled, outline, 2.0) >= 0.9

    zs_top = np.asarray([2.25, 2.5])
    top_only = np.asarray([(x, y, z) for x in xs for y in ys for z in zs_top], float)
    assert shrub_body_fill(top_only, outline, 2.5) <= 0.25


def test_shrub_under_crown_is_rejected_but_low_shrub_stays() -> None:
    outline = Polygon([(9.5, 9.5), (10.5, 9.5), (10.5, 10.5), (9.5, 10.5)])
    tree = TreeInstance(
        tree_id=0,
        trunk_xy=(10.0, 10.0),
        base_z=0.0,
        height_m=8.0,
        crown_diameter_m=6.0,
        trunk_diameter_m=0.3,
        point_indices=np.zeros(0, dtype=int),
        crown_base_z=3.0,
    )
    dtm = lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2)))  # noqa: E731

    tall = ShrubInstance(0, outline, 2.8)
    low = ShrubInstance(1, outline, 1.0)
    result = shrubs_beside_trees([tall, low], [tree], dtm)

    assert tall.status == "rejected"
    assert "crown" in tall.reason
    assert low.status == "ok"


# ---------------------------------------------------------------------------------------------- D. shrub_mesh


def test_shrub_mesh_is_an_ellipsoid_with_mid_height_widest_ring() -> None:
    base_z, height = 0.5, 2.0
    vertices, triangles = shrub_mesh([[0, 0], [2, 0], [2, 2], [0, 2]], base_z, height)
    assert triangles

    z = np.asarray([vertex[2] for vertex in vertices], float)
    xy = np.asarray([[vertex[0], vertex[1]] for vertex in vertices], float)

    assert abs(float(z.min()) - base_z) <= 1e-6
    assert abs(float(z.max()) - (base_z + height)) <= 1e-6

    # the outline's minimum rotated rectangle is the 2 x 2 square, centre (1, 1)
    distance = np.hypot(xy[:, 0] - 1.0, xy[:, 1] - 1.0)
    widest_z = float(z[int(np.argmax(distance))])
    assert abs(widest_z - (base_z + height / 2.0)) <= 1e-6


# ------------------------------------------------------------------ E. check_vegetation_shape_fit (fake context)


def _shrub_element(
    element_id: str, outline: list[list[float]], height: float
) -> SimpleNamespace:
    return SimpleNamespace(
        id=element_id,
        name=f"Busch {element_id}",
        params=SimpleNamespace(outline=outline, base_z=0.0, height=height),
    )


def test_check_vegetation_shape_fit_passes_a_filled_shrub() -> None:
    xs = np.arange(0.05, 2.0, 0.1)
    ys = np.arange(0.05, 2.0, 0.1)
    zs = np.arange(0.0, 2.01, 0.1)
    points = np.asarray([(x, y, z) for x in xs for y in ys for z in zs], float)
    cloud = _sorted_cloud(points, np.full(len(points), 3))
    shrub = _shrub_element("s1", [[0, 0], [2, 0], [2, 2], [0, 2]], 2.0)

    ctx = SimpleNamespace(cloud=cloud, of=lambda kind: {"shrub": [shrub]}.get(kind, []))
    check = check_vegetation_shape_fit(ctx)

    assert check.passed is True
    assert check.element_ids == []


def test_check_vegetation_shape_fit_flags_a_shrub_with_only_top_points() -> None:
    xs = np.arange(0.05, 2.0, 0.1)
    ys = np.arange(0.05, 2.0, 0.1)
    zs = np.arange(2.75, 3.01, 0.05)
    points = np.asarray([(x, y, z) for x in xs for y in ys for z in zs], float)
    cloud = _sorted_cloud(points, np.full(len(points), 3))
    shrub = _shrub_element("s2", [[0, 0], [2, 0], [2, 2], [0, 2]], 3.0)

    ctx = SimpleNamespace(cloud=cloud, of=lambda kind: {"shrub": [shrub]}.get(kind, []))
    check = check_vegetation_shape_fit(ctx)

    assert check.passed is False
    assert "s2" in check.element_ids


def test_check_vegetation_shape_fit_flags_a_shrub_under_the_crown() -> None:
    tree_points = []
    for x in np.arange(7.05, 13.0, 0.3):
        for y in np.arange(7.05, 13.0, 0.3):
            if (x - 10.0) ** 2 + (y - 10.0) ** 2 <= 9.0:
                for z in np.arange(3.0, 8.01, 0.5):
                    tree_points.append((x, y, z))
    shrub_points = [
        (x, y, z)
        for x in np.arange(9.55, 10.5, 0.1)
        for y in np.arange(9.55, 10.5, 0.1)
        for z in np.arange(0.0, 2.81, 0.1)
    ]
    points = np.asarray(tree_points + shrub_points, float)
    cloud = _sorted_cloud(points, np.full(len(points), 3))

    tree = SimpleNamespace(
        id="t1",
        name="Baum 1",
        params=SimpleNamespace(
            trunk_xy=[10.0, 10.0],
            crown_offset=[0.0, 0.0],
            crown_diameter=6.0,
            crown_base_z=3.0,
            base_z=0.0,
            height=8.0,
        ),
    )
    shrub = _shrub_element(
        "s3", [[9.5, 9.5], [10.5, 9.5], [10.5, 10.5], [9.5, 10.5]], 2.8
    )

    ctx = SimpleNamespace(
        cloud=cloud,
        of=lambda kind: {"shrub": [shrub], "tree": [tree]}.get(kind, []),
    )
    check = check_vegetation_shape_fit(ctx)

    assert check.passed is False
    assert "crown" in check.details
    assert "s3" in check.element_ids

