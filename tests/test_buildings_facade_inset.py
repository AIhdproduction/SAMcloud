# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Facade walls on the measured facade with the roof overhang as a slab (samcloud/buildings/overhang.py)."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from shapely.geometry import Point, Polygon, box

from samcloud.buildings.extrude import roof_top_function
from samcloud.buildings.overhang import (
    ccw_ring, extrude_overhang, facade_inset_settings, facade_polygon, measure_facade_offsets, offset_ring, plane_roof_function, roof_top_mask,
)
from samcloud.buildings.partition import Partition
from samcloud.drone.contracts import RoofPlane
from samcloud.outdoor_model.buildings import roof_face_groups, roof_line_sets

RNG = np.random.default_rng(11)
OUTLINE = box(0.03, 0.07, 12.41, 8.29)  # roof outline incl. overhang (not on round coordinates)
INSET = {"south": 0.31, "east": 0.27, "north": 0.0, "west": 0.43}  # measured facade behind the roof outline


def _wall(x0, y0, x1, y1, normal, z0=0.6, z1=4.3, density=600):
    length = float(np.hypot(x1 - x0, y1 - y0))
    count = int(length * (z1 - z0) * density / 10)
    t = RNG.uniform(0, 1, count)
    xyz = np.column_stack((x0 + t * (x1 - x0), y0 + t * (y1 - y0), RNG.uniform(z0, z1, count)))
    xyz[:, :2] += np.asarray(normal)[None, :] * RNG.normal(0, 0.015, count)[:, None]
    normals = np.tile([normal[0], normal[1], 0.0], (count, 1)) + RNG.normal(0, 0.05, (count, 3))
    return xyz, normals


def _facade_points():
    x0, y0, x1, y1 = OUTLINE.bounds
    sx0, sy0, sx1, sy1 = x0 + INSET["west"], y0 + INSET["south"], x1 - INSET["east"], y1 - INSET["north"]
    parts = [
        _wall(sx0, sy0, sx1, sy0, (0, -1)), _wall(sx1, sy0, sx1, sy1, (1, 0)),
        _wall(sx1, sy1, sx0, sy1, (0, 1)), _wall(sx0, sy1, sx0, sy0, (-1, 0)),
        _wall(sx0 + 2.0, sy0 - 0.35, sx0 + 3.1, sy0 - 0.35, (0, -1), z0=0.6, z1=1.2, density=300),  # low attachment in front
    ]
    xyz = np.vstack([p[0] for p in parts])
    normals = np.vstack([p[1] for p in parts])
    roof = np.column_stack((RNG.uniform(x0, x1, 3000), RNG.uniform(y0, y1, 3000), np.full(3000, 6.0) + RNG.normal(0, 0.02, 3000)))
    xyz = np.vstack((xyz, roof))
    normals = np.vstack((normals, np.tile([0.0, 0.0, 1.0], (len(roof), 1))))
    classes = np.r_[np.full(len(xyz) - len(roof), 6), np.full(len(roof), 145)]
    return xyz, normals, classes


def _flat_partition():
    plane = RoofPlane(np.array([0.0, 0.0, 1.0]), -6.0, np.arange(10), 0.01)
    return Partition([OUTLINE], []), np.array([1]), [plane]


def _gable_partition():
    x0, y0, x1, y1 = OUTLINE.bounds
    ym = 0.5 * (y0 + y1)
    slope = 0.5
    north = RoofPlane(np.array([0.0, slope, 1.0]) / np.linalg.norm([0.0, slope, 1.0]), 0.0, np.arange(10), 0.01)
    south = RoofPlane(np.array([0.0, -slope, 1.0]) / np.linalg.norm([0.0, -slope, 1.0]), 0.0, np.arange(10), 0.01)
    # z = 7 - slope * |y - ym|  ->  n.(x, y, z) + d = 0
    north.d = -float(north.normal[2] * 7.0 + north.normal[1] * ym)
    south.d = -float(south.normal[2] * 7.0 + south.normal[1] * ym)
    cells = [box(x0, y0, x1, ym), box(x0, ym, x1, y1)]
    return Partition(cells, [(0, 1, x1 - x0)]), np.array([2, 1]), [north, south]


def _heights(labels, planes):
    def heights(cell, xy):
        plane = planes[int(labels[cell]) - 1]
        return -(xy @ np.asarray(plane.normal[:2]) + plane.d) / plane.normal[2]
    return heights


def test_measure_facade_offsets_finds_each_facade_behind_the_overhang():
    xyz, normals, classes = _facade_points()
    partition, labels, planes = _flat_partition()
    offsets, report = measure_facade_offsets(ccw_ring(OUTLINE), xyz, normals, classes, ground_fn=lambda xy: np.zeros(len(xy)),
                                             roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)), settings={"enabled": True})
    ring = ccw_ring(OUTLINE)
    for index, (first, second) in enumerate(zip(ring, np.roll(ring, -1, axis=0))):
        mid = 0.5 * (first + second)
        side = "south" if abs(mid[1] - OUTLINE.bounds[1]) < 1e-6 else "north" if abs(mid[1] - OUTLINE.bounds[3]) < 1e-6 else "west" if abs(mid[0] - OUTLINE.bounds[0]) < 1e-6 else "east"
        expected = INSET[side]
        if expected < 0.05:
            assert report[index]["status"] == "on outline" and np.allclose(offsets[index], 0.0)
        else:
            assert report[index]["status"] == "inset"
            assert np.allclose(offsets[index], expected, atol=0.03), (side, offsets[index])


def test_offset_ring_keeps_directions_and_intersects_shifted_lines():
    ring = ccw_ring(box(0.0, 0.0, 10.0, 6.0))
    moved = offset_ring(ring, np.array([0.3, 0.2, 0.0, 0.5]))
    polygon = Polygon(moved)
    assert polygon.is_valid
    assert polygon.bounds == pytest.approx((0.0, 0.5, 9.7, 5.8), abs=1e-9)  # ring starts at (10, 0): east, north, west, south
    tilted = offset_ring(ring, np.array([[0.1, 0.4], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]))  # the south facade turns slightly
    assert Polygon(tilted).is_valid and Polygon(tilted).area < 60.0


@pytest.mark.parametrize("kind", ["flat", "gable"])
def test_overhang_mesh_is_closed_with_walls_on_the_facade(kind):
    partition, labels, planes = _flat_partition() if kind == "flat" else _gable_partition()
    xyz, normals, classes = _facade_points()
    settings = facade_inset_settings({"enabled": True})
    offsets, _report = measure_facade_offsets(ccw_ring(OUTLINE), xyz, normals, classes, ground_fn=lambda xy: np.zeros(len(xy)),
                                              roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)), settings=settings)
    facade, strips, reason, used = facade_polygon(OUTLINE, offsets, settings)
    assert facade is not None and reason == ""
    ground = lambda x, y=None: 0.12 + 0.01 * (x if y is not None else x[0])  # noqa: E731 - gently sloping terrain
    top = roof_top_function(partition, labels, planes, ground)
    vertices, faces, roles = extrude_overhang(partition.cells, top, facade, strips, ground, thickness=0.2, max_edge_m=2.0)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.is_volume and mesh.volume > 0
    # every wall face lies on the facade polygon, never on the roof outline where an overhang was measured
    walls = faces[roles == 1]
    for tri in walls:
        centre = vertices[tri].mean(axis=0)
        assert facade.exterior.distance(Point(centre[:2])) < 1e-3
    # roof top area = roof outline (overhang kept), floor = facade polygon
    top_mask = roof_top_mask(vertices, faces, roles)
    plan = lambda tris: sum(Polygon(vertices[t, :2]).area for t in tris)  # noqa: E731
    assert plan(faces[top_mask]) == pytest.approx(OUTLINE.area, rel=1e-3)
    assert plan(faces[roles == 0]) == pytest.approx(facade.area, rel=1e-3)
    # the soffit lies thickness below the roof surface
    soffit = faces[(roles == 2) & ~top_mask]
    assert len(soffit)
    for tri in soffit[:20]:
        for x, y, z in vertices[tri]:
            heights = [top(i, x, y) for i, cell in enumerate(partition.cells) if cell.buffer(1e-6).covers(Point(x, y))]
            assert any(abs(h - 0.2 - z) < 1e-3 or abs(h - z) < 1e-3 for h in heights)


def test_facade_in_front_of_the_roof_outline_extends_the_roof():
    partition, labels, planes = _flat_partition()
    ring = ccw_ring(OUTLINE)
    offsets = np.zeros((len(ring), 2))
    offsets[0] = (-0.25, -0.25)  # facade 25 cm in front of the first outline edge
    settings = facade_inset_settings({"enabled": True})
    facade, strips, reason, _used = facade_polygon(OUTLINE, offsets, settings)
    assert facade is not None and facade.area > OUTLINE.area
    top = roof_top_function(partition, labels, planes, 0.0)
    vertices, faces, roles = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.volume == pytest.approx(facade.area * 6.0, rel=1e-3)


def test_invalid_shift_falls_back_edge_by_edge():
    outline = Polygon([(0, 0), (10, 0), (10, 6), (6.2, 6), (6.2, 9.1), (5.7, 9.1), (5.7, 6), (0, 6)])  # thin arm: 2 x 0.3 m inset > 0.5 m width
    ring = ccw_ring(outline)
    offsets = np.zeros((len(ring), 2))
    offsets[:, :] = 0.3
    settings = facade_inset_settings({"enabled": True})
    facade, _strips, reason, used = facade_polygon(outline, offsets, settings, priority=np.arange(len(ring), 0, -1, dtype=float))
    assert facade is not None and facade.is_valid
    assert reason.startswith("partial") and 0 < int((np.abs(used).max(axis=1) > 0).sum()) < len(ring)


def test_roof_lines_and_faces_ignore_fascia_and_soffit():
    partition, labels, planes = _gable_partition()
    xyz, normals, classes = _facade_points()
    settings = facade_inset_settings({"enabled": True})
    offsets, _ = measure_facade_offsets(ccw_ring(OUTLINE), xyz, normals, classes, ground_fn=lambda xy: np.zeros(len(xy)),
                                        roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)), settings=settings)
    facade, strips, _reason, _used = facade_polygon(OUTLINE, offsets, settings)
    top = roof_top_function(partition, labels, planes, 0.0)
    vertices, faces, roles = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2)
    outline, inner = roof_line_sets(vertices, faces[roles == 2])
    assert len(inner) == 1  # the ridge only
    ridge = inner[0]
    assert np.allclose(ridge[:, 2], 7.0, atol=1e-6)
    edge_xy = np.vstack(outline)[:, :2]
    assert np.all([OUTLINE.exterior.distance(Point(p)) < 1e-3 for p in edge_xy])  # roof edges on the roof outline
    groups = roof_face_groups(vertices, faces, roles)
    assert len(groups) == 2 and {round(g["slope_deg"]) for g in groups} == {27}
    assert sum(len(g["faces"]) for g in groups) == int((roles == 2).sum())


def _gable_model(inset: bool):
    from samcloud.drone.contracts import BuildingModel

    partition, labels, planes = _gable_partition()
    top = roof_top_function(partition, labels, planes, 0.0)
    if inset:
        xyz, normals, classes = _facade_points()
        settings = facade_inset_settings({"enabled": True})
        offsets, _ = measure_facade_offsets(ccw_ring(OUTLINE), xyz, normals, classes, ground_fn=lambda xy: np.zeros(len(xy)),
                                            roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)), settings=settings)
        facade, strips, _reason, _used = facade_polygon(OUTLINE, offsets, settings)
        vertices, faces, roles = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2)
    else:
        from samcloud.buildings.extrude import extrude_lod22

        vertices, faces, roles = extrude_lod22(partition, labels, planes, OUTLINE, 0.0)
    return BuildingModel(4, "2.2", vertices, faces, roles, "ok", heights={"eave": 4.0, "ridge": 7.0})


@pytest.mark.parametrize("inset", [False, True])
def test_ifc_roof_faces_are_slabs_under_the_roof_container(tmp_path, inset):
    import ifcopenshell

    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.buildings import build_building_elements, to_dxf_entities
    from samcloud.outdoor_model.element_ids import ifc_guid, roof_id
    from samcloud.outdoor_model.scene import assemble_scene

    model = _gable_model(inset)
    frame = LocalFrame((2600000.0, 1200000.0, 400.0))
    config = {"buildings": {"roof_slabs": {"enabled": True}}, "openings": {}}
    elements, _qa = build_building_elements([model], {}, {}, config=config)
    building = next(e for e in elements if e.id == "building-4")
    assert [g["id"] for g in building.params.roof_slabs] == ["building-4-roof-face-1", "building-4-roof-face-2"]
    path = tmp_path / "roof.ifc"
    write_ifc(assemble_scene(elements, frame=frame), path)
    ifc = ifcopenshell.open(str(path))
    roofs = ifc.by_type("IfcRoof")
    assert len(roofs) == 1 and roofs[0].GlobalId == ifc_guid(roof_id("building-4"))
    slabs = [s for s in ifc.by_type("IfcSlab") if s.PredefinedType == "ROOF"]
    assert sorted(s.Tag for s in slabs) == ["building-4-roof-face-1", "building-4-roof-face-2"]
    aggregated = {p.id() for rel in roofs[0].IsDecomposedBy for p in rel.RelatedObjects}
    assert aggregated == {s.id() for s in slabs}
    assert all(s.GlobalId == ifc_guid(s.Tag) for s in slabs)
    # the DXF draws the same roof: one ridge, roof edges on the roof outline
    entities = to_dxf_entities(elements, frame, coplanar_deg=2.0)
    assert len(entities["S-BLDG-ROOF"]) == 1  # the ridge only (fascia / soffit draw no roof lines)
    # switched off: one IfcRoof with its own body, no roof slabs
    elements_off, _ = build_building_elements([model], {}, {}, config={"buildings": {}, "openings": {}})
    path_off = tmp_path / "roof_off.ifc"
    write_ifc(assemble_scene(elements_off, frame=frame), path_off)
    ifc_off = ifcopenshell.open(str(path_off))
    assert not [s for s in ifc_off.by_type("IfcSlab") if s.PredefinedType == "ROOF"]
    assert ifc_off.by_type("IfcRoof")[0].Representation is not None


def test_measured_reveal_depth_from_window_points_behind_the_facade():
    from types import SimpleNamespace

    from samcloud.buildings.openings import grid_settings, reveal_depth

    surface = SimpleNamespace(origin_xy=np.array([0.0, 0.0]), direction_xy=np.array([1.0, 0.0]), normal_xy=np.array([0.0, -1.0]))
    count = 400
    u = RNG.uniform(1.13, 2.37, count)
    z = RNG.uniform(1.04, 2.21, count)
    y = 0.17 + RNG.normal(0, 0.01, count)  # glass 17 cm behind the facade (outward normal -y)
    points = np.column_stack((u, y, z))
    classes = np.full(count, 104)
    candidate = {"u0": 1.1, "u1": 2.4, "z0": 1.0, "z1": 2.25}
    settings = grid_settings({"measure_reveal": True})
    assert reveal_depth(points, classes, surface, candidate, settings) == pytest.approx(0.17, abs=0.01)
    assert reveal_depth(points[:5], classes[:5], surface, candidate, settings) is None  # too few points: assumed thickness stays


# ------------------------------------------------------------------- round 5 D2: switch-off equivalence, DXF/IFC id parity

def _dsm_flat_building(seed=23, res=0.1):
    """DSM cell centres (offset raster, cm noise) of a flat 6 m roof over ``OUTLINE`` plus 1 m terrain around it."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = OUTLINE.buffer(1.0).bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, res) + 0.037, np.arange(y0, y1, res) + 0.041)
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    inside = (xy[:, 0] > OUTLINE.bounds[0]) & (xy[:, 0] < OUTLINE.bounds[2]) & (xy[:, 1] > OUTLINE.bounds[1]) & (xy[:, 1] < OUTLINE.bounds[3])
    z = np.where(inside, 6.0, 0.0) + rng.normal(0, 0.01, len(xy))
    return np.column_stack((xy, z))


def _reconstruct_flat(facade_inset, seed=29):
    import copy

    from samcloud.buildings.reconstruct import reconstruct_building
    from samcloud.drone.contracts import PointSet, load_drone_config

    global RNG
    saved, RNG = RNG, np.random.default_rng(seed)  # the same cloud for every switch setting
    try:
        xyz, normals, classes = _facade_points()
        x0, y0, x1, y1 = OUTLINE.bounds  # fascia boards on the roof outline: the instance outline is the roof outline
        fascia = [_wall(x0, y0, x1, y0, (0, -1), 5.76, 5.97), _wall(x1, y0, x1, y1, (1, 0), 5.76, 5.97),
                  _wall(x1, y1, x0, y1, (0, 1), 5.76, 5.97), _wall(x0, y1, x0, y0, (-1, 0), 5.76, 5.97)]
    finally:
        RNG = saved
    fascia_xyz, fascia_normals = np.vstack([f[0] for f in fascia]), np.vstack([f[1] for f in fascia])
    roof = classes == 145
    instance = PointSet(np.vstack((xyz[roof], fascia_xyz)), np.r_[classes[roof], np.full(len(fascia_xyz), 6)].astype(np.uint16),
                        normals=np.vstack((normals[roof], fascia_normals)))
    points = PointSet(np.vstack((xyz, fascia_xyz)), np.r_[classes, np.full(len(fascia_xyz), 6)].astype(np.uint16),
                      normals=np.vstack((normals, fascia_normals)))
    config = copy.deepcopy(load_drone_config())
    if facade_inset is None:
        config["buildings"].pop("facade_inset", None)  # configuration from before the switch existed
    else:
        config["buildings"]["facade_inset"] = {**config["buildings"]["facade_inset"], "enabled": facade_inset}
    return reconstruct_building(instance, 7, dtm_sampler=lambda _x, _y: 0.0, config=config, dsm_roof_points=_dsm_flat_building(),
                                dsm_cell_area_m2=0.01, context_points=points)


def test_facade_inset_off_gives_the_previous_walls_and_mesh():
    legacy = _reconstruct_flat(None)
    off = _reconstruct_flat(False)
    on = _reconstruct_flat(True)
    assert legacy.status == off.status == on.status == "ok"
    # switched off: exactly the mesh of a configuration without the switch, walls on the roof outline
    assert "facade_inset" not in off.heights and "facade_inset" not in legacy.heights
    assert np.array_equal(off.vertices, legacy.vertices) and np.array_equal(off.faces, legacy.faces)
    assert np.array_equal(off.face_roles, legacy.face_roles)
    outline = Polygon(off.vertices[np.unique(off.faces[off.face_roles == 0].ravel()), :2]).convex_hull
    for tri in off.faces[off.face_roles == 1]:
        assert outline.exterior.distance(Point(off.vertices[tri].mean(axis=0)[:2])) < 0.05
    # switched on: the walls move behind the overhang (west / south / east facades), the mesh differs
    assert on.heights["facade_inset"]["applied"]
    assert not np.array_equal(on.vertices, off.vertices) or not np.array_equal(on.faces, off.faces)
    floor_off = sum(Polygon(off.vertices[t, :2]).area for t in off.faces[off.face_roles == 0])
    floor_on = sum(Polygon(on.vertices[t, :2]).area for t in on.faces[on.face_roles == 0])
    assert floor_on < floor_off - 0.25 * 8.0  # >= 25 cm of facade depth over the 8 m west facade alone


def test_roof_slabs_on_keep_dxf_ifc_ids_equal_and_the_ifc_valid(tmp_path):
    import copy
    import pickle

    import ifcopenshell
    from assistant_outdoor_synthetic import copy_project

    from samcloud.bim.core.ifc import write_ifc as write_ifc_result
    from samcloud.bim.core.qa import validate_ifc
    from samcloud.drone.contracts import load_drone_config
    from samcloud.drone.run_environment import _step_scene
    from samcloud.outdoor_model.element_ids import ifc_guid, roof_id

    from samcloud.drone.contracts import BuildingModel
    from samcloud.outdoor_model.buildings import build_building_elements

    project = copy_project(tmp_path)
    config = copy.deepcopy(load_drone_config())
    config["buildings"]["roof_slabs"] = {"enabled": True}
    out = project / "products" / "environment"
    # the buildings step with the switch on: the synthetic gable house rebuilt through build_building_elements
    cached = pickle.loads((out / "cache" / "buildings.pkl").read_bytes())
    house = next(e for e in cached["elements"] if type(e).__name__ == "BuildingElement")
    model = BuildingModel(int(house.id.split("-")[-1]), "2.2", np.asarray(house.params.vertices, float), np.asarray(house.params.triangles, int),
                          np.asarray(house.params.face_roles, np.uint8), "ok")
    elements, qa = build_building_elements([model], {}, {}, config=config)
    (out / "cache" / "buildings.pkl").write_bytes(pickle.dumps({"elements": elements, "qa": qa}))
    _step_scene(project, out, config, out / "cache")
    data = pickle.loads((out / "cache" / "scene.pkl").read_bytes())
    scene, dxf = data["scene"], data["dxf"]
    result = write_ifc_result(scene, tmp_path / "site_slabs.ifc")
    ifc = ifcopenshell.open(str(result.path))
    guids = {product.GlobalId for product in ifc.by_type("IfcRoot")}
    checked = 0
    for layer, entities in dxf.layers.items():
        for entity in entities:
            if entity.get("_element_id"):
                assert entity["_ifc_guid"] in guids, (layer, entity["_element_id"])
                assert entity["_ifc_guid"] == ifc_guid(entity["_element_id"]) or entity.get("_ifc_class") == "IfcSite", (layer, entity["_element_id"])
                checked += 1
    assert checked >= 8
    buildings = [e for e in scene.elements.values() if getattr(getattr(e, "params", None), "roof_slabs", None)]
    assert buildings, "the synthetic project has a building with roof faces"
    roofs = {roof.Tag: roof for roof in ifc.by_type("IfcRoof")}
    slabs = {slab.Tag: slab for slab in ifc.by_type("IfcSlab") if slab.PredefinedType == "ROOF" and slab.ObjectType != "Vordach"}
    for building in buildings:
        roof = roofs[roof_id(building.id)]
        assert roof.GlobalId == ifc_guid(roof_id(building.id))  # IfcRoof GUID unchanged by the switch
        ids = [group["id"] for group in building.params.roof_slabs]
        assert ids and all(slabs[i].GlobalId == ifc_guid(i) for i in ids)
        aggregated = {p.GlobalId for rel in roof.IsDecomposedBy for p in rel.RelatedObjects}
        assert aggregated == {ifc_guid(i) for i in ids}
        drawn = {e["_element_id"] for e in dxf.layers.get("S-BLDG-ROOF-EDGE", []) + dxf.layers.get("S-BLDG-ROOF", [])}
        assert roof_id(building.id) in drawn  # DXF roof lines carry the IfcRoof id
    report = validate_ifc(result.path, scene=scene, export_result=result, reports_dir=tmp_path / "reports")
    assert report.express_findings == [] and report.ids_failures == []
    # outdoor walls / slabs are not scene elements of their own (count findings exist with the switch off too); no element differs
    assert not [m for m in report.reimport_mismatches if m.element_id]
