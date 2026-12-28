# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Closed fixture parts, their interchange formats and the measured object frame."""

import json
import math

import ezdxf
import ifcopenshell
import ifcopenshell.geom
import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import LineString, Polygon, box as rect

from samcloud.bim.furniture_recon.geometry import (
    ItemFrame, Mesh, box, cone, cylinder, dome, ellipsoid, extrusion, projected_outline, read_solid, sample_solid,
    scene_solid, solid_mesh, solid_to_plan, taper, unique_part_faces,
)
from samcloud.bim.furniture_recon.mesh import is_watertight
from samcloud.bim.furniture_recon.pipeline import reconstruct_items
from samcloud.bim.object_models import (
    fit_bathtub, fit_cooktop, fit_kitchen_sink, fit_shower, fit_toilet, fit_washbasin,
)
from test_bim_scene_builder import make_plan
from test_furniture_recon import _cloud, _item, box_points, cylinder_points, scan, wc_points


HOLED = rect(-0.2, -0.2, 0.2, 0.2).difference(rect(-0.1, -0.1, 0.1, 0.1))
PARTS = [
    (box("box", -0.2, 0.2, -0.1, 0.1, 0, 0.3), 0.024),
    (cylinder("post", 0, 0, 0.2, 0, 0.3), math.pi*0.012),
    (cone("point", 0, 0, 0, 0.2, 0, 0.3), math.pi*0.004),
    (cone("shade", 0, 0, 0.2, 0.1, 0, 0.3), math.pi*0.007),
    (ellipsoid("globe", 0, 0, 0.2, 0.2, 0, 0.4), math.pi*0.032/3),
    (ellipsoid("oval", 0, 0, 0.2, 0.1, 0, 0.3, yaw=0.3), math.pi*0.004),
    (dome("cap", 0, 0, 0.2, 0.2, 0, 0.3), math.pi*0.008),
    (dome("underside", 0, 0, 0.2, 0.1, 0, 0.3, up=False), math.pi*0.004),
    (taper("base", rect(-0.1, -0.1, 0.1, 0.1), rect(-0.2, -0.2, 0.2, 0.2), 0, 0.3), 0.028),
    (extrusion("rim", HOLED, 0, 0.3), 0.036),
]


@pytest.mark.parametrize("part,volume", PARTS, ids=[p.role for p, _ in PARTS])
def test_closed_parts_in_plan_units(part, volume):
    assert part.volume() == pytest.approx(volume)
    frame = ItemFrame((1, 2), 0.4, 1.7, 5.0)
    restored = read_solid(scene_solid(solid_to_plan(part, frame), frame.upm))
    for body in (part, restored):
        mesh = solid_mesh(body)
        assert is_watertight(mesh)
        assert mesh.volume() == pytest.approx(volume, rel=0.035)
        samples = sample_solid(body, 0.015)
        assert np.ptp(samples[:, 2]) == pytest.approx(part.height, abs=0.001)
    if part.holes:
        assert len(restored.outline().interiors) == 1
        assert not (abs(sample_solid(part, 0.01)[:, :2]) < 0.099).all(axis=1).any()


def test_interchange_of_all_parts(tmp_path):
    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.bim.core.qa.validate import validate_ifc
    from samcloud.bim.scene_builder import build_scene
    from samcloud.bim.viewer_export import export_viewer_assets
    from samcloud.dxf.writer3d import export_ifc_3d_dxf

    plan = make_plan()
    plan.furniture = []
    for i, (part, _) in enumerate(PARTS):
        frame = ItemFrame((1.0+i%5*1.2, 1.0+i//5*2), 0.34, 1., plan.floor_z)
        raw = solid_to_plan(part, frame)
        plan.furniture.append(_item(f"part{i}", part.role, "chair", Polygon(raw["outline"]),
                                    solids=[raw], z_min=raw["z_min"], z_max=raw["z_max"],
                                    shape_source="parametric", z_source="points"))
    scene = build_scene(plan)
    path = tmp_path / "parts.ifc"
    export = write_ifc(scene, path)
    report = validate_ifc(path, scene=scene, export_result=export, reports_dir=tmp_path)
    assert report.ok, report.to_dict()
    model = ifcopenshell.open(str(path))
    assert all(model.by_type(name) for name in ("IfcCsgSolid", "IfcRevolvedAreaSolid", "IfcFacetedBrep",
                                               "IfcExtrudedAreaSolidTapered", "IfcArbitraryProfileDefWithVoids"))
    products = model.by_type("IfcFurniture")
    assert len(products) == len(PARTS)
    for product in products:
        shape = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), product)
        verts = np.asarray(shape.geometry.verts).reshape(-1, 3)
        faces = np.asarray(shape.geometry.faces).reshape(-1, 3)
        mesh = Mesh(verts, faces[unique_part_faces(shape.geometry, faces)])
        assert is_watertight(mesh), product.Name
        expected = next(volume for part, volume in PARTS if product.Name.startswith(part.role + " "))
        assert mesh.volume() == pytest.approx(expected, rel=0.04)
    target = tmp_path / "parts.dxf"
    export_ifc_3d_dxf(path, target)
    doc = ezdxf.readfile(target)
    assert not doc.audit().has_errors
    guids = {m.get_xdata("SAMCLOUD")[0][1] for m in doc.modelspace().query("MESH")}
    export_viewer_assets(path, tmp_path, threads=1)
    glb = (tmp_path / "model.glb").read_bytes()
    nodes = json.loads(glb[20:20+int.from_bytes(glb[12:16], "little")])["nodes"]
    assert {p.GlobalId for p in products} <= guids & {node["name"] for node in nodes}


def _samples(w, d, low, high):
    return sample_solid(box("scan", -w/2, w/2, -d/2, d/2, low, high), 0.02)


@pytest.mark.parametrize("fit,label,w,d,z0,z1,role", [
    (fit_washbasin, "vanity", 0.8, 0.5, 0.12, 0.9, "cabinet"),
    (fit_washbasin, "pedestal sink", 0.6, 0.5, 0.69, 0.86, "pedestal"),
    (fit_washbasin, "countertop basin", 0.7, 0.45, 0.69, 0.88, "countertop"),
    (fit_washbasin, "inset basin", 0.7, 0.45, 0.71, 0.88, "rim"),
    (fit_washbasin, "hand basin", 0.4, 0.30, 0.75, 0.9, "tap"),
    (fit_bathtub, "bathtub", 1.7, 0.78, 0, 0.52, "base"),
    (fit_shower, "shower", 0.9, 0.85, 0, 2.0, "screen"),
    (fit_toilet, "wc_wall", 0.38, 0.55, 0.18, 0.45, "seat"),
])
def test_sanitary_variants(fit, label, w, d, z0, z1, role):
    parts = fit(_samples(w, d, z0, z1), rect(-w/2, -d/2, w/2, d/2), label)
    assert parts and len(parts) <= 12 and role in {s.role for s in parts}
    assert any(s.holes for s in parts)
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    assert all(s.source == "prior" for s in parts if s.role in ("tap", "spout"))
    assert max(s.z1 for s in parts) == pytest.approx(z1, abs=0.02)


def test_back_and_symbol_follow_a_sloping_wall():
    from samcloud.bim.plan_model import _insert_footprint
    from samcloud.ortho.vector.symbols import sanitary_insert

    frame = ItemFrame((3., 4.), 0.61, 1., 0.)
    points = _samples(0.8, 0.5, 0.22, 0.9)
    points[:, :2] = frame.xy_to_local(points[:, :2])
    wall = LineString(frame.xy_to_local([[2., 0.25], [-2., 0.25]]))
    footprint = Polygon(frame.xy_to_local([[-0.4, -0.25], [-0.4, 0.25], [0.4, 0.25], [0.4, -0.25]]))
    item = _item("basin", "basin", "washbasin", footprint, mounting="wall")
    reconstruct_items([item], _cloud((points, "")), units_per_metre=1., floor_z=0., ceiling_z=2.6, wall_lines=[wall])
    assert item.facing_deg == pytest.approx((math.degrees(frame.angle)-90) % 360)
    symbol = sanitary_insert(item.to_dict())
    assert _insert_footprint(symbol).hausdorff_distance(footprint) < 0.01
    assert wall.distance(LineString(list(_insert_footprint(symbol).exterior.coords))) < 0.01


def test_model_refusal_keeps_the_mesh_fallback(monkeypatch):
    from samcloud.bim.object_models import MODELS

    monkeypatch.setitem(MODELS, "toilet", lambda *args: None)
    item = _item("wc", "WC", "toilet", rect(-0.25, -0.25, 0.25, 0.45))
    points = wc_points(np.random.default_rng(12))
    reconstruct_items([item], _cloud((points, "toilet")), units_per_metre=1., floor_z=0., ceiling_z=2.5)
    assert item.shape_source == "mesh" and item.mesh["faces"]


def test_hanging_toilet_with_lid_points_only():
    rng = np.random.default_rng(101)
    lid = scan(rng, box_points(rng, -0.18, 0.18, -0.26, 0.23, 0.40, 0.44, density=5000))
    wall_strip = scan(rng, box_points(rng, -0.18, 0.18, 0.23, 0.28, 0.38, 0.42, density=3000))
    points = np.vstack((lid, wall_strip))
    parts = fit_toilet(points, rect(-0.19, -0.27, 0.19, 0.28), "wc_wall")
    assert parts is not None
    z_min, z_max = min(s.z0 for s in parts), max(s.z1 for s in parts)
    assert 0.28 <= z_max - z_min <= 0.36
    assert z_min > 0.05
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    bowl = next(s for s in parts if s.role == "bowl")
    rim = next(s for s in parts if s.role == "rim")
    seat = next(s for s in parts if s.role == "seat")
    back = next(s for s in parts if s.role == "back_housing")
    assert bowl.source == "prior" and back.source == "prior"
    assert seat.holes and rim.holes
    assert any(s.role == "closed_lid" for s in parts)
    bx0, by0, bx1, by1 = back.outline().bounds
    rx0, _ry0, rx1, ry1 = rim.outline().bounds
    assert back.z1 == pytest.approx(rim.z1, abs=1e-6)
    assert by0 == pytest.approx(ry1, abs=1e-6)
    assert bx0 == pytest.approx(rx0, abs=0.01) and bx1 == pytest.approx(rx1, abs=0.01)
    # D-shape: rear edge at y = ry1 matches full width of the back housing
    rear_slice = rim.outline().intersection(rect(rx0 - 0.1, ry1 - 0.01, rx1 + 0.1, ry1))
    assert rear_slice.bounds[2] - rear_slice.bounds[0] == pytest.approx(bx1 - bx0, abs=0.01)


def test_standing_toilet_reaches_floor():
    rng = np.random.default_rng(102)
    lid_only = scan(rng, box_points(rng, -0.18, 0.18, -0.26, 0.27, 0.40, 0.44, density=5000))
    parts_floor = fit_toilet(lid_only, rect(-0.19, -0.27, 0.19, 0.28), "wc_floor")
    assert parts_floor is not None
    assert min(s.z0 for s in parts_floor) == pytest.approx(0.0, abs=1e-6)
    assert any(s.role == "pedestal" and s.source == "prior" for s in parts_floor)
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts_floor)

    low_points = scan(rng, box_points(rng, -0.18, 0.18, -0.26, 0.27, 0.04, 0.44, density=4000))
    parts_low = fit_toilet(low_points, rect(-0.19, -0.27, 0.19, 0.28), "wc_wall")
    assert parts_low is not None and min(s.z0 for s in parts_low) == pytest.approx(0.0, abs=1e-6)


def test_washbasin_vanity_has_no_gap_between_basin_and_cabinet():
    rng = np.random.default_rng(103)
    rim_pts = box_points(rng, -0.40, 0.40, -0.25, 0.25, 0.74, 0.86, density=4000)
    cab_pts = box_points(rng, -0.385, 0.385, -0.235, 0.25, 0.14, 0.67, density=3000)
    parts = fit_washbasin(scan(rng, rim_pts, cab_pts), rect(-0.40, -0.25, 0.40, 0.25), "washbasin")
    assert parts is not None
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    basin = next(s for s in parts if s.role == "basin")
    rim = next(s for s in parts if s.role == "rim")
    cabinet = next(s for s in parts if s.role == "cabinet")
    assert cabinet.z1 == pytest.approx(basin.z0, abs=1e-6)
    assert basin.z1 == pytest.approx(rim.z0, abs=1e-6)
    cx0, cy0, cx1, cy1 = cabinet.outline().bounds
    rx0, ry0, rx1, _ry1 = rim.outline().bounds
    assert 0.0 < cx0 - rx0 <= 0.021 and 0.0 < rx1 - cx1 <= 0.021 and 0.0 < cy0 - ry0 <= 0.021
    lx0, ly0, lx1, _ly1 = Polygon(basin.ring).bounds
    assert lx0 == pytest.approx(cx0, abs=0.005) and lx1 == pytest.approx(cx1, abs=0.005) and ly0 == pytest.approx(cy0, abs=0.005)


@pytest.mark.parametrize("w,expected_bowls", [(0.78, 1), (1.02, 2)])
def test_kitchen_sink_has_recess_and_tap(w, expected_bowls):
    fp = rect(-w / 2, -0.25, w / 2, 0.25)
    parts = fit_kitchen_sink(fp, 0.90)
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    rim = next(s for s in parts if s.role == "rim")
    assert len(rim.holes) == expected_bowls
    assert rim.z1 == pytest.approx(0.90, abs=1e-6)
    depth = 0.90 - min(s.z0 for s in parts if s.role in ("bowl", "basin"))
    assert 0.15 <= depth <= 0.20
    assert any(s.role == "tap" and s.source == "prior" for s in parts)
    assert projected_outline(parts, None).area == pytest.approx(fp.area, rel=0.02)


def test_kitchen_sink_and_cooktop_in_pipeline():
    rng = np.random.default_rng(104)
    run = scan(rng, box_points(rng, 0.0, 2.8, 0.0, 0.6, 0.0, 0.91))
    fp_run = rect(0.0, 0.0, 2.8, 0.6)
    fp_sink = rect(0.3, 0.05, 1.3, 0.55)
    fp_hob = rect(1.6, 0.05, 2.2, 0.55)
    items = [
        _item("F001", "Unterschrank", "kitchen cabinet", fp_run, catalogue_kind="kitchen_base", layer="A-EINB", default_height_m=0.86),
        _item("F002", "Spüle", "kitchen sink", fp_sink, catalogue_kind="KITCHEN_SINK", layer="A-EINB", default_height_m=None, default_z_m=[0.80, 0.90]),
        _item("F003", "Kochfeld", "stove", fp_hob, catalogue_kind="COOKTOP", layer="A-EINB", default_height_m=None, default_z_m=[0.90, 0.93]),
    ]
    reconstruct_items(items, _cloud((run, "kitchen cabinet")), units_per_metre=1.0, floor_z=0.0, ceiling_z=2.5)
    _, sink, hob = items
    assert sink.shape_source == "parametric"
    assert Polygon(sink.footprint).area == pytest.approx(fp_sink.area, rel=0.02)
    sink_roles = [s["role"] for s in sink.solids]
    assert "rim" in sink_roles and "bowl" in sink_roles and "tap" in sink_roles
    assert hob.shape_source == "parametric"
    assert Polygon(hob.footprint).area == pytest.approx(fp_hob.area, rel=0.02)
    hob_roles = [s["role"] for s in hob.solids]
    assert "hob" in hob_roles and hob_roles.count("zone") == 4


def test_mesh_family_uses_fit_fixture_with_mesh_fallback_and_loads_old_plans():
    rng = np.random.default_rng(105)
    pot = cylinder_points(rng, 0.0, 0.0, 0.14, 0.0, 0.25)
    crown = scan(rng, box_points(rng, -0.22, 0.22, -0.22, 0.22, 0.35, 0.95, density=5000))
    plant_pts = np.vstack((scan(rng, pot), crown))
    lamp_pts = scan(
        rng,
        cylinder_points(rng, 2.0, 0.0, 0.14, 0.0, 0.03),
        cylinder_points(rng, 2.0, 0.0, 0.02, 0.03, 1.35, top=False),
        cylinder_points(rng, 2.0, 0.0, 0.20, 1.35, 1.65),
    )
    tlamp_pts = scan(
        rng,
        cylinder_points(rng, 4.0, 0.0, 0.07, 0.74, 0.77),
        cylinder_points(rng, 4.0, 0.0, 0.015, 0.77, 0.95, top=False),
        cylinder_points(rng, 4.0, 0.0, 0.12, 0.95, 1.12),
    )
    carton_pts = scan(rng, box_points(rng, 5.8, 6.3, -0.2, 0.2, 0.0, 0.40))
    koffer_pts = scan(rng, box_points(rng, 7.8, 8.3, -0.15, 0.15, 0.0, 0.65))
    cattree_pts = scan(
        rng,
        box_points(rng, 9.75, 10.25, -0.25, 0.25, 0.0, 0.05),
        cylinder_points(rng, 10.0, 0.0, 0.05, 0.05, 1.20),
        box_points(rng, 9.8, 10.2, -0.2, 0.2, 0.60, 0.65),
    )
    items = [
        _item("F001", "Pflanze", "plant", rect(-0.25, -0.25, 0.25, 0.25)),
        _item("F002", "Stehlampe", "floor lamp", rect(1.75, -0.25, 2.25, 0.25)),
        _item("F003", "Tischlampe", "table lamp", rect(3.85, -0.15, 4.15, 0.15)),
        _item("F004", "Karton", "carton", rect(5.75, -0.25, 6.35, 0.25)),
        _item("F005", "Koffer", "suitcase", rect(7.75, -0.20, 8.35, 0.20)),
        _item("F006", "Kratzbaum", "cat tree", rect(9.70, -0.30, 10.30, 0.30)),
    ]
    cloud = _cloud(
        (plant_pts, ""), (lamp_pts, ""), (tlamp_pts, ""), (carton_pts, ""), (koffer_pts, ""), (cattree_pts, ""),
    )
    reconstruct_items(items, cloud, units_per_metre=1.0, floor_z=0.0, ceiling_z=2.6)
    for item in items[:5]:
        assert item.shape_source == "parametric" and item.solids and item.mesh is None
        assert item.fit["model"] == "fixture"
    assert items[2].z_min == pytest.approx(0.74, abs=0.03)
    assert items[5].shape_source == "mesh" and items[5].mesh and items[5].mesh["faces"]

    # Old plan JSON without solids still loads and builds cleanly
    from samcloud.bim.plan_model import BuildingPlan
    from samcloud.bim.scene_builder import build_scene

    raw = make_plan().to_dict()
    for f in raw["furniture"]:
        f.pop("solids", None)
    raw["ceiling_objects"] = [{
        "id": "C001", "semantic_label": "ceiling lamp", "label": "Deckenleuchte",
        "layer": "A-CLNG-OBJ", "mounting": "ceiling",
        "footprint": [[2.0, 2.0], [2.4, 2.0], [2.4, 2.4], [2.0, 2.4]],
        "z_min": 2.9, "z_max": 3.1, "shape_source": "mesh",
        "mesh": {"vertices": [[2.0, 2.0, 2.9], [2.4, 2.0, 2.9], [2.4, 2.4, 2.9], [2.0, 2.4, 2.9],
                              [2.0, 2.0, 3.1], [2.4, 2.0, 3.1], [2.4, 2.4, 3.1], [2.0, 2.4, 3.1]],
                 "faces": [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                           [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]},
    }]
    loaded = BuildingPlan.from_dict(raw)
    assert all(item.solids == [] for item in loaded.furniture)
    scene = build_scene(loaded)
    assert scene.derived["samcloud_ceiling_objects"] == 1


def test_ceiling_objects_and_screens_produce_solids_and_mesh_fallback(tmp_path, monkeypatch):
    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.bim.core.model import FurnitureElement
    from samcloud.bim.core.qa.validate import validate_ifc
    from samcloud.bim.plan_model import BuildingPlan, PlanFurniture, PlanRoom, PlanWall
    from samcloud.bim.room_objects import RoomObjectSettings, add_room_objects
    from samcloud.bim.room_objects import ceiling as ceiling_mod, screens as screens_mod
    from samcloud.bim.scene_builder import build_scene
    from test_room_objects import CEILING_Z, Cloud, EQUIPMENT, FURNITURE, HVAC, ROOM, WALLS

    def _build_cloud():
        c = Cloud(seed=21)
        c.ceiling()
        c.disc(1.213, 1.117, CEILING_Z - 0.163, 0.247, EQUIPMENT, height=0.16, grey=252.0)
        c.disc(3.117, 1.083, CEILING_Z - 0.021, 0.061, EQUIPMENT, height=0.02, grey=251.0)
        c.rect((3.013, 2.817, CEILING_Z - 0.024), (0.31, 0, 0), (0, 0.205, 0), HVAC, step=0.015)
        c.rect((1.02, 0.072, 0.91), (1.22, 0, 0), (0, 0, 0.69), FURNITURE, term="television", instance=5, grey=35.0)
        c.labels[5] = "television"
        return c

    items: list[PlanFurniture] = []
    objects, _ = add_room_objects(
        items, _build_cloud().evidence(), rooms=[ROOM], wall_lines=WALLS, wall_area=None,
        settings=RoomObjectSettings(), item_factory=PlanFurniture,
    )
    assert len(items) == 1 and items[0].shape_source == "parametric" and items[0].solids and items[0].mesh is None
    assert sorted(o["semantic_label"] for o in objects) == ["ceiling lamp", "spotlight", "ventilation grille"]
    for obj in objects:
        assert obj["shape_source"] == "parametric" and obj["solids"] and obj["mesh"] is None

    ring = [(-0.087, -0.087), (5.087, -0.087), (5.087, 4.113), (-0.087, 4.113)]
    walls = [PlanWall(id=f"W{i + 1:03d}", centreline=[list(ring[i]), list(ring[(i + 1) % 4])], thickness_m=0.20, kind="exterior")
             for i in range(4)]
    room = PlanRoom(id="R001", name="Zimmer", polygon={"exterior": [list(p) for p in ROOM.exterior.coords[:-1]], "holes": []},
                    area_m2=ROOM.area, label_point=[2.5, 2.0])
    plan = BuildingPlan(
        project_name="room_solids", level_id="level_1", level_name="1", units_per_metre=1.0,
        frame={"origin": [0.0, 0.0, 0.0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()},
        floor_z=0.0, ceiling_z=CEILING_Z, walls=walls, rooms=[room], furniture=items, ceiling_objects=objects,
    )
    scene = build_scene(plan)
    furn_elements = [e for e in scene.elements.values() if isinstance(e, FurnitureElement)]
    assert len(furn_elements) == 4
    for elem in furn_elements:
        assert elem.params.shape_source == "parametric" and elem.params.solids
        assert elem.params.z_bottom == pytest.approx(min(s["z_bottom"] for s in elem.params.solids), abs=1e-6)
        assert elem.params.z_top == pytest.approx(max(s["z_top"] for s in elem.params.solids), abs=1e-6)
    ifc_path = tmp_path / "room_solids.ifc"
    export = write_ifc(scene, ifc_path)
    report = validate_ifc(ifc_path, scene=scene, export_result=export, reports_dir=tmp_path)
    assert report.ok, report.to_dict()

    # Fallback to mesh when fit_fixture returns None or fits clearly worse
    monkeypatch.setattr(ceiling_mod, "fit_fixture", lambda *a, **kw: None)
    monkeypatch.setattr(screens_mod, "fit_fixture", lambda *a, **kw: None)
    fb_items: list[PlanFurniture] = []
    fb_objects, _ = add_room_objects(
        fb_items, _build_cloud().evidence(), rooms=[ROOM], wall_lines=WALLS, wall_area=None,
        settings=RoomObjectSettings(), item_factory=PlanFurniture,
    )
    assert fb_items[0].shape_source == "mesh" and fb_items[0].mesh and fb_items[0].solids == []
    assert all(obj["shape_source"] == "mesh" and obj["mesh"] and obj["solids"] == [] for obj in fb_objects)
    fb_plan = BuildingPlan(
        project_name="room_mesh", level_id="level_1", level_name="1", units_per_metre=1.0,
        frame={"origin": [0.0, 0.0, 0.0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()},
        floor_z=0.0, ceiling_z=CEILING_Z, walls=walls, rooms=[room], furniture=fb_items, ceiling_objects=fb_objects,
    )
    fb_scene = build_scene(fb_plan)
    for elem in [e for e in fb_scene.elements.values() if isinstance(e, FurnitureElement)]:
        assert elem.params.shape_source == "mesh" and elem.params.mesh

    # Worse-fit fallback (offset box misses points -> mesh retained)
    monkeypatch.setattr(ceiling_mod, "fit_fixture", lambda *a, **kw: [box("bad", 5.0, 5.5, 5.0, 5.5, 0.1, 0.2)])
    monkeypatch.setattr(screens_mod, "fit_fixture", lambda *a, **kw: [box("bad", 5.0, 5.5, 5.0, 5.5, 0.1, 0.2)])
    bad_items: list[PlanFurniture] = []
    bad_objects, _ = add_room_objects(
        bad_items, _build_cloud().evidence(), rooms=[ROOM], wall_lines=WALLS, wall_area=None,
        settings=RoomObjectSettings(), item_factory=PlanFurniture,
    )
    assert bad_items[0].shape_source == "mesh" and bad_items[0].mesh
    assert all(obj["shape_source"] == "mesh" and obj["mesh"] for obj in bad_objects)


def _noisy_sample(rng, *solids, spacing=0.015, noise=0.007, dropout=0.30, n_outliers=8):
    pts = np.vstack([sample_solid(s, spacing) for s in solids])
    pts = pts[rng.random(len(pts)) >= dropout]
    pts = pts + rng.normal(0.0, noise, pts.shape)
    if n_outliers:
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pts = np.vstack((pts, rng.uniform(lo - 0.05, hi + 0.05, (n_outliers, 3))))
    return pts


def test_ring_light_extrusion_with_hole_canopy_and_holders():
    from samcloud.bim.object_models.fixtures import fit_fixture

    rng = np.random.default_rng(301)
    ring_poly = rect(-0.31, -0.31, 0.31, 0.31)  # dummy bounds for footprint
    from shapely.geometry import Point as ShPoint
    outer = ShPoint(0.0, 0.0).buffer(0.31, quad_segs=8)
    inner = ShPoint(0.0, 0.0).buffer(0.24, quad_segs=8)
    ring_solid = extrusion("ring", Polygon(outer.exterior, [inner.exterior]), 2.28, 2.36)
    bulb_solid = cylinder("bulb", 0.0, 0.0, 0.045, 2.29, 2.35)
    canopy_solid = cylinder("canopy", 0.0, 0.0, 0.06, 2.47, 2.50)
    pts = np.vstack((
        _noisy_sample(rng, ring_solid, spacing=0.014, noise=0.008, dropout=0.30, n_outliers=10),
        _noisy_sample(rng, bulb_solid, canopy_solid, spacing=0.025, noise=0.007, dropout=0.30, n_outliers=0),
    ))
    parts = fit_fixture(pts, ring_poly, "ceiling lamp", "Deckenleuchte", ceiling_z=2.50)
    assert parts is not None and len(parts) <= 16
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    ring = next(s for s in parts if s.role == "ring")
    assert ring.kind == "extrusion" and len(ring.holes) == 1
    ext_r = np.hypot(*np.asarray(ring.ring).T)
    hole_r = np.hypot(*np.asarray(ring.holes[0]).T)
    assert float(np.median(ext_r)) == pytest.approx(0.31, abs=0.025)
    assert float(np.median(hole_r)) == pytest.approx(0.24, abs=0.025)
    canopy = next(s for s in parts if s.role == "canopy")
    assert canopy.source == "prior" and canopy.z1 == pytest.approx(2.50, abs=0.01)
    holders = [s for s in parts if s.role == "holder"]
    assert len(holders) == 3 and all(h.source == "prior" and h.z1 == pytest.approx(2.50, abs=0.01) for h in holders)


def test_multi_shade_pendant_with_bridge_noise():
    from samcloud.bim.object_models.fixtures import fit_fixture

    rng = np.random.default_rng(302)
    spheres = [
        ellipsoid("s", -0.75, 0.0, 0.25, 0.25, 1.50, 1.85),
        ellipsoid("s", -0.08, 0.0, 0.25, 0.25, 1.58, 1.93),
        ellipsoid("s", 0.75, 0.0, 0.25, 0.25, 1.45, 1.80),
    ]
    cords = [cylinder("c", x, 0.0, 0.008, s.z1, 2.47) for x, s in zip((-0.75, -0.08, 0.75), spheres)]
    canopy = cylinder("canopy", 0.0, 0.0, 0.08, 2.47, 2.50)
    bridge = np.column_stack((rng.uniform(-0.8, 0.8, 25), rng.uniform(-0.04, 0.04, 25), rng.uniform(1.60, 2.40, 25)))
    pts = np.vstack((
        _noisy_sample(rng, *spheres, spacing=0.022, noise=0.008, dropout=0.30, n_outliers=8),
        _noisy_sample(rng, *cords, canopy, spacing=0.03, noise=0.006, dropout=0.30, n_outliers=0),
        bridge,
    ))
    parts = fit_fixture(pts, rect(-1.1, -0.3, 1.1, 0.3), "pendant light", "Pendelleuchte", ceiling_z=2.50)
    assert parts is not None and len(parts) <= 16
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    shades = sorted([s for s in parts if s.role == "shade"], key=lambda s: s.cx)
    assert len(shades) == 3
    assert [s.cx for s in shades] == pytest.approx([-0.75, -0.08, 0.75], abs=0.05)
    assert all(max(s.outline().bounds[2] - s.outline().bounds[0], s.outline().bounds[3] - s.outline().bounds[1]) == pytest.approx(0.50, abs=0.06) for s in shades)
    assert len([s for s in parts if s.role == "cord"]) == 3


@pytest.mark.parametrize("angles_deg", [(17.0, 71.0), (17.0, 71.0, 128.0)])
def test_star_light_with_skewed_angles(angles_deg):
    from samcloud.bim.object_models.fixtures import fit_fixture

    rng = np.random.default_rng(303)
    bars = [box("bar", -0.42, 0.42, -0.055, 0.055, 2.38, 2.46, yaw=math.radians(a)) for a in angles_deg]
    hub = cylinder("hub", 0.0, 0.0, 0.07, 2.46, 2.50)
    pts = _noisy_sample(rng, *bars, hub, spacing=0.014, noise=0.008, dropout=0.30, n_outliers=10)
    parts = fit_fixture(pts, rect(-0.5, -0.5, 0.5, 0.5), "ceiling lamp", "Deckenleuchte", ceiling_z=2.50)
    assert parts is not None and len(parts) <= 16
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    fitted_bars = [s for s in parts if s.role == "bar"]
    assert len(angles_deg) <= len(fitted_bars) <= 2 * len(angles_deg)
    assert sum(2 if s.sx >= 0.60 else 1 for s in fitted_bars) == 2 * len(angles_deg)
    for bar in fitted_bars:
        got = math.degrees(bar.yaw) % 180.0
        assert min(min(abs(exp - got), 180.0 - abs(exp - got)) for exp in angles_deg) < 6.0
        if bar.sx >= 0.60:
            assert bar.sx <= 1.05
        else:
            assert 0.30 <= bar.sx <= 0.55
        assert 0.07 <= bar.sy <= 0.15
    for exp in angles_deg:
        assert any(
            min(abs(exp - (math.degrees(b.yaw) % 180.0)), 180.0 - abs(exp - (math.degrees(b.yaw) % 180.0))) < 6.0
            for b in fitted_bars
        )
    hub_fit = next(s for s in parts if s.role == "hub")
    assert hub_fit.kind == "cylinder" and hub_fit.z1 == pytest.approx(2.50, abs=0.01)


def _points_from_axial_counts(
    rng: np.random.Generator,
    length: float,
    step: float,
    layers: list[tuple[float, float, list[int]]],
) -> np.ndarray:
    x0 = -0.5 * length
    n_bins = len(layers[0][2])
    total_w = n_bins * step
    offset = 0.5 * (total_w - length)
    chunks: list[np.ndarray] = []
    for z0, z1, counts in layers:
        for idx, count in enumerate(counts):
            if count <= 0:
                continue
            bx0 = max(x0, x0 - offset + idx * step)
            bx1 = min(x0 + length, bx0 + step)
            if bx1 <= bx0:
                bx0, bx1 = x0, x0 + 0.02
            xs = rng.uniform(bx0, bx1, count)
            ys = rng.uniform(-0.045, 0.045, count)
            zs = rng.uniform(z0, z1, count)
            chunks.append(np.column_stack((xs, ys, zs)))
    return np.vstack(chunks)


def test_track_system_real_axial_counts_four_and_three_spots():
    from samcloud.bim.object_models.fixtures import fit_fixture

    rng = np.random.default_rng(307)
    spots_4 = _points_from_axial_counts(
        rng,
        0.81,
        0.04,
        [
            (2.26, 2.30, [0, 0, 5, 37, 14, 4, 12, 26, 57, 13, 12, 5, 19, 18, 21, 17, 3, 8, 29, 16, 4, 0]),
            (2.30, 2.34, [1, 13, 60, 46, 16, 15, 30, 73, 62, 20, 18, 13, 32, 50, 35, 7, 11, 12, 31, 33, 9, 2]),
            (2.34, 2.38, [0, 21, 40, 35, 18, 18, 44, 55, 38, 14, 4, 13, 32, 46, 32, 6, 0, 1, 32, 16, 2, 0]),
        ],
    )
    rail_4 = sample_solid(box("track", -0.405, 0.405, -0.025, 0.025, 2.39, 2.46), 0.02)
    parts_4 = fit_fixture(
        np.vstack((spots_4, rail_4)), rect(-0.5, -0.2, 0.5, 0.2), "ceiling lamp", "Deckenleuchte", ceiling_z=2.46,
    )
    assert parts_4 is not None and len(parts_4) <= 16
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts_4)
    assert any(s.role == "track" and s.kind == "box" for s in parts_4)
    assert sum(1 for s in parts_4 if s.role == "head") == 4

    spots_3 = _points_from_axial_counts(
        rng,
        0.59,
        0.04,
        [
            (2.30, 2.34, [0, 0, 0, 0, 37, 69, 74, 54, 16, 31, 68, 72, 82, 46, 26, 43, 83, 58, 3, 0, 0, 0]),
        ],
    )
    rail_3 = sample_solid(box("track", -0.295, 0.295, -0.025, 0.025, 2.35, 2.42), 0.02)
    parts_3 = fit_fixture(
        np.vstack((spots_3, rail_3)), rect(-0.4, -0.2, 0.4, 0.2), "ceiling lamp", "Deckenleuchte", ceiling_z=2.42,
    )
    assert parts_3 is not None and len(parts_3) <= 16
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts_3)
    assert any(s.role == "track" and s.kind == "box" for s in parts_3)
    assert sum(1 for s in parts_3 if s.role == "head") == 3


def test_track_light_and_no_elongated_ellipsoid():
    from samcloud.bim.object_models.fixtures import fit_fixture

    rng = np.random.default_rng(304)
    yaw = math.radians(23.0)
    rail = box("track", -0.40, 0.40, -0.03, 0.03, 2.40, 2.46, yaw=yaw)
    heads = [cylinder("head", u * math.cos(yaw), u * math.sin(yaw), 0.05, 2.25, 2.40) for u in (-0.30, -0.10, 0.10, 0.30)]
    pts = _noisy_sample(rng, rail, *heads, spacing=0.013, noise=0.006, dropout=0.30, n_outliers=8)
    parts = fit_fixture(pts, rect(-0.5, -0.2, 0.5, 0.2), "ceiling lamp", "Deckenleuchte", ceiling_z=2.50)
    assert parts is not None and len(parts) <= 16
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    assert any(s.role == "track" and s.kind == "box" and s.sx == pytest.approx(0.80, abs=0.08) for s in parts)
    fitted_heads = [s for s in parts if s.role == "head"]
    assert len(fitted_heads) == 4 and all(s.kind in ("cylinder", "cone") for s in fitted_heads)
    assert min(s.z0 for s in fitted_heads) == pytest.approx(2.25, abs=0.03)

    # Elongated ellipsoid (> 1.6 aspect) is never allowed for lights
    oval_pts = _noisy_sample(rng, ellipsoid("oval", 0.0, 0.0, 0.45, 0.16, 2.38, 2.49, yaw=math.radians(31.0)), spacing=0.015, noise=0.006, dropout=0.30)
    oval_parts = fit_fixture(oval_pts, rect(-0.5, -0.2, 0.5, 0.2), "ceiling lamp", "Deckenleuchte", ceiling_z=2.50)
    assert oval_parts is not None
    assert not any(s.kind in ("ellipsoid", "dome") and max(s.rx, s.ry) / max(min(s.rx, s.ry), 1e-6) > 1.6 for s in oval_parts)


def test_small_imprecise_cloud_becomes_prior_spotlight():
    from samcloud.bim.object_models.fixtures import fit_fixture

    rng = np.random.default_rng(305)
    u = rng.normal(0.0, 0.04, 100)
    v = rng.normal(0.0, 0.04, 100)
    z = 2.44 + 0.5 * u + rng.normal(0.0, 0.012, 100)
    pts = np.column_stack((np.clip(u, -0.09, 0.09), np.clip(v, -0.09, 0.09), np.clip(z, 2.37, 2.49)))
    parts = fit_fixture(pts, rect(-0.1, -0.1, 0.1, 0.1), "ceiling fixture", "Deckenobjekt", ceiling_z=2.50)
    assert parts is not None and len(parts) == 2
    assert {s.role for s in parts} == {"trim", "body"}
    assert all(s.source == "prior" and s.z1 == pytest.approx(2.50, abs=1e-6) for s in parts)
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)


def test_fit_display_ignores_front_desk_and_keyboard_clutter():
    from samcloud.bim.object_models.fixtures import fit_display

    rng = np.random.default_rng(306)
    yaw = math.radians(17.0)
    facing = 107.0
    screen = box("screen", -0.30, 0.30, -0.015, 0.015, 0.87, 1.22)
    stand = cylinder("stand", 0.0, 0.0, 0.025, 0.77, 0.87)
    foot = box("base", -0.11, 0.11, -0.07, 0.09, 0.75, 0.77)
    keyboard = box("kb", -0.22, 0.22, 0.18, 0.34, 0.75, 0.78)
    desk = box("desk", -0.45, 0.45, 0.0, 0.40, 0.74, 0.755)
    pts = _noisy_sample(rng, screen, stand, foot, keyboard, desk, spacing=0.015, noise=0.006, dropout=0.30, n_outliers=6)
    c, s = math.cos(yaw), math.sin(yaw)
    pts[:, :2] = pts[:, :2] @ np.array([[c, s], [-s, c]])
    parts = fit_display(pts, facing_deg=facing)
    assert parts is not None
    assert all(is_watertight(solid_mesh(sol)) and sol.volume() > 0 for sol in parts)
    panel = next(sol for sol in parts if sol.role == "screen")
    assert panel.sx == pytest.approx(0.60, abs=0.06)
    assert 0.03 <= panel.sy <= 0.08
    assert panel.z0 == pytest.approx(0.87, abs=0.04) and panel.z1 == pytest.approx(1.22, abs=0.04)


def test_ring_light_dense_layer_with_inner_dot_and_glare():
    from samcloud.bim.object_models.fixtures import fit_fixture
    from samcloud.bim.room_objects.ceiling import _composite_acceptable

    rng = np.random.default_rng(308)
    # 2350 pts on dense ring r=0.27..0.31 at z=2.30..2.40
    ang_r = rng.uniform(0.0, 2.0 * math.pi, 2350)
    rad_r = rng.uniform(0.27, 0.31, 2350)
    ring_pts = np.column_stack((rad_r * np.cos(ang_r), rad_r * np.sin(ang_r), rng.uniform(2.30, 2.40, 2350)))
    # 300 pts (< 15%) in a small bottom dot at y = -0.15
    ang_d = rng.uniform(0.0, 2.0 * math.pi, 300)
    rad_d = 0.045 * np.sqrt(rng.random(300))
    dot_pts = np.column_stack((rad_d * np.cos(ang_d), -0.15 + rad_d * np.sin(ang_d), rng.uniform(2.25, 2.30, 300)))
    # 306 sparse glare/noise pts extending cloud bounds to 0.79 x 0.64 and z 2.25..2.50 (total 2956 pts)
    ang_g = rng.uniform(0.0, 2.0 * math.pi, 240)
    rad_g = rng.uniform(0.28, 0.32, 240)
    glare_z = np.concatenate((rng.uniform(2.25, 2.30, 120), rng.uniform(2.40, 2.50, 120)))
    glare_pts = np.column_stack((rad_g * np.cos(ang_g), rad_g * np.sin(ang_g), glare_z))
    side_pts = np.column_stack((rng.uniform(0.30, 0.47, 66), rng.uniform(-0.18, 0.18, 66), rng.uniform(2.30, 2.46, 66)))
    pts = np.vstack((ring_pts, dot_pts, glare_pts, side_pts))
    pts[0, :2] = [-0.32, -0.32]
    pts[1, :2] = [0.47, 0.32]
    assert len(pts) == 2956

    parts = fit_fixture(pts, rect(-0.35, -0.35, 0.50, 0.35), "ceiling lamp", "Deckenleuchte", ceiling_z=2.50)
    assert parts is not None and _composite_acceptable(pts, parts)
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    ring = next(s for s in parts if s.role == "ring")
    assert ring.kind == "extrusion" and len(ring.holes) == 1
    ext_r = np.hypot(*np.asarray(ring.ring).T)
    assert float(np.median(ext_r)) == pytest.approx(0.31, abs=0.025)
    assert ring.z0 == pytest.approx(2.30, abs=0.025)
    assert ring.z1 == pytest.approx(2.40, abs=0.025)


def test_three_filled_spherical_shades_radius_and_coverage():
    from samcloud.bim.object_models.fixtures import fit_fixture
    from samcloud.bim.room_objects.ceiling import _composite_acceptable

    rng = np.random.default_rng(309)
    centers = [(-0.75, 0.0, 1.75), (0.0, 0.0, 1.75), (0.75, 0.0, 1.75)]
    chunks = []
    for cx, cy, cz in centers:
        # 40% surface points (200 pts)
        u_s = rng.uniform(-1.0, 1.0, 200)
        phi_s = rng.uniform(0.0, 2.0 * math.pi, 200)
        rho_s = np.sqrt(1.0 - u_s ** 2)
        surf = np.column_stack((cx + 0.25 * rho_s * np.cos(phi_s), cy + 0.25 * rho_s * np.sin(phi_s), cz + 0.25 * u_s))
        # 60% interior points (300 pts)
        u_i = rng.uniform(-1.0, 1.0, 300)
        phi_i = rng.uniform(0.0, 2.0 * math.pi, 300)
        r_i = 0.25 * (rng.random(300) ** (1.0 / 3.0))
        rho_i = np.sqrt(1.0 - u_i ** 2)
        inside = np.column_stack((cx + r_i * rho_i * np.cos(phi_i), cy + r_i * rho_i * np.sin(phi_i), cz + r_i * u_i))
        chunks.append(np.vstack((surf, inside)) + rng.normal(0.0, 0.004, (500, 3)))
    pts = np.vstack(chunks)

    parts = fit_fixture(pts, rect(-1.05, -0.30, 1.05, 0.30), "pendant light", "Pendelleuchte", ceiling_z=2.50)
    assert parts is not None and _composite_acceptable(pts, parts)
    assert all(is_watertight(solid_mesh(s)) and s.volume() > 0 for s in parts)
    shades = sorted([s for s in parts if s.role == "shade"], key=lambda s: s.cx)
    assert len(shades) == 3
    for s in shades:
        assert s.kind == "ellipsoid"
        assert s.rx == pytest.approx(0.25, abs=0.02)
        assert s.ry == pytest.approx(0.25, abs=0.02)
        assert s.z0 == pytest.approx(1.50, abs=0.03)
        assert s.z1 == pytest.approx(2.00, abs=0.03)


def test_light_overhang_stadium_narrow_canopy_and_v_shape():
    from samcloud.bim.object_models.fixtures import _solid_xy_overhang, fit_fixture

    rng = np.random.default_rng(310)
    # 1a: elongated flat stadium ceiling lamp 1.10 x 0.25, z 2.39..2.57
    stad_poly = LineString([(-0.425, 0.0), (0.425, 0.0)]).buffer(0.125, quad_segs=8)
    stad_pts = _noisy_sample(rng, extrusion("s", stad_poly, 2.39, 2.57), spacing=0.015, noise=0.008, dropout=0.25, n_outliers=4)
    stad_parts = fit_fixture(stad_pts, rect(-0.6, -0.2, 0.6, 0.2), "ceiling lamp", "Deckenleuchte", ceiling_z=2.57)
    assert stad_parts is not None
    assert all(s.kind in ("box", "extrusion") for s in stad_parts)
    assert all(_solid_xy_overhang(stad_pts, s) <= 0.04 for s in stad_parts if s.source == "measured")
    assert min(s.z0 for s in stad_parts) == pytest.approx(2.39, abs=0.03)
    assert max(s.z1 for s in stad_parts) == pytest.approx(2.57, abs=0.02)

    # 1b: narrow pendant/ceiling housing 0.91 x 0.20 x 0.20 -> canopy never wider than housing
    narrow_pts = _noisy_sample(rng, box("b", -0.455, 0.455, -0.10, 0.10, 2.30, 2.50), spacing=0.015, noise=0.005, dropout=0.25, n_outliers=0)
    narrow_parts = fit_fixture(narrow_pts, rect(-0.5, -0.15, 0.5, 0.15), "pendant light", "Pendelleuchte", ceiling_z=2.50)
    assert narrow_parts is not None
    assert all(_solid_xy_overhang(narrow_pts, s) <= 0.04 for s in narrow_parts if s.source == "measured")
    for can in [s for s in narrow_parts if s.role == "canopy"]:
        b = can.outline().bounds
        assert min(b[2] - b[0], b[3] - b[1]) <= 0.22

    # 1c: 235 V-shaped points 0.59 x 0.39 x 0.24 -> no rotational form wins
    t1 = rng.uniform(0.0, 1.0, 118)
    t2 = rng.uniform(0.0, 1.0, 117)
    arm1 = np.column_stack((-0.295 + t1 * 0.295, 0.195 - t1 * 0.39 + rng.normal(0.0, 0.015, 118), rng.uniform(2.26, 2.50, 118)))
    arm2 = np.column_stack((t2 * 0.295, -0.195 + t2 * 0.39 + rng.normal(0.0, 0.015, 117), rng.uniform(2.26, 2.50, 117)))
    v_pts = np.vstack((arm1, arm2))
    v_parts = fit_fixture(v_pts, rect(-0.35, -0.25, 0.35, 0.25), "ceiling lamp", "Deckenleuchte", ceiling_z=2.50)
    assert v_parts is not None
    assert not any(s.kind in ("cylinder", "cone", "dome", "ellipsoid") for s in v_parts)
