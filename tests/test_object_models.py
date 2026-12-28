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
    ItemFrame, Mesh, box, cone, cylinder, dome, ellipsoid, extrusion, read_solid, sample_solid,
    scene_solid, solid_mesh, solid_to_plan, taper, unique_part_faces,
)
from samcloud.bim.furniture_recon.mesh import is_watertight
from samcloud.bim.furniture_recon.pipeline import reconstruct_items
from samcloud.bim.object_models import fit_bathtub, fit_shower, fit_toilet, fit_washbasin
from test_bim_scene_builder import make_plan
from test_furniture_recon import _cloud, _item, wc_points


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
