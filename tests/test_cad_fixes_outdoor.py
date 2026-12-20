# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CAD fixes of the outdoor round 3: partition island merge, QA rule 9 tolerance, site-wall skip of rules 18/19,
GEOS guard of the image edge refinement."""

from __future__ import annotations

import inspect
import textwrap

import ezdxf
import ifcopenshell
import ifcopenshell.api
import numpy as np
import pytest
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from samcloud.buildings import partition as partition_module
from samcloud.buildings.partition import partition_from_raster
from samcloud.drone import qa_cad
from samcloud.drone.contracts import RoofPlane

E0, N0 = 2_600_000.0, 1_200_000.0


# ----------------------------------------------------------------------------- partition island merge
def _plane(normal, d):
    normal = np.asarray(normal, dtype=float)
    norm = np.linalg.norm(normal)
    return RoofPlane(normal / norm, d / norm, np.array([], dtype=int), 0.0)


def _step_roof(seed=4):
    """10.0 x 2.8 m footprint: flat main roof (z = 10) on x < 8.03, a steep 45 deg step face on the last 1.97 m
    (5.5 m2, below merge_area_m2 = 8). Both planes meet flush on the shared edge; the step's far edge is ~2 m up."""
    rng = np.random.default_rng(seed)
    footprint = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 2.8), (0.0, 2.8)])
    res = 0.25
    xs = np.arange(0.125 + 0.013, 10.0, res)
    ys = np.arange(0.125 + 0.007, 2.8, res)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    x, y = gx.ravel(), gy.ravel()
    z = np.where(x < 8.03, 10.0, 10.0 + (x - 8.03)) + rng.normal(0.0, 0.004, x.size)
    flat = _plane([0.0, 0.0, 1.0], -10.0)
    step = _plane([-1.0, 0.0, 1.0], -(10.0 - 8.03))   # z = 10 + (x - 8.03)
    return footprint, np.column_stack([x, y, z]), [flat, step], res


def _old_partition():
    """partition_from_raster with the jump measured on the shared edge only (the code before the fix)."""
    source = textwrap.dedent(inspect.getsource(partition_module.partition_from_raster))
    new = "                samples = [np.asarray(point, dtype=float) for point in cell.exterior.coords]\n"
    old = ("                shared = cell.boundary.intersection(cells[neighbour].boundary)\n"
           "                samples = [np.asarray(point, dtype=float) for part_ in getattr(shared, \"geoms\", [shared]) "
           "for point in getattr(part_, \"coords\", [])]\n")
    assert new in source
    namespace = dict(vars(partition_module))
    exec(source.replace(new, old, 1), namespace)  # noqa: S102 - test-only reconstruction of the old behaviour
    return namespace["partition_from_raster"]


def test_island_jump_is_measured_over_the_whole_outline():
    footprint, raster, planes, res = _step_roof()
    partition, labels = partition_from_raster(footprint, raster, planes, resolution=res)
    assert len(partition.cells) == 2, "the steep step face must stay its own cell"
    assert sorted(int(v) for v in labels) == [1, 2]
    step_cell = partition.cells[int(np.flatnonzero(labels == 2)[0])]
    assert 4.5 < step_cell.area < 8.0
    # the old shared-edge measure sees a ~0 jump and merges the step face into the flat roof
    old_partition, old_labels = _old_partition()(footprint, raster, planes, resolution=res)
    assert len(old_partition.cells) == 1 and list(old_labels) == [1]


def test_flat_island_still_merges():
    """A small low-relief island (rooflight plane 5 cm above the roof) is still merged into its neighbour."""
    rng = np.random.default_rng(7)
    footprint = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 2.8), (0.0, 2.8)])
    res = 0.25
    xs = np.arange(0.138, 10.0, res)
    ys = np.arange(0.132, 2.8, res)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    x, y = gx.ravel(), gy.ravel()
    z = np.where(x < 8.03, 10.0, 10.05) + rng.normal(0.0, 0.004, x.size)
    planes = [_plane([0.0, 0.0, 1.0], -10.0), _plane([0.0, 0.0, 1.0], -10.05)]
    partition, labels = partition_from_raster(footprint, np.column_stack([x, y, z]), planes, resolution=res, tolerance=0.02)
    assert len(partition.cells) == 1


# ----------------------------------------------------------------------------- QA helpers (IFC / DXF)
def _extrusion(f, x0, y0, z0, dx, dy, dz):
    pts = [f.createIfcCartesianPoint(p) for p in ((0.0, 0.0), (dx, 0.0), (dx, dy), (0.0, dy), (0.0, 0.0))]
    profile = f.createIfcArbitraryClosedProfileDef("AREA", None, f.createIfcPolyline(pts))
    place = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((x0, y0, z0)), None, None)
    return f.createIfcExtrudedAreaSolid(profile, place, f.createIfcDirection((0.0, 0.0, 1.0)), dz)


def _assign(f, body, element, items, rep_type):
    rep = f.createIfcShapeRepresentation(body, "Body", rep_type, items)
    ifcopenshell.api.geometry.assign_representation(f, product=element, representation=rep)


def _new_ifc():
    f = ifcopenshell.api.run("project.create_file", version="IFC4")
    ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcProject", name="qa")
    ifcopenshell.api.run("unit.assign_unit", f, length={"is_metric": True, "raw": "METERS"})
    ctx = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    body = ifcopenshell.api.run("context.add_context", f, context_type="Model", context_identifier="Body",
                                target_view="MODEL_VIEW", parent=ctx)
    ifcopenshell.api.run("georeference.add_georeferencing", f)
    ifcopenshell.api.run("georeference.edit_georeferencing", f, projected_crs={"Name": "EPSG:2056", "GeodeticDatum": "CH1903+"},
                         coordinate_operation={"Eastings": E0, "Northings": N0, "OrthogonalHeight": 400.0})
    return f, body


def _add_pavement(f, body, thick, x0=6.0, y0=6.0, dx=5.0, dy=4.0):
    pavement = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcCivilElement", name="Strasse")
    _assign(f, body, pavement, [_extrusion(f, x0, y0, -thick, dx, dy, thick)], "SweptSolid")
    return pavement


def _add_terrain(f, body, z):
    """Jittered grid terrain 0..20 m at height z (+ up to 1 cm), vertices off the pavement edges."""
    rng = np.random.default_rng(3)
    n = 9
    xs = np.linspace(0.0, 20.0, n)
    verts = [(x + rng.uniform(-0.2, 0.2) * (0 < i < n - 1), y + rng.uniform(-0.2, 0.2) * (0 < j < n - 1), z + 0.01 * rng.random())
             for i, x in enumerate(xs) for j, y in enumerate(xs)]
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            tris += [(a, b, c), (a, c, d)]
    terrain = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcGeographicElement", name="Terrain",
                                   predefined_type="TERRAIN")
    points = f.createIfcCartesianPointList3D([tuple(float(c) for c in v) for v in verts])
    faces = f.createIfcTriangulatedFaceSet(points, None, None, [tuple(int(k) + 1 for k in t) for t in tris], None)
    _assign(f, body, terrain, [faces], "Tessellation")


def _add_site_wall(f, body, boxes):
    wall = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcWall", name="Mauer")
    _assign(f, body, wall, [_extrusion(f, x0, y0, 0.0, dx, dy, 1.2) for x0, y0, dx, dy in boxes], "SweptSolid")


def _rule(results, prefix):
    return next(r for r in results if r["rule"].startswith(prefix))


# ----------------------------------------------------------------------------- QA rule 9
def test_pavement_of_exactly_min_thickness_passes_rule_9(tmp_path):
    f, body = _new_ifc()
    _add_pavement(f, body, thick=0.0999999)
    path = tmp_path / "slab.ifc"
    f.write(str(path))
    assert _rule(qa_cad.check_ifc(path), "9_")["ok"]
    f2, body2 = _new_ifc()
    _add_pavement(f2, body2, thick=0.0985)
    path2 = tmp_path / "thin.ifc"
    f2.write(str(path2))
    assert not _rule(qa_cad.check_ifc(path2), "9_")["ok"]


# ----------------------------------------------------------------------------- QA rule 18 / 19 site-wall skip
RING = [(5.83, 5.81, 5.34, 0.37), (5.83, 9.82, 5.34, 0.37), (5.81, 5.83, 0.37, 4.34), (10.82, 5.83, 0.37, 4.34)]


def test_rule_18_skips_joints_under_a_site_wall(tmp_path):
    f, body = _new_ifc()
    _add_terrain(f, body, z=0.05)          # 5-6 cm lip all around the pavement (top at z = 0)
    _add_pavement(f, body, thick=0.2)
    path = tmp_path / "lip.ifc"
    f.write(str(path))
    plain = qa_cad._rule_flush(ifcopenshell.open(str(path)), qa_cad._cfg(None))
    assert not plain["ok"] and plain["value"]["samples"] > 10
    _add_site_wall(f, body, RING)          # a wall body over the whole pavement outline hides every joint
    path_wall = tmp_path / "lip_wall.ifc"
    f.write(str(path_wall))
    walled = qa_cad._rule_flush(ifcopenshell.open(str(path_wall)), qa_cad._cfg(None))
    assert walled["ok"] and walled["value"]["samples"] == 0
    assert "site-wall" in str(walled["threshold"])
    _f = ifcopenshell.open(str(path_wall))
    assert qa_cad._site_wall_geometry(_f) is not None
    assert qa_cad._site_wall_geometry(ifcopenshell.open(str(path))) is None


def test_rule_19_skips_curb_vertices_under_a_site_wall(tmp_path):
    f, body = _new_ifc()
    _add_terrain(f, body, z=0.0)
    path = tmp_path / "terrain.ifc"
    f.write(str(path))
    doc = ezdxf.new()
    msp = doc.modelspace()
    line = [(E0 + 2.07 + 0.9 * k, N0 + 3.03, 400.0) for k in range(8)]   # curb axis 5 cm above the surface
    msp.add_polyline3d([(x, y, z + 0.05) for x, y, z in line], dxfattribs={"layer": qa_cad.CURB_LAYER})
    plain = qa_cad._rule_gutter_curb_flush(msp, ifcopenshell.open(str(path)))
    assert not plain["ok"] and plain["value"]["curbs"] == 1
    _add_site_wall(f, body, [(1.83, 2.84, 7.0, 0.37)])
    path_wall = tmp_path / "terrain_wall.ifc"
    f.write(str(path_wall))
    walled = qa_cad._rule_gutter_curb_flush(msp, ifcopenshell.open(str(path_wall)))
    assert walled["ok"] and walled["value"]["curbs"] == 0
    assert "site-wall" in str(walled["threshold"])


# ----------------------------------------------------------------------------- GEOS guard
def test_geos_error_in_image_edge_refinement_falls_back(monkeypatch):
    from samcloud.drone import run_environment

    seen = {}

    def broken(kinds, regions, pave, cfg):
        raise GEOSException("TopologyException: found non-noded intersection")

    def fake_fit(regions, curbs, config=None):
        seen["regions"] = regions

        class Fit:
            report = {"fallback": "test"}
        return Fit()

    monkeypatch.setattr(run_environment, "_refine_with_image", broken)
    monkeypatch.setattr("samcloud.terrain.edges.fit_surfaces", fake_fit)

    class Item:
        def __init__(self, kind, polygon):
            self.kind, self.polygon = kind, polygon

    road = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)])

    class Topo:
        polygons = [Item("road", road)]
        lawns = []

    fit = run_environment._apply_edge_fit(Topo(), {"curbs": ()}, {})
    assert fit.report["image_edge_refinement_skipped"].startswith("GEOSException")
    assert seen["regions"]["road"] == [road]    # the unrefined polygons went on to the line/arc fit


def test_other_errors_in_image_edge_refinement_still_raise(monkeypatch):
    from samcloud.drone import run_environment

    def broken(kinds, regions, pave, cfg):
        raise ValueError("not a GEOS problem")

    monkeypatch.setattr(run_environment, "_refine_with_image", broken)

    class Topo:
        polygons = []
        lawns = []

    with pytest.raises(ValueError):
        run_environment._apply_edge_fit(Topo(), {"curbs": ()}, {})
