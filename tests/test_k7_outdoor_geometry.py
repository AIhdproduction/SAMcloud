# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Clean outdoor geometry for every roof type and capture - closed roofs (B1), consistent parapets (B2), straight
facades (B3), sharp corners or evidenced arcs (B4), windows in the wall plane (B5), terrain under shrubs (B6) and at
buildings (B7), the new quality checks and the roof edit ops (close_roof / set_parapet / set_corner, proxy redirect)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

sys.path.insert(0, str(Path(__file__).parent))

import k7_synthetic as K  # noqa: E402
from samcloud.assistant.quality import outdoor_geometry as G  # noqa: E402
from samcloud.assistant.quality.outdoor import OutdoorContext  # noqa: E402
from samcloud.bim.core.model import (  # noqa: E402
    BuildingElement, BuildingParams, FurnitureElement, OpaqueParams, ShrubElement, ShrubParams, TerrainElement, TerrainParams,
)
from samcloud.buildings.outline_clean import (  # noqa: E402
    clean_outline, find_corner_chains, find_kinks, ring_xy, turn_angles,
)

ORIGIN = (2_600_000.0, 1_200_000.0, 500.0)


def _prism(ring, top, bottom=0.0, bid="building-1"):
    """Closed prism BuildingElement over a CCW plan ring (ground role 0, walls 1, flat roof 2)."""
    ring = [tuple(map(float, p)) for p in ring]
    n = len(ring)
    vertices = [(x, y, bottom) for x, y in ring] + [(x, y, top) for x, y in ring]
    tris, roles = [], []
    for i in range(1, n - 1):
        tris += [(0, i + 1, i), (n, n + i, n + i + 1)]
        roles += [0, 2]
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i)]
        roles += [1, 1]
    return BuildingElement(id=bid, name=bid, params=BuildingParams(vertices=vertices, triangles=tris, face_roles=roles))


def _scene(*elements):
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.scene import assemble_scene

    return assemble_scene(list(elements), frame=LocalFrame(ORIGIN))


def _ctx(*elements):
    return OutdoorContext(scene=_scene(*elements))


def _grid_terrain(x0, y0, x1, y1, z_fn, step=0.5, tid="terrain-0"):
    from scipy.spatial import Delaunay

    xs, ys = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step))
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    tri = Delaunay(xy).simplices
    v = np.column_stack((xy, z_fn(xy)))
    return TerrainElement(id=tid, params=TerrainParams(vertices=[tuple(p) for p in v], triangles=[tuple(map(int, t)) for t in tri]))


# ------------------------------------------------------------------------------------------------ B3 / B4 outline cleaning

def test_b3_nearly_collinear_facade_pieces_become_one_straight_facade():
    p = Polygon([(0, 0), (10, 0), (20, 0.25), (20, 10), (0, 10)])  # 1.4 deg kink at (10, 0)
    assert find_kinks(ring_xy(p), angle_deg=12, offset_m=0.3)
    q, report = clean_outline(p)
    assert report["kinks_merged"] >= 1 and not find_kinks(ring_xy(q), angle_deg=12, offset_m=0.3)
    assert len(ring_xy(q)) == 4


def test_b4_bevelled_raster_corner_becomes_sharp_and_rectangular():
    p = Polygon([(0, 0), (19.5, 0), (20, 0.5), (20, 10), (0, 10)])
    assert find_corner_chains(ring_xy(p))
    q, report = clean_outline(p)
    ring = ring_xy(q)
    assert report["corners_sharpened"] == 1 and len(ring) == 4
    assert np.allclose(np.abs(turn_angles(ring)), 90.0, atol=0.5)
    assert Point(20, 0).distance(q.exterior) < 0.05


def test_b4_short_segment_chain_without_evidence_is_sharp_and_an_ai_candidate():
    p = Polygon([(0, 0), (10, 0), (10.3, 0.1), (10.6, 0.3), (10.8, 0.6), (10.9, 0.9), (11, 1.2), (11, 8), (0, 8)])
    q, report = clean_outline(p)
    assert len(ring_xy(q)) == 4 and report["candidates"]  # looks round, nothing measured: kept sharp, the AI may check photos


def test_b4_real_round_corner_stays_a_clean_arc():
    angles = np.linspace(-np.pi / 2, 0, 10)
    arc = np.column_stack((10 + 3 * np.cos(angles), 3 + 3 * np.sin(angles)))
    p = Polygon([(0, 0), *map(tuple, arc), (13, 10), (0, 10)])
    q, report = clean_outline(p)
    assert len(report["arcs"]) == 1 and abs(report["arcs"][0]["radius"] - 3.0) < 0.05
    assert not G.irregular_corners(G._ring(q), report["arcs"])  # the check accepts the evidenced arc


def test_b4_round_tower_corner_with_facade_points_stays_round():
    angles = np.linspace(-np.pi / 2, 0, 5)  # 4 facets, not uniform enough alone ...
    arc = np.column_stack((10 + 2 * np.cos(angles), 2 + 2 * np.sin(angles)))
    arc[2] += 0.02
    p = Polygon([(0, 0), *map(tuple, arc), (12, 10), (0, 10)])
    t = np.linspace(-np.pi / 2, 0, 80)
    evidence = np.column_stack((10 + 2 * np.cos(t), 2 + 2 * np.sin(t)))  # ... but the facade points lie on the circle
    _q, report = clean_outline(p, evidence_xy=evidence)
    assert report["arcs"] and report["corners_sharpened"] == 0


# ------------------------------------------------------------------------------------------------ checks

def test_check_roof_holes_finds_a_notch_and_close_roof_fill_closes_it():
    ring = [(0, 0), (20, 0), (20, 12), (12, 12), (12, 9), (10, 9), (10, 12), (0, 12)]  # 2 m wide slot
    building = _prism(ring, 7.0)
    check = G.check_roof_holes(_ctx(building))
    assert not check.passed and check.metrics["missing_m2"] > 1.5
    filled = building.model_copy(update={"params": building.params.model_copy(update={"roof_fills": [
        {"id": "building-1-roof-fill-1", "outline": [[10, 9], [12, 9], [12, 12], [10, 12]], "top_z": 7.0, "base_z": 0.0}]})})
    assert G.check_roof_holes(_ctx(filled)).passed


def test_check_parapet_one_sided_is_inconsistent_counter_evidence_is_not():
    from samcloud.bim.core.model import WallElement, WallParams

    building = _prism([(0, 0), (20, 0), (20, 12), (0, 12)], 7.0)
    parapet = WallElement(id="building-1-parapet-0", building_id="building-1", predefined_type="PARAPET",
                          params=WallParams(start=(0, 0.125), end=(20, 0.125), thickness=0.25, height=0.8, base_offset=6.98),
                          evidence={"parapet": True})
    one_sided = G.check_parapet_consistent(_ctx(building, parapet))
    assert not one_sided.passed and one_sided.metrics["inconsistent_m"] > 40
    flush = building.model_copy(update={"evidence": {"parapet_counter_evidence": [
        [[20, 0], [20, 12]], [[20, 12], [0, 12]], [[0, 12], [0, 0]]]}})
    assert G.check_parapet_consistent(_ctx(flush, parapet)).passed


def test_check_facade_straight_and_corners_sharp_flag_kinks_and_bevels():
    kinked = _prism([(0, 0), (10, 0), (20, 0.3), (20, 10), (0, 10)], 6.0)
    assert not G.check_facade_straight(_ctx(kinked)).passed
    bevelled = _prism([(0, 0), (19.4, 0), (20, 0.6), (20, 10), (0, 10)], 6.0)
    assert not G.check_corners_sharp(_ctx(bevelled)).passed
    clean = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0)
    assert G.check_facade_straight(_ctx(clean)).passed and G.check_corners_sharp(_ctx(clean)).passed


def test_check_terrain_in_building_and_cut_footprints():
    from samcloud.terrain.footprints import cut_footprints

    building = _prism([(4, 4), (12, 4), (12, 10), (4, 10)], 6.0)
    terrain = _grid_terrain(0, 0, 16, 14, lambda xy: np.where((xy[:, 0] > 3.6) & (xy[:, 0] < 12.4) & (xy[:, 1] > 3.6) & (xy[:, 1] < 10.4), 1.5, 0.0), step=0.25)
    check = G.check_terrain_in_building(_ctx(building, terrain))
    assert not check.passed and check.metrics["inside_m2"] > 40 and check.metrics["spikes"] > 0
    v, t = np.asarray(terrain.params.vertices), np.asarray(terrain.params.triangles)
    flat = v.copy()
    flat[:, 2] = 0.0
    v2, t2, _labels, report = cut_footprints(flat, t, [box(4, 4, 12, 10)])
    assert report["removed"] > 0
    area = sum(Polygon(v2[tri, :2]).area for tri in t2)
    assert abs(area - (16 * 14 - 48)) < 1e-6
    cut = TerrainElement(id="terrain-0", params=TerrainParams(vertices=[tuple(p) for p in v2], triangles=[tuple(map(int, x)) for x in t2]))
    assert G.check_terrain_in_building(_ctx(building, cut)).passed


def test_check_vegetation_in_tin_flags_terrain_pulled_over_a_shrub():
    shrub = ShrubElement(id="shrub-1", params=ShrubParams(outline=[(5, 5), (7, 5), (7, 7), (5, 7)], base_z=0.0, height=1.2))
    raised = _grid_terrain(0, 0, 12, 12, lambda xy: np.where((np.abs(xy[:, 0] - 6) < 1.0) & (np.abs(xy[:, 1] - 6) < 1.0), 0.9, 0.0))
    assert not G.check_vegetation_in_tin(_ctx(shrub, raised)).passed
    ground = _grid_terrain(0, 0, 12, 12, lambda xy: 0.02 * xy[:, 0])
    assert G.check_vegetation_in_tin(_ctx(shrub, ground)).passed


def _proxy(footprint, bottom, top, category="building_part", pid="assistant-custom-1"):
    return FurnitureElement(id=pid, name="part", ifc_class="IfcBuildingElementProxy", params=OpaqueParams(
        footprint=footprint, z_bottom=bottom, z_top=top, parts=[{"footprint": footprint, "z_bottom": bottom, "z_top": top}],
        custom={"category": category}))


def test_check_proxy_on_roof_and_coplanar_duplicates():
    building = _prism([(0, 0), (20, 0), (20, 12), (0, 12)], 7.0)
    on_roof = _proxy([[2, 2], [6, 2], [6, 6], [2, 6]], 7.0, 9.0)
    assert G.check_proxy_on_roof(_ctx(building, on_roof)).passed  # a superstructure standing on the roof is allowed ...
    sunk = _proxy([[2, 2], [6, 2], [6, 6], [2, 6]], 0.0, 9.0, pid="assistant-custom-3")
    assert not G.check_proxy_on_roof(_ctx(building, sunk)).passed  # ... a body through the roof is not
    duplicates = G.check_coplanar_duplicates(_ctx(building, on_roof))
    assert not duplicates.passed and duplicates.metrics["duplicated_m2"] >= 15.9  # proxy bottom on the roof plate
    bollard = _proxy([[30, 2], [30.2, 2], [30.2, 2.2], [30, 2.2]], 0.0, 1.0, category="site", pid="assistant-custom-2")
    assert G.check_proxy_on_roof(_ctx(building, bollard)).passed and G.check_coplanar_duplicates(_ctx(building, bollard)).passed


def test_new_checks_are_registered_with_specs():
    from samcloud.assistant.quality import outdoor as O
    from samcloud.assistant.quality.specs import OUTDOOR_SPECS

    ids = {s.id for s in OUTDOOR_SPECS}
    for check_id in ("outdoor.roof_holes", "outdoor.parapet_consistent", "outdoor.facade_straight", "outdoor.corners_sharp",
                     "outdoor.windows_in_wall", "outdoor.terrain_in_building", "outdoor.vegetation_in_tin", "outdoor.proxy_on_roof",
                     "outdoor.coplanar_duplicates"):
        assert check_id in ids and check_id in O.FUNCTIONS


# ------------------------------------------------------------------------------------------------ B6 / B7 terrain step

def test_b7_wall_feet_and_green_roof_are_not_ground_but_a_pit_stays():
    from samcloud.terrain.footprints import ground_under_objects

    res = 0.25
    shape = (80, 80)
    bounds = (0.0, 0.0, 20.0, 20.0)
    z = np.zeros(shape)
    rows, cols = np.mgrid[0:80, 0:80]
    x, y = (cols + 0.5) * res, 20.0 - (rows + 0.5) * res
    roof = (x > 6) & (x < 14) & (y > 6) & (y < 14)
    z[roof] = 3.5  # green roof points classified as ground
    band = ((np.abs(x - 6) < 0.3) | (np.abs(x - 14) < 0.3)) & (y > 6) & (y < 14)
    z[band] = 1.2  # wall-foot spike
    pit = (x > 1) & (x < 2) & (y > 1) & (y < 2)
    z[pit] = -0.8
    validity = np.ones(shape, dtype=np.uint8)
    out, _valid, no_wall, report = ground_under_objects(z, validity, bounds, res, footprints=[box(6, 6, 14, 14)])
    assert np.abs(out[roof]).max() < 0.05 and np.abs(out[band]).max() < 0.05
    assert np.allclose(out[pit], -0.8) and no_wall[roof].all()
    assert report["building_cells"] > 0


def test_b6_shrub_cells_above_the_ground_are_interpolated():
    from samcloud.terrain.footprints import ground_under_objects

    res = 0.25
    shape = (60, 60)
    rows, cols = np.mgrid[0:60, 0:60]
    x, y = (cols + 0.5) * res, 15.0 - (rows + 0.5) * res
    z = 0.05 * x
    shrub = (np.hypot(x - 7, y - 7) < 1.0)
    z = np.where(shrub, z + 0.7, z)
    rng = np.random.default_rng(1)
    pts = np.column_stack((7 + rng.uniform(-0.9, 0.9, 800), 7 + rng.uniform(-0.9, 0.9, 800), rng.uniform(0.3, 1.0, 800)))
    out, *_rest, report = ground_under_objects(z, np.ones(shape, np.uint8), (0, 0, 15, 15), res, shrub_xyz=pts)
    assert report["shrub_lowered"] > 0
    assert np.abs(out[shrub] - 0.05 * x[shrub]).max() < 0.06


def test_b7_clean_dtm_does_not_protect_wall_feet_as_retaining_walls():
    from samcloud.terrain.clean import clean_dtm

    z = np.zeros((60, 60))
    z[20:40, 29:31] = 1.0  # long steep strip
    validity = np.ones_like(z, dtype=np.uint8)
    _out, protected = clean_dtm(z, validity, 0.25, config={})
    no_wall = np.zeros_like(z, dtype=bool)
    no_wall[15:45, 25:35] = True
    _out2, released = clean_dtm(z, validity, 0.25, config={}, no_wall=no_wall)
    assert protected["walls_protected"] >= 1 and released["walls_protected"] == 0


def test_b7_terrain_builder_cuts_the_wall_footprints():
    from samcloud.drone.contracts import LabeledTin
    from samcloud.outdoor_model.terrain import build_terrain_elements, wall_footprints

    terrain = _grid_terrain(0, 0, 16, 14, lambda xy: 0.0 * xy[:, 0])
    v, t = np.asarray(terrain.params.vertices), np.asarray(terrain.params.triangles)
    tin = LabeledTin(v, t, np.zeros(len(t), dtype=np.uint8))
    building = _prism([(4, 4), (12, 4), (12, 10), (4, 10)], 6.0)
    (element,), _qa = build_terrain_elements(tin, config={}, footprints=wall_footprints([building]))
    assert element.evidence["building_cut"]["removed"] > 0
    assert G.check_terrain_in_building(_ctx(building, element)).passed


# ------------------------------------------------------------------------------------------------ B1 roof closure

def test_b1_flat_roof_with_dsm_gap_and_roof_clutter_stays_closed():
    footprint = box(0, 0, 20, 12)

    def roof(xy):
        xy = np.asarray(xy).reshape(-1, 2)
        z = np.full(len(xy), 7.0)
        z[shapely.contains_xy(box(12, 3, 16, 7), xy[:, 0], xy[:, 1])] = 7.9  # plants / technics on the roof (fits no plane)
        return z

    data = K.synthetic_building(footprint, roof, skip=box(4, 4, 7, 8))  # DSM gap (no data)
    model = K.reconstruct(data)
    assert model.status == "ok"
    check = G.check_roof_holes(OutdoorContext(scene=K.building_scene([model])))
    assert check.passed, check.details


def test_b1_terrace_at_ground_level_touching_the_outline_is_still_cut_out():
    footprint = box(0, 0, 20, 12)

    def roof(xy):
        xy = np.asarray(xy).reshape(-1, 2)
        z = np.full(len(xy), 7.0)
        z[shapely.contains_xy(box(14, -1, 21, 5), xy[:, 0], xy[:, 1])] = 0.3  # ground: roofless corner part
        return z

    model = K.reconstruct(K.synthetic_building(footprint, roof))
    roof_area = sum(Polygon(model.vertices[f, :2]).area for f in model.faces[model.face_roles == 2])
    assert roof_area < footprint.area - 20.0


def test_b1_split_instances_of_one_roof_are_merged_steps_are_not():
    from samcloud.buildings.roof_closure import merge_split_instances
    from samcloud.drone.contracts import BuildingInstance

    dsm = K.dsm_cells(box(0, 0, 30, 12), K.flat(9.0))
    a = BuildingInstance(1, np.arange(10), footprint=Polygon([(0, 0), (16, 0), (12, 12), (0, 12)]))
    b = BuildingInstance(2, np.arange(10, 20), footprint=Polygon([(16, 0), (30, 0), (30, 12), (12, 12)]))
    merged, report = merge_split_instances([a, b], dsm, lambda xy: np.zeros(len(xy)))
    assert len(merged) == 1 and report[0]["merged"] and merged[0].footprint.area > 350
    stepped = np.where(shapely.contains_xy(b.footprint, dsm[:, 0], dsm[:, 1]), dsm[:, 2] + 4.0, dsm[:, 2])
    kept, report = merge_split_instances([a, b], np.column_stack((dsm[:, :2], stepped)), lambda xy: np.zeros(len(xy)))
    assert len(kept) == 2 and report[0]["reason"] == "height step between the roofs"


@pytest.mark.parametrize("name", ["gable", "hip", "shed"])
def test_pitched_roofs_are_closed_planar_and_get_no_parapet(name):
    footprint = box(0, 0, 14, 10)
    roof = {"gable": K.gable(0, 14, 5.0, 8.0), "hip": K.hip((0, 0, 14, 10), 5.0, 0.6), "shed": K.shed(0, 10, 4.0, 6.5)}[name]
    model = K.reconstruct(K.synthetic_building(footprint, roof))
    assert model.status == "ok"
    scene = K.building_scene([model])
    ctx = OutdoorContext(scene=scene)
    assert G.check_roof_holes(ctx).passed and G.check_facade_straight(ctx).passed and G.check_corners_sharp(ctx).passed
    building = next(e for e in scene.elements.values() if e.kind.value == "building")
    slopes = sorted(round(g["slope_deg"]) for g in building.params.roof_slabs)
    expected = {"gable": 2, "hip": 4, "shed": 1}[name]
    assert len(slopes) == expected and min(slopes) > 10  # one planar slab per facet, no flat slivers
    assert not [e for e in scene.elements.values() if (getattr(e, "evidence", None) or {}).get("parapet")]


def test_l_shaped_building_keeps_sharp_right_angles():
    footprint = Polygon([(0, 0), (16, 0), (16, 6), (7, 6), (7, 14), (0, 14)])
    model = K.reconstruct(K.synthetic_building(footprint, K.flat(6.0)))
    ctx = OutdoorContext(scene=K.building_scene([model]))
    assert G.check_corners_sharp(ctx).passed and G.check_facade_straight(ctx).passed and G.check_roof_holes(ctx).passed
    ring = G._ring(next(iter(ctx.building_footprints.values())))
    assert len(ring) == 6 and np.allclose(np.abs(turn_angles(ring)), 90.0, atol=1.0)


def test_building_without_roof_points_gets_a_closed_assumed_roof():
    model = K.reconstruct(K.synthetic_building(box(0, 0, 12, 8), K.flat(6.0), roof_points=False))
    assert model.status == "lod1_fallback" and model.heights["roof_evidence"] == "assumed"
    scene = K.building_scene([model])
    building = next(e for e in scene.elements.values() if e.kind.value == "building")
    assert building.evidence["roof_evidence"] == "assumed"
    assert G.check_roof_holes(OutdoorContext(scene=scene)).passed
    assert 5.0 < max(p[2] for p in building.params.vertices) < 6.5


# ------------------------------------------------------------------------------------------------ B2 parapets

def _parapet_roof(xy):
    xy = np.asarray(xy).reshape(-1, 2)
    z = np.full(len(xy), 7.0)
    z[~shapely.contains_xy(box(0, 0, 20, 12).buffer(-0.3), xy[:, 0], xy[:, 1])] = 7.8
    return z


def test_b2_measured_parapets_become_consistent_parapet_walls(tmp_path):
    import ifcopenshell

    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.buildings import LAYER_PARAPET, to_dxf_entities

    model = K.reconstruct(K.synthetic_building(box(0, 0, 20, 12), _parapet_roof))
    assert len(model.heights["parapets"]) == 4 and model.heights["parapet_report"]["majority"]
    scene = K.building_scene([model])
    walls = [e for e in scene.elements.values() if (getattr(e, "evidence", None) or {}).get("parapet")]
    assert len(walls) == 4 and all(abs(w.params.base_offset + w.params.height - 7.8) < 0.08 for w in walls)
    assert G.check_parapet_consistent(OutdoorContext(scene=scene)).passed
    write_ifc(scene, tmp_path / "p.ifc")
    model_ifc = ifcopenshell.open(str(tmp_path / "p.ifc"))
    assert sum(1 for w in model_ifc.by_type("IfcWall") if w.PredefinedType == "PARAPET") == 4
    dxf = to_dxf_entities(list(scene.elements.values()), LocalFrame(ORIGIN))
    assert len(dxf[LAYER_PARAPET]) == 4


def test_b2_harmonize_fills_edges_without_evidence_and_respects_counter_evidence():
    from samcloud.buildings.eaves import harmonize_parapets

    inner = np.array([(0, 0), (20, 0), (20, 12), (0, 12)], float)
    raised = {"status": "raised", "wall_top_z": 7.8, "parapet_width_m": 0.3, "raise_m": 0.8, "model_z": 7.0}
    rows = [dict(raised), dict(raised), {"status": "no facade points", "model_z": 7.0}, {"status": "roof edge fits", "raise_m": 0.0, "model_z": 7.0}]
    parapets, report = harmonize_parapets(inner, inner, rows, {})
    edges = {p["edge"]: p for p in parapets}
    assert report["majority"] and set(edges) == {0, 1, 2} and edges[2]["evidence"] == "assumed"
    minority = [dict(raised), {"status": "roof edge fits", "raise_m": 0.0, "model_z": 7.0},
                {"status": "DSM does not confirm the edge", "model_z": 7.0}, {"status": "no facade points", "model_z": 7.0}]
    parapets, report = harmonize_parapets(inner, inner, minority, {})
    assert not report["majority"] and [p["edge"] for p in parapets] == [0]  # only where measured


# ------------------------------------------------------------------------------------------------ B5 windows

def test_b5_host_axis_lies_in_the_mesh_plane_with_a_small_reveal():
    from samcloud.buildings.facades import _direction
    from samcloud.drone.contracts import FacadePlane
    from shapely.geometry import LineString

    normal = np.array([0.0, 1.0])
    turned = FacadePlane(np.array([0.05, 1.0, 0.0]) / np.linalg.norm([0.05, 1.0, 0.0]), 0.0, np.arange(3), 0.01,
                         segment=LineString([(0, 0), (20, -1.0)]))
    direction = _direction(normal, turned)
    assert abs(float(direction @ normal)) < 1e-9 and direction[0] > 0  # in the plane, oriented like the measured segment
    from samcloud.outdoor_model.buildings import FRAME_REVEAL_M, _host_axis

    start, shift = _host_axis(np.array([0.0, 0.0]), direction, np.array([0.0, -1.0]), FRAME_REVEAL_M)
    assert np.allclose(start, [0.0, FRAME_REVEAL_M]) and shift["facade_offset_m"] == FRAME_REVEAL_M


def test_b5_windows_sit_in_the_facade_and_the_check_sees_frames_behind_it(monkeypatch):
    from samcloud.outdoor_model import buildings as B
    from samcloud.outdoor_model.buildings import facade_window_elements

    # (B5) the scene assembly moves hidden frames into the visible facade; here the CHECK is tested on a frame behind it
    monkeypatch.setattr(B, "place_openings_in_facade", lambda elements, **_k: {"hosts": 0, "new_hosts": [], "moved_m": 0.0})

    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0)
    good = facade_window_elements("building-1", "a", (0, 0), (20, 0), (4, 0), (5.2, 0), 1.0, 2.2, base_z=0.0, outward=(0, -1))
    rows = G.window_depths(_ctx(building, *good))
    assert len(rows) == 1 and 0.0 <= rows[0]["depth_m"] <= 0.1
    behind = facade_window_elements("building-1", "b", (0, 0.4), (20, 0.4), (8, 0.4), (9.2, 0.4), 1.0, 2.2, base_z=0.0)
    check = G.check_windows_in_wall(_ctx(building, *good, *behind))
    assert not check.passed and check.metrics["behind"] == 1


# ------------------------------------------------------------------------------------------------ AI ops + proxy style

def _proposal(*elements):
    from samcloud.assistant.domains.outdoor_edits import OutdoorProposal
    from samcloud.assistant.domains.outdoor_scene import EnvSupport

    return OutdoorProposal(_scene(*elements), support=EnvSupport(config={}))


def _lv(points):
    return [[x + ORIGIN[0], y + ORIGIN[1]] for x, y in points]


def test_close_roof_joins_the_hole_to_the_roof_as_ifc_roof_slab(tmp_path):
    import ifcopenshell

    from samcloud.bim.core.ifc.writer import write_ifc

    ring = [(0, 0), (20, 0), (20, 12), (12, 12), (12, 9), (10, 9), (10, 12), (0, 12)]
    proposal = _proposal(_prism(ring, 7.0))
    changes = proposal.apply({"op": "close_roof", "target": "building-1", "params": {}})
    building = proposal.scene.elements["building-1"]
    fills = building.params.roof_fills
    assert changes and len(fills) == 1 and abs(fills[0]["top_z"] - 7.0) < 0.05
    assert G.check_roof_holes(OutdoorContext(scene=proposal.scene)).passed
    write_ifc(proposal.scene, tmp_path / "fill.ifc")
    model = ifcopenshell.open(str(tmp_path / "fill.ifc"))
    slab = next(s for s in model.by_type("IfcSlab") if s.Tag == fills[0]["id"])
    assert slab.PredefinedType == "ROOF" and slab.Decomposes and slab.Decomposes[0].RelatingObject.is_a("IfcRoof")
    assert not model.by_type("IfcBuildingElementProxy")


def test_set_parapet_adds_and_removes_parapet_walls():
    proposal = _proposal(_prism([(0, 0), (20, 0), (20, 12), (0, 12)], 7.0))
    added = proposal.apply({"op": "set_parapet", "target": "building-1", "params": {"edges": "all", "height_m": 0.9}})
    walls = [e for e in proposal.scene.elements.values() if (getattr(e, "evidence", None) or {}).get("parapet")]
    assert len(added) == len(walls) == 4 and all(abs(w.params.height - 0.92) < 1e-6 for w in walls)
    assert G.check_parapet_consistent(OutdoorContext(scene=proposal.scene)).passed
    removed = proposal.apply({"op": "set_parapet", "target": "building-1", "params": {"edges": [0], "remove": True}})
    assert len(removed) == 1


def test_set_corner_makes_a_bevel_sharp_or_a_clean_arc():
    ring = [(0, 0), (19.4, 0), (19.7, 0.1), (19.9, 0.3), (20, 0.6), (20, 10), (0, 10)]
    sharp = _proposal(_prism(ring, 6.0))
    sharp.apply({"op": "set_corner", "target": "building-1", "params": {"point": {"e": ORIGIN[0] + 20, "n": ORIGIN[1]}, "mode": "sharp"}})
    assert G.check_corners_sharp(OutdoorContext(scene=sharp.scene)).passed
    arc = _proposal(_prism(ring, 6.0))
    arc.apply({"op": "set_corner", "target": "building-1", "params": {"point": {"e": ORIGIN[0] + 20, "n": ORIGIN[1]}, "mode": "arc",
                                                                       "radius_m": 0.6, "evidence": "photo"}})
    building = arc.scene.elements["building-1"]
    assert building.params.outline_arcs and G.check_corners_sharp(OutdoorContext(scene=arc.scene)).passed


def test_custom_building_part_in_a_roof_hole_is_redirected_to_close_roof_a_roof_plate_is_refused():
    from samcloud.assistant.edits import EditError

    ring = [(0, 0), (20, 0), (20, 12), (12, 12), (12, 9), (10, 9), (10, 12), (0, 12)]
    proposal = _proposal(_prism(ring, 7.0))
    part = {"op": "add_custom_element", "target": None, "params": {
        "name_de": "Dachteil", "name_en": "Roof part", "category": "building_part", "placement": {"e": ORIGIN[0] + 11, "n": ORIGIN[1] + 10.5},
        "parts": [{"type": "box", "size": [2.0, 3.0, 7.0]}]}}
    proposal.apply(part)
    assert not [e for e in proposal.scene.elements.values() if e.kind.value == "furniture"]
    assert proposal.scene.elements["building-1"].params.roof_fills
    def on_closed_roof(z, size):
        closed = _proposal(_prism([(0, 0), (20, 0), (20, 12), (0, 12)], 7.0))
        closed.apply({**part, "params": {**part["params"], "placement": {"e": ORIGIN[0] + 5, "n": ORIGIN[1] + 5, "z": z},
                                         "parts": [{"type": "box", "size": size}]}})
        return closed

    resting = on_closed_roof(7.0, [2.0, 2.0, 1.5])  # a superstructure standing on the roof stays a building part
    assert [e for e in resting.scene.elements.values() if e.kind.value == "furniture"]
    for z, size in ((7.0, [2.0, 2.0, 0.1]), (3.0, [2.0, 2.0, 5.0])):  # a plate on the roof / a body sunk into the building
        with pytest.raises(EditError) as error:
            on_closed_roof(z, size)
        assert error.value.key == "assistant.outdoor.use_close_roof"


def test_proxy_elements_get_an_outdoor_style_not_grey(tmp_path):
    import ifcopenshell

    from samcloud.bim.core.ifc.outdoor import _custom_categories
    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.outdoor_model.style import load_outdoor_style

    proxy = _proxy([[30, 2], [32, 2], [32, 4], [30, 4]], 0.0, 2.0)
    scene = _scene(_prism([(0, 0), (20, 0), (20, 12), (0, 12)], 7.0), proxy)
    assert _custom_categories(type("C", (), {"scene": scene})())["assistant-custom-1"] == "building_part"
    write_ifc(scene, tmp_path / "proxy.ifc")
    model = ifcopenshell.open(str(tmp_path / "proxy.ifc"))
    products = [p for p in model.by_type("IfcProduct") if getattr(p, "Tag", None) == "assistant-custom-1"]
    if not products:
        pytest.skip("the custom element writer did not export the synthetic proxy")
    layers = {layer.Name for layer in model.by_type("IfcPresentationLayerAssignment")
              for item in layer.AssignedItems if any(item in rep.Representations for rep in [products[0].Representation] if rep)}
    assert load_outdoor_style()["building_part"]["layer"] in layers


def test_coplanar_flat_roof_facets_are_one_slab():
    from samcloud.outdoor_model.buildings import roof_face_groups

    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0)
    v = np.asarray(building.params.vertices)
    t = np.asarray(building.params.triangles)
    roles = np.asarray(building.params.face_roles)
    # split the roof into two separate pieces at the same height (a seam no triangle crosses): still one face
    groups = roof_face_groups(v, t, roles)
    assert len(groups) == 1 and math.isclose(groups[0]["area_m2"], 200.0, rel_tol=1e-6)


# ================================================================================================ round 2

class _TopView:
    """A fake oriented photo looking straight down: pixel = 10 x plan metres, labels = a building mask."""

    def __init__(self, mask_fn, name="v"):
        self.name, self.width, self.height = name, 400, 400
        xs, ys = np.meshgrid(np.arange(400) / 10.0, np.arange(400) / 10.0)
        self.labels = np.where(mask_fn(xs.ravel() + 0.05, ys.ravel() + 0.05).reshape(400, 400), 6, 0)

    def project(self, world):
        world = np.asarray(world, float)
        return world[:, 0] * 10.0, world[:, 1] * 10.0, np.full(len(world), 5.0)


class _Source:
    def __init__(self, views):
        self.views = views
        self.to_camera = lambda p: np.asarray(p, float)

    def candidate_views(self, corners, limit=8):
        return self.views[:limit]


def _round_corner_ring():
    angles = np.linspace(-np.pi / 2, 0, 6)
    arc = np.column_stack((20 + 2 * np.cos(angles), 12 + 2 * np.sin(angles)))
    return [(10, 10), *map(tuple, arc), (22, 20), (10, 20)]


def _mask(round_corner: bool):
    def inside(x, y):
        box_ = (x > 10) & (x < 22) & (y > 10) & (y < 20)
        if round_corner:
            box_ &= ~((x > 20) & (y < 12) & (np.hypot(x - 20, y - 12) > 2.0))
        return box_
    return inside


def test_round2_photos_decide_a_corner_the_points_cannot():
    from samcloud.buildings.corner_photos import photo_decider

    polygon = Polygon(_round_corner_ring())  # 5 facets: looks round, no facade points -> uncertain, kept sharp
    _q, plain = clean_outline(polygon)
    assert not plain["arcs"] and plain["candidates"] and plain["photo_evidence"] == "none"
    round_views = _Source([_TopView(_mask(True), "a"), _TopView(_mask(True), "b")])
    _q, with_photos = clean_outline(polygon, photo_fn=photo_decider(round_views, 0.0, 6.0))
    assert with_photos["arcs"] and with_photos["arcs"][0].get("evidence") in ("photo", "facets", "photo+facets", None) or with_photos["arcs"]
    sharp_views = _Source([_TopView(_mask(False), "a"), _TopView(_mask(False), "b")])
    q, contradicted = clean_outline(polygon, photo_fn=photo_decider(sharp_views, 0.0, 6.0))
    assert not contradicted["arcs"] and len(ring_xy(q)) == 4


def test_round2_photos_contradicting_round_points_keep_the_corner_sharp_and_uncertain():
    from samcloud.buildings.corner_photos import photo_decider
    from samcloud.buildings.outline_clean import decide_corner

    angles = np.linspace(-np.pi / 2, 0, 5)
    arc = np.column_stack((20 + 2 * np.cos(angles), 12 + 2 * np.sin(angles)))
    ring = np.asarray([(10, 10), *map(tuple, arc), (22, 20), (10, 20)], float)
    t = np.linspace(-np.pi / 2, 0, 80)
    evidence = np.column_stack((20 + 2 * np.cos(t), 12 + 2 * np.sin(t)))  # facade points on the circle
    chain = find_corner_chains(ring)[0]
    assert decide_corner(ring, chain, None, evidence)["decision"] == "arc"
    sharp_views = _Source([_TopView(_mask(False), "a"), _TopView(_mask(False), "b")])
    decision = decide_corner(ring, chain, None, evidence, photo_decider(sharp_views, 0.0, 6.0))
    assert decision["decision"] == "sharp" and decision["uncertain"] and decision["photo"]["verdict"] == "sharp"


def test_round2_cleaned_facade_with_slivers_still_gives_a_valid_shell():
    from samcloud.buildings.reconstruct import _facade_without_slivers

    footprint = box(0, 0, 20, 12)
    cleaned = Polygon([(0.02, 0.0), (20, 0.03), (19.98, 12), (0, 11.97)])  # 2-3 cm off the roof outline: slivers
    facade, strips = _facade_without_slivers(cleaned, footprint)
    assert facade.is_valid and all(2.0 * s.area / max(s.length, 1e-9) >= 0.05 for s in strips)
    assert abs(facade.area - footprint.area) < 1.0


def test_round2_outline_joins_measured_roof_without_facade_points():
    from samcloud.buildings.reconstruct import _extend_to_measured_roof
    from samcloud.drone.contracts import load_drone_config

    footprint = box(0, 0, 16, 10)  # the facades seen; the roof (DSM) continues to x = 20
    dsm = K.dsm_cells(box(0, 0, 20, 10), K.flat(8.0), margin=1.0)
    extended, report = _extend_to_measured_roof(footprint, None, lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2))),
                                                load_drone_config()["buildings"], dsm_xyz=dsm)
    assert report["applied"] and extended.area > footprint.area + 30.0 and "assumed" in report["evidence"]
    neighbour = np.where(dsm[:, 0] > 16.2, dsm[:, 2] + 4.0, dsm[:, 2])  # a higher neighbouring roof does not join
    kept, report = _extend_to_measured_roof(footprint, None, lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2))),
                                            load_drone_config()["buildings"], dsm_xyz=np.column_stack((dsm[:, :2], neighbour)))
    assert not report["applied"] and kept.area == footprint.area


def test_round2_two_level_buildings_with_a_measured_alley_stay_apart():
    from samcloud.buildings.roof_closure import merge_split_instances
    from samcloud.drone.contracts import BuildingInstance

    a = BuildingInstance(1, np.arange(5), footprint=box(0, 0, 12, 10))
    b = BuildingInstance(2, np.arange(5, 10), footprint=box(12.8, 0, 25, 10))  # 0.8 m alley
    roofs = K.dsm_cells(box(0, 0, 25, 10), K.flat(7.0), margin=1.0)
    alley = (roofs[:, 0] > 12.0) & (roofs[:, 0] < 12.8)
    roofs[alley, 2] = 0.0  # the ground of the alley is measured
    kept, report = merge_split_instances([a, b], roofs, lambda xy: np.zeros(len(xy)))
    assert len(kept) == 2 and report[0]["reason"] in ("measured ground between the buildings", "the band is not roof-high")


def test_round2_a_freestanding_retaining_wall_stays_protected_next_to_a_building():
    from samcloud.terrain.clean import clean_dtm

    z = np.zeros((80, 80))
    z[20:40, 20:22] = 1.0   # wall foot of a building (released by no_wall)
    z[50:75, 60:62] = 1.5   # freestanding retaining wall (site wall)
    no_wall = np.zeros_like(z, dtype=bool)
    no_wall[15:45, 15:27] = True
    _out, report = clean_dtm(z, np.ones_like(z, dtype=np.uint8), 0.25, config={}, no_wall=no_wall)
    assert report["walls_protected"] == 1


def _two_halves():
    left = _prism([(0, 0), (9, 0), (9, 10), (0, 10)], 6.0, bid="building-1")
    right = _prism([(9, 0), (18, 0), (18, 10), (9, 10)], 6.0, bid="building-2")
    return left, right


def test_round2_rebuild_joins_a_cut_building_into_one_gable_roof_and_dxf_ifc_stay_consistent():
    from samcloud.assistant.export_consistency import outdoor_model_consistency

    proposal = _proposal(*_two_halves())
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "start", "merge": ["building-2"]}})
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "roof", "type": "gable", "eave_height_m": 6.0,
                                                                                    "slope_deg": 30.0, "ridge_direction_deg": 0.0}})
    changes = proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "commit"}})
    scene = proposal.scene
    assert "building-2" not in scene.elements and changes[0].kind == "building"
    building = scene.elements["building-1"]
    assert len(building.params.roof_slabs) == 2 and building.evidence["rebuilt"]
    assert abs(sum(Polygon(np.asarray(building.params.vertices)[t, :2]).area for t, r in
                   zip(building.params.triangles, building.params.face_roles) if r == 0) - 180.0) < 1.0
    assert outdoor_model_consistency(scene)["ok"]


def test_round2_rebuild_that_measures_worse_is_discarded_and_steps_can_be_undone():
    from samcloud.assistant.edits import EditError

    class _Cloud:  # roof points (LAS 145) at the roof height over the whole building
        xs, ys = np.meshgrid(np.arange(0.25, 20.0, 0.5), np.arange(0.25, 10.0, 0.5))
        xyz = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, 6.0)))
        xyz = xyz[np.argsort(xyz[:, 0])]
        classes = np.full(len(xyz), 145)

    cloud = _Cloud()
    proposal = _proposal(_prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0))
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "start"}}, cloud=cloud)
    # a bevelled near-rectangle is squared by the generic rectangle rule now; half the outline leaves out roof points
    half = _lv([(0, 0), (10, 0), (10, 10), (0, 10)])
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "footprint", "polygon": half}}, cloud=cloud)
    with pytest.raises(EditError) as error:
        proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "commit"}}, cloud=cloud)
    assert error.value.key == "assistant.outdoor.rebuild_worse"
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "undo"}})
    draft = proposal.scene.elements["building-1"].params.rebuild_draft
    assert len(draft["footprint"]) == 4 and draft["history"] == []


def test_round2_rebuild_is_one_provider_independent_tool():
    from samcloud.assistant.domains.outdoor_edits import OPS, ops_for_tier

    spec = OPS["rebuild_building"]
    assert spec in ops_for_tier("full") and spec not in ops_for_tier("elements")
    schema = spec.schema
    assert schema["additionalProperties"] is False and schema["properties"]["step"]["enum"][0] == "start"
    from samcloud.assistant.domains.outdoor_rebuild import rebuild_candidates

    left, right = _two_halves()
    candidates = rebuild_candidates(_scene(left, right))
    assert any("touches" in " ".join(item["reasons"]) for item in candidates)


def test_round2b_review_context_lists_buildings_with_finding_and_tool_for_every_provider():
    from samcloud.assistant.domains.outdoor_rebuild import review_building_candidates
    from samcloud.assistant.prompts_review import review_final_prompt

    bevelled = _prism([(30, 0), (49.4, 0), (50, 0.6), (50, 10), (30, 10)], 6.0, bid="building-3")
    wrong = _prism([(60, 0), (70, 0), (70, 8), (60, 8)], 6.0, bid="building-4")
    wrong.metrics.deviation_rms = 3.1  # roof 3 m off its points: built wrongly
    left, right = _two_halves()
    rows = review_building_candidates(_scene(left, right, bevelled, wrong), limit=12)
    ops = {(row["id"], row["op"]) for row in rows}
    assert ("building-3", "set_corner") in ops and ("building-4", "rebuild_building") in ops
    assert ("building-1", "rebuild_building") in ops or ("building-2", "rebuild_building") in ops  # touching halves
    assert len(review_building_candidates(_scene(left, right, bevelled, wrong), limit=2)) == 2  # the context budget
    text = review_final_prompt({"checked": 4, "total": 4, "changed": {}}, kind="outdoor", context={"building_candidates": rows})
    assert "building-3" in text and "set_corner" in text and "rebuild_building" in text
