# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor buildings, round 4 (F17): beams on the roof, canopies, window edges on 3D lines / mullions, DXF element ids.

Fixtures follow the real data: DSM cells on the LV95 raster (the building turned 17 deg against it), centimetre noise,
nothing exactly on cell borders.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon

from samcloud.bim.core.ifc.writer import write_ifc
from samcloud.buildings.canopies import canopy_mesh, detect_canopies
from samcloud.buildings.openings import facade_line_segments, snap_to_lines
from samcloud.buildings.roof_beams import detect_roof_beams
from samcloud.drone.contracts import BuildingModel, LocalFrame
from samcloud.outdoor_model.buildings import build_building_elements, facade_window_records, roof_part_counts, to_dxf_entities
from samcloud.outdoor_model.element_ids import ifc_guid, roof_id
from samcloud.outdoor_model.scene import assemble_dxf, assemble_scene

FRAME = LocalFrame((2600000.0, 1200000.0, 400.0))
ANGLE = 17.0
RES = 0.1


def _turn(x, y):
    a = math.radians(ANGLE)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


def _local(xy: np.ndarray) -> np.ndarray:
    """Building coordinates (u, v) of world points."""
    a = math.radians(-ANGLE)
    return np.column_stack((xy[:, 0] * math.cos(a) - xy[:, 1] * math.sin(a), xy[:, 0] * math.sin(a) + xy[:, 1] * math.cos(a)))


def _footprint(w=20.0, d=12.0) -> Polygon:
    return affinity.rotate(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), ANGLE, origin=(0, 0))


def _dsm(height_fn, w=20.0, d=12.0, seed=3) -> np.ndarray:
    """DSM cell centres (0.1 m LV95-aligned raster, offset 0.037 m) over the turned building plus 1 m around."""
    rng = np.random.default_rng(seed)
    fp = _footprint(w, d)
    x0, y0, x1, y1 = fp.buffer(1.0).bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, RES) + 0.037, np.arange(y0, y1, RES) + 0.037)
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    uv = _local(xy)
    z = height_fn(uv[:, 0], uv[:, 1]) + rng.normal(0, 0.01, len(xy))
    return np.column_stack((xy, z))


def _flat_roof_with_beams(u, v):
    z = np.where((u > 0) & (u < 20) & (v > 0) & (v < 12), 6.0, 0.0)
    roof = z > 1
    along = roof & (np.abs(v - 6.03) < 0.21) & (u > 2.1) & (u < 17.9)         # beam along the building, 0.42 m wide
    across = roof & (np.abs(u - 9.97) < 0.19) & (v > 1.6) & (v < 10.4)       # crossing beam, 0.38 m wide
    parapet = roof & ((v < 0.3) | (v > 11.7) | (u < 0.3) | (u > 19.7))       # Attika along the outline
    z = np.where(along | across, 6.8, z)
    return np.where(parapet & ~(along | across), 6.6, z)


def test_beams_on_a_flat_roof_are_found_and_lowered_parapet_stays_roof():
    dsm = _dsm(_flat_roof_with_beams)
    beams, flat, report = detect_roof_beams(dsm, _footprint(), lambda xy: np.zeros(len(xy)), {}, resolution=RES)
    assert len(beams) == 2, report
    lengths = sorted(b["length"] for b in beams)
    assert abs(lengths[0] - 8.8) < 0.5 and abs(lengths[1] - 15.8) < 0.5
    for beam in beams:
        assert abs(beam["depth"] - 0.8) < 0.1 and abs(beam["bottom_z"] - 6.0) < 0.05 and 0.25 <= beam["width"] <= 0.55
    uv = _local(flat[:, :2])
    on_beam = (np.abs(uv[:, 1] - 6.03) < 0.15) & (uv[:, 0] > 3) & (uv[:, 0] < 17)
    assert np.all(np.abs(flat[on_beam, 2] - 6.0) < 0.06)  # the roof below, not the beam top
    parapet = (uv[:, 1] > 0.05) & (uv[:, 1] < 0.25) & (uv[:, 0] > 3) & (uv[:, 0] < 17)
    assert np.all(flat[parapet, 2] > 6.5)  # the parapet stays (it is a roof edge, not a beam)


def test_a_gable_ridge_and_a_roof_step_are_no_beams():
    def gable(u, v):
        inside = (u > 0) & (u < 20) & (v > 0) & (v < 12)
        return np.where(inside, 5.0 + 0.6 * (6.0 - np.abs(v - 6.0)), 0.0)  # 31 deg

    def step(u, v):
        inside = (u > 0) & (u < 20) & (v > 0) & (v < 12)
        z = np.where(inside, np.where(v < 5.9, 4.0, 6.0), 0.0)
        return np.where(inside & (np.abs(v - 5.85) < 0.15), 4.9, z)  # narrow strip on the step edge: one-sided

    for shape in (gable, step):
        beams, flat, _report = detect_roof_beams(_dsm(shape), _footprint(), lambda xy: np.zeros(len(xy)), {}, resolution=RES)
        assert beams == []


# ------------------------------------------------------------------------------------------------------------ canopies

def _box_building(bid=3, w=10.0, d=8.0, h=6.0):
    corners = [_turn(0, 0), _turn(w, 0), _turn(w, d), _turn(0, d)]
    vertices = np.array([(x, y, 0.0) for x, y in corners] + [(x, y, h) for x, y in corners], float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 6], [4, 6, 7]])
    roles = np.array([0, 0] + [1] * 8 + [2, 2])
    return BuildingModel(bid, "2.2", vertices, faces, roles.astype(np.uint8), "ok")


def _canopy_scene(*, walls: bool = False, tree: bool = False, seed=5):
    """A 10 x 8 m box (6 m) and a 4 x 2.2 m slab at 3 m in front of its v = 0 facade (u 3..7, v -2.2..0)."""
    rng = np.random.default_rng(seed)
    model = _box_building()

    def height(u, v):
        house = (u > 0) & (u < 10) & (v > 0) & (v < 8)
        canopy = (u > 3.0) & (u < 7.0) & (v > -2.2) & (v <= 0.0)
        return np.where(house, 6.0, np.where(canopy, 3.0, 0.0))

    dsm = _dsm(height, w=10.0, d=8.0, seed=seed)
    xs = rng.uniform(3.05, 6.95, 4000)
    vs = rng.uniform(-2.15, -0.05, 4000)
    top = np.column_stack((*np.asarray([_turn(u, v) for u, v in zip(xs, vs)]).T, 3.0 + rng.normal(0, 0.01, 4000)))
    ground = np.column_stack((*np.asarray([_turn(u, v) for u, v in zip(xs[:1500], vs[:1500])]).T, rng.normal(0, 0.01, 1500)))
    points = [top, ground]
    classes = [np.full(len(top), 5 if tree else 6), np.full(len(ground), 2)]
    if walls:  # walls under the free edges: an annex outside the footprint
        t = rng.uniform(0, 1, 3000)
        edge = np.column_stack((3.0 + 4.0 * t, np.full(3000, -2.18)))
        wall = np.column_stack((*np.asarray([_turn(u, v) for u, v in edge]).T, rng.uniform(0.6, 2.4, 3000)))
        points.append(wall)
        classes.append(np.full(len(wall), 6))
    return model, dsm, np.vstack(points), np.concatenate(classes)


def test_canopy_with_open_space_below_is_modelled_with_walls_only_a_candidate():
    model, dsm, cloud, classes = _canopy_scene()
    found, candidates = detect_canopies(model.vertices, model.faces, model.face_roles, dsm, cloud, classes, lambda xy: np.zeros(len(xy)), {}, resolution=RES)
    assert len(found) == 1 and not candidates
    canopy = found[0]
    assert abs(canopy["area_m2"] - 8.8) < 1.2 and abs(canopy["top_z"] - 3.0) < 0.05 and canopy["slope_deg"] < 3
    assert canopy["evidence"]["ground_share"] >= 0.25 and canopy["evidence"]["wall_share"] <= 0.3
    walled = _canopy_scene(walls=True)
    found, candidates = detect_canopies(walled[0].vertices, walled[0].faces, walled[0].face_roles, walled[1], walled[2], walled[3],
                                        lambda xy: np.zeros(len(xy)), {}, resolution=RES)
    assert not found and len(candidates) == 1 and "walls" in candidates[0]["reason"]
    tree = _canopy_scene(tree=True)
    found, candidates = detect_canopies(tree[0].vertices, tree[0].faces, tree[0].face_roles, tree[1], tree[2], tree[3], lambda xy: np.zeros(len(xy)), {}, resolution=RES)
    assert not found and not candidates  # a tree crown at 3 m is no canopy


def test_canopy_mesh_is_a_closed_slab():
    import trimesh

    vertices, triangles = canopy_mesh([[0, 0], [4, 0], [4, 2.2], [0, 2.2]], [0.0, 0.0, 3.0], 0.2)
    mesh = trimesh.Trimesh(vertices, triangles, process=False)
    assert mesh.is_watertight and abs(mesh.volume - 4 * 2.2 * 0.2) < 1e-6


# ------------------------------------------------------------------------------------------- elements, DXF ids, IFC

def _model_with_parts():
    model, dsm, cloud, classes = _canopy_scene()
    found, _candidates = detect_canopies(model.vertices, model.faces, model.face_roles, dsm, cloud, classes, lambda xy: np.zeros(len(xy)), {}, resolution=RES)
    for index, item in enumerate(found, start=1):
        item["id"] = f"building-3-canopy-{index}"
    model.heights["canopies"] = found
    a, b = _turn(2.0, 4.03), _turn(8.0, 4.03)
    model.heights["beams"] = [{"start": list(a), "end": list(b), "width": 0.3, "depth": 0.6, "bottom_z": 6.0, "top_z": 6.6, "length": 6.0}]
    return model


def test_beams_and_canopies_reach_scene_dxf_and_ifc_with_the_same_ids(tmp_path):
    import ifcopenshell

    from samcloud.dxf.writer import ELEMENT_APP_ID, build_dxf_document

    elements, qa = build_building_elements([_model_with_parts()], {}, {})
    assert roof_part_counts(elements) == {"beam": 1, "canopy": 1, "canopy_candidate": 0, "column": 0, "chimney": 0, "roof_window": 0}
    entities = to_dxf_entities(elements, FRAME)
    beam_rect = entities["S-BLDG-BEAM"][0]
    assert beam_rect["closed"] and len(beam_rect["points"]) == 4 and beam_rect["_element_id"] == "building-3-beam-1"
    assert abs(beam_rect["elevation"] - (400.0 + 6.6)) < 1e-6  # plan rectangle at the beam top
    canopy = entities["S-BLDG-CANP"][0]
    assert canopy["_element_id"] == "building-3-canopy-1" and canopy["_ifc_class"] == "IfcSlab"
    assert entities["S-BLDG-ROOF-EDGE"][0]["_element_id"] == roof_id("building-3")
    assert entities["S-BLDG"][0]["_element_id"] == "building-3"
    scene = assemble_scene(elements, frame=FRAME)
    path = tmp_path / "parts.ifc"
    write_ifc(scene, path)
    model = ifcopenshell.open(str(path))
    beams = model.by_type("IfcBeam")
    assert len(beams) == 1 and beams[0].Tag == "building-3-beam-1" and beams[0].GlobalId == beam_rect["_ifc_guid"]
    slabs = [s for s in model.by_type("IfcSlab") if s.PredefinedType == "ROOF"]
    assert len(slabs) == 1 and slabs[0].ObjectType == "Vordach" and slabs[0].GlobalId == ifc_guid("building-3-canopy-1")
    roofs = model.by_type("IfcRoof")
    assert len(roofs) == 1 and roofs[0].GlobalId == ifc_guid(roof_id("building-3")) and roofs[0].Tag == roof_id("building-3")
    building = model.by_type("IfcBuilding")
    assert any(b.GlobalId == entities["S-BLDG"][0]["_ifc_guid"] for b in building)
    # the DXF writer stores the ids as XDATA on every drawn entity of the element
    doc = build_dxf_document(assemble_dxf({"buildings": entities}, FRAME), coordinates="local")
    tagged = {e.get_xdata(ELEMENT_APP_ID)[0].value for e in doc.modelspace() if e.has_xdata(ELEMENT_APP_ID)}
    assert {"building-3", "building-3-beam-1", "building-3-canopy-1", roof_id("building-3")} <= tagged


# ------------------------------------------------------------------------------------------------ windows and 3D lines

class _Facade:
    origin_xy = np.array([0.0, 0.0])
    direction_xy = np.array([1.0, 0.0])
    length = 10.0
    z_min, z_max = 0.0, 3.0


def test_window_edges_snap_to_3d_lines_and_a_measured_mullion_splits_the_band():
    rng = np.random.default_rng(7)
    noise = lambda: float(rng.normal(0, 0.01))  # noqa: E731
    lines = np.array([
        [[1.93 + noise(), 0.05, 0.98], [1.93 + noise(), 0.07, 2.21]],    # left jamb
        [[4.47 + noise(), 0.04, 1.01], [4.47 + noise(), 0.06, 2.19]],    # right jamb
        [[3.21 + noise(), 0.06, 1.05], [3.21 + noise(), 0.05, 2.15]],    # mullion in the middle
        [[2.0, 0.05, 2.23 + noise()], [4.4, 0.05, 2.23 + noise()]],      # head
        [[7.0, 1.20, 0.5], [7.0, 1.20, 2.5]],                            # 1.2 m off the facade: not this facade's
    ])
    vertical, horizontal = facade_line_segments(lines, _Facade(), {})
    assert len(vertical) == 3 and len(horizontal) == 1
    band = {"kind": "window", "u0": 2.0, "u1": 4.4, "z0": 1.0, "z1": 2.3, "points": 40, "score": 40.0, "views": 6, "median_views": 6.0,
            "coverage": 0.9, "inside": True, "source": "grid"}
    out = snap_to_lines([band], vertical, horizontal, {})
    assert len(out) == 2  # the band is two windows
    left, right = sorted(out, key=lambda c: c["u0"])
    assert abs(left["u0"] - 1.93) < 0.04 and abs(right["u1"] - 4.47) < 0.04
    assert abs(left["u1"] - right["u0"]) < 1e-9 and abs(left["u1"] - 3.21) < 0.04
    assert abs(left["z1"] - 2.23) < 0.04 and left["line_snap"]
    far = dict(band, u0=6.0, u1=6.5)
    assert snap_to_lines([far], vertical, horizontal, {})[0]["u0"] == 6.0  # nothing within reach: unchanged


def test_a_narrow_mullion_of_wall_points_splits_a_window_band():
    from samcloud.buildings.openings import facade_grid_candidates, grid_settings
    from samcloud.drone.contracts import BUILDING, WINDOW

    rng = np.random.default_rng(11)
    u, z = np.meshgrid(np.arange(0.02, 10.0, 0.04), np.arange(0.02, 3.0, 0.04))
    u, z = u.ravel() + rng.normal(0, 0.005, u.size), z.ravel() + rng.normal(0, 0.005, u.size)
    band = (u > 2.0) & (u < 5.0) & (z > 1.0) & (z < 2.2)
    mullion = band & (np.abs(u - 3.52) < 0.05)
    wall = np.column_stack([u[~band | mullion], rng.normal(0, 0.01, (~band | mullion).sum()), z[~band | mullion]])
    glass = band & ~mullion & (rng.uniform(size=u.size) < 0.08)
    windows = np.column_stack([u[glass], rng.normal(0.1, 0.01, glass.sum()), z[glass]])
    points = np.vstack([wall, windows])
    classes = np.concatenate([np.full(len(wall), BUILDING), np.full(len(windows), WINDOW)])
    result = facade_grid_candidates(points, classes, None, _Facade(), grid_settings({}))
    widths = sorted(round(c["u1"] - c["u0"], 1) for c in result if c["kind"] == "window")
    assert len(widths) == 2 and all(1.2 <= w <= 1.7 for w in widths)


# ------------------------------------------------------------------------------------- AI ops on the same structure

@pytest.fixture
def outdoor(tmp_path):
    from assistant_outdoor_synthetic import copy_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain

    domain = OutdoorDomain(copy_project(tmp_path), "site", mode="outdoor")
    return domain, domain.load_base()


def _building(scene):
    from samcloud.assistant.domains.outdoor_edits import kind_of

    return next(element for element in scene.elements.values() if kind_of(element) == "building")


def test_ai_added_window_reaches_ifc_dxf_and_the_facade_windows_check(outdoor, tmp_path):
    import ifcopenshell
    from assistant_outdoor_synthetic import BUILDING, lv95

    from samcloud.assistant.quality import outdoor as O
    from samcloud.assistant.quality.outdoor_fit import _modelled_windows

    domain, scene = outdoor
    building = _building(scene)
    x0, y0, _x1, _y1 = BUILDING
    proposal = domain.new_proposal(scene)
    start, end = lv95(x0 + 1.03, y0 + 0.02), lv95(x0 + 2.27, y0 - 0.03)
    proposal.apply({"op": "add_window", "target": building.id,
                    "params": {"start": {"e": start[0], "n": start[1]}, "end": {"e": end[0], "n": end[1]}, "sill_m": 1.0, "height_m": 1.2}})
    plan = proposal.plan
    records = [r for r in facade_window_records(plan.elements.values()) if r["building_id"] == building.id]
    assert len(records) == 1 and abs(records[0]["head_z"] - records[0]["sill_z"] - 1.2) < 1e-6
    window_id = records[0]["window_id"]
    frame = LocalFrame(tuple(float(v) for v in plan.settings.origin_offset))
    dxf = to_dxf_entities(list(plan.elements.values()), frame)
    rectangles = [e for e in dxf.get("S-BLDG-WIND", []) if e.get("_element_id") == window_id]
    assert len(rectangles) == 1 and rectangles[0]["_ifc_class"] == "IfcWindow"
    path = tmp_path / "window.ifc"
    write_ifc(plan, path)
    windows = [w for w in ifcopenshell.open(str(path)).by_type("IfcWindow") if w.Tag == window_id]
    assert len(windows) == 1 and windows[0].GlobalId == rectangles[0]["_ifc_guid"]
    boxes = _modelled_windows(O.OutdoorContext(scene=plan))
    assert any(abs(lo[2] - records[0]["sill_z"]) < 1e-6 and abs(hi[2] - records[0]["head_z"]) < 1e-6 for lo, hi in boxes)


def test_set_roof_part_moves_the_canopies_and_beams_of_the_roof(outdoor):
    from assistant_outdoor_synthetic import BUILDING, lv95

    from samcloud.bim.core.model import BeamElement, BeamParams

    domain, scene = outdoor
    building = _building(scene)
    x0, y0, x1, y1 = BUILDING
    top = float(np.max(np.asarray(building.params.vertices)[:, 2]))
    canopy = {"id": f"{building.id}-canopy-1", "outline": [[x0 + 1, y0 - 2], [x0 + 3, y0 - 2], [x0 + 3, y0], [x0 + 1, y0]], "top_z": top - 3.0,
              "plane": [0.0, 0.0, top - 3.0], "thickness": 0.2, "underside_z": top - 3.2, "clearance_m": 2.5, "area_m2": 4.0}
    params = type(building.params).model_validate({**building.params.model_dump(mode="json"), "canopies": [canopy]})
    scene.elements[building.id] = building.model_copy(update={"params": params})
    beam = BeamElement(id=f"{building.id}-beam-1", building_id=building.id,
                       params=BeamParams(start=(x0 + 1.0, (y0 + y1) / 2), end=(x1 - 1.0, (y0 + y1) / 2), width=0.3, depth=0.6, bottom_z=top))
    scene.elements[beam.id] = beam
    proposal = domain.new_proposal(scene)
    polygon = [list(lv95(x0 - 3, y0 - 3)), list(lv95(x1 + 1, y0 - 3)), list(lv95(x1 + 1, y1 + 1)), list(lv95(x0 - 3, y1 + 1))]
    proposal.apply({"op": "set_roof_part", "target": building.id, "params": {"polygon": polygon, "dz_m": 0.5}})
    moved = proposal.plan.elements[building.id].params.canopies[0]
    assert abs(moved["top_z"] - (top - 2.5)) < 1e-6 and abs(moved["plane"][2] - (top - 2.5)) < 1e-6
    assert abs(proposal.plan.elements[beam.id].params.bottom_z - (top + 0.5)) < 1e-6


def test_every_outdoor_dxf_entity_carries_the_id_of_its_ifc_product(tmp_path):
    import copy
    import pickle

    import ifcopenshell
    from assistant_outdoor_synthetic import copy_project

    from samcloud.drone.contracts import load_drone_config
    from samcloud.drone.run_environment import _step_scene

    project = copy_project(tmp_path)
    config = copy.deepcopy(load_drone_config())
    out = project / "products" / "environment"
    _step_scene(project, out, config, out / "cache")
    data = pickle.loads((out / "cache" / "scene.pkl").read_bytes())
    scene, dxf = data["scene"], data["dxf"]
    path = tmp_path / "site.ifc"
    write_ifc(scene, path)
    guids = {product.GlobalId for product in ifcopenshell.open(str(path)).by_type("IfcRoot")}
    layers = ("S-BLDG", "S-BLDG-ROOF", "S-BLDG-ROOF-EDGE", "S-CURB", "S-FENC", "S-WALL", "S-MANH", "S-PAVE", "S-WALK", "S-TREE",
              "S-BLDG-TEXT", "S-PAVE-TEXT", "S-WALL-TEXT", "S-FENC-TEXT", "S-CURB-TEXT")
    checked = 0
    for layer in layers:
        for entity in dxf.layers.get(layer, []):
            assert entity.get("_element_id"), (layer, entity.get("type"))
            assert entity["_ifc_guid"] in guids, (layer, entity["_element_id"])
            checked += 1
    assert checked >= 8
