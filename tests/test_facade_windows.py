# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Measured glazing must survive the shared DXF and IFC path."""

import ifcopenshell
import numpy as np
import pytest
from shapely.geometry import LineString

from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.plan_model import _openings, load_bim_export_config
from samcloud.bim.scene_builder import build_scene
from samcloud.ortho.plan import _opening_label_scales, _openings_in_metres
from samcloud.ortho.vector.facade_windows import facade_windows, is_facade_window
from samcloud.ortho.vector.indoor import Opening, opening_entities
from samcloud.ortho.vector.raster_grid import RasterGrid
from samcloud.ortho.vector.wall_lines import WallFace
from test_bim_scene_builder import make_plan


def _facade():
    grid = RasterGrid(0, 2, 0.05, 160, 80)
    floor = np.zeros((80, 160), bool)
    floor[:40] = True
    face = WallFace("line", np.empty((0, 3)), LineString([(0, 0), (8, 0)]))
    x, z = np.mgrid[1:5:0.025, 0.8:2.2:0.025]
    frame = (z < 0.9) | (np.abs(x - np.round(x)) < 0.09)
    pts = np.column_stack((x[frame], np.full(frame.sum(), 0.03), z[frame], np.full(frame.sum(), 104)))
    return pts, [face], floor, grid


def test_glazing_band_with_sparse_glass_has_a_wall_void_and_matching_dxf(tmp_path):
    pts, faces, floor, grid = _facade()
    recovered = facade_windows(pts, faces, [], floor, grid, 1.0)
    assert len(recovered) == 1
    window = recovered[0]
    assert window.width == pytest.approx(4, abs=0.06)
    assert window.mullion_u == pytest.approx([1, 2, 3], abs=0.06)
    entities = opening_entities(recovered, floor, grid=grid)
    assert entities[0]["name"] == "WINDOW"
    assert entities[0]["xscale"] == window.width
    plan = make_plan()
    plan.openings = _openings(recovered, plan.walls, 1.0, load_bim_export_config())
    path = tmp_path / "facade.ifc"
    write_ifc(build_scene(plan), path)
    model = ifcopenshell.open(str(path))
    filling, = model.by_type("IfcWindow")
    void = filling.FillsVoids[0].RelatingOpeningElement
    assert void.VoidsElements[0].RelatingBuildingElement.is_a("IfcWall")
    assert filling.OverallWidth == pytest.approx(window.width, abs=0.06)


def test_window_projection_respects_floor_door_wall_and_existing_openings():
    pts, faces, floor, grid = _facade()
    assert not facade_windows(pts, faces, [], np.ones_like(floor), grid, 1.0)
    assert not facade_windows(pts + [0, 0.4, 0, 0], faces, [], floor, grid, 1.0)
    assert not facade_windows(np.vstack([pts, pts - [0, 0, 0, 1]]), faces, [], floor, grid, 1.0)
    assert not facade_windows(pts[pts[:, 2] < 0.9], faces, [], floor, grid, 1.0)
    assert not facade_windows(pts, faces, [Opening("WINDOW", (3, 0), 4, 0, 0.2)], floor, grid, 1.0)
    door = Opening("DOOR", (3, 0), 1.0, 0, 0.2)
    pieces = facade_windows(pts, faces, [door], floor, grid, 1.0)
    assert len(pieces) == 2
    assert all(abs(part.center[0] - 3) >= (part.width + 1) / 2 for part in pieces)


def test_mullion_positions_follow_detector_scale_in_both_outputs():
    window = Opening("WINDOW", (3, 0), 4, 0, 0.2, mullion_u=(0.5,), sill_m=0.7, head_m=2.1)
    entities = opening_entities([window], **_opening_label_scales(2, 1.5))
    assert entities[1]["start"][0] == pytest.approx(2.0)
    assert _openings_in_metres([window], 2, 1.5)[0].mullion_u == pytest.approx([1 / 1.5])


def test_high_strip_window_is_kept_and_marked_as_facade_window():
    grid = RasterGrid(0, 2, 0.05, 160, 80)
    floor = np.zeros((80, 160), bool)
    floor[:40] = True
    x, z = np.mgrid[1:3.5:0.025, 1.7:2.3:0.025]
    pts = np.column_stack((x.ravel(), np.full(x.size, 0.03), z.ravel(), np.full(x.size, 104)))
    faces = [WallFace("line", np.empty((0, 3)), LineString([(0, 0), (8, 0)]))]
    window, = facade_windows(pts, faces, [], floor, grid, 1.0)
    assert 1.6 <= window.sill_m <= 1.8 and 2.2 <= window.head_m <= 2.4
    assert is_facade_window(window)
    assert not is_facade_window(Opening("WINDOW", (3, 0), 1.0, 0, 0.2, evidence="3d:photo"))


def test_glass_facade_without_a_measured_wall_gets_a_thin_host_wall_for_the_ifc(tmp_path):
    from samcloud.bim.plan_model import BuildingPlan, _walls_from_pieces
    from samcloud.ortho.vector.facade_windows import FACADE_EVIDENCE, host_walls

    glazing = Opening("WINDOW", (3, 0), 4, 0, 0.1, evidence=FACADE_EVIDENCE, sill_m=0.8, head_m=2.4, height_source="points")
    elsewhere = Opening("WINDOW", (9, 0), 1, 0, 0.2, evidence="3d:photo", sill_m=0.8, head_m=2.1, height_source="photo")
    assert host_walls([glazing, elsewhere], [True, False], 1.0) == ([], [])
    pieces, bodies = host_walls([glazing, elsewhere], [], 1.0)  # no wall run at all: only the facade window gets a host
    assert len(pieces) == len(bodies) == 1
    assert bodies[0].area == pytest.approx(4 * 0.1)
    walls = _walls_from_pieces(pieces, bodies)
    assert walls[0].thickness_m == pytest.approx(0.1) and walls[0].kind == "exterior"
    plan = make_plan()
    plan.walls = walls
    plan.rooms = []
    plan.openings = _openings([glazing], walls, 1.0, load_bim_export_config())
    assert plan.openings[0].host_wall_id == walls[0].id
    path = tmp_path / "glass.ifc"
    write_ifc(build_scene(plan), path)
    model = ifcopenshell.open(str(path))  # keep the model alive while its entities are read
    window, = model.by_type("IfcWindow")
    assert window.FillsVoids[0].RelatingOpeningElement.VoidsElements[0].RelatingBuildingElement.is_a("IfcWall")


def _glass_at(y, x0, x1, z0=0.8, z1=2.2):
    x, z = np.mgrid[x0:x1:0.025, z0:z1:0.025]
    keep = (z < z0 + 0.1) | (np.abs(x - np.round(x)) < 0.09) | (z > z1 - 0.1)
    return np.column_stack((x[keep], np.full(keep.sum(), y), z[keep], np.full(keep.sum(), 104)))


def _building(void=None):
    """12 x 12 m grid, floor everywhere in the building (y 0..12) except an optional void (x0, x1, y0, y1)."""
    grid = RasterGrid(0, 12, 0.05, 240, 240)
    floor = np.ones((240, 240), bool)
    if void:
        x0, x1, y0, y1 = void
        floor[int((12 - y1) / 0.05):int((12 - y0) / 0.05), int(x0 / 0.05):int(x1 / 0.05)] = False
    return grid, floor


def test_glass_wall_to_a_stair_well_inside_the_building_is_no_exterior_window():
    grid, floor = _building(void=(4, 7, 4, 7))  # 9 m2 void: inside the envelope
    face = [WallFace("line", np.empty((0, 3)), LineString([(3.5, 4.0), (7.5, 4.0)]))]
    assert not facade_windows(_glass_at(4.03, 4.2, 6.8), face, [], floor, grid, 1.0)


def test_glass_wall_to_a_courtyard_or_the_outside_is_a_window():
    grid, floor = _building(void=(3, 9, 4, 10.5))  # 6 x 6.5 m courtyard: open to the sky, no interior void
    face = [WallFace("line", np.empty((0, 3)), LineString([(3.0, 4.0), (9.0, 4.0)]))]
    window, = facade_windows(_glass_at(4.03, 3.5, 8.5), face, [], floor, grid, 1.0)
    assert window.width > 4
    outside, floor = _building()
    floor[:120] = False  # the other half is outside
    assert facade_windows(_glass_at(6.03, 3.5, 8.5), [WallFace("line", np.empty((0, 3)), LineString([(3.0, 6.0), (9.0, 6.0)]))], [], floor, grid, 1.0)


def test_mirror_or_screen_on_an_interior_wall_is_no_window():
    grid, floor = _building()  # rooms on both sides of the wall
    face = [WallFace("line", np.empty((0, 3)), LineString([(3.0, 6.0), (9.0, 6.0)]))]
    assert not facade_windows(_glass_at(6.03, 4.0, 5.2, 0.4, 2.3), face, [], floor, grid, 1.0)  # a mirror in a room with a room behind
    floor[:120] = False  # even on the envelope a small screen stays below the glazing area of a window
    assert not facade_windows(_glass_at(6.03, 4.0, 4.6, 1.0, 1.5), face, [], floor, grid, 1.0)
