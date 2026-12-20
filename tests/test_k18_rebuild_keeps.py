# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""rebuild_building keeps windows / doors, cuts the terrain at the new wall foot, stands the walls on the
measured facade (roof overhang) and survives the score guard's file checks / new-element tolerance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_k8_rebuild_export import ORIGIN, _door, _lv, _prism, _proposal, _scene  # noqa: E402

from samcloud.bim.core.model import DoorElement, TerrainElement, TerrainParams, WindowElement  # noqa: E402


def _window(building_id, a, b, x0, x1, sill, head, key):
    from samcloud.outdoor_model.buildings import facade_window_elements

    return list(facade_window_elements(building_id, key, a, b, (x0, a[1]), (x1, a[1]), sill, head, base_z=sill - 1.0,
                                       outward=np.array((0.0, -1.0))))


def _openings(scene):
    return [e for e in scene.elements.values() if isinstance(e, (WindowElement, DoorElement))]


def _cloud(ring_xy, inset: float, roof_z: float, wall_top: float):
    """Roof points (class 145) over ``ring_xy`` and facade points (class 6) on the walls ``inset`` m inside it."""
    from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

    (x0, y0), (x1, y1) = ring_xy
    xs, ys = np.meshgrid(np.arange(x0 + 0.05, x1, 0.25), np.arange(y0 + 0.05, y1, 0.25))
    roof = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, roof_z)))
    walls = []
    zs = np.arange(0.8, wall_top - 0.5, 0.1)
    for t in np.arange(x0 + inset + 0.3, x1 - inset - 0.3, 0.1):
        for y in (y0 + inset, y1 - inset):
            walls.append(np.column_stack((np.full(len(zs), t), np.full(len(zs), y), zs)))
    for t in np.arange(y0 + inset + 0.3, y1 - inset - 0.3, 0.1):
        for x in (x0 + inset, x1 - inset):
            walls.append(np.column_stack((np.full(len(zs), x), np.full(len(zs), t), zs)))
    walls = np.vstack(walls)
    xyz = np.vstack((roof, walls))
    classes = np.concatenate((np.full(len(roof), 145), np.full(len(walls), 6))).astype(np.int64)
    return OutdoorCloud(xyz, classes)


def _terrain(x0, y0, x1, y1, step=1.0):
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step))
    nx = xs.shape[1]
    vertices = [(float(x), float(y), 0.0) for x, y in zip(xs.ravel(), ys.ravel())]
    triangles = []
    for j in range(xs.shape[0] - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            triangles += [(a, b, c), (a, c, d)]
    lawn = list(range(0, len(triangles), 2))
    return TerrainElement(id="terrain-0", name="Terrain", params=TerrainParams(vertices=vertices, triangles=triangles),
                          evidence={"lawn_triangle_indices": lawn})


def test_openings_follow_a_facade_that_moved_further_than_the_old_rehost_distance():
    """A rebuild whose facade lies 2 m from the old wall dropped every window there (rehost limit 1.5 m)."""
    old = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0)
    parts = _window(old.id, (0.0, 0.0), (20.0, 0.0), 4.0, 5.5, 2.0, 3.4, "w0") + _door(old.id, (0.0, 0.0), (20.0, 0.0), 10.0, 11.0, 0.0, 2.1)
    proposal = _proposal(old, *parts)
    changes = proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "footprint", "polygon": _lv([(0, -2), (20, -2), (20, 10), (0, 10)])},
        {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 8.0}, {"step": "openings", "mode": "keep"}, {"step": "commit"}]}})
    openings = _openings(proposal.scene)
    assert len(openings) == 2 and any(isinstance(e, DoorElement) for e in openings)
    for element in openings:  # on the new south facade (y = -2; the host wall axis half a wall thickness inside)
        host = proposal.scene.elements[proposal.scene.elements[element.params.opening_id].params.host_wall_id]
        assert host.params.start[1] == pytest.approx(-2.0, abs=0.15) and host.params.end[1] == pytest.approx(-2.0, abs=0.15)
    assert "2 windows/doors carried onto the new facades, 0 dropped" in changes[0].note
    added = {c.element_id for c in changes if c.change in ("added", "modified") and c.kind in ("window", "door")}
    assert len(added) == 2  # the carried openings are reported (earlier only the removals were, "keep drops all openings")


def test_a_carried_opening_is_clipped_to_its_new_wall_and_below_the_new_roof():
    from samcloud.assistant.domains.outdoor_rebuild import _rehost_windows
    from shapely.geometry import Polygon

    old = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0)
    parts = _window(old.id, (0.0, 0.0), (20.0, 0.0), 17.0, 19.0, 5.0, 7.5, "w0")
    scene = _scene(old, *parts)
    made, dropped = _rehost_windows(scene, {old.id}, old.id, Polygon([(0, 0), (18, 0), (18, 10), (0, 10)]), top_z=6.0)
    assert dropped == 0
    host, opening = made[0], made[1]
    assert float(opening.params.position_along_axis) + float(opening.params.width) / 2 <= 18.0 - 0.1 + 1e-6
    assert float(host.params.base_offset) + float(opening.params.sill_height) + float(opening.params.height) <= 6.0 - 0.1 + 1e-6
    # a window left without any overlap with a new facade is dropped and counted
    _made, dropped = _rehost_windows(scene, {old.id}, old.id, Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]), top_z=6.0)
    assert dropped == 1


def test_the_terrain_ends_at_the_wall_foot_of_a_larger_rebuilt_outline():
    """The rebuild of a drone test project building left 172 m2 terrain inside its larger outline (terrain_in_building 0.90 -> 0.00)."""
    import shapely

    old = _prism([(0, 0), (10, 0), (10, 10), (0, 10)], 6.0)
    proposal = _proposal(old, _terrain(-5, -5, 25, 15))
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "footprint", "polygon": _lv([(0, 0), (20, 0), (20, 10), (0, 10)])},
        {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 6.0}, {"step": "commit"}]}})
    terrain = proposal.scene.elements["terrain-0"]
    v = np.asarray(terrain.params.vertices, float)
    t = np.asarray(terrain.params.triangles, int)
    polygons = shapely.polygons(np.concatenate([v[t][:, :, :2], v[t][:, :1, :2]], axis=1))
    core = shapely.box(0.05, 0.05, 19.95, 9.95)
    assert float(sum(shapely.area(shapely.intersection(polygons, core)))) < 1e-3
    lawn = terrain.evidence["lawn_triangle_indices"]
    assert lawn and max(lawn) < len(t)
    assert terrain.evidence["rebuild_cut"]["building"] == "building-1"


def test_walls_stand_on_the_measured_facade_and_a_replay_rebuilds_them_without_the_cloud():
    """The outline is the roof outline (overhang 0.4 m); the walls move onto the facade points like the pipeline's
    facade inset, and the op stores the measured facade so a history replay (no cloud) builds the same mesh."""
    from samcloud.assistant.domains.outdoor_rebuild import measure_facade

    ring = [(0, 0), (20, 0), (20, 10), (0, 10)]
    cloud = _cloud(((0.0, 0.0), (20.0, 10.0)), inset=0.4, roof_z=7.0, wall_top=7.0)
    from shapely.geometry import Polygon

    facade = measure_facade(cloud, Polygon(ring), 0.0, {"type": "flat", "eave": 7.0})
    assert facade is not None
    assert np.allclose(np.asarray(facade["offsets"], float), 0.4, atol=0.06)

    old = _prism(ring, 7.0)  # same roof: the commit's roof measurement does not decide here
    proposal = _proposal(old)
    op = {"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 7.0}, {"step": "commit"}]}}
    changes = proposal.apply(op, cloud=cloud)
    assert "walls on the measured facade" in changes[0].note
    built = proposal.scene.elements["building-1"]
    v = np.asarray(built.params.vertices, float)
    roles = np.asarray(built.params.face_roles)
    t = np.asarray(built.params.triangles, int)
    walls = v[t[roles == 1]].reshape(-1, 3)
    assert walls[:, 0].min() == pytest.approx(0.4, abs=0.06) and walls[:, 1].max() == pytest.approx(9.6, abs=0.06)
    stored = proposal.ops[-1].params
    assert isinstance(stored.get("_facade"), dict)

    replay = _proposal(old)
    replay.apply({"op": "rebuild_building", "target": "building-1", "params": dict(stored)}, replay=True)
    assert np.allclose(np.asarray(replay.scene.elements["building-1"].params.vertices, float), v)


def test_a_rebuilt_building_counts_as_new_for_the_guard_and_export_attributes_are_a_file_check():
    from samcloud.assistant.edit_evidence import added_elements
    from samcloud.assistant.score_guard import FILE_CHECKS

    records = [{"changes": [{"element_id": "building-1", "kind": "building", "change": "modified",
                             "note": "start: draft started; rebuilt (flat roof, 0 merged; ...)"},
                            {"element_id": "building-2", "kind": "building", "change": "modified", "note": "set_building"}]}]
    assert added_elements(records) == {"building-1"}
    assert "outdoor.export_attributes_complete" in FILE_CHECKS


def test_a_smaller_rebuilt_outline_closes_the_old_terrain_cutout():
    """Replay: a building of a drone test project drawn smaller on one side opened a terrain hole (surface_no_holes 1.00 -> 0.99)."""
    import shapely

    from samcloud.terrain.footprints import cut_footprints

    old = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0)
    terrain = _terrain(-5, -5, 25, 15)
    v, t, _l, _r = cut_footprints(np.asarray(terrain.params.vertices, float), np.asarray(terrain.params.triangles, int),
                                  [shapely.box(0, 0, 20, 10)])
    terrain = terrain.model_copy(update={"params": TerrainParams(vertices=[tuple(map(float, p)) for p in v],
                                                                 triangles=[tuple(map(int, x)) for x in t]),
                                         "evidence": {"lawn_triangle_indices": []}})
    proposal = _proposal(old, terrain)
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "footprint", "polygon": _lv([(0, 0), (15, 0), (15, 10), (0, 10)])},
        {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 6.0}, {"step": "commit"}]}})
    after = proposal.scene.elements["terrain-0"]
    v = np.asarray(after.params.vertices, float)
    t = np.asarray(after.params.triangles, int)
    polygons = shapely.polygons(np.concatenate([v[t][:, :, :2], v[t][:, :1, :2]], axis=1))
    freed = shapely.box(15.0, 0.0, 20.0, 10.0)
    assert float(sum(shapely.area(shapely.intersection(polygons, freed)))) == pytest.approx(50.0, abs=0.5)
    inside = shapely.box(0.05, 0.05, 14.95, 9.95)
    assert float(sum(shapely.area(shapely.intersection(polygons, inside)))) < 1e-3
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _u, counts = np.unique(edges, axis=0, return_counts=True)
    open_length = 0.0  # boundary edges: the outer border (100 m) and the new cut-out (50 m) only, no gap at the old one
    for (a, b), n in zip(_u, counts):
        if n == 1:
            open_length += float(np.hypot(*(v[a, :2] - v[b, :2])))
    assert open_length == pytest.approx(100.0 + 50.0, abs=0.5)
    assert np.all(np.abs(v[:, 2]) < 1e-6)  # the fill takes the height of the terrain around (flat here)


def test_a_carried_opening_stays_below_the_local_roof_of_its_wall():
    """Review: on a gable house the eave wall is lower than the ridge; the head is clipped to the roof at the wall."""
    from shapely.geometry import Polygon

    from samcloud.assistant.domains.outdoor_rebuild import _rehost_windows

    old = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0)
    scene = _scene(old, *_window(old.id, (0.0, 0.0), (20.0, 0.0), 4.0, 6.0, 4.0, 6.5, "w0"))
    made, dropped = _rehost_windows(scene, {old.id}, old.id, Polygon([(0, 0), (20, 0), (20, 10), (0, 10)]), top_z=9.0,
                                    roof_fn=lambda xy: np.full(len(xy), 5.5))
    host, opening = made[0], made[1]
    assert dropped == 0
    assert float(host.params.base_offset) + float(opening.params.sill_height) + float(opening.params.height) == pytest.approx(5.4, abs=1e-6)


def _rebuild_steps(roof):
    return {"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "footprint", "polygon": _lv([(0, 0), (20, 0), (20, 10), (0, 10)])}, roof, {"step": "commit"}]}}


def test_a_multi_level_flat_roof_needs_no_eave_and_takes_level_heights_sent_as_text():
    from samcloud.assistant.edits import EditError

    old = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0)
    levels = [{"z": f"{ORIGIN[2] + 8.0}"}, {"z": ORIGIN[2] + 9.5, "polygon": _lv([(0, 0), (10, 0), (10, 10), (0, 10)])}]
    proposal = _proposal(old)
    changes = proposal.apply(_rebuild_steps({"step": "roof", "type": "flat_multi", "levels": levels}))
    assert changes and "levels" in changes[0].note
    with pytest.raises(EditError, match="at least 2 m above the ground"):
        _proposal(old).apply(_rebuild_steps({"step": "roof", "type": "flat", "eave_height_m": 1.0}))
