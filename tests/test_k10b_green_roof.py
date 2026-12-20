# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""(T6) Green roofs count as roof (samcloud/buildings/green_roof.py).

Synthetic buildings only (no project data, no GPU, no LLM): flat and inclined roofs, half planted with low vegetation (LAS 3).
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from k7_synthetic import building_scene, flat, gable, synthetic_building
from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud
from samcloud.assistant.quality import outdoor_geometry as geometry
from samcloud.assistant.quality.outdoor import OutdoorContext
from samcloud.buildings.green_roof import apply_green_roof, find_green_roof, green_roof_points, green_roof_settings
from samcloud.buildings.reconstruct import reconstruct_building
from samcloud.drone.contracts import PointSet, load_drone_config
from samcloud.terrain.footprints import ground_under_objects
from samcloud.terrain.green_roof import green_roof_exclusion

SQUARE = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
LOW_VEGETATION = 3


def _ground(xy, y=None):
    array = np.asarray(xy, float)
    return 0.0 * array if y is not None else np.zeros(len(array.reshape(-1, 2)))


def _config(enabled: bool = True) -> dict:
    cfg = copy.deepcopy(load_drone_config())
    cfg["buildings"]["green_roof"]["enabled"] = enabled
    cfg.setdefault("openings", {}).setdefault("photo", {})["enabled"] = False
    return cfg


def _planted(footprint, roof_fn, planted_where, *, dsm=False, lawn=None, seed=3):
    """``(instance points, context cloud, dsm)``: the roof points where ``planted_where(x, y)`` hold are low vegetation (not in the
    instance, only in the context cloud), plus an optional ``lawn`` (xyz) on the ground."""
    data = synthetic_building(footprint, roof_fn, seed=seed)
    points = data["points"]
    xyz, classes, normals = np.asarray(points.xyz), np.asarray(points.classes), np.asarray(points.normals)
    green = (classes == 145) & planted_where(xyz[:, 0], xyz[:, 1])
    instance = PointSet(xyz[~green], classes[~green], normals=normals[~green])
    extra = [xyz[green]]
    extra_classes = [np.full(int(green.sum()), LOW_VEGETATION, dtype=np.uint16)]
    if lawn is not None:
        extra.append(lawn)
        extra_classes.append(np.full(len(lawn), LOW_VEGETATION, dtype=np.uint16))
    context = PointSet(np.vstack([instance.xyz, *extra]), np.concatenate([instance.classes, *extra_classes]),
                       normals=np.vstack([instance.normals, *[np.tile([0.0, 0.0, 1.0], (len(e), 1)) for e in extra]]))
    return instance, context, (data["dsm"] if dsm else None)


def _reconstruct(instance, context, dsm, enabled=True):
    cfg = _config(enabled)
    model = reconstruct_building(instance, 1, dtm_sampler=_ground, config=cfg, dsm_roof_points=dsm, dsm_cell_area_m2=0.01, context_points=context)
    return model, cfg


def _element(model):
    scene = building_scene([model])
    building = next(e for e in scene.elements.values() if type(e).__name__ == "BuildingElement")
    return scene, building


def _roof_projection(model):
    v, t, r = np.asarray(model.vertices, float), np.asarray(model.faces, int), np.asarray(model.face_roles)
    return geometry._roof_projection(v, t, r)


def _context(scene, cloud_points, green_settings=None):
    ctx = OutdoorContext(scene=scene, project=Path("."))
    ctx.__dict__["cloud"] = OutdoorCloud(cloud_points.xyz, cloud_points.classes)
    if green_settings is not None:
        ctx.green_roof_settings = green_settings
    return ctx


def _lawn(x0, x1, y0, y1, z, step=0.2):
    xx, yy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))


# ------------------------------------------------------------------------------------------------------------------ 1

def test_half_green_flat_roof_closed_with_evidence_and_no_roof_hole():
    instance, context, dsm = _planted(SQUARE, flat(8.0), lambda x, _y: x >= 5.0)
    model, cfg = _reconstruct(instance, context, dsm)
    assert model.status == "ok", model.reason
    assert model.heights["roof_source"] == "point_cloud"  # no DSM: the planted half is only measured by the green-roof points
    assert model.heights["eave"] == pytest.approx(8.0, abs=0.05)
    assert float(np.asarray(model.vertices)[np.asarray(model.faces)[np.asarray(model.face_roles) == 2]][:, :, 2].max()) == pytest.approx(8.0, abs=0.05)
    roof = _roof_projection(model)
    assert roof.symmetric_difference(SQUARE).area < 1.0  # no hole in the planted half
    assert roof.contains(shapely.Point(7.5, 5.0)) and roof.contains(shapely.Point(2.5, 5.0))
    scene, building = _element(model)
    evidence = apply_green_roof(building, model, cfg["buildings"]["green_roof"])
    green = building.evidence["green_roof"]
    assert evidence is green
    assert green["area_m2"] == pytest.approx(50.0, abs=3.0)
    assert green["share"] == pytest.approx(0.5, abs=0.05)
    assert green["points"] > 500
    assert green["polygons"] and all(len(ring) >= 3 for ring in green["polygons"])
    check = geometry.check_roof_holes(_context(scene, context, cfg["buildings"]["green_roof"]))
    assert check.passed and check.metrics["missing_m2"] == 0.0


def test_green_roof_faces_are_marked_green_in_roof_slabs():
    instance, context, dsm = _planted(SQUARE, gable(0, 10, 6.0, 9.0), lambda x, _y: x < 5.0, dsm=True)  # left slope planted, the DSM sees it
    model, cfg = _reconstruct(instance, context, dsm)
    assert model.status == "ok", model.reason
    _scene, building = _element(model)
    apply_green_roof(building, model, cfg["buildings"]["green_roof"])
    slabs = building.params.model_extra["roof_slabs"]
    assert len(slabs) >= 2
    green = [slab for slab in slabs if slab.get("green")]
    assert green and all(slab["green_share"] >= 0.5 for slab in green)
    assert all("green_share" not in slab for slab in slabs if not slab.get("green"))
    total = sum(slab["area_m2"] for slab in slabs)
    assert 0.3 < sum(slab["area_m2"] for slab in green) / total < 0.7  # the planted slope, not the whole roof
    assert 0.3 < building.evidence["green_roof"]["share"] < 0.7


def test_dsm_path_keeps_the_roof_and_still_reports_the_green_roof():
    instance, context, dsm = _planted(SQUARE, flat(8.0), lambda x, _y: x >= 5.0, dsm=True)  # the DSM sees the planted surface
    on, cfg = _reconstruct(instance, context, dsm, True)
    off, _cfg = _reconstruct(instance, context, dsm, False)
    assert on.status == off.status == "ok"
    assert np.allclose(np.asarray(on.vertices), np.asarray(off.vertices))
    _scene, building = _element(on)
    apply_green_roof(building, on, cfg["buildings"]["green_roof"])
    assert building.evidence["green_roof"]["share"] == pytest.approx(0.5, abs=0.05)


# ------------------------------------------------------------------------------------------------------------------ 2

def test_lawn_on_ground_beside_the_building_is_not_roof():
    lawn = np.vstack([_lawn(-0.5, 10.5, -0.5, 0.0, 0.05), _lawn(10.0, 10.5, 0.0, 10.0, 0.05), _lawn(-6, 16, 12, 16, 0.05)])
    instance, context, dsm = _planted(SQUARE, flat(8.0), lambda x, _y: x >= 5.0, lawn=lawn)
    found = find_green_roof(context.xyz, context.classes, SQUARE, _ground, roof_xyz=instance.xyz[instance.classes == 145])
    assert found["points"] > 0
    lawn_hit = found["mask"] & (context.xyz[:, 2] < 1.0)
    assert not lawn_hit.any()  # lawn at the terrain level (also inside the 0.5 m buffer) never counts
    model, cfg = _reconstruct(instance, context, dsm)
    _scene, building = _element(model)
    apply_green_roof(building, model, cfg["buildings"]["green_roof"])
    assert building.evidence["green_roof"]["area_m2"] == pytest.approx(50.0, abs=3.0)  # the lawn adds nothing
    only_lawn = _lawn(-0.5, 10.5, -0.5, 10.5, 0.05)
    assert not find_green_roof(only_lawn, np.full(len(only_lawn), LOW_VEGETATION), SQUARE, _ground)["points"]


def test_shrub_crowns_and_trees_on_a_roof_are_not_green_roof():
    rng = np.random.default_rng(1)
    crown = np.column_stack((rng.uniform(2, 8, 4000), rng.uniform(2, 8, 4000), rng.uniform(8.2, 11.0, 4000)))  # not flat: 2.8 m spread
    roof = _lawn(0, 10, 0, 10, 8.0)
    xyz = np.vstack([roof, crown])
    classes = np.concatenate([np.full(len(roof), 145), np.full(len(crown), LOW_VEGETATION)])
    found = find_green_roof(xyz, classes, SQUARE, _ground, roof_xyz=roof)
    assert not found["points"]
    tree = np.full(len(roof), 5)  # class 5 (tree) is never a green roof
    assert not find_green_roof(roof, tree, SQUARE, _ground, roof_xyz=roof)["points"]


# ------------------------------------------------------------------------------------------------------------------ 3

def test_roof_without_vegetation_has_no_green_roof_and_is_unchanged():
    data = synthetic_building(SQUARE, flat(8.0))
    plain = reconstruct_building(data["points"], 1, dtm_sampler=_ground, config=_config(False), dsm_roof_points=None, dsm_cell_area_m2=0.01,
                                 context_points=data["points"])
    model = reconstruct_building(data["points"], 1, dtm_sampler=_ground, config=_config(True), dsm_roof_points=None, dsm_cell_area_m2=0.01,
                                 context_points=data["points"])
    assert model.status == plain.status == "ok"
    assert model.heights["green_roof"] is None
    assert np.allclose(np.asarray(model.vertices), np.asarray(plain.vertices)) and np.array_equal(model.faces, plain.faces)
    _scene, building = _element(model)
    assert apply_green_roof(building, model, _config()["buildings"]["green_roof"]) is None
    assert "green_roof" not in (building.evidence or {})
    assert not any("green" in slab for slab in building.params.model_extra.get("roof_slabs", []))


# ------------------------------------------------------------------------------------------------------------------ 4

def test_terrain_step_keeps_green_roof_out_of_lawn_and_ground():
    footprint = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    roof = _lawn(0, 10, 0, 10, 8.0)
    overhang = _lawn(10.0, 10.5, 0, 10, 8.0)  # planted roof reaching 0.5 m beyond the instance footprint
    lawn = _lawn(11, 20, 0, 10, 0.05)
    xyz = np.vstack([roof, overhang, lawn])
    classes = np.concatenate([np.full(len(roof), 145), np.full(len(overhang), LOW_VEGETATION), np.full(len(lawn), LOW_VEGETATION)])
    classes[: len(roof)][roof[:, 0] >= 5.0] = LOW_VEGETATION
    instance = SimpleNamespace(footprint=footprint, point_indices=np.flatnonzero(classes == 145))
    bounds, resolution = (-2.0, -2.0, 22.0, 12.0), 0.25
    shape = (int(14 / resolution), int(24 / resolution))
    dtm = np.zeros(shape)
    mask, extra, report = green_roof_exclusion(xyz, classes, [instance], dtm, bounds, resolution)
    lawn_rows = np.arange(len(xyz)) >= len(roof) + len(overhang)
    green_rows = (classes == LOW_VEGETATION) & ~lawn_rows
    assert mask[green_rows].mean() > 0.95  # planted half and overhang
    assert not mask[lawn_rows].any()  # lawn on the ground stays lawn
    assert not mask[classes == 145].any()
    assert extra and sum(part.area for part in extra) > 3.0  # the part beyond the footprint is handed to the footprint rule
    assert report["points"] == int(mask.sum()) and report["outside_footprint_m2"] > 3.0
    # that part is re-interpolated like a footprint cell: a DTM bump (roof points that the ground filter kept) is lowered
    bumpy = dtm.copy()
    rows, cols = int((12.0 - 5.0) / resolution), int((10.25 + 2.0) / resolution)
    bumpy[rows - 4: rows + 4, cols - 1: cols + 1] = 7.0
    lowered, _validity, _no_wall, ground_report = ground_under_objects(bumpy, np.ones(shape, dtype=np.uint8), bounds, resolution, footprints=extra)
    assert ground_report["building_cells"] > 0
    assert float(lowered[rows - 4: rows + 4, cols - 1: cols + 1].max()) < 1.0
    assert float(lowered.max()) < 1.0


# ------------------------------------------------------------------------------------------------------------------ 5

def test_switch_off_restores_the_old_behaviour():
    instance, context, dsm = _planted(SQUARE, flat(8.0), lambda x, _y: x >= 5.0)
    model, cfg = _reconstruct(instance, context, dsm, enabled=False)
    assert model.status == "ok"
    assert model.heights["green_roof"] is None
    _scene, building = _element(model)
    assert apply_green_roof(building, model, cfg["buildings"]["green_roof"]) is None
    assert "green_roof" not in (building.evidence or {})
    assert not green_roof_points(context.xyz, context.classes, SQUARE, 0.0, {"enabled": False}, roof_xyz=instance.xyz).any()
    assert green_roof_settings({"enabled": False, "unknown": 1})["enabled"] is False
    # terrain step: nothing excluded
    instance_ns = SimpleNamespace(footprint=SQUARE, point_indices=np.arange(len(instance.xyz)))
    mask, extra, _report = green_roof_exclusion(context.xyz, np.asarray(context.classes), [instance_ns], np.zeros((60, 60)), (-2.0, -2.0, 13.0, 13.0), 0.25,
                                                {"enabled": False})
    assert not mask.any() and not extra


def test_roof_holes_counts_a_planted_roof_gap_only_when_green_roof_counts():
    footprint = Polygon([(0, 0), (12, 0), (12, 4), (7.5, 4), (7.5, 6.5), (12, 6.5), (12, 10), (0, 10)])  # C with a 2.5 x 4.5 m bay
    data = synthetic_building(footprint, flat(8.0))
    model = reconstruct_building(data["points"], 1, dtm_sampler=_ground, config=_config(), dsm_roof_points=data["dsm"], dsm_cell_area_m2=0.01,
                                 context_points=data["points"])
    assert model.status == "ok", model.reason
    scene, _building = _element(model)
    bay = _lawn(7.7, 11.9, 4.1, 6.4, 8.0, step=0.1)  # the roof of the bay: planted, flat, at roof height
    roof = np.asarray(data["points"].xyz)[np.asarray(data["points"].classes) == 145]
    cloud = PointSet(np.vstack([roof, bay]), np.concatenate([np.full(len(roof), 145), np.full(len(bay), LOW_VEGETATION)]).astype(np.uint16))
    on = geometry.check_roof_holes(_context(scene, cloud, {"enabled": True}))
    off = geometry.check_roof_holes(_context(scene, cloud, {"enabled": False}))
    assert on.metrics["missing_m2"] > 5.0 and not on.passed  # a planted roof the mesh leaves out is a missing roof
    assert off.metrics["missing_m2"] == 0.0 and off.passed  # old behaviour: low vegetation never decides
    lawn = _lawn(7.7, 11.9, 4.1, 6.4, 0.05, step=0.1)  # lawn on the ground in the bay is a real opening, not a roof
    cloud_lawn = PointSet(np.vstack([roof, lawn]), np.concatenate([np.full(len(roof), 145), np.full(len(lawn), LOW_VEGETATION)]).astype(np.uint16))
    assert geometry.check_roof_holes(_context(scene, cloud_lawn, {"enabled": True})).passed
