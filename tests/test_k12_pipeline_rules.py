# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pipeline rules not covered elsewhere -- photo vote cache independent of the facade bottom, green-roof fills (roof
outline grows, facades stay), building parts open underneath (walkway roof), shrub bodies on walls / planters."""

from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon, box

from samcloud.buildings.extrude import extrude_lod1
from samcloud.drone.contracts import BuildingModel, Evidence, ShrubInstance


def _flat(xy):
    return np.zeros(len(np.asarray(xy, float).reshape(-1, 2)))


def _model(footprint: Polygon, top: float, bid: int = 1, **heights) -> BuildingModel:
    v, f, r = extrude_lod1(footprint, top, 0.0)
    return BuildingModel(bid, "2.2", v, f, r, "ok", "", 0.05, 1.0, dict(heights))


def test_photo_vote_key_ignores_the_facade_bottom():
    from samcloud.buildings.facade_photos import FacadePhotoDetector, photo_settings

    detector = SimpleNamespace(settings=photo_settings(None))
    views = [SimpleNamespace(name="a.jpg"), SimpleNamespace(name="b.jpg")]

    def surface(z_min):
        return SimpleNamespace(building_id=2, origin_xy=(1.0, 2.0), direction_xy=(1.0, 0.0), length=20.0, z_min=z_min, z_max=12.0)

    exact = [FacadePhotoDetector._key(detector, surface(z), views) for z in (-6.0, -6.3)]
    tolerant = [FacadePhotoDetector._key(detector, surface(z), views, with_bottom=False) for z in (-6.0, -6.3)]
    assert exact[0] != exact[1]  # the old key: a slightly lowered terrain at the wall foot lost the labels
    assert tolerant[0] == tolerant[1]  # the raster is anchored at the top, the bottom is not part of the key


def test_green_roof_fill_extends_only_the_roof():
    from samcloud.buildings.reconstruct import green_roof_fills

    plain = _model(box(0, 0, 10, 10), 6.0)
    strip = [[0.0, 10.0], [10.0, 10.0], [10.0, 14.0], [0.0, 14.0]]
    extended = _model(box(0, 0, 10, 14), 6.0, green_roof={"polygons": [strip]})
    fills = green_roof_fills(extended, plain)
    assert len(fills) == 1
    fill = fills[0]
    assert abs(fill["area_m2"] - 40.0) < 2.0
    assert abs(fill["top_z"] - 6.0) < 1e-6 and abs(fill["base_z"] - 5.8) < 1e-6  # a roof slab, no wall down to the ground
    assert fill["id"] == "building-1-roof-fill-1"
    # without green roof evidence the reverted extension stays out
    assert green_roof_fills(_model(box(0, 0, 10, 14), 6.0), plain) == []


def _walkway_points():
    """Building 10 x 10 (walls measured on all sides) plus a 10 x 3 walkway roof at its north side (ground seen below,
    no walls): classes 6 roof / wall, 2 ground."""
    rows = []
    g = np.arange(0.1, 10.0, 0.2)
    for x in g:
        for y in np.arange(0.1, 13.0, 0.2):
            rows.append((x, y, 3.0, 6))  # roof of building and walkway
    for x in g:
        for y in np.arange(10.3, 12.9, 0.2):
            rows.append((x, y, 0.0, 2))  # ground seen under the walkway
    for z in np.arange(0.3, 2.6, 0.1):  # walls of the building (south, east and west)
        for t in g:
            rows += [(t, 0.0, z, 6), (0.0, min(t, 9.9), z, 6), (10.0, min(t, 9.9), z, 6)]
    data = np.asarray(rows, float)
    return data[:, :3], data[:, 3].astype(np.uint16)


def test_open_part_of_a_building_becomes_a_canopy():
    from samcloud.buildings.canopies import open_parts

    xyz, classes = _walkway_points()
    model = _model(box(0, 0, 10, 13), 3.0)
    records = open_parts(model, xyz, classes, _flat)
    assert len(records) == 1
    record = records[0]
    outline = Polygon(record["outline"])
    assert 20.0 <= outline.area <= 40.0 and outline.bounds[1] >= 9.0  # the walkway strip, not the building
    assert abs(record["top_z"] - 3.0) < 0.05 and record["status"] == "ok"


def test_closed_building_has_no_open_part():
    from samcloud.buildings.canopies import open_parts

    xyz, classes = _walkway_points()
    keep = ~((classes == 2) & (xyz[:, 1] > 10.0))  # no ground seen under the roof
    model = _model(box(0, 0, 10, 10), 3.0)
    assert open_parts(model, xyz[keep], classes[keep], _flat) == []


def test_shrub_on_a_wall_starts_at_its_points():
    from samcloud.outdoor_model.vegetation import _build_shrub

    shrub = ShrubInstance(7, box(0, 0, 1, 1), 2.6, Evidence(views=3, points=200), "ok", "", base_rel_m=2.0)
    element = _build_shrub(shrub, _flat)
    assert abs(element.params.base_z - 2.0) < 1e-6 and abs(element.params.height - 0.6) < 1e-6
    on_ground = _build_shrub(ShrubInstance(8, box(0, 0, 1, 1), 1.5, Evidence(views=3, points=200)), _flat)
    assert abs(on_ground.params.base_z) < 1e-6 and abs(on_ground.params.height - 1.5) < 1e-6
