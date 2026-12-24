# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor or outdoor per station."""

import json

import numpy as np
import pytest

from samcloud.scan import scene
from samcloud.scan.cameras import Camera
from scan_fixtures import SCANNERS, room_points, write_rooms


@pytest.mark.parametrize("name, expected", [
    ("01_Aussen 003", "outdoor"), ("AUS_012", "outdoor"), ("Fassade Nord", "outdoor"), ("outside 4", "outdoor"),
    ("04_EG 071", "indoor"), ("OG1_004", "indoor"), ("02_UG2 025", "indoor"), ("3. OG", "indoor"),
    ("Floor 2", "indoor"), ("Kellergeschoss", "indoor"), ("Innenhof", "outdoor"), ("Station 7", None),
    ("Haus 3", None), ("Segment 12", None), ("EG aussen", None), ("Dogma", None)])
def test_name_hint(name, expected):
    assert scene.name_hint(name) == expected


def _station(index, evidence, name="Station", position=(0., 0., 0.)):
    return {"index": index, "name": name, "position": list(position), "evidence": evidence}


ROOM = {"overhead": .9, "upper_returns": 1., "open_horizon": 0., "sky": 0., "ceiling": .5}
OPEN = {"overhead": 0., "upper_returns": .1, "open_horizon": .8, "sky": .7, "ceiling": 0.}
CARPORT = {"overhead": .45, "upper_returns": .7, "open_horizon": .1, "sky": .2, "ceiling": .22}


def test_measured_geometry_of_a_room_and_an_open_field():
    room = scene.geometry_evidence(room_points([SCANNERS[0]]) - SCANNERS[0])
    ground = np.random.default_rng(0).uniform(-20, 20, (50_000, 2))
    field = scene.geometry_evidence(np.column_stack((ground, np.full(len(ground), -1.6))))
    first, second = scene.decide([_station(0, room), _station(1, field)])
    assert (first["scene"], second["scene"]) == ("indoor", "outdoor")
    assert min(first["confidence"], second["confidence"]) > .4


def test_unclear_station_follows_its_neighbours_and_only_on_its_storey():
    assert abs(scene.score(CARPORT)) < scene.UNCLEAR
    unclear = _station(0, CARPORT)
    outside = [_station(1, OPEN, position=(3, 0, 0)), _station(2, ROOM, position=(2, 0, 3))]
    assert scene.decide([unclear, *outside])[0]["scene"] == "outdoor"
    assert scene.decide([unclear, *outside])[0]["reason"] == "neighbours"
    assert scene.decide([unclear])[0]["reason"] == "unclear"


def test_name_helps_and_override_wins():
    assert scene.decide([_station(0, CARPORT, "AUS_1")])[0]["scene"] == "outdoor"
    assert scene.decide([_station(0, CARPORT, "EG_1")])[0]["scene"] == "indoor"
    contradiction = scene.decide([_station(0, OPEN, "EG_1")])[0]
    assert contradiction["scene"] == "outdoor" and contradiction["reason"] == "measured_and_name_disagree"
    assert scene.decide([_station(0, OPEN, "AUS_1")], override={"0": "indoor"})[0]["scene"] == "indoor"
    for wrong in ({"5": "indoor"}, {"0": "cellar"}):
        with pytest.raises(ValueError):
            scene.decide([_station(0, OPEN)], override=wrong)


@pytest.mark.parametrize("slam", [False, True])
def test_command_writes_evidence_and_a_map_the_import_accepts(tmp_path, slam):
    source = write_rooms(tmp_path / "scan.e57", slam=slam)
    assert scene.main(["--project", str(tmp_path / "p"), "--no-images", str(source)]) == 0
    products = tmp_path / "p" / "products"
    stations = json.loads((products / "scan_scenes.json").read_text(encoding="utf-8"))["stations"]
    mapping = json.loads((products / "scan_scene_map.json").read_text(encoding="utf-8"))
    assert set(mapping.values()) == {"indoor"} and all(station["evidence"] for station in stations)
    from samcloud.scan.import_scan import _scene_list

    assert _scene_list(mapping, len(stations)) == ["indoor"] * len(stations)


def test_a_photo_shows_its_part_of_the_upward_views():
    params = dict(imageWidth=400, imageHeight=300, pixelWidth=1e-5, pixelHeight=1e-5, focalLength=2e-3,
                  principalPointX=200., principalPointY=150.)
    camera, tilt = Camera("pinholeRepresentation", params), np.radians(30)
    back = -np.array([0., np.cos(tilt), np.sin(tilt)])  # looks along +y, 30 degrees up
    right = np.array([1., 0., 0.])
    rotation = np.column_stack((right, np.cross(back, right), back))
    x, y = np.meshgrid(np.arange(400) + .5, np.arange(300) + .5)
    up = (camera.rays(np.column_stack((x.ravel(), y.ravel()))) @ rotation.T)[:, 2]
    image = np.repeat((up.clip(0, 1) * 255).astype(np.uint8).reshape(300, 400, 1), 3, axis=2)
    views = scene._upward_views(image, camera, None, rotation)
    shares = [covered.mean() for _, covered in views]
    assert shares[1] > .3 and shares[3] == 0  # the view towards +y and the one away from it
    tilt = np.radians(40)
    axis = ((np.arange(scene._VIEW) + .5) * 2 / scene._VIEW - 1)
    across, down = np.meshgrid(axis, axis)
    expected = (np.sin(tilt) - down * np.cos(tilt)) / np.sqrt(across ** 2 + down ** 2 + 1)
    picture, covered = views[1]
    assert np.abs(picture[..., 0].astype(float) - expected.clip(0) * 255)[covered].max() < 6


def test_the_file_name_added_to_repeated_names_is_no_hint(tmp_path):
    files = [write_rooms(tmp_path / f"{name}.e57") for name in ("haus_aussen", "haus")]
    stations = scene.detect(files, images=False, workers=2, progress=lambda _text: None)
    assert "haus_aussen" in stations[0]["name"] and all(station["name_hint"] is None for station in stations)
