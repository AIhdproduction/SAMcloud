# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Inside, outside or both: the decision from the pictures and the joined cloud of a capture with both."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.engine import scene_detect as detect
from samcloud.engine import scene_zones as zones


def view(sky=0.0, ceiling=0.0, window=0.0, sky_in_window=0.0, room=0.0, open=0.0, terrace=0.0, land=0.0):  # noqa: A002 - names of the evidence
    return {"sky": sky, "ceiling": ceiling, "window": window, "sky_in_window": sky_in_window, "room": room, "open": open, "terrace": terrace, "land": land}


ROOM = {"image": view(ceiling=0.25, room=0.4)}
GARDEN = {"image": view(sky=0.3, open=0.4)}
GLASS_FRONT = {"image": view(ceiling=0.2, window=0.4, sky_in_window=0.15, room=0.2)}
OPEN_DOOR = {"image": view(ceiling=0.15, sky=0.1, room=0.3)}
WALL = {"image": view()}
FACES = ("front", "right", "back", "left")


def pano(sky_up=0.0, ceiling_up=0.0, sky=(0.0,) * 4, ceiling=(0.0,) * 4, room=(0.0,) * 4, open=(0.0,) * 4, terrace=(0.0,) * 4):  # noqa: A002
    return {"up": view(sky=sky_up, ceiling=ceiling_up),
            **{face: view(sky=s, ceiling=c, room=r, open=o, terrace=t) for face, s, c, r, o, t in zip(FACES, sky, ceiling, room, open, terrace)}}


LIVING = pano(ceiling_up=0.8, ceiling=(0.15,) * 4, room=(0.5,) * 4)
SHELTER = pano(ceiling_up=0.9, sky=(0.3, 0.25, 0.2, 0.0), open=(0.3, 0.3, 0.3, 0.3))
SQUARE = pano(sky_up=0.9, sky=(0.4,) * 4, open=(0.4,) * 4)
BALCONY = pano(sky_up=0.7, sky=(0.13, 0.16, 0.44, 0.41), open=(0.45, 0.03, 0.16, 0.3), terrace=(0.07, 0.05, 0.12, 0.09))  # as measured on one
TERRACE = pano(ceiling_up=0.8, sky=(0.17, 0.0, 0.0, 0.13), ceiling=(0.0, 0.15, 0.0, 0.06), room=(0.03, 0.11, 0.05, 0.05),
               open=(0.3, 0.0, 0.2, 0.01), terrace=(0.43, 0.0, 0.36, 0.45))  # roofed, open on two sides, as measured


def scene(*parts):
    samples = [picture for picture, count in parts for _ in range(count)]
    return detect.decide({f"{index:04d}.jpg": picture for index, picture in enumerate(samples)})


@pytest.mark.parametrize("parts, expected", [
    ([(ROOM, 40)], "indoor"),
    ([(ROOM, 20), (GLASS_FRONT, 20)], "indoor"),  # the garden behind a glass front is no outdoor capture
    ([(ROOM, 20), (OPEN_DOOR, 6), (ROOM, 20)], "indoor"),
    ([(ROOM, 30), (GARDEN, 2), (ROOM, 30)], "indoor"),  # a wrong single picture
    ([(GARDEN, 40)], "outdoor"),
    ([(SQUARE, 30), (SHELTER, 12), (SQUARE, 30)], "outdoor"),  # a shelter has a roof, but open sides
    ([(ROOM, 40), (GARDEN, 8), (ROOM, 40)], "both"),  # a walk on the lawn
    ([(SQUARE, 30), (LIVING, 30)], "both"),
    ([(ROOM, 20), (WALL, 10), (GARDEN, 20)], "both"),
])
def test_scene_of_a_capture(parts, expected):
    assert scene(*parts)["scene"] == expected


def test_reason_names_the_window_and_the_unclear_case():
    assert scene((GLASS_FRONT, 20))["reason"] == "window_view"
    assert detect.decide({"a": WALL}, fallback="indoor") | {"sides": {}} == {
        "scene": "indoor", "reason": "unclear", "samples": 1, "inside": 0, "outside": 0, "clear": 0, "sides": {}}


def test_a_short_visit_outside_counts_when_the_user_says_both():
    samples = {f"{index:02d}": GARDEN if index in (20, 21) else ROOM for index in range(60)}
    assert detect.decide(samples)["scene"] == "indoor"
    result = detect.decide(samples, wanted="both")
    assert result["scene"] == "both" and result["sides"]["20"] == "outdoor" and result["outside"] == 2
    long_visit = {f"{index:02d}": GARDEN if index >= 45 or index == 20 else ROOM for index in range(60)}
    assert detect.decide(long_visit, wanted="both")["sides"]["20"] == "indoor"  # one wrong picture beside a clear stay outside
    assert detect.decide({key: ROOM for key in samples}, wanted="both")["scene"] == "indoor"  # nothing outside at all


def test_unclear_pictures_follow_their_own_recording():
    phone = {f"IMG_{index:03d}.jpg": ROOM if index < 20 else WALL for index in range(40)}  # ends in front of a bare wall
    flight = {f"drone/DJI_{index:03d}.jpg": GARDEN for index in range(20)}
    sides = detect.decide({**phone, **flight})["sides"]
    assert {sides[key] for key in phone} == {"indoor"} and {sides[key] for key in flight} == {"outdoor"}


def test_an_automatic_decision_of_older_rules_is_made_again(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from samcloud.engine import pipeline

    names = [f"frame_{index:03d}.jpg" for index in range(12)]
    (tmp_path / "products").mkdir()
    (tmp_path / "products" / "image_list.txt").write_text("\n".join(names), encoding="utf-8")
    monkeypatch.setattr(detect, "_read_image", lambda path: 0)
    asked = []

    def look(command, **_kwargs):
        asked.append(command)
        detect.resolve_scene(tmp_path, "auto", tmp_path, names, evidence=lambda _: ROOM["image"])

    monkeypatch.setattr(pipeline, "run", look)

    def scene(choice="auto", refine=False):
        asked.clear()
        args = SimpleNamespace(class_set=choice, capture_type="camera", outdir=tmp_path / "products", images=tmp_path, panorama_workdir="",
                               refine_from_cache=refine)
        pipeline._use_scene(args, tmp_path)
        return args.class_set, len(asked)

    report = tmp_path / "reports" / detect.REPORT
    old = {"choice": "auto", "scene": "outdoor", "reason": "outdoor", "samples": 12}  # written before the rules had a version
    detect._write_json(report, old)
    assert scene(refine=True) == ("outdoor", 0)  # the cached scores belong to these classes
    assert scene() == ("indoor", 1)
    assert scene() == ("indoor", 0)
    assert scene("outdoor") == ("outdoor", 0) and scene("outdoor") == ("outdoor", 0)  # the choice of the user


def test_pictures_between_samples_follow_their_own_recording():
    frames = detect.group_frames([*(f"IMG_{index:03d}.jpg" for index in range(10)), *(f"drone/{index:03d}.jpg" for index in range(10))])
    sides = detect.camera_sides(frames, {"IMG_000.jpg": "indoor", "drone/002.jpg": "outdoor"})
    assert all(side == ("indoor" if name.startswith("IMG") else "outdoor") for name, side in sides.items())


def test_every_cube_face_gets_the_side_of_its_panorama():
    frames = detect.group_frames([f"{face}/{i}.jpg" for i in range(4) for face in ("up", "front", "right", "back", "left", "down")])
    sides = detect.camera_sides(frames, {"0.jpg": "indoor", "3.jpg": "outdoor"})
    assert len(sides) == 24 and sides["down/1.jpg"] == "indoor" and sides["up/2.jpg"] == "outdoor"


def test_the_choice_of_the_user_wins_and_a_later_step_keeps_the_decision(tmp_path, monkeypatch):
    names = [f"{i:03d}.jpg" for i in range(60)]
    monkeypatch.setattr(detect, "_read_image", lambda path: int(path.stem))
    evidence = lambda number: (ROOM if number < 30 else GARDEN)["image"]  # noqa: E731
    assert detect.resolve_scene(tmp_path, "auto", tmp_path, names, evidence=evidence) == "both"
    assert detect.read_camera_sides(tmp_path)["059.jpg"] == "outdoor"
    assert detect.resolve_scene(tmp_path, "auto", None, ()) == "both"
    assert detect.resolve_scene(tmp_path, "indoor", None, ()) == "indoor"
    assert detect.read_report(tmp_path)["reason"] == "chosen"
    assert detect.resolve_scene(tmp_path, "both", tmp_path, names, evidence=lambda number: ROOM["image"]) == "indoor"
    assert detect.read_report(tmp_path)["reason"] == "only_indoor"


def plane(x, y, z, step=0.05):
    grid = np.meshgrid(*(np.arange(*span, step) if isinstance(span, tuple) else [span] for span in (x, y, z)), indexing="ij")
    return np.column_stack([axis.ravel() for axis in grid])


def house():
    """A 6 x 5 m room with a window to a garden; walls 0.3 m thick. Returns points, codes and the true zone."""
    parts = [(plane((0, 6), (0, 5), 0.0), 102, 1), (plane((0, 6), (0, 5), 2.5), 101, 1),
             (plane((0, 6), 5.0, (0, 2.5)), 100, 1), (plane(0.0, (0, 5), (0, 2.5)), 100, 1), (plane(6.0, (0, 5), (0, 2.5)), 100, 1),
             (plane((-10, 16), (-10, -0.35), 0.0), 2, 2), (plane((2, 4), -8.0, (0, 2.0)), 5, 2)]
    for depth, zone, code in ((0.0, 1, 100), (-0.3, 2, 6)):
        wall = plane((0, 6), depth, (0, 2.5))
        pane = (wall[:, 0] > 2) & (wall[:, 0] < 4) & (wall[:, 2] > 0.9) & (wall[:, 2] < 2.1)
        parts.append((wall[~pane], code, zone))
    return (np.concatenate([p for p, _, _ in parts]), np.concatenate([np.full(len(p), code) for p, code, _ in parts]),
            np.concatenate([np.full(len(p), zone) for p, _, zone in parts]))


@pytest.mark.parametrize("units", [1.0, 0.4])
def test_points_belong_to_the_side_whose_cameras_see_them(units):
    xyz, codes, truth = house()
    cameras = np.array([[1, 2, 1.6], [3, 2.5, 1.6], [5, 2, 1.6], [0, -4, 1.6], [3, -4, 1.6], [6, -4, 1.6]], dtype=float)
    zone = zones.split_zones(xyz * units, codes, cameras * units, np.array([1, 1, 1, 2, 2, 2]), units)
    assert (zone == truth).mean() > 0.97
    garden = xyz[:, 1] < -7.9  # also seen from the room through the window
    assert (zone[garden & (codes == 5)] == 2).all()
    faces = zones.outer_faces(xyz * units, codes, truth, units)
    assert faces[codes == 6].mean() > 0.95 and not faces[codes != 6].any()


def test_specks_far_from_every_camera_inside_are_not_the_house():
    xyz, codes, _ = house()
    speck = plane((40, 42), (40, 42), 1.0)  # behind a hedge: no camera outside sees it, the nearest one stands inside
    hedge = plane(39.5, (35, 45), (-3, 6))
    points = np.concatenate([xyz, speck, hedge])
    kinds = np.concatenate([codes, np.full(len(speck), 1), np.full(len(hedge), 100)])
    cameras = np.array([[1, 2, 1.6], [3, 2.5, 1.6], [5, 2, 1.6], [0, -4, 1.6], [3, -4, 1.6], [6, -4, 1.6]], dtype=float)
    zone = zones.split_zones(points, kinds, cameras, np.array([1, 1, 1, 2, 2, 2]))
    assert (zone[len(xyz):] == 2).all()
    assert (zone[:len(xyz)][codes == 102] == 1).mean() > 0.97


def test_the_front_of_the_house_next_door_is_outside():
    """A row house: its neighbour's front runs on in the same plane, a camera at the window sees it from inside the opening."""
    xyz, codes, _ = house()
    front = plane((6.3, 14), 0.0, (0, 5))
    sill = plane((6.3, 14), (0, 0.3), 1.0)  # window sills, taken for floor
    points, kinds = np.concatenate([xyz, front, sill]), np.concatenate([codes, np.full(len(front), 100), np.full(len(sill), 102)])
    cameras = np.array([[1, 2, 1.6], [3, 2.5, 1.6], [5, 2, 1.6], [3, 0.1, 1.6], [6.5, 1.0, 1.6], [0, -40, 1.6]], dtype=float)
    zone = zones.split_zones(points, kinds, cameras, np.array([1, 1, 1, 1, 1, 2]))
    added = np.arange(len(points)) >= len(xyz)
    assert (zone[added & (points[:, 0] > 7.3)] == 2).all()
    assert (zone[:len(xyz)][np.isin(codes, (100, 101, 102))] == 1).mean() > 0.97


def test_a_strip_of_points_makes_no_room_of_an_island():
    """Unseen by every camera outside: a wall runs on from the house to a piece of ground taken for floor."""
    xyz, codes, _ = house()
    strip, island = plane((6.3, 14), 2.5, (0, 2.5)), plane((14, 16), (1.5, 3.5), 0.5)
    hedge = plane((6.3, 17), 1.0, (-3, 6))  # hides both from the camera outside
    points = np.concatenate([xyz, hedge, strip, island])
    kinds = np.concatenate([codes, np.full(len(hedge), 100), np.full(len(strip), 100), np.full(len(island), 102)])
    cameras = np.array([[1, 2, 1.6], [3, 2.5, 1.6], [5, 2, 1.6], [0, -40, 1.6]], dtype=float)
    zone = zones.split_zones(points, kinds, cameras, np.array([1, 1, 1, 2]))
    assert (zone[-len(island):] == 2).all()
    assert (zone[:len(xyz)][codes == 102] == 1).mean() > 0.97


def test_a_room_without_photographed_ceiling_keeps_all_its_walls():
    """Sparse pictures: no ceiling, no floor behind the bed, and pictures from the garden that look in through the window."""
    xyz, codes, truth = house()
    corner = (xyz[:, 0] > 3) & (xyz[:, 1] > 2)
    seen = (codes != 101) & ~((codes == 102) & corner)
    bed = plane((3.2, 5.8), (2.2, 4.8), 0.6)
    points = np.concatenate([xyz[seen], bed])
    kinds, sides = np.append(codes[seen], np.full(len(bed), 117)), np.append(truth[seen], np.ones(len(bed), dtype=int))
    cameras = np.array([[1, 1, 1.6], [2, 3.5, 1.6], [1, 4, 1.6], [2.5, -1, 1.6], [3, -1.2, 1.6], [3.5, -1, 1.6], [3, -4, 1.6]], dtype=float)
    zone = zones.split_zones(points, kinds, cameras, np.array([1, 1, 1, 2, 2, 2, 2]))
    assert (zone[(sides == 1) & np.isin(kinds, (100, 102, 117))] == 1).mean() > 0.999
    assert (zone[(sides == 2) & np.isin(kinds, (2, 5))] == 2).mean() > 0.97  # the garden stays outside


def test_joined_cloud_keeps_the_classes_of_both_sides(tmp_path, monkeypatch):
    from plyfile import PlyData

    from samcloud.classification.custom import cloud_classes, load_project_classes, write_project_classes
    from samcloud.engine.ply_io import write_classified_ply
    from samcloud.app.dxf_controller import dxf_unavailable_reason, project_point_source
    from samcloud.app.i18n import t
    from samcloud.engine.ply_io import read_vertex_array as zones_of
    from samcloud.scan_cad.project import OutdatedZones, interior_cloud, is_combined

    project = tmp_path / "mixed"
    folder = project / "products" / "classified"
    folder.mkdir(parents=True)
    write_project_classes(project, "indoor", None)
    (project / "project.samcloud.yml").write_text("settings:\n  classification: {class_set: indoor}\n", encoding="utf-8")
    xyz, codes, _ = house()
    table = load_project_classes(project)["las_codes"]
    ids = {side: np.array([table[side].index(code) if code in table[side] else 0 for code in codes], dtype=np.uint8) for side in ("indoor", "outdoor")}
    write_classified_ply(folder / "classified.ply", xyz, None, ids["indoor"])
    write_classified_ply(folder / "outside.ply", xyz, None, ids["outdoor"])
    cameras = np.array([[1, 2, 1.6], [3, 2.5, 1.6], [5, 2, 1.6], [0, -4, 1.6], [3, -4, 1.6], [6, -4, 1.6]], dtype=float)
    monkeypatch.setattr(zones, "_camera_zones", lambda *_: (cameras, np.array([1, 1, 1, 2, 2, 2])))
    counts = zones.join_zones(project, folder / "classified.ply", folder / "outside.ply", tmp_path, {}, 1.0)
    assert counts["indoor_points"] + counts["outdoor_points"] == pytest.approx(len(xyz), rel=0.01) and counts["outer_wall_points"] > 1000
    joined = PlyData.read(str(folder / "classified.ply"), mmap=False)["vertex"].data
    codes_now = np.asarray(cloud_classes(project)["las_codes"]["indoor"])[joined["scalar_class"]]
    assert {100, 101, 102} <= set(codes_now[joined["zone"] == 1]) and {2, 5, 6} <= set(codes_now[joined["zone"] == 2])
    assert is_combined(project) and interior_cloud(project).name == "interior.ply"
    from samcloud.dxf.las_source import iter_source_chunks

    inside = np.concatenate([part.classification for part in iter_source_chunks(interior_cloud(project), 100_000)])
    assert set(np.unique(inside)) <= {1, 100, 101, 102}
    # the classified cloud is turned or copied afterwards: the sides follow, the whole cloud never stands in for the inside
    rows = zones_of(folder / "classified.ply")
    moved = rows.copy()
    moved["z"] += 5.0
    zones._write_ply(folder / "classified.ply", moved)
    with pytest.raises(OutdatedZones):
        interior_cloud(project)
    assert project_point_source(project).name == "interior.ply"  # the job splits again before it reads
    before = len(inside)
    assert zones.refresh_zones(project) and not zones.refresh_zones(project)
    inside = np.concatenate([part.z for part in iter_source_chunks(interior_cloud(project), 100_000)])
    assert len(inside) == before and inside.min() == pytest.approx(5.0, abs=0.01)
    # classified again, stopped before the split: no side is known
    write_classified_ply(folder / "classified.ply", xyz, None, ids["indoor"])
    with pytest.raises(OutdatedZones):
        zones.refresh_zones(project)
    assert project_point_source(project) is None and dxf_unavailable_reason(project) == t("dxf_ui.unavailable.zones_outdated")
    zones.forget_zones(project)
    assert not is_combined(project) and interior_cloud(project) is None


def test_pipeline_settles_the_scene_before_the_model(tmp_path, monkeypatch):
    from samcloud.engine import pipeline

    commands = []

    def run(command, **_):
        commands.append(command)
        (tmp_path / "reports").mkdir()
        (tmp_path / "reports" / detect.REPORT).write_text(json.dumps({"choice": "auto", "scene": "both", "samples": 60}))

    monkeypatch.setattr(pipeline, "run", run)
    args = SimpleNamespace(class_set="auto", capture_type="camera")
    pipeline._use_scene(args, tmp_path, None, tmp_path, tmp_path / "list.txt")
    assert (args.class_set, args.combined, len(commands)) == ("indoor", True, 1)
    args = SimpleNamespace(class_set="outdoor", capture_type="camera")
    pipeline._use_scene(args, tmp_path, None, tmp_path, tmp_path / "list.txt")
    assert (args.class_set, args.combined, len(commands)) == ("outdoor", False, 1)


def test_a_white_ceiling_or_wall_taken_for_sky_is_inside():
    assert detect.frame_score(pano(sky_up=1.0, ceiling=(0.4,) * 4, room=(0.4,) * 4)) == -1
    white_wall = pano(sky_up=0.9, sky=(0.0, 0.0, 0.0, 0.97), ceiling=(0.12,) * 4, room=(0.6, 0.6, 0.5, 0.0))  # one side, measured in a flat
    assert detect.frame_score(white_wall) <= -detect.CLEAR
    assert detect.frame_score(pano(sky_up=1.0)) == 0  # nothing around confirms either


def test_a_flat_with_an_open_balcony_door_and_windows_stays_inside():
    """The view through glass and an open door is no outside, however long the camera stands before it."""
    around, room = (0.05, 0.15, 0.4, 0.4), (0.2, 0.3, 0.5, 0.5)  # little of the room beside the open door, much behind the camera
    for up in ({"ceiling_up": 0.9}, {"sky_up": 0.95}):  # a white ceiling is taken for sky
        for sky in ((0.3, 0.12, 0.0, 0.0), (0.3, 0.12, 0.08, 0.0)):  # the open door and a window, or windows on three sides
            door = pano(**up, sky=sky, ceiling=around, room=room)
            assert detect.frame_score(door) <= -detect.CLEAR
            assert scene((LIVING, 20), (door, 30), (LIVING, 10))["scene"] == scene((door, 60))["scene"] == "indoor"


@pytest.mark.parametrize("place", [BALCONY, TERRACE, pano(sky_up=0.7, sky=(0.2,) * 4)])  # the last: only the sky was recognised
@pytest.mark.parametrize("stay", [1, 4, 5, 12, 19])
def test_a_visit_to_the_balcony_belongs_to_the_flat(stay, place):
    result = scene((LIVING, 30), (place, stay), (LIVING, 30 - stay))
    assert result["scene"] == "indoor" and (stay < detect.MIN_STAY or result["reason"] == "balcony" and result["outside"] == stay)
    garden = scene((LIVING, 30), (SQUARE, stay), (LIVING, 30 - stay))  # the same time on the lawn
    assert garden["scene"] == ("indoor" if stay < detect.MIN_STAY else "both")
    samples = {f"{index:02d}": place if index >= 60 - stay else LIVING for index in range(60)}
    assert detect.decide(samples, wanted="both")["scene"] == "both"  # the user decides


def test_a_garden_beside_the_terrace_counts():
    assert scene((LIVING, 45), (TERRACE, 3), (SQUARE, 6), (LIVING, 10))["scene"] == "both"  # out over the terrace into the garden
    assert scene((LIVING, 20), (BALCONY, 7), (LIVING, 20), (SQUARE, 6), (LIVING, 10))["scene"] == "both"  # the balcony first, later around the house


def test_a_long_stay_outside_is_no_visit():
    assert scene((LIVING, 40), (BALCONY, 20))["scene"] == "both"


COVERED_TERRACE = pano(ceiling_up=0.8, sky=(0.08, 0.08, 0.08, 0.0), ceiling=(0.15,) * 4, open=(0.3, 0.3, 0.3, 0.1))
ARCADE = pano(ceiling_up=0.8, sky=(0.15, 0.0, 0.15, 0.0), ceiling=(0.2,) * 4, open=(0.2, 0.4, 0.2, 0.1))
CARPORT = pano(ceiling_up=0.8, sky=(0.1, 0.1, 0.1, 0.0), ceiling=(0.1,) * 4, open=(0.3, 0.3, 0.3, 0.0), room=(0.0, 0.0, 0.0, 0.1))


@pytest.mark.parametrize("parts, expected", [
    ([(pano(open=(0.8,) * 4), 60)], "outdoor"),  # a forest: no sky
    ([(pano(sky_up=0.08, sky=(0.02, 0.02, 0.0, 0.0), open=(0.6, 0.5, 0.4, 0.4)), 60)], "outdoor"),  # a yard under trees
    ([({"image": view(open=0.7, window=0.2)}, 60)], "outdoor"),  # a facade from near by
    ([(COVERED_TERRACE, 60)], "outdoor"),
    ([(ARCADE, 60)], "outdoor"),
    ([(LIVING, 30), (CARPORT, 30)], "both"),  # a house with a large open carport
])
def test_the_open_without_sky_is_not_inside(parts, expected):
    assert scene(*parts)["scene"] == expected


@pytest.mark.parametrize("roofed", [COVERED_TERRACE, ARCADE, CARPORT])
def test_a_roof_beside_the_sky_is_never_inside(roofed):
    bare = {face: {**seen, "open": 0.0} for face, seen in roofed.items()}  # not even the surroundings were recognised
    assert scene((bare, 60))["scene"] == "outdoor"


def around(up=None, **shares):
    """The same on all four sides."""
    return {"up": view(**(up or {"ceiling": 0.9})), **{face: view(**shares) for face in FACES}}


def phone(**shares):
    return {"image": view(**shares)}


# mean shares around the camera as SAM3 measured them in stored captures, and where the camera stood
MEASURED = [
    ("office", dict(ceiling=0.06, window=0.01, room=0.18), "indoor"),
    ("stairwell", dict(ceiling=0.01, room=0.58, terrace=0.12), "indoor"),
    ("flat", dict(ceiling=0.23, room=0.52), "indoor"),
    ("phone, room 1", dict(ceiling=0.06, room=0.78), "indoor"),
    ("phone, room 2", dict(room=0.78), "indoor"),
    ("phone, room 3", dict(room=0.12), "indoor"),
    ("playground 1", dict(sky=0.25, window=0.02, open=0.47, terrace=0.02), "outdoor"),
    ("playground 2", dict(sky=0.25, ceiling=0.02, window=0.02, room=0.01, open=0.31, terrace=0.01), "outdoor"),
    ("play house in the garden", dict(sky=0.08, ceiling=0.14, room=0.13, open=0.15, terrace=0.07), "outdoor"),
    ("balcony", dict(sky=0.28, sky_in_window=0.01, ceiling=0.06, window=0.09, open=0.24, terrace=0.08), "outdoor"),
    ("covered terrace", dict(sky=0.07, ceiling=0.05, window=0.08, room=0.04, open=0.07, terrace=0.31), "outdoor"),
    ("terrace", dict(sky=0.38, ceiling=0.03, window=0.03, open=0.29, terrace=0.05), "outdoor"),
    ("garden 1", dict(sky=0.35, ceiling=0.01, window=0.01, open=0.41, terrace=0.01), "outdoor"),
    ("garden 2", dict(sky=0.17, open=0.42), "outdoor"),
    ("forecourt", dict(sky=0.19, ceiling=0.01, window=0.03, open=0.32, terrace=0.13), "outdoor"),
    ("around the house 1", dict(sky=0.14, window=0.03, open=0.39), "outdoor"),
    ("around the house 2", dict(sky=0.09, window=0.05, room=0.05, open=0.17), "outdoor"),
    ("around the house 3", dict(sky=0.06, ceiling=0.01, window=0.02, open=0.30), "outdoor"),
    ("around the house 4", dict(sky=0.09, window=0.07, open=0.19), "outdoor"),
    ("arcade", dict(sky=0.06, ceiling=0.18, window=0.15, open=0.23), "outdoor"),
    ("car park", dict(sky=0.20, window=0.12, open=0.38), "outdoor"),
]


@pytest.mark.parametrize("shares, expected", [case[1:] for case in MEASURED], ids=[case[0] for case in MEASURED])
def test_measured_places(shares, expected):
    assert scene((phone(**shares), 60))["scene"] == expected


# what SAM3 may miss or mistake, near the measured shares: (case, pictures, expected)
MISTAKEN = [
    ("cellar, walls not recognised", [(around(ceiling=0.3, room=0.06), 60)], "indoor"),
    ("garage, floor taken for a road", [(around(ceiling=0.3, room=0.05, open=0.3, land=0.3), 60)], "indoor"),
    ("low garage, floor taken for a road", [(around(ceiling=0.1, room=0.05, open=0.3, land=0.3), 60)], "indoor"),
    ("garage, only the ceiling", [(around(ceiling=0.4, room=0.02, open=0.02), 60)], "indoor"),
    ("hall, beams and concrete", [(around(ceiling=0.35, room=0.08), 60)], "indoor"),
    ("stairwell, hardly a ceiling", [(around({"ceiling": 0.02}, ceiling=0.02, room=0.6), 60)], "indoor"),
    ("wooden ceiling not recognised", [(around({}, room=0.6), 60)], "indoor"),
    ("winter garden", [(around({"ceiling": 0.02}, ceiling=0.02, room=0.3, window=0.5, sky_in_window=0.3), 60)], "indoor"),
    ("winter garden, glass not recognised", [(around({"ceiling": 0.1, "sky": 0.7}, sky=0.2, ceiling=0.05, room=0.15, open=0.3), 60)], "indoor"),
    ("flat and such a winter garden", [(LIVING, 40), (around({"ceiling": 0.1, "sky": 0.7}, sky=0.2, ceiling=0.05, room=0.15, open=0.3), 20)], "indoor"),
    ("room with plants", [(around(ceiling=0.15, room=0.35, open=0.2), 60)], "indoor"),
    ("room full of plants", [(around(ceiling=0.15, room=0.2, open=0.3), 60)], "indoor"),
    ("white walls taken for sky", [(around({"ceiling": 0.5, "sky": 0.3}, sky=0.15, ceiling=0.1, room=0.3), 60)], "indoor"),
    ("phone, no ceiling", [(phone(room=0.7), 60)], "indoor"),
    ("phone, a ceiling in few", [(phone(room=0.7), 57), (phone(ceiling=0.2, room=0.5), 3)], "indoor"),
    ("nothing recognised", [(WALL, 60)], "indoor"),
    ("flat and cellar", [(LIVING, 40), (around(ceiling=0.3, room=0.05, open=0.3, land=0.3), 20)], "indoor"),
    ("terrace, floor and sofa taken for a room", [(around(sky=0.05, ceiling=0.15, room=0.4, open=0.15, terrace=0.2), 60)], "outdoor"),
    ("terrace, little view", [(around(sky=0.05, ceiling=0.15, room=0.3, open=0.05, terrace=0.25), 60)], "outdoor"),
    ("phone on such a terrace", [(phone(sky=0.05, ceiling=0.15, room=0.4, open=0.15, terrace=0.2), 60)], "outdoor"),
    ("arcade, walls taken for a room", [(around(sky=0.05, ceiling=0.2, room=0.45, open=0.1), 60)], "outdoor"),
    ("yard, stone floor", [(around({"sky": 0.9}, sky=0.15, room=0.15, open=0.2), 60)], "outdoor"),
    ("yard, paving taken for a floor", [(around({"sky": 0.9}, sky=0.1, room=0.35, open=0.1), 60)], "outdoor"),
    ("yard, one ceiling", [(around({"sky": 0.9}, sky=0.1, room=0.35, open=0.1), 59), (around({}, sky=0.1, ceiling=0.03, room=0.35, open=0.1), 1)], "outdoor"),
    ("phone in the yard, one ceiling", [(phone(sky=0.1, room=0.35, open=0.1), 59), (phone(sky=0.1, ceiling=0.03, room=0.35, open=0.1), 1)], "outdoor"),
    ("flat and garden", [(LIVING, 30), (around({"sky": 0.9}, sky=0.3, open=0.45), 30)], "both"),
    ("cellar and garden", [(around(ceiling=0.3, room=0.06), 30), (around({"sky": 0.9}, sky=0.3, open=0.45), 30)], "both"),
    ("phone, no ceiling, and garden", [(phone(room=0.7), 30), (phone(sky=0.1, open=0.8), 30)], "both"),
]


@pytest.mark.parametrize("parts, expected", [case[1:] for case in MISTAKEN], ids=[case[0] for case in MISTAKEN])
def test_places_with_mistaken_parts(parts, expected):
    assert scene(*parts)["scene"] == expected


@pytest.mark.parametrize("room", [phone(room=0.7), phone(sky=0.1, room=0.35, open=0.1), LIVING])
def test_the_choice_both_keeps_both(room):
    for inside, outside in ((30, 30), (57, 3), (3, 57)):
        samples = [room] * inside + [GARDEN] * outside
        result = detect.decide({f"{index:02d}": views for index, views in enumerate(samples)}, wanted="both")
        assert (result["scene"], result["inside"], result["outside"]) == ("both", inside, outside)


def test_shares_of_a_picture():
    import numpy

    def mask(rows, columns=slice(None)):
        found = numpy.zeros((60, 60), dtype=bool)
        found[rows, columns] = True
        return found

    nothing = mask(slice(0))
    found = {**dict.fromkeys(detect.SceneEvidence.PROMPTS, nothing), "sky": mask(slice(0, 30)), "window": mask(slice(None), slice(0, 30)),
             "land": mask(slice(30, 60)), "trees": mask(slice(20, 40)), "railing": mask(slice(0, 30)), "terrace": mask(slice(15, 45))}
    shares = detect.view_shares(found)
    assert shares["sky"] == shares["sky_in_window"] == 0.25 and shares["terrace"] == 0.375 and shares["open"] == 0.25 and shares["land"] == round(20 / 120, 3) and shares["room"] == 0
    both = detect.view_shares({**dict.fromkeys(found, nothing), "wall": mask(slice(0, 30)), "facade": mask(slice(0, 40))})
    assert both["room"] == 0 and both["open"] == round(10 / 60, 3)  # taken for both: tells nothing


def test_an_automatic_drone_capture_is_outside_without_a_look(tmp_path, monkeypatch):
    from samcloud.engine import pipeline

    monkeypatch.setattr(detect, "DroneEvidence", lambda: pytest.fail("no picture is looked at"))
    monkeypatch.setattr(pipeline, "run", lambda *_, **__: pytest.fail("no process is started"))
    room = {"image": {"room": 0.45, "open": 0.15}}
    assert detect.decide({str(index): room for index in range(60)}, "outdoor")["scene"] == "outdoor"
    args = SimpleNamespace(class_set="auto", capture_type="drone_gps", outdir=str(tmp_path / "products"), images=str(tmp_path), panorama_workdir=None, refine_from_cache=False)
    for images in (tmp_path, None):  # a new capture, and a later step
        args.class_set = "auto"
        pipeline._use_scene(args, tmp_path, None, images, tmp_path / "list.txt")
        assert (args.class_set, args.combined) == ("outdoor", False) and detect.read_report(tmp_path)["reason"] == "drone" and detect.is_current(tmp_path)


def test_rooms_in_a_drone_capture_count_when_the_user_says_both(tmp_path, monkeypatch):
    names = [f"{index:03d}.jpg" for index in range(60)]
    monkeypatch.setattr(detect, "_read_image", lambda path: int(path.stem))
    flight, room = {"room": 0.0, "open": 0.8}, {"room": 0.45, "open": 0.15}  # with a window
    facade = {"room": 0.35, "open": 0.4}  # close to a wall: parts of it look like a room
    monkeypatch.setattr(detect, "DroneEvidence", lambda: lambda number: views[number])

    def found(*parts):
        views[:] = [picture for picture, count in parts for _ in range(count)]
        return detect.detect(tmp_path, names, fallback="outdoor", wanted="both")

    views = []
    report, sides = found((flight, 45), (room, 15))
    assert report["scene"] == "both" and sides["010.jpg"] == "outdoor" and sides["050.jpg"] == "indoor"
    assert found((flight, 60))[0]["scene"] == "outdoor"
    assert found((flight, 30), (facade, 30))[0]["scene"] == "outdoor"
    monkeypatch.setattr(detect, "DroneEvidence", lambda: pytest.fail("no picture is looked at"))
    assert detect.detect(tmp_path, names, fallback="outdoor")[0]["scene"] == "outdoor"  # automatic


@pytest.mark.parametrize("scene_found, said", [("outdoor", False), ("indoor", True), ("both", True)])
def test_flurseg_note_follows_the_settled_scene(tmp_path, monkeypatch, capsys, scene_found, said):
    from samcloud.engine import pipeline

    monkeypatch.setattr(detect, "resolve_scene", lambda *_: scene_found)
    monkeypatch.setattr(pipeline, "run", lambda *_, **__: None)
    args = SimpleNamespace(class_set="auto", capture_type="camera", classification_engine="flurseg")
    pipeline._use_scene(args, tmp_path, None, tmp_path, tmp_path / "list.txt")
    assert ("FlurSeg is outdoor only" in capsys.readouterr().out) is said


def test_reclassifying_after_a_changed_setting_looks_at_the_pictures(tmp_path, monkeypatch):
    from samcloud.engine import pipeline

    (tmp_path / "products").mkdir()
    (tmp_path / "products" / "image_list.txt").write_text("a.jpg")
    detect.resolve_scene(tmp_path, "indoor", None, ())
    commands = []

    def run(command, **_):
        commands.append(command)
        (tmp_path / "reports" / detect.REPORT).write_text(json.dumps({"scene": "both", "samples": 60, "rules": detect.RULES_VERSION}))

    monkeypatch.setattr(pipeline, "run", run)
    for _ in range(2):  # the second time the decision is known
        args = SimpleNamespace(class_set="both", capture_type="camera", outdir=str(tmp_path / "products"), images=str(tmp_path), panorama_workdir=None, refine_from_cache=False)
        pipeline._use_scene(args, tmp_path)
        assert args.combined and len(commands) == 1


def plan(name="EG", floor=0.0, units=1.0):
    room = SimpleNamespace(polygon={"exterior": [[x * units, y * units] for x, y in ((0, 1), (4, 1), (4, 5), (0, 5))]})
    return SimpleNamespace(level_name=name, floor_z=floor * units, units_per_metre=units, rooms=[room],
                           frame={"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()})


def test_ground_storey_is_entered_from_the_terrain():
    from samcloud.scan_cad.drawing import ground_storey

    plans = [plan("UG", -2.8), plan("EG", 0.2), plan("1OG", 3.0)]
    assert ground_storey(plans, 0.0).level_name == "EG"
    assert ground_storey(plans, 50.0).level_name == "1OG"


@pytest.mark.parametrize("units", [1.0, 2.0])
def test_both_drawings_show_house_and_surroundings_once(tmp_path, monkeypatch, units):
    import ezdxf
    from shapely.geometry import Polygon as ShapelyPolygon

    from samcloud.bim import building_export
    from samcloud.scan_cad import drawing, outdoor

    project = tmp_path / "mixed"
    folders = [project / "products" / "dxf" / "export", outdoor.site_project(project) / "products" / "dxf" / "export"]
    for folder, name, layers in zip(folders, ("mixed_EG_clean.dxf", "outdoor_Site_clean.dxf"), (("A-WALL", "A-FURN"), ("S-FENC", "S-TOPO-TIN"))):
        folder.mkdir(parents=True)
        document = ezdxf.new()
        for layer in layers:
            document.layers.add(layer)
            document.modelspace().add_line((0, 0), (4, 0), dxfattribs={"layer": layer})
        document.saveas(folder / name)
    monkeypatch.setattr(building_export, "level_plan_models", lambda _: [plan(units=units)])
    site_file = folders[1] / "outdoor_Site_clean.dxf"
    document = ezdxf.readfile(site_file)
    document.appids.add("SAMCLOUD")
    for key in ("front-roof", "neighbour"):  # the model leaves out "front"
        document.modelspace().add_line((8, 0), (9, 0), dxfattribs={"layer": "S-BLDG-ROOF"}).set_xdata("SAMCLOUD", [(1000, key), (1000, "IfcRoof")])
    document.saveas(site_file)
    monkeypatch.setattr(outdoor, "shown_site", lambda *_: ({"front"}, ShapelyPolygon(), np.empty((0, 3, 3))))
    monkeypatch.setattr(outdoor, "has_site", lambda *_: True)
    monkeypatch.setattr(drawing, "_terrain", lambda _: 0.0)
    for _ in range(2):  # drawing again must not add the surroundings twice
        site = ezdxf.readfile(drawing.write_site_drawings(project)).modelspace()
        storey = ezdxf.readfile(folders[0] / "mixed_EG_clean.dxf").modelspace()
        assert sorted(line.dxf.layer for line in site) == ["A-WALL", "S-BLDG-ROOF", "S-FENC", "S-TOPO-TIN"]
        assert sorted(line.dxf.layer for line in storey) == ["A-FURN", "A-WALL", "S-FENC"]
        assert next(line for line in storey if line.dxf.layer == "S-FENC").dxf.end.x == pytest.approx(4 * units)


def test_surroundings_never_cover_the_ground_floor_plan():
    import ezdxf
    from shapely.geometry import Polygon, box

    from samcloud.scan_cad import drawing

    document = ezdxf.new()
    space = document.modelspace()
    for name in ("S-FENC", "S-TREE", "S-TREE-TEXT", "S-TOPO-TIN"):
        document.layers.add(name, color=30)
    symbol = document.blocks.new("TREE")
    symbol.add_circle((0, 0), 2)
    space.add_blockref("TREE", (11, 5), dxfattribs={"layer": "S-TREE"})  # its crown reaches over the house
    space.add_line((-5, 5), (15, 5), dxfattribs={"layer": "S-FENC", "true_color": 0x8B4513})  # through the house
    space.add_line((-40, 6), (-12, 6), dxfattribs={"layer": "S-FENC"})  # beyond the acute corner
    space.add_line((-5, 12), (100, 12), dxfattribs={"layer": "S-FENC"})  # leaves the neighbourhood of the house
    space.add_text("Baum", height=0.2, dxfattribs={"layer": "S-TREE-TEXT"}).set_placement((5, 5))
    space.add_text("Baum", height=0.2, dxfattribs={"layer": "S-TREE-TEXT"}).set_placement((12, 12))
    space.add_line((0, 12), (1, 12), dxfattribs={"layer": "S-TOPO-TIN"})
    house = box(0, 0, 10, 10).union(Polygon([(4, 0), (5, -0.5), (6, 0)]).buffer(0)).union(Polygon([(-1, 5), (0, 4.9), (0, 5.1)]))  # with an acute corner
    drawing._around_the_house(document, house)

    from ezdxf import path
    from shapely.geometry import LineString

    assert len(space.query("TEXT")) == 1 and not space.query('*[layer=="S-TOPO-TIN"]') and space.query('*[layer=="S-TREE"]')
    curves = [LineString([(p.x, p.y) for p in path.make_path(e).flattening(0.02)]) for e in space if e.dxftype() != "TEXT"]
    assert all(curve.intersection(house.buffer(-1e-6)).is_empty for curve in curves)
    assert min(curve.bounds[0] for curve in curves) >= -1 - drawing.SURROUNDINGS_M - 1e-6
    assert max(curve.bounds[2] for curve in curves) <= 10 + drawing.SURROUNDINGS_M + 1e-6
    assert sum(curve.length for curve in curves if curve.bounds[1] == curve.bounds[3] == 5) == pytest.approx(2 * drawing.SURROUNDINGS_M)  # both sides stay
    assert document.layers.get("S-FENC").color == drawing.QUIET_COLOUR
    assert all(entity.dxf.color == 256 and not entity.dxf.hasattr("true_color") for entity in space)


@pytest.mark.parametrize("reaches", [42, 39])
def test_the_ground_reaches_the_house_and_far_scraps_go(reaches):
    """A strip beside the house was hidden, and through a gap a little ground far away was seen with a tree on it."""
    from shapely.geometry import Point, Polygon, box

    from samcloud.scan_cad.outdoor import _site_ground

    def ground(key, x0, y0, x1, y1):
        corners = [(x, y, 0.1 * x) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        return SimpleNamespace(id=key, kind="terrain", building_id=None, params=SimpleNamespace(vertices=corners, triangles=[(0, 1, 2), (0, 2, 3)]))

    def tree(key, x, y):
        return SimpleNamespace(id=key, kind="tree", building_id=None, params=SimpleNamespace(trunk_xy=(x, y)))

    house = box(11.5, 0, 20, 10)  # 1.5 m beside the ground
    elements = [ground("garden", -20, -5, 10, 15), ground("scrap", 40, 0, 44, 4), tree("near", 0, 0), tree("far", 42, 2)]
    area, vertices, triangles, alone = _site_ground(SimpleNamespace(elements={item.id: item for item in elements}), house)
    assert alone == {"far"} and area.covers(Point(0, 0)) and not area.intersects(Point(42, 2))
    strip = [Polygon(vertices[triangle][:, :2]) for triangle in triangles]
    assert sum(part.area for part in strip) == pytest.approx(1.5 * 10, abs=2.0) and all(part.intersection(house).area < 0.02 for part in strip)
    assert np.abs(vertices[:, 2] - 1.0).max() < 0.3  # as high as the ground beside it
    assert _site_ground(SimpleNamespace(elements={}), house)[0].is_empty

    path = ground("path", -40, 0, -20, 0.8)  # narrow, but it leads to nothing that is left out
    thread = ground("thread", 5, 14.9, reaches, 15.1)  # a sliver of the terrain mesh reaches to the scrap: it goes with it
    elements[1] = ground("scrap", 40, 12, 44, 16)
    elements[3] = tree("far", 42, 14)
    corners = [(x, y, z) for x in (-10, 0) for y in (15, 25) for z in (0, 6)]  # a neighbour: the terrain has a hole there with a narrow rim
    neighbour = SimpleNamespace(id="neighbour", kind="building", building_id=None, params=SimpleNamespace(vertices=corners))
    rim = [ground("side", -10.6, 15, -10, 25), ground("behind", -10.6, 25, 0, 26.5)]
    area, _, _, alone = _site_ground(SimpleNamespace(elements={item.id: item for item in [*elements, path, thread, neighbour, *rim]}), house)
    assert alone == {"far"} and not area.intersects(box(13, 11, 50, 20)) and area.covers(Point(-39, 0.4)) and area.covers(Point(-5, 26))


@pytest.mark.parametrize("bottom, over_house, floats", [(0.0, False, False), (6.0, False, True), (6.0, True, False)])
def test_a_strip_in_the_air_is_no_fence(bottom, over_house, floats):
    from shapely.geometry import box

    from samcloud.scan_cad.outdoor import _floats

    terrain = np.array([[x, y, 0.0] for x in range(-20, 21) for y in range(-20, 21)], dtype=float)
    y = 9.8 if over_house else -8.0
    fence = SimpleNamespace(params=SimpleNamespace(axis=[(0, y, bottom + 1), (8, y, bottom + 1)], height=1.0, bottom_z=[bottom, bottom]))
    assert _floats(fence, terrain, box(0, 0, 10, 10)) is floats
    wall = SimpleNamespace(params=SimpleNamespace(axis=[(0, y), (8, y)], footprint=None, base_z=bottom, top_z=bottom + 1))
    assert _floats(wall, terrain, box(0, 0, 10, 10)) is floats


@pytest.mark.parametrize("scanned", [True, False])
def test_a_scan_keeps_what_it_measured_in_the_air_and_on_far_ground(scanned):
    """The railing of a footbridge 4 m above the road, and a wall whose yard is hidden from the scanner: both were measured."""
    from shapely.geometry import Point, box

    from samcloud.scan_cad.outdoor import _site_ground, _sorted_out

    def ground(key, x0, y0, x1, y1):
        corners = [(x, y, 0.0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        return SimpleNamespace(id=key, kind="terrain", building_id=None, params=SimpleNamespace(vertices=corners, triangles=[(0, 1, 2), (0, 2, 3)]))

    def fence(key, x, bottom):
        return SimpleNamespace(id=key, kind="fence", building_id=None, params=SimpleNamespace(
            axis=[(x, -3, bottom + 1), (x + 4, -3, bottom + 1)], height=1.0, bottom_z=[bottom, bottom]))

    elements = [ground("road", -20, -5, 10, 15), ground("yard", 40, -4, 44, 0), fence("garden", 0, 0.0), fence("bridge", 0, 4.4), fence("wall", 40, 0.0)]
    outdoor, house = SimpleNamespace(elements={item.id: item for item in elements}), box(11.5, 0, 20, 10)
    area, _, _, alone = _site_ground(outdoor, house, scanned)
    assert area.intersects(Point(42, -2)) is scanned and alone == (set() if scanned else {"wall"})
    from samcloud.scan_cad.outdoor import _floats

    terrain = np.array([[x, y, 0.0] for x in range(-20, 11) for y in range(-5, 16)], dtype=float)
    assert _floats(elements[3], terrain, box(11.5, 0, 20, 10)) and not _floats(elements[2], terrain, box(11.5, 0, 20, 10))
    from samcloud.bim.core.model import TerrainElement

    mesh = TerrainElement.model_construct(id="mesh", kind="terrain", building_id=None, params=SimpleNamespace(vertices=terrain.tolist(), triangles=[]))
    outdoor.elements["mesh"] = mesh
    assert _sorted_out(outdoor, house, scanned)[1] == (set() if scanned else {"bridge"})


@pytest.mark.parametrize("size, height, place, front", [
    ((10, 9), 9.0, (20, 0), False), ((3, 6), 2.6, (20, 0), False),  # a house, a garage
    ((3, 12), 9.0, (20, 0), True), ((8, 8), 7.0, (-1, 0), True), ((8, 8), 7.0, (9.5, 0), False)])  # a front, the own house, a wall-to-wall neighbour
def test_a_front_seen_from_the_street_is_no_building(size, height, place, front):
    from shapely.geometry import box

    from samcloud.scan_cad.outdoor import _only_a_front

    corners = [(place[0] + x * size[0], place[1] + y * size[1], z * height) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    assert _only_a_front(SimpleNamespace(params=SimpleNamespace(vertices=corners)), box(0, 0, 10, 10)) is front


def roofed_house(top=6.0, slope=0.7, seen=1.0):
    """Points of a gable roof over 10 x 8 m, ridge along x; only the first ``seen`` of its length was captured."""
    x, y = np.meshgrid(np.arange(-0.5, -0.5 + 11 * seen, 0.05), np.arange(-0.5, 8.5, 0.05))
    x, y = x.ravel(), y.ravel()
    noise = np.random.default_rng(0).normal(0, 0.01, len(x))
    return np.column_stack([x, y, top + slope * (4.5 - np.abs(y - 4.0)) + noise])


def test_the_own_roof_is_measured_and_never_invented():
    from shapely.geometry import box

    from samcloud.scan_cad.own_roof import build_own_roof

    storeys = [(box(0.3, 0.3, 9.7, 7.7), 0.0), (box(0.3, 0.3, 9.7, 7.7), 3.0)]
    whole = roofed_house()
    roof, reason = build_own_roof(whole, np.full(len(whole), 6), storeys, 0.0)
    assert reason == "" and type(roof).model_validate(roof.model_dump(mode="json")) and set(roof.params.face_roles) == {2} and len(roof.params.roof_slabs) == 2
    corners = np.asarray(roof.params.vertices)
    assert corners[:, 2].max() == pytest.approx(6.0 + 0.7 * 4.5, abs=0.15) and corners[:, 2].min() > 5.5  # no walls, no base

    part = roofed_house(seen=0.4)
    assert build_own_roof(part, np.full(len(part), 6), storeys, 0.0)[0] is None
    assert build_own_roof(whole, np.full(len(whole), 5), storeys, 0.0)[0] is None  # a tree over the house
    balcony = np.column_stack([whole[:, :2], np.full(len(whole), 4.1)])  # tables and railings of a roof terrace
    assert build_own_roof(balcony, np.full(len(balcony), 6), storeys, 0.0)[0] is None
    assert build_own_roof(whole[:0], np.zeros(0, int), storeys, 0.0)[0] is None


@pytest.mark.parametrize("sloped_to, wanted", [(None, True), (2.0, True), (10.0, False)])
def test_the_house_gets_one_roof_in_the_model(tmp_path, monkeypatch, sloped_to, wanted):
    """The measured roof joins the building of the storeys; sloped ceilings of the storeys already are its roof."""
    from shapely.geometry import box

    from samcloud.bim.core.model import BuildingElement
    from samcloud.scan_cad import outdoor
    from samcloud.scan_cad.own_roof import build_own_roof
    from samcloud.scan_cad.project import clouds_dir

    points = roofed_house()
    roof, _ = build_own_roof(points, np.full(len(points), 6), [(box(0.3, 0.3, 9.7, 7.7), 3.0)], 0.0)
    clouds_dir(tmp_path).mkdir(parents=True)
    monkeypatch.setattr("samcloud.scan_cad.own_roof.build_own_roof", lambda *_: (roof, ""))
    outdoor._write_own_roof(tmp_path, points, np.full(len(points), 6), [plan()], 0.0)
    scene = SimpleNamespace(buildings={"house": object()}, elements={}, storeys={})
    scene.add = lambda element: scene.elements.update({element.id: element})
    if sloped_to:  # a dormer or the whole attic
        from samcloud.bim.core.model import CeilingElement

        outline = [(0, 0), (sloped_to, 0), (sloped_to, 8), (0, 8)]
        scene.elements["c"] = CeilingElement.model_construct(id="c", params=SimpleNamespace(plane_normal=(0.0, 0.5, 0.87), outline=outline))
    assert outdoor._add_own_roof(scene, tmp_path, box(0, 0, 10, 8)) is wanted
    roofs = [element for element in scene.elements.values() if isinstance(element, BuildingElement)]
    assert [element.id for element in roofs] == (["house"] if wanted else [])
    assert outdoor.own_roof(tmp_path / "other") is None


def test_the_outer_walls_reach_up_to_the_measured_roof():
    from shapely.geometry import box

    from samcloud.scan_cad.own_roof import build_own_roof, walls_to_the_roof

    points = roofed_house()
    upper, lower = box(0, 0, 10, 8), box(0, 0, 14, 8)  # the lower storey reaches further than the roof
    roof, _ = build_own_roof(points, np.full(len(points), 6), [(upper, 3.0)], 0.0)

    def wall(x0, y0, x1, y1, top=5.5):
        return np.array([x0, y0], float), np.array([x1, y1], float), 0.3, top

    outer = [wall(0, 0.05, 10, 0.05), wall(0, 7.95, 10, 7.95), wall(0.05, 0.2, 0.05, 7.8), wall(9.95, 0.2, 9.95, 7.8)]
    others = [wall(5, 0.2, 5, 7.8), wall(0, 0.05, 14, 0.05, 2.6), wall(13.95, 0.2, 13.95, 7.8, 2.6)]  # between two rooms; of the lower storey
    storeys = [(lower, 0.0), (upper, 3.0)]
    closed = walls_to_the_roof(roof, [*outer, *others], storeys)
    assert closed.params.roof_slabs == roof.params.roof_slabs and type(closed).model_validate(closed.model_dump(mode="json"))
    added = np.asarray(closed.params.vertices)[np.asarray([t for t, role in zip(closed.params.triangles, closed.params.face_roles) if role == 1])]
    assert added[:, :, 2].min() == pytest.approx(5.5) and added[:, :, 2].max() == pytest.approx(9.1, abs=0.15)  # from the wall top to the ridge
    assert not ((added[:, :, 0] > 1) & (added[:, :, 0] < 9) & (added[:, :, 1] > 1) & (added[:, :, 1] < 7)).any()
    volume = abs(np.einsum("ij,ij->i", added[:, 0], np.cross(added[:, 1], added[:, 2])).sum()) / 6
    eaves = 2 * 10 * 0.3 * (6.33 - 5.5)  # 0.7 x 0.55 m above the edge of the roof at 5.95 m
    gables = 2 * 7.6 * 0.3 * (7.8 - 5.5)
    assert volume == pytest.approx(eaves + gables, rel=0.08)
    high = [(*item[:3], 9.5) for item in outer]
    assert walls_to_the_roof(roof, high, storeys).params.triangles == roof.params.triangles  # nothing missing


def test_failed_outside_keeps_the_storeys_and_is_reported(tmp_path, monkeypatch):
    from samcloud.bim import building_export
    from samcloud.engine import auto_dxf
    from samcloud.scan_cad import outdoor, project as scan_project

    assert auto_dxf._outside(tmp_path, {}) is None
    monkeypatch.setattr(scan_project, "is_combined", lambda _: True)
    monkeypatch.setattr(building_export, "level_plan_models", lambda _: [plan()])
    monkeypatch.setattr(outdoor, "write_site_project", lambda *_: tmp_path)

    def broken(*_, **__):
        raise RuntimeError("no terrain")

    monkeypatch.setattr(outdoor, "run_site", broken)
    monkeypatch.setattr(building_export, "export_building_ifc", lambda _: {"written": True})
    result = auto_dxf._outside(tmp_path, {})
    assert result["status"] == "failed" and "no terrain" in result["reason"]
    assert "no terrain" in scan_project.site_problem(tmp_path)


@pytest.fixture
def mixed(tmp_path, monkeypatch):
    """A combined project with one storey and the result of an outdoor chain that is only pretended."""
    import subprocess

    from samcloud.bim import building_export
    from samcloud.engine.ply_io import write_classified_ply
    from samcloud.scan_cad import outdoor
    from samcloud.scan_cad.project import clouds_dir

    project = tmp_path / "mixed"
    clouds_dir(project).mkdir(parents=True)
    zones._write_manifest(clouds_dir(project) / "clouds.json", {"interior": "interior.ply"})

    def garden(size):
        points = plane((0, size), (0, size), 0.0)
        write_classified_ply(clouds_dir(project) / "outdoor.ply", points, np.zeros((len(points), 3), np.uint8), np.full(len(points), 2, np.uint8))

    steps = {"scene": {"status": "done"}, "export": {"status": "done"}}
    site = outdoor.site_project(project) / "products" / "environment"

    def chain(command, **__):
        commands.append(command)
        if steps["scene"]["status"] == "crashed":
            return SimpleNamespace(returncode=3)
        (site / "cache").mkdir(parents=True, exist_ok=True)
        (site / "cache" / "scene.pkl").write_bytes(b"scene")
        (site / "state.json").write_text(json.dumps({"steps": steps}))
        runs.append(1)
        return SimpleNamespace(returncode=0)

    room = SimpleNamespace(polygon={"exterior": [(0, 0), (4, 0), (4, 4), (0, 4)]})
    plans = [SimpleNamespace(**{**vars(plan()), "rooms": [room]})]
    written, runs, commands = [], [], []
    monkeypatch.setattr(subprocess, "run", chain)
    monkeypatch.setattr(building_export, "level_plan_models", lambda _: plans)
    monkeypatch.setattr(building_export, "export_building_ifc", lambda _: written.append("ifc") or {"written": True})
    monkeypatch.setattr("samcloud.scan_cad.drawing.write_site_drawings", lambda _: written.append("dxf"))
    monkeypatch.setattr("samcloud.dxf.ai_review.run_override", lambda *_: False)
    garden(20)
    return SimpleNamespace(project=project, garden=garden, steps=steps, plans=plans, written=written, runs=runs, room=room, commands=commands)


def test_an_outside_of_an_earlier_run_is_not_used(mixed):
    from samcloud.scan_cad import outdoor

    assert outdoor.build_site(mixed.project)["status"] == "completed" and outdoor.has_site(mixed.project, mixed.plans)
    turned = SimpleNamespace(**{**vars(mixed.plans[0]), "frame": {**mixed.plans[0].frame, "origin": [1, 0, 0]}})
    assert not outdoor.has_site(mixed.project, [turned])
    mixed.garden(2)  # the next run shows nearly nothing outside
    assert not outdoor.has_site(mixed.project)
    result = outdoor.build_site(mixed.project)
    assert (result["status"], result["reason"]) == ("completed", "too few points outside")
    assert (outdoor.site_project(mixed.project) / "products" / "environment" / "cache" / "scene.pkl").is_file()
    assert not outdoor.has_site(mixed.project) and mixed.written == ["ifc", "dxf"] * 2


def test_a_scan_made_before_the_state_was_written_keeps_its_outside(mixed):
    from samcloud.scan_cad import outdoor

    outdoor.build_site(mixed.project)
    zones._write_manifest(mixed.project / "products" / "scan_cad" / "clouds.json", {})
    zones._write_manifest(mixed.project / "products" / "scan_cad" / "site_state.json", {})
    assert not outdoor.has_site(mixed.project)
    (mixed.project / "products" / "scan_views.json").write_text("{}")
    assert outdoor.has_site(mixed.project)


def test_a_failed_step_of_the_outside_is_a_warning_although_the_files_are_written(mixed):
    from samcloud.app.ifc_viewer import IfcAssets
    from samcloud.dxf import jobs
    from samcloud.engine import auto_dxf
    from samcloud.scan_cad.project import site_problem

    mixed.steps["vegetation"] = {"status": "failed", "error": "no trees"}
    result = auto_dxf._outside(mixed.project, {})
    assert result["status"] == "completed" and result["warnings"] == ["The surroundings are incomplete: vegetation: no trees"]
    assert site_problem(mixed.project) == "vegetation: no trees" and "no trees" in jobs._assistant_problems(mixed.project, "")
    assert IfcAssets(None, False).site_problem == ""
    reports = mixed.project / "reports"
    reports.mkdir()
    (reports / "run_summary.txt").write_text("ok\n")
    auto_dxf._add_warning(mixed.project, "; ".join(result["warnings"]))
    assert "WARNING [auto DXF/IFC] The surroundings are incomplete" in (reports / "run_summary.txt").read_text()


def test_an_outside_that_ends_early_is_named_without_the_command_line(mixed, monkeypatch):
    from samcloud.dxf import jobs
    from samcloud.engine import auto_dxf

    mixed.steps["scene"]["status"] = "crashed"
    result = auto_dxf._outside(mixed.project, {})
    assert result["status"] == "failed" and "exit code 3" in result["reason"] and "run_environment" not in result["reason"]
    assert "exit code 3" in jobs._assistant_problems(mixed.project, "")
    monkeypatch.setenv(auto_dxf.SITE_LATER_ENV, "1")  # a storey of a run that makes the outside again at its end
    assert jobs._assistant_problems(mixed.project, "") == ""


def test_storeys_computed_by_hand_get_their_surroundings_once(mixed, monkeypatch):
    import logging

    from samcloud.dxf import jobs
    from samcloud.engine.auto_dxf import SITE_LATER_ENV

    def step():
        return jobs._site_built(mixed.project, lambda *_: None, logging.getLogger())

    monkeypatch.setenv(SITE_LATER_ENV, "1")  # the automatic run makes them after its last storey
    assert not step() and not mixed.runs
    monkeypatch.delenv(SITE_LATER_ENV)
    assert step() and mixed.written == ["ifc", "dxf"]
    assert mixed.commands[0][-3:-1] == ["--ai-review", "0"]  # an export never starts a review
    assert not step() and len(mixed.runs) == 1
    mixed.room.polygon["exterior"] = [(0, 0), (9, 0), (9, 4), (0, 4)]  # another storey reaches further
    assert step() and len(mixed.runs) == 2
    zones._write_manifest(mixed.project / "products" / "scan_cad" / "clouds.json", {})
    mixed.garden(10)
    assert not step()  # no combined capture


@pytest.mark.parametrize("combined", [True, False])
def test_a_yard_beside_the_house_is_no_storey_of_a_combined_capture(tmp_path, monkeypatch, combined):
    import logging

    from samcloud.dxf import jobs
    from samcloud.scan_cad import project as scan_project

    parts = [(plane((0, 8), (0, 6), 0.0), 102), (plane((0, 8), (0, 6), 2.5), 101), (plane((10, 16), (0, 6), 1.1), 102)]
    xyz, codes = np.concatenate([p for p, _ in parts]), np.concatenate([np.full(len(p), code) for p, code in parts])
    folder = tmp_path / "products" / "dxf"
    folder.mkdir(parents=True)
    np.savez(folder / "preview.npz", xyz=xyz, cls=codes, voxel_size=0.1, origin=np.zeros(3), scale_factor=1.0)
    monkeypatch.setattr(jobs, "_load_points_for_analysis", lambda *_: (xyz, codes))
    monkeypatch.setattr(jobs, "mark_levels_detected", lambda *_: None)
    monkeypatch.setattr("samcloud.assistant.storeys.save_storeys", lambda _project, state, _before: found.extend(state.levels))
    monkeypatch.setattr(scan_project, "is_combined", lambda _: combined)
    found = []
    jobs.run_levels(tmp_path, tmp_path / "classified.ply", lambda *_: None, None, logging.getLogger())
    assert len(found) == (1 if combined else 2)


def test_a_stair_landing_is_no_storey_of_a_combined_capture(tmp_path, monkeypatch):
    from samcloud.dxf.state import DxfProjectState
    from samcloud.scan_cad import levels

    parts = [(plane((0, 5), (0, 4), 0.0), 102), (plane((0, 5), (0, 4), 2.5), 101), (plane((0, 5), (0, 4), 2.8), 102), (plane((0, 7), (0, 4), 5.3), 101),
             (plane((5, 6.4), (0, 1.2), 1.4), 102)]  # the landing halfway up, under the ceiling of the open stairwell
    xyz, codes = np.concatenate([p for p, _ in parts]), np.concatenate([np.full(len(p), code) for p, code in parts])
    folder = tmp_path / "products" / "dxf"
    folder.mkdir(parents=True)
    np.savez(folder / "preview.npz", xyz=xyz, cls=codes, voxel_size=0.05, origin=np.zeros(3), scale_factor=1.0)

    def floors(combined):
        monkeypatch.setattr(levels, "is_combined", lambda _: combined)
        return [round(level["floor_z"], 1) for level in levels.detect_scan_levels(tmp_path, DxfProjectState(), xyz, codes)]

    assert floors(True) == [0.0, 2.8] and 1.4 in floors(False)

def test_a_ceiling_seen_by_few_pictures_still_closes_the_storey_of_a_combined_capture(tmp_path, monkeypatch):
    from samcloud.dxf.state import DxfProjectState
    from samcloud.scan_cad import levels

    parts = [(plane((0, 5), (0, 4), 0.0), 102), (plane((0, 1.2), (0, 1), 2.5), 101)]  # 1.2 of 20 m2 of the ceiling
    xyz, codes = np.concatenate([p for p, _ in parts]), np.concatenate([np.full(len(p), code) for p, code in parts])
    folder = tmp_path / "products" / "dxf"
    folder.mkdir(parents=True)
    np.savez(folder / "preview.npz", xyz=xyz, cls=codes, voxel_size=0.05, origin=np.zeros(3), scale_factor=1.0)

    def heights(combined):
        monkeypatch.setattr(levels, "is_combined", lambda _: combined)
        monkeypatch.setattr(levels, "roofed_share", lambda *_: 1.0)
        return [(round(level["floor_z"], 1), round(level["ceiling_z"], 1)) for level in levels.detect_scan_levels(tmp_path, DxfProjectState(), xyz, codes)]

    assert heights(True) == heights(False) == [(0.0, 2.5)]


@pytest.mark.parametrize("language, words", [("de", ("Balkon", "Innen und aussen")), ("en", ("balcony", "Indoor and outdoor"))])
def test_the_reason_is_shown_where_the_user_can_change_it(tmp_path, monkeypatch, language, words):
    from samcloud.app import i18n
    from samcloud.app.pages.settings import CLASS_SET_OPTIONS, scene_text
    from samcloud.report.collect import collect_protocol_data
    from samcloud.report.i18n_text import Translator

    monkeypatch.setattr(i18n, "current_language", lambda: language)
    (tmp_path / "project.samcloud.yml").write_text("project: {name: flat}\n", encoding="utf-8")
    monkeypatch.setattr(detect, "detect", lambda *_: (scene((LIVING, 55), (BALCONY, 5)), {}))
    assert detect.resolve_scene(tmp_path, "auto", tmp_path, ()) == "indoor"
    shown = scene_text(tmp_path)
    reason = Translator(language).scene_reason(collect_protocol_data(tmp_path).section("title").data["scene_decision"])
    assert reason in shown and "5" in reason and "60" in reason and all(word in reason for word in words) and CLASS_SET_OPTIONS["both"] in reason
    for key in ("both", "indoor", "window_view", "outdoor", "only_indoor", "only_outdoor", "balcony", "drone", "unclear", "no_ceiling"):
        assert Translator(language).scene_reason({"reason": key})
