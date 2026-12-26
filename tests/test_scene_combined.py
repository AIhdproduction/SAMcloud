# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Inside, outside or both: the decision from the pictures and the joined cloud of a capture with both."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.engine import scene_detect as detect
from samcloud.engine import scene_zones as zones


def view(sky=0.0, ceiling=0.0, window=0.0, sky_in_window=0.0):
    return {"sky": sky, "ceiling": ceiling, "window": window, "sky_in_window": sky_in_window}


ROOM = {"image": view(ceiling=0.25)}
GARDEN = {"image": view(sky=0.3)}
GLASS_FRONT = {"image": view(ceiling=0.2, window=0.4, sky_in_window=0.15)}
OPEN_DOOR = {"image": view(ceiling=0.15, sky=0.1)}
WALL = {"image": view()}


def pano(sky_up=0.0, ceiling_up=0.0, sky_around=(0.0, 0.0, 0.0, 0.0)):
    return {"up": view(sky=sky_up, ceiling=ceiling_up), **{name: view(sky=value) for name, value in zip(("front", "right", "back", "left"), sky_around)}}


SHELTER = pano(ceiling_up=0.9, sky_around=(0.3, 0.25, 0.2, 0.0))
HALL = pano(ceiling_up=0.9)
SQUARE = pano(sky_up=0.9, sky_around=(0.4, 0.4, 0.4, 0.4))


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
    ([(ROOM, 40), (GARDEN, 8), (ROOM, 40)], "both"),  # stepping out on the balcony with the camera
    ([(SQUARE, 30), (HALL, 30)], "both"),
    ([(ROOM, 20), (WALL, 10), (GARDEN, 20)], "both"),
])
def test_scene_of_a_capture(parts, expected):
    assert scene(*parts)["scene"] == expected


def test_reason_names_the_window_and_the_unclear_case():
    assert scene((GLASS_FRONT, 20))["reason"] == "window_view"
    assert detect.decide({"a": WALL}, fallback="indoor") | {"sides": {}} == {
        "scene": "indoor", "reason": "unclear", "samples": 1, "inside": 0, "outside": 0, "clear": 0, "sides": {}}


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


def test_joined_cloud_keeps_the_classes_of_both_sides(tmp_path, monkeypatch):
    from plyfile import PlyData

    from samcloud.classification.custom import cloud_classes, load_project_classes, write_project_classes
    from samcloud.engine.ply_io import write_classified_ply
    from samcloud.scan_cad.project import interior_cloud, is_combined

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
    joined = PlyData.read(str(folder / "classified.ply"))["vertex"].data
    codes_now = np.asarray(cloud_classes(project)["las_codes"]["indoor"])[joined["scalar_class"]]
    assert {100, 101, 102} <= set(codes_now[joined["zone"] == 1]) and {2, 5, 6} <= set(codes_now[joined["zone"] == 2])
    assert is_combined(project) and interior_cloud(project).name == "interior.ply"
    from samcloud.dxf.las_source import iter_source_chunks

    inside = np.concatenate([part.classification for part in iter_source_chunks(interior_cloud(project), 100_000)])
    assert set(np.unique(inside)) <= {1, 100, 101, 102}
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


def test_plain_white_ceiling_taken_for_sky_is_inside():
    def views(up_sky, sky, ceiling):
        view = lambda sky, ceiling: {"sky": sky, "sky_in_window": 0.0, "ceiling": ceiling, "window": 0.0}  # noqa: E731
        return {"up": view(up_sky, 0.0), **{face: view(value, ceiling) for face, value in zip(("front", "right", "back", "left"), sky)}}

    assert detect.frame_score(views(1.0, (0, 0, 0, 0), 0.4)) == -1  # measured in a flat with white ceilings
    assert detect.frame_score(views(0.9, (0, 0, 0, 0.97), 0.12)) == -1  # one white wall in front of the camera
    assert detect.frame_score(views(1.0, (0, 0, 0, 0), 0.0)) == 0  # nothing around confirms either
    assert detect.frame_score(views(0.6, (0.2, 0.0, 0.03, 0.1), 0.0)) == 1


def test_roofs_seen_by_a_drone_are_no_ceilings():
    roof = {"image": {"sky": 0.0, "sky_in_window": 0.0, "ceiling": 0.15, "window": 0.0}}
    samples = {str(index): roof for index in range(20)}
    assert detect.decide(samples, "outdoor")["scene"] == "outdoor"
    assert detect.decide(samples, "indoor")["scene"] == "indoor"


def test_reclassifying_after_a_changed_setting_looks_at_the_pictures(tmp_path, monkeypatch):
    from samcloud.engine import pipeline

    (tmp_path / "products").mkdir()
    (tmp_path / "products" / "image_list.txt").write_text("a.jpg")
    detect.resolve_scene(tmp_path, "indoor", None, ())
    commands = []

    def run(command, **_):
        commands.append(command)
        (tmp_path / "reports" / detect.REPORT).write_text(json.dumps({"scene": "both", "samples": 60}))

    monkeypatch.setattr(pipeline, "run", run)
    for _ in range(2):  # the second time the decision is known
        args = SimpleNamespace(class_set="both", capture_type="camera", outdir=str(tmp_path / "products"), images=str(tmp_path), panorama_workdir=None)
        pipeline._use_scene(args, tmp_path)
        assert args.combined and len(commands) == 1


def plan(name="EG", floor=0.0, units=1.0):
    return SimpleNamespace(level_name=name, floor_z=floor * units, units_per_metre=units,
                           frame={"origin": [0, 0, 0], "scale_factor": 1.0, "rotation": np.eye(3).tolist()})


def test_ground_storey_is_entered_from_the_terrain():
    from samcloud.scan_cad.drawing import ground_storey

    plans = [plan("UG", -2.8), plan("EG", 0.2), plan("1OG", 3.0)]
    assert ground_storey(plans, 0.0).level_name == "EG"
    assert ground_storey(plans, 50.0).level_name == "1OG"


@pytest.mark.parametrize("units", [1.0, 2.0])
def test_both_drawings_show_house_and_surroundings_once(tmp_path, monkeypatch, units):
    import ezdxf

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
    monkeypatch.setattr(outdoor, "has_site", lambda _: True)
    monkeypatch.setattr(drawing, "_terrain", lambda _: 0.0)
    for _ in range(2):  # drawing again must not add the surroundings twice
        site = ezdxf.readfile(drawing.write_site_drawings(project)).modelspace()
        storey = ezdxf.readfile(folders[0] / "mixed_EG_clean.dxf").modelspace()
        assert sorted(line.dxf.layer for line in site) == ["A-WALL", "S-FENC", "S-TOPO-TIN"]
        assert sorted(line.dxf.layer for line in storey) == ["A-FURN", "A-WALL", "S-FENC"]
        assert next(line for line in storey if line.dxf.layer == "S-FENC").dxf.end.x == pytest.approx(4 * units)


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
    result = auto_dxf._outside(tmp_path, {})
    assert result["status"] == "failed" and "no terrain" in result["reason"]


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
