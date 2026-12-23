# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The whole scan classification on two synthetic rooms, with a colour detector in the place of SAM3."""

import json
import shutil
from types import SimpleNamespace
import zipfile

import cv2
import laspy
import numpy as np
import pytest
import torch

from samcloud.classification.custom import load_project_classes
from samcloud.scan import classify, transfer
from samcloud.scan.import_scan import import_scan, project_lock
from samcloud.scan.votes import build_cells
from scan_fixtures import CAMERAS, LV95, MARKS, cast, write_rooms

WALL, WINDOW = 2, 6  # indoor class ids
PERSON = (40, 120, 220)  # BGR, none of the marks
GRID = {"indoor": .02, "outdoor": .02}


class ColourLabeler:
    """Every pixel is a wall, coloured marks are windows and one window mask per tile covers them."""

    calls = 0
    fail_after = None

    def __init__(self, vocabulary):
        self.movers = vocabulary is classify.MOVERS
        self.class_names = vocabulary.names
        self.fine_queries = vocabulary.terms.queries if vocabulary.terms else None
        self.window_prompt = 0 if self.movers else sum(len(entry) for entry in vocabulary.prompts[:WINDOW - 1])

    def _score_tile(self, image):
        if self.movers:
            self.last_fine_probs = self.last_instances = None
            person = torch.from_numpy((image == PERSON).all(axis=2))
            return torch.stack((person.float(), torch.zeros(person.shape)))
        if self.fail_after is not None and type(self).calls >= self.fail_after:
            raise KeyboardInterrupt
        type(self).calls += 1
        colour = torch.from_numpy(image.astype(np.int16))
        mark = colour.max(dim=2).values - colour.min(dim=2).values > 100
        answer = torch.zeros((len(self.class_names), *mark.shape))
        answer[WALL - 1] = .6
        answer[WINDOW - 1][mark] = .9
        self.last_fine_probs = torch.zeros((len(self.fine_queries), *mark.shape))
        masks = mark[::4, ::4][None].to(torch.float16)
        self.last_instances = {"masks": masks, "conf": torch.tensor([.8]),
                               "prompt_idx": torch.tensor([self.window_prompt], dtype=torch.int32)}
        return answer


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scan")
    import_scan([write_rooms(folder / "scan.e57")], folder / "project", grids=GRID, workers=2)
    return folder / "project"


@pytest.fixture
def project(imported, tmp_path, monkeypatch):
    model = tmp_path / "sam3.pt"
    model.write_bytes(b"model")
    monkeypatch.setattr(classify, "_model_path", lambda: model)
    monkeypatch.setattr(classify, "_labeler", ColourLabeler)
    monkeypatch.setitem(classify._INSTANCES, "min_points", 5)  # the marks are only 8 cm wide
    monkeypatch.setattr(ColourLabeler, "calls", 0)
    monkeypatch.setattr(ColourLabeler, "fail_after", None)
    shutil.copytree(imported, tmp_path / "project")
    return tmp_path / "project"


def _run(project, tiling="native", **options):
    return classify.Classifier(project, tiling, progress=lambda *_, **__: None).run(**options)


def _cells(project, tiling="native"):
    return {path.stem: np.load(path) for path in (project / "products/scan_classes" / tiling / "cells").iterdir()}


@pytest.mark.parametrize("tiling", classify.TILINGS)
def test_marks_get_their_class_and_hidden_cells_no_vote(project, tiling):
    report = _run(project, tiling)
    cells = _cells(project, tiling)
    origin = json.loads((project / "products/scan_origin.json").read_text(encoding="utf-8"))["origin"]
    xyz = cells["xyz"] + (np.array(origin) - LV95)
    for mark in MARKS:
        if not any(cast(camera, mark[None] - camera)[0] > 1 - 1e-6 for camera in CAMERAS):
            continue
        near = np.linalg.norm(xyz - mark, axis=1) < .02
        assert near.any() and (cells["class"][near] == WINDOW).all()
    voted = cells["evidence"] == 1
    seen = np.zeros(len(xyz), bool)
    for camera in CAMERAS:
        ray = xyz - camera
        length = np.linalg.norm(ray, axis=1, keepdims=True)
        seen |= cast(camera, ray * (1 - .05 / length)) > 1
    # single points exactly on the edge of the pillar's shadow can fall on either side of a pixel border
    assert voted.mean() > .8 and (~seen).sum() > 100 and (voted & ~seen).sum() <= 1e-4 * len(xyz)
    assert set(cells["stations"][voted]) <= {1, 2} and (cells["zone"] == 1).all()
    assert report["instances"] >= 2 and (cells["class"][cells["instance_id"] > 0] == WINDOW).all()


@pytest.mark.parametrize("tiling", classify.TILINGS)
def test_panoramas_and_a_photo_in_one_file(project, tmp_path, tiling):
    source = write_rooms(tmp_path / "mixed.e57", pinhole=True)
    import_scan([source], tmp_path / "mixed", grids=GRID, workers=2)
    plain, mixed = _run(project, tiling), _run(tmp_path / "mixed", tiling)
    assert mixed["panoramas"] == 3 and mixed["stations"] == plain["stations"] == 2
    assert mixed["sam3"]["tiles"] > plain["sam3"]["tiles"]
    cells = _cells(tmp_path / "mixed", tiling)
    assert cells["stations"].max() <= 2 and (cells["evidence"] == 1).mean() > .8  # still one vote per station
    photo = [p for p in classify.ScanWorkspace(tmp_path / "mixed").panoramas if len(p.views) == 1][0]
    # the photo alone finds the marks in its view as well
    workspace = classify.ScanWorkspace(tmp_path / "mixed")
    origin = np.array(LV95) - workspace.origin
    _, _, inside = photo.camera.project(photo.to_image(MARKS + origin))
    free = cast(CAMERAS[0], MARKS - CAMERAS[0]) > 1 - 1e-6
    shown = MARKS[inside & free]
    assert len(shown)
    for mark in shown:
        near = np.linalg.norm(cells["xyz"] - (mark + origin), axis=1) < .02
        assert near.any() and (cells["class"][near] == WINDOW).all()


@pytest.mark.parametrize("tiling", classify.TILINGS)  # the search for people runs with every tiling
def test_a_person_in_the_picture_does_not_vote(project, tiling):
    _run(project, tiling)
    before = _cells(project, tiling)
    workspace = classify.ScanWorkspace(project)
    panorama = workspace.panoramas[0]
    path = workspace.image_path(panorama.images[0])
    image = classify._read_image(path)
    size = len(image)
    image[size // 4:size * 3 // 4, size // 4:size * 3 // 4] = PERSON
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    assert _run(project, tiling)["movers"]["tiles"]
    after = _cells(project, tiling)
    uv, _, inside = panorama.views[0].project(panorama.to_image(before["xyz"]))
    behind = inside & (np.abs(uv / size - .5) < .24).all(axis=1)
    lost = before["seen"].astype(int) - after["seen"]
    assert (before["seen"][behind] > 0).sum() > 100 and set(lost[behind & (before["seen"] > 0)]) <= {0, 1}
    # what the other camera does not see either has lost its only vote
    assert (after["evidence"][behind & (before["seen"] == 1) & (lost == 1)] != 1).all()
    assert lost[behind].sum() > 100 and (lost[~inside] == 0).all()


def test_an_absent_vehicle_does_not_vote_but_a_scanned_one_does(project, monkeypatch):
    workspace = classify.ScanWorkspace(project)
    panorama = workspace.panoramas[0]
    cube, view = panorama.depth_cube(), classify.panorama_views(panorama, "movers")[0]
    size = classify.depth_size(view.size)
    monkeypatch.setattr(classify, "panorama_views", lambda *_: [view])

    class Evidence:
        def load(self, *_):
            return np.stack((np.zeros((size, size), np.uint8), np.full((size, size), 200, np.uint8))), None

        def load_masks(self, *_):
            return {"mask_conf": np.ones(1), "mask_shape": np.array((size, size)),
                    "mask_bits": np.packbits(np.ones((1, size * size), np.uint8), axis=1)}

    rays = view.rays(size)[::20, ::20].reshape(-1, 3)
    for far, expected in ((4., 0), (30., .5)):  # the lower half is 3 m away, the upper half as given
        front = np.full((size, size), 3., np.float32)
        front[:size // 2] = far
        monkeypatch.setattr(cube, "depth_map", lambda *_: front)
        hidden = classify._movers_in_front(Evidence(), panorama, cube, rays, {})
        assert abs(hidden.mean() - expected) < .05


def test_the_operator_is_what_most_panoramas_show():
    faces = [np.zeros((2, 10, 10), np.uint8) for _ in range(4)]
    for face in faces[:3]:
        face[0, :5] = 255
    faces[0][0, 7] = 255  # somebody else, once
    faces[3][0] = 255  # a blank wall taken for a person
    views = [SimpleNamespace(id=name, rotation=None, fov=90., size=10) for name in ("left", *"abcde")]
    panoramas = [SimpleNamespace(number=i, views=views) for i in range(4)]
    evidence = SimpleNamespace(workspace=SimpleNamespace(panoramas=[*panoramas, SimpleNamespace(views=views[:1])]),
                               load=lambda panorama, *_: (faces[panorama.number], None))
    mask = classify._operator(evidence)["left"]
    assert mask[:5].all() and not mask[5:].any()


def test_second_run_needs_no_sam_and_gives_the_same_files(project):
    first = _run(project)
    calls, before = ColourLabeler.calls, _cells(project)
    assert calls == first["sam3"]["tiles"] > 0
    second = _run(project)
    assert ColourLabeler.calls == calls and second["sam3"]["tiles_planned"] == 0
    after = _cells(project)
    assert all(np.array_equal(before[name], after[name]) for name in before)
    # both plans together reuse the finished one
    _run(project, "native+coarse")
    assert ColourLabeler.calls > calls


def test_an_interrupted_run_continues_with_the_same_result(project, tmp_path, monkeypatch):
    shutil.copytree(project, tmp_path / "whole")
    _run(tmp_path / "whole")
    needed = ColourLabeler.calls
    ColourLabeler.calls = 0
    monkeypatch.setattr(ColourLabeler, "fail_after", 5)
    with pytest.raises(KeyboardInterrupt):
        _run(project)
    monkeypatch.setattr(ColourLabeler, "fail_after", None)
    report = _run(project)
    assert 0 < report["sam3"]["tiles"] < needed
    whole, resumed = _cells(tmp_path / "whole"), _cells(project)
    assert all(np.array_equal(whole[name], resumed[name]) for name in whole)


def test_a_changed_prompt_list_or_image_is_labelled_again(project):
    _run(project)
    calls = ColourLabeler.calls
    image = next((project / "products/dense/images/front").iterdir())
    image.write_bytes(image.read_bytes() + b" ")
    _run(project)
    assert calls < ColourLabeler.calls <= calls + 4


def test_output_format_and_rules_hook(project):
    def rules(cells, result, workspace):
        low = cells.xyz[:, 2] < cells.xyz[:, 2].min() + .03
        result["class"][low], result["code"][low] = 4, 103
        result["evidence"][low] = 1
        windows = np.flatnonzero(result["class"] == WINDOW)
        result["flags"][windows[:len(windows) // 2]] = 2
        return {"lowest": {"changed": int(low.sum())}}

    report = _run(project, rules=rules, full=True)
    folder = project / "products/scan_classes/native"
    codes = load_project_classes(project)["las_codes"]["indoor"]
    clouds = {name: laspy.read(folder / name) for name in ("scan_1cm.laz", "scan_delivery.laz")}
    full = report["full_cloud"]
    clouds |= {name: laspy.read(folder / "scan_full" / name) for name in full["files"]}
    assert full["state"] == "complete" and len(full["files"]) == 2
    for name, cloud in clouds.items():
        assert len(cloud.points) == (report["points"].get(name) or full["files"][name]["points"])
        assert set(np.unique(cloud.classification)) <= {1, 103, codes[WALL], codes[WINDOW]}
        assert set(np.unique(cloud["zone"])) == {1} and cloud["confidence"].max() <= 100
        assert np.abs(cloud.xyz.mean(axis=0) - LV95).max() < 10
        assert cloud.header.parse_crs().to_epsg() == 2056
    assert len(clouds["scan_1cm.laz"].points) <= len(clouds["scan_delivery.laz"].points)
    assert (clouds["scan_delivery.laz"].classification == 103).any()
    assert set(np.unique(clouds["scan_delivery.laz"].point_source_id)) == {0, 1}
    meta = json.loads((folder / "scan_classes.json").read_text(encoding="utf-8"))
    assert meta["classes"]["indoor"][str(codes[WALL])] == "wall"
    assert meta["rules"]["lowest"]["changed"] > 0
    cells = _cells(project)
    flagged = cells["flags"] > 0
    assert flagged.any() and (cells["instance_id"][flagged] == 0).all() and (cells["class"][flagged] == WINDOW).all()
    assert (clouds["scan_delivery.laz"]["flags"] == 2).any()
    objects = json.loads((folder / "instances.json").read_text(encoding="utf-8"))["instances"]
    assert {item["id"] for item in objects} >= set(np.unique(clouds["scan_delivery.laz"]["instance_id"])) - {0}


def _full(project):
    folder = project / "products/scan_classes/native/scan_full"
    return folder, json.loads((folder / "scan_full.json").read_text(encoding="utf-8"))


def test_full_export_afterwards_continues_and_is_marked_outdated(project, monkeypatch):
    with pytest.raises(FileNotFoundError, match="finished classification"):
        classify.Classifier(project, "native").export_full()
    report = _run(project)
    written, original = [], transfer._write_source_scan

    def write(*args):
        if len(written) == 1:
            raise KeyboardInterrupt
        written.append(args[4].name)
        return original(*args)

    monkeypatch.setattr(transfer, "_write_source_scan", write)
    calls = ColourLabeler.calls
    with pytest.raises(KeyboardInterrupt):
        classify.Classifier(project, "native").export_full()
    folder, state = _full(project)
    assert state["state"] == "unfinished" and list(state["files"]) == ["station_00000.laz"]
    first = (folder / "station_00000.laz").stat().st_mtime_ns
    monkeypatch.setattr(transfer, "_write_source_scan", original)
    assert classify.main(["--project", str(project), "--full-only", "--tiling", "native"]) == 0
    folder, state = _full(project)
    assert state["state"] == "complete" and (folder / "station_00000.laz").stat().st_mtime_ns == first
    assert ColourLabeler.calls == calls  # no SAM3

    # same classes and the same brightness as in the delivery cloud
    cloud = laspy.read(project / "products/scan_classes/native/scan_delivery.laz")
    values = {tuple(p): (c, i) for p, c, i in zip(np.stack([cloud.X, cloud.Y, cloud.Z], 1).tolist(),
                                                  cloud.classification, cloud.intensity)}
    for name in state["files"]:
        whole = laspy.read(folder / name)
        found = [(values[tuple(p)], (c, i)) for p, c, i in zip(
            np.stack([whole.X, whole.Y, whole.Z], 1).tolist(), whole.classification, whole.intensity)
            if tuple(p) in values]
        assert len(found) > 1000 and np.mean([a == b for a, b in found]) > .999
    assert state["intensity_scale"] == report["intensity_scale"]

    _run(project)  # the same result again: still valid
    assert _full(project)[1]["state"] == "complete"

    def rules(cells, result, workspace):
        result["class"][:50], result["code"][:50], result["evidence"][:50] = 4, 103, 1

    _run(project, rules=rules)
    assert _full(project)[1]["state"] == "outdated"
    assert classify.Classifier(project, "native").export_full()["state"] == "complete"
    assert (_full(project)[0] / "station_00000.laz").stat().st_mtime_ns != first


def test_full_export_of_a_mobile_scan(project, tmp_path):
    source = write_rooms(tmp_path / "walk.e57", slam=True)
    import_scan([source], tmp_path / "walk", grids=GRID, workers=2)
    state = _run(tmp_path / "walk", full=True)["full_cloud"]
    folder = tmp_path / "walk/products/scan_classes/native"
    cloud = laspy.read(folder / "scan_full/scan_00000.laz")
    read = json.loads((tmp_path / "walk/reports/scan_import_report.json").read_text(encoding="utf-8"))["points"]["read"]
    assert state["state"] == "complete" and state["points"] == len(cloud.points) == read
    assert state["files"]["scan_00000.laz"]["points_without_cell"] <= read * 1e-3
    stations = np.unique(laspy.read(folder / "scan_delivery.laz").point_source_id)
    assert set(np.unique(cloud.point_source_id)) == set(stations)


@pytest.mark.parametrize("damage", ["cut", "inside"])
def test_damaged_caches_are_computed_again(project, damage):
    _run(project)
    calls, before = ColourLabeler.calls, _cells(project)
    folder = project / "products/scan_classes"
    for path in (next((folder / "sam/native").glob("*.npz")), next((folder / "seen").glob("*.npy"))):
        data = path.read_bytes()
        if damage == "cut" or path.suffix == ".npy":
            path.write_bytes(data[:len(data) // 2])
        else:
            with zipfile.ZipFile(path) as stored:  # the identity stays readable
                start = stored.getinfo("scores.npy").header_offset + 60
            path.write_bytes(data[:start] + bytes(byte ^ 255 for byte in data[start:start + 40]) + data[start + 40:])
    _run(project)
    after = _cells(project)
    assert calls < ColourLabeler.calls <= calls + 4
    assert all(np.array_equal(before[name], after[name]) for name in before)


def test_only_one_run_per_project(project):
    with project_lock(project):
        with pytest.raises(FileExistsError, match="Another scan import or classification"):
            _run(project)
        with pytest.raises(FileExistsError):
            classify.Classifier(project, "native").export_full()
        assert classify.main(["--project", str(project)]) == 1
    assert _run(project)["cells"]


def test_every_cell_holds_a_measured_point(project):
    points = classify.ScanWorkspace(project).points
    cells = build_cells(points)
    known = {row.tobytes() for row in np.asarray(points.xyz)}
    assert all(row.tobytes() in known for row in cells.xyz[::50]) and (np.diff(cells.key) > 0).all()


def test_rejects_unknown_tiling_and_missing_workspace(project, capsys):
    with pytest.raises(ValueError):
        classify.Classifier(project, "finest")
    assert classify.main(["--project", str(project / "missing")]) == 1
    assert "ERROR" in capsys.readouterr().out
