# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""One command from the E57 file to the finished products, with a colour detector in the place of SAM3."""

import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from types import SimpleNamespace

import cv2
import laspy
import numpy as np
import pytest
import yaml

pytest.importorskip("samcloud.scan_cad.run")
torch = pytest.importorskip("torch")

import scan_fixtures  # noqa: E402
from conftest import use_language  # noqa: E402
from samcloud.acquisition.scan import check_scan  # noqa: E402
from samcloud.app.pages import home  # noqa: E402
from samcloud.app.pages.projects import create_project_with_ai  # noqa: E402
from samcloud.app.processing import ProcessingManager, display_progress_text  # noqa: E402
from samcloud.app.state import state  # noqa: E402
from samcloud.assistant.visual import privacy_masks  # noqa: E402
from samcloud.core.project_manager import ProjectManager  # noqa: E402
from samcloud.core.storage import DEFAULT_STORAGE  # noqa: E402
from samcloud.scan import classify, run as scan_run, status as scan_status  # noqa: E402
from samcloud.scan.precheck import inspect  # noqa: E402
from samcloud.scan.products import publish  # noqa: E402
from samcloud.viewer import cameras  # noqa: E402

WALL, CEILING, FLOOR, WINDOW = 2, 3, 4, 6  # indoor class ids
FLOOR_COLOUR, CEILING_COLOUR, PERSON = (90, 60, 60), (60, 90, 60), (40, 120, 220)  # BGR
STRIPES = (40, 220, 120)  # second colour of the person: pixelating mixes the two
STAGES = ["Scan scenes", "Scan import", "Scan classification", "Classified cloud", "Viewer cloud", "Privacy masks",
          "3D lines", "Full resolution cloud", "DXF/IFC"]


def _painted(position, rotation, width=2048, camera=None):
    """The panorama of the fixture with coloured floors and ceilings and a person on the first wall."""
    picture = _plain(position, rotation, width, camera)
    camera = camera or scan_fixtures_camera(width)
    from samcloud.scan.cameras import Pose

    pose = Pose.from_dict({"rotation": dict(zip("wxyz", scan_fixtures.unit(rotation))),
                           "translation": dict(zip("xyz", position))})
    y, x = np.mgrid[:picture.shape[0], :picture.shape[1]] + .5
    rays = pose.to_world(camera.rays(np.column_stack((x.ravel(), y.ravel())))) - position
    hit = position + rays * scan_fixtures.cast(position, rays)[:, None]
    plain = (picture == 60).all(axis=2).ravel()
    flat = picture.reshape(-1, 3)
    flat[plain & (hit[:, 2] < .01)] = FLOOR_COLOUR
    flat[plain & (hit[:, 2] > 2.49)] = CEILING_COLOUR
    body = plain & (hit[:, 1] < .01) & (np.abs(hit[:, 0] - 2.5) < .25) & (np.abs(hit[:, 2] - .9) < .6)
    stripe = (hit[:, 2] * 40).astype(int) % 2 == 0
    flat[body & stripe], flat[body & ~stripe] = PERSON, STRIPES
    return picture


def scan_fixtures_camera(width):
    from samcloud.scan.cameras import Camera

    return Camera("sphericalRepresentation", dict(imageWidth=width, imageHeight=width // 2,
                                                  pixelWidth=2 * np.pi / width, pixelHeight=2 * np.pi / width))


_plain = scan_fixtures._panorama


def _near(image, colour):
    return (np.abs(image.astype(np.int16) - colour) < 25).all(axis=2)


def _person(image):
    return _near(image, PERSON) | _near(image, STRIPES)


class ColourLabeler:
    fail_after = None
    calls = 0

    def __init__(self, vocabulary):
        self.movers = vocabulary is classify.MOVERS
        self.class_names = vocabulary.names
        self.fine_queries = vocabulary.terms.queries if vocabulary.terms else None
        self.window_prompt = 0 if self.movers else sum(len(entry) for entry in vocabulary.prompts[:WINDOW - 1])

    def _score_tile(self, image):
        if self.movers:
            self.last_fine_probs = self.last_instances = None
            person = torch.from_numpy(_person(image))
            return torch.stack((person.float(), torch.zeros(person.shape)))
        type(self).calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt
        pixels = image.astype(np.int16)
        mark = torch.from_numpy((pixels.max(axis=2) - pixels.min(axis=2) > 185))
        answer = torch.zeros((len(self.class_names), *mark.shape))
        answer[WALL - 1] = .6
        answer[FLOOR - 1][torch.from_numpy(_near(image, FLOOR_COLOUR))] = .8
        answer[CEILING - 1][torch.from_numpy(_near(image, CEILING_COLOUR))] = .8
        answer[WINDOW - 1][mark] = .9
        self.last_fine_probs = torch.zeros((len(self.fine_queries), *mark.shape)) if self.fine_queries else None
        self.last_instances = {"masks": mark[::4, ::4][None].to(torch.float16), "conf": torch.tensor([.8]),
                               "prompt_idx": torch.tensor([self.window_prompt], dtype=torch.int32)}
        return answer


class PersonLabeler:
    def __init__(self, names, _prompts):
        self.class_names = names

    def label_image_scores(self, image, **_options):
        image = image[..., ::-1] if isinstance(image, np.ndarray) else cv2.imread(str(image))
        labels = _person(image).astype(np.uint8) * (self.class_names[0] == "person")
        return labels, np.ones(labels.shape, np.float16)


@pytest.fixture
def detectors(tmp_path, monkeypatch):
    model = tmp_path / "sam3.pt"
    model.write_bytes(b"model")
    monkeypatch.setattr(classify, "_model_path", lambda: model)
    monkeypatch.setattr(classify, "_labeler", ColourLabeler)
    monkeypatch.setitem(classify._INSTANCES, "min_points", 5)  # the marks are only 8 cm wide
    monkeypatch.setattr(ColourLabeler, "fail_after", None)
    monkeypatch.setattr(ColourLabeler, "calls", 0)
    monkeypatch.setattr(privacy_masks, "_make_labeler", PersonLabeler)
    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 99.)
    monkeypatch.setattr(scan_run, "RateStore", lambda path, profile: _RATES(tmp_path / "rates.json", profile=profile))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))  # no real AI settings or keys


_RATES = scan_run.RateStore


def _project(folder, monkeypatch, *, slam=False, crs="auto", **scan):
    monkeypatch.setattr(scan_fixtures, "_panorama", _painted)
    folder.mkdir(parents=True)
    source = scan_fixtures.write_rooms(folder / "rooms.e57", slam=slam)
    manager = ProjectManager(folder)
    settings = check_scan({"files": [str(source)], "scene": "indoor", "grid_indoor_m": .02, "grid_outdoor_m": .02, "crs": crs,
                           **scan})
    # as the create form does it, with its empty product folders and all default settings
    project = create_project_with_ai(
        manager, "Project", "", ai_choice={"provider": "", "model": "", "effort": "", "chat_photos": True, "apply_mode": ""},
        capture_type="scan", class_set=settings["scene"], classification_engine="sam3", custom_classes=None, recordings=None,
        scan=settings, scan_inspection=inspect([str(source)], settings["mode"]), frame_interval_seconds=1.0,
        control_points_mode="auto", storage=dict(DEFAULT_STORAGE), auto_dxf=True, apriltags_enabled=False)
    assert not list((project / "products" / "dense").iterdir())
    data = manager.load(project)
    data["settings"]["workflow"].update(use_gpu=False, ai_review=False)  # no real SAM3 or AI in the tests
    manager.save(project, data)
    return project


def _state(project):
    return json.loads((project / "products" / "scan_run.json").read_text(encoding="utf-8"))["stages"]


def _corners(model):
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    for wall in model.by_type("IfcWall"):
        yield from np.reshape(ifcopenshell.geom.create_shape(settings, wall).geometry.verts, (-1, 3))


@pytest.mark.parametrize("slam", [False, True], ids=["tls", "slam"])
def test_one_command_makes_every_product(tmp_path, monkeypatch, detectors, slam):
    project = _project(tmp_path / "scan", monkeypatch, slam=slam)
    command = ProcessingManager(state)._pipeline_command(project, ProjectManager().load(project), "scan")
    shown, planned, report = [], [], scan_run.ScanRun._share

    def share(run, value, detail=""):
        report(run, value, detail)
        planned.append(run)
        shown.append((run.estimator.current.name if run.estimator.current else None, value, detail))

    monkeypatch.setattr(scan_run.ScanRun, "_share", share)
    assert scan_run.main(command[3:]) == 0
    for stage in ("scan_import", "classification"):
        values = [round(value, 9) for name, value, _ in shown if name == stage]
        assert values == sorted(values) and values[-1] == 1
    run, stored = planned[-1], json.loads((project / "products" / "scan_classes" / "native+coarse" / "report.json").read_text(encoding="utf-8"))
    learned = run.estimator.rates.rates
    assert run.tiles == stored["sam3"]["tiles_planned"] > 0  # counted from the headers, before the import
    assert learned["classification"] != 2.6
    texts = [detail for _, _, detail in shown if detail]
    panoramas = [text for text in texts if text.startswith("Panorama ")]
    count = len(json.loads((project / "products" / "scan_views.json").read_text(encoding="utf-8"))["panoramas"])
    assert panoramas == [f"Panorama {done}/{count}" for done in range(count + 1)]
    assert any(text.startswith("Million points read ") for text in texts)
    assert {text.rpartition(" ")[0] for text in texts} >= {"SAM3 tiles", "visible cells", "votes, station", "full cloud"}
    use_language(monkeypatch, "de")
    assert not [text for text in set(texts) if text.split()[0] not in ("Station", "Panorama") and display_progress_text(text) == text]
    use_language(monkeypatch, "en")
    stages = _state(project)
    assert [name for name in STAGES if not stages.get(name, {}).get("done")] == []
    folder, full = scan_status.full_cloud(project)
    assert full["state"] == "complete" and full["points"] == sum(
        len(laspy.read(path).points) for path in folder.glob("*.laz")) >= laspy.read(folder.parent / "scan_delivery.laz").header.point_count

    las = laspy.read(project / "products" / "classified" / "classified.las")
    world = las.xyz - scan_fixtures.LV95
    assert (world.min(axis=0) > -.02).all() and (world.max(axis=0) < [6.02, 3.02, 2.52]).all()
    assert {"zone", "flags", "intensity"} <= set(las.point_format.dimension_names)
    codes = np.asarray(las.classification)
    assert len(np.unique(codes)) >= 4

    metadata = json.loads(next((project / "products" / "viewer" / "potree" / "dense").rglob("metadata.json")).read_text())
    assert metadata["points"] == len(las.points)
    assert "intensity" in [item["name"] for item in metadata["attributes"]]

    import ezdxf
    import ifcopenshell
    from ezdxf import bbox
    from ifcopenshell.util import geolocation

    rooms = np.array([[-.6, -.8], [6.6, 3.6]])  # the outer faces lie outside the measured surfaces
    drawings = sorted((project / "products" / "dxf" / "export").glob("*.dxf"))
    assert len(drawings) == 2  # 2D plan and 3D model
    for drawing in drawings:
        box = bbox.extents(entity for entity in ezdxf.readfile(drawing).modelspace() if entity.dxftype() != "TEXT")
        assert not any(any(point[2:4]) for line in ezdxf.readfile(drawing).modelspace().query("LWPOLYLINE") for point in line)
        corners = np.array([tuple(box.extmin)[:2], tuple(box.extmax)[:2]]) - scan_fixtures.LV95[:2]
        assert (corners[0] > rooms[0]).all() and (corners[1] < rooms[1]).all() and (corners[1] - corners[0] > [5, 2]).all()
    models = sorted((project / "products" / "bim").rglob("*.ifc"))
    assert models
    for path in models:
        model = ifcopenshell.open(str(path))
        walls = [geolocation.auto_xyz2enh(model, *point) for point in _corners(model)]
        corners = np.array([np.min(walls, axis=0), np.max(walls, axis=0)]) - scan_fixtures.LV95
        assert (corners[0, :2] > rooms[0]).all() and (corners[1, :2] < rooms[1]).all()
        assert abs(corners[0, 2]) < .5 and 2 < corners[1, 2] < 3

    report = json.loads((project / "reports" / "run_metrics.json").read_text(encoding="utf-8"))
    assert report["settings"]["skipped_steps"]["dense reconstruction"] == "not needed (scan)"
    progress = json.loads((project / "reports" / "progress.json").read_text(encoding="utf-8"))
    assert progress["percent"] == 100


def test_progress_stays_current_in_steps_without_a_counter(tmp_path, monkeypatch, detectors):
    run = scan_run.ScanRun(_project(tmp_path / "scan", monkeypatch))
    monkeypatch.setattr(scan_run, "BEAT", .05)

    def updates() -> dict:
        before = scan_status.read_json(run.progress_file)
        for _ in range(100):
            time.sleep(.05)
            now = scan_status.read_json(run.progress_file)
            if now.get("updated_at", 0) > before["updated_at"]:
                return now
        raise AssertionError("progress.json was not updated")

    def silent():
        run._begin("scan_import")
        run._share(.4, "Panorama 3/9")
        assert updates()["stage_percent"] == 40
        run._draw_progress("level_1 (1/2)")
        assert updates()["detail"] == "level_1 (1/2)"
        raise ValueError("stop")

    monkeypatch.setattr(run, "_run", silent)
    with pytest.raises(ValueError, match="stop"):
        run.run()
    last = run.progress_file.read_bytes()
    time.sleep(.3)
    assert run.progress_file.read_bytes() == last  # nothing is written after the end of the run


def test_least_floor_of_a_storey_follows_the_size_of_the_scan():
    from samcloud.scan_cad.levels import storey_area

    def floors(*areas):  # one point per 10 cm square
        return np.concatenate([np.full(round(area * 100), 3. * level) for level, area in enumerate(areas)])

    assert storey_area(floors(12), .1, .05, 25.) == pytest.approx(3)  # one room
    assert storey_area(floors(5), .1, .05, 25.) == 2  # never less than the absolute floor
    assert storey_area(floors(80, 60, 5), .1, .05, 25.) == pytest.approx(20)  # a house: the landing is no storey
    assert storey_area(floors(900, 40), .1, .05, 25.) == 25  # a school keeps the value of the profile
    assert storey_area(np.empty(0), .1, .05, 25.) == 25


def test_every_interruption_continues_with_the_same_result(tmp_path, monkeypatch, detectors):
    project = _project(tmp_path / "scan", monkeypatch)
    monkeypatch.setattr(scan_run.ScanRun, "_drawings", lambda self, class_set: self._stage(
        "DXF/IFC", None, [], lambda: True, optional=True))
    save, stopped = scan_run.ScanRun._save, set()

    def save_and_stop(self):
        save(self)
        for name, entry in self.state["stages"].items():
            if entry["done"] and name not in stopped:
                stopped.add(name)
                raise KeyboardInterrupt  # the process ends right after (or, for the import, inside) this stage

    monkeypatch.setattr(scan_run.ScanRun, "_save", save_and_stop)
    imports = []
    original = scan_run.import_scan
    monkeypatch.setattr(scan_run, "import_scan", lambda *a, **k: imports.append(1) or original(*a, **k))
    monkeypatch.setattr(ColourLabeler, "fail_after", 7)  # and once in the middle of the classification
    for _ in range(20):
        try:
            assert scan_run.main(["--project", str(project)]) == 0
            break
        except KeyboardInterrupt:
            if ColourLabeler.calls > 7:
                ColourLabeler.fail_after = None
    else:
        pytest.fail("the run never finished")
    assert stopped == set(STAGES) and len(imports) == 1
    first = (project / "products" / "classified" / "classified.las").read_bytes()

    called = []
    monkeypatch.setattr(scan_run, "publish", lambda *a: called.append(1) or publish(*a))
    calls = ColourLabeler.calls
    assert scan_run.main(["--project", str(project)]) == 0  # nothing left to do
    assert not called and ColourLabeler.calls == calls

    whole = _project(tmp_path / "whole", monkeypatch)
    assert scan_run.main(["--project", str(whole)]) == 0
    second = laspy.read(whole / "products" / "classified" / "classified.las")
    resumed = laspy.read(project / "products" / "classified" / "classified.las")
    assert np.array_equal(second.points.array, resumed.points.array)
    assert first == (project / "products" / "classified" / "classified.las").read_bytes()

    config = yaml.safe_load((project / "project.samcloud.yml").read_text(encoding="utf-8"))
    config["acquisition"]["scan"]["grid_indoor_m"] = .03  # a changed grid repeats the import and what follows
    (project / "project.samcloud.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert scan_run.main(["--project", str(project)]) == 0
    assert len(imports) == 3 and len(called) == 2
    assert len(laspy.read(project / "products" / "classified" / "classified.las").points) < len(second.points)


def test_two_zones_flags_and_ids_reach_the_final_cloud(tmp_path, monkeypatch, detectors):
    stations = {"Entrance – East": "indoor"}
    project = _project(tmp_path / "scan", monkeypatch, scene="outdoor", stations=stations)
    monkeypatch.setattr(scan_run.ScanRun, "_drawings", lambda *_: None)
    assert scan_run.main(["--project", str(project)]) == 0
    las = laspy.read(project / "products" / "classified" / "classified.las")
    result = project / "products" / "scan_classes" / scan_run.TILING / "scan_1cm.laz"
    scan = laspy.read(result)
    zone, flags = np.asarray(las["zone"]), np.asarray(las["flags"])
    assert set(np.unique(zone)) >= {1, 2}
    kept = flags == 0
    assert np.array_equal(np.asarray(las.classification)[kept], np.asarray(scan.classification)[kept])
    scan["flags"][:1000] = 2  # moving persons: they stay in the cloud without a class and without an object
    scan["instance_id"][:1000] = 1
    scan.write(result)
    publish(project, scan_run.TILING, "indoor", lambda _share: None)
    las = laspy.read(project / "products" / "classified" / "classified.las")
    assert (np.asarray(las.classification)[:1000] == 1).all() and not np.asarray(las["instance_id"])[:1000].any()

    from samcloud.classification.custom import cloud_classes, load_project_classes
    from samcloud.engine.export_las import _ply_chunks, read_ply_header

    ply = project / "products" / "classified" / "classified.ply"
    with ply.open("rb") as handle:
        points = next(_ply_chunks(handle, *read_ply_header(ply), 10 ** 7)).copy()
    codes = np.array(cloud_classes(project)["las_codes"]["indoor"])
    assert np.array_equal(codes[points["scalar_class"]], np.asarray(las.classification))
    assert len(cloud_classes(project)["indoor"]) > len(load_project_classes(project)["indoor"])  # both class sets
    origin = json.loads((project / "products" / "scan_origin.json").read_text())["origin"]
    local = np.column_stack([points[axis] for axis in "xyz"]).astype(np.float64)
    assert np.abs(local + origin - las.xyz).max() < .001


def test_persons_are_searched_with_the_coarse_tiling_too(tmp_path, monkeypatch, detectors):
    from samcloud.scan.panoramas import ScanWorkspace
    from samcloud.scan.persons import shown_as_person

    monkeypatch.setattr(scan_run, "TILING", "coarse")
    monkeypatch.setattr(scan_run.ScanRun, "_drawings", lambda *_: None)
    project = _project(tmp_path / "scan", monkeypatch)
    assert scan_run.main(["--project", str(project)]) == 0
    folder = project / "products" / "scan_classes" / "coarse"
    cells = SimpleNamespace(**{name: np.load(folder / "cells" / f"{name}.npy") for name in ("xyz", "station")})
    assert len(shown_as_person(cells, ScanWorkspace(project))) > 50


def test_persons_stay_pixelated_and_missing_masks_hide_the_picture(tmp_path, monkeypatch, detectors):
    project = _project(tmp_path / "scan", monkeypatch)
    monkeypatch.setattr(scan_run.ScanRun, "_drawings", lambda *_: None)
    assert scan_run.main(["--project", str(project)]) == 0
    payload = cameras.camera_payload(project)
    assert payload["scan"] and [c["scene"] for c in payload["cameras"]] == ["indoor", "indoor"]
    assert all(0 <= c["unknown_share"] <= 1 and c["points"] > 0 for c in payload["cameras"])
    raw = project / "products" / "dense" / "images"
    persons = {name: int(_person(cv2.imread(str(raw / name))).sum()) for name in
               (p.relative_to(raw).as_posix() for p in raw.rglob("*.jpg"))}
    assert max(persons.values()) > 500
    for index, camera in enumerate(payload["cameras"]):
        picture = cv2.imdecode(np.frombuffer(cameras.camera_thumbnail(project, camera["id"], 2048), np.uint8), 1)
        assert picture.shape[1] == 2 * picture.shape[0]
        assert not (picture == 0).all(axis=2).any()  # the cube faces cover the whole panorama
        assert _person(picture).sum() < 20
        original = _painted(scan_fixtures.CAMERAS[index], scan_fixtures.unit(scan_fixtures.ROOM_ROTATIONS[1 - index]))
        same = np.abs(picture.astype(np.int16) - original).max(axis=2) < 25
        assert same.mean() > .95  # upright, not mirrored, without seams

    from samcloud.assistant.visual.privacy_masks import privacy_image
    from samcloud.share.export import scan_package

    name = max(persons, key=persons.get)
    source = cv2.imread(str(raw / name))
    provider = privacy_image(project, raw / name, source)
    assert provider is not None and _person(provider).sum() < 20

    shutil.copy(raw / name, tmp_path / "leak.jpg")
    assert scan_package(tmp_path)  # a scan image in a share package is reported

    index = privacy_masks._index_path(project)
    index.write_text("{}", encoding="utf-8")
    assert privacy_image(project, raw / name, source) is None
    with pytest.raises(FileNotFoundError):
        cameras.camera_thumbnail(project, payload["cameras"][0]["id"], 640)


def test_scan_command_and_photo_command(tmp_path, monkeypatch):
    manager = ProcessingManager(state)
    command = manager._pipeline_command(tmp_path, {"acquisition": {"type": "scan"}}, "scan")
    assert command[1:4] == ["-m", "samcloud.scan.run", "--project"]
    photo = manager._pipeline_command(tmp_path, {"acquisition": {"type": "camera"}, "settings": {}}, "without")
    assert "samcloud.scan.run" not in photo


def test_foreign_workspace_is_never_replaced(tmp_path, monkeypatch, detectors):
    project = _project(tmp_path / "scan", monkeypatch)
    keep = project / "products" / "dense" / "fused.ply"
    keep.write_bytes(b"photos")
    assert scan_run.main(["--project", str(project)]) == 1
    assert keep.read_bytes() == b"photos"


@pytest.mark.parametrize("slam", [False, True], ids=["tls", "slam"])
def test_only_the_same_import_made_by_hand_is_used(tmp_path, monkeypatch, detectors, slam):
    project = _project(tmp_path / "scan", monkeypatch, slam=slam)
    run = scan_run.ScanRun(project)
    scan_run.import_scan(run.files, project, grids={"indoor": .02, "outdoor": .01})  # no station is outdoors
    scenes, report_path = {"default": "indoor"}, project / "reports" / "scan_import_report.json"
    stored = report_path.read_text(encoding="utf-8")

    inspection = inspect(run.files)
    fewer = {**inspection, "precheck": {"stations": inspection["precheck"]["stations"][:1]}}

    def refused(name, scenes=scenes, inspection=inspection, **request):
        report = json.loads(stored)
        report["request"].update(request)
        report_path.write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(FileExistsError, match=re.escape(f"({name})")):
            run._adopt_import(inspection, scenes)
        report_path.write_text(stored, encoding="utf-8")

    refused("scan type", inspection={**inspection, "mode": "other"})
    refused("2 instead of 1 stations", inspection=fewer)
    refused("indoor/outdoor", scenes={"default": "indoor", "1": "outdoor"})
    refused("partial import", stations=[0])
    refused("view plan", view_plan="other")
    run.scan["grid_indoor_m"] = .01
    refused("grid")
    run.scan["grid_indoor_m"] = .02
    source = Path(run.files[0])
    times = source.stat()
    os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns + 10 ** 9))
    refused("files")
    assert "Scan import" not in run.state["stages"]
    os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns))
    run._adopt_import(inspection, scenes)
    assert run.state["stages"]["Scan import"]["done"]


def test_failed_side_stages_are_shown_and_new_rules_need_no_sam(tmp_path, monkeypatch, detectors):
    from samcloud.assistant.visual import privacy_masks as masks
    from samcloud.drone import checkpoints
    from samcloud.engine import pipeline
    from samcloud.viewer import potree

    project = _project(tmp_path / "scan", monkeypatch)
    monkeypatch.setattr(scan_run.ScanRun, "_drawings", lambda self, _set: self._stage(
        "DXF/IFC", None, [], lambda: None, optional=True))
    survey = project / "control_points" / "control_points.csv"
    survey.write_text("P1,0,0,0\n", encoding="utf-8")

    def broken(error):
        def work(*_args, **_options):
            raise error
        return work

    with monkeypatch.context() as patch:
        patch.setattr(potree, "ensure_potree", broken(ModuleNotFoundError("no converter")))
        patch.setattr(masks, "ensure_privacy_masks", lambda *_a, **_k: {
            "built": 1, "reused": 0, "missing": ["a.jpg", "b.jpg"], "reason": "GPU full"})
        patch.setattr(checkpoints, "evaluate_checkpoints", broken(KeyError("P1")))
        patch.setattr(pipeline, "_lines3d_stage", lambda _args, _products, summary, *_: summary.settings.update(
            lines3d={"error": "no lines"}))
        patch.setattr(classify.Classifier, "export_full", broken(OSError("disk full")))
        assert scan_run.main(["--project", str(project)]) == 0
    assert (project / "products" / "classified" / "classified.las").is_file()
    problems = scan_status.problems(project, "refinement")
    assert {name: entry["error"] for name, entry in problems.items()} == {
        "Viewer cloud": "no converter", "Privacy masks": "2 scan images have no privacy mask and are not shown: GPU full",
        "Checkpoints": "'P1'", "3D lines": "no lines"}
    assert scan_status.problems(project, "export")["Full resolution cloud"]["error"] == "disk full"
    summary = (project / "reports" / "run_summary.txt").read_text(encoding="utf-8")
    assert "WARNING" in summary and "disk full" in summary and "no converter" in summary

    def learned() -> dict:
        rates = json.loads((tmp_path / "rates.json").read_text(encoding="utf-8"))["profiles"]["scan_tiles"]
        return {name: rates[name] for name in ("scan_import", "classification", "scan_cloud")}

    survey.unlink()
    rates = learned()
    calls, voted = ColourLabeler.calls, []
    original = classify.Classifier.vote
    monkeypatch.setattr(classify.Classifier, "vote", lambda *a, **k: voted.append(1) or original(*a, **k))
    assert scan_run.main(["--project", str(project)]) == 0  # only the failed stages
    assert not any(scan_status.problems(project, step) for step in scan_status.STEPS)
    assert ColourLabeler.calls == calls and not voted
    assert learned() == rates  # finished stages take no time, that is no speed
    assert "disk full" not in (project / "reports" / "run_summary.txt").read_text(encoding="utf-8")

    before = _state(project)["Classified cloud"]["input"]
    monkeypatch.setattr(scan_run, "RESULTS_VERSION", scan_run.RESULTS_VERSION + 1)
    monkeypatch.setattr(scan_run, "publish", broken(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        scan_run.main(["--project", str(project)])
    assert voted and ColourLabeler.calls == calls  # new votes and rules from the stored SAM evidence
    assert not _state(project)["DXF/IFC"]["done"]  # the drawings of the old classes do not count as finished
    monkeypatch.setattr(scan_run, "publish", publish)
    assert scan_run.main(["--project", str(project)]) == 0
    assert _state(project)["Classified cloud"]["input"] != before and _state(project)["DXF/IFC"]["done"]


def test_failed_storeys_are_named_and_new_drawings_are_reviewed_again(tmp_path, monkeypatch, detectors):
    project = _project(tmp_path / "scan", monkeypatch)
    for old in ("dxf/export/old_clean.dxf", "bim/site/old.ifc"):  # drawings of an earlier run
        (project / "products" / old).parent.mkdir(parents=True, exist_ok=True)
        (project / "products" / old).write_text("old", encoding="utf-8")
    answer, reviews = {}, []

    def command(*_args, **_options):
        if "report" in answer:
            (project / "reports" / "scan_cad.json").write_text(json.dumps(answer["report"]), encoding="utf-8")
        return SimpleNamespace(returncode=answer["code"])

    def review(_self):
        reviews.append(1)
        raise ModuleNotFoundError("no provider")

    def draw(site, code, report=None):
        answer.clear()
        answer.update(code=code, **({} if report is None else {"report": report}))
        monkeypatch.setattr(scan_run.ScanRun, "_site_drawing", site)
        run = scan_run.ScanRun(project)
        run._drawings("indoor")
        run._note_problems()
        return _state(project)

    def broken(_self):
        raise ModuleNotFoundError("samcloud.scan_cad")

    monkeypatch.setattr(scan_run.subprocess, "run", command)
    monkeypatch.setattr(scan_run.ScanRun, "_ai_review", review)
    stages = draw(broken, 1, {"levels": {"level_1": "done", "level_2": "failed (exit 3)"}, "outdoor": "failed: no ground",
                              "building": {"written": False, "reason": "no common frame"}})
    assert stages["DXF/IFC"]["finished"] == ["level_1"]
    assert stages["DXF/IFC"]["failed"] == ["level_2", "outdoor", "building", "site plan"]
    assert stages["AI review"]["error"] == "no provider" and len(reviews) == 1
    assert home._dxf_ifc_step(project)["status"] == "partial"

    good = {"levels": {"level_1": "done", "level_2": "done"}, "outdoor": "no outdoor zone", "building": None}
    monkeypatch.setattr(scan_run.ScanRun, "_ai_review", lambda _self: reviews.append(1))
    stages = draw(lambda _self: None, 0, good)
    assert stages["DXF/IFC"]["done"] and stages["AI review"]["done"] and len(reviews) == 2
    assert home._dxf_ifc_step(project)["status"] == "completed"
    draw(lambda _self: None, 0, good)
    assert len(reviews) == 2  # nothing new
    state = json.loads((project / "products" / "scan_run.json").read_text(encoding="utf-8"))
    state["stages"]["DXF/IFC"]["done"] = False
    (project / "products" / "scan_run.json").write_text(json.dumps(state), encoding="utf-8")
    (project / "reports" / "run_summary.txt").write_text("Summary\n", encoding="utf-8")
    draw(lambda _self: None, 0, {**good, "seconds": {}, "outdated_storeys": {"drawings": None, "levels": {}, "edits_not_applied": {"level_3": "X:/aside"}}})
    assert len(reviews) == 3  # new drawings, new review
    summary = (project / "reports" / "run_summary.txt").read_text(encoding="utf-8")
    assert "the edits of level_3 belong to other storeys now and were not applied; they are kept in products/assistant/deleted" in summary

    state["stages"]["DXF/IFC"]["done"] = False
    (project / "products" / "scan_run.json").write_text(json.dumps(state), encoding="utf-8")
    stages = draw(lambda _self: None, 1)  # the package is missing: the old scan_cad.json says nothing about this run
    assert stages["DXF/IFC"]["error"] and stages["DXF/IFC"]["finished"] == [] and len(reviews) == 3
    assert home._dxf_ifc_step(project)["status"] == "failed"



@pytest.mark.parametrize("status, site, finished", [
    ("completed", None, True), ("failed", None, False), ("incomplete", None, False),
    ("completed", {"status": "completed"}, True), ("completed", {"status": "incomplete"}, False), ("completed", {}, False)])
def test_an_unfinished_ai_review_is_tried_again(tmp_path, monkeypatch, status, site, finished):
    """The storey job succeeds although its review could not run (GPU full): the stage must not count as done."""
    def review():
        return _review(tmp_path, monkeypatch, status, lambda *_: None if site is None else {"level": "site", "ai_review": site})

    if finished:
        assert review()
    else:
        with pytest.raises(scan_run.StageError):
            review()


def _review(tmp_path, monkeypatch, status, site_review):
    from samcloud.app import dxf_controller
    from samcloud.dxf import ai_review
    from samcloud.engine import auto_dxf

    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(ai_review, "run_override", lambda *_: True)
    monkeypatch.setattr(ai_review, "resolve_settings", lambda **_: None)
    monkeypatch.setattr(ai_review, "check_active", lambda *_: (True, ""))
    monkeypatch.setattr(ai_review, "pin_run_model", lambda *_: ("ollama", "m"))
    monkeypatch.setattr(dxf_controller, "DxfPageController", lambda _p: SimpleNamespace(runner=None, las_path=None))
    monkeypatch.setattr(auto_dxf, "select_levels", lambda _c: ["level_1"])
    monkeypatch.setattr(auto_dxf, "_combine_metrics", lambda *_: None)

    def job(*_args, **_kwargs):
        (tmp_path / "reports" / "dxf_run_metrics.json").write_text(
            json.dumps({"level": "level_1", "ai_review": {"status": status}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(auto_dxf, "_run_job", job)
    stage = SimpleNamespace(project=tmp_path, reports=tmp_path / "reports", progress_file=tmp_path / "reports" / "progress.json",
                            _site_review=site_review, _draw_progress=lambda _detail: None, progress_lock=threading.Lock())
    return scan_run.ScanRun._ai_review(stage)


def test_a_broken_site_review_keeps_the_reviews_of_the_storeys(tmp_path, monkeypatch):
    def broken(*_args):
        raise ModuleNotFoundError("samcloud.scan_cad")

    with pytest.raises(scan_run.StageError, match="site"):
        _review(tmp_path, monkeypatch, "completed", broken)
    result = json.loads((tmp_path / "reports" / "auto_dxf.json").read_text(encoding="utf-8"))
    assert result["failed_levels"] == ["site"] and [r["level"] for r in result["ai_review"]] == ["level_1"]
