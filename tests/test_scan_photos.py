# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photos of a laser scan in the share package: true poses for every view plan, only pixelated copies."""

import json

import cv2
import numpy as np
import pytest

import scan_fixtures
from samcloud.assistant.visual import privacy_masks
from samcloud.scan.import_scan import import_scan
from samcloud.share import export, photos
from test_privacy_orientation import kept_detail, textured
from test_share_photos import _project

PERSON = ((0, 0, 190), (70, 70, 255))  # BGR, a texture between two reds
VISIBLE = {1: (0, 255, 0), 2: (255, 0, 0), 3: (0, 255, 255), 5: (255, 255, 0)}  # marks that are not red


def _red(image):
    pixels = image.astype(int)
    return (pixels[..., 2] > 170) & (pixels[..., 1] < 90) & (pixels[..., 0] < 90)


class _Labeler:
    def __init__(self, names, _prompts):
        self.class_names = names

    def label_image_scores(self, image):
        pixels = image[..., ::-1] if isinstance(image, np.ndarray) else cv2.imread(str(image))
        labels = _red(pixels).astype(np.uint8) if self.class_names[0] == "person" else np.zeros(pixels.shape[:2], np.uint8)
        return labels, labels.astype(np.float32)


@pytest.fixture
def scan(tmp_path, monkeypatch):
    monkeypatch.setattr(privacy_masks, "_make_labeler", _Labeler)
    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 99.)
    plain = scan_fixtures._panorama

    def with_person(*args, **options):
        picture = plain(*args, **options)
        y = picture.shape[0] // 2
        picture[y:y + 130, 215:300] = textured(130, 85, *PERSON)  # crosses the border of two views
        return picture

    monkeypatch.setattr(scan_fixtures, "_panorama", with_person)

    def build(plan="cubemap", **options):
        source = scan_fixtures.write_rooms(tmp_path / "secret_site.e57", **options)
        import_scan([source], tmp_path / "project", grids={"indoor": .02, "outdoor": .02}, workers=2, view_plan=plan)
        return tmp_path / "project"

    return build


@pytest.mark.parametrize("plan, options, kinds", [
    ("cubemap", {}, ["tls", "tls"]), ("rings", {}, ["tls", "tls"]), ("cubemap", {"pinhole": True}, ["tls"] * 3),
    ("cubemap", {"slam": True}, ["slam"] * 6)], ids=["cube", "rings", "pinhole", "slam"])
def test_shared_scan_photos_have_true_poses_and_no_person(tmp_path, scan, plan, options, kinds):
    project, package = scan(plan, **options), tmp_path / "package"
    assert photos.add_photos(project, package, [], lambda *_: None, lambda: None) == {"included": len(kinds), "withheld": 0}
    listing = (package / "data" / "photos.json").read_text(encoding="utf-8")
    listed = json.loads(listing)["cameras"]
    assert [camera["kind"] for camera in listed] == kinds
    assert [camera["projection"] for camera in listed] == ["spherical"] * (len(kinds) - bool(options.get("pinhole"))) + (
        ["perspective"] if options.get("pinhole") else [])
    assert "secret" not in listing and "Pano" not in listing and export.scan_package(package) == []
    originals = {path.read_bytes() for path in (project / "products" / "dense" / "images").rglob("*.jpg")}
    origin = np.array(json.loads((project / "products" / "scan_origin.json").read_text(encoding="utf-8"))["origin"])

    renderer, errors = photos.PhotoRenderer(), []
    for camera, shot in zip(listed, photos.project_shots(project)):
        path = package / "data" / camera["image"]
        assert path.read_bytes() not in originals
        private = cv2.imread(str(path))
        clear = renderer.image(shot)
        if _red(clear).sum() > 2000:
            assert kept_detail(clear, private, _red(clear)) < .1
        world = np.array(camera["position"]) + origin - scan_fixtures.LV95
        assert min(np.linalg.norm(scan_fixtures.CAMERAS - world, axis=1)) < (.61 if options.get("slam") else 1e-3)
        for number, colour in VISIBLE.items():
            mark = scan_fixtures.MARKS[number]
            if scan_fixtures.cast(world, (mark - world)[None])[0] < 1 - 1e-6:
                continue
            u, v = _project(camera, mark + scan_fixtures.LV95 - origin, private.shape[1], private.shape[0])
            margin = private.shape[0] * .2 if camera["projection"] == "spherical" else 30  # a mark is stretched near the poles
            if not (30 < u < private.shape[1] - 30 and margin < v < private.shape[0] - margin):
                continue
            window = private[int(v) - 30:int(v) + 30, int(u) - 30:int(u) + 30]
            rows, columns = np.nonzero((np.abs(window.astype(int) - colour) < 70).all(axis=2))
            if len(rows) < 700:  # partly behind another mark, the person or the tripod mask (whole: 900 pixels)
                continue
            errors.append(np.hypot(columns.mean() + int(u) - 30 + .5 - u, rows.mean() + int(v) - 30 + .5 - v))
    assert len(errors) >= len(kinds) and max(errors) < 3  # of 4096: 0.3 degrees


def test_scan_photo_without_mask_is_withheld_and_masks_are_shared_with_the_viewer(tmp_path, scan, monkeypatch):
    project = scan()
    names = list(json.loads((project / "products" / "scan_views.json").read_text(encoding="utf-8"))["images"])
    status = privacy_masks.ensure_privacy_masks(project, names[:7])  # as the scan run does: by view name
    assert status["built"] == 7
    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: .5)  # none can be built any more
    result = photos.add_photos(project, tmp_path / "package", [], lambda *_: None, lambda: None)
    assert result == {"included": 1, "withheld": 1}
    assert len(list((tmp_path / "package").rglob("*.jpg"))) == 2
