# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photos of a project share: only pixelated copies without metadata, correct poses, selection, unchanged package without photos."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pycolmap
import pytest
import yaml
from PIL import Image

from samcloud.acquisition.panorama import CUBEMAP_FACE_NAMES, equirectangular_to_cubemap
from samcloud.assistant.visual import privacy_masks
from samcloud.colmap.alignment import panorama_rig_config
from samcloud.share import export, job, photos, project
from test_share_export import make_project
from test_privacy_orientation import kept_detail, save_with_orientation, textured
from test_share_project import _fake_converter

PERSON = (40, 40, 250)  # BGR; the fake segmentation calls saturated red a person and saturated blue a screen
SCREEN = (250, 40, 40)
GPS_MARK = b"SECRETGPSDATA"


class _FakeLabeler:
    def __init__(self, class_names: list[str]) -> None:
        self.class_names = class_names

    def label_image_scores(self, image):
        pixels = (image[..., ::-1] if isinstance(image, np.ndarray) else cv2.imread(str(image))).astype(int)
        blue, green, red = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        hit = {"person": (red > 180) & (blue < 90) & (green < 90), "screen": (blue > 180) & (red < 90) & (green < 90)}.get(self.class_names[0])
        labels = np.zeros(pixels.shape[:2], np.uint8) if hit is None else hit.astype(np.uint8)
        return labels, labels.astype(np.float32)


@pytest.fixture
def segmentation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(privacy_masks, "_make_labeler", lambda names, _prompts: _FakeLabeler(names))
    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 99.0)


def _save_with_exif(path: Path, bgr: np.ndarray) -> None:
    exif = Image.Exif()
    exif[0x010F] = "CameraMaker"
    exif[0x9286] = GPS_MARK.decode()
    exif.get_ifd(0x8825)[1] = "N"
    exif.get_ifd(0x8825)[2] = (47.0, 1.0, 2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(bgr[..., ::-1]).save(path, quality=95, exif=exif, comment=GPS_MARK)


def _noise(height: int, width: int) -> np.ndarray:
    small = np.random.default_rng(1).integers(90, 170, (height // 8, width // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def _write_model(directory: Path, entries: list[tuple[str, pycolmap.Camera, pycolmap.Rigid3d]]) -> None:
    model = pycolmap.Reconstruction()
    for index, (name, camera, cam_from_world) in enumerate(entries, start=1):
        if camera.camera_id not in model.cameras:
            model.add_camera_with_trivial_rig(camera)
        model.add_image_with_trivial_frame(pycolmap.Image(name=name, camera_id=camera.camera_id, image_id=index), cam_from_world)
    target = directory / "products" / "sparse" / "0"
    target.mkdir(parents=True)
    model.write(target)


def _set_capture(directory: Path, kind: str) -> None:
    path = directory / "project.samcloud.yml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["acquisition"] = {"type": kind, "sources": {"image_directory": "inputs/images"}}
    path.write_text(yaml.safe_dump(document), encoding="utf-8")


def _looking(position: list[float], degrees: float) -> pycolmap.Rigid3d:
    """Level camera at ``position`` that looks ``degrees`` counter-clockwise from +y."""
    a = np.radians(degrees)
    forward, right = np.array([-np.sin(a), np.cos(a), 0]), np.array([np.cos(a), np.sin(a), 0])
    world_from_cam = np.stack([right, [0, 0, -1], forward], axis=1)
    return pycolmap.Rigid3d(pycolmap.Rotation3d(world_from_cam), np.array(position, float)).inverse()


def drone_project(root: Path, count: int = 3) -> Path:
    """A shareable project with ``count`` distorted photos (person, screen with an AprilTag on it, EXIF with GPS)."""
    directory = make_project(root, "demo", points=400)
    _set_capture(directory, "drone_gps")
    dxf = directory / "products" / "dxf" / "export"
    dxf.mkdir(parents=True)
    drawing = ezdxf.new()
    drawing.modelspace().add_line((10.5, 20.5), (11.5, 21.5))
    drawing.saveas(dxf / "demo_Site_clean.dxf")
    bim = directory / "products" / "bim" / "site"
    bim.mkdir(parents=True)
    (bim / "model.glb").write_bytes(b"glTF")
    (bim / "props.json").write_text(json.dumps({"elements": {"id": {"ifc_class": "IfcRoof"}}}), encoding="utf-8")
    camera = pycolmap.Camera(camera_id=1, model="OPENCV", width=800, height=600, params=[600, 600, 400, 300, 0.05, -0.02, 0, 0])
    entries = []
    for index in range(count):
        name = f"DJI_20260101_{index:04d}.JPG"
        image = _noise(600, 800)
        cv2.rectangle(image, (100, 200), (180, 420), PERSON, -1)
        cv2.rectangle(image, (420, 180), (640, 340), SCREEN, -1)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        tag = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(dictionary, 7, 80), 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        image[208:312, 478:582] = tag[..., None]
        _save_with_exif(directory / "inputs" / "images" / name, image)
        entries.append((name, camera, _looking([index * 5.0, 0, 2], 0)))
    _write_model(directory, entries)
    return directory


def panorama_project(root: Path, *, keep_source: bool) -> tuple[Path, np.ndarray]:
    """Two 360 positions whose panorama shows a person at one known spot and a green dot at another."""
    directory = make_project(root, "sphere", with_cloud=False)
    _set_capture(directory, "panorama_360")
    panorama = _noise(512, 1024)
    cv2.circle(panorama, (700, 200), 9, (40, 250, 40), -1)
    cv2.rectangle(panorama, (240, 230), (275, 330), PERSON, -1)  # over the edge of two cube faces
    size, entries, manifest = 256, [], []
    for index in range(2):
        source = directory / "inputs" / "panorama_frames" / f"frame_{index:06d}.jpg"
        if keep_source:
            _save_with_exif(source, panorama)
        manifest.append({"source_id": f"panorama_{index:06d}", "source_path": str(source)})
        rig_from_world = _looking([3.0 * index, 1, 1.5], 30)
        for name, face in equirectangular_to_cubemap(panorama, size).items():
            path = directory / "inputs" / "cubemap" / name / f"panorama_{index:06d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), face, [cv2.IMWRITE_JPEG_QUALITY, 98])
        for number, sensor in enumerate(panorama_rig_config(size)[0]["cameras"], start=1):
            w, x, y, z = sensor.get("cam_from_rig_rotation", [1, 0, 0, 0])
            face_from_rig = pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([x, y, z, w])), np.zeros(3))
            entries.append((f"{sensor['image_prefix']}panorama_{index:06d}.jpg",
                            pycolmap.Camera(camera_id=number, model="PINHOLE", width=size, height=size, params=sensor["camera_params"]),
                            face_from_rig * rig_from_world))
    (directory / "inputs" / "panorama_manifest.json").write_text(json.dumps({"panoramas": manifest}), encoding="utf-8")
    _write_model(directory, entries)
    return directory, panorama


def _add(directory: Path, package: Path) -> dict[str, int]:
    return photos.add_photos(directory, package, ["site"], lambda _fraction, _message: None, lambda: None)


def _build(directory: Path, root: Path, *, with_photos: bool) -> tuple[Path, dict]:
    package = root / ("with" if with_photos else "without") / "package"
    result = project.build_project_package(directory, package, config={}, progress_for_phase=lambda _index: (lambda *_args: None),
                                           check=lambda: None, max_points=200, converter=_fake_converter(root), photos=with_photos)
    return package, result


def test_package_has_only_pixelated_photos_without_metadata(tmp_path: Path, segmentation: None) -> None:
    directory = drone_project(tmp_path)
    package, result = _build(directory, tmp_path, with_photos=True)
    assert result["photos"] == {"included": 3, "withheld": 0}
    originals = {path.read_bytes() for path in (directory / "inputs" / "images").iterdir()}
    found = sorted((package / "data" / "photos").iterdir())
    assert [path.name for path in found] == [f"000{number}{suffix}.jpg" for number in (1, 2, 3) for suffix in ("", "_s")]
    for path in (item for item in package.rglob("*") if item.is_file()):
        data = path.read_bytes()
        assert data not in originals and GPS_MARK not in data and b"DJI_2026" not in data, path
    for path in found:
        with Image.open(path) as image:
            assert not image.getexif() and "comment" not in image.info
        assert export._jpeg_is_bare(path.read_bytes())
    listing = (package / "data" / "photos.json").read_text(encoding="utf-8")
    assert "demo" not in listing and "DJI" not in listing and str(tmp_path) not in listing
    assert export.scan_package(package) == []


def test_person_and_screen_are_pixelated_but_the_apriltag_stays(tmp_path: Path, segmentation: None) -> None:
    directory = drone_project(tmp_path, 1)
    shot = photos.project_shots(directory)[0]
    renderer = photos.PhotoRenderer()
    clear = renderer.image(shot)
    assert privacy_masks.ensure_privacy_masks(directory, [str(path) for path in shot.images])["status"] == "ok"
    private = photos.private_photo(directory, shot, renderer)
    changed = np.abs(private.astype(int) - clear.astype(int)).sum(axis=2) > 0
    red = (clear[..., 2] > 180) & (clear[..., 0] < 90)
    rim = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) == 1
    assert red.sum() > 10_000 and changed[rim].mean() > 0.9  # the outline of the person is gone
    from samcloud.control_points.apriltags import detect_apriltags_in_image

    assert [tag.tag_id for tag in detect_apriltags_in_image(private, "")] == [7]


@pytest.mark.parametrize("failure", ["no_gpu", "one_image", "stale"])
def test_photo_without_valid_mask_is_left_out(tmp_path: Path, segmentation: None, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    directory = drone_project(tmp_path)
    if failure == "no_gpu":
        monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 0.5)
    elif failure == "one_image":
        original, seen = _FakeLabeler.label_image_scores, []

        def label(self, path):
            if self.class_names == ["person"]:
                seen.append(1)
                if len(seen) == 2:
                    raise RuntimeError("model failed")
            return original(self, path)

        monkeypatch.setattr(_FakeLabeler, "label_image_scores", label)
    else:
        monkeypatch.setattr(photos, "MAX_PHOTOS", 3)
        real = privacy_masks.ensure_privacy_masks

        def then_change(*args, **kwargs):
            status = real(*args, **kwargs)
            _save_with_exif(directory / "inputs" / "images" / "DJI_20260101_0002.JPG", _noise(600, 800))
            return status

        monkeypatch.setattr(privacy_masks, "ensure_privacy_masks", then_change)
    package, result = _build(directory, tmp_path, with_photos=True)
    included = {"no_gpu": 0, "one_image": 2, "stale": 2}[failure]
    assert result["photos"] == {"included": included, "withheld": 3 - included}
    assert len(list(package.glob("data/photos/*.jpg"))) == 2 * included
    assert (package / "js" / "photo_viewer.js").is_file() == bool(included)


def test_cancel_stops_the_mask_build(tmp_path: Path, segmentation: None) -> None:
    directory = drone_project(tmp_path)

    def check() -> None:
        if (privacy_masks.cache_dir(directory)).is_dir():
            raise export.ShareCancelled()

    with pytest.raises(export.ShareCancelled):
        photos.add_photos(directory, tmp_path / "package", [], lambda *_args: None, check)
    assert not (tmp_path / "package").exists()


def test_scan_rejects_foreign_photos_and_metadata(tmp_path: Path) -> None:
    root = tmp_path / "package"
    folder = root / "data" / "photos"
    folder.mkdir(parents=True)
    good = photos._jpeg(_noise(80, 80), 80)
    (folder / "0001.jpg").write_bytes(good)
    (folder / "0001_s.jpg").write_bytes(good)
    photos.write_camera_list(root, [{"image": "photos/0001.jpg", "preview": "photos/0001_s.jpg"}], {})
    assert export.scan_package(root) == []
    (folder / "0002.jpg").write_bytes(good)
    assert export.scan_package(root) == ["image file: data/photos/0002.jpg"]
    (folder / "0002.jpg").unlink()
    for bad in (good + b"trailer", good[:2] + b"\xff\xfe\x00\x05abc" + good[2:], b"\x89PNG"):
        (folder / "0001.jpg").write_bytes(bad)
        assert export.scan_package(root) == ["photo with metadata: data/photos/0001.jpg"]
    _save_with_exif(folder / "0001.jpg", _noise(80, 80))
    assert export.scan_package(root) == ["photo with metadata: data/photos/0001.jpg"]


def _project(camera: dict, point: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Pixel of a cloud point in a photo, only from the documented camera list."""
    x, y, z = pycolmap.Rotation3d(np.array(camera["rotation"])).matrix().T @ (point - np.array(camera["position"]))
    if camera["projection"] == "spherical":
        return (np.arctan2(x, z) / (2 * np.pi) + 0.5) * width, (0.5 - np.arcsin(-y / np.linalg.norm([x, y, z])) / np.pi) * height
    half = np.tan(np.radians(camera["fov"]) / 2)
    return (x / z / half[0] + 1) / 2 * width, (y / z / half[1] + 1) / 2 * height


@pytest.mark.parametrize("keep_source", [True, False])
def test_sphere_shows_a_known_point_in_the_expected_direction(tmp_path: Path, segmentation: None, keep_source: bool) -> None:
    directory, panorama = panorama_project(tmp_path, keep_source=keep_source)
    package = tmp_path / "package"
    assert _add(directory, package) == {"included": 2, "withheld": 0}
    camera = json.loads((package / "data" / "photos.json").read_text(encoding="utf-8"))["cameras"][1]
    assert camera["projection"] == "spherical" and camera["kind"] == "panorama" and camera["position"] == [3.0, 1.0, 1.5]
    # the dot at pixel (700, 200) of the panorama, 5 m away from the second position (level, 30 degrees left of +y)
    longitude, latitude = (700.5 / 1024 - 0.5) * 2 * np.pi, (0.5 - 200.5 / 512) * np.pi
    azimuth = np.radians(30) - longitude
    point = np.array([3, 1, 1.5]) + 5 * np.array([-np.sin(azimuth) * np.cos(latitude), np.cos(azimuth) * np.cos(latitude), np.sin(latitude)])
    image = cv2.imread(str(package / "data" / camera["image"])).astype(int)
    ys, xs = np.nonzero((image[..., 1] > 180) & (image[..., 0] < 100) & (image[..., 2] < 100))
    expected = _project(camera, point, image.shape[1], image.shape[0])
    assert np.hypot(xs.mean() + 0.5 - expected[0], ys.mean() + 0.5 - expected[1]) < 6  # of 4096 (0.5 degrees)
    # the person crosses a face edge: the masks of the faces cover all of it on the sphere, and it is pixelated there
    shot, renderer = photos.project_shots(directory)[1], photos.PhotoRenderer()
    clear = renderer.image(shot)
    red = (clear[..., 2] > 200) & (clear[..., 0] < 70)
    mask = renderer.mask(shot, [privacy_masks.masked_pixels(directory, path)[1] for path in shot.images])
    assert red.sum() > 10_000 and (mask[red] == privacy_masks.MASK_PERSON).mean() > 0.99
    rows, columns = np.nonzero(red)
    inside = image[rows.min():rows.max(), columns.min():columns.max()]
    assert (np.abs(np.diff(inside, axis=1)).sum(axis=2) < 12).mean() > 0.8  # flat blocks


def test_perspective_photo_is_undistorted_to_the_listed_field_of_view(tmp_path: Path, segmentation: None) -> None:
    directory = drone_project(tmp_path, 1)
    camera = pycolmap.Camera(camera_id=1, model="OPENCV", width=800, height=600, params=[600, 600, 400, 300, 0.05, -0.02, 0, 0])
    point = np.array([1.2, 4.0, 2.9])
    local = _looking([0, 0, 2], 0) * point
    pixel = camera.img_from_cam(local)
    image = _noise(600, 800)
    cv2.circle(image, tuple(int(round(value - 0.5)) for value in pixel), 5, (40, 250, 40), -1)
    _save_with_exif(directory / "inputs" / "images" / "DJI_20260101_0000.JPG", image)
    package = tmp_path / "package"
    assert _add(directory, package)["included"] == 1
    listed = json.loads((package / "data" / "photos.json").read_text(encoding="utf-8"))["cameras"][0]
    assert listed["kind"] == "drone" and set(listed) == {"name", "group", "kind", "order", "position", "rotation", "projection", "fov", "image", "preview"}
    result = cv2.imread(str(package / "data" / listed["image"])).astype(int)
    ys, xs = np.nonzero((result[..., 1] > 180) & (result[..., 0] < 110) & (result[..., 2] < 110))
    expected = _project(listed, point, result.shape[1], result.shape[0])
    assert np.hypot(xs.mean() + 0.5 - expected[0], ys.mean() + 0.5 - expected[1]) < 1.0


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation_keeps_the_person_hidden_the_photo_upright_and_the_pose_right(
        tmp_path: Path, segmentation: None, orientation: int) -> None:
    turns = photos._EXIF_TURNS.get(orientation, 0)  # until the stored picture is upright
    directory = drone_project(tmp_path, 1)
    _set_capture(directory, "camera")
    upright = _looking([0, 0, 2], 0).inverse().rotation.matrix()
    quarter = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    held = upright @ np.linalg.matrix_power(quarter, -turns % 4)  # the phone was held that way
    world_from_cam = pycolmap.Rigid3d(pycolmap.Rotation3d(held), np.array([0.0, 0, 2]))
    camera = pycolmap.Camera(camera_id=1, model="PINHOLE", width=800, height=600, params=[600, 600, 400, 300])
    point = np.array([0.4, 4.0, 2.6])
    rgb = _noise(600, 800)[..., ::-1].copy()
    rgb[120:260, 80:180] = textured(140, 100, (190, 0, 0), (255, 70, 70))
    dot = camera.img_from_cam(world_from_cam.inverse() * point)
    cv2.circle(rgb, tuple(int(round((value - 0.5) * 16)) for value in dot), 6 * 16, (40, 250, 40), -1, shift=4)
    save_with_orientation(directory / "inputs" / "images" / "DJI_20260101_0000.JPG", rgb, orientation, "Apple")
    model = directory / "oriented"
    _write_model(model, [("DJI_20260101_0000.JPG", camera, world_from_cam.inverse())])
    for path in (model / "products" / "sparse" / "0").iterdir():
        (directory / "products" / "sparse" / "0" / path.name).write_bytes(path.read_bytes())
    package = tmp_path / "package"
    assert _add(directory, package) == {"included": 1, "withheld": 0}
    listed = json.loads((package / "data" / "photos.json").read_text(encoding="utf-8"))["cameras"][0]
    image = cv2.imread(str(package / "data" / listed["image"]))
    assert listed["kind"] == "phone"
    assert image.shape[:2] == ((800, 600) if turns % 2 else (600, 800))
    axes = pycolmap.Rotation3d(np.array(listed["rotation"])).matrix()
    assert axes[2, 1] < -0.99  # the picture's own "up" is up in the model
    pixels = image.astype(int)
    ys, xs = np.nonzero((pixels[..., 1] > 180) & (pixels[..., 0] < 110) & (pixels[..., 2] < 110))
    expected = _project(listed, point, image.shape[1], image.shape[0])
    assert np.hypot(xs.mean() + 0.5 - expected[0], ys.mean() + 0.5 - expected[1]) < 1.0
    shot = photos.project_shots(directory)[0]
    renderer = photos.PhotoRenderer()
    clear, private = renderer.image(shot), photos.private_photo(directory, shot, renderer)
    person = (clear[..., 2] > 170) & (clear[..., 1] < 100) & (clear[..., 0] < 100)
    assert person.sum() > 12_000 and kept_detail(clear, private, person) < 0.1


def test_steep_photo_uses_the_exif_orientation(tmp_path: Path) -> None:
    path = tmp_path / "a.jpg"
    save_with_orientation(path, _noise(80, 120), 6)
    down = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
    shot = photos.Shot(np.zeros(3), down, "camera", "1", "a", (path,), ())
    assert photos.upright_turns(shot) == 3
    save_with_orientation(path, _noise(80, 120), 1)
    assert photos.upright_turns(shot) == 0


def test_project_with_dense_images_gets_its_spheres(tmp_path: Path, segmentation: None) -> None:
    directory, _panorama = panorama_project(tmp_path, keep_source=True)
    dense = directory / "processing_cache" / "dense"
    (dense / "sparse").mkdir(parents=True)
    for face in CUBEMAP_FACE_NAMES:
        for path in (directory / "inputs" / "cubemap" / face).iterdir():
            (dense / "images" / face).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dense / "images" / face / path.name), cv2.imread(str(path)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert _add(directory, tmp_path / "package") == {"included": 2, "withheld": 0}


def test_replaced_panorama_never_enters_the_sphere(tmp_path: Path, segmentation: None) -> None:
    directory, _panorama = panorama_project(tmp_path, keep_source=True)
    changed = np.full((512, 1024, 3), (30, 220, 240), np.uint8)  # new content nobody has masked
    for path in (directory / "inputs" / "panorama_frames").iterdir():
        cv2.imwrite(str(path), changed)
    package = tmp_path / "package"
    assert _add(directory, package)["included"] == 2
    for path in (package / "data" / "photos").iterdir():
        assert (np.abs(cv2.imread(str(path)).astype(int) - (30, 220, 240)).max(axis=2) < 40).mean() < 0.001


def test_refined_focal_length_shows_nothing_from_outside_the_face(tmp_path: Path, segmentation: None) -> None:
    directory, panorama = panorama_project(tmp_path, keep_source=True)
    # a person right behind the right edge of the front face (45 degrees = column 640 of 1024), only in the panorama
    panorama[230:282, 641:656] = textured(52, 15, (0, 0, 190), (70, 70, 255))
    for path in (directory / "inputs" / "panorama_frames").iterdir():
        cv2.imwrite(str(path), panorama, [cv2.IMWRITE_JPEG_QUALITY, 98])
    shot = photos.project_shots(directory)[0]
    for camera in shot.cameras:
        camera.params = [camera.params[0] * 1.03, camera.params[1] * 1.03, *camera.params[2:]]  # focal length after the adjustment
    renderer = photos.PhotoRenderer()
    (_face, x, _y), _fov = renderer.pixel_map(shot)
    assert (x > 256).any()  # such rays exist
    clear = renderer.image(shot)
    band = clear[900:1150, 2540:2640].astype(int)
    assert not ((band[..., 2] > 170) & (band[..., 1] < 100) & (band[..., 0] < 100)).any()


def test_photo_is_withheld_when_the_pixelation_did_not_work(tmp_path: Path, segmentation: None, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = drone_project(tmp_path)
    monkeypatch.setattr(privacy_masks, "apply_privacy", lambda image, _mask: image.copy())
    assert _add(directory, tmp_path / "package") == {"included": 0, "withheld": 3}
    assert not (tmp_path / "package").exists()


def _shot(x: float, *, spherical: bool, degrees: float = 0) -> photos.Shot:
    pose = _looking([x, 0, 0], degrees).inverse()
    return photos.Shot(np.asarray(pose.translation), pose.rotation.matrix(), "camera", "1", f"{x:08.2f}", (Path("a"),) * (6 if spherical else 1), ())


def test_selection_spreads_by_distance_and_prefers_spheres() -> None:
    walk = [_shot(x, spherical=False) for x in [0.0] * 50 + list(range(1, 51))]  # 50 images from one spot, then 50 m
    chosen = photos.select_shots(walk, 11)
    xs = [shot.position[0] for shot in chosen]
    assert len(chosen) == 11 and xs == sorted(xs) and xs.count(0.0) == 1 and max(np.diff(xs)) <= 7
    turn = photos.select_shots([_shot(0, spherical=False, degrees=angle) for angle in range(0, 180, 2)], 4)
    assert np.ptp([np.degrees(np.arctan2(-shot.rotation[0, 2], shot.rotation[1, 2])) for shot in turn]) > 150
    mixed = photos.select_shots([_shot(x, spherical=x % 10 == 0) for x in range(100)], 15)
    assert sum(shot.spherical for shot in mixed) == 10 and len(mixed) == 15
    assert photos.select_shots(walk[:5], 11) == walk[:5] and photos.select_shots([], 5) == []


def test_package_without_photos_stays_as_before(tmp_path: Path, segmentation: None) -> None:
    directory = drone_project(tmp_path)
    package, result = _build(directory, tmp_path, with_photos=False)
    assert "photos" not in result
    assert not [path for path in package.rglob("*") if "photo" in path.name.lower()]
    for name in ("ifc.html", "js/ifc_viewer.js", "js/register.js", "index.html"):
        built = (package / name).read_text(encoding="utf-8").replace('<html lang="en">', '<html lang="de">')  # start language
        assert built == (project.PROJECT_TEMPLATE_DIRECTORY / name).read_text(encoding="utf-8")
    assert "photo" not in (package / "pc" / "index.html").read_text(encoding="utf-8").lower()
    assert [key for key, _label, _weight in job.PROJECT.phases] == ["prepare", "octree", "dxf", "ifc", "assemble", "upload", "qr"]


def test_job_runs_the_photo_phase_and_stores_the_counts(tmp_path: Path, segmentation: None, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = drone_project(tmp_path)

    class Manager:
        def load(self, path: Path) -> dict:
            return yaml.safe_load((path / "project.samcloud.yml").read_text(encoding="utf-8"))

        def save(self, path: Path, document: dict) -> None:
            (path / "project.samcloud.yml").write_text(yaml.safe_dump(document), encoding="utf-8")

    config = {"provider": "local", "providers": {"local": {"directory": str(tmp_path / "site")}}}
    monkeypatch.setenv("SAMCLOUD_SHARE_PROVIDER", "local")
    runner = job.ShareJob(directory, config=config, max_points=200, project_manager=Manager(), converter=_fake_converter(tmp_path), kind=job.PROJECT, photos=True)
    block = runner.run()
    progress = job.read_progress(directory, kind=job.PROJECT)
    assert progress["state"] == "done", progress
    assert progress["phases_done"] == ["prepare", "octree", "dxf", "ifc", "assemble", "photos", "upload", "qr"] == progress["phase_keys"]
    assert block is not None and block["photos"] == {"included": 3, "withheld": 0}
    assert abs(sum(weight for _key, _label, weight in job.share_kind(job.PROJECT, photos=True).phases) - 1) < 1e-9


def test_estimate_counts_and_writes_nothing(tmp_path: Path) -> None:
    directory = drone_project(tmp_path)
    before = sorted(directory.rglob("*"))
    data = photos.estimate(directory)
    assert data["total"] == data["selected"] == 3 and data["size_mb"] > 0
    assert sorted(directory.rglob("*")) == before
