# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""EXIF orientation and privacy: masks and every photo for an AI model use the same stored pixels; licence plates."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from samcloud.assistant.visual import privacy_masks as pm
from samcloud.core.images import read_stored, turn_back, turn_upright

ROOT = Path(__file__).resolve().parents[1]
CONSUMERS = ("samcloud/assistant/photos.py", "samcloud/assistant/review_sheets.py", "samcloud/assistant/review_visual.py",
             "samcloud/assistant/visual/debug_overlay.py", "samcloud/assistant/visual/realism.py", "samcloud/assistant/visual/visual_cache.py",
             "samcloud/bim/furniture_helper/views.py", "samcloud/bim/furniture_recon/photo_check.py", "samcloud/buildings/facade_photos.py")


class ColourLabeler:
    """Fake SAM on the pixels it gets: textured red = person, textured yellow = licence plate."""

    def __init__(self, names: list[str]) -> None:
        self.class_names = names

    def label_image_scores(self, image: Any, **_options: Any) -> tuple[np.ndarray, np.ndarray]:
        rgb = (image if isinstance(image, np.ndarray) else cv2.imread(str(image))[..., ::-1]).astype(int)
        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        hit = {"person": (red > 170) & (green < 100) & (blue < 100), "plate": (red > 170) & (green > 170) & (blue < 100)}.get(self.class_names[0])
        labels = np.zeros(rgb.shape[:2], np.uint8) if hit is None else hit.astype(np.uint8)
        return labels, labels.astype(np.float32)


def textured(height: int, width: int, low: tuple[int, int, int], high: tuple[int, int, int], seed: int = 3) -> np.ndarray:
    """RGB noise in 4 px blocks (survives JPEG, disappears when pixelated)."""
    small = np.random.default_rng(seed).integers(low, high, (height // 4 + 1, width // 4 + 1, 3), dtype=np.uint8)
    return cv2.resize(small, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)[:height, :width]


def save_with_orientation(path: Path, rgb: np.ndarray, orientation: int, make: str = "Canon") -> None:
    exif = Image.Exif()
    exif[0x0112], exif[0x010F] = orientation, make
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, quality=97, subsampling=0, exif=exif)


def kept_detail(before: np.ndarray, after: np.ndarray, region: np.ndarray) -> float:
    """Share of the pixels of ``region`` that are still (nearly) the original ones."""
    return float((np.abs(before.astype(int) - after.astype(int)).max(axis=2)[region] <= 3).mean())


@pytest.fixture
def photo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> tuple[Path, Path]:
    monkeypatch.setattr(pm, "_make_labeler", lambda names, _prompts: ColourLabeler(names))
    images = tmp_path / "processing_cache" / "dense" / "images"
    (tmp_path / "processing_cache" / "dense" / "sparse").mkdir(parents=True)
    rgb = textured(120, 160, (90, 90, 90), (170, 170, 170))
    rgb[10:60, 12:50] = textured(50, 38, (190, 0, 0), (255, 70, 70))
    save_with_orientation(images / "v.jpg", rgb, request.param)
    assert pm.build_privacy_masks(tmp_path, ["v.jpg"], gpu_free_gb_value=24.0)["status"] == pm.STATUS_OK
    return tmp_path, images / "v.jpg"


def _consumers(project: Path, path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Everything that turns a project photo into an image for an AI model."""
    from samcloud.assistant import photos, review_sheets, review_visual
    from samcloud.assistant.visual import debug_overlay, realism, views
    from samcloud.buildings.facade_ortho import FacadeOrthoBuilder
    from test_privacy_blur import _fake_photo_model, _patch_simple_ranking

    projected = SimpleNamespace(edges=[], width=160, height=120)
    monkeypatch.setattr(views, "project_geometry", lambda *_a, **_k: projected)
    monkeypatch.setattr(debug_overlay, "draw_projection", lambda image, *_a, **_k: np.asarray(image))
    view = SimpleNamespace(name="v.jpg", image_path=path, depth_path=None, cam=None)
    _photos, model, camera = _fake_photo_model(project, path.parent)
    _patch_simple_ranking(monkeypatch, photos, camera)
    state = SimpleNamespace(result=SimpleNamespace(hotspots=[{"view": "v.jpg"}], elements={}), geometry=None,
                            views=[SimpleNamespace(name="v.jpg", cam=SimpleNamespace(view=view))])
    return {
        "photos": lambda: photos._photos(model, np.zeros((7, 3)) + [0.0, 0.0, 5.0], max_images=1, max_distance=12.0)["images"],
        "overlay": lambda: review_visual.render_overlay(project, None, view, None)[0],
        "sheet": lambda: review_sheets.comparison_sheet(project, object(), "a", None, object(), view=view)[0],
        "contact": lambda: realism.render_contact_sheets(project, SimpleNamespace(state=state), project / "sheets")["sheets"],
        "facade": lambda: FacadeOrthoBuilder(project, None, {}, views=[view], transform=lambda p: p)._clean_image(view),
    }


@pytest.mark.parametrize("photo", range(1, 9), indirect=True)
def test_every_ai_image_is_pixelated_in_the_orientation_of_its_mask(photo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    project, path = photo
    stored = read_stored(path)[..., ::-1]
    assert stored.shape == (120, 160, 3)
    person = np.zeros((120, 160), bool)
    person[12:58, 14:48] = True
    assert pm.mask_for_image(project, path).shape == (120, 160)
    assert (pm.mask_for_image(project, path)[person] == pm.MASK_PERSON).mean() > 0.95
    checked: list[tuple[np.ndarray, np.ndarray]] = []
    original = pm.apply_privacy

    def record(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        checked.append((np.array(image), original(image, mask)))
        return checked[-1][1]

    monkeypatch.setattr(pm, "apply_privacy", record)
    for name, produce in _consumers(project, path, monkeypatch).items():
        checked.clear()
        result = produce()
        assert result is not None and len(result) and len(checked) == 1, name
        before, after = checked[0]
        assert np.array_equal(before, stored), name  # the pixels the mask (and the camera model) refers to
        assert kept_detail(before, after, person) < 0.1, name


def test_no_consumer_reads_photos_with_the_exif_orientation() -> None:
    for name in CONSUMERS:
        source = (ROOT / name).read_text(encoding="utf-8")
        assert "read_stored(" in source, name
        assert not re.search(r"cv2\.imread\(str\((image_path|view\.image_path)\)", source), name


def test_mask_of_other_proportions_is_never_stretched_over_a_photo(tmp_path: Path) -> None:
    mask = np.ones((160, 120), np.uint8)
    with pytest.raises(ValueError):
        pm.apply_privacy(np.zeros((120, 160, 3), np.uint8), mask)
    assert pm.apply_privacy(np.zeros((60, 80, 3), np.uint8), np.ones((120, 160), np.uint8)).shape == (60, 80, 3)


def test_check_after_pixelation_finds_a_shifted_or_missing_region() -> None:
    clear = textured(200, 300, (60, 60, 60), (200, 200, 200))
    mask = np.zeros((200, 300), np.uint8)
    mask[40:120, 50:110], mask[150:170, 200:260] = pm.MASK_PERSON, pm.MASK_PLATE
    assert pm.was_pixelated(clear, pm.apply_privacy(clear, mask), mask)
    assert not pm.was_pixelated(clear, clear, mask)
    assert not pm.was_pixelated(clear, pm.apply_privacy(clear, np.roll(mask, 40, axis=1)), mask)
    only_person = np.where(mask == pm.MASK_PERSON, mask, 0)
    assert not pm.was_pixelated(clear, pm.apply_privacy(clear, only_person), mask)
    assert not pm.was_pixelated(clear, clear[:, ::-1][:100], mask)
    plain = np.full((200, 300, 3), 90, np.uint8)
    assert pm.was_pixelated(plain, pm.apply_privacy(plain, mask), mask)  # nothing to see, nothing to change


def test_licence_plate_is_masked_and_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pm, "_make_labeler", lambda names, _prompts: ColourLabeler(names))
    rgb = np.full((400, 700, 3), 120, np.uint8)
    rgb[150:216, 180:480] = (250, 240, 30)
    cv2.putText(rgb, "AB 12345", (190, 202), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 20), 6)
    path = tmp_path / "car.png"
    Image.fromarray(rgb).save(path)
    assert pm.build_privacy_masks(tmp_path, [str(path)], gpu_free_gb_value=24.0)["status"] == pm.STATUS_OK
    mask = pm.mask_for_image(tmp_path, path)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))  # SAM masks the whole plate, the fake only the paint
    assert (mask == pm.MASK_PLATE).sum() > 15_000
    result = pm.apply_privacy(rgb, mask)
    plate = result[150:216, 180:480]
    assert len(np.unique(plate.reshape(-1, 3), axis=0)) <= 40  # about 2 x 10 blocks for 8 characters
    assert np.array_equal(result[:130], rgb[:130])


def test_mask_is_bound_to_the_content_not_to_the_file_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setattr(pm, "_make_labeler", lambda names, _prompts: ColourLabeler(names))
    path = tmp_path / "a.bmp"  # two pictures with the same file size
    cv2.imwrite(str(path), np.full((60, 80, 3), 90, np.uint8))
    stat = path.stat()
    pm.build_privacy_masks(tmp_path, [str(path)], gpu_free_gb_value=24.0)
    assert pm.masked_pixels(tmp_path, path) is not None
    cv2.imwrite(str(path), np.full((60, 80, 3), 91, np.uint8))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert pm.masked_pixels(tmp_path, path) is None


def test_valid_entry_wins_over_a_stale_one_of_the_same_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pm, "_make_labeler", lambda names, _prompts: ColourLabeler(names))
    images = tmp_path / "processing_cache" / "dense" / "images"
    (tmp_path / "processing_cache" / "dense" / "sparse").mkdir(parents=True)
    save_with_orientation(images / "v.jpg", textured(60, 80, (90, 90, 90), (170, 170, 170)), 1)
    with monkeypatch.context() as old:
        old.setattr(pm, "PRIVACY_VERSION", "2")
        pm.build_privacy_masks(tmp_path, [str(images / "v.jpg")], gpu_free_gb_value=24.0)
    assert pm.mask_for_image(tmp_path, images / "v.jpg") is None
    pm.build_privacy_masks(tmp_path, ["v.jpg"], gpu_free_gb_value=24.0)
    assert pm.mask_for_image(tmp_path, images / "v.jpg") is not None and pm.valid_mask_lookup(tmp_path)(images / "v.jpg")


def test_plates_use_a_lower_threshold_on_the_shared_model_than_persons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    used: list[tuple[str, float, int]] = []

    class Labeler(ColourLabeler):
        def __init__(self, names: list[str]) -> None:
            super().__init__(names)
            self.predictor = SimpleNamespace(args=SimpleNamespace(conf=0.4))

        def label_image_scores(self, image: Any, **options: Any) -> tuple[np.ndarray, np.ndarray]:
            used.append((self.class_names[0], self.predictor.args.conf, id(self.predictor)))
            return super().label_image_scores(image, **options)

    monkeypatch.setattr(pm, "_make_labeler", lambda names, _prompts: Labeler(names))
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(tmp_path / name), np.full((60, 80, 3), 90, np.uint8))
    pm.build_privacy_masks(tmp_path, [str(tmp_path / "a.png"), str(tmp_path / "b.png")], gpu_free_gb_value=24.0)
    assert [item[:2] for item in used] == [("person", 0.4), ("screen", 0.4), ("plate", 0.15)] * 2
    assert len({item[2] for item in used}) == 1


@pytest.mark.parametrize("orientation", range(1, 9))
def test_sam_sees_the_photo_upright_and_the_mask_returns_exactly_to_the_stored_pixels(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, orientation: int) -> None:
    seen: list[np.ndarray] = []

    class Labeler(ColourLabeler):
        def label_image_scores(self, image: Any, **options: Any) -> tuple[np.ndarray, np.ndarray]:
            seen.append(np.array(image))
            return super().label_image_scores(image, **options)

    monkeypatch.setattr(pm, "_make_labeler", lambda names, _prompts: Labeler(names))
    rgb = np.full((90, 130, 3), 120, np.uint8)
    rgb[8:31, 16:60], rgb[61:80, 95:122] = (230, 20, 20), (230, 230, 20)  # person and plate, off centre
    path = tmp_path / "v.jpg"
    save_with_orientation(path, rgb, orientation)
    pixels = read_stored(path)[..., ::-1].astype(int)
    assert pm.build_privacy_masks(tmp_path, [str(path)], gpu_free_gb_value=24.0)["status"] == pm.STATUS_OK
    shown = cv2.imread(str(path))[..., ::-1]  # cv2 applies the EXIF orientation
    assert len(seen) == 3 and all(np.array_equal(image, shown) for image in seen)
    red, green, blue = pixels[..., 0] > 170, pixels[..., 1], pixels[..., 2] < 100
    expected = np.zeros(red.shape, np.uint8)
    expected[red & (green > 170) & blue], expected[red & (green < 100) & blue] = pm.MASK_PLATE, pm.MASK_PERSON
    assert (expected == pm.MASK_PERSON).sum() > 900 and (expected == pm.MASK_PLATE).sum() > 400
    assert np.array_equal(pm.masked_pixels(tmp_path, path)[1], expected)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_turning_a_raster_upright_and_back_changes_nothing(orientation: int) -> None:
    raster = np.arange(7 * 11).reshape(7, 11)
    assert np.array_equal(turn_back(turn_upright(raster, orientation), orientation), raster)


def test_large_uncertain_plate_hits_are_dropped_but_a_close_up_plate_stays() -> None:
    found, sure = np.zeros((100, 200), bool), np.zeros((100, 200), np.float16)
    for window, confidence in (((slice(0, 60), slice(0, 100)), 0.2),  # 30 % of the picture: a wall
                               ((slice(20, 26), slice(30, 50)), 0.25),  # a small plate inside that hit
                               ((slice(80, 90), slice(0, 30)), 0.16),  # 1.5 %: small and turned
                               ((slice(0, 90), slice(110, 200)), 0.5)):  # 40 %: a plate in close-up
        found[window], sure[window] = True, confidence
    kept = pm._plausible_plates(found, sure)
    assert not kept[:20, :100].any() and not kept[26:60, :100].any()
    assert kept[20:26, 30:50].all() and kept[80:90, :30].all() and kept[:90, 110:].all()


def test_plate_size_limit_counts_connected_areas() -> None:
    found, sure = np.zeros((100, 200), bool), np.zeros((100, 200), np.float16)
    for window, confidence in (((slice(0, 30), slice(0, 40)), 0.45), ((slice(0, 30), slice(40, 80)), 0.38),  # one plate over two tiles
                               ((slice(60, 75), slice(0, 20)), 0.2), ((slice(60, 75), slice(40, 60)), 0.2),  # 1.5 % each, same score
                               ((slice(50, 100), slice(100, 200)), 0.38)):  # alone and large: a wall
        found[window], sure[window] = True, confidence
    kept = pm._plausible_plates(found, sure)
    assert kept[:30, :80].all() and kept[60:75, :20].all() and kept[60:75, 40:60].all()
    assert not kept[:, 100:].any()


def test_object_mask_leaves_out_the_widened_person_of_sam() -> None:
    from samcloud.bim.furniture_helper.masks import object_mask

    points, private = np.ones((100, 200), bool), np.zeros((100, 200), np.uint8)
    for rest in (1, 0):  # SAM found the object / fallback to the points
        labels = np.full((100, 200), rest, np.uint8)
        labels[40:50, 60:70] = 2
        mask, info = object_mask(labels, points, private)
        assert info["source"] == ("sam" if rest else "points") and info["person_on_object"] == 0.005
        around = np.zeros_like(points)
        around[40 - pm.PERSON_DILATION_PX:50 + pm.PERSON_DILATION_PX, 60 - pm.PERSON_DILATION_PX:70 + pm.PERSON_DILATION_PX] = True
        assert np.array_equal(mask, ~around)


def test_private_render_marks_every_pixelated_pixel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The raster that is cut out of the TRELLIS crop covers the widened regions, also in a magnified render."""
    from samcloud.bim.furniture_helper import views
    from samcloud.tools.class_audit.cameras import look_at

    face = look_at((0, 0, 0), (0, 1, 0), (0, 0, 1), 90.0, 200, 200, "v.jpg")
    zoomed = look_at((0, 0, 0), (0, 1, 0), (0, 0, 1), 40.0, 400, 400, "zoom")
    mask = np.zeros((200, 200), np.uint8)
    mask[80:100, 80:95], mask[105:112, 105:125] = pm.MASK_PERSON, pm.MASK_PLATE
    clear = np.random.default_rng(1).integers(0, 255, (200, 200, 3), np.uint8)
    source = views.PrivateSource.__new__(views.PrivateSource)
    source._project, source._cache = tmp_path, {"v.jpg": (pm.apply_privacy(clear, mask), mask)}
    monkeypatch.setattr(pm, "ensure_privacy_masks", lambda *_a, **_k: None)
    frame = SimpleNamespace(faces=[face])
    private, raster = source.render(frame, zoomed)
    changed = (private != views.render(frame, zoomed, lambda _face: clear)[0]).any(axis=2)
    assert changed.sum() > 5000 and not (changed & (raster == 0)).any()
    assert (raster == pm.MASK_PERSON).any() and (raster == pm.MASK_PLATE).any()


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_photo_views_use_the_pixels_of_colmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, orientation: int) -> None:
    """Camera thumbnail, control-point crop and checkpoint crop: the frame of u/v, with no EXIF left for the browser."""
    from samcloud.app import gcp_review
    from samcloud.drone import checkpoints
    from samcloud.viewer import cameras

    rgb = np.zeros((120, 200, 3), np.uint8)
    rgb[20:28, 150:158] = 255  # the target at u=154, v=24
    path = tmp_path / "inputs" / "images" / "p.jpg"
    save_with_orientation(path, rgb, orientation)

    data, size, origin_u, origin_v = gcp_review.image_crop(tmp_path, "p.jpg", 154, 24, 64, "original")
    crop = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    v, u = (axis.mean() / 2 for axis in np.nonzero(crop > 128))
    assert (origin_u + u, origin_v + v) == pytest.approx((154, 24), abs=1)

    monkeypatch.setattr(cameras, "camera_payload", lambda _project: {})
    monkeypatch.setitem(cameras._PAYLOAD_CACHE, tmp_path.resolve(), ("", {}, {"c": path.resolve()}))
    encoded = cameras.camera_thumbnail(tmp_path, "c", 200)
    shown = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert shown.shape == (120, 200) and shown[24, 154] > 200 and b"Exif" not in encoded

    point = [{"name": "P1"}]
    checkpoints._write_crops(tmp_path / "crops", point, {"P1": [{"image": "p.jpg", "u": 154, "v": 24, "reprojection_px": 0.1}]}, {}, {"p.jpg": path})
    crop = cv2.imread(str(tmp_path / "crops" / "P1_p.png"), cv2.IMREAD_GRAYSCALE)
    assert crop[crop.shape[0] // 2, crop.shape[1] // 2] > 200


def test_undistorted_images_keep_the_exif_flag_and_the_dense_steps_ignore_it(tmp_path: Path) -> None:
    """COLMAP copies the EXIF orientation into dense/images but works on the stored pixels, as its depth maps do."""
    import pycolmap

    from samcloud.colmap.plane_fill import _read_image

    save_with_orientation(tmp_path / "images" / "p.jpg", textured(120, 160, (20, 20, 20), (230, 230, 230)), 6)
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(camera_id=1, model="SIMPLE_RADIAL", width=160, height=120, params=[150.0, 80.0, 60.0, 0.05]))
    model.add_image_with_trivial_frame(pycolmap.Image(name="p.jpg", camera_id=1, image_id=1), pycolmap.Rigid3d())
    (tmp_path / "sparse").mkdir()
    model.write(tmp_path / "sparse")
    pycolmap.undistort_images(tmp_path / "dense", tmp_path / "sparse", tmp_path / "images")
    path = tmp_path / "dense" / "images" / "p.jpg"
    camera = next(iter(pycolmap.Reconstruction(tmp_path / "dense" / "sparse").cameras.values()))
    with Image.open(path) as image:
        assert image.getexif().get(0x0112) == 6
    assert cv2.imread(str(path)).shape[:2] == (camera.width, camera.height)  # what the plain reader makes of it
    assert _read_image(path).shape[:2] == read_stored(path).shape[:2] == (camera.height, camera.width)
    for name in ("depth_fill", "depth_prior", "plane_fill", "surface_fusion"):  # colour photos only via read_stored
        assert "IMREAD_COLOR" not in (ROOT / "samcloud" / "colmap" / f"{name}.py").read_text(encoding="utf-8")


def _score_input(path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    from samcloud.bim.openings3d.scoring import score_images

    seen: list[np.ndarray] = []
    score_images(["k"], {"k": SimpleNamespace(image_path=path)}, path.parent / "scores", None,
                 lambda image: seen.append(image) or np.zeros((4, 8, 8)))
    return seen[0]


def _vote_colours(path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """One wall point per stored pixel: the voted colours are the photo again."""
    from samcloud.bim.openings3d import voting
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.ortho.cameras import OrthoCamera

    height, width, focal, depth = 60, 80, 100.0, 3.0
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    points = np.stack(((u - width / 2) * depth / focal, np.full(u.shape, depth), -(v - height / 2) * depth / focal), axis=-1)
    camera = OrthoCamera("p", path, np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), np.zeros(3), "PINHOLE",
                         np.array([focal, focal, width / 2, height / 2]), width, height, np.zeros(3))
    np.save(path.parent / "s.npy", np.zeros((4, 8, 8), np.uint8))
    monkeypatch.setattr(voting, "face_grid_points", lambda *_a: (None, None, points))
    face = SimpleNamespace(key=("w", 1), n=np.array([0.0, -1.0]))
    votes = voting.vote_faces({face.key: [("k", 1.0)]}, [face], {"k": camera}, {"k": path.parent / "s.npy"}, np.array([[0.0, 50.0, 0.0]]),
                              SimpleNamespace(units_per_metre=1.0), SimpleNamespace(scale_factor=1.0, to_original=lambda xyz: xyz), load_openings_config())
    return np.round(votes[face.key].rgb.transpose(1, 2, 0) * 255).astype(np.uint8)[..., ::-1]


def _ortho_photo(path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    from samcloud.ortho.photos import PhotoLoader

    return PhotoLoader("cpu").get(path).numpy()[..., ::-1]


def _audit_photo(path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    from samcloud.tools.class_audit.backproject import _load_rgb

    return _load_rgb(path)[..., ::-1]


def _line_photo(path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    from samcloud.lines3d.cameras import read_gray

    return read_gray(SimpleNamespace(image_path=path, name="p"))


def _report_photo(path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    from samcloud.drone import dataset_report

    seen: list[np.ndarray] = []
    monkeypatch.setattr(dataset_report, "sharpness_of", lambda grey: seen.append(grey) or 1.0)
    record = dataset_report.analyse_image(path, path.parent)
    assert (record["height"], record["width"]) == seen[0].shape
    return seen[0]


@pytest.mark.parametrize("read", [_score_input, _vote_colours, _ortho_photo, _audit_photo, _line_photo, _report_photo])
def test_readers_with_a_camera_use_the_stored_pixels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: Any) -> None:
    rgb = textured(60, 80, (30, 60, 90), (120, 200, 250))
    save_with_orientation(tmp_path / "turned" / "p.jpg", rgb, 6)
    (tmp_path / "plain").mkdir()
    Image.fromarray(rgb).save(tmp_path / "plain" / "p.jpg", quality=97, subsampling=0)
    before = read(tmp_path / "plain" / "p.jpg", monkeypatch)
    flag = cv2.IMREAD_COLOR if before.ndim == 3 else cv2.IMREAD_GRAYSCALE
    assert np.array_equal(before, cv2.imread(str(tmp_path / "plain" / "p.jpg"), flag))  # as before
    assert np.array_equal(read(tmp_path / "turned" / "p.jpg", monkeypatch), before)  # same stored pixels, flag ignored


def test_score_maps_of_turned_photos_are_rebuilt_once_and_others_stay_cached(tmp_path: Path) -> None:
    import json

    from samcloud.bim.openings3d.scoring import score_images

    cameras = {}
    for name, orientation in (("turned", 6), ("plain", 1)):
        save_with_orientation(tmp_path / f"{name}.jpg", textured(60, 80, (30, 60, 90), (120, 200, 250)), orientation)
        cameras[name] = SimpleNamespace(image_path=tmp_path / f"{name}.jpg")
        np.save(tmp_path / f"{name}.npy", np.zeros((4, 8, 8), np.uint8))
    stats = {name: camera.image_path.stat() for name, camera in cameras.items()}
    (tmp_path / "index.json").write_text(json.dumps({name: [s.st_size, s.st_mtime_ns] for name, s in stats.items()}), encoding="utf-8")
    calls: list[tuple[int, ...]] = []
    for _ in range(2):
        score_images(list(cameras), cameras, tmp_path, None, lambda image: calls.append(image.shape) or np.zeros((4, 8, 8)))
    assert calls == [(60, 80, 3)]


@pytest.mark.parametrize(("module", "name"), [("sam_labeler", "HeadFusionLabeler"), ("flurseg_labeler", "FlurSegLabeler")])
def test_classification_reads_the_frame_of_the_cameras(tmp_path: Path, module: str, name: str) -> None:
    import importlib

    load = getattr(importlib.import_module(f"samcloud.engine.{module}"), name).load_image
    rgb = textured(60, 80, (30, 60, 90), (120, 200, 250))
    for orientation in range(1, 9):
        path = tmp_path / f"{orientation}.jpg"
        save_with_orientation(path, rgb, orientation)
        pixels, width, height = load(path)
        assert (width, height) == (80, 60) and np.array_equal(pixels, read_stored(path))
    Image.fromarray(rgb).save(tmp_path / "plain.jpg")
    for file in ("plain.jpg", "1.jpg"):  # nothing changes without an EXIF turn
        assert np.array_equal(load(tmp_path / file)[0], cv2.imread(str(tmp_path / file)))


class _Cloud:
    """The scan points of one object, ``load`` as :class:`ProjectCloud`."""

    def __init__(self, xyz: np.ndarray) -> None:
        self.xyz = xyz

    def __len__(self) -> int:
        return len(self.xyz)

    def xyz_m(self, index: np.ndarray) -> np.ndarray:
        return self.xyz[index]


@pytest.mark.parametrize("masks", ["ok", "missing"])
def test_furniture_overlay_hides_person_and_plate_even_when_the_object_wins(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, masks: str) -> None:
    from samcloud.assistant import photos
    from samcloud.assistant.pointcloud import ProjectCloud
    from samcloud.bim.furniture_helper import probe_object, tool
    from samcloud.tools.class_audit.cameras import look_at, project_np

    from test_k19_indoor import _box, _item, _plan

    monkeypatch.setattr(pm, "_make_labeler", lambda names, _prompts: ColourLabeler(names))
    monkeypatch.setattr(pm, "gpu_free_gb", lambda: 24.0 if masks == "ok" else 1.0)
    points = _box((0, 0, 0), (1.0, 0.6, 0.75), 0.05)
    camera = look_at((0.5, -2.6, 1.6), (0.5, 0.3, 0.375), (0, 0, 1), 70.0, 800, 600, "v.jpg")
    images = tmp_path / "processing_cache" / "dense" / "images"
    (tmp_path / "processing_cache" / "dense" / "sparse").mkdir(parents=True)
    u, v, _z = (np.asarray(axis) for axis in project_np(camera, points))
    rgb = textured(600, 800, (90, 90, 90), (170, 170, 170))
    top, left = int(v.min()) - 40, int(u.min())
    rgb[top:top + 70, left:left + 50] = textured(70, 50, (190, 0, 0), (255, 70, 70))  # person at the edge of the object
    rgb[int(v.max()) - 30:int(v.max()) + 20, left + 100:left + 200] = textured(50, 100, (190, 190, 0), (255, 255, 70), 5)
    save_with_orientation(images / "v.jpg", rgb, 1)
    monkeypatch.setattr(ProjectCloud, "load", classmethod(lambda cls, *_a, **_k: _Cloud(points)))
    monkeypatch.setattr(tool, "_object_points", lambda cloud, *_a: np.arange(len(cloud)))
    monkeypatch.setattr(photos, "_model", lambda _project: SimpleNamespace(views=[camera]))
    monkeypatch.setattr(photos, "_to_camera_frame", lambda _model, _project, _plan, xyz: np.asarray(xyz, float))
    monkeypatch.setattr(tool, "_model_occluders", lambda *_a, **_k: np.empty((0, 3)))
    plan = _plan([_item("F1", [[0, 0], [1, 0], [1, 0.6], [0, 0.6]], z_min=0.0, z_max=0.75, semantic_label="table")])
    probe = lambda: probe_object(tmp_path, plan, "F1", level_id="level_1", run_trellis=False,  # noqa: E731
                                 masker=lambda image, _label: np.ones(image.shape[:2], np.uint8))  # "object" wins everywhere
    result = probe()
    if masks == "missing":
        assert result["available"] is False and "privacy mask" in result["reason"]
        assert not list(tmp_path.rglob("overlay*")) and not list(tmp_path.rglob("crop*"))
        return
    assert result["available"], result
    folder = tool.cache_dir(tmp_path, "level_1", "F1")
    overlay = cv2.imread(str(folder / "overlay0.jpg"))[..., ::-1].astype(int)
    crop = cv2.imread(str(folder / "crop0.png"), cv2.IMREAD_UNCHANGED).astype(int)
    from samcloud.bim.furniture_helper.views import candidate_views, group_frames, render

    view = candidate_views(group_frames([camera]), points, np.empty((0, 3)))[0]
    clear = render(view.frame, view.camera, lambda _face: rgb)[0].astype(int)
    for low in (0, 1):  # person, plate
        region = (clear[..., 0] > 185) & (clear[..., 2] < 90) & ((clear[..., 1] < 90) if low == 0 else (clear[..., 1] > 185))
        region = cv2.erode(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        assert region.sum() > 300
        assert kept_detail(clear, overlay, region) < 0.15
        inside = crop[crop[..., 3] > 0][:, 2::-1]
        assert not ((inside[:, 0] > 185) & (inside[:, 2] < 90) & ((inside[:, 1] < 90) if low == 0 else (inside[:, 1] > 185))).any()
    # an overlay made with other privacy rules is not reused
    assert probe().get("cached") is True
    monkeypatch.setattr(pm, "PRIVACY_VERSION", "999")
    assert "cached" not in probe()
