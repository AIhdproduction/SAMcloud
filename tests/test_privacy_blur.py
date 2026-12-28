# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Privacy blur for every AI-bound image (P1a): SAM3 mask cache, fail-closed photo withholding, screen reuse and the
dossier cache key.  Synthetic projects and an injected fake labeler: no SAM and no GPU are touched."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


class FakeLabeler:
    """Stand-in for :class:`samcloud.engine.sam_labeler.SemanticLabeler`; returns a fixed uint8 raster per call."""

    class_names = ["person", "screen"]

    def __init__(
        self, labels: Any, *, fail: bool = False, confidence: Any = 1.0
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.uint8)
        self.fail = fail
        self.confidence = confidence
        self.calls = 0

    def label_image_scores(
        self, image: Any, *, progress: Any = None, cancel: Any = None
    ):
        self.calls += 1
        if self.fail:
            raise AssertionError("the labeler must not be loaded")
        if np.isscalar(self.confidence):
            confidence = np.full(
                self.labels.shape, float(self.confidence), dtype=np.float16
            )
        else:
            confidence = np.asarray(self.confidence, dtype=np.float16)
        return self.labels.copy(), confidence


class ExplodingLabeler(FakeLabeler):
    def __init__(self) -> None:
        super().__init__(np.zeros((1, 1), dtype=np.uint8), fail=True)


def _make_project(tmp_path: Path) -> tuple[Path, Path]:
    dense = tmp_path / "processing_cache" / "dense"
    (dense / "sparse").mkdir(parents=True)
    images = dense / "images"
    images.mkdir()
    return tmp_path, images


def _write_image(
    path: Path, width: int = 160, height: int = 120, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    import cv2

    assert cv2.imwrite(str(path), rgb[..., ::-1])
    return rgb


def _rect_mask(
    width: int, height: int, box: tuple[int, int, int, int], value: int
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = value
    return mask


# ------------------------------------------------------------------------------------------------ pixelation


def test_person_box_is_pixelated_and_outside_is_unchanged() -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    rng = np.random.default_rng(7)
    image = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    mask = _rect_mask(160, 120, (40, 30, 90, 80), pm.MASK_PERSON)
    blurred = pm.apply_privacy(image, mask)

    # inside the pixelation blocks the variance collapses and most neighbours repeat the block colour
    inner = blurred[38:78, 48:98]
    original = image[38:78, 48:98]
    assert inner.astype(float).var() < original.astype(float).var() / 10.0
    assert np.all(inner[:, 1:] == inner[:, :-1], axis=2).mean() > 0.5
    # far away from the box nothing changed
    assert np.array_equal(blurred[100:120, 120:160], image[100:120, 120:160])
    assert np.array_equal(blurred[0:10, 0:20], image[0:10, 0:20])


def test_screen_frame_outline_stays_visible_and_inner_content_is_pixelated() -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    rng = np.random.default_rng(11)
    image = rng.integers(0, 255, (140, 180, 3), dtype=np.uint8)
    mask = _rect_mask(180, 140, (20, 20, 160, 120), pm.MASK_SCREEN)
    blurred = pm.apply_privacy(image, mask)

    # the outer 4 px ring (the frame) is untouched
    assert np.array_equal(blurred[20, 20:160], image[20, 20:160])
    assert np.array_equal(blurred[20:120, 20], image[20:120, 20])
    # inside a pixelation block the pixels are constant; over the whole inner area the variance collapses
    inner = blurred[45:80, 60:120]
    original = image[45:80, 60:120]
    assert inner.astype(float).var() < original.astype(float).var() / 10.0
    adjacent_equal = np.all(inner[:, 1:] == inner[:, :-1], axis=2).mean()
    assert adjacent_equal > 0.5  # most neighbours repeat the block colour


def test_thin_screen_mask_is_still_pixelated() -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    rng = np.random.default_rng(13)
    image = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[30, 10:70] = (
        pm.MASK_SCREEN
    )  # one pixel tall: thinner than the 4 px frame erosion
    blurred = pm.apply_privacy(image, mask)

    changed = np.any(blurred != image, axis=2)
    assert changed[
        30, 10:70
    ].any()  # the whole mask is pixelated when erosion would remove it


def test_privacy_image_returns_none_without_a_mask(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    image = _write_image(images / "v.jpg")
    assert pm.privacy_image(project, images / "v.jpg", image) is None
    assert pm.mask_for_image(project, images / "v.jpg") is None


# ------------------------------------------------------------------------------------------------ build / cache


def test_build_caches_masks_and_reuses_them(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    image = _write_image(images / "v.jpg")
    labels = _rect_mask(160, 120, (10, 10, 60, 60), pm.MASK_PERSON)
    labels[10:50, 90:130] = (
        pm.MASK_SCREEN
    )  # small rectangular monitor (8.3 % of the image)

    first = pm.build_privacy_masks(
        project, ["v.jpg"], labeler=FakeLabeler(labels), gpu_free_gb_value=24.0
    )
    assert (
        first["status"] == pm.STATUS_OK and first["built"] == 1 and first["reused"] == 0
    )
    mask_path = pm.cache_dir(project) / first["views"]["v.jpg"]["mask"]
    assert mask_path.is_file()
    cached = pm.mask_for_image(project, images / "v.jpg")
    assert cached is not None and set(np.unique(cached)) == {0, 1, 2}

    labeler = FakeLabeler(labels)
    second = pm.build_privacy_masks(
        project, ["v.jpg"], labeler=labeler, gpu_free_gb_value=24.0
    )
    assert (
        second["status"] == pm.STATUS_OK
        and second["built"] == 0
        and second["reused"] == 1
    )
    assert labeler.calls == 0  # a valid cache never runs SAM again

    blurred = pm.privacy_image(project, images / "v.jpg", image)
    assert blurred is not None and blurred.shape == image.shape


def test_stale_cache_is_rebuilt_after_the_image_changes(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg", 160, 120, seed=1)
    labels = _rect_mask(160, 120, (10, 10, 60, 60), pm.MASK_PERSON)
    pm.build_privacy_masks(
        project, ["v.jpg"], labeler=FakeLabeler(labels), gpu_free_gb_value=24.0
    )

    # a different image at a different size -> mtime / size change, the cached mask is stale
    _write_image(images / "v.jpg", 200, 140, seed=2)
    new_labels = _rect_mask(200, 140, (70, 40, 100, 80), pm.MASK_SCREEN)
    labeler = FakeLabeler(new_labels)
    rebuilt = pm.build_privacy_masks(
        project, ["v.jpg"], labeler=labeler, gpu_free_gb_value=24.0
    )
    assert rebuilt["built"] == 1 and labeler.calls == 1
    mask = pm.mask_for_image(project, images / "v.jpg")
    assert mask is not None and mask.shape == (140, 200)
    assert mask[70, 90] == pm.MASK_SCREEN

    # a new prompt version also invalidates the cache
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(pm, "PRIVACY_VERSION", "999")
        bumped_labeler = FakeLabeler(new_labels)
        bumped = pm.build_privacy_masks(
            project, ["v.jpg"], labeler=bumped_labeler, gpu_free_gb_value=24.0
        )
        assert bumped["built"] == 1 and bumped_labeler.calls == 1
    finally:
        monkeypatch.undo()


def test_small_reused_screen_is_kept_and_window_labeler_runs(
    tmp_path: Path,
) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    classified = project / "products" / "classified"
    classified.mkdir(parents=True)
    product = {
        "schema_version": 1,
        "frame_probe": [],
        "views": [
            {
                "name": "v.jpg",
                "size": [160, 120],
                "masks": [
                    {
                        "label": "computer monitor",
                        "conf": 0.9,
                        "cut": False,
                        "outline": [[90, 70], [130, 70], [130, 110], [90, 110]],
                    },
                    {
                        "label": "ceiling light",
                        "conf": 0.8,
                        "cut": False,
                        "outline": [[10, 10], [20, 10], [20, 20], [10, 20]],
                    },
                ],
            }
        ],
    }
    with gzip.open(
        classified / "screen_masks.json.gz", "wt", encoding="utf-8"
    ) as handle:
        json.dump(product, handle)

    person_labels = _rect_mask(160, 120, (5, 60, 40, 110), pm.MASK_PERSON)
    person_labeler = FakeLabeler(person_labels)
    window_labeler = FakeLabeler(np.zeros((120, 160), dtype=np.uint8))
    result = pm.build_privacy_masks(
        project,
        ["v.jpg"],
        labeler=person_labeler,
        window_labeler=window_labeler,
        gpu_free_gb_value=24.0,
    )
    assert (
        result["status"] == pm.STATUS_OK
        and result["views"]["v.jpg"]["screen_reused"] is True
    )
    assert person_labeler.calls == 1 and window_labeler.calls == 1
    mask = pm.mask_for_image(project, images / "v.jpg")
    assert mask is not None
    assert mask[90, 100] == pm.MASK_SCREEN  # the small rectangular monitor is accepted
    assert mask[12, 12] == pm.MASK_NONE  # a ceiling light is not a screen


def test_reused_screen_outline_does_not_overwrite_a_person(
    tmp_path: Path,
) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    classified = project / "products" / "classified"
    classified.mkdir(parents=True)
    product = {
        "schema_version": 1,
        "frame_probe": [],
        "views": [
            {
                "name": "v.jpg",
                "size": [160, 120],
                "masks": [
                    {
                        "label": "television",
                        "conf": 0.9,
                        "cut": False,
                        "outline": [[60, 30], [100, 30], [100, 70], [60, 70]],
                    }
                ],
            }
        ],
    }
    with gzip.open(
        classified / "screen_masks.json.gz", "wt", encoding="utf-8"
    ) as handle:
        json.dump(product, handle)

    person_labels = _rect_mask(
        160, 120, (70, 50, 110, 90), pm.MASK_PERSON
    )  # a person in front of the screen
    person_labeler = FakeLabeler(person_labels)
    window_labeler = FakeLabeler(np.zeros((120, 160), dtype=np.uint8))
    pm.build_privacy_masks(
        project,
        ["v.jpg"],
        labeler=person_labeler,
        window_labeler=window_labeler,
        gpu_free_gb_value=24.0,
    )
    mask = pm.mask_for_image(project, images / "v.jpg")
    assert mask is not None
    assert mask[60, 80] == pm.MASK_PERSON  # a person keeps the harder person blur
    assert mask[35, 65] == pm.MASK_SCREEN  # the rest of the screen is still masked


def test_big_quadrilateral_less_blob_is_rejected(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    labels = np.zeros((120, 160), dtype=np.uint8)
    labels[15:105, 40:60] = pm.MASK_SCREEN  # vertical bar
    labels[55:75, 15:145] = (
        pm.MASK_SCREEN
    )  # horizontal bar -> big cross, ~21 % area, low fill
    pm.build_privacy_masks(
        project, ["v.jpg"], labeler=FakeLabeler(labels), gpu_free_gb_value=24.0
    )
    mask = pm.mask_for_image(project, images / "v.jpg")
    assert mask is not None and np.count_nonzero(mask == pm.MASK_SCREEN) == 0


def test_window_overlapping_reused_polygon_is_rejected(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    classified = project / "products" / "classified"
    classified.mkdir(parents=True)
    product = {
        "schema_version": 1,
        "frame_probe": [],
        "views": [
            {
                "name": "v.jpg",
                "size": [160, 120],
                "masks": [
                    {
                        "label": "television",
                        "conf": 0.9,
                        "cut": False,
                        "outline": [[60, 30], [100, 30], [100, 70], [60, 70]],
                    }
                ],
            }
        ],
    }
    with gzip.open(
        classified / "screen_masks.json.gz", "wt", encoding="utf-8"
    ) as handle:
        json.dump(product, handle)

    person_labeler = FakeLabeler(np.zeros((120, 160), dtype=np.uint8))
    window_labeler = FakeLabeler(_rect_mask(160, 120, (55, 25, 105, 75), 1))
    pm.build_privacy_masks(
        project,
        ["v.jpg"],
        labeler=person_labeler,
        window_labeler=window_labeler,
        gpu_free_gb_value=24.0,
    )
    mask = pm.mask_for_image(project, images / "v.jpg")
    assert mask is not None and np.count_nonzero(mask == pm.MASK_SCREEN) == 0


def test_small_rectangular_monitor_is_accepted(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    labels = _rect_mask(160, 120, (60, 40, 100, 80), pm.MASK_SCREEN)
    pm.build_privacy_masks(
        project, ["v.jpg"], labeler=FakeLabeler(labels), gpu_free_gb_value=24.0
    )
    mask = pm.mask_for_image(project, images / "v.jpg")
    assert mask is not None
    assert mask[60, 80] == pm.MASK_SCREEN
    assert np.count_nonzero(mask == pm.MASK_SCREEN) > 0


def test_person_is_unaffected_by_screen_rules(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    labels = np.zeros((120, 160), dtype=np.uint8)
    labels[30:90, 20:60] = pm.MASK_PERSON
    labels[10:110, 100:120] = (
        pm.MASK_SCREEN
    )  # big non-rectangular blob, rejected as a screen
    labels[50:70, 80:150] = pm.MASK_SCREEN
    pm.build_privacy_masks(
        project, ["v.jpg"], labeler=FakeLabeler(labels), gpu_free_gb_value=24.0
    )
    mask = pm.mask_for_image(project, images / "v.jpg")
    assert mask is not None
    assert mask[50, 40] == pm.MASK_PERSON
    assert np.count_nonzero(mask == pm.MASK_PERSON) == 60 * 40
    assert np.count_nonzero(mask == pm.MASK_SCREEN) == 0


def test_gpu_too_full_never_loads_the_labeler(tmp_path: Path) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    exploding = ExplodingLabeler()
    result = pm.build_privacy_masks(
        project, ["v.jpg"], labeler=exploding, gpu_free_gb_value=1.0, min_gpu_gb=6.0
    )
    assert result["status"] == pm.STATUS_MISSING and result["built"] == 0
    assert exploding.calls == 0  # SAM was never touched
    assert "GPU" in result["reason"]
    assert pm.mask_for_image(project, images / "v.jpg") is None


# ------------------------------------------------------------------------------------------------ photos choke point


def _fake_photo_model(project: Path, images: Path):
    from samcloud.tools.class_audit.cameras import View

    from samcloud.assistant import photos

    view = View(0, "v.jpg", np.eye(3), np.zeros(3), 120.0, 120.0, 80.0, 60.0, 160, 120)
    layout = SimpleNamespace(
        root=project,
        image_path=lambda name: (images / name) if (images / name).is_file() else None,
        depth_path=lambda name: None,
    )
    return photos, photos._Model(layout, [view], np.asarray([view.center])), view


def _patch_simple_ranking(
    monkeypatch: pytest.MonkeyPatch, photos: Any, view: Any
) -> None:
    monkeypatch.setattr(
        photos, "_rank_views", lambda *args, **kwargs: [(1.0, view, (10, 10, 120, 100))]
    )
    monkeypatch.setattr(photos, "_visible_share", lambda *args, **kwargs: 1.0)


def test_missing_mask_withholds_the_photo_and_notes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    photos, model, view = _fake_photo_model(project, images)
    _patch_simple_ranking(monkeypatch, photos, view)
    monkeypatch.setattr(
        photos,
        "_ensure_privacy_masks",
        lambda project_, names: {"status": pm.STATUS_MISSING, "missing": list(names)},
    )

    result = photos._photos(
        model, np.zeros((7, 3)) + [0.0, 0.0, 5.0], max_images=3, max_distance=12.0
    )
    assert result["images"] == []
    assert result["withheld"] == 1
    assert result["reason"] == pm.WITHHELD_NOTE
    assert result["withheld_note"] == pm.WITHHELD_NOTE


def test_photos_are_delivered_blurred_when_a_mask_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    image = _write_image(images / "v.jpg")
    labels = _rect_mask(160, 120, (40, 30, 100, 90), pm.MASK_PERSON)
    pm.build_privacy_masks(
        project, ["v.jpg"], labeler=FakeLabeler(labels), gpu_free_gb_value=24.0
    )

    photos, model, view = _fake_photo_model(project, images)
    _patch_simple_ranking(monkeypatch, photos, view)
    monkeypatch.setattr(photos, "_draw_outline", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        photos,
        "_ensure_privacy_masks",
        lambda project_, names: {"status": pm.STATUS_OK},
    )

    result = photos._photos(
        model, np.zeros((7, 3)) + [0.0, 0.0, 5.0], max_images=3, max_distance=12.0
    )
    assert result["images"] and not result.get("withheld")

    import cv2

    decoded = cv2.imdecode(
        np.frombuffer(result["images"][0], np.uint8), cv2.IMREAD_COLOR
    )
    assert decoded is not None
    # the crop covers the whole 160 x 120 image; the person box (40..100, 30..90) is pixelated in the JPEG
    window = decoded[30:90, 40:100].astype(float)
    original_window = image[30:90, 40:100].astype(float)
    assert window.var() < original_window.var() / 10.0


def test_gpu_too_full_withholds_photos_without_loading_sam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant.visual import privacy_masks as pm

    project, images = _make_project(tmp_path)
    _write_image(images / "v.jpg")
    photos, model, view = _fake_photo_model(project, images)
    _patch_simple_ranking(monkeypatch, photos, view)
    exploding = ExplodingLabeler()
    monkeypatch.setattr(pm, "gpu_free_gb", lambda: 0.5)
    monkeypatch.setattr(
        photos,
        "_ensure_privacy_masks",
        lambda project_, names: pm.ensure_privacy_masks(
            project_, names, labeler=exploding
        ),
    )

    result = photos._photos(
        model, np.zeros((7, 3)) + [0.0, 0.0, 5.0], max_images=3, max_distance=12.0
    )
    assert result["images"] == [] and result["reason"] == pm.WITHHELD_NOTE
    assert exploding.calls == 0


def test_privacy_blur_setting_cannot_be_switched_off(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from samcloud.assistant.settings import AssistantSettings, USER_FIELDS, _apply

    settings = AssistantSettings()
    assert settings.privacy_blur is True and settings.privacy_min_gpu_gb == 6.0
    assert (
        settings.privacy_screen_min_conf == 0.5
        and settings.privacy_screen_max_share == 0.12
        and settings.privacy_screen_min_fill == 0.8
    )
    assert "privacy_blur" not in USER_FIELDS and "privacy_min_gpu_gb" not in USER_FIELDS
    assert (
        "privacy_screen_min_conf" not in USER_FIELDS
        and "privacy_screen_max_share" not in USER_FIELDS
    )
    _apply(settings, {"privacy_blur": False, "privacy_min_gpu_gb": 8})
    assert settings.privacy_blur is True  # a false value is ignored
    assert settings.privacy_min_gpu_gb == 8.0
    _apply(settings, {"privacy_min_gpu_gb": 0})
    assert (
        settings.privacy_min_gpu_gb == 6.0
    )  # a zero margin must not switch the gate off
    _apply(settings, {"privacy_screen_max_share": 0})
    assert settings.privacy_screen_max_share == 0.12
    assert any(
        "privacy_blur is always on" in record.message for record in caplog.records
    )


# ------------------------------------------------------------------------------------------------ dossier cache key


def test_dossier_cache_key_changes_with_the_privacy_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from samcloud.assistant.dossier.build import DossierBuilder
    from samcloud.assistant.visual import privacy_masks as pm

    class Adapter:
        kind = ""
        project = Path(".")
        scope = "level_1"
        margin_m = 0.6

        def stamp(self) -> str:
            return "inputs"

        def items(self) -> list[Any]:
            return []

    class Item:
        id = "W001"
        signature = "sig"
        bounds = (0.0, 0.0, 1.0, 1.0)

    builder = DossierBuilder(Adapter(), photos=True)
    with_photos = builder.key(Item(), True)
    without_photos = builder.key(Item(), False)
    monkeypatch.setattr(pm, "PRIVACY_VERSION", "999")
    assert builder.key(Item(), True) != with_photos
    assert (
        builder.key(Item(), False) == without_photos
    )  # photo-less dossiers keep their key
