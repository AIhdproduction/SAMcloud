# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tests for preferring already-masked views when privacy masks cannot be built (GPU full)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from samcloud.assistant import photos
from samcloud.assistant.visual import privacy_masks
from samcloud.tools.class_audit import cameras

BOX_OUTLINE = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
BOX_Z_RANGE = (0.0, 1.0)
TARGET = (0.0, 0.0, 0.5)
IMG_W = 640
IMG_H = 480


@pytest.fixture(autouse=True)
def _clear_photo_cache() -> Any:
    photos.clear_cache()
    yield
    photos.clear_cache()


def _make_plan() -> SimpleNamespace:
    return SimpleNamespace(
        units_per_metre=1.0,
        floor_z=0.0,
        frame={
            "origin": [0.0, 0.0, 0.0],
            "scale_factor": 1.0,
            "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
    )


def _write_test_image(path: Path, value: int = 180) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((IMG_H, IMG_W, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _add_disk_mask(project: Path, view_name: str, image_path: Path, index_masks: dict[str, Any]) -> None:
    key = privacy_masks._view_key(view_name)
    mask_name = f"{key}{privacy_masks.MASK_SUFFIX}"
    mask_path = privacy_masks.cache_dir(project) / mask_name
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[40:140, 40:140] = privacy_masks.MASK_PERSON
    assert cv2.imwrite(str(mask_path), mask)
    stat = image_path.stat()
    resolved = image_path.resolve()
    index_masks[key] = {
        "name": view_name,
        "path": str(resolved),
        "rel_path": resolved.relative_to(project.resolve()).as_posix(),
        "width": IMG_W,
        "height": IMG_H,
        "mtime_ns": int(stat.st_mtime_ns),
        "size_bytes": int(stat.st_size),
        "prompt_version": privacy_masks.PRIVACY_VERSION,
        "mask": mask_name,
    }


def _build_scene(project: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[cameras.View], list[str], list[str]]:
    sparse_dir = project / "processing_cache" / "dense" / "sparse"
    images_dir = project / "processing_cache" / "dense" / "images"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    views: list[cameras.View] = []
    unmasked_names: list[str] = []
    masked_names: list[str] = []

    def add_view(name: str, radius: float, angle_deg: float) -> Path:
        rad = math.radians(angle_deg)
        eye = [radius * math.cos(rad), radius * math.sin(rad), 0.5]
        view = cameras.look_at(eye, TARGET, fov_deg=60.0, width=IMG_W, height=IMG_H, name=name)
        views.append(view)
        img_path = images_dir / name
        _write_test_image(img_path)
        return img_path

    # 32 closer views (16 at 3.0 m, 16 at 3.2 m) outrank the 4 farther views (3.4 m) in both score and spread order.
    for i in range(16):
        name = f"close_a_{i:02d}.jpg"
        add_view(name, 3.0, i * 22.5)
        unmasked_names.append(name)
    for i in range(16):
        name = f"close_b_{i:02d}.jpg"
        add_view(name, 3.2, i * 22.5 + 11.25)
        unmasked_names.append(name)
    for i, angle in enumerate((0.0, 90.0, 180.0, 270.0)):
        name = f"far_masked_{i:02d}.jpg"
        add_view(name, 3.4, angle)
        masked_names.append(name)

    monkeypatch.setattr(cameras, "load_dense_views", lambda _sparse: list(views))
    return views, unmasked_names, masked_names


def test_gpu_full_prefers_masked_views_from_mask_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    _views, _unmasked_names, masked_names = _build_scene(project, monkeypatch)
    images_dir = project / "processing_cache" / "dense" / "images"

    index_masks: dict[str, Any] = {}
    for name in masked_names:
        _add_disk_mask(project, name, images_dir / name, index_masks)
    privacy_masks._save_index(project, {"schema_version": privacy_masks.INDEX_SCHEMA, "masks": index_masks})

    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 1.5)

    result = photos.element_photos(
        project, _make_plan(), BOX_OUTLINE, BOX_Z_RANGE, max_images=3, min_angle_deg=20.0
    )

    chosen_names = [row["view"] for row in result["views"]]
    assert len(result["images"]) == 3
    assert len(chosen_names) == 3
    assert set(chosen_names) <= set(masked_names)
    assert not result.get("withheld")


def test_gpu_full_with_no_masks_stays_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    _build_scene(project, monkeypatch)
    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 1.0)

    result = photos.element_photos(
        project, _make_plan(), BOX_OUTLINE, BOX_Z_RANGE, max_images=3, min_angle_deg=20.0
    )

    assert result["images"] == []
    assert result["views"] == []
    assert result.get("withheld", 0) > 0
    assert result["reason"] == privacy_masks.WITHHELD_NOTE
    assert result["withheld_note"] == privacy_masks.WITHHELD_NOTE


def test_gpu_full_partial_masks_returns_masked_and_withholds_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    _views, _unmasked_names, masked_names = _build_scene(project, monkeypatch)
    images_dir = project / "processing_cache" / "dense" / "images"

    only_masked = masked_names[0]
    index_masks: dict[str, Any] = {}
    _add_disk_mask(project, only_masked, images_dir / only_masked, index_masks)
    privacy_masks._save_index(project, {"schema_version": privacy_masks.INDEX_SCHEMA, "masks": index_masks})

    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 0.5)

    result = photos.element_photos(
        project, _make_plan(), BOX_OUTLINE, BOX_Z_RANGE, max_images=3, min_angle_deg=20.0
    )

    chosen_names = [row["view"] for row in result["views"]]
    assert chosen_names == [only_masked]
    assert len(result["images"]) == 1
    assert result["withheld"] == 2
    assert privacy_masks.WITHHELD_NOTE in result["reason"]


def test_gpu_free_selection_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    _views, unmasked_names, masked_names = _build_scene(project, monkeypatch)
    images_dir = project / "processing_cache" / "dense" / "images"

    # Pre-populate masks only on the lower-ranked views; with GPU free they must not displace better views.
    index_masks: dict[str, Any] = {}
    for name in masked_names:
        _add_disk_mask(project, name, images_dir / name, index_masks)
    privacy_masks._save_index(project, {"schema_version": privacy_masks.INDEX_SCHEMA, "masks": index_masks})

    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 12.0)
    ensured: list[str] = []

    def fake_ensure(proj: Path, view_names: list[str]) -> dict[str, Any]:
        ensured.extend(view_names)
        for view_name in view_names:
            _add_disk_mask(proj, view_name, images_dir / view_name, index_masks)
        privacy_masks._save_index(proj, {"schema_version": privacy_masks.INDEX_SCHEMA, "masks": index_masks})
        return {"status": privacy_masks.STATUS_OK, "built": len(view_names)}

    monkeypatch.setattr(photos, "_ensure_privacy_masks", fake_ensure)

    result = photos.element_photos(
        project, _make_plan(), BOX_OUTLINE, BOX_Z_RANGE, max_images=3, min_angle_deg=20.0
    )

    chosen_names = [row["view"] for row in result["views"]]
    assert len(result["images"]) == 3
    assert set(chosen_names) <= set(unmasked_names)
    assert not (set(chosen_names) & set(masked_names))
    assert set(ensured) == set(chosen_names)


def test_area_photos_prefers_mocked_mask_lookup_when_gpu_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    _views, _unmasked_names, masked_names = _build_scene(project, monkeypatch)
    wanted = {masked_names[1], masked_names[3]}
    fake_mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)

    monkeypatch.setattr(privacy_masks, "gpu_free_gb", lambda: 2.0)
    monkeypatch.setattr(
        privacy_masks,
        "mask_for_image",
        lambda _proj, path: fake_mask if Path(path).name in wanted else None,
    )

    result = photos.area_photos(project, _make_plan(), BOX_OUTLINE, BOX_Z_RANGE, max_images=2)

    chosen_names = [row["view"] for row in result["views"]]
    assert len(result["images"]) == 2
    assert set(chosen_names) == wanted
    assert not result.get("withheld")
