# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Regression tests: architectural window rules (``facade_windows``), the trusted photo/grid merge
(``facade_photos.merge_photo_candidates``) and the fail-closed privacy-mask cache (``privacy_masks``).

Synthetic data only; everything runs on the CPU in well under a second.
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest

from samcloud.assistant.visual import privacy_masks
from samcloud.buildings import facade_photos, facade_windows

STOREY_SILLS = (1.0, 4.2, 7.4)  # three storeys, 3.2 m apart
WINDOW_WIDTH = 1.4
WINDOW_HEIGHT = 2.0
BAY_PITCH = 2.5
BAYS = 6


JITTER = np.array([-0.06, -0.036, -0.012, 0.012, 0.036, 0.06])


def _grid(seed: int = 20241206) -> list[dict]:
    """3 storeys x 6 bays of 1.4 x 2.0 m windows, every edge jittered by up to +-6 cm.

    A fixed seed permutes the symmetric +-6 cm jitter set per edge and row, so the median sill / lintel of each
    row stays exactly on the ideal grid while every single detection is noisy.
    """
    rng = np.random.default_rng(seed)
    items: list[dict] = []
    for sill in STOREY_SILLS:
        u0_jitter = JITTER[rng.permutation(BAYS)]
        u1_jitter = JITTER[rng.permutation(BAYS)]
        z0_jitter = JITTER[rng.permutation(BAYS)]
        z1_jitter = JITTER[rng.permutation(BAYS)]
        for bay in range(BAYS):
            u0 = 0.5 + bay * BAY_PITCH
            items.append(
                {
                    "kind": "window",
                    "u0": float(u0 + u0_jitter[bay]),
                    "u1": float(u0 + WINDOW_WIDTH + u1_jitter[bay]),
                    "z0": float(sill + z0_jitter[bay]),
                    "z1": float(sill + WINDOW_HEIGHT + z1_jitter[bay]),
                }
            )
    return items


def _overlap(a: dict, b: dict) -> float:
    return max(0.0, min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])) * max(
        0.0, min(a["z1"], b["z1"]) - max(a["z0"], b["z0"])
    )


# ---------------------------------------------------------------------------------------------- facade_windows.window_rules
def test_noisy_grid_becomes_one_clean_row_per_storey() -> None:
    items = _grid()
    result, counts = facade_windows.window_rules(items)

    assert len(result) == 18
    assert counts["too_small"] == 0 and counts["too_wide"] == 0
    assert facade_windows.regularity(result)["score"] == 1.0

    rows: dict[float, list[dict]] = {}
    for rect in result:
        rows.setdefault(round(rect["z0"], 6), []).append(rect)
    assert len(rows) == 3
    for members in rows.values():
        assert len(members) == 6
        assert np.ptp([rect["z0"] for rect in members]) < 1e-6
        assert np.ptp([rect["z1"] for rect in members]) < 1e-6


def test_tiny_window_is_dropped_as_too_small() -> None:
    result, counts = facade_windows.window_rules(
        [{"kind": "window", "u0": 0.0, "u1": 0.1, "z0": 0.0, "z1": 0.1}]
    )

    assert result == []
    assert counts["too_small"] == 1


def test_overlapping_windows_do_not_both_survive() -> None:
    items = [
        {"kind": "window", "u0": 0.0, "u1": 1.4, "z0": 1.0, "z1": 3.0},
        {"kind": "window", "u0": 0.3, "u1": 1.7, "z0": 1.0, "z1": 3.0},
    ]
    result, _counts = facade_windows.window_rules(items)

    assert result
    for index, first in enumerate(result):
        for second in result[index + 1 :]:
            assert _overlap(first, second) <= 1e-9


def test_window_spanning_two_storeys_is_split() -> None:
    grid = _grid()
    _levels, storey = facade_windows.storey_levels(grid)
    assert storey is not None
    assert storey == pytest.approx(3.2, abs=0.01)

    spanning = {"kind": "window", "u0": 15.0, "u1": 16.4, "z0": 1.0, "z1": 6.2}
    result, counts = facade_windows.window_rules(grid + [spanning])

    assert counts["split_storeys"] == 1
    # no piece is higher than one storey minus the slab margin
    assert all(rect["z1"] - rect["z0"] <= storey - 0.3 + 1e-6 for rect in result)
    # the spanning opening became (at least) two pieces in its own u range
    pieces = [rect for rect in result if _overlap(rect, spanning) > 1e-6]
    assert len(pieces) >= 2


def test_stacked_sashes_of_one_bay_are_merged() -> None:
    grid = _grid()
    sashes = [
        {"kind": "window", "u0": 17.0, "u1": 18.4, "z0": 1.0, "z1": 2.0},
        {"kind": "window", "u0": 17.0, "u1": 18.4, "z0": 2.1, "z1": 3.0},
    ]
    result, counts = facade_windows.window_rules(grid + sashes)

    assert counts["merged_sashes"] >= 1
    bay = [rect for rect in result if _overlap(rect, sashes[0]) > 1e-6]
    assert len(bay) == 1
    assert bay[0]["z0"] == pytest.approx(1.0, abs=0.05)
    assert bay[0]["z1"] == pytest.approx(3.0, abs=0.05)


def test_window_band_is_split_into_units() -> None:
    grid = _grid()
    band = {
        "kind": "window",
        "u0": 19.0,
        "u1": 22.0,
        "z0": 1.0,
        "z1": 2.4,
    }  # 3 m = 2 x 1.4 m + 0.2 m
    result, counts = facade_windows.window_rules(grid + [band])

    assert counts["split_bands"] == 1
    pieces = [rect for rect in result if _overlap(rect, band) > 1e-6]
    assert len(pieces) == 2
    assert all(rect["u1"] - rect["u0"] < band["u1"] - band["u0"] for rect in pieces)


def test_neighbouring_windows_keep_min_spacing() -> None:
    items = [
        {"kind": "window", "u0": 0.0, "u1": 1.4, "z0": 1.0, "z1": 3.0},
        {"kind": "window", "u0": 1.42, "u1": 2.82, "z0": 1.0, "z1": 3.0},  # 2 cm apart (below the 5 cm mullion minimum)
    ]
    result, counts = facade_windows.window_rules(items)

    assert len(result) == 2
    gap = result[1]["u0"] - result[0]["u1"]
    assert gap >= facade_windows.window_settings(None)["min_spacing_m"] - 1e-9
    assert counts["spaced"] >= 1


def test_wide_window_needs_a_curtain() -> None:
    wide = {"kind": "window", "u0": 0.0, "u1": 7.0, "z0": 1.0, "z1": 3.0}

    dropped, counts = facade_windows.window_rules([dict(wide)])
    assert dropped == []
    assert counts["too_wide"] == 1

    kept, counts_curtain = facade_windows.window_rules([{**wide, "curtain": True}])
    assert len(kept) == 1
    assert counts_curtain["too_wide"] == 0
    assert kept[0]["u1"] - kept[0]["u0"] == pytest.approx(7.0, abs=1e-6)


def test_storey_levels_of_the_grid() -> None:
    levels, storey = facade_windows.storey_levels(_grid())

    assert len(levels) == 3
    assert storey == pytest.approx(3.2, abs=0.01)


# -------------------------------------------------------------------------------------- facade_photos.merge_photo_candidates
def _grid_candidate() -> dict:
    return {
        "kind": "window",
        "u0": 0.0,
        "u1": 1.4,
        "z0": 1.0,
        "z1": 3.0,
        "points": 5,
        "views": 2,
        "median_views": 2.0,
        "score": 20.0,
        "inside": True,
    }


def test_trusted_photo_partly_over_a_grid_candidate_is_merged() -> None:
    settings = facade_photos.photo_settings(None)
    # only 0.2 m x 2 m overlap (< 30 % of the smaller rectangle): not a "grid-supported" photo opening
    photo = {
        "kind": "window",
        "u0": 1.2,
        "u1": 2.6,
        "z0": 1.0,
        "z1": 3.0,
        "photo_views": 1,
        "trusted": True,
        "source": "ortho_sam",
    }
    merged, rejected = facade_photos.merge_photo_candidates(
        [_grid_candidate()], [photo], None, settings
    )

    assert rejected == []
    assert len(merged) == 1  # the touched grid candidate is not kept a second time
    assert merged[0]["trusted"] is True
    assert merged[0]["source"] == "ortho_sam"  # source kept
    assert merged[0]["points"] == 5  # point evidence of the touched grid candidate
    assert merged[0]["u0"] == pytest.approx(1.2)
    assert merged[0]["u1"] == pytest.approx(2.6)


def test_untrusted_photo_partly_over_a_grid_candidate_is_rejected() -> None:
    settings = facade_photos.photo_settings(None)
    photo = {
        "kind": "window",
        "u0": 1.2,
        "u1": 2.6,
        "z0": 1.0,
        "z1": 3.0,
        "photo_views": 1,  # without "trusted"
    }
    merged, rejected = facade_photos.merge_photo_candidates(
        [_grid_candidate()], [photo], None, settings
    )

    assert any("partly over a grid opening" in reason for reason, _item in rejected)
    # the grid candidate itself is kept (as the point-grid finding), the photo rectangle is rejected
    assert len(merged) == 1
    assert merged[0]["u0"] == pytest.approx(0.0)
    assert merged[0].get("trusted") is None


# ------------------------------------------------------------------------------------------- privacy_masks.mask_for_image
def _fake_project(tmp_path):
    """Project with ``photos/img.jpg`` plus a cached mask; returns (project, image, sha1, stat)."""
    project = tmp_path / "project"
    (project / "photos").mkdir(parents=True)
    image = project / "photos" / "img.jpg"
    cv2.imwrite(str(image), np.full((8, 8, 3), 200, np.uint8))
    digest = hashlib.sha1(image.read_bytes()).hexdigest()
    stat = image.stat()

    cache = privacy_masks.cache_dir(project)
    cache.mkdir(parents=True)
    mask = np.zeros((8, 8), np.uint8)
    mask[2:6, 2:6] = 7
    cv2.imwrite(str(cache / "img_mask.png"), mask)
    (tmp_path / "elsewhere").mkdir()  # the index path points into "another folder"
    return project, image, digest, stat


def _store_entry(project, entry: dict) -> None:
    index = privacy_masks._load_index(project)
    index["masks"]["img"] = entry
    privacy_masks._save_index(project, index)


def _base_entry(tmp_path, digest: str, stat, **overrides) -> dict:
    entry = {
        "name": "img.jpg",
        "path": str(
            tmp_path / "elsewhere" / "img.jpg"
        ),  # absolute path in another folder
        "rel_path": "photos/img.jpg",
        "sha1": digest,
        "mtime_ns": 1,  # deliberately differs from the real mtime
        "size_bytes": stat.st_size,
        "prompt_version": privacy_masks.PRIVACY_VERSION,
        "mask": "img_mask.png",
    }
    entry.update(overrides)
    return entry


def test_mask_reused_by_relative_path_and_content_hash(tmp_path) -> None:
    project, image, digest, stat = _fake_project(tmp_path)
    _store_entry(project, _base_entry(tmp_path, digest, stat))

    mask = privacy_masks.mask_for_image(project, image)

    assert mask is not None
    assert mask.shape == (8, 8)


def test_changed_image_content_fails_closed(tmp_path) -> None:
    project, image, digest, stat = _fake_project(tmp_path)
    _store_entry(project, _base_entry(tmp_path, digest, stat))

    # different pixels and a different file size: neither mtime nor content hash fit any more
    cv2.imwrite(str(image), np.full((9, 9, 3), 10, np.uint8))

    assert privacy_masks.mask_for_image(project, image) is None


def test_entry_without_sha1_and_wrong_mtime_fails_closed(tmp_path) -> None:
    project, image, digest, stat = _fake_project(tmp_path)
    entry = _base_entry(tmp_path, digest, stat)
    del entry["sha1"]  # no content hash ...
    entry["mtime_ns"] = 1  # ... and a stale mtime
    _store_entry(project, entry)

    assert privacy_masks.mask_for_image(project, image) is None


def test_unchanged_absolute_path_still_works(tmp_path) -> None:
    project, image, digest, stat = _fake_project(tmp_path)
    _store_entry(
        project,
        _base_entry(
            tmp_path,
            digest,
            stat,
            path=str(image.resolve()),
            mtime_ns=stat.st_mtime_ns,
        ),
    )

    assert privacy_masks.mask_for_image(project, image) is not None
