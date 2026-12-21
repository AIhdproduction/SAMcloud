# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The vectorised instance-mask association in score_points equals the former mask-by-mask loop."""

import numpy as np
import pytest
import torch

import samcloud.engine.sam_labeler as sam_labeler
from samcloud.engine.sam_labeler import (
    HeadFusionLabeler,
    cap_instance_masks,
    compete_instance_masks,
    effective_tile_size,
    instance_mask_pixel_counts,
    iter_tiles,
)
from samcloud.engine.screen_masks import mask_outline

PROMPT_OWNER = np.array([0, 1, 1, 2, 1], dtype=np.int64)


def _random_instances(rng, count, shape):
    """Masks with rectangular blobs of a few probability levels (many ties) and few confidence levels."""
    levels = np.array([0.0, 0.3, 0.44995117, 0.45, 0.5, 0.6, 0.8, 1.0], dtype=np.float32)
    masks = np.zeros((count, *shape), dtype=np.float16)
    for index in range(count):
        for _ in range(int(rng.integers(1, 4))):
            y0, x0 = int(rng.integers(0, shape[0])), int(rng.integers(0, shape[1]))
            y1, x1 = y0 + int(rng.integers(1, shape[0])), x0 + int(rng.integers(1, shape[1]))
            masks[index, y0:y1, x0:x1] = levels[int(rng.integers(0, len(levels)))]
        if index and rng.random() < 0.1:  # exact duplicate of an earlier mask: tie on every pixel
            masks[index] = masks[int(rng.integers(0, index))]
    confidences = rng.choice(np.array([0.5, 0.6, 0.8, 0.9], dtype=np.float32), size=count).astype(np.float32)
    prompts = rng.integers(0, len(PROMPT_OWNER), size=count).astype(np.int32)
    return {"prompt_idx": prompts, "conf": confidences, "masks": masks}


def _labeler(tile_instances, params, secondary=(), record=()):
    labeler = HeadFusionLabeler.__new__(HeadFusionLabeler)
    labeler.class_names = ["a", "b", "c"]
    labeler._flat_prompts = [f"p{index}" for index in range(len(PROMPT_OWNER))]
    labeler._prompt_owner = PROMPT_OWNER
    labeler.tile_size = 100
    labeler.min_overlap_frac = 0.2
    labeler.fine_queries = None
    labeler.last_fine_probs = None
    labeler.last_tile_diagnostics = None
    labeler.instance_classes = {2, 3}
    labeler.instance_params = dict(params)
    labeler.secondary_prompt_ids = set(secondary)
    labeler.record_prompt_ids = set(record)
    labeler.last_instances = None
    calls = [0]

    def _stub_score_tile(tile_img):
        labeler.last_instances = tile_instances[calls[0]]
        calls[0] += 1
        return torch.zeros((3, tile_img.shape[0], tile_img.shape[1]), dtype=torch.float32)

    labeler._score_tile = _stub_score_tile
    return labeler


def _legacy(tile_instances, u, v, width, height, params, secondary_ids=(), record_ids=()):
    """The former per-mask loop of score_points (instance part only), kept verbatim as the reference."""
    secondary_ids, record_ids = set(secondary_ids), set(record_ids)
    point_local_instance = np.full(u.size, -1, dtype=np.int32)
    instance_best = np.zeros(u.size, dtype=np.float32)
    point_secondary_instance = np.full(u.size, -1, dtype=np.int32)
    secondary_best = np.zeros(u.size, dtype=np.float32)
    local_instances, recorded_masks = [], []
    tile_number = 0
    for x0, y0, x1, y1 in iter_tiles(width, height, effective_tile_size(width, height, 100), 0.2):
        selected = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
        if not np.any(selected):
            continue
        raw_instances = tile_instances[tile_number]
        tile_number += 1
        masks = np.asarray(raw_instances.get("masks", ()), dtype=np.float16)
        prompt_indices = np.asarray(raw_instances.get("prompt_idx", ()), dtype=np.int32)
        confidences = np.asarray(raw_instances.get("conf", ()), dtype=np.float32)
        threshold = float(params.get("mask_threshold", 0.5))
        min_pixels = int(params.get("min_mask_pixels", 12))
        local_positions = np.flatnonzero(selected)
        lu = u[selected] - x0
        lv = v[selected] - y0
        tile_h, tile_w = y1 - y0, x1 - x0
        for mask, prompt_idx, confidence in zip(masks, prompt_indices, confidences):
            pixel_count = int(np.count_nonzero(mask >= threshold))
            if pixel_count < min_pixels:
                continue
            if int(prompt_idx) in record_ids:
                outline = mask_outline(mask, (x0, y0, x1, y1), threshold)
                if outline is not None:
                    recorded_masks.append({"prompt_idx": int(prompt_idx), "conf": float(confidence),
                                           "outline": outline[0], "cut": outline[1]})
            mx = np.clip(((lu + 0.5) * mask.shape[1] / tile_w).astype(np.int64), 0, mask.shape[1] - 1)
            my = np.clip(((lv + 0.5) * mask.shape[0] / tile_h).astype(np.int64), 0, mask.shape[0] - 1)
            probabilities = mask[my, mx].astype(np.float32)
            belongs = probabilities >= threshold
            if not np.any(belongs):
                continue
            local_id = len(local_instances)
            local_instances.append({
                "class_id": int(PROMPT_OWNER[int(prompt_idx)]) + 1,
                "prompt_idx": int(prompt_idx),
                "conf": float(confidence),
                "pixel_count": pixel_count,
            })
            positions = local_positions[belongs]
            strength = float(confidence) * probabilities[belongs]
            winner, winning = (
                (point_secondary_instance, secondary_best) if int(prompt_idx) in secondary_ids
                else (point_local_instance, instance_best)
            )
            better = strength > winning[positions]
            if np.any(better):
                chosen = positions[better]
                winner[chosen] = local_id
                winning[chosen] = strength[better]
    return point_local_instance, point_secondary_instance, local_instances, recorded_masks


def _scene(seed, width=230, height=170, points=6000, max_masks=300, shape=(23, 19)):
    rng = np.random.default_rng(seed)
    u = rng.integers(0, width, size=points).astype(np.int64)
    v = rng.integers(0, height, size=points).astype(np.int64)
    tiles = list(iter_tiles(width, height, effective_tile_size(width, height, 100), 0.2))
    instances = [_random_instances(rng, int(rng.integers(0, max_masks + 1)), shape) for _ in tiles]
    return u, v, instances


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("threshold", [0.5, 0.45])
@pytest.mark.parametrize("batch_elements", [None, 97])
def test_vectorised_association_equals_legacy_loop(monkeypatch, seed, threshold, batch_elements):
    if batch_elements is not None:  # forces many small mask batches (ties across batch borders)
        monkeypatch.setattr(sam_labeler, "INSTANCE_BATCH_ELEMENTS", batch_elements)
    width, height = 230, 170
    u, v, instances = _scene(seed, width, height)
    params = {"mask_threshold": threshold, "min_mask_pixels": 12, "max_masks_per_tile": 0}
    out = {}
    _labeler(instances, params, secondary={3}).score_points(
        "x.png", u, v, image=np.zeros((height, width, 3), np.uint8), instances_out=out)
    primary, secondary, meta, _recorded = _legacy(instances, u, v, width, height, params, secondary_ids={3})
    assert len(out["instances"]) > 50
    np.testing.assert_array_equal(out["point_local_instance"], primary)
    np.testing.assert_array_equal(out["point_secondary_instance"], secondary)
    assert out["instances"] == meta


def test_cap_above_mask_count_is_identical_and_records_unchanged():
    width, height = 230, 170
    u, v, instances = _scene(7, width, height, max_masks=120, shape=(40, 40))
    params = {"mask_threshold": 0.5, "min_mask_pixels": 12}  # default cap (400) above every tile's count
    out = {}
    _labeler(instances, params, secondary={3}, record={4}).score_points(
        "x.png", u, v, image=np.zeros((height, width, 3), np.uint8), instances_out=out)
    primary, secondary, meta, recorded = _legacy(instances, u, v, width, height, params, {3}, {4})
    np.testing.assert_array_equal(out["point_local_instance"], primary)
    np.testing.assert_array_equal(out["point_secondary_instance"], secondary)
    assert out["instances"] == meta
    assert len(out["recorded_masks"]) == len(recorded) > 0
    for got, want in zip(out["recorded_masks"], recorded):
        assert got["prompt_idx"] == want["prompt_idx"] and got["conf"] == want["conf"]
        assert got["cut"] == want["cut"]
        np.testing.assert_array_equal(np.asarray(got["outline"]), np.asarray(want["outline"]))


def test_cap_keeps_most_confident_masks_and_logs(capsys):
    width, height = 230, 170
    u, v, instances = _scene(11, width, height, max_masks=300)
    for item in instances:  # distinct confidences: the cap choice is unambiguous
        item["conf"] = np.linspace(0.3, 0.99, len(item["conf"]), dtype=np.float32)[::-1].copy()
    cap = 25
    params = {"mask_threshold": 0.5, "min_mask_pixels": 12, "max_masks_per_tile": cap}
    out = {}
    labeler = _labeler(instances, params, secondary={3})
    labeler.score_points("x.png", u, v, image=np.zeros((height, width, 3), np.uint8), instances_out=out)
    # Reference: the legacy loop on only the masks the cap keeps (min-pixel filter first).
    reduced = []
    for item in instances:
        counts = instance_mask_pixel_counts(np.asarray(item["masks"]), 0.5)
        kept = cap_instance_masks(np.flatnonzero(counts >= 12), item["conf"], cap)
        reduced.append({key: np.asarray(value)[kept] for key, value in item.items()})
    primary, secondary, meta, _recorded = _legacy(reduced, u, v, width, height, params, secondary_ids={3})
    np.testing.assert_array_equal(out["point_local_instance"], primary)
    np.testing.assert_array_equal(out["point_secondary_instance"], secondary)
    assert out["instances"] == meta
    assert labeler.last_score_stats["capped_tiles"] > 0
    assert labeler.last_score_stats["masks_used"] < labeler.last_score_stats["masks"]
    assert "Instance mask cap" in capsys.readouterr().out


def test_cap_instance_masks_order_and_ties():
    confidences = np.array([0.5, 0.9, 0.7, 0.9, 0.1, 0.7], dtype=np.float32)
    candidates = np.array([0, 1, 2, 3, 5])
    assert cap_instance_masks(candidates, confidences, 3).tolist() == [1, 2, 3]
    assert cap_instance_masks(candidates, confidences, 4).tolist() == [1, 2, 3, 5]
    assert cap_instance_masks(candidates, confidences, 0).tolist() == candidates.tolist()
    assert cap_instance_masks(candidates, confidences, 10).tolist() == candidates.tolist()


def test_compete_instance_masks_without_points_or_masks():
    masks = np.full((2, 8, 8), 0.9, dtype=np.float16)
    empty = np.zeros(0, dtype=np.int64)
    has_point, groups = compete_instance_masks(masks, [0, 1], np.array([0.5, 0.6], np.float32),
                                               [False, True], empty, empty, 10, 10, 0.5)
    assert has_point.tolist() == [False, False]
    assert all(len(strength) == 0 and len(winner) == 0 for strength, winner in groups)
    lu = np.array([1, 5]); lv = np.array([2, 9])
    has_point, groups = compete_instance_masks(masks, empty, np.array([0.5, 0.6], np.float32),
                                               np.zeros(0, bool), lu, lv, 10, 10, 0.5)
    assert len(has_point) == 0
    assert all(np.all(winner == -1) and np.all(np.isneginf(strength)) for strength, winner in groups)
