# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

if not __package__:  # run as a plain script by pipeline.py
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
from samcloud.core.storage import unshare
from samcloud.classification.custom import upgrade_classes_config
from samcloud.classification.profiles import NEVER_CLASSIFIED_ID
from samcloud.engine.tiles import whole_image_limit

if __package__:
    from .colmap_model import load_model
    from .fine_terms import build_fine_vocabulary, mask_removed_class_votes, resolve_fine_terms
    from .ply_io import read_fused_points, read_vis_file, write_classified_ply
    from .sam_labeler import HeadFusionLabeler, SemanticLabeler
    from .instances import (
        associate_instances, compact_instance_indices, recorded_prompt_indices, secondary_prompt_indices,
        tag_point_mask, write_instance_product,
    )
    from .screen_masks import FILE_NAME as SCREEN_MASKS_NAME, invalidate_screen_masks, view_record, write_screen_masks
else:
    from colmap_model import load_model
    from fine_terms import build_fine_vocabulary, mask_removed_class_votes, resolve_fine_terms
    from ply_io import read_fused_points, read_vis_file, write_classified_ply
    from sam_labeler import HeadFusionLabeler, SemanticLabeler
    from instances import (
        associate_instances, compact_instance_indices, recorded_prompt_indices, secondary_prompt_indices,
        tag_point_mask, write_instance_product,
    )
    from screen_masks import FILE_NAME as SCREEN_MASKS_NAME, invalidate_screen_masks, view_record, write_screen_masks


def mvs_image_order(sparse_dir, image_ids=None):
    """Image ids in the order COLMAP's MVS model indexes them in fused.ply.vis.

    COLMAP numbers dense views by ``Reconstruction::RegImageIds()``: frame by
    frame, and inside a frame sensor by sensor. For rigs (360 cubemaps: six
    faces per panorama) that is NOT ascending image id; for plain photo and
    drone projects (one image per frame) both orders coincide. Falls back to
    sorted ids when the binary model cannot be read.
    """
    try:
        import pycolmap

        order = [int(image_id) for image_id in pycolmap.Reconstruction(str(sparse_dir)).reg_image_ids()]
        if order:
            return order
    except Exception as error:  # noqa: BLE001 - fall back, but say so
        print(f"WARNING: could not read MVS image order from {sparse_dir}: {error}; using sorted image ids")
    return sorted(int(image_id) for image_id in (image_ids or []))


def build_image_to_points_index(vis_list, image_order=None):
    """Invert the per-point visibility list into image_id -> [point_idx, ...].

    COLMAP's fused.ply.vis stores image *indices* of its MVS model, i.e.
    positions in ``mvs_image_order`` - not image ids. Pass that order to
    translate them; without it the raw indices are returned unchanged.
    """
    lookup = [int(image_id) for image_id in image_order] if image_order is not None else None
    index = defaultdict(list)
    for point_idx, image_indices in enumerate(vis_list):
        for image_index in image_indices:
            image_index = int(image_index)
            if lookup is None:
                index[image_index].append(point_idx)
            elif image_index < len(lookup):
                index[lookup[image_index]].append(point_idx)
    return index


def write_progress(path: Path | None, processed: int, total: int) -> None:
    """Persist per-photo classification progress for the dashboard."""
    if path is None:
        return
    photo_percent = 100.0 if total == 0 else processed / total * 100.0
    payload = {
        "percent": round(87.0 + photo_percent * 0.11, 1),
        "stage": "Classifying point cloud",
        "detail": f"{processed} of {total} photos",
        "photo_processed": processed,
        "photo_total": total,
        "photo_percent": round(photo_percent, 1),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def accumulate_weighted_votes(scores, view_counts, point_indices, point_probs, background_threshold, seen_counts=None):
    """Accumulate one SegEarth-OV3 view using presence-filtered probabilities."""
    if point_probs.ndim != 2 or point_probs.shape[0] != len(point_indices):
        raise ValueError("point_probs must have one row per point index")
    visible = point_probs.max(axis=1) >= background_threshold
    if seen_counts is not None:
        if len(point_indices) < 2 or bool(np.all(point_indices[1:] > point_indices[:-1])):
            seen_counts[point_indices] += 1
        else:
            np.add.at(seen_counts, point_indices, 1)
    rows = point_indices[visible]
    if len(rows) < 2 or bool(np.all(rows[1:] > rows[:-1])):
        # Strictly increasing = unique (the visibility index lists each point once per view):
        # plain fancy-index addition is ~5x faster than np.add.at.
        scores[rows] += point_probs[visible]
        view_counts[rows] += 1
    else:
        np.add.at(scores, rows, point_probs[visible])
        np.add.at(view_counts, rows, 1)


def _saturating_increment(counts, point_indices, columns=None):
    """Add one to ``counts`` at the given rows (and columns), clipped at the dtype maximum.

    ``point_indices`` lists each point once per view in the normal case (strictly increasing, the
    fast path); repeated (row, column) pairs are still counted correctly via ``np.unique``.
    """
    if not len(point_indices):
        return
    limit = int(np.iinfo(counts.dtype).max)
    rows = np.asarray(point_indices, dtype=np.int64)
    if len(rows) < 2 or bool(np.all(rows[1:] > rows[:-1])):
        add = 1
        cols = None if columns is None else np.asarray(columns, dtype=np.int64)
    elif columns is None:
        rows, add = np.unique(rows, return_counts=True)
        cols = None
    else:
        width = counts.shape[1]
        flat, add = np.unique(rows * width + np.asarray(columns, dtype=np.int64), return_counts=True)
        rows, cols = np.divmod(flat, width)
    if cols is None:
        current = counts[rows].astype(np.int64)
        counts[rows] = np.minimum(current + add, limit).astype(counts.dtype)
    else:
        current = counts[rows, cols].astype(np.int64)
        counts[rows, cols] = np.minimum(current + add, limit).astype(counts.dtype)


def accumulate_winner_views(win_counts, point_indices, point_probs, background_threshold, other_views=None):
    """Count, per point and class, the views in which that class won the point.

    A view counts for class ``c`` when ``c`` is the argmax of the point's (final, depth-checked)
    probability vector and that maximum reaches ``background_threshold`` (and is above zero).
    ``win_counts`` (N x K, saturating uint8) holds the K real classes; a winning column ``>= K``
    (internal suppress/mirror/protection queries) is counted in ``other_views`` (1-D) instead.
    """
    if point_probs.ndim != 2 or point_probs.shape[0] != len(point_indices):
        raise ValueError("point_probs must have one row per point index")
    if not len(point_indices) or point_probs.shape[1] == 0:
        return
    best = point_probs.argmax(axis=1)
    top = np.take_along_axis(point_probs, best[:, None], axis=1)[:, 0]
    counted = (top >= background_threshold) & (top > 0)
    real = counted & (best < win_counts.shape[1])
    _saturating_increment(win_counts, point_indices[real], best[real])
    if other_views is not None:
        _saturating_increment(other_views, point_indices[counted & ~real])


def extract_top3_winners(win_counts, chunk_size=1_000_000):
    """Top three classes by winner-view count: (classes N x 3 uint8, 1-based, 0 = none; views N x 3 uint16).

    Ties go to the lower class id (``argmax`` takes the first maximum).
    """
    num_points, num_classes = win_counts.shape
    classes = np.zeros((num_points, 3), dtype=np.uint8)
    views = np.zeros((num_points, 3), dtype=np.uint16)
    ranks = min(3, num_classes)
    for start in range(0, num_points, chunk_size):
        end = min(start + chunk_size, num_points)
        work = win_counts[start:end].astype(np.int16)
        rows = np.arange(end - start)
        for rank in range(ranks):
            best = work.argmax(axis=1)
            value = work[rows, best]
            valid = value > 0
            classes[start:end, rank] = np.where(valid, best + 1, 0)
            views[start:end, rank] = np.where(valid, value, 0)
            work[rows, best] = -1
    return classes, views


def resolve_weighted_votes(scores, view_counts, min_votes, unknown_id, seen_counts=None, never_classified_id=NEVER_CLASSIFIED_ID):
    """Resolve SegEarth-OV3 class-weighted multi-view votes to class IDs."""
    best_class = np.argmax(scores, axis=1)
    has_score = np.any(scores != 0, axis=1)
    resolved = np.where(
        (view_counts >= min_votes) & has_score,
        best_class + 1,
        unknown_id,
    ).astype(np.uint8)
    if seen_counts is None:
        return resolved
    return np.where(seen_counts == 0, never_classified_id, resolved).astype(np.uint8)


def extract_top2_confidences(scores, view_counts, final_class, chunk_size=1_000_000):
    """Extract mean top-one and top-two probabilities without sorting all classes.

    The accumulator can be several gigabytes, so each ``argpartition`` operates
    on a bounded row block. ``final_class`` is deliberately used for top one so
    the exported class remains exactly the label written to the PLY.
    """
    if scores.ndim != 2 or len(view_counts) != len(scores) or len(final_class) != len(scores):
        raise ValueError("scores, view_counts and final_class must have matching point counts")
    num_points, num_classes = scores.shape
    top1_class = final_class.astype(np.uint8, copy=True)
    top1_conf = np.zeros(num_points, dtype=np.float16)
    top2_class = np.zeros(num_points, dtype=np.uint8)
    top2_conf = np.zeros(num_points, dtype=np.float16)
    if num_classes == 0:
        return top1_class, top1_conf, top2_class, top2_conf

    for start in range(0, num_points, chunk_size):
        end = min(start + chunk_size, num_points)
        block = scores[start:end]
        counts = view_counts[start:end]
        if num_classes == 1:
            first = np.zeros(len(block), dtype=np.intp)
            second = None
        else:
            candidates = np.argpartition(block, num_classes - 2, axis=1)[:, -2:]
            candidate_scores = np.take_along_axis(block, candidates, axis=1)
            best_position = np.argmax(candidate_scores, axis=1)
            first = candidates[np.arange(len(block)), best_position]
            second = candidates[np.arange(len(block)), 1 - best_position]
        denominator = counts.astype(np.float32, copy=False)
        valid = counts > 0
        first_conf = np.zeros(len(block), dtype=np.float32)
        first_conf[valid] = block[np.arange(len(block))[valid], first[valid]] / denominator[valid]
        written = top1_class[start:end] > 0
        top1_conf[start:end] = np.where(written, first_conf, 0.0).astype(np.float16)
        if second is not None:
            second_conf = np.zeros(len(block), dtype=np.float32)
            second_conf[valid] = block[np.arange(len(block))[valid], second[valid]] / denominator[valid]
            has_second = valid & (second_conf > 0.0)
            top2_class[start:end] = np.where(has_second, second + 1, 0).astype(np.uint8)
            top2_conf[start:end] = second_conf.astype(np.float16)
    return top1_class, top1_conf, top2_class, top2_conf


def save_score_summary(path, scores, view_counts, final_class, suppressed=None, protected_clutter=None,
                       fine_term=None, fine_conf=None, fine_labels=None, seen_count=None, seen_valid=None,
                       win_counts=None, other_views=None, bleed_views=None):
    """Write compact SAM confidence arrays for the main threshold accumulator.

    ``fine_term`` / ``fine_conf`` / ``fine_labels`` (optional) carry the winning fine SAM term per point
    (0 = none, 1..F = index into ``fine_labels`` + 1) and the canonical label vocabulary.

    Multi-view evidence (optional, every array 1-D with one value per point so the step-6 stages can
    pad and filter it): ``seen_count`` (views that saw the point), ``seen_valid`` (of those, views the
    depth check did not mark as hidden), ``win1..3_class`` / ``win1..3_views`` (top three classes by
    the number of views each one won, from the N x K ``win_counts``), ``suppressed_views`` (views won
    by an internal suppress/mirror/protection query, ``other_views``) and ``bleed_views`` (views in
    which the normal-aware label refinement moved the point's label).
    """
    top1_class, top1_conf, top2_class, top2_conf = extract_top2_confidences(
        scores, view_counts, final_class
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "top1_class": top1_class,
        "top1_conf": top1_conf,
        "top2_class": top2_class,
        "top2_conf": top2_conf,
        "view_count": view_counts.astype(np.uint16, copy=False),
    }
    if suppressed is not None:
        suppressed = np.asarray(suppressed, dtype=bool)
        if len(suppressed) != len(final_class):
            raise ValueError("suppressed must have one value per final class")
        arrays["suppressed"] = suppressed
    if protected_clutter is not None:
        protected_clutter = np.asarray(protected_clutter, dtype=bool)
        if len(protected_clutter) != len(final_class):
            raise ValueError("protected_clutter must have one value per final class")
        arrays["protected_clutter"] = protected_clutter
    if fine_term is not None:
        fine_term = np.asarray(fine_term, dtype=np.uint8)
        if len(fine_term) != len(final_class) or fine_labels is None:
            raise ValueError("fine_term needs one value per final class and a fine_labels vocabulary")
        arrays["fine_term"] = fine_term
        arrays["fine_conf"] = (np.zeros(len(fine_term), dtype=np.float16) if fine_conf is None
                               else np.asarray(fine_conf, dtype=np.float16))
        arrays["fine_labels"] = np.asarray([str(label) for label in fine_labels])
    for name, values in (("seen_count", seen_count), ("seen_valid", seen_valid),
                         ("suppressed_views", other_views), ("bleed_views", bleed_views)):
        if values is None:
            continue
        values = np.asarray(values)
        if values.ndim != 1 or len(values) != len(final_class):
            raise ValueError(f"{name} must have one value per final class")
        arrays[name] = np.minimum(values, np.iinfo(np.uint16).max).astype(np.uint16)
    if win_counts is not None:
        win_counts = np.asarray(win_counts)
        if win_counts.ndim != 2 or len(win_counts) != len(final_class):
            raise ValueError("win_counts must have one row per final class")
        win_classes, win_views = extract_top3_winners(win_counts)
        for rank in range(3):
            arrays[f"win{rank + 1}_class"] = np.ascontiguousarray(win_classes[:, rank])
            arrays[f"win{rank + 1}_views"] = np.ascontiguousarray(win_views[:, rank])
    np.savez(path, **arrays)


def suppression_queries(config, class_set):
    """Return internal SAM3 query names and prompts for classes suppressed to Unknown."""
    names, prompts = [], []
    suppress = config.get("suppress")
    if suppress is None:
        fallback = Path(__file__).resolve().parents[2] / "config" / "classes.json"
        try:
            suppress = json.loads(fallback.read_text(encoding="utf-8")).get("suppress", {})
        except (OSError, json.JSONDecodeError):
            suppress = {}
    for entry in suppress.get(class_set, []) or []:
        values = [value.strip() for value in str(entry).split(",") if value.strip()]
        if values:
            names.append(values[0])
            prompts.append(values)
    return names, prompts


def internal_queries(config, key, class_set):
    """Return internal SAM query names and prompt groups from a classes.json section."""
    names, prompts = [], []
    entries = config.get(key)
    if entries is None:
        fallback = Path(__file__).resolve().parents[2] / "config" / "classes.json"
        try:
            entries = json.loads(fallback.read_text(encoding="utf-8")).get(key, {})
        except (OSError, json.JSONDecodeError):
            entries = {}
    values = entries.get(class_set, []) if isinstance(entries, dict) else []
    for entry in values or []:
        group = [value.strip() for value in str(entry).split(",") if value.strip()]
        if group:
            names.append(group[0])
            prompts.append(group)
    return names, prompts


def mirror_queries(config, class_set):
    """Return mirror-only SAM queries; their winners retain a non-mirror class."""
    return internal_queries(config, "mirror", class_set)


def clothing_protection_queries(class_set):
    """Return indoor clothing queries whose winning points must remain loose clutter."""
    if class_set != "indoor":
        return [], []
    prompts = ["pile of clothes", "laundry", "folded clothes", "garment", "t-shirt", "towel"]
    return ["protected clothing"], [prompts]


def map_suppressed_winners(class_ids, suppress_ids, unknown_id=0):
    """Map internal suppress-query winners to Unknown and return their marker."""
    class_ids = np.asarray(class_ids, dtype=np.uint8)
    suppressed = np.isin(class_ids, np.asarray(sorted(suppress_ids), dtype=np.uint8))
    mapped = class_ids.copy()
    mapped[suppressed] = np.uint8(unknown_id)
    return mapped, suppressed


def map_internal_winners(class_ids, mirror_ids, suppress_ids, protected_ids, unknown_id=0):
    """Map internal query winners while retaining markers used by later pipeline stages."""
    mapped, suppressed = map_suppressed_winners(class_ids, suppress_ids, unknown_id)
    class_ids = np.asarray(class_ids, dtype=np.uint8)
    mirror = np.isin(class_ids, np.asarray(sorted(mirror_ids), dtype=np.uint8)) if mirror_ids else np.zeros(len(class_ids), bool)
    protected = np.isin(class_ids, np.asarray(sorted(protected_ids), dtype=np.uint8)) if protected_ids else np.zeros(len(class_ids), bool)
    mapped[mirror] = np.uint8(unknown_id)
    mapped[protected] = np.uint8(1)  # indoor loose clutter is the first stable class
    return mapped, suppressed, mirror, protected


def replace_mirror_point_winners(point_probs, mirror_ids, protected_ids):
    """Remove mirror-only queries and map clothing-only queries to loose clutter votes in-place."""
    if point_probs.size == 0:
        return np.zeros(0, dtype=bool)
    winners = point_probs.argmax(axis=1) + 1
    mirror = np.isin(winners, np.asarray(sorted(mirror_ids), dtype=np.intp)) if mirror_ids else np.zeros(len(winners), bool)
    protected = np.isin(winners, np.asarray(sorted(protected_ids), dtype=np.intp)) if protected_ids else np.zeros(len(winners), bool)
    if protected_ids:
        columns = np.asarray(sorted(protected_ids), dtype=np.intp) - 1
        point_probs[:, 0] = np.maximum(point_probs[:, 0], point_probs[:, columns].max(axis=1))
        point_probs[:, columns] = 0.0
    if mirror_ids:
        point_probs[:, np.asarray(sorted(mirror_ids), dtype=np.intp) - 1] = 0.0
    return protected


DEPTH_CHECK_DEFAULTS = {"radius": 16, "step": 4, "abs_tol": 0.05, "rel_tol": 0.03, "min_neighbors": 3,
                        "normals": False, "normal_tol_deg": 25.0, "normal_step": 2}


def row_nanmedian(values):
    """Median of every row ignoring NaN; equals ``np.nanmedian(values, axis=1)`` (all-NaN row: NaN).

    Sorting puts the NaNs at the row end, so the median is read at the middle of the valid values
    (mean of the two middle ones for an even count, computed in the array dtype like numpy).
    ``np.nanmedian`` takes a masked-array path for short rows that is about ten times slower.
    """
    values = np.asarray(values)
    if values.ndim != 2 or not np.issubdtype(values.dtype, np.floating):
        return np.nanmedian(values, axis=1)
    if not values.shape[1]:
        return np.full(len(values), np.nan, dtype=values.dtype)
    ordered = np.sort(values, axis=1)
    count = np.count_nonzero(~np.isnan(values), axis=1)
    rows = np.arange(len(values))
    low = ordered[rows, np.maximum(count - 1, 0) // 2]
    high = ordered[rows, np.minimum(count // 2, values.shape[1] - 1)]
    median = (low + high) / 2
    median[count == 0] = np.nan
    return median


def depth_consistent_probs(point_probs, ui, vi, z, labels, depth, background_threshold, settings=None,
                           occluded_out=None):
    """Remove class votes that the view's depth map contradicts (in place); returns stats.

    For every point the winning class ``c`` of this view is checked against the
    depth of the surrounding pixels that SAM labels ``c`` (a (2r+1)^2 window,
    every ``step`` pixels). When the point lies clearly in front of or behind
    that region (``abs_tol`` + ``rel_tol`` x depth), the mask belongs to another
    surface - e.g. a sofa mask that spills over the wall behind it - and ``c`` is
    removed from this view's vote, so the next class can win. A point the depth
    map shows hidden behind a nearer surface in this view gets no vote at all.
    Pixels without measured depth (textureless walls) are not judged.
    ``occluded_out`` (optional bool array, one per point) receives the hidden-point mask.
    """
    settings = {**DEPTH_CHECK_DEFAULTS, **(settings or {})}
    stats = {"checked": 0, "class_removed": 0, "occluded": 0}
    if depth is None or labels is None or not len(ui):
        return stats
    height, width = labels.shape[:2]
    dh, dw = depth.shape[:2]
    sx, sy = dw / width, dh / height
    tol = float(settings["abs_tol"]) + float(settings["rel_tol"]) * z
    own = depth[np.clip((vi * sy).astype(np.int64), 0, dh - 1), np.clip((ui * sx).astype(np.int64), 0, dw - 1)]
    occluded = (own > 0) & (own < z - tol)
    if occluded_out is not None:
        occluded_out[:] = occluded
    point_probs[occluded] = 0.0
    stats["occluded"] = int(occluded.sum())
    best = point_probs.argmax(axis=1)
    active = np.flatnonzero(~occluded & (point_probs.max(axis=1) >= background_threshold))
    if not len(active):
        return stats
    r, step = int(settings["radius"]), max(1, int(settings["step"]))
    offsets = np.arange(-r, r + 1, step)
    dx, dy = np.meshgrid(offsets, offsets)
    dx, dy = dx.ravel(), dy.ravel()
    for start in range(0, len(active), 200_000):
        idx = active[start:start + 200_000]
        nu = np.clip(ui[idx, None] + dx[None, :], 0, width - 1)
        nv = np.clip(vi[idx, None] + dy[None, :], 0, height - 1)
        same = labels[nv, nu] == (best[idx, None] + 1)
        nd = depth[np.clip((nv * sy).astype(np.int64), 0, dh - 1), np.clip((nu * sx).astype(np.int64), 0, dw - 1)]
        same &= nd > 0
        count = same.sum(axis=1)
        judged = count >= int(settings["min_neighbors"])
        if not judged.any():
            continue
        values = np.where(same[judged], nd[judged], np.nan)
        reference = row_nanmedian(values)
        wrong = np.abs(z[idx[judged]] - reference) > tol[idx[judged]]
        rows = idx[judged][wrong]
        point_probs[rows, best[rows]] = 0.0
        stats["checked"] += int(judged.sum())
        stats["class_removed"] += int(wrong.sum())
    return stats


def depth_normals(depth, intrinsics, settings=None):
    """Unit surface normals (3, H, W) and a validity mask (H, W) of a depth map (torch tensors).

    Every pixel is back-projected with the pinhole ``intrinsics`` (fx, fy, cx, cy, in pixels of
    ``depth``); the normal is the cross product of the central differences ``normal_step`` pixels
    to either side. A normal is invalid without depth at the pixel or at one of its four
    difference pixels, when one of them lies off the pixel's surface (depth tolerance), or at the
    image border.
    """
    import torch

    settings = {**DEPTH_CHECK_DEFAULTS, **(settings or {})}
    d = depth
    height, width = d.shape
    fx, fy, cx, cy = (float(value) for value in intrinsics)
    s = max(1, int(settings["normal_step"]))
    v = torch.arange(height, device=d.device, dtype=d.dtype)[:, None]
    u = torch.arange(width, device=d.device, dtype=d.dtype)[None, :]
    points = torch.stack(((u - cx) / fx * d, (v - cy) / fy * d, d))
    valid = d > 0
    tol = float(settings["abs_tol"]) + float(settings["rel_tol"]) * d
    du = torch.zeros_like(points)
    dv = torch.zeros_like(points)
    du[:, :, s:-s] = points[:, :, 2 * s:] - points[:, :, :-2 * s]
    dv[:, s:-s, :] = points[:, 2 * s:, :] - points[:, :-2 * s, :]
    border = torch.zeros_like(valid)
    border[s:-s, s:-s] = True
    valid &= border
    for shifted in (d[:, 2 * s:], d[:, :-2 * s]):
        ok = torch.zeros_like(valid)
        ok[:, s:-s] = (shifted > 0) & ((shifted - d[:, s:-s]).abs() <= tol[:, s:-s])
        valid &= ok
    for shifted in (d[2 * s:, :], d[:-2 * s, :]):
        ok = torch.zeros_like(valid)
        ok[s:-s, :] = (shifted > 0) & ((shifted - d[s:-s, :]).abs() <= tol[s:-s, :])
        valid &= ok
    normals = torch.cross(du, dv, dim=0)
    length = normals.norm(dim=0)
    valid &= length > 1e-12
    normals = normals / length.clamp_min(1e-12)[None]
    normals[:, ~valid] = 0.0
    return normals, valid


def refine_labels_with_depth(labels, depth, settings=None, num_classes=None, device=None, intrinsics=None):
    """Move SAM class edges onto the depth edges of the view's depth map; returns (labels, changed pixels).

    A labelled pixel whose depth does not match the depth of the surrounding
    pixels of its own class (window and tolerances as in
    :func:`depth_consistent_probs`) belongs to another surface: it takes the
    majority class of the neighbours at its own depth (at least
    ``min_neighbors`` of them), otherwise it keeps its label. Pixels without
    depth are left as SAM labelled them.

    With ``settings["normals"]`` and camera ``intrinsics`` (fx, fy, cx, cy in label pixels) a
    neighbour is on the pixel's surface only when its depth is within the tolerance AND its depth
    normal (:func:`depth_normals`) is within ``normal_tol_deg`` degrees of the pixel's. A pixel
    whose own-class neighbours mostly lie on another surface by normal (a box mask spilling onto
    the floor at the contact edge, where the depths agree) is then judged too, and only the
    neighbours on its own surface vote for its new class. Pixels without a valid normal keep the
    depth-only rule. Without the setting the result is exactly the depth-only one.
    """
    import torch

    settings = {**DEPTH_CHECK_DEFAULTS, **(settings or {})}
    if depth is None or labels is None:
        return labels, 0
    use_normals = bool(settings["normals"]) and intrinsics is not None
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    lab = torch.as_tensor(np.asarray(labels).astype(np.int64), device=device)
    height, width = lab.shape
    d = torch.as_tensor(np.asarray(depth, dtype=np.float32), device=device)
    if d.shape != lab.shape:
        d = torch.nn.functional.interpolate(d[None, None], size=(height, width), mode="nearest")[0, 0]
    classes = int(num_classes or int(lab.max()) + 1)
    r, step = int(settings["radius"]), max(1, int(settings["step"]))
    offsets = [(dy, dx) for dy in range(-r, r + 1, step) for dx in range(-r, r + 1, step)]
    lab_p = torch.nn.functional.pad(lab[None, None].float(), (r, r, r, r), mode="replicate")[0, 0].long()
    d_p = torch.nn.functional.pad(d[None, None], (r, r, r, r), mode="replicate")[0, 0]
    out = lab.clone()
    changed = 0
    minimum = int(settings["min_neighbors"])
    band = max(16, int(2_000_000 // max(width * len(offsets) // 64, 1)))
    if use_normals:
        normals, normal_valid = depth_normals(d, intrinsics, settings)
        n_p = torch.nn.functional.pad(normals[None], (r, r, r, r), mode="replicate")[0]
        v_p = torch.nn.functional.pad(normal_valid[None, None].float(), (r, r, r, r), mode="replicate")[0, 0] > 0.5
        cos_tol = float(np.cos(np.radians(float(settings["normal_tol_deg"]))))
    for y0 in range(0, height, band):
        y1 = min(height, y0 + band)
        own_l, own_d = lab[y0:y1], d[y0:y1]
        tol = float(settings["abs_tol"]) + float(settings["rel_tol"]) * own_d
        nl = torch.stack([lab_p[y0 + r + dy:y1 + r + dy, r + dx:r + dx + width] for dy, dx in offsets])
        nd = torch.stack([d_p[y0 + r + dy:y1 + r + dy, r + dx:r + dx + width] for dy, dx in offsets])
        same = (nl == own_l[None]) & (nd > 0)
        count = same.sum(dim=0)
        reference = torch.nanmedian(torch.where(same, nd, torch.full_like(nd, float("nan"))), dim=0).values
        wrong = (own_l > 0) & (own_d > 0) & (count >= minimum) & ((own_d - reference).abs() > tol)
        if use_normals:
            own_n, own_v = normals[:, y0:y1], normal_valid[y0:y1]
            # neighbour normal valid and within the angle tolerance of the (valid) own normal
            n_ok = torch.stack([
                ((n_p[:, y0 + r + dy:y1 + r + dy, r + dx:r + dx + width] * own_n).sum(dim=0).abs() >= cos_tol)
                & v_p[y0 + r + dy:y1 + r + dy, r + dx:r + dx + width]
                for dy, dx in offsets
            ]) & own_v[None]
            n_valid = torch.stack([v_p[y0 + r + dy:y1 + r + dy, r + dx:r + dx + width] for dy, dx in offsets])
            normal_count = (same & n_valid).sum(dim=0)
            normal_agree = (same & n_ok).sum(dim=0)
            wrong |= ((own_l > 0) & (own_d > 0) & own_v & (normal_count >= minimum)
                      & (normal_agree * 2 < normal_count))
        if not bool(wrong.any()):
            continue
        at_depth = (nd - own_d[None]).abs() <= tol[None]
        at_depth &= (nd > 0) & (nl > 0)
        if use_normals:  # only neighbours on the own surface vote (own normal invalid: depth only)
            at_depth &= n_ok | ~own_v[None]
        votes = torch.zeros((classes, y1 - y0, width), dtype=torch.int16, device=device)
        votes.scatter_add_(0, nl.clamp(0, classes - 1), at_depth.to(torch.int16))
        best_count, best_class = votes.max(dim=0)
        take = wrong & (best_count >= minimum) & (best_class != own_l)
        out[y0:y1][take] = best_class[take]
        changed += int(take.sum())
    return out.cpu().numpy().astype(np.uint8), changed


def project_points(xyz, point_indices, image, camera, image_size, return_depth=False):
    """Project COLMAP-visible points and retain those in front of the camera and image bounds."""
    fx, fy, cx, cy = camera.intrinsics()
    pts_world = xyz[point_indices]
    pts_cam = image.world_to_cam(pts_world)
    z = pts_cam[:, 2]
    valid = z > 1e-6
    u = np.zeros_like(z)
    v = np.zeros_like(z)
    u[valid] = fx * pts_cam[valid, 0] / z[valid] + cx
    v[valid] = fy * pts_cam[valid, 1] / z[valid] + cy
    width, height = image_size
    ui = np.round(u).astype(np.int64)
    vi = np.round(v).astype(np.int64)
    in_bounds = valid & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    if return_depth:
        return point_indices[in_bounds], ui[in_bounds], vi[in_bounds], z[in_bounds]
    return point_indices[in_bounds], ui[in_bounds], vi[in_bounds]


def read_depth_map(dense_dir, image_name):
    """COLMAP geometric depth map of one dense view (0 = no depth) or None."""
    if not dense_dir:
        return None
    path = Path(dense_dir) / "stereo" / "depth_maps" / f"{image_name}.geometric.bin"
    if not path.is_file():
        return None
    try:
        from samcloud.colmap.plane_fill import read_colmap_array
    except ImportError:  # run as a plain script
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from samcloud.colmap.plane_fill import read_colmap_array
    return read_colmap_array(path)


def label_raster_path(labels_dir, image_name):
    """Path of the stored SAM label raster for one dense view (PNG, 0 = no class)."""
    return Path(labels_dir) / f"{image_name}.png"


def save_label_raster(labels_dir, image_name, labels):
    """Store one view's per-pixel SAM class ids for the class-confirmed plane fill."""
    import cv2

    path = label_raster_path(labels_dir, image_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    unshare(path)
    if not cv2.imwrite(str(path), np.asarray(labels, dtype=np.uint8)):
        raise RuntimeError(f"Could not write label raster {path}")


def save_mirror_raster(labels_dir, image_name, mirror_mask):
    """Store one view's binary SAM mirror raster next to the class label rasters."""
    import cv2

    path = Path(labels_dir).parent / "sam_mirror" / f"{image_name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    unshare(path)
    if not cv2.imwrite(str(path), np.where(mirror_mask, 255, 0).astype(np.uint8)):
        raise RuntimeError(f"Could not write mirror raster {path}")


def blank_old_rasters(labels_dir, image_names):
    """Empty the rasters an interrupted run left: a view without points gets no new ones, its old classes must not count."""
    import cv2

    for name in image_names:
        for path in (label_raster_path(labels_dir, name), Path(labels_dir).parent / "sam_mirror" / f"{name}.png"):
            old = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
            if old is None or not old.any():
                continue
            unshare(path)
            if not cv2.imwrite(str(path), np.zeros_like(old)):
                raise RuntimeError(f"Could not empty the old raster {path}")


def parse_threshold_sweep(value):
    """Parse a comma-separated background-threshold list."""
    if not value:
        return []
    try:
        thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError("threshold sweep must be comma-separated floats") from error
    if any(not 0.0 <= threshold <= 1.0 for threshold in thresholds):
        raise ValueError("threshold sweep values must be between 0 and 1")
    return thresholds


def _class_counts(final_class, class_names):
    return {
        name.split(",", 1)[0].strip(): int((final_class == index).sum())
        for index, name in enumerate(class_names, start=1)
    }


def make_point_labeler(args, class_names, unknown_id, prompts=None, fine_vocabulary=None,
                       instance_classes=None, instance_params=None):
    """Point scorer of the selected engine: SAM3 head fusion or the FlurSeg model (outdoor only)."""
    if getattr(args, "engine", "sam3") == "flurseg":
        if __package__:
            from .flurseg_labeler import FlurSegLabeler
        else:
            from flurseg_labeler import FlurSegLabeler
        print("      Engine: FlurSeg (own EoMT-DINOv3 model, config/flurseg.yml)")
        return FlurSegLabeler(class_names, unknown_id=unknown_id)
    labeler = HeadFusionLabeler(
        class_names,
        unknown_id=unknown_id,
        tile_size=args.tile_size,
        min_overlap_frac=args.tile_min_overlap,
        query_threshold=args.query_threshold,
        prompts=prompts,
        fine_queries=fine_vocabulary.queries if fine_vocabulary is not None else None,
        instance_classes=instance_classes,
        instance_params=instance_params,
    )
    labeler.whole_image = whole_image_limit(getattr(args, "capture_type", None), getattr(args, "class_set", None))
    return labeler


def save_screen_masks(path: Path, views: list[dict], xyz, error: Exception | None) -> None:
    """Optional product: a failure is one warning line, the classification continues and no older product is used."""
    if error is None and views:
        try:
            write_screen_masks(path, views, xyz)
            count = sum(len(view["masks"]) for view in views)
            print(f"      Screen masks: {count:,} outlines of {len(views):,} views ({path.stat().st_size / 1024:.0f} KiB)")
            return
        except Exception as failure:  # noqa: BLE001 - scores and summary still have to be written
            error = failure
    note = ""
    try:
        invalidate_screen_masks(path)
    except Exception as failure:  # noqa: BLE001
        error = error or failure
        note = f"; {path.name} of an earlier run could not be invalidated"
    if error is not None:
        reason = " ".join(f"{type(error).__name__}: {error}".split())
        print(f"WARNING: Screen masks were not saved, continuing without them ({reason}){note}")


VIEW_TIMING_SLOW_SECONDS = 120.0
VIEW_TIMING_EVERY = 25


def log_view_timing(processed, total, image_name, point_count, view_times, seconds, score_stats=None):
    """Print where a view's time went: views slower than 120 s and every 25th view (diagnostics only)."""
    if seconds <= VIEW_TIMING_SLOW_SECONDS and processed % VIEW_TIMING_EVERY:
        return False
    stats = score_stats if isinstance(score_stats, dict) else {}
    masks = ""
    if stats.get("masks"):
        masks = f", {int(stats['masks']):,} instance masks"
        if int(stats.get("masks_used", stats["masks"])) != int(stats["masks"]):
            masks += f" ({int(stats['masks_used']):,} used, {int(stats.get('capped_tiles', 0))} tile(s) capped)"
    instances = f" (instances {float(stats['instance_seconds']):.1f} s)" if stats.get("instance_seconds") else ""
    tiles = f", {int(stats['tiles'])} tiles" if "tiles" in stats else ""
    print(f"      View {processed}/{total} {image_name}: {int(point_count):,} points{tiles}{masks}; "
          f"score {view_times.get('score', 0.0):.1f} s{instances}, depth refine {view_times.get('refine', 0.0):.1f} s, "
          f"depth check {view_times.get('check', 0.0):.1f} s, total {seconds:.1f} s", flush=True)
    return True


def run_segearth_ov3(args, xyz, rgb, cameras, images, image_items, class_names, unknown_id, progress_path,
                     prompts=None, suppress_names=None, suppress_prompts=None,
                     mirror_names=None, mirror_prompts=None, protected_names=None, protected_prompts=None,
                     fine_config=None, fine_vocabulary=None, instance_config=None):
    """Classify with SegEarth-OV3 fusion and class-weighted 3D voting.

    ``fine_config`` (the classes.json mapping) or a ready ``fine_vocabulary`` switches on the per-point fine
    term vote: the scores of the fine SAM queries are voted like the class scores and the winner is stored
    in the scores file (``fine_term`` / ``fine_conf`` / ``fine_labels``). Class results are unaffected.
    """
    thresholds = [args.background_threshold]
    for threshold in parse_threshold_sweep(args.threshold_sweep):
        if threshold not in thresholds:
            thresholds.append(threshold)
    suppress_names = list(suppress_names or [])
    mirror_names = list(mirror_names or [])
    protected_names = list(protected_names or [])
    query_class_names = [*class_names, *suppress_names, *mirror_names, *protected_names]
    suppress_ids = set(range(len(class_names) + 1, len(class_names) + len(suppress_names) + 1))
    mirror_start = len(class_names) + len(suppress_names) + 1
    mirror_ids = set(range(mirror_start, mirror_start + len(mirror_names)))
    protected_start = mirror_start + len(mirror_names)
    protected_ids = set(range(protected_start, protected_start + len(protected_names)))
    query_prompts = prompts
    if suppress_names or mirror_names or protected_names:
        query_prompts = [*(list(prompts) if prompts is not None else class_names),
                         *(suppress_prompts or suppress_names), *(mirror_prompts or mirror_names),
                         *(protected_prompts or protected_names)]
    if (fine_vocabulary is None and fine_config is not None and query_prompts is not None
            and getattr(args, "engine", "sam3") == "sam3"):
        fine_vocabulary = build_fine_vocabulary(fine_config, getattr(args, "class_set", None), query_prompts)
    fine_size = fine_vocabulary.size if fine_vocabulary is not None else 0
    instance_params = dict(instance_config or {})
    instances_enabled = bool(instance_params.get("enabled", False)) and not bool(
        getattr(args, "no_instances", False)
    ) and getattr(args, "engine", "sam3") == "sam3"
    instance_classes = []
    if instances_enabled:
        instance_names = set((fine_config or {}).get("instance_classes", {}).get(getattr(args, "class_set", None), []) or [])
        instance_classes = [index + 1 for index, name in enumerate(class_names)
                            if name.split(",", 1)[0].strip() in instance_names]
        if not instance_classes:
            instances_enabled = False
    prompt_entries = list(query_prompts) if query_prompts is not None else list(query_class_names)
    flat_prompts = []
    generic_prompt_ids = set()
    for class_index, entry in enumerate(prompt_entries):
        values = [entry] if isinstance(entry, str) else list(entry)
        for value_index, value in enumerate(values):
            if value_index == 0:
                generic_prompt_ids.add(len(flat_prompts))
            flat_prompts.append(str(value))
    if instances_enabled:
        instance_params["secondary_prompt_ids"] = sorted(secondary_prompt_indices(
            fine_config, getattr(args, "class_set", None), class_names, prompt_entries,
        ))
        instance_params["record_prompt_ids"] = sorted(recorded_prompt_indices(
            getattr(args, "class_set", None), flat_prompts, instance_params["secondary_prompt_ids"],
        ))
    mask_views: list[dict] = []
    mask_error: Exception | None = None
    instance_point_rows, instance_vinst_rows = [], []
    instance_classes_meta, instance_conf_meta, instance_prompt_meta, instance_view_meta = [], [], [], []
    fine_scores = fine_counts = None
    if fine_size:
        fine_scores = np.zeros((xyz.shape[0], fine_size), dtype=np.float32)
        fine_counts = np.zeros(xyz.shape[0], dtype=np.uint16)
        print(f"      Fine terms: {fine_size} labels, {fine_scores.nbytes / 1024 ** 2:.1f} MiB accumulator")
    num_classes = len(query_class_names)
    bytes_per_threshold = xyz.shape[0] * (num_classes * np.dtype(np.float32).itemsize + np.dtype(np.uint16).itemsize)
    print(
        "      SegEarth-OV3 accumulator memory: "
        f"{bytes_per_threshold * len(thresholds) / 1024 ** 2:.1f} MiB "
        f"for {len(thresholds)} threshold(s)"
    )
    vote_states = {
        threshold: (
            np.zeros((xyz.shape[0], num_classes), dtype=np.float32),
            np.zeros(xyz.shape[0], dtype=np.uint16),
            np.zeros(xyz.shape[0], dtype=np.uint16),
        )
        for threshold in thresholds
    }
    labeler = make_point_labeler(args, query_class_names, unknown_id, query_prompts,
                                 **({"fine_vocabulary": fine_vocabulary} if fine_size else {}),
                                 instance_classes=instance_classes if instances_enabled else None,
                                 instance_params=instance_params if instances_enabled else None)

    depth_check = bool(getattr(args, "depth_check", 1))
    depth_stats = {"checked": 0, "class_removed": 0, "occluded": 0, "raster_pixels_moved": 0}
    depth_settings = {"abs_tol": getattr(args, "depth_check_abs", 0.05), "rel_tol": getattr(args, "depth_check_rel", 0.03)}
    normal_check = depth_check and bool(getattr(args, "depth_check_normals", 0))
    if normal_check:
        depth_settings = {**depth_settings, "normals": True,
                          "normal_tol_deg": float(getattr(args, "depth_check_normal_tol", 25.0))}
        depth_stats["bleed_point_views"] = 0
    protected_clutter = np.zeros(len(xyz), dtype=bool)
    # Multi-view evidence for the scores file (main threshold): per real class the number of views it
    # won the point, views won by an internal query, views not hidden by the depth check, and views in
    # which the normal-aware label refinement moved the point's label.
    evidence = bool(getattr(args, "scores_out", None))
    win_counts = other_views = seen_valid = bleed_views = None
    if evidence:
        win_counts = np.zeros((xyz.shape[0], len(class_names)), dtype=np.uint8)
        other_views = np.zeros(xyz.shape[0], dtype=np.uint16)
        seen_valid = np.zeros(xyz.shape[0], dtype=np.uint16)
        bleed_views = np.zeros(xyz.shape[0], dtype=np.uint16)
        evidence_bytes = win_counts.nbytes + other_views.nbytes + seen_valid.nbytes + bleed_views.nbytes
        print(f"      Vote evidence memory: {evidence_bytes / 1024 ** 2:.1f} MiB "
              f"({len(class_names)} classes, saturating uint8 view counts)")
    write_progress(progress_path, 0, len(image_items))
    for processed, (img_id, listed_points) in enumerate(tqdm(image_items, desc="images"), start=1):
        image = images[img_id]
        image_path = Path(args.images_dir) / image.name
        view_start = time.perf_counter()
        view_times = {"score": 0.0, "refine": 0.0, "check": 0.0}
        image_pixels, width, height = labeler.load_image(image_path)
        point_indices = np.array(listed_points, dtype=np.int64)
        sel_points, ui, vi, z = project_points(
            xyz, point_indices, image, cameras[image.camera_id], (width, height), return_depth=True
        )
        if len(sel_points):
            occluded = np.zeros(len(sel_points), dtype=bool)
            depth = read_depth_map(args.dense_dir, image.name) if depth_check else None
            term_probs = np.zeros((len(sel_points), fine_size), dtype=np.float32) if fine_size else None
            fine_kwargs = {"fine_scores_out": term_probs} if fine_size else {}
            instance_out = {} if instances_enabled else None
            instance_kwargs = {"instances_out": instance_out} if instance_out is not None else {}
            if args.labels_dir or depth is not None:
                step_start = time.perf_counter()
                result = labeler.score_points(
                    image_path, ui, vi, image=image_pixels, label_threshold=args.background_threshold,
                    label_exclude_ids=mirror_ids, return_raw_labels=True, **fine_kwargs, **instance_kwargs,
                )
                view_times["score"] += time.perf_counter() - step_start
                if len(result) == 3:
                    point_probs, labels, raw_labels = result
                else:  # Compatibility with focused test doubles and older labelers.
                    point_probs, raw_labels = result
                    labels, _suppressed, _mirror, _protected = map_internal_winners(
                        raw_labels, mirror_ids, suppress_ids, protected_ids, unknown_id
                    )
                if depth is not None and normal_check and labels is not None:
                    # normal-aware refinement: intrinsics in label pixels; points whose label it moves = bleed
                    fx, fy, cx, cy = cameras[image.camera_id].intrinsics()
                    lh, lw = np.asarray(labels).shape[:2]
                    sx, sy = lw / float(width), lh / float(height)
                    before = np.asarray(labels)
                    step_start = time.perf_counter()
                    labels, changed = refine_labels_with_depth(
                        labels, depth, depth_settings, len(query_class_names) + 1,
                        intrinsics=(fx * sx, fy * sy, cx * sx, cy * sy),
                    )
                    view_times["refine"] += time.perf_counter() - step_start
                    depth_stats["raster_pixels_moved"] += changed
                    if changed:
                        pv = np.clip(vi, 0, lh - 1)
                        pu = np.clip(ui, 0, lw - 1)
                        moved = np.asarray(labels)[pv, pu] != before[pv, pu]
                        depth_stats["bleed_point_views"] += int(moved.sum())
                        if bleed_views is not None:
                            _saturating_increment(bleed_views, sel_points[moved])
                elif depth is not None:  # class edges onto the depth edges (raster, then the points)
                    step_start = time.perf_counter()
                    labels, changed = refine_labels_with_depth(labels, depth, depth_settings, len(query_class_names) + 1)
                    view_times["refine"] += time.perf_counter() - step_start
                    depth_stats["raster_pixels_moved"] += changed
                if args.labels_dir:
                    mirror_mask = np.isin(raw_labels, np.asarray(sorted(mirror_ids), dtype=np.uint8)) if mirror_ids else np.zeros(labels.shape, bool)
                    saved_labels, _saved_suppressed, _saved_mirror, _saved_protected = map_internal_winners(
                        labels, mirror_ids, suppress_ids, protected_ids, unknown_id
                    )
                    save_label_raster(args.labels_dir, image.name, saved_labels)
                    save_mirror_raster(args.labels_dir, image.name, mirror_mask)
                protected_clutter[sel_points] |= replace_mirror_point_winners(point_probs, mirror_ids, protected_ids)
                if depth is not None:
                    step_start = time.perf_counter()
                    view_stats = depth_consistent_probs(point_probs, ui, vi, z, labels, depth,
                                                        args.background_threshold, depth_settings,
                                                        occluded_out=occluded)
                    view_times["check"] += time.perf_counter() - step_start
                    for key, value in view_stats.items():
                        depth_stats[key] += value
            else:
                step_start = time.perf_counter()
                point_probs = labeler.score_points(image_path, ui, vi, image=image_pixels, **fine_kwargs, **instance_kwargs)
                view_times["score"] += time.perf_counter() - step_start
                protected_clutter[sel_points] |= replace_mirror_point_winners(point_probs, mirror_ids, protected_ids)
            if instance_out is not None:
                if mask_error is None:
                    try:
                        if "record_error" in instance_out:
                            mask_error = instance_out["record_error"]
                        elif "recorded_masks" in instance_out:  # every judged view, also one without a screen: it saw none there
                            mask_views.append(view_record(
                                image, cameras[image.camera_id], width, height, instance_out["recorded_masks"], flat_prompts,
                            ))
                    except Exception as error:  # noqa: BLE001 - optional product
                        mask_error = error
                    if mask_error is not None:
                        mask_views.clear()  # a part of the views would misjudge what the others saw
                local_ids = np.asarray(instance_out.get("point_local_instance", ()))
                local_meta = list(instance_out.get("instances", ()))
                if len(local_ids) == len(sel_points) and local_meta:
                    base = len(instance_classes_meta)
                    for item in local_meta:
                        instance_classes_meta.append(int(item["class_id"]))
                        instance_conf_meta.append(float(item["conf"]))
                        instance_prompt_meta.append(int(item["prompt_idx"]))
                        instance_view_meta.append(int(processed - 1))
                    confident = point_probs.max(axis=1) >= args.background_threshold
                    for winners in (local_ids, instance_out.get("point_secondary_instance")):
                        if winners is None:
                            continue
                        winners = np.asarray(winners)
                        valid_instance = (winners >= 0) & confident
                        if np.any(valid_instance):
                            instance_point_rows.append(compact_instance_indices(sel_points[valid_instance]))
                            instance_vinst_rows.append(compact_instance_indices(winners[valid_instance], base))
            for threshold, (scores, view_counts, seen_counts) in vote_states.items():
                accumulate_weighted_votes(scores, view_counts, sel_points, point_probs, threshold, seen_counts)
            if evidence:  # same final probabilities the main vote accumulated
                accumulate_winner_views(win_counts, sel_points, point_probs, args.background_threshold, other_views)
                _saturating_increment(seen_valid, sel_points[~occluded])
            if fine_size:  # same weighted vote and threshold, only for terms whose class kept its vote in this view
                mask_removed_class_votes(term_probs, point_probs, fine_vocabulary.owner_class)
                accumulate_weighted_votes(fine_scores, fine_counts, sel_points, term_probs, args.background_threshold)
        log_view_timing(processed, len(image_items), image.name, len(sel_points), view_times,
                        time.perf_counter() - view_start,
                        getattr(labeler, "last_score_stats", None) if len(sel_points) else None)
        write_progress(progress_path, processed, len(image_items))

    if depth_check:
        print("      Depth check: "
              f"{depth_stats['checked']:,} point views judged, {depth_stats['class_removed']:,} class votes removed "
              f"(mask of another surface), {depth_stats['occluded']:,} hidden point views skipped, "
              f"{depth_stats['raster_pixels_moved']:,} label pixels moved onto depth edges")
        if normal_check:
            print(f"      Normal check: {depth_stats['bleed_point_views']:,} point views relabelled by the "
                  "normal-aware refinement")
    output_path = Path(args.out)
    threshold_summary = {}
    main_final_class = None
    main_suppressed = None
    instance_id, instance_metadata = None, []
    for threshold, (scores, view_counts, seen_counts) in vote_states.items():
        query_final_class = resolve_weighted_votes(scores, view_counts, args.min_votes, unknown_id, seen_counts, NEVER_CLASSIFIED_ID)
        final_class, suppressed, _mirror, _protected = map_internal_winners(
            query_final_class, mirror_ids, suppress_ids, protected_ids, unknown_id
        )
        if threshold == args.background_threshold:
            destination = output_path
            main_final_class = final_class
            main_suppressed = suppressed
        else:
            destination = output_path.with_name(f"{output_path.stem}_tau{threshold:.2f}{output_path.suffix}")
        write_classified_ply(destination, xyz, rgb, final_class)
        if threshold == args.background_threshold and instances_enabled:
            if instance_point_rows:
                instance_points = np.concatenate(instance_point_rows)
                instance_point_rows.clear()
                instance_masks = np.concatenate(instance_vinst_rows)
                instance_vinst_rows.clear()
                instance_id, instance_metadata = associate_instances(
                    instance_points, instance_masks,
                    np.asarray(instance_classes_meta, dtype=np.int32), np.asarray(instance_conf_meta, dtype=np.float32),
                    np.asarray(instance_prompt_meta, dtype=np.int32), len(xyz), final_class, xyz, instance_params,
                    flat_prompts, generic_prompt_ids, np.asarray(instance_view_meta, dtype=np.int32),
                    # AprilTag squares never form or extend an object instance (report beside the summary).
                    exclude_mask=tag_point_mask(
                        xyz, Path(args.summary_file).parent / "apriltag_report.json" if args.summary_file else None),
                )
                del instance_points, instance_masks
            else:
                instance_id, instance_metadata = np.zeros(len(xyz), dtype=np.uint32), []
            write_instance_product(destination, instance_id, instance_metadata,
                                   bool(instance_params.get("debug_ply", False)))
            print(f"      Instances: {len(instance_metadata):,} objects, {int(np.count_nonzero(instance_id)):,} points")
            save_screen_masks(destination.with_name(SCREEN_MASKS_NAME), mask_views, xyz, mask_error)
        threshold_summary[f"{threshold:.2f}"] = {
            "class_counts": _class_counts(final_class, class_names),
            "unknown_points": int((final_class == unknown_id).sum()),
            "never_classified_points": int((final_class == NEVER_CLASSIFIED_ID).sum()),
        }

    if args.scores_out:
        main_scores, main_view_counts, main_seen_counts = vote_states[args.background_threshold]
        fine_term = fine_conf = None
        if fine_size:
            fine_term, fine_conf = resolve_fine_terms(fine_scores, fine_counts, args.background_threshold)
            print(f"      Fine terms: {int(np.count_nonzero(fine_term)):,} of {len(fine_term):,} points labelled")
        save_score_summary(args.scores_out, main_scores, main_view_counts, main_final_class, main_suppressed,
                           protected_clutter, fine_term=fine_term, fine_conf=fine_conf,
                           fine_labels=fine_vocabulary.labels if fine_size else None,
                           seen_count=main_seen_counts, seen_valid=seen_valid, win_counts=win_counts,
                           other_views=other_views, bleed_views=bleed_views)
        print(f"SAM confidence scores written to {args.scores_out}")

    class_counts = _class_counts(main_final_class, class_names)
    unknown_points = int((main_final_class == unknown_id).sum())
    never_classified_points = int((main_final_class == NEVER_CLASSIFIED_ID).sum())
    if args.summary_file:
        summary_path = Path(args.summary_file)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                {
                    "point_count": int(main_final_class.shape[0]),
                    "unknown_points": unknown_points,
                    "never_classified_points": never_classified_points,
                    "images_processed": len(image_items),
                    "class_counts": class_counts,
                    "mode": args.mode,
                    "engine": getattr(args, "engine", "sam3"),
                    "background_threshold": args.background_threshold,
                    "query_threshold": args.query_threshold,
                    "threshold_sweep": threshold_summary,
                    "depth_check": depth_stats if depth_check else None,
                    "instances": {
                        "count": len(instance_metadata or []) if instances_enabled else 0,
                        "per_class": dict(Counter(item["class_name"] for item in (instance_metadata or []))) if instances_enabled else {},
                    },
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    print(f"Done. Written to {args.out}")
    for i, name in enumerate(class_names, start=1):
        print(f"  {i:2d} {name:30s} {class_counts[name.split(',', 1)[0].strip()]:>10,} points")
    print(f"   0 {unknown_id:1d} {'unknown':28s} {unknown_points:>10,} points")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense-dir", required=True, help="colmap dense workspace (contains fused.ply, fused.ply.vis, sparse/)")
    ap.add_argument("--model-dir", default=None,
                    help="COLMAP text model directory; defaults to <dense-dir>/sparse")
    ap.add_argument("--images-dir", required=True, help="dense/images (undistorted images)")
    ap.add_argument("--classes-json", required=True)
    ap.add_argument("--class-set", choices=("outdoor", "indoor"), default="outdoor",
                    help="semantic class set used for SAM3 prompts")
    ap.add_argument("--capture-type", default="", help="how the photos were taken (panorama_360, drone_gps, camera)")
    ap.add_argument("--min-votes", type=int, default=1,
                    help="minimum agreeing images before a class is assigned; default 1 keeps single-view classifications")
    ap.add_argument("--tile-size", type=int, default=1008, help="tile size in pixels, should match SAM3's native input size")
    ap.add_argument("--tile-min-overlap", type=float, default=0.2, help="minimum overlap fraction between neighbouring tiles")
    ap.add_argument("--mode", choices=("legacy", "segearth_ov3"), default="segearth_ov3",
                    help="SAM3 classification path (default: segearth_ov3; legacy remains available for comparison)")
    ap.add_argument("--engine", choices=("sam3", "flurseg"), default="sam3",
                    help="2D model: sam3 (default) or flurseg (own EoMT model, outdoor class set only; "
                         "always uses the weighted SegEarth-OV3 voting)")
    ap.add_argument("--background-threshold", type=float, default=0.4,
                    help="SegEarth-OV3 background threshold applied to every sampled point")
    ap.add_argument("--query-threshold", type=float, default=0.4,
                    help="SegEarth-OV3 initial confidence threshold for decoder queries")
    ap.add_argument("--instances-enabled", type=int, choices=(0, 1), default=0,
                    help="enable SAM decoder-mask 3D instance association")
    ap.add_argument("--instance-query-threshold", type=float, default=0.5)
    ap.add_argument("--instance-mask-threshold", type=float, default=0.5)
    ap.add_argument("--instance-min-mask-pixels", type=int, default=12)
    ap.add_argument("--instance-max-masks-per-tile", type=int, default=400,
                    help="safety cap of instance masks per tile (most confident kept); 0 disables it")
    ap.add_argument("--instance-merge-overlap", type=float, default=0.5)
    ap.add_argument("--instance-min-shared-points", type=int, default=10)
    ap.add_argument("--instance-min-views", type=int, default=2)
    ap.add_argument("--instance-min-points", type=int, default=100)
    ap.add_argument("--instance-split-radius-m", type=float, default=0.05)
    ap.add_argument("--instance-debug-ply", type=int, choices=(0, 1), default=0)
    ap.add_argument("--no-instances", action="store_true", help="disable per-point object instance IDs")
    ap.add_argument("--threshold-sweep", default="",
                    help="optional comma-separated SegEarth-OV3 background thresholds")
    ap.add_argument("--out", required=True, help="output PLY path")
    ap.add_argument("--labels-dir", default=None,
                    help="optional folder for per-view SAM label rasters (PNG), used by the indoor plane fill")
    ap.add_argument("--progress-file", default=None, help="dashboard progress JSON path")
    ap.add_argument("--summary-file", default=None, help="JSON file for the processing summary")
    ap.add_argument("--depth-check", type=int, choices=(0, 1), default=1,
                    help="drop class votes the view's COLMAP depth map contradicts (mask of another surface)")
    ap.add_argument("--depth-check-abs", type=float, default=0.05, help="depth check tolerance, absolute part")
    ap.add_argument("--depth-check-rel", type=float, default=0.03, help="depth check tolerance, relative part")
    ap.add_argument("--depth-check-normals", type=int, choices=(0, 1), default=0,
                    help="label refinement also requires matching depth-map surface normals (same surface = "
                         "depth within tolerance AND normal angle below --depth-check-normal-tol)")
    ap.add_argument("--depth-check-normal-tol", type=float, default=25.0,
                    help="normal angle tolerance in degrees for --depth-check-normals")
    ap.add_argument("--scores-out", default=None,
                    help="optional NPZ output with SegEarth-OV3 top-two confidence scores")
    args = ap.parse_args()
    if not 0.0 <= args.background_threshold <= 1.0:
        ap.error("--background-threshold must be between 0 and 1")
    if not 0.0 <= args.query_threshold <= 1.0:
        ap.error("--query-threshold must be between 0 and 1")
    if not 0.0 < args.depth_check_normal_tol < 90.0:
        ap.error("--depth-check-normal-tol must be between 0 and 90 degrees")
    try:
        parse_threshold_sweep(args.threshold_sweep)
    except ValueError as error:
        ap.error(str(error))
    if args.engine == "flurseg" and args.class_set != "outdoor":
        ap.error("--engine flurseg is only available for the outdoor class set")

    dense_dir = Path(args.dense_dir)
    model_dir = Path(args.model_dir) if args.model_dir else dense_dir / "sparse"
    with open(args.classes_json, "r", encoding="utf-8") as f:
        cfg = upgrade_classes_config(json.load(f))  # a project's own classes.json also gets the prompts added later
    class_names = cfg[args.class_set]
    if args.engine == "flurseg":
        from samcloud.classification.profiles import flurseg_profile
        class_names = [entry.model_name for entry in flurseg_profile("outdoor").entries]
    # Optional short SAM3 prompts per class set (same order as the class names).
    prompts = None if args.engine == "flurseg" else cfg.get("prompts", {}).get(args.class_set) or None
    instance_config = {
        "enabled": bool(args.instances_enabled), "query_threshold": args.instance_query_threshold,
        "mask_threshold": args.instance_mask_threshold, "min_mask_pixels": args.instance_min_mask_pixels,
        "max_masks_per_tile": args.instance_max_masks_per_tile,
        "merge_overlap": args.instance_merge_overlap, "min_shared_points": args.instance_min_shared_points,
        "min_views": args.instance_min_views, "min_points": args.instance_min_points,
        "split_radius_m": args.instance_split_radius_m, "debug_ply": bool(args.instance_debug_ply),
        "class_names": class_names,
    }
    if prompts is not None and len(prompts) != len(class_names):
        sys.exit(f"classes.json: prompts.{args.class_set} must list one prompt per class ({len(class_names)})")
    unknown_id = cfg.get("unknown_class_id", 0)
    suppress_names, suppress_prompts = ([], []) if args.engine == "flurseg" else suppression_queries(cfg, args.class_set)
    mirror_names, mirror_prompts = ([], []) if args.engine == "flurseg" else mirror_queries(cfg, args.class_set)
    protected_names, protected_prompts = ([], []) if args.engine == "flurseg" else clothing_protection_queries(args.class_set)

    print(f"[1/5] Loading dense point cloud from {dense_dir / 'fused.ply'}")
    xyz, rgb = read_fused_points(dense_dir / "fused.ply")
    print(f"      {xyz.shape[0]:,} points")

    print("[2/5] Loading visibility file")
    vis_list = read_vis_file(dense_dir / "fused.ply.vis")
    if len(vis_list) != xyz.shape[0]:
        sys.exit(
            f"fused.ply has {xyz.shape[0]} points but fused.ply.vis has {len(vis_list)}. "
            "These must come from the same stereo_fusion run."
        )

    print(f"[3/5] Loading camera poses from {model_dir}")
    cameras, images = load_model(model_dir)

    print("[4/5] Building image -> point index and running SAM3 per image")
    image_order = mvs_image_order(dense_dir / "sparse", images.keys())
    img_to_points = build_image_to_points_index(vis_list, image_order)
    num_classes = len(class_names)
    progress_path = Path(args.progress_file) if args.progress_file else None
    image_items = [
        (img_id, point_indices)
        for img_id, point_indices in img_to_points.items()
        if img_id in images and (Path(args.images_dir) / images[img_id].name).exists()
    ]
    if args.labels_dir:
        blank_old_rasters(args.labels_dir, [image.name for image in images.values()])
    if args.mode == "segearth_ov3" or args.engine == "flurseg":
        run_segearth_ov3(
            args, xyz, rgb, cameras, images, image_items, class_names, unknown_id, progress_path,
            prompts=prompts, suppress_names=suppress_names, suppress_prompts=suppress_prompts,
            mirror_names=mirror_names, mirror_prompts=mirror_prompts,
            protected_names=protected_names, protected_prompts=protected_prompts,
            fine_config=cfg, instance_config=instance_config,
        )
        return

    if args.scores_out:
        print("Note: --scores-out is ignored in legacy mode; legacy voting has no confidence scores.")

    # vote_counts[point_idx, class_idx] , class_idx 0..num_classes-1 maps to class_names
    vote_counts = np.zeros((xyz.shape[0], num_classes), dtype=np.uint16)

    labeler = SemanticLabeler(class_names, unknown_id=unknown_id,
                               tile_size=args.tile_size, min_overlap_frac=args.tile_min_overlap,
                               prompts=prompts)

    write_progress(progress_path, 0, len(image_items))

    for processed, (img_id, point_indices) in enumerate(tqdm(image_items, desc="images"), start=1):
        image = images[img_id]
        camera = cameras[image.camera_id]
        fx, fy, cx, cy = camera.intrinsics()

        image_path = Path(args.images_dir) / image.name
        raster = labeler.label_image(image_path)  # (H, W) uint8, 0 = unknown
        if args.labels_dir:
            save_label_raster(args.labels_dir, image.name, raster)

        point_indices = np.array(point_indices, dtype=np.int64)
        pts_world = xyz[point_indices]
        pts_cam = image.world_to_cam(pts_world)

        z = pts_cam[:, 2]
        valid = z > 1e-6
        u = np.zeros_like(z)
        v = np.zeros_like(z)
        u[valid] = fx * pts_cam[valid, 0] / z[valid] + cx
        v[valid] = fy * pts_cam[valid, 1] / z[valid] + cy

        h, w = raster.shape
        ui = np.round(u).astype(np.int64)
        vi = np.round(v).astype(np.int64)
        in_bounds = valid & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)

        sel_points = point_indices[in_bounds]
        sel_classes = raster[vi[in_bounds], ui[in_bounds]]

        has_class = sel_classes > 0
        sel_points = sel_points[has_class]
        sel_classes = sel_classes[has_class]  # 1-indexed class ids

        np.add.at(vote_counts, (sel_points, sel_classes - 1), 1)
        write_progress(progress_path, processed, len(image_items))

    print("[5/5] Resolving majority vote and writing output")
    best_class_idx = np.argmax(vote_counts, axis=1)
    best_class_votes = np.take_along_axis(vote_counts, best_class_idx[:, None], axis=1).squeeze(1)

    final_class = np.where(best_class_votes >= args.min_votes, best_class_idx + 1, unknown_id).astype(np.uint8)

    write_classified_ply(args.out, xyz, rgb, final_class)

    class_counts = {
        name.split(",", 1)[0].strip(): int((final_class == index).sum())
        for index, name in enumerate(class_names, start=1)
    }
    unknown_points = int((final_class == unknown_id).sum())
    if args.summary_file:
        summary_path = Path(args.summary_file)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                {
                    "point_count": int(final_class.shape[0]),
                    "unknown_points": unknown_points,
                    "images_processed": len(image_items),
                    "class_counts": class_counts,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print(f"Done. Written to {args.out}")
    for i, name in enumerate(class_names, start=1):
        count = class_counts[name.split(",", 1)[0].strip()]
        print(f"  {i:2d} {name:30s} {count:>10,} points")
    print(f"   0 {cfg.get('unknown_class_name', 'unknown'):30s} {unknown_points:>10,} points")


if __name__ == "__main__":
    main()
