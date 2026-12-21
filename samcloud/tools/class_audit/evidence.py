# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-point SAM evidence from the cached per-view label rasters.

``processing_cache/dense/sam_labels/<view>.png`` holds, per dense view, the winning SAM class after the depth
edge refinement (classify.py ``save_label_raster`` after ``map_internal_winners``): 0 = no class / suppressed /
mirror, 1..C = 1-based index into ``classes.json[class_set]`` (clothing protection is already mapped to 1).

For every SAM-stage point (``classified_after_sam.ply`` = fused.ply order) and every view that lists it in
``fused.ply.vis`` the point is projected, occlusion-tested against the view's geometric depth map
(occluded when ``depth < z - (0.03 m + 1 % z)``; pixels without depth are not judged) and counted:
``seen_valid`` = views where it is in the image and not occluded, per-class hits from the raster pixel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .cameras import load_dense_views, project_np, read_depth
from .common import NEVER_CLASSIFIED_ID, Timer, invert_vis, project_layout, read_cloud, read_vis_csr

ABS_TOL = 0.03
REL_TOL = 0.01


def _read_label(path: Path) -> np.ndarray | None:
    import cv2

    raster = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raster is None:
        return None
    return raster if raster.ndim == 2 else raster[..., 0]


def accumulate_view(hits: np.ndarray, seen: np.ndarray, point_ids: np.ndarray, u, v, z, labels: np.ndarray,
                    depth: np.ndarray | None, width: int, height: int, abs_tol=ABS_TOL, rel_tol=REL_TOL) -> int:
    """Count one view in place; returns the number of valid (seen) points."""
    keep = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    point_ids, u, v, z = point_ids[keep], u[keep], v[keep], z[keep]
    if depth is not None:
        dh, dw = depth.shape[:2]
        measured = depth[np.clip((v * dh / height).astype(np.int64), 0, dh - 1),
                         np.clip((u * dw / width).astype(np.int64), 0, dw - 1)]
        occluded = (measured > 0) & (measured < z - (abs_tol + rel_tol * z))
        point_ids, u, v = point_ids[~occluded], u[~occluded], v[~occluded]
    if seen.dtype == np.uint16:
        seen[point_ids] = np.minimum(seen[point_ids].astype(np.int32) + 1, 65535).astype(np.uint16)
    else:
        seen[point_ids] += 1
    lh, lw = labels.shape[:2]
    lab = labels[np.clip((v * lh / height).astype(np.int64), 0, lh - 1),
                 np.clip((u * lw / width).astype(np.int64), 0, lw - 1)].astype(np.int64)
    valid = (lab > 0) & (lab < hits.shape[1])
    rows, cols = point_ids[valid], lab[valid]
    current = hits[rows, cols]
    grow = current < 255
    hits[rows[grow], cols[grow]] = current[grow] + 1  # (row, col) pairs are unique within one view
    return int(len(point_ids))


def top3(hits: np.ndarray, chunk: int = 2_000_000):
    """(win_class[N,3] uint8, win_views[N,3] uint16) of the three most-hit classes (0 = none)."""
    n = len(hits)
    win_class = np.zeros((n, 3), dtype=np.uint8)
    win_views = np.zeros((n, 3), dtype=np.uint16)
    for start in range(0, n, chunk):
        block = hits[start:start + chunk].astype(np.int16)
        block[:, 0] = -1
        order = np.argsort(-block, axis=1, kind="stable")[:, :3]
        values = np.take_along_axis(block, order, axis=1)
        present = values > 0
        win_class[start:start + chunk] = np.where(present, order, 0).astype(np.uint8)
        win_views[start:start + chunk] = np.where(present, values, 0).astype(np.uint16)
    return win_class, win_views


def build_evidence(project: Path, cloud_path: Path | None = None, out: Path | None = None, log=print,
                   max_views: int | None = None, direct: bool | None = None) -> Path:
    """Evidence sidecar for a cloud of ``project``.

    Visibility-list mode (default for the SAM-stage cloud): views come from fused.ply.vis. Direct mode (any other
    cloud, e.g. after step 6, or ``direct=True``): every point is projected into every labelled view that has a
    depth map and counts when it is not behind the measured surface; views without depth are skipped so points
    behind walls never collect votes.
    """
    project = Path(project).resolve()
    layout = project_layout(project)
    if layout.dense_dir is None or layout.sam_labels is None:
        raise ValueError(f"{project}: needs processing_cache/dense with sparse/ and sam_labels/")
    cloud_path = Path(cloud_path) if cloud_path else project / "processing_cache" / "classified_after_sam.ply"
    vis_path = layout.dense_dir / "fused.ply.vis"
    timings = {}
    with Timer() as t:
        cloud = read_cloud(cloud_path, need_rgb=False)
        offsets = indices = None
        if not direct and vis_path.is_file():
            offsets, indices = read_vis_csr(vis_path)
            if len(offsets) - 1 != len(cloud):
                if direct is False:
                    raise ValueError(f"{cloud_path} has {len(cloud)} points but {vis_path} has {len(offsets) - 1}")
                log(f"evidence: {cloud_path.name} is not in fused.ply order ({len(cloud):,} vs {len(offsets) - 1:,}"
                    " points): direct projection mode")
                offsets = indices = None
    timings["read"] = t.seconds
    views = load_dense_views(layout.sparse_dir)
    projector = None
    if offsets is not None:
        view_offsets, view_points = invert_vis(offsets, indices, len(views))
        mode = "visibility"
    else:
        from .cameras import Projector

        projector = Projector(cloud.xyz)
        mode = "direct"
    num_classes = max(int(cloud.cls[cloud.cls != NEVER_CLASSIFIED_ID].max(initial=0)), 24) + 1
    hits = np.zeros((len(cloud), num_classes), dtype=np.uint8)
    seen = np.zeros(len(cloud), dtype=np.uint16)
    with_depth = without_labels = skipped_no_depth = 0
    with Timer() as t:
        for view in views[: max_views or len(views)]:
            label_path = layout.label_path(view.name)
            if label_path is None:
                without_labels += 1
                continue
            labels = _read_label(label_path)
            if labels is None:
                without_labels += 1
                continue
            depth = read_depth(layout.depth_path(view.name))
            with_depth += depth is not None
            if projector is None:
                point_ids = view_points[view_offsets[view.index]:view_offsets[view.index + 1]]
                if not len(point_ids):
                    continue
                u, v, z = project_np(view, cloud.xyz[point_ids])
            else:
                if depth is None:
                    skipped_no_depth += 1
                    continue
                point_ids, u, v, z = projector.visible_in(view, near=0.05)
                dh, dw = depth.shape[:2]
                measured = depth[np.clip((v * dh / view.height).astype(np.int64), 0, dh - 1),
                                 np.clip((u * dw / view.width).astype(np.int64), 0, dw - 1)]
                judged = measured > 0  # no measured depth: cannot tell whether the point is hidden
                point_ids, u, v, z = point_ids[judged], u[judged], v[judged], z[judged]
            accumulate_view(hits, seen, point_ids, u, v, z, labels, depth, view.width, view.height)
    timings["views"] = t.seconds
    win_class, win_views = top3(hits)
    if out is None:
        from .common import REPO_ROOT

        out = (project / "evidence_sidecar.npz" if "_ab" in project.parts
               else REPO_ROOT / "output" / "class_audit" / project.name / "evidence_sidecar.npz")
    out = Path(out)
    if project in out.resolve().parents and "_ab" not in out.resolve().parts:
        raise ValueError(f"Refusing to write into the original project: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, seen_valid=seen, vis_count=(np.diff(offsets) if offsets is not None else np.zeros(len(cloud))).astype(np.uint16),
        win1_class=win_class[:, 0], win2_class=win_class[:, 1], win3_class=win_class[:, 2],
        win1_views=win_views[:, 0], win2_views=win_views[:, 1], win3_views=win_views[:, 2],
        point_class=cloud.cls, xyz=cloud.xyz.astype(np.float32),
        source_cloud=np.array(str(cloud_path)), project=np.array(str(project)), mode=np.array(mode),
    )
    log(f"evidence ({mode}): {len(cloud):,} points, {len(views)} views ({with_depth} with depth, {without_labels} "
        f"without labels, {skipped_no_depth} skipped without depth), seen_valid median {np.median(seen):.0f}; "
        f"read {timings['read']:.1f}s, views {timings['views']:.1f}s -> {out}")
    return out


def load_evidence(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def own_class_views(evidence: dict, cls: np.ndarray) -> np.ndarray:
    """Views in which each point's own class won (0 when the class is not among the top three)."""
    out = np.zeros(len(cls), dtype=np.uint16)
    for k in (1, 2, 3):
        match = evidence[f"win{k}_class"] == cls
        out = np.where(match & (out == 0), evidence[f"win{k}_views"], out)
    return out


def align_evidence(evidence: dict, xyz: np.ndarray, tol: float = 0.01) -> tuple[dict, np.ndarray]:
    """Evidence rows for another cloud (e.g. after step 6) by nearest neighbour within ``tol``; returns (rows, matched)."""
    source = evidence["xyz"]
    if len(source) == len(xyz) and np.allclose(source[:1000], xyz[:1000], atol=1e-5):
        return evidence, np.ones(len(xyz), dtype=bool)
    from scipy.spatial import cKDTree

    tree = cKDTree(source)
    distance, index = tree.query(xyz, k=1, distance_upper_bound=tol, workers=-1)
    matched = np.isfinite(distance)
    index = np.where(matched, index, 0)
    rows = {}
    for key, value in evidence.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == len(source):
            picked = value[index]
            if picked.dtype.kind in "ui":
                picked = np.where(matched if picked.ndim == 1 else matched[:, None], picked, 0).astype(value.dtype)
            rows[key] = picked
        else:
            rows[key] = value
    return rows, matched
