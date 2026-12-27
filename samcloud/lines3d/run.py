# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""3D line mapping of a project: detection -> two-view hypotheses -> agreement -> tracks -> refinement ->
merge -> verification -> cloud scores -> output in the classified-cloud frame.

Cost per image is bounded by its partner views (``neighbours.count``), so the run scales linearly with the number
of images; there is no global all-pairs step over segments.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from samcloud.lines3d import cloud as cloud_mod
from samcloud.lines3d.boundaries import apply_boundaries
from samcloud.lines3d.cameras import (
    View,
    load_workspace,
    median_depths,
    read_gray,
    select_neighbours,
    select_views,
)
from samcloud.lines3d.config import load_lines3d_config, merged_with_defaults
from samcloud.lines3d.detect import detect_image, make_detector
from samcloud.lines3d.io import (
    empty_arrays,
    output_dir,
    save_lines3d,
    save_observations,
)
from samcloud.lines3d.merge import merge_lines
from samcloud.lines3d.tracks import Lines, line_kinds, tracks_from_candidates
from samcloud.lines3d.verify import downsample_depth, reassociate
from samcloud.lines3d.triangulate import (
    CameraArrays,
    ImageSegments,
    agree_hypotheses,
    depth_ranges,
    image_depth_fallback,
    pair_hypotheses,
)

LICENCE_SUMMARY = {
    "implementation": "own SAMcloud code (AGPL-3.0): matching, triangulation, refinement, merge, verification",
    "opencv_lsd": "OpenCV createLineSegmentDetector, Apache-2.0",
    "deeplsd": "optional: DeepLSD code MIT, weights deeplsd_md.tar MIT (MegaDepth), pytlsd AGPL-3.0-or-later LSD core",
    "not_used": "LIMAP, JLinkage, GlueStick, SuperPoint, SuperGlue, LineTR, L2D2, SOLD2, HAWP, DeepLSD wireframe weights",
    "commercial_use": "no non-commercial component",
}


def _log(message: str, logger: Callable[[str], None] | None) -> None:
    (logger or print)(message)


def reconstruct(
    views: list[View],
    segments: list[np.ndarray],
    neighbours: list[list[int]],
    depth_for: Callable[[int], np.ndarray | None],
    settings: dict,
    units: float,
    *,
    depth_hint: np.ndarray | None = None,
    logger: Callable[[str], None] | None = None,
    cloud_distance: Callable[[np.ndarray], np.ndarray] | None = None,
    kinds: list[np.ndarray] | None = None,
) -> tuple[Lines, dict]:
    """Core reconstruction on given 2D segments (COLMAP frame). ``depth_for(k)`` returns a depth raster for view
    ``k`` or None; ``depth_hint`` (median scene depth per view) gives the search range without any raster.
    ``cloud_distance(endpoints) -> metres`` enables the cloud gate (``filter.max_cloud_dist_m``) before merging.
    ``kinds`` carries the per-view 2D boundary kinds (from :func:`boundaries.apply_boundaries`); when given, each
    line gets ``kind`` / ``kind_share``, otherwise the result is unchanged."""
    settings = merged_with_defaults(settings)
    stats: dict[str, Any] = {
        "hypotheses": 0,
        "candidates": 0,
        "observations": 0,
        "images_with_prior": 0,
    }
    cams = CameraArrays.build(views)
    if kinds is not None and len(kinds) != len(views):
        raise ValueError(f"kinds has {len(kinds)} views for {len(views)} views")
    image_segs = [
        ImageSegments.build(k, v, segments[k], kinds[k] if kinds is not None else None)
        for k, v in enumerate(views)
    ]
    seg_kind = (
        np.concatenate([s.kind for s in image_segs])
        if image_segs
        else np.zeros(0, dtype=np.int64)
    )
    counts = np.array([len(s) for s in image_segs], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(counts)]
    seg_view = np.repeat(np.arange(len(views)), counts)
    seg_pts = (
        np.concatenate([s.segments for s in image_segs])
        if counts.sum()
        else np.zeros((0, 4))
    ).reshape(-1, 2, 2)
    dp, tri, scoring, verify = (
        settings["depth_prior"],
        settings["triangulation"],
        settings["scoring"],
        settings["verify"],
    )
    min_views = int(verify.get("min_views", 3))
    max_hyp = int(tri.get("max_hypotheses_per_segment", 48))
    hint = (
        np.full(len(views), np.nan)
        if depth_hint is None
        else np.asarray(depth_hint, dtype=np.float64)
    )
    finite_hint = hint[np.isfinite(hint)]
    global_hint = float(np.median(finite_hint)) if len(finite_hint) else math.nan
    if (
        not np.isfinite(global_hint) and len(views) > 1
    ):  # no depth information at all: guess from the camera spread
        spread = float(np.median(np.linalg.norm(cams.C - cams.C.mean(axis=0), axis=1)))
        global_hint = 2.0 * spread if spread > 0 else math.nan
    cand_line, cand_views, cand_depth = [], [], []
    obs_cand, obs_seg = [], []
    started = time.perf_counter()
    priors: list[np.ndarray] = []
    occlusion: dict[int, np.ndarray | None] = {}
    used = np.zeros(len(views), dtype=bool)
    for i in range(len(views)):
        used[i] |= bool(neighbours[i])
        used[list(neighbours[i])] = True
    for i in range(
        len(views)
    ):  # depth intervals of all segments first (each raster is built once)
        if not used[i] or not len(image_segs[i]):
            priors.append(np.full((len(image_segs[i]), 2), np.nan))
            continue
        depth = depth_for(i)
        h = hint[i] if np.isfinite(hint[i]) else global_hint
        default = (0.25 * h, 4.0 * h) if np.isfinite(h) and h > 0 else None
        fallback = image_depth_fallback(depth, dp, default)
        priors.append(depth_ranges(image_segs[i], depth, dp, fallback))
        if depth is not None:
            stats["images_with_prior"] += 1
            occlusion[i] = downsample_depth(depth)
    stats["seconds_priors"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    for i, view in enumerate(views):
        if not neighbours[i] or not len(image_segs[i]):
            continue
        prior = priors[i]
        parts = []
        for j in neighbours[i]:
            hyp = pair_hypotheses(image_segs[i], image_segs[j], prior, tri, priors[j])
            if len(hyp["s"]):
                hyp["view"] = np.full(len(hyp["s"]), j, dtype=np.int64)
                hyp["tseg"] = image_segs[j].segments[hyp["t"]]
                parts.append(hyp)
        if not parts:
            continue
        s = np.concatenate([p["s"] for p in parts])
        t = np.concatenate([p["t"] for p in parts])
        vw = np.concatenate([p["view"] for p in parts])
        X = np.concatenate([p["X"] for p in parts])
        lam = np.concatenate([p["lam"] for p in parts])
        tseg = np.concatenate([p["tseg"] for p in parts])
        stats["hypotheses"] += int(len(s))
        winners = agree_hypotheses(s, vw, tseg, X, cams, scoring, min_views, max_hyp)
        for seg, w, agreeing, distinct, _err in winners:
            c = len(cand_line)
            cand_line.append(X[w])
            cand_views.append(2 + len(distinct))
            cand_depth.append(float(np.mean(lam[w])))
            members = np.r_[w, agreeing].astype(np.int64)
            obs_cand.append(np.full(len(members) + 1, c, dtype=np.int64))
            obs_seg.append(
                np.r_[offsets[i] + seg, offsets[vw[members]] + t[members]].astype(
                    np.int64
                )
            )
        if (i + 1) % 25 == 0 or i + 1 == len(views):
            _log(
                f"lines3d: image {i + 1}/{len(views)}, {len(cand_line)} track candidates "
                f"({time.perf_counter() - started:.0f} s)",
                logger,
            )
    stats["candidates"] = len(cand_line)
    if not cand_line:
        empty = tracks_from_candidates(
            np.zeros((0, 2, 3)),
            np.zeros(0, np.int64),
            np.zeros(0),
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            seg_view,
            seg_pts,
            cams,
            settings,
            units,
        )
        if kinds is not None:
            empty.kind = np.zeros(0, dtype=np.int64)
            empty.kind_share = np.zeros(0, dtype=np.float64)
        return empty, stats
    obs_cand_a = np.concatenate(obs_cand)
    obs_seg_a = np.concatenate(obs_seg)
    stats["observations"] = int(len(obs_seg_a))
    t0 = time.perf_counter()
    lines = tracks_from_candidates(
        np.array(cand_line),
        np.array(cand_views, dtype=np.int64),
        np.array(cand_depth),
        obs_cand_a,
        obs_seg_a,
        seg_view,
        seg_pts,
        cams,
        settings,
        units,
    )
    stats["tracks_verified"] = len(lines)
    stats["seconds_tracks"] = round(time.perf_counter() - t0, 2)
    gate = float(settings["filter"].get("max_cloud_dist_m", 0.0) or 0.0)
    if gate > 0 and cloud_distance is not None and len(lines):
        t0 = time.perf_counter()
        distance = np.asarray(cloud_distance(lines.endpoints), dtype=np.float64)
        near = ~(distance > gate)  # nan (no cloud) is kept
        stats["cloud_gate"] = {
            "max_cloud_dist_m": gate,
            "dropped": int((~near).sum()),
            "kept": int(near.sum()),
            "seconds": round(time.perf_counter() - t0, 2),
        }
        lines = lines.subset(near)
    t0 = time.perf_counter()
    lines, merge_stats = merge_lines(lines, cams, settings, units)
    stats["merge"] = merge_stats
    stats["seconds_merge"] = round(time.perf_counter() - t0, 2)
    stats["after_merge"] = len(lines)
    n_expected = np.zeros(len(lines), dtype=np.int64)
    if verify.get("reassociate", True) and len(lines):
        t0 = time.perf_counter()
        lines, n_expected, re_stats = reassociate(
            lines, image_segs, offsets, cams, neighbours, settings, occlusion.get
        )
        stats["reassociate"] = {
            **re_stats,
            "seconds": round(time.perf_counter() - t0, 2),
            "lines": len(lines),
        }
    n_expected = np.maximum(n_expected, lines.n_views) if len(lines) else n_expected
    filt = settings["filter"]
    length = (
        np.linalg.norm(lines.endpoints[:, 1] - lines.endpoints[:, 0], axis=1)
        if len(lines)
        else np.zeros(0)
    )
    keep = (length >= float(filt.get("min_length_m", 0.05)) * units) & (
        lines.reproj_px <= float(filt.get("max_reproj_px", 2.0))
    )
    keep &= lines.n_views >= min_views
    ratio = lines.n_views / np.maximum(n_expected, 1) if len(lines) else np.zeros(0)
    keep &= ratio >= float(verify.get("min_support_ratio", 0.0))
    lines = lines.subset(keep)
    lines.n_expected = n_expected[keep]
    if kinds is not None:
        lines.kind, lines.kind_share = line_kinds(lines.obs, seg_kind, len(lines))
    stats["final"] = len(lines)
    return lines, stats


def resolve_units(
    project_dir: Path,
    setting: Any,
    cloud_xyz: np.ndarray | None,
    cloud_cls: np.ndarray | None,
    class_set: str | None,
    names: list[str] | None,
) -> tuple[float, dict]:
    """Cloud units per metre: a configured number, else the project's metric decision (georeference,
    AprilTag, project setting), else for indoor clouds the storey-height estimate, else 1.0."""
    if not (isinstance(setting, str) and setting.strip().lower() == "auto"):
        return float(setting), {"units_per_metre": float(setting), "source": "config"}
    try:
        from samcloud.core.metric_scale import metric_scale_decision

        decision = metric_scale_decision(project_dir, with_estimate=True)
        if decision.units_per_metre is not None:
            return float(decision.units_per_metre), {
                "units_per_metre": float(decision.units_per_metre),
                "source": decision.source,
                **({"scale_estimated": True, "scale_uncertainty": decision.relative_uncertainty} if decision.estimated else {}),
            }
        if decision.metric:
            return 1.0, {"units_per_metre": 1.0, "source": decision.source}
    except Exception:  # noqa: BLE001 - fall through to the other sources
        pass
    products = project_dir / "products"
    if (products / "georeference.json").is_file() or (
        products / "gps_ref.txt"
    ).is_file():
        return 1.0, {"units_per_metre": 1.0, "source": "georeferenced"}
    if class_set == "indoor" and cloud_xyz is not None and len(cloud_xyz) and names:
        try:
            from samcloud.colmap.surface_fusion import derive_units_per_metre

            short = [name.lower() for name in names]
            ids = {
                name: short.index(name)
                for name in ("floor", "ceiling")
                if name in short
            }
            info = derive_units_per_metre(cloud_xyz[:, 2], cloud_cls, ids)
            return float(info["units_per_metre"]), {
                **info,
                "source": f"storey height ({info.get('source')})",
            }
        except Exception as error:  # noqa: BLE001
            return 1.0, {
                "units_per_metre": 1.0,
                "source": f"assumed (storey estimate failed: {error})",
            }
    return 1.0, {"units_per_metre": 1.0, "source": "assumed"}


def _project_class_set(project_dir: Path) -> str | None:
    path = project_dir / "project.samcloud.yml"
    if not path.is_file():
        return None
    try:
        from samcloud.core.configuration import load_yaml

        settings = dict(load_yaml(path).get("settings", {}) or {})
        return str(
            dict(settings.get("classification", {}) or {}).get("class_set", "outdoor")
        )
    except Exception:  # noqa: BLE001
        return None


def _detection_key(detector_key: str, settings: dict) -> str:
    relevant = {
        k: settings.get(k)
        for k in ("min_length_px", "max_side_px", "max_segments_per_image", "merge_2d")
    }
    digest = hashlib.sha1(
        json.dumps(relevant, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]
    return f"{detector_key}_{digest}"


def _segments_current(cached: Path, view: View) -> bool:
    """Whether the cached segments were found in this picture: undistorted again, it can have another size and lens."""
    if not cached.is_file():
        return False
    if view.image_path is None or not Path(view.image_path).is_file():
        return True  # the pictures were removed to save space
    return cached.stat().st_mtime_ns >= Path(view.image_path).stat().st_mtime_ns


def detect_all(
    views: list[View],
    settings: dict,
    cache_dir: Path | None,
    device: str | None,
    logger: Callable[[str], None] | None = None,
) -> tuple[list[np.ndarray], dict]:
    """2D segments of every view (cached per detector + settings when ``cache_dir`` is given)."""
    detector, notes = make_detector(settings, device)
    key = _detection_key(detector.key(), settings)
    folder = cache_dir / f"segments_{key}" if cache_dir is not None else None
    result: list[np.ndarray] = []
    started = time.perf_counter()
    computed = 0
    for k, view in enumerate(views):
        target = (
            folder / (view.name.replace("/", "__").replace("\\", "__") + ".npy")
            if folder is not None
            else None
        )
        if target is not None and _segments_current(target, view):
            result.append(np.load(target).astype(np.float32))
            continue
        segments = detect_image(detector, read_gray(view), settings)
        computed += 1
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, segments.astype(np.float32))
        result.append(segments)
        if computed % 25 == 0:
            _log(
                f"lines3d: detected {k + 1}/{len(views)} images ({time.perf_counter() - started:.0f} s)",
                logger,
            )
    info = {
        "detector": detector.name,
        "detector_key": key,
        "notes": notes,
        "computed": computed,
        "cached": len(views) - computed,
        "seconds": round(time.perf_counter() - started, 2),
        "segments_total": int(sum(len(s) for s in result)),
    }
    return result, info


def run_lines3d(
    project_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    config: dict | None = None,
    config_path: Path | str | None = None,
    images: int = 0,
    seed_image: str | None = None,
    image_list: list[str] | None = None,
    device: str | None = None,
    dense_dir: Path | str | None = None,
    detector: str | None = None,
    cloud_path: Path | str | None = None,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Map the 3D lines of ``project_dir`` and write the output contract into ``out_dir``.

    ``out_dir`` receives the files directly (``<out_dir>/lines3d.npz``, ``lines3d.json``, ...); without it they go to
    ``<project>/lines3d/``, where the CAD snapping looks for them. ``cloud_path`` overrides the classified cloud
    (default ``<project>/products/classified/classified.ply``). Returns the metadata written to ``lines3d.json``."""
    timings: dict[str, float] = {}
    t_all = time.perf_counter()
    project = Path(project_dir).resolve()
    settings = (
        merged_with_defaults(config)
        if config is not None
        else load_lines3d_config(config_path)
    )
    if detector:
        settings["detector"]["name"] = detector
    target = Path(out_dir) if out_dir is not None else output_dir(project)
    t0 = time.perf_counter()
    workspace = load_workspace(project, dense_dir)
    views = select_views(
        workspace.views,
        exclude_patterns=settings["images"].get("exclude_name_patterns") or [],
        names=image_list,
        seed=seed_image,
        count=int(images or settings["images"].get("max_images", 0) or 0),
    )
    if len(views) < 3:
        raise ValueError(f"3D lines need at least 3 images, got {len(views)}")
    timings["load_model"] = time.perf_counter() - t0
    _log(f"lines3d: {len(views)} images from {workspace.dense_dir}", logger)

    class_set = _project_class_set(project)
    names = cloud_mod.class_names(project, class_set)
    ply = (
        Path(cloud_path)
        if cloud_path is not None and Path(cloud_path).is_file()
        else cloud_mod.classified_ply_path(project)
    )
    dp = settings["depth_prior"]
    source = str(dp.get("source", "auto")).lower()
    use_depth_maps = workspace.depth_dir is not None and source in (
        "auto",
        "depth_maps",
    )
    use_cloud_prior = ply is not None and (
        source == "cloud" or (source == "auto" and not use_depth_maps)
    )
    t0 = time.perf_counter()
    cloud_xyz = cloud_cls = None
    if ply is not None:
        sample = (
            int(dp.get("cloud_max_points", 8_000_000)) if use_cloud_prior else 1_000_000
        )
        cloud_xyz, cloud_cls = cloud_mod.read_cloud_sample(ply, sample)
    timings["read_cloud_sample"] = time.perf_counter() - t0
    units, units_info = resolve_units(
        project,
        settings.get("units_per_metre", "auto"),
        cloud_xyz,
        cloud_cls,
        class_set,
        names,
    )
    frame_check = cloud_mod.frame_check(
        workspace.points3d,
        cloud_xyz if cloud_xyz is not None else np.zeros((0, 3)),
        units,
    )

    depths = median_depths(views, workspace.points3d)
    nb = settings["neighbours"]
    neighbours = select_neighbours(
        views,
        count=int(nb.get("count", 10)),
        min_covisible=int(nb.get("min_covisible_points", 10)),
        min_baseline_ratio=float(nb.get("min_baseline_ratio", 0.03)),
        max_view_angle_deg=float(nb.get("max_view_angle_deg", 75.0)),
        depths=depths,
    )
    t0 = time.perf_counter()
    cache_dir = (
        target / "cache" if settings["output"].get("write_cache", True) else None
    )
    segments, detection = detect_all(
        views,
        settings["detector"],
        cache_dir,
        device or settings["detector"].get("device"),
        logger,
    )
    timings["detect"] = time.perf_counter() - t0
    _log(
        f"lines3d: {detection['segments_total']} 2D segments ({detection['detector']}, {detection['seconds']} s)",
        logger,
    )
    for note in detection["notes"]:
        _log(f"lines3d: {note}", logger)

    boundaries = settings.get("boundaries") or {}
    boundary_enabled = bool(boundaries.get("enabled"))
    boundary_stats: dict[str, Any] | None = None
    boundary_kinds: list[np.ndarray] | None = None
    if boundary_enabled:
        segments, boundary_kinds, boundary_stats = apply_boundaries(
            views, segments, workspace.dense_dir, names, boundaries, logger=logger
        )

    scale = float(dp.get("zbuffer_scale", 0.25))

    def depth_for(k: int) -> np.ndarray | None:
        if use_depth_maps:
            depth = workspace.depth_map(views[k])
            if depth is not None:
                return depth
        if cloud_xyz is not None and (use_cloud_prior or source == "auto"):
            return cloud_mod.zbuffer(views[k], cloud_xyz, scale)
        return None

    if (
        use_cloud_prior or not use_depth_maps
    ):  # the cloud z-buffer is coarser than COLMAP depth maps
        settings["depth_prior"] = {
            **dp,
            "margin_low": float(dp.get("cloud_margin_low", 0.95)),
            "margin_high": float(dp.get("cloud_margin_high", 1.05)),
        }
    t0 = time.perf_counter()

    def cloud_distance(endpoints: np.ndarray) -> np.ndarray:
        return cloud_mod.score_lines(ply, endpoints, units, settings["cloud"])[
            "cloud_dist_m"
        ]

    lines, stats = reconstruct(
        views,
        segments,
        neighbours,
        depth_for if source != "none" else (lambda k: None),
        settings,
        units,
        depth_hint=depths,
        logger=logger,
        cloud_distance=cloud_distance
        if ply is not None and settings["cloud"].get("enabled", True)
        else None,
        kinds=boundary_kinds,
    )
    timings["reconstruct"] = time.perf_counter() - t0
    _log(f"lines3d: {len(lines)} verified 3D lines", logger)

    t0 = time.perf_counter()
    arrays = empty_arrays()
    frame = cloud_mod.output_frame(project, ply)
    if len(lines):
        scores = cloud_mod.score_lines(ply, lines.endpoints, units, settings["cloud"])
        gate = float(settings["filter"].get("max_cloud_dist_m", 0.0) or 0.0)
        if (
            gate > 0
        ):  # refits after the merge / re-association can move a line: apply the gate to the final lines too
            near = ~(scores["cloud_dist_m"] > gate)
            stats["final_cloud_gate_dropped"] = int((~near).sum())
            lines = lines.subset(near)
            scores = {key: value[near] for key, value in scores.items()}
            stats["final"] = len(lines)
        ends_out = frame.apply(lines.endpoints)
        vec = ends_out[:, 1] - ends_out[:, 0]
        length_out = np.linalg.norm(vec, axis=1)
        length_m = (
            np.linalg.norm(lines.endpoints[:, 1] - lines.endpoints[:, 0], axis=1)
            / units
        )
        if frame.transform is not None:  # metric export frame (CRS): its own length
            length_m = length_out
        arrays = {
            "endpoints": ends_out,
            "direction": vec / np.maximum(length_out, 1e-15)[:, None],
            "length_m": length_m,
            "n_views": lines.n_views,
            "reproj_px": lines.reproj_px,
            "cloud_dist_m": scores["cloud_dist_m"],
            "class_a": scores["class_a"],
            "class_b": scores["class_b"],
            "class_share_b": scores["class_share_b"],
            "endpoints_colmap": lines.endpoints,
            "n_expected": lines.n_expected,
        }
    if boundary_enabled:
        if len(lines):
            kind = (
                lines.kind
                if lines.kind is not None
                else np.full(len(lines), -1, np.int64)
            )
            kind_share = (
                lines.kind_share
                if lines.kind_share is not None
                else np.zeros(len(lines))
            )
            arrays["kind"] = np.asarray(kind, dtype=np.int64)
            arrays["kind_share"] = np.asarray(kind_share, dtype=np.float64)
        else:  # keep the keys present with an empty array when there are no lines
            arrays["kind"] = np.zeros(0, dtype=np.int64)
            arrays["kind_share"] = np.zeros(0, dtype=np.float64)
    timings["score_and_frame"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_all
    neighbour_counts = np.array([len(n) for n in neighbours])
    metadata = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": project.name,
        "dense_workspace": str(workspace.dense_dir),
        "detector": detection,
        "frame_kind": frame.key,
        "frame": {
            **frame.description,
            "units_per_metre": units,
            "units": units_info,
            "endpoints": "cloud / export coordinates; endpoints_colmap: dense COLMAP frame",
            "check_sparse_vs_cloud": frame_check,
        },
        "depth_prior": "colmap depth maps"
        if use_depth_maps
        else ("classified cloud z-buffer" if use_cloud_prior else "sparse depth hint"),
        "class_set": class_set,
        "class_id_space": "samcloud_id",  # class_a / class_b are SAMcloud scalar class ids (0 = unknown), not Cyclone codes
        "class_names": names,
        "images": {
            "used": len(views),
            "selection": {
                "images": images,
                "seed_image": seed_image,
                "image_list": len(image_list) if image_list else 0,
            },
            "neighbours_mean": float(neighbour_counts.mean())
            if len(neighbour_counts)
            else 0.0,
            "without_neighbours": int((neighbour_counts == 0).sum()),
        },
        "counts": {**stats, "segments_2d": detection["segments_total"]},
        "timings_s": {k: round(v, 2) for k, v in timings.items()},
        "config": settings,
        "licence": LICENCE_SUMMARY,
    }
    if boundary_enabled and boundary_stats is not None:
        metadata["boundaries"] = boundary_stats
    save_lines3d(
        target,
        arrays,
        metadata,
        write_ply=bool(settings["output"].get("write_ply", True)),
    )
    if settings["output"].get("write_observations", True):
        save_observations(target, lines, [v.name for v in views])
    _log(
        f"lines3d: wrote {target} ({len(lines)} lines, {timings['total']:.0f} s)",
        logger,
    )
    return metadata
