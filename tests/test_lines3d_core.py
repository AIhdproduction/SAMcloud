# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""3D line mapping core on a synthetic room: triangulation accuracy, the 3-view rule, refinement and merging."""

from __future__ import annotations

import numpy as np

from lines3d_synthetic import line_errors, observe, room_cameras, room_lines, wall_points
from samcloud.lines3d.cameras import select_neighbours
from samcloud.lines3d.cloud import zbuffer
from samcloud.lines3d.config import merged_with_defaults
from samcloud.lines3d.merge import merge_lines, merge_pairs
from samcloud.lines3d.run import reconstruct
from samcloud.lines3d.tracks import Observations, fit_and_verify, refine_lines
from samcloud.lines3d.triangulate import CameraArrays, ImageSegments, pair_hypotheses


def _scene(**observe_kwargs):
    views = room_cameras(16)
    lines = room_lines()
    segments = observe(views, lines, **observe_kwargs)
    hint = np.full(len(views), 2.5)
    neighbours = select_neighbours(views, count=8, min_covisible=10, min_baseline_ratio=0.03, max_view_angle_deg=75, depths=hint)
    return views, lines, segments, neighbours, hint


def _run(views, segments, neighbours, hint, depth=True, **overrides):
    xyz, _ = wall_points(300_000)
    depth_for = (lambda k: zbuffer(views[k], xyz, 0.25)) if depth else (lambda k: None)
    overrides.setdefault("depth_prior", {"margin_low": 0.95, "margin_high": 1.05})  # as run_lines3d for the cloud prior
    return reconstruct(views, segments, neighbours, depth_for, merged_with_defaults(overrides), 1.0, depth_hint=hint,
                       logger=lambda message: None)


def _coverage(found: np.ndarray, truth: np.ndarray, tol: float = 0.05) -> np.ndarray:
    """Share of each true line's length covered by found lines lying on it."""
    u = truth[:, 1] - truth[:, 0]
    length = np.linalg.norm(u, axis=1)
    u /= length[:, None]
    result = np.zeros(len(truth))
    for k in range(len(truth)):
        covered = np.zeros(400, dtype=bool)
        for a, b in found:
            rel = np.stack([a, b]) - truth[k, 0]
            along = rel @ u[k]
            if np.linalg.norm(rel - along[:, None] * u[k], axis=1).max() > tol:
                continue
            lo, hi = np.clip(np.sort(along / length[k]), 0, 1)
            covered[int(lo * 399):int(hi * 399) + 1] = True
        result[k] = covered.mean()
    return result


def test_triangulated_lines_match_the_room_edges():
    views, truth, segments, neighbours, hint = _scene()
    lines, stats = _run(views, segments, neighbours, hint)
    assert len(lines) >= 15
    dist, angle = line_errors(lines.endpoints, truth)
    good = (dist <= 0.03) & (angle <= 3.0)
    assert good.mean() >= 0.85, (good.mean(), dist, angle)
    assert np.median(dist[good]) <= 0.01  # 0.3 px noise, 3 to 5 m away: millimetre level
    assert (lines.n_views >= 3).all()
    assert np.nanmedian(lines.reproj_px) <= 1.0
    # long edges that are not parallel to the (horizontal) camera paths are found nearly completely
    coverage = _coverage(lines.endpoints[good], truth)
    long_edges = np.linalg.norm(truth[:, 1] - truth[:, 0], axis=1) >= 1.0
    assert np.mean(coverage[long_edges] >= 0.8) >= 0.8, coverage
    assert stats["hypotheses"] > 0 and stats["candidates"] > 0


def test_line_seen_in_two_views_only_is_dropped():
    views, truth, _, neighbours, hint = _scene()
    target = 21  # the slanted wall panel
    seen_by = [k for k, view in enumerate(views) if len(observe([view], truth[target:target + 1], clutter=0)[0])]
    assert len(seen_by) >= 4
    segments = observe(views, truth, only_views={target: seen_by[:2]})
    lines, _ = _run(views, segments, neighbours, hint)
    dist, angle = line_errors(lines.endpoints, truth[target:target + 1])
    assert not np.any((dist < 0.05) & (angle < 3.0))
    # with all its views it is found
    lines_all, _ = _run(views, observe(views, truth), neighbours, hint)
    dist, angle = line_errors(lines_all.endpoints, truth[target:target + 1])
    assert np.any((dist < 0.03) & (angle < 2.0))


def test_pair_hypothesis_lies_on_both_viewing_planes():
    views = room_cameras(16)
    truth = room_lines()[:1]
    segs = observe(views, truth, perp_noise=0.0, clutter=0, fragment_share=0.0)
    pair = [k for k in range(len(views)) if len(segs[k])][:2]
    a = ImageSegments.build(pair[0], views[pair[0]], segs[pair[0]])
    b = ImageSegments.build(pair[1], views[pair[1]], segs[pair[1]])
    prior = np.array([[0.3, 20.0]])
    hyp = pair_hypotheses(a, b, prior, merged_with_defaults({})["triangulation"])
    assert len(hyp["s"]) == 1
    dist, angle = line_errors(hyp["X"], truth)
    assert dist[0] < 1e-5 and angle[0] < 1e-4


def _observations(views, lines, seed: int) -> Observations:
    """Noise-only observations of each line in every view that sees it (track = line index)."""
    track, view, pts = [], [], []
    for li in range(len(lines)):
        segs = observe(views, lines[li:li + 1], perp_noise=0.2, clutter=0, fragment_share=0.0, seed=seed + li)
        for k, s in enumerate(segs):
            for seg in s:
                track.append(li)
                view.append(k)
                pts.append(seg.reshape(2, 2))
    return Observations(np.array(track), np.array(view), np.arange(len(track)), np.array(pts, dtype=float))


def test_refinement_converges_from_a_perturbed_start():
    views = room_cameras(16)
    truth = room_lines()[[8, 13, 16, 21]]  # not parallel to the (horizontal) camera paths
    cams = CameraArrays.build(views)
    obs = _observations(views, truth, 3)
    rng = np.random.default_rng(0)
    start_p = 0.5 * (truth[:, 0] + truth[:, 1]) + rng.normal(0, 0.05, (len(truth), 3))
    start_d = truth[:, 1] - truth[:, 0] + rng.normal(0, 0.1, (len(truth), 3))
    point, direction = refine_lines(start_p, start_d, obs, cams, iterations=15, scale=np.full(len(truth), 3.0))
    best_p, best_d = refine_lines(0.5 * (truth[:, 0] + truth[:, 1]), truth[:, 1] - truth[:, 0], obs, cams, iterations=15,
                                  scale=np.full(len(truth), 3.0))
    for k in range(len(truth)):
        dist, angle = line_errors(np.stack([point[k] - direction[k], point[k] + direction[k]])[None], truth[k:k + 1])
        assert dist[0] < 0.02 and angle[0] < 1.0  # 0.2 px noise
        # the same optimum as when starting at the true line
        same, same_angle = line_errors(np.stack([point[k] - direction[k], point[k] + direction[k]])[None],
                                       np.stack([best_p[k] - best_d[k], best_p[k] + best_d[k]])[None])
        assert same[0] < 1e-3 and same_angle[0] < 0.05


def test_collinear_fragments_are_merged():
    views = room_cameras(16)
    truth = room_lines()[[21]]  # the slanted 4 m wall panel
    a, b = truth[0]
    halves = np.array([[a, a + 0.52 * (b - a)], [a + 0.55 * (b - a), b]])
    cams = CameraArrays.build(views)
    obs = _observations(views, halves, 5)
    settings = merged_with_defaults({})
    start = halves.mean(axis=1)
    lines = fit_and_verify(start, halves[:, 1] - halves[:, 0], obs, cams, settings)
    assert len(lines) == 2
    assert len(merge_pairs(lines.endpoints, lines.depth, settings["merge"], 1.0)) == 1
    merged, stats = merge_lines(lines, cams, settings, 1.0)
    assert len(merged) == 1 and stats["accepted"] == 1
    length = np.linalg.norm(merged.endpoints[0, 1] - merged.endpoints[0, 0])
    assert length > 0.9 * np.linalg.norm(b - a) * 0.9
    dist, angle = line_errors(merged.endpoints, truth)
    assert dist[0] < 0.01 and angle[0] < 0.5
    # a parallel line 10 cm away is not merged
    shifted = lines.endpoints.copy()
    shifted[1] += np.array([0.0, 0.0, 0.10])
    assert len(merge_pairs(shifted, lines.depth, settings["merge"], 1.0)) == 0


def test_scale_of_units_is_respected():
    """Same scene in centimetre units: thresholds in metres scale with units_per_metre, results scale too."""
    views, truth, segments, neighbours, hint = _scene()
    scale = 100.0
    from samcloud.lines3d.cameras import View

    scaled = [View(v.index, v.name, v.rotation, v.translation * scale, v.fx, v.fy, v.cx, v.cy, v.width, v.height) for v in views]
    xyz, _ = wall_points(300_000)
    lines, _ = reconstruct(scaled, segments, neighbours, lambda k: zbuffer(scaled[k], xyz * scale, 0.25),
                           merged_with_defaults({"depth_prior": {"margin_low": 0.95, "margin_high": 1.05}}), scale, depth_hint=hint * scale, logger=lambda m: None)
    dist, angle = line_errors(lines.endpoints / scale, truth)
    assert len(lines) >= 15
    assert np.mean((dist <= 0.03) & (angle <= 3.0)) >= 0.85


def test_cloud_gate_drops_lines_far_from_the_cloud():
    views, truth, segments, neighbours, hint = _scene()
    lines, stats = _run(views, segments, neighbours, hint)
    assert "cloud_gate" not in stats  # no cloud callback, no gate
    door_top = truth[18]

    def distance(endpoints):  # pretend the cloud misses the door top edge
        dist, angle = line_errors(endpoints, door_top[None])
        return np.where((dist < 0.05) & (angle < 3.0), 0.5, 0.01)

    xyz, _ = wall_points(300_000)
    gated, stats = reconstruct(views, segments, neighbours, lambda k: zbuffer(views[k], xyz, 0.25),
                               merged_with_defaults({"depth_prior": {"margin_low": 0.95, "margin_high": 1.05}}), 1.0,
                               depth_hint=hint, logger=lambda m: None, cloud_distance=distance)
    assert stats["cloud_gate"]["dropped"] >= 1
    dist, angle = line_errors(gated.endpoints, door_top[None])
    assert not np.any((dist < 0.05) & (angle < 3.0))
    assert len(gated) >= len(lines) - stats["cloud_gate"]["dropped"] - 2
