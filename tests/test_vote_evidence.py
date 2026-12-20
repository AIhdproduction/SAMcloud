# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Multi-view vote evidence in the scores file and the optional normal-aware label refinement."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.engine import classify
from samcloud.engine.classify import (
    _saturating_increment, accumulate_winner_views, extract_top3_winners, refine_labels_with_depth,
)

CLUTTER, WALL, FLOOR, CURTAIN = 0, 1, 2, 3  # query columns; curtain = internal suppress query
EVIDENCE_KEYS = ("seen_count", "seen_valid", "suppressed_views", "bleed_views",
                 "win1_class", "win1_views", "win2_class", "win2_views", "win3_class", "win3_views")


# --- unit level ----------------------------------------------------------------

def test_winner_views_count_only_confident_winners_and_saturate() -> None:
    win = np.zeros((3, 3), np.uint8)
    other = np.zeros(3, np.uint16)
    probs = np.array([[0.1, 0.83, 0.2, 0.0],   # point 0: wall wins
                      [0.2, 0.1, 0.33, 0.1],   # point 1: below the threshold
                      [0.1, 0.2, 0.3, 0.71]],  # point 2: internal query wins -> other bucket
                     np.float32)
    for _ in range(300):
        accumulate_winner_views(win, np.array([0, 1, 2]), probs, 0.4, other)
    assert win[0].tolist() == [0, 255, 0]  # saturated, not wrapped
    assert win[1].tolist() == [0, 0, 0] and win[2].tolist() == [0, 0, 0]
    assert other.tolist() == [0, 0, 300]
    zero = np.zeros((1, 4), np.float32)  # all-zero probabilities never count, even at threshold 0
    accumulate_winner_views(win, np.array([1]), zero, 0.0, other)
    assert win[1].sum() == 0 and other[1] == 0


def test_repeated_point_indices_are_counted_per_occurrence() -> None:
    win = np.zeros((4, 2), np.uint8)
    probs = np.array([[0.9, 0.1], [0.2, 0.7], [0.8, 0.3]], np.float32)
    accumulate_winner_views(win, np.array([3, 1, 3]), probs, 0.4)
    assert win[3].tolist() == [2, 0] and win[1].tolist() == [0, 1]
    seen = np.full(4, 65534, np.uint16)
    _saturating_increment(seen, np.array([2, 0, 2]))
    assert seen.tolist() == [65535, 65534, 65535, 65534]


def test_top3_winners_order_by_view_count_and_zero_means_none() -> None:
    win = np.array([[1, 7, 0, 3],
                    [0, 0, 0, 0],
                    [0, 2, 0, 0],
                    [9, 4, 6, 5]], np.uint8)
    classes, views = extract_top3_winners(win, chunk_size=3)  # chunk boundary inside the matrix
    assert classes.tolist() == [[2, 4, 1], [0, 0, 0], [2, 0, 0], [1, 3, 4]]
    assert views.tolist() == [[7, 3, 1], [0, 0, 0], [2, 0, 0], [9, 6, 5]]
    two = extract_top3_winners(np.array([[3, 5]], np.uint8))
    assert two[0].tolist() == [[2, 1, 0]] and two[1].tolist() == [[5, 3, 0]]


# --- run_segearth_ov3 with a scripted labeler ---------------------------------

# Per view (6 views) the winning column and its probability for points 0..5; None = below threshold.
WINNERS = {
    0: [(WALL, .81), (WALL, .83), (WALL, .79), (FLOOR, .72), (FLOOR, .74), (CLUTTER, .66)],
    1: [(FLOOR, .9)] * 6,
    2: [(CURTAIN, .77), (CURTAIN, .76), (WALL, .69), (WALL, .71), (WALL, .73), (WALL, .68)],
    3: [None] * 6,
    4: [(CLUTTER, .91)] * 6,
    5: [(FLOOR, .64), (FLOOR, .67)],
}
HIDDEN = {(4, 1), (4, 2)}  # (point, view): the depth map shows a nearer surface there
PIXELS = np.array([10, 20, 30, 40, 50, 60])


class _ScriptedLabeler:
    def __init__(self) -> None:
        self.view = -1

    @staticmethod
    def load_image(_path):
        return np.zeros((80, 80, 3), np.uint8), 80, 80

    def score_points(self, path, ui, _vi, **_kwargs):
        view = int(Path(path).stem.replace("view", ""))
        points = [p for p in range(6) if view < len(WINNERS[p])]
        probs = np.full((len(points), 4), 0.05, np.float32)
        for row, point in enumerate(points):
            winner = WINNERS[point][view]
            if winner is None:
                probs[row, :3] = (0.21, 0.3, 0.26)
            else:
                probs[row, winner[0]] = winner[1]
                probs[row, (winner[0] + 1) % 3] = 0.33
        labels = np.full((80, 80), FLOOR + 1, np.uint8)
        return probs, labels, labels.copy()


def _project(_xyz, _indices, image, _camera, _size, return_depth=False):
    view = int(image.name[4])
    points = np.array([p for p in range(6) if view < len(WINNERS[p])])
    z = np.array([3.0 if (p, view) in HIDDEN else 2.0 for p in points])
    return points, PIXELS[points], PIXELS[points], z


def _args(tmp_path: Path, name: str, **extra) -> SimpleNamespace:
    args = SimpleNamespace(
        background_threshold=0.4, threshold_sweep="", dense_dir=str(tmp_path), labels_dir=None,
        images_dir=str(tmp_path), depth_check=1, out=str(tmp_path / f"{name}.ply"),
        scores_out=str(tmp_path / f"{name}.npz"), min_votes=1, summary_file=None, class_set="indoor",
        engine="sam3", mode="segearth_ov3", query_threshold=0.4,
    )
    for key, value in extra.items():
        setattr(args, key, value)
    return args


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: SimpleNamespace) -> list[np.ndarray]:
    written: list[np.ndarray] = []
    monkeypatch.setattr(classify, "make_point_labeler", lambda *_a, **_k: _ScriptedLabeler())
    monkeypatch.setattr(classify, "project_points", _project)
    monkeypatch.setattr(classify, "read_depth_map", lambda *_a: np.full((80, 80), 2.0, np.float32))
    monkeypatch.setattr(classify, "write_classified_ply", lambda _p, _x, _r, classes: written.append(classes.copy()))
    images = {view: SimpleNamespace(name=f"view{view}.png", camera_id=1) for view in range(6)}
    items = [(view, list(range(6 if view < 2 else 5))) for view in range(6)]
    classify.run_segearth_ov3(
        args, np.zeros((6, 3)), np.zeros((6, 3), np.uint8), {1: object()}, images, items,
        ["clutter", "wall", "floor"], 0, None, suppress_names=["curtain"], suppress_prompts=[["curtain"]],
    )
    return written


def test_scores_file_carries_multi_view_evidence_as_1d_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _args(tmp_path, "evidence")
    _run(tmp_path, monkeypatch, args)
    with np.load(args.scores_out) as archive:
        arrays = {key: archive[key] for key in archive.files}
    assert set(EVIDENCE_KEYS) <= set(arrays)
    assert all(values.ndim == 1 and len(values) == 6 for values in arrays.values())  # step 6 pads/filters 1-D only
    for key in EVIDENCE_KEYS:
        assert arrays[key].dtype == (np.uint8 if key.endswith("_class") else np.uint16), key

    assert arrays["seen_count"].tolist() == [6, 6, 6, 6, 6, 2]
    assert arrays["seen_valid"].tolist() == [6, 6, 6, 6, 4, 2]  # point 4 hidden in two views
    assert arrays["win1_class"].tolist() == [WALL + 1, FLOOR + 1, WALL + 1, 0, CLUTTER + 1, FLOOR + 1]
    assert arrays["win1_views"].tolist() == [3, 6, 4, 0, 4, 2]
    assert arrays["win2_class"].tolist() == [FLOOR + 1, 0, 0, 0, 0, 0]
    assert arrays["win2_views"].tolist() == [2, 0, 0, 0, 0, 0]
    assert arrays["win3_class"].tolist() == [CLUTTER + 1, 0, 0, 0, 0, 0]
    assert arrays["win3_views"].tolist() == [1, 0, 0, 0, 0, 0]
    assert arrays["suppressed_views"].tolist() == [0, 0, 2, 0, 0, 0]
    assert arrays["bleed_views"].tolist() == [0] * 6  # normal-aware refinement off
    assert arrays["view_count"].tolist() == [6, 6, 6, 0, 4, 2]  # existing key unchanged in meaning


def test_new_flags_off_keep_the_classes_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    legacy = _run(tmp_path, monkeypatch, _args(tmp_path, "legacy", scores_out=None))  # no evidence, no new attrs
    flagged = _run(tmp_path, monkeypatch, _args(tmp_path, "flagged", depth_check_normals=0, depth_check_normal_tol=25.0))
    assert len(legacy) == len(flagged) == 1
    assert legacy[0].tobytes() == flagged[0].tobytes()


# --- normal-aware refinement ------------------------------------------------------

BOX_FLOOR, BOX, BOX_WALL = 2, 3, 1
F, H, W = 300.0, 160, 120
SPILL = 6


def _floor_box_scene(seed: int = 3):
    """Camera 1.5 m above a floor, pitched down 40 deg, a box face 1.6 m ahead; the box mask spills onto the floor."""
    pitch = np.radians(40.0)
    up = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])
    ahead = np.array([0.0, -np.sin(pitch), np.cos(pitch)])
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rays = np.stack(((u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)), -1)
    t_floor = np.where(rays @ up < 0, -1.5 / np.minimum(rays @ up, -1e-9), np.inf)
    t_face = np.where(rays @ ahead > 0, 1.6 / np.maximum(rays @ ahead, 1e-9), np.inf)
    face = (t_face < t_floor) & (t_face * (rays @ up) <= -1.5 + 0.6)
    depth = np.where(face, t_face, np.where(t_face < t_floor, 0.0, t_floor))
    depth[~np.isfinite(depth)] = 0.0
    depth = np.where(depth > 0, depth + np.random.default_rng(seed).normal(0, 0.0007, depth.shape), 0.0).astype(np.float32)
    face_rows = np.flatnonzero(face[:, W // 2])
    labels = np.where(face, BOX, np.where(depth > 0, BOX_FLOOR, BOX_WALL)).astype(np.uint8)
    contact = int(face_rows.max())
    labels[contact + 1:contact + 1 + SPILL] = BOX  # mask spills 6 px onto the floor at the contact edge
    return depth, labels, int(face_rows.min()), contact


def test_normal_check_splits_floor_box_contact_that_depth_alone_keeps() -> None:
    depth, labels, top, contact = _floor_box_scene()
    cols = slice(20, W - 20)
    spill = slice(contact + 1, contact + 1 + SPILL)
    core = slice(contact + 3, contact + 1 + SPILL)  # clear of the crease where normals blend
    depth_only, _ = refine_labels_with_depth(labels, depth, num_classes=5, device="cpu")
    assert (depth_only[spill, cols] == BOX_FLOOR).mean() < 0.05  # depths agree at the contact: no split

    refined, changed = refine_labels_with_depth(labels, depth, {"normals": True, "normal_tol_deg": 25.0},
                                                num_classes=5, device="cpu", intrinsics=(F, F, W / 2, H / 2))
    assert changed > 0
    assert (refined[core, cols] == BOX_FLOOR).mean() > 0.9
    assert (refined[spill, cols] == BOX_FLOOR).mean() > 0.6
    assert (refined[top + 4:contact - 3, cols] == BOX).mean() > 0.99  # the box face stays box
    assert (refined[contact + 12:, cols] == BOX_FLOOR).mean() > 0.99  # the floor stays floor


def test_normal_check_off_or_without_intrinsics_is_bit_identical() -> None:
    depth, labels, _top, _contact = _floor_box_scene()
    reference, moved = refine_labels_with_depth(labels, depth, num_classes=5, device="cpu")
    off, moved_off = refine_labels_with_depth(labels, depth, {"normals": False}, num_classes=5, device="cpu",
                                              intrinsics=(F, F, W / 2, H / 2))
    no_camera, moved_nc = refine_labels_with_depth(labels, depth, {"normals": True}, num_classes=5, device="cpu")
    assert off.tobytes() == reference.tobytes() and no_camera.tobytes() == reference.tobytes()
    assert moved == moved_off == moved_nc


class _BoxSceneLabeler:
    def __init__(self, labels: np.ndarray) -> None:
        self.labels = labels

    @staticmethod
    def load_image(_path):
        return np.zeros((H, W, 3), np.uint8), W, H

    def score_points(self, _path, ui, _vi, **_kwargs):
        probs = np.zeros((len(ui), 3), np.float32)
        probs[:, BOX - 1], probs[:, BOX_FLOOR - 1] = 0.8, 0.55
        return probs, self.labels.copy(), self.labels.copy()


def test_bleed_views_count_points_whose_label_the_normal_check_moved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    depth, labels, top, contact = _floor_box_scene()
    rows = np.array([contact + 4, contact + 5, top + 20, contact + 20])  # two spill points, face, floor
    cols = np.array([50, 70, 60, 60])
    z = depth[rows, cols].astype(float)
    monkeypatch.setattr(classify, "make_point_labeler", lambda *_a, **_k: _BoxSceneLabeler(labels))
    monkeypatch.setattr(classify, "project_points", lambda *_a, **_k: (np.arange(4), cols, rows, z))
    monkeypatch.setattr(classify, "read_depth_map", lambda *_a: depth)
    monkeypatch.setattr(classify, "write_classified_ply", lambda *_a: None)
    camera = SimpleNamespace(intrinsics=lambda: (F, F, W / 2, H / 2))
    results = {}
    for flag in (0, 1):
        args = _args(tmp_path, f"bleed{flag}", depth_check_normals=flag, depth_check_normal_tol=25.0)
        classify.run_segearth_ov3(
            args, np.zeros((4, 3)), np.zeros((4, 3), np.uint8), {1: camera},
            {1: SimpleNamespace(name="view1.png", camera_id=1)}, [(1, [0, 1, 2, 3])], ["wall", "floor", "box"], 0, None,
        )
        with np.load(args.scores_out) as archive:
            results[flag] = archive["bleed_views"].tolist()
    assert results[0] == [0, 0, 0, 0]
    assert results[1] == [1, 1, 0, 0]
