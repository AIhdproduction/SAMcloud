# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""MoGe-2 specific prior alignment (2026-12-05, test_home) and the unchanged Depth-Anything path.

Synthetic depth maps only; no network is loaded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from samcloud.colmap import depth_prior as dp
from samcloud.colmap.plane_fill import View, write_colmap_array

SIZE = 64


def _legacy_align(prediction, colmap_depth, settings):
    """The alignment as it was before 2026-12-05 (reference for the Depth-Anything regression)."""
    height, width = colmap_depth.shape[:2]
    if prediction.shape[:2] != (height, width):
        prediction = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_LINEAR)
    valid = (colmap_depth > 0) & (prediction > 0)
    if np.count_nonzero(valid) < int(settings["min_fit_pixels"]):
        return None
    target = colmap_depth[valid].astype(np.float64)
    source = prediction[valid].astype(np.float64)
    scale, shift = float(np.median(target / source)), 0.0
    for _ in range(4):
        relative = np.abs(scale * source + shift - target) / target
        inliers = relative <= float(settings["fit_inlier_error"]) * 2
        if np.count_nonzero(inliers) < int(settings["min_fit_pixels"]) // 2:
            return None
        design = np.column_stack((source[inliers], np.ones(np.count_nonzero(inliers))))
        scale, shift = (float(v) for v in np.linalg.lstsq(design, target[inliers], rcond=None)[0])
        if scale <= 0:
            return None
    error = float(np.median(np.abs(scale * source + shift - target) / target))
    if error > float(settings["max_fit_error"]):
        return None
    aligned = (scale * prediction + shift).astype(np.float32)
    aligned[aligned <= 0] = 0.0
    return aligned


def _settings(**extra) -> dict:
    return {**dp.DEFAULTS, "min_fit_pixels": 100, **extra}


def _scene(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A room-like depth ramp (1.5-4 m) and an affinely distorted, slightly noisy prediction."""
    rng = np.random.default_rng(seed)
    cols = np.linspace(1.5, 4.0, SIZE, dtype=np.float32)
    truth = np.tile(cols, (SIZE, 1))
    prediction = (0.47 * truth + 0.15 + rng.normal(0, 0.01, truth.shape)).astype(np.float32)
    colmap = truth.copy()
    colmap[:, : SIZE // 3] = 0.0  # COLMAP left part of the view empty (white wall)
    colmap[rng.random(truth.shape) < 0.05] *= 1.3  # some outliers
    return prediction, colmap


def _view(name: str = "a.png", fx: float = 50.0) -> View:
    return View(0, name, np.eye(3), np.zeros(3), fx, fx, SIZE / 2, SIZE / 2, SIZE, SIZE)


def _dense(tmp_path: Path, names=("a.png",), colmap: np.ndarray | None = None) -> Path:
    dense = tmp_path / "dense"
    (dense / "images").mkdir(parents=True)
    (dense / "stereo" / "depth_maps").mkdir(parents=True)
    for name in names:
        (dense / "images" / name).write_bytes(b"image")
        depth = colmap if colmap is not None else np.full((SIZE, SIZE), 2.0, np.float32)
        write_colmap_array(dense / "stereo" / "depth_maps" / f"{name}.geometric.bin", depth)
    return dense


def _image(_path) -> np.ndarray:
    return np.zeros((SIZE, SIZE, 3), np.uint8)


class _DepthAnythingFake:
    """Depth-Anything-like provider: no ``uses_intrinsics``, ``predict(image)`` only."""

    provider = "depth_anything_v2"
    supports_normals = False

    def __init__(self, prediction: np.ndarray) -> None:
        self.model = "large"
        self.prediction = prediction

    def predict(self, image_bgr):  # no fov_x parameter on purpose
        return self.prediction.copy()

    def predict_normals(self, image_bgr):
        return None


class _MoGeFake:
    provider = "moge2"
    supports_normals = False
    uses_intrinsics = True
    has_mask = True

    def __init__(self, prediction: np.ndarray) -> None:
        self.model = "large"
        self.prediction = prediction
        self.fov_calls: list[float | None] = []

    def predict(self, image_bgr, fov_x=None):
        self.fov_calls.append(fov_x)
        return self.prediction.copy()

    def predict_normals(self, image_bgr, fov_x=None):
        return None


# ------------------------------------------------------------------ Depth-Anything regression


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_depth_anything_alignment_is_unchanged(seed: int) -> None:
    prediction, colmap = _scene(seed)
    settings = _settings()
    aligned, info = dp.align_to_colmap(prediction, colmap, settings)
    legacy = _legacy_align(prediction, colmap, settings)
    assert aligned is not None and legacy is not None
    np.testing.assert_array_equal(aligned, legacy)
    assert set(info) == {"pixels", "scale", "shift", "median_error", "inlier_share"}


def test_depth_anything_alignment_unchanged_with_resize() -> None:
    prediction, colmap = _scene(3)
    big = cv2.resize(prediction, (SIZE * 2, SIZE * 2), interpolation=cv2.INTER_LINEAR)
    settings = _settings()
    aligned, _ = dp.align_to_colmap(big, colmap, settings)
    np.testing.assert_array_equal(aligned, _legacy_align(big, colmap, settings))


def test_depth_anything_keeps_its_affine_fit_and_gets_no_fov(tmp_path: Path) -> None:
    """MoGe-2 keys do not reach Depth-Anything: affine fit (even with a large shift), predict(image) only."""
    truth = np.tile(np.linspace(2.0, 3.0, SIZE, dtype=np.float32), (SIZE, 1))
    prediction = (0.5 * truth + 1.2).astype(np.float32)  # fit needs shift -2.4 (way above 0.25 * 2.5)
    dense = _dense(tmp_path, colmap=truth)
    report = dp.compute_depth_priors(dense, [_view()], _settings(), estimator=_DepthAnythingFake(prediction),
                                     image_reader=_image)
    saved = np.load(dense / "depth_prior" / "a.png.npy").astype(np.float32)
    np.testing.assert_allclose(saved, truth, rtol=2e-3)
    assert report["known_fov"] is False


def test_depth_anything_compute_matches_legacy_prior(tmp_path: Path) -> None:
    prediction, colmap = _scene(4)
    dense = _dense(tmp_path, colmap=colmap)
    report = dp.compute_depth_priors(dense, [_view()], _settings(), estimator=_DepthAnythingFake(prediction),
                                     image_reader=_image)
    saved = np.load(dense / "depth_prior" / "a.png.npy")
    expected = _legacy_align(prediction, colmap, _settings()).astype(np.float16)
    np.testing.assert_array_equal(saved, expected)
    assert report["aligned_views"] == 1 and report["global_fit_views"] == 0


def test_depth_anything_global_fallback_still_accepts_views_without_colmap(tmp_path: Path) -> None:
    prediction, colmap = _scene(5)
    dense = _dense(tmp_path, names=("a.png", "b.png"), colmap=colmap)
    write_colmap_array(dense / "stereo" / "depth_maps" / "b.png.geometric.bin", np.zeros((SIZE, SIZE), np.float32))
    report = dp.compute_depth_priors(dense, [_view("a.png"), _view("b.png")], _settings(),
                                     estimator=_DepthAnythingFake(prediction), image_reader=_image)
    assert report["global_fit_views"] == 1
    assert (dense / "depth_prior" / "b.png.npy").is_file()


# ------------------------------------------------------------------ invalid pixels / flying pixels


def test_invalid_prediction_pixels_stay_invalid_after_alignment() -> None:
    _, colmap = _scene(6)
    truth = np.tile(np.linspace(1.5, 4.0, SIZE, dtype=np.float32), (SIZE, 1))
    prediction = (0.47 * truth - 0.3).astype(np.float32)  # needs a positive shift (+0.64 m)
    prediction[:10, :] = 0.0  # outside MoGe-2's validity mask
    aligned, info = dp.align_to_colmap(prediction, colmap, _settings(), masked=True)
    assert aligned is not None and info["shift"] > 0  # the fit has a positive shift ...
    assert np.all(aligned[:10, :] == 0.0)  # ... that must not become a depth at invalid pixels
    assert np.all(aligned[10:, :] > 0.0)


def test_resize_does_not_invent_depth_at_the_mask_border() -> None:
    prediction = np.full((2 * SIZE, 2 * SIZE), 3.0, np.float32)
    prediction[:, :SIZE] = 0.0
    resized = dp._resize_prediction(prediction, (SIZE // 2 + 3, SIZE // 2 + 3), masked=True)
    values = resized[resized > 0]
    assert len(values) > 0
    np.testing.assert_allclose(values, 3.0, rtol=1e-6)  # no blend of 3 m with 0 m ("flying" pixels)


def test_resize_of_a_fully_valid_map_is_plain_bilinear() -> None:
    prediction, _ = _scene(7)
    resized = dp._resize_prediction(prediction, (40, 50), masked=True)
    np.testing.assert_array_equal(resized, cv2.resize(prediction, (50, 40), interpolation=cv2.INTER_LINEAR))


# ------------------------------------------------------------------ MoGe-2 known field of view


def test_compute_passes_the_known_fov_to_moge2(tmp_path: Path) -> None:
    prediction, colmap = _scene(11)
    dense = _dense(tmp_path, colmap=colmap)
    estimator = _MoGeFake(prediction)
    report = dp.compute_depth_priors(dense, [_view(fx=40.0)], _settings(), estimator=estimator, image_reader=_image)
    assert estimator.fov_calls == [pytest.approx(math.degrees(2 * math.atan(SIZE / 80.0)))]
    assert report["known_fov"] is True and report["aligned_views"] == 1
    stored = json.loads((dense / "depth_prior.json").read_text(encoding="utf-8"))
    assert stored["provider"] == "moge2" and stored["known_fov"] is True


def test_known_fov_can_be_switched_off(tmp_path: Path) -> None:
    prediction, colmap = _scene(8)
    dense = _dense(tmp_path, colmap=colmap)
    estimator = _MoGeFake(prediction)
    report = dp.compute_depth_priors(dense, [_view()], _settings(moge2_known_fov=False), estimator=estimator,
                                     image_reader=_image)
    assert estimator.fov_calls == [None] and report["known_fov"] is False


def test_moge2_global_fallback_needs_colmap_pixels_to_check(tmp_path: Path) -> None:
    prediction, colmap = _scene(9)
    dense = _dense(tmp_path, names=("a.png", "b.png"), colmap=colmap)
    sparse = np.zeros((SIZE, SIZE), np.float32)
    sparse[0, :20] = 2.0  # 20 pixels: below the 50-pixel rule, the old code accepted the view unchecked
    write_colmap_array(dense / "stereo" / "depth_maps" / "b.png.geometric.bin", sparse)
    views = [_view("a.png"), _view("b.png")]
    report = dp.compute_depth_priors(dense, views, _settings(), estimator=_MoGeFake(prediction), image_reader=_image)
    assert report["global_fit_views"] == 0 and report["skipped_views"] == 1
    assert not (dense / "depth_prior" / "b.png.npy").exists()


# ------------------------------------------------------------------ stale cache files


def test_stale_priors_of_this_run_are_removed(tmp_path: Path) -> None:
    prediction, colmap = _scene(10)
    dense = _dense(tmp_path, names=("a.png", "b.png"), colmap=colmap)
    (dense / "depth_prior").mkdir()
    (dense / "depth_normals").mkdir()
    for name in ("a.png", "b.png", "other.png"):
        np.save(dense / "depth_prior" / f"{name}.npy", np.full((2, 2), 9.0, np.float16))
    np.save(dense / "depth_normals" / "b.png.npy", np.zeros((2, 2, 3), np.float16))
    bad = np.random.default_rng(0).uniform(0.2, 5.0, (SIZE, SIZE)).astype(np.float32)

    class _Mixed(_MoGeFake):
        def predict(self, image_bgr, fov_x=None):
            self.fov_calls.append(fov_x)
            return (prediction if len(self.fov_calls) == 1 else bad).copy()

    views = [_view("a.png"), _view("b.png")]
    ramp = np.tile(np.linspace(1.5, 4.0, SIZE, dtype=np.float32), (SIZE, 1))
    write_colmap_array(dense / "stereo" / "depth_maps" / "b.png.geometric.bin", ramp)  # random prediction cannot fit
    report = dp.compute_depth_priors(dense, views, _settings(), estimator=_Mixed(prediction), image_reader=_image)
    assert report["stale_files_removed"] == 3
    assert np.load(dense / "depth_prior" / "a.png.npy").max() < 9.0  # rewritten by this run
    assert not (dense / "depth_prior" / "b.png.npy").exists()  # could not be aligned: no old prior left
    assert not (dense / "depth_normals" / "b.png.npy").exists()
    assert (dense / "depth_prior" / "other.png.npy").is_file()  # not part of this run: untouched


# ------------------------------------------------------------------ several candidates per view


def test_best_candidate_wins_and_areas_the_others_contradict_are_dropped() -> None:
    prediction, colmap = _scene(20)
    measured = colmap.copy()
    measured[:, SIZE // 2:SIZE * 3 // 4] = 0.0  # a plain wall: COLMAP measured nothing, only the candidates tell
    collapsed = prediction.copy()
    collapsed[:, SIZE // 3:] *= np.random.default_rng(1).uniform(0.2, 3.0, (SIZE, 1)).astype(np.float32)
    wrong_wall = prediction.copy()
    wrong_wall[:, SIZE // 2:SIZE * 3 // 4] *= 1.4
    noisy = prediction * np.random.default_rng(2).normal(1.0, 0.01, prediction.shape).astype(np.float32)
    settings = _settings()
    assert dp.align_to_colmap(collapsed, measured, settings, masked=True)[0] is None

    aligned, info = dp.align_best_candidate([collapsed, noisy, prediction], measured, settings, masked=True)
    single, best = dp.align_to_colmap(prediction, measured, settings, masked=True)
    assert info["median_error"] == best["median_error"]
    known = colmap > 0
    assert np.mean(aligned[known] > 0) > 0.98
    np.testing.assert_allclose(aligned[aligned > 0], single[aligned > 0])

    aligned, _ = dp.align_best_candidate([wrong_wall, noisy, prediction], measured, settings, masked=True)
    others = aligned.copy()
    others[:, SIZE // 2:SIZE * 3 // 4] = 0.0
    assert np.count_nonzero(others) > 0
    wall = aligned[:, SIZE // 2 + 1:SIZE * 3 // 4 - 1]
    truth = single[:, SIZE // 2 + 1:SIZE * 3 // 4 - 1]
    assert np.all((wall == 0) | (np.abs(wall - truth) <= 0.05 * truth))  # never the wrong wall

    assert dp.align_best_candidate([collapsed], measured, settings, masked=True)[0] is None  # the limit is unchanged


def test_moge2_candidates_are_mirrored_back_and_use_fewer_tokens() -> None:
    torch = pytest.importorskip("torch")
    calls: list[dict] = []

    class _Network:
        def infer(self, tensor, **kwargs):
            calls.append(kwargs)
            return {"depth": tensor[0] + 1.0}  # depth follows the red channel, so mirroring is visible

    provider = object.__new__(dp.MoGe2Provider)
    provider.device, provider.network = "cpu", _Network()
    image = np.zeros((4, 6, 3), np.uint8)
    image[..., 2] = np.arange(6) * 40
    found = provider.predict_candidates(image, fov_x=90.0)
    assert [call["num_tokens"] for call in calls] == [1200, 1200, 400, 400] and all(call["fov_x"] == 90.0 for call in calls)
    assert len(found) == 4 and all(np.array_equal(depth, found[0]) for depth in found)
    assert found[0][0, 5] > found[0][0, 0]


def test_priors_of_the_old_token_count_are_not_reused(tmp_path: Path) -> None:
    prediction, colmap = _scene(21)
    dense = _dense(tmp_path, colmap=colmap)
    settings = _settings(provider="moge2", model="large")
    report = dp.compute_depth_priors(dense, [_view()], settings, estimator=_MoGeFake(prediction), image_reader=_image)
    assert dp.prior_cache_matches(dense, settings)
    del report["tokens"]
    (dense / "depth_prior.json").write_text(json.dumps(report), encoding="utf-8")
    assert not dp.prior_cache_matches(dense, settings)


# ------------------------------------------------------------------ MoGe-2 provider output


def test_moge2_provider_applies_mask_and_passes_fov() -> None:
    torch = pytest.importorskip("torch")

    class _Network:
        def __init__(self) -> None:
            self.kwargs = None

        def infer(self, tensor, **kwargs):
            self.kwargs = kwargs
            depth = torch.full(tensor.shape[1:], 2.0)
            depth[0, 0] = float("inf")
            mask = torch.ones(tensor.shape[1:], dtype=torch.bool)
            mask[1, :] = False
            return {"depth": depth, "mask": mask}

    provider = object.__new__(dp.MoGe2Provider)
    provider.device = "cpu"
    provider.network = _Network()
    provider._last_key = None
    provider._last_output = None
    depth = provider.predict(np.zeros((4, 5, 3), np.uint8), fov_x=90.0)
    assert provider.network.kwargs == {"num_tokens": 1200, "use_fp16": False, "fov_x": 90.0}
    assert depth[0, 0] == 0.0 and np.all(depth[1] == 0.0)
    assert np.all(depth[2:] == 2.0)
    provider.predict(np.zeros((4, 5, 3), np.uint8))
    assert provider.network.kwargs == {"num_tokens": 1200, "use_fp16": False}


def test_view_fov_of_a_cubemap_face_is_90_degrees() -> None:
    view = View(0, "f.jpg", np.eye(3), np.zeros(3), 616.0, 616.0, 616.0, 616.0, 1232, 1232)
    assert dp.view_fov_x(view) == pytest.approx(90.0)


# ------------------------------------------------------------------ follow-up 2026-12-05


@pytest.mark.parametrize("resize", [False, True])
def test_depth_anything_prediction_with_non_positive_pixels_matches_legacy(resize: bool) -> None:
    """Depth-Anything has no mask: pixels <= 0 keep the old behaviour (they become ``shift``)."""
    _, colmap = _scene(12)
    truth = np.tile(np.linspace(1.5, 4.0, SIZE, dtype=np.float32), (SIZE, 1))
    prediction = (0.47 * truth - 0.3).astype(np.float32)  # positive shift (+0.64 m)
    prediction[:8, :] = 0.0
    prediction[8:12, :5] = -0.2
    if resize:
        prediction = cv2.resize(prediction, (SIZE * 2, SIZE * 2), interpolation=cv2.INTER_NEAREST)
    settings = _settings()
    aligned, _ = dp.align_to_colmap(prediction, colmap, settings)
    legacy = _legacy_align(prediction, colmap, settings)
    assert legacy is not None
    np.testing.assert_array_equal(aligned, legacy)
    if not resize:
        assert np.all(aligned[:8, :] > 0)  # old rule: 0 * scale + shift


def test_depth_anything_compute_with_non_positive_pixels_matches_legacy(tmp_path: Path) -> None:
    _, colmap = _scene(13)
    truth = np.tile(np.linspace(1.5, 4.0, SIZE, dtype=np.float32), (SIZE, 1))
    prediction = (0.47 * truth - 0.3).astype(np.float32)
    prediction[:8, :] = 0.0
    dense = _dense(tmp_path, colmap=colmap)
    dp.compute_depth_priors(dense, [_view()], _settings(), estimator=_DepthAnythingFake(prediction),
                            image_reader=_image)
    saved = np.load(dense / "depth_prior" / "a.png.npy")
    np.testing.assert_array_equal(saved, _legacy_align(prediction, colmap, _settings()).astype(np.float16))


def test_moge2_compute_keeps_masked_pixels_invalid(tmp_path: Path) -> None:
    _, colmap = _scene(14)
    truth = np.tile(np.linspace(1.5, 4.0, SIZE, dtype=np.float32), (SIZE, 1))
    prediction = (0.47 * truth - 0.3).astype(np.float32)
    prediction[:8, :] = 0.0
    dense = _dense(tmp_path, colmap=colmap)
    dp.compute_depth_priors(dense, [_view()], _settings(), estimator=_MoGeFake(prediction), image_reader=_image)
    saved = np.load(dense / "depth_prior" / "a.png.npy")
    assert np.all(saved[:8, :] == 0) and np.all(saved[8:, :] > 0)


def test_interrupted_run_leaves_no_reusable_cache(tmp_path: Path) -> None:
    prediction, colmap = _scene(15)
    dense = _dense(tmp_path, names=("a.png", "b.png"), colmap=colmap)
    views = [_view("a.png"), _view("b.png")]
    settings = _settings(provider="moge2", model="large")
    dp.compute_depth_priors(dense, views, settings, estimator=_MoGeFake(prediction), image_reader=_image)
    assert dp.prior_cache_matches(dense, settings)  # a complete run is reusable

    class _Crash(_MoGeFake):
        def predict(self, image_bgr, fov_x=None):
            self.fov_calls.append(fov_x)
            if len(self.fov_calls) > 1:
                raise RuntimeError("interrupted")
            return self.prediction.copy()

    with pytest.raises(RuntimeError):
        dp.compute_depth_priors(dense, views, settings, estimator=_Crash(prediction), image_reader=_image)
    report = json.loads((dense / "depth_prior.json").read_text(encoding="utf-8"))
    assert report.get("incomplete") is True
    assert not dp.prior_cache_matches(dense, settings)
